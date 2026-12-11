"""Black-box behavioral tests for Strategy DSL, @strategy templates, validation, and compilation."""

import pickle
from typing import Annotated, Any, cast

import pytest
from nautilus_trader.model import InstrumentId

import naughty.cs  # noqa: F401
from naughty.compiler import NaughtyStrategy, compile_strategy
from naughty.expr import CompilationError, InvalidExprError, close, high, hold, open_
from naughty.strategy import (
    Choice,
    DriftMode,
    DurationKind,
    EntryConflictPolicy,
    Order,
    OrderKind,
    PriceRule,
    PriceRuleKind,
    Range,
    Strategy,
    StrategyMode,
    parse_duration,
    resolve_instrument_map,
    strategy,
)
from naughty.strategy.specs import _UNSET
from naughty.streams import AdapterCapabilities, funding
from naughty.ta import atr, ema, sma


@strategy
def _picklable_ma_cross(
    fast: Annotated[int, Range(5, 10, 5)] = 5,
    slow: Annotated[int, Range(20, 30, 10)] = 20,
    reenter: Annotated[str, Choice("on_reset", "immediate")] = "on_reset",
) -> Strategy:
    return (
        Strategy()
        .long(enter=sma(close, fast) > sma(close, slow), reenter=cast("Any", reenter))
        .size(pct_equity=0.5)
    )


def test_range_and_choice_domains_and_validation() -> None:
    """Range and Choice materialize exact inclusive grids and reject degenerate specs."""
    assert Range(2, 6, 2).values() == (2, 4, 6)
    assert Range(5, 1, -2).values() == (5, 3, 1)
    assert Range(0.1, 0.3, 0.1).values() == (0.1, 0.2, 0.3)
    assert Choice("a", "b", "c").values() == ("a", "b", "c")

    for bad in [(1, 5, 0), (5, 1, 1), (1, 5, -1), (float("nan"), 5, 1), (1, float("inf"), 1)]:
        with pytest.raises(InvalidExprError):
            Range(*bad)
    with pytest.raises(InvalidExprError):
        Choice()


def test_strategy_template_expand_grid_where_filter_custom_name_and_pickle() -> None:
    """@strategy builds named Strategy instances, filters grids via where=, and pickles cleanly."""
    built = _picklable_ma_cross(fast=5, slow=20)
    assert isinstance(built, Strategy)
    assert built.name == "_picklable_ma_cross"

    assert len(_picklable_ma_cross.expand_grid()) == 8
    filtered = _picklable_ma_cross.expand_grid(where=lambda p: p.fast * 4 <= p.slow)
    assert len(filtered) == 4
    assert all(params["fast"] * 4 <= params["slow"] for params, _ in filtered)

    unpickled = pickle.loads(pickle.dumps(filtered[0][1]))
    assert str(unpickled.inspect(timeframe="1h")) == str(filtered[0][1].inspect(timeframe="1h"))

    @strategy(name="custom_zero_param")
    def _zero() -> Strategy:
        return Strategy().long(enter=close > 100.0).size(qty=1.0)

    assert _zero().name == "custom_zero_param"
    assert len(_zero.expand_grid()) == 1

    with pytest.raises(InvalidExprError, match="variadic"):

        @strategy
        def _bad_var(*args: int) -> Strategy:
            del args
            return Strategy().long(enter=close > 1.0).size(qty=1.0)

    @strategy
    def _bad_ret(n: int = 5) -> Any:
        return n

    with pytest.raises(InvalidExprError, match="Strategy instance"):
        _bad_ret()


def test_parse_duration_valid_and_invalid_inputs() -> None:
    """parse_duration supports bar and wall-clock units and rejects malformed literals."""
    bars = parse_duration("12b")
    assert bars.kind is DurationKind.BARS
    assert bars.bars == 12
    assert bars.nanoseconds is None

    wall = parse_duration("4h")
    assert wall.kind is DurationKind.WALL
    assert wall.bars is None
    assert wall.nanoseconds == 4 * 3_600 * 1_000_000_000
    assert parse_duration("250ms").nanoseconds == 250_000_000
    assert parse_duration("1w").nanoseconds == 7 * 86_400 * 1_000_000_000

    for bad in ("", "0b", "-3b", "0h", "5x", "abc", 10, None):
        with pytest.raises(InvalidExprError):
            parse_duration(cast("Any", bad))


def test_order_factory_and_price_rule_validation() -> None:
    """Order factory creates validated OrderSpecs and rejects invalid flag/price combinations."""
    with pytest.raises(TypeError, match="static factory"):
        Order()

    mkt = Order.market()
    assert mkt.kind is OrderKind.MARKET
    assert mkt.price is None
    assert not mkt.post_only

    lim = Order.limit(pct=0.01, post_only=True, expire="3b")
    assert lim.kind is OrderKind.LIMIT
    assert lim.post_only
    assert lim.expire is not None
    assert lim.expire.bars == 3

    stp = Order.stop(at=high + 1.0, expire="2h")
    assert stp.kind is OrderKind.STOP
    assert not stp.post_only

    for bad_call in (
        lambda: Order.limit(pct=0.01, offset=1.0),
        Order.limit,
        lambda: Order.limit(pct=-0.01),
        lambda: Order.stop(offset=-2.0),
        lambda: PriceRule.from_kwargs(at=float("nan")),
    ):
        with pytest.raises(InvalidExprError):
            bad_call()


def test_strategy_immutability_size_scale_out_session_flatten_and_watch() -> None:
    """Strategy builders are purely immutable and validate sizing, scale-out, flatten, and watch."""
    base = Strategy("base")
    s1 = base.long(enter=close > 100.0).size(pct_equity=0.5, max_leverage=2.0)
    assert base.long_rule is None
    assert base.size_spec is None
    assert s1.size_spec is not None
    assert s1.size_spec.max_gross == 2.0

    # Overwriting shared risk with directional resets shared fields cleanly
    s_dir = (
        s1.stop_loss(pct=0.02)
        .take_profit(pct=0.04)
        .max_hold("5b")
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.05, short_pct=0.06)
        .max_hold(long="4b", short="8b")
    )
    assert s_dir.stop_loss_spec is None
    assert s_dir.long_stop_loss_spec is not None
    assert s_dir.short_stop_loss_spec is not None
    assert s_dir.take_profit_rule is None
    assert s_dir.max_hold_spec is None

    for bad_size in (
        {},
        {"pct_equity": 0.5, "qty": 1.0},
        {"pct_equity": 0.5, "max_gross": 1.0, "max_leverage": 2.0},
        {"pct_equity": -0.1},
        {"equal_weight": True, "max_gross": 0.0},
    ):
        with pytest.raises(InvalidExprError):
            base.size(**cast("Any", bad_size))

    so_valid = s1.scale_out(
        fraction=0.5,
        long_target=PriceRule(PriceRuleKind.PCT, close * 0.0 + 0.03),
        short_target=PriceRule(PriceRuleKind.PCT, close * 0.0 + 0.04),
        be_offset=0.5,
        runner_max_hold="10b",
    )
    assert so_valid.scale_out_spec is not None
    for bad_so in (
        {"fraction": 1.0, "pct": 0.02},
        {"fraction": 0.0, "pct": 0.02},
        {"fraction": 0.5},
        {"fraction": 0.5, "pct": 0.02, "long_target": 110.0},
    ):
        with pytest.raises(InvalidExprError):
            s1.scale_out(**cast("Any", bad_so))

    sf = s1.session_flatten("9:30", tz="America/New_York")
    assert sf.session_flatten_spec is not None
    assert sf.session_flatten_spec.time == "09:30"
    for bad_time, bad_tz in (("25:00", "UTC"), ("09:30", "Not/A_Zone")):
        with pytest.raises(InvalidExprError):
            s1.session_flatten(bad_time, tz=bad_tz)

    watched = s1.watch(fast=ema(close, 5)).watch(slow=ema(close, 20))
    plan = watched.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
    assert set(plan.watch_slots) == {"fast", "slow"}
    for bad_watch in ({}, {"bad-name": close}):
        with pytest.raises(InvalidExprError):
            s1.watch(**bad_watch)


def test_mode_a_static_validation_errors_and_diagnostics() -> None:
    """inspect() enforces Mode A completeness, risk_pct, sl_anchor, OCO, slots, and warnings."""
    long_base = Strategy("base").long(enter=close > 100.0).size(qty=1.0)
    two_insts = ["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"]

    invalid_cases: list[tuple[Strategy, str, list[str] | None]] = [
        (Strategy("empty"), r"Mode A|Mode B", None),
        (long_base.weights(close * 0.0), "cannot combine Mode A", None),
        (Strategy("no_size").long(enter=close > 1.0), "size", None),
        (Strategy("no_sl").long(enter=close > 1.0).size(risk_pct=0.01), "stop_loss", None),
        (
            Strategy("one_sided_risk_pct")
            .long(enter=close > 100.0)
            .short(enter=close < 90.0)
            .size(risk_pct=0.01)
            .stop_loss(long_pct=0.02),
            "short",
            None,
        ),
        (long_base.stop_loss(pct=0.02, sl_anchor="limit_price"), "sl_anchor='limit_price'", None),
        (long_base.stop_loss(pct=0.02, cooldown="on_sign_flip"), "Mode B", None),
        (
            Strategy("dyn_sl_lim_anchor")
            .long(enter=close > 100.0, order=Order.limit(pct=0.01))
            .size(qty=1.0)
            .stop_loss(pct=0.02, sl_anchor="limit_price", dynamic=True),
            "dynamic=True",
            None,
        ),
        (
            long_base.stop_loss(pct=0.02, dynamic=True).scale_out(pct=0.01),
            "scale_out",
            None,
        ),
        (
            Strategy("dyn_sl_b").weights(close * 0.0).stop_loss(pct=0.02, dynamic=True),
            "Mode A",
            None,
        ),
        (
            Strategy("oco_one_side")
            .long(enter=close > 100.0, order=Order.stop(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0),
            "both",
            None,
        ),
        (
            Strategy("oco_mkt")
            .long(enter=close > 100.0, order=Order.market())
            .short(enter=close < 90.0, order=Order.stop(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0),
            "non-market",
            None,
        ),
        (
            Strategy("oco_lim_anchor")
            .long(enter=close > 100.0, order=Order.limit(pct=0.01))
            .short(enter=close < 90.0, order=Order.limit(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0)
            .stop_loss(pct=0.02, sl_anchor="limit_price"),
            "sl_anchor='limit_price'",
            None,
        ),
        (
            Strategy("no_rank").long(enter=close > 100.0).size(equal_weight=True, max_slots=1),
            "rank_by",
            two_insts,
        ),
    ]
    for strat, match, insts in invalid_cases:
        with pytest.raises(InvalidExprError, match=match):
            strat.inspect(timeframe="1h", instruments=insts)

    oco_plan = (
        Strategy("oco_ok")
        .long(enter=close > 100.0, order=Order.stop(pct=0.01))
        .short(enter=close > 100.0, order=Order.limit(pct=0.01))
        .entry_conflict("oco")
        .size(qty=1.0)
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
    )
    assert oco_plan.entry_conflict_policy is EntryConflictPolicy.OCO
    assert "entry_conflict: oco" in str(oco_plan)

    hold_plan = (
        Strategy("hold_warn")
        .long(enter=hold(close > 100.0, close < 95.0), reenter="on_reset")
        .size(qty=1.0)
        .inspect(timeframe="1h")
    )
    assert any("HoldExpr" in warning for warning in hold_plan.warnings)

    post_only = (
        Strategy("po_tick")
        .long(enter=close > 100.0, order=Order.limit(pct=0.01, post_only=True))
        .size(qty=1.0)
    )
    assert post_only.inspect(timeframe="1h").min_resolution == "tick"
    assert post_only.resolution("bar").inspect(timeframe="1h").min_resolution == "bar"


def test_mode_b_static_validation_drift_defaults_and_cross_sectional() -> None:
    """Mode B validates drift defaults, schedule bounds, dict bindings, and Mode A exclusions."""
    s_expr = Strategy("mb_expr").weights(close.cs.rank() - 0.5)
    assert s_expr.weights_spec is not None
    assert s_expr.weights_spec.drift_mode is DriftMode.PER_LEG
    plan_cs = s_expr.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
    assert plan_cs.mode is StrategyMode.MODE_B
    assert any(slot.is_cs for slot in plan_cs.slots)

    s_dict = Strategy("mb_dict").weights({"BTCUSDT": 0.5, "ETHUSDT": -0.5})
    assert s_dict.weights_spec is not None
    assert s_dict.weights_spec.drift_mode is DriftMode.BASKET_MAX

    base_b = Strategy("mb").weights({"BTCUSDT": 0.5})
    invalid_cases: list[tuple[Strategy, str | None, list[str] | None]] = [
        (Strategy("bad_every").weights(close.cs.rank(), every="15m"), "finer", None),
        (Strategy("unbound").weights({"BTCUSDT": close}), "unbound", None),
        (
            Strategy("dict_cs").weights({"BTCUSDT": close.on("BTCUSDT").cs.rank()}),
            "cross-sectional",
            None,
        ),
        (
            Strategy("excl_dict")
            .universe(exclude=("BTCUSDT",))
            .weights({"BTCUSDT": 0.5, "ETHUSDT": 0.5}),
            "excluded",
            ["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        ),
        (base_b.take_profit(pct=0.05), None, None),
        (base_b.trailing_stop(pct=0.02), None, None),
        (base_b.max_hold("4b"), None, None),
        (base_b.scale_out(fraction=0.5, pct=0.02), None, None),
        (base_b.stop_loss(long_pct=0.02), None, None),
        (base_b.stop_loss(pct=0.02, sl_anchor="limit_price"), None, None),
        (base_b.stop_loss(at=90.0), None, None),
        (base_b.entry_conflict("oco"), None, None),
    ]
    for strat, match, insts in invalid_cases:
        with pytest.raises(InvalidExprError, match=match):
            strat.inspect(timeframe="1h", instruments=insts)


def test_instrument_map_reference_only_timeframes_and_adapters() -> None:
    """resolve_instrument_map, reference-only separation, MTF warmup, and adapter checks work."""
    assert resolve_instrument_map(["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"]) == {
        "BTCUSDT": InstrumentId.from_str("BTCUSDT.BINANCE"),
        "ETHUSDT": InstrumentId.from_str("ETHUSDT.BINANCE"),
    }

    for bad_insts, match in (
        ("BTCUSDT.BINANCE", None),
        ([], None),
        ({}, None),
        (["BAD_FORMAT"], None),
        (["BTCUSDT.BINANCE", "BTCUSDT.BYBIT"], "Ambiguous"),
        ({"A": "BTCUSDT.BINANCE", "B": "BTCUSDT.BINANCE"}, "Duplicate"),
    ):
        with pytest.raises(CompilationError, match=match):
            resolve_instrument_map(cast("Any", bad_insts))

    ref_strat = (
        Strategy("cross_ref")
        .long(enter=(close > sma(close, 5)) & (close.on("SPY") > sma(close.on("SPY"), 3).tf("4h")))
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="SPY"):
        ref_strat.inspect(timeframe="1h", instruments={"BTCUSDT": "BTCUSDT.BINANCE"})

    plan = ref_strat.inspect(
        timeframe="1h",
        instruments={"BTCUSDT": "BTCUSDT.BINANCE", "SPY": "SPY.NASDAQ"},
        reference_only=("SPY",),
    )
    assert plan.traded_symbols == ("BTCUSDT",)
    assert plan.reference_symbols == ("SPY",)
    assert plan.timeframes == ("1h", "4h")
    assert plan.warmup_by_tf["1h"] >= 4
    assert plan.warmup_by_tf["4h"] >= 2

    with pytest.raises(InvalidExprError, match="finer"):
        Strategy("sub_tf").long(enter=close > sma(close, 3).tf("15m")).size(qty=1.0).inspect(
            timeframe="1h"
        )
    assert (
        "base"
        in Strategy("standalone").short(enter=close < open_).size(qty=1.0).inspect().warmup_by_tf
    )

    with pytest.raises(CompilationError, match="zero tradable"):
        (
            Strategy("none_left")
            .universe(exclude=("BTCUSDT",))
            .long(enter=close > 1.0)
            .size(qty=1.0)
            .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
        )

    class _BarOnlyAdapter:
        name = "bar_only"

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(
                name=self.name,
                provides_streams=frozenset(),
                resolutions=frozenset({"bar"}),
                tradeable=True,
            )

        def can_provide_symbol(self, symbol: str) -> bool:
            del symbol
            return True

        def load_backtest(self, *_args: Any, **_kwargs: Any) -> None:
            return

    adapter = _BarOnlyAdapter()
    for strat, match in (
        (
            Strategy("needs_funding").use(adapter).long(enter=funding > 0.0).size(qty=1.0),
            "auxiliary stream",
        ),
        (
            Strategy("needs_tick")
            .use(adapter)
            .long(enter=close > 100.0, order=Order.limit(pct=0.01, post_only=True))
            .size(qty=1.0),
            "min_resolution='tick'",
        ),
    ):
        with pytest.raises(CompilationError, match=match):
            strat.inspect(timeframe="1h")

    aux_plan = Strategy("aux_warn").long(enter=funding > 0.0).size(qty=1.0).inspect(timeframe="1h")
    assert "funding" in aux_plan.required_streams
    assert any("auxiliary stream" in warning for warning in aux_plan.warnings)


def test_compile_strategy_public_contract_and_input_validation() -> None:
    """Strategy.compile() and compile_strategy() return NaughtyStrategy and reject bad kwargs."""
    spec = (
        Strategy("compile_ok")
        .long(enter=close > sma(close, 3))
        .size(pct_equity=0.5)
        .stop_loss(offset=atr(5))
    )
    compiled = spec.compile(instruments=["BTCUSDT.BINANCE"], timeframe="1h", strategy_id="MYSTRAT")
    assert isinstance(compiled, NaughtyStrategy)
    assert compiled.naughty_plan.strategy_name == "compile_ok"
    assert str(compiled.naughty_plan).startswith("StrategyPlan('compile_ok'")
    assert all(val == 0 for val in compiled.naughty_diagnostics().values())

    for target, extra_kwargs, match in (
        (cast("Any", "not_a_strategy"), {}, "Strategy"),
        (spec, {"missing_bar": "drop"}, "missing_bar"),
        (spec, {"stale_position": "ignore"}, "stale_position"),
        (spec, {"sync_grace_ms": -1}, "sync_grace_ms"),
        (spec, {"rebalance_timeout_ms": -5}, "rebalance_timeout_ms"),
        (spec, {"strategy_id": "   "}, "strategy_id"),
    ):
        with pytest.raises(InvalidExprError, match=match):
            compile_strategy(
                target, instruments=["BTCUSDT.BINANCE"], timeframe="1h", **cast("Any", extra_kwargs)
            )


def test_cse_slot_deduplication_scope_isolation_and_dynamic_expr_sizing() -> None:
    """CSE deduplicates identical subexpressions, isolates scopes, and lowers dynamic size exprs."""
    shared_ma = sma(close, 5)
    strat = (
        Strategy("cse_and_dynamic_size")
        .long(
            enter=(shared_ma > 100.0) & (sma(close, 5).on("ETHUSDT") > 50.0),
            exit=(shared_ma < 95.0) | (sma(close, 5).tf("4h") < 90.0),
        )
        .size(pct_equity=0.10 + (shared_ma * 0.0))
        .watch(ma_base=shared_ma, ma_dup=sma(close, 5))
    )
    plan = strat.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
    assert plan.watch_slots["ma_base"] == plan.watch_slots["ma_dup"]
    base_sma_slots = [
        slot
        for slot in plan.slots
        if (
            slot.tf_scope == "1h"
            and slot.symbol_scope is None
            and slot.expr.cse_key() == shared_ma.cse_key()
        )
    ]
    assert len(base_sma_slots) == 1
    assert any(slot.symbol_scope == "ETHUSDT" for slot in plan.slots)
    assert any(slot.tf_scope == "4h" for slot in plan.slots)

    assert plan.size_slot is not None
    compiled = strat.compile(instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"], timeframe="1h")
    assert isinstance(compiled, NaughtyStrategy)
    assert compiled.naughty_plan.size_slot == plan.size_slot


def test_strategy_plan_mappings_are_immutable_frozendicts_and_unset_is_sentinel() -> None:
    """StrategyPlan mappings are immutable frozendicts and specs._UNSET is a PEP 661 sentinel."""
    assert isinstance(_UNSET, sentinel)
    assert not isinstance(_UNSET, str)

    plan = (
        Strategy("frozen_plan")
        .weights({"BTCUSDT": sma(close.on("BTCUSDT"), 5) * 0.0 + 0.5})
        .watch(sig=sma(close, 5))
        .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
    )
    for mapping in (
        plan.warmup_by_tf,
        plan.instrument_map,
        plan.leg_weight_slots,
        plan.watch_slots,
    ):
        assert isinstance(mapping, frozendict)
        with pytest.raises(TypeError):
            cast("Any", mapping)["_mutate"] = 1
