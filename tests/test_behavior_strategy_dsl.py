"""Black-box behavioral tests for Strategy DSL, @strategy templates, validation, and compilation."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Annotated, Any, cast

import pytest
from nautilus_trader.model import InstrumentId

import naughty.cs  # noqa: F401
from naughty.compiler import NaughtyStrategy, compile_strategy
from naughty.expr import (
    CompilationError,
    InvalidExprError,
    close,
    high,
    hold,
    open_,
)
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
from naughty.streams import AdapterCapabilities, funding
from naughty.ta import atr, ema, sma

# ============================================================================
# 1. @strategy Templates, Range, Choice, and Grid Expansion
# ============================================================================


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

    full_grid = _picklable_ma_cross.expand_grid()
    assert len(full_grid) == 8
    filtered = _picklable_ma_cross.expand_grid(where=lambda p: p.fast * 4 <= p.slow)
    assert len(filtered) == 4
    assert all(params["fast"] * 4 <= params["slow"] for params, _ in filtered)

    unpickled_strat = pickle.loads(pickle.dumps(filtered[0][1]))
    assert str(unpickled_strat.inspect(timeframe="1h")) == str(
        filtered[0][1].inspect(timeframe="1h")
    )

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


# ============================================================================
# 2. Value Objects: Duration, Order, PriceRule, Size, ScaleOut, SessionFlatten
# ============================================================================


def test_parse_duration_valid_and_invalid_inputs() -> None:
    """parse_duration supports bar and wall-clock units and rejects malformed literals."""
    bars = parse_duration("12b")
    assert bars.kind is DurationKind.BARS and bars.bars == 12 and bars.nanoseconds is None

    wall = parse_duration("4h")
    assert wall.kind is DurationKind.WALL and wall.bars is None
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
    assert mkt.kind is OrderKind.MARKET and mkt.price is None and not mkt.post_only

    lim = Order.limit(pct=0.01, post_only=True, expire="3b")
    assert lim.kind is OrderKind.LIMIT and lim.post_only
    assert lim.expire is not None and lim.expire.bars == 3

    stp = Order.stop(at=high + 1.0, expire="2h")
    assert stp.kind is OrderKind.STOP and not stp.post_only

    with pytest.raises(InvalidExprError):
        Order.limit(pct=0.01, offset=1.0)
    with pytest.raises(InvalidExprError):
        Order.limit()
    with pytest.raises(InvalidExprError):
        Order.limit(pct=-0.01)
    with pytest.raises(InvalidExprError):
        Order.stop(offset=-2.0)
    with pytest.raises(InvalidExprError):
        PriceRule.from_kwargs(at=float("nan"))


def test_strategy_immutability_size_scale_out_session_flatten_and_watch() -> None:
    """Strategy builders are purely immutable and validate sizing, scale-out, flatten, and watch."""
    base = Strategy("base")
    s1 = base.long(enter=close > 100.0).size(pct_equity=0.5, max_leverage=2.0)
    assert base.long_rule is None and base.size_spec is None
    assert s1.size_spec is not None and s1.size_spec.max_gross == 2.0

    # Overwriting shared risk with directional resets shared fields cleanly
    s_shared = s1.stop_loss(pct=0.02).take_profit(pct=0.04).max_hold("5b")
    s_dir = (
        s_shared.stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.05, short_pct=0.06)
        .max_hold(long="4b", short="8b")
    )
    assert s_dir.stop_loss_spec is None
    assert s_dir.long_stop_loss_spec is not None and s_dir.short_stop_loss_spec is not None
    assert s_dir.take_profit_rule is None
    assert s_dir.max_hold_spec is None

    # Invalid sizing options
    with pytest.raises(InvalidExprError):
        base.size()
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=0.5, qty=1.0)
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=0.5, max_gross=1.0, max_leverage=2.0)
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=-0.1)
    with pytest.raises(InvalidExprError):
        base.size(equal_weight=True, max_gross=0.0)

    # Scale-out validation
    so_valid = s1.scale_out(
        fraction=0.5,
        long_target=PriceRule(PriceRuleKind.PCT, close * 0.0 + 0.03),
        short_target=PriceRule(PriceRuleKind.PCT, close * 0.0 + 0.04),
        be_offset=0.5,
        runner_max_hold="10b",
    )
    assert so_valid.scale_out_spec is not None
    with pytest.raises(InvalidExprError):
        s1.scale_out(fraction=1.0, pct=0.02)
    with pytest.raises(InvalidExprError):
        s1.scale_out(fraction=0.0, pct=0.02)
    with pytest.raises(InvalidExprError):
        s1.scale_out(fraction=0.5)
    with pytest.raises(InvalidExprError):
        s1.scale_out(fraction=0.5, pct=0.02, long_target=110.0)

    # Session flatten canonicalization & validation
    sf = s1.session_flatten("9:30", tz="America/New_York")
    assert sf.session_flatten_spec is not None
    assert sf.session_flatten_spec.time == "09:30"
    with pytest.raises(InvalidExprError):
        s1.session_flatten("25:00", tz="UTC")
    with pytest.raises(InvalidExprError):
        s1.session_flatten("09:30", tz="Not/A_Zone")

    # Watch merging & identifier validation
    w = s1.watch(fast=ema(close, 5)).watch(slow=ema(close, 20))
    plan = w.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
    assert set(plan.watch_slots) == {"fast", "slow"}
    with pytest.raises(InvalidExprError):
        s1.watch()
    with pytest.raises(InvalidExprError):
        s1.watch(**{"bad-name": close})


# ============================================================================
# 3. Static Validation, Mode A/B Rules, OCO, Directional Risk & Adapter Caps
# ============================================================================


def test_mode_a_static_validation_errors_and_diagnostics() -> None:
    """inspect() enforces Mode A completeness, risk_pct, sl_anchor, OCO, slots, and warnings."""
    # Empty & mixed mode
    with pytest.raises(InvalidExprError, match=r"Mode A|Mode B"):
        Strategy("empty").inspect(timeframe="1h")
    with pytest.raises(InvalidExprError, match="cannot combine Mode A"):
        Strategy("mixed").long(enter=close > 1.0).size(qty=1.0).weights(close * 0.0).inspect(
            timeframe="1h"
        )

    # Missing size or risk_pct without stop_loss
    with pytest.raises(InvalidExprError, match="size"):
        Strategy("no_size").long(enter=close > 1.0).inspect(timeframe="1h")
    with pytest.raises(InvalidExprError, match="stop_loss"):
        Strategy("no_sl").long(enter=close > 1.0).size(risk_pct=0.01).inspect(timeframe="1h")
    with pytest.raises(InvalidExprError, match="short"):
        (
            Strategy("one_sided_risk_pct")
            .long(enter=close > 100.0)
            .short(enter=close < 90.0)
            .size(risk_pct=0.01)
            .stop_loss(long_pct=0.02)
            .inspect(timeframe="1h")
        )

    # sl_anchor='limit_price' incompatible with market orders
    with pytest.raises(InvalidExprError, match="sl_anchor='limit_price'"):
        (
            Strategy("bad_anchor")
            .long(enter=close > 100.0, order=Order.market())
            .size(qty=1.0)
            .stop_loss(pct=0.02, sl_anchor="limit_price")
            .inspect(timeframe="1h")
        )

    # Mode B-only stop_loss options rejected in Mode A
    with pytest.raises(InvalidExprError, match="Mode B"):
        (
            Strategy("bad_mb_opt")
            .long(enter=close > 100.0)
            .size(qty=1.0)
            .stop_loss(pct=0.02, cooldown="on_sign_flip")
            .inspect(timeframe="1h")
        )

    # entry_conflict('oco') validation
    with pytest.raises(InvalidExprError, match="both"):
        (
            Strategy("oco_one_side")
            .long(enter=close > 100.0, order=Order.stop(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0)
            .inspect(timeframe="1h")
        )
    with pytest.raises(InvalidExprError, match="non-market"):
        (
            Strategy("oco_mkt")
            .long(enter=close > 100.0, order=Order.market())
            .short(enter=close < 90.0, order=Order.stop(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0)
            .inspect(timeframe="1h")
        )
    with pytest.raises(InvalidExprError, match="sl_anchor='limit_price'"):
        (
            Strategy("oco_lim_anchor")
            .long(enter=close > 100.0, order=Order.limit(pct=0.01))
            .short(enter=close < 90.0, order=Order.limit(pct=0.01))
            .entry_conflict("oco")
            .size(qty=1.0)
            .stop_loss(pct=0.02, sl_anchor="limit_price")
            .inspect(timeframe="1h")
        )

    # Valid mixed stop/limit OCO entry compiles cleanly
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

    # Multi-asset max_slots without rank_by rejected
    with pytest.raises(InvalidExprError, match="rank_by"):
        (
            Strategy("no_rank")
            .long(enter=close > 100.0)
            .size(equal_weight=True, max_slots=1)
            .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
        )

    # hold() root with reenter='on_reset' emits warning diagnostic
    hold_plan = (
        Strategy("hold_warn")
        .long(enter=hold(close > 100.0, close < 95.0), reenter="on_reset")
        .size(qty=1.0)
        .inspect(timeframe="1h")
    )
    assert any("HoldExpr" in w for w in hold_plan.warnings)

    # min_resolution auto-inference vs explicit override
    post_only_plan = (
        Strategy("po_tick")
        .long(enter=close > 100.0, order=Order.limit(pct=0.01, post_only=True))
        .size(qty=1.0)
        .inspect(timeframe="1h")
    )
    assert post_only_plan.min_resolution == "tick"
    assert (
        Strategy("bar_override")
        .long(enter=close > 100.0, order=Order.limit(pct=0.01, post_only=True))
        .size(qty=1.0)
        .resolution("bar")
        .inspect(timeframe="1h")
        .min_resolution
        == "bar"
    )


def test_mode_b_static_validation_drift_defaults_and_cross_sectional() -> None:
    """Mode B validates drift defaults, schedule bounds, dict bindings, and Mode A exclusions."""
    # Default drift_mode: per_leg for expr, basket_max for dict
    s_expr = Strategy("mb_expr").weights(close.cs.rank() - 0.5)
    assert s_expr.weights_spec is not None
    assert s_expr.weights_spec.drift_mode is DriftMode.PER_LEG
    plan_cs = s_expr.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
    assert plan_cs.mode is StrategyMode.MODE_B
    assert any(slot.is_cs for slot in plan_cs.slots)

    s_dict = Strategy("mb_dict").weights({"BTCUSDT": 0.5, "ETHUSDT": -0.5})
    assert s_dict.weights_spec is not None
    assert s_dict.weights_spec.drift_mode is DriftMode.BASKET_MAX

    # every= finer than base timeframe rejected
    with pytest.raises(InvalidExprError, match="finer"):
        Strategy("bad_every").weights(close.cs.rank(), every="15m").inspect(timeframe="1h")

    # Dict weights reject unbound leaves, cross-sectional ops, and excluded symbols
    with pytest.raises(InvalidExprError, match="unbound"):
        Strategy("unbound").weights({"BTCUSDT": close}).inspect(timeframe="1h")
    with pytest.raises(InvalidExprError, match="cross-sectional"):
        Strategy("dict_cs").weights({"BTCUSDT": close.on("BTCUSDT").cs.rank()}).inspect(
            timeframe="1h"
        )
    with pytest.raises(InvalidExprError, match="excluded"):
        (
            Strategy("excl_dict")
            .universe(exclude=("BTCUSDT",))
            .weights({"BTCUSDT": 0.5, "ETHUSDT": 0.5})
            .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
        )

    # Mode B rejects Mode A-only risk & sizing clauses
    base_b = Strategy("mb").weights({"BTCUSDT": 0.5})
    for bad_strat in (
        base_b.take_profit(pct=0.05),
        base_b.trailing_stop(pct=0.02),
        base_b.max_hold("4b"),
        base_b.scale_out(fraction=0.5, pct=0.02),
        base_b.stop_loss(long_pct=0.02),
        base_b.stop_loss(pct=0.02, sl_anchor="limit_price"),
        base_b.stop_loss(at=90.0),
        base_b.entry_conflict("oco"),
    ):
        with pytest.raises(InvalidExprError):
            bad_strat.inspect(timeframe="1h")


# ============================================================================
# 4. Instrument Maps, Reference-Only Symbols, Timeframes, Adapters & Compile API
# ============================================================================


def test_instrument_map_reference_only_timeframes_and_adapters() -> None:
    """resolve_instrument_map, reference-only separation, MTF warmup, and adapter checks work."""
    resolved = resolve_instrument_map(["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"])
    assert resolved == {
        "BTCUSDT": InstrumentId.from_str("BTCUSDT.BINANCE"),
        "ETHUSDT": InstrumentId.from_str("ETHUSDT.BINANCE"),
    }

    for bad_insts in ("BTCUSDT.BINANCE", [], {}, ["BAD_FORMAT"]):
        with pytest.raises(CompilationError):
            resolve_instrument_map(cast("Any", bad_insts))
    with pytest.raises(CompilationError, match="Ambiguous"):
        resolve_instrument_map(["BTCUSDT.BINANCE", "BTCUSDT.BYBIT"])
    with pytest.raises(CompilationError, match="Duplicate"):
        resolve_instrument_map({"A": "BTCUSDT.BINANCE", "B": "BTCUSDT.BINANCE"})

    # Reference-only symbol separation & missing referenced symbol error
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

    # Sub-base .tf() rejected; standalone inspect uses "base" warmup key
    with pytest.raises(InvalidExprError, match="finer"):
        Strategy("sub_tf").long(enter=close > sma(close, 3).tf("15m")).size(qty=1.0).inspect(
            timeframe="1h"
        )
    standalone = Strategy("standalone").short(enter=close < open_).size(qty=1.0).inspect()
    assert "base" in standalone.warmup_by_tf

    # Zero tradable instruments rejected
    with pytest.raises(CompilationError, match="zero tradable"):
        (
            Strategy("none_left")
            .universe(exclude=("BTCUSDT",))
            .long(enter=close > 1.0)
            .size(qty=1.0)
            .inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
        )

    # Adapter capability validation (missing stream, bar-only vs tick)
    @dataclass(frozen=True)
    class _BarOnlyAdapter:
        name: str = "bar_only"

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

        def load_backtest(
            self,
            plan: Any,
            *,
            timeframe: str,
            symbols: Any = None,
            start: str | None = None,
            end: str | None = None,
        ) -> None:
            del plan, timeframe, symbols, start, end
            return

    with pytest.raises(CompilationError, match="auxiliary stream"):
        (
            Strategy("needs_funding")
            .use(_BarOnlyAdapter())
            .long(enter=funding > 0.0)
            .size(qty=1.0)
            .inspect(timeframe="1h")
        )
    with pytest.raises(CompilationError, match="min_resolution='tick'"):
        (
            Strategy("needs_tick")
            .use(_BarOnlyAdapter())
            .long(enter=close > 100.0, order=Order.limit(pct=0.01, post_only=True))
            .size(qty=1.0)
            .inspect(timeframe="1h")
        )
    # Without adapters, referencing an aux stream emits a helpful warning
    aux_plan = Strategy("aux_warn").long(enter=funding > 0.0).size(qty=1.0).inspect(timeframe="1h")
    assert "funding" in aux_plan.required_streams
    assert any("auxiliary stream" in w for w in aux_plan.warnings)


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
    diag = compiled.naughty_diagnostics()
    assert all(v == 0 for v in diag.values())

    # Reject invalid compile_strategy inputs cleanly
    with pytest.raises(InvalidExprError, match="Strategy"):
        compile_strategy(
            cast("Any", "not_a_strategy"), instruments=["BTCUSDT.BINANCE"], timeframe="1h"
        )
    with pytest.raises(InvalidExprError, match="missing_bar"):
        compile_strategy(
            spec, instruments=["BTCUSDT.BINANCE"], timeframe="1h", missing_bar=cast("Any", "drop")
        )
    with pytest.raises(InvalidExprError, match="stale_position"):
        compile_strategy(
            spec,
            instruments=["BTCUSDT.BINANCE"],
            timeframe="1h",
            stale_position=cast("Any", "ignore"),
        )
    with pytest.raises(InvalidExprError, match="sync_grace_ms"):
        compile_strategy(spec, instruments=["BTCUSDT.BINANCE"], timeframe="1h", sync_grace_ms=-1)
    with pytest.raises(InvalidExprError, match="rebalance_timeout_ms"):
        compile_strategy(
            spec, instruments=["BTCUSDT.BINANCE"], timeframe="1h", rebalance_timeout_ms=-5
        )
    with pytest.raises(InvalidExprError, match="strategy_id"):
        compile_strategy(spec, instruments=["BTCUSDT.BINANCE"], timeframe="1h", strategy_id="   ")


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
    plan = strat.inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
    )
    # Base-TF sma(close, 5) shares one CSE slot while .on() and .tf("4h") stay isolated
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

    # Dynamic expression sizing lowers to a dedicated size slot and compiles cleanly
    assert plan.size_slot is not None
    compiled = strat.compile(
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        timeframe="1h",
    )
    assert isinstance(compiled, NaughtyStrategy)
    assert compiled.naughty_plan.size_slot == plan.size_slot
