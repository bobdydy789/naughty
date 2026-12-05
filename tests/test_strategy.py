"""Comprehensive unit tests for naughty.strategy and StrategyPlan CSE validation."""

from __future__ import annotations

import pickle
from dataclasses import FrozenInstanceError, dataclass
from typing import Annotated, Any, Self, cast

import pytest
from nautilus_trader.model import InstrumentId

from naughty.expr import (
    CompilationError,
    Expr,
    ExprDType,
    InvalidExprError,
    all_of,
    close,
    high,
    hold,
    low,
    open_,
    validate_symbol,
    volume,
    when,
)
from naughty.strategy import (
    Choice,
    DriftMode,
    DurationKind,
    OppositePolicy,
    Order,
    OrderKind,
    PriceRule,
    PriceRuleKind,
    Range,
    ReenterMode,
    SizeKind,
    StopAnchor,
    StopCooldown,
    StopRef,
    Strategy,
    StrategyMode,
    StrategyTemplate,
    parse_duration,
    resolve_instrument_map,
    strategy,
)

# --- Polymorphic test-only Expr subclasses (exercising TA & CS hooks independently) ---


@dataclass(frozen=True, slots=True)
class _MockWindowExpr(Expr[float]):
    """Synthetic rolling window indicator node to verify polymorphic warmup propagation."""

    source: Expr[float]
    window: int

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def intrinsic_warmup(self) -> int:
        return self.window

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.window)


@dataclass(frozen=True, slots=True)
class _MockCsExpr(Expr[float]):
    """Synthetic cross-sectional operator node to verify polymorphic .cs detection."""

    operand: Expr[float]

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def is_cs_node(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.operand.rebind_symbol(symbol))


# --- 1. Sweep Metadata (Range, Choice, @strategy, StrategyTemplate) ---


def test_range_integer_and_float_values() -> None:
    int_r = Range(10, 40, 5)
    assert int_r.values() == (10, 15, 20, 25, 30, 35, 40)
    assert all(isinstance(v, int) for v in int_r.values())

    neg_r = Range(30, 10, -10)
    assert neg_r.values() == (30, 20, 10)

    # Exact Decimal-stepped float values (avoids 0.30000000000000004 missing stop)
    float_r = Range(0.1, 0.3, 0.1)
    assert float_r.values() == (0.1, 0.2, 0.3)

    single_r = Range(20, 20, 5)
    assert single_r.values() == (20,)


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [
        (10, 40, 0),
        (40, 10, 5),
        (10, 40, -5),
        (True, 10, 1),
        (1, False, 1),
        (1.0, float("nan"), 0.5),
        (1.0, float("inf"), 0.5),
    ],
)
def test_range_invalid_arguments_rejected(start: Any, stop: Any, step: Any) -> None:
    with pytest.raises(InvalidExprError):
        Range(start, stop, step)


def test_choice_values_and_validation() -> None:
    ch = Choice("on_reset", "immediate")
    assert ch.values() == ("on_reset", "immediate")
    with pytest.raises(FrozenInstanceError):
        cast("Any", ch).options = ("other",)
    with pytest.raises(InvalidExprError):
        Choice()


@strategy
def _sample_pullback(
    fast_n: Annotated[int, Range(10, 30, 10)] = 10,
    slow_n: Annotated[int, Range(20, 40, 10)] = 30,
    reenter: Annotated[str, Choice("on_reset", "immediate")] = "on_reset",
    risk: float = 0.01,
) -> Strategy:
    fast = _MockWindowExpr(close, fast_n)
    slow = _MockWindowExpr(close, slow_n)
    reenter_lit: ReenterMode = (
        ReenterMode.ON_RESET if reenter == "on_reset" else ReenterMode.IMMEDIATE
    )
    return (
        Strategy()
        .long(enter=fast > slow, exit=fast < slow, reenter=reenter_lit)
        .size(risk_pct=risk)
        .stop_loss(pct=0.02)
    )


def test_strategy_decorator_typing_and_param_specs() -> None:
    assert isinstance(_sample_pullback, StrategyTemplate)
    assert _sample_pullback.name == "_sample_pullback"
    assert len(_sample_pullback.params) == 4
    assert _sample_pullback.params[0].name == "fast_n"
    assert _sample_pullback.params[0].domain == Range(10, 30, 10)
    assert _sample_pullback.params[2].domain == Choice("on_reset", "immediate")
    assert _sample_pullback.params[3].domain is None
    assert _sample_pullback.params[3].values() == (0.01,)

    s1 = _sample_pullback(fast_n=15)
    s2 = _sample_pullback.build(fast_n=15, slow_n=45)
    assert isinstance(s1, Strategy)
    assert isinstance(s2, Strategy)
    # Unnamed inner Strategy automatically inherits template name
    assert s1.name == "_sample_pullback"
    assert s1.inspect(timeframe="1h").warmup_by_tf["1h"] == 30
    assert s2.inspect(timeframe="1h").warmup_by_tf["1h"] == 45


def test_strategy_template_expand_grid_and_where_filter() -> None:
    # Full grid: 3 (fast: 10,20,30) * 3 (slow: 20,30,40) * 2 (reenter) * 1 (risk) = 18
    full_grid = _sample_pullback.expand_grid()
    assert len(full_grid) == 18

    # Filtered grid: fast_n < slow_n -> (10,20),(10,30),(10,40),(20,30),(20,40),(30,40) = 6 * 2 = 12
    filtered = _sample_pullback.expand_grid(where=lambda p: p.fast_n < p.slow_n)
    assert len(filtered) == 12
    for params, strat in filtered:
        assert params["fast_n"] < params["slow_n"]
        assert isinstance(strat, Strategy)
        # Every expanded Strategy is pickleable for worker dispatch without pickling `where`
        roundtrip = pickle.loads(pickle.dumps((params, strat)))
        assert roundtrip[0] == params
        assert roundtrip[1].name == "_sample_pullback"


def test_strategy_decorator_custom_name_and_zero_param_grid() -> None:
    @strategy(name="custom_zero_param")
    def zero_param_strat() -> Strategy:
        return Strategy().long(enter=close > open_, exit=close < open_).size(pct_equity=0.5)

    assert zero_param_strat.name == "custom_zero_param"
    assert zero_param_strat().name == "custom_zero_param"
    assert len(zero_param_strat.expand_grid()) == 1
    assert zero_param_strat.expand_grid(where=lambda _: False) == []


def test_strategy_decorator_rejects_variadic_and_duplicate_domains() -> None:
    with pytest.raises(InvalidExprError, match="variadic"):

        @strategy
        def bad_varargs(*args: int) -> Strategy:
            del args
            return Strategy("x")

    with pytest.raises(InvalidExprError, match="multiple"):

        @strategy
        def bad_dup(x: Annotated[int, Range(1, 5), Choice(1, 2)] = 1) -> Strategy:
            del x
            return Strategy("x")


def test_strategy_template_missing_domain_and_default_rejected_on_grid() -> None:
    @strategy
    def unbound_param(period: int) -> Strategy:
        return (
            Strategy("u")
            .long(enter=_MockWindowExpr(close, period) > close, exit=close < open_)
            .size(pct_equity=0.2)
        )

    assert unbound_param(10).name == "u"
    with pytest.raises(InvalidExprError, match="neither a Range/Choice"):
        unbound_param.expand_grid()


# --- 2. Duration, Order, PriceRule, StopLossSpec & SizeSpec Validation ---


def test_parse_duration_bars_and_wall_units() -> None:
    d_bars = parse_duration("48b")
    assert d_bars.kind is DurationKind.BARS
    assert d_bars.bars == 48
    assert d_bars.nanoseconds is None

    d_ms = parse_duration("250ms")
    assert d_ms.kind is DurationKind.WALL
    assert d_ms.nanoseconds == 250_000_000
    assert d_ms.bars is None

    assert parse_duration("30s").nanoseconds == 30 * 1_000_000_000
    assert parse_duration("15m").nanoseconds == 15 * 60 * 1_000_000_000
    assert parse_duration("4h").nanoseconds == 4 * 3_600 * 1_000_000_000
    assert parse_duration("2d").nanoseconds == 2 * 86_400 * 1_000_000_000
    assert parse_duration("1w").nanoseconds == 7 * 86_400 * 1_000_000_000


@pytest.mark.parametrize("bad_spec", ["0b", "0s", "0ms", "-3b", "1.5h", "10y", "", " 3b "])
def test_parse_duration_rejects_invalid_specs(bad_spec: str) -> None:
    with pytest.raises(InvalidExprError):
        parse_duration(bad_spec)


def test_order_factory_variants_and_exclusivity() -> None:
    mkt = Order.market()
    assert mkt.kind is OrderKind.MARKET
    assert mkt.price is None

    lim = Order.limit(at=close - 5.0, post_only=True, expire="3b")
    assert lim.kind is OrderKind.LIMIT
    assert lim.post_only is True
    assert lim.expire is not None and lim.expire.bars == 3
    assert lim.price is not None and lim.price.kind is PriceRuleKind.AT

    stp = Order.stop(pct=0.02, expire="2h")
    assert stp.kind is OrderKind.STOP
    assert stp.price is not None and stp.price.kind is PriceRuleKind.PCT
    assert stp.expire is not None and stp.expire.kind is DurationKind.WALL

    with pytest.raises(TypeError):
        Order()

    with pytest.raises(InvalidExprError):
        Order.limit()
    with pytest.raises(InvalidExprError):
        Order.limit(pct=0.01, offset=5.0)
    with pytest.raises(InvalidExprError):
        Order.stop(pct=0.01, at=close + 1.0)
    with pytest.raises(InvalidExprError):
        Order.limit(pct=0.01, expire="0b")


def test_price_rule_rejects_negative_literals_and_invalid_combinations() -> None:
    assert PriceRule.from_kwargs(pct=0.03).kind is PriceRuleKind.PCT
    assert PriceRule.from_kwargs(offset=high - low).kind is PriceRuleKind.OFFSET
    assert PriceRule.from_kwargs(at=low).kind is PriceRuleKind.AT

    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(pct=-0.03)
    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(offset=-10.0)
    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(offset=-as_neg_literal())
    with pytest.raises(InvalidExprError, match="not at="):
        PriceRule.from_kwargs(at=low, allow_at=False, context="trailing_stop")


def as_neg_literal() -> Expr[float]:
    return close * 0.0 + 5.0 if False else (close.lag(1) if False else _lit(5.0))


def _lit(val: float) -> Expr[float]:
    from naughty.expr import LiteralExpr

    return LiteralExpr(val, ExprDType.FLOAT)


def test_size_spec_policies_and_max_leverage_alias() -> None:
    base = Strategy("s").long(enter=close > open_, exit=close < open_)

    s_eq = base.size(pct_equity=0.25, max_leverage=2.0)
    assert s_eq.size_spec is not None
    assert s_eq.size_spec.kind is SizeKind.PCT_EQUITY
    assert s_eq.size_spec.max_gross == 2.0

    s_ew = base.size(equal_weight=True, max_slots=4, max_gross=1.5, rank_by=volume)
    assert s_ew.size_spec is not None
    assert s_ew.size_spec.kind is SizeKind.EQUAL_WEIGHT
    assert s_ew.size_spec.max_slots == 4
    assert s_ew.size_spec.max_gross == 1.5
    assert s_ew.size_spec.rank_by is not None

    # Cannot pass both max_gross and max_leverage
    with pytest.raises(InvalidExprError, match="max_gross or max_leverage"):
        base.size(pct_equity=0.25, max_gross=1.0, max_leverage=2.0)

    # Must pick exactly one sizing policy
    with pytest.raises(InvalidExprError):
        base.size()
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=0.25, risk_pct=0.01)
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=0.25, equal_weight=True)
    with pytest.raises(InvalidExprError):
        base.size(pct_equity=0.0)
    with pytest.raises(InvalidExprError):
        base.size(risk_pct=-0.01)
    with pytest.raises(InvalidExprError):
        base.size(equal_weight=True, max_slots=0)


# --- 3. Polars-Style Strategy Immutability ---


def test_strategy_builders_are_purely_immutable() -> None:
    s0 = Strategy("root")
    s1 = s0.named("alpha")
    s2 = s1.universe(where=volume > 1000.0, exclude=["DOGEUSDT", "DOGEUSDT"])
    s3 = s2.long(
        enter=close > open_,
        exit=close < open_,
        order=Order.limit(pct=0.01, post_only=True, expire="3b"),
        reenter="immediate",
        on_opposite="reverse",
    )
    s4 = s3.short(enter=close < open_, exit=close > open_)
    s5 = s4.size(risk_pct=0.01, max_gross=2.0)
    s6 = s5.stop_loss(offset=high - low, sl_anchor="fill_price")
    s7 = s6.take_profit(pct=0.04)
    s8 = s7.trailing_stop(pct=0.02)
    s9 = s8.max_hold("24b")
    s10 = s9.watch(spread=high - low, bull=close > open_)

    # Earlier snapshots remain completely untouched
    assert s0.name == "root"
    assert s0.long_rule is None
    assert s1.name == "alpha"
    assert s1.universe_spec.where is None
    assert s2.universe_spec.exclude == ("DOGEUSDT",)
    assert s2.long_rule is None
    assert s3.short_rule is None
    assert s3.long_rule is not None
    assert s3.long_rule.reenter is ReenterMode.IMMEDIATE
    assert s3.long_rule.on_opposite is OppositePolicy.REVERSE
    assert s9.watched == ()
    assert len(s10.watched) == 2

    with pytest.raises(FrozenInstanceError):
        cast("Any", s10).name = "mutated"


def test_mode_b_drift_mode_defaults() -> None:
    s_broadcast = Strategy("cs").weights(-(close / close.lag(5) - 1.0), every="4h", drift=0.02)
    assert s_broadcast.weights_spec is not None
    assert s_broadcast.weights_spec.drift_mode is DriftMode.PER_LEG
    assert not s_broadcast.weights_spec.is_dict

    s_dict = (
        Strategy("pair")
        .weights(
            {"ETHUSDT": 0.5, "BTCUSDT": -0.5 * (close["ETHUSDT"] / close["BTCUSDT"])},
            drift=0.03,
        )
        .stop_loss(pct=0.06, ref="avg_entry", cooldown="on_sign_flip")
    )
    assert s_dict.weights_spec is not None
    assert s_dict.weights_spec.drift_mode is DriftMode.BASKET_MAX
    assert s_dict.weights_spec.is_dict
    assert s_dict.stop_loss_spec is not None
    assert s_dict.stop_loss_spec.ref is StopRef.AVG_ENTRY
    assert s_dict.stop_loss_spec.cooldown is StopCooldown.ON_SIGN_FLIP


# --- 4. Static Validator (.inspect) Rejection & Warning Matrix ---


def test_inspect_rejects_empty_and_mixed_mode_strategies() -> None:
    with pytest.raises(InvalidExprError, match="must define either Mode A"):
        Strategy("empty").inspect()

    mixed = (
        Strategy("mixed")
        .long(enter=close > open_, exit=close < open_)
        .size(pct_equity=0.5)
        .weights(close.lag(1))
    )
    with pytest.raises(InvalidExprError, match="cannot combine Mode A"):
        mixed.inspect()


def test_inspect_rejects_mode_a_without_size_or_risk_pct_without_stop_loss() -> None:
    no_size = Strategy("no_size").long(enter=close > open_, exit=close < open_)
    with pytest.raises(InvalidExprError, match=r"requires an explicit \.size"):
        no_size.inspect()

    no_sl = Strategy("no_sl").long(enter=close > open_, exit=close < open_).size(risk_pct=0.01)
    with pytest.raises(InvalidExprError, match=r"without \.stop_loss"):
        no_sl.inspect()


def test_inspect_rejects_limit_price_anchor_on_market_order() -> None:
    bad_anchor = (
        Strategy("bad_anchor")
        .long(enter=close > open_, exit=close < open_, order=Order.market())
        .size(pct_equity=0.25)
        .stop_loss(pct=0.02, sl_anchor="limit_price")
    )
    with pytest.raises(InvalidExprError, match="sl_anchor='limit_price'"):
        bad_anchor.inspect()

    # Valid when all defined sides use limit or stop orders
    ok_anchor = (
        Strategy("ok_anchor")
        .long(enter=close > open_, exit=close < open_, order=Order.limit(pct=0.01))
        .short(enter=close < open_, exit=close > open_, order=Order.stop(pct=0.01))
        .size(pct_equity=0.25)
        .stop_loss(pct=0.02, sl_anchor="limit_price")
    )
    plan = ok_anchor.inspect(timeframe="1h")
    assert plan.mode is StrategyMode.MODE_A
    assert ok_anchor.stop_loss_spec is not None
    assert ok_anchor.stop_loss_spec.sl_anchor is StopAnchor.LIMIT_PRICE


def test_inspect_warns_on_hold_root_with_reenter_on_reset() -> None:
    latch = hold(enter=close > high.lag(1), exit=close < low.lag(1))
    s_warn = (
        Strategy("hold_warn")
        .long(enter=latch, exit=close < open_, reenter="on_reset")
        .size(pct_equity=0.5)
    )
    plan = s_warn.inspect(timeframe="1h")
    assert len(plan.warnings) == 1
    assert "HoldExpr" in plan.warnings[0]

    # reenter="immediate" suppresses the warning
    s_imm = s_warn.long(enter=latch, exit=close < open_, reenter="immediate")
    assert s_imm.inspect(timeframe="1h").warnings == ()


def test_inspect_rejects_multi_asset_max_slots_without_rank_by() -> None:
    s_slots = (
        Strategy("slots")
        .long(enter=close > open_, exit=close < open_)
        .size(equal_weight=True, max_slots=3)
    )
    # Single instrument -> allowed without rank_by
    single_plan = s_slots.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])
    assert single_plan.tradable_symbols == ("BTCUSDT",)

    # Multiple tradable instruments without rank_by -> rejected
    with pytest.raises(InvalidExprError, match="rank_by"):
        s_slots.inspect(
            timeframe="1h",
            instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        )

    # Cross-sectional expression without rank_by -> rejected even without instruments
    s_cs_slots = (
        Strategy("cs_slots")
        .long(enter=_MockCsExpr(close) > 0.5, exit=close < open_)
        .size(equal_weight=True, max_slots=3)
    )
    with pytest.raises(InvalidExprError, match="rank_by"):
        s_cs_slots.inspect()

    # Providing rank_by resolves multi-asset tie-breaking cleanly
    s_ranked = s_slots.size(equal_weight=True, max_slots=3, rank_by=volume)
    ranked_plan = s_ranked.inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
    )
    assert ranked_plan.rank_by_slot is not None


def test_inspect_rejects_unbound_leaves_and_cs_in_dict_weights() -> None:
    bad_unbound = Strategy("bad_unbound").weights({"BTCUSDT": close / close.lag(1) - 1.0})
    with pytest.raises(InvalidExprError, match="unbound leaf"):
        bad_unbound.inspect()

    bad_cs = Strategy("bad_cs").weights({"BTCUSDT": _MockCsExpr(close["BTCUSDT"])})
    with pytest.raises(InvalidExprError, match=r"cross-sectional \(\.cs\)"):
        bad_cs.inspect()

    # Properly bound multi-leg stat-arb passes
    spread_side = when(close["ETHUSDT"] < close["BTCUSDT"], 1.0).otherwise(-1.0)
    ok_pair = Strategy("ok_pair").weights(
        {"ETHUSDT": 0.5 * spread_side, "BTCUSDT": -0.5 * spread_side},
        drift=0.03,
        drift_mode="basket_l1",
    )
    plan = ok_pair.inspect(
        timeframe="15m",
        instruments={"ETHUSDT": "ETHUSDT-PERP.BINANCE", "BTCUSDT": "BTCUSDT-PERP.BINANCE"},
    )
    assert plan.mode is StrategyMode.MODE_B
    assert plan.referenced_symbols == frozenset({"ETHUSDT", "BTCUSDT"})
    assert set(plan.leg_weight_slots) == {"ETHUSDT", "BTCUSDT"}


def test_inspect_rejects_mode_mismatched_risk_options() -> None:
    mode_b_with_tp = Strategy("b_tp").weights(close.lag(1)).take_profit(pct=0.05)
    with pytest.raises(InvalidExprError, match="take_profit"):
        mode_b_with_tp.inspect()

    mode_b_with_trail = Strategy("b_tr").weights(close.lag(1)).trailing_stop(pct=0.02)
    with pytest.raises(InvalidExprError, match="trailing_stop"):
        mode_b_with_trail.inspect()

    mode_b_with_hold = Strategy("b_mh").weights(close.lag(1)).max_hold("10b")
    with pytest.raises(InvalidExprError, match="max_hold"):
        mode_b_with_hold.inspect()

    mode_b_at_stop = Strategy("b_at").weights(close.lag(1)).stop_loss(at=low)
    with pytest.raises(InvalidExprError, match="not at="):
        mode_b_at_stop.inspect()

    mode_a_bad_ref = (
        Strategy("a_ref")
        .long(enter=close > open_, exit=close < open_)
        .size(pct_equity=0.5)
        .stop_loss(pct=0.03, ref="avg_entry")
    )
    with pytest.raises(InvalidExprError, match="Mode B"):
        mode_a_bad_ref.inspect()

    bad_universe_cs = (
        Strategy("u_cs").universe(where=_MockCsExpr(volume) > 0.0).weights(_MockCsExpr(close))
    )
    with pytest.raises(InvalidExprError, match="universe"):
        bad_universe_cs.inspect()


def test_inspect_rejects_sub_base_tf_and_sub_base_every() -> None:
    s_tf = (
        Strategy("sub_tf")
        .long(enter=(close > open_).tf("15m"), exit=close < open_)
        .size(pct_equity=0.5)
    )
    # Standalone inspect without timeframe succeeds and reports "15m"
    standalone = s_tf.inspect()
    assert standalone.timeframes == ("15m",)

    # Execution timeframe "1h" > "15m" -> rejected
    with pytest.raises(InvalidExprError, match="Sub-base"):
        s_tf.inspect(timeframe="1h")

    # Execution timeframe "5m" <= "15m" -> valid
    ok_plan = s_tf.inspect(timeframe="5m")
    assert ok_plan.timeframes == ("5m", "15m")

    # Mode B every="15m" with timeframe="1h" -> rejected
    s_every = Strategy("sub_every").weights(close.lag(1), every="15m")
    with pytest.raises(InvalidExprError, match="every="):
        s_every.inspect(timeframe="1h")


# --- 5. Instrument Alias Mapping & Reference Feed Separation ---


def test_resolve_instrument_map_and_inspect_binding() -> None:
    seq_map = resolve_instrument_map(["BTCUSDT.BINANCE", InstrumentId.from_str("ETHUSDT.BINANCE")])
    assert seq_map["BTCUSDT"] == InstrumentId.from_str("BTCUSDT.BINANCE")
    assert seq_map["ETHUSDT"] == InstrumentId.from_str("ETHUSDT.BINANCE")

    dict_map = resolve_instrument_map(
        {"BTC": "BTCUSDT-PERP.BINANCE", "ETH": "ETHUSDT-PERP.BINANCE"}
    )
    assert str(dict_map["BTC"]) == "BTCUSDT-PERP.BINANCE"

    # Collision across two venues sharing symbol "BTCUSDT" without explicit dict
    with pytest.raises(CompilationError, match="Ambiguous"):
        resolve_instrument_map(["BTCUSDT.BINANCE", "BTCUSDT.BYBIT"])

    # Duplicate InstrumentId across distinct aliases
    with pytest.raises(CompilationError, match="Duplicate"):
        resolve_instrument_map({"A": "BTCUSDT.BINANCE", "B": "BTCUSDT.BINANCE"})

    # Bare string rejected
    with pytest.raises(CompilationError):
        resolve_instrument_map("BTCUSDT.BINANCE")


def test_inspect_missing_symbol_and_reference_only_separation() -> None:
    btc_regime = (close > _MockWindowExpr(close, 200)).on("BTCUSDT").tf("4h")
    strat = (
        Strategy("alt_momentum")
        .universe(exclude=["BTCUSDT"])
        .long(enter=all_of(btc_regime, close > _MockWindowExpr(close, 20)), exit=close < open_)
        .size(pct_equity=0.5)
    )

    # Missing BTCUSDT in instruments -> CompilationError
    with pytest.raises(CompilationError, match="BTCUSDT"):
        strat.inspect(timeframe="1h", instruments=["ETHUSDT.BINANCE"])

    # With ETHUSDT + excluded BTCUSDT -> ETHUSDT is tradable, BTCUSDT is reference_only!
    plan = strat.inspect(
        timeframe="1h",
        instruments={"ETHUSDT": "ETHUSDT.BINANCE", "BTCUSDT": "BTCUSDT.BINANCE"},
    )
    assert plan.tradable_symbols == ("ETHUSDT",)
    assert plan.reference_only_symbols == ("BTCUSDT",)
    assert plan.warmup_by_tf == {"1h": 20, "4h": 200}


# --- 6. Scoped CSE Deduplication, Topological Order & Plan Summary ---


def test_cse_deduplicates_shared_expressions_and_isolates_scopes() -> None:
    atr_like = _MockWindowExpr(high - low, 14)
    fast = _MockWindowExpr(close, 20)
    slow = _MockWindowExpr(close, 50)
    trend_4h = (close > _MockWindowExpr(close, 200)).tf("4h")
    btc_fast = _MockWindowExpr(close, 20).on("BTCUSDT")

    strat = (
        Strategy("cse_check")
        .long(
            enter=all_of(trend_4h, fast > slow, btc_fast > 0.0),
            exit=fast.crosses_below(slow),
            order=Order.limit(at=close - 0.5 * atr_like, post_only=True, expire="3b"),
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(offset=atr_like * 2.0)
        .take_profit(offset=atr_like * 5.0)
        .watch(
            fast=fast,
            slow=slow,
            atr=atr_like,
            trend=trend_4h,
            btc_fast=btc_fast,
        )
    )

    plan = strat.inspect(timeframe="1h")

    # Topological invariant: every child_slot index strictly precedes parent slot_id
    for slot in plan.slots:
        assert all(cid < slot.slot_id for cid in slot.child_slots)
        if type(slot.expr).__name__ != "TimeframeExpr":
            for cid in slot.child_slots:
                assert plan.slots[cid].tf_scope == slot.tf_scope

    # `atr_like` appears in limit order, stop_loss, take_profit, and watch -> 1 shared slot!
    atr_slots = [
        s for s in plan.slots if isinstance(s.expr, _MockWindowExpr) and s.expr.window == 14
    ]
    assert len(atr_slots) == 1
    assert plan.watch_slots["atr"] == atr_slots[0].slot_id

    # `window=20` appears twice: unbound (symbol_scope=None) and BTCUSDT -> 2 isolated slots!
    win20_slots = [
        s for s in plan.slots if isinstance(s.expr, _MockWindowExpr) and s.expr.window == 20
    ]
    assert len(win20_slots) == 2
    scopes = {(s.symbol_scope, s.is_per_symbol) for s in win20_slots}
    assert scopes == {(None, True), ("BTCUSDT", False)}

    # Warmup per timeframe: 1h has CrossExpr(fast=20, slow=50) -> 50 + 1 = 51; 4h has 200
    assert plan.timeframes == ("1h", "4h")
    assert plan.warmup_by_tf == {"1h": 51, "4h": 200}

    summary = str(plan)
    assert "StrategyPlan('cse_check', mode=mode_a)" in summary
    assert "1h: 51" in summary
    assert "4h: 200" in summary
    assert "watch.atr=" in summary


def test_strategy_compile_delegates_to_compiler() -> None:
    from naughty.compiler import NaughtyStrategy

    strat = (
        Strategy("real_compile").long(enter=close > open_, exit=close < open_).size(pct_equity=0.5)
    )
    compiled = strat.compile(instruments={"BTCUSDT": "BTCUSDT.BINANCE"}, timeframe="1h")
    assert isinstance(compiled, NaughtyStrategy)
    assert compiled.naughty_plan.strategy_name == "real_compile"


def test_watch_merges_and_validates_identifiers() -> None:
    s1 = Strategy("w").long(enter=close > open_, exit=close < open_).size(pct_equity=0.25)
    s2 = s1.watch(a=close, b=1.5).watch(b=volume, flag=True)
    plan = s2.inspect(timeframe="1h")
    assert set(plan.watch_slots) == {"a", "b", "flag"}
    assert plan.slots[plan.watch_slots["b"]].expr.structural_eq(volume)
    assert plan.slots[plan.watch_slots["flag"]].dtype is ExprDType.BOOL

    with pytest.raises(InvalidExprError):
        s1.watch()
    with pytest.raises(InvalidExprError):
        s1.watch(**{"bad-name": close})


def test_standalone_inspect_base_warmup_key_and_short_only_mode_a() -> None:
    short_only = (
        Strategy("short_only")
        .short(
            enter=close < low.lag(5),
            exit=close > high.lag(3),
            order=Order.stop(offset=high - low, expire="4b"),
        )
        .size(pct_equity=0.3)
        .trailing_stop(offset=high - low)
    )
    plan = short_only.inspect()
    assert plan.mode is StrategyMode.MODE_A
    assert plan.base_timeframe is None
    assert plan.timeframes == ()
    assert plan.warmup_by_tf == {"base": 5}
    assert plan.short_enter_slot is not None
    assert plan.short_exit_slot is not None
    assert plan.short_order_price_slot is not None
    assert plan.trailing_stop_slot is not None
    # `(high - low)` in Order.stop(offset=...) and trailing_stop(offset=...) shares one CSE slot!
    assert plan.short_order_price_slot == plan.trailing_stop_slot


def test_mode_b_excluded_dict_symbol_and_zero_tradable_universe_rejected() -> None:
    excluded_leg = (
        Strategy("excl_leg")
        .universe(exclude=["BTCUSDT"])
        .weights({"BTCUSDT": 0.5, "ETHUSDT": -0.5})
    )
    with pytest.raises(InvalidExprError, match="excluded"):
        excluded_leg.inspect()

    all_excluded = (
        Strategy("all_excl")
        .universe(exclude=["BTCUSDT"])
        .long(enter=close > open_, exit=close < open_)
        .size(pct_equity=0.5)
    )
    with pytest.raises(CompilationError, match="zero tradable"):
        all_excluded.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"])


def test_invalid_strategy_names_and_enum_strings_rejected() -> None:
    with pytest.raises(InvalidExprError):
        Strategy("")
    with pytest.raises(InvalidExprError):
        Strategy("ok").named(" padded ")
    with pytest.raises(InvalidExprError):
        Strategy("ok").long(enter=close > open_, exit=close < open_, reenter=cast("Any", "bad"))
    with pytest.raises(InvalidExprError):
        Strategy("ok").long(
            enter=close > open_,
            exit=close < open_,
            on_opposite=cast("Any", "flip"),
        )
    with pytest.raises(InvalidExprError):
        Strategy("ok").weights(close.lag(1), drift=-0.01)


def test_dynamic_expr_sizing_creates_size_slot() -> None:
    vol_target = (0.10 / _MockWindowExpr(close, 20)).clip(0.01, 1.0)
    strat = (
        Strategy("vol_sized")
        .long(enter=close > open_, exit=close < open_)
        .size(pct_equity=vol_target, max_gross=1.5)
    )
    plan = strat.inspect(timeframe="1h")
    assert plan.size_slot is not None
    assert plan.warmup_by_tf["1h"] == 20


def test_mode_b_cross_sectional_slots_marked_is_cs() -> None:
    cs_alpha = _MockCsExpr(_MockWindowExpr(close, 10))
    strat = (
        Strategy("cs_weights")
        .universe(where=(volume > 100.0).tf("1d"))
        .weights(cs_alpha, every="4h", drift=0.02)
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="next_rebalance")
    )
    plan = strat.inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE", "SOLUSDT.BINANCE"],
    )
    assert plan.mode is StrategyMode.MODE_B
    assert plan.weights_slot is not None
    assert plan.universe_where_slot is not None
    assert plan.stop_loss_slot is not None
    assert plan.slots[plan.weights_slot].is_cs is True
    assert plan.slots[plan.weights_slot].is_per_symbol is True
    assert plan.slots[plan.weights_slot].symbol_scope is None
    assert plan.timeframes == ("1h", "1d")
    assert plan.warmup_by_tf == {"1h": 10, "1d": 0}


def test_short_side_hold_warning_emitted_under_on_reset() -> None:
    latch = hold(enter=close < low.lag(2), exit=close > high.lag(2))
    strat = (
        Strategy("short_hold")
        .short(enter=latch, exit=close > open_, reenter="on_reset")
        .size(pct_equity=0.4)
    )
    plan = strat.inspect(timeframe="1h")
    assert len(plan.warnings) == 1
    assert "short.enter" in plan.warnings[0]


def test_limit_long_plus_market_short_rejects_limit_price_anchor() -> None:
    strat = (
        Strategy("mixed_orders")
        .long(enter=close > open_, exit=close < open_, order=Order.limit(pct=0.01))
        .short(enter=close < open_, exit=close > open_, order=Order.market())
        .size(pct_equity=0.5)
        .stop_loss(pct=0.02, sl_anchor="limit_price")
    )
    with pytest.raises(InvalidExprError, match=r"short side uses Order\.market"):
        strat.inspect(timeframe="1h")


def test_resolve_instrument_map_rejects_empty_and_malformed_ids() -> None:
    with pytest.raises(CompilationError, match="empty"):
        resolve_instrument_map([])
    with pytest.raises(CompilationError, match="empty"):
        resolve_instrument_map({})
    with pytest.raises(CompilationError, match="Invalid Nautilus InstrumentId"):
        resolve_instrument_map(["BTCUSDT_NO_VENUE"])


def test_strategy_template_rejects_non_strategy_return_value() -> None:
    @strategy
    def broken() -> Strategy:
        return cast("Any", 42)

    with pytest.raises(InvalidExprError, match="must return a Strategy"):
        broken()


def test_mode_b_empty_weights_and_bad_target_type_rejected() -> None:
    with pytest.raises(InvalidExprError, match="empty"):
        Strategy("e").weights({})
    with pytest.raises(InvalidExprError, match=r"Expr\[float\]"):
        Strategy("b").weights(cast("Any", close > open_))
    with pytest.raises(InvalidExprError):
        Strategy("s").weights(cast("Any", "invalid"))
