"""Unit tests for naughty.strategy DSL builders, validation, and StrategyPlan CSE IR."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Annotated, Any, Self, cast

import pytest
from nautilus_trader.model import InstrumentId

from naughty.expr import (
    CompilationError,
    Expr,
    ExprDType,
    InvalidExprError,
    LiteralExpr,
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
    DurationSpec,
    OppositePolicy,
    Order,
    OrderKind,
    OrderSpec,
    PriceRule,
    PriceRuleKind,
    Range,
    ReenterMode,
    SessionFlattenSpec,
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

    assert Range(30, 10, -10).values() == (30, 20, 10)
    # Exact Decimal-stepped floats (avoids 0.30000000000000004 missing stop & -0.0)
    assert Range(0.1, 0.3, 0.1).values() == (0.1, 0.2, 0.3)
    assert Range(0.3, 0.1, -0.1).values() == (0.3, 0.2, 0.1)
    zero_cross = Range(-0.1, 0.1, 0.1).values()
    assert zero_cross == (-0.1, 0.0, 0.1)
    assert math.copysign(1.0, float(zero_cross[1])) == 1.0
    assert Range(20, 20, 5).values() == (20,)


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


def test_choice_values_and_empty_rejection() -> None:
    assert Choice("on_reset", "immediate").values() == ("on_reset", "immediate")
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
    # Unnamed inner Strategy automatically inherits template name
    assert s1.name == "_sample_pullback"
    assert s1.inspect(timeframe="1h").warmup_by_tf["1h"] == 30
    assert s2.inspect(timeframe="1h").warmup_by_tf["1h"] == 45


def test_strategy_template_expand_grid_where_filter_and_pickle() -> None:
    # Full grid: 3 (fast) * 3 (slow) * 2 (reenter) * 1 (risk) = 18
    assert len(_sample_pullback.expand_grid()) == 18

    # Filtered grid: fast_n < slow_n -> 6 pairs * 2 reenter = 12
    filtered = _sample_pullback.expand_grid(where=lambda p: p.fast_n < p.slow_n)
    assert len(filtered) == 12
    assert all(params["fast_n"] < params["slow_n"] for params, _ in filtered)

    # Expanded Strategy is pickleable for worker dispatch without pickling `where`
    params0, strat0 = filtered[0]
    rt_params, rt_strat = pickle.loads(pickle.dumps((params0, strat0)))
    assert rt_params == params0
    assert rt_strat.name == "_sample_pullback"


def test_strategy_decorator_custom_name_zero_param_and_errors() -> None:
    @strategy(name="custom_zero_param")
    def zero_param_strat() -> Strategy:
        return Strategy().long(enter=close > open_, exit=close < open_).size(pct_equity=0.5)

    assert zero_param_strat.name == "custom_zero_param"
    assert zero_param_strat().name == "custom_zero_param"
    assert len(zero_param_strat.expand_grid()) == 1
    assert zero_param_strat.expand_grid(where=lambda _: False) == []

    with pytest.raises(InvalidExprError, match="callable"):
        strategy(cast("Any", 123))

    with pytest.raises(InvalidExprError, match="variadic"):

        @strategy
        def bad_varargs(*args: int) -> Strategy:
            del args
            return Strategy("x")

    with pytest.raises(InvalidExprError, match="variadic"):

        @strategy
        def bad_varkwargs(**kwargs: int) -> Strategy:
            del kwargs
            return Strategy("x")

    with pytest.raises(InvalidExprError, match="multiple"):

        @strategy
        def bad_dup(x: Annotated[int, Range(1, 5), Choice(1, 2)] = 1) -> Strategy:
            del x
            return Strategy("x")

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

    @strategy
    def broken() -> Strategy:
        return cast("Any", 42)

    with pytest.raises(InvalidExprError, match="must return a Strategy"):
        broken()


# --- 2. Duration, Order, PriceRule, SizeSpec, ScaleOutSpec & SessionFlattenSpec ---


def test_parse_duration_and_spec_invariants() -> None:
    d_bars = parse_duration("48b")
    assert d_bars.kind is DurationKind.BARS
    assert d_bars.bars == 48 and d_bars.nanoseconds is None

    d_ms = parse_duration("250ms")
    assert d_ms.kind is DurationKind.WALL
    assert d_ms.nanoseconds == 250_000_000 and d_ms.bars is None

    assert parse_duration("30s").nanoseconds == 30 * 1_000_000_000
    assert parse_duration("15m").nanoseconds == 15 * 60 * 1_000_000_000
    assert parse_duration("4h").nanoseconds == 4 * 3_600 * 1_000_000_000
    assert parse_duration("2d").nanoseconds == 2 * 86_400 * 1_000_000_000
    assert parse_duration("1w").nanoseconds == 7 * 86_400 * 1_000_000_000

    with pytest.raises(InvalidExprError):
        DurationSpec(raw="5b", kind=DurationKind.BARS, bars=5, nanoseconds=100)
    with pytest.raises(InvalidExprError):
        DurationSpec(raw="5s", kind=DurationKind.WALL, bars=1, nanoseconds=5_000_000_000)


@pytest.mark.parametrize("bad_spec", ["0b", "0s", "0ms", "-3b", "1.5h", "10y", "", " 3b ", 5])
def test_parse_duration_rejects_invalid_specs(bad_spec: Any) -> None:
    with pytest.raises(InvalidExprError):
        parse_duration(bad_spec)


def test_order_factory_variants_and_invariants() -> None:
    mkt = Order.market()
    assert mkt.kind is OrderKind.MARKET and mkt.price is None

    lim = Order.limit(at=close - 5.0, post_only=True, expire="3b")
    assert lim.kind is OrderKind.LIMIT and lim.post_only is True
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
    with pytest.raises(InvalidExprError):
        OrderSpec(kind=OrderKind.MARKET, post_only=True)
    with pytest.raises(InvalidExprError):
        OrderSpec(kind=OrderKind.STOP, price=PriceRule.from_kwargs(pct=0.01), post_only=True)


def test_price_rule_validation_and_negative_literal_guards() -> None:
    assert PriceRule.from_kwargs(pct=0.0).kind is PriceRuleKind.PCT
    assert PriceRule.from_kwargs(offset=0.0).kind is PriceRuleKind.OFFSET
    assert PriceRule.from_kwargs(offset=high - low).kind is PriceRuleKind.OFFSET
    # Absolute `at=` permits negative literals (e.g. spread/funding targets)
    assert PriceRule.from_kwargs(at=-5.0).kind is PriceRuleKind.AT

    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(pct=-0.03)
    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(offset=-10.0)
    with pytest.raises(InvalidExprError, match="Negative literal"):
        PriceRule.from_kwargs(offset=-LiteralExpr(5.0, ExprDType.FLOAT))
    with pytest.raises(InvalidExprError, match="not at="):
        PriceRule.from_kwargs(at=low, allow_at=False, context="trailing_stop")
    with pytest.raises(InvalidExprError, match=r"Expr\[float\]"):
        PriceRule.from_kwargs(pct=cast("Any", close > open_))


def test_size_spec_policies_max_leverage_and_qty_defaults() -> None:
    base = Strategy("s").long(enter=close > open_, exit=close < open_)

    s_eq = base.size(pct_equity=0.25, max_leverage=2.0)
    assert s_eq.size_spec is not None
    assert s_eq.size_spec.kind is SizeKind.PCT_EQUITY
    assert s_eq.size_spec.max_gross == 2.0

    # Fixed qty= defaults max_gross to 1e9 (unbounded leverage cap unless specified)
    s_qty = base.size(qty=5.0)
    assert s_qty.size_spec is not None
    assert s_qty.size_spec.kind is SizeKind.QTY
    assert s_qty.size_spec.max_gross == pytest.approx(1e9)

    s_ew = base.size(equal_weight=True, max_slots=4, max_gross=1.5, rank_by=volume)
    assert s_ew.size_spec is not None
    assert s_ew.size_spec.kind is SizeKind.EQUAL_WEIGHT
    assert s_ew.size_spec.max_slots == 4
    assert s_ew.size_spec.max_gross == 1.5
    assert s_ew.size_spec.rank_by is not None

    with pytest.raises(InvalidExprError, match="max_gross or max_leverage"):
        base.size(pct_equity=0.25, max_gross=1.0, max_leverage=2.0)

    for bad_kwargs in (
        {},
        {"pct_equity": 0.25, "risk_pct": 0.01},
        {"pct_equity": 0.25, "equal_weight": True},
        {"pct_equity": 0.25, "qty": 1.0},
        {"pct_equity": 0.0},
        {"risk_pct": -0.01},
        {"qty": 0.0},
        {"qty": -2.0},
        {"equal_weight": True, "max_slots": 0},
        {"pct_equity": 0.2, "max_gross": 0.0},
        {"pct_equity": 0.2, "max_gross": float("nan")},
        {"equal_weight": cast("Any", 1)},
        {"equal_weight": True, "rank_by": cast("Any", close > open_)},
    ):
        with pytest.raises(InvalidExprError):
            base.size(**cast("Any", bad_kwargs))


def test_scale_out_validation_and_cse_slot_lowering() -> None:
    base = (
        Strategy("so")
        .long(enter=close > open_, exit=close < open_)
        .short(enter=close < open_, exit=close > open_)
        .size(qty=10.0)
    )
    atr_like = _MockWindowExpr(high - low, 14)

    # Shared target + be_trigger + runner_target + runner_max_hold with CSE sharing
    s_shared = base.scale_out(
        fraction=0.5,
        offset=atr_like,
        be_trigger=close + atr_like,
        be_offset=1.5,
        runner_target=PriceRule.from_kwargs(offset=atr_like * 2.0),
        runner_max_hold="30m",
    )
    plan_shared = s_shared.inspect(timeframe="5m")
    assert plan_shared.scale_out_target_slot is not None
    assert plan_shared.scale_out_be_trigger_slot is not None
    assert plan_shared.scale_out_runner_target_slot is not None
    assert plan_shared.warmup_by_tf["5m"] == 14
    assert "scale_out.target=" in str(plan_shared)
    assert "scale_out.runner_target=" in str(plan_shared)

    # Directional scale_out lowers all 6 directional slots cleanly
    s_dir = base.scale_out(
        fraction=0.4,
        long_target=close + atr_like,
        short_target=close - atr_like,
        long_be_trigger=close + 0.5 * atr_like,
        short_be_trigger=close - 0.5 * atr_like,
        long_runner_target=close + 2.0 * atr_like,
        short_runner_target=close - 2.0 * atr_like,
    )
    plan_dir = s_dir.inspect(timeframe="5m")
    assert plan_dir.scale_out_target_slot is None
    assert plan_dir.scale_out_long_target_slot is not None
    assert plan_dir.scale_out_short_target_slot is not None
    assert plan_dir.scale_out_long_be_trigger_slot is not None
    assert plan_dir.scale_out_short_be_trigger_slot is not None
    assert plan_dir.scale_out_long_runner_target_slot is not None
    assert plan_dir.scale_out_short_runner_target_slot is not None
    # Shared `atr_like` across all 6 directional expressions deduplicates to 1 slot
    atr_slots = [
        s for s in plan_dir.slots if isinstance(s.expr, _MockWindowExpr) and s.expr.window == 14
    ]
    assert len(atr_slots) == 1

    # Validation rejections
    for bad_frac in (0.0, 1.0, -0.1, float("nan"), True):
        with pytest.raises(InvalidExprError):
            base.scale_out(fraction=cast("Any", bad_frac), target=105.0)
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5)
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5, target=105.0, pct=0.05)
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5, target=105.0, long_target=106.0)
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5, long_target=105.0, be_trigger=102.0, long_be_trigger=103.0)
    with pytest.raises(InvalidExprError):
        base.scale_out(
            fraction=0.5, long_target=105.0, runner_target=110.0, short_runner_target=90.0
        )
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5, target=105.0, be_offset=float("inf"))
    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5, target=105.0, runner_max_hold="0b")


def test_session_flatten_canonicalization_and_validation() -> None:
    s1 = Strategy("sf").session_flatten("9:30", tz="America/New_York")
    assert s1.session_flatten_spec == SessionFlattenSpec(time="09:30", tz="America/New_York")
    assert SessionFlattenSpec(time="09:30:00", tz="UTC").time == "09:30"
    assert SessionFlattenSpec(time="09:30:15", tz="UTC").time == "09:30:15"

    with pytest.raises(InvalidExprError):
        Strategy("sf").session_flatten("24:00")
    with pytest.raises(InvalidExprError):
        Strategy("sf").session_flatten("09:60")
    with pytest.raises(InvalidExprError, match="Unknown IANA timezone"):
        Strategy("sf").session_flatten("09:30", tz="Not/A_Zone")


# --- 3. Polars-Style Strategy Immutability & Mode Defaults ---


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
    s5 = (
        s4.size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(offset=high - low, sl_anchor="fill_price")
        .take_profit(pct=0.04, dynamic=True)
        .trailing_stop(pct=0.02)
        .max_hold("24b")
    )
    s6 = s5.watch(spread=high - low, bull=close > open_)

    # Earlier snapshots remain untouched
    assert s0.name == "root" and s0.long_rule is None
    assert s1.name == "alpha" and s1.universe_spec.where is None
    assert s2.universe_spec.exclude == ("DOGEUSDT",) and s2.long_rule is None
    assert s3.short_rule is None and s3.long_rule is not None
    assert s3.long_rule.reenter is ReenterMode.IMMEDIATE
    assert s3.long_rule.on_opposite is OppositePolicy.REVERSE
    assert s5.take_profit_dynamic is True and s5.watched == ()
    assert len(s6.watched) == 2


def test_mode_b_drift_mode_defaults_and_weights_validation() -> None:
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

    with pytest.raises(InvalidExprError, match="empty"):
        Strategy("e").weights({})
    with pytest.raises(InvalidExprError, match=r"Expr\[float\]"):
        Strategy("b").weights(cast("Any", close > open_))
    with pytest.raises(InvalidExprError):
        Strategy("s").weights(cast("Any", "invalid"))
    with pytest.raises(InvalidExprError):
        Strategy("d").weights(close.lag(1), drift=-0.01)
    with pytest.raises(InvalidExprError):
        Strategy("d").weights(close.lag(1), drift=float("nan"))
    with pytest.raises(InvalidExprError):
        Strategy("d").weights(close.lag(1), drift_mode=cast("Any", "invalid"))
    with pytest.raises(InvalidExprError):
        Strategy("d").weights(close.lag(1), every="bad_tf")


# --- 4. Static Validator (.inspect) Rejection, Resolution & Warning Matrix ---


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
    with pytest.raises(InvalidExprError, match=r"requires an explicit \.size"):
        Strategy("no_size").long(enter=close > open_, exit=close < open_).inspect()

    with pytest.raises(InvalidExprError, match=r"without \.stop_loss"):
        (
            Strategy("no_sl")
            .long(enter=close > open_, exit=close < open_)
            .size(risk_pct=0.01)
            .inspect()
        )


def test_inspect_rejects_limit_price_anchor_on_market_order() -> None:
    bad_long = (
        Strategy("bad_anchor")
        .long(enter=close > open_, exit=close < open_, order=Order.market())
        .size(pct_equity=0.25)
        .stop_loss(pct=0.02, sl_anchor="limit_price")
    )
    with pytest.raises(InvalidExprError, match="sl_anchor='limit_price'"):
        bad_long.inspect()

    # Limit on long + market on short must still reject limit_price anchor
    mixed_orders = (
        Strategy("mixed_orders")
        .long(enter=close > open_, exit=close < open_, order=Order.limit(pct=0.01))
        .short(enter=close < open_, exit=close > open_, order=Order.market())
        .size(pct_equity=0.5)
        .stop_loss(pct=0.02, sl_anchor="limit_price")
    )
    with pytest.raises(InvalidExprError, match=r"short side uses Order\.market"):
        mixed_orders.inspect(timeframe="1h")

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
    long_latch = hold(enter=close > high.lag(1), exit=close < low.lag(1))
    s_long = (
        Strategy("hold_warn")
        .long(enter=long_latch, exit=close < open_, reenter="on_reset")
        .size(pct_equity=0.5)
    )
    plan_long = s_long.inspect(timeframe="1h")
    assert len(plan_long.warnings) == 1
    assert "long.enter" in plan_long.warnings[0] and "HoldExpr" in plan_long.warnings[0]

    # Short side also emits warning under on_reset
    short_latch = hold(enter=close < low.lag(2), exit=close > high.lag(2))
    s_short = (
        Strategy("short_hold")
        .short(enter=short_latch, exit=close > open_, reenter="on_reset")
        .size(pct_equity=0.4)
    )
    plan_short = s_short.inspect(timeframe="1h")
    assert len(plan_short.warnings) == 1
    assert "short.enter" in plan_short.warnings[0]

    # reenter="immediate" suppresses the warning
    assert (
        s_long.long(enter=long_latch, exit=close < open_, reenter="immediate")
        .inspect(timeframe="1h")
        .warnings
        == ()
    )


def test_inspect_min_resolution_inference_and_override() -> None:
    mkt = Strategy("m").long(enter=close > open_).size(pct_equity=0.5)
    assert mkt.inspect(timeframe="1h").min_resolution == "bar"
    assert mkt.resolution("tick").inspect(timeframe="1h").min_resolution == "tick"

    post_only_short = (
        Strategy("po")
        .short(enter=close < open_, order=Order.limit(pct=0.01, post_only=True))
        .size(pct_equity=0.5)
    )
    assert post_only_short.inspect(timeframe="1h").min_resolution == "tick"
    assert post_only_short.resolution("bar").inspect(timeframe="1h").min_resolution == "bar"

    with pytest.raises(InvalidExprError, match="resolution"):
        mkt.resolution(cast("Any", "quote"))


def test_inspect_rejects_multi_asset_max_slots_without_rank_by() -> None:
    s_slots = (
        Strategy("slots")
        .long(enter=close > open_, exit=close < open_)
        .size(equal_weight=True, max_slots=3)
    )
    # Single tradable instrument (directly or narrowed via symbol=) -> allowed without rank_by
    assert s_slots.inspect(timeframe="1h", instruments=["BTCUSDT.BINANCE"]).tradable_symbols == (
        "BTCUSDT",
    )
    narrowed = s_slots.inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        symbol="ETHUSDT",
    )
    assert narrowed.tradable_symbols == ("ETHUSDT",)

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
    ranked_plan = s_slots.size(equal_weight=True, max_slots=3, rank_by=volume).inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
    )
    assert ranked_plan.rank_by_slot is not None


def test_inspect_rejects_unbound_leaves_and_cs_in_dict_weights() -> None:
    with pytest.raises(InvalidExprError, match="unbound leaf"):
        Strategy("bad_unbound").weights({"BTCUSDT": close / close.lag(1) - 1.0}).inspect()

    with pytest.raises(InvalidExprError, match=r"cross-sectional \(\.cs\)"):
        Strategy("bad_cs").weights({"BTCUSDT": _MockCsExpr(close["BTCUSDT"])}).inspect()

    # Properly bound multi-leg stat-arb passes; extra reference symbol stays reference-only
    spread_side = when(close["ETHUSDT"] < close["BTCUSDT"], 1.0).otherwise(-1.0)
    ok_pair = Strategy("ok_pair").weights(
        {"ETHUSDT": 0.5 * spread_side, "BTCUSDT": -0.5 * spread_side},
        drift=0.03,
        drift_mode="basket_l1",
    )
    plan = ok_pair.inspect(
        timeframe="15m",
        instruments={
            "ETHUSDT": "ETHUSDT-PERP.BINANCE",
            "BTCUSDT": "BTCUSDT-PERP.BINANCE",
            "SOLUSDT": "SOLUSDT-PERP.BINANCE",
        },
    )
    assert plan.mode is StrategyMode.MODE_B
    assert plan.tradable_symbols == ("ETHUSDT", "BTCUSDT")
    assert plan.referenced_symbols == frozenset({"ETHUSDT", "BTCUSDT"})
    assert set(plan.leg_weight_slots) == {"ETHUSDT", "BTCUSDT"}


def test_inspect_rejects_mode_mismatched_risk_options() -> None:
    with pytest.raises(InvalidExprError, match=r"\.size"):
        Strategy("b_sz").weights(close.lag(1)).size(pct_equity=0.5).inspect()
    with pytest.raises(InvalidExprError, match="take_profit"):
        Strategy("b_tp").weights(close.lag(1)).take_profit(pct=0.05).inspect()
    with pytest.raises(InvalidExprError, match="trailing_stop"):
        Strategy("b_tr").weights(close.lag(1)).trailing_stop(pct=0.02).inspect()
    with pytest.raises(InvalidExprError, match="max_hold"):
        Strategy("b_mh").weights(close.lag(1)).max_hold("10b").inspect()
    with pytest.raises(InvalidExprError, match="scale_out"):
        Strategy("b_so").weights(close.lag(1)).scale_out(0.5, pct=0.03).inspect()
    with pytest.raises(InvalidExprError, match="sl_anchor"):
        (
            Strategy("b_anc")
            .weights(close.lag(1))
            .stop_loss(pct=0.03, sl_anchor="limit_price")
            .inspect()
        )
    with pytest.raises(InvalidExprError, match="not at="):
        Strategy("b_at").weights(close.lag(1)).stop_loss(at=low).inspect()

    mode_a_base = Strategy("a").long(enter=close > open_, exit=close < open_).size(pct_equity=0.5)
    with pytest.raises(InvalidExprError, match="Mode B"):
        mode_a_base.stop_loss(pct=0.03, ref="avg_entry").inspect()
    with pytest.raises(InvalidExprError, match="Mode B"):
        mode_a_base.stop_loss(pct=0.03, cooldown="on_sign_flip").inspect()

    with pytest.raises(InvalidExprError, match="universe"):
        (
            Strategy("u_cs")
            .universe(where=_MockCsExpr(volume) > 0.0)
            .weights(_MockCsExpr(close))
            .inspect()
        )


def test_inspect_timeframe_hierarchy_and_equal_tf_dedup() -> None:
    s_tf = (
        Strategy("sub_tf")
        .long(enter=(close > open_).tf("15m"), exit=close < open_)
        .size(pct_equity=0.5)
    )
    assert s_tf.inspect().timeframes == ("15m",)

    # Execution timeframe "1h" > "15m" -> rejected
    with pytest.raises(InvalidExprError, match="Sub-base"):
        s_tf.inspect(timeframe="1h")

    # Execution timeframe equal to .tf("15m") -> allowed and deduplicated
    assert s_tf.inspect(timeframe="15m").timeframes == ("15m",)
    # Execution timeframe "5m" < "15m" -> valid
    assert s_tf.inspect(timeframe="5m").timeframes == ("5m", "15m")

    # Mode B every="15m": finer than "1h" rejected, equal to "15m" accepted
    s_every = Strategy("sub_every").weights(close.lag(1), every="15m")
    with pytest.raises(InvalidExprError, match="every="):
        s_every.inspect(timeframe="1h")
    assert s_every.inspect(timeframe="15m").timeframes == ("15m",)


# --- 5. Instrument Alias Mapping & Reference Feed Separation ---


def test_resolve_instrument_map_and_validation() -> None:
    seq_map = resolve_instrument_map(["BTCUSDT.BINANCE", InstrumentId.from_str("ETHUSDT.BINANCE")])
    assert seq_map["BTCUSDT"] == InstrumentId.from_str("BTCUSDT.BINANCE")
    assert seq_map["ETHUSDT"] == InstrumentId.from_str("ETHUSDT.BINANCE")

    dict_map = resolve_instrument_map(
        {"BTC": "BTCUSDT-PERP.BINANCE", "ETH": "ETHUSDT-PERP.BINANCE"}
    )
    assert str(dict_map["BTC"]) == "BTCUSDT-PERP.BINANCE"

    with pytest.raises(CompilationError, match="Ambiguous"):
        resolve_instrument_map(["BTCUSDT.BINANCE", "BTCUSDT.BYBIT"])
    with pytest.raises(CompilationError, match="Duplicate"):
        resolve_instrument_map({"A": "BTCUSDT.BINANCE", "B": "BTCUSDT.BINANCE"})
    with pytest.raises(CompilationError):
        resolve_instrument_map("BTCUSDT.BINANCE")
    with pytest.raises(CompilationError, match="empty"):
        resolve_instrument_map([])
    with pytest.raises(CompilationError, match="empty"):
        resolve_instrument_map({})
    with pytest.raises(CompilationError, match="Invalid Nautilus InstrumentId"):
        resolve_instrument_map(["BTCUSDT_NO_VENUE"])
    with pytest.raises(CompilationError, match="Unsupported instruments container"):
        resolve_instrument_map(cast("Any", {"BTCUSDT.BINANCE"}))
    with pytest.raises(CompilationError):
        resolve_instrument_map({"": "BTCUSDT.BINANCE"})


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

    # Excluded BTCUSDT -> ETHUSDT tradable, BTCUSDT reference_only
    plan = strat.inspect(
        timeframe="1h",
        instruments={"ETHUSDT": "ETHUSDT.BINANCE", "BTCUSDT": "BTCUSDT.BINANCE"},
    )
    assert plan.tradable_symbols == ("ETHUSDT",)
    assert plan.traded_symbols == ("ETHUSDT",)
    assert plan.reference_only_symbols == ("BTCUSDT",)
    assert plan.reference_symbols == ("BTCUSDT",)
    assert plan.warmup_by_tf == {"1h": 20, "4h": 200}

    # Explicit reference_only= separates BTCUSDT without .universe(exclude=...)
    no_excl = (
        Strategy("ref_only_kwarg")
        .long(enter=all_of(btc_regime, close > open_), exit=close < open_)
        .size(pct_equity=0.5)
    )
    plan_ref = no_excl.inspect(
        timeframe="1h",
        instruments=["ETHUSDT.BINANCE", "BTCUSDT.BINANCE"],
        reference_only=("BTCUSDT",),
    )
    assert plan_ref.tradable_symbols == ("ETHUSDT",)
    assert plan_ref.reference_only_symbols == ("BTCUSDT",)

    # Without instruments, passing symbol= still resolves traded_symbols and reference_symbols
    plan_sym = no_excl.inspect(timeframe="1h", symbol="ETHUSDT")
    assert plan_sym.traded_symbols == ("ETHUSDT",)
    assert plan_sym.reference_symbols == ("BTCUSDT",)
    # And without instruments or symbol, traded_symbols is empty tuple
    assert no_excl.inspect(timeframe="1h").traded_symbols == ()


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
    assert {(s.symbol_scope, s.is_per_symbol) for s in win20_slots} == {
        (None, True),
        ("BTCUSDT", False),
    }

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


def test_invalid_builder_inputs_and_enum_strings_rejected() -> None:
    with pytest.raises(InvalidExprError):
        Strategy("")
    with pytest.raises(InvalidExprError):
        Strategy("ok").named(" padded ")
    with pytest.raises(InvalidExprError, match="sequence of symbol strings"):
        Strategy("ok").universe(exclude=cast("Any", "BTCUSDT"))
    with pytest.raises(InvalidExprError):
        Strategy("ok").long(enter=close > open_, exit=close < open_, reenter=cast("Any", "bad"))
    with pytest.raises(InvalidExprError):
        Strategy("ok").long(
            enter=close > open_,
            exit=close < open_,
            on_opposite=cast("Any", "flip"),
        )
    with pytest.raises(InvalidExprError):
        Strategy("ok").stop_loss(pct=0.02, sl_anchor=cast("Any", "mid"))
    with pytest.raises(InvalidExprError):
        Strategy("ok").stop_loss(pct=0.02, ref=cast("Any", "close"))
    with pytest.raises(InvalidExprError):
        Strategy("ok").stop_loss(pct=0.02, cooldown=cast("Any", "never"))
    with pytest.raises(InvalidExprError, match="bool"):
        Strategy("ok").take_profit(pct=0.02, dynamic=cast("Any", 1))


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
