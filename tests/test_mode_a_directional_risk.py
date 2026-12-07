"""Unit and BacktestEngine tests for directional Mode-A stop_loss, take_profit, and max_hold."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType, PositionSide

from conftest import HOUR_NS, T0_NS, make_bar_df, make_bars, make_linear_perp, run_engine
from naughty.compiler import LifecycleFSM, LifecycleState, NaughtyStrategy, compile_strategy
from naughty.compiler.lifecycle import FrozenRiskSpec, LifecycleActionKind
from naughty.expr import ExprKey, InvalidExprError, as_expr, close, high, low, volume, when
from naughty.live import verify_parity
from naughty.live.parity import _attach_lifecycle_recorder
from naughty.runner import PRESET_VENUES, build_synthetic_instrument
from naughty.strategy import (
    Order,
    PriceRule,
    PriceRuleKind,
    StopAnchor,
    StopLossSpec,
    Strategy,
    parse_duration,
)
from naughty.ta import atr, sma


def _make_bi_base(name: str = "bi") -> Strategy:
    return (
        Strategy(name)
        .long(enter=close > 105.0, exit=close < 95.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close > 105.0, reenter="on_reset")
        .size(pct_equity=0.20)
    )


# --- 1. Builder, Validation & Plan Interning Tests ---


def test_directional_stop_loss_validation_errors() -> None:
    base = _make_bi_base("sl_val")

    # Mixing shared and directional kwargs is forbidden
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.stop_loss(pct=0.02, long_pct=0.03)
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.stop_loss(offset=2.0, short_offset=3.0)
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.stop_loss(at=95.0, long_at=94.0)
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.stop_loss(pct=0.02, long=PriceRule(PriceRuleKind.PCT, as_expr(0.03)))

    # Multiple specifiers for one side are forbidden
    with pytest.raises(InvalidExprError, match="exactly one"):
        base.stop_loss(long_pct=0.02, long_offset=1.0)
    with pytest.raises(InvalidExprError, match="exactly one"):
        base.stop_loss(short_pct=0.02, short_at=105.0)
    with pytest.raises(InvalidExprError, match="cannot combine long="):
        base.stop_loss(long=PriceRule(PriceRuleKind.PCT, as_expr(0.02)), long_pct=0.03)
    with pytest.raises(InvalidExprError, match="cannot combine short="):
        base.stop_loss(short=PriceRule(PriceRuleKind.PCT, as_expr(0.02)), short_offset=1.0)

    # Wrong type for long=/short= and negative literal distance
    with pytest.raises(InvalidExprError, match="must be a PriceRule"):
        base.stop_loss(long=0.02)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InvalidExprError, match="Negative literal"):
        base.stop_loss(long_pct=-0.02)
    with pytest.raises(InvalidExprError, match="Negative literal"):
        base.stop_loss(short_offset=-1.5)

    # Empty call still rejected
    with pytest.raises(InvalidExprError, match="exactly one"):
        base.stop_loss()

    # Mode B options (ref/cooldown) rejected on directional Mode-A stop_loss
    with pytest.raises(InvalidExprError, match="only valid in Mode B"):
        base.stop_loss(long_pct=0.02, ref="avg_entry").inspect()
    with pytest.raises(InvalidExprError, match="only valid in Mode B"):
        base.stop_loss(short_pct=0.04, cooldown="on_sign_flip").inspect()


def test_directional_take_profit_and_max_hold_validation_errors() -> None:
    base = _make_bi_base("tp_mh_val")

    # take_profit: mixing shared + directional, multiple per side, non-PriceRule, bad dynamic
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.take_profit(pct=0.05, long_pct=0.03)
    with pytest.raises(InvalidExprError, match="cannot mix shared"):
        base.take_profit(at=110.0, short_at=90.0)
    with pytest.raises(InvalidExprError, match="exactly one"):
        base.take_profit(long_pct=0.03, long_at=105.0)
    with pytest.raises(InvalidExprError, match="cannot combine short="):
        base.take_profit(short=PriceRule(PriceRuleKind.PCT, as_expr(0.04)), short_pct=0.05)
    with pytest.raises(InvalidExprError, match="must be a PriceRule"):
        base.take_profit(short=0.05)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InvalidExprError, match="dynamic"):
        base.take_profit(long_pct=0.03, dynamic="yes")  # ty: ignore[invalid-argument-type]

    # max_hold: mixing positional + directional, empty, invalid duration
    with pytest.raises(InvalidExprError, match="cannot combine positional"):
        base.max_hold("10b", long="5b")
    with pytest.raises(InvalidExprError, match="cannot combine positional"):
        base.max_hold("10b", short="15b")
    with pytest.raises(InvalidExprError, match="requires either duration"):
        base.max_hold()
    with pytest.raises(InvalidExprError, match="strictly positive"):
        base.max_hold(long="0b")
    with pytest.raises(InvalidExprError, match="Invalid duration"):
        base.max_hold(short="bad")

    # Overwriting shared <-> directional resets the opposite representation cleanly
    s1 = base.stop_loss(pct=0.02).stop_loss(long_pct=0.03, short_pct=0.05)
    assert s1.stop_loss_spec is None
    assert s1.long_stop_loss_spec is not None and s1.short_stop_loss_spec is not None
    s2 = s1.stop_loss(pct=0.04)
    assert s2.stop_loss_spec is not None
    assert s2.long_stop_loss_spec is None and s2.short_stop_loss_spec is None

    s3 = base.max_hold("10b").max_hold(long="5b", short="15b")
    assert s3.max_hold_spec is None
    assert s3.long_max_hold_spec == parse_duration("5b")
    assert s3.short_max_hold_spec == parse_duration("15b")
    s4 = s3.max_hold("20b")
    assert s4.max_hold_spec == parse_duration("20b")
    assert s4.long_max_hold_spec is None and s4.short_max_hold_spec is None


def test_mode_b_rejects_directional_risk_rules() -> None:
    w_base = Strategy("mode_b_dir").weights(close.lag(1))

    with pytest.raises(InvalidExprError, match=r"Directional \.stop_loss"):
        w_base.stop_loss(long_pct=0.02).inspect()
    with pytest.raises(InvalidExprError, match=r"Directional \.stop_loss"):
        w_base.stop_loss(short_offset=1.0).inspect()
    with pytest.raises(InvalidExprError, match="take_profit"):
        w_base.take_profit(long_pct=0.05, short_pct=0.03).inspect()
    with pytest.raises(InvalidExprError, match="max_hold"):
        w_base.max_hold(long="5b", short="10b").inspect()

    # Shared Mode B emergency stop-loss remains untouched and valid
    plan_ok = w_base.stop_loss(pct=0.05).inspect()
    assert plan_ok.stop_loss_slot is not None
    assert plan_ok.stop_loss_long_slot is None
    assert plan_ok.stop_loss_short_slot is None


def test_risk_pct_and_sl_anchor_directional_validation() -> None:
    bi_risk = (
        Strategy("bi_risk").long(enter=close > 105.0).short(enter=close < 95.0).size(risk_pct=0.01)
    )

    # Missing short SL when short_rule is configured
    with pytest.raises(InvalidExprError, match="short"):
        bi_risk.stop_loss(long_pct=0.02).inspect()

    # Missing long SL when long_rule is configured
    with pytest.raises(InvalidExprError, match="long"):
        bi_risk.stop_loss(short_pct=0.04).inspect()

    # Both sides covered passes
    plan = bi_risk.stop_loss(long_pct=0.02, short_pct=0.04).inspect()
    assert plan.stop_loss_long_slot is not None
    assert plan.stop_loss_short_slot is not None

    # One-sided strategy with matching directional SL passes under risk_pct
    long_only_plan = (
        Strategy("long_only_risk")
        .long(enter=close > 105.0)
        .size(risk_pct=0.01)
        .stop_loss(long_pct=0.02)
        .inspect()
    )
    assert long_only_plan.stop_loss_long_slot is not None
    assert long_only_plan.stop_loss_short_slot is None

    short_only_plan = (
        Strategy("short_only_risk")
        .short(enter=close < 95.0)
        .size(risk_pct=0.01)
        .stop_loss(short_pct=0.04)
        .inspect()
    )
    assert short_only_plan.stop_loss_short_slot is not None
    assert short_only_plan.stop_loss_long_slot is None

    # sl_anchor='limit_price' rejected if a side with SL uses Order.market()
    mixed_orders = (
        Strategy("mixed_anchor")
        .long(enter=close > 105.0, order=Order.limit(pct=0.001))
        .short(enter=close < 95.0, order=Order.market())
        .size(pct_equity=0.20)
    )
    with pytest.raises(InvalidExprError, match=r"short side uses Order\.market"):
        mixed_orders.stop_loss(long_pct=0.02, short_pct=0.05, sl_anchor="limit_price").inspect()

    # If only long has SL with sl_anchor='limit_price' and long uses Order.limit, it is valid!
    ok_mixed = mixed_orders.stop_loss(long_pct=0.02, sl_anchor="limit_price").inspect()
    assert ok_mixed.stop_loss_long_slot is not None
    assert ok_mixed.stop_loss_short_slot is None


def test_strategy_plan_slots_cse_and_str_rendering() -> None:
    atr_expr = atr(14)
    strat = (
        _make_bi_base("plan_cse")
        .stop_loss(long_offset=atr_expr * 1.5, short_offset=atr_expr * 3.0)
        .take_profit(
            long=PriceRule(PriceRuleKind.OFFSET, atr_expr * 2.5),
            short=PriceRule(PriceRuleKind.OFFSET, atr_expr * 4.0),
        )
        .max_hold(long="6b", short="18b")
    )
    plan = strat.inspect(timeframe="1h")
    assert plan.stop_loss_slot is None
    assert plan.take_profit_slot is None
    assert plan.stop_loss_long_slot is not None
    assert plan.stop_loss_short_slot is not None
    assert plan.take_profit_long_slot is not None
    assert plan.take_profit_short_slot is not None

    # Verify CSE deduplicated the shared atr(14) node across all 4 directional rules
    atr_key = ExprKey(atr_expr)
    atr_slots = [s for s in plan.slots if ExprKey(s.expr) == atr_key]
    assert len(atr_slots) == 1

    rendered = str(plan)
    assert f"stop_loss.long=#{plan.stop_loss_long_slot}" in rendered
    assert f"stop_loss.short=#{plan.stop_loss_short_slot}" in rendered
    assert f"take_profit.long=#{plan.take_profit_long_slot}" in rendered
    assert f"take_profit.short=#{plan.take_profit_short_slot}" in rendered


def test_directional_risk_rejects_bool_zero_nonfinite_and_direct_dataclass_bypass() -> None:
    """Verify bool, <= 0, NaN/Inf literals and direct Strategy/__post_init__ bypasses fail fast."""
    base = _make_bi_base("strict_val")

    # 1. bool disguised as int rejected everywhere
    for bad_bool in (True, False):
        with pytest.raises(InvalidExprError):
            base.stop_loss(long_pct=cast("Any", bad_bool))
        with pytest.raises(InvalidExprError):
            base.stop_loss(short_offset=cast("Any", bad_bool))
        with pytest.raises(InvalidExprError):
            base.take_profit(long_at=cast("Any", bad_bool))
        with pytest.raises(InvalidExprError):
            base.max_hold(cast("Any", bad_bool))
        with pytest.raises(InvalidExprError):
            base.max_hold(long=cast("Any", bad_bool))

    # 2. Zero / <= 0 literals rejected on stop_loss, take_profit, trailing_stop, StopLossSpec
    for bad_sl_kw in (
        {"pct": 0.0},
        {"offset": 0},
        {"at": 0.0},
        {"at": -5.0},
        {"long_pct": 0.0},
        {"short_offset": 0.0},
        {"long_at": 0.0},
        {"short_at": -10.0},
        {"long": PriceRule(PriceRuleKind.PCT, as_expr(0.0))},
        {"short": PriceRule(PriceRuleKind.AT, as_expr(-1.0))},
    ):
        with pytest.raises(InvalidExprError):
            base.stop_loss(**cast("Any", bad_sl_kw))

    for bad_tp_kw in (
        {"pct": 0.0},
        {"offset": 0},
        {"at": 0.0},
        {"at": -5.0},
        {"long_pct": 0.0},
        {"short_offset": 0.0},
        {"long_at": 0.0},
        {"short_at": -10.0},
        {"long": PriceRule(PriceRuleKind.OFFSET, as_expr(0.0))},
    ):
        with pytest.raises(InvalidExprError):
            base.take_profit(**cast("Any", bad_tp_kw))

    with pytest.raises(InvalidExprError):
        base.trailing_stop(pct=0.0)
    with pytest.raises(InvalidExprError):
        base.trailing_stop(offset=0.0)
    with pytest.raises(InvalidExprError):
        StopLossSpec(rule=PriceRule(PriceRuleKind.PCT, as_expr(0.0)))

    # 3. NaN / +-Inf rejected both as Python scalars and wrapped in as_expr(...)
    for non_fin in (math.nan, math.inf, -math.inf):
        with pytest.raises(InvalidExprError):
            base.stop_loss(long_pct=non_fin)
        with pytest.raises(InvalidExprError):
            base.stop_loss(short_pct=as_expr(non_fin))
        with pytest.raises(InvalidExprError):
            base.take_profit(long_offset=non_fin)
        with pytest.raises(InvalidExprError):
            base.take_profit(short_at=as_expr(non_fin))

    # 4. Direct Strategy(...) / replace(...) construction enforces runtime type & conflict guards
    valid_sl = StopLossSpec(rule=PriceRule(PriceRuleKind.PCT, as_expr(0.02)))
    valid_tp = PriceRule(PriceRuleKind.PCT, as_expr(0.04))
    valid_mh = parse_duration("5b")

    with pytest.raises(InvalidExprError, match="long_stop_loss_spec must be StopLossSpec"):
        replace(base, long_stop_loss_spec=cast("Any", "0.02"))
    with pytest.raises(InvalidExprError, match="short_stop_loss_spec must be StopLossSpec"):
        replace(base, short_stop_loss_spec=cast("Any", valid_tp))
    with pytest.raises(InvalidExprError, match="long_take_profit_rule must be PriceRule"):
        replace(base, long_take_profit_rule=cast("Any", 0.04))
    with pytest.raises(InvalidExprError, match="take_profit_dynamic must be a bool"):
        replace(base, take_profit_dynamic=cast("Any", 1))
    with pytest.raises(InvalidExprError, match="long_max_hold_spec must be DurationSpec"):
        replace(base, long_max_hold_spec=cast("Any", "5b"))
    with pytest.raises(InvalidExprError, match="short_max_hold_spec must be DurationSpec"):
        replace(base, short_max_hold_spec=cast("Any", 5))
    with pytest.raises(InvalidExprError, match="cannot combine shared stop_loss_spec"):
        replace(base, stop_loss_spec=valid_sl, long_stop_loss_spec=valid_sl)
    with pytest.raises(InvalidExprError, match="cannot combine shared take_profit_rule"):
        replace(base, take_profit_rule=valid_tp, short_take_profit_rule=valid_tp)
    with pytest.raises(InvalidExprError, match="cannot combine shared max_hold_spec"):
        replace(base, max_hold_spec=valid_mh, long_max_hold_spec=valid_mh)


# --- 2. BacktestEngine Execution Tests ---


def test_bidirectional_asymmetric_stop_loss_and_risk_pct_sizing() -> None:
    """Verify directional SL triggers and risk_pct sizing per side (long 2% vs short 5% expr)."""
    inst = make_linear_perp("SOLUSDT")
    # Bar 1: close=100 (flat)
    # Bar 2: close=106 -> long enter (entry ~106). Long SL = 2% -> 103.88.
    # Bar 3: low=102 -> long SL triggers at 103.88!
    # Bar 4: close=100 (reset long signal)
    # Bar 5: close=94 -> short enter (entry ~94). Short SL expr = 0.05 -> 98.70.
    # Bar 6: high=99.5 -> short SL triggers at 98.70!
    rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 100.0, 107.0, 100.0, 106.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 106.0, 106.5, 102.0, 102.5, 1000.0),
        (T0_NS + 4 * HOUR_NS, 102.5, 103.0, 99.5, 100.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 100.5, 93.5, 94.0, 1000.0),
        (T0_NS + 6 * HOUR_NS, 94.0, 99.5, 93.8, 99.0, 1000.0),
    ]
    bars = make_bars(inst, rows)

    short_sl_expr = as_expr(0.05) * (close / close)  # dynamic float Expr evaluating to 0.05
    spec = (
        Strategy("asym_sl_risk")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.02, short_pct=short_sl_expr)
    )
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res = run_engine(compiled, instruments=[inst], bars=bars, capital=100_000.0)

    assert res["diagnostics"]["stop_hits"] == 2
    positions = res["positions"]
    assert len(positions) == 2

    long_pos, short_pos = positions[0], positions[1]
    assert long_pos.side is PositionSide.FLAT or long_pos.entry is OrderSide.BUY
    assert long_pos.entry is OrderSide.BUY
    assert short_pos.entry is OrderSide.SELL

    # Verify exact stop prices (long 2% below 106 = 103.88, short 5% above 94 = 98.70)
    assert float(long_pos.avg_px_open) == pytest.approx(106.0, abs=0.05)
    assert float(long_pos.avg_px_close) == pytest.approx(106.0 * 0.98, abs=0.05)
    assert float(short_pos.avg_px_open) == pytest.approx(94.0, abs=0.05)
    assert float(short_pos.avg_px_close) == pytest.approx(94.0 * 1.05, abs=0.05)

    # Verify risk_pct sizing used each side's own stop distance:
    # Long: risk=$1000 / (106*0.02=2.12) = 471.69 -> ~471.6 qty
    # Short: equity ~$99,000, risk=~$990 / (94*0.05=4.70) = ~210.6 qty
    long_qty = float(long_pos.peak_qty.as_double())
    short_qty = float(short_pos.peak_qty.as_double())
    assert long_qty == pytest.approx(1000.0 / (106.0 * 0.02), rel=0.02)
    assert short_qty < long_qty * 0.55
    assert short_qty == pytest.approx((100_000.0 - 1000.0) * 0.01 / (94.0 * 0.05), rel=0.03)


def test_one_sided_stop_loss_leaves_other_side_unprotected() -> None:
    """Verify stop_loss(long_pct=0.03) protects longs while short runs with sl_kind=None."""
    inst = make_linear_perp("SOLUSDT")
    # Bar 1: close=106 -> long enters, SL=102.82
    # Bar 2: low=101 -> long stopped out at 102.82
    # Bar 3: close=94 -> short enters (NO SL!)
    # Bar 4: high=108, close=100 -> would have stopped a 3% SL, but short has no SL!
    # Bar 5: close=90 -> short exits on signal (close < 92)
    rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 107.0, 100.0, 106.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 106.0, 106.5, 101.0, 102.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 102.0, 102.0, 93.5, 94.0, 1000.0),
        (T0_NS + 4 * HOUR_NS, 94.0, 108.0, 94.0, 100.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 100.5, 89.0, 90.0, 1000.0),
    ]
    spec = (
        Strategy("one_sided_sl")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=(close < 95.0) & (close > 92.0), exit=close < 92.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .stop_loss(long_pct=0.03)
    )
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res = run_engine(compiled, instruments=[inst], bars=make_bars(inst, rows))

    assert res["diagnostics"]["stop_hits"] == 1
    assert res["diagnostics"]["signal_exits"] == 1
    assert len(res["positions"]) == 2
    stop_orders = [o for o in res["orders"] if o.order_type is OrderType.STOP_MARKET]
    # Only one stop order (SELL to close the long), zero BUY stops for short
    assert len(stop_orders) == 1
    assert stop_orders[0].side is OrderSide.SELL


def test_bidirectional_asymmetric_take_profit_static_and_dynamic() -> None:
    """Verify directional take_profit in both static and dynamic=True modes."""
    inst = make_linear_perp("SOLUSDT")

    # 1. Static directional take_profit: long_pct=0.04 (104), short_pct=0.08 (92)
    rows_static = [
        (T0_NS + 1 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 100.0, 105.0, 100.0, 104.5, 1000.0),  # long enters at ~104.5
        (T0_NS + 3 * HOUR_NS, 104.5, 110.0, 104.0, 109.0, 1000.0),  # long TP at 104.5*1.04=108.68
        (T0_NS + 4 * HOUR_NS, 109.0, 109.0, 99.0, 100.0, 1000.0),  # flat
        (T0_NS + 5 * HOUR_NS, 100.0, 100.0, 95.0, 95.5, 1000.0),  # short enters at ~95.5
        (T0_NS + 6 * HOUR_NS, 95.5, 96.0, 91.0, 91.5, 1000.0),  # 4% drop NOT enough for 8% TP
        (T0_NS + 7 * HOUR_NS, 91.5, 92.0, 87.0, 87.5, 1000.0),  # short TP at 95.5*0.92=87.86
    ]
    spec_static = (
        Strategy("asym_tp_static")
        .long(enter=(close > 103.0) & (close < 106.0), exit=close < 1.0, reenter="on_reset")
        .short(enter=(close < 97.0) & (close > 94.0), exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .take_profit(long_pct=0.04, short_pct=0.08)
    )
    compiled_s = compile_strategy(spec_static, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res_s = run_engine(compiled_s, instruments=[inst], bars=make_bars(inst, rows_static))
    assert res_s["diagnostics"]["tp_hits"] == 2
    assert len(res_s["positions"]) == 2
    assert float(res_s["positions"][0].avg_px_close) == pytest.approx(104.5 * 1.04, abs=0.05)
    assert float(res_s["positions"][1].avg_px_close) == pytest.approx(95.5 * 0.92, abs=0.05)

    # 2. Dynamic directional take_profit (dynamic=True):
    # Long enters at Bar 2 (close=105) with dynamic long_at=sma(2) + 4.0 -> initial TP=106.5 (>105).
    # Bar 3: close=105.5 -> sma(2)=105.25 -> long_at=109.25 (modifies resting TP order!).
    # Bar 4: close=110.0 -> sma(2)=107.75 -> long_at=111.75? Better: use tightening dynamic pct!
    # Let's test BOTH dynamic long_pct/short_pct AND dynamic long_at/short_at!
    rows_dyn = [
        (T0_NS + 1 * HOUR_NS, 100.0, 100.5, 99.5, 100.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 100.0, 106.0, 100.0, 105.0, 1000.0),  # long enters at 105
        # Bar 3: close=106.5 -> long_pct tightens to 0.01 => tp=106.05 <= 106.5 -> dynamic TP hit!
        (T0_NS + 3 * HOUR_NS, 105.0, 107.0, 104.8, 106.5, 1000.0),
        (T0_NS + 4 * HOUR_NS, 106.5, 106.5, 99.5, 100.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 100.0, 94.0, 94.5, 1000.0),  # short enters at 94.5
        # Bar 6: close=92.5 -> short_pct still 0.10 (tp=85.05) -> NOT hit yet
        (T0_NS + 6 * HOUR_NS, 94.5, 94.8, 92.2, 92.5, 1000.0),
        # Bar 7: close=91.0 -> short_pct tightens to 0.03 (tp=91.665 >= 91.0) -> dynamic TP hit!
        (T0_NS + 7 * HOUR_NS, 92.5, 92.8, 90.8, 91.0, 1000.0),
    ]
    spec_dyn = (
        Strategy("asym_tp_dynamic")
        .long(enter=(close > 104.0) & (close < 105.5), exit=close < 1.0, reenter="on_reset")
        .short(enter=(close < 95.0) & (close > 94.0), exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .take_profit(
            long_pct=when(close > 106.0, 0.01).otherwise(0.10),
            short_pct=when(close < 91.5, 0.03).otherwise(0.10),
            dynamic=True,
        )
    )
    compiled_d = compile_strategy(spec_dyn, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res_d = run_engine(compiled_d, instruments=[inst], bars=make_bars(inst, rows_dyn))
    assert res_d["diagnostics"]["tp_hits"] == 2
    assert len(res_d["positions"]) == 2
    assert res_d["positions"][0].entry is OrderSide.BUY
    assert res_d["positions"][1].entry is OrderSide.SELL
    assert int(res_d["positions"][0].ts_closed) == T0_NS + 3 * HOUR_NS
    assert int(res_d["positions"][1].ts_closed) == T0_NS + 7 * HOUR_NS

    # 3. Dynamic directional take_profit with moving price level (long_at / short_at)
    # Bar 2: close=105, sma(2)=102.5, long_at=sma(2)+4=106.5 (>105 valid!)
    # Bar 3: close=106, sma(2)=105.5, long_at=109.5 (modifies TP order; not hit yet)
    # Bar 4: close=115, sma(2)=110.5, long_at=114.5 <= 115 -> hits dynamic long_at!
    rows_dyn_at = [
        (T0_NS + 1 * HOUR_NS, 100.0, 100.5, 99.5, 100.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 100.0, 105.5, 100.0, 105.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 105.0, 106.2, 104.8, 106.0, 1000.0),
        (T0_NS + 4 * HOUR_NS, 106.0, 115.2, 105.8, 115.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 115.0, 115.0, 99.5, 100.0, 1000.0),
        # Bar 6: close=94, sma(2)=97, short_at=sma(2)-5=92 (<94 valid!)
        (T0_NS + 6 * HOUR_NS, 100.0, 100.0, 93.8, 94.0, 1000.0),
        # Bar 7: close=93, sma(2)=93.5, short_at=88.5 (modifies TP; not hit)
        (T0_NS + 7 * HOUR_NS, 94.0, 94.2, 92.8, 93.0, 1000.0),
        # Bar 8: close=80, sma(2)=86.5, short_at=81.5 >= 80 -> hits dynamic short_at!
        (T0_NS + 8 * HOUR_NS, 93.0, 93.2, 79.8, 80.0, 1000.0),
    ]
    spec_dyn_at = (
        Strategy("asym_tp_dynamic_at")
        .long(enter=(close > 104.0) & (close < 105.5), exit=close < 1.0, reenter="on_reset")
        .short(enter=(close < 95.0) & (close > 93.5), exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .take_profit(long_at=sma(close, 2) + 4.0, short_at=sma(close, 2) - 5.0, dynamic=True)
    )
    compiled_da = compile_strategy(spec_dyn_at, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res_da = run_engine(compiled_da, instruments=[inst], bars=make_bars(inst, rows_dyn_at))
    assert res_da["diagnostics"]["tp_hits"] == 2
    assert len(res_da["positions"]) == 2
    assert res_da["positions"][0].entry is OrderSide.BUY
    assert res_da["positions"][1].entry is OrderSide.SELL


def test_bidirectional_asymmetric_max_hold_bars_wall_and_one_sided() -> None:
    """Verify directional max_hold for bars (long='5b', short='15b'), wall-clock, and one-sided."""
    inst = make_linear_perp("SOLUSDT")
    # Build 30 1h bars:
    # Bar 1: close=106 -> long enters at Bar 1
    # Bars 2..9: close=100 -> long closes at Bar 1 + 5 = Bar 6 (duration = 5h)
    # Bar 10: close=94 -> short enters at Bar 10
    # Bars 11..28: close=100 -> short closes at Bar 10 + 15 = Bar 25 (duration = 15h)
    rows: list[tuple[int, float, float, float, float, float]] = []
    for i in range(1, 31):
        c = 106.0 if i == 1 else (94.0 if i == 10 else 100.0)
        rows.append((T0_NS + i * HOUR_NS, c, c + 0.5, c - 0.5, c, 1000.0))
    bars = make_bars(inst, rows)

    # 1. Bar-count directional max_hold(long="5b", short="15b")
    spec_bars = (
        Strategy("dir_mh_bars")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .max_hold(long="5b", short="15b")
    )
    res_bars = run_engine(
        compile_strategy(spec_bars, instruments={"SOLUSDT": inst.id}, timeframe="1h"),
        instruments=[inst],
        bars=bars,
    )
    assert res_bars["diagnostics"]["max_hold_exits"] == 2
    assert len(res_bars["positions"]) == 2
    assert res_bars["positions"][0].entry is OrderSide.BUY
    assert int(res_bars["positions"][0].duration_ns) == 5 * HOUR_NS
    assert res_bars["positions"][1].entry is OrderSide.SELL
    assert int(res_bars["positions"][1].duration_ns) == 15 * HOUR_NS

    # 2. Mixed bar-count + wall-clock: max_hold(long="3h", short="7b")
    spec_mixed = (
        Strategy("dir_mh_mixed")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .max_hold(long="3h", short="7b")
    )
    res_mixed = run_engine(
        compile_strategy(spec_mixed, instruments={"SOLUSDT": inst.id}, timeframe="1h"),
        instruments=[inst],
        bars=bars,
    )
    assert res_mixed["diagnostics"]["max_hold_exits"] == 2
    assert int(res_mixed["positions"][0].duration_ns) == 3 * HOUR_NS
    assert int(res_mixed["positions"][1].duration_ns) == 7 * HOUR_NS

    # 3. One-sided max_hold(long="4b"): long closes at 4h, short is NOT closed by max_hold!
    spec_one = (
        Strategy("dir_mh_one_sided")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .max_hold(long="4b")
    )
    res_one = run_engine(
        compile_strategy(spec_one, instruments={"SOLUSDT": inst.id}, timeframe="1h"),
        instruments=[inst],
        bars=bars,
    )
    assert res_one["diagnostics"]["max_hold_exits"] == 1
    assert len(res_one["positions"]) == 2
    assert int(res_one["positions"][0].duration_ns) == 4 * HOUR_NS
    assert not res_one["positions"][1].is_closed


def test_bidirectional_limit_price_anchor_brackets_and_risk_pct() -> None:
    """Verify sl_anchor='limit_price' contingent brackets with asymmetric long/short SL & TP."""
    inst = make_linear_perp("SOLUSDT")
    # Bar 1: close=106 -> long limit submitted at 106*(1-0.01)=104.94, SL=104.94*0.98=102.84,
    #        TP=104.94*1.04=109.14.
    # Bar 2: low=104.5, high=105.5 -> fills long limit at 104.94!
    # Bar 3: high=109.5 -> hits long TP at 109.14!
    # Bar 4: close=94 -> short limit submitted at 94*(1+0.01)=94.94, SL=94.94*1.05=99.69,
    #        TP=94.94*0.90=85.45.
    # Bar 5: high=95.5, low=94.5 -> fills short limit at 94.94!
    # Bar 6: high=100.5 -> hits short SL at 99.69!
    rows = [
        (T0_NS + 1 * HOUR_NS, 105.0, 107.0, 105.0, 106.0, 10_000.0),
        (T0_NS + 2 * HOUR_NS, 105.5, 105.5, 104.5, 105.0, 10_000.0),
        (T0_NS + 3 * HOUR_NS, 105.0, 109.5, 105.0, 108.0, 10_000.0),
        (T0_NS + 4 * HOUR_NS, 100.0, 100.0, 93.5, 94.0, 10_000.0),
        (T0_NS + 5 * HOUR_NS, 94.5, 95.5, 94.5, 95.0, 10_000.0),
        (T0_NS + 6 * HOUR_NS, 95.0, 100.5, 94.8, 100.0, 10_000.0),
    ]
    spec = (
        Strategy("dir_limit_brackets")
        .long(
            enter=close > 105.0,
            exit=close < 1.0,
            order=Order.limit(pct=0.01),
            reenter="on_reset",
        )
        .short(
            enter=close < 95.0,
            exit=close > 999.0,
            order=Order.limit(pct=0.01),
            reenter="on_reset",
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.02, short_pct=0.05, sl_anchor="limit_price")
        .take_profit(long_pct=0.04, short_pct=0.10)
    )
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res = run_engine(compiled, instruments=[inst], bars=make_bars(inst, rows), capital=100_000.0)

    assert res["diagnostics"]["tp_hits"] == 1
    assert res["diagnostics"]["stop_hits"] == 1
    assert len(res["positions"]) == 2

    long_pos, short_pos = res["positions"][0], res["positions"][1]
    assert long_pos.entry is OrderSide.BUY
    assert short_pos.entry is OrderSide.SELL
    assert float(long_pos.avg_px_open) == pytest.approx(106.0 * 0.99, abs=0.05)
    assert float(long_pos.avg_px_close) == pytest.approx(106.0 * 0.99 * 1.04, abs=0.05)
    assert float(short_pos.avg_px_open) == pytest.approx(94.0 * 1.01, abs=0.05)
    assert float(short_pos.avg_px_close) == pytest.approx(94.0 * 1.01 * 1.05, abs=0.05)

    # Confirm asymmetric risk_pct sizing on the limit-anchored brackets
    assert float(short_pos.peak_qty.as_double()) < float(long_pos.peak_qty.as_double()) * 0.6


def test_precomputed_vs_streaming_parity_directional_risk() -> None:
    """Verify precomputed backtest tape and streaming tape produce identical results."""
    inst = make_linear_perp("SOLUSDT")
    rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 100.0, 107.0, 100.0, 106.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 106.0, 106.5, 102.0, 102.5, 1000.0),
        (T0_NS + 4 * HOUR_NS, 102.5, 103.0, 99.5, 100.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 100.5, 93.5, 94.0, 1000.0),
        (T0_NS + 6 * HOUR_NS, 94.0, 94.5, 90.0, 90.5, 1000.0),
        (T0_NS + 7 * HOUR_NS, 90.5, 91.0, 88.0, 88.5, 1000.0),
    ]
    bars = make_bars(inst, rows)
    spec = (
        Strategy("dir_parity")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=(high - low) / close * 0.5, short_pct=as_expr(0.06))
        .take_profit(long_pct=0.04, short_pct=0.05, dynamic=True)
        .max_hold(long="4b", short="10b")
    )

    strat_stream = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res_stream = run_engine(strat_stream, instruments=[inst], bars=bars)

    strat_precomp = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    ts_arr = [r[0] for r in rows]

    quant = {
        ("SOLUSDT", "1h"): (
            np.array(ts_arr, dtype=np.int64),
            np.array([r[1] for r in rows], dtype=np.float64),
            np.array([r[2] for r in rows], dtype=np.float64),
            np.array([r[3] for r in rows], dtype=np.float64),
            np.array([r[4] for r in rows], dtype=np.float64),
            np.array([r[5] for r in rows], dtype=np.float64),
            {},
        )
    }
    assert strat_precomp.naughty_precompute_backtest_tape(quant) is True
    res_precomp = run_engine(strat_precomp, instruments=[inst], bars=bars)

    assert res_precomp["diagnostics"] == res_stream["diagnostics"]
    assert len(res_precomp["positions"]) == len(res_stream["positions"]) == 2
    for p_pre, p_str in zip(res_precomp["positions"], res_stream["positions"], strict=True):
        assert p_pre.entry == p_str.entry
        assert float(p_pre.peak_qty.as_double()) == pytest.approx(float(p_str.peak_qty.as_double()))
        assert float(p_pre.avg_px_close) == pytest.approx(float(p_str.avg_px_close))


def test_directional_max_hold_and_frozen_risk_persistence_round_trip() -> None:
    """Verify LifecycleFSM & on_save/on_load preserve directional hold limits & frozen risk."""
    inst = make_linear_perp("SOLUSDT")
    spec = (
        Strategy("dir_persist")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .stop_loss(long_pct=0.02, short_pct=0.06)
        .take_profit(long_pct=0.04, short_pct=0.09, dynamic=True)
        .max_hold(long="3b", short="6b")
    )

    # Direct LifecycleFSM unit verification for both sides
    fsm = LifecycleFSM(
        symbol="SOLUSDT",
        long_rule=spec.long_rule,
        short_rule=spec.short_rule,
        max_hold=spec.max_hold_spec,
        long_max_hold=spec.long_max_hold_spec,
        short_max_hold=spec.short_max_hold_spec,
    )
    # Simulate open SELL position at t=1h with 4 bars already elapsed, then serialize & reload!
    s1 = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    lf1 = s1.lifecycle_fsms[0]
    lf1.begin_entry(
        side=OrderSide.SELL,
        entry_order_id=ClientOrderId("O-ENTRY-1"),
        ts_event=T0_NS + 1 * HOUR_NS,
        deadline_ns=None,
        frozen_risk=FrozenRiskSpec(
            sl_anchor=StopAnchor.FILL_PRICE,
            sl_kind=PriceRuleKind.PCT,
            sl_val=0.06,
            tp_kind=PriceRuleKind.PCT,
            tp_val=0.09,
        ),
    )
    lf1.on_entry_fill(fill_qty=10.0, fill_px=94.0, leaves_qty=0.0, ts_event=T0_NS + 1 * HOUR_NS)
    for k in range(2, 6):  # 4 bars elapsed (< 6b short limit, > 3b long limit!)
        dec, _ = lf1.on_step(
            ts_event=T0_NS + k * HOUR_NS,
            long_enter=False,
            long_exit=False,
            short_enter=False,
            short_exit=False,
        )
        assert dec.action is LifecycleActionKind.NONE
    assert lf1.ctx.hold_bars_elapsed == 4

    blob = s1.on_save()
    s2 = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    s2.on_load(blob)

    lf2 = s2.lifecycle_fsms[0]
    assert lf2.ctx.state is LifecycleState.OPEN_PROTECTED
    assert lf2.ctx.side is OrderSide.SELL
    assert lf2.ctx.hold_bars_elapsed == 4
    assert lf2.ctx.frozen_risk.sl_kind is PriceRuleKind.PCT
    assert math.isclose(lf2.ctx.frozen_risk.sl_val, 0.06)
    assert math.isclose(lf2.ctx.frozen_risk.tp_val, 0.09)

    # Bar 6 -> 5 bars elapsed (still NONE); Bar 7 -> 6 bars elapsed -> CLOSE_MAX_HOLD!
    dec5, _ = lf2.on_step(
        ts_event=T0_NS + 6 * HOUR_NS,
        long_enter=False,
        long_exit=False,
        short_enter=False,
        short_exit=False,
    )
    assert dec5.action is LifecycleActionKind.NONE
    dec6, _ = lf2.on_step(
        ts_event=T0_NS + 7 * HOUR_NS,
        long_enter=False,
        long_exit=False,
        short_enter=False,
        short_exit=False,
    )
    assert dec6.action is LifecycleActionKind.CLOSE_MAX_HOLD

    # Also check BUY side hits 3b limit cleanly on standalone FSM
    fsm.begin_entry(
        side=OrderSide.BUY,
        entry_order_id=ClientOrderId("O-ENTRY-2"),
        ts_event=T0_NS + 1 * HOUR_NS,
        deadline_ns=None,
        frozen_risk=FrozenRiskSpec(),
    )
    fsm.on_entry_fill(fill_qty=5.0, fill_px=106.0, leaves_qty=0.0, ts_event=T0_NS + 1 * HOUR_NS)
    for k in (2, 3):
        dec_b, _ = fsm.on_step(
            ts_event=T0_NS + k * HOUR_NS,
            long_enter=False,
            long_exit=False,
            short_enter=False,
            short_exit=False,
        )
        assert dec_b.action is LifecycleActionKind.NONE
    dec_b3, _ = fsm.on_step(
        ts_event=T0_NS + 4 * HOUR_NS,
        long_enter=False,
        long_exit=False,
        short_enter=False,
        short_exit=False,
    )
    assert dec_b3.action is LifecycleActionKind.CLOSE_MAX_HOLD


def test_direct_sign_flip_reverse_resets_directional_risk_and_hold_counter() -> None:
    """Verify LONG <-> SHORT sign flip without intermediate flat bar resets risk & hold state."""
    inst = make_linear_perp("SOLUSDT")
    # Long: SL=4%, TP=15%, max_hold=3b. Short: SL=10%, TP=20%, max_hold=5b.
    # Bar 1 (1h): close=102 (>101) -> opens LONG @ 102 (SL=97.92, qty sized on 4% SL ~ 245.1)
    # Bar 2 (2h): close=100.5 -> LONG held 1 bar (< 3b), low=99.5 > 97.92
    # Bar 3 (3h): close=98.5 (<99), low=98.3 > 97.92 -> REVERSE directly LONG -> SHORT @ 98.5!
    #             Short SL = 98.5*1.10 = 108.35, qty sized on 10% SL (~100), hold_bars_elapsed = 0!
    # Bars 4..7 (4h..7h): 4 bars held on SHORT (exceeds long='3b' limit, < short='5b' limit!),
    #             with high=104.0 on Bar 5 (exceeds a 4% long-sized SL 102.44, < short SL 108.35!).
    # Bar 8 (8h): 5th bar on SHORT -> hits short='5b' max_hold -> closes SHORT!
    rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 102.5, 100.0, 102.0, 2000.0),
        (T0_NS + 2 * HOUR_NS, 102.0, 102.5, 99.5, 100.5, 2000.0),
        (T0_NS + 3 * HOUR_NS, 100.5, 100.6, 98.3, 98.5, 2000.0),
        (T0_NS + 4 * HOUR_NS, 98.5, 100.5, 98.5, 100.0, 2000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 104.0, 99.8, 100.2, 2000.0),
        (T0_NS + 6 * HOUR_NS, 100.2, 100.8, 99.5, 100.0, 2000.0),
        (T0_NS + 7 * HOUR_NS, 100.0, 100.5, 99.5, 100.0, 2000.0),
        (T0_NS + 8 * HOUR_NS, 100.0, 100.5, 99.5, 100.0, 2000.0),
    ]
    spec = (
        Strategy("dir_sign_flip")
        .long(
            enter=close > 101.0,
            exit=close < 1.0,
            reenter="on_reset",
            on_opposite="reverse",
        )
        .short(
            enter=close < 99.0,
            exit=close > 999.0,
            reenter="on_reset",
            on_opposite="reverse",
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.04, short_pct=0.10)
        .take_profit(long_pct=0.15, short_pct=0.20)
        .max_hold(long="3b", short="5b")
    )
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res = run_engine(compiled, instruments=[inst], bars=make_bars(inst, rows), capital=100_000.0)

    assert res["diagnostics"]["signal_exits"] == 1
    assert res["diagnostics"]["stop_hits"] == 0
    assert res["diagnostics"]["max_hold_exits"] == 1
    assert len(res["positions"]) == 2

    long_pos, short_pos = res["positions"][0], res["positions"][1]
    assert long_pos.entry is OrderSide.BUY
    assert short_pos.entry is OrderSide.SELL
    assert int(long_pos.ts_closed) == int(short_pos.ts_opened) == T0_NS + 3 * HOUR_NS
    assert float(short_pos.avg_px_open) == pytest.approx(98.5, abs=0.05)
    assert int(short_pos.duration_ns) == 5 * HOUR_NS
    assert float(short_pos.peak_qty.as_double()) < float(long_pos.peak_qty.as_double()) * 0.45


def test_directional_max_hold_with_scale_out_runner_max_hold() -> None:
    """Verify hold_bars_elapsed counts from opened_ts_event under None/wall max_hold + scale_out."""
    inst = make_linear_perp("SOLUSDT")

    # 1. One-sided max_hold(long='5b') (SHORT has None) + scale_out(runner_max_hold='6b'):
    #    SHORT opens at Bar 1 (1h, close=94). Bars 2..3 (close=93): 2 bars elapsed before scale-out.
    #    Bar 4 (4h, close=89.5 <= 90): 3rd bar elapsed + scale_out trims 50%!
    #    Bars 5..6 (5h..6h): 4th & 5th bars elapsed.
    #    Bar 7 (7h): 6th bar elapsed from opened_ts_event (1h -> 7h = 6h) -> CLOSE_MAX_HOLD!
    rows_short = [
        (T0_NS + 1 * HOUR_NS, 95.0, 95.5, 93.8, 94.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 94.0, 94.2, 92.8, 93.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 93.0, 93.2, 92.8, 93.0, 1000.0),
        (T0_NS + 4 * HOUR_NS, 93.0, 93.2, 89.2, 89.5, 1000.0),
        (T0_NS + 5 * HOUR_NS, 89.5, 91.2, 89.4, 91.0, 1000.0),
        (T0_NS + 6 * HOUR_NS, 91.0, 91.2, 90.8, 91.0, 1000.0),
        (T0_NS + 7 * HOUR_NS, 91.0, 91.2, 90.8, 91.0, 1000.0),
        (T0_NS + 8 * HOUR_NS, 91.0, 91.2, 90.8, 91.0, 1000.0),
    ]
    spec_one_sided_so = (
        Strategy("one_sided_mh_runner")
        .long(enter=close > 105.0, exit=False, reenter="on_reset")
        .short(enter=close < 94.5, exit=False, reenter="on_reset")
        .size(qty=20.0)
        .max_hold(long="5b")
        .scale_out(
            fraction=0.5,
            long_target=112.0,
            short_target=90.0,
            runner_max_hold="6b",
        )
    )
    res_short = run_engine(
        compile_strategy(spec_one_sided_so, instruments={"SOLUSDT": inst.id}, timeframe="1h"),
        instruments=[inst],
        bars=make_bars(inst, rows_short),
    )
    assert res_short["diagnostics"]["scale_outs"] == 1
    assert res_short["diagnostics"]["max_hold_exits"] == 1
    assert len(res_short["positions"]) == 1
    assert res_short["positions"][0].is_closed
    assert int(res_short["positions"][0].duration_ns) == 6 * HOUR_NS

    # 2. Wall-clock max_hold(long='4h', short='20b') + scale_out(runner_max_hold='5b') on 1h bars:
    #    LONG opens at Bar 1 (1h, close=106). Bar 2 (2h, close=107): hold_bars_elapsed=1.
    #    Bar 3 (3h, close=110.5 >= 110): hold_bars_elapsed=2 + scale_out switches to runner '5b'.
    #    Bar 4 (4h) & Bar 5 (5h): hold_bars_elapsed=3, 4 (still open!).
    #    Bar 6 (6h): hold_bars_elapsed=5 -> CLOSE_MAX_HOLD at exact 5h duration from open!
    rows_long = [
        (T0_NS + 1 * HOUR_NS, 105.0, 106.5, 104.8, 106.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 106.0, 107.2, 105.8, 107.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 107.0, 110.8, 106.8, 110.5, 1000.0),
        (T0_NS + 4 * HOUR_NS, 110.5, 111.0, 109.0, 109.5, 1000.0),
        (T0_NS + 5 * HOUR_NS, 109.5, 110.0, 109.0, 109.5, 1000.0),
        (T0_NS + 6 * HOUR_NS, 109.5, 110.0, 109.0, 109.5, 1000.0),
        (T0_NS + 7 * HOUR_NS, 109.5, 110.0, 109.0, 109.5, 1000.0),
    ]
    spec_wall_so = (
        Strategy("wall_mh_runner")
        .long(enter=close > 105.5, exit=False, reenter="on_reset")
        .short(enter=close < 90.0, exit=False, reenter="on_reset")
        .size(qty=20.0)
        .max_hold(long="4h", short="20b")
        .scale_out(
            fraction=0.5,
            long_target=110.0,
            short_target=85.0,
            runner_max_hold="5b",
        )
    )
    res_long = run_engine(
        compile_strategy(spec_wall_so, instruments={"SOLUSDT": inst.id}, timeframe="1h"),
        instruments=[inst],
        bars=make_bars(inst, rows_long),
    )
    assert res_long["diagnostics"]["scale_outs"] == 1
    assert res_long["diagnostics"]["max_hold_exits"] == 1
    assert len(res_long["positions"]) == 1
    assert res_long["positions"][0].is_closed
    assert int(res_long["positions"][0].duration_ns) == 5 * HOUR_NS


def test_same_bar_intrabar_sl_vs_tp_oco_and_same_bar_reentry_lockout() -> None:
    """Verify OCO tie-break when outside bar spans both SL & TP and blocks same-bar re-entry."""
    inst = make_linear_perp("SOLUSDT")
    # Bar 1: close=106 -> LONG enters @ 106 (SL=103.88, TP=110.24)
    # Bar 2: outside bar [102, 112] spans BOTH SL & TP, and close=107 (>105 STILL True!):
    #        OCO exits once cleanly and FLAT_LOCKOUT(BUY) prevents re-entering LONG on Bar 2!
    # Bar 3: close=100 resets long_enter
    # Bar 4: close=94 -> SHORT enters @ 94 (SL=96.82, TP=89.30)
    # Bar 5: outside bar [88, 98] spans BOTH SL & TP, and close=93 (<95 STILL True!):
    #        OCO exits once cleanly and FLAT_LOCKOUT(SELL) prevents re-entering SHORT on Bar 5!
    rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 107.0, 100.0, 106.0, 1000.0),
        (T0_NS + 2 * HOUR_NS, 106.0, 112.0, 102.0, 107.0, 1000.0),
        (T0_NS + 3 * HOUR_NS, 107.0, 107.0, 99.5, 100.0, 1000.0),
        (T0_NS + 4 * HOUR_NS, 100.0, 100.0, 93.5, 94.0, 1000.0),
        (T0_NS + 5 * HOUR_NS, 94.0, 98.0, 88.0, 93.0, 1000.0),
    ]
    spec = (
        Strategy("outside_bar_oco")
        .long(enter=close > 105.0, exit=False, reenter="on_reset")
        .short(enter=close < 95.0, exit=False, reenter="on_reset")
        .size(qty=10.0)
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.04, short_pct=0.05)
    )
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    res = run_engine(compiled, instruments=[inst], bars=make_bars(inst, rows))

    assert len(res["positions"]) == 2
    assert res["positions"][0].is_closed and res["positions"][1].is_closed
    assert res["net_positions"]["SOLUSDT.BINANCE"] == 0.0
    assert res["diagnostics"]["stop_hits"] + res["diagnostics"]["tp_hits"] == 2
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT
    assert compiled.lifecycle_fsms[0].ctx.lockout_side is OrderSide.SELL


def test_verify_parity_directional_mode_a_three_way() -> None:
    """Verify 3-way batch / hydrated / checkpoint parity across all directional Mode-A slots."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    # Warmup bars [0..7] stay near 100 (no entries); post-warmup opens LONG then SHORT trades.
    prices = [
        100.0,
        100.2,
        99.8,
        100.1,
        99.9,
        100.0,
        100.1,
        100.0,
        # Post-warmup: spike > 105 triggers LONG, held & closed via max_hold / dynamic TP / SL
        106.0,
        107.5,
        108.5,
        109.5,
        100.0,
        100.0,
        # Drop < 95 triggers SHORT across checkpoint boundary (restart_bar=16)
        94.0,
        93.5,
        92.5,
        91.0,
        91.5,
        100.0,
        100.0,
        106.5,
        104.0,
        100.0,
    ]
    highs = [p + 1.0 for p in prices]
    lows = [p - 1.0 for p in prices]
    df = make_bar_df(start, len(prices), step_minutes=60, prices=prices, highs=highs, lows=lows)

    atr4 = atr(4)
    sma3 = sma(close, 3)
    strat = (
        Strategy("dir_parity_3way")
        .long(enter=close > 105.0, exit=close < 97.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close > 103.0, reenter="on_reset")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_offset=atr4 * 2.0, short_offset=atr4 * 3.0)
        .take_profit(long_offset=atr4 * 3.0, short_offset=atr4 * 4.5, dynamic=True)
        .max_hold(long="3b", short="5b")
        .scale_out(
            fraction=0.5,
            long_target=sma3 + 2.0,
            short_target=sma3 - 2.0,
            runner_max_hold="6b",
        )
        .watch(atr4=atr4, sma3=sma3)
    )

    report = verify_parity(
        strat,
        data={"SOLUSDT": df},
        timeframe="1h",
        warmup_bars=7,
        restart_bar=16,
        capital=100_000.0,
    )
    assert report.passed, report.summary()
    assert report.mismatches == ()
    assert report.trade_parity_checked is True
    assert report.batch_trades == report.hydrated_trades >= 2

    # Directly verify _attach_lifecycle_recorder captures non-empty post-warmup step snapshots
    # across both precomputed and streaming BacktestEngine runs!
    inst = make_linear_perp("SOLUSDT")
    rows = [
        (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        for r in df.select(["ts_event", "open", "high", "low", "close", "volume"]).iter_rows()
    ]
    ts_w = rows[7][0]
    compiled_rec = compile_strategy(strat, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    recorded = _attach_lifecycle_recorder(compiled_rec, record_from_ts=ts_w)
    run_engine(compiled_rec, instruments=[inst], bars=make_bars(inst, rows), capital=100_000.0)

    assert len(recorded) == len(rows) - 7
    seen_sides = {
        snap["SOLUSDT"][1] for snap in recorded.values() if snap["SOLUSDT"][1] is not None
    }
    assert seen_sides == {"BUY", "SELL"}
    assert any(int(cast("int", snap["SOLUSDT"][3])) >= 1 for snap in recorded.values())


def test_dynamic_directional_tp_resize_preserves_updated_target_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dynamic directional TP syncs frozen_risk.tp_val so resize never reverts target."""
    strat = (
        Strategy("dyn_tp_resize_sync")
        .long(enter=close > 105.0, exit=False)
        .short(enter=close < 95.0, exit=False)
        .size(qty=20.0)
        .stop_loss(long_offset=10.0, short_offset=15.0)
        .take_profit(long_at=close + 8.0, short_at=close - 12.0, dynamic=True)
    )
    compiled = strat.compile(
        instruments={"XYZ100": "XYZ100-USD-PERP.HYPERLIQUID"},
        timeframe="3m",
    )
    iid = InstrumentId.from_str("XYZ100-USD-PERP.HYPERLIQUID")
    inst = build_synthetic_instrument(
        alias="XYZ100",
        instrument_id=iid,
        venue_spec=PRESET_VENUES["HYPERLIQUID_HIP3"],
        price_precision=2,
    )

    # Step tape at close=104 -> short_at = 104 - 12 = 92.0 (moved from initial 85.0!)
    base_idx = compiled._tape.base_tf_idx
    compiled._tape.ohlcv[base_idx, 0, :4] = 104.0
    compiled._tape.ohlcv[base_idx, 0, 4] = 100.0
    compiled._tape.prev_close[base_idx, 0] = 104.0
    compiled._tape.has_init_bar[base_idx, 0] = True
    compiled._tape.step_active[base_idx, 0] = True
    compiled._tape.sub_tapes[base_idx].step(
        compiled._tape.fbuf,
        compiled._tape.bbuf,
        compiled._tape.ohlcv[base_idx],
        compiled._tape.step_active[base_idx],
    )

    tp_cid = ClientOrderId("O-TP-SHORT-1")
    entry_rem_cid = ClientOrderId("O-ENTRY-PARTIAL")
    ctx = compiled.lifecycle_fsms[0].ctx
    ctx.state = LifecycleState.OPEN_PROTECTED
    ctx.side = OrderSide.SELL
    ctx.avg_entry_px = 95.0
    ctx.filled_qty = 12.0
    ctx.protected_qty = 8.0
    ctx.entry_order_id = entry_rem_cid
    ctx.tp_order_id = tp_cid
    ctx.frozen_risk = FrozenRiskSpec(
        sl_anchor=StopAnchor.FILL_PRICE,
        sl_kind=PriceRuleKind.OFFSET,
        sl_val=15.0,
        tp_kind=PriceRuleKind.AT,
        tp_val=85.0,  # initial entry-bar TP before dynamic move to 92.0
    )

    open_orders: dict[ClientOrderId, Any] = {
        tp_cid: SimpleNamespace(
            quantity=inst.make_qty(8.0),
            price=inst.make_price(85.0),
            trigger_price=None,
        )
    }
    modified: list[tuple[ClientOrderId, Any, Any]] = []

    class _MockCache:
        def instrument(self, q_iid: InstrumentId) -> Any:
            return inst if q_iid == iid else None

        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid in open_orders

        def order(self, cid: ClientOrderId) -> Any:
            return open_orders.get(cid)

    class _MockPortfolio:
        def net_position(self, _iid: InstrumentId) -> float:
            return -12.0

    object.__setattr__(compiled, "_mock_cache", _MockCache())
    object.__setattr__(compiled, "_mock_portfolio", _MockPortfolio())
    compiled.__class__ = type(
        "_DynTpResizeNaughtyStrategy",
        (NaughtyStrategy,),
        {
            "cache": property(lambda self: self._mock_cache),
            "portfolio": property(lambda self: self._mock_portfolio),
        },
    )

    def _on_modify(
        client_order_id: ClientOrderId,
        quantity: Any = None,
        price: Any = None,
        trigger_price: Any = None,
    ) -> None:
        del trigger_price
        if quantity is not None:
            open_orders[client_order_id].quantity = quantity
        if price is not None:
            open_orders[client_order_id].price = price
        modified.append((client_order_id, quantity, price))

    monkeypatch.setattr(compiled, "modify_order", _on_modify)

    # 1. Dynamic TP step moves TP price from 85.0 -> 92.0 and updates ctx.frozen_risk.tp_val
    compiled._check_mode_a_dynamic_targets_and_scale_out(0, T0_NS + 2 * HOUR_NS)
    assert math.isclose(ctx.frozen_risk.tp_val, 92.0)
    assert open_orders[tp_cid].price == inst.make_price(92.0)

    # 2. Partial entry remainder expires -> RESIZE_PARTIAL_PROTECTION resizes qty 8 -> 12
    #    and MUST keep price == 92.0 (never reverting to initial 85.0!)
    modified.clear()
    compiled.on_order_expired(
        cast("Any", SimpleNamespace(client_order_id=entry_rem_cid, instrument_id=iid))
    )
    assert open_orders[tp_cid].quantity == inst.make_qty(12.0)
    assert open_orders[tp_cid].price == inst.make_price(92.0)


def test_multi_asset_simultaneous_long_and_short_directional_risk() -> None:
    """Verify multi-symbol Mode A applies independent directional SL/TP/max_hold concurrently."""
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")

    # Bar 1: BTC=106 -> LONG (SL=2% -> 103.88, max_hold=2b);
    #        ETH=94 -> SHORT (SL=6% -> 99.64, max_hold=4b)
    # Bar 2: BTC held 1b; ETH high=97.0 (exceeds 2% long SL, < 6% short SL 99.64 -> stays open!)
    # Bar 3: BTC hits 2b max_hold & closes; ETH held 2b (stays open past long='2b' limit!)
    # Bar 4: ETH held 3b (stays open)
    # Bar 5: ETH hits 4b max_hold & closes!
    btc_rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 106.5, 100.0, 106.0, 5000.0),
        (T0_NS + 2 * HOUR_NS, 106.0, 106.5, 105.0, 105.5, 5000.0),
        (T0_NS + 3 * HOUR_NS, 105.5, 106.0, 104.8, 105.2, 5000.0),
        (T0_NS + 4 * HOUR_NS, 105.2, 105.5, 99.5, 100.0, 5000.0),
        (T0_NS + 5 * HOUR_NS, 100.0, 100.5, 99.5, 100.0, 5000.0),
    ]
    eth_rows = [
        (T0_NS + 1 * HOUR_NS, 100.0, 100.0, 93.5, 94.0, 3000.0),
        (T0_NS + 2 * HOUR_NS, 94.0, 97.0, 93.8, 96.0, 3000.0),
        (T0_NS + 3 * HOUR_NS, 96.0, 96.5, 95.5, 96.0, 3000.0),
        (T0_NS + 4 * HOUR_NS, 96.0, 96.5, 95.5, 96.0, 3000.0),
        (T0_NS + 5 * HOUR_NS, 96.0, 96.5, 95.5, 96.0, 3000.0),
    ]
    spec = (
        Strategy("multi_sym_dir_risk")
        .long(enter=close > 105.0, exit=False, reenter="on_reset")
        .short(enter=close < 95.0, exit=False, reenter="on_reset")
        .size(risk_pct=0.01, max_slots=2, max_gross=2.0, rank_by=volume)
        .stop_loss(long_pct=0.02, short_pct=0.06)
        .take_profit(long_pct=0.10, short_pct=0.15)
        .max_hold(long="2b", short="4b")
    )
    compiled = compile_strategy(
        spec,
        instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id},
        timeframe="1h",
    )
    all_bars = sorted(
        [*make_bars(btc, btc_rows), *make_bars(eth, eth_rows)],
        key=lambda b: int(b.ts_event),
    )
    res = run_engine(compiled, instruments=[btc, eth], bars=all_bars, capital=100_000.0)

    assert res["diagnostics"]["stop_hits"] == 0
    assert res["diagnostics"]["max_hold_exits"] == 2
    assert len(res["positions"]) == 2
    by_sym = {str(p.instrument_id): p for p in res["positions"]}
    btc_pos = by_sym["BTCUSDT.BINANCE"]
    eth_pos = by_sym["ETHUSDT.BINANCE"]
    assert btc_pos.entry is OrderSide.BUY
    assert eth_pos.entry is OrderSide.SELL
    assert int(btc_pos.duration_ns) == 2 * HOUR_NS
    assert int(eth_pos.duration_ns) == 4 * HOUR_NS
