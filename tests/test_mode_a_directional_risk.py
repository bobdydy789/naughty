"""Unit and BacktestEngine tests for directional Mode-A stop_loss, take_profit, and max_hold."""

from __future__ import annotations

import math

import numpy as np
import pytest
from nautilus_trader.model import ClientOrderId, OrderSide, OrderType, PositionSide

from conftest import HOUR_NS, T0_NS, make_bars, make_linear_perp, run_engine
from naughty.compiler import LifecycleFSM, LifecycleState, compile_strategy
from naughty.compiler.lifecycle import FrozenRiskSpec, LifecycleActionKind
from naughty.expr import ExprKey, InvalidExprError, as_expr, close, high, low, when
from naughty.strategy import (
    Order,
    PriceRule,
    PriceRuleKind,
    StopAnchor,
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
