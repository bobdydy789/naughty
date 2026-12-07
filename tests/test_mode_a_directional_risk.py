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

type _OhlcRow = tuple[float, float, float, float]


def _make_bi_base(name: str = "bi") -> Strategy:
    return (
        Strategy(name)
        .long(enter=close > 105.0, exit=close < 95.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close > 105.0, reenter="on_reset")
        .size(pct_equity=0.20)
    )


def _hourly_rows(
    ohlc_rows: list[_OhlcRow], vol: float = 1000.0
) -> list[tuple[int, float, float, float, float, float]]:
    return [
        (T0_NS + i * HOUR_NS, o, h, lo, c, vol)
        for i, (o, h, lo, c) in enumerate(ohlc_rows, start=1)
    ]


def _run_sol(
    spec: Strategy,
    ohlc_rows: list[_OhlcRow],
    *,
    vol: float = 1000.0,
    capital: float = 100_000.0,
) -> tuple[NaughtyStrategy, dict[str, Any]]:
    inst = make_linear_perp("SOLUSDT")
    compiled = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    bars = make_bars(inst, _hourly_rows(ohlc_rows, vol=vol))
    return compiled, run_engine(compiled, instruments=[inst], bars=bars, capital=capital)


def _step_idle(fsm: LifecycleFSM, hour_idx: int) -> LifecycleActionKind:
    dec, _ = fsm.on_step(
        ts_event=T0_NS + hour_idx * HOUR_NS,
        long_enter=False,
        long_exit=False,
        short_enter=False,
        short_exit=False,
    )
    return dec.action


# --- 1. Builder, Validation & Plan Interning Tests ---


@pytest.mark.parametrize("method", ["stop_loss", "take_profit"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pct": 0.02, "long_pct": 0.03}, "cannot mix shared"),
        ({"offset": 2.0, "short_offset": 3.0}, "cannot mix shared"),
        ({"at": 95.0, "long_at": 94.0}, "cannot mix shared"),
        ({"at": 110.0, "short_at": 90.0}, "cannot mix shared"),
        ({"pct": 0.02, "long": PriceRule(PriceRuleKind.PCT, as_expr(0.03))}, "cannot mix shared"),
        ({"long_pct": 0.02, "long_offset": 1.0}, "exactly one"),
        ({"short_pct": 0.02, "short_at": 105.0}, "exactly one"),
        ({"long_pct": 0.03, "long_at": 105.0}, "exactly one"),
        ({"long": PriceRule(PriceRuleKind.PCT, as_expr(0.02)), "long_pct": 0.03}, "cannot combine"),
        (
            {"short": PriceRule(PriceRuleKind.PCT, as_expr(0.02)), "short_offset": 1.0},
            "cannot combine",
        ),
        (
            {"short": PriceRule(PriceRuleKind.PCT, as_expr(0.04)), "short_pct": 0.05},
            "cannot combine short=",
        ),
        ({"long": 0.02}, "must be a PriceRule"),
        ({"short": 0.05}, "must be a PriceRule"),
        ({"long_pct": -0.02}, "Negative literal"),
        ({"short_offset": -1.5}, "Negative literal"),
        ({}, "exactly one"),
        *[
            (kw, "must be finite and > 0.0")
            for kw in (
                {"pct": 0.0},
                {"offset": 0},
                {"at": 0.0},
                {"at": -5.0},
                {"long_pct": 0.0},
                {"short_offset": 0.0},
                {"long_at": 0.0},
                {"short_at": -10.0},
                {"long": PriceRule(PriceRuleKind.PCT, as_expr(0.0))},
                {"long": PriceRule(PriceRuleKind.OFFSET, as_expr(0.0))},
                {"short": PriceRule(PriceRuleKind.AT, as_expr(-1.0))},
            )
        ],
        *[
            ({field: b}, "")
            for field in ("long_pct", "short_offset", "long_at")
            for b in (True, False)
        ],
        *[
            ({field: nf}, "")
            for field in ("long_pct", "long_offset")
            for nf in (math.nan, math.inf, -math.inf)
        ],
        *[
            ({field: as_expr(nf)}, "")
            for field in ("short_pct", "short_at")
            for nf in (math.nan, math.inf, -math.inf)
        ],
    ],
)
def test_directional_price_rule_builder_validation_errors(
    method: str, kwargs: dict[str, Any], match: str
) -> None:
    base = _make_bi_base("rule_val")
    with pytest.raises(InvalidExprError, match=match or None):
        getattr(base, method)(**kwargs)


def test_directional_stop_loss_and_take_profit_specific_option_errors() -> None:
    base = _make_bi_base("opt_val")
    for kw in (
        {"long_pct": 0.02, "ref": "avg_entry"},
        {"short_pct": 0.04, "cooldown": "on_sign_flip"},
    ):
        with pytest.raises(InvalidExprError, match="only valid in Mode B"):
            base.stop_loss(**cast("Any", kw)).inspect()
    with pytest.raises(InvalidExprError, match="dynamic"):
        base.take_profit(long_pct=0.03, dynamic=cast("Any", "yes"))
    for kw in ({"pct": 0.0}, {"offset": 0.0}):
        with pytest.raises(InvalidExprError):
            base.trailing_stop(**cast("Any", kw))
    with pytest.raises(InvalidExprError):
        StopLossSpec(rule=PriceRule(PriceRuleKind.PCT, as_expr(0.0)))


@pytest.mark.parametrize(
    ("duration", "kwargs", "match"),
    [
        ("10b", {"long": "5b"}, "cannot combine positional"),
        ("10b", {"short": "15b"}, "cannot combine positional"),
        (None, {}, "requires either duration"),
        (None, {"long": "0b"}, "strictly positive"),
        (None, {"short": "bad"}, "Invalid duration"),
        (True, {}, ""),
        (False, {}, ""),
        (None, {"long": True}, ""),
        (None, {"long": False}, ""),
    ],
)
def test_directional_max_hold_validation_errors(
    duration: Any, kwargs: dict[str, Any], match: str
) -> None:
    base = _make_bi_base("mh_val")
    with pytest.raises(InvalidExprError, match=match or None):
        base.max_hold(duration, **kwargs)


def test_overwriting_shared_and_directional_specs_resets_opposite_fields() -> None:
    base = _make_bi_base("overwrite_val")

    s1 = base.stop_loss(pct=0.02).stop_loss(long_pct=0.03, short_pct=0.05)
    assert s1.stop_loss_spec is None
    assert s1.long_stop_loss_spec is not None and s1.short_stop_loss_spec is not None
    s2 = s1.stop_loss(pct=0.04)
    assert s2.stop_loss_spec is not None
    assert s2.long_stop_loss_spec is None and s2.short_stop_loss_spec is None

    t1 = base.take_profit(pct=0.04).take_profit(long_pct=0.03, short_pct=0.06)
    assert t1.take_profit_rule is None
    assert t1.long_take_profit_rule is not None and t1.short_take_profit_rule is not None
    t2 = t1.take_profit(pct=0.05)
    assert t2.take_profit_rule is not None
    assert t2.long_take_profit_rule is None and t2.short_take_profit_rule is None

    s3 = base.max_hold("10b").max_hold(long="5b", short="15b")
    assert s3.max_hold_spec is None
    assert s3.long_max_hold_spec == parse_duration("5b")
    assert s3.short_max_hold_spec == parse_duration("15b")
    s4 = s3.max_hold("20b")
    assert s4.max_hold_spec == parse_duration("20b")
    assert s4.long_max_hold_spec is None and s4.short_max_hold_spec is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"long_stop_loss_spec": "0.02"}, "long_stop_loss_spec must be StopLossSpec"),
        (
            {"short_stop_loss_spec": PriceRule(PriceRuleKind.PCT, as_expr(0.04))},
            "short_stop_loss_spec must be StopLossSpec",
        ),
        ({"long_take_profit_rule": 0.04}, "long_take_profit_rule must be PriceRule"),
        ({"take_profit_dynamic": 1}, "take_profit_dynamic must be a bool"),
        ({"long_max_hold_spec": "5b"}, "long_max_hold_spec must be DurationSpec"),
        ({"short_max_hold_spec": 5}, "short_max_hold_spec must be DurationSpec"),
        (
            {
                "stop_loss_spec": StopLossSpec(rule=PriceRule(PriceRuleKind.PCT, as_expr(0.02))),
                "long_stop_loss_spec": StopLossSpec(
                    rule=PriceRule(PriceRuleKind.PCT, as_expr(0.02))
                ),
            },
            "cannot combine shared stop_loss_spec",
        ),
        (
            {
                "take_profit_rule": PriceRule(PriceRuleKind.PCT, as_expr(0.04)),
                "short_take_profit_rule": PriceRule(PriceRuleKind.PCT, as_expr(0.04)),
            },
            "cannot combine shared take_profit_rule",
        ),
        (
            {"max_hold_spec": parse_duration("5b"), "long_max_hold_spec": parse_duration("5b")},
            "cannot combine shared max_hold_spec",
        ),
    ],
)
def test_direct_strategy_dataclass_replace_guards(overrides: dict[str, Any], match: str) -> None:
    base = _make_bi_base("direct_replace")
    with pytest.raises(InvalidExprError, match=match):
        replace(base, **cast("Any", overrides))


def test_mode_b_rejects_directional_risk_rules() -> None:
    w_base = Strategy("mode_b_dir").weights(close.lag(1))
    for bad_strat, match in (
        (w_base.stop_loss(long_pct=0.02), r"Directional \.stop_loss"),
        (w_base.stop_loss(short_offset=1.0), r"Directional \.stop_loss"),
        (w_base.take_profit(long_pct=0.05, short_pct=0.03), "take_profit"),
        (w_base.max_hold(long="5b", short="10b"), "max_hold"),
    ):
        with pytest.raises(InvalidExprError, match=match):
            bad_strat.inspect()

    plan_ok = w_base.stop_loss(pct=0.05).inspect()
    assert plan_ok.stop_loss_slot is not None
    assert plan_ok.stop_loss_long_slot is None and plan_ok.stop_loss_short_slot is None


def test_risk_pct_and_sl_anchor_directional_validation() -> None:
    bi_risk = (
        Strategy("bi_risk").long(enter=close > 105.0).short(enter=close < 95.0).size(risk_pct=0.01)
    )
    with pytest.raises(InvalidExprError, match="short"):
        bi_risk.stop_loss(long_pct=0.02).inspect()
    with pytest.raises(InvalidExprError, match="long"):
        bi_risk.stop_loss(short_pct=0.04).inspect()

    plan = bi_risk.stop_loss(long_pct=0.02, short_pct=0.04).inspect()
    assert plan.stop_loss_long_slot is not None and plan.stop_loss_short_slot is not None

    long_only = (
        Strategy("lo_risk")
        .long(enter=close > 105.0)
        .size(risk_pct=0.01)
        .stop_loss(long_pct=0.02)
        .inspect()
    )
    assert long_only.stop_loss_long_slot is not None and long_only.stop_loss_short_slot is None

    short_only = (
        Strategy("so_risk")
        .short(enter=close < 95.0)
        .size(risk_pct=0.01)
        .stop_loss(short_pct=0.04)
        .inspect()
    )
    assert short_only.stop_loss_short_slot is not None and short_only.stop_loss_long_slot is None

    mixed_orders = (
        Strategy("mixed_anchor")
        .long(enter=close > 105.0, order=Order.limit(pct=0.001))
        .short(enter=close < 95.0, order=Order.market())
        .size(pct_equity=0.20)
    )
    with pytest.raises(InvalidExprError, match=r"short side uses Order\.market"):
        mixed_orders.stop_loss(long_pct=0.02, short_pct=0.05, sl_anchor="limit_price").inspect()

    ok_mixed = mixed_orders.stop_loss(long_pct=0.02, sl_anchor="limit_price").inspect()
    assert ok_mixed.stop_loss_long_slot is not None and ok_mixed.stop_loss_short_slot is None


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
    assert plan.stop_loss_slot is None and plan.take_profit_slot is None
    assert plan.stop_loss_long_slot is not None and plan.stop_loss_short_slot is not None
    assert plan.take_profit_long_slot is not None and plan.take_profit_short_slot is not None

    atr_key = ExprKey(atr_expr)
    assert sum(1 for s in plan.slots if ExprKey(s.expr) == atr_key) == 1

    rendered = str(plan)
    for label, sid in (
        ("stop_loss.long", plan.stop_loss_long_slot),
        ("stop_loss.short", plan.stop_loss_short_slot),
        ("take_profit.long", plan.take_profit_long_slot),
        ("take_profit.short", plan.take_profit_short_slot),
    ):
        assert f"{label}=#{sid}" in rendered


# --- 2. BacktestEngine Execution Tests ---


def test_bidirectional_asymmetric_stop_loss_and_risk_pct_sizing() -> None:
    """Verify directional SL triggers and risk_pct sizing per side (long 2% vs short 5% expr)."""
    ohlc = [
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 107.0, 100.0, 106.0),
        (106.0, 106.5, 102.0, 102.5),
        (102.5, 103.0, 99.5, 100.0),
        (100.0, 100.5, 93.5, 94.0),
        (94.0, 99.5, 93.8, 99.0),
    ]
    spec = (
        Strategy("asym_sl_risk")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.02, short_pct=as_expr(0.05) * (close / close))
    )
    _, res = _run_sol(spec, ohlc)

    assert res["diagnostics"]["stop_hits"] == 2
    long_pos, short_pos = res["positions"]
    assert long_pos.side is PositionSide.FLAT or long_pos.entry is OrderSide.BUY
    assert long_pos.entry is OrderSide.BUY and short_pos.entry is OrderSide.SELL
    assert float(long_pos.avg_px_open) == pytest.approx(106.0, abs=0.05)
    assert float(long_pos.avg_px_close) == pytest.approx(106.0 * 0.98, abs=0.05)
    assert float(short_pos.avg_px_open) == pytest.approx(94.0, abs=0.05)
    assert float(short_pos.avg_px_close) == pytest.approx(94.0 * 1.05, abs=0.05)

    long_qty = float(long_pos.peak_qty.as_double())
    short_qty = float(short_pos.peak_qty.as_double())
    assert long_qty == pytest.approx(1000.0 / (106.0 * 0.02), rel=0.02)
    assert short_qty < long_qty * 0.55
    assert short_qty == pytest.approx((100_000.0 - 1000.0) * 0.01 / (94.0 * 0.05), rel=0.03)


def test_one_sided_stop_loss_leaves_other_side_unprotected() -> None:
    """Verify stop_loss(long_pct=0.03) protects longs while short runs with sl_kind=None."""
    ohlc = [
        (100.0, 107.0, 100.0, 106.0),
        (106.0, 106.5, 101.0, 102.0),
        (102.0, 102.0, 93.5, 94.0),
        (94.0, 108.0, 94.0, 100.0),
        (100.0, 100.5, 89.0, 90.0),
    ]
    spec = (
        Strategy("one_sided_sl")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=(close < 95.0) & (close > 92.0), exit=close < 92.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .stop_loss(long_pct=0.03)
    )
    _, res = _run_sol(spec, ohlc)

    assert res["diagnostics"]["stop_hits"] == 1
    assert res["diagnostics"]["signal_exits"] == 1
    assert len(res["positions"]) == 2
    stop_orders = [o for o in res["orders"] if o.order_type is OrderType.STOP_MARKET]
    assert len(stop_orders) == 1 and stop_orders[0].side is OrderSide.SELL


@pytest.mark.parametrize(
    ("case_id", "spec", "ohlc", "exp_long_close", "exp_short_close", "exp_close_hours"),
    [
        (
            "static_pct",
            (
                Strategy("asym_tp_static")
                .long(enter=(close > 103.0) & (close < 106.0), exit=close < 1.0)
                .short(enter=(close < 97.0) & (close > 94.0), exit=close > 999.0)
                .size(pct_equity=0.20)
                .take_profit(long_pct=0.04, short_pct=0.08)
            ),
            [
                (100.0, 101.0, 99.0, 100.0),
                (100.0, 105.0, 100.0, 104.5),
                (104.5, 110.0, 104.0, 109.0),
                (109.0, 109.0, 99.0, 100.0),
                (100.0, 100.0, 95.0, 95.5),
                (95.5, 96.0, 91.0, 91.5),
                (91.5, 92.0, 87.0, 87.5),
            ],
            104.5 * 1.04,
            95.5 * 0.92,
            None,
        ),
        (
            "dynamic_pct",
            (
                Strategy("asym_tp_dynamic")
                .long(enter=(close > 104.0) & (close < 105.5), exit=close < 1.0)
                .short(enter=(close < 95.0) & (close > 94.0), exit=close > 999.0)
                .size(pct_equity=0.20)
                .take_profit(
                    long_pct=when(close > 106.0, 0.01).otherwise(0.10),
                    short_pct=when(close < 91.5, 0.03).otherwise(0.10),
                    dynamic=True,
                )
            ),
            [
                (100.0, 100.5, 99.5, 100.0),
                (100.0, 106.0, 100.0, 105.0),
                (105.0, 107.0, 104.8, 106.5),
                (106.5, 106.5, 99.5, 100.0),
                (100.0, 100.0, 94.0, 94.5),
                (94.5, 94.8, 92.2, 92.5),
                (92.5, 92.8, 90.8, 91.0),
            ],
            None,
            None,
            (3, 7),
        ),
        (
            "dynamic_at",
            (
                Strategy("asym_tp_dynamic_at")
                .long(enter=(close > 104.0) & (close < 105.5), exit=close < 1.0)
                .short(enter=(close < 95.0) & (close > 93.5), exit=close > 999.0)
                .size(pct_equity=0.20)
                .take_profit(
                    long_at=sma(close, 2) + 4.0, short_at=sma(close, 2) - 5.0, dynamic=True
                )
            ),
            [
                (100.0, 100.5, 99.5, 100.0),
                (100.0, 105.5, 100.0, 105.0),
                (105.0, 106.2, 104.8, 106.0),
                (106.0, 115.2, 105.8, 115.0),
                (115.0, 115.0, 99.5, 100.0),
                (100.0, 100.0, 93.8, 94.0),
                (94.0, 94.2, 92.8, 93.0),
                (93.0, 93.2, 79.8, 80.0),
            ],
            None,
            None,
            (4, 8),
        ),
    ],
)
def test_bidirectional_asymmetric_take_profit_static_and_dynamic(
    case_id: str,
    spec: Strategy,
    ohlc: list[_OhlcRow],
    exp_long_close: float | None,
    exp_short_close: float | None,
    exp_close_hours: tuple[int, int] | None,
) -> None:
    """Verify directional take_profit across static pct, dynamic pct, and dynamic moving at."""
    del case_id
    _, res = _run_sol(spec, ohlc)
    assert res["diagnostics"]["tp_hits"] == 2
    p_long, p_short = res["positions"]
    assert p_long.entry is OrderSide.BUY and p_short.entry is OrderSide.SELL
    if exp_long_close is not None and exp_short_close is not None:
        assert float(p_long.avg_px_close) == pytest.approx(exp_long_close, abs=0.05)
        assert float(p_short.avg_px_close) == pytest.approx(exp_short_close, abs=0.05)
    if exp_close_hours is not None:
        assert int(p_long.ts_closed) == T0_NS + exp_close_hours[0] * HOUR_NS
        assert int(p_short.ts_closed) == T0_NS + exp_close_hours[1] * HOUR_NS


@pytest.mark.parametrize(
    ("mh_kwargs", "exp_exits", "exp_long_hours", "exp_short_hours"),
    [
        ({"long": "5b", "short": "15b"}, 2, 5, 15),
        ({"long": "3h", "short": "7b"}, 2, 3, 7),
        ({"long": "4b"}, 1, 4, None),
    ],
)
def test_bidirectional_asymmetric_max_hold_bars_wall_and_one_sided(
    mh_kwargs: dict[str, str],
    exp_exits: int,
    exp_long_hours: int,
    exp_short_hours: int | None,
) -> None:
    """Verify directional max_hold for bars, mixed wall-clock + bars, and one-sided limits."""
    ohlc: list[_OhlcRow] = []
    for i in range(1, 31):
        c = 106.0 if i == 1 else (94.0 if i == 10 else 100.0)
        ohlc.append((c, c + 0.5, c - 0.5, c))
    spec = (
        Strategy("dir_mh")
        .long(enter=close > 105.0, exit=close > 999.0, reenter="on_reset")
        .short(enter=close < 95.0, exit=close < 1.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .max_hold(**mh_kwargs)
    )
    _, res = _run_sol(spec, ohlc)
    assert res["diagnostics"]["max_hold_exits"] == exp_exits
    p_long, p_short = res["positions"]
    assert p_long.entry is OrderSide.BUY and p_short.entry is OrderSide.SELL
    assert int(p_long.duration_ns) == exp_long_hours * HOUR_NS
    if exp_short_hours is None:
        assert not p_short.is_closed
    else:
        assert int(p_short.duration_ns) == exp_short_hours * HOUR_NS


def test_bidirectional_limit_price_anchor_brackets_and_risk_pct() -> None:
    """Verify sl_anchor='limit_price' contingent brackets with asymmetric long/short SL & TP."""
    ohlc = [
        (105.0, 107.0, 105.0, 106.0),
        (105.5, 105.5, 104.5, 105.0),
        (105.0, 109.5, 105.0, 108.0),
        (100.0, 100.0, 93.5, 94.0),
        (94.5, 95.5, 94.5, 95.0),
        (95.0, 100.5, 94.8, 100.0),
    ]
    spec = (
        Strategy("dir_limit_brackets")
        .long(enter=close > 105.0, exit=close < 1.0, order=Order.limit(pct=0.01))
        .short(enter=close < 95.0, exit=close > 999.0, order=Order.limit(pct=0.01))
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.02, short_pct=0.05, sl_anchor="limit_price")
        .take_profit(long_pct=0.04, short_pct=0.10)
    )
    _, res = _run_sol(spec, ohlc, vol=10_000.0)

    assert res["diagnostics"]["tp_hits"] == 1 and res["diagnostics"]["stop_hits"] == 1
    long_pos, short_pos = res["positions"]
    assert long_pos.entry is OrderSide.BUY and short_pos.entry is OrderSide.SELL
    assert float(long_pos.avg_px_open) == pytest.approx(106.0 * 0.99, abs=0.05)
    assert float(long_pos.avg_px_close) == pytest.approx(106.0 * 0.99 * 1.04, abs=0.05)
    assert float(short_pos.avg_px_open) == pytest.approx(94.0 * 1.01, abs=0.05)
    assert float(short_pos.avg_px_close) == pytest.approx(94.0 * 1.01 * 1.05, abs=0.05)
    assert float(short_pos.peak_qty.as_double()) < float(long_pos.peak_qty.as_double()) * 0.6


def test_precomputed_vs_streaming_parity_directional_risk() -> None:
    """Verify precomputed backtest tape and streaming tape produce identical results."""
    inst = make_linear_perp("SOLUSDT")
    rows = _hourly_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 107.0, 100.0, 106.0),
            (106.0, 106.5, 102.0, 102.5),
            (102.5, 103.0, 99.5, 100.0),
            (100.0, 100.5, 93.5, 94.0),
            (94.0, 94.5, 90.0, 90.5),
            (90.5, 91.0, 88.0, 88.5),
        ]
    )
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

    def _col(c: int) -> np.ndarray:
        return np.array([r[c] for r in rows], dtype=np.float64)

    strat_precomp = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    quant = {
        ("SOLUSDT", "1h"): (
            np.array([r[0] for r in rows], dtype=np.int64),
            _col(1),
            _col(2),
            _col(3),
            _col(4),
            _col(5),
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
    for k in range(2, 6):
        assert _step_idle(lf1, k) is LifecycleActionKind.NONE
    assert lf1.ctx.hold_bars_elapsed == 4

    s2 = compile_strategy(spec, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    s2.on_load(s1.on_save())
    lf2 = s2.lifecycle_fsms[0]
    assert lf2.ctx.state is LifecycleState.OPEN_PROTECTED and lf2.ctx.side is OrderSide.SELL
    assert lf2.ctx.hold_bars_elapsed == 4
    assert lf2.ctx.frozen_risk.sl_kind is PriceRuleKind.PCT
    assert math.isclose(lf2.ctx.frozen_risk.sl_val, 0.06)
    assert math.isclose(lf2.ctx.frozen_risk.tp_val, 0.09)
    assert _step_idle(lf2, 6) is LifecycleActionKind.NONE
    assert _step_idle(lf2, 7) is LifecycleActionKind.CLOSE_MAX_HOLD

    fsm = LifecycleFSM(
        symbol="SOLUSDT",
        long_rule=spec.long_rule,
        short_rule=spec.short_rule,
        max_hold=spec.max_hold_spec,
        long_max_hold=spec.long_max_hold_spec,
        short_max_hold=spec.short_max_hold_spec,
    )
    fsm.begin_entry(
        side=OrderSide.BUY,
        entry_order_id=ClientOrderId("O-ENTRY-2"),
        ts_event=T0_NS + 1 * HOUR_NS,
        deadline_ns=None,
        frozen_risk=FrozenRiskSpec(),
    )
    fsm.on_entry_fill(fill_qty=5.0, fill_px=106.0, leaves_qty=0.0, ts_event=T0_NS + 1 * HOUR_NS)
    for k in (2, 3):
        assert _step_idle(fsm, k) is LifecycleActionKind.NONE
    assert _step_idle(fsm, 4) is LifecycleActionKind.CLOSE_MAX_HOLD


def test_direct_sign_flip_reverse_resets_directional_risk_and_hold_counter() -> None:
    """Verify LONG <-> SHORT sign flip without intermediate flat bar resets risk & hold state."""
    ohlc = [
        (100.0, 102.5, 100.0, 102.0),
        (102.0, 102.5, 99.5, 100.5),
        (100.5, 100.6, 98.3, 98.5),
        (98.5, 100.5, 98.5, 100.0),
        (100.0, 104.0, 99.8, 100.2),
        (100.2, 100.8, 99.5, 100.0),
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.5, 99.5, 100.0),
    ]
    spec = (
        Strategy("dir_sign_flip")
        .long(enter=close > 101.0, exit=close < 1.0, on_opposite="reverse")
        .short(enter=close < 99.0, exit=close > 999.0, on_opposite="reverse")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(long_pct=0.04, short_pct=0.10)
        .take_profit(long_pct=0.15, short_pct=0.20)
        .max_hold(long="3b", short="5b")
    )
    _, res = _run_sol(spec, ohlc, vol=2000.0)

    assert res["diagnostics"]["signal_exits"] == 1
    assert res["diagnostics"]["stop_hits"] == 0
    assert res["diagnostics"]["max_hold_exits"] == 1
    long_pos, short_pos = res["positions"]
    assert long_pos.entry is OrderSide.BUY and short_pos.entry is OrderSide.SELL
    assert int(long_pos.ts_closed) == int(short_pos.ts_opened) == T0_NS + 3 * HOUR_NS
    assert float(short_pos.avg_px_open) == pytest.approx(98.5, abs=0.05)
    assert int(short_pos.duration_ns) == 5 * HOUR_NS
    assert float(short_pos.peak_qty.as_double()) < float(long_pos.peak_qty.as_double()) * 0.45


@pytest.mark.parametrize(
    ("spec", "ohlc", "exp_hours"),
    [
        (
            (
                Strategy("one_sided_mh_runner")
                .long(enter=close > 105.0, exit=False)
                .short(enter=close < 94.5, exit=False)
                .size(qty=20.0)
                .max_hold(long="5b")
                .scale_out(fraction=0.5, long_target=112.0, short_target=90.0, runner_max_hold="6b")
            ),
            [
                (95.0, 95.5, 93.8, 94.0),
                (94.0, 94.2, 92.8, 93.0),
                (93.0, 93.2, 92.8, 93.0),
                (93.0, 93.2, 89.2, 89.5),
                (89.5, 91.2, 89.4, 91.0),
                (91.0, 91.2, 90.8, 91.0),
                (91.0, 91.2, 90.8, 91.0),
                (91.0, 91.2, 90.8, 91.0),
            ],
            6,
        ),
        (
            (
                Strategy("wall_mh_runner")
                .long(enter=close > 105.5, exit=False)
                .short(enter=close < 90.0, exit=False)
                .size(qty=20.0)
                .max_hold(long="4h", short="20b")
                .scale_out(fraction=0.5, long_target=110.0, short_target=85.0, runner_max_hold="5b")
            ),
            [
                (105.0, 106.5, 104.8, 106.0),
                (106.0, 107.2, 105.8, 107.0),
                (107.0, 110.8, 106.8, 110.5),
                (110.5, 111.0, 109.0, 109.5),
                (109.5, 110.0, 109.0, 109.5),
                (109.5, 110.0, 109.0, 109.5),
                (109.5, 110.0, 109.0, 109.5),
            ],
            5,
        ),
    ],
)
def test_directional_max_hold_with_scale_out_runner_max_hold(
    spec: Strategy, ohlc: list[_OhlcRow], exp_hours: int
) -> None:
    """Verify hold_bars_elapsed counts from opened_ts_event under None/wall max_hold + scale_out."""
    _, res = _run_sol(spec, ohlc)
    assert res["diagnostics"]["scale_outs"] == 1
    assert res["diagnostics"]["max_hold_exits"] == 1
    assert len(res["positions"]) == 1 and res["positions"][0].is_closed
    assert int(res["positions"][0].duration_ns) == exp_hours * HOUR_NS


def test_same_bar_intrabar_sl_vs_tp_oco_and_same_bar_reentry_lockout() -> None:
    """Verify OCO tie-break when outside bar spans both SL & TP and blocks same-bar re-entry."""
    ohlc = [
        (100.0, 107.0, 100.0, 106.0),
        (106.0, 112.0, 102.0, 107.0),
        (107.0, 107.0, 99.5, 100.0),
        (100.0, 100.0, 93.5, 94.0),
        (94.0, 98.0, 88.0, 93.0),
    ]
    spec = (
        Strategy("outside_bar_oco")
        .long(enter=close > 105.0, exit=False, reenter="on_reset")
        .short(enter=close < 95.0, exit=False, reenter="on_reset")
        .size(qty=10.0)
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.04, short_pct=0.05)
    )
    compiled, res = _run_sol(spec, ohlc)

    assert len(res["positions"]) == 2
    assert res["positions"][0].is_closed and res["positions"][1].is_closed
    assert res["net_positions"]["SOLUSDT.BINANCE"] == 0.0
    assert res["diagnostics"]["stop_hits"] + res["diagnostics"]["tp_hits"] == 2
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT
    assert compiled.lifecycle_fsms[0].ctx.lockout_side is OrderSide.SELL


def test_verify_parity_directional_mode_a_three_way() -> None:
    """Verify 3-way batch / hydrated / checkpoint parity across all directional Mode-A slots."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    prices = [
        100.0, 100.2, 99.8, 100.1, 99.9, 100.0, 100.1, 100.0,
        106.0, 107.5, 108.5, 109.5, 100.0, 100.0,
        94.0, 93.5, 92.5, 91.0, 91.5, 100.0, 100.0, 106.5, 104.0, 100.0,
    ]  # fmt: skip
    df = make_bar_df(
        start,
        len(prices),
        step_minutes=60,
        prices=prices,
        highs=[p + 1.0 for p in prices],
        lows=[p - 1.0 for p in prices],
    )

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
            fraction=0.5, long_target=sma3 + 2.0, short_target=sma3 - 2.0, runner_max_hold="6b"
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
    assert report.mismatches == () and report.trade_parity_checked is True
    assert report.batch_trades == report.hydrated_trades >= 2

    inst = make_linear_perp("SOLUSDT")
    rows = [
        (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        for r in df.select(["ts_event", "open", "high", "low", "close", "volume"]).iter_rows()
    ]
    compiled_rec = compile_strategy(strat, instruments={"SOLUSDT": inst.id}, timeframe="1h")
    recorded = _attach_lifecycle_recorder(compiled_rec, record_from_ts=rows[7][0])
    run_engine(compiled_rec, instruments=[inst], bars=make_bars(inst, rows), capital=100_000.0)

    assert len(recorded) == len(rows) - 7
    assert {s["SOLUSDT"][1] for s in recorded.values() if s["SOLUSDT"][1] is not None} == {
        "BUY",
        "SELL",
    }
    assert any(int(cast("int", s["SOLUSDT"][3])) >= 1 for s in recorded.values())


def test_dynamic_directional_tp_resize_preserves_updated_target_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dynamic directional TP syncs frozen_risk.tp_val so resize never reverts target."""
    compiled = (
        Strategy("dyn_tp_resize_sync")
        .long(enter=close > 105.0, exit=False)
        .short(enter=close < 95.0, exit=False)
        .size(qty=20.0)
        .stop_loss(long_offset=10.0, short_offset=15.0)
        .take_profit(long_at=close + 8.0, short_at=close - 12.0, dynamic=True)
        .compile(instruments={"XYZ100": "XYZ100-USD-PERP.HYPERLIQUID"}, timeframe="3m")
    )
    iid = InstrumentId.from_str("XYZ100-USD-PERP.HYPERLIQUID")
    inst = build_synthetic_instrument(
        alias="XYZ100",
        instrument_id=iid,
        venue_spec=PRESET_VENUES["HYPERLIQUID_HIP3"],
        price_precision=2,
    )

    tape = compiled._tape
    base_idx = tape.base_tf_idx
    tape.ohlcv[base_idx, 0, :4] = 104.0
    tape.ohlcv[base_idx, 0, 4] = 100.0
    tape.prev_close[base_idx, 0] = 104.0
    tape.has_init_bar[base_idx, 0] = True
    tape.step_active[base_idx, 0] = True
    tape.sub_tapes[base_idx].step(
        tape.fbuf, tape.bbuf, tape.ohlcv[base_idx], tape.step_active[base_idx]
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
        tp_val=85.0,
    )

    open_orders: dict[ClientOrderId, Any] = {
        tp_cid: SimpleNamespace(
            quantity=inst.make_qty(8.0), price=inst.make_price(85.0), trigger_price=None
        )
    }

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

    monkeypatch.setattr(compiled, "modify_order", _on_modify)

    compiled._check_mode_a_dynamic_targets_and_scale_out(0, T0_NS + 2 * HOUR_NS)
    assert math.isclose(ctx.frozen_risk.tp_val, 92.0)
    assert open_orders[tp_cid].price == inst.make_price(92.0)

    compiled.on_order_expired(
        cast("Any", SimpleNamespace(client_order_id=entry_rem_cid, instrument_id=iid))
    )
    assert open_orders[tp_cid].quantity == inst.make_qty(12.0)
    assert open_orders[tp_cid].price == inst.make_price(92.0)


def test_multi_asset_simultaneous_long_and_short_directional_risk() -> None:
    """Verify multi-symbol Mode A applies independent directional SL/TP/max_hold concurrently."""
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")
    btc_rows = _hourly_rows(
        [
            (100.0, 106.5, 100.0, 106.0),
            (106.0, 106.5, 105.0, 105.5),
            (105.5, 106.0, 104.8, 105.2),
            (105.2, 105.5, 99.5, 100.0),
            (100.0, 100.5, 99.5, 100.0),
        ],
        vol=5000.0,
    )
    eth_rows = _hourly_rows(
        [
            (100.0, 100.0, 93.5, 94.0),
            (94.0, 97.0, 93.8, 96.0),
            (96.0, 96.5, 95.5, 96.0),
            (96.0, 96.5, 95.5, 96.0),
            (96.0, 96.5, 95.5, 96.0),
        ],
        vol=3000.0,
    )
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
        spec, instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id}, timeframe="1h"
    )
    all_bars = sorted(
        [*make_bars(btc, btc_rows), *make_bars(eth, eth_rows)],
        key=lambda b: int(b.ts_event),
    )
    res = run_engine(compiled, instruments=[btc, eth], bars=all_bars, capital=100_000.0)

    assert res["diagnostics"]["stop_hits"] == 0 and res["diagnostics"]["max_hold_exits"] == 2
    by_sym = {str(p.instrument_id): p for p in res["positions"]}
    assert by_sym["BTCUSDT.BINANCE"].entry is OrderSide.BUY
    assert by_sym["ETHUSDT.BINANCE"].entry is OrderSide.SELL
    assert int(by_sym["BTCUSDT.BINANCE"].duration_ns) == 2 * HOUR_NS
    assert int(by_sym["ETHUSDT.BINANCE"].duration_ns) == 4 * HOUR_NS
