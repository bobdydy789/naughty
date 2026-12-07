"""Unit, BacktestEngine, and 3-way parity tests for Mode A two-sided OCO entry orders."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import pytest
from nautilus_trader.model import ClientOrderId, ContingencyType, OrderSide, OrderStatus, OrderType

from conftest import HOUR_NS, T0_NS, make_bar_df, make_bars, make_linear_perp, run_engine
from naughty.compiler import LifecycleFSM, LifecycleState, NaughtyStrategy, compile_strategy
from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleActionKind,
    LifecycleContext,
    UnfilledTerminationOutcome,
)
from naughty.expr import InvalidExprError, close, high, in_session, low, volume
from naughty.live import verify_parity
from naughty.strategy import Order, PriceRuleKind, Strategy
from naughty.strategy.specs import EntryConflictPolicy
from naughty.ta import rolling_max, rolling_min

type _OhlcRow = tuple[float, float, float, float]


def _hourly_rows(
    ohlc_rows: list[_OhlcRow], *, start_ns: int = T0_NS, vol: float = 1000.0
) -> list[tuple[int, float, float, float, float, float]]:
    return [
        (start_ns + i * HOUR_NS, o, h, lo, c, vol)
        for i, (o, h, lo, c) in enumerate(ohlc_rows, start=1)
    ]


def _run_btc(
    spec: Strategy, ohlc_rows: list[_OhlcRow], *, vol: float = 1000.0
) -> tuple[NaughtyStrategy, dict[str, Any]]:
    inst = make_linear_perp("BTCUSDT")
    compiled = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    bars = make_bars(inst, _hourly_rows(ohlc_rows, vol=vol))
    return compiled, run_engine(compiled, instruments=[inst], bars=bars, capital=100_000.0)


def _entry_orders(res: dict[str, Any], order_type: OrderType = OrderType.STOP_MARKET) -> list[Any]:
    return [o for o in res["orders"] if o.order_type is order_type and not o.is_reduce_only]


def _make_orb_strategy(
    name: str = "orb_oco",
    *,
    enter: Any = None,
    long_order: Any = None,
    short_order: Any = None,
    expire: str | None = "3h",
    use_oco: bool = True,
    qty: float = 10.0,
    with_risk: bool = True,
) -> Strategy:
    sig = in_session("UTC", "01:00", "01:00") if enter is None else enter
    strat = (
        Strategy(name)
        .long(
            enter=sig,
            order=Order.stop(at=105.0, expire=expire) if long_order is None else long_order,
            reenter="on_reset",
        )
        .short(
            enter=sig,
            order=Order.stop(at=95.0, expire=expire) if short_order is None else short_order,
            reenter="on_reset",
        )
        .size(qty=qty)
    )
    if with_risk:
        strat = strat.stop_loss(long_pct=0.02, short_pct=0.03).take_profit(
            long_pct=0.04, short_pct=0.05
        )
    return strat.entry_conflict("oco") if use_oco else strat


def _make_oco_fsm(expire: str = "3b") -> LifecycleFSM:
    spec = _make_orb_strategy("fsm_oco", expire=expire)
    return LifecycleFSM(
        symbol="BTCUSDT",
        long_rule=spec.long_rule,
        short_rule=spec.short_rule,
        max_hold=None,
        entry_conflict=EntryConflictPolicy.OCO,
    )


def _begin_oco(
    fsm: LifecycleFSM,
    *,
    buy_cid: ClientOrderId | None = None,
    sell_cid: ClientOrderId | None = None,
    ts: int = T0_NS,
    buy_risk: FrozenRiskSpec | None = None,
    sell_risk: FrozenRiskSpec | None = None,
) -> None:
    fsm.begin_entry(
        side=OrderSide.BUY,
        entry_order_id=buy_cid or ClientOrderId("O-BUY-1"),
        ts_event=ts,
        deadline_ns=None,
        frozen_risk=buy_risk or FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.02),
        oco_side=OrderSide.SELL,
        oco_entry_order_id=sell_cid or ClientOrderId("O-SELL-2"),
        oco_deadline_ns=None,
        oco_frozen_risk=sell_risk or FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.03),
    )


def _assert_single_closed(
    res: dict[str, Any], side: OrderSide, *, diag: dict[str, int] | None = None
) -> None:
    for k, v in (diag or {}).items():
        assert res["diagnostics"][k] == v
    assert len(res["positions"]) == 1
    assert res["positions"][0].entry is side
    assert res["positions"][0].is_closed
    assert res["net_positions"]["BTCUSDT.BINANCE"] == 0.0


# --- 1. Builder API, Plan & Static Validation Tests ---


def test_entry_conflict_builder_and_plan_introspection() -> None:
    base = _make_orb_strategy("orb_plan", use_oco=False)
    assert base.entry_conflict_policy is EntryConflictPolicy.SKIP
    plan_skip = base.inspect(timeframe="1h")
    assert plan_skip.entry_conflict_policy is EntryConflictPolicy.SKIP
    assert "entry_conflict:" not in str(plan_skip)

    oco_str = base.entry_conflict("oco")
    assert oco_str == base.entry_conflict(EntryConflictPolicy.OCO)
    assert oco_str.entry_conflict_policy is EntryConflictPolicy.OCO
    assert base.entry_conflict_policy is EntryConflictPolicy.SKIP  # immutable

    plan_oco = oco_str.inspect(timeframe="1h")
    assert plan_oco.entry_conflict_policy is EntryConflictPolicy.OCO
    assert "entry_conflict: oco" in str(plan_oco)
    assert oco_str.entry_conflict("skip").entry_conflict_policy is EntryConflictPolicy.SKIP

    with pytest.raises(InvalidExprError, match="entry_conflict"):
        base.entry_conflict(cast("Any", "both"))
    with pytest.raises(InvalidExprError, match="entry_conflict_policy"):
        replace(base, entry_conflict_policy=cast("Any", "oco"))


@pytest.mark.parametrize(
    ("strat", "match"),
    [
        (Strategy("m_b").weights(close.lag(1)).entry_conflict("oco"), "only valid for Mode A"),
        (
            Strategy("l_only")
            .long(enter=close > 100.0, order=Order.stop(at=105.0))
            .size(qty=1.0)
            .entry_conflict("oco"),
            r"both \.long\(\.\.\.\) and \.short\(\.\.\.\)",
        ),
        (
            Strategy("s_only")
            .short(enter=close < 100.0, order=Order.stop(at=95.0))
            .size(qty=1.0)
            .entry_conflict("oco"),
            r"both \.long\(\.\.\.\) and \.short\(\.\.\.\)",
        ),
        (
            Strategy("m_l")
            .long(enter=True, order=Order.market())
            .short(enter=True, order=Order.stop(at=95.0))
            .size(qty=1.0)
            .entry_conflict("oco"),
            "non-market orders",
        ),
        (
            Strategy("m_s")
            .long(enter=True, order=Order.limit(at=95.0))
            .short(enter=True, order=Order.market())
            .size(qty=1.0)
            .entry_conflict("oco"),
            "non-market orders",
        ),
        (
            Strategy("m_b2").long(enter=True).short(enter=True).size(qty=1.0).entry_conflict("oco"),
            "non-market orders",
        ),
        (
            Strategy("la_sh")
            .long(enter=True, order=Order.stop(at=105.0))
            .short(enter=True, order=Order.stop(at=95.0))
            .size(qty=1.0)
            .stop_loss(pct=0.02, sl_anchor="limit_price")
            .entry_conflict("oco"),
            "sl_anchor='limit_price'",
        ),
        (
            Strategy("la_d")
            .long(enter=True, order=Order.limit(at=95.0))
            .short(enter=True, order=Order.limit(at=105.0))
            .size(qty=1.0)
            .stop_loss(long_pct=0.02, short_pct=0.03, sl_anchor="limit_price")
            .entry_conflict("oco"),
            "sl_anchor='limit_price'",
        ),
    ],
)
def test_entry_conflict_oco_static_validation_errors(strat: Strategy, match: str) -> None:
    with pytest.raises(InvalidExprError, match=match):
        strat.inspect(timeframe="1h")


def test_entry_conflict_oco_allows_stop_limit_and_mixed_orders() -> None:
    mixed = (
        Strategy("oco_mixed")
        .long(enter=True, order=Order.stop(at=105.0))
        .short(enter=True, order=Order.limit(at=110.0))
        .size(qty=1.0)
        .stop_loss(pct=0.02, sl_anchor="fill_price")
        .entry_conflict("oco")
    )
    assert mixed.inspect(timeframe="1h").entry_conflict_policy is EntryConflictPolicy.OCO


# --- 2. LifecycleContext & LifecycleFSM Unit Tests ---


def test_lifecycle_context_oco_serialization_and_tracked_ids() -> None:
    buy_cid, sell_cid = ClientOrderId("O-BUY-1"), ClientOrderId("O-SELL-2")
    ctx = LifecycleContext(
        state=LifecycleState.ENTRY_WORKING,
        side=OrderSide.BUY,
        entry_order_id=buy_cid,
        entry_deadline_ns=T0_NS + 3 * HOUR_NS,
        frozen_risk=FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.02),
        oco_side=OrderSide.SELL,
        oco_entry_order_id=sell_cid,
        oco_entry_deadline_ns=T0_NS + 4 * HOUR_NS,
        oco_frozen_risk=FrozenRiskSpec(
            sl_kind=PriceRuleKind.PCT, sl_val=0.04, tp_kind=PriceRuleKind.PCT, tp_val=0.08
        ),
    )
    assert set(ctx.tracked_order_ids()) == {buy_cid, sell_cid}

    raw = ctx.to_dict()
    restored = LifecycleContext.from_dict(raw)
    assert restored.to_dict() == raw
    assert restored.oco_side is OrderSide.SELL
    assert restored.oco_entry_order_id == sell_cid
    assert restored.oco_entry_deadline_ns == T0_NS + 4 * HOUR_NS
    assert restored.oco_frozen_risk is not None
    assert math.isclose(restored.oco_frozen_risk.sl_val, 0.04)
    assert math.isclose(restored.oco_frozen_risk.tp_val, 0.08)

    legacy = LifecycleContext.from_dict({k: v for k, v in raw.items() if not k.startswith("oco_")})
    assert (
        legacy.oco_side,
        legacy.oco_entry_order_id,
        legacy.oco_entry_deadline_ns,
        legacy.oco_frozen_risk,
    ) == (None, None, None, None)


@pytest.mark.parametrize(
    ("first_key", "surv_side", "surv_sl"),
    [("sell", OrderSide.BUY, 0.02), ("buy", OrderSide.SELL, 0.03)],
)
def test_lifecycle_fsm_oco_unfilled_termination_waits_for_both_legs(
    first_key: str, surv_side: OrderSide, surv_sl: float
) -> None:
    buy_cid, sell_cid = ClientOrderId("O-BUY-1"), ClientOrderId("O-SELL-2")
    first_cid, second_cid = (sell_cid, buy_cid) if first_key == "sell" else (buy_cid, sell_cid)
    fsm = _make_oco_fsm()
    _begin_oco(fsm, buy_cid=buy_cid, sell_cid=sell_cid)

    assert (
        fsm.on_order_terminated_unfilled(first_cid, is_position_flat=True)
        is UnfilledTerminationOutcome.CANCEL_OCO_SIBLING
    )
    assert fsm.ctx.state is LifecycleState.ENTRY_WORKING
    assert fsm.ctx.entry_order_id == second_cid
    assert fsm.ctx.side is surv_side
    assert math.isclose(fsm.ctx.frozen_risk.sl_val, surv_sl)
    assert fsm.ctx.oco_entry_order_id is None

    assert (
        fsm.on_order_terminated_unfilled(second_cid, is_position_flat=True)
        is UnfilledTerminationOutcome.NONE
    )
    assert fsm.ctx.state is LifecycleState.FLAT_READY
    assert fsm.ctx.entry_order_id is None


def test_lifecycle_fsm_oco_bar_expiry_increments_once_and_no_open_conflict() -> None:
    fsm = _make_oco_fsm("3b")
    _begin_oco(
        fsm,
        buy_cid=ClientOrderId("O-B"),
        sell_cid=ClientOrderId("O-S"),
        ts=T0_NS + HOUR_NS,
        buy_risk=FrozenRiskSpec(),
        sell_risk=FrozenRiskSpec(),
    )
    for step_i in (2, 3):
        dec, conflict = fsm.on_step(
            ts_event=T0_NS + step_i * HOUR_NS,
            long_enter=False,
            long_exit=False,
            short_enter=False,
            short_exit=False,
        )
        assert dec.action is LifecycleActionKind.NONE and not conflict
    assert fsm.ctx.entry_bars_elapsed == 2

    dec_exp, _ = fsm.on_step(
        ts_event=T0_NS + 4 * HOUR_NS,
        long_enter=False,
        long_exit=False,
        short_enter=False,
        short_exit=False,
    )
    assert dec_exp.action is LifecycleActionKind.CANCEL_EXPIRED_ENTRY
    assert fsm.ctx.entry_bars_elapsed == 3

    fsm.on_entry_fill(fill_qty=10.0, fill_px=105.0, leaves_qty=0.0, ts_event=T0_NS + 4 * HOUR_NS)
    assert fsm.ctx.state is LifecycleState.OPEN_PROTECTED
    assert fsm.ctx.oco_entry_order_id is None
    dec_open, conflict_open = fsm.on_step(
        ts_event=T0_NS + 5 * HOUR_NS,
        long_enter=True,
        long_exit=False,
        short_enter=True,
        short_exit=False,
    )
    assert dec_open.action is LifecycleActionKind.NONE and conflict_open is False


# --- 3. NautilusTrader BacktestEngine Execution Tests ---


def test_default_skip_policy_preserves_conflict_skip_backward_compat() -> None:
    ohlc = [(100.0, 102.0, 98.0, 100.0), (100.0, 110.0, 99.0, 109.0), (109.0, 112.0, 108.0, 111.0)]
    _, res = _run_btc(_make_orb_strategy("orb_skip", use_oco=False), ohlc)
    assert res["diagnostics"]["conflict_skips"] == 1
    assert len(res["orders"]) == 0 and len(res["positions"]) == 0


def test_oco_upper_break_fills_buy_cancels_sell_and_hits_tp() -> None:
    ohlc = [
        (100.0, 102.0, 98.0, 100.0),
        (100.0, 106.0, 99.5, 105.5),
        (105.5, 110.5, 104.5, 110.0),
        (110.0, 110.0, 90.0, 91.0),
    ]
    compiled, res = _run_btc(_make_orb_strategy("orb_long_tp"), ohlc)
    _assert_single_closed(
        res, OrderSide.BUY, diag={"conflict_skips": 0, "tp_hits": 1, "stop_hits": 0}
    )
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY

    by_side = {o.side: o for o in _entry_orders(res)}
    assert len(by_side) == 2
    assert by_side[OrderSide.BUY].status is OrderStatus.FILLED
    assert by_side[OrderSide.SELL].status is OrderStatus.CANCELED
    assert all(o.contingency_type is ContingencyType.OCO for o in by_side.values())


@pytest.mark.parametrize(
    ("session_flat", "ohlc", "diag_key"),
    [
        (
            None,
            [
                (100.0, 102.0, 98.0, 100.0),
                (100.0, 106.0, 104.0, 105.5),
                (105.5, 105.8, 102.0, 102.5),
                (102.5, 103.0, 90.0, 91.0),
            ],
            "stop_hits",
        ),
        (
            "04:00",
            [
                (100.0, 102.0, 98.0, 100.0),
                (100.0, 106.0, 104.0, 105.5),
                (105.5, 107.0, 104.5, 106.0),
                (106.0, 107.0, 105.0, 106.5),
                (106.5, 107.0, 105.0, 106.0),
            ],
            "session_flattens",
        ),
    ],
)
def test_oco_upper_break_hits_sl_and_session_flatten(
    session_flat: str | None, ohlc: list[_OhlcRow], diag_key: str
) -> None:
    spec = _make_orb_strategy(f"orb_long_{diag_key}")
    if session_flat is not None:
        spec = spec.session_flatten(session_flat, tz="UTC")
    _, res = _run_btc(spec, ohlc)
    _assert_single_closed(res, OrderSide.BUY, diag={diag_key: 1})


def test_oco_lower_break_fills_sell_cancels_buy_and_uses_short_risk() -> None:
    ohlc = [
        (100.0, 102.0, 98.0, 100.0),
        (100.0, 101.0, 94.0, 94.5),
        (94.5, 97.2, 94.0, 96.0),  # 97.2 > 2% long SL (96.9) but < 3% short SL (97.85)
        (96.0, 96.2, 89.5, 90.0),
        (90.0, 110.0, 89.0, 109.0),
    ]
    _, res = _run_btc(_make_orb_strategy("orb_short_tp"), ohlc)
    _assert_single_closed(
        res, OrderSide.SELL, diag={"conflict_skips": 0, "stop_hits": 0, "tp_hits": 1}
    )

    by_side = {o.side: o for o in _entry_orders(res)}
    assert len(by_side) == 2
    assert by_side[OrderSide.SELL].status is OrderStatus.FILLED
    assert by_side[OrderSide.BUY].status is OrderStatus.CANCELED

    reduce_orders = [o for o in res["orders"] if o.is_reduce_only]
    sl_ord = next(o for o in reduce_orders if o.order_type is OrderType.STOP_MARKET)
    tp_ord = next(o for o in reduce_orders if o.order_type is OrderType.LIMIT)
    assert sl_ord.side is OrderSide.BUY and tp_ord.side is OrderSide.BUY
    assert math.isclose(float(sl_ord.trigger_price.as_double()), 95.0 * 1.03, rel_tol=1e-4)
    assert math.isclose(float(tp_ord.price.as_double()), 95.0 * 0.95, rel_tol=1e-4)


@pytest.mark.parametrize("expire_spec", ["3h", "3b"])
def test_oco_expiry_cancels_both_legs_and_rearms_next_day(expire_spec: str) -> None:
    ohlc: list[_OhlcRow] = [(100.0, 102.0, 98.0, 100.0) for _ in range(28)]
    ohlc[4] = (100.0, 108.0, 99.0, 100.0)
    ohlc[25] = (100.0, 106.5, 99.5, 106.0)
    ohlc[26] = (106.0, 111.0, 105.0, 110.5)

    compiled, res = _run_btc(_make_orb_strategy(f"orb_exp_{expire_spec}", expire=expire_spec), ohlc)
    _assert_single_closed(res, OrderSide.BUY, diag={"conflict_skips": 0, "tp_hits": 1})
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY

    entries = _entry_orders(res)
    assert len(entries) == 4
    assert sum(o.status is OrderStatus.FILLED for o in entries) == 1
    assert sum(o.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED) for o in entries) == 3


def test_oco_session_flatten_while_entry_working_cancels_both_and_rearms() -> None:
    spec = _make_orb_strategy("orb_sf_working", expire=None).session_flatten("04:00", tz="UTC")
    ohlc: list[_OhlcRow] = [(100.0, 102.0, 98.0, 100.0) for _ in range(28)]
    ohlc[4] = (100.0, 108.0, 92.0, 100.0)
    ohlc[25] = (100.0, 101.0, 93.5, 94.0)
    ohlc[26] = (94.0, 94.5, 89.0, 89.5)

    compiled, res = _run_btc(spec, ohlc)
    _assert_single_closed(res, OrderSide.SELL, diag={"tp_hits": 1})
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY


def test_oco_outside_bar_fills_only_one_side() -> None:
    ohlc = [(100.0, 102.0, 98.0, 100.0), (100.0, 108.0, 92.0, 106.0), (106.0, 107.0, 105.0, 106.0)]
    _, res = _run_btc(_make_orb_strategy("orb_outside"), ohlc)
    entries = _entry_orders(res)
    assert len(entries) == 2 and sorted(o.status.name for o in entries) == ["CANCELED", "FILLED"]
    assert len(res["positions"]) == 1


def test_oco_limit_straddle_fills_buy_limit_and_cancels_sell_limit() -> None:
    spec = (
        _make_orb_strategy(
            "limit_straddle",
            long_order=Order.limit(at=96.0, expire="3h"),
            short_order=Order.limit(at=104.0, expire="3h"),
            qty=5.0,
            with_risk=False,
        )
        .stop_loss(pct=0.03)
        .take_profit(pct=0.05)
    )
    ohlc = [
        (100.0, 102.0, 98.0, 100.0),
        (100.0, 101.0, 95.0, 97.0),
        (97.0, 103.0, 96.5, 102.0),
        (102.0, 108.0, 101.0, 107.0),
    ]
    _, res = _run_btc(spec, ohlc)
    _assert_single_closed(res, OrderSide.BUY, diag={"tp_hits": 1})
    by_side = {o.side: o for o in _entry_orders(res, OrderType.LIMIT)}
    assert len(by_side) == 2
    assert by_side[OrderSide.BUY].status is OrderStatus.FILLED
    assert by_side[OrderSide.SELL].status is OrderStatus.CANCELED


@pytest.mark.parametrize("long_valid", [True, False])
def test_oco_graceful_fallback_when_one_or_both_legs_invalid(long_valid: bool) -> None:
    nan_px = close.lag(10)
    spec = _make_orb_strategy(
        f"oco_valid_{long_valid}",
        long_order=Order.stop(at=105.0 if long_valid else nan_px, expire="3h"),
        short_order=Order.stop(at=nan_px, expire="3h"),
        qty=5.0,
        with_risk=False,
    )
    if long_valid:
        spec = spec.stop_loss(pct=0.02).take_profit(pct=0.04)
    ohlc = [(100.0, 102.0, 98.0, 100.0), (100.0, 106.5, 99.5, 106.0), (106.0, 111.0, 105.0, 110.5)]
    compiled, res = _run_btc(spec, ohlc)
    if long_valid:
        _assert_single_closed(res, OrderSide.BUY, diag={"tp_hits": 1})
        assert len(_entry_orders(res)) == 1
    else:
        assert len(res["orders"]) == 0
        assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY


def test_oco_multi_asset_respects_max_slots_and_rank_by() -> None:
    btc, eth = make_linear_perp("BTCUSDT"), make_linear_perp("ETHUSDT")
    ohlc = [(100.0, 102.0, 98.0, 100.0), (100.0, 106.5, 99.5, 106.0), (106.0, 111.0, 105.0, 110.5)]
    all_bars = sorted(
        [
            *make_bars(btc, _hourly_rows(ohlc, vol=5000.0)),
            *make_bars(eth, _hourly_rows(ohlc, vol=1000.0)),
        ],
        key=lambda b: int(b.ts_event),
    )
    spec = (
        _make_orb_strategy("multi_oco_slots", with_risk=False)
        .size(qty=5.0, max_slots=1, rank_by=volume)
        .stop_loss(pct=0.02)
        .take_profit(pct=0.04)
    )
    compiled = compile_strategy(
        spec, instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id}, timeframe="1h"
    )
    res = run_engine(compiled, instruments=[btc, eth], bars=all_bars, capital=100_000.0)
    assert res["diagnostics"]["conflict_skips"] == 0 and res["diagnostics"]["tp_hits"] == 1
    assert len(res["positions"]) == 1
    assert str(res["positions"][0].instrument_id) == "BTCUSDT.BINANCE"
    assert res["positions"][0].entry is OrderSide.BUY


# --- 4. 3-Way Replay & Checkpoint Parity Verification ---


def test_verify_parity_mode_a_oco_entry_three_way() -> None:
    """Verify 3-way batch / hydrated / checkpoint parity for Mode A OCO straddle breakout."""
    closes, highs, lows = [100.0] * 72, [101.0] * 72, [99.0] * 72
    highs[6], closes[6] = 103.5, 103.0
    highs[7], closes[7], lows[7] = 109.0, 108.5, 102.5
    for i in range(25, 34):
        closes[i], highs[i], lows[i] = 100.0, 100.5, 99.5
    highs[34], closes[34] = 105.0, 100.0
    lows[54], closes[54] = 97.0, 97.5
    lows[55], closes[55], highs[55] = 91.0, 91.5, 98.0

    df = make_bar_df(
        datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        72,
        step_minutes=60,
        prices=closes,
        highs=highs,
        lows=lows,
        flat_volume=10_000.0,
    )
    box_high, box_low = rolling_max(high, 4) + 1.0, rolling_min(low, 4) - 1.0
    is_open = in_session("UTC", "06:00", "06:00")
    strat = (
        _make_orb_strategy(
            "orb_oco_parity_3way",
            enter=is_open,
            long_order=Order.stop(at=box_high, expire="3h"),
            short_order=Order.stop(at=box_low, expire="3h"),
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .watch(box_high=box_high, box_low=box_low)
    )
    report = verify_parity(
        strat,
        data={"BTCUSDT": df},
        timeframe="1h",
        warmup_bars=5,
        restart_bar=31,
        capital=100_000.0,
    )
    assert report.passed, report.summary()
    assert report.mismatches == () and report.trade_parity_checked is True
    assert report.batch_trades == report.hydrated_trades == 2


def test_oco_asymmetric_expiry_cancels_pair_and_mixed_stop_limit_executes() -> None:
    """Asymmetric expiry cancels the OCO pair cleanly; mixed stop+limit OCO executes end-to-end."""
    c_asym, res_asym = _run_btc(
        _make_orb_strategy(
            "oco_asym_wall",
            long_order=Order.stop(at=105.0, expire="90m"),
            short_order=Order.stop(at=95.0, expire="5h"),
            qty=5.0,
            with_risk=False,
        ),
        [(100.0, 102.0, 98.0, 100.0)] * 3 + [(100.0, 101.0, 90.0, 91.0)],
    )
    assert len(res_asym["positions"]) == 0
    assert c_asym.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    statuses = {o.side: o.status for o in res_asym["orders"]}
    # With manage_gtd_expiry=True, mid-bar GTD orders are canceled at the exact wall-clock
    # deadline (CANCELED) before the next bar's venue expiration sweep (EXPIRED).
    assert statuses[OrderSide.BUY] in (OrderStatus.EXPIRED, OrderStatus.CANCELED)
    assert statuses[OrderSide.SELL] is OrderStatus.CANCELED

    strat_mixed = (
        _make_orb_strategy(
            "oco_mixed_exec",
            short_order=Order.limit(at=104.0, expire="3h"),
            qty=5.0,
            with_risk=False,
        )
        .stop_loss(pct=0.05)
        .take_profit(pct=0.05)
    )
    c_mix, res_mix = _run_btc(
        strat_mixed,
        [(100.0, 101.0, 99.0, 100.0), (100.0, 104.5, 99.5, 103.5), (103.5, 104.0, 98.0, 98.5)],
    )
    _assert_single_closed(res_mix, OrderSide.SELL, diag={"tp_hits": 1})
    assert c_mix.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    assert c_mix._order_to_tradable_idx == {}


def test_oco_flat_lockout_on_multibar_window_blocks_locked_side_only() -> None:
    """Under on_reset + entry_conflict('oco'), closing BUY locks out BUY but allows SELL."""
    spec = (
        _make_orb_strategy(
            "oco_lockout_window",
            enter=in_session("UTC", "01:00", "04:00"),
            qty=5.0,
            with_risk=False,
        )
        .stop_loss(pct=0.02)
        .take_profit(pct=0.04)
    )
    ohlc = [
        (100.0, 102.0, 98.0, 100.0),
        (100.0, 106.0, 99.5, 105.5),
        (105.5, 110.5, 104.5, 100.0),
        (100.0, 107.0, 94.0, 94.5),
        (94.5, 95.0, 89.0, 89.5),
    ]
    _, res = _run_btc(spec, ohlc)
    assert [p.entry for p in res["positions"]] == [OrderSide.BUY, OrderSide.SELL]
    assert res["diagnostics"]["tp_hits"] == 2
    assert len(_entry_orders(res)) == 3


def test_oco_dust_skip_counts_once_when_both_legs_fail_min_limits() -> None:
    """When both OCO legs fail min-qty limits on one bar, dust_skips increments at most once."""
    spec = _make_orb_strategy("oco_dust", qty=1e-9, with_risk=False)
    _, res = _run_btc(spec, [(100.0, 102.0, 98.0, 100.0), (100.0, 106.0, 94.0, 100.0)])
    assert len(res["orders"]) == 0 and res["diagnostics"]["dust_skips"] == 1
