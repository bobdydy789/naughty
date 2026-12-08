"""Regression tests for compiler subpackage hardening (P0/P1/P2 fixes)."""

from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    ClientOrderId,
    CryptoPerpetual,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    Price,
    Quantity,
    Symbol,
    Venue,
)

import naughty as nt
import naughty.compiler as comp
from naughty.compiler import (
    BarFreshness,
    BarrierPhase,
    LifecycleActionKind,
    LifecycleState,
    NaughtyStrategy,
    RebalancePhase,
    StopCooldownState,
    UnfilledTerminationOutcome,
    _is_timeframe_boundary,
)
from naughty.compiler._primitives import (
    _build_inst_meta,
    _next_flatten_ts_ns,
    _quantize_qty_down,
)
from naughty.compiler.persistence import reconcile_open_state
from naughty.expr import close
from naughty.runner import PRESET_VENUES, build_synthetic_instrument
from naughty.strategy import SessionFlattenSpec, StrategyMode


def _attach_mock_oms(
    compiled: NaughtyStrategy,
    *,
    cache: Any,
    portfolio: Any,
    factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    submitted: list[Any],
    modified: list[tuple[ClientOrderId, Any, Any, Any]],
    canceled: list[ClientOrderId],
) -> None:
    object.__setattr__(compiled, "_mock_cache", cache)
    object.__setattr__(compiled, "_mock_portfolio", portfolio)
    object.__setattr__(compiled, "_mock_factory", factory)
    compiled.__class__ = type(
        "_HardeningTestNaughtyStrategy",
        (NaughtyStrategy,),
        {
            "cache": property(lambda self: self._mock_cache),
            "portfolio": property(lambda self: self._mock_portfolio),
            "order_factory": property(lambda self: self._mock_factory),
        },
    )
    monkeypatch.setattr(compiled, "submit_order", lambda order, *a, **kw: submitted.append(order))
    monkeypatch.setattr(
        compiled,
        "modify_order",
        lambda client_order_id, quantity=None, price=None, trigger_price=None, *a, **kw: (
            modified.append((client_order_id, quantity, price, trigger_price))
        ),
    )
    monkeypatch.setattr(
        compiled,
        "cancel_order",
        lambda client_order_id, *a, **kw: canceled.append(client_order_id),
    )


def _step_single_bar_on_tape(compiled: NaughtyStrategy, close_px: float) -> None:
    base_idx = compiled._tape.base_tf_idx
    compiled._tape.ohlcv[base_idx, 0, :4] = close_px
    compiled._tape.ohlcv[base_idx, 0, 4] = 100.0
    compiled._tape.prev_close[base_idx, 0] = close_px
    compiled._tape.has_init_bar[base_idx, 0] = True
    compiled._tape.step_active[base_idx, 0] = True
    compiled._tape.sub_tapes[base_idx].step(
        compiled._tape.fbuf,
        compiled._tape.bbuf,
        compiled._tape.ohlcv[base_idx],
        compiled._tape.step_active[base_idx],
    )


def test_scale_out_breakeven_sl_not_clobbered_by_order_accepted_or_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1: OrderAccepted / recovery after scale_out must not clobber BE price or remaining qty."""
    strat = (
        nt.Strategy("p0_1_be_preserve")
        .long(enter=close < 95.0)
        .size(qty=20.0)
        .stop_loss(offset=10.0)
        .scale_out(
            fraction=0.5,
            target=105.0,
            be_trigger=105.0,
            be_offset=2.0,
            runner_target=120.0,
        )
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
    _step_single_bar_on_tape(compiled, 106.0)

    # Simulate open 20-unit long with NO open SL yet so breakeven spawns a brand-new BE stop order
    ctx = compiled.lifecycle_fsms[0].ctx
    ctx.state = LifecycleState.OPEN_PROTECTED
    ctx.side = OrderSide.BUY
    ctx.avg_entry_px = 100.0
    ctx.filled_qty = 20.0
    ctx.protected_qty = 20.0
    assert strat.stop_loss_spec is not None
    ctx.frozen_risk.sl_kind = strat.stop_loss_spec.rule.kind
    ctx.frozen_risk.sl_val = 10.0

    orders_by_cid: dict[ClientOrderId, Any] = {}
    submitted: list[Any] = []
    modified: list[tuple[ClientOrderId, Any, Any, Any]] = []
    canceled: list[ClientOrderId] = []
    net_pos = {"qty": 20.0}

    class _MockFactory:
        def market(self, **kwargs: Any) -> Any:
            ord_obj = SimpleNamespace(
                client_order_id=ClientOrderId("O-TRIM-1"),
                leaves_qty=Quantity(0.0, inst.size_precision),
                **kwargs,
            )
            orders_by_cid[ord_obj.client_order_id] = ord_obj
            return ord_obj

        def stop_market(self, **kwargs: Any) -> Any:
            ord_obj = SimpleNamespace(
                client_order_id=ClientOrderId("O-BESL-1"),
                leaves_qty=kwargs["quantity"],
                **kwargs,
            )
            orders_by_cid[ord_obj.client_order_id] = ord_obj
            return ord_obj

    class _MockCache:
        def instrument(self, q_iid: InstrumentId) -> Any:
            return inst if q_iid == iid else None

        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid in orders_by_cid

        def is_order_pending_cancel_local(self, _cid: ClientOrderId) -> bool:
            return False

        def order(self, cid: ClientOrderId) -> Any:
            return orders_by_cid.get(cid)

    class _MockPortfolio:
        def net_position(self, _iid: InstrumentId) -> float:
            return net_pos["qty"]

    _attach_mock_oms(
        compiled,
        cache=_MockCache(),
        portfolio=_MockPortfolio(),
        factory=_MockFactory(),
        monkeypatch=monkeypatch,
        submitted=submitted,
        modified=modified,
        canceled=canceled,
    )

    compiled._check_mode_a_dynamic_targets_and_scale_out(0, 1_700_000_180_000_000_000)

    assert ctx.scale_out_done is True
    assert ctx.be_moved is True
    assert ctx.be_price == pytest.approx(102.0)
    assert ctx.protected_qty == pytest.approx(10.0)
    be_cid = ctx.sl_order_id
    assert be_cid == ClientOrderId("O-BESL-1")
    assert len(submitted) == 2  # trim + BE stop
    assert float(submitted[1].quantity.as_double()) == pytest.approx(10.0)
    assert float(submitted[1].trigger_price.as_double()) == pytest.approx(102.0)

    # Trim fills -> net_position drops to 10.0; BE SL gets OrderAccepted
    net_pos["qty"] = 10.0
    modified.clear()
    compiled.on_order_accepted(cast("Any", SimpleNamespace(client_order_id=be_cid)))
    assert modified == [], "on_order_accepted must NOT clobber post-scale-out BE SL"

    # Even explicit recovery (e.g. after rejected exit order) must keep qty=10 and BE price=102
    compiled._mode_a.spawn_or_resize_fill_protection(0, precomp=compiled._precomp)
    assert modified == [], "spawn_or_resize_fill_protection must preserve BE price & remaining qty"


def test_scale_out_resizes_tp_and_trail_and_handles_reject_fill_close_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: scale_out resizes SL/TP/trail and handles reject/fill/cancel/reload cleanly."""
    strat = (
        nt.Strategy("p0_2_scaleout_lifecycle")
        .long(enter=close < 95.0)
        .size(qty=20.0)
        .stop_loss(offset=10.0)
        .take_profit(offset=25.0)
        .trailing_stop(offset=8.0)
        .scale_out(fraction=0.5, target=105.0)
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
    _step_single_bar_on_tape(compiled, 106.0)

    sl_cid = ClientOrderId("O-SL-1")
    tp_cid = ClientOrderId("O-TP-1")
    tr_cid = ClientOrderId("O-TR-1")
    ctx = compiled.lifecycle_fsms[0].ctx
    ctx.state = LifecycleState.OPEN_PROTECTED
    ctx.side = OrderSide.BUY
    ctx.avg_entry_px = 100.0
    ctx.filled_qty = 20.0
    ctx.protected_qty = 20.0
    ctx.sl_order_id = sl_cid
    ctx.tp_order_id = tp_cid
    ctx.trail_order_id = tr_cid
    assert strat.stop_loss_spec is not None
    assert strat.take_profit_rule is not None
    assert strat.trailing_stop_rule is not None
    ctx.frozen_risk.sl_kind = strat.stop_loss_spec.rule.kind
    ctx.frozen_risk.sl_val = 10.0
    ctx.frozen_risk.tp_kind = strat.take_profit_rule.kind
    ctx.frozen_risk.tp_val = 25.0
    ctx.frozen_risk.trail_kind = strat.trailing_stop_rule.kind
    ctx.frozen_risk.trail_val = 8.0

    open_orders: dict[ClientOrderId, Any] = {
        sl_cid: SimpleNamespace(
            quantity=inst.make_qty(20.0), trigger_price=inst.make_price(90.0), price=None
        ),
        tp_cid: SimpleNamespace(
            quantity=inst.make_qty(20.0), price=inst.make_price(125.0), trigger_price=None
        ),
        tr_cid: SimpleNamespace(
            quantity=inst.make_qty(20.0), price=None, trigger_price=inst.make_price(92.0)
        ),
    }
    submitted: list[Any] = []
    modified: list[tuple[ClientOrderId, Any, Any, Any]] = []
    canceled: list[ClientOrderId] = []

    class _MockFactory:
        def market(self, **kwargs: Any) -> Any:
            ord_obj = SimpleNamespace(
                client_order_id=ClientOrderId("O-TRIM-1"),
                leaves_qty=Quantity(0.0, inst.size_precision),
                **kwargs,
            )
            open_orders[ord_obj.client_order_id] = ord_obj
            return ord_obj

    class _MockCache:
        def instrument(self, q_iid: InstrumentId) -> Any:
            return inst if q_iid == iid else None

        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid in open_orders

        def is_order_pending_cancel_local(self, _cid: ClientOrderId) -> bool:
            return False

        def order(self, cid: ClientOrderId) -> Any:
            return open_orders.get(cid)

    class _MockPortfolio:
        def net_position(self, _iid: InstrumentId) -> float:
            return 20.0

    _attach_mock_oms(
        compiled,
        cache=_MockCache(),
        portfolio=_MockPortfolio(),
        factory=_MockFactory(),
        monkeypatch=monkeypatch,
        submitted=submitted,
        modified=modified,
        canceled=canceled,
    )

    compiled._check_mode_a_dynamic_targets_and_scale_out(0, 1_700_000_180_000_000_000)

    # All 3 protective orders resized down to 10.0
    resized_cids = {cid for cid, qty, _, _ in modified if qty == inst.make_qty(10.0)}
    assert {sl_cid, tp_cid, tr_cid}.issubset(resized_cids)
    trim_cid = ctx.scale_out_order_id
    assert trim_cid == ClientOrderId("O-TRIM-1")

    # Update mock open order quantities to reflect the shrink
    for cid in (sl_cid, tp_cid, tr_cid):
        open_orders[cid].quantity = inst.make_qty(10.0)

    # on_save -> on_load must register scale_out_order_id in _order_to_tradable_idx
    blob = compiled.on_save()
    reloaded = strat.compile(
        instruments={"XYZ100": "XYZ100-USD-PERP.HYPERLIQUID"},
        timeframe="3m",
    )
    reloaded.on_load(blob)
    assert reloaded._order_to_tradable_idx.get(trim_cid) == 0
    assert reloaded.lifecycle_fsms[0].ctx.scale_out_order_id == trim_cid

    # Rejecting the scale-out order reverts scale_out_done and restores SL/TP/trail qty back to 20.0
    modified.clear()
    open_orders.pop(trim_cid, None)
    compiled.on_order_rejected(
        cast("Any", SimpleNamespace(client_order_id=trim_cid, instrument_id=iid))
    )
    assert ctx.scale_out_done is False
    assert ctx.scale_out_order_id is None
    restored_cids = {cid for cid, qty, _, _ in modified if qty == inst.make_qty(20.0)}
    assert {sl_cid, tp_cid, tr_cid}.issubset(restored_cids)

    # cancel_lifecycle_orders includes scale_out_order_id, and full fill clears scale_out_order_id
    ctx.scale_out_order_id = trim_cid
    open_orders[trim_cid] = SimpleNamespace(
        client_order_id=trim_cid, leaves_qty=Quantity(0.0, inst.size_precision)
    )
    compiled._mode_a.cancel_lifecycle_orders(ctx)
    assert trim_cid in canceled

    compiled.on_order_filled(
        cast("Any", SimpleNamespace(client_order_id=trim_cid, instrument_id=iid))
    )
    assert ctx.scale_out_order_id is None


def test_mode_b_save_load_and_reconcile_invariants() -> None:
    """P0-3: Mode B persists pending rebalance sets/targets & flatten deadline, and reconciles."""
    strat = (
        nt.Strategy("p0_3_mode_b_persist")
        .weights({"BTC": 0.5, "ETH": 0.5}, every="1h")
        .stop_loss(pct=0.05)
        .session_flatten("16:00", tz="UTC")
    )
    inst_map = {
        "BTC": "BTC-USD-PERP.HYPERLIQUID",
        "ETH": "ETH-USD-PERP.HYPERLIQUID",
    }
    s1 = strat.compile(instruments=inst_map, timeframe="1h")
    cid_open = ClientOrderId("O-P1-OPEN")
    cid_closed = ClientOrderId("O-P1-CLOSED")
    cid_stop_closed = ClientOrderId("O-STOP-CLOSED")

    s1.rebalancer_fsm.start_phase1(
        ts_event=1_700_000_000_000_000_000,
        p1_ids={cid_open, cid_closed},
        p2_targets=[(1, 0.5)],
        alert_name="naughty_rebal_timeout_1",
    )
    s1.rebalancer_fsm.trigger_leg_stop(
        leg_idx=0,
        position_sign=1,
        ts_event=1_700_000_000_000_000_000,
        close_order_id=cid_stop_closed,
    )
    s1._mode_b_next_flatten_ns = 1_700_006_400_000_000_000

    blob = s1.on_save()
    s2 = strat.compile(instruments=inst_map, timeframe="1h")
    s2.on_load(blob)

    assert s2.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING
    assert s2.rebalancer_fsm.ctx.cycle_ts_event == 1_700_000_000_000_000_000
    assert s2.rebalancer_fsm.ctx.pending_p1_ids == {cid_open, cid_closed}
    assert s2.rebalancer_fsm.ctx.pending_p2_targets == [(1, 0.5)]
    assert s2.rebalancer_fsm.ctx.legs[0].stop_close_order_id == cid_stop_closed
    assert s2._mode_b_next_flatten_ns == 1_700_006_400_000_000_000

    # Reconcile with cid_open still open -> prunes closed IDs & clears closed stop order
    class _PartialOpenCache:
        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid == cid_open

    reconcile_open_state(
        mode=StrategyMode.MODE_B,
        tradable_inst_ids=s2._tradable_inst_ids,
        lifecycles=s2.lifecycle_fsms,
        order_to_tradable_idx=s2._order_to_tradable_idx,
        rebalancer=s2.rebalancer_fsm,
        loaded_from_state=True,
        cache=_PartialOpenCache(),
        portfolio=None,
        clock=None,
        strategy_id=s2.strategy_id,
    )
    assert s2.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING
    assert s2.rebalancer_fsm.ctx.pending_p1_ids == {cid_open}
    assert s2.rebalancer_fsm.ctx.legs[0].stop_close_order_id is None

    # Reconcile when all orders have terminated -> resets cleanly to IDLE
    class _AllClosedCache:
        def is_order_open(self, _cid: ClientOrderId) -> bool:
            return False

    reconcile_open_state(
        mode=StrategyMode.MODE_B,
        tradable_inst_ids=s2._tradable_inst_ids,
        lifecycles=s2.lifecycle_fsms,
        order_to_tradable_idx=s2._order_to_tradable_idx,
        rebalancer=s2.rebalancer_fsm,
        loaded_from_state=True,
        cache=_AllClosedCache(),
        portfolio=None,
        clock=None,
        strategy_id=s2.strategy_id,
    )
    assert s2.rebalancer_fsm.ctx.phase is RebalancePhase.IDLE
    assert s2.rebalancer_fsm.ctx.pending_p1_ids == set()
    assert s2.rebalancer_fsm.ctx.pending_p2_targets == []


def test_fast_barrier_flushes_incomplete_t1_before_advancing_to_t2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-4: Precomp fast barrier must flush partial T1 when T2 arrives instead of dropping T1."""
    strat = nt.Strategy("p0_4_fast_barrier").long(enter=close > 0.0).size(equal_weight=True)
    compiled = strat.compile(
        instruments={
            "BTC": "BTC-USD-PERP.HYPERLIQUID",
            "ETH": "ETH-USD-PERP.HYPERLIQUID",
        },
        timeframe="1h",
    )
    t1 = 1_700_000_400_000_000_000
    t2 = t1 + 3_600_000_000_000
    ts_arr = np.array([t1, t2], dtype=np.int64)
    vals = np.array([100.0, 101.0], dtype=np.float64)
    vol = np.array([10.0, 10.0], dtype=np.float64)
    ok = compiled.naughty_precompute_backtest_tape(
        {
            ("BTC", "1h"): (ts_arr, vals, vals, vals, vals, vol, {}),
            ("ETH", "1h"): (ts_arr, vals, vals, vals, vals, vol, {}),
        }
    )
    assert ok is True
    assert compiled._precomp.fast_barrier_ready is True

    flushed: list[int] = []

    def _record_step(ts_event: int, *, allow_orders: bool) -> None:
        del allow_orders
        flushed.append(ts_event)

    monkeypatch.setattr(compiled, "_process_precomputed_step", _record_step)

    bt_btc: BarType = compiled._feed_to_bar_type[(0, 0)]
    bt_eth: BarType = compiled._feed_to_bar_type[(0, 1)]

    def _bar(bt: BarType, ts: int) -> Bar:
        p = Price(100.0, 2)
        return Bar(bt, p, p, p, p, Quantity(10.0, 2), ts, ts)

    # Bar 1 of T1 arrives (expecting 2)
    compiled.on_bar(_bar(bt_btc, t1))
    assert flushed == []

    # Bar 1 of T2 arrives before Bar 2 of T1 -> T1 MUST be flushed immediately
    compiled.on_bar(_bar(bt_btc, t2))
    assert flushed == [t1]
    assert compiled.barrier_fsm.ctx.last_flushed_ts_event == t1

    # Late bar for T1 arriving after T2 started collecting counts as late_bar
    compiled.on_bar(_bar(bt_eth, t1))
    assert compiled.barrier_fsm.late_bars == 1
    assert flushed == [t1]

    # Bar 2 of T2 completes and flushes T2
    compiled.on_bar(_bar(bt_eth, t2))
    assert flushed == [t1, t2]


def test_next_flatten_ts_ns_exact_nanosecond_precision() -> None:
    """P0-5: _next_flatten_ts_ns must have zero float64 nanosecond drift."""
    spec_utc = SessionFlattenSpec(time="16:00", tz="UTC")
    bell_ns = int(datetime(2026, 6, 15, 16, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    next_day_ns = int(datetime(2026, 6, 16, 16, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000

    assert _next_flatten_ts_ns(bell_ns - 1, spec_utc) == bell_ns
    assert _next_flatten_ts_ns(bell_ns, spec_utc) == next_day_ns
    assert _next_flatten_ts_ns(bell_ns + 1, spec_utc) == next_day_ns

    # DST spring-forward boundary in America/New_York (2026-03-08 02:00 -> 03:00 EDT)
    spec_ny = SessionFlattenSpec(time="16:00", tz="America/New_York")
    before_dst_ns = int(datetime(2026, 3, 7, 21, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    # 2026-03-08 16:00 EDT == 20:00 UTC (23h after 21:00 UTC prior day)
    expected_edt_ns = int(datetime(2026, 3, 8, 20, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    assert _next_flatten_ts_ns(before_dst_ns, spec_ny) == expected_edt_ns


def test_compiler_subpackage_exports_and_strenum() -> None:
    """P1/P2: Verify backward-compatible __all__ exports, _is_timeframe_boundary, and StrEnum."""
    assert len(comp.__all__) == 23
    assert callable(_is_timeframe_boundary)
    for enum_cls in (
        BarFreshness,
        BarrierPhase,
        LifecycleState,
        LifecycleActionKind,
        UnfilledTerminationOutcome,
        RebalancePhase,
        StopCooldownState,
    ):
        assert issubclass(enum_cls, StrEnum)


def test_quantize_qty_down_preserves_exact_large_quantities() -> None:
    """_quantize_qty_down must not suffer float64 .12f truncation or float Quantity rounding."""
    inst_id = InstrumentId.from_str("MEMEUSDT.BINANCE")
    usdt = Currency.from_str("USDT")
    inst = CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol("MEMEUSDT"),
        base_currency=Currency.from_str("MEME"),
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=6,
        size_precision=6,
        price_increment=Price.from_str("0.000001"),
        size_increment=Quantity.from_str("0.000001"),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )
    meta = _build_inst_meta(inst)

    # Float exact grid value that f"{x:.12f}" previously truncated by 1e-6
    qty_f, qty_obj = _quantize_qty_down(meta, 705965.407695)
    assert qty_obj is not None
    assert qty_obj.as_decimal() == Decimal("705965.407695")
    assert qty_f == pytest.approx(705965.407695, rel=0.0, abs=1e-9)

    # Sub-increment float still floors toward zero (never rounds up)
    _, sub_obj = _quantize_qty_down(meta, 705965.4076959)
    assert sub_obj is not None
    assert sub_obj.as_decimal() == Decimal("705965.407695")

    # 17-significant-digit Decimal (beyond float64 precision) stays exact via from_decimal_dp
    huge = Decimal("10000000000.407695")
    _, huge_obj = _quantize_qty_down(meta, huge)
    assert huge_obj is not None
    assert huge_obj.as_decimal() == huge


def test_mode_a_large_six_dec_position_closes_and_reenters_without_deadlock() -> None:
    """Mode A signal exit & SL must close 705965.407695 to exact 0 without deadlocking."""
    inst_id = InstrumentId.from_str("MEMEUSDT.BINANCE")
    usdt = Currency.from_str("USDT")
    inst = CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol("MEMEUSDT"),
        base_currency=Currency.from_str("MEME"),
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=6,
        size_precision=6,
        price_increment=Price.from_str("0.000001"),
        size_increment=Quantity.from_str("0.000001"),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )
    bt = BarType.from_str("MEMEUSDT.BINANCE-1-HOUR-LAST-EXTERNAL")
    hour_ns = 3_600_000_000_000
    t0 = 1_704_067_200_000_000_000

    # 1. Signal exit followed by a second trade
    strat = (
        nt.Strategy("mode_a_no_close_dust")
        .short(enter=close > 0.014160, exit=close <= 0.014160)
        .size(pct_equity=1.0)
    )
    compiled = nt.compile_strategy(strat, instruments=[str(inst_id)], timeframe="1h")
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(10_000, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_instrument(inst)
    bars = [
        Bar(
            bt,
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Quantity(1000.0, 6),
            t0 + i * hour_ns,
            t0 + i * hour_ns,
        )
        for i, px in enumerate([0.014165, 0.014150, 0.014150, 0.014165, 0.014150, 0.014150])
    ]
    engine.add_data(bars)
    engine.add_strategy(compiled)
    engine.run()

    positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]
    assert len(positions) == 2
    assert all(p.is_closed for p in positions)
    assert engine.portfolio.net_position(inst_id) == Decimal("0")
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY

    # 2. Fill protection stop-loss on 705965.407695 closes to exact 0
    sl_strat = (
        nt.Strategy("mode_a_sl_no_dust")
        .short(enter=close > 0.014160)
        .size(pct_equity=1.0)
        .stop_loss(pct=0.02)
    )
    sl_compiled = nt.compile_strategy(sl_strat, instruments=[str(inst_id)], timeframe="1h")
    sl_engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    sl_engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(10_000, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    sl_engine.add_instrument(inst)
    sl_bars = [
        Bar(
            bt,
            Price(o, 6),
            Price(h, 6),
            Price(lo, 6),
            Price(c, 6),
            Quantity(1000.0, 6),
            t0 + i * hour_ns,
            t0 + i * hour_ns,
        )
        for i, (o, h, lo, c) in enumerate(
            [
                (0.014165, 0.014165, 0.014165, 0.014165),
                (0.014165, 0.014600, 0.014165, 0.014600),
                (0.014150, 0.014150, 0.014150, 0.014150),
            ]
        )
    ]
    sl_engine.add_data(sl_bars)
    sl_engine.add_strategy(sl_compiled)
    sl_engine.run()

    sl_positions = sl_engine.cache.positions()
    assert len(sl_positions) == 1
    assert sl_positions[0].is_closed is True
    assert sl_engine.portfolio.net_position(inst_id) == Decimal("0")
    assert sl_compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
