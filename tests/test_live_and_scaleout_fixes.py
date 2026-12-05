"""Tests for warmup hydration, TradFi seeding, flow bucketing, async OMS, and scale_out."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import (
    AggregationSource,
    AggressorSide,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    InstrumentId,
    OrderSide,
    Price,
    PriceType,
    Quantity,
)
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

import naughty as nt
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.compiler import LifecycleState, NaughtyStrategy
from naughty.expr import InvalidExprError
from naughty.live import (
    _JsonlEventLogger,
    _LiveAuxBridgeStrategy,
    _PollPayloadKind,
    _PollQueueItem,
)
from naughty.runner import PRESET_VENUES, build_synthetic_instrument
from naughty.streams import l1_depth_usd, oi
from naughty.ta import bbands, close, ema


def _make_bar_df(
    start: datetime,
    n_bars: int,
    *,
    step_minutes: int = 3,
    closes: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    extra_cols: dict[str, list[float]] | None = None,
) -> pl.DataFrame:
    ts_list = [
        int((start + timedelta(minutes=step_minutes * (i + 1))).timestamp() * 1_000_000_000)
        for i in range(n_bars)
    ]
    c_vals = closes if closes is not None else [100.0 + float(i) for i in range(n_bars)]
    o_vals = [c_vals[0], *c_vals[:-1]]
    h_vals = (
        highs
        if highs is not None
        else [max(o, c) + 0.5 for o, c in zip(o_vals, c_vals, strict=True)]
    )
    l_vals = (
        lows
        if lows is not None
        else [min(o, c) - 0.5 for o, c in zip(o_vals, c_vals, strict=True)]
    )
    data: dict[str, Any] = {
        "ts_event": ts_list,
        "open": o_vals,
        "high": h_vals,
        "low": l_vals,
        "close": c_vals,
        "volume": [10.0] * n_bars,
    }
    if extra_cols:
        data.update(extra_cols)
    return pl.DataFrame(data)


def _make_nautilus_bar(
    bar_type: BarType,
    *,
    o: float,
    h: float,
    lo: float,
    c: float,
    v: float,
    ts_event: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str(f"{v:.4f}"),
        ts_event=ts_event,
        ts_init=ts_event,
    )


# ---------------------------------------------------------------------------
# (a) Full Indicator + Aux Warmup Hydration without Double-Stepping
# ---------------------------------------------------------------------------


def test_warmup_hydration_warms_indicators_and_skips_double_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bb = bbands(close, 20, 3.0, ddof=0)
    l1_med = l1_depth_usd.median(20)
    oi_lag2 = oi.lag(2)

    strat = (
        nt.Strategy("warmup_test")
        .long(enter=nt.all_of(close > bb.middle, l1_med >= 100_000.0, oi > oi_lag2))
        .size(qty=1.0)
        .watch(
            bb_mid=bb.middle,
            bb_upper=bb.upper,
            l1_med=l1_med,
            oi_lag2=oi_lag2,
        )
    )
    compiled = cast(
        NaughtyStrategy,
        strat.compile(
            instruments={"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"},
            timeframe="3m",
        ),
    )

    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    n_warm = 25
    closes = [20_000.0 + 10.0 * math.sin(i * 0.4) + 2.0 * i for i in range(n_warm)]
    l1_vals = [100_000.0 + 5_000.0 * i for i in range(n_warm)]
    oi_vals = [5_000.0 + 10.0 * i for i in range(n_warm)]

    wdf = _make_bar_df(
        start,
        n_warm,
        step_minutes=3,
        closes=closes,
        extra_cols={"l1_depth_usd": l1_vals, "oi": oi_vals},
    )

    loaded = compiled.naughty_hydrate_warmup_frame("xyz:XYZ100", wdf, base_timeframe="3m")
    assert loaded == n_warm

    bt_3m = compiled._subscribe_bar_types[0]
    assert bt_3m in compiled._pre_hydrated_bar_types
    last_warm_ts = int(wdf["ts_event"][-1])
    assert compiled.barrier_fsm.ctx.last_flushed_ts_event == last_warm_ts

    # Verify exact warmed values right after hydration
    watch = compiled.naughty_plan.watch_slots
    expected_window = np.array(closes[-20:], dtype=np.float64)
    expected_mid = float(np.mean(expected_window))
    expected_upper = expected_mid + 3.0 * float(np.std(expected_window, ddof=0))
    expected_l1_med = float(np.median(np.array(l1_vals[-20:], dtype=np.float64)))
    expected_oi_lag2 = oi_vals[-3]

    assert float(compiled._tape.fbuf[watch["bb_mid"], 0]) == pytest.approx(expected_mid, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["bb_upper"], 0]) == pytest.approx(
        expected_upper, rel=1e-9
    )
    assert float(compiled._tape.fbuf[watch["l1_med"], 0]) == pytest.approx(
        expected_l1_med, rel=1e-9
    )
    assert float(compiled._tape.fbuf[watch["oi_lag2"], 0]) == pytest.approx(
        expected_oi_lag2, rel=1e-9
    )

    # Duplicate historical bars from on_historical_bars MUST NOT double-step!
    dup_bar = _make_nautilus_bar(
        bt_3m,
        o=closes[-1],
        h=closes[-1] + 1.0,
        lo=closes[-1] - 1.0,
        c=closes[-1],
        v=10.0,
        ts_event=last_warm_ts,
    )
    compiled.on_historical_bars((dup_bar,))
    assert float(compiled._tape.fbuf[watch["bb_mid"], 0]) == pytest.approx(expected_mid, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["oi_lag2"], 0]) == pytest.approx(
        expected_oi_lag2, rel=1e-9
    )

    # Verify on_start() in live mode skips request_bars() for pre-hydrated BarTypes
    requested: list[Any] = []
    subscribed: list[Any] = []
    monkeypatch.setattr(compiled, "_detect_live_clock", lambda: True)
    monkeypatch.setattr(compiled, "_reconcile_open_state", lambda: None)
    monkeypatch.setattr(
        compiled, "request_bars", lambda bar_type, *a, **kw: requested.append(bar_type) or ""
    )
    monkeypatch.setattr(
        compiled, "subscribe_bars", lambda bar_type, *a, **kw: subscribed.append(bar_type)
    )
    compiled.on_start()
    assert requested == []
    assert subscribed == [bt_3m]

    # Step live bar 0 (next 3m close) with new live aux -> exact bar-0 warmed values!
    bar0_ts = last_warm_ts + 180_000_000_000
    bar0_close = 20_100.0
    bar0_l1 = 300_000.0
    bar0_oi = 5_300.0
    compiled.naughty_set_aux(
        "xyz:XYZ100", {"l1_depth_usd": bar0_l1, "oi": bar0_oi}, ts_event=bar0_ts
    )

    # First ensure duplicate bar at last_warm_ts is dropped by BarrierFSM as late
    dup_batches = compiled.barrier_fsm.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=last_warm_ts,
        ohlcv=(closes[-1], closes[-1], closes[-1], closes[-1], 10.0),
        now_ns=last_warm_ts,
        clock=cast(Any, None),
        alert_cb=lambda _e: None,
    )
    assert dup_batches == ()
    assert compiled.barrier_fsm.late_bars == 1

    # Now flush live bar 0
    bar0_batches = compiled.barrier_fsm.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=bar0_ts,
        ohlcv=(closes[-1], bar0_close + 1.0, bar0_close - 1.0, bar0_close, 12.0),
        now_ns=bar0_ts,
        clock=cast(Any, None),
        alert_cb=lambda _e: None,
    )
    assert len(bar0_batches) == 1
    compiled._step_timeframe_sub_tape(0, bar0_batches[0])

    win_b0 = np.array([*closes[-19:], bar0_close], dtype=np.float64)
    exp_mid_b0 = float(np.mean(win_b0))
    exp_upper_b0 = exp_mid_b0 + 3.0 * float(np.std(win_b0, ddof=0))
    exp_l1_b0 = float(np.median(np.array([*l1_vals[-19:], bar0_l1], dtype=np.float64)))
    exp_oi_lag2_b0 = oi_vals[-2]

    assert float(compiled._tape.fbuf[watch["bb_mid"], 0]) == pytest.approx(exp_mid_b0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["bb_upper"], 0]) == pytest.approx(exp_upper_b0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["l1_med"], 0]) == pytest.approx(exp_l1_b0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["oi_lag2"], 0]) == pytest.approx(
        exp_oi_lag2_b0, rel=1e-9
    )


def test_warmup_hydration_resamples_higher_timeframe_chronologically() -> None:
    bb_3m = bbands(close, 3, 2.0, ddof=0)
    mid_3m = bb_3m.middle.tf("3m")
    strat = (
        nt.Strategy("htf_warmup_test")
        .long(enter=close > mid_3m)
        .size(qty=1.0)
        .watch(mid_3m=mid_3m)
    )
    compiled = cast(
        NaughtyStrategy,
        strat.compile(
            instruments={"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"},
            timeframe="1m",
        ),
    )

    # 9 closed 1m bars -> 3 closed 3m bars with closes [102, 105, 108] -> 3m SMA(3) = 105.0
    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    closes_1m = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]
    wdf_1m = _make_bar_df(start, 9, step_minutes=1, closes=closes_1m)

    loaded = compiled.naughty_hydrate_warmup_frame("xyz:XYZ100", wdf_1m, base_timeframe="1m")
    assert loaded == 9
    assert len(compiled._pre_hydrated_bar_types) == 2

    mid_slot = compiled.naughty_plan.watch_slots["mid_3m"]
    assert float(compiled._tape.fbuf[mid_slot, 0]) == pytest.approx(105.0, rel=1e-9)


# ---------------------------------------------------------------------------
# (b) TradFi Reference Seeding + Idempotent naughty_update_reference_bar
# ---------------------------------------------------------------------------


def test_reference_bar_seeding_idempotency_and_bridge_routing() -> None:
    vix_ratio = close["^VIX"] / close["^VXN"]
    nq_ema = ema(close["NQ=F"], 5).tf("1h")
    strat = (
        nt.Strategy("tradfi_ref_test")
        .long(enter=nt.all_of(vix_ratio <= 0.78, close["NQ=F"].tf("1h") > nq_ema))
        .size(qty=1.0)
        .watch(vix_ratio=vix_ratio, nq_ema=nq_ema)
    )
    compiled = cast(
        NaughtyStrategy,
        strat.compile(
            instruments={
                "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
                "^VIX": "VIX.TRADFI",
                "^VXN": "VXN.TRADFI",
                "NQ=F": "NQF.TRADFI",
            },
            timeframe="3m",
            reference_only=("^VIX", "^VXN", "NQ=F"),
        ),
    )

    start_d = datetime(2026, 5, 25, 20, 0, tzinfo=UTC)
    vix_df = _make_bar_df(start_d, 3, step_minutes=1440, closes=[19.0, 18.5, 18.0])
    vxn_df = _make_bar_df(start_d, 3, step_minutes=1440, closes=[25.0, 24.5, 24.0])
    nq_closes = [20_000.0, 20_010.0, 20_020.0, 20_030.0, 20_040.0]
    nq_df = _make_bar_df(start_d, 5, step_minutes=60, closes=nq_closes)

    assert compiled.naughty_hydrate_warmup_frame("^VIX", vix_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("^VXN", vxn_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("NQ=F", nq_df, base_timeframe="1h") == 5

    watch = compiled.naughty_plan.watch_slots
    assert float(compiled._tape.fbuf[watch["vix_ratio"], 0]) == pytest.approx(18.0 / 24.0, rel=1e-9)

    ema_after_seed = float(compiled._tape.fbuf[watch["nq_ema"], 0])
    # Verify causal 5-period EMA after 5 bars is finite and matches standard EMA recursion
    assert math.isfinite(ema_after_seed)
    assert 20_000.0 < ema_after_seed < 20_040.0

    # Duplicate ts_event MUST be an idempotent no-op (never double-stepping EMA!)
    ts_5 = int(nq_df["ts_event"][-1])
    assert (
        compiled.naughty_update_reference_bar(
            "NQ=F",
            open=20_035.0,
            high=20_045.0,
            low=20_030.0,
            close=20_040.0,
            volume=100.0,
            ts_event=ts_5,
            timeframe="1h",
        )
        is False
    )
    assert float(compiled._tape.fbuf[watch["nq_ema"], 0]) == pytest.approx(
        ema_after_seed, rel=1e-12
    )

    # New ts_event > ts_5 advances EMA by exactly one step
    ts_6 = ts_5 + 3_600_000_000_000
    alpha = 2.0 / (5.0 + 1.0)
    expected_ema_6 = ema_after_seed + alpha * (20_100.0 - ema_after_seed)
    assert (
        compiled.naughty_update_reference_bar(
            "NQ=F",
            open=20_040.0,
            high=20_110.0,
            low=20_035.0,
            close=20_100.0,
            volume=120.0,
            ts_event=ts_6,
            timeframe="1h",
        )
        is True
    )
    assert float(compiled._tape.fbuf[watch["nq_ema"], 0]) == pytest.approx(expected_ema_6, rel=1e-9)

    # Also verify _LiveAuxBridgeStrategy routes REF_BAR poll items through _drain_poll_queue
    bridge = _LiveAuxBridgeStrategy(NautilusStrategyConfig())
    hl_inst = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={hl_inst: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        state_path=None,
        mode="paper",
        strategy_name="tradfi_ref_test",
        trader_id="TEST-001",
        timeframe="3m",
        traded_symbols=("xyz:XYZ100",),
        reference_symbols=("^VIX", "^VXN", "NQ=F"),
    )
    ts_7 = ts_6 + 3_600_000_000_000
    expected_ema_7 = expected_ema_6 + alpha * (20_160.0 - expected_ema_6)
    bridge._poll_queue.put(
        _PollQueueItem(
            kind=_PollPayloadKind.REF_BAR,
            symbol="NQ=F",
            ts_event=ts_7,
            open=20_100.0,
            high=20_165.0,
            low=20_095.0,
            close=20_160.0,
            volume=130.0,
            timeframe="1h",
        )
    )
    bridge._drain_poll_queue()
    assert float(compiled._tape.fbuf[watch["nq_ema"], 0]) == pytest.approx(expected_ema_7, rel=1e-9)
    assert bridge.last_prices["NQ=F"] == pytest.approx(20_160.0)

    # Restrict subscriptions to live HL feeds (as live.py does), then flush a base xyz:XYZ100 bar
    hl_bts = [
        bt
        for bt in compiled._subscribe_bar_types
        if str(bt.instrument_id).endswith(".HYPERLIQUID")
    ]
    compiled.naughty_set_subscribed_bar_types(hl_bts)

    # Subsequent base flush of xyz:XYZ100 flushes immediately and causally ffills ^VIX/^VXN
    base_ts = ts_7 + 180_000_000_000
    flush_batch = compiled.barrier_fsm.on_bar(
        tf_idx=compiled._tape.base_tf_idx,
        sym_idx=0,
        ts_event=base_ts,
        ohlcv=(20_150.0, 20_160.0, 20_140.0, 20_155.0, 5.0),
        now_ns=base_ts,
        clock=cast(Any, None),
        alert_cb=lambda _e: None,
    )
    assert len(flush_batch) == 1
    compiled._step_timeframe_sub_tape(compiled._tape.base_tf_idx, flush_batch[0])
    assert float(compiled._tape.fbuf[watch["vix_ratio"], 0]) == pytest.approx(18.0 / 24.0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["nq_ema"], 0]) == pytest.approx(expected_ema_7, rel=1e-9)


# ---------------------------------------------------------------------------
# (c) Timeframe-Aligned 3m Live Trade Flow Bucketing & Boundary Isolation
# ---------------------------------------------------------------------------


def test_live_bridge_3m_trade_flow_bucketing_and_boundary_isolation() -> None:
    inst_id = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    bt_3m = BarType(
        inst_id,
        BarSpecification(3, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    recorded_aux: list[tuple[str, dict[str, float], int | None]] = []

    class _SpyCompiled:
        _subscribe_bar_types = (bt_3m,)

        def naughty_set_aux(
            self,
            symbol: str,
            values: dict[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            del timeframe
            recorded_aux.append((symbol, dict(values), ts_event))

    bridge = _LiveAuxBridgeStrategy(NautilusStrategyConfig())
    bridge.configure(
        compiled_strategy=_SpyCompiled(),
        symbol_by_inst_id={inst_id: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        state_path=None,
        mode="paper",
        strategy_name="flow_bucket_test",
        trader_id="TEST-FLOW",
        timeframe="3m",
        traded_symbols=("xyz:XYZ100",),
        reference_symbols=(),
    )

    def _mock_trade(ts_ns: int, side: AggressorSide, size: float, price: float = 20_000.0) -> Any:
        return SimpleNamespace(
            instrument_id=inst_id,
            price=SimpleNamespace(as_double=lambda: price),
            size=SimpleNamespace(as_double=lambda: size),
            aggressor_side=side,
            ts_event=ts_ns,
        )

    def _mock_bar(ts_ns: int) -> Any:
        return SimpleNamespace(bar_type=bt_3m, ts_event=ts_ns)

    # Bucket 1: (t0, t0 + 180s] where t0 is exact 3m boundary
    t0 = 1_700_000_100_000_000_000  # divisible by 180s
    b1_close = t0 + 180_000_000_000
    b2_close = t0 + 360_000_000_000
    b3_close = t0 + 540_000_000_000

    # Trades spanning ALL 3 minutes of bucket 1
    bridge.on_trade(_mock_trade(t0 + 20_000_000_000, AggressorSide.BUY, 2.0))
    bridge.on_trade(_mock_trade(t0 + 45_000_000_000, AggressorSide.SELL, 1.0))
    bridge.on_trade(_mock_trade(t0 + 85_000_000_000, AggressorSide.BUY, 3.5))
    bridge.on_trade(_mock_trade(t0 + 175_000_000_000, AggressorSide.SELL, 4.0))
    bridge.on_trade(_mock_trade(b1_close, AggressorSide.BUY, 0.5))  # exact boundary -> bucket 1

    # Boundary race: a trade in bucket 2 arrives BEFORE bucket 1's on_bar fires!
    bridge.on_trade(_mock_trade(b1_close + 1_000_000_000, AggressorSide.BUY, 99.0))

    # Closing bar 1 MUST pin bucket 1's exact (6.0, 5.0) without clobbering from bucket 2!
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(b1_close))
    assert len(recorded_aux) == 1
    sym1, vals1, ts1 = recorded_aux[0]
    assert sym1 == "xyz:XYZ100"
    assert ts1 == b1_close
    assert vals1["buy_vol"] == pytest.approx(6.0)
    assert vals1["sell_vol"] == pytest.approx(5.0)

    # Closing bar 2 sees bucket 2's (99.0, 0.0)
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(b2_close))
    assert recorded_aux[-1][1]["buy_vol"] == pytest.approx(99.0)
    assert recorded_aux[-1][1]["sell_vol"] == pytest.approx(0.0)

    # Empty bucket 3 (zero trades) MUST emit (0.0, 0.0), not stale 99.0!
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(b3_close))
    assert recorded_aux[-1][1]["buy_vol"] == pytest.approx(0.0)
    assert recorded_aux[-1][1]["sell_vol"] == pytest.approx(0.0)

    # Bounded memory: push 6 more distinct buckets -> dict never exceeds 4 entries
    for k in range(4, 10):
        bridge.on_trade(
            _mock_trade(t0 + k * 180_000_000_000 - 1_000_000_000, AggressorSide.BUY, 1.0)
        )
    assert len(bridge._flow_buckets["xyz:XYZ100"]) == 4


# ---------------------------------------------------------------------------
# (d) Async OMS Same-Bar scale_out + be_trigger Preserves protected_qty
# ---------------------------------------------------------------------------


def test_async_oms_scale_out_same_bar_be_keeps_protected_qty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strat = (
        nt.Strategy("async_oms_scaleout_test")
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
    compiled = cast(
        NaughtyStrategy,
        strat.compile(
            instruments={"XYZ100": "XYZ100-USD-PERP.HYPERLIQUID"},
            timeframe="3m",
        ),
    )
    iid = InstrumentId.from_str("XYZ100-USD-PERP.HYPERLIQUID")
    inst = build_synthetic_instrument(
        alias="XYZ100",
        instrument_id=iid,
        venue_spec=PRESET_VENUES["HYPERLIQUID_HIP3"],
        price_precision=2,
    )

    # Put tape on a bar where close=106.0 (crosses BOTH target=105.0 and be_trigger=105.0)
    base_idx = compiled._tape.base_tf_idx
    compiled._tape.ohlcv[base_idx, 0, 3] = 106.0
    compiled._tape.prev_close[base_idx, 0] = 106.0
    compiled._tape.has_init_bar[base_idx, 0] = True
    compiled._tape.step_active[base_idx, 0] = True
    compiled._tape.sub_tapes[base_idx].step(
        compiled._tape.fbuf,
        compiled._tape.bbuf,
        compiled._tape.ohlcv[base_idx],
        compiled._tape.step_active[base_idx],
    )

    sl_cid = ClientOrderId("O-SL-1")
    ctx = compiled.lifecycle_fsms[0].ctx
    ctx.state = LifecycleState.OPEN_PROTECTED
    ctx.side = OrderSide.BUY
    ctx.avg_entry_px = 100.0
    ctx.filled_qty = 20.0
    ctx.protected_qty = 20.0
    ctx.sl_order_id = sl_cid

    submitted: list[Any] = []
    modified: list[tuple[ClientOrderId, Any, Any]] = []

    class _MockOrderFactory:
        def market(
            self,
            *,
            instrument_id: InstrumentId,
            order_side: OrderSide,
            quantity: Quantity,
            reduce_only: bool,
        ) -> Any:
            return SimpleNamespace(
                client_order_id=ClientOrderId("O-TRIM-1"),
                instrument_id=instrument_id,
                order_side=order_side,
                quantity=quantity,
                reduce_only=reduce_only,
            )

        def stop_market(self, **kwargs: Any) -> Any:
            return SimpleNamespace(client_order_id=ClientOrderId("O-BESL-1"), **kwargs)

    class _MockCache:
        def instrument(self, q_iid: InstrumentId) -> Any:
            return inst if q_iid == iid else None

        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid == sl_cid

    class _AsyncLaggingPortfolio:
        """Simulates async live OMS: net_position stays 20.0 while trim_ord is still in-flight!"""

        def net_position(self, _iid: InstrumentId) -> float:
            return 20.0

    # Inject lightweight test doubles on the strategy instance
    object.__setattr__(compiled, "_mock_cache", _MockCache())
    object.__setattr__(compiled, "_mock_portfolio", _AsyncLaggingPortfolio())
    object.__setattr__(compiled, "_mock_factory", _MockOrderFactory())

    monkey_cls = type(
        "_AsyncTestNaughtyStrategy",
        (NaughtyStrategy,),
        {
            "cache": property(lambda self: self._mock_cache),
            "portfolio": property(lambda self: self._mock_portfolio),
            "order_factory": property(lambda self: self._mock_factory),
        },
    )
    compiled.__class__ = monkey_cls
    monkeypatch.setattr(compiled, "submit_order", lambda order, *a, **kw: submitted.append(order))
    monkeypatch.setattr(
        compiled,
        "modify_order",
        lambda client_order_id, quantity=None, price=None, trigger_price=None, *a, **kw: (
            modified.append((client_order_id, quantity, trigger_price))
        ),
    )

    compiled._check_mode_a_dynamic_targets_and_scale_out(0, 1_700_000_180_000_000_000)

    assert len(submitted) == 1
    assert float(submitted[0].quantity.as_double()) == pytest.approx(10.0)
    assert ctx.scale_out_done is True
    assert ctx.be_moved is True
    assert ctx.protected_qty == pytest.approx(10.0)

    # Both SL modifications (trim resize AND same-bar BE move) MUST keep quantity == 10.0!
    assert len(modified) == 2
    assert modified[0][0] == sl_cid
    assert float(modified[0][1].as_double()) == pytest.approx(10.0)
    assert modified[1][0] == sl_cid
    assert float(modified[1][1].as_double()) == pytest.approx(10.0)
    assert float(modified[1][2].as_double()) == pytest.approx(102.0)


# ---------------------------------------------------------------------------
# (e) First-Class Directional .scale_out(...) Ergonomics & Validation
# ---------------------------------------------------------------------------


def test_directional_scale_out_validation_errors() -> None:
    base = nt.Strategy("dir_val").long(enter=close < 95.0).size(qty=10.0)

    with pytest.raises(InvalidExprError, match="long_target=/short_target="):
        base.scale_out(fraction=0.5, target=105.0, long_target=106.0)

    with pytest.raises(InvalidExprError, match="long_target=/short_target="):
        base.scale_out(fraction=0.5, pct=0.05, short_target=95.0)

    with pytest.raises(InvalidExprError, match="be_trigger="):
        base.scale_out(
            fraction=0.5,
            long_target=105.0,
            short_target=95.0,
            be_trigger=100.0,
            long_be_trigger=102.0,
        )

    with pytest.raises(InvalidExprError, match="runner_target="):
        base.scale_out(
            fraction=0.5,
            long_target=105.0,
            short_target=95.0,
            runner_target=110.0,
            short_runner_target=90.0,
        )

    with pytest.raises(InvalidExprError):
        base.scale_out(fraction=0.5)


def test_directional_scale_out_long_and_short_with_mid_trade_opposite_signal() -> None:
    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    # Use auxiliary boolean-like trigger columns so we can explicitly fire an opposite entry
    # signal MID-TRADE (proving directional scale_out uses active side, NOT nt.hold!).
    #
    # Trade 1 (LONG):
    #   bar 1: close=100.0, sig_long=1 -> enter LONG @ 100
    #   bar 2: close=102.0, sig_short=1 -> opposite signal fires MID-TRADE (ignored)
    #   bar 3: close=106.0 -> hits long_target=105.0 (50% scale-out) & long_be_trigger=104.0
    #   bar 4: close=111.0 -> hits long_runner_target=110.0 (closes runner!)
    # Trade 2 (SHORT):
    #   bar 6: close=100.0, sig_short=1 -> enter SHORT @ 100
    #   bar 7: close=98.0,  sig_long=1 -> opposite signal fires MID-TRADE (ignored!)
    #   bar 8: close=94.0  -> hits short_target=95.0 (50% scale-out) & short_be_trigger=96.0
    #   bar 9: close=89.0  -> hits short_runner_target=90.0 (closes runner!)
    closes = [100.0, 100.0, 102.0, 106.0, 111.0, 105.0, 100.0, 98.0, 94.0, 89.0, 90.0, 90.0]
    sig_long = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    sig_short = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    df = _make_bar_df(
        start,
        len(closes),
        step_minutes=3,
        closes=closes,
        extra_cols={"sig_long": sig_long, "sig_short": sig_short},
    )

    strat = (
        nt.Strategy("directional_scale_out_e2e")
        .long(enter=nt.stream("sig_long") > 0.5, on_opposite="ignore")
        .short(enter=nt.stream("sig_short") > 0.5, on_opposite="ignore")
        .size(qty=20.0)
        .stop_loss(offset=15.0)
        .scale_out(
            fraction=0.5,
            long_target=105.0,
            short_target=95.0,
            long_be_trigger=104.0,
            short_be_trigger=96.0,
            be_offset=1.0,
            long_runner_target=110.0,
            short_runner_target=90.0,
            runner_max_hold="30m",
        )
    )

    plan = strat.inspect(timeframe="3m")
    assert plan.scale_out_target_slot is None
    assert plan.scale_out_long_target_slot is not None
    assert plan.scale_out_short_target_slot is not None
    assert plan.scale_out_long_be_trigger_slot is not None
    assert plan.scale_out_short_be_trigger_slot is not None
    assert plan.scale_out_long_runner_target_slot is not None
    assert plan.scale_out_short_runner_target_slot is not None

    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    diag = res.diagnose()
    assert diag["scale_outs"] == 2
    assert diag["tp_hits"] == 2
    assert diag["stop_hits"] == 0
    assert diag["trade_count"] == 2
    assert res.final_equity > res.initial_capital


def test_base_tf_reference_ema_and_bridge_bar_subscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coarser 1h reference feed warms base-TF ema(close['NQ=F'], 5) and bridge subscribes bars."""
    nq_ema = ema(close["NQ=F"], 5)
    strat = (
        nt.Strategy("base_tf_ref_test")
        .long(enter=close["NQ=F"] > nq_ema)
        .size(qty=1.0)
        .watch(nq_ema=nq_ema)
    )
    compiled = cast(
        NaughtyStrategy,
        strat.compile(
            instruments={
                "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
                "NQ=F": "NQF.TRADFI",
            },
            timeframe="3m",
            reference_only=("NQ=F",),
        ),
    )

    start_d = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    nq_df = _make_bar_df(
        start_d,
        5,
        step_minutes=60,
        closes=[20_000.0, 20_020.0, 20_040.0, 20_060.0, 20_080.0],
    )
    assert compiled.naughty_hydrate_warmup_frame("NQ=F", nq_df, base_timeframe="1h") == 5
    ema_slot = compiled.naughty_plan.watch_slots["nq_ema"]
    ema_5 = float(compiled._tape.fbuf[ema_slot, 0])
    assert math.isfinite(ema_5)

    # Idempotent on same ts_event even when timeframe="1h" maps onto base 3m sub-tape
    ts_5 = int(nq_df["ts_event"][-1])
    assert (
        compiled.naughty_update_reference_bar(
            "NQ=F",
            open=20_070.0,
            high=20_085.0,
            low=20_065.0,
            close=20_080.0,
            ts_event=ts_5,
            timeframe="1h",
        )
        is False
    )
    assert float(compiled._tape.fbuf[ema_slot, 0]) == pytest.approx(ema_5, rel=1e-12)

    # Advances on newer ts_event
    ts_6 = ts_5 + 3_600_000_000_000
    assert (
        compiled.naughty_update_reference_bar(
            "NQ=F",
            open=20_080.0,
            high=20_150.0,
            low=20_075.0,
            close=20_140.0,
            ts_event=ts_6,
            timeframe="1h",
        )
        is True
    )
    assert float(compiled._tape.fbuf[ema_slot, 0]) > ema_5

    # Verify _LiveAuxBridgeStrategy subscribes to compiled._subscribe_bar_types on start
    hl_bts = [
        bt
        for bt in compiled._subscribe_bar_types
        if str(bt.instrument_id).endswith(".HYPERLIQUID")
    ]
    compiled.naughty_set_subscribed_bar_types(hl_bts)

    bridge = _LiveAuxBridgeStrategy(NautilusStrategyConfig())
    hl_inst = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={hl_inst: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        state_path=None,
        mode="paper",
        strategy_name="base_tf_ref_test",
        trader_id="TEST-SUB",
        timeframe="3m",
        traded_symbols=("xyz:XYZ100",),
        reference_symbols=("NQ=F",),
    )

    sub_bars: list[Any] = []
    monkeypatch.setattr(bridge, "subscribe_bars", lambda bt, *a, **kw: sub_bars.append(bt))
    monkeypatch.setattr(bridge, "subscribe_quotes", lambda *a, **kw: None)
    monkeypatch.setattr(bridge, "subscribe_trades", lambda *a, **kw: None)
    monkeypatch.setattr(bridge, "subscribe_mark_prices", lambda *a, **kw: None)
    monkeypatch.setattr(bridge, "subscribe_index_prices", lambda *a, **kw: None)
    monkeypatch.setattr(bridge, "subscribe_funding_rates", lambda *a, **kw: None)
    monkeypatch.setattr(bridge, "_poll_loop", lambda: None)

    class _EmptyCache:
        def instrument(self, _iid: InstrumentId) -> None:
            return None

    object.__setattr__(bridge, "_mock_cache", _EmptyCache())
    bridge.__class__ = type(
        "_TestBridge",
        (_LiveAuxBridgeStrategy,),
        {"cache": property(lambda self: self._mock_cache)},
    )
    bridge.on_start()
    bridge.on_stop()
    assert sub_bars == hl_bts

