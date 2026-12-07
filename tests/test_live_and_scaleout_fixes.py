"""Tests for live runner safety/bridge/warmup, TradFi seeding, and scale-out OMS edge cases."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl
from nautilus_trader.model import (
    AggregationSource,
    AggressorSide,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    CustomData,
    DataType,
    InstrumentId,
    OrderSide,
    Price,
    PriceType,
    Quantity,
)
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

import naughty as nt
from conftest import make_bar_df
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.compiler import LifecycleState, NaughtyStrategy, compile_strategy
from naughty.expr import CompilationError
from naughty.live import (
    _atomic_write_json,
    _build_live_instrument_map,
    _JsonlEventLogger,
    _LiveAuxBridgeStrategy,
    _PollPayloadKind,
    _PollQueueItem,
    load_live_state,
)
from naughty.runner import PRESET_VENUES, build_synthetic_instrument
from naughty.streams import AuxStreamUpdate, l1_depth_usd, oi
from naughty.ta import bbands, close, ema, sma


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
    return make_bar_df(
        start,
        n_bars,
        step_minutes=step_minutes,
        prices=closes if closes is not None else [100.0 + float(i) for i in range(n_bars)],
        highs=highs,
        lows=lows,
        aux_cols=extra_cols,
        flat_volume=10.0,
    )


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


def _make_bridge(
    compiled_strategy: Any,
    *,
    timeframe: str = "3m",
    inst_str: str = "xyz:XYZ100-USD-PERP.HYPERLIQUID",
    symbol: str = "xyz:XYZ100",
    ref_symbols: tuple[str, ...] = (),
    events_path: Path | None = None,
) -> tuple[_LiveAuxBridgeStrategy, InstrumentId]:
    inst_id = InstrumentId.from_str(inst_str)
    bridge = _LiveAuxBridgeStrategy(NautilusStrategyConfig())
    bridge.configure(
        compiled_strategy=compiled_strategy,
        symbol_by_inst_id={inst_id: symbol},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(events_path),
        state_path=None,
        mode="paper",
        strategy_name="bridge_test",
        trader_id="TEST-BRIDGE",
        timeframe=timeframe,
        traded_symbols=(symbol,),
        reference_symbols=ref_symbols,
    )
    return bridge, inst_id


# ---------------------------------------------------------------------------
# 1. Live Safety Guards, Instrument Resolution, Atomic State & JSONL Logging
# ---------------------------------------------------------------------------


def test_live_safety_guards_and_instrument_map_resolution() -> None:
    strat = (
        nt.Strategy("safety_check").long(enter=close > sma(5), exit=close < sma(5)).size(qty=1.0)
    )

    # nt.live() refuses to route real orders without explicit confirm_live=True
    with pytest.raises(RuntimeError, match="confirm_live=True"):
        nt.live(strat, timeframe="1m", symbol="xyz:XYZ100")

    # Non-positive max_seconds rejected before connecting
    for bad_secs in (0.0, -5.0):
        with pytest.raises(ValueError, match="max_seconds"):
            nt.paper(strat, timeframe="1m", symbol="xyz:XYZ100", max_seconds=bad_secs)

    # Only non-Hyperliquid instruments -> CompilationError before LiveNode startup
    with pytest.raises(CompilationError, match="No Hyperliquid traded instruments"):
        nt.paper(strat, timeframe="1m", instruments={"^VIX": "VIX.TRADFI"})

    # Instrument map resolution: HIP-3 vs standard perp symbol shortcuts and explicit ref separation
    hl_hip3 = Hyperliquid(hip3=True)
    hl_perp = Hyperliquid(hip3=False)

    res_hip3, traded_hip3, refs_hip3 = _build_live_instrument_map(strat, hl_hip3, None, "XYZ100")
    assert traded_hip3 == ("XYZ100",)
    assert refs_hip3 == ()
    assert res_hip3["XYZ100"] == "xyz:XYZ100-USD-PERP.HYPERLIQUID"

    res_perp, traded_perp, _ = _build_live_instrument_map(strat, hl_perp, None, "BTC")
    assert traded_perp == ("BTC",)
    assert res_perp["BTC"] == "BTC-USD-PERP.HYPERLIQUID"

    ref_strat = (
        nt.Strategy("ref_map")
        .use(Hyperliquid(hip3=True, symbols=["xyz:XYZ100"]))
        .long(enter=close["^VIX"] < 20.0, exit=close["^VIX"] > 25.0)
        .size(qty=1.0)
    )
    res_inferred, traded_inf, refs_inf = _build_live_instrument_map(ref_strat, hl_hip3, None, None)
    assert traded_inf == ("xyz:XYZ100",)
    assert refs_inf == ("^VIX",)
    assert res_inferred["^VIX"] == "VIX.TRADFI"

    res_explicit, traded_exp, refs_exp = _build_live_instrument_map(
        ref_strat,
        hl_hip3,
        {"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID", "^VIX": "VIX.TRADFI"},
        None,
    )
    assert traded_exp == ("xyz:XYZ100",)
    assert refs_exp == ("^VIX",)
    assert res_explicit["^VIX"] == "VIX.TRADFI"


def test_build_live_instrument_map_handles_empty_traded_and_none_tradable_symbols() -> None:
    """Regression: traded_symbols=() + tradable_symbols=None must hit fallback, not TypeError."""
    # 1. Real single-asset strategy with no explicit symbol or instruments
    plain_strat = (
        nt.Strategy("plain_fallback").long(enter=close > sma(5), exit=close < sma(5)).size(qty=1.0)
    )
    plain_plan = plain_strat.inspect(timeframe="1m")
    assert plain_plan.traded_symbols == ()

    res_hip3, traded_hip3, refs_hip3 = _build_live_instrument_map(
        plain_strat, Hyperliquid(hip3=True), None, None
    )
    assert traded_hip3 == ("xyz:XYZ100",)
    assert refs_hip3 == ()
    assert res_hip3 == {"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"}

    res_perp, traded_perp, refs_perp = _build_live_instrument_map(
        plain_strat, Hyperliquid(hip3=False), None, None
    )
    assert traded_perp == ("BTC",)
    assert refs_perp == ()
    assert res_perp == {"BTC": "BTC-USD-PERP.HYPERLIQUID"}

    # 2. Explicit stub plan with traded_symbols=() and tradable_symbols=None
    class _StubStrategy:
        def inspect(self, *, timeframe: str = "1m") -> Any:
            del timeframe
            return SimpleNamespace(
                traded_symbols=(),
                tradable_symbols=None,
                reference_symbols=(),
            )

    res_stub, traded_stub, refs_stub = _build_live_instrument_map(
        cast("Any", _StubStrategy()), Hyperliquid(hip3=True), None, None
    )
    assert traded_stub == ("xyz:XYZ100",)
    assert refs_stub == ()
    assert res_stub == {"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"}


def test_atomic_live_state_and_jsonl_event_logger(tmp_path: Path) -> None:
    assert load_live_state(tmp_path / "missing_dir") is None

    state_dir = tmp_path / "run_state"
    state_path = state_dir / "state.json"
    _atomic_write_json(state_path, {"strategy_name": "alpha", "bars": 42, "nested": {"ok": True}})
    loaded = load_live_state(state_dir)
    assert loaded == {"strategy_name": "alpha", "bars": 42, "nested": {"ok": True}}
    # Atomic os.replace must leave no lingering .tmp.* files
    assert list(state_dir.glob("*.tmp.*")) == []

    # JSONL logger writes structured records; path=None is a safe no-op
    _JsonlEventLogger(None).log("ignored", value=1)
    events_path = state_dir / "events.jsonl"
    logger = _JsonlEventLogger(events_path)
    logger.log("session_start", mode="paper", symbols=["xyz:XYZ100"])
    logger.log("session_stop", bars=42)
    rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["event"] == "session_start" and "ts_utc" in rows[0]
    assert rows[1]["event"] == "session_stop" and rows[1]["bars"] == 42


# ---------------------------------------------------------------------------
# 2. Warmup Hydration & HTF Resampling without Double-Stepping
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
        .watch(bb_mid=bb.middle, bb_upper=bb.upper, l1_med=l1_med, oi_lag2=oi_lag2)
    )
    compiled = strat.compile(
        instruments={"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"},
        timeframe="3m",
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

    assert compiled.naughty_hydrate_warmup_frame("xyz:XYZ100", wdf, base_timeframe="3m") == n_warm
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

    # Duplicate historical bars from on_historical_bars MUST NOT double-step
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

    # Live on_start skips request_bars for pre-hydrated BarTypes while subscribing to live bars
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

    # Duplicate bar at last_warm_ts is dropped by BarrierFSM as late
    dup_batches = compiled.barrier_fsm.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=last_warm_ts,
        ohlcv=(closes[-1], closes[-1], closes[-1], closes[-1], 10.0),
        now_ns=last_warm_ts,
        clock=cast("Any", None),
        alert_cb=lambda _e: None,
    )
    assert dup_batches == ()
    assert compiled.barrier_fsm.late_bars == 1

    # Step live bar 0 with new aux -> exact warmed rolling values
    bar0_ts = last_warm_ts + 180_000_000_000
    bar0_close, bar0_l1, bar0_oi = 20_100.0, 300_000.0, 5_300.0
    compiled.naughty_set_aux(
        "xyz:XYZ100", {"l1_depth_usd": bar0_l1, "oi": bar0_oi}, ts_event=bar0_ts
    )
    bar0_batches = compiled.barrier_fsm.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=bar0_ts,
        ohlcv=(closes[-1], bar0_close + 1.0, bar0_close - 1.0, bar0_close, 12.0),
        now_ns=bar0_ts,
        clock=cast("Any", None),
        alert_cb=lambda _e: None,
    )
    assert len(bar0_batches) == 1
    compiled._step_timeframe_sub_tape(0, bar0_batches[0])

    win_b0 = np.array([*closes[-19:], bar0_close], dtype=np.float64)
    exp_mid_b0 = float(np.mean(win_b0))
    assert float(compiled._tape.fbuf[watch["bb_mid"], 0]) == pytest.approx(exp_mid_b0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["bb_upper"], 0]) == pytest.approx(
        exp_mid_b0 + 3.0 * float(np.std(win_b0, ddof=0)), rel=1e-9
    )
    assert float(compiled._tape.fbuf[watch["l1_med"], 0]) == pytest.approx(
        float(np.median(np.array([*l1_vals[-19:], bar0_l1], dtype=np.float64))), rel=1e-9
    )
    assert float(compiled._tape.fbuf[watch["oi_lag2"], 0]) == pytest.approx(oi_vals[-2], rel=1e-9)


def test_warmup_hydration_resamples_higher_timeframe_chronologically() -> None:
    mid_3m = bbands(close, 3, 2.0, ddof=0).middle.tf("3m")
    strat = (
        nt.Strategy("htf_warmup_test").long(enter=close > mid_3m).size(qty=1.0).watch(mid_3m=mid_3m)
    )
    compiled = strat.compile(
        instruments={"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"},
        timeframe="1m",
    )

    # 9 closed 1m bars -> 3 closed 3m bars with closes [102, 105, 108] -> 3m SMA(3) = 105.0
    wdf_1m = _make_bar_df(
        datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        9,
        step_minutes=1,
        closes=[100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
    )
    assert compiled.naughty_hydrate_warmup_frame("xyz:XYZ100", wdf_1m, base_timeframe="1m") == 9
    assert len(compiled._pre_hydrated_bar_types) == 2
    mid_slot = compiled.naughty_plan.watch_slots["mid_3m"]
    assert float(compiled._tape.fbuf[mid_slot, 0]) == pytest.approx(105.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. TradFi Reference Seeding, Idempotency & Live Bridge Event Routing
# ---------------------------------------------------------------------------


def test_reference_bar_seeding_idempotency_and_bridge_routing() -> None:
    vix_ratio = close["^VIX"] / close["^VXN"]
    nq_ema_1h = ema(close["NQ=F"], 5).tf("1h")
    nq_ema_base = ema(close["NQ=F"], 5)
    strat = (
        nt.Strategy("tradfi_ref_test")
        .long(enter=nt.all_of(vix_ratio <= 0.78, close["NQ=F"].tf("1h") > nq_ema_1h))
        .size(qty=1.0)
        .watch(vix_ratio=vix_ratio, nq_ema_1h=nq_ema_1h, nq_ema_base=nq_ema_base)
    )
    compiled = strat.compile(
        instruments={
            "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
            "^VIX": "VIX.TRADFI",
            "^VXN": "VXN.TRADFI",
            "NQ=F": "NQF.TRADFI",
        },
        timeframe="3m",
        reference_only=("^VIX", "^VXN", "NQ=F"),
    )

    start_d = datetime(2026, 5, 25, 20, 0, tzinfo=UTC)
    vix_df = _make_bar_df(start_d, 3, step_minutes=1440, closes=[19.0, 18.5, 18.0])
    vxn_df = _make_bar_df(start_d, 3, step_minutes=1440, closes=[25.0, 24.5, 24.0])
    nq_df = _make_bar_df(
        start_d, 5, step_minutes=60, closes=[20_000.0, 20_010.0, 20_020.0, 20_030.0, 20_040.0]
    )

    assert compiled.naughty_hydrate_warmup_frame("^VIX", vix_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("^VXN", vxn_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("NQ=F", nq_df, base_timeframe="1h") == 5

    watch = compiled.naughty_plan.watch_slots
    assert float(compiled._tape.fbuf[watch["vix_ratio"], 0]) == pytest.approx(18.0 / 24.0, rel=1e-9)

    ema_after_seed = float(compiled._tape.fbuf[watch["nq_ema_1h"], 0])
    assert math.isfinite(ema_after_seed) and 20_000.0 < ema_after_seed < 20_040.0
    assert math.isfinite(float(compiled._tape.fbuf[watch["nq_ema_base"], 0]))

    # Duplicate ts_event MUST be an idempotent no-op (never double-stepping EMA)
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
    assert float(compiled._tape.fbuf[watch["nq_ema_1h"], 0]) == pytest.approx(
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
    assert float(compiled._tape.fbuf[watch["nq_ema_1h"], 0]) == pytest.approx(
        expected_ema_6, rel=1e-9
    )

    # _LiveAuxBridgeStrategy routes REF_BAR poll items through _drain_poll_queue
    bridge, _ = _make_bridge(compiled, timeframe="3m", ref_symbols=("^VIX", "^VXN", "NQ=F"))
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
    assert float(compiled._tape.fbuf[watch["nq_ema_1h"], 0]) == pytest.approx(
        expected_ema_7, rel=1e-9
    )
    assert bridge.last_prices["NQ=F"] == pytest.approx(20_160.0)

    # Restrict subscriptions to HL feeds (as live.py does) -> base bar flushes and ffills refs
    hl_bts = [
        bt for bt in compiled._subscribe_bar_types if str(bt.instrument_id).endswith(".HYPERLIQUID")
    ]
    compiled.naughty_set_subscribed_bar_types(hl_bts)

    base_ts = ts_7 + 180_000_000_000
    flush_batch = compiled.barrier_fsm.on_bar(
        tf_idx=compiled._tape.base_tf_idx,
        sym_idx=0,
        ts_event=base_ts,
        ohlcv=(20_150.0, 20_160.0, 20_140.0, 20_155.0, 5.0),
        now_ns=base_ts,
        clock=cast("Any", None),
        alert_cb=lambda _e: None,
    )
    assert len(flush_batch) == 1
    compiled._step_timeframe_sub_tape(compiled._tape.base_tf_idx, flush_batch[0])
    assert float(compiled._tape.fbuf[watch["vix_ratio"], 0]) == pytest.approx(18.0 / 24.0, rel=1e-9)
    assert float(compiled._tape.fbuf[watch["nq_ema_1h"], 0]) == pytest.approx(
        expected_ema_7, rel=1e-9
    )


def test_live_bridge_quote_mark_index_funding_and_non_finite_filtering(tmp_path: Path) -> None:
    emitted: list[tuple[str, dict[str, float], int | None]] = []

    class _SpyCompiled:
        _subscribe_bar_types = ()

        def naughty_set_aux(
            self,
            symbol: str,
            values: dict[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            del timeframe
            emitted.append((symbol, dict(values), ts_event))

    events_path = tmp_path / "events.jsonl"
    bridge, inst_id = _make_bridge(_SpyCompiled(), timeframe="1m", events_path=events_path)
    unknown_id = InstrumentId.from_str("OTHER-USD-PERP.HYPERLIQUID")

    # Unknown instrument events are silently ignored
    bridge.on_quote(
        SimpleNamespace(
            instrument_id=unknown_id,
            bid_price=SimpleNamespace(as_double=lambda: 100.0),
            ask_price=SimpleNamespace(as_double=lambda: 101.0),
            bid_size=SimpleNamespace(as_double=lambda: 1.0),
            ask_size=SimpleNamespace(as_double=lambda: 1.0),
            ts_event=100,
        )
    )
    assert bridge.quotes_received == 0 and emitted == []

    # Crossed quote clamps spread to 0.0 and computes l1_depth_usd
    bridge.on_quote(
        SimpleNamespace(
            instrument_id=inst_id,
            bid_price=SimpleNamespace(as_double=lambda: 101.0),
            ask_price=SimpleNamespace(as_double=lambda: 100.0),
            bid_size=SimpleNamespace(as_double=lambda: 2.0),
            ask_size=SimpleNamespace(as_double=lambda: 3.0),
            ts_event=200,
        )
    )
    assert bridge.quotes_received == 1
    assert emitted[-1][1]["spread"] == pytest.approx(0.0)
    assert emitted[-1][1]["l1_depth_usd"] == pytest.approx(5.0 * 100.5)

    # Mark + Index prices auto-derive premium = (mark - oracle) / oracle; oracle<=0 guarded
    bridge.on_mark_price(
        SimpleNamespace(
            instrument_id=inst_id,
            value=SimpleNamespace(as_double=lambda: 20_020.0),
            ts_event=300,
        )
    )
    bridge.on_index_price(
        SimpleNamespace(
            instrument_id=inst_id,
            value=SimpleNamespace(as_double=lambda: 20_000.0),
            ts_event=301,
        )
    )
    assert bridge.last_aux["xyz:XYZ100"]["premium"] == pytest.approx(20.0 / 20_000.0)

    # Zero oracle_px does not crash with ZeroDivisionError
    bridge._emit_aux("xyz:XYZ100", {"oracle_px": 0.0, "mark_px": 20_000.0}, ts_event=302)

    # Funding rate updates funding stream
    bridge.on_funding_rate(SimpleNamespace(instrument_id=inst_id, rate=0.00015, ts_event=303))
    assert bridge.funding_updates == 1
    assert bridge.last_aux["xyz:XYZ100"]["funding"] == pytest.approx(0.00015)

    # Non-finite values are filtered out without incrementing aux_updates
    prev_updates = bridge.aux_updates
    bridge._emit_aux("xyz:XYZ100", {"oi": float("nan"), "premium": float("inf")}, ts_event=304)
    assert bridge.aux_updates == prev_updates

    # Queued AUX poll drains on next event and logs aux_poll
    bridge._poll_queue.put(
        _PollQueueItem(
            kind=_PollPayloadKind.AUX,
            symbol="xyz:XYZ100",
            ts_event=305,
            aux_values={"oi": 777.0},
        )
    )
    bridge._drain_poll_queue()
    assert bridge.last_aux["xyz:XYZ100"]["oi"] == pytest.approx(777.0)
    log_events = [
        json.loads(line)["event"] for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "aux_poll" in log_events


def test_live_bridge_3m_and_htf_trade_flow_bucketing_boundary_isolation() -> None:
    inst_id = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    bt_1m = BarType(
        inst_id,
        BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    bt_3m = BarType(
        inst_id,
        BarSpecification(3, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    recorded_aux: list[tuple[str, dict[str, float], str | None, int | None]] = []

    class _SpyCompiled:
        def __init__(self) -> None:
            self._subscribe_bar_types = (bt_1m, bt_3m)
            self._tape = SimpleNamespace(
                sub_tapes=(
                    SimpleNamespace(timeframe="1m", tf_ns=60_000_000_000),
                    SimpleNamespace(timeframe="3m", tf_ns=180_000_000_000),
                )
            )
            self._bar_type_to_feed = {bt_1m: (0, 0), bt_3m: (1, 0)}

        def naughty_set_aux(
            self,
            symbol: str,
            values: dict[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            recorded_aux.append((symbol, dict(values), timeframe, ts_event))

    bridge, _ = _make_bridge(_SpyCompiled(), timeframe="1m")

    def _mock_trade(ts_ns: int, side: AggressorSide, size: float, price: float = 20_000.0) -> Any:
        return SimpleNamespace(
            instrument_id=inst_id,
            price=SimpleNamespace(as_double=lambda: price),
            size=SimpleNamespace(as_double=lambda: size),
            aggressor_side=side,
            ts_event=ts_ns,
        )

    def _mock_bar(bt: BarType, ts_ns: int) -> Any:
        return SimpleNamespace(bar_type=bt, ts_event=ts_ns)

    t0 = 1_700_000_100_000_000_000  # divisible by 180s
    m1_close = t0 + 60_000_000_000
    m2_close = t0 + 120_000_000_000
    m3_close = t0 + 180_000_000_000
    m4_close = t0 + 240_000_000_000

    # Trades spanning all 3 minutes of the first 3m bucket
    bridge.on_trade(_mock_trade(t0 + 20_000_000_000, AggressorSide.BUY, 2.0))
    bridge.on_trade(_mock_trade(t0 + 45_000_000_000, AggressorSide.SELL, 1.0))
    bridge.on_trade(_mock_trade(t0 + 85_000_000_000, AggressorSide.BUY, 3.5))
    bridge.on_trade(_mock_trade(t0 + 175_000_000_000, AggressorSide.SELL, 4.0))
    bridge.on_trade(_mock_trade(m3_close, AggressorSide.BUY, 0.5))  # exact boundary -> bucket 1

    # Boundary race: next-bucket trade arrives BEFORE m3_close bar fires
    bridge.on_trade(_mock_trade(m3_close + 1_000_000_000, AggressorSide.BUY, 99.0))

    # Closing 1m bar at m1_close sees minute-1 totals (2.0, 1.0)
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(bt_1m, m1_close))
    assert recorded_aux[-1][1] == {"buy_vol": pytest.approx(2.0), "sell_vol": pytest.approx(1.0)}
    assert recorded_aux[-1][2] is None

    # Closing 3m HTF bar at m3_close pins exact 3m bucket (6.0, 5.0) without next-bucket bleed!
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(bt_3m, m3_close))
    sym_htf, vals_htf, tf_htf, ts_htf = recorded_aux[-1]
    assert sym_htf == "xyz:XYZ100"
    assert tf_htf == "3m"
    assert ts_htf == m3_close
    assert vals_htf["buy_vol"] == pytest.approx(6.0)
    assert vals_htf["sell_vol"] == pytest.approx(5.0)

    # Next 1m bar at m4_close sees the 99.0 buy trade; empty bucket after emits (0.0, 0.0)
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(bt_1m, m4_close))
    assert recorded_aux[-1][1]["buy_vol"] == pytest.approx(99.0)
    recorded_aux.clear()
    bridge.on_bar(_mock_bar(bt_1m, m4_close + 60_000_000_000))
    assert recorded_aux[-1][1] == {"buy_vol": pytest.approx(0.0), "sell_vol": pytest.approx(0.0)}

    # Bounded memory: pushing 6 more buckets keeps at most 4 entries in both base & HTF dicts
    for k in range(5, 11):
        bridge.on_trade(
            _mock_trade(t0 + k * 180_000_000_000 - 1_000_000_000, AggressorSide.BUY, 1.0)
        )
    assert len(bridge._flow_buckets["xyz:XYZ100"]) == 4
    assert len(bridge._htf_flow_buckets[("xyz:XYZ100", "3m")]) == 4
    del m2_close


# ---------------------------------------------------------------------------
# 4. Async OMS Scale-Out + BE Edge Case & First-Class Directional Scale-Out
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

    # Tape bar with close=106.0 crosses BOTH target=105.0 and be_trigger=105.0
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
        """Simulates async live OMS: net_position stays 20.0 while trim order is in-flight."""

        def net_position(self, _iid: InstrumentId) -> float:
            return 20.0

    object.__setattr__(compiled, "_mock_cache", _MockCache())
    object.__setattr__(compiled, "_mock_portfolio", _AsyncLaggingPortfolio())
    object.__setattr__(compiled, "_mock_factory", _MockOrderFactory())
    compiled.__class__ = type(
        "_AsyncTestNaughtyStrategy",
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
            modified.append((client_order_id, quantity, trigger_price))
        ),
    )

    compiled._check_mode_a_dynamic_targets_and_scale_out(0, 1_700_000_180_000_000_000)

    assert len(submitted) == 1
    assert float(submitted[0].quantity.as_double()) == pytest.approx(10.0)
    assert ctx.scale_out_done is True
    assert ctx.be_moved is True
    assert ctx.protected_qty == pytest.approx(10.0)

    # Trim resize and same-bar BE move coalesce into ONE atomic modify keeping quantity == 10.0
    assert len(modified) == 1
    assert modified[0][0] == sl_cid
    assert float(modified[0][1].as_double()) == pytest.approx(10.0)
    assert float(modified[0][2].as_double()) == pytest.approx(102.0)


def test_directional_scale_out_long_and_short_with_mid_trade_opposite_signal() -> None:
    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    # Trade 1 (LONG): enter @ 100, opposite sig_short fires mid-trade (ignored), scale-out @ 106,
    #   runner closes @ 111.
    # Trade 2 (SHORT): enter @ 100, opposite sig_long fires mid-trade (ignored), scale-out @ 94,
    #   runner closes @ 89.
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

    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    diag = res.diagnose()
    assert diag["scale_outs"] == 2
    assert diag["tp_hits"] == 2
    assert diag["stop_hits"] == 0
    assert diag["trade_count"] == 2
    assert res.final_equity > res.initial_capital


def test_on_data_unwraps_custom_data_and_raw_aux_stream_update() -> None:
    """NaughtyStrategy.on_data accepts both CustomData-wrapped and raw AuxStreamUpdate."""
    spec = (
        nt.Strategy("aux_unwrap")
        .long(enter=nt.stream("funding") > 0.0, exit=nt.stream("funding") < 0.0)
        .size(pct_equity=0.1)
    )
    compiled = compile_strategy(
        spec,
        instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
        timeframe="1h",
    )
    col_i = compiled._tape.aux_name_to_col["funding"]

    aux_wrapped = AuxStreamUpdate(
        symbol="BTCUSDT",
        values={"funding": 0.0025},
        ts_event=1_700_000_000_000_000_000,
    )
    compiled.on_data(CustomData(DataType("AuxStreamUpdate"), aux_wrapped))
    assert compiled._live_aux_by_tf_sym[(None, 0)][col_i] == pytest.approx(0.0025)

    aux_raw = AuxStreamUpdate(
        symbol="BTCUSDT",
        values={"funding": -0.001},
        ts_event=1_700_003_600_000_000_000,
    )
    compiled.on_data(aux_raw)
    assert compiled._live_aux_by_tf_sym[(None, 0)][col_i] == pytest.approx(-0.001)


def test_live_on_start_request_bars_passes_warmup_start_and_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live on_start passes warmup-derived start datetime and limit to request_bars."""
    spec = (
        nt.Strategy("live_req_warmup")
        .long(enter=close > sma(50), exit=close < sma(50))
        .size(pct_equity=0.1)
    )
    compiled = compile_strategy(
        spec,
        instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
        timeframe="1h",
        is_live=True,
    )
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(compiled, "_detect_live_clock", lambda: True)
    monkeypatch.setattr(compiled, "_reconcile_open_state", lambda: None)
    monkeypatch.setattr(
        compiled,
        "request_bars",
        lambda bar_type, *a, **kw: calls.append((bar_type, dict(kw))) or "",
    )
    monkeypatch.setattr(compiled, "subscribe_bars", lambda bar_type, *a, **kw: None)

    compiled.on_start()
    assert len(calls) == 1
    _bt, kw = calls[0]
    assert isinstance(kw.get("start"), datetime)
    assert kw["start"].tzinfo is UTC
    warmup = int(compiled.naughty_plan.warmup_by_tf["1h"])
    assert isinstance(kw.get("limit"), int)
    assert kw["limit"] >= warmup + 5

    # PortfolioModel history_window must also drive base-tf live warmup bar limit
    class _HistModel:
        history_window = 60

        def on_bar(
            self,
            ts_event: int,
            bars: Any,
            aux: Any,
        ) -> None:
            del ts_event, bars, aux

        def target_weights(self, ctx: nt.PortfolioContext) -> dict[str, float]:
            return dict.fromkeys(ctx.symbols, 0.0)

        def save_state(self) -> dict[str, Any]:
            return {}

        def load_state(self, state: Any) -> None:
            del state

        def reset(self) -> None:
            pass

    mb_compiled = compile_strategy(
        nt.Strategy("live_model_hist").weights(model=_HistModel()),
        instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
        timeframe="1h",
        is_live=True,
    )
    mb_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mb_compiled, "_detect_live_clock", lambda: True)
    monkeypatch.setattr(mb_compiled, "_reconcile_open_state", lambda: None)
    monkeypatch.setattr(
        mb_compiled,
        "request_bars",
        lambda _bt, *a, **kw: mb_calls.append(dict(kw)) or "",
    )
    monkeypatch.setattr(mb_compiled, "subscribe_bars", lambda _bt, *a, **kw: None)
    mb_compiled.on_start()
    assert len(mb_calls) == 1
    assert mb_calls[0]["limit"] >= 66
