"""Black-box behavioral & differential parity tests for live runtime, ledger, feed, and services."""

import asyncio
import base64
import csv
import fcntl
import gc
import itertools
import json
import math
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from nautilus_trader.adapters.hyperliquid import (
    HyperliquidAllDexsAssetCtxs,
    HyperliquidOpenInterest,
)
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.infrastructure import RedisCacheConfig
from nautilus_trader.live import LiveExecutionEngineConfig
from nautilus_trader.model import (
    AggressorSide,
    BarType,
    CustomData,
    InstrumentId,
    Price,
    Quantity,
)
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import naughty as nt
from conftest import (
    HOUR_NS,
    MIN_NS,
    T0_NS,
    async_wait_until,
    make_bar_df,
    make_bars_from_closes,
    make_fill_kwargs,
    make_hl_instrument,
    run_engine,
    start_ledger_session,
    upsert_open_position,
    wait_until,
)
from naughty.adapters.base import LiquidationSide, LiquidationTick
from naughty.adapters.hyperliquid_ws import SynthesizedBar
from naughty.expr import close
from naughty.funding import FundingLedgerFSM, FundingLedgerPhase, FundingSettlementRecord
from naughty.live import (
    LEDGER_FILENAME,
    RUN_MANIFEST_FILENAME,
    CommandResult,
    LiveLedger,
    LiveLedgerObserver,
    LiveLedgerReader,
    LiveSubscriptionPlan,
    RunStatus,
    ServiceError,
    StateDirLock,
    StateDirLockError,
    _CoalescingPollBuffer,
    _JsonlEventLogger,
    _LiveAuxBridgeActor,
    _PollPayloadKind,
    _PollQueueItem,
    build_live_subscription_plan,
    build_run_report,
    build_service_exec_start,
    default_runs_root,
    default_systemd_user_dir,
    display_width,
    format_run_report,
    inspect_run_status,
    load_run_manifest,
    load_strategy_state,
    mark_manifest_started,
    mark_manifest_stopped,
    render_systemd_unit,
    render_table,
    sanitize_run_name,
    save_strategy_state,
    stop_run,
    strip_ansi,
    supports_unicode,
    use_color,
)
from naughty.strategy import StrategyMode
from naughty.streams import (
    AUX_STREAM_DATA_TYPE,
    AdapterCapabilities,
    AdapterDataBundle,
    AuxStreamUpdate,
    WarmupAdapterProtocol,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from naughty.compiler import NaughtyStrategy
    from naughty.portfolio import BarSnapshot, PortfolioContext

type _ParityStream = tuple[list[float], list[float], list[float], int, int]
type _LedgerScenario = tuple[
    float,
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float]],
]

_NS_PER_SEC = 1_000_000_000
_LEDGER_SEQ = itertools.count(1)
_BTC_IID = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
_ETH_IID = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
_XYZ_IID = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
_BTC_1H_BT = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
_ETH_1H_BT = BarType.from_str("ETH-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")


@pytest.fixture
def _collect_pyo3_before_threads() -> None:
    """Finalize cyclic main-thread PyO3 objects before tests that spawn worker threads."""
    gc.collect()


# ---------------------------------------------------------------------------
# Shared Helpers & Boundary Test Doubles
# ---------------------------------------------------------------------------


def _make_hourly_df(
    prices: Sequence[float],
    *,
    funding_rates: Sequence[float] | None = None,
    liq_buy: Sequence[float] | None = None,
    liq_sell: Sequence[float] | None = None,
) -> pl.DataFrame:
    aux = {
        k: v
        for k, v in (
            ("funding", funding_rates),
            ("liq_buy_usd", liq_buy),
            ("liq_sell_usd", liq_sell),
        )
        if v is not None
    }
    return make_bar_df(
        datetime(2024, 1, 1, tzinfo=UTC),
        len(prices),
        step_minutes=60,
        prices=prices,
        aux_cols=aux or None,
        flat_volume=250.0,
    )


def _mark_started(
    state_dir: Path,
    name: str,
    pid: int | None,
    target: str = "demo.py",
    unit_name: str | None = None,
) -> None:
    mark_manifest_started(
        state_dir=state_dir,
        name=name,
        mode="paper",
        strategy_name="demo",
        target=target,
        timeframe="1m",
        symbols=("BTC",),
        pid=pid,
        unit_name=unit_name,
    )


def _bar_ev(bar_type: BarType, ts_event: int, close_px: float) -> SimpleNamespace:
    return SimpleNamespace(bar_type=bar_type, ts_event=ts_event, close=close_px)


def _px_ev(instrument_id: InstrumentId, value: str, ts_event: int) -> SimpleNamespace:
    return SimpleNamespace(
        instrument_id=instrument_id, value=Price.from_str(value), ts_event=ts_event
    )


def _quote_ev(
    instrument_id: InstrumentId,
    bid: str,
    ask: str,
    bid_sz: str,
    ask_sz: str,
    ts_event: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        instrument_id=instrument_id,
        bid_price=Price.from_str(bid),
        ask_price=Price.from_str(ask),
        bid_size=Quantity.from_str(bid_sz),
        ask_size=Quantity.from_str(ask_sz),
        ts_event=ts_event,
    )


def _ctx_entry(
    iid: InstrumentId,
    *,
    dex: str,
    oi_val: str,
    mark: str = "50100.0",
    oracle: str = "50000.0",
    prem: str = "0.0042",
) -> dict[str, str]:
    return {
        "dex": dex,
        "instrument_id": str(iid),
        "mark_price": mark,
        "oracle_price": oracle,
        "prev_day_price": oracle,
        "funding_rate": "0.0001",
        "open_interest": oi_val,
        "premium": prem,
        "day_ntl_volume": "1000000",
        "day_base_volume": "20",
    }


class _StatefulMomentumModel:
    """Deterministic stateful Mode B PortfolioModel with exact or broken save_state."""

    def __init__(self, *, alpha: float = 0.25, broken_save: bool = False) -> None:
        self.alpha, self.broken_save, self.ema, self.steps = float(alpha), bool(broken_save), {}, 0

    def on_bar(self, ts_event: int, bars: Mapping[str, BarSnapshot], aux: Any) -> None:
        del ts_event, aux
        self.steps += 1
        for sym, snap in bars.items():
            prev = self.ema.get(sym)
            self.ema[sym] = (
                snap.close
                if prev is None
                else (self.alpha * snap.close + (1.0 - self.alpha) * prev)
            )

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        if self.steps < 3:
            return dict.fromkeys(ctx.symbols, 0.0)
        out: dict[str, float] = {}
        for sym in ctx.symbols:
            px, ema_val = ctx.close.get(sym, math.nan), self.ema.get(sym, math.nan)
            out[sym] = (
                max(-0.5, min(0.5, (px - ema_val) / ema_val * 10.0))
                if (math.isfinite(px) and ema_val > 0)
                else 0.0
            )
        return out

    def save_state(self) -> dict[str, Any]:
        return {} if self.broken_save else {"ema": dict(self.ema), "steps": self.steps}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw = state.get("ema")
        self.ema = {str(k): float(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}
        self.steps = int(state.get("steps", 0))

    def reset(self) -> None:
        self.ema.clear()
        self.steps = 0


class _CountingPortfolioModel:
    """Minimal stateful PortfolioModel for persistence and live runtime tests."""

    required_streams: frozenset[str] = frozenset({"funding"})
    warmup_bars: int = 4

    def __init__(self, target: Mapping[str, float] | None = None) -> None:
        self.target = dict(target) if target is not None else {"BTC": 0.5}
        self.bars_seen, self.last_ts = 0, -1

    def on_bar(self, ts_event: int, bars: Any, aux: Any) -> None:
        del bars, aux
        self.bars_seen += 1
        self.last_ts = int(ts_event)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        return {s: self.target.get(s, 0.0) for s in ctx.symbols if ctx.active_mask.get(s, False)}

    def save_state(self) -> dict[str, Any]:
        return {"bars_seen": self.bars_seen, "last_ts": self.last_ts, "target": self.target}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.bars_seen = int(state.get("bars_seen", 0))
        self.last_ts = int(state.get("last_ts", -1))
        if isinstance(raw_t := state.get("target"), Mapping):
            self.target = {str(k): float(v) for k, v in raw_t.items()}

    def reset(self) -> None:
        self.bars_seen, self.last_ts = 0, -1


class _RecordingFeed:
    """In-process SignalFeedProtocol double for paper/wiring tests."""

    url = "ws://127.0.0.1:1"

    def __init__(self, *, target_mode: str = "qty") -> None:
        self.target_mode = target_mode
        self.calls: list[tuple[dict[str, float], dict[str, float] | None, int | None]] = []
        self.started = self.stopped = 0

    @property
    def is_running(self) -> bool:
        return self.started > self.stopped

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def publish_many(
        self,
        targets: Mapping[str, float],
        *,
        prices: Mapping[str, float] | None = None,
        ts_ns: int | None = None,
    ) -> int:
        self.calls.append((dict(targets), dict(prices) if prices is not None else None, ts_ns))
        return len(targets)


class _StubAuxPoller:
    """Configurable custom aux poller double for bridge polling tests."""

    def __init__(
        self,
        name: str,
        stream: str,
        interval: float = 60.0,
        *,
        poll_fn: Callable[[], Mapping[str, Mapping[str, float]]] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.name = name
        self._streams = frozenset({stream})
        self._interval = interval
        self._poll_fn = poll_fn
        if api_key is not None:
            self.api_key = api_key

    def live_poll_streams(self) -> frozenset[str]:
        return self._streams

    def live_poll_interval_secs(self, required_streams: frozenset[str]) -> float:
        del required_streams
        return self._interval

    def poll_live_aux(
        self,
        symbols: Sequence[str],
        required_streams: frozenset[str],
        *,
        now_ms: int | None = None,
    ) -> Mapping[str, Mapping[str, float]]:
        del symbols, required_streams, now_ms
        return self._poll_fn() if self._poll_fn is not None else {}


class _DrainableStream[T]:
    """Minimal start/stop/drain stream double for liquidation and sub-minute bar tests."""

    def __init__(self, items: list[T] | None = None) -> None:
        self.items = items if items is not None else []
        self.started = self.stopped = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def drain(self) -> list[T]:
        out = list(self.items)
        self.items.clear()
        return out


def _patch_live_node(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_run: Callable[[list[Any], list[Any], threading.Event], None] | None = None,
    builder_log: list[tuple[str, Any]] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Replace ``naughty.live.LiveNode`` at the external Nautilus runtime boundary."""
    actors: list[Any] = []
    strategies: list[Any] = []
    stop_flag = threading.Event()
    node = SimpleNamespace(
        add_actor=actors.append,
        add_strategy=strategies.append,
        handle=lambda: SimpleNamespace(stop=stop_flag.set),
        run=lambda: on_run(actors, strategies, stop_flag) if on_run is not None else None,
        dispose=lambda: None,
    )

    class _FakeBuilder:
        def __getattr__(self, name: str) -> Any:
            def _record(*args: Any, **kwargs: Any) -> _FakeBuilder:
                if builder_log is not None:
                    builder_log.append((name, (args, kwargs)))
                return self

            return _record

        def build(self) -> Any:
            return node

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )
    return actors, strategies


class _BridgeTestHarness(_LiveAuxBridgeActor):
    """Lightweight Nautilus DataActor boundary harness for testing ``_LiveAuxBridgeActor``."""

    def __init__(self, config: Any = None) -> None:
        super().__init__(config)
        self._instruments: dict[InstrumentId, Any] = {}
        self._open_positions_fn: Callable[[], list[Any]] = list
        self.clock_ts_ns: int = T0_NS
        self.running: bool = True
        self.subscriptions: list[tuple[str, Any]] = []
        self.published: list[tuple[Any, Any]] = []
        self.alerts: list[tuple[str, int, Any]] = []
        self.timers: list[tuple[str, int, Any]] = []
        self.canceled_timers: list[str] = []

    def configure_for_test(
        self,
        *,
        strategy_name: str = "test_bridge",
        compiled_strategy: Any = None,
        symbol_by_inst_id: Mapping[InstrumentId, str] | None = None,
        traded_symbols: tuple[str, ...] | None = None,
        timeframe: str = "1h",
        hl_adapter: Any = None,
        event_logger: Any = None,
        instruments: Mapping[InstrumentId, Any] | None = None,
        open_positions_fn: Callable[[], list[Any]] | None = None,
        clock_ts_ns: int | None = None,
        **extra: Any,
    ) -> _BridgeTestHarness:
        if instruments is not None:
            self._instruments = dict(instruments)
        if open_positions_fn is not None:
            self._open_positions_fn = open_positions_fn
        if clock_ts_ns is not None:
            self.clock_ts_ns = clock_ts_ns
        sym_map = dict(symbol_by_inst_id) if symbol_by_inst_id is not None else {_BTC_IID: "BTC"}
        self.configure(
            compiled_strategy=compiled_strategy,
            symbol_by_inst_id=sym_map,
            hl_adapter=hl_adapter if hl_adapter is not None else nt.Hyperliquid(hip3=False),
            tradfi_adapters=extra.pop("tradfi_adapters", ()),
            event_logger=event_logger if event_logger is not None else _JsonlEventLogger(None),
            mode=extra.pop("mode", "paper"),
            strategy_name=strategy_name,
            trader_id=extra.pop("trader_id", "NAUGHTY-TEST"),
            timeframe=timeframe,
            traded_symbols=traded_symbols
            if traded_symbols is not None
            else tuple(sym_map.values()),
            reference_symbols=extra.pop("reference_symbols", ()),
            **extra,
        )
        return self

    @property
    def cache(self) -> Any:
        instruments = self._instruments
        return SimpleNamespace(
            instrument=lambda iid: instruments.get(iid, True) if instruments else True,
            positions_open=self._open_positions_fn,
        )

    @property
    def clock(self) -> Any:
        return SimpleNamespace(
            timestamp_ns=lambda: self.clock_ts_ns,
            set_time_alert_ns=lambda *, name, alert_time_ns, callback: self.alerts.append(
                (name, alert_time_ns, callback)
            ),
            set_timer_ns=lambda *, name, interval_ns, callback: self.timers.append(
                (name, interval_ns, callback)
            ),
            cancel_timer=self.canceled_timers.append,
        )

    def is_running(self) -> bool:
        return self.running

    def _sub(self, kind: str, target: Any) -> None:
        self.subscriptions.append((kind, target))

    def subscribe_quotes(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("quotes", instrument_id)

    def subscribe_trades(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("trades", instrument_id)

    def subscribe_mark_prices(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("mark_prices", instrument_id)

    def subscribe_index_prices(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("index_prices", instrument_id)

    def subscribe_funding_rates(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("funding_rates", instrument_id)

    def subscribe_data(self, data_type: Any, client_id: Any = None, params: Any = None) -> None:
        del params
        self._sub("data", (data_type, client_id))

    def subscribe_bars(self, bar_type: Any, *_a: Any, **_kw: Any) -> None:
        self._sub("bars", bar_type)

    def publish_data(self, data_type: Any, data: Any) -> None:
        self.published.append((data_type, data))


def _decode_import_token(token: str) -> dict[str, Any]:
    assert token.startswith("naughty-import:v1:")
    encoded = token.removeprefix("naughty-import:v1:")
    return cast("dict[str, Any]", json.loads(base64.urlsafe_b64decode(encoded + "===")))


async def _recv_json(ws: Any) -> dict[str, Any]:
    async with asyncio.timeout(5.0):
        return cast("dict[str, Any]", json.loads(await ws.recv()))


# ---------------------------------------------------------------------------
# 1. Differential 3-Way Backtest-vs-Live Parity (verify_parity)
# ---------------------------------------------------------------------------


@st.composite
def _price_and_aux_stream(draw: st.DrawFn) -> _ParityStream:
    n_bars = draw(st.integers(min_value=24, max_value=40))

    def _fin(lo: float, hi: float) -> list[float]:
        return draw(
            st.lists(
                st.floats(min_value=lo, max_value=hi, allow_nan=False, allow_infinity=False),
                min_size=n_bars,
                max_size=n_bars,
            )
        )

    px, closes = 100.0, []
    for ret in _fin(-0.04, 0.04):
        px = max(10.0, px * (1.0 + ret))
        closes.append(round(px, 4))
    warmup = draw(st.integers(min_value=8, max_value=n_bars - 8))
    restart = draw(st.integers(min_value=warmup + 2, max_value=n_bars - 2))
    return closes, _fin(-0.002, 0.002), _fin(0.0, 50_000.0), warmup, restart


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(stream=_price_and_aux_stream())
def test_differential_parity_mode_a_random_bar_funding_liq_streams(stream: _ParityStream) -> None:
    """Batch, hydrated, and checkpoint-restarted runs produce identical decisions on random data."""
    closes, fund_rates, liqs, warmup_bars, restart_bar = stream
    df = _make_hourly_df(closes, funding_rates=fund_rates, liq_buy=liqs, liq_sell=liqs)
    fast, slow = close.ema(4), close.sma(6)
    strat = (
        nt.Strategy("prop_mode_a_parity")
        .long(
            enter=(fast > slow) & (nt.funding < 0.0015) & (nt.liq_buy_usd >= 0.0),
            exit=(fast < slow) | (nt.liq_sell_usd > 40_000.0),
        )
        .size(pct_equity=0.4)
        .watch(fast=fast, slow=slow, fund=nt.funding, liq=nt.liq_buy_usd, bull=fast > slow)
    )

    report = nt.verify_parity(
        strat,
        data={"BTC": df},
        timeframe="1h",
        warmup_bars=warmup_bars,
        restart_bar=restart_bar,
        capital=100_000.0,
    )
    assert isinstance(report, nt.ParityReport)
    assert report.passed is True, report.summary()
    assert report.mode is StrategyMode.MODE_A
    assert report.compared_bars == len(closes) - warmup_bars
    assert report.max_abs_diff <= 1e-9
    assert report.mismatches == ()
    if report.trade_parity_checked:
        assert report.batch_trades == report.hydrated_trades


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(stream=_price_and_aux_stream())
def test_differential_parity_mode_b_stateful_model_random_streams(stream: _ParityStream) -> None:
    """Multi-asset Mode B PortfolioModel produces identical weights across all 3 parity paths."""
    closes, fund_rates, _liqs, warmup_bars, restart_bar = stream
    data = {
        "BTC": _make_hourly_df(closes, funding_rates=fund_rates),
        "ETH": _make_hourly_df(
            [max(5.0, c * 0.5 + 10.0) for c in reversed(closes)], funding_rates=fund_rates
        ),
    }
    strat = (
        nt.Strategy("prop_mode_b_parity")
        .weights(model=_StatefulMomentumModel(alpha=0.3, broken_save=False), every="1h")
        .watch(ema_fast=close.ema(4))
    )

    report = nt.verify_parity(
        strat,
        data=data,
        timeframe="1h",
        warmup_bars=warmup_bars,
        restart_bar=restart_bar,
        capital=100_000.0,
    )
    assert report.passed is True, report.summary()
    assert report.mode is StrategyMode.MODE_B
    assert report.compared_bars == len(closes) - warmup_bars
    assert report.max_abs_diff <= 1e-9
    assert report.mismatches == ()


def test_verify_parity_detects_broken_checkpoint_and_validates_inputs() -> None:
    rng, t = np.random.default_rng(21), np.arange(44, dtype=np.float64)
    btc_px = (50_000.0 + np.sin(t * 0.45) * 400.0 + rng.normal(0.0, 20.0, 44)).tolist()
    eth_px = (3_000.0 + np.cos(t * 0.45) * 30.0 + rng.normal(0.0, 2.0, 44)).tolist()
    data = {"BTC": _make_hourly_df(btc_px), "ETH": _make_hourly_df(eth_px)}

    broken = nt.Strategy("broken_ckpt").weights(
        model=_StatefulMomentumModel(alpha=0.3, broken_save=True)
    )
    report = nt.verify_parity(broken, data=data, timeframe="1h", warmup_bars=10, restart_bar=26)
    assert report.passed is False
    assert any(m.startswith("checkpoint ") for m in report.mismatches)
    assert report.max_abs_diff > 1e-6
    assert "FAILED" in report.summary()

    good = (
        nt.Strategy("open_ts_parity")
        .long(
            enter=close.ema(3).crosses_above(close.sma(6)),
            exit=close.ema(3).crosses_below(close.sma(6)),
        )
        .size(pct_equity=0.5)
    )
    open_rep = nt.verify_parity(
        good, data={"BTC": data["BTC"]}, timeframe="1h", bar_timestamps="open", warmup_bars=10
    )
    assert open_rep.passed is True, open_rep.summary()

    for kw, msg in (
        ({"data": {}}, "non-empty"),
        ({"data": {"BTC": _make_hourly_df([100.0, 101.0])}}, "at least 3"),
        ({"data": {"BTC": data["BTC"]}, "atol": -1.0}, "atol"),
        ({"data": {"BTC": data["BTC"]}, "fees": "nonexistent_tier"}, "Unknown fees preset"),
    ):
        with pytest.raises(ValueError, match=msg):
            nt.verify_parity(good, timeframe="1h", **cast("Any", kw))

    class _UncopyableModel(_StatefulMomentumModel):
        def __deepcopy__(self, _memo: Any) -> Any:
            raise TypeError("cannot deepcopy open handle")

    with pytest.raises(nt.CompilationError, match="deep-copied"):
        nt.verify_parity(
            nt.Strategy("uncopyable").weights(model=_UncopyableModel()),
            data=data,
            timeframe="1h",
            warmup_bars=10,
        )


# ---------------------------------------------------------------------------
# 2. Live Ledger Conservation, Concurrency, Windowing & Recovery Invariants
# ---------------------------------------------------------------------------


@st.composite
def _ledger_scenario(draw: st.DrawFn) -> _LedgerScenario:
    def _fin(lo: float, hi: float) -> st.SearchStrategy[float]:
        return st.floats(min_value=lo, max_value=hi, allow_nan=False)

    px = _fin(10.0, 5_000.0)
    closed = draw(
        st.lists(
            st.tuples(
                st.sampled_from(("BTC", "ETH", "SOL")), _fin(0.1, 5.0), px, px, _fin(0.0, 25.0)
            ),
            max_size=6,
        )
    )
    open_syms = draw(
        st.lists(st.sampled_from(("BTC", "ETH", "SOL", "ARB")), max_size=3, unique=True)
    )
    opened = [
        (
            sym,
            draw(st.sampled_from((-1.0, 1.0))) * draw(_fin(0.1, 5.0)),
            draw(px),
            draw(px),
            draw(_fin(-50.0, 50.0)),
        )
        for sym in open_syms
    ]
    fundings = draw(
        st.lists(
            st.tuples(st.sampled_from(("BTC", "ETH")), _fin(-0.002, 0.002), _fin(-5.0, 5.0), px),
            max_size=5,
        )
    )
    return draw(_fin(1_000.0, 100_000.0)), closed, opened, fundings


@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(scenario=_ledger_scenario())
def test_ledger_accounting_conservation_and_idempotency_property(
    tmp_path: Path, scenario: _LedgerScenario
) -> None:
    """Ledger summaries conserve PnL, MTM, funding, fees, and idempotency across arbitrary flows."""
    capital, closed, opened, fundings = scenario
    db_path = tmp_path / f"ledger_{next(_LEDGER_SEQ)}.db"
    t0 = 1_750_000_000 * _NS_PER_SEC
    exp_closed = exp_fees = exp_funding = exp_open_rpnl = exp_open_upnl = 0.0

    with LiveLedger(db_path) as ledger:
        start_ledger_session(
            ledger,
            "prop-ledger",
            capital,
            t0,
            symbols=("BTC", "ETH", "SOL", "ARB"),
            strategy_name="prop",
        )
        for idx, (sym, qty, entry_px, exit_px, comm) in enumerate(closed):
            ts_o, ts_c = t0 + (idx * 2 + 1) * HOUR_NS, t0 + (idx * 2 + 2) * HOUR_NS
            realized, iid = qty * (exit_px - entry_px) - comm, f"{sym}-USD-PERP.HYPERLIQUID"
            fill_kw = make_fill_kwargs(idx, sym, qty, entry_px, comm, ts_o)
            assert ledger.record_fill(**fill_kw) is True
            assert ledger.record_fill(**fill_kw) is False
            ledger.close_position(
                position_id=f"P-{idx}",
                instrument_id=iid,
                symbol=sym,
                side="LONG",
                qty=qty,
                avg_px_open=entry_px,
                avg_px_close=exit_px,
                realized_pnl=realized,
                commission=comm,
                ts_opened=ts_o,
                ts_closed=ts_c,
            )
            exp_closed += realized
            exp_fees += comm

        marks: dict[str, float] = {}
        for idx, (sym, sqty, entry_px, mark_val, open_rpnl) in enumerate(opened):
            ts_o = t0 + (20 + idx) * HOUR_NS
            upsert_open_position(
                ledger, f"OPEN-{sym}", sym, sqty, entry_px, open_rpnl, 0.0, ts_o, ts_o
            )
            marks[sym] = mark_val
            exp_open_rpnl += open_rpnl
            exp_open_upnl += sqty * (mark_val - entry_px)

        if marks:
            assert ledger.update_mark_prices(marks, ts_updated=t0 + 40 * HOUR_NS) == len(marks)

        for idx, (sym, rate, sqty, mpx) in enumerate(fundings, start=1):
            cf = -sqty * mpx * rate
            rec = FundingSettlementRecord(idx, t0 + idx * HOUR_NS, sym, rate, sqty, mpx, cf, False)
            ledger.record_funding(rec)
            ledger.record_funding(rec)
            exp_funding += cf

        exp_net = exp_closed + exp_open_rpnl + exp_open_upnl + exp_funding
        ledger.record_equity_snapshot(ts_event=t0 + 50 * HOUR_NS, equity=capital + exp_net)

    with LiveLedgerReader(db_path) as rdr:
        rep = rdr.query_report()
        summ = rep.summary
        assert (summ.closed_trades, summ.open_positions, summ.fill_count, summ.funding_count) == (
            len(closed),
            len(opened),
            len(closed),
            len(fundings),
        )
        for tr in rep.trades:
            assert tr.net_pnl == pytest.approx(tr.realized_pnl, abs=1e-9)
            assert tr.gross_pnl - tr.commission == pytest.approx(tr.net_pnl, abs=1e-7)
        for pos in rep.positions:
            assert pos.notional == pytest.approx(abs(pos.signed_qty) * pos.mark_px, rel=1e-7)
            assert pos.unrealized_pnl == pytest.approx(
                pos.signed_qty * (pos.mark_px - pos.avg_px_open), abs=1e-6
            )
        assert summ.realized_pnl == pytest.approx(exp_closed + exp_open_rpnl, abs=1e-6)
        assert summ.unrealized_pnl == pytest.approx(exp_open_upnl, abs=1e-6)
        assert summ.funding_pnl == pytest.approx(exp_funding, abs=1e-6)
        assert summ.fees == pytest.approx(exp_fees, abs=1e-6)
        assert summ.net_pnl == pytest.approx(
            summ.realized_pnl + summ.unrealized_pnl + summ.funding_pnl, abs=1e-6
        )
        assert summ.equity == pytest.approx(capital + summ.net_pnl, abs=1e-5)
        snap = rep.equity_snapshots[-1]
        assert snap.cash_balance + snap.unrealized_pnl == pytest.approx(snap.equity, abs=1e-5)


def test_ledger_observer_nautilus_pnl_and_commission_parity(tmp_path: Path) -> None:
    """Real Nautilus run with fees + scale-out matches LiveLedgerObserver with zero double-count."""
    prices = (
        [100.0] * 5
        + [110.0] * 3
        + [120.0] * 3
        + [130.0] * 3
        + [100.0] * 4
        + [115.0] * 3
        + [95.0] * 3
    )
    strat = (
        nt.Strategy("ledger_parity")
        .long(enter=close >= 110.0, exit=close <= 105.0)
        .size(qty=2.0)
        .scale_out(fraction=0.5, target=nt.PriceRule.from_kwargs(at=120.0))
    )
    inst = make_hl_instrument("BTC", fees=nt.Fees(maker=-0.0001, taker=0.001))
    bars = make_bars_from_closes(inst, prices, start_ns=T0_NS, step_ns=HOUR_NS, volume=250.0)
    compiled = strat.compile(instruments={"BTC": str(inst.id)}, timeframe="1h")

    db_path = tmp_path / LEDGER_FILENAME
    with LiveLedger(db_path) as ledger:
        start_ledger_session(ledger, "parity", 10_000.0, T0_NS, strategy_name=strat.name)
        compiled.naughty_set_observer(
            LiveLedgerObserver(ledger, symbol_by_inst_id={inst.id: "BTC"})
        )
        eng = run_engine(
            compiled,
            instruments=[inst],
            bars=bars,
            capital=10_000.0,
            base_currency_code="USDC",
            maker_fee="-0.0001",
            taker_fee="0.001",
        )
        ledger.record_session_stop(stopped_at_ns=T0_NS + (len(prices) + 1) * HOUR_NS)

    bt_positions = eng["positions"]
    assert len(bt_positions) == 2
    with LiveLedgerReader(db_path) as rdr:
        rep = rdr.query_report()
        assert (len(rep.positions), len(rep.trades), len(rep.fills)) == (0, 2, 5)
        for tr, bt_pos in zip(reversed(rep.trades), bt_positions, strict=True):
            bt_rpnl = float(bt_pos.realized_pnl.as_double())
            bt_comm = sum(float(c.as_double()) for c in bt_pos.commissions())
            assert tr.realized_pnl == pytest.approx(bt_rpnl, abs=1e-6)
            assert tr.net_pnl == pytest.approx(tr.realized_pnl, abs=1e-12)
            assert tr.commission == pytest.approx(bt_comm, abs=1e-6)
            assert tr.gross_pnl - tr.commission == pytest.approx(tr.net_pnl, abs=1e-9)
        assert rep.summary.fees == pytest.approx(sum(t.commission for t in rep.trades), abs=1e-6)
        assert rep.summary.equity == pytest.approx(float(eng["final_equity"]), abs=1e-4)


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_ledger_wal_concurrency_window_baseline_and_csv_export(tmp_path: Path) -> None:
    """WAL concurrent readers, trailing window pre-window baseline, and 5-table CSV export."""
    db_path = tmp_path / LEDGER_FILENAME
    t0 = 1_700_000_000 * _NS_PER_SEC

    with LiveLedger(db_path) as writer:
        with sqlite3.connect(str(db_path)) as conn:
            assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 3

        start_ledger_session(writer, "wal-win", 80_000.0, t0, symbols=("BTC", "ETH"))
        errors: list[Exception] = []
        done = threading.Event()

        def _run_safe(fn: Callable[[], None], *, signal_done: bool = False) -> None:
            try:
                fn()
            except Exception as exc:
                errors.append(exc)
            finally:
                if signal_done:
                    done.set()

        def _write() -> None:
            for i in range(1, 25):
                writer.record_equity_snapshot(
                    ts_event=t0 + i * _NS_PER_SEC, equity=80_000.0 + float(i)
                )

        def _read() -> None:
            while not done.is_set():
                with LiveLedger.open_readonly(db_path) as rdr:
                    assert rdr.meta() is not None

        threads = [
            threading.Thread(target=_run_safe, args=(_write,), kwargs={"signal_done": True}),
            threading.Thread(target=_run_safe, args=(_read,)),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors

        writer.record_equity_snapshot(ts_event=t0 + 10 * HOUR_NS, equity=100_000.0)
        writer.record_equity_snapshot(ts_event=t0 + 26 * HOUR_NS, equity=90_000.0)
        upsert_open_position(
            writer, "OLD", "BTC", 1.0, 50_000.0, -50.0, 50.0, t0 + 5 * HOUR_NS, t0 + 26 * HOUR_NS
        )
        upsert_open_position(
            writer, "NEW", "ETH", 1.0, 3_000.0, -10.0, 10.0, t0 + 25 * HOUR_NS, t0 + 26 * HOUR_NS
        )
        writer.record_session_stop(stopped_at_ns=t0 + 36 * HOUR_NS)

    with LiveLedgerReader(db_path) as rdr:
        win = rdr.query_report(duration_ns=24 * HOUR_NS)
        assert win.summary.max_drawdown == pytest.approx(0.10)
        assert win.summary.realized_pnl == pytest.approx(-10.0)
        assert win.summary.realized_pnl_pct == pytest.approx(-10.0 / 100_000.0)

        empty_win = rdr.query_report(duration_ns=2 * HOUR_NS)
        assert empty_win.equity_snapshots == ()
        assert empty_win.summary.equity == pytest.approx(90_000.0)

        exported = rdr.export_csv(tmp_path / "csv_out", duration_ns=24 * HOUR_NS)
        assert set(exported) == {"summary", "positions", "trades", "fills", "equity"}
        assert all(p.is_file() for p in exported.values())
        with exported["positions"].open(encoding="utf-8") as fh:
            assert len(list(csv.DictReader(fh))) == 2


def test_state_dir_lock_and_strategy_state_recovery_roundtrip(tmp_path: Path) -> None:
    """Exclusive .lock blocks re-entry/subprocesses; strategy+funding state saves atomically."""
    state_dir = tmp_path / "locked_state"
    with StateDirLock(state_dir) as lock1:
        assert (state_dir / ".lock").is_file()
        with pytest.raises(StateDirLockError, match="already held"):
            lock1.acquire()
        with pytest.raises(StateDirLockError, match="locked by another process"):
            StateDirLock(state_dir).acquire()

        probe_code = (
            "import sys; from naughty.live import StateDirLock, StateDirLockError\n"
            f"try:\n    StateDirLock({str(state_dir)!r}).acquire(); sys.exit(2)\n"
            "except StateDirLockError:\n    sys.exit(0)\n"
        )
        probe = subprocess.run(
            [sys.executable, "-c", probe_code], capture_output=True, text=True, check=False
        )
        assert probe.returncode == 0, f"stderr={probe.stderr!r}"

    with StateDirLock(state_dir):
        pass

    def _compile_model(model: _CountingPortfolioModel) -> NaughtyStrategy:
        return (
            nt.Strategy("persist_test")
            .weights(model=model, every="1h")
            .compile(instruments={"BTC": str(_BTC_IID)}, timeframe="1h")
        )

    model_a = _CountingPortfolioModel({"BTC": 0.4})
    compiled_a = _compile_model(model_a)
    wdf = _make_hourly_df([100.0, 101.0, 102.0, 103.0, 104.0], funding_rates=[0.0001] * 5)
    compiled_a.naughty_hydrate_warmup_frames({"BTC": wdf}, base_timeframe="1h")
    assert model_a.bars_seen == 5

    t06 = 1_735_689_600_000_000_000
    ledger_a = FundingLedgerFSM(initial_watermark_ns=t06 - HOUR_NS)
    ledger_a.record_rebalance_cutoff(t06, {"BTC": 1.5})

    state_file = tmp_path / "strategy_state.json"
    save_strategy_state(state_file, compiled_a, ledger_a)
    assert state_file.is_file()
    assert list(tmp_path.glob("*.tmp*")) == []

    loaded_bytes, loaded_ledger = load_strategy_state(state_file)
    assert loaded_bytes is not None
    assert loaded_ledger is not None
    assert loaded_ledger.state == ledger_a.state
    assert loaded_ledger.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    model_b = _CountingPortfolioModel({"BTC": 0.0})
    _compile_model(model_b).on_load(loaded_bytes)
    assert model_b.bars_seen == 5
    assert model_b.last_ts == model_a.last_ts


# ---------------------------------------------------------------------------
# 3. Public Subscription Plan, nt.paper() / nt.live() Lifecycle & Guards
# ---------------------------------------------------------------------------


def test_capability_gated_subscription_plan_matrix() -> None:
    """Subscription plans request only the feeds required by strategy streams and resolution."""
    plan = build_live_subscription_plan
    assert plan(frozenset(), min_resolution="bar", settle_funding=False) == LiveSubscriptionPlan(
        funding_rates=False
    )
    f_only = plan(frozenset({"funding"}), min_resolution="bar", settle_funding=True)
    assert f_only.funding_rates
    assert not (
        f_only.quotes or f_only.trades or f_only.asset_ctxs_ws or f_only.needs_poller_thread
    )

    oi_p = plan(frozenset({"oi"}), settle_funding=False)
    assert oi_p.asset_ctxs_ws
    assert not oi_p.poll_asset_ctxs
    assert not oi_p.needs_poller_thread

    prem_p = plan(frozenset({"premium"}), settle_funding=False)
    assert prem_p.asset_ctxs_ws
    assert prem_p.mark_prices
    assert prem_p.index_prices

    tick_p = plan(frozenset(), min_resolution="tick", settle_funding=False)
    assert tick_p.quotes
    assert tick_p.trades

    assert plan(
        frozenset({"liq_buy_usd"}), settle_funding=False, has_oxarchive_adapter=True
    ).liquidations
    assert not plan(
        frozenset({"liq_buy_usd"}), settle_funding=False, has_oxarchive_adapter=False
    ).liquidations

    cust_on = plan(
        frozenset({"vwap_breadth_pct"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct", "other"}),
    )
    cust_off = plan(
        frozenset({"funding"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct"}),
    )
    assert cust_on.poll_custom_aux
    assert cust_on.needs_poller_thread
    assert not cust_off.poll_custom_aux
    assert not cust_off.needs_poller_thread

    sub = plan(frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=False)
    sub_htf = plan(frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=True)
    assert sub.synthesize_sub_minute_bars
    assert not sub.trades
    assert sub_htf.synthesize_sub_minute_bars
    assert sub_htf.trades


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_paper_lifecycle_warmup_reload_and_lock_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nt.paper() covers bulk warmup, bar callbacks, state reload without double-step, and locks."""

    class _FakeBulkWarmupAdapter:
        name = "fake_archive"

        def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
            self.frames = frames

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(
                name=self.name,
                provides_ohlcv=True,
                provides_streams=frozenset({"funding"}),
                tradeable=True,
                symbols=frozenset(self.frames),
            )

        def can_provide_symbol(self, symbol: str) -> bool:
            return symbol in self.frames

        def load_backtest(self, *_a: Any, **_kw: Any) -> AdapterDataBundle | None:
            return None

        def hydrate_warmup_bulk(
            self, symbols: Sequence[str], *, timeframe: str, lookback_bars: int, **_kw: Any
        ) -> Mapping[str, pl.DataFrame]:
            del timeframe
            return {s: self.frames[s].tail(lookback_bars) for s in symbols if s in self.frames}

    archive = _FakeBulkWarmupAdapter(
        {
            "BTC": _make_hourly_df([100.0 + i for i in range(6)], funding_rates=[0.0001] * 6),
            "ETH": _make_hourly_df([50.0 + i for i in range(6)], funding_rates=[0.0002] * 6),
        }
    )
    assert isinstance(archive, WarmupAdapterProtocol)

    captured_steps: list[tuple[int, dict[str, float]]] = []
    node_running, stop_ev = threading.Event(), threading.Event()

    def _drive_bars(actors: list[Any], _strats: list[Any], stop_flag: threading.Event) -> None:
        node_running.set()
        for step_h, btc_px, eth_px in ((10, 60_000.0, 3_000.0), (11, 60_500.0, 3_050.0)):
            ts = T0_NS + step_h * HOUR_NS
            actors[0].on_bar(_bar_ev(_BTC_1H_BT, ts, btc_px))
            actors[0].on_bar(_bar_ev(_ETH_1H_BT, ts, eth_px))
        assert stop_flag.wait(timeout=3.0)

    _patch_live_node(monkeypatch, on_run=_drive_bars)
    stopper = threading.Thread(
        target=lambda: stop_ev.set() if node_running.wait(timeout=2.0) else None, daemon=True
    )
    stopper.start()

    state_dir = tmp_path / "paper_runtime"
    strat1 = (
        nt.Strategy("paper_lifecycle")
        .use(nt.Hyperliquid(hip3=False), archive)
        .weights(model=_CountingPortfolioModel({"BTC": 0.5, "ETH": -0.5}), every="6h")
    )
    res1 = nt.paper(
        strat1,
        timeframe="1h",
        fee_model=MakerTakerFeeModel(Decimal("-0.0001"), Decimal("0.0005")),
        settle_funding=True,
        state_dir=state_dir,
        run_name="lifecycle-slug",
        hydrate_warmup=True,
        warmup_bars=6,
        stop_event=stop_ev,
        on_bar_step=lambda ts, closes: captured_steps.append((ts, dict(closes))),
    )
    stopper.join(timeout=2.0)

    assert res1.traded_symbols == ("BTC", "ETH")
    assert (res1.warmup_bars_loaded, res1.bars_received) == (12, 4)
    assert [c for _, c in captured_steps] == [
        {"BTC": 60_000.0, "ETH": 3_000.0},
        {"BTC": 60_500.0, "ETH": 3_050.0},
    ]
    assert res1.ledger_path == state_dir / LEDGER_FILENAME
    assert (state_dir / "strategy_state.json").is_file()
    assert (state_dir / "state.json").is_file()
    with LiveLedgerReader(state_dir / LEDGER_FILENAME) as rdr:
        meta = rdr.meta()
        assert meta is not None
        assert meta.run_name == "lifecycle-slug"
        assert meta.stopped_at_ns is not None

    # Restart restores strategy_state.json BEFORE warmup so stateful model does NOT double-step
    _patch_live_node(monkeypatch)
    model2 = _CountingPortfolioModel({"BTC": 0.0, "ETH": 0.0})
    strat2 = (
        nt.Strategy("paper_lifecycle")
        .use(nt.Hyperliquid(hip3=False), archive)
        .weights(model=model2, every="6h")
    )
    nt.paper(strat2, timeframe="1h", state_dir=state_dir, hydrate_warmup=True, warmup_bars=6)
    assert model2.bars_seen == 6

    # Locked state_dir rejects concurrent writer WITHOUT clobbering run.json
    locked_dir = tmp_path / "locked_run"
    with StateDirLock(locked_dir):
        _mark_started(locked_dir, "active-owner", 424242, target="owner.py")
        with pytest.raises(StateDirLockError):
            nt.paper(
                strat2, timeframe="1m", symbol="BTC", state_dir=locked_dir, run_name="intruder"
            )
        preserved = load_run_manifest(locked_dir)
        assert preserved is not None
        assert (preserved.name, preserved.pid) == ("active-owner", 424242)


def test_live_node_guards_builder_knobs_and_universe_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nt.live() enforces confirm_live, forwards LiveNodeBuilder knobs, and filters universe."""
    pure_hl = nt.Strategy("pure_hl").use(nt.Hyperliquid(hip3=False)).weights(close * 0.0)
    with pytest.raises(RuntimeError, match="confirm_live=True"):
        nt.live(pure_hl, timeframe="1m", symbol="BTC")

    live_log: list[tuple[str, Any]] = []
    _patch_live_node(monkeypatch, builder_log=live_log)
    live_dir = tmp_path / "live_knobs"
    live_res = nt.live(
        pure_hl,
        timeframe="1m",
        symbol="BTC",
        private_key="0x" + "44" * 32,
        confirm_live=True,
        hydrate_warmup=True,
        warmup_bars=10,
        state_dir=live_dir,
        stale_stream_recovery=True,
        max_retries=7,
        reconciliation=True,
        reconciliation_lookback_mins=15,
        cache_database_config=RedisCacheConfig(),
        exec_engine_config=LiveExecutionEngineConfig(reconciliation=False),
    )
    assert live_res.mode == "live"
    assert live_res.warmup_bars_loaded == 0
    assert "warmup_native_request_bars" in [
        json.loads(line)["event"]
        for line in (live_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    call_names = [name for name, _ in live_log]
    assert call_names.index("with_exec_engine_config") < call_names.index("with_reconciliation")
    assert "with_cache_database_factory" in call_names

    # Parameter validation & unsupported auxiliary sub-minute timeframe guards
    for runner_fn, extra_kw, bad_vals, match in (
        (cast("Any", nt.paper), {}, (0.0, -1.0, math.nan, math.inf, True), "max_seconds"),
        (cast("Any", nt.paper), {}, (0, -5, True), "timeout_connection_secs"),
        (cast("Any", nt.live), {"confirm_live": True}, (-1, True), "reconciliation_lookback_mins"),
    ):
        for val in bad_vals:
            with pytest.raises(ValueError, match=match):
                runner_fn(pure_hl, timeframe="1m", symbol="BTC", **extra_kw, **{match: val})

    multi_sub = (
        nt.Strategy("multi_sub")
        .use(nt.Hyperliquid(hip3=False))
        .long(enter=(close > 0.0) & (close.tf("15s") > 0.0))
        .size(qty=1.0)
    )
    with pytest.raises(nt.CompilationError, match="Unsupported auxiliary sub-minute"):
        nt.paper(multi_sub, timeframe="5s", symbol="BTC")

    # Universe exclusion (universe(exclude=...) + model.exclude_symbols) & discovery errors
    class _StaticUniverseHL(nt.Hyperliquid):
        def __init__(self, universe: Sequence[str] = (), *, error: Exception | None = None) -> None:
            super().__init__(hip3=False)
            self.universe, self.error = tuple(universe), error

        def fetch_perp_universe(
            self,
            *,
            exclude: Collection[str] = (),
            timeout: float = 6.0,
            transport: Any = None,
            client: Any = None,
        ) -> list[str]:
            del timeout, transport, client
            if self.error is not None:
                raise self.error
            return [s for s in self.universe if s not in set(exclude)]

    class _ExcludedModel(_CountingPortfolioModel):
        exclude_symbols: frozenset[str] = frozenset({"PAXG", "USDC"})

    _patch_live_node(monkeypatch)
    excl_res = nt.paper(
        nt.Strategy("excl_live")
        .use(_StaticUniverseHL(("BTC", "ETH", "PAXG", "PURR", "USDC", "SOL")))
        .universe(exclude=("PURR",))
        .weights(model=_ExcludedModel(), every="6h"),
        timeframe="1h",
    )
    assert excl_res.traded_symbols == ("BTC", "ETH", "SOL")
    assert excl_res.reference_symbols == ()

    for adapter, msg in (
        (_StaticUniverseHL(error=RuntimeError("api down")), "Failed to discover Hyperliquid"),
        (_StaticUniverseHL(()), "returned zero tradeable symbols"),
    ):
        with pytest.raises(nt.CompilationError, match=msg):
            nt.paper(
                nt.Strategy("pm_err")
                .use(adapter)
                .weights(model=_CountingPortfolioModel(), every="1h"),
                timeframe="1h",
            )


def test_bridge_on_start_ws_asset_ctxs_dex_filtering_premium_and_funding_cutoff(
    tmp_path: Path,
) -> None:
    """Bridge subscribes per plan, filters DEX mismatches, preserves premium, and settles :00."""
    t06 = 1_735_689_600_000_000_000  # 2025-01-01T00:00:00Z
    t07 = t06 + HOUR_NS

    live_positions: list[Any] = [SimpleNamespace(instrument_id=_BTC_IID, signed_qty=2.0)]
    dispatch_order: list[str] = []
    stop_calls: list[int] = []

    strat = (
        nt.Strategy("bridge_ws_funding")
        .long(
            enter=nt.all_of(
                nt.l1_depth_usd > 10.0,
                nt.buy_vol > 1.0,
                nt.oi > 0.0,
                nt.premium > -1.0,
                nt.mark_px > 0.0,
                nt.oracle_px > 0.0,
                nt.funding > -1.0,
            )
        )
        .size(qty=1.0)
    )
    compiled = strat.compile(
        instruments={"BTC": str(_BTC_IID), "xyz:XYZ100": str(_XYZ_IID)},
        timeframe="1h",
    )
    orig_set_aux = compiled.naughty_set_aux

    def _spy_set_aux(*args: Any, **kwargs: Any) -> Any:
        dispatch_order.append("naughty_set_aux")
        return orig_set_aux(*args, **kwargs)

    compiled.naughty_set_aux = _spy_set_aux  # type: ignore[method-assign]

    ledger_fsm = FundingLedgerFSM(initial_watermark_ns=t06 - HOUR_NS)
    state_file = tmp_path / "strategy_state.json"
    db_path = tmp_path / LEDGER_FILENAME
    events_path = tmp_path / "events.jsonl"

    with LiveLedger(db_path) as live_ledger:
        start_ledger_session(live_ledger, "bridge-ws", 10_000.0, t06, symbols=("BTC", "xyz:XYZ100"))

        bridge = _BridgeTestHarness()
        orig_pub = bridge.publish_data

        def _spy_pub(data_type: Any, data: Any) -> None:
            dispatch_order.append("publish_data")
            orig_pub(data_type, data)

        bridge.publish_data = _spy_pub  # type: ignore[method-assign]
        event_log = _JsonlEventLogger(events_path)
        bridge.configure_for_test(
            strategy_name="bridge_ws_funding",
            compiled_strategy=compiled,
            symbol_by_inst_id={_BTC_IID: "BTC", _XYZ_IID: "xyz:XYZ100"},
            hl_adapter=nt.Hyperliquid(hip3=True),
            event_logger=event_log,
            trader_id="NAUGHTY-BRIDGE",
            open_positions_fn=lambda: list(live_positions),
            clock_ts_ns=t06,
            funding_ledger=ledger_fsm,
            ledger=live_ledger,
            strategy_state_path=state_file,
            max_seconds=30.0,
            stop_callback=lambda: stop_calls.append(1),
        )

        bridge.on_start()
        sub_kinds = {kind for kind, _ in bridge.subscriptions}
        assert {"quotes", "trades", "mark_prices", "index_prices", "funding_rates", "data"} <= (
            sub_kinds
        )
        assert len(bridge.alerts) == 1
        alert_name, _, alert_cb = bridge.alerts[0]

        # HyperliquidOpenInterest routes into aux + triggers synchronous set_aux before publish_data
        dispatch_order.clear()
        bridge.on_data(
            HyperliquidOpenInterest(
                instrument_id=_BTC_IID,
                open_interest=Decimal("1234.5"),
                ts_event=t06 + 100,
                ts_init=t06 + 100,
            )
        )
        assert bridge.last_aux["BTC"]["oi"] == pytest.approx(1234.5)
        assert dispatch_order[:2] == ["naughty_set_aux", "publish_data"]

        # HyperliquidAllDexsAssetCtxs filters DEX mismatches and preserves exchange premium
        bridge.on_data(
            HyperliquidAllDexsAssetCtxs(
                entries=[
                    _ctx_entry(_BTC_IID, dex="xyz", oi_val="9999.0", prem="0.99"),
                    _ctx_entry(_XYZ_IID, dex="", oi_val="8888.0", prem="0.88"),
                    _ctx_entry(_BTC_IID, dex="", oi_val="2500.0", prem="0.0042"),
                    _ctx_entry(
                        _XYZ_IID,
                        dex="xyz",
                        oi_val="420.0",
                        mark="20050.0",
                        oracle="20000.0",
                        prem="0.0025",
                    ),
                ],
                ts_event=t06 + 200,
                ts_init=t06 + 200,
            )
        )
        assert bridge.last_aux["BTC"]["oi"] == pytest.approx(2500.0)
        assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0042)
        assert bridge.last_aux["xyz:XYZ100"]["oi"] == pytest.approx(420.0)

        # Unrelated quote tick must NOT overwrite authoritative exchange premium
        bridge.on_quote(_quote_ev(_BTC_IID, "50099.00", "50101.00", "3.0", "2.0", t06 + 300))
        assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0042)

        # Updating mark_px and oracle_px synthesizes fresh premium = (mark - oracle) / oracle
        bridge.on_index_price(_px_ev(_BTC_IID, "50000.00", t06 + 400))
        bridge.on_mark_price(_px_ev(_BTC_IID, "50500.00", t06 + 500))
        assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.01)
        assert (bridge.mark_updates, bridge.index_updates) == (1, 1)

        # :00 bar captures pre-rebalance qty=2.0 before rebalance changes live_positions to 0.5
        bridge.on_bar(_bar_ev(_BTC_1H_BT, t06, 50_500.0))
        live_positions[:] = [SimpleNamespace(instrument_id=_BTC_IID, signed_qty=0.5)]

        # Delayed funding rate settles against pre-rebalance snapshot qty=2.0 and writes checkpoint
        bridge.on_funding_rate(
            SimpleNamespace(instrument_id=_BTC_IID, rate=Decimal("0.001"), ts_event=t06 + 10_000)
        )
        assert bridge.funding_updates == 1
        assert ledger_fsm.cumulative_funding == pytest.approx(-2.0 * 50_500.0 * 0.001)
        assert bridge.checkpoints_written >= 1
        assert state_file.is_file()

        # Alert callback triggers stop_callback; on_stop cancels timers and logs session_stop
        bridge.on_bar(_bar_ev(_BTC_1H_BT, t07, 50_600.0))
        alert_cb(None)
        assert len(stop_calls) == 1
        bridge._max_seconds_alert_name = alert_name
        bridge.on_stop()
        event_log.close()

    assert alert_name in bridge.canceled_timers
    logged_events = [
        json.loads(line)["event"] for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert {"session_start", "funding_settlement", "session_stop"} <= set(logged_events)
    with LiveLedgerReader(db_path) as rdr:
        assert rdr.query_report().summary.funding_count == 1


def test_bridge_quote_trade_htf_flow_liquidation_bucketing_and_nonfinite_filter(
    tmp_path: Path,
) -> None:
    """Bridge buckets base/HTF trades & liquidations causally, resets per bar, and drops NaN/inf."""
    base_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")
    htf_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-5-MINUTE-LAST-EXTERNAL")
    strat = (
        nt.Strategy("bridge_flow_liq")
        .long(
            enter=nt.all_of(
                nt.buy_vol > 0.0,
                nt.buy_vol.tf("5m") > 0.0,
                nt.liq_buy_usd >= 0.0,
                nt.liq_buy_usd.tf("5m") >= 0.0,
                nt.spread >= 0.0,
            )
        )
        .size(qty=1.0)
    )
    compiled = strat.compile(
        instruments={"BTC": str(_BTC_IID), "ETH": str(_ETH_IID)},
        timeframe="1m",
    )

    queued_liqs: list[LiquidationTick] = []
    fake_ox = SimpleNamespace(
        build_liquidation_stream=lambda _coins, **_kw: _DrainableStream(queued_liqs),
    )

    t0 = T0_NS
    db_path = tmp_path / LEDGER_FILENAME
    with LiveLedger(db_path) as live_ledger:
        start_ledger_session(
            live_ledger, "flow-liq", 10_000.0, t0, symbols=("BTC", "ETH"), timeframe="1m"
        )
        upsert_open_position(live_ledger, "P-BTC", "BTC", 1.0, 100.0, 0.0, 0.0, t0, t0)
        upsert_open_position(live_ledger, "P-ETH", "ETH", 1.0, 50.0, 0.0, 0.0, t0, t0)

        bridge = _BridgeTestHarness().configure_for_test(
            strategy_name="bridge_flow_liq",
            compiled_strategy=compiled,
            symbol_by_inst_id={_BTC_IID: "BTC", _ETH_IID: "ETH"},
            ox_adapter=cast("Any", fake_ox),
            trader_id="NAUGHTY-FLOW",
            timeframe="1m",
            clock_ts_ns=t0,
            ledger=live_ledger,
        )
        bridge.on_start()

        # Non-finite and bool aux payloads are filtered cleanly without poisoning last_aux
        bridge._emit_aux(
            "BTC", {"spread": math.nan, "buy_vol": math.inf, "flag": cast("Any", True)}
        )
        assert "BTC" not in bridge.last_aux

        # Quote tick updates spread, bid_sz, ask_sz, l1_depth_usd
        bridge.on_quote(_quote_ev(_BTC_IID, "100.00", "100.50", "4.0", "6.0", t0 + 10_000_000))
        assert bridge.quotes_received == 1
        assert bridge.last_aux["BTC"]["spread"] == pytest.approx(0.5)
        assert bridge.last_aux["BTC"]["l1_depth_usd"] == pytest.approx(10.0 * 100.25)

        # Trade ticks bucket into both 1m base and 5m HTF flow buckets
        for dt_ns, side, sz in (
            (10 * _NS_PER_SEC, AggressorSide.BUY, "2.5"),
            (20 * _NS_PER_SEC, AggressorSide.SELL, "1.0"),
            (70 * _NS_PER_SEC, AggressorSide.BUY, "3.0"),
        ):
            bridge.on_trade(
                SimpleNamespace(
                    instrument_id=_BTC_IID,
                    price=Price.from_str("101.00"),
                    size=Quantity.from_str(sz),
                    aggressor_side=side,
                    ts_event=t0 + dt_ns,
                )
            )
        assert bridge.trades_received == 3

        # Liquidation ticks bucket causally per bar and reset on bar close
        queued_liqs.extend(
            [
                LiquidationTick(
                    (t0 + 15 * _NS_PER_SEC) // 1_000_000, "BTC", LiquidationSide.SHORT, 400.0
                ),
                LiquidationTick(
                    (t0 + 25 * _NS_PER_SEC) // 1_000_000, "BTC", LiquidationSide.LONG, 150.0
                ),
            ]
        )
        bridge.on_bar(_bar_ev(base_bt, t0 + MIN_NS, 101.0))
        assert bridge.liquidations_received == 2
        assert bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(2.5)
        assert bridge.last_aux["BTC"]["sell_vol"] == pytest.approx(1.0)
        assert bridge.last_aux["BTC"]["liq_buy_usd"] == pytest.approx(400.0)
        assert bridge.last_aux["BTC"]["liq_sell_usd"] == pytest.approx(150.0)

        bridge.on_bar(_bar_ev(base_bt, t0 + 2 * MIN_NS, 102.0))
        assert bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(3.0)
        assert bridge.last_aux["BTC"]["liq_buy_usd"] == pytest.approx(0.0)
        assert bridge.last_aux["BTC"]["liq_sell_usd"] == pytest.approx(0.0)

        # 5m HTF bar dispatches cumulative 5m flow & liquidation buckets via _handle_htf_bar
        bridge.published.clear()
        bridge.on_bar(_bar_ev(htf_bt, t0 + 5 * MIN_NS, 102.5))
        htf_updates = [
            data.data
            for _, data in bridge.published
            if isinstance(data, CustomData)
            and isinstance(data.data, AuxStreamUpdate)
            and data.data.timeframe == "5m"
        ]
        assert any(u.values.get("buy_vol") == pytest.approx(5.5) for u in htf_updates)
        assert any(u.values.get("liq_buy_usd") == pytest.approx(400.0) for u in htf_updates)

        # Multi-symbol MTM marks flush without starving the second symbol
        for iid, price_str in ((_BTC_IID, "110.00"), (_ETH_IID, "60.00")):
            bridge._last_mark_sync_mono = 0.0
            bridge.on_mark_price(_px_ev(iid, price_str, t0 + 6 * MIN_NS))
        bridge.on_stop()

    with LiveLedgerReader(db_path) as rdr:
        by_sym = {p.symbol: p.mark_px for p in rdr.query_report().positions}
        assert by_sym == pytest.approx({"BTC": 110.0, "ETH": 60.0})


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_bridge_custom_aux_poller_tradfi_routing_coalescing_and_redaction(
    tmp_path: Path,
) -> None:
    """Poll loop coalesces custom aux, routes TradFi ref bars, isolates errors, redacts secrets."""
    buf = _CoalescingPollBuffer(max_ref_bars=2)
    buf.put(_PollQueueItem(_PollPayloadKind.AUX, "BTC", 100, aux_values={"a": 1.0, "b": 2.0}))
    buf.put(_PollQueueItem(_PollPayloadKind.AUX, "BTC", 200, aux_values={"b": 3.0, "c": 4.0}))
    for idx in range(4):
        buf.put(_PollQueueItem(_PollPayloadKind.REF_BAR, "^VIX", 100 + idx, close=20.0 + idx))
    assert len(buf) == 3
    drained = buf.drain()
    aux_items = [it for it in drained if it.kind is _PollPayloadKind.AUX]
    ref_items = [it for it in drained if it.kind is _PollPayloadKind.REF_BAR]
    assert len(aux_items) == 1
    assert aux_items[0].ts_event == 200
    assert aux_items[0].aux_values == {"a": 1.0, "b": 3.0, "c": 4.0}
    assert [it.close for it in ref_items] == [22.0, 23.0]

    # Invalid poller interval is rejected
    with pytest.raises(ValueError, match="live_poll_interval_secs"):
        _BridgeTestHarness().configure_for_test(
            strategy_name="bad_iv",
            custom_aux_pollers=(_StubAuxPoller("bad_poller", "vwap_breadth_pct", interval=0.0),),
            required_streams=frozenset({"vwap_breadth_pct"}),
        )

    # Live poller thread runs HL ctx + YahooTradFi ref bar + custom aux + failing secret poller
    poll_done, err_done = threading.Event(), threading.Event()

    def _good_poll() -> Mapping[str, Mapping[str, float]]:
        poll_done.set()
        return {"BTC": {"vwap_breadth_pct": 64.5}}

    def _fail_poll() -> Mapping[str, Mapping[str, float]]:
        err_done.set()
        raise RuntimeError("boom bearer oxa_topsecret_99999999 api_key=my_raw_secret")

    day_ts = int(datetime(2026, 7, 15, 14, 0, tzinfo=UTC).timestamp())
    quote_row = {"open": [18.0], "high": [19.0], "low": [17.5], "close": [18.5], "volume": [0.0]}
    ok_chart = {
        "chart": {"result": [{"timestamp": [day_ts], "indicators": {"quote": [quote_row]}}]}
    }
    yahoo_ad = nt.YahooTradFi(
        ["^VIX"],
        interval="1d",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=ok_chart)),
        sleeper=lambda _s: None,
    )
    hl_ctx = {
        "dayNtlVlm": "1000000",
        "midPx": "100.0",
        "markPx": "100.0",
        "oraclePx": "100.0",
        "openInterest": "777.0",
        "impactPxs": ["99.9", "100.1"],
    }
    hl_transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, json=[{"universe": [{"name": "BTC"}]}, [hl_ctx]])
    )
    ref_strat = (
        nt.Strategy("poll_bridge")
        .long(
            enter=(nt.stream("vwap_breadth_pct") > 50.0)
            & (nt.stream("pos_long_entry") > 0.0)
            & (close.on("^VIX") > 10.0)
        )
        .size(qty=1.0)
    )
    compiled = ref_strat.compile(
        instruments={"BTC": str(_BTC_IID), "^VIX": "VIX.TRADFI"},
        timeframe="1h",
        reference_only=("^VIX",),
    )

    events_path = tmp_path / "poller_events.jsonl"
    event_log = _JsonlEventLogger(events_path)
    bridge = _BridgeTestHarness().configure_for_test(
        strategy_name="poll_bridge",
        compiled_strategy=compiled,
        hl_adapter=nt.Hyperliquid(hip3=False, transport=hl_transport, sleeper=lambda _s: None),
        tradfi_adapters=(yahoo_ad,),
        event_logger=event_log,
        trader_id="NAUGHTY-POLL",
        clock_ts_ns=T0_NS,
        reference_symbols=("^VIX",),
        subscription_plan=LiveSubscriptionPlan(
            funding_rates=False, poll_asset_ctxs=True, poll_tradfi=True, poll_custom_aux=True
        ),
        custom_aux_pollers=(
            _StubAuxPoller("good_custom", "vwap_breadth_pct", poll_fn=_good_poll),
            _StubAuxPoller(
                "failing_custom",
                "pos_long_entry",
                poll_fn=_fail_poll,
                api_key="oxa_topsecret_99999999",
            ),
        ),
    )
    bridge.on_start()
    try:
        assert poll_done.wait(timeout=2.0)
        assert err_done.wait(timeout=2.0)
        assert wait_until(lambda: len(bridge._poll_queue) >= 2, timeout=2.0)
        bridge.on_bar(_bar_ev(_BTC_1H_BT, T0_NS + HOUR_NS, 101.0))
    finally:
        bridge.on_stop()
        yahoo_ad.close()
        event_log.close()

    assert bridge.last_aux["BTC"]["vwap_breadth_pct"] == pytest.approx(64.5)
    assert bridge.last_aux["BTC"]["oi"] == pytest.approx(777.0)
    assert bridge.last_prices["^VIX"] == pytest.approx(18.5)
    raw_events = events_path.read_text(encoding="utf-8")
    assert "oxa_topsecret_99999999" not in raw_events
    assert "my_raw_secret" not in raw_events
    assert "<redacted>" in raw_events


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_bridge_subminute_synth_drain_cache_error_and_partial_start_cleanup(
    tmp_path: Path,
) -> None:
    """Bridge drains 5s synthesized bars, preserves funding watermark on cache error, cleans up."""
    btc_inst = make_hl_instrument("BTC")
    btc_5s_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-5-SECOND-LAST-EXTERNAL")
    t0 = T0_NS

    strat = nt.Strategy("synth_5s").long(enter=(close > 100.0) & (nt.buy_vol > 0.0)).size(qty=1.0)
    compiled = strat.compile(instruments={"BTC": str(_BTC_IID)}, timeframe="5s")
    received_bars: list[Any] = []
    cast("Any", compiled).on_bar = received_bars.append

    sbar = SynthesizedBar(
        coin="BTC",
        ts_event=t0 + 5 * _NS_PER_SEC,
        open=100.0,
        high=105.0,
        low=99.0,
        close=104.0,
        volume=6.0,
        quote_vol=610.0,
        buy_vol=400.0,
        sell_vol=210.0,
        trade_count=3,
    )
    fake_stream = _DrainableStream([sbar])
    bridge = _BridgeTestHarness().configure_for_test(
        strategy_name="synth_5s",
        compiled_strategy=compiled,
        trader_id="NAUGHTY-SYNTH",
        timeframe="5s",
        instruments={_BTC_IID: btc_inst},
        clock_ts_ns=t0,
        sub_minute_bar_types={"BTC": btc_5s_bt},
        trade_bar_stream_factory=lambda _coins, **_kw: fake_stream,
    )
    bridge.on_start()
    assert fake_stream.started == 1
    assert len(bridge.timers) == 1

    assert bridge.drain_synthesized_bars() == 1
    assert len(received_bars) == 1
    assert float(received_bars[0].close.as_double()) == pytest.approx(104.0)
    assert bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(400.0)
    assert bridge.last_aux["BTC"]["quote_vol"] == pytest.approx(610.0)
    assert bridge.drain_synthesized_bars() == 0
    bridge.on_stop()
    assert fake_stream.stopped == 1

    # Cache error on positions_open() must NOT advance funding watermark
    def _boom_positions() -> list[Any]:
        raise RuntimeError("cache unavailable")

    ledger_fsm = FundingLedgerFSM(initial_watermark_ns=t0 - HOUR_NS)
    err_bridge = _BridgeTestHarness().configure_for_test(
        strategy_name="cache_err",
        open_positions_fn=_boom_positions,
        clock_ts_ns=t0,
        funding_ledger=ledger_fsm,
    )
    err_bridge.on_bar(_bar_ev(_BTC_1H_BT, t0, 100.0))
    assert ledger_fsm.state.watermark_ns == t0 - HOUR_NS

    # Partial on_start failure cleans up already-started poller thread via shutdown("start_failure")
    class _FailingOx:
        def build_liquidation_stream(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("liq stream init failed")

    fail_bridge = _BridgeTestHarness().configure_for_test(
        strategy_name="partial_start",
        ox_adapter=cast("Any", _FailingOx()),
        event_logger=_JsonlEventLogger(tmp_path / "fail_events.jsonl"),
        clock_ts_ns=t0,
        subscription_plan=LiveSubscriptionPlan(
            funding_rates=False, liquidations=True, poll_custom_aux=True
        ),
        custom_aux_pollers=(_StubAuxPoller("slow", "vwap_breadth_pct", interval=30.0),),
        required_streams=frozenset({"vwap_breadth_pct", "liq_buy_usd"}),
    )
    with pytest.raises(RuntimeError, match="liq stream init failed"):
        fail_bridge.on_start()
    assert fail_bridge._shutdown_done is True
    assert fail_bridge._poller_thread is not None
    assert not fail_bridge._poller_thread.is_alive()


def test_live_warmup_request_bars_historical_hydration_and_strategy_on_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NaughtyStrategy requests warmup bars, hydrates history, and unwraps AuxStreamUpdate."""
    btc_inst = make_hl_instrument("BTC")

    class _HistModel(_CountingPortfolioModel):
        history_window: int = 2

        def __init__(self) -> None:
            super().__init__({"BTC": 0.25})
            self.seen_timestamps: list[int] = []

        def on_bar(self, ts_event: int, bars: Any, aux: Any) -> None:
            super().on_bar(ts_event, bars, aux)
            self.seen_timestamps.append(int(ts_event))

    model = _HistModel()
    strat = (
        nt.Strategy("live_hist_warmup")
        .use(nt.Hyperliquid(hip3=False))
        .weights(model=model, every="1h")
        .watch(fund=nt.funding)
    )

    requested: list[tuple[BarType, datetime | None, int | None]] = []
    subscribed: list[BarType] = []
    bars = make_bars_from_closes(
        btc_inst, [100.0, 102.0, 104.0, 106.0], start_ns=T0_NS, step_ns=HOUR_NS
    )

    def _drive_live_warmup(_actors: list[Any], strategies: list[Any], _f: threading.Event) -> None:
        compiled = strategies[0]
        compiled._detect_live_clock = lambda: True
        compiled.request_bars = lambda bt, *, start=None, limit=None, **_kw: requested.append(
            (bt, start, limit)
        )
        compiled.subscribe_bars = subscribed.append
        compiled._reconcile_open_state = lambda: None
        compiled.on_start()

        compiled.on_data(AuxStreamUpdate(symbol="BTC", ts_event=T0_NS, values={"funding": 0.0003}))
        compiled.on_data(
            CustomData(
                AUX_STREAM_DATA_TYPE,
                AuxStreamUpdate(symbol="BTC", ts_event=T0_NS + HOUR_NS, values={"funding": 0.0005}),
            )
        )

        compiled.on_historical_bars([bars[2], bars[0], bars[3], bars[1], bars[1]])
        assert len(compiled._bar_history["BTC"]) == 2

    _patch_live_node(monkeypatch, on_run=_drive_live_warmup)
    nt.live(
        strat,
        timeframe="1h",
        symbol="BTC",
        private_key="0x" + "55" * 32,
        confirm_live=True,
        hydrate_warmup=True,
    )

    assert len(requested) == 1
    req_bt, req_start, req_limit = requested[0]
    assert req_bt == _BTC_1H_BT
    assert isinstance(req_start, datetime)
    assert req_start.tzinfo is UTC
    assert req_limit is not None
    assert req_limit >= 10
    assert subscribed == [_BTC_1H_BT]
    assert model.bars_seen == 4
    assert model.seen_timestamps == sorted(int(b.ts_event) for b in bars)


def test_jsonl_event_logger_close_safety_and_warning_forwarding(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """_JsonlEventLogger writes JSONL, never reopens after close(), and forwards warnings."""
    log_path = tmp_path / "events.jsonl"
    with caplog.at_level("WARNING", logger="naughty.live.state"):
        with _JsonlEventLogger(log_path) as ev_log:
            ev_log.log("first_event", count=1)
            ev_log.log("poll_warning", source="test_src", error="transient")
            ev_log.log("instrument_missing", instrument_id=str(_BTC_IID))
        assert ev_log.closed is True
        ev_log.close()  # idempotent
        ev_log.log("after_close_ignored", count=2)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(ln)["event"] for ln in lines] == [
        "first_event",
        "poll_warning",
        "instrument_missing",
    ]
    warn_msgs = [rec.message for rec in caplog.records]
    assert any("live[poll_warning]" in m for m in warn_msgs)
    assert any("live[instrument_missing]" in m for m in warn_msgs)


def test_tradfi_reference_bar_hydration_and_idempotency() -> None:
    """Cross-venue TradFi reference bars hydrate cleanly and deduplicate repeated timestamps."""
    vix_ratio, nq_ema_1h = close["^VIX"] / close["^VXN"], close["NQ=F"].ema(5).tf("1h")
    insts = {
        "xyz:XYZ100": str(_XYZ_IID),
        "^VIX": "VIX.TRADFI",
        "^VXN": "VXN.TRADFI",
        "NQ=F": "NQF.TRADFI",
    }
    compiled = (
        nt.Strategy("tradfi_ref_hydration")
        .long(enter=nt.all_of(vix_ratio <= 0.78, close["NQ=F"].tf("1h") > nq_ema_1h))
        .size(qty=1.0)
        .watch(vix_ratio=vix_ratio, nq_ema_1h=nq_ema_1h)
        .compile(instruments=insts, timeframe="3m", reference_only=("^VIX", "^VXN", "NQ=F"))
    )
    day_ts = pl.Series("ts_event", [T0_NS + (i + 1) * 24 * HOUR_NS for i in range(3)])
    vix_df = _make_hourly_df([19.0, 18.5, 18.0]).with_columns(day_ts)
    vxn_df = _make_hourly_df([25.0, 24.5, 24.0]).with_columns(day_ts)
    nq_df = _make_hourly_df([20_000.0, 20_010.0, 20_020.0, 20_030.0, 20_040.0])
    assert compiled.naughty_hydrate_warmup_frame("^VIX", vix_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("^VXN", vxn_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("NQ=F", nq_df, base_timeframe="1h") == 5

    ts_5 = int(nq_df["ts_event"][-1])
    bar: dict[str, Any] = {
        "open": 20_040.0,
        "high": 20_110.0,
        "low": 20_035.0,
        "close": 20_100.0,
        "volume": 120.0,
        "timeframe": "1h",
    }
    assert compiled.naughty_update_reference_bar("NQ=F", ts_event=ts_5, **bar) is False
    assert compiled.naughty_update_reference_bar("NQ=F", ts_event=ts_5 + HOUR_NS, **bar) is True
    assert compiled.naughty_update_reference_bar("NQ=F", ts_event=ts_5 + HOUR_NS, **bar) is False


# ---------------------------------------------------------------------------
# 4. Signal Feed (TradeGwSignalFeed) Protocol, Auth, Backpressure & Wiring
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_signal_feed_config_validation_import_token_and_publish_isolation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Import tokens never leak auth secrets; publish normalizes -0.0 and isolates snapshots."""
    with nt.TradeGwSignalFeed(
        strategy="My Strat",
        port=0,
        target_mode="equity_pct",
        auth_token="sup3r-secret",
        advertise_url="ws://host.docker.internal:8765",
        disconnect_flatten_after_ms=30_000,
        exec_style="chase_limit",
    ) as feed:
        token = feed.import_token()
        printed = capsys.readouterr().out.strip().splitlines()
        assert [line for line in printed if line.startswith("naughty-import:")] == [token]
        assert any("routed by trade-gw" in line for line in printed)
        decoded = _decode_import_token(token)
        assert decoded["version"] == 1
        assert "sup3r-secret" not in json.dumps(decoded)
        assert decoded["config"] == {
            "url": "ws://host.docker.internal:8765",
            "auth_mode": "bearer",
            "disconnect_flatten_after_ms": 30_000,
        }
        assert decoded["mapping"]["target_mode"] == "equity_pct"
        assert decoded["mapping"]["policy"] == {"exec_style": "chase_limit"}
        first_url = feed.url
        feed.start()  # idempotent
        assert feed.url == first_url
    assert not feed.is_running
    feed.stop()  # idempotent

    for host, expected in (
        ("0.0.0.0", "ws://127.0.0.1:8765"),
        ("::", "ws://[::1]:8765"),
        ("2001:db8::1", "ws://[2001:db8::1]:8765"),
    ):
        assert nt.TradeGwSignalFeed(host=host, port=8765).url == expected

    mapper = nt.TradeGwSignalFeed(
        strategy="mapper",
        symbol_map={"BTC": "BTCUSDT"},
        target_mode="equity_pct",
        account="hl-main",
        max_notional_usd=5_000.0,
    )
    msg = mapper.publish("BTC", Decimal("-0.0"), reference_price=Decimal("50000.5"), ts_ns=1)
    assert msg["symbol"] == "BTCUSDT"
    assert msg["reference_price"] == 50_000.5
    assert msg["target_value"] == 0.0
    assert math.copysign(1.0, msg["target_value"]) == 1.0
    snap = mapper.latest()
    snap["BTCUSDT"]["target_value"] = 999.0
    assert mapper.latest()["BTCUSDT"]["target_value"] == 0.0

    clean = nt.TradeGwSignalFeed(strategy="val")
    for sym, val, kw, exc_t in (
        ("BTC", float("nan"), {}, ValueError),
        ("BTC", True, {}, TypeError),
        ("", 0.0, {}, ValueError),
        ("BTC", 0.0, {"reference_price": 0.0}, ValueError),
        ("BTC", 0.0, {"ts_ns": 10**30}, ValueError),
    ):
        with pytest.raises(exc_t):
            clean.publish(sym, cast("Any", val), **cast("Any", kw))
    assert clean.published_count == 0
    assert clean.latest() == {}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = nt.TradeGwSignalFeed(
            host="127.0.0.1", port=int(sock.getsockname()[1]), announce=False
        )
        with pytest.raises(RuntimeError, match="failed to start"):
            busy.start()
        assert not busy.is_running


@pytest.mark.asyncio
@pytest.mark.usefixtures("_collect_pyo3_before_threads")
async def test_signal_feed_ws_replay_concurrency_auth_backpressure_and_fanout() -> None:
    """WS feed enforces monotonic replay, concurrent safety, bearer auth, and bounded queues."""
    # 1. Monotonic snapshot replay + live updates + reconnect ordering
    with nt.TradeGwSignalFeed(strategy="btc_eth", port=0, account="hl-main", announce=False) as f:
        f.publish("BTC", 0.5, reference_price=100.0, ts_ns=_NS_PER_SEC)
        f.publish("ETH", -1.0, reference_price=20.0, ts_ns=2 * _NS_PER_SEC)
        f.publish("BTC", -0.25, reference_price=105.0, ts_ns=3 * _NS_PER_SEC)
        async with connect(f.url, open_timeout=5) as ws1:
            hello = await _recv_json(ws1)
            assert hello["type"] == "hello"
            assert hello["symbols"] == ["BTC", "ETH"]
            s1, s2 = await _recv_json(ws1), await _recv_json(ws1)
            assert [(s1["symbol"], s1["source_seq"]), (s2["symbol"], s2["source_seq"])] == [
                ("ETH", 2),
                ("BTC", 3),
            ]
            f.publish("ETH", 0.75, ts_ns=4 * _NS_PER_SEC)
            upd = await _recv_json(ws1)
            assert (upd["symbol"], upd["source_seq"], upd["target_value"]) == ("ETH", 4, 0.75)
        async with connect(f.url, open_timeout=5) as ws2:
            await _recv_json(ws2)
            r1, r2 = await _recv_json(ws2), await _recv_json(ws2)
            assert [(r1["symbol"], r1["source_seq"]), (r2["symbol"], r2["source_seq"])] == [
                ("BTC", 3),
                ("ETH", 4),
            ]

    # 2. Concurrent connect + publish overlaps snapshot & live updates without dup/regression
    with nt.TradeGwSignalFeed(strategy="concurrent", port=0, announce=False) as cfeed:
        for seed in range(1, 6):
            cfeed.publish("BTC" if seed % 2 else "ETH", float(seed), ts_ns=seed)
        total = 45
        client_connected = threading.Event()

        def _pub() -> None:
            assert client_connected.wait(timeout=3.0)
            for idx in range(6, total + 1):
                cfeed.publish("BTC" if idx % 2 else "ETH", float(idx), ts_ns=idx)
                time.sleep(0.0005)

        pub_t = threading.Thread(target=_pub, daemon=True)
        pub_t.start()
        seqs: list[int] = []
        async with connect(cfeed.url, open_timeout=5) as ws:
            await _recv_json(ws)
            client_connected.set()
            while not seqs or seqs[-1] < total:
                seqs.append(int((await _recv_json(ws))["source_seq"]))
        pub_t.join(timeout=3.0)
        assert len(seqs) > 2
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))
        assert seqs[-1] == total

    # 3. Bearer auth hardening
    with nt.TradeGwSignalFeed(port=0, auth_token="s3cret", announce=False) as afeed:
        for bad_hdr in (
            None,
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Basic s3cret"},
            [("Authorization", "Bearer s3cret"), ("Authorization", "Bearer s3cret")],
        ):
            with pytest.raises(InvalidStatus) as excinfo:
                async with connect(afeed.url, open_timeout=5, additional_headers=bad_hdr):
                    pass
            assert excinfo.value.response.status_code == 401
            assert excinfo.value.response.headers.get("WWW-Authenticate") == "Bearer"
        async with connect(
            afeed.url, open_timeout=5, additional_headers={"Authorization": "bearer s3cret"}
        ) as ws:
            assert (await _recv_json(ws))["type"] == "hello"

    # 4. Bounded queue deterministically drops oldest when client send stalls
    first_send_paused, release_send = threading.Event(), threading.Event()

    class _GatedSendFeed(nt.TradeGwSignalFeed):
        async def _send_loop(self, connection: Any, queue: Any) -> None:
            orig_send = connection.send
            sent_targets = 0

            async def _gated_send(payload: str) -> None:
                nonlocal sent_targets
                if '"type":"target"' in payload:
                    sent_targets += 1
                    if sent_targets == 1:
                        first_send_paused.set()
                        await asyncio.to_thread(release_send.wait, 3.0)
                await orig_send(payload)

            connection.send = _gated_send
            await super()._send_loop(connection, queue)

    with _GatedSendFeed(port=0, max_queue=2, announce=False) as qfeed:
        async with connect(qfeed.url, open_timeout=5) as ws1:
            await _recv_json(ws1)
            qfeed.publish("BTC", 1.0, ts_ns=1)
            assert await asyncio.to_thread(first_send_paused.wait, 3.0)
            for idx in range(2, 11):
                qfeed.publish("BTC", float(idx), ts_ns=idx)
            assert qfeed._loop is not None
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), qfeed._loop)
            )
            release_send.set()
            got: list[int] = []
            while not got or got[-1] < 10:
                got.append(int((await _recv_json(ws1))["source_seq"]))
            assert got == [1, 9, 10]

    # 5. Multi-client fanout + active stop disconnects clients cleanly
    with nt.TradeGwSignalFeed(port=0, announce=False) as ffeed:
        async with (
            connect(ffeed.url, open_timeout=5) as ws1,
            connect(ffeed.url, open_timeout=5) as ws2,
        ):
            await _recv_json(ws1)
            await _recv_json(ws2)
            assert ffeed.client_count == 2
            await ws1.send('{"type":"noop"}')
            ffeed.publish("BTC", 1.25, ts_ns=10)
            assert (await _recv_json(ws1))["target_value"] == 1.25
            assert (await _recv_json(ws2))["target_value"] == 1.25
            await ws1.close()
            await async_wait_until(lambda: ffeed.client_count == 1)
            await asyncio.to_thread(ffeed.stop)
            assert not ffeed.is_running
            assert ffeed.client_count == 0
            with pytest.raises(ConnectionClosed):
                await _recv_json(ws2)


@pytest.mark.usefixtures("_collect_pyo3_before_threads")
def test_signal_feed_zero_bar_lag_heartbeat_and_paper_ownership(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """nt.paper() wires zero-lag callbacks + bar heartbeats with sanitization and isolation."""
    inst = make_hl_instrument("BTC")
    bars = make_bars_from_closes(
        inst, [100.0, 110.0, 120.0, 90.0], start_ns=T0_NS, step_ns=HOUR_NS, volume=10_000.0
    )
    weight = nt.when(close >= 120.0, 0.5).otherwise(nt.when(close >= 110.0, 0.2).otherwise(0.0))
    feed = _RecordingFeed()
    hb_steps: list[tuple[int, dict[str, float]]] = []

    def _run_real(actors: list[Any], strategies: list[Any], _f: threading.Event) -> None:
        def _drive_heartbeats(_engine: Any) -> None:
            actors[0].on_bar(_bar_ev(_BTC_1H_BT, T0_NS + 5 * HOUR_NS, 95.0))
            actors[0].last_prices["BTC"] = math.nan
            actors[0].on_bar(_bar_ev(_BTC_1H_BT, T0_NS + 6 * HOUR_NS, math.nan))

        run_engine(
            strategies[0],
            instruments=[inst],
            bars=bars,
            capital=100_000.0,
            base_currency_code="USDC",
            after_run=_drive_heartbeats,
        )

    _patch_live_node(monkeypatch, on_run=_run_real)
    res = nt.paper(
        nt.Strategy("zero_lag").weights(weight, every="1h"),
        timeframe="1h",
        instruments={"BTC": str(inst.id)},
        signal_feed=feed,
        on_bar_step=lambda ts, closes: hb_steps.append((ts, dict(closes))),
    )
    assert res.signal_feed_url == feed.url
    assert not feed.is_running
    assert (feed.started, feed.stopped) == (1, 1)
    assert len(feed.calls) == 5

    (t_open, p_open, ts_open), (t_chg, p_chg, ts_chg), (t_close, _, ts_close) = feed.calls[:3]
    assert ts_open == T0_NS + 2 * HOUR_NS
    assert t_open["BTC"] > 0.0
    assert p_open == {"BTC": 110.0}
    assert ts_chg == T0_NS + 3 * HOUR_NS
    assert t_chg["BTC"] > t_open["BTC"]
    assert p_chg == {"BTC": 120.0}
    assert ts_close == T0_NS + 4 * HOUR_NS
    assert t_close["BTC"] == 0.0
    assert math.copysign(1.0, t_close["BTC"]) == 1.0

    (hb1_t, hb1_p, hb1_ts), (hb2_t, hb2_p, hb2_ts) = feed.calls[3:]
    assert (hb1_ts, hb1_t, hb1_p) == (T0_NS + 5 * HOUR_NS, {"BTC": 0.0}, {"BTC": 95.0})
    assert (hb2_ts, hb2_t, hb2_p) == (T0_NS + 6 * HOUR_NS, {"BTC": 0.0}, {})
    assert len(hb_steps) == 2

    # Heartbeat publish failure is isolated without crashing bar-step callbacks
    iso_steps: list[int] = []
    _patch_live_node(
        monkeypatch,
        on_run=lambda actors, _s, _f: actors[0].on_bar(_bar_ev(_BTC_1H_BT, T0_NS + HOUR_NS, 100.0)),
    )
    with caplog.at_level("WARNING", logger="naughty.live.node"):
        nt.paper(
            nt.Strategy("hb_fail").weights(close * 0.0),
            timeframe="1h",
            instruments={"BTC": str(inst.id)},
            signal_feed=_RecordingFeed(),
            on_bar_step=lambda ts, _c: iso_steps.append(ts),
        )
    assert iso_steps == [T0_NS + HOUR_NS]
    assert any("signal_feed bar heartbeat publish failed" in rec.message for rec in caplog.records)

    # Paper ownership: non-qty rejected, caller-started stays running, auto-started stops on error
    strat, insts = nt.Strategy("sf_own").weights(close * 0.0), {"BTC": str(_BTC_IID)}
    for bad_mode in ("equity_pct", "notional_usd"):
        bad_feed = nt.TradeGwSignalFeed(port=0, target_mode=cast("Any", bad_mode), announce=False)
        with pytest.raises(ValueError, match="target_mode"):
            nt.paper(strat, instruments=insts, signal_feed=bad_feed)

    _patch_live_node(monkeypatch)
    caller_feed = _RecordingFeed()
    caller_feed.start()
    nt.paper(strat, instruments=insts, signal_feed=caller_feed)
    assert caller_feed.is_running
    assert (caller_feed.started, caller_feed.stopped) == (1, 0)

    def _boom(_a: list[Any], _s: list[Any], _f: threading.Event) -> None:
        raise RuntimeError("node boom")

    _patch_live_node(monkeypatch, on_run=_boom)
    auto_feed = _RecordingFeed()
    with pytest.raises(RuntimeError, match="node boom"):
        nt.paper(strat, instruments=insts, signal_feed=auto_feed)
    assert not auto_feed.is_running
    assert (auto_feed.started, auto_feed.stopped) == (1, 1)

    _patch_live_node(monkeypatch)
    sf_res = nt.signal_feed(strat, port=0, announce=False, instruments=insts, timeframe="1h")
    assert sf_res.signal_feed_url is not None
    assert sf_res.signal_feed_url.startswith("ws://")


# ---------------------------------------------------------------------------
# 5. Service Lifecycle, Stop Safety & Report Table Renderer
# ---------------------------------------------------------------------------


def test_service_paths_status_escaping_and_stop_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service helpers enforce error hierarchy, slugs, escaping, secret refusal, and stop safety."""
    assert issubclass(StateDirLockError, nt.NaughtyError)
    assert issubclass(StateDirLockError, RuntimeError)
    assert issubclass(ServiceError, nt.NaughtyError)

    for var in ("NAUGHTY_RUNS_DIR", "XDG_DATA_HOME", "NAUGHTY_SYSTEMD_USER_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    assert default_runs_root() == (tmp_path / "xdg_data" / "naughty" / "runs").resolve()
    assert default_systemd_user_dir() == (tmp_path / "xdg_cfg" / "systemd" / "user").resolve()

    assert sanitize_run_name("My Strategy! 01") == "my-strategy-01"
    for bad in ("", "   ", "../evil", "a/b", "a\\b", "---"):
        with pytest.raises(ValueError, match="Invalid run name"):
            sanitize_run_name(bad)

    empty, stale = tmp_path / "empty", tmp_path / "stale"
    empty.mkdir()
    stale.mkdir()
    assert inspect_run_status(empty).status is RunStatus.UNKNOWN
    _mark_started(stale, "stale", os.getpid())
    assert inspect_run_status(stale).status is RunStatus.STALE
    stale_res = stop_run(stale)
    assert stale_res.stopped_via == "already_stopped"
    assert stale_res.status is RunStatus.STOPPED

    exec_start = build_service_exec_start(
        mode="paper",
        target="/tmp/dir$var/strat%1.py",
        state_dir=tmp_path / "run$1",
        name="bot-1",
        params=["tag=$HOME"],
        python_executable="/usr/bin/python3",
    )
    assert "$$var" in exec_start
    assert "%%1.py" in exec_start
    assert "tag=$$HOME" in exec_start
    work_dir, env_file = tmp_path / "work$dir", tmp_path / "env$file.env"
    work_dir.mkdir()
    env_file.write_text("FOO=bar\n", encoding="utf-8")
    unit = render_systemd_unit(
        name="bot-1",
        mode="paper",
        strategy_name="bad\nExecStart=/bin/evil\r%u",
        exec_start=exec_start,
        working_dir=work_dir,
        env_file=env_file,
    )
    assert "\nExecStart=/bin/evil" not in unit
    assert "%%u" in unit
    assert f'WorkingDirectory="{work_dir.resolve()}"' in unit
    assert f'EnvironmentFile="{env_file.resolve()}"' in unit
    for secret_key in ("HL_PRIVATE_KEY", "HYPERLIQUID_PRIVATE_KEY", "NAUGHTY_SIGNAL_AUTH_TOKEN"):
        with pytest.raises(ServiceError, match=secret_key):
            render_systemd_unit(
                name="bad",
                mode="live",
                strategy_name="demo",
                exec_start=f"env {secret_key}=xyz naughty",
                working_dir=work_dir,
            )

    # Held .lock with corrupt PID never signals manifest.pid
    corrupt_dir = tmp_path / "corrupt_lock"
    corrupt_dir.mkdir()
    _mark_started(corrupt_dir, "corrupt", os.getpid())
    lock_path = corrupt_dir / ".lock"
    lock_path.write_text("not-a-pid\n", encoding="ascii")
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        insp = inspect_run_status(corrupt_dir)
        assert insp.lock_held is True
        assert insp.pid is None
        with pytest.raises(ServiceError, match="no valid PID"):
            stop_run(corrupt_dir)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Inactive unit skips systemctl stop
    sd_dir, inactive = tmp_path / "sd", tmp_path / "inactive"
    sd_dir.mkdir()
    inactive.mkdir()
    _mark_started(inactive, "inact", None, unit_name="naughty-inact.service")
    mark_manifest_stopped(inactive)
    seen_cmds: list[list[str]] = []

    def _inactive_runner(cmd: Sequence[str]) -> CommandResult:
        c = [str(x) for x in cmd]
        seen_cmds.append(c)
        return (
            CommandResult(3, stdout="inactive\n") if c[2:3] == ["is-active"] else CommandResult(0)
        )

    assert (
        stop_run(inactive, systemd_dir=sd_dir, command_runner=_inactive_runner).stopped_via
        == "already_stopped"
    )
    assert not any(c[2:3] == ["stop"] for c in seen_cmds)


_IGNORE_TERM_BODY = (
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "with StateDirLock(sys.argv[1]):\n"
    "    print('LOCKED', flush=True)\n"
    "    time.sleep(30)\n"
)


@pytest.mark.parametrize(
    ("name", "body", "stop_kwargs", "expected_via"),
    [
        (
            "proc-graceful",
            "stop = False\ndef h(s, f): global stop; stop = True\n"
            "signal.signal(signal.SIGTERM, h)\nwith StateDirLock(sys.argv[1]):\n"
            "    print('LOCKED', flush=True)\n    while not stop: time.sleep(0.02)\n",
            {"timeout": 5.0},
            "sigterm",
        ),
        ("proc-force", _IGNORE_TERM_BODY, {"timeout": 0.3, "force": True}, "sigkill"),
        ("proc-timeout", _IGNORE_TERM_BODY, {"timeout": 0.15, "force": False}, None),
    ],
)
def test_stop_real_subprocess_sigterm_force_sigkill_and_timeout(
    tmp_path: Path, name: str, body: str, stop_kwargs: dict[str, Any], expected_via: str | None
) -> None:
    """stop_run stops via SIGTERM, escalates with force=True, or raises ServiceError on timeout."""
    state_dir = tmp_path / name
    state_dir.mkdir()
    code = f"import signal, sys, time; from naughty.live import StateDirLock\n{body}"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(state_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "LOCKED"
        _mark_started(state_dir, name, proc.pid)
        assert inspect_run_status(state_dir).status is RunStatus.RUNNING
        if expected_via is None:
            with pytest.raises(ServiceError, match="did not exit within"):
                stop_run(state_dir, **stop_kwargs)
        else:
            assert stop_run(state_dir, **stop_kwargs).stopped_via == expected_via
            proc.wait(timeout=5.0)
            assert wait_until(
                lambda: inspect_run_status(state_dir).status is RunStatus.STOPPED, timeout=2.0
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_report_renderer_alignment_unicode_ascii_and_color_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table renderer keeps equal visible widths with ANSI codes and respects color/encoding."""

    def _stream(encoding: str, tty: bool = False) -> Any:
        return SimpleNamespace(encoding=encoding, isatty=lambda: tty)

    green_val, red_val = "\033[32m+$1,234.56\033[0m", "\033[31m-$98.76\033[0m"
    tbl_u = render_table(
        ("Symbol", "Net PnL"),
        [("BTC", green_val), ("ETH", red_val)],
        alignments=("left", "right"),
        unicode=True,
        color=True,
    )
    assert "┌" in tbl_u
    assert "│" in tbl_u
    assert strip_ansi(green_val) == "+$1,234.56"
    assert len({display_width(line) for line in tbl_u.splitlines()}) == 1

    tbl_a = render_table(("Symbol", "Net PnL"), [("BTC", "+$10.00")], unicode=False, color=False)
    assert "┌" not in tbl_a
    assert "+" in tbl_a
    assert "|" in tbl_a
    assert supports_unicode(_stream("utf-8")) is True
    assert supports_unicode(_stream("ascii")) is False

    for var in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "0")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert use_color(_stream("utf-8", tty=True)) is False
    monkeypatch.setenv("PYTHON_COLORS", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert use_color(_stream("utf-8", tty=False)) is True

    state_dir = tmp_path / "rep_run"
    state_dir.mkdir()
    with LiveLedger.for_state_dir(state_dir) as ledger:
        start_ledger_session(ledger, "rep-run", 10_000.0, T0_NS, timeframe="1m")
        ledger.record_session_stop(stopped_at_ns=T0_NS + HOUR_NS)
    _mark_started(state_dir, "rep-run", None)
    mark_manifest_stopped(state_dir)
    ascii_text = format_run_report(build_run_report(state_dir), unicode=False, color=False)
    assert "┌" not in ascii_text
    assert "+" in ascii_text
    assert (state_dir / RUN_MANIFEST_FILENAME).is_file()
