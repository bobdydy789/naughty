"""Behavioral & differential parity tests for live runtime, ledger, signal feed, and services.

Covers public interfaces across ``naughty.live.*``:
- Differential 3-way replay & checkpoint parity (``verify_parity``) using Hypothesis + targeted
  cases across Mode A, Mode B stateful ``PortfolioModel``, funding, and liquidation streams.
- Live SQLite WAL ledger accounting conservation, concurrency, windowing, CSV export, and
  ``StateDirLock`` / ``strategy_state.json`` recovery invariants.
- Capability-driven subscriptions, live aux bridge, custom ``LiveAuxPollerProtocol``, and
  ``nt.paper()`` / ``nt.live()`` / ``nt.signal_feed()`` lifecycle orchestration.
- ``TradeGwSignalFeed`` WebSocket protocol, monotonic replay, bearer auth, backpressure, and
  zero-bar-lag position publishing.
- Systemd ``--user`` service unit generation, secret/injection hardening, ``stop_run`` (including
  real subprocess SIGTERM/SIGKILL), and ANSI/Unicode report table formatting.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import fcntl
import gc
import importlib
import io
import json
import math
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_CLIENT_ID,
    HyperliquidAllDexsAssetCtxs,
    HyperliquidOpenInterest,
)
from nautilus_trader.common import DataActor, DataActorConfig
from nautilus_trader.execution import FeeModel
from nautilus_trader.infrastructure import RedisCacheConfig
from nautilus_trader.live import LiveExecutionEngineConfig
from nautilus_trader.model import (
    AggressorSide,
    BarType,
    Currency,
    CustomData,
    DataType,
    InstrumentId,
    Money,
)
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import naughty as nt
from conftest import HOUR_NS, T0_NS, make_bars_from_closes, make_linear_perp, run_engine
from naughty.adapters import OXARCHIVE_LIVE_STREAMS, Hyperliquid, OxArchive, YahooTradFi
from naughty.adapters.hyperliquid_ws import SynthesizedBar
from naughty.compiler import NaughtyStrategy
from naughty.expr import CompilationError, NaughtyError, close
from naughty.funding import (
    FundingLedgerFSM,
    FundingLedgerPhase,
    FundingSettlementRecord,
)
from naughty.live import (
    LEDGER_FILENAME,
    RUN_MANIFEST_FILENAME,
    CommandResult,
    LiveAuxPollerProtocol,
    LiveLedger,
    LiveLedgerObserver,
    LiveLedgerReader,
    LiveSubscriptionPlan,
    ParityReport,
    RunStatus,
    ServiceError,
    StateDirLock,
    StateDirLockError,
    TradeGwSignalFeed,
    _build_live_instrument_map,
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
    verify_parity,
)
from naughty.live.node import _run_node, _wire_signal_feed
from naughty.runner.data import _prepare_dataset
from naughty.runner.session import execute_nautilus_backtest
from naughty.runner.venues import Fees, resolve_venue_spec
from naughty.strategy import StrategyMode
from naughty.streams import (
    AUX_STREAM_DATA_TYPE,
    AdapterCapabilities,
    AdapterDataBundle,
    AuxStreamUpdate,
    WarmupAdapterProtocol,
    buy_vol,
    funding,
    l1_depth_usd,
    liq_buy_usd,
    liq_sell_usd,
    mark_px,
    oi,
    oracle_px,
    premium,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from naughty.portfolio import BarSnapshot, PortfolioContext

_NS_PER_SEC = 1_000_000_000
_NS_PER_HOUR = 3_600 * _NS_PER_SEC


@pytest.fixture(autouse=True)
def _collect_pyo3_on_main_thread() -> Generator[None]:
    """Finalize cyclic Nautilus PyO3 objects on the main thread before/after threaded tests."""
    gc.collect()
    yield
    gc.collect()


# ---------------------------------------------------------------------------
# Shared Helpers & Boundary Test Doubles
# ---------------------------------------------------------------------------


def _make_hourly_df(
    prices: Sequence[float],
    *,
    start_ts_ns: int = T0_NS,
    funding_rates: Sequence[float] | None = None,
    liq_buy: Sequence[float] | None = None,
    liq_sell: Sequence[float] | None = None,
) -> pl.DataFrame:
    n = len(prices)
    closes = [float(p) for p in prices]
    opens = [closes[0], *closes[:-1]]
    highs = [max(o, c) + 0.8 for o, c in zip(opens, closes, strict=True)]
    lows = [max(0.05, min(o, c) - 0.8) for o, c in zip(opens, closes, strict=True)]
    data: dict[str, Any] = {
        "ts_event": pl.Series("ts_event", [start_ts_ns + (i + 1) * HOUR_NS for i in range(n)]),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": [250.0] * n,
    }
    if funding_rates is not None:
        data["funding"] = [float(r) for r in funding_rates]
    if liq_buy is not None:
        data["liq_buy_usd"] = [float(v) for v in liq_buy]
    if liq_sell is not None:
        data["liq_sell_usd"] = [float(v) for v in liq_sell]
    return pl.DataFrame(data)


class _StatefulMomentumModel:
    """Deterministic stateful Mode B PortfolioModel with exact or broken save_state."""

    def __init__(self, *, alpha: float = 0.25, broken_save: bool = False) -> None:
        self.alpha = float(alpha)
        self.broken_save = bool(broken_save)
        self._ema: dict[str, float] = {}
        self._steps: int = 0

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, aux
        self._steps += 1
        for sym, snap in bars.items():
            prev = self._ema.get(sym)
            self._ema[sym] = (
                snap.close
                if prev is None
                else (self.alpha * snap.close + (1.0 - self.alpha) * prev)
            )

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        if self._steps < 3:
            return dict.fromkeys(ctx.symbols, 0.0)
        out: dict[str, float] = {}
        for sym in ctx.symbols:
            c = ctx.close.get(sym, math.nan)
            e = self._ema.get(sym, math.nan)
            if math.isfinite(c) and math.isfinite(e) and e > 0.0:
                out[sym] = max(-0.5, min(0.5, (c - e) / e * 10.0))
            else:
                out[sym] = 0.0
        return out

    def save_state(self) -> dict[str, Any]:
        if self.broken_save:
            return {}
        return {"ema": dict(self._ema), "steps": int(self._steps)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw_ema = state.get("ema")
        self._ema = (
            {str(k): float(v) for k, v in raw_ema.items()} if isinstance(raw_ema, Mapping) else {}
        )
        self._steps = int(state.get("steps", 0))

    def reset(self) -> None:
        self._ema.clear()
        self._steps = 0


class _CountingPortfolioModel:
    """Minimal stateful PortfolioModel for persistence and live runtime tests."""

    required_streams: frozenset[str] = frozenset({"funding"})
    warmup_bars: int = 4

    def __init__(self, target: Mapping[str, float] | None = None) -> None:
        self._target = dict(target) if target is not None else {"BTC": 0.5}
        self.bars_seen: int = 0
        self.last_ts: int = -1

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del bars, aux
        self.bars_seen += 1
        self.last_ts = int(ts_event)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        return {s: self._target.get(s, 0.0) for s in ctx.symbols if ctx.active_mask.get(s, False)}

    def save_state(self) -> dict[str, Any]:
        return {"bars_seen": self.bars_seen, "last_ts": self.last_ts, "target": self._target}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.bars_seen = int(state.get("bars_seen", 0))
        self.last_ts = int(state.get("last_ts", -1))
        raw_t = state.get("target")
        if isinstance(raw_t, Mapping):
            self._target = {str(k): float(v) for k, v in raw_t.items()}

    def reset(self) -> None:
        self.bars_seen = 0
        self.last_ts = -1


class _SimpleFeeModel(FeeModel):
    def __init__(self, rate: float = 0.0005) -> None:
        super().__init__()
        self._rate = rate

    def get_commission(
        self,
        _order: Any,
        _fill_quantity: Any,
        _fill_px: Any,
        _instrument: Any,
    ) -> Money:
        ccy = getattr(_instrument, "quote_currency", None) or Currency.from_str("USDC")
        return Money(
            float(_fill_quantity.as_double()) * float(_fill_px.as_double()) * self._rate,
            ccy,
        )


class _SpyBridgeActor(_LiveAuxBridgeActor):
    """In-process DataActor double exposing Nautilus actor hooks without a Rust LiveNode."""

    def __init__(self) -> None:
        super().__init__(DataActorConfig())
        self.published: list[tuple[Any, Any]] = []
        self.subscribed: list[tuple[str, Any]] = []
        self.running: bool = True
        self._open_positions_fn: Callable[[], list[Any]] = list
        self._clock_obj: Any = None
        self._instrument_obj: Any = object()

    def set_hooks(
        self,
        *,
        open_positions_fn: Callable[[], list[Any]] | None = None,
        clock_obj: Any = None,
        instrument_obj: Any = ...,
    ) -> None:
        if open_positions_fn is not None:
            self._open_positions_fn = open_positions_fn
        if clock_obj is not None:
            self._clock_obj = clock_obj
        if instrument_obj is not ...:
            self._instrument_obj = instrument_obj

    def is_running(self) -> bool:
        return self.running

    @property
    def cache(self) -> Any:  # type: ignore[override]
        return SimpleNamespace(
            instrument=lambda _iid: self._instrument_obj,
            positions_open=self._open_positions_fn,
        )

    @property
    def clock(self) -> Any:  # type: ignore[override]
        if self._clock_obj is not None:
            return self._clock_obj
        return super().clock

    def subscribe_quotes(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("quotes", instrument_id))

    def subscribe_trades(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("trades", instrument_id))

    def subscribe_mark_prices(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("mark_prices", instrument_id))

    def subscribe_index_prices(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("index_prices", instrument_id))

    def subscribe_funding_rates(self, instrument_id: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("funding_rates", instrument_id))

    def subscribe_bars(self, bar_type: Any, *_a: Any, **_kw: Any) -> None:
        self.subscribed.append(("bars", bar_type))

    def subscribe_data(self, data_type: Any, client_id: Any = None, params: Any = None) -> None:
        del params
        self.subscribed.append(("data", (data_type, client_id)))

    def publish_data(self, data_type: Any, data: Any) -> None:
        self.published.append((data_type, data))


class _FakeAuxPoller:
    """Minimal adapter implementing both AdapterProtocol and LiveAuxPollerProtocol."""

    def __init__(
        self,
        name: str,
        streams: frozenset[str],
        *,
        interval_secs: float = 0.03,
        payload_fn: Any = None,
        api_key: str | None = None,
    ) -> None:
        self._name = name
        self._streams = frozenset(streams)
        self._interval_secs = interval_secs
        self._payload_fn = payload_fn
        self._api_key = api_key
        self._lock = threading.Lock()
        self.calls: list[tuple[tuple[str, ...], frozenset[str], int | None]] = []
        self.first_poll = threading.Event()
        self.second_poll = threading.Event()

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=False,
            provides_streams=self._streams,
            supports_live=True,
            tradeable=False,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        del symbol
        return True

    def load_backtest(
        self,
        plan: Any,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe, symbols, start, end
        return None

    def live_poll_streams(self) -> frozenset[str]:
        return self._streams

    def live_poll_interval_secs(self, required_streams: frozenset[str]) -> float:
        del required_streams
        return self._interval_secs

    def poll_live_aux(
        self,
        symbols: Sequence[str],
        required_streams: frozenset[str],
        *,
        now_ms: int | None = None,
    ) -> Mapping[str, Mapping[str, float]]:
        with self._lock:
            call_idx = len(self.calls) + 1
            self.calls.append((tuple(symbols), frozenset(required_streams), now_ms))
        try:
            if self._payload_fn is not None:
                return self._payload_fn(symbols, required_streams, call_idx, now_ms)
            return {sym: {s: float(call_idx) for s in sorted(required_streams)} for sym in symbols}
        finally:
            self.first_poll.set()
            if call_idx >= 2:
                self.second_poll.set()


class _RecordingFeed:
    """In-process SignalFeedProtocol double for paper/wiring tests."""

    def __init__(self, *, target_mode: str = "qty", fail_publish: bool = False) -> None:
        self.target_mode = target_mode
        self.fail_publish = fail_publish
        self.calls: list[tuple[dict[str, float], dict[str, float] | None, int | None]] = []
        self.started = 0
        self.stopped = 0

    @property
    def is_running(self) -> bool:
        return self.started > self.stopped

    @property
    def url(self) -> str:
        return "ws://127.0.0.1:1"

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
        if self.fail_publish:
            raise RuntimeError("feed publish boom")
        self.calls.append((dict(targets), dict(prices) if prices is not None else None, ts_ns))
        return len(targets)


def _patch_live_node(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_run: Callable[[list[Any], list[Any], threading.Event], None] | None = None,
    builder_log: list[tuple[str, Any]] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Replace ``naughty.live.LiveNode`` at the external runtime boundary."""
    actors: list[Any] = []
    strategies: list[Any] = []
    stop_flag = threading.Event()

    class _FakeHandle:
        def stop(self) -> None:
            stop_flag.set()

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            actors.append(actor)

        def add_strategy(self, strat: Any) -> None:
            strategies.append(strat)

        def handle(self) -> _FakeHandle:
            return _FakeHandle()

        def run(self) -> None:
            if on_run is not None:
                on_run(actors, strategies, stop_flag)

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def __getattr__(self, name: str) -> Any:
            def _record(*args: Any, **kwargs: Any) -> _FakeBuilder:
                if builder_log is not None:
                    builder_log.append((name, (args, kwargs)))
                return self

            return _record

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        importlib.import_module("naughty.live"),
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )
    return actors, strategies


def _decode_import_token(token: str) -> dict[str, Any]:
    assert token.startswith("naughty-import:v1:")
    encoded = token.removeprefix("naughty-import:v1:")
    padded = encoded + "=" * (-len(encoded) % 4)
    return cast("dict[str, Any]", json.loads(base64.urlsafe_b64decode(padded)))


async def _recv_json(ws: Any) -> dict[str, Any]:
    async with asyncio.timeout(5.0):
        raw = await ws.recv()
    return cast("dict[str, Any]", json.loads(raw))


async def _wait_for(predicate: Callable[[], bool]) -> None:
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise TimeoutError("Timed out waiting for condition.")


# ---------------------------------------------------------------------------
# 1. Differential 3-Way Backtest-vs-Live Parity (verify_parity)
# ---------------------------------------------------------------------------


@st.composite
def _price_and_aux_stream(
    draw: st.DrawFn,
) -> tuple[list[float], list[float], list[float], int, int]:
    n_bars = draw(st.integers(min_value=24, max_value=40))
    returns = draw(
        st.lists(
            st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
            min_size=n_bars,
            max_size=n_bars,
        )
    )
    px = 100.0
    closes: list[float] = []
    for r in returns:
        px = max(10.0, px * (1.0 + r))
        closes.append(round(px, 4))
    fund = draw(
        st.lists(
            st.floats(min_value=-0.002, max_value=0.002, allow_nan=False, allow_infinity=False),
            min_size=n_bars,
            max_size=n_bars,
        )
    )
    liqs = draw(
        st.lists(
            st.floats(min_value=0.0, max_value=50_000.0, allow_nan=False, allow_infinity=False),
            min_size=n_bars,
            max_size=n_bars,
        )
    )
    warmup = draw(st.integers(min_value=8, max_value=n_bars - 8))
    restart = draw(st.integers(min_value=warmup + 2, max_value=n_bars - 2))
    return closes, fund, liqs, warmup, restart


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(stream=_price_and_aux_stream())
def test_differential_parity_mode_a_random_bar_funding_liq_streams(
    stream: tuple[list[float], list[float], list[float], int, int],
) -> None:
    """Batch, hydrated, and checkpoint-restarted runs produce identical decisions on random data."""
    closes, fund_rates, liqs, warmup_bars, restart_bar = stream
    df = _make_hourly_df(closes, funding_rates=fund_rates, liq_buy=liqs, liq_sell=liqs)
    fast = close.ema(4)
    slow = close.sma(6)
    strat = (
        nt.Strategy("prop_mode_a_parity")
        .long(
            enter=(fast > slow) & (funding < 0.0015) & (liq_buy_usd >= 0.0),
            exit=(fast < slow) | (liq_sell_usd > 40_000.0),
        )
        .size(pct_equity=0.4)
        .watch(fast=fast, slow=slow, fund=funding, liq=liq_buy_usd, bull=fast > slow)
    )

    report = verify_parity(
        strat,
        data={"BTC": df},
        timeframe="1h",
        warmup_bars=warmup_bars,
        restart_bar=restart_bar,
        capital=100_000.0,
    )
    assert isinstance(report, ParityReport)
    assert report.passed is True, report.summary()
    assert report.mode is StrategyMode.MODE_A
    assert report.compared_bars == len(closes) - warmup_bars
    assert report.max_abs_diff <= 1e-9
    assert report.mismatches == ()
    if report.trade_parity_checked:
        assert report.batch_trades == report.hydrated_trades


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(stream=_price_and_aux_stream())
def test_differential_parity_mode_b_stateful_model_random_streams(
    stream: tuple[list[float], list[float], list[float], int, int],
) -> None:
    """Multi-asset Mode B PortfolioModel produces identical weights across all 3 parity paths."""
    closes, fund_rates, _liqs, warmup_bars, restart_bar = stream
    eth_closes = [max(5.0, c * 0.5 + 10.0) for c in reversed(closes)]
    data = {
        "BTC": _make_hourly_df(closes, funding_rates=fund_rates),
        "ETH": _make_hourly_df(eth_closes, funding_rates=fund_rates),
    }
    strat = (
        nt.Strategy("prop_mode_b_parity")
        .weights(model=_StatefulMomentumModel(alpha=0.3, broken_save=False), every="1h")
        .watch(ema_fast=close.ema(4))
    )

    report = verify_parity(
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
    rng = np.random.default_rng(21)
    t = np.arange(44, dtype=np.float64)
    btc_closes = (50_000.0 + np.sin(t * 0.45) * 400.0 + rng.normal(0.0, 20.0, 44)).tolist()
    eth_closes = (3_000.0 + np.cos(t * 0.45) * 30.0 + rng.normal(0.0, 2.0, 44)).tolist()
    data = {"BTC": _make_hourly_df(btc_closes), "ETH": _make_hourly_df(eth_closes)}

    # Broken save_state() -> checkpoint path diverges after restart_bar
    broken = nt.Strategy("broken_ckpt").weights(
        model=_StatefulMomentumModel(alpha=0.3, broken_save=True)
    )
    report = verify_parity(broken, data=data, timeframe="1h", warmup_bars=10, restart_bar=26)
    assert report.passed is False
    assert any(m.startswith("checkpoint ") for m in report.mismatches)
    assert report.max_abs_diff > 1e-6
    assert "FAILED" in report.summary()

    # Open-timestamped bars work cleanly
    good = (
        nt.Strategy("open_ts_parity")
        .long(
            enter=close.ema(3).crosses_above(close.sma(6)),
            exit=close.ema(3).crosses_below(close.sma(6)),
        )
        .size(pct_equity=0.5)
    )
    open_rep = verify_parity(
        good, data={"BTC": data["BTC"]}, timeframe="1h", bar_timestamps="open", warmup_bars=10
    )
    assert open_rep.passed is True, open_rep.summary()

    # Input validation
    with pytest.raises(ValueError, match="non-empty"):
        verify_parity(good, data={}, timeframe="1h")
    with pytest.raises(ValueError, match="at least 3"):
        verify_parity(good, data={"BTC": _make_hourly_df([100.0, 101.0])}, timeframe="1h")
    with pytest.raises(ValueError, match="atol"):
        verify_parity(good, data={"BTC": data["BTC"]}, timeframe="1h", atol=-1.0)
    with pytest.raises(ValueError, match="Unknown fees preset"):
        verify_parity(good, data={"BTC": data["BTC"]}, timeframe="1h", fees="nonexistent_tier")

    # Uncopyable PortfolioModel raises CompilationError instead of aliasing
    class _UncopyableModel(_StatefulMomentumModel):
        def __deepcopy__(self, _memo: Any) -> Any:
            raise TypeError("cannot deepcopy open handle")

    uncopyable = nt.Strategy("uncopyable").weights(model=_UncopyableModel())
    with pytest.raises(CompilationError, match="deep-copied"):
        verify_parity(uncopyable, data=data, timeframe="1h", warmup_bars=10)


# ---------------------------------------------------------------------------
# 2. Live Ledger Conservation, Concurrency, Windowing & Recovery Invariants
# ---------------------------------------------------------------------------


@st.composite
def _ledger_scenario(
    draw: st.DrawFn,
) -> tuple[
    float,
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float]],
]:
    capital = draw(st.floats(min_value=1_000.0, max_value=100_000.0, allow_nan=False))
    # Closed trades: (symbol, qty, entry_px, exit_px, commission)
    n_closed = draw(st.integers(min_value=0, max_value=6))
    closed: list[tuple[str, float, float, float, float]] = []
    for _ in range(n_closed):
        sym = draw(st.sampled_from(("BTC", "ETH", "SOL")))
        qty = draw(st.floats(min_value=0.1, max_value=5.0, allow_nan=False))
        entry = draw(st.floats(min_value=10.0, max_value=5_000.0, allow_nan=False))
        exit_px = draw(st.floats(min_value=10.0, max_value=5_000.0, allow_nan=False))
        comm = draw(st.floats(min_value=0.0, max_value=25.0, allow_nan=False))
        closed.append((sym, qty, entry, exit_px, comm))
    # Open positions: (symbol, signed_qty, entry_px, mark_px, realized_pnl)
    n_open = draw(st.integers(min_value=0, max_value=3))
    open_syms = draw(
        st.lists(
            st.sampled_from(("BTC", "ETH", "SOL", "ARB")),
            min_size=n_open,
            max_size=n_open,
            unique=True,
        )
    )
    opened: list[tuple[str, float, float, float, float]] = []
    for sym in open_syms:
        sign = draw(st.sampled_from((-1.0, 1.0)))
        qty = sign * draw(st.floats(min_value=0.1, max_value=5.0, allow_nan=False))
        entry = draw(st.floats(min_value=10.0, max_value=5_000.0, allow_nan=False))
        mark = draw(st.floats(min_value=10.0, max_value=5_000.0, allow_nan=False))
        rpnl = draw(st.floats(min_value=-50.0, max_value=50.0, allow_nan=False))
        opened.append((sym, qty, entry, mark, rpnl))
    # Funding events: (symbol, rate, signed_qty, mark_px)
    n_fund = draw(st.integers(min_value=0, max_value=5))
    fundings: list[tuple[str, float, float, float]] = []
    for _ in range(n_fund):
        sym = draw(st.sampled_from(("BTC", "ETH")))
        rate = draw(st.floats(min_value=-0.002, max_value=0.002, allow_nan=False))
        sqty = draw(st.floats(min_value=-5.0, max_value=5.0, allow_nan=False))
        mpx = draw(st.floats(min_value=10.0, max_value=5_000.0, allow_nan=False))
        fundings.append((sym, rate, sqty, mpx))
    return capital, closed, opened, fundings


@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(scenario=_ledger_scenario())
def test_ledger_accounting_conservation_and_idempotency_property(
    tmp_path: Path,
    scenario: tuple[
        float,
        list[tuple[str, float, float, float, float]],
        list[tuple[str, float, float, float, float]],
        list[tuple[str, float, float, float]],
    ],
) -> None:
    """Ledger summaries conserve PnL, MTM, funding, fees, and idempotency across arbitrary flows."""
    capital, closed, opened, fundings = scenario
    db_path = tmp_path / f"ledger_{time.time_ns()}.db"
    t0 = 1_750_000_000 * _NS_PER_SEC

    expected_closed_net = 0.0
    expected_fees = 0.0
    expected_funding = 0.0
    expected_open_rpnl = 0.0
    expected_open_upnl = 0.0

    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="prop-ledger",
            mode="paper",
            strategy_name="prop",
            trader_id="PROP-1",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC", "ETH", "SOL", "ARB"),
            initial_capital=capital,
            started_at_ns=t0,
        )

        for idx, (sym, qty, entry_px, exit_px, comm) in enumerate(closed):
            ts_o = t0 + (idx * 2 + 1) * _NS_PER_HOUR
            ts_c = ts_o + _NS_PER_HOUR
            realized = qty * (exit_px - entry_px) - comm
            fill_kwargs: dict[str, Any] = {
                "event_id": f"fill-{idx}",
                "trade_id": f"tr-{idx}",
                "client_order_id": f"c-{idx}",
                "venue_order_id": f"v-{idx}",
                "position_id": f"P-{idx}",
                "instrument_id": f"{sym}-USD-PERP.HYPERLIQUID",
                "symbol": sym,
                "side": "BUY",
                "order_type": "MARKET",
                "liquidity_side": "TAKER",
                "qty": qty,
                "price": entry_px,
                "commission": comm,
                "commission_currency": "USDC",
                "ts_event": ts_o,
            }
            assert ledger.record_fill(**fill_kwargs) is True
            # Duplicate event_id is idempotently ignored
            assert ledger.record_fill(**fill_kwargs) is False

            ledger.close_position(
                position_id=f"P-{idx}",
                instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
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
            expected_closed_net += realized
            expected_fees += comm

        marks: dict[str, float] = {}
        for idx, (sym, sqty, entry_px, mark_px_val, open_rpnl) in enumerate(opened):
            ts_o = t0 + (20 + idx) * _NS_PER_HOUR
            ledger.upsert_position(
                position_id=f"OPEN-{sym}",
                instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
                symbol=sym,
                side="LONG" if sqty >= 0 else "SHORT",
                qty=abs(sqty),
                signed_qty=sqty,
                avg_px_open=entry_px,
                mark_px=entry_px,
                realized_pnl=open_rpnl,
                commission=0.0,
                ts_opened=ts_o,
                ts_updated=ts_o,
            )
            marks[sym] = mark_px_val
            expected_open_rpnl += open_rpnl
            expected_open_upnl += sqty * (mark_px_val - entry_px)

        if marks:
            updated = ledger.update_mark_prices(marks, ts_updated=t0 + 40 * _NS_PER_HOUR)
            assert updated == len(marks)

        for idx, (sym, rate, sqty, mpx) in enumerate(fundings, start=1):
            cf = -sqty * mpx * rate
            rec = FundingSettlementRecord(
                seq=idx,
                ts_event=t0 + idx * _NS_PER_HOUR,
                symbol=sym,
                rate=rate,
                signed_qty=sqty,
                mark_price=mpx,
                cashflow=cf,
                attributed_via_snapshot=False,
            )
            ledger.record_funding(rec)
            # Duplicate seq is idempotently ignored
            ledger.record_funding(rec)
            expected_funding += cf

        expected_net = (
            expected_closed_net + expected_open_rpnl + expected_open_upnl + expected_funding
        )
        ledger.record_equity_snapshot(
            ts_event=t0 + 50 * _NS_PER_HOUR, equity=capital + expected_net
        )

    with LiveLedgerReader(db_path) as rdr:
        rep = rdr.query_report()
        summ = rep.summary
        assert summ.closed_trades == len(closed)
        assert summ.open_positions == len(opened)
        assert summ.fill_count == len(closed)
        assert summ.funding_count == len(fundings)

        for tr in rep.trades:
            assert tr.net_pnl == pytest.approx(tr.realized_pnl, abs=1e-9)
            assert tr.gross_pnl - tr.commission == pytest.approx(tr.net_pnl, abs=1e-7)

        for pos in rep.positions:
            assert pos.notional == pytest.approx(abs(pos.signed_qty) * pos.mark_px, rel=1e-7)
            assert pos.unrealized_pnl == pytest.approx(
                pos.signed_qty * (pos.mark_px - pos.avg_px_open), abs=1e-6
            )

        assert summ.realized_pnl == pytest.approx(
            expected_closed_net + expected_open_rpnl, abs=1e-6
        )
        assert summ.unrealized_pnl == pytest.approx(expected_open_upnl, abs=1e-6)
        assert summ.funding_pnl == pytest.approx(expected_funding, abs=1e-6)
        assert summ.fees == pytest.approx(expected_fees, abs=1e-6)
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
    df = _make_hourly_df(prices)

    strat = (
        nt.Strategy("ledger_parity")
        .long(enter=close >= 110.0, exit=close <= 105.0)
        .size(qty=2.0)
        .scale_out(fraction=0.5, target=nt.PriceRule.from_kwargs(at=120.0))
    )
    vspec = resolve_venue_spec("HYPERLIQUID_PERP", fees=Fees(maker=-0.0001, taker=0.001))
    ds = _prepare_dataset(
        df, timeframe="1h", required_timeframes=("1h",), venue_spec=vspec, symbol="BTC"
    )
    compiled = strat.compile(instruments=ds.instrument_id_strs, timeframe="1h")

    db_path = tmp_path / LEDGER_FILENAME
    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="parity",
            mode="paper",
            strategy_name=strat.name,
            trader_id="NAUGHTY-PAPER",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=T0_NS,
        )
        compiled.naughty_set_observer(
            LiveLedgerObserver(
                ledger,
                symbol_by_inst_id={InstrumentId.from_str(ds.instrument_id_strs["BTC"]): "BTC"},
            )
        )
        res = execute_nautilus_backtest(
            compiled, dataset=ds, capital=10_000.0, settle_funding=False
        )
        ledger.record_session_stop(stopped_at_ns=T0_NS + (len(prices) + 1) * HOUR_NS)

    bt_trades = res.trades()
    assert bt_trades.height == 2

    with LiveLedgerReader(db_path) as rdr:
        rep = rdr.query_report()
        assert len(rep.positions) == 0
        assert len(rep.trades) == 2
        assert len(rep.fills) == 5
        for tr, bt_row in zip(reversed(rep.trades), bt_trades.iter_rows(named=True), strict=True):
            assert tr.realized_pnl == pytest.approx(float(bt_row["realized_pnl"]), abs=1e-6)
            assert tr.net_pnl == pytest.approx(tr.realized_pnl, abs=1e-12)
            assert tr.commission == pytest.approx(float(bt_row["commission"]), abs=1e-6)
            assert tr.gross_pnl - tr.commission == pytest.approx(tr.net_pnl, abs=1e-9)
        assert rep.summary.fees == pytest.approx(sum(t.commission for t in rep.trades), abs=1e-6)
        assert rep.summary.equity == pytest.approx(res.final_equity, abs=1e-4)


def test_ledger_wal_concurrency_window_baseline_and_csv_export(tmp_path: Path) -> None:
    """WAL concurrent readers, trailing window pre-window baseline, and 5-table CSV export."""
    db_path = tmp_path / LEDGER_FILENAME
    t0 = 1_700_000_000 * _NS_PER_SEC

    with LiveLedger(db_path) as writer:
        conn = sqlite3.connect(str(db_path))
        try:
            assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 1
        finally:
            conn.close()

        writer.record_session_start(
            run_name="wal-win",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC", "ETH"),
            initial_capital=80_000.0,
            started_at_ns=t0,
        )

        # Concurrent writer + read-only reader threads under WAL
        errors: list[Exception] = []
        done = threading.Event()

        def _write() -> None:
            try:
                for i in range(1, 25):
                    writer.record_equity_snapshot(
                        ts_event=t0 + i * _NS_PER_SEC, equity=80_000.0 + float(i)
                    )
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()

        def _read() -> None:
            try:
                while not done.is_set():
                    with LiveLedger.open_readonly(db_path) as rdr:
                        assert rdr.meta() is not None
            except Exception as exc:
                errors.append(exc)

        tw = threading.Thread(target=_write)
        tr = threading.Thread(target=_read)
        tw.start()
        tr.start()
        tw.join()
        tr.join()
        assert not errors

        # Pre-window peak ($100k at +10h) and in-window drop ($90k at +26h -> 10% DD)
        writer.record_equity_snapshot(ts_event=t0 + 10 * _NS_PER_HOUR, equity=100_000.0)
        writer.record_equity_snapshot(ts_event=t0 + 26 * _NS_PER_HOUR, equity=90_000.0)
        writer.upsert_position(
            position_id="OLD",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="LONG",
            qty=1.0,
            signed_qty=1.0,
            avg_px_open=50_000.0,
            mark_px=50_000.0,
            realized_pnl=-50.0,
            commission=50.0,
            ts_opened=t0 + 5 * _NS_PER_HOUR,
            ts_updated=t0 + 26 * _NS_PER_HOUR,
        )
        writer.upsert_position(
            position_id="NEW",
            instrument_id="ETH-USD-PERP.HYPERLIQUID",
            symbol="ETH",
            side="LONG",
            qty=1.0,
            signed_qty=1.0,
            avg_px_open=3_000.0,
            mark_px=3_000.0,
            realized_pnl=-10.0,
            commission=10.0,
            ts_opened=t0 + 25 * _NS_PER_HOUR,
            ts_updated=t0 + 26 * _NS_PER_HOUR,
        )
        writer.record_session_stop(stopped_at_ns=t0 + 36 * _NS_PER_HOUR)

    with LiveLedgerReader(db_path) as rdr:
        # 24h window [t0+12h, t0+36h]: pre-window $100k peak -> 10% DD; excludes OLD realized_pnl
        win = rdr.query_report(duration_ns=24 * _NS_PER_HOUR)
        assert win.summary.max_drawdown == pytest.approx(0.10)
        assert win.summary.realized_pnl == pytest.approx(-10.0)
        assert win.summary.realized_pnl_pct == pytest.approx(-10.0 / 100_000.0)

        # Narrow 2h window with no snapshots falls back to prior equity ($90k)
        empty_win = rdr.query_report(duration_ns=2 * _NS_PER_HOUR)
        assert empty_win.equity_snapshots == ()
        assert empty_win.summary.equity == pytest.approx(90_000.0)

        # CSV export writes all 5 tables cleanly
        csv_dir = tmp_path / "csv_out"
        exported = rdr.export_csv(csv_dir, duration_ns=24 * _NS_PER_HOUR)
        assert set(exported.keys()) == {"summary", "positions", "trades", "fills", "equity"}
        for path in exported.values():
            assert path.is_file()
        with exported["positions"].open(encoding="utf-8") as fh:
            pos_rows = list(csv.DictReader(fh))
        assert len(pos_rows) == 2


def test_state_dir_lock_and_strategy_state_recovery_roundtrip(tmp_path: Path) -> None:
    """Exclusive .lock blocks re-entry/subprocesses; strategy+funding state saves atomically."""
    state_dir = tmp_path / "locked_state"
    with StateDirLock(state_dir) as lock1:
        assert (state_dir / ".lock").is_file()
        with pytest.raises(StateDirLockError, match="already held"):
            lock1.acquire()
        with pytest.raises(StateDirLockError, match="locked by another process"):
            StateDirLock(state_dir).acquire()

        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "from naughty.live import StateDirLock, StateDirLockError\n"
                    f"try:\n    StateDirLock({str(state_dir)!r}).acquire()\n    sys.exit(2)\n"
                    "except StateDirLockError:\n    sys.exit(0)\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0, f"stderr={probe.stderr!r}"

    # Released cleanly -> re-acquires without error
    with StateDirLock(state_dir):
        pass

    # Atomic strategy + FundingLedgerFSM round-trip
    model_a = _CountingPortfolioModel({"BTC": 0.4})
    compiled_a = (
        nt.Strategy("persist_test")
        .weights(model=model_a, every="1h")
        .compile(instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h")
    )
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
    assert loaded_bytes is not None and loaded_ledger is not None
    assert loaded_ledger.state == ledger_a.state
    assert loaded_ledger.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    model_b = _CountingPortfolioModel({"BTC": 0.0})
    compiled_b = (
        nt.Strategy("persist_test")
        .weights(model=model_b, every="1h")
        .compile(instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h")
    )
    compiled_b.on_load(loaded_bytes)
    assert model_b.bars_seen == 5
    assert model_b.last_ts == model_a.last_ts


# ---------------------------------------------------------------------------
# 3. Capability Subscriptions, Live Aux Bridge, Aux Pollers & LiveNode Lifecycle
# ---------------------------------------------------------------------------


def test_capability_gated_subscription_plan_matrix() -> None:
    """Subscription plans request only the feeds required by strategy streams and resolution."""
    minimal = build_live_subscription_plan(frozenset(), min_resolution="bar", settle_funding=False)
    assert minimal == LiveSubscriptionPlan(funding_rates=False)
    assert minimal.needs_poller_thread is False

    funding_only = build_live_subscription_plan(
        frozenset({"funding"}), min_resolution="bar", settle_funding=True
    )
    assert funding_only.funding_rates is True
    assert not funding_only.quotes and not funding_only.trades and not funding_only.asset_ctxs_ws
    assert funding_only.needs_poller_thread is False

    oi_plan = build_live_subscription_plan(frozenset({"oi"}), settle_funding=False)
    assert oi_plan.asset_ctxs_ws is True and oi_plan.poll_asset_ctxs is False
    assert oi_plan.needs_poller_thread is False

    prem_plan = build_live_subscription_plan(frozenset({"premium"}), settle_funding=False)
    assert prem_plan.asset_ctxs_ws and prem_plan.mark_prices and prem_plan.index_prices

    tick_plan = build_live_subscription_plan(
        frozenset(), min_resolution="tick", settle_funding=False
    )
    assert tick_plan.quotes and tick_plan.trades

    liq_with_ox = build_live_subscription_plan(
        frozenset({"liq_buy_usd"}), settle_funding=False, has_oxarchive_adapter=True
    )
    liq_no_ox = build_live_subscription_plan(
        frozenset({"liq_buy_usd"}), settle_funding=False, has_oxarchive_adapter=False
    )
    assert liq_with_ox.liquidations is True and liq_no_ox.liquidations is False

    custom_active = build_live_subscription_plan(
        frozenset({"vwap_breadth_pct"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct", "other"}),
    )
    custom_disjoint = build_live_subscription_plan(
        frozenset({"funding"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct"}),
    )
    assert custom_active.poll_custom_aux is True and custom_active.needs_poller_thread is True
    assert custom_disjoint.poll_custom_aux is False and custom_disjoint.needs_poller_thread is False

    # Sub-minute trade-bar synthesis avoids duplicate native trades WS unless HTF bars need it
    sub_min = build_live_subscription_plan(
        frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=False
    )
    sub_min_htf = build_live_subscription_plan(
        frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=True
    )
    assert sub_min.synthesize_sub_minute_bars is True and sub_min.trades is False
    assert sub_min_htf.synthesize_sub_minute_bars is True and sub_min_htf.trades is True


def test_bridge_ws_asset_ctxs_dex_filtering_premium_and_funding_cutoff(tmp_path: Path) -> None:
    """Bridge preserves exchange premium, filters DEX mismatch, and captures :00 funding cutoff."""
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    xyz_iid = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    t06 = 1_735_689_600_000_000_000
    t07 = t06 + HOUR_NS

    order_log: list[str] = []
    canceled_timers: list[str] = []
    live_positions: list[Any] = [SimpleNamespace(instrument_id=btc_iid, signed_qty=2.0)]
    stop_calls = 0

    class _FakeClock:
        def timestamp_ns(self) -> int:
            return t06

        def set_time_alert_ns(self, *, name: str, alert_time_ns: int, callback: Any) -> None:
            del name, alert_time_ns, callback

        def cancel_timer(self, name: str) -> None:
            canceled_timers.append(name)

    rich_strat = (
        nt.Strategy("bridge_rich")
        .long(
            enter=nt.all_of(
                l1_depth_usd > 10.0,
                buy_vol > 1.0,
                oi > 0.0,
                premium > 0.0,
                mark_px > 0.0,
                oracle_px > 0.0,
                funding > -1.0,
            )
        )
        .size(qty=1.0)
    )
    compiled = rich_strat.compile(
        instruments={"BTC": str(btc_iid), "xyz:XYZ100": str(xyz_iid)},
        timeframe="1h",
    )
    orig_set_aux = compiled.naughty_set_aux

    def _wrapped_set_aux(*args: Any, **kwargs: Any) -> Any:
        order_log.append("naughty_set_aux")
        return orig_set_aux(*args, **kwargs)

    compiled.naughty_set_aux = _wrapped_set_aux  # type: ignore[method-assign]

    ledger_fsm = FundingLedgerFSM(initial_watermark_ns=t06 - HOUR_NS)
    state_file = tmp_path / "strategy_state.json"

    bridge = _SpyBridgeActor()
    bridge.set_hooks(open_positions_fn=lambda: list(live_positions), clock_obj=_FakeClock())
    orig_publish = bridge.publish_data

    def _wrapped_publish(data_type: Any, data: Any) -> None:
        order_log.append("publish_data")
        orig_publish(data_type, data)

    bridge.publish_data = _wrapped_publish  # type: ignore[method-assign]
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={btc_iid: "BTC", xyz_iid: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(tmp_path / "events.jsonl"),
        strategy_state_path=state_file,
        mode="paper",
        strategy_name="bridge_rich",
        trader_id="ORD-1",
        timeframe="1h",
        traded_symbols=("BTC", "xyz:XYZ100"),
        reference_symbols=(),
        funding_ledger=ledger_fsm,
        max_seconds=5.0,
        stop_callback=lambda: None,
    )
    assert isinstance(bridge, DataActor)
    bridge.on_start()

    # Subscribes to native Rust WS HyperliquidAllDexsAssetCtxs
    data_subs = [payload for kind, payload in bridge.subscribed if kind == "data"]
    assert data_subs == [(DataType(HyperliquidAllDexsAssetCtxs.__name__), HYPERLIQUID_CLIENT_ID)]

    # Mismatched DEX entry ("xyz" claiming BTC) must be ignored; authoritative premium preserved
    ws_all = HyperliquidAllDexsAssetCtxs.from_json(
        {
            "entries": [
                {
                    "dex": "",
                    "instrument_id": "BTC-USD-PERP.HYPERLIQUID",
                    "mark_price": "60120.0",
                    "oracle_price": "60000.0",
                    "prev_day_price": "59000.0",
                    "funding_rate": "0.00015",
                    "open_interest": "1000.0",
                    "premium": "0.0025",
                    "day_ntl_volume": "1000000",
                    "day_base_volume": "16",
                },
                {
                    "dex": "xyz",
                    "instrument_id": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
                    "mark_price": "20100.0",
                    "oracle_price": "20000.0",
                    "prev_day_price": "19900.0",
                    "funding_rate": "0.0001",
                    "open_interest": "500.0",
                    "premium": "0.005",
                    "day_ntl_volume": "500000",
                    "day_base_volume": "25",
                },
                {
                    "dex": "xyz",
                    "instrument_id": "BTC-USD-PERP.HYPERLIQUID",
                    "mark_price": "1.0",
                    "oracle_price": "1.0",
                    "prev_day_price": "1.0",
                    "funding_rate": "0.99",
                    "open_interest": "999999.0",
                    "premium": "0.99",
                    "day_ntl_volume": "1",
                    "day_base_volume": "1",
                },
            ],
            "ts_event": t06,
            "ts_init": t06,
        }
    )
    bridge.on_data(CustomData(DataType(HyperliquidAllDexsAssetCtxs.__name__), ws_all))
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0025)
    assert bridge.last_aux["BTC"]["oi"] == pytest.approx(1000.0)
    assert bridge.last_aux["xyz:XYZ100"]["oi"] == pytest.approx(500.0)
    assert order_log[:2] == ["naughty_set_aux", "publish_data"]

    # Unrelated OI tick preserves authoritative premium
    ws_oi = HyperliquidOpenInterest(btc_iid, Decimal("2222.5"), t06 + 1, t06 + 1)
    bridge.on_data(CustomData(DataType(HyperliquidOpenInterest.__name__), ws_oi))
    assert bridge.last_aux["BTC"]["oi"] == pytest.approx(2222.5)
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0025)

    # Mark price update recomputes synthesized premium from mark & oracle
    bridge.on_mark_price(
        SimpleNamespace(
            instrument_id=btc_iid,
            value=SimpleNamespace(as_double=lambda: 60_300.0),
            ts_event=t06 + 2,
        )
    )
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx((60_300.0 - 60_000.0) / 60_000.0)

    # Pre-rebalance :00 bar captures qty=2.0 before rebalance closes position
    bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
    bridge.on_bar(
        SimpleNamespace(
            bar_type=bt, ts_event=t06, close=SimpleNamespace(as_double=lambda: 50_000.0)
        )
    )
    assert ledger_fsm.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
    live_positions.clear()

    # Delayed 06:00 funding attributes to pre-rebalance qty=2.0 at mark_px=60300.0 & checkpoints
    bridge.on_funding_rate(
        SimpleNamespace(instrument_id=btc_iid, rate=0.0001, ts_event=t06 + 15 * _NS_PER_SEC)
    )
    assert ledger_fsm.phase is FundingLedgerPhase.IDLE
    assert ledger_fsm.cumulative_funding == pytest.approx(-2.0 * 60_300.0 * 0.0001)
    assert bridge.checkpoints_written == 1
    assert state_file.is_file()

    # Next bar at 07:00 triggers periodic bar_flush checkpoint
    bridge.on_bar(
        SimpleNamespace(
            bar_type=bt, ts_event=t07, close=SimpleNamespace(as_double=lambda: 50_500.0)
        )
    )
    assert bridge.checkpoints_written == 2

    # Shutdown cancels max_seconds timer
    bridge.shutdown(reason="done")
    assert canceled_timers == ["naughty-max-seconds-ORD-1"]
    assert stop_calls == 0


def test_bridge_liquidation_bucketing_causal_reset_and_mtm_no_starvation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Liquidation ticks bucket causally per bar; multi-symbol MTM flushes without starvation."""
    assert {"liq_buy_usd", "liq_sell_usd"} == set(OXARCHIVE_LIVE_STREAMS)
    bar1_close_ms = (1_780_000_080_000 // 60_000) * 60_000
    bar1_ns = bar1_close_ms * 1_000_000
    bar2_ns = (bar1_close_ms + 60_000) * 1_000_000
    bar3_ns = (bar1_close_ms + 120_000) * 1_000_000
    tick_sent = threading.Event()

    class _LiqWS:
        def __init__(self) -> None:
            self._payloads = [
                json.dumps(
                    {
                        "type": "data",
                        "channel": "liquidations",
                        "symbol": "BTC",
                        "data": [
                            {
                                "timestamp": bar1_close_ms - 15_000,
                                "side": "A",
                                "price": 60_000.0,
                                "size": 0.2,
                            },
                            {
                                "timestamp": bar1_close_ms - 5_000,
                                "side": "B",
                                "price": 70_000.0,
                                "size": 0.1,
                            },
                            # Bar 2 tick: must not leak into bar 1
                            {
                                "timestamp": bar1_close_ms + 10_000,
                                "side": "A",
                                "price": 50_000.0,
                                "size": 0.5,
                            },
                        ],
                    }
                )
            ]

        async def send(self, _raw: str) -> None:
            return None

        async def recv(self) -> str:
            if self._payloads:
                msg = self._payloads.pop(0)
                tick_sent.set()
                return msg
            await asyncio.sleep(5.0)
            return "{}"

    @asynccontextmanager
    async def _ws_factory(_url: str, **_kwargs: Any):
        yield _LiqWS()

    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    eth_iid = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    bar_type = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")
    pushed: list[tuple[str, dict[str, float]]] = []

    with LiveLedger.for_state_dir(tmp_path) as ledger:
        ledger.record_session_start(
            run_name="liq-mtm",
            mode="paper",
            strategy_name="liq",
            trader_id="LIQ-1",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC", "ETH"),
            initial_capital=10_000.0,
            started_at_ns=bar1_ns,
        )
        for pid, iid, sym, px in (
            ("P-BTC", btc_iid, "BTC", 50_000.0),
            ("P-ETH", eth_iid, "ETH", 3_000.0),
        ):
            ledger.upsert_position(
                position_id=pid,
                instrument_id=str(iid),
                symbol=sym,
                side="LONG",
                qty=1.0,
                signed_qty=1.0,
                avg_px_open=px,
                mark_px=px,
                realized_pnl=0.0,
                commission=0.0,
                ts_opened=bar1_ns,
                ts_updated=bar1_ns,
            )

        bridge = _SpyBridgeActor()
        bridge.configure(
            compiled_strategy=SimpleNamespace(
                naughty_set_aux=lambda sym, vals, **_kw: pushed.append((sym, dict(vals)))
            ),
            symbol_by_inst_id={btc_iid: "BTC", eth_iid: "ETH"},
            hl_adapter=Hyperliquid(hip3=False),
            tradfi_adapters=(),
            event_logger=_JsonlEventLogger(None),
            mode="paper",
            strategy_name="liq",
            trader_id="LIQ-1",
            timeframe="1m",
            traded_symbols=("BTC", "ETH"),
            reference_symbols=(),
            subscription_plan=LiveSubscriptionPlan(funding_rates=False, liquidations=True),
            ox_adapter=OxArchive(api_key="test-key", ws_connect=_ws_factory),
            ledger=ledger,
        )
        bridge.on_start()
        try:
            assert tick_sent.wait(timeout=2.0)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and bridge._liq_stream is not None:
                if len(bridge._liq_stream._buffer) >= 3:
                    break
                time.sleep(0.01)

            bridge.on_bar(SimpleNamespace(bar_type=bar_type, ts_event=bar1_ns, close=60_000.0))
            assert pushed[-1] == ("BTC", {"liq_buy_usd": 7_000.0, "liq_sell_usd": 12_000.0})

            bridge.on_bar(SimpleNamespace(bar_type=bar_type, ts_event=bar2_ns, close=59_500.0))
            assert pushed[-1] == ("BTC", {"liq_buy_usd": 0.0, "liq_sell_usd": 25_000.0})

            bridge.on_bar(SimpleNamespace(bar_type=bar_type, ts_event=bar3_ns, close=59_800.0))
            assert pushed[-1] == ("BTC", {"liq_buy_usd": 0.0, "liq_sell_usd": 0.0})

            # Multi-symbol mark-to-market throttling flushes buffered ETH alongside busy BTC
            clock = [time.monotonic() + 10.0]
            bridge_mod = importlib.import_module("naughty.live.bridge")
            monkeypatch.setattr(bridge_mod.time, "monotonic", lambda: clock[0])

            def _mk(iid: InstrumentId, val: float, ts: int) -> Any:
                return SimpleNamespace(
                    instrument_id=iid,
                    value=SimpleNamespace(as_double=lambda v=val: v),
                    ts_event=ts,
                )

            bridge.on_mark_price(_mk(btc_iid, 51_000.0, bar3_ns + _NS_PER_SEC))
            clock[0] += 0.2
            bridge.on_mark_price(_mk(eth_iid, 3_200.0, bar3_ns + 2 * _NS_PER_SEC))
            clock[0] += 0.9
            bridge.on_mark_price(_mk(btc_iid, 51_500.0, bar3_ns + 3 * _NS_PER_SEC))
            with LiveLedgerReader(ledger.path) as rdr:
                by_sym = {p.symbol: p for p in rdr.positions()}
                assert by_sym["BTC"].mark_px == pytest.approx(51_500.0)
                assert by_sym["ETH"].mark_px == pytest.approx(3_200.0)
        finally:
            bridge.on_stop()

        assert bridge.liquidations_received == 3


def test_custom_aux_poller_coalescing_error_isolation_and_secret_redaction(tmp_path: Path) -> None:
    """Aux pollers coalesce values, isolate errors, redact secrets, and validate intervals."""
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    secret_attr = "my-internal-poller-secret-42"
    secret_bearer = "tok_live_secret_bearer_999"
    secret_oxa = "oxa_live_key_1234567890abcdef"
    secret_qparam = "qp_secret_value_77"

    failing = _FakeAuxPoller(
        "failing_ox",
        frozenset({"pos_long_entry"}),
        interval_secs=0.02,
        api_key=secret_attr,
        payload_fn=lambda *_a: (_ for _ in ()).throw(
            RuntimeError(
                f"HTTP 401 Authorization: Bearer {secret_bearer} "
                f"url=https://api.0xarchive.io?api_key={secret_qparam} "
                f"key={secret_oxa} raw={secret_attr}"
            )
        ),
    )
    healthy = _FakeAuxPoller(
        "healthy_aux",
        frozenset({"vwap_breadth_pct", "unused_stream"}),
        interval_secs=0.02,
        payload_fn=lambda syms, req, idx, _ms: {
            sym: {"vwap_breadth_pct": 0.5 + 0.05 * idx, "bad_nan": math.nan}
            for sym in syms
            if "vwap_breadth_pct" in req
        },
    )
    disjoint = _FakeAuxPoller("disjoint", frozenset({"unrelated"}), interval_secs=0.01)
    assert isinstance(healthy, LiveAuxPollerProtocol)

    events_path = tmp_path / "events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)
    delivered: list[tuple[str, dict[str, float]]] = []
    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=SimpleNamespace(
            naughty_set_aux=lambda sym, vals, **_kw: delivered.append((sym, dict(vals)))
        ),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="aux_poller_test",
        trader_id="AUX-1",
        timeframe="15m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        custom_aux_pollers=(failing, healthy, disjoint),
        required_streams=frozenset({"pos_long_entry", "vwap_breadth_pct"}),
        subscription_plan=LiveSubscriptionPlan(funding_rates=False, poll_custom_aux=True),
    )
    assert len(bridge.custom_aux_pollers) == 2

    bridge.on_start()
    try:
        assert failing.second_poll.wait(timeout=2.0)
        assert healthy.second_poll.wait(timeout=2.0)
        time.sleep(0.02)
        bar = SimpleNamespace(
            bar_type=BarType.from_str("BTC-USD-PERP.HYPERLIQUID-15-MINUTE-LAST-EXTERNAL"),
            ts_event=1_780_000_000_000_000_000,
            close=SimpleNamespace(as_double=lambda: 90_000.0),
        )
        bridge.on_bar(bar)
    finally:
        bridge.shutdown(reason="done")
        ev_logger.close()

    assert disjoint.calls == []
    assert all(req == frozenset({"vwap_breadth_pct"}) for _, req, _ in healthy.calls)
    assert bridge.last_aux["BTC"]["vwap_breadth_pct"] >= 0.60
    assert "bad_nan" not in bridge.last_aux["BTC"]
    assert any(
        dtype == AUX_STREAM_DATA_TYPE
        and isinstance(payload, CustomData)
        and isinstance(payload.data, AuxStreamUpdate)
        for dtype, payload in bridge.published
    )

    raw_log = events_path.read_text(encoding="utf-8")
    for secret in (secret_attr, secret_bearer, secret_oxa, secret_qparam):
        assert secret not in raw_log
    assert "<redacted>" in raw_log

    # Invalid poll interval rejected at configure()
    for bad_iv in (0.0, -1.0, math.nan, math.inf, True):
        bad_poller = _FakeAuxPoller(
            "bad", frozenset({"vwap_breadth_pct"}), interval_secs=cast("Any", bad_iv)
        )
        with pytest.raises(ValueError, match="live_poll_interval_secs"):
            _SpyBridgeActor().configure(
                compiled_strategy=SimpleNamespace(),
                symbol_by_inst_id={btc_iid: "BTC"},
                hl_adapter=Hyperliquid(hip3=False),
                tradfi_adapters=(),
                event_logger=_JsonlEventLogger(None),
                mode="paper",
                strategy_name="bad",
                trader_id="BAD",
                timeframe="15m",
                traded_symbols=("BTC",),
                reference_symbols=(),
                custom_aux_pollers=(bad_poller,),
                required_streams=frozenset({"vwap_breadth_pct"}),
            )


def test_paper_and_live_lifecycle_warmup_reload_hooks_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nt.paper() and nt.live() cover warmup, reload, locks, hooks, knobs, and safety gates."""

    class _FakeBulkWarmupAdapter:
        def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
            self._frames = frames
            self.bulk_calls: list[tuple[tuple[str, ...], str, int]] = []

        @property
        def name(self) -> str:
            return "fake_archive"

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(
                name="fake_archive",
                provides_ohlcv=True,
                provides_streams=frozenset({"funding"}),
                tradeable=True,
                symbols=frozenset(self._frames.keys()),
            )

        def can_provide_symbol(self, symbol: str) -> bool:
            return symbol in self._frames

        def load_backtest(self, *_a: Any, **_kw: Any) -> AdapterDataBundle | None:
            return None

        def hydrate_warmup_bulk(
            self,
            symbols: Sequence[str],
            *,
            timeframe: str,
            lookback_bars: int,
            required_streams: frozenset[str] = frozenset(),
        ) -> Mapping[str, pl.DataFrame]:
            del required_streams
            self.bulk_calls.append((tuple(symbols), timeframe, int(lookback_bars)))
            return {s: self._frames[s].tail(lookback_bars) for s in symbols if s in self._frames}

    frames = {
        "BTC": _make_hourly_df([100.0 + i for i in range(6)], funding_rates=[0.0001] * 6),
        "ETH": _make_hourly_df([50.0 + i for i in range(6)], funding_rates=[0.0002] * 6),
    }
    archive = _FakeBulkWarmupAdapter(frames)
    assert isinstance(archive, WarmupAdapterProtocol)

    builder_log: list[tuple[str, Any]] = []
    btc_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
    eth_bt = BarType.from_str("ETH-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
    captured_steps: list[tuple[int, dict[str, float]]] = []
    node_running = threading.Event()

    def _drive_bars(actors: list[Any], _strats: list[Any], stop_flag: threading.Event) -> None:
        node_running.set()
        bridge = actors[0]
        t1, t2 = T0_NS + 10 * HOUR_NS, T0_NS + 11 * HOUR_NS
        bridge.on_bar(SimpleNamespace(bar_type=btc_bt, ts_event=t1, close=60_000.0))
        bridge.on_bar(SimpleNamespace(bar_type=eth_bt, ts_event=t1, close=3_000.0))
        bridge.on_bar(SimpleNamespace(bar_type=btc_bt, ts_event=t2, close=60_500.0))
        bridge.on_bar(SimpleNamespace(bar_type=eth_bt, ts_event=t2, close=3_050.0))
        assert stop_flag.wait(timeout=3.0)

    _patch_live_node(monkeypatch, on_run=_drive_bars, builder_log=builder_log)

    state_dir = tmp_path / "paper_runtime"
    custom_fee = _SimpleFeeModel(0.0005)
    stop_ev = threading.Event()

    def _trigger_stop() -> None:
        if node_running.wait(timeout=2.0):
            stop_ev.set()

    stopper = threading.Thread(target=_trigger_stop, daemon=True)
    stopper.start()

    model1 = _CountingPortfolioModel({"BTC": 0.5, "ETH": -0.5})
    strat1 = (
        nt.Strategy("paper_lifecycle")
        .use(Hyperliquid(hip3=False), archive)
        .weights(model=model1, every="6h")
    )
    res1 = nt.paper(
        strat1,
        timeframe="1h",
        fee_model=custom_fee,
        settle_funding=True,
        state_dir=state_dir,
        run_name="lifecycle-slug",
        hydrate_warmup=True,
        warmup_bars=6,
        stop_event=stop_ev,
        on_bar_step=lambda ts, closes: captured_steps.append((ts, dict(closes))),
        _manifest_target="strategies/demo.py",
    )
    stopper.join(timeout=2.0)

    assert res1.traded_symbols == ("BTC", "ETH")
    assert res1.warmup_bars_loaded == 12
    assert res1.bars_received == 4
    assert len(captured_steps) == 2
    assert captured_steps[0][1] == {"BTC": 60_000.0, "ETH": 3_000.0}
    assert captured_steps[1][1] == {"BTC": 60_500.0, "ETH": 3_050.0}
    assert res1.ledger_path == state_dir / LEDGER_FILENAME
    assert (state_dir / "strategy_state.json").is_file()
    assert (state_dir / "state.json").is_file()
    with LiveLedgerReader(state_dir / LEDGER_FILENAME) as rdr:
        meta = rdr.meta()
        assert (
            meta is not None
            and meta.run_name == "lifecycle-slug"
            and meta.stopped_at_ns is not None
        )

    # Restart restores strategy_state.json BEFORE warmup so stateful model does NOT double-step
    _patch_live_node(monkeypatch)
    model2 = _CountingPortfolioModel({"BTC": 0.0, "ETH": 0.0})
    strat2 = (
        nt.Strategy("paper_lifecycle")
        .use(Hyperliquid(hip3=False), archive)
        .weights(model=model2, every="6h")
    )
    nt.paper(strat2, timeframe="1h", state_dir=state_dir, hydrate_warmup=True, warmup_bars=6)
    assert model2.bars_seen == 6

    # Locked state_dir rejects concurrent writer WITHOUT clobbering run.json
    locked_dir = tmp_path / "locked_run"
    with StateDirLock(locked_dir):
        mark_manifest_started(
            state_dir=locked_dir,
            name="active-owner",
            mode="paper",
            strategy_name="demo",
            target="owner.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=424242,
        )
        with pytest.raises(StateDirLockError):
            nt.paper(
                strat2, timeframe="1m", symbol="BTC", state_dir=locked_dir, run_name="intruder"
            )
        preserved = load_run_manifest(locked_dir)
        assert (
            preserved is not None and preserved.name == "active-owner" and preserved.pid == 424242
        )

    # nt.live() requires confirm_live=True
    with pytest.raises(RuntimeError, match="confirm_live=True"):
        nt.live(strat2, timeframe="1m", symbol="BTC")

    # nt.live() forwards LiveNodeBuilder knobs (cache_db, reconciliation, stale_stream_recovery)
    live_log: list[tuple[str, Any]] = []
    _patch_live_node(monkeypatch, builder_log=live_log)
    live_dir = tmp_path / "live_knobs"
    cache_db = RedisCacheConfig()
    exec_cfg = LiveExecutionEngineConfig(reconciliation=False)
    pure_hl = nt.Strategy("pure_hl").use(Hyperliquid(hip3=False)).weights(close * 0.0)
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
        cache_database_config=cache_db,
        exec_engine_config=exec_cfg,
    )
    assert live_res.mode == "live" and live_res.warmup_bars_loaded == 0
    events = [
        json.loads(line)["event"]
        for line in (live_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "warmup_native_request_bars" in events
    call_names = [name for name, _ in live_log]
    assert call_names.index("with_exec_engine_config") < call_names.index("with_reconciliation")
    assert "with_cache_database_factory" in call_names

    # Parameter validation guards
    for bad_secs in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="max_seconds"):
            nt.paper(pure_hl, timeframe="1m", symbol="BTC", max_seconds=cast("Any", bad_secs))
    for bad_lb in (-1, True):
        with pytest.raises(ValueError, match="reconciliation_lookback_mins"):
            nt.live(
                pure_hl,
                timeframe="1m",
                symbol="BTC",
                confirm_live=True,
                reconciliation_lookback_mins=cast("Any", bad_lb),
            )
    for bad_to in (0, -5, True):
        with pytest.raises(ValueError, match="timeout_connection_secs"):
            nt.paper(
                pure_hl, timeframe="1m", symbol="BTC", timeout_connection_secs=cast("Any", bad_to)
            )

    # _build_live_instrument_map respects universe(exclude=...) and model.exclude_symbols
    class _ExcludedModel(_CountingPortfolioModel):
        exclude_symbols: frozenset[str] = frozenset({"PAXG", "USDC"})

    hl_std = Hyperliquid(hip3=False)
    monkeypatch.setattr(
        hl_std,
        "fetch_perp_universe",
        lambda *, exclude=(), timeout=6.0: [
            s for s in ("BTC", "ETH", "PAXG", "PURR", "USDC", "SOL") if s not in set(exclude)
        ],
    )
    excl_strat = (
        nt.Strategy("excl_live")
        .use(hl_std)
        .universe(exclude=("PURR",))
        .weights(model=_ExcludedModel(), every="6h")
    )
    _, traded_ex, refs_ex = _build_live_instrument_map(excl_strat, hl_std, None, None)
    assert traded_ex == ("BTC", "ETH", "SOL")
    assert refs_ex == ()


# ---------------------------------------------------------------------------
# 4. Signal Feed (TradeGwSignalFeed) Protocol, Auth, Backpressure & Wiring
# ---------------------------------------------------------------------------


def test_signal_feed_config_validation_import_token_and_publish_isolation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Import tokens never leak auth secrets; publish normalizes -0.0 and isolates snapshots."""
    with TradeGwSignalFeed(
        strategy="My Strat",
        port=0,
        target_mode="equity_pct",
        auth_token="sup3r-secret",
        advertise_url="ws://host.docker.internal:8765",
        disconnect_flatten_after_ms=30_000,
        exec_style="chase_limit",
    ) as feed:
        printed = capsys.readouterr().out.strip()
        token = feed.import_token()
        assert printed == token
        decoded = _decode_import_token(token)
        assert decoded["version"] == 1
        assert decoded["config"] == {
            "url": "ws://host.docker.internal:8765",
            "auth_mode": "bearer",
            "disconnect_flatten_after_ms": 30_000,
        }
        assert decoded["mapping"]["target_mode"] == "equity_pct"
        assert decoded["mapping"]["policy"] == {"exec_style": "chase_limit"}
        assert "sup3r-secret" not in json.dumps(decoded)
        # Double start is idempotent
        first_url = feed.url
        feed.start()
        assert feed.url == first_url
    assert not feed.is_running
    feed.stop()  # idempotent

    # Host URL formatting (IPv4/IPv6/unspecified)
    assert TradeGwSignalFeed(host="0.0.0.0", port=8765).url == "ws://127.0.0.1:8765"
    assert TradeGwSignalFeed(host="::", port=8765).url == "ws://[::1]:8765"
    assert TradeGwSignalFeed(host="2001:db8::1", port=8765).url == "ws://[2001:db8::1]:8765"

    # Publish mapping, -0.0 normalization, overrides, and defensive copy isolation
    mapper = TradeGwSignalFeed(
        strategy="mapper",
        symbol_map={"BTC": "BTCUSDT"},
        target_mode="equity_pct",
        account="hl-main",
        max_notional_usd=5_000.0,
    )
    msg = mapper.publish("BTC", Decimal("-0.0"), reference_price=Decimal("50000.5"), ts_ns=1)
    assert msg["symbol"] == "BTCUSDT"
    assert msg["target_value"] == 0.0 and math.copysign(1.0, msg["target_value"]) == 1.0
    assert msg["reference_price"] == 50_000.5
    snap = mapper.latest()
    snap["BTCUSDT"]["target_value"] = 999.0
    assert mapper.latest()["BTCUSDT"]["target_value"] == 0.0

    # Invalid publish arguments do not mutate seq or latest()
    clean = TradeGwSignalFeed(strategy="val")
    bad_pub_cases: list[tuple[str, Any, dict[str, Any], type[Exception]]] = [
        ("BTC", float("nan"), {}, ValueError),
        ("BTC", True, {}, TypeError),
        ("", 0.0, {}, ValueError),
        ("BTC", 0.0, {"reference_price": 0.0}, ValueError),
        ("BTC", 0.0, {"ts_ns": 10**30}, ValueError),
    ]
    for sym, val, kw, exc_t in bad_pub_cases:
        with pytest.raises(exc_t):
            clean.publish(sym, val, **kw)
    assert clean.published_count == 0 and clean.latest() == {}

    # Busy port fails cleanly
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = int(sock.getsockname()[1])
        busy_feed = TradeGwSignalFeed(host="127.0.0.1", port=busy_port, announce=False)
        with pytest.raises(RuntimeError, match="failed to start"):
            busy_feed.start()
        assert not busy_feed.is_running


@pytest.mark.asyncio
async def test_signal_feed_ws_replay_concurrency_auth_backpressure_and_fanout() -> None:
    """WS feed enforces monotonic replay, concurrent safety, bearer auth, and bounded queues."""
    # 1. Monotonic snapshot replay + live updates + reconnect ordering
    with TradeGwSignalFeed(strategy="btc_eth", port=0, account="hl-main", announce=False) as feed:
        feed.publish("BTC", 0.5, reference_price=100.0, ts_ns=1_000_000_000)  # seq 1
        feed.publish("ETH", -1.0, reference_price=20.0, ts_ns=2_000_000_000)  # seq 2
        feed.publish("BTC", -0.25, reference_price=105.0, ts_ns=3_000_000_000)  # seq 3

        async with connect(feed.url, open_timeout=5) as ws1:
            hello = await _recv_json(ws1)
            assert hello["type"] == "hello" and hello["symbols"] == ["BTC", "ETH"]
            s1, s2 = await _recv_json(ws1), await _recv_json(ws1)
            assert (s1["symbol"], s1["source_seq"]) == ("ETH", 2)
            assert (s2["symbol"], s2["source_seq"]) == ("BTC", 3)

            feed.publish("ETH", 0.75, ts_ns=4_000_000_000)  # seq 4
            upd = await _recv_json(ws1)
            assert (upd["symbol"], upd["source_seq"], upd["target_value"]) == ("ETH", 4, 0.75)

        async with connect(feed.url, open_timeout=5) as ws2:
            await _recv_json(ws2)  # hello
            r1, r2 = await _recv_json(ws2), await _recv_json(ws2)
            assert [(r1["symbol"], r1["source_seq"]), (r2["symbol"], r2["source_seq"])] == [
                ("BTC", 3),
                ("ETH", 4),
            ]

    # 2. Concurrent connect + publish never duplicates or regresses source_seq
    with TradeGwSignalFeed(strategy="concurrent", port=0, announce=False) as cfeed:
        total = 25
        gate = threading.Event()

        def _pub() -> None:
            gate.wait(timeout=2.0)
            for idx in range(1, total + 1):
                cfeed.publish("BTC" if idx % 2 else "ETH", float(idx), ts_ns=idx)

        pub_t = threading.Thread(target=_pub, daemon=True)
        pub_t.start()
        gate.set()
        seqs: list[int] = []
        async with connect(cfeed.url, open_timeout=5) as ws:
            await _recv_json(ws)
            while not seqs or seqs[-1] < total:
                seqs.append(int((await _recv_json(ws))["source_seq"]))
        pub_t.join(timeout=2.0)
        assert seqs == sorted(seqs) and len(seqs) == len(set(seqs)) and seqs[-1] == total

    # 3. Bearer auth hardening
    with TradeGwSignalFeed(port=0, auth_token="s3cret", announce=False) as afeed:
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

    # 4. Bounded queue drops oldest for slow client + multi-client fanout + active stop
    with TradeGwSignalFeed(port=0, max_queue=2, announce=False) as qfeed:
        async with connect(qfeed.url, open_timeout=5) as ws1:
            await _recv_json(ws1)
            burst_done = threading.Event()

            def _burst() -> None:
                for idx in range(1, 6):
                    qfeed.publish("BTC", float(idx), ts_ns=idx)
                burst_done.set()

            assert qfeed._loop is not None
            qfeed._loop.call_soon_threadsafe(_burst)
            assert await asyncio.to_thread(burst_done.wait, 2.0)
            m1, m2 = await _recv_json(ws1), await _recv_json(ws1)
            assert (m1["source_seq"], m2["source_seq"]) == (4, 5)

    ffeed = TradeGwSignalFeed(port=0, announce=False)
    ffeed.start()
    try:
        async with connect(ffeed.url, open_timeout=5) as ws1:
            await _recv_json(ws1)
            ws2 = await connect(ffeed.url, open_timeout=5)
            try:
                await _recv_json(ws2)
                assert ffeed.client_count == 2
                await ws1.send('{"type":"noop"}')
                ffeed.publish("BTC", 1.25, ts_ns=10)
                assert (await _recv_json(ws1))["target_value"] == 1.25
                assert (await _recv_json(ws2))["target_value"] == 1.25
                await ws1.close()
                await _wait_for(lambda: ffeed.client_count == 1)
                await asyncio.to_thread(ffeed.stop)
                assert not ffeed.is_running and ffeed.client_count == 0
                with pytest.raises(ConnectionClosed):
                    await _recv_json(ws2)
            finally:
                await ws2.close()
    finally:
        ffeed.stop()


def test_signal_feed_zero_bar_lag_and_paper_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    """Position opens/changes/closes publish with zero bar lag; paper() respects feed ownership."""
    inst = make_linear_perp("BTCUSDT", "BINANCE", min_qty="0.001", lot_size="0.001")
    bars = make_bars_from_closes(
        inst, [100.0, 110.0, 120.0, 90.0], start_ns=T0_NS, step_ns=HOUR_NS, volume=10_000.0
    )
    weight = nt.when(close >= 120.0, 0.5).otherwise(nt.when(close >= 110.0, 0.2).otherwise(0.0))
    compiled = (
        nt.Strategy("zero_lag")
        .weights(weight, every="1h")
        .compile(instruments={"BTC": str(inst.id)}, timeframe="1h")
    )
    feed = _RecordingFeed()
    _wire_signal_feed(feed, compiled=compiled, symbol_by_inst_id={inst.id: "BTC"}, last_prices={})
    run_engine(compiled, instruments=[inst], bars=bars, capital=100_000.0)

    assert len(feed.calls) == 3
    (t_open, p_open, ts_open), (t_chg, p_chg, ts_chg), (t_close, _, ts_close) = feed.calls
    assert ts_open == T0_NS + 2 * HOUR_NS and t_open["BTC"] > 0.0 and p_open == {"BTC": 110.0}
    assert (
        ts_chg == T0_NS + 3 * HOUR_NS and t_chg["BTC"] > t_open["BTC"] and p_chg == {"BTC": 120.0}
    )
    assert ts_close == T0_NS + 4 * HOUR_NS and t_close["BTC"] == 0.0
    assert math.copysign(1.0, t_close["BTC"]) == 1.0

    # Paper ownership: caller-started stays running, auto-started stops on error, non-qty rejected
    strat = nt.Strategy("sf_own").weights(close * 0.0)
    for bad_mode in ("equity_pct", "notional_usd"):
        bad_feed = TradeGwSignalFeed(port=0, target_mode=cast("Any", bad_mode), announce=False)
        with pytest.raises(ValueError, match="target_mode"):
            nt.paper(strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, signal_feed=bad_feed)
    with pytest.raises(ValueError, match="paper mode"):
        _run_node(strat, mode="live", signal_feed=_RecordingFeed())

    _patch_live_node(monkeypatch)
    caller_feed = _RecordingFeed()
    caller_feed.start()
    nt.paper(strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, signal_feed=caller_feed)
    assert caller_feed.is_running and (caller_feed.started, caller_feed.stopped) == (1, 0)

    def _boom(_a: list[Any], _s: list[Any], _f: threading.Event) -> None:
        raise RuntimeError("node boom")

    _patch_live_node(monkeypatch, on_run=_boom)
    auto_feed = _RecordingFeed()
    with pytest.raises(RuntimeError, match="node boom"):
        nt.paper(strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, signal_feed=auto_feed)
    assert not auto_feed.is_running and (auto_feed.started, auto_feed.stopped) == (1, 1)

    # nt.signal_feed() wrapper forwards options cleanly
    monkeypatch.setattr(
        NaughtyStrategy,
        "portfolio",
        property(lambda _self: SimpleNamespace(net_position=lambda _id: Decimal("1.0"))),
        raising=False,
    )
    _patch_live_node(monkeypatch)
    sf_res = nt.signal_feed(
        strat,
        port=0,
        announce=False,
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
    )
    assert sf_res.signal_feed_url is not None and sf_res.signal_feed_url.startswith("ws://")


# ---------------------------------------------------------------------------
# 5. Service Lifecycle, Stop Safety & Report Table Renderer
# ---------------------------------------------------------------------------


def test_service_paths_status_escaping_and_stop_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service helpers enforce slugs, escaping, secret rejection, RunStatus, and stop safety."""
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

    # Explicit RunStatus: UNKNOWN -> STALE (never signals reused PID) -> STOPPED
    empty = tmp_path / "empty"
    empty.mkdir()
    assert inspect_run_status(empty).status is RunStatus.UNKNOWN

    stale = tmp_path / "stale"
    stale.mkdir()
    mark_manifest_started(
        state_dir=stale,
        name="stale",
        mode="paper",
        strategy_name="demo",
        target="demo.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=os.getpid(),
    )
    assert inspect_run_status(stale).status is RunStatus.STALE
    stale_res = stop_run(stale)
    assert stale_res.stopped_via == "already_stopped" and stale_res.status is RunStatus.STOPPED

    # Systemd unit escaping, newline injection hardening, and secret refusal
    exec_start = build_service_exec_start(
        mode="paper",
        target="/tmp/dir$var/strat%1.py",
        state_dir=tmp_path / "run$1",
        name="bot-1",
        params=["tag=$HOME"],
        python_executable="/usr/bin/python3",
    )
    assert "$$var" in exec_start and "%%1.py" in exec_start and "tag=$$HOME" in exec_start
    work_dir = tmp_path / "work$dir"
    work_dir.mkdir()
    env_file = tmp_path / "env$file.env"
    env_file.write_text("FOO=bar\n", encoding="utf-8")
    unit = render_systemd_unit(
        name="bot-1",
        mode="paper",
        strategy_name="bad\nExecStart=/bin/evil\r%u",
        exec_start=exec_start,
        working_dir=work_dir,
        env_file=env_file,
    )
    assert "\nExecStart=/bin/evil" not in unit and "%%u" in unit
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
    mark_manifest_started(
        state_dir=corrupt_dir,
        name="corrupt",
        mode="paper",
        strategy_name="demo",
        target="demo.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=os.getpid(),
    )
    lock_path = corrupt_dir / ".lock"
    lock_path.write_text("not-a-pid\n", encoding="ascii")
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        insp = inspect_run_status(corrupt_dir)
        assert insp.lock_held is True and insp.pid is None
        with pytest.raises(ServiceError, match="no valid PID"):
            stop_run(corrupt_dir)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Inactive unit skips systemctl stop
    sd_dir = tmp_path / "sd"
    sd_dir.mkdir()
    inactive = tmp_path / "inactive"
    inactive.mkdir()
    mark_manifest_started(
        state_dir=inactive,
        name="inact",
        mode="paper",
        strategy_name="demo",
        target="demo.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=None,
        unit_name="naughty-inact.service",
    )
    mark_manifest_stopped(inactive)
    seen_cmds: list[list[str]] = []

    def _inactive_runner(cmd: Sequence[str]) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        seen_cmds.append(cmd_list)
        if len(cmd_list) >= 3 and cmd_list[2] == "is-active":
            return CommandResult(3, stdout="inactive\n")
        return CommandResult(0)

    inact_res = stop_run(inactive, systemd_dir=sd_dir, command_runner=_inactive_runner)
    assert inact_res.stopped_via == "already_stopped"
    assert not any(len(c) >= 3 and c[2] == "stop" for c in seen_cmds)


def test_stop_real_subprocess_sigterm_and_force_sigkill(tmp_path: Path) -> None:
    """stop_run stops locked subprocess via SIGTERM and escalates to SIGKILL with force=True."""
    state_a = tmp_path / "proc_graceful"
    state_a.mkdir()
    graceful_code = (
        "import signal, sys, time; from naughty.live.state import StateDirLock\n"
        "stop = False\n"
        "def h(s, f): global stop; stop = True\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "with StateDirLock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    while not stop: time.sleep(0.02)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", graceful_code, str(state_a)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
        mark_manifest_started(
            state_dir=state_a,
            name="proc-graceful",
            mode="paper",
            strategy_name="demo",
            target="demo.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=proc.pid,
        )
        assert inspect_run_status(state_a).status is RunStatus.RUNNING
        res = stop_run(state_a, timeout=5.0)
        assert res.stopped_via == "sigterm" and res.status is RunStatus.STOPPED
        proc.wait(timeout=5.0)
        assert inspect_run_status(state_a).status is RunStatus.STOPPED
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)

    state_b = tmp_path / "proc_force"
    state_b.mkdir()
    stubborn_code = (
        "import signal, sys, time; from naughty.live.state import StateDirLock\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "with StateDirLock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    time.sleep(30)\n"
    )
    proc2 = subprocess.Popen(
        [sys.executable, "-c", stubborn_code, str(state_b)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc2.stdout is not None and proc2.stdout.readline().strip() == "LOCKED"
        mark_manifest_started(
            state_dir=state_b,
            name="proc-force",
            mode="paper",
            strategy_name="demo",
            target="demo.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=proc2.pid,
        )
        res2 = stop_run(state_b, timeout=0.3, force=True)
        assert res2.stopped_via == "sigkill"
        proc2.wait(timeout=5.0)
        time.sleep(0.05)
        assert inspect_run_status(state_b).status is RunStatus.STOPPED
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=2.0)


def test_report_renderer_alignment_unicode_ascii_and_color_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table renderer keeps equal visible widths with ANSI codes and respects color/encoding."""

    class _EncodingStream(io.TextIOWrapper):
        def __init__(self, *, encoding: str, tty: bool = False) -> None:
            super().__init__(io.BytesIO(), encoding=encoding)
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    green_val = "\033[32m+$1,234.56\033[0m"
    red_val = "\033[31m-$98.76\033[0m"
    tbl_u = render_table(
        ("Symbol", "Net PnL"),
        [("BTC", green_val), ("ETH", red_val)],
        alignments=("left", "right"),
        unicode=True,
        color=True,
    )
    assert "┌" in tbl_u and "│" in tbl_u
    assert len({display_width(line) for line in tbl_u.splitlines()}) == 1
    assert strip_ansi(green_val) == "+$1,234.56"

    tbl_a = render_table(("Symbol", "Net PnL"), [("BTC", "+$10.00")], unicode=False, color=False)
    assert "┌" not in tbl_a and "+" in tbl_a and "|" in tbl_a

    assert supports_unicode(_EncodingStream(encoding="utf-8")) is True
    assert supports_unicode(_EncodingStream(encoding="ascii")) is False

    for var in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "0")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert use_color(_EncodingStream(encoding="utf-8", tty=True)) is False
    monkeypatch.setenv("PYTHON_COLORS", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert use_color(_EncodingStream(encoding="utf-8", tty=False)) is True

    # End-to-end build_run_report + format_run_report with ASCII fallback
    state_dir = tmp_path / "rep_run"
    state_dir.mkdir()
    with LiveLedger.for_state_dir(state_dir) as ledger:
        ledger.record_session_start(
            run_name="rep-run",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=T0_NS,
        )
        ledger.record_session_stop(stopped_at_ns=T0_NS + HOUR_NS)
    mark_manifest_started(
        state_dir=state_dir,
        name="rep-run",
        mode="paper",
        strategy_name="demo",
        target="demo.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=None,
    )
    mark_manifest_stopped(state_dir)
    rep = build_run_report(state_dir)
    ascii_text = format_run_report(rep, unicode=False, color=False)
    assert (
        "┌" not in ascii_text
        and "+" in ascii_text
        and (state_dir / RUN_MANIFEST_FILENAME).is_file()
    )


# ---------------------------------------------------------------------------
# 6. Runtime Hardening: Poll Buffer, JSONL Close-Safety, HTF Flow & Sub-Minute Synth
# ---------------------------------------------------------------------------


def test_runtime_hardening_poll_buffer_jsonl_close_lock_hierarchy_and_universe_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coalescing buffer bounds ref bars, JSONL never reopens after close, and errors propagate."""
    # 1. StateDirLockError & ServiceError inherit from NaughtyError + RuntimeError
    assert issubclass(StateDirLockError, NaughtyError)
    assert issubclass(StateDirLockError, RuntimeError)
    assert issubclass(ServiceError, NaughtyError)

    # 2. _CoalescingPollBuffer coalesces AUX per symbol and bounds REF_BAR queue
    buf = _CoalescingPollBuffer(max_ref_bars=3)
    assert not buf and len(buf) == 0
    buf.put(
        _PollQueueItem(_PollPayloadKind.AUX, "BTC", 10, aux_values={"oi": 100.0, "mark_px": 50.0})
    )
    buf.put(_PollQueueItem(_PollPayloadKind.AUX, "BTC", 20, aux_values={"oi": 150.0}))
    for i in range(5):
        buf.put(
            _PollQueueItem(
                _PollPayloadKind.REF_BAR,
                "SPY",
                (i + 1) * 100,
                open=1.0,
                high=2.0,
                low=0.5,
                close=float(i),
            )
        )
    assert len(buf) == 1 + 3
    drained = buf.drain()
    assert not buf and buf.drain() == []
    aux_items = [x for x in drained if x.kind is _PollPayloadKind.AUX]
    ref_items = [x for x in drained if x.kind is _PollPayloadKind.REF_BAR]
    assert len(aux_items) == 1
    assert aux_items[0].ts_event == 20
    assert aux_items[0].aux_values == {"oi": 150.0, "mark_px": 50.0}
    assert [r.close for r in ref_items] == [2.0, 3.0, 4.0]

    # 3. _JsonlEventLogger never reopens after close()
    log_path = tmp_path / "events.jsonl"
    ev_log = _JsonlEventLogger(log_path)
    ev_log.log("before_close", seq=1)
    ev_log.close()
    assert ev_log.closed is True
    ev_log.log("after_close", seq=2)
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in lines] == ["before_close"]

    # 4. Live instrument map propagates discovery failure or empty universe as CompilationError
    hl = Hyperliquid(hip3=False)
    pm_strat = nt.Strategy("pm_err").use(hl).weights(model=_CountingPortfolioModel(), every="1h")
    monkeypatch.setattr(
        hl, "fetch_perp_universe", lambda **_kw: (_ for _ in ()).throw(RuntimeError("api down"))
    )
    with pytest.raises(CompilationError, match="Failed to discover Hyperliquid perpetual universe"):
        _build_live_instrument_map(pm_strat, hl, None, None)

    monkeypatch.setattr(hl, "fetch_perp_universe", lambda **_kw: [])
    with pytest.raises(CompilationError, match="returned zero tradeable symbols"):
        _build_live_instrument_map(pm_strat, hl, None, None)


def test_bridge_quote_trade_htf_flow_bucketing_nonfinite_filter_and_subminute_synth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bridge drops non-finite aux, buckets base/HTF flow, wires 5s synth, rejects 2nd submin."""
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    base_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")
    htf_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-5-MINUTE-LAST-EXTERNAL")
    dispatched: list[tuple[str, dict[str, float], str | None]] = []

    strat_htf = (
        nt.Strategy("htf_flow")
        .long(enter=(buy_vol > 0.0) & (buy_vol.tf("5m") > 0.0) & (l1_depth_usd > 0.0))
        .size(qty=1.0)
    )
    compiled_htf = strat_htf.compile(instruments={"BTC": str(btc_iid)}, timeframe="1m")
    orig_set_aux = compiled_htf.naughty_set_aux

    def _rec_aux(
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        dispatched.append((symbol, dict(values), timeframe))
        orig_set_aux(symbol, values, timeframe=timeframe, ts_event=ts_event)

    compiled_htf.naughty_set_aux = _rec_aux  # type: ignore[method-assign]

    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=compiled_htf,
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="htf_flow",
        trader_id="HTF-1",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
    )

    # Quote updates compute spread & l1_depth_usd; non-finite/bool aux values are dropped
    t1 = T0_NS + 60 * _NS_PER_SEC
    bridge.on_quote(
        SimpleNamespace(
            instrument_id=btc_iid,
            bid_price=SimpleNamespace(as_double=lambda: 100.0),
            ask_price=SimpleNamespace(as_double=lambda: 102.0),
            bid_size=SimpleNamespace(as_double=lambda: 3.0),
            ask_size=SimpleNamespace(as_double=lambda: 2.0),
            ts_event=t1 - _NS_PER_SEC,
        )
    )
    assert bridge.last_aux["BTC"]["spread"] == pytest.approx(2.0)
    assert bridge.last_aux["BTC"]["l1_depth_usd"] == pytest.approx(5.0 * 101.0)
    bridge._emit_aux(
        "BTC",
        {"good": 1.5, "bad_nan": math.nan, "bad_inf": math.inf, "bad_bool": cast("Any", True)},
        ts_event=t1,
    )
    assert bridge.last_aux["BTC"]["good"] == pytest.approx(1.5)
    assert "bad_nan" not in bridge.last_aux["BTC"]
    assert "bad_inf" not in bridge.last_aux["BTC"]
    assert "bad_bool" not in bridge.last_aux["BTC"]

    # Trades accumulate into both 1m base and 5m HTF buckets
    bridge.on_trade(
        SimpleNamespace(
            instrument_id=btc_iid,
            price=SimpleNamespace(as_double=lambda: 101.0),
            size=SimpleNamespace(as_double=lambda: 4.0),
            aggressor_side=AggressorSide.BUY,
            ts_event=t1 - 10 * _NS_PER_SEC,
        )
    )
    bridge.on_trade(
        SimpleNamespace(
            instrument_id=btc_iid,
            price=SimpleNamespace(as_double=lambda: 100.5),
            size=SimpleNamespace(as_double=lambda: 1.5),
            aggressor_side=AggressorSide.SELL,
            ts_event=t1 - 5 * _NS_PER_SEC,
        )
    )
    bridge.on_bar(SimpleNamespace(bar_type=base_bt, ts_event=t1, close=101.0))
    assert any(
        tf is None and vals == {"buy_vol": 4.0, "sell_vol": 1.5} for _sym, vals, tf in dispatched
    )
    t5 = T0_NS + 5 * 60 * _NS_PER_SEC
    bridge.on_bar(SimpleNamespace(bar_type=htf_bt, ts_event=t5, close=101.0))
    assert any(
        tf == "5m" and vals == {"buy_vol": 4.0, "sell_vol": 1.5} for _sym, vals, tf in dispatched
    )
    bridge.shutdown(reason="done")
    bridge.shutdown(reason="repeat")  # idempotent

    # Sub-minute 5s trade-bar synthesis wiring + drain into compiled strategy
    synth_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-5-SECOND-LAST-EXTERNAL")
    synth_bars_received: list[Any] = []
    fake_stream_bars = [
        SynthesizedBar(
            coin="BTC",
            ts_event=T0_NS + 5 * _NS_PER_SEC,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
            volume=10.0,
            buy_vol=600.0,
            sell_vol=400.0,
            quote_vol=1000.0,
            trade_count=4,
        )
    ]

    class _FakeSynthStream:
        def __init__(self) -> None:
            self.started = False
            self.stopped = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def drain(self) -> list[SynthesizedBar]:
            out = list(fake_stream_bars)
            fake_stream_bars.clear()
            return out

    fake_stream = _FakeSynthStream()
    synth_bridge = _SpyBridgeActor()
    synth_bridge.set_hooks(instrument_obj=None)
    synth_bridge.configure(
        compiled_strategy=SimpleNamespace(
            naughty_set_aux=lambda *_a, **_kw: None,
            on_bar=synth_bars_received.append,
        ),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="synth_5s",
        trader_id="SYN-5S",
        timeframe="5s",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(
            funding_rates=False, synthesize_sub_minute_bars=True
        ),
        sub_minute_bar_types={"BTC": synth_bt},
        trade_bar_stream_factory=lambda *_a, **_kw: fake_stream,
    )
    synth_bridge.on_start()
    try:
        assert fake_stream.started is True
        assert synth_bridge.drain_synthesized_bars() == 1
        assert len(synth_bars_received) == 1
        assert synth_bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(600.0)
        assert synth_bridge.last_aux["BTC"]["sell_vol"] == pytest.approx(400.0)
    finally:
        synth_bridge.shutdown(reason="done")
    assert fake_stream.stopped is True

    # Auxiliary sub-minute timeframe (e.g. 15s on 5s base) rejected in nt.paper()
    _patch_live_node(monkeypatch)
    multi_sub_strat = (
        nt.Strategy("multi_sub")
        .use(Hyperliquid(hip3=False))
        .long(enter=(close > 0.0) & (close.tf("15s") > 0.0))
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="Unsupported auxiliary sub-minute"):
        nt.paper(multi_sub_strat, timeframe="5s", symbol="BTC")


def test_bridge_resilience_cache_error_watermark_and_partial_start_cleanup(tmp_path: Path) -> None:
    """Cache error preserves funding watermark; partial on_start failure cleans up threads."""
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bt_1m = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")

    # 1. positions_open() failure at :00 boundary must NOT advance FundingLedgerFSM watermark
    ledger = FundingLedgerFSM(initial_watermark_ns=10 * HOUR_NS)
    events_err = tmp_path / "cache_err.jsonl"
    ev_logger = _JsonlEventLogger(events_err)

    def _fail_positions() -> list[Any]:
        raise RuntimeError("cache unavailable")

    err_bridge = _SpyBridgeActor()
    err_bridge.set_hooks(open_positions_fn=_fail_positions)
    err_bridge.configure(
        compiled_strategy=SimpleNamespace(),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="cache_err",
        trader_id="RES-1",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(funding_rates=True),
        funding_ledger=ledger,
    )
    err_bridge.on_bar(SimpleNamespace(bar_type=bt_1m, ts_event=11 * HOUR_NS, close=100.0))
    ev_logger.close()
    assert ledger.state.watermark_ns == 10 * HOUR_NS
    rows = [json.loads(ln) for ln in events_err.read_text(encoding="utf-8").splitlines()]
    assert any(r["event"] == "positions_cache_warning" for r in rows)

    # 2. Partial on_start failure (liq stream start raises after poller starts) cleans up cleanly
    poller_started = threading.Event()
    liq_stop_calls = 0

    class _FakeHL(Hyperliquid):
        def fetch_asset_ctxs(
            self,
            symbols: Any = None,
            *,
            timeout: float = 4.0,
            transport: Any = None,
            client: Any = None,
        ) -> dict[str, dict[str, float]]:
            del symbols, timeout, transport, client
            poller_started.set()
            return {"BTC": {"oi": 123.0}}

    class _FailingLiqStream:
        def start(self) -> None:
            raise RuntimeError("ws bind failed")

        def stop(self) -> None:
            nonlocal liq_stop_calls
            liq_stop_calls += 1

        def drain(self) -> list[Any]:
            return []

    class _FailingLiqOx:
        def build_liquidation_stream(self, _coins: Any, *, on_status: Any = None) -> Any:
            del on_status
            return _FailingLiqStream()

    events_partial = tmp_path / "partial.jsonl"
    partial_logger = _JsonlEventLogger(events_partial)
    partial_bridge = _SpyBridgeActor()
    partial_bridge.configure(
        compiled_strategy=SimpleNamespace(on_save=lambda: {"k": b"v"}),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=_FakeHL(hip3=False, poll_asset_ctx_secs=0.5),
        tradfi_adapters=(),
        event_logger=partial_logger,
        mode="paper",
        strategy_name="partial_start",
        trader_id="RES-2",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(
            funding_rates=True,
            poll_asset_ctxs=True,
            liquidations=True,
        ),
        ox_adapter=cast("Any", _FailingLiqOx()),
        strategy_state_path=tmp_path / "partial_state.json",
    )
    with pytest.raises(RuntimeError, match="ws bind failed"):
        partial_bridge.on_start()

    assert partial_bridge._poller_thread is not None
    assert not partial_bridge._poller_thread.is_alive()
    assert liq_stop_calls == 1
    assert not partial_logger.closed

    # Subsequent on_stop() / shutdown() calls are idempotent no-ops
    ckpts_after_fail = partial_bridge.checkpoints_written
    partial_bridge.on_stop()
    partial_bridge.on_stop()
    assert partial_bridge.checkpoints_written == ckpts_after_fail
    partial_logger.close()


def test_tradfi_reference_bar_seeding_idempotency_and_bridge_routing(tmp_path: Path) -> None:
    """TradFi reference bars seed idempotently and poll-route without duplicate delivery."""
    vix_ratio = close["^VIX"] / close["^VXN"]
    nq_ema_1h = close["NQ=F"].ema(5).tf("1h")
    strat = (
        nt.Strategy("tradfi_ref_routing")
        .long(enter=nt.all_of(vix_ratio <= 0.78, close["NQ=F"].tf("1h") > nq_ema_1h))
        .size(qty=1.0)
        .watch(vix_ratio=vix_ratio, nq_ema_1h=nq_ema_1h)
    )
    xyz_iid = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    compiled = strat.compile(
        instruments={
            "xyz:XYZ100": str(xyz_iid),
            "^VIX": "VIX.TRADFI",
            "^VXN": "VXN.TRADFI",
            "NQ=F": "NQF.TRADFI",
        },
        timeframe="3m",
        reference_only=("^VIX", "^VXN", "NQ=F"),
    )

    day_ns = 24 * HOUR_NS
    vix_df = _make_hourly_df([19.0, 18.5, 18.0]).with_columns(
        pl.Series("ts_event", [T0_NS + (i + 1) * day_ns for i in range(3)])
    )
    vxn_df = _make_hourly_df([25.0, 24.5, 24.0]).with_columns(
        pl.Series("ts_event", [T0_NS + (i + 1) * day_ns for i in range(3)])
    )
    nq_df = _make_hourly_df([20_000.0, 20_010.0, 20_020.0, 20_030.0, 20_040.0])

    assert compiled.naughty_hydrate_warmup_frame("^VIX", vix_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("^VXN", vxn_df, base_timeframe="1d") == 3
    assert compiled.naughty_hydrate_warmup_frame("NQ=F", nq_df, base_timeframe="1h") == 5

    # Duplicate ts_event is an idempotent no-op; newer ts_event advances state once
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
    ts_6 = ts_5 + HOUR_NS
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
        is False
    )

    # YahooTradFi adapter polled by bridge delivers ts_7 once and deduplicates repeat poll of ts_7
    ts_7 = ts_6 + HOUR_NS
    poll_done = threading.Event()
    poll_count = 0

    class _FakeYahoo(YahooTradFi):
        def __init__(self) -> None:
            super().__init__(symbols=["NQ=F"], interval="1h")

        def fetch_latest(self) -> dict[str, dict[str, float]]:
            nonlocal poll_count
            poll_count += 1
            if poll_count >= 1:
                poll_done.set()
            return {
                "NQ=F": {
                    "ts_event": float(ts_7),
                    "open": 20_100.0,
                    "high": 20_165.0,
                    "low": 20_095.0,
                    "close": 20_160.0,
                    "volume": 130.0,
                }
            }

    events_path = tmp_path / "tradfi_events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)
    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={xyz_iid: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True, poll_asset_ctx_secs=0.05),
        tradfi_adapters=(_FakeYahoo(),),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="tradfi_ref_routing",
        trader_id="TF-1",
        timeframe="3m",
        traded_symbols=("xyz:XYZ100",),
        reference_symbols=("^VIX", "^VXN", "NQ=F"),
        subscription_plan=LiveSubscriptionPlan(funding_rates=False, poll_tradfi=True),
    )
    bt_3m = BarType.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID-3-MINUTE-LAST-EXTERNAL")
    bridge.on_start()
    try:
        assert poll_done.wait(timeout=2.0)
        time.sleep(0.02)
        bridge.on_bar(
            SimpleNamespace(bar_type=bt_3m, ts_event=ts_7 + 180 * _NS_PER_SEC, close=20_200.0)
        )
        aux_after_first = bridge.aux_updates
        assert aux_after_first == 1
        assert bridge.last_prices["NQ=F"] == pytest.approx(20_160.0)

        # Re-delivering identical ts_7 via poll queue does not double-deliver to compiled strategy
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
        bridge.on_bar(
            SimpleNamespace(bar_type=bt_3m, ts_event=ts_7 + 360 * _NS_PER_SEC, close=20_210.0)
        )
        assert bridge.aux_updates == aux_after_first
    finally:
        bridge.shutdown(reason="done")
        ev_logger.close()

    ref_events = [
        json.loads(ln)
        for ln in events_path.read_text(encoding="utf-8").splitlines()
        if json.loads(ln).get("event") == "ref_bar_poll"
    ]
    assert len(ref_events) == 1
    assert ref_events[0]["symbol"] == "NQ=F" and ref_events[0]["close"] == pytest.approx(20_160.0)
