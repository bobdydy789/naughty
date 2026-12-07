"""Offline unit tests for live OxArchive liquidations, HL discovery, hooks, and verify_parity."""

from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import BarType, InstrumentId

import naughty as nt
from naughty.adapters import (
    OXARCHIVE_LIVE_STREAMS,
    Hyperliquid,
    LiquidationTick,
    OxArchive,
    OxArchiveClient,
    OxArchiveLiveLiquidationStream,
    discover_hl_universe,
    fetch_hl_listing_timestamps_ms,
)
from naughty.live import (
    LiveSubscriptionPlan,
    ParityReport,
    _JsonlEventLogger,
    _LiveAuxBridgeStrategy,
    build_live_subscription_plan,
    live,
    paper,
    verify_parity,
)
from naughty.strategy import StrategyMode

if TYPE_CHECKING:
    from pathlib import Path

    from naughty.portfolio import BarSnapshot, PortfolioContext

# ---------------------------------------------------------------------------
# 1. OxArchive REST fetch_liquidations_window & Live WS Stream
# ---------------------------------------------------------------------------


def test_oxarchive_fetch_liquidations_window_and_side_mapping() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/hyperliquid/liquidations/BTC"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "timestamp": 1_780_000_060_000,
                        "symbol": "BTC",
                        "side": "B",
                        "price": 100_000.0,
                        "size": 0.5,
                    },
                    {
                        "timestamp": 1_780_000_030_000,
                        "symbol": "BTC",
                        "side": "A",
                        "price": 99_000.0,
                        "size": 1.0,
                    },
                    {
                        "timestamp": 1_780_000_045_000,
                        "symbol": "BTC",
                        "direction": "Close Short",
                        "price": 101_000.0,
                        "size": 0.25,
                    },
                    {
                        "timestamp": 1_780_000_050_000,
                        "symbol": "BTC",
                        "direction": "Close Long",
                        "price": 98_000.0,
                        "size": 2.0,
                    },
                    # Out-of-window row must be excluded
                    {
                        "timestamp": 1_780_000_999_000,
                        "symbol": "BTC",
                        "side": "A",
                        "price": 95_000.0,
                        "size": 1.0,
                    },
                ],
                "meta": {"has_more": False},
            },
        )

    with OxArchiveClient(
        api_key="oxa-test-secret",
        transport=httpx.MockTransport(_handler),
    ) as client:
        ticks = client.fetch_liquidations_window("BTC", 1_780_000_000_000, 1_780_000_120_000)

    assert len(ticks) == 4
    # Sorted chronologically
    assert [t.ts_ms for t in ticks] == [
        1_780_000_030_000,
        1_780_000_045_000,
        1_780_000_050_000,
        1_780_000_060_000,
    ]
    # side == "A" / "Close Long" -> "long" (forced sell -> liq_sell_usd)
    assert ticks[0] == LiquidationTick(
        ts_ms=1_780_000_030_000, coin="BTC", side="long", usd=99_000.0
    )
    assert ticks[2] == LiquidationTick(
        ts_ms=1_780_000_050_000, coin="BTC", side="long", usd=196_000.0
    )
    # side == "B" / "Close Short" -> "short" (forced buy -> liq_buy_usd)
    assert ticks[1] == LiquidationTick(
        ts_ms=1_780_000_045_000, coin="BTC", side="short", usd=25_250.0
    )
    assert ticks[3] == LiquidationTick(
        ts_ms=1_780_000_060_000, coin="BTC", side="short", usd=50_000.0
    )


def test_oxarchive_live_stream_chunking_reconnect_redaction_and_drain() -> None:
    secret = "oxa-super-secret-live-key-999"
    symbols = [f"COIN{i:02d}" for i in range(25)]
    conn_lock = threading.Lock()
    conn_subs: list[list[str]] = []
    status_events: list[tuple[str, dict[str, Any]]] = []
    received_callbacks: list[LiquidationTick] = []
    reconnect_state = {"failed_once": False}

    class _FakeWS:
        def __init__(self, sub_bucket: list[str], messages: list[str], fail_after: bool) -> None:
            self._sub_bucket = sub_bucket
            self._messages = list(messages)
            self._fail_after = fail_after

        async def send(self, raw: str) -> None:
            payload = json.loads(raw)
            if payload.get("op") == "subscribe":
                self._sub_bucket.append(str(payload["symbol"]))

        async def recv(self) -> str:
            if self._messages:
                return self._messages.pop(0)
            if self._fail_after:
                self._fail_after = False
                raise RuntimeError(f"socket reset with {secret}")
            await asyncio.sleep(5.0)
            return "{}"

    @asynccontextmanager
    async def _fake_connect(url: str, **kwargs: Any):
        assert url == "wss://api.0xarchive.io/ws"
        headers = kwargs.get("additional_headers", {})
        assert headers.get("Authorization") == f"Bearer {secret}"
        bucket: list[str] = []
        with conn_lock:
            conn_idx = len(conn_subs)
            conn_subs.append(bucket)
            do_fail = conn_idx == 0 and not reconnect_state["failed_once"]
            if do_fail:
                reconnect_state["failed_once"] = True

        msgs: list[str] = []
        if conn_idx == 0:
            msgs.append(
                json.dumps(
                    {
                        "type": "data",
                        "channel": "liquidations",
                        "symbol": "COIN00",
                        "data": [
                            {
                                "timestamp": 1_780_000_010_000,
                                "side": "A",
                                "price": 100.0,
                                "size": 50.0,
                            },
                            {
                                "timestamp": 1_780_000_020_000,
                                "side": "B",
                                "price": 200.0,
                                "size": 10.0,
                            },
                        ],
                    }
                )
            )
        elif conn_idx >= 3:
            # Delivered AFTER chunk 0 reconnected!
            msgs.append(
                json.dumps(
                    {
                        "type": "data",
                        "channel": "liquidations",
                        "symbol": "COIN01",
                        "data": {
                            "timestamp": 1_780_000_030_000,
                            "direction": "Close Short",
                            "price": 50.0,
                            "size": 100.0,
                        },
                    }
                )
            )
        yield _FakeWS(bucket, msgs, fail_after=do_fail)

    stream = OxArchiveLiveLiquidationStream(
        symbols,
        api_key=secret,
        max_symbols_per_ws=10,
        subscribe_delay_secs=0.0,
        reconnect_initial_secs=0.02,
        reconnect_max_secs=0.1,
        on_tick=received_callbacks.append,
        on_status=lambda name, msg: status_events.append((name, msg)),
        ws_connect=_fake_connect,
    )

    # 25 symbols -> 3 chunks of sizes (10, 10, 5)
    assert tuple(len(c) for c in stream.chunks) == (10, 10, 5)
    assert secret not in repr(stream)
    assert "configured" in repr(stream)

    stream.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if len(received_callbacks) >= 3:
                break
            time.sleep(0.02)
    finally:
        stream.stop()

    assert stream.is_running is False
    # Initial 3 connections + at least 1 reconnect for chunk 0
    assert len(conn_subs) >= 4
    initial_sizes = sorted(len(s) for s in conn_subs[:3])
    assert initial_sizes == [5, 10, 10]

    # Secret must NEVER leak in disconnect status logs
    disconnect_msgs = [m for _, m in status_events if m.get("type") == "disconnected"]
    assert disconnect_msgs
    for dm in disconnect_msgs:
        assert secret not in str(dm)
        assert "<redacted>" in str(dm)

    drained = stream.drain()
    assert len(drained) == 3
    assert stream.drain() == []
    by_ts = {t.ts_ms: t for t in drained}
    assert by_ts[1_780_000_010_000] == LiquidationTick(1_780_000_010_000, "COIN00", "long", 5_000.0)
    assert by_ts[1_780_000_020_000] == LiquidationTick(
        1_780_000_020_000, "COIN00", "short", 2_000.0
    )
    assert by_ts[1_780_000_030_000] == LiquidationTick(
        1_780_000_030_000, "COIN01", "short", 5_000.0
    )


def test_oxarchive_capabilities_and_bridge_liquidation_bar_reset() -> None:
    ox_cap = OxArchive().capabilities()
    assert ox_cap.supports_live is True
    assert OxArchive().live_streams() == OXARCHIVE_LIVE_STREAMS
    assert {"liq_buy_usd", "liq_sell_usd"} == set(OXARCHIVE_LIVE_STREAMS)

    plan_with_ox = build_live_subscription_plan(
        frozenset({"liq_buy_usd", "liq_sell_usd"}),
        settle_funding=False,
        has_oxarchive_adapter=True,
    )
    assert plan_with_ox.liquidations is True
    assert plan_with_ox.quotes is False
    assert plan_with_ox.trades is False

    plan_no_ox = build_live_subscription_plan(
        frozenset({"liq_buy_usd"}),
        settle_funding=False,
        has_oxarchive_adapter=False,
    )
    assert plan_no_ox.liquidations is False

    # Drive _LiveAuxBridgeStrategy with a fake OxArchive WS delivering bar-1 and bar-2 ticks
    bar1_close_ms = 1_780_000_080_000  # divisible by 60_000? Let's align strictly to 60_000!
    bar1_close_ms = (bar1_close_ms // 60_000) * 60_000
    bar1_close_ns = bar1_close_ms * 1_000_000
    bar2_close_ns = (bar1_close_ms + 60_000) * 1_000_000
    bar3_close_ns = (bar1_close_ms + 120_000) * 1_000_000

    tick_sent_event = threading.Event()

    class _LiqWS:
        def __init__(self) -> None:
            self._payloads = [
                json.dumps(
                    {
                        "type": "data",
                        "channel": "liquidations",
                        "symbol": "BTC",
                        "data": [
                            # Inside bar 1: forced sell (long liq) $12k + forced buy (short liq) $7k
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
                            # Strictly AFTER bar 1 (inside bar 2): must NOT leak into bar 1!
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
                tick_sent_event.set()
                return msg
            await asyncio.sleep(5.0)
            return "{}"

    @asynccontextmanager
    async def _ws_factory(_url: str, **_kwargs: Any):
        yield _LiqWS()

    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bar_type = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")
    pushed_aux: list[tuple[str, dict[str, float], int | None]] = []

    class _FakeCompiled:
        _subscribe_bar_types = (bar_type,)

        def naughty_plan(self) -> Any:
            return SimpleNamespace(
                required_streams=frozenset({"liq_buy_usd", "liq_sell_usd"}),
                min_resolution="bar",
            )

        def naughty_set_aux(
            self,
            symbol: str,
            values: Mapping[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            del timeframe
            pushed_aux.append((symbol, dict(values), ts_event))

    class _SpyBridge(_LiveAuxBridgeStrategy):
        def subscribe_bars(self, bar_type: Any, client_id: Any = None, params: Any = None) -> None:
            del bar_type, client_id, params

        def _register_instrument_subscriptions(self) -> None:
            return None

        def on_start(self) -> None:
            # Skip Nautilus cache lookup and start liquidation stream directly
            if self._sub_plan.liquidations and self._ox is not None and self._traded_symbols:
                self._liq_stream = self._ox.build_liquidation_stream(list(self._traded_symbols))
                self._liq_stream.start()

    ox = OxArchive(api_key="test-key", ws_connect=_ws_factory)
    hl = Hyperliquid(hip3=False)
    bridge = _SpyBridge()
    bridge.configure(
        compiled_strategy=_FakeCompiled(),
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=hl,
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        state_path=None,
        mode="paper",
        strategy_name="liq_test",
        trader_id="TEST-LIQ",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(
            quotes=False,
            trades=False,
            mark_prices=False,
            index_prices=False,
            funding_rates=False,
            poll_asset_ctxs=False,
            poll_tradfi=False,
            liquidations=True,
        ),
        ox_adapter=ox,
    )

    bridge.on_start()
    try:
        assert bridge._liq_stream is not None
        assert tick_sent_event.wait(timeout=2.0)
        # Wait briefly until stream parses and buffers all 3 ticks
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if len(bridge._liq_stream._buffer) >= 3:
                break
            time.sleep(0.01)

        def _fake_bar(ts_ns: int, close_px: float) -> Any:
            return SimpleNamespace(bar_type=bar_type, ts_event=ts_ns, close=close_px)

        # Bar 1: only bar-1 ticks ($7k buy, $12k sell); bar-2 tick ($25k sell) MUST NOT leak!
        bridge.on_bar(_fake_bar(bar1_close_ns, 60_000.0))
        assert pushed_aux[-1][0] == "BTC"
        assert pushed_aux[-1][1]["liq_buy_usd"] == pytest.approx(7_000.0)
        assert pushed_aux[-1][1]["liq_sell_usd"] == pytest.approx(12_000.0)

        # Bar 2: bar-2 tick ($25k sell) arrives; liq_buy_usd reset to 0.0!
        bridge.on_bar(_fake_bar(bar2_close_ns, 59_500.0))
        assert pushed_aux[-1][1]["liq_buy_usd"] == pytest.approx(0.0)
        assert pushed_aux[-1][1]["liq_sell_usd"] == pytest.approx(25_000.0)

        # Bar 3: no new liquidations -> BOTH reset cleanly to 0.0!
        bridge.on_bar(_fake_bar(bar3_close_ns, 59_800.0))
        assert pushed_aux[-1][1]["liq_buy_usd"] == pytest.approx(0.0)
        assert pushed_aux[-1][1]["liq_sell_usd"] == pytest.approx(0.0)
    finally:
        bridge.on_stop()

    assert bridge._liq_stream is not None and bridge._liq_stream.is_running is False
    assert bridge.liquidations_received == 3


# ---------------------------------------------------------------------------
# 2. Hyperliquid Universe Discovery & Listing Timestamps
# ---------------------------------------------------------------------------


def test_hyperliquid_discover_universe_sorting_filtering_and_hip3() -> None:
    posted: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        posted.append(body)
        if body == {"type": "metaAndAssetCtxs"}:
            return httpx.Response(
                200,
                json=[
                    {
                        "universe": [
                            {"name": "ETH"},
                            {"name": "DEAD", "isDelisted": True},
                            {"name": "BTC"},
                            {"name": "SOL"},
                            {"name": "ARB"},
                            {"name": "TINY"},
                        ]
                    },
                    [
                        {"dayNtlVlm": "500000000"},
                        {"dayNtlVlm": "999999999"},
                        {"dayNtlVlm": "900000000"},
                        {"dayNtlVlm": "500000000"},  # Tie with ETH -> alphabetical ETH < SOL
                        {"dayNtlVlm": "500000000"},  # Tie with ETH & SOL -> ARB < ETH < SOL
                        {"dayNtlVlm": "1000"},
                    ],
                ],
            )
        if body == {"type": "metaAndAssetCtxs", "dex": "xyz"}:
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "xyz:XYZ100"}, {"name": "xyz:OLD", "isDelisted": True}]},
                    [{"dayNtlVlm": "750000000"}, {"dayNtlVlm": "800000000"}],
                ],
            )
        raise AssertionError(f"Unexpected payload: {body}")

    transport = httpx.MockTransport(_handler)

    # Native only (include_hip3=False), volume filter & alphabetical tie-break
    hl_native = Hyperliquid(hip3=False)
    native_all = hl_native.discover_universe(min_day_ntl_vlm=10_000.0, transport=transport)
    assert native_all == ["BTC", "ARB", "ETH", "SOL"]
    assert posted == [{"type": "metaAndAssetCtxs"}]

    # top_n slicing
    top2 = discover_hl_universe(top_n=2, min_day_ntl_vlm=10_000.0, transport=transport)
    assert top2 == ["BTC", "ARB"]

    # include_hip3=True queries both native + HIP-3 dex and ranks them together
    posted.clear()
    hl_hip3 = Hyperliquid(hip3=True, dex="xyz")
    combined = hl_hip3.discover_universe(min_day_ntl_vlm=10_000.0, transport=transport)
    assert combined == ["BTC", "xyz:XYZ100", "ARB", "ETH", "SOL"]
    assert posted == [
        {"type": "metaAndAssetCtxs"},
        {"type": "metaAndAssetCtxs", "dex": "xyz"},
    ]


def test_hyperliquid_fetch_listing_timestamps_ms_and_atomic_cache(tmp_path: Path) -> None:
    queried_coins: list[str] = []
    candle_data: dict[str, list[dict[str, Any]]] = {
        "BTC": [{"t": 1_700_000_000_000}, {"t": 1_700_086_400_000}],
        "ETH": [{"t": 1_705_000_000_000}, {"t": 1_704_000_000_000}],
        "NEWCOIN": [{"t": 1_770_000_000_000}],
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["type"] == "candleSnapshot"
        inner = body["req"]
        assert inner["interval"] == "1d"
        assert inner["startTime"] == 0
        coin = str(inner["coin"])
        queried_coins.append(coin)
        return httpx.Response(200, json=candle_data.get(coin, []))

    transport = httpx.MockTransport(_handler)
    cache_file = tmp_path / "listings.json"

    hl = Hyperliquid(hip3=False)
    first = hl.fetch_listing_timestamps_ms(
        ["BTC", "ETH"],
        cache_path=cache_file,
        transport=transport,
    )
    assert first == {"BTC": 1_700_000_000_000, "ETH": 1_704_000_000_000}
    assert queried_coins == ["BTC", "ETH"]
    assert cache_file.is_file()
    # Atomic write left no stray .tmp files
    assert list(tmp_path.glob("*.tmp*")) == []
    assert json.loads(cache_file.read_text(encoding="utf-8")) == first

    # Second call: BTC & ETH served from cache; ONLY NEWCOIN triggers HTTP!
    queried_coins.clear()
    second = fetch_hl_listing_timestamps_ms(
        ["BTC", "ETH", "NEWCOIN"],
        cache_path=cache_file,
        transport=transport,
    )
    assert queried_coins == ["NEWCOIN"]
    assert second == {
        "BTC": 1_700_000_000_000,
        "ETH": 1_704_000_000_000,
        "NEWCOIN": 1_770_000_000_000,
    }
    persisted = json.loads(cache_file.read_text(encoding="utf-8"))
    assert persisted == second


# ---------------------------------------------------------------------------
# 3. verify_parity: Mode A, Mode B PortfolioModel, and Broken save_state()
# ---------------------------------------------------------------------------


def _make_synthetic_ohlcv(
    n_bars: int = 48, *, seed: int = 7, base_px: float = 100.0
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    step_ns = 3_600 * 1_000_000_000
    base_ts = 1_780_000_000_000_000_000
    base_ts = (base_ts // step_ns) * step_ns
    ts = [base_ts + (i + 1) * step_ns for i in range(n_bars)]

    # Smooth oscillatory + trend path so crossovers trigger both entries and exits
    t = np.arange(n_bars, dtype=np.float64)
    wave = np.sin(t * 0.45) * 4.5 + rng.normal(0.0, 0.3, size=n_bars)
    close = np.maximum(10.0, base_px + wave + 0.1 * t)
    open_px = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_px, close) + 0.8
    low = np.minimum(open_px, close) - 0.8
    vol = np.full(n_bars, 250.0, dtype=np.float64)
    return pl.DataFrame(
        {
            "ts_event": ts,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )


class _StatefulMomentumModel:
    """Deterministic stateful Mode B PortfolioModel with exact or deliberately broken save_state."""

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
                score = max(-0.5, min(0.5, (c - e) / e * 10.0))
                out[sym] = score
            else:
                out[sym] = 0.0
        return out

    def save_state(self) -> dict[str, Any]:
        if self.broken_save:
            return {}
        return {"ema": dict(self._ema), "steps": int(self._steps)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw_ema = state.get("ema")
        if isinstance(raw_ema, Mapping):
            self._ema = {str(k): float(v) for k, v in raw_ema.items()}
        else:
            self._ema = {}
        self._steps = int(state.get("steps", 0))

    def reset(self) -> None:
        self._ema.clear()
        self._steps = 0


def test_verify_parity_mode_a_with_indicators_and_watched() -> None:
    df = _make_synthetic_ohlcv(50, seed=11)
    fast = nt.close.ema(4)
    slow = nt.close.sma(8)
    strat = (
        nt.Strategy("mode_a_parity")
        .long(enter=fast.crosses_above(slow), exit=fast.crosses_below(slow))
        .size(pct_equity=0.5)
        .watch(fast=fast, slow=slow, above=fast > slow)
    )

    report = verify_parity(
        strat,
        data={"BTC": df},
        timeframe="1h",
        warmup_bars=12,
        restart_bar=30,
        capital=100_000.0,
    )
    assert isinstance(report, ParityReport)
    assert report.passed is True, report.summary()
    assert report.mode is StrategyMode.MODE_A
    assert report.compared_bars == 38
    assert report.max_abs_diff <= 1e-12
    assert report.mismatches == ()
    assert report.batch_trades == report.hydrated_trades
    assert report.batch_trades >= 1


def test_verify_parity_mode_b_stateful_model_and_broken_save_detection() -> None:
    data = {
        "BTC": _make_synthetic_ohlcv(44, seed=21, base_px=50_000.0),
        "ETH": _make_synthetic_ohlcv(44, seed=22, base_px=3_000.0),
    }

    good_strat = (
        nt.Strategy("mode_b_good")
        .weights(model=_StatefulMomentumModel(alpha=0.3, broken_save=False))
        .watch(ema_fast=nt.close.ema(4))
    )
    good_report = verify_parity(
        good_strat,
        data=data,
        timeframe="1h",
        warmup_bars=10,
        restart_bar=26,
        capital=100_000.0,
    )
    assert good_report.passed is True, good_report.summary()
    assert good_report.mode is StrategyMode.MODE_B
    assert good_report.compared_bars == 34
    assert good_report.max_abs_diff <= 1e-12
    assert good_report.mismatches == ()

    # Deliberately broken save_state() -> checkpoint path diverges after restart_bar!
    broken_strat = nt.Strategy("mode_b_broken").weights(
        model=_StatefulMomentumModel(alpha=0.3, broken_save=True)
    )
    broken_report = verify_parity(
        broken_strat,
        data=data,
        timeframe="1h",
        warmup_bars=10,
        restart_bar=26,
        capital=100_000.0,
    )
    assert broken_report.passed is False
    assert broken_report.mode is StrategyMode.MODE_B
    assert len(broken_report.mismatches) > 0
    assert any(m.startswith("checkpoint ") for m in broken_report.mismatches)
    assert broken_report.max_abs_diff > 1e-6


# ---------------------------------------------------------------------------
# 4. stop_event & on_bar_step Lifecycle Hooks (Offline, No Network)
# ---------------------------------------------------------------------------


def test_paper_and_live_stop_event_and_on_bar_step_hooks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_steps: list[tuple[int, dict[str, float]]] = []
    node_stopped_flag = threading.Event()
    node_running_flag = threading.Event()
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    eth_iid = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    btc_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")
    eth_bt = BarType.from_str("ETH-USD-PERP.HYPERLIQUID-1-MINUTE-LAST-EXTERNAL")

    class _FakeHandle:
        def stop(self) -> None:
            node_stopped_flag.set()

    class _FakeNode:
        def __init__(self) -> None:
            self._actors: list[Any] = []
            self._strategies: list[Any] = []
            self._handle = _FakeHandle()

        def add_actor(self, actor: Any) -> None:
            self._actors.append(actor)

        def add_strategy(self, strat: Any) -> None:
            self._strategies.append(strat)

        def handle(self) -> _FakeHandle:
            return self._handle

        def run(self) -> None:
            node_running_flag.set()
            bridge = self._actors[0]
            # Drive two multi-symbol bar steps through the bridge directly
            t1 = 1_780_000_060_000_000_000
            t2 = 1_780_000_120_000_000_000
            bridge.on_bar(SimpleNamespace(bar_type=btc_bt, ts_event=t1, close=60_000.0))
            bridge.on_bar(SimpleNamespace(bar_type=eth_bt, ts_event=t1, close=3_000.0))
            bridge.on_bar(SimpleNamespace(bar_type=btc_bt, ts_event=t2, close=60_500.0))
            bridge.on_bar(SimpleNamespace(bar_type=eth_bt, ts_event=t2, close=3_050.0))
            # Block until stop_event triggers handle.stop()!
            assert node_stopped_flag.wait(timeout=3.0)

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def add_data_client(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def add_simulated_exec_client(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def add_exec_client(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def with_timeout_connection_secs(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def with_timeout_disconnection_secs(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def with_delay_post_stop_secs(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *a, **k: _FakeBuilder()),
    )

    strat = nt.Strategy("hook_test").use(Hyperliquid(hip3=False)).weights(nt.close * 0.0)
    stop_ev = threading.Event()

    def _trigger_stop() -> None:
        if node_running_flag.wait(timeout=2.0):
            time.sleep(0.05)
            stop_ev.set()

    stopper = threading.Thread(target=_trigger_stop, daemon=True)
    stopper.start()

    res = paper(
        strat,
        timeframe="1m",
        instruments={"BTC": btc_iid, "ETH": eth_iid},
        state_dir=tmp_path / "paper_hooks",
        stop_event=stop_ev,
        on_bar_step=lambda ts, closes: captured_steps.append((ts, dict(closes))),
    )
    stopper.join(timeout=2.0)

    assert res.bars_received == 4
    assert len(captured_steps) == 2
    assert captured_steps[0][1] == {"BTC": 60_000.0, "ETH": 3_000.0}
    assert captured_steps[1][1] == {"BTC": 60_500.0, "ETH": 3_050.0}

    # Verify live() also accepts stop_event & on_bar_step and triggers clean stop
    node_stopped_flag.clear()
    node_running_flag.clear()
    captured_steps.clear()
    live_stop = threading.Event()
    live_stop.set()  # Pre-set stop_event should stop immediately once node runs

    live_res = live(
        strat,
        timeframe="1m",
        instruments={"BTC": btc_iid, "ETH": eth_iid},
        state_dir=tmp_path / "live_hooks",
        private_key="0x" + "11" * 32,
        confirm_live=True,
        stop_event=live_stop,
        on_bar_step=lambda ts, closes: captured_steps.append((ts, dict(closes))),
    )
    assert live_res.mode == "live"
    assert len(captured_steps) == 2
