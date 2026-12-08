"""Unit tests for Hyperliquid ``trades`` WebSocket sub-minute bar synthesis."""

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast
lazy from collections.abc import Sequence

import pytest
from nautilus_trader.common import DataActorConfig
from nautilus_trader.model import (
    AggregationSource,
    AggressorSide,
    BarAggregation,
    BarSpecification,
    BarType,
    InstrumentId,
    PriceType,
)

import naughty as nt
from naughty.adapters.hyperliquid import (
    HYPERLIQUID_MAINNET_WS_URL,
    HYPERLIQUID_TESTNET_WS_URL,
    Hyperliquid,
    HyperliquidLiveTradeBarStream,
    HyperliquidTradeBarAggregator,
    SynthesizedBar,
    is_sub_minute_timeframe,
)
from naughty.expr import CompilationError
from naughty.live.bridge import _LiveAuxBridgeActor, build_live_subscription_plan
from naughty.live.state import _JsonlEventLogger

_SEC_NS = 1_000_000_000
_T0_MS = 1_735_689_600_000  # 2025-01-01T00:00:00Z
_T0_NS = _T0_MS * 1_000_000


def _trade_msg(rows: Sequence[dict[str, Any]]) -> str:
    return json.dumps({"channel": "trades", "data": list(rows)})


def _patch_fake_live_node(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[Any], list[Any]]:
    captured_actors: list[Any] = []
    captured_strats: list[Any] = []

    class _FakeNode:
        def handle(self) -> Any:
            return SimpleNamespace(stop=lambda: None)

        def add_actor(self, actor: Any) -> None:
            captured_actors.append(actor)

        def add_strategy(self, strat: Any) -> None:
            captured_strats.append(strat)

        def run(self) -> None:
            return None

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def add_data_client(self, *_a: Any, **_kw: Any) -> None:
            return None

        def add_simulated_exec_client(self, *_a: Any, **_kw: Any) -> None:
            return None

        def add_exec_client(self, *_a: Any, **_kw: Any) -> None:
            return None

        def with_timeout_connection_secs(self, _v: int) -> None:
            return None

        def with_timeout_disconnection_secs(self, _v: int) -> None:
            return None

        def with_delay_post_stop_secs(self, _v: int) -> None:
            return None

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )
    return captured_actors, captured_strats


def test_is_sub_minute_timeframe_and_hl_ws_urls() -> None:
    assert is_sub_minute_timeframe("1s") is True
    assert is_sub_minute_timeframe("5s") is True
    assert is_sub_minute_timeframe("10s") is True
    assert is_sub_minute_timeframe("15s") is True
    assert is_sub_minute_timeframe("30s") is True
    assert is_sub_minute_timeframe("59s") is True
    assert is_sub_minute_timeframe("1m") is False
    assert is_sub_minute_timeframe("5m") is False
    assert is_sub_minute_timeframe("1h") is False
    assert is_sub_minute_timeframe("1d") is False

    assert Hyperliquid(environment="mainnet").ws_url == HYPERLIQUID_MAINNET_WS_URL
    assert Hyperliquid(environment="testnet").ws_url == HYPERLIQUID_TESTNET_WS_URL


def test_trade_bar_aggregator_ohlcv_and_usd_aux_streams() -> None:
    """Multi-trade 5s window computes exact OHLCV, quote_vol, buy_vol, sell_vol, and causal ts."""
    agg = HyperliquidTradeBarAggregator("5s")

    # Bucket 0: [T0, T0 + 5s) -> bucket_end_ns = T0 + 5s
    assert (
        agg.ingest_ws_message(
            {
                "channel": "trades",
                "data": [
                    {
                        "coin": "BTC",
                        "side": "B",
                        "px": "100.0",
                        "sz": "2.0",
                        "time": _T0_MS + 100,
                        "tid": 1,
                    },
                    {
                        "coin": "BTC",
                        "side": "A",
                        "px": "105.0",
                        "sz": "1.5",
                        "time": _T0_MS + 1_200,
                        "tid": 2,
                    },
                    {
                        "coin": "BTC",
                        "side": "A",
                        "px": "98.0",
                        "sz": "0.5",
                        "time": _T0_MS + 3_500,
                        "tid": 3,
                    },
                    {
                        "coin": "BTC",
                        "side": "B",
                        "px": "102.0",
                        "sz": "1.0",
                        "time": _T0_MS + 4_999,
                        "tid": 4,
                    },
                ],
            }
        )
        == []
    )
    assert agg.trades_processed == 4
    assert agg.bars_emitted == 0
    assert agg.next_flush_deadline_ns() == _T0_NS + 5 * _SEC_NS

    # First trade at T0 + 5000ms lands in bucket 1 [T0+5s, T0+10s) and closes bucket 0
    emitted = agg.ingest_ws_message(
        {
            "channel": "trades",
            "data": [
                {
                    "coin": "BTC",
                    "side": "B",
                    "px": "110.0",
                    "sz": "3.0",
                    "time": _T0_MS + 5_000,
                    "tid": 5,
                }
            ],
        }
    )
    assert len(emitted) == 1
    bar0 = emitted[0]
    assert bar0.coin == "BTC"
    assert bar0.ts_event == _T0_NS + 5 * _SEC_NS
    assert bar0.open == pytest.approx(100.0)
    assert bar0.high == pytest.approx(105.0)
    assert bar0.low == pytest.approx(98.0)
    assert bar0.close == pytest.approx(102.0)
    assert bar0.volume == pytest.approx(5.0)
    assert bar0.trade_count == 4

    # USD notional: buy = 100*2 + 102*1 = 302.0; sell = 105*1.5 + 98*0.5 = 157.5 + 49.0 = 206.5
    assert bar0.buy_vol == pytest.approx(302.0)
    assert bar0.sell_vol == pytest.approx(206.5)
    assert bar0.quote_vol == pytest.approx(508.5)
    assert bar0.aux_dict() == {
        "quote_vol": pytest.approx(508.5),
        "buy_vol": pytest.approx(302.0),
        "sell_vol": pytest.approx(206.5),
    }


def test_trade_bar_aggregator_quiet_bucket_timer_flush() -> None:
    """Quiet coin flushes cleanly on wall-clock timer without double-emitting."""
    agg = HyperliquidTradeBarAggregator("5s")
    assert (
        agg.ingest_trade(
            coin="SOL",
            price=150.0,
            size=4.0,
            side="A",
            ts_ns=_T0_NS + 1_200_000_000,
            tid=10,
        )
        == []
    )
    # 1ns before bucket close -> must NOT emit yet
    assert agg.flush_closed(_T0_NS + 5 * _SEC_NS - 1) == []
    # Exactly at bucket close -> emits closed bar
    flushed = agg.flush_closed(_T0_NS + 5 * _SEC_NS)
    assert len(flushed) == 1
    assert flushed[0] == SynthesizedBar(
        coin="SOL",
        ts_event=_T0_NS + 5 * _SEC_NS,
        open=150.0,
        high=150.0,
        low=150.0,
        close=150.0,
        volume=4.0,
        quote_vol=600.0,
        buy_vol=0.0,
        sell_vol=600.0,
        trade_count=1,
    )
    # Idempotent: subsequent flushes do not re-emit
    assert agg.flush_closed(_T0_NS + 10 * _SEC_NS) == []
    assert agg.next_flush_deadline_ns() is None


def test_trade_bar_aggregator_late_out_of_order_and_duplicate_tid() -> None:
    """Late trades for closed buckets are ignored; duplicate tids are deduplicated."""
    agg = HyperliquidTradeBarAggregator("5s")
    # Trade in bucket 0 + close bucket 0 via flush
    agg.ingest_trade(coin="ETH", price=3000.0, size=1.0, side="B", ts_ns=_T0_NS + 500_000, tid=1)
    assert len(agg.flush_closed(_T0_NS + 5 * _SEC_NS)) == 1

    # Open bucket 1 with tid=2, then replay duplicate tid=2 (must be ignored!)
    agg.ingest_trade(
        coin="ETH", price=3010.0, size=2.0, side="B", ts_ns=_T0_NS + 6 * _SEC_NS, tid=2
    )
    agg.ingest_trade(
        coin="ETH", price=3010.0, size=2.0, side="B", ts_ns=_T0_NS + 6 * _SEC_NS, tid=2
    )
    assert agg.duplicate_trades_dropped == 1

    # Late trade belonging to already-closed bucket 0 -> dropped cleanly without corrupting bucket 1
    assert (
        agg.ingest_trade(
            coin="ETH", price=1.0, size=999.0, side="A", ts_ns=_T0_NS + 4 * _SEC_NS, tid=99
        )
        == []
    )
    assert agg.late_trades_dropped == 1

    # Invalid payloads and non-trades channels ignored safely
    assert agg.ingest_ws_message({"channel": "pong"}) == []
    assert (
        agg.ingest_ws_message(
            {
                "channel": "trades",
                "data": [
                    {"coin": "ETH", "side": "B", "px": "-5", "sz": "1", "time": _T0_MS + 6000},
                    {"coin": "ETH", "side": "X", "px": "3010", "sz": "1", "time": _T0_MS + 6000},
                ],
            }
        )
        == []
    )

    flushed = agg.flush_closed(_T0_NS + 10 * _SEC_NS)
    assert len(flushed) == 1
    assert flushed[0].open == pytest.approx(3010.0)
    assert flushed[0].volume == pytest.approx(2.0)
    assert flushed[0].buy_vol == pytest.approx(6020.0)
    assert flushed[0].sell_vol == pytest.approx(0.0)


def test_live_trade_bar_stream_ws_subscribe_timer_flush_and_reconnect() -> None:
    """Mocked WS tests exact Hyperliquid subscribe messages, quiet timer flush, and reconnect."""
    sent_payloads: list[dict[str, Any]] = []
    status_events: list[tuple[str, dict[str, Any]]] = []
    now_ns_box = [_T0_NS + 2 * _SEC_NS]
    attempt = 0

    class _FakeWs:
        def __init__(self, frames: list[str | BaseException]) -> None:
            self._frames = list(frames)

        async def send(self, payload: str) -> None:
            sent_payloads.append(json.loads(payload))

        async def recv(self) -> str:
            if self._frames:
                nxt = self._frames.pop(0)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt
            await asyncio.sleep(0.05)
            raise TimeoutError

    @asynccontextmanager
    async def _fake_connect(_url: str, **_kwargs: Any):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            # Connection 1: send BTC trade in bucket 0, ETH trade in bucket 0, then disconnect!
            ws = _FakeWs(
                [
                    _trade_msg(
                        [
                            {
                                "coin": "BTC",
                                "side": "B",
                                "px": "50000.0",
                                "sz": "0.1",
                                "time": _T0_MS + 1_000,
                                "tid": 101,
                            },
                            {
                                "coin": "ETH",
                                "side": "A",
                                "px": "2500.0",
                                "sz": "2.0",
                                "time": _T0_MS + 2_000,
                                "tid": 102,
                            },
                        ]
                    ),
                    ConnectionResetError("simulated drop"),
                ]
            )
            yield ws
        else:
            # Connection 2 (after reconnect): replay tid=101 (dropped!) + new BTC trade in bucket 1
            ws = _FakeWs(
                [
                    _trade_msg(
                        [
                            {
                                "coin": "BTC",
                                "side": "B",
                                "px": "50000.0",
                                "sz": "0.1",
                                "time": _T0_MS + 1_000,
                                "tid": 101,
                            },
                            {
                                "coin": "BTC",
                                "side": "A",
                                "px": "50100.0",
                                "sz": "0.2",
                                "time": _T0_MS + 6_000,
                                "tid": 103,
                            },
                        ]
                    )
                ]
            )
            yield ws

    stream = HyperliquidLiveTradeBarStream(
        ["BTC", "ETH"],
        timeframe="5s",
        flush_grace_secs=0.05,
        flush_poll_secs=0.02,
        reconnect_initial_secs=0.02,
        reconnect_max_secs=0.05,
        on_status=lambda conn, msg: status_events.append((conn, msg)),
        ws_connect=_fake_connect,
        clock_ns=lambda: now_ns_box[0],
    )

    with stream:
        # Wait for reconnect + BTC bucket 0 rollover (triggered by BTC bucket 1 trade)
        deadline = time.monotonic() + 3.0
        collected: list[SynthesizedBar] = []
        while time.monotonic() < deadline:
            collected.extend(stream.drain())
            if stream.reconnect_count >= 1 and len(collected) >= 1:
                break
            time.sleep(0.02)

        # Advance virtual wall-clock past bucket 0 + grace -> quiet ETH flushes via timer!
        now_ns_box[0] = _T0_NS + 5 * _SEC_NS + 200_000_000
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(collected) < 2:
            collected.extend(stream.drain())
            time.sleep(0.02)

        # Advance past bucket 1 + grace -> quiet BTC bucket 1 flushes via timer!
        now_ns_box[0] = _T0_NS + 10 * _SEC_NS + 200_000_000
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(collected) < 3:
            collected.extend(stream.drain())
            time.sleep(0.02)

    assert stream.is_running is False
    assert stream.reconnect_count >= 1
    assert any(msg.get("type") == "disconnected" for _, msg in status_events)
    assert sum(1 for _, msg in status_events if msg.get("type") == "subscribed") >= 2

    # Verify exact Hyperliquid subscribe wire format
    sub_msgs = [m for m in sent_payloads if m.get("method") == "subscribe"]
    assert {"method": "subscribe", "subscription": {"type": "trades", "coin": "BTC"}} in sub_msgs
    assert {"method": "subscribe", "subscription": {"type": "trades", "coin": "ETH"}} in sub_msgs

    by_key = {(b.coin, b.ts_event): b for b in collected}
    assert ("BTC", _T0_NS + 5 * _SEC_NS) in by_key
    assert ("ETH", _T0_NS + 5 * _SEC_NS) in by_key
    assert ("BTC", _T0_NS + 10 * _SEC_NS) in by_key

    # Replayed tid=101 was NOT double-counted!
    btc_b0 = by_key[("BTC", _T0_NS + 5 * _SEC_NS)]
    assert btc_b0.volume == pytest.approx(0.1)
    assert btc_b0.buy_vol == pytest.approx(5000.0)
    assert btc_b0.quote_vol == pytest.approx(5000.0)

    eth_b0 = by_key[("ETH", _T0_NS + 5 * _SEC_NS)]
    assert eth_b0.sell_vol == pytest.approx(5000.0)
    assert eth_b0.buy_vol == pytest.approx(0.0)

    btc_b1 = by_key[("BTC", _T0_NS + 10 * _SEC_NS)]
    assert btc_b1.sell_vol == pytest.approx(10020.0)


def test_live_node_and_bridge_sub_minute_5s_wiring_vs_1m_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5s paper session routes HL 5s bars to trades WS synthesizer; 1m stays native candle WS."""
    plan_5s = build_live_subscription_plan(frozenset({"buy_vol", "quote_vol"}), timeframe="5s")
    plan_1m = build_live_subscription_plan(frozenset({"buy_vol", "quote_vol"}), timeframe="1m")
    assert plan_5s.synthesize_sub_minute_bars is True
    assert plan_1m.synthesize_sub_minute_bars is False

    captured_actors, captured_strats = _patch_fake_live_node(monkeypatch)

    strat = (
        nt.Strategy("submin_wiring")
        .use(Hyperliquid(hip3=False))
        .long(enter=nt.close > 0.0)
        .size(pct_equity=0.1)
    )

    # 1. Sub-minute 5s: native HL bar subscriptions exclude 5s; bridge owns sub_minute_bar_types
    #    and paper mode enables L1 quotes so SandboxExecutionClient can fill simulated orders.
    nt.paper(strat, timeframe="5s", symbols=["BTC"], max_seconds=1.0)
    bridge_5s = captured_actors[-1]
    compiled_5s = captured_strats[-1]
    assert bridge_5s.subscription_plan.synthesize_sub_minute_bars is True
    assert bridge_5s.subscription_plan.quotes is True
    assert bridge_5s.subscription_plan.trades is False
    assert compiled_5s._subscribe_bar_types == []
    assert set(bridge_5s._sub_minute_bar_types) == {"BTC"}

    # 2. Native >= 1m: 1m stays subscribed on native HL candle WS (untouched, quotes=False!)
    nt.paper(strat, timeframe="1m", symbols=["BTC"], max_seconds=1.0)
    bridge_1m = captured_actors[-1]
    compiled_1m = captured_strats[-1]
    assert bridge_1m.subscription_plan.synthesize_sub_minute_bars is False
    assert bridge_1m.subscription_plan.quotes is False
    assert len(compiled_1m._subscribe_bar_types) == 1
    assert bridge_1m._sub_minute_bar_types == {}

    # 3. Direct bridge dispatch test: synthesized bar delivers aux BEFORE compiled.on_bar(bar)
    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bt_5s = BarType(
        inst_id,
        BarSpecification(5, BarAggregation.SECOND, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    received_bars: list[Any] = []
    received_aux: list[tuple[str, dict[str, float], int | None]] = []

    class _FakeCompiled:
        _subscribe_bar_types = ()

        def naughty_set_aux(
            self,
            sym: str,
            vals: dict[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            del timeframe
            received_aux.append((sym, dict(vals), ts_event))

        def on_bar(self, bar: Any) -> None:
            received_bars.append(bar)

    synth_bar = SynthesizedBar(
        coin="BTC",
        ts_event=_T0_NS + 5 * _SEC_NS,
        open=100.0,
        high=105.0,
        low=99.0,
        close=104.0,
        volume=3.0,
        quote_vol=310.0,
        buy_vol=210.0,
        sell_vol=100.0,
        trade_count=2,
    )

    class _FakeStream:
        def __init__(self, pending: list[SynthesizedBar]) -> None:
            self._pending = pending

        def drain(self) -> list[SynthesizedBar]:
            out = list(self._pending)
            self._pending.clear()
            return out

        def stop(self) -> None:
            return None

    bridge = _LiveAuxBridgeActor(DataActorConfig())
    bridge.configure(
        compiled_strategy=_FakeCompiled(),
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="synth_dispatch",
        trader_id="T-001",
        timeframe="5s",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=build_live_subscription_plan(
            frozenset({"buy_vol", "sell_vol", "quote_vol"}),
            settle_funding=False,
            timeframe="5s",
        ),
        sub_minute_bar_types={"BTC": bt_5s},
    )
    bridge._trade_bar_stream = cast("Any", _FakeStream([synth_bar]))

    dispatched = bridge.drain_synthesized_bars()
    assert dispatched == 1
    assert bridge.bars_received == 1
    assert bridge.last_prices["BTC"] == pytest.approx(104.0)
    # buy_vol / sell_vol / quote_vol preserved (NOT clobbered to 0.0 by empty _flow_buckets!)
    assert bridge.last_aux["BTC"]["quote_vol"] == pytest.approx(310.0)
    assert bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(210.0)
    assert bridge.last_aux["BTC"]["sell_vol"] == pytest.approx(100.0)
    assert len(received_aux) == 1
    assert len(received_bars) == 1
    assert received_bars[0].ts_event == _T0_NS + 5 * _SEC_NS
    assert float(received_bars[0].close.as_double()) == pytest.approx(104.0)
    assert float(received_bars[0].volume.as_double()) == pytest.approx(3.0)


def test_sub_minute_no_duplicate_trades_ws_no_on_trade_clobber_and_sorted_drain() -> None:
    """Verify no duplicate trades WS on 5s, on_trade() preserves synth USD flow, drain sorts."""
    # 1. build_live_subscription_plan avoids duplicate trades WS for base-only 5s buy_vol/sell_vol
    p_5s_base = build_live_subscription_plan(
        frozenset({"buy_vol", "sell_vol", "quote_vol"}),
        settle_funding=False,
        timeframe="5s",
        has_htf_bars=False,
    )
    assert p_5s_base.synthesize_sub_minute_bars is True
    assert p_5s_base.trades is False

    # With HTF bars or tick resolution, native trades WS stays enabled
    p_5s_htf = build_live_subscription_plan(
        frozenset({"buy_vol"}),
        settle_funding=False,
        timeframe="5s",
        has_htf_bars=True,
    )
    assert p_5s_htf.trades is True
    p_5s_tick = build_live_subscription_plan(
        frozenset(),
        min_resolution="tick",
        settle_funding=False,
        timeframe="5s",
    )
    assert p_5s_tick.trades is True

    # 2. on_trade() must NOT clobber synthesized USD buy_vol/sell_vol for sub-minute symbols
    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bt_5s = BarType(
        inst_id,
        BarSpecification(5, BarAggregation.SECOND, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    aux_calls: list[tuple[str, dict[str, float]]] = []

    class _FakeCompiled:
        _subscribe_bar_types = ()

        def naughty_set_aux(
            self,
            sym: str,
            vals: dict[str, float],
            *,
            timeframe: str | None = None,
            ts_event: int | None = None,
        ) -> None:
            del timeframe, ts_event
            aux_calls.append((sym, dict(vals)))

        def on_bar(self, _bar: Any) -> None:
            return None

    # Also verify _DEFAULT_FULL_SUB_PLAN fallback sets synthesize_sub_minute_bars from timeframe
    bridge = _LiveAuxBridgeActor(DataActorConfig())
    bridge.configure(
        compiled_strategy=_FakeCompiled(),
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="no_clobber",
        trader_id="T-002",
        timeframe="5s",
        traded_symbols=("BTC",),
        reference_symbols=(),
        sub_minute_bar_types={"BTC": bt_5s},
    )
    assert bridge.subscription_plan.synthesize_sub_minute_bars is True

    bridge.last_aux["BTC"] = {"quote_vol": 310.0, "buy_vol": 210.0, "sell_vol": 100.0}
    fake_trade = SimpleNamespace(
        instrument_id=inst_id,
        price=SimpleNamespace(as_double=lambda: 105.0),
        size=SimpleNamespace(as_double=lambda: 0.5),
        ts_event=_T0_NS + 5 * _SEC_NS + 100_000_000,
        aggressor_side=AggressorSide.BUY,
    )
    bridge.on_trade(fake_trade)
    # Price updated, but synthesized USD buy_vol/sell_vol NOT overwritten by base-unit flow!
    assert bridge.last_prices["BTC"] == pytest.approx(105.0)
    assert bridge.last_aux["BTC"]["buy_vol"] == pytest.approx(210.0)
    assert bridge.last_aux["BTC"]["sell_vol"] == pytest.approx(100.0)
    assert aux_calls == []

    # 3. HyperliquidLiveTradeBarStream.drain() sorts out-of-order bars by (ts_event, coin)
    stream = HyperliquidLiveTradeBarStream(["BTC", "SOL"], timeframe="5s")
    b_late_ts = SynthesizedBar(
        coin="BTC",
        ts_event=_T0_NS + 10 * _SEC_NS,
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=1.0,
        quote_vol=100.0,
        buy_vol=100.0,
        sell_vol=0.0,
    )
    b_early_ts = SynthesizedBar(
        coin="SOL",
        ts_event=_T0_NS + 5 * _SEC_NS,
        open=50.0,
        high=50.0,
        low=50.0,
        close=50.0,
        volume=2.0,
        quote_vol=100.0,
        buy_vol=0.0,
        sell_vol=100.0,
    )
    stream._emit_bars([b_late_ts, b_early_ts])
    drained = stream.drain()
    assert [(b.ts_event, b.coin) for b in drained] == [
        (_T0_NS + 5 * _SEC_NS, "SOL"),
        (_T0_NS + 10 * _SEC_NS, "BTC"),
    ]


def test_live_node_rejects_multi_sub_minute_timeframes_and_live_keeps_quotes_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject auxiliary sub-minute HL timeframes cleanly; live 5s does not force quotes=True."""
    captured_actors, _ = _patch_fake_live_node(monkeypatch)

    # Multi-sub-minute strategy (5s base + 15s auxiliary) must raise CompilationError cleanly
    multi_sub = (
        nt.Strategy("multi_submin")
        .use(Hyperliquid(hip3=False))
        .long(enter=nt.close > nt.close.tf("15s"))
        .size(pct_equity=0.1)
    )
    with pytest.raises(CompilationError, match="auxiliary sub-minute"):
        nt.paper(multi_sub, timeframe="5s", symbols=["BTC"], max_seconds=1.0)

    # Live mode on 5s does NOT force quotes=True (unlike paper sandbox mode)
    hl = Hyperliquid(hip3=False, private_key="0x" + "11" * 32)
    monkeypatch.setattr(hl, "build_live_exec_config", lambda **_kw: SimpleNamespace())
    live_strat = nt.Strategy("live_submin").use(hl).long(enter=nt.close > 0.0).size(pct_equity=0.1)
    nt.live(live_strat, timeframe="5s", symbols=["BTC"], confirm_live=True, max_seconds=1.0)
    bridge_live = captured_actors[-1]
    assert bridge_live.subscription_plan.synthesize_sub_minute_bars is True
    assert bridge_live.subscription_plan.quotes is False
    assert bridge_live.subscription_plan.trades is False
