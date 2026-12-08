"""Tests for the trade-gw desired-position WebSocket signal feed and live/paper wiring."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import socket
import sys
import threading
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from nautilus_trader.model import InstrumentId
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import naughty as nt
from conftest import HOUR_NS, T0_NS, make_bars_from_closes, make_linear_perp, run_engine
from naughty import cli as cli_mod
from naughty.compiler import NaughtyStrategy
from naughty.live import TradeGwSignalFeed
from naughty.live import service as service_mod
from naughty.live.node import _run_node, _wire_signal_feed

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


class _RecordingFeed:
    """Minimal in-process SignalFeedProtocol implementation for wiring tests."""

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


def _make_compiled(positions: Mapping[str, float | Decimal], *, inner_observer: Any = None) -> Any:
    """Build a minimal compiled-strategy stub exposing portfolio + lifecycle observer hook."""
    pos_map = {k: Decimal(str(v)) for k, v in positions.items()}
    stub = SimpleNamespace(
        portfolio=SimpleNamespace(net_position=lambda inst_id: pos_map[str(inst_id)]),
        _observer=inner_observer,
        positions=pos_map,
    )
    stub.naughty_set_observer = lambda obs: setattr(stub, "_observer", obs)
    return stub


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


def _patch_live_node(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_run: Callable[[list[Any]], None] | None = None,
) -> list[Any]:
    """Patch ``naughty.live.LiveNode`` with a lightweight in-process stub."""
    captured: list[Any] = []

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            captured.append(actor)

        def add_strategy(self, strat: Any) -> None:
            captured.append(strat)

        def handle(self) -> Any:
            return SimpleNamespace(stop=lambda: None)

        def run(self) -> None:
            if on_run is not None:
                on_run(captured)

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_args, **_kwargs: None

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *_args, **_kwargs: _FakeBuilder()),
    )
    return captured


# ---------------------------------------------------------------------------
# Import token, formatting, validation & publishing
# ---------------------------------------------------------------------------


def test_signal_feed_import_token_roundtrip(capsys: pytest.CaptureFixture[str]) -> None:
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
        assert decoded["name"] == "naughty:My Strat"
        port = int(feed.url.rsplit(":", 1)[1])
        assert port > 0
        assert decoded["source_id"] == f"sig_naughty_my-strat_{port}"
        assert decoded["source_type"] == "ws_client"
        assert decoded["config"] == {
            "url": "ws://host.docker.internal:8765",
            "auth_mode": "bearer",
            "disconnect_flatten_after_ms": 30_000,
        }
        mapping = decoded["mapping"]
        assert mapping["intent_type"] == "desired_position"
        assert mapping["symbol_pointer"] == "/symbol"
        assert mapping["strategy_pointer"] == "/strategy"
        assert mapping["target_value_pointer"] == "/target_value"
        assert mapping["target_mode"] == "equity_pct"
        assert mapping["policy"] == {"exec_style": "chase_limit"}
        assert "sup3r-secret" not in json.dumps(decoded)

    no_auth_feed = TradeGwSignalFeed(strategy="no_auth", port=9001, auth_token=None)
    decoded_no_auth = _decode_import_token(no_auth_feed.import_token())
    assert decoded_no_auth["config"]["auth_mode"] == "none"
    assert decoded_no_auth["config"]["url"] == "ws://127.0.0.1:9001"


@pytest.mark.parametrize(
    ("host", "expected_url"),
    [
        ("0.0.0.0", "ws://127.0.0.1:8765"),
        ("127.0.0.1", "ws://127.0.0.1:8765"),
        ("::1", "ws://[::1]:8765"),
        ("::", "ws://[::1]:8765"),
        ("[::1]", "ws://[::1]:8765"),
        ("2001:db8::1", "ws://[2001:db8::1]:8765"),
        ("localhost", "ws://localhost:8765"),
    ],
)
def test_signal_feed_host_url_formatting(host: str, expected_url: str) -> None:
    feed = TradeGwSignalFeed(host=host, port=8765)
    assert feed.url == expected_url


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "match"),
    [
        ({"target_mode": "bogus"}, ValueError, "target_mode"),
        ({"exec_style": "bogus"}, ValueError, "exec_style"),
        ({"port": -1}, ValueError, "port"),
        ({"port": 65_536}, ValueError, "port"),
        ({"port": True}, ValueError, "port"),
        ({"max_queue": 0}, ValueError, "max_queue"),
        ({"max_queue": True}, ValueError, "max_queue"),
        ({"disconnect_flatten_after_ms": -1}, ValueError, "disconnect_flatten_after_ms"),
        ({"disconnect_flatten_after_ms": True}, ValueError, "disconnect_flatten_after_ms"),
        ({"auth_token": ""}, ValueError, "auth_token"),
        ({"auth_token": "   "}, ValueError, "auth_token"),
        ({"auth_token": "tok\nnext"}, ValueError, "auth_token"),
        ({"auth_token": "tok\rnext"}, ValueError, "auth_token"),
        ({"auth_token": "tok\r\nnext"}, ValueError, "auth_token"),
        ({"auth_token": 123}, ValueError, "auth_token"),
        ({"advertise_url": "http://nope"}, ValueError, "advertise_url"),
        ({"advertise_url": "ws://"}, ValueError, "advertise_url"),
        ({"advertise_url": ""}, ValueError, "advertise_url"),
        ({"advertise_url": "   "}, ValueError, "advertise_url"),
        ({"advertise_url": "ws://bad[host"}, ValueError, "advertise_url"),
        ({"ping_interval": 0.0}, ValueError, "ping_interval"),
        ({"ping_interval": -1.0}, ValueError, "ping_interval"),
        ({"ping_interval": float("nan")}, ValueError, "ping_interval"),
        ({"ping_interval": float("inf")}, ValueError, "ping_interval"),
        ({"ping_interval": True}, TypeError, "ping_interval"),
        ({"ping_timeout": 0.0}, ValueError, "ping_timeout"),
        ({"ping_timeout": -2.0}, ValueError, "ping_timeout"),
        ({"ping_timeout": float("inf")}, ValueError, "ping_timeout"),
        ({"ping_timeout": False}, TypeError, "ping_timeout"),
        ({"max_notional_usd": 0.0}, ValueError, "max_notional_usd"),
        ({"max_notional_usd": -10.0}, ValueError, "max_notional_usd"),
        ({"max_notional_usd": float("inf")}, ValueError, "max_notional_usd"),
        ({"max_notional_usd": True}, TypeError, "max_notional_usd"),
        ({"strategy": "   "}, ValueError, "strategy"),
        ({"host": "   "}, ValueError, "host"),
        ({"account": ""}, ValueError, "account"),
        ({"source_epoch": "  "}, ValueError, "source_epoch"),
    ],
)
def test_signal_feed_init_validation(
    kwargs: dict[str, Any],
    exc_type: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exc_type, match=match):
        TradeGwSignalFeed(**kwargs)


def test_signal_feed_init_accepts_optional_ping_none_and_wss_advertise_url() -> None:
    feed = TradeGwSignalFeed(
        ping_interval=None,
        ping_timeout=None,
        advertise_url="  wss://example.com:8443/feed  ",
    )
    decoded = _decode_import_token(feed.import_token())
    assert decoded["config"]["url"] == "wss://example.com:8443/feed"


def test_signal_feed_publish_mapping_overrides_and_copy_isolation() -> None:
    feed = TradeGwSignalFeed(
        strategy="mapper",
        symbol_map={"BTC": "BTCUSDT"},
        target_mode="equity_pct",
        account="hl-main",
        max_notional_usd=5_000.0,
    )
    msg = feed.publish("BTC", Decimal("0.1"), reference_price=Decimal("50000.5"), ts_ns=1)
    assert msg["symbol"] == "BTCUSDT"
    assert msg["target_mode"] == "equity_pct"
    assert msg["account"] == "hl-main"
    assert msg["max_notional_usd"] == 5_000.0
    assert msg["reference_price"] == 50_000.5
    assert msg["intent_type"] == "desired_position"
    assert msg["ts_utc"] == "1970-01-01T00:00:00.000000001Z"

    # Negative zero is normalized to +0.0 (both float and Decimal).
    zero_f = feed.publish("BTC", -0.0, ts_ns=2)
    assert zero_f["target_value"] == 0.0
    assert math.copysign(1.0, zero_f["target_value"]) == 1.0
    zero_d = feed.publish("BTC", Decimal("-0.0"), ts_ns=3)
    assert zero_d["target_value"] == 0.0
    assert math.copysign(1.0, zero_d["target_value"]) == 1.0

    # Per-call overrides do not mutate feed defaults.
    override = feed.publish(
        "ETH",
        2.0,
        target_mode="qty",
        account="hl-alt",
        max_notional_usd=1_250.0,
        ts_ns=4,
    )
    assert override["target_mode"] == "qty"
    assert override["account"] == "hl-alt"
    assert override["max_notional_usd"] == 1_250.0
    assert feed.target_mode == "equity_pct"
    assert feed.account == "hl-main"

    # latest() returns a defensive copy of both the outer dict and inner payloads.
    snap = feed.latest()
    snap["BTCUSDT"]["target_value"] = 999.0
    snap["INJECTED"] = {"target_value": 1.0}
    fresh = feed.latest()
    assert fresh["BTCUSDT"]["target_value"] == 0.0
    assert "INJECTED" not in fresh


@pytest.mark.parametrize(
    ("symbol", "target_value", "kwargs", "exc_type", "match"),
    [
        ("BTC", float("nan"), {}, ValueError, "target_value"),
        ("BTC", float("inf"), {}, ValueError, "target_value"),
        ("BTC", float("-inf"), {}, ValueError, "target_value"),
        ("BTC", 10**400, {}, ValueError, "target_value"),
        ("BTC", True, {}, TypeError, "target_value"),
        ("", 0.0, {}, ValueError, "symbol"),
        ("BTC", 0.0, {"target_mode": "bogus"}, ValueError, "target_mode"),
        ("BTC", 0.0, {"reference_price": 0.0}, ValueError, "reference_price"),
        ("BTC", 0.0, {"reference_price": -1.0}, ValueError, "reference_price"),
        ("BTC", 0.0, {"reference_price": float("nan")}, ValueError, "reference_price"),
        ("BTC", 0.0, {"reference_price": True}, TypeError, "reference_price"),
        ("BTC", 0.0, {"max_notional_usd": 0.0}, ValueError, "max_notional_usd"),
        ("BTC", 0.0, {"max_notional_usd": True}, TypeError, "max_notional_usd"),
        ("BTC", 0.0, {"ts_ns": True}, TypeError, "ts_ns"),
        ("BTC", 0.0, {"ts_ns": "123"}, TypeError, "ts_ns"),
        ("BTC", 0.0, {"ts_ns": 10**30}, ValueError, "ts_ns"),
    ],
)
def test_signal_feed_publish_validation_does_not_mutate_state(
    symbol: str,
    target_value: Any,
    kwargs: dict[str, Any],
    exc_type: type[Exception],
    match: str,
) -> None:
    feed = TradeGwSignalFeed(strategy="val")
    with pytest.raises(exc_type, match=match):
        feed.publish(symbol, target_value, **kwargs)
    assert feed.published_count == 0
    assert feed.latest() == {}


def test_signal_feed_publish_many_on_real_feed() -> None:
    feed = TradeGwSignalFeed(strategy="batch", symbol_map={"BTC": "BTCUSDT"})
    count = feed.publish_many(
        {"BTC": Decimal("1.5"), "ETH": -0.25},
        prices={"BTC": Decimal("50000")},
        ts_ns=123_456,
    )
    assert count == 2
    assert feed.published_count == 2
    snap = feed.latest()
    assert snap["BTCUSDT"]["seq"] == 1
    assert snap["BTCUSDT"]["source_seq"] == 1
    assert snap["BTCUSDT"]["ts_ns"] == 123_456
    assert snap["BTCUSDT"]["reference_price"] == 50_000.0
    assert snap["ETH"]["seq"] == 2
    assert snap["ETH"]["source_seq"] == 2
    assert snap["ETH"]["ts_ns"] == 123_456
    assert snap["ETH"]["reference_price"] is None


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_signal_feed_lifecycle_context_manager_idempotent_and_quiet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with TradeGwSignalFeed(port=0, announce=False) as feed:
        assert feed.is_running
        assert capsys.readouterr().out == ""
        first_url = feed.url
        assert int(first_url.rsplit(":", 1)[1]) > 0
        # Double start is idempotent and keeps the bound port.
        feed.start()
        assert feed.url == first_url
        assert capsys.readouterr().out == ""

    assert not feed.is_running
    # Double stop is idempotent.
    feed.stop()
    assert not feed.is_running


def test_signal_feed_port_in_use_fails_cleanly() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = int(sock.getsockname()[1])

        feed = TradeGwSignalFeed(host="127.0.0.1", port=busy_port, announce=False)
        with pytest.raises(RuntimeError, match="failed to start"):
            feed.start()
        assert not feed.is_running


# ---------------------------------------------------------------------------
# Async WebSocket protocol, ordering, races, backpressure & auth
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_signal_feed_hello_snapshot_updates_and_monotonic_reconnect() -> None:
    with TradeGwSignalFeed(
        strategy="btc_eth",
        port=0,
        account="hl-main",
        announce=False,
    ) as feed:
        feed.publish("BTC", 0.5, reference_price=100.0, ts_ns=1_000_000_000)  # seq=1
        feed.publish("ETH", -1.0, reference_price=20.0, ts_ns=2_000_000_000)  # seq=2
        feed.publish("BTC", -0.25, reference_price=105.0, ts_ns=3_000_000_000)  # seq=3

        async with connect(feed.url, open_timeout=5) as ws1:
            hello = await _recv_json(ws1)
            assert hello["type"] == "hello"
            assert hello["protocol"] == "trade-gw-signal"
            assert hello["version"] == 1
            assert hello["account"] == "hl-main"
            assert hello["source_epoch"] == feed.source_epoch
            assert hello["symbols"] == ["BTC", "ETH"]

            # Monotonic snapshot replay: ETH(seq=2) before BTC(seq=3).
            snap1 = await _recv_json(ws1)
            snap2 = await _recv_json(ws1)
            assert (snap1["symbol"], snap1["source_seq"], snap1["target_value"]) == ("ETH", 2, -1.0)
            assert (snap2["symbol"], snap2["source_seq"], snap2["target_value"]) == (
                "BTC",
                3,
                -0.25,
            )
            assert snap2["reference_price"] == 105.0

            feed.publish("ETH", 0.75, ts_ns=4_000_000_000)  # seq=4
            update = await _recv_json(ws1)
            assert (update["symbol"], update["target_value"], update["source_seq"]) == (
                "ETH",
                0.75,
                4,
            )

        # Reconnect verifies hello headers + strictly ascending replay [BTC(3), ETH(4)].
        async with connect(feed.url, open_timeout=5) as ws2:
            hello2 = await _recv_json(ws2)
            assert hello2["type"] == "hello"
            assert hello2["symbols"] == ["BTC", "ETH"]
            assert hello2["source_epoch"] == feed.source_epoch

            r1 = await _recv_json(ws2)
            r2 = await _recv_json(ws2)
            assert (r1["symbol"], r1["source_seq"], r1["target_value"]) == ("BTC", 3, -0.25)
            assert (r2["symbol"], r2["source_seq"], r2["target_value"]) == ("ETH", 4, 0.75)

        assert feed.published_count == 4

    assert not feed.is_running


@pytest.mark.asyncio
async def test_signal_feed_send_loop_dedups_snapshot_queue_overlap() -> None:
    feed = TradeGwSignalFeed(strategy="race", port=0, announce=False)
    m1 = feed.publish("BTC", 1.0, ts_ns=1)
    m2 = feed.publish("ETH", 2.0, ts_ns=2)

    # Pre-populate queue with items overlapping the snapshot (seq 1, 2) and one newer (seq 3).
    queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
    queue.put_nowait((1, json.dumps(m1)))
    queue.put_nowait((2, json.dumps(m2)))
    live_m3 = {**m1, "seq": 3, "source_seq": 3, "target_value": 3.0}
    queue.put_nowait((3, json.dumps(live_m3)))

    sent: list[dict[str, Any]] = []
    done_evt = asyncio.Event()

    class _FakeConn:
        async def send(self, payload: str) -> None:
            sent.append(json.loads(payload))
            if len(sent) >= 4:
                done_evt.set()

    task = asyncio.create_task(feed._send_loop(cast("Any", _FakeConn()), queue))
    try:
        await asyncio.wait_for(done_evt.wait(), timeout=2.0)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert sent[0]["type"] == "hello"
    targets = sent[1:]
    assert [(m["symbol"], m["source_seq"], m["target_value"]) for m in targets] == [
        ("BTC", 1, 1.0),
        ("ETH", 2, 2.0),
        ("BTC", 3, 3.0),
    ]


@pytest.mark.asyncio
async def test_signal_feed_concurrent_connect_publish_never_duplicates_or_regresses() -> None:
    with TradeGwSignalFeed(strategy="concurrent", port=0, announce=False) as feed:
        total = 25
        start_gate = threading.Event()

        def _publisher() -> None:
            start_gate.wait(timeout=2.0)
            for idx in range(1, total + 1):
                sym = "BTC" if idx % 2 else "ETH"
                feed.publish(sym, float(idx), ts_ns=idx)

        pub_thread = threading.Thread(target=_publisher, daemon=True)
        pub_thread.start()
        start_gate.set()

        seqs: list[int] = []
        async with connect(feed.url, open_timeout=5) as ws:
            hello = await _recv_json(ws)
            assert hello["type"] == "hello"
            while not seqs or seqs[-1] < total:
                msg = await _recv_json(ws)
                seqs.append(int(msg["source_seq"]))

        pub_thread.join(timeout=2.0)
        assert seqs == sorted(seqs)
        assert len(seqs) == len(set(seqs))
        assert seqs[-1] == total


@pytest.mark.asyncio
async def test_signal_feed_bearer_auth_hardening() -> None:
    with TradeGwSignalFeed(port=0, auth_token="s3cret", announce=False) as feed:
        rejected_headers: list[Any] = [
            None,
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Bearer s3cret2"},
            {"Authorization": "Basic s3cret"},
            {"Authorization": "Bearer"},
            {"Authorization": "s3cret"},
            [("Authorization", "Bearer s3cret"), ("Authorization", "Bearer s3cret")],
        ]
        for headers in rejected_headers:
            with pytest.raises(InvalidStatus) as excinfo:
                async with connect(feed.url, open_timeout=5, additional_headers=headers):
                    pass
            assert excinfo.value.response.status_code == 401
            assert excinfo.value.response.headers.get("WWW-Authenticate") == "Bearer"

        for scheme in ("Bearer", "bearer", "BEARER"):
            async with connect(
                feed.url,
                open_timeout=5,
                additional_headers={"Authorization": f"{scheme} s3cret"},
            ) as ws:
                hello = await _recv_json(ws)
                assert hello["type"] == "hello"


@pytest.mark.asyncio
async def test_signal_feed_slow_client_bounded_queue_drops_oldest() -> None:
    with TradeGwSignalFeed(port=0, max_queue=2, announce=False) as feed:
        async with connect(feed.url, open_timeout=5) as ws:
            hello = await _recv_json(ws)
            assert hello["type"] == "hello"

            # Publish a burst atomically on the server loop so all 5 broadcasts
            # enqueue before _send_loop wakes to drain the max_queue=2 buffer.
            burst_done = threading.Event()

            def _burst() -> None:
                for idx in range(1, 6):
                    feed.publish("BTC", float(idx), ts_ns=idx)
                burst_done.set()

            assert feed._loop is not None
            feed._loop.call_soon_threadsafe(_burst)
            assert await asyncio.to_thread(burst_done.wait, 2.0)

            m1 = await _recv_json(ws)
            m2 = await _recv_json(ws)
            assert (m1["source_seq"], m1["target_value"]) == (4, 4.0)
            assert (m2["source_seq"], m2["target_value"]) == (5, 5.0)


@pytest.mark.asyncio
async def test_signal_feed_multi_client_fanout_inbound_ignore_and_active_stop() -> None:
    feed = TradeGwSignalFeed(port=0, announce=False)
    feed.start()
    try:
        async with connect(feed.url, open_timeout=5) as ws1:
            assert (await _recv_json(ws1))["type"] == "hello"
            ws2 = await connect(feed.url, open_timeout=5)
            try:
                assert (await _recv_json(ws2))["type"] == "hello"
                assert feed.client_count == 2

                # Inbound client frames are safely ignored.
                await ws1.send('{"type":"subscribe","symbols":["BTC"]}')
                feed.publish("BTC", 1.25, ts_ns=10)

                u1 = await _recv_json(ws1)
                u2 = await _recv_json(ws2)
                assert u1["target_value"] == 1.25
                assert u2["target_value"] == 1.25

                await ws1.close()
                await _wait_for(lambda: feed.client_count == 1)

                # Stopping with ws2 still connected exits cleanly without hanging.
                await asyncio.to_thread(feed.stop)
                assert not feed.is_running
                assert feed.client_count == 0
                with pytest.raises(ConnectionClosed):
                    await _recv_json(ws2)
            finally:
                await ws2.close()
    finally:
        feed.stop()


# ---------------------------------------------------------------------------
# Zero-lag position publishing + bar-step heartbeat
# ---------------------------------------------------------------------------


def test_wire_signal_feed_position_events_immediate_and_sanitized() -> None:
    feed = _RecordingFeed()
    btc = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    unknown = InstrumentId.from_str("DOGE-USD-PERP.HYPERLIQUID")
    inner_events: list[str] = []
    inner_obs = SimpleNamespace(
        on_order_filled=lambda _ev, *, strategy: inner_events.append("fill"),
        on_position_opened=lambda _ev, *, strategy: inner_events.append("open"),
        on_position_changed=lambda _ev, *, strategy: inner_events.append("change"),
        on_position_closed=lambda _ev, *, strategy: inner_events.append("close"),
    )
    compiled = _make_compiled({str(btc): Decimal("0.5")}, inner_observer=inner_obs)
    last_prices: dict[str, float] = {"BTC": 50_000.0}

    _wire_signal_feed(
        feed,
        compiled=compiled,
        symbol_by_inst_id={btc: "BTC"},
        last_prices=last_prices,
    )
    obs = compiled._observer
    assert obs is not None

    # Fill delegates to inner observer without publishing.
    obs.on_order_filled(SimpleNamespace(instrument_id=btc, ts_event=100), strategy=compiled)
    assert feed.calls == []

    # Open: uses valid last_prices.
    obs.on_position_opened(
        SimpleNamespace(instrument_id=btc, ts_event=101, last_px=49_000.0), strategy=compiled
    )
    assert feed.calls[-1] == ({"BTC": 0.5}, {"BTC": 50_000.0}, 101)

    # Change: invalid/missing last_prices falls back to event.last_px (supporting .as_double()).
    compiled.positions[str(btc)] = Decimal("1.25")
    last_prices["BTC"] = float("nan")
    px_obj = SimpleNamespace(as_double=lambda: 51_000.0)
    obs.on_position_changed(
        SimpleNamespace(instrument_id=btc, ts_event=102, last_px=px_obj), strategy=compiled
    )
    assert feed.calls[-1] == ({"BTC": 1.25}, {"BTC": 51_000.0}, 102)

    # Close: normalizes -0.0 -> +0.0 and omits prices when both sources are invalid.
    compiled.positions[str(btc)] = Decimal("-0.0")
    last_prices.clear()
    obs.on_position_closed(
        SimpleNamespace(instrument_id=btc, ts_event=103, last_px=-5.0), strategy=compiled
    )
    targets, prices, ts = feed.calls[-1]
    assert targets == {"BTC": 0.0}
    assert math.copysign(1.0, targets["BTC"]) == 1.0
    assert prices is None
    assert ts == 103
    assert inner_events == ["fill", "open", "change", "close"]

    # Unknown instrument is ignored.
    before = len(feed.calls)
    obs.on_position_opened(
        SimpleNamespace(instrument_id=unknown, ts_event=104, last_px=1.0), strategy=compiled
    )
    assert len(feed.calls) == before

    # Feed publish errors are swallowed so strategy callbacks never crash.
    feed.fail_publish = True
    obs.on_position_changed(
        SimpleNamespace(instrument_id=btc, ts_event=105, last_px=52_000.0), strategy=compiled
    )


def test_wire_signal_feed_bar_heartbeat_sanitizes_and_isolates_callback() -> None:
    feed = _RecordingFeed()
    btc = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    eth = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    compiled = _make_compiled({str(btc): Decimal("0.5"), str(eth): Decimal("-0.0")})
    seen: list[tuple[int, dict[str, float]]] = []

    step = _wire_signal_feed(
        feed,
        compiled=compiled,
        symbol_by_inst_id={btc: "BTC", eth: "ETH"},
        last_prices={},
        on_bar_step=lambda ts_ns, closes: seen.append((ts_ns, dict(closes))),
    )
    bad_closes: Any = {
        "BTC": 100.0,
        "ETH": 0.0,
        "SOL": float("nan"),
        "XRP": -5.0,
        "BAD": True,
    }
    step(123, bad_closes)

    assert len(feed.calls) == 1
    targets, prices, ts = feed.calls[0]
    assert targets == {"BTC": 0.5, "ETH": 0.0}
    assert math.copysign(1.0, targets["ETH"]) == 1.0
    assert prices == {"BTC": 100.0}
    assert ts == 123
    assert seen == [(123, dict(bad_closes))]

    # Feed errors do not suppress user on_bar_step.
    feed.fail_publish = True
    step(456, {"BTC": 101.0})
    assert seen[-1] == (456, {"BTC": 101.0})

    # Works cleanly when on_bar_step=None.
    feed.fail_publish = False
    step_no_cb = _wire_signal_feed(
        feed,
        compiled=compiled,
        symbol_by_inst_id={btc: "BTC"},
        last_prices={},
    )
    step_no_cb(789, {"BTC": 102.0})
    assert feed.calls[-1] == ({"BTC": 0.5}, {"BTC": 102.0}, 789)


def test_naughty_strategy_position_callback_zero_bar_lag_e2e() -> None:
    inst = make_linear_perp("BTCUSDT", "BINANCE", min_qty="0.001", lot_size="0.001")
    bars = make_bars_from_closes(
        inst,
        [100.0, 110.0, 120.0, 90.0],
        start_ns=T0_NS,
        step_ns=HOUR_NS,
        volume=10_000.0,
    )
    weight = nt.when(nt.close >= 120.0, 0.5).otherwise(
        nt.when(nt.close >= 110.0, 0.2).otherwise(0.0)
    )
    strat = nt.Strategy("zero_lag_e2e").weights(weight, every="1h")
    compiled = strat.compile(instruments={"BTC": str(inst.id)}, timeframe="1h")

    feed = _RecordingFeed()
    _wire_signal_feed(
        feed,
        compiled=compiled,
        symbol_by_inst_id={inst.id: "BTC"},
        last_prices={},
    )
    run_engine(compiled, instruments=[inst], bars=bars, capital=100_000.0)

    # Open on bar 2 (close=110), increase on bar 3 (close=120), close on bar 4 (close=90).
    assert len(feed.calls) == 3
    (t_open, p_open, ts_open), (t_chg, p_chg, ts_chg), (t_close, _p_close, ts_close) = feed.calls

    assert ts_open == T0_NS + 2 * HOUR_NS
    assert t_open["BTC"] > 0.0
    assert p_open == {"BTC": 110.0}

    assert ts_chg == T0_NS + 3 * HOUR_NS
    assert t_chg["BTC"] > t_open["BTC"]
    assert p_chg == {"BTC": 120.0}

    assert ts_close == T0_NS + 4 * HOUR_NS
    assert t_close["BTC"] == 0.0
    assert math.copysign(1.0, t_close["BTC"]) == 1.0


# ---------------------------------------------------------------------------
# nt.paper() & nt.signal_feed() integration
# ---------------------------------------------------------------------------


def test_paper_signal_feed_wires_callbacks_and_stops_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    btc_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    pos_qty = {"val": Decimal("0.75")}
    fake_portfolio = SimpleNamespace(net_position=lambda _inst_id: pos_qty["val"])
    monkeypatch.setattr(
        NaughtyStrategy,
        "portfolio",
        property(lambda _self: fake_portfolio),
        raising=False,
    )

    feed = TradeGwSignalFeed(
        strategy="sig_feed_smoke",
        port=0,
        account="hl-main",
        announce=False,
    )

    def _on_run(captured: list[Any]) -> None:
        assert feed.is_running
        assert int(feed.url.rsplit(":", 1)[1]) > 0
        bridge, compiled = captured[0], captured[1]
        assert bridge._on_bar_step is not None
        assert compiled._observer is not None

        bridge._on_bar_step(1_000, {"BTC": 100.0})
        assert feed.published_count == 1
        assert feed.latest()["BTC"]["target_value"] == 0.75

        pos_qty["val"] = Decimal("0.0")
        compiled._observer.on_position_closed(
            SimpleNamespace(instrument_id=btc_id, ts_event=2_000, last_px=101.0),
            strategy=compiled,
        )
        assert feed.published_count == 2
        latest_btc = feed.latest()["BTC"]
        assert latest_btc["target_value"] == 0.0
        assert latest_btc["ts_ns"] == 2_000
        assert latest_btc["reference_price"] == 101.0

    _patch_live_node(monkeypatch, on_run=_on_run)
    strategy = nt.Strategy("sig_feed_smoke").weights(nt.close * 0.0)
    result = nt.paper(
        strategy,
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
        signal_feed=feed,
        max_seconds=1.0,
    )

    assert result.signal_feed_url is not None
    assert int(result.signal_feed_url.rsplit(":", 1)[1]) > 0
    assert not feed.is_running

    with pytest.raises(ValueError, match="paper mode"):
        _run_node(strategy, mode="live", signal_feed=feed)


def test_signal_feed_wrapper_wires_options_and_paper_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_feeds: list[TradeGwSignalFeed] = []
    real_cls = TradeGwSignalFeed

    def _spy_feed(*args: Any, **kwargs: Any) -> TradeGwSignalFeed:
        instance = real_cls(*args, **kwargs)
        created_feeds.append(instance)
        return instance

    monkeypatch.setattr(sys.modules["naughty.live.node"], "TradeGwSignalFeed", _spy_feed)
    seen_steps: list[int] = []
    monkeypatch.setattr(
        NaughtyStrategy,
        "portfolio",
        property(lambda _self: SimpleNamespace(net_position=lambda _id: Decimal("1.0"))),
        raising=False,
    )
    _patch_live_node(
        monkeypatch,
        on_run=lambda cap: cap[0]._on_bar_step(5_000, {"BTC": 250.0}),
    )

    strategy = nt.Strategy("wrapper_strat").weights(nt.close * 0.0)
    result = nt.signal_feed(
        strategy,
        port=0,
        account="hl-main",
        auth_token="tok-123",
        symbol_map={"BTC": "BTCUSDT"},
        max_notional_usd=5_000.0,
        advertise_url="ws://host.docker.internal:9999",
        exec_style="passive_join",
        disconnect_flatten_after_ms=15_000,
        announce=False,
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
        max_seconds=1.0,
        on_bar_step=lambda ts, _closes: seen_steps.append(ts),
    )

    assert len(created_feeds) == 1
    feed = created_feeds[0]
    assert feed.strategy == "wrapper_strat"
    assert feed.target_mode == "qty"
    assert feed.account == "hl-main"
    assert not feed.is_running
    assert result.signal_feed_url is not None
    assert int(result.signal_feed_url.rsplit(":", 1)[1]) > 0
    assert seen_steps == [5_000]
    assert feed.latest()["BTCUSDT"]["target_value"] == 1.0

    decoded = _decode_import_token(feed.import_token())
    assert decoded["config"] == {
        "url": "ws://host.docker.internal:9999",
        "auth_mode": "bearer",
        "disconnect_flatten_after_ms": 15_000,
    }
    assert decoded["mapping"]["policy"] == {"exec_style": "passive_join"}


@pytest.mark.parametrize("target_mode", ["equity_pct", "notional_usd"])
def test_paper_signal_feed_rejects_non_qty_target_mode(target_mode: Any) -> None:
    feed = TradeGwSignalFeed(port=0, target_mode=target_mode, announce=False)
    strategy = nt.Strategy("bad_mode").weights(nt.close * 0.0)
    with pytest.raises(ValueError, match="target_mode"):
        nt.paper(
            strategy,
            instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
            signal_feed=feed,
        )
    assert not feed.is_running


def test_paper_signal_feed_ownership_and_error_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = nt.Strategy("ownership").weights(nt.close * 0.0)

    # 1. Caller-owned pre-started feed is NOT stopped on exit.
    _patch_live_node(monkeypatch)
    caller_feed = _RecordingFeed()
    caller_feed.start()
    nt.paper(
        strategy,
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        signal_feed=caller_feed,
    )
    assert caller_feed.is_running
    assert (caller_feed.started, caller_feed.stopped) == (1, 0)

    # 2. Auto-started feed IS stopped if node.run() raises.
    def _boom(_captured: list[Any]) -> None:
        raise RuntimeError("node boom")

    _patch_live_node(monkeypatch, on_run=_boom)
    auto_feed = _RecordingFeed()
    with pytest.raises(RuntimeError, match="node boom"):
        nt.paper(
            strategy,
            instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
            signal_feed=auto_feed,
        )
    assert not auto_feed.is_running
    assert (auto_feed.started, auto_feed.stopped) == (1, 1)

    # 3. Compile/setup failure does NOT start the feed.
    setup_feed = _RecordingFeed()

    def _fail_compile(_self: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("compile fail")

    monkeypatch.setattr(nt.Strategy, "compile", _fail_compile)
    with pytest.raises(RuntimeError, match="compile fail"):
        nt.paper(
            strategy,
            instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
            signal_feed=setup_feed,
        )
    assert not setup_feed.is_running
    assert (setup_feed.started, setup_feed.stopped) == (0, 0)


# ---------------------------------------------------------------------------
# CLI (`naughty run signal-feed`) & systemd service support
# ---------------------------------------------------------------------------


def _write_cli_strategy(tmp_path: Path) -> Path:
    strat_file = tmp_path / "sig_strat.py"
    strat_file.write_text(
        'import naughty as nt\nstrategy = nt.Strategy("cli_sig").weights(nt.close * 0.0)\n',
        encoding="utf-8",
    )
    return strat_file


def test_cli_run_signal_feed_wires_flags_env_token_and_json_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    strat_file = _write_cli_strategy(tmp_path)
    recorded: dict[str, Any] = {}

    def _fake_signal_feed(strategy: nt.Strategy, **kwargs: Any) -> nt.LiveResult:
        recorded["strategy"] = strategy.name
        recorded["kwargs"] = kwargs
        return nt.LiveResult(
            mode="paper",
            strategy_name=strategy.name,
            trader_id=kwargs["trader_id"],
            timeframe=kwargs["timeframe"],
            environment="mainnet",
            traded_symbols=("BTC",),
            reference_symbols=(),
            elapsed_seconds=0.1,
            quotes_received=0,
            trades_received=0,
            bars_received=0,
            mark_updates=0,
            index_updates=0,
            funding_updates=0,
            aux_updates=0,
            warmup_bars_loaded=0,
            signal_feed_url="ws://127.0.0.1:9123",
        )

    monkeypatch.setattr(nt, "signal_feed", _fake_signal_feed)
    monkeypatch.setenv("NAUGHTY_SIGNAL_AUTH_TOKEN", "env-secret-tok")

    rc = cli_mod.main(
        [
            "run",
            "signal-feed",
            str(strat_file),
            "-s",
            "BTC",
            "-t",
            "5m",
            "--host",
            "0.0.0.0",
            "--port",
            "9123",
            "--account",
            "hl-acct",
            "--advertise-url",
            "ws://host.docker.internal:9123",
            "--exec-style",
            "chase_limit",
            "--disconnect-flatten-after-ms",
            "12000",
            "--max-notional-usd",
            "25000",
            "--symbol-map",
            "BTC=BTCUSDT",
            "--symbol-map",
            "ETH=ETHUSDT",
            "--json",
        ]
    )
    assert rc == 0
    assert recorded["strategy"] == "cli_sig"
    kw = recorded["kwargs"]
    assert kw["host"] == "0.0.0.0"
    assert kw["port"] == 9123
    assert kw["account"] == "hl-acct"
    assert kw["auth_token"] == "env-secret-tok"
    assert kw["advertise_url"] == "ws://host.docker.internal:9123"
    assert kw["exec_style"] == "chase_limit"
    assert kw["disconnect_flatten_after_ms"] == 12_000
    assert kw["max_notional_usd"] == 25_000.0
    assert kw["symbol_map"] == {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
    assert kw["announce"] is False  # suppressed under --json so stdout stays valid JSON

    payload = json.loads(capsys.readouterr().out)
    assert payload["signal_feed_url"] == "ws://127.0.0.1:9123"


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--port", "70000"],
        ["--disconnect-flatten-after-ms", "-1"],
        ["--max-notional-usd", "0"],
        ["--symbol-map", "BTCUSDT"],
        ["--symbol-map", "BTC="],
    ],
)
def test_cli_run_signal_feed_validation_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_args: list[str],
) -> None:
    strat_file = _write_cli_strategy(tmp_path)
    rc = cli_mod.main(["run", "signal-feed", str(strat_file), *bad_args])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_run_signal_feed_service_unit_and_secret_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strat_file = _write_cli_strategy(tmp_path)
    state_dir = tmp_path / "run_state"
    unit_dir = tmp_path / "systemd"
    monkeypatch.setattr(service_mod, "default_systemd_user_dir", lambda: unit_dir)
    monkeypatch.setattr(
        cli_mod,
        "_SERVICE_COMMAND_RUNNER",
        lambda _cmd: service_mod.CommandResult(returncode=0),
    )

    rc = cli_mod.main(
        [
            "run",
            "signal-feed",
            str(strat_file),
            "-s",
            "BTC",
            "--state-dir",
            str(state_dir),
            "--name",
            "sig-svc",
            "--port",
            "9123",
            "--exec-style",
            "passive_join",
            "--symbol-map",
            "BTC=BTCUSDT",
            "--service",
            "--quiet",
        ]
    )
    assert rc == 0
    unit_text = (unit_dir / "naughty-sig-svc.service").read_text(encoding="utf-8")
    assert "run signal-feed" in unit_text
    assert "--port 9123" in unit_text
    assert "--exec-style passive_join" in unit_text
    assert "--symbol-map BTC=BTCUSDT" in unit_text
    assert "NAUGHTY_SIGNAL_AUTH_TOKEN" not in unit_text

    with pytest.raises(service_mod.ServiceError, match="NAUGHTY_SIGNAL_AUTH_TOKEN"):
        service_mod.render_systemd_unit(
            name="bad",
            mode="signal-feed",
            strategy_name="cli_sig",
            exec_start="env NAUGHTY_SIGNAL_AUTH_TOKEN=secret naughty",
            working_dir=tmp_path,
        )
