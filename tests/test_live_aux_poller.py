"""Tests for generic LiveAuxPollerProtocol support in live/bridge.py and live/node.py."""

import json
import math
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import pytest
from nautilus_trader.common import DataActorConfig
from nautilus_trader.model import BarType, CustomData, InstrumentId

import naughty as nt
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.adapters.oxarchive import OxArchive
from naughty.live import (
    LiveAuxPollerProtocol,
    LiveSubscriptionPlan,
    _JsonlEventLogger,
    _LiveAuxBridgeActor,
    build_live_subscription_plan,
)
from naughty.streams import (
    AUX_STREAM_DATA_TYPE,
    AdapterCapabilities,
    AdapterDataBundle,
    AuxStreamUpdate,
)
from naughty.streams import (
    LiveAuxPollerProtocol as StreamsLiveAuxPollerProtocol,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from naughty.portfolio import BarSnapshot, PortfolioContext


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
        self.interval_queries: list[frozenset[str]] = []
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
        self.interval_queries.append(frozenset(required_streams))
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


class _SpyBridgeActor(_LiveAuxBridgeActor):
    """Test double exposing Nautilus actor hooks without requiring a live Rust engine."""

    def __init__(self) -> None:
        super().__init__(DataActorConfig())
        self.published: list[tuple[Any, Any]] = []
        self.running: bool = True

    def is_running(self) -> bool:
        return self.running

    @property
    def cache(self) -> Any:  # type: ignore[override]
        return SimpleNamespace(instrument=lambda _iid: object())

    def subscribe_quotes(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_trades(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_mark_prices(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_index_prices(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_funding_rates(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_data(self, *_a: Any, **_kw: Any) -> None:
        return None

    def subscribe_bars(self, *_a: Any, **_kw: Any) -> None:
        return None

    def publish_data(self, data_type: Any, data: Any) -> None:
        self.published.append((data_type, data))


class _AuxCaptureModel:
    """Minimal PortfolioModel declaring custom aux stream requirements."""

    def __init__(self, required: frozenset[str]) -> None:
        self.required_streams = frozenset(required)
        self.warmup_bars = 1
        self.seen_aux: list[dict[str, dict[str, float]]] = []

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, bars
        self.seen_aux.append({sym: dict(vals) for sym, vals in aux.items()})

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        return dict.fromkeys(ctx.symbols, 0.0)

    def save_state(self) -> dict[str, Any]:
        return {}

    def load_state(self, state: Mapping[str, Any]) -> None:
        del state

    def reset(self) -> None:
        self.seen_aux.clear()


def test_subscription_plan_custom_aux_capability_gating() -> None:
    assert LiveAuxPollerProtocol is StreamsLiveAuxPollerProtocol
    poller = _FakeAuxPoller("custom", frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}))
    assert isinstance(poller, LiveAuxPollerProtocol)

    # Default is False and backwards-compatible with existing plans
    default_plan = LiveSubscriptionPlan()
    assert default_plan.poll_custom_aux is False
    assert default_plan.needs_poller_thread is False

    # Disjoint required_streams -> poll_custom_aux False, zero poller thread
    disjoint = build_live_subscription_plan(
        frozenset({"funding"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}),
    )
    assert disjoint.poll_custom_aux is False
    assert disjoint.needs_poller_thread is False

    # Empty custom_aux_poll_streams -> poll_custom_aux False even if custom streams required
    no_poller = build_live_subscription_plan(
        frozenset({"vwap_breadth_pct"}),
        settle_funding=False,
    )
    assert no_poller.poll_custom_aux is False
    assert no_poller.needs_poller_thread is False

    # Intersecting streams -> poll_custom_aux True & needs_poller_thread True,
    # without enabling unrelated quote/trade/asset_ctx subscriptions
    active = build_live_subscription_plan(
        frozenset({"vwap_breadth_pct"}),
        settle_funding=False,
        custom_aux_poll_streams=frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}),
    )
    assert active.poll_custom_aux is True
    assert active.needs_poller_thread is True
    assert active.quotes is False
    assert active.trades is False
    assert active.asset_ctxs_ws is False
    assert active.poll_asset_ctxs is False
    assert active.poll_tradfi is False


def test_bridge_custom_aux_immediate_periodic_coalescing_and_bar_flush() -> None:
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    eth_iid = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    call_order: list[tuple[str, str, dict[str, float]]] = []

    def _spy_set_aux(
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        del timeframe, ts_event
        call_order.append(("set_aux", symbol, dict(values)))

    poller_fast = _FakeAuxPoller(
        "fast_poller",
        frozenset({"vwap_breadth_pct", "unused_stream"}),
        interval_secs=0.025,
        payload_fn=lambda syms, req, idx, _ms: {
            sym: {"vwap_breadth_pct": 0.5 + 0.05 * idx, "bad_nan": math.nan}
            for sym in syms
            if "vwap_breadth_pct" in req
        },
    )
    poller_slow = _FakeAuxPoller(
        "slow_poller",
        frozenset({"s2_fuel_up_usd"}),
        interval_secs=5.0,
        payload_fn=lambda syms, _req, _idx, _ms: {
            sym: {"s2_fuel_up_usd": 125_000.0} for sym in syms
        },
    )
    poller_unused = _FakeAuxPoller(
        "unused_poller",
        frozenset({"unrelated_metric"}),
        interval_secs=0.01,
    )

    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=SimpleNamespace(naughty_set_aux=_spy_set_aux),
        symbol_by_inst_id={btc_iid: "BTC", eth_iid: "ETH"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="custom_aux_test",
        trader_id="AUX-1",
        timeframe="15m",
        traded_symbols=("BTC", "ETH"),
        reference_symbols=(),
        custom_aux_pollers=(poller_fast, poller_slow, poller_unused),
        required_streams=frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}),
        subscription_plan=LiveSubscriptionPlan(funding_rates=False, poll_custom_aux=True),
    )

    # Only intersecting pollers are bound, with exact active stream subsets
    assert len(bridge.custom_aux_pollers) == 2
    assert bridge.custom_aux_pollers[0].streams == frozenset({"vwap_breadth_pct"})
    assert bridge.custom_aux_pollers[1].streams == frozenset({"s2_fuel_up_usd"})
    assert poller_unused.interval_queries == []

    bridge.on_start()
    try:
        assert bridge._poller_thread is not None
        assert bridge._poller_thread.is_alive()
        # Immediate initial poll for BOTH pollers, plus periodic 2nd poll for fast poller
        assert poller_slow.first_poll.wait(timeout=2.0)
        assert poller_fast.second_poll.wait(timeout=2.0)
        # Wait briefly so latest queue puts complete before bar drain
        time.sleep(0.02)

        # Drain into naughty_set_aux + AuxStreamUpdate on bar arrival BEFORE bar evaluation
        bar = SimpleNamespace(
            bar_type=BarType.from_str("BTC-USD-PERP.HYPERLIQUID-15-MINUTE-LAST-EXTERNAL"),
            ts_event=1_780_000_000_000_000_000,
            close=SimpleNamespace(as_double=lambda: 90_000.0),
        )
        bridge.on_bar(bar)
    finally:
        bridge.shutdown(reason="test_done")

    assert bridge._poller_thread is not None
    assert not bridge._poller_thread.is_alive()
    assert poller_unused.calls == []
    assert len(poller_slow.calls) == 1
    assert len(poller_fast.calls) >= 2
    # Poller received ONLY active subset, never unrequested streams
    assert all(req == frozenset({"vwap_breadth_pct"}) for _, req, _ in poller_fast.calls)
    assert all(syms == ("BTC", "ETH") for syms, _, _ in poller_fast.calls)
    assert all(ms is not None and ms > 0 for _, _, ms in poller_fast.calls)

    # Coalesced values from BOTH pollers delivered cleanly (non-finite filtered out)
    for sym in ("BTC", "ETH"):
        assert "vwap_breadth_pct" in bridge.last_aux[sym]
        assert bridge.last_aux[sym]["vwap_breadth_pct"] >= 0.60
        assert bridge.last_aux[sym]["s2_fuel_up_usd"] == pytest.approx(125_000.0)
        assert "bad_nan" not in bridge.last_aux[sym]

    # Both naughty_set_aux and MessageBus CustomData(AuxStreamUpdate) fired
    delivered_syms = {sym for kind, sym, _ in call_order if kind == "set_aux"}
    assert delivered_syms == {"BTC", "ETH"}
    aux_published = [
        payload.data
        for dtype, payload in bridge.published
        if dtype == AUX_STREAM_DATA_TYPE and isinstance(payload, CustomData)
    ]
    assert aux_published
    assert all(isinstance(u, AuxStreamUpdate) for u in aux_published)
    assert {u.symbol for u in aux_published} >= {"BTC", "ETH"}

    # Repeated shutdown is an idempotent no-op
    bridge.shutdown(reason="repeat")


def test_bridge_custom_aux_error_isolation_and_credential_redaction(tmp_path: Path) -> None:
    secret_attr = "my-internal-poller-secret-42"
    secret_bearer = "tok_live_secret_bearer_999"
    secret_oxa = "oxa_live_key_1234567890abcdef"
    secret_qparam = "qp_secret_value_77"

    def _always_fail(
        _syms: Sequence[str],
        _req: frozenset[str],
        _idx: int,
        _ms: int | None,
    ) -> Mapping[str, Mapping[str, float]]:
        raise RuntimeError(
            f"HTTP 401 Authorization: Bearer {secret_bearer} "
            f"url=https://api.0xarchive.io?api_key={secret_qparam} "
            f"key={secret_oxa} raw={secret_attr}"
        )

    failing = _FakeAuxPoller(
        "failing_ox",
        frozenset({"pos_long_entry"}),
        interval_secs=0.02,
        payload_fn=_always_fail,
        api_key=secret_attr,
    )
    healthy = _FakeAuxPoller(
        "healthy_aux",
        frozenset({"vwap_breadth_pct"}),
        interval_secs=0.02,
        payload_fn=lambda syms, _req, _idx, _ms: {sym: {"vwap_breadth_pct": 0.72} for sym in syms},
    )

    events_path = tmp_path / "events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=SimpleNamespace(naughty_set_aux=lambda *_a, **_kw: None),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="error_isolation",
        trader_id="ERR-1",
        timeframe="15m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        custom_aux_pollers=(failing, healthy),
        required_streams=frozenset({"pos_long_entry", "vwap_breadth_pct"}),
        subscription_plan=LiveSubscriptionPlan(funding_rates=False, poll_custom_aux=True),
    )

    bridge.on_start()
    try:
        assert failing.second_poll.wait(timeout=2.0)
        assert healthy.second_poll.wait(timeout=2.0)
        assert bridge._poller_thread is not None
        assert bridge._poller_thread.is_alive()
        bar = SimpleNamespace(
            bar_type=BarType.from_str("BTC-USD-PERP.HYPERLIQUID-15-MINUTE-LAST-EXTERNAL"),
            ts_event=1_780_000_000_000_000_000,
            close=SimpleNamespace(as_double=lambda: 90_000.0),
        )
        bridge.on_bar(bar)
    finally:
        bridge.shutdown(reason="done")
        ev_logger.close()

    # Healthy poller delivered values despite sibling raising on every tick
    assert bridge.last_aux["BTC"]["vwap_breadth_pct"] == pytest.approx(0.72)

    # Verify structured warning was logged with ZERO credential leakage
    raw_log = events_path.read_text(encoding="utf-8")
    for secret in (secret_attr, secret_bearer, secret_oxa, secret_qparam):
        assert secret not in raw_log
    warnings = [
        json.loads(line)
        for line in raw_log.splitlines()
        if json.loads(line).get("event") == "poll_warning"
    ]
    assert warnings
    assert any(
        w.get("source") == "failing_ox" and "<redacted>" in w.get("error", "") for w in warnings
    )


def test_bridge_rejects_invalid_poller_interval_and_skips_thread_when_unused() -> None:
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bridge = _SpyBridgeActor()

    for bad_iv in (0.0, -1.0, math.nan, math.inf, True):
        bad_poller = _FakeAuxPoller(
            "bad_iv",
            frozenset({"vwap_breadth_pct"}),
            interval_secs=cast("Any", bad_iv),
        )
        with pytest.raises(ValueError, match="live_poll_interval_secs"):
            bridge.configure(
                compiled_strategy=SimpleNamespace(),
                symbol_by_inst_id={btc_iid: "BTC"},
                hl_adapter=Hyperliquid(hip3=False),
                tradfi_adapters=(),
                event_logger=_JsonlEventLogger(None),
                mode="paper",
                strategy_name="bad_iv",
                trader_id="BAD-1",
                timeframe="15m",
                traded_symbols=("BTC",),
                reference_symbols=(),
                custom_aux_pollers=(bad_poller,),
                required_streams=frozenset({"vwap_breadth_pct"}),
            )

    # Disjoint required_streams -> poll_custom_aux=False and no thread spawned
    idle_poller = _FakeAuxPoller("idle", frozenset({"vwap_breadth_pct"}), interval_secs=0.02)
    bridge.configure(
        compiled_strategy=SimpleNamespace(),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="idle_test",
        trader_id="IDLE-1",
        timeframe="15m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        custom_aux_pollers=(idle_poller,),
        required_streams=frozenset({"funding"}),
    )
    assert bridge.subscription_plan.poll_custom_aux is False
    assert bridge.custom_aux_pollers == ()
    bridge.on_start()
    assert bridge._poller_thread is None
    assert idle_poller.calls == []
    bridge.shutdown(reason="done")


def test_node_discovers_custom_aux_pollers_and_passes_warmup_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_actors: list[Any] = []
    warmup_calls: list[tuple[str, frozenset[str]]] = []
    poll_ready_event: list[threading.Event] = []

    class _FakeHandle:
        def stop(self) -> None:
            return None

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            captured_actors.append(actor)

        def add_strategy(self, _strat: Any) -> None:
            return None

        def handle(self) -> _FakeHandle:
            return _FakeHandle()

        def run(self) -> None:
            # Exercise the bridge poller lifecycle briefly inside node.run()
            for actor in captured_actors:
                if isinstance(actor, _LiveAuxBridgeActor):
                    actor._sub_plan = LiveSubscriptionPlan(
                        funding_rates=False,
                        poll_custom_aux=actor.subscription_plan.poll_custom_aux,
                    )
                    if actor.subscription_plan.poll_custom_aux and actor.custom_aux_pollers:
                        actor._stop_event.clear()
                        actor._poller_thread = threading.Thread(
                            target=actor._poll_loop, daemon=True
                        )
                        actor._poller_thread.start()
                        # Wait deterministically for initial poll to enqueue before node exits
                        poller_obj = actor.custom_aux_pollers[0].poller
                        first_poll = getattr(poller_obj, "first_poll", None)
                        if isinstance(first_poll, threading.Event):
                            first_poll.wait(timeout=2.0)
                        for ev in poll_ready_event:
                            ev.wait(timeout=2.0)
                        time.sleep(0.02)

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def add_data_client(self, *_a: Any, **_kw: Any) -> None:
            return None

        def add_simulated_exec_client(self, *_a: Any, **_kw: Any) -> None:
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

    class _WarmupAndPollAdapter(_FakeAuxPoller):
        def hydrate_warmup_bulk(
            self,
            symbols: Sequence[str],
            *,
            timeframe: str,
            lookback_bars: int,
            required_streams: frozenset[str] = frozenset(),
        ) -> Mapping[str, pl.DataFrame]:
            del timeframe, lookback_bars
            warmup_calls.append(("bulk", frozenset(required_streams)))
            base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
            return {
                sym: pl.DataFrame(
                    {
                        "timestamp": [base + timedelta(minutes=15 * i) for i in range(3)],
                        "open": [100.0, 101.0, 102.0],
                        "high": [102.0, 103.0, 104.0],
                        "low": [99.0, 100.0, 101.0],
                        "close": [101.0, 102.0, 103.0],
                        "volume": [10.0, 11.0, 12.0],
                        "vwap_breadth_pct": [0.40, 0.45, 0.50],
                    }
                )
                for sym in symbols
            }

    active_poller = _WarmupAndPollAdapter(
        "active_poller",
        frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}),
        interval_secs=0.5,
        payload_fn=lambda syms, _req, _idx, _ms: {sym: {"vwap_breadth_pct": 0.88} for sym in syms},
    )
    disjoint_poller = _FakeAuxPoller(
        "disjoint_poller",
        frozenset({"pos_long_entry"}),
        interval_secs=0.5,
    )

    # Case 1: Strategy requires vwap_breadth_pct -> only active_poller is discovered and polled
    strat = (
        nt.Strategy("barbell_like")
        .use(Hyperliquid(hip3=False), active_poller, disjoint_poller)
        .weights(model=_AuxCaptureModel(frozenset({"vwap_breadth_pct"})), every="15m")
    )
    res = nt.paper(
        strat,
        timeframe="15m",
        symbols=("BTC", "ETH"),
        settle_funding=False,
        hydrate_warmup=True,
        warmup_bars=3,
    )
    assert len(captured_actors) == 1
    bridge = cast("_LiveAuxBridgeActor", captured_actors[0])
    assert bridge.subscription_plan.poll_custom_aux is True
    assert bridge.subscription_plan.needs_poller_thread is True
    assert len(bridge.custom_aux_pollers) == 1
    assert bridge.custom_aux_pollers[0].poller is active_poller
    assert bridge.custom_aux_pollers[0].streams == frozenset({"vwap_breadth_pct"})
    assert disjoint_poller.calls == []
    assert warmup_calls == [("bulk", frozenset({"vwap_breadth_pct"}))]
    assert res.warmup_bars_loaded == 6
    # Shutdown drained the poller queue -> LiveResult.last_aux reflects fresh polled value
    assert res.last_aux["BTC"]["vwap_breadth_pct"] == pytest.approx(0.88)
    assert res.last_aux["ETH"]["vwap_breadth_pct"] == pytest.approx(0.88)

    # Case 2: Pure OHLCV strategy -> poll_custom_aux False, zero custom pollers bound
    captured_actors.clear()
    active_poller.calls.clear()
    ohlcv_strat = (
        nt.Strategy("ohlcv_only")
        .use(Hyperliquid(hip3=False), active_poller, disjoint_poller)
        .weights(nt.close * 0.0)
    )
    nt.paper(
        ohlcv_strat,
        timeframe="15m",
        symbol="BTC",
        settle_funding=False,
    )
    assert len(captured_actors) == 1
    bridge_ohlcv = cast("_LiveAuxBridgeActor", captured_actors[0])
    assert bridge_ohlcv.subscription_plan.poll_custom_aux is False
    assert bridge_ohlcv.custom_aux_pollers == ()
    assert active_poller.calls == []
    assert disjoint_poller.calls == []

    # Case 3: Real OxArchive adapter warmup + LiveAuxPollerProtocol discovery (zero network)
    captured_actors.clear()
    ox = OxArchive()
    ox_warmup_seen: list[tuple[str, frozenset[str]]] = []
    ox_poll_seen: list[tuple[tuple[str, ...], frozenset[str]]] = []
    ox_polled = threading.Event()
    poll_ready_event.append(ox_polled)

    def _fake_ox_hydrate(
        symbol: str = "xyz:XYZ100",
        *,
        lookback_minutes: int = 90,
        timeframe: str = "1m",
        required_streams: frozenset[str] = frozenset(),
    ) -> pl.DataFrame:
        del lookback_minutes, timeframe
        ox_warmup_seen.append((symbol, frozenset(required_streams)))
        return pl.DataFrame()

    def _fake_ox_poll(
        symbols: Sequence[str],
        required_streams: frozenset[str],
        *,
        now_ms: int | None = None,
    ) -> Mapping[str, Mapping[str, float]]:
        del now_ms
        ox_poll_seen.append((tuple(symbols), frozenset(required_streams)))
        ox_polled.set()
        return {sym: {"force_cancels": 3.0} for sym in symbols}

    monkeypatch.setattr(ox, "hydrate_warmup", _fake_ox_hydrate)
    monkeypatch.setattr(
        ox,
        "hydrate_warmup_bulk",
        lambda syms, *, timeframe, lookback_bars, required_streams=frozenset(): (
            ox_warmup_seen.extend((s, frozenset(required_streams)) for s in syms) or {}
        ),
    )
    monkeypatch.setattr(ox, "poll_live_aux", _fake_ox_poll)
    ox_strat = (
        nt.Strategy("ox_warmup_check")
        .use(Hyperliquid(hip3=False), ox)
        .weights(model=_AuxCaptureModel(frozenset({"oi", "force_cancels"})), every="15m")
    )
    ox_res = nt.paper(
        ox_strat,
        timeframe="15m",
        symbol="BTC",
        settle_funding=False,
        hydrate_warmup=True,
        warmup_bars=4,
    )
    assert ox_warmup_seen == [("BTC", frozenset({"oi", "force_cancels"}))]
    assert ox_polled.wait(timeout=2.0)
    assert ox_poll_seen
    assert ox_poll_seen[0] == (("BTC",), frozenset({"force_cancels"}))
    assert ox_res.last_aux["BTC"]["force_cancels"] == pytest.approx(3.0)


def test_bridge_auto_infers_plan_from_compiled_strategy_and_populates_live_aux() -> None:
    """Verify real compiled NaughtyStrategy receives custom polled aux before bar evaluation."""
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    model = _AuxCaptureModel(frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"}))
    strat = nt.Strategy("compiled_custom_aux").weights(model=model, every="15m")
    compiled = strat.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="15m",
    )
    poller = _FakeAuxPoller(
        "compiled_poller",
        frozenset({"vwap_breadth_pct", "s2_fuel_up_usd", "extra_unused"}),
        interval_secs=5.0,
        payload_fn=lambda syms, _req, _idx, _ms: {
            sym: {"vwap_breadth_pct": 0.61, "s2_fuel_up_usd": 42_000.0} for sym in syms
        },
    )

    bridge = _SpyBridgeActor()
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="compiled_custom_aux",
        trader_id="COMP-1",
        timeframe="15m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        custom_aux_pollers=(poller,),
    )
    assert bridge.subscription_plan.poll_custom_aux is True
    assert bridge.subscription_plan.needs_poller_thread is True
    assert len(bridge.custom_aux_pollers) == 1
    assert bridge.custom_aux_pollers[0].streams == frozenset({"vwap_breadth_pct", "s2_fuel_up_usd"})

    bridge.on_start()
    try:
        assert poller.first_poll.wait(timeout=2.0)
        time.sleep(0.02)
        bar = SimpleNamespace(
            bar_type=compiled._subscribe_bar_types[0],
            ts_event=1_780_000_000_000_000_000,
            close=SimpleNamespace(as_double=lambda: 91_000.0),
        )
        bridge.on_bar(bar)
    finally:
        bridge.shutdown(reason="done")

    sym_i = compiled._tape.sym_to_idx["BTC"]
    slot_map = compiled._live_aux_by_tf_sym[(None, sym_i)]
    vwap_col = compiled._tape.aux_name_to_col["vwap_breadth_pct"]
    fuel_col = compiled._tape.aux_name_to_col["s2_fuel_up_usd"]
    assert slot_map[vwap_col] == pytest.approx(0.61)
    assert slot_map[fuel_col] == pytest.approx(42_000.0)
