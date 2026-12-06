"""Regression tests for runtime, live, portfolio, and funding P0/P1/P2 hardening."""

from __future__ import annotations

import json
import logging
import os
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

import numpy as np
import pytest
from nautilus_trader.model import InstrumentId
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

import naughty as nt
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.expr import CompilationError, NaughtyError
from naughty.funding import (
    FundingLedgerFSM,
    FundingLedgerPhase,
    floor_hour_ns,
)
from naughty.live import (
    LiveSubscriptionPlan,
    ParityReport,
    StateDirLockError,
    _atomic_write_json,
    _build_live_instrument_map,
    _CoalescingPollBuffer,
    _JsonlEventLogger,
    _LiveAuxBridgeStrategy,
    _PollPayloadKind,
    _PollQueueItem,
)
from naughty.live.parity import _clone_strategy_fresh
from naughty.portfolio import BarSnapshot, CausalBarRollup, PortfolioContext
from naughty.runner import (
    AssetClass,
    BacktestResult,
    BarArraySeries,
    QuantizedOhlcv,
    SweepResult,
    VenueSpec,
    build_synthetic_instrument,
    make_bar_type,
    series_to_nautilus_bars,
    shutdown_sweep_pool,
)
from naughty.runner.data import _series_to_bars_and_quantized
from naughty.strategy import StrategyMode

_HOUR_NS = 3_600 * 1_000_000_000


class _DummyPortfolioModel:
    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, bars, aux

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        del ctx
        return {}

    def save_state(self) -> dict[str, Any]:
        return {}

    def load_state(self, state: Mapping[str, Any]) -> None:
        del state

    def reset(self) -> None:
        return None


class _UncopyablePortfolioModel(_DummyPortfolioModel):
    def __init__(self) -> None:
        self.reset_calls = 0
        self._lock = threading.Lock()

    def __deepcopy__(self, memo: dict[int, Any]) -> _UncopyablePortfolioModel:
        del memo
        raise TypeError("cannot deepcopy unpicklable lock")

    def reset(self) -> None:
        self.reset_calls += 1


def test_coalescing_poll_buffer_bounds_aux_and_ref_bars() -> None:
    buf = _CoalescingPollBuffer(max_ref_bars=3)
    assert not buf.has_pending()
    assert not buf

    for i in range(100):
        buf.put(
            _PollQueueItem(
                kind=_PollPayloadKind.AUX,
                symbol="BTC",
                ts_event=1000 + i,
                aux_values={"oi": float(i)},
            )
        )
    buf.put(
        _PollQueueItem(
            kind=_PollPayloadKind.AUX,
            symbol="BTC",
            ts_event=2000,
            aux_values={"premium": 0.001},
        )
    )
    buf.put(
        _PollQueueItem(
            kind=_PollPayloadKind.AUX,
            symbol="ETH",
            ts_event=1500,
            aux_values={"oi": 42.0},
        )
    )
    for i in range(5):
        buf.put(
            _PollQueueItem(
                kind=_PollPayloadKind.REF_BAR,
                symbol="^VIX",
                ts_event=100 + i,
                close=20.0 + i,
            )
        )

    assert buf.has_pending()
    # 2 coalesced AUX symbols + 3 bounded REF_BAR items
    assert len(buf) == 5

    drained = buf.drain()
    assert not buf.has_pending()
    assert len(buf) == 0

    aux_items = {it.symbol: it for it in drained if it.kind is _PollPayloadKind.AUX}
    assert set(aux_items) == {"BTC", "ETH"}
    assert aux_items["BTC"].ts_event == 2000
    assert aux_items["BTC"].aux_values == {"oi": 99.0, "premium": 0.001}
    assert aux_items["ETH"].aux_values == {"oi": 42.0}

    ref_items = [it for it in drained if it.kind is _PollPayloadKind.REF_BAR]
    assert [it.close for it in ref_items] == [22.0, 23.0, 24.0]


def test_jsonl_event_logger_never_reopens_after_close_and_forwards_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events_path = tmp_path / "events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)
    ev_logger.log("session_start", mode="paper")
    ev_logger.close()
    assert ev_logger.closed is True

    # Must not reopen or append after close()
    ev_logger.log("post_close_event", x=1)
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "session_start"

    # Even with path=None, operational warnings surface via stdlib logging
    noop_logger = _JsonlEventLogger(None)
    with caplog.at_level(logging.WARNING, logger="naughty.live.state"):
        noop_logger.log("poll_warning", source="hyperliquid_ctx", error="timeout")
    assert any("poll_warning" in rec.message for rec in caplog.records)


def test_atomic_write_json_cleans_up_temp_on_failure_and_thread_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "state.json"

    def _boom(_src: str | os.PathLike[str], _dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_json(target, {"ok": True})
    assert list(tmp_path.glob("*.tmp")) == []
    assert not target.exists()

    monkeypatch.undo()
    errors: list[BaseException] = []

    def _writer(idx: int) -> None:
        try:
            for k in range(10):
                _atomic_write_json(target, {"worker": idx, "step": k})
        except BaseException as exc:  # pragma: no cover - assertion target
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert "worker" in loaded and "step" in loaded


def test_state_dir_lock_error_inherits_naughty_and_runtime_error() -> None:
    assert issubclass(StateDirLockError, NaughtyError)
    assert issubclass(StateDirLockError, RuntimeError)


def test_build_live_instrument_map_propagates_universe_api_failure_and_forwards_timeframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hl_std = Hyperliquid(hip3=False)

    def _failing_universe(*, exclude: Any = (), timeout: float = 6.0) -> list[str]:
        del exclude, timeout
        raise RuntimeError("503 service unavailable")

    monkeypatch.setattr(hl_std, "fetch_perp_universe", _failing_universe)

    strat = nt.Strategy("live_pm").use(hl_std).weights(model=_DummyPortfolioModel(), every="1h")
    with pytest.raises(CompilationError, match="Failed to discover Hyperliquid perpetual universe"):
        _build_live_instrument_map(strat, hl_std, None, None, timeframe="1h")

    # Empty universe returned by API must also fail loudly instead of silently trading BTC
    monkeypatch.setattr(hl_std, "fetch_perp_universe", lambda **_: [])
    with pytest.raises(CompilationError, match="returned zero tradeable symbols"):
        _build_live_instrument_map(strat, hl_std, None, None, timeframe="1h")

    # Verify timeframe is forwarded to strategy.inspect(...) rather than hardcoded "1m"
    seen_tfs: list[str] = []

    class _SpyStrategy:
        name = "spy"
        universe_spec = None
        weights_spec = None

        def inspect(self, *, timeframe: str = "1m") -> Any:
            seen_tfs.append(timeframe)
            return SimpleNamespace(
                traded_symbols=("BTC",),
                reference_symbols=(),
                uses_portfolio_model=False,
            )

    _build_live_instrument_map(
        cast("Any", _SpyStrategy()),
        hl_std,
        None,
        None,
        timeframe="4h",
    )
    assert seen_tfs == ["4h"]


def test_bridge_skips_funding_watermark_advance_on_cache_error(tmp_path: Path) -> None:
    class _BrokenCacheBridge(_LiveAuxBridgeStrategy):
        @property
        def cache(self) -> Any:
            class _FailCache:
                def positions_open(self) -> list[Any]:
                    raise RuntimeError("cache unavailable")

            return _FailCache()

    ledger = FundingLedgerFSM(initial_watermark_ns=floor_hour_ns(10 * _HOUR_NS))
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    events_path = tmp_path / "events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)

    bridge = _BrokenCacheBridge(NautilusStrategyConfig())
    bridge.configure(
        compiled_strategy=SimpleNamespace(),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="cache_err",
        trader_id="T-1",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(funding_rates=True),
        funding_ledger=ledger,
    )

    hour_11 = 11 * _HOUR_NS
    fake_bar = SimpleNamespace(
        bar_type=make_bar_type(btc_iid, "1m"),
        ts_event=hour_11,
        close=100.0,
    )
    bridge.on_bar(fake_bar)
    ev_logger.close()

    # Watermark must NOT have advanced to hour_11 because cache read failed
    assert ledger.state.watermark_ns == 10 * _HOUR_NS
    rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert any(r["event"] == "positions_cache_warning" for r in rows)


def test_bridge_shutdown_idempotent_and_partial_on_start_cleans_up_poller(tmp_path: Path) -> None:
    started_event = threading.Event()
    stopped_liq = {"calls": 0}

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
            started_event.set()
            return {"BTC": {"oi": 123.0}}

    class _FailingLiqOx:
        def build_liquidation_stream(self, coins: Any, *, on_status: Any = None) -> Any:
            del coins, on_status

            class _Stream:
                def start(self) -> None:
                    raise RuntimeError("ws bind failed")

                def stop(self) -> None:
                    stopped_liq["calls"] += 1

                def drain(self) -> list[Any]:
                    return []

            return _Stream()

    class _MinimalBridge(_LiveAuxBridgeStrategy):
        @property
        def cache(self) -> Any:
            return SimpleNamespace(instrument=lambda _iid: object())

        def subscribe_funding_rates(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    events_path = tmp_path / "events.jsonl"
    ev_logger = _JsonlEventLogger(events_path)
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bridge = _MinimalBridge(NautilusStrategyConfig())
    bridge.configure(
        compiled_strategy=SimpleNamespace(on_save=lambda: {"k": b"v"}),
        symbol_by_inst_id={btc_iid: "BTC"},
        hl_adapter=_FakeHL(hip3=False, poll_asset_ctx_secs=0.5),
        tradfi_adapters=(),
        event_logger=ev_logger,
        mode="paper",
        strategy_name="partial_start",
        trader_id="T-2",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(
            funding_rates=True,
            poll_asset_ctxs=True,
            liquidations=True,
        ),
        ox_adapter=cast("Any", _FailingLiqOx()),
        strategy_state_path=tmp_path / "strategy_state.json",
    )

    with pytest.raises(RuntimeError, match="ws bind failed"):
        bridge.on_start()

    # Partial on_start failure must stop poller & liq stream without closing logger
    assert bridge._poller_thread is not None
    assert not bridge._poller_thread.is_alive()
    assert stopped_liq["calls"] == 1
    assert not ev_logger.closed

    # Subsequent shutdown() calls are idempotent no-ops
    checkpoints_before = bridge.checkpoints_written
    bridge.shutdown(reason="second_call")
    assert bridge.checkpoints_written == checkpoints_before
    ev_logger.close()


def test_funding_ledger_bounded_records_multiplier_and_strenum() -> None:
    assert FundingLedgerPhase.IDLE == "idle"
    assert isinstance(FundingLedgerPhase.IDLE, str)

    with pytest.raises(ValueError, match="max_records"):
        FundingLedgerFSM(max_records=0)
    with pytest.raises(ValueError, match="max_records"):
        FundingLedgerFSM(max_records=True)

    fsm = FundingLedgerFSM(initial_watermark_ns=0, max_records=4)
    for h in range(1, 11):
        rec = fsm.settle(
            ts_event=h * _HOUR_NS,
            symbol="BTC",
            rate=0.001,
            mark_price=100.0,
            current_qty={"BTC": 2.0},
            multiplier=10.0,
        )
        assert rec is not None
        assert rec.cashflow == pytest.approx(-2.0 * (100.0 * 10.0) * 0.001)

    assert fsm.settlement_seq == 10
    assert len(fsm.records) == 4
    assert [r.seq for r in fsm.records] == [7, 8, 9, 10]
    assert fsm.cumulative_funding == pytest.approx(-20.0)

    inv_fsm = FundingLedgerFSM(initial_watermark_ns=0)
    inv_rec = inv_fsm.settle(
        ts_event=_HOUR_NS,
        symbol="BTCUSD",
        rate=0.001,
        mark_price=50_000.0,
        current_qty={"BTCUSD": 100.0},
        multiplier=100.0,
        is_inverse=True,
    )
    assert inv_rec is not None
    assert inv_rec.cashflow == pytest.approx(-100.0 * (100.0 / 50_000.0) * 0.001)


def test_clone_strategy_fresh_raises_instead_of_silent_aliasing() -> None:
    model = _UncopyablePortfolioModel()
    strat = nt.Strategy("uncopyable").weights(model=model, every="1h")
    with pytest.raises(CompilationError, match="could not be deep-copied"):
        _clone_strategy_fresh(strat)
    assert model.reset_calls == 0


def test_runner_and_portfolio_idioms_and_helpers() -> None:
    assert AssetClass.CRYPTO_PERP == "crypto_perp"
    assert _PollPayloadKind.AUX == "aux"

    series = BarArraySeries(
        ts_event=np.array([60_000_000_000, 120_000_000_000], dtype=np.int64),
        open=np.array([100.0, 101.0], dtype=np.float64),
        high=np.array([102.0, 103.0], dtype=np.float64),
        low=np.array([99.0, 100.0], dtype=np.float64),
        close=np.array([101.0, 102.0], dtype=np.float64),
        volume=np.array([10.0, 20.0], dtype=np.float64),
    )
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=VenueSpec(name="BINANCE", asset_class=AssetClass.CRYPTO_PERP),
        price_precision=2,
    )
    bars_a = series_to_nautilus_bars(series, instrument=inst, timeframe="1m")
    bars_b, q_ohlcv = _series_to_bars_and_quantized(series, instrument=inst, timeframe="1m")
    assert isinstance(q_ohlcv, QuantizedOhlcv)
    assert len(bars_a) == len(bars_b) == 2
    ts_a, _o, _h, _l, c_a, _v, _aux = q_ohlcv
    assert ts_a.tolist() == [60_000_000_000, 120_000_000_000]
    assert c_a.tolist() == [101.0, 102.0]

    r1 = BacktestResult(
        strategy_name="s",
        params={"w": 5},
        timeframe="1m",
        initial_capital=1000.0,
        final_equity=1100.0,
        metrics={"sharpe": 1.2, "max_drawdown": 0.1},
        compiler_diagnostics={"stop_hits": 1},
    )
    r2 = BacktestResult(
        strategy_name="s",
        params={"w": 10},
        timeframe="1m",
        initial_capital=1000.0,
        final_equity=1200.0,
        metrics={"sharpe": 2.5, "max_drawdown": 0.05},
        compiler_diagnostics={"stop_hits": 0},
    )
    sr = SweepResult(template_name="s", results=(r1, r2))
    assert sr.best("sharpe") is r2
    assert sr.best("max_drawdown") is r2
    assert r2.metric_value("net_pnl") == pytest.approx(200.0)

    rollup = CausalBarRollup("1h", base_timeframe="1m")
    rollup.merge_accumulators({"BTC": {"bucket_id": 1, "open": 10.0, "close": 11.0}})
    saved = rollup.save_state()
    assert "BTC" in saved["accumulators"]

    report = ParityReport(
        passed=True,
        mode=StrategyMode.MODE_A,
        compared_bars=10,
        max_abs_diff=0.0,
        mismatches=(),
        batch_trades=2,
        hydrated_trades=2,
        trade_parity_checked=False,
        warmup_trades_skipped=1,
    )
    assert "trade_parity_checked=False" in report.summary()
    shutdown_sweep_pool()
