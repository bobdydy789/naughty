"""Black-box behavioral & differential parity tests for live runtime, ledger, feed, and services.

Covers public interfaces across ``naughty`` and ``naughty.live``:
- Differential 3-way replay & checkpoint parity (``verify_parity``) using Hypothesis + targeted
  cases across Mode A, Mode B stateful ``PortfolioModel``, funding, and liquidation streams.
- Live SQLite WAL ledger (``LiveLedger``, ``LiveLedgerObserver``, ``LiveLedgerReader``) accounting
  conservation, real-engine scale-out parity, WAL concurrency, windowing, CSV export, and
  ``StateDirLock`` / ``strategy_state.json`` recovery invariants.
- Public subscription plans (``build_live_subscription_plan``), ``nt.paper()`` / ``nt.live()`` /
  ``nt.signal_feed()`` lifecycle orchestration, warmup/reload, guards, and TradFi reference bar
  hydration idempotency.
- ``TradeGwSignalFeed`` WebSocket protocol, monotonic replay, bearer auth, slow-client backpressure,
  fanout, and real-engine zero-bar-lag position publishing.
- Systemd ``--user`` service unit generation, secret/injection hardening, ``stop_run`` (including
  real subprocess SIGTERM/SIGKILL), and ANSI/Unicode report table formatting.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import fcntl
import gc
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

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.infrastructure import RedisCacheConfig
from nautilus_trader.live import LiveExecutionEngineConfig
from nautilus_trader.model import BarType, CryptoPerpetual, InstrumentId
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import naughty as nt
from conftest import HOUR_NS, T0_NS, make_bar_df, make_bars_from_closes, run_engine
from naughty.expr import close
from naughty.live import (
    LEDGER_FILENAME,
    RUN_MANIFEST_FILENAME,
    CommandResult,
    LiveLedgerObserver,
    LiveSubscriptionPlan,
    ServiceError,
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
from naughty.runner import build_synthetic_instrument, resolve_venue_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from naughty.portfolio import BarSnapshot, PortfolioContext

type _ParityStream = tuple[list[float], list[float], list[float], int, int]
type _LedgerScenario = tuple[
    float,
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float, float]],
    list[tuple[str, float, float, float]],
]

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


def _hl_btc_perp(*, fees: nt.Fees | None = None) -> CryptoPerpetual:
    vspec = resolve_venue_spec("HYPERLIQUID_PERP", fees=fees)
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID"),
        venue_spec=vspec,
        price_precision=2,
    )
    assert isinstance(inst, CryptoPerpetual)
    return inst


def _start_session(
    ledger: nt.LiveLedger,
    run_name: str,
    capital: float,
    started_at_ns: int,
    symbols: tuple[str, ...] = ("BTC",),
    timeframe: str = "1h",
    strategy_name: str = "demo",
) -> None:
    ledger.record_session_start(
        run_name=run_name,
        mode="paper",
        strategy_name=strategy_name,
        trader_id="NAUGHTY-PAPER",
        timeframe=timeframe,
        environment="mainnet",
        symbols=symbols,
        initial_capital=capital,
        started_at_ns=started_at_ns,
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


def _upsert_open(
    ledger: nt.LiveLedger,
    pid: str,
    sym: str,
    sqty: float,
    px: float,
    rpnl: float,
    comm: float,
    ts_o: int,
    ts_u: int,
) -> None:
    ledger.upsert_position(
        position_id=pid,
        instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
        symbol=sym,
        side="LONG" if sqty >= 0 else "SHORT",
        qty=abs(sqty),
        signed_qty=sqty,
        avg_px_open=px,
        mark_px=px,
        realized_pnl=rpnl,
        commission=comm,
        ts_opened=ts_o,
        ts_updated=ts_u,
    )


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
        for s in ctx.symbols:
            c, e = ctx.close.get(s, math.nan), self.ema.get(s, math.nan)
            out[s] = (
                max(-0.5, min(0.5, (c - e) / e * 10.0)) if (math.isfinite(c) and e > 0) else 0.0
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
        self.bars_seen, self.last_ts = int(state.get("bars_seen", 0)), int(state.get("last_ts", -1))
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


def _decode_import_token(token: str) -> dict[str, Any]:
    assert token.startswith("naughty-import:v1:")
    encoded = token.removeprefix("naughty-import:v1:")
    return cast("dict[str, Any]", json.loads(base64.urlsafe_b64decode(encoded + "===")))


async def _recv_json(ws: Any) -> dict[str, Any]:
    async with asyncio.timeout(5.0):
        return cast("dict[str, Any]", json.loads(await ws.recv()))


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
    for r in _fin(-0.04, 0.04):
        px = max(10.0, px * (1.0 + r))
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
    assert isinstance(report, nt.ParityReport) and report.passed is True, report.summary()
    assert report.mode is nt.StrategyMode.MODE_A
    assert report.compared_bars == len(closes) - warmup_bars
    assert report.max_abs_diff <= 1e-9 and report.mismatches == ()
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
    assert report.mode is nt.StrategyMode.MODE_B
    assert report.compared_bars == len(closes) - warmup_bars
    assert report.max_abs_diff <= 1e-9 and report.mismatches == ()


def test_verify_parity_detects_broken_checkpoint_and_validates_inputs() -> None:
    rng, t = np.random.default_rng(21), np.arange(44, dtype=np.float64)
    btc_px = (50_000.0 + np.sin(t * 0.45) * 400.0 + rng.normal(0.0, 20.0, 44)).tolist()
    eth_px = (3_000.0 + np.cos(t * 0.45) * 30.0 + rng.normal(0.0, 2.0, 44)).tolist()
    data = {"BTC": _make_hourly_df(btc_px), "ETH": _make_hourly_df(eth_px)}

    broken = nt.Strategy("broken_ckpt").weights(
        model=_StatefulMomentumModel(alpha=0.3, broken_save=True)
    )
    report = nt.verify_parity(broken, data=data, timeframe="1h", warmup_bars=10, restart_bar=26)
    assert report.passed is False and any(m.startswith("checkpoint ") for m in report.mismatches)
    assert report.max_abs_diff > 1e-6 and "FAILED" in report.summary()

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
    f = lambda lo, hi: st.floats(min_value=lo, max_value=hi, allow_nan=False)  # noqa: E731
    px = f(10.0, 5_000.0)
    closed = draw(
        st.lists(
            st.tuples(st.sampled_from(("BTC", "ETH", "SOL")), f(0.1, 5.0), px, px, f(0.0, 25.0)),
            max_size=6,
        )
    )
    open_syms = draw(
        st.lists(st.sampled_from(("BTC", "ETH", "SOL", "ARB")), max_size=3, unique=True)
    )
    opened = [
        (
            s,
            draw(st.sampled_from((-1.0, 1.0))) * draw(f(0.1, 5.0)),
            draw(px),
            draw(px),
            draw(f(-50.0, 50.0)),
        )
        for s in open_syms
    ]
    fundings = draw(
        st.lists(
            st.tuples(st.sampled_from(("BTC", "ETH")), f(-0.002, 0.002), f(-5.0, 5.0), px),
            max_size=5,
        )
    )
    return draw(f(1_000.0, 100_000.0)), closed, opened, fundings


@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(scenario=_ledger_scenario())
def test_ledger_accounting_conservation_and_idempotency_property(
    tmp_path: Path, scenario: _LedgerScenario
) -> None:
    """Ledger summaries conserve PnL, MTM, funding, fees, and idempotency across arbitrary flows."""
    capital, closed, opened, fundings = scenario
    db_path = tmp_path / f"ledger_{time.time_ns()}.db"
    t0 = 1_750_000_000 * _NS_PER_SEC
    exp_closed = exp_fees = exp_funding = exp_open_rpnl = exp_open_upnl = 0.0

    with nt.LiveLedger(db_path) as ledger:
        _start_session(
            ledger, "prop-ledger", capital, t0, ("BTC", "ETH", "SOL", "ARB"), strategy_name="prop"
        )
        for idx, (sym, qty, entry_px, exit_px, comm) in enumerate(closed):
            ts_o, ts_c = t0 + (idx * 2 + 1) * _NS_PER_HOUR, t0 + (idx * 2 + 2) * _NS_PER_HOUR
            realized, iid = qty * (exit_px - entry_px) - comm, f"{sym}-USD-PERP.HYPERLIQUID"
            fill_kw: dict[str, Any] = {
                "event_id": f"fill-{idx}",
                "trade_id": f"tr-{idx}",
                "client_order_id": f"c-{idx}",
                "venue_order_id": f"v-{idx}",
                "position_id": f"P-{idx}",
                "instrument_id": iid,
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
            assert ledger.record_fill(**fill_kw) is True and ledger.record_fill(**fill_kw) is False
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
            ts_o = t0 + (20 + idx) * _NS_PER_HOUR
            _upsert_open(ledger, f"OPEN-{sym}", sym, sqty, entry_px, open_rpnl, 0.0, ts_o, ts_o)
            marks[sym] = mark_val
            exp_open_rpnl += open_rpnl
            exp_open_upnl += sqty * (mark_val - entry_px)

        if marks:
            assert ledger.update_mark_prices(marks, ts_updated=t0 + 40 * _NS_PER_HOUR) == len(marks)

        for idx, (sym, rate, sqty, mpx) in enumerate(fundings, start=1):
            cf = -sqty * mpx * rate
            rec = nt.FundingSettlementRecord(
                idx, t0 + idx * _NS_PER_HOUR, sym, rate, sqty, mpx, cf, False
            )
            ledger.record_funding(rec)
            ledger.record_funding(rec)
            exp_funding += cf

        exp_net = exp_closed + exp_open_rpnl + exp_open_upnl + exp_funding
        ledger.record_equity_snapshot(ts_event=t0 + 50 * _NS_PER_HOUR, equity=capital + exp_net)

    with nt.LiveLedgerReader(db_path) as rdr:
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
    prices = [100.0] * 5 + [110.0] * 3 + [120.0] * 3 + [130.0] * 3 + [100.0] * 4 + [115.0] * 3
    prices += [95.0] * 3
    strat = (
        nt.Strategy("ledger_parity")
        .long(enter=close >= 110.0, exit=close <= 105.0)
        .size(qty=2.0)
        .scale_out(fraction=0.5, target=nt.PriceRule.from_kwargs(at=120.0))
    )
    inst = _hl_btc_perp(fees=nt.Fees(maker=-0.0001, taker=0.001))
    bars = make_bars_from_closes(inst, prices, start_ns=T0_NS, step_ns=HOUR_NS, volume=250.0)
    compiled = strat.compile(instruments={"BTC": str(inst.id)}, timeframe="1h")

    db_path = tmp_path / LEDGER_FILENAME
    with nt.LiveLedger(db_path) as ledger:
        _start_session(ledger, "parity", 10_000.0, T0_NS, strategy_name=strat.name)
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
    with nt.LiveLedgerReader(db_path) as rdr:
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


def test_ledger_wal_concurrency_window_baseline_and_csv_export(tmp_path: Path) -> None:
    """WAL concurrent readers, trailing window pre-window baseline, and 5-table CSV export."""
    db_path = tmp_path / LEDGER_FILENAME
    t0 = 1_700_000_000 * _NS_PER_SEC

    with nt.LiveLedger(db_path) as writer:
        with sqlite3.connect(str(db_path)) as conn:
            assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 1

        _start_session(writer, "wal-win", 80_000.0, t0, ("BTC", "ETH"))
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
                with nt.LiveLedger.open_readonly(db_path) as rdr:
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

        writer.record_equity_snapshot(ts_event=t0 + 10 * _NS_PER_HOUR, equity=100_000.0)
        writer.record_equity_snapshot(ts_event=t0 + 26 * _NS_PER_HOUR, equity=90_000.0)
        _upsert_open(
            writer,
            "OLD",
            "BTC",
            1.0,
            50_000.0,
            -50.0,
            50.0,
            t0 + 5 * _NS_PER_HOUR,
            t0 + 26 * _NS_PER_HOUR,
        )
        _upsert_open(
            writer,
            "NEW",
            "ETH",
            1.0,
            3_000.0,
            -10.0,
            10.0,
            t0 + 25 * _NS_PER_HOUR,
            t0 + 26 * _NS_PER_HOUR,
        )
        writer.record_session_stop(stopped_at_ns=t0 + 36 * _NS_PER_HOUR)

    with nt.LiveLedgerReader(db_path) as rdr:
        win = rdr.query_report(duration_ns=24 * _NS_PER_HOUR)
        assert win.summary.max_drawdown == pytest.approx(0.10)
        assert win.summary.realized_pnl == pytest.approx(-10.0)
        assert win.summary.realized_pnl_pct == pytest.approx(-10.0 / 100_000.0)

        empty_win = rdr.query_report(duration_ns=2 * _NS_PER_HOUR)
        assert empty_win.equity_snapshots == ()
        assert empty_win.summary.equity == pytest.approx(90_000.0)

        exported = rdr.export_csv(tmp_path / "csv_out", duration_ns=24 * _NS_PER_HOUR)
        assert set(exported) == {"summary", "positions", "trades", "fills", "equity"}
        assert all(p.is_file() for p in exported.values())
        with exported["positions"].open(encoding="utf-8") as fh:
            assert len(list(csv.DictReader(fh))) == 2


def test_state_dir_lock_and_strategy_state_recovery_roundtrip(tmp_path: Path) -> None:
    """Exclusive .lock blocks re-entry/subprocesses; strategy+funding state saves atomically."""
    state_dir = tmp_path / "locked_state"
    with nt.StateDirLock(state_dir) as lock1:
        assert (state_dir / ".lock").is_file()
        with pytest.raises(nt.StateDirLockError, match="already held"):
            lock1.acquire()
        with pytest.raises(nt.StateDirLockError, match="locked by another process"):
            nt.StateDirLock(state_dir).acquire()

        probe_code = (
            "import sys; from naughty.live import StateDirLock, StateDirLockError\n"
            f"try:\n    StateDirLock({str(state_dir)!r}).acquire(); sys.exit(2)\n"
            "except StateDirLockError:\n    sys.exit(0)\n"
        )
        probe = subprocess.run(
            [sys.executable, "-c", probe_code], capture_output=True, text=True, check=False
        )
        assert probe.returncode == 0, f"stderr={probe.stderr!r}"

    with nt.StateDirLock(state_dir):
        pass

    def _compile_model(model: _CountingPortfolioModel) -> nt.NaughtyStrategy:
        return (
            nt.Strategy("persist_test")
            .weights(model=model, every="1h")
            .compile(instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h")
        )

    model_a = _CountingPortfolioModel({"BTC": 0.4})
    compiled_a = _compile_model(model_a)
    wdf = _make_hourly_df([100.0, 101.0, 102.0, 103.0, 104.0], funding_rates=[0.0001] * 5)
    compiled_a.naughty_hydrate_warmup_frames({"BTC": wdf}, base_timeframe="1h")
    assert model_a.bars_seen == 5

    t06 = 1_735_689_600_000_000_000
    ledger_a = nt.FundingLedgerFSM(initial_watermark_ns=t06 - HOUR_NS)
    ledger_a.record_rebalance_cutoff(t06, {"BTC": 1.5})

    state_file = tmp_path / "strategy_state.json"
    save_strategy_state(state_file, compiled_a, ledger_a)
    assert state_file.is_file() and list(tmp_path.glob("*.tmp*")) == []

    loaded_bytes, loaded_ledger = load_strategy_state(state_file)
    assert loaded_bytes is not None and loaded_ledger is not None
    assert loaded_ledger.state == ledger_a.state
    assert loaded_ledger.phase is nt.FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    model_b = _CountingPortfolioModel({"BTC": 0.0})
    _compile_model(model_b).on_load(loaded_bytes)
    assert model_b.bars_seen == 5 and model_b.last_ts == model_a.last_ts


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
    assert f_only.funding_rates and not (
        f_only.quotes or f_only.trades or f_only.asset_ctxs_ws or f_only.needs_poller_thread
    )
    oi_p = plan(frozenset({"oi"}), settle_funding=False)
    assert oi_p.asset_ctxs_ws and not oi_p.poll_asset_ctxs and not oi_p.needs_poller_thread
    prem_p = plan(frozenset({"premium"}), settle_funding=False)
    assert prem_p.asset_ctxs_ws and prem_p.mark_prices and prem_p.index_prices
    tick_p = plan(frozenset(), min_resolution="tick", settle_funding=False)
    assert tick_p.quotes and tick_p.trades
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
    assert cust_on.poll_custom_aux and cust_on.needs_poller_thread
    assert not cust_off.poll_custom_aux and not cust_off.needs_poller_thread
    sub = plan(frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=False)
    sub_htf = plan(frozenset({"buy_vol"}), settle_funding=False, timeframe="15s", has_htf_bars=True)
    assert sub.synthesize_sub_minute_bars and not sub.trades
    assert sub_htf.synthesize_sub_minute_bars and sub_htf.trades


def test_paper_and_live_lifecycle_warmup_reload_hooks_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nt.paper() and nt.live() cover warmup, reload, locks, hooks, universe, and safety gates."""

    class _FakeBulkWarmupAdapter:
        name = "fake_archive"

        def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
            self.frames = frames

        def capabilities(self) -> nt.AdapterCapabilities:
            return nt.AdapterCapabilities(
                name=self.name,
                provides_ohlcv=True,
                provides_streams=frozenset({"funding"}),
                tradeable=True,
                symbols=frozenset(self.frames),
            )

        def can_provide_symbol(self, symbol: str) -> bool:
            return symbol in self.frames

        def load_backtest(self, *_a: Any, **_kw: Any) -> nt.AdapterDataBundle | None:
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
    assert isinstance(archive, nt.WarmupAdapterProtocol)

    btc_bt = BarType.from_str("BTC-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
    eth_bt = BarType.from_str("ETH-USD-PERP.HYPERLIQUID-1-HOUR-LAST-EXTERNAL")
    captured_steps: list[tuple[int, dict[str, float]]] = []
    node_running, stop_ev = threading.Event(), threading.Event()

    def _drive_bars(actors: list[Any], _strats: list[Any], stop_flag: threading.Event) -> None:
        node_running.set()
        for step_h, btc_px, eth_px in ((10, 60_000.0, 3_000.0), (11, 60_500.0, 3_050.0)):
            ts = T0_NS + step_h * HOUR_NS
            actors[0].on_bar(SimpleNamespace(bar_type=btc_bt, ts_event=ts, close=btc_px))
            actors[0].on_bar(SimpleNamespace(bar_type=eth_bt, ts_event=ts, close=eth_px))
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
    assert (state_dir / "strategy_state.json").is_file() and (state_dir / "state.json").is_file()
    with nt.LiveLedgerReader(state_dir / LEDGER_FILENAME) as rdr:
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
        .use(nt.Hyperliquid(hip3=False), archive)
        .weights(model=model2, every="6h")
    )
    nt.paper(strat2, timeframe="1h", state_dir=state_dir, hydrate_warmup=True, warmup_bars=6)
    assert model2.bars_seen == 6

    # Locked state_dir rejects concurrent writer WITHOUT clobbering run.json
    locked_dir = tmp_path / "locked_run"
    with nt.StateDirLock(locked_dir):
        _mark_started(locked_dir, "active-owner", 424242, target="owner.py")
        with pytest.raises(nt.StateDirLockError):
            nt.paper(
                strat2, timeframe="1m", symbol="BTC", state_dir=locked_dir, run_name="intruder"
            )
        preserved = load_run_manifest(locked_dir)
        assert preserved is not None and (preserved.name, preserved.pid) == ("active-owner", 424242)

    # nt.live() requires confirm_live=True and forwards LiveNodeBuilder knobs
    with pytest.raises(RuntimeError, match="confirm_live=True"):
        nt.live(strat2, timeframe="1m", symbol="BTC")

    live_log: list[tuple[str, Any]] = []
    _patch_live_node(monkeypatch, builder_log=live_log)
    live_dir = tmp_path / "live_knobs"
    pure_hl = nt.Strategy("pure_hl").use(nt.Hyperliquid(hip3=False)).weights(close * 0.0)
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
    assert live_res.mode == "live" and live_res.warmup_bars_loaded == 0
    assert "warmup_native_request_bars" in [
        json.loads(line)["event"]
        for line in (live_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    call_names = [name for name, _ in live_log]
    assert call_names.index("with_exec_engine_config") < call_names.index("with_reconciliation")
    assert "with_cache_database_factory" in call_names

    # Parameter validation & unsupported auxiliary sub-minute timeframe guards
    for val in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="max_seconds"):
            nt.paper(pure_hl, timeframe="1m", symbol="BTC", max_seconds=cast("Any", val))
    for val in (0, -5, True):
        with pytest.raises(ValueError, match="timeout_connection_secs"):
            nt.paper(
                pure_hl, timeframe="1m", symbol="BTC", timeout_connection_secs=cast("Any", val)
            )
    for val in (-1, True):
        with pytest.raises(ValueError, match="reconciliation_lookback_mins"):
            nt.live(
                pure_hl,
                timeframe="1m",
                symbol="BTC",
                confirm_live=True,
                reconciliation_lookback_mins=cast("Any", val),
            )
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

    excl_res = nt.paper(
        nt.Strategy("excl_live")
        .use(_StaticUniverseHL(("BTC", "ETH", "PAXG", "PURR", "USDC", "SOL")))
        .universe(exclude=("PURR",))
        .weights(model=_ExcludedModel(), every="6h"),
        timeframe="1h",
    )
    assert excl_res.traded_symbols == ("BTC", "ETH", "SOL") and excl_res.reference_symbols == ()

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


def test_tradfi_reference_bar_hydration_and_idempotency() -> None:
    """Cross-venue TradFi reference bars hydrate cleanly and deduplicate repeated timestamps."""
    vix_ratio, nq_ema_1h = close["^VIX"] / close["^VXN"], close["NQ=F"].ema(5).tf("1h")
    insts = {
        "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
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
        assert capsys.readouterr().out.strip() == token
        decoded = _decode_import_token(token)
        assert decoded["version"] == 1 and "sup3r-secret" not in json.dumps(decoded)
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
    assert msg["symbol"] == "BTCUSDT" and msg["reference_price"] == 50_000.5
    assert msg["target_value"] == 0.0 and math.copysign(1.0, msg["target_value"]) == 1.0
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
    assert clean.published_count == 0 and clean.latest() == {}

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
async def test_signal_feed_ws_replay_concurrency_auth_backpressure_and_fanout() -> None:
    """WS feed enforces monotonic replay, concurrent safety, bearer auth, and bounded queues."""
    # 1. Monotonic snapshot replay + live updates + reconnect ordering
    with nt.TradeGwSignalFeed(strategy="btc_eth", port=0, account="hl-main", announce=False) as f:
        f.publish("BTC", 0.5, reference_price=100.0, ts_ns=1_000_000_000)
        f.publish("ETH", -1.0, reference_price=20.0, ts_ns=2_000_000_000)
        f.publish("BTC", -0.25, reference_price=105.0, ts_ns=3_000_000_000)
        async with connect(f.url, open_timeout=5) as ws1:
            hello = await _recv_json(ws1)
            assert hello["type"] == "hello" and hello["symbols"] == ["BTC", "ETH"]
            s1, s2 = await _recv_json(ws1), await _recv_json(ws1)
            assert [(s1["symbol"], s1["source_seq"]), (s2["symbol"], s2["source_seq"])] == [
                ("ETH", 2),
                ("BTC", 3),
            ]
            f.publish("ETH", 0.75, ts_ns=4_000_000_000)
            upd = await _recv_json(ws1)
            assert (upd["symbol"], upd["source_seq"], upd["target_value"]) == ("ETH", 4, 0.75)
        async with connect(f.url, open_timeout=5) as ws2:
            await _recv_json(ws2)
            r1, r2 = await _recv_json(ws2), await _recv_json(ws2)
            assert [(r1["symbol"], r1["source_seq"]), (r2["symbol"], r2["source_seq"])] == [
                ("BTC", 3),
                ("ETH", 4),
            ]

    # 2. Concurrent connect + publish never duplicates or regresses source_seq
    with nt.TradeGwSignalFeed(strategy="concurrent", port=0, announce=False) as cfeed:
        total, gate = 25, threading.Event()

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

    # 4. Bounded queue drops oldest for slow client without stalling or losing latest frame
    with nt.TradeGwSignalFeed(port=0, max_queue=2, announce=False) as qfeed:
        async with connect(qfeed.url, open_timeout=5) as ws1:
            await _recv_json(ws1)
            for idx in range(1, 301):
                qfeed.publish("BTC", float(idx), ts_ns=idx)
            got: list[int] = []
            while not got or got[-1] < 300:
                got.append(int((await _recv_json(ws1))["source_seq"]))
            assert got == sorted(got) and len(got) == len(set(got)) and len(got) < 300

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
            await _wait_for(lambda: ffeed.client_count == 1)
            await asyncio.to_thread(ffeed.stop)
            assert not ffeed.is_running and ffeed.client_count == 0
            with pytest.raises(ConnectionClosed):
                await _recv_json(ws2)


def test_signal_feed_zero_bar_lag_and_paper_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    """nt.paper() wires zero-bar-lag position callbacks on a real engine and respects ownership."""
    inst = _hl_btc_perp()
    bars = make_bars_from_closes(
        inst, [100.0, 110.0, 120.0, 90.0], start_ns=T0_NS, step_ns=HOUR_NS, volume=10_000.0
    )
    weight = nt.when(close >= 120.0, 0.5).otherwise(nt.when(close >= 110.0, 0.2).otherwise(0.0))
    feed = _RecordingFeed()

    def _run_real(_a: list[Any], strategies: list[Any], _f: threading.Event) -> None:
        run_engine(
            strategies[0],
            instruments=[inst],
            bars=bars,
            capital=100_000.0,
            base_currency_code="USDC",
        )

    _patch_live_node(monkeypatch, on_run=_run_real)
    res = nt.paper(
        nt.Strategy("zero_lag").weights(weight, every="1h"),
        timeframe="1h",
        instruments={"BTC": str(inst.id)},
        signal_feed=feed,
    )
    assert res.signal_feed_url == feed.url
    assert not feed.is_running and (feed.started, feed.stopped) == (1, 1) and len(feed.calls) == 3

    (t_open, p_open, ts_open), (t_chg, p_chg, ts_chg), (t_close, _, ts_close) = feed.calls
    assert ts_open == T0_NS + 2 * HOUR_NS and t_open["BTC"] > 0.0 and p_open == {"BTC": 110.0}
    assert (
        ts_chg == T0_NS + 3 * HOUR_NS and t_chg["BTC"] > t_open["BTC"] and p_chg == {"BTC": 120.0}
    )
    assert ts_close == T0_NS + 4 * HOUR_NS and t_close["BTC"] == 0.0
    assert math.copysign(1.0, t_close["BTC"]) == 1.0

    # Paper ownership: non-qty rejected, caller-started stays running, auto-started stops on error
    strat, insts = nt.Strategy("sf_own").weights(close * 0.0), {"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    for bad_mode in ("equity_pct", "notional_usd"):
        bad_feed = nt.TradeGwSignalFeed(port=0, target_mode=cast("Any", bad_mode), announce=False)
        with pytest.raises(ValueError, match="target_mode"):
            nt.paper(strat, instruments=insts, signal_feed=bad_feed)

    _patch_live_node(monkeypatch)
    caller_feed = _RecordingFeed()
    caller_feed.start()
    nt.paper(strat, instruments=insts, signal_feed=caller_feed)
    assert caller_feed.is_running and (caller_feed.started, caller_feed.stopped) == (1, 0)

    def _boom(_a: list[Any], _s: list[Any], _f: threading.Event) -> None:
        raise RuntimeError("node boom")

    _patch_live_node(monkeypatch, on_run=_boom)
    auto_feed = _RecordingFeed()
    with pytest.raises(RuntimeError, match="node boom"):
        nt.paper(strat, instruments=insts, signal_feed=auto_feed)
    assert not auto_feed.is_running and (auto_feed.started, auto_feed.stopped) == (1, 1)

    _patch_live_node(monkeypatch)
    sf_res = nt.signal_feed(strat, port=0, announce=False, instruments=insts, timeframe="1h")
    assert sf_res.signal_feed_url is not None and sf_res.signal_feed_url.startswith("ws://")


# ---------------------------------------------------------------------------
# 5. Service Lifecycle, Stop Safety & Report Table Renderer
# ---------------------------------------------------------------------------


def test_service_paths_status_escaping_and_stop_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service helpers enforce error hierarchy, slugs, escaping, secret refusal, and stop safety."""
    assert issubclass(nt.StateDirLockError, nt.NaughtyError)
    assert issubclass(nt.StateDirLockError, RuntimeError)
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
    assert inspect_run_status(empty).status is nt.RunStatus.UNKNOWN
    _mark_started(stale, "stale", os.getpid())
    assert inspect_run_status(stale).status is nt.RunStatus.STALE
    stale_res = stop_run(stale)
    assert stale_res.stopped_via == "already_stopped" and stale_res.status is nt.RunStatus.STOPPED

    exec_start = build_service_exec_start(
        mode="paper",
        target="/tmp/dir$var/strat%1.py",
        state_dir=tmp_path / "run$1",
        name="bot-1",
        params=["tag=$HOME"],
        python_executable="/usr/bin/python3",
    )
    assert "$$var" in exec_start and "%%1.py" in exec_start and "tag=$$HOME" in exec_start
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
    _mark_started(corrupt_dir, "corrupt", os.getpid())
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
        (
            "proc-force",
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\nwith StateDirLock(sys.argv[1]):\n"
            "    print('LOCKED', flush=True)\n    time.sleep(30)\n",
            {"timeout": 0.3, "force": True},
            "sigkill",
        ),
    ],
)
def test_stop_real_subprocess_sigterm_and_force_sigkill(
    tmp_path: Path, name: str, body: str, stop_kwargs: dict[str, Any], expected_via: str
) -> None:
    """stop_run stops locked subprocess via SIGTERM and escalates to SIGKILL with force=True."""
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
        assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
        _mark_started(state_dir, name, proc.pid)
        assert inspect_run_status(state_dir).status is nt.RunStatus.RUNNING
        assert stop_run(state_dir, **stop_kwargs).stopped_via == expected_via
        proc.wait(timeout=5.0)
        time.sleep(0.05)
        assert inspect_run_status(state_dir).status is nt.RunStatus.STOPPED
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
    assert "┌" in tbl_u and "│" in tbl_u and strip_ansi(green_val) == "+$1,234.56"
    assert len({display_width(line) for line in tbl_u.splitlines()}) == 1

    tbl_a = render_table(("Symbol", "Net PnL"), [("BTC", "+$10.00")], unicode=False, color=False)
    assert "┌" not in tbl_a and "+" in tbl_a and "|" in tbl_a
    assert (
        supports_unicode(_stream("utf-8")) is True and supports_unicode(_stream("ascii")) is False
    )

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
    with nt.LiveLedger.for_state_dir(state_dir) as ledger:
        _start_session(ledger, "rep-run", 10_000.0, T0_NS, timeframe="1m")
        ledger.record_session_stop(stopped_at_ns=T0_NS + HOUR_NS)
    _mark_started(state_dir, "rep-run", None)
    mark_manifest_stopped(state_dir)
    ascii_text = format_run_report(build_run_report(state_dir), unicode=False, color=False)
    assert (
        "┌" not in ascii_text
        and "+" in ascii_text
        and (state_dir / RUN_MANIFEST_FILENAME).is_file()
    )
