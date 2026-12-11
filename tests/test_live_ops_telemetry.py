"""Tests for live ops telemetry, schema v3 TCA/SQL, sinks, Mode B, halt/resume, and OpsServer."""

import gc
import json
import os
import sqlite3
import time
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from nautilus_trader.common import TimeEvent
from nautilus_trader.core import UUID4
from nautilus_trader.model import ClientOrderId

import naughty as nt
from naughty.cli import main as cli_main
from naughty.compiler import compile_strategy
from naughty.compiler.persistence import compute_plan_fingerprint
from naughty.compiler.rebalancer import RebalancePhase
from naughty.compiler.strategy import _RunPhase
from naughty.funding import FundingSettlementRecord
from naughty.live.feed import TradeGwSignalFeed
from naughty.live.ledger import (
    LEDGER_FILENAME,
    LEDGER_SCHEMA_VERSION,
    LiveLedger,
    LiveLedgerReader,
    ledger_schema_prompt,
)
from naughty.live.ops import OpsServer, OpsServerConfig
from naughty.live.service import (
    RunManifest,
    ServiceError,
    build_service_exec_start,
    halt_run,
    inspect_run_status,
    render_systemd_unit,
    resume_run,
    save_run_manifest,
)
from naughty.live.sinks import (
    DiscordSink,
    EventBus,
    EventSeverity,
    LiveEvent,
    TelegramSink,
    WebhookSink,
    infer_event_severity,
    make_live_event,
    webhook_sink_from_env,
)
from naughty.live.state import (
    StateDirLock,
    _JsonlEventLogger,
    consume_halt_request,
    consume_resume_request,
    read_strategy_halt_status,
)
from naughty.live.state import (
    save_strategy_state as save_state_envelope,
)
from test_live_venues_dynamic_mode_b import _SimHarness

if TYPE_CHECKING:
    from pathlib import Path

_NS_PER_SEC = 1_000_000_000


class _RecordingSink:
    """In-memory EventSinkProtocol collector for tests."""

    def __init__(self) -> None:
        self.events: list[LiveEvent] = []
        self.closed = False

    def emit(self, event: LiveEvent) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


def _seed_v3_ledger(
    db_path: Path,
    *,
    run_name: str = "alpha-live",
    mode: str = "live",
    environment: str = "mainnet",
    positions: list[tuple[str, float, float, float]] | None = None,
    events: list[LiveEvent] | None = None,
) -> None:
    """Populate a schema-v3 ledger with realistic fills, trades, funding, positions, and events."""
    t0 = 1_700_000_000 * _NS_PER_SEC
    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name=run_name,
            mode=mode,
            strategy_name=run_name,
            trader_id="TRADER-001",
            timeframe="1h",
            environment=environment,
            symbols=("BTC", "ETH"),
            initial_capital=100_000.0,
            quote_currency="USDC",
            started_at_ns=t0,
        )
        # BUY fill with +5 bps adverse slippage (decision=100.0, fill=100.05)
        ledger.record_fill(
            event_id="ev-f1",
            trade_id="tr-1",
            client_order_id="O-1",
            venue_order_id="V-1",
            position_id="P-1",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="BUY",
            order_type="MARKET",
            liquidity_side="TAKER",
            qty=1.0,
            price=100.05,
            commission=0.05,
            commission_currency="USDC",
            ts_event=t0 + 250_000_000,  # 250 ms latency
            decision_px=100.0,
            ts_submitted=t0,
            reduce_only=False,
            order_context="entry",
        )
        # SELL resting stop fill with +10 bps adverse slippage (trigger=95.0, fill=94.905)
        ledger.record_fill(
            event_id="ev-f2",
            trade_id="tr-2",
            client_order_id="O-2",
            venue_order_id="V-2",
            position_id="P-1",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="SELL",
            order_type="STOP_MARKET",
            liquidity_side="TAKER",
            qty=1.0,
            price=94.905,
            commission=0.05,
            commission_currency="USDC",
            ts_event=t0 + 600_000_000,  # 100 ms latency
            decision_px=95.0,
            ts_submitted=t0 + 500_000_000,
            reduce_only=True,
            order_context="stop",
        )
        ledger.close_position(
            position_id="P-1",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="LONG",
            qty=1.0,
            avg_px_open=100.05,
            avg_px_close=94.905,
            realized_pnl=-5.245,  # already net of commissions
            commission=0.10,
            ts_opened=t0 + 250_000_000,
            ts_closed=t0 + 600_000_000,
        )
        ledger.record_funding(
            FundingSettlementRecord(
                seq=1,
                ts_event=t0 + 3_600 * _NS_PER_SEC,
                symbol="BTC",
                rate=0.0001,
                signed_qty=1.0,
                mark_price=100.0,
                cashflow=1.50,
                attributed_via_snapshot=False,
            )
        )
        ledger.record_equity_snapshot(
            ts_event=t0 + 3_600 * _NS_PER_SEC,
            equity=99_996.255,
            cash_balance=99_996.255,
            unrealized_pnl=0.0,
            realized_pnl=-5.245,
            funding_pnl=1.50,
            open_positions=len(positions or ()),
        )
        for idx, (sym, signed_qty, mark_px, _upnl) in enumerate(positions or (), start=1):
            ledger.upsert_position(
                position_id=f"POS-{idx}",
                instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
                symbol=sym,
                side="LONG" if signed_qty > 0 else "SHORT",
                qty=abs(signed_qty),
                signed_qty=signed_qty,
                multiplier=1.0,
                avg_px_open=mark_px,
                mark_px=mark_px,
                realized_pnl=0.0,
                commission=0.0,
                ts_opened=t0,
                ts_updated=t0 + 3_600 * _NS_PER_SEC,
            )
        for ev in events or ():
            ledger.record_event(ev)


def _seed_managed_run(
    runs_dir: Path,
    name: str,
    *,
    mode: str = "live",
    environment: str = "mainnet",
    running: bool = True,
    halted: bool = False,
    halt_reason: str | None = None,
    positions: list[tuple[str, float, float, float]] | None = None,
    events: list[LiveEvent] | None = None,
    lock_stack: ExitStack | None = None,
) -> Path:
    """Create a managed run directory with manifest, optional OS lock, state, and ledger."""
    state_dir = runs_dir / name
    state_dir.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(
        name=name,
        mode=mode,
        strategy_name=name,
        target=f"mod:{name}",
        timeframe="1h",
        symbols=("BTC",),
        state_dir=str(state_dir),
        started_at_utc="2026-12-11T00:00:00Z",
        stopped_at_utc=None if running else "2026-12-11T01:00:00Z",
        pid=os.getpid() if running else None,
        unit_name=None,
    )
    save_run_manifest(state_dir, manifest)
    if running and lock_stack is not None:
        lock_stack.enter_context(StateDirLock(state_dir))
    if halted:
        inner = {
            "halted": True,
            "halt_reason": halt_reason or "manual_halt",
            "risk_guard": {"tripped": False},
        }
        dummy_strat = SimpleNamespace(
            on_save=lambda: {"naughty_state_v1": json.dumps(inner).encode("utf-8")}
        )
        save_state_envelope(state_dir / "strategy_state.json", dummy_strat)
    _seed_v3_ledger(
        state_dir / LEDGER_FILENAME,
        run_name=name,
        mode=mode,
        environment=environment,
        positions=positions,
        events=events,
    )
    return state_dir


# ---------------------------------------------------------------------------
# 1. EventBus & WebhookSink
# ---------------------------------------------------------------------------


def test_event_bus_fanout_and_noise_filtering(tmp_path: Path) -> None:
    jsonl = _JsonlEventLogger(tmp_path / "events.jsonl")
    sink = _RecordingSink()
    with LiveLedger(tmp_path / LEDGER_FILENAME) as ledger:
        bus = EventBus(jsonl_logger=jsonl, ledger=ledger, sink=sink, run_name="bot-1")
        # High-frequency event goes to JSONL only (not SQLite or sink)
        bus.log("bar_step", symbol="BTC", close=100.0)
        # Operational critical event fans out everywhere
        bus.log(
            "order_rejected",
            severity="critical",
            symbol="BTC",
            reduce_only=True,
            reason="insufficient_margin",
        )
        bus.close()

    lines = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["event"] for row in lines] == ["bar_step", "order_rejected"]
    assert lines[1]["severity"] == "critical"

    with LiveLedgerReader(tmp_path / LEDGER_FILENAME) as rdr:
        evs = rdr.events()
        assert len(evs) == 1
        assert evs[0].event == "order_rejected"
        assert evs[0].severity == "critical"
        assert evs[0].symbol == "BTC"

    assert [e.event for e in sink.events] == ["bar_step", "order_rejected"]
    assert sink.closed
    assert infer_event_severity("order_rejected", {"reduce_only": True}) is EventSeverity.CRITICAL
    assert infer_event_severity("order_rejected", {"reduce_only": False}) is EventSeverity.ERROR


def test_webhook_sink_coalescing_and_formatters(monkeypatch: pytest.MonkeyPatch) -> None:
    delivered: list[tuple[str, dict[str, Any]]] = []
    now = [100.0]

    def _sender(url: str, payload: dict[str, Any]) -> None:
        delivered.append((url, payload))

    sink = WebhookSink(
        "https://hooks.example.test/alert",
        cooldown_secs=10.0,
        min_severity=EventSeverity.WARNING,
        sender=_sender,
        _mono_fn=lambda: now[0],
    )
    ev1 = make_live_event("order_rejected", severity="error", symbol="BTC", fields={"reason": "r1"})
    ev2 = make_live_event("order_rejected", severity="error", symbol="BTC", fields={"reason": "r2"})
    ev3 = make_live_event("order_rejected", severity="error", symbol="ETH", fields={"reason": "r3"})
    ev_info = make_live_event("session_started", severity="info", symbol="BTC")

    sink.emit(ev_info)  # filtered by min_severity
    sink.emit(ev1)  # delivered immediately
    now[0] = 102.0
    sink.emit(ev2)  # coalesced under (order_rejected, BTC)
    sink.emit(ev3)  # different symbol -> delivered immediately
    now[0] = 115.0
    ev4 = make_live_event("order_rejected", severity="error", symbol="BTC", fields={"reason": "r4"})
    sink.emit(ev4)  # cooldown expired -> delivered with suppressed_count=1
    sink.close()

    assert len(delivered) == 3
    assert delivered[0][1]["symbol"] == "BTC"
    assert delivered[1][1]["symbol"] == "ETH"
    assert delivered[2][1]["suppressed"] == 1

    # Telegram & Discord constructors + env auto-discovery
    tg = TelegramSink("123:ABC", "-100999", sender=_sender)
    tg.emit(ev1)
    tg.close()
    assert "api.telegram.org/bot123:ABC/sendMessage" in delivered[-1][0]
    assert delivered[-1][1]["chat_id"] == "-100999"

    dc = DiscordSink("https://discord.com/api/webhooks/1/tok", sender=_sender)
    dc.emit(ev1)
    dc.close()
    assert "content" in delivered[-1][1]
    assert "order_rejected" in delivered[-1][1]["content"]

    monkeypatch.setenv("NAUGHTY_WEBHOOK_URL", "https://hooks.example.test/env")
    monkeypatch.delenv("NAUGHTY_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("NAUGHTY_DISCORD_WEBHOOK_URL", raising=False)
    env_sink = webhook_sink_from_env()
    assert isinstance(env_sink, WebhookSink)
    env_sink.close()


# ---------------------------------------------------------------------------
# 2. Schema v3, TCA views, v2 compatibility, & C-sandboxed SQL
# ---------------------------------------------------------------------------


def test_ledger_v3_tca_views_and_sql_sandbox(tmp_path: Path) -> None:
    db_path = tmp_path / LEDGER_FILENAME
    _seed_v3_ledger(
        db_path,
        events=[
            make_live_event(
                "order_rejected",
                severity="critical",
                symbol="BTC",
                fields={"reduce_only": True},
            )
        ],
    )

    with LiveLedgerReader(db_path) as rdr:
        assert rdr.schema_version == LEDGER_SCHEMA_VERSION == 3
        fills = rdr.fills()
        assert len(fills) == 2
        assert fills[0].decision_px == pytest.approx(100.0)
        assert fills[0].order_context == "entry"
        assert fills[1].reduce_only is True
        assert fills[1].order_context == "stop"

        # v_execution_tca: BUY +5 bps, SELL stop +10 bps -> avg +7.5 bps
        tca = rdr.query_sql("SELECT * FROM v_execution_tca WHERE symbol = 'BTC'")
        assert len(tca.rows) == 1
        row = dict(zip(tca.columns, tca.rows[0], strict=True))
        assert row["fill_count"] == 2
        assert row["avg_slippage_bps"] == pytest.approx(7.5, abs=1e-6)
        assert row["avg_latency_ms"] == pytest.approx(175.0, abs=1e-6)
        assert row["maker_ratio"] == pytest.approx(0.0, abs=1e-6)

        # v_symbol_pnl & v_daily_pnl include funding (+1.50) + trades (-5.245) = -3.745
        sym_pnl = rdr.query_sql("SELECT symbol, total_pnl, funding_pnl FROM v_symbol_pnl")
        assert len(sym_pnl.rows) == 1
        assert sym_pnl.rows[0][0] == "BTC"
        assert sym_pnl.rows[0][1] == pytest.approx(-3.745, abs=1e-6)
        assert sym_pnl.rows[0][2] == pytest.approx(1.50, abs=1e-6)

        daily = rdr.query_sql("SELECT total_pnl, funding_pnl FROM v_daily_pnl")
        assert len(daily.rows) == 1
        assert daily.rows[0][0] == pytest.approx(-3.745, abs=1e-6)

        # Allowed SQL constructs: non-recursive CTE, window function, UNION ALL, PRAGMA table_info
        cte = rdr.query_sql(
            "WITH x AS (SELECT symbol, price, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM fills) "
            "SELECT symbol, rn FROM x UNION ALL SELECT 'ALL', COUNT(*) FROM x"
        )
        assert len(cte.rows) == 3
        info = rdr.query_sql("PRAGMA table_info(fills)")
        col_names = {r[1] for r in info.rows}
        assert {"decision_px", "ts_submitted", "reduce_only", "order_context"} <= col_names

        # Row cap truncation
        capped = rdr.query_sql("SELECT id FROM fills", max_rows=1)
        assert len(capped.rows) == 1
        assert capped.truncated is True

        # Blocked SQL constructs (C-level authorizer + single statement)
        for bad_sql in (
            "DELETE FROM fills",
            "INSERT INTO events(ts_event, severity, event, message, data_json) "
            "VALUES(1,'info','x','','{}')",
            "DROP TABLE fills",
            "ATTACH DATABASE ':memory:' AS evil",
            "PRAGMA journal_mode=DELETE",
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 10) "
            "SELECT * FROM c",
            "SELECT zeroblob(100000000)",
            "SELECT randomblob(100000000)",
            "SELECT 1; SELECT 2",
        ):
            with pytest.raises((PermissionError, ValueError, sqlite3.Error)):
                rdr.query_sql(bad_sql)

    prompt = ledger_schema_prompt()
    assert "v_execution_tca" in prompt
    assert "v_daily_pnl" in prompt
    assert "v_symbol_pnl" in prompt
    assert "events" in prompt


def test_ledger_v2_readonly_compat_and_migration(tmp_path: Path) -> None:
    """Authentic schema-v2 ledger is readable read-only and upgrades cleanly to v3."""
    db_path = tmp_path / "v2_ledger.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA user_version = 2;
        CREATE TABLE session_meta (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            strategy_name TEXT NOT NULL, mode TEXT NOT NULL, environment TEXT NOT NULL,
            timeframe TEXT NOT NULL, symbols_json TEXT NOT NULL,
            initial_capital REAL NOT NULL, quote_currency TEXT NOT NULL,
            started_at_ns INTEGER NOT NULL, updated_at_ns INTEGER NOT NULL,
            stopped_at_ns INTEGER, last_equity REAL
        );
        CREATE TABLE positions (
            position_id TEXT PRIMARY KEY, instrument_id TEXT NOT NULL, symbol TEXT NOT NULL,
            side TEXT NOT NULL, qty REAL NOT NULL, signed_qty REAL NOT NULL,
            multiplier REAL NOT NULL, avg_px_open REAL NOT NULL, mark_px REAL NOT NULL,
            notional REAL NOT NULL, unrealized_pnl REAL NOT NULL,
            unrealized_pnl_pct REAL NOT NULL, realized_pnl REAL NOT NULL,
            commission REAL NOT NULL, ts_opened INTEGER NOT NULL, ts_updated INTEGER NOT NULL
        );
        CREATE TABLE fills (
            id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE,
            trade_id TEXT NOT NULL, client_order_id TEXT NOT NULL,
            venue_order_id TEXT NOT NULL, position_id TEXT,
            instrument_id TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
            order_type TEXT NOT NULL, liquidity_side TEXT NOT NULL,
            qty REAL NOT NULL, price REAL NOT NULL, notional REAL NOT NULL,
            commission REAL NOT NULL, commission_currency TEXT NOT NULL,
            ts_event INTEGER NOT NULL
        );
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, position_id TEXT NOT NULL,
            instrument_id TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
            qty REAL NOT NULL, avg_px_open REAL NOT NULL, avg_px_close REAL NOT NULL,
            gross_pnl REAL NOT NULL, realized_pnl REAL NOT NULL, commission REAL NOT NULL,
            net_pnl REAL NOT NULL, return_pct REAL NOT NULL, duration_ns INTEGER NOT NULL,
            ts_opened INTEGER NOT NULL, ts_closed INTEGER NOT NULL
        );
        CREATE TABLE funding_settlements (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
            instrument_id TEXT NOT NULL, funding_rate REAL NOT NULL,
            position_qty REAL NOT NULL, mark_px REAL NOT NULL,
            cashflow REAL NOT NULL, ts_event INTEGER NOT NULL
        );
        CREATE TABLE equity_snapshots (
            ts_event INTEGER PRIMARY KEY, equity REAL NOT NULL, cash REAL NOT NULL,
            unrealized_pnl REAL NOT NULL, realized_pnl REAL NOT NULL,
            funding_pnl REAL NOT NULL, gross_exposure REAL NOT NULL,
            net_exposure REAL NOT NULL, open_positions INTEGER NOT NULL
        );
        INSERT INTO fills VALUES (
            1, 'e1', 't1', 'c1', 'v1', 'p1', 'BTC-USD-PERP.HYPERLIQUID', 'BTC',
            'BUY', 'MARKET', 'TAKER', 1.0, 100.0, 100.0, 0.05, 'USDC', 1700000000000000000
        );
        """
    )
    conn.commit()
    conn.close()

    # Read-only v2 degrades gracefully
    with LiveLedgerReader(db_path) as rdr:
        assert rdr.schema_version == 2
        fills = rdr.fills()
        assert len(fills) == 1
        assert fills[0].decision_px is None
        assert fills[0].order_context is None
        assert rdr.events() == ()
        assert rdr.max_event_id() == 0

    # Opening with LiveLedger migrates in place to v3 preserving existing rows
    with LiveLedger(db_path) as writer:
        writer.record_event(make_live_event("session_started", severity="info"))
    with LiveLedgerReader(db_path) as rdr:
        assert rdr.schema_version == 3
        assert len(rdr.fills()) == 1
        assert len(rdr.events()) == 1


# ---------------------------------------------------------------------------
# 3. Mode B on_timeout & checkpoint fingerprint compatibility
# ---------------------------------------------------------------------------


def test_mode_b_on_timeout_fingerprint_compat_and_validation() -> None:
    s_default = nt.Strategy("mb").weights(nt.close * 0.0 + 0.5)
    s_explicit = nt.Strategy("mb").weights(nt.close * 0.0 + 0.5, on_timeout="proceed")
    s_abort = nt.Strategy("mb").weights(nt.close * 0.0 + 0.5, on_timeout="abort_increases")

    insts = {"BTC": "BTC-USD-PERP.HYPERLIQUID"}
    c_default = s_default.compile(instruments=insts, timeframe="1h")
    c_explicit = s_explicit.compile(instruments=insts, timeframe="1h")
    c_abort = s_abort.compile(instruments=insts, timeframe="1h")
    fp_default = compute_plan_fingerprint(c_default._plan, c_default._tape, spec=c_default._spec)
    fp_explicit = compute_plan_fingerprint(
        c_explicit._plan, c_explicit._tape, spec=c_explicit._spec
    )
    fp_abort = compute_plan_fingerprint(c_abort._plan, c_abort._tape, spec=c_abort._spec)

    assert fp_default == fp_explicit
    assert fp_abort != fp_default

    with pytest.raises(nt.InvalidExprError, match="on_timeout"):
        nt.Strategy("mb_bad").weights(nt.close * 0.0, on_timeout=cast("Any", "explode"))


def test_mode_b_on_timeout_abort_increases_cleans_up_and_emits_skew() -> None:
    strat = nt.Strategy("mb_abort").weights(
        nt.when(nt.close > 0, 0.5).otherwise(0.5),
        on_timeout="abort_increases",
    )
    h = _SimHarness(strat, auto_fill_market=True)
    emitted: list[tuple[str, dict[str, Any]]] = []
    h.naughty_emit_operational_event = lambda ev, **kw: emitted.append((ev, kw))  # type: ignore[method-assign]

    # Put rebalancer in PHASE1_REDUCING with an unfilled P1 order + pending P2 targets
    ctx = h.mb._rebalancer.ctx
    ctx.phase = RebalancePhase.PHASE1_REDUCING
    ctx.timeout_alert_name = "rebal_timeout_1"
    stale_cid = ClientOrderId("O-STALE-P1")
    ctx.pending_p1_ids.add(stale_cid)
    ctx.pending_p2_targets.append((0, 0.5))

    h.mb.on_rebalance_timeout_alert(
        TimeEvent("rebal_timeout_1", UUID4(), 0, 0),
        precomp=h.compiled._precomp,
        is_live=True,
    )

    assert ctx.phase is RebalancePhase.IDLE
    assert not ctx.pending_p1_ids
    assert not ctx.pending_p2_targets
    assert h.compiled.naughty_diagnostics()["rebalance_timeouts"] == 1
    assert len(emitted) == 1
    ev_name, kw = emitted[0]
    assert ev_name == "rebalance_timeout"
    assert kw["severity"] == "error"
    assert kw["on_timeout"] == "abort_increases"
    assert kw["unfilled_count"] == 1
    assert "net_exposure_usd" in kw
    assert "gross_exposure_usd" in kw
    assert "net_leverage" in kw


# ---------------------------------------------------------------------------
# 4. Durable halt/resume persistence & service controls
# ---------------------------------------------------------------------------


def test_halt_resume_persistence_and_service_controls(tmp_path: Path) -> None:
    with ExitStack() as locks:
        state_dir = _seed_managed_run(
            tmp_path,
            "bot-halt",
            running=True,
            halted=True,
            halt_reason="ops_test",
            lock_stack=locks,
        )
        halted, risk_tripped, reason = read_strategy_halt_status(state_dir)
        assert halted is True
        assert risk_tripped is False
        assert reason == "ops_test"

        ins = inspect_run_status(state_dir)
        assert ins.halted is True
        assert ins.halt_reason == "ops_test"

        # halt_run / resume_run write control request files cleanly
        hr = halt_run(state_dir, reason="desk_pause")
        assert hr.request_written is True
        req_h = consume_halt_request(state_dir)
        assert req_h is not None
        assert req_h["reason"] == "desk_pause"
        assert consume_halt_request(state_dir) is None

        rr = resume_run(state_dir, reason="desk_resume")
        assert rr.request_written is True
        req_r = consume_resume_request(state_dir)
        assert req_r is not None
        assert req_r["reason"] == "desk_resume"


def test_strategy_checkpoint_roundtrips_halted_state() -> None:
    strat = nt.Strategy("chk_halt").weights(nt.close * 0.0 + 0.2)
    compiled = compile_strategy(
        strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h"
    )
    compiled._run_phase = _RunPhase.HALTED
    compiled._halt_reason = "stale_feed_disconnect"
    assert compiled.is_halted is True
    assert compiled.naughty_can_open_positions() is False
    blob = compiled.on_save()

    compiled2 = compile_strategy(
        strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h"
    )
    assert compiled2.is_halted is False
    compiled2.on_load(blob)
    assert compiled2.is_halted is True
    assert compiled2.halt_reason == "stale_feed_disconnect"
    assert compiled2.naughty_can_open_positions() is False
    assert compiled2.naughty_resume("operator_clear") is True
    assert compiled2.is_halted is False
    assert compiled2.naughty_can_open_positions() is True

    # Shutdown flatten on an already-halted run must preserve durable halt state.
    compiled2._run_phase = _RunPhase.HALTED
    compiled2._halt_reason = "operator_halt"
    compiled2._run_phase = (
        _RunPhase.STOPPED_FLATTENED_HALTED if compiled2.is_halted else _RunPhase.STOPPED_FLATTENED
    )
    assert compiled2.flattened_on_stop is True
    assert compiled2.is_halted is True
    blob2 = compiled2.on_save()
    compiled3 = compile_strategy(
        strat, instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"}, timeframe="1h"
    )
    compiled3.on_load(blob2)
    assert compiled3.is_halted is True
    assert compiled3.halt_reason == "operator_halt"


# ---------------------------------------------------------------------------
# 5. Signal-feed disconnect timer semantics & secret guardrails
# ---------------------------------------------------------------------------


def test_signal_feed_disconnect_timer_only_arms_after_connected_drop() -> None:
    gc.collect()
    fired: list[dict[str, Any]] = []
    feed = TradeGwSignalFeed(
        port=0,
        disconnect_flatten_after_ms=50,
        announce=False,
        on_disconnect_timeout=fired.append,
    )
    feed.start()
    try:
        # No client has ever connected -> timer MUST NOT fire
        time.sleep(0.12)
        assert fired == []
    finally:
        feed.stop()


def test_systemd_secret_guardrails_reject_ops_and_webhook_secrets(tmp_path: Path) -> None:
    with pytest.raises(ServiceError, match="secret"):
        render_systemd_unit(
            name="test-run",
            mode="live",
            strategy_name="test",
            exec_start="/usr/bin/naughty run live NAUGHTY_OPS_CONTROL_TOKEN=super-secret",
            working_dir=tmp_path,
        )
    with pytest.raises(ServiceError, match="secret"):
        render_systemd_unit(
            name="test-run",
            mode="live",
            strategy_name="test",
            exec_start=(
                "/usr/bin/naughty run live --webhook https://discord.com/api/webhooks/123456/abcdef"
            ),
            working_dir=tmp_path,
        )
    cmd = build_service_exec_start(
        name="test-run",
        mode="live",
        target="mod:strat",
        timeframe="1h",
        symbols=("BTC",),
        state_dir=tmp_path,
        on_disconnect="flatten_and_halt",
    )
    assert "--on-disconnect" in cmd
    assert "flatten_and_halt" in cmd


# ---------------------------------------------------------------------------
# 6. Fleet OpsServer HTTP API, Auth, Exposure, Watcher, & CLI
# ---------------------------------------------------------------------------


def test_ops_server_auth_exposure_sql_events_control_and_watcher(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with ExitStack() as locks:
        _seed_managed_run(
            runs_dir,
            "btc-long",
            mode="live",
            environment="mainnet",
            running=True,
            positions=[("BTC", 2.0, 50_000.0, 1_000.0)],
            events=[
                make_live_event(
                    "order_rejected",
                    severity="critical",
                    symbol="BTC",
                    fields={"reduce_only": True},
                )
            ],
            lock_stack=locks,
        )
        _seed_managed_run(
            runs_dir,
            "btc-short",
            mode="live",
            environment="mainnet",
            running=True,
            halted=True,
            halt_reason="manual_pause",
            positions=[("BTC", -0.5, 50_000.0, -200.0)],
            lock_stack=locks,
        )
        _seed_managed_run(
            runs_dir,
            "btc-paper",
            mode="paper",
            environment="testnet",
            running=True,
            positions=[("BTC", 10.0, 50_000.0, 5_000.0)],
            lock_stack=locks,
        )

        relay_sink = _RecordingSink()
        cfg = OpsServerConfig(
            runs_dir=runs_dir,
            host="127.0.0.1",
            port=0,
            read_token="read-secret",
            control_token="ctrl-secret",
            allow_control=True,
            poll_interval_secs=60.0,
            max_body_bytes=256,
            event_sink=relay_sink,
        )
        with OpsServer(cfg) as srv:
            base = srv.base_url
            read_hdr = {"Authorization": "Bearer read-secret"}
            ctrl_hdr = {"Authorization": "Bearer ctrl-secret"}

            # Startup watermark seeded -> no historical alerts relayed!
            assert relay_sink.events == []

            with httpx.Client(base_url=base, timeout=5.0) as client:
                # /healthz requires no auth
                r = client.get("/healthz")
                assert r.status_code == 200
                assert r.json()["status"] == "ok"

                # Unauthenticated -> 401
                assert client.get("/v1/runs").status_code == 401
                assert (
                    client.get("/v1/runs", headers={"Authorization": "Bearer wrong"}).status_code
                    == 401
                )

                # GET /v1/runs enriched with ledger summary & halted flag
                runs_resp = client.get("/v1/runs", headers=read_hdr)
                assert runs_resp.status_code == 200
                by_name = {item["name"]: item for item in runs_resp.json()["runs"]}
                assert set(by_name) == {"btc-long", "btc-short", "btc-paper"}
                assert by_name["btc-short"]["halted"] is True
                assert by_name["btc-long"]["latest_critical_event"]["event"] == "order_rejected"

                # GET /v1/exposure defaults to mode=live (excludes btc-paper!) and detects crossing
                exp = client.get("/v1/exposure", headers=read_hdr).json()
                assert exp["mode_filter"] == "live"
                assert len(exp["exposures"]) == 1
                btc_exp = exp["exposures"][0]
                assert btc_exp["mode"] == "live"
                assert btc_exp["environment"] == "mainnet"
                assert btc_exp["symbol"] == "BTC"
                assert btc_exp["net_qty"] == pytest.approx(1.5)
                assert btc_exp["gross_qty"] == pytest.approx(2.5)
                assert btc_exp["internal_crossing"] is True

                # ?mode=all separates (paper, testnet, BTC) from (live, mainnet, BTC)
                exp_all = client.get("/v1/exposure?mode=all", headers=read_hdr).json()
                assert len(exp_all["exposures"]) == 2

                # GET /v1/events fleet-wide
                evs = client.get("/v1/events?min_severity=critical", headers=read_hdr).json()
                assert evs["count"] == 1
                assert evs["events"][0]["run"] == "btc-long"

                # GET /v1/schema
                sch = client.get("/v1/schema", headers=read_hdr).json()
                assert sch["schema_version"] == 3
                assert "v_execution_tca" in sch["prompt"]

                # GET /metrics
                met = client.get("/metrics", headers=read_hdr)
                assert met.status_code == 200
                assert "naughty_fleet_runs_total 3" in met.text
                assert 'naughty_run_halted{run="btc-short"' in met.text

                # POST /v1/runs/{run}/sql: allowed SELECT, blocked write, traversal, 413 oversize
                sql_ok = client.post(
                    "/v1/runs/btc-long/sql",
                    headers=read_hdr,
                    json={"sql": "SELECT symbol, avg_slippage_bps FROM v_execution_tca"},
                )
                assert sql_ok.status_code == 200
                assert sql_ok.json()["rows"][0][0] == "BTC"

                sql_bad = client.post(
                    "/v1/runs/btc-long/sql",
                    headers=read_hdr,
                    json={"sql": "DELETE FROM fills"},
                )
                assert sql_bad.status_code == 400

                assert (
                    client.post(
                        "/v1/runs/..%2Fetc/sql",
                        headers=read_hdr,
                        json={"sql": "SELECT 1"},
                    ).status_code
                    == 404
                )
                assert (
                    client.post(
                        "/v1/runs/btc-long/sql",
                        headers=read_hdr,
                        content=b"{" + b" " * 400 + b"}",
                    ).status_code
                    == 413
                )

                # Control routes: read token rejected (401), control token accepted (200)
                assert (
                    client.post(
                        "/v1/runs/btc-long/halt", headers=read_hdr, json={"reason": "x"}
                    ).status_code
                    == 401
                )
                halt_res = client.post(
                    "/v1/runs/btc-long/halt",
                    headers=ctrl_hdr,
                    json={"reason": "ops_halt"},
                )
                assert halt_res.status_code == 200
                assert halt_res.json()["request_written"] is True
                assert consume_halt_request(runs_dir / "btc-long") is not None

                resume_res = client.post(
                    "/v1/runs/btc-short/resume",
                    headers=ctrl_hdr,
                    json={"reason": "ops_resume"},
                )
                assert resume_res.status_code == 200
                assert resume_res.json()["request_written"] is True
                assert consume_resume_request(runs_dir / "btc-short") is not None

            # Watcher relays newly recorded operational event after startup watermark
            with LiveLedger(runs_dir / "btc-long" / LEDGER_FILENAME) as writer:
                writer.record_event(
                    make_live_event("risk_breaker_tripped", severity="critical", symbol="BTC")
                )
            srv.poll_once()
            assert any(ev.event == "risk_breaker_tripped" for ev in relay_sink.events)


def test_cli_ops_schema_sql_halt_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with ExitStack() as locks:
        state_dir = _seed_managed_run(runs_dir, "cli-bot", running=True, lock_stack=locks)

        assert cli_main(["ops", "schema"]) == 0
        assert "v_execution_tca" in capsys.readouterr().out

        assert (
            cli_main(
                [
                    "ops",
                    "sql",
                    str(state_dir),
                    "SELECT symbol, fill_count FROM v_execution_tca",
                    "--json",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["rows"] == [["BTC", 2]]

        assert cli_main(["halt", str(state_dir), "--reason", "cli_test", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["request_written"] is True
        assert consume_halt_request(state_dir) is not None

        assert cli_main(["resume", str(state_dir), "--reason", "cli_test", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["request_written"] is True
        assert consume_resume_request(state_dir) is not None
