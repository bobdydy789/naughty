"""SQLite WAL trading ledger, live lifecycle observer, read-only queries, and CSV export.

Design invariants:
- Stdlib ``sqlite3`` only (zero third-party dependencies).
- ``PRAGMA journal_mode=WAL``, ``PRAGMA synchronous=NORMAL``, ``PRAGMA busy_timeout=5000``,
  ``PRAGMA foreign_keys=ON``, ``PRAGMA user_version=1`` so concurrent ``naughty report`` readers
  never block or contend with an active paper/live writer.
- Zero double-counting of commissions: NautilusTrader v2 ``PositionOpened`` / ``PositionChanged``
  / ``PositionClosed`` ``realized_pnl`` ALREADY deducts fill commissions, so
  ``net_pnl == realized_pnl`` and ``gross_pnl == realized_pnl + commission``.
- Zero overhead in backtests: ``NaughtyStrategy`` invokes the observer only when attached.
"""

import math
from dataclasses import dataclass
from typing import Any, Final, Self
lazy import contextlib
lazy import csv
lazy import json
lazy import sqlite3
lazy import threading
lazy import time
lazy from collections.abc import Mapping, Sequence
lazy from dataclasses import asdict
lazy from pathlib import Path

lazy from nautilus_trader.model import (
    InstrumentId,
    OrderFilled,
    PositionChanged,
    PositionClosed,
    PositionOpened,
)

lazy from naughty.compiler.strategy import NaughtyStrategy
lazy from naughty.funding import FundingLedgerFSM, FundingSettlementRecord

LEDGER_FILENAME: Final[str] = "ledger.db"
LEDGER_SCHEMA_VERSION: Final[int] = 2
_BUSY_TIMEOUT_MS: Final[int] = 5_000
DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS: Final[float] = 60.0
DEFAULT_EQUITY_RAW_RETENTION_SECS: Final[int] = 7 * 86_400
DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS: Final[int] = 3_600
DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS: Final[float] = 86_400.0

_MIGRATE_V1_TO_V2_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS capital_flows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_event INTEGER NOT NULL,
    amount REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_capital_flows_ts_event ON capital_flows(ts_event);
"""

_SCHEMA_SQL: Final[str] = f"""
CREATE TABLE IF NOT EXISTS session_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    run_name TEXT NOT NULL,
    mode TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    trader_id TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    environment TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    reference_symbols_json TEXT NOT NULL,
    initial_capital REAL NOT NULL,
    quote_currency TEXT NOT NULL,
    started_at_ns INTEGER NOT NULL,
    updated_at_ns INTEGER NOT NULL,
    stopped_at_ns INTEGER,
    last_equity REAL
);

CREATE TABLE IF NOT EXISTS positions (
    position_id TEXT PRIMARY KEY,
    instrument_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    signed_qty REAL NOT NULL,
    multiplier REAL NOT NULL DEFAULT 1.0,
    avg_px_open REAL NOT NULL,
    mark_px REAL NOT NULL,
    notional REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    unrealized_pnl_pct REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    commission REAL NOT NULL,
    ts_opened INTEGER NOT NULL,
    ts_updated INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    trade_id TEXT NOT NULL,
    client_order_id TEXT NOT NULL,
    venue_order_id TEXT NOT NULL,
    position_id TEXT,
    instrument_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    liquidity_side TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    notional REAL NOT NULL,
    commission REAL NOT NULL,
    commission_currency TEXT NOT NULL,
    ts_event INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    avg_px_open REAL NOT NULL,
    avg_px_close REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    commission REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    net_pnl REAL NOT NULL,
    ts_opened INTEGER NOT NULL,
    ts_closed INTEGER NOT NULL,
    duration_ns INTEGER NOT NULL,
    UNIQUE(position_id, ts_opened, ts_closed)
);

CREATE TABLE IF NOT EXISTS funding_settlements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    seq INTEGER NOT NULL UNIQUE,
    ts_event INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    rate REAL NOT NULL,
    signed_qty REAL NOT NULL,
    mark_price REAL NOT NULL,
    cashflow REAL NOT NULL,
    attributed_via_snapshot INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    ts_event INTEGER PRIMARY KEY,
    equity REAL NOT NULL,
    cash_balance REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    funding_pnl REAL NOT NULL,
    open_positions INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fills_ts_event ON fills(ts_event);
CREATE INDEX IF NOT EXISTS idx_trades_ts_closed ON trades(ts_closed);
CREATE INDEX IF NOT EXISTS idx_funding_ts_event ON funding_settlements(ts_event);
{_MIGRATE_V1_TO_V2_SQL}
"""


# ---------------------------------------------------------------------------
# Typed Query Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SessionMetaRecord:
    """Session-level metadata stored in ``session_meta``."""

    run_name: str
    mode: str
    strategy_name: str
    trader_id: str
    timeframe: str
    environment: str
    symbols: tuple[str, ...]
    reference_symbols: tuple[str, ...]
    initial_capital: float
    quote_currency: str
    started_at_ns: int
    updated_at_ns: int
    stopped_at_ns: int | None
    last_equity: float | None


@dataclass(frozen=True, slots=True)
class PositionRecord:
    """Current open position snapshot stored in ``positions``."""

    position_id: str
    instrument_id: str
    symbol: str
    side: str
    qty: float
    signed_qty: float
    multiplier: float
    avg_px_open: float
    mark_px: float
    notional: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    realized_pnl: float
    commission: float
    ts_opened: int
    ts_updated: int


@dataclass(frozen=True, slots=True)
class FillRecord:
    """Immutable order fill record stored in ``fills``."""

    id: int
    event_id: str
    trade_id: str
    client_order_id: str
    venue_order_id: str
    position_id: str | None
    instrument_id: str
    symbol: str
    side: str
    order_type: str
    liquidity_side: str
    qty: float
    price: float
    notional: float
    commission: float
    commission_currency: str
    ts_event: int


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Closed round-trip position record stored in ``trades``."""

    id: int
    position_id: str
    instrument_id: str
    symbol: str
    side: str
    qty: float
    avg_px_open: float
    avg_px_close: float
    gross_pnl: float
    commission: float
    realized_pnl: float
    net_pnl: float
    ts_opened: int
    ts_closed: int
    duration_ns: int


@dataclass(frozen=True, slots=True)
class FundingRecord:
    """Hourly perpetual funding settlement record stored in ``funding_settlements``."""

    id: int
    seq: int
    ts_event: int
    symbol: str
    rate: float
    signed_qty: float
    mark_price: float
    cashflow: float
    attributed_via_snapshot: bool


@dataclass(frozen=True, slots=True)
class EquitySnapshotRecord:
    """Point-in-time portfolio equity record stored in ``equity_snapshots``."""

    ts_event: int
    equity: float
    cash_balance: float
    unrealized_pnl: float
    realized_pnl: float
    funding_pnl: float
    open_positions: int


@dataclass(frozen=True, slots=True)
class CapitalFlowRecord:
    """External deposit (positive) or withdrawal (negative) record stored in ``capital_flows``."""

    id: int
    ts_event: int
    amount: float
    source: str
    note: str


@dataclass(frozen=True, slots=True)
class LedgerSummary:
    """Aggregated PnL, risk, and execution metrics over a full session or trailing window."""

    capital: float
    equity: float
    realized_pnl: float
    realized_pnl_pct: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    funding_pnl: float
    funding_pnl_pct: float
    fees: float
    net_pnl: float
    net_pnl_pct: float
    closed_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown: float
    open_positions: int
    fill_count: int
    funding_count: int
    window_start_ns: int | None
    window_end_ns: int | None
    net_capital_flows: float = 0.0


@dataclass(frozen=True, slots=True)
class LedgerReport:
    """Complete typed read-only snapshot returned by ``LiveLedgerReader.query_report()``."""

    meta: SessionMetaRecord | None
    summary: LedgerSummary
    positions: tuple[PositionRecord, ...]
    trades: tuple[TradeRecord, ...]
    fills: tuple[FillRecord, ...]
    funding_settlements: tuple[FundingRecord, ...]
    equity_snapshots: tuple[EquitySnapshotRecord, ...]
    capital_flows: tuple[CapitalFlowRecord, ...] = ()


# ---------------------------------------------------------------------------
# Internal Conversion & Math Helpers
# ---------------------------------------------------------------------------


def _as_double(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    raw = val.as_double() if hasattr(val, "as_double") else val
    try:
        out = float(raw)
    except TypeError, ValueError:
        return default
    return out if math.isfinite(out) else default


def _normalize_order_side(raw_side: Any) -> str:
    name = getattr(raw_side, "name", None)
    return str(name if name is not None else raw_side).upper() or "UNKNOWN"


def _normalize_position_side(raw_side: Any, *, signed_qty: float | None = None) -> str:
    text = _normalize_order_side(raw_side)
    if text in ("BUY", "LONG"):
        return "LONG"
    if text in ("SELL", "SHORT"):
        return "SHORT"
    if signed_qty is not None:
        return "LONG" if signed_qty >= 0.0 else "SHORT"
    return text


def _compute_position_mtm(
    *,
    signed_qty: float,
    multiplier: float,
    avg_px_open: float,
    mark_px: float,
) -> tuple[float, float, float]:
    """Return ``(notional, unrealized_pnl, unrealized_pnl_pct)`` for a linear position."""
    abs_qty = abs(signed_qty)
    notional = abs_qty * multiplier * mark_px
    unrealized_pnl = signed_qty * multiplier * (mark_px - avg_px_open)
    entry_notional = abs_qty * multiplier * avg_px_open
    unrealized_pnl_pct = (unrealized_pnl / entry_notional) if entry_notional > 0.0 else 0.0
    return notional, unrealized_pnl, unrealized_pnl_pct


def _compute_max_drawdown(
    snapshots: Sequence[EquitySnapshotRecord],
    *,
    initial_peak: float | None,
    capital_flows: Sequence[CapitalFlowRecord] = (),
) -> float:
    if not snapshots:
        return 0.0
    peak = snapshots[0].equity
    if initial_peak is not None and initial_peak > peak:
        peak = initial_peak
    max_dd = 0.0
    flow_idx = 0
    n_flows = len(capital_flows)
    prev_ts = snapshots[0].ts_event
    prev_eq = snapshots[0].equity
    while flow_idx < n_flows and capital_flows[flow_idx].ts_event <= prev_ts:
        flow_idx += 1

    for snap in snapshots:
        eq = snap.equity
        if flow_idx < n_flows and snap.ts_event > prev_ts:
            step_flow = 0.0
            while flow_idx < n_flows and capital_flows[flow_idx].ts_event <= snap.ts_event:
                step_flow += capital_flows[flow_idx].amount
                flow_idx += 1
            if step_flow != 0.0 and peak > 0.0:
                if prev_eq > 0.0 and (prev_eq + step_flow) > 0.0:
                    peak *= (prev_eq + step_flow) / prev_eq
                else:
                    peak = max(0.0, peak + step_flow)
        if eq > peak:
            peak = eq
        elif peak > 0.0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
        prev_ts = snap.ts_event
        prev_eq = eq
    return max_dd


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Upgrade a v1 ledger.db in place by adding the ``capital_flows`` table & index."""
    for stmt in _MIGRATE_V1_TO_V2_SQL.split(";"):
        cleaned = stmt.strip()
        if cleaned:
            conn.execute(cleaned)


_SCHEMA_MIGRATIONS: Final[dict[int, tuple[int, Any]]] = {
    1: (2, _migrate_v1_to_v2),
}


def _configure_writer_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys=ON")
    version_row = conn.execute("PRAGMA user_version").fetchone()
    current_version = int(version_row[0]) if version_row is not None else 0
    if current_version == 0:
        conn.executescript(_SCHEMA_SQL)
        conn.execute(f"PRAGMA user_version={LEDGER_SCHEMA_VERSION}")
        conn.commit()
        return
    if current_version == LEDGER_SCHEMA_VERSION:
        return
    if current_version < 0 or current_version > LEDGER_SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported ledger.db schema version {current_version}; "
            f"supported versions are 1..{LEDGER_SCHEMA_VERSION}."
        )
    while current_version < LEDGER_SCHEMA_VERSION:
        step = _SCHEMA_MIGRATIONS.get(current_version)
        if step is None:
            raise RuntimeError(
                f"No schema migration path from ledger.db version {current_version} "
                f"to {LEDGER_SCHEMA_VERSION}."
            )
        next_version, migrate_fn = step
        try:
            conn.execute("BEGIN IMMEDIATE")
            migrate_fn(conn)
            conn.execute(f"PRAGMA user_version={next_version}")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        current_version = next_version


def _connect_readonly(path: Path) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA query_only=ON")
    return conn


def _time_clause(
    col: str,
    start_ns: int | None,
    end_ns: int | None,
) -> tuple[str, list[int]]:
    parts: list[str] = []
    params: list[int] = []
    if start_ns is not None:
        parts.append(f"{col} >= ?")
        params.append(int(start_ns))
    if end_ns is not None:
        parts.append(f"{col} <= ?")
        params.append(int(end_ns))
    return (f"WHERE {' AND '.join(parts)}" if parts else ""), params


# ---------------------------------------------------------------------------
# Writer: LiveLedger
# ---------------------------------------------------------------------------


class LiveLedger:
    """Thread-safe SQLite WAL writer for live and paper trading sessions."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn: sqlite3.Connection = sqlite3.connect(
            str(self.path),
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        _configure_writer_connection(self._conn)
        self._open_pos_commissions: dict[str, float] = {}
        self._load_open_position_commissions()

    @classmethod
    def for_state_dir(cls, state_dir: str | Path) -> LiveLedger:
        """Open or initialize ``<state_dir>/ledger.db``."""
        return cls(Path(state_dir) / LEDGER_FILENAME)

    @classmethod
    def open_readonly(cls, path: str | Path) -> LiveLedgerReader:
        """Open an existing ledger file (or ``state_dir``) in concurrent WAL read-only mode."""
        target = Path(path)
        db_path = (target / LEDGER_FILENAME) if target.is_dir() else target
        return LiveLedgerReader(db_path)

    def _load_open_position_commissions(self) -> None:
        rows = self._conn.execute("SELECT position_id, commission FROM positions").fetchall()
        for row in rows:
            self._open_pos_commissions[str(row["position_id"])] = float(row["commission"])

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_session_start(
        self,
        *,
        run_name: str,
        mode: str,
        strategy_name: str,
        trader_id: str,
        timeframe: str,
        environment: str,
        symbols: Sequence[str],
        reference_symbols: Sequence[str] = (),
        initial_capital: float = 0.0,
        quote_currency: str = "USDC",
        started_at_ns: int | None = None,
    ) -> None:
        """Initialize or resume ``session_meta`` while preserving original capital & start time."""
        now_ns = int(started_at_ns) if started_at_ns is not None else time.time_ns()
        syms_json = json.dumps(list(symbols))
        refs_json = json.dumps(list(reference_symbols))
        cap = _as_double(initial_capital, 0.0)
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                """
                INSERT INTO session_meta (
                    id, run_name, mode, strategy_name, trader_id, timeframe, environment,
                    symbols_json, reference_symbols_json, initial_capital, quote_currency,
                    started_at_ns, updated_at_ns, stopped_at_ns, last_equity
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(id) DO UPDATE SET
                    run_name = excluded.run_name,
                    mode = excluded.mode,
                    strategy_name = excluded.strategy_name,
                    trader_id = excluded.trader_id,
                    timeframe = excluded.timeframe,
                    environment = excluded.environment,
                    symbols_json = excluded.symbols_json,
                    reference_symbols_json = excluded.reference_symbols_json,
                    initial_capital = CASE
                        WHEN session_meta.initial_capital > 0.0 THEN session_meta.initial_capital
                        ELSE excluded.initial_capital
                    END,
                    quote_currency = excluded.quote_currency,
                    updated_at_ns = MAX(session_meta.updated_at_ns, excluded.updated_at_ns),
                    stopped_at_ns = NULL
                """,
                (
                    run_name,
                    mode,
                    strategy_name,
                    trader_id,
                    timeframe,
                    environment,
                    syms_json,
                    refs_json,
                    cap,
                    quote_currency,
                    now_ns,
                    now_ns,
                    cap if cap > 0.0 else None,
                ),
            )
            self._conn.commit()

    def record_session_stop(
        self,
        *,
        stopped_at_ns: int | None = None,
        last_equity: float | None = None,
    ) -> None:
        """Mark the session cleanly stopped in ``session_meta``."""
        ts_ns = int(stopped_at_ns) if stopped_at_ns is not None else time.time_ns()
        eq = (
            float(last_equity)
            if last_equity is not None and math.isfinite(float(last_equity))
            else None
        )
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                """
                UPDATE session_meta
                SET stopped_at_ns = ?,
                    updated_at_ns = MAX(updated_at_ns, ?),
                    last_equity = COALESCE(?, last_equity)
                WHERE id = 1
                """,
                (ts_ns, ts_ns, eq),
            )
            self._conn.commit()

    def record_fill(
        self,
        *,
        event_id: str,
        trade_id: str,
        client_order_id: str,
        venue_order_id: str,
        position_id: str | None,
        instrument_id: str,
        symbol: str,
        side: str,
        order_type: str,
        liquidity_side: str,
        qty: float,
        price: float,
        commission: float,
        commission_currency: str,
        ts_event: int,
        multiplier: float = 1.0,
    ) -> bool:
        """Persist one fill idempotently (keyed by ``event_id``). Returns True if newly inserted."""
        notional = abs(float(qty)) * float(multiplier) * float(price)
        comm_f = _as_double(commission, 0.0)
        with self._lock:
            if self._closed:
                return False
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO fills (
                    event_id, trade_id, client_order_id, venue_order_id, position_id,
                    instrument_id, symbol, side, order_type, liquidity_side,
                    qty, price, notional, commission, commission_currency, ts_event
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    trade_id,
                    client_order_id,
                    venue_order_id,
                    position_id,
                    instrument_id,
                    symbol,
                    side,
                    order_type,
                    liquidity_side,
                    float(qty),
                    float(price),
                    notional,
                    comm_f,
                    commission_currency,
                    int(ts_event),
                ),
            )
            inserted = cur.rowcount == 1
            if inserted and position_id:
                self._open_pos_commissions[position_id] = (
                    self._open_pos_commissions.get(position_id, 0.0) + comm_f
                )
            self._conn.commit()
            return inserted

    def upsert_position(
        self,
        *,
        position_id: str,
        instrument_id: str,
        symbol: str,
        side: str,
        qty: float,
        signed_qty: float,
        avg_px_open: float,
        mark_px: float,
        realized_pnl: float,
        commission: float | None = None,
        ts_opened: int,
        ts_updated: int,
        multiplier: float = 1.0,
    ) -> None:
        """Insert or update an open position row keyed by ``position_id``."""
        mult_f = float(multiplier) if math.isfinite(float(multiplier)) and multiplier > 0.0 else 1.0
        mark_f = float(mark_px) if math.isfinite(float(mark_px)) and mark_px > 0.0 else avg_px_open
        notional, upnl, upnl_pct = _compute_position_mtm(
            signed_qty=float(signed_qty),
            multiplier=mult_f,
            avg_px_open=float(avg_px_open),
            mark_px=mark_f,
        )
        with self._lock:
            if self._closed:
                return
            eff_comm = _as_double(commission, self._open_pos_commissions.get(position_id, 0.0))
            self._open_pos_commissions[position_id] = eff_comm
            self._conn.execute(
                """
                INSERT INTO positions (
                    position_id, instrument_id, symbol, side, qty, signed_qty, multiplier,
                    avg_px_open, mark_px, notional, unrealized_pnl, unrealized_pnl_pct,
                    realized_pnl, commission, ts_opened, ts_updated
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(position_id) DO UPDATE SET
                    instrument_id = excluded.instrument_id,
                    symbol = excluded.symbol,
                    side = excluded.side,
                    qty = excluded.qty,
                    signed_qty = excluded.signed_qty,
                    multiplier = excluded.multiplier,
                    avg_px_open = excluded.avg_px_open,
                    mark_px = excluded.mark_px,
                    notional = excluded.notional,
                    unrealized_pnl = excluded.unrealized_pnl,
                    unrealized_pnl_pct = excluded.unrealized_pnl_pct,
                    realized_pnl = excluded.realized_pnl,
                    commission = excluded.commission,
                    ts_opened = excluded.ts_opened,
                    ts_updated = MAX(positions.ts_updated, excluded.ts_updated)
                """,
                (
                    position_id,
                    instrument_id,
                    symbol,
                    side,
                    abs(float(qty)),
                    float(signed_qty),
                    mult_f,
                    float(avg_px_open),
                    mark_f,
                    notional,
                    upnl,
                    upnl_pct,
                    float(realized_pnl),
                    eff_comm,
                    int(ts_opened),
                    int(ts_updated),
                ),
            )
            self._conn.commit()

    def close_position(
        self,
        *,
        position_id: str,
        instrument_id: str,
        symbol: str,
        side: str,
        qty: float,
        avg_px_open: float,
        avg_px_close: float,
        realized_pnl: float,
        commission: float | None = None,
        ts_opened: int,
        ts_closed: int,
        duration_ns: int | None = None,
    ) -> None:
        """Delete open position and append closed round-trip trade without double-counting fees.

        NautilusTrader's ``PositionClosed.realized_pnl`` is already net of all position
        commissions, so ``net_pnl = realized_pnl`` and ``gross_pnl = realized_pnl + commission``.
        """
        rpnl_f = _as_double(realized_pnl, 0.0)
        dur = (
            int(duration_ns) if duration_ns is not None else max(0, int(ts_closed) - int(ts_opened))
        )
        with self._lock:
            if self._closed:
                return
            tracked_comm = self._open_pos_commissions.pop(position_id, 0.0)
            comm_f = _as_double(commission, tracked_comm)
            net_pnl = rpnl_f
            gross_pnl = rpnl_f + comm_f
            self._conn.execute("DELETE FROM positions WHERE position_id = ?", (position_id,))
            self._conn.execute(
                """
                INSERT OR IGNORE INTO trades (
                    position_id, instrument_id, symbol, side, qty,
                    avg_px_open, avg_px_close, gross_pnl, commission,
                    realized_pnl, net_pnl, ts_opened, ts_closed, duration_ns
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    position_id,
                    instrument_id,
                    symbol,
                    side,
                    abs(float(qty)),
                    float(avg_px_open),
                    float(avg_px_close),
                    gross_pnl,
                    comm_f,
                    rpnl_f,
                    net_pnl,
                    int(ts_opened),
                    int(ts_closed),
                    dur,
                ),
            )
            self._conn.commit()

    def update_mark_prices(self, marks: Mapping[str, float], *, ts_updated: int) -> int:
        """Mark open positions to market using latest prices. Returns count of updated rows."""
        if not marks:
            return 0
        with self._lock:
            if self._closed:
                return 0
            rows = self._conn.execute(
                "SELECT position_id, symbol, signed_qty, multiplier, avg_px_open FROM positions"
            ).fetchall()
            if not rows:
                return 0
            updates: list[tuple[float, float, float, float, int, str]] = []
            ts_i = int(ts_updated)
            for row in rows:
                sym = str(row["symbol"])
                raw_px = marks.get(sym)
                if raw_px is None:
                    continue
                mark_f = float(raw_px)
                if not math.isfinite(mark_f) or mark_f <= 0.0:
                    continue
                notional, upnl, upnl_pct = _compute_position_mtm(
                    signed_qty=float(row["signed_qty"]),
                    multiplier=float(row["multiplier"]),
                    avg_px_open=float(row["avg_px_open"]),
                    mark_px=mark_f,
                )
                updates.append((mark_f, notional, upnl, upnl_pct, ts_i, str(row["position_id"])))
            if not updates:
                return 0
            self._conn.executemany(
                """
                UPDATE positions
                SET mark_px = ?,
                    notional = ?,
                    unrealized_pnl = ?,
                    unrealized_pnl_pct = ?,
                    ts_updated = MAX(ts_updated, ?)
                WHERE position_id = ?
                """,
                updates,
            )
            self._conn.commit()
            return len(updates)

    def record_funding(self, rec: FundingSettlementRecord) -> None:
        """Persist an hourly funding settlement record idempotently (keyed by ``seq``)."""
        with self._lock:
            if self._closed:
                return
            self._conn.execute(
                """
                INSERT OR IGNORE INTO funding_settlements (
                    seq, ts_event, symbol, rate, signed_qty, mark_price,
                    cashflow, attributed_via_snapshot
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(rec.seq),
                    int(rec.ts_event),
                    str(rec.symbol),
                    float(rec.rate),
                    float(rec.signed_qty),
                    float(rec.mark_price),
                    float(rec.cashflow),
                    1 if rec.attributed_via_snapshot else 0,
                ),
            )
            self._conn.commit()

    def seed_initial_capital(
        self,
        capital: float,
        *,
        ts_event: int | None = None,
    ) -> bool:
        """Eagerly seed ``session_meta.initial_capital`` when currently unset (``<= 0.0``)."""
        cap_f = float(capital)
        if not math.isfinite(cap_f) or cap_f <= 0.0:
            return False
        ts_i = int(ts_event) if ts_event is not None else time.time_ns()
        with self._lock:
            if self._closed:
                return False
            cur = self._conn.execute(
                """
                UPDATE session_meta
                SET initial_capital = ?,
                    last_equity = COALESCE(last_equity, ?),
                    updated_at_ns = MAX(updated_at_ns, ?)
                WHERE id = 1 AND initial_capital <= 0.0
                """,
                (cap_f, cap_f, ts_i),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def record_capital_flow(
        self,
        *,
        ts_event: int,
        amount: float,
        source: str = "manual",
        note: str = "",
    ) -> int | None:
        """Record an external deposit (``amount > 0``) or withdrawal (``amount < 0``)."""
        amt_f = float(amount)
        if not math.isfinite(amt_f) or amt_f == 0.0:
            return None
        ts_i = int(ts_event)
        with self._lock:
            if self._closed:
                return None
            cur = self._conn.execute(
                """
                INSERT INTO capital_flows (ts_event, amount, source, note)
                VALUES (?, ?, ?, ?)
                """,
                (ts_i, amt_f, str(source), str(note)),
            )
            self._conn.execute(
                """
                UPDATE session_meta
                SET updated_at_ns = MAX(updated_at_ns, ?)
                WHERE id = 1
                """,
                (ts_i,),
            )
            self._conn.commit()
            return int(cur.lastrowid) if cur.lastrowid is not None else None

    def record_equity_snapshot(
        self,
        *,
        ts_event: int,
        equity: float,
        cash_balance: float | None = None,
        unrealized_pnl: float | None = None,
        realized_pnl: float | None = None,
        funding_pnl: float | None = None,
        open_positions: int | None = None,
    ) -> None:
        """Record or update an equity snapshot and sync ``session_meta.last_equity``."""
        eq_f = float(equity)
        if not math.isfinite(eq_f):
            return
        ts_i = int(ts_event)
        with self._lock:
            if self._closed:
                return
            if (
                unrealized_pnl is None
                or realized_pnl is None
                or funding_pnl is None
                or open_positions is None
            ):
                calc_rpnl, calc_upnl, calc_fund, calc_open = self._query_pnl_totals_locked()
                if open_positions is None:
                    open_positions = calc_open
                if unrealized_pnl is None:
                    unrealized_pnl = calc_upnl
                if realized_pnl is None:
                    realized_pnl = calc_rpnl
                if funding_pnl is None:
                    funding_pnl = calc_fund
            cash_f = _as_double(cash_balance, eq_f - float(unrealized_pnl))
            self._conn.execute(
                """
                INSERT INTO equity_snapshots (
                    ts_event, equity, cash_balance, unrealized_pnl,
                    realized_pnl, funding_pnl, open_positions
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ts_event) DO UPDATE SET
                    equity = excluded.equity,
                    cash_balance = excluded.cash_balance,
                    unrealized_pnl = excluded.unrealized_pnl,
                    realized_pnl = excluded.realized_pnl,
                    funding_pnl = excluded.funding_pnl,
                    open_positions = excluded.open_positions
                """,
                (
                    ts_i,
                    eq_f,
                    cash_f,
                    float(unrealized_pnl),
                    float(realized_pnl),
                    float(funding_pnl),
                    int(open_positions),
                ),
            )
            self._conn.execute(
                """
                UPDATE session_meta
                SET last_equity = ?,
                    initial_capital = CASE
                        WHEN initial_capital <= 0.0 AND ? > 0.0 THEN ?
                        ELSE initial_capital
                    END,
                    updated_at_ns = MAX(updated_at_ns, ?)
                WHERE id = 1
                """,
                (eq_f, eq_f, eq_f, ts_i),
            )
            self._conn.commit()

    def _query_pnl_totals_locked(self) -> tuple[float, float, float, int]:
        pos_row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(unrealized_pnl), 0.0), "
            "COALESCE(SUM(realized_pnl), 0.0) FROM positions"
        ).fetchone()
        trade_row = self._conn.execute("SELECT COALESCE(SUM(net_pnl), 0.0) FROM trades").fetchone()
        fund_row = self._conn.execute(
            "SELECT COALESCE(SUM(cashflow), 0.0) FROM funding_settlements"
        ).fetchone()
        open_cnt = int(pos_row[0]) if pos_row else 0
        upnl = float(pos_row[1]) if pos_row else 0.0
        open_rpnl = float(pos_row[2]) if pos_row else 0.0
        closed_rpnl = float(trade_row[0]) if trade_row else 0.0
        funding = float(fund_row[0]) if fund_row else 0.0
        return closed_rpnl + open_rpnl, upnl, funding, open_cnt

    def current_pnl_totals(self) -> tuple[float, float, float, int]:
        """Return ``(realized_pnl, unrealized_pnl, funding_pnl, open_positions)``."""
        with self._lock:
            return (0.0, 0.0, 0.0, 0) if self._closed else self._query_pnl_totals_locked()

    def compact_equity_snapshots(
        self,
        *,
        now_ns: int | None = None,
        raw_retention_ns: int = DEFAULT_EQUITY_RAW_RETENTION_SECS * 1_000_000_000,
        bucket_ns: int = DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS * 1_000_000_000,
        max_age_ns: int | None = None,
        wal_checkpoint: bool = True,
    ) -> int:
        """Downsample older ``equity_snapshots`` while preserving recent raw fidelity & drawdowns.

        Rows within ``raw_retention_ns`` (default: 7 days) of ``now_ns`` (or the latest recorded
        snapshot) are preserved at full resolution. Older rows are bucketed into fixed
        ``bucket_ns`` (default: 1 hour) windows, retaining each bucket's closing snapshot plus
        its intra-bucket minimum and maximum equity snapshots (collapsing to 1 row/bucket when
        equity is flat, at most 3 rows/bucket when equity moves) so multi-month ``ledger.db``
        files stay compact without distorting cross-bucket peaks, troughs, or max drawdown.

        Optional ``max_age_ns`` permanently prunes rows strictly older than
        ``anchor_ns - max_age_ns``. Runs a non-blocking ``PRAGMA wal_checkpoint(PASSIVE)`` when
        ``wal_checkpoint=True`` and at least one row was deleted.
        """
        if isinstance(raw_retention_ns, bool) or int(raw_retention_ns) < 0:
            raise ValueError(
                f"raw_retention_ns must be a non-negative integer, got {raw_retention_ns!r}."
            )
        if isinstance(bucket_ns, bool) or int(bucket_ns) <= 0:
            raise ValueError(f"bucket_ns must be a positive integer, got {bucket_ns!r}.")
        if max_age_ns is not None and (isinstance(max_age_ns, bool) or int(max_age_ns) <= 0):
            raise ValueError(f"max_age_ns must be a positive integer or None, got {max_age_ns!r}.")

        raw_ret = int(raw_retention_ns)
        bucket = int(bucket_ns)
        max_age = int(max_age_ns) if max_age_ns is not None else None

        with self._lock:
            if self._closed:
                return 0
            if now_ns is not None:
                anchor_ns = int(now_ns)
            else:
                row = self._conn.execute("SELECT MAX(ts_event) FROM equity_snapshots").fetchone()
                if row is None or row[0] is None:
                    return 0
                anchor_ns = int(row[0])

            deleted = 0
            if max_age is not None:
                age_cutoff = anchor_ns - max_age
                before = self._conn.total_changes
                self._conn.execute(
                    "DELETE FROM equity_snapshots WHERE ts_event < ?",
                    (age_cutoff,),
                )
                deleted += self._conn.total_changes - before

            cutoff_ns = anchor_ns - raw_ret
            before = self._conn.total_changes
            self._conn.execute(
                """
                WITH older AS (
                    SELECT ts_event, equity, (ts_event / ?) AS bucket_id
                    FROM equity_snapshots
                    WHERE ts_event < ?
                ),
                with_peak AS (
                    SELECT
                        ts_event,
                        equity,
                        bucket_id,
                        MAX(equity) OVER (
                            PARTITION BY bucket_id ORDER BY ts_event ASC
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                        ) AS run_peak
                    FROM older
                ),
                ranked AS (
                    SELECT
                        ts_event,
                        equity,
                        bucket_id,
                        run_peak,
                        ROW_NUMBER() OVER (
                            PARTITION BY bucket_id ORDER BY ts_event DESC
                        ) AS rn_last,
                        ROW_NUMBER() OVER (
                            PARTITION BY bucket_id ORDER BY equity ASC, ts_event ASC
                        ) AS rn_min,
                        ROW_NUMBER() OVER (
                            PARTITION BY bucket_id ORDER BY equity DESC, ts_event ASC
                        ) AS rn_max,
                        ROW_NUMBER() OVER (
                            PARTITION BY bucket_id
                            ORDER BY CASE
                                WHEN run_peak > 0.0 THEN (run_peak - equity) / run_peak
                                ELSE 0.0
                            END DESC,
                            ts_event ASC
                        ) AS rn_dd,
                        MIN(equity) OVER (PARTITION BY bucket_id) AS min_eq,
                        MAX(equity) OVER (PARTITION BY bucket_id) AS max_eq
                    FROM with_peak
                ),
                dd_trough AS (
                    SELECT bucket_id, ts_event AS trough_ts, run_peak AS peak_eq
                    FROM ranked
                    WHERE rn_dd = 1 AND run_peak > equity
                ),
                dd_peak AS (
                    SELECT r.bucket_id, MIN(r.ts_event) AS peak_ts
                    FROM ranked r
                    JOIN dd_trough d
                      ON r.bucket_id = d.bucket_id
                     AND r.ts_event < d.trough_ts
                     AND r.equity = d.peak_eq
                    GROUP BY r.bucket_id
                ),
                keep AS (
                    SELECT ts_event
                    FROM ranked
                    WHERE rn_last = 1
                       OR (min_eq < max_eq AND (rn_min = 1 OR rn_max = 1))
                       OR (rn_dd = 1 AND run_peak > equity)
                    UNION
                    SELECT peak_ts AS ts_event FROM dd_peak
                )
                DELETE FROM equity_snapshots
                WHERE ts_event < ?
                  AND ts_event NOT IN (SELECT ts_event FROM keep)
                """,
                (bucket, cutoff_ns, cutoff_ns),
            )
            deleted += self._conn.total_changes - before
            if deleted > 0:
                self._conn.commit()
                if wal_checkpoint:
                    with contextlib.suppress(sqlite3.Error):
                        self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            return deleted


# ---------------------------------------------------------------------------
# Strategy Lifecycle Observer (attached to NaughtyStrategy in paper/live only)
# ---------------------------------------------------------------------------


class LiveLedgerObserver:
    """Forwards ``NaughtyStrategy`` fill and position lifecycle callbacks into ``LiveLedger``."""

    __slots__ = (
        "_add_funding_to_equity",
        "_funding_ledger",
        "_ledger",
        "_symbol_by_inst_id",
        "_symbol_by_inst_id_str",
    )

    def __init__(
        self,
        ledger: LiveLedger,
        *,
        symbol_by_inst_id: Mapping[InstrumentId, str],
        funding_ledger: FundingLedgerFSM | None = None,
        add_funding_to_equity: bool = True,
    ) -> None:
        self._ledger = ledger
        self._symbol_by_inst_id = dict(symbol_by_inst_id)
        self._symbol_by_inst_id_str = {str(k): v for k, v in symbol_by_inst_id.items()}
        self._funding_ledger = funding_ledger
        self._add_funding_to_equity = bool(add_funding_to_equity)

    def _resolve_symbol(self, instrument_id: InstrumentId) -> str:
        if (sym := self._symbol_by_inst_id.get(instrument_id)) is not None:
            return sym
        iid_str = str(instrument_id)
        return self._symbol_by_inst_id_str.get(iid_str, iid_str)

    @staticmethod
    def _instrument_multiplier(strategy: NaughtyStrategy, instrument_id: InstrumentId) -> float:
        with contextlib.suppress(RuntimeError, AttributeError):
            inst = strategy.cache.instrument(instrument_id)
            if inst is not None and (mult := getattr(inst, "multiplier", None)) is not None:
                val = _as_double(mult, 1.0)
                if val > 0.0:
                    return val
        return 1.0

    @staticmethod
    def _position_commission(strategy: NaughtyStrategy, position_id: Any) -> float | None:
        with contextlib.suppress(RuntimeError, AttributeError):
            pos = strategy.cache.position(position_id)
            if pos is not None:
                comms = pos.commissions()
                if comms:
                    return sum(_as_double(m, 0.0) for m in comms)
        return None

    def _snapshot_equity(self, strategy: NaughtyStrategy, ts_event: int) -> None:
        with contextlib.suppress(RuntimeError, AttributeError):
            eq = strategy._valuation.compute_portfolio_equity(
                portfolio=strategy.portfolio,
                cache=strategy.cache,
                is_live=True,
                tape=strategy._tape,
                precomp=strategy._precomp,
            )
            if math.isfinite(eq):
                funding_pnl = (
                    float(self._funding_ledger.cumulative_funding)
                    if self._funding_ledger is not None
                    else 0.0
                )
                eff_eq = (
                    eq + funding_pnl
                    if (
                        self._add_funding_to_equity
                        and strategy._valuation.allocated_capital is None
                    )
                    else eq
                )
                self._ledger.record_equity_snapshot(
                    ts_event=ts_event,
                    equity=eff_eq,
                    funding_pnl=funding_pnl if self._funding_ledger is not None else None,
                )

    def on_order_filled(self, event: OrderFilled, *, strategy: NaughtyStrategy) -> None:
        iid = event.instrument_id
        sym = self._resolve_symbol(iid)
        mult = self._instrument_multiplier(strategy, iid)
        comm = event.commission
        comm_val = _as_double(comm, 0.0)
        comm_ccy = str(comm.currency) if comm is not None else str(event.currency)
        pos_id = str(event.position_id) if event.position_id is not None else None
        self._ledger.record_fill(
            event_id=str(event.event_id),
            trade_id=str(event.trade_id),
            client_order_id=str(event.client_order_id),
            venue_order_id=str(event.venue_order_id),
            position_id=pos_id,
            instrument_id=str(iid),
            symbol=sym,
            side=_normalize_order_side(event.order_side),
            order_type=_normalize_order_side(event.order_type),
            liquidity_side=_normalize_order_side(event.liquidity_side),
            qty=_as_double(event.last_qty, 0.0),
            price=_as_double(event.last_px, 0.0),
            commission=comm_val,
            commission_currency=comm_ccy,
            ts_event=int(event.ts_event),
            multiplier=mult,
        )

    def _upsert_position_event(
        self,
        event: PositionOpened | PositionChanged,
        *,
        strategy: NaughtyStrategy,
        ts_opened: int,
    ) -> None:
        iid = event.instrument_id
        sym = self._resolve_symbol(iid)
        mult = self._instrument_multiplier(strategy, iid)
        sqty = _as_double(event.signed_qty, 0.0)
        avg_open = _as_double(event.avg_px_open, 0.0)
        mark_px = _as_double(event.last_px, avg_open)
        comm = self._position_commission(strategy, event.position_id)
        ts_ev = int(event.ts_event)
        self._ledger.upsert_position(
            position_id=str(event.position_id),
            instrument_id=str(iid),
            symbol=sym,
            side=_normalize_position_side(event.side, signed_qty=sqty),
            qty=_as_double(event.quantity, abs(sqty)),
            signed_qty=sqty,
            avg_px_open=avg_open,
            mark_px=mark_px if mark_px > 0.0 else avg_open,
            realized_pnl=_as_double(event.realized_pnl, 0.0),
            commission=comm,
            ts_opened=ts_opened,
            ts_updated=ts_ev,
            multiplier=mult,
        )
        self._snapshot_equity(strategy, ts_ev)

    def on_position_opened(self, event: PositionOpened, *, strategy: NaughtyStrategy) -> None:
        self._upsert_position_event(event, strategy=strategy, ts_opened=int(event.ts_event))

    def on_position_changed(self, event: PositionChanged, *, strategy: NaughtyStrategy) -> None:
        self._upsert_position_event(event, strategy=strategy, ts_opened=int(event.ts_opened))

    def on_position_closed(self, event: PositionClosed, *, strategy: NaughtyStrategy) -> None:
        iid = event.instrument_id
        sym = self._resolve_symbol(iid)
        comm = self._position_commission(strategy, event.position_id)
        ts_opened = int(event.ts_opened)
        ts_closed = int(event.ts_closed) if event.ts_closed is not None else int(event.ts_event)
        raw_dur = getattr(event, "duration", None)
        dur_ns = int(raw_dur) if raw_dur is not None else max(0, ts_closed - ts_opened)
        avg_open = _as_double(event.avg_px_open, 0.0)
        avg_close = _as_double(event.avg_px_close, _as_double(event.last_px, avg_open))
        self._ledger.close_position(
            position_id=str(event.position_id),
            instrument_id=str(iid),
            symbol=sym,
            side=_normalize_position_side(event.entry),
            qty=_as_double(event.peak_qty, _as_double(event.last_qty, 0.0)),
            avg_px_open=avg_open,
            avg_px_close=avg_close,
            realized_pnl=_as_double(event.realized_pnl, 0.0),
            commission=comm,
            ts_opened=ts_opened,
            ts_closed=ts_closed,
            duration_ns=dur_ns,
        )
        self._snapshot_equity(strategy, ts_closed)


# ---------------------------------------------------------------------------
# Concurrent Read-Only Query API + CSV Export
# ---------------------------------------------------------------------------


class LiveLedgerReader:
    """Concurrent read-only SQLite WAL reader for ``naughty report`` and analytics."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Ledger database not found: {self.path}")
        self._conn = _connect_readonly(self.path)
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def meta(self) -> SessionMetaRecord | None:
        row = self._conn.execute("SELECT * FROM session_meta WHERE id = 1").fetchone()
        if row is None:
            return None
        return SessionMetaRecord(
            run_name=str(row["run_name"]),
            mode=str(row["mode"]),
            strategy_name=str(row["strategy_name"]),
            trader_id=str(row["trader_id"]),
            timeframe=str(row["timeframe"]),
            environment=str(row["environment"]),
            symbols=tuple(json.loads(str(row["symbols_json"]))),
            reference_symbols=tuple(json.loads(str(row["reference_symbols_json"]))),
            initial_capital=float(row["initial_capital"]),
            quote_currency=str(row["quote_currency"]),
            started_at_ns=int(row["started_at_ns"]),
            updated_at_ns=int(row["updated_at_ns"]),
            stopped_at_ns=int(row["stopped_at_ns"]) if row["stopped_at_ns"] is not None else None,
            last_equity=float(row["last_equity"]) if row["last_equity"] is not None else None,
        )

    def positions(self) -> tuple[PositionRecord, ...]:
        rows = self._conn.execute(
            "SELECT * FROM positions ORDER BY symbol ASC, ts_opened ASC"
        ).fetchall()
        return tuple(PositionRecord(*r) for r in rows)

    def trades(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
        limit: int | None = None,
        newest_first: bool = True,
    ) -> tuple[TradeRecord, ...]:
        where, params = _time_clause("ts_closed", start_ns, end_ns)
        order = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM trades {where} ORDER BY ts_closed {order}, id {order}"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return tuple(TradeRecord(*r) for r in rows)

    def fills(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
        limit: int | None = None,
    ) -> tuple[FillRecord, ...]:
        where, params = _time_clause("ts_event", start_ns, end_ns)
        sql = f"SELECT * FROM fills {where} ORDER BY ts_event ASC, id ASC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return tuple(FillRecord(*r) for r in rows)

    def funding_settlements(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> tuple[FundingRecord, ...]:
        where, params = _time_clause("ts_event", start_ns, end_ns)
        rows = self._conn.execute(
            f"SELECT * FROM funding_settlements {where} ORDER BY ts_event ASC, seq ASC",
            params,
        ).fetchall()
        return tuple(FundingRecord(*r[:-1], bool(r[-1])) for r in rows)

    def schema_version(self) -> int:
        row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row is not None else 0

    def _has_table(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone()
        return row is not None

    def capital_flows(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> tuple[CapitalFlowRecord, ...]:
        if not self._has_table("capital_flows"):
            return ()
        where, params = _time_clause("ts_event", start_ns, end_ns)
        rows = self._conn.execute(
            f"SELECT * FROM capital_flows {where} ORDER BY ts_event ASC, id ASC",
            params,
        ).fetchall()
        return tuple(CapitalFlowRecord(*r) for r in rows)

    def equity_snapshots(
        self,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> tuple[EquitySnapshotRecord, ...]:
        where, params = _time_clause("ts_event", start_ns, end_ns)
        rows = self._conn.execute(
            f"SELECT * FROM equity_snapshots {where} ORDER BY ts_event ASC",
            params,
        ).fetchall()
        return tuple(EquitySnapshotRecord(*r) for r in rows)

    def _latest_equity(self, ts_ns: int, *, inclusive: bool) -> EquitySnapshotRecord | None:
        op = "<=" if inclusive else "<"
        row = self._conn.execute(
            f"SELECT * FROM equity_snapshots WHERE ts_event {op} ? ORDER BY ts_event DESC LIMIT 1",
            (int(ts_ns),),
        ).fetchone()
        return EquitySnapshotRecord(*row) if row is not None else None

    def latest_equity_before(self, ts_ns: int) -> EquitySnapshotRecord | None:
        """Return the latest equity snapshot strictly preceding ``ts_ns``."""
        return self._latest_equity(ts_ns, inclusive=False)

    def latest_equity_at_or_before(self, ts_ns: int) -> EquitySnapshotRecord | None:
        """Return the latest equity snapshot at or preceding ``ts_ns``."""
        return self._latest_equity(ts_ns, inclusive=True)

    def latest_activity_ts_ns(self) -> int | None:
        """Return the latest recorded timestamp across ledger tables and session metadata."""
        candidates: list[int] = []
        meta = self.meta()
        if meta is not None:
            if meta.stopped_at_ns is not None:
                candidates.append(meta.stopped_at_ns)
            candidates.append(meta.updated_at_ns)
        queries = [
            "SELECT MAX(ts_event) FROM equity_snapshots",
            "SELECT MAX(ts_closed) FROM trades",
            "SELECT MAX(ts_event) FROM fills",
            "SELECT MAX(ts_event) FROM funding_settlements",
            "SELECT MAX(ts_updated) FROM positions",
        ]
        if self._has_table("capital_flows"):
            queries.append("SELECT MAX(ts_event) FROM capital_flows")
        for query in queries:
            row = self._conn.execute(query).fetchone()
            if row is not None and row[0] is not None:
                candidates.append(int(row[0]))
        return max(candidates) if candidates else None

    def query_report(
        self,
        *,
        duration_ns: int | None = None,
        anchor_end_ns: int | None = None,
    ) -> LedgerReport:
        """Compute full-session or trailing-window ``LedgerReport`` with PnL & risk statistics."""
        meta = self.meta()
        window_start_ns: int | None = None
        window_end_ns: int | None = None
        if duration_ns is not None:
            if duration_ns <= 0:
                raise ValueError(f"duration_ns must be > 0, got {duration_ns!r}.")
            if anchor_end_ns is not None:
                window_end_ns = int(anchor_end_ns)
            elif meta is not None and meta.stopped_at_ns is not None:
                window_end_ns = meta.stopped_at_ns
            else:
                window_end_ns = self.latest_activity_ts_ns() or time.time_ns()
            window_start_ns = window_end_ns - int(duration_ns)

        positions = self.positions()
        trades = self.trades(start_ns=window_start_ns, end_ns=window_end_ns, newest_first=True)
        fills = self.fills(start_ns=window_start_ns, end_ns=window_end_ns)
        funding_recs = self.funding_settlements(start_ns=window_start_ns, end_ns=window_end_ns)
        snapshots = self.equity_snapshots(start_ns=window_start_ns, end_ns=window_end_ns)
        flows = self.capital_flows(start_ns=window_start_ns, end_ns=window_end_ns)

        capital = meta.initial_capital if meta is not None else 0.0
        closed_realized = sum(t.net_pnl for t in trades)
        if duration_ns is None:
            open_realized = sum(p.realized_pnl for p in positions)
        else:
            assert window_start_ns is not None and window_end_ns is not None
            open_realized = sum(
                p.realized_pnl for p in positions if window_start_ns <= p.ts_opened <= window_end_ns
            )
        realized_pnl = closed_realized + open_realized
        unrealized_pnl = sum(p.unrealized_pnl for p in positions)
        funding_pnl = sum(f.cashflow for f in funding_recs)
        fees = sum(f.commission for f in fills)
        net_pnl = realized_pnl + unrealized_pnl + funding_pnl
        net_capital_flows = sum(cf.amount for cf in flows)

        if snapshots:
            equity = snapshots[-1].equity
        elif (
            window_end_ns is not None
            and (prior_end := self.latest_equity_at_or_before(window_end_ns)) is not None
        ):
            equity = prior_end.equity
        elif meta is not None and meta.last_equity is not None:
            equity = meta.last_equity
        else:
            equity = capital + net_capital_flows + net_pnl

        fallback_capital = (
            capital
            if capital > 0.0
            else (snapshots[0].equity if snapshots and snapshots[0].equity > 0.0 else 0.0)
        )
        if duration_ns is not None and window_start_ns is not None:
            pre_snap = self.latest_equity_before(window_start_ns)
            base_capital = (
                pre_snap.equity
                if pre_snap is not None and pre_snap.equity > 0.0
                else fallback_capital
            )
            dd_initial_peak = base_capital if base_capital > 0.0 else None
        else:
            base_capital = fallback_capital
            dd_initial_peak = capital if capital > 0.0 else None
        inv_cap = (1.0 / base_capital) if base_capital > 0.0 else 0.0

        wins = [t.net_pnl for t in trades if t.net_pnl > 0.0]
        losses = [t.net_pnl for t in trades if t.net_pnl < 0.0]
        closed_count = len(trades)
        win_rate = (len(wins) / closed_count) if closed_count > 0 else 0.0
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        if gross_loss > 1e-12:
            profit_factor = gross_win / gross_loss
        elif gross_win > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        max_dd = _compute_max_drawdown(
            snapshots, initial_peak=dd_initial_peak, capital_flows=flows
        )

        summary = LedgerSummary(
            capital=capital,
            equity=equity,
            realized_pnl=realized_pnl,
            realized_pnl_pct=realized_pnl * inv_cap,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl * inv_cap,
            funding_pnl=funding_pnl,
            funding_pnl_pct=funding_pnl * inv_cap,
            fees=fees,
            net_pnl=net_pnl,
            net_pnl_pct=net_pnl * inv_cap,
            closed_trades=closed_count,
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate=win_rate,
            profit_factor=profit_factor,
            max_drawdown=max_dd,
            open_positions=len(positions),
            fill_count=len(fills),
            funding_count=len(funding_recs),
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            net_capital_flows=net_capital_flows,
        )
        return LedgerReport(
            meta=meta,
            summary=summary,
            positions=positions,
            trades=trades,
            fills=fills,
            funding_settlements=funding_recs,
            equity_snapshots=snapshots,
            capital_flows=flows,
        )

    def export_csv(
        self,
        out_dir: str | Path,
        *,
        duration_ns: int | None = None,
        anchor_end_ns: int | None = None,
    ) -> dict[str, Path]:
        """Export summary, positions, trades, fills, and equity CSV files to ``out_dir``."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        report = self.query_report(duration_ns=duration_ns, anchor_end_ns=anchor_end_ns)

        summary_row: dict[str, Any] = {}
        if report.meta is not None:
            summary_row.update(
                {
                    "run_name": report.meta.run_name,
                    "mode": report.meta.mode,
                    "strategy_name": report.meta.strategy_name,
                    "trader_id": report.meta.trader_id,
                    "timeframe": report.meta.timeframe,
                    "environment": report.meta.environment,
                    "symbols": ",".join(report.meta.symbols),
                    "quote_currency": report.meta.quote_currency,
                    "started_at_ns": report.meta.started_at_ns,
                    "stopped_at_ns": report.meta.stopped_at_ns,
                }
            )
        summary_row.update(asdict(report.summary))

        exports: tuple[tuple[str, tuple[str, ...], Sequence[dict[str, Any]]], ...] = (
            ("summary", tuple(summary_row.keys()), [summary_row]),
            (
                "positions",
                PositionRecord.__slots__,
                [asdict(p) for p in report.positions],
            ),
            (
                "trades",
                TradeRecord.__slots__,
                [asdict(t) for t in reversed(report.trades)],
            ),
            (
                "fills",
                FillRecord.__slots__,
                [asdict(f) for f in report.fills],
            ),
            (
                "equity",
                EquitySnapshotRecord.__slots__,
                [asdict(e) for e in report.equity_snapshots],
            ),
        )

        written: dict[str, Path] = {}
        for stem, fieldnames, rows in exports:
            csv_path = target_dir / f"{stem}.csv"
            with csv_path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            written[stem] = csv_path
        return written


__all__ = [
    "DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS",
    "DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS",
    "DEFAULT_EQUITY_RAW_RETENTION_SECS",
    "DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS",
    "LEDGER_FILENAME",
    "LEDGER_SCHEMA_VERSION",
    "CapitalFlowRecord",
    "EquitySnapshotRecord",
    "FillRecord",
    "FundingRecord",
    "LedgerReport",
    "LedgerSummary",
    "LiveLedger",
    "LiveLedgerObserver",
    "LiveLedgerReader",
    "PositionRecord",
    "SessionMetaRecord",
    "TradeRecord",
]
