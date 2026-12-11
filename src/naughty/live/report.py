"""Zero-dependency ANSI/Unicode table renderer, fleet status, logs, and ``naughty report``."""

import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Final, Literal, TextIO
lazy import contextlib
lazy import math
lazy import time
lazy import unicodedata
lazy from collections.abc import Collection, Mapping, Sequence
lazy from dataclasses import asdict
lazy from datetime import UTC, datetime
lazy from pathlib import Path

from naughty.live.service import RunStatus
lazy from naughty.live.ledger import (
    LEDGER_FILENAME,
    LedgerReport,
    LiveLedgerReader,
    PositionRecord,
    TradeRecord,
)
lazy from naughty.live.service import (
    CommandRunner,
    RunInspection,
    default_runs_root,
    inspect_run_status,
    list_runs,
)
lazy from naughty.live.state import EVENTS_FILENAME

type ReportSection = Literal["all", "summary", "positions", "trades"]
type CellAlign = Literal["left", "right"]

_ANSI_RESET: Final[str] = "\033[0m"
_ANSI_BOLD: Final[str] = "\033[1m"
_ANSI_DIM: Final[str] = "\033[2m"
_ANSI_RED: Final[str] = "\033[31m"
_ANSI_GREEN: Final[str] = "\033[32m"
_ANSI_YELLOW: Final[str] = "\033[33m"
_ANSI_CYAN: Final[str] = "\033[36m"

_ANSI_SGR_RE: Final[re.Pattern[str]] = re.compile(r"\x1b\[[0-9;]*m")
_STATUS_COLORS: Final[frozendict[RunStatus, str]] = frozendict(
    {
        RunStatus.RUNNING: f"{_ANSI_BOLD}{_ANSI_GREEN}",
        RunStatus.STOPPED: _ANSI_CYAN,
        RunStatus.STALE: f"{_ANSI_BOLD}{_ANSI_YELLOW}",
        RunStatus.UNKNOWN: f"{_ANSI_BOLD}{_ANSI_RED}",
    }
)


# ---------------------------------------------------------------------------
# Terminal Capabilities & ANSI-Aware Table Renderer
# ---------------------------------------------------------------------------


def use_color(stream: TextIO | None = None) -> bool:
    """Respect ``PYTHON_COLORS``, ``NO_COLOR``, ``FORCE_COLOR``, ``TERM=dumb``, and TTY status."""
    if (py_colors := os.environ.get("PYTHON_COLORS")) == "0":
        return False
    if py_colors == "1":
        return True
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    target = sys.stdout if stream is None else stream
    return os.environ.get("TERM", "").lower() != "dumb" and target.isatty()


def supports_unicode(stream: TextIO | None = None) -> bool:
    """Return ``True`` when ``stream`` encoding is UTF-8, otherwise fall back to ASCII."""
    target = sys.stdout if stream is None else stream
    enc = (getattr(target, "encoding", None) or "").lower().replace("_", "-")
    return enc in {"utf-8", "utf8"}


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR escape sequences from ``text``."""
    return _ANSI_SGR_RE.sub("", text)


def display_width(text: str) -> int:
    """Compute visible terminal column width of ``text``, ignoring ANSI SGR codes."""
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        for ch in strip_ansi(text)
        if not unicodedata.combining(ch)
    )


def pad_cell(text: str, width: int, align: CellAlign = "left") -> str:
    """Pad ``text`` to exact visible ``width`` preserving embedded ANSI color codes."""
    pad = max(0, width - display_width(text))
    return f"{' ' * pad}{text}" if align == "right" else f"{text}{' ' * pad}"


def _paint(text: str, code: str, *, color: bool) -> str:
    return f"{code}{text}{_ANSI_RESET}" if color else text


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    alignments: Sequence[CellAlign] | None = None,
    unicode: bool = True,
    color: bool = False,
) -> str:
    """Render an aligned Unicode box-drawing (or ASCII fallback) table with ANSI-safe widths."""
    ncols = len(headers)
    if ncols == 0:
        return ""
    aligns: tuple[CellAlign, ...] = (
        tuple(alignments) if alignments is not None else ("left",) * ncols
    )
    if len(aligns) != ncols:
        raise ValueError(f"alignments length {len(aligns)} must match headers length {ncols}.")

    widths = [display_width(h) for h in headers]
    for row in rows:
        for i in range(min(ncols, len(row))):
            if (w := display_width(row[i])) > widths[i]:
                widths[i] = w

    tl, tm, tr, ml, mm, mr, bl, bm, br, hz, vt = (
        ("┌", "┬", "┐", "├", "┼", "┤", "└", "┴", "┘", "─", "│")
        if unicode
        else ("+", "+", "+", "+", "+", "+", "+", "+", "+", "-", "|")
    )

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join(hz * (w + 2) for w in widths) + right

    def _row_line(cells: Sequence[str], *, is_header: bool = False) -> str:
        formatted: list[str] = []
        for i in range(ncols):
            raw = cells[i] if i < len(cells) else ""
            styled = _paint(raw, _ANSI_BOLD, color=color) if is_header else raw
            formatted.append(f" {pad_cell(styled, widths[i], aligns[i])} ")
        return vt + vt.join(formatted) + vt

    lines = [_rule(tl, tm, tr), _row_line(headers, is_header=True), _rule(ml, mm, mr)]
    lines.extend(_row_line(row) for row in rows)
    lines.append(_rule(bl, bm, br))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------


def _fmt_utc_ts(ts_ns: int) -> str:
    secs = ts_ns / 1_000_000_000.0
    return datetime.fromtimestamp(secs, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_duration_compact(duration_ns: int) -> str:
    total_secs = max(0, int(duration_ns // 1_000_000_000))
    days, rem = divmod(total_secs, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {minutes}m" if minutes else f"{days}d {hours}h"
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _fmt_usd(val: float, *, signed: bool = False) -> str:
    if not math.isfinite(val):
        return "n/a"
    sign = "+" if (signed and val > 0.0) else ("-" if val < 0.0 else "")
    return f"{sign}${abs(val):,.2f}"


def _fmt_pct(ratio: float, *, signed: bool = False) -> str:
    if not math.isfinite(ratio):
        return "n/a"
    pct = ratio * 100.0
    return f"{pct:+.2f}%" if signed else f"{pct:.2f}%"


def _fmt_price(px: float) -> str:
    if not math.isfinite(px):
        return "n/a"
    apx = abs(px)
    if apx >= 1_000.0:
        return f"{px:,.2f}"
    if apx >= 1.0:
        return f"{px:,.4f}"
    return f"{px:,.6f}"


def _fmt_qty(qty: float) -> str:
    if not math.isfinite(qty):
        return "n/a"
    text = f"{qty:,.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _color_pnl(text: str, value: float, *, color: bool, bold: bool = False) -> str:
    if not color or not math.isfinite(value) or abs(value) <= 1e-12:
        return _paint(text, _ANSI_BOLD, color=color and bold)
    code = _ANSI_GREEN if value > 0.0 else _ANSI_RED
    if bold:
        code = f"{_ANSI_BOLD}{code}"
    return _paint(text, code, color=True)


def _color_side(side: str, *, color: bool) -> str:
    upper = side.upper()
    if upper in ("LONG", "BUY"):
        return _paint(upper, _ANSI_GREEN, color=color)
    if upper in ("SHORT", "SELL"):
        return _paint(upper, _ANSI_RED, color=color)
    return upper


def _color_status(status: RunStatus, *, color: bool) -> str:
    return _paint(status.value.upper(), _STATUS_COLORS[status], color=color)


def _parse_iso_to_ns(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt_utc - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


# ---------------------------------------------------------------------------
# Report Payload & Rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunReportData:
    """Combined status inspection, ledger report, and optional CSV export paths."""

    inspection: RunInspection
    ledger: LedgerReport
    duration_spec: str | None = None
    uptime_ns: int = 0
    exported_csv: dict[str, Path] | None = None


def build_run_report(
    state_dir: str | Path,
    *,
    duration_spec: str | None = None,
    duration_ns: int | None = None,
    export_csv_dir: str | Path | None = None,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
    now_ns: int | None = None,
) -> RunReportData:
    """Inspect run status and query ``<state_dir>/ledger.db`` (optionally exporting CSVs)."""
    inspection = inspect_run_status(
        state_dir,
        systemd_dir=systemd_dir,
        command_runner=command_runner,
    )
    db_path = inspection.state_dir / LEDGER_FILENAME
    eff_now_ns = int(now_ns) if now_ns is not None else time.time_ns()

    manifest_stop_ns = (
        _parse_iso_to_ns(inspection.manifest.stopped_at_utc)
        if inspection.manifest is not None
        else None
    )
    with LiveLedgerReader(db_path) as reader:
        meta = reader.meta()
        known_end_ns: int | None = (
            eff_now_ns
            if inspection.status is RunStatus.RUNNING
            else (
                meta.stopped_at_ns
                if meta is not None and meta.stopped_at_ns is not None
                else manifest_stop_ns
            )
        )
        anchor_end_ns = (
            (
                known_end_ns
                if known_end_ns is not None
                else (reader.latest_activity_ts_ns() or eff_now_ns)
            )
            if duration_ns is not None
            else None
        )
        ledger_report = reader.query_report(
            duration_ns=duration_ns,
            anchor_end_ns=anchor_end_ns,
        )
        exported = (
            reader.export_csv(
                export_csv_dir,
                duration_ns=duration_ns,
                anchor_end_ns=anchor_end_ns,
            )
            if export_csv_dir is not None
            else None
        )

    started_ns: int | None = meta.started_at_ns if meta is not None else None
    if started_ns is None and inspection.manifest is not None:
        started_ns = _parse_iso_to_ns(inspection.manifest.started_at_utc)
    end_ref_ns = (
        known_end_ns
        if known_end_ns is not None
        else (meta.updated_at_ns if meta is not None else eff_now_ns)
    )
    uptime_ns = max(0, end_ref_ns - started_ns) if started_ns is not None else 0

    return RunReportData(
        inspection=inspection,
        ledger=ledger_report,
        duration_spec=duration_spec,
        uptime_ns=uptime_ns,
        exported_csv=exported,
    )


def _fmt_pnl_pair(val: float, pct: float) -> str:
    return f"{_fmt_usd(val, signed=True)} ({_fmt_pct(pct, signed=True)})"


def _format_summary_section(data: RunReportData, *, unicode: bool, color: bool) -> str:
    insp = data.inspection
    summ = data.ledger.summary
    src = data.ledger.meta or insp.manifest

    run_name = insp.name
    mode = (src.mode if src else "unknown").upper()
    strategy_name = src.strategy_name if src else "n/a"
    timeframe = src.timeframe if src else "n/a"
    if data.duration_spec is not None and summ.window_start_ns is not None and summ.window_end_ns:
        window_str = (
            f"Last {data.duration_spec} "
            f"({_fmt_utc_ts(summ.window_start_ns)} .. {_fmt_utc_ts(summ.window_end_ns)} UTC)"
        )
    else:
        window_str = "Full session"

    pf_str = "inf" if math.isinf(summ.profit_factor) else f"{summ.profit_factor:.2f}"
    realized_txt = _fmt_pnl_pair(summ.realized_pnl, summ.realized_pnl_pct)
    unreal_txt = _fmt_pnl_pair(summ.unrealized_pnl, summ.unrealized_pnl_pct)
    funding_txt = _fmt_pnl_pair(summ.funding_pnl, summ.funding_pnl_pct)
    net_txt = _fmt_pnl_pair(summ.net_pnl, summ.net_pnl_pct)

    rows = [
        ("Name", _paint(run_name, _ANSI_BOLD, color=color)),
        ("Status", _color_status(insp.status, color=color)),
        ("Mode", mode),
        ("Strategy", strategy_name),
        ("Timeframe", timeframe),
        ("Window", window_str),
        ("Uptime", _fmt_duration_compact(data.uptime_ns)),
        ("Capital", _fmt_usd(summ.capital)),
        *(
            (("Capital Flows", _fmt_usd(summ.net_capital_flows, signed=True)),)
            if abs(summ.net_capital_flows) > 1e-9
            else ()
        ),
        ("Equity", _paint(_fmt_usd(summ.equity), _ANSI_BOLD, color=color)),
        ("Realized PnL", _color_pnl(realized_txt, summ.realized_pnl, color=color)),
        ("Unrealized PnL", _color_pnl(unreal_txt, summ.unrealized_pnl, color=color)),
        ("Funding PnL", _color_pnl(funding_txt, summ.funding_pnl, color=color)),
        ("Fees", _fmt_usd(summ.fees)),
        ("Net PnL", _color_pnl(net_txt, summ.net_pnl, color=color, bold=True)),
        ("Closed Trades", f"{summ.closed_trades}"),
        ("Win Rate", _fmt_pct(summ.win_rate)),
        ("Profit Factor", pf_str),
        ("Max Drawdown", _fmt_pct(summ.max_drawdown)),
    ]
    heading = _paint("Run & PnL Summary", _ANSI_BOLD, color=color)
    table = render_table(
        ("Metric", "Value"),
        rows,
        alignments=("left", "right"),
        unicode=unicode,
        color=color,
    )
    return f"{heading}\n{table}"


def _format_positions_section(
    positions: Sequence[PositionRecord],
    *,
    unicode: bool,
    color: bool,
) -> str:
    heading = _paint(f"Open Positions ({len(positions)})", _ANSI_BOLD, color=color)
    if not positions:
        return f"{heading}\n{_paint('  (no open positions)', _ANSI_DIM, color=color)}"
    rows = [
        (
            pos.symbol,
            _color_side(pos.side, color=color),
            _fmt_qty(pos.qty),
            _fmt_price(pos.avg_px_open),
            _fmt_price(pos.mark_px),
            _fmt_usd(pos.notional),
            _color_pnl(_fmt_usd(pos.unrealized_pnl, signed=True), pos.unrealized_pnl, color=color),
            _color_pnl(
                _fmt_pct(pos.unrealized_pnl_pct, signed=True),
                pos.unrealized_pnl_pct,
                color=color,
            ),
        )
        for pos in positions
    ]
    table = render_table(
        ("Symbol", "Side", "Qty", "Entry Px", "Mark Px", "Notional", "uPnL", "uPnL %"),
        rows,
        alignments=("left", "left", "right", "right", "right", "right", "right", "right"),
        unicode=unicode,
        color=color,
    )
    return f"{heading}\n{table}"


def _format_trades_section(
    trades: Sequence[TradeRecord],
    *,
    limit: int,
    unicode: bool,
    color: bool,
) -> str:
    total = len(trades)
    shown = trades[:limit] if limit > 0 else trades
    heading = _paint(f"Closed Trades ({total})", _ANSI_BOLD, color=color)
    if not shown:
        return f"{heading}\n{_paint('  (no closed trades)', _ANSI_DIM, color=color)}"
    rows = [
        (
            _fmt_utc_ts(tr.ts_closed),
            tr.symbol,
            _color_side(tr.side, color=color),
            _fmt_qty(tr.qty),
            _fmt_price(tr.avg_px_open),
            _fmt_price(tr.avg_px_close),
            _fmt_usd(tr.commission),
            _color_pnl(_fmt_usd(tr.net_pnl, signed=True), tr.net_pnl, color=color),
            _fmt_duration_compact(tr.duration_ns),
        )
        for tr in shown
    ]
    table = render_table(
        ("Closed (UTC)", "Symbol", "Side", "Qty", "Entry", "Exit", "Fees", "Net PnL", "Hold"),
        rows,
        alignments=("left", "left", "left", "right", "right", "right", "right", "right", "right"),
        unicode=unicode,
        color=color,
    )
    out = f"{heading}\n{table}"
    if limit > 0 and total > limit:
        note = _paint(
            f"Showing {len(shown)} of {total} closed trades (use --limit 0 to show all).",
            _ANSI_DIM,
            color=color,
        )
        out = f"{out}\n{note}"
    return out


def format_run_report(
    data: RunReportData,
    *,
    section: ReportSection = "all",
    limit: int = 20,
    unicode: bool | None = None,
    color: bool | None = None,
    stream: TextIO | None = None,
) -> str:
    """Format ``RunReportData`` into human-readable ANSI/Unicode (or ASCII) tables."""
    eff_unicode = supports_unicode(stream) if unicode is None else unicode
    eff_color = use_color(stream) if color is None else color

    blocks: list[str] = []
    if section in ("all", "summary"):
        blocks.append(_format_summary_section(data, unicode=eff_unicode, color=eff_color))
    if section in ("all", "positions"):
        blocks.append(
            _format_positions_section(data.ledger.positions, unicode=eff_unicode, color=eff_color)
        )
    if section in ("all", "trades"):
        blocks.append(
            _format_trades_section(
                data.ledger.trades, limit=limit, unicode=eff_unicode, color=eff_color
            )
        )
    if data.exported_csv:
        out_dir = next(iter(data.exported_csv.values())).parent
        csv_names = ", ".join(sorted(p.name for p in data.exported_csv.values()))
        blocks.append(
            _paint(
                f"Exported CSV files ({csv_names}) to {out_dir}",
                _ANSI_CYAN,
                color=eff_color,
            )
        )
    return "\n\n".join(blocks)


def report_to_json_payload(
    data: RunReportData,
    *,
    section: ReportSection = "all",
    limit: int = 20,
) -> dict[str, Any]:
    """Serialize ``RunReportData`` into a JSON-ready dictionary."""
    insp = data.inspection
    src = data.ledger.meta or insp.manifest
    shown_trades = data.ledger.trades[:limit] if limit > 0 else data.ledger.trades
    payload: dict[str, Any] = {
        "run": {
            "name": insp.name,
            "status": insp.status.value,
            "state_dir": str(insp.state_dir),
            "pid": insp.pid,
            "unit_name": insp.unit_name,
            "mode": src.mode if src else None,
            "strategy_name": src.strategy_name if src else None,
            "timeframe": src.timeframe if src else None,
            "symbols": list(src.symbols) if src else [],
            "uptime_seconds": data.uptime_ns / 1_000_000_000.0,
            "duration": data.duration_spec,
        },
        "section": section,
    }
    if section in ("all", "summary"):
        payload["summary"] = asdict(data.ledger.summary)
    if section in ("all", "positions"):
        payload["positions"] = [asdict(p) for p in data.ledger.positions]
    if section in ("all", "trades"):
        payload["trades"] = [asdict(t) for t in shown_trades]
        payload["total_trades"] = len(data.ledger.trades)
    if data.exported_csv is not None:
        payload["exported_csv"] = {k: str(v) for k, v in data.exported_csv.items()}
    return payload


# ---------------------------------------------------------------------------
# Fleet Inspection Table & Event Log Formatting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FleetRunEntry:
    """Enriched fleet metadata for a single managed run directory."""

    inspection: RunInspection
    mode: str | None = None
    strategy_name: str | None = None
    timeframe: str | None = None
    symbols: tuple[str, ...] = ()
    started_at_ns: int | None = None
    stopped_at_ns: int | None = None
    uptime_ns: int | None = None
    has_ledger: bool = False
    has_events: bool = False


def build_fleet_snapshot(
    *,
    runs_root: str | Path | None = None,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
    statuses: Collection[RunStatus] | None = None,
    now_ns: int | None = None,
) -> tuple[Path, tuple[FleetRunEntry, ...]]:
    """Inspect all managed runs under ``runs_root`` and enrich metadata from manifests/ledgers."""
    root = Path(runs_root).expanduser().resolve() if runs_root is not None else default_runs_root()
    eff_now_ns = int(now_ns) if now_ns is not None else time.time_ns()
    inspections = list_runs(
        runs_root=root,
        systemd_dir=systemd_dir,
        command_runner=command_runner,
        statuses=statuses,
    )
    entries: list[FleetRunEntry] = []
    for insp in inspections:
        db_path = insp.state_dir / LEDGER_FILENAME
        has_ledger = db_path.is_file()
        has_events = (insp.state_dir / EVENTS_FILENAME).is_file()
        manifest = insp.manifest

        mode: str | None = manifest.mode if manifest and manifest.mode else None
        strategy_name: str | None = (
            manifest.strategy_name if manifest and manifest.strategy_name else None
        )
        timeframe: str | None = manifest.timeframe if manifest and manifest.timeframe else None
        symbols: tuple[str, ...] = manifest.symbols if manifest else ()
        started_at_ns = _parse_iso_to_ns(manifest.started_at_utc) if manifest else None
        stopped_at_ns = _parse_iso_to_ns(manifest.stopped_at_utc) if manifest else None

        if manifest is None and has_ledger:
            with contextlib.suppress(Exception), LiveLedgerReader(db_path) as rdr:
                meta = rdr.meta()
                if meta is not None:
                    mode = meta.mode or mode
                    strategy_name = meta.strategy_name or strategy_name
                    timeframe = meta.timeframe or timeframe
                    symbols = meta.symbols or symbols
                    started_at_ns = meta.started_at_ns
                    stopped_at_ns = meta.stopped_at_ns

        uptime_ns: int | None
        if started_at_ns is None:
            uptime_ns = None
        elif insp.status is RunStatus.RUNNING:
            uptime_ns = max(0, eff_now_ns - started_at_ns)
        elif stopped_at_ns is not None:
            uptime_ns = max(0, stopped_at_ns - started_at_ns)
        else:
            uptime_ns = None

        entries.append(
            FleetRunEntry(
                inspection=insp,
                mode=mode,
                strategy_name=strategy_name,
                timeframe=timeframe,
                symbols=symbols,
                started_at_ns=started_at_ns,
                stopped_at_ns=stopped_at_ns,
                uptime_ns=uptime_ns,
                has_ledger=has_ledger,
                has_events=has_events,
            )
        )
    return root, tuple(entries)


def _fmt_symbols_compact(symbols: Sequence[str], *, max_shown: int = 3) -> str:
    if not symbols:
        return "-"
    if len(symbols) <= max_shown:
        return ",".join(symbols)
    return f"{','.join(symbols[:max_shown])} (+{len(symbols) - max_shown})"


def _fleet_status_counts(entries: Sequence[FleetRunEntry]) -> dict[str, int]:
    counts = {
        "total": len(entries),
        "running": 0,
        "stale": 0,
        "stopped": 0,
        "unknown": 0,
    }
    for entry in entries:
        counts[entry.inspection.status.value] += 1
    return counts


def format_fleet_table(
    runs_root: Path,
    entries: Sequence[FleetRunEntry],
    *,
    unicode: bool | None = None,
    color: bool | None = None,
    stream: TextIO | None = None,
    status_filter: Sequence[RunStatus] | None = None,
) -> str:
    """Format inspected fleet runs into an aligned ANSI/Unicode (or ASCII) summary table."""
    eff_unicode = supports_unicode(stream) if unicode is None else unicode
    eff_color = use_color(stream) if color is None else color

    if not entries:
        if status_filter:
            filt_str = ", ".join(s.value for s in status_filter)
            return _paint(
                f"No runs matching status ({filt_str}) in {runs_root}.",
                _ANSI_DIM,
                color=eff_color,
            )
        return _paint(f"No runs found in {runs_root}.", _ANSI_DIM, color=eff_color)

    counts = _fleet_status_counts(entries)
    breakdown = ", ".join(
        f"{counts[key]} {key}"
        for key in ("running", "stale", "stopped", "unknown")
        if counts[key] > 0
    )
    heading = _paint(
        f"Managed Runs ({counts['total']} total: {breakdown}) — {runs_root}",
        _ANSI_BOLD,
        color=eff_color,
    )
    rows = [
        (
            _paint(entry.inspection.name, _ANSI_BOLD, color=eff_color),
            _color_status(entry.inspection.status, color=eff_color),
            entry.mode.upper() if entry.mode else "-",
            entry.strategy_name or "-",
            entry.timeframe or "-",
            _fmt_symbols_compact(entry.symbols),
            str(entry.inspection.pid) if entry.inspection.pid is not None else "-",
            entry.inspection.unit_name or "-",
            _fmt_duration_compact(entry.uptime_ns) if entry.uptime_ns is not None else "-",
        )
        for entry in entries
    ]
    table = render_table(
        ("Name", "Status", "Mode", "Strategy", "TF", "Symbols", "PID", "Unit", "Uptime"),
        rows,
        alignments=("left", "left", "left", "left", "left", "left", "right", "left", "right"),
        unicode=eff_unicode,
        color=eff_color,
    )
    parts = [f"{heading}\n{table}"]
    if counts["stale"] > 0:
        noun = "run" if counts["stale"] == 1 else "runs"
        parts.append(
            _paint(
                f"Warning: {counts['stale']} stale {noun} detected "
                "(exited without clean shutdown). Inspect with `naughty logs <name>` or "
                "clear with `naughty stop <name>`.",
                _ANSI_YELLOW,
                color=eff_color,
            )
        )
    return "\n".join(parts)


def fleet_to_json_payload(
    runs_root: Path,
    entries: Sequence[FleetRunEntry],
) -> dict[str, Any]:
    """Serialize fleet inspection entries into a JSON-ready dictionary."""
    return {
        "runs_root": str(runs_root),
        "counts": _fleet_status_counts(entries),
        "runs": [
            {
                "name": entry.inspection.name,
                "status": entry.inspection.status.value,
                "mode": entry.mode,
                "strategy_name": entry.strategy_name,
                "timeframe": entry.timeframe,
                "symbols": list(entry.symbols),
                "pid": entry.inspection.pid,
                "lock_held": entry.inspection.lock_held,
                "unit_name": entry.inspection.unit_name,
                "unit_path": (
                    str(entry.inspection.unit_path)
                    if entry.inspection.unit_path is not None
                    else None
                ),
                "unit_active": entry.inspection.unit_active,
                "halted": entry.inspection.halted,
                "risk_tripped": entry.inspection.risk_tripped,
                "halt_reason": entry.inspection.halt_reason,
                "state_dir": str(entry.inspection.state_dir),
                "started_at_utc": (
                    entry.inspection.manifest.started_at_utc
                    if entry.inspection.manifest is not None
                    else (
                        datetime.fromtimestamp(entry.started_at_ns / 1e9, tz=UTC).isoformat()
                        if entry.started_at_ns is not None
                        else None
                    )
                ),
                "stopped_at_utc": (
                    entry.inspection.manifest.stopped_at_utc
                    if entry.inspection.manifest is not None
                    else (
                        datetime.fromtimestamp(entry.stopped_at_ns / 1e9, tz=UTC).isoformat()
                        if entry.stopped_at_ns is not None
                        else None
                    )
                ),
                "uptime_seconds": (
                    entry.uptime_ns / 1_000_000_000.0 if entry.uptime_ns is not None else None
                ),
                "has_ledger": entry.has_ledger,
                "has_events": entry.has_events,
            }
            for entry in entries
        ],
    }


def _fmt_event_value(val: Any) -> str:
    if isinstance(val, str):
        return repr(val) if any(ch.isspace() for ch in val) or not val else val
    return str(val)


def format_event_line(
    raw_line: str,
    record: Mapping[str, Any] | None,
    *,
    color: bool = False,
) -> str:
    """Format a single ``events.jsonl`` record into a compact, readable terminal log line."""
    if record is None:
        return raw_line
    raw_ts = record.get("ts_utc")
    ts_str = "-"
    if isinstance(raw_ts, str) and raw_ts.strip():
        ts_ns = _parse_iso_to_ns(raw_ts)
        ts_str = f"{_fmt_utc_ts(ts_ns)}Z" if ts_ns is not None else raw_ts.strip()
    event_name = str(record.get("event", "event"))
    lowered = event_name.lower()
    if lowered.endswith(("_error", "_tripwire")) or lowered == "error":
        ev_code = f"{_ANSI_BOLD}{_ANSI_RED}"
    elif lowered.endswith("_warning") or lowered == "instrument_missing":
        ev_code = f"{_ANSI_BOLD}{_ANSI_YELLOW}"
    else:
        ev_code = _ANSI_CYAN

    ts_styled = _paint(ts_str, _ANSI_DIM, color=color)
    ev_styled = _paint(f"{event_name:<22}", ev_code, color=color)
    extras = [
        f"{_paint(f'{k}=', _ANSI_DIM, color=color)}{_fmt_event_value(v)}"
        for k, v in sorted(record.items())
        if k not in {"ts_utc", "event"}
    ]
    if extras:
        return f"{ts_styled}  {ev_styled} {' '.join(extras)}"
    return f"{ts_styled}  {ev_styled}".rstrip()


__all__ = [
    "CellAlign",
    "FleetRunEntry",
    "ReportSection",
    "RunReportData",
    "build_fleet_snapshot",
    "build_run_report",
    "display_width",
    "fleet_to_json_payload",
    "format_event_line",
    "format_fleet_table",
    "format_run_report",
    "pad_cell",
    "render_table",
    "report_to_json_payload",
    "strip_ansi",
    "supports_unicode",
    "use_color",
]
