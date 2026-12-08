"""Zero-dependency ANSI/Unicode table renderer and ``naughty report`` formatter."""

import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, TextIO
lazy from collections.abc import Sequence
lazy from pathlib import Path

from naughty.live.ledger import (
    LEDGER_FILENAME,
    LiveLedgerReader,
)
from naughty.live.service import (
    RunStatus,
    inspect_run_status,
)
lazy from naughty.live.ledger import LedgerReport, PositionRecord, TradeRecord
lazy from naughty.live.service import CommandRunner, RunInspection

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
    plain = strip_ansi(text)
    width = 0
    for ch in plain:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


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
        tuple(alignments) if alignments is not None else tuple("left" for _ in range(ncols))
    )
    if len(aligns) != ncols:
        raise ValueError(f"alignments length {len(aligns)} must match headers length {ncols}.")

    widths = [display_width(h) for h in headers]
    for row in rows:
        for i in range(min(ncols, len(row))):
            w = display_width(row[i])
            if w > widths[i]:
                widths[i] = w

    if unicode:
        tl, tm, tr = "┌", "┬", "┐"
        ml, mm, mr = "├", "┼", "┤"
        bl, bm, br = "└", "┴", "┘"
        hz, vt = "─", "│"
    else:
        tl, tm, tr = "+", "+", "+"
        ml, mm, mr = "+", "+", "+"
        bl, bm, br = "+", "+", "+"
        hz, vt = "-", "|"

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
    if signed:
        sign = "+" if val > 0.0 else ("-" if val < 0.0 else "")
        return f"{sign}${abs(val):,.2f}"
    return f"-${abs(val):,.2f}" if val < 0.0 else f"${val:,.2f}"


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
    label = status.value.upper()
    match status:
        case RunStatus.RUNNING:
            return _paint(label, f"{_ANSI_BOLD}{_ANSI_GREEN}", color=color)
        case RunStatus.STOPPED:
            return _paint(label, _ANSI_CYAN, color=color)
        case RunStatus.STALE:
            return _paint(label, f"{_ANSI_BOLD}{_ANSI_YELLOW}", color=color)
        case RunStatus.UNKNOWN:
            return _paint(label, f"{_ANSI_BOLD}{_ANSI_RED}", color=color)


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

    with LiveLedgerReader(db_path) as reader:
        meta = reader.meta()
        anchor_end_ns: int | None = None
        if duration_ns is not None:
            if inspection.status is RunStatus.RUNNING:
                anchor_end_ns = eff_now_ns
            elif meta is not None and meta.stopped_at_ns is not None:
                anchor_end_ns = meta.stopped_at_ns
            elif (
                inspection.manifest is not None
                and (m_stop := _parse_iso_to_ns(inspection.manifest.stopped_at_utc)) is not None
            ):
                anchor_end_ns = m_stop
            else:
                anchor_end_ns = reader.latest_activity_ts_ns() or eff_now_ns

        ledger_report = reader.query_report(
            duration_ns=duration_ns,
            anchor_end_ns=anchor_end_ns,
        )
        exported: dict[str, Path] | None = None
        if export_csv_dir is not None:
            exported = reader.export_csv(
                export_csv_dir,
                duration_ns=duration_ns,
                anchor_end_ns=anchor_end_ns,
            )

    started_ns: int | None = meta.started_at_ns if meta is not None else None
    if started_ns is None and inspection.manifest is not None:
        started_ns = _parse_iso_to_ns(inspection.manifest.started_at_utc)

    end_ref_ns: int
    if inspection.status is RunStatus.RUNNING:
        end_ref_ns = eff_now_ns
    elif meta is not None and meta.stopped_at_ns is not None:
        end_ref_ns = meta.stopped_at_ns
    elif (
        inspection.manifest is not None
        and (m_stop := _parse_iso_to_ns(inspection.manifest.stopped_at_utc)) is not None
    ):
        end_ref_ns = m_stop
    elif meta is not None:
        end_ref_ns = meta.updated_at_ns
    else:
        end_ref_ns = eff_now_ns

    uptime_ns = max(0, end_ref_ns - started_ns) if started_ns is not None else 0

    return RunReportData(
        inspection=inspection,
        ledger=ledger_report,
        duration_spec=duration_spec,
        uptime_ns=uptime_ns,
        exported_csv=exported,
    )


def _format_summary_section(data: RunReportData, *, unicode: bool, color: bool) -> str:
    insp = data.inspection
    meta = data.ledger.meta
    summ = data.ledger.summary
    manifest = insp.manifest

    run_name = insp.name
    mode = (meta.mode if meta else (manifest.mode if manifest else "unknown")).upper()
    strategy_name = meta.strategy_name if meta else (manifest.strategy_name if manifest else "n/a")
    timeframe = meta.timeframe if meta else (manifest.timeframe if manifest else "n/a")
    if data.duration_spec is not None and summ.window_start_ns is not None and summ.window_end_ns:
        window_str = (
            f"Last {data.duration_spec} "
            f"({_fmt_utc_ts(summ.window_start_ns)} .. {_fmt_utc_ts(summ.window_end_ns)} UTC)"
        )
    else:
        window_str = "Full session"

    pf_str = "inf" if math.isinf(summ.profit_factor) else f"{summ.profit_factor:.2f}"
    realized_txt = (
        f"{_fmt_usd(summ.realized_pnl, signed=True)} "
        f"({_fmt_pct(summ.realized_pnl_pct, signed=True)})"
    )
    unreal_txt = (
        f"{_fmt_usd(summ.unrealized_pnl, signed=True)} "
        f"({_fmt_pct(summ.unrealized_pnl_pct, signed=True)})"
    )
    funding_txt = (
        f"{_fmt_usd(summ.funding_pnl, signed=True)} ({_fmt_pct(summ.funding_pnl_pct, signed=True)})"
    )
    net_txt = f"{_fmt_usd(summ.net_pnl, signed=True)} ({_fmt_pct(summ.net_pnl_pct, signed=True)})"

    rows = [
        ("Name", _paint(run_name, _ANSI_BOLD, color=color)),
        ("Status", _color_status(insp.status, color=color)),
        ("Mode", mode),
        ("Strategy", strategy_name),
        ("Timeframe", timeframe),
        ("Window", window_str),
        ("Uptime", _fmt_duration_compact(data.uptime_ns)),
        ("Capital", _fmt_usd(summ.capital)),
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
    meta = data.ledger.meta
    shown_trades = data.ledger.trades[:limit] if limit > 0 else data.ledger.trades
    payload: dict[str, Any] = {
        "run": {
            "name": insp.name,
            "status": insp.status.value,
            "state_dir": str(insp.state_dir),
            "pid": insp.pid,
            "unit_name": insp.unit_name,
            "mode": meta.mode if meta else (insp.manifest.mode if insp.manifest else None),
            "strategy_name": (
                meta.strategy_name
                if meta
                else (insp.manifest.strategy_name if insp.manifest else None)
            ),
            "timeframe": (
                meta.timeframe if meta else (insp.manifest.timeframe if insp.manifest else None)
            ),
            "symbols": (
                list(meta.symbols)
                if meta
                else (list(insp.manifest.symbols) if insp.manifest else [])
            ),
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


__all__ = [
    "CellAlign",
    "ReportSection",
    "RunReportData",
    "build_run_report",
    "display_width",
    "format_run_report",
    "pad_cell",
    "render_table",
    "report_to_json_payload",
    "strip_ansi",
    "supports_unicode",
    "use_color",
]
