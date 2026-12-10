"""Lightweight zero-dependency quant tearsheets: terminal Braille, Markdown, and uPlot HTML."""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal
lazy from collections.abc import Sequence

import numpy as np
import polars as pl

lazy from naughty.expr import InvalidExprError, parse_timeframe_ns
lazy from naughty.runner.data import _DAY_NS
lazy from naughty.runner.venues import AssetClass
lazy from naughty.validation import stats as _vstats

if TYPE_CHECKING:
    from naughty.runner.results import BacktestResult

TearsheetFormat = Literal["auto", "html", "markdown", "terminal"]
TearsheetTheme = Literal["auto", "dark", "light", "nautilus_dark", "nautilus_light"]

_VALID_FORMATS: Final[frozenset[str]] = frozenset({"auto", "html", "markdown", "terminal"})
_THEME_ALIASES: Final[dict[str, Literal["auto", "dark", "light"]]] = {
    "auto": "auto",
    "dark": "dark",
    "light": "light",
    "nautilus_dark": "dark",
    "nautilus_light": "light",
}
_UPLOT_CDN_CSS: Final[str] = (
    "https://cdn.jsdelivr.net/npm/uplot@1.6.32/dist/uPlot.min.css"
)
_UPLOT_CDN_JS: Final[str] = (
    "https://cdn.jsdelivr.net/npm/uplot@1.6.32/dist/uPlot.iife.min.js"
)
_PLEX_FONTS_CSS: Final[str] = (
    "https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Mono:wght@400;500;600&"
    "family=IBM+Plex+Sans:wght@400;500;600&display=swap"
)
_EXT_TO_FORMAT: Final[dict[str, Literal["html", "markdown", "terminal"]]] = {
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "terminal",
    ".ansi": "terminal",
}
_MONTH_NAMES: Final[tuple[str, ...]] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_EXIT_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("stop_hits", "Stop Loss"),
    ("tp_hits", "Take Profit"),
    ("trail_hits", "Trailing Stop"),
    ("max_hold_exits", "Max Hold"),
    ("signal_exits", "Signal Exit"),
    ("session_flattens", "Session Flatten"),
    ("scale_outs", "Scale-Out"),
    ("universe_drop_exits", "Universe Drop"),
    ("rebalances", "Rebalances"),
)
_BRAILLE_BITS: Final[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = (
    (0x01, 0x02, 0x04, 0x40),
    (0x08, 0x10, 0x20, 0x80),
)
_MAX_HTML_POINTS: Final[int] = 10_000
_DAY_SECS: Final[float] = 86_400.0
_DAY_NS_F: Final[float] = 86_400.0 * 1_000_000_000.0
_NS_PER_YEAR: Final[float] = 365.25 * _DAY_NS_F


@dataclass(frozen=True, slots=True)
class DrawdownEpisode:
    """Single peak-to-trough-to-recovery underwater drawdown episode."""

    rank: int
    peak_ts: int
    trough_ts: int
    recovery_ts: int | None
    depth: float
    duration_bars: int
    duration_days: float
    recovery_bars: int | None
    recovered: bool


@dataclass(frozen=True, slots=True)
class SideAttribution:
    """Trade attribution summary for one side (LONG or SHORT)."""

    side: str
    count: int
    win_rate: float
    net_pnl: float
    avg_pnl: float
    profit_factor: float
    avg_duration_hours: float


@dataclass(frozen=True, slots=True)
class BenchmarkStats:
    """Strategy-vs-benchmark relative performance metrics."""

    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    max_drawdown: float
    excess_return: float
    alpha: float
    beta: float
    correlation: float
    information_ratio: float
    up_capture: float
    down_capture: float


@dataclass(frozen=True, slots=True)
class TearsheetData:
    """Precomputed metrics, tables, and chart series backing all tearsheet renderers."""

    title: str
    strategy_name: str
    timeframe: str
    params: dict[str, Any]
    asset_class: str
    initial_capital: float
    final_equity: float
    net_pnl: float
    trading_pnl: float
    funding_pnl: float
    commissions: float
    start_ts: int
    end_ts: int
    bar_count: int
    calendar_days: float
    metrics: dict[str, float | int]
    psr_value: float
    min_trl_years: float
    drawdowns: tuple[DrawdownEpisode, ...]
    monthly_matrix: tuple[tuple[int, tuple[float | None, ...], float], ...]
    side_attribution: tuple[SideAttribution, ...]
    exit_breakdown: tuple[tuple[str, int], ...]
    eq_ts: np.ndarray
    eq_vals: np.ndarray
    hwm_vals: np.ndarray
    dd_vals: np.ndarray
    bench_vals: np.ndarray | None
    benchmark_stats: BenchmarkStats | None
    ret_freq_label: str
    rolling_window: int
    rolling_ts: np.ndarray
    rolling_sharpe: np.ndarray
    rolling_vol: np.ndarray
    hist_edges: np.ndarray
    hist_counts: np.ndarray
    hist_mean: float
    hist_var95: float
    trade_ts: np.ndarray
    trade_pnls: np.ndarray
    trade_cum_pnls: np.ndarray


def resolve_format(path: str | Path | None, fmt: TearsheetFormat) -> Literal[
    "html", "markdown", "terminal"
]:
    """Validate and resolve output format from explicit choice or file extension."""
    if fmt not in _VALID_FORMATS:
        raise InvalidExprError(
            f"Unknown tearsheet format {fmt!r}; expected one of {sorted(_VALID_FORMATS)}."
        )
    if fmt != "auto":
        return fmt
    if path is None:
        return "terminal"
    suffix = Path(path).suffix.lower()
    if suffix in _EXT_TO_FORMAT:
        return _EXT_TO_FORMAT[suffix]
    return "html"


def resolve_theme(theme: TearsheetTheme) -> Literal["auto", "dark", "light"]:
    """Validate and normalize tearsheet theme name (supporting legacy Nautilus aliases)."""
    resolved = _THEME_ALIASES.get(theme)
    if resolved is None:
        raise InvalidExprError(
            f"Unknown tearsheet theme {theme!r}; expected one of {sorted(_THEME_ALIASES)}."
        )
    return resolved


def detect_drawdown_episodes(
    eq_ts: np.ndarray,
    drawdowns: np.ndarray,
    tf_ns: int,
) -> list[DrawdownEpisode]:
    """Detect all peak-to-trough-to-recovery underwater episodes, sorted by depth descending."""
    n = int(drawdowns.size)
    if n == 0 or eq_ts.size != n:
        return []

    raw: list[tuple[int, int, int | None, float, int, float, int | None, bool]] = []
    in_dd = False
    peak_idx = 0
    trough_idx = 0
    max_depth = 0.0

    for i in range(n):
        dd = float(drawdowns[i])
        if dd > 1e-12:
            if not in_dd:
                in_dd = True
                peak_idx = i - 1 if i > 0 else 0
                trough_idx = i
                max_depth = dd
            elif dd > max_depth:
                max_depth = dd
                trough_idx = i
        elif in_dd:
            dur_bars = max(1, i - peak_idx)
            rec_bars = max(1, i - trough_idx)
            dur_ns = max(tf_ns, int(eq_ts[i]) - int(eq_ts[peak_idx]))
            raw.append(
                (
                    int(eq_ts[peak_idx]),
                    int(eq_ts[trough_idx]),
                    int(eq_ts[i]),
                    max_depth,
                    dur_bars,
                    float(dur_ns) / _DAY_NS_F,
                    rec_bars,
                    True,
                )
            )
            in_dd = False

    if in_dd:
        last_idx = n - 1
        dur_bars = max(1, last_idx - peak_idx + (1 if peak_idx == last_idx else 0))
        dur_ns = max(tf_ns, int(eq_ts[last_idx]) - int(eq_ts[peak_idx]) + tf_ns)
        raw.append(
            (
                int(eq_ts[peak_idx]),
                int(eq_ts[trough_idx]),
                None,
                max_depth,
                dur_bars,
                float(dur_ns) / _DAY_NS_F,
                None,
                False,
            )
        )

    raw.sort(key=lambda ep: (-ep[3], ep[0]))
    return [
        DrawdownEpisode(
            rank=idx + 1,
            peak_ts=ep[0],
            trough_ts=ep[1],
            recovery_ts=ep[2],
            depth=ep[3],
            duration_bars=ep[4],
            duration_days=ep[5],
            recovery_bars=ep[6],
            recovered=ep[7],
        )
        for idx, ep in enumerate(raw)
    ]


def _fmt_date(ts_ns: int | None) -> str:
    if ts_ns is None or ts_ns <= 0:
        return "—"
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC).strftime("%Y-%m-%d")


def _fmt_datetime(ts_ns: int | None) -> str:
    if ts_ns is None or ts_ns <= 0:
        return "—"
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC).strftime("%Y-%m-%d %H:%M")


def _fmt_pct(val: float, *, signed: bool = False, decimals: int = 2) -> str:
    if not math.isfinite(val):
        return "inf" if val > 0 else ("-inf" if val < 0 else "—")
    pct = val * 100.0
    sign = "+" if signed else ""
    return f"{pct:{sign}.{decimals}f}%"


def _fmt_num(val: float, *, decimals: int = 2, signed: bool = False) -> str:
    if not math.isfinite(val):
        return "inf" if val > 0 else ("-inf" if val < 0 else "—")
    sign = "+" if signed else ""
    return f"{val:{sign},.{decimals}f}"


def _fmt_money(val: float, *, signed: bool = False) -> str:
    if not math.isfinite(val):
        return "—"
    sign = "+" if signed and val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.2f}"


def _fmt_compact_money(val: float) -> str:
    av = abs(val)
    sign = "-" if val < 0 else ""
    if av >= 1_000_000.0:
        return f"{sign}${av / 1_000_000.0:.2f}M"
    if av >= 10_000.0:
        return f"{sign}${av / 1_000.0:.1f}k"
    if av >= 1_000.0:
        return f"{sign}${av / 1_000.0:.2f}k"
    return f"{sign}${av:.0f}"


def _align_benchmark(
    benchmark: pl.DataFrame | Sequence[float] | np.ndarray,
    eq_ts: np.ndarray,
    initial_capital: float,
) -> np.ndarray:
    """Align a benchmark price/equity series to ``eq_ts`` and normalize to ``initial_capital``."""
    n = int(eq_ts.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if isinstance(benchmark, pl.DataFrame):
        if benchmark.height == 0:
            raise InvalidExprError("Benchmark DataFrame is empty.")
        val_col: str | None = None
        for cand in ("equity", "close", "price", "value"):
            if cand in benchmark.columns:
                val_col = cand
                break
        if val_col is None:
            float_cols = [c for c in benchmark.columns if benchmark.schema[c].is_numeric()]
            if len(float_cols) == 1:
                val_col = float_cols[0]
            else:
                raise InvalidExprError(
                    "Benchmark DataFrame must contain an 'equity', 'close', 'price', or 'value' "
                    f"column; found {benchmark.columns}."
                )
        raw_vals = benchmark.get_column(val_col).to_numpy().astype(np.float64, copy=False)
        ts_col: np.ndarray | None = None
        if "ts_event" in benchmark.columns:
            ts_col = benchmark.get_column("ts_event").to_numpy().astype(np.int64, copy=False)
        elif "timestamp" in benchmark.columns:
            s = benchmark.get_column("timestamp")
            if isinstance(s.dtype, pl.Datetime):
                ts_col = s.dt.epoch(time_unit="ns").to_numpy().astype(np.int64, copy=False)
            else:
                ts_col = s.to_numpy().astype(np.int64, copy=False)

        if ts_col is not None:
            if ts_col.size >= 2 and bool(np.any(ts_col[1:] < ts_col[:-1])):
                order = np.argsort(ts_col, kind="mergesort")
                ts_col, raw_vals = ts_col[order], raw_vals[order]
            idx = np.clip(np.searchsorted(ts_col, eq_ts, side="right") - 1, 0, raw_vals.size - 1)
            aligned = raw_vals[idx]
        else:
            if raw_vals.size != n:
                raise InvalidExprError(
                    f"Benchmark length ({raw_vals.size}) must match equity curve length ({n}) "
                    "when no timestamp column is present."
                )
            aligned = raw_vals
    else:
        aligned = np.asarray(benchmark, dtype=np.float64).ravel()
        if aligned.size != n:
            raise InvalidExprError(
                f"Benchmark length ({aligned.size}) must match equity curve length ({n})."
            )

    if not bool(np.all(np.isfinite(aligned))) or float(aligned[0]) <= 0.0:
        raise InvalidExprError(
            "Benchmark series must contain finite values with a positive starting value."
        )
    return (aligned / float(aligned[0])) * initial_capital


def _compute_benchmark_stats(
    eq_ts: np.ndarray,
    eq_vals: np.ndarray,
    bench_vals: np.ndarray,
    *,
    initial_capital: float,
    tf_ns: int,
    ppy: float,
) -> BenchmarkStats:
    prev_s = np.concatenate(([initial_capital], eq_vals[:-1]))
    s_rets = np.where(prev_s > 0.0, (eq_vals - prev_s) / np.where(prev_s > 0.0, prev_s, 1.0), 0.0)
    prev_b = np.concatenate(([initial_capital], bench_vals[:-1]))
    b_rets = np.where(
        prev_b > 0.0, (bench_vals - prev_b) / np.where(prev_b > 0.0, prev_b, 1.0), 0.0
    )

    b_total_ret = (
        (float(bench_vals[-1]) / initial_capital) - 1.0
        if bench_vals.size > 0 and initial_capital > 0.0
        else 0.0
    )
    s_total_ret = (
        (float(eq_vals[-1]) / initial_capital) - 1.0
        if eq_vals.size > 0 and initial_capital > 0.0
        else 0.0
    )
    b_cagr = 0.0
    if eq_ts.size >= 2 and float(bench_vals[-1]) > 0.0 and initial_capital > 0.0:
        years = float(int(eq_ts[-1]) - int(eq_ts[0]) + tf_ns) / _NS_PER_YEAR
        if years > 0.0:
            b_cagr = (float(bench_vals[-1]) / initial_capital) ** (1.0 / years) - 1.0

    b_peaks = np.maximum.accumulate(np.maximum(bench_vals, initial_capital))
    b_dd = np.where(b_peaks > 0.0, np.maximum((b_peaks - bench_vals) / b_peaks, 0.0), 0.0)
    b_max_dd = float(np.max(b_dd)) if b_dd.size > 0 else 0.0

    b_vol = b_sharpe = beta = alpha = corr = info_ratio = 0.0
    if b_rets.size >= 2:
        b_mean = float(np.mean(b_rets))
        b_std = float(np.std(b_rets, ddof=1))
        s_mean = float(np.mean(s_rets))
        s_std = float(np.std(s_rets, ddof=1))
        b_vol = b_std * math.sqrt(ppy)
        if b_std > 1e-15:
            b_sharpe = (b_mean / b_std) * math.sqrt(ppy)
            cov = float(np.cov(s_rets, b_rets, ddof=1)[0, 1])
            beta = cov / (b_std * b_std)
            alpha = (s_mean - beta * b_mean) * ppy
            if s_std > 1e-15:
                corr = max(-1.0, min(1.0, cov / (s_std * b_std)))
        diff = s_rets - b_rets
        te = float(np.std(diff, ddof=1)) * math.sqrt(ppy)
        if te > 1e-15:
            info_ratio = (float(np.mean(diff)) * ppy) / te

    up_mask = b_rets > 1e-15
    dn_mask = b_rets < -1e-15
    up_cap = (
        float(np.mean(s_rets[up_mask])) / float(np.mean(b_rets[up_mask]))
        if bool(np.any(up_mask))
        else 0.0
    )
    dn_cap = (
        float(np.mean(s_rets[dn_mask])) / float(np.mean(b_rets[dn_mask]))
        if bool(np.any(dn_mask))
        else 0.0
    )
    return BenchmarkStats(
        total_return=b_total_ret,
        cagr=b_cagr,
        volatility=b_vol,
        sharpe=b_sharpe,
        max_drawdown=b_max_dd,
        excess_return=s_total_ret - b_total_ret,
        alpha=alpha,
        beta=beta,
        correlation=corr,
        information_ratio=info_ratio,
        up_capture=up_cap,
        down_capture=dn_cap,
    )


def _build_monthly_matrix(
    monthly_df: pl.DataFrame,
) -> tuple[tuple[int, tuple[float | None, ...], float], ...]:
    if monthly_df.height == 0:
        return ()
    by_year: dict[int, list[float | None]] = {}
    for month_str, ret_pct in zip(
        monthly_df.get_column("month").to_list(),
        monthly_df.get_column("return_pct").to_list(),
        strict=True,
    ):
        parts = str(month_str).split("-")
        if len(parts) != 2:
            continue
        year = int(parts[0])
        m_idx = int(parts[1]) - 1
        if not 0 <= m_idx < 12:
            continue
        row = by_year.setdefault(year, [None] * 12)
        row[m_idx] = float(ret_pct)

    out: list[tuple[int, tuple[float | None, ...], float]] = []
    for year in sorted(by_year):
        cells = by_year[year]
        comp = 1.0
        for val in cells:
            if val is not None:
                comp *= 1.0 + val
        out.append((year, tuple(cells), comp - 1.0))
    return tuple(out)


def _compute_side_attribution(trades_df: pl.DataFrame) -> tuple[SideAttribution, ...]:
    closed = trades_df.filter(pl.col("is_closed"))
    if closed.height == 0:
        return ()
    out: list[SideAttribution] = []
    for raw_side, label in (("BUY", "Long"), ("SELL", "Short")):
        sub = closed.filter(pl.col("side").str.to_uppercase() == raw_side)
        if sub.height == 0:
            continue
        pnls = sub.get_column("realized_pnl").to_numpy().astype(np.float64, copy=False)
        durs = sub.get_column("duration_ns").to_numpy().astype(np.float64, copy=False)
        wins = pnls[pnls > 0.0]
        losses = pnls[pnls < 0.0]
        gross_win = float(np.sum(wins))
        gross_loss = abs(float(np.sum(losses)))
        pf = (
            gross_win / gross_loss
            if gross_loss > 1e-12
            else (float("inf") if gross_win > 0.0 else 0.0)
        )
        out.append(
            SideAttribution(
                side=label,
                count=int(pnls.size),
                win_rate=float(wins.size / pnls.size),
                net_pnl=float(np.sum(pnls)),
                avg_pnl=float(np.mean(pnls)),
                profit_factor=pf,
                avg_duration_hours=float(np.mean(durs)) / 3_600e9 if durs.size > 0 else 0.0,
            )
        )
    return tuple(out)


def _compute_chart_returns_and_rolling(
    eq_ts: np.ndarray,
    eq_vals: np.ndarray,
    *,
    initial_capital: float,
    timeframe: str,
    tf_ns: int,
    ppy: float,
    asset_class: AssetClass | None,
) -> tuple[str, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(label, ret_ts, rets, window, roll_ts, roll_sharpe, roll_vol)``."""
    if eq_ts.size < 2:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return f"{timeframe} Returns", empty_i, empty_f, 0, empty_i, empty_f, empty_f

    cal_days = float(int(eq_ts[-1]) - int(eq_ts[0])) / _DAY_NS_F
    use_daily = tf_ns < _DAY_NS and cal_days >= 20.0
    if use_daily:
        day_ids = eq_ts // _DAY_NS
        change_idx = np.flatnonzero(np.diff(day_ids) != 0)
        last_idx = np.concatenate((change_idx, [eq_ts.size - 1]))
        r_ts = eq_ts[last_idx]
        r_eq = eq_vals[last_idx]
        chart_ppy = 252.0 if asset_class is AssetClass.EQUITY else 365.25
        label = "Daily Returns"
    else:
        r_ts = eq_ts
        r_eq = eq_vals
        chart_ppy = ppy
        label = f"{timeframe} Returns"

    prev = np.concatenate(([initial_capital], r_eq[:-1]))
    rets = np.where(prev > 0.0, (r_eq - prev) / np.where(prev > 0.0, prev, 1.0), 0.0)
    n = int(rets.size)
    if n < 12:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return label, r_ts, rets, 0, empty_i, empty_f, empty_f

    win = (
        (60 if n >= 240 else min(30, max(7, n // 4)))
        if use_daily
        else min(60, max(10, n // 5))
    )
    win = min(win, n)
    if win < 5:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return label, r_ts, rets, 0, empty_i, empty_f, empty_f

    # O(N) sliding window mean & variance via cumulative sums (with float64 stability clamp).
    csum = np.concatenate(([0.0], np.cumsum(rets, dtype=np.float64)))
    csum2 = np.concatenate(([0.0], np.cumsum(rets * rets, dtype=np.float64)))
    w_sum = csum[win:] - csum[:-win]
    w_sum2 = csum2[win:] - csum2[:-win]
    w_mean = w_sum / float(win)
    w_var = np.maximum((w_sum2 - (w_sum * w_sum) / float(win)) / float(win - 1), 0.0)
    w_std = np.sqrt(w_var)
    sqrt_ppy = math.sqrt(chart_ppy)
    roll_vol = w_std * sqrt_ppy
    safe_std = np.where(w_std > 1e-15, w_std, 1.0)
    roll_sharpe = np.where(w_std > 1e-15, (w_mean / safe_std) * sqrt_ppy, 0.0)
    roll_ts = r_ts[win - 1 :]
    return label, r_ts, rets, win, roll_ts, roll_sharpe, roll_vol


def _lttb_downsample_indices(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int,
    *,
    must_keep: Sequence[int] = (),
) -> np.ndarray:
    """Largest-Triangle-Three-Buckets downsampling preserving extrema and endpoints."""
    n = int(x.size)
    if n <= max_points or max_points < 4:
        return np.arange(n, dtype=np.int64)

    bucket_size = (n - 2) / float(max_points - 2)
    selected: list[int] = [0]
    a_idx = 0

    for i in range(max_points - 2):
        b_start = math.floor((i + 1) * bucket_size) + 1
        b_end = min(math.floor((i + 2) * bucket_size) + 1, n)
        if b_end <= b_start:
            b_end = min(b_start + 1, n)
        avg_x = float(np.mean(x[b_start:b_end]))
        avg_y = float(np.mean(y[b_start:b_end]))

        r_start = math.floor(i * bucket_size) + 1
        r_end = min(math.floor((i + 1) * bucket_size) + 1, n - 1)
        if r_end <= r_start:
            r_end = min(r_start + 1, n - 1)

        ax = float(x[a_idx])
        ay = float(y[a_idx])
        rx = x[r_start:r_end].astype(np.float64, copy=False)
        ry = y[r_start:r_end]
        areas = np.abs((ax - avg_x) * (ry - ay) - (ax - rx) * (avg_y - ay))
        best_rel = int(np.argmax(areas)) if areas.size > 0 else 0
        a_idx = r_start + best_rel
        selected.append(a_idx)

    selected.append(n - 1)
    keep = set(selected)
    keep.add(int(np.argmax(y)))
    keep.add(int(np.argmin(y)))
    for idx in must_keep:
        if 0 <= idx < n:
            keep.add(int(idx))
    return np.asarray(sorted(keep), dtype=np.int64)


def build_tearsheet_data(
    result: BacktestResult,
    *,
    title: str | None = None,
    benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
) -> TearsheetData:
    """Compute all tearsheet tables, attribution, PSR, and chart series from ``BacktestResult``."""
    eq_ts, eq_vals = result._equity_arrays()
    if result._equity_raw is not None:
        dd_vals = result._equity_raw[2]
    else:
        eq_df = result._ensure_equity_df()
        dd_vals = eq_df.get_column("drawdown").to_numpy().astype(np.float64, copy=False)

    hwm_vals = (
        np.maximum.accumulate(np.maximum(eq_vals, result.initial_capital))
        if eq_vals.size > 0
        else np.empty(0, dtype=np.float64)
    )
    tf_ns = parse_timeframe_ns(result.timeframe)
    ppy = result._periods_per_year()
    episodes = detect_drawdown_episodes(eq_ts, dd_vals, tf_ns)

    bench_vals: np.ndarray | None = None
    bench_stats: BenchmarkStats | None = None
    if benchmark is not None and eq_ts.size > 0:
        bench_vals = _align_benchmark(benchmark, eq_ts, result.initial_capital)
        bench_stats = _compute_benchmark_stats(
            eq_ts,
            eq_vals,
            bench_vals,
            initial_capital=result.initial_capital,
            tf_ns=tf_ns,
            ppy=ppy,
        )

    psr_res = result.psr()
    monthly_matrix = _build_monthly_matrix(result.monthly())
    trades_df = result._ensure_trades_df()
    side_attr = _compute_side_attribution(trades_df)

    exit_breakdown = tuple(
        (label, int(result.compiler_diagnostics[key]))
        for key, label in _EXIT_LABELS
        if key in result.compiler_diagnostics and int(result.compiler_diagnostics[key]) > 0
    )

    ret_label, _r_ts, chart_rets, roll_win, roll_ts, roll_sharpe, roll_vol = (
        _compute_chart_returns_and_rolling(
            eq_ts,
            eq_vals,
            initial_capital=result.initial_capital,
            timeframe=result.timeframe,
            tf_ns=tf_ns,
            ppy=ppy,
            asset_class=result._asset_class,
        )
    )

    finite_rets = chart_rets[np.isfinite(chart_rets)]
    if finite_rets.size >= 2 and float(np.ptp(finite_rets)) > 1e-15:
        n_bins = min(32, max(10, round(math.sqrt(finite_rets.size))))
        hist_counts, hist_edges = np.histogram(finite_rets, bins=n_bins)
        hist_mean = float(np.mean(finite_rets))
        hist_var95 = float(np.quantile(finite_rets, 0.05))
    else:
        hist_counts = np.empty(0, dtype=np.int64)
        hist_edges = np.empty(0, dtype=np.float64)
        hist_mean = 0.0
        hist_var95 = 0.0

    closed = trades_df.filter(pl.col("is_closed") & pl.col("ts_closed").is_not_null()).sort(
        "ts_closed"
    )
    if closed.height > 0:
        trade_ts = closed.get_column("ts_closed").to_numpy().astype(np.int64, copy=False)
        trade_pnls = closed.get_column("realized_pnl").to_numpy().astype(np.float64, copy=False)
        trade_cum_pnls = np.cumsum(trade_pnls)
    else:
        trade_ts = np.empty(0, dtype=np.int64)
        trade_pnls = np.empty(0, dtype=np.float64)
        trade_cum_pnls = np.empty(0, dtype=np.float64)

    net_pnl = result.final_equity - result.initial_capital
    funding_pnl = float(result.metrics.get("total_funding_pnl", 0.0))
    commissions = float(result.metrics.get("total_commissions", 0.0))
    trading_pnl = net_pnl - funding_pnl + commissions

    start_ts = int(eq_ts[0]) if eq_ts.size > 0 else 0
    end_ts = int(eq_ts[-1]) if eq_ts.size > 0 else 0
    cal_days = max(0.0, float(end_ts - start_ts + tf_ns) / _DAY_NS_F) if eq_ts.size > 0 else 0.0
    asset_label = result._asset_class.value if result._asset_class is not None else "crypto"

    return TearsheetData(
        title=title or f"{result.strategy_name} ({result.timeframe})",
        strategy_name=result.strategy_name,
        timeframe=result.timeframe,
        params=dict(result.params),
        asset_class=asset_label,
        initial_capital=result.initial_capital,
        final_equity=result.final_equity,
        net_pnl=net_pnl,
        trading_pnl=trading_pnl,
        funding_pnl=funding_pnl,
        commissions=commissions,
        start_ts=start_ts,
        end_ts=end_ts,
        bar_count=int(eq_ts.size),
        calendar_days=cal_days,
        metrics=dict(result.metrics),
        psr_value=psr_res.psr,
        min_trl_years=psr_res.min_trl_years,
        drawdowns=tuple(episodes),
        monthly_matrix=monthly_matrix,
        side_attribution=side_attr,
        exit_breakdown=exit_breakdown,
        eq_ts=eq_ts,
        eq_vals=eq_vals,
        hwm_vals=hwm_vals,
        dd_vals=dd_vals,
        bench_vals=bench_vals,
        benchmark_stats=bench_stats,
        ret_freq_label=ret_label,
        rolling_window=roll_win,
        rolling_ts=roll_ts,
        rolling_sharpe=roll_sharpe,
        rolling_vol=roll_vol,
        hist_edges=hist_edges,
        hist_counts=hist_counts,
        hist_mean=hist_mean,
        hist_var95=hist_var95,
        trade_ts=trade_ts,
        trade_pnls=trade_pnls,
        trade_cum_pnls=trade_cum_pnls,
    )


def tearsheet_to_dict(data: TearsheetData) -> dict[str, Any]:
    """Serialize ``TearsheetData`` into a strict JSON-safe structured dictionary."""
    m = data.metrics
    payload: dict[str, Any] = {
        "title": data.title,
        "strategy_name": data.strategy_name,
        "timeframe": data.timeframe,
        "params": dict(data.params),
        "asset_class": data.asset_class,
        "period": {
            "start": _fmt_date(data.start_ts),
            "end": _fmt_date(data.end_ts),
            "bars": data.bar_count,
            "calendar_days": round(data.calendar_days, 2),
        },
        "capital": {
            "initial_capital": data.initial_capital,
            "final_equity": data.final_equity,
            "net_pnl": data.net_pnl,
            "trading_pnl": data.trading_pnl,
            "funding_pnl": data.funding_pnl,
            "commissions": data.commissions,
        },
        "returns": {
            "total_return": m.get("total_return", 0.0),
            "cagr": m.get("cagr", 0.0),
            "volatility": m.get("volatility", 0.0),
            "downside_volatility": m.get("downside_volatility", 0.0),
            "sharpe": m.get("sharpe", 0.0),
            "sortino": m.get("sortino", 0.0),
            "calmar": m.get("calmar", 0.0),
            "omega": m.get("omega", 0.0),
            "martin_ratio": m.get("martin_ratio", 0.0),
            "recovery_factor": m.get("recovery_factor", 0.0),
            "gain_to_pain": m.get("gain_to_pain", 0.0),
        },
        "risk": {
            "max_drawdown": m.get("max_drawdown", 0.0),
            "avg_drawdown": m.get("avg_drawdown", 0.0),
            "ulcer_index": m.get("ulcer_index", 0.0),
            "max_drawdown_duration_bars": m.get("max_drawdown_duration_bars", 0),
            "max_drawdown_duration_days": m.get("max_drawdown_duration_days", 0.0),
            "time_underwater_pct": m.get("time_underwater_pct", 0.0),
            "skewness": m.get("skewness", 0.0),
            "kurtosis": m.get("kurtosis", 0.0),
            "var_95": m.get("var_95", 0.0),
            "cvar_95": m.get("cvar_95", 0.0),
            "var_99": m.get("var_99", 0.0),
            "cvar_99": m.get("cvar_99", 0.0),
            "tail_ratio": m.get("tail_ratio", 0.0),
        },
        "trades": {
            "trade_count": m.get("trade_count", 0),
            "win_rate": m.get("win_rate", 0.0),
            "profit_factor": m.get("profit_factor", 0.0),
            "payoff_ratio": m.get("payoff_ratio", 0.0),
            "expectancy": m.get("expectancy", 0.0),
            "t_stat": m.get("t_stat", 0.0),
            "avg_win": m.get("avg_win", 0.0),
            "avg_loss": m.get("avg_loss", 0.0),
            "largest_win": m.get("largest_win", 0.0),
            "largest_loss": m.get("largest_loss", 0.0),
            "max_consec_wins": m.get("max_consec_wins", 0),
            "max_consec_losses": m.get("max_consec_losses", 0),
            "avg_trade_duration_hours": m.get("avg_trade_duration_hours", 0.0),
            "kelly_fraction": m.get("kelly_fraction", 0.0),
            "exposure_pct": m.get("exposure_pct", 0.0),
            "turnover": m.get("turnover", 0.0),
            "fee_drag_pct": m.get("fee_drag_pct", 0.0),
            "stop_hit_rate": m.get("stop_hit_rate", 0.0),
        },
        "validation": {
            "psr": data.psr_value,
            "min_trl_years": data.min_trl_years,
        },
        "drawdowns": [
            {
                "rank": ep.rank,
                "peak": _fmt_datetime(ep.peak_ts),
                "trough": _fmt_datetime(ep.trough_ts),
                "recovery": _fmt_datetime(ep.recovery_ts) if ep.recovered else None,
                "depth": ep.depth,
                "duration_bars": ep.duration_bars,
                "duration_days": ep.duration_days,
                "recovery_bars": ep.recovery_bars,
                "recovered": ep.recovered,
            }
            for ep in data.drawdowns[:10]
        ],
        "side_attribution": [
            {
                "side": s.side,
                "count": s.count,
                "win_rate": s.win_rate,
                "net_pnl": s.net_pnl,
                "avg_pnl": s.avg_pnl,
                "profit_factor": s.profit_factor,
                "avg_duration_hours": s.avg_duration_hours,
            }
            for s in data.side_attribution
        ],
        "exit_breakdown": dict(data.exit_breakdown),
        "monthly": [
            {
                "year": yr,
                "months": {
                    _MONTH_NAMES[i]: vals[i] for i in range(12) if vals[i] is not None
                },
                "ytd": ytd,
            }
            for yr, vals, ytd in data.monthly_matrix
        ],
        "benchmark": (
            {
                "total_return": data.benchmark_stats.total_return,
                "cagr": data.benchmark_stats.cagr,
                "volatility": data.benchmark_stats.volatility,
                "sharpe": data.benchmark_stats.sharpe,
                "max_drawdown": data.benchmark_stats.max_drawdown,
                "excess_return": data.benchmark_stats.excess_return,
                "alpha": data.benchmark_stats.alpha,
                "beta": data.benchmark_stats.beta,
                "correlation": data.benchmark_stats.correlation,
                "information_ratio": data.benchmark_stats.information_ratio,
                "up_capture": data.benchmark_stats.up_capture,
                "down_capture": data.benchmark_stats.down_capture,
            }
            if data.benchmark_stats is not None
            else None
        ),
    }
    return _vstats._to_json_value(payload)


# ---------------------------------------------------------------------------
# Pure-Python Unicode Braille Chart Renderer (Terminal & Markdown)
# ---------------------------------------------------------------------------


def _draw_braille_line(
    grid: list[list[int]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    px_w: int,
    px_h: int,
) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    steps = max(dx, dy, 1)
    for s in range(steps + 1):
        t = s / float(steps)
        px = min(px_w - 1, max(0, round(x0 + (x1 - x0) * t)))
        py = min(px_h - 1, max(0, round(y0 + (y1 - y0) * t)))
        grid[py // 4][px // 2] |= _BRAILLE_BITS[px % 2][py % 4]


def _render_braille_chart(
    ts_ns: np.ndarray,
    values: np.ndarray,
    *,
    title: str,
    width: int = 76,
    height: int = 10,
    y_formatter: Any = _fmt_compact_money,
    ref_value: float | None = None,
    fill_to_ref: bool = False,
    overlay: np.ndarray | None = None,
    legend: str | None = None,
) -> str:
    """Render a crisp 2x4 sub-pixel Unicode Braille chart with axes and date labels."""
    y_label_w = 10
    plot_cols = max(24, width - y_label_w - 3)
    plot_rows = max(4, height)

    if values.size == 0 or not bool(np.any(np.isfinite(values))):
        return f"{title}\n  (no data)"

    vals = values.astype(np.float64, copy=False)
    y_min = float(np.nanmin(vals))
    y_max = float(np.nanmax(vals))
    if overlay is not None and overlay.size == vals.size and bool(np.any(np.isfinite(overlay))):
        y_min = min(y_min, float(np.nanmin(overlay)))
        y_max = max(y_max, float(np.nanmax(overlay)))
    if ref_value is not None and math.isfinite(ref_value):
        y_min = min(y_min, ref_value)
        y_max = max(y_max, ref_value)
    if abs(y_max - y_min) < 1e-12:
        pad = max(abs(y_max) * 0.05, 1.0)
        y_min -= pad
        y_max += pad

    px_w = plot_cols * 2
    px_h = plot_rows * 4
    grid: list[list[int]] = [[0] * plot_cols for _ in range(plot_rows)]

    def _to_py(v: float) -> int:
        frac = (v - y_min) / (y_max - y_min)
        return min(px_h - 1, max(0, round((1.0 - frac) * (px_h - 1))))

    if ref_value is not None and math.isfinite(ref_value):
        ref_py = _to_py(ref_value)
        for px in range(0, px_w, 4):
            grid[ref_py // 4][px // 2] |= _BRAILLE_BITS[px % 2][ref_py % 4]

    n = int(vals.size)
    if n == 1:
        py = _to_py(float(vals[0]))
        _draw_braille_line(grid, 0, py, px_w - 1, py, px_w, px_h)
    else:
        # Sample onto pixel columns cleanly while preserving local extrema.
        sample_idx = (
            np.linspace(0, n - 1, min(n, px_w * 2), dtype=np.int64)
            if n > px_w * 2
            else np.arange(n, dtype=np.int64)
        )
        xs = np.round(sample_idx / float(n - 1) * (px_w - 1)).astype(np.int64)
        ys = np.array([_to_py(float(vals[i])) for i in sample_idx], dtype=np.int64)

        if overlay is not None and overlay.size == n:
            oys = np.array([_to_py(float(overlay[i])) for i in sample_idx], dtype=np.int64)
            for k in range(0, xs.size, 2):
                px = int(xs[k])
                py = int(oys[k])
                grid[py // 4][px // 2] |= _BRAILLE_BITS[px % 2][py % 4]

        ref_py = _to_py(ref_value) if ref_value is not None else px_h - 1
        for k in range(xs.size - 1):
            _draw_braille_line(
                grid, int(xs[k]), int(ys[k]), int(xs[k + 1]), int(ys[k + 1]), px_w, px_h
            )
            if fill_to_ref:
                px = int(xs[k])
                lo_y, hi_y = sorted((int(ys[k]), ref_py))
                for py in range(lo_y, hi_y + 1, 2):
                    grid[py // 4][px // 2] |= _BRAILLE_BITS[px % 2][py % 4]

    header = f"{title}  ({legend})" if legend else title
    lines: list[str] = [header]
    mid_row = plot_rows // 2
    for r in range(plot_rows):
        if r == 0:
            lbl = y_formatter(y_max)
        elif r == plot_rows - 1:
            lbl = y_formatter(y_min)
        elif r == mid_row:
            lbl = y_formatter(0.5 * (y_min + y_max))
        else:
            lbl = ""
        row_chars = "".join(chr(0x2800 | bits) for bits in grid[r])
        lines.append(f"{lbl:>{y_label_w}} │{row_chars}│")

    lines.append(f"{'':>{y_label_w}} └{'─' * plot_cols}┘")
    if ts_ns.size > 0 and int(ts_ns[0]) > 0:
        d_start = _fmt_date(int(ts_ns[0]))
        d_mid = _fmt_date(int(ts_ns[ts_ns.size // 2]))
        d_end = _fmt_date(int(ts_ns[-1]))
        axis_line = [" "] * plot_cols
        for i, ch in enumerate(d_start[:plot_cols]):
            axis_line[i] = ch
        mid_pos = max(len(d_start) + 1, (plot_cols - len(d_mid)) // 2)
        if mid_pos + len(d_mid) < plot_cols - len(d_end):
            for i, ch in enumerate(d_mid):
                axis_line[mid_pos + i] = ch
        end_pos = max(0, plot_cols - len(d_end))
        for i, ch in enumerate(d_end[:plot_cols]):
            axis_line[end_pos + i] = ch
        lines.append(f"{'':>{y_label_w}}  {''.join(axis_line)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Terminal Renderer
# ---------------------------------------------------------------------------


def _format_two_col_kv(
    left_title: str,
    left_rows: Sequence[tuple[str, str]],
    right_title: str,
    right_rows: Sequence[tuple[str, str]],
    *,
    col_width: int = 38,
) -> str:
    n_rows = max(len(left_rows), len(right_rows))
    lines = [
        f"{left_title:<{col_width}}  {right_title}",
        f"{'─' * col_width}  {'─' * col_width}",
    ]
    for i in range(n_rows):
        if i < len(left_rows):
            lk, lv = left_rows[i]
            gap = max(1, col_width - len(lk) - len(lv))
            l_str = f"{lk}{' ' * gap}{lv}"
        else:
            l_str = " " * col_width
        if i < len(right_rows):
            rk, rv = right_rows[i]
            gap = max(1, col_width - len(rk) - len(rv))
            r_str = f"{rk}{' ' * gap}{rv}"
        else:
            r_str = ""
        lines.append(f"{l_str}  {r_str}".rstrip())
    return "\n".join(lines)


def _metric_sections(
    data: TearsheetData,
) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    m = data.metrics
    returns_rows = [
        ("Total Return", _fmt_pct(float(m["total_return"]), signed=True)),
        ("CAGR", _fmt_pct(float(m["cagr"]), signed=True)),
        ("Ann. Volatility", _fmt_pct(float(m["volatility"]))),
        ("Sharpe Ratio", _fmt_num(float(m["sharpe"]), decimals=3)),
        ("Sortino Ratio", _fmt_num(float(m["sortino"]), decimals=3)),
        ("Calmar Ratio", _fmt_num(float(m["calmar"]), decimals=3)),
        ("Omega Ratio", _fmt_num(float(m["omega"]), decimals=3)),
        ("Martin Ratio", _fmt_num(float(m["martin_ratio"]), decimals=3)),
        ("Recovery Factor", _fmt_num(float(m["recovery_factor"]), decimals=3)),
        ("Gain-to-Pain", _fmt_num(float(m["gain_to_pain"]), decimals=3)),
    ]
    risk_rows = [
        ("Max Drawdown", _fmt_pct(-abs(float(m["max_drawdown"])))),
        ("Avg Drawdown", _fmt_pct(-abs(float(m["avg_drawdown"])))),
        ("Ulcer Index", _fmt_pct(float(m["ulcer_index"]))),
        (
            "Max DD Duration",
            f"{float(m['max_drawdown_duration_days']):.1f}d "
            f"({int(m['max_drawdown_duration_bars'])}b)",
        ),
        ("Time Underwater", _fmt_pct(float(m["time_underwater_pct"]), decimals=1)),
        ("VaR (95% / 99%)", f"{_fmt_pct(float(m['var_95']))} / {_fmt_pct(float(m['var_99']))}"),
        ("CVaR (95% / 99%)", f"{_fmt_pct(float(m['cvar_95']))} / {_fmt_pct(float(m['cvar_99']))}"),
        ("Tail Ratio (95/5)", _fmt_num(float(m["tail_ratio"]), decimals=2)),
        ("Skew / Excess Kurt", f"{float(m['skewness']):+.2f} / {float(m['kurtosis']):+.2f}"),
        ("PSR (SR > 0)", _fmt_pct(data.psr_value, decimals=1)),
    ]
    trade_rows = [
        ("Trades", f"{int(m['trade_count']):,}"),
        ("Win Rate", _fmt_pct(float(m["win_rate"]), decimals=1)),
        ("Profit Factor", _fmt_num(float(m["profit_factor"]), decimals=3)),
        ("Payoff Ratio", _fmt_num(float(m["payoff_ratio"]), decimals=2)),
        ("Expectancy", _fmt_money(float(m["expectancy"]), signed=True)),
        ("Trade t-stat", _fmt_num(float(m["t_stat"]), decimals=2, signed=True)),
        (
            "Avg Win / Loss",
            f"{_fmt_money(float(m['avg_win']))} / {_fmt_money(float(m['avg_loss']))}",
        ),
        (
            "Best / Worst",
            f"{_fmt_money(float(m['largest_win']))} / {_fmt_money(float(m['largest_loss']))}",
        ),
        (
            "Max Win/Loss Streak",
            f"{int(m['max_consec_wins'])} / {int(m['max_consec_losses'])}",
        ),
        ("Avg Hold Time", f"{float(m['avg_trade_duration_hours']):.1f}h"),
    ]
    exec_rows = [
        ("Initial Capital", _fmt_money(data.initial_capital)),
        ("Final Equity", _fmt_money(data.final_equity)),
        ("Net PnL", _fmt_money(data.net_pnl, signed=True)),
        ("Trading PnL (Gross)", _fmt_money(data.trading_pnl, signed=True)),
        ("Funding PnL", _fmt_money(data.funding_pnl, signed=True)),
        ("Commissions", _fmt_money(-abs(data.commissions))),
        ("Fee Drag", _fmt_pct(float(m["fee_drag_pct"]), decimals=3)),
        ("Turnover", f"{float(m['turnover']):.2f}x"),
        ("Exposure", _fmt_pct(float(m["exposure_pct"]), decimals=1)),
        (
            "Kelly / Stop Rate",
            f"{_fmt_pct(float(m['kelly_fraction']), decimals=1)} / "
            f"{_fmt_pct(float(m['stop_hit_rate']), decimals=1)}",
        ),
    ]
    return returns_rows, risk_rows, trade_rows, exec_rows


def render_terminal(data: TearsheetData, *, width: int = 80) -> str:
    """Render a compact, agent- and terminal-friendly tearsheet with Braille charts."""
    w = max(68, width)
    col_w = max(32, (w - 2) // 2)
    sections: list[str] = []

    period = (
        f"{_fmt_date(data.start_ts)} -> {_fmt_date(data.end_ts)} "
        f"({data.bar_count:,} bars, {data.calendar_days:.1f}d)"
        if data.bar_count > 0 and data.start_ts > 0
        else f"{data.bar_count:,} bars"
    )
    rule = "═" * w
    eq_span = f"{_fmt_money(data.initial_capital)} -> {_fmt_money(data.final_equity)}"
    sections.append(
        "\n".join(
            [
                rule,
                f"  {data.title}  [{data.asset_class}]",
                f"  {period}  |  {eq_span} "
                f"({_fmt_pct(float(data.metrics['total_return']), signed=True)})",
                rule,
            ]
        )
    )

    eq_legend = "strategy + benchmark(dotted)" if data.bench_vals is not None else None
    sections.append(
        _render_braille_chart(
            data.eq_ts,
            data.eq_vals,
            title="Equity Curve",
            width=w,
            height=10,
            y_formatter=_fmt_compact_money,
            ref_value=data.initial_capital,
            overlay=data.bench_vals,
            legend=eq_legend,
        )
    )
    sections.append(
        _render_braille_chart(
            data.eq_ts,
            -data.dd_vals * 100.0,
            title="Underwater Drawdown (%)",
            width=w,
            height=6,
            y_formatter=lambda v: f"{v:+.1f}%",
            ref_value=0.0,
            fill_to_ref=True,
        )
    )

    ret_rows, risk_rows, trade_rows, exec_rows = _metric_sections(data)
    sections.append(
        _format_two_col_kv("Returns & Ratios", ret_rows, "Risk & Tail", risk_rows, col_width=col_w)
    )
    sections.append(
        _format_two_col_kv("Trades", trade_rows, "Capital & Execution", exec_rows, col_width=col_w)
    )

    if data.benchmark_stats is not None:
        b = data.benchmark_stats
        b_left = [
            ("Bench Return", _fmt_pct(b.total_return, signed=True)),
            ("Bench CAGR", _fmt_pct(b.cagr, signed=True)),
            ("Bench Sharpe", _fmt_num(b.sharpe, decimals=3)),
            ("Bench Max DD", _fmt_pct(-abs(b.max_drawdown))),
            ("Excess Return", _fmt_pct(b.excess_return, signed=True)),
        ]
        b_right = [
            ("Alpha (Ann.)", _fmt_pct(b.alpha, signed=True)),
            ("Beta", _fmt_num(b.beta, decimals=3)),
            ("Correlation", _fmt_num(b.correlation, decimals=3)),
            ("Info Ratio", _fmt_num(b.information_ratio, decimals=3)),
            ("Up / Down Capture", f"{b.up_capture * 100:.0f}% / {b.down_capture * 100:.0f}%"),
        ]
        sections.append(
            _format_two_col_kv("Benchmark", b_left, "Relative", b_right, col_width=col_w)
        )

    if data.drawdowns:
        dd_lines = [
            "Top Drawdown Episodes",
            f"  {'#':>2}  {'Peak':<10}  {'Trough':<10}  {'Recovery':<10}  {'Depth':>8}  {'Dur':>7}",
            f"  {'─' * 57}",
        ]
        for ep in data.drawdowns[:5]:
            rec = _fmt_date(ep.recovery_ts) if ep.recovered else "ongoing"
            dd_lines.append(
                f"  {ep.rank:>2}  {_fmt_date(ep.peak_ts):<10}  {_fmt_date(ep.trough_ts):<10}  "
                f"{rec:<10}  {_fmt_pct(-ep.depth):>8}  {ep.duration_days:>6.1f}d"
            )
        sections.append("\n".join(dd_lines))

    if data.monthly_matrix:
        hdr = "  Year  " + " ".join(f"{m:>5}" for m in _MONTH_NAMES) + "    YTD"
        m_lines = ["Monthly Returns (%)", hdr, "  " + "─" * (len(hdr) - 2)]
        for yr, vals, ytd in data.monthly_matrix:
            cells = " ".join(
                f"{val * 100.0:+5.1f}" if val is not None else "    ·" for val in vals
            )
            m_lines.append(f"  {yr:<4}  {cells}  {ytd * 100.0:+5.1f}%")
        sections.append("\n".join(m_lines))

    if data.side_attribution or data.exit_breakdown:
        attr_lines: list[str] = []
        if data.side_attribution:
            attr_lines.append("Long vs Short Attribution")
            attr_lines.extend(
                f"  {s.side:<5}  n={s.count:<5}  WR={_fmt_pct(s.win_rate, decimals=1):>6}  "
                f"PF={_fmt_num(s.profit_factor, decimals=2):>6}  "
                f"PnL={_fmt_money(s.net_pnl, signed=True):>12}  "
                f"AvgHold={s.avg_duration_hours:.1f}h"
                for s in data.side_attribution
            )
        if data.exit_breakdown:
            exits_str = ", ".join(f"{lbl}={cnt}" for lbl, cnt in data.exit_breakdown)
            attr_lines.append(f"Exits: {exits_str}")
        sections.append("\n".join(attr_lines))

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Markdown Renderer (Agent & PR / Research Log Friendly)
# ---------------------------------------------------------------------------


def render_markdown(data: TearsheetData, *, width: int = 76) -> str:
    """Render a clean GitHub-Flavored Markdown tearsheet with fenced Braille charts."""
    parts: list[str] = []
    period = (
        f"`{_fmt_date(data.start_ts)}` to `{_fmt_date(data.end_ts)}` "
        f"({data.bar_count:,} bars, {data.calendar_days:.1f} days)"
        if data.bar_count > 0 and data.start_ts > 0
        else f"{data.bar_count:,} bars"
    )
    param_str = (
        " | **Params:** " + ", ".join(f"`{k}={v}`" for k, v in data.params.items())
        if data.params
        else ""
    )
    parts.append(
        f"# Tearsheet: {data.title}\n\n"
        f"**Period:** {period} | **Asset Class:** `{data.asset_class}` | "
        f"**Equity:** {_fmt_money(data.initial_capital)} -> {_fmt_money(data.final_equity)} "
        f"({_fmt_pct(float(data.metrics['total_return']), signed=True)}){param_str}"
    )

    ret_rows, risk_rows, trade_rows, exec_rows = _metric_sections(data)
    kpi_lines = [
        "## Performance Summary",
        "",
        "| Returns & Ratios | Value | Risk & Tail | Value |",
        "| :--- | ---: | :--- | ---: |",
    ]
    for i in range(max(len(ret_rows), len(risk_rows))):
        lk, lv = ret_rows[i] if i < len(ret_rows) else ("", "")
        rk, rv = risk_rows[i] if i < len(risk_rows) else ("", "")
        kpi_lines.append(f"| {lk} | {lv} | {rk} | {rv} |")
    kpi_lines.extend(
        [
            "",
            "| Trades | Value | Capital & Execution | Value |",
            "| :--- | ---: | :--- | ---: |",
        ]
    )
    for i in range(max(len(trade_rows), len(exec_rows))):
        lk, lv = trade_rows[i] if i < len(trade_rows) else ("", "")
        rk, rv = exec_rows[i] if i < len(exec_rows) else ("", "")
        kpi_lines.append(f"| {lk} | {lv} | {rk} | {rv} |")
    parts.append("\n".join(kpi_lines))

    eq_chart = _render_braille_chart(
        data.eq_ts,
        data.eq_vals,
        title="Equity Curve",
        width=width,
        height=10,
        y_formatter=_fmt_compact_money,
        ref_value=data.initial_capital,
        overlay=data.bench_vals,
        legend="strategy + benchmark(dotted)" if data.bench_vals is not None else None,
    )
    dd_chart = _render_braille_chart(
        data.eq_ts,
        -data.dd_vals * 100.0,
        title="Underwater Drawdown (%)",
        width=width,
        height=6,
        y_formatter=lambda v: f"{v:+.1f}%",
        ref_value=0.0,
        fill_to_ref=True,
    )
    parts.append(f"## Equity & Drawdown\n\n```text\n{eq_chart}\n\n{dd_chart}\n```")

    if data.benchmark_stats is not None:
        b = data.benchmark_stats
        cap_str = f"{b.up_capture * 100:.0f}% / {b.down_capture * 100:.0f}%"
        b_rows = [
            (
                "Benchmark Return",
                _fmt_pct(b.total_return, signed=True),
                "Alpha (Ann.)",
                _fmt_pct(b.alpha, signed=True),
            ),
            (
                "Benchmark CAGR",
                _fmt_pct(b.cagr, signed=True),
                "Beta",
                _fmt_num(b.beta, decimals=3),
            ),
            (
                "Benchmark Sharpe",
                _fmt_num(b.sharpe, decimals=3),
                "Correlation",
                _fmt_num(b.correlation, decimals=3),
            ),
            (
                "Benchmark Max DD",
                _fmt_pct(-abs(b.max_drawdown)),
                "Info Ratio",
                _fmt_num(b.information_ratio, decimals=3),
            ),
            ("Excess Return", _fmt_pct(b.excess_return, signed=True), "Up / Down Capture", cap_str),
        ]
        bm_lines = [
            "## Benchmark Comparison",
            "",
            "| Metric | Value | Relative | Value |",
            "| :--- | ---: | :--- | ---: |",
            *(f"| {lk} | {lv} | {rk} | {rv} |" for lk, lv, rk, rv in b_rows),
        ]
        parts.append("\n".join(bm_lines))

    if data.monthly_matrix:
        m_lines = [
            "## Monthly Returns",
            "",
            "| Year | " + " | ".join(_MONTH_NAMES) + " | YTD |",
            "| :--- | " + " | ".join("---:" for _ in _MONTH_NAMES) + " | ---: |",
        ]
        for yr, vals, ytd in data.monthly_matrix:
            cells = " | ".join(
                f"{val * 100.0:+.1f}%" if val is not None else "—" for val in vals
            )
            m_lines.append(f"| **{yr}** | {cells} | **{ytd * 100.0:+.1f}%** |")
        parts.append("\n".join(m_lines))

    if data.drawdowns:
        dd_lines = [
            "## Top Drawdown Episodes",
            "",
            "| # | Peak | Trough | Recovery | Depth | Duration | Status |",
            "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
        for ep in data.drawdowns[:5]:
            rec = _fmt_date(ep.recovery_ts) if ep.recovered else "—"
            status = "Recovered" if ep.recovered else "Ongoing"
            dd_lines.append(
                f"| {ep.rank} | {_fmt_date(ep.peak_ts)} | {_fmt_date(ep.trough_ts)} | "
                f"{rec} | {_fmt_pct(-ep.depth)} | "
                f"{ep.duration_days:.1f}d ({ep.duration_bars}b) | {status} |"
            )
        parts.append("\n".join(dd_lines))

    if data.side_attribution:
        s_lines = [
            "## Long vs Short Attribution",
            "",
            "| Side | Trades | Win Rate | Profit Factor | Net PnL | Avg PnL | Avg Hold |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        s_lines.extend(
            f"| {s.side} | {s.count} | {_fmt_pct(s.win_rate, decimals=1)} | "
            f"{_fmt_num(s.profit_factor, decimals=2)} | {_fmt_money(s.net_pnl, signed=True)} | "
            f"{_fmt_money(s.avg_pnl, signed=True)} | {s.avg_duration_hours:.1f}h |"
            for s in data.side_attribution
        )
        parts.append("\n".join(s_lines))

    if data.exit_breakdown:
        e_lines = [
            "## Execution & Exit Diagnostics",
            "",
            "| Reason | Count |",
            "| :--- | ---: |",
        ]
        for lbl, cnt in data.exit_breakdown:
            e_lines.append(f"| {lbl} | {cnt:,} |")
        parts.append("\n".join(e_lines))

    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# HTML / uPlot Renderer (CDN uPlot + IBM Plex Mono + Quant Paper/Blueprint)
# ---------------------------------------------------------------------------


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` block."""
    raw = json.dumps(_vstats._to_json_value(obj), separators=(",", ":"), allow_nan=False)
    return raw.replace("</", "<\\/")


def _heatmap_cell_attrs(val: float) -> str:
    mag = min(1.0, abs(val) / 0.12)
    alpha = 0.10 + 0.36 * mag
    cls = "hm hm-pos" if val >= 0.0 else "hm hm-neg"
    return f"class='{cls}' style='--hm-a:{alpha:.2f}'"


def _build_html_tables(data: TearsheetData) -> dict[str, str]:
    m = data.metrics
    cards_spec = [
        (
            "Total Return",
            _fmt_pct(float(m["total_return"]), signed=True),
            f"CAGR {_fmt_pct(float(m['cagr']), signed=True)}",
            "pos" if float(m["total_return"]) >= 0 else "neg",
        ),
        (
            "Sharpe Ratio",
            _fmt_num(float(m["sharpe"]), decimals=3),
            f"Sortino {_fmt_num(float(m['sortino']), decimals=3)}",
            "pos" if float(m["sharpe"]) > 0 else ("neg" if float(m["sharpe"]) < 0 else "neu"),
        ),
        (
            "Max Drawdown",
            _fmt_pct(-abs(float(m["max_drawdown"]))),
            f"Calmar {_fmt_num(float(m['calmar']), decimals=2)} · "
            f"{float(m['max_drawdown_duration_days']):.1f}d",
            "neg" if float(m["max_drawdown"]) > 0 else "neu",
        ),
        (
            "Profit Factor",
            _fmt_num(float(m["profit_factor"]), decimals=2),
            f"WR {_fmt_pct(float(m['win_rate']), decimals=1)} · "
            f"Payoff {_fmt_num(float(m['payoff_ratio']), decimals=2)}",
            "pos" if float(m["profit_factor"]) > 1.0 else "neu",
        ),
        (
            "Ann. Volatility",
            _fmt_pct(float(m["volatility"])),
            f"Ulcer {_fmt_pct(float(m['ulcer_index']))} · "
            f"Omega {_fmt_num(float(m['omega']), decimals=2)}",
            "neu",
        ),
        (
            "VaR / CVaR 95%",
            _fmt_pct(float(m["var_95"])),
            f"CVaR {_fmt_pct(float(m['cvar_95']))} · "
            f"Tail {_fmt_num(float(m['tail_ratio']), decimals=2)}",
            "neu",
        ),
        (
            "PSR (SR > 0)",
            _fmt_pct(data.psr_value, decimals=1),
            f"t-stat {_fmt_num(float(m['t_stat']), decimals=2, signed=True)} · "
            f"Skew {float(m['skewness']):+.2f}",
            "pos" if data.psr_value >= 0.95 else "neu",
        ),
        (
            "Trades & Costs",
            f"{int(m['trade_count']):,}",
            f"Fee {_fmt_pct(float(m['fee_drag_pct']), decimals=2)} · "
            f"Fund {_fmt_money(data.funding_pnl, signed=True)}",
            "neu",
        ),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(lbl)}</div>'
        f'<div class="kpi-val {cls}">{html.escape(val)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div></div>'
        for lbl, val, sub, cls in cards_spec
    )

    ret_rows, risk_rows, trade_rows, exec_rows = _metric_sections(data)

    def _kv_table(idx: str, title: str, rows: Sequence[tuple[str, str]]) -> str:
        body = "".join(
            f"<tr><td>{html.escape(k)}</td><td class='num'>{html.escape(v)}</td></tr>"
            for k, v in rows
        )
        return (
            f'<div class="card"><div class="sec-head">'
            f'<span class="sec-idx">{idx}</span><h3>{html.escape(title)}</h3></div>'
            f'<table class="kv"><tbody>{body}</tbody></table></div>'
        )

    metrics_grid = "".join(
        [
            _kv_table("A1", "Returns & Ratios", ret_rows),
            _kv_table("A2", "Risk & Tail", risk_rows),
            _kv_table("A3", "Trades", trade_rows),
            _kv_table("A4", "Capital & Execution", exec_rows),
        ]
    )

    if data.monthly_matrix:
        hdr = "".join(f"<th>{mn}</th>" for mn in _MONTH_NAMES)
        m_rows: list[str] = []
        for yr, vals, ytd in data.monthly_matrix:
            tds: list[str] = [f"<td class='yr'>{yr}</td>"]
            for val in vals:
                if val is None:
                    tds.append("<td class='hm empty'>·</td>")
                else:
                    tds.append(f"<td {_heatmap_cell_attrs(val)}>{val * 100.0:+.1f}%</td>")
            ytd_cls = "hm ytd hm-pos" if ytd >= 0.0 else "hm ytd hm-neg"
            ytd_a = 0.14 + 0.36 * min(1.0, abs(ytd) / 0.25)
            tds.append(f"<td class='{ytd_cls}' style='--hm-a:{ytd_a:.2f}'>{ytd * 100.0:+.1f}%</td>")
            m_rows.append(f"<tr>{''.join(tds)}</tr>")
        monthly_html = (
            '<div class="card"><div class="sec-head"><span class="sec-idx">05</span>'
            '<h3>Monthly Returns Matrix</h3></div>'
            '<div class="table-wrap"><table class="heatmap">'
            f"<thead><tr><th>Year</th>{hdr}<th>YTD</th></tr></thead>"
            f"<tbody>{''.join(m_rows)}</tbody></table></div></div>"
        )
    else:
        monthly_html = ""

    if data.drawdowns:
        dd_rows = "".join(
            "<tr>"
            f"<td class='num muted'>{ep.rank}</td>"
            f"<td class='mono'>{html.escape(_fmt_date(ep.peak_ts))}</td>"
            f"<td class='mono'>{html.escape(_fmt_date(ep.trough_ts))}</td>"
            f"<td class='mono'>"
            f"{html.escape(_fmt_date(ep.recovery_ts) if ep.recovered else 'Ongoing')}</td>"
            f"<td class='num neg'>{html.escape(_fmt_pct(-ep.depth))}</td>"
            f"<td class='num'>{ep.duration_days:.1f}d ({ep.duration_bars}b)</td>"
            "</tr>"
            for ep in data.drawdowns[:5]
        )
        dd_html = (
            '<div class="card"><div class="sec-head"><span class="sec-idx">B1</span>'
            '<h3>Top Drawdown Episodes</h3></div>'
            '<div class="table-wrap"><table class="data">'
            "<thead><tr><th>#</th><th>Peak</th><th>Trough</th><th>Recovery</th>"
            "<th class='num'>Depth</th><th class='num'>Duration</th></tr></thead>"
            f"<tbody>{dd_rows}</tbody></table></div></div>"
        )
    else:
        dd_html = (
            '<div class="card"><div class="sec-head"><span class="sec-idx">B1</span>'
            '<h3>Top Drawdown Episodes</h3></div>'
            '<p class="muted">No underwater drawdown episodes recorded.</p></div>'
        )

    extra_cards: list[str] = []
    if data.side_attribution:
        s_rows = "".join(
            "<tr>"
            f"<td>{html.escape(s.side)}</td>"
            f"<td class='num'>{s.count}</td>"
            f"<td class='num'>{html.escape(_fmt_pct(s.win_rate, decimals=1))}</td>"
            f"<td class='num'>{html.escape(_fmt_num(s.profit_factor, decimals=2))}</td>"
            f"<td class='num {'pos' if s.net_pnl >= 0 else 'neg'}'>"
            f"{html.escape(_fmt_money(s.net_pnl, signed=True))}</td>"
            f"<td class='num'>{s.avg_duration_hours:.1f}h</td>"
            "</tr>"
            for s in data.side_attribution
        )
        extra_cards.append(
            '<div class="card"><div class="sec-head"><span class="sec-idx">B2</span>'
            '<h3>Long vs Short Attribution</h3></div>'
            '<div class="table-wrap"><table class="data">'
            "<thead><tr><th>Side</th><th class='num'>Trades</th><th class='num'>Win Rate</th>"
            "<th class='num'>PF</th><th class='num'>Net PnL</th>"
            "<th class='num'>Avg Hold</th></tr></thead>"
            f"<tbody>{s_rows}</tbody></table></div></div>"
        )
    if data.exit_breakdown:
        e_rows = "".join(
            f"<tr><td>{html.escape(lbl)}</td><td class='num'>{cnt:,}</td></tr>"
            for lbl, cnt in data.exit_breakdown
        )
        extra_cards.append(
            '<div class="card"><div class="sec-head"><span class="sec-idx">B3</span>'
            '<h3>Execution &amp; Exit Diagnostics</h3></div>'
            f'<table class="kv"><tbody>{e_rows}</tbody></table></div>'
        )
    if data.benchmark_stats is not None:
        b = data.benchmark_stats
        b_rows = [
            ("Benchmark Return", _fmt_pct(b.total_return, signed=True)),
            ("Benchmark CAGR", _fmt_pct(b.cagr, signed=True)),
            ("Benchmark Sharpe", _fmt_num(b.sharpe, decimals=3)),
            ("Benchmark Max DD", _fmt_pct(-abs(b.max_drawdown))),
            ("Excess Return", _fmt_pct(b.excess_return, signed=True)),
            ("Alpha (Ann.)", _fmt_pct(b.alpha, signed=True)),
            ("Beta / Corr", f"{b.beta:.3f} / {b.correlation:.3f}"),
            ("Information Ratio", _fmt_num(b.information_ratio, decimals=3)),
            ("Up / Down Capture", f"{b.up_capture * 100:.0f}% / {b.down_capture * 100:.0f}%"),
        ]
        extra_cards.append(_kv_table("B4", "Benchmark Comparison", b_rows))

    return {
        "kpi_html": kpi_html,
        "metrics_grid": metrics_grid,
        "monthly_html": monthly_html,
        "dd_html": dd_html,
        "extra_html": "".join(extra_cards),
    }


def render_html(data: TearsheetData, *, theme: TearsheetTheme = "auto") -> str:
    """Render an interactive Quant Paper/Blueprint HTML tearsheet via CDN uPlot & IBM Plex Mono."""
    resolved_theme = resolve_theme(theme)
    parts = _build_html_tables(data)

    if data.eq_ts.size > 0:
        dd_peak_idx = int(np.argmax(data.dd_vals)) if data.dd_vals.size > 0 else 0
        idx = _lttb_downsample_indices(
            data.eq_ts, data.eq_vals, _MAX_HTML_POINTS, must_keep=(dd_peak_idx,)
        )
        ts_sec = (data.eq_ts[idx] / 1e9).tolist()
        eq_s = np.round(data.eq_vals[idx], 4).tolist()
        hwm_s = np.round(data.hwm_vals[idx], 4).tolist()
        dd_s = np.round(-data.dd_vals[idx] * 100.0, 4).tolist()
        bench_s = (
            np.round(data.bench_vals[idx], 4).tolist() if data.bench_vals is not None else None
        )
    else:
        ts_sec, eq_s, hwm_s, dd_s, bench_s = [], [], [], [], None

    if data.rolling_ts.size > 0:
        r_idx = _lttb_downsample_indices(data.rolling_ts, data.rolling_sharpe, _MAX_HTML_POINTS)
        roll_sec = (data.rolling_ts[r_idx] / 1e9).tolist()
        roll_sh = np.round(data.rolling_sharpe[r_idx], 4).tolist()
        roll_vo = np.round(data.rolling_vol[r_idx] * 100.0, 4).tolist()
    else:
        roll_sec, roll_sh, roll_vo = [], [], []

    if data.hist_counts.size > 0:
        hist_centers = np.round(
            0.5 * (data.hist_edges[:-1] + data.hist_edges[1:]) * 100.0, 4
        ).tolist()
        hist_counts = data.hist_counts.astype(int).tolist()
    else:
        hist_centers, hist_counts = [], []

    if data.trade_pnls.size > 0:
        t_x = list(range(1, int(data.trade_pnls.size) + 1))
        t_pos = [round(v, 4) if v >= 0.0 else None for v in data.trade_pnls.tolist()]
        t_neg = [round(v, 4) if v < 0.0 else None for v in data.trade_pnls.tolist()]
        t_cum = np.round(data.trade_cum_pnls, 4).tolist()
    else:
        t_x, t_pos, t_neg, t_cum = [], [], [], []

    chart_payload = _safe_json_for_script(
        {
            "theme": resolved_theme,
            "initialCapital": data.initial_capital,
            "ts": ts_sec,
            "equity": eq_s,
            "hwm": hwm_s,
            "drawdown": dd_s,
            "benchmark": bench_s,
            "rollingTs": roll_sec,
            "rollingSharpe": roll_sh,
            "rollingVol": roll_vo,
            "rollingWindow": data.rolling_window,
            "retFreqLabel": data.ret_freq_label,
            "histX": hist_centers,
            "histY": hist_counts,
            "histMean": round(data.hist_mean * 100.0, 4),
            "histVar95": round(data.hist_var95 * 100.0, 4),
            "tradeX": t_x,
            "tradePos": t_pos,
            "tradeNeg": t_neg,
            "tradeCum": t_cum,
        }
    )

    period = (
        f"{_fmt_date(data.start_ts)} → {_fmt_date(data.end_ts)} · "
        f"{data.bar_count:,} bars · {data.calendar_days:.1f}d"
        if data.bar_count > 0 and data.start_ts > 0
        else f"{data.bar_count:,} bars"
    )
    params_badge = (
        " · ".join(f"{k}={v}" for k, v in data.params.items()) if data.params else ""
    )
    meta_line = f"{period} · {data.asset_class}" + (f" · {params_badge}" if params_badge else "")
    html_theme_attr = "" if resolved_theme == "auto" else f' data-theme="{resolved_theme}"'

    roll_sub = f"({data.rolling_window}-period {html.escape(data.ret_freq_label)})"
    rolling_section = (
        '<div class="card"><div class="chart-head">'
        '<div class="sec-head"><span class="sec-idx">03</span>'
        f'<h3>Rolling Sharpe &amp; Volatility <span class="muted">{roll_sub}</span>'
        '</h3></div></div><div id="chart-rolling" class="chart-box"></div></div>'
        if roll_sec
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en"{html_theme_attr}>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{html.escape(data.title)} — naughty Tearsheet</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{_PLEX_FONTS_CSS}">
<link rel="stylesheet" href="{_UPLOT_CDN_CSS}">
<style>
/* Quant Research Paper (Light) & Blueprint Slate (Dark) */
:root {{
  --bg: #f8f7f2;
  --grid-line: rgba(30, 58, 138, 0.045);
  --surface: #ffffff;
  --surface-alt: #f3f1e9;
  --border: #e3dfd2;
  --border-strong: #cbc4b0;
  --text: #141821;
  --muted: #5c6577;
  --accent: #1d4ed8;
  --accent-soft: rgba(29, 78, 216, 0.11);
  --pos: #047857;
  --neg: #be123c;
  --warn: #b45309;
  --hm-pos-rgb: 4, 120, 87;
  --hm-neg-rgb: 190, 18, 60;
  --shadow: 0 1px 2px rgba(20, 24, 33, 0.04);
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg: #080c12;
    --grid-line: rgba(56, 189, 248, 0.042);
    --surface: #0e141f;
    --surface-alt: #131b29;
    --border: #1c2738;
    --border-strong: #2c3d55;
    --text: #e6edf5;
    --muted: #8294ad;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --pos: #10b981;
    --neg: #f43f5e;
    --warn: #f59e0b;
    --hm-pos-rgb: 16, 185, 129;
    --hm-neg-rgb: 244, 63, 94;
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
  }}
}}
:root[data-theme="dark"] {{
  --bg: #080c12;
  --grid-line: rgba(56, 189, 248, 0.042);
  --surface: #0e141f;
  --surface-alt: #131b29;
  --border: #1c2738;
  --border-strong: #2c3d55;
  --text: #e6edf5;
  --muted: #8294ad;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.14);
  --pos: #10b981;
  --neg: #f43f5e;
  --warn: #f59e0b;
  --hm-pos-rgb: 16, 185, 129;
  --hm-neg-rgb: 244, 63, 94;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 28px 22px 36px;
  background-color: var(--bg);
  background-image:
    linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
    linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
  background-size: 24px 24px;
  color: var(--text);
  font-family: var(--sans);
  font-size: 13px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}}
.wrap {{ max-width: 1360px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
.header {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 12px; padding-bottom: 14px; border-bottom: 2px solid var(--border-strong);
}}
.title-block {{ display: flex; flex-direction: column; gap: 4px; }}
.eyebrow {{
  font-family: var(--mono); font-size: 10.5px; font-weight: 600; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--accent);
}}
.header h1 {{
  margin: 0; font-size: 22px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.2;
}}
.header-right {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
.meta {{
  color: var(--muted); font-size: 11.5px; font-family: var(--mono);
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
  background: var(--surface); border: 1px solid var(--border);
  padding: 4px 10px; border-radius: 4px;
}}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(154px, 1fr)); gap: 10px; }}
.kpi {{
  background: var(--surface); border: 1px solid var(--border);
  border-top: 2px solid var(--border-strong); border-radius: 4px;
  padding: 11px 13px; box-shadow: var(--shadow);
}}
.kpi-label {{
  color: var(--muted); font-family: var(--mono); font-size: 10px; font-weight: 500;
  text-transform: uppercase; letter-spacing: 0.08em;
}}
.kpi-val {{
  font-size: 19px; font-weight: 600; margin: 4px 0 3px;
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
  font-family: var(--mono); letter-spacing: -0.02em;
}}
.kpi-sub {{
  color: var(--muted); font-size: 10.5px; font-family: var(--mono);
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
.pos {{ color: var(--pos); }} .neg {{ color: var(--neg); }} .neu {{ color: var(--text); }}
.muted {{ color: var(--muted); font-weight: 400; font-size: 11.5px; }}
.mono {{
  font-family: var(--mono);
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
.card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 4px;
  padding: 15px 16px; box-shadow: var(--shadow);
}}
.sec-head {{ display: flex; align-items: baseline; gap: 8px; margin-bottom: 10px; }}
.sec-idx {{
  font-family: var(--mono); font-size: 10.5px; font-weight: 600; color: var(--accent);
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
  background: var(--accent-soft); padding: 1px 6px; border-radius: 3px; letter-spacing: 0.04em;
}}
.card h3 {{
  margin: 0; font-size: 12.5px; font-weight: 600; letter-spacing: 0.03em;
  text-transform: uppercase;
}}
.chart-head {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 8px; margin-bottom: 10px;
}}
.chart-head .sec-head {{ margin-bottom: 0; }}
.controls {{ display: flex; gap: 5px; }}
.btn {{
  background: var(--surface-alt); color: var(--text); border: 1px solid var(--border);
  border-radius: 3px; padding: 4px 10px; font-size: 11px; font-family: var(--mono);
  cursor: pointer; transition: border-color 0.12s ease, color 0.12s ease;
}}
.btn:hover, .btn.active {{
  border-color: var(--accent); color: var(--accent); background: var(--accent-soft);
}}
.chart-box {{ width: 100%; min-height: 170px; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
.grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(275px, 1fr)); gap: 16px; }}
.table-wrap {{ overflow-x: auto; }}
table {{
  width: 100%; border-collapse: collapse;
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
table.kv td, table.data th, table.data td {{
  padding: 5.5px 6px; border-bottom: 1px solid var(--border); font-size: 12px;
}}
table.kv tr:last-child td, table.data tr:last-child td {{ border-bottom: none; }}
table.kv td:first-child {{ color: var(--muted); }}
table.data th {{
  color: var(--muted); font-family: var(--mono); font-weight: 500; text-align: left;
  font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em;
  background: var(--surface-alt);
}}
.num {{
  text-align: right; font-family: var(--mono); font-size: 11.5px;
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
table.heatmap th, table.heatmap td {{
  padding: 6px 5px; text-align: right; font-size: 11px; border: 1px solid var(--border);
  font-family: var(--mono); font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
table.heatmap th {{
  color: var(--muted); font-weight: 500; background: var(--surface-alt);
  text-transform: uppercase; font-size: 10px; letter-spacing: 0.04em;
}}
table.heatmap td.yr {{ text-align: left; font-weight: 600; background: var(--surface-alt); }}
table.heatmap td.empty {{ color: var(--muted); text-align: center; }}
table.heatmap td.ytd {{ font-weight: 600; border-left: 2px solid var(--border-strong); }}
table.heatmap td.hm-pos {{ background: rgba(var(--hm-pos-rgb), var(--hm-a)); }}
table.heatmap td.hm-neg {{ background: rgba(var(--hm-neg-rgb), var(--hm-a)); }}
.uplot, .uplot .u-legend {{
  color: var(--text); font-size: 11px; font-family: var(--mono);
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
}}
.u-legend {{ text-align: left; padding-top: 6px; }}
.footer {{
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  color: var(--muted); font-family: var(--mono); font-size: 10.5px;
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1;
  padding-top: 8px; border-top: 1px solid var(--border);
}}
@media print {{
  body {{ padding: 8px; background-image: none; }}
  .btn {{ display: none; }}
  .card, .kpi {{ box-shadow: none; break-inside: avoid; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title-block">
      <div class="eyebrow">NAUGHTY // QUANT PERFORMANCE TEARSHEET</div>
      <h1>{html.escape(data.title)}</h1>
    </div>
    <div class="header-right">
      <div class="meta">{html.escape(meta_line)}</div>
      <button id="btn-theme" class="btn" type="button" title="Toggle theme">Theme</button>
    </div>
  </div>
  <div class="kpis">{parts["kpi_html"]}</div>
  <div class="card">
    <div class="chart-head">
      <div class="sec-head">
        <span class="sec-idx">01</span>
        <h3>Cumulative Equity Curve <span class="muted">(drag to zoom · dbl-click reset)</span></h3>
      </div>
      <div class="controls">
        <button id="btn-lin" class="btn active" type="button">Linear</button>
        <button id="btn-log" class="btn" type="button">Log</button>
        <button id="btn-reset" class="btn" type="button">Reset</button>
      </div>
    </div>
    <div id="chart-equity" class="chart-box"></div>
  </div>
  <div class="card">
    <div class="chart-head">
      <div class="sec-head"><span class="sec-idx">02</span><h3>Underwater Drawdown (%)</h3></div>
    </div>
    <div id="chart-dd" class="chart-box"></div>
  </div>
  {rolling_section}
  <div class="grid-2">
    <div class="card">
      <div class="chart-head">
        <div class="sec-head">
          <span class="sec-idx">04A</span>
          <h3>Return Distribution
            <span class="muted">({html.escape(data.ret_freq_label)} %)</span>
          </h3>
        </div>
      </div>
      <div id="chart-hist" class="chart-box"></div>
    </div>
    <div class="card">
      <div class="chart-head">
        <div class="sec-head">
          <span class="sec-idx">04B</span>
          <h3>Closed Trade PnL <span class="muted">(per trade &amp; cumulative)</span></h3>
        </div>
      </div>
      <div id="chart-trades" class="chart-box"></div>
    </div>
  </div>
  {parts["monthly_html"]}
  <div class="grid-4">{parts["metrics_grid"]}</div>
  <div class="grid-2">{parts["dd_html"]}{parts["extra_html"]}</div>
  <div class="footer">
    <span>naughty quant tearsheet · IBM Plex Mono · uPlot v1.6.32</span>
    <span>{html.escape(data.strategy_name)} · {html.escape(data.timeframe)}</span>
  </div>
</div>
<script src="{_UPLOT_CDN_JS}"></script>
<script>
(function() {{
  const D = {chart_payload};
  const root = document.documentElement;
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  let useLog = false;
  let charts = [];

  function isDark() {{
    const forced = root.getAttribute("data-theme");
    if (forced === "dark") return true;
    if (forced === "light") return false;
    return mq ? mq.matches : false;
  }}
  function palette() {{
    return isDark() ? {{
      grid: "rgba(130, 148, 173, 0.13)", tick: "#8294ad",
      eq: "#38bdf8", eqFill: "rgba(56, 189, 248, 0.08)",
      hwm: "rgba(130, 148, 173, 0.45)", bench: "#f59e0b",
      dd: "#f43f5e", ddFill: "rgba(244, 63, 94, 0.20)",
      pos: "#10b981", histFill: "rgba(56, 189, 248, 0.42)",
    }} : {{
      grid: "rgba(30, 58, 138, 0.09)", tick: "#5c6577",
      eq: "#1d4ed8", eqFill: "rgba(29, 78, 216, 0.07)",
      hwm: "rgba(92, 101, 119, 0.42)", bench: "#b45309",
      dd: "#be123c", ddFill: "rgba(190, 18, 60, 0.14)",
      pos: "#047857", histFill: "rgba(29, 78, 216, 0.36)",
    }};
  }}
  function syncThemeLabel() {{
    const btn = document.getElementById("btn-theme");
    if (btn) btn.textContent = isDark() ? "Paper Light" : "Blueprint Dark";
  }}
  function boxW(id) {{
    const el = document.getElementById(id);
    return el ? Math.max(260, Math.floor(el.clientWidth)) : 600;
  }}
  function emptyMsg(id, msg) {{
    const el = document.getElementById(id);
    if (!el) return;
    const style = "padding:30px 8px;text-align:center;";
    el.innerHTML = '<div class="muted mono" style="' + style + '">' + msg + "</div>";
  }}
  function fmtUsd(v) {{
    if (v == null) return "—";
    const av = Math.abs(v), s = v < 0 ? "-" : "";
    if (av >= 1e6) return s + "$" + (av / 1e6).toFixed(2) + "M";
    if (av >= 1e4) return s + "$" + (av / 1e3).toFixed(1) + "k";
    return s + "$" + av.toFixed(0);
  }}
  function fmtExactUsd(u, v) {{
    return v == null ? "—" : "$" + v.toLocaleString(undefined, {{ maximumFractionDigits: 2 }});
  }}
  function fmtPct2(u, v) {{ return v == null ? "—" : v.toFixed(2) + "%"; }}
  function fmtNum3(u, v) {{ return v == null ? "—" : v.toFixed(3); }}
  function fmtBarUsd(u, v) {{ return v == null ? "—" : fmtUsd(v); }}
  function axisBase(P, fmt) {{
    return {{
      stroke: P.tick,
      font: '11px "IBM Plex Mono", monospace',
      grid: {{ stroke: P.grid, width: 1 }},
      ticks: {{ stroke: P.grid }},
      values: fmt,
    }};
  }}

  function fmtIsoDate(sec) {{
    const d = new Date(sec * 1000);
    return isNaN(d.getTime()) ? "" : d.toISOString().slice(0, 10);
  }}
  function renderFallback(P) {{
    function makeCanvas(id, h) {{
      const el = document.getElementById(id);
      if (!el) return null;
      const w = boxW(id);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      el.innerHTML = "";
      const wrap = document.createElement("div");
      const leg = document.createElement("div");
      leg.className = "u-legend mono";
      leg.style.cssText = "display:flex;flex-wrap:wrap;gap:14px;padding:0 0 6px;font-size:11px;";
      const stage = document.createElement("div");
      stage.style.cssText = "position:relative;width:" + w + "px;height:" + h + "px;";
      const cv = document.createElement("canvas");
      cv.width = Math.floor(w * dpr); cv.height = Math.floor(h * dpr);
      cv.style.cssText = "width:" + w + "px;height:" + h + "px;display:block;";
      const ov = document.createElement("canvas");
      ov.width = Math.floor(w * dpr); ov.height = Math.floor(h * dpr);
      ov.style.cssText =
        "position:absolute;inset:0;width:" + w + "px;height:" + h + "px;pointer-events:none;";
      stage.appendChild(cv); stage.appendChild(ov);
      wrap.appendChild(leg); wrap.appendChild(stage); el.appendChild(wrap);
      const ctx = cv.getContext("2d"), octx = ov.getContext("2d");
      ctx.scale(dpr, dpr); octx.scale(dpr, dpr);
      return {{ el, leg, cv, ctx, octx, w, h }};
    }}
    function drawGrid(ctx, pad, w, h, yMin, yMax, yFmt, xLabels, rightAxis) {{
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {{
        const frac = i / 4;
        const py = pad.t + frac * ph;
        ctx.strokeStyle = P.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
        const yv = yMax - frac * (yMax - yMin);
        ctx.fillStyle = P.tick; ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText(yFmt(yv), pad.l - 7, py);
        if (rightAxis) {{
          const rv = rightAxis.max - frac * (rightAxis.max - rightAxis.min);
          ctx.textAlign = "left";
          ctx.fillText(rightAxis.fmt(rv), w - pad.r + 7, py);
        }}
      }}
      ctx.fillStyle = P.tick; ctx.textBaseline = "top";
      xLabels.forEach(([frac, txt], idx) => {{
        ctx.textAlign = idx === 0 ? "left" : (idx === xLabels.length - 1 ? "right" : "center");
        ctx.fillText(txt, pad.l + frac * pw, h - pad.b + 6);
      }});
      return {{ pw, ph }};
    }}
    function setLegend(leg, items) {{
      leg.innerHTML = items.map(([col, lbl, val]) =>
        '<span><span style="display:inline-block;width:10px;height:2px;vertical-align:middle;' +
        "margin-right:5px;background:" + col + '"></span>' + lbl +
        (val != null ? ': <strong>' + val + "</strong>" : "") + "</span>"
      ).join("");
    }}
    function drawSeriesLine(ctx, xs, ys, xMin, xMax, yMin, yMax, pad, pw, ph, opt) {{
      const toX = v => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-12)) * pw;
      const toY = v => {{
        const tv = opt.log ? Math.log(Math.max(v, 1e-9)) : v;
        return pad.t + (1 - (tv - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;
      }};
      ctx.save();
      ctx.strokeStyle = opt.stroke; ctx.lineWidth = opt.width || 1.7;
      if (opt.dash) ctx.setLineDash(opt.dash);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < xs.length; i++) {{
        if (ys[i] == null) continue;
        const px = toX(xs[i]), py = toY(ys[i]);
        if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
      }}
      ctx.stroke();
      if (opt.fill && started) {{
        const baseVal = opt.fillZero ? Math.min(yMax, Math.max(yMin, 0)) : yMin;
        const baseY = pad.t + (1 - (baseVal - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;
        ctx.lineTo(toX(xs[xs.length - 1]), baseY);
        ctx.lineTo(toX(xs[0]), baseY);
        ctx.closePath(); ctx.fillStyle = opt.fill; ctx.fill();
      }}
      ctx.restore();
    }}
    function attachHover(box, pad, pw, ph, n, onIdx, barMode) {{
      if (n < 1) return;
      const drawRule = idx => {{
        box.octx.clearRect(0, 0, box.w, box.h);
        if (idx == null) return;
        const frac = barMode ? (idx + 0.5) / n : (n > 1 ? idx / (n - 1) : 0);
        const px = pad.l + frac * pw;
        box.octx.save();
        box.octx.strokeStyle = P.tick; box.octx.globalAlpha = 0.45;
        box.octx.lineWidth = 1; box.octx.setLineDash([3, 3]);
        box.octx.beginPath(); box.octx.moveTo(px, pad.t);
        box.octx.lineTo(px, pad.t + ph); box.octx.stroke();
        box.octx.restore();
      }};
      box.cv.onmousemove = ev => {{
        const rect = box.cv.getBoundingClientRect();
        const frac = (ev.clientX - rect.left - pad.l) / Math.max(pw, 1);
        const raw = barMode ? Math.floor(frac * n) : Math.round(frac * (n - 1));
        const idx = Math.max(0, Math.min(n - 1, raw));
        drawRule(idx);
        onIdx(idx);
      }};
      box.cv.onmouseleave = () => {{ drawRule(null); onIdx(n - 1); }};
      onIdx(n - 1);
    }}

    // 01 Equity
    if (D.ts.length) {{
      const box = makeCanvas("chart-equity", 250);
      if (box) {{
        const pad = {{ l: 66, r: 16, t: 10, b: 24 }};
        const allY = D.equity.concat(D.hwm, D.benchmark || []).filter(v => v != null);
        const rawMin = Math.min(...allY), rawMax = Math.max(...allY);
        const yMin = useLog ? Math.log(Math.max(rawMin, 1e-9)) : rawMin;
        const yMax = useLog ? Math.log(Math.max(rawMax, 1e-9)) : rawMax;
        const yPad = Math.max((yMax - yMin) * 0.05, useLog ? 0.02 : 1);
        const yFmt = v => fmtUsd(useLog ? Math.exp(v) : v);
        const xLbl = [
          [0, fmtIsoDate(D.ts[0])],
          [0.5, fmtIsoDate(D.ts[Math.floor(D.ts.length / 2)])],
          [1, fmtIsoDate(D.ts[D.ts.length - 1])],
        ];
        const {{ pw, ph }} = drawGrid(
          box.ctx, pad, box.w, box.h, yMin - yPad, yMax + yPad, yFmt, xLbl, null,
        );
        const x0 = D.ts[0], x1 = D.ts[D.ts.length - 1];
        if (D.benchmark) {{
          drawSeriesLine(box.ctx, D.ts, D.benchmark, x0, x1, yMin - yPad, yMax + yPad, pad, pw, ph,
            {{ stroke: P.bench, width: 1.4, dash: [6, 3], log: useLog }});
        }}
        drawSeriesLine(box.ctx, D.ts, D.hwm, x0, x1, yMin - yPad, yMax + yPad, pad, pw, ph,
          {{ stroke: P.hwm, width: 1, dash: [4, 4], log: useLog }});
        drawSeriesLine(box.ctx, D.ts, D.equity, x0, x1, yMin - yPad, yMax + yPad, pad, pw, ph,
          {{ stroke: P.eq, fill: P.eqFill, width: 2, log: useLog }});
        attachHover(box, pad, pw, ph, D.ts.length, i => {{
          const items = [
            [P.tick, "Date", fmtIsoDate(D.ts[i])],
            [P.eq, "Equity", fmtExactUsd(null, D.equity[i])],
            [P.hwm, "HWM", fmtExactUsd(null, D.hwm[i])],
          ];
          if (D.benchmark) items.push([P.bench, "Benchmark", fmtExactUsd(null, D.benchmark[i])]);
          setLegend(box.leg, items);
        }}, false);
      }}
    }} else {{
      emptyMsg("chart-equity", "No equity points available.");
    }}

    // 02 Drawdown
    if (D.ts.length) {{
      const box = makeCanvas("chart-dd", 145);
      if (box) {{
        const pad = {{ l: 66, r: 16, t: 8, b: 24 }};
        const dMin = Math.min(-0.5, ...D.drawdown.filter(v => v != null));
        const xLbl = [
          [0, fmtIsoDate(D.ts[0])],
          [0.5, fmtIsoDate(D.ts[Math.floor(D.ts.length / 2)])],
          [1, fmtIsoDate(D.ts[D.ts.length - 1])],
        ];
        const {{ pw, ph }} = drawGrid(
          box.ctx, pad, box.w, box.h, dMin * 1.08, 0, v => v.toFixed(1) + "%", xLbl, null,
        );
        drawSeriesLine(box.ctx, D.ts, D.drawdown, D.ts[0], D.ts[D.ts.length - 1],
          dMin * 1.08, 0, pad, pw, ph,
          {{ stroke: P.dd, fill: P.ddFill, fillZero: true, width: 1.5 }});
        attachHover(box, pad, pw, ph, D.ts.length, i => setLegend(box.leg, [
          [P.tick, "Date", fmtIsoDate(D.ts[i])],
          [P.dd, "Drawdown", fmtPct2(null, D.drawdown[i])],
        ]), false);
      }}
    }} else {{
      emptyMsg("chart-dd", "No drawdown series available.");
    }}

    // 03 Rolling Sharpe & Vol
    if (D.rollingTs.length && document.getElementById("chart-rolling")) {{
      const box = makeCanvas("chart-rolling", 175);
      if (box) {{
        const pad = {{ l: 54, r: 54, t: 8, b: 24 }};
        const shVals = D.rollingSharpe.filter(v => v != null);
        const voVals = D.rollingVol.filter(v => v != null);
        const sMin = Math.min(0, ...shVals), sMax = Math.max(0.5, ...shVals);
        const vMax = Math.max(5, ...voVals) * 1.08;
        const xLbl = [
          [0, fmtIsoDate(D.rollingTs[0])],
          [0.5, fmtIsoDate(D.rollingTs[Math.floor(D.rollingTs.length / 2)])],
          [1, fmtIsoDate(D.rollingTs[D.rollingTs.length - 1])],
        ];
        const rAx = {{ min: 0, max: vMax, fmt: v => v.toFixed(0) + "%" }};
        const {{ pw, ph }} = drawGrid(
          box.ctx, pad, box.w, box.h, sMin, sMax, v => v.toFixed(2), xLbl, rAx,
        );
        const x0 = D.rollingTs[0], x1 = D.rollingTs[D.rollingTs.length - 1];
        drawSeriesLine(box.ctx, D.rollingTs, D.rollingVol, x0, x1, 0, vMax, pad, pw, ph,
          {{ stroke: P.bench, width: 1.3, dash: [4, 3] }});
        drawSeriesLine(box.ctx, D.rollingTs, D.rollingSharpe, x0, x1, sMin, sMax, pad, pw, ph,
          {{ stroke: P.eq, width: 1.7 }});
        attachHover(box, pad, pw, ph, D.rollingTs.length, i => setLegend(box.leg, [
          [P.tick, "Date", fmtIsoDate(D.rollingTs[i])],
          [P.eq, "Rolling Sharpe", fmtNum3(null, D.rollingSharpe[i])],
          [P.bench, "Rolling Vol", fmtPct2(null, D.rollingVol[i])],
        ]), false);
      }}
    }}

    // 04A Histogram
    if (D.histX.length) {{
      const box = makeCanvas("chart-hist", 195);
      if (box) {{
        const pad = {{ l: 44, r: 14, t: 10, b: 24 }};
        const cMax = Math.max(1, ...D.histY) * 1.1;
        const xMin = D.histX[0], xMax = D.histX[D.histX.length - 1];
        const xLbl = [
          [0, xMin.toFixed(2) + "%"],
          [0.5, ((xMin + xMax) * 0.5).toFixed(2) + "%"],
          [1, xMax.toFixed(2) + "%"],
        ];
        const {{ pw, ph }} = drawGrid(
          box.ctx, pad, box.w, box.h, 0, cMax, v => Math.round(v).toString(), xLbl, null,
        );
        const bw = Math.max(2, (pw / D.histX.length) * 0.8);
        D.histX.forEach((xv, i) => {{
          const px = pad.l + ((xv - xMin) / Math.max(xMax - xMin, 1e-12)) * pw;
          const bh = (D.histY[i] / cMax) * ph;
          box.ctx.fillStyle = P.histFill; box.ctx.strokeStyle = P.eq;
          box.ctx.fillRect(px - bw / 2, pad.t + ph - bh, bw, bh);
          box.ctx.strokeRect(px - bw / 2, pad.t + ph - bh, bw, bh);
        }});
        [[D.histMean, P.eq, "Mean"], [D.histVar95, P.dd, "VaR95"]].forEach(([xv, col, lbl]) => {{
          const px = pad.l + ((xv - xMin) / Math.max(xMax - xMin, 1e-12)) * pw;
          if (px >= pad.l && px <= pad.l + pw) {{
            box.ctx.save(); box.ctx.strokeStyle = col; box.ctx.setLineDash([4, 3]);
            box.ctx.beginPath(); box.ctx.moveTo(px, pad.t);
            box.ctx.lineTo(px, pad.t + ph); box.ctx.stroke();
            box.ctx.fillStyle = col; box.ctx.textAlign = "left";
            box.ctx.fillText(lbl, px + 4, pad.t + 12);
            box.ctx.restore();
          }}
        }});
        setLegend(box.leg, [
          [P.eq, "Mean", D.histMean.toFixed(3) + "%"],
          [P.dd, "VaR 95%", D.histVar95.toFixed(3) + "%"],
        ]);
      }}
    }} else {{
      emptyMsg("chart-hist", "Insufficient non-constant returns for histogram.");
    }}

    // 04B Closed Trade PnL
    if (D.tradeX.length) {{
      const box = makeCanvas("chart-trades", 195);
      if (box) {{
        const pad = {{ l: 62, r: 62, t: 10, b: 24 }};
        const rawPnls = D.tradeX.map((_, i) => D.tradePos[i] ?? D.tradeNeg[i] ?? 0);
        const pMax = Math.max(1, ...rawPnls.map(Math.abs)) * 1.1;
        const cMin = Math.min(0, ...D.tradeCum), cMax = Math.max(1, ...D.tradeCum) * 1.08;
        const xLbl = [[0, "#1"], [1, "#" + D.tradeX.length]];
        const rAx = {{ min: cMin, max: cMax, fmt: fmtUsd }};
        const {{ pw, ph }} = drawGrid(box.ctx, pad, box.w, box.h, -pMax, pMax, fmtUsd, xLbl, rAx);
        const zeroY = pad.t + ph * 0.5;
        const bw = Math.max(2, Math.min(18, (pw / D.tradeX.length) * 0.7));
        rawPnls.forEach((v, i) => {{
          const px = pad.l + ((i + 0.5) / D.tradeX.length) * pw;
          const bh = (Math.abs(v) / pMax) * (ph * 0.5);
          box.ctx.fillStyle = v >= 0 ? P.pos : P.dd;
          box.ctx.fillRect(px - bw / 2, v >= 0 ? zeroY - bh : zeroY, bw, bh);
        }});
        drawSeriesLine(box.ctx, D.tradeX, D.tradeCum, 0.5, D.tradeX.length + 0.5,
          cMin, cMax, pad, pw, ph, {{ stroke: P.eq, width: 1.8 }});
        attachHover(box, pad, pw, ph, D.tradeX.length, i => setLegend(box.leg, [
          [P.tick, "Trade", "#" + D.tradeX[i]],
          [rawPnls[i] >= 0 ? P.pos : P.dd, "PnL", fmtUsd(rawPnls[i])],
          [P.eq, "Cum. PnL", fmtUsd(D.tradeCum[i])],
        ]), true);
      }}
    }} else {{
      emptyMsg("chart-trades", "No closed trades in this backtest.");
    }}
  }}

  function renderAll() {{
    syncThemeLabel();
    charts.forEach(c => {{ if (c && c.plot) c.plot.destroy(); }});
    charts = [];
    const P = palette();
    if (typeof uPlot === "undefined") {{
      renderFallback(P);
      return;
    }}
    const sync = uPlot.sync("naughty-ts");

    const eqEl = document.getElementById("chart-equity");
    if (eqEl) {{
      if (D.ts.length) {{
        eqEl.innerHTML = "";
        const series = [
          {{}},
          {{ label: "Equity", stroke: P.eq, fill: P.eqFill, width: 2, value: fmtExactUsd }},
          {{ label: "High-Water", stroke: P.hwm, width: 1, dash: [4, 4], value: fmtExactUsd }},
        ];
        const eqData = [D.ts, D.equity, D.hwm];
        if (D.benchmark) {{
          series.push({{
            label: "Benchmark", stroke: P.bench, width: 1.5, dash: [6, 3], value: fmtExactUsd,
          }});
          eqData.push(D.benchmark);
        }}
        const eqPlot = new uPlot({{
          width: boxW("chart-equity"), height: 270,
          cursor: {{ sync: {{ key: sync.key }} }},
          scales: {{ x: {{ time: true }}, y: {{ distr: useLog ? 3 : 1 }} }},
          axes: [
            axisBase(P),
            Object.assign(axisBase(P, (u, vs) => vs.map(fmtUsd)), {{ size: 68 }}),
          ],
          series,
        }}, eqData, eqEl);
        charts.push({{ id: "chart-equity", plot: eqPlot, h: 270 }});
      }} else {{
        emptyMsg("chart-equity", "No equity points available.");
      }}
    }}

    const ddEl = document.getElementById("chart-dd");
    if (ddEl) {{
      if (D.ts.length) {{
        ddEl.innerHTML = "";
        const ddAxis = Object.assign(
          axisBase(P, (u, vs) => vs.map(v => v.toFixed(1) + "%")),
          {{ size: 68 }},
        );
        const ddPlot = new uPlot({{
          width: boxW("chart-dd"), height: 155,
          cursor: {{ sync: {{ key: sync.key }} }},
          scales: {{ x: {{ time: true }} }},
          axes: [axisBase(P), ddAxis],
          series: [
            {{}},
            {{ label: "Drawdown", stroke: P.dd, fill: P.ddFill, width: 1.5, value: fmtPct2 }},
          ],
        }}, [D.ts, D.drawdown], ddEl);
        charts.push({{ id: "chart-dd", plot: ddPlot, h: 155 }});
      }} else {{
        emptyMsg("chart-dd", "No drawdown series available.");
      }}
    }}

    const rollEl = document.getElementById("chart-rolling");
    if (rollEl && D.rollingTs.length) {{
      rollEl.innerHTML = "";
      const shAxis = Object.assign(
        axisBase(P, (u, vs) => vs.map(v => v.toFixed(2))),
        {{ scale: "sharpe", size: 54 }},
      );
      const voAxis = Object.assign(
        axisBase(P, (u, vs) => vs.map(v => v.toFixed(0) + "%")),
        {{ side: 1, scale: "vol", grid: {{ show: false }}, size: 54 }},
      );
      const rollPlot = new uPlot({{
        width: boxW("chart-rolling"), height: 185,
        cursor: {{ sync: {{ key: sync.key }} }},
        scales: {{ x: {{ time: true }}, sharpe: {{}}, vol: {{}} }},
        axes: [axisBase(P), shAxis, voAxis],
        series: [
          {{}},
          {{ label: "Rolling Sharpe", scale: "sharpe", stroke: P.eq, width: 1.7, value: fmtNum3 }},
          {{
            label: "Rolling Vol (%)", scale: "vol", stroke: P.bench,
            width: 1.3, dash: [4, 3], value: fmtPct2,
          }},
        ],
      }}, [D.rollingTs, D.rollingSharpe, D.rollingVol], rollEl);
      charts.push({{ id: "chart-rolling", plot: rollPlot, h: 185 }});
    }}

    const histEl = document.getElementById("chart-hist");
    if (histEl) {{
      if (D.histX.length) {{
        histEl.innerHTML = "";
        const bars = uPlot.paths.bars({{ size: [0.82, 40] }});
        const histPlugin = {{
          hooks: {{
            draw: [u => {{
              const ctx = u.ctx, top = u.bbox.top, bot = top + u.bbox.height;
              const marks = [[D.histMean, P.eq, "Mean"], [D.histVar95, P.dd, "VaR95"]];
              marks.forEach(([xv, col, lbl]) => {{
                const px = u.valToPos(xv, "x", true);
                if (px >= u.bbox.left && px <= u.bbox.left + u.bbox.width) {{
                  ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
                  ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, bot); ctx.stroke();
                  ctx.fillStyle = col; ctx.font = '11px "IBM Plex Mono", monospace';
                  ctx.fillText(lbl, px + 4, top + 12);
                  ctx.restore();
                }}
              }});
            }}],
          }},
        }};
        const histPlot = new uPlot({{
          width: boxW("chart-hist"), height: 210,
          scales: {{ x: {{ time: false }} }},
          plugins: [histPlugin],
          axes: [
            axisBase(P, (u, vs) => vs.map(v => v.toFixed(2) + "%")),
            Object.assign(axisBase(P), {{ size: 46 }}),
          ],
          series: [
            {{ label: "Return (%)", value: (u, v) => v == null ? "—" : v.toFixed(3) + "%" }},
            {{
              label: "Count", stroke: P.eq, fill: P.histFill,
              paths: bars, points: {{ show: false }},
            }},
          ],
        }}, [D.histX, D.histY], histEl);
        charts.push({{ id: "chart-hist", plot: histPlot, h: 210 }});
      }} else {{
        emptyMsg("chart-hist", "Insufficient non-constant returns for histogram.");
      }}
    }}

    const tEl = document.getElementById("chart-trades");
    if (tEl) {{
      if (D.tradeX.length) {{
        tEl.innerHTML = "";
        const bars = uPlot.paths.bars({{ size: [0.75, 24] }});
        const pnlAxis = Object.assign(
          axisBase(P, (u, vs) => vs.map(fmtUsd)), {{ scale: "pnl", size: 62 }},
        );
        const cumAxis = Object.assign(
          axisBase(P, (u, vs) => vs.map(fmtUsd)),
          {{ side: 1, scale: "cum", grid: {{ show: false }}, size: 62 }},
        );
        const tPlot = new uPlot({{
          width: boxW("chart-trades"), height: 210,
          scales: {{ x: {{ time: false }}, pnl: {{}}, cum: {{}} }},
          axes: [axisBase(P, (u, vs) => vs.map(v => "#" + Math.round(v))), pnlAxis, cumAxis],
          series: [
            {{ label: "Trade #" }},
            {{
              label: "Win PnL", scale: "pnl", stroke: P.pos, fill: P.pos,
              paths: bars, points: {{ show: false }}, value: fmtBarUsd,
            }},
            {{
              label: "Loss PnL", scale: "pnl", stroke: P.dd, fill: P.dd,
              paths: bars, points: {{ show: false }}, value: fmtBarUsd,
            }},
            {{ label: "Cum. PnL", scale: "cum", stroke: P.eq, width: 1.8, value: fmtBarUsd }},
          ],
        }}, [D.tradeX, D.tradePos, D.tradeNeg, D.tradeCum], tEl);
        charts.push({{ id: "chart-trades", plot: tPlot, h: 210 }});
      }} else {{
        emptyMsg("chart-trades", "No closed trades in this backtest.");
      }}
    }}
  }}

  renderAll();

  const btnLin = document.getElementById("btn-lin");
  const btnLog = document.getElementById("btn-log");
  const btnReset = document.getElementById("btn-reset");
  const btnTheme = document.getElementById("btn-theme");
  if (btnLin && btnLog) {{
    btnLin.onclick = () => {{
      useLog = false; btnLin.classList.add("active");
      btnLog.classList.remove("active"); renderAll();
    }};
    btnLog.onclick = () => {{
      useLog = true; btnLog.classList.add("active");
      btnLin.classList.remove("active"); renderAll();
    }};
  }}
  if (btnReset && D.ts.length) {{
    btnReset.onclick = () => {{
      const minX = D.ts[0], maxX = D.ts[D.ts.length - 1];
      charts.forEach(c => {{
        if (c && c.plot && c.plot.scales.x.time) c.plot.setScale("x", {{ min: minX, max: maxX }});
      }});
    }};
  }}
  if (btnTheme) {{
    btnTheme.onclick = () => {{
      root.setAttribute("data-theme", isDark() ? "light" : "dark");
      renderAll();
    }};
  }}
  if (mq && mq.addEventListener) {{
    mq.addEventListener("change", () => {{ if (!root.getAttribute("data-theme")) renderAll(); }});
  }}
  window.addEventListener("resize", () => {{
    if (typeof uPlot === "undefined") {{ renderAll(); return; }}
    charts.forEach(c => {{
      if (c && c.plot) c.plot.setSize({{ width: boxW(c.id), height: c.h }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def render_tearsheet(
    result: BacktestResult,
    path: str | Path | None = None,
    *,
    format: TearsheetFormat = "auto",  # noqa: A002 - public tearsheet keyword argument
    title: str | None = None,
    theme: TearsheetTheme = "auto",
    benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
    width: int = 80,
) -> Path | str:
    """Render a tearsheet in ``html`` (uPlot), ``markdown``, or ``terminal`` format."""
    resolved_fmt = resolve_format(path, format)
    # Validate theme upfront even for terminal/markdown so bad inputs fail fast.
    resolved_theme = resolve_theme(theme)
    data = build_tearsheet_data(result, title=title, benchmark=benchmark)

    if resolved_fmt == "html":
        content = render_html(data, theme=resolved_theme)
    elif resolved_fmt == "markdown":
        content = render_markdown(data, width=width)
    else:
        content = render_terminal(data, width=width)

    if path is None:
        return content
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


__all__ = [
    "BenchmarkStats",
    "DrawdownEpisode",
    "SideAttribution",
    "TearsheetData",
    "TearsheetFormat",
    "TearsheetTheme",
    "build_tearsheet_data",
    "detect_drawdown_episodes",
    "render_html",
    "render_markdown",
    "render_tearsheet",
    "render_terminal",
    "resolve_format",
    "resolve_theme",
    "tearsheet_to_dict",
]
