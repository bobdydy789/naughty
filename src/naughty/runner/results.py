"""BacktestResult, SweepResult, ReturnLedger, performance metrics, and tearsheet generation."""

import hashlib
import json
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, Literal, overload
lazy from pathlib import Path

import numpy as np
import polars as pl

lazy import naughty as _nt
lazy from naughty.expr import InvalidExprError, parse_timeframe_ns
lazy from naughty.runner import tearsheet as _tearsheet
lazy from naughty.runner.data import _DAY_NS
lazy from naughty.runner.venues import AssetClass
lazy from naughty.validation import stats as _vstats

if TYPE_CHECKING:
    from naughty.runner.tearsheet import TearsheetFormat, TearsheetTheme
    from naughty.validation.runner import WalkForwardResult

type LedgerSourceKind = Literal["sweep", "backtest", "walk_forward", "matrix"]
type LedgerMetric = Literal["sharpe", "total_return"]

logger = logging.getLogger(__name__)

_NS_PER_YEAR: Final[float] = 365.25 * 86_400.0 * 1_000_000_000.0
_EQUITY_RTH_NS_PER_YEAR: Final[float] = 252.0 * 6.5 * 3_600.0 * 1_000_000_000.0
_DAY_NS_F: Final[float] = 86_400.0 * 1_000_000_000.0
_DEFAULT_DIAGNOSTIC_KEYS: Final[tuple[str, ...]] = (
    "stop_hits",
    "tp_hits",
    "trail_hits",
    "max_hold_exits",
    "signal_exits",
    "session_flattens",
    "scale_outs",
    "rebalances",
    "dust_skips",
    "conflict_skips",
    "late_bars",
)
_EQUITY_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        "ts_event": pl.Int64,
        "timestamp": pl.Datetime("ns", "UTC"),
        "equity": pl.Float64,
        "drawdown": pl.Float64,
    }
)
_TRADES_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        "position_id": pl.String,
        "instrument_id": pl.String,
        "side": pl.String,
        "qty": pl.Float64,
        "avg_px_open": pl.Float64,
        "avg_px_close": pl.Float64,
        "realized_pnl": pl.Float64,
        "commission": pl.Float64,
        "ts_opened": pl.Int64,
        "ts_closed": pl.Int64,
        "duration_ns": pl.Int64,
        "is_closed": pl.Boolean,
    }
)
_MONTHLY_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        "month": pl.String,
        "return_pct": pl.Float64,
        "net_pnl": pl.Float64,
        "trade_count": pl.Int64,
        "win_rate": pl.Float64,
    }
)
_DRAWDOWNS_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        "rank": pl.Int64,
        "peak_ts": pl.Int64,
        "trough_ts": pl.Int64,
        "recovery_ts": pl.Int64,
        "depth": pl.Float64,
        "duration_bars": pl.Int64,
        "duration_days": pl.Float64,
        "recovery_bars": pl.Int64,
        "recovered": pl.Boolean,
    }
)
_SWEEP_METRIC_COLS: Final[tuple[str, ...]] = (
    "total_return",
    "cagr",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "win_rate",
    "profit_factor",
    "trade_count",
    "turnover",
    "fee_drag_pct",
    "stop_hit_rate",
    "final_equity",
)
_CANDIDATE_META_SCHEMA: Final[tuple[tuple[str, Any], ...]] = (
    ("run_order", pl.Int64),
    ("candidate_id", pl.String),
    ("source_kind", pl.String),
    ("strategy_name", pl.String),
    ("params_json", pl.String),
    ("timeframe", pl.String),
    ("periods_per_year", pl.Float64),
    ("initial_capital", pl.Float64),
    ("sharpe", pl.Float64),
    ("total_return", pl.Float64),
    ("fee_drag_pct", pl.Float64),
    ("total_commissions", pl.Float64),
    ("total_funding_pnl", pl.Float64),
    ("data_fingerprint", pl.String),
    ("code_version", pl.String),
    ("recorded_at_utc", pl.String),
)
_RETURN_LEDGER_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        **dict(_CANDIDATE_META_SCHEMA),
        "ts_event": pl.Int64,
        "timestamp": pl.Datetime("ns", "UTC"),
        "net_return": pl.Float64,
    }
)
_CANDIDATE_SUMMARY_SCHEMA: Final[frozendict[str, Any]] = frozendict(
    {
        **dict(_CANDIDATE_META_SCHEMA[:8]),
        "n_bars": pl.Int64,
        **dict(_CANDIDATE_META_SCHEMA[8:]),
    }
)
_CACHED_CODE_VERSION: str | None = None


def _read_git_short_sha(start_dir: Path) -> str | None:
    """Resolve current 7-char git SHA from ``.git`` metadata without spawning a subprocess."""
    for base in (start_dir, *start_dir.parents):
        dot_git = base / ".git"
        if dot_git.is_file():
            try:
                first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
            except OSError, IndexError:
                return None
            if not first_line.startswith("gitdir:"):
                return None
            raw_dir = Path(first_line.removeprefix("gitdir:").strip())
            git_dir = raw_dir if raw_dir.is_absolute() else (base / raw_dir).resolve()
        elif dot_git.is_dir():
            git_dir = dot_git
        else:
            continue

        try:
            head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not head:
            return None
        if not head.startswith("ref:"):
            return head[:7] if len(head) >= 7 else None

        ref_rel = head.removeprefix("ref:").strip()
        ref_file = git_dir / ref_rel
        if ref_file.is_file():
            try:
                sha = ref_file.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            return sha[:7] if len(sha) >= 7 else None

        packed = git_dir / "packed-refs"
        if packed.is_file():
            try:
                for line in packed.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith(("#", "^")):
                        parts = stripped.split(None, 1)
                        if len(parts) == 2 and parts[1] == ref_rel and len(parts[0]) >= 7:
                            return parts[0][:7]
            except OSError:
                return None
        return None
    return None


def _resolve_code_version(explicit: str | None = None) -> str:
    global _CACHED_CODE_VERSION  # noqa: PLW0603
    if explicit is not None:
        val = str(explicit).strip()
        if not val:
            raise InvalidExprError("code_version must be a non-empty string when provided.")
        return val
    if _CACHED_CODE_VERSION is None:
        ver = _nt.__version__
        sha = _read_git_short_sha(Path.cwd())
        _CACHED_CODE_VERSION = f"naughty=={ver}+git.{sha}" if sha else f"naughty=={ver}"
    return _CACHED_CODE_VERSION


def _utc_iso(recorded_at_utc: str | None) -> str:
    return (
        datetime.now(UTC).isoformat().replace("+00:00", "Z")
        if recorded_at_utc is None
        else str(recorded_at_utc)
    )


def _validate_ledger_path(path: str | Path) -> tuple[Path, str]:
    out = Path(path).expanduser()
    suffix = out.suffix.lower()
    if suffix not in {".parquet", ".csv"}:
        raise InvalidExprError(
            f"Unsupported ReturnLedger file format {out.suffix!r} for {out}; "
            "use '.parquet' or '.csv'."
        )
    return out, suffix


def _compute_data_fingerprint(timeframe: str, ts_event: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{timeframe}|{int(ts_event.size)}".encode())
    if ts_event.size > 0:
        sample_idx = np.linspace(0, ts_event.size - 1, min(64, ts_event.size), dtype=np.intp)
        h.update(np.ascontiguousarray(ts_event[sample_idx], dtype="<i8").tobytes())
    return f"sha256:{h.hexdigest()[:16]}"


def _canonical_params_json(params: Mapping[str, Any]) -> str:
    return json.dumps(
        _vstats._to_json_value(dict(params)),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sort_ts_returns(ts: np.ndarray, rets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c_ts = np.ascontiguousarray(ts, dtype=np.int64).ravel()
    c_rets = np.ascontiguousarray(rets, dtype=np.float64).ravel()
    if c_ts.size != c_rets.size:
        raise InvalidExprError(
            f"ts_event length ({c_ts.size}) does not match net_returns length ({c_rets.size})."
        )
    if c_ts.size >= 2 and bool(np.any(c_ts[1:] < c_ts[:-1])):
        order = np.argsort(c_ts, kind="mergesort")
        return np.ascontiguousarray(c_ts[order]), np.ascontiguousarray(c_rets[order])
    return c_ts, c_rets


def _align_ts_return_pairs(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if not pairs or any(ts.size == 0 for ts, _ in pairs):
        return np.empty(0, dtype=np.int64), np.empty((0, len(pairs)), dtype=np.float64)
    ref_ts = pairs[0][0]
    if all(ts.shape == ref_ts.shape and bool(np.array_equal(ts, ref_ts)) for ts, _ in pairs[1:]):
        return ref_ts.copy(), np.column_stack([rets for _, rets in pairs])

    sorted_pairs = [_sort_ts_returns(ts, rets) for ts, rets in pairs]
    common_ts = sorted_pairs[0][0]
    for ts, _ in sorted_pairs[1:]:
        common_ts = np.intersect1d(common_ts, ts, assume_unique=False)
        if common_ts.size == 0:
            return np.empty(0, dtype=np.int64), np.empty((0, len(pairs)), dtype=np.float64)
    cols = [rets[np.searchsorted(ts, common_ts, side="left")] for ts, rets in sorted_pairs]
    return common_ts, np.column_stack(cols)


def _matrix_column_scores(mat: np.ndarray, *, ppy: float) -> tuple[np.ndarray, np.ndarray]:
    """Return vectorized ``(annualized_sharpes, compounded_total_returns)`` across columns."""
    n_rows, n_cols = mat.shape
    if n_rows == 0 or n_cols == 0:
        zeros = np.zeros(n_cols, dtype=np.float64)
        return zeros, zeros.copy()
    if n_rows >= 2:
        stds = np.std(mat, axis=0, ddof=1)
        valid = stds > 1e-15
        sharpes = np.where(
            valid, (np.mean(mat, axis=0) / np.where(valid, stds, 1.0)) * math.sqrt(ppy), 0.0
        )
    else:
        sharpes = np.zeros(n_cols, dtype=np.float64)
    log_sums = np.sum(np.log1p(np.clip(mat, -0.999999, None)), axis=0)
    tot_rets = np.expm1(np.clip(log_sums, -700.0, 700.0))
    return sharpes, tot_rets


def _step_returns(eq_vals: np.ndarray, initial_capital: float) -> np.ndarray:
    prev = np.concatenate(([initial_capital], eq_vals[:-1]))
    valid = prev > 0.0
    return np.where(valid, (eq_vals - prev) / np.where(valid, prev, 1.0), 0.0)


def _build_equity_df(
    eq_ts: np.ndarray,
    eq_vals: np.ndarray,
    drawdowns: np.ndarray,
) -> pl.DataFrame:
    if eq_ts.size == 0:
        return pl.DataFrame(schema=_EQUITY_SCHEMA)
    return (
        pl.DataFrame(
            {
                "ts_event": eq_ts,
                "equity": eq_vals,
                "drawdown": drawdowns,
            }
        )
        .with_columns(
            pl.from_epoch(pl.col("ts_event"), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .alias("timestamp")
        )
        .select("ts_event", "timestamp", "equity", "drawdown")
    )


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Structured single-backtest performance metrics, diagnostics, trades, and telemetry."""

    strategy_name: str
    params: dict[str, Any]
    timeframe: str
    initial_capital: float
    final_equity: float
    metrics: dict[str, float | int]
    compiler_diagnostics: dict[str, int]
    _equity_df: pl.DataFrame | None = field(default=None, repr=False, compare=False)
    _trades_df: pl.DataFrame | None = field(default=None, repr=False, compare=False)
    _watched_df: pl.DataFrame | None = field(default=None, repr=False, compare=False)
    _nautilus_stats_pnls: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_stats_returns: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_stats_general: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_returns_ts: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64),
        repr=False,
    )
    _nautilus_returns_vals: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64),
        repr=False,
    )
    _equity_raw: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    _trades_raw: dict[str, list[Any]] | None = field(default=None, repr=False)
    _watched_raw: Mapping[str, list[Any]] | list[dict[str, Any]] | None = field(
        default=None, repr=False
    )
    _asset_class: AssetClass | None = field(default=None, repr=False)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"BacktestResult(strategy_name={self.strategy_name!r}, timeframe={self.timeframe!r}, "
            f"params={self.params!r}, "
            f"equity={self.initial_capital:,.2f}->{self.final_equity:,.2f}, "
            f"return={float(m.get('total_return', 0.0)) * 100.0:+.2f}%, "
            f"sharpe={float(m.get('sharpe', 0.0)):.3f}, "
            f"max_dd={float(m.get('max_drawdown', 0.0)) * 100.0:.2f}%, "
            f"trades={int(m.get('trade_count', 0))})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BacktestResult):
            return NotImplemented
        if not _vstats._array_safe_eq(self, other, exclude=("_trades_raw", "_equity_raw")):
            return False
        lt, rt = self._trades_raw, other._trades_raw
        if lt is not rt and (
            lt is None
            or rt is None
            or lt.keys() != rt.keys()
            or not all(_vstats._deep_equal(lt[k], rt[k]) for k in lt if k != "position_id")
        ):
            return False
        if self._equity_raw is None and other._equity_raw is None:
            return True
        if self._equity_raw is None or other._equity_raw is None:
            return _vstats._deep_equal(self._equity_arrays(), other._equity_arrays())
        return _vstats._deep_equal(self._equity_raw, other._equity_raw)

    def _equity_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._equity_raw is not None:
            eq_ts, eq_vals, _ = self._equity_raw
            return eq_ts, eq_vals
        eq_df = self._ensure_equity_df()
        return (
            eq_df.get_column("ts_event").to_numpy(),
            eq_df.get_column("equity").to_numpy(),
        )

    def _step_return_series(self) -> tuple[np.ndarray, np.ndarray]:
        eq_ts, eq_vals = self._equity_arrays()
        if eq_vals.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        return (
            np.ascontiguousarray(eq_ts, dtype=np.int64),
            _step_returns(eq_vals, self.initial_capital),
        )

    def _step_return_array(self) -> np.ndarray:
        _, step_rets = self._step_return_series()
        return step_rets

    def _closed_trade_arrays(self) -> tuple[np.ndarray, list[str]]:
        closed = self._ensure_trades_df().filter(pl.col("is_closed"))
        if closed.height > 0:
            return (
                closed.get_column("realized_pnl").to_numpy().astype(np.float64, copy=False),
                closed.get_column("side").to_list(),
            )
        return np.empty(0, dtype=np.float64), []

    def _periods_per_year(self) -> float:
        return _annualization_periods(parse_timeframe_ns(self.timeframe), self._asset_class)

    def _ensure_equity_df(self) -> pl.DataFrame:
        if self._equity_df is not None:
            return self._equity_df
        if self._equity_raw is not None:
            df = _build_equity_df(*self._equity_raw)
        else:
            df = pl.DataFrame(schema=_EQUITY_SCHEMA)
        object.__setattr__(self, "_equity_df", df)
        return df

    def _ensure_trades_df(self) -> pl.DataFrame:
        if self._trades_df is not None:
            return self._trades_df
        raw = self._trades_raw
        df = (
            pl.DataFrame(raw, schema=_TRADES_SCHEMA)
            if raw and raw["position_id"]
            else pl.DataFrame(schema=_TRADES_SCHEMA)
        )
        object.__setattr__(self, "_trades_df", df)
        return df

    def _ensure_watched_df(self) -> pl.DataFrame:
        if self._watched_df is not None:
            return self._watched_df
        raw = self._watched_raw
        has_rows = bool(raw.get("ts_event")) if isinstance(raw, Mapping) else bool(raw)
        df = (
            pl.DataFrame(dict(raw) if isinstance(raw, Mapping) else raw).sort(
                ["ts_event", "symbol"]
            )
            if has_rows
            else pl.DataFrame(schema={"ts_event": pl.Int64, "symbol": pl.String})
        )
        object.__setattr__(self, "_watched_df", df)
        return df

    def equity_curve(self) -> pl.DataFrame:
        """Return aligned ``(ts_event, timestamp, equity, drawdown)`` Polars DataFrame."""
        return self._ensure_equity_df().clone()

    def trades(self) -> pl.DataFrame:
        """Return round-trip position history as a Polars DataFrame."""
        return self._ensure_trades_df().clone()

    def watched(self) -> pl.DataFrame:
        """Return ``.watch(...)`` telemetry frame aligned by ``(ts_event, symbol)``."""
        return self._ensure_watched_df().clone()

    def stats(self) -> dict[str, Any]:
        """Return native Nautilus ``PortfolioAnalyzer`` stats alongside ``naughty`` metrics."""
        return {
            "metrics": dict(self.metrics),
            "pnls": dict(self._nautilus_stats_pnls),
            "returns": dict(self._nautilus_stats_returns),
            "general": dict(self._nautilus_stats_general),
        }

    def monthly(self) -> pl.DataFrame:
        """Return monthly breakdown ``(month, return_pct, net_pnl, trade_count, win_rate)``."""
        eq = self._ensure_equity_df()
        if eq.height == 0:
            return pl.DataFrame(schema=_MONTHLY_SCHEMA)

        month_end_eq = (
            eq.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("month"))
            .group_by("month", maintain_order=True)
            .agg(pl.col("equity").last().alias("end_eq"))
        )

        trade_stats: dict[str, tuple[float, int, int]] = {}
        closed_trades = self._ensure_trades_df().filter(
            pl.col("is_closed") & pl.col("ts_closed").is_not_null()
        )
        if closed_trades.height > 0:
            agg_t = (
                closed_trades.with_columns(
                    pl.from_epoch(pl.col("ts_closed"), time_unit="ns")
                    .dt.replace_time_zone("UTC")
                    .dt.strftime("%Y-%m")
                    .alias("month")
                )
                .group_by("month")
                .agg(
                    pl.col("realized_pnl").sum().alias("pnl_sum"),
                    pl.len().alias("cnt"),
                    (pl.col("realized_pnl") > 0.0).sum().alias("wins"),
                )
            )
            trade_stats = {
                str(m): (float(pnl_sum), int(cnt), int(wins))
                for m, pnl_sum, cnt, wins in agg_t.iter_rows()
            }

        rows: list[dict[str, Any]] = []
        prev_eq = self.initial_capital
        for m, raw_end_eq in month_end_eq.iter_rows():
            end_eq = float(raw_end_eq)
            ret_pct = ((end_eq / prev_eq) - 1.0) if prev_eq > 0.0 else 0.0
            t_pnl, t_cnt, t_wins = trade_stats.get(m, (end_eq - prev_eq, 0, 0))
            rows.append(
                {
                    "month": str(m),
                    "return_pct": ret_pct,
                    "net_pnl": t_pnl,
                    "trade_count": t_cnt,
                    "win_rate": (t_wins / t_cnt) if t_cnt > 0 else 0.0,
                }
            )
            prev_eq = end_eq
        return pl.DataFrame(rows, schema=_MONTHLY_SCHEMA)

    def drawdowns(self, top: int = 5) -> pl.DataFrame:
        """Return the top ``top`` underwater drawdown episodes sorted by depth descending."""
        if top < 1:
            raise InvalidExprError(f"top must be >= 1, got {top!r}.")
        eq_ts, _ = self._equity_arrays()
        if self._equity_raw is not None:
            dd_vals = self._equity_raw[2]
        else:
            dd_vals = self._ensure_equity_df().get_column("drawdown").to_numpy().astype(np.float64)
        episodes = _tearsheet.detect_drawdown_episodes(
            eq_ts, dd_vals, parse_timeframe_ns(self.timeframe)
        )[:top]
        if not episodes:
            return pl.DataFrame(schema=_DRAWDOWNS_SCHEMA)
        rows = [
            {
                "rank": ep.rank,
                "peak_ts": ep.peak_ts,
                "trough_ts": ep.trough_ts,
                "recovery_ts": ep.recovery_ts,
                "depth": ep.depth,
                "duration_bars": ep.duration_bars,
                "duration_days": ep.duration_days,
                "recovery_bars": ep.recovery_bars,
                "recovered": ep.recovered,
            }
            for ep in episodes
        ]
        return pl.DataFrame(rows, schema=_DRAWDOWNS_SCHEMA)

    def tearsheet_stats(
        self,
        *,
        benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return a structured, JSON-safe quant tearsheet report dictionary."""
        data = _tearsheet.build_tearsheet_data(self, benchmark=benchmark)
        return _tearsheet.tearsheet_to_dict(data)

    @overload
    def tearsheet(
        self,
        path: str | Path,
        *,
        format: TearsheetFormat = "auto",
        title: str | None = None,
        theme: TearsheetTheme = "auto",
        benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
        width: int = 80,
    ) -> Path: ...

    @overload
    def tearsheet(
        self,
        path: None = None,
        *,
        format: TearsheetFormat = "terminal",
        title: str | None = None,
        theme: TearsheetTheme = "auto",
        benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
        width: int = 80,
    ) -> str: ...

    def tearsheet(
        self,
        path: str | Path | None = None,
        *,
        format: TearsheetFormat = "auto",  # noqa: A002 - public tearsheet keyword argument
        title: str | None = None,
        theme: TearsheetTheme = "auto",
        benchmark: pl.DataFrame | Sequence[float] | np.ndarray | None = None,
        width: int = 80,
    ) -> Path | str:
        """Render a quant tearsheet in ``terminal`` (Braille), ``markdown``, or ``html`` (uPlot).

        When ``path`` is provided, infers format from file extension (``.html`` / ``.md`` /
        ``.txt``) unless ``format`` is explicitly specified, writes UTF-8 to disk, and returns
        the written ``Path``. When ``path`` is ``None``, returns the rendered string directly.
        """
        return _tearsheet.render_tearsheet(
            self,
            path,
            format=format,
            title=title,
            theme=theme,
            benchmark=benchmark,
            width=width,
        )

    def diagnose(self) -> dict[str, Any]:
        """Return an LLM-friendly dictionary of risk/return ratios and execution diagnostics."""
        return {
            "strategy_name": self.strategy_name,
            "params": dict(self.params),
            "timeframe": self.timeframe,
            "initial_capital": self.initial_capital,
            "final_equity": self.final_equity,
            "net_pnl": self.final_equity - self.initial_capital,
            **self.metrics,
            **self.compiler_diagnostics,
            "diagnostics": dict(self.compiler_diagnostics),
        }

    def metric_value(self, key: str) -> float | int:
        """Fast lookup of a scalar metric/diagnostic key without allocating ``diagnose()``."""
        if key in self.metrics:
            return self.metrics[key]
        if key in self.compiler_diagnostics:
            return self.compiler_diagnostics[key]
        if key == "final_equity":
            return self.final_equity
        if key == "initial_capital":
            return self.initial_capital
        if key == "net_pnl":
            return self.final_equity - self.initial_capital
        raise KeyError(key)

    def _resolve_metric(self, metric: str, *, context: str = "") -> float:
        try:
            return float(self.metric_value(metric))
        except KeyError:
            diag = self.diagnose()
            if metric not in diag:
                prefix = f"Unknown {context} metric" if context else "Unknown metric"
                raise InvalidExprError(
                    f"{prefix} {metric!r}; available keys: {sorted(diag)}."
                ) from None
            return float(diag[metric])

    def summary(self) -> str:
        """Format a crisp human-readable performance summary table."""
        m = self.metrics
        rows = (
            ("Strategy", self.strategy_name),
            ("Timeframe", self.timeframe),
            ("Initial Capital", f"{self.initial_capital:,.2f}"),
            ("Final Equity", f"{self.final_equity:,.2f}"),
            ("Total Return", f"{float(m['total_return']) * 100.0:+.2f}%"),
            ("CAGR", f"{float(m['cagr']) * 100.0:+.2f}%"),
            ("Sharpe", f"{float(m['sharpe']):.3f}"),
            ("Sortino", f"{float(m['sortino']):.3f}"),
            ("Max Drawdown", f"{float(m['max_drawdown']) * 100.0:.2f}%"),
            ("Calmar", f"{float(m['calmar']):.3f}"),
            ("Trades", f"{int(m['trade_count'])}"),
            ("Win Rate", f"{float(m['win_rate']) * 100.0:.1f}%"),
            ("Profit Factor", f"{float(m['profit_factor']):.3f}"),
            ("Turnover", f"{float(m['turnover']):.2f}x"),
            ("Fee Drag", f"{float(m['fee_drag_pct']) * 100.0:.3f}%"),
            ("Stop Hit Rate", f"{float(m['stop_hit_rate']) * 100.0:.1f}%"),
        )
        return _vstats._format_kv_table(None, rows)

    def psr(
        self,
        benchmark_sharpe: float = 0.0,
        *,
        confidence: float = 0.95,
    ) -> _vstats.PSRResult:
        """Compute Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length."""
        return _vstats.probabilistic_sharpe_ratio(
            self._step_return_array(),
            periods_per_year=self._periods_per_year(),
            benchmark_sharpe=benchmark_sharpe,
            confidence=confidence,
        )

    def dsr(
        self,
        n_trials: int = 1,
        *,
        n_effective_trials: float | None = None,
        sr_variance: float | None = None,
        trial_sharpes: Sequence[float] | np.ndarray | None = None,
        confidence: float = 0.95,
    ) -> _vstats.DSRResult:
        """Compute Deflated Sharpe Ratio (DSR) adjusted for ``n_trials`` selection bias.

        ``sr_variance`` and ``trial_sharpes`` are in annualized Sharpe ratio units.
        """
        return _vstats.deflated_sharpe_ratio(
            self._step_return_array(),
            periods_per_year=self._periods_per_year(),
            n_trials=n_trials,
            n_effective_trials=n_effective_trials,
            sr_variance=sr_variance,
            trial_sharpes=trial_sharpes,
            confidence=confidence,
        )

    def bootstrap(
        self,
        *,
        n_boot: int = 1000,
        block_len: int | None = None,
        method: _vstats.BootstrapMethod = "stationary",
        confidence: float = 0.95,
        kelly_frac: float = 0.5,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.BootstrapResult:
        """Run stationary or circular block bootstrap CIs and Carver left-tail checks."""
        return _vstats.block_bootstrap(
            self._step_return_array(),
            periods_per_year=self._periods_per_year(),
            n_boot=n_boot,
            block_len=block_len,
            method=method,
            confidence=confidence,
            kelly_frac=kelly_frac,
            seed=seed,
        )

    def trade_mc(
        self,
        *,
        n_sims: int = 1000,
        ruin_drawdown: float = 0.25,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.TradeMonteCarloResult:
        """Shuffle closed-trade PnLs to estimate drawdown quantiles and risk of ruin."""
        pnls, _ = self._closed_trade_arrays()
        return _vstats.trade_monte_carlo(
            pnls,
            initial_capital=self.initial_capital,
            n_sims=n_sims,
            ruin_drawdown=ruin_drawdown,
            seed=seed,
        )

    def stability(
        self,
        *,
        n_blocks: int = 6,
        top_pct: float = 0.05,
    ) -> _vstats.StabilityResult:
        """Evaluate sub-period LOBO stability, outlier-trade dependence, and L/S asymmetry."""
        pnls, sides = self._closed_trade_arrays()
        return _vstats.stability_report(
            self._step_return_array(),
            periods_per_year=self._periods_per_year(),
            trade_pnls=pnls,
            trade_sides=sides,
            n_blocks=n_blocks,
            top_pct=top_pct,
        )

    def validate(
        self,
        *,
        n_trials: int = 1,
        n_boot: int = 1000,
        n_sims: int = 1000,
        n_blocks: int = 6,
        confidence: float = 0.95,
        benchmark_sharpe: float = 0.0,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.ValidationReport:
        """Run the full Layer-1 validation bundle (PSR, DSR, Bootstrap, Trade MC, Stability)."""
        step_rets = self._step_return_array()
        ppy = self._periods_per_year()
        pnls, sides = self._closed_trade_arrays()
        return _vstats.ValidationReport(
            psr=_vstats.probabilistic_sharpe_ratio(
                step_rets,
                periods_per_year=ppy,
                benchmark_sharpe=benchmark_sharpe,
                confidence=confidence,
            ),
            dsr=_vstats.deflated_sharpe_ratio(
                step_rets,
                periods_per_year=ppy,
                n_trials=n_trials,
                confidence=confidence,
            ),
            bootstrap=_vstats.block_bootstrap(
                step_rets,
                periods_per_year=ppy,
                n_boot=n_boot,
                confidence=confidence,
                seed=seed,
            ),
            trade_mc=_vstats.trade_monte_carlo(
                pnls,
                initial_capital=self.initial_capital,
                n_sims=n_sims,
                seed=seed,
            ),
            stability=_vstats.stability_report(
                step_rets,
                periods_per_year=ppy,
                trade_pnls=pnls,
                trade_sides=sides,
                n_blocks=n_blocks,
            ),
        )


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Collection of ``BacktestResult`` runs across an expanded ``@strategy`` parameter grid."""

    template_name: str
    results: tuple[BacktestResult, ...]

    def __len__(self) -> int:
        return len(self.results)

    def to_polars(
        self,
        *,
        sort_by: str = "sharpe",
        descending: bool = True,
    ) -> pl.DataFrame:
        """Materialize parameter combinations and metrics into a sorted Polars DataFrame."""
        if not self.results:
            return pl.DataFrame(
                schema=dict.fromkeys(_SWEEP_METRIC_COLS, pl.Float64) | {"trade_count": pl.Int64}
            )

        rows = [
            dict(res.params) | {col: res.metric_value(col) for col in _SWEEP_METRIC_COLS}
            for res in self.results
        ]
        df = pl.DataFrame(rows)
        if sort_by not in df.columns:
            raise InvalidExprError(
                f"Cannot sort sweep results by unknown column {sort_by!r}; "
                f"available columns: {df.columns}."
            )
        return df.sort(sort_by, descending=descending, nulls_last=True)

    def best(self, metric: str = "sharpe", *, maximize: bool | None = None) -> BacktestResult:
        """Return the ``BacktestResult`` optimizing ``metric`` across the grid."""
        if not self.results:
            raise InvalidExprError(f"Sweep {self.template_name!r} produced zero results.")
        scores = [res._resolve_metric(metric, context="sweep") for res in self.results]
        should_max = _vstats._should_maximize(metric, maximize)
        return self.results[_vstats._best_score_index(scores, should_maximize=should_max)]

    def _aligned_return_matrix(self) -> tuple[np.ndarray, float]:
        if not self.results:
            raise InvalidExprError(f"Sweep {self.template_name!r} produced zero results.")
        _, mat = _align_ts_return_pairs([res._step_return_series() for res in self.results])
        return mat, self.results[0]._periods_per_year()

    def dsr(
        self,
        metric: str = "sharpe",
        *,
        maximize: bool | None = None,
        effective_trials: bool = True,
        confidence: float = 0.95,
        n_draws: int = 4096,
        seed: _vstats.SeedInput = 0,
    ) -> _vstats.DSRResult:
        """Compute Deflated Sharpe Ratio of the winning variant across the sweep."""
        winner = self.best(metric, maximize=maximize)
        trial_sharpes = [float(r.metrics.get("sharpe", 0.0)) for r in self.results]
        ret_mat: np.ndarray | None = None
        if effective_trials and len(self.results) >= 2:
            mat, _ = self._aligned_return_matrix()
            if mat.shape[0] >= 3:
                ret_mat = mat
        return _vstats.deflated_sharpe_ratio(
            winner._step_return_array(),
            periods_per_year=winner._periods_per_year(),
            n_trials=len(self.results),
            trial_sharpes=trial_sharpes,
            return_matrix=ret_mat,
            confidence=confidence,
            n_draws=n_draws,
            seed=seed,
        )

    def pbo(
        self,
        *,
        n_partitions: int = 16,
        metric: _vstats.CSCVMetric = "sharpe",
        max_combinations: int = 13_000,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.PBOResult:
        """Compute CSCV Probability of Backtest Overfitting across all sweep variants."""
        ret_mat, ppy = self._aligned_return_matrix()
        return _vstats.cscv_pbo(
            ret_mat,
            periods_per_year=ppy,
            n_partitions=n_partitions,
            metric=metric,
            max_combinations=max_combinations,
            seed=seed,
        )

    def rademacher(
        self,
        *,
        metric: _vstats.RademacherMetric = "sharpe",
        n_draws: int = 10_000,
        block_len: int = 1,
        block_lengths: Sequence[int] = (1, 4, 16),
        delta: float = 0.05,
        kappa: float | None = None,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.RademacherResult:
        """Compute empirical Rademacher complexity and simultaneous search haircut."""
        ret_mat, ppy = self._aligned_return_matrix()
        return _vstats.rademacher_complexity(
            ret_mat,
            periods_per_year=ppy,
            metric=metric,
            n_draws=n_draws,
            block_len=block_len,
            block_lengths=block_lengths,
            delta=delta,
            kappa=kappa,
            seed=seed,
        )

    def plateau(
        self,
        metric: str = "sharpe",
        *,
        maximize: bool | None = None,
    ) -> _vstats.PlateauResult:
        """Check whether the best grid cell sits on a parameter plateau or an isolated spike."""
        if not self.results:
            raise InvalidExprError(f"Sweep {self.template_name!r} produced zero results.")
        scores = [res._resolve_metric(metric, context="sweep") for res in self.results]
        return _vstats.parameter_plateau(
            [r.params for r in self.results],
            scores,
            metric=metric,
            maximize=maximize,
        )

    def to_ledger(
        self,
        *,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> ReturnLedger:
        """Archive every sweep candidate's timestamped net returns and provenance metadata."""
        return ReturnLedger.from_runs(
            self,
            code_version=code_version,
            recorded_at_utc=recorded_at_utc,
        )

    def returns_frame(
        self,
        *,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> pl.DataFrame:
        """Materialize timestamped net returns for every sweep candidate as a Polars DataFrame."""
        return self.to_ledger(
            code_version=code_version,
            recorded_at_utc=recorded_at_utc,
        ).to_polars()

    def export_returns(
        self,
        path: str | Path,
        *,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> Path:
        """Write every sweep candidate's timestamped net returns to ``.parquet`` or ``.csv``."""
        return self.to_ledger(
            code_version=code_version,
            recorded_at_utc=recorded_at_utc,
        ).save(path)


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """Single candidate return history with provenance metadata inside :class:`ReturnLedger`."""

    run_order: int
    candidate_id: str
    source_kind: LedgerSourceKind
    strategy_name: str
    params: dict[str, Any]
    params_json: str
    timeframe: str
    periods_per_year: float
    initial_capital: float
    sharpe: float
    total_return: float
    fee_drag_pct: float
    total_commissions: float
    total_funding_pnl: float
    data_fingerprint: str
    code_version: str
    recorded_at_utc: str
    ts_event: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    net_returns: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64),
        repr=False,
    )

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CandidateRecord):
            return NotImplemented
        return _vstats._array_safe_eq(self, other)

    def to_dict(self) -> dict[str, Any]:
        n_bars = int(self.ts_event.size)
        return _vstats._dataclass_to_dict(
            self,
            exclude=("ts_event", "net_returns"),
            extra={
                "n_bars": n_bars,
                "start_ts": int(self.ts_event[0]) if n_bars > 0 else None,
                "end_ts": int(self.ts_event[-1]) if n_bars > 0 else None,
            },
        )


def _record_from_backtest_result(
    res: BacktestResult,
    *,
    run_order: int,
    source_kind: LedgerSourceKind,
    strategy_label: str | None = None,
    code_ver: str,
    recorded_utc: str,
) -> CandidateRecord:
    raw_ts, raw_rets = res._step_return_series()
    ts, rets = _sort_ts_returns(raw_ts, raw_rets)
    name = strategy_label if strategy_label is not None else res.strategy_name
    p_dict = dict(res.params)
    p_json = _canonical_params_json(p_dict)
    m = res.metrics
    return CandidateRecord(
        run_order=run_order,
        candidate_id=f"{name}#{run_order}",
        source_kind=source_kind,
        strategy_name=name,
        params=p_dict,
        params_json=p_json,
        timeframe=res.timeframe,
        periods_per_year=res._periods_per_year(),
        initial_capital=res.initial_capital,
        sharpe=float(m.get("sharpe", 0.0)),
        total_return=float(m.get("total_return", 0.0)),
        fee_drag_pct=float(m.get("fee_drag_pct", 0.0)),
        total_commissions=float(m.get("total_commissions", 0.0)),
        total_funding_pnl=float(m.get("total_funding_pnl", 0.0)),
        data_fingerprint=_compute_data_fingerprint(res.timeframe, ts),
        code_version=code_ver,
        recorded_at_utc=recorded_utc,
        ts_event=ts,
        net_returns=rets,
    )


def _rollup_returns_to_coarse(
    fine_ts: np.ndarray,
    fine_rets: np.ndarray,
    *,
    coarse_ts: np.ndarray,
    coarse_tf_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compound fine step returns over closed coarse intervals ``(t_k - coarse_tf_ns, t_k]``."""
    if fine_ts.size == 0 or coarse_ts.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    idx = np.searchsorted(coarse_ts, fine_ts, side="left")
    in_bounds = idx < coarse_ts.size
    safe_idx = np.where(in_bounds, idx, 0)
    valid = in_bounds & (fine_ts > (coarse_ts[safe_idx] - coarse_tf_ns))
    if not bool(np.any(valid)):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    v_idx = idx[valid]
    v_log = np.log1p(np.clip(fine_rets[valid], -0.999999, None))
    n_c = int(coarse_ts.size)
    counts = np.bincount(v_idx, minlength=n_c)
    covered = counts > 0
    log_sums = np.bincount(v_idx, weights=v_log, minlength=n_c)[covered]
    return (
        np.ascontiguousarray(coarse_ts[covered], dtype=np.int64),
        np.expm1(np.clip(log_sums, -700.0, 700.0)),
    )


@dataclass(frozen=True, slots=True)
class ReturnLedger:
    """Immutable research ledger of candidate net-return series across sweeps and WFA runs."""

    records: tuple[CandidateRecord, ...] = ()

    __hash__ = None  # type: ignore[assignment]

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[CandidateRecord]:
        return iter(self.records)

    def __getitem__(self, idx: int) -> CandidateRecord:
        return self.records[idx]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReturnLedger):
            return NotImplemented
        return len(self.records) == len(other.records) and all(
            a == b for a, b in zip(self.records, other.records, strict=True)
        )

    def __add__(self, other: ReturnLedger) -> ReturnLedger:
        if not isinstance(other, ReturnLedger):
            return NotImplemented
        return ReturnLedger._reindex((*self.records, *other.records))

    @staticmethod
    def _reindex(items: Sequence[CandidateRecord]) -> ReturnLedger:
        reindexed = tuple(
            replace(rec, run_order=i) if rec.run_order != i else rec for i, rec in enumerate(items)
        )
        return ReturnLedger(records=reindexed)

    @classmethod
    def from_runs(
        cls,
        *runs: BacktestResult | SweepResult | WalkForwardResult | ReturnLedger,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> ReturnLedger:
        """Collect candidate return histories from sweeps, backtests, WFA runs, or ledgers."""
        code_ver = _resolve_code_version(code_version)
        rec_utc = _utc_iso(recorded_at_utc)
        collected: list[CandidateRecord] = []
        for item in runs:
            if isinstance(item, ReturnLedger):
                for existing in item.records:
                    collected.append(replace(existing, run_order=len(collected)))
            elif isinstance(item, SweepResult):
                for res in item.results:
                    collected.append(
                        _record_from_backtest_result(
                            res,
                            run_order=len(collected),
                            source_kind="sweep",
                            strategy_label=item.template_name,
                            code_ver=code_ver,
                            recorded_utc=rec_utc,
                        )
                    )
            elif isinstance(item, BacktestResult):
                collected.append(
                    _record_from_backtest_result(
                        item,
                        run_order=len(collected),
                        source_kind="backtest",
                        code_ver=code_ver,
                        recorded_utc=rec_utc,
                    )
                )
            elif (
                hasattr(item, "_oos_eq_ts")
                and hasattr(item, "_oos_eq_vals")
                and hasattr(item, "oos_metrics")
                and hasattr(item, "folds")
            ):
                # WalkForwardResult (duck-typed cleanly to avoid eager circular import).
                wf: Any = item
                eq_ts = np.ascontiguousarray(wf._oos_eq_ts, dtype=np.int64)
                eq_vals = np.ascontiguousarray(wf._oos_eq_vals, dtype=np.float64)
                step_r = (
                    _step_returns(eq_vals, float(wf.initial_capital))
                    if eq_vals.size > 0
                    else np.empty(0, dtype=np.float64)
                )
                ts, rets = _sort_ts_returns(eq_ts, step_r)
                asset_cls = wf.folds[0].test_result._asset_class if wf.folds else None
                ppy = _annualization_periods(parse_timeframe_ns(wf.timeframe), asset_cls)
                wf_params: dict[str, Any] = {
                    "anchored": bool(wf.anchored),
                    "embargo_bars": int(wf.embargo_bars),
                    "metric": str(wf.metric),
                    "n_splits": int(wf.n_splits),
                    "warmup_bars": int(wf.warmup_bars),
                }
                order = len(collected)
                oos_m = wf.oos_metrics
                total_comm = sum(
                    float(f.test_result.metrics.get("total_commissions", 0.0)) for f in wf.folds
                )
                total_fund = sum(
                    float(f.test_result.metrics.get("total_funding_pnl", 0.0)) for f in wf.folds
                )
                init_cap = float(wf.initial_capital)
                collected.append(
                    CandidateRecord(
                        run_order=order,
                        candidate_id=f"{wf.name}#wf_{order}",
                        source_kind="walk_forward",
                        strategy_name=str(wf.name),
                        params=wf_params,
                        params_json=_canonical_params_json(wf_params),
                        timeframe=str(wf.timeframe),
                        periods_per_year=ppy,
                        initial_capital=init_cap,
                        sharpe=float(oos_m.get("sharpe", 0.0)),
                        total_return=float(oos_m.get("total_return", 0.0)),
                        fee_drag_pct=(total_comm / init_cap) if init_cap > 0.0 else 0.0,
                        total_commissions=total_comm,
                        total_funding_pnl=total_fund,
                        data_fingerprint=_compute_data_fingerprint(str(wf.timeframe), ts),
                        code_version=code_ver,
                        recorded_at_utc=rec_utc,
                        ts_event=ts,
                        net_returns=rets,
                    )
                )
            else:
                raise InvalidExprError(
                    "ReturnLedger.from_runs() expects BacktestResult, SweepResult, "
                    f"WalkForwardResult, or ReturnLedger instances, got {type(item).__name__!r}."
                )
        return cls(records=tuple(collected))

    @classmethod
    def from_matrix(
        cls,
        returns_matrix: np.ndarray,
        *,
        timeframe: str = "1h",
        periods_per_year: float | None = None,
        ts_event: np.ndarray | None = None,
        strategy_name: str = "matrix",
        params_list: Sequence[Mapping[str, Any]] | None = None,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> ReturnLedger:
        """Build a :class:`ReturnLedger` directly from a ``(T, N)`` aligned return matrix."""
        mat = np.asarray(returns_matrix, dtype=np.float64)
        if mat.ndim != 2:
            raise InvalidExprError(f"returns_matrix must be 2D (T, N), got shape {mat.shape}.")
        t_len, n_vars = mat.shape
        tf_ns = parse_timeframe_ns(timeframe)
        ppy = (
            _annualization_periods(tf_ns)
            if periods_per_year is None
            else _vstats._validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
        )
        if params_list is not None and len(params_list) != n_vars:
            raise InvalidExprError(
                f"params_list length ({len(params_list)}) must match column count ({n_vars})."
            )
        if ts_event is None:
            ts = np.arange(1, t_len + 1, dtype=np.int64) * tf_ns
        else:
            ts = np.ascontiguousarray(ts_event, dtype=np.int64).ravel()
            if ts.size != t_len:
                raise InvalidExprError(
                    f"ts_event length ({ts.size}) must match matrix row count ({t_len})."
                )

        code_ver = _resolve_code_version(code_version)
        rec_utc = _utc_iso(recorded_at_utc)
        fp = _compute_data_fingerprint(timeframe, ts)
        col_srs, col_rets = _matrix_column_scores(mat, ppy=ppy)
        records = [
            CandidateRecord(
                run_order=j,
                candidate_id=f"{strategy_name}#{j}",
                source_kind="matrix",
                strategy_name=strategy_name,
                params=(
                    p_dict := dict(params_list[j]) if params_list is not None else {"variant": j}
                ),
                params_json=_canonical_params_json(p_dict),
                timeframe=timeframe,
                periods_per_year=ppy,
                initial_capital=100_000.0,
                sharpe=float(col_srs[j]),
                total_return=float(col_rets[j]),
                fee_drag_pct=0.0,
                total_commissions=0.0,
                total_funding_pnl=0.0,
                data_fingerprint=fp,
                code_version=code_ver,
                recorded_at_utc=rec_utc,
                ts_event=(pair := _sort_ts_returns(ts, mat[:, j]))[0],
                net_returns=pair[1],
            )
            for j in range(n_vars)
        ]
        return cls(records=tuple(records))

    def to_polars(self) -> pl.DataFrame:
        """Materialize timestamped net returns and provenance metadata for every candidate."""
        non_empty = [rec for rec in self.records if rec.ts_event.size > 0]
        if not non_empty:
            return pl.DataFrame(schema=_RETURN_LEDGER_SCHEMA)

        ne_counts = np.asarray([rec.ts_event.size for rec in non_empty], dtype=np.int64)
        ne_counts_s = pl.Series(ne_counts)
        cols: dict[str, Any] = {
            name: (
                pl.Series([getattr(rec, name) for rec in non_empty], dtype=pl.String)
                .repeat_by(ne_counts_s)
                .explode()
                if dtype == pl.String
                else np.repeat(
                    np.asarray(
                        [getattr(rec, name) for rec in non_empty],
                        dtype=np.int64 if dtype == pl.Int64 else np.float64,
                    ),
                    ne_counts,
                )
            )
            for name, dtype in _CANDIDATE_META_SCHEMA
        }
        cols["ts_event"] = np.concatenate([rec.ts_event for rec in non_empty])
        cols["net_return"] = np.concatenate([rec.net_returns for rec in non_empty])
        return (
            pl.DataFrame(cols)
            .with_columns(
                pl.from_epoch(pl.col("ts_event"), time_unit="ns")
                .dt.replace_time_zone("UTC")
                .alias("timestamp")
            )
            .select(list(_RETURN_LEDGER_SCHEMA))
        )

    def candidates_polars(self) -> pl.DataFrame:
        """Return a 1-row-per-candidate summary ledger table with parameters and provenance."""
        if not self.records:
            return pl.DataFrame(schema=_CANDIDATE_SUMMARY_SCHEMA)
        rows = [
            {
                **{k: getattr(rec, k) for k, _ in _CANDIDATE_META_SCHEMA},
                "n_bars": int(rec.ts_event.size),
            }
            for rec in self.records
        ]
        return pl.DataFrame(rows, schema=_CANDIDATE_SUMMARY_SCHEMA)

    @classmethod
    def from_frame(cls, df: pl.DataFrame) -> ReturnLedger:
        """Reconstruct a :class:`ReturnLedger` from a Polars DataFrame exported by ``to_polars``."""
        required = {
            "run_order",
            "strategy_name",
            "params_json",
            "timeframe",
            "ts_event",
            "net_return",
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise InvalidExprError(f"ReturnLedger frame is missing required column(s): {missing}.")
        if df.height == 0:
            return cls(records=())

        sorted_df = df.sort(["run_order", "ts_event"])
        parts = sorted_df.partition_by("run_order", maintain_order=True)
        records: list[CandidateRecord] = []
        for idx, part in enumerate(parts):
            first = part.row(0, named=True)
            tf = str(first["timeframe"])
            tf_ns = parse_timeframe_ns(tf)
            ppy = (
                float(first["periods_per_year"])
                if "periods_per_year" in part.columns and first["periods_per_year"] is not None
                else _annualization_periods(tf_ns)
            )
            raw_p_json = str(first["params_json"]) if first["params_json"] is not None else "{}"
            try:
                parsed_params = json.loads(raw_p_json)
            except json.JSONDecodeError as exc:
                raise InvalidExprError(
                    f"Invalid params_json in ReturnLedger row {idx}: {raw_p_json!r}."
                ) from exc
            if not isinstance(parsed_params, dict):
                raise InvalidExprError(
                    f"params_json in ReturnLedger row {idx} must decode to a JSON object."
                )

            raw_kind = str(first.get("source_kind") or "sweep")
            if raw_kind in ("sweep", "backtest", "walk_forward", "matrix"):
                kind: LedgerSourceKind = raw_kind
            else:
                kind = "sweep"
            ts = part.get_column("ts_event").to_numpy().astype(np.int64, copy=False)
            rets = part.get_column("net_return").to_numpy().astype(np.float64, copy=False)
            s_ts, s_rets = _sort_ts_returns(ts, rets)

            s_name = str(first["strategy_name"])
            cand_id = str(first.get("candidate_id") or f"{s_name}#{idx}")
            fp = str(first.get("data_fingerprint") or _compute_data_fingerprint(tf, s_ts))
            c_ver = str(first.get("code_version") or _resolve_code_version())
            rec_utc = str(first.get("recorded_at_utc") or "")

            def_sr, def_ret = _matrix_column_scores(s_rets[:, None], ppy=ppy)
            sr = (
                float(first["sharpe"])
                if "sharpe" in part.columns and first["sharpe"] is not None
                else float(def_sr[0])
            )
            tot_r = (
                float(first["total_return"])
                if "total_return" in part.columns and first["total_return"] is not None
                else float(def_ret[0])
            )

            records.append(
                CandidateRecord(
                    run_order=idx,
                    candidate_id=cand_id,
                    source_kind=kind,
                    strategy_name=s_name,
                    params=parsed_params,
                    params_json=_canonical_params_json(parsed_params),
                    timeframe=tf,
                    periods_per_year=ppy,
                    initial_capital=float(first.get("initial_capital") or 100_000.0),
                    sharpe=sr,
                    total_return=tot_r,
                    fee_drag_pct=float(first.get("fee_drag_pct") or 0.0),
                    total_commissions=float(first.get("total_commissions") or 0.0),
                    total_funding_pnl=float(first.get("total_funding_pnl") or 0.0),
                    data_fingerprint=fp,
                    code_version=c_ver,
                    recorded_at_utc=rec_utc,
                    ts_event=s_ts,
                    net_returns=s_rets,
                )
            )
        return cls(records=tuple(records))

    def save(self, path: str | Path) -> Path:
        """Write the full timestamped return ledger to ``.parquet`` or ``.csv``."""
        out, suffix = _validate_ledger_path(path)
        df = self.to_polars()
        out.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".parquet":
            df.write_parquet(out)
        else:
            df.write_csv(out)
        return out

    @classmethod
    def load(cls, *paths: str | Path) -> ReturnLedger:
        """Load and concatenate one or more ``.parquet`` or ``.csv`` return ledger archives."""
        if not paths:
            raise InvalidExprError("ReturnLedger.load() requires at least one file path.")
        combined: list[CandidateRecord] = []
        for raw_p in paths:
            p, suffix = _validate_ledger_path(raw_p)
            df = pl.read_parquet(p) if suffix == ".parquet" else pl.read_csv(p)
            for rec in cls.from_frame(df).records:
                combined.append(replace(rec, run_order=len(combined)))
        return cls(records=tuple(combined))

    def aligned_return_matrix(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Align candidates on common dates, returning ``(common_ts, mat_2d, periods_per_year)``.

        When candidates use mixed bar timeframes (e.g. ``15m`` and ``1h`` on the same asset class),
        finer-timeframe step returns are causally compounded over the coarsest timeframe's closed
        bar intervals ``(t_k - tf_ns, t_k]`` before intersecting timestamps.
        """
        if not self.records:
            raise InvalidExprError("ReturnLedger contains zero candidates.")
        if any(rec.ts_event.size == 0 for rec in self.records):
            return (
                np.empty(0, dtype=np.int64),
                np.empty((0, len(self.records)), dtype=np.float64),
                self.records[0].periods_per_year,
            )

        tf_ns_list = [parse_timeframe_ns(rec.timeframe) for rec in self.records]
        coarse_tf_ns = max(tf_ns_list)
        coarse_idx = tf_ns_list.index(coarse_tf_ns)
        target_ppy = self.records[coarse_idx].periods_per_year

        for rec, rec_tf_ns in zip(self.records, tf_ns_list, strict=True):
            implied_ppy = rec.periods_per_year * (float(rec_tf_ns) / float(coarse_tf_ns))
            if abs(implied_ppy - target_ppy) > 0.05 * target_ppy:
                raise InvalidExprError(
                    f"Incompatible annualization conventions in ReturnLedger: "
                    f"{rec.candidate_id!r} ({rec.timeframe}, ppy={rec.periods_per_year:.1f}) "
                    f"conflicts with target periods_per_year={target_ppy:.1f}."
                )

        if all(ns == coarse_tf_ns for ns in tf_ns_list):
            pairs = [(rec.ts_event, rec.net_returns) for rec in self.records]
        else:
            coarse_ref = self.records[coarse_idx].ts_event
            for rec, rec_tf_ns in zip(self.records, tf_ns_list, strict=True):
                if rec_tf_ns == coarse_tf_ns:
                    coarse_ref = np.intersect1d(coarse_ref, rec.ts_event, assume_unique=False)
            if coarse_ref.size == 0:
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty((0, len(self.records)), dtype=np.float64),
                    target_ppy,
                )
            pairs = [
                (rec.ts_event, rec.net_returns)
                if rec_tf_ns == coarse_tf_ns
                else _rollup_returns_to_coarse(
                    rec.ts_event,
                    rec.net_returns,
                    coarse_ts=coarse_ref,
                    coarse_tf_ns=coarse_tf_ns,
                )
                for rec, rec_tf_ns in zip(self.records, tf_ns_list, strict=True)
            ]

        common_ts, mat = _align_ts_return_pairs(pairs)
        return common_ts, mat, target_ppy

    def best(self, metric: LedgerMetric = "sharpe") -> CandidateRecord:
        """Return the winning :class:`CandidateRecord` across the ledger on aligned common dates."""
        if metric not in ("sharpe", "total_return"):
            raise InvalidExprError(f"metric must be 'sharpe' or 'total_return', got {metric!r}.")
        _, mat, ppy = self.aligned_return_matrix()
        if mat.shape[0] < 2:
            scores = [
                rec.sharpe if metric == "sharpe" else rec.total_return for rec in self.records
            ]
        else:
            srs, rets = _matrix_column_scores(mat, ppy=ppy)
            scores = (srs if metric == "sharpe" else rets).tolist()
        return self.records[_vstats._best_score_index(scores, should_maximize=True)]

    def rademacher(
        self,
        *,
        metric: _vstats.RademacherMetric = "sharpe",
        n_draws: int = 10_000,
        block_len: int = 1,
        block_lengths: Sequence[int] = (1, 4, 16),
        delta: float = 0.05,
        kappa: float | None = None,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.RademacherResult:
        """Compute empirical Rademacher complexity jointly across all candidates in the ledger."""
        _, ret_mat, ppy = self.aligned_return_matrix()
        return _vstats.rademacher_complexity(
            ret_mat,
            periods_per_year=ppy,
            metric=metric,
            n_draws=n_draws,
            block_len=block_len,
            block_lengths=block_lengths,
            delta=delta,
            kappa=kappa,
            seed=seed,
        )

    def dsr(
        self,
        *,
        metric: LedgerMetric = "sharpe",
        effective_trials: bool = True,
        confidence: float = 0.95,
        n_draws: int = 4096,
        seed: _vstats.SeedInput = 0,
    ) -> _vstats.DSRResult:
        """Compute joint Deflated Sharpe Ratio of the winning candidate across the full ledger."""
        if metric not in ("sharpe", "total_return"):
            raise InvalidExprError(f"metric must be 'sharpe' or 'total_return', got {metric!r}.")
        _, ret_mat, ppy = self.aligned_return_matrix()
        if ret_mat.shape[0] < 2:
            raise InvalidExprError(
                "ReturnLedger.dsr() requires >= 2 common aligned timestamps, "
                f"got {ret_mat.shape[0]}."
            )
        srs, tot_rets = _matrix_column_scores(ret_mat, ppy=ppy)
        trial_srs = srs.tolist()
        best_idx = _vstats._best_score_index(
            trial_srs if metric == "sharpe" else tot_rets.tolist(),
            should_maximize=True,
        )
        return _vstats.deflated_sharpe_ratio(
            ret_mat[:, best_idx],
            periods_per_year=ppy,
            n_trials=len(self.records),
            trial_sharpes=trial_srs,
            return_matrix=ret_mat if (effective_trials and len(self.records) >= 2) else None,
            confidence=confidence,
            n_draws=n_draws,
            seed=seed,
        )

    def pbo(
        self,
        *,
        n_partitions: int = 16,
        metric: _vstats.CSCVMetric = "sharpe",
        max_combinations: int = 13_000,
        seed: _vstats.SeedInput = 42,
    ) -> _vstats.PBOResult:
        """Compute CSCV Probability of Backtest Overfitting jointly across the full ledger."""
        _, ret_mat, ppy = self.aligned_return_matrix()
        return _vstats.cscv_pbo(
            ret_mat,
            periods_per_year=ppy,
            n_partitions=n_partitions,
            metric=metric,
            max_combinations=max_combinations,
            seed=seed,
        )

    def summary(self) -> str:
        """Format a crisp overview of the return ledger's candidates and aligned coverage."""
        n_cands = len(self.records)
        strategies = sorted({rec.strategy_name for rec in self.records})
        tfs = sorted({rec.timeframe for rec in self.records})
        common_bars = int(self.aligned_return_matrix()[0].size) if n_cands > 0 else 0
        return _vstats._format_kv_table(
            f"Return Ledger ({n_cands} candidates)",
            (
                ("Strategies", ", ".join(strategies) if strategies else "none"),
                ("Timeframes", ", ".join(tfs) if tfs else "none"),
                ("Common Aligned Bars", f"{common_bars}"),
                (
                    "Best Sharpe Candidate",
                    self.best("sharpe").candidate_id if n_cands > 0 else "none",
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_candidates": len(self.records),
            "common_bars": int(self.aligned_return_matrix()[0].size) if self.records else 0,
            "strategies": sorted({rec.strategy_name for rec in self.records}),
            "candidates": [rec.to_dict() for rec in self.records],
        }


def _dedup_positions(positions: Sequence[Any]) -> Iterator[Any]:
    """Yield positions ordered by ``(ts_opened, id)``, deduplicated per ``(inst, ts_opened)``."""
    seen: set[tuple[str, int]] = set()
    for pos in sorted(positions, key=lambda p: (int(p.ts_opened), str(p.id))):
        key = (str(pos.instrument_id), int(pos.ts_opened))
        if key in seen:
            continue
        seen.add(key)
        yield pos


def _annualization_periods(tf_ns: int, asset_class: AssetClass | None = None) -> float:
    """Return annualization bar count per year (24/7 for crypto, 252d x 6.5h RTH for equities)."""
    if asset_class is AssetClass.EQUITY:
        if tf_ns < _DAY_NS:
            return _EQUITY_RTH_NS_PER_YEAR / float(tf_ns)
        if tf_ns == _DAY_NS:
            return 252.0
    return _NS_PER_YEAR / float(tf_ns)


def _summarize_drawdown_episodes(
    eq_ts: np.ndarray,
    drawdowns: np.ndarray,
    tf_ns: int,
) -> tuple[float, int, float, float]:
    """Return ``(avg_dd_depth, max_dd_dur_bars, max_dd_dur_days, time_underwater_pct)``."""
    n = int(drawdowns.size)
    if n == 0:
        return 0.0, 0, 0.0, 0.0

    underwater_bars = 0
    ep_depths: list[float] = []
    max_dur_bars = 0
    max_dur_days = 0.0
    in_dd = False
    peak_idx = 0
    cur_depth = 0.0

    for i in range(n):
        dd = float(drawdowns[i])
        if dd > 1e-12:
            underwater_bars += 1
            if not in_dd:
                in_dd = True
                peak_idx = i - 1 if i > 0 else 0
                cur_depth = dd
            elif dd > cur_depth:
                cur_depth = dd
        elif in_dd:
            dur_bars = max(1, i - peak_idx)
            dur_ns = max(tf_ns, int(eq_ts[i]) - int(eq_ts[peak_idx]))
            dur_days = float(dur_ns) / _DAY_NS_F
            ep_depths.append(cur_depth)
            if dur_bars > max_dur_bars:
                max_dur_bars = dur_bars
            if dur_days > max_dur_days:
                max_dur_days = dur_days
            in_dd = False

    if in_dd:
        last_idx = n - 1
        dur_bars = max(1, last_idx - peak_idx + (1 if peak_idx == last_idx else 0))
        dur_ns = max(tf_ns, int(eq_ts[last_idx]) - int(eq_ts[peak_idx]) + tf_ns)
        dur_days = float(dur_ns) / _DAY_NS_F
        ep_depths.append(cur_depth)
        if dur_bars > max_dur_bars:
            max_dur_bars = dur_bars
        if dur_days > max_dur_days:
            max_dur_days = dur_days

    avg_dd = (sum(ep_depths) / len(ep_depths)) if ep_depths else 0.0
    time_uw = float(underwater_bars) / float(n)
    return avg_dd, max_dur_bars, max_dur_days, time_uw


def _compute_exposure_pct(
    eq_ts: np.ndarray,
    trades_raw: Mapping[str, list[Any]],
) -> float:
    """Compute exact fraction of bars with at least one open position via interval sweep."""
    n = int(eq_ts.size)
    ts_opened = trades_raw.get("ts_opened")
    if n == 0 or not ts_opened:
        return 0.0
    ts_closed = trades_raw["ts_closed"]
    is_closed = trades_raw["is_closed"]

    diff = np.zeros(n + 1, dtype=np.int64)
    for t_open, t_close, closed in zip(ts_opened, ts_closed, is_closed, strict=True):
        s = int(np.searchsorted(eq_ts, int(t_open), side="left"))
        e = (
            int(np.searchsorted(eq_ts, int(t_close), side="right"))
            if (closed and t_close is not None)
            else n
        )
        s = min(max(s, 0), n)
        e = min(max(e, s), n)
        if e > s:
            diff[s] += 1
            diff[e] -= 1
    active = np.cumsum(diff[:-1]) > 0
    return float(np.mean(active))


def _compute_trade_streaks(closed_pnls: Sequence[float]) -> tuple[int, int]:
    max_wins = max_losses = cur_wins = cur_losses = 0
    for pnl in closed_pnls:
        if pnl > 0.0:
            cur_wins += 1
            cur_losses = 0
            if cur_wins > max_wins:
                max_wins = cur_wins
        elif pnl < 0.0:
            cur_losses += 1
            cur_wins = 0
            if cur_losses > max_losses:
                max_losses = cur_losses
        else:
            cur_wins = 0
            cur_losses = 0
    return max_wins, max_losses


def _compute_return_metrics(
    eq_ts: np.ndarray,
    eq_vals: np.ndarray,
    *,
    initial_capital: float,
    final_equity: float,
    tf_ns: int,
    asset_class: AssetClass | None = None,
    step_rets: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float, float, float, float]:
    periods_per_year = _annualization_periods(tf_ns, asset_class)
    sqrt_ppy = math.sqrt(periods_per_year)
    peaks = np.maximum.accumulate(np.maximum(eq_vals, initial_capital))
    drawdowns = np.where(peaks > 0.0, np.maximum((peaks - eq_vals) / peaks, 0.0), 0.0)
    max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    rets = (
        step_rets
        if step_rets is not None
        else (_step_returns(eq_vals, initial_capital) if eq_vals.size > 0 else np.empty(0))
    )

    sharpe = sortino = 0.0
    if rets.size >= 2:
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets, ddof=1))
        if std_r > 1e-15:
            sharpe = (mean_r / std_r) * sqrt_ppy
        downside = np.minimum(rets, 0.0)
        downside_rms = float(np.sqrt(np.mean(downside * downside)))
        if downside_rms > 1e-15:
            sortino = (mean_r / downside_rms) * sqrt_ppy

    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0.0 else 0.0
    cagr = 0.0
    if eq_ts.size >= 2 and final_equity > 0.0 and initial_capital > 0.0:
        elapsed_ns = int(eq_ts[-1]) - int(eq_ts[0]) + tf_ns
        years = float(elapsed_ns) / _NS_PER_YEAR
        if years > 0.0:
            cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
    calmar = (cagr / max_dd) if max_dd > 1e-12 else 0.0
    return drawdowns, max_dd, total_return, cagr, sharpe, sortino, calmar


def _compute_extended_return_metrics(
    eq_ts: np.ndarray,
    drawdowns: np.ndarray,
    rets: np.ndarray,
    *,
    total_return: float,
    cagr: float,
    max_dd: float,
    tf_ns: int,
    asset_class: AssetClass | None = None,
) -> dict[str, float | int]:
    sqrt_ppy = math.sqrt(_annualization_periods(tf_ns, asset_class))
    ulcer_index = float(np.sqrt(np.mean(drawdowns * drawdowns))) if drawdowns.size > 0 else 0.0
    avg_dd, max_dd_bars, max_dd_days, time_uw = _summarize_drawdown_episodes(
        eq_ts, drawdowns, tf_ns
    )

    volatility = downside_vol = omega = gain_to_pain = 0.0
    var_95 = cvar_95 = var_99 = cvar_99 = tail_ratio = 0.0
    if rets.size >= 2:
        volatility = float(np.std(rets, ddof=1)) * sqrt_ppy
        downside = np.minimum(rets, 0.0)
        downside_vol = float(np.sqrt(np.mean(downside * downside))) * sqrt_ppy

        pos_sum = float(np.sum(np.maximum(rets, 0.0)))
        neg_sum = abs(float(np.sum(downside)))
        if neg_sum > 1e-15:
            omega = pos_sum / neg_sum
            gain_to_pain = float(np.sum(rets)) / neg_sum
        elif pos_sum > 1e-15:
            omega = float("inf")
            gain_to_pain = float("inf")

        q01, q05, q95 = (float(q) for q in np.quantile(rets, (0.01, 0.05, 0.95)))
        var_95, var_99 = q05, q01
        tail_95 = rets[rets <= q05]
        cvar_95 = float(np.mean(tail_95)) if tail_95.size > 0 else q05
        tail_99 = rets[rets <= q01]
        cvar_99 = float(np.mean(tail_99)) if tail_99.size > 0 else q01
        if abs(q05) > 1e-15:
            tail_ratio = abs(q95 / q05)

    return {
        "volatility": volatility,
        "downside_volatility": downside_vol,
        "avg_drawdown": avg_dd,
        "ulcer_index": ulcer_index,
        "max_drawdown_duration_bars": max_dd_bars,
        "max_drawdown_duration_days": max_dd_days,
        "time_underwater_pct": time_uw,
        "omega": omega,
        "martin_ratio": (cagr / ulcer_index) if ulcer_index > 1e-12 else 0.0,
        "recovery_factor": (total_return / max_dd) if max_dd > 1e-12 else 0.0,
        "gain_to_pain": gain_to_pain,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "var_99": var_99,
        "cvar_99": cvar_99,
        "tail_ratio": tail_ratio,
    }


def _extract_trades_columns(
    positions: Sequence[Any],
) -> tuple[dict[str, list[Any]], list[float], list[int]]:
    trades_raw: dict[str, list[Any]] = {k: [] for k in _TRADES_SCHEMA}
    closed_pnls: list[float] = []
    closed_durations_ns: list[int] = []

    for pos in _dedup_positions(positions):
        rpnl = pos.realized_pnl
        pnl_val = float(rpnl.as_double()) if rpnl is not None else 0.0
        pos_comms = pos.commissions()
        comm_val = sum(float(m.as_double()) for m in pos_comms) if pos_comms else 0.0
        is_closed = bool(pos.is_closed)
        dur_ns = int(pos.duration_ns)
        if is_closed:
            closed_pnls.append(pnl_val)
            closed_durations_ns.append(dur_ns)
        avg_c = pos.avg_px_close
        ts_c = pos.ts_closed
        for key, val in (
            ("position_id", str(pos.id)),
            ("instrument_id", str(pos.instrument_id)),
            ("side", str(pos.entry.name)),
            ("qty", float(pos.peak_qty.as_double())),
            ("avg_px_open", float(pos.avg_px_open)),
            ("avg_px_close", float(avg_c) if avg_c is not None else None),
            ("realized_pnl", pnl_val),
            ("commission", comm_val),
            ("ts_opened", int(pos.ts_opened)),
            ("ts_closed", int(ts_c) if ts_c is not None else None),
            ("duration_ns", dur_ns),
            ("is_closed", is_closed),
        ):
            trades_raw[key].append(val)
    return trades_raw, closed_pnls, closed_durations_ns


def _compute_order_totals(orders: Sequence[Any]) -> tuple[float, float]:
    total_notional = 0.0
    total_commissions = 0.0
    for order in orders:
        filled = order.filled_qty.as_double()
        if filled > 0.0:
            avg_px = order.avg_px
            if avg_px is not None:
                total_notional += filled * float(avg_px)
        if ord_comms := order.commissions():
            vals = ord_comms.values() if isinstance(ord_comms, Mapping) else ord_comms
            for m in vals:
                total_commissions += m.as_double()
    return total_notional, total_commissions


def _compute_metrics_and_frames(
    *,
    strategy_name: str,
    params: dict[str, Any],
    timeframe: str,
    initial_capital: float,
    final_equity: float,
    equity_points: list[tuple[int, float]],
    positions: Sequence[Any],
    orders: Sequence[Any],
    watched_records: list[dict[str, Any]],
    raw_diagnostics: Mapping[str, int],
    nautilus_stats_pnls: Mapping[str, Any] | None = None,
    nautilus_stats_returns: Mapping[str, Any] | None = None,
    nautilus_stats_general: Mapping[str, Any] | None = None,
    nautilus_returns_ts: np.ndarray | None = None,
    nautilus_returns_vals: np.ndarray | None = None,
    total_funding_pnl: float = 0.0,
    equity_arrays: tuple[np.ndarray, np.ndarray] | None = None,
    watched_columns: dict[str, list[Any]] | None = None,
    asset_class: AssetClass | None = None,
) -> BacktestResult:
    tf_ns = parse_timeframe_ns(timeframe)

    if equity_arrays is not None and equity_arrays[0].size > 0:
        eq_ts = np.ascontiguousarray(equity_arrays[0], dtype=np.int64)
        eq_vals = np.ascontiguousarray(equity_arrays[1], dtype=np.float64)
    elif equity_points:
        eq_ts = np.asarray([pt[0] for pt in equity_points], dtype=np.int64)
        eq_vals = np.asarray([pt[1] for pt in equity_points], dtype=np.float64)
    else:
        eq_ts = np.asarray([0], dtype=np.int64)
        eq_vals = np.asarray([final_equity], dtype=np.float64)

    step_rets = (
        _step_returns(eq_vals, initial_capital)
        if eq_vals.size > 0
        else np.empty(0, dtype=np.float64)
    )
    drawdowns, max_dd, total_return, cagr, sharpe, sortino, calmar = _compute_return_metrics(
        eq_ts,
        eq_vals,
        initial_capital=initial_capital,
        final_equity=final_equity,
        tf_ns=tf_ns,
        asset_class=asset_class,
        step_rets=step_rets,
    )
    ext_metrics = _compute_extended_return_metrics(
        eq_ts,
        drawdowns,
        step_rets,
        total_return=total_return,
        cagr=cagr,
        max_dd=max_dd,
        tf_ns=tf_ns,
        asset_class=asset_class,
    )
    trades_raw, closed_pnls, closed_durs_ns = _extract_trades_columns(positions)
    trade_count = len(trades_raw["position_id"])

    expectancy = t_stat = win_rate = profit_factor = payoff_ratio = 0.0
    avg_win = avg_loss = largest_win = largest_loss = kelly_fraction = 0.0
    avg_trade_dur_hours = 0.0
    max_consec_wins = max_consec_losses = 0
    if closed_pnls:
        wins = [p for p in closed_pnls if p > 0.0]
        losses = [p for p in closed_pnls if p < 0.0]
        win_rate = len(wins) / len(closed_pnls)
        expectancy = float(np.mean(closed_pnls))
        if len(closed_pnls) >= 2 and (pnl_std := float(np.std(closed_pnls, ddof=1))) > 1e-15:
            t_stat = expectancy / (pnl_std / math.sqrt(len(closed_pnls)))
        gross_win, gross_loss = sum(wins), abs(sum(losses))
        profit_factor = (
            gross_win / gross_loss
            if gross_loss > 1e-12
            else (float("inf") if gross_win > 0.0 else 0.0)
        )
        avg_win = (gross_win / len(wins)) if wins else 0.0
        avg_loss = (sum(losses) / len(losses)) if losses else 0.0
        largest_win = max(wins) if wins else 0.0
        largest_loss = min(losses) if losses else 0.0
        abs_avg_loss = abs(avg_loss)
        payoff_ratio = (
            avg_win / abs_avg_loss
            if abs_avg_loss > 1e-12
            else (float("inf") if avg_win > 0.0 else 0.0)
        )
        if math.isfinite(payoff_ratio) and payoff_ratio > 1e-12:
            kelly_fraction = win_rate - (1.0 - win_rate) / payoff_ratio
        elif math.isinf(payoff_ratio) and win_rate > 0.0:
            kelly_fraction = win_rate
        max_consec_wins, max_consec_losses = _compute_trade_streaks(closed_pnls)
        if closed_durs_ns:
            avg_trade_dur_hours = float(np.mean(closed_durs_ns)) / 3_600_000_000_000.0

    exposure_pct = _compute_exposure_pct(eq_ts, trades_raw)
    total_notional, total_commissions = _compute_order_totals(orders)
    mean_eq = float(np.mean(eq_vals)) if eq_vals.size > 0 else initial_capital
    turnover = (total_notional / mean_eq) if mean_eq > 0.0 else 0.0
    fee_drag_pct = (total_commissions / initial_capital) if initial_capital > 0.0 else 0.0

    diagnostics: dict[str, int] = dict.fromkeys(_DEFAULT_DIAGNOSTIC_KEYS, 0) | {
        k: int(v) for k, v in raw_diagnostics.items()
    }
    stop_exits = diagnostics["stop_hits"] + diagnostics["trail_hits"]
    stop_hit_rate = (stop_exits / trade_count) if trade_count > 0 else 0.0

    watched_raw: dict[str, list[Any]] | list[dict[str, Any]] | None = (
        watched_columns if watched_columns is not None else (watched_records or None)
    )

    skew, pearson_kurt = _vstats._ddof0_skew_kurtosis(step_rets)
    metrics: dict[str, float | int] = {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd,
        "calmar": calmar,
        **ext_metrics,
        "win_rate": win_rate,
        "expectancy": expectancy,
        "t_stat": t_stat,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "largest_win": largest_win,
        "largest_loss": largest_loss,
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "avg_trade_duration_hours": avg_trade_dur_hours,
        "kelly_fraction": kelly_fraction,
        "exposure_pct": exposure_pct,
        "trade_count": trade_count,
        "turnover": turnover,
        "total_commissions": total_commissions,
        "fee_drag_pct": fee_drag_pct,
        "stop_hit_rate": stop_hit_rate,
        "total_funding_pnl": float(total_funding_pnl),
        "skewness": skew,
        "kurtosis": pearson_kurt - 3.0,
    }
    return BacktestResult(
        strategy_name=strategy_name,
        params=dict(params),
        timeframe=timeframe,
        initial_capital=initial_capital,
        final_equity=final_equity,
        metrics=metrics,
        compiler_diagnostics=diagnostics,
        _nautilus_stats_pnls=dict(nautilus_stats_pnls) if nautilus_stats_pnls else {},
        _nautilus_stats_returns=dict(nautilus_stats_returns) if nautilus_stats_returns else {},
        _nautilus_stats_general=dict(nautilus_stats_general) if nautilus_stats_general else {},
        _nautilus_returns_ts=(
            nautilus_returns_ts if nautilus_returns_ts is not None else np.empty(0, dtype=np.int64)
        ),
        _nautilus_returns_vals=(
            nautilus_returns_vals
            if nautilus_returns_vals is not None
            else np.empty(0, dtype=np.float64)
        ),
        _equity_raw=(eq_ts, eq_vals, drawdowns),
        _trades_raw=trades_raw,
        _watched_raw=watched_raw,
        _asset_class=asset_class,
    )


def _reconstruct_fallback_equity(
    *,
    merged_ts: np.ndarray,
    initial_capital: float,
    final_equity: float,
    positions: Sequence[Any],
) -> list[tuple[int, float]]:
    if merged_ts.size == 0:
        return []
    deltas_by_ts: dict[int, float] = {}
    for pos in _dedup_positions(positions):
        if pos.is_closed and pos.ts_closed is not None and pos.realized_pnl is not None:
            close_ts = int(pos.ts_closed)
            deltas_by_ts[close_ts] = deltas_by_ts.get(close_ts, 0.0) + float(
                pos.realized_pnl.as_double()
            )

    if deltas_by_ts:
        close_ts_seq, close_pnl_seq = zip(*sorted(deltas_by_ts.items()), strict=True)
        cum_pnl = np.cumsum(np.asarray(close_pnl_seq, dtype=np.float64))
        idx = np.searchsorted(np.asarray(close_ts_seq, dtype=np.int64), merged_ts, side="right") - 1
        eq = initial_capital + np.where(idx >= 0, cum_pnl[np.maximum(idx, 0)], 0.0)
    else:
        eq = np.full(merged_ts.shape[0], initial_capital, dtype=np.float64)
    eq[-1] = final_equity
    return list(zip(merged_ts.tolist(), eq.tolist(), strict=True))


__all__ = [
    "BacktestResult",
    "CandidateRecord",
    "LedgerMetric",
    "LedgerSourceKind",
    "ReturnLedger",
    "SweepResult",
    "_build_equity_df",
    "_compute_metrics_and_frames",
    "_reconstruct_fallback_equity",
]
