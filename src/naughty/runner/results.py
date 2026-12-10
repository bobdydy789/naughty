"""BacktestResult, SweepResult, performance metrics, and tearsheet generation."""

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, overload
lazy from pathlib import Path

import numpy as np
import polars as pl

lazy from naughty.expr import InvalidExprError, parse_timeframe_ns
lazy from naughty.runner import tearsheet as _tearsheet
lazy from naughty.runner.data import _DAY_NS
lazy from naughty.runner.venues import AssetClass
lazy from naughty.validation import stats as _vstats

if TYPE_CHECKING:
    from naughty.runner.tearsheet import TearsheetFormat, TearsheetTheme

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
            dd_vals = (
                self._ensure_equity_df().get_column("drawdown").to_numpy().astype(np.float64)
            )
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
        ppy = self.results[0]._periods_per_year()
        pairs = [res._step_return_series() for res in self.results]
        if any(ts.size == 0 for ts, _ in pairs):
            return np.empty((0, len(pairs)), dtype=np.float64), ppy

        ref_ts = pairs[0][0]
        if all(
            ts.shape == ref_ts.shape and bool(np.array_equal(ts, ref_ts)) for ts, _ in pairs[1:]
        ):
            return np.column_stack([rets for _, rets in pairs]), ppy

        common_ts = ref_ts
        for ts, _ in pairs[1:]:
            common_ts = np.intersect1d(common_ts, ts, assume_unique=False)
            if common_ts.size == 0:
                return np.empty((0, len(pairs)), dtype=np.float64), ppy

        aligned_cols: list[np.ndarray] = []
        for raw_ts, raw_rets in pairs:
            if raw_ts.size >= 2 and bool(np.any(raw_ts[1:] < raw_ts[:-1])):
                order = np.argsort(raw_ts, kind="mergesort")
                s_ts, s_rets = raw_ts[order], raw_rets[order]
            else:
                s_ts, s_rets = raw_ts, raw_rets
            aligned_cols.append(s_rets[np.searchsorted(s_ts, common_ts, side="left")])
        return np.column_stack(aligned_cols), ppy

    def dsr(
        self,
        metric: str = "sharpe",
        *,
        maximize: bool | None = None,
        effective_trials: bool = True,
        confidence: float = 0.95,
    ) -> _vstats.DSRResult:
        """Compute Deflated Sharpe Ratio of the winning variant across the sweep."""
        winner = self.best(metric, maximize=maximize)
        trial_sharpes = [float(r.metrics.get("sharpe", 0.0)) for r in self.results]
        n_eff: float | None = None
        if effective_trials and len(self.results) >= 2:
            ret_mat, _ = self._aligned_return_matrix()
            if ret_mat.shape[0] >= 3:
                n_eff = _vstats.estimate_effective_trials(ret_mat)
        return _vstats.deflated_sharpe_ratio(
            winner._step_return_array(),
            periods_per_year=winner._periods_per_year(),
            n_trials=len(self.results),
            n_effective_trials=n_eff,
            trial_sharpes=trial_sharpes,
            confidence=confidence,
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
        filled = float(order.filled_qty.as_double())
        if filled > 0.0:
            avg_px = order.avg_px
            if avg_px is not None:
                total_notional += filled * float(avg_px)
        if ord_comms := order.commissions():
            vals = ord_comms.values() if isinstance(ord_comms, Mapping) else ord_comms
            total_commissions += sum(float(m.as_double()) for m in vals)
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
    "SweepResult",
    "_build_equity_df",
    "_compute_metrics_and_frames",
    "_reconstruct_fallback_equity",
]
