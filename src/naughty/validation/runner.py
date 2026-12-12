"""Runner-layer statistical validation: MCPT, Walk-Forward Analysis, and Cost Stress Testing."""

import itertools
import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal
lazy from collections.abc import Callable, Sequence
lazy from types import SimpleNamespace

lazy import numpy as np
lazy import polars as pl
lazy from nautilus_trader.execution import FeeModel

lazy from naughty.expr import (
    FfillLimitInput,
    InvalidExprError,
    WallDurationInput,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.runner.data import (
    BarArraySeries,
    BarTimestampAlignment,
    DataInput,
    TimeBound,
    _parse_time_bound_ns,
    _PreparedDataset,
    resample_closed_bars,
)
lazy from naughty.runner.results import (
    BacktestResult,
    ReturnLedger,
    _build_equity_df,
    _compute_return_metrics,
    _step_returns,
)
lazy from naughty.runner.session import _ReusableBacktestSession, execute_nautilus_backtest
lazy from naughty.runner.sweep import (
    _dispatch_pool_chunks,
    _prepare_grid_and_dataset,
    _resolve_worker_count,
    _run_prepared_items,
    _SweepIndexedItem,
    _SweepSharedConfig,
    _validate_exec_args,
)
lazy from naughty.runner.venues import AssetClass, Fees, VenueSpec
lazy from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StalePositionPolicy,
    Strategy,
    StrategyTemplate,
)
lazy from naughty.validation.permute import _DatasetPermuter
lazy from naughty.validation.stats import (
    _MINIMIZED_METRICS,
    _array_safe_eq,
    _best_score_index,
    _dataclass_to_dict,
    _format_kv_table,
    _rank_score,
    _should_maximize,
    _validate_finite_float,
    _validate_int,
    _validate_open_unit_float,
)

logger = logging.getLogger(__name__)

type MCPTMode = Literal["fixed", "in_sample", "oos"]
type MCPTSeedInput = int | np.random.SeedSequence | None
type _NdArray = np.ndarray
type _BacktestResult = BacktestResult
type _Fees = Fees
type _SweepItems = list[_SweepIndexedItem]
type _SweepCfg = _SweepSharedConfig

_OOS_RETURN_METRICS: Final[frozenset[str]] = frozenset(
    {"sharpe", "sortino", "total_return", "cagr", "max_drawdown", "max_drawdown_pct", "calmar"}
)
_OOS_SUPPORTED_METRICS: Final[frozenset[str]] = _OOS_RETURN_METRICS | frozenset(
    {"trade_count", "win_rate", "expectancy", "t_stat", "profit_factor", "net_pnl"}
)


def _finite_perm_mean_std(perm_scores: np.ndarray) -> tuple[float, float]:
    finite = perm_scores[np.isfinite(perm_scores)]
    if finite.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if finite.size >= 2 else 0.0
    return mean, std


def _compute_wfe(is_score: float, oos_score: float, *, should_maximize: bool) -> float:
    if not math.isfinite(is_score) or not math.isfinite(oos_score):
        return 0.0
    if should_maximize:
        return (oos_score / is_score) if is_score > 1e-12 else 0.0
    if is_score < -1e-12:
        return oos_score / is_score
    if oos_score > 1e-12:
        return is_score / oos_score
    return 1.0 if abs(is_score) <= 1e-12 else 0.0


def _base_timestamps(dataset: _PreparedDataset) -> np.ndarray:
    base_tf = dataset.timeframe
    ts_parts = [
        tf_map[base_tf].ts_event
        for sym, tf_map in dataset.bars_by_symbol_tf.items()
        if sym not in dataset.reference_symbols and base_tf in tf_map
    ] or [
        tf_map[base_tf].ts_event
        for tf_map in dataset.bars_by_symbol_tf.values()
        if base_tf in tf_map
    ]
    return np.unique(np.concatenate(ts_parts)) if ts_parts else np.empty(0, dtype=np.int64)


def _resolve_seed_sequence(seed: MCPTSeedInput) -> np.random.SeedSequence:
    if isinstance(seed, np.random.SeedSequence):
        return seed
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise InvalidExprError(
            f"seed must be an int, np.random.SeedSequence, or None, got {seed!r}."
        )
    return np.random.SeedSequence(seed)


@dataclass(frozen=True, slots=True)
class MCPTResult:
    """Monte Carlo Permutation Test (Timothy Masters) result and empirical p-value."""

    mode: MCPTMode
    metric: str
    maximize: bool
    n_perms: int
    real_score: float
    perm_scores: _NdArray = field(repr=False)
    p_value: float
    z_score: float
    percentile: float
    real_result: _BacktestResult = field(repr=False)
    selected_params: dict[str, Any]
    oos_start_ts: int | None = None

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MCPTResult):
            return NotImplemented
        return _array_safe_eq(self, other)

    def summary(self) -> str:
        perm_mean, perm_std = _finite_perm_mean_std(self.perm_scores)
        return _format_kv_table(
            f"MCPT ({self.mode}, metric={self.metric}, perms={self.n_perms})",
            (
                ("Real Score", f"{self.real_score:+.4f}"),
                ("Perm Mean +/- SD", f"{perm_mean:+.4f} +/- {perm_std:.4f}"),
                ("Empirical p-value", f"{self.p_value:.4f}"),
                ("Z-Score vs Null", f"{self.z_score:+.3f}"),
                ("Percentile", f"{self.percentile * 100.0:.1f}%"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        perm_mean, perm_std = _finite_perm_mean_std(self.perm_scores)
        return _dataclass_to_dict(
            self,
            exclude=("perm_scores", "real_result"),
            extra={"perm_mean": perm_mean, "perm_std": perm_std},
        )


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single chronological train/test fold inside :class:`WalkForwardResult`."""

    fold: int
    train_start_ts: int
    train_end_ts: int
    test_start_ts: int
    test_end_ts: int
    selected_params: dict[str, Any]
    train_score: float
    test_score: float
    efficiency: float
    train_result: _BacktestResult = field(repr=False)
    test_result: _BacktestResult = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self, exclude=("train_result", "test_result"))


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Aggregated walk-forward analysis across chronological rolling or anchored folds."""

    name: str
    timeframe: str
    metric: str
    anchored: bool
    n_splits: int
    embargo_bars: int
    initial_capital: float
    final_equity: float
    oos_metrics: dict[str, float]
    mean_is_score: float
    mean_oos_score: float
    wfe: float
    positive_folds: int
    folds: tuple[WalkForwardFold, ...]
    warmup_bars: int = 0
    _oos_eq_ts: _NdArray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _oos_eq_vals: _NdArray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _oos_drawdowns: _NdArray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WalkForwardResult):
            return NotImplemented
        return _array_safe_eq(self, other)

    def oos_equity_curve(self) -> pl.DataFrame:
        """Return stitched out-of-sample ``(ts_event, timestamp, equity, drawdown)`` DataFrame."""
        return _build_equity_df(self._oos_eq_ts, self._oos_eq_vals, self._oos_drawdowns)

    def to_ledger(
        self,
        *,
        code_version: str | None = None,
        recorded_at_utc: str | None = None,
    ) -> ReturnLedger:
        """Archive the stitched non-anticipative OOS return series into a :class:`ReturnLedger`."""
        return ReturnLedger.from_runs(
            self,
            code_version=code_version,
            recorded_at_utc=recorded_at_utc,
        )

    def to_polars(self) -> pl.DataFrame:
        """Return per-fold summary table as a Polars DataFrame."""
        if not self.folds:
            return pl.DataFrame(
                schema={
                    "fold": pl.Int64,
                    "train_score": pl.Float64,
                    "test_score": pl.Float64,
                    "efficiency": pl.Float64,
                    "oos_return": pl.Float64,
                    "oos_sharpe": pl.Float64,
                    "oos_max_drawdown": pl.Float64,
                    "oos_trades": pl.Int64,
                }
            )
        rows: list[dict[str, Any]] = []
        for f in self.folds:
            cutoff = f.test_start_ts if self.warmup_bars > 0 else None
            oos_ret, oos_sr, oos_dd, oos_trades = _extract_oos_metrics(
                f.test_result,
                oos_start_ts_ns=cutoff,
                asset_class=f.test_result._asset_class,
            )
            rows.append(
                {
                    "fold": f.fold,
                    "train_score": f.train_score,
                    "test_score": f.test_score,
                    "efficiency": f.efficiency,
                    "oos_return": oos_ret,
                    "oos_sharpe": oos_sr,
                    "oos_max_drawdown": oos_dd,
                    "oos_trades": oos_trades,
                    **{f"param_{k}": v for k, v in f.selected_params.items()},
                }
            )
        return pl.DataFrame(rows)

    def summary(self) -> str:
        mode = "anchored" if self.anchored else "rolling"
        m = self.oos_metrics
        return _format_kv_table(
            f"Walk-Forward Analysis ({self.name}, {mode}, K={len(self.folds)})",
            (
                ("Metric", self.metric),
                ("Mean IS / OOS", f"{self.mean_is_score:+.3f} / {self.mean_oos_score:+.3f}"),
                ("WFE (OOS / IS)", f"{self.wfe * 100.0:.1f}%"),
                ("Positive OOS Folds", f"{self.positive_folds}/{len(self.folds)}"),
                ("Stitched OOS Ret", f"{m['total_return'] * 100.0:+.2f}%"),
                ("Stitched OOS CAGR", f"{m['cagr'] * 100.0:+.2f}%"),
                ("Stitched OOS Sharpe", f"{m['sharpe']:+.3f}"),
                ("Stitched OOS MaxDD", f"{m['max_drawdown'] * 100.0:.2f}%"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


@dataclass(frozen=True, slots=True)
class StressPoint:
    """Single cost-multiplier stress evaluation point."""

    multiplier: float
    fees: _Fees
    score: float
    total_return: float
    sharpe: float
    max_drawdown: float
    trade_count: int
    result: _BacktestResult = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(
            self,
            exclude=("fees", "result"),
            extra={"maker_bps": self.fees.maker * 1e4, "taker_bps": self.fees.taker * 1e4},
        )


@dataclass(frozen=True, slots=True)
class StressResult:
    """Fee and slippage multiplier stress test summary."""

    strategy_name: str
    metric: str
    points: tuple[StressPoint, ...]
    breakeven_multiplier: float | None
    survives_2x: bool | None

    def to_polars(self) -> pl.DataFrame:
        schema: dict[str, Any] = {
            "multiplier": pl.Float64,
            "maker_bps": pl.Float64,
            "taker_bps": pl.Float64,
            "score": pl.Float64,
            "total_return": pl.Float64,
            "sharpe": pl.Float64,
            "max_drawdown": pl.Float64,
            "trade_count": pl.Int64,
        }
        rows = [
            {
                "multiplier": p.multiplier,
                "maker_bps": p.fees.maker * 1e4,
                "taker_bps": p.fees.taker * 1e4,
                "score": p.score,
                "total_return": p.total_return,
                "sharpe": p.sharpe,
                "max_drawdown": p.max_drawdown,
                "trade_count": p.trade_count,
            }
            for p in self.points
        ]
        return pl.DataFrame(rows, schema=schema)

    def summary(self) -> str:
        be_str = (
            f"{self.breakeven_multiplier:.2f}x" if self.breakeven_multiplier is not None else "n/a"
        )
        s2x_str = "n/a" if self.survives_2x is None else ("YES" if self.survives_2x else "NO")
        rows: list[tuple[str, str]] = [
            ("Breakeven Mult", be_str),
            ("Survives >=2x", s2x_str),
        ]
        rows.extend(
            (
                f"{p.multiplier:g}x ({p.fees.taker * 1e4:.1f}bps taker)",
                f"{self.metric}={p.score:+.3f}, ret={p.total_return * 100.0:+.2f}%",
            )
            for p in self.points
        )
        return _format_kv_table(f"Cost Stress Test ({self.strategy_name})", rows)

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


@dataclass(frozen=True, slots=True)
class _MCPTSharedConfig:
    """Pickle-safe shared config dispatched to MCPT worker chunks."""

    run_cfg: _SweepCfg
    items: _SweepItems
    metric: str
    should_maximize: bool
    start_index: int
    oos_start_ts_ns: int | None
    permute_volume: bool
    permute_aux: bool


def _oos_equity_slice(
    res: BacktestResult,
    oos_start_ts_ns: int | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    eq_ts, eq_vals = res._equity_arrays()
    if oos_start_ts_ns is not None and eq_ts.size > 0:
        idx = int(np.searchsorted(eq_ts, oos_start_ts_ns, side="left"))
        init_cap = float(eq_vals[idx - 1]) if idx > 0 else res.initial_capital
        eq_ts, eq_vals = eq_ts[idx:], eq_vals[idx:]
    else:
        init_cap = res.initial_capital
    final_eq = float(eq_vals[-1]) if eq_vals.size > 0 else init_cap
    return eq_ts, eq_vals, init_cap, final_eq


def _extract_oos_metrics(
    res: BacktestResult,
    *,
    oos_start_ts_ns: int | None = None,
    asset_class: AssetClass | None = None,
) -> tuple[float, float, float, int]:
    """Extract ``(total_return, sharpe, max_drawdown, trade_count)`` in a single OOS pass."""
    if oos_start_ts_ns is None:
        return (
            float(res.metrics["total_return"]),
            float(res.metrics["sharpe"]),
            float(res.metrics["max_drawdown"]),
            int(res.metrics["trade_count"]),
        )

    oos_ts, oos_vals, init_cap, final_eq = _oos_equity_slice(res, oos_start_ts_ns)
    _, max_dd, tot_ret, _, sharpe, _, _ = _compute_return_metrics(
        oos_ts,
        oos_vals,
        initial_capital=init_cap,
        final_equity=final_eq,
        tf_ns=parse_timeframe_ns(res.timeframe),
        asset_class=asset_class,
    )
    trades = res._ensure_trades_df()
    oos_trades = (
        int(trades.filter(pl.col("ts_opened") >= oos_start_ts_ns).height)
        if trades.height > 0
        else 0
    )
    return float(tot_ret), float(sharpe), float(max_dd), oos_trades


def _extract_score(
    res: BacktestResult,
    metric: str,
    *,
    oos_start_ts_ns: int | None = None,
    asset_class: AssetClass | None = None,
) -> float:
    if oos_start_ts_ns is None:
        return res._resolve_metric(metric)
    if metric not in _OOS_SUPPORTED_METRICS:
        raise InvalidExprError(
            f"Metric {metric!r} is not supported for out-of-sample evaluation; "
            f"supported OOS metrics: {sorted(_OOS_SUPPORTED_METRICS)}."
        )

    oos_ts, oos_vals, init_cap, final_eq = _oos_equity_slice(res, oos_start_ts_ns)
    if metric in _OOS_RETURN_METRICS:
        _, max_dd, tot_ret, cagr, sharpe, sortino, calmar = _compute_return_metrics(
            oos_ts,
            oos_vals,
            initial_capital=init_cap,
            final_equity=final_eq,
            tf_ns=parse_timeframe_ns(res.timeframe),
            asset_class=asset_class,
        )
        return float(
            {
                "sharpe": sharpe,
                "sortino": sortino,
                "total_return": tot_ret,
                "cagr": cagr,
                "max_drawdown": max_dd,
                "max_drawdown_pct": max_dd,
                "calmar": calmar,
            }[metric]
        )

    trades = res._ensure_trades_df()
    if metric == "trade_count":
        return (
            float(trades.filter(pl.col("ts_opened") >= oos_start_ts_ns).height)
            if trades.height > 0
            else 0.0
        )

    if trades.height > 0:
        oos_trades = trades.filter(pl.col("is_closed") & (pl.col("ts_opened") >= oos_start_ts_ns))
        pnls = oos_trades.get_column("realized_pnl").to_numpy().astype(np.float64, copy=False)
    else:
        pnls = np.empty(0, dtype=np.float64)

    if metric == "win_rate":
        return float(np.mean(pnls > 0.0)) if pnls.size > 0 else 0.0
    if metric == "expectancy":
        return float(np.mean(pnls)) if pnls.size > 0 else 0.0
    if metric == "t_stat":
        if pnls.size >= 2 and (pnl_std := float(np.std(pnls, ddof=1))) > 1e-15:
            return float(np.mean(pnls)) / (pnl_std / math.sqrt(float(pnls.size)))
        return 0.0
    if metric == "profit_factor":
        wins = float(np.sum(pnls[pnls > 0.0]))
        losses = abs(float(np.sum(pnls[pnls < 0.0])))
        return (wins / losses) if losses > 1e-12 else (float("inf") if wins > 0.0 else 0.0)
    return final_eq - init_cap


def _slice_bar_series(
    series: BarArraySeries,
    start_ts_ns: int,
    end_ts_ns: int,
) -> BarArraySeries:
    lo = int(np.searchsorted(series.ts_event, start_ts_ns, side="left"))
    hi = int(np.searchsorted(series.ts_event, end_ts_ns, side="right"))
    return BarArraySeries(
        ts_event=np.ascontiguousarray(series.ts_event[lo:hi], dtype=np.int64),
        open=np.ascontiguousarray(series.open[lo:hi], dtype=np.float64),
        high=np.ascontiguousarray(series.high[lo:hi], dtype=np.float64),
        low=np.ascontiguousarray(series.low[lo:hi], dtype=np.float64),
        close=np.ascontiguousarray(series.close[lo:hi], dtype=np.float64),
        volume=np.ascontiguousarray(series.volume[lo:hi], dtype=np.float64),
        aux={k: np.ascontiguousarray(v[lo:hi], dtype=np.float64) for k, v in series.aux.items()},
    )


def _slice_prepared_dataset(
    dataset: _PreparedDataset,
    *,
    start_ts_ns: int,
    end_ts_ns: int,
) -> _PreparedDataset:
    base_tf = dataset.timeframe
    base_tf_ns = parse_timeframe_ns(base_tf)
    new_bars: dict[str, dict[str, BarArraySeries]] = {}
    for sym, tf_map in dataset.bars_by_symbol_tf.items():
        if base_tf not in tf_map:
            new_bars[sym] = {
                tf: _slice_bar_series(series, start_ts_ns, end_ts_ns)
                for tf, series in tf_map.items()
            }
            continue
        sliced_base = _slice_bar_series(tf_map[base_tf], start_ts_ns, end_ts_ns)
        sym_tfs: dict[str, BarArraySeries] = {base_tf: sliced_base}
        for tf in sorted((k for k in tf_map if k != base_tf), key=parse_timeframe_ns):
            if parse_timeframe_ns(tf) >= base_tf_ns and len(sliced_base) > 0:
                sym_tfs[tf] = resample_closed_bars(
                    sliced_base, base_timeframe=base_tf, target_timeframe=tf
                )
            else:
                sym_tfs[tf] = _slice_bar_series(tf_map[tf], start_ts_ns, end_ts_ns)
        new_bars[sym] = sym_tfs

    new_ticks = {
        sym: [t for t in ticks if start_ts_ns <= int(t.ts_event) <= end_ts_ns]
        for sym, ticks in dataset.ticks_by_symbol.items()
    }
    return replace(dataset, bars_by_symbol_tf=new_bars, ticks_by_symbol=new_ticks)


def _run_mcpt_worker_chunk(
    args: tuple[_MCPTSharedConfig, list[tuple[int, np.random.SeedSequence]]],
) -> list[tuple[int, float]]:
    cfg, tasks = args
    if not tasks:
        return []
    rc = cfg.run_cfg
    out: list[tuple[int, float]] = []
    asset_class = rc.dataset.venue_spec.asset_class
    permuter = _DatasetPermuter(
        rc.dataset,
        start_index=cfg.start_index,
        start_ts_ns=cfg.oos_start_ts_ns,
        permute_volume=cfg.permute_volume,
        permute_aux=cfg.permute_aux,
    )
    single_item = len(cfg.items) == 1
    cached_single_compiled: Any | None = None
    cse_cache: dict[Any, Any] = {}
    session: _ReusableBacktestSession | None = None

    try:
        for perm_idx, seed_seq in tasks:
            perm_ds = permuter.permute(np.random.default_rng(seed_seq))
            cse_cache.clear()
            if session is None:
                session = _ReusableBacktestSession(
                    dataset=perm_ds,
                    capital=rc.capital,
                    fill_model=rc.fill_model,
                    fee_model=rc.fee_model,
                    settle_funding=rc.settle_funding,
                    cse_cache=cse_cache,
                    run_analysis=False,
                )
            else:
                session.reload_dataset(perm_ds, keep_strategies=single_item, cse_cache=cse_cache)
                if single_item and session._active_strategy is None:
                    cached_single_compiled = None

            best_val: float | None = None
            best_ranked: float | None = None
            for item in cfg.items:
                if single_item and cached_single_compiled is not None:
                    compiled = cached_single_compiled
                else:
                    compiled = rc.compile_item(item, dataset=perm_ds)
                    if single_item:
                        cached_single_compiled = compiled

                res = session.run_strategy(
                    compiled, strategy_name=item.strategy.name, params=item.params
                )
                score = _extract_score(
                    res,
                    cfg.metric,
                    oos_start_ts_ns=cfg.oos_start_ts_ns,
                    asset_class=asset_class,
                )
                ranked = _rank_score(score, should_maximize=cfg.should_maximize)
                if best_ranked is None or (
                    ranked > best_ranked if cfg.should_maximize else ranked < best_ranked
                ):
                    best_ranked, best_val = ranked, score
            out.append((perm_idx, 0.0 if best_val is None else best_val))
        return out
    finally:
        cse_cache.clear()
        if session is not None:
            session.dispose()


def _validate_mcpt_oos_split(
    dataset: _PreparedDataset,
    *,
    oos_start: TimeBound,
    oos_ts_ns: int,
    is_template: bool,
) -> None:
    base_ts = _base_timestamps(dataset)
    n_oos_bars = int(np.sum(base_ts >= oos_ts_ns))
    if is_template and int(np.sum(base_ts < oos_ts_ns)) < 1:
        raise InvalidExprError(
            f"oos_start={oos_start!r} leaves 0 in-sample bars; "
            "StrategyTemplate OOS mcpt() requires >= 1 in-sample bar."
        )
    if n_oos_bars < 2:
        raise InvalidExprError(
            f"oos_start={oos_start!r} leaves {n_oos_bars} out-of-sample bar(s); "
            "mcpt() requires >= 2 out-of-sample bars."
        )
    base_tf = dataset.timeframe
    has_permutable = any(
        len(tf_map[base_tf])
        - max(1, int(np.searchsorted(tf_map[base_tf].ts_event, oos_ts_ns, side="left")))
        >= 2
        for tf_map in dataset.bars_by_symbol_tf.values()
        if base_tf in tf_map
    )
    if not has_permutable:
        raise InvalidExprError(
            f"oos_start={oos_start!r} leaves fewer than 2 permutable out-of-sample bars."
        )


def _summarize_mcpt_scores(
    real_score: float,
    perm_scores: np.ndarray,
    *,
    should_maximize: bool,
) -> tuple[float, float, float]:
    """Return ``(p_value, z_score, percentile)`` using Phipson-Smyth ``(1 + extreme) / (N + 1)``."""
    n_p = int(perm_scores.size)
    if math.isnan(real_score) or n_p == 0:
        return 1.0, 0.0, 0.0
    if should_maximize:
        n_extreme = int(np.sum(perm_scores >= real_score))
        percentile = float(np.mean(perm_scores < real_score))
    else:
        n_extreme = int(np.sum(perm_scores <= real_score))
        percentile = float(np.mean(perm_scores > real_score))
    p_value = float(n_extreme + 1) / float(n_p + 1)

    perm_mean, perm_std = _finite_perm_mean_std(perm_scores)
    if math.isfinite(real_score) and perm_std > 1e-15:
        z_raw = (real_score - perm_mean) / perm_std
        z_score = z_raw if should_maximize else -z_raw
    else:
        z_score = 0.0
    return p_value, z_score, percentile


def mcpt[**P](
    strategy_or_template: Strategy | StrategyTemplate[P],
    *,
    data: DataInput | None = None,
    timeframe: str,
    n_perms: int = 200,
    metric: str = "sharpe",
    maximize: bool | None = None,
    seed: MCPTSeedInput = 42,
    where: Callable[[SimpleNamespace], bool] | None = None,
    start_index: int = 0,
    oos_start: TimeBound | None = None,
    permute_volume: bool = True,
    permute_aux: bool = False,
    max_workers: int | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    duration: WallDurationInput | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: Any | None = None,
) -> MCPTResult:
    """Run Timothy Masters' Monte Carlo Permutation Test on a Strategy or StrategyTemplate.

    - Fixed ``Strategy`` (``oos_start=None``): tests whether the rule beats random bar order.
    - ``StrategyTemplate`` (``oos_start=None``): re-optimizes the full grid on each permutation
      (in-sample MCPT capturing parameter-search data-mining bias).
    - With ``oos_start``: freezes bars prior to ``oos_start`` (optimizing there if given a
      template) and permutes only out-of-sample bars ``>= oos_start``.
    """
    n_p = _validate_int(n_perms, "n_perms", minimum=1)
    start_idx = _validate_int(start_index, "start_index", minimum=0)
    if oos_start is not None and start_idx > 0:
        raise InvalidExprError("Pass either oos_start or start_index > 0 to mcpt(), not both.")
    if oos_start is not None and metric not in _OOS_SUPPORTED_METRICS:
        raise InvalidExprError(
            f"Metric {metric!r} is not supported for out-of-sample mcpt(); "
            f"supported OOS metrics: {sorted(_OOS_SUPPORTED_METRICS)}."
        )
    validated_capital, workers = _validate_exec_args(
        capital, timeframe, bar_timestamps, start, end, duration, max_workers, fee_model
    )
    seed_seq = _resolve_seed_sequence(seed)

    prepared = _prepare_grid_and_dataset(
        strategy_or_template,
        data=data,
        timeframe=timeframe,
        where=where,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )
    assert prepared is not None
    dataset, indexed_items, ref_tuple = prepared.dataset, prepared.items, prepared.ref_tuple
    should_max = _should_maximize(metric, maximize)
    oos_ts_ns = _parse_time_bound_ns(oos_start, bound="start") if oos_start is not None else None
    if oos_ts_ns is not None and bar_timestamps == "open":
        oos_ts_ns += parse_timeframe_ns(dataset.timeframe)
    asset_class = dataset.venue_spec.asset_class

    base_cfg = _SweepSharedConfig(
        dataset=dataset,
        capital=validated_capital,
        missing_bar=missing_bar,
        ffill_limit=resolve_ffill_limit(ffill_limit, dataset.timeframe),
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ref_tuple=ref_tuple,
    )

    is_template = isinstance(strategy_or_template, StrategyTemplate)
    eval_items = indexed_items
    if oos_ts_ns is not None:
        assert oos_start is not None
        _validate_mcpt_oos_split(
            dataset, oos_start=oos_start, oos_ts_ns=oos_ts_ns, is_template=is_template
        )
        mode: MCPTMode = "oos"
        if is_template:
            # Select winning parameter set strictly on unpermuted IS (< oos_ts_ns).
            is_ds = _slice_prepared_dataset(dataset, start_ts_ns=-1 << 62, end_ts_ns=oos_ts_ns - 1)
            is_results = _run_prepared_items(
                replace(base_cfg, dataset=is_ds),
                indexed_items,
                max_workers=workers,
                context="MCPT",
            )
            is_scores = [_extract_score(r, metric) for r in is_results]
            eval_items = [indexed_items[_best_score_index(is_scores, should_maximize=should_max)]]
    else:
        mode = "in_sample" if is_template else "fixed"

    real_results = _run_prepared_items(base_cfg, eval_items, max_workers=workers, context="MCPT")
    real_scores = [
        _extract_score(r, metric, oos_start_ts_ns=oos_ts_ns, asset_class=asset_class)
        for r in real_results
    ]
    best_real_i = _best_score_index(real_scores, should_maximize=should_max)
    real_result, real_score = real_results[best_real_i], real_scores[best_real_i]

    shared_cfg = _MCPTSharedConfig(
        run_cfg=base_cfg,
        items=eval_items,
        metric=metric,
        should_maximize=should_max,
        start_index=start_idx,
        oos_start_ts_ns=oos_ts_ns,
        permute_volume=permute_volume,
        permute_aux=permute_aux,
    )

    tasks = list(enumerate(seed_seq.spawn(n_p)))
    total_bars = sum(
        len(bar_s) for tf_map in dataset.bars_by_symbol_tf.values() for bar_s in tf_map.values()
    )
    eff_workers = _resolve_worker_count(
        n_tasks=n_p,
        work_units=total_bars * len(eval_items) * n_p,
        max_workers=workers,
        fill_model=fill_model,
        fee_model=fee_model,
        context="MCPT",
    )

    if eff_workers <= 1:
        by_idx = dict(_run_mcpt_worker_chunk((shared_cfg, tasks)))
    else:
        chunks = [(shared_cfg, tasks[w::eff_workers]) for w in range(eff_workers)]
        chunk_outputs = _dispatch_pool_chunks(
            _run_mcpt_worker_chunk, chunks, eff_workers=eff_workers, context="MCPT"
        )
        by_idx = dict(*chunk_res for chunk_res in chunk_outputs)

    perm_scores = np.asarray([by_idx[i] for i in range(n_p)], dtype=np.float64)
    p_value, z_score, percentile = _summarize_mcpt_scores(
        real_score, perm_scores, should_maximize=should_max
    )

    return MCPTResult(
        mode=mode,
        metric=metric,
        maximize=should_max,
        n_perms=n_p,
        real_score=real_score,
        perm_scores=perm_scores,
        p_value=p_value,
        z_score=z_score,
        percentile=percentile,
        real_result=real_result,
        selected_params=dict(eval_items[best_real_i].params),
        oos_start_ts=oos_ts_ns,
    )


def _compute_walk_forward_splits(
    base_ts: np.ndarray,
    *,
    n_splits: int,
    train_ratio: float,
    anchored: bool,
    embargo_bars: int,
    warmup_bars: int,
) -> list[tuple[int, int, int, int, int]]:
    """Return ``(tr_start_ts, tr_end_ts, warm_start_ts, te_start_ts, te_end_ts)`` per fold."""
    n_bars = int(base_ts.size)
    ratio = train_ratio / (1.0 - train_ratio)
    test_len = int((n_bars - embargo_bars) / (ratio + float(n_splits)))
    train_len = n_bars - embargo_bars - n_splits * test_len
    if test_len < 2 or train_len < 2:
        raise InvalidExprError(
            f"Not enough bars ({n_bars}) for walk_forward(n_splits={n_splits}, "
            f"train_ratio={train_ratio}, embargo_bars={embargo_bars}); "
            "need a larger dataset or fewer splits."
        )

    splits: list[tuple[int, int, int, int, int]] = []
    for fold_idx in range(n_splits):
        train_i0 = 0 if anchored else fold_idx * test_len
        train_i1 = train_len + fold_idx * test_len - 1
        test_i0 = train_i1 + 1 + embargo_bars
        test_i1 = min(n_bars - 1, test_i0 + test_len - 1)
        warm_i0 = max(0, test_i0 - warmup_bars) if warmup_bars > 0 else test_i0
        splits.append(
            (
                int(base_ts[train_i0]),
                int(base_ts[train_i1]),
                int(base_ts[warm_i0]),
                int(base_ts[test_i0]),
                int(base_ts[test_i1]),
            )
        )
    return splits


def _stitch_fold_equity(
    test_res: BacktestResult,
    *,
    oos_cutoff: int | None,
    running_equity: float,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Slice a fold's OOS equity, compound onto ``running_equity``, and report positive return."""
    f_ts, f_eq, fold_init_cap, fold_final_eq = _oos_equity_slice(test_res, oos_cutoff)
    if f_eq.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), running_equity, False

    fold_positive = fold_init_cap > 0.0 and ((fold_final_eq / fold_init_cap) - 1.0) > 0.0
    growth = np.maximum(1.0 + _step_returns(f_eq, fold_init_cap), 0.0)
    compounded = max(running_equity, 0.0) * np.cumprod(growth)
    return f_ts, compounded, max(float(compounded[-1]), 0.0), fold_positive


def walk_forward[**P](
    strategy_or_template: StrategyTemplate[P] | Strategy,
    *,
    data: DataInput | None = None,
    timeframe: str,
    n_splits: int = 5,
    train_ratio: float = 0.7,
    anchored: bool = False,
    embargo_bars: int = 0,
    warmup_bars: int = 0,
    metric: str = "sharpe",
    maximize: bool | None = None,
    where: Callable[[SimpleNamespace], bool] | None = None,
    max_workers: int | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    duration: WallDurationInput | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: Any | None = None,
) -> WalkForwardResult:
    """Run rolling or anchored walk-forward optimization and stitch out-of-sample equity."""
    k_splits = _validate_int(n_splits, "n_splits", minimum=1)
    tr_ratio = _validate_open_unit_float(train_ratio, "train_ratio")
    embargo = _validate_int(embargo_bars, "embargo_bars", minimum=0)
    warmup = _validate_int(warmup_bars, "warmup_bars", minimum=0)
    if warmup > 0 and metric not in _OOS_SUPPORTED_METRICS:
        raise InvalidExprError(
            f"Metric {metric!r} is not supported with walk_forward(warmup_bars > 0); "
            f"supported OOS metrics: {sorted(_OOS_SUPPORTED_METRICS)}."
        )
    validated_capital, workers = _validate_exec_args(
        capital, timeframe, bar_timestamps, start, end, duration, max_workers, fee_model
    )

    prepared = _prepare_grid_and_dataset(
        strategy_or_template,
        data=data,
        timeframe=timeframe,
        where=where,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )
    assert prepared is not None
    dataset, indexed_items, ref_tuple = prepared.dataset, prepared.items, prepared.ref_tuple
    should_max = _should_maximize(metric, maximize)
    asset_class = dataset.venue_spec.asset_class

    base_cfg = _SweepSharedConfig(
        dataset=dataset,
        capital=validated_capital,
        missing_bar=missing_bar,
        ffill_limit=resolve_ffill_limit(ffill_limit, dataset.timeframe),
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ref_tuple=ref_tuple,
    )

    splits = _compute_walk_forward_splits(
        _base_timestamps(dataset),
        n_splits=k_splits,
        train_ratio=tr_ratio,
        anchored=anchored,
        embargo_bars=embargo,
        warmup_bars=warmup,
    )

    folds: list[WalkForwardFold] = []
    stitched_ts_parts: list[np.ndarray] = []
    stitched_eq_parts: list[np.ndarray] = []
    running_equity = validated_capital
    pos_folds = 0
    session_box: list[_ReusableBacktestSession | None] = [None]

    try:
        for fold_idx, (tr_start_ts, tr_end_ts, warm_start_ts, te_start_ts, te_end_ts) in enumerate(
            splits
        ):
            train_ds = _slice_prepared_dataset(
                dataset, start_ts_ns=tr_start_ts, end_ts_ns=tr_end_ts
            )
            train_results = _run_prepared_items(
                replace(base_cfg, dataset=train_ds),
                indexed_items,
                max_workers=workers,
                context="WalkForward",
                _session_box=session_box,
            )
            train_scores = [_extract_score(r, metric) for r in train_results]
            best_i = _best_score_index(train_scores, should_maximize=should_max)
            best_item, best_train_res, best_train_score = (
                indexed_items[best_i],
                train_results[best_i],
                train_scores[best_i],
            )

            test_ds = _slice_prepared_dataset(
                dataset, start_ts_ns=warm_start_ts, end_ts_ns=te_end_ts
            )
            test_res = _run_prepared_items(
                replace(base_cfg, dataset=test_ds),
                [best_item],
                max_workers=1,
                context="WalkForward",
                _session_box=session_box,
            )[0]
            oos_cutoff = te_start_ts if warm_start_ts < te_start_ts else None
            test_score = _extract_score(
                test_res, metric, oos_start_ts_ns=oos_cutoff, asset_class=asset_class
            )
            folds.append(
                WalkForwardFold(
                    fold=fold_idx,
                    train_start_ts=tr_start_ts,
                    train_end_ts=tr_end_ts,
                    test_start_ts=te_start_ts,
                    test_end_ts=te_end_ts,
                    selected_params=dict(best_item.params),
                    train_score=best_train_score,
                    test_score=test_score,
                    efficiency=_compute_wfe(
                        best_train_score, test_score, should_maximize=should_max
                    ),
                    train_result=best_train_res,
                    test_result=test_res,
                )
            )
            f_ts, compounded, running_equity, fold_pos = _stitch_fold_equity(
                test_res, oos_cutoff=oos_cutoff, running_equity=running_equity
            )
            pos_folds += int(fold_pos)
            if f_ts.size > 0:
                stitched_ts_parts.append(f_ts)
                stitched_eq_parts.append(compounded)
    finally:
        if session_box[0] is not None:
            session_box[0].dispose()
            session_box[0] = None

    oos_ts = np.concatenate(stitched_ts_parts) if stitched_ts_parts else np.empty(0, dtype=np.int64)
    oos_eq = (
        np.concatenate(stitched_eq_parts) if stitched_eq_parts else np.empty(0, dtype=np.float64)
    )
    oos_dd, max_dd, tot_ret, cagr, sharpe, sortino, calmar = _compute_return_metrics(
        oos_ts,
        oos_eq,
        initial_capital=validated_capital,
        final_equity=running_equity,
        tf_ns=parse_timeframe_ns(dataset.timeframe),
        asset_class=asset_class,
    )

    finite_is = [f.train_score for f in folds if math.isfinite(f.train_score)]
    finite_oos = [f.test_score for f in folds if math.isfinite(f.test_score)]
    mean_is = float(np.mean(finite_is)) if finite_is else 0.0
    mean_oos = float(np.mean(finite_oos)) if finite_oos else 0.0

    return WalkForwardResult(
        name=strategy_or_template.name,
        timeframe=dataset.timeframe,
        metric=metric,
        anchored=anchored,
        n_splits=k_splits,
        embargo_bars=embargo,
        initial_capital=validated_capital,
        final_equity=running_equity,
        oos_metrics={
            "total_return": tot_ret,
            "cagr": cagr,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_dd,
            "calmar": calmar,
        },
        mean_is_score=mean_is,
        mean_oos_score=mean_oos,
        wfe=_compute_wfe(mean_is, mean_oos, should_maximize=should_max),
        positive_folds=pos_folds,
        folds=tuple(folds),
        warmup_bars=warmup,
        _oos_eq_ts=oos_ts,
        _oos_eq_vals=oos_eq,
        _oos_drawdowns=oos_dd,
    )


def _scale_fees(base_fees: Fees, multiplier: float) -> Fees:
    if multiplier == 0.0:
        maker = 0.0
    elif base_fees.maker >= 0.0:
        maker = base_fees.maker * multiplier
    else:
        maker = base_fees.maker / multiplier if multiplier > 1.0 else base_fees.maker
    return Fees(
        maker=maker,
        taker=base_fees.taker * multiplier,
        include_spread=base_fees.include_spread,
        stop_slip_offset=base_fees.stop_slip_offset * multiplier,
        max_spread_bps=(
            base_fees.max_spread_bps * multiplier if base_fees.max_spread_bps is not None else None
        ),
    )


def _compute_stress_breakeven(
    points: Sequence[StressPoint],
    metric: str,
) -> tuple[float | None, bool | None]:
    if metric in _MINIMIZED_METRICS:
        return None, None
    threshold = 1.0 if metric == "profit_factor" else 0.0

    breakeven: float | None = None
    for prev_p, cur_p in itertools.pairwise(points):
        if prev_p.score > threshold >= cur_p.score:
            if cur_p.score == threshold:
                breakeven = cur_p.multiplier
            elif math.isfinite(prev_p.score) and math.isfinite(cur_p.score):
                denom = prev_p.score - cur_p.score
                frac = (prev_p.score - threshold) / denom if denom > 1e-15 else 0.0
                breakeven = prev_p.multiplier + frac * (cur_p.multiplier - prev_p.multiplier)
            break

    exact_2x = next((p for p in points if abs(p.multiplier - 2.0) <= 1e-9), None)
    if exact_2x is not None:
        return breakeven, bool(exact_2x.score > threshold)

    survives_2x: bool | None = None
    for prev_p, cur_p in itertools.pairwise(points):
        if prev_p.multiplier < 2.0 < cur_p.multiplier:
            if math.isfinite(prev_p.score) and math.isfinite(cur_p.score):
                t = (2.0 - prev_p.multiplier) / (cur_p.multiplier - prev_p.multiplier)
                survives_2x = bool(prev_p.score + t * (cur_p.score - prev_p.score) > threshold)
            elif prev_p.score > threshold and cur_p.score > threshold:
                survives_2x = True
            elif prev_p.score <= threshold and cur_p.score <= threshold:
                survives_2x = False
            break
    return breakeven, survives_2x


def stress_test(
    strategy: Strategy,
    *,
    data: DataInput | None = None,
    timeframe: str,
    multipliers: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
    metric: str = "sharpe",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    duration: WallDurationInput | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: Any | None = None,
) -> StressResult:
    """Re-run a concrete ``Strategy`` across fee & slippage multipliers to find break-even cost.

    Note: scales declarative ``VenueSpec.fees`` (:class:`~naughty.Fees`) rates and slippage
    offsets rather than custom Nautilus ``FeeModel`` instances.
    """
    if not isinstance(strategy, Strategy):
        raise InvalidExprError(
            f"stress_test() expects a concrete Strategy, got {type(strategy).__name__!r}."
        )
    if not multipliers:
        raise InvalidExprError("multipliers must be a non-empty sequence of non-negative floats.")

    mult_vals = sorted(
        {_validate_finite_float(raw_m, "multiplier", ge=0.0) for raw_m in multipliers}
    )
    validated_capital, _ = _validate_exec_args(
        capital, timeframe, bar_timestamps, start, end, duration
    )
    prepared = _prepare_grid_and_dataset(
        strategy,
        data=data,
        timeframe=timeframe,
        where=None,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )
    assert prepared is not None
    base_dataset, item, ref_tuple = prepared.dataset, prepared.items[0], prepared.ref_tuple
    base_cfg = _SweepSharedConfig(
        dataset=base_dataset,
        capital=validated_capital,
        missing_bar=missing_bar,
        ffill_limit=resolve_ffill_limit(ffill_limit, base_dataset.timeframe),
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=None,
        settle_funding=settle_funding,
        ref_tuple=ref_tuple,
    )
    base_fees = base_dataset.venue_spec.fees

    points: list[StressPoint] = []
    cse_cache: dict[Any, Any] = {}
    try:
        for m in mult_vals:
            scaled_fees = _scale_fees(base_fees, m)
            scaled_ds = replace(
                base_dataset, venue_spec=replace(base_dataset.venue_spec, fees=scaled_fees)
            )
            res = execute_nautilus_backtest(
                base_cfg.compile_item(item, dataset=scaled_ds),
                dataset=scaled_ds,
                capital=validated_capital,
                strategy_name=strategy.name,
                params={},
                fill_model=fill_model,
                fee_model=None,
                settle_funding=settle_funding,
                cse_cache=cse_cache,
            )
            points.append(
                StressPoint(
                    multiplier=m,
                    fees=scaled_fees,
                    score=_extract_score(res, metric),
                    total_return=float(res.metrics["total_return"]),
                    sharpe=float(res.metrics["sharpe"]),
                    max_drawdown=float(res.metrics["max_drawdown"]),
                    trade_count=int(res.metrics["trade_count"]),
                    result=res,
                )
            )
    finally:
        cse_cache.clear()

    breakeven, survives_2x = _compute_stress_breakeven(points, metric)
    return StressResult(
        strategy_name=strategy.name,
        metric=metric,
        points=tuple(points),
        breakeven_multiplier=breakeven,
        survives_2x=survives_2x,
    )


__all__ = [
    "MCPTMode",
    "MCPTResult",
    "MCPTSeedInput",
    "StressPoint",
    "StressResult",
    "WalkForwardFold",
    "WalkForwardResult",
    "mcpt",
    "stress_test",
    "walk_forward",
]
