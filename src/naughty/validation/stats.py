"""Pure statistical validation math (PSR, DSR, MinTRL, Bootstrap, Trade MC, Stability, CSCV/PBO)."""

import itertools
import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Final, Literal
lazy from collections.abc import Mapping, Sequence

import numpy as np

from naughty.expr import InvalidExprError

type BootstrapMethod = Literal["stationary", "circular"]
type CSCVMetric = Literal["sharpe", "total_return"]
type SeedInput = int | np.random.Generator | None

_SQRT2: Final[float] = math.sqrt(2.0)
_EULER_GAMMA: Final[float] = 0.5772156649015329
_STD_NORMAL: Final[NormalDist] = NormalDist(0.0, 1.0)
_BOOT_CHUNK_SIZE: Final[int] = 256
_CSCV_CHUNK_SIZE: Final[int] = 2048
_MINIMIZED_METRICS: Final[frozenset[str]] = frozenset({"max_drawdown", "max_drawdown_pct"})


def _norm_cdf(x: float) -> float:
    """Standard normal CDF accurate to float64 precision without SciPy."""
    return 0.5 * math.erfc(-x / _SQRT2)


def _norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (quantile function) clamped away from 0 and 1."""
    clamped = min(max(float(p), 1e-15), 1.0 - 1e-15)
    return float(_STD_NORMAL.inv_cdf(clamped))


def _validate_int(val: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise InvalidExprError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    return val


def _validate_finite_float(
    val: object,
    name: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(f"{name} must be a finite float, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise InvalidExprError(f"{name} must be a finite float, got {val!r}.")
    if gt is not None and not (fval > gt):
        raise InvalidExprError(f"{name} must be a finite float > {gt}, got {val!r}.")
    if ge is not None and not (fval >= ge):
        raise InvalidExprError(f"{name} must be a finite float >= {ge}, got {val!r}.")
    if lt is not None and not (fval < lt):
        raise InvalidExprError(f"{name} must be a finite float < {lt}, got {val!r}.")
    if le is not None and not (fval <= le):
        raise InvalidExprError(f"{name} must be a finite float <= {le}, got {val!r}.")
    return fval


def _validate_open_unit_float(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(f"{name} must be a float in (0, 1), got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or not (0.0 < fval < 1.0):
        raise InvalidExprError(f"{name} must be in (0, 1), got {val!r}.")
    return fval


def _validate_max_workers(max_workers: object) -> int | None:
    if max_workers is None:
        return None
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise InvalidExprError(f"max_workers must be an integer >= 1 or None, got {max_workers!r}.")
    return max_workers


def _resolve_rng(seed: SeedInput) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise InvalidExprError(f"seed must be an int, np.random.Generator, or None, got {seed!r}.")
    return np.random.default_rng(seed)


def _should_maximize(metric: str, maximize: bool | None = None) -> bool:
    return (metric not in _MINIMIZED_METRICS) if maximize is None else maximize


def _rank_score(val: float, *, should_maximize: bool) -> float:
    if math.isnan(val):
        return float("-inf") if should_maximize else float("inf")
    return val


def _best_score_index(scores: Sequence[float], *, should_maximize: bool) -> int:
    if not scores:
        raise InvalidExprError("Cannot select best index from an empty score sequence.")

    def _key(idx: int) -> float:
        return _rank_score(scores[idx], should_maximize=should_maximize)

    return (
        max(range(len(scores)), key=_key) if should_maximize else min(range(len(scores)), key=_key)
    )


def _clean_returns_1d(returns: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def _ddof0_skew_kurtosis(arr: np.ndarray, *, mean: float | None = None) -> tuple[float, float]:
    """Return ``(skewness, pearson_kurtosis)`` using consistent ``ddof=0`` population moments."""
    n = int(arr.size)
    if n < 3:
        return 0.0, 3.0
    mu = float(np.mean(arr)) if mean is None else mean
    d = arr - mu
    m2 = float(np.mean(d * d))
    if m2 <= 1e-30:
        return 0.0, 3.0
    z = d / math.sqrt(m2)
    z2 = z * z
    skew = float(np.mean(z2 * z))
    kurt = max(1.0, float(np.mean(z2 * z2))) if n >= 4 else 3.0
    return skew, kurt


def _return_moments(returns: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return ``(mean, std_ddof1, skewness, pearson_kurtosis, lower_tail_ratio, tail_ratio)``.

    Skewness and Pearson kurtosis use consistent ``ddof=0`` population central moments
    (matching ``scipy.stats.skew(..., bias=True)`` and
    ``scipy.stats.kurtosis(..., bias=True, fisher=False)``), guaranteeing ``kurtosis >= 1.0``.
    """
    n = int(returns.size)
    if n == 0:
        return 0.0, 0.0, 0.0, 3.0, 1.0, 1.0
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1)) if n >= 2 else 0.0
    skew, kurt = _ddof0_skew_kurtosis(returns, mean=mean_r)

    q05, q10, q50, q90, q95 = (
        float(v) for v in np.quantile(returns, (0.05, 0.10, 0.50, 0.90, 0.95))
    )
    up_wing = max(q90 - q50, 1e-6)
    dn_wing = max(q50 - q10, 0.0)
    lower_tail_ratio = dn_wing / up_wing if (dn_wing > 0.0 or (q90 - q50) > 1e-12) else 1.0
    tail_ratio = abs(q95) / abs(q05) if abs(q05) > 1e-12 else 1.0
    return mean_r, std_r, skew, kurt, lower_tail_ratio, tail_ratio


def _format_kv_table(title: str | None, rows: Sequence[tuple[str, str]]) -> str:
    default_w = len(title) if title is not None else 8
    width = max((len(k) for k, _ in rows), default=default_w) + 2
    val_width = max((len(v) for _, v in rows), default=8)
    sep = "+" + "-" * (width + 2) + "+" + "-" * (val_width + 2) + "+"
    lines: list[str] = [title, sep] if title is not None else [sep]
    lines.extend(f"| {k:<{width}} | {v:>{val_width}} |" for k, v in rows)
    lines.append(sep)
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class PSRResult:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado) and Minimum Track Record Length."""

    psr: float
    z_score: float
    sharpe: float
    benchmark_sharpe: float
    sr_std: float
    n_obs: int
    periods_per_year: float
    skewness: float
    kurtosis: float
    excess_kurtosis: float
    min_trl_bars: float
    min_trl_years: float
    confidence: float

    def summary(self) -> str:
        trl_str = f"{self.min_trl_years:.2f}y" if math.isfinite(self.min_trl_years) else "inf"
        return _format_kv_table(
            "Probabilistic Sharpe Ratio (PSR)",
            (
                ("PSR", f"{self.psr * 100.0:.2f}%"),
                ("Z-Score", f"{self.z_score:+.3f}"),
                ("Sharpe (ann)", f"{self.sharpe:+.3f}"),
                ("Benchmark SR", f"{self.benchmark_sharpe:+.3f}"),
                ("Observations", f"{self.n_obs}"),
                ("Skewness", f"{self.skewness:+.3f}"),
                ("Excess Kurtosis", f"{self.excess_kurtosis:+.3f}"),
                (f"MinTRL ({self.confidence * 100:.0f}%)", trl_str),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "psr": self.psr,
            "z_score": self.z_score,
            "sharpe": self.sharpe,
            "benchmark_sharpe": self.benchmark_sharpe,
            "sr_std": self.sr_std,
            "n_obs": self.n_obs,
            "periods_per_year": self.periods_per_year,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "excess_kurtosis": self.excess_kurtosis,
            "min_trl_bars": self.min_trl_bars if math.isfinite(self.min_trl_bars) else None,
            "min_trl_years": self.min_trl_years if math.isfinite(self.min_trl_years) else None,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class DSRResult:
    """Deflated Sharpe Ratio adjusted for multiple testing (Bailey & Lopez de Prado, 2014)."""

    dsr: float
    z_score: float
    sharpe: float
    expected_max_sharpe: float
    n_trials: int
    n_effective_trials: float
    sr_variance: float
    n_obs: int
    periods_per_year: float
    skewness: float
    kurtosis: float
    excess_kurtosis: float
    min_trl_bars: float
    min_trl_years: float
    confidence: float

    def summary(self) -> str:
        return _format_kv_table(
            "Deflated Sharpe Ratio (DSR)",
            (
                ("DSR", f"{self.dsr * 100.0:.2f}%"),
                ("Z-Score", f"{self.z_score:+.3f}"),
                ("Observed Sharpe", f"{self.sharpe:+.3f}"),
                ("Expected Max SR*", f"{self.expected_max_sharpe:+.3f}"),
                ("Trials (raw / eff)", f"{self.n_trials} / {self.n_effective_trials:.1f}"),
                ("Trial SR Variance", f"{self.sr_variance:.4f}"),
                ("Observations", f"{self.n_obs}"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dsr": self.dsr,
            "z_score": self.z_score,
            "sharpe": self.sharpe,
            "expected_max_sharpe": self.expected_max_sharpe,
            "n_trials": self.n_trials,
            "n_effective_trials": self.n_effective_trials,
            "sr_variance": self.sr_variance,
            "n_obs": self.n_obs,
            "periods_per_year": self.periods_per_year,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "excess_kurtosis": self.excess_kurtosis,
            "min_trl_bars": self.min_trl_bars if math.isfinite(self.min_trl_bars) else None,
            "min_trl_years": self.min_trl_years if math.isfinite(self.min_trl_years) else None,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Stationary or circular block bootstrap confidence intervals & Carver left-tail checks."""

    method: BootstrapMethod
    n_boot: int
    n_obs: int
    block_len: int
    confidence: float
    observed_sharpe: float
    sharpe_median: float
    sharpe_ci: tuple[float, float]
    sharpe_p_positive: float
    observed_cagr: float
    cagr_median: float
    cagr_ci: tuple[float, float]
    total_return_ci: tuple[float, float]
    observed_max_drawdown: float
    max_drawdown_median: float
    max_drawdown_ci: tuple[float, float]
    max_drawdown_q90: float
    max_drawdown_q95: float
    kelly_frac: float
    geometric_mean_bps: float
    boot_gm_q10_bps: float
    boot_gm_q25_bps: float
    return_skew: float
    lower_tail_ratio: float
    tail_ratio: float
    left_tail_ok: bool

    def summary(self) -> str:
        pct = round(self.confidence * 100.0)
        return _format_kv_table(
            f"Block Bootstrap ({self.method}, B={self.n_boot}, L={self.block_len})",
            (
                ("Sharpe (obs / med)", f"{self.observed_sharpe:+.3f} / {self.sharpe_median:+.3f}"),
                (f"Sharpe {pct}% CI", f"[{self.sharpe_ci[0]:+.3f}, {self.sharpe_ci[1]:+.3f}]"),
                ("P(Sharpe > 0)", f"{self.sharpe_p_positive * 100.0:.1f}%"),
                (
                    f"CAGR {pct}% CI",
                    f"[{self.cagr_ci[0] * 100.0:+.1f}%, {self.cagr_ci[1] * 100.0:+.1f}%]",
                ),
                (
                    "MaxDD (obs / q95)",
                    f"{self.observed_max_drawdown * 100.0:.2f}% / "
                    f"{self.max_drawdown_q95 * 100.0:.2f}%",
                ),
                (
                    "GM bps (obs / q10)",
                    f"{self.geometric_mean_bps:+.2f} / {self.boot_gm_q10_bps:+.2f}",
                ),
                ("Skew / LowerTail", f"{self.return_skew:+.2f} / {self.lower_tail_ratio:.2f}"),
                ("Left-Tail OK", "YES" if self.left_tail_ok else "NO"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_boot": self.n_boot,
            "n_obs": self.n_obs,
            "block_len": self.block_len,
            "confidence": self.confidence,
            "observed_sharpe": self.observed_sharpe,
            "sharpe_median": self.sharpe_median,
            "sharpe_ci": list(self.sharpe_ci),
            "sharpe_p_positive": self.sharpe_p_positive,
            "observed_cagr": self.observed_cagr,
            "cagr_median": self.cagr_median,
            "cagr_ci": list(self.cagr_ci),
            "total_return_ci": list(self.total_return_ci),
            "observed_max_drawdown": self.observed_max_drawdown,
            "max_drawdown_median": self.max_drawdown_median,
            "max_drawdown_ci": list(self.max_drawdown_ci),
            "max_drawdown_q90": self.max_drawdown_q90,
            "max_drawdown_q95": self.max_drawdown_q95,
            "kelly_frac": self.kelly_frac,
            "geometric_mean_bps": self.geometric_mean_bps,
            "boot_gm_q10_bps": self.boot_gm_q10_bps,
            "boot_gm_q25_bps": self.boot_gm_q25_bps,
            "return_skew": self.return_skew,
            "lower_tail_ratio": self.lower_tail_ratio,
            "tail_ratio": self.tail_ratio,
            "left_tail_ok": self.left_tail_ok,
        }


@dataclass(frozen=True, slots=True)
class TradeMonteCarloResult:
    """Trade-order shuffle Monte Carlo drawdown distribution and risk-of-ruin estimate."""

    n_trades: int
    n_sims: int
    initial_capital: float
    ruin_drawdown: float
    observed_max_drawdown: float
    max_drawdown_median: float
    max_drawdown_q90: float
    max_drawdown_q95: float
    max_drawdown_q99: float
    risk_of_ruin: float

    def summary(self) -> str:
        return _format_kv_table(
            f"Trade-Order Monte Carlo (N={self.n_trades}, sims={self.n_sims})",
            (
                ("Observed MaxDD", f"{self.observed_max_drawdown * 100.0:.2f}%"),
                ("Median MaxDD", f"{self.max_drawdown_median * 100.0:.2f}%"),
                (
                    "90% / 95% MaxDD",
                    f"{self.max_drawdown_q90 * 100.0:.2f}% / {self.max_drawdown_q95 * 100.0:.2f}%",
                ),
                ("99% MaxDD", f"{self.max_drawdown_q99 * 100.0:.2f}%"),
                (
                    f"Risk of Ruin (>={self.ruin_drawdown * 100.0:.0f}%)",
                    f"{self.risk_of_ruin * 100.0:.2f}%",
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trades": self.n_trades,
            "n_sims": self.n_sims,
            "initial_capital": self.initial_capital,
            "ruin_drawdown": self.ruin_drawdown,
            "observed_max_drawdown": self.observed_max_drawdown,
            "max_drawdown_median": self.max_drawdown_median,
            "max_drawdown_q90": self.max_drawdown_q90,
            "max_drawdown_q95": self.max_drawdown_q95,
            "max_drawdown_q99": self.max_drawdown_q99,
            "risk_of_ruin": self.risk_of_ruin,
        }


@dataclass(frozen=True, slots=True)
class StabilityResult:
    """Sub-period LOBO stability, outlier-trade dependence, and long/short asymmetry."""

    n_blocks: int
    positive_blocks: int
    block_returns: tuple[float, ...]
    block_sharpes: tuple[float, ...]
    worst_block_return: float
    best_block_return: float
    lobo_mean_return: float
    lobo_mean_sharpe: float
    total_trades: int
    total_trade_pnl: float
    pnl_without_top_1: float
    pnl_without_top_pct: float
    top_pct: float
    top_pct_pnl_share: float
    outlier_dependent: bool
    long_trades: int
    long_mean_pnl: float
    long_win_rate: float
    short_trades: int
    short_mean_pnl: float
    short_win_rate: float

    def summary(self) -> str:
        pct_lbl = round(self.top_pct * 100.0)
        return _format_kv_table(
            f"Stability & Outlier Report ({self.n_blocks} blocks)",
            (
                ("Positive Blocks", f"{self.positive_blocks}/{self.n_blocks}"),
                (
                    "Worst / Best Block",
                    f"{self.worst_block_return * 100.0:+.2f}% / "
                    f"{self.best_block_return * 100.0:+.2f}%",
                ),
                (
                    "LOBO Mean Ret / SR",
                    f"{self.lobo_mean_return * 100.0:+.2f}% / {self.lobo_mean_sharpe:+.3f}",
                ),
                (
                    "PnL (all / ex-top1)",
                    f"{self.total_trade_pnl:+,.2f} / {self.pnl_without_top_1:+,.2f}",
                ),
                (f"PnL ex-top {pct_lbl}%", f"{self.pnl_without_top_pct:+,.2f}"),
                ("Outlier Dependent", "YES" if self.outlier_dependent else "NO"),
                ("Long (n / WR)", f"{self.long_trades} / {self.long_win_rate * 100.0:.1f}%"),
                ("Short (n / WR)", f"{self.short_trades} / {self.short_win_rate * 100.0:.1f}%"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_blocks": self.n_blocks,
            "positive_blocks": self.positive_blocks,
            "block_returns": list(self.block_returns),
            "block_sharpes": list(self.block_sharpes),
            "worst_block_return": self.worst_block_return,
            "best_block_return": self.best_block_return,
            "lobo_mean_return": self.lobo_mean_return,
            "lobo_mean_sharpe": self.lobo_mean_sharpe,
            "total_trades": self.total_trades,
            "total_trade_pnl": self.total_trade_pnl,
            "pnl_without_top_1": self.pnl_without_top_1,
            "pnl_without_top_pct": self.pnl_without_top_pct,
            "top_pct": self.top_pct,
            "top_pct_pnl_share": self.top_pct_pnl_share,
            "outlier_dependent": self.outlier_dependent,
            "long_trades": self.long_trades,
            "long_mean_pnl": self.long_mean_pnl,
            "long_win_rate": self.long_win_rate,
            "short_trades": self.short_trades,
            "short_mean_pnl": self.short_mean_pnl,
            "short_win_rate": self.short_win_rate,
        }


@dataclass(frozen=True, slots=True)
class PBOResult:
    """CSCV Probability of Backtest Overfitting (Bailey, Borwein, Lopez de Prado, Zhu 2017)."""

    pbo: float
    prob_oos_loss: float
    n_variants: int
    n_partitions: int
    n_combinations: int
    metric: CSCVMetric
    mean_is_score: float
    mean_oos_score: float
    degradation_slope: float
    logits: np.ndarray = field(repr=False)

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PBOResult):
            return NotImplemented
        return (
            self.pbo == other.pbo
            and self.prob_oos_loss == other.prob_oos_loss
            and self.n_variants == other.n_variants
            and self.n_partitions == other.n_partitions
            and self.n_combinations == other.n_combinations
            and self.metric == other.metric
            and self.mean_is_score == other.mean_is_score
            and self.mean_oos_score == other.mean_oos_score
            and self.degradation_slope == other.degradation_slope
            and bool(np.array_equal(self.logits, other.logits, equal_nan=True))
        )

    def summary(self) -> str:
        hdr = f"CSCV / PBO ({self.n_variants} vars, S={self.n_partitions}, C={self.n_combinations})"
        return _format_kv_table(
            hdr,
            (
                ("PBO (P[OOS < med])", f"{self.pbo * 100.0:.2f}%"),
                ("P(OOS Loss)", f"{self.prob_oos_loss * 100.0:.2f}%"),
                (f"Mean IS {self.metric}", f"{self.mean_is_score:+.3f}"),
                (f"Mean OOS {self.metric}", f"{self.mean_oos_score:+.3f}"),
                ("OOS/IS Slope", f"{self.degradation_slope:+.3f}"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        finite = self.logits[np.isfinite(self.logits)]
        if finite.size > 0:
            q10, q50, q90 = (float(v) for v in np.quantile(finite, (0.10, 0.50, 0.90)))
            logits_mean = float(np.mean(finite))
        else:
            q10 = q50 = q90 = logits_mean = 0.0
        return {
            "pbo": self.pbo,
            "prob_oos_loss": self.prob_oos_loss,
            "n_variants": self.n_variants,
            "n_partitions": self.n_partitions,
            "n_combinations": self.n_combinations,
            "metric": self.metric,
            "mean_is_score": self.mean_is_score,
            "mean_oos_score": self.mean_oos_score,
            "degradation_slope": self.degradation_slope,
            "logits_mean": logits_mean,
            "logits_median": q50,
            "logits_q10": q10,
            "logits_q90": q90,
        }


@dataclass(frozen=True, slots=True)
class PlateauResult:
    """Parameter-grid plateau vs. spike check around the winning sweep configuration."""

    metric: str
    best_params: dict[str, Any]
    best_value: float
    neighbor_count: int
    neighbor_mean: float
    neighbor_median: float
    neighbor_min: float
    retention_ratio: float
    positive_neighbor_ratio: float
    is_spike: bool

    def summary(self) -> str:
        return _format_kv_table(
            f"Parameter Plateau Check ({self.metric})",
            (
                ("Best Value", f"{self.best_value:+.4f}"),
                ("1-Step Neighbors", f"{self.neighbor_count}"),
                ("Neighbor Mean / Med", f"{self.neighbor_mean:+.4f} / {self.neighbor_median:+.4f}"),
                ("Neighbor Min", f"{self.neighbor_min:+.4f}"),
                ("Retention Ratio", f"{self.retention_ratio * 100.0:.1f}%"),
                ("Positive Neighbors", f"{self.positive_neighbor_ratio * 100.0:.1f}%"),
                ("Spike Warning", "YES" if self.is_spike else "NO"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "best_params": dict(self.best_params),
            "best_value": self.best_value,
            "neighbor_count": self.neighbor_count,
            "neighbor_mean": self.neighbor_mean,
            "neighbor_median": self.neighbor_median,
            "neighbor_min": self.neighbor_min,
            "retention_ratio": self.retention_ratio,
            "positive_neighbor_ratio": self.positive_neighbor_ratio,
            "is_spike": self.is_spike,
        }


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Bundled single-backtest Layer-1 statistical validation summary."""

    psr: PSRResult
    dsr: DSRResult
    bootstrap: BootstrapResult
    trade_mc: TradeMonteCarloResult
    stability: StabilityResult

    def summary(self) -> str:
        return "\n\n".join(
            (
                self.psr.summary(),
                self.dsr.summary(),
                self.bootstrap.summary(),
                self.trade_mc.summary(),
                self.stability.summary(),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "psr": self.psr.to_dict(),
            "dsr": self.dsr.to_dict(),
            "bootstrap": self.bootstrap.to_dict(),
            "trade_mc": self.trade_mc.to_dict(),
            "stability": self.stability.to_dict(),
        }


def probabilistic_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    periods_per_year: float,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
) -> PSRResult:
    """Compute Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length (MinTRL).

    Uses Pearson kurtosis ``gamma_4 = E[(X - mu)^4] / sigma^4`` so normal returns yield the
    exact Lo (2002) / Mertens (2002) variance factor ``1 + 0.5 * SR^2``.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    conf = _validate_open_unit_float(confidence, "confidence")
    bench_ann = _validate_finite_float(benchmark_sharpe, "benchmark_sharpe")

    r = _clean_returns_1d(returns)
    n = int(r.size)
    if n < 2:
        return PSRResult(
            psr=0.5,
            z_score=0.0,
            sharpe=0.0,
            benchmark_sharpe=bench_ann,
            sr_std=0.0,
            n_obs=n,
            periods_per_year=ppy,
            skewness=0.0,
            kurtosis=3.0,
            excess_kurtosis=0.0,
            min_trl_bars=float("inf"),
            min_trl_years=float("inf"),
            confidence=conf,
        )

    mean_r, std_r, skew, kurt, _, _ = _return_moments(r)
    sqrt_ppy = math.sqrt(ppy)
    sr_bar = (mean_r / std_r) if std_r > 1e-15 else 0.0
    sr_ann = sr_bar * sqrt_ppy
    bench_bar = bench_ann / sqrt_ppy

    var_factor = max(1.0 - skew * sr_bar + 0.25 * (kurt - 1.0) * sr_bar * sr_bar, 1e-12)
    sr_std_bar = math.sqrt(var_factor / float(n - 1))
    sr_std_ann = sr_std_bar * sqrt_ppy
    z_score = (sr_bar - bench_bar) / sr_std_bar
    psr_val = _norm_cdf(z_score)

    if sr_bar > bench_bar:
        z_alpha = _norm_ppf(conf)
        min_trl_bars = (
            1.0 if z_alpha <= 0.0 else 1.0 + var_factor * ((z_alpha / (sr_bar - bench_bar)) ** 2)
        )
        min_trl_years = min_trl_bars / ppy
    else:
        min_trl_bars = float("inf")
        min_trl_years = float("inf")

    return PSRResult(
        psr=psr_val,
        z_score=z_score,
        sharpe=sr_ann,
        benchmark_sharpe=bench_ann,
        sr_std=sr_std_ann,
        n_obs=n,
        periods_per_year=ppy,
        skewness=skew,
        kurtosis=kurt,
        excess_kurtosis=kurt - 3.0,
        min_trl_bars=min_trl_bars,
        min_trl_years=min_trl_years,
        confidence=conf,
    )


def estimate_effective_trials(return_matrix: np.ndarray) -> float:
    """Estimate effective independent trials ``N_eff in [1, N]`` via correlation Frobenius norm."""
    mat = np.asarray(return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] <= 1:
        return float(max(1, mat.shape[1] if mat.ndim == 2 else 1))
    t_len, n_vars = mat.shape
    if t_len < 3:
        return float(n_vars)

    centered = mat - np.mean(mat, axis=0, keepdims=True)
    stds = np.sqrt(np.einsum("ij,ij->j", centered, centered) / float(t_len - 1))
    valid = stds > 1e-15
    n_valid = int(np.sum(valid))
    if n_valid <= 1:
        return 1.0
    if n_valid == n_vars:
        centered /= stds
        normed = centered
    else:
        normed = centered[:, valid] / stds[valid]
    corr = (normed.T @ normed) / float(t_len - 1)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    pos_corr = np.maximum(corr, 0.0)
    frob_sq = float(np.sum(pos_corr * pos_corr))
    if frob_sq <= 1e-12:
        return float(n_valid)
    return float(min(float(n_valid), max(1.0, (float(n_valid) ** 2) / frob_sq)))


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    periods_per_year: float,
    n_trials: int = 1,
    n_effective_trials: float | None = None,
    sr_variance: float | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    confidence: float = 0.95,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio (DSR) adjusting PSR for multiple-testing selection bias.

    Note: ``sr_variance`` and ``trial_sharpes`` are in **annualized** Sharpe ratio units
    (matching ``PSRResult.sharpe`` and ``BacktestResult.metrics["sharpe"]``). ``DSRResult.kurtosis``
    is Pearson kurtosis (3.0 for normal returns) and ``DSRResult.excess_kurtosis = kurtosis - 3.0``.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    conf = _validate_open_unit_float(confidence, "confidence")
    n_raw = _validate_int(n_trials, "n_trials", minimum=1)

    if trial_sharpes is not None and sr_variance is not None:
        raise InvalidExprError("Pass at most one of sr_variance or trial_sharpes, not both.")

    eff_n = (
        float(n_raw)
        if n_effective_trials is None
        else _validate_finite_float(n_effective_trials, "n_effective_trials", ge=1.0)
    )

    r = _clean_returns_1d(returns)
    n_obs = int(r.size)

    if trial_sharpes is not None:
        ts_arr = np.asarray(trial_sharpes, dtype=np.float64).ravel()
        ts_fin = ts_arr[np.isfinite(ts_arr)]
        if n_raw == 1 and ts_fin.size > 1:
            n_raw = int(ts_fin.size)
            if n_effective_trials is None:
                eff_n = float(n_raw)
        sr_var_ann = float(np.var(ts_fin, ddof=1)) if ts_fin.size >= 2 else 0.0
    elif sr_variance is not None:
        sr_var_ann = _validate_finite_float(sr_variance, "sr_variance", ge=0.0)
    else:
        # Under H0: SR=0, Var(SR_bar) = 1 / (T - 1) => Var(SR_ann) = periods_per_year / (T - 1).
        sr_var_ann = ppy / float(max(n_obs - 1, 1)) if eff_n > 1.0 else 0.0

    if eff_n <= 1.0 or sr_var_ann <= 0.0:
        expected_max_sr = 0.0
    else:
        z1 = _norm_ppf(1.0 - 1.0 / eff_n)
        z2 = _norm_ppf(1.0 - 1.0 / (eff_n * math.e))
        expected_max_sr = max(
            0.0,
            math.sqrt(sr_var_ann) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2),
        )

    psr_res = probabilistic_sharpe_ratio(
        r,
        periods_per_year=ppy,
        benchmark_sharpe=expected_max_sr,
        confidence=conf,
    )
    return DSRResult(
        dsr=psr_res.psr,
        z_score=psr_res.z_score,
        sharpe=psr_res.sharpe,
        expected_max_sharpe=expected_max_sr,
        n_trials=n_raw,
        n_effective_trials=eff_n,
        sr_variance=sr_var_ann,
        n_obs=psr_res.n_obs,
        periods_per_year=ppy,
        skewness=psr_res.skewness,
        kurtosis=psr_res.kurtosis,
        excess_kurtosis=psr_res.excess_kurtosis,
        min_trl_bars=psr_res.min_trl_bars,
        min_trl_years=psr_res.min_trl_years,
        confidence=conf,
    )


def _compute_path_stats_precomp(
    samples_2d: np.ndarray,
    log1p_r_2d: np.ndarray,
    log1p_kf_2d: np.ndarray,
    *,
    sqrt_ppy: float,
    years: float,
    kelly_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Sharpe, total return, CAGR, log-space MaxDD, and Carver GM bps per row."""
    mean_r = np.mean(samples_2d, axis=1)
    std_r = np.std(samples_2d, axis=1, ddof=1)
    safe_std = np.where(std_r > 1e-15, std_r, 1.0)
    sharpes = np.where(std_r > 1e-15, (mean_r / safe_std) * sqrt_ppy, 0.0)

    log_eq = np.cumsum(log1p_r_2d, axis=1)
    last_log = log_eq[:, -1]
    total_rets = np.expm1(np.clip(last_log, -700.0, 700.0))
    cagrs = (
        np.expm1(np.clip(last_log / years, -700.0, 700.0))
        if years > 0.0
        else np.zeros_like(total_rets)
    )

    np.clip(log_eq, -700.0, 700.0, out=log_eq)
    log_peaks = np.maximum.accumulate(np.maximum(log_eq, 0.0), axis=1)
    log_eq -= log_peaks
    max_dds = np.maximum(-np.expm1(np.min(log_eq, axis=1)), 0.0)

    gm_bps = (np.expm1(np.mean(log1p_kf_2d, axis=1)) / kelly_frac) * 1e4
    return sharpes, total_rets, cagrs, max_dds, gm_bps


def _sample_bootstrap_indices(
    rng: np.random.Generator,
    *,
    batch: int,
    n: int,
    eff_block: int,
    method: BootstrapMethod,
    arange_n: np.ndarray,
    offsets: np.ndarray,
    n_blocks: int,
    jump_prob: float,
    idx_dtype: type[np.int32] | type[np.int64],
) -> np.ndarray:
    if method == "circular":
        starts = rng.integers(0, n, size=(batch, n_blocks), dtype=idx_dtype)
        idx = (starts[:, :, None] + offsets[None, None, :]) % n
        return idx.reshape(batch, n_blocks * eff_block)[:, :n]
    jumps = rng.random((batch, n)) < jump_prob
    jumps[:, 0] = True
    starts = rng.integers(0, n, size=(batch, n), dtype=idx_dtype)
    run_start = np.maximum.accumulate(np.where(jumps, arange_n[None, :], 0), axis=1)
    row_ids = np.arange(batch, dtype=idx_dtype)[:, None]
    return (starts[row_ids, run_start] + (arange_n[None, :] - run_start)) % n


def block_bootstrap(
    returns: Sequence[float] | np.ndarray,
    *,
    periods_per_year: float,
    n_boot: int = 1000,
    block_len: int | None = None,
    method: BootstrapMethod = "stationary",
    confidence: float = 0.95,
    kelly_frac: float = 0.5,
    seed: SeedInput = 42,
) -> BootstrapResult:
    """Run Politis-Romano stationary or circular block bootstrap over period returns.

    Preserves autocorrelation and volatility clustering while reporting Sharpe/CAGR/MaxDD
    confidence intervals alongside Carver left-tail diagnostics.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    nb = _validate_int(n_boot, "n_boot", minimum=1)
    conf = _validate_open_unit_float(confidence, "confidence")
    kf = _validate_finite_float(kelly_frac, "kelly_frac", ge=0.05, le=2.0)
    if method not in ("stationary", "circular"):
        raise InvalidExprError(f"method must be 'stationary' or 'circular', got {method!r}.")

    r = _clean_returns_1d(returns)
    n = int(r.size)
    if block_len is not None:
        eff_block = min(_validate_int(block_len, "block_len", minimum=1), max(1, n))
    else:
        eff_block = min(max(1, n), max(4, round(n ** (1.0 / 3.0)))) if n > 0 else 1

    _, _, skew, _, lower_tail_ratio, tail_ratio = _return_moments(r)
    sqrt_ppy = math.sqrt(ppy)
    years = float(n) / ppy if n > 0 else 0.0

    if n < 2:
        obs_gm = (
            float((math.expm1(math.log1p(max(-0.95, min(5.0, float(r[0]) * kf)))) / kf) * 1e4)
            if n == 1
            else 0.0
        )
        return BootstrapResult(
            method=method,
            n_boot=0,
            n_obs=n,
            block_len=eff_block,
            confidence=conf,
            observed_sharpe=0.0,
            sharpe_median=0.0,
            sharpe_ci=(0.0, 0.0),
            sharpe_p_positive=0.0,
            observed_cagr=0.0,
            cagr_median=0.0,
            cagr_ci=(0.0, 0.0),
            total_return_ci=(0.0, 0.0),
            observed_max_drawdown=0.0,
            max_drawdown_median=0.0,
            max_drawdown_ci=(0.0, 0.0),
            max_drawdown_q90=0.0,
            max_drawdown_q95=0.0,
            kelly_frac=kf,
            geometric_mean_bps=obs_gm,
            boot_gm_q10_bps=obs_gm,
            boot_gm_q25_bps=obs_gm,
            return_skew=skew,
            lower_tail_ratio=lower_tail_ratio,
            tail_ratio=tail_ratio,
            left_tail_ok=obs_gm >= 0.0,
        )

    log1p_r = np.log1p(np.clip(r, -0.999999, None))
    log1p_kf = np.log1p(np.clip(r * kf, -0.95, 5.0))

    obs_sr_arr, _, obs_cagr_arr, obs_dd_arr, obs_gm_arr = _compute_path_stats_precomp(
        r[None, :],
        log1p_r[None, :],
        log1p_kf[None, :],
        sqrt_ppy=sqrt_ppy,
        years=years,
        kelly_frac=kf,
    )
    obs_sr = float(obs_sr_arr[0])
    obs_cagr = float(obs_cagr_arr[0])
    obs_dd = float(obs_dd_arr[0])
    obs_gm = float(obs_gm_arr[0])

    rng = _resolve_rng(seed)
    boot_sr = np.empty(nb, dtype=np.float64)
    boot_ret = np.empty(nb, dtype=np.float64)
    boot_cagr = np.empty(nb, dtype=np.float64)
    boot_dd = np.empty(nb, dtype=np.float64)
    boot_gm = np.empty(nb, dtype=np.float64)

    idx_dtype: type[np.int32] | type[np.int64] = np.int32 if n < (1 << 31) else np.int64
    arange_n = np.arange(n, dtype=idx_dtype)
    n_blocks = (n + eff_block - 1) // eff_block
    offsets = np.arange(eff_block, dtype=idx_dtype)
    jump_prob = 1.0 / float(eff_block)
    chunk_size = max(1, min(_BOOT_CHUNK_SIZE, nb, 1_000_000 // max(n, 1)))

    for start_b in range(0, nb, chunk_size):
        batch = min(chunk_size, nb - start_b)
        boot_idx = _sample_bootstrap_indices(
            rng,
            batch=batch,
            n=n,
            eff_block=eff_block,
            method=method,
            arange_n=arange_n,
            offsets=offsets,
            n_blocks=n_blocks,
            jump_prob=jump_prob,
            idx_dtype=idx_dtype,
        )
        s_sr, s_ret, s_cagr, s_dd, s_gm = _compute_path_stats_precomp(
            r[boot_idx],
            log1p_r[boot_idx],
            log1p_kf[boot_idx],
            sqrt_ppy=sqrt_ppy,
            years=years,
            kelly_frac=kf,
        )
        end_b = start_b + batch
        boot_sr[start_b:end_b] = s_sr
        boot_ret[start_b:end_b] = s_ret
        boot_cagr[start_b:end_b] = s_cagr
        boot_dd[start_b:end_b] = s_dd
        boot_gm[start_b:end_b] = s_gm

    alpha = 0.5 * (1.0 - conf)
    lo_q = alpha
    hi_q = 1.0 - alpha

    q10_gm = float(np.quantile(boot_gm, 0.10))
    q25_gm = float(np.quantile(boot_gm, 0.25))
    left_tail_ok = not (skew < -1.5 and lower_tail_ratio > 1.5 and q10_gm < 0.0)

    return BootstrapResult(
        method=method,
        n_boot=nb,
        n_obs=n,
        block_len=eff_block,
        confidence=conf,
        observed_sharpe=obs_sr,
        sharpe_median=float(np.quantile(boot_sr, 0.50)),
        sharpe_ci=(float(np.quantile(boot_sr, lo_q)), float(np.quantile(boot_sr, hi_q))),
        sharpe_p_positive=float(np.mean(boot_sr > 0.0)),
        observed_cagr=obs_cagr,
        cagr_median=float(np.quantile(boot_cagr, 0.50)),
        cagr_ci=(float(np.quantile(boot_cagr, lo_q)), float(np.quantile(boot_cagr, hi_q))),
        total_return_ci=(float(np.quantile(boot_ret, lo_q)), float(np.quantile(boot_ret, hi_q))),
        observed_max_drawdown=obs_dd,
        max_drawdown_median=float(np.quantile(boot_dd, 0.50)),
        max_drawdown_ci=(float(np.quantile(boot_dd, lo_q)), float(np.quantile(boot_dd, hi_q))),
        max_drawdown_q90=float(np.quantile(boot_dd, 0.90)),
        max_drawdown_q95=float(np.quantile(boot_dd, 0.95)),
        kelly_frac=kf,
        geometric_mean_bps=obs_gm,
        boot_gm_q10_bps=q10_gm,
        boot_gm_q25_bps=q25_gm,
        return_skew=skew,
        lower_tail_ratio=lower_tail_ratio,
        tail_ratio=tail_ratio,
        left_tail_ok=left_tail_ok,
    )


def _equity_max_dd_1d(pnls: np.ndarray, initial_capital: float) -> float:
    eq = initial_capital + np.cumsum(pnls)
    peaks = np.maximum.accumulate(np.maximum(eq, initial_capital))
    return float(max(0.0, 1.0 - float(np.min(eq / peaks))))


def trade_monte_carlo(
    trade_pnls: Sequence[float] | np.ndarray,
    *,
    initial_capital: float = 100_000.0,
    n_sims: int = 1000,
    ruin_drawdown: float = 0.25,
    seed: SeedInput = 42,
) -> TradeMonteCarloResult:
    """Shuffle realized closed-trade PnLs to estimate worst-case drawdown and risk of ruin."""
    cap = _validate_finite_float(initial_capital, "initial_capital", gt=0.0)
    ns = _validate_int(n_sims, "n_sims", minimum=1)
    ruin = _validate_open_unit_float(ruin_drawdown, "ruin_drawdown")

    pnls = _clean_returns_1d(trade_pnls)
    n_trades = int(pnls.size)
    if n_trades == 0:
        return TradeMonteCarloResult(
            n_trades=0,
            n_sims=0,
            initial_capital=cap,
            ruin_drawdown=ruin,
            observed_max_drawdown=0.0,
            max_drawdown_median=0.0,
            max_drawdown_q90=0.0,
            max_drawdown_q95=0.0,
            max_drawdown_q99=0.0,
            risk_of_ruin=0.0,
        )

    obs_dd = _equity_max_dd_1d(pnls, cap)
    rng = _resolve_rng(seed)
    sim_dds = np.empty(ns, dtype=np.float64)

    chunk = max(1, min(_BOOT_CHUNK_SIZE, ns, 1_000_000 // max(n_trades, 1)))
    buf = np.empty((chunk, n_trades), dtype=np.float64)
    peaks = np.empty((chunk, n_trades), dtype=np.float64)

    for start_s in range(0, ns, chunk):
        batch = min(chunk, ns - start_s)
        b = buf[:batch]
        p = peaks[:batch]
        b[:] = pnls
        rng.permuted(b, axis=1, out=b)
        np.cumsum(b, axis=1, out=b)
        b += cap
        np.maximum(b, cap, out=p)
        np.maximum.accumulate(p, axis=1, out=p)
        b /= p
        sim_dds[start_s : start_s + batch] = np.maximum(1.0 - np.min(b, axis=1), 0.0)

    return TradeMonteCarloResult(
        n_trades=n_trades,
        n_sims=ns,
        initial_capital=cap,
        ruin_drawdown=ruin,
        observed_max_drawdown=obs_dd,
        max_drawdown_median=float(np.quantile(sim_dds, 0.50)),
        max_drawdown_q90=float(np.quantile(sim_dds, 0.90)),
        max_drawdown_q95=float(np.quantile(sim_dds, 0.95)),
        max_drawdown_q99=float(np.quantile(sim_dds, 0.99)),
        risk_of_ruin=float(np.mean(sim_dds >= ruin)),
    )


def _compute_subperiod_stability(
    r: np.ndarray,
    *,
    n_blocks: int,
    sqrt_ppy: float,
) -> tuple[list[float], list[float], int, float, float, float, float]:
    eff_blocks = min(n_blocks, int(r.size)) if r.size > 0 else 0
    blk_rets: list[float] = []
    blk_srs: list[float] = []
    if eff_blocks > 0:
        for chunk in np.array_split(r, eff_blocks):
            if chunk.size == 0:
                continue
            clipped = np.clip(chunk, -0.999999, None)
            blk_rets.append(float(np.expm1(np.sum(np.log1p(clipped)))))
            if chunk.size >= 2 and (sd := float(np.std(chunk, ddof=1))) > 1e-15:
                blk_srs.append((float(np.mean(chunk)) / sd) * sqrt_ppy)
            else:
                blk_srs.append(0.0)

    pos_blocks = sum(1 for x in blk_rets if x > 0.0)
    worst_blk = min(blk_rets) if blk_rets else 0.0
    best_blk = max(blk_rets) if blk_rets else 0.0

    if len(blk_rets) > 1:
        lobo_r = list(blk_rets)
        lobo_r.remove(best_blk)
        lobo_mean_ret = float(np.mean(lobo_r))
        lobo_s = list(blk_srs)
        lobo_s.remove(max(lobo_s))
        lobo_mean_sr = float(np.mean(lobo_s))
    else:
        lobo_mean_ret = blk_rets[0] if blk_rets else 0.0
        lobo_mean_sr = blk_srs[0] if blk_srs else 0.0
    return blk_rets, blk_srs, pos_blocks, worst_blk, best_blk, lobo_mean_ret, lobo_mean_sr


def _compute_trade_outlier_stats(
    pnls: np.ndarray,
    *,
    top_pct: float,
) -> tuple[int, float, float, float, float, bool]:
    total_trades = int(pnls.size)
    if total_trades == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, False
    total_pnl = float(np.sum(pnls))
    sorted_desc = np.sort(pnls)[::-1]
    k_top = max(1, math.ceil(top_pct * float(total_trades)))
    top_1_sum = float(sorted_desc[0])
    top_k_sum = float(np.sum(sorted_desc[:k_top]))
    pnl_ex_1 = total_pnl - top_1_sum
    pnl_ex_k = total_pnl - top_k_sum
    top_share = (top_k_sum / total_pnl) if total_pnl > 1e-12 else 0.0
    outlier_dep = total_pnl > 0.0 and pnl_ex_k <= 0.0
    return total_trades, total_pnl, pnl_ex_1, pnl_ex_k, top_share, outlier_dep


def _compute_side_stats(
    trade_pnls: Sequence[float] | np.ndarray | None,
    trade_sides: Sequence[str] | None,
) -> tuple[int, float, float, int, float, float]:
    long_pnls: list[float] = []
    short_pnls: list[float] = []
    if trade_pnls is not None and trade_sides is not None:
        raw_pnls = np.asarray(trade_pnls, dtype=np.float64).ravel()
        for p_val, side in zip(raw_pnls, trade_sides, strict=False):
            if not math.isfinite(float(p_val)):
                continue
            s_norm = str(side).upper()
            if s_norm in ("BUY", "LONG", "1"):
                long_pnls.append(float(p_val))
            elif s_norm in ("SELL", "SHORT", "-1"):
                short_pnls.append(float(p_val))

    long_mean = float(np.mean(long_pnls)) if long_pnls else 0.0
    long_wr = sum(1 for x in long_pnls if x > 0.0) / float(len(long_pnls)) if long_pnls else 0.0
    short_mean = float(np.mean(short_pnls)) if short_pnls else 0.0
    short_wr = sum(1 for x in short_pnls if x > 0.0) / float(len(short_pnls)) if short_pnls else 0.0
    return len(long_pnls), long_mean, long_wr, len(short_pnls), short_mean, short_wr


def stability_report(
    returns: Sequence[float] | np.ndarray,
    *,
    periods_per_year: float,
    trade_pnls: Sequence[float] | np.ndarray | None = None,
    trade_sides: Sequence[str] | None = None,
    n_blocks: int = 6,
    top_pct: float = 0.05,
) -> StabilityResult:
    """Evaluate sub-period LOBO consistency, outlier-trade reliance, and L/S asymmetry."""
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    nb = _validate_int(n_blocks, "n_blocks", minimum=1)
    tp = _validate_open_unit_float(top_pct, "top_pct")

    r = _clean_returns_1d(returns)
    (
        blk_rets,
        blk_srs,
        pos_blocks,
        worst_blk,
        best_blk,
        lobo_mean_ret,
        lobo_mean_sr,
    ) = _compute_subperiod_stability(r, n_blocks=nb, sqrt_ppy=math.sqrt(ppy))

    pnls = (
        _clean_returns_1d(trade_pnls) if trade_pnls is not None else np.empty(0, dtype=np.float64)
    )
    total_trades, total_pnl, pnl_ex_1, pnl_ex_k, top_share, outlier_dep = (
        _compute_trade_outlier_stats(pnls, top_pct=tp)
    )
    long_n, long_mean, long_wr, short_n, short_mean, short_wr = _compute_side_stats(
        trade_pnls, trade_sides
    )

    return StabilityResult(
        n_blocks=len(blk_rets),
        positive_blocks=pos_blocks,
        block_returns=tuple(blk_rets),
        block_sharpes=tuple(blk_srs),
        worst_block_return=worst_blk,
        best_block_return=best_blk,
        lobo_mean_return=lobo_mean_ret,
        lobo_mean_sharpe=lobo_mean_sr,
        total_trades=total_trades,
        total_trade_pnl=total_pnl,
        pnl_without_top_1=pnl_ex_1,
        pnl_without_top_pct=pnl_ex_k,
        top_pct=tp,
        top_pct_pnl_share=top_share,
        outlier_dependent=outlier_dep,
        long_trades=long_n,
        long_mean_pnl=long_mean,
        long_win_rate=long_wr,
        short_trades=short_n,
        short_mean_pnl=short_mean,
        short_win_rate=short_wr,
    )


def _score_cscv_sharpe(
    sum_d: np.ndarray,
    sum_d2: np.ndarray,
    count: np.ndarray,
    *,
    col_mean: np.ndarray,
    sqrt_ppy: float,
) -> np.ndarray:
    safe_cnt = np.where(count >= 2.0, count, 2.0)
    mean_r = col_mean + (sum_d / safe_cnt)
    raw_var = (sum_d2 - (sum_d * sum_d) / safe_cnt) / (safe_cnt - 1.0)
    # Guard against float64 cancellation noise when all returns in the subset are identical.
    noise_floor = 1e-13 * (sum_d2 / safe_cnt)
    var_r = np.where((count >= 2.0) & (raw_var > noise_floor), raw_var, 0.0)
    std_r = np.sqrt(var_r)
    return np.where(std_r > 1e-15, (mean_r / np.where(std_r > 1e-15, std_r, 1.0)) * sqrt_ppy, 0.0)


def _score_cscv_direction(
    is_scores: np.ndarray,
    oos_scores: np.ndarray,
    *,
    rows: np.ndarray,
    n_vars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    best_n = np.argmax(is_scores, axis=1)
    best_is = is_scores[rows, best_n]
    best_oos = oos_scores[rows, best_n]
    # Mid-rank in [1, N] divided by (N + 1) keeps omega strictly in (0, 1).
    less = np.sum(oos_scores < best_oos[:, None], axis=1)
    equal = np.sum(oos_scores == best_oos[:, None], axis=1)
    rank = less.astype(np.float64) + 0.5 * (equal.astype(np.float64) + 1.0)
    omega = np.clip(rank / float(n_vars + 1), 1e-12, 1.0 - 1e-12)
    return best_is, best_oos, np.log(omega / (1.0 - omega))


def _build_cscv_combinations(
    s_eff: int,
    *,
    max_c: int,
    seed: SeedInput,
) -> tuple[np.ndarray, bool, int]:
    """Return ``(combos_arr, use_complement_symmetry, total_evaluated_combos)``."""
    half = s_eff // 2
    total_combos = math.comb(s_eff, half)
    if total_combos <= max_c:
        # First half of lexicographical combinations contains block 0; their complements form
        # the exact disjoint second half, letting each BLAS pass score both IS->OOS & OOS->IS.
        half_combos = total_combos // 2
        combos = list(itertools.islice(itertools.combinations(range(s_eff), half), half_combos))
        return np.asarray(combos, dtype=np.intp), True, total_combos

    rng = _resolve_rng(seed)
    seen: set[tuple[int, ...]] = set()
    combos = []
    while len(combos) < max_c:
        picked = tuple(sorted(int(x) for x in rng.choice(s_eff, size=half, replace=False)))
        if picked not in seen:
            seen.add(picked)
            combos.append(picked)
    return np.asarray(combos, dtype=np.intp), False, max_c


def cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    periods_per_year: float,
    n_partitions: int = 16,
    metric: CSCVMetric = "sharpe",
    max_combinations: int = 13_000,
    seed: SeedInput = 42,
) -> PBOResult:
    """Compute CSCV Probability of Backtest Overfitting over a ``(T, N)`` variant return matrix.

    Uses exact per-partition sufficient statistics (mean-centered to avoid catastrophic
    cancellation), BLAS indicator GEMM aggregation, and complement symmetry so evaluating all
    ``C(16, 8) = 12,870`` splits runs in milliseconds.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    s_req = _validate_int(n_partitions, "n_partitions", minimum=4)
    if s_req % 2 != 0:
        raise InvalidExprError(f"n_partitions must be an even integer >= 4, got {n_partitions!r}.")
    max_c = _validate_int(max_combinations, "max_combinations", minimum=1)
    if metric not in ("sharpe", "total_return"):
        raise InvalidExprError(f"metric must be 'sharpe' or 'total_return', got {metric!r}.")

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise InvalidExprError(f"returns_matrix must be 2D (T, N), got shape {mat.shape}.")
    t_len, n_vars = mat.shape
    if n_vars < 2:
        raise InvalidExprError(f"CSCV/PBO requires at least 2 variants, got {n_vars}.")

    # Ensure >= 2 obs per partition; shrink S to largest valid even integer >= 4.
    s_eff = min(s_req, (t_len // 2) - ((t_len // 2) % 2))
    if s_eff < 4:
        raise InvalidExprError(
            f"CSCV/PBO requires at least 8 observations (got {t_len}) to form >= 4 partitions."
        )

    clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    split_blocks = np.array_split(clean, s_eff, axis=0)
    blk_counts_f = np.asarray([b.shape[0] for b in split_blocks], dtype=np.float64)
    tot_count = float(t_len)
    sqrt_ppy = math.sqrt(ppy)

    col_mean = np.empty(0, dtype=np.float64)
    blk_sum_d = np.empty((0, 0), dtype=np.float64)
    blk_sum_d2 = np.empty((0, 0), dtype=np.float64)
    blk_sum_log1p = np.empty((0, 0), dtype=np.float64)
    tot_sum_d = np.empty(0, dtype=np.float64)
    tot_sum_d2 = np.empty(0, dtype=np.float64)
    tot_sum_log1p = np.empty(0, dtype=np.float64)

    if metric == "sharpe":
        col_mean = np.mean(clean, axis=0)
        blk_sum_d = np.empty((s_eff, n_vars), dtype=np.float64)
        blk_sum_d2 = np.empty((s_eff, n_vars), dtype=np.float64)
        for b_idx, blk in enumerate(split_blocks):
            centered = blk - col_mean
            blk_sum_d[b_idx] = np.sum(centered, axis=0)
            blk_sum_d2[b_idx] = np.sum(centered * centered, axis=0)
        tot_sum_d = np.sum(blk_sum_d, axis=0)
        tot_sum_d2 = np.sum(blk_sum_d2, axis=0)
    else:
        blk_sum_log1p = np.empty((s_eff, n_vars), dtype=np.float64)
        for b_idx, blk in enumerate(split_blocks):
            blk_sum_log1p[b_idx] = np.sum(np.log1p(np.clip(blk, -0.999999, None)), axis=0)
        tot_sum_log1p = np.sum(blk_sum_log1p, axis=0)

    combos_arr, use_symmetry, n_combos = _build_cscv_combinations(s_eff, max_c=max_c, seed=seed)
    n_iter = int(combos_arr.shape[0])

    logits = np.empty(n_combos, dtype=np.float64)
    is_best_scores = np.empty(n_combos, dtype=np.float64)
    oos_best_scores = np.empty(n_combos, dtype=np.float64)

    chunk_size = min(_CSCV_CHUNK_SIZE, max(1, n_iter))
    ind_buf = np.zeros((chunk_size, s_eff), dtype=np.float64)
    col_mean_2d = col_mean[None, :] if metric == "sharpe" else np.empty((1, 0), dtype=np.float64)

    for start_c in range(0, n_iter, chunk_size):
        end_c = min(n_iter, start_c + chunk_size)
        batch = end_c - start_c
        idx_b = combos_arr[start_c:end_c]
        rows = np.arange(batch, dtype=np.intp)

        ind_b = ind_buf[:batch]
        ind_b.fill(0.0)
        ind_b[rows[:, None], idx_b] = 1.0

        if metric == "sharpe":
            is_sum_d = ind_b @ blk_sum_d
            is_sum_d2 = ind_b @ blk_sum_d2
            is_cnt = (ind_b @ blk_counts_f)[:, None]
            is_scores = _score_cscv_sharpe(
                is_sum_d, is_sum_d2, is_cnt, col_mean=col_mean_2d, sqrt_ppy=sqrt_ppy
            )
            oos_scores = _score_cscv_sharpe(
                tot_sum_d[None, :] - is_sum_d,
                tot_sum_d2[None, :] - is_sum_d2,
                tot_count - is_cnt,
                col_mean=col_mean_2d,
                sqrt_ppy=sqrt_ppy,
            )
        else:
            is_sum_log = ind_b @ blk_sum_log1p
            is_scores = np.expm1(np.clip(is_sum_log, -700.0, 700.0))
            oos_scores = np.expm1(np.clip(tot_sum_log1p[None, :] - is_sum_log, -700.0, 700.0))

        b_is, b_oos, b_logits = _score_cscv_direction(
            is_scores, oos_scores, rows=rows, n_vars=n_vars
        )
        is_best_scores[start_c:end_c] = b_is
        oos_best_scores[start_c:end_c] = b_oos
        logits[start_c:end_c] = b_logits

        if use_symmetry:
            m_start = n_iter + start_c
            m_end = n_iter + end_c
            m_is, m_oos, m_logits = _score_cscv_direction(
                oos_scores, is_scores, rows=rows, n_vars=n_vars
            )
            is_best_scores[m_start:m_end] = m_is
            oos_best_scores[m_start:m_end] = m_oos
            logits[m_start:m_end] = m_logits

    pbo_val = 0.5 * (float(np.mean(logits < 0.0)) + float(np.mean(logits <= 0.0)))
    prob_loss = float(np.mean(oos_best_scores < 0.0))
    mean_is = float(np.mean(is_best_scores))
    mean_oos = float(np.mean(oos_best_scores))

    is_centered = is_best_scores - mean_is
    denom = float(np.dot(is_centered, is_centered))
    slope = float(np.dot(is_centered, oos_best_scores - mean_oos) / denom) if denom > 1e-15 else 0.0

    return PBOResult(
        pbo=pbo_val,
        prob_oos_loss=prob_loss,
        n_variants=n_vars,
        n_partitions=s_eff,
        n_combinations=n_combos,
        metric=metric,
        mean_is_score=mean_is,
        mean_oos_score=mean_oos,
        degradation_slope=slope,
        logits=logits,
    )


def _param_sort_key(val: object) -> tuple[int, Any]:
    if val is None:
        return (-1, 0)
    if isinstance(val, bool):
        return (0, int(val))
    if isinstance(val, int | float):
        return (1, float(val))
    return (2, str(val))


def _axis_key(val: object) -> tuple[bool, object]:
    """Tag booleans separately from integers so ``True != 1`` and validate hashability."""
    key = (isinstance(val, bool), val)
    try:
        hash(key)
    except TypeError as exc:
        raise InvalidExprError(
            f"Parameter value {val!r} is unhashable and cannot be indexed in parameter_plateau()."
        ) from exc
    return key


def parameter_plateau(
    param_rows: Sequence[Mapping[str, Any]],
    scores: Sequence[float],
    *,
    metric: str = "sharpe",
    maximize: bool | None = None,
) -> PlateauResult:
    """Measure 1-step grid-neighbor stability around the best parameter combination."""
    if not param_rows or len(param_rows) != len(scores):
        raise InvalidExprError("param_rows and scores must be non-empty sequences of equal length.")

    should_max = _should_maximize(metric, maximize)
    score_vals = [float(s) for s in scores]
    best_idx = _best_score_index(score_vals, should_maximize=should_max)
    best_params = dict(param_rows[best_idx])
    best_val = score_vals[best_idx]

    keys = sorted({k for row in param_rows for k in row})
    axis_maps: dict[str, dict[tuple[bool, object], int]] = {}
    for k in keys:
        uniq = sorted(
            {_axis_key(row.get(k)) for row in param_rows},
            key=lambda kv: _param_sort_key(kv[1]),
        )
        if len(uniq) > 1:
            axis_maps[k] = {ak: idx for idx, ak in enumerate(uniq)}

    best_coords = {k: m[_axis_key(best_params.get(k))] for k, m in axis_maps.items()}
    neighbor_scores: list[float] = []
    for i, row in enumerate(param_rows):
        if i == best_idx:
            continue
        dist = sum(abs(m[_axis_key(row.get(k))] - best_coords[k]) for k, m in axis_maps.items())
        if dist == 1 and math.isfinite(score_vals[i]):
            neighbor_scores.append(score_vals[i])

    if neighbor_scores:
        n_arr = np.asarray(neighbor_scores, dtype=np.float64)
        n_mean = float(np.mean(n_arr))
        n_med = float(np.median(n_arr))
        n_min = float(np.min(n_arr))
        pos_ratio = float(np.mean(n_arr > 0.0))
        if not math.isfinite(best_val):
            retention = 0.0
            is_spike = False
        elif should_max:
            retention = (n_mean / best_val) if best_val > 1e-12 else 0.0
            is_spike = best_val > 0.0 and retention < 0.5
        elif best_val < -1e-12:
            # Minimizing negative scores is symmetric to maximizing (-score).
            retention = n_mean / best_val
            is_spike = retention < 0.5
        else:
            retention = (best_val / n_mean) if n_mean > 1e-12 else 1.0
            is_spike = retention < 0.5
    else:
        n_mean = best_val
        n_med = best_val
        n_min = best_val
        pos_ratio = 1.0 if best_val > 0.0 else 0.0
        retention = 1.0
        is_spike = False

    return PlateauResult(
        metric=metric,
        best_params=best_params,
        best_value=best_val,
        neighbor_count=len(neighbor_scores),
        neighbor_mean=n_mean,
        neighbor_median=n_med,
        neighbor_min=n_min,
        retention_ratio=retention,
        positive_neighbor_ratio=pos_ratio,
        is_spike=is_spike,
    )


__all__ = [
    "BootstrapMethod",
    "BootstrapResult",
    "CSCVMetric",
    "DSRResult",
    "PBOResult",
    "PSRResult",
    "PlateauResult",
    "SeedInput",
    "StabilityResult",
    "TradeMonteCarloResult",
    "ValidationReport",
    "block_bootstrap",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "estimate_effective_trials",
    "parameter_plateau",
    "probabilistic_sharpe_ratio",
    "stability_report",
    "trade_monte_carlo",
]
