"""Pure statistical validation math (PSR, DSR, MinTRL, Bootstrap, Trade MC, Stability, PBO, RAS)."""

import itertools
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields
from statistics import NormalDist
from typing import Any, Final, Literal

import numpy as np

from naughty.expr import InvalidExprError

type BootstrapMethod = Literal["stationary", "circular"]
type CSCVMetric = Literal["sharpe", "total_return"]
type RademacherMetric = Literal["sharpe", "mean_return"]
type RademacherUnits = Literal["annualized_sharpe", "return_per_bar"]
type SeedInput = int | np.random.Generator | None

_SQRT2: Final[float] = math.sqrt(2.0)
_STD_NORMAL: Final[NormalDist] = NormalDist(0.0, 1.0)
_BOOT_CHUNK_SIZE: Final[int] = 256
_CSCV_CHUNK_SIZE: Final[int] = 2048
_RAD_CHUNK_SIZE: Final[int] = 2048
_DUP_CORR_TOL: Final[float] = 1.0 - 1e-9
_MINIMIZED_METRICS: Final[frozenset[str]] = frozenset({"max_drawdown", "max_drawdown_pct"})


_GL32_UNIT_PAIRS: Final[tuple[tuple[float, float], ...]] = tuple(
    (0.5 * (float(u) + 1.0), 0.5 * float(w))
    for u, w in zip(*np.polynomial.legendre.leggauss(32), strict=True)
)


def _expected_max_std_normal(eff_n: float) -> float:
    """Return exact ``E[max_{1<=i<=nu} Z_i]`` for i.i.d. ``Z_i ~ N(0, 1)`` and real ``nu >= 1``.

    Integrates ``1 - Phi(z)^nu - Phi(-z)^nu`` on ``[0, inf)`` via 32-point Gauss-Legendre
    quadrature, avoiding the small-``nu`` negative collapse of asymptotic Gumbel approximations.
    """
    if eff_n <= 1.0:
        return 0.0
    z_max = math.sqrt(2.0 * math.log(eff_n)) + 8.5
    total = 0.0
    for u, w in _GL32_UNIT_PAIRS:
        z = z_max * u
        q = 0.5 * math.erfc(z / _SQRT2)
        if q > 0.0:
            total += w * (-math.expm1(eff_n * math.log1p(-q)) - (q**eff_n))
    return max(0.0, z_max * total)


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
    if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(float(val)):
        raise InvalidExprError(f"{name} must be a finite float, got {val!r}.")
    fval = float(val)
    for sym, bound, ok in (
        (">", gt, gt is None or fval > gt),
        (">=", ge, ge is None or fval >= ge),
        ("<", lt, lt is None or fval < lt),
        ("<=", le, le is None or fval <= le),
    ):
        if not ok:
            raise InvalidExprError(f"{name} must be a finite float {sym} {bound}, got {val!r}.")
    return fval


def _validate_open_unit_float(val: object, name: str) -> float:
    return _validate_finite_float(val, name, gt=0.0, lt=1.0)


def _validate_max_workers(max_workers: object) -> int | None:
    return None if max_workers is None else _validate_int(max_workers, "max_workers", minimum=1)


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
    picker = max if should_maximize else min
    return picker(
        range(len(scores)),
        key=lambda i: _rank_score(scores[i], should_maximize=should_maximize),
    )


def _to_json_value(val: object) -> Any:
    if val is None or isinstance(val, bool | int | str):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    to_dict = getattr(val, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if isinstance(val, Mapping):
        return {k: _to_json_value(v) for k, v in val.items()}
    if isinstance(val, tuple | list):
        return [_to_json_value(v) for v in val]
    return val


def _dataclass_to_dict(
    obj: Any,
    *,
    exclude: Collection[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        f.name: _to_json_value(getattr(obj, f.name))
        for f in fields(obj)
        if not f.name.startswith("_") and f.name not in exclude
    }
    if extra:
        out.update({k: _to_json_value(v) for k, v in extra.items()})
    return out


def _deep_equal(left: object, right: object) -> bool:
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)):
            return False
        eq_nan = np.issubdtype(left.dtype, np.floating) and np.issubdtype(right.dtype, np.floating)
        return bool(np.array_equal(left, right, equal_nan=eq_nan))
    if isinstance(left, float) and isinstance(right, float):
        return (math.isnan(left) and math.isnan(right)) or left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return len(left) == len(right) and all(
            k in right and _deep_equal(v, right[k]) for k, v in left.items()
        )
    if (
        isinstance(left, list | tuple)
        and isinstance(right, list | tuple)
        and type(left) is type(right)
    ):
        return len(left) == len(right) and all(
            _deep_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _array_safe_eq(left: Any, right: Any, *, exclude: Collection[str] = ()) -> bool:
    return all(
        _deep_equal(getattr(left, f.name), getattr(right, f.name))
        for f in fields(left)
        if f.compare and f.name not in exclude
    )


class _JsonResult:
    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return _dataclass_to_dict(self)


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
class PSRResult(_JsonResult):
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


@dataclass(frozen=True, slots=True)
class DSRResult(_JsonResult):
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


@dataclass(frozen=True, slots=True)
class BootstrapResult(_JsonResult):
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


@dataclass(frozen=True, slots=True)
class TradeMonteCarloResult(_JsonResult):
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


@dataclass(frozen=True, slots=True)
class StabilityResult(_JsonResult):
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
        return _array_safe_eq(self, other)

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
        return _dataclass_to_dict(
            self,
            exclude=("logits",),
            extra={
                "logits_mean": logits_mean,
                "logits_median": q50,
                "logits_q10": q10,
                "logits_q90": q90,
            },
        )


@dataclass(frozen=True, slots=True)
class PlateauResult(_JsonResult):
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


@dataclass(frozen=True, slots=True)
class RademacherResult:
    """Empirical Rademacher complexity and simultaneous search haircut (Daniel & Paleologo)."""

    metric: RademacherMetric
    units: RademacherUnits
    n_obs: int
    n_variants: int
    periods_per_year: float
    n_draws: int
    block_len: int
    n_blocks: int
    rademacher: float
    mc_std_error: float
    haircut: float
    massart_bound: float
    best_index: int
    best_observed: float
    best_adjusted: float
    rademacher_positive: bool
    n_rademacher_positive: int
    block_sensitivity: tuple[tuple[int, float], ...]
    delta: float
    kappa: float | None = None
    kappa_satisfied: bool | None = None
    estimation_haircut: float | None = None
    best_lower_bound: float | None = None
    observed_scores: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64),
        repr=False,
    )
    adjusted_scores: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64),
        repr=False,
    )

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RademacherResult):
            return NotImplemented
        return _array_safe_eq(self, other)

    def _fmt_score(self, val: float, *, signed: bool = True) -> str:
        if self.units == "return_per_bar":
            bp = val * 1e4
            return f"{bp:+.3f} bp" if signed else f"{bp:.3f} bp"
        return f"{val:+.3f}" if signed else f"{val:.3f}"

    def summary(self) -> str:
        hdr = (
            f"Rademacher Complexity ({self.n_variants} vars, T={self.n_obs}, "
            f"B={self.n_draws}, s={self.block_len})"
        )
        rows: list[tuple[str, str]] = [
            ("Units", self.units),
            ("Best Observed", self._fmt_score(self.best_observed)),
            (
                "Rademacher (R)",
                f"{self._fmt_score(self.rademacher, signed=False)} +/- "
                f"{self._fmt_score(self.mc_std_error, signed=False)}",
            ),
            ("Search Haircut (2R)", self._fmt_score(self.haircut, signed=False)),
            ("Best Adjusted (obs - 2R)", self._fmt_score(self.best_adjusted)),
            ("Massart Upper Bound", self._fmt_score(self.massart_bound, signed=False)),
            (
                "Rademacher Positive",
                f"{'YES' if self.rademacher_positive else 'NO'} "
                f"({self.n_rademacher_positive}/{self.n_variants})",
            ),
        ]
        if len(self.block_sensitivity) > 1:
            blk_lbl = "/".join(str(s) for s, _ in self.block_sensitivity)
            blk_vals = " / ".join(
                self._fmt_score(r_val, signed=False) for _, r_val in self.block_sensitivity
            )
            rows.append((f"Block R (s={blk_lbl})", blk_vals))
        if self.kappa is not None and self.best_lower_bound is not None:
            ok_tag = "ok" if self.kappa_satisfied else "VIOLATED"
            rows.append(("Score Bound (kappa)", f"{self.kappa:.4g} ({ok_tag})"))
            rows.append(
                (
                    f"Bounded Lower ({(1.0 - self.delta) * 100.0:.0f}%)",
                    self._fmt_score(self.best_lower_bound),
                )
            )
        return _format_kv_table(hdr, rows)

    def to_dict(self) -> dict[str, Any]:
        pos_ratio = (
            float(self.n_rademacher_positive) / float(self.n_variants)
            if self.n_variants > 0
            else 0.0
        )
        return _dataclass_to_dict(
            self,
            exclude=("block_sensitivity", "observed_scores", "adjusted_scores"),
            extra={
                "rademacher_positive_ratio": pos_ratio,
                "block_sensitivity": {
                    str(s): _to_json_value(r_val) for s, r_val in self.block_sensitivity
                },
            },
        )


@dataclass(frozen=True, slots=True)
class ValidationReport(_JsonResult):
    """Bundled single-backtest Layer-1 statistical validation summary."""

    psr: PSRResult
    dsr: DSRResult
    bootstrap: BootstrapResult
    trade_mc: TradeMonteCarloResult
    stability: StabilityResult

    def summary(self) -> str:
        return "\n\n".join(getattr(self, f.name).summary() for f in fields(self))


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
    psr_val, z_score, sr_ann, sr_std_ann = 0.5, 0.0, 0.0, 0.0
    skew, kurt, min_trl_bars, min_trl_years = 0.0, 3.0, float("inf"), float("inf")
    if n >= 2:
        mean_r, std_r, skew, kurt, _, _ = _return_moments(r)
        sqrt_ppy = math.sqrt(ppy)
        sr_bar = (mean_r / std_r) if std_r > 1e-15 else 0.0
        sr_ann = sr_bar * sqrt_ppy
        bench_bar = bench_ann / sqrt_ppy

        var_factor = max(1.0 - skew * sr_bar + 0.25 * (kurt - 1.0) * sr_bar * sr_bar, 1e-12)
        sr_std_bar = math.sqrt(var_factor / float(n - 1))
        sr_std_ann = sr_std_bar * sqrt_ppy
        z_score = (sr_bar - bench_bar) / sr_std_bar
        psr_val = 0.5 * math.erfc(-z_score / _SQRT2)
        if sr_bar > bench_bar:
            z_alpha = _norm_ppf(conf)
            min_trl_bars = (
                1.0
                if z_alpha <= 0.0
                else 1.0 + var_factor * ((z_alpha / (sr_bar - bench_bar)) ** 2)
            )
            min_trl_years = min_trl_bars / ppy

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


def _antithetic_rademacher_max(
    score_mat: np.ndarray,
    *,
    divisor: float,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Estimate ``E_eps[max_n (eps @ score_mat) / divisor]`` and its MC standard error.

    Uses antithetic ``(+eps, -eps)`` sign pairs from a single GEMM ``proj = eps @ score_mat``
    via ``0.5 * (max_n(proj) - min_n(proj))``, halving matrix-multiply work while guaranteeing
    exact zero for ``N == 1`` or collinear clones.
    """
    t_len, n_vars = score_mat.shape
    if t_len == 0 or n_vars == 0 or divisor <= 0.0:
        return 0.0, 0.0
    if n_draws == 1:
        eps1 = rng.choice((-1.0, 1.0), size=(1, t_len))
        val = float(np.max((eps1 @ score_mat) / divisor))
        return val, 0.0

    n_pairs = n_draws // 2
    rem = n_draws - 2 * n_pairs
    pair_means = np.empty(n_pairs, dtype=np.float64)
    chunk = max(1, min(_RAD_CHUNK_SIZE, n_pairs, 2_000_000 // max(t_len, 1)))

    for start_h in range(0, n_pairs, chunk):
        batch = min(chunk, n_pairs - start_h)
        eps = rng.choice((-1.0, 1.0), size=(batch, t_len))
        proj = (eps @ score_mat) / divisor
        pair_means[start_h : start_h + batch] = 0.5 * (np.max(proj, axis=1) - np.min(proj, axis=1))

    pair_avg = float(np.mean(pair_means))
    pair_var = float(np.var(pair_means, ddof=1)) if n_pairs >= 2 else 0.0
    if rem == 0:
        se = math.sqrt(pair_var / float(n_pairs)) if n_pairs >= 2 else 0.0
        return pair_avg, se

    eps_rem = rng.choice((-1.0, 1.0), size=(1, t_len))
    m_rem = float(np.max((eps_rem @ score_mat) / divisor))
    mean_all = (2.0 * float(np.sum(pair_means)) + m_rem) / float(n_draws)
    # Conservative combined SE across n_pairs antithetic pairs and 1 independent draw.
    rem_var = max(pair_var, (m_rem - pair_avg) ** 2)
    se = math.sqrt((4.0 * float(n_pairs) * pair_var + rem_var) / float(n_draws * n_draws))
    return mean_all, se


def _dedup_standardized_columns(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centered_active, active_mask, unique_active_indices, unique_corr)``.

    Standardizes columns with ``std(ddof=1) > 1e-15`` and drops collinear duplicates whose
    correlation with an earlier active column is ``>= 1 - 1e-9``.
    """
    t_len = int(mat.shape[0])
    means = np.mean(mat, axis=0, keepdims=True)
    centered = mat - means
    stds = np.sqrt(np.einsum("ij,ij->j", centered, centered) / float(max(t_len - 1, 1)))
    active = stds > 1e-15
    n_active = int(np.sum(active))
    if n_active == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return np.empty((t_len, 0), dtype=np.float64), active, np.empty(0, dtype=np.intp), empty

    normed = centered[:, active] / stds[active]
    if n_active == 1:
        active_idx = np.flatnonzero(active)
        return normed, active, active_idx, np.ones((1, 1), dtype=np.float64)

    corr = np.clip(np.nan_to_num((normed.T @ normed) / float(t_len - 1), nan=0.0), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dup_upper = np.triu(corr >= _DUP_CORR_TOL, k=1)
    keep_local = ~np.any(dup_upper, axis=0)
    unique_global = np.flatnonzero(active)[keep_local]
    unique_corr = corr[np.ix_(keep_local, keep_local)]
    return normed[:, keep_local], active, unique_global, unique_corr


def _effective_trials_from_corr(unique_corr: np.ndarray) -> float:
    n_u = int(unique_corr.shape[0])
    if n_u <= 1:
        return 1.0
    pos_c = np.maximum(unique_corr, 0.0)
    row_sq = np.einsum("ij,ij->i", pos_c, pos_c)
    return float(min(float(n_u), max(1.0, float(np.sum(1.0 / np.maximum(row_sq, 1.0))))))


def _dedup_col_indices(unique_idx: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    keep = unique_idx.tolist()
    flat = np.flatnonzero(~active_mask)
    if flat.size > 0:
        keep.append(int(flat[0]))
    return np.asarray(sorted(keep), dtype=np.intp)


def estimate_effective_trials(return_matrix: np.ndarray) -> float:
    """Estimate effective independent trials ``N_eff in [1, N]`` invariant to duplicates."""
    mat = np.asarray(return_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] <= 1:
        return float(max(1, mat.shape[1] if mat.ndim == 2 else 1))
    t_len, n_vars = mat.shape
    if t_len < 3:
        return float(n_vars)
    clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return _effective_trials_from_corr(_dedup_standardized_columns(clean)[3])


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    periods_per_year: float,
    n_trials: int = 1,
    n_effective_trials: float | None = None,
    sr_variance: float | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    return_matrix: np.ndarray | None = None,
    confidence: float = 0.95,
    n_draws: int = 4096,
    seed: SeedInput = 0,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio (DSR) adjusting PSR for multiple-testing selection bias.

    When ``return_matrix`` ``(T, N)`` is supplied (and ``n_effective_trials`` / ``sr_variance``
    are not explicitly overridden), ``expected_max_sharpe`` is estimated directly from the
    centered standardized return matrix via antithetic Rademacher draws. ``sr_variance`` and
    ``trial_sharpes`` are in annualized Sharpe units; ``DSRResult.kurtosis`` is Pearson kurtosis.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    conf = _validate_open_unit_float(confidence, "confidence")
    n_raw = _validate_int(n_trials, "n_trials", minimum=1)
    draws = _validate_int(n_draws, "n_draws", minimum=2)

    if trial_sharpes is not None and sr_variance is not None:
        raise InvalidExprError("Pass at most one of sr_variance or trial_sharpes, not both.")

    clean_mat: np.ndarray | None = None
    unique_normed: np.ndarray | None = None
    active_mask: np.ndarray | None = None
    unique_idx: np.ndarray | None = None
    eff_from_mat: float | None = None
    if return_matrix is not None:
        mat_arr = np.asarray(return_matrix, dtype=np.float64)
        if mat_arr.ndim != 2:
            raise InvalidExprError(f"return_matrix must be 2D (T, N), got shape {mat_arr.shape}.")
        if mat_arr.shape[1] > 1 and n_raw == 1:
            n_raw = int(mat_arr.shape[1])
        if mat_arr.shape[0] >= 3 and mat_arr.shape[1] >= 1:
            clean_mat = np.nan_to_num(mat_arr, nan=0.0, posinf=0.0, neginf=0.0)
            unique_normed, active_mask, unique_idx, unique_corr = _dedup_standardized_columns(
                clean_mat
            )
            if n_effective_trials is None:
                eff_from_mat = _effective_trials_from_corr(unique_corr)

    if n_effective_trials is not None:
        eff_n = _validate_finite_float(n_effective_trials, "n_effective_trials", ge=1.0)
    elif eff_from_mat is not None:
        eff_n = eff_from_mat
    else:
        eff_n = float(n_raw)

    r = _clean_returns_1d(returns)
    if sr_variance is not None:
        sr_var_ann = _validate_finite_float(sr_variance, "sr_variance", ge=0.0)
    elif trial_sharpes is not None or clean_mat is not None:
        if trial_sharpes is not None:
            ts_arr = np.asarray(trial_sharpes, dtype=np.float64).ravel()
            if n_raw == 1 and ts_arr.size > 1:
                n_raw = int(ts_arr.size)
                if n_effective_trials is None and eff_from_mat is None:
                    eff_n = float(n_raw)
        else:
            assert clean_mat is not None
            col_stds = np.std(clean_mat, axis=0, ddof=1)
            ts_arr = np.where(
                col_stds > 1e-15,
                (np.mean(clean_mat, axis=0) / np.where(col_stds > 1e-15, col_stds, 1.0))
                * math.sqrt(ppy),
                0.0,
            )
        if (
            unique_idx is not None
            and active_mask is not None
            and clean_mat is not None
            and ts_arr.size == clean_mat.shape[1]
        ):
            ts_arr = ts_arr[_dedup_col_indices(unique_idx, active_mask)]
        ts_fin = ts_arr[np.isfinite(ts_arr)]
        sr_var_ann = float(np.var(ts_fin, ddof=1)) if ts_fin.size >= 2 else 0.0
    else:
        sr_var_ann = ppy / float(max(int(r.size) - 1, 1)) if eff_n > 1.0 else 0.0

    if (
        unique_normed is not None
        and active_mask is not None
        and clean_mat is not None
        and n_effective_trials is None
        and sr_variance is None
    ):
        rad_mat = (
            np.column_stack((unique_normed, np.zeros(clean_mat.shape[0], dtype=np.float64)))
            if (bool(np.any(~active_mask)) and unique_normed.shape[1] > 0)
            else unique_normed
        )
        if rad_mat.shape[1] <= 1:
            expected_max_sr = 0.0
        else:
            r_bar, _ = _antithetic_rademacher_max(
                rad_mat,
                divisor=float(clean_mat.shape[0] - 1),
                n_draws=draws,
                rng=_resolve_rng(seed),
            )
            expected_max_sr = max(0.0, r_bar * math.sqrt(ppy))
    elif eff_n <= 1.0 or sr_var_ann <= 0.0:
        expected_max_sr = 0.0
    else:
        expected_max_sr = max(0.0, math.sqrt(sr_var_ann) * _expected_max_std_normal(eff_n))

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
    eff_block = (
        min(_validate_int(block_len, "block_len", minimum=1), max(1, n))
        if block_len is not None
        else (min(max(1, n), max(4, round(n ** (1.0 / 3.0)))) if n > 0 else 1)
    )
    _, _, skew, _, lower_tail_ratio, tail_ratio = _return_moments(r)

    if n < 2:
        nb = 0
        obs_sr = sr_med = sr_ppos = obs_cagr = cagr_med = obs_dd = dd_med = dd_q90 = dd_q95 = 0.0
        sr_ci = cagr_ci = ret_ci = dd_ci = (0.0, 0.0)
        obs_gm = q10_gm = q25_gm = (
            float((math.expm1(math.log1p(max(-0.95, min(5.0, float(r[0]) * kf)))) / kf) * 1e4)
            if n == 1
            else 0.0
        )
        left_tail_ok = obs_gm >= 0.0
    else:
        sqrt_ppy = math.sqrt(ppy)
        years = float(n) / ppy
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
        obs_sr, obs_cagr, obs_dd, obs_gm = (
            float(obs_sr_arr[0]),
            float(obs_cagr_arr[0]),
            float(obs_dd_arr[0]),
            float(obs_gm_arr[0]),
        )

        rng = _resolve_rng(seed)
        boot_sr, boot_ret, boot_cagr, boot_dd, boot_gm = (
            np.empty(nb, dtype=np.float64) for _ in range(5)
        )
        idx_dtype: type[np.int32 | np.int64] = np.int32 if n < (1 << 31) else np.int64
        arange_n = np.arange(n, dtype=idx_dtype)
        n_blocks = (n + eff_block - 1) // eff_block
        offsets = np.arange(eff_block, dtype=idx_dtype)
        jump_prob = 1.0 / float(eff_block)
        chunk_size = max(1, min(_BOOT_CHUNK_SIZE, nb, 1_000_000 // max(n, 1)))

        for start_b in range(0, nb, chunk_size):
            batch = min(chunk_size, nb - start_b)
            if method == "circular":
                starts = rng.integers(0, n, size=(batch, n_blocks), dtype=idx_dtype)
                boot_idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(
                    batch, n_blocks * eff_block
                )[:, :n]
            else:
                jumps = rng.random((batch, n)) < jump_prob
                jumps[:, 0] = True
                starts = rng.integers(0, n, size=(batch, n), dtype=idx_dtype)
                run_start = np.maximum.accumulate(np.where(jumps, arange_n[None, :], 0), axis=1)
                row_ids = np.arange(batch, dtype=idx_dtype)[:, None]
                boot_idx = (starts[row_ids, run_start] + (arange_n[None, :] - run_start)) % n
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

        lo_q = 0.5 * (1.0 - conf)
        hi_q = 1.0 - lo_q
        sr_lo, sr_med, sr_hi = (float(v) for v in np.quantile(boot_sr, (lo_q, 0.50, hi_q)))
        cagr_lo, cagr_med, cagr_hi = (float(v) for v in np.quantile(boot_cagr, (lo_q, 0.50, hi_q)))
        ret_lo, ret_hi = (float(v) for v in np.quantile(boot_ret, (lo_q, hi_q)))
        dd_lo, dd_med, dd_hi, dd_q90, dd_q95 = (
            float(v) for v in np.quantile(boot_dd, (lo_q, 0.50, hi_q, 0.90, 0.95))
        )
        q10_gm, q25_gm = (float(v) for v in np.quantile(boot_gm, (0.10, 0.25)))
        sr_ci, cagr_ci, ret_ci, dd_ci = (
            (sr_lo, sr_hi),
            (cagr_lo, cagr_hi),
            (ret_lo, ret_hi),
            (dd_lo, dd_hi),
        )
        sr_ppos = float(np.mean(boot_sr > 0.0))
        left_tail_ok = not (skew < -1.5 and lower_tail_ratio > 1.5 and q10_gm < 0.0)

    return BootstrapResult(
        method=method,
        n_boot=nb,
        n_obs=n,
        block_len=eff_block,
        confidence=conf,
        observed_sharpe=obs_sr,
        sharpe_median=sr_med,
        sharpe_ci=sr_ci,
        sharpe_p_positive=sr_ppos,
        observed_cagr=obs_cagr,
        cagr_median=cagr_med,
        cagr_ci=cagr_ci,
        total_return_ci=ret_ci,
        observed_max_drawdown=obs_dd,
        max_drawdown_median=dd_med,
        max_drawdown_ci=dd_ci,
        max_drawdown_q90=dd_q90,
        max_drawdown_q95=dd_q95,
        kelly_frac=kf,
        geometric_mean_bps=obs_gm,
        boot_gm_q10_bps=q10_gm,
        boot_gm_q25_bps=q25_gm,
        return_skew=skew,
        lower_tail_ratio=lower_tail_ratio,
        tail_ratio=tail_ratio,
        left_tail_ok=left_tail_ok,
    )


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
        ns = 0
        obs_dd = dd_med = dd_q90 = dd_q95 = dd_q99 = ror = 0.0
    else:
        eq = cap + np.cumsum(pnls)
        obs_dd = float(
            max(0.0, 1.0 - float(np.min(eq / np.maximum.accumulate(np.maximum(eq, cap)))))
        )
        rng = _resolve_rng(seed)
        sim_dds = np.empty(ns, dtype=np.float64)

        chunk = max(1, min(_BOOT_CHUNK_SIZE, ns, 1_000_000 // max(n_trades, 1)))
        buf = np.empty((chunk, n_trades), dtype=np.float64)
        peaks = np.empty((chunk, n_trades), dtype=np.float64)

        for start_s in range(0, ns, chunk):
            batch = min(chunk, ns - start_s)
            b, p = buf[:batch], peaks[:batch]
            b[:] = pnls
            rng.permuted(b, axis=1, out=b)
            np.cumsum(b, axis=1, out=b)
            b += cap
            np.maximum(b, cap, out=p)
            np.maximum.accumulate(p, axis=1, out=p)
            b /= p
            sim_dds[start_s : start_s + batch] = np.maximum(1.0 - np.min(b, axis=1), 0.0)

        dd_med, dd_q90, dd_q95, dd_q99 = (
            float(v) for v in np.quantile(sim_dds, (0.50, 0.90, 0.95, 0.99))
        )
        ror = float(np.mean(sim_dds >= ruin))

    return TradeMonteCarloResult(
        n_trades=n_trades,
        n_sims=ns,
        initial_capital=cap,
        ruin_drawdown=ruin,
        observed_max_drawdown=obs_dd,
        max_drawdown_median=dd_med,
        max_drawdown_q90=dd_q90,
        max_drawdown_q95=dd_q95,
        max_drawdown_q99=dd_q99,
        risk_of_ruin=ror,
    )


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
    sqrt_ppy = math.sqrt(ppy)
    blk_rets: list[float] = []
    blk_srs: list[float] = []
    for chunk in np.array_split(r, min(nb, int(r.size))) if r.size > 0 else ():
        if chunk.size == 0:
            continue
        blk_rets.append(float(np.expm1(np.sum(np.log1p(np.clip(chunk, -0.999999, None))))))
        sd = float(np.std(chunk, ddof=1)) if chunk.size >= 2 else 0.0
        blk_srs.append((float(np.mean(chunk)) / sd) * sqrt_ppy if sd > 1e-15 else 0.0)

    def _lobo_mean(xs: list[float]) -> float:
        if len(xs) > 1:
            best_i = max(range(len(xs)), key=xs.__getitem__)
            return sum(x for i, x in enumerate(xs) if i != best_i) / float(len(xs) - 1)
        return xs[0] if xs else 0.0

    pnls = (
        _clean_returns_1d(trade_pnls) if trade_pnls is not None else np.empty(0, dtype=np.float64)
    )
    total_trades = int(pnls.size)
    if total_trades > 0:
        total_pnl = float(np.sum(pnls))
        sorted_desc = np.sort(pnls)[::-1]
        k_top = max(1, math.ceil(tp * float(total_trades)))
        top_k_sum = float(np.sum(sorted_desc[:k_top]))
        pnl_ex_1 = total_pnl - float(sorted_desc[0])
        pnl_ex_k = total_pnl - top_k_sum
        top_share = (top_k_sum / total_pnl) if total_pnl > 1e-12 else 0.0
        outlier_dep = total_pnl > 0.0 and pnl_ex_k <= 0.0
    else:
        total_pnl = pnl_ex_1 = pnl_ex_k = top_share = 0.0
        outlier_dep = False

    long_pnls: list[float] = []
    short_pnls: list[float] = []
    if trade_pnls is not None and trade_sides is not None:
        raw_pnls = np.asarray(trade_pnls, dtype=np.float64).ravel()
        for p_val, side in zip(raw_pnls, trade_sides, strict=False):
            fp = float(p_val)
            if not math.isfinite(fp):
                continue
            s_norm = str(side).upper()
            if s_norm in ("BUY", "LONG", "1"):
                long_pnls.append(fp)
            elif s_norm in ("SELL", "SHORT", "-1"):
                short_pnls.append(fp)
    (long_n, long_mean, long_wr), (short_n, short_mean, short_wr) = (
        (
            (len(xs), float(np.mean(xs)), sum(1 for x in xs if x > 0.0) / float(len(xs)))
            if xs
            else (0, 0.0, 0.0)
        )
        for xs in (long_pnls, short_pnls)
    )

    return StabilityResult(
        n_blocks=len(blk_rets),
        positive_blocks=sum(1 for x in blk_rets if x > 0.0),
        block_returns=tuple(blk_rets),
        block_sharpes=tuple(blk_srs),
        worst_block_return=min(blk_rets) if blk_rets else 0.0,
        best_block_return=max(blk_rets) if blk_rets else 0.0,
        lobo_mean_return=_lobo_mean(blk_rets),
        lobo_mean_sharpe=_lobo_mean(blk_srs),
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

    if metric == "sharpe":
        col_mean = np.mean(clean, axis=0)
        blk_sum_d = np.empty((s_eff, n_vars), dtype=np.float64)
        blk_sum_d2 = np.empty((s_eff, n_vars), dtype=np.float64)
        for b_idx, blk in enumerate(split_blocks):
            centered = blk - col_mean
            blk_sum_d[b_idx] = np.sum(centered, axis=0)
            blk_sum_d2[b_idx] = np.sum(centered * centered, axis=0)
        tot_sum_d = np.sum(blk_sum_d, axis=0)[None, :]
        tot_sum_d2 = np.sum(blk_sum_d2, axis=0)[None, :]
        col_mean_2d = col_mean[None, :]

        def _score_pair(ind_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            is_d = ind_b @ blk_sum_d
            is_d2 = ind_b @ blk_sum_d2
            is_cnt = (ind_b @ blk_counts_f)[:, None]
            return (
                _score_cscv_sharpe(is_d, is_d2, is_cnt, col_mean=col_mean_2d, sqrt_ppy=sqrt_ppy),
                _score_cscv_sharpe(
                    tot_sum_d - is_d,
                    tot_sum_d2 - is_d2,
                    tot_count - is_cnt,
                    col_mean=col_mean_2d,
                    sqrt_ppy=sqrt_ppy,
                ),
            )
    else:
        blk_sum_log1p = np.asarray(
            [np.sum(np.log1p(np.clip(blk, -0.999999, None)), axis=0) for blk in split_blocks],
            dtype=np.float64,
        )
        tot_sum_log1p = np.sum(blk_sum_log1p, axis=0)[None, :]

        def _score_pair(ind_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            is_log = ind_b @ blk_sum_log1p
            return (
                np.expm1(np.clip(is_log, -700.0, 700.0)),
                np.expm1(np.clip(tot_sum_log1p - is_log, -700.0, 700.0)),
            )

    combos_arr, use_symmetry, n_combos = _build_cscv_combinations(s_eff, max_c=max_c, seed=seed)
    n_iter = int(combos_arr.shape[0])
    logits, is_best_scores, oos_best_scores = (
        np.empty(n_combos, dtype=np.float64) for _ in range(3)
    )
    chunk_size = min(_CSCV_CHUNK_SIZE, max(1, n_iter))
    ind_buf = np.zeros((chunk_size, s_eff), dtype=np.float64)

    for start_c in range(0, n_iter, chunk_size):
        end_c = min(n_iter, start_c + chunk_size)
        batch = end_c - start_c
        rows = np.arange(batch, dtype=np.intp)
        ind_b = ind_buf[:batch]
        ind_b.fill(0.0)
        ind_b[rows[:, None], combos_arr[start_c:end_c]] = 1.0

        is_scores, oos_scores = _score_pair(ind_b)
        is_best_scores[start_c:end_c], oos_best_scores[start_c:end_c], logits[start_c:end_c] = (
            _score_cscv_direction(is_scores, oos_scores, rows=rows, n_vars=n_vars)
        )
        if use_symmetry:
            m_start, m_end = n_iter + start_c, n_iter + end_c
            is_best_scores[m_start:m_end], oos_best_scores[m_start:m_end], logits[m_start:m_end] = (
                _score_cscv_direction(oos_scores, is_scores, rows=rows, n_vars=n_vars)
            )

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

    keys = sorted({*row for row in param_rows})
    axis_maps: dict[str, dict[tuple[bool, object], int]] = {}
    for k in keys:
        uniq = sorted(
            {_axis_key(row.get(k)) for row in param_rows},
            key=lambda kv: _param_sort_key(kv[1]),
        )
        if len(uniq) > 1:
            axis_maps[k] = {ak: idx for idx, ak in enumerate(uniq)}

    best_coords = {k: m[_axis_key(best_params.get(k))] for k, m in axis_maps.items()}
    neighbor_scores = [
        score_vals[i]
        for i, row in enumerate(param_rows)
        if i != best_idx
        and math.isfinite(score_vals[i])
        and sum(abs(m[_axis_key(row.get(k))] - best_coords[k]) for k, m in axis_maps.items()) == 1
    ]

    if neighbor_scores:
        n_arr = np.asarray(neighbor_scores, dtype=np.float64)
        n_mean, n_med, n_min = float(np.mean(n_arr)), float(np.median(n_arr)), float(np.min(n_arr))
        pos_ratio = float(np.mean(n_arr > 0.0))
        if not math.isfinite(best_val):
            retention, is_spike = 0.0, False
        elif should_max:
            retention = (n_mean / best_val) if best_val > 1e-12 else 0.0
            is_spike = best_val > 0.0 and retention < 0.5
        else:
            # Minimizing negative scores is symmetric to maximizing (-score).
            retention = (
                (n_mean / best_val)
                if best_val < -1e-12
                else ((best_val / n_mean) if n_mean > 1e-12 else 1.0)
            )
            is_spike = retention < 0.5
    else:
        n_mean = n_med = n_min = best_val
        pos_ratio, retention, is_spike = (1.0 if best_val > 0.0 else 0.0), 1.0, False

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


def _block_average_matrix(score_mat: np.ndarray, block_len: int) -> np.ndarray:
    """Average non-overlapping time blocks of length ``block_len`` along axis 0."""
    if block_len <= 1:
        return score_mat
    n_blocks = score_mat.shape[0] // block_len
    trimmed = score_mat[: n_blocks * block_len]
    return np.ascontiguousarray(
        trimmed.reshape(n_blocks, block_len, score_mat.shape[1]).mean(axis=1),
        dtype=np.float64,
    )


def rademacher_complexity(
    returns_matrix: np.ndarray,
    *,
    periods_per_year: float,
    metric: RademacherMetric = "sharpe",
    n_draws: int = 10_000,
    block_len: int = 1,
    block_lengths: Sequence[int] = (1, 4, 16),
    delta: float = 0.05,
    kappa: float | None = None,
    seed: SeedInput = 42,
) -> RademacherResult:
    """Compute empirical Rademacher complexity ``R`` and search haircut ``2R`` over ``(T, N)``.

    Applies the same random Rademacher sign ``eps_t in {-1, +1}`` across all ``N`` candidate
    columns on each date/block (preserving cross-strategy dependence and guaranteeing exact
    invariance to duplicated candidates).

    - ``metric="sharpe"`` (default): standardizes each active column by its sample standard
      deviation ``std(ddof=1)`` before taking means and scales outputs by
      ``sqrt(periods_per_year)`` so ``best_observed``, ``rademacher``, ``haircut``, and
      ``best_adjusted`` are in **annualized Sharpe units** (invariant to candidate leverage).
    - ``metric="mean_return"``: evaluates raw per-bar net returns directly in decimal return
      units per bar.
    """
    ppy = _validate_finite_float(periods_per_year, "periods_per_year", gt=0.0)
    if metric not in ("sharpe", "mean_return"):
        raise InvalidExprError(f"metric must be 'sharpe' or 'mean_return', got {metric!r}.")
    draws = _validate_int(n_draws, "n_draws", minimum=1)
    blk = _validate_int(block_len, "block_len", minimum=1)
    d_prob = _validate_open_unit_float(delta, "delta")
    kappa_val = None if kappa is None else _validate_finite_float(kappa, "kappa", gt=0.0)

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise InvalidExprError(f"returns_matrix must be 2D (T, N), got shape {mat.shape}.")
    t_len, n_vars = mat.shape
    if n_vars < 1:
        raise InvalidExprError(f"rademacher_complexity requires >= 1 variant, got {n_vars}.")
    if t_len < 2:
        raise InvalidExprError(f"rademacher_complexity requires >= 2 observations, got {t_len}.")
    if t_len // blk < 2:
        raise InvalidExprError(
            f"block_len={blk} leaves fewer than 2 blocks on T={t_len} observations."
        )

    clean = np.ascontiguousarray(
        np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float64,
    )
    if metric == "sharpe":
        stds = np.std(clean, axis=0, ddof=1)
        valid = stds > 1e-15
        score_mat = np.zeros_like(clean)
        if bool(np.any(valid)):
            score_mat[:, valid] = clean[:, valid] / stds[valid]
        scale = math.sqrt(ppy)
        units: RademacherUnits = "annualized_sharpe"
    else:
        score_mat = clean
        scale = 1.0
        units = "return_per_bar"

    observed = np.mean(score_mat, axis=0) * scale
    best_idx = int(np.argmax(observed))
    best_obs = float(observed[best_idx])

    primary_blk_mat = _block_average_matrix(score_mat, blk)
    n_blocks = int(primary_blk_mat.shape[0])

    rng = _resolve_rng(seed)
    r_raw, se_raw = _antithetic_rademacher_max(
        primary_blk_mat,
        divisor=float(n_blocks),
        n_draws=draws,
        rng=rng,
    )
    r_scaled = r_raw * scale
    se_scaled = se_raw * scale
    haircut = 2.0 * r_scaled

    col_norms = np.sqrt(np.einsum("ij,ij->j", primary_blk_mat, primary_blk_mat))
    max_norm = float(np.max(col_norms)) if col_norms.size > 0 else 0.0
    massart = (
        scale * (max_norm / float(n_blocks)) * math.sqrt(2.0 * math.log(float(n_vars)))
        if n_vars > 1
        else 0.0
    )

    adjusted = observed - haircut
    best_adj = float(adjusted[best_idx])
    cand_blocks = {
        blk,
        *(
            s_val
            for raw_s in block_lengths
            if t_len // (s_val := _validate_int(raw_s, "block_lengths entry", minimum=1)) >= 2
        ),
    }
    sens_draws = min(draws, 2_048)
    sensitivity = tuple(
        (s_val, r_scaled)
        if s_val == blk
        else (
            s_val,
            _antithetic_rademacher_max(
                b_mat := _block_average_matrix(score_mat, s_val),
                divisor=float(b_mat.shape[0]),
                n_draws=sens_draws,
                rng=rng,
            )[0]
            * scale,
        )
        for s_val in sorted(cand_blocks)
    )

    kappa_ok: bool | None = None
    est_haircut: float | None = None
    if kappa_val is not None:
        max_abs = float(np.max(np.abs(primary_blk_mat))) if primary_blk_mat.size > 0 else 0.0
        kappa_ok = max_abs <= kappa_val + 1e-12
        est_haircut = (
            scale * 3.0 * kappa_val * math.sqrt(2.0 * math.log(2.0 / d_prob) / float(n_blocks))
        )

    return RademacherResult(
        metric=metric,
        units=units,
        n_obs=t_len,
        n_variants=n_vars,
        periods_per_year=ppy,
        n_draws=draws,
        block_len=blk,
        n_blocks=n_blocks,
        rademacher=r_scaled,
        mc_std_error=se_scaled,
        haircut=haircut,
        massart_bound=massart,
        best_index=best_idx,
        best_observed=best_obs,
        best_adjusted=best_adj,
        rademacher_positive=best_adj > 0.0,
        n_rademacher_positive=int(np.sum(adjusted > 0.0)),
        block_sensitivity=sensitivity,
        delta=d_prob,
        kappa=kappa_val,
        kappa_satisfied=kappa_ok,
        estimation_haircut=est_haircut,
        best_lower_bound=(best_adj - est_haircut) if est_haircut is not None else None,
        observed_scores=observed,
        adjusted_scores=adjusted,
    )


__all__ = [
    "BootstrapMethod",
    "BootstrapResult",
    "CSCVMetric",
    "DSRResult",
    "PBOResult",
    "PSRResult",
    "PlateauResult",
    "RademacherMetric",
    "RademacherResult",
    "RademacherUnits",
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
    "rademacher_complexity",
    "stability_report",
    "trade_monte_carlo",
]
