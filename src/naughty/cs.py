"""NaN-safe, universe-masked cross-sectional AST nodes and 1D/2D NumPy kernels."""

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any, Final, assert_never
lazy import math

lazy import numpy as np

from naughty.expr import Expr, ExprDType, InvalidExprError, register_cs_factory
from naughty.expr.ast import require_bool_expr, require_float_expr
from naughty.expr.validation import (
    require_bool_flag,
    require_int_ge,
    require_positive_finite_float,
)

_RANK_CACHE_MAX_M: Final[int] = 4096
_WATERFILL_EPS: Final[float] = 1e-15
_SMALL_SORT_THRESHOLD: Final[int] = 64
_SMALL_TOP_K_THRESHOLD: Final[int] = 24
_NEUTRALIZE_COLLINEAR_EPS: Final[float] = 1e-13
_NEUTRALIZE_MAX_PROJ_ITERS: Final[int] = 64
_NEUTRALIZE_MAX_GROSS_ITERS: Final[int] = 64


class CsOp(StrEnum):
    """Cross-sectional operators over the active tradable universe at ``ts_event``."""

    RANK = "rank"
    ZSCORE = "zscore"
    DEMEAN = "demean"
    WINSORIZE = "winsorize"
    TOP = "top"
    BOTTOM = "bottom"
    SCALE = "scale"
    SUM = "sum"
    MEAN = "mean"
    NEUTRALIZE = "neutralize"


@dataclass(frozen=True, slots=True, eq=False)
class CsExpr[T: (float, bool)](Expr[T]):
    """Cross-sectional AST node operating across all valid universe instruments at step ``t``."""

    op: CsOp
    operand: Expr[float]
    pct: bool = True
    p: float = 0.0
    k: int = 1
    gross: float | None = 1.0
    max_abs: float | None = None
    factor: Expr[float] | None = None
    where: Expr[bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, CsOp):
            raise InvalidExprError(f"Expected CsOp, got {self.op!r}.")
        require_float_expr(self.operand, f"Cross-sectional op {self.op.value!r}")
        require_bool_flag(self.pct, "rank(pct=...)")

        if isinstance(self.p, bool) or not isinstance(self.p, int | float):
            raise InvalidExprError(f"winsorize(p=...) requires a float, got {self.p!r}.")
        fp = float(self.p)
        if not math.isfinite(fp) or not (0.0 <= fp < 0.5):
            raise InvalidExprError(f"winsorize(p) requires 0.0 <= p < 0.5, got {self.p!r}.")

        require_int_ge(self.k, f"{self.op.value}(k)", 1)
        if self.op is CsOp.SCALE:
            gross_val: float | None = require_positive_finite_float(self.gross, "scale(gross)")
        elif self.op is CsOp.NEUTRALIZE:
            gross_val = (
                None
                if self.gross is None
                else require_positive_finite_float(self.gross, "neutralize(gross)")
            )
        else:
            if self.gross is not None:
                require_positive_finite_float(self.gross, "scale(gross)")
            gross_val = 1.0

        max_abs = (
            None
            if self.max_abs is None
            else require_positive_finite_float(self.max_abs, f"{self.op.value}(max_abs)")
        )

        if self.op is CsOp.NEUTRALIZE:
            require_float_expr(self.factor, "neutralize(factor)")
        elif self.factor is not None:
            require_float_expr(self.factor, f"Cross-sectional op {self.op.value!r} factor")

        if self.where is not None:
            require_bool_expr(self.where, f"Cross-sectional op {self.op.value!r} where")

        # Canonicalize unused operator parameters for structural CSE equivalence.
        object.__setattr__(self, "pct", self.pct if self.op is CsOp.RANK else True)
        object.__setattr__(
            self, "p", (0.0 if fp == 0.0 else fp) if self.op is CsOp.WINSORIZE else 0.0
        )
        object.__setattr__(self, "k", self.k if self.op in (CsOp.TOP, CsOp.BOTTOM) else 1)
        object.__setattr__(self, "gross", gross_val)
        object.__setattr__(
            self, "max_abs", max_abs if self.op in (CsOp.SCALE, CsOp.NEUTRALIZE) else None
        )
        object.__setattr__(self, "factor", self.factor if self.op is CsOp.NEUTRALIZE else None)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL if self.op in (CsOp.TOP, CsOp.BOTTOM) else ExprDType.FLOAT

    def is_cs_node(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        return tuple(e for e in (self.operand, self.factor, self.where) if e is not None)


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Fluent cross-sectional namespace exposed via ``Expr[float].cs``."""

    expr: Expr[float]

    def __post_init__(self) -> None:
        require_float_expr(self.expr, "CrossSection")

    def rank(self, pct: bool = True, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Cross-sectional average-tie rank in ``[0.0, 1.0]`` (``pct=True``) or ``[1..N]``."""
        return CsExpr(CsOp.RANK, self.expr, pct=pct, where=where)

    def zscore(self, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Cross-sectional standardized z-score (``ddof=1``; ``0.0`` when variance is zero)."""
        return CsExpr(CsOp.ZSCORE, self.expr, where=where)

    def demean(self, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Subtract cross-sectional mean across active valid instruments (dollar-neutralize)."""
        return CsExpr(CsOp.DEMEAN, self.expr, where=where)

    def winsorize(self, p: float = 0.05, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Clamp active cross-section to quantiles ``[p, 1 - p]`` (``0.0 <= p < 0.5``)."""
        return CsExpr(CsOp.WINSORIZE, self.expr, p=p, where=where)

    def top(self, k: int, *, where: Expr[bool] | None = None) -> CsExpr[bool]:
        """Boolean mask selecting the ``min(k, valid_count)`` highest-valued active instruments."""
        return CsExpr(CsOp.TOP, self.expr, k=k, where=where)

    def bottom(self, k: int, *, where: Expr[bool] | None = None) -> CsExpr[bool]:
        """Boolean mask selecting the ``min(k, valid_count)`` lowest-valued active instruments."""
        return CsExpr(CsOp.BOTTOM, self.expr, k=k, where=where)

    def scale(
        self,
        gross: float = 1.0,
        max_abs: float | None = None,
        *,
        where: Expr[bool] | None = None,
    ) -> CsExpr[float]:
        """Scale weights to ``sum(|w|) == gross`` with optional cap ``|w_i| <= max_abs``."""
        return CsExpr(CsOp.SCALE, self.expr, gross=gross, max_abs=max_abs, where=where)

    def sum(self, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Universe-wide cross-sectional sum across active valid instruments (``NaN`` if none)."""
        return CsExpr(CsOp.SUM, self.expr, where=where)

    def mean(self, *, where: Expr[bool] | None = None) -> CsExpr[float]:
        """Universe-wide cross-sectional mean across active valid instruments (``NaN`` if none)."""
        return CsExpr(CsOp.MEAN, self.expr, where=where)

    def neutralize(
        self,
        factor: Expr[float],
        *,
        gross: float | None = None,
        max_abs: float | None = None,
        where: Expr[bool] | None = None,
    ) -> CsExpr[float]:
        """Project out ``factor`` (``dot(w, factor) == 0``) with optional cap and gross target."""
        return CsExpr(
            CsOp.NEUTRALIZE,
            self.expr,
            gross=gross,
            max_abs=max_abs,
            factor=factor,
            where=where,
        )


def _make_rank_template(m: int, pct: bool) -> np.ndarray:
    return (
        np.arange(m, dtype=np.float64) / float(m - 1)
        if pct
        else np.arange(1.0, float(m + 1), dtype=np.float64)
    )


@lru_cache(maxsize=256)
def _rank_template_cached(m: int, pct: bool) -> np.ndarray:
    tmpl = _make_rank_template(m, pct)
    tmpl.flags.writeable = False
    return tmpl


def _rank_average_ties_1d(active: np.ndarray, *, pct: bool) -> np.ndarray:
    """Compute 1-based average-tie ranks over finite 1D ``active``, optionally scaled to [0, 1]."""
    m = active.shape[0]
    if m == 1:
        return np.array([0.5 if pct else 1.0], dtype=np.float64)

    order = active.argsort(kind="quicksort")
    sorted_vals = active[order]
    neq = sorted_vals[1:] != sorted_vals[:-1]
    if bool(np.logical_and.reduce(neq)):
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = (
            _rank_template_cached(m, pct) if m <= _RANK_CACHE_MAX_M else _make_rank_template(m, pct)
        )
        return ranks

    diff = np.empty(m, dtype=np.bool_)
    diff[0] = True
    diff[1:] = neq
    starts = diff.nonzero()[0]
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = m - 1

    group_ranks = 0.5 * (starts + ends) + 1.0
    if pct:
        group_ranks = (group_ranks - 1.0) / float(m - 1)
    ranks = np.empty(m, dtype=np.float64)
    ranks[order] = np.repeat(group_ranks, ends - starts + 1)
    return ranks


def _interp_sorted_1d(s: np.ndarray, i0: int, i1: int, frac: float) -> float:
    a = float(s[i0])
    if i0 == i1:
        return a
    b = float(s[i1])
    return (b - (b - a) * (1.0 - frac)) if frac >= 0.5 else (a + (b - a) * frac)


def _winsorize_1d(active: np.ndarray, p: float) -> np.ndarray:
    """Clamp finite 1D ``active`` to exact linear-interpolated quantiles ``[p, 1 - p]``."""
    m = active.shape[0]
    if p == 0.0 or m == 1:
        return active.copy()

    v_lo = p * float(m - 1)
    v_hi = (1.0 - p) * float(m - 1)
    i0, i1 = math.floor(v_lo), math.ceil(v_lo)
    j0, j1 = math.floor(v_hi), math.ceil(v_hi)

    s = active.copy()
    if m <= _SMALL_SORT_THRESHOLD:
        s.sort()
    else:
        s.partition(sorted({i0, i1, j0, j1}))
    return active.clip(
        _interp_sorted_1d(s, i0, i1, v_lo - i0),
        _interp_sorted_1d(s, j0, j1, v_hi - j0),
    )


def _scale_waterfill_1d(active: np.ndarray, *, gross: float, max_abs: float | None) -> np.ndarray:
    """Scale ``active`` to ``sum(|w|) == gross`` with iterative water-filling under ``max_abs``."""
    m = active.shape[0]
    abs_active = abs(active)
    l1 = float(np.add.reduce(abs_active))
    if l1 == 0.0 or not math.isfinite(l1):
        return np.zeros(m, dtype=np.float64)

    scale = gross / l1
    if not math.isfinite(scale):
        # Tiny/subnormal l1 caused gross / l1 to overflow to inf; rescale by max(|active|) first.
        max_a = float(np.maximum.reduce(abs_active))
        if max_a == 0.0 or not math.isfinite(max_a):
            return np.zeros(m, dtype=np.float64)
        active = active / max_a
        abs_active = abs_active / max_a
        l1 = float(np.add.reduce(abs_active))
        scale = gross / l1
    if max_abs is None:
        return active * scale

    cap = max_abs
    cap_tol = cap * (1.0 + _WATERFILL_EPS)
    max_w = float(np.maximum.reduce(abs_active)) * scale
    if max_w <= cap_tol:
        w = active * scale
        return w if max_w <= cap else w.clip(-cap, cap)

    s_sorted = np.sort(abs_active)
    s_list = s_sorted.tolist()
    prefix_list = np.cumsum(s_sorted).tolist()
    k = m - 1
    pinned_cnt = 0
    cur_scale = scale
    pinned_thresh = math.inf
    while k >= 0:
        v = s_list[k]
        if v == 0.0 or v * cur_scale <= cap_tol:
            break
        j = k - 1
        while j >= 0 and s_list[j] == v:
            j -= 1
        pinned_cnt += k - j
        pinned_thresh = v
        k = j
        rem_gross = gross - pinned_cnt * cap
        rem_l1 = prefix_list[k] if rem_gross > 0.0 and k >= 0 else 0.0
        if rem_l1 <= 0.0:
            cur_scale = 0.0
            break
        cur_scale = rem_gross / rem_l1
        if not math.isfinite(cur_scale):
            # Remaining unpinned entries are subnormal/tiny; rescale that tail directly.
            out = np.where(abs_active >= pinned_thresh, np.where(active > 0.0, cap, -cap), 0.0)
            unpinned = (abs_active > 0.0) & (abs_active < pinned_thresh)
            if bool(np.any(unpinned)):
                out[unpinned] = _scale_waterfill_1d(active[unpinned], gross=rem_gross, max_abs=cap)
            return out

    if cur_scale == 0.0:
        return np.where(abs_active >= pinned_thresh, np.where(active > 0.0, cap, -cap), 0.0)
    return (active * cur_scale).clip(-cap, cap)


def _mean_finite_1d(active: np.ndarray) -> float:
    """Compute arithmetic mean over non-empty finite 1D ``active`` without intermediate overflow."""
    m = float(active.shape[0])
    total = float(np.add.reduce(active))
    return total / m if math.isfinite(total) else float(np.add.reduce(active / m))


def _zscore_1d(active: np.ndarray) -> np.ndarray:
    """Compute sample z-score (``ddof=1``) over non-empty finite 1D ``active``."""
    m = active.shape[0]
    if m == 1 or (active[0] == active[1] and bool(np.logical_and.reduce(active == active[0]))):
        return np.zeros(m, dtype=np.float64)
    diff = active - _mean_finite_1d(active)
    ss = float(np.dot(diff, diff))
    std = math.sqrt(ss / float(m - 1)) if math.isfinite(ss) and ss > 0.0 else 0.0
    if not math.isfinite(std) or std == 0.0:
        return np.zeros(m, dtype=np.float64)
    diff /= std
    return diff


def _top_bottom_indices_1d(active: np.ndarray, take: int, *, is_top: bool) -> np.ndarray:
    """Return indices of ``take`` top/bottom elements with stable lowest-index tie-breaking."""
    m = active.shape[0]
    if take == 1:
        return np.array([int(active.argmax() if is_top else active.argmin())], dtype=np.intp)
    if m <= _SMALL_TOP_K_THRESHOLD:
        return (-active if is_top else active).argsort(kind="mergesort")[:take]
    part = active.copy()
    kth = (m - take) if is_top else (take - 1)
    part.partition(kth)
    thresh = float(part[kth])
    strict = ((active > thresh) if is_top else (active < thresh)).nonzero()[0]
    rem = take - strict.shape[0]
    if rem <= 0:
        return strict
    ties = (active == thresh).nonzero()[0][:rem]
    return ties if strict.shape[0] == 0 else np.concatenate((strict, ties))


def _unit_factor_1d(factor: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Return ``(unit_factor, l2_norm)`` over non-empty finite 1D ``factor`` without overflow."""
    max_f = float(np.maximum.reduce(np.abs(factor)))
    if max_f == 0.0 or not math.isfinite(max_f):
        return None, 0.0
    scaled = factor / max_f
    norm_s = math.sqrt(float(np.dot(scaled, scaled)))
    if norm_s == 0.0 or not math.isfinite(norm_s):
        return None, 0.0
    return scaled / norm_s, max_f * norm_s


def _project_neutral_unconstrained_1d(
    active: np.ndarray,
    u: np.ndarray,
    *,
    preserve_scale: bool = True,
) -> np.ndarray:
    """Two-pass Gram-Schmidt orthogonal projection of ``active`` onto ``dot(w, u) == 0``."""
    m = active.shape[0]
    max_x = float(np.maximum.reduce(np.abs(active)))
    if max_x == 0.0 or not math.isfinite(max_x):
        return np.zeros(m, dtype=np.float64)
    x_s = active / max_x
    w_s = x_s - float(np.dot(u, x_s)) * u
    w_s -= float(np.dot(u, w_s)) * u
    if float(np.maximum.reduce(np.abs(w_s))) <= _NEUTRALIZE_COLLINEAR_EPS:
        return np.zeros(m, dtype=np.float64)
    if not preserve_scale:
        return w_s if bool(np.all(np.isfinite(w_s))) else np.zeros(m, dtype=np.float64)
    out = w_s * max_x
    return out if bool(np.all(np.isfinite(out))) else np.zeros(m, dtype=np.float64)


def _project_neutral_capped_1d(
    y: np.ndarray,
    u: np.ndarray,
    cap: float,
    f_norm: float,
) -> np.ndarray:
    """Exact Euclidean projection of ``y`` onto ``{w : dot(u, w) == 0, |w_i| <= cap}``."""
    lam = float(np.dot(u, y))
    if not math.isfinite(lam):
        lam = 0.0
    w = np.clip(y - lam * u, -cap, cap)
    r = float(np.dot(u, w))
    tol = 1e-14 * min(1.0, 1.0 / max(1.0, f_norm))
    if abs(r) <= tol:
        return w

    nz = u != 0.0
    u_nz = u[nz]
    y_nz = y[nz]
    abs_u_nz = np.abs(u_nz)
    q = y_nz / u_nz
    step = cap / abs_u_nz
    kink_lo = q - step
    kink_hi = q + step
    fin_lo = kink_lo[np.isfinite(kink_lo)]
    fin_hi = kink_hi[np.isfinite(kink_hi)]
    kinks = (
        np.sort(np.concatenate((fin_lo, fin_hi)))
        if (fin_lo.size + fin_hi.size) > 0
        else np.empty(0, dtype=np.float64)
    )

    # Exact O(log(2m)) binary search over sorted piecewise-linear kinks avoids bracket blowup
    # when tiny factor components (e.g. 1e-43) create extreme outer kinks (+/-1e42).
    bracketed = False
    if kinks.size >= 2:
        idx_lo = 0
        idx_hi = int(kinks.size) - 1
        k_lo = float(kinks[idx_lo])
        w_lo = np.clip(y - k_lo * u, -cap, cap)
        r_lo = float(np.dot(u, w_lo))
        if abs(r_lo) <= tol:
            return w_lo
        k_hi = float(kinks[idx_hi])
        w_hi = np.clip(y - k_hi * u, -cap, cap)
        r_hi = float(np.dot(u, w_hi))
        if abs(r_hi) <= tol:
            return w_hi
        if r_lo >= 0.0 >= r_hi:
            while idx_hi - idx_lo > 1:
                mid_idx = (idx_lo + idx_hi) >> 1
                k_mid = float(kinks[mid_idx])
                w_mid = np.clip(y - k_mid * u, -cap, cap)
                r_mid = float(np.dot(u, w_mid))
                if abs(r_mid) <= tol:
                    return w_mid
                if r_mid > 0.0:
                    idx_lo, r_lo = mid_idx, r_mid
                else:
                    idx_hi, r_hi = mid_idx, r_mid
            lo = float(kinks[idx_lo])
            hi = float(kinks[idx_hi])
            bracketed = True
            denom = r_lo - r_hi
            if denom > 0.0:
                frac = r_lo / denom
                diff_lh = hi - lo
                lam = (
                    lo + diff_lh * frac if math.isfinite(diff_lh) else lo * (1.0 - frac) + hi * frac
                )
                w = np.clip(y - lam * u, -cap, cap)
                r = float(np.dot(u, w))
                if abs(r) <= tol:
                    return w
        else:
            lo = k_lo
            hi = k_hi
    else:
        lo = lam - max(1.0, abs(lam), cap)
        hi = lam + max(1.0, abs(lam), cap)

    if not bracketed:
        # Guarantee phi(lo) >= 0 >= phi(hi) even under extreme scaling
        span = max(1.0, abs(hi - lo), cap)
        while float(np.dot(u, np.clip(y - lo * u, -cap, cap))) < 0.0:
            lo -= span
            span *= 2.0
            if not math.isfinite(lo):
                return np.zeros(y.shape[0], dtype=np.float64)
        span = max(1.0, abs(hi - lo), cap)
        while float(np.dot(u, np.clip(y - hi * u, -cap, cap))) > 0.0:
            hi += span
            span *= 2.0
            if not math.isfinite(hi):
                return np.zeros(y.shape[0], dtype=np.float64)

    if r > 0.0 and lam > lo:
        lo = lam
    elif r < 0.0 and lam < hi:
        hi = lam

    for _ in range(_NEUTRALIZE_MAX_PROJ_ITERS):
        raw = y - lam * u
        w = np.clip(raw, -cap, cap)
        r = float(np.dot(u, w))
        if abs(r) <= tol:
            return w
        if r > 0.0:
            lo = lam
        else:
            hi = lam
        inward = (
            ((raw > -cap) & (raw < cap))
            | ((raw == cap) & ((r * u) > 0.0))
            | ((raw == -cap) & ((r * u) < 0.0))
        )
        u_in = u[inward]
        slope = float(np.dot(u_in, u_in)) if u_in.size > 0 else 0.0
        if slope > 0.0:
            cand = lam + r / slope
            lam_next = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            lam_next = 0.5 * (lo + hi)
        if lam_next == lam or lam_next <= lo or lam_next >= hi:
            lam_next = 0.5 * (lo + hi)
            if lam_next in (lam, lo, hi):
                break
        lam = lam_next

    w = np.clip(y - lam * u, -cap, cap)
    # Polish residual directly on free weights to avoid cancellation when ||y|| >> cap
    for _ in range(3):
        r = float(np.dot(u, w))
        if abs(r) <= tol:
            break
        free = (w > -cap) & (w < cap)
        if not bool(np.any(free)):
            break
        u_f = u[free]
        slope = float(np.dot(u_f, u_f))
        if slope <= 0.0:
            break
        w[free] = np.clip(w[free] - (r / slope) * u_f, -cap, cap)
    return w


def _neutralize_1d(
    active: np.ndarray,
    factor: np.ndarray,
    *,
    gross: float | None,
    max_abs: float | None,
) -> np.ndarray:
    """Project ``factor`` out of ``active`` with optional ``max_abs`` cap and ``gross`` target."""
    m = active.shape[0]
    u, f_norm = _unit_factor_1d(factor)
    if u is None:
        if gross is not None:
            return _scale_waterfill_1d(active, gross=gross, max_abs=max_abs)
        if max_abs is not None:
            return active.clip(-max_abs, max_abs)
        return active.copy()

    x0 = _project_neutral_unconstrained_1d(active, u, preserve_scale=gross is None)
    if gross is None:
        if max_abs is None or float(np.maximum.reduce(np.abs(x0))) <= max_abs:
            return x0
        return _project_neutral_capped_1d(x0, u, max_abs, f_norm)

    abs_x0 = np.abs(x0)
    l1 = float(np.add.reduce(abs_x0))
    if l1 == 0.0 or not math.isfinite(l1):
        return np.zeros(m, dtype=np.float64)

    alpha_0 = gross / l1
    if not math.isfinite(alpha_0):
        max_x0 = float(np.maximum.reduce(abs_x0))
        if max_x0 == 0.0 or not math.isfinite(max_x0):
            return np.zeros(m, dtype=np.float64)
        x0 = x0 / max_x0
        l1 = float(np.add.reduce(np.abs(x0)))
        alpha_0 = gross / l1
    w0 = x0 * alpha_0
    if max_abs is None or float(np.maximum.reduce(np.abs(w0))) <= max_abs:
        return w0

    cap = max_abs
    gross_tol = 1e-12 * max(1.0, gross)
    w_lo = _project_neutral_capped_1d(w0, u, cap, f_norm)
    g_lo = float(np.add.reduce(np.abs(w_lo)))
    if abs(g_lo - gross) <= gross_tol:
        return w_lo

    if g_lo > gross:
        alpha_lo = 0.0
        alpha_hi = alpha_0
        w_hi = w_lo
    else:
        alpha_lo = alpha_0
        alpha_hi = alpha_0 * 2.0
        prev_g = g_lo
        w_hi = w_lo
        g_hi = g_lo
        for _ in range(_NEUTRALIZE_MAX_GROSS_ITERS):
            w_hi = _project_neutral_capped_1d(x0 * alpha_hi, u, cap, f_norm)
            g_hi = float(np.add.reduce(np.abs(w_hi)))
            if g_hi >= gross - gross_tol:
                break
            if abs(g_hi - prev_g) <= 1e-14 * max(1.0, g_hi) and alpha_hi > alpha_0 * 1e6:
                return w_hi
            alpha_lo = alpha_hi
            w_lo = w_hi
            prev_g = g_hi
            alpha_hi *= 2.0
            if not math.isfinite(alpha_hi):
                return w_hi
        if g_hi <= gross + gross_tol:
            return w_hi

    w_mid = w_hi
    for _ in range(_NEUTRALIZE_MAX_GROSS_ITERS):
        mid = 0.5 * (alpha_lo + alpha_hi)
        if mid in (alpha_lo, alpha_hi):
            break
        w_mid = _project_neutral_capped_1d(x0 * mid, u, cap, f_norm)
        g_mid = float(np.add.reduce(np.abs(w_mid)))
        if abs(g_mid - gross) <= gross_tol:
            return w_mid
        if g_mid < gross:
            alpha_lo = mid
        else:
            alpha_hi = mid
    return w_mid


def _is_valid_obj_scalar(val: object) -> bool:
    if val is None:
        return False
    try:
        eq = val == val
    except TypeError, ArithmeticError:
        return False
    return isinstance(eq, bool | np.bool_) and bool(eq)


def _coerce_float64(raw_values: Any) -> np.ndarray:
    """Coerce an array/sequence to ``float64``, mapping ``None``/``NaN``/``NA`` nulls to ``NaN``."""
    if type(raw_values) is np.ndarray and raw_values.dtype == np.float64:
        return raw_values
    try:
        return np.asarray(raw_values, dtype=np.float64)
    except TypeError:
        arr = np.asarray(raw_values, dtype=object)
        return np.fromiter(
            (float(x) if _is_valid_obj_scalar(x) else math.nan for x in arr.flat),
            dtype=np.float64,
            count=arr.size,
        ).reshape(arr.shape)


def _coerce_bool_mask(raw_mask: Any) -> np.ndarray:
    """Coerce a mask array/sequence to ``bool_``, treating NaN/None/nulls as ``False``."""
    if type(raw_mask) is np.ndarray and raw_mask.dtype == np.bool_:
        return raw_mask
    arr = np.asarray(raw_mask)
    if arr.dtype == np.bool_:
        return arr
    if arr.dtype.kind in ("f", "c"):
        return (~np.isnan(arr)) & (arr != 0)
    if arr.dtype.kind == "O":
        return np.fromiter(
            (_is_valid_obj_scalar(x) and bool(x) for x in arr.flat),
            dtype=np.bool_,
            count=arr.size,
        ).reshape(arr.shape)
    return arr.astype(np.bool_)


def _prepare_cs_inputs(
    raw_values: Any,
    raw_mask: Any,
    *,
    ndim: int,
    op: CsOp,
    raw_factor: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Coerce and validate 1D/2D inputs, returning ``(vals, valid, mask, factor)``."""
    fn, vals_label, fac_label = (
        ("eval_cs_op", "values", "factor")
        if ndim == 1
        else ("eval_cs_op_2d", "values_2d", "factor_2d")
    )
    vals = _coerce_float64(raw_values)
    if vals.ndim != ndim:
        raise ValueError(f"{fn} requires a {ndim}D values array, got shape {vals.shape}.")
    valid = np.isfinite(vals)
    mask: np.ndarray | None = None
    if raw_mask is not None:
        mask = _coerce_bool_mask(raw_mask)
        if mask.shape != vals.shape:
            raise ValueError(f"mask shape {mask.shape} does not match values shape {vals.shape}.")
        valid &= mask
    fac: np.ndarray | None = None
    if op is CsOp.NEUTRALIZE:
        if raw_factor is None:
            raise ValueError(f"{fn}(NEUTRALIZE) requires a {ndim}D {fac_label} array.")
        fac = _coerce_float64(raw_factor)
        if fac.shape != vals.shape:
            raise ValueError(
                f"{fac_label} shape {fac.shape} does not match {vals_label} shape {vals.shape}."
            )
        valid &= np.isfinite(fac)
    return vals, valid, mask, fac


def eval_cs_op(
    node: CsExpr[Any],
    values: np.ndarray,
    universe_mask: np.ndarray | None = None,
    *,
    factor: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` over 1D ``values`` masked by ``universe_mask & np.isfinite(values)``.

    Excluded instruments receive:
    - ``np.nan`` on ``~valid`` for per-instrument float transforms
      (``rank``, ``zscore``, ``demean``, ``winsorize``, ``neutralize``)
    - ``False`` on ``~valid`` for boolean selectors (``top``, ``bottom``)
    - ``0.0`` on ``~valid`` for portfolio weight normalization (``scale``)
    - For universe-wide reductions (``sum``, ``mean``): ``np.nan`` everywhere when zero active
      instruments are finite; otherwise the aggregate scalar broadcast across all active universe
      lanes (``universe_mask``, or all lanes when ``universe_mask is None``) and ``np.nan`` on
      masked-out lanes (``~universe_mask``).
    """
    op = node.op
    vals, valid_arr, mask_arr, fac_arr = _prepare_cs_inputs(
        values, universe_mask, ndim=1, op=op, raw_factor=factor
    )
    n_total = vals.shape[0]

    n_valid = int(np.count_nonzero(valid_arr))
    valid = None if n_valid == n_total else valid_arr

    if op in (CsOp.TOP, CsOp.BOTTOM):
        if n_valid == 0:
            return np.zeros(n_total, dtype=np.bool_)
        if node.k >= n_valid:
            return np.ones(n_total, dtype=np.bool_) if valid is None else valid.copy()
        out_bool = np.zeros(n_total, dtype=np.bool_)
        active = vals if valid is None else vals[valid]
        sel = _top_bottom_indices_1d(active, node.k, is_top=op is CsOp.TOP)
        out_bool[sel if valid is None else valid.nonzero()[0][sel]] = True
        return out_bool

    with np.errstate(over="ignore", invalid="ignore"):
        if op is CsOp.SCALE:
            assert node.gross is not None
            if n_valid == 0:
                return np.zeros(n_total, dtype=np.float64)
            if valid is None:
                return _scale_waterfill_1d(vals, gross=node.gross, max_abs=node.max_abs)
            out_scale = np.zeros(n_total, dtype=np.float64)
            out_scale[valid] = _scale_waterfill_1d(
                vals[valid], gross=node.gross, max_abs=node.max_abs
            )
            return out_scale

        if n_valid == 0:
            return np.full(n_total, math.nan, dtype=np.float64)

        active = vals if valid is None else vals[valid]
        if op in (CsOp.SUM, CsOp.MEAN):
            if op is CsOp.MEAN:
                agg = _mean_finite_1d(active)
            else:
                total = float(np.add.reduce(active))
                agg = total if math.isfinite(total) else _mean_finite_1d(active) * active.shape[0]
            if mask_arr is None or valid is None:
                return np.full(n_total, agg, dtype=np.float64)
            out_agg = np.full(n_total, math.nan, dtype=np.float64)
            out_agg[mask_arr] = agg
            return out_agg

        match op:
            case CsOp.RANK:
                res = _rank_average_ties_1d(active, pct=node.pct)
            case CsOp.DEMEAN:
                res = active - _mean_finite_1d(active)
            case CsOp.ZSCORE:
                res = _zscore_1d(active)
            case CsOp.WINSORIZE:
                res = _winsorize_1d(active, node.p)
            case CsOp.NEUTRALIZE:
                assert fac_arr is not None
                active_fac = fac_arr if valid is None else fac_arr[valid]
                res = _neutralize_1d(active, active_fac, gross=node.gross, max_abs=node.max_abs)
            case _ as unreachable:
                assert_never(unreachable)

    if valid is None:
        return res
    out = np.full(n_total, math.nan, dtype=np.float64)
    out[valid] = res
    return out


# --- Vectorized 2D cross-sectional kernels ---


def _top_bottom_2d(vals: np.ndarray, valid: np.ndarray, k: int, *, is_top: bool) -> np.ndarray:
    t_len, n_cols = vals.shape
    out_bool = np.zeros((t_len, n_cols), dtype=np.bool_)
    counts = valid.sum(axis=1)
    if not bool(counts.any()):
        return out_bool
    if k >= n_cols:
        return valid.copy()
    work = np.where(valid, -vals if is_top else vals, np.inf)
    top_idx = np.argsort(work, axis=1, kind="mergesort")[:, :k]
    take_mask = np.arange(k)[None, :] < counts[:, None]
    rows = np.broadcast_to(np.arange(t_len)[:, None], top_idx.shape)
    out_bool[rows[take_mask], top_idx[take_mask]] = True
    return out_bool


def _scale_waterfill_2d(
    vals: np.ndarray,
    valid: np.ndarray,
    *,
    gross: float,
    max_abs: float | None,
) -> np.ndarray:
    """Vectorized 2D water-filling scale along axis=1 matching row-wise ``_scale_waterfill_1d``."""
    t_len, n_cols = vals.shape
    clean = np.where(valid, vals, 0.0)
    abs_c = np.abs(clean)
    l1 = abs_c.sum(axis=1)
    ok = (l1 > 0.0) & np.isfinite(l1)
    raw_scale = np.where(ok, gross / np.where(ok, l1, 1.0), 0.0)
    subnormal_ov = ok & (~np.isfinite(raw_scale))
    scale = np.where(subnormal_ov, 0.0, raw_scale)
    out = clean * scale[:, None]
    if bool(subnormal_ov.any()):
        for r in np.flatnonzero(subnormal_ov):
            rv = valid[r]
            out[r, rv] = _scale_waterfill_1d(vals[r, rv], gross=gross, max_abs=max_abs)
    if max_abs is None or t_len == 0 or n_cols == 0:
        return out

    cap = max_abs
    ok_norm = ok & (~subnormal_ov)
    max_w = abs_c.max(axis=1) * scale
    needs_wf = ok_norm & (max_w > cap * (1.0 + _WATERFILL_EPS))
    if bool(needs_wf.any()):
        for r in np.flatnonzero(needs_wf):
            rv = valid[r]
            out[r, rv] = _scale_waterfill_1d(vals[r, rv], gross=gross, max_abs=cap)
    needs_clip = ok_norm & (~needs_wf) & (max_w > cap)
    if bool(needs_clip.any()):
        out[needs_clip] = np.clip(out[needs_clip], -cap, cap)
    return out


def _row_totals_and_counts_2d(
    vals: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(source_or_clean, counts, totals, all_valid)`` along ``axis=1``."""
    counts = valid.sum(axis=1)
    all_valid = bool((counts == vals.shape[1]).all())
    clean = vals if all_valid else np.where(valid, vals, 0.0)
    return clean, counts, clean.sum(axis=1), all_valid


def _row_means_from_totals_2d(
    clean: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
) -> np.ndarray:
    """Compute row-wise finite means from ``(clean, counts, totals)`` without sum overflow."""
    safe_cnt = np.where(counts > 0, counts, 1)
    means = totals / safe_cnt
    if not bool(np.isfinite(totals).all()):
        ov = (counts > 0) & (~np.isfinite(totals))
        if bool(ov.any()):
            means[ov] = (clean[ov] / safe_cnt[ov, None]).sum(axis=1)
    return means


def _demean_2d(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clean, counts, totals, all_valid = _row_totals_and_counts_2d(vals, valid)
    diff = vals - _row_means_from_totals_2d(clean, counts, totals)[:, None]
    return diff if all_valid else np.where(valid, diff, math.nan)


def _zscore_2d(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clean, counts, totals, _ = _row_totals_and_counts_2d(vals, valid)
    has_2 = counts >= 2
    means = _row_means_from_totals_2d(clean, counts, totals)
    diff = np.where(valid, vals - means[:, None], 0.0)
    ss = np.square(diff).sum(axis=1)
    is_const = (counts == 1) | (
        np.where(valid, vals, np.inf).min(axis=1) == np.where(valid, vals, -np.inf).max(axis=1)
    )
    std = np.sqrt(ss / np.where(has_2, counts - 1, 1))
    good_std = has_2 & (~is_const) & np.isfinite(std) & (std > 0.0)
    safe_std = np.where(good_std, std, 1.0)
    return np.where(valid, np.where(good_std[:, None], diff / safe_std[:, None], 0.0), math.nan)


def _rank_2d(vals: np.ndarray, valid: np.ndarray, *, pct: bool) -> np.ndarray:
    t_len, n_cols = vals.shape
    counts = valid.sum(axis=1)
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if not bool(counts.any()):
        return out
    work = np.where(valid, vals, np.inf)
    order = np.argsort(work, axis=1, kind="quicksort")
    sorted_vals = np.take_along_axis(work, order, axis=1)
    tie_rows = (
        ((sorted_vals[:, 1:] == sorted_vals[:, :-1]) & np.isfinite(sorted_vals[:, :-1])).any(axis=1)
        if n_cols > 1
        else np.zeros(t_len, dtype=np.bool_)
    )

    col_idx = np.arange(n_cols, dtype=np.float64)[None, :]
    if pct:
        gt1 = counts > 1
        safe_cm1 = np.where(gt1, counts - 1, 1).astype(np.float64)[:, None]
        sorted_ranks = np.where(gt1[:, None], col_idx / safe_cm1, 0.5)
    else:
        sorted_ranks = col_idx + 1.0

    np.put_along_axis(out, order, np.where(col_idx < counts[:, None], sorted_ranks, np.nan), axis=1)
    if bool(tie_rows.any()):
        for r in np.flatnonzero(tie_rows):
            rv = valid[r]
            out[r, rv] = _rank_average_ties_1d(vals[r, rv], pct=pct)
    return out


def _interp_sorted_2d(s: np.ndarray, rows: np.ndarray, pos: np.ndarray) -> np.ndarray:
    i0 = np.floor(pos).astype(np.intp)
    i1 = np.ceil(pos).astype(np.intp)
    g = pos - i0
    a, b = s[rows, i0], s[rows, i1]
    d = b - a
    return np.where(i0 == i1, a, np.where(g >= 0.5, b - d * (1.0 - g), a + d * g))


def _winsorize_2d(vals: np.ndarray, valid: np.ndarray, p: float) -> np.ndarray:
    if p == 0.0:
        return np.where(valid, vals, np.nan)
    counts = valid.sum(axis=1)
    s = np.sort(np.where(valid, vals, np.inf), axis=1)
    has_2 = counts >= 2
    nm1 = np.where(has_2, counts - 1, 0).astype(np.float64)
    rows = np.arange(vals.shape[0])
    lo = _interp_sorted_2d(s, rows, p * nm1)
    hi = _interp_sorted_2d(s, rows, (1.0 - p) * nm1)
    clipped = np.clip(vals, lo[:, None], hi[:, None])
    return np.where(valid, np.where(has_2[:, None], clipped, vals), math.nan)


def _aggregate_2d(
    vals: np.ndarray,
    valid: np.ndarray,
    mask: np.ndarray | None,
    *,
    is_mean: bool,
) -> np.ndarray:
    clean, counts, totals, all_valid = _row_totals_and_counts_2d(vals, valid)
    has_valid = counts > 0
    if is_mean:
        raw = _row_means_from_totals_2d(clean, counts, totals)
    elif bool(np.isfinite(totals).all()):
        raw = totals
    else:
        ov = has_valid & (~np.isfinite(totals))
        raw = np.where(ov, _row_means_from_totals_2d(clean, counts, totals) * counts, totals)
    row_agg = raw if all_valid else np.where(has_valid, raw, math.nan)
    if mask is None or all_valid:
        return np.repeat(row_agg, vals.shape[1]).reshape(vals.shape)
    return np.where(mask, row_agg[:, None], math.nan)


def _neutralize_2d(
    vals: np.ndarray,
    fac: np.ndarray,
    valid: np.ndarray,
    *,
    gross: float | None,
    max_abs: float | None,
) -> np.ndarray:
    """Vectorized 2D factor neutralization matching row-wise ``_neutralize_1d``."""
    t_len, n_cols = vals.shape
    out = np.full((t_len, n_cols), math.nan, dtype=np.float64)
    counts = valid.sum(axis=1)
    has_valid = counts > 0
    if not bool(has_valid.any()):
        return out

    x_c = np.where(valid, vals, 0.0)
    f_c = np.where(valid, fac, 0.0)
    max_f = np.abs(f_c).max(axis=1)
    has_f = has_valid & (max_f > 0.0) & np.isfinite(max_f)
    safe_mf = np.where(has_f, max_f, 1.0)
    fs = np.where(has_f[:, None], f_c / safe_mf[:, None], 0.0)
    norm_s = np.sqrt((fs * fs).sum(axis=1))
    good_f = has_f & (norm_s > 0.0) & np.isfinite(norm_s)
    u = np.where(good_f[:, None], fs / np.where(good_f, norm_s, 1.0)[:, None], 0.0)

    max_x = np.abs(x_c).max(axis=1)
    has_x = has_valid & (max_x > 0.0) & np.isfinite(max_x)
    safe_mx = np.where(has_x, max_x, 1.0)
    xs = np.where(has_x[:, None], x_c / safe_mx[:, None], 0.0)
    # Two-pass Gram-Schmidt orthogonal projection along axis=1
    proj1 = (u * xs).sum(axis=1)
    ws = xs - proj1[:, None] * u
    proj2 = (u * ws).sum(axis=1)
    ws = ws - proj2[:, None] * u
    collinear = good_f & (np.abs(ws).max(axis=1) <= _NEUTRALIZE_COLLINEAR_EPS)
    active_row = has_x & (~collinear)
    if gross is None:
        w = np.where(active_row[:, None], ws * safe_mx[:, None], 0.0)
        w = np.where(np.isfinite(w), w, 0.0)
        sub_ov = np.zeros(t_len, dtype=np.bool_)
    else:
        # Keep unit-rescaled ``ws`` directly to prevent subnormal ``gross / l1`` overflow.
        # Match 1D ``_scale_waterfill_1d`` on zero-factor rows whose raw L1 overflows to inf.
        raw_l1_ok = good_f | np.isfinite(np.abs(x_c).sum(axis=1))
        ws_clean = np.where((active_row & raw_l1_ok)[:, None], ws, 0.0)
        l1 = np.abs(ws_clean).sum(axis=1)
        ok_l1 = (l1 > 0.0) & np.isfinite(l1)
        raw_scale = np.where(ok_l1, gross / np.where(ok_l1, l1, 1.0), 0.0)
        sub_ov = ok_l1 & (~np.isfinite(raw_scale))
        scale = np.where(sub_ov, 0.0, raw_scale)
        w = ws_clean * scale[:, None]

    out = np.where(valid, w, math.nan)
    needs_1d = sub_ov
    if max_abs is not None:
        needs_1d = needs_1d | (has_valid & (np.abs(w).max(axis=1) > max_abs))
    if bool(needs_1d.any()):
        for r in np.flatnonzero(needs_1d):
            rv = valid[r]
            out[r, rv] = _neutralize_1d(vals[r, rv], fac[r, rv], gross=gross, max_abs=max_abs)
    return out


def eval_cs_op_2d(
    node: CsExpr[Any],
    values_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
    *,
    factor_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` vectorized across 2D ``(T, N)`` array along axis=1.

    Matches row-by-row ``eval_cs_op(node, values_2d[t], mask_2d[t])`` across all edge cases
    (NaN/inf exclusion, ``universe_mask``, tie-breaking, constant rows, water-fill caps).
    """
    op = node.op
    vals, valid, mask, fac = _prepare_cs_inputs(
        values_2d, mask_2d, ndim=2, op=op, raw_factor=factor_2d
    )
    t_len, n_cols = vals.shape

    if t_len == 0 or n_cols == 0:
        dtype = np.bool_ if op in (CsOp.TOP, CsOp.BOTTOM) else np.float64
        return np.empty((t_len, n_cols), dtype=dtype)

    with np.errstate(over="ignore", invalid="ignore"):
        match op:
            case CsOp.TOP | CsOp.BOTTOM:
                return _top_bottom_2d(vals, valid, node.k, is_top=op is CsOp.TOP)
            case CsOp.SCALE:
                assert node.gross is not None
                return _scale_waterfill_2d(vals, valid, gross=node.gross, max_abs=node.max_abs)
            case CsOp.DEMEAN:
                return _demean_2d(vals, valid)
            case CsOp.ZSCORE:
                return _zscore_2d(vals, valid)
            case CsOp.RANK:
                return _rank_2d(vals, valid, pct=node.pct)
            case CsOp.WINSORIZE:
                return _winsorize_2d(vals, valid, node.p)
            case CsOp.SUM | CsOp.MEAN:
                return _aggregate_2d(vals, valid, mask, is_mean=op is CsOp.MEAN)
            case CsOp.NEUTRALIZE:
                assert fac is not None
                return _neutralize_2d(vals, fac, valid, gross=node.gross, max_abs=node.max_abs)
            case _ as unreachable:
                assert_never(unreachable)


register_cs_factory(CrossSection)

__all__ = [
    "CrossSection",
    "CsExpr",
    "CsOp",
    "eval_cs_op",
    "eval_cs_op_2d",
]
