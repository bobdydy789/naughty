"""NaN-safe, universe-masked cross-sectional AST nodes and 1D/2D NumPy kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any, Final, assert_never

import numpy as np

from naughty.expr import Expr, ExprDType, InvalidExprError, register_cs_factory
from naughty.expr.ast import require_float_expr
from naughty.expr.validation import (
    require_bool_flag,
    require_int_ge,
    require_positive_finite_float,
)

_RANK_CACHE_MAX_M: Final[int] = 4096
_WATERFILL_EPS: Final[float] = 1e-15
_SMALL_SORT_THRESHOLD: Final[int] = 64
_SMALL_TOP_K_THRESHOLD: Final[int] = 24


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


@dataclass(frozen=True, slots=True, eq=False)
class CsExpr[T: (float, bool)](Expr[T]):
    """Cross-sectional AST node operating across all valid universe instruments at step ``t``."""

    op: CsOp
    operand: Expr[float]
    pct: bool = True
    p: float = 0.0
    k: int = 1
    gross: float = 1.0
    max_abs: float | None = None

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
        gross = require_positive_finite_float(self.gross, "scale(gross)")
        max_abs = (
            None
            if self.max_abs is None
            else require_positive_finite_float(self.max_abs, "scale(max_abs)")
        )

        # Canonicalize unused operator parameters for structural CSE equivalence.
        object.__setattr__(self, "pct", self.pct if self.op is CsOp.RANK else True)
        object.__setattr__(
            self, "p", (0.0 if fp == 0.0 else fp) if self.op is CsOp.WINSORIZE else 0.0
        )
        object.__setattr__(self, "k", self.k if self.op in (CsOp.TOP, CsOp.BOTTOM) else 1)
        object.__setattr__(self, "gross", gross if self.op is CsOp.SCALE else 1.0)
        object.__setattr__(self, "max_abs", max_abs if self.op is CsOp.SCALE else None)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL if self.op in (CsOp.TOP, CsOp.BOTTOM) else ExprDType.FLOAT

    def is_cs_node(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Fluent cross-sectional namespace exposed via ``Expr[float].cs``."""

    expr: Expr[float]

    def __post_init__(self) -> None:
        require_float_expr(self.expr, "CrossSection")

    def rank(self, pct: bool = True) -> CsExpr[float]:
        """Cross-sectional average-tie rank in ``[0.0, 1.0]`` (``pct=True``) or ``[1..N]``."""
        return CsExpr(CsOp.RANK, self.expr, pct=pct)

    def zscore(self) -> CsExpr[float]:
        """Cross-sectional standardized z-score (``ddof=1``; ``0.0`` when variance is zero)."""
        return CsExpr(CsOp.ZSCORE, self.expr)

    def demean(self) -> CsExpr[float]:
        """Subtract cross-sectional mean across active valid instruments (dollar-neutralize)."""
        return CsExpr(CsOp.DEMEAN, self.expr)

    def winsorize(self, p: float = 0.05) -> CsExpr[float]:
        """Clamp active cross-section to quantiles ``[p, 1 - p]`` (``0.0 <= p < 0.5``)."""
        return CsExpr(CsOp.WINSORIZE, self.expr, p=p)

    def top(self, k: int) -> CsExpr[bool]:
        """Boolean mask selecting the ``min(k, valid_count)`` highest-valued active instruments."""
        return CsExpr(CsOp.TOP, self.expr, k=k)

    def bottom(self, k: int) -> CsExpr[bool]:
        """Boolean mask selecting the ``min(k, valid_count)`` lowest-valued active instruments."""
        return CsExpr(CsOp.BOTTOM, self.expr, k=k)

    def scale(self, gross: float = 1.0, max_abs: float | None = None) -> CsExpr[float]:
        """Scale weights to ``sum(|w|) == gross`` with optional cap ``|w_i| <= max_abs``."""
        return CsExpr(CsOp.SCALE, self.expr, gross=gross, max_abs=max_abs)

    def sum(self) -> CsExpr[float]:
        """Universe-wide cross-sectional sum across active valid instruments (``NaN`` if none)."""
        return CsExpr(CsOp.SUM, self.expr)

    def mean(self) -> CsExpr[float]:
        """Universe-wide cross-sectional mean across active valid instruments (``NaN`` if none)."""
        return CsExpr(CsOp.MEAN, self.expr)


@lru_cache(maxsize=256)
def _rank_template_cached(m: int, pct: bool) -> np.ndarray:
    tmpl = (
        np.arange(m, dtype=np.float64) / float(m - 1)
        if pct
        else np.arange(1.0, float(m + 1), dtype=np.float64)
    )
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
        if m <= _RANK_CACHE_MAX_M:
            ranks[order] = _rank_template_cached(m, pct)
        elif pct:
            ranks[order] = np.arange(m, dtype=np.float64) / float(m - 1)
        else:
            ranks[order] = np.arange(1.0, float(m + 1), dtype=np.float64)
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
    if max_abs is None:
        return active * scale

    cap = max_abs
    cap_tol = cap + _WATERFILL_EPS
    max_w = float(np.maximum.reduce(abs_active)) * scale
    if max_w <= cap_tol:
        w = active * scale
        return w if max_w <= cap else w.clip(-cap, cap)

    s_list = np.sort(abs_active).tolist()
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
        rem_l1 = sum(s_list[: k + 1]) if rem_gross > 0.0 and k >= 0 else 0.0
        if rem_l1 <= 0.0:
            cur_scale = 0.0
            break
        cur_scale = rem_gross / rem_l1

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
    if not math.isfinite(ss) or ss <= 0.0:
        return np.zeros(m, dtype=np.float64)
    std = math.sqrt(ss / float(m - 1))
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Coerce and validate 1D/2D ``values`` and ``mask``, returning ``(vals, valid, mask)``."""
    vals = _coerce_float64(raw_values)
    if vals.ndim != ndim:
        fn = "eval_cs_op" if ndim == 1 else "eval_cs_op_2d"
        raise ValueError(f"{fn} requires a {ndim}D values array, got shape {vals.shape}.")
    valid = np.isfinite(vals)
    if raw_mask is None:
        return vals, valid, None
    mask = _coerce_bool_mask(raw_mask)
    if mask.shape != vals.shape:
        raise ValueError(f"mask shape {mask.shape} does not match values shape {vals.shape}.")
    valid &= mask
    return vals, valid, mask


def eval_cs_op(
    node: CsExpr[Any],
    values: np.ndarray,
    universe_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` over 1D ``values`` masked by ``universe_mask & np.isfinite(values)``.

    Excluded instruments receive:
    - ``np.nan`` on ``~valid`` for per-instrument float transforms
      (``rank``, ``zscore``, ``demean``, ``winsorize``)
    - ``False`` on ``~valid`` for boolean selectors (``top``, ``bottom``)
    - ``0.0`` on ``~valid`` for portfolio weight normalization (``scale``)
    - For universe-wide reductions (``sum``, ``mean``): ``np.nan`` everywhere when zero active
      instruments are finite; otherwise the aggregate scalar broadcast across all active universe
      lanes (``universe_mask``, or all lanes when ``universe_mask is None``) and ``np.nan`` on
      masked-out lanes (``~universe_mask``).
    """
    vals, valid_arr, mask_arr = _prepare_cs_inputs(values, universe_mask, ndim=1)
    n_total = vals.shape[0]
    n_valid = int(np.count_nonzero(valid_arr))
    valid = None if n_valid == n_total else valid_arr
    op = node.op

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
    scale = np.where(ok, gross / np.where(ok, l1, 1.0), 0.0)
    out = clean * scale[:, None]
    if max_abs is None or t_len == 0 or n_cols == 0:
        return out

    cap = max_abs
    max_w = abs_c.max(axis=1) * scale
    needs_wf = ok & (max_w > cap + _WATERFILL_EPS)
    if bool(needs_wf.any()):
        for r in np.flatnonzero(needs_wf):
            rv = valid[r]
            out[r, rv] = _scale_waterfill_1d(vals[r, rv], gross=gross, max_abs=cap)
    needs_clip = ok & (~needs_wf) & (max_w > cap)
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


def eval_cs_op_2d(
    node: CsExpr[Any],
    values_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` vectorized across 2D ``(T, N)`` array along axis=1.

    Matches row-by-row ``eval_cs_op(node, values_2d[t], mask_2d[t])`` across all edge cases
    (NaN/inf exclusion, ``universe_mask``, tie-breaking, constant rows, water-fill caps).
    """
    vals, valid, mask = _prepare_cs_inputs(values_2d, mask_2d, ndim=2)
    t_len, n_cols = vals.shape
    op = node.op
    if t_len == 0 or n_cols == 0:
        dtype = np.bool_ if op in (CsOp.TOP, CsOp.BOTTOM) else np.float64
        return np.empty((t_len, n_cols), dtype=dtype)

    with np.errstate(over="ignore", invalid="ignore"):
        match op:
            case CsOp.TOP:
                return _top_bottom_2d(vals, valid, node.k, is_top=True)
            case CsOp.BOTTOM:
                return _top_bottom_2d(vals, valid, node.k, is_top=False)
            case CsOp.SCALE:
                return _scale_waterfill_2d(vals, valid, gross=node.gross, max_abs=node.max_abs)
            case CsOp.DEMEAN:
                return _demean_2d(vals, valid)
            case CsOp.ZSCORE:
                return _zscore_2d(vals, valid)
            case CsOp.RANK:
                return _rank_2d(vals, valid, pct=node.pct)
            case CsOp.WINSORIZE:
                return _winsorize_2d(vals, valid, node.p)
            case CsOp.SUM:
                return _aggregate_2d(vals, valid, mask, is_mean=False)
            case CsOp.MEAN:
                return _aggregate_2d(vals, valid, mask, is_mean=True)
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
