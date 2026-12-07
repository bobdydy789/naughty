"""NaN-safe, universe-masked cross-sectional AST nodes and 1D/2D NumPy kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any, Final, assert_never, cast

import numpy as np

from naughty.expr import (
    Expr,
    ExprDType,
    InvalidExprError,
    register_cs_factory,
)
from naughty.expr.ast import require_float_expr
from naughty.expr.validation import (
    require_bool_flag,
    require_int_ge,
    require_positive_finite_float,
)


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
        if not math.isfinite(fp) or fp < 0.0 or fp >= 0.5:
            raise InvalidExprError(f"winsorize(p) requires 0.0 <= p < 0.5, got {self.p!r}.")
        object.__setattr__(self, "p", 0.0 if fp == 0.0 else fp)

        require_int_ge(self.k, f"{self.op.value}(k)", 1)
        object.__setattr__(self, "gross", require_positive_finite_float(self.gross, "scale(gross)"))
        if self.max_abs is not None:
            object.__setattr__(
                self, "max_abs", require_positive_finite_float(self.max_abs, "scale(max_abs)")
            )

        # Canonicalize unused operator parameters so direct CsExpr(...) construction
        # deduplicates identically to CrossSection fluent builders in CSE tables.
        if self.op is not CsOp.RANK and self.pct is not True:
            object.__setattr__(self, "pct", True)
        if self.op is not CsOp.WINSORIZE and self.p != 0.0:
            object.__setattr__(self, "p", 0.0)
        if self.op not in (CsOp.TOP, CsOp.BOTTOM) and self.k != 1:
            object.__setattr__(self, "k", 1)
        if self.op is not CsOp.SCALE:
            if self.gross != 1.0:
                object.__setattr__(self, "gross", 1.0)
            if self.max_abs is not None:
                object.__setattr__(self, "max_abs", None)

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
        if not isinstance(self.expr, Expr) or self.expr.dtype is not ExprDType.FLOAT:
            raise InvalidExprError("CrossSection requires an Expr[float] operand.")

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


_RANK_CACHE_MAX_M: Final[int] = 4096
_WATERFILL_EPS: Final[float] = 1e-15
_SMALL_SORT_THRESHOLD: Final[int] = 64
_SMALL_TOP_K_THRESHOLD: Final[int] = 24

_isfinite = math.isfinite
_sqrt = math.sqrt
_floor = math.floor
_ceil = math.ceil
_nan = math.nan
_f64 = np.float64
_bool = np.bool_
_empty = np.empty
_zeros = np.zeros
_dot = np.dot
_add_reduce = np.add.reduce
_max_reduce = np.maximum.reduce
_and_reduce = np.logical_and.reduce
_np_isfinite = np.isfinite
_np_isnan = np.isnan
_count_nonzero = np.count_nonzero


def _build_rank_template(m: int, pct: bool) -> np.ndarray:
    if pct:
        return np.array([0.5], dtype=_f64) if m == 1 else (np.arange(m, dtype=_f64) / float(m - 1))
    return np.arange(1.0, float(m + 1), dtype=_f64)


@lru_cache(maxsize=256)
def _get_rank_template_cached(m: int, pct: bool) -> np.ndarray:
    tmpl = _build_rank_template(m, pct)
    tmpl.flags.writeable = False
    return tmpl


def _get_rank_template(m: int, *, pct: bool) -> np.ndarray:
    if m <= _RANK_CACHE_MAX_M:
        return _get_rank_template_cached(m, pct)
    return _build_rank_template(m, pct)


def _rank_average_ties_1d(active: np.ndarray, *, pct: bool) -> np.ndarray:
    """Compute 1-based average-tie ranks over finite 1D ``active``, optionally scaled to [0, 1]."""
    m = active.shape[0]
    if m == 1:
        return np.array([0.5 if pct else 1.0], dtype=_f64)

    order = active.argsort(kind="quicksort")
    sorted_vals = active[order]
    neq = sorted_vals[1:] != sorted_vals[:-1]
    if bool(_and_reduce(neq)):
        ranks = _empty(m, dtype=_f64)
        ranks[order] = _get_rank_template(m, pct=pct)
        return ranks

    diff = _empty(m, dtype=_bool)
    diff[0] = True
    diff[1:] = neq

    starts = diff.nonzero()[0]
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = m - 1

    group_ranks = 0.5 * (starts + ends) + 1.0
    if pct:
        group_ranks = (group_ranks - 1.0) / float(m - 1)
    sorted_ranks = np.repeat(group_ranks, ends - starts + 1)

    ranks = _empty(m, dtype=_f64)
    ranks[order] = sorted_ranks
    return ranks


def _interp_sorted_1d(s: np.ndarray, i0: int, i1: int, frac: float) -> float:
    a = float(s[i0])
    if i0 == i1:
        return a
    b = float(s[i1])
    d = b - a
    return (b - d * (1.0 - frac)) if frac >= 0.5 else (a + d * frac)


def _winsorize_1d(active: np.ndarray, p: float) -> np.ndarray:
    """Clamp finite 1D ``active`` to exact linear-interpolated quantiles ``[p, 1 - p]``."""
    m = active.shape[0]
    if p == 0.0 or m == 1:
        return active.copy()

    nm1 = float(m - 1)
    v_lo = p * nm1
    i0, i1 = _floor(v_lo), _ceil(v_lo)
    g_lo = v_lo - i0

    v_hi = (1.0 - p) * nm1
    j0, j1 = _floor(v_hi), _ceil(v_hi)
    g_hi = v_hi - j0

    s = active.copy()
    if m <= _SMALL_SORT_THRESHOLD:
        s.sort()
    else:
        s.partition(sorted({i0, i1, j0, j1}))

    lo = _interp_sorted_1d(s, i0, i1, g_lo)
    hi = _interp_sorted_1d(s, j0, j1, g_hi)
    return active.clip(lo, hi)


def _scale_waterfill_1d(active: np.ndarray, *, gross: float, max_abs: float | None) -> np.ndarray:
    """Scale ``active`` to ``sum(|w|) == gross`` with iterative water-filling under ``max_abs``."""
    m = active.shape[0]
    abs_active = abs(active)
    l1 = float(_add_reduce(abs_active))
    if l1 == 0.0 or not _isfinite(l1):
        return _zeros(m, dtype=_f64)

    scale = gross / l1
    if max_abs is None:
        return active * scale

    cap = max_abs
    cap_tol = cap + _WATERFILL_EPS
    max_w = float(_max_reduce(abs_active)) * scale
    if max_w <= cap_tol:
        w = active * scale
        return w if max_w <= cap else w.clip(-cap, cap)

    s = abs_active.copy()
    s.sort()
    s_list = s.tolist()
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
        if rem_gross <= 0.0 or k < 0:
            cur_scale = 0.0
            break
        rem_l1 = sum(s_list[: k + 1])
        if rem_l1 <= 0.0:
            cur_scale = 0.0
            break
        cur_scale = rem_gross / rem_l1

    if cur_scale == 0.0:
        w = _zeros(m, dtype=_f64)
        pinned = abs_active >= pinned_thresh
        w[pinned] = np.where(active[pinned] > 0.0, cap, -cap)
        return w
    return (active * cur_scale).clip(-cap, cap)


def _mean_finite_1d(active: np.ndarray) -> float:
    """Compute arithmetic mean over non-empty finite 1D ``active`` without intermediate overflow."""
    m = float(active.shape[0])
    total = float(_add_reduce(active))
    if _isfinite(total):
        return total / m
    return float(_add_reduce(active / m))


def _sum_finite_1d(active: np.ndarray) -> float:
    """Compute sum over non-empty finite 1D ``active``, recovering from order-only overflow."""
    total = float(_add_reduce(active))
    if _isfinite(total):
        return total
    m = float(active.shape[0])
    return float(_add_reduce(active / m)) * m


def _zscore_1d(active: np.ndarray) -> np.ndarray:
    """Compute sample z-score (``ddof=1``) over non-empty finite 1D ``active``."""
    m = active.shape[0]
    if m == 1 or (active[0] == active[1] and bool(_and_reduce(active == active[0]))):
        return _zeros(m, dtype=_f64)
    mean = _mean_finite_1d(active)
    diff = active - mean
    ss = float(_dot(diff, diff))
    if not _isfinite(ss) or ss <= 0.0:
        return _zeros(m, dtype=_f64)
    std = _sqrt(ss / float(m - 1))
    if not _isfinite(std) or std == 0.0:
        return _zeros(m, dtype=_f64)
    diff /= std
    return diff


def _top_bottom_indices_1d(active: np.ndarray, take: int, *, is_top: bool) -> np.ndarray:
    """Return indices of ``take`` top/bottom elements with stable lowest-index tie-breaking."""
    m = active.shape[0]
    if take == 1:
        idx = int(active.argmax()) if is_top else int(active.argmin())
        return np.array([idx], dtype=np.intp)
    if m <= _SMALL_TOP_K_THRESHOLD:
        order = (-active if is_top else active).argsort(kind="mergesort")
        return order[:take]
    part = active.copy()
    if is_top:
        kth = m - take
        part.partition(kth)
        thresh = float(part[kth])
        strict = (active > thresh).nonzero()[0]
    else:
        kth = take - 1
        part.partition(kth)
        thresh = float(part[kth])
        strict = (active < thresh).nonzero()[0]
    rem = take - strict.shape[0]
    if rem <= 0:
        return strict
    ties = (active == thresh).nonzero()[0][:rem]
    if strict.shape[0] == 0:
        return ties
    return np.concatenate((strict, ties))


def _obj_float_elem(val: object) -> float:
    if val is None:
        return _nan
    try:
        eq_self = val == val
    except TypeError:
        return _nan
    if not isinstance(eq_self, bool | np.bool_) or not eq_self:
        return _nan
    return float(cast("Any", val))


def _coerce_float64(raw_values: Any) -> np.ndarray:
    """Coerce an array/sequence to ``float64``, mapping ``None``/``NaN``/``NA`` nulls to ``NaN``."""
    if type(raw_values) is np.ndarray and raw_values.dtype == _f64:
        return raw_values
    try:
        return np.asarray(raw_values, dtype=_f64)
    except TypeError:
        arr = np.asarray(raw_values, dtype=object)
        if arr.size == 0:
            return _empty(arr.shape, dtype=_f64)
        return np.fromiter(
            (_obj_float_elem(x) for x in arr.flat),
            dtype=_f64,
            count=arr.size,
        ).reshape(arr.shape)


def _obj_mask_elem(val: object) -> bool:
    if val is None:
        return False
    if isinstance(val, bool | np.bool_):
        return bool(val)
    if isinstance(val, float | np.floating):
        return (not math.isnan(float(val))) and val != 0.0
    if isinstance(val, int | np.integer):
        return val != 0
    try:
        eq_self = val == val
        if not isinstance(eq_self, bool | np.bool_):
            return False
        return bool(eq_self) and bool(val)
    except TypeError:
        return False


def _coerce_bool_mask(raw_mask: Any) -> np.ndarray:
    """Coerce a mask array/sequence to ``bool_``, treating NaN/None/nulls as ``False``."""
    if type(raw_mask) is np.ndarray and raw_mask.dtype == _bool:
        return raw_mask
    arr = np.asarray(raw_mask)
    if arr.dtype == _bool:
        return arr
    if arr.dtype.kind in ("f", "c"):
        return (~_np_isnan(arr)) & (arr != 0)
    if arr.dtype.kind == "O":
        if arr.size == 0:
            return _empty(arr.shape, dtype=_bool)
        return np.fromiter(
            (_obj_mask_elem(x) for x in arr.flat),
            dtype=_bool,
            count=arr.size,
        ).reshape(arr.shape)
    return arr.astype(_bool)


def _resolve_valid_1d(
    vals: np.ndarray,
    universe_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, int, np.ndarray | None]:
    """Return ``(valid_or_None_if_all_valid, n_valid, mask_or_None)`` for 1D ``vals``."""
    n_total = vals.shape[0]
    if universe_mask is None:
        if n_total == 0:
            return None, 0, None
        valid = _np_isfinite(vals)
        n_valid = int(_count_nonzero(valid))
        return (None if n_valid == n_total else valid), n_valid, None

    mask = _coerce_bool_mask(universe_mask)
    if mask.shape != vals.shape:
        raise ValueError(
            f"universe_mask shape {mask.shape} does not match values shape {vals.shape}."
        )
    if n_total == 0:
        return None, 0, mask
    valid = _np_isfinite(vals)
    valid &= mask
    n_valid = int(_count_nonzero(valid))
    return (None if n_valid == n_total else valid), n_valid, mask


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
    vals = _coerce_float64(values)
    if vals.ndim != 1:
        raise ValueError(f"eval_cs_op requires a 1D values array, got shape {vals.shape}.")

    n_total = vals.shape[0]
    valid, n_valid, mask_arr = _resolve_valid_1d(vals, universe_mask)
    op = node.op

    if op is CsOp.TOP or op is CsOp.BOTTOM:
        if n_valid == 0:
            return _zeros(n_total, dtype=_bool)
        if node.k >= n_valid:
            if valid is None:
                out_all = _empty(n_total, dtype=_bool)
                out_all.fill(True)
                return out_all
            return valid.copy()
        out_bool = _zeros(n_total, dtype=_bool)
        is_top = op is CsOp.TOP
        if valid is None:
            out_bool[_top_bottom_indices_1d(vals, node.k, is_top=is_top)] = True
        else:
            valid_idx = valid.nonzero()[0]
            sel = _top_bottom_indices_1d(vals[valid], node.k, is_top=is_top)
            out_bool[valid_idx[sel]] = True
        return out_bool

    with np.errstate(over="ignore", invalid="ignore"):
        if op is CsOp.SCALE:
            if n_valid == 0:
                return _zeros(n_total, dtype=_f64)
            if valid is None:
                return _scale_waterfill_1d(vals, gross=node.gross, max_abs=node.max_abs)
            out_scale = _zeros(n_total, dtype=_f64)
            out_scale[valid] = _scale_waterfill_1d(
                vals[valid],
                gross=node.gross,
                max_abs=node.max_abs,
            )
            return out_scale

        if n_valid == 0:
            out_empty = _empty(n_total, dtype=_f64)
            out_empty.fill(_nan)
            return out_empty

        active = vals if valid is None else vals[valid]

        if op is CsOp.SUM or op is CsOp.MEAN:
            agg = _sum_finite_1d(active) if op is CsOp.SUM else _mean_finite_1d(active)
            out_agg = _empty(n_total, dtype=_f64)
            if mask_arr is None or valid is None:
                out_agg.fill(agg)
            else:
                out_agg.fill(_nan)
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
    out = _empty(n_total, dtype=_f64)
    out.fill(_nan)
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
    order = np.argsort(work, axis=1, kind="mergesort")
    k_cap = min(k, n_cols)
    top_idx = order[:, :k_cap]
    take_mask = np.arange(k_cap)[None, :] < counts[:, None]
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
    safe_l1 = np.where(ok, l1, 1.0)
    scale = np.where(ok, gross / safe_l1, 0.0)
    out = clean * scale[:, None]
    if max_abs is None or t_len == 0 or n_cols == 0:
        return out

    cap = max_abs
    cap_tol = cap + _WATERFILL_EPS
    max_w = abs_c.max(axis=1) * scale
    needs_wf = ok & (max_w > cap_tol)
    if bool(needs_wf.any()):
        wf_idx = np.flatnonzero(needs_wf)
        sub_a = clean[wf_idx]
        sub_abs = abs_c[wf_idx]
        sub_w = out[wf_idx]
        sub_nz = sub_a != 0.0
        n_wf = wf_idx.shape[0]
        pinned = np.zeros((n_wf, n_cols), dtype=np.bool_)
        active_rows = np.ones(n_wf, dtype=np.bool_)
        for _ in range(n_cols):
            over = (~pinned) & (np.abs(sub_w) > cap_tol)
            row_has_over = over.any(axis=1) & active_rows
            if not bool(row_has_over.any()):
                break
            over &= row_has_over[:, None]
            sub_w = np.where(over, np.sign(sub_w) * cap, sub_w)
            pinned |= over
            pinned_sum = np.where(pinned, np.abs(sub_w), 0.0).sum(axis=1)
            rem_gross = np.maximum(0.0, gross - pinned_sum)
            free = (~pinned) & sub_nz
            free_l1 = np.where(rem_gross > 0.0, np.where(free, sub_abs, 0.0).sum(axis=1), 0.0)
            zero_free = row_has_over & (free_l1 == 0.0)
            if bool(zero_free.any()):
                sub_w = np.where(zero_free[:, None] & (~pinned), 0.0, sub_w)
                active_rows &= ~zero_free
            upd = row_has_over & (free_l1 > 0.0)
            if bool(upd.any()):
                safe_fl1 = np.where(upd, free_l1, 1.0)
                sub_w = np.where(
                    upd[:, None] & free,
                    sub_a * (rem_gross / safe_fl1)[:, None],
                    sub_w,
                )
        out[wf_idx] = np.clip(sub_w, -cap, cap)

    needs_clip = ok & (~needs_wf) & (max_w > cap)
    if bool(needs_clip.any()):
        out[needs_clip] = np.clip(out[needs_clip], -cap, cap)
    return out


def _row_totals_and_counts_2d(
    vals: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(source_or_clean, counts, totals, all_valid)`` along ``axis=1``."""
    n_cols = vals.shape[1]
    counts = valid.sum(axis=1)
    all_valid = bool((counts == n_cols).all())
    clean = vals if all_valid else np.where(valid, vals, 0.0)
    totals = clean.sum(axis=1)
    return clean, counts, totals, all_valid


def _row_means_from_totals_2d(
    clean: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
) -> np.ndarray:
    """Compute row-wise finite means from ``(clean, counts, totals)`` without sum overflow."""
    safe_cnt = np.where(counts > 0, counts, 1)
    means = totals / safe_cnt
    if not bool(_np_isfinite(totals).all()):
        ov = (counts > 0) & (~_np_isfinite(totals))
        if bool(ov.any()):
            means[ov] = (clean[ov] / safe_cnt[ov, None]).sum(axis=1)
    return means


def _demean_2d(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clean, counts, totals, all_valid = _row_totals_and_counts_2d(vals, valid)
    means = _row_means_from_totals_2d(clean, counts, totals)
    if all_valid:
        return vals - means[:, None]
    return np.where(valid, vals - means[:, None], _nan)


def _zscore_2d(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clean, counts, totals, _ = _row_totals_and_counts_2d(vals, valid)
    has_2 = counts >= 2
    means = _row_means_from_totals_2d(clean, counts, totals)
    diff = np.where(valid, vals - means[:, None], 0.0)
    ss = np.square(diff).sum(axis=1)
    row_min = np.where(valid, vals, np.inf).min(axis=1)
    row_max = np.where(valid, vals, -np.inf).max(axis=1)
    is_const = (counts == 1) | (row_min == row_max)
    denom = np.where(has_2, counts - 1, 1)
    std = np.sqrt(ss / denom)
    good_std = has_2 & (~is_const) & _np_isfinite(std) & (std > 0.0)
    safe_std = np.where(good_std, std, 1.0)
    return np.where(valid, np.where(good_std[:, None], diff / safe_std[:, None], 0.0), _nan)


def _rank_2d(vals: np.ndarray, valid: np.ndarray, *, pct: bool) -> np.ndarray:
    t_len, n_cols = vals.shape
    counts = valid.sum(axis=1)
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if not bool(counts.any()):
        return out
    work = np.where(valid, vals, np.inf)
    order = np.argsort(work, axis=1, kind="quicksort")
    sorted_vals = np.take_along_axis(work, order, axis=1)
    if n_cols > 1:
        eq_adj = (sorted_vals[:, 1:] == sorted_vals[:, :-1]) & np.isfinite(sorted_vals[:, :-1])
        tie_rows = eq_adj.any(axis=1)
    else:
        tie_rows = np.zeros(t_len, dtype=np.bool_)

    col_idx = np.arange(n_cols, dtype=np.float64)[None, :]
    if pct:
        gt1 = counts > 1
        safe_cm1 = np.where(gt1, counts - 1, 1).astype(np.float64)[:, None]
        sorted_ranks = np.where(gt1[:, None], col_idx / safe_cm1, 0.5)
    else:
        sorted_ranks = col_idx + 1.0

    valid_sorted = col_idx < counts[:, None]
    sorted_ranks = np.where(valid_sorted, sorted_ranks, np.nan)
    np.put_along_axis(out, order, sorted_ranks, axis=1)

    if bool(tie_rows.any()):
        for r in np.flatnonzero(tie_rows):
            rv = valid[r]
            out[r, rv] = _rank_average_ties_1d(vals[r, rv], pct=pct)
    return out


def _interp_sorted_2d(
    s: np.ndarray,
    rows: np.ndarray,
    pos: np.ndarray,
) -> np.ndarray:
    i0 = np.floor(pos).astype(np.intp)
    i1 = np.ceil(pos).astype(np.intp)
    g = pos - i0
    a = s[rows, i0]
    b = s[rows, i1]
    d = b - a
    return np.where(i0 == i1, a, np.where(g >= 0.5, b - d * (1.0 - g), a + d * g))


def _winsorize_2d(vals: np.ndarray, valid: np.ndarray, p: float) -> np.ndarray:
    if p == 0.0:
        return np.where(valid, vals, np.nan)
    t_len = vals.shape[0]
    counts = valid.sum(axis=1)
    work = np.where(valid, vals, np.inf)
    s = np.sort(work, axis=1)
    has_2 = counts >= 2
    nm1 = np.where(has_2, counts - 1, 0).astype(np.float64)
    rows = np.arange(t_len)

    lo = _interp_sorted_2d(s, rows, p * nm1)
    hi = _interp_sorted_2d(s, rows, (1.0 - p) * nm1)
    clipped = np.clip(vals, lo[:, None], hi[:, None])
    return np.where(valid, np.where(has_2[:, None], clipped, vals), _nan)


def _aggregate_2d(
    vals: np.ndarray,
    valid: np.ndarray,
    mask: np.ndarray | None,
    *,
    is_mean: bool,
) -> np.ndarray:
    n_cols = vals.shape[1]
    clean, counts, totals, all_valid = _row_totals_and_counts_2d(vals, valid)
    has_valid = counts > 0
    if is_mean:
        means = _row_means_from_totals_2d(clean, counts, totals)
        row_agg = means if all_valid else np.where(has_valid, means, _nan)
    else:
        if not bool(_np_isfinite(totals).all()):
            ov = has_valid & (~_np_isfinite(totals))
            if bool(ov.any()):
                cnt_ov = counts[ov].astype(_f64)
                totals = totals.copy()
                totals[ov] = (clean[ov] / cnt_ov[:, None]).sum(axis=1) * cnt_ov
        row_agg = totals if all_valid else np.where(has_valid, totals, _nan)
    if mask is None or all_valid:
        return np.repeat(row_agg, n_cols).reshape(vals.shape)
    return np.where(mask, row_agg[:, None], _nan)


def eval_cs_op_2d(
    node: CsExpr[Any],
    values_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` vectorized across 2D ``(T, N)`` array along axis=1.

    Matches row-by-row ``eval_cs_op(node, values_2d[t], mask_2d[t])`` across all edge cases
    (NaN/inf exclusion, ``universe_mask``, tie-breaking, constant rows, water-fill caps).
    """
    vals = _coerce_float64(values_2d)
    if vals.ndim != 2:
        raise ValueError(f"eval_cs_op_2d requires a 2D values array, got shape {vals.shape}.")

    t_len, n_cols = vals.shape
    op = node.op
    if mask_2d is None:
        mask: np.ndarray | None = None
        valid = _np_isfinite(vals)
    else:
        mask = _coerce_bool_mask(mask_2d)
        if mask.shape != vals.shape:
            raise ValueError(
                f"mask_2d shape {mask.shape} does not match values_2d shape {vals.shape}."
            )
        valid = _np_isfinite(vals)
        valid &= mask

    if t_len == 0 or n_cols == 0:
        dtype = _bool if op in (CsOp.TOP, CsOp.BOTTOM) else _f64
        return _empty((t_len, n_cols), dtype=dtype)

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
