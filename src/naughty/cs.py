"""NaN-safe, universe-masked cross-sectional AST nodes and 1D NumPy kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from naughty.expr import (
    Expr,
    ExprDType,
    InvalidExprError,
    _require_bool_flag,
    _require_float_expr,
    _require_int_ge,
    _require_positive_finite_float,
    register_cs_factory,
)


class CsOp(Enum):
    """Cross-sectional operators over the active tradable universe at ``ts_event``."""

    RANK = "rank"
    ZSCORE = "zscore"
    DEMEAN = "demean"
    WINSORIZE = "winsorize"
    TOP = "top"
    BOTTOM = "bottom"
    SCALE = "scale"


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
        _require_float_expr(self.operand, f"Cross-sectional op {self.op.value!r}")
        _require_bool_flag(self.pct, "rank(pct=...)")

        if isinstance(self.p, bool) or not isinstance(self.p, int | float):
            raise InvalidExprError(f"winsorize(p=...) requires a float, got {self.p!r}.")
        fp = float(self.p)
        if not math.isfinite(fp) or fp < 0.0 or fp >= 0.5:
            raise InvalidExprError(f"winsorize(p) requires 0.0 <= p < 0.5, got {self.p!r}.")
        object.__setattr__(self, "p", 0.0 if fp == 0.0 else fp)

        _require_int_ge(self.k, f"{self.op.value}(k)", 1)
        object.__setattr__(
            self, "gross", _require_positive_finite_float(self.gross, "scale(gross)")
        )
        if self.max_abs is not None:
            object.__setattr__(
                self, "max_abs", _require_positive_finite_float(self.max_abs, "scale(max_abs)")
            )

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


_RANK_INT_CACHE: dict[int, np.ndarray] = {}
_RANK_PCT_CACHE: dict[int, np.ndarray] = {}
_RANK_CACHE_MAX_M = 4096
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
_count_nonzero = np.count_nonzero


def _get_rank_template(m: int, *, pct: bool) -> np.ndarray:
    cache = _RANK_PCT_CACHE if pct else _RANK_INT_CACHE
    tmpl = cache.get(m)
    if tmpl is not None:
        return tmpl
    if pct:
        tmpl = (
            np.array([0.5], dtype=_f64)
            if m == 1
            else (np.arange(m, dtype=_f64) / float(m - 1))
        )
    else:
        tmpl = np.arange(1.0, float(m + 1), dtype=_f64)
    if m <= _RANK_CACHE_MAX_M:
        tmpl.flags.writeable = False
        cache[m] = tmpl
    return tmpl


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


def _winsorize_1d(active: np.ndarray, p: float) -> np.ndarray:
    """Clamp finite 1D ``active`` to exact linear-interpolated quantiles ``[p, 1 - p]``."""
    m = active.shape[0]
    if p == 0.0 or m == 1:
        return active.copy()

    nm1 = float(m - 1)
    v_lo = p * nm1
    i0 = _floor(v_lo)
    i1 = _ceil(v_lo)
    g_lo = v_lo - i0

    v_hi = (1.0 - p) * nm1
    j0 = _floor(v_hi)
    j1 = _ceil(v_hi)
    g_hi = v_hi - j0

    s = active.copy()
    if m <= 64:
        s.sort()
    else:
        s.partition(sorted({i0, i1, j0, j1}))

    a_lo = float(s[i0])
    if i0 == i1:
        lo = a_lo
    else:
        b_lo = float(s[i1])
        d_lo = b_lo - a_lo
        lo = (b_lo - d_lo * (1.0 - g_lo)) if g_lo >= 0.5 else (a_lo + d_lo * g_lo)

    a_hi = float(s[j0])
    if j0 == j1:
        hi = a_hi
    else:
        b_hi = float(s[j1])
        d_hi = b_hi - a_hi
        hi = (b_hi - d_hi * (1.0 - g_hi)) if g_hi >= 0.5 else (a_hi + d_hi * g_hi)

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
    cap_tol = cap + 1e-15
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


def _zscore_1d(active: np.ndarray, *, pre_sum: float | None = None) -> np.ndarray:
    """Compute sample z-score (``ddof=1``) over non-empty finite 1D ``active``."""
    m = active.shape[0]
    if m == 1 or (active[0] == active[1] and bool(_and_reduce(active == active[0]))):
        return _zeros(m, dtype=_f64)
    mean = (
        (pre_sum / float(m))
        if pre_sum is not None
        else (float(_add_reduce(active)) / float(m))
    )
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
    if m <= 24:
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


def eval_cs_op(
    node: CsExpr[Any],
    values: np.ndarray,
    universe_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` over 1D ``values`` masked by ``universe_mask & np.isfinite(values)``.

    Excluded instruments (``~valid``) receive:
    - ``np.nan`` for intermediate float transforms (``rank``, ``zscore``, ``demean``, ``winsorize``)
    - ``False`` for boolean selectors (``top``, ``bottom``)
    - ``0.0`` for portfolio weight normalization (``scale``)
    """
    vals = (
        values
        if (type(values) is np.ndarray and values.dtype == _f64)
        else np.asarray(values, dtype=_f64)
    )
    if vals.ndim != 1:
        raise ValueError(f"eval_cs_op requires a 1D values array, got shape {vals.shape}.")

    n_total = vals.shape[0]
    pre_sum: float | None = None
    valid: np.ndarray | None = None
    if universe_mask is None:
        if n_total == 0:
            n_valid = 0
            all_valid = True
        else:
            s_all = float(_add_reduce(vals))
            if _isfinite(s_all):
                pre_sum = s_all
                n_valid = n_total
                all_valid = True
            else:
                valid = _np_isfinite(vals)
                n_valid = int(_count_nonzero(valid))
                all_valid = n_valid == n_total
    else:
        mask = (
            universe_mask
            if (type(universe_mask) is np.ndarray and universe_mask.dtype == _bool)
            else np.asarray(universe_mask, dtype=_bool)
        )
        if mask.shape != vals.shape:
            raise ValueError(
                f"universe_mask shape {mask.shape} does not match values shape {vals.shape}."
            )
        if n_total == 0:
            n_valid = 0
            all_valid = True
        else:
            valid = _np_isfinite(vals)
            valid &= mask
            n_valid = int(_count_nonzero(valid))
            all_valid = n_valid == n_total

    op = node.op

    if op is CsOp.TOP or op is CsOp.BOTTOM:
        if n_valid == 0:
            return _zeros(n_total, dtype=_bool)
        if node.k >= n_valid:
            if all_valid:
                out_all = _empty(n_total, dtype=_bool)
                out_all.fill(True)
                return out_all
            assert valid is not None
            return valid.copy()
        out_bool = _zeros(n_total, dtype=_bool)
        is_top = op is CsOp.TOP
        if all_valid:
            out_bool[_top_bottom_indices_1d(vals, node.k, is_top=is_top)] = True
        else:
            assert valid is not None
            valid_idx = valid.nonzero()[0]
            sel = _top_bottom_indices_1d(vals[valid], node.k, is_top=is_top)
            out_bool[valid_idx[sel]] = True
        return out_bool

    if op is CsOp.SCALE:
        if n_valid == 0:
            return _zeros(n_total, dtype=_f64)
        if all_valid:
            return _scale_waterfill_1d(vals, gross=node.gross, max_abs=node.max_abs)
        assert valid is not None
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

    if all_valid:
        active = vals
    else:
        assert valid is not None
        active = vals[valid]

    if op is CsOp.RANK:
        res = _rank_average_ties_1d(active, pct=node.pct)
    elif op is CsOp.DEMEAN:
        mean = (
            (pre_sum / float(n_valid))
            if pre_sum is not None
            else (float(_add_reduce(active)) / float(n_valid))
        )
        res = active - mean
    elif op is CsOp.ZSCORE:
        res = _zscore_1d(active, pre_sum=pre_sum)
    else:  # CsOp.WINSORIZE
        res = _winsorize_1d(active, node.p)

    if all_valid:
        return res
    assert valid is not None
    out = _empty(n_total, dtype=_f64)
    out.fill(_nan)
    out[valid] = res
    return out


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
    cap_tol = cap + 1e-15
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


def eval_cs_op_2d(
    node: CsExpr[Any],
    values_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a ``CsExpr`` vectorized across 2D ``(T, N)`` array along axis=1.

    Matches row-by-row ``eval_cs_op(node, values_2d[t], mask_2d[t])`` across all edge cases
    (NaN/inf exclusion, ``universe_mask``, tie-breaking, constant rows, water-fill caps).
    """
    vals = (
        values_2d
        if (type(values_2d) is np.ndarray and values_2d.dtype == np.float64)
        else np.asarray(values_2d, dtype=np.float64)
    )
    if vals.ndim != 2:
        raise ValueError(f"eval_cs_op_2d requires a 2D values array, got shape {vals.shape}.")

    t_len, n_cols = vals.shape
    op = node.op
    if mask_2d is None:
        valid = np.isfinite(vals)
    else:
        mask = (
            mask_2d
            if (type(mask_2d) is np.ndarray and mask_2d.dtype == np.bool_)
            else np.asarray(mask_2d, dtype=np.bool_)
        )
        if mask.shape != vals.shape:
            raise ValueError(
                f"mask_2d shape {mask.shape} does not match values_2d shape {vals.shape}."
            )
        valid = mask & np.isfinite(vals)

    if t_len == 0 or n_cols == 0:
        dtype = np.bool_ if op in (CsOp.TOP, CsOp.BOTTOM) else np.float64
        return np.empty((t_len, n_cols), dtype=dtype)

    if op is CsOp.TOP or op is CsOp.BOTTOM:
        out_bool = np.zeros((t_len, n_cols), dtype=np.bool_)
        counts = valid.sum(axis=1)
        if not bool(counts.any()):
            return out_bool
        if node.k >= n_cols:
            return valid.copy()
        work = np.where(valid, -vals if op is CsOp.TOP else vals, np.inf)
        order = np.argsort(work, axis=1, kind="mergesort")
        k_cap = min(node.k, n_cols)
        top_idx = order[:, :k_cap]
        take_mask = np.arange(k_cap)[None, :] < counts[:, None]
        rows = np.broadcast_to(np.arange(t_len)[:, None], top_idx.shape)
        out_bool[rows[take_mask], top_idx[take_mask]] = True
        return out_bool

    if op is CsOp.SCALE:
        return _scale_waterfill_2d(vals, valid, gross=node.gross, max_abs=node.max_abs)

    if op is CsOp.DEMEAN:
        counts = valid.sum(axis=1)
        clean = np.where(valid, vals, 0.0)
        safe_cnt = np.where(counts > 0, counts, 1)
        means = clean.sum(axis=1) / safe_cnt
        return np.where(valid, vals - means[:, None], np.nan)

    if op is CsOp.ZSCORE:
        counts = valid.sum(axis=1)
        has_2 = counts >= 2
        clean = np.where(valid, vals, 0.0)
        safe_cnt = np.where(counts > 0, counts, 1)
        means = clean.sum(axis=1) / safe_cnt
        diff = np.where(valid, vals - means[:, None], 0.0)
        ss = np.square(diff).sum(axis=1)
        row_min = np.where(valid, vals, np.inf).min(axis=1)
        row_max = np.where(valid, vals, -np.inf).max(axis=1)
        is_const = (counts == 1) | (row_min == row_max)
        denom = np.where(has_2, counts - 1, 1)
        std = np.sqrt(ss / denom)
        good_std = has_2 & (~is_const) & np.isfinite(std) & (std > 0.0)
        safe_std = np.where(good_std, std, 1.0)
        return np.where(valid, np.where(good_std[:, None], diff / safe_std[:, None], 0.0), np.nan)

    if op is CsOp.RANK:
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
        if node.pct:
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
                out[r, rv] = _rank_average_ties_1d(vals[r, rv], pct=node.pct)
        return out

    # CsOp.WINSORIZE
    counts = valid.sum(axis=1)
    if node.p == 0.0:
        return np.where(valid, vals, np.nan)
    work = np.where(valid, vals, np.inf)
    s = np.sort(work, axis=1)
    has_2 = counts >= 2
    nm1 = np.where(has_2, counts - 1, 0).astype(np.float64)
    rows = np.arange(t_len)

    with np.errstate(invalid="ignore"):
        v_lo = node.p * nm1
        i0 = np.floor(v_lo).astype(np.intp)
        i1 = np.ceil(v_lo).astype(np.intp)
        g_lo = v_lo - i0
        a_lo = s[rows, i0]
        b_lo = s[rows, i1]
        d_lo = b_lo - a_lo
        lo = np.where(
            i0 == i1,
            a_lo,
            np.where(g_lo >= 0.5, b_lo - d_lo * (1.0 - g_lo), a_lo + d_lo * g_lo),
        )

        v_hi = (1.0 - node.p) * nm1
        j0 = np.floor(v_hi).astype(np.intp)
        j1 = np.ceil(v_hi).astype(np.intp)
        g_hi = v_hi - j0
        a_hi = s[rows, j0]
        b_hi = s[rows, j1]
        d_hi = b_hi - a_hi
        hi = np.where(
            j0 == j1,
            a_hi,
            np.where(g_hi >= 0.5, b_hi - d_hi * (1.0 - g_hi), a_hi + d_hi * g_hi),
        )

        clipped = np.clip(vals, lo[:, None], hi[:, None])
    return np.where(valid, np.where(has_2[:, None], clipped, vals), np.nan)


register_cs_factory(CrossSection)

__all__ = [
    "CrossSection",
    "CsExpr",
    "CsOp",
    "eval_cs_op",
    "eval_cs_op_2d",
]
