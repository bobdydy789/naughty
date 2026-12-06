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


def _rank_average_ties_1d(active: np.ndarray, *, pct: bool) -> np.ndarray:
    """Compute 1-based average-tie ranks over finite 1D ``active``, optionally scaled to [0, 1]."""
    m = active.shape[0]
    order = np.argsort(active, kind="mergesort")
    sorted_vals = active[order]

    diff = np.empty(m, dtype=np.bool_)
    diff[0] = True
    if m > 1:
        diff[1:] = sorted_vals[1:] != sorted_vals[:-1]

    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = m - 1

    group_ranks = 0.5 * (starts + ends) + 1.0
    group_ids = np.cumsum(diff) - 1
    sorted_ranks = group_ranks[group_ids]

    ranks = np.empty(m, dtype=np.float64)
    ranks[order] = sorted_ranks
    if not pct:
        return ranks
    if m == 1:
        return np.full(1, 0.5, dtype=np.float64)
    return (ranks - 1.0) / float(m - 1)


def _scale_waterfill_1d(active: np.ndarray, *, gross: float, max_abs: float | None) -> np.ndarray:
    """Scale ``active`` to ``sum(|w|) == gross`` with iterative water-filling under ``max_abs``."""
    m = active.shape[0]
    l1 = float(np.sum(np.abs(active)))
    if l1 == 0.0 or not math.isfinite(l1):
        return np.zeros(m, dtype=np.float64)

    w = active * (gross / l1)
    if max_abs is None:
        return w

    cap = max_abs
    pinned = np.zeros(m, dtype=np.bool_)
    for _ in range(m):
        over = (~pinned) & (np.abs(w) > cap + 1e-15)
        if not np.any(over):
            break
        w[over] = np.sign(w[over]) * cap
        pinned |= over
        rem_gross = max(0.0, gross - float(np.sum(np.abs(w[pinned]))))
        free = (~pinned) & (active != 0.0)
        free_l1 = float(np.sum(np.abs(active[free]))) if rem_gross > 0.0 else 0.0
        if free_l1 == 0.0:
            w[~pinned] = 0.0
            break
        w[free] = active[free] * (rem_gross / free_l1)

    return np.clip(w, -cap, cap)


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
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1:
        raise ValueError(f"eval_cs_op requires a 1D values array, got shape {vals.shape}.")

    n_total = vals.shape[0]
    if universe_mask is None:
        valid = np.isfinite(vals)
    else:
        mask = np.asarray(universe_mask, dtype=np.bool_)
        if mask.shape != vals.shape:
            raise ValueError(
                f"universe_mask shape {mask.shape} does not match values shape {vals.shape}."
            )
        valid = mask & np.isfinite(vals)

    n_valid = int(np.count_nonzero(valid))

    match node.op:
        case CsOp.TOP | CsOp.BOTTOM:
            out_bool = np.zeros(n_total, dtype=np.bool_)
            if n_valid > 0:
                active = vals[valid]
                valid_idx = np.flatnonzero(valid)
                take = min(node.k, n_valid)
                order = np.argsort(-active if node.op is CsOp.TOP else active, kind="mergesort")
                out_bool[valid_idx[order[:take]]] = True
            return out_bool

        case CsOp.SCALE:
            out_scale = np.zeros(n_total, dtype=np.float64)
            if n_valid > 0:
                out_scale[valid] = _scale_waterfill_1d(
                    vals[valid],
                    gross=node.gross,
                    max_abs=node.max_abs,
                )
            return out_scale

        case _:
            out = np.full(n_total, np.nan, dtype=np.float64)
            if n_valid == 0:
                return out
            active = vals[valid]
            if node.op is CsOp.RANK:
                out[valid] = _rank_average_ties_1d(active, pct=node.pct)
            elif node.op is CsOp.DEMEAN:
                out[valid] = active - float(np.mean(active))
            elif node.op is CsOp.ZSCORE:
                if n_valid == 1 or float(np.ptp(active)) == 0.0:
                    out[valid] = 0.0
                else:
                    mean = float(np.mean(active))
                    std = float(np.std(active, ddof=1))
                    out[valid] = (
                        0.0 if (not math.isfinite(std) or std == 0.0) else (active - mean) / std
                    )
            else:  # CsOp.WINSORIZE
                if node.p == 0.0 or n_valid == 1:
                    out[valid] = active
                else:
                    lo, hi = np.quantile(active, [node.p, 1.0 - node.p])
                    out[valid] = np.clip(active, float(lo), float(hi))
            return out


register_cs_factory(CrossSection)

__all__ = [
    "CrossSection",
    "CsExpr",
    "CsOp",
    "eval_cs_op",
]
