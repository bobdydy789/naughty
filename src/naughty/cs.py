"""NaN-safe, universe-masked cross-sectional AST nodes and 1D NumPy kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Self

import numpy as np

from naughty.expr import (
    Expr,
    ExprDType,
    InvalidExprError,
    register_cs_factory,
    validate_symbol,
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
        if not isinstance(self.operand, Expr) or self.operand.dtype is not ExprDType.FLOAT:
            raise InvalidExprError(
                f"Cross-sectional op {self.op.value!r} requires an Expr[float] operand."
            )
        if not isinstance(self.pct, bool):
            raise InvalidExprError(f"rank(pct=...) requires a bool, got {self.pct!r}.")

        if isinstance(self.p, bool) or not isinstance(self.p, int | float):
            raise InvalidExprError(f"winsorize(p=...) requires a float, got {self.p!r}.")
        fp = float(self.p)
        if not math.isfinite(fp) or fp < 0.0 or fp >= 0.5:
            raise InvalidExprError(f"winsorize(p) requires 0.0 <= p < 0.5, got {self.p!r}.")
        if fp == 0.0:
            fp = 0.0
        object.__setattr__(self, "p", fp)

        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise InvalidExprError(
                f"{self.op.value}(k) requires an integer k >= 1, got {self.k!r}."
            )

        if isinstance(self.gross, bool) or not isinstance(self.gross, int | float):
            raise InvalidExprError(
                f"scale(gross=...) requires a positive float, got {self.gross!r}."
            )
        fgross = float(self.gross)
        if not math.isfinite(fgross) or fgross <= 0.0:
            raise InvalidExprError(
                f"scale(gross=...) requires finite gross > 0, got {self.gross!r}."
            )
        object.__setattr__(self, "gross", fgross)

        if self.max_abs is not None:
            if isinstance(self.max_abs, bool) or not isinstance(self.max_abs, int | float):
                raise InvalidExprError(
                    f"scale(max_abs=...) requires a positive float or None, got {self.max_abs!r}."
                )
            fmax = float(self.max_abs)
            if not math.isfinite(fmax) or fmax <= 0.0:
                raise InvalidExprError(
                    f"scale(max_abs=...) requires finite max_abs > 0, got {self.max_abs!r}."
                )
            object.__setattr__(self, "max_abs", fmax)

    @property
    def dtype(self) -> ExprDType:
        if self.op in (CsOp.TOP, CsOp.BOTTOM):
            return ExprDType.BOOL
        return ExprDType.FLOAT

    def is_cs_node(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            op=self.op,
            operand=self.operand.rebind_symbol(symbol),
            pct=self.pct,
            p=self.p,
            k=self.k,
            gross=self.gross,
            max_abs=self.max_abs,
        )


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
        if not np.any(free) or rem_gross == 0.0:
            w[~pinned] = 0.0
            break
        free_l1 = float(np.sum(np.abs(active[free])))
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
            if n_valid == 0:
                return out_bool
            active = vals[valid]
            valid_idx = np.flatnonzero(valid)
            take = min(node.k, n_valid)
            key = -active if node.op is CsOp.TOP else active
            order = np.argsort(key, kind="mergesort")
            out_bool[valid_idx[order[:take]]] = True
            return out_bool

        case CsOp.SCALE:
            out_scale = np.zeros(n_total, dtype=np.float64)
            if n_valid == 0:
                return out_scale
            out_scale[valid] = _scale_waterfill_1d(
                vals[valid],
                gross=node.gross,
                max_abs=node.max_abs,
            )
            return out_scale

        case CsOp.RANK:
            out_rank = np.full(n_total, np.nan, dtype=np.float64)
            if n_valid == 0:
                return out_rank
            out_rank[valid] = _rank_average_ties_1d(vals[valid], pct=node.pct)
            return out_rank

        case CsOp.DEMEAN:
            out_demean = np.full(n_total, np.nan, dtype=np.float64)
            if n_valid == 0:
                return out_demean
            active = vals[valid]
            out_demean[valid] = active - float(np.mean(active))
            return out_demean

        case CsOp.ZSCORE:
            out_z = np.full(n_total, np.nan, dtype=np.float64)
            if n_valid == 0:
                return out_z
            if n_valid == 1:
                out_z[valid] = 0.0
                return out_z
            active = vals[valid]
            if float(np.ptp(active)) == 0.0:
                out_z[valid] = 0.0
                return out_z
            mean = float(np.mean(active))
            std = float(np.std(active, ddof=1))
            if not math.isfinite(std) or std == 0.0:
                out_z[valid] = 0.0
                return out_z
            out_z[valid] = (active - mean) / std
            return out_z

        case CsOp.WINSORIZE:
            out_win = np.full(n_total, np.nan, dtype=np.float64)
            if n_valid == 0:
                return out_win
            active = vals[valid]
            if node.p == 0.0 or n_valid == 1:
                out_win[valid] = active
                return out_win
            lo, hi = np.quantile(active, [node.p, 1.0 - node.p])
            out_win[valid] = np.clip(active, float(lo), float(hi))
            return out_win


register_cs_factory(CrossSection)

__all__ = [
    "CrossSection",
    "CsExpr",
    "CsOp",
    "eval_cs_op",
]
