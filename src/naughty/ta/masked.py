"""Masked rolling statistics and weekday mask helpers built on ``@indicator`` (``UdfExpr``)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from naughty.expr import (
    Expr,
    InvalidExprError,
    in_session,
    require_bool_expr,
    require_bool_flag,
    require_ddof,
    require_float_expr,
    require_int_ge,
    resolve_zoneinfo,
    when,
)
from naughty.ta.nodes import indicator

if TYPE_CHECKING:
    from collections.abc import Callable

_MASKED_OPS: Final[dict[str, Callable[[np.ndarray], Any]]] = {
    "mean": np.mean,
    "sum": np.sum,
    "max": np.max,
    "min": np.min,
}


@indicator(window="lookback", min_periods="period")
def _masked_stat_udf(
    values: np.ndarray,
    mask: np.ndarray,
    *,
    op: str,
    period: int,
    lookback: int,
    ddof: int = 0,
) -> float:
    del lookback
    valid = values[mask > 0.5]
    if valid.size < period:
        return math.nan
    tail = valid[-period:]
    return float(np.std(tail, ddof=ddof) if op == "std" else _MASKED_OPS[op](tail))


def _masked_stat(
    op: str,
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    lookback: int | None,
    min_period: int = 1,
    ddof: int = 0,
) -> Expr[float]:
    src = require_float_expr(source, f"masked_{op}.source")
    cond = require_bool_expr(where, f"masked_{op}.where")
    p = require_int_ge(period, "period", min_period)
    lb = max(p * 2, p + 14) if lookback is None else require_int_ge(lookback, "lookback", p)
    # ``(x - x) == 0.0`` is True iff ``x`` is finite (filters NaN, +inf, and -inf).
    valid_mask = cond & ((src - src) == 0.0)
    safe_src = when(valid_mask, src).otherwise(0.0)
    return _masked_stat_udf(
        safe_src, valid_mask.as_float(), op=op, period=p, lookback=lb, ddof=ddof
    )


def masked_mean(
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    lookback: int | None = None,
) -> Expr[float]:
    """Causal rolling mean over the latest ``period`` finite samples where ``where`` is ``True``.

    Scans at most ``lookback`` total bars (default ``max(period * 2, period + 14)``; emits ``NaN``
    when fewer than ``period`` valid samples fall within that window).
    """
    return _masked_stat("mean", source, where, period, lookback=lookback)


def masked_sum(
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    lookback: int | None = None,
) -> Expr[float]:
    """Causal rolling sum over the latest ``period`` finite samples where ``where`` is ``True``."""
    return _masked_stat("sum", source, where, period, lookback=lookback)


def masked_std(
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    ddof: int = 1,
    lookback: int | None = None,
) -> Expr[float]:
    """Causal rolling std over the latest ``period`` finite samples where ``where`` is ``True``."""
    checked_ddof = require_ddof(ddof, "masked_std")
    return _masked_stat(
        "std",
        source,
        where,
        period,
        lookback=lookback,
        min_period=2 if checked_ddof == 1 else 1,
        ddof=checked_ddof,
    )


def masked_max(
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    lookback: int | None = None,
) -> Expr[float]:
    """Causal rolling max over the latest ``period`` finite samples where ``where`` is ``True``."""
    return _masked_stat("max", source, where, period, lookback=lookback)


def masked_min(
    source: Expr[float],
    where: Expr[bool],
    period: int,
    *,
    lookback: int | None = None,
) -> Expr[float]:
    """Causal rolling min over the latest ``period`` finite samples where ``where`` is ``True``."""
    return _masked_stat("min", source, where, period, lookback=lookback)


def weekday_mask(tz: str = "UTC", *, closed_bar: bool = True) -> Expr[bool]:
    """Return an ``Expr[bool]`` selecting Monday-Friday bars for 24/7 perps.

    When ``closed_bar=True`` (default, matching UTC ``1d`` bars closing at ``00:00Z``), requires
    ``tz='UTC'`` and selects UTC close weekdays ``(1..5)``; when ``closed_bar=False``, selects
    local weekdays ``(0..4)`` in ``tz``.
    """
    checked_closed = require_bool_flag(closed_bar, "closed_bar")
    resolve_zoneinfo(tz)
    if checked_closed and tz != "UTC":
        raise InvalidExprError(
            f"weekday_mask(tz={tz!r}, closed_bar=True) is only valid for tz='UTC' because "
            "naughty .tf('1d') bars close at 00:00:00Z; pass closed_bar=False for non-UTC "
            "timezones or intraday bars."
        )
    days = (1, 2, 3, 4, 5) if checked_closed else (0, 1, 2, 3, 4)
    return in_session(tz=tz, start="00:00", end="23:59:59", weekdays=days)


__all__ = [
    "masked_max",
    "masked_mean",
    "masked_min",
    "masked_std",
    "masked_sum",
    "weekday_mask",
]
