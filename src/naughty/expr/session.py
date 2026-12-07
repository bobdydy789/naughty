"""DST-aware causal intraday session range AST nodes and builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

import numpy as np

from naughty.expr._tz_clock import (
    _ALL_WEEKDAYS_MASK,
    _EPOCH_ORDINAL,
    _as_1d_int64,
    _build_weekday_mask,
    _dt_sec_of_day,
    _exact_local_dt,
    _fast_local_clock,
    _fast_local_clock_array,
    _normalize_weekdays,
)
from naughty.expr.ast import Expr, ExprDType, TimeframeExpr, high, low, require_float_expr
from naughty.expr.errors import InvalidExprError
from naughty.expr.validation import parse_clock_time_sec, resolve_zoneinfo

if TYPE_CHECKING:
    from collections.abc import Sequence
    from zoneinfo import ZoneInfo

type SessionRangeFieldLiteral = Literal["high", "low", "mid", "width"]

_SESSION_RANGE_FIELDS: Final[tuple[SessionRangeFieldLiteral, ...]] = (
    "high",
    "low",
    "mid",
    "width",
)
_NO_SESSION: Final[int] = -1_000_000_000


@dataclass(frozen=True, slots=True)
class _CompiledSessionRange:
    zone: ZoneInfo
    start_sec: int
    end_sec: int
    wraps_midnight: bool
    weekday_mask: int  # 7-bit mask (0x7F = all days)


@lru_cache(maxsize=512)
def _compile_session_range_key(
    tz: str,
    start: str,
    end: str,
    weekdays: tuple[int, ...] | None,
) -> _CompiledSessionRange:
    _, start_sec = parse_clock_time_sec(start)
    _, end_sec = parse_clock_time_sec(end)
    return _CompiledSessionRange(
        zone=resolve_zoneinfo(tz),
        start_sec=start_sec,
        end_sec=end_sec,
        wraps_midnight=start_sec > end_sec,
        weekday_mask=_build_weekday_mask(weekdays),
    )


def _session_id_for_local_clock(
    comp: _CompiledSessionRange,
    day_num: int,
    sec_of_day: int,
) -> int:
    """Return session anchor day ordinal if inside the session, else ``_NO_SESSION``.

    For midnight-wrapping windows (``start > end``), ``sec_of_day >= start`` anchors to ``day_num``
    and ``sec_of_day <= end`` anchors to ``day_num - 1``; optional ``weekdays`` filter checks the
    anchor weekday ``(session_id + 3) % 7``.
    """
    if comp.wraps_midnight:
        if sec_of_day >= comp.start_sec:
            session_id = day_num
        elif sec_of_day <= comp.end_sec:
            session_id = day_num - 1
        else:
            return _NO_SESSION
    elif comp.start_sec <= sec_of_day <= comp.end_sec:
        session_id = day_num
    else:
        return _NO_SESSION

    if comp.weekday_mask != _ALL_WEEKDAYS_MASK and not (
        (comp.weekday_mask >> ((session_id + 3) % 7)) & 1
    ):
        return _NO_SESSION
    return session_id


@dataclass(frozen=True, slots=True, eq=False)
class SessionRangeNode(Expr[float]):
    """Shared O(1) stateful CSE root computing causal session ``(high, low, mid, width)``."""

    tz: str
    start: str
    end: str
    weekdays: tuple[int, ...] | None = None
    high_expr: Expr[float] = high
    low_expr: Expr[float] = low
    _compiled: _CompiledSessionRange | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        resolve_zoneinfo(self.tz)
        object.__setattr__(self, "start", parse_clock_time_sec(self.start)[0])
        object.__setattr__(self, "end", parse_clock_time_sec(self.end)[0])
        if self.weekdays is not None:
            object.__setattr__(
                self,
                "weekdays",
                _normalize_weekdays(self.weekdays, context="SessionRangeNode.weekdays"),
            )
        require_float_expr(self.high_expr, "SessionRangeNode.high_expr")
        require_float_expr(self.low_expr, "SessionRangeNode.low_expr")
        self._get_compiled()

    def _get_compiled(self) -> _CompiledSessionRange:
        comp = self._compiled
        if comp is None:
            comp = _compile_session_range_key(self.tz, self.start, self.end, self.weekdays)
            object.__setattr__(self, "_compiled", comp)
        return comp

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high_expr, self.low_expr)

    def output_fields(self) -> tuple[SessionRangeFieldLiteral, ...]:
        """Return valid scalar output field names emitted by this session range node."""
        return _SESSION_RANGE_FIELDS

    def _evaluate_exact_session_id(self, ts_event_ns: int, comp: _CompiledSessionRange) -> int:
        dt_local = _exact_local_dt(comp.zone, ts_event_ns)
        return _session_id_for_local_clock(
            comp, dt_local.date().toordinal() - _EPOCH_ORDINAL, _dt_sec_of_day(dt_local)
        )

    def evaluate_session_id_ns(self, ts_event_ns: int) -> int:
        """Return session anchor day ordinal for bar close ``ts_event_ns``, or ``_NO_SESSION``."""
        comp = self._get_compiled()
        local = _fast_local_clock(comp.zone, ts_event_ns)
        if local is not None:
            return _session_id_for_local_clock(comp, local[0], local[1])
        return self._evaluate_exact_session_id(ts_event_ns, comp)

    def evaluate_session_id_ns_array(self, ts_ns: np.ndarray) -> np.ndarray:
        """Vectorized session-id evaluation over 1D ``int64`` ns timestamps matching scalar path."""
        arr = _as_1d_int64(ts_ns, "evaluate_session_id_ns_array")
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.int64)

        comp = self._get_compiled()
        day_num, sec_of_day, fast_ok = _fast_local_clock_array(comp.zone, arr)

        if comp.wraps_midnight:
            out = np.where(
                sec_of_day >= comp.start_sec,
                day_num,
                np.where(sec_of_day <= comp.end_sec, day_num - 1, _NO_SESSION),
            )
        else:
            in_win = (sec_of_day >= comp.start_sec) & (sec_of_day <= comp.end_sec)
            out = np.where(in_win, day_num, _NO_SESSION)

        if comp.weekday_mask != _ALL_WEEKDAYS_MASK:
            wd_ok = (out != _NO_SESSION) & (((comp.weekday_mask >> ((out + 3) % 7)) & 1) != 0)
            out = np.where(wd_ok, out, _NO_SESSION)

        out = np.asarray(out, dtype=np.int64)
        if not bool(fast_ok.all()):
            for idx in np.flatnonzero(~fast_ok).tolist():
                out[idx] = self._evaluate_exact_session_id(int(arr[idx]), comp)
        return out


@dataclass(frozen=True, slots=True, eq=False)
class SessionRangeFieldExpr(Expr[float]):
    """Zero-lag scalar projection of ``field_name`` from a shared ``SessionRangeNode`` CSE root."""

    root: SessionRangeNode
    field_name: SessionRangeFieldLiteral

    def __post_init__(self) -> None:
        if not isinstance(self.root, SessionRangeNode):
            raise InvalidExprError(
                f"SessionRangeFieldExpr root must be a SessionRangeNode, "
                f"got {type(self.root).__name__}."
            )
        if self.field_name not in _SESSION_RANGE_FIELDS:
            raise InvalidExprError(
                f"Invalid SessionRangeFieldExpr field {self.field_name!r}; "
                f"expected one of {_SESSION_RANGE_FIELDS}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.root,)


def _rebind_session_range_fields(
    exprs: tuple[Expr[float], ...],
    symbol: str,
) -> tuple[Expr[float], ...]:
    """Rebind session-range struct fields to ``symbol`` while preserving their shared CSE root."""
    tf_name: str | None = None
    inner = exprs
    if all(isinstance(e, TimeframeExpr) for e in exprs):
        tf_exprs = cast("tuple[TimeframeExpr[float], ...]", exprs)
        if len({e.timeframe for e in tf_exprs}) == 1:
            tf_name = tf_exprs[0].timeframe
            inner = tuple(e.operand for e in tf_exprs)
    if all(isinstance(e, SessionRangeFieldExpr) for e in inner):
        sr_exprs = cast("tuple[SessionRangeFieldExpr, ...]", inner)
        root = sr_exprs[0].root
        if all(e.root is root for e in sr_exprs[1:]):
            bound_root = root.on(symbol)
            rebound: tuple[Expr[float], ...] = tuple(
                SessionRangeFieldExpr(bound_root, e.field_name) for e in sr_exprs
            )
            return (
                tuple(TimeframeExpr(e, tf_name) for e in rebound)
                if tf_name is not None
                else rebound
            )
    return tuple(e.on(symbol) for e in exprs)


class SessionRangeOutput(NamedTuple):
    """Named multi-output struct ``(high, low, mid, width)`` for causal intraday session ranges."""

    high: Expr[float]
    low: Expr[float]
    mid: Expr[float]
    width: Expr[float]

    def on(self, symbol: str) -> SessionRangeOutput:
        """Scope all unbound leaves in ``(high, low, mid, width)`` to ``symbol``."""
        return self._make(_rebind_session_range_fields(self, symbol))

    def tf(self, timeframe: str) -> SessionRangeOutput:
        """Evaluate all session range outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


def session_range(
    tz: str,
    start: str,
    end: str,
    *,
    weekdays: Sequence[int] | None = None,
    high_expr: Expr[float] | None = None,
    low_expr: Expr[float] | None = None,
) -> SessionRangeOutput:
    """Build a causal O(1) intraday session range ``SessionRangeOutput(high, low, mid, width)``.

    Bounds ``start`` and ``end`` are inclusive against each bar's close timestamp ``ts_event``
    (matching ``in_session(...)``). Entering a new session anchor day resets accumulators; leaving
    the session latches and holds the completed ``(high, low, mid, width)`` until the next session.
    """
    root = SessionRangeNode(
        tz=tz,
        start=start,
        end=end,
        weekdays=_normalize_weekdays(weekdays, context="session_range(weekdays=...)"),
        high_expr=high
        if high_expr is None
        else require_float_expr(high_expr, "session_range high_expr"),
        low_expr=low
        if low_expr is None
        else require_float_expr(low_expr, "session_range low_expr"),
    )
    return SessionRangeOutput(*(SessionRangeFieldExpr(root, f) for f in _SESSION_RANGE_FIELDS))


__all__ = [
    "SessionRangeFieldExpr",
    "SessionRangeFieldLiteral",
    "SessionRangeNode",
    "SessionRangeOutput",
    "session_range",
]
