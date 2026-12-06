"""DST-aware session clock predicate AST node and vectorized evaluator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Final

import numpy as np

from naughty.expr.ast import Expr, ExprDType
from naughty.expr.errors import InvalidExprError
from naughty.expr.validation import parse_clock_time_sec, resolve_zoneinfo

if TYPE_CHECKING:
    from zoneinfo import ZoneInfo

_NS_PER_SEC: Final[int] = 1_000_000_000
_SAFE_NS_UPPER: Final[int] = 4_600_000_000_000_000_000  # ~year 2115 (exact float64 whole-sec ns)
_SUBSEC_ROUNDING_GUARD_NS: Final[int] = 999_999_000
_SECONDS_PER_HOUR: Final[int] = 3_600
_SECONDS_PER_DAY: Final[int] = 86_400
_HALF_HOUR_SECONDS: Final[int] = 1_800
_ALL_WEEKDAYS_MASK: Final[int] = 0x7F
_SUNDAY_WEEKDAY: Final[int] = 6


@lru_cache(maxsize=65_536)
def _get_hour_utc_offset(zone: ZoneInfo, hour_bucket: int) -> int | None:
    """Return whole-second UTC offset for ``hour_bucket``, or ``None`` across DST transitions."""
    t_lo = hour_bucket * _SECONDS_PER_HOUR
    off_lo = datetime.fromtimestamp(t_lo, tz=UTC).astimezone(zone).utcoffset()
    off_hi = (
        datetime.fromtimestamp(t_lo + _SECONDS_PER_HOUR - 1, tz=UTC).astimezone(zone).utcoffset()
    )
    if off_lo is not None and off_lo == off_hi and off_lo.microseconds == 0:
        return int(off_lo.total_seconds())
    return None


@dataclass(frozen=True, slots=True)
class _CompiledSessionClock:
    zone: ZoneInfo
    start_sec: int
    end_sec: int
    wraps_midnight: bool
    exclude_secs: tuple[tuple[int, int, bool], ...]
    sunday_start_sec: int | None
    skip_half_hour: bool
    weekday_mask: int  # 7-bit mask (0x7F = all days)


@lru_cache(maxsize=512)
def _compile_session_clock_key(
    tz: str,
    start: str,
    end: str,
    exclude: tuple[tuple[str, str], ...],
    sunday_start: str | None,
    skip_half_hour: bool,
    weekdays: tuple[int, ...] | None,
) -> _CompiledSessionClock:
    zone = resolve_zoneinfo(tz)
    _, start_sec = parse_clock_time_sec(start)
    _, end_sec = parse_clock_time_sec(end)
    excl_secs = tuple(
        (lo_sec, hi_sec, lo_sec > hi_sec)
        for lo_s, hi_s in exclude
        for _, lo_sec in (parse_clock_time_sec(lo_s),)
        for _, hi_sec in (parse_clock_time_sec(hi_s),)
    )
    sun_sec = parse_clock_time_sec(sunday_start)[1] if sunday_start is not None else None
    if weekdays is None:
        wmask = _ALL_WEEKDAYS_MASK
    else:
        wmask = 0
        for d in weekdays:
            wmask |= 1 << d
    return _CompiledSessionClock(
        zone=zone,
        start_sec=start_sec,
        end_sec=end_sec,
        wraps_midnight=start_sec > end_sec,
        exclude_secs=excl_secs,
        sunday_start_sec=sun_sec,
        skip_half_hour=skip_half_hour,
        weekday_mask=wmask,
    )


def _compile_session_clock(expr: SessionClockExpr) -> _CompiledSessionClock:
    return _compile_session_clock_key(
        expr.tz,
        expr.start,
        expr.end,
        expr.exclude,
        expr.sunday_start,
        expr.skip_half_hour,
        expr.weekdays,
    )


def _matches_local_session_window(
    comp: _CompiledSessionClock,
    wd: int,
    sec_of_day: int,
) -> bool:
    """Evaluate weekday, session bounds, Sunday open, and exclusion ranges for a local clock."""
    if not ((comp.weekday_mask >> wd) & 1):
        return False

    if comp.wraps_midnight:
        if not (sec_of_day >= comp.start_sec or sec_of_day <= comp.end_sec):
            return False
    elif not (comp.start_sec <= sec_of_day <= comp.end_sec):
        return False

    if (
        comp.sunday_start_sec is not None
        and wd == _SUNDAY_WEEKDAY
        and sec_of_day < comp.sunday_start_sec
    ):
        return False

    for lo_sec, hi_sec, wraps in comp.exclude_secs:
        if wraps:
            if sec_of_day >= lo_sec or sec_of_day < hi_sec:
                return False
        elif lo_sec <= sec_of_day < hi_sec:
            return False

    return True


def _resolve_unique_hour_offsets(
    zone: ZoneInfo,
    hours: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-element UTC offsets and fast-path validity flags for an array of UTC hours."""
    u_hours, inv = np.unique(hours, return_inverse=True)
    n_uh = u_hours.shape[0]
    u_offs = np.empty(n_uh, dtype=np.int64)
    u_ok = np.ones(n_uh, dtype=np.bool_)
    for idx, h_val in enumerate(u_hours.tolist()):
        off = _get_hour_utc_offset(zone, h_val)
        if off is None:
            u_ok[idx] = False
            u_offs[idx] = 0
        else:
            u_offs[idx] = off
    return u_offs[inv], u_ok[inv]


@dataclass(frozen=True, slots=True, eq=False)
class SessionClockExpr(Expr[bool]):
    """DST-aware session window predicate evaluated causally from bar ``ts_event``."""

    tz: str = "America/New_York"
    start: str = "17:00"
    end: str = "09:24"
    exclude: tuple[tuple[str, str], ...] = ()
    sunday_start: str | None = None
    skip_half_hour: bool = False
    weekdays: tuple[int, ...] | None = None
    _compiled: _CompiledSessionClock | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        resolve_zoneinfo(self.tz)
        canon_start, _ = parse_clock_time_sec(self.start)
        canon_end, _ = parse_clock_time_sec(self.end)
        object.__setattr__(self, "start", canon_start)
        object.__setattr__(self, "end", canon_end)

        norm_excl: list[tuple[str, str]] = []
        for item in self.exclude:
            if not isinstance(item, tuple) or len(item) != 2:
                raise InvalidExprError(
                    f"SessionClockExpr.exclude entries must be (start, end) pairs, got {item!r}."
                )
            lo_str, _ = parse_clock_time_sec(item[0])
            hi_str, _ = parse_clock_time_sec(item[1])
            norm_excl.append((lo_str, hi_str))
        object.__setattr__(self, "exclude", tuple(norm_excl))

        if self.sunday_start is not None:
            canon_sun, _ = parse_clock_time_sec(self.sunday_start)
            object.__setattr__(self, "sunday_start", canon_sun)

        if not isinstance(self.skip_half_hour, bool):
            raise InvalidExprError(f"skip_half_hour must be a bool, got {self.skip_half_hour!r}.")

        if self.weekdays is not None:
            norm_days: list[int] = []
            for d in self.weekdays:
                if isinstance(d, bool) or not isinstance(d, int) or not (0 <= d <= 6):
                    raise InvalidExprError(
                        f"weekdays entries must be ints in 0..6 (Mon..Sun), got {d!r}."
                    )
                if d not in norm_days:
                    norm_days.append(d)
            if not norm_days:
                raise InvalidExprError("weekdays cannot be empty when specified.")
            object.__setattr__(self, "weekdays", tuple(sorted(norm_days)))

        object.__setattr__(self, "_compiled", _compile_session_clock(self))

    def _get_compiled(self) -> _CompiledSessionClock:
        comp = self._compiled
        if comp is None:
            comp = _compile_session_clock(self)
            object.__setattr__(self, "_compiled", comp)
        return comp

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def _evaluate_exact_datetime(
        self,
        ts_event_ns: int,
        tf_ns: int,
        comp: _CompiledSessionClock,
    ) -> bool:
        zone = comp.zone
        dt_local = datetime.fromtimestamp(ts_event_ns / float(_NS_PER_SEC), tz=UTC).astimezone(zone)
        sec_of_day = dt_local.hour * _SECONDS_PER_HOUR + dt_local.minute * 60 + dt_local.second
        if not _matches_local_session_window(comp, dt_local.weekday(), sec_of_day):
            return False

        if comp.skip_half_hour:
            open_ns = ts_event_ns - tf_ns if tf_ns > 0 else ts_event_ns
            dt_open = datetime.fromtimestamp(open_ns / float(_NS_PER_SEC), tz=UTC).astimezone(zone)
            if (dt_open.minute % 30) == 0 and dt_open.second == 0:
                return False

        return True

    def evaluate_ts_ns(self, ts_event_ns: int, tf_ns: int = 0) -> bool:
        """Evaluate this DST-aware session clock causally for bar close ``ts_event_ns``."""
        comp = self._get_compiled()
        if (
            0 <= ts_event_ns <= _SAFE_NS_UPPER
            and (ts_event_ns % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS
        ):
            ts_sec = ts_event_ns // _NS_PER_SEC
            off = _get_hour_utc_offset(comp.zone, ts_sec // _SECONDS_PER_HOUR)
            if off is not None:
                day_num, sec_of_day = divmod(ts_sec + off, _SECONDS_PER_DAY)
                wd = (day_num + 3) % 7
                if not _matches_local_session_window(comp, wd, sec_of_day):
                    return False

                if comp.skip_half_hour:
                    open_ns = ts_event_ns - tf_ns if tf_ns > 0 else ts_event_ns
                    if (
                        0 <= open_ns <= _SAFE_NS_UPPER
                        and (open_ns % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS
                    ):
                        open_sec = open_ns // _NS_PER_SEC
                        open_off = _get_hour_utc_offset(comp.zone, open_sec // _SECONDS_PER_HOUR)
                        if open_off is not None:
                            return (open_sec + open_off) % _HALF_HOUR_SECONDS != 0
                    return self._evaluate_exact_datetime(ts_event_ns, tf_ns, comp)
                return True

        return self._evaluate_exact_datetime(ts_event_ns, tf_ns, comp)

    def evaluate_ts_ns_array(self, ts_ns: np.ndarray, bar_tf_ns: int = 0) -> np.ndarray:
        """Vectorized evaluation over 1D ``int64`` ns timestamps matching ``evaluate_ts_ns``."""
        arr = (
            ts_ns
            if (type(ts_ns) is np.ndarray and ts_ns.dtype == np.int64)
            else np.asarray(ts_ns, dtype=np.int64)
        )
        if arr.ndim != 1:
            raise ValueError(f"evaluate_ts_ns_array requires a 1D array, got shape {arr.shape}.")
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.bool_)

        comp = self._get_compiled()
        zone = comp.zone

        safe = (
            (arr >= 0) & (arr <= _SAFE_NS_UPPER) & ((arr % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS)
        )
        ts_sec = arr // _NS_PER_SEC
        offs, ok = _resolve_unique_hour_offsets(zone, ts_sec // _SECONDS_PER_HOUR)

        fast_ok = safe & ok
        local_sec = ts_sec + offs
        day_num = local_sec // _SECONDS_PER_DAY
        sec_of_day = local_sec - day_num * _SECONDS_PER_DAY
        wd = (day_num + 3) % 7

        if comp.wraps_midnight:
            res = (sec_of_day >= comp.start_sec) | (sec_of_day <= comp.end_sec)
        else:
            res = (sec_of_day >= comp.start_sec) & (sec_of_day <= comp.end_sec)

        if comp.weekday_mask != _ALL_WEEKDAYS_MASK:
            res &= ((comp.weekday_mask >> wd) & 1) != 0

        if comp.sunday_start_sec is not None:
            res &= ~((wd == _SUNDAY_WEEKDAY) & (sec_of_day < comp.sunday_start_sec))

        for lo_sec, hi_sec, wraps in comp.exclude_secs:
            if wraps:
                res &= ~((sec_of_day >= lo_sec) | (sec_of_day < hi_sec))
            else:
                res &= ~((sec_of_day >= lo_sec) & (sec_of_day < hi_sec))

        if comp.skip_half_hour:
            open_arr = arr - bar_tf_ns if bar_tf_ns > 0 else arr
            open_safe = (
                (open_arr >= 0)
                & (open_arr <= _SAFE_NS_UPPER)
                & ((open_arr % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS)
            )
            open_sec = open_arr // _NS_PER_SEC
            open_offs, open_ok = _resolve_unique_hour_offsets(zone, open_sec // _SECONDS_PER_HOUR)
            fast_ok &= open_safe & open_ok
            res &= ((open_sec + open_offs) % _HALF_HOUR_SECONDS) != 0

        if not bool(fast_ok.all()):
            for idx in np.flatnonzero(~fast_ok).tolist():
                res[idx] = self._evaluate_exact_datetime(int(arr[idx]), bar_tf_ns, comp)
        return res


def in_session(
    tz: str = "America/New_York",
    start: str = "17:00",
    end: str = "09:24",
    *,
    exclude: Sequence[tuple[str, str] | str] = (),
    sunday_start: str | None = None,
    skip_half_hour: bool = False,
    weekdays: Sequence[int] | None = None,
) -> SessionClockExpr:
    """Build a DST-aware ``Expr[bool]`` session clock evaluated causally from bar ``ts_event``.

    ``exclude`` accepts ``(start, end)`` 2-tuples or ``'HH:MM-HH:MM'`` strings.
    """
    if isinstance(exclude, str | bytes):
        raise InvalidExprError(
            "in_session(exclude=...) must be a sequence of (start, end) pairs or 'HH:MM-HH:MM' "
            f"strings, not a bare {type(exclude).__name__}."
        )
    parsed_excl: list[tuple[str, str]] = []
    for item in exclude:
        if isinstance(item, str):
            parts = item.split("-")
            if len(parts) != 2:
                raise InvalidExprError(
                    f"Invalid exclude range string {item!r}; expected 'HH:MM-HH:MM'."
                )
            parsed_excl.append((parts[0].strip(), parts[1].strip()))
        elif isinstance(item, Sequence) and len(item) == 2:
            parsed_excl.append((str(item[0]), str(item[1])))
        else:
            raise InvalidExprError(
                f"Invalid exclude entry {item!r}; expected (start, end) pair or 'HH:MM-HH:MM'."
            )
    days_tup = tuple(weekdays) if weekdays is not None else None
    return SessionClockExpr(
        tz=tz,
        start=start,
        end=end,
        exclude=tuple(parsed_excl),
        sunday_start=sunday_start,
        skip_half_hour=skip_half_hour,
        weekdays=days_tup,
    )


__all__ = [
    "SessionClockExpr",
    "in_session",
]
