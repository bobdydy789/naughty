"""DST-aware session clock predicate AST node and vectorized evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Final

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
    _is_non_str_seq,
    _is_strict_int,
    _normalize_weekdays,
)
from naughty.expr.ast import Expr, ExprDType
from naughty.expr.errors import InvalidExprError
from naughty.expr.validation import parse_clock_time_sec, require_bool_flag, resolve_zoneinfo

if TYPE_CHECKING:
    from collections.abc import Sequence
    from zoneinfo import ZoneInfo

_HALF_HOUR_SECONDS: Final[int] = 1_800
_SUNDAY_WEEKDAY: Final[int] = 6
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH_DAY_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{1,2})-(\d{1,2})$")


@lru_cache(maxsize=65_536)
def _day_num_to_month_day(day_num: int) -> tuple[int, int]:
    """Convert Unix local ``day_num`` (days since 1970-01-01) to Gregorian ``(month, day)``."""
    d = date.fromordinal(day_num + _EPOCH_ORDINAL)
    return (d.month, d.day)


def _parse_single_exclude_date(
    item: object,
    *,
    allow_tuple: bool,
    context: str,
) -> tuple[int, int, int]:
    if isinstance(item, datetime):
        raise InvalidExprError(
            f"{context} entries must be 'YYYY-MM-DD' strings or datetime.date (not datetime), "
            f"got {item!r}."
        )
    if isinstance(item, date):
        return (item.year, item.month, item.day)
    if isinstance(item, str):
        raw = item.strip()
        if _ISO_DATE_RE.match(raw) is None:
            raise InvalidExprError(
                f"Invalid {context} entry {item!r}; expected 'YYYY-MM-DD' or datetime.date."
            )
        try:
            parsed = date.fromisoformat(raw)
        except ValueError as exc:
            raise InvalidExprError(f"Invalid {context} date {item!r}: {exc}.") from exc
        return (parsed.year, parsed.month, parsed.day)
    if allow_tuple and isinstance(item, tuple) and len(item) == 3:
        y_raw, m_raw, d_raw = item
        if not (_is_strict_int(y_raw) and _is_strict_int(m_raw) and _is_strict_int(d_raw)):
            raise InvalidExprError(
                f"Invalid {context} tuple {item!r}; expected (year, month, day) integers."
            )
        try:
            parsed = date(y_raw, m_raw, d_raw)
        except ValueError as exc:
            raise InvalidExprError(f"Invalid {context} date {item!r}: {exc}.") from exc
        return (parsed.year, parsed.month, parsed.day)
    raise InvalidExprError(
        f"Invalid {context} entry {item!r}; expected 'YYYY-MM-DD' or datetime.date."
    )


def _normalize_exclude_dates(
    raw: object,
    *,
    allow_tuple: bool,
    context: str,
) -> tuple[tuple[int, int, int], ...]:
    if not _is_non_str_seq(raw):
        raise InvalidExprError(
            f"{context} must be a sequence of 'YYYY-MM-DD' strings or datetime.date, "
            f"not {type(raw).__name__}."
        )
    return tuple(
        sorted(
            {
                _parse_single_exclude_date(item, allow_tuple=allow_tuple, context=context)
                for item in raw
            }
        )
    )


def _parse_single_exclude_month_day(item: object, *, context: str) -> tuple[int, int]:
    if isinstance(item, str):
        match = _MONTH_DAY_RE.match(item.strip())
        if match is None:
            raise InvalidExprError(
                f"Invalid {context} entry {item!r}; expected (month, day) pair or 'MM-DD'."
            )
        month, day = int(match.group(1)), int(match.group(2))
    elif _is_non_str_seq(item) and len(item) == 2:
        m_raw, d_raw = item[0], item[1]
        if not (_is_strict_int(m_raw) and _is_strict_int(d_raw)):
            raise InvalidExprError(
                f"Invalid {context} entry {item!r}; expected (month, day) integers."
            )
        month, day = m_raw, d_raw
    else:
        raise InvalidExprError(
            f"Invalid {context} entry {item!r}; expected (month, day) pair or 'MM-DD'."
        )
    try:
        date(2000, month, day)
    except ValueError as exc:
        raise InvalidExprError(f"Invalid {context} month/day {item!r}: {exc}.") from exc
    return (month, day)


def _normalize_exclude_month_days(raw: object, *, context: str) -> tuple[tuple[int, int], ...]:
    if not _is_non_str_seq(raw):
        raise InvalidExprError(
            f"{context} must be a sequence of (month, day) pairs or 'MM-DD' strings, "
            f"not {type(raw).__name__}."
        )
    return tuple(sorted({_parse_single_exclude_month_day(item, context=context) for item in raw}))


@dataclass(frozen=True, slots=True)
class _CompiledSessionClock:
    zone: ZoneInfo
    start_sec: int
    end_sec: int
    wraps_midnight: bool
    exclude_secs: tuple[tuple[int, int, bool], ...]
    exclude_day_nums: frozenset[int]
    exclude_month_days_set: frozenset[tuple[int, int]]
    sunday_start_sec: int | None
    skip_half_hour: bool
    weekday_mask: int  # 7-bit mask (0x7F = all days)


@lru_cache(maxsize=512)
def _compile_session_clock_key(
    tz: str,
    start: str,
    end: str,
    exclude: tuple[tuple[str, str], ...],
    exclude_dates: tuple[tuple[int, int, int], ...],
    exclude_month_days: tuple[tuple[int, int], ...],
    sunday_start: str | None,
    skip_half_hour: bool,
    weekdays: tuple[int, ...] | None,
) -> _CompiledSessionClock:
    _, start_sec = parse_clock_time_sec(start)
    _, end_sec = parse_clock_time_sec(end)
    excl_secs = tuple(
        (lo := parse_clock_time_sec(lo_s)[1], hi := parse_clock_time_sec(hi_s)[1], lo > hi)
        for lo_s, hi_s in exclude
    )
    return _CompiledSessionClock(
        zone=resolve_zoneinfo(tz),
        start_sec=start_sec,
        end_sec=end_sec,
        wraps_midnight=start_sec > end_sec,
        exclude_secs=excl_secs,
        exclude_day_nums=frozenset(
            date(y, m, d).toordinal() - _EPOCH_ORDINAL for y, m, d in exclude_dates
        ),
        exclude_month_days_set=frozenset(exclude_month_days),
        sunday_start_sec=parse_clock_time_sec(sunday_start)[1]
        if sunday_start is not None
        else None,
        skip_half_hour=skip_half_hour,
        weekday_mask=_build_weekday_mask(weekdays),
    )


def _is_day_num_excluded(comp: _CompiledSessionClock, day_num: int) -> bool:
    return (bool(comp.exclude_day_nums) and day_num in comp.exclude_day_nums) or (
        bool(comp.exclude_month_days_set)
        and _day_num_to_month_day(day_num) in comp.exclude_month_days_set
    )


def _eval_excluded_days_array(day_num: np.ndarray, comp: _CompiledSessionClock) -> np.ndarray:
    u_days, inv = np.unique(day_num, return_inverse=True)
    u_excl = np.fromiter(
        (_is_day_num_excluded(comp, dn) for dn in u_days.tolist()),
        dtype=np.bool_,
        count=u_days.shape[0],
    )
    return u_excl[inv]


def _matches_local_session_window(
    comp: _CompiledSessionClock,
    wd: int,
    sec_of_day: int,
) -> bool:
    """Evaluate weekday, session bounds, Sunday open, and exclusion ranges for a local clock."""
    if not ((comp.weekday_mask >> wd) & 1):
        return False
    in_win = (
        sec_of_day >= comp.start_sec or sec_of_day <= comp.end_sec
        if comp.wraps_midnight
        else comp.start_sec <= sec_of_day <= comp.end_sec
    )
    if not in_win:
        return False
    if (
        comp.sunday_start_sec is not None
        and wd == _SUNDAY_WEEKDAY
        and sec_of_day < comp.sunday_start_sec
    ):
        return False
    for lo_sec, hi_sec, wraps in comp.exclude_secs:
        in_excl = (
            sec_of_day >= lo_sec or sec_of_day < hi_sec if wraps else lo_sec <= sec_of_day < hi_sec
        )
        if in_excl:
            return False
    return True


@dataclass(frozen=True, slots=True, eq=False)
class SessionClockExpr(Expr[bool]):
    """DST-aware session window predicate evaluated causally from bar ``ts_event``."""

    tz: str = "America/New_York"
    start: str = "17:00"
    end: str = "09:24"
    exclude: tuple[tuple[str, str], ...] = ()
    exclude_dates: tuple[tuple[int, int, int], ...] = ()
    exclude_month_days: tuple[tuple[int, int], ...] = ()
    sunday_start: str | None = None
    skip_half_hour: bool = False
    weekdays: tuple[int, ...] | None = None
    _compiled: _CompiledSessionClock | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        resolve_zoneinfo(self.tz)
        object.__setattr__(self, "start", parse_clock_time_sec(self.start)[0])
        object.__setattr__(self, "end", parse_clock_time_sec(self.end)[0])

        if not _is_non_str_seq(self.exclude):
            raise InvalidExprError(
                "SessionClockExpr.exclude must be a sequence of (start, end) pairs, "
                f"not {type(self.exclude).__name__}."
            )
        norm_excl: list[tuple[str, str]] = []
        for item in self.exclude:
            if not isinstance(item, tuple) or len(item) != 2:
                raise InvalidExprError(
                    f"SessionClockExpr.exclude entries must be (start, end) pairs, got {item!r}."
                )
            norm_excl.append((parse_clock_time_sec(item[0])[0], parse_clock_time_sec(item[1])[0]))
        object.__setattr__(self, "exclude", tuple(norm_excl))

        object.__setattr__(
            self,
            "exclude_dates",
            _normalize_exclude_dates(
                self.exclude_dates, allow_tuple=True, context="SessionClockExpr.exclude_dates"
            ),
        )
        object.__setattr__(
            self,
            "exclude_month_days",
            _normalize_exclude_month_days(
                self.exclude_month_days, context="SessionClockExpr.exclude_month_days"
            ),
        )
        if self.sunday_start is not None:
            object.__setattr__(self, "sunday_start", parse_clock_time_sec(self.sunday_start)[0])
        require_bool_flag(self.skip_half_hour, "skip_half_hour")
        if self.weekdays is not None:
            object.__setattr__(
                self,
                "weekdays",
                _normalize_weekdays(self.weekdays, context="SessionClockExpr.weekdays"),
            )
        self._get_compiled()

    def _get_compiled(self) -> _CompiledSessionClock:
        comp = self._compiled
        if comp is None:
            comp = _compile_session_clock_key(
                self.tz,
                self.start,
                self.end,
                self.exclude,
                self.exclude_dates,
                self.exclude_month_days,
                self.sunday_start,
                self.skip_half_hour,
                self.weekdays,
            )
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
        dt_local = _exact_local_dt(comp.zone, ts_event_ns)
        if _is_day_num_excluded(comp, dt_local.date().toordinal() - _EPOCH_ORDINAL):
            return False
        if not _matches_local_session_window(comp, dt_local.weekday(), _dt_sec_of_day(dt_local)):
            return False
        if comp.skip_half_hour:
            open_ns = ts_event_ns - tf_ns if tf_ns > 0 else ts_event_ns
            dt_open = _exact_local_dt(comp.zone, open_ns)
            if (dt_open.minute % 30) == 0 and dt_open.second == 0:
                return False
        return True

    def evaluate_ts_ns(self, ts_event_ns: int, tf_ns: int = 0) -> bool:
        """Evaluate this DST-aware session clock causally for bar close ``ts_event_ns``."""
        comp = self._get_compiled()
        local = _fast_local_clock(comp.zone, ts_event_ns)
        if local is not None:
            day_num, sec_of_day = local
            if _is_day_num_excluded(comp, day_num) or not _matches_local_session_window(
                comp, (day_num + 3) % 7, sec_of_day
            ):
                return False
            if not comp.skip_half_hour:
                return True
            open_ns = ts_event_ns - tf_ns if tf_ns > 0 else ts_event_ns
            open_local = _fast_local_clock(comp.zone, open_ns)
            if open_local is not None:
                return (open_local[1] % _HALF_HOUR_SECONDS) != 0
        return self._evaluate_exact_datetime(ts_event_ns, tf_ns, comp)

    def evaluate_ts_ns_array(self, ts_ns: np.ndarray, bar_tf_ns: int = 0) -> np.ndarray:
        """Vectorized evaluation over 1D ``int64`` ns timestamps matching ``evaluate_ts_ns``."""
        arr = _as_1d_int64(ts_ns, "evaluate_ts_ns_array")
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.bool_)

        comp = self._get_compiled()
        day_num, sec_of_day, fast_ok = _fast_local_clock_array(comp.zone, arr)
        wd = (day_num + 3) % 7

        res = (
            (sec_of_day >= comp.start_sec) | (sec_of_day <= comp.end_sec)
            if comp.wraps_midnight
            else (sec_of_day >= comp.start_sec) & (sec_of_day <= comp.end_sec)
        )
        if comp.weekday_mask != _ALL_WEEKDAYS_MASK:
            res &= ((comp.weekday_mask >> wd) & 1) != 0
        if comp.sunday_start_sec is not None:
            res &= ~((wd == _SUNDAY_WEEKDAY) & (sec_of_day < comp.sunday_start_sec))
        for lo_sec, hi_sec, wraps in comp.exclude_secs:
            res &= ~(
                (sec_of_day >= lo_sec) | (sec_of_day < hi_sec)
                if wraps
                else (sec_of_day >= lo_sec) & (sec_of_day < hi_sec)
            )

        if comp.exclude_day_nums or comp.exclude_month_days_set:
            if bool(fast_ok.all()):
                res &= ~_eval_excluded_days_array(day_num, comp)
            else:
                fast_idx = np.flatnonzero(fast_ok)
                if fast_idx.size > 0:
                    res[fast_idx] &= ~_eval_excluded_days_array(day_num[fast_idx], comp)

        if comp.skip_half_hour:
            open_arr = arr - bar_tf_ns if bar_tf_ns > 0 else arr
            _, open_sec_of_day, open_ok = _fast_local_clock_array(comp.zone, open_arr)
            fast_ok &= open_ok
            res &= (open_sec_of_day % _HALF_HOUR_SECONDS) != 0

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
    exclude_dates: Sequence[str | date] = (),
    exclude_month_days: Sequence[tuple[int, int] | str] = (),
    sunday_start: str | None = None,
    skip_half_hour: bool = False,
    weekdays: Sequence[int] | None = None,
) -> SessionClockExpr:
    """Build a DST-aware ``Expr[bool]`` session clock evaluated causally from bar ``ts_event``.

    ``exclude`` accepts ``(start, end)`` 2-tuples or ``'HH:MM-HH:MM'`` strings.
    ``exclude_dates`` accepts exact local calendar dates (``'YYYY-MM-DD'`` or ``datetime.date``).
    ``exclude_month_days`` accepts recurring annual holidays (``(month, day)`` or ``'MM-DD'``).
    """
    if not _is_non_str_seq(exclude):
        raise InvalidExprError(
            "in_session(exclude=...) must be a sequence of (start, end) pairs or 'HH:MM-HH:MM' "
            f"strings, not {type(exclude).__name__}."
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
        elif _is_non_str_seq(item) and len(item) == 2:
            parsed_excl.append((str(item[0]), str(item[1])))
        else:
            raise InvalidExprError(
                f"Invalid exclude entry {item!r}; expected (start, end) pair or 'HH:MM-HH:MM'."
            )
    return SessionClockExpr(
        tz=tz,
        start=start,
        end=end,
        exclude=tuple(parsed_excl),
        exclude_dates=_normalize_exclude_dates(
            exclude_dates, allow_tuple=False, context="in_session(exclude_dates=...)"
        ),
        exclude_month_days=_normalize_exclude_month_days(
            exclude_month_days, context="in_session(exclude_month_days=...)"
        ),
        sunday_start=sunday_start,
        skip_half_hour=skip_half_hour,
        weekdays=_normalize_weekdays(weekdays, context="in_session(weekdays=...)"),
    )


__all__ = [
    "SessionClockExpr",
    "in_session",
]
