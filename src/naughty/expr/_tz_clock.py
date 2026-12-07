"""Shared DST-aware timezone offset, safe-range, and weekday helpers for session AST nodes."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Final, TypeGuard

import numpy as np

from naughty.expr.errors import InvalidExprError

if TYPE_CHECKING:
    from zoneinfo import ZoneInfo

_NS_PER_SEC: Final[int] = 1_000_000_000
_SAFE_NS_UPPER: Final[int] = 4_600_000_000_000_000_000  # ~year 2115 (exact float64 whole-sec ns)
_SUBSEC_ROUNDING_GUARD_NS: Final[int] = 999_999_000
_SECONDS_PER_HOUR: Final[int] = 3_600
_SECONDS_PER_DAY: Final[int] = 86_400
_ALL_WEEKDAYS_MASK: Final[int] = 0x7F
_EPOCH_ORDINAL: Final[int] = date(1970, 1, 1).toordinal()


def _is_strict_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_non_str_seq(val: object) -> TypeGuard[Sequence[object]]:
    return not isinstance(val, str | bytes | bytearray) and isinstance(val, Sequence)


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


def _resolve_unique_hour_offsets(
    zone: ZoneInfo,
    hours: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    u_hours, inv = np.unique(hours, return_inverse=True)
    n_uh = u_hours.shape[0]
    u_offs = np.zeros(n_uh, dtype=np.int64)
    u_ok = np.ones(n_uh, dtype=np.bool_)
    for idx, h_val in enumerate(u_hours.tolist()):
        off = _get_hour_utc_offset(zone, h_val)
        if off is None:
            u_ok[idx] = False
        else:
            u_offs[idx] = off
    return u_offs[inv], u_ok[inv]


def _resolve_safe_hour_offsets(
    zone: ZoneInfo,
    ts_sec: np.ndarray,
    safe: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve UTC offsets only on ``safe`` elements to avoid out-of-range datetime calls."""
    if bool(safe.all()):
        return _resolve_unique_hour_offsets(zone, ts_sec // _SECONDS_PER_HOUR)
    n = ts_sec.shape[0]
    offs = np.zeros(n, dtype=np.int64)
    ok = np.zeros(n, dtype=np.bool_)
    safe_idx = np.flatnonzero(safe)
    if safe_idx.size > 0:
        offs[safe_idx], ok[safe_idx] = _resolve_unique_hour_offsets(
            zone, ts_sec[safe_idx] // _SECONDS_PER_HOUR
        )
    return offs, ok


def _fast_local_clock(zone: ZoneInfo, ts_ns: int) -> tuple[int, int] | None:
    """Return local ``(day_num, sec_of_day)`` on cached hour-bucket fast path, or ``None``."""
    if 0 <= ts_ns <= _SAFE_NS_UPPER and (ts_ns % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS:
        ts_sec = ts_ns // _NS_PER_SEC
        off = _get_hour_utc_offset(zone, ts_sec // _SECONDS_PER_HOUR)
        if off is not None:
            return divmod(ts_sec + off, _SECONDS_PER_DAY)
    return None


def _as_1d_int64(ts_ns: np.ndarray, fn_name: str) -> np.ndarray:
    arr = (
        ts_ns
        if (type(ts_ns) is np.ndarray and ts_ns.dtype == np.int64)
        else np.asarray(ts_ns, dtype=np.int64)
    )
    if arr.ndim != 1:
        raise ValueError(f"{fn_name} requires a 1D array, got shape {arr.shape}.")
    return arr


def _fast_local_clock_array(
    zone: ZoneInfo,
    arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``(day_num, sec_of_day, fast_ok)`` for 1D ``int64`` ns timestamps."""
    safe = (arr >= 0) & (arr <= _SAFE_NS_UPPER) & ((arr % _NS_PER_SEC) < _SUBSEC_ROUNDING_GUARD_NS)
    ts_sec = arr // _NS_PER_SEC
    offs, ok = _resolve_safe_hour_offsets(zone, ts_sec, safe)
    local_sec = ts_sec + offs
    day_num = local_sec // _SECONDS_PER_DAY
    return day_num, local_sec - day_num * _SECONDS_PER_DAY, safe & ok


def _exact_local_dt(zone: ZoneInfo, ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / float(_NS_PER_SEC), tz=UTC).astimezone(zone)


def _dt_sec_of_day(dt: datetime) -> int:
    return dt.hour * _SECONDS_PER_HOUR + dt.minute * 60 + dt.second


def _normalize_weekdays(raw: object, *, context: str) -> tuple[int, ...] | None:
    """Validate, deduplicate, and sort an optional weekday sequence (0=Mon..6=Sun)."""
    if raw is None:
        return None
    if not _is_non_str_seq(raw):
        raise InvalidExprError(
            f"{context} must be a sequence of ints in 0..6 (Mon..Sun), not {type(raw).__name__}."
        )
    seen: set[int] = set()
    for d in raw:
        if not _is_strict_int(d) or not (0 <= d <= 6):
            raise InvalidExprError(f"weekdays entries must be ints in 0..6 (Mon..Sun), got {d!r}.")
        seen.add(d)
    if not seen:
        raise InvalidExprError("weekdays cannot be empty when specified.")
    return tuple(sorted(seen))


def _build_weekday_mask(weekdays: tuple[int, ...] | None) -> int:
    """Encode normalized weekdays into a 7-bit mask (``0x7F`` when ``weekdays is None``)."""
    return _ALL_WEEKDAYS_MASK if weekdays is None else sum(1 << d for d in set(weekdays))
