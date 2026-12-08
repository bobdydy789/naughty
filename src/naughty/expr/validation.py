"""Shared DSL validation, timeframe parsing, clock-time parsing, and timezone helpers."""

import math
import re
from datetime import timedelta
from functools import lru_cache
from typing import Final, Literal, cast
lazy from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from naughty.expr.errors import InvalidExprError

type BarFieldName = Literal["open", "high", "low", "close", "volume"]
type TimeframeUnit = Literal["s", "m", "h", "d", "w"]
type WallDurationInput = str | timedelta
type FfillLimitInput = int | str | None

OHLCV_BAR_FIELDS: Final[frozenset[str]] = frozenset({"open", "high", "low", "close", "volume"})

_TIMEFRAME_RE: Final[re.Pattern[str]] = re.compile(r"([1-9][0-9]*)([smhdw])")
_WALL_DURATION_FULL_RE: Final[re.Pattern[str]] = re.compile(r"(?:[0-9]+[smhdw])+")
_WALL_DURATION_PART_RE: Final[re.Pattern[str]] = re.compile(r"([0-9]+)([smhdw])")
_CLOCK_TIME_RE: Final[re.Pattern[str]] = re.compile(r"([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?")

UNIT_NS: Final[frozendict[str, int]] = frozendict(
    {
        "s": 1_000_000_000,
        "m": 60 * 1_000_000_000,
        "h": 3_600 * 1_000_000_000,
        "d": 86_400 * 1_000_000_000,
        "w": 7 * 86_400 * 1_000_000_000,
    }
)


def validate_symbol(symbol: str) -> str:
    """Validate that a symbol scope alias is a non-empty, trimmed string."""
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise InvalidExprError(
            f"Symbol must be a non-empty string without surrounding whitespace, got {symbol!r}."
        )
    return symbol


@lru_cache(maxsize=512)
def _parse_timeframe_spec_cached(tf: str) -> tuple[int, TimeframeUnit]:
    match = _TIMEFRAME_RE.fullmatch(tf)
    if match is None:
        raise InvalidExprError(
            f"Invalid timeframe {tf!r}; expected positive integer + unit in "
            "{'s','m','h','d','w'} (e.g. '1m', '5m', '15m', '1h', '4h', '1d', '1w')."
        )
    step = int(match.group(1))
    unit = cast("TimeframeUnit", match.group(2))
    return (step, unit)


def parse_timeframe_spec(tf: str) -> tuple[int, TimeframeUnit]:
    """Parse a timeframe string (e.g. ``'1m'``, ``'4h'``, ``'1d'``) into ``(step, unit)``."""
    if not isinstance(tf, str):
        raise InvalidExprError(f"Timeframe must be a string, got {type(tf).__name__!r}.")
    return _parse_timeframe_spec_cached(tf)


@lru_cache(maxsize=512)
def _parse_timeframe_ns_cached(tf: str) -> int:
    step, unit = _parse_timeframe_spec_cached(tf)
    return step * UNIT_NS[unit]


def parse_timeframe_ns(tf: str) -> int:
    """Parse a timeframe string into its exact duration in nanoseconds."""
    if not isinstance(tf, str):
        raise InvalidExprError(f"Timeframe must be a string, got {type(tf).__name__!r}.")
    return _parse_timeframe_ns_cached(tf)


@lru_cache(maxsize=512)
def _parse_wall_duration_str_ns(raw: str) -> int:
    if not raw or _WALL_DURATION_FULL_RE.fullmatch(raw) is None:
        raise InvalidExprError(
            f"Invalid wall-clock duration {raw!r}; expected positive components with units "
            "in {'s','m','h','d','w'} (e.g. '30m', '24h', '7d', '1d12h', '2h30m')."
        )
    total_ns = 0
    seen_units: set[str] = set()
    for match in _WALL_DURATION_PART_RE.finditer(raw):
        count = int(match.group(1))
        unit = match.group(2)
        if unit in seen_units:
            raise InvalidExprError(f"Duplicate duration unit {unit!r} in duration {raw!r}.")
        if count <= 0:
            raise InvalidExprError(
                f"Duration {raw!r} must specify strictly positive counts (> 0); "
                f"got {match.group(0)!r}."
            )
        seen_units.add(unit)
        total_ns += count * UNIT_NS[unit]
    return total_ns


def parse_wall_duration_ns(spec: WallDurationInput) -> int:
    """Parse a strictly positive wall-clock duration (``'7d'``, ``'1d12h'``, ``timedelta``) to ns.

    Rejects empty strings, zero/negative values, duplicate units, and bar literals (``'10b'``).
    """
    if isinstance(spec, timedelta):
        total_ns = (spec.days * 86_400 + spec.seconds) * 1_000_000_000 + spec.microseconds * 1_000
        if total_ns <= 0:
            raise InvalidExprError(f"Duration must be strictly positive (> 0), got {spec!r}.")
        return total_ns
    if not isinstance(spec, str):
        raise InvalidExprError(
            f"Wall-clock duration must be a string or timedelta, got {type(spec).__name__!r}."
        )
    return _parse_wall_duration_str_ns(spec.strip())


def resolve_ffill_limit(ffill_limit: FfillLimitInput, timeframe: str) -> int | None:
    """Resolve ``ffill_limit`` (``int`` bar count, duration ``str``, or ``None``) into bar count.

    - ``None`` -> ``None`` (unbounded forward-fill).
    - ``int`` -> validated non-negative integer bar count (``>= 0``, rejecting ``bool``).
    - ``str`` -> wall-clock duration (e.g. ``'1h'``, ``'30m'``, ``'90s'``, ``'1h30m'``) converted
      to ``ceil(duration_ns / timeframe_ns)`` bars using exact integer arithmetic.
    """
    if ffill_limit is None:
        return None
    if isinstance(ffill_limit, int) and not isinstance(ffill_limit, bool):
        if ffill_limit < 0:
            raise InvalidExprError(f"ffill_limit must be >= 0, got {ffill_limit!r}.")
        return ffill_limit
    if isinstance(ffill_limit, str):
        step_ns = parse_timeframe_ns(timeframe)
        try:
            dur_ns = parse_wall_duration_ns(ffill_limit)
        except InvalidExprError as exc:
            raise InvalidExprError(f"Invalid ffill_limit {ffill_limit!r}: {exc}") from exc
        return (dur_ns + step_ns - 1) // step_ns
    raise InvalidExprError(
        f"ffill_limit must be a non-negative integer, duration string, or None, "
        f"got {ffill_limit!r}."
    )


@lru_cache(maxsize=256)
def _resolve_zoneinfo_cached(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except ZoneInfoNotFoundError as exc:
        raise InvalidExprError(f"Unknown IANA timezone {tz!r}.") from exc


def resolve_zoneinfo(tz: str) -> ZoneInfo:
    """Validate and cache an IANA timezone name into a ``ZoneInfo`` instance."""
    if not isinstance(tz, str) or not tz or tz != tz.strip():
        raise InvalidExprError(f"Timezone must be a non-empty IANA string, got {tz!r}.")
    return _resolve_zoneinfo_cached(tz)


@lru_cache(maxsize=1024)
def _parse_clock_time_sec_cached(raw: str) -> tuple[str, int]:
    match = _CLOCK_TIME_RE.fullmatch(raw.strip())
    if match is None:
        raise InvalidExprError(
            f"Invalid clock time {raw!r}; expected 'HH:MM' or 'HH:MM:SS' (24-hour clock)."
        )
    hour = int(match.group(1))
    minute = int(match.group(2))
    second = int(match.group(3)) if match.group(3) is not None else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise InvalidExprError(
            f"Clock time {raw!r} out of range (hour 0..23, minute 0..59, second 0..59)."
        )
    canon = f"{hour:02d}:{minute:02d}" if second == 0 else f"{hour:02d}:{minute:02d}:{second:02d}"
    return (canon, hour * 3600 + minute * 60 + second)


def parse_clock_time_sec(raw: str) -> tuple[str, int]:
    """Parse ``'HH:MM'`` or ``'HH:MM:SS'`` into canonical string and seconds since midnight."""
    if not isinstance(raw, str):
        raise InvalidExprError(f"Clock time must be a string 'HH:MM', got {raw!r}.")
    return _parse_clock_time_sec_cached(raw)


def require_int_ge(val: object, name: str, min_val: int = 1) -> int:
    """Validate that ``val`` is a Python ``int`` (not ``bool``) >= ``min_val``."""
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise InvalidExprError(f"{name} must be an integer >= {min_val}, got {val!r}.")
    return val


def require_bool_flag(val: object, name: str) -> bool:
    """Validate that ``val`` is a Python ``bool``."""
    if not isinstance(val, bool):
        raise InvalidExprError(f"{name} must be a bool, got {val!r}.")
    return val


def require_finite_number(val: object, context: str) -> int | float:
    """Validate that ``val`` is a finite ``int`` or ``float`` (not ``bool``)."""
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(f"{context} requires a finite int or float, got {val!r}.")
    if not math.isfinite(float(val)):
        raise InvalidExprError(f"{context} must be finite, got {val!r}.")
    return val


def require_positive_finite_float(val: object, name: str) -> float:
    """Validate that ``val`` is a strictly positive finite float (not ``bool``)."""
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(f"{name} must be a positive float, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise InvalidExprError(f"{name} must be a finite float > 0, got {val!r}.")
    return fval


def require_ddof(val: object, op_name: str) -> int:
    """Validate that ``val`` is degrees-of-freedom ``0`` or ``1``."""
    if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
        raise InvalidExprError(f"{op_name} parameter 'ddof' must be 0 or 1, got {val!r}.")
    return val


__all__ = [
    "OHLCV_BAR_FIELDS",
    "UNIT_NS",
    "BarFieldName",
    "FfillLimitInput",
    "TimeframeUnit",
    "WallDurationInput",
    "parse_clock_time_sec",
    "parse_timeframe_ns",
    "parse_timeframe_spec",
    "parse_wall_duration_ns",
    "require_bool_flag",
    "require_ddof",
    "require_finite_number",
    "require_int_ge",
    "require_positive_finite_float",
    "resolve_ffill_limit",
    "resolve_zoneinfo",
    "validate_symbol",
]
