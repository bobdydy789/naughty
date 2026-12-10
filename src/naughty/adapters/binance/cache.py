"""Thread-safe local Parquet + metadata cache sync and interval coverage for Binance Vision."""

import math
import re
import threading
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final
lazy import json
lazy from collections.abc import Callable, Sequence
lazy from pathlib import Path

lazy import polars as pl

from naughty.adapters._http import atomic_write_file, atomic_write_json
from naughty.adapters.base import coerce_date, sort_and_dedup_ts, timeframe_to_ns
from naughty.adapters.binance.parsers import (
    archive_date_span,
    extract_csv_from_zip,
)

_VALID_BINANCE_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"[A-Z0-9_]+")

_CACHE_LOCKS_GUARD = threading.Lock()
_CACHE_LOCKS: dict[Path, threading.Lock] = {}


def validate_binance_symbol_token(sym_upper: str) -> str:
    """Validate that a canonicalized Binance symbol contains only ``[A-Z0-9_]``."""
    if not sym_upper or not _VALID_BINANCE_SYMBOL_RE.fullmatch(sym_upper):
        raise ValueError(
            f"Invalid Binance symbol {sym_upper!r}: "
            "expected non-empty ASCII alphanumerics/underscores."
        )
    return sym_upper


def get_cache_lock(pq_path: Path) -> threading.Lock:
    """Return a process-local per-file ``threading.Lock`` guarding ``(pq_path, meta_path)``."""
    key = pq_path.resolve()
    with _CACHE_LOCKS_GUARD:
        if key not in _CACHE_LOCKS:
            _CACHE_LOCKS[key] = threading.Lock()
        return _CACHE_LOCKS[key]


def utc_today() -> date:
    """Return the current UTC calendar date."""
    return datetime.now(tz=UTC).date()


def read_meta(meta_path: Path) -> dict[str, Any]:
    """Read cache metadata JSON, returning an empty dict on missing or corrupt files."""
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text())
    except OSError, ValueError:
        return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def _parse_entry_date(raw: object) -> date | None:
    if raw is None:
        return None
    try:
        return coerce_date(str(raw))
    except ValueError:
        return None


def _bounded_interval(entry: Mapping[str, Any]) -> tuple[date, date] | None:
    if (c_end := _parse_entry_date(entry.get("end"))) is None:
        return None
    eff_start = _parse_entry_date(entry.get("start")) or date.min
    return (eff_start, c_end) if c_end >= eff_start else None


def _merge_date_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """Merge overlapping or contiguous ``[start, end]`` date intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[date, date]] = [ordered[0]]
    for start_d, end_d in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start_d <= prev_e or (prev_e < date.max and start_d <= prev_e + timedelta(days=1)):
            merged[-1] = (prev_s, max(prev_e, end_d))
        else:
            merged.append((start_d, end_d))
    return merged


def compact_covered_ranges(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compact and merge bounded coverage intervals per ``daily`` flag for JSON persistence."""
    bounded_by_daily: dict[bool, list[tuple[date, date]]] = {False: [], True: []}
    unbounded_by_key: dict[tuple[bool, str | None], str] = {}

    for entry in entries:
        daily = bool(entry.get("daily", False))
        if (iv := _bounded_interval(entry)) is not None:
            bounded_by_daily[daily].append(iv)
        raw_unbounded = entry.get("unbounded_as_of")
        if isinstance(raw_unbounded, str) and raw_unbounded:
            c_start = _parse_entry_date(entry.get("start"))
            key = (daily, None if c_start is None else c_start.isoformat())
            if (prev := unbounded_by_key.get(key)) is None or raw_unbounded > prev:
                unbounded_by_key[key] = raw_unbounded

    out: list[dict[str, Any]] = []
    for daily in (False, True):
        for s_d, e_d in _merge_date_intervals(bounded_by_daily[daily]):
            start_iso = None if s_d == date.min else s_d.isoformat()
            rec: dict[str, Any] = {"start": start_iso, "end": e_d.isoformat(), "daily": daily}
            if (as_of := unbounded_by_key.pop((daily, start_iso), None)) is not None:
                rec["unbounded_as_of"] = as_of
            out.append(rec)

    for (daily, start_iso), as_of in sorted(
        unbounded_by_key.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
    ):
        out.append({"start": start_iso, "end": None, "daily": daily, "unbounded_as_of": as_of})
    return out


def range_covered(
    covered_ranges: Sequence[Mapping[str, Any]],
    *,
    req_start: date | None,
    req_end: date | None,
    require_daily: bool,
    today: date | None = None,
) -> bool:
    """Return ``True`` if cached coverage intervals satisfy ``[req_start, req_end]``."""
    eligible = [e for e in covered_ranges if not require_daily or bool(e.get("daily", False))]
    if not eligible:
        return False

    if req_end is None:
        today_iso = (today or utc_today()).isoformat()
        return any(
            e.get("unbounded_as_of") == today_iso
            and (
                (cs := _parse_entry_date(e.get("start"))) is None
                or (req_start is not None and cs <= req_start)
            )
            for e in eligible
        )

    intervals = [iv for e in eligible if (iv := _bounded_interval(e)) is not None]
    req_s = req_start or date.min
    return any(s <= req_s and e >= req_end for s, e in _merge_date_intervals(intervals))


def is_cache_hit(
    parquet_path: Path,
    meta: Mapping[str, Any],
    *,
    req_start: date | None,
    req_end: date | None,
    require_daily: bool,
    today: date | None = None,
) -> bool:
    """Return ``True`` iff ``parquet_path`` exists and ``meta`` certifies full range coverage."""
    ranges = meta.get("covered_ranges")
    return (
        parquet_path.is_file()
        and isinstance(ranges, list)
        and range_covered(
            ranges, req_start=req_start, req_end=req_end, require_daily=require_daily, today=today
        )
    )


def filter_archive_keys(
    keys: Sequence[str],
    *,
    req_start: date | None,
    req_end: date | None,
    buffer_days: int = 1,
    exclude_months: frozenset[tuple[int, int]] = frozenset(),
) -> list[str]:
    """Select Binance Vision archive keys overlapping ``[req_start - buffer, req_end + buffer]``."""
    buf = timedelta(days=buffer_days)
    win_start = (req_start - buf) if req_start is not None else None
    win_end = (req_end + buf) if req_end is not None else None
    selected: list[str] = []
    for key in keys:
        if (span := archive_date_span(key)) is None:
            continue
        a_start, a_end, is_daily = span
        if is_daily and (a_start.year, a_start.month) in exclude_months:
            continue
        if (win_start is not None and a_end < win_start) or (
            win_end is not None and a_start > win_end
        ):
            continue
        selected.append(key)
    return selected


def ts_window_expr(start_ns: int | None = None, end_ns: int | None = None) -> pl.Expr | None:
    """Build an inclusive ``ts_event`` filter expression, or ``None`` if unbounded."""
    if start_ns is not None and end_ns is not None:
        return pl.col("ts_event").is_between(start_ns, end_ns)
    if start_ns is not None:
        return pl.col("ts_event") >= start_ns
    return (pl.col("ts_event") <= end_ns) if end_ns is not None else None


def _align_frame_to_schema(
    df: pl.DataFrame,
    schema: Mapping[str, pl.DataType],
) -> pl.DataFrame:
    """Ensure ``df`` contains all columns in ``schema`` (padding missing floats with ``NaN``)."""
    if df.columns == list(schema):
        return df
    existing = set(df.columns)
    exprs: list[pl.Expr] = []
    for col, dt in schema.items():
        if col in existing:
            exprs.append(pl.col(col).cast(dt))
        elif dt.is_float():
            exprs.append(pl.lit(math.nan, dtype=dt).alias(col))
        else:
            exprs.append(pl.lit(None, dtype=dt).alias(col))
    extra = [pl.col(c) for c in df.columns if c not in schema]
    return df.select([*exprs, *extra])


def _is_valid_timeframe_suffix(token: str) -> bool:
    try:
        timeframe_to_ns(token)
    except ValueError:
        return False
    return True


def discover_cached_kline_symbols(cache_dir: Path) -> list[str]:
    """Discover canonical Binance symbols from offline local kline directories/Parquets."""
    if not cache_dir.is_dir():
        return []
    found: set[str] = set()

    def _add_if_valid(raw: str) -> None:
        if _VALID_BINANCE_SYMBOL_RE.fullmatch(sym := raw.strip().upper()):
            found.add(sym)

    klines_dir = cache_dir / "klines"
    if klines_dir.is_dir():
        for entry in klines_dir.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                _add_if_valid(entry.name)
            elif entry.name.endswith(".meta.json"):
                if isinstance(raw_sym := read_meta(entry).get("symbol"), str):
                    _add_if_valid(raw_sym)
            elif entry.suffix == ".parquet":
                stem = entry.stem
                prefix, sep, suffix = stem.rpartition("_")
                _add_if_valid(prefix if (sep and _is_valid_timeframe_suffix(suffix)) else stem)

    mirror_dirs = [
        cache_dir / "monthly" / "klines",
        cache_dir / "daily" / "klines",
        *(cache_dir.glob("data/**/klines") if (cache_dir / "data").is_dir() else ()),
    ]
    for m_dir in mirror_dirs:
        if not m_dir.is_dir():
            continue
        for entry in m_dir.iterdir():
            if entry.is_dir() and not entry.name.startswith("."):
                _add_if_valid(entry.name)

    return sorted(found)


def sync_archive_cache(
    *,
    pq_path: Path,
    meta_path: Path,
    schema: Mapping[str, pl.DataType],
    meta_fields: Mapping[str, Any],
    req_start: date | None,
    req_end: date | None,
    require_daily: bool,
    refresh: bool,
    resolve_target_keys: Callable[[], list[str]],
    download_zip: Callable[[str], bytes],
    parse_csv: Callable[[bytes], pl.DataFrame],
    slice_start_ns: int | None = None,
    slice_end_ns: int | None = None,
    preloaded_meta: Mapping[str, Any] | None = None,
    today: date | None = None,
) -> pl.DataFrame:
    """Load a cached Binance Vision Parquet dataset or fetch/merge missing S3 zip archives."""
    eff_today = today or utc_today()

    with get_cache_lock(pq_path):
        has_parquet = pq_path.is_file()
        reuse = not refresh and has_parquet
        meta: dict[str, Any] = (
            (dict(preloaded_meta) if preloaded_meta is not None else read_meta(meta_path))
            if reuse
            else {}
        )

        win_expr = ts_window_expr(slice_start_ns, slice_end_ns)
        if reuse and is_cache_hit(
            pq_path,
            meta,
            req_start=req_start,
            req_end=req_end,
            require_daily=require_daily,
            today=eff_today,
        ):
            cached_df = (
                pl.read_parquet(pq_path)
                if win_expr is None
                else pl.scan_parquet(pq_path).filter(win_expr).collect()
            )
            return _align_frame_to_schema(cached_df, schema)

        target_keys = resolve_target_keys()
        cached_archives = (
            {a for a in meta.get("archives", []) if isinstance(a, str)} if reuse else set()
        )
        frames = [_align_frame_to_schema(pl.read_parquet(pq_path), schema)] if reuse else []

        new_keys = [k for k in target_keys if k not in cached_archives]
        for key in new_keys:
            parsed = parse_csv(extract_csv_from_zip(download_zip(key), source_label=key))
            if not parsed.is_empty():
                frames.append(_align_frame_to_schema(parsed, schema))
            cached_archives.add(key)

        combined = (
            sort_and_dedup_ts(frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical"))
            if frames
            else pl.DataFrame(schema=dict(schema))
        )

        target_ends = [
            span[1] for key in target_keys if (span := archive_date_span(key)) is not None
        ]
        covered: list[dict[str, Any]] = (
            list(meta["covered_ranges"])
            if reuse and isinstance(meta.get("covered_ranges"), list)
            else []
        )
        if target_ends:
            max_end = max(target_ends)
            eff_end = min(req_end, max_end) if req_end is not None else max_end
            if req_start is None or eff_end >= req_start:
                entry: dict[str, Any] = {
                    "start": req_start.isoformat() if req_start is not None else None,
                    "end": eff_end.isoformat(),
                    "daily": bool(require_daily),
                }
                if req_end is None:
                    entry["unbounded_as_of"] = eff_today.isoformat()
                covered.append(entry)

        needs_write = (
            bool(new_keys) or refresh or not has_parquet or covered != meta.get("covered_ranges")
        )
        if needs_write and (
            not combined.is_empty() or cached_archives or (refresh and has_parquet)
        ):
            updated_meta: dict[str, Any] = {
                "version": 1,
                **dict(meta_fields),
                "archives": sorted(cached_archives),
                "covered_ranges": compact_covered_ranges(covered),
            }
            atomic_write_file(pq_path, combined.write_parquet)
            atomic_write_json(meta_path, updated_meta)

        return combined if (combined.is_empty() or win_expr is None) else combined.filter(win_expr)


__all__ = [
    "compact_covered_ranges",
    "discover_cached_kline_symbols",
    "filter_archive_keys",
    "get_cache_lock",
    "is_cache_hit",
    "range_covered",
    "read_meta",
    "sync_archive_cache",
    "ts_window_expr",
    "utc_today",
    "validate_binance_symbol_token",
]
