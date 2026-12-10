"""Pure Binance Vision S3 XML, klines/funding CSV parsing, alignment, and resampling helpers."""

import math
import re
from datetime import UTC, date, datetime
from typing import Final, Literal
lazy import calendar
lazy import io
lazy import xml.etree.ElementTree as ET
lazy import zipfile
lazy from collections.abc import Sequence
lazy from compression import zlib

import polars as pl
lazy import numpy as np

from naughty.adapters.base import (
    _DAY_NS,
    AdapterError,
    align_series_backward,
    coerce_date,
    resample_enriched_bars,
    sort_and_dedup_ts,
    timeframe_to_ns,
)

_ONE_MIN_NS: Final[int] = 60_000_000_000
_FIVE_MIN_NS: Final[int] = 5 * _ONE_MIN_NS
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_EPOCH_DATE: Final[date] = date(1970, 1, 1)
_EPOCH_SEC_CUTOFF: Final[int] = 100_000_000_000
_EPOCH_MS_CUTOFF: Final[int] = 100_000_000_000_000
_EPOCH_US_CUTOFF: Final[int] = 100_000_000_000_000_000

_ARCHIVE_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2}))?\.zip$")
_DATE_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}|\d{8}")
_SYMBOL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Z0-9_]+")

_KLINE_SCHEMA: Final[frozendict[str, pl.DataType]] = frozendict(
    {
        "ts_event": pl.Int64(),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "volume": pl.Float64(),
        "quote_vol": pl.Float64(),
    }
)
_FUNDING_SCHEMA: Final[frozendict[str, pl.DataType]] = frozendict(
    {
        "ts_event": pl.Int64(),
        "funding_rate": pl.Float64(),
    }
)

type _CsvColSpec = tuple[tuple[str, ...], int, pl.DataType]

_KLINE_COL_SPECS: Final[tuple[_CsvColSpec, ...]] = (
    (("open_time",), 0, pl.Int64()),
    (("open",), 1, pl.Float64()),
    (("high",), 2, pl.Float64()),
    (("low",), 3, pl.Float64()),
    (("close",), 4, pl.Float64()),
    (("volume",), 5, pl.Float64()),
    (("quote_asset_volume", "quote_volume", "quote_vol"), 7, pl.Float64()),
)
_FUNDING_COL_SPECS: Final[tuple[_CsvColSpec, ...]] = (
    (("calc_time",), 0, pl.Int64()),
    (("last_funding_rate", "funding_rate"), -1, pl.Float64()),
)


def snap_funding_ts_ms(calc_time_ms: int) -> int:
    """Snap a Binance funding ``calc_time`` (ms) to the nearest UTC minute boundary."""
    return ((int(calc_time_ms) + 30_000) // 60_000) * 60_000


def _parse_s3_xml_root(xml_text: str) -> ET.Element:
    try:
        return ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise AdapterError(f"Malformed Binance Vision S3 XML listing: {exc}") from exc


def _xml_local_tag(elem: ET.Element) -> str:
    return elem.tag.rsplit("}", 1)[-1]


def parse_s3_listing_xml(xml_text: str) -> tuple[list[str], str | None]:
    """Parse a Binance Vision S3 ListObjectsV2 XML document into ``(zip_keys, next_token)``."""
    keys: list[str] = []
    is_truncated = False
    next_token: str | None = None
    for child in _parse_s3_xml_root(xml_text):
        tag = _xml_local_tag(child)
        if tag == "Contents":
            keys.extend(
                key
                for sub in child
                if _xml_local_tag(sub) == "Key"
                and sub.text
                and (key := sub.text.strip()).endswith(".zip")
            )
        elif tag == "IsTruncated" and child.text:
            is_truncated = child.text.strip().lower() == "true"
        elif tag == "NextContinuationToken" and child.text:
            next_token = child.text.strip() or None

    keys.sort()
    return keys, (next_token if is_truncated else None)


def _parse_s3_common_prefixes_page(
    xml_text: str,
    prefix: str,
) -> tuple[list[str], str | None]:
    """Parse one S3 ``CommonPrefixes`` XML page into ``(symbols, next_marker)``."""
    stripped = prefix.strip("/")
    norm_prefix = f"{stripped}/" if stripped else ""
    symbols: set[str] = set()
    is_truncated = False
    next_marker: str | None = None
    last_raw_prefix: str | None = None

    for child in _parse_s3_xml_root(xml_text):
        tag = _xml_local_tag(child)
        if tag == "CommonPrefixes":
            for sub in child:
                if (
                    _xml_local_tag(sub) != "Prefix"
                    or not sub.text
                    or not (raw_p := sub.text.strip())
                ):
                    continue
                last_raw_prefix = raw_p
                clean_p = raw_p.lstrip("/")
                if not clean_p.startswith(norm_prefix):
                    continue
                rel = clean_p[len(norm_prefix) :].strip("/")
                if rel and "/" not in rel and _SYMBOL_TOKEN_RE.fullmatch(sym := rel.upper()):
                    symbols.add(sym)
        elif tag == "IsTruncated" and child.text:
            is_truncated = child.text.strip().lower() == "true"
        elif (
            tag in ("NextMarker", "NextContinuationToken")
            and child.text
            and (tok := child.text.strip())
        ):
            next_marker = tok

    return sorted(symbols), ((next_marker or last_raw_prefix) if is_truncated else None)


def parse_s3_common_prefixes_xml(xml_text: str, prefix: str) -> list[str]:
    """Parse ``<CommonPrefixes><Prefix>`` entries from a Binance Vision S3 XML listing."""
    symbols, _ = _parse_s3_common_prefixes_page(xml_text, prefix)
    return symbols


def archive_date_span(key: str) -> tuple[date, date, bool] | None:
    """Extract ``(start_date, end_date, is_daily)`` from a Binance Vision archive key."""
    if (m := _ARCHIVE_DATE_RE.search(key)) is None:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    if m.group(3) is not None:
        dt = date(y, mo, int(m.group(3)))
        return dt, dt, True
    return date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1]), False


def parse_bound_utc_ns(
    value: str | date | datetime,
    *,
    bound: Literal["start", "end"],
) -> tuple[int, date]:
    """Parse an ISO/YYYYMMDD date or datetime bound into ``(utc_ns, utc_date)``."""
    resolved: date | datetime
    if isinstance(value, date):
        resolved = value
    else:
        raw = str(value).strip()
        if not raw:
            raise ValueError(f"Invalid {bound} bound: empty string.")
        if _DATE_ONLY_RE.fullmatch(raw):
            resolved = coerce_date(raw)
        else:
            iso = raw[:-1] + "Z" if raw.endswith("z") else raw
            resolved = datetime.fromisoformat(iso)

    if isinstance(resolved, datetime):
        dt_utc = (
            resolved.replace(tzinfo=UTC) if resolved.tzinfo is None else resolved.astimezone(UTC)
        )
        delta = dt_utc - _EPOCH_UTC
        ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + dt_utc.microsecond * 1_000
        return ns, dt_utc.date()

    day_ns = (resolved - _EPOCH_DATE).days * _DAY_NS
    return (day_ns if bound == "start" else day_ns + _DAY_NS - 1), resolved


def _to_utc_ns_col(col_expr: pl.Expr) -> pl.Expr:
    ts = col_expr.cast(pl.Int64)
    abs_ts = ts.abs()
    return (
        pl.when(abs_ts < _EPOCH_SEC_CUTOFF)
        .then(ts * 1_000_000_000)
        .when(abs_ts < _EPOCH_MS_CUTOFF)
        .then(ts * 1_000_000)
        .when(abs_ts < _EPOCH_US_CUTOFF)
        .then(ts * 1_000)
        .otherwise(ts)
        .cast(pl.Int64)
    )


def _read_binance_csv(
    csv_bytes: bytes,
    *,
    min_cols: int,
    label: str,
    col_specs: Sequence[_CsvColSpec],
) -> tuple[pl.DataFrame, list[int]] | None:
    """Strip BOM, detect header, resolve column indices, and parse selected CSV columns."""
    if not csv_bytes:
        return None
    cleaned = csv_bytes.removeprefix(b"\xef\xbb\xbf")
    pos, n = 0, len(cleaned)
    first_line: bytes | None = None
    while pos < n:
        nl = cleaned.find(b"\n", pos)
        if line := cleaned[pos : n if nl == -1 else nl].strip():
            first_line = line
            break
        if nl == -1:
            break
        pos = nl + 1
    if first_line is None:
        return None

    tokens = [
        tok.strip().strip('"').strip("'")
        for tok in first_line.decode("utf-8", errors="replace").split(",")
    ]
    n_cols = len(tokens)
    if n_cols < min_cols:
        raise AdapterError(f"{label} expected at least {min_cols} columns, got {n_cols}: {tokens}")

    raw0 = tokens[0]
    first_num = raw0[1:] if raw0.startswith(("+", "-")) else raw0
    has_header = bool(raw0) and not first_num.isdigit()
    idx_map = {tok.lower(): i for i, tok in enumerate(tokens)} if has_header else {}
    indices: list[int] = []
    for names, default, _ in col_specs:
        matched = next((idx_map[name] for name in names if name in idx_map), None)
        if matched is None:
            cand = default if default >= 0 else n_cols + default
            matched = cand if 0 <= cand < n_cols else -1
        indices.append(matched)
    present_indices = sorted({idx for idx in indices if idx >= 0})
    overrides = {
        f"_c{idx}": dt for idx, (_, _, dt) in zip(indices, col_specs, strict=True) if idx >= 0
    }
    raw = pl.read_csv(
        io.BytesIO(cleaned),
        has_header=has_header,
        new_columns=[f"_c{i}" for i in range(n_cols)],
        columns=present_indices,
        schema_overrides=overrides,
        ignore_errors=False,
        truncate_ragged_lines=True,
    )
    return None if raw.is_empty() else (raw, indices)


def extract_csv_from_zip(zip_bytes: bytes, *, source_label: str) -> bytes:
    """Extract the first CSV payload from a Binance Vision ``.zip`` archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            csv_names = [n for n in names if n.lower().endswith(".csv")]
            target = csv_names[0] if csv_names else (names[0] if names else None)
            if target is None:
                raise AdapterError(f"Empty Binance Vision archive: {source_label}")
            return zf.read(target)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise AdapterError(f"Corrupt Binance Vision zip archive {source_label}: {exc}") from exc


def parse_binance_klines_csv(csv_bytes: bytes, *, timeframe: str) -> pl.DataFrame:
    """Parse a Binance Vision klines CSV (header/headerless, ms/us) into close-ts bars."""
    step_ns = timeframe_to_ns(timeframe.strip().lower())
    parsed = _read_binance_csv(
        csv_bytes, min_cols=6, label="Binance klines CSV", col_specs=_KLINE_COL_SPECS
    )
    if parsed is None:
        return pl.DataFrame(schema=_KLINE_SCHEMA)
    raw, (i_ts, i_o, i_h, i_l, i_c, i_v, i_qv) = parsed
    qv_expr = (
        pl.col(f"_c{i_qv}").cast(pl.Float64).fill_null(0.0)
        if i_qv >= 0
        else pl.lit(math.nan, dtype=pl.Float64)
    )
    out = raw.select(
        (_to_utc_ns_col(pl.col(f"_c{i_ts}")) + step_ns).alias("ts_event"),
        pl.col(f"_c{i_o}").cast(pl.Float64).alias("open"),
        pl.col(f"_c{i_h}").cast(pl.Float64).alias("high"),
        pl.col(f"_c{i_l}").cast(pl.Float64).alias("low"),
        pl.col(f"_c{i_c}").cast(pl.Float64).alias("close"),
        pl.col(f"_c{i_v}").cast(pl.Float64).fill_null(0.0).alias("volume"),
        qv_expr.alias("quote_vol"),
    ).filter(
        pl.col("ts_event").is_not_null()
        & pl.all_horizontal(pl.col("open", "high", "low", "close", "volume").is_finite())
        & (pl.col("close") > 0.0)
    )
    return sort_and_dedup_ts(out)


def parse_binance_funding_csv(csv_bytes: bytes) -> pl.DataFrame:
    """Parse a Binance Vision ``fundingRate`` CSV (2- or 3-col) with minute-boundary snapping."""
    parsed = _read_binance_csv(
        csv_bytes, min_cols=2, label="Binance fundingRate CSV", col_specs=_FUNDING_COL_SPECS
    )
    if parsed is None:
        return pl.DataFrame(schema=_FUNDING_SCHEMA)
    raw, (i_ts, i_rate) = parsed
    calc_ms = (_to_utc_ns_col(pl.col(f"_c{i_ts}")) // 1_000_000).cast(pl.Int64)
    snapped_ns = (((calc_ms + 30_000) // 60_000) * 60_000 * 1_000_000).cast(pl.Int64)
    out = raw.select(
        snapped_ns.alias("ts_event"),
        pl.col(f"_c{i_rate}").cast(pl.Float64).alias("funding_rate"),
    ).filter(pl.col("ts_event").is_not_null() & pl.col("funding_rate").is_finite())
    return sort_and_dedup_ts(out)


def align_binance_funding(
    bars_df: pl.DataFrame,
    funding_df: pl.DataFrame,
    *,
    timeframe: str,
) -> pl.DataFrame:
    """Causally align snapped Binance funding onto close-timestamped OHLCV bars.

    Adds sparse ``funding_settlement`` (strictly in ``(bar_open, bar_close]``, plus interior
    sub-5m gap recovery <= 5m) and backward-aligned ``funding`` (``snapped_ts <= bar_ts``).
    """
    if bars_df.is_empty():
        return bars_df.with_columns(
            pl.Series("funding", [], dtype=pl.Float64),
            pl.Series("funding_settlement", [], dtype=pl.Float64),
        )

    sorted_bars = (
        bars_df
        if bars_df.height <= 1 or bars_df["ts_event"].is_sorted()
        else bars_df.sort("ts_event", maintain_order=True)
    )
    bar_ts = sorted_bars["ts_event"].to_numpy().astype(np.int64, copy=False)
    n_bars = int(bar_ts.shape[0])
    settlement = np.zeros(n_bars, dtype=np.float64)
    funding_ffill = np.full(n_bars, np.nan, dtype=np.float64)

    if not funding_df.is_empty():
        f_ts = funding_df["ts_event"].to_numpy().astype(np.int64, copy=False)
        f_rates = funding_df["funding_rate"].to_numpy().astype(np.float64, copy=False)
        if f_ts.size > 1 and not bool(np.all(f_ts[1:] >= f_ts[:-1])):
            order = np.argsort(f_ts, kind="mergesort")
            f_ts, f_rates = f_ts[order], f_rates[order]

        step_ns = timeframe_to_ns(timeframe)
        positions = np.searchsorted(bar_ts, f_ts, side="left")
        for pos_i, f_t, f_r in zip(
            positions.tolist(), f_ts.tolist(), f_rates.tolist(), strict=True
        ):
            if pos_i >= n_bars or not math.isfinite(f_r):
                continue
            b_ts = int(bar_ts[pos_i])
            diff = b_ts - int(f_t)
            in_bar = 0 <= diff < step_ns
            in_interior_gap = (
                step_ns < _FIVE_MIN_NS
                and pos_i > 0
                and (b_ts - int(bar_ts[pos_i - 1])) > step_ns
                and 0 <= diff <= _FIVE_MIN_NS
            )
            if in_bar or in_interior_gap:
                settlement[pos_i] += f_r

        funding_ffill = align_series_backward(f_ts, f_rates, bar_ts)

    return sorted_bars.with_columns(
        pl.Series("funding", funding_ffill, dtype=pl.Float64),
        pl.Series("funding_settlement", settlement, dtype=pl.Float64),
    )


def resample_binance_bars(
    df: pl.DataFrame,
    *,
    source_timeframe: str,
    target_timeframe: str,
    drop_incomplete: bool = True,
) -> pl.DataFrame:
    """Causally resample close-timestamped Binance bars to a coarser timeframe."""
    return resample_enriched_bars(
        df,
        target_timeframe,
        source_timeframe=source_timeframe,
        drop_incomplete=drop_incomplete,
    )


__all__ = [
    "_DAY_NS",
    "_FIVE_MIN_NS",
    "_FUNDING_SCHEMA",
    "_KLINE_SCHEMA",
    "_ONE_MIN_NS",
    "_parse_s3_common_prefixes_page",
    "align_binance_funding",
    "archive_date_span",
    "extract_csv_from_zip",
    "parse_binance_funding_csv",
    "parse_binance_klines_csv",
    "parse_bound_utc_ns",
    "parse_s3_common_prefixes_xml",
    "parse_s3_listing_xml",
    "resample_binance_bars",
    "snap_funding_ts_ms",
]
