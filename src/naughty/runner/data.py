"""OHLCV data ingestion, closed-bar HTF resampling, precision inference, and dataset assembly."""

from __future__ import annotations

import logging
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, TypeIs

import numpy as np
import polars as pl
from nautilus_trader.model import Bar, BarType, InstrumentId, Price, Quantity
from nautilus_trader.persistence import ParquetDataCatalog

from naughty.expr import (
    CompilationError,
    InvalidExprError,
    parse_timeframe_ns,
    parse_timeframe_spec,
    validate_symbol,
)
from naughty.runner.venues import (
    _BAR_AGG_TO_UNIT,
    AssetClass,
    Fees,
    NautilusInstrument,
    VenueSpec,
    make_bar_type,
    resolve_venue_spec,
)
from naughty.strategy import InstrumentsInput, StrategyPlan, resolve_instrument_map
from naughty.streams import AUX_RESAMPLE_AGG, AdapterDataBundle

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

type BarTimestampAlignment = Literal["close", "open"]
type TimeBound = str | datetime | date
type SingleDataSource = pl.DataFrame | pd.DataFrame | str | Path
type DataInput = (
    SingleDataSource
    | BarArraySeries
    | ParquetDataCatalog
    | Mapping[
        str,
        SingleDataSource | BarArraySeries | Mapping[str, SingleDataSource | BarArraySeries],
    ]
)

_TIMESTAMP_CANDIDATES: Final[tuple[str, ...]] = (
    "ts_event",
    "timestamp",
    "datetime",
    "date",
    "time",
)
_REQUIRED_OHLCV: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
_DAY_NS: Final[int] = 86_400 * 1_000_000_000
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_DATE_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,](\d+))?)?(?:[Zz]|[+-]\d{2}:?\d{2})?$"
)
# 1970-01-05 00:00:00 UTC (first ISO Monday after Thursday 1970-01-01 epoch)
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS
_EPOCH_SEC_CUTOFF: Final[int] = 100_000_000_000
_EPOCH_MS_CUTOFF: Final[int] = 100_000_000_000_000
_EPOCH_US_CUTOFF: Final[int] = 100_000_000_000_000_000
_PRICE_SAMPLE_LIMIT: Final[int] = 256
_FIXED_RAW_UNIT: Final[int] = int(Price(1.0, 0).raw)
_FIXED_PRECISION: Final[int] = round(math.log10(_FIXED_RAW_UNIT))
_FIXED_SCALAR: Final[float] = float(_FIXED_RAW_UNIT)


@dataclass(frozen=True, slots=True)
class BarArraySeries:
    """Normalized monotonic OHLCV + optional auxiliary float64 arrays in UTC Unix nanoseconds."""

    ts_event: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    aux: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.ts_event.shape[0])


def _datetime_to_utc_ns(dt: datetime, *, extra_ns: int | None = None) -> int:
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    if extra_ns is not None:
        dt_sec = dt_utc.replace(microsecond=0)
        delta = dt_sec - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + extra_ns
    delta = dt_utc - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _date_to_bound_ns(d: date, *, bound: Literal["start", "end"]) -> int:
    day_start_ns = (datetime(d.year, d.month, d.day, tzinfo=UTC) - _EPOCH_UTC).days * _DAY_NS
    return day_start_ns if bound == "start" else day_start_ns + _DAY_NS - 1


def _parse_time_bound_ns(value: TimeBound, *, bound: Literal["start", "end"]) -> int:
    """Parse ``start`` or ``end`` bound (ISO string, ``datetime``, or ``date``) into UTC ns."""
    if isinstance(value, datetime):
        return _datetime_to_utc_ns(value)
    if isinstance(value, date):
        return _date_to_bound_ns(value, bound=bound)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise InvalidExprError(f"Invalid {bound} timestamp: empty string.")
        if _DATE_ONLY_RE.match(raw):
            try:
                parsed_date = date.fromisoformat(raw)
            except ValueError as exc:
                raise InvalidExprError(f"Invalid {bound} date {value!r}: {exc}.") from exc
            return _date_to_bound_ns(parsed_date, bound=bound)
        match = _ISO_DATETIME_RE.match(raw)
        if match is None:
            raise InvalidExprError(
                f"Invalid {bound} timestamp {value!r}; expected ISO-8601 date ('YYYY-MM-DD') "
                "or timestamp (e.g. '2026-08-05T00:00:00Z')."
            )
        frac = match.group(1)
        if frac is not None and len(frac) > 9:
            raise InvalidExprError(
                f"Invalid {bound} timestamp {value!r}: "
                "fractional seconds exceed nanosecond precision."
            )
        iso_text = raw.replace(",", ".")
        try:
            parsed_dt = datetime.fromisoformat(iso_text)
        except ValueError as exc:
            raise InvalidExprError(f"Invalid {bound} timestamp {value!r}: {exc}.") from exc
        extra_ns = int(frac.ljust(9, "0")) if frac is not None else 0
        return _datetime_to_utc_ns(parsed_dt, extra_ns=extra_ns)
    raise InvalidExprError(
        f"Invalid {bound} bound type {type(value).__name__!r}; expected str, datetime, or date."
    )


def _parse_window_bounds_ns(
    start: TimeBound | None,
    end: TimeBound | None,
) -> tuple[int | None, int | None]:
    """Parse and validate optional ``[start, end]`` UTC bounds in nanoseconds."""
    start_ns = _parse_time_bound_ns(start, bound="start") if start is not None else None
    end_ns = _parse_time_bound_ns(end, bound="end") if end is not None else None
    if start_ns is not None and end_ns is not None and start_ns > end_ns:
        raise InvalidExprError(f"Invalid time window: start ({start!r}) must be <= end ({end!r}).")
    return start_ns, end_ns


def _format_adapter_bound(value: TimeBound | None) -> str | None:
    """Format a ``TimeBound`` as an ISO-8601 string for ``Adapter.load_backtest``."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, datetime):
        dt_utc = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return dt_utc.isoformat()
    return value.isoformat()


def _slice_bar_series(
    series: BarArraySeries,
    *,
    start_ns: int | None,
    end_ns: int | None,
) -> BarArraySeries:
    """Causally slice a sorted ``BarArraySeries`` to inclusive UTC ``[start_ns, end_ns]``."""
    if (start_ns is None and end_ns is None) or len(series) == 0:
        return series
    ts = series.ts_event
    n = int(ts.shape[0])
    lo = int(np.searchsorted(ts, start_ns, side="left")) if start_ns is not None else 0
    hi = int(np.searchsorted(ts, end_ns, side="right")) if end_ns is not None else n
    if lo == 0 and hi == n:
        return series
    if lo >= hi:
        empty_f = np.empty(0, dtype=np.float64)
        return BarArraySeries(
            ts_event=np.empty(0, dtype=np.int64),
            open=empty_f,
            high=empty_f.copy(),
            low=empty_f.copy(),
            close=empty_f.copy(),
            volume=empty_f.copy(),
            aux={k: np.empty(0, dtype=np.float64) for k in series.aux},
        )
    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts[lo:hi], dtype=np.int64),
        open=np.ascontiguousarray(series.open[lo:hi], dtype=np.float64),
        high=np.ascontiguousarray(series.high[lo:hi], dtype=np.float64),
        low=np.ascontiguousarray(series.low[lo:hi], dtype=np.float64),
        close=np.ascontiguousarray(series.close[lo:hi], dtype=np.float64),
        volume=np.ascontiguousarray(series.volume[lo:hi], dtype=np.float64),
        aux={k: np.ascontiguousarray(v[lo:hi], dtype=np.float64) for k, v in series.aux.items()},
    )


def _slice_ticks_window(
    ticks: Sequence[Any],
    *,
    start_ns: int | None,
    end_ns: int | None,
) -> list[Any]:
    """Slice a sequence of tick objects by ``ts_event`` to inclusive ``[start_ns, end_ns]``."""
    if not ticks or (start_ns is None and end_ns is None):
        return list(ticks)
    return [
        t
        for t in ticks
        if (start_ns is None or t.ts_event >= start_ns) and (end_ns is None or t.ts_event <= end_ns)
    ]


class QuantizedOhlcv(NamedTuple):
    """Exact 0-ULP quantized OHLCV + aux arrays matching constructed Nautilus ``Bar`` values."""

    ts_event: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    aux: Mapping[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class _PreparedDataset:
    """Pickle-safe pre-ingested dataset ready for single runs or multiprocessing sweeps."""

    timeframe: str
    venue_spec: VenueSpec
    instrument_id_strs: dict[str, str]
    price_precisions: dict[str, int]
    bars_by_symbol_tf: dict[str, dict[str, BarArraySeries]]
    reference_symbols: frozenset[str] = frozenset()
    instrument_specs: dict[str, Any] = field(default_factory=dict)
    ticks_by_symbol: dict[str, list[Any]] = field(default_factory=dict)


def _extract_timestamps_ns(df: pl.DataFrame) -> np.ndarray:
    lower_map = {c.lower(): c for c in df.columns}
    ts_col: str | None = None
    for cand in _TIMESTAMP_CANDIDATES:
        if cand in lower_map:
            ts_col = lower_map[cand]
            break
    if ts_col is None:
        raise CompilationError(
            f"DataFrame is missing a timestamp column; expected one of {_TIMESTAMP_CANDIDATES}, "
            f"found {df.columns}."
        )

    series = df.get_column(ts_col)
    dtype = series.dtype
    if isinstance(dtype, pl.Datetime):
        ns_series = series.dt.convert_time_zone("UTC").dt.epoch("ns")
        return ns_series.to_numpy().astype(np.int64, copy=False)
    if dtype == pl.Date:
        ns_series = series.cast(pl.Datetime("ns", "UTC")).dt.epoch("ns")
        return ns_series.to_numpy().astype(np.int64, copy=False)
    if dtype in (pl.Utf8, pl.String):
        parsed = series.str.to_datetime(time_unit="ns", time_zone="UTC")
        return parsed.dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
    if dtype.is_numeric():
        arr = series.to_numpy().astype(np.int64)
        if arr.size == 0:
            return arr
        max_abs = int(np.max(np.abs(arr)))
        if max_abs < _EPOCH_SEC_CUTOFF:
            return arr * 1_000_000_000
        if max_abs < _EPOCH_MS_CUTOFF:
            return arr * 1_000_000
        if max_abs < _EPOCH_US_CUTOFF:
            return arr * 1_000
        return arr

    raise CompilationError(f"Unsupported timestamp column dtype {dtype} for column {ts_col!r}.")


def _require_pandas(feature: str) -> Any:
    """Lazily import ``pandas`` when a pandas-only feature is invoked."""
    try:
        import pandas as pd  # noqa: PLC0415 - optional dependency lazy import
    except ImportError as exc:
        raise ImportError(
            f"pandas is required for {feature}. "
            "Install optional support with `pip install 'naughty[pandas]'` "
            "(or `pip install 'naughty[tearsheet]'`)."
        ) from exc
    return pd


def _is_pandas_dataframe(obj: object) -> TypeIs[pd.DataFrame]:
    mod = sys.modules.get("pandas")
    return isinstance(mod, ModuleType) and isinstance(obj, mod.DataFrame)


def _pandas_to_polars_no_pyarrow(pdf: pd.DataFrame) -> pl.DataFrame:
    pd = _require_pandas("pandas DataFrame ingestion")
    lower_cols = {str(c).lower() for c in pdf.columns}
    if not any(c in lower_cols for c in _TIMESTAMP_CANDIDATES) and isinstance(
        pdf.index, pd.DatetimeIndex
    ):
        pdf = pdf.reset_index(names="timestamp")

    cols: list[pl.Series] = []
    for raw_col in pdf.columns:
        col_name = str(raw_col)
        s = pdf[raw_col]
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            ns_vals = pd.to_datetime(s, utc=True).dt.as_unit("ns").astype("int64").to_numpy()
            cols.append(
                pl.from_epoch(
                    pl.Series(col_name, ns_vals, dtype=pl.Int64), time_unit="ns"
                ).dt.replace_time_zone("UTC")
            )
        elif pd.api.types.is_bool_dtype(s.dtype):
            cols.append(pl.Series(col_name, s.to_numpy(dtype=np.bool_)))
        elif pd.api.types.is_integer_dtype(s.dtype):
            cols.append(pl.Series(col_name, s.to_numpy(dtype=np.int64)))
        elif pd.api.types.is_float_dtype(s.dtype):
            cols.append(pl.Series(col_name, s.to_numpy(dtype=np.float64)))
        else:
            cols.append(pl.Series(col_name, [str(v) for v in s.tolist()], dtype=pl.String))
    return pl.DataFrame(cols)


def _to_polars_frame(source: SingleDataSource) -> pl.DataFrame:
    if isinstance(source, pl.DataFrame):
        return source
    if _is_pandas_dataframe(source):
        return _pandas_to_polars_no_pyarrow(source)
    if isinstance(source, str | Path):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise CompilationError(f"Parquet file not found: {path}.")
        return pl.read_parquet(path)
    raise CompilationError(f"Unsupported data source type {type(source).__name__!r}.")


def normalize_ohlcv_frame(
    source: SingleDataSource,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment = "close",
) -> BarArraySeries:
    """Normalize a single-symbol Polars/Pandas/Parquet frame into sorted UTC ns OHLCV arrays."""
    if bar_timestamps not in ("close", "open"):
        raise InvalidExprError(f"bar_timestamps must be 'close' or 'open', got {bar_timestamps!r}.")
    base_ns = parse_timeframe_ns(timeframe)
    df = _to_polars_frame(source)
    if df.height == 0:
        raise CompilationError("OHLCV DataFrame cannot be empty.")

    lower_map = {c.lower(): c for c in df.columns}
    missing = [col for col in _REQUIRED_OHLCV if col not in lower_map]
    if missing:
        raise CompilationError(
            f"OHLCV DataFrame missing required column(s) {missing}; found {df.columns}."
        )

    ts = _extract_timestamps_ns(df)
    if bar_timestamps == "open":
        ts = ts + base_ns

    ohlcv = {
        col: df.get_column(lower_map[col]).cast(pl.Float64).to_numpy() for col in _REQUIRED_OHLCV
    }
    if not all(np.all(np.isfinite(arr)) for arr in ohlcv.values()):
        raise CompilationError("OHLCV columns cannot contain NaN or infinite values.")
    if np.any(ohlcv["volume"] < 0.0):
        raise CompilationError("Volume column cannot contain negative values.")

    if ts.size <= 1 or bool(np.all(ts[1:] > ts[:-1])):
        order: np.ndarray | None = None
    else:
        order = np.argsort(ts, kind="mergesort")
        ts = ts[order]
        if ts.size > 1 and np.any(np.diff(ts) <= 0):
            raise CompilationError("Duplicate timestamps detected in single-symbol OHLCV series.")

    def _ordered_f64(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr if order is None else arr[order], dtype=np.float64)

    skip_lower = set(_TIMESTAMP_CANDIDATES) | set(_REQUIRED_OHLCV) | {"symbol"}
    aux_cols = {
        raw_col: _ordered_f64(
            df.get_column(raw_col).cast(pl.Float64).fill_null(math.nan).to_numpy()
        )
        for raw_col in df.columns
        if raw_col.lower() not in skip_lower and df.get_column(raw_col).dtype.is_numeric()
    }

    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts, dtype=np.int64),
        open=_ordered_f64(ohlcv["open"]),
        high=_ordered_f64(ohlcv["high"]),
        low=_ordered_f64(ohlcv["low"]),
        close=_ordered_f64(ohlcv["close"]),
        volume=_ordered_f64(ohlcv["volume"]),
        aux=aux_cols,
    )


def _align_reference_series_asof(
    src: BarArraySeries,
    target_ts: np.ndarray,
) -> BarArraySeries:
    """Causally project a coarser reference series onto ``target_ts`` (strict ``src_ts <= ts``)."""
    idx = (
        np.searchsorted(src.ts_event, target_ts, side="right") - 1
        if len(src) and target_ts.size
        else np.empty(0, dtype=np.intp)
    )
    valid = idx >= 0
    if not bool(np.any(valid)):
        return BarArraySeries(
            ts_event=np.empty(0, dtype=np.int64),
            open=np.empty(0, dtype=np.float64),
            high=np.empty(0, dtype=np.float64),
            low=np.empty(0, dtype=np.float64),
            close=np.empty(0, dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            aux={k: np.empty(0, dtype=np.float64) for k in src.aux},
        )
    chosen = idx[valid]
    return BarArraySeries(
        ts_event=np.ascontiguousarray(target_ts[valid], dtype=np.int64),
        open=np.ascontiguousarray(src.open[chosen], dtype=np.float64),
        high=np.ascontiguousarray(src.high[chosen], dtype=np.float64),
        low=np.ascontiguousarray(src.low[chosen], dtype=np.float64),
        close=np.ascontiguousarray(src.close[chosen], dtype=np.float64),
        volume=np.ascontiguousarray(src.volume[chosen], dtype=np.float64),
        aux={k: np.ascontiguousarray(v[chosen], dtype=np.float64) for k, v in src.aux.items()},
    )


def _resample_aux_columns(
    aux: Mapping[str, np.ndarray],
    *,
    s0: int,
    e1: int,
    v_starts: np.ndarray,
    v_ends: np.ndarray,
    rel_starts: np.ndarray,
    rel_ends: np.ndarray,
) -> dict[str, np.ndarray]:
    out_aux: dict[str, np.ndarray] = {}
    if not aux:
        return out_aux
    seg_len = e1 - s0
    arange_idx: np.ndarray | None = None
    for aux_name, aux_arr in aux.items():
        sl_arr = aux_arr[s0:e1]
        agg = AUX_RESAMPLE_AGG.get(aux_name, "last")
        fin = np.isfinite(sl_arr)
        if bool(np.all(fin)):
            if agg == "sum":
                out_aux[aux_name] = np.ascontiguousarray(
                    np.add.reduceat(sl_arr, rel_starts), dtype=np.float64
                )
            elif agg == "mean":
                counts_f = (v_ends - v_starts).astype(np.float64)
                out_aux[aux_name] = np.ascontiguousarray(
                    np.add.reduceat(sl_arr, rel_starts) / counts_f, dtype=np.float64
                )
            else:
                out_aux[aux_name] = np.ascontiguousarray(sl_arr[rel_ends - 1], dtype=np.float64)
            continue

        if agg == "sum":
            fin_counts = np.add.reduceat(fin.astype(np.int64), rel_starts)
            sums = np.add.reduceat(np.where(fin, sl_arr, 0.0), rel_starts)
            out_aux[aux_name] = np.ascontiguousarray(
                np.where(fin_counts > 0, sums, np.nan), dtype=np.float64
            )
        elif agg == "mean":
            fin_counts = np.add.reduceat(fin.astype(np.int64), rel_starts)
            sums = np.add.reduceat(np.where(fin, sl_arr, 0.0), rel_starts)
            has_fin = fin_counts > 0
            out_aux[aux_name] = np.ascontiguousarray(
                np.where(has_fin, sums / np.where(has_fin, fin_counts, 1), np.nan),
                dtype=np.float64,
            )
        else:
            if arange_idx is None:
                arange_idx = np.arange(seg_len, dtype=np.intp)
            last_fin = np.maximum.reduceat(np.where(fin, arange_idx, -1), rel_starts)
            out_aux[aux_name] = np.ascontiguousarray(
                np.where(last_fin >= 0, sl_arr[np.maximum(last_fin, 0)], np.nan),
                dtype=np.float64,
            )
    return out_aux


def resample_closed_bars(
    base: BarArraySeries,
    *,
    base_timeframe: str,
    target_timeframe: str,
) -> BarArraySeries:
    """Causally aggregate closed ``base`` bars into UTC-aligned closed ``target_timeframe`` bars.

    Each input ``ts_event`` denotes bar close. Constituent bars in ``(bucket_start, bucket_close]``
    aggregate into a bar stamped strictly at ``bucket_close`` (zero backward lookahead). Any
    trailing incomplete bucket with ``bucket_close > base.ts_event[-1]`` or leading partial bucket
    with ``bucket_start < base.ts_event[0] - base_ns`` is excluded so partial edge windows never
    masquerade as full closed higher-timeframe bars.
    """
    base_ns = parse_timeframe_ns(base_timeframe)
    target_ns = parse_timeframe_ns(target_timeframe)
    if target_ns < base_ns:
        raise InvalidExprError(
            f"Cannot resample finer timeframe {target_timeframe!r} from {base_timeframe!r}."
        )
    if target_ns == base_ns or len(base) == 0:
        return base

    _, target_unit = parse_timeframe_spec(target_timeframe)
    origin_ns = _MONDAY_EPOCH_OFFSET_NS if target_unit == "w" else 0
    bucket_closes = ((base.ts_event - origin_ns - 1) // target_ns + 1) * target_ns + origin_ns
    first_open_ns = int(base.ts_event[0]) - base_ns
    last_close_ns = int(base.ts_event[-1])

    # base.ts_event is strictly monotonic so bucket_closes is monotonically non-decreasing:
    # locate bucket runs in O(N) without O(N log N) sorting.
    n = int(bucket_closes.shape[0])
    change = np.flatnonzero(bucket_closes[1:] != bucket_closes[:-1]) + 1
    starts = np.empty(change.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = change
    ends = np.empty(change.size + 1, dtype=np.intp)
    ends[:-1] = change
    ends[-1] = n
    unique_closes = bucket_closes[starts]

    valid_idx = np.flatnonzero(
        ((unique_closes - target_ns) >= first_open_ns) & (unique_closes <= last_close_ns)
    )
    if valid_idx.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return BarArraySeries(
            ts_event=np.empty(0, dtype=np.int64),
            open=empty_f,
            high=empty_f.copy(),
            low=empty_f.copy(),
            close=empty_f.copy(),
            volume=empty_f.copy(),
            aux={k: np.empty(0, dtype=np.float64) for k in base.aux},
        )

    # Because unique_closes is strictly increasing, valid buckets always form a contiguous slice.
    v0 = int(valid_idx[0])
    v1 = int(valid_idx[-1]) + 1
    v_starts = starts[v0:v1]
    v_ends = ends[v0:v1]
    s0 = int(v_starts[0])
    e1 = int(v_ends[-1])
    rel_starts = v_starts - s0
    rel_ends = v_ends - s0

    return BarArraySeries(
        ts_event=np.ascontiguousarray(unique_closes[v0:v1], dtype=np.int64),
        open=np.ascontiguousarray(base.open[v_starts], dtype=np.float64),
        high=np.ascontiguousarray(
            np.maximum.reduceat(base.high[s0:e1], rel_starts), dtype=np.float64
        ),
        low=np.ascontiguousarray(
            np.minimum.reduceat(base.low[s0:e1], rel_starts), dtype=np.float64
        ),
        close=np.ascontiguousarray(base.close[v_ends - 1], dtype=np.float64),
        volume=np.ascontiguousarray(
            np.add.reduceat(base.volume[s0:e1], rel_starts), dtype=np.float64
        ),
        aux=_resample_aux_columns(
            base.aux,
            s0=s0,
            e1=e1,
            v_starts=v_starts,
            v_ends=v_ends,
            rel_starts=rel_starts,
            rel_ends=rel_ends,
        ),
    )


def _precision_from_min_and_sample(min_px: float, sample: Sequence[float]) -> int:
    if min_px >= 100.0:
        base_prec = 2
    elif min_px >= 1.0:
        base_prec = 4
    elif min_px >= 0.01:
        base_prec = 6
    else:
        base_prec = 8

    observed = base_prec
    for val in sample:
        text = f"{val:.8f}".rstrip("0")
        dot_idx = text.find(".")
        if dot_idx >= 0:
            frac_len = len(text) - dot_idx - 1
            if frac_len > observed:
                observed = frac_len
                if observed >= 8:
                    return 8
    return min(max(observed, 2), 8)


def infer_price_precision(prices: np.ndarray) -> int:
    """Infer tick decimal precision in ``[2, 8]`` from observed positive prices."""
    if prices.size == 0:
        return 4
    min_all = float(np.min(prices))
    if min_all > 0.0:
        sample = prices[: min(prices.size, _PRICE_SAMPLE_LIMIT)].tolist()
        return _precision_from_min_and_sample(min_all, sample)
    pos = prices[prices > 0.0]
    if pos.size == 0:
        return 4
    return _precision_from_min_and_sample(
        float(np.min(pos)), pos[: min(pos.size, _PRICE_SAMPLE_LIMIT)].tolist()
    )


def _infer_ohlc_price_precision(series: BarArraySeries) -> int:
    """Infer tick precision across OHLC without allocating a 4N concatenated array."""
    if len(series) == 0:
        return 4
    arrays = (series.open, series.high, series.low, series.close)
    min_px = math.inf
    for arr in arrays:
        arr_min = float(np.min(arr))
        if arr_min <= 0.0:
            pos = arr[arr > 0.0]
            if pos.size == 0:
                continue
            arr_min = float(np.min(pos))
        if arr_min < min_px:
            min_px = arr_min
    if not math.isfinite(min_px):
        return 4

    sample: list[float] = []
    remaining = _PRICE_SAMPLE_LIMIT
    for arr in arrays:
        if remaining <= 0:
            break
        if float(np.min(arr)) > 0.0:
            take = arr[: min(arr.size, remaining)].tolist()
        else:
            pos = arr[arr > 0.0]
            take = pos[: min(pos.size, remaining)].tolist()
        sample.extend(take)
        remaining -= len(take)
    return _precision_from_min_and_sample(min_px, sample)


def _quantize_fixed_f64(arr: np.ndarray, precision: int) -> np.ndarray:
    """Vectorized 0-ULP replica of Nautilus ``Price(x, prec).as_double()`` / ``Quantity``."""
    scale = float(10**precision)
    raw_mult = float(10 ** (_FIXED_PRECISION - precision))
    return np.ascontiguousarray(
        (np.floor(arr * scale + 0.5) * raw_mult) / _FIXED_SCALAR, dtype=np.float64
    )


def _build_bars_from_series(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> tuple[list[Bar], np.ndarray, np.ndarray, bool, int, int]:
    """Shared Nautilus ``Bar`` list builder for direct and quantized conversion paths."""
    bar_type = make_bar_type(instrument.id, timeframe)
    hi_arr = np.maximum(series.high, series.open)
    np.maximum(hi_arr, series.close, out=hi_arr)
    lo_arr = np.minimum(series.low, series.open)
    np.minimum(lo_arr, series.close, out=lo_arr)

    ts_list = series.ts_event.tolist()
    o_list = series.open.tolist()
    h_list = hi_arr.tolist()
    l_list = lo_arr.tolist()
    c_list = series.close.tolist()
    v_list = series.volume.tolist()

    p_prec = int(instrument.price_precision)
    s_prec = int(instrument.size_precision)
    if 0 <= p_prec <= _FIXED_PRECISION and 0 <= s_prec <= _FIXED_PRECISION:
        use_direct_ctor = instrument.price_increment.raw == 10 ** (
            _FIXED_PRECISION - p_prec
        ) and instrument.size_increment.raw == 10 ** (_FIXED_PRECISION - s_prec)
    else:
        use_direct_ctor = Decimal(str(instrument.price_increment)) == (
            Decimal(10) ** (-p_prec)
        ) and Decimal(str(instrument.size_increment)) == (Decimal(10) ** (-s_prec))

    _Bar = Bar
    if use_direct_ctor:
        _Price = Price
        _Qty = Quantity
        bars = [
            _Bar(
                bar_type,
                _Price(o_val, p_prec),
                _Price(h_val, p_prec),
                _Price(l_val, p_prec),
                _Price(c_val, p_prec),
                _Qty(v_val, s_prec),
                ts_i,
                ts_i,
            )
            for ts_i, o_val, h_val, l_val, c_val, v_val in zip(
                ts_list, o_list, h_list, l_list, c_list, v_list, strict=True
            )
        ]
    else:
        make_px = instrument.make_price
        make_qty = instrument.make_qty
        bars = [
            _Bar(
                bar_type,
                make_px(o_val),
                make_px(h_val),
                make_px(l_val),
                make_px(c_val),
                make_qty(v_val),
                ts_i,
                ts_i,
            )
            for ts_i, o_val, h_val, l_val, c_val, v_val in zip(
                ts_list, o_list, h_list, l_list, c_list, v_list, strict=True
            )
        ]
    return bars, hi_arr, lo_arr, use_direct_ctor, p_prec, s_prec


def _series_to_bars_and_quantized(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> tuple[list[Bar], QuantizedOhlcv]:
    """Build Nautilus ``Bar`` list alongside exact 0-ULP quantized OHLCV arrays for precompute."""
    if len(series) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return [], QuantizedOhlcv(
            np.empty(0, dtype=np.int64),
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            series.aux,
        )
    bars, hi_arr, lo_arr, use_direct_ctor, p_prec, s_prec = _build_bars_from_series(
        series, instrument=instrument, timeframe=timeframe
    )
    if use_direct_ctor and 0 <= p_prec <= _FIXED_PRECISION and 0 <= s_prec <= _FIXED_PRECISION:
        q_ohlcv = QuantizedOhlcv(
            series.ts_event,
            _quantize_fixed_f64(series.open, p_prec),
            _quantize_fixed_f64(hi_arr, p_prec),
            _quantize_fixed_f64(lo_arr, p_prec),
            _quantize_fixed_f64(series.close, p_prec),
            _quantize_fixed_f64(series.volume, s_prec),
            series.aux,
        )
        return bars, q_ohlcv

    n_b = len(bars)
    q_ohlcv = QuantizedOhlcv(
        series.ts_event,
        np.fromiter((b.open.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.high.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.low.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.close.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.volume.as_double() for b in bars), dtype=np.float64, count=n_b),
        series.aux,
    )
    return bars, q_ohlcv


def series_to_nautilus_bars(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> list[Bar]:
    """Convert a ``BarArraySeries`` into quantized ``nautilus_trader.model.Bar`` objects."""
    if len(series) == 0:
        return []
    bars, *_ = _build_bars_from_series(series, instrument=instrument, timeframe=timeframe)
    return bars


def _default_single_alias(
    *,
    symbol: str | None,
    instruments: InstrumentsInput | None,
    referenced_symbols: frozenset[str],
    venue_spec: VenueSpec,
) -> str:
    if symbol is not None:
        return validate_symbol(symbol)
    if instruments is not None:
        resolved = resolve_instrument_map(instruments)
        if len(resolved) == 1:
            return next(iter(resolved))
    if len(referenced_symbols) == 1:
        return next(iter(referenced_symbols))
    if venue_spec.asset_class in (AssetClass.CRYPTO_PERP, AssetClass.CRYPTO_SPOT):
        return f"BTC{venue_spec.base_currency.upper()}"
    return "ASSET"


def _split_frame_or_single(
    df: pl.DataFrame,
    *,
    default_alias: str,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
) -> dict[str, dict[str, BarArraySeries]]:
    lower_map = {c.lower(): c for c in df.columns}
    sym_col = lower_map.get("symbol")
    if sym_col is None:
        return {
            default_alias: {
                timeframe: normalize_ohlcv_frame(
                    df,
                    timeframe=timeframe,
                    bar_timestamps=bar_timestamps,
                )
            }
        }

    partitions = df.partition_by(sym_col, as_dict=True, maintain_order=True)
    out: dict[str, dict[str, BarArraySeries]] = {}
    for key_tuple, sub_df in partitions.items():
        raw_sym = str(key_tuple[0])
        valid_sym = validate_symbol(raw_sym)
        out[valid_sym] = {
            timeframe: normalize_ohlcv_frame(
                sub_df.drop(sym_col),
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
            )
        }
    return out


def _bars_to_series(bars: Sequence[Bar]) -> BarArraySeries:
    ordered = sorted(bars, key=lambda b: b.ts_event)
    return BarArraySeries(
        ts_event=np.asarray([b.ts_event for b in ordered], dtype=np.int64),
        open=np.asarray([b.open.as_double() for b in ordered], dtype=np.float64),
        high=np.asarray([b.high.as_double() for b in ordered], dtype=np.float64),
        low=np.asarray([b.low.as_double() for b in ordered], dtype=np.float64),
        close=np.asarray([b.close.as_double() for b in ordered], dtype=np.float64),
        volume=np.asarray([b.volume.as_double() for b in ordered], dtype=np.float64),
    )


def _bar_type_to_tf_str(bar_type: BarType) -> str | None:
    spec = bar_type.spec
    unit = _BAR_AGG_TO_UNIT.get(spec.aggregation)
    return f"{int(spec.step)}{unit}" if unit is not None else None


def _ingest_catalog(
    catalog: ParquetDataCatalog,
    *,
    timeframe: str,
    instruments: InstrumentsInput | None,
) -> tuple[dict[str, dict[str, BarArraySeries]], dict[str, InstrumentId], dict[str, int]]:
    cat_instruments = catalog.instruments()
    if not cat_instruments:
        raise CompilationError("ParquetDataCatalog contains no instruments.")

    by_id: dict[InstrumentId, Any] = {inst.id: inst for inst in cat_instruments}
    if instruments is not None:
        inst_map = resolve_instrument_map(instruments)
    else:
        inst_map = {}
        for inst in cat_instruments:
            raw_code = inst.id.symbol.value
            alias = raw_code[:-5] if raw_code.endswith("-PERP") else raw_code
            if alias in inst_map:
                raise CompilationError(
                    f"Ambiguous catalog symbol alias {alias!r}; pass explicit instruments mapping."
                )
            inst_map[alias] = inst.id

    id_to_alias = {iid: alias for alias, iid in inst_map.items()}
    all_bars = catalog.query_bars()
    grouped: dict[str, dict[str, list[Bar]]] = {alias: {} for alias in inst_map}
    for bar in all_bars:
        iid = bar.bar_type.instrument_id
        alias = id_to_alias.get(iid)
        if alias is None:
            continue
        tf = _bar_type_to_tf_str(bar.bar_type)
        if tf is None:
            continue
        grouped[alias].setdefault(tf, []).append(bar)

    series_map: dict[str, dict[str, BarArraySeries]] = {}
    precisions: dict[str, int] = {}
    for alias, tf_dict in grouped.items():
        if timeframe not in tf_dict or not tf_dict[timeframe]:
            raise CompilationError(
                f"ParquetDataCatalog has no base timeframe ({timeframe!r}) bars for {alias!r}."
            )
        series_map[alias] = {tf: _bars_to_series(blist) for tf, blist in tf_dict.items() if blist}
        iid = inst_map[alias]
        cat_inst = by_id.get(iid)
        precisions[alias] = (
            int(cat_inst.price_precision)
            if cat_inst is not None
            else infer_price_precision(series_map[alias][timeframe].close)
        )
    return series_map, inst_map, precisions


def _merge_polars_bar_frames(base_df: pl.DataFrame, extra_df: pl.DataFrame) -> pl.DataFrame:
    """Join auxiliary columns from ``extra_df`` onto ``base_df`` by timestamp."""
    base_cols_lower = {c.lower() for c in base_df.columns}
    new_cols = [
        c
        for c in extra_df.columns
        if c.lower() not in base_cols_lower and c.lower() not in _TIMESTAMP_CANDIDATES
    ]
    if not new_cols:
        return base_df
    b_ts = _extract_timestamps_ns(base_df)
    e_ts = _extract_timestamps_ns(extra_df)
    b_keyed = base_df.with_columns(pl.Series("__naughty_ts_ns__", b_ts, dtype=pl.Int64))
    e_keyed = extra_df.select(new_cols).with_columns(
        pl.Series("__naughty_ts_ns__", e_ts, dtype=pl.Int64)
    )
    return b_keyed.join(e_keyed, on="__naughty_ts_ns__", how="left").drop("__naughty_ts_ns__")


def _load_adapter_bundles(
    adapters: Sequence[Any],
    *,
    plan: StrategyPlan,
    timeframe: str,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    instruments: InstrumentsInput | None = None,
    start: str | None = None,
    end: str | None = None,
) -> tuple[
    dict[str, dict[str, pl.DataFrame]],
    dict[str, str],
    dict[str, Any],
    frozenset[str],
    dict[str, list[Any]],
    VenueSpec | None,
    Fees | None,
]:
    """Query attached ``.use(*adapters)`` and merge their ``AdapterDataBundle`` outputs."""
    explicit_parts: list[str] = []
    if symbol is not None:
        explicit_parts.append(validate_symbol(symbol))
    if symbols is not None:
        explicit_parts.extend(validate_symbol(s) for s in symbols)
    if instruments is not None:
        explicit_parts.extend(resolve_instrument_map(instruments))
    explicit_traded = list(dict.fromkeys(explicit_parts))
    requested_all = list(dict.fromkeys([*explicit_traded, *sorted(plan.referenced_symbols)]))
    req_syms: tuple[str, ...] | None = tuple(requested_all) if requested_all else None

    merged_bars: dict[str, dict[str, pl.DataFrame]] = {}
    merged_insts: dict[str, str] = {}
    merged_specs: dict[str, Any] = {}
    merged_ticks: dict[str, list[Any]] = {}
    ref_syms: set[str] = set()
    traded_syms_hint: set[str] = set(explicit_traded)
    adapter_venue: VenueSpec | None = None
    adapter_fees: Fees | None = None

    for adapter in adapters:
        cap = adapter.capabilities()
        if adapter_venue is None and isinstance(cap.venue_spec, VenueSpec):
            adapter_venue = cap.venue_spec
        if adapter_fees is None and isinstance(cap.default_fees, Fees):
            adapter_fees = cap.default_fees

        bundle = adapter.load_backtest(
            plan,
            timeframe=timeframe,
            symbols=req_syms,
            start=start,
            end=end,
        )
        if bundle is None:
            continue
        if not isinstance(bundle, AdapterDataBundle):
            raise CompilationError(
                f"Adapter {adapter.name!r}.load_backtest() must return AdapterDataBundle | None, "
                f"got {type(bundle).__name__!r}."
            )
        if isinstance(bundle.venue_spec, VenueSpec):
            adapter_venue = bundle.venue_spec
        if isinstance(bundle.fees, Fees):
            adapter_fees = bundle.fees
        if bundle.tradeable_symbols is not None:
            traded_syms_hint.update(bundle.tradeable_symbols)
        ref_syms.update(bundle.reference_symbols)
        if not cap.tradeable:
            ref_syms.update(bundle.bars.keys())

        for sym_k, tf_map in bundle.bars.items():
            sym_dict = merged_bars.setdefault(sym_k, {})
            for tf_k, df in tf_map.items():
                if tf_k in sym_dict:
                    sym_dict[tf_k] = _merge_polars_bar_frames(sym_dict[tf_k], df)
                else:
                    sym_dict[tf_k] = df
        merged_insts.update(bundle.instruments)
        merged_specs.update(bundle.instrument_specs)
        for sym_k, tick_list in bundle.ticks.items():
            merged_ticks.setdefault(sym_k, []).extend(tick_list)

    # Explicitly requested traded symbols (via symbol= / symbols=) are never demoted to ref-only
    final_refs = frozenset(s for s in ref_syms if s not in traded_syms_hint)
    return (
        merged_bars,
        merged_insts,
        merged_specs,
        final_refs,
        merged_ticks,
        adapter_venue,
        adapter_fees,
    )


def _ingest_single_bar_source(
    src: SingleDataSource | BarArraySeries,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
) -> BarArraySeries:
    if isinstance(src, BarArraySeries):
        parse_timeframe_ns(timeframe)
        if len(src) == 0:
            raise CompilationError("OHLCV BarArraySeries cannot be empty.")
        return src
    return normalize_ohlcv_frame(src, timeframe=timeframe, bar_timestamps=bar_timestamps)


def _ingest_user_data(
    data: DataInput,
    *,
    timeframe: str,
    venue_spec: VenueSpec,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    referenced_symbols: frozenset[str],
    bar_timestamps: BarTimestampAlignment,
    reference_symbols: frozenset[str],
) -> tuple[
    dict[str, dict[str, BarArraySeries]],
    dict[str, InstrumentId] | None,
    dict[str, int],
]:
    if isinstance(data, BarArraySeries):
        if len(data) == 0:
            raise CompilationError("OHLCV BarArraySeries cannot be empty.")
        default_alias = _default_single_alias(
            symbol=symbol,
            instruments=instruments,
            referenced_symbols=referenced_symbols,
            venue_spec=venue_spec,
        )
        return {default_alias: {timeframe: data}}, None, {}
    if isinstance(data, ParquetDataCatalog):
        return _ingest_catalog(data, timeframe=timeframe, instruments=instruments)
    if isinstance(data, str | Path):
        path = Path(data)
        if not path.exists():
            raise CompilationError(f"Data path does not exist: {path}.")
        if path.is_dir():
            parquet_files = sorted(path.glob("*.parquet"))
            if (path / "data").is_dir() or not parquet_files:
                cat = ParquetDataCatalog(str(path))
                return _ingest_catalog(cat, timeframe=timeframe, instruments=instruments)
            return (
                {
                    validate_symbol(p.stem): {
                        timeframe: normalize_ohlcv_frame(
                            p,
                            timeframe=timeframe,
                            bar_timestamps=bar_timestamps,
                        )
                    }
                    for p in parquet_files
                },
                None,
                {},
            )
        df = pl.read_parquet(path)
        fallback_sym = (
            symbol
            if symbol is not None
            else (
                path.stem
                if instruments is None and not referenced_symbols
                else _default_single_alias(
                    symbol=symbol,
                    instruments=instruments,
                    referenced_symbols=referenced_symbols,
                    venue_spec=venue_spec,
                )
            )
        )
        return (
            _split_frame_or_single(
                df,
                default_alias=fallback_sym,
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
            ),
            None,
            {},
        )
    if isinstance(data, pl.DataFrame) or _is_pandas_dataframe(data):
        default_alias = _default_single_alias(
            symbol=symbol,
            instruments=instruments,
            referenced_symbols=referenced_symbols,
            venue_spec=venue_spec,
        )
        pl_df = _to_polars_frame(data)
        return (
            _split_frame_or_single(
                pl_df,
                default_alias=default_alias,
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
            ),
            None,
            {},
        )
    if isinstance(data, Mapping):
        if not data:
            raise CompilationError("data mapping cannot be empty.")
        user_series: dict[str, dict[str, BarArraySeries]] = {}
        for raw_sym, val in data.items():
            sym_alias = validate_symbol(raw_sym)
            if isinstance(val, Mapping):
                tf_map_u = {
                    tf_key: _ingest_single_bar_source(
                        tf_src,
                        timeframe=tf_key,
                        bar_timestamps=bar_timestamps,
                    )
                    for tf_key, tf_src in val.items()
                }
                if timeframe not in tf_map_u and sym_alias not in reference_symbols:
                    raise CompilationError(
                        f"Nested timeframe mapping for {sym_alias!r} missing base timeframe "
                        f"{timeframe!r}."
                    )
                user_series[sym_alias] = tf_map_u
            else:
                user_series[sym_alias] = {
                    timeframe: _ingest_single_bar_source(
                        val,
                        timeframe=timeframe,
                        bar_timestamps=bar_timestamps,
                    )
                }
        return user_series, None, {}
    raise CompilationError(f"Unsupported data input type {type(data).__name__!r}.")


def _resolve_dataset_instruments(
    series_by_sym: Mapping[str, Mapping[str, BarArraySeries]],
    *,
    explicit_inst_map: dict[str, InstrumentId] | None,
    instruments: InstrumentsInput | None,
    adapter_instruments: Mapping[str, str] | None,
    reference_symbols: frozenset[str],
    venue_spec: VenueSpec,
) -> dict[str, InstrumentId]:
    if explicit_inst_map is not None:
        inst_map = explicit_inst_map
    elif instruments is not None:
        inst_map = resolve_instrument_map(instruments)
        if adapter_instruments:
            for alias, iid_str in adapter_instruments.items():
                if alias not in inst_map and alias in series_by_sym:
                    inst_map[alias] = InstrumentId.from_str(iid_str)
    else:
        inst_map = {}
        for sym_alias in series_by_sym:
            if adapter_instruments and sym_alias in adapter_instruments:
                inst_map[sym_alias] = InstrumentId.from_str(adapter_instruments[sym_alias])
            elif sym_alias in reference_symbols:
                inst_map[sym_alias] = InstrumentId.from_str(f"{sym_alias}.TRADFI")
            else:
                inst_map[sym_alias] = InstrumentId.from_str(
                    f"{sym_alias}{venue_spec.symbol_suffix}.{venue_spec.name}"
                )

    missing_data = [alias for alias in inst_map if alias not in series_by_sym]
    if missing_data:
        raise CompilationError(
            f"Missing market data for instrument alias(es) {missing_data}; "
            f"available data aliases: {sorted(series_by_sym)}."
        )
    return inst_map


def _complete_timeframes(
    series_by_sym: Mapping[str, Mapping[str, BarArraySeries]],
    inst_map: Mapping[str, InstrumentId],
    *,
    timeframe: str,
    required_timeframes: Sequence[str],
    reference_symbols: frozenset[str],
    precisions: dict[str, int],
) -> dict[str, dict[str, BarArraySeries]]:
    tradable_ts_parts: list[np.ndarray] = [
        series_by_sym[alias][timeframe].ts_event
        for alias in inst_map
        if alias not in reference_symbols and timeframe in series_by_sym[alias]
    ]
    base_ts_grid = (
        np.unique(np.concatenate(tradable_ts_parts))
        if tradable_ts_parts
        else np.empty(0, dtype=np.int64)
    )

    all_tfs = tuple(dict.fromkeys([timeframe, *required_timeframes]))
    completed_series: dict[str, dict[str, BarArraySeries]] = {}
    for alias in inst_map:
        sym_tfs = dict(series_by_sym[alias])
        if timeframe not in sym_tfs:
            if sym_tfs and base_ts_grid.size > 0:
                finest_tf = min(sym_tfs.keys(), key=parse_timeframe_ns)
                sym_tfs[timeframe] = _align_reference_series_asof(sym_tfs[finest_tf], base_ts_grid)
            else:
                raise CompilationError(
                    f"Missing base timeframe ({timeframe!r}) bars for symbol {alias!r}."
                )
        base_series = sym_tfs[timeframe]
        for tf in all_tfs:
            if tf not in sym_tfs:
                finer_candidates = [
                    k for k in sym_tfs if parse_timeframe_ns(k) <= parse_timeframe_ns(tf)
                ]
                src_tf = (
                    max(finer_candidates, key=parse_timeframe_ns) if finer_candidates else timeframe
                )
                sym_tfs[tf] = resample_closed_bars(
                    sym_tfs[src_tf],
                    base_timeframe=src_tf,
                    target_timeframe=tf,
                )
        completed_series[alias] = sym_tfs
        if alias not in precisions:
            precisions[alias] = (
                _infer_ohlc_price_precision(base_series) if len(base_series) > 0 else 4
            )
    return completed_series


def _prepare_dataset(
    data: DataInput | None,
    *,
    timeframe: str,
    required_timeframes: Sequence[str],
    venue_spec: VenueSpec,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    referenced_symbols: frozenset[str] = frozenset(),
    bar_timestamps: BarTimestampAlignment = "close",
    adapter_bars: Mapping[str, Mapping[str, pl.DataFrame]] | None = None,
    adapter_instruments: Mapping[str, str] | None = None,
    adapter_instrument_specs: Mapping[str, Any] | None = None,
    reference_symbols: frozenset[str] = frozenset(),
    ticks_by_symbol: Mapping[str, list[Any]] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    _ticks_from_adapters: bool = False,
) -> _PreparedDataset:
    parse_timeframe_ns(timeframe)
    start_ns, end_ns = _parse_window_bounds_ns(start, end)
    explicit_inst_map: dict[str, InstrumentId] | None = None
    precisions: dict[str, int] = {}
    series_by_sym: dict[str, dict[str, BarArraySeries]] = {}

    if adapter_bars:
        for raw_sym, tf_map in adapter_bars.items():
            series_by_sym[validate_symbol(raw_sym)] = {
                tf_key: normalize_ohlcv_frame(
                    tf_df,
                    timeframe=tf_key,
                    bar_timestamps=bar_timestamps,
                )
                for tf_key, tf_df in tf_map.items()
            }

    if data is not None:
        user_series, explicit_inst_map, user_precs = _ingest_user_data(
            data,
            timeframe=timeframe,
            venue_spec=venue_spec,
            instruments=instruments,
            symbol=symbol,
            referenced_symbols=referenced_symbols,
            bar_timestamps=bar_timestamps,
            reference_symbols=reference_symbols,
        )
        if start_ns is not None or end_ns is not None:
            user_series = {
                sym_k: {
                    tf_k: _slice_bar_series(series, start_ns=start_ns, end_ns=end_ns)
                    for tf_k, series in tf_dict.items()
                }
                for sym_k, tf_dict in user_series.items()
            }
        precisions.update(user_precs)
        for sym_k, tf_dict in user_series.items():
            series_by_sym.setdefault(sym_k, {}).update(tf_dict)

    if not series_by_sym:
        raise CompilationError(
            "No market data provided; pass data=... or attach data adapters via strategy.use(...)."
        )

    inst_map = _resolve_dataset_instruments(
        series_by_sym,
        explicit_inst_map=explicit_inst_map,
        instruments=instruments,
        adapter_instruments=adapter_instruments,
        reference_symbols=reference_symbols,
        venue_spec=venue_spec,
    )
    if data is not None and (start_ns is not None or end_ns is not None):
        for alias in inst_map:
            if alias in reference_symbols:
                continue
            base_series = series_by_sym[alias].get(timeframe)
            if base_series is not None and len(base_series) == 0:
                raise CompilationError(
                    f"Time window [start={start!r}, end={end!r}] left zero base-timeframe "
                    f"({timeframe!r}) bars for tradable symbol {alias!r}."
                )
    completed_series = _complete_timeframes(
        series_by_sym,
        inst_map,
        timeframe=timeframe,
        required_timeframes=required_timeframes,
        reference_symbols=reference_symbols,
        precisions=precisions,
    )
    final_ticks: dict[str, list[Any]] = {}
    if ticks_by_symbol:
        if (
            data is not None
            and not _ticks_from_adapters
            and (start_ns is not None or end_ns is not None)
        ):
            final_ticks = {
                sym_k: _slice_ticks_window(tick_list, start_ns=start_ns, end_ns=end_ns)
                for sym_k, tick_list in ticks_by_symbol.items()
            }
        else:
            final_ticks = dict(ticks_by_symbol)
    return _PreparedDataset(
        timeframe=timeframe,
        venue_spec=venue_spec,
        instrument_id_strs={alias: str(iid) for alias, iid in inst_map.items()},
        price_precisions=precisions,
        bars_by_symbol_tf=completed_series,
        reference_symbols=reference_symbols,
        instrument_specs=dict(adapter_instrument_specs) if adapter_instrument_specs else {},
        ticks_by_symbol=final_ticks,
    )


def _prepare_execution_dataset(
    data: DataInput | None,
    *,
    adapters: Sequence[Any],
    plan: StrategyPlan,
    timeframe: str,
    required_timeframes: Sequence[str],
    referenced_symbols: frozenset[str],
    base_reference_symbols: frozenset[str],
    symbol: str | None,
    symbols: Sequence[str] | None,
    instruments: InstrumentsInput | None,
    start: TimeBound | None,
    end: TimeBound | None,
    venue: str | VenueSpec | None,
    fees: Fees | None,
    bar_timestamps: BarTimestampAlignment,
) -> _PreparedDataset:
    _parse_window_bounds_ns(start, end)
    adapter_bars: dict[str, dict[str, pl.DataFrame]] | None = None
    adapter_insts: dict[str, str] | None = None
    adapter_specs: dict[str, Any] | None = None
    ticks_by_sym: dict[str, list[Any]] | None = None
    adapter_venue: VenueSpec | None = None
    adapter_fees: Fees | None = None
    ref_syms = base_reference_symbols

    if adapters:
        (
            adapter_bars,
            adapter_insts,
            adapter_specs,
            bundle_refs,
            ticks_by_sym,
            adapter_venue,
            adapter_fees,
        ) = _load_adapter_bundles(
            adapters,
            plan=plan,
            timeframe=timeframe,
            symbol=symbol,
            symbols=symbols,
            instruments=instruments,
            start=_format_adapter_bound(start),
            end=_format_adapter_bound(end),
        )
        ref_syms = ref_syms | bundle_refs

    effective_venue: str | VenueSpec = (
        venue
        if venue is not None
        else (adapter_venue if adapter_venue is not None else "BINANCE_PERP")
    )
    venue_spec = resolve_venue_spec(
        effective_venue,
        fees=fees if fees is not None else adapter_fees,
    )
    return _prepare_dataset(
        data,
        timeframe=timeframe,
        required_timeframes=required_timeframes,
        venue_spec=venue_spec,
        instruments=instruments,
        symbol=symbol,
        referenced_symbols=referenced_symbols,
        bar_timestamps=bar_timestamps,
        adapter_bars=adapter_bars,
        adapter_instruments=adapter_insts,
        adapter_instrument_specs=adapter_specs,
        reference_symbols=ref_syms,
        ticks_by_symbol=ticks_by_sym,
        start=start,
        end=end,
        _ticks_from_adapters=bool(ticks_by_sym),
    )


__all__ = [
    "BarArraySeries",
    "BarTimestampAlignment",
    "DataInput",
    "QuantizedOhlcv",
    "SingleDataSource",
    "TimeBound",
    "_PreparedDataset",
    "_align_reference_series_asof",
    "_prepare_dataset",
    "_prepare_execution_dataset",
    "_require_pandas",
    "_series_to_bars_and_quantized",
    "infer_price_precision",
    "normalize_ohlcv_frame",
    "resample_closed_bars",
    "series_to_nautilus_bars",
]
