"""OHLCV data ingestion, closed-bar HTF resampling, precision inference, and dataset assembly."""

from __future__ import annotations

import io
import logging
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, TypeIs

import numpy as np
import polars as pl
from nautilus_trader.model import (
    FIXED_PRECISION,
    FIXED_SCALAR,
    Bar,
    BarType,
    InstrumentId,
    NautilusDataType,
    Price,
    Quantity,
    QuoteTick,
    TradeTick,
)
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
type SingleDataSource = pl.DataFrame | pl.LazyFrame | pd.DataFrame | str | Path
type BarSource = SingleDataSource | BarArraySeries | Sequence[Bar]
type NautilusDataItem = Bar | QuoteTick | TradeTick
type DataInput = (
    BarSource
    | ParquetDataCatalog
    | AdapterDataBundle
    | Sequence[NautilusDataItem]
    | Mapping[str, BarSource | Mapping[str, BarSource]]
)

_TIMESTAMP_CANDIDATES: Final[tuple[str, ...]] = (
    "ts_event",
    "timestamp",
    "datetime",
    "date",
    "time",
    "ts_init",
)
_REQUIRED_OHLCV: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
_DATA_FILE_SUFFIXES: Final[frozenset[str]] = frozenset({".parquet", ".pq", ".csv"})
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
_FIXED_PRECISION: Final[int] = int(FIXED_PRECISION)
_FIXED_SCALAR: Final[float] = float(FIXED_SCALAR)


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


def _empty_bar_series(aux_keys: Iterable[str] = ()) -> BarArraySeries:
    """Construct an empty ``BarArraySeries`` preserving ``aux`` column keys."""
    return BarArraySeries(
        ts_event=np.empty(0, dtype=np.int64),
        open=np.empty(0, dtype=np.float64),
        high=np.empty(0, dtype=np.float64),
        low=np.empty(0, dtype=np.float64),
        close=np.empty(0, dtype=np.float64),
        volume=np.empty(0, dtype=np.float64),
        aux={k: np.empty(0, dtype=np.float64) for k in aux_keys},
    )


def _validate_bar_timestamps(bar_timestamps: BarTimestampAlignment) -> None:
    if bar_timestamps not in ("close", "open"):
        raise InvalidExprError(f"bar_timestamps must be 'close' or 'open', got {bar_timestamps!r}.")


def _datetime_to_utc_ns(dt_utc: datetime, *, frac: str | None = None) -> int:
    sub_ns = (
        int(frac.ljust(9, "0"))
        if frac is not None
        else dt_utc.microsecond * 1_000 + int(getattr(dt_utc, "nanosecond", 0))
    )
    dt_sec = datetime(
        dt_utc.year,
        dt_utc.month,
        dt_utc.day,
        dt_utc.hour,
        dt_utc.minute,
        dt_utc.second,
        tzinfo=UTC,
    )
    delta = dt_sec - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + sub_ns


def _date_to_bound_ns(d: date, *, bound: Literal["start", "end"]) -> int:
    day_start_ns = (datetime(d.year, d.month, d.day, tzinfo=UTC) - _EPOCH_UTC).days * _DAY_NS
    return day_start_ns if bound == "start" else day_start_ns + _DAY_NS - 1


def _parse_bound_token(value: TimeBound, *, bound: str) -> date | tuple[datetime, str | None]:
    if type(value).__name__ == "NaTType":
        raise InvalidExprError(f"Invalid {bound} timestamp: NaT is not a valid time bound.")
    if isinstance(value, datetime):
        dt_utc = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return dt_utc, None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise InvalidExprError(f"Invalid {bound} timestamp: empty string.")
        if _DATE_ONLY_RE.match(raw):
            try:
                return date.fromisoformat(raw)
            except ValueError as exc:
                raise InvalidExprError(f"Invalid {bound} date {value!r}: {exc}.") from exc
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
        try:
            parsed_dt = datetime.fromisoformat(raw.replace(",", "."))
        except ValueError as exc:
            raise InvalidExprError(f"Invalid {bound} timestamp {value!r}: {exc}.") from exc
        dt_utc = (
            parsed_dt.replace(tzinfo=UTC) if parsed_dt.tzinfo is None else parsed_dt.astimezone(UTC)
        )
        return dt_utc, frac
    raise InvalidExprError(
        f"Invalid {bound} bound type {type(value).__name__!r}; expected str, datetime, or date."
    )


def _parse_time_bound_ns(value: TimeBound, *, bound: Literal["start", "end"]) -> int:
    """Parse ``start`` or ``end`` bound (ISO string, ``datetime``, or ``date``) into UTC ns."""
    parsed = _parse_bound_token(value, bound=bound)
    if isinstance(parsed, tuple):
        return _datetime_to_utc_ns(parsed[0], frac=parsed[1])
    return _date_to_bound_ns(parsed, bound=bound)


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
    """Format a validated ``TimeBound`` as a canonical UTC ISO-8601 string for adapters."""
    if value is None:
        return None
    parsed = _parse_bound_token(value, bound="start")
    if isinstance(parsed, tuple):
        dt_utc, frac = parsed
        if frac is not None and len(frac) > 6:
            base_iso = dt_utc.replace(microsecond=0).isoformat()
            return f"{base_iso[:-6]}.{frac.ljust(9, '0')}{base_iso[-6:]}"
        return dt_utc.isoformat()
    return parsed.isoformat()


def _window_slice_bounds(
    ts: np.ndarray, start_ns: int | None, end_ns: int | None
) -> tuple[int, int]:
    n = int(ts.shape[0])
    lo = int(np.searchsorted(ts, start_ns, side="left")) if start_ns is not None else 0
    hi = int(np.searchsorted(ts, end_ns, side="right")) if end_ns is not None else n
    return lo, hi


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
    lo, hi = _window_slice_bounds(ts, start_ns, end_ns)
    if lo == 0 and hi == int(ts.shape[0]):
        return series
    if lo >= hi:
        return _empty_bar_series(series.aux)
    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts[lo:hi], dtype=np.int64),
        open=np.ascontiguousarray(series.open[lo:hi], dtype=np.float64),
        high=np.ascontiguousarray(series.high[lo:hi], dtype=np.float64),
        low=np.ascontiguousarray(series.low[lo:hi], dtype=np.float64),
        close=np.ascontiguousarray(series.close[lo:hi], dtype=np.float64),
        volume=np.ascontiguousarray(series.volume[lo:hi], dtype=np.float64),
        aux={k: np.ascontiguousarray(v[lo:hi], dtype=np.float64) for k, v in series.aux.items()},
    )


def _tick_causal_ts_ns(tick: Any) -> int:
    ts_ev = int(tick.ts_event)
    ts_in = getattr(tick, "ts_init", None)
    return max(ts_ev, int(ts_in)) if ts_in is not None else ts_ev


def _slice_ticks_window(
    ticks: Sequence[Any],
    *,
    start_ns: int | None,
    end_ns: int | None,
) -> list[Any]:
    """Causally slice tick objects by ``max(ts_event, ts_init)`` to ``[start_ns, end_ns]``."""
    if not ticks or (start_ns is None and end_ns is None):
        return list(ticks)
    return [
        tick
        for tick in ticks
        for ts_ns in (_tick_causal_ts_ns(tick),)
        if (start_ns is None or ts_ns >= start_ns) and (end_ns is None or ts_ns <= end_ns)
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


def _epoch_ns_scale(max_abs: float) -> int:
    if max_abs < _EPOCH_SEC_CUTOFF:
        return 1_000_000_000
    if max_abs < _EPOCH_MS_CUTOFF:
        return 1_000_000
    return 1_000 if max_abs < _EPOCH_US_CUTOFF else 1


def _extract_col_timestamps_ns(series: pl.Series, ts_col: str) -> np.ndarray:
    if series.null_count() > 0:
        raise CompilationError(f"Timestamp column {ts_col!r} cannot contain null values.")
    dtype = series.dtype
    dt_s: pl.Series | None = None
    if isinstance(dtype, pl.Datetime):
        dt_s = series.dt.convert_time_zone("UTC")
    elif dtype == pl.Date:
        dt_s = series.cast(pl.Datetime("ns", "UTC"))
    elif dtype == pl.String:
        try:
            dt_s = series.str.to_datetime(time_unit="ns", time_zone="UTC")
        except pl.exceptions.PolarsError as exc:
            raise CompilationError(
                f"Failed to parse string timestamp column {ts_col!r}: {exc}."
            ) from exc
    if dt_s is not None:
        return dt_s.dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
    if dtype.is_integer():
        arr = series.to_numpy().astype(np.int64, copy=False)
        if arr.size == 0:
            return arr
        scale = _epoch_ns_scale(max(abs(int(np.min(arr))), abs(int(np.max(arr)))))
        return arr * scale if scale != 1 else arr
    if dtype.is_float():
        f_arr = series.to_numpy().astype(np.float64, copy=False)
        if f_arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if not bool(np.all(np.isfinite(f_arr))):
            raise CompilationError(
                f"Timestamp column {ts_col!r} cannot contain NaN or infinite values."
            )
        scale = _epoch_ns_scale(max(abs(float(np.min(f_arr))), abs(float(np.max(f_arr)))))
        return np.rint(f_arr * float(scale)).astype(np.int64)

    raise CompilationError(f"Unsupported timestamp column dtype {dtype} for column {ts_col!r}.")


def _extract_timestamps_ns(df: pl.DataFrame, *, shift_open_ns: int = 0) -> np.ndarray:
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

    ts = _extract_col_timestamps_ns(df.get_column(ts_col), ts_col)
    if shift_open_ns:
        ts = ts + shift_open_ns
    ts_init_col = lower_map.get("ts_init")
    if ts_init_col is not None and ts_init_col != ts_col:
        ts_init_ns = _extract_col_timestamps_ns(df.get_column(ts_init_col), ts_init_col)
        ts = np.maximum(ts, ts_init_ns)
    return ts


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

    def _masked(vals: Iterable[Any], cast_fn: Any, mask: list[bool]) -> list[Any]:
        return [None if is_na else cast_fn(v) for is_na, v in zip(mask, vals, strict=True)]

    cols: list[pl.Series] = []
    for raw_col in pdf.columns:
        col_name = str(raw_col)
        s = pdf[raw_col]
        na_mask = s.isna()
        has_na = bool(na_mask.any())
        mask_list = na_mask.tolist() if has_na else []
        if pd.api.types.is_datetime64_any_dtype(s.dtype):
            dt_ns = pd.to_datetime(s, utc=True).dt.as_unit("ns").astype("int64")
            vals_ns: Any = _masked(dt_ns.tolist(), int, mask_list) if has_na else dt_ns.to_numpy()
            epoch_s = pl.Series(col_name, vals_ns, dtype=pl.Int64)
            cols.append(pl.from_epoch(epoch_s, time_unit="ns").dt.replace_time_zone("UTC"))
        elif pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_integer_dtype(s.dtype):
            is_b = pd.api.types.is_bool_dtype(s.dtype)
            py_t: Any = bool if is_b else int
            np_t: Any = np.bool_ if is_b else np.int64
            pl_t: Any = pl.Boolean if is_b else pl.Int64
            cols.append(
                pl.Series(col_name, _masked(s.tolist(), py_t, mask_list), dtype=pl_t)
                if has_na
                else pl.Series(col_name, s.to_numpy(dtype=np_t))
            )
        elif pd.api.types.is_float_dtype(s.dtype):
            cols.append(pl.Series(col_name, s.to_numpy(dtype=np.float64, na_value=np.nan)))
        else:
            vals_str = (
                _masked(s.tolist(), str, mask_list) if has_na else [str(v) for v in s.tolist()]
            )
            cols.append(pl.Series(col_name, vals_str, dtype=pl.String))
    return pl.DataFrame(cols)


def _to_polars_frame(source: SingleDataSource) -> pl.DataFrame:
    if isinstance(source, pl.DataFrame):
        return source
    if isinstance(source, pl.LazyFrame):
        return source.collect()
    if _is_pandas_dataframe(source):
        return _pandas_to_polars_no_pyarrow(source)
    if isinstance(source, str | Path):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise CompilationError(f"Data file not found: {path}.")
        is_csv = path.suffix.lower() == ".csv"
        try:
            return (
                pl.read_csv(path, try_parse_dates=True, infer_schema_length=10_000)
                if is_csv
                else pl.read_parquet(path)
            )
        except pl.exceptions.PolarsError as exc:
            kind = "CSV" if is_csv else "Parquet"
            raise CompilationError(f"Failed to read {kind} file {path}: {exc}.") from exc
    raise CompilationError(f"Unsupported data source type {type(source).__name__!r}.")


def _sort_unique_ts(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if ts.size <= 1 or bool(np.all(ts[1:] > ts[:-1])):
        return ts, None
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    if bool(np.any(np.diff(ts) <= 0)):
        raise CompilationError("Duplicate timestamps detected in single-symbol OHLCV series.")
    return ts, order


def _validate_ohlcv_arrays(ohlcv: Mapping[str, np.ndarray]) -> None:
    if not all(bool(np.all(np.isfinite(arr))) for arr in ohlcv.values()):
        raise CompilationError("OHLCV columns cannot contain NaN or infinite values.")
    if bool(np.any(ohlcv["volume"] < 0.0)):
        raise CompilationError("Volume column cannot contain negative values.")


def _coerce_bar_series_col(raw: Any, label: str, n: int) -> np.ndarray:
    raw_np = np.asarray(raw)
    if np.issubdtype(raw_np.dtype, np.bool_):
        raise CompilationError(f"BarArraySeries {label} must be numeric float64, got bool.")
    try:
        arr = np.asarray(raw_np, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CompilationError(f"BarArraySeries {label} cannot be cast to float64: {exc}.") from exc
    if arr.ndim != 1 or int(arr.shape[0]) != n:
        raise CompilationError(
            f"BarArraySeries {label} shape {arr.shape} does not match ts_event length {n}."
        )
    return arr


def _validate_or_normalize_bar_series(series: BarArraySeries) -> BarArraySeries:
    """Validate and normalize a ``BarArraySeries`` without mutating caller arrays or ``aux``."""
    ts_raw = np.asarray(series.ts_event)
    if ts_raw.ndim != 1:
        raise CompilationError(f"BarArraySeries ts_event must be 1-D, got shape {ts_raw.shape}.")
    if ts_raw.size == 0:
        raise CompilationError("OHLCV BarArraySeries cannot be empty.")
    if np.issubdtype(ts_raw.dtype, np.bool_) or not (
        np.issubdtype(ts_raw.dtype, np.integer) or np.issubdtype(ts_raw.dtype, np.floating)
    ):
        raise CompilationError(
            f"BarArraySeries ts_event must be numeric nanoseconds, got dtype {ts_raw.dtype}."
        )
    if np.issubdtype(ts_raw.dtype, np.floating) and not bool(np.all(np.isfinite(ts_raw))):
        raise CompilationError("BarArraySeries ts_event cannot contain NaN or infinite values.")
    ts = np.asarray(ts_raw, dtype=np.int64)
    n = int(ts.shape[0])

    ohlcv_arrs = {
        col: _coerce_bar_series_col(getattr(series, col), repr(col), n) for col in _REQUIRED_OHLCV
    }
    _validate_ohlcv_arrays(ohlcv_arrs)

    if not isinstance(series.aux, Mapping):
        raise CompilationError(
            f"BarArraySeries aux must be a mapping, got {type(series.aux).__name__!r}."
        )
    raw_aux = {
        str(aux_k): _coerce_bar_series_col(aux_v, f"aux[{aux_k!r}]", n)
        for aux_k, aux_v in series.aux.items()
    }

    ts, order = _sort_unique_ts(ts)

    def _ordered_f64(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr if order is None else arr[order], dtype=np.float64)

    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts, dtype=np.int64),
        open=_ordered_f64(ohlcv_arrs["open"]),
        high=_ordered_f64(ohlcv_arrs["high"]),
        low=_ordered_f64(ohlcv_arrs["low"]),
        close=_ordered_f64(ohlcv_arrs["close"]),
        volume=_ordered_f64(ohlcv_arrs["volume"]),
        aux={k: _ordered_f64(v) for k, v in raw_aux.items()},
    )


def _normalize_ohlcv_frame_window(
    source: SingleDataSource,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment = "close",
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> BarArraySeries:
    """Normalize an OHLCV frame into sorted UTC ns arrays with optional ``[start, end]`` slice."""
    _validate_bar_timestamps(bar_timestamps)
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

    skip_lower = set(_TIMESTAMP_CANDIDATES) | set(_REQUIRED_OHLCV) | {"symbol"}
    aux_col_names = [
        raw_col
        for raw_col in df.columns
        if raw_col.lower() not in skip_lower and df.get_column(raw_col).dtype.is_numeric()
    ]

    ts, order = _sort_unique_ts(
        _extract_timestamps_ns(df, shift_open_ns=base_ns if bar_timestamps == "open" else 0)
    )

    if start_ns is not None or end_ns is not None:
        n = int(ts.shape[0])
        lo, hi = _window_slice_bounds(ts, start_ns, end_ns)
        if lo >= hi:
            return _empty_bar_series(aux_col_names)
        if lo > 0 or hi < n:
            ts = ts[lo:hi]
            if order is None:
                df = df.slice(lo, hi - lo)
            else:
                order = order[lo:hi]

    def _extract_ordered_col(col_name: str, *, fill_nan: bool = False) -> np.ndarray:
        col_s = df.get_column(col_name).cast(pl.Float64)
        if fill_nan:
            col_s = col_s.fill_null(math.nan)
        arr = col_s.to_numpy()
        return np.ascontiguousarray(arr if order is None else arr[order], dtype=np.float64)

    ohlcv = {col: _extract_ordered_col(lower_map[col]) for col in _REQUIRED_OHLCV}
    _validate_ohlcv_arrays(ohlcv)
    aux_cols = {raw_col: _extract_ordered_col(raw_col, fill_nan=True) for raw_col in aux_col_names}

    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts, dtype=np.int64),
        open=ohlcv["open"],
        high=ohlcv["high"],
        low=ohlcv["low"],
        close=ohlcv["close"],
        volume=ohlcv["volume"],
        aux=aux_cols,
    )


def normalize_ohlcv_frame(
    source: SingleDataSource,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment = "close",
) -> BarArraySeries:
    """Normalize a single-symbol Polars/Pandas/Parquet frame into sorted UTC ns OHLCV arrays."""
    return _normalize_ohlcv_frame_window(
        source,
        timeframe=timeframe,
        bar_timestamps=bar_timestamps,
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
        return _empty_bar_series(src.aux)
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
            if agg in ("sum", "mean"):
                res = np.add.reduceat(sl_arr, rel_starts)
                if agg == "mean":
                    res = res / (v_ends - v_starts).astype(np.float64)
            else:
                res = sl_arr[rel_ends - 1]
        elif agg in ("sum", "mean"):
            fin_counts = np.add.reduceat(fin.astype(np.int64), rel_starts)
            sums = np.add.reduceat(np.where(fin, sl_arr, 0.0), rel_starts)
            has_fin = fin_counts > 0
            vals = sums / np.where(has_fin, fin_counts, 1) if agg == "mean" else sums
            res = np.where(has_fin, vals, np.nan)
        else:
            if arange_idx is None:
                arange_idx = np.arange(seg_len, dtype=np.intp)
            last_fin = np.maximum.reduceat(np.where(fin, arange_idx, -1), rel_starts)
            res = np.where(last_fin >= 0, sl_arr[np.maximum(last_fin, 0)], np.nan)
        out_aux[aux_name] = np.ascontiguousarray(res, dtype=np.float64)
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
    starts = np.concatenate((np.zeros(1, dtype=np.intp), change))
    ends = np.concatenate((change, np.array([n], dtype=np.intp)))
    unique_closes = bucket_closes[starts]

    valid_idx = np.flatnonzero(
        ((unique_closes - target_ns) >= first_open_ns) & (unique_closes <= last_close_ns)
    )
    if valid_idx.size == 0:
        return _empty_bar_series(base.aux)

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
    observed = 2 if min_px >= 100.0 else (4 if min_px >= 1.0 else (6 if min_px >= 0.01 else 8))
    for val in sample:
        text = f"{val:.8f}".rstrip("0")
        dot_idx = text.find(".")
        if dot_idx >= 0 and (frac_len := len(text) - dot_idx - 1) > observed:
            observed = frac_len
            if observed >= 8:
                return 8
    return min(max(observed, 2), 8)


def _infer_arrays_price_precision(*arrays: np.ndarray) -> int:
    min_px = math.inf
    sample: list[float] = []
    remaining = _PRICE_SAMPLE_LIMIT
    for arr in arrays:
        if arr.size == 0:
            continue
        arr_min = float(np.min(arr))
        src = arr if arr_min > 0.0 else arr[arr > 0.0]
        if src.size == 0:
            continue
        min_px = min(min_px, arr_min if arr_min > 0.0 else float(np.min(src)))
        if remaining > 0:
            take = src[: min(src.size, remaining)].tolist()
            sample.extend(take)
            remaining -= len(take)
    return _precision_from_min_and_sample(min_px, sample) if math.isfinite(min_px) else 4


def infer_price_precision(prices: np.ndarray) -> int:
    """Infer tick decimal precision in ``[2, 8]`` from observed positive prices."""
    return _infer_arrays_price_precision(prices)


def _infer_ohlc_price_precision(series: BarArraySeries) -> int:
    """Infer tick precision across OHLC without allocating a 4N concatenated array."""
    if len(series) == 0:
        return 4
    return _infer_arrays_price_precision(series.open, series.high, series.low, series.close)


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
    symbols: Sequence[str] | None = None,
    instruments: InstrumentsInput | None,
    referenced_symbols: frozenset[str],
    venue_spec: VenueSpec,
    stem_fallback: str | None = None,
) -> str:
    if symbol is not None:
        return validate_symbol(symbol)
    if symbols is not None and len(symbols) == 1:
        return validate_symbol(symbols[0])
    if (
        stem_fallback is not None
        and instruments is None
        and not referenced_symbols
        and symbols is None
    ):
        return validate_symbol(stem_fallback)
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
    start_ns: int | None = None,
    end_ns: int | None = None,
    keep_syms: frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, BarArraySeries]], set[str]]:
    lower_map = {c.lower(): c for c in df.columns}
    sym_col = lower_map.get("symbol")
    if sym_col is None:
        avail = {default_alias}
        if keep_syms is not None and default_alias not in keep_syms:
            return {}, avail
        return (
            {
                default_alias: {
                    timeframe: _normalize_ohlcv_frame_window(
                        df,
                        timeframe=timeframe,
                        bar_timestamps=bar_timestamps,
                        start_ns=start_ns,
                        end_ns=end_ns,
                    )
                }
            },
            avail,
        )

    partitions = df.partition_by(sym_col, as_dict=True, maintain_order=True)
    out: dict[str, dict[str, BarArraySeries]] = {}
    avail_syms: set[str] = set()
    for key_tuple, sub_df in partitions.items():
        raw_sym = str(key_tuple[0])
        valid_sym = validate_symbol(raw_sym)
        avail_syms.add(valid_sym)
        if keep_syms is not None and valid_sym not in keep_syms:
            continue
        out[valid_sym] = {
            timeframe: _normalize_ohlcv_frame_window(
                sub_df.drop(sym_col),
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
                start_ns=start_ns,
                end_ns=end_ns,
            )
        }
    return out, avail_syms


def _alias_from_instrument_id(iid: InstrumentId) -> str:
    raw_code = iid.symbol.value
    if raw_code.endswith("-USD-PERP"):
        return raw_code[:-9]
    if raw_code.endswith("-PERP"):
        return raw_code[:-5]
    return raw_code


def _bars_to_series(
    bars: Sequence[Bar],
    *,
    timeframe: str | None = None,
    bar_timestamps: BarTimestampAlignment = "close",
) -> BarArraySeries:
    _validate_bar_timestamps(bar_timestamps)
    if not bars:
        raise CompilationError("OHLCV Bar sequence cannot be empty.")
    offset_ns = (
        parse_timeframe_ns(timeframe) if (bar_timestamps == "open" and timeframe is not None) else 0
    )
    keyed = sorted(
        ((max(int(b.ts_event) + offset_ns, int(b.ts_init)), idx, b) for idx, b in enumerate(bars)),
        key=lambda item: item[0],
    )
    ts_arr = np.asarray([item[0] for item in keyed], dtype=np.int64)
    if ts_arr.size > 1 and bool(np.any(np.diff(ts_arr) <= 0)):
        raise CompilationError("Duplicate timestamps detected in single-symbol OHLCV series.")
    ohlcv = {
        col: np.ascontiguousarray(
            [getattr(item[2], col).as_double() for item in keyed], dtype=np.float64
        )
        for col in _REQUIRED_OHLCV
    }
    _validate_ohlcv_arrays(ohlcv)
    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts_arr, dtype=np.int64),
        open=ohlcv["open"],
        high=ohlcv["high"],
        low=ohlcv["low"],
        close=ohlcv["close"],
        volume=ohlcv["volume"],
    )


def _bar_type_to_tf_str(bar_type: BarType) -> str | None:
    spec = bar_type.spec
    unit = _BAR_AGG_TO_UNIT.get(spec.aggregation)
    return f"{int(spec.step)}{unit}" if unit is not None else None


def _resolve_iids_by_alias(
    iids: Iterable[InstrumentId],
    *,
    keep_syms: frozenset[str] | None,
    source_label: str,
    validate_alias: bool = False,
) -> tuple[dict[str, InstrumentId], set[str]]:
    full_inst_map: dict[str, InstrumentId] = {}
    for iid in iids:
        raw_alias = _alias_from_instrument_id(iid)
        alias = validate_symbol(raw_alias) if validate_alias else raw_alias
        if alias in full_inst_map:
            raise CompilationError(
                f"Ambiguous {source_label} symbol alias {alias!r}; "
                "pass explicit instruments mapping."
            )
        full_inst_map[alias] = iid
    avail_syms = set(full_inst_map)
    inst_map = (
        {k: v for k, v in full_inst_map.items() if k in keep_syms}
        if keep_syms is not None
        else full_inst_map
    )
    return inst_map, avail_syms


def _group_and_slice_bars(
    bars: Iterable[Bar],
    inst_map: Mapping[str, InstrumentId],
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    start_ns: int | None,
    end_ns: int | None,
    reference_symbols: frozenset[str],
    source_label: str,
) -> tuple[dict[str, dict[str, list[Bar]]], dict[str, dict[str, BarArraySeries]]]:
    id_to_alias = {iid: alias for alias, iid in inst_map.items()}
    grouped: dict[str, dict[str, list[Bar]]] = {alias: {} for alias in inst_map}
    for bar in bars:
        alias = id_to_alias.get(bar.bar_type.instrument_id)
        if alias is not None and (tf := _bar_type_to_tf_str(bar.bar_type)) is not None:
            grouped[alias].setdefault(tf, []).append(bar)

    series_map: dict[str, dict[str, BarArraySeries]] = {}
    for alias, tf_dict in grouped.items():
        if not tf_dict or (
            alias not in reference_symbols and (timeframe not in tf_dict or not tf_dict[timeframe])
        ):
            raise CompilationError(
                f"{source_label} has no base timeframe ({timeframe!r}) bars for {alias!r}."
            )
        series_map[alias] = {
            tf: _slice_bar_series(
                _bars_to_series(blist, timeframe=tf, bar_timestamps=bar_timestamps),
                start_ns=start_ns,
                end_ns=end_ns,
            )
            for tf, blist in tf_dict.items()
            if blist
        }
    return grouped, series_map


def _catalog_arrow_to_series(
    df: pl.DataFrame,
    inst_map: Mapping[str, InstrumentId],
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    start_ns: int | None,
    end_ns: int | None,
    reference_symbols: frozenset[str],
) -> dict[str, dict[str, BarArraySeries]]:
    id_to_alias = {iid: alias for alias, iid in inst_map.items()}
    series_map: dict[str, dict[str, BarArraySeries]] = {alias: {} for alias in inst_map}
    if df.height > 0:
        for key_tuple, sub_df in df.partition_by(
            "bar_type", as_dict=True, maintain_order=True
        ).items():
            bt = BarType.from_str(str(key_tuple[0]))
            alias = id_to_alias.get(bt.instrument_id)
            if alias is None or (tf := _bar_type_to_tf_str(bt)) is None:
                continue
            offset_ns = parse_timeframe_ns(tf) if bar_timestamps == "open" else 0
            ts_ev = (
                sub_df.get_column("ts_event").dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
            )
            ts_in = (
                sub_df.get_column("ts_init").dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
            )
            ts_raw = np.maximum(ts_ev + offset_ns if offset_ns else ts_ev, ts_in)
            ts, order = _sort_unique_ts(ts_raw)
            ohlcv: dict[str, np.ndarray] = {}
            for col in _REQUIRED_OHLCV:
                col_arr = (
                    sub_df.get_column(col)
                    .cast(pl.Float64)
                    .to_numpy()
                    .astype(np.float64, copy=False)
                )
                ohlcv[col] = np.ascontiguousarray(
                    col_arr if order is None else col_arr[order],
                    dtype=np.float64,
                )
            _validate_ohlcv_arrays(ohlcv)
            series = BarArraySeries(
                ts_event=np.ascontiguousarray(ts, dtype=np.int64),
                open=ohlcv["open"],
                high=ohlcv["high"],
                low=ohlcv["low"],
                close=ohlcv["close"],
                volume=ohlcv["volume"],
            )
            series_map[alias][tf] = _slice_bar_series(series, start_ns=start_ns, end_ns=end_ns)

    has_window = start_ns is not None or end_ns is not None
    for alias, tf_dict in series_map.items():
        if alias not in reference_symbols and timeframe not in tf_dict:
            if has_window:
                tf_dict[timeframe] = _empty_bar_series()
            else:
                raise CompilationError(
                    f"ParquetDataCatalog has no base timeframe ({timeframe!r}) bars for {alias!r}."
                )
        elif not tf_dict and not has_window:
            raise CompilationError(
                f"ParquetDataCatalog has no base timeframe ({timeframe!r}) bars for {alias!r}."
            )
    return series_map


def _ingest_catalog(
    catalog: ParquetDataCatalog,
    *,
    timeframe: str,
    instruments: InstrumentsInput | None,
    bar_timestamps: BarTimestampAlignment = "close",
    reference_symbols: frozenset[str] = frozenset(),
    start_ns: int | None = None,
    end_ns: int | None = None,
    keep_syms: frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, BarArraySeries]], dict[str, InstrumentId], dict[str, int], set[str]]:
    cat_instruments = catalog.instruments()
    if not cat_instruments:
        raise CompilationError("ParquetDataCatalog contains no instruments.")

    by_id: dict[InstrumentId, Any] = {inst.id: inst for inst in cat_instruments}
    if instruments is not None:
        inst_map = resolve_instrument_map(instruments)
        avail_syms = set(inst_map)
    else:
        inst_map, avail_syms = _resolve_iids_by_alias(
            by_id, keep_syms=keep_syms, source_label="catalog"
        )
    if not inst_map:
        return {}, {}, {}, avail_syms

    identifiers = [str(iid) for iid in inst_map.values()]
    query_start_ns = start_ns
    if start_ns is not None and bar_timestamps == "open":
        pad_ns = max(parse_timeframe_ns(timeframe), 7 * _DAY_NS)
        query_start_ns = max(0, start_ns - pad_ns)

    arrow_fn = getattr(catalog, "query_data_arrow_bytes", None)
    series_map: dict[str, dict[str, BarArraySeries]] | None = None
    if callable(arrow_fn):
        try:
            raw_ipc = arrow_fn(
                NautilusDataType.Bar,
                identifiers=identifiers,
                start=query_start_ns,
                end=end_ns,
            )
            arrow_df = pl.read_ipc_stream(io.BytesIO(raw_ipc)) if raw_ipc else pl.DataFrame()
            series_map = _catalog_arrow_to_series(
                arrow_df,
                inst_map,
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
                start_ns=start_ns,
                end_ns=end_ns,
                reference_symbols=reference_symbols,
            )
        except AttributeError, NotImplementedError, TypeError:
            series_map = None

    if series_map is None:
        _, series_map = _group_and_slice_bars(
            catalog.query_bars(identifiers=identifiers, start=query_start_ns, end=end_ns),
            inst_map,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            start_ns=start_ns,
            end_ns=end_ns,
            reference_symbols=reference_symbols,
            source_label="ParquetDataCatalog",
        )
    precisions = {
        alias: int(cat_inst.price_precision)
        for alias, iid in inst_map.items()
        if (cat_inst := by_id.get(iid)) is not None
    }
    return series_map, inst_map, precisions, avail_syms


def _ingest_nautilus_sequence(
    items: Sequence[Any],
    *,
    timeframe: str,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    symbols: Sequence[str] | None,
    referenced_symbols: frozenset[str],
    reference_symbols: frozenset[str],
    bar_timestamps: BarTimestampAlignment,
    start_ns: int | None,
    end_ns: int | None,
    keep_syms: frozenset[str] | None = None,
) -> tuple[
    dict[str, dict[str, BarArraySeries]],
    dict[str, InstrumentId],
    dict[str, int],
    dict[str, list[Any]],
    set[str],
]:
    if not items:
        raise CompilationError("OHLCV Bar sequence cannot be empty.")
    bars: list[Bar] = []
    ticks: list[Any] = []
    for item in items:
        if isinstance(item, Bar):
            bars.append(item)
        elif isinstance(item, QuoteTick | TradeTick) or (
            hasattr(item, "ts_event") and hasattr(item, "instrument_id")
        ):
            ticks.append(item)
        else:
            raise CompilationError(
                f"Unsupported item type {type(item).__name__!r} in data sequence; "
                "expected Nautilus Bar, QuoteTick, or TradeTick."
            )
    if not bars:
        raise CompilationError("Data sequence contains no Nautilus Bar objects.")

    unique_iids = list(dict.fromkeys(b.bar_type.instrument_id for b in bars))
    single_sym_override = (
        validate_symbol(symbol)
        if symbol is not None
        else (validate_symbol(symbols[0]) if symbols is not None and len(symbols) == 1 else None)
    )
    if instruments is not None:
        inst_map = resolve_instrument_map(instruments)
        avail_syms = set(inst_map)
    elif len(unique_iids) == 1 and (
        single_sym_override is not None or len(referenced_symbols) == 1
    ):
        alias = single_sym_override or next(iter(referenced_symbols))
        inst_map = {alias: unique_iids[0]}
        avail_syms = {alias}
    else:
        inst_map, avail_syms = _resolve_iids_by_alias(
            unique_iids,
            keep_syms=keep_syms,
            source_label="Bar sequence",
            validate_alias=True,
        )
    if not inst_map:
        return {}, {}, {}, {}, avail_syms

    grouped, series_map = _group_and_slice_bars(
        bars,
        inst_map,
        timeframe=timeframe,
        bar_timestamps=bar_timestamps,
        start_ns=start_ns,
        end_ns=end_ns,
        reference_symbols=reference_symbols,
        source_label="Bar sequence",
    )
    precisions = {
        alias: int((tf_dict.get(timeframe) or next(iter(tf_dict.values())))[0].open.precision)
        for alias, tf_dict in grouped.items()
    }
    id_to_alias = {iid: alias for alias, iid in inst_map.items()}
    grouped_ticks: dict[str, list[Any]] = {}
    for tick in ticks:
        if (alias := id_to_alias.get(tick.instrument_id)) is not None:
            grouped_ticks.setdefault(alias, []).append(tick)
    return series_map, inst_map, precisions, grouped_ticks, avail_syms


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
    src: BarSource,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> BarArraySeries:
    if isinstance(src, BarArraySeries):
        parse_timeframe_ns(timeframe)
        _validate_bar_timestamps(bar_timestamps)
        return _slice_bar_series(
            _validate_or_normalize_bar_series(src),
            start_ns=start_ns,
            end_ns=end_ns,
        )
    if isinstance(src, Sequence) and not isinstance(src, str):
        if not src:
            raise CompilationError("OHLCV Bar sequence cannot be empty.")
        if not all(isinstance(b, Bar) for b in src):
            raise CompilationError(
                "Bar sequence inside symbol mapping must contain only Nautilus Bar objects."
            )
        return _slice_bar_series(
            _bars_to_series(src, timeframe=timeframe, bar_timestamps=bar_timestamps),
            start_ns=start_ns,
            end_ns=end_ns,
        )
    return _normalize_ohlcv_frame_window(
        src,
        timeframe=timeframe,
        bar_timestamps=bar_timestamps,
        start_ns=start_ns,
        end_ns=end_ns,
    )


def _ingest_mapping_data(
    mapping_data: Mapping[str, Any],
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    reference_symbols: frozenset[str],
    start_ns: int | None,
    end_ns: int | None,
    keep_syms: frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, BarArraySeries]], set[str]]:
    if not mapping_data:
        raise CompilationError("data mapping cannot be empty.")
    user_series: dict[str, dict[str, BarArraySeries]] = {}
    avail_syms: set[str] = set()
    for raw_sym, val in mapping_data.items():
        sym_alias = validate_symbol(raw_sym)
        avail_syms.add(sym_alias)
        if keep_syms is not None and sym_alias not in keep_syms:
            continue
        raw_tfs = val if isinstance(val, Mapping) else {timeframe: val}
        tf_map_u = {
            tf_key: _ingest_single_bar_source(
                tf_src,
                timeframe=tf_key,
                bar_timestamps=bar_timestamps,
                start_ns=start_ns,
                end_ns=end_ns,
            )
            for tf_key, tf_src in raw_tfs.items()
        }
        if timeframe not in tf_map_u and sym_alias not in reference_symbols:
            raise CompilationError(
                f"Nested timeframe mapping for {sym_alias!r} missing base timeframe {timeframe!r}."
            )
        user_series[sym_alias] = tf_map_u
    return user_series, avail_syms


def _ingest_user_data(
    data: DataInput,
    *,
    timeframe: str,
    venue_spec: VenueSpec,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    symbols: Sequence[str] | None = None,
    referenced_symbols: frozenset[str],
    bar_timestamps: BarTimestampAlignment,
    reference_symbols: frozenset[str],
    start_ns: int | None = None,
    end_ns: int | None = None,
    keep_syms: frozenset[str] | None = None,
) -> tuple[
    dict[str, dict[str, BarArraySeries]],
    dict[str, InstrumentId] | None,
    dict[str, int],
    dict[str, list[Any]],
    set[str],
]:
    if isinstance(data, BarArraySeries):
        default_alias = _default_single_alias(
            symbol=symbol,
            symbols=symbols,
            instruments=instruments,
            referenced_symbols=referenced_symbols,
            venue_spec=venue_spec,
        )
        ingested = _ingest_single_bar_source(
            data,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            start_ns=start_ns,
            end_ns=end_ns,
        )
        avail = {default_alias}
        if keep_syms is not None and default_alias not in keep_syms:
            return {}, None, {}, {}, avail
        return {default_alias: {timeframe: ingested}}, None, {}, {}, avail
    if isinstance(data, str | Path):
        path = Path(data)
        if not path.exists():
            raise CompilationError(f"Data path does not exist: {path}.")
        if path.is_dir():
            data_files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _DATA_FILE_SUFFIXES
            )
            if (path / "data").is_dir() or not data_files:
                data = ParquetDataCatalog(str(path))
            else:
                paired = [(validate_symbol(p.stem), p) for p in data_files]
                avail_dir = {sym for sym, _ in paired}
                dir_series = {
                    sym: {
                        timeframe: _normalize_ohlcv_frame_window(
                            p,
                            timeframe=timeframe,
                            bar_timestamps=bar_timestamps,
                            start_ns=start_ns,
                            end_ns=end_ns,
                        )
                    }
                    for sym, p in paired
                    if keep_syms is None or sym in keep_syms
                }
                return dir_series, None, {}, {}, avail_dir
    if isinstance(data, ParquetDataCatalog):
        cat_series, cat_insts, cat_precs, avail = _ingest_catalog(
            data,
            timeframe=timeframe,
            instruments=instruments,
            bar_timestamps=bar_timestamps,
            reference_symbols=reference_symbols,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
        return cat_series, cat_insts, cat_precs, {}, avail
    if isinstance(data, AdapterDataBundle):
        bundle_refs = reference_symbols | frozenset(
            validate_symbol(s) for s in data.reference_symbols
        )
        bundle_series, avail = _ingest_mapping_data(
            data.bars,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            reference_symbols=bundle_refs,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
        bundle_ticks = {
            sym_v: list(v)
            for k, v in data.ticks.items()
            for sym_v in (validate_symbol(k),)
            if keep_syms is None or sym_v in keep_syms
        }
        return bundle_series, None, {}, bundle_ticks, avail
    if isinstance(data, pl.DataFrame | pl.LazyFrame | str | Path) or _is_pandas_dataframe(data):
        default_alias = _default_single_alias(
            symbol=symbol,
            symbols=symbols,
            instruments=instruments,
            referenced_symbols=referenced_symbols,
            venue_spec=venue_spec,
            stem_fallback=Path(data).stem if isinstance(data, str | Path) else None,
        )
        split_series, avail = _split_frame_or_single(
            _to_polars_frame(data),
            default_alias=default_alias,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
        return split_series, None, {}, {}, avail
    if isinstance(data, Mapping):
        map_series, avail = _ingest_mapping_data(
            data,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            reference_symbols=reference_symbols,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
        return map_series, None, {}, {}, avail
    if isinstance(data, Sequence) and not isinstance(data, bytes | bytearray):
        return _ingest_nautilus_sequence(
            data,
            timeframe=timeframe,
            instruments=instruments,
            symbol=symbol,
            symbols=symbols,
            referenced_symbols=referenced_symbols,
            reference_symbols=reference_symbols,
            bar_timestamps=bar_timestamps,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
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
    symbols: Sequence[str] | None = None,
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
    _parsed_bounds_ns: tuple[int | None, int | None] | None = None,
) -> _PreparedDataset:
    parse_timeframe_ns(timeframe)
    _validate_bar_timestamps(bar_timestamps)
    if symbols is not None:
        if isinstance(symbols, str | bytes | bytearray):
            raise InvalidExprError(
                "symbols must be a sequence of symbol strings (not a bare str); "
                "use symbol='...' for a single symbol."
            )
        if len(symbols) == 0:
            raise InvalidExprError("symbols cannot be empty when provided.")
    start_ns, end_ns = (
        _parsed_bounds_ns if _parsed_bounds_ns is not None else _parse_window_bounds_ns(start, end)
    )
    requested_traded_list: list[str] = []
    if symbol is not None:
        requested_traded_list.append(validate_symbol(symbol))
    if symbols is not None:
        requested_traded_list.extend(validate_symbol(s) for s in symbols)
    requested_traded = frozenset(requested_traded_list)

    explicit_inst_map: dict[str, InstrumentId] | None = None
    precisions: dict[str, int] = {}
    series_by_sym: dict[str, dict[str, BarArraySeries]] = {}
    effective_refs = reference_symbols
    merged_adapter_insts: dict[str, str] = dict(adapter_instruments) if adapter_instruments else {}
    merged_inst_specs: dict[str, Any] = (
        dict(adapter_instrument_specs) if adapter_instrument_specs else {}
    )

    if isinstance(data, AdapterDataBundle):
        explicit_traded: set[str] = set(requested_traded)
        if data.tradeable_symbols is not None:
            explicit_traded.update(validate_symbol(s) for s in data.tradeable_symbols)
        bundle_only_refs = frozenset(
            sv for s in data.reference_symbols if (sv := validate_symbol(s)) not in explicit_traded
        )
        effective_refs = effective_refs | bundle_only_refs
        for k, v in data.instruments.items():
            merged_adapter_insts[validate_symbol(k)] = v
        for k, v in data.instrument_specs.items():
            merged_inst_specs[validate_symbol(k)] = v

    keep_syms: frozenset[str] | None = (
        requested_traded | referenced_symbols | effective_refs
        if (data is not None and instruments is None and bool(requested_traded))
        else None
    )

    if adapter_bars:
        for raw_sym, tf_map in adapter_bars.items():
            series_by_sym[validate_symbol(raw_sym)] = {
                tf_key: normalize_ohlcv_frame(
                    tf_df,
                    timeframe=tf_key,
                    bar_timestamps="close",
                )
                for tf_key, tf_df in tf_map.items()
            }

    user_syms: set[str] = set()
    data_ticks: dict[str, list[Any]] = {}
    avail_user_syms: set[str] = set()
    if data is not None:
        (
            user_series,
            explicit_inst_map,
            user_precs,
            data_ticks,
            avail_user_syms,
        ) = _ingest_user_data(
            data,
            timeframe=timeframe,
            venue_spec=venue_spec,
            instruments=instruments,
            symbol=symbol,
            symbols=symbols,
            referenced_symbols=referenced_symbols,
            bar_timestamps=bar_timestamps,
            reference_symbols=effective_refs,
            start_ns=start_ns,
            end_ns=end_ns,
            keep_syms=keep_syms,
        )
        user_syms = set(user_series)
        for sym_k, tf_dict in user_series.items():
            precisions.pop(sym_k, None)
            series_by_sym[sym_k] = dict(tf_dict)
        precisions.update(user_precs)

    if keep_syms is not None:
        all_available = set(series_by_sym) | avail_user_syms
        missing_req = [s for s in dict.fromkeys(requested_traded_list) if s not in series_by_sym]
        if missing_req:
            raise CompilationError(
                f"Missing market data for requested symbol(s) {missing_req}; "
                f"available data aliases: {sorted(all_available)}."
            )
        series_by_sym = {k: v for k, v in series_by_sym.items() if k in keep_syms}
        if explicit_inst_map is not None:
            explicit_inst_map = {k: v for k, v in explicit_inst_map.items() if k in keep_syms}
        precisions = {k: v for k, v in precisions.items() if k in keep_syms}
        user_syms &= keep_syms
        data_ticks = {k: v for k, v in data_ticks.items() if validate_symbol(k) in keep_syms}
        merged_inst_specs = {k: v for k, v in merged_inst_specs.items() if k in keep_syms}

    if not series_by_sym:
        raise CompilationError(
            "No market data provided; pass data=... or attach data adapters via strategy.use(...)."
        )

    inst_map = _resolve_dataset_instruments(
        series_by_sym,
        explicit_inst_map=explicit_inst_map,
        instruments=instruments,
        adapter_instruments=merged_adapter_insts or None,
        reference_symbols=effective_refs,
        venue_spec=venue_spec,
    )
    if data is not None and (start_ns is not None or end_ns is not None):
        for alias in inst_map:
            if alias in effective_refs:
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
        reference_symbols=effective_refs,
        precisions=precisions,
    )
    has_window = start_ns is not None or end_ns is not None
    final_ticks: dict[str, list[Any]] = {}
    for tick_src, slice_cond in (
        (
            ticks_by_symbol,
            lambda sym_v: data is not None and (not _ticks_from_adapters or sym_v in user_syms),
        ),
        (data_ticks, lambda _sym_v: True),
    ):
        if not tick_src:
            continue
        for sym_k, tick_list in tick_src.items():
            sym_valid = validate_symbol(sym_k)
            if sym_valid in inst_map:
                final_ticks[sym_valid] = (
                    _slice_ticks_window(tick_list, start_ns=start_ns, end_ns=end_ns)
                    if has_window and slice_cond(sym_valid)
                    else list(tick_list)
                )
    return _PreparedDataset(
        timeframe=timeframe,
        venue_spec=venue_spec,
        instrument_id_strs={alias: str(iid) for alias, iid in inst_map.items()},
        price_precisions=precisions,
        bars_by_symbol_tf=completed_series,
        reference_symbols=frozenset(s for s in effective_refs if s in inst_map),
        instrument_specs={k: v for k, v in merged_inst_specs.items() if k in inst_map},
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
    bounds_ns = _parse_window_bounds_ns(start, end)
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

    is_bundle = isinstance(data, AdapterDataBundle)
    bundle_venue = data.venue_spec if is_bundle and isinstance(data.venue_spec, VenueSpec) else None
    bundle_fees = data.fees if is_bundle and isinstance(data.fees, Fees) else None
    effective_venue: str | VenueSpec = (
        venue if venue is not None else (adapter_venue or bundle_venue or "BINANCE_PERP")
    )
    effective_fees = fees if fees is not None else (adapter_fees or bundle_fees)
    venue_spec = resolve_venue_spec(
        effective_venue,
        fees=effective_fees,
    )
    return _prepare_dataset(
        data,
        timeframe=timeframe,
        required_timeframes=required_timeframes,
        venue_spec=venue_spec,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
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
        _parsed_bounds_ns=bounds_ns,
    )


__all__ = [
    "BarArraySeries",
    "BarSource",
    "BarTimestampAlignment",
    "DataInput",
    "NautilusDataItem",
    "QuantizedOhlcv",
    "SingleDataSource",
    "TimeBound",
    "_PreparedDataset",
    "_align_reference_series_asof",
    "_format_adapter_bound",
    "_parse_time_bound_ns",
    "_parse_window_bounds_ns",
    "_prepare_dataset",
    "_prepare_execution_dataset",
    "_require_pandas",
    "_series_to_bars_and_quantized",
    "_slice_bar_series",
    "_validate_or_normalize_bar_series",
    "infer_price_precision",
    "normalize_ohlcv_frame",
    "resample_closed_bars",
    "series_to_nautilus_bars",
]
