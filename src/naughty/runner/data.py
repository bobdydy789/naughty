"""OHLCV data ingestion, closed-bar HTF resampling, precision inference, and dataset assembly."""

import logging
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, TypeIs
lazy import io
lazy import time

import numpy as np
lazy import polars as pl
lazy from nautilus_trader.model import (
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
lazy from nautilus_trader.persistence import ParquetDataCatalog

from naughty.runner.venues import VenueSpec
lazy from naughty.expr import (
    CompilationError,
    FfillLimitInput,
    InvalidExprError,
    WallDurationInput,
    parse_timeframe_ns,
    parse_timeframe_spec,
    parse_wall_duration_ns,
    validate_symbol,
)
lazy from naughty.runner._stage1 import (
    _build_stage1_quantized_ohlcv,
    _plans_eligible_for_stage1_pruning,
    _try_adapter_two_stage_pruning,
    prune_never_picked_universe_symbols,
)
lazy from naughty.runner.venues import (
    _BAR_AGG_TO_UNIT,
    AssetClass,
    Fees,
    NautilusInstrument,
    make_bar_type,
    resolve_venue_spec,
)
lazy from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StrategyPlan,
    resolve_instrument_map,
)
lazy from naughty.streams import AUX_RESAMPLE_AGG, AdapterDataBundle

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
_HOUR_NS: Final[int] = 3_600 * 1_000_000_000
_DAY_NS: Final[int] = 86_400 * 1_000_000_000
_EPOCH_DATE: Final[date] = date(1970, 1, 1)
_DATE_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISO_DATETIME_RE: Final[re.Pattern[str]] = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,](\d+))?)?(?:[Zz]|[+-]\d{2}:?\d{2})?"
)
# 1970-01-05 00:00:00 UTC (first ISO Monday after Thursday 1970-01-01 epoch)
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS
_EPOCH_SEC_CUTOFF: Final[int] = 100_000_000_000
_EPOCH_MS_CUTOFF: Final[int] = 100_000_000_000_000
_EPOCH_US_CUTOFF: Final[int] = 100_000_000_000_000_000
_PRICE_SAMPLE_LIMIT: Final[int] = 256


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


def _make_bar_series(
    ts: np.ndarray,
    ohlcv: Mapping[str, np.ndarray],
    aux: Mapping[str, np.ndarray] | None = None,
    *,
    index: slice | np.ndarray | None = None,
) -> BarArraySeries:
    def _f64(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr if index is None else arr[index], dtype=np.float64)

    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts, dtype=np.int64),
        open=_f64(ohlcv["open"]),
        high=_f64(ohlcv["high"]),
        low=_f64(ohlcv["low"]),
        close=_f64(ohlcv["close"]),
        volume=_f64(ohlcv["volume"]),
        aux={k: _f64(v) for k, v in aux.items()} if aux else {},
    )


def _empty_bar_series(aux_keys: Iterable[str] = ()) -> BarArraySeries:
    """Construct an empty ``BarArraySeries`` preserving ``aux`` column keys."""
    empty_f = np.empty(0, dtype=np.float64)
    return BarArraySeries(
        ts_event=np.empty(0, dtype=np.int64),
        open=empty_f,
        high=empty_f,
        low=empty_f,
        close=empty_f,
        volume=empty_f,
        aux=dict.fromkeys(aux_keys, empty_f),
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
    secs = (
        (dt_utc.date() - _EPOCH_DATE).days * 86_400
        + dt_utc.hour * 3_600
        + dt_utc.minute * 60
        + dt_utc.second
    )
    return secs * 1_000_000_000 + sub_ns


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _parse_bound_token(value: TimeBound, *, bound: str) -> date | tuple[datetime, str | None]:
    if type(value).__name__ == "NaTType":
        raise InvalidExprError(f"Invalid {bound} timestamp: NaT is not a valid time bound.")
    if isinstance(value, datetime):
        return _to_utc(value), None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise InvalidExprError(f"Invalid {bound} timestamp: empty string.")
        if _DATE_ONLY_RE.fullmatch(raw):
            try:
                return date.fromisoformat(raw)
            except ValueError as exc:
                raise InvalidExprError(f"Invalid {bound} date {value!r}: {exc}.") from exc
        match = _ISO_DATETIME_RE.fullmatch(raw)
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
        return _to_utc(parsed_dt), frac
    raise InvalidExprError(
        f"Invalid {bound} bound type {type(value).__name__!r}; expected str, datetime, or date."
    )


def _parse_time_bound_ns(value: TimeBound, *, bound: Literal["start", "end"]) -> int:
    """Parse ``start`` or ``end`` bound (ISO string, ``datetime``, or ``date``) into UTC ns."""
    parsed = _parse_bound_token(value, bound=bound)
    if isinstance(parsed, tuple):
        return _datetime_to_utc_ns(parsed[0], frac=parsed[1])
    day_start_ns = (parsed - _EPOCH_DATE).days * _DAY_NS
    return day_start_ns if bound == "start" else day_start_ns + _DAY_NS - 1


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


def _resolve_window_bounds_ns(
    start: TimeBound | None,
    end: TimeBound | None,
    duration: WallDurationInput | None = None,
) -> tuple[int | None, int | None, int | None]:
    """Resolve ``(start, end, duration)`` into ``(start_ns, end_ns, trailing_duration_ns)``.

    Rejects specifying all three of ``start``, ``end``, and ``duration``. When ``duration`` is
    paired with ``start`` or ``end``, derives the opposite bound directly; when ``duration`` is
    passed alone, returns ``(None, None, duration_ns)`` so callers anchor to ``now(UTC)``
    (adapter-backed) or dataset ``max_ts`` (offline local data).
    """
    if start is not None and end is not None and duration is not None:
        raise InvalidExprError(
            "Cannot specify all three of start, end, and duration; pass at most two."
        )
    duration_ns = parse_wall_duration_ns(duration) if duration is not None else None
    start_ns, end_ns = _parse_window_bounds_ns(start, end)
    if duration_ns is not None:
        if start_ns is not None:
            return start_ns, start_ns + duration_ns, None
        if end_ns is not None:
            return end_ns - duration_ns, end_ns, None
        return None, None, duration_ns
    return start_ns, end_ns, None


def _utc_now_ns() -> int:
    """Return current UTC wall-clock timestamp in integer Unix nanoseconds."""
    return time.time_ns()


def _format_ns_utc_iso(ts_ns: int) -> str:
    """Format a UTC Unix nanosecond timestamp as a canonical ISO-8601 string."""
    secs, sub_ns = divmod(int(ts_ns), 1_000_000_000)
    dt_utc = datetime.fromtimestamp(secs, tz=UTC)
    if sub_ns == 0:
        return dt_utc.isoformat()
    if sub_ns % 1_000 == 0:
        return dt_utc.replace(microsecond=sub_ns // 1_000).isoformat()
    base_iso = dt_utc.isoformat()
    return f"{base_iso[:-6]}.{sub_ns:09d}{base_iso[-6:]}"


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
    return _make_bar_series(
        ts[lo:hi],
        {c: getattr(series, c) for c in _REQUIRED_OHLCV},
        series.aux,
        index=slice(lo, hi),
    )


def _slice_ticks_window(
    ticks: Sequence[Any],
    *,
    start_ns: int | None,
    end_ns: int | None,
) -> list[Any]:
    """Causally slice tick objects by ``max(ts_event, ts_init)`` to ``[start_ns, end_ns]``."""
    if not ticks or (start_ns is None and end_ns is None):
        return list(ticks)
    out: list[Any] = []
    for tick in ticks:
        ts_ev = int(tick.ts_event)
        ts_in = getattr(tick, "ts_init", None)
        ts_ns = max(ts_ev, int(ts_in)) if ts_in is not None else ts_ev
        if (start_ns is None or ts_ns >= start_ns) and (end_ns is None or ts_ns <= end_ns):
            out.append(tick)
    return out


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
    stage1_universe_overrides: dict[tuple[Any, ...], dict[int, frozenset[str]]] = field(
        default_factory=dict
    )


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
    ts_col = next((lower_map[c] for c in _TIMESTAMP_CANDIDATES if c in lower_map), None)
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
    return _make_bar_series(ts, ohlcv_arrs, raw_aux, index=order)


def normalize_ohlcv_frame(
    source: SingleDataSource,
    *,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment = "close",
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> BarArraySeries:
    """Normalize a single-symbol Polars/Pandas/Parquet frame into sorted UTC ns OHLCV arrays."""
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
    return _make_bar_series(ts, ohlcv, aux_cols)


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
    return _make_bar_series(
        target_ts[valid],
        {c: getattr(src, c) for c in _REQUIRED_OHLCV},
        src.aux,
        index=idx[valid],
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


def infer_price_precision(prices: np.ndarray, *more: np.ndarray) -> int:
    """Infer tick decimal precision in ``[2, 8]`` from observed positive prices."""
    min_px = math.inf
    sample: list[float] = []
    remaining = _PRICE_SAMPLE_LIMIT
    for arr in (prices, *more):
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
    if not math.isfinite(min_px):
        return 4
    observed = 2 if min_px >= 100.0 else (4 if min_px >= 1.0 else (6 if min_px >= 0.01 else 8))
    for val in sample:
        text = f"{val:.8f}".rstrip("0")
        dot_idx = text.find(".")
        if dot_idx >= 0 and (frac_len := len(text) - dot_idx - 1) > observed:
            observed = frac_len
            if observed >= 8:
                return 8
    return min(max(observed, 2), 8)


def _quantize_fixed_f64(arr: np.ndarray, precision: int) -> np.ndarray:
    """Vectorized 0-ULP replica of Nautilus ``Price(x, prec).as_double()`` / ``Quantity``."""
    scale = float(10**precision)
    raw_mult = float(10 ** (int(FIXED_PRECISION) - precision))
    return np.ascontiguousarray(
        (np.floor(arr * scale + 0.5) * raw_mult) / float(FIXED_SCALAR), dtype=np.float64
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
    fixed_prec = int(FIXED_PRECISION)
    use_direct_ctor = (
        0 <= p_prec <= fixed_prec
        and 0 <= s_prec <= fixed_prec
        and instrument.price_increment.raw == 10 ** (fixed_prec - p_prec)
        and instrument.size_increment.raw == 10 ** (fixed_prec - s_prec)
    )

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
    if use_direct_ctor:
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


def _series_to_quantized_only(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> QuantizedOhlcv | None:
    """Fast vectorized 0-ULP OHLCV quantizer for Stage-1 universe precomputation."""
    if len(series) == 0:
        return None
    p_prec = int(instrument.price_precision)
    s_prec = int(instrument.size_precision)
    fixed_prec = int(FIXED_PRECISION)
    use_direct_ctor = (
        0 <= p_prec <= fixed_prec
        and 0 <= s_prec <= fixed_prec
        and instrument.price_increment.raw == 10 ** (fixed_prec - p_prec)
        and instrument.size_increment.raw == 10 ** (fixed_prec - s_prec)
    )
    if use_direct_ctor:
        hi_arr = np.maximum(series.high, series.open)
        np.maximum(hi_arr, series.close, out=hi_arr)
        lo_arr = np.minimum(series.low, series.open)
        np.minimum(lo_arr, series.close, out=lo_arr)
        return QuantizedOhlcv(
            series.ts_event,
            _quantize_fixed_f64(series.open, p_prec),
            _quantize_fixed_f64(hi_arr, p_prec),
            _quantize_fixed_f64(lo_arr, p_prec),
            _quantize_fixed_f64(series.close, p_prec),
            _quantize_fixed_f64(series.volume, s_prec),
            series.aux,
        )
    bars_chunk, q_ohlcv = _series_to_bars_and_quantized(
        series, instrument=instrument, timeframe=timeframe
    )
    return q_ohlcv if bars_chunk else None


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
    sym_col = {c.lower(): c for c in df.columns}.get("symbol")
    items = (
        [(default_alias, df)]
        if sym_col is None
        else [
            (validate_symbol(str(key_tuple[0])), sub_df.drop(sym_col))
            for key_tuple, sub_df in df.partition_by(
                sym_col, as_dict=True, maintain_order=True
            ).items()
        ]
    )
    avail_syms = {sym for sym, _ in items}
    out = {
        sym: {
            timeframe: normalize_ohlcv_frame(
                sub_df,
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
                start_ns=start_ns,
                end_ns=end_ns,
            )
        }
        for sym, sub_df in items
        if keep_syms is None or sym in keep_syms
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
    n = len(bars)
    ts_raw = np.fromiter(
        (max(int(b.ts_event) + offset_ns, int(b.ts_init)) for b in bars),
        dtype=np.int64,
        count=n,
    )
    ts, order = _sort_unique_ts(ts_raw)
    ordered = bars if order is None else [bars[i] for i in order.tolist()]
    ohlcv = {
        col: np.fromiter((getattr(b, col).as_double() for b in ordered), dtype=np.float64, count=n)
        for col in _REQUIRED_OHLCV
    }
    _validate_ohlcv_arrays(ohlcv)
    return _make_bar_series(ts, ohlcv)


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


def _validate_grouped_base_tf(
    series_map: dict[str, dict[str, BarArraySeries]],
    *,
    timeframe: str,
    reference_symbols: frozenset[str],
    source_label: str,
    allow_empty_window: bool,
) -> dict[str, dict[str, BarArraySeries]]:
    for alias, tf_dict in series_map.items():
        if (alias not in reference_symbols and timeframe not in tf_dict) or not tf_dict:
            if allow_empty_window:
                tf_dict[timeframe] = _empty_bar_series()
            else:
                raise CompilationError(
                    f"{source_label} has no base timeframe ({timeframe!r}) bars for {alias!r}."
                )
    return series_map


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
    allow_empty_window: bool = False,
) -> tuple[dict[str, dict[str, list[Bar]]], dict[str, dict[str, BarArraySeries]]]:
    id_to_alias = {iid: alias for alias, iid in inst_map.items()}
    grouped: dict[str, dict[str, list[Bar]]] = {alias: {} for alias in inst_map}
    for bar in bars:
        alias = id_to_alias.get(bar.bar_type.instrument_id)
        if alias is not None and (tf := _bar_type_to_tf_str(bar.bar_type)) is not None:
            grouped[alias].setdefault(tf, []).append(bar)

    series_map: dict[str, dict[str, BarArraySeries]] = {
        alias: {
            tf: _slice_bar_series(
                _bars_to_series(blist, timeframe=tf, bar_timestamps=bar_timestamps),
                start_ns=start_ns,
                end_ns=end_ns,
            )
            for tf, blist in tf_dict.items()
            if blist
        }
        for alias, tf_dict in grouped.items()
    }
    _validate_grouped_base_tf(
        series_map,
        timeframe=timeframe,
        reference_symbols=reference_symbols,
        source_label=source_label,
        allow_empty_window=allow_empty_window,
    )
    return grouped, series_map


def _ingest_catalog(
    catalog: ParquetDataCatalog,
    *,
    timeframe: str,
    required_timeframes: Sequence[str] = (),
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
        max_tf_ns = max(parse_timeframe_ns(tf) for tf in (timeframe, *required_timeframes))
        pad_ns = max(max_tf_ns, 7 * _DAY_NS)
        query_start_ns = max(0, start_ns - pad_ns)
    has_window = start_ns is not None or end_ns is not None

    arrow_fn = getattr(catalog, "query_data_arrow_bytes", None)
    arrow_df: pl.DataFrame | None = None
    if callable(arrow_fn):
        try:
            raw_ipc = arrow_fn(
                NautilusDataType.Bar,
                identifiers=identifiers,
                start=query_start_ns,
                end=end_ns,
            )
            arrow_df = pl.read_ipc_stream(io.BytesIO(raw_ipc)) if raw_ipc else pl.DataFrame()
        except AttributeError, NotImplementedError, TypeError:
            arrow_df = None

    if arrow_df is not None:
        id_to_alias = {iid: alias for alias, iid in inst_map.items()}
        series_map: dict[str, dict[str, BarArraySeries]] = {alias: {} for alias in inst_map}
        if arrow_df.height > 0:
            frames_by_alias_tf: dict[tuple[str, str], list[pl.DataFrame]] = {}
            for key_tuple, sub_df in arrow_df.partition_by(
                "bar_type", as_dict=True, maintain_order=True
            ).items():
                bt = BarType.from_str(str(key_tuple[0]))
                alias = id_to_alias.get(bt.instrument_id)
                if alias is not None and (tf := _bar_type_to_tf_str(bt)) is not None:
                    frames_by_alias_tf.setdefault((alias, tf), []).append(sub_df)
            for (alias, tf), frames in frames_by_alias_tf.items():
                series_map[alias][tf] = normalize_ohlcv_frame(
                    frames[0] if len(frames) == 1 else pl.concat(frames),
                    timeframe=tf,
                    bar_timestamps=bar_timestamps,
                    start_ns=start_ns,
                    end_ns=end_ns,
                )
        _validate_grouped_base_tf(
            series_map,
            timeframe=timeframe,
            reference_symbols=reference_symbols,
            source_label="ParquetDataCatalog",
            allow_empty_window=has_window,
        )
    else:
        _, series_map = _group_and_slice_bars(
            catalog.query_bars(identifiers=identifiers, start=query_start_ns, end=end_ns),
            inst_map,
            timeframe=timeframe,
            bar_timestamps=bar_timestamps,
            start_ns=start_ns,
            end_ns=end_ns,
            reference_symbols=reference_symbols,
            source_label="ParquetDataCatalog",
            allow_empty_window=has_window,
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


def _collect_explicit_symbols(
    symbol: str | None,
    symbols: Sequence[str] | None,
    instruments: InstrumentsInput | None = None,
) -> list[str]:
    return list(
        dict.fromkeys(
            [
                *([] if symbol is None else [validate_symbol(symbol)]),
                *(validate_symbol(s) for s in (symbols or ())),
                *(resolve_instrument_map(instruments) if instruments is not None else ()),
            ]
        )
    )


def _is_dynamic_universe_plan(plan: StrategyPlan) -> bool:
    """Return ``True`` when ``plan`` selects or scores an unbound multi-asset universe."""
    return (
        plan.uses_portfolio_model
        or plan.universe_spec.is_ranked
        or plan.universe_where_slot is not None
        or any(s.is_cs for s in plan.slots)
    )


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
    explicit_traded = _collect_explicit_symbols(symbol, symbols, instruments)
    requested_all = list(dict.fromkeys([*explicit_traded, *sorted(plan.referenced_symbols)]))
    explicit_req_syms: tuple[str, ...] | None = tuple(requested_all) if requested_all else None
    dynamic_discovery = not explicit_traded and _is_dynamic_universe_plan(plan)

    merged_bars: dict[str, dict[str, pl.DataFrame]] = {}
    merged_insts: dict[str, str] = {}
    merged_specs: dict[str, Any] = {}
    merged_ticks: dict[str, list[Any]] = {}
    ref_syms: set[str] = set()
    traded_syms_hint: set[str] = set(explicit_traded)
    adapter_venue: VenueSpec | None = None
    adapter_fees: Fees | None = None

    def _merge_one_bundle(bundle_obj: Any, *, adapter_name: str, is_tradeable_cap: bool) -> None:
        nonlocal adapter_venue, adapter_fees
        if bundle_obj is None:
            return
        if not isinstance(bundle_obj, AdapterDataBundle):
            raise CompilationError(
                f"Adapter {adapter_name!r}.load_backtest() must return AdapterDataBundle | None, "
                f"got {type(bundle_obj).__name__!r}."
            )
        if isinstance(bundle_obj.venue_spec, VenueSpec):
            adapter_venue = bundle_obj.venue_spec
        if isinstance(bundle_obj.fees, Fees):
            adapter_fees = bundle_obj.fees
        if bundle_obj.tradeable_symbols is not None:
            traded_syms_hint.update(bundle_obj.tradeable_symbols)
        ref_syms.update(bundle_obj.reference_symbols)
        if not is_tradeable_cap:
            ref_syms.update(bundle_obj.bars.keys())

        for sym_k, tf_map in bundle_obj.bars.items():
            sym_dict = merged_bars.setdefault(sym_k, {})
            for tf_k, df in tf_map.items():
                if tf_k in sym_dict:
                    sym_dict[tf_k] = _merge_polars_bar_frames(sym_dict[tf_k], df)
                else:
                    sym_dict[tf_k] = df
        merged_insts.update(bundle_obj.instruments)
        merged_specs.update(bundle_obj.instrument_specs)
        for sym_k, tick_list in bundle_obj.ticks.items():
            merged_ticks.setdefault(sym_k, []).extend(tick_list)

    for adapter in adapters:
        cap = adapter.capabilities()
        if adapter_venue is None and isinstance(cap.venue_spec, VenueSpec):
            adapter_venue = cap.venue_spec
        if adapter_fees is None and isinstance(cap.default_fees, Fees):
            adapter_fees = cap.default_fees

        ad_req_syms = None if (dynamic_discovery and cap.tradeable) else explicit_req_syms
        bundle = adapter.load_backtest(
            plan,
            timeframe=timeframe,
            symbols=ad_req_syms,
            start=start,
            end=end,
        )
        _merge_one_bundle(bundle, adapter_name=adapter.name, is_tradeable_cap=cap.tradeable)

        if dynamic_discovery and cap.tradeable and cap.provides_ohlcv and plan.referenced_symbols:
            missing_refs = tuple(
                s
                for s in sorted(plan.referenced_symbols)
                if s not in merged_bars and adapter.can_provide_symbol(s)
            )
            if missing_refs:
                ref_bundle = adapter.load_backtest(
                    plan,
                    timeframe=timeframe,
                    symbols=missing_refs,
                    start=start,
                    end=end,
                )
                _merge_one_bundle(
                    ref_bundle, adapter_name=adapter.name, is_tradeable_cap=cap.tradeable
                )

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
    return normalize_ohlcv_frame(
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
    required_timeframes: Sequence[str] = (),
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
        data = {default_alias: data}
    if isinstance(data, str | Path):
        path = Path(data)
        if not path.exists():
            raise CompilationError(f"Data path does not exist: {path}.")
        if path.is_dir():
            data_files = sorted(
                p
                for p in path.iterdir()
                if p.info.is_file() and p.suffix.lower() in _DATA_FILE_SUFFIXES
            )
            data = (
                ParquetDataCatalog(str(path))
                if (path / "data").is_dir() or not data_files
                else {p.stem: p for p in data_files}
            )
    if isinstance(data, ParquetDataCatalog):
        cat_series, cat_insts, cat_precs, avail = _ingest_catalog(
            data,
            timeframe=timeframe,
            required_timeframes=required_timeframes,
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
            precisions[alias] = infer_price_precision(
                base_series.open, base_series.high, base_series.low, base_series.close
            )
    return completed_series


def _is_catalog_like_data_source(data: DataInput | None) -> bool:
    """Return ``True`` for adapter, catalog, bundle, or directory multi-asset archives."""
    if data is None or isinstance(data, ParquetDataCatalog | AdapterDataBundle):
        return True
    return isinstance(data, str | Path) and Path(data).is_dir()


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
    duration: WallDurationInput | None = None,
    prune_empty_unpinned: bool | None = None,
    _ticks_from_adapters: bool = False,
    _parsed_bounds_ns: tuple[int | None, int | None] | None = None,
    _trailing_duration_ns: int | None = None,
) -> _PreparedDataset:
    parse_timeframe_ns(timeframe)
    _validate_bar_timestamps(bar_timestamps)
    allow_unpinned_prune = (
        _is_catalog_like_data_source(data)
        if prune_empty_unpinned is None
        else bool(prune_empty_unpinned)
    )
    if symbols is not None:
        if isinstance(symbols, str | bytes | bytearray):
            raise InvalidExprError(
                "symbols must be a sequence of symbol strings (not a bare str); "
                "use symbol='...' for a single symbol."
            )
        if len(symbols) == 0:
            raise InvalidExprError("symbols cannot be empty when provided.")
    if _parsed_bounds_ns is not None:
        start_ns, end_ns = _parsed_bounds_ns
        trailing_duration_ns = _trailing_duration_ns
    else:
        start_ns, end_ns, trailing_duration_ns = _resolve_window_bounds_ns(start, end, duration)
    requested_traded_list = _collect_explicit_symbols(symbol, symbols)
    requested_traded = frozenset(requested_traded_list)
    pinned_syms = frozenset(_collect_explicit_symbols(symbol, symbols, instruments)) | (
        referenced_symbols
    )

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
            required_timeframes=required_timeframes,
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
        series_by_sym.update(user_series)
        precisions = user_precs

    if keep_syms is not None:
        all_available = set(series_by_sym) | avail_user_syms
        missing_req = [s for s in requested_traded_list if s not in series_by_sym]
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
        data_ticks = {k: v for k, v in data_ticks.items() if k in keep_syms}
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
    if trailing_duration_ns is not None:
        tradable_max_ts = [
            int(base_s.ts_event[-1])
            for alias in inst_map
            if alias not in effective_refs
            and (base_s := series_by_sym[alias].get(timeframe)) is not None
            and len(base_s) > 0
        ]
        if not tradable_max_ts:
            raise CompilationError(
                f"Cannot anchor duration={duration!r}: no tradable base-timeframe "
                f"({timeframe!r}) bars found."
            )
        end_ns = max(tradable_max_ts)
        start_ns = end_ns - trailing_duration_ns
        for sym_k in user_syms if data is not None else series_by_sym:
            series_by_sym[sym_k] = {
                tf_k: _slice_bar_series(bar_s, start_ns=start_ns, end_ns=end_ns)
                for tf_k, bar_s in series_by_sym[sym_k].items()
            }
    if data is not None and (start_ns is not None or end_ns is not None):
        tradable_aliases = [alias for alias in inst_map if alias not in effective_refs]
        empty_tradable = [
            alias
            for alias in tradable_aliases
            if (base_s := series_by_sym[alias].get(timeframe)) is not None and len(base_s) == 0
        ]
        if empty_tradable:
            window_desc = (
                f"duration={duration!r}"
                if duration is not None and start is None and end is None
                else f"start={start!r}, end={end!r}"
            )
            pinned_empty = next((alias for alias in empty_tradable if alias in pinned_syms), None)
            if pinned_empty is not None:
                raise CompilationError(
                    f"Time window [{window_desc}] left zero base-timeframe "
                    f"({timeframe!r}) bars for tradable symbol {pinned_empty!r}."
                )
            if not allow_unpinned_prune or len(empty_tradable) >= len(tradable_aliases):
                raise CompilationError(
                    f"Time window [{window_desc}] left zero base-timeframe "
                    f"({timeframe!r}) bars for tradable symbol {empty_tradable[0]!r}."
                )
            for drop_sym in empty_tradable:
                series_by_sym.pop(drop_sym, None)
                inst_map.pop(drop_sym, None)
                precisions.pop(drop_sym, None)
                merged_inst_specs.pop(drop_sym, None)
                data_ticks.pop(drop_sym, None)
                user_syms.discard(drop_sym)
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
    for tick_src, slice_all in ((ticks_by_symbol, False), (data_ticks, True)):
        for sym_k, tick_list in (tick_src or {}).items():
            sym_valid = validate_symbol(sym_k)
            if sym_valid not in inst_map:
                continue
            should_slice = has_window and (
                slice_all
                or (data is not None and (not _ticks_from_adapters or sym_valid in user_syms))
            )
            final_ticks[sym_valid] = (
                _slice_ticks_window(tick_list, start_ns=start_ns, end_ns=end_ns)
                if should_slice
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
    duration: WallDurationInput | None = None,
    venue: str | VenueSpec | None,
    fees: Fees | None,
    bar_timestamps: BarTimestampAlignment,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    universe_plans: Sequence[StrategyPlan] | None = None,
    enable_stage1_pruning: bool = False,
) -> _PreparedDataset:
    start_ns, end_ns, trailing_duration_ns = _resolve_window_bounds_ns(start, end, duration)
    adapter_bars: dict[str, dict[str, pl.DataFrame]] | None = None
    adapter_insts: dict[str, str] | None = None
    adapter_specs: dict[str, Any] | None = None
    ticks_by_sym: dict[str, list[Any]] | None = None
    adapter_venue: VenueSpec | None = None
    adapter_fees: Fees | None = None
    ref_syms = base_reference_symbols
    target_plans: Sequence[StrategyPlan] = (
        tuple(universe_plans) if universe_plans is not None else (plan,)
    )
    can_prune_stage1 = enable_stage1_pruning and _plans_eligible_for_stage1_pruning(
        target_plans, symbol=symbol, symbols=symbols, instruments=instruments
    )
    stage1_overrides: dict[tuple[Any, ...], dict[int, frozenset[str]]] = {}
    used_two_stage_adapter_pruning = False

    if adapters:
        if trailing_duration_ns is not None and data is None:
            end_ns = _utc_now_ns()
            start_ns = end_ns - trailing_duration_ns
            trailing_duration_ns = None
        adapter_start = (
            _format_adapter_bound(start)
            if start is not None
            else (_format_ns_utc_iso(start_ns) if start_ns is not None else None)
        )
        adapter_end = (
            _format_adapter_bound(end)
            if end is not None
            else (_format_ns_utc_iso(end_ns) if end_ns is not None else None)
        )
        load_symbols: Sequence[str] | None = symbols
        if data is None and can_prune_stage1:
            two_stage = _try_adapter_two_stage_pruning(
                adapters,
                plan=plan,
                target_plans=target_plans,
                timeframe=timeframe,
                referenced_symbols=referenced_symbols,
                base_reference_symbols=base_reference_symbols,
                adapter_start=adapter_start,
                adapter_end=adapter_end,
                start_ns=start_ns,
                end_ns=end_ns,
                venue=venue,
                fees=fees,
                missing_bar=missing_bar,
                ffill_limit=ffill_limit,
            )
            if two_stage is not None:
                load_symbols, stage1_overrides = two_stage
                used_two_stage_adapter_pruning = True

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
            symbols=load_symbols,
            instruments=instruments,
            start=adapter_start,
            end=adapter_end,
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
    has_explicit_universe = any(
        p.universe_where_slot is not None
        or p.universe_spec.is_ranked
        or bool(p.universe_spec.exclude)
        for p in target_plans
    )
    allow_empty_unpinned_prune = _is_catalog_like_data_source(data) or has_explicit_universe
    prepared = _prepare_dataset(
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
        duration=duration,
        prune_empty_unpinned=allow_empty_unpinned_prune,
        _ticks_from_adapters=bool(ticks_by_sym),
        _parsed_bounds_ns=(start_ns, end_ns),
        _trailing_duration_ns=trailing_duration_ns,
    )
    if used_two_stage_adapter_pruning:
        return (
            replace(prepared, stage1_universe_overrides=stage1_overrides)
            if stage1_overrides
            else prepared
        )
    if can_prune_stage1:
        return prune_never_picked_universe_symbols(
            prepared,
            plans=target_plans,
            symbol=symbol,
            symbols=symbols,
            instruments=instruments,
            referenced_symbols=referenced_symbols,
            missing_bar=missing_bar,
            ffill_limit=ffill_limit,
        )
    return prepared


__all__ = [
    "_DATA_FILE_SUFFIXES",
    "_DAY_NS",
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
    "_build_stage1_quantized_ohlcv",
    "_format_adapter_bound",
    "_format_ns_utc_iso",
    "_parse_time_bound_ns",
    "_parse_window_bounds_ns",
    "_prepare_dataset",
    "_prepare_execution_dataset",
    "_require_pandas",
    "_resolve_window_bounds_ns",
    "_series_to_bars_and_quantized",
    "_slice_bar_series",
    "_try_adapter_two_stage_pruning",
    "_utc_now_ns",
    "_validate_or_normalize_bar_series",
    "infer_price_precision",
    "normalize_ohlcv_frame",
    "prune_never_picked_universe_symbols",
    "resample_closed_bars",
    "series_to_nautilus_bars",
]
