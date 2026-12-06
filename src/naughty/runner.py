"""Backtest and parameter-sweep runner, venue presets, data adapters, and diagnostics."""

from __future__ import annotations

import atexit
import inspect
import math
import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from operator import attrgetter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Final, Literal, TypeIs

import numpy as np
import polars as pl
from nautilus_trader.analysis import TearsheetConfig, create_tearsheet_from_stats
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import DefaultFillModel, FeeModel, FillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    Equity,
    InstrumentId,
    LiquiditySide,
    Money,
    OmsType,
    OrderType,
    Price,
    PriceType,
    Quantity,
    Symbol,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog
from nautilus_trader.trading import Strategy as NautilusStrategy

from naughty.expr import (
    CompilationError,
    InvalidExprError,
    parse_timeframe_ns,
    parse_timeframe_spec,
    validate_symbol,
)
from naughty.funding import InstrumentFundingSeries, PerpFundingModule
from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    Strategy,
    StrategyPlan,
    StrategyTemplate,
    resolve_instrument_map,
)
from naughty.streams import AUX_RESAMPLE_AGG, AdapterDataBundle

if TYPE_CHECKING:
    import pandas as pd

type BarTimestampAlignment = Literal["close", "open"]
type NautilusInstrument = CryptoPerpetual | CurrencyPair | Equity
type SingleDataSource = pl.DataFrame | pd.DataFrame | str | Path
type DataInput = (
    SingleDataSource
    | ParquetDataCatalog
    | Mapping[str, SingleDataSource | Mapping[str, SingleDataSource]]
)

_TIMESTAMP_CANDIDATES: Final[tuple[str, ...]] = (
    "ts_event",
    "timestamp",
    "datetime",
    "date",
    "time",
)
_REQUIRED_OHLCV: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
_NS_PER_YEAR: Final[float] = 365.25 * 86_400.0 * 1_000_000_000.0
_DAY_NS: Final[int] = 86_400 * 1_000_000_000
# 1970-01-05 00:00:00 UTC (first ISO Monday after Thursday 1970-01-01 epoch)
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS
_DEFAULT_DIAGNOSTIC_KEYS: Final[tuple[str, ...]] = (
    "stop_hits",
    "tp_hits",
    "trail_hits",
    "max_hold_exits",
    "signal_exits",
    "session_flattens",
    "scale_outs",
    "rebalances",
    "dust_skips",
    "conflict_skips",
    "late_bars",
)

_UNIT_TO_BAR_AGG: Final[dict[str, BarAggregation]] = {
    "s": BarAggregation.SECOND,
    "m": BarAggregation.MINUTE,
    "h": BarAggregation.HOUR,
    "d": BarAggregation.DAY,
    "w": BarAggregation.WEEK,
}
_BAR_AGG_TO_UNIT: Final[dict[BarAggregation, str]] = {
    agg: unit for unit, agg in _UNIT_TO_BAR_AGG.items()
}
_FIXED_RAW_UNIT: Final[int] = int(Price(1.0, 0).raw)
_FIXED_PRECISION: Final[int] = round(math.log10(_FIXED_RAW_UNIT))
_FIXED_SCALAR: Final[float] = float(_FIXED_RAW_UNIT)
_TRADES_SCHEMA: Final[dict[str, Any]] = {
    "position_id": pl.String,
    "instrument_id": pl.String,
    "side": pl.String,
    "qty": pl.Float64,
    "avg_px_open": pl.Float64,
    "avg_px_close": pl.Float64,
    "realized_pnl": pl.Float64,
    "commission": pl.Float64,
    "ts_opened": pl.Int64,
    "ts_closed": pl.Int64,
    "duration_ns": pl.Int64,
    "is_closed": pl.Boolean,
}


# --- 1. Venue & Fee Presets ---


def _validate_fee_float(value: object, name: str, lo: float, hi: float | None = None) -> float:
    bounds = f"[{lo}, {hi})" if hi is not None else f">= {lo}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidExprError(f"Fees.{name} must be a finite float in {bounds}, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < lo or (hi is not None and fval >= hi):
        raise InvalidExprError(f"Fees.{name} must be finite and {bounds}, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


@dataclass(frozen=True, slots=True)
class Fees:
    """Maker/taker commission rates in decimal ratio scale (maker permits rebates down to -5bps)."""

    maker: float = 0.0
    taker: float = 0.0
    include_spread: bool = False
    stop_slip_offset: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "maker", _validate_fee_float(self.maker, "maker", -0.0005, 1.0))
        object.__setattr__(self, "taker", _validate_fee_float(self.taker, "taker", 0.0, 1.0))
        if not isinstance(self.include_spread, bool):
            raise InvalidExprError(
                f"Fees.include_spread must be a bool, got {self.include_spread!r}."
            )
        object.__setattr__(
            self,
            "stop_slip_offset",
            _validate_fee_float(self.stop_slip_offset, "stop_slip_offset", 0.0),
        )


class AssetClass(Enum):
    """Instrument asset class used when synthesizing venue instruments."""

    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    EQUITY = "equity"


@dataclass(frozen=True, slots=True)
class VenueSpec:
    """Simulated venue configuration preset for backtests and sweeps."""

    name: str
    asset_class: AssetClass
    oms_type: OmsType = OmsType.NETTING
    account_type: AccountType = AccountType.MARGIN
    base_currency: str = "USDT"
    fees: Fees = Fees(maker=0.0002, taker=0.0004)
    margin_init: float = 0.05
    margin_maint: float = 0.025
    symbol_suffix: str = ""
    allow_cash_borrowing: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidExprError(f"VenueSpec.name must be non-empty, got {self.name!r}.")
        if not isinstance(self.base_currency, str) or not self.base_currency.strip():
            raise InvalidExprError(
                f"VenueSpec.base_currency must be non-empty, got {self.base_currency!r}."
            )
        if not (0.0 < self.margin_init <= 1.0) or not (0.0 < self.margin_maint <= 1.0):
            raise InvalidExprError("VenueSpec margin_init and margin_maint must be in (0.0, 1.0].")

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_venue_spec,
            (
                self.name,
                self.asset_class,
                self.oms_type.name,
                self.account_type.name,
                self.base_currency,
                self.fees,
                self.margin_init,
                self.margin_maint,
                self.symbol_suffix,
                self.allow_cash_borrowing,
            ),
        )


def _reconstruct_venue_spec(
    name: str,
    asset_class: AssetClass,
    oms_name: str,
    account_name: str,
    base_currency: str,
    fees: Fees,
    margin_init: float,
    margin_maint: float,
    symbol_suffix: str,
    allow_cash_borrowing: bool,
) -> VenueSpec:
    return VenueSpec(
        name=name,
        asset_class=asset_class,
        oms_type=OmsType.from_str(oms_name),
        account_type=AccountType.from_str(account_name),
        base_currency=base_currency,
        fees=fees,
        margin_init=margin_init,
        margin_maint=margin_maint,
        symbol_suffix=symbol_suffix,
        allow_cash_borrowing=allow_cash_borrowing,
    )


_BINANCE_PERP_SPEC = VenueSpec(
    name="BINANCE",
    asset_class=AssetClass.CRYPTO_PERP,
    base_currency="USDT",
    fees=Fees(maker=0.0002, taker=0.0004),
    symbol_suffix="-PERP",
)
_BINANCE_SPOT_SPEC = VenueSpec(
    name="BINANCE",
    asset_class=AssetClass.CRYPTO_SPOT,
    account_type=AccountType.CASH,
    base_currency="USDT",
    fees=Fees(maker=0.001, taker=0.001),
    margin_init=1.0,
    margin_maint=1.0,
)
_EQUITY_SPEC = VenueSpec(
    name="EQUITY",
    asset_class=AssetClass.EQUITY,
    base_currency="USD",
    fees=Fees(maker=0.0, taker=0.0005),
    margin_init=0.25,
    margin_maint=0.125,
)
_HL_PERP_SPEC = VenueSpec(
    name="HYPERLIQUID",
    asset_class=AssetClass.CRYPTO_PERP,
    base_currency="USDC",
    fees=Fees(maker=0.00015, taker=0.00045),
    symbol_suffix="-USD-PERP",
)

PRESET_VENUES: Final[dict[str, VenueSpec]] = {
    "BINANCE_PERP": _BINANCE_PERP_SPEC,
    "BINANCE_SPOT": _BINANCE_SPOT_SPEC,
    "BINANCE": _BINANCE_SPOT_SPEC,
    "BYBIT_PERP": replace(_BINANCE_PERP_SPEC, name="BYBIT", fees=Fees(maker=0.0002, taker=0.00055)),
    "EQUITY": _EQUITY_SPEC,
    "NASDAQ": replace(_EQUITY_SPEC, name="NASDAQ"),
    "NYSE": replace(_EQUITY_SPEC, name="NYSE"),
    "HYPERLIQUID_PERP": _HL_PERP_SPEC,
    "HYPERLIQUID": _HL_PERP_SPEC,
    "HYPERLIQUID_HIP3": replace(_HL_PERP_SPEC, fees=Fees(maker=-0.00001, taker=0.00009)),
}


def resolve_venue_spec(venue: str | VenueSpec, fees: Fees | None = None) -> VenueSpec:
    """Resolve a preset venue name or custom ``VenueSpec``, applying optional ``fees`` override."""
    if isinstance(venue, VenueSpec):
        spec = venue
    elif isinstance(venue, str):
        key = venue.strip().upper()
        if key not in PRESET_VENUES:
            raise CompilationError(
                f"Unknown venue preset {venue!r}; expected one of {sorted(PRESET_VENUES)} "
                "or a custom VenueSpec."
            )
        spec = PRESET_VENUES[key]
    else:
        raise CompilationError(f"venue must be str or VenueSpec, got {type(venue).__name__!r}.")
    if fees is not None:
        if not isinstance(fees, Fees):
            raise InvalidExprError(f"fees must be a Fees instance, got {fees!r}.")
        return replace(spec, fees=fees)
    return spec


def make_bar_type(instrument_id: InstrumentId, timeframe: str) -> BarType:
    """Build standard external ``LAST`` ``BarType`` for ``(instrument_id, timeframe)``."""
    step, unit = parse_timeframe_spec(timeframe)
    spec = BarSpecification(step, _UNIT_TO_BAR_AGG[unit], PriceType.LAST)
    return BarType(instrument_id, spec, AggregationSource.EXTERNAL)


# --- 2. Flexible Data Ingestion, Closed-Bar HTF Resampling & Instrument Synthesis ---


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
        # Heuristic unit detection: seconds (<1e11), ms (<1e14), us (<1e17), else ns
        if max_abs < 100_000_000_000:
            return arr * 1_000_000_000
        if max_abs < 100_000_000_000_000:
            return arr * 1_000_000
        if max_abs < 100_000_000_000_000_000:
            return arr * 1_000
        return arr

    raise CompilationError(f"Unsupported timestamp column dtype {dtype} for column {ts_col!r}.")


def _require_pandas(feature: str) -> Any:
    """Lazily import ``pandas`` when a pandas-only feature is invoked."""
    try:
        import pandas as pd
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
    if target_ns == base_ns:
        return base
    if len(base) == 0:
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

    out_ts = np.ascontiguousarray(unique_closes[v0:v1], dtype=np.int64)
    out_o = np.ascontiguousarray(base.open[v_starts], dtype=np.float64)
    out_h = np.ascontiguousarray(
        np.maximum.reduceat(base.high[s0:e1], rel_starts), dtype=np.float64
    )
    out_l = np.ascontiguousarray(
        np.minimum.reduceat(base.low[s0:e1], rel_starts), dtype=np.float64
    )
    out_c = np.ascontiguousarray(base.close[v_ends - 1], dtype=np.float64)
    out_v = np.ascontiguousarray(np.add.reduceat(base.volume[s0:e1], rel_starts), dtype=np.float64)

    out_aux: dict[str, np.ndarray] = {}
    if base.aux:
        seg_len = e1 - s0
        arange_idx: np.ndarray | None = None
        for aux_name, aux_arr in base.aux.items():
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
                    out_aux[aux_name] = np.ascontiguousarray(
                        sl_arr[rel_ends - 1], dtype=np.float64
                    )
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

    return BarArraySeries(
        ts_event=out_ts,
        open=out_o,
        high=out_h,
        low=out_l,
        close=out_c,
        volume=out_v,
        aux=out_aux,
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
        sample = prices[: min(prices.size, 256)].tolist()
        return _precision_from_min_and_sample(min_all, sample)
    pos = prices[prices > 0.0]
    if pos.size == 0:
        return 4
    return _precision_from_min_and_sample(float(np.min(pos)), pos[: min(pos.size, 256)].tolist())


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
    remaining = 256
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


def build_synthetic_instrument(
    *,
    alias: str,
    instrument_id: InstrumentId,
    venue_spec: VenueSpec,
    price_precision: int = 4,
) -> NautilusInstrument:
    """Construct a Nautilus ``CryptoPerpetual``, ``CurrencyPair``, or ``Equity`` instrument."""
    prec = min(max(int(price_precision), 0), 8)
    px_step_str = "1" if prec == 0 else f"0.{'0' * (prec - 1)}1"
    price_inc = Price.from_str(px_step_str)
    quote_ccy = Currency.from_str(venue_spec.base_currency)
    raw_sym = Symbol(instrument_id.symbol.value)

    if venue_spec.asset_class is AssetClass.EQUITY:
        return Equity(
            instrument_id=instrument_id,
            raw_symbol=raw_sym,
            currency=quote_ccy,
            price_precision=prec,
            price_increment=price_inc,
            ts_event=0,
            ts_init=0,
            lot_size=Quantity.from_int(1),
            min_quantity=Quantity.from_int(1),
        )

    quote_code = venue_spec.base_currency.upper()
    upper_alias = alias.upper()
    if upper_alias.endswith(quote_code) and len(upper_alias) > len(quote_code):
        base_code = upper_alias[: -len(quote_code)]
    else:
        base_code = upper_alias
    base_ccy = Currency.from_str(base_code)
    size_inc = Quantity.from_str("0.000001")
    min_notional = Money(1.0, quote_ccy)

    if venue_spec.asset_class is AssetClass.CRYPTO_PERP:
        return CryptoPerpetual(
            instrument_id=instrument_id,
            raw_symbol=raw_sym,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            settlement_currency=quote_ccy,
            is_inverse=False,
            price_precision=prec,
            size_precision=6,
            price_increment=price_inc,
            size_increment=size_inc,
            ts_event=0,
            ts_init=0,
            min_quantity=size_inc,
            min_notional=min_notional,
            margin_init=Decimal(str(venue_spec.margin_init)),
            margin_maint=Decimal(str(venue_spec.margin_maint)),
        )

    return CurrencyPair(
        instrument_id=instrument_id,
        raw_symbol=raw_sym,
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        price_precision=prec,
        size_precision=6,
        price_increment=price_inc,
        size_increment=size_inc,
        ts_event=0,
        ts_init=0,
        min_quantity=size_inc,
        min_notional=min_notional,
    )


def _instrument_unit_notional(inst: NautilusInstrument, price: float) -> float:
    mult = float(inst.multiplier.as_double()) if inst.multiplier is not None else 1.0
    if bool(getattr(inst, "is_inverse", False)):
        return (mult / price) if price > 0.0 else 0.0
    return price * mult


def _quantize_fixed_f64(arr: np.ndarray, precision: int) -> np.ndarray:
    """Vectorized 0-ULP replica of Nautilus ``Price(x, prec).as_double()`` / ``Quantity``."""
    scale = float(10**precision)
    raw_mult = float(10 ** (_FIXED_PRECISION - precision))
    return np.ascontiguousarray(
        (np.floor(arr * scale + 0.5) * raw_mult) / _FIXED_SCALAR, dtype=np.float64
    )


def _series_to_bars_and_quantized(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> tuple[
    list[Bar],
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Mapping[str, np.ndarray],
    ],
]:
    """Build Nautilus ``Bar`` list alongside exact 0-ULP quantized OHLCV arrays for precompute."""
    if len(series) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return [], (
            np.empty(0, dtype=np.int64),
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            series.aux,
        )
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
        use_direct_ctor = (
            instrument.price_increment.raw == 10 ** (_FIXED_PRECISION - p_prec)
            and instrument.size_increment.raw == 10 ** (_FIXED_PRECISION - s_prec)
        )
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
        if 0 <= p_prec <= _FIXED_PRECISION and 0 <= s_prec <= _FIXED_PRECISION:
            q_tuple = (
                series.ts_event,
                _quantize_fixed_f64(series.open, p_prec),
                _quantize_fixed_f64(hi_arr, p_prec),
                _quantize_fixed_f64(lo_arr, p_prec),
                _quantize_fixed_f64(series.close, p_prec),
                _quantize_fixed_f64(series.volume, s_prec),
                series.aux,
            )
            return bars, q_tuple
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

    n_b = len(bars)
    q_tuple = (
        series.ts_event,
        np.fromiter((b.open.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.high.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.low.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.close.as_double() for b in bars), dtype=np.float64, count=n_b),
        np.fromiter((b.volume.as_double() for b in bars), dtype=np.float64, count=n_b),
        series.aux,
    )
    return bars, q_tuple


def series_to_nautilus_bars(
    series: BarArraySeries,
    *,
    instrument: NautilusInstrument,
    timeframe: str,
) -> list[Bar]:
    """Convert a ``BarArraySeries`` into quantized ``nautilus_trader.model.Bar`` objects."""
    if len(series) == 0:
        return []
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
        use_direct_ctor = (
            instrument.price_increment.raw == 10 ** (_FIXED_PRECISION - p_prec)
            and instrument.size_increment.raw == 10 ** (_FIXED_PRECISION - s_prec)
        )
    else:
        use_direct_ctor = Decimal(str(instrument.price_increment)) == (
            Decimal(10) ** (-p_prec)
        ) and Decimal(str(instrument.size_increment)) == (Decimal(10) ** (-s_prec))
    _Bar = Bar
    if use_direct_ctor:
        _Price = Price
        _Qty = Quantity
        return [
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

    make_px = instrument.make_price
    make_qty = instrument.make_qty
    return [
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
) -> _PreparedDataset:
    parse_timeframe_ns(timeframe)
    explicit_inst_map: dict[str, InstrumentId] | None = None
    precisions: dict[str, int] = {}
    series_by_sym: dict[str, dict[str, BarArraySeries]] = {}

    # 1. Normalize adapter-provided bar frames first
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

    # 2. Merge explicit user `data` if supplied
    if data is not None:
        user_series: dict[str, dict[str, BarArraySeries]]
        if isinstance(data, ParquetDataCatalog):
            user_series, explicit_inst_map, precisions = _ingest_catalog(
                data,
                timeframe=timeframe,
                instruments=instruments,
            )
        elif isinstance(data, str | Path):
            path = Path(data)
            if not path.exists():
                raise CompilationError(f"Data path does not exist: {path}.")
            if path.is_dir():
                parquet_files = sorted(path.glob("*.parquet"))
                if (path / "data").is_dir() or not parquet_files:
                    cat = ParquetDataCatalog(str(path))
                    user_series, explicit_inst_map, precisions = _ingest_catalog(
                        cat,
                        timeframe=timeframe,
                        instruments=instruments,
                    )
                else:
                    user_series = {
                        validate_symbol(p.stem): {
                            timeframe: normalize_ohlcv_frame(
                                p,
                                timeframe=timeframe,
                                bar_timestamps=bar_timestamps,
                            )
                        }
                        for p in parquet_files
                    }
            else:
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
                user_series = _split_frame_or_single(
                    df,
                    default_alias=fallback_sym,
                    timeframe=timeframe,
                    bar_timestamps=bar_timestamps,
                )
        elif isinstance(data, pl.DataFrame) or _is_pandas_dataframe(data):
            default_alias = _default_single_alias(
                symbol=symbol,
                instruments=instruments,
                referenced_symbols=referenced_symbols,
                venue_spec=venue_spec,
            )
            pl_df = _to_polars_frame(data)
            user_series = _split_frame_or_single(
                pl_df,
                default_alias=default_alias,
                timeframe=timeframe,
                bar_timestamps=bar_timestamps,
            )
        elif isinstance(data, Mapping):
            if not data:
                raise CompilationError("data mapping cannot be empty.")
            user_series = {}
            for raw_sym, val in data.items():
                sym_alias = validate_symbol(raw_sym)
                if isinstance(val, Mapping):
                    tf_map_u = {
                        tf_key: normalize_ohlcv_frame(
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
                        timeframe: normalize_ohlcv_frame(
                            val,
                            timeframe=timeframe,
                            bar_timestamps=bar_timestamps,
                        )
                    }
        else:
            raise CompilationError(f"Unsupported data input type {type(data).__name__!r}.")

        for sym_k, tf_dict in user_series.items():
            series_by_sym.setdefault(sym_k, {}).update(tf_dict)

    if not series_by_sym:
        raise CompilationError(
            "No market data provided; pass data=... or attach data adapters via strategy.use(...)."
        )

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

    # Collect tradable base timestamps for causal backward-asof alignment of coarser reference feeds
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

    # Auto-resample higher timeframes and causally align coarser reference feeds onto base tf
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
                # Resample from finest native timeframe <= tf if available, else base_series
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

    inst_id_strs = {alias: str(iid) for alias, iid in inst_map.items()}
    return _PreparedDataset(
        timeframe=timeframe,
        venue_spec=venue_spec,
        instrument_id_strs=inst_id_strs,
        price_precisions=precisions,
        bars_by_symbol_tf=completed_series,
        reference_symbols=reference_symbols,
        instrument_specs=dict(adapter_instrument_specs) if adapter_instrument_specs else {},
        ticks_by_symbol=dict(ticks_by_symbol) if ticks_by_symbol else {},
    )


# --- 3. BacktestResult, Metrics & SweepResult ---


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Structured single-backtest performance metrics, diagnostics, trades, and telemetry."""

    strategy_name: str
    params: dict[str, Any]
    timeframe: str
    initial_capital: float
    final_equity: float
    metrics: dict[str, float | int]
    compiler_diagnostics: dict[str, int]
    _equity_df: pl.DataFrame | None = field(default=None, repr=False)
    _trades_df: pl.DataFrame | None = field(default=None, repr=False)
    _watched_df: pl.DataFrame | None = field(default=None, repr=False)
    _nautilus_stats_pnls: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_stats_returns: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_stats_general: dict[str, Any] = field(default_factory=dict, repr=False)
    _nautilus_returns_ts: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64),
        repr=False,
    )
    _nautilus_returns_vals: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64),
        repr=False,
    )
    _equity_raw: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    _trades_raw: dict[str, list[Any]] | None = field(default=None, repr=False)
    _watched_raw: dict[str, list[Any]] | list[dict[str, Any]] | None = field(
        default=None, repr=False
    )

    def _ensure_equity_df(self) -> pl.DataFrame:
        if self._equity_df is not None:
            return self._equity_df
        if self._equity_raw is not None:
            eq_ts, eq_vals, drawdowns = self._equity_raw
            df = (
                pl.DataFrame(
                    {
                        "ts_event": eq_ts,
                        "equity": eq_vals,
                        "drawdown": drawdowns,
                    }
                )
                .with_columns(
                    pl.from_epoch(pl.col("ts_event"), time_unit="ns")
                    .dt.replace_time_zone("UTC")
                    .alias("timestamp")
                )
                .select("ts_event", "timestamp", "equity", "drawdown")
            )
        else:
            df = pl.DataFrame(
                schema={
                    "ts_event": pl.Int64,
                    "timestamp": pl.Datetime("ns", "UTC"),
                    "equity": pl.Float64,
                    "drawdown": pl.Float64,
                }
            )
        object.__setattr__(self, "_equity_df", df)
        return df

    def _ensure_trades_df(self) -> pl.DataFrame:
        if self._trades_df is not None:
            return self._trades_df
        raw = self._trades_raw
        df = (
            pl.DataFrame(raw, schema=_TRADES_SCHEMA)
            if raw and raw["position_id"]
            else pl.DataFrame(schema=_TRADES_SCHEMA)
        )
        object.__setattr__(self, "_trades_df", df)
        return df

    def _ensure_watched_df(self) -> pl.DataFrame:
        if self._watched_df is not None:
            return self._watched_df
        raw = self._watched_raw
        if isinstance(raw, dict):
            df = (
                pl.DataFrame(raw).sort(["ts_event", "symbol"])
                if raw and raw.get("ts_event")
                else pl.DataFrame(schema={"ts_event": pl.Int64, "symbol": pl.String})
            )
        elif raw:
            df = pl.DataFrame(raw).sort(["ts_event", "symbol"])
        else:
            df = pl.DataFrame(schema={"ts_event": pl.Int64, "symbol": pl.String})
        object.__setattr__(self, "_watched_df", df)
        return df

    def equity_curve(self) -> pl.DataFrame:
        """Return aligned ``(ts_event, timestamp, equity, drawdown)`` Polars DataFrame."""
        return self._ensure_equity_df().clone()

    def trades(self) -> pl.DataFrame:
        """Return round-trip position history as a Polars DataFrame."""
        return self._ensure_trades_df().clone()

    def watched(self) -> pl.DataFrame:
        """Return ``.watch(...)`` telemetry frame aligned by ``(ts_event, symbol)``."""
        return self._ensure_watched_df().clone()

    def stats(self) -> dict[str, Any]:
        """Return native Nautilus ``PortfolioAnalyzer`` stats alongside ``naughty`` metrics."""
        return {
            "metrics": dict(self.metrics),
            "pnls": dict(self._nautilus_stats_pnls),
            "returns": dict(self._nautilus_stats_returns),
            "general": dict(self._nautilus_stats_general),
        }

    def monthly(self) -> pl.DataFrame:
        """Return monthly breakdown ``(month, return_pct, net_pnl, trade_count, win_rate)``."""
        schema = {
            "month": pl.String,
            "return_pct": pl.Float64,
            "net_pnl": pl.Float64,
            "trade_count": pl.Int64,
            "win_rate": pl.Float64,
        }
        eq = self._ensure_equity_df()
        if eq.height == 0:
            return pl.DataFrame(schema=schema)

        month_end_eq = (
            eq.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("month"))
            .group_by("month", maintain_order=True)
            .agg(pl.col("equity").last().alias("end_eq"))
        )

        # Group closed trades by close month
        trade_stats: dict[str, tuple[float, int, int]] = {}
        closed_trades = self._ensure_trades_df().filter(
            pl.col("is_closed") & pl.col("ts_closed").is_not_null()
        )
        if closed_trades.height > 0:
            agg_t = (
                closed_trades.with_columns(
                    pl.from_epoch(pl.col("ts_closed"), time_unit="ns")
                    .dt.replace_time_zone("UTC")
                    .dt.strftime("%Y-%m")
                    .alias("month")
                )
                .group_by("month")
                .agg(
                    pl.col("realized_pnl").sum().alias("pnl_sum"),
                    pl.len().alias("cnt"),
                    (pl.col("realized_pnl") > 0.0).sum().alias("wins"),
                )
            )
            for row in agg_t.iter_rows(named=True):
                trade_stats[str(row["month"])] = (
                    float(row["pnl_sum"]),
                    int(row["cnt"]),
                    int(row["wins"]),
                )

        rows: list[dict[str, Any]] = []
        prev_eq = self.initial_capital
        for m, raw_end_eq in month_end_eq.iter_rows():
            end_eq = float(raw_end_eq)
            ret_pct = ((end_eq / prev_eq) - 1.0) if prev_eq > 0.0 else 0.0
            t_pnl, t_cnt, t_wins = trade_stats.get(m, (end_eq - prev_eq, 0, 0))
            rows.append(
                {
                    "month": str(m),
                    "return_pct": ret_pct,
                    "net_pnl": t_pnl,
                    "trade_count": t_cnt,
                    "win_rate": (t_wins / t_cnt) if t_cnt > 0 else 0.0,
                }
            )
            prev_eq = end_eq
        return pl.DataFrame(rows, schema=schema)

    def tearsheet(
        self,
        path: str | Path = "tearsheet.html",
        *,
        title: str | None = None,
        theme: str = "nautilus_dark",
    ) -> Path:
        """Render interactive Nautilus v2 Plotly HTML tearsheet via ``nautilus_trader.analysis``."""
        pd = _require_pandas("BacktestResult.tearsheet()")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_title = title or f"{self.strategy_name} ({self.timeframe})"
        if self._nautilus_returns_ts.size > 0:
            idx = pd.to_datetime(self._nautilus_returns_ts, unit="ns", utc=True)
            ret_series = pd.Series(self._nautilus_returns_vals, index=idx, dtype=float)
        else:
            if self._equity_df is None and self._equity_raw is not None:
                eq_ts, eq_vals, _ = self._equity_raw
            else:
                eq_df = self._ensure_equity_df()
                eq_ts = eq_df.get_column("ts_event").to_numpy()
                eq_vals = eq_df.get_column("equity").to_numpy()
            if eq_vals.size >= 2:
                prev = np.concatenate(([self.initial_capital], eq_vals[:-1]))
                rets = np.where(prev > 0.0, (eq_vals - prev) / np.where(prev > 0.0, prev, 1.0), 0.0)
                idx = pd.to_datetime(eq_ts, unit="ns", utc=True)
                ret_series = pd.Series(rets, index=idx, dtype=float)
            else:
                ret_series = pd.Series(
                    [0.0],
                    index=pd.to_datetime([0], unit="ns", utc=True),
                    dtype=float,
                )

        stats_pnls = self._nautilus_stats_pnls or {
            "USD": {
                "PnL (total)": self.final_equity - self.initial_capital,
                "PnL% (total)": float(self.metrics.get("total_return", 0.0)) * 100.0,
                "Win Rate": float(self.metrics.get("win_rate", 0.0)),
                "Expectancy": float(self.metrics.get("expectancy", 0.0)),
            }
        }
        stats_returns = self._nautilus_stats_returns or {
            "Sharpe Ratio (252 days)": float(self.metrics.get("sharpe", 0.0)),
            "Sortino Ratio (252 days)": float(self.metrics.get("sortino", 0.0)),
            "Profit Factor": float(self.metrics.get("profit_factor", 0.0)),
        }
        stats_general = self._nautilus_stats_general or {
            "Win Rate": float(self.metrics.get("win_rate", 0.0)),
            "Expectancy": float(self.metrics.get("expectancy", 0.0)),
        }
        cfg = TearsheetConfig(theme=theme, title=resolved_title)
        create_tearsheet_from_stats(
            stats_pnls=stats_pnls,
            stats_returns=stats_returns,
            stats_general=stats_general,
            returns=ret_series,
            output_path=str(out_path),
            title=resolved_title,
            config=cfg,
        )
        return out_path

    def diagnose(self) -> dict[str, Any]:
        """Return an LLM-friendly dictionary of risk/return ratios and execution diagnostics."""
        out: dict[str, Any] = {
            "strategy_name": self.strategy_name,
            "params": dict(self.params),
            "timeframe": self.timeframe,
            "initial_capital": self.initial_capital,
            "final_equity": self.final_equity,
            "net_pnl": self.final_equity - self.initial_capital,
            **self.metrics,
            **self.compiler_diagnostics,
            "diagnostics": dict(self.compiler_diagnostics),
        }
        return out

    def summary(self) -> str:
        """Format a crisp human-readable performance summary table."""
        m = self.metrics
        rows = (
            ("Strategy", self.strategy_name),
            ("Timeframe", self.timeframe),
            ("Initial Capital", f"{self.initial_capital:,.2f}"),
            ("Final Equity", f"{self.final_equity:,.2f}"),
            ("Total Return", f"{float(m['total_return']) * 100.0:+.2f}%"),
            ("CAGR", f"{float(m['cagr']) * 100.0:+.2f}%"),
            ("Sharpe", f"{float(m['sharpe']):.3f}"),
            ("Sortino", f"{float(m['sortino']):.3f}"),
            ("Max Drawdown", f"{float(m['max_drawdown']) * 100.0:.2f}%"),
            ("Calmar", f"{float(m['calmar']):.3f}"),
            ("Trades", f"{int(m['trade_count'])}"),
            ("Win Rate", f"{float(m['win_rate']) * 100.0:.1f}%"),
            ("Profit Factor", f"{float(m['profit_factor']):.3f}"),
            ("Turnover", f"{float(m['turnover']):.2f}x"),
            ("Fee Drag", f"{float(m['fee_drag_pct']) * 100.0:.3f}%"),
            ("Stop Hit Rate", f"{float(m['stop_hit_rate']) * 100.0:.1f}%"),
        )
        width = max(len(label) for label, _ in rows) + 2
        val_width = max(len(val) for _, val in rows)
        sep = "+" + "-" * (width + 2) + "+" + "-" * (val_width + 2) + "+"
        lines = [sep]
        lines.extend(f"| {label:<{width}} | {val:>{val_width}} |" for label, val in rows)
        lines.append(sep)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Collection of ``BacktestResult`` runs across an expanded ``@strategy`` parameter grid."""

    template_name: str
    results: tuple[BacktestResult, ...]

    def __len__(self) -> int:
        return len(self.results)

    def to_polars(
        self,
        *,
        sort_by: str = "sharpe",
        descending: bool = True,
    ) -> pl.DataFrame:
        """Materialize parameter combinations and metrics into a sorted Polars DataFrame."""
        metric_cols = (
            "total_return",
            "cagr",
            "sharpe",
            "sortino",
            "max_drawdown",
            "calmar",
            "win_rate",
            "profit_factor",
            "trade_count",
            "turnover",
            "fee_drag_pct",
            "stop_hit_rate",
            "final_equity",
        )
        if not self.results:
            return pl.DataFrame(
                schema=dict.fromkeys(metric_cols, pl.Float64) | {"trade_count": pl.Int64}
            )

        rows: list[dict[str, Any]] = []
        for res in self.results:
            diag = res.diagnose()
            row: dict[str, Any] = dict(res.params)
            for col in metric_cols:
                row[col] = diag[col]
            rows.append(row)
        df = pl.DataFrame(rows)
        if sort_by not in df.columns:
            raise InvalidExprError(
                f"Cannot sort sweep results by unknown column {sort_by!r}; "
                f"available columns: {df.columns}."
            )
        return df.sort(sort_by, descending=descending, nulls_last=True)

    def best(self, metric: str = "sharpe", *, maximize: bool | None = None) -> BacktestResult:
        """Return the ``BacktestResult`` optimizing ``metric`` across the grid."""
        if not self.results:
            raise InvalidExprError(f"Sweep {self.template_name!r} produced zero results.")
        first_diag = self.results[0].diagnose()
        if metric not in first_diag:
            raise InvalidExprError(
                f"Unknown sweep metric {metric!r}; available keys: {sorted(first_diag)}."
            )
        should_maximize = (metric != "max_drawdown") if maximize is None else maximize

        def _score(res: BacktestResult) -> float:
            val = float(res.diagnose()[metric])
            if math.isnan(val):
                return float("-inf") if should_maximize else float("inf")
            return val

        return max(self.results, key=_score) if should_maximize else min(self.results, key=_score)


def _compute_metrics_and_frames(
    *,
    strategy_name: str,
    params: dict[str, Any],
    timeframe: str,
    initial_capital: float,
    final_equity: float,
    equity_points: list[tuple[int, float]],
    positions: Sequence[Any],
    orders: Sequence[Any],
    watched_records: list[dict[str, Any]],
    raw_diagnostics: Mapping[str, int],
    nautilus_stats_pnls: Mapping[str, Any] | None = None,
    nautilus_stats_returns: Mapping[str, Any] | None = None,
    nautilus_stats_general: Mapping[str, Any] | None = None,
    nautilus_returns_ts: np.ndarray | None = None,
    nautilus_returns_vals: np.ndarray | None = None,
    total_funding_pnl: float = 0.0,
    equity_arrays: tuple[np.ndarray, np.ndarray] | None = None,
    watched_columns: dict[str, list[Any]] | None = None,
) -> BacktestResult:
    tf_ns = parse_timeframe_ns(timeframe)
    periods_per_year = _NS_PER_YEAR / float(tf_ns)

    if equity_arrays is not None and equity_arrays[0].size > 0:
        eq_ts = np.ascontiguousarray(equity_arrays[0], dtype=np.int64)
        eq_vals = np.ascontiguousarray(equity_arrays[1], dtype=np.float64)
    elif equity_points:
        eq_ts = np.asarray([pt[0] for pt in equity_points], dtype=np.int64)
        eq_vals = np.asarray([pt[1] for pt in equity_points], dtype=np.float64)
    else:
        eq_ts = np.asarray([0], dtype=np.int64)
        eq_vals = np.asarray([final_equity], dtype=np.float64)

    peaks = np.maximum.accumulate(np.maximum(eq_vals, initial_capital))
    drawdowns = np.where(peaks > 0.0, np.maximum((peaks - eq_vals) / peaks, 0.0), 0.0)
    max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    # Prepend initial capital to compute step-by-step returns including bar 1
    curve_with_init = np.concatenate(([initial_capital], eq_vals))
    prev = curve_with_init[:-1]
    curr = curve_with_init[1:]
    valid_mask = prev > 0.0
    step_rets = np.where(valid_mask, (curr - prev) / np.where(valid_mask, prev, 1.0), 0.0)

    sharpe = 0.0
    sortino = 0.0
    if step_rets.size >= 2:
        mean_r = float(np.mean(step_rets))
        std_r = float(np.std(step_rets, ddof=1))
        if std_r > 1e-15:
            sharpe = (mean_r / std_r) * math.sqrt(periods_per_year)
        downside = np.minimum(step_rets, 0.0)
        downside_rms = float(np.sqrt(np.mean(downside * downside)))
        if downside_rms > 1e-15:
            sortino = (mean_r / downside_rms) * math.sqrt(periods_per_year)

    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0.0 else 0.0
    cagr = 0.0
    if eq_ts.size >= 2 and final_equity > 0.0 and initial_capital > 0.0:
        elapsed_ns = int(eq_ts[-1]) - int(eq_ts[0]) + tf_ns
        years = float(elapsed_ns) / _NS_PER_YEAR
        if years > 0.0:
            cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
    calmar = (cagr / max_dd) if max_dd > 1e-12 else 0.0

    # Deduplicate and order round-trip positions column-wise (zero per-trade dict overhead)
    seen_pos_keys: set[tuple[str, int]] = set()
    ordered_positions = sorted(positions, key=lambda p: (int(p.ts_opened), str(p.id)))
    col_pos_id: list[str] = []
    col_inst_id: list[str] = []
    col_side: list[str] = []
    col_qty: list[float] = []
    col_avg_open: list[float] = []
    col_avg_close: list[float | None] = []
    col_realized: list[float] = []
    col_comm: list[float] = []
    col_ts_open: list[int] = []
    col_ts_close: list[int | None] = []
    col_dur: list[int] = []
    col_closed: list[bool] = []
    closed_pnls: list[float] = []

    for pos in ordered_positions:
        iid_s = str(pos.instrument_id)
        ts_o = int(pos.ts_opened)
        dedup_key = (iid_s, ts_o)
        if dedup_key in seen_pos_keys:
            continue
        seen_pos_keys.add(dedup_key)
        rpnl = pos.realized_pnl
        pnl_val = float(rpnl.as_double()) if rpnl is not None else 0.0
        pos_comms = pos.commissions()
        comm_val = sum(float(m.as_double()) for m in pos_comms) if pos_comms else 0.0
        is_closed = bool(pos.is_closed)
        if is_closed:
            closed_pnls.append(pnl_val)
        col_pos_id.append(str(pos.id))
        col_inst_id.append(iid_s)
        col_side.append(str(pos.entry.name))
        col_qty.append(float(pos.peak_qty.as_double()))
        col_avg_open.append(float(pos.avg_px_open))
        avg_c = pos.avg_px_close
        col_avg_close.append(float(avg_c) if avg_c is not None else None)
        col_realized.append(pnl_val)
        col_comm.append(comm_val)
        col_ts_open.append(ts_o)
        ts_c = pos.ts_closed
        col_ts_close.append(int(ts_c) if ts_c is not None else None)
        col_dur.append(int(pos.duration_ns))
        col_closed.append(is_closed)

    trade_count = len(col_pos_id)
    expectancy = 0.0
    t_stat = 0.0
    if closed_pnls:
        wins = [p for p in closed_pnls if p > 0.0]
        losses = [p for p in closed_pnls if p < 0.0]
        win_rate = len(wins) / len(closed_pnls)
        expectancy = float(np.mean(closed_pnls))
        if len(closed_pnls) >= 2:
            pnl_std = float(np.std(closed_pnls, ddof=1))
            if pnl_std > 1e-15:
                t_stat = expectancy / (pnl_std / math.sqrt(len(closed_pnls)))
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        if gross_loss > 1e-12:
            profit_factor = gross_win / gross_loss
        elif gross_win > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
    else:
        win_rate = 0.0
        profit_factor = 0.0

    # Total traded notional & commissions from executed orders
    total_notional = 0.0
    total_commissions = 0.0
    for order in orders:
        filled = float(order.filled_qty.as_double())
        if filled > 0.0:
            avg_px = order.avg_px
            if avg_px is not None:
                total_notional += filled * float(avg_px)
        ord_comms = order.commissions()
        if ord_comms:
            if isinstance(ord_comms, Mapping):
                total_commissions += sum(float(m.as_double()) for m in ord_comms.values())
            else:
                total_commissions += sum(float(m.as_double()) for m in ord_comms)

    mean_eq = float(np.mean(eq_vals)) if eq_vals.size > 0 else initial_capital
    turnover = (total_notional / mean_eq) if mean_eq > 0.0 else 0.0
    fee_drag_pct = (total_commissions / initial_capital) if initial_capital > 0.0 else 0.0

    diagnostics: dict[str, int] = {k: 0 for k in _DEFAULT_DIAGNOSTIC_KEYS}
    for k, v in raw_diagnostics.items():
        diagnostics[k] = int(v)

    stop_exits = diagnostics["stop_hits"] + diagnostics["trail_hits"]
    stop_hit_rate = (stop_exits / trade_count) if trade_count > 0 else 0.0

    trades_raw: dict[str, list[Any]] = {
        "position_id": col_pos_id,
        "instrument_id": col_inst_id,
        "side": col_side,
        "qty": col_qty,
        "avg_px_open": col_avg_open,
        "avg_px_close": col_avg_close,
        "realized_pnl": col_realized,
        "commission": col_comm,
        "ts_opened": col_ts_open,
        "ts_closed": col_ts_close,
        "duration_ns": col_dur,
        "is_closed": col_closed,
    }
    watched_raw: dict[str, list[Any]] | list[dict[str, Any]] | None = (
        watched_columns
        if watched_columns is not None
        else (watched_records if watched_records else None)
    )

    metrics: dict[str, float | int] = {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "expectancy": expectancy,
        "t_stat": t_stat,
        "profit_factor": profit_factor,
        "trade_count": trade_count,
        "turnover": turnover,
        "fee_drag_pct": fee_drag_pct,
        "stop_hit_rate": stop_hit_rate,
        "total_funding_pnl": float(total_funding_pnl),
    }
    return BacktestResult(
        strategy_name=strategy_name,
        params=dict(params),
        timeframe=timeframe,
        initial_capital=initial_capital,
        final_equity=final_equity,
        metrics=metrics,
        compiler_diagnostics=diagnostics,
        _nautilus_stats_pnls=dict(nautilus_stats_pnls) if nautilus_stats_pnls else {},
        _nautilus_stats_returns=dict(nautilus_stats_returns) if nautilus_stats_returns else {},
        _nautilus_stats_general=dict(nautilus_stats_general) if nautilus_stats_general else {},
        _nautilus_returns_ts=(
            nautilus_returns_ts if nautilus_returns_ts is not None else np.empty(0, dtype=np.int64)
        ),
        _nautilus_returns_vals=(
            nautilus_returns_vals
            if nautilus_returns_vals is not None
            else np.empty(0, dtype=np.float64)
        ),
        _equity_raw=(eq_ts, eq_vals, drawdowns),
        _trades_raw=trades_raw,
        _watched_raw=watched_raw,
    )


class _SpreadSlipFeeModel(FeeModel):
    """Maker/taker fee model adding causal half-spread taker cost and stop-loss slippage."""

    def __init__(
        self,
        *,
        maker: float,
        taker: float,
        include_spread: bool,
        stop_slip_offset: float,
        spread_series_by_inst: Mapping[str, tuple[np.ndarray, np.ndarray]],
        quote_tick_insts: frozenset[str],
    ) -> None:
        super().__init__()
        self._maker = float(maker)
        self._taker = float(taker)
        self._include_spread = bool(include_spread)
        self._stop_slip_offset = float(stop_slip_offset)
        self._spread_series = dict(spread_series_by_inst)
        self._quote_tick_insts = quote_tick_insts

    def _lookup_spread(self, iid_str: str, ts_ns: int) -> float:
        entry = self._spread_series.get(iid_str)
        if entry is None:
            return 0.0
        ts_arr, sp_arr = entry
        if ts_arr.size == 0:
            return 0.0
        idx = int(np.searchsorted(ts_arr, ts_ns, side="right")) - 1
        if idx < 0:
            return 0.0
        val = float(sp_arr[idx])
        return val if (math.isfinite(val) and val > 0.0) else 0.0

    def get_commission(
        self,
        _order: Any,
        _fill_quantity: Any,
        _fill_px: Any,
        _instrument: Any,
    ) -> Money:
        qty_f = (
            float(_fill_quantity.as_double())
            if hasattr(_fill_quantity, "as_double")
            else float(_fill_quantity)
        )
        px_f = float(_fill_px.as_double()) if hasattr(_fill_px, "as_double") else float(_fill_px)
        mult = (
            float(_instrument.multiplier.as_double())
            if getattr(_instrument, "multiplier", None) is not None
            else 1.0
        )
        is_maker = getattr(_order, "liquidity_side", None) == LiquiditySide.MAKER
        rate = self._maker if is_maker else self._taker
        comm = qty_f * px_f * mult * rate

        iid_str = str(_instrument.id)
        if self._include_spread and not is_maker and iid_str not in self._quote_tick_insts:
            ts_ns = int(getattr(_order, "ts_last", 0))
            sp = self._lookup_spread(iid_str, ts_ns)
            if sp > 0.0:
                comm += 0.5 * sp * qty_f * mult

        if self._stop_slip_offset > 0.0 and getattr(_order, "order_type", None) in (
            OrderType.STOP_MARKET,
            OrderType.TRAILING_STOP_MARKET,
        ):
            comm += self._stop_slip_offset * qty_f * mult

        raw_ccy = getattr(_instrument, "quote_currency", None) or getattr(
            _instrument, "currency", None
        )
        q_ccy: Currency = raw_ccy if isinstance(raw_ccy, Currency) else Currency.from_str("USD")
        return Money(comm, q_ccy)


_COMPILE_ACCEPTS_PLAN: bool | None = None
_SWEEP_POOL_LOCK = threading.Lock()
_SWEEP_POOL: tuple[int, ProcessPoolExecutor] | None = None


def _shutdown_sweep_pool() -> None:
    """Cleanly shut down the cached sweep worker pool on process exit or error."""
    global _SWEEP_POOL
    with _SWEEP_POOL_LOCK:
        entry = _SWEEP_POOL
        _SWEEP_POOL = None
    if entry is not None:
        entry[1].shutdown(wait=True, cancel_futures=True)


atexit.register(_shutdown_sweep_pool)


def _init_sweep_worker() -> None:
    """Cap nested Polars/Rayon/BLAS thread pools inside multiprocess sweep workers."""
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _get_sweep_pool(min_workers: int) -> ProcessPoolExecutor:
    """Return a warm ``ProcessPoolExecutor`` with at least ``min_workers`` workers."""
    global _SWEEP_POOL
    with _SWEEP_POOL_LOCK:
        if _SWEEP_POOL is not None:
            size, pool = _SWEEP_POOL
            if size >= min_workers and not getattr(pool, "_broken", False):
                return pool
            _SWEEP_POOL = None
            pool.shutdown(wait=True, cancel_futures=True)
        pool = ProcessPoolExecutor(max_workers=min_workers, initializer=_init_sweep_worker)
        _SWEEP_POOL = (min_workers, pool)
        return pool


def _compile_strategy_prepared(
    strat: Strategy,
    *,
    instruments: InstrumentsInput,
    timeframe: str,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    sync_grace_ms: int,
    rebalance_timeout_ms: int,
    reference_only: Sequence[str],
    plan: StrategyPlan | None = None,
) -> NautilusStrategy:
    """Compile ``strat``, skipping redundant ``inspect()`` when ``plan`` is already bound."""
    global _COMPILE_ACCEPTS_PLAN
    if plan is not None:
        from naughty.compiler import compile_strategy

        if _COMPILE_ACCEPTS_PLAN is None:
            _COMPILE_ACCEPTS_PLAN = "_plan" in inspect.signature(compile_strategy).parameters
        if _COMPILE_ACCEPTS_PLAN:
            compile_fn: Any = compile_strategy
            return compile_fn(
                strat,
                instruments=instruments,
                timeframe=timeframe,
                missing_bar=missing_bar,
                ffill_limit=ffill_limit,
                sync_grace_ms=sync_grace_ms,
                rebalance_timeout_ms=rebalance_timeout_ms,
                reference_only=reference_only,
                _plan=plan,
            )
    return strat.compile(
        instruments=instruments,
        timeframe=timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        reference_only=reference_only,
    )


class _ReusableBacktestSession:
    """Reusable ``BacktestEngine`` + pre-built ``Bar``/funding session for single runs & sweeps.

    Constructs venues, ``PerpFundingModule``s, instruments, Nautilus ``Bar`` objects, and
    quantized OHLCV arrays once, then resets cleanly (``engine.reset()``,
    ``engine.clear_strategies()``, ``mod.reset()``) between sweep combinations so zero state
    ever leaks across runs.
    """

    __slots__ = (
        "_aux_payload",
        "_base_ccy",
        "_base_ts_union",
        "_cse_cache",
        "_dataset",
        "_engine",
        "_funding_modules",
        "_has_run",
        "_has_ticks",
        "_init_cap",
        "_instruments_by_alias",
        "_per_venue_cap",
        "_quantized_ohlcv",
        "_ref_set",
        "_traded_venues",
    )

    def __init__(
        self,
        *,
        dataset: _PreparedDataset,
        capital: float = 100_000.0,
        fill_model: FillModel | None = None,
        fee_model: FeeModel | None = None,
        settle_funding: bool = True,
        cse_cache: dict[Any, Any] | None = None,
    ) -> None:
        if isinstance(capital, bool) or not isinstance(capital, int | float) or capital <= 0.0:
            raise InvalidExprError(f"capital must be a positive number > 0, got {capital!r}.")
        if fee_model is not None and not isinstance(fee_model, FeeModel):
            raise InvalidExprError(
                f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}."
            )

        self._dataset = dataset
        self._init_cap = float(capital)
        self._cse_cache = cse_cache
        self._has_run = False

        venue_spec = dataset.venue_spec
        ref_set = dataset.reference_symbols
        self._ref_set = ref_set

        traded_venues = list(
            dict.fromkeys(
                InstrumentId.from_str(iid_str).venue
                for alias, iid_str in dataset.instrument_id_strs.items()
                if alias not in ref_set
            )
        )
        if not traded_venues:
            traded_venues = [Venue(venue_spec.name)]
        self._traded_venues = traded_venues

        all_venues = list(
            dict.fromkeys(
                [
                    *traded_venues,
                    *(
                        InstrumentId.from_str(iid_str).venue
                        for iid_str in dataset.instrument_id_strs.values()
                    ),
                ]
            )
        )
        ref_only_venues = [v for v in all_venues if v not in traded_venues]

        base_ccy = Currency.from_str(venue_spec.base_currency)
        self._base_ccy = base_ccy

        resolved_fee_model: FeeModel
        if fee_model is not None:
            resolved_fee_model = fee_model
        else:
            spread_series_by_inst: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            quote_tick_insts: set[str] = set()
            if venue_spec.fees.include_spread:
                for alias, iid_str in dataset.instrument_id_strs.items():
                    base_s = dataset.bars_by_symbol_tf.get(alias, {}).get(dataset.timeframe)
                    if base_s is not None and "spread" in base_s.aux:
                        spread_series_by_inst[iid_str] = (base_s.ts_event, base_s.aux["spread"])
                    if dataset.ticks_by_symbol.get(alias):
                        quote_tick_insts.add(iid_str)

            if venue_spec.fees.include_spread or venue_spec.fees.stop_slip_offset > 0.0:
                resolved_fee_model = _SpreadSlipFeeModel(
                    maker=venue_spec.fees.maker,
                    taker=venue_spec.fees.taker,
                    include_spread=venue_spec.fees.include_spread,
                    stop_slip_offset=venue_spec.fees.stop_slip_offset,
                    spread_series_by_inst=spread_series_by_inst,
                    quote_tick_insts=frozenset(quote_tick_insts),
                )
            else:
                resolved_fee_model = MakerTakerFeeModel(
                    Decimal(str(venue_spec.fees.maker)),
                    Decimal(str(venue_spec.fees.taker)),
                )
        resolved_fill_model = fill_model if fill_model is not None else DefaultFillModel(1.0, 0.0)

        # Pre-index per-venue perpetual funding series when settle_funding=True on CRYPTO_PERP.
        funding_series_by_venue: dict[Venue, dict[InstrumentId, InstrumentFundingSeries]] = {}
        if settle_funding and venue_spec.asset_class is AssetClass.CRYPTO_PERP:
            for alias, iid_str in dataset.instrument_id_strs.items():
                if alias in ref_set:
                    continue
                base_s = dataset.bars_by_symbol_tf.get(alias, {}).get(dataset.timeframe)
                if base_s is None or "funding" not in base_s.aux:
                    continue
                rates = base_s.aux["funding"]
                if not bool(np.any(np.isfinite(rates) & (rates != 0.0))):
                    continue
                raw_mark = base_s.aux.get("mark_px")
                if raw_mark is not None:
                    marks = np.where(
                        np.isfinite(raw_mark) & (raw_mark > 0.0), raw_mark, base_s.close
                    )
                else:
                    marks = base_s.close
                iid = InstrumentId.from_str(iid_str)
                funding_series_by_venue.setdefault(iid.venue, {})[iid] = InstrumentFundingSeries(
                    instrument_id=iid,
                    ts_event=base_s.ts_event,
                    funding_rate=rates,
                    mark_price=marks,
                )

        funding_modules: list[PerpFundingModule] = []
        engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
        self._engine = engine
        self._funding_modules = funding_modules
        self._per_venue_cap = self._init_cap / float(len(traded_venues))

        try:
            venue_base_ccy: Currency | None = (
                None if venue_spec.account_type is AccountType.CASH else base_ccy
            )
            for v in traded_venues:
                v_modules: list[Any] | None = None
                v_funding = funding_series_by_venue.get(v)
                if v_funding:
                    f_mod = PerpFundingModule(v_funding, settlement_currency=base_ccy)
                    funding_modules.append(f_mod)
                    v_modules = [f_mod]
                engine.add_venue(
                    venue=v,
                    oms_type=venue_spec.oms_type,
                    account_type=venue_spec.account_type,
                    starting_balances=[Money(self._per_venue_cap, base_ccy)],
                    base_currency=venue_base_ccy,
                    fill_model=resolved_fill_model,
                    fee_model=resolved_fee_model,
                    modules=v_modules,
                    allow_cash_borrowing=venue_spec.allow_cash_borrowing,
                )
            usd_ccy = Currency.from_str("USD")
            for rv in ref_only_venues:
                engine.add_venue(
                    venue=rv,
                    oms_type=OmsType.NETTING,
                    account_type=AccountType.MARGIN,
                    starting_balances=[Money(1.0, usd_ccy)],
                    base_currency=usd_ccy,
                    fill_model=resolved_fill_model,
                    fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
                )

            instruments_by_alias: dict[str, NautilusInstrument] = {}
            bar_groups: list[tuple[str, list[Bar]]] = []
            base_ts_union: list[np.ndarray] = []
            aux_payload: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
            quantized_ohlcv: dict[
                tuple[str, str],
                tuple[
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    Mapping[str, np.ndarray],
                ],
            ] = {}

            for alias, iid_str in dataset.instrument_id_strs.items():
                iid = InstrumentId.from_str(iid_str)
                if alias in dataset.instrument_specs:
                    inst = dataset.instrument_specs[alias]
                else:
                    synth_vspec = PRESET_VENUES["EQUITY"] if alias in ref_set else venue_spec
                    inst = build_synthetic_instrument(
                        alias=alias,
                        instrument_id=iid,
                        venue_spec=synth_vspec,
                        price_precision=dataset.price_precisions[alias],
                    )
                instruments_by_alias[alias] = inst
                engine.add_instrument(inst)
                for tf_key, bar_series in dataset.bars_by_symbol_tf[alias].items():
                    if tf_key == dataset.timeframe and alias not in ref_set:
                        base_ts_union.append(bar_series.ts_event)
                    if bar_series.aux:
                        aux_payload[(alias, tf_key)] = (bar_series.ts_event, bar_series.aux)
                    bars_chunk, q_tuple = _series_to_bars_and_quantized(
                        bar_series, instrument=inst, timeframe=tf_key
                    )
                    if bars_chunk:
                        bar_groups.append((str(bars_chunk[0].bar_type), bars_chunk))
                        quantized_ohlcv[(alias, tf_key)] = q_tuple

            self._instruments_by_alias = instruments_by_alias
            self._base_ts_union = base_ts_union
            self._aux_payload = aux_payload
            self._quantized_ohlcv = quantized_ohlcv

            if len(bar_groups) == 1:
                all_bars = bar_groups[0][1]
            elif bar_groups:
                # Sort bar groups by str(bar_type) once, flatten, then use C-speed stable Timsort
                # on ts_event alone so tie-breaking matches (ts_event, str(bar_type)).
                bar_groups.sort(key=lambda item: item[0])
                all_bars = []
                for _bt_key, chunk in bar_groups:
                    all_bars.extend(chunk)
                all_bars.sort(key=attrgetter("ts_event"))
            else:
                all_bars = []

            has_ticks = False
            all_ticks: list[Any] = []
            if dataset.ticks_by_symbol:
                for tick_list in dataset.ticks_by_symbol.values():
                    all_ticks.extend(tick_list)
                if all_ticks:
                    has_ticks = True
                    all_ticks.sort(key=attrgetter("ts_event"))

            self._has_ticks = has_ticks
            if has_ticks:
                if all_bars:
                    engine.add_data(all_bars, validate=False, sort=False)
                engine.add_data(all_ticks, validate=False, sort=True)
            else:
                engine.add_data(all_bars, validate=False, sort=True)
                if funding_modules:
                    all_bar_ts_parts = [
                        bar_s.ts_event
                        for tf_map in dataset.bars_by_symbol_tf.values()
                        for bar_s in tf_map.values()
                        if len(bar_s) > 0
                    ]
                    if all_bar_ts_parts:
                        sorted_bar_ts = (
                            all_bar_ts_parts[0]
                            if len(all_bar_ts_parts) == 1
                            else np.unique(np.concatenate(all_bar_ts_parts))
                        )
                        for f_mod in funding_modules:
                            set_ts_fn = getattr(f_mod, "set_bar_timestamps", None)
                            if callable(set_ts_fn):
                                set_ts_fn(sorted_bar_ts)
        except BaseException:
            engine.dispose()
            raise

    def run_strategy(
        self,
        nautilus_strategy: NautilusStrategy,
        *,
        strategy_name: str = "strategy",
        params: Mapping[str, Any] | None = None,
    ) -> BacktestResult:
        """Execute ``nautilus_strategy`` on this session, resetting cleanly if previously run."""
        engine = self._engine
        if self._has_run:
            engine.reset()
            engine.clear_strategies()
            for mod in self._funding_modules:
                mod.reset()
        self._has_run = True

        if self._aux_payload:
            ingest_aux = getattr(nautilus_strategy, "naughty_ingest_aux_series", None)
            if callable(ingest_aux):
                ingest_aux(self._aux_payload)

        precompute_fn = getattr(nautilus_strategy, "naughty_precompute_backtest_tape", None)
        if callable(precompute_fn):
            precompute_fn(self._quantized_ohlcv, cse_cache=self._cse_cache)

        if self._has_ticks:
            set_has_ticks = getattr(nautilus_strategy, "naughty_set_has_ticks", None)
            if callable(set_has_ticks):
                set_has_ticks(True)

        engine.add_strategy(nautilus_strategy)
        engine.run()

        dataset = self._dataset
        base_ccy = self._base_ccy
        ref_set = self._ref_set
        final_equity = 0.0
        for v in self._traded_venues:
            account = engine.portfolio.account(v)
            if account is None:
                final_equity += self._per_venue_cap
                continue
            bal_money = account.balance_total(base_ccy)
            cash_bal = float(bal_money.as_double()) if bal_money is not None else 0.0
            if bool(account.is_cash_account()):
                holdings_val = 0.0
                for alias, inst in self._instruments_by_alias.items():
                    if inst.id.venue != v or alias in ref_set:
                        continue
                    sqty = float(engine.portfolio.net_position(inst.id))
                    if abs(sqty) <= 1e-12:
                        continue
                    base_bars = dataset.bars_by_symbol_tf[alias][dataset.timeframe]
                    last_px = float(base_bars.close[-1])
                    if math.isfinite(last_px) and last_px > 0.0:
                        holdings_val += sqty * _instrument_unit_notional(inst, last_px)
                final_equity += cash_bal + holdings_val
            else:
                unrealized_map = engine.portfolio.unrealized_pnls(v)
                unreal_money = unrealized_map.get(base_ccy) if unrealized_map else None
                unreal_val = float(unreal_money.as_double()) if unreal_money is not None else 0.0
                final_equity += cash_bal + unreal_val

        # Extract native Nautilus PortfolioAnalyzer stats before next reset / disposal
        n_stats_pnls: dict[str, Any] = {}
        n_stats_returns: dict[str, Any] = {}
        n_stats_general: dict[str, Any] = {}
        n_ret_ts = np.empty(0, dtype=np.int64)
        n_ret_vals = np.empty(0, dtype=np.float64)
        try:
            nt_res = engine.get_result()
            raw_pnls = getattr(nt_res, "stats_pnls", None)
            if isinstance(raw_pnls, Mapping):
                n_stats_pnls = {
                    str(k): dict(v) for k, v in raw_pnls.items() if isinstance(v, Mapping)
                }
            raw_rets = getattr(nt_res, "stats_returns", None)
            if isinstance(raw_rets, Mapping):
                n_stats_returns = dict(raw_rets)
            raw_gen = getattr(nt_res, "stats_general", None)
            if isinstance(raw_gen, Mapping):
                n_stats_general = dict(raw_gen)
            raw_ret_map = getattr(nt_res, "returns_series", None)
            if isinstance(raw_ret_map, Mapping) and raw_ret_map:
                sorted_rets = sorted(raw_ret_map.items(), key=lambda kv: int(kv[0]))
                n_ret_ts = np.asarray([int(k) for k, _ in sorted_rets], dtype=np.int64)
                n_ret_vals = np.asarray([float(v) for _, v in sorted_rets], dtype=np.float64)
        except Exception:
            pass

        funding_modules = self._funding_modules
        total_funding_pnl = sum(mod.total_funding_pnl for mod in funding_modules)
        positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]

        equity_arrays: tuple[np.ndarray, np.ndarray] | None = None
        equity_points: list[tuple[int, float]] = []
        eq_arr_fn = getattr(nautilus_strategy, "naughty_equity_arrays", None)
        if callable(eq_arr_fn):
            raw_arrs = eq_arr_fn()
            if isinstance(raw_arrs, tuple) and len(raw_arrs) == 2 and raw_arrs[0].size > 0:
                ts_a = np.ascontiguousarray(raw_arrs[0], dtype=np.int64)
                val_a = np.ascontiguousarray(raw_arrs[1], dtype=np.float64)
                last_ts = int(ts_a[-1])
                if any(mod.last_settled_ts_ns == last_ts for mod in funding_modules):
                    val_a = val_a.copy()
                    val_a[-1] = final_equity
                equity_arrays = (ts_a, val_a)
        if equity_arrays is None:
            eq_fn = getattr(nautilus_strategy, "naughty_equity_points", None)
            equity_points = list(eq_fn()) if callable(eq_fn) else []
            if equity_points and any(
                mod.last_settled_ts_ns == equity_points[-1][0] for mod in funding_modules
            ):
                # PerpFundingModule settles after strategy.on_bar() at ts_now; align final MTM.
                equity_points[-1] = (equity_points[-1][0], final_equity)
            if not equity_points and self._base_ts_union:
                merged_ts = np.unique(np.concatenate(self._base_ts_union))
                if merged_ts.size == 1:
                    equity_points = [(int(merged_ts[0]), final_equity)]
                elif merged_ts.size >= 2:
                    equity_points = _reconstruct_fallback_equity(
                        merged_ts=merged_ts,
                        initial_capital=self._init_cap,
                        final_equity=final_equity,
                        positions=positions,
                    )

        watched_columns: dict[str, list[Any]] | None = None
        watched_records: list[dict[str, Any]] = []
        watched_col_fn = getattr(nautilus_strategy, "naughty_watched_columns", None)
        if callable(watched_col_fn):
            raw_cols = watched_col_fn()
            if isinstance(raw_cols, dict):
                watched_columns = raw_cols
        if watched_columns is None:
            watched_fn = getattr(nautilus_strategy, "naughty_watched_records", None)
            watched_records = list(watched_fn()) if callable(watched_fn) else []

        diag_fn = getattr(nautilus_strategy, "naughty_diagnostics", None)
        raw_diagnostics: dict[str, int] = dict(diag_fn()) if callable(diag_fn) else {}

        orders = list(engine.cache.orders())

        return _compute_metrics_and_frames(
            strategy_name=strategy_name,
            params=dict(params) if params is not None else {},
            timeframe=dataset.timeframe,
            initial_capital=self._init_cap,
            final_equity=final_equity,
            equity_points=equity_points,
            positions=positions,
            orders=orders,
            watched_records=watched_records,
            raw_diagnostics=raw_diagnostics,
            nautilus_stats_pnls=n_stats_pnls,
            nautilus_stats_returns=n_stats_returns,
            nautilus_stats_general=n_stats_general,
            nautilus_returns_ts=n_ret_ts,
            nautilus_returns_vals=n_ret_vals,
            total_funding_pnl=total_funding_pnl,
            equity_arrays=equity_arrays,
            watched_columns=watched_columns,
        )

    def dispose(self) -> None:
        self._engine.dispose()


def execute_nautilus_backtest(
    nautilus_strategy: NautilusStrategy,
    *,
    dataset: _PreparedDataset,
    capital: float = 100_000.0,
    strategy_name: str = "strategy",
    params: Mapping[str, Any] | None = None,
    fill_model: FillModel | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
) -> BacktestResult:
    """Execute a compiled or native ``NautilusStrategy`` inside ``BacktestEngine`` safely."""
    session = _ReusableBacktestSession(
        dataset=dataset,
        capital=capital,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        cse_cache=None,
    )
    try:
        return session.run_strategy(
            nautilus_strategy,
            strategy_name=strategy_name,
            params=params,
        )
    finally:
        session.dispose()


def _reconstruct_fallback_equity(
    *,
    merged_ts: np.ndarray,
    initial_capital: float,
    final_equity: float,
    positions: Sequence[Any],
) -> list[tuple[int, float]]:
    deltas_by_ts: dict[int, float] = {}
    seen: set[tuple[str, int]] = set()
    for pos in positions:
        key = (str(pos.instrument_id), int(pos.ts_opened))
        if key in seen:
            continue
        seen.add(key)
        if pos.is_closed and pos.ts_closed is not None and pos.realized_pnl is not None:
            close_ts = int(pos.ts_closed)
            deltas_by_ts[close_ts] = deltas_by_ts.get(close_ts, 0.0) + float(
                pos.realized_pnl.as_double()
            )

    points: list[tuple[int, float]] = []
    running = initial_capital
    sorted_closes = sorted(deltas_by_ts.items())
    idx = 0
    n_closes = len(sorted_closes)
    for ts_raw in merged_ts.tolist():
        ts_i = int(ts_raw)
        while idx < n_closes and sorted_closes[idx][0] <= ts_i:
            running += sorted_closes[idx][1]
            idx += 1
        points.append((ts_i, running))
    if points:
        points[-1] = (points[-1][0], final_equity)
    return points


# --- 4. Top-level Public Execution API: run() & sweep() ---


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
    start: str | None,
    end: str | None,
    venue: str | VenueSpec | None,
    fees: Fees | None,
    bar_timestamps: BarTimestampAlignment,
) -> _PreparedDataset:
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
            start=start,
            end=end,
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
    )


def _compile_and_execute_prepared(
    strat: Strategy,
    *,
    params: dict[str, Any],
    dataset: _PreparedDataset,
    capital: float,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    sync_grace_ms: int,
    rebalance_timeout_ms: int,
    fill_model: FillModel | None,
    fee_model: FeeModel | None,
    settle_funding: bool,
    plan: StrategyPlan | None = None,
) -> BacktestResult:
    compiled = _compile_strategy_prepared(
        strat,
        instruments=dataset.instrument_id_strs,
        timeframe=dataset.timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        reference_only=tuple(sorted(dataset.reference_symbols)),
        plan=plan,
    )
    return execute_nautilus_backtest(
        compiled,
        dataset=dataset,
        capital=capital,
        strategy_name=strat.name,
        params=params,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
    )


def _run_prepared_strategy_task(
    task: tuple[
        dict[str, Any],
        Strategy,
        _PreparedDataset,
        float,
        MissingBarPolicy,
        int | None,
        int,
        int,
        FillModel | None,
        FeeModel | None,
        bool,
    ],
) -> BacktestResult:
    (
        params,
        strat,
        dataset,
        capital,
        missing_bar,
        ffill_limit,
        sync_grace_ms,
        rebalance_timeout_ms,
        fill_model,
        fee_model,
        settle_funding,
    ) = task
    return _compile_and_execute_prepared(
        strat,
        params=params,
        dataset=dataset,
        capital=capital,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
    )


type _SweepSharedConfig = tuple[
    _PreparedDataset,
    float,
    MissingBarPolicy,
    int | None,
    int,
    int,
    FillModel | None,
    FeeModel | None,
    bool,
    tuple[str, ...],
]
type _SweepIndexedItem = tuple[int, dict[str, Any], Strategy, StrategyPlan]


def _run_sweep_worker_chunk(
    args: tuple[_SweepSharedConfig, list[_SweepIndexedItem]],
) -> list[tuple[int, BacktestResult]]:
    """Run a chunk of sweep combos on a single local ``_ReusableBacktestSession``.

    The session, ``BacktestEngine``, and sweep-scoped ``cse_cache`` live strictly inside this
    function and are disposed in ``finally`` before returning, guaranteeing zero state leakage
    across separate ``sweep()`` calls even when worker processes are pooled.
    """
    shared_cfg, indexed_items = args
    (
        dataset,
        capital,
        missing_bar,
        ffill_limit,
        sync_grace_ms,
        rebalance_timeout_ms,
        fill_model,
        fee_model,
        settle_funding,
        ref_tuple,
    ) = shared_cfg

    cse_cache: dict[Any, Any] = {}
    session = _ReusableBacktestSession(
        dataset=dataset,
        capital=capital,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        cse_cache=cse_cache,
    )
    out: list[tuple[int, BacktestResult]] = []
    try:
        for orig_idx, params, strat, bound_plan in indexed_items:
            compiled = _compile_strategy_prepared(
                strat,
                instruments=dataset.instrument_id_strs,
                timeframe=dataset.timeframe,
                missing_bar=missing_bar,
                ffill_limit=ffill_limit,
                sync_grace_ms=sync_grace_ms,
                rebalance_timeout_ms=rebalance_timeout_ms,
                reference_only=ref_tuple,
                plan=bound_plan,
            )
            res = session.run_strategy(
                compiled,
                strategy_name=strat.name,
                params=params,
            )
            out.append((orig_idx, res))
        return out
    finally:
        cse_cache.clear()
        session.dispose()


def run(
    strategy: Strategy,
    *,
    data: DataInput | None = None,
    timeframe: str,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: FillModel | None = None,
) -> BacktestResult:
    """Validate, compile, and backtest an immutable ``Strategy`` on ``BacktestEngine``."""
    if not isinstance(strategy, Strategy):
        if isinstance(strategy, StrategyTemplate):
            raise InvalidExprError(
                f"run() expects a concrete Strategy instance, got StrategyTemplate "
                f"{strategy.name!r}; call {strategy.name}() or use nt.sweep({strategy.name}, ...)."
            )
        raise InvalidExprError(
            f"run() expects a Strategy instance, got {type(strategy).__name__!r}."
        )

    pre_plan = strategy.inspect(timeframe=timeframe, symbol=symbol)
    dataset = _prepare_execution_dataset(
        data,
        adapters=strategy.adapters,
        plan=pre_plan,
        timeframe=timeframe,
        required_timeframes=pre_plan.timeframes,
        referenced_symbols=pre_plan.referenced_symbols,
        base_reference_symbols=frozenset(pre_plan.reference_symbols),
        symbol=symbol,
        symbols=symbols,
        instruments=instruments,
        start=start,
        end=end,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )
    # Full context inspection with resolved instrument mapping (reused directly by compile)
    bound_plan = strategy.inspect(
        timeframe=timeframe,
        instruments=dataset.instrument_id_strs,
        symbol=symbol,
        reference_only=tuple(sorted(dataset.reference_symbols)),
    )
    return _compile_and_execute_prepared(
        strategy,
        params={},
        dataset=dataset,
        capital=capital,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        plan=bound_plan,
    )


def sweep[**P](
    template: StrategyTemplate[P],
    *,
    data: DataInput | None = None,
    timeframe: str,
    where: Callable[[SimpleNamespace], bool] | None = None,
    max_workers: int | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: FillModel | None = None,
) -> SweepResult:
    """Expand parameter grid + ``where`` in parent process and execute backtests."""
    if not isinstance(template, StrategyTemplate):
        raise InvalidExprError(
            f"sweep() requires a @strategy StrategyTemplate, got {type(template).__name__!r}."
        )
    if max_workers is not None and (
        isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1
    ):
        raise InvalidExprError(f"max_workers must be an integer >= 1 or None, got {max_workers!r}.")

    grid = template.expand_grid(where=where)
    if not grid:
        return SweepResult(template_name=template.name, results=())

    # Union all required timeframes, referenced symbols, and streams across every expanded strategy
    union_tfs: list[str] = []
    union_syms: set[str] = set()
    union_streams: set[str] = set()
    union_refs: set[str] = set()
    first_plan: StrategyPlan | None = None
    first_adapters = grid[0][1].adapters
    for _, strat in grid:
        plan = strat.inspect(timeframe=timeframe, symbol=symbol)
        if first_plan is None:
            first_plan = plan
        for tf in plan.timeframes:
            if tf not in union_tfs:
                union_tfs.append(tf)
        union_syms.update(plan.referenced_symbols)
        union_streams.update(plan.required_streams)
        union_refs.update(plan.reference_symbols)

    assert first_plan is not None
    union_plan = replace(
        first_plan,
        timeframes=tuple(union_tfs),
        referenced_symbols=frozenset(union_syms),
        required_streams=frozenset(union_streams),
    )
    dataset = _prepare_execution_dataset(
        data,
        adapters=first_adapters,
        plan=union_plan,
        timeframe=timeframe,
        required_timeframes=union_tfs,
        referenced_symbols=frozenset(union_syms),
        base_reference_symbols=frozenset(union_refs),
        symbol=symbol,
        symbols=symbols,
        instruments=instruments,
        start=start,
        end=end,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )

    ref_tuple = tuple(sorted(dataset.reference_symbols))
    indexed_items: list[_SweepIndexedItem] = []
    for orig_idx, (params, strat) in enumerate(grid):
        bound_plan = strat.inspect(
            timeframe=timeframe,
            instruments=dataset.instrument_id_strs,
            symbol=symbol,
            reference_only=ref_tuple,
        )
        indexed_items.append((orig_idx, params, strat, bound_plan))

    shared_cfg: _SweepSharedConfig = (
        dataset,
        float(capital),
        missing_bar,
        ffill_limit,
        sync_grace_ms,
        rebalance_timeout_ms,
        fill_model,
        fee_model,
        settle_funding,
        ref_tuple,
    )

    n_tasks = len(indexed_items)
    total_bars = sum(
        len(bar_s) for tf_map in dataset.bars_by_symbol_tf.values() for bar_s in tf_map.values()
    )
    if max_workers == 1 or n_tasks == 1 or (max_workers is None and total_bars * n_tasks < 25_000):
        eff_workers = 1
    else:
        cpu_cnt = os.cpu_count() or 1
        eff_workers = min(max_workers if max_workers is not None else cpu_cnt, n_tasks)

    if eff_workers <= 1:
        paired = _run_sweep_worker_chunk((shared_cfg, indexed_items))
        results = tuple(res for _, res in paired)
    else:
        # Round-robin striping balances slow/fast parameter combos evenly across workers,
        # pickling `_PreparedDataset` only once per worker chunk instead of once per combo.
        chunks: list[tuple[_SweepSharedConfig, list[_SweepIndexedItem]]] = [
            (shared_cfg, indexed_items[w::eff_workers]) for w in range(eff_workers)
        ]
        try:
            pool = _get_sweep_pool(eff_workers)
            chunk_outputs = list(pool.map(_run_sweep_worker_chunk, chunks))
        except BrokenProcessPool:
            _shutdown_sweep_pool()
            pool = _get_sweep_pool(eff_workers)
            chunk_outputs = list(pool.map(_run_sweep_worker_chunk, chunks))

        ordered: list[BacktestResult | None] = [None] * n_tasks
        for chunk_res in chunk_outputs:
            for orig_idx, res in chunk_res:
                ordered[orig_idx] = res
        results = tuple(r for r in ordered if r is not None)

    return SweepResult(template_name=template.name, results=results)


__all__ = [
    "PRESET_VENUES",
    "AssetClass",
    "BacktestResult",
    "BarArraySeries",
    "BarTimestampAlignment",
    "DataInput",
    "Fees",
    "NautilusInstrument",
    "SingleDataSource",
    "SweepResult",
    "VenueSpec",
    "build_synthetic_instrument",
    "execute_nautilus_backtest",
    "infer_price_precision",
    "make_bar_type",
    "normalize_ohlcv_frame",
    "resample_closed_bars",
    "resolve_venue_spec",
    "run",
    "series_to_nautilus_bars",
    "sweep",
]
