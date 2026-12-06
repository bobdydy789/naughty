"""Backtest and parameter-sweep runner, venue presets, data adapters, and diagnostics."""

from __future__ import annotations

from naughty.runner.data import (
    BarArraySeries,
    BarTimestampAlignment,
    DataInput,
    QuantizedOhlcv,
    SingleDataSource,
    infer_price_precision,
    normalize_ohlcv_frame,
    resample_closed_bars,
    series_to_nautilus_bars,
)
from naughty.runner.data import (
    _align_reference_series_asof as _align_reference_series_asof,
)
from naughty.runner.data import (
    _prepare_dataset as _prepare_dataset,
)
from naughty.runner.data import (
    _PreparedDataset as _PreparedDataset,
)
from naughty.runner.results import BacktestResult, SweepResult
from naughty.runner.session import CompiledStrategyProtocol, execute_nautilus_backtest
from naughty.runner.sweep import run, shutdown_sweep_pool, sweep
from naughty.runner.venues import (
    PRESET_VENUES,
    AssetClass,
    Fees,
    NautilusInstrument,
    VenueSpec,
    build_synthetic_instrument,
    make_bar_type,
    resolve_venue_spec,
)
from naughty.runner.venues import (
    _reconstruct_venue_spec as _reconstruct_venue_spec,
)
from naughty.runner.venues import (
    _SpreadSlipFeeModel as _SpreadSlipFeeModel,
)

__all__ = [
    "PRESET_VENUES",
    "AssetClass",
    "BacktestResult",
    "BarArraySeries",
    "BarTimestampAlignment",
    "CompiledStrategyProtocol",
    "DataInput",
    "Fees",
    "NautilusInstrument",
    "QuantizedOhlcv",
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
    "shutdown_sweep_pool",
    "sweep",
]
