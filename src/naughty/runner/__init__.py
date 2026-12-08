"""Backtest and parameter-sweep runner, venue presets, data adapters, and diagnostics."""

import sys as _sys
from types import ModuleType as _ModuleType

lazy from naughty.runner.data import (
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
lazy from naughty.runner.data import (
    _align_reference_series_asof as _align_reference_series_asof,
)
lazy from naughty.runner.data import (
    _prepare_dataset as _prepare_dataset,
)
lazy from naughty.runner.data import (
    _PreparedDataset as _PreparedDataset,
)
lazy from naughty.runner.results import BacktestResult, SweepResult
lazy from naughty.runner.session import CompiledStrategyProtocol, execute_nautilus_backtest
lazy from naughty.runner.sweep import run, shutdown_sweep_pool, sweep
lazy from naughty.runner.venues import (
    PRESET_VENUES,
    AssetClass,
    Fees,
    FeeTierMode,
    NautilusInstrument,
    TieredFeeConfig,
    TieredFeeModel,
    VenueSpec,
    build_synthetic_instrument,
    make_bar_type,
    resolve_venue_spec,
)
lazy from naughty.runner.venues import (
    _reconstruct_venue_spec as _reconstruct_venue_spec,
)
lazy from naughty.runner.venues import (
    _SpreadSlipFeeModel as _SpreadSlipFeeModel,
)


class _RunnerModule(_ModuleType):
    """Preserve lazy ``sweep`` function export when submodule ``naughty.runner.sweep`` loads."""

    def __setattr__(self, name: str, value: object) -> None:
        if name == "sweep" and isinstance(value, _ModuleType):
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _RunnerModule

__all__ = [
    "PRESET_VENUES",
    "AssetClass",
    "BacktestResult",
    "BarArraySeries",
    "BarTimestampAlignment",
    "CompiledStrategyProtocol",
    "DataInput",
    "FeeTierMode",
    "Fees",
    "NautilusInstrument",
    "QuantizedOhlcv",
    "SingleDataSource",
    "SweepResult",
    "TieredFeeConfig",
    "TieredFeeModel",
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
