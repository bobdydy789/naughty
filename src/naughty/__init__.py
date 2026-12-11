"""naughty -- Declarative, strictly causal DSL and compiler for NautilusTrader."""

import sys
from types import ModuleType
from typing import TYPE_CHECKING
lazy from importlib.metadata import PackageNotFoundError
lazy from importlib.metadata import version as _pkg_version

if TYPE_CHECKING:
    __version__: str

lazy from naughty import adapters, cs, portfolio, streams, ta, validation
lazy from naughty.adapters import (
    Binance,
    BinanceVision,
    Hyperliquid,
    OxArchive,
    ParquetTradFi,
    TradFi,
    YahooTradFi,
)
lazy from naughty.compiler import RiskLimits
lazy from naughty.expr import (
    CompilationError,
    Expr,
    InvalidExprError,
    NaughtyError,
    active_age,
    all_of,
    any_of,
    bps,
    close,
    cooldown,
    high,
    hold,
    in_session,
    listing_age,
    low,
    not_,
    open_,
    session_range,
    stale_bars,
    stream,
    value_when,
    volume,
    when,
)
lazy from naughty.live import (
    LiveResult,
    ParityReport,
    StaleFeedError,
    TradeGwSignalFeed,
    live,
    load_live_state,
    paper,
    signal_feed,
    verify_parity,
)
lazy from naughty.portfolio import (
    CausalBarRollup,
    CompositePortfolioModel,
    EwmaVolTargetAllocator,
    EwmaVolTargetConfig,
    PortfolioModel,
    SleeveSpec,
)
lazy from naughty.runner import (
    BacktestResult,
    Fees,
    FeeTierMode,
    SweepResult,
    TieredFeeConfig,
    TieredFeeModel,
    VenueSpec,
    run,
    sweep,
)
lazy from naughty.strategy import (
    Choice,
    Order,
    PriceRule,
    Range,
    Strategy,
    StrategyPlan,
    StrategyTemplate,
    Universe,
    strategy,
)
lazy from naughty.streams import (
    ask_sz,
    bid_sz,
    buy_vol,
    force_cancels,
    funding,
    l1_depth_usd,
    liq_buy_usd,
    liq_sell_usd,
    mark_px,
    oi,
    oracle_px,
    premium,
    sell_vol,
    spread,
)
lazy from naughty.ta import (
    indicator,
    masked_max,
    masked_mean,
    masked_min,
    masked_std,
    masked_sum,
    weekday_mask,
)
lazy from naughty.validation import (
    MCPTResult,
    StressResult,
    ValidationReport,
    WalkForwardResult,
    mcpt,
    permute_bars,
    stress_test,
    walk_forward,
)

_SUBMODULE_SHADOWED_EXPORTS = frozenset({"funding", "live", "strategy"})


class _NaughtyModule(ModuleType):
    """Preserve public re-exports whose names collide with submodules under PEP 810."""

    def __setattr__(self, name: str, value: object) -> None:
        if (
            name in _SUBMODULE_SHADOWED_EXPORTS
            and isinstance(value, ModuleType)
            and value.__name__ == f"naughty.{name}"
        ):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _NaughtyModule


def __getattr__(name: str) -> object:
    if name == "__version__":
        try:
            ver: str = _pkg_version("naughty")
        except PackageNotFoundError:
            ver = "0.12.0"
        globals()["__version__"] = ver
        return ver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BacktestResult",
    "Binance",
    "BinanceVision",
    "CausalBarRollup",
    "Choice",
    "CompilationError",
    "CompositePortfolioModel",
    "EwmaVolTargetAllocator",
    "EwmaVolTargetConfig",
    "Expr",
    "FeeTierMode",
    "Fees",
    "Hyperliquid",
    "InvalidExprError",
    "LiveResult",
    "MCPTResult",
    "NaughtyError",
    "Order",
    "OxArchive",
    "ParityReport",
    "ParquetTradFi",
    "PortfolioModel",
    "PriceRule",
    "Range",
    "RiskLimits",
    "SleeveSpec",
    "StaleFeedError",
    "Strategy",
    "StrategyPlan",
    "StrategyTemplate",
    "StressResult",
    "SweepResult",
    "TieredFeeConfig",
    "TieredFeeModel",
    "TradFi",
    "TradeGwSignalFeed",
    "Universe",
    "ValidationReport",
    "VenueSpec",
    "WalkForwardResult",
    "YahooTradFi",
    "__version__",
    "active_age",
    "adapters",
    "all_of",
    "any_of",
    "ask_sz",
    "bid_sz",
    "bps",
    "buy_vol",
    "close",
    "cooldown",
    "cs",
    "force_cancels",
    "funding",
    "high",
    "hold",
    "in_session",
    "indicator",
    "l1_depth_usd",
    "liq_buy_usd",
    "liq_sell_usd",
    "listing_age",
    "live",
    "load_live_state",
    "low",
    "mark_px",
    "masked_max",
    "masked_mean",
    "masked_min",
    "masked_std",
    "masked_sum",
    "mcpt",
    "not_",
    "oi",
    "open_",
    "oracle_px",
    "paper",
    "permute_bars",
    "portfolio",
    "premium",
    "run",
    "sell_vol",
    "session_range",
    "signal_feed",
    "spread",
    "stale_bars",
    "strategy",
    "stream",
    "streams",
    "stress_test",
    "sweep",
    "ta",
    "validation",
    "value_when",
    "verify_parity",
    "volume",
    "walk_forward",
    "weekday_mask",
    "when",
]
