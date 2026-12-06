"""Pluggable data, venue, and execution adapters for naughty."""

from __future__ import annotations

from naughty.adapters.base import (
    AdapterCapabilities,
    AdapterDataBundle,
    AdapterProtocol,
    AuxStreamUpdate,
    BaseAdapter,
    ResolutionLiteral,
    TokenBucket,
    load_env_secret,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
)
from naughty.adapters.hyperliquid import (
    HYPERLIQUID_LIVE_STREAMS,
    Hyperliquid,
    build_hl_fee_presets,
    canonical_hl_coin,
    discover_hl_universe,
    fetch_hl_listing_timestamps_ms,
    resolve_hl_instrument_id,
)
from naughty.adapters.oxarchive import (
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OXARCHIVE_WS_URL,
    LiquidationTick,
    OxArchive,
    OxArchiveClient,
    OxArchiveLiveLiquidationStream,
)
from naughty.adapters.tradfi import (
    ParquetTradFi,
    TradFi,
    YahooTradFi,
)

__all__ = [
    "HYPERLIQUID_LIVE_STREAMS",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_WS_URL",
    "AdapterCapabilities",
    "AdapterDataBundle",
    "AdapterProtocol",
    "AuxStreamUpdate",
    "BaseAdapter",
    "Hyperliquid",
    "LiquidationTick",
    "OxArchive",
    "OxArchiveClient",
    "OxArchiveLiveLiquidationStream",
    "ParquetTradFi",
    "ResolutionLiteral",
    "TokenBucket",
    "TradFi",
    "YahooTradFi",
    "build_hl_fee_presets",
    "canonical_hl_coin",
    "discover_hl_universe",
    "fetch_hl_listing_timestamps_ms",
    "load_env_secret",
    "resample_enriched_bars",
    "resolve_hl_instrument_id",
    "synthesize_ticks_from_bars",
]
