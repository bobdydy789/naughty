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
    resolve_hl_instrument_id,
)
from naughty.adapters.oxarchive import (
    OXARCHIVE_STREAMS,
    OxArchive,
    OxArchiveClient,
)
from naughty.adapters.tradfi import (
    ParquetTradFi,
    TradFi,
    YahooTradFi,
)

__all__ = [
    "HYPERLIQUID_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "AdapterCapabilities",
    "AdapterDataBundle",
    "AdapterProtocol",
    "AuxStreamUpdate",
    "BaseAdapter",
    "Hyperliquid",
    "OxArchive",
    "OxArchiveClient",
    "ParquetTradFi",
    "ResolutionLiteral",
    "TokenBucket",
    "TradFi",
    "YahooTradFi",
    "build_hl_fee_presets",
    "canonical_hl_coin",
    "load_env_secret",
    "resample_enriched_bars",
    "resolve_hl_instrument_id",
    "synthesize_ticks_from_bars",
]
