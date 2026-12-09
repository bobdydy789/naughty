"""Pluggable 0xArchive historical, local-cache, and live-WebSocket adapter for Hyperliquid/HIP-3."""

lazy import time as time  # Exposed for test monkeypatching (naughty.adapters.oxarchive.time.sleep)

lazy from naughty.adapters.oxarchive.adapter import OxArchive
lazy from naughty.adapters.oxarchive.books import (
    BOOK_MAX_STALE_MS,
    LiqBookLevel,
    LiqBookSnapshot,
    TriggerBookLevel,
    TriggerBookSnapshot,
    align_books_causal,
    compute_downstream_fuel,
    compute_trigger_skew,
    parse_liq_book_snapshot,
    parse_trigger_book_snapshot,
)
lazy from naughty.adapters.oxarchive.cache import (
    CONSOLIDATED_1H_BARS_FILE,
    CONSOLIDATED_FUNDING_FILE,
    CONSOLIDATED_OI_IMPACT_FILE,
    LEGACY_BOOK_SCALE,
    atomic_write_parquet,
    discover_consolidated_1h_symbols,
    has_consolidated_1h_cache,
    load_consolidated_1h_cache,
)
lazy from naughty.adapters.oxarchive.client import (
    OXARCHIVE_ALL_STREAMS,
    OXARCHIVE_BASE_URL,
    OXARCHIVE_EXTENDED_STREAMS,
    OXARCHIVE_LIVE_POLL_STREAMS,
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OXARCHIVE_VERSION,
    OxArchiveClient,
    can_use_1h_fast_path,
    compute_impact_spread_bps,
)
lazy from naughty.adapters.oxarchive.ws import (
    OXARCHIVE_API_KEY_ENV_NAMES,
    OXARCHIVE_WS_URL,
    LiquidationSide,
    LiquidationTick,
    OxArchiveLiveLiquidationStream,
)

__all__ = [
    "BOOK_MAX_STALE_MS",
    "CONSOLIDATED_1H_BARS_FILE",
    "CONSOLIDATED_FUNDING_FILE",
    "CONSOLIDATED_OI_IMPACT_FILE",
    "LEGACY_BOOK_SCALE",
    "OXARCHIVE_ALL_STREAMS",
    "OXARCHIVE_API_KEY_ENV_NAMES",
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_EXTENDED_STREAMS",
    "OXARCHIVE_LIVE_POLL_STREAMS",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OXARCHIVE_WS_URL",
    "LiqBookLevel",
    "LiqBookSnapshot",
    "LiquidationSide",
    "LiquidationTick",
    "OxArchive",
    "OxArchiveClient",
    "OxArchiveLiveLiquidationStream",
    "TriggerBookLevel",
    "TriggerBookSnapshot",
    "align_books_causal",
    "atomic_write_parquet",
    "can_use_1h_fast_path",
    "compute_downstream_fuel",
    "compute_impact_spread_bps",
    "compute_trigger_skew",
    "discover_consolidated_1h_symbols",
    "has_consolidated_1h_cache",
    "load_consolidated_1h_cache",
    "parse_liq_book_snapshot",
    "parse_trigger_book_snapshot",
]
