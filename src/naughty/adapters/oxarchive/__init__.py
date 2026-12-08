"""Pluggable 0xArchive historical, local-cache, and live-WebSocket adapter for Hyperliquid/HIP-3."""

lazy import time as time  # Exposed for test monkeypatching (naughty.adapters.oxarchive.time.sleep)

lazy from naughty.adapters.oxarchive.adapter import OxArchive
lazy from naughty.adapters.oxarchive.cache import (
    LEGACY_BOOK_SCALE,
)
lazy from naughty.adapters.oxarchive.cache import (
    _extract_date_from_name as _extract_date_from_name,
)
lazy from naughty.adapters.oxarchive.cache import (
    _load_one_session_polars as _load_one_session_polars,
)
lazy from naughty.adapters.oxarchive.cache import (
    _resolve_local_dirs as _resolve_local_dirs,
)
lazy from naughty.adapters.oxarchive.cache import (
    load_local_1m_sessions as load_local_1m_sessions,
)
lazy from naughty.adapters.oxarchive.client import (
    OXARCHIVE_BASE_URL,
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OXARCHIVE_VERSION,
    OxArchiveClient,
)
lazy from naughty.adapters.oxarchive.ws import (
    OXARCHIVE_API_KEY_ENV_NAMES,
    OXARCHIVE_WS_URL,
    LiquidationSide,
    LiquidationTick,
    OxArchiveLiveLiquidationStream,
)
lazy from naughty.adapters.oxarchive.ws import (
    _parse_liquidation_row as _parse_liquidation_row,
)
lazy from naughty.adapters.oxarchive.ws import (
    parse_liquidation_row as parse_liquidation_row,
)

__all__ = [
    "LEGACY_BOOK_SCALE",
    "OXARCHIVE_API_KEY_ENV_NAMES",
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OXARCHIVE_WS_URL",
    "LiquidationSide",
    "LiquidationTick",
    "OxArchive",
    "OxArchiveClient",
    "OxArchiveLiveLiquidationStream",
]
