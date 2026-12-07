"""Pluggable 0xArchive historical, local-cache, and live-WebSocket adapter for Hyperliquid/HIP-3."""

from __future__ import annotations

import time  # Exposed for test monkeypatching compatibility (naughty.adapters.oxarchive.time.sleep)

from naughty.adapters.oxarchive.adapter import OxArchive
from naughty.adapters.oxarchive.cache import (
    LEGACY_BOOK_SCALE,
    _extract_date_from_name,
    _load_one_session_polars,
    _resolve_local_dirs,
    load_local_1m_sessions,
)
from naughty.adapters.oxarchive.client import (
    OXARCHIVE_BASE_URL,
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OXARCHIVE_VERSION,
    OxArchiveClient,
)
from naughty.adapters.oxarchive.ws import (
    OXARCHIVE_API_KEY_ENV_NAMES,
    OXARCHIVE_WS_URL,
    LiquidationSide,
    LiquidationTick,
    OxArchiveLiveLiquidationStream,
    _parse_liquidation_row,
    parse_liquidation_row,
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

# Keep module-level references visible for backward-compatible attribute access.
_COMPAT_EXPORTS = (
    time,
    _extract_date_from_name,
    _load_one_session_polars,
    _parse_liquidation_row,
    _resolve_local_dirs,
    load_local_1m_sessions,
    parse_liquidation_row,
)
