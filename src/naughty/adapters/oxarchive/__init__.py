"""Pluggable 0xArchive historical & warmup adapter for Hyperliquid / HIP-3 microstructure data.

Design invariants:
- Capability-driven by ``StrategyPlan``: only loads/fetches the ``required_streams``
  (``oi``, ``premium``, ``funding``, ``oracle_px``, ``mark_px``, ``spread``, ``buy_vol``,
  ``sell_vol``, ``bid_sz``, ``ask_sz``, ``l1_depth_usd``, ``liq_buy_usd``, ``liq_sell_usd``,
  ``force_cancels``)
  and ``min_resolution`` (``"bar"`` -> fast enriched Polars frames; ``"tick"`` -> Nautilus
  ``QuoteTick`` + ``TradeTick`` streams).
- Strictly causal:
  * L1 orderbook alignment enforces ``snap_ts_ms <= bar_close_ms``.
  * Trades filter ``crossed is True`` and deduplicate strictly on ``(trade_id, order_id)``.
  * Raw ``/openinterest`` and ``/funding`` snapshot endpoints are queried WITHOUT ``?interval=``
    to preserve sub-minute causal alignment; when L1 book sizes and aggressive taker split are
    not requested, ``fetch_enriched_window`` auto-selects server-side ``?interval=1m`` endpoints
    (``/candles``, ``/liquidations/{sym}/volume``, ``/orders/{sym}/flow``) over ``[start, end)``.
- Safe secret handling: lazy-reads ``0XA_API_KEY`` / ``OXA_API_KEY`` / ``OXARCHIVE_API_KEY``
  from env or ``~/.env`` only when HTTP requests are executed; redacted ``__repr__``.
"""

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
