"""Binance Vision historical data adapter and NautilusTrader Binance config helpers."""

from __future__ import annotations

from naughty.adapters.binance.adapter import (
    BINANCE_FEE_PRESETS,
    BINANCE_PERP_STREAMS,
    BINANCE_VISION_BASE_URL,
    BINANCE_VISION_LISTING_URL,
    BINANCE_VISION_TIMEFRAMES,
    Binance,
    BinanceClientConfigs,
    BinanceEnvironmentLiteral,
    BinanceMarket,
    BinanceMarketLiteral,
    BinanceVision,
    build_binance_fee_presets,
    build_nautilus_binance_configs,
    canonical_binance_symbol,
    resolve_binance_instrument_id,
)
from naughty.adapters.binance.parsers import (
    align_binance_funding,
    parse_binance_funding_csv,
    parse_binance_klines_csv,
    parse_s3_listing_xml,
    resample_binance_bars,
    snap_funding_ts_ms,
)

__all__ = [
    "BINANCE_FEE_PRESETS",
    "BINANCE_PERP_STREAMS",
    "BINANCE_VISION_BASE_URL",
    "BINANCE_VISION_LISTING_URL",
    "BINANCE_VISION_TIMEFRAMES",
    "Binance",
    "BinanceClientConfigs",
    "BinanceEnvironmentLiteral",
    "BinanceMarket",
    "BinanceMarketLiteral",
    "BinanceVision",
    "align_binance_funding",
    "build_binance_fee_presets",
    "build_nautilus_binance_configs",
    "canonical_binance_symbol",
    "parse_binance_funding_csv",
    "parse_binance_klines_csv",
    "parse_s3_listing_xml",
    "resample_binance_bars",
    "resolve_binance_instrument_id",
    "snap_funding_ts_ms",
]
