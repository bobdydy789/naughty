"""Capability-driven 0xArchive historical & live-warmup adapter facade."""

import contextlib
import logging
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
lazy from collections.abc import Callable, Mapping, Sequence

import polars as pl
from nautilus_trader.model import InstrumentId, QuoteTick, TradeTick
lazy import httpx

from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    NY_TZ,
    BaseAdapter,
    LiquidationTick,
    coerce_date,
    is_tradfi_reference_symbol,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
    timeframe_to_ns,
)
from naughty.adapters.hyperliquid import canonical_hl_coin, resolve_hl_instrument_id
from naughty.adapters.oxarchive.books import (
    BOOK_MAX_STALE_MS,
    compute_downstream_fuel,
    compute_trigger_skew,
    parse_liq_book_snapshot,
    parse_trigger_book_snapshot,
)
from naughty.adapters.oxarchive.cache import (
    discover_consolidated_1h_symbols,
    has_consolidated_1h_cache,
    load_consolidated_1h_cache,
    load_local_1m_sessions,
    plan_symbol_cache_fetch,
    read_symbol_bar_cache,
    read_symbol_bar_cache_with_coverage,
    write_symbol_bar_cache,
)
from naughty.adapters.oxarchive.client import (
    _BAR_15M_MS,
    _HOUR_MS,
    _HOUR_NS,
    _LIQ_24H_STREAMS,
    _MAJ_LIQ_15M_STREAMS,
    _OI_EXT_STREAMS,
    _ORDER_FLOW_ALL_STREAMS,
    _ORDER_FLOW_EXT_STREAMS,
    _ORDER_FLOW_KEY_MAP,
    _POS_STREAMS,
    _S2_FUEL_STREAMS,
    _S3_SKEW_STREAMS,
    OXARCHIVE_ALL_STREAMS,
    OXARCHIVE_LIVE_POLL_STREAMS,
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OxArchiveClient,
    _first_present,
    _parse_liq_vol_pair,
    _row_ts_ms,
    _safe_nonneg_float,
    can_use_1h_fast_path,
    compute_impact_spread_bps,
    parse_oi_current_scalars,
    parse_position_summary_scalars,
    parse_vwap_breadth_scalar,
)
from naughty.adapters.oxarchive.ws import OxArchiveLiveLiquidationStream
from naughty.streams import AdapterCapabilities, AdapterDataBundle
lazy from naughty.strategy import StrategyPlan

logger = logging.getLogger("naughty.adapters.oxarchive")


def _backtest_day_bounds_ms(
    start: str,
    end: str,
    *,
    symbol: str,
    legacy_nq_dir: Path | None,
) -> tuple[int, int]:
    """Compute half-open ``[t0_ms, t1_ms)`` UTC ms bounds for inclusive ``[start, end]`` days.

    Preserves ``America/New_York`` day bounds strictly for HIP-3 (``":" in symbol``) or legacy
    NQ sessions (``legacy_nq_dir is not None``); uses UTC day bounds for 24/7 crypto perps.
    """
    d0 = coerce_date(start)
    d1 = coerce_date(end)
    tz = NY_TZ if (":" in symbol or legacy_nq_dir is not None) else UTC
    t0_ms = int(datetime(d0.year, d0.month, d0.day, tzinfo=tz).astimezone(UTC).timestamp() * 1000)
    t1_ms = int(
        (datetime(d1.year, d1.month, d1.day, tzinfo=tz) + timedelta(days=1))
        .astimezone(UTC)
        .timestamp()
        * 1000
    )
    return t0_ms, t1_ms


def _required_cache_cols(required_streams: frozenset[str]) -> set[str]:
    cols = set(required_streams)
    if "liq_buy_usd" in cols or "liq_sell_usd" in cols:
        cols.update(("liq_buy_usd", "liq_sell_usd"))
    return cols


class OxArchive(BaseAdapter):
    """Capability-driven 0xArchive historical & live-warmup adapter.

    Inspects ``StrategyPlan.required_streams`` and ``StrategyPlan.min_resolution`` to load
    ONLY what the strategy actually uses:
    - ``min_resolution == "bar"``: fast enriched 1m/Nm Polars DataFrames (with strict
      ``snap_ts_ms <= bar_close_ms`` alignment and ``crossed=True`` ``(trade_id, order_id)`` dedup).
    - ``min_resolution == "tick"``: also supplies Nautilus ``QuoteTick`` + ``TradeTick``
      streams into ``BacktestEngine`` for realistic resting limit / ``post_only`` fills.

    Args:
        api_key: Optional 0xArchive API key (lazy-read from ``0XA_API_KEY`` / ``OXA_API_KEY`` /
            ``OXARCHIVE_API_KEY`` env or ``~/.env`` only when HTTP fetching is needed).
        cache_dir: Optional local cache directory (``bars_1m/`` + ``deriv/``, per-symbol subdirs,
            or legacy layout).
        legacy_nq_dir: Optional path to legacy NQ/XYZ100 data directory (auto-discovers
            ``bars_hl_weeknight_full2026/`` + ``hl_xyz100_deriv_full2026/`` and rescales
            legacy ``bid_sz``/``ask_sz`` by ``1/1000`` back to native unscaled coins).
        bars_dir: Optional explicit 1m bars parquet directory.
        deriv_dir: Optional explicit derivatives parquet directory.
        symbols: Optional explicit symbol allowlist (defaults to ``{"xyz:XYZ100"}`` when
            pointed at a single-symbol legacy directory, or any symbol when using API/cache).
        max_rps: Rate limit cap (always clamped to ``<= 42.0 req/s``).
        env_file: Optional ``.env`` path for API key discovery.
        transport: Optional ``httpx.BaseTransport`` for dependency injection / testing.
        max_symbols_per_ws: Max symbols subscribed per live WebSocket connection.
        ws_connect: Optional WebSocket connect factory for testing.
        retries: Bounded HTTP retry count for ``OxArchiveClient`` (default ``5``).
        sleeper: Optional sleep callable for retry backoff (useful in tests).
        poll_interval_secs: Live REST aux polling cadence in seconds (default ``60.0``).
    """

    _name = "oxarchive"

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        legacy_nq_dir: str | Path | None = None,
        *,
        bars_dir: str | Path | None = None,
        deriv_dir: str | Path | None = None,
        symbols: Sequence[str] | None = None,
        max_rps: float = MAX_ALLOWED_RPS,
        env_file: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
        max_symbols_per_ws: int = 10,
        ws_connect: Callable[..., Any] | None = None,
        retries: int = 5,
        sleeper: Callable[[float], None] | None = None,
        poll_interval_secs: float = 60.0,
    ) -> None:
        if (
            isinstance(poll_interval_secs, bool)
            or not math.isfinite(float(poll_interval_secs))
            or float(poll_interval_secs) <= 0.0
        ):
            raise ValueError(
                f"poll_interval_secs must be a positive finite float, got {poll_interval_secs!r}"
            )
        self._api_key = api_key
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._legacy_nq_dir = Path(legacy_nq_dir) if legacy_nq_dir is not None else None
        self._bars_dir = Path(bars_dir) if bars_dir is not None else None
        self._deriv_dir = Path(deriv_dir) if deriv_dir is not None else None
        self._max_rps = min(float(max_rps), MAX_ALLOWED_RPS)
        self._env_file = Path(env_file) if env_file is not None else None
        self._transport = transport
        self._max_symbols_per_ws = max(1, int(max_symbols_per_ws))
        self._ws_connect = ws_connect
        self._retries = max(1, int(retries))
        self._sleeper = sleeper
        self._poll_interval_secs = float(poll_interval_secs)

        if symbols is not None:
            self._symbols: frozenset[str] | None = frozenset(symbols)
        elif self._legacy_nq_dir is not None or self._bars_dir is not None:
            # Local single-instrument cache defaults to xyz:XYZ100 so TradFi reference symbols
            # (like ^VIX, ^VXN, NQ=F, QQQ) route cleanly to ParquetTradFi / YahooTradFi!
            self._symbols = frozenset({"xyz:XYZ100"})
        else:
            self._symbols = None

    def __repr__(self) -> str:
        # NEVER expose API key in repr!
        key_state = "configured" if self._api_key is not None and self._api_key else "env-lazy"
        return (
            f"OxArchive(api_key=<{key_state}>, cache_dir={str(self._cache_dir)!r}, "
            f"legacy_nq_dir={str(self._legacy_nq_dir)!r}, max_rps={self._max_rps:.1f})"
        )

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=True,
            provides_streams=OXARCHIVE_ALL_STREAMS,
            resolutions=frozenset({"bar", "tick"}),
            supports_execution=False,
            supports_live=True,
            tradeable=True,
            symbols=self._symbols,
        )

    def live_streams(self) -> frozenset[str]:
        """Return auxiliary streams supported by 0xArchive's live WebSocket feed."""
        return OXARCHIVE_LIVE_STREAMS

    def live_poll_streams(self) -> frozenset[str]:
        """Return auxiliary streams supported by 0xArchive's REST live aux poller."""
        return OXARCHIVE_LIVE_POLL_STREAMS

    def live_poll_interval_secs(self, required_streams: frozenset[str]) -> float:
        """Return REST aux polling cadence in seconds for ``LiveAuxPollerProtocol``."""
        del required_streams
        return self._poll_interval_secs

    def _redact_error(self, exc: Exception, *, secret: str | None = None) -> str:
        msg = str(exc)
        for token in (self._api_key, secret):
            if token:
                msg = msg.replace(token, "<redacted>")
        return msg

    def poll_live_aux(
        self,
        symbols: Sequence[str],
        required_streams: frozenset[str],
        *,
        now_ms: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Poll ONLY the 0xArchive REST endpoints required by ``required_streams`` for ``symbols``.

        Implements ``LiveAuxPollerProtocol`` with strict per-symbol / per-endpoint error
        isolation and zero credential exposure.
        """
        active = required_streams & OXARCHIVE_LIVE_POLL_STREAMS
        if not active or not symbols:
            return {}
        unique_syms = tuple(
            dict.fromkeys(s for raw in symbols if self.can_provide_symbol(s := str(raw)))
        )
        if not unique_syms:
            return {}

        out: dict[str, dict[str, float]] = {sym: {} for sym in unique_syms}
        if "venue_is_hip3" in active:
            for sym in unique_syms:
                out[sym]["venue_is_hip3"] = 1.0 if ":" in sym else 0.0

        need_pos = bool(active & _POS_STREAMS)
        need_oi = bool(active & _OI_EXT_STREAMS)
        need_liq_24h = bool(active & _LIQ_24H_STREAMS)
        need_liq_15m = bool(active & _MAJ_LIQ_15M_STREAMS)
        need_flow = bool(active & _ORDER_FLOW_ALL_STREAMS)
        need_liq_book = bool(active & _S2_FUEL_STREAMS)
        need_trig_book = bool(active & (_S2_FUEL_STREAMS | _S3_SKEW_STREAMS))
        need_breadth = "vwap_breadth_pct" in active

        if not any(
            (
                need_pos,
                need_oi,
                need_liq_24h,
                need_liq_15m,
                need_flow,
                need_liq_book,
                need_trig_book,
                need_breadth,
            )
        ):
            return {sym: vals for sym, vals in out.items() if vals}

        ts_now = int(now_ms) if now_ms is not None else int(datetime.now(tz=UTC).timestamp() * 1000)
        aligned_15m_ms = (ts_now // _BAR_15M_MS) * _BAR_15M_MS
        last_closed_15m_open = aligned_15m_ms - _BAR_15M_MS
        liq_end_open = (aligned_15m_ms // _HOUR_MS - 1) * _HOUR_MS
        liq_start_open = liq_end_open - 23 * _HOUR_MS

        use_15m_flow = bool(active & _ORDER_FLOW_EXT_STREAMS)
        flow_interval = "15m" if use_15m_flow else "1m"
        flow_bucket_ms = _BAR_15M_MS if use_15m_flow else 60_000
        flow_last_open = ((ts_now // flow_bucket_ms) - 1) * flow_bucket_ms

        try:
            client = self._build_client()
        except Exception as exc:
            logger.warning(
                "OxArchive.poll_live_aux client init failed (%s)", self._redact_error(exc)
            )
            return {sym: vals for sym, vals in out.items() if vals}

        def _safe[T](label: str, sym: str, fn: Callable[[], T]) -> T | None:
            try:
                return fn()
            except Exception as exc:
                logger.warning(
                    "OxArchive.poll_live_aux %s failed for %s (%s)",
                    label,
                    sym,
                    self._redact_error(exc, secret=client._api_key),
                )
                return None

        with client:
            if need_breadth:
                raw_breadth = _safe(
                    "vwap_breadth", "HYPERLIQUID", client.fetch_vwap_breadth_current
                )
                b_val = parse_vwap_breadth_scalar(raw_breadth, now_ms=ts_now)
                if b_val is not None:
                    for sym in unique_syms:
                        out[sym]["vwap_breadth_pct"] = b_val

            for sym in unique_syms:
                sym_out = out[sym]
                oi_scalars: dict[str, float] = {}
                if need_oi:
                    raw_oi = _safe(
                        "openinterest_current",
                        sym,
                        lambda s=sym: client.fetch_open_interest_current(s),
                    )
                    oi_scalars = parse_oi_current_scalars(raw_oi)
                    for k, v in oi_scalars.items():
                        if k in required_streams and math.isfinite(v):
                            sym_out[k] = v
                    if "impact_spread_bps" in active:
                        sp_bps = compute_impact_spread_bps(
                            oi_scalars.get("impact_bid", math.nan),
                            oi_scalars.get("impact_ask", math.nan),
                            mid_px=oi_scalars.get("mid_px", math.nan),
                            mark_px=oi_scalars.get("mark_px", math.nan),
                        )
                        if math.isfinite(sp_bps):
                            sym_out["impact_spread_bps"] = sp_bps

                if need_pos:
                    raw_pos = _safe(
                        "positions_summary",
                        sym,
                        lambda s=sym: client.fetch_positions_summary(s),
                    )
                    pos_scalars = parse_position_summary_scalars(raw_pos, now_ms=ts_now)
                    if pos_scalars is not None:
                        for k, v in pos_scalars.items():
                            if k in active and math.isfinite(v):
                                sym_out[k] = v

                if need_liq_24h:
                    raw_l24 = _safe(
                        "liq_24h",
                        sym,
                        lambda s=sym: client.fetch_liquidation_volume(
                            s,
                            liq_start_open,
                            liq_end_open + _HOUR_MS,
                            interval="1h",
                            limit=30,
                        ),
                    )
                    if raw_l24 is not None:
                        by_hr: dict[int, tuple[float, float]] = {}
                        for row in raw_l24:
                            tms = _row_ts_ms(row)
                            if (
                                tms is not None
                                and liq_start_open
                                <= (hr_open := (tms // _HOUR_MS) * _HOUR_MS)
                                <= liq_end_open
                            ):
                                by_hr[hr_open] = _parse_liq_vol_pair(row)
                        if "liq_long_24h_usd" in active:
                            sym_out["liq_long_24h_usd"] = sum(v[0] for v in by_hr.values())
                        if "liq_short_24h_usd" in active:
                            sym_out["liq_short_24h_usd"] = sum(v[1] for v in by_hr.values())

                if need_liq_15m:
                    raw_l15 = _safe(
                        "liq_15m",
                        sym,
                        lambda s=sym: client.fetch_liquidation_volume(
                            s,
                            last_closed_15m_open,
                            last_closed_15m_open + _BAR_15M_MS,
                            interval="15m",
                            limit=5,
                        ),
                    )
                    if raw_l15 is not None:
                        matched_l, matched_s = 0.0, 0.0
                        for row in raw_l15:
                            tms = _row_ts_ms(row)
                            if (
                                tms is not None
                                and (tms // _BAR_15M_MS) * _BAR_15M_MS == last_closed_15m_open
                            ):
                                matched_l, matched_s = _parse_liq_vol_pair(row)
                        if "maj_liq_long_15m_usd" in active:
                            sym_out["maj_liq_long_15m_usd"] = matched_l
                        if "maj_liq_short_15m_usd" in active:
                            sym_out["maj_liq_short_15m_usd"] = matched_s

                if need_flow:
                    raw_flow = _safe(
                        "order_flow",
                        sym,
                        lambda s=sym: client.fetch_order_flow(
                            s,
                            flow_last_open,
                            flow_last_open + flow_bucket_ms,
                            interval=flow_interval,
                            limit=5,
                        ),
                    )
                    if raw_flow is not None:
                        matched_row: dict[str, Any] | None = None
                        for row in raw_flow:
                            tms = _row_ts_ms(row)
                            if (
                                tms is not None
                                and (tms // flow_bucket_ms) * flow_bucket_ms == flow_last_open
                            ):
                                matched_row = row
                        if matched_row is not None:
                            for name, keys in _ORDER_FLOW_KEY_MAP:
                                if (
                                    name in active
                                    and (raw_val := _first_present(matched_row, *keys)) is not None
                                ):
                                    sym_out[name] = _safe_nonneg_float(raw_val)

                liq_snap = None
                if need_liq_book:
                    raw_lb = _safe(
                        "liq_levels",
                        sym,
                        lambda s=sym: client.fetch_liquidation_levels(s, range_pct=6, buckets=24),
                    )
                    liq_snap = parse_liq_book_snapshot(
                        raw_lb, now_ms=ts_now, max_stale_ms=BOOK_MAX_STALE_MS
                    )

                trig_snap = None
                if need_trig_book:
                    t_range = 6 if need_liq_book else 2
                    t_buckets = 24 if need_liq_book else 20
                    raw_tb = _safe(
                        "trigger_levels",
                        sym,
                        lambda s=sym, rp=t_range, bk=t_buckets: client.fetch_trigger_levels(
                            s, range_pct=rp, buckets=bk
                        ),
                    )
                    trig_snap = parse_trigger_book_snapshot(
                        raw_tb, now_ms=ts_now, max_stale_ms=BOOK_MAX_STALE_MS
                    )
                    if "s3_trigger_skew_2pct" in active and trig_snap is not None:
                        sym_out["s3_trigger_skew_2pct"] = compute_trigger_skew(trig_snap)

                if need_liq_book and (liq_snap is not None or trig_snap is not None):
                    ref_px = oi_scalars.get("mark_px") or oi_scalars.get("mid_px") or 0.0
                    if ref_px <= 0.0 and trig_snap is not None and trig_snap.mid_price > 0.0:
                        ref_px = trig_snap.mid_price
                    if ref_px <= 0.0 and liq_snap is not None and liq_snap.mid_price > 0.0:
                        ref_px = liq_snap.mid_price
                    if ref_px <= 0.0 and not need_oi:
                        raw_ref_oi = _safe(
                            "openinterest_ref_px",
                            sym,
                            lambda s=sym: client.fetch_open_interest_current(s),
                        )
                        ref_oi = parse_oi_current_scalars(raw_ref_oi)
                        ref_px = ref_oi.get("mark_px") or ref_oi.get("mid_px") or 0.0
                    if math.isfinite(ref_px) and ref_px > 0.0:
                        if "s2_fuel_up_usd" in active:
                            sym_out["s2_fuel_up_usd"] = compute_downstream_fuel(
                                liq_snap, trig_snap, 1, ref_px
                            )
                        if "s2_fuel_dn_usd" in active:
                            sym_out["s2_fuel_dn_usd"] = compute_downstream_fuel(
                                liq_snap, trig_snap, -1, ref_px
                            )

        return {
            sym: clean
            for sym, vals in out.items()
            if (clean := {k: float(v) for k, v in vals.items() if math.isfinite(v)})
        }

    def build_liquidation_stream(
        self,
        symbols: Sequence[str],
        *,
        max_symbols_per_ws: int | None = None,
        on_tick: Callable[[LiquidationTick], None] | None = None,
        on_status: Callable[[str, dict[str, Any]], None] | None = None,
        ws_connect: Callable[..., Any] | None = None,
    ) -> OxArchiveLiveLiquidationStream:
        """Construct a thread-safe ``OxArchiveLiveLiquidationStream`` for live/paper sessions."""
        return OxArchiveLiveLiquidationStream(
            symbols,
            api_key=self._api_key,
            max_symbols_per_ws=(
                int(max_symbols_per_ws)
                if max_symbols_per_ws is not None
                else self._max_symbols_per_ws
            ),
            on_tick=on_tick,
            on_status=on_status,
            env_file=self._env_file,
            ws_connect=ws_connect if ws_connect is not None else self._ws_connect,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        if is_tradfi_reference_symbol(symbol):
            return False
        if self._symbols is not None:
            return symbol in self._symbols
        return True

    def _build_client(self) -> OxArchiveClient:
        return OxArchiveClient(
            api_key=self._api_key,
            max_rps=self._max_rps,
            retries=self._retries,
            env_file=self._env_file,
            transport=self._transport,
            sleeper=self._sleeper,
        )

    def _load_local_1m(
        self,
        *,
        required_streams: frozenset[str],
        symbol: str | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> pl.DataFrame | None:
        return load_local_1m_sessions(
            cache_dir=self._cache_dir,
            legacy_nq_dir=self._legacy_nq_dir,
            bars_dir=self._bars_dir,
            deriv_dir=self._deriv_dir,
            required_streams=required_streams,
            symbol=symbol,
            start=start,
            end=end,
        )

    def _read_valid_bar_cache(
        self,
        symbol: str,
        *,
        interval: Literal["1m", "1h"],
        required_streams: frozenset[str],
    ) -> pl.DataFrame | None:
        cached = read_symbol_bar_cache(self._cache_dir, symbol, interval=interval)
        if (
            cached is not None
            and not cached.is_empty()
            and _required_cache_cols(required_streams).issubset(set(cached.columns))
        ):
            return cached
        return None

    def _load_local_warmup(
        self,
        symbol: str,
        *,
        lookback_minutes: int,
        timeframe: str,
        required_streams: frozenset[str],
        use_1h_fast: bool = False,
        consolidated_fallback: dict[str, pl.DataFrame] | None = None,
    ) -> pl.DataFrame | None:
        if use_1h_fast:
            lookback_hours = max(1, math.ceil(lookback_minutes / 60))
            if consolidated_fallback is not None and symbol in consolidated_fallback:
                c_df = consolidated_fallback[symbol]
                if not c_df.is_empty():
                    return resample_enriched_bars(
                        c_df.tail(lookback_hours), timeframe, source_timeframe="1h"
                    )
            elif has_consolidated_1h_cache(self._cache_dir):
                cons = load_consolidated_1h_cache(
                    self._cache_dir,
                    symbols=[symbol],
                    required_streams=required_streams,
                    trailing_hours=lookback_hours,
                )
                if symbol in cons and not cons[symbol].is_empty():
                    return resample_enriched_bars(
                        cons[symbol].tail(lookback_hours), timeframe, source_timeframe="1h"
                    )
            if (
                cached_1h := self._read_valid_bar_cache(
                    symbol, interval="1h", required_streams=required_streams
                )
            ) is not None:
                return resample_enriched_bars(
                    cached_1h.tail(lookback_hours), timeframe, source_timeframe="1h"
                )
        elif (
            cached_1m := self._read_valid_bar_cache(
                symbol, interval="1m", required_streams=required_streams
            )
        ) is not None:
            return resample_enriched_bars(cached_1m.tail(lookback_minutes), timeframe)

        local = self._load_local_1m(symbol=symbol, required_streams=required_streams)
        if local is not None and not local.is_empty():
            return resample_enriched_bars(local.tail(lookback_minutes), timeframe)
        return None

    def _window_cache_plan(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        interval: Literal["1m", "1h"],
        required_streams: frozenset[str],
    ) -> tuple[pl.DataFrame | None, tuple[int, int] | None, int, int]:
        """Inspect persistent per-symbol cache and plan any missing REST window.

        Returns ``(cached_df, fetch_range, req_lo_ns, req_hi_ns)``. When ``fetch_range is None``
        and ``cached_df is not None``, the request is a 100% local cache hit requiring zero HTTP.
        """
        bar_ms = _HOUR_MS if interval == "1h" else 60_000
        lo_ms, hi_ms = int(start_ms), int(end_ms)
        if hi_ms <= lo_ms:
            return None, None, 0, -1
        start_aligned = (lo_ms // bar_ms) * bar_ms
        raw_bars = (hi_ms - start_aligned) // bar_ms
        if interval == "1h" and raw_bars <= 0:
            return None, None, 0, -1
        n_bars = max(1, raw_bars)
        end_aligned = start_aligned + n_bars * bar_ms
        req_lo_ns = (start_aligned + bar_ms) * 1_000_000
        req_hi_ns = end_aligned * 1_000_000

        cached, coverage = read_symbol_bar_cache_with_coverage(
            self._cache_dir, symbol, interval=interval
        )
        need_cols = _required_cache_cols(required_streams)
        fetch_range = plan_symbol_cache_fetch(
            cached,
            coverage,
            req_lo_ns=req_lo_ns,
            req_hi_ns=req_hi_ns,
            bar_ms=bar_ms,
            required_cols=need_cols,
        )
        if fetch_range is None and cached is not None:
            return (
                cached.filter(
                    (pl.col("ts_event") >= req_lo_ns) & (pl.col("ts_event") <= req_hi_ns)
                ),
                None,
                req_lo_ns,
                req_hi_ns,
            )
        return cached, fetch_range, req_lo_ns, req_hi_ns

    def _fetch_and_persist_window(
        self,
        client: OxArchiveClient,
        symbol: str,
        fetch_range: tuple[int, int],
        *,
        interval: Literal["1m", "1h"],
        required_streams: frozenset[str],
        req_lo_ns: int,
        req_hi_ns: int,
        cached_df: pl.DataFrame | None = None,
        breadth_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> pl.DataFrame:
        fresh = client.fetch_enriched_window(
            symbol,
            fetch_range[0],
            fetch_range[1],
            required_streams=required_streams,
            breadth_rows=breadth_rows,
            interval=interval,
        )
        if fresh.is_empty():
            if (
                cached_df is not None
                and not cached_df.is_empty()
                and _required_cache_cols(required_streams).issubset(set(cached_df.columns))
            ):
                return cached_df.filter(
                    (pl.col("ts_event") >= req_lo_ns) & (pl.col("ts_event") <= req_hi_ns)
                )
            return fresh
        if self._cache_dir is not None:
            merged = write_symbol_bar_cache(
                self._cache_dir,
                symbol,
                fresh,
                interval=interval,
                covered_streams=frozenset(_required_cache_cols(required_streams)),
            )
            return merged.filter(
                (pl.col("ts_event") >= req_lo_ns) & (pl.col("ts_event") <= req_hi_ns)
            )
        return fresh

    def hydrate_warmup(
        self,
        symbol: str = "xyz:XYZ100",
        *,
        lookback_minutes: int = 90,
        timeframe: str = "1m",
        required_streams: frozenset[str] = OXARCHIVE_STREAMS,
    ) -> pl.DataFrame:
        """Fetch recent causal bars + aux streams for immediate live/paper indicator warmup.

        Uses the native ``>=1h`` server-side fast path when ``timeframe >= 1h`` and no
        sub-hourly/L1 streams are requested. Reuses persistent Parquet cache under
        ``cache_dir`` when up to date, incrementally fetching only missing bars via REST
        and falling back to local cache if offline.
        """
        eff_minutes = max(1, int(lookback_minutes))
        use_1h_fast = can_use_1h_fast_path(
            timeframe, min_resolution="bar", required_streams=required_streams
        )
        interval: Literal["1m", "1h"] = "1h" if use_1h_fast else "1m"
        now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
        if use_1h_fast:
            lookback_hours = max(1, math.ceil(eff_minutes / 60))
            end_ms = (now_ms // _HOUR_MS) * _HOUR_MS
            start_ms = end_ms - lookback_hours * _HOUR_MS
        else:
            end_ms = now_ms
            start_ms = now_ms - eff_minutes * 60_000

        cached_df, fetch_range, req_lo_ns, req_hi_ns = self._window_cache_plan(
            symbol,
            start_ms,
            end_ms,
            interval=interval,
            required_streams=required_streams,
        )
        if fetch_range is None and cached_df is not None and not cached_df.is_empty():
            return resample_enriched_bars(cached_df, timeframe, source_timeframe=interval)

        if fetch_range is not None:
            try:
                with self._build_client() as client:
                    loaded_secret = client._api_key
                    df_src = self._fetch_and_persist_window(
                        client,
                        symbol,
                        fetch_range,
                        interval=interval,
                        required_streams=required_streams,
                        req_lo_ns=req_lo_ns,
                        req_hi_ns=req_hi_ns,
                        cached_df=cached_df,
                    )
                if not df_src.is_empty():
                    return resample_enriched_bars(df_src, timeframe, source_timeframe=interval)
            except Exception as exc:
                logger.warning(
                    "OxArchive.hydrate_warmup REST failed for %s (%s); falling back to local cache",
                    symbol,
                    self._redact_error(exc, secret=locals().get("loaded_secret")),
                )
                cached = self._load_local_warmup(
                    symbol,
                    lookback_minutes=eff_minutes,
                    timeframe=timeframe,
                    required_streams=required_streams,
                    use_1h_fast=use_1h_fast,
                )
                if cached is not None:
                    return cached
        return pl.DataFrame()

    def hydrate_warmup_bulk(
        self,
        symbols: Sequence[str],
        *,
        timeframe: str,
        lookback_bars: int,
        required_streams: frozenset[str] = frozenset(),
    ) -> dict[str, pl.DataFrame]:
        """Hydrate multiple symbols cleanly for ``WarmupAdapterProtocol`` using one pooled client.

        Automatically uses the native ``>=1h`` fast path when ``timeframe >= 1h`` and no
        sub-hourly/L1 streams are requested, reuses persistent Parquet cache under
        ``cache_dir``, shares a single venue-wide ``vwap_breadth_pct`` fetch across all
        symbols when requested, and isolates per-symbol REST failures with cache fallback.
        """
        unique_syms = tuple(
            dict.fromkeys(s for raw in symbols if self.can_provide_symbol(s := str(raw)))
        )
        if not unique_syms:
            return {}

        tf_ns = timeframe_to_ns(timeframe)
        use_1h_fast = can_use_1h_fast_path(
            timeframe, min_resolution="bar", required_streams=required_streams
        )
        interval: Literal["1m", "1h"] = "1h" if use_1h_fast else "1m"
        lookback_minutes = max(1, math.ceil((max(1, int(lookback_bars)) * tf_ns) / 60_000_000_000))
        now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
        lookback_hours = (
            max(1, math.ceil((max(1, int(lookback_bars)) * tf_ns) / _HOUR_NS)) if use_1h_fast else 0
        )
        if use_1h_fast:
            end_ms = (now_ms // _HOUR_MS) * _HOUR_MS
            start_ms = end_ms - lookback_hours * _HOUR_MS
        else:
            end_ms = now_ms
            start_ms = now_ms - lookback_minutes * 60_000

        frames: dict[str, pl.DataFrame] = {}
        pending: list[tuple[str, pl.DataFrame | None, tuple[int, int], int, int]] = []
        for sym in unique_syms:
            cached_df, fetch_range, req_lo_ns, req_hi_ns = self._window_cache_plan(
                sym,
                start_ms,
                end_ms,
                interval=interval,
                required_streams=required_streams,
            )
            if fetch_range is None and cached_df is not None and not cached_df.is_empty():
                frames[sym] = resample_enriched_bars(
                    cached_df, timeframe, source_timeframe=interval
                )
            elif fetch_range is not None:
                pending.append((sym, cached_df, fetch_range, req_lo_ns, req_hi_ns))

        if not pending:
            return frames

        consolidated_fallback: dict[str, pl.DataFrame] | None = None

        def _get_consolidated_fallback() -> dict[str, pl.DataFrame]:
            nonlocal consolidated_fallback
            if consolidated_fallback is None:
                consolidated_fallback = (
                    load_consolidated_1h_cache(
                        self._cache_dir,
                        symbols=[s for s, _, _, _, _ in pending],
                        required_streams=required_streams,
                        trailing_hours=lookback_hours,
                    )
                    if use_1h_fast and has_consolidated_1h_cache(self._cache_dir)
                    else {}
                )
            return consolidated_fallback

        try:
            client = self._build_client()
        except Exception as exc:
            logger.warning(
                "OxArchive.hydrate_warmup_bulk client init failed (%s); falling back to cache",
                self._redact_error(exc),
            )
            cons_fb = _get_consolidated_fallback()
            for sym, _, _, _, _ in pending:
                if (
                    cached := self._load_local_warmup(
                        sym,
                        lookback_minutes=lookback_minutes,
                        timeframe=timeframe,
                        required_streams=required_streams,
                        use_1h_fast=use_1h_fast,
                        consolidated_fallback=cons_fb,
                    )
                ) is not None:
                    frames[sym] = cached
            return frames

        with client:
            shared_breadth: list[dict[str, Any]] | None = None
            if "vwap_breadth_pct" in required_streams:
                try:
                    shared_breadth = client.fetch_vwap_breadth_history(
                        start_ms - _HOUR_MS, end_ms, interval="15m"
                    )
                except Exception as exc:
                    logger.warning(
                        "OxArchive.hydrate_warmup_bulk vwap_breadth fetch failed (%s)",
                        self._redact_error(exc, secret=client._api_key),
                    )
                    shared_breadth = []

            for sym, cached_df, fetch_range, req_lo_ns, req_hi_ns in pending:
                try:
                    df_src = self._fetch_and_persist_window(
                        client,
                        sym,
                        fetch_range,
                        interval=interval,
                        required_streams=required_streams,
                        req_lo_ns=req_lo_ns,
                        req_hi_ns=req_hi_ns,
                        cached_df=cached_df,
                        breadth_rows=shared_breadth,
                    )
                    if not df_src.is_empty():
                        frames[sym] = resample_enriched_bars(
                            df_src, timeframe, source_timeframe=interval
                        )
                        continue
                except Exception as exc:
                    logger.warning(
                        "OxArchive.hydrate_warmup_bulk REST failed for %s (%s); "
                        "falling back to cache",
                        sym,
                        self._redact_error(exc, secret=client._api_key),
                    )
                if (
                    cached := self._load_local_warmup(
                        sym,
                        lookback_minutes=lookback_minutes,
                        timeframe=timeframe,
                        required_streams=required_streams,
                        use_1h_fast=use_1h_fast,
                        consolidated_fallback=_get_consolidated_fallback(),
                    )
                ) is not None:
                    frames[sym] = cached
        return frames

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        required_streams: frozenset[str] = frozenset(
            getattr(plan, "required_streams", frozenset()) or frozenset()
        )
        min_resolution: str = str(getattr(plan, "min_resolution", "bar") or "bar")
        tf_clean = timeframe.strip().lower()

        consolidated_catalog: set[str] = set()
        if has_consolidated_1h_cache(self._cache_dir):
            consolidated_catalog = set(discover_consolidated_1h_symbols(self._cache_dir))

        candidate_syms: list[str]
        if symbols is not None:
            candidate_syms = [s for s in symbols if self.can_provide_symbol(s)]
        else:
            traded = list(
                getattr(plan, "traded_symbols", ()) or getattr(plan, "tradable_symbols", ()) or ()
            )
            candidate_syms = [s for s in traded if self.can_provide_symbol(s)]
            if not candidate_syms:
                if self._symbols is not None:
                    candidate_syms = sorted(s for s in self._symbols if self.can_provide_symbol(s))
                elif consolidated_catalog:
                    candidate_syms = [
                        s for s in sorted(consolidated_catalog) if self.can_provide_symbol(s)
                    ]
            if not candidate_syms:
                candidate_syms = ["xyz:XYZ100"]

        if not candidate_syms:
            return None

        bars: dict[str, dict[str, pl.DataFrame]] = {}
        instruments: dict[str, str] = {}
        ticks: dict[str, list[QuoteTick | TradeTick]] = {}

        # Always include spread/bid_sz/ask_sz if tick synthesis is needed.
        load_streams = (
            required_streams | frozenset({"spread", "bid_sz", "ask_sz"})
            if min_resolution == "tick"
            else required_streams
        )
        use_1h_fast = can_use_1h_fast_path(
            tf_clean, min_resolution=min_resolution, required_streams=load_streams
        )
        rest_interval: Literal["1m", "1h"] = "1h" if use_1h_fast else "1m"

        consolidated_frames: dict[str, pl.DataFrame] = {}
        if use_1h_fast and consolidated_catalog:
            consolidated_frames = load_consolidated_1h_cache(
                self._cache_dir,
                symbols=candidate_syms,
                required_streams=load_streams,
                start=start,
                end=end,
            )

        with contextlib.ExitStack() as stack:
            rest_client: OxArchiveClient | None = None

            def _get_client() -> OxArchiveClient:
                nonlocal rest_client
                if rest_client is None:
                    rest_client = stack.enter_context(self._build_client())
                return rest_client

            def _load_window_src(sym: str) -> tuple[pl.DataFrame | None, Literal["1m", "1h"]]:
                if sym in consolidated_frames:
                    return consolidated_frames[sym], "1h"
                if use_1h_fast and canonical_hl_coin(sym) in consolidated_catalog:
                    # Symbol exists in the consolidated local archive but has no bars in
                    # [start, end] (e.g., listed after end or delisted before start).
                    return None, "1h"
                if use_1h_fast and start is None and end is None:
                    if (
                        cached_1h := self._read_valid_bar_cache(
                            sym, interval="1h", required_streams=load_streams
                        )
                    ) is not None:
                        return cached_1h, "1h"
                    return (
                        self._load_local_1m(
                            symbol=sym, required_streams=load_streams, start=start, end=end
                        ),
                        "1m",
                    )
                if start is None or end is None:
                    return (
                        self._load_local_1m(
                            symbol=sym, required_streams=load_streams, start=start, end=end
                        ),
                        "1m",
                    )

                if not use_1h_fast:
                    local_1m = self._load_local_1m(
                        symbol=sym, required_streams=load_streams, start=start, end=end
                    )
                    if local_1m is not None and not local_1m.is_empty():
                        return local_1m, "1m"

                t0_ms, t1_ms = _backtest_day_bounds_ms(
                    start, end, symbol=sym, legacy_nq_dir=self._legacy_nq_dir
                )
                cached_df, fetch_range, req_lo_ns, req_hi_ns = self._window_cache_plan(
                    sym,
                    t0_ms,
                    t1_ms,
                    interval=rest_interval,
                    required_streams=load_streams,
                )
                if fetch_range is None and cached_df is not None and not cached_df.is_empty():
                    return cached_df, rest_interval
                if use_1h_fast:
                    local_1m = self._load_local_1m(
                        symbol=sym, required_streams=load_streams, start=start, end=end
                    )
                    if local_1m is not None and not local_1m.is_empty():
                        return local_1m, "1m"
                if fetch_range is not None:
                    return (
                        self._fetch_and_persist_window(
                            _get_client(),
                            sym,
                            fetch_range,
                            interval=rest_interval,
                            required_streams=load_streams,
                            req_lo_ns=req_lo_ns,
                            req_hi_ns=req_hi_ns,
                            cached_df=cached_df,
                        ),
                        rest_interval,
                    )
                return None, rest_interval

            for sym in candidate_syms:
                df_src, src_tf = _load_window_src(sym)
                if df_src is None or df_src.is_empty():
                    continue

                df_tf = resample_enriched_bars(df_src, tf_clean, source_timeframe=src_tf)
                bars[sym] = {tf_clean: df_tf}
                inst_id_str = resolve_hl_instrument_id(sym, hip3=":" in sym)
                instruments[sym] = inst_id_str

                if min_resolution == "tick":
                    # Keep tick stream bounded & strictly aligned to the resampled bars.
                    ticks[sym] = synthesize_ticks_from_bars(
                        df_tf,
                        InstrumentId.from_str(inst_id_str),
                        price_precision=2,
                        size_precision=4,
                    )

        if not bars:
            return None

        return AdapterDataBundle(
            bars=bars,
            instruments=instruments,
            tradeable_symbols=frozenset(bars.keys()),
            reference_symbols=frozenset(),
            ticks=ticks,
        )


__all__ = ["OxArchive"]
