"""Capability-driven 0xArchive historical & live-warmup adapter facade."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from nautilus_trader.model import InstrumentId, QuoteTick, TradeTick

from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    NY_TZ,
    BaseAdapter,
    LiquidationTick,
    coerce_date,
    is_tradfi_reference_symbol,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
)
from naughty.adapters.hyperliquid import resolve_hl_instrument_id
from naughty.adapters.oxarchive.cache import load_local_1m_sessions
from naughty.adapters.oxarchive.client import (
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    OxArchiveClient,
)
from naughty.adapters.oxarchive.ws import OxArchiveLiveLiquidationStream
from naughty.streams import AdapterCapabilities, AdapterDataBundle

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import httpx

    from naughty.strategy import StrategyPlan

logger = logging.getLogger("naughty.adapters.oxarchive")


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
    ) -> None:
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
            provides_streams=OXARCHIVE_STREAMS,
            resolutions=frozenset({"bar", "tick"}),
            supports_execution=False,
            supports_live=True,
            tradeable=True,
            symbols=self._symbols,
        )

    def live_streams(self) -> frozenset[str]:
        """Return auxiliary streams supported by 0xArchive's live WebSocket feed."""
        return OXARCHIVE_LIVE_STREAMS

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

    def hydrate_warmup(
        self,
        symbol: str = "xyz:XYZ100",
        *,
        lookback_minutes: int = 90,
        timeframe: str = "1m",
        required_streams: frozenset[str] = OXARCHIVE_STREAMS,
    ) -> pl.DataFrame:
        """Fetch recent causal bars + aux streams for immediate live/paper indicator warmup.

        Prefers live 0xArchive REST if credentials are available, falling back to the tail
        of any configured local cache if offline.
        """
        now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
        start_ms = now_ms - max(1, int(lookback_minutes)) * 60_000
        try:
            with self._build_client() as client:
                df_1m = client.fetch_enriched_window(
                    symbol,
                    start_ms,
                    now_ms,
                    required_streams=required_streams,
                )
            if not df_1m.is_empty():
                return resample_enriched_bars(df_1m, timeframe)
        except Exception as exc:
            logger.warning(
                "OxArchive.hydrate_warmup REST failed for %s (%s); falling back to local cache",
                symbol,
                exc,
            )
            local = self._load_local_1m(symbol=symbol, required_streams=required_streams)
            if local is not None and not local.is_empty():
                tail_1m = local.tail(max(1, int(lookback_minutes)))
                return resample_enriched_bars(tail_1m, timeframe)
        return pl.DataFrame()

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

        candidate_syms: list[str]
        if symbols is not None:
            candidate_syms = [s for s in symbols if self.can_provide_symbol(s)]
        else:
            traded = list(
                getattr(plan, "traded_symbols", ()) or getattr(plan, "tradable_symbols", ()) or ()
            )
            candidate_syms = [s for s in traded if self.can_provide_symbol(s)]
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

        for sym in candidate_syms:
            df_1m = self._load_local_1m(
                symbol=sym,
                required_streams=load_streams,
                start=start,
                end=end,
            )
            if df_1m is None and start is not None and end is not None:
                d0 = coerce_date(start)
                d1 = coerce_date(end)
                t0_ms = int(
                    datetime(d0.year, d0.month, d0.day, tzinfo=NY_TZ).astimezone(UTC).timestamp()
                    * 1000
                )
                t1_ms = int(
                    (datetime(d1.year, d1.month, d1.day, tzinfo=NY_TZ) + timedelta(days=1))
                    .astimezone(UTC)
                    .timestamp()
                    * 1000
                )
                with self._build_client() as client:
                    df_1m = client.fetch_enriched_window(
                        sym, t0_ms, t1_ms, required_streams=load_streams
                    )

            if df_1m is None or df_1m.is_empty():
                continue

            tf_clean = timeframe.strip().lower()
            df_tf = resample_enriched_bars(df_1m, tf_clean)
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
