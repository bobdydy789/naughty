"""Pluggable 0xArchive historical & warmup adapter for Hyperliquid / HIP-3 microstructure data.

Design invariants:
- Capability-driven by ``StrategyPlan``: only loads/fetches the ``required_streams``
  (``oi``, ``premium``, ``funding``, ``oracle_px``, ``mark_px``, ``spread``, ``buy_vol``,
  ``sell_vol``, ``bid_sz``, ``ask_sz``, ``l1_depth_usd``, ``liq_buy_usd``, ``liq_sell_usd``)
  and ``min_resolution`` (``"bar"`` -> fast enriched Polars frames; ``"tick"`` -> Nautilus
  ``QuoteTick`` + ``TradeTick`` streams).
- Strictly causal:
  * L1 orderbook alignment enforces ``snap_ts_ms <= bar_close_ms``.
  * Trades filter ``crossed is True`` and deduplicate strictly on ``(trade_id, order_id)``.
  * Derivatives endpoints are queried WITHOUT ``?interval=`` to preserve sub-minute snapshots.
- Safe secret handling: lazy-reads ``0XA_API_KEY`` / ``OXA_API_KEY`` / ``OXARCHIVE_API_KEY``
  from env or ``~/.env`` only when HTTP requests are executed; redacted ``__repr__``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import re
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

import httpx
import numpy as np
import polars as pl
from nautilus_trader.model import InstrumentId

from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    NY_TZ,
    BaseAdapter,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    align_series_backward,
    coerce_date,
    filter_and_dedup_trades,
    load_env_secret,
    parse_ts_ms,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
    weeknight_session_close_ms,
)
from naughty.streams import AdapterCapabilities, AdapterDataBundle

OXARCHIVE_BASE_URL = "https://api.0xarchive.io"
OXARCHIVE_WS_URL: Final[str] = "wss://api.0xarchive.io/ws"
OXARCHIVE_VERSION = "2026-10-01"
LEGACY_BOOK_SCALE = 1000.0
OXARCHIVE_API_KEY_ENV_NAMES: tuple[str, ...] = (
    "0XA_API_KEY",
    "OXA_API_KEY",
    "OXARCHIVE_API_KEY",
)
_RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

OXARCHIVE_STREAMS: frozenset[str] = frozenset(
    {
        "oi",
        "premium",
        "funding",
        "oracle_px",
        "mark_px",
        "spread",
        "buy_vol",
        "sell_vol",
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        "liq_buy_usd",
        "liq_sell_usd",
    }
)
OXARCHIVE_LIVE_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_DERIV_STREAMS: frozenset[str] = frozenset(
    {"oi", "premium", "funding", "oracle_px", "mark_px", "liq_buy_usd", "liq_sell_usd"}
)
_DATE_RE = re.compile(r"(\d{8})")


@dataclass(frozen=True, slots=True)
class LiquidationTick:
    """Normalized 0xArchive liquidation tick.

    Side convention (matching ``aggregate_liquidations_1m`` in ``naughty.adapters.base``):
    - ``side == "short"``: forced buy closing a short position -> ``liq_buy_usd``.
    - ``side == "long"``: forced sell closing a long position -> ``liq_sell_usd``.
    """

    ts_ms: int
    coin: str
    side: Literal["long", "short"]
    usd: float


def _parse_liquidation_row(
    row: Mapping[str, Any],
    *,
    default_coin: str | None = None,
) -> LiquidationTick | None:
    """Parse one 0xArchive REST or WebSocket liquidation payload into a ``LiquidationTick``."""
    raw_coin = row.get("symbol") or row.get("coin") or default_coin
    if not raw_coin:
        return None
    coin = str(raw_coin).strip()
    if not coin:
        return None

    raw_ts = row.get("timestamp")
    if raw_ts is None:
        return None
    try:
        ts_ms = parse_ts_ms(raw_ts)
        if row.get("price") is not None and row.get("size") is not None:
            usd = float(row["price"]) * float(row["size"])
        elif row.get("usd") is not None:
            usd = float(row["usd"])
        elif row.get("notional_usd") is not None:
            usd = float(row["notional_usd"])
        else:
            return None
    except KeyError, TypeError, ValueError:
        return None

    if not (math.isfinite(usd) and usd > 0.0):
        return None

    direction = str(row.get("direction") or "").lower()
    pos_side = str(row.get("position_side") or "").lower()
    side: Literal["long", "short"]
    if "long" in direction or pos_side == "long":
        side = "long"
    elif "short" in direction or pos_side == "short":
        side = "short"
    else:
        raw_side = str(row.get("side") or "").strip().lower()
        if raw_side in ("a", "sell", "long"):
            side = "long"
        elif raw_side in ("b", "buy", "short"):
            side = "short"
        else:
            return None

    return LiquidationTick(ts_ms=ts_ms, coin=coin, side=side, usd=usd)


def _first_float(row: Mapping[str, Any], *keys: str) -> float:
    """Return the first present non-empty numeric value for ``keys``, preserving ``0.0``."""
    for key in keys:
        val = row.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        return float(val)
    return float(np.nan)


class OxArchiveClient:
    """Thread-safe pooled HTTP/1.1 cursor-paginated client for 0xArchive HIP-3 endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OXARCHIVE_BASE_URL,
        max_rps: float = MAX_ALLOWED_RPS,
        max_connections: int = 16,
        timeout: float = 60.0,
        retries: int = 5,
        user_agent: str = "naughty/0.2",
        default_symbol: str | None = "xyz:XYZ100",
        env_file: Path | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else load_env_secret(
                OXARCHIVE_API_KEY_ENV_NAMES,
                env_file=env_file,
                label="0xArchive API key",
            )
        )
        if not resolved_key:
            raise ValueError("api_key must be non-empty")
        self._api_key = resolved_key
        self._base_url = base_url.rstrip("/")
        self._default_symbol = default_symbol
        self._retries = max(1, int(retries))
        self._bucket = TokenBucket(
            rate_per_sec=min(float(max_rps), MAX_ALLOWED_RPS),
            capacity=1.0,
        )
        self._stats_lock = threading.Lock()
        self.total_requests = 0

        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        headers = {
            "X-API-Key": self._api_key,
            "0xArchive-Version": OXARCHIVE_VERSION,
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip",
        }
        self._client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            http2=False,
            timeout=timeout,
            limits=limits,
            transport=transport,
        )

    def __repr__(self) -> str:
        return (
            f"OxArchiveClient(base_url={self._base_url!r}, "
            f"max_rps={self._bucket.rate:.1f}, total_requests={self.total_requests})"
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OxArchiveClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def get_json(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Issue a rate-limited GET request with retry/backoff and return decoded JSON."""
        last_err: Exception | None = None
        for attempt in range(self._retries):
            self._bucket.acquire()
            with self._stats_lock:
                self.total_requests += 1
            try:
                resp = self._client.get(path, params=params)
                if resp.status_code == 200:
                    return dict(resp.json())
                if resp.status_code in _RETRY_STATUS_CODES and attempt < self._retries - 1:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after else 1.2 * (attempt + 1)
                    time.sleep(min(max(delay, 0.1), 10.0))
                    continue
                raise RuntimeError(
                    f"0xArchive HTTP {resp.status_code} on {path}: {resp.text[:200]}"
                )
            except httpx.TransportError as exc:
                last_err = exc
                if attempt < self._retries - 1:
                    time.sleep(min(0.8 * (attempt + 1), 10.0))
                    continue
                raise RuntimeError(f"0xArchive transport failure on {path}: {exc}") from exc
        raise RuntimeError(f"Exhausted retries on {path}") from last_err

    def fetch_paginated(
        self,
        path: str,
        start_ms: int,
        end_ms: int,
        *,
        limit: int,
        extra_params: Mapping[str, Any] | None = None,
        inclusive_end: bool = True,
    ) -> list[dict[str, Any]]:
        """Cursor-paginated range fetcher without any ``?interval=`` downsampling."""
        out: list[dict[str, Any]] = []
        cur = int(start_ms)
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while cur <= end_ms if inclusive_end else cur < end_ms:
            params: dict[str, Any] = {"start": cur, "end": int(end_ms), "limit": limit}
            if extra_params:
                params.update(extra_params)
            if cursor is not None:
                params["cursor"] = cursor

            res = self.get_json(path, params=params)
            batch = res.get("data") or []
            if not batch:
                break

            max_ts = cur
            for row in batch:
                tms = parse_ts_ms(row["timestamp"])
                if tms > max_ts:
                    max_ts = tms
                out.append(row)

            meta = res.get("meta") or {}
            next_cursor = meta.get("next_cursor")
            has_more = meta.get("has_more")

            if next_cursor and (has_more is not False) and str(next_cursor) not in seen_cursors:
                seen_cursors.add(str(next_cursor))
                cursor = str(next_cursor)
            elif len(batch) >= limit and max_ts > cur:
                cur = max_ts + (1 if inclusive_end else 0)
                cursor = None
            else:
                break

        return out

    def _endpoint_prefix(self, symbol: str) -> str:
        return "/v1/hyperliquid/hip3" if ":" in symbol else "/v1/hyperliquid"

    def fetch_trades_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        q_sym = urllib.parse.quote(symbol, safe="")
        prefix = self._endpoint_prefix(symbol)
        return self.fetch_paginated(
            f"{prefix}/trades/{q_sym}",
            start_ms,
            end_ms,
            limit=50_000,
            inclusive_end=False,
        )

    def fetch_orderbook_l1_raw(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        pre_seed_ms: int = 600_000,
        slice_minutes: int = 150,
    ) -> list[dict[str, Any]]:
        q_sym = urllib.parse.quote(symbol, safe="")
        prefix = self._endpoint_prefix(symbol)
        path = f"{prefix}/orderbook/{q_sym}/history"
        query_start = int(start_ms) - max(0, int(pre_seed_ms))
        step_ms = max(1, int(slice_minutes)) * 60_000
        rows: list[dict[str, Any]] = []
        cur = query_start
        while cur < end_ms:
            nxt = min(cur + step_ms, end_ms)
            rows.extend(
                self.fetch_paginated(
                    path,
                    cur,
                    nxt,
                    limit=1000,
                    extra_params={"depth": 1},
                    inclusive_end=True,
                )
            )
            cur = nxt + 1
        return rows

    def fetch_open_interest_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        q_sym = urllib.parse.quote(symbol, safe="")
        prefix = self._endpoint_prefix(symbol)
        return self.fetch_paginated(
            f"{prefix}/openinterest/{q_sym}",
            start_ms,
            end_ms,
            limit=1000,
            inclusive_end=True,
        )

    def fetch_funding_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        q_sym = urllib.parse.quote(symbol, safe="")
        prefix = self._endpoint_prefix(symbol)
        return self.fetch_paginated(
            f"{prefix}/funding/{q_sym}",
            start_ms,
            end_ms,
            limit=1000,
            inclusive_end=True,
        )

    def fetch_liquidations_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        q_sym = urllib.parse.quote(symbol, safe="")
        prefix = self._endpoint_prefix(symbol)
        return self.fetch_paginated(
            f"{prefix}/liquidations/{q_sym}",
            start_ms,
            end_ms,
            limit=1000,
            inclusive_end=True,
        )

    def fetch_liquidations_window(
        self, coin: str, start_ms: int, end_ms: int
    ) -> list[LiquidationTick]:
        """Fetch and normalize 0xArchive liquidations for ``coin`` in ``[start_ms, end_ms]``."""
        lo = int(start_ms)
        hi = int(end_ms)
        if lo > hi:
            return []
        rows = self.fetch_liquidations_raw(coin, lo, hi)
        ticks: list[LiquidationTick] = []
        for row in rows:
            tick = _parse_liquidation_row(row, default_coin=coin)
            if tick is not None and lo <= tick.ts_ms <= hi:
                ticks.append(tick)
        ticks.sort(key=lambda t: t.ts_ms)
        return ticks

    def fetch_enriched_window(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        required_streams: frozenset[str] = OXARCHIVE_STREAMS,
    ) -> pl.DataFrame:
        """Fetch raw trades, L1 book, and requested derivatives into a causal 1m DataFrame."""
        start_aligned = (int(start_ms) // 60_000) * 60_000
        n_minutes = max(1, (int(end_ms) - start_aligned) // 60_000)
        end_aligned = start_aligned + n_minutes * 60_000
        boundaries_ms = start_aligned + (np.arange(1, n_minutes + 1, dtype=np.int64) * 60_000)

        ob_rows = self.fetch_orderbook_l1_raw(symbol, start_aligned, end_aligned)
        bid_px, ask_px, bid_sz, ask_sz, _cov = align_l1_orderbook_causal(ob_rows, boundaries_ms)
        close = 0.5 * (bid_px + ask_px)
        spread = ask_px - bid_px

        trades_raw = self.fetch_trades_raw(symbol, start_aligned, end_aligned)
        trades_df = filter_and_dedup_trades(
            trades_raw, start_aligned, end_aligned, require_crossed=True
        )
        high, low, buy_vol, sell_vol, volume = aggregate_trades_to_1m(
            trades_df, start_aligned, n_minutes, close
        )
        open_px = np.empty_like(close)
        open_px[0] = close[0]
        if n_minutes > 1:
            open_px[1:] = close[:-1]

        cols: dict[str, Any] = {
            "ts_event": boundaries_ms * 1_000_000,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "spread": spread,
            "buy_vol": buy_vol,
            "sell_vol": sell_vol,
            "bid_sz": bid_sz,
            "ask_sz": ask_sz,
            "l1_depth_usd": (bid_sz + ask_sz) * close,
        }

        if (
            "oi" in required_streams
            or "oracle_px" in required_streams
            or "mark_px" in required_streams
        ):
            oi_rows = self.fetch_open_interest_raw(symbol, start_aligned - 600_000, end_aligned)
            if oi_rows:
                ts_oi = np.array([parse_ts_ms(r["timestamp"]) for r in oi_rows], dtype=np.int64)
                if "oi" in required_streams:
                    oi_vals = np.array(
                        [_first_float(r, "open_interest", "oi") for r in oi_rows],
                        dtype=np.float64,
                    )
                    cols["oi"] = align_series_backward(ts_oi, oi_vals, boundaries_ms)
                if "oracle_px" in required_streams:
                    ora_vals = np.array(
                        [_first_float(r, "oracle_price", "oracle", "oracle_px") for r in oi_rows],
                        dtype=np.float64,
                    )
                    cols["oracle_px"] = align_series_backward(ts_oi, ora_vals, boundaries_ms)
                if "mark_px" in required_streams:
                    mrk_vals = np.array(
                        [_first_float(r, "mark_price", "mark", "mark_px") for r in oi_rows],
                        dtype=np.float64,
                    )
                    cols["mark_px"] = align_series_backward(ts_oi, mrk_vals, boundaries_ms)
            else:
                if "oi" in required_streams:
                    cols["oi"] = np.full(n_minutes, np.nan, dtype=np.float64)
                if "oracle_px" in required_streams:
                    cols["oracle_px"] = np.full(n_minutes, np.nan, dtype=np.float64)
                if "mark_px" in required_streams:
                    cols["mark_px"] = np.full(n_minutes, np.nan, dtype=np.float64)

        if "premium" in required_streams or "funding" in required_streams:
            fr_rows = self.fetch_funding_raw(symbol, start_aligned - 600_000, end_aligned)
            if fr_rows:
                ts_fr = np.array([parse_ts_ms(r["timestamp"]) for r in fr_rows], dtype=np.int64)
                if "premium" in required_streams:
                    prem_vals = np.array(
                        [_first_float(r, "premium") for r in fr_rows],
                        dtype=np.float64,
                    )
                    cols["premium"] = align_series_backward(ts_fr, prem_vals, boundaries_ms)
                if "funding" in required_streams:
                    fr_vals = np.array(
                        [_first_float(r, "funding_rate", "funding") for r in fr_rows],
                        dtype=np.float64,
                    )
                    cols["funding"] = align_series_backward(ts_fr, fr_vals, boundaries_ms)
            else:
                if "premium" in required_streams:
                    cols["premium"] = np.full(n_minutes, np.nan, dtype=np.float64)
                if "funding" in required_streams:
                    cols["funding"] = np.full(n_minutes, np.nan, dtype=np.float64)

        if "liq_buy_usd" in required_streams or "liq_sell_usd" in required_streams:
            liq_rows = self.fetch_liquidations_raw(symbol, start_aligned, end_aligned)
            liq_buy, liq_sell = aggregate_liquidations_1m(liq_rows, start_aligned, n_minutes)
            cols["liq_buy_usd"] = liq_buy
            cols["liq_sell_usd"] = liq_sell

        return pl.DataFrame(cols).filter(pl.col("close").is_finite())


class OxArchiveLiveLiquidationStream:
    """Thread-safe live 0xArchive WebSocket liquidation stream with symbol chunking & reconnect.

    Connects to ``wss://api.0xarchive.io/ws`` (chunking subscriptions into groups of at most
    ``max_symbols_per_ws`` symbols per WebSocket connection), parses each liquidation event into
    a ``LiquidationTick``, buffers ticks in a thread-safe queue retrievable via ``drain()``, and
    optionally invokes ``on_tick(tick)``.
    """

    def __init__(
        self,
        symbols: Sequence[str],
        *,
        api_key: str | None = None,
        ws_url: str = OXARCHIVE_WS_URL,
        max_symbols_per_ws: int = 10,
        subscribe_delay_secs: float | None = None,
        ping_interval_secs: float = 30.0,
        reconnect_initial_secs: float = 1.0,
        reconnect_max_secs: float = 60.0,
        on_tick: Callable[[LiquidationTick], None] | None = None,
        on_status: Callable[[str, dict[str, Any]], None] | None = None,
        env_file: str | Path | None = None,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        if isinstance(max_symbols_per_ws, bool) or int(max_symbols_per_ws) < 1:
            raise ValueError(
                f"max_symbols_per_ws must be a positive integer, got {max_symbols_per_ws!r}"
            )
        if reconnect_initial_secs <= 0.0:
            raise ValueError(
                f"reconnect_initial_secs must be positive, got {reconnect_initial_secs!r}"
            )
        if reconnect_max_secs < reconnect_initial_secs:
            raise ValueError("reconnect_max_secs must be >= reconnect_initial_secs")

        deduped = tuple(dict.fromkeys(str(s).strip() for s in symbols if str(s).strip()))
        self.symbols: tuple[str, ...] = deduped
        self.max_symbols_per_ws: int = int(max_symbols_per_ws)
        self.chunks: tuple[tuple[str, ...], ...] = tuple(
            deduped[i : i + self.max_symbols_per_ws]
            for i in range(0, len(deduped), self.max_symbols_per_ws)
        )
        self._api_key = api_key
        self._ws_url = ws_url
        self._env_file = Path(env_file) if env_file is not None else None
        self._ws_connect = ws_connect
        self._subscribe_delay_secs = (
            float(subscribe_delay_secs)
            if subscribe_delay_secs is not None
            else (0.0 if ws_connect is not None else 1.2)
        )
        self._ping_interval_secs = max(1.0, float(ping_interval_secs))
        self._reconnect_initial_secs = float(reconnect_initial_secs)
        self._reconnect_max_secs = float(reconnect_max_secs)
        self._on_tick = on_tick
        self._on_status = on_status

        self._lock = threading.Lock()
        self._buffer: list[LiquidationTick] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main_task: asyncio.Task[None] | None = None

    def __repr__(self) -> str:
        # NEVER expose API key in repr or logs!
        key_state = "configured" if self._api_key else "env-lazy"
        return (
            f"OxArchiveLiveLiquidationStream(symbols={len(self.symbols)}, "
            f"chunks={len(self.chunks)}, ws_url={self._ws_url!r}, "
            f"api_key=<{key_state}>, running={self.is_running})"
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def push(self, tick: LiquidationTick) -> None:
        """Append one ``LiquidationTick`` (thread-safe) and notify ``on_tick`` if configured."""
        with self._lock:
            self._buffer.append(tick)
        if self._on_tick is not None:
            self._on_tick(tick)

    def drain(self) -> list[LiquidationTick]:
        """Atomically remove and return all buffered ``LiquidationTick`` items."""
        with self._lock:
            if not self._buffer:
                return []
            drained = self._buffer
            self._buffer = []
            return drained

    def start(self) -> None:
        """Start background WebSocket worker thread streaming all configured symbol chunks."""
        if not self.chunks or self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="naughty-oxarchive-liq-ws",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 2.0) -> None:
        """Signal the background stream to stop and join its worker thread."""
        self._stop_event.set()
        loop = self._loop
        main_task = self._main_task
        if loop is not None and main_task is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(main_task.cancel)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def __enter__(self) -> OxArchiveLiveLiquidationStream:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        if self._ws_connect is not None:
            try:
                return load_env_secret(
                    OXARCHIVE_API_KEY_ENV_NAMES,
                    env_file=self._env_file,
                    label="0xArchive API key",
                )
            except RuntimeError:
                return ""
        return load_env_secret(
            OXARCHIVE_API_KEY_ENV_NAMES,
            env_file=self._env_file,
            label="0xArchive API key",
        )

    @staticmethod
    def _redact_error(exc: BaseException, key: str) -> str:
        msg = repr(exc)
        if key:
            msg = msg.replace(key, "<redacted>")
        return msg

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            task = loop.create_task(self._stream_all())
            self._main_task = task
            with contextlib.suppress(asyncio.CancelledError):
                loop.run_until_complete(task)
        finally:
            self._main_task = None
            pending = asyncio.all_tasks(loop)
            for p_task in pending:
                p_task.cancel()
            if pending:
                with contextlib.suppress(Exception):
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()
            self._loop = None

    async def _stream_all(self) -> None:
        connect_fn = self._ws_connect
        if connect_fn is None:
            import websockets

            connect_fn = websockets.connect

        key = self._resolve_api_key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}

        async def _one_conn(group: tuple[str, ...], conn_name: str) -> None:
            backoff = self._reconnect_initial_secs
            while not self._stop_event.is_set():
                try:
                    async with connect_fn(
                        self._ws_url,
                        additional_headers=headers,
                        ping_interval=20,
                        ping_timeout=20,
                    ) as ws:
                        for sym in group:
                            if self._stop_event.is_set():
                                return
                            await ws.send(
                                json.dumps(
                                    {
                                        "op": "subscribe",
                                        "channel": "liquidations",
                                        "symbol": sym,
                                    }
                                )
                            )
                            if self._subscribe_delay_secs > 0.0:
                                await asyncio.sleep(self._subscribe_delay_secs)

                        backoff = self._reconnect_initial_secs

                        async def _ping(conn: Any) -> None:
                            while not self._stop_event.is_set():
                                await asyncio.sleep(self._ping_interval_secs)
                                if self._stop_event.is_set():
                                    return
                                await conn.send(json.dumps({"op": "ping"}))

                        pinger = asyncio.create_task(_ping(ws))
                        try:
                            while not self._stop_event.is_set():
                                try:
                                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                                except TimeoutError:
                                    continue
                                if raw_msg is None:
                                    break
                                msg = json.loads(raw_msg)
                                if not isinstance(msg, Mapping):
                                    continue
                                mtype = msg.get("type")
                                if mtype == "data" and msg.get("channel") == "liquidations":
                                    raw_data = msg.get("data")
                                    rows = (
                                        raw_data
                                        if isinstance(raw_data, list)
                                        else ([raw_data] if isinstance(raw_data, Mapping) else [])
                                    )
                                    fallback_coin = msg.get("symbol") or msg.get("coin")
                                    for row in rows:
                                        if not isinstance(row, Mapping):
                                            continue
                                        tick = _parse_liquidation_row(
                                            row,
                                            default_coin=(
                                                str(fallback_coin)
                                                if fallback_coin is not None
                                                else None
                                            ),
                                        )
                                        if tick is not None:
                                            self.push(tick)
                                elif (
                                    mtype in ("error", "gap_detected", "subscribed")
                                    and self._on_status is not None
                                ):
                                    self._on_status(conn_name, dict(msg))
                        finally:
                            pinger.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await pinger
                except asyncio.CancelledError:
                    if self._stop_event.is_set():
                        return
                    raise
                except Exception as exc:
                    if self._on_status is not None:
                        self._on_status(
                            conn_name,
                            {
                                "type": "disconnected",
                                "error": self._redact_error(exc, key),
                            },
                        )

                if not self._stop_event.is_set():
                    jitter = random.uniform(0.0, min(backoff * 0.25, 0.5))
                    await asyncio.sleep(backoff + jitter)
                    backoff = min(backoff * 2.0, self._reconnect_max_secs)

        await asyncio.gather(
            *(_one_conn(group, f"oxa-{idx}") for idx, group in enumerate(self.chunks))
        )


def _extract_date_from_name(path: Path) -> date | None:
    m = _DATE_RE.search(path.stem)
    if not m:
        return None
    s = m.group(1)
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def _resolve_local_dirs(
    cache_dir: Path | None,
    legacy_nq_dir: Path | None,
    bars_dir: Path | None,
    deriv_dir: Path | None,
) -> tuple[Path | None, Path | None, str, float]:
    """Resolve ``(bars_dir, deriv_dir, glob_pattern, book_scale)`` from adapter arguments."""
    if bars_dir is not None:
        is_legacy = any(bars_dir.glob("NQ_*.parquet")) and not any(
            bars_dir.glob("XYZ100_*.parquet")
        )
        glob_pat = "NQ_*.parquet" if is_legacy else "XYZ100_*.parquet"
        scale = LEGACY_BOOK_SCALE if is_legacy else 1.0
        return bars_dir, deriv_dir, glob_pat, scale

    if legacy_nq_dir is not None:
        base = legacy_nq_dir
        b_dir = base if any(base.glob("NQ_*.parquet")) else (base / "bars_hl_weeknight_full2026")
        d_dir = deriv_dir
        if d_dir is None:
            cand = base / "hl_xyz100_deriv_full2026"
            if cand.is_dir():
                d_dir = cand
            elif (base.parent / "hl_xyz100_deriv_full2026").is_dir():
                d_dir = base.parent / "hl_xyz100_deriv_full2026"
        return b_dir, d_dir, "NQ_*.parquet", LEGACY_BOOK_SCALE

    if cache_dir is not None:
        # Check native layout (bars_1m/ + deriv/) or legacy layout inside cache_dir.
        if (cache_dir / "bars_1m").is_dir():
            return (
                cache_dir / "bars_1m",
                deriv_dir or (cache_dir / "deriv"),
                "XYZ100_*.parquet",
                1.0,
            )
        if (cache_dir / "bars_hl_weeknight_full2026").is_dir():
            return (
                cache_dir / "bars_hl_weeknight_full2026",
                deriv_dir or (cache_dir / "hl_xyz100_deriv_full2026"),
                "NQ_*.parquet",
                LEGACY_BOOK_SCALE,
            )
        if any(cache_dir.glob("XYZ100_*.parquet")):
            return cache_dir, deriv_dir, "XYZ100_*.parquet", 1.0
        if any(cache_dir.glob("NQ_*.parquet")):
            return cache_dir, deriv_dir, "NQ_*.parquet", LEGACY_BOOK_SCALE

    return None, deriv_dir, "XYZ100_*.parquet", 1.0


def _load_one_session_polars(
    bar_path: Path,
    deriv_path: Path | None,
    *,
    session_date: date,
    book_scale: float,
    want_deriv: bool,
    requested_streams: frozenset[str],
) -> pl.DataFrame:
    """Load one session's 1m bar parquet (+ optional deriv) into a canonical Polars frame."""
    bdf = pl.read_parquet(bar_path)
    n = len(bdf)
    if n == 0:
        return pl.DataFrame()

    # Timestamps: prefer ts_close_ms on bar file, else deriv close_ms, else NY clock.
    ts_ns: np.ndarray | None = None
    ddf_in: pl.DataFrame | None = None

    if (
        deriv_path is not None
        and deriv_path.is_file()
        and (want_deriv or "ts_close_ms" not in bdf.columns)
    ):
        raw_d = pl.read_parquet(deriv_path)
        if "in_session" in raw_d.columns:
            ddf_in = raw_d.filter(pl.col("in_session"))
        else:
            ddf_in = raw_d.tail(n)
        if len(ddf_in) == n and "close_ms" in ddf_in.columns:
            ts_ns = ddf_in["close_ms"].to_numpy().astype(np.int64, copy=False) * 1_000_000

    if ts_ns is None:
        if "ts_close_ms" in bdf.columns:
            ts_ns = bdf["ts_close_ms"].to_numpy().astype(np.int64, copy=False) * 1_000_000
        elif "ts_event" in bdf.columns:
            ts_ns = bdf["ts_event"].to_numpy().astype(np.int64, copy=False)
        else:
            ts_ns = weeknight_session_close_ms(session_date, n_minutes=n) * 1_000_000

    close_arr = bdf["close"].to_numpy().astype(np.float64, copy=False)
    high_arr = bdf["high"].to_numpy().astype(np.float64, copy=False)
    low_arr = bdf["low"].to_numpy().astype(np.float64, copy=False)
    vol_arr = bdf["volume"].to_numpy().astype(np.float64, copy=False)
    if "open" in bdf.columns:
        open_arr = bdf["open"].to_numpy().astype(np.float64, copy=False)
    else:
        open_arr = np.empty(n, dtype=np.float64)
        open_arr[0] = close_arr[0]
        if n > 1:
            open_arr[1:] = close_arr[:-1]

    cols: dict[str, Any] = {
        "ts_event": ts_ns,
        "open": open_arr,
        "high": high_arr,
        "low": low_arr,
        "close": close_arr,
        "volume": vol_arr,
    }

    # Include spread whenever available (needed for spread-aware fee models and tick synthesis).
    if "spread" in bdf.columns:
        cols["spread"] = bdf["spread"].to_numpy().astype(np.float64, copy=False)

    # Orderflow & L1 book streams (scaled back to native unscaled coins if legacy NQ files).
    inv_scale = 1.0 / book_scale
    need_book = bool(requested_streams & {"bid_sz", "ask_sz", "l1_depth_usd"}) or (
        "bid_sz" in bdf.columns and "ask_sz" in bdf.columns
    )
    if need_book and "bid_sz" in bdf.columns and "ask_sz" in bdf.columns:
        bid_sz = bdf["bid_sz"].to_numpy().astype(np.float64, copy=False) * inv_scale
        ask_sz = bdf["ask_sz"].to_numpy().astype(np.float64, copy=False) * inv_scale
        if "bid_sz" in requested_streams or not requested_streams:
            cols["bid_sz"] = bid_sz
        if "ask_sz" in requested_streams or not requested_streams:
            cols["ask_sz"] = ask_sz
        if "l1_depth_usd" in requested_streams or not requested_streams:
            cols["l1_depth_usd"] = (bid_sz + ask_sz) * close_arr

    if "buy_vol" in requested_streams or not requested_streams:
        if "buy_vol" in bdf.columns:
            cols["buy_vol"] = bdf["buy_vol"].to_numpy().astype(np.float64, copy=False)
        elif "buy" in bdf.columns:
            cols["buy_vol"] = bdf["buy"].to_numpy().astype(np.float64, copy=False)
    if "sell_vol" in requested_streams or not requested_streams:
        if "sell_vol" in bdf.columns:
            cols["sell_vol"] = bdf["sell_vol"].to_numpy().astype(np.float64, copy=False)
        elif "sell" in bdf.columns:
            cols["sell_vol"] = bdf["sell"].to_numpy().astype(np.float64, copy=False)

    # Derivatives streams (loaded ONLY if requested or when deriv file is available and requested).
    if want_deriv and ddf_in is not None and len(ddf_in) == n:
        deriv_map = (
            ("oi", ("oi", "open_interest")),
            ("premium", ("premium",)),
            ("funding", ("funding", "fr", "funding_rate")),
            ("oracle_px", ("oracle_px", "oracle", "oracle_price")),
            ("mark_px", ("mark_px", "mark", "mark_price")),
            ("liq_buy_usd", ("liq_buy_usd",)),
            ("liq_sell_usd", ("liq_sell_usd",)),
        )
        for target_name, candidates in deriv_map:
            if target_name in requested_streams or not requested_streams:
                for cand in candidates:
                    if cand in ddf_in.columns:
                        cols[target_name] = ddf_in[cand].to_numpy().astype(np.float64, copy=False)
                        break

    return pl.DataFrame(cols)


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
        cache_dir: Optional local cache directory (``bars_1m/`` + ``deriv/`` or legacy layout).
        legacy_nq_dir: Optional path to ``nq-absorption-fade/data`` (auto-discovers
            ``bars_hl_weeknight_full2026/`` + ``hl_xyz100_deriv_full2026/`` and rescales
            legacy ``bid_sz``/``ask_sz`` by ``1/1000`` back to native unscaled coins).
        bars_dir: Optional explicit 1m bars parquet directory.
        deriv_dir: Optional explicit derivatives parquet directory.
        symbols: Optional explicit symbol allowlist (defaults to ``{"xyz:XYZ100"}`` when
            pointed at a single-symbol local cache directory, or any symbol when using API).
        max_rps: Rate limit cap (always clamped to ``<= 42.0 req/s``).
        env_file: Optional ``.env`` path for API key discovery.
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
        key_state = "configured" if self._api_key else "env-lazy"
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
        # Never claim obvious TradFi reference tickers (^VIX, NQ=F, etc.).
        if symbol.startswith("^") or "=F" in symbol:
            return False
        if self._symbols is not None:
            return symbol in self._symbols
        return True

    def _build_client(self) -> OxArchiveClient:
        return OxArchiveClient(
            api_key=self._api_key,
            max_rps=self._max_rps,
            env_file=self._env_file,
            transport=self._transport,
        )

    def _load_local_1m(
        self,
        *,
        required_streams: frozenset[str],
        start: str | None = None,
        end: str | None = None,
    ) -> pl.DataFrame | None:
        b_dir, d_dir, glob_pat, book_scale = _resolve_local_dirs(
            self._cache_dir,
            self._legacy_nq_dir,
            self._bars_dir,
            self._deriv_dir,
        )
        if b_dir is None or not b_dir.is_dir():
            return None

        files = sorted(b_dir.glob(glob_pat))
        if not files:
            return None

        d_start = coerce_date(start) if start is not None else None
        d_end = coerce_date(end) if end is not None else None
        want_deriv = bool(required_streams & _DERIV_STREAMS) or not required_streams

        frames: list[pl.DataFrame] = []
        for bar_path in files:
            s_date = _extract_date_from_name(bar_path)
            if s_date is None:
                continue
            if d_start is not None and s_date < d_start:
                continue
            if d_end is not None and s_date > d_end:
                continue
            deriv_path = (
                (d_dir / f"deriv_{s_date:%Y%m%d}.parquet")
                if (d_dir is not None and d_dir.is_dir())
                else None
            )
            frame = _load_one_session_polars(
                bar_path,
                deriv_path,
                session_date=s_date,
                book_scale=book_scale,
                want_deriv=want_deriv,
                requested_streams=required_streams,
            )
            if not frame.is_empty():
                frames.append(frame)

        if not frames:
            return None
        return pl.concat(frames, how="vertical_relaxed").sort("ts_event")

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
        except Exception:
            local = self._load_local_1m(required_streams=required_streams)
            if local is not None and not local.is_empty():
                tail_1m = local.tail(max(1, int(lookback_minutes)))
                return resample_enriched_bars(tail_1m, timeframe)
        return pl.DataFrame()

    def load_backtest(
        self,
        plan: Any,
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
        ticks: dict[str, list[Any]] = {}

        # Always include spread/bid_sz/ask_sz if tick synthesis is needed.
        load_streams = (
            required_streams | frozenset({"spread", "bid_sz", "ask_sz"})
            if min_resolution == "tick"
            else required_streams
        )

        for sym in candidate_syms:
            df_1m = self._load_local_1m(required_streams=load_streams, start=start, end=end)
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
            inst_id_str = f"{sym}-USD-PERP.HYPERLIQUID" if "-USD-PERP." not in sym else sym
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


__all__ = [
    "LEGACY_BOOK_SCALE",
    "OXARCHIVE_API_KEY_ENV_NAMES",
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OXARCHIVE_WS_URL",
    "LiquidationTick",
    "OxArchive",
    "OxArchiveClient",
    "OxArchiveLiveLiquidationStream",
]
