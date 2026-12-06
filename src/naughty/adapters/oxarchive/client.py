"""Pooled HTTP/1.1 cursor-paginated REST client for 0xArchive Hyperliquid / HIP-3 endpoints."""

from __future__ import annotations

import threading
import urllib.parse
from typing import TYPE_CHECKING, Any, Final

import httpx
import numpy as np
import polars as pl

from naughty.adapters._http import RetryPolicy, request_with_retry
from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    LiquidationTick,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    align_series_backward,
    filter_and_dedup_trades,
    load_env_secret,
    package_version,
    parse_liquidation_row,
    parse_ts_ms,
)
from naughty.adapters.oxarchive.ws import OXARCHIVE_API_KEY_ENV_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

OXARCHIVE_BASE_URL: Final[str] = "https://api.0xarchive.io"
OXARCHIVE_VERSION: Final[str] = "2026-10-01"

OXARCHIVE_STREAMS: Final[frozenset[str]] = frozenset(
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
        user_agent: str | None = None,
        env_file: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] | None = None,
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
        self._retries = max(1, int(retries))
        self._retry_policy = RetryPolicy(
            retries=self._retries,
            status_backoff_factor=1.2,
            transport_backoff_factor=0.8,
            exponential=False,
            jitter=0.0,
            min_delay=0.1,
            max_delay=10.0,
        )
        self._sleeper = sleeper
        self._bucket = TokenBucket(
            rate_per_sec=min(float(max_rps), MAX_ALLOWED_RPS),
            capacity=1.0,
        )
        self._stats_lock = threading.Lock()
        self.total_requests = 0

        resolved_ua = user_agent if user_agent is not None else f"naughty/{package_version()}"
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        headers = {
            "X-API-Key": self._api_key,
            "0xArchive-Version": OXARCHIVE_VERSION,
            "User-Agent": resolved_ua,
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
        del exc_type, exc, tb
        self.close()

    def _increment_requests(self) -> None:
        with self._stats_lock:
            self.total_requests += 1

    def get_json(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Issue a rate-limited GET request with retry/backoff and return decoded JSON."""
        resp = request_with_retry(
            self._client,
            "GET",
            path,
            policy=self._retry_policy,
            bucket=self._bucket,
            sleeper=self._sleeper,
            on_request=self._increment_requests,
            service_label="0xArchive",
            params=params,
        )
        return dict(resp.json())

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
            if extra_params is not None:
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

    def _symbol_path(self, endpoint: str, symbol: str, suffix: str = "") -> str:
        q_sym = urllib.parse.quote(symbol, safe="")
        return f"{self._endpoint_prefix(symbol)}/{endpoint}/{q_sym}{suffix}"

    def fetch_trades_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self.fetch_paginated(
            self._symbol_path("trades", symbol),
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
        path = self._symbol_path("orderbook", symbol, "/history")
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
        return self.fetch_paginated(
            self._symbol_path("openinterest", symbol),
            start_ms,
            end_ms,
            limit=1000,
            inclusive_end=True,
        )

    def fetch_funding_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self.fetch_paginated(
            self._symbol_path("funding", symbol),
            start_ms,
            end_ms,
            limit=1000,
            inclusive_end=True,
        )

    def fetch_liquidations_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        return self.fetch_paginated(
            self._symbol_path("liquidations", symbol),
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
            tick = parse_liquidation_row(row, default_coin=coin)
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

        cols: dict[str, np.ndarray] = {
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

        def _populate_aligned(
            fetch_fn: Callable[[str, int, int], list[dict[str, Any]]],
            specs: Sequence[tuple[str, tuple[str, ...]]],
        ) -> None:
            active = [(name, keys) for name, keys in specs if name in required_streams]
            if not active:
                return
            rows = fetch_fn(symbol, start_aligned - 600_000, end_aligned)
            if not rows:
                for name, _ in active:
                    cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
                return
            ts = np.array([parse_ts_ms(r["timestamp"]) for r in rows], dtype=np.int64)
            for name, keys in active:
                vals = np.array([_first_float(r, *keys) for r in rows], dtype=np.float64)
                cols[name] = align_series_backward(ts, vals, boundaries_ms)

        _populate_aligned(
            self.fetch_open_interest_raw,
            (
                ("oi", ("open_interest", "oi")),
                ("oracle_px", ("oracle_price", "oracle", "oracle_px")),
                ("mark_px", ("mark_price", "mark", "mark_px")),
            ),
        )
        _populate_aligned(
            self.fetch_funding_raw,
            (
                ("premium", ("premium",)),
                ("funding", ("funding_rate", "funding")),
            ),
        )

        if "liq_buy_usd" in required_streams or "liq_sell_usd" in required_streams:
            liq_rows = self.fetch_liquidations_raw(symbol, start_aligned, end_aligned)
            liq_buy, liq_sell = aggregate_liquidations_1m(liq_rows, start_aligned, n_minutes)
            cols["liq_buy_usd"] = liq_buy
            cols["liq_sell_usd"] = liq_sell

        return pl.DataFrame(cols).filter(pl.col("close").is_finite())


__all__ = [
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OxArchiveClient",
]
