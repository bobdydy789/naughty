"""Pooled HTTP/1.1 cursor-paginated REST client for 0xArchive Hyperliquid / HIP-3 endpoints."""

from __future__ import annotations

import math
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
        "force_cancels",
    }
)
OXARCHIVE_LIVE_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_RAW_TICK_L1_STREAMS: Final[frozenset[str]] = frozenset(
    {"bid_sz", "ask_sz", "l1_depth_usd", "buy_vol", "sell_vol"}
)
_DEFAULT_RAW_WINDOW_STREAMS: Final[frozenset[str]] = OXARCHIVE_STREAMS - frozenset(
    {"force_cancels"}
)


def _first_float(row: Mapping[str, Any], *keys: str) -> float:
    """Return the first present non-empty numeric value for ``keys``, preserving ``0.0``."""
    for key in keys:
        val = row.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        return float(val)
    return float(np.nan)


def _row_ts_ms(row: Mapping[str, Any]) -> int | None:
    """Extract UTC epoch milliseconds from a 0xArchive row (``timestamp`` or ``timestamp_ms``)."""
    raw = row.get("timestamp")
    if raw is None:
        raw = row.get("timestamp_ms")
    if raw is None:
        return None
    return parse_ts_ms(raw)


def _aggregate_candles_1m(
    candle_rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bucket server-side 1m candle rows onto ``[start_aligned, start_aligned + n_minutes*60s)``."""
    end_aligned = start_aligned + n_minutes * 60_000
    open_px = np.full(n_minutes, np.nan, dtype=np.float64)
    high = np.full(n_minutes, np.nan, dtype=np.float64)
    low = np.full(n_minutes, np.nan, dtype=np.float64)
    close = np.full(n_minutes, np.nan, dtype=np.float64)
    volume = np.zeros(n_minutes, dtype=np.float64)

    for row in candle_rows:
        tms = _row_ts_ms(row)
        if tms is None or not (start_aligned <= tms < end_aligned):
            continue
        c_val = _first_float(row, "close", "c")
        if not math.isfinite(c_val):
            continue
        o_raw = _first_float(row, "open", "o")
        o_val = o_raw if math.isfinite(o_raw) else c_val
        h_raw = _first_float(row, "high", "h")
        h_val = max(h_raw, o_val, c_val) if math.isfinite(h_raw) else max(o_val, c_val)
        l_raw = _first_float(row, "low", "l")
        l_val = min(l_raw, o_val, c_val) if math.isfinite(l_raw) else min(o_val, c_val)
        v_raw = _first_float(row, "volume", "v")
        v_val = v_raw if (math.isfinite(v_raw) and v_raw >= 0.0) else 0.0

        idx = (tms - start_aligned) // 60_000
        open_px[idx] = o_val
        high[idx] = h_val
        low[idx] = l_val
        close[idx] = c_val
        volume[idx] = v_val

    return open_px, high, low, close, volume


def _aggregate_liq_volume_1m(
    rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bucket server-side 1m liquidation volume rows into ``(liq_buy_usd, liq_sell_usd)``."""
    end_aligned = start_aligned + n_minutes * 60_000
    liq_buy = np.zeros(n_minutes, dtype=np.float64)
    liq_sell = np.zeros(n_minutes, dtype=np.float64)

    for row in rows:
        tms = _row_ts_ms(row)
        if tms is None or not (start_aligned <= tms < end_aligned):
            continue
        idx = (tms - start_aligned) // 60_000
        b_val = _first_float(row, "short_usd", "short_liq_usd", "buy_usd", "liq_buy_usd")
        s_val = _first_float(row, "long_usd", "long_liq_usd", "sell_usd", "liq_sell_usd")
        liq_buy[idx] = b_val if math.isfinite(b_val) else 0.0
        liq_sell[idx] = s_val if math.isfinite(s_val) else 0.0

    return liq_buy, liq_sell


def _aggregate_order_flow_1m(
    rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> np.ndarray:
    """Bucket server-side 1m order flow rows into ``force_cancels`` counts."""
    end_aligned = start_aligned + n_minutes * 60_000
    force_cancels = np.zeros(n_minutes, dtype=np.float64)

    for row in rows:
        tms = _row_ts_ms(row)
        if tms is None or not (start_aligned <= tms < end_aligned):
            continue
        idx = (tms - start_aligned) // 60_000
        val = _first_float(row, "orders_force_canceled", "force_cancels")
        force_cancels[idx] = val if math.isfinite(val) else 0.0

    return force_cancels


def _extract_oi_spread(row: Mapping[str, Any]) -> float:
    """Compute causal BBO spread ``impact_ask_price - impact_bid_price`` from an OI snapshot."""
    imp_bid = _first_float(row, "impact_bid_price", "impact_bid", "bid_price")
    imp_ask = _first_float(row, "impact_ask_price", "impact_ask", "ask_price")
    if math.isfinite(imp_bid) and math.isfinite(imp_ask) and imp_bid > 0.0 and imp_ask >= imp_bid:
        return imp_ask - imp_bid
    return _first_float(row, "spread")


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
        """Cursor-paginated range fetcher supporting optional query ``extra_params``."""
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
                tms = _row_ts_ms(row)
                if tms is not None and tms > max_ts:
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

    def fetch_funding_1h(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch hourly ``:00`` funding snapshots via server-side ``interval=1h``."""
        return self.fetch_paginated(
            self._symbol_path("funding", symbol),
            start_ms,
            end_ms,
            limit=1000,
            extra_params={"interval": "1h"},
            inclusive_end=True,
        )

    def fetch_candles_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1-minute OHLCV candles via ``/candles/{sym}?interval=1m``."""
        return self.fetch_paginated(
            self._symbol_path("candles", symbol),
            start_ms,
            end_ms,
            limit=1000,
            extra_params={"interval": "1m"},
            inclusive_end=True,
        )

    def fetch_liquidation_volume_1m(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        """Fetch server-side 1m liquidation USD volume via ``/liquidations/{sym}/volume``."""
        return self.fetch_paginated(
            self._symbol_path("liquidations", symbol, "/volume"),
            start_ms,
            end_ms,
            limit=1000,
            extra_params={"interval": "1m"},
            inclusive_end=True,
        )

    def fetch_order_flow_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1m order flow (including force cancels) via ``/orders/{sym}/flow``."""
        return self.fetch_paginated(
            self._symbol_path("orders", symbol, "/flow"),
            start_ms,
            end_ms,
            limit=1000,
            extra_params={"interval": "1m"},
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
        required_streams: frozenset[str] = _DEFAULT_RAW_WINDOW_STREAMS,
    ) -> pl.DataFrame:
        """Fetch causal 1m OHLCV and requested auxiliary streams into a Polars DataFrame.

        When ``required_streams`` does NOT require L1 book sizes (``bid_sz``, ``ask_sz``,
        ``l1_depth_usd``) or aggressive taker volume split (``buy_vol``, ``sell_vol``),
        uses 0xArchive's fast server-side 1m endpoints (``/candles?interval=1m``,
        ``/liquidations/{sym}/volume?interval=1m``, ``/orders/{sym}/flow?interval=1m``,
        ``/openinterest`` including causal impact BBO ``spread``, and ``/funding``).
        Otherwise preserves the full raw tick ``/trades`` + ``depth=1`` ``/orderbook/history``
        reconstruction path.
        """
        start_aligned = (int(start_ms) // 60_000) * 60_000
        n_minutes = max(1, (int(end_ms) - start_aligned) // 60_000)
        end_aligned = start_aligned + n_minutes * 60_000
        boundaries_ms = start_aligned + (np.arange(1, n_minutes + 1, dtype=np.int64) * 60_000)

        needs_raw_tick_or_l1 = bool(required_streams & _RAW_TICK_L1_STREAMS)
        used_fast_1m = False
        cols: dict[str, np.ndarray] = {}

        if not needs_raw_tick_or_l1:
            candle_rows = self.fetch_candles_1m(symbol, start_aligned, end_aligned)
            if candle_rows:
                open_px, high, low, close, volume = _aggregate_candles_1m(
                    candle_rows, start_aligned, n_minutes
                )
                if bool(np.any(np.isfinite(close))):
                    cols = {
                        "ts_event": boundaries_ms * 1_000_000,
                        "open": open_px,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                    }
                    used_fast_1m = True

        if not used_fast_1m:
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

            cols = {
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
            *,
            pre_seed_ms: int = 600_000,
            extra_extractors: Sequence[tuple[str, Callable[[Mapping[str, Any]], float]]] = (),
        ) -> None:
            active = [(name, keys) for name, keys in specs if name in required_streams]
            active_extra = [(name, fn) for name, fn in extra_extractors if name in required_streams]
            if not active and not active_extra:
                return
            rows = fetch_fn(symbol, start_aligned - pre_seed_ms, end_aligned)
            if not rows:
                for name, _ in active:
                    cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
                for name, _ in active_extra:
                    cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
                return
            valid_pairs: list[tuple[int, Mapping[str, Any]]] = []
            for r in rows:
                tms = _row_ts_ms(r)
                if tms is not None:
                    valid_pairs.append((tms, r))
            if not valid_pairs:
                for name, _ in active:
                    cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
                for name, _ in active_extra:
                    cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
                return
            ts = np.array([tms for tms, _ in valid_pairs], dtype=np.int64)
            for name, keys in active:
                vals = np.array([_first_float(r, *keys) for _, r in valid_pairs], dtype=np.float64)
                cols[name] = align_series_backward(ts, vals, boundaries_ms)
            for name, fn in active_extra:
                vals = np.array([fn(r) for _, r in valid_pairs], dtype=np.float64)
                cols[name] = align_series_backward(ts, vals, boundaries_ms)

        _populate_aligned(
            self.fetch_open_interest_raw,
            (
                ("oi", ("open_interest", "oi")),
                ("oracle_px", ("oracle_price", "oracle", "oracle_px")),
                ("mark_px", ("mark_price", "mark", "mark_px")),
            ),
            extra_extractors=(("spread", _extract_oi_spread),) if used_fast_1m else (),
        )
        _populate_aligned(
            self.fetch_funding_raw,
            (
                ("premium", ("premium",)),
                ("funding", ("funding_rate", "funding")),
            ),
            pre_seed_ms=3_600_000,
        )

        if "liq_buy_usd" in required_streams or "liq_sell_usd" in required_streams:
            if used_fast_1m:
                liq_vol_rows = self.fetch_liquidation_volume_1m(symbol, start_aligned, end_aligned)
                liq_buy, liq_sell = _aggregate_liq_volume_1m(liq_vol_rows, start_aligned, n_minutes)
            else:
                liq_rows = self.fetch_liquidations_raw(symbol, start_aligned, end_aligned)
                liq_buy, liq_sell = aggregate_liquidations_1m(liq_rows, start_aligned, n_minutes)
            cols["liq_buy_usd"] = liq_buy
            cols["liq_sell_usd"] = liq_sell

        if "force_cancels" in required_streams:
            flow_rows = self.fetch_order_flow_1m(symbol, start_aligned, end_aligned)
            cols["force_cancels"] = _aggregate_order_flow_1m(flow_rows, start_aligned, n_minutes)

        return pl.DataFrame(cols).filter(pl.col("close").is_finite())


__all__ = [
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OxArchiveClient",
]
