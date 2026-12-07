"""Pooled HTTP/1.1 cursor-paginated REST client for 0xArchive Hyperliquid / HIP-3 endpoints."""

from __future__ import annotations

import math
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Final

import httpx
import numpy as np
import polars as pl

from naughty.adapters._http import RetryPolicy, request_with_retry
from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    AdapterRequestError,
    LiquidationTick,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    filter_and_dedup_trades,
    load_env_secret,
    package_version,
    parse_liquidation_row,
    parse_ts_ms,
)
from naughty.adapters.oxarchive.ws import OXARCHIVE_API_KEY_ENV_NAMES

if TYPE_CHECKING:
    from pathlib import Path

OXARCHIVE_BASE_URL: Final[str] = "https://api.0xarchive.io"
OXARCHIVE_VERSION: Final[str] = "2026-10-01"

_CANONICAL_AUX_ORDER: Final[tuple[str, ...]] = (
    "spread",
    "buy_vol",
    "sell_vol",
    "bid_sz",
    "ask_sz",
    "l1_depth_usd",
    "oi",
    "oracle_px",
    "mark_px",
    "premium",
    "funding",
    "liq_buy_usd",
    "liq_sell_usd",
    "force_cancels",
)
OXARCHIVE_STREAMS: Final[frozenset[str]] = frozenset(_CANONICAL_AUX_ORDER)
OXARCHIVE_LIVE_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_RAW_TICK_L1_STREAMS: Final[frozenset[str]] = frozenset(
    {"bid_sz", "ask_sz", "l1_depth_usd", "buy_vol", "sell_vol"}
)
_DEFAULT_RAW_WINDOW_STREAMS: Final[frozenset[str]] = OXARCHIVE_STREAMS - frozenset(
    {"force_cancels"}
)
_ISO_TZ_SUFFIX_RE: Final[str] = r"(?:[Zz]|[+-]\d{2}:?\d{2})$"
_INT64_BOUND: Final[int] = 1 << 63
_TS_KEYS: Final[tuple[str, ...]] = ("timestamp", "timestamp_ms", "t")
_CANDLE_1M_COLS: Final[tuple[str, ...]] = (
    *_TS_KEYS,
    "open",
    "o",
    "high",
    "h",
    "low",
    "l",
    "close",
    "c",
    "volume",
    "v",
)
_LIQ_BUY_KEYS: Final[tuple[str, ...]] = ("short_usd", "short_liq_usd", "buy_usd", "liq_buy_usd")
_LIQ_SELL_KEYS: Final[tuple[str, ...]] = ("long_usd", "long_liq_usd", "sell_usd", "liq_sell_usd")
_FORCE_CANCEL_KEYS: Final[tuple[str, ...]] = ("orders_force_canceled", "force_cancels")
_OI_BID_KEYS: Final[tuple[str, ...]] = ("impact_bid_price", "impact_bid", "bid_price")
_OI_ASK_KEYS: Final[tuple[str, ...]] = ("impact_ask_price", "impact_ask", "ask_price")
_OI_SPREAD_COLS: Final[tuple[str, ...]] = (*_OI_BID_KEYS, *_OI_ASK_KEYS, "spread")


def _sanitize_scalar_cell(val: Any) -> int | float | str | None:
    """Coerce JSON scalar cells while mapping ``bool``, ``None``, and containers to ``None``."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | np.integer):
        iv = int(val)
        return iv if -_INT64_BOUND <= iv < _INT64_BOUND else float(iv)
    if isinstance(val, float | np.floating):
        return float(val)
    return val if isinstance(val, str) else None


def _row_ts_ms(row: Mapping[str, Any]) -> int | None:
    """Extract UTC epoch ms from a 0xArchive row (``timestamp``, ``timestamp_ms``, ``t``)."""
    for key in _TS_KEYS:
        raw = _sanitize_scalar_cell(row.get(key))
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, float) and not math.isfinite(raw):
            continue
        try:
            return parse_ts_ms(raw)
        except TypeError, ValueError:
            continue
    return None


def _rows_to_polars(
    rows: Sequence[Any],
    columns: Sequence[str],
) -> pl.DataFrame:
    """Project requested ``columns`` from JSON row mappings into a sanitized Polars DataFrame.

    Skips unused/arbitrary JSON metadata fields (preventing ``SchemaError`` on heterogeneous
    nested dicts/lists) and maps ``bool`` / nested container cells strictly to ``null``.
    """
    valid_rows = [r for r in rows if isinstance(r, Mapping)]
    if not valid_rows:
        return pl.DataFrame()

    unique_cols = tuple(dict.fromkeys(columns))
    series_list: list[pl.Series] = []
    sanitize = _sanitize_scalar_cell
    for col in unique_cols:
        has_value = False
        vals: list[int | float | str | None] = []
        append = vals.append
        for row in valid_rows:
            cell = sanitize(row.get(col))
            if cell is not None:
                has_value = True
            append(cell)
        if has_value:
            series_list.append(pl.Series(col, vals, strict=False))
    return pl.DataFrame(series_list) if series_list else pl.DataFrame()


def _pl_ts_ms_col(df: pl.DataFrame, col: str) -> pl.Expr | None:
    dt = df.schema.get(col)
    if dt is None or dt == pl.Null or dt == pl.Boolean:
        return None
    if dt.is_integer():
        return pl.col(col).cast(pl.Int64, strict=False)
    if dt.is_float():
        return (
            pl.when(pl.col(col).is_finite())
            .then(pl.col(col).cast(pl.Int64, strict=False))
            .otherwise(None)
        )
    s = pl.col(col).cast(pl.String).str.strip_chars()
    num_f = s.cast(pl.Float64, strict=False)
    num_i = pl.when(num_f.is_finite()).then(num_f.cast(pl.Int64, strict=False)).otherwise(None)
    with_tz = pl.when(s.str.contains(_ISO_TZ_SUFFIX_RE)).then(s).otherwise(s + "Z")
    iso_us = with_tz.str.to_datetime(time_unit="us", time_zone="UTC", strict=False).dt.epoch("us")
    iso_ms = (iso_us + pl.when(iso_us >= 0).then(500).otherwise(-500)) // 1000
    return (
        pl.when(s.str.len_bytes() > 0)
        .then(pl.coalesce([s.cast(pl.Int64, strict=False), num_i, iso_ms]))
        .otherwise(None)
    )


def _pl_ts_ms_expr(df: pl.DataFrame) -> pl.Expr:
    exprs = [e for key in _TS_KEYS if (e := _pl_ts_ms_col(df, key)) is not None]
    if not exprs:
        return pl.lit(None, dtype=pl.Int64)
    return pl.coalesce(exprs) if len(exprs) > 1 else exprs[0]


def _pl_coalesce_float(df: pl.DataFrame, *keys: str) -> pl.Expr:
    exprs: list[pl.Expr] = []
    for key in keys:
        dt = df.schema.get(key)
        if dt is None or dt == pl.Null or dt == pl.Boolean:
            continue
        if dt.is_numeric():
            exprs.append(pl.col(key).cast(pl.Float64, strict=False))
        else:
            s = pl.col(key).cast(pl.String).str.strip_chars()
            exprs.append(
                pl.when(s.str.len_bytes() > 0)
                .then(s.cast(pl.Float64, strict=False))
                .otherwise(None)
            )
    if not exprs:
        return pl.lit(math.nan, dtype=pl.Float64)
    merged = pl.coalesce(exprs) if len(exprs) > 1 else exprs[0]
    return merged.fill_null(math.nan)


def _pl_oi_spread_expr(df: pl.DataFrame) -> pl.Expr:
    imp_bid = _pl_coalesce_float(df, *_OI_BID_KEYS)
    imp_ask = _pl_coalesce_float(df, *_OI_ASK_KEYS)
    fb = _pl_coalesce_float(df, "spread")
    valid_fb = pl.when(fb.is_finite() & (fb >= 0.0)).then(fb).otherwise(math.nan)
    return (
        pl.when(imp_bid.is_finite() & imp_ask.is_finite() & (imp_bid > 0.0) & (imp_ask >= imp_bid))
        .then(imp_ask - imp_bid)
        .otherwise(valid_fb)
    )


def _aggregate_candles_1m(
    candle_rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bucket server-side 1m candle rows onto ``[start_aligned, start_aligned + n_minutes*60s)``."""
    open_px = np.full(n_minutes, np.nan, dtype=np.float64)
    high = np.full(n_minutes, np.nan, dtype=np.float64)
    low = np.full(n_minutes, np.nan, dtype=np.float64)
    close = np.full(n_minutes, np.nan, dtype=np.float64)
    volume = np.zeros(n_minutes, dtype=np.float64)
    if not candle_rows or n_minutes <= 0:
        return open_px, high, low, close, volume

    end_aligned = start_aligned + n_minutes * 60_000
    df = _rows_to_polars(candle_rows, _CANDLE_1M_COLS)
    if df.is_empty():
        return open_px, high, low, close, volume
    parsed = df.select(
        _pl_ts_ms_expr(df).alias("_tms"),
        _pl_coalesce_float(df, "open", "o").alias("_o_raw"),
        _pl_coalesce_float(df, "high", "h").alias("_h_raw"),
        _pl_coalesce_float(df, "low", "l").alias("_l_raw"),
        _pl_coalesce_float(df, "close", "c").alias("_c"),
        _pl_coalesce_float(df, "volume", "v").alias("_v_raw"),
    ).filter(
        pl.col("_tms").is_not_null()
        & (pl.col("_tms") >= start_aligned)
        & (pl.col("_tms") < end_aligned)
        & pl.col("_c").is_finite()
        & (pl.col("_c") > 0.0)
    )
    if parsed.is_empty():
        return open_px, high, low, close, volume

    o_expr = (
        pl.when(pl.col("_o_raw").is_finite() & (pl.col("_o_raw") > 0.0))
        .then(pl.col("_o_raw"))
        .otherwise(pl.col("_c"))
    )
    cleaned = (
        parsed.select(
            pl.col("_tms"),
            ((pl.col("_tms") - start_aligned) // 60_000).alias("_idx"),
            o_expr.alias("_o"),
            pl.when(pl.col("_h_raw").is_finite() & (pl.col("_h_raw") > 0.0))
            .then(pl.max_horizontal("_h_raw", o_expr, "_c"))
            .otherwise(pl.max_horizontal(o_expr, "_c"))
            .alias("_h"),
            pl.when(pl.col("_l_raw").is_finite() & (pl.col("_l_raw") > 0.0))
            .then(pl.min_horizontal("_l_raw", o_expr, "_c"))
            .otherwise(pl.min_horizontal(o_expr, "_c"))
            .alias("_l"),
            pl.col("_c"),
            pl.when(pl.col("_v_raw").is_finite() & (pl.col("_v_raw") >= 0.0))
            .then(pl.col("_v_raw"))
            .otherwise(0.0)
            .alias("_v"),
        )
        .sort("_tms", maintain_order=True)
        .unique(subset=["_tms"], keep="last", maintain_order=True)
    )
    if cleaned["_idx"].n_unique() < cleaned.height:
        cleaned = cleaned.group_by("_idx", maintain_order=True).agg(
            pl.col("_o").first(),
            pl.col("_h").max(),
            pl.col("_l").min(),
            pl.col("_c").last(),
            pl.col("_v").sum(),
        )

    idx = cleaned["_idx"].to_numpy().astype(np.intp, copy=False)
    for target_arr, col_name in (
        (open_px, "_o"),
        (high, "_h"),
        (low, "_l"),
        (close, "_c"),
        (volume, "_v"),
    ):
        target_arr[idx] = cleaned[col_name].to_numpy()
    return open_px, high, low, close, volume


def _aggregate_nonneg_1m_buckets(
    rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
    *field_key_groups: tuple[str, ...],
) -> tuple[np.ndarray, ...]:
    """Bucket server-side 1m additive non-negative fields onto ``[start_aligned, end_aligned)``."""
    outs = tuple(np.zeros(n_minutes, dtype=np.float64) for _ in field_key_groups)
    if not rows or n_minutes <= 0:
        return outs

    df = _rows_to_polars(rows, (*_TS_KEYS, *(k for grp in field_key_groups for k in grp)))
    if df.is_empty():
        return outs

    end_aligned = start_aligned + n_minutes * 60_000
    col_names = [f"_v{i}" for i in range(len(field_key_groups))]
    val_exprs = [
        pl.when((raw := _pl_coalesce_float(df, *grp)).is_finite() & (raw >= 0.0))
        .then(raw)
        .otherwise(0.0)
        .alias(cname)
        for cname, grp in zip(col_names, field_key_groups, strict=True)
    ]
    parsed = (
        df.select(_pl_ts_ms_expr(df).alias("_tms"), *val_exprs)
        .filter(
            pl.col("_tms").is_not_null()
            & (pl.col("_tms") >= start_aligned)
            & (pl.col("_tms") < end_aligned)
        )
        .sort("_tms", maintain_order=True)
        .unique(subset=["_tms"], keep="last", maintain_order=True)
        .with_columns(((pl.col("_tms") - start_aligned) // 60_000).alias("_idx"))
    )
    if parsed.is_empty():
        return outs
    if parsed["_idx"].n_unique() < parsed.height:
        parsed = parsed.group_by("_idx", maintain_order=True).agg(
            *(pl.col(cname).sum() for cname in col_names)
        )
    idx = parsed["_idx"].to_numpy().astype(np.intp, copy=False)
    for out_arr, cname in zip(outs, col_names, strict=True):
        out_arr[idx] = parsed[cname].to_numpy()
    return outs


def _empty_enriched_frame(required_streams: frozenset[str]) -> pl.DataFrame:
    """Build an empty 0-row Polars DataFrame with canonical ``fetch_enriched_window`` schema."""
    active = set(required_streams)
    if "liq_buy_usd" in active or "liq_sell_usd" in active:
        active.update(("liq_buy_usd", "liq_sell_usd"))
    schema: dict[str, pl.DataType] = {
        "ts_event": pl.Int64(),
        **dict.fromkeys(("open", "high", "low", "close", "volume"), pl.Float64()),
        **{name: pl.Float64() for name in _CANONICAL_AUX_ORDER if name in active},
    }
    return pl.DataFrame(schema=schema)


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

    def __del__(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None and not client.is_closed:
            with suppress(Exception):
                client.close()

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
        try:
            payload = resp.json()
        except ValueError as exc:
            raise AdapterRequestError(
                f"0xArchive returned malformed JSON on {path}: {resp.text[:200]}",
                status_code=resp.status_code,
                url=path,
            ) from exc
        if not isinstance(payload, Mapping):
            raise AdapterRequestError(
                f"0xArchive expected JSON object on {path}, got {type(payload).__name__}",
                status_code=resp.status_code,
                url=path,
            )
        return dict(payload)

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
        hi = int(end_ms)
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while cur <= hi if inclusive_end else cur < hi:
            params: dict[str, Any] = {"start": cur, "end": hi, "limit": limit}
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
                if not isinstance(row, Mapping):
                    continue
                tms = _row_ts_ms(row)
                if tms is not None and tms > max_ts:
                    max_ts = tms
                out.append(dict(row) if not isinstance(row, dict) else row)

            meta = res.get("meta")
            meta_map = meta if isinstance(meta, Mapping) else {}
            next_cursor = meta_map.get("next_cursor")
            has_more = meta_map.get("has_more")

            if has_more is False:
                break
            if next_cursor:
                cursor_str = str(next_cursor)
                if cursor_str in seen_cursors:
                    break
                seen_cursors.add(cursor_str)
                cursor = cursor_str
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

    def _fetch_symbol_range(
        self,
        endpoint: str,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        suffix: str = "",
        interval: str | None = None,
        limit: int = 1000,
        inclusive_end: bool = True,
    ) -> list[dict[str, Any]]:
        return self.fetch_paginated(
            self._symbol_path(endpoint, symbol, suffix),
            start_ms,
            end_ms,
            limit=limit,
            extra_params={"interval": interval} if interval is not None else None,
            inclusive_end=inclusive_end,
        )

    def fetch_trades_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self._fetch_symbol_range(
            "trades", symbol, start_ms, end_ms, limit=50_000, inclusive_end=False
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
        lo, hi = int(start_ms), int(end_ms)
        if lo > hi:
            return []
        path = self._symbol_path("orderbook", symbol, "/history")
        step_ms = max(1, int(slice_minutes)) * 60_000
        rows: list[dict[str, Any]] = []
        cur = lo - max(0, int(pre_seed_ms))
        while cur <= hi:
            nxt = min(cur + step_ms, hi)
            rows.extend(
                self.fetch_paginated(
                    path, cur, nxt, limit=1000, extra_params={"depth": 1}, inclusive_end=True
                )
            )
            cur = nxt + 1
        return rows

    def fetch_open_interest_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("openinterest", symbol, start_ms, end_ms)

    def fetch_funding_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("funding", symbol, start_ms, end_ms)

    def fetch_funding_1h(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch hourly ``:00`` funding snapshots via server-side ``interval=1h``."""
        return self._fetch_symbol_range("funding", symbol, start_ms, end_ms, interval="1h")

    def fetch_candles_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1-minute OHLCV candles via ``/candles/{sym}?interval=1m``."""
        return self._fetch_symbol_range("candles", symbol, start_ms, end_ms, interval="1m")

    def fetch_liquidation_volume_1m(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        """Fetch server-side 1m liquidation USD volume via ``/liquidations/{sym}/volume``."""
        return self._fetch_symbol_range(
            "liquidations", symbol, start_ms, end_ms, suffix="/volume", interval="1m"
        )

    def fetch_order_flow_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1m order flow (including force cancels) via ``/orders/{sym}/flow``."""
        return self._fetch_symbol_range(
            "orders", symbol, start_ms, end_ms, suffix="/flow", interval="1m"
        )

    def fetch_liquidations_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("liquidations", symbol, start_ms, end_ms)

    def fetch_liquidations_window(
        self, coin: str, start_ms: int, end_ms: int
    ) -> list[LiquidationTick]:
        """Fetch and normalize 0xArchive liquidations for ``coin`` in ``[start_ms, end_ms]``."""
        lo, hi = int(start_ms), int(end_ms)
        if lo > hi:
            return []
        ticks = [
            tick
            for row in self.fetch_liquidations_raw(coin, lo, hi)
            if (tick := parse_liquidation_row(row, default_coin=coin)) is not None
            and lo <= tick.ts_ms <= hi
        ]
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
        lo_ms, hi_ms = int(start_ms), int(end_ms)
        if hi_ms <= lo_ms:
            return _empty_enriched_frame(required_streams)

        start_aligned = (lo_ms // 60_000) * 60_000
        n_minutes = max(1, (hi_ms - start_aligned) // 60_000)
        end_aligned = start_aligned + n_minutes * 60_000
        bucket_end_ms = end_aligned - 1
        boundaries_ms = start_aligned + (np.arange(1, n_minutes + 1, dtype=np.int64) * 60_000)

        ohlcv: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        aux_cols: dict[str, np.ndarray] = {}

        if not (required_streams & _RAW_TICK_L1_STREAMS):
            candle_rows = self.fetch_candles_1m(symbol, start_aligned, bucket_end_ms)
            if candle_rows:
                cand_ohlcv = _aggregate_candles_1m(candle_rows, start_aligned, n_minutes)
                if bool(np.any(np.isfinite(cand_ohlcv[3]) & (cand_ohlcv[3] > 0.0))):
                    ohlcv = cand_ohlcv

        used_fast_1m = ohlcv is not None
        if ohlcv is None:
            ob_rows = self.fetch_orderbook_l1_raw(symbol, start_aligned, end_aligned)
            bid_px, ask_px, bid_sz, ask_sz, _cov = align_l1_orderbook_causal(ob_rows, boundaries_ms)
            close = 0.5 * (bid_px + ask_px)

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
            ohlcv = (open_px, high, low, close, volume)

            aux_cols = {
                k: arr
                for k, arr in (
                    ("spread", ask_px - bid_px),
                    ("buy_vol", buy_vol),
                    ("sell_vol", sell_vol),
                    ("bid_sz", bid_sz),
                    ("ask_sz", ask_sz),
                    ("l1_depth_usd", (bid_sz + ask_sz) * close),
                )
                if k in required_streams
            }

        open_px, high, low, close, volume = ohlcv
        base_cols: dict[str, np.ndarray] = {
            "ts_event": boundaries_ms * 1_000_000,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }

        def _populate_aligned(
            fetch_fn: Callable[[str, int, int], list[dict[str, Any]]],
            specs: Sequence[tuple[str, tuple[str, ...]]],
            *,
            pre_seed_ms: int = 600_000,
            include_oi_spread: bool = False,
        ) -> None:
            active = [(name, keys) for name, keys in specs if name in required_streams]
            want_oi_spread = include_oi_spread and ("spread" in required_streams)
            if not active and not want_oi_spread:
                return
            target_names = [name for name, _ in active] + (["spread"] if want_oi_spread else [])
            for name in target_names:
                aux_cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)

            rows = fetch_fn(symbol, start_aligned - pre_seed_ms, end_aligned)
            if not rows:
                return
            proj_cols = [
                *_TS_KEYS,
                *(k for _, keys in active for k in keys),
                *(_OI_SPREAD_COLS if want_oi_spread else ()),
            ]
            df = _rows_to_polars(rows, proj_cols)
            if df.is_empty():
                return
            select_exprs: list[pl.Expr] = [
                _pl_ts_ms_expr(df).alias("_tms"),
                *(_pl_coalesce_float(df, *keys).alias(name) for name, keys in active),
            ]
            if want_oi_spread:
                select_exprs.append(_pl_oi_spread_expr(df).alias("spread"))

            parsed = (
                df.select(select_exprs)
                .filter(pl.col("_tms").is_not_null())
                .sort("_tms", maintain_order=True)
            )
            if parsed.is_empty():
                return

            ts_sorted = parsed["_tms"].to_numpy().astype(np.int64, copy=False)
            idx = np.searchsorted(ts_sorted, boundaries_ms, side="right") - 1
            valid_mask = idx >= 0
            if np.any(valid_mask):
                valid_idx = idx[valid_mask]
                for name in target_names:
                    vals = parsed[name].to_numpy().astype(np.float64, copy=False)
                    aux_cols[name][valid_mask] = vals[valid_idx]

        _populate_aligned(
            self.fetch_open_interest_raw,
            (
                ("oi", ("open_interest", "oi")),
                ("oracle_px", ("oracle_price", "oracle", "oracle_px")),
                ("mark_px", ("mark_price", "mark", "mark_px")),
            ),
            include_oi_spread=used_fast_1m,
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
                liq_vol_rows = self.fetch_liquidation_volume_1m(
                    symbol, start_aligned, bucket_end_ms
                )
                liq_buy, liq_sell = _aggregate_nonneg_1m_buckets(
                    liq_vol_rows, start_aligned, n_minutes, _LIQ_BUY_KEYS, _LIQ_SELL_KEYS
                )
            else:
                liq_rows = self.fetch_liquidations_raw(symbol, start_aligned, bucket_end_ms)
                liq_buy, liq_sell = aggregate_liquidations_1m(liq_rows, start_aligned, n_minutes)
            aux_cols["liq_buy_usd"] = liq_buy
            aux_cols["liq_sell_usd"] = liq_sell

        if "force_cancels" in required_streams:
            flow_rows = self.fetch_order_flow_1m(symbol, start_aligned, bucket_end_ms)
            (aux_cols["force_cancels"],) = _aggregate_nonneg_1m_buckets(
                flow_rows, start_aligned, n_minutes, _FORCE_CANCEL_KEYS
            )

        ordered_cols: dict[str, np.ndarray] = {
            **base_cols,
            **{name: aux_cols[name] for name in _CANONICAL_AUX_ORDER if name in aux_cols},
        }
        return pl.DataFrame(ordered_cols).filter(
            pl.col("close").is_finite() & (pl.col("close") > 0.0)
        )


__all__ = [
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OxArchiveClient",
]
