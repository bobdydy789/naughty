"""Shared adapter base class, causal alignment, secret loading, and tick synthesis helpers.

Design invariants:
- ZERO lookahead in every alignment step:
  * Backward alignment strictly enforces ``snap_ts_ms <= boundary_ms``.
  * Trade dedup enforces ``crossed is True`` (when enabled) and ``(trade_id, order_id)``.
- Secrets are loaded from environment variables or ``~/.env`` and NEVER logged or
  exposed in ``__repr__`` or error messages.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from nautilus_trader.model import (
    AggressorSide,
    InstrumentId,
    Price,
    Quantity,
    QuoteTick,
    TradeId,
    TradeTick,
)

from naughty.streams import (
    AUX_RESAMPLE_AGG,
    STANDARD_AUX_STREAMS,
    AdapterCapabilities,
    AdapterDataBundle,
    AdapterProtocol,
    AuxStreamUpdate,
    ResolutionLiteral,
)

NY_TZ = ZoneInfo("America/New_York")
MAX_ALLOWED_RPS = 42.0

_TF_UNIT_SECONDS: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86_400,
    "w": 604_800,
}


def timeframe_to_ns(tf: str) -> int:
    """Convert a naughty timeframe string (e.g. ``'1m'``, ``'3m'``, ``'1h'``, ``'1d'``) to ns."""
    raw = tf.strip().lower()
    if len(raw) < 2 or raw[-1] not in _TF_UNIT_SECONDS:
        raise ValueError(f"Unsupported timeframe string: {tf!r}")
    count = int(raw[:-1])
    if count <= 0:
        raise ValueError(f"Timeframe multiplier must be positive, got {tf!r}")
    return count * _TF_UNIT_SECONDS[raw[-1]] * 1_000_000_000


def load_env_secret(
    env_names: Sequence[str],
    *,
    env_file: Path | None = None,
    label: str = "API key",
) -> str:
    """Load a secret from environment variables or ``~/.env`` without exposing its value."""
    for name in env_names:
        val = os.environ.get(name, "").strip()
        if val:
            return val

    candidate = env_file if env_file is not None else (Path.home() / ".env")
    if candidate.is_file():
        name_set = set(env_names)
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            key_name = k.strip()
            key_val = v.strip().strip("'").strip('"')
            if key_name in name_set and key_val:
                return key_val

    joined = ", ".join(env_names)
    raise RuntimeError(f"Missing {label}. Set one of ({joined}) in the environment or ~/.env.")


class TokenBucket:
    """Thread-safe token-bucket rate limiter capped at ``<= max_rps``."""

    def __init__(
        self,
        rate_per_sec: float = MAX_ALLOWED_RPS,
        capacity: float = 1.0,
        *,
        max_rps: float = MAX_ALLOWED_RPS,
    ) -> None:
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.rate = min(float(rate_per_sec), float(max_rps))
        self.capacity = float(capacity)
        self._tokens = float(capacity)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        """Reserve ``tokens`` and sleep outside the lock if needed. Returns wait seconds."""
        if tokens <= 0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._tokens -= tokens
            wait = -self._tokens / self.rate if self._tokens < 0.0 else 0.0
        if wait > 0.0:
            time.sleep(wait)
        return wait


def coerce_date(value: date | datetime | str) -> date:
    """Parse ISO/YYYYMMDD date string, datetime, or date into a ``datetime.date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if len(s) == 8 and s.isdigit():
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return date.fromisoformat(s[:10])


def parse_ts_ms(val: object) -> int:
    """Parse epoch milliseconds (int/float/numeric str) or ISO-8601 timestamp into UTC ms."""
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return int(val)
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return round(dt.timestamp() * 1000)


def weeknight_session_close_ms(session_date: date, n_minutes: int = 1050) -> np.ndarray:
    """Compute exact DST-aware UTC epoch-ms minute close timestamps for a US weeknight session.

    A weeknight session labelled by its morning date ``session_date`` (Mon..Fri) runs
    from the prior calendar day ``16:00 America/New_York`` (for Monday morning, Sunday
    ``16:00 ET``) for ``n_minutes`` (1,050 minutes -> ``09:30 ET``).
    Minute ``i`` covers ``[start + i min, start + (i + 1) min]``; close ts is
    ``start + (i + 1) min``.
    """
    prior_day = session_date - timedelta(days=1)
    start_ny = datetime(prior_day.year, prior_day.month, prior_day.day, 16, 0, 0, tzinfo=NY_TZ)
    start_utc = start_ny.astimezone(UTC)
    start_ms = round(start_utc.timestamp() * 1000)
    return start_ms + (np.arange(1, n_minutes + 1, dtype=np.int64) * 60_000)


def align_series_backward(
    snap_ts_ms: np.ndarray,
    values: np.ndarray,
    boundaries_ms: np.ndarray,
) -> np.ndarray:
    """Strictly causal backward alignment: latest snapshot with ``snap_ts_ms <= boundary_ms``.

    Snapshots strictly after ``boundary_ms`` (even by ``+1 ms``) are NEVER visible.
    Returns ``np.nan`` for any boundary with no prior snapshot.
    """
    n_bounds = len(boundaries_ms)
    out = np.full(n_bounds, np.nan, dtype=np.float64)
    if len(snap_ts_ms) == 0 or n_bounds == 0:
        return out

    ts_arr = np.asarray(snap_ts_ms, dtype=np.int64)
    val_arr = np.asarray(values, dtype=np.float64)
    if len(ts_arr) != len(val_arr):
        raise ValueError("snap_ts_ms and values must have identical lengths")

    order = np.argsort(ts_arr, kind="mergesort")
    ts_sorted = ts_arr[order]
    val_sorted = val_arr[order]

    idx = np.searchsorted(ts_sorted, np.asarray(boundaries_ms, dtype=np.int64), side="right") - 1
    valid = idx >= 0
    out[valid] = val_sorted[idx[valid]]
    return out


def align_l1_orderbook_causal(
    raw_rows: Iterable[Mapping[str, Any]],
    boundaries_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly causal minute-end L1 book alignment (``snap_ts_ms <= boundary_ms``).

    Returns ``(bid_px, ask_px, bid_sz, ask_sz, fresh_minute_coverage)`` in native
    unscaled instrument coin/contract units.
    """
    bounds = np.asarray(boundaries_ms, dtype=np.int64)
    n_bounds = len(bounds)
    if n_bounds == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy(), 0.0

    by_ts: dict[int, tuple[float, float, float, float]] = {}
    for row in raw_rows:
        bids = row.get("bids") or []
        asks = row.get("asks") or []
        if not bids or not asks:
            continue
        b_px = float(bids[0]["px"])
        a_px = float(asks[0]["px"])
        if b_px <= 0.0 or a_px <= b_px:
            continue
        b_sz = float(bids[0]["sz"])
        a_sz = float(asks[0]["sz"])
        if b_sz < 0.0 or a_sz < 0.0:
            continue
        tms = parse_ts_ms(row["timestamp"])
        by_ts[tms] = (b_px, a_px, b_sz, a_sz)

    if not by_ts:
        nans = np.full(n_bounds, np.nan, dtype=np.float64)
        return nans, nans.copy(), nans.copy(), nans.copy(), 0.0

    sorted_ts = np.array(sorted(by_ts.keys()), dtype=np.int64)
    n_snaps = len(sorted_ts)
    b_px_s = np.empty(n_snaps, dtype=np.float64)
    a_px_s = np.empty(n_snaps, dtype=np.float64)
    b_sz_s = np.empty(n_snaps, dtype=np.float64)
    a_sz_s = np.empty(n_snaps, dtype=np.float64)
    for i, tms in enumerate(sorted_ts):
        bp, ap, bs, ask_s = by_ts[int(tms)]
        b_px_s[i] = bp
        a_px_s[i] = ap
        b_sz_s[i] = bs
        a_sz_s[i] = ask_s

    idx = np.searchsorted(sorted_ts, bounds, side="right") - 1
    valid = idx >= 0

    bid_px = np.full(n_bounds, np.nan, dtype=np.float64)
    ask_px = np.full(n_bounds, np.nan, dtype=np.float64)
    bid_sz = np.full(n_bounds, np.nan, dtype=np.float64)
    ask_sz = np.full(n_bounds, np.nan, dtype=np.float64)

    bid_px[valid] = b_px_s[idx[valid]]
    ask_px[valid] = a_px_s[idx[valid]]
    bid_sz[valid] = b_sz_s[idx[valid]]
    ask_sz[valid] = a_sz_s[idx[valid]]

    fresh = np.zeros(n_bounds, dtype=bool)
    if valid.any():
        matched_ts = sorted_ts[idx[valid]]
        fresh[valid] = matched_ts > (bounds[valid] - 60_000)
    coverage = float(fresh.mean())
    return bid_px, ask_px, bid_sz, ask_sz, coverage


def filter_and_dedup_trades(
    raw_rows: Iterable[Mapping[str, Any]],
    start_ms: int,
    end_ms: int,
    *,
    require_crossed: bool = True,
) -> pl.DataFrame:
    """Filter raw trades to ``[start_ms, end_ms)``, enforce ``crossed is True``, and
    deduplicate strictly on ``(trade_id, order_id)``.
    """
    seen: set[tuple[int, int]] = set()
    ts_list: list[int] = []
    side_list: list[str] = []
    price_list: list[float] = []
    size_list: list[float] = []
    tid_list: list[str] = []

    for row in raw_rows:
        if require_crossed and row.get("crossed") is not True:
            continue
        tms = parse_ts_ms(row["timestamp"])
        if not (start_ms <= tms < end_ms):
            continue
        tid = int(row["trade_id"])
        oid = int(row["order_id"])
        dedup_key = (tid, oid)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        ts_list.append(tms)
        side_list.append(str(row["side"]))
        price_list.append(float(row["price"]))
        size_list.append(float(row["size"]))
        tid_list.append(f"{tid}-{oid}")

    if not ts_list:
        return pl.DataFrame(
            schema={
                "ts_ms": pl.Int64,
                "side": pl.String,
                "price": pl.Float64,
                "size": pl.Float64,
                "trade_id": pl.String,
            }
        )

    return pl.DataFrame(
        {
            "ts_ms": ts_list,
            "side": side_list,
            "price": price_list,
            "size": size_list,
            "trade_id": tid_list,
        }
    ).sort("ts_ms", maintain_order=True)


def aggregate_trades_to_1m(
    trades_df: pl.DataFrame,
    start_ms: int,
    n_minutes: int,
    close: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate filtered trades into 1m ``(high, low, buy_vol, sell_vol, volume)`` arrays."""
    close_arr = np.asarray(close, dtype=np.float64)
    if trades_df.is_empty():
        zeros = np.zeros(n_minutes, dtype=np.float64)
        return close_arr.copy(), close_arr.copy(), zeros, zeros.copy(), zeros.copy()

    ts_arr = trades_df["ts_ms"].to_numpy()
    bar_idx = ((ts_arr - start_ms) // 60_000).astype(np.intp)
    price = trades_df["price"].to_numpy().astype(np.float64, copy=False)
    size = trades_df["size"].to_numpy().astype(np.float64, copy=False)
    side = trades_df["side"].to_numpy()
    is_buy = side == "B"
    is_sell = side == "A"

    buy = np.bincount(bar_idx, weights=np.where(is_buy, size, 0.0), minlength=n_minutes).astype(
        np.float64
    )
    sell = np.bincount(bar_idx, weights=np.where(is_sell, size, 0.0), minlength=n_minutes).astype(
        np.float64
    )
    volume = np.bincount(bar_idx, weights=size, minlength=n_minutes).astype(np.float64)

    raw_hi = np.full(n_minutes, -np.inf, dtype=np.float64)
    raw_lo = np.full(n_minutes, np.inf, dtype=np.float64)
    np.maximum.at(raw_hi, bar_idx, price)
    np.minimum.at(raw_lo, bar_idx, price)
    high = np.where(np.isfinite(raw_hi), np.fmax(raw_hi, close_arr), close_arr)
    low = np.where(np.isfinite(raw_lo), np.fmin(raw_lo, close_arr), close_arr)
    return high, low, buy, sell, volume


def aggregate_liquidations_1m(
    liq_rows: Iterable[Mapping[str, Any]],
    start_ms: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bucket liquidation notional USD into strictly causal 1-minute bars ``[start_ms, end_ms)``."""
    end_ms = start_ms + n_minutes * 60_000
    liq_buy = np.zeros(n_minutes, dtype=np.float64)
    liq_sell = np.zeros(n_minutes, dtype=np.float64)
    for row in liq_rows:
        tms = parse_ts_ms(row["timestamp"])
        if not (start_ms <= tms < end_ms):
            continue
        idx = (tms - start_ms) // 60_000
        notional = float(row.get("price") or 0.0) * float(row.get("size") or 0.0)
        side = str(row.get("side") or "")
        if side == "B":
            liq_buy[idx] += notional
        elif side == "A":
            liq_sell[idx] += notional
    return liq_buy, liq_sell


def resample_enriched_bars(df_1m: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    """Causally resample 1-minute enriched Polars bars to ``timeframe`` (e.g. ``'3m'``, ``'1h'``).

    Preserves exact bar-close timestamp alignment (``ts_event`` = last minute close in bucket):
    - ``open``: first
    - ``high``: max
    - ``low``: min
    - ``close``: last
    - ``volume`` and additive flow streams (``buy_vol``, ``sell_vol``, ``liq_*``): sum
    - state/snapshot streams (``oi``, ``premium``, ``funding``, ``spread``, ``bid_sz``,
      ``ask_sz``, ``l1_depth_usd``, ``oracle_px``, ``mark_px``): last
    """
    tf = timeframe.strip().lower()
    if df_1m.is_empty() or tf == "1m":
        return df_1m

    step_ns = timeframe_to_ns(tf)
    one_min_ns = 60_000_000_000
    if step_ns < one_min_ns:
        raise ValueError(f"Cannot resample 1m bars to finer timeframe {timeframe!r}")
    if step_ns == one_min_ns:
        return df_1m

    # Each 1m row has close timestamp ts_event; its bar open is (ts_event - 1m).
    # Bucketing by (ts_event - 1m) // step_ns ensures e.g. 16:01, 16:02, 16:03 -> 16:03 bucket!
    bucket_col = "_naughty_bucket"
    work = df_1m.sort("ts_event").with_columns(
        ((pl.col("ts_event").cast(pl.Int64) - one_min_ns) // step_ns).alias(bucket_col)
    )

    aggs: list[pl.Expr] = [
        pl.col("ts_event").last().alias("ts_event"),
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
    ]
    handled = {"ts_event", "open", "high", "low", "close", "volume", bucket_col}
    for col in df_1m.columns:
        if col in handled:
            continue
        agg_mode = AUX_RESAMPLE_AGG.get(col, "last")
        if agg_mode == "sum":
            aggs.append(pl.col(col).sum().alias(col))
        else:
            aggs.append(pl.col(col).last().alias(col))

    return work.group_by(bucket_col, maintain_order=True).agg(aggs).drop(bucket_col)


def synthesize_ticks_from_bars(
    df: pl.DataFrame,
    instrument_id: InstrumentId,
    *,
    price_precision: int = 2,
    size_precision: int = 4,
) -> list[QuoteTick | TradeTick]:
    """Deterministically synthesize causal Nautilus ``QuoteTick`` + ``TradeTick`` streams
    from enriched OHLCV + L1 bar data for ``resolution='tick'`` backtests.

    Every tick timestamp lies strictly inside or at the bar close ``ts_event`` so
    zero lookahead is introduced and resting limit / ``post_only`` fills execute
    realistically against intrabar bid/ask quotes and trade prints.
    """
    if df.is_empty():
        return []

    ts_arr = df["ts_event"].to_numpy().astype(np.int64, copy=False)
    o_arr = df["open"].to_numpy().astype(np.float64, copy=False)
    h_arr = df["high"].to_numpy().astype(np.float64, copy=False)
    l_arr = df["low"].to_numpy().astype(np.float64, copy=False)
    c_arr = df["close"].to_numpy().astype(np.float64, copy=False)
    v_arr = df["volume"].to_numpy().astype(np.float64, copy=False)

    has_spread = "spread" in df.columns
    has_bid_sz = "bid_sz" in df.columns
    has_ask_sz = "ask_sz" in df.columns
    spread_arr = (
        df["spread"].to_numpy().astype(np.float64, copy=False)
        if has_spread
        else np.zeros(len(df), dtype=np.float64)
    )
    bid_sz_arr = (
        df["bid_sz"].to_numpy().astype(np.float64, copy=False)
        if has_bid_sz
        else np.ones(len(df), dtype=np.float64)
    )
    ask_sz_arr = (
        df["ask_sz"].to_numpy().astype(np.float64, copy=False)
        if has_ask_sz
        else np.ones(len(df), dtype=np.float64)
    )

    min_tick = 10.0 ** (-price_precision)
    min_qty = 10.0 ** (-size_precision)
    out: list[QuoteTick | TradeTick] = []

    for i in range(len(df)):
        ts_close = int(ts_arr[i])
        o_px = float(o_arr[i])
        h_px = float(h_arr[i])
        l_px = float(l_arr[i])
        c_px = float(c_arr[i])
        if not (np.isfinite(c_px) and c_px > 0.0):
            continue

        half_sp = float(spread_arr[i]) * 0.5 if np.isfinite(spread_arr[i]) else 0.0
        half_sp = max(half_sp, min_tick * 0.5)
        b_sz = float(bid_sz_arr[i]) if np.isfinite(bid_sz_arr[i]) and bid_sz_arr[i] > 0.0 else 1.0
        a_sz = float(ask_sz_arr[i]) if np.isfinite(ask_sz_arr[i]) and ask_sz_arr[i] > 0.0 else 1.0
        b_qty = Quantity(max(b_sz, min_qty), size_precision)
        a_qty = Quantity(max(a_sz, min_qty), size_precision)

        vol = float(v_arr[i]) if np.isfinite(v_arr[i]) and v_arr[i] > 0.0 else min_qty
        leg_qty = Quantity(max(vol * 0.25, min_qty), size_precision)

        # Causal intrabar path: open -> (low, high) or (high, low) -> close, all <= ts_close.
        if c_px >= o_px:
            path = (
                (ts_close - 3_000_000, o_px, AggressorSide.BUY),
                (ts_close - 2_000_000, l_px, AggressorSide.SELL),
                (ts_close - 1_000_000, h_px, AggressorSide.BUY),
                (ts_close, c_px, AggressorSide.BUY),
            )
        else:
            path = (
                (ts_close - 3_000_000, o_px, AggressorSide.SELL),
                (ts_close - 2_000_000, h_px, AggressorSide.BUY),
                (ts_close - 1_000_000, l_px, AggressorSide.SELL),
                (ts_close, c_px, AggressorSide.SELL),
            )

        for step_idx, (t_ns, px, aggr) in enumerate(path):
            if not (np.isfinite(px) and px > 0.0):
                continue
            bid_val = max(min_tick, px - half_sp)
            ask_val = max(bid_val + min_tick, px + half_sp)
            out.append(
                QuoteTick(
                    instrument_id=instrument_id,
                    bid_price=Price(bid_val, price_precision),
                    ask_price=Price(ask_val, price_precision),
                    bid_size=b_qty,
                    ask_size=a_qty,
                    ts_event=t_ns,
                    ts_init=t_ns,
                )
            )
            out.append(
                TradeTick(
                    instrument_id=instrument_id,
                    price=Price(px, price_precision),
                    size=leg_qty,
                    aggressor_side=aggr,
                    trade_id=TradeId(f"syn-{i}-{step_idx}"),
                    ts_event=t_ns,
                    ts_init=t_ns,
                )
            )

    return out


class BaseAdapter:
    """Base implementation of ``AdapterProtocol`` with explicit capability metadata."""

    _name: str = "base"

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> AdapterCapabilities:
        raise NotImplementedError

    def can_provide_symbol(self, symbol: str) -> bool:
        caps = self.capabilities()
        if caps.symbols is None:
            return True
        return symbol in caps.symbols

    def load_backtest(
        self,
        plan: Any,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        return None


__all__ = [
    "MAX_ALLOWED_RPS",
    "NY_TZ",
    "STANDARD_AUX_STREAMS",
    "AdapterCapabilities",
    "AdapterDataBundle",
    "AdapterProtocol",
    "AuxStreamUpdate",
    "BaseAdapter",
    "ResolutionLiteral",
    "TokenBucket",
    "aggregate_liquidations_1m",
    "aggregate_trades_to_1m",
    "align_l1_orderbook_causal",
    "align_series_backward",
    "coerce_date",
    "filter_and_dedup_trades",
    "load_env_secret",
    "parse_ts_ms",
    "resample_enriched_bars",
    "synthesize_ticks_from_bars",
    "timeframe_to_ns",
    "weeknight_session_close_ms",
]
