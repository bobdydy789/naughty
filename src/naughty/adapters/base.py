"""Shared adapter base class, error hierarchy, causal alignment, secrets, and tick synthesis.

Design invariants:
- ZERO lookahead in every alignment step:
  * Backward alignment strictly enforces ``snap_ts_ms <= boundary_ms``.
  * Trade dedup enforces ``crossed is True`` (when enabled) and ``(trade_id, order_id)``.
- Secrets are loaded from environment variables or ``~/.env`` and NEVER logged or
  exposed in ``__repr__`` or error messages.
"""

import math
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo
lazy import importlib.metadata
lazy from collections.abc import Iterable, Mapping, Sequence

lazy import numpy as np
lazy import polars as pl
lazy from nautilus_trader.model import (
    FIXED_PRECISION,
    AggressorSide,
    InstrumentId,
    QuoteTick,
    TradeId,
    TradeTick,
)

from naughty.expr import InvalidExprError, NaughtyError, parse_timeframe_ns
from naughty.streams import (
    AUX_RESAMPLE_AGG,
    STANDARD_AUX_STREAMS,
    AdapterCapabilities,
    AdapterDataBundle,
    AdapterProtocol,
    AuxStreamUpdate,
    ResolutionLiteral,
)
lazy from naughty.strategy import StrategyPlan

NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
MAX_ALLOWED_RPS: Final[float] = 42.0
_FALLBACK_VERSION: Final[str] = "0.4.3"


class AdapterError(NaughtyError):
    """Base exception for all naughty data/venue adapter failures."""


class AdapterAuthError(AdapterError, RuntimeError):
    """Missing or invalid credentials required by an adapter.

    Subclasses both ``AdapterError`` and ``RuntimeError`` for backward compatibility.
    """


class AdapterRequestError(AdapterError, RuntimeError):
    """HTTP or transport failure raised by a network-backed adapter.

    Subclasses both ``AdapterError`` and ``RuntimeError`` for backward compatibility.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


class LiquidationSide(StrEnum):
    """Side of the liquidated position (matching 0xArchive / Hyperliquid conventions)."""

    LONG = "long"
    SHORT = "short"


type LiquidationSideLiteral = LiquidationSide | Literal["long", "short"]


@dataclass(frozen=True, slots=True)
class LiquidationTick:
    """Normalized liquidation tick.

    Side convention (matching ``aggregate_liquidations_1m``):
    - ``side == LiquidationSide.SHORT`` (``"short"``): forced buy closing a short
      -> ``liq_buy_usd``.
    - ``side == LiquidationSide.LONG`` (``"long"``): forced sell closing a long
      -> ``liq_sell_usd``.
    """

    ts_ms: int
    coin: str
    side: LiquidationSideLiteral
    usd: float

    def __post_init__(self) -> None:
        if not isinstance(self.side, LiquidationSide):
            object.__setattr__(self, "side", LiquidationSide(self.side))


def package_version() -> str:
    """Return the installed ``naughty`` package version with a safe fallback."""
    try:
        return importlib.metadata.version("naughty")
    except importlib.metadata.PackageNotFoundError:
        return _FALLBACK_VERSION


def is_tradfi_reference_symbol(symbol: str) -> bool:
    """Return ``True`` for TradFi index/futures reference tickers (e.g. ``^VIX``, ``NQ=F``)."""
    return symbol.startswith("^") or "=F" in symbol


def timeframe_to_ns(tf: str) -> int:
    """Convert a naughty timeframe string (e.g. ``'1m'``, ``'3m'``, ``'1h'``, ``'1d'``) to ns."""
    try:
        return parse_timeframe_ns(tf.strip().lower())
    except InvalidExprError as exc:
        raise ValueError(f"Unsupported timeframe string: {tf!r}") from exc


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
        for raw_line in candidate.read_text().splitlines():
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
    raise AdapterAuthError(f"Missing {label}. Set one of ({joined}) in the environment or ~/.env.")


class TokenBucket:
    """Thread-safe token-bucket rate limiter capped at ``<= max_rps``."""

    __slots__ = ("_last", "_lock", "_tokens", "capacity", "rate")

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


def parse_finite_float(raw: Any) -> float | None:
    """Parse ``raw`` into a finite float, rejecting ``None``, ``bool``, and non-finite values."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except TypeError, ValueError, OverflowError:
        return None
    return val if math.isfinite(val) else None


def parse_pos_float(raw: Any) -> float | None:
    """Parse ``raw`` into a strictly positive finite float, or ``None``."""
    val = parse_finite_float(raw)
    return val if val is not None and val > 0.0 else None


def parse_nonneg_float(raw: Any, default: float = 0.0) -> float:
    """Parse ``raw`` into a non-negative finite float, falling back to ``default``."""
    val = parse_finite_float(raw)
    return val if val is not None and val >= 0.0 else default


def require_finite_float(
    value: float,
    name: str,
    *,
    min_value: float = 0.0,
    strict: bool = False,
) -> float:
    """Validate that ``value`` is a non-bool finite float satisfying ``>`` or ``>= min_value``."""
    val = parse_finite_float(value)
    if val is None or (val <= min_value if strict else val < min_value):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be a finite float {op} {min_value}, got {value!r}")
    return val


def coerce_row_list(raw_data: Any) -> list[Any]:
    """Normalize a JSON payload ``data`` field (list, single mapping, or empty) into a list."""
    if isinstance(raw_data, list):
        return raw_data
    return [raw_data] if isinstance(raw_data, Mapping) else []


def extract_ts_ms(row: Mapping[str, Any], keys: Sequence[str]) -> int | None:
    """Extract the first valid UTC epoch-ms timestamp from ``row`` across ``keys``."""
    for key in keys:
        val = row.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, str) and not val.strip():
            continue
        if isinstance(val, float) and not math.isfinite(val):
            continue
        if not isinstance(val, (int, float, str, np.integer, np.floating)):
            continue
        try:
            return parse_ts_ms(val)
        except TypeError, ValueError:
            continue
    return None


def sort_and_dedup_ts(df: pl.DataFrame, col: str = "ts_event") -> pl.DataFrame:
    """Sort and deduplicate ``df`` by ``col`` (keep last), skipping work when already clean."""
    if df.height <= 1:
        return df
    out = df if df[col].is_sorted() else df.sort(col, maintain_order=True)
    if out[col].n_unique() < out.height:
        out = out.unique(subset=[col], keep="last", maintain_order=True)
    return out


def compute_impact_spread_bps(
    impact_bid: float,
    impact_ask: float,
    *,
    mid_px: float = math.nan,
    mark_px: float = math.nan,
) -> float:
    """Compute round-trip L2 impact spread in bps: ``(ask - bid) / ref * 1e4``.

    Reference price ``ref`` prefers ``mid_px > 0``, else ``mark_px > 0``, else ``0.5*(bid+ask)``.
    """
    if not (
        math.isfinite(impact_bid)
        and math.isfinite(impact_ask)
        and impact_bid > 0.0
        and impact_ask >= impact_bid
    ):
        return math.nan
    if math.isfinite(mid_px) and mid_px > 0.0:
        ref = mid_px
    elif math.isfinite(mark_px) and mark_px > 0.0:
        ref = mark_px
    else:
        ref = 0.5 * (impact_bid + impact_ask)
    if not (math.isfinite(ref) and ref > 0.0):
        return math.nan
    spread_bps = (impact_ask - impact_bid) / ref * 1e4
    return spread_bps if math.isfinite(spread_bps) else math.nan


def coerce_date(value: date | datetime | str) -> date:
    """Parse ISO/YYYYMMDD date string, datetime, or date into a ``datetime.date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    return date.fromisoformat(s[:10])


def parse_ts_ms(val: object) -> int:
    """Parse epoch milliseconds (int/float/numeric str) or ISO-8601 timestamp into UTC ms."""
    if isinstance(val, bool):
        raise TypeError(f"Expected timestamp int/float/str, got bool: {val!r}")
    if isinstance(val, (int, float, np.integer, np.floating)):
        return int(val)
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return round(dt.timestamp() * 1000)


def parse_liquidation_row(
    row: Mapping[str, Any],
    *,
    default_coin: str | None = None,
) -> LiquidationTick | None:
    """Parse one REST or WebSocket liquidation payload into a ``LiquidationTick``."""
    raw_coin = row.get("symbol") or row.get("coin") or default_coin
    if raw_coin is None or not str(raw_coin).strip():
        return None
    coin = str(raw_coin).strip()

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
    raw_side = str(row.get("side") or "").strip().lower()
    if "long" in direction or pos_side == "long":
        side = LiquidationSide.LONG
    elif "short" in direction or pos_side == "short":
        side = LiquidationSide.SHORT
    elif raw_side in ("a", "sell", "long"):
        side = LiquidationSide.LONG
    elif raw_side in ("b", "buy", "short"):
        side = LiquidationSide.SHORT
    else:
        return None

    return LiquidationTick(ts_ms=ts_ms, coin=coin, side=side, usd=usd)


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

    if ts_arr.size > 1 and not bool(np.all(ts_arr[1:] >= ts_arr[:-1])):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr, val_arr = ts_arr[order], val_arr[order]

    idx = np.searchsorted(ts_arr, np.asarray(boundaries_ms, dtype=np.int64), side="right") - 1
    valid = idx >= 0
    out[valid] = val_arr[idx[valid]]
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
    _parse_ts = parse_ts_ms
    for row in raw_rows:
        bids = row.get("bids")
        asks = row.get("asks")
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
        raw_ts = row["timestamp"]
        tms = raw_ts if type(raw_ts) is int else _parse_ts(raw_ts)
        by_ts[tms] = (b_px, a_px, b_sz, a_sz)

    if not by_ts:
        nans = np.full(n_bounds, np.nan, dtype=np.float64)
        return nans, nans.copy(), nans.copy(), nans.copy(), 0.0

    sorted_keys = sorted(by_ts)
    sorted_ts = np.array(sorted_keys, dtype=np.int64)
    snaps = np.array([by_ts[tms] for tms in sorted_keys], dtype=np.float64)

    idx = np.searchsorted(sorted_ts, bounds, side="right") - 1
    valid = idx >= 0

    aligned = np.full((n_bounds, 4), np.nan, dtype=np.float64)
    aligned[valid] = snaps[idx[valid]]
    bid_px, ask_px, bid_sz, ask_sz = (aligned[:, j].copy() for j in range(4))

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
    _parse_ts = parse_ts_ms
    prev_ts = -1 << 62
    is_sorted = True

    for row in raw_rows:
        if require_crossed and row.get("crossed") is not True:
            continue
        raw_ts = row["timestamp"]
        tms = raw_ts if type(raw_ts) is int else _parse_ts(raw_ts)
        if not (start_ms <= tms < end_ms):
            continue
        tid = int(row["trade_id"])
        oid = int(row["order_id"])
        dedup_key = (tid, oid)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        if tms < prev_ts:
            is_sorted = False
        prev_ts = tms
        ts_list.append(tms)
        side_list.append(str(row["side"]))
        price_list.append(float(row["price"]))
        size_list.append(float(row["size"]))
        tid_list.append(f"{tid}-{oid}")

    out_df = pl.DataFrame(
        {
            "ts_ms": ts_list,
            "side": side_list,
            "price": price_list,
            "size": size_list,
            "trade_id": tid_list,
        },
        schema={
            "ts_ms": pl.Int64,
            "side": pl.String,
            "price": pl.Float64,
            "size": pl.Float64,
            "trade_id": pl.String,
        },
    )
    return out_df if is_sorted else out_df.sort("ts_ms", maintain_order=True)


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
        tick = parse_liquidation_row(row, default_coin="_")
        if tick is None or not (start_ms <= tick.ts_ms < end_ms):
            continue
        idx = (tick.ts_ms - start_ms) // 60_000
        if tick.side == LiquidationSide.SHORT:
            liq_buy[idx] += tick.usd
        else:
            liq_sell[idx] += tick.usd
    return liq_buy, liq_sell


_MIN_NS: Final[int] = 60_000_000_000
_HOUR_NS: Final[int] = 3_600_000_000_000
_DAY_NS: Final[int] = 86_400 * 1_000_000_000
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS


def resample_enriched_bars(
    df_1m: pl.DataFrame,
    timeframe: str,
    *,
    source_timeframe: str = "1m",
    drop_incomplete: bool = False,
) -> pl.DataFrame:
    """Causally resample close-timestamped enriched bars to a coarser ``timeframe``.

    Preserves exact bar-close alignment (Monday-anchored UTC buckets for ``*w``),
    summing ``volume`` / ``funding_settlement`` / additive ``AUX_RESAMPLE_AGG`` streams
    and taking ``last`` for state streams. Completed buckets stamp exact ``bucket_close``;
    ``drop_incomplete=True`` drops leading/trailing partial edge buckets.
    """
    src_tf, tgt_tf = source_timeframe.strip().lower(), timeframe.strip().lower()
    src_ns, tgt_ns = timeframe_to_ns(src_tf), timeframe_to_ns(tgt_tf)
    if tgt_ns < src_ns:
        raise ValueError(f"Cannot resample {src_tf!r} bars to finer timeframe {timeframe!r}")
    if df_1m.is_empty() or tgt_ns == src_ns:
        return df_1m

    sorted_df = (
        df_1m if df_1m.height <= 1 or df_1m["ts_event"].is_sorted() else df_1m.sort("ts_event")
    )
    first_open_ns = int(sorted_df["ts_event"][0]) - src_ns
    last_close_ns = int(sorted_df["ts_event"][-1])

    origin_ns = _MONDAY_EPOCH_OFFSET_NS if tgt_tf.endswith("w") else 0
    bucket_col = "_naughty_bucket"
    work = sorted_df.with_columns(
        ((pl.col("ts_event").cast(pl.Int64) - origin_ns - 1) // tgt_ns).alias(bucket_col)
    )

    aggs: list[pl.Expr] = [
        pl.col("ts_event").last().alias("_last_ts"),
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
    ]
    handled = {"ts_event", "open", "high", "low", "close", "volume", bucket_col}
    for col in sorted_df.columns:
        if col in handled:
            continue
        agg = AUX_RESAMPLE_AGG.get(col, "last")
        c = pl.col(col)
        aggs.append(
            (c.sum() if agg == "sum" else c.mean() if agg == "mean" else c.last()).alias(col)
        )

    grouped = work.group_by(bucket_col, maintain_order=True).agg(aggs)
    bucket_close_expr = (pl.col(bucket_col) + 1) * tgt_ns + origin_ns
    if drop_incomplete:
        grouped = grouped.filter(
            ((bucket_close_expr - tgt_ns) >= first_open_ns) & (bucket_close_expr <= last_close_ns)
        )
        ts_expr = bucket_close_expr.cast(pl.Int64).alias("ts_event")
    else:
        ts_expr = (
            pl.when(bucket_close_expr <= last_close_ns)
            .then(bucket_close_expr)
            .otherwise(pl.col("_last_ts"))
            .cast(pl.Int64)
            .alias("ts_event")
        )

    return grouped.with_columns(ts_expr).select([c for c in sorted_df.columns if c != bucket_col])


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
    if (
        isinstance(price_precision, bool)
        or isinstance(size_precision, bool)
        or not (0 <= price_precision <= FIXED_PRECISION and 0 <= size_precision <= FIXED_PRECISION)
    ):
        raise ValueError(
            f"price_precision ({price_precision!r}) and size_precision ({size_precision!r}) "
            f"must be integers in [0, {FIXED_PRECISION}]"
        )
    if df.is_empty():
        return []

    def _col_f64(name: str, fill: float = 0.0) -> np.ndarray:
        if name in df.columns:
            return df[name].to_numpy().astype(np.float64, copy=False)
        return np.full(len(df), fill, dtype=np.float64)

    ts_list = df["ts_event"].to_numpy().astype(np.int64, copy=False).tolist()
    o_list = _col_f64("open").tolist()
    h_list = _col_f64("high").tolist()
    l_list = _col_f64("low").tolist()
    c_list = _col_f64("close").tolist()
    v_arr = _col_f64("volume")
    spread_arr = _col_f64("spread", 0.0)
    bid_sz_arr = _col_f64("bid_sz", 1.0)
    ask_sz_arr = _col_f64("ask_sz", 1.0)

    min_tick = 10.0 ** (-price_precision)
    min_qty = 10.0 ** (-size_precision)
    half_sp_list = np.maximum(
        np.where(np.isfinite(spread_arr), spread_arr * 0.5, 0.0), min_tick * 0.5
    ).tolist()
    b_sz_list = np.maximum(
        np.where(np.isfinite(bid_sz_arr) & (bid_sz_arr > 0.0), bid_sz_arr, 1.0), min_qty
    ).tolist()
    a_sz_list = np.maximum(
        np.where(np.isfinite(ask_sz_arr) & (ask_sz_arr > 0.0), ask_sz_arr, 1.0), min_qty
    ).tolist()
    leg_list = np.maximum(
        np.where(np.isfinite(v_arr) & (v_arr > 0.0), v_arr, min_qty) * 0.25, min_qty
    ).tolist()

    out: list[QuoteTick | TradeTick] = []
    append = out.append
    isfinite = math.isfinite
    floor = math.floor
    trade_id_cls = TradeId
    aggr_buy, aggr_sell = AggressorSide.BUY, AggressorSide.SELL

    p_scale = float(10**price_precision)
    p_raw_mult = 10 ** (FIXED_PRECISION - price_precision)
    s_scale = float(10**size_precision)
    s_raw_mult = 10 ** (FIXED_PRECISION - size_precision)
    qt_from_raw = QuoteTick.from_raw
    tt_from_raw = TradeTick.from_raw

    for i, (ts_close, o_px, h_px, l_px, c_px, half_sp) in enumerate(
        zip(ts_list, o_list, h_list, l_list, c_list, half_sp_list, strict=True)
    ):
        if not (isfinite(c_px) and c_px > 0.0):
            continue
        if c_px >= o_px:
            m1, a1, m2, a2, a_oc = l_px, aggr_sell, h_px, aggr_buy, aggr_buy
        else:
            m1, a1, m2, a2, a_oc = h_px, aggr_buy, l_px, aggr_sell, aggr_sell
        steps = (
            (ts_close - 3_000_000, o_px, a_oc),
            (ts_close - 2_000_000, m1, a1),
            (ts_close - 1_000_000, m2, a2),
            (ts_close, c_px, a_oc),
        )

        b_raw = int(floor(b_sz_list[i] * s_scale + 0.5)) * s_raw_mult
        a_raw = int(floor(a_sz_list[i] * s_scale + 0.5)) * s_raw_mult
        leg_raw = int(floor(leg_list[i] * s_scale + 0.5)) * s_raw_mult
        for step_idx, (t_ns, px, aggr) in enumerate(steps):
            if not (isfinite(px) and px > 0.0):
                continue
            bid_val = max(min_tick, px - half_sp)
            ask_val = max(bid_val + min_tick, px + half_sp)
            tid = trade_id_cls(f"syn-{i}-{step_idx}")
            append(
                qt_from_raw(
                    instrument_id,
                    int(floor(bid_val * p_scale + 0.5)) * p_raw_mult,
                    int(floor(ask_val * p_scale + 0.5)) * p_raw_mult,
                    price_precision,
                    price_precision,
                    b_raw,
                    a_raw,
                    size_precision,
                    size_precision,
                    t_ns,
                    t_ns,
                )
            )
            append(
                tt_from_raw(
                    instrument_id,
                    int(floor(px * p_scale + 0.5)) * p_raw_mult,
                    price_precision,
                    leg_raw,
                    size_precision,
                    aggr,
                    tid,
                    t_ns,
                    t_ns,
                )
            )

    return out


class BaseAdapter(ABC):
    """Abstract base implementation of ``AdapterProtocol`` with explicit capability metadata."""

    _name: str = "base"

    @property
    def name(self) -> str:
        return self._name

    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        """Return static capability metadata for strategy planning and validation."""

    def can_provide_symbol(self, symbol: str) -> bool:
        caps = self.capabilities()
        if caps.symbols is None:
            return True
        return symbol in caps.symbols

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe, symbols, start, end
        return None


__all__ = [
    "MAX_ALLOWED_RPS",
    "NY_TZ",
    "STANDARD_AUX_STREAMS",
    "AdapterAuthError",
    "AdapterCapabilities",
    "AdapterDataBundle",
    "AdapterError",
    "AdapterProtocol",
    "AdapterRequestError",
    "AuxStreamUpdate",
    "BaseAdapter",
    "LiquidationSide",
    "LiquidationTick",
    "ResolutionLiteral",
    "TokenBucket",
    "aggregate_liquidations_1m",
    "aggregate_trades_to_1m",
    "align_l1_orderbook_causal",
    "align_series_backward",
    "coerce_date",
    "filter_and_dedup_trades",
    "is_tradfi_reference_symbol",
    "load_env_secret",
    "package_version",
    "parse_liquidation_row",
    "parse_ts_ms",
    "resample_enriched_bars",
    "synthesize_ticks_from_bars",
    "timeframe_to_ns",
    "weeknight_session_close_ms",
]
