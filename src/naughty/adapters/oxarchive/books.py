"""Pure causal 0xArchive liquidation/trigger book parsers and scalar reductions.

Matches ``perp-barbell`` (``oxa-sleeves``) downstream fuel (±1.5% band) and
pending trigger skew (±2.0% band) formulas with zero lookahead.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal
lazy import bisect

lazy import numpy as np

from naughty.adapters.base import extract_ts_ms, parse_nonneg_float, parse_pos_float

BOOK_MAX_STALE_MS: Final[int] = 30 * 60_000
DEFAULT_FUEL_BAND_PCT: Final[float] = 0.015
DEFAULT_TRIGGER_SKEW_BAND_PCT: Final[float] = 0.02

_SNAP_TS_KEYS: Final[tuple[str, ...]] = (
    "snapshot_ts_ms",
    "snapshot_ts",
    "timestamp_ms",
    "ts_ms",
    "timestamp",
    "t",
)


@dataclass(frozen=True, slots=True)
class LiqBookLevel:
    """One price bucket in a 0xArchive liquidation-levels snapshot."""

    price: float
    long_notional: float
    short_notional: float


@dataclass(frozen=True, slots=True)
class LiqBookSnapshot:
    """Normalized liquidation-levels book snapshot."""

    snapshot_ts_ms: int | None
    levels: tuple[LiqBookLevel, ...] = ()
    mid_price: float = 0.0


@dataclass(frozen=True, slots=True)
class TriggerBookLevel:
    """One price bucket in a 0xArchive pending-trigger-levels snapshot."""

    price_bucket: float
    bid_size: float
    ask_size: float


@dataclass(frozen=True, slots=True)
class TriggerBookSnapshot:
    """Normalized pending-trigger-levels book snapshot."""

    snapshot_ts_ms: int | None
    mid_price: float = 0.0
    levels: tuple[TriggerBookLevel, ...] = ()


def _is_valid_price(val: float) -> bool:
    return math.isfinite(val) and val > 0.0


def _parse_book_levels[T](
    raw: Any,
    *,
    now_ms: int | None,
    max_stale_ms: int | None,
    parse_level: Callable[[Mapping[str, Any]], T | None],
) -> tuple[int | None, tuple[T, ...]] | None:
    if not isinstance(raw, Mapping):
        return None
    ts_ms = extract_ts_ms(raw, _SNAP_TS_KEYS)
    if (
        now_ms is not None
        and max_stale_ms is not None
        and ts_ms is not None
        and (now_ms - ts_ms) > max_stale_ms
    ):
        return None
    raw_levels = raw.get("levels")
    if not isinstance(raw_levels, Sequence) or isinstance(raw_levels, (str, bytes)):
        return ts_ms, ()
    levels = tuple(
        lvl
        for item in raw_levels
        if isinstance(item, Mapping) and (lvl := parse_level(item)) is not None
    )
    return ts_ms, levels


def _parse_liq_level(item: Mapping[str, Any]) -> LiqBookLevel | None:
    if (px := parse_pos_float(item.get("price"))) is None:
        return None
    return LiqBookLevel(
        price=px,
        long_notional=parse_nonneg_float(item.get("long_notional")),
        short_notional=parse_nonneg_float(item.get("short_notional")),
    )


def _parse_trigger_level(item: Mapping[str, Any]) -> TriggerBookLevel | None:
    if (pb := parse_pos_float(item.get("price_bucket"))) is None:
        return None
    return TriggerBookLevel(
        price_bucket=pb,
        bid_size=parse_nonneg_float(item.get("bid_size")),
        ask_size=parse_nonneg_float(item.get("ask_size")),
    )


def parse_liq_book_snapshot(
    raw: Any,
    *,
    now_ms: int | None = None,
    max_stale_ms: int | None = None,
) -> LiqBookSnapshot | None:
    """Parse one raw 0xArchive ``/liquidations/{sym}/levels`` snapshot dict."""
    parsed = _parse_book_levels(
        raw, now_ms=now_ms, max_stale_ms=max_stale_ms, parse_level=_parse_liq_level
    )
    if parsed is None:
        return None
    ts_ms, levels = parsed
    mid_px = parse_nonneg_float(raw.get("mid_price") or raw.get("mark_price"))
    return LiqBookSnapshot(snapshot_ts_ms=ts_ms, levels=levels, mid_price=mid_px)


def parse_trigger_book_snapshot(
    raw: Any,
    *,
    now_ms: int | None = None,
    max_stale_ms: int | None = None,
) -> TriggerBookSnapshot | None:
    """Parse one raw 0xArchive ``/orders/{sym}/trigger-levels`` snapshot dict."""
    parsed = _parse_book_levels(
        raw, now_ms=now_ms, max_stale_ms=max_stale_ms, parse_level=_parse_trigger_level
    )
    if parsed is None:
        return None
    ts_ms, levels = parsed
    return TriggerBookSnapshot(
        snapshot_ts_ms=ts_ms,
        mid_price=parse_nonneg_float(raw.get("mid_price")),
        levels=levels,
    )


def compute_downstream_fuel(
    liq_book: LiqBookSnapshot | None,
    trigger_book: TriggerBookSnapshot | None,
    direction: Literal[1, -1],
    ref_price: float,
    band_pct: float = DEFAULT_FUEL_BAND_PCT,
) -> float:
    """Compute USD liquidation + net pending stop-trigger fuel within ``band_pct`` downstream."""
    if not _is_valid_price(ref_price):
        return 0.0

    upper = ref_price * (1.0 + band_pct)
    lower = ref_price * (1.0 - band_pct)
    fuel_usd = 0.0

    if liq_book is not None:
        for lvl in liq_book.levels:
            p = lvl.price
            if direction == 1 and ref_price < p <= upper:
                fuel_usd += lvl.short_notional
            elif direction == -1 and lower <= p < ref_price:
                fuel_usd += lvl.long_notional

    if trigger_book is not None and trigger_book.levels:
        mid = trigger_book.mid_price if trigger_book.mid_price > 0.0 else ref_price
        lo_trig = max(mid, ref_price)
        hi_trig = min(mid, ref_price)
        for lvl in trigger_book.levels:
            p = lvl.price_bucket
            if direction == 1 and lo_trig < p <= upper:
                fuel_usd += max(0.0, lvl.bid_size - lvl.ask_size) * p
            elif direction == -1 and lower <= p < hi_trig:
                fuel_usd += max(0.0, lvl.ask_size - lvl.bid_size) * p

    return fuel_usd


def compute_trigger_skew(
    trigger_book: TriggerBookSnapshot | None,
    band_pct: float = DEFAULT_TRIGGER_SKEW_BAND_PCT,
) -> float:
    """Compute normalized net stop-trigger skew in ``[-1, +1]`` within ``+-band_pct`` of mid."""
    if trigger_book is None or not _is_valid_price(trigger_book.mid_price):
        return 0.0

    mid = trigger_book.mid_price
    upper = mid * (1.0 + band_pct)
    lower = mid * (1.0 - band_pct)
    up_stops = 0.0
    dn_stops = 0.0
    for lvl in trigger_book.levels:
        pb = lvl.price_bucket
        if mid < pb <= upper:
            up_stops += max(0.0, lvl.bid_size - lvl.ask_size) * pb
        elif lower <= pb < mid:
            dn_stops += max(0.0, lvl.ask_size - lvl.bid_size) * pb
    total = up_stops + dn_stops
    return (up_stops - dn_stops) / total if total > 0.0 else 0.0


def align_books_causal(
    boundaries_ms: np.ndarray,
    ref_prices: np.ndarray,
    liq_snapshots: Sequence[LiqBookSnapshot],
    trigger_snapshots: Sequence[TriggerBookSnapshot],
    *,
    max_stale_ms: int = BOOK_MAX_STALE_MS,
    fuel_band_pct: float = DEFAULT_FUEL_BAND_PCT,
    skew_band_pct: float = DEFAULT_TRIGGER_SKEW_BAND_PCT,
    compute_fuel: bool = True,
    compute_skew: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally reduce historical liquidation & trigger book snapshots onto bar close boundaries.

    Strictly enforces ``snapshot_ts_ms <= bar_close_ms`` and ``(bar_close_ms - snapshot_ts_ms)
    <= max_stale_ms``. Returns ``(fuel_up_usd, fuel_dn_usd, trigger_skew_2pct)``.
    """
    n = len(boundaries_ms)
    fuel_up = np.zeros(n, dtype=np.float64)
    fuel_dn = np.zeros(n, dtype=np.float64)
    trig_skew = np.zeros(n, dtype=np.float64)
    if n == 0 or (not compute_fuel and not compute_skew):
        return fuel_up, fuel_dn, trig_skew

    liq_by_ts = {s.snapshot_ts_ms: s for s in liq_snapshots if s.snapshot_ts_ms is not None}
    trig_by_ts = {s.snapshot_ts_ms: s for s in trigger_snapshots if s.snapshot_ts_ms is not None}
    liq_ts = sorted(liq_by_ts)
    trig_ts = sorted(trig_by_ts)
    if not liq_ts and not trig_ts:
        return fuel_up, fuel_dn, trig_skew

    liq_ordered = [liq_by_ts[t] for t in liq_ts]
    trig_ordered = [trig_by_ts[t] for t in trig_ts]
    skew_cache: dict[int, float] = {}

    bounds_list = np.asarray(boundaries_ms, dtype=np.int64).tolist()
    px_list = np.asarray(ref_prices, dtype=np.float64).tolist()

    for i, (ts_close, px) in enumerate(zip(bounds_list, px_list, strict=True)):
        lb: LiqBookSnapshot | None = None
        if compute_fuel and liq_ts:
            l_idx = bisect.bisect_right(liq_ts, ts_close) - 1
            if l_idx >= 0 and (ts_close - liq_ts[l_idx]) <= max_stale_ms:
                lb = liq_ordered[l_idx]

        tb: TriggerBookSnapshot | None = None
        if trig_ts:
            t_idx = bisect.bisect_right(trig_ts, ts_close) - 1
            if t_idx >= 0 and (ts_close - trig_ts[t_idx]) <= max_stale_ms:
                tb = trig_ordered[t_idx]
                if compute_skew:
                    if t_idx not in skew_cache:
                        skew_cache[t_idx] = compute_trigger_skew(tb, skew_band_pct)
                    trig_skew[i] = skew_cache[t_idx]

        if compute_fuel and ((lb is not None and lb.levels) or (tb is not None and tb.levels)):
            fuel_up[i] = compute_downstream_fuel(lb, tb, 1, px, fuel_band_pct)
            fuel_dn[i] = compute_downstream_fuel(lb, tb, -1, px, fuel_band_pct)

    return fuel_up, fuel_dn, trig_skew


__all__ = [
    "BOOK_MAX_STALE_MS",
    "DEFAULT_FUEL_BAND_PCT",
    "DEFAULT_TRIGGER_SKEW_BAND_PCT",
    "LiqBookLevel",
    "LiqBookSnapshot",
    "TriggerBookLevel",
    "TriggerBookSnapshot",
    "align_books_causal",
    "compute_downstream_fuel",
    "compute_trigger_skew",
    "parse_liq_book_snapshot",
    "parse_trigger_book_snapshot",
]
