"""Synchronized ``ts_event`` bar coalescing barrier FSM."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from naughty.compiler._primitives import _cancel_timer_if_active, _is_timeframe_boundary

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from nautilus_trader.common import Clock, TimeEvent


class BarrierPhase(StrEnum):
    """Explicit state of the ``ts_event`` synchronized bar coalescing barrier."""

    IDLE = "idle"
    COLLECTING = "collecting"
    FLUSHED = "flushed"


@dataclass(frozen=True, slots=True)
class FlushBatch:
    """Coalesced ``(tf_idx, sym_idx) -> (open, high, low, close, volume)`` batch at ``ts_event``."""

    ts_event: int
    bars: dict[tuple[int, int], tuple[float, float, float, float, float]]
    present_tf_mask: int = -1


@dataclass(slots=True)
class BarrierContext:
    """Explicit mutable state context for ``BarrierFSM``."""

    phase: BarrierPhase = BarrierPhase.IDLE
    active_ts_event: int = -1
    last_flushed_ts_event: int = -1
    first_arrival_ns: int = 0
    alert_name: str | None = None
    expected_feeds: set[tuple[int, int]] | frozenset[tuple[int, int]] = field(default_factory=set)
    buffered_bars: dict[tuple[int, int], tuple[float, float, float, float, float]] = field(
        default_factory=dict
    )
    matched_expected: int = 0
    present_tf_mask: int = 0


class BarrierFSM:
    """Explicit ``match/case`` state machine coalescing coincident ``on_bar`` updates."""

    __slots__ = (
        "_base_expected",
        "_base_tf_idx",
        "_expected_by_mask",
        "_expected_counts",
        "_has_htf",
        "_incomplete_ts",
        "_is_live",
        "_sync_grace_ns",
        "_tf_ns",
        "_tf_sym_indices",
        "ctx",
        "late_bars",
    )

    def __init__(
        self,
        *,
        tf_ns: tuple[int, ...],
        base_tf_idx: int,
        num_symbols: int,
        sync_grace_ms: int,
        is_live: bool = False,
        tf_sym_indices: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        self._tf_ns = tf_ns
        self._base_tf_idx = base_tf_idx
        self._sync_grace_ns = sync_grace_ms * 1_000_000
        self._is_live = is_live
        self._tf_sym_indices = (
            tf_sym_indices
            if tf_sym_indices is not None
            else tuple(tuple(range(num_symbols)) for _ in tf_ns)
        )
        self._has_htf = len(tf_ns) > 1
        self._base_expected: frozenset[tuple[int, int]] = frozenset()
        self._expected_by_mask: dict[int, frozenset[tuple[int, int]]] = {}
        self._incomplete_ts: frozenset[int] | None = None
        self._expected_counts: Mapping[int, int] | None = None
        self._rebuild_expected_caches()
        self.ctx = BarrierContext()
        self.late_bars = 0

    def _rebuild_expected_caches(self) -> None:
        self._base_expected = frozenset(
            (self._base_tf_idx, sym_i) for sym_i in self._tf_sym_indices[self._base_tf_idx]
        )
        self._expected_by_mask.clear()
        self._expected_by_mask[1 << self._base_tf_idx] = self._base_expected

    @property
    def is_live(self) -> bool:
        return self._is_live

    def set_live_mode(self, is_live: bool) -> None:
        self._is_live = is_live

    def set_tf_sym_indices(self, tf_sym_indices: tuple[tuple[int, ...], ...]) -> None:
        """Restrict expected barrier feeds (e.g. live mode excluding non-subscribed ref feeds)."""
        self._tf_sym_indices = tf_sym_indices
        self._rebuild_expected_caches()

    def set_incomplete_ts(self, incomplete_ts: frozenset[int] | None) -> None:
        """Hint exact backtest timestamps with missing feeds so complete steps skip Rust timers."""
        self._incomplete_ts = incomplete_ts

    def set_expected_counts(self, counts_by_ts: Mapping[int, int] | None) -> None:
        """Optional fallback hint for non-precomputed backtests."""
        self._expected_counts = counts_by_ts

    def _compute_expected_feeds(self, ts_event: int) -> frozenset[tuple[int, int]]:
        if not self._has_htf:
            return self._base_expected
        mask = 1 << self._base_tf_idx
        base_idx = self._base_tf_idx
        for tf_i, ns in enumerate(self._tf_ns):
            if tf_i != base_idx and _is_timeframe_boundary(ts_event, ns):
                mask |= 1 << tf_i
        cached = self._expected_by_mask.get(mask)
        if cached is not None:
            return cached
        expected = frozenset(
            (tf_i, sym_i)
            for tf_i in range(len(self._tf_ns))
            if (mask >> tf_i) & 1
            for sym_i in self._tf_sym_indices[tf_i]
        )
        self._expected_by_mask[mask] = expected
        return expected

    def _cancel_active_timer(self, clock: Clock) -> None:
        name = self.ctx.alert_name
        if name is not None:
            self.ctx.alert_name = None
            _cancel_timer_if_active(clock, name)

    def _can_skip_backtest_timer(self, ts_event: int, expected_len: int) -> bool:
        if self._is_live:
            return False
        inc = self._incomplete_ts
        if inc is not None:
            return ts_event not in inc
        counts = self._expected_counts
        if counts is not None and not self._has_htf:
            return counts.get(ts_event, 0) == expected_len
        return False

    def _start_collecting(
        self,
        *,
        tf_idx: int,
        sym_idx: int,
        ts_event: int,
        ohlcv: tuple[float, float, float, float, float],
        now_ns: int,
        clock: Clock,
        alert_cb: Callable[[TimeEvent], None],
    ) -> FlushBatch | None:
        ctx = self.ctx
        ctx.phase = BarrierPhase.COLLECTING
        ctx.active_ts_event = ts_event
        ctx.first_arrival_ns = now_ns
        expected = self._compute_expected_feeds(ts_event)
        ctx.expected_feeds = expected
        buf = ctx.buffered_bars
        buf.clear()
        key = (tf_idx, sym_idx)
        buf[key] = ohlcv
        ctx.present_tf_mask = 1 << tf_idx
        matched = 1 if key in expected else 0
        ctx.matched_expected = matched

        if matched == len(expected):
            return self._transition_to_flushed()

        if self._is_live and self._sync_grace_ns == 0:
            return self._transition_to_flushed()

        if self._can_skip_backtest_timer(ts_event, len(expected)):
            ctx.alert_name = None
            return None

        alert_name = f"naughty_flush_{ts_event}"
        alert_ns = now_ns + self._sync_grace_ns if self._is_live else max(ts_event + 1, now_ns + 1)
        if alert_name in clock.timer_names():
            clock.cancel_timer(alert_name)
        clock.set_time_alert_ns(alert_name, alert_ns, alert_cb)
        ctx.alert_name = alert_name
        return None

    def _transition_to_flushed(self) -> FlushBatch:
        ctx = self.ctx
        ts = ctx.active_ts_event
        batch = FlushBatch(
            ts_event=ts,
            bars=dict(ctx.buffered_bars),
            present_tf_mask=ctx.present_tf_mask,
        )
        ctx.buffered_bars.clear()
        ctx.expected_feeds = frozenset()
        ctx.matched_expected = 0
        ctx.present_tf_mask = 0
        ctx.last_flushed_ts_event = ts
        ctx.alert_name = None
        ctx.phase = BarrierPhase.FLUSHED
        return batch

    def on_bar(
        self,
        *,
        tf_idx: int,
        sym_idx: int,
        ts_event: int,
        ohlcv: tuple[float, float, float, float, float],
        now_ns: int,
        clock: Clock,
        alert_cb: Callable[[TimeEvent], None],
    ) -> tuple[FlushBatch, ...]:
        """Ingest one bar event and return zero, one, or two ready ``FlushBatch`` items."""
        ctx = self.ctx
        if ts_event <= ctx.last_flushed_ts_event:
            self.late_bars += 1
            return ()

        phase = ctx.phase
        if phase is BarrierPhase.IDLE or phase is BarrierPhase.FLUSHED:
            batch = self._start_collecting(
                tf_idx=tf_idx,
                sym_idx=sym_idx,
                ts_event=ts_event,
                ohlcv=ohlcv,
                now_ns=now_ns,
                clock=clock,
                alert_cb=alert_cb,
            )
            return (batch,) if batch is not None else ()

        # BarrierPhase.COLLECTING
        if ts_event < ctx.active_ts_event:
            self.late_bars += 1
            return ()
        if ts_event > ctx.active_ts_event:
            self._cancel_active_timer(clock)
            first_batch = self._transition_to_flushed()
            second_batch = self._start_collecting(
                tf_idx=tf_idx,
                sym_idx=sym_idx,
                ts_event=ts_event,
                ohlcv=ohlcv,
                now_ns=now_ns,
                clock=clock,
                alert_cb=alert_cb,
            )
            if second_batch is not None:
                return (first_batch, second_batch)
            return (first_batch,)

        key = (tf_idx, sym_idx)
        buf = ctx.buffered_bars
        is_new = key not in buf
        buf[key] = ohlcv
        ctx.present_tf_mask |= 1 << tf_idx
        if is_new and key in ctx.expected_feeds:
            ctx.matched_expected += 1
        if ctx.matched_expected == len(ctx.expected_feeds):
            self._cancel_active_timer(clock)
            return (self._transition_to_flushed(),)
        return ()

    def on_alert(self, alert_name: str, clock: Clock) -> FlushBatch | None:
        """Handle scheduled flush alert event."""
        if self.ctx.alert_name != alert_name:
            return None
        return self.flush_pending(clock)

    def flush_pending(self, clock: Clock) -> FlushBatch | None:
        """Flush any pending ``COLLECTING`` batch on strategy stop."""
        if self.ctx.phase is not BarrierPhase.COLLECTING:
            return None
        self._cancel_active_timer(clock)
        return self._transition_to_flushed()

    def reset(self) -> None:
        self.ctx = BarrierContext()
        self.late_bars = 0
