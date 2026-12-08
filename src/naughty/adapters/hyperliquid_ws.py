"""Thread-safe Hyperliquid ``trades`` WebSocket sub-minute bar synthesizer.

Hyperliquid's native ``candle`` WebSocket only supports intervals ``>= 1m``. This module
provides:

- :class:`SynthesizedBar`: immutable closed OHLCV + USD flow bar (``quote_vol``, ``buy_vol``,
  ``sell_vol``) stamped with exact UTC ``ts_event = bucket_end_ns``.
- :class:`HyperliquidTradeBarAggregator`: pure, deterministic, strictly causal trade-to-bar
  aggregator over exact UTC ``[bucket_start_ns, bucket_end_ns)`` windows for any sub-minute
  timeframe (e.g. ``'5s'``, ``'10s'``, ``'15s'``, ``'30s'``), gracefully dropping late or
  out-of-order trades for already-closed buckets and deduplicating replayed ``tid``s.
- :class:`HyperliquidLiveTradeBarStream`: background asyncio WebSocket client subscribing to
  Hyperliquid ``trades`` with chunking, ping heartbeat, exponential-backoff reconnect, and a
  wall-clock timer flush so quiet coins emit closed bars promptly after each bucket close.
"""

import asyncio
import contextlib
import json
import logging
import math
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import websockets

from naughty.expr import parse_timeframe_ns

logger = logging.getLogger("naughty.adapters.hyperliquid_ws")

HYPERLIQUID_MAINNET_WS_URL: Final[str] = "wss://api.hyperliquid.xyz/ws"
HYPERLIQUID_TESTNET_WS_URL: Final[str] = "wss://api.hyperliquid-testnet.xyz/ws"
SUB_MINUTE_THRESHOLD_NS: Final[int] = 60 * 1_000_000_000
_MAX_TIDS_PER_BUCKET: Final[int] = 65_536


def is_sub_minute_timeframe(timeframe: str) -> bool:
    """Return ``True`` when ``timeframe`` is strictly shorter than ``1m`` (e.g. ``'5s'``)."""
    return parse_timeframe_ns(timeframe) < SUB_MINUTE_THRESHOLD_NS


@dataclass(frozen=True, slots=True)
class SynthesizedBar:
    """Closed sub-minute OHLCV + taker-flow bar synthesized from Hyperliquid ``trades``."""

    coin: str
    ts_event: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_vol: float
    buy_vol: float
    sell_vol: float
    trade_count: int = 1

    def aux_dict(self) -> dict[str, float]:
        """Return auxiliary stream values (``quote_vol``, ``buy_vol``, ``sell_vol``)."""
        return {
            "quote_vol": self.quote_vol,
            "buy_vol": self.buy_vol,
            "sell_vol": self.sell_vol,
        }


@dataclass(slots=True)
class _OpenTradeBucket:
    """Mutable accumulator for a single coin's open ``[bucket_start, bucket_end)`` window."""

    coin: str
    bucket_end_ns: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_vol: float
    buy_vol: float
    sell_vol: float
    trade_count: int = 1
    seen_tids: set[int] = field(default_factory=set)

    @classmethod
    def from_first_trade(
        cls,
        *,
        coin: str,
        bucket_end_ns: int,
        price: float,
        size: float,
        is_buy: bool,
        tid: int | None,
    ) -> _OpenTradeBucket:
        notional = price * size
        tids: set[int] = {tid} if tid is not None else set()
        return cls(
            coin=coin,
            bucket_end_ns=bucket_end_ns,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=size,
            quote_vol=notional,
            buy_vol=notional if is_buy else 0.0,
            sell_vol=0.0 if is_buy else notional,
            trade_count=1,
            seen_tids=tids,
        )

    def add_trade(self, *, price: float, size: float, is_buy: bool, tid: int | None) -> bool:
        """Fold one trade into the open bucket; return ``False`` if ``tid`` was already seen."""
        if tid is not None:
            if tid in self.seen_tids:
                return False
            if len(self.seen_tids) < _MAX_TIDS_PER_BUCKET:
                self.seen_tids.add(tid)
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price
        self.volume += size
        notional = price * size
        self.quote_vol += notional
        if is_buy:
            self.buy_vol += notional
        else:
            self.sell_vol += notional
        self.trade_count += 1
        return True

    def to_bar(self) -> SynthesizedBar:
        return SynthesizedBar(
            coin=self.coin,
            ts_event=self.bucket_end_ns,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            quote_vol=self.quote_vol,
            buy_vol=self.buy_vol,
            sell_vol=self.sell_vol,
            trade_count=self.trade_count,
        )


def _parse_side_is_buy(raw_side: Any) -> bool | None:
    if not isinstance(raw_side, str):
        return None
    norm = raw_side.strip().upper()
    if norm in ("B", "BUY"):
        return True
    if norm in ("A", "S", "SELL"):
        return False
    return None


def _parse_pos_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except TypeError, ValueError:
        return None
    return val if math.isfinite(val) and val > 0.0 else None


def _parse_opt_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    try:
        return int(raw)
    except TypeError, ValueError:
        return None


def _require_finite_float(
    value: float,
    name: str,
    *,
    min_value: float = 0.0,
    strict: bool = False,
) -> float:
    val = float("nan") if isinstance(value, bool) else float(value)
    if not math.isfinite(val) or (val <= min_value if strict else val < min_value):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be a finite float {op} {min_value}, got {value!r}")
    return val


class HyperliquidTradeBarAggregator:
    """Strictly causal UTC ``[bucket_start, bucket_end)`` trade-to-bar aggregator.

    Emits closed :class:`SynthesizedBar` objects stamped with ``ts_event = bucket_end_ns``
    whenever a coin receives a trade in a strictly newer bucket or when :meth:`flush_closed`
    advances wall-clock time past ``bucket_end_ns``. Out-of-order / late trades belonging to
    already-closed or earlier buckets are ignored without corrupting state.
    """

    def __init__(self, timeframe: str) -> None:
        self._timeframe: str = timeframe
        self._step_ns: int = parse_timeframe_ns(timeframe)
        self._open_buckets: dict[str, _OpenTradeBucket] = {}
        self._last_closed_end_ns: dict[str, int] = {}
        self._bars_emitted: int = 0
        self._trades_processed: int = 0
        self._late_trades_dropped: int = 0
        self._duplicate_trades_dropped: int = 0

    @property
    def timeframe(self) -> str:
        return self._timeframe

    @property
    def step_ns(self) -> int:
        return self._step_ns

    @property
    def bars_emitted(self) -> int:
        return self._bars_emitted

    @property
    def trades_processed(self) -> int:
        return self._trades_processed

    @property
    def late_trades_dropped(self) -> int:
        return self._late_trades_dropped

    @property
    def duplicate_trades_dropped(self) -> int:
        return self._duplicate_trades_dropped

    def _fold_trade(
        self,
        coin: str,
        px: float,
        sz: float,
        is_buy: bool,
        ts_ns: int,
        tid: int | None,
    ) -> list[SynthesizedBar]:
        bucket_end_ns = ((ts_ns // self._step_ns) + 1) * self._step_ns
        if bucket_end_ns <= self._last_closed_end_ns.get(coin, -1):
            self._late_trades_dropped += 1
            return []

        emitted: list[SynthesizedBar] = []
        cur = self._open_buckets.get(coin)
        if cur is not None:
            if bucket_end_ns < cur.bucket_end_ns:
                self._late_trades_dropped += 1
                return []
            if bucket_end_ns == cur.bucket_end_ns:
                if not cur.add_trade(price=px, size=sz, is_buy=is_buy, tid=tid):
                    self._duplicate_trades_dropped += 1
                    return []
                self._trades_processed += 1
                return []
            self._last_closed_end_ns[coin] = cur.bucket_end_ns
            self._bars_emitted += 1
            emitted.append(cur.to_bar())

        self._open_buckets[coin] = _OpenTradeBucket.from_first_trade(
            coin=coin,
            bucket_end_ns=bucket_end_ns,
            price=px,
            size=sz,
            is_buy=is_buy,
            tid=tid,
        )
        self._trades_processed += 1
        return emitted

    def ingest_trade(
        self,
        *,
        coin: str,
        price: float,
        size: float,
        side: str,
        ts_ns: int,
        tid: int | None = None,
    ) -> list[SynthesizedBar]:
        """Ingest one trade and return any closed bars triggered by bucket rollover."""
        if not (clean_coin := coin.strip()):
            return []
        px = _parse_pos_float(price)
        sz = _parse_pos_float(size)
        is_buy = _parse_side_is_buy(side)
        if px is None or sz is None or is_buy is None or isinstance(ts_ns, bool) or ts_ns < 0:
            return []
        return self._fold_trade(clean_coin, px, sz, is_buy, ts_ns, tid)

    def ingest_ws_message(self, msg: Mapping[str, Any]) -> list[SynthesizedBar]:
        """Ingest one decoded Hyperliquid WS JSON frame (``channel == 'trades'``)."""
        if msg.get("channel") != "trades":
            return []
        raw_data = msg.get("data")
        rows = (
            raw_data
            if isinstance(raw_data, list)
            else ([raw_data] if isinstance(raw_data, Mapping) else [])
        )
        if not rows:
            return []

        emitted: list[SynthesizedBar] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            coin = row.get("coin")
            time_ms = _parse_opt_int(row.get("time"))
            px = _parse_pos_float(row.get("px"))
            sz = _parse_pos_float(row.get("sz"))
            is_buy = _parse_side_is_buy(row.get("side"))
            if (
                not isinstance(coin, str)
                or not (clean_coin := coin.strip())
                or time_ms is None
                or time_ms < 0
                or px is None
                or sz is None
                or is_buy is None
            ):
                continue
            closed = self._fold_trade(
                clean_coin, px, sz, is_buy, time_ms * 1_000_000, _parse_opt_int(row.get("tid"))
            )
            if closed:
                emitted.extend(closed)
        if len(emitted) > 1:
            emitted.sort(key=lambda b: (b.ts_event, b.coin))
        return emitted

    def flush_closed(self, now_ns: int) -> list[SynthesizedBar]:
        """Emit all open buckets whose ``bucket_end_ns <= now_ns`` in causal order."""
        if not self._open_buckets:
            return []
        cutoff = now_ns if type(now_ns) is int else int(now_ns)
        due_coins = [
            coin for coin, bucket in self._open_buckets.items() if bucket.bucket_end_ns <= cutoff
        ]
        if not due_coins:
            return []
        emitted: list[SynthesizedBar] = []
        for coin in due_coins:
            bucket = self._open_buckets.pop(coin)
            self._last_closed_end_ns[coin] = bucket.bucket_end_ns
            self._bars_emitted += 1
            emitted.append(bucket.to_bar())
        if len(emitted) > 1:
            emitted.sort(key=lambda b: (b.ts_event, b.coin))
        return emitted

    def next_flush_deadline_ns(self) -> int | None:
        """Return the earliest open bucket close timestamp (ns), or ``None`` if idle."""
        if not self._open_buckets:
            return None
        return min(bucket.bucket_end_ns for bucket in self._open_buckets.values())

    def reset(self) -> None:
        """Clear all open buckets, closed-watermark state, and counters."""
        self._open_buckets.clear()
        self._last_closed_end_ns.clear()
        self._bars_emitted = 0
        self._trades_processed = 0
        self._late_trades_dropped = 0
        self._duplicate_trades_dropped = 0


class HyperliquidLiveTradeBarStream:
    """Thread-safe Hyperliquid ``trades`` WebSocket client synthesizing sub-minute bars.

    Subscribes to ``{"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}``
    for all configured coins (chunked across connections when needed), aggregates trades via
    :class:`HyperliquidTradeBarAggregator`, flushes quiet coins on a wall-clock timer after
    each bucket boundary, and buffers closed :class:`SynthesizedBar` objects retrievable via
    :meth:`drain` (and/or delivered to ``on_bar``).
    """

    def __init__(
        self,
        symbols: Sequence[str],
        *,
        timeframe: str = "5s",
        ws_url: str = HYPERLIQUID_MAINNET_WS_URL,
        max_symbols_per_ws: int = 200,
        subscribe_delay_secs: float = 0.0,
        ping_interval_secs: float = 25.0,
        flush_grace_secs: float = 0.15,
        flush_poll_secs: float = 0.1,
        reconnect_initial_secs: float = 1.0,
        reconnect_max_secs: float = 60.0,
        on_bar: Callable[[SynthesizedBar], None] | None = None,
        on_status: Callable[[str, dict[str, Any]], None] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        parse_timeframe_ns(timeframe)
        if isinstance(max_symbols_per_ws, bool) or int(max_symbols_per_ws) < 1:
            raise ValueError(
                f"max_symbols_per_ws must be a positive integer, got {max_symbols_per_ws!r}"
            )
        grace_s = _require_finite_float(flush_grace_secs, "flush_grace_secs", min_value=0.0)
        poll_s = _require_finite_float(flush_poll_secs, "flush_poll_secs", strict=True)
        reconn_init = _require_finite_float(
            reconnect_initial_secs, "reconnect_initial_secs", strict=True
        )
        reconn_max = _require_finite_float(
            reconnect_max_secs, "reconnect_max_secs", min_value=reconn_init
        )

        deduped = tuple(dict.fromkeys(str(s).strip() for s in symbols if str(s).strip()))
        self.symbols: tuple[str, ...] = deduped
        self.timeframe: str = timeframe
        self.max_symbols_per_ws: int = int(max_symbols_per_ws)
        self.chunks: tuple[tuple[str, ...], ...] = tuple(
            deduped[i : i + self.max_symbols_per_ws]
            for i in range(0, len(deduped), self.max_symbols_per_ws)
        )
        self._ws_url: str = ws_url
        self._ws_connect = ws_connect
        self._clock_ns: Callable[[], int] = clock_ns if clock_ns is not None else time.time_ns
        self._subscribe_delay_secs: float = max(0.0, float(subscribe_delay_secs))
        self._ping_interval_secs: float = max(1.0, float(ping_interval_secs))
        self._flush_grace_ns: int = round(grace_s * 1_000_000_000)
        self._flush_poll_secs: float = poll_s
        self._reconnect_initial_secs: float = reconn_init
        self._reconnect_max_secs: float = reconn_max
        self._on_bar = on_bar
        self._on_status = on_status

        self._agg_lock = threading.Lock()
        self._aggregator = HyperliquidTradeBarAggregator(timeframe)
        self._buf_lock = threading.Lock()
        self._buffer: list[SynthesizedBar] = []
        self._reconnect_count: int = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main_task: asyncio.Task[None] | None = None

    def __repr__(self) -> str:
        return (
            f"HyperliquidLiveTradeBarStream(symbols={len(self.symbols)}, "
            f"timeframe={self.timeframe!r}, chunks={len(self.chunks)}, "
            f"ws_url={self._ws_url!r}, running={self.is_running})"
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def bars_emitted(self) -> int:
        with self._agg_lock:
            return self._aggregator.bars_emitted

    @property
    def trades_processed(self) -> int:
        with self._agg_lock:
            return self._aggregator.trades_processed

    @property
    def late_trades_dropped(self) -> int:
        with self._agg_lock:
            return self._aggregator.late_trades_dropped

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def _emit_bars(self, bars: Sequence[SynthesizedBar]) -> None:
        if not bars:
            return
        with self._buf_lock:
            self._buffer.extend(bars)
        if self._on_bar is not None:
            for bar in bars:
                self._on_bar(bar)

    def flush_due(self, now_ns: int | None = None) -> list[SynthesizedBar]:
        """Flush all open buckets whose close time is ``<= (now_ns - flush_grace_ns)``."""
        cutoff = (self._clock_ns() if now_ns is None else int(now_ns)) - self._flush_grace_ns
        with self._agg_lock:
            closed = self._aggregator.flush_closed(cutoff)
        if closed:
            self._emit_bars(closed)
        return closed

    def drain(self) -> list[SynthesizedBar]:
        """Atomically drain all buffered closed bars sorted by ``(ts_event, coin)``."""
        with self._buf_lock:
            if not self._buffer:
                return []
            drained = self._buffer
            self._buffer = []
        if len(drained) > 1:
            drained.sort(key=lambda b: (b.ts_event, b.coin))
        return drained

    def start(self) -> None:
        """Start the background WebSocket worker thread streaming all configured coins."""
        if not self.chunks or self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"naughty-hl-trades-{self.timeframe}",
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
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=timeout)
            if not thread.is_alive():
                self._thread = None
            else:
                logger.warning(
                    "HyperliquidLiveTradeBarStream worker thread %r did not exit within %.2fs",
                    thread.name,
                    timeout,
                )

    def __enter__(self) -> HyperliquidLiveTradeBarStream:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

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

    async def _flush_timer_loop(self) -> None:
        """Periodically flush quiet coins once wall-clock passes ``bucket_end_ns + grace``."""
        while not self._stop_event.is_set():
            self.flush_due()
            with self._agg_lock:
                deadline = self._aggregator.next_flush_deadline_ns()
            if deadline is not None:
                rem_ns = (deadline + self._flush_grace_ns) - self._clock_ns()
                sleep_secs = max(0.01, min(self._flush_poll_secs, rem_ns / 1_000_000_000))
            else:
                sleep_secs = self._flush_poll_secs
            await asyncio.sleep(sleep_secs)

    async def _stream_all(self) -> None:
        connect_fn = self._ws_connect if self._ws_connect is not None else websockets.connect

        async def _one_conn(group: tuple[str, ...], conn_name: str) -> None:
            backoff = self._reconnect_initial_secs
            while not self._stop_event.is_set():
                try:
                    async with connect_fn(
                        self._ws_url,
                        ping_interval=20,
                        ping_timeout=20,
                    ) as ws:
                        for sym in group:
                            if self._stop_event.is_set():
                                return
                            await ws.send(
                                json.dumps(
                                    {
                                        "method": "subscribe",
                                        "subscription": {"type": "trades", "coin": sym},
                                    }
                                )
                            )
                            if self._subscribe_delay_secs > 0.0:
                                await asyncio.sleep(self._subscribe_delay_secs)

                        backoff = self._reconnect_initial_secs
                        if self._on_status is not None:
                            self._on_status(
                                conn_name,
                                {"type": "subscribed", "symbols": len(group)},
                            )

                        async def _ping(conn: Any) -> None:
                            while not self._stop_event.is_set():
                                await asyncio.sleep(self._ping_interval_secs)
                                if self._stop_event.is_set():
                                    return
                                await conn.send(json.dumps({"method": "ping"}))

                        async with asyncio.TaskGroup() as conn_tg:
                            conn_tg.create_task(_ping(ws))
                            while not self._stop_event.is_set():
                                try:
                                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                                except TimeoutError:
                                    continue
                                try:
                                    msg = json.loads(raw_msg)
                                except TypeError, ValueError:
                                    continue
                                if not isinstance(msg, Mapping):
                                    continue
                                channel = msg.get("channel")
                                if channel == "trades":
                                    with self._agg_lock:
                                        closed = self._aggregator.ingest_ws_message(msg)
                                    if closed:
                                        self._emit_bars(closed)
                                elif channel == "error" and self._on_status is not None:
                                    self._on_status(conn_name, dict(msg))
                            conn_tg.cancel()
                except asyncio.CancelledError:
                    if self._stop_event.is_set():
                        return
                    raise
                except Exception as exc:
                    self._reconnect_count += 1
                    err_repr = (
                        repr(exc.exceptions[0])
                        if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1
                        else repr(exc)
                    )
                    logger.warning(
                        "Hyperliquid trades WS %s disconnected: %s",
                        conn_name,
                        err_repr,
                    )
                    if self._on_status is not None:
                        self._on_status(
                            conn_name,
                            {"type": "disconnected", "error": err_repr},
                        )

                if not self._stop_event.is_set():
                    jitter = random.uniform(0.0, min(backoff * 0.25, 0.5))
                    await asyncio.sleep(backoff + jitter)
                    backoff = min(backoff * 2.0, self._reconnect_max_secs)

        async with asyncio.TaskGroup() as stream_tg:
            stream_tg.create_task(self._flush_timer_loop())
            for idx, group in enumerate(self.chunks):
                stream_tg.create_task(_one_conn(group, f"hl-trades-{idx}"))


__all__ = [
    "HYPERLIQUID_MAINNET_WS_URL",
    "HYPERLIQUID_TESTNET_WS_URL",
    "SUB_MINUTE_THRESHOLD_NS",
    "HyperliquidLiveTradeBarStream",
    "HyperliquidTradeBarAggregator",
    "SynthesizedBar",
    "is_sub_minute_timeframe",
]
