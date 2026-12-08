"""Thread-safe live 0xArchive WebSocket liquidation stream with symbol chunking & reconnect."""

import asyncio
import contextlib
import json
import logging
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import websockets

from naughty.adapters.base import (
    AdapterAuthError,
    LiquidationSide,
    LiquidationTick,
    load_env_secret,
    parse_liquidation_row,
)

logger = logging.getLogger("naughty.adapters.oxarchive.ws")

OXARCHIVE_WS_URL: Final[str] = "wss://api.0xarchive.io/ws"
OXARCHIVE_API_KEY_ENV_NAMES: Final[tuple[str, ...]] = (
    "0XA_API_KEY",
    "OXA_API_KEY",
    "OXARCHIVE_API_KEY",
)

# Backward-compatible internal alias.
_parse_liquidation_row = parse_liquidation_row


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
        key_state = "configured" if self._api_key is not None and self._api_key else "env-lazy"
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
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=timeout)
            if not thread.is_alive():
                self._thread = None
            else:
                logger.warning(
                    "OxArchiveLiveLiquidationStream worker thread %r did not exit within %.2fs",
                    thread.name,
                    timeout,
                )

    def __enter__(self) -> OxArchiveLiveLiquidationStream:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def _resolve_api_key(self) -> str:
        if self._api_key is not None and self._api_key:
            return self._api_key
        try:
            return load_env_secret(
                OXARCHIVE_API_KEY_ENV_NAMES,
                env_file=self._env_file,
                label="0xArchive API key",
            )
        except AdapterAuthError:
            if self._ws_connect is not None:
                return ""
            raise

    @staticmethod
    def _redact_error(exc: BaseException, key: str) -> str:
        if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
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
        connect_fn = self._ws_connect if self._ws_connect is not None else websockets.connect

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

                        async with asyncio.TaskGroup() as conn_tg:
                            conn_tg.create_task(_ping(ws))
                            while not self._stop_event.is_set():
                                try:
                                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                                except TimeoutError:
                                    continue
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
                                        tick = parse_liquidation_row(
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
                            conn_tg.cancel()
                except asyncio.CancelledError:
                    if self._stop_event.is_set():
                        return
                    raise
                except Exception as exc:
                    redacted = self._redact_error(exc, key)
                    logger.warning(
                        "OxArchive WS %s disconnected: %s",
                        conn_name,
                        redacted,
                    )
                    if self._on_status is not None:
                        self._on_status(
                            conn_name,
                            {
                                "type": "disconnected",
                                "error": redacted,
                            },
                        )

                if not self._stop_event.is_set():
                    jitter = random.uniform(0.0, min(backoff * 0.25, 0.5))
                    await asyncio.sleep(backoff + jitter)
                    backoff = min(backoff * 2.0, self._reconnect_max_secs)

        async with asyncio.TaskGroup() as stream_tg:
            for idx, group in enumerate(self.chunks):
                stream_tg.create_task(_one_conn(group, f"oxa-{idx}"))


__all__ = [
    "OXARCHIVE_API_KEY_ENV_NAMES",
    "OXARCHIVE_WS_URL",
    "LiquidationSide",
    "LiquidationTick",
    "OxArchiveLiveLiquidationStream",
    "parse_liquidation_row",
]
