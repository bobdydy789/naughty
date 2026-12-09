"""Thread-safe live 0xArchive WebSocket liquidation stream with symbol chunking & reconnect."""

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from naughty.adapters._ws import _ChunkedWsStream
from naughty.adapters.base import (
    AdapterAuthError,
    LiquidationSide,
    LiquidationTick,
    coerce_row_list,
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


class OxArchiveLiveLiquidationStream(_ChunkedWsStream):
    """Thread-safe live 0xArchive WebSocket liquidation stream with symbol chunking & reconnect.

    Connects to ``wss://api.0xarchive.io/ws`` (chunking subscriptions into groups of at most
    ``max_symbols_per_ws`` symbols per WebSocket connection), parses each liquidation event into
    a ``LiquidationTick``, buffers ticks in a thread-safe queue retrievable via ``drain()``, and
    optionally invokes ``on_tick(tick)``.
    """

    _log_label = "OxArchive WS"
    _conn_prefix = "oxa"
    _ping_payload = frozendict({"op": "ping"})
    _logger = logger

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
        super().__init__(
            symbols,
            ws_url=ws_url,
            max_symbols_per_ws=max_symbols_per_ws,
            subscribe_delay_secs=(
                float(subscribe_delay_secs)
                if subscribe_delay_secs is not None
                else (0.0 if ws_connect is not None else 1.2)
            ),
            ping_interval_secs=ping_interval_secs,
            reconnect_initial_secs=reconnect_initial_secs,
            reconnect_max_secs=reconnect_max_secs,
            on_status=on_status,
            ws_connect=ws_connect,
        )
        self._api_key = api_key
        self._env_file = Path(env_file) if env_file is not None else None
        self._on_tick = on_tick

        self._lock = threading.Lock()
        self._buffer: list[LiquidationTick] = []

    def __repr__(self) -> str:
        # NEVER expose API key in repr or logs!
        key_state = "configured" if self._api_key else "env-lazy"
        return (
            f"OxArchiveLiveLiquidationStream(symbols={len(self.symbols)}, "
            f"chunks={len(self.chunks)}, ws_url={self._ws_url!r}, "
            f"api_key=<{key_state}>, running={self.is_running})"
        )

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

    def _thread_name(self) -> str:
        return "naughty-oxarchive-liq-ws"

    def _resolve_api_key(self) -> str:
        if self._api_key:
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

    def _prepare_session(self) -> tuple[dict[str, Any], str]:
        key = self._resolve_api_key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return {"additional_headers": headers}, key

    def _subscribe_payload(self, symbol: str) -> dict[str, Any]:
        return {"op": "subscribe", "channel": "liquidations", "symbol": symbol}

    def _handle_message(self, conn_name: str, msg: Mapping[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "data" and msg.get("channel") == "liquidations":
            fallback_coin = msg.get("symbol") or msg.get("coin")
            default_coin = str(fallback_coin) if fallback_coin is not None else None
            for row in coerce_row_list(msg.get("data")):
                if isinstance(row, Mapping):
                    tick = parse_liquidation_row(row, default_coin=default_coin)
                    if tick is not None:
                        self.push(tick)
        elif mtype in ("error", "gap_detected", "subscribed") and self._on_status is not None:
            self._on_status(conn_name, dict(msg))


__all__ = [
    "OXARCHIVE_API_KEY_ENV_NAMES",
    "OXARCHIVE_WS_URL",
    "LiquidationSide",
    "LiquidationTick",
    "OxArchiveLiveLiquidationStream",
    "parse_liquidation_row",
]
