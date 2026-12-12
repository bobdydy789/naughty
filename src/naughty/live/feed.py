"""trade-gw desired-position WebSocket signal feed.

Hosts a local WebSocket endpoint broadcasting ``desired_position`` intents in the JSON
shape consumed by trade-gw's signal mapper (``internal/signals/mapper.go``), so a paper
session can drive a real trade-gw account while naughty never places exchange orders.

Invariants: idempotent state replay in strictly ascending ``source_seq`` order,
monotonic ``seq``/``source_seq`` with per-start ``source_epoch``, and transport-only
ownership (``account`` is optional and usually routed in trade-gw).
"""

import logging
import math
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, Self, get_args, runtime_checkable
lazy import asyncio
lazy import base64
lazy import concurrent.futures
lazy import contextlib
lazy import ipaddress
lazy import json
lazy import re
lazy import secrets
lazy import threading
lazy import time
lazy from collections.abc import Callable, Mapping
lazy from datetime import UTC, datetime
lazy from decimal import Decimal
lazy from http import HTTPStatus
lazy from urllib.parse import urlsplit

lazy from rich import box
lazy from rich.console import Console
lazy from rich.table import Table
lazy from websockets.asyncio.server import ServerConnection, serve
lazy from websockets.exceptions import ConnectionClosed
lazy from websockets.http11 import Request, Response

logger = logging.getLogger(__name__)

type TargetModeLiteral = Literal["qty", "notional_usd", "equity_pct"]
type ExecStyleLiteral = Literal["market", "passive_join", "chase_limit"]

_TARGET_MODES: Final[frozenset[str]] = frozenset(get_args(TargetModeLiteral.__value__))
_EXEC_STYLES: Final[frozenset[str]] = frozenset(get_args(ExecStyleLiteral.__value__))
_LIFECYCLE_TIMEOUT_SECS: Final[float] = 5.0


def _dumps(payload: object) -> str:
    return json.dumps(payload, separators=(",", ":"))


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        raise TypeError(f"{name} must be a finite number, got {value!r}.")
    try:
        out = float(value)
    except OverflowError:
        out = math.inf
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    return 0.0 if out == 0.0 else out


def _opt_finite(value: object, name: str, *, positive: bool = False) -> float | None:
    return None if value is None else _finite(value, name, positive=positive)


def _int_in_range(value: object, name: str, lo: int, hi: int | None = None) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < lo
        or (hi is not None and value > hi)
    ):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be an int {bound}, got {value!r}.")
    return value


def _validate_choice(value: object, name: str, allowed: frozenset[str]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}.")


def _non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not (cleaned := value.strip()):
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return cleaned


def _opt_str(value: object, name: str) -> str | None:
    return None if value is None else _non_empty_str(value, name)


def _validate_advertise_url(value: object) -> str | None:
    if value is None:
        return None
    cleaned = _non_empty_str(value, "advertise_url")
    with contextlib.suppress(ValueError):
        parsed = urlsplit(cleaned)
        if parsed.scheme in {"ws", "wss"} and parsed.hostname:
            return cleaned
    raise ValueError(f"advertise_url must be a ws:// or wss:// URL with a host, got {value!r}.")


def _format_ws_host(host: str) -> str:
    try:
        addr = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return f"[{host}]" if ":" in host and not host.startswith("[") else host
    if addr.version == 6:
        return "[::1]" if addr.is_unspecified else f"[{addr}]"
    return "127.0.0.1" if addr.is_unspecified else str(addr)


def _iso_utc_ns(ts_ns: int) -> str:
    seconds, remainder = divmod(ts_ns, 1_000_000_000)
    try:
        stamp = datetime.fromtimestamp(seconds, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S")
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"ts_ns is out of supported datetime range: {ts_ns!r}.") from exc
    return f"{stamp}.{remainder:09d}Z"


@runtime_checkable
class SignalFeedProtocol(Protocol):
    """Minimal transport contract consumed by ``nt.paper(..., signal_feed=...)``."""

    @property
    def is_running(self) -> bool: ...

    @property
    def url(self) -> str: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def publish_many(
        self,
        targets: Mapping[str, float],
        *,
        prices: Mapping[str, float] | None = None,
        ts_ns: int | None = None,
    ) -> int: ...


class _DisconnectGuardState(StrEnum):
    """Explicit client-disconnect grace-timer FSM state of ``TradeGwSignalFeed``."""

    IDLE = "idle"
    CONNECTED = "connected"
    GRACE_PERIOD = "grace_period"
    TIMED_OUT = "timed_out"


class TradeGwSignalFeed:
    """Thread-safe WebSocket server broadcasting trade-gw ``desired_position`` intents.

    trade-gw's ``ws_client`` signal source connects *out* to this endpoint, so naughty
    hosts and trade-gw subscribes. Pass ``account=None`` (default) to let trade-gw's
    per-account signal routing choose the destination in its dashboard.
    """

    __slots__ = (
        "_account",
        "_advertise_url",
        "_announce",
        "_auth_token",
        "_bound_port",
        "_client_count",
        "_clients",
        "_disconnect_flatten_after_ms",
        "_disconnect_state",
        "_disconnect_timer",
        "_exec_style",
        "_host",
        "_latest",
        "_lifecycle_lock",
        "_lock",
        "_loop",
        "_max_notional_usd",
        "_max_queue",
        "_on_disconnect_timeout",
        "_ping_interval",
        "_ping_timeout",
        "_port",
        "_seq",
        "_source_epoch",
        "_stop_async",
        "_strategy",
        "_symbol_map",
        "_target_mode",
        "_thread",
    )

    def __init__(
        self,
        *,
        strategy: str = "naughty",
        host: str = "127.0.0.1",
        port: int = 8765,
        account: str | None = None,
        auth_token: str | None = None,
        symbol_map: Mapping[str, str] | None = None,
        target_mode: TargetModeLiteral = "qty",
        max_notional_usd: float | None = None,
        max_queue: int = 256,
        ping_interval: float | None = 20.0,
        ping_timeout: float | None = 20.0,
        source_epoch: str | None = None,
        advertise_url: str | None = None,
        exec_style: ExecStyleLiteral = "market",
        disconnect_flatten_after_ms: int = 0,
        announce: bool = True,
        on_disconnect_timeout: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        _validate_choice(target_mode, "target_mode", _TARGET_MODES)
        _validate_choice(exec_style, "exec_style", _EXEC_STYLES)
        if auth_token is not None and (
            not isinstance(auth_token, str)
            or not auth_token.strip()
            or any(c in auth_token for c in "\r\n")
        ):
            raise ValueError("auth_token must be a non-empty single-line string when provided.")

        self._strategy = _non_empty_str(strategy, "strategy")
        self._host = _non_empty_str(host, "host")
        self._port = _int_in_range(port, "port", 0, 65_535)
        self._bound_port: int | None = None
        self._account = _opt_str(account, "account")
        self._auth_token = auth_token
        self._symbol_map = {
            _non_empty_str(src, "symbol_map key"): _non_empty_str(dst, "symbol_map value")
            for src, dst in (symbol_map or {}).items()
        }
        self._target_mode = target_mode
        self._max_notional_usd = _opt_finite(max_notional_usd, "max_notional_usd", positive=True)
        self._max_queue = _int_in_range(max_queue, "max_queue", 1)
        self._ping_interval = _opt_finite(ping_interval, "ping_interval", positive=True)
        self._ping_timeout = _opt_finite(ping_timeout, "ping_timeout", positive=True)
        self._source_epoch = (
            _opt_str(source_epoch, "source_epoch") or f"{self._strategy}-{time.time_ns()}"
        )
        self._advertise_url = _validate_advertise_url(advertise_url)
        self._exec_style = exec_style
        self._disconnect_flatten_after_ms = _int_in_range(
            disconnect_flatten_after_ms, "disconnect_flatten_after_ms", 0
        )
        self._announce = announce
        self._on_disconnect_timeout = on_disconnect_timeout

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._latest: dict[str, tuple[dict[str, Any], str]] = {}
        self._seq = 0
        self._client_count = 0

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_async: asyncio.Event | None = None
        self._clients: set[asyncio.Queue[tuple[int, str]]] = set()
        self._disconnect_state: _DisconnectGuardState = _DisconnectGuardState.IDLE
        self._disconnect_timer: asyncio.TimerHandle | None = None

    def set_disconnect_timeout_callback(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Attach or replace the callback invoked when all clients stay disconnected."""
        with self._lock:
            self._on_disconnect_timeout = callback

    # -- properties -------------------------------------------------------

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def account(self) -> str | None:
        return self._account

    @property
    def target_mode(self) -> TargetModeLiteral:
        return self._target_mode

    @property
    def source_epoch(self) -> str:
        return self._source_epoch

    @property
    def published_count(self) -> int:
        with self._lock:
            return self._seq

    @property
    def client_count(self) -> int:
        with self._lock:
            return self._client_count

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and self._bound_port is not None

    @property
    def url(self) -> str:
        return f"ws://{_format_ws_host(self._host)}:{self._bound_port or self._port}"

    def latest(self) -> dict[str, dict[str, Any]]:
        """Return the latest target message per wire symbol (safe snapshot copy)."""
        with self._lock:
            return {sym: dict(msg) for sym, (msg, _) in self._latest.items()}

    def _import_mapping(self) -> dict[str, Any]:
        return {
            "intent_type": "desired_position",
            "symbol_pointer": "/symbol",
            "strategy_pointer": "/strategy",
            "target_mode": self._target_mode,
            "target_value_pointer": "/target_value",
            "account_pointer": "/account",
            "reference_price_pointer": "/reference_price",
            "source_epoch_pointer": "/source_epoch",
            "source_seq_pointer": "/source_seq",
            "max_notional_usd_pointer": "/max_notional_usd",
            "policy": {"exec_style": self._exec_style},
        }

    def import_token(self) -> str:
        """Return a pasteable trade-gw import token (never carries the bearer secret)."""
        slug = re.sub(r"[^a-z0-9]+", "-", self._strategy.lower()).strip("-") or "strategy"
        bundle = {
            "version": 1,
            "name": f"naughty:{self._strategy}",
            "source_id": f"sig_naughty_{slug}_{self._bound_port or self._port}",
            "source_type": "ws_client",
            "config": {
                "url": self._advertise_url or self.url,
                "auth_mode": "bearer" if self._auth_token is not None else "none",
                "disconnect_flatten_after_ms": self._disconnect_flatten_after_ms,
            },
            "mapping": self._import_mapping(),
        }
        encoded = base64.urlsafe_b64encode(_dumps(bundle).encode()).decode("ascii")
        return f"naughty-import:v1:{encoded.rstrip('=')}"

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        """Start the WebSocket server in a daemon thread and wait until it is bound."""
        announce_token: str | None = None
        with self._lifecycle_lock:
            if self.is_running:
                return
            started: concurrent.futures.Future[None] = concurrent.futures.Future()
            self._thread = threading.Thread(
                target=self._serve_thread,
                args=(started,),
                name=f"naughty-signal-feed-{self._port}",
                daemon=True,
            )
            self._thread.start()
            try:
                started.result(timeout=_LIFECYCLE_TIMEOUT_SECS)
            except TimeoutError as exc:
                started.cancel()
                self._stop_locked()
                raise RuntimeError(
                    f"trade-gw signal feed did not bind within {_LIFECYCLE_TIMEOUT_SECS:.1f}s."
                ) from exc
            except Exception as exc:
                self._stop_locked()
                raise RuntimeError("trade-gw signal feed failed to start.") from exc
            except BaseException:
                self._stop_locked()
                raise
            if self._announce:
                announce_token = self.import_token()
        if announce_token is not None:
            self._print_announcement(announce_token)

    def _print_announcement(self, token: str) -> None:
        """Print the feed endpoint and a copy-pasteable trade-gw import token."""
        account = self._account or "routed by trade-gw"
        console = Console(highlight=False)
        table = Table(
            box=box.ROUNDED,
            show_header=False,
            title="trade-gw signal feed",
            title_justify="left",
            title_style="bold",
        )
        table.add_column("field", style="dim")
        table.add_column("value")
        table.add_row("url", self.url)
        table.add_row("strategy", self._strategy)
        table.add_row("account", account)
        console.print(table)
        console.print("import token for trade-gw (Signals & Replicator > Import):", style="bold")
        # soft_wrap keeps the token on one line so it stays copy-pasteable.
        console.print(token, soft_wrap=True, markup=False, highlight=False)

    def stop(self) -> None:
        """Stop the WebSocket server and join its background thread."""
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        thread, loop, stop_async = self._thread, self._loop, self._stop_async
        if loop is not None and stop_async is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(stop_async.set)
        if thread is not None:
            thread.join(timeout=_LIFECYCLE_TIMEOUT_SECS)
            if thread.is_alive():
                logger.warning(
                    "trade-gw signal feed thread did not exit within %.1fs.",
                    _LIFECYCLE_TIMEOUT_SECS,
                )
        self._thread = self._loop = self._stop_async = self._bound_port = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _serve_thread(self, started: concurrent.futures.Future[None]) -> None:
        try:
            asyncio.run(self._serve(started))
        except BaseException as exc:
            if not started.done():
                started.set_exception(exc)
            elif not started.cancelled():
                logger.exception("trade-gw signal feed terminated unexpectedly")

    async def _serve(self, started: concurrent.futures.Future[None]) -> None:
        stop_async = asyncio.Event()
        self._loop, self._stop_async = asyncio.get_running_loop(), stop_async
        try:
            async with serve(
                self._handle_client,
                self._host,
                self._port,
                process_request=self._process_request,
                ping_interval=self._ping_interval,
                ping_timeout=self._ping_timeout,
                close_timeout=2.0,
                max_queue=16,
            ) as server:
                if not server.sockets:
                    raise RuntimeError("trade-gw signal feed bound no sockets.")
                self._bound_port = int(server.sockets[0].getsockname()[1])
                logger.info(
                    "trade-gw signal feed listening on %s (strategy=%s, account=%s)",
                    self.url,
                    self._strategy,
                    self._account or "routed by trade-gw",
                )
                if not started.set_running_or_notify_cancel():
                    return
                started.set_result(None)
                await stop_async.wait()
        finally:
            self._reset_disconnect_guard()
            self._clients.clear()
            with self._lock:
                self._client_count = 0
            self._loop = self._stop_async = self._bound_port = None

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        if self._auth_token is None:
            return None
        values = request.headers.get_all("Authorization")
        if len(values) == 1:
            scheme, sep, token = values[0].partition(" ")
            if (
                scheme.lower() == "bearer"
                and sep == " "
                and secrets.compare_digest(token, self._auth_token)
            ):
                return None
        logger.warning(
            "Rejected unauthorized signal-feed connection from %s.",
            connection.remote_address,
        )
        response = connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    def _cancel_disconnect_timer(self) -> None:
        if self._disconnect_timer is not None:
            self._disconnect_timer.cancel()
            self._disconnect_timer = None

    def _reset_disconnect_guard(self) -> None:
        self._cancel_disconnect_timer()
        self._disconnect_state = _DisconnectGuardState.IDLE

    def _fire_disconnect_timeout(self) -> None:
        self._disconnect_timer = None
        if self._disconnect_state is not _DisconnectGuardState.GRACE_PERIOD:
            return
        with self._lock:
            if self._client_count > 0:
                self._disconnect_state = _DisconnectGuardState.CONNECTED
                return
            cb = self._on_disconnect_timeout
        self._disconnect_state = _DisconnectGuardState.TIMED_OUT
        if cb is not None:
            try:
                cb(
                    {
                        "strategy": self._strategy,
                        "disconnect_flatten_after_ms": self._disconnect_flatten_after_ms,
                        "url": self.url,
                    }
                )
            except Exception as exc:
                logger.warning("signal_feed on_disconnect_timeout callback failed: %s", exc)

    def _on_client_connected(self) -> None:
        self._cancel_disconnect_timer()
        self._disconnect_state = _DisconnectGuardState.CONNECTED

    def _on_client_disconnected(self, remaining: int) -> None:
        if (
            remaining == 0
            and self._disconnect_state is _DisconnectGuardState.CONNECTED
            and self._disconnect_flatten_after_ms > 0
            and self._loop is not None
            and self._stop_async is not None
            and not self._stop_async.is_set()
        ):
            self._cancel_disconnect_timer()
            self._disconnect_state = _DisconnectGuardState.GRACE_PERIOD
            self._disconnect_timer = self._loop.call_later(
                self._disconnect_flatten_after_ms / 1000.0,
                self._fire_disconnect_timeout,
            )

    async def _handle_client(self, connection: ServerConnection) -> None:
        queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue(maxsize=self._max_queue)
        self._clients.add(queue)
        self._on_client_connected()
        with self._lock:
            self._client_count += 1
            client_count = self._client_count
        logger.info(
            "trade-gw connected to the signal feed (strategy=%s, account=%s, clients=%d)",
            self._strategy,
            self._account or "routed by trade-gw",
            client_count,
        )
        try:
            async with asyncio.TaskGroup() as tg:

                async def _drain() -> None:
                    with contextlib.suppress(ConnectionClosed):
                        async for _message in connection:
                            pass
                    tg.cancel()

                async def _send() -> None:
                    with contextlib.suppress(ConnectionClosed):
                        await self._send_loop(connection, queue)
                    tg.cancel()

                tg.create_task(_drain())
                tg.create_task(_send())
        finally:
            self._clients.discard(queue)
            with self._lock:
                self._client_count = max(0, self._client_count - 1)
                remaining = self._client_count
            self._on_client_disconnected(remaining)
            logger.info("trade-gw disconnected from the signal feed (clients=%d)", remaining)

    async def _send_loop(
        self,
        connection: ServerConnection,
        queue: asyncio.Queue[tuple[int, str]],
    ) -> None:
        hello_json, snapshot_jsons, snapshot_seq = self._initial_payloads()
        await connection.send(hello_json)
        for snapshot in snapshot_jsons:
            await connection.send(snapshot)
        while True:
            seq, payload = await queue.get()
            if seq > snapshot_seq:
                await connection.send(payload)

    # -- publishing -------------------------------------------------------

    def publish(
        self,
        symbol: str,
        target_value: float | Decimal,
        *,
        reference_price: float | Decimal | None = None,
        target_mode: TargetModeLiteral | None = None,
        account: str | None = None,
        max_notional_usd: float | Decimal | None = None,
        ts_ns: int | None = None,
    ) -> dict[str, Any]:
        """Build, retain and broadcast one ``desired_position`` intent."""
        cleaned_symbol = _non_empty_str(symbol, "symbol")
        value = _finite(target_value, "target_value")
        mode = self._target_mode if target_mode is None else target_mode
        _validate_choice(mode, "target_mode", _TARGET_MODES)
        ref = _opt_finite(reference_price, "reference_price", positive=True)
        max_notional = (
            _opt_finite(max_notional_usd, "max_notional_usd", positive=True)
            or self._max_notional_usd
        )
        resolved_account = _opt_str(account, "account") or self._account
        if ts_ns is not None and (isinstance(ts_ns, bool) or not isinstance(ts_ns, int)):
            raise TypeError(f"ts_ns must be an int, got {ts_ns!r}.")
        ts = time.time_ns() if ts_ns is None else ts_ns
        ts_utc = _iso_utc_ns(ts)
        wire_symbol = self._symbol_map.get(cleaned_symbol, cleaned_symbol)

        return self._publish_frame(
            wire_symbol,
            {
                "type": "target",
                "intent_type": "desired_position",
                "ts_ns": ts,
                "ts_utc": ts_utc,
                "strategy": self._strategy,
                "account": resolved_account,
                "symbol": wire_symbol,
                "target_mode": mode,
                "target_value": value,
                "reference_price": ref,
                "max_notional_usd": max_notional,
            },
        )

    def _publish_frame(self, wire_symbol: str, message: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            seq = self._seq
            message.update(seq=seq, source_epoch=self._source_epoch, source_seq=seq)
            payload = _dumps(message)
            self._latest.pop(wire_symbol, None)
            self._latest[wire_symbol] = (message, payload)
            if self._client_count and (loop := self._loop) is not None:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._broadcast_nowait, seq, payload)

        return dict(message)

    def publish_many(
        self,
        targets: Mapping[str, float | Decimal],
        *,
        prices: Mapping[str, float | Decimal] | None = None,
        ts_ns: int | None = None,
    ) -> int:
        """Publish one intent per symbol (``prices`` feed the optional reference price)."""
        stamp = time.time_ns() if ts_ns is None else ts_ns
        for symbol, value in targets.items():
            ref = prices.get(symbol) if prices is not None else None
            self.publish(symbol, value, reference_price=ref, ts_ns=stamp)
        return len(targets)

    # -- internals --------------------------------------------------------

    def _initial_payloads(self) -> tuple[str, list[str], int]:
        with self._lock:
            symbols = sorted(self._latest)
            snapshots = [encoded for _, encoded in self._latest.values()]
            snapshot_seq = self._seq
        hello = {
            "type": "hello",
            "protocol": "trade-gw-signal",
            "version": 1,
            "strategy": self._strategy,
            "account": self._account,
            "target_mode": self._target_mode,
            "source_epoch": self._source_epoch,
            "symbols": symbols,
            "ts_ns": time.time_ns(),
        }
        return _dumps(hello), snapshots, snapshot_seq

    def _broadcast_nowait(self, seq: int, payload: str) -> None:
        item = (seq, payload)
        for queue in self._clients:
            if queue.full():
                queue.get_nowait()
                logger.debug("Dropped oldest queued signal frame for slow client (seq=%d).", seq)
            queue.put_nowait(item)


__all__ = [
    "ExecStyleLiteral",
    "SignalFeedProtocol",
    "TargetModeLiteral",
    "TradeGwSignalFeed",
]
