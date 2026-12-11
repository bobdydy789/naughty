"""Zero-dependency systemd ``sd_notify`` watchdog and explicit stale-feed liveness monitor."""

import math
import os
import socket
from enum import StrEnum
from typing import Any, Final, Literal

from naughty.expr import NaughtyError, parse_timeframe_ns, parse_wall_duration_ns

type StaleFeedTimeoutInput = float | int | str | None
type EquitySnapshotIntervalInput = float | int | str | None

DEFAULT_WATCHDOG_SECS: Final[int] = 60
DEFAULT_STALE_FEED_MIN_SECS: Final[float] = 180.0
_STALE_FEED_BAR_MULTIPLIER: Final[float] = 2.5
_MIN_WATCHDOG_PING_INTERVAL_SECS: Final[float] = 0.05
_MAX_WATCHDOG_PING_INTERVAL_SECS: Final[float] = 30.0
_DISABLE_TOKENS: Final[frozenset[str]] = frozenset({"off", "none", "disabled", "false", "0"})
_AUTO_TOKEN: Final[Literal["auto"]] = "auto"


class StaleFeedError(NaughtyError, RuntimeError):
    """Raised when a live/paper session stops due to a silent market-data stall."""

    def __init__(
        self,
        message: str,
        *,
        elapsed_secs: float,
        timeout_secs: float,
        result: Any = None,
    ) -> None:
        super().__init__(message)
        self.elapsed_secs = float(elapsed_secs)
        self.timeout_secs = float(timeout_secs)
        self.result = result


def require_finite_secs(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_none: bool = False,
) -> float | None:
    """Validate a finite numeric duration in seconds."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} cannot be None.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}.") from exc
    if (
        isinstance(value, bool)
        or not math.isfinite(val)
        or (val < 0.0 if allow_zero else val <= 0.0)
    ):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {bound} finite float, got {value!r}.")
    return val


def _parse_duration_secs(
    spec: float | int | str | None,
    *,
    param_name: str,
) -> float | None:
    """Parse seconds or a wall-clock duration string (``None`` / ``0`` / ``'off'`` -> ``None``)."""
    if spec is None:
        return None
    if isinstance(spec, bool) or not isinstance(spec, int | float | str):
        raise TypeError(
            f"{param_name} must be a float, int, duration string, or None, got {spec!r}."
        )
    if isinstance(spec, str):
        text = spec.strip()
        if text.lower() in _DISABLE_TOKENS:
            return None
        try:
            numeric: float | None = float(text)
        except ValueError:
            numeric = None
        if numeric is None:
            try:
                return parse_wall_duration_ns(text) / 1_000_000_000.0
            except Exception as exc:
                raise ValueError(
                    f"Invalid {param_name} value {spec!r}; expected positive seconds or "
                    "wall-clock duration (e.g. '60s', '3m')."
                ) from exc
    else:
        numeric = float(spec)
    val = require_finite_secs(numeric, param_name, allow_zero=True)
    return None if val == 0.0 else val


def resolve_stale_feed_timeout_secs(
    timeout: StaleFeedTimeoutInput,
    *,
    timeframe: str,
    has_continuous_feed: bool,
) -> float | None:
    """Resolve ``stale_feed_timeout`` into positive seconds or ``None`` (disabled)."""
    if isinstance(timeout, str) and timeout.strip().lower() == _AUTO_TOKEN:
        if has_continuous_feed:
            return DEFAULT_STALE_FEED_MIN_SECS
        tf_secs = parse_timeframe_ns(timeframe) / 1_000_000_000.0
        return max(DEFAULT_STALE_FEED_MIN_SECS, _STALE_FEED_BAR_MULTIPLIER * tf_secs)
    return _parse_duration_secs(timeout, param_name="stale_feed_timeout")


def resolve_equity_snapshot_interval_secs(
    interval: EquitySnapshotIntervalInput,
) -> float | None:
    """Resolve ``equity_snapshot_interval_secs`` into positive seconds or ``None`` (every bar)."""
    return _parse_duration_secs(interval, param_name="equity_snapshot_interval_secs")


def _normalize_notify_socket(raw: str | None) -> str | None:
    if not raw or len(addr := raw.strip()) < 2:
        return None
    if addr.startswith("@"):
        return "\0" + addr[1:]
    return addr if addr.startswith("/") else None


def _parse_watchdog_usec(
    raw_usec: str | None,
    raw_pid: str | None,
    *,
    current_pid: int,
) -> int | None:
    if not raw_usec:
        return None
    try:
        usec = int(raw_usec.strip())
        if usec <= 0:
            return None
        if raw_pid and int(raw_pid.strip()) != current_pid:
            return None
    except ValueError:
        return None
    return usec


class SystemdNotifier:
    """Zero-dependency ``sd_notify(3)`` client over Unix ``SOCK_DGRAM`` (no-op when disabled)."""

    __slots__ = ("_addr", "_watchdog_usec")

    def __init__(
        self,
        *,
        notify_socket: str | None = None,
        watchdog_usec: int | None = None,
        from_env: bool = True,
    ) -> None:
        raw_sock = (
            notify_socket
            if notify_socket is not None
            else (os.environ.get("NOTIFY_SOCKET") if from_env else None)
        )
        self._addr = _normalize_notify_socket(raw_sock)

        if watchdog_usec is not None:
            if isinstance(watchdog_usec, bool) or int(watchdog_usec) < 0:
                raise ValueError(
                    f"watchdog_usec must be a non-negative integer, got {watchdog_usec!r}."
                )
            self._watchdog_usec: int | None = int(watchdog_usec) or None
        elif from_env:
            self._watchdog_usec = _parse_watchdog_usec(
                os.environ.get("WATCHDOG_USEC"),
                os.environ.get("WATCHDOG_PID"),
                current_pid=os.getpid(),
            )
        else:
            self._watchdog_usec = None

    @property
    def enabled(self) -> bool:
        return self._addr is not None

    @property
    def watchdog_usec(self) -> int | None:
        return self._watchdog_usec if self._addr is not None else None

    @property
    def watchdog_secs(self) -> float | None:
        usec = self.watchdog_usec
        return (usec / 1_000_000.0) if usec is not None else None

    @property
    def watchdog_ping_interval_secs(self) -> float | None:
        secs = self.watchdog_secs
        if secs is None:
            return None
        return min(
            _MAX_WATCHDOG_PING_INTERVAL_SECS,
            max(_MIN_WATCHDOG_PING_INTERVAL_SECS, secs / 3.0),
        )

    def notify(self, state: str) -> bool:
        """Send a raw ``sd_notify`` payload; suppresses transport errors and returns delivery ok."""
        if self._addr is None or not state:
            return False
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:  # pragma: no cover - non-POSIX fallback
            return False
        try:
            with socket.socket(af_unix, socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                sock.sendto(state.encode("utf-8"), self._addr)
        except OSError:
            return False
        return True

    def _emit(self, *directives: str, status: str | None = None) -> bool:
        lines = list(directives)
        if status and (cleaned := status.replace("\r", " ").replace("\n", " ").strip()):
            lines.append(f"STATUS={cleaned}")
        return self.notify("\n".join(lines)) if lines else False

    def notify_ready(self, *, status: str | None = None) -> bool:
        return self._emit("READY=1", status=status)

    def notify_watchdog(self, *, status: str | None = None) -> bool:
        return self._emit("WATCHDOG=1", status=status)

    def notify_status(self, status: str) -> bool:
        return self._emit(status=status)

    def notify_stopping(self, *, status: str | None = None) -> bool:
        return self._emit("STOPPING=1", status=status)


class LivenessState(StrEnum):
    """Explicit lifecycle state of the live-feed liveness & systemd watchdog monitor."""

    IDLE = "idle"
    RUNNING = "running"
    STALE = "stale"
    STOPPED = "stopped"


class LivenessMonitor:
    """Explicit state machine coordinating feed freshness checks and ``sd_notify`` heartbeats."""

    __slots__ = (
        "_last_activity_mono",
        "_last_ping_mono",
        "_notifier",
        "_state",
        "_timeout_secs",
        "pings_sent",
        "stale_elapsed_secs",
    )

    def __init__(
        self,
        *,
        timeout_secs: float | None = None,
        notifier: SystemdNotifier | None = None,
        now_mono: float = 0.0,
    ) -> None:
        self._timeout_secs = require_finite_secs(
            timeout_secs, "stale_feed_timeout_secs", allow_none=True
        )
        self._notifier = notifier if notifier is not None else SystemdNotifier(from_env=False)
        self._state = LivenessState.IDLE
        self._last_activity_mono = now_mono
        self._last_ping_mono = now_mono
        self.stale_elapsed_secs: float | None = None
        self.pings_sent: int = 0

    @property
    def state(self) -> LivenessState:
        return self._state

    @property
    def timeout_secs(self) -> float | None:
        return self._timeout_secs

    @property
    def stale_tripped(self) -> bool:
        return self.stale_elapsed_secs is not None

    @property
    def last_activity_mono(self) -> float:
        return self._last_activity_mono

    @property
    def timer_interval_secs(self) -> float | None:
        candidates: list[float] = []
        if self._timeout_secs is not None:
            candidates.append(min(10.0, max(0.05, self._timeout_secs / 4.0)))
        if (ping_iv := self._notifier.watchdog_ping_interval_secs) is not None:
            candidates.append(min(10.0, max(0.05, ping_iv / 2.0)))
        return min(candidates) if candidates else None

    def start(self, now_mono: float, *, status: str) -> None:
        self._last_activity_mono = now_mono
        self._last_ping_mono = now_mono
        self._state = LivenessState.RUNNING
        self._notifier.notify_ready(status=status)

    def mark_active(self, now_mono: float) -> None:
        self._last_activity_mono = now_mono

    def tick(self, now_mono: float, *, status: str) -> bool:
        """Advance liveness check; returns ``True`` while healthy, ``False`` on stall/stopped."""
        if self._state is not LivenessState.RUNNING:
            return False
        if self._timeout_secs is not None:
            elapsed = now_mono - self._last_activity_mono
            if elapsed >= self._timeout_secs:
                self._state = LivenessState.STALE
                self.stale_elapsed_secs = elapsed
                self._notifier.notify_status(
                    f"Stale feed detected ({elapsed:.1f}s >= {self._timeout_secs:.1f}s); "
                    "stopping for restart"
                )
                return False
        if (ping_iv := self._notifier.watchdog_ping_interval_secs) is not None and (
            now_mono - self._last_ping_mono
        ) >= ping_iv:
            if self._notifier.notify_watchdog(status=status):
                self.pings_sent += 1
            self._last_ping_mono = now_mono
        return True

    def stop(self, *, reason: str) -> None:
        if self._state is LivenessState.STOPPED:
            return
        self._state = LivenessState.STOPPED
        self._notifier.notify_stopping(status=f"Stopping ({reason})")


__all__ = [
    "DEFAULT_STALE_FEED_MIN_SECS",
    "DEFAULT_WATCHDOG_SECS",
    "EquitySnapshotIntervalInput",
    "LivenessMonitor",
    "LivenessState",
    "StaleFeedError",
    "StaleFeedTimeoutInput",
    "SystemdNotifier",
    "require_finite_secs",
    "resolve_equity_snapshot_interval_secs",
    "resolve_stale_feed_timeout_secs",
]
