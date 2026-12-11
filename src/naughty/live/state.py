"""State directory locking, atomic JSON persistence, and structured JSONL event logging."""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Final, Self, TextIO
lazy import base64
lazy import contextlib
lazy import json
lazy import threading
lazy from collections.abc import Mapping
lazy from datetime import UTC, datetime

from naughty.expr import NaughtyError
from naughty.live._defaults import (
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
)
lazy from naughty.adapters._http import atomic_write_json as _atomic_write_json
lazy from naughty.compiler.persistence import CheckpointCompatibilityError
lazy from naughty.funding import FundingLedgerFSM

if sys.platform == "win32":  # pragma: no cover - Windows fallback
    import msvcrt as _msvcrt

    _fcntl = None
else:
    import fcntl as _fcntl

    _msvcrt = None

EVENTS_FILENAME: Final[str] = "events.jsonl"
FLATTEN_REQUEST_FILENAME: Final[str] = ".flatten_request"
HALT_REQUEST_FILENAME: Final[str] = ".halt_request"
RESUME_REQUEST_FILENAME: Final[str] = ".resume_request"
STRATEGY_STATE_ENVELOPE_VERSION: Final[int] = 1
logger = logging.getLogger(__name__)


class StateDirLockError(NaughtyError, RuntimeError):
    """Raised when an exclusive advisory lock on ``state_dir/.lock`` cannot be acquired."""


class StateDirLock:
    """Exclusive non-blocking advisory lock preventing concurrent writers on ``state_dir``."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.lock_path = self.state_dir / ".lock"
        self._fd: int | None = None

    def acquire(self) -> Self:
        if self._fd is not None:
            raise StateDirLockError(f"State lock already held: {self.lock_path}")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if sys.platform == "win32":  # pragma: no cover - Windows fallback
                assert _msvcrt is not None
                os.lseek(fd, 0, os.SEEK_SET)
                _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
            elif _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            else:  # pragma: no cover - unsupported platform fallback
                logger.warning(
                    "Platform lacks fcntl/msvcrt advisory locking; %s is not process-locked.",
                    self.lock_path,
                )
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            os.fsync(fd)
        except (BlockingIOError, OSError) as exc:
            os.close(fd)
            if isinstance(exc, BlockingIOError) or sys.platform == "win32":
                raise StateDirLockError(
                    f"State directory {self.state_dir} is locked by another process "
                    f"({self.lock_path}); stop the other instance or pass a different state_dir."
                ) from exc
            raise
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if sys.platform == "win32":  # pragma: no cover - Windows fallback
                assert _msvcrt is not None
                with contextlib.suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
            elif _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


def load_live_state(state_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted JSON telemetry state from ``state_dir/state.json`` if present."""
    path = Path(state_dir) / "state.json"
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text()))


def _write_control_request(state_dir: str | Path, filename: str, *, reason: str) -> Path:
    req_path = Path(state_dir) / filename
    _atomic_write_json(
        req_path,
        {
            "requested_at_utc": datetime.now(tz=UTC).isoformat(),
            "reason": str(reason),
        },
    )
    return req_path


def _peek_control_request(
    state_dir: str | Path, filename: str, *, default_reason: str
) -> dict[str, Any] | None:
    req_path = Path(state_dir) / filename
    if not req_path.is_file():
        return None
    try:
        raw = json.loads(req_path.read_text())
        payload: dict[str, Any] = (
            dict(raw) if isinstance(raw, Mapping) else {"reason": default_reason}
        )
    except OSError, json.JSONDecodeError:
        payload = {"reason": default_reason}
    return payload


def _clear_control_request(
    state_dir: str | Path,
    filename: str,
    *,
    expected_requested_at_utc: str | None = None,
) -> None:
    req_path = Path(state_dir) / filename
    if expected_requested_at_utc is not None:
        current = _peek_control_request(state_dir, filename, default_reason="")
        if (
            current is None
            or str(current.get("requested_at_utc") or "") != expected_requested_at_utc
        ):
            return
    with contextlib.suppress(OSError):
        req_path.unlink()


def _consume_control_request(
    state_dir: str | Path, filename: str, *, default_reason: str
) -> dict[str, Any] | None:
    payload = _peek_control_request(state_dir, filename, default_reason=default_reason)
    if payload is None:
        return None
    _clear_control_request(state_dir, filename)
    return payload


def write_flatten_request(state_dir: str | Path, *, reason: str = "cli_flatten") -> Path:
    """Atomically write ``<state_dir>/.flatten_request`` signaling a running node to flatten."""
    return _write_control_request(state_dir, FLATTEN_REQUEST_FILENAME, reason=reason)


def has_flatten_request(state_dir: str | Path) -> bool:
    """Return ``True`` if ``<state_dir>/.flatten_request`` currently exists."""
    return (Path(state_dir) / FLATTEN_REQUEST_FILENAME).is_file()


def consume_flatten_request(state_dir: str | Path) -> dict[str, Any] | None:
    """Atomically read and remove ``<state_dir>/.flatten_request`` if present."""
    return _consume_control_request(state_dir, FLATTEN_REQUEST_FILENAME, default_reason="flatten")


def write_halt_request(state_dir: str | Path, *, reason: str = "cli_halt") -> Path:
    """Atomically write ``<state_dir>/.halt_request`` signaling reduce-only halt mode."""
    return _write_control_request(state_dir, HALT_REQUEST_FILENAME, reason=reason)


def peek_halt_request(state_dir: str | Path) -> dict[str, Any] | None:
    """Read ``<state_dir>/.halt_request`` without removing it."""
    return _peek_control_request(state_dir, HALT_REQUEST_FILENAME, default_reason="halt")


def clear_halt_request(
    state_dir: str | Path, *, expected_requested_at_utc: str | None = None
) -> None:
    """Remove ``<state_dir>/.halt_request`` if present (and unchanged when timestamp given)."""
    _clear_control_request(
        state_dir,
        HALT_REQUEST_FILENAME,
        expected_requested_at_utc=expected_requested_at_utc,
    )


def consume_halt_request(state_dir: str | Path) -> dict[str, Any] | None:
    """Atomically read and remove ``<state_dir>/.halt_request`` if present."""
    return _consume_control_request(state_dir, HALT_REQUEST_FILENAME, default_reason="halt")


def write_resume_request(state_dir: str | Path, *, reason: str = "cli_resume") -> Path:
    """Atomically write ``<state_dir>/.resume_request`` signaling a halted node to resume."""
    return _write_control_request(state_dir, RESUME_REQUEST_FILENAME, reason=reason)


def peek_resume_request(state_dir: str | Path) -> dict[str, Any] | None:
    """Read ``<state_dir>/.resume_request`` without removing it."""
    return _peek_control_request(state_dir, RESUME_REQUEST_FILENAME, default_reason="resume")


def clear_resume_request(
    state_dir: str | Path, *, expected_requested_at_utc: str | None = None
) -> None:
    """Remove ``<state_dir>/.resume_request`` if present (and unchanged when timestamp given)."""
    _clear_control_request(
        state_dir,
        RESUME_REQUEST_FILENAME,
        expected_requested_at_utc=expected_requested_at_utc,
    )


def consume_resume_request(state_dir: str | Path) -> dict[str, Any] | None:
    """Atomically read and remove ``<state_dir>/.resume_request`` if present."""
    return _consume_control_request(state_dir, RESUME_REQUEST_FILENAME, default_reason="resume")


def read_strategy_halt_status(state_dir: str | Path) -> tuple[bool, bool, str | None]:
    """Read ``(halted, risk_tripped, halt_reason)`` from ``strategy_state.json``."""
    path = Path(state_dir) / "strategy_state.json"
    if not path.is_file():
        return False, False, None
    try:
        envelope = json.loads(path.read_text())
        if not isinstance(envelope, Mapping):
            return False, False, None
        raw_b64 = envelope.get("strategy_state_b64")
        if not isinstance(raw_b64, Mapping):
            return False, False, None
        blob = raw_b64.get("naughty_state_v1")
        if not isinstance(blob, str):
            return False, False, None
        inner = json.loads(base64.b64decode(blob.encode("ascii")).decode("utf-8"))
        if not isinstance(inner, Mapping):
            return False, False, None
        halted = bool(inner.get("halted", False))
        raw_reason = inner.get("halt_reason")
        halt_reason = str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
        rg_raw = inner.get("risk_guard")
        risk_tripped = bool(isinstance(rg_raw, Mapping) and rg_raw.get("tripped"))
    except Exception:
        return False, False, None
    else:
        return halted, risk_tripped, halt_reason


def save_strategy_state(
    path: Path,
    compiled_strategy: Any,
    funding_ledger: FundingLedgerFSM | None = None,
) -> None:
    """Atomically persist ``compiled_strategy.on_save()`` and ``FundingLedgerFSM`` state."""
    saved = compiled_strategy.on_save() if hasattr(compiled_strategy, "on_save") else None
    encoded_state = (
        {str(k): base64.b64encode(bytes(v)).decode("ascii") for k, v in saved.items()}
        if isinstance(saved, Mapping)
        else {}
    )
    plan_obj = getattr(compiled_strategy, "naughty_plan", None)
    if callable(plan_obj):
        plan_obj = plan_obj()
    strategy_name = getattr(plan_obj, "strategy_name", None)
    timeframe = getattr(plan_obj, "base_timeframe", None)
    fp_fn = getattr(compiled_strategy, "naughty_plan_fingerprint", None)
    plan_hash = fp_fn() if callable(fp_fn) else None

    payload: dict[str, Any] = {
        "version": STRATEGY_STATE_ENVELOPE_VERSION,
        "saved_at_utc": datetime.now(tz=UTC).isoformat(),
        "strategy_state_b64": encoded_state,
    }
    if isinstance(strategy_name, str) and strategy_name:
        payload["strategy_name"] = strategy_name
    if isinstance(timeframe, str) and timeframe:
        payload["timeframe"] = timeframe
    if isinstance(plan_hash, str) and plan_hash:
        payload["plan_hash"] = plan_hash
    if funding_ledger is not None:
        payload["funding_ledger"] = funding_ledger.to_dict()
    _atomic_write_json(path, payload)


def load_strategy_state(
    path: Path,
    *,
    expected_strategy_name: str | None = None,
    expected_timeframe: str | None = None,
    expected_plan_hash: str | None = None,
) -> tuple[dict[str, bytes] | None, FundingLedgerFSM | None]:
    """Load and validate ``(strategy_state_bytes, FundingLedgerFSM)`` from checkpoint JSON."""
    if not path.is_file():
        return None, None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointCompatibilityError(f"Corrupt strategy_state.json at {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise CheckpointCompatibilityError(
            f"Invalid strategy_state.json root at {path}: expected JSON object."
        )

    raw_ver = payload.get("version")
    if (
        isinstance(raw_ver, bool)
        or not isinstance(raw_ver, int)
        or raw_ver != STRATEGY_STATE_ENVELOPE_VERSION
    ):
        raise CheckpointCompatibilityError(
            f"Unsupported strategy_state.json version {raw_ver!r} at {path}; "
            f"expected {STRATEGY_STATE_ENVELOPE_VERSION}."
        )
    if (
        expected_strategy_name is not None
        and (saved_name := payload.get("strategy_name")) is not None
        and saved_name != expected_strategy_name
    ):
        raise CheckpointCompatibilityError(
            f"strategy_state.json strategy_name mismatch at {path}: "
            f"checkpoint={saved_name!r}, current={expected_strategy_name!r}."
        )
    if (
        expected_timeframe is not None
        and (saved_tf := payload.get("timeframe")) is not None
        and saved_tf != expected_timeframe
    ):
        raise CheckpointCompatibilityError(
            f"strategy_state.json timeframe mismatch at {path}: "
            f"checkpoint={saved_tf!r}, current={expected_timeframe!r}."
        )
    if (
        expected_plan_hash is not None
        and (saved_hash := payload.get("plan_hash")) is not None
        and saved_hash != expected_plan_hash
    ):
        raise CheckpointCompatibilityError(
            f"strategy_state.json plan_hash mismatch at {path}: "
            f"checkpoint={saved_hash!r}, current={expected_plan_hash!r}."
        )

    raw_b64 = payload.get("strategy_state_b64")
    strategy_state = (
        {str(k): base64.b64decode(str(v).encode("ascii")) for k, v in raw_b64.items()}
        if isinstance(raw_b64, Mapping)
        else None
    )
    raw_ledger = payload.get("funding_ledger")
    ledger = FundingLedgerFSM.from_dict(raw_ledger) if isinstance(raw_ledger, Mapping) else None
    return strategy_state, ledger


class _JsonlEventLogger:
    """Thread-safe structured JSONL logger with size-based atomic rotation.

    Rotates ``events.jsonl`` -> ``events.jsonl.1`` -> ... -> ``events.jsonl.<backup_count>``
    using atomic ``os.replace`` whenever writing a record would exceed ``max_bytes`` (default:
    10 MiB x 5 backups = 60 MiB max). Never reopens the log handle after ``close()`` and
    forwards warning/error/tripwire events to Python's standard ``logging`` subsystem so
    operational issues remain visible even when ``state_dir=None``.
    """

    def __init__(
        self,
        path: Path | None,
        *,
        max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES,
        backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT,
    ) -> None:
        if max_bytes is not None:
            if isinstance(max_bytes, bool) or int(max_bytes) < 0:
                raise ValueError(
                    f"max_bytes must be a non-negative integer or None, got {max_bytes!r}."
                )
            eff_max = int(max_bytes) or None
        else:
            eff_max = None
        if isinstance(backup_count, bool) or int(backup_count) < 0:
            raise ValueError(f"backup_count must be a non-negative integer, got {backup_count!r}.")
        self._path = path
        self._max_bytes: int | None = eff_max
        self._backup_count: int = int(backup_count)
        self._lock = threading.Lock()
        self._fh: TextIO | None = None
        self._bytes_written: int = 0
        self._closed: bool = False
        self.rotations: int = 0
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    @property
    def backup_count(self) -> int:
        return self._backup_count

    def _open_handle_locked(self) -> TextIO:
        assert self._path is not None
        fh = self._fh
        if fh is None or fh.closed:
            try:
                self._bytes_written = self._path.stat().st_size
            except FileNotFoundError:
                self._bytes_written = 0
            fh = self._path.open("a", encoding="utf-8")
            self._fh = fh
        return fh

    def _rotate_locked(self) -> None:
        assert self._path is not None
        fh = self._fh
        self._fh = None
        if fh is not None and not fh.closed:
            fh.flush()
            fh.close()
        parent = self._path.parent
        base_name = self._path.name
        prefix = f"{base_name}."
        min_prune = max(1, self._backup_count)
        with contextlib.suppress(OSError):
            for entry in parent.iterdir():
                name = entry.name
                if not name.startswith(prefix):
                    continue
                suffix = name[len(prefix) :]
                if suffix.isdigit() and int(suffix) >= min_prune and entry.is_file():
                    with contextlib.suppress(FileNotFoundError):
                        entry.unlink()
        if self._backup_count > 0:
            for idx in range(self._backup_count - 1, 0, -1):
                src = parent / f"{base_name}.{idx}"
                if src.exists():
                    dst = parent / f"{base_name}.{idx + 1}"
                    src.replace(dst)
            if self._path.exists():
                self._path.replace(parent / f"{base_name}.1")
        else:
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()
        self._bytes_written = 0
        self.rotations += 1

    def log(self, event: str, **fields: Any) -> None:
        if event.endswith(("_error", "_tripwire")) or event in (
            "risk_breaker_tripped",
            "emergency_flatten",
        ):
            logger.error("live[%s] %s", event, fields)
        elif event.endswith("_warning") or event in (
            "instrument_missing",
            "risk_order_blocked",
        ):
            logger.warning("live[%s] %s", event, fields)
        if self._path is None:
            return
        record = {
            "ts_utc": datetime.now(tz=UTC).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        line_bytes = len(line.encode("utf-8"))
        with self._lock:
            if self._closed:
                logger.debug("Dropping event %r after JsonlEventLogger.close().", event)
                return
            fh = self._open_handle_locked()
            if (
                self._max_bytes is not None
                and self._bytes_written > 0
                and (self._bytes_written + line_bytes) > self._max_bytes
            ):
                self._rotate_locked()
                fh = self._open_handle_locked()
            fh.write(line)
            fh.flush()
            self._bytes_written += line_bytes

    def close(self) -> None:
        with self._lock:
            self._closed = True
            fh = self._fh
            self._fh = None
        if fh is not None and not fh.closed:
            fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None and not fh.closed:
            with contextlib.suppress(Exception):
                fh.close()


__all__ = [
    "DEFAULT_EVENTS_BACKUP_COUNT",
    "DEFAULT_EVENTS_MAX_BYTES",
    "EVENTS_FILENAME",
    "FLATTEN_REQUEST_FILENAME",
    "HALT_REQUEST_FILENAME",
    "RESUME_REQUEST_FILENAME",
    "STRATEGY_STATE_ENVELOPE_VERSION",
    "StateDirLock",
    "StateDirLockError",
    "_JsonlEventLogger",
    "_atomic_write_json",
    "consume_flatten_request",
    "consume_halt_request",
    "consume_resume_request",
    "has_flatten_request",
    "load_live_state",
    "load_strategy_state",
    "read_strategy_halt_status",
    "save_strategy_state",
    "write_flatten_request",
    "write_halt_request",
    "write_resume_request",
]
