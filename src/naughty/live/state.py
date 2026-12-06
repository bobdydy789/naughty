"""State directory locking, atomic JSON persistence, and structured JSONL event logging."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self, TextIO

from naughty.expr import NaughtyError
from naughty.funding import FundingLedgerFSM

if sys.platform == "win32":  # pragma: no cover - Windows fallback
    import msvcrt as _msvcrt

    _fcntl = None
else:
    import fcntl as _fcntl

    _msvcrt = None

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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via a unique sibling temp file + ``fsync`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def load_live_state(state_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted JSON telemetry state from ``state_dir/state.json`` if present."""
    path = Path(state_dir) / "state.json"
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def save_strategy_state(
    path: Path,
    compiled_strategy: Any,
    funding_ledger: FundingLedgerFSM | None = None,
) -> None:
    """Atomically persist ``compiled_strategy.on_save()`` and ``FundingLedgerFSM`` state."""
    raw_state: dict[str, bytes] = {}
    if hasattr(compiled_strategy, "on_save"):
        saved = compiled_strategy.on_save()
        if isinstance(saved, Mapping):
            raw_state = {str(k): bytes(v) for k, v in saved.items()}
    encoded_state = {k: base64.b64encode(v).decode("ascii") for k, v in raw_state.items()}
    payload: dict[str, Any] = {
        "version": 1,
        "saved_at_utc": datetime.now(tz=UTC).isoformat(),
        "strategy_state_b64": encoded_state,
    }
    if funding_ledger is not None:
        payload["funding_ledger"] = funding_ledger.to_dict()
    _atomic_write_json(path, payload)


def load_strategy_state(
    path: Path,
) -> tuple[dict[str, bytes] | None, FundingLedgerFSM | None]:
    """Load ``(strategy_state_bytes, FundingLedgerFSM)`` from ``strategy_state.json`` if present."""
    if not path.is_file():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        return None, None

    raw_b64 = payload.get("strategy_state_b64")
    strategy_state: dict[str, bytes] | None = None
    if isinstance(raw_b64, Mapping):
        strategy_state = {
            str(k): base64.b64decode(str(v).encode("ascii")) for k, v in raw_b64.items()
        }

    raw_ledger = payload.get("funding_ledger")
    ledger: FundingLedgerFSM | None = None
    if isinstance(raw_ledger, Mapping):
        ledger = FundingLedgerFSM.from_dict(raw_ledger)

    return strategy_state, ledger


class _JsonlEventLogger:
    """Thread-safe structured JSONL logger for live/paper sessions.

    Never reopens the log handle after ``close()`` and forwards warning events to Python's
    standard ``logging`` subsystem so operational issues remain visible even when
    ``state_dir=None``.
    """

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._fh: TextIO | None = None
        self._closed: bool = False
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def closed(self) -> bool:
        return self._closed

    def log(self, event: str, **fields: Any) -> None:
        if event.endswith("_warning") or event == "instrument_missing":
            logger.warning("live[%s] %s", event, fields)
        if self._path is None:
            return
        record = {
            "ts_utc": datetime.now(tz=UTC).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with self._lock:
            if self._closed:
                logger.debug("Dropping event %r after JsonlEventLogger.close().", event)
                return
            fh = self._fh
            if fh is None or fh.closed:
                fh = self._path.open("a", encoding="utf-8")
                self._fh = fh
            fh.write(line)
            fh.flush()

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
    "StateDirLock",
    "StateDirLockError",
    "_JsonlEventLogger",
    "_atomic_write_json",
    "load_live_state",
    "load_strategy_state",
    "save_strategy_state",
]
