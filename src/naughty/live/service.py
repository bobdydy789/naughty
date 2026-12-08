"""Systemd ``--user`` service installation, run manifests, status inspection, and stop handling."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from naughty.expr import NaughtyError
from naughty.live.ledger import LEDGER_FILENAME, LiveLedgerReader
from naughty.live.state import _atomic_write_json

if sys.platform == "win32":  # pragma: no cover - Windows fallback
    import msvcrt as _msvcrt

    _fcntl = None
else:
    import fcntl as _fcntl

    _msvcrt = None

RUN_MANIFEST_FILENAME: Final[str] = "run.json"
_SLUG_INVALID_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_-]+")
_MULTI_DASH_RE: Final[re.Pattern[str]] = re.compile(r"-{2,}")
_MAX_RUN_NAME_LEN: Final[int] = 64
_POLL_INTERVAL_SECS: Final[float] = 0.05
_SIGKILL_WAIT_SECS: Final[float] = 2.0
_FORBIDDEN_UNIT_SECRETS: Final[tuple[str, ...]] = (
    "HL_PRIVATE_KEY",
    "HYPERLIQUID_PRIVATE_KEY",
    "NAUGHTY_SIGNAL_AUTH_TOKEN",
)


class ServiceError(NaughtyError, RuntimeError):
    """Raised when systemd service management or run stop operations fail."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class RunStatus(StrEnum):
    """Explicit lifecycle state of a managed paper/live run."""

    RUNNING = "running"
    STOPPED = "stopped"
    STALE = "stale"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Result returned by an injectable subprocess command runner."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


type CommandRunner = Callable[[Sequence[str]], CommandResult]


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Atomic ``run.json`` manifest persisted in ``state_dir``."""

    name: str
    mode: str
    strategy_name: str
    target: str
    timeframe: str
    symbols: tuple[str, ...]
    state_dir: str
    pid: int | None = None
    unit_name: str | None = None
    created_at_utc: str = ""
    started_at_utc: str | None = None
    stopped_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "strategy_name": self.strategy_name,
            "target": self.target,
            "timeframe": self.timeframe,
            "symbols": list(self.symbols),
            "state_dir": self.state_dir,
            "pid": self.pid,
            "unit_name": self.unit_name,
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "stopped_at_utc": self.stopped_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunManifest:
        raw_syms = data.get("symbols")
        symbols = (
            tuple(str(s) for s in raw_syms)
            if isinstance(raw_syms, Sequence) and not isinstance(raw_syms, str)
            else ()
        )
        raw_pid = data.get("pid")
        pid = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        raw_unit = data.get("unit_name")
        unit_name = str(raw_unit) if isinstance(raw_unit, str) and raw_unit.strip() else None
        raw_started = data.get("started_at_utc")
        raw_stopped = data.get("stopped_at_utc")
        return cls(
            name=str(data.get("name", "")),
            mode=str(data.get("mode", "")),
            strategy_name=str(data.get("strategy_name", "")),
            target=str(data.get("target", "")),
            timeframe=str(data.get("timeframe", "")),
            symbols=symbols,
            state_dir=str(data.get("state_dir", "")),
            pid=pid,
            unit_name=unit_name,
            created_at_utc=str(data.get("created_at_utc", "")),
            started_at_utc=str(raw_started) if isinstance(raw_started, str) else None,
            stopped_at_utc=str(raw_stopped) if isinstance(raw_stopped, str) else None,
        )


@dataclass(frozen=True, slots=True)
class RunInspection:
    """Explicit inspected status of a run directory."""

    state_dir: Path
    name: str
    status: RunStatus
    pid: int | None
    lock_held: bool
    unit_name: str | None
    unit_path: Path | None
    unit_active: bool
    manifest: RunManifest | None


@dataclass(frozen=True, slots=True)
class ServiceInstallResult:
    """Result of generating, enabling, and starting a systemd ``--user`` service."""

    name: str
    unit_name: str
    unit_path: Path
    state_dir: Path
    manifest_path: Path
    exec_start: str
    env_file: Path | None


@dataclass(frozen=True, slots=True)
class StopResult:
    """Result of ``stop_run(...)``."""

    name: str
    state_dir: Path
    previous_status: RunStatus
    status: RunStatus
    stopped_via: str
    pid: int | None
    unit_name: str | None
    cleaned: bool
    removed_unit_path: Path | None


# ---------------------------------------------------------------------------
# Path & Naming Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def default_runs_root() -> Path:
    """Return default runs root (NAUGHTY_RUNS_DIR, XDG_DATA_HOME, or ~/.local/share)."""
    if env_dir := os.environ.get("NAUGHTY_RUNS_DIR", "").strip():
        return Path(env_dir).expanduser().resolve()
    if xdg_data := os.environ.get("XDG_DATA_HOME", "").strip():
        return (Path(xdg_data).expanduser() / "naughty" / "runs").resolve()
    return (Path.home() / ".local" / "share" / "naughty" / "runs").resolve()


def default_systemd_user_dir() -> Path:
    """Return systemd user unit dir (NAUGHTY_SYSTEMD_USER_DIR, XDG_CONFIG_HOME, or ~/.config)."""
    if env_dir := os.environ.get("NAUGHTY_SYSTEMD_USER_DIR", "").strip():
        return Path(env_dir).expanduser().resolve()
    if xdg_cfg := os.environ.get("XDG_CONFIG_HOME", "").strip():
        return (Path(xdg_cfg).expanduser() / "systemd" / "user").resolve()
    return (Path.home() / ".config" / "systemd" / "user").resolve()


def sanitize_run_name(raw: str) -> str:
    """Sanitize a run name into a safe systemd/filesystem slug (rejects traversal/empty)."""
    if not isinstance(raw, str):
        raise TypeError(f"Run name must be a string, got {type(raw).__name__!r}.")
    trimmed = raw.strip()
    if not trimmed or "/" in trimmed or "\\" in trimmed or ".." in trimmed:
        raise ValueError(
            f"Invalid run name {raw!r}; use a simple slug without path separators "
            "(e.g. 'btc-paper')."
        )
    slug = _SLUG_INVALID_RE.sub("-", trimmed.lower())
    slug = _MULTI_DASH_RE.sub("-", slug).strip("-_")
    if not slug:
        raise ValueError(
            f"Invalid run name {raw!r}; must contain at least one alphanumeric character."
        )
    if len(slug) > _MAX_RUN_NAME_LEN:
        slug = slug[:_MAX_RUN_NAME_LEN].rstrip("-_")
    return slug


def default_run_name(strategy_name: str, mode: str) -> str:
    """Derive default sanitized ``<strategy_name>-<mode>`` run slug."""
    return sanitize_run_name(f"{strategy_name}-{mode}")


def unit_name_for_run(name: str) -> str:
    """Return canonical systemd user unit filename ``naughty-<name>.service``."""
    return f"naughty-{sanitize_run_name(name)}.service"


def resolve_run_dir(target: str, *, runs_root: Path | None = None) -> Path:
    """Resolve ``target`` as either a ``state_dir`` path or a run name under ``runs_root``."""
    raw = target.strip()
    if not raw:
        raise FileNotFoundError("Run target cannot be empty.")
    direct = Path(raw).expanduser()
    if direct.is_dir():
        return direct.resolve()
    root = runs_root.resolve() if runs_root is not None else default_runs_root()
    if "/" not in raw and "\\" not in raw and ".." not in raw:
        by_name = root / raw
        if by_name.is_dir():
            return by_name.resolve()
        with contextlib.suppress(ValueError):
            slug_dir = root / sanitize_run_name(raw)
            if slug_dir.is_dir():
                return slug_dir.resolve()
    raise FileNotFoundError(
        f"Run or state directory not found: {target!r} (checked path {direct} and {root / raw})."
    )


# ---------------------------------------------------------------------------
# Atomic Manifest I/O
# ---------------------------------------------------------------------------


def load_run_manifest(state_dir: str | Path) -> RunManifest | None:
    """Load ``<state_dir>/run.json`` if present and valid JSON."""
    path = Path(state_dir) / RUN_MANIFEST_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    return RunManifest.from_dict(payload) if isinstance(payload, Mapping) else None


def save_run_manifest(state_dir: str | Path, manifest: RunManifest) -> Path:
    """Atomically write ``<state_dir>/run.json``."""
    path = Path(state_dir) / RUN_MANIFEST_FILENAME
    _atomic_write_json(path, manifest.to_dict())
    return path


def mark_manifest_started(
    *,
    state_dir: Path,
    name: str,
    mode: str,
    strategy_name: str,
    target: str,
    timeframe: str,
    symbols: Sequence[str],
    pid: int | None = None,
    unit_name: str | None = None,
) -> RunManifest:
    """Create or update ``run.json`` when a foreground or service-backed run starts."""
    existing = load_run_manifest(state_dir)
    now_iso = _utc_now_iso()
    manifest = RunManifest(
        name=name,
        mode=mode,
        strategy_name=strategy_name,
        target=target,
        timeframe=timeframe,
        symbols=tuple(symbols),
        state_dir=str(state_dir.resolve()),
        pid=os.getpid() if pid is None else pid,
        unit_name=(
            unit_name if unit_name is not None else (existing.unit_name if existing else None)
        ),
        created_at_utc=(
            existing.created_at_utc if existing and existing.created_at_utc else now_iso
        ),
        started_at_utc=now_iso,
        stopped_at_utc=None,
    )
    save_run_manifest(state_dir, manifest)
    return manifest


def mark_manifest_stopped(
    state_dir: Path,
    *,
    clear_unit_name: bool = False,
) -> RunManifest | None:
    """Update ``run.json`` on clean exit or stop, preserving history and optional unit link."""
    existing = load_run_manifest(state_dir)
    if existing is None:
        return None
    updated = replace(
        existing,
        pid=None,
        unit_name=None if clear_unit_name else existing.unit_name,
        stopped_at_utc=existing.stopped_at_utc or _utc_now_iso(),
    )
    save_run_manifest(state_dir, updated)
    return updated


# ---------------------------------------------------------------------------
# Process, Lock & Systemd Status Inspection
# ---------------------------------------------------------------------------


def default_command_runner(cmd: Sequence[str]) -> CommandResult:
    """Execute a subprocess command without raising on non-zero return codes."""
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ServiceError(
            f"Command not found: {cmd[0]!r}.",
            hint="Ensure systemd (`systemctl --user`) is available on this Linux host.",
        ) from exc
    return CommandResult(
        returncode=int(proc.returncode),
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def _read_pid_from_fd(fd: int) -> int | None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 64).decode("ascii", errors="ignore").strip()
    except OSError:
        return None
    if not raw:
        return None
    first_tok = raw.splitlines()[0].strip()
    try:
        pid = int(first_tok)
    except ValueError:
        return None
    return pid if pid > 0 else None


def probe_state_lock(state_dir: Path) -> tuple[bool, int | None]:
    """Non-destructively probe ``<state_dir>/.lock`` -> ``(is_held, recorded_pid)``."""
    lock_path = state_dir / ".lock"
    if not lock_path.is_file():
        return False, None
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        try:
            fd = os.open(lock_path, os.O_RDONLY)
        except OSError:
            return False, None
    try:
        pid = _read_pid_from_fd(fd)
        if sys.platform == "win32":  # pragma: no cover - Windows fallback
            assert _msvcrt is not None
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
                os.lseek(fd, 0, os.SEEK_SET)
                _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
            except OSError:
                return True, pid
            return False, pid
        if _fcntl is not None:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            except BlockingIOError:
                return True, pid
            except OSError:
                return False, pid
            else:
                with contextlib.suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                return False, pid
        return False, pid
    finally:
        os.close(fd)


def is_pid_alive(pid: int) -> bool:
    """Return ``True`` if ``pid`` refers to a live (non-zombie) process."""
    if isinstance(pid, bool) or pid <= 0:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        with contextlib.suppress(OSError):
            stat_text = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _query_systemd_unit_active(unit_name: str, command_runner: CommandRunner) -> bool:
    try:
        res = command_runner(["systemctl", "--user", "is-active", unit_name])
    except ServiceError:
        return False
    state = res.stdout.strip().lower()
    return res.returncode == 0 and state in {"active", "activating", "reloading"}


def inspect_run_status(
    state_dir: str | Path,
    *,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> RunInspection:
    """Inspect ``state_dir`` and return an explicit ``RunStatus`` and runtime details."""
    resolved_dir = Path(state_dir).expanduser().resolve()
    runner = command_runner or default_command_runner
    manifest = load_run_manifest(resolved_dir)
    lock_held, lock_pid = probe_state_lock(resolved_dir)

    name = manifest.name if manifest and manifest.name else resolved_dir.name
    unit_name = manifest.unit_name if manifest else None
    eff_systemd_dir = systemd_dir or default_systemd_user_dir()
    unit_path = (eff_systemd_dir / unit_name) if unit_name else None
    unit_active = _query_systemd_unit_active(unit_name, runner) if unit_name else False

    pid: int | None
    if lock_held:
        pid = lock_pid
    elif manifest is not None and manifest.pid is not None:
        pid = manifest.pid
    else:
        pid = lock_pid

    status: RunStatus
    if lock_held or unit_active:
        status = RunStatus.RUNNING
    elif manifest is not None:
        if manifest.stopped_at_utc is not None:
            status = RunStatus.STOPPED
        elif (
            manifest.started_at_utc is not None or manifest.pid is not None or lock_pid is not None
        ):
            status = RunStatus.STALE
        else:
            status = RunStatus.STOPPED
    elif (resolved_dir / LEDGER_FILENAME).is_file():
        stopped_ns: int | None = None
        db_path = resolved_dir / LEDGER_FILENAME
        with contextlib.suppress(Exception), LiveLedgerReader(db_path) as rdr:
            meta = rdr.meta()
            stopped_ns = meta.stopped_at_ns if meta is not None else None
        status = RunStatus.STOPPED if stopped_ns is not None else RunStatus.STALE
    else:
        status = RunStatus.UNKNOWN

    return RunInspection(
        state_dir=resolved_dir,
        name=name,
        status=status,
        pid=pid,
        lock_held=lock_held,
        unit_name=unit_name,
        unit_path=unit_path,
        unit_active=unit_active,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# Systemd Unit Generation & Installation
# ---------------------------------------------------------------------------


def _quote_systemd_arg(arg: str, *, escape_dollar: bool = True) -> str:
    if "\n" in arg or "\r" in arg:
        raise ServiceError(f"Systemd argument cannot contain newlines: {arg!r}.")
    escaped = arg.replace("%", "%%")
    if escape_dollar:
        escaped = escaped.replace("$", "$$")
    if not escaped or any(ch in escaped for ch in (" ", "\t", '"', "'", "\\", "$", ";")):
        inner = escaped.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{inner}"'
    return escaped


def _sanitize_systemd_description(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("%", "%%")


def build_service_exec_start(
    *,
    mode: str,
    target: str,
    state_dir: Path,
    name: str,
    timeframe: str | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    params: Sequence[str] | None = None,
    capital: float | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int | None = None,
    warmup_bars: int | None = None,
    trader_id: str | None = None,
    no_settle_funding: bool = False,
    account_address: str | None = None,
    vault_address: str | None = None,
    confirm_live: bool = False,
    signal_host: str | None = None,
    signal_port: int | None = None,
    signal_account: str | None = None,
    signal_advertise_url: str | None = None,
    signal_exec_style: str | None = None,
    signal_disconnect_flatten_after_ms: int | None = None,
    signal_max_notional_usd: float | None = None,
    signal_symbol_map: Sequence[str] | None = None,
    signal_no_announce: bool = False,
    python_executable: str | None = None,
) -> str:
    """Build systemd ``ExecStart`` invoking ``<python> -m naughty run <mode> ...``.

    Strips ``--service`` / ``--env-file`` / output flags and pins resolved ``--state-dir`` and
    ``--name`` plus absolute target paths when targeting a file.
    """
    exe = python_executable or sys.executable
    cmd: list[str] = [exe, "-m", "naughty", "run", mode, target]
    if timeframe is not None:
        cmd.extend(["--timeframe", timeframe])
    if symbol is not None:
        cmd.extend(["--symbol", symbol])
    for sym in symbols or ():
        cmd.extend(["--symbols", sym])
    for param in params or ():
        cmd.extend(["--param", param])
    if mode in {"paper", "signal-feed"} and capital is not None:
        cmd.extend(["--capital", str(capital)])
    cmd.extend(["--name", name])
    cmd.extend(["--state-dir", str(state_dir.resolve())])
    if max_seconds is not None:
        cmd.extend(["--max-seconds", str(max_seconds)])
    if hydrate_warmup:
        cmd.append("--hydrate-warmup")
    if warmup_minutes is not None:
        cmd.extend(["--warmup-minutes", str(warmup_minutes)])
    if warmup_bars is not None:
        cmd.extend(["--warmup-bars", str(warmup_bars)])
    if trader_id is not None:
        cmd.extend(["--trader-id", trader_id])
    if no_settle_funding:
        cmd.append("--no-settle-funding")
    if mode == "signal-feed":
        if signal_host is not None:
            cmd.extend(["--host", signal_host])
        if signal_port is not None:
            cmd.extend(["--port", str(signal_port)])
        if signal_account is not None:
            cmd.extend(["--account", signal_account])
        if signal_advertise_url is not None:
            cmd.extend(["--advertise-url", signal_advertise_url])
        if signal_exec_style is not None:
            cmd.extend(["--exec-style", signal_exec_style])
        if signal_disconnect_flatten_after_ms is not None:
            cmd.extend(["--disconnect-flatten-after-ms", str(signal_disconnect_flatten_after_ms)])
        if signal_max_notional_usd is not None:
            cmd.extend(["--max-notional-usd", str(signal_max_notional_usd)])
        for mapping in signal_symbol_map or ():
            cmd.extend(["--symbol-map", mapping])
        if signal_no_announce:
            cmd.append("--no-announce")
    if mode == "live":
        if account_address is not None:
            cmd.extend(["--account-address", account_address])
        if vault_address is not None:
            cmd.extend(["--vault-address", vault_address])
        if confirm_live:
            cmd.append("--confirm-live")
    return " ".join(_quote_systemd_arg(tok) for tok in cmd)


def render_systemd_unit(
    *,
    name: str,
    mode: str,
    strategy_name: str,
    exec_start: str,
    working_dir: Path,
    env_file: Path | None = None,
) -> str:
    """Render a systemd ``--user`` unit file (never embedding private keys inline)."""
    desc = _sanitize_systemd_description(f"naughty {mode} run: {name} ({strategy_name})")
    lines = [
        "[Unit]",
        f"Description={desc}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={_quote_systemd_arg(str(working_dir.resolve()), escape_dollar=False)}",
        "Environment=PYTHONUNBUFFERED=1",
    ]
    if env_file is not None:
        env_quoted = _quote_systemd_arg(str(env_file.resolve()), escape_dollar=False)
        lines.append(f"EnvironmentFile={env_quoted}")
    lines.extend(
        [
            f"ExecStart={exec_start}",
            "Restart=on-failure",
            "RestartSec=5",
            "KillSignal=SIGTERM",
            "TimeoutStopSec=30",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )
    content = "\n".join(lines)
    for forbidden in _FORBIDDEN_UNIT_SECRETS:
        if forbidden in content:
            raise ServiceError(f"Refusing to write secret {forbidden} inline in systemd unit file.")
    return content


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _run_systemctl(
    command_runner: CommandRunner,
    args: Sequence[str],
    *,
    action: str,
) -> CommandResult:
    res = command_runner(["systemctl", "--user", *args])
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        raise ServiceError(
            f"systemctl --user {action} failed: {detail}",
            hint="Verify your systemd user session is active (`systemctl --user status`).",
        )
    return res


def install_and_start_service(
    *,
    name: str,
    mode: str,
    strategy_name: str,
    target: str,
    timeframe: str,
    symbols: Sequence[str],
    state_dir: Path,
    exec_start: str,
    working_dir: Path | None = None,
    env_file: Path | None = None,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> ServiceInstallResult:
    """Write ``naughty-<name>.service``, reload systemd, enable & start, and update ``run.json``."""
    slug = sanitize_run_name(name)
    resolved_env: Path | None = None
    if env_file is not None:
        candidate = Path(env_file).expanduser()
        if not candidate.is_file():
            raise ServiceError(
                f"Environment file not found: {candidate}",
                hint="Pass an existing file to --env-file (e.g. ~/.config/naughty/live.env).",
            )
        resolved_env = candidate.resolve()

    resolved_state = state_dir.expanduser().resolve()
    resolved_state.mkdir(parents=True, exist_ok=True)
    unit_name = unit_name_for_run(slug)
    eff_systemd_dir = (systemd_dir or default_systemd_user_dir()).expanduser().resolve()
    unit_path = eff_systemd_dir / unit_name
    eff_workdir = (working_dir or Path.cwd()).resolve()

    unit_text = render_systemd_unit(
        name=slug,
        mode=mode,
        strategy_name=strategy_name,
        exec_start=exec_start,
        working_dir=eff_workdir,
        env_file=resolved_env,
    )
    _atomic_write_text(unit_path, unit_text)

    runner = command_runner or default_command_runner
    _run_systemctl(runner, ["daemon-reload"], action="daemon-reload")
    _run_systemctl(runner, ["enable", "--now", unit_name], action=f"enable --now {unit_name}")

    existing = load_run_manifest(resolved_state)
    now_iso = _utc_now_iso()
    manifest = RunManifest(
        name=slug,
        mode=mode,
        strategy_name=strategy_name,
        target=target,
        timeframe=timeframe,
        symbols=tuple(symbols),
        state_dir=str(resolved_state),
        pid=None,
        unit_name=unit_name,
        created_at_utc=(
            existing.created_at_utc if existing and existing.created_at_utc else now_iso
        ),
        started_at_utc=now_iso,
        stopped_at_utc=None,
    )
    manifest_path = save_run_manifest(resolved_state, manifest)

    return ServiceInstallResult(
        name=slug,
        unit_name=unit_name,
        unit_path=unit_path,
        state_dir=resolved_state,
        manifest_path=manifest_path,
        exec_start=exec_start,
        env_file=resolved_env,
    )


# ---------------------------------------------------------------------------
# Run Stop & Clean
# ---------------------------------------------------------------------------


def _wait_for_process_exit(state_dir: Path, pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        alive = is_pid_alive(pid)
        locked, _ = probe_state_lock(state_dir)
        if not alive and not locked:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_INTERVAL_SECS)


def stop_run(
    state_dir: str | Path,
    *,
    timeout: float = 15.0,
    force: bool = False,
    clean: bool = False,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> StopResult:
    """Stop a systemd-backed or foreground PID-backed run, optionally removing its unit file.

    ``clean=True`` disables and deletes the ``.service`` file and runs ``daemon-reload`` while
    strictly preserving ``state_dir`` (``ledger.db``, ``events.jsonl``, ``run.json``) so
    ``naughty report`` continues working.
    """
    if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) <= 0.0:
        raise ValueError(f"timeout must be a positive finite float, got {timeout!r}.")

    runner = command_runner or default_command_runner
    inspection = inspect_run_status(
        state_dir,
        systemd_dir=systemd_dir,
        command_runner=runner,
    )
    resolved_dir = inspection.state_dir
    prev_status = inspection.status
    unit_name = inspection.unit_name
    unit_path = inspection.unit_path
    stopped_via = "already_stopped"

    signaled_pid: int | None = inspection.pid
    if unit_name is not None and inspection.unit_active:
        _run_systemctl(runner, ["stop", unit_name], action=f"stop {unit_name}")
        stopped_via = "systemd"
    elif inspection.lock_held:
        live_locked, live_pid = probe_state_lock(resolved_dir)
        if not live_locked:
            stopped_via = "already_stopped"
        elif live_pid is None:
            raise ServiceError(
                f"Run {inspection.name!r} holds .lock but has no valid PID recorded in .lock.",
                hint=f"Inspect {resolved_dir / '.lock'} and stop the process manually.",
            )
        else:
            signaled_pid = live_pid
            try:
                os.kill(live_pid, signal.SIGTERM)
            except ProcessLookupError:
                stopped_via = "already_stopped"
            else:
                if _wait_for_process_exit(resolved_dir, live_pid, float(timeout)):
                    stopped_via = "sigterm"
                elif force:
                    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(live_pid, sigkill)
                    _wait_for_process_exit(resolved_dir, live_pid, _SIGKILL_WAIT_SECS)
                    stopped_via = "sigkill"
                else:
                    raise ServiceError(
                        f"Process {live_pid} for run {inspection.name!r} did not exit within "
                        f"{timeout:.1f}s.",
                        hint="Re-run with --force to send SIGKILL, or increase --timeout.",
                    )

    removed_unit: Path | None = None
    if clean and unit_name is not None:
        with contextlib.suppress(ServiceError):
            _run_systemctl(runner, ["disable", unit_name], action=f"disable {unit_name}")
        if unit_path is not None and unit_path.is_file():
            unit_path.unlink()
            removed_unit = unit_path
        _run_systemctl(runner, ["daemon-reload"], action="daemon-reload")

    mark_manifest_stopped(resolved_dir, clear_unit_name=clean)

    return StopResult(
        name=inspection.name,
        state_dir=resolved_dir,
        previous_status=prev_status,
        status=RunStatus.STOPPED,
        stopped_via=stopped_via,
        pid=signaled_pid,
        unit_name=None if clean else unit_name,
        cleaned=clean,
        removed_unit_path=removed_unit,
    )


__all__ = [
    "RUN_MANIFEST_FILENAME",
    "CommandResult",
    "CommandRunner",
    "RunInspection",
    "RunManifest",
    "RunStatus",
    "ServiceError",
    "ServiceInstallResult",
    "StopResult",
    "build_service_exec_start",
    "default_command_runner",
    "default_run_name",
    "default_runs_root",
    "default_systemd_user_dir",
    "inspect_run_status",
    "install_and_start_service",
    "is_pid_alive",
    "load_run_manifest",
    "mark_manifest_started",
    "mark_manifest_stopped",
    "probe_state_lock",
    "render_systemd_unit",
    "resolve_run_dir",
    "sanitize_run_name",
    "save_run_manifest",
    "stop_run",
    "unit_name_for_run",
]
