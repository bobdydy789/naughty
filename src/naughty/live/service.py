"""Systemd ``--user`` service installation, run manifests, fleet inspection, logs, and stop."""

import os
import re
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal
lazy import collections
lazy import contextlib
lazy import json
lazy import math
lazy import signal
lazy import subprocess
lazy import threading
lazy import time
lazy from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
lazy from dataclasses import asdict, replace
lazy from datetime import UTC, datetime

from naughty.expr import NaughtyError
from naughty.live.watchdog import DEFAULT_WATCHDOG_SECS, require_finite_secs
lazy from naughty.adapters._http import atomic_write_file
lazy from naughty.compiler.risk import RiskLimits, RiskOnTrip
lazy from naughty.live.ledger import LEDGER_FILENAME, LiveLedgerReader
lazy from naughty.live.state import (
    EVENTS_FILENAME,
    _atomic_write_json,
    consume_flatten_request,
    has_flatten_request,
    read_strategy_halt_status,
    write_flatten_request,
    write_halt_request,
    write_resume_request,
)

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
    "BINANCE_API_SECRET",
    "BINANCE_US_API_SECRET",
    "BYBIT_API_SECRET",
    "OKX_API_SECRET",
    "OKX_API_PASSPHRASE",
    "KRAKEN_API_SECRET",
    "DERIBIT_API_SECRET",
    "DYDX_PRIVATE_KEY",
    "DYDX_MNEMONIC",
    "COINBASE_API_SECRET",
    "POLYMARKET_PRIVATE_KEY",
    "KALSHI_PRIVATE_KEY",
    "NAUGHTY_OPS_TOKEN",
    "NAUGHTY_OPS_CONTROL_TOKEN",
    "NAUGHTY_WEBHOOK_URL",
    "NAUGHTY_TELEGRAM_BOT_TOKEN",
    "NAUGHTY_DISCORD_WEBHOOK_URL",
)
_FORBIDDEN_UNIT_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b[A-Z][A-Z0-9_]*(?:_PRIVATE_KEY|_API_SECRET|_API_PASSPHRASE|_SECRET_KEY|_AUTH_TOKEN|_BOT_TOKEN|_OPS_TOKEN|_CONTROL_TOKEN|_WEBHOOK_URL)\b"
    r"|https?://(?:discord(?:app)?\.com/api/webhooks/|api\.telegram\.org/bot))"
)
type LogSource = Literal["auto", "events", "journal"]
type ResolvedLogSource = Literal["events", "journal"]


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


_STATUS_SORT_ORDER: Final[frozendict[RunStatus, int]] = frozendict(
    {
        RunStatus.RUNNING: 0,
        RunStatus.STALE: 1,
        RunStatus.STOPPED: 2,
        RunStatus.UNKNOWN: 3,
    }
)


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
        return {**asdict(self), "symbols": list(self.symbols)}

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
    halted: bool = False
    risk_tripped: bool = False
    halt_reason: str | None = None


@dataclass(frozen=True, slots=True)
class HaltResult:
    """Result of ``halt_run(...)`` or ``resume_run(...)``."""

    name: str
    state_dir: Path
    status: RunStatus
    action: Literal["halt", "resume"]
    reason: str
    request_written: bool
    request_path: Path | None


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
    flatten_requested: bool = False


@dataclass(frozen=True, slots=True)
class FlattenResult:
    """Result of ``flatten_run(...)``."""

    name: str
    state_dir: Path
    previous_status: RunStatus
    status: RunStatus
    stopped_via: str
    flattened: bool
    reason: str
    pid: int | None
    unit_name: str | None
    cleaned: bool
    removed_unit_path: Path | None
    ledger_open_positions: int = 0


# ---------------------------------------------------------------------------
# Path & Naming Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _resolve_xdg_dir(override_env: str, xdg_env: str, xdg_sub: str, home_sub: str) -> Path:
    if env_dir := os.environ.get(override_env, "").strip():
        return Path(env_dir).expanduser().resolve()
    if xdg_dir := os.environ.get(xdg_env, "").strip():
        return (Path(xdg_dir).expanduser() / xdg_sub).resolve()
    return (Path.home() / home_sub).resolve()


def default_runs_root() -> Path:
    """Return default runs root (NAUGHTY_RUNS_DIR, XDG_DATA_HOME, or ~/.local/share)."""
    return _resolve_xdg_dir(
        "NAUGHTY_RUNS_DIR", "XDG_DATA_HOME", "naughty/runs", ".local/share/naughty/runs"
    )


def default_systemd_user_dir() -> Path:
    """Return systemd user unit dir (NAUGHTY_SYSTEMD_USER_DIR, XDG_CONFIG_HOME, or ~/.config)."""
    return _resolve_xdg_dir(
        "NAUGHTY_SYSTEMD_USER_DIR", "XDG_CONFIG_HOME", "systemd/user", ".config/systemd/user"
    )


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
        payload = json.loads(path.read_text())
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
    _default_current_pid: bool = True,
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
        pid=(os.getpid() if _default_current_pid else None) if pid is None else pid,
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
        tool = cmd[0] if cmd else "systemd"
        raise ServiceError(
            f"Command not found: {tool!r}.",
            hint=f"Ensure systemd (`{tool} --user`) is available on this Linux host.",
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
            stat_text = proc_stat.read_text(errors="ignore")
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

    halted, risk_tripped, halt_reason = read_strategy_halt_status(resolved_dir)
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
        halted=halted,
        risk_tripped=risk_tripped,
        halt_reason=halt_reason,
    )


def list_runs(
    *,
    runs_root: str | Path | None = None,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
    statuses: Collection[RunStatus] | None = None,
) -> tuple[RunInspection, ...]:
    """Discover and inspect all runs under ``runs_root`` (default: ``default_runs_root()``).

    Surfaces ``RUNNING`` and crashed ``STALE`` runs first, followed by ``STOPPED`` and
    ``UNKNOWN``, sorted alphabetically by run name within each status.
    """
    root = Path(runs_root).expanduser().resolve() if runs_root is not None else default_runs_root()
    if not root.is_dir():
        return ()
    allowed = frozenset(statuses) if statuses is not None else None
    inspections: list[RunInspection] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.name.startswith(".") or not child.is_dir():
            continue
        insp = inspect_run_status(
            child,
            systemd_dir=systemd_dir,
            command_runner=command_runner,
        )
        if allowed is not None and insp.status not in allowed:
            continue
        inspections.append(insp)
    inspections.sort(key=lambda r: (_STATUS_SORT_ORDER[r.status], r.name))
    return tuple(inspections)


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
    venue: str | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    params: Sequence[str] | None = None,
    capital: float | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int | None = None,
    warmup_bars: int | None = None,
    trader_id: str | None = None,
    universe_refresh_secs: float | None = None,
    no_settle_funding: bool = False,
    stale_feed_timeout: str | float | None = None,
    equity_snapshot_interval: str | float | None = None,
    events_max_mb: float | None = None,
    events_backups: int | None = None,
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
    risk_limits: RiskLimits | None = None,
    flatten_on_stop: bool = False,
    on_disconnect: str | None = None,
    allocated_capital: float | None = None,
    isolate_positions: bool = False,
    python_executable: str | None = None,
) -> str:
    """Build systemd ``ExecStart`` invoking ``<python> -m naughty run <mode> ...``.

    Strips ``--service`` / ``--env-file`` / output flags and pins resolved ``--state-dir`` and
    ``--name`` plus absolute target paths when targeting a file.
    """
    exe = python_executable or sys.executable
    cmd: list[str] = [exe, "-m", "naughty", "run", mode, target]

    def _add_opts(pairs: Sequence[tuple[str, object]]) -> None:
        for flag, val in pairs:
            if val is not None:
                cmd.extend((flag, str(val)))

    _add_opts((("--timeframe", timeframe), ("--venue", venue), ("--symbol", symbol)))
    if symbols:
        cmd.extend([*("--symbols", sym) for sym in symbols])
    if params:
        cmd.extend([*("--param", param) for param in params])
    if mode in {"paper", "signal-feed"} and capital is not None:
        cmd.extend(("--capital", str(capital)))
    cmd.extend(("--name", name, "--state-dir", str(state_dir.resolve())))
    _add_opts((("--max-seconds", max_seconds),))
    if hydrate_warmup:
        cmd.append("--hydrate-warmup")
    _add_opts(
        (
            ("--warmup-minutes", warmup_minutes),
            ("--warmup-bars", warmup_bars),
            ("--trader-id", trader_id),
            ("--universe-refresh-secs", universe_refresh_secs),
            ("--stale-feed-timeout", stale_feed_timeout),
            ("--equity-snapshot-interval", equity_snapshot_interval),
            ("--events-max-mb", events_max_mb),
            ("--events-backups", events_backups),
        )
    )
    if no_settle_funding:
        cmd.append("--no-settle-funding")
    if flatten_on_stop:
        cmd.append("--flatten-on-stop")
    _add_opts((("--allocated-capital", allocated_capital),))
    if isolate_positions:
        cmd.append("--isolate-positions")
    if risk_limits is not None:
        _add_opts(
            (
                ("--max-drawdown-pct", risk_limits.max_drawdown_pct),
                ("--max-daily-loss-pct", risk_limits.max_daily_loss_pct),
                ("--max-daily-loss-usd", risk_limits.max_daily_loss_usd),
                ("--max-order-notional-usd", risk_limits.max_order_notional_usd),
                ("--max-gross-leverage", risk_limits.max_gross_leverage),
                ("--max-consecutive-rejections", risk_limits.max_consecutive_rejections),
            )
        )
        on_trip_val = (
            risk_limits.on_trip.value
            if isinstance(risk_limits.on_trip, RiskOnTrip)
            else str(risk_limits.on_trip)
        )
        if on_trip_val != RiskOnTrip.FLATTEN_AND_HALT.value:
            cmd.extend(("--risk-on-trip", on_trip_val))
        if risk_limits.stop_on_trip:
            cmd.append("--stop-on-trip")
    if mode == "signal-feed":
        _add_opts(
            (
                ("--host", signal_host),
                ("--port", signal_port),
                ("--account", signal_account),
                ("--advertise-url", signal_advertise_url),
                ("--exec-style", signal_exec_style),
                ("--disconnect-flatten-after-ms", signal_disconnect_flatten_after_ms),
                ("--max-notional-usd", signal_max_notional_usd),
            )
        )
        if signal_symbol_map:
            cmd.extend([*("--symbol-map", mapping) for mapping in signal_symbol_map])
        if signal_no_announce:
            cmd.append("--no-announce")
    if mode == "live":
        _add_opts((("--account-address", account_address), ("--vault-address", vault_address)))
        if confirm_live:
            cmd.append("--confirm-live")
    if on_disconnect and on_disconnect != "restart":
        cmd.extend(("--on-disconnect", str(on_disconnect)))
    return " ".join(_quote_systemd_arg(tok) for tok in cmd)


def render_systemd_unit(
    *,
    name: str,
    mode: str,
    strategy_name: str,
    exec_start: str,
    working_dir: Path,
    env_file: Path | None = None,
    watchdog_sec: int | float | None = DEFAULT_WATCHDOG_SECS,
) -> str:
    """Render a systemd ``--user`` unit file (never embedding private keys inline).

    Defaults to ``Type=notify`` + ``WatchdogSec=60s``; ``watchdog_sec=None`` uses ``Type=simple``.
    """
    eff_watchdog = require_finite_secs(watchdog_sec, "watchdog_sec", allow_none=True)

    desc = _sanitize_systemd_description(f"naughty {mode} run: {name} ({strategy_name})")
    lines = [
        "[Unit]",
        f"Description={desc}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=notify" if eff_watchdog is not None else "Type=simple",
        f"WorkingDirectory={_quote_systemd_arg(str(working_dir.resolve()), escape_dollar=False)}",
        "Environment=PYTHONUNBUFFERED=1",
    ]
    if env_file is not None:
        env_quoted = _quote_systemd_arg(str(env_file.resolve()), escape_dollar=False)
        lines.append(f"EnvironmentFile={env_quoted}")
    lines.append(f"ExecStart={exec_start}")
    if eff_watchdog is not None:
        wd_fmt = f"{int(eff_watchdog)}s" if eff_watchdog.is_integer() else f"{eff_watchdog:g}s"
        lines.extend(("TimeoutStartSec=180", f"WatchdogSec={wd_fmt}"))
    lines.extend(
        [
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
    if secret_match := _FORBIDDEN_UNIT_SECRET_RE.search(content):
        raise ServiceError(
            f"Refusing to write secret {secret_match.group(0)} inline in systemd unit file."
        )
    return content


def _atomic_write_text(path: Path, text: str) -> None:
    def _write(tmp: Path) -> None:
        with tmp.open("w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())

    atomic_write_file(path, _write)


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
    watchdog_sec: int | float | None = DEFAULT_WATCHDOG_SECS,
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
        watchdog_sec=watchdog_sec,
    )
    _atomic_write_text(unit_path, unit_text)

    runner = command_runner or default_command_runner
    _run_systemctl(runner, ["daemon-reload"], action="daemon-reload")
    # Persist unit_name before `enable --now` so failed Type=notify starts stay cleanable.
    mark_manifest_started(
        state_dir=resolved_state,
        name=slug,
        mode=mode,
        strategy_name=strategy_name,
        target=target,
        timeframe=timeframe,
        symbols=symbols,
        pid=None,
        unit_name=unit_name,
        _default_current_pid=False,
    )
    _run_systemctl(runner, ["enable", "--now", unit_name], action=f"enable --now {unit_name}")
    manifest_path = resolved_state / RUN_MANIFEST_FILENAME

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
    flatten: bool = False,
    flatten_reason: str = "cli_stop_flatten",
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> StopResult:
    """Stop a systemd-backed or foreground PID-backed run, optionally removing its unit file.

    When ``flatten=True`` and the run is active, writes ``<state_dir>/.flatten_request`` before
    signaling shutdown so ``NaughtyStrategy.on_stop()`` cancels open orders and submits
    ``reduce_only`` closes prior to exit.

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

    is_active = (unit_name is not None and inspection.unit_active) or inspection.lock_held
    flatten_written = False
    if flatten and is_active:
        write_flatten_request(resolved_dir, reason=flatten_reason)
        flatten_written = True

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

    if flatten_written and stopped_via in ("already_stopped", "sigkill"):
        consume_flatten_request(resolved_dir)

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
        flatten_requested=flatten_written,
    )


def _count_ledger_open_positions(state_dir: Path) -> int:
    db_path = state_dir / LEDGER_FILENAME
    if not db_path.is_file():
        return 0
    try:
        with LiveLedgerReader(db_path) as reader:
            return len(reader.positions())
    except Exception:
        return 0


def _control_run(
    state_dir: str | Path,
    *,
    action: Literal["halt", "resume"],
    reason: str,
    require_active: bool,
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> HaltResult:
    inspection = inspect_run_status(
        state_dir,
        systemd_dir=systemd_dir,
        command_runner=command_runner or default_command_runner,
    )
    resolved_dir = inspection.state_dir
    is_active = (
        inspection.unit_name is not None and inspection.unit_active
    ) or inspection.lock_held
    req_path: Path | None = None
    if not require_active or is_active:
        writer = write_halt_request if action == "halt" else write_resume_request
        req_path = writer(resolved_dir, reason=reason)
    return HaltResult(
        name=inspection.name,
        state_dir=resolved_dir,
        status=inspection.status,
        action=action,
        reason=reason,
        request_written=req_path is not None,
        request_path=req_path,
    )


def halt_run(
    state_dir: str | Path,
    *,
    reason: str = "cli_halt",
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> HaltResult:
    """Signal a running managed session to enter reduce-only halt mode."""
    return _control_run(
        state_dir,
        action="halt",
        reason=reason,
        require_active=True,
        systemd_dir=systemd_dir,
        command_runner=command_runner,
    )


def resume_run(
    state_dir: str | Path,
    *,
    reason: str = "cli_resume",
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> HaltResult:
    """Signal a halted managed session to clear halt state and resume new entries."""
    return _control_run(
        state_dir,
        action="resume",
        reason=reason,
        require_active=False,
        systemd_dir=systemd_dir,
        command_runner=command_runner,
    )


def flatten_run(
    state_dir: str | Path,
    *,
    timeout: float = 15.0,
    force: bool = False,
    clean: bool = False,
    reason: str = "cli_flatten",
    systemd_dir: Path | None = None,
    command_runner: CommandRunner | None = None,
) -> FlattenResult:
    """Trigger emergency flatten on a running managed session and stop it cleanly.

    Writes ``<state_dir>/.flatten_request`` and stops the running process/service so
    ``NaughtyStrategy.on_stop()`` cancels all open orders and submits ``reduce_only`` closes.
    If the run is not currently active, does not leave a stale request file behind and reports
    any open positions still recorded in ``ledger.db``.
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
    is_active = (inspection.unit_name is not None and inspection.unit_active) or (
        inspection.lock_held
    )
    if not is_active:
        return FlattenResult(
            name=inspection.name,
            state_dir=resolved_dir,
            previous_status=inspection.status,
            status=inspection.status,
            stopped_via="not_running",
            flattened=False,
            reason=reason,
            pid=inspection.pid,
            unit_name=inspection.unit_name,
            cleaned=False,
            removed_unit_path=None,
            ledger_open_positions=_count_ledger_open_positions(resolved_dir),
        )

    stop_res = stop_run(
        resolved_dir,
        timeout=timeout,
        force=force,
        clean=clean,
        flatten=True,
        flatten_reason=reason,
        systemd_dir=systemd_dir,
        command_runner=runner,
    )
    still_pending = has_flatten_request(resolved_dir)
    if still_pending:
        consume_flatten_request(resolved_dir)
    open_positions = _count_ledger_open_positions(resolved_dir)
    flattened = bool(
        stop_res.flatten_requested
        and not still_pending
        and stop_res.stopped_via not in ("already_stopped", "sigkill")
        and open_positions == 0
    )
    return FlattenResult(
        name=stop_res.name,
        state_dir=stop_res.state_dir,
        previous_status=stop_res.previous_status,
        status=stop_res.status,
        stopped_via=stop_res.stopped_via,
        flattened=flattened,
        reason=reason,
        pid=stop_res.pid,
        unit_name=stop_res.unit_name,
        cleaned=stop_res.cleaned,
        removed_unit_path=stop_res.removed_unit_path,
        ledger_open_positions=open_positions,
    )


# ---------------------------------------------------------------------------
# Run Logs (events.jsonl & journalctl --user)
# ---------------------------------------------------------------------------


def _parse_iso_ts_ns(raw: str | None) -> int | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt_utc - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def resolve_log_source(
    inspection: RunInspection,
    *,
    source: LogSource = "auto",
) -> tuple[ResolvedLogSource, Path | None, str | None]:
    """Resolve log source for a run -> ``(resolved_source, events_path, unit_name)``."""
    events_path = inspection.state_dir / EVENTS_FILENAME
    has_events = events_path.is_file()
    has_nonempty_events = False
    if has_events:
        with contextlib.suppress(OSError):
            has_nonempty_events = events_path.stat().st_size > 0
    unit_name = inspection.unit_name

    if source == "events":
        return "events", events_path, unit_name
    if source == "journal":
        return (
            "journal",
            events_path if has_events else None,
            unit_name or unit_name_for_run(inspection.name),
        )
    if has_nonempty_events:
        return "events", events_path, unit_name
    if unit_name is not None:
        return "journal", events_path if has_events else None, unit_name
    if has_events:
        return "events", events_path, None
    raise ServiceError(
        f"No logs found for run {inspection.name!r} in {inspection.state_dir}.",
        hint=(
            f"Expected {events_path} or a systemd unit. Pass `--source journal` to query "
            f"`journalctl --user -u {unit_name_for_run(inspection.name)}`."
        ),
    )


def _parse_event_json_line(raw_line: str) -> dict[str, Any] | None:
    stripped = raw_line.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _event_record_matches(
    record: Mapping[str, Any] | None,
    *,
    events: frozenset[str] | None,
    since_ns: int | None,
) -> bool:
    if events is not None:
        if record is None:
            return False
        if str(record.get("event", "")) not in events:
            return False
    if since_ns is not None:
        if record is None:
            return False
        raw_ts = record.get("ts_utc")
        ts_ns = _parse_iso_ts_ns(str(raw_ts)) if raw_ts is not None else None
        if ts_ns is None or ts_ns < since_ns:
            return False
    return True


def _iter_events_log_paths(events_path: Path, *, include_rotated: bool) -> list[Path]:
    """Return existing event log files in oldest-to-newest order (``.<N>`` .. ``.1``, active)."""
    if not include_rotated:
        return [events_path]
    prefix = f"{events_path.name}."
    rotated: list[tuple[int, Path]] = []
    with contextlib.suppress(OSError):
        for entry in events_path.parent.iterdir():
            name = entry.name
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix) :]
            if suffix.isdigit() and (idx := int(suffix)) >= 1 and entry.is_file():
                rotated.append((idx, entry))
    rotated.sort(key=lambda item: item[0], reverse=True)
    return [*(p for _, p in rotated), events_path]


def _iter_matching_events(
    paths: Sequence[Path],
    *,
    events: frozenset[str] | None,
    since_ns: int | None,
) -> Iterator[tuple[str, dict[str, Any] | None]]:
    for path in paths:
        try:
            fh = path.open("r", encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        with fh:
            for line in fh:
                raw = line.rstrip("\r\n")
                if not raw:
                    continue
                parsed = _parse_event_json_line(raw)
                if _event_record_matches(parsed, events=events, since_ns=since_ns):
                    yield raw, parsed


def read_events_log(
    events_path: Path,
    *,
    lines: int = 50,
    events: Collection[str] | None = None,
    since_ns: int | None = None,
    include_rotated: bool = True,
) -> tuple[list[tuple[str, dict[str, Any] | None]], int]:
    """Read trailing matching lines from ``events.jsonl`` and rotated backups."""
    if lines < 0:
        raise ValueError(f"lines must be >= 0, got {lines!r}.")
    if not events_path.is_file():
        raise FileNotFoundError(f"Events log file not found: {events_path}")
    allowed_events = frozenset(events) if events else None
    window: collections.deque[tuple[str, dict[str, Any] | None]] = collections.deque(
        maxlen=lines if lines > 0 else None
    )
    total_matched = 0
    paths = _iter_events_log_paths(events_path, include_rotated=include_rotated)
    for item in _iter_matching_events(paths, events=allowed_events, since_ns=since_ns):
        total_matched += 1
        window.append(item)
    return list(window), total_matched


def _read_complete_lines_from(path: Path, offset: int) -> tuple[list[str], int]:
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
    except FileNotFoundError:
        return [], offset
    if not chunk:
        return [], offset
    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return [], offset
    complete = chunk[: last_nl + 1]
    decoded = [
        part.decode("utf-8", errors="replace").rstrip("\r\n")
        for part in complete.splitlines()
        if part.strip()
    ]
    return decoded, offset + len(complete)


def _read_new_complete_lines(
    events_path: Path,
    offset: int,
    prev_file_id: tuple[int, int] | None,
) -> tuple[list[str], int, tuple[int, int] | None]:
    try:
        st = events_path.stat()
    except FileNotFoundError:
        return [], offset, prev_file_id
    file_id = (st.st_dev, st.st_ino)
    rotated_tail: list[str] = []
    if prev_file_id is not None and file_id != prev_file_id:
        rotated_paths = _iter_events_log_paths(events_path, include_rotated=True)[:-1]
        matched_idx: int | None = None
        for idx, cand in enumerate(rotated_paths):
            try:
                cst = cand.stat()
            except FileNotFoundError:
                continue
            if (cst.st_dev, cst.st_ino) == prev_file_id:
                matched_idx = idx
                if cst.st_size > offset:
                    tail, _ = _read_complete_lines_from(cand, offset)
                    rotated_tail.extend(tail)
                break
        if matched_idx is not None:
            for newer in rotated_paths[matched_idx + 1 :]:
                tail, _ = _read_complete_lines_from(newer, 0)
                rotated_tail.extend(tail)
        eff_offset = 0
    else:
        eff_offset = offset
    if st.st_size < eff_offset:
        eff_offset = 0
    if st.st_size == eff_offset:
        return rotated_tail, eff_offset, file_id
    decoded, new_offset = _read_complete_lines_from(events_path, eff_offset)
    if rotated_tail:
        return [*rotated_tail, *decoded], new_offset, file_id
    return decoded, new_offset, file_id


def follow_events_log(
    events_path: Path,
    *,
    on_record: Callable[[str, dict[str, Any] | None], None],
    lines: int = 50,
    events: Collection[str] | None = None,
    since_ns: int | None = None,
    poll_interval: float = 0.2,
    stop_event: threading.Event | None = None,
    include_rotated: bool = True,
) -> int:
    """Emit trailing lines from ``events.jsonl`` and follow newly appended lines until stopped."""
    if lines < 0:
        raise ValueError(f"lines must be >= 0, got {lines!r}.")
    if not events_path.is_file():
        raise FileNotFoundError(f"Events log file not found: {events_path}")
    allowed_events = frozenset(events) if events else None
    window: collections.deque[tuple[str, dict[str, Any] | None]] = collections.deque(
        maxlen=lines if lines > 0 else None
    )
    if include_rotated:
        rot_paths = _iter_events_log_paths(events_path, include_rotated=True)[:-1]
        window.extend(_iter_matching_events(rot_paths, events=allowed_events, since_ns=since_ns))
    initial_lines, offset, file_id = _read_new_complete_lines(events_path, 0, None)
    for raw in initial_lines:
        parsed = _parse_event_json_line(raw)
        if _event_record_matches(parsed, events=allowed_events, since_ns=since_ns):
            window.append((raw, parsed))

    emitted = 0
    for raw, parsed in window:
        on_record(raw, parsed)
        emitted += 1

    sleep_secs = max(0.01, float(poll_interval))
    while stop_event is None or not stop_event.is_set():
        new_lines, offset, file_id = _read_new_complete_lines(events_path, offset, file_id)
        for raw in new_lines:
            parsed = _parse_event_json_line(raw)
            if _event_record_matches(parsed, events=allowed_events, since_ns=since_ns):
                on_record(raw, parsed)
                emitted += 1
        if stop_event is not None:
            if stop_event.wait(sleep_secs):
                break
        else:
            time.sleep(sleep_secs)
    return emitted


def build_journalctl_command(
    unit_name: str,
    *,
    lines: int = 50,
    follow: bool = False,
    since: str | None = None,
    output_json: bool = False,
) -> list[str]:
    """Build ``journalctl --user -u <unit_name> ...`` command list."""
    if lines < 0:
        raise ValueError(f"lines must be >= 0, got {lines!r}.")
    cmd = ["journalctl", "--user", "-u", unit_name, "--no-pager"]
    cmd.extend(["-n", str(lines) if lines > 0 else "all"])
    if follow:
        cmd.append("-f")
    if since is not None:
        cmd.extend(["--since", since])
    if output_json:
        cmd.extend(["-o", "json"])
    return cmd


def stream_journal_logs(
    unit_name: str,
    *,
    lines: int = 50,
    follow: bool = False,
    since: str | None = None,
    output_json: bool = False,
    on_line: Callable[[str], None] | None = None,
    command_runner: CommandRunner | None = None,
) -> CommandResult:
    """Read or stream ``journalctl --user`` logs for ``unit_name``."""
    cmd = build_journalctl_command(
        unit_name,
        lines=lines,
        follow=follow,
        since=since,
        output_json=output_json,
    )
    if command_runner is not None or not follow:
        runner = command_runner or default_command_runner
        res = runner(cmd)
        if res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ServiceError(
                f"journalctl --user failed for {unit_name}: {detail}",
                hint="Verify systemd user journal is available (`journalctl --user -n 5`).",
            )
        if on_line is not None and res.stdout:
            for raw_line in res.stdout.splitlines():
                on_line(raw_line)
        return res

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as exc:
        raise ServiceError(
            "Command not found: 'journalctl'.",
            hint="Ensure systemd (`journalctl --user`) is available on this Linux host.",
        ) from exc

    assert proc.stdout is not None
    assert proc.stderr is not None
    stderr_text = ""
    try:
        for raw_line in proc.stdout:
            if on_line is not None:
                on_line(raw_line.rstrip("\r\n"))
        rc = proc.wait()
        stderr_text = proc.stderr.read()
    except KeyboardInterrupt:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        proc.stdout.close()
        proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)

    if rc != 0:
        detail = stderr_text.strip() or f"exit code {rc}"
        raise ServiceError(
            f"journalctl --user failed for {unit_name}: {detail}",
            hint="Verify systemd user journal is available (`journalctl --user -n 5`).",
        )
    return CommandResult(returncode=0, stdout="", stderr=stderr_text)


__all__ = [
    "RUN_MANIFEST_FILENAME",
    "CommandResult",
    "CommandRunner",
    "FlattenResult",
    "HaltResult",
    "LogSource",
    "ResolvedLogSource",
    "RunInspection",
    "RunManifest",
    "RunStatus",
    "ServiceError",
    "ServiceInstallResult",
    "StopResult",
    "build_journalctl_command",
    "build_service_exec_start",
    "default_command_runner",
    "default_run_name",
    "default_runs_root",
    "default_systemd_user_dir",
    "flatten_run",
    "follow_events_log",
    "halt_run",
    "inspect_run_status",
    "install_and_start_service",
    "is_pid_alive",
    "list_runs",
    "load_run_manifest",
    "mark_manifest_started",
    "mark_manifest_stopped",
    "probe_state_lock",
    "read_events_log",
    "render_systemd_unit",
    "resolve_log_source",
    "resolve_run_dir",
    "resume_run",
    "sanitize_run_name",
    "save_run_manifest",
    "stop_run",
    "stream_journal_logs",
    "unit_name_for_run",
]
