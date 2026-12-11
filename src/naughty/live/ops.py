"""Fleet-wide live operations HTTP server, Prometheus metrics, and crash/event watcher daemon."""

import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final, Self
lazy import contextlib
lazy import ipaddress
lazy import json
lazy import secrets
lazy from http import HTTPStatus
lazy from urllib.parse import parse_qs, unquote, urlsplit

from naughty.live._defaults import (
    DEFAULT_OPS_HOST,
    DEFAULT_OPS_MAX_BODY_BYTES,
    DEFAULT_OPS_POLL_SECS,
    DEFAULT_OPS_PORT,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_TIMEOUT_MS,
)
from naughty.live.sinks import (
    EventSeverity,
    EventSinkProtocol,
    LiveEvent,
    make_live_event,
    webhook_sink_from_env,
)
lazy from naughty.live.ledger import (
    LEDGER_FILENAME,
    LEDGER_SCHEMA_VERSION,
    LiveLedgerReader,
    ledger_schema_prompt,
)
lazy from naughty.live.service import (
    CommandRunner,
    RunInspection,
    RunStatus,
    default_runs_root,
    flatten_run,
    halt_run,
    list_runs,
    resume_run,
    sanitize_run_name,
)

logger = logging.getLogger(__name__)

_OPS_MAX_CONCURRENT_REQUESTS: Final[int] = 64
_VALID_SEVERITIES: Final[frozenset[str]] = frozenset(s.value for s in EventSeverity)
_VALID_EXPOSURE_MODES: Final[tuple[str, ...]] = ("live", "paper", "signal-feed", "all")


class _BoundedOpsHTTPServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` that bounds concurrent worker threads."""

    def __init__(
        self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]
    ) -> None:
        self._worker_sem = threading.BoundedSemaphore(_OPS_MAX_CONCURRENT_REQUESTS)
        super().__init__(server_address, handler_cls)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._worker_sem.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._worker_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._worker_sem.release()


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class OpsServerConfig:
    """Configuration for ``OpsServer`` / ``naughty ops serve``."""

    runs_dir: Path | None = None
    host: str = DEFAULT_OPS_HOST
    port: int = DEFAULT_OPS_PORT
    read_token: str | None = None
    control_token: str | None = None
    allow_control: bool = False
    poll_interval_secs: float = DEFAULT_OPS_POLL_SECS
    max_body_bytes: int = DEFAULT_OPS_MAX_BODY_BYTES
    default_sql_max_rows: int = DEFAULT_SQL_MAX_ROWS
    default_sql_timeout_ms: int = DEFAULT_SQL_TIMEOUT_MS
    event_sink: EventSinkProtocol | None = None
    command_runner: CommandRunner | None = None
    systemd_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.read_token and not _is_loopback_host(self.host):
            raise ValueError(
                f"Binding OpsServer to non-loopback host {self.host!r} requires read_token "
                "(set NAUGHTY_OPS_TOKEN)."
            )


def ops_config_from_env(
    *,
    runs_dir: str | Path | None = None,
    host: str = DEFAULT_OPS_HOST,
    port: int = DEFAULT_OPS_PORT,
    allow_control: bool = False,
    poll_interval_secs: float = DEFAULT_OPS_POLL_SECS,
    event_sink: EventSinkProtocol | None = None,
) -> OpsServerConfig:
    """Build ``OpsServerConfig`` reading tokens and optional webhook sink from environment."""
    return OpsServerConfig(
        runs_dir=Path(runs_dir).expanduser().resolve()
        if runs_dir is not None
        else default_runs_root(),
        host=host,
        port=int(port),
        read_token=(os.environ.get("NAUGHTY_OPS_TOKEN") or "").strip() or None,
        control_token=(os.environ.get("NAUGHTY_OPS_CONTROL_TOKEN") or "").strip() or None,
        allow_control=bool(allow_control),
        poll_interval_secs=float(poll_interval_secs),
        event_sink=event_sink if event_sink is not None else webhook_sink_from_env(),
    )


def _resolve_contained_run_dir(runs_dir: Path, raw_name: str) -> Path | None:
    cleaned = unquote(raw_name).strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in (".", ".."):
        return None
    try:
        if sanitize_run_name(cleaned) != cleaned:
            return None
    except ValueError:
        return None
    root = runs_dir.resolve()
    candidate = (root / cleaned).resolve()
    return (
        candidate
        if candidate.is_relative_to(root) and candidate != root and candidate.is_dir()
        else None
    )


def _decode_event_data(data_json: str) -> dict[str, Any]:
    if not data_json:
        return {}
    try:
        parsed = json.loads(data_json)
    except Exception:
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _read_run_ledger_summary(state_dir: Path) -> dict[str, Any]:
    db_path = state_dir / LEDGER_FILENAME
    summary: dict[str, Any] = {
        "has_ledger": False,
        "schema_version": None,
        "environment": None,
        "equity": None,
        "net_pnl": None,
        "unrealized_pnl": None,
        "open_positions": 0,
        "latest_critical_event": None,
    }
    if not db_path.is_file():
        return summary
    try:
        with LiveLedgerReader(db_path) as rdr:
            meta = rdr.meta()
            pnl = rdr.query_report().summary
            crit = rdr.events(min_severity="critical", limit=1, newest_first=True)
            summary.update(
                has_ledger=True,
                schema_version=rdr.schema_version,
                environment=meta.environment if meta is not None else None,
                equity=pnl.equity,
                net_pnl=pnl.net_pnl,
                unrealized_pnl=pnl.unrealized_pnl,
                open_positions=len(rdr.positions()),
                latest_critical_event=(
                    {
                        "id": crit[0].id,
                        "ts_event": crit[0].ts_event,
                        "event": crit[0].event,
                        "symbol": crit[0].symbol,
                        "message": crit[0].message,
                    }
                    if crit
                    else None
                ),
            )
    except Exception as exc:
        logger.debug("ops ledger summary skipped for %s: %s", state_dir, exc)
    return summary


def _run_payload(ins: RunInspection, ledger_summary: dict[str, Any]) -> dict[str, Any]:
    m = ins.manifest
    return {
        "name": ins.name,
        "status": ins.status.value,
        "mode": m.mode if m is not None else None,
        "strategy_name": m.strategy_name if m is not None else None,
        "timeframe": m.timeframe if m is not None else None,
        "symbols": list(m.symbols) if m is not None else [],
        "pid": ins.pid,
        "unit_name": ins.unit_name,
        "unit_active": ins.unit_active,
        "halted": ins.halted,
        "risk_tripped": ins.risk_tripped,
        "halt_reason": ins.halt_reason,
        "started_at_utc": m.started_at_utc if m is not None else None,
        "stopped_at_utc": m.stopped_at_utc if m is not None else None,
        "state_dir": str(ins.state_dir),
        **ledger_summary,
    }


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@dataclass(slots=True)
class _ExposureBucket:
    mode: str
    environment: str
    symbol: str
    net_qty: float = 0.0
    gross_qty: float = 0.0
    net_notional_usd: float = 0.0
    gross_notional_usd: float = 0.0
    unrealized_pnl: float = 0.0
    has_long: bool = False
    has_short: bool = False
    runs: list[dict[str, Any]] = field(default_factory=list)


class _FleetWatcher:
    """Background watcher caching fleet status snapshots and relaying crashes/events."""

    def __init__(self, config: OpsServerConfig) -> None:
        self._cfg = config
        self._runs_dir = (config.runs_dir or default_runs_root()).resolve()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status_baselines: dict[str, RunStatus] = {}
        self._event_watermarks: dict[str, int] = {}
        self._cached_runs: list[dict[str, Any]] = []

    def _scan_runs(self) -> tuple[tuple[RunInspection, ...], list[dict[str, Any]]]:
        inspections = list_runs(
            runs_root=self._runs_dir,
            systemd_dir=self._cfg.systemd_dir,
            command_runner=self._cfg.command_runner,
        )
        return inspections, [
            _run_payload(ins, _read_run_ledger_summary(ins.state_dir)) for ins in inspections
        ]

    @staticmethod
    def _max_event_id(state_dir: Path) -> int:
        db_path = state_dir / LEDGER_FILENAME
        if not db_path.is_file():
            return 0
        try:
            with LiveLedgerReader(db_path) as rdr:
                return rdr.max_event_id()
        except Exception:
            return 0

    def seed(self) -> None:
        """Seed status baselines and event watermarks so startup never re-pages history."""
        inspections, enriched = self._scan_runs()
        with self._lock:
            self._status_baselines = {ins.name: ins.status for ins in inspections}
            self._event_watermarks = {
                ins.name: self._max_event_id(ins.state_dir) for ins in inspections
            }
            self._cached_runs = enriched

    def poll_once(self) -> list[dict[str, Any]]:
        """Refresh snapshot, detect RUNNING -> STALE crashes, and relay new warning+ events."""
        inspections, enriched = self._scan_runs()
        sink = self._cfg.event_sink
        pending: list[LiveEvent] = []
        with self._lock:
            prev_statuses = dict(self._status_baselines)
            watermarks = dict(self._event_watermarks)

        new_statuses: dict[str, RunStatus] = {}
        for ins in inspections:
            new_statuses[ins.name] = ins.status
            if prev_statuses.get(ins.name) is RunStatus.RUNNING and ins.status is RunStatus.STALE:
                pending.append(
                    make_live_event(
                        "run_crashed",
                        severity=EventSeverity.CRITICAL,
                        message=f"Run {ins.name} transitioned RUNNING -> STALE",
                        fields={
                            "run_name": ins.name,
                            "previous_status": RunStatus.RUNNING.value,
                            "status": ins.status.value,
                            "pid": ins.pid,
                            "unit_name": ins.unit_name,
                        },
                    )
                )
            watermarks.setdefault(ins.name, 0)
            if sink is not None and (db_path := ins.state_dir / LEDGER_FILENAME).is_file():
                try:
                    with LiveLedgerReader(db_path) as rdr:
                        rows = rdr.events(
                            after_id=watermarks[ins.name],
                            min_severity=EventSeverity.WARNING.value,
                            limit=200,
                        )
                    for rec in rows:
                        watermarks[ins.name] = max(watermarks[ins.name], rec.id)
                        pending.append(
                            LiveEvent(
                                ts_event=rec.ts_event,
                                severity=EventSeverity(rec.severity),
                                event=rec.event,
                                symbol=rec.symbol,
                                message=rec.message,
                                fields=frozendict(
                                    {"run_name": ins.name, **_decode_event_data(rec.data_json)}
                                ),
                            )
                        )
                except Exception as exc:
                    logger.debug("ops event tail failed for %s: %s", ins.name, exc)

        with self._lock:
            self._status_baselines = new_statuses
            self._event_watermarks = watermarks
            self._cached_runs = enriched

        if sink is not None:
            for ev in pending:
                try:
                    sink.emit(ev)
                except Exception as exc:
                    logger.warning("ops event sink emit failed for %s: %s", ev.event, exc)
        return enriched

    def snapshot(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if refresh:
            return self.poll_once()
        with self._lock:
            return list(self._cached_runs)

    def start(self) -> None:
        self.seed()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="naughty-ops-watcher", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        interval = max(0.1, float(self._cfg.poll_interval_secs))
        while not self._stop_event.wait(timeout=interval):
            try:
                self.poll_once()
            except Exception as exc:
                logger.warning("ops watcher poll error: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None


class _ServerState(StrEnum):
    """Explicit lifecycle FSM state of ``OpsServer``."""

    STOPPED = "stopped"
    RUNNING = "running"
    STOPPING = "stopping"


class OpsServer:
    """Thread-safe HTTP operations daemon for a fleet of naughty live/paper runs."""

    def __init__(self, config: OpsServerConfig) -> None:
        self._cfg = config
        self._runs_dir = (config.runs_dir or default_runs_root()).resolve()
        self._watcher = _FleetWatcher(config)
        self._started_mono: float = time.monotonic()
        self._state: _ServerState = _ServerState.STOPPED
        self._httpd: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def server_address(self) -> tuple[str, int] | None:
        if self._httpd is None:
            return None
        addr = self._httpd.server_address
        return (str(addr[0]), int(addr[1]))

    @property
    def base_url(self) -> str:
        if (addr := self.server_address) is None:
            raise RuntimeError("OpsServer is not started.")
        return f"http://{addr[0]}:{addr[1]}"

    def poll_once(self) -> list[dict[str, Any]]:
        """Trigger a synchronous watcher poll cycle and return the refreshed run snapshot."""
        return self._watcher.poll_once()

    @staticmethod
    def _check_bearer(header: str | None, expected: str | None) -> bool:
        if expected is None:
            return True
        if not header:
            return False
        scheme, sep, token = header.partition(" ")
        return (
            scheme.lower() == "bearer"
            and sep == " "
            and secrets.compare_digest(token.strip(), expected)
        )

    def _compute_exposure(self, *, mode_filter: str) -> dict[str, Any]:
        buckets: dict[tuple[str, str, str], _ExposureBucket] = {}
        scanned = 0
        for run in self._watcher.snapshot():
            if run["status"] != RunStatus.RUNNING.value:
                continue
            run_mode = str(run.get("mode") or "unknown")
            if mode_filter != "all" and run_mode != mode_filter:
                continue
            scanned += 1
            db_path = Path(run["state_dir"]) / LEDGER_FILENAME
            if not db_path.is_file():
                continue
            env = str(run.get("environment") or "unknown")
            try:
                with LiveLedgerReader(db_path) as rdr:
                    positions = rdr.positions()
            except Exception:
                continue
            for pos in positions:
                if abs(pos.signed_qty) <= 1e-12:
                    continue
                px = pos.mark_px if pos.mark_px > 0.0 else pos.avg_px_open
                notional = pos.signed_qty * px * pos.multiplier
                key = (run_mode, env, pos.symbol)
                b = buckets.get(key)
                if b is None:
                    b = buckets[key] = _ExposureBucket(run_mode, env, pos.symbol)
                b.net_qty += pos.signed_qty
                b.gross_qty += abs(pos.signed_qty)
                b.net_notional_usd += notional
                b.gross_notional_usd += abs(notional)
                b.unrealized_pnl += pos.unrealized_pnl
                b.has_long |= pos.signed_qty > 0.0
                b.has_short |= pos.signed_qty < 0.0
                b.runs.append(
                    {
                        "run": run["name"],
                        "qty": pos.signed_qty,
                        "notional_usd": round(notional, 2),
                        "unrealized_pnl": round(pos.unrealized_pnl, 2),
                    }
                )
        return {
            "mode_filter": mode_filter,
            "running_runs_scanned": scanned,
            "exposures": [
                {
                    "mode": b.mode,
                    "environment": b.environment,
                    "symbol": b.symbol,
                    "net_qty": b.net_qty,
                    "gross_qty": b.gross_qty,
                    "net_notional_usd": round(b.net_notional_usd, 2),
                    "gross_notional_usd": round(b.gross_notional_usd, 2),
                    "unrealized_pnl": round(b.unrealized_pnl, 2),
                    "internal_crossing": bool(b.has_long and b.has_short),
                    "runs": b.runs,
                }
                for _, b in sorted(buckets.items())
            ],
        }

    def _query_fleet_events(
        self,
        *,
        min_severity: str | None = None,
        since_ts: int | None = None,
        run_filter: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        eff_limit = max(1, min(1_000, int(limit)))
        all_events: list[dict[str, Any]] = []
        for run in self._watcher.snapshot():
            rname = str(run["name"])
            if run_filter and rname != run_filter:
                continue
            if not (db_path := Path(run["state_dir"]) / LEDGER_FILENAME).is_file():
                continue
            try:
                with LiveLedgerReader(db_path) as rdr:
                    rows = rdr.events(
                        min_severity=min_severity,
                        start_ns=since_ts,
                        limit=eff_limit,
                        newest_first=True,
                    )
            except Exception:
                continue
            all_events.extend(
                {
                    "run": rname,
                    "id": ev.id,
                    "ts_event": ev.ts_event,
                    "severity": ev.severity,
                    "event": ev.event,
                    "symbol": ev.symbol,
                    "message": ev.message,
                    "data": _decode_event_data(ev.data_json),
                }
                for ev in rows
            )
        all_events.sort(key=lambda item: (item["ts_event"], item["id"]), reverse=True)
        clipped = all_events[:eff_limit]
        return {"events": clipped, "count": len(clipped)}

    def _render_prometheus_metrics(self) -> str:
        runs = self._watcher.snapshot()
        lines = [
            "# HELP naughty_fleet_runs_total Total managed runs discovered.",
            "# TYPE naughty_fleet_runs_total gauge",
            f"naughty_fleet_runs_total {len(runs)}",
            "# TYPE naughty_run_running gauge",
            "# TYPE naughty_run_halted gauge",
            "# TYPE naughty_run_risk_tripped gauge",
            "# TYPE naughty_run_equity_usd gauge",
            "# TYPE naughty_run_net_pnl_usd gauge",
            "# TYPE naughty_run_open_positions gauge",
        ]
        for run in runs:
            lbl = (
                f'run="{_prom_escape(str(run["name"]))}",'
                f'mode="{_prom_escape(str(run.get("mode") or "unknown"))}",'
                f'status="{_prom_escape(str(run["status"]))}"'
            )
            lines.append(
                f"naughty_run_running{{{lbl}}} {int(run['status'] == RunStatus.RUNNING.value)}"
            )
            lines.append(f"naughty_run_halted{{{lbl}}} {int(bool(run.get('halted')))}")
            lines.append(f"naughty_run_risk_tripped{{{lbl}}} {int(bool(run.get('risk_tripped')))}")
            lines.append(
                f"naughty_run_open_positions{{{lbl}}} {int(run.get('open_positions') or 0)}"
            )
            if (eq := run.get("equity")) is not None:
                lines.append(f"naughty_run_equity_usd{{{lbl}}} {float(eq):.6f}")
            if (pnl := run.get("net_pnl")) is not None:
                lines.append(f"naughty_run_net_pnl_usd{{{lbl}}} {float(pnl):.6f}")
        return "\n".join(lines) + "\n"

    def _build_handler_cls(self) -> type[BaseHTTPRequestHandler]:
        ops = self

        class _OpsRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 10.0

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("ops http %s %s", self.address_string(), format % args)

            def _send_bytes(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
                self.send_response(int(status))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if int(status) >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
                self._send_bytes(status, body, "application/json; charset=utf-8")

            def _require_read_auth(self) -> bool:
                if ops._check_bearer(self.headers.get("Authorization"), ops._cfg.read_token):
                    return True
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return False

            def _require_control_auth(self) -> bool:
                if not ops._cfg.allow_control:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "control_disabled", "detail": "Start with --allow-control."},
                    )
                    return False
                if ops._cfg.control_token is None:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {
                            "error": "control_token_missing",
                            "detail": "Set NAUGHTY_OPS_CONTROL_TOKEN to enable control routes.",
                        },
                    )
                    return False
                if ops._check_bearer(self.headers.get("Authorization"), ops._cfg.control_token):
                    return True
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return False

            def _read_json_body(self) -> dict[str, Any] | None:
                if (raw_len := self.headers.get("Content-Length")) is None:
                    return {}
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
                    return None
                if length < 0 or length > ops._cfg.max_body_bytes:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"error": "payload_too_large", "max_body_bytes": ops._cfg.max_body_bytes},
                    )
                    return None
                if length == 0:
                    return {}
                try:
                    parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}
                    )
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "json_body_must_be_object"})
                    return None
                return parsed

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                path = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)

                if path == "/healthz":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "runs": len(ops._watcher.snapshot()),
                            "uptime_secs": round(time.monotonic() - ops._started_mono, 2),
                        },
                    )
                    return
                if not self._require_read_auth():
                    return
                if path == "/v1/runs":
                    refresh = qs.get("refresh", ["0"])[0].lower() in ("1", "true", "yes")
                    runs = ops._watcher.snapshot(refresh=refresh)
                    self._send_json(HTTPStatus.OK, {"runs": runs, "count": len(runs)})
                    return
                if path == "/v1/exposure":
                    mode_filter = qs.get("mode", ["live"])[0].strip().lower()
                    if mode_filter not in _VALID_EXPOSURE_MODES:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "invalid_mode", "allowed": list(_VALID_EXPOSURE_MODES)},
                        )
                        return
                    self._send_json(HTTPStatus.OK, ops._compute_exposure(mode_filter=mode_filter))
                    return
                if path == "/v1/events":
                    sev = qs.get("severity", [None])[0]
                    if sev is not None and sev.lower() not in _VALID_SEVERITIES:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "invalid_severity", "allowed": sorted(_VALID_SEVERITIES)},
                        )
                        return
                    try:
                        limit_val = int(qs.get("limit", ["100"])[0])
                        raw_since = qs.get("since_ts", [None])[0]
                        since_val = int(raw_since) if raw_since is not None else None
                    except ValueError:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST, {"error": "invalid_query_parameter"}
                        )
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        ops._query_fleet_events(
                            min_severity=sev.lower() if sev is not None else None,
                            since_ts=since_val,
                            run_filter=qs.get("run", [None])[0],
                            limit=limit_val,
                        ),
                    )
                    return
                if path == "/v1/schema":
                    self._send_json(
                        HTTPStatus.OK,
                        {"schema_version": LEDGER_SCHEMA_VERSION, "prompt": ledger_schema_prompt()},
                    )
                    return
                if path == "/metrics":
                    self._send_bytes(
                        HTTPStatus.OK,
                        ops._render_prometheus_metrics().encode("utf-8"),
                        "text/plain; version=0.0.4; charset=utf-8",
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def _handle_sql(self, run_dir: Path, body: dict[str, Any]) -> None:
                sql = body.get("sql")
                if not isinstance(sql, str) or not sql.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_sql"})
                    return
                max_rows = body.get("max_rows", ops._cfg.default_sql_max_rows)
                timeout_ms = body.get("timeout_ms", ops._cfg.default_sql_timeout_ms)
                if (
                    isinstance(max_rows, bool)
                    or isinstance(timeout_ms, bool)
                    or not isinstance(max_rows, int)
                    or not isinstance(timeout_ms, int)
                    or max_rows <= 0
                    or timeout_ms <= 0
                ):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "invalid_sql_options",
                            "detail": "max_rows and timeout_ms must be positive integers.",
                        },
                    )
                    return
                if not (db_path := run_dir / LEDGER_FILENAME).is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "ledger_not_found"})
                    return
                try:
                    with LiveLedgerReader(db_path) as rdr:
                        res = rdr.query_sql(
                            sql, max_rows=min(max_rows, 5_000), timeout_ms=min(timeout_ms, 10_000)
                        )
                except (ValueError, PermissionError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"error": "sql_rejected", "detail": str(exc)}
                    )
                    return
                except TimeoutError as exc:
                    self._send_json(
                        HTTPStatus.REQUEST_TIMEOUT, {"error": "sql_timeout", "detail": str(exc)}
                    )
                    return
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST, {"error": "sql_error", "detail": str(exc)}
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "columns": list(res.columns),
                        "rows": [list(r) for r in res.rows],
                        "row_count": len(res.rows),
                        "truncated": res.truncated,
                        "elapsed_ms": res.elapsed_ms,
                    },
                )

            def do_POST(self) -> None:
                parts = [p for p in urlsplit(self.path).path.split("/") if p]
                if len(parts) != 4 or parts[0] != "v1" or parts[1] != "runs":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                raw_run, action = parts[2], parts[3]
                if action not in ("sql", "halt", "resume", "flatten"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                if not (
                    self._require_read_auth() if action == "sql" else self._require_control_auth()
                ):
                    return
                if (run_dir := _resolve_contained_run_dir(ops._runs_dir, raw_run)) is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"})
                    return
                if (body := self._read_json_body()) is None:
                    return
                if action == "sql":
                    self._handle_sql(run_dir, body)
                    return
                reason = str(body.get("reason") or f"ops_{action}")
                if action in ("halt", "resume"):
                    fn = halt_run if action == "halt" else resume_run
                    res = fn(
                        run_dir,
                        reason=reason,
                        systemd_dir=ops._cfg.systemd_dir,
                        command_runner=ops._cfg.command_runner,
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "name": res.name,
                            "action": res.action,
                            "status": res.status.value,
                            "reason": res.reason,
                            "request_written": res.request_written,
                        },
                    )
                    return
                fres = flatten_run(
                    run_dir,
                    timeout=float(body.get("timeout", 15.0)),
                    reason=reason,
                    systemd_dir=ops._cfg.systemd_dir,
                    command_runner=ops._cfg.command_runner,
                )
                ops._watcher.poll_once()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "name": fres.name,
                        "action": "flatten",
                        "previous_status": fres.previous_status.value,
                        "status": fres.status.value,
                        "stopped_via": fres.stopped_via,
                        "flattened": fres.flattened,
                        "reason": fres.reason,
                        "ledger_open_positions": fres.ledger_open_positions,
                    },
                )

        return _OpsRequestHandler

    def start(self) -> tuple[str, int]:
        """Start HTTP server and watcher in daemon threads; return ``(host, port)``."""
        with self._lock:
            if self._state is _ServerState.RUNNING:
                assert self.server_address is not None
                return self.server_address
            if self._state is _ServerState.STOPPING:
                raise RuntimeError("OpsServer cannot start while stopping.")
            self._started_mono = time.monotonic()
            self._watcher.start()
            httpd = _BoundedOpsHTTPServer(
                (self._cfg.host, int(self._cfg.port)), self._build_handler_cls()
            )
            httpd.daemon_threads = True
            self._httpd = httpd
            self._server_thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.2},
                name=f"naughty-ops-http-{httpd.server_address[1]}",
                daemon=True,
            )
            self._state = _ServerState.RUNNING
            self._server_thread.start()
            return (str(httpd.server_address[0]), int(httpd.server_address[1]))

    def serve_forever(self) -> None:
        """Start the watcher and block serving HTTP requests until interrupted."""
        host, port = self.start()
        logger.info(
            "naughty ops server listening on http://%s:%d (runs_dir=%s)", host, port, self._runs_dir
        )
        try:
            while self._server_thread is not None and self._server_thread.is_alive():
                self._server_thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the HTTP server, background watcher, and flush any attached event sink."""
        with self._lock:
            if self._state is not _ServerState.RUNNING:
                return
            self._state = _ServerState.STOPPING
            httpd, thread = self._httpd, self._server_thread
            self._httpd = None
            self._server_thread = None
        try:
            if httpd is not None:
                with contextlib.suppress(Exception):
                    httpd.shutdown()
                with contextlib.suppress(Exception):
                    httpd.server_close()
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            self._watcher.stop()
            if self._cfg.event_sink is not None:
                with contextlib.suppress(Exception):
                    self._cfg.event_sink.close()
        finally:
            with self._lock:
                self._state = _ServerState.STOPPED

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


__all__ = [
    "DEFAULT_OPS_HOST",
    "DEFAULT_OPS_MAX_BODY_BYTES",
    "DEFAULT_OPS_POLL_SECS",
    "DEFAULT_OPS_PORT",
    "OpsServer",
    "OpsServerConfig",
    "ops_config_from_env",
]
