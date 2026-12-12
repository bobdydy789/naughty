"""CLI for ``naughty`` (init, backtest, sweep, validate, run, ps, logs, stop, flatten, report)."""

import argparse
import contextlib
import os
import re
import sys
from dataclasses import dataclass
lazy import ast
lazy import hashlib
lazy import importlib
lazy import importlib.resources
lazy import importlib.util
lazy import inspect
lazy import json
lazy import math
lazy import operator
lazy import shlex
lazy import signal
lazy import threading
lazy import time
lazy import traceback
lazy from collections.abc import Callable, Generator, Mapping, Sequence
lazy from dataclasses import asdict
lazy from datetime import UTC, datetime
lazy from importlib.resources.abc import Traversable
lazy from pathlib import Path
lazy from types import ModuleType, SimpleNamespace
lazy from typing import Any, Final, TextIO

lazy from nautilus_trader.execution import FeeModel

from naughty.live._defaults import (
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
    DEFAULT_OPS_HOST,
    DEFAULT_OPS_POLL_SECS,
    DEFAULT_OPS_PORT,
    DEFAULT_SQL_MAX_ROWS,
    DEFAULT_SQL_TIMEOUT_MS,
    DEFAULT_WATCHDOG_SECS,
)
lazy import naughty as nt
lazy from naughty.adapters.base import AdapterError
lazy from naughty.adapters.hyperliquid import resolve_hl_instrument_id
lazy from naughty.adapters.live_venue import resolve_live_venue
lazy from naughty.compiler.risk import RiskLimits
lazy from naughty.expr import InvalidExprError, NaughtyError, parse_wall_duration_ns
lazy from naughty.live.ledger import (
    LEDGER_FILENAME,
    LiveLedgerReader,
    ledger_schema_prompt,
)
lazy from naughty.live.ops import (
    OpsServer,
    ops_config_from_env,
)
lazy from naughty.live.report import (
    CellAlign,
    ReportSection,
    build_fleet_snapshot,
    build_run_report,
    fleet_to_json_payload,
    format_event_line,
    format_fleet_table,
    format_run_report,
    render_table,
    report_to_json_payload,
    supports_unicode,
)
lazy from naughty.live.service import (
    CommandRunner,
    LogSource,
    RunStatus,
    ServiceError,
    build_service_exec_start,
    default_run_name,
    default_runs_root,
    flatten_run,
    follow_events_log,
    halt_run,
    inspect_run_status,
    install_and_start_service,
    read_events_log,
    resolve_log_source,
    resolve_run_dir,
    resume_run,
    sanitize_run_name,
    stop_run,
    stream_journal_logs,
    unit_name_for_run,
)
lazy from naughty.live.sinks import WebhookSink
lazy from naughty.live.watchdog import (
    require_finite_secs,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)
lazy from naughty.runner.data import _DATA_FILE_SUFFIXES
lazy from naughty.runner.results import ReturnLedger
lazy from naughty.strategy import Strategy, StrategyTemplate
lazy from naughty.validation.stats import _MINIMIZED_METRICS

type _SubParsersAction = argparse._SubParsersAction[argparse.ArgumentParser]
type _CommandHandler = Callable[[argparse.Namespace], int]
type _Strategy = Strategy
type _StrategyTemplate = StrategyTemplate[Any]
type _FeeModel = FeeModel

_DEFAULT_PROJECT_FOLDER: Final[str] = "naughty-project"
_CONVENTIONAL_STRATEGY_NAMES: Final[tuple[str, ...]] = (
    "strategy",
    "STRATEGY",
    "strat",
    "STRAT",
    "build_strategy",
)
_LITERAL_PARAMS: Final[frozendict[str, Any]] = frozendict(
    {"true": True, "false": False, "none": None}
)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_SERVICE_COMMAND_RUNNER: CommandRunner | None = None
_LOGS_FOLLOW_STOP_EVENT: threading.Event | None = None

_ANSI_RESET: Final[str] = "\033[0m"
_ANSI_BOLD: Final[str] = "\033[1m"
_ANSI_DIM: Final[str] = "\033[2m"
_ANSI_RED: Final[str] = "\033[31m"
_ANSI_GREEN: Final[str] = "\033[32m"
_ANSI_YELLOW: Final[str] = "\033[33m"
_ANSI_CYAN: Final[str] = "\033[36m"

_PROJECT_TEMPLATES: Final[tuple[tuple[str, str, bool], ...]] = (
    ("pyproject.toml.tmpl", "pyproject.toml", True),
    ("python-version.tmpl", ".python-version", False),
    ("gitignore.tmpl", ".gitignore", False),
    ("AGENTS.md.tmpl", "AGENTS.md", True),
    ("README.md.tmpl", "README.md", True),
    ("strategies/ema_cross.py.tmpl", "strategies/ema_cross.py", False),
)


class CliError(Exception):
    """User-facing CLI error with an explicit exit code and optional remediation hint."""

    def __init__(self, message: str, *, hint: str | None = None, exit_code: int = 1) -> None:
        super().__init__(message)
        self.hint = hint
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class LoadedTarget:
    """Resolved strategy plus optional module-level defaults discovered by the CLI."""

    strategy: _Strategy
    module_name: str
    attr_name: str
    default_timeframe: str | None = None
    default_symbol: str | None = None
    default_symbols: tuple[str, ...] | None = None
    default_data: Any = None
    load_data_fn: Callable[[], Any] | None = None
    fee_model: _FeeModel | None = None


def _use_color(stream: TextIO) -> bool:
    """Respect ``PYTHON_COLORS``, ``NO_COLOR``, ``FORCE_COLOR``, ``TERM=dumb``, and TTY status."""
    if (py_colors := os.environ.get("PYTHON_COLORS")) == "0":
        return False
    if py_colors == "1":
        return True
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return os.environ.get("TERM", "").lower() != "dumb" and stream.isatty()


def _style(text: str, code: str, *, stream: TextIO | None = None) -> str:
    target = sys.stdout if stream is None else stream
    return f"{code}{text}{_ANSI_RESET}" if _use_color(target) else text


def _print_error(message: str, *, hint: str | None = None) -> None:
    prefix = _style("error:", f"{_ANSI_BOLD}{_ANSI_RED}", stream=sys.stderr)
    print(f"{prefix} {message}", file=sys.stderr)
    if hint:
        hint_prefix = _style("hint:", f"{_ANSI_BOLD}{_ANSI_CYAN}", stream=sys.stderr)
        print(f"{hint_prefix} {hint}", file=sys.stderr)


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively normalize payloads for strict RFC 8259 JSON (no ``NaN`` / ``Infinity``)."""
    match obj:
        case bool() | int() | str() | None:
            return obj
        case float():
            return obj if math.isfinite(obj) else None
        case Mapping():
            return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
        case list() | tuple():
            return [_sanitize_json_value(item) for item in obj]
        case set() | frozenset():
            return [_sanitize_json_value(item) for item in sorted(obj, key=str)]
        case _:
            return str(obj)


def _print_json(payload: Any) -> None:
    print(json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False))


def _validate_positive_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise CliError(f"{flag_name} must be a positive finite number, got {value!r}.", exit_code=2)
    return value


def _validate_positive_int(value: int, flag_name: str) -> int:
    if value <= 0:
        raise CliError(f"{flag_name} must be a positive integer, got {value!r}.", exit_code=2)
    return value


def _validate_nonneg_int(value: int, flag_name: str) -> int:
    if value < 0:
        raise CliError(
            f"{flag_name} must be a non-negative integer (>= 0), got {value!r}.",
            exit_code=2,
        )
    return value


def _validate_finite_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value):
        raise CliError(f"{flag_name} must be a finite number, got {value!r}.", exit_code=2)
    return value


def _validate_open_unit_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        raise CliError(
            f"{flag_name} must be strictly between 0 and 1, got {value!r}.",
            exit_code=2,
        )
    return value


def _validate_even_int(value: int, flag_name: str, *, minimum: int = 4) -> int:
    if value < minimum or value % 2 != 0:
        raise CliError(
            f"{flag_name} must be an even integer >= {minimum}, got {value!r}.",
            exit_code=2,
        )
    return value


def _parse_multipliers_arg(raw: str) -> tuple[float, ...]:
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise CliError(
            f"Invalid --multipliers value {raw!r}: must contain at least one number.",
            hint="Pass comma-separated non-negative floats (e.g. `--multipliers 1.0,1.5,2.0,3.0`).",
            exit_code=2,
        )
    values: list[float] = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise CliError(
                f"Invalid number {tok!r} in --multipliers {raw!r}.",
                hint="Pass comma-separated non-negative floats (e.g. `1.0,1.5,2.0,3.0`).",
                exit_code=2,
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise CliError(
                f"--multipliers values must be finite numbers >= 0, got {tok!r}.",
                exit_code=2,
            )
        values.append(val)
    return tuple(values)


def _compile_where_predicate(raw: str) -> Callable[[SimpleNamespace], bool]:
    """Parse a safe boolean filter expression over sweep parameters (no arbitrary eval)."""
    expr_text = raw.strip()
    if not expr_text:
        raise CliError("--where expression cannot be empty.", exit_code=2)
    try:
        tree = ast.parse(expr_text, mode="eval")
    except SyntaxError as exc:
        raise CliError(
            f"Invalid --where expression {raw!r}: {exc.msg}",
            hint="Use a boolean comparison like `--where 'fast < slow'`.",
            exit_code=2,
        ) from exc

    unary_ops: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Not: operator.not_,
    }
    bin_ops: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    cmp_ops: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.In: lambda a, b: a in b,
        ast.NotIn: lambda a, b: a not in b,
    }

    def _validate_node(node: ast.AST) -> None:
        match node:
            case ast.Expression(body=body):
                _validate_node(body)
            case ast.Constant(value=bool() | int() | float() | str() | None):
                return
            case ast.Name(id=ident):
                if ident.startswith("_"):
                    raise CliError(
                        f"Disallowed identifier {ident!r} in --where expression.", exit_code=2
                    )
            case ast.Attribute(value=ast.Name(id=base), attr=attr):
                if base.startswith("_") or attr.startswith("_"):
                    raise CliError(
                        f"Disallowed attribute access {base}.{attr} in --where expression.",
                        exit_code=2,
                    )
            case ast.UnaryOp(op=op, operand=operand) if type(op) in unary_ops:
                _validate_node(operand)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in bin_ops:
                _validate_node(left)
                _validate_node(right)
            case ast.BoolOp(op=ast.And() | ast.Or(), values=values):
                for val in values:
                    _validate_node(val)
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                _validate_node(left)
                for op in ops:
                    if type(op) not in cmp_ops:
                        raise CliError(
                            f"Unsupported comparison operator in --where expression {raw!r}.",
                            exit_code=2,
                        )
                for comp in comparators:
                    _validate_node(comp)
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
                for elt in elts:
                    _validate_node(elt)
            case ast.IfExp(test=test, body=body, orelse=orelse):
                _validate_node(test)
                _validate_node(body)
                _validate_node(orelse)
            case _:
                raise CliError(
                    f"Unsupported syntax ({type(node).__name__}) in --where expression {raw!r}.",
                    hint="Use comparisons, arithmetic, and `and`/`or`/`not` over parameter names.",
                    exit_code=2,
                )

    _validate_node(tree)

    def _eval_node(node: ast.AST, ns: SimpleNamespace) -> Any:
        params = vars(ns)
        match node:
            case ast.Expression(body=body):
                return _eval_node(body, ns)
            case ast.Constant(value=val):
                return val
            case ast.Name(id=ident):
                if ident in params:
                    return params[ident]
                if ident == "p":
                    return ns
                avail = ", ".join(sorted(params)) or "<none>"
                raise CliError(
                    f"Unknown parameter {ident!r} in --where {raw!r} (available: {avail}).",
                    exit_code=2,
                )
            case ast.Attribute(value=ast.Name(id=base), attr=attr):
                target = _eval_node(ast.Name(id=base), ns)
                if not isinstance(target, SimpleNamespace) or attr not in vars(target):
                    avail = ", ".join(sorted(params)) or "<none>"
                    raise CliError(
                        f"Unknown parameter {base}.{attr} in --where {raw!r} (available: {avail}).",
                        exit_code=2,
                    )
                return vars(target)[attr]
            case ast.UnaryOp(op=op, operand=operand):
                return unary_ops[type(op)](_eval_node(operand, ns))
            case ast.BinOp(left=left, op=op, right=right):
                return bin_ops[type(op)](_eval_node(left, ns), _eval_node(right, ns))
            case ast.BoolOp(op=ast.And(), values=values):
                res: Any = True
                for val in values:
                    res = _eval_node(val, ns)
                    if not res:
                        return res
                return res
            case ast.BoolOp(op=ast.Or(), values=values):
                res = False
                for val in values:
                    res = _eval_node(val, ns)
                    if res:
                        return res
                return res
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                lhs = _eval_node(left, ns)
                for op, comp in zip(ops, comparators, strict=True):
                    rhs = _eval_node(comp, ns)
                    if not cmp_ops[type(op)](lhs, rhs):
                        return False
                    lhs = rhs
                return True
            case ast.Tuple(elts=elts):
                return tuple(_eval_node(e, ns) for e in elts)
            case ast.List(elts=elts):
                return [_eval_node(e, ns) for e in elts]
            case ast.Set(elts=elts):
                return {_eval_node(e, ns) for e in elts}
            case ast.IfExp(test=test, body=body, orelse=orelse):
                return _eval_node(body, ns) if _eval_node(test, ns) else _eval_node(orelse, ns)
            case _:  # pragma: no cover - validated statically above
                raise CliError(f"Unsupported syntax in --where {raw!r}.", exit_code=2)

    def _predicate(ns: SimpleNamespace) -> bool:
        return bool(_eval_node(tree, ns))

    return _predicate


def _parse_cli_duration_ns(raw: str, flag_name: str = "--duration") -> int:
    try:
        return parse_wall_duration_ns(raw)
    except InvalidExprError as exc:
        raise CliError(
            f"Invalid {flag_name} value {raw!r}: {exc}",
            hint="Use positive wall-clock durations like '30m', '24h', '7d', or '1d12h'.",
            exit_code=2,
        ) from exc


def _is_file_target(path_or_module: str) -> tuple[Path, bool]:
    candidate = Path(path_or_module).expanduser()
    is_path = (
        candidate.is_file()
        or path_or_module.endswith(".py")
        or "/" in path_or_module
        or "\\" in path_or_module
        or _has_drive_prefix(path_or_module)
    )
    return candidate, is_path


def _resolve_service_target_spec(target: str) -> str:
    """Resolve file-based target specs to absolute paths so systemd ExecStart is CWD-safe."""
    path_or_mod, attr_name = _split_target_spec(target)
    candidate, is_path = _is_file_target(path_or_mod)
    resolved_base = str(candidate.resolve()) if is_path else path_or_mod
    return f"{resolved_base}:{attr_name}" if attr_name is not None else resolved_base


def _sanitize_project_name(raw: str) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    if not slug:
        return _DEFAULT_PROJECT_FOLDER
    return f"naughty-{slug}" if slug[0].isdigit() else slug


def _walk_traversable(src: Traversable, dest: Path) -> list[tuple[Path, bytes]]:
    files: list[tuple[Path, bytes]] = []
    for child in sorted(src.iterdir(), key=lambda p: p.name):
        if child.name == "__pycache__" or child.name.endswith(".pyc"):
            continue
        if child.is_dir():
            files.extend(_walk_traversable(child, dest / child.name))
        else:
            files.append((dest / child.name, child.read_bytes()))
    return files


def _scaffold_project(
    target_dir: Path,
    *,
    force: bool = False,
    skill_only: bool = False,
) -> list[Path]:
    if target_dir.exists() and not target_dir.is_dir():
        raise CliError(
            f"Target path exists and is not a directory: {target_dir}",
            hint="Choose a new folder name or remove the conflicting file.",
        )
    if not skill_only and target_dir.exists() and any(target_dir.iterdir()) and not force:
        raise CliError(
            f"Target directory is not empty: {target_dir}",
            hint="Choose an empty folder, or re-run with --force to overwrite template files.",
        )

    templates_root = importlib.resources.files("naughty._templates")
    reinstall_hint = "Reinstall naughty (`uv sync --reinstall-package naughty`)."
    planned: list[tuple[Path, bytes]] = []

    if not skill_only:
        replacements = {
            "project_name": _sanitize_project_name(target_dir.name),
            "naughty_version": nt.__version__,
        }
        project_src = templates_root.joinpath("project")
        for src_rel, dest_rel, should_render in _PROJECT_TEMPLATES:
            src_node = project_src.joinpath(*src_rel.split("/"))
            if not src_node.is_file():
                raise CliError(f"Bundled template file is missing: {src_rel}", hint=reinstall_hint)
            text = src_node.read_text()
            if should_render:
                for key, val in replacements.items():
                    text = text.replace(f"{{{{{key}}}}}", val)
            planned.append((target_dir / dest_rel, text.encode("utf-8")))

    skill_src = templates_root.joinpath("skill", "naughty")
    if not skill_src.is_dir():
        raise CliError(
            "Bundled naughty agent skill assets are missing from this installation.",
            hint=reinstall_hint,
        )
    skill_files = _walk_traversable(skill_src, target_dir / ".agents" / "skills" / "naughty")
    if not skill_files:
        raise CliError("Bundled naughty agent skill directory is empty.", hint=reinstall_hint)
    planned.extend(skill_files)

    for dest_path, data in planned:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
    return [dest_path for dest_path, _ in planned]


def _prompt_init_folder(*, no_input: bool) -> str:
    if no_input or not sys.stdin.isatty():
        raise CliError(
            "Missing target folder in non-interactive mode.",
            hint="Pass a folder explicitly (e.g. `naughty init my-quant-project`).",
            exit_code=2,
        )
    sys.stderr.write(
        _style(f"Project folder [{_DEFAULT_PROJECT_FOLDER}]: ", _ANSI_BOLD, stream=sys.stderr)
    )
    sys.stderr.flush()
    entered = sys.stdin.readline()
    if entered == "":
        raise CliError("Aborted: no folder name provided.", exit_code=2)
    return entered.strip() or _DEFAULT_PROJECT_FOLDER


def _cmd_init(args: argparse.Namespace) -> int:
    skill_only = bool(args.skill_only)
    raw_folder: str = (
        args.folder
        if args.folder is not None
        else ("." if skill_only else _prompt_init_folder(no_input=bool(args.no_input)))
    )
    target_dir = Path(raw_folder).expanduser().resolve()
    written = _scaffold_project(target_dir, force=bool(args.force), skill_only=skill_only)
    rel_files = [p.relative_to(target_dir).as_posix() for p in written]

    if args.json:
        _print_json(
            {
                "action": "skill_only" if skill_only else "init",
                "directory": str(target_dir),
                "project_name": _sanitize_project_name(target_dir.name),
                "naughty_version": nt.__version__,
                "files": rel_files,
            }
        )
        return 0
    if args.quiet:
        return 0

    if skill_only:
        header = _style("Updated", f"{_ANSI_BOLD}{_ANSI_GREEN}")
        print(f"{header} naughty agent skill in {target_dir / '.agents' / 'skills' / 'naughty'}")
        for rel in rel_files:
            print(f"  {_style('~', _ANSI_CYAN)} {rel}")
        return 0

    print(f"{_style('Initialized', f'{_ANSI_BOLD}{_ANSI_GREEN}')} naughty project in {target_dir}")
    for rel in rel_files:
        print(f"  {_style('+', _ANSI_GREEN)} {rel}")

    cd_hint = f"cd {shlex.quote(raw_folder)} && " if raw_folder not in {".", "./"} else ""
    print(_style("\nNext steps:", _ANSI_BOLD))
    print(f"  {cd_hint}uv sync")
    print("  uv run naughty backtest strategies/ema_cross.py")
    print("  uv run naughty run dry strategies/ema_cross.py --symbol BTC")
    return 0


def _has_drive_prefix(raw: str) -> bool:
    return len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()


def _split_target_spec(target: str) -> tuple[str, str | None]:
    """Split ``path_or_module[:attr]`` safely, preserving Windows drive letters like ``C:\\``."""
    raw = target.strip()
    if not raw:
        raise CliError("Strategy target cannot be empty.", exit_code=2)
    colon_idx = raw.rfind(":", 2 if _has_drive_prefix(raw) else 0)
    if colon_idx == -1:
        return raw, None
    attr = raw[colon_idx + 1 :].strip()
    if not attr:
        raise CliError(
            f"Empty attribute name in target {target!r}.",
            hint="Use `path/to/strategy.py` or `path/to/strategy.py:strategy_name`.",
            exit_code=2,
        )
    return raw[:colon_idx], attr


def _parse_param_value(raw: str) -> Any:
    if (lowered := raw.lower()) in _LITERAL_PARAMS:
        return _LITERAL_PARAMS[lowered]
    with contextlib.suppress(ValueError):
        return int(raw)
    with contextlib.suppress(ValueError):
        if math.isfinite(val := float(raw)):
            return val
    if raw.startswith(("[", "{", '"')):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(raw)
    return raw


def _parse_params(raw_params: Sequence[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in raw_params or ():
        if "=" not in item:
            raise CliError(
                f"Invalid --param value {item!r}.",
                hint="Pass parameters as KEY=VALUE (e.g. `--param fast=12 --param slow=26`).",
                exit_code=2,
            )
        key, val = item.split("=", 1)
        key = key.strip()
        if not key.isidentifier():
            raise CliError(
                f"Invalid parameter name {key!r} in --param {item!r}.",
                hint="Parameter names must be valid Python identifiers.",
                exit_code=2,
            )
        parsed[key] = _parse_param_value(val.strip())
    return parsed


def _parse_symbol_map(raw_items: Sequence[str] | None) -> dict[str, str] | None:
    if not raw_items:
        return None
    mapping: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise CliError(
                f"Invalid --symbol-map value {item!r}.",
                hint="Pass symbol mappings as SRC=DST (e.g. `--symbol-map BTC=BTCUSDT`).",
                exit_code=2,
            )
        src, dst = (part.strip() for part in item.split("=", 1))
        if not src or not dst:
            raise CliError(
                f"Invalid --symbol-map value {item!r}; "
                "both source and wire symbol must be non-empty.",
                exit_code=2,
            )
        mapping[src] = dst
    return mapping


def _parse_symbols_arg(raw_symbols: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_symbols:
        return None
    syms = tuple(
        dict.fromkeys(
            sym for entry in raw_symbols for token in entry.split(",") if (sym := token.strip())
        )
    )
    return syms or None


@contextlib.contextmanager
def _temporary_sys_path(*entries: str) -> Generator[None]:
    """Prepend missing paths to ``sys.path`` for the duration of a module import."""
    added: list[str] = []
    for entry in entries:
        if entry not in sys.path:
            sys.path.insert(0, entry)
            added.append(entry)
    try:
        yield
    finally:
        for entry in added:
            with contextlib.suppress(ValueError):
                sys.path.remove(entry)


def _import_target_module(path_or_module: str) -> ModuleType:
    candidate, is_path = _is_file_target(path_or_module)
    if candidate.is_dir() and (is_path or not (candidate / "__init__.py").is_file()):
        raise CliError(
            f"Strategy target is a directory, not a Python file: {candidate}",
            hint="Point to a strategy file (e.g. `strategies/ema_cross.py`).",
            exit_code=2,
        )
    if not is_path:
        with _temporary_sys_path(str(Path.cwd())):
            try:
                return importlib.import_module(path_or_module)
            except Exception as exc:
                raise CliError(
                    f"Failed to import module {path_or_module!r}: {exc}",
                    hint=(
                        "Pass a .py file path (e.g. `strategies/ema_cross.py`) "
                        "or an importable module."
                    ),
                ) from exc

    if not candidate.is_file():
        raise CliError(
            f"Strategy file not found: {candidate}",
            hint="Check the file path or run `naughty init` to create a starter strategy.",
            exit_code=2,
        )
    resolved = candidate.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    module_name = f"_naughty_cli_target_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise CliError(f"Unable to load Python module from {resolved}", exit_code=2)

    with _temporary_sys_path(str(Path.cwd()), str(resolved.parent)):
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise CliError(
                f"Failed to import {resolved}: {exc}",
                hint="Run with --debug to inspect the full traceback.",
            ) from exc
        return module


def _instantiate_strategy_obj(obj: Any, attr_name: str, params: Mapping[str, Any]) -> Strategy:
    if isinstance(obj, Strategy):
        if params:
            raise CliError(
                f"Target {attr_name!r} is already a concrete Strategy and cannot accept --param.",
                hint=(
                    "Point to a @nt.strategy template or factory function "
                    "(e.g. `file.py:ema_cross`)."
                ),
                exit_code=2,
            )
        return obj
    if isinstance(obj, StrategyTemplate) or callable(obj):
        try:
            built = obj(**params)
        except TypeError as exc:
            raise CliError(
                f"Invalid parameters for {attr_name!r}: {exc}",
                hint="Check the function signature of your @nt.strategy template.",
                exit_code=2,
            ) from exc
        if not isinstance(built, Strategy):
            raise CliError(
                f"Target {attr_name!r} returned {type(built).__name__!r}; "
                "expected naughty.Strategy."
            )
        return built
    raise CliError(
        f"Target attribute {attr_name!r} has unsupported type {type(obj).__name__!r}.",
        hint=(
            "Expose an `nt.Strategy`, `@nt.strategy` template, or callable returning `nt.Strategy`."
        ),
    )


def _discover_strategy_in_module(
    module: ModuleType,
    attr_name: str | None,
    params: Mapping[str, Any],
) -> tuple[str, Strategy]:
    if attr_name is not None:
        if not hasattr(module, attr_name):
            raise CliError(
                f"Attribute {attr_name!r} not found in module {module.__name__!r}.",
                hint="Check the attribute name after `:` in your target path.",
                exit_code=2,
            )
        return attr_name, _instantiate_strategy_obj(getattr(module, attr_name), attr_name, params)

    pub = {k: v for k, v in vars(module).items() if not k.startswith("_")}
    templates = [(k, v) for k, v in pub.items() if isinstance(v, StrategyTemplate)]

    if params:
        if len(templates) == 1:
            name, obj = templates[0]
            return name, _instantiate_strategy_obj(obj, name, params)
        if callable(factory := getattr(module, "build_strategy", None)):
            return "build_strategy", _instantiate_strategy_obj(factory, "build_strategy", params)
        if len(templates) > 1:
            names = ", ".join(n for n, _ in templates)
            raise CliError(
                f"Multiple @nt.strategy templates found ({names}).",
                hint="Specify one explicitly as `path.py:<name>` when passing --param.",
                exit_code=2,
            )

    for name in _CONVENTIONAL_STRATEGY_NAMES:
        if hasattr(module, name):
            return name, _instantiate_strategy_obj(getattr(module, name), name, params)

    strategies = [(k, v) for k, v in pub.items() if isinstance(v, Strategy)]
    for matches, label in ((strategies, "Strategy"), (templates, "StrategyTemplate")):
        if len(matches) == 1:
            name, obj = matches[0]
            return name, _instantiate_strategy_obj(obj, name, params)
        if len(matches) > 1:
            names = ", ".join(n for n, _ in matches)
            raise CliError(
                f"Multiple {label} objects found ({names}).",
                hint="Specify one explicitly as `path.py:<name>`.",
                exit_code=2,
            )

    raise CliError(
        "No naughty Strategy or @nt.strategy template found in target module.",
        hint="Expose `strategy = nt.Strategy(...)` or specify `path.py:<attr>`.",
        exit_code=2,
    )


def _str_attr(module: ModuleType, name: str) -> str | None:
    val = getattr(module, name, None)
    return val if isinstance(val, str) and val.strip() else None


def _invoke_build_fee_model(
    factory: Callable[..., Any],
    *,
    strategy: Strategy,
    params: Mapping[str, Any],
) -> Any:
    try:
        sig = inspect.signature(factory)
    except TypeError, ValueError:
        return factory()

    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    has_var_kw = False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif name == "strategy" and param.kind is inspect.Parameter.POSITIONAL_ONLY:
            pos_args.append(strategy)
        elif param.kind in kw_kinds:
            if name == "strategy":
                kw_args["strategy"] = strategy
            elif name in params:
                kw_args[name] = params[name]
    if has_var_kw:
        kw_args = {**params, **kw_args}
    return factory(*pos_args, **kw_args)


def _discover_fee_model(
    module: ModuleType,
    strategy: Strategy,
    params: Mapping[str, Any],
) -> FeeModel | None:
    raw_factory = getattr(module, "build_fee_model", None)
    raw_model = getattr(module, "FEE_MODEL", None)
    if raw_factory is None and raw_model is None:
        return None

    if raw_factory is not None:
        if not callable(raw_factory):
            raise CliError(
                f"Module attribute 'build_fee_model' must be callable, "
                f"got {type(raw_factory).__name__!r}.",
                hint="Define `def build_fee_model(strategy, **params) -> FeeModel | None`.",
                exit_code=2,
            )
        try:
            built = _invoke_build_fee_model(raw_factory, strategy=strategy, params=params)
        except TypeError as exc:
            raise CliError(
                f"Failed to invoke 'build_fee_model': {exc}",
                hint=(
                    "Accept optional `strategy` and/or `**params` in `build_fee_model(...)`, "
                    "returning a Nautilus `FeeModel` or `None`."
                ),
                exit_code=2,
            ) from exc
        if built is None:
            return None
        if not isinstance(built, FeeModel):
            raise CliError(
                f"build_fee_model() returned {type(built).__name__!r}; "
                "expected Nautilus FeeModel or None.",
                hint="Return a `FeeModel` (such as `nt.TieredFeeModel`) or `None`.",
                exit_code=2,
            )
        return built

    if not isinstance(raw_model, FeeModel):
        raise CliError(
            f"Module attribute 'FEE_MODEL' must be a Nautilus FeeModel instance, "
            f"got {type(raw_model).__name__!r}.",
            hint="Set `FEE_MODEL = nt.TieredFeeModel(...)` or another Nautilus `FeeModel`.",
            exit_code=2,
        )
    return raw_model


@dataclass(frozen=True, slots=True)
class _LoadedTemplate:
    """Resolved ``@nt.strategy`` template plus module-level defaults discovered by the CLI."""

    template: _StrategyTemplate
    module_name: str
    attr_name: str
    default_timeframe: str | None = None
    default_symbol: str | None = None
    default_symbols: tuple[str, ...] | None = None
    default_data: Any = None
    load_data_fn: Callable[[], Any] | None = None
    fee_model: _FeeModel | None = None
    has_adapters: bool = False


def _extract_module_defaults(
    module: ModuleType,
) -> tuple[str | None, str | None, tuple[str, ...] | None, Any, Callable[[], Any] | None]:
    raw_syms = getattr(module, "SYMBOLS", None)
    default_syms = (
        tuple(raw_syms)
        if isinstance(raw_syms, list | tuple) and all(isinstance(s, str) for s in raw_syms)
        else None
    )
    raw_loader = getattr(module, "load_data", None)
    return (
        _str_attr(module, "TIMEFRAME"),
        _str_attr(module, "SYMBOL"),
        default_syms,
        getattr(module, "DATA", None),
        raw_loader if callable(raw_loader) else None,
    )


def _discover_template_in_module(
    module: ModuleType,
    attr_name: str | None,
) -> tuple[str, _StrategyTemplate]:
    if attr_name is not None:
        if not hasattr(module, attr_name):
            raise CliError(
                f"Attribute {attr_name!r} not found in module {module.__name__!r}.",
                hint="Check the attribute name after `:` in your target path.",
                exit_code=2,
            )
        obj = getattr(module, attr_name)
        if not isinstance(obj, StrategyTemplate):
            raise CliError(
                f"Target {attr_name!r} has type {type(obj).__name__!r}; "
                "expected a `@nt.strategy` StrategyTemplate.",
                hint=(
                    "Decorate your strategy function with `@nt.strategy` "
                    "or point to `path.py:<template>`."
                ),
                exit_code=2,
            )
        return attr_name, obj

    pub = {k: v for k, v in vars(module).items() if not k.startswith("_")}
    templates = [(k, v) for k, v in pub.items() if isinstance(v, StrategyTemplate)]
    if len(templates) == 1:
        return templates[0]
    if len(templates) > 1:
        names = ", ".join(n for n, _ in templates)
        raise CliError(
            f"Multiple @nt.strategy templates found ({names}).",
            hint="Specify one explicitly as `path.py:<name>`.",
            exit_code=2,
        )
    raise CliError(
        "No `@nt.strategy` StrategyTemplate found in target module.",
        hint=(
            "Decorate a parameterized function with `@nt.strategy` or specify `path.py:<template>`."
        ),
        exit_code=2,
    )


def _sample_template_strategy(template: _StrategyTemplate) -> Strategy | None:
    raw_callable: Any = template
    try:
        built: Any = raw_callable()
        if isinstance(built, Strategy):
            return built
    except TypeError:
        pass
    for _, strat in template.expand_grid():
        return strat
    return None


def _load_strategy_target(target: str, params: Mapping[str, Any]) -> LoadedTarget:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)
    default_tf, default_sym, default_syms, default_data, load_data_fn = _extract_module_defaults(
        module
    )
    return LoadedTarget(
        strategy=strat,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=default_tf,
        default_symbol=default_sym,
        default_symbols=default_syms,
        default_data=default_data,
        load_data_fn=load_data_fn,
        fee_model=_discover_fee_model(module, strat, params),
    )


def _load_template_target(target: str) -> _LoadedTemplate:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, template = _discover_template_in_module(module, attr_name)
    default_tf, default_sym, default_syms, default_data, load_data_fn = _extract_module_defaults(
        module
    )
    sample_strat = _sample_template_strategy(template)
    fee_model = _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
    return _LoadedTemplate(
        template=template,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=default_tf,
        default_symbol=default_sym,
        default_symbols=default_syms,
        default_data=default_data,
        load_data_fn=load_data_fn,
        fee_model=fee_model,
        has_adapters=bool(sample_strat.adapters) if sample_strat is not None else False,
    )


def _resolve_target_scope(
    args: argparse.Namespace,
    loaded: LoadedTarget | _LoadedTemplate,
    *,
    fallback_timeframe: str,
) -> tuple[str, str | None, tuple[str, ...] | None]:
    timeframe: str = args.timeframe or loaded.default_timeframe or fallback_timeframe
    symbols = _parse_symbols_arg(args.symbols)
    symbol: str | None = args.symbol
    if symbol is None and symbols is None:
        symbol = loaded.default_symbol
        symbols = loaded.default_symbols
    return timeframe, symbol, symbols


def _load_command_target(
    args: argparse.Namespace,
    *,
    fallback_timeframe: str,
) -> tuple[LoadedTarget, str, str | None, tuple[str, ...] | None]:
    loaded = _load_strategy_target(args.target, _parse_params(args.param))
    timeframe, symbol, symbols = _resolve_target_scope(
        args, loaded, fallback_timeframe=fallback_timeframe
    )
    return loaded, timeframe, symbol, symbols


def _resolve_cli_data(raw_data: str | None, loaded: LoadedTarget | _LoadedTemplate) -> Any:
    if raw_data is not None:
        data_path = Path(raw_data).expanduser()
        if not data_path.exists():
            raise CliError(
                f"Data path not found: {data_path}",
                hint="Pass a valid .parquet/.csv file or directory via --data.",
                exit_code=2,
            )
        if data_path.is_dir():
            files = sorted(
                p
                for p in data_path.iterdir()
                if p.info.is_file() and p.suffix.lower() in _DATA_FILE_SUFFIXES
            )
            if not files:
                raise CliError(
                    f"No .parquet or .csv files found in data directory: {data_path}",
                    hint="Place per-symbol files such as BTC.parquet inside the directory.",
                    exit_code=2,
                )
            return {p.stem: p for p in files}
        return data_path

    has_adapters = (
        bool(loaded.strategy.adapters) if isinstance(loaded, LoadedTarget) else loaded.has_adapters
    )
    if has_adapters:
        return None
    if loaded.default_data is not None:
        return loaded.default_data
    if loaded.load_data_fn is not None:
        return loaded.load_data_fn()

    raise CliError(
        "No data source provided for backtest.",
        hint=(
            "Pass `--data <file_or_dir>`, define `load_data()` in your strategy module, "
            "or attach data adapters via `.use(...)`."
        ),
        exit_code=2,
    )


def _validate_backtest_window(args: argparse.Namespace) -> float:
    capital = _validate_positive_float(args.capital, "--capital")
    if args.duration is not None:
        if args.start is not None and args.end is not None:
            raise CliError(
                "Cannot combine --start, --end, and --duration; pass at most two.",
                hint=(
                    "Use --start + --end, --start + --duration, --end + --duration, "
                    "or --duration alone."
                ),
                exit_code=2,
            )
        _parse_cli_duration_ns(args.duration, "--duration")
    return capital


def _render_tearsheet_args(res: Any, args: argparse.Namespace) -> tuple[Path | None, str | None]:
    if not args.tearsheet:
        return None, None
    if args.tearsheet == "-":
        return (
            None,
            res.tearsheet(None, format=args.tearsheet_format, theme=args.theme),
        )
    return (
        res.tearsheet(args.tearsheet, format=args.tearsheet_format, theme=args.theme),
        None,
    )


def _cmd_backtest(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    n_trials = _validate_positive_int(args.n_trials, "--n-trials") if args.validate else 1
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1h")
    res = nt.run(
        loaded.strategy,
        data=_resolve_cli_data(args.data, loaded),
        timeframe=timeframe,
        symbol=symbol,
        symbols=symbols,
        start=args.start,
        end=args.end,
        duration=args.duration,
        capital=capital,
        venue=args.venue,
        fee_model=loaded.fee_model,
    )
    tearsheet_path, tearsheet_stdout = _render_tearsheet_args(res, args)
    val_report = res.validate(n_trials=n_trials, seed=args.seed) if args.validate else None

    if args.json:
        payload: dict[str, Any] = {
            "strategy": res.strategy_name,
            "timeframe": res.timeframe,
            "initial_capital": res.initial_capital,
            "final_equity": res.final_equity,
            "metrics": dict(res.metrics),
            "diagnostics": res.diagnose(),
            "tearsheet": str(tearsheet_path) if tearsheet_path is not None else None,
        }
        if val_report is not None:
            payload["validation"] = val_report.to_dict()
        _print_json(payload)
    elif not args.quiet:
        if tearsheet_stdout is not None:
            print(tearsheet_stdout)
        elif args.chart:
            print(res.tearsheet(None, format="terminal"))
        else:
            print(res.summary())
        if args.diagnose:
            print(_style("\nDiagnostics:", _ANSI_BOLD))
            for key, value in res.diagnose().items():
                print(f"  {key}: {value}")
        if val_report is not None:
            print(f"\n{val_report.summary()}")
        if tearsheet_path is not None:
            print(f"Tearsheet written to {tearsheet_path}")
    return 0


_SWEEP_DISPLAY_METRICS: Final[tuple[tuple[str, str, Callable[[Any], str]], ...]] = (
    ("total_return", "return", lambda v: f"{float(v) * 100.0:+.2f}%"),
    ("sharpe", "sharpe", lambda v: f"{float(v):+.3f}"),
    ("max_drawdown", "max_dd", lambda v: f"{float(v) * 100.0:.2f}%"),
    ("win_rate", "win_rate", lambda v: f"{float(v) * 100.0:.1f}%"),
    ("trade_count", "trades", lambda v: f"{int(v)}"),
    ("final_equity", "final_eq", lambda v: f"{float(v):,.2f}"),
)


def _format_sweep_cell(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:g}" if math.isfinite(val) else "nan"
    return str(val)


def _format_sweep_table(df: Any, *, param_cols: Sequence[str], sort_by: str, top: int) -> str:
    shown = df if top == 0 else df.head(top)
    metric_specs = list(_SWEEP_DISPLAY_METRICS)
    displayed_keys = {k for k, _, _ in metric_specs}
    if sort_by not in displayed_keys and sort_by not in param_cols and sort_by in df.columns:
        metric_specs.insert(0, (sort_by, sort_by, _format_sweep_cell))

    headers = ["#", *param_cols, *(label for _, label, _ in metric_specs)]
    alignments: list[CellAlign] = ["right", *("right",) * (len(param_cols) + len(metric_specs))]
    rows: list[list[str]] = []
    for rank, row in enumerate(shown.iter_rows(named=True), start=1):
        cells = [str(rank), *(_format_sweep_cell(row.get(col)) for col in param_cols)]
        for col_key, _, fmt in metric_specs:
            val = row.get(col_key)
            cells.append("n/a" if val is None else fmt(val))
        rows.append(cells)

    return render_table(
        headers,
        rows,
        alignments=alignments,
        unicode=supports_unicode(sys.stdout),
        color=_use_color(sys.stdout),
    )


def _resolve_tabular_path(
    raw: str | None,
    flag: str,
    *,
    must_exist: bool = False,
) -> Path | None:
    if raw is None:
        return None
    path = Path(raw).expanduser()
    if path.suffix.lower() not in {".csv", ".parquet"}:
        raise CliError(
            f"Unsupported {flag} format {path.suffix!r} for {path}.",
            hint="Use a `.csv` or `.parquet` file path.",
            exit_code=2,
        )
    if must_exist and not path.is_file():
        raise CliError(
            f"Included return ledger file not found: {path}.",
            hint=f"Verify the path passed to `{flag}`.",
            exit_code=2,
        )
    return path


def _cmd_sweep(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    max_workers = (
        _validate_positive_int(args.max_workers, "--max-workers")
        if args.max_workers is not None
        else None
    )
    top = _validate_nonneg_int(args.top, "--top")
    where_fn = _compile_where_predicate(args.where) if args.where is not None else None
    pbo_partitions = (
        _validate_even_int(args.pbo_partitions, "--pbo-partitions", minimum=4)
        if args.validate
        else 16
    )
    rademacher_draws = (
        _validate_positive_int(args.rademacher_draws, "--rademacher-draws")
        if args.validate
        else 10_000
    )
    confidence = (
        _validate_open_unit_float(args.confidence, "--confidence") if args.validate else 0.95
    )

    export_path = _resolve_tabular_path(args.export, "--export")
    export_returns_path = _resolve_tabular_path(args.export_returns, "--export-returns")
    prior_ledger: ReturnLedger | None = None
    if args.include_ledger:
        inc_paths = [
            p
            for raw_inc in args.include_ledger
            if (p := _resolve_tabular_path(raw_inc, "--include-ledger", must_exist=True))
            is not None
        ]
        try:
            prior_ledger = ReturnLedger.load(*inc_paths)
        except (InvalidExprError, OSError) as exc:
            raise CliError(
                f"Failed to load --include-ledger archive: {exc}",
                hint="Pass return ledgers exported via `--export-returns` or `ReturnLedger.save`.",
                exit_code=2,
            ) from exc

    loaded = _load_template_target(args.target)
    timeframe, symbol, symbols = _resolve_target_scope(args, loaded, fallback_timeframe="1h")
    grid = nt.sweep(
        loaded.template,
        data=_resolve_cli_data(args.data, loaded),
        timeframe=timeframe,
        where=where_fn,
        max_workers=max_workers,
        symbol=symbol,
        symbols=symbols,
        start=args.start,
        end=args.end,
        duration=args.duration,
        capital=capital,
        venue=args.venue,
        fee_model=loaded.fee_model,
    )

    sort_by: str = args.sort_by
    should_max = False if args.ascending else (sort_by not in _MINIMIZED_METRICS)
    df = grid.to_polars(sort_by=sort_by, descending=should_max)
    param_cols = list(grid.results[0].params) if grid.results else []
    best_res = grid.best(sort_by, maximize=should_max) if grid.results else None

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        if export_path.suffix.lower() == ".csv":
            df.write_csv(export_path)
        else:
            df.write_parquet(export_path)

    active_ledger: ReturnLedger | None = None
    if prior_ledger is not None or export_returns_path is not None:
        cur_ledger = grid.to_ledger()
        active_ledger = (prior_ledger + cur_ledger) if prior_ledger is not None else cur_ledger
        if export_returns_path is not None:
            active_ledger.save(export_returns_path)

    tearsheet_path: Path | None = None
    tearsheet_stdout: str | None = None
    if best_res is not None:
        tearsheet_path, tearsheet_stdout = _render_tearsheet_args(best_res, args)

    val_dsr: Any = None
    val_rad: Any = None
    val_pbo: Any = None
    val_plateau: Any = None
    if args.validate and grid.results:
        val_plateau = grid.plateau(sort_by, maximize=should_max)
        target: ReturnLedger | nt.SweepResult = (
            active_ledger if (prior_ledger is not None and active_ledger is not None) else grid
        )
        if isinstance(target, ReturnLedger):
            led_metric = (
                "total_return"
                if sort_by in {"total_return", "cagr", "final_equity", "net_pnl"}
                else "sharpe"
            )
            val_dsr = target.dsr(metric=led_metric, confidence=confidence)
        else:
            val_dsr = target.dsr(sort_by, maximize=should_max, confidence=confidence)
        val_rad = target.rademacher(
            metric=args.rademacher_metric,
            n_draws=rademacher_draws,
            seed=args.seed,
        )
        if len(target) >= 2:
            val_pbo = target.pbo(
                n_partitions=pbo_partitions,
                metric=args.pbo_metric,
                seed=args.seed,
            )

    if args.json:
        payload: dict[str, Any] = {
            "template": grid.template_name,
            "timeframe": timeframe,
            "count": len(grid),
            "sort_by": sort_by,
            "descending": should_max,
            "best": (
                {
                    "params": dict(best_res.params),
                    "final_equity": best_res.final_equity,
                    "metrics": dict(best_res.metrics),
                }
                if best_res is not None
                else None
            ),
            "results": df.to_dicts(),
            "export": str(export_path) if export_path is not None else None,
            "export_returns": (
                str(export_returns_path) if export_returns_path is not None else None
            ),
            "tearsheet": str(tearsheet_path) if tearsheet_path is not None else None,
        }
        if prior_ledger is not None and active_ledger is not None:
            payload["ledger_count"] = len(active_ledger)
        if args.validate:
            payload["validation"] = (
                {
                    "dsr": val_dsr.to_dict(),
                    "rademacher": val_rad.to_dict(),
                    "pbo": val_pbo.to_dict() if val_pbo is not None else None,
                    "plateau": val_plateau.to_dict(),
                }
                if grid.results
                else None
            )
        _print_json(payload)
    elif not args.quiet:
        if not grid.results:
            print(f"Sweep {grid.template_name!r} produced 0 results.")
        else:
            shown_count = len(grid) if top == 0 else min(top, len(grid))
            title = _style(
                f"Sweep: {grid.template_name} ({len(grid)} combinations, showing top "
                f"{shown_count} by {sort_by})",
                _ANSI_BOLD,
            )
            print(title)
            print(_format_sweep_table(df, param_cols=param_cols, sort_by=sort_by, top=top))
            if best_res is not None:
                print(f"Best params: {best_res.params}")
        if val_dsr is not None:
            print(f"\n{val_dsr.summary()}")
        if val_rad is not None:
            print(f"\n{val_rad.summary()}")
        if val_pbo is not None:
            print(f"\n{val_pbo.summary()}")
        elif args.validate and grid.results:
            print("\nCSCV/PBO skipped: requires at least 2 sweep variants.")
        if val_plateau is not None:
            print(f"\n{val_plateau.summary()}")
        if tearsheet_stdout is not None:
            print(f"\n{tearsheet_stdout}")
        if export_path is not None:
            print(f"Sweep results written to {export_path}")
        if export_returns_path is not None:
            print(f"Candidate returns ledger written to {export_returns_path}")
        if tearsheet_path is not None:
            print(f"Best tearsheet written to {tearsheet_path}")
    return 0


def _load_validation_target(
    args: argparse.Namespace,
) -> tuple[
    LoadedTarget | _LoadedTemplate,
    Strategy | _StrategyTemplate,
    Callable[[], Strategy],
]:
    params = _parse_params(args.param)
    if params and args.template:
        raise CliError(
            "Cannot combine --param with --template.",
            hint=(
                "Use --param to evaluate a single concrete strategy, "
                "or --template for grid optimization."
            ),
            exit_code=2,
        )
    if params and args.where is not None:
        raise CliError(
            "Cannot combine --param with --where.",
            hint="--where filters `@nt.strategy` template grids; omit --param when using --where.",
            exit_code=2,
        )

    path_or_mod, attr_name = _split_target_spec(args.target)
    module = _import_target_module(path_or_mod)
    default_tf, default_sym, default_syms, default_data, load_data_fn = _extract_module_defaults(
        module
    )

    explicit_template = (
        not params
        and attr_name is not None
        and isinstance(getattr(module, attr_name, None), StrategyTemplate)
    )
    prefer_template = bool(args.template or explicit_template or args.where is not None)
    if prefer_template:
        resolved_attr, tmpl = _discover_template_in_module(module, attr_name)
        sample_strat = _sample_template_strategy(tmpl)
        fee_model = (
            _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
        )
        loaded_tmpl = _LoadedTemplate(
            template=tmpl,
            module_name=module.__name__,
            attr_name=resolved_attr,
            default_timeframe=default_tf,
            default_symbol=default_sym,
            default_symbols=default_syms,
            default_data=default_data,
            load_data_fn=load_data_fn,
            fee_model=fee_model,
            has_adapters=bool(sample_strat.adapters) if sample_strat is not None else False,
        )
        return (
            loaded_tmpl,
            tmpl,
            lambda: _instantiate_strategy_obj(tmpl, resolved_attr, {}),
        )

    # Without --param or --template, if the module exposes only a StrategyTemplate (and no
    # concrete Strategy), keep the template for Layer-2 grid optimization while instantiating
    # defaults lazily for Layer-1 / --stress.
    if not params and attr_name is None:
        pub = {k: v for k, v in vars(module).items() if not k.startswith("_")}
        has_concrete = any(
            isinstance(getattr(module, name, None), Strategy)
            for name in _CONVENTIONAL_STRATEGY_NAMES
        ) or any(isinstance(v, Strategy) for v in pub.values())
        templates = [(k, v) for k, v in pub.items() if isinstance(v, StrategyTemplate)]
        if not has_concrete and len(templates) == 1:
            resolved_attr, tmpl = templates[0]
            sample_strat = _sample_template_strategy(tmpl)
            fee_model = (
                _discover_fee_model(module, sample_strat, {}) if sample_strat is not None else None
            )
            loaded_tmpl = _LoadedTemplate(
                template=tmpl,
                module_name=module.__name__,
                attr_name=resolved_attr,
                default_timeframe=default_tf,
                default_symbol=default_sym,
                default_symbols=default_syms,
                default_data=default_data,
                load_data_fn=load_data_fn,
                fee_model=fee_model,
                has_adapters=bool(sample_strat.adapters) if sample_strat is not None else False,
            )
            return (
                loaded_tmpl,
                tmpl,
                lambda: _instantiate_strategy_obj(tmpl, resolved_attr, {}),
            )

    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)
    loaded_strat = LoadedTarget(
        strategy=strat,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=default_tf,
        default_symbol=default_sym,
        default_symbols=default_syms,
        default_data=default_data,
        load_data_fn=load_data_fn,
        fee_model=_discover_fee_model(module, strat, params),
    )
    return loaded_strat, strat, lambda: strat


def _cmd_validate(args: argparse.Namespace) -> int:
    capital = _validate_backtest_window(args)
    run_mcpt = bool(args.mcpt or args.all)
    run_wfa = bool(args.walk_forward or args.all)
    run_stress = bool(args.stress or args.all)
    run_report = bool(args.report or args.all or not (run_mcpt or run_wfa or run_stress))

    max_workers = (
        _validate_positive_int(args.max_workers, "--max-workers")
        if args.max_workers is not None
        else None
    )
    where_fn = _compile_where_predicate(args.where) if args.where is not None else None
    confidence = _validate_open_unit_float(args.confidence, "--confidence")
    n_trials = _validate_positive_int(args.n_trials, "--n-trials")
    n_boot = _validate_positive_int(args.n_boot, "--n-boot")
    n_sims = _validate_positive_int(args.n_sims, "--n-sims")
    n_blocks = _validate_positive_int(args.n_blocks, "--n-blocks")
    benchmark_sharpe = _validate_finite_float(args.benchmark_sharpe, "--benchmark-sharpe")
    n_perms = _validate_positive_int(args.n_perms, "--n-perms")
    start_index = _validate_nonneg_int(args.start_index, "--start-index")
    if args.oos_start is not None and start_index > 0:
        raise CliError(
            "Cannot combine --oos-start with --start-index > 0.",
            hint="Use --oos-start for out-of-sample MCPT or --start-index for leading warmup bars.",
            exit_code=2,
        )
    n_splits = _validate_positive_int(args.n_splits, "--n-splits")
    train_ratio = _validate_open_unit_float(args.train_ratio, "--train-ratio")
    embargo_bars = _validate_nonneg_int(args.embargo_bars, "--embargo-bars")
    warmup_bars = _validate_nonneg_int(args.warmup_bars, "--warmup-bars")
    multipliers = _parse_multipliers_arg(args.multipliers)

    loaded, eval_target, get_concrete = _load_validation_target(args)
    timeframe, symbol, symbols = _resolve_target_scope(args, loaded, fallback_timeframe="1h")
    data = _resolve_cli_data(args.data, loaded)

    common_kw: dict[str, Any] = {
        "data": data,
        "timeframe": timeframe,
        "symbol": symbol,
        "symbols": symbols,
        "start": args.start,
        "end": args.end,
        "duration": args.duration,
        "capital": capital,
        "venue": args.venue,
    }

    concrete_strat: Strategy | None = None
    if run_report or run_stress:
        concrete_strat = get_concrete()

    checks: list[str] = []
    sections: list[str] = []
    payload: dict[str, Any] = {
        "strategy": eval_target.name,
        "timeframe": timeframe,
        "checks": checks,
    }

    if run_report:
        assert concrete_strat is not None
        bt_res = nt.run(concrete_strat, **common_kw, fee_model=loaded.fee_model)
        report = bt_res.validate(
            n_trials=n_trials,
            n_boot=n_boot,
            n_sims=n_sims,
            n_blocks=n_blocks,
            confidence=confidence,
            benchmark_sharpe=benchmark_sharpe,
            seed=args.seed,
        )
        checks.append("report")
        payload["report"] = report.to_dict()
        sections.append(report.summary())

    if run_mcpt:
        mcpt_res = nt.mcpt(
            eval_target,
            **common_kw,
            n_perms=n_perms,
            metric=args.metric,
            seed=args.seed,
            where=where_fn,
            start_index=start_index,
            oos_start=args.oos_start,
            permute_volume=not bool(args.no_permute_volume),
            permute_aux=bool(args.permute_aux),
            max_workers=max_workers,
            fee_model=loaded.fee_model,
        )
        checks.append("mcpt")
        payload["mcpt"] = mcpt_res.to_dict()
        sections.append(mcpt_res.summary())

    if run_wfa:
        wf_res = nt.walk_forward(
            eval_target,
            **common_kw,
            n_splits=n_splits,
            train_ratio=train_ratio,
            anchored=bool(args.anchored),
            embargo_bars=embargo_bars,
            warmup_bars=warmup_bars,
            metric=args.metric,
            where=where_fn,
            max_workers=max_workers,
            fee_model=loaded.fee_model,
        )
        checks.append("walk_forward")
        payload["walk_forward"] = wf_res.to_dict()
        sections.append(wf_res.summary())

    if run_stress:
        assert concrete_strat is not None
        stress_res = nt.stress_test(
            concrete_strat,
            **common_kw,
            multipliers=multipliers,
            metric=args.metric,
        )
        checks.append("stress")
        payload["stress"] = stress_res.to_dict()
        sections.append(stress_res.summary())

    if args.json:
        _print_json(payload)
    elif not args.quiet:
        print("\n\n".join(sections))
    return 0


@contextlib.contextmanager
def _graceful_shutdown_guard() -> Generator[threading.Event]:
    """Two-stage ``SIGINT``/``SIGTERM`` guard (first signal sets stop_event; second force-exits)."""
    stop_event = threading.Event()
    previous: list[tuple[int, Any]] = []

    def _handle_signal(signum: int, _frame: Any) -> None:
        if not stop_event.is_set():
            stop_event.set()
            if signum == signal.SIGINT:
                sys.stderr.write(
                    _style(
                        "\nStopping gracefully... (press Ctrl-C again to force exit)\n",
                        _ANSI_YELLOW,
                        stream=sys.stderr,
                    )
                )
                sys.stderr.flush()
            return
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                with contextlib.suppress(ValueError, OSError):
                    prev = signal.getsignal(sig)
                    signal.signal(sig, _handle_signal)
                    previous.append((sig, prev))

    try:
        yield stop_event
    finally:
        for sig, prev in previous:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, prev)


def _dry_run_instruments(
    traded_symbols: Sequence[str],
    reference_symbols: Sequence[str],
) -> dict[str, str]:
    inst_map = {
        sym: sym if "." in sym else resolve_hl_instrument_id(sym, hip3=":" in sym)
        for sym in traded_symbols
    }
    for sym in reference_symbols:
        inst_map.setdefault(sym, sym if "." in sym else f"{sym}.TRADFI")
    return inst_map


def _cmd_run_dry(args: argparse.Namespace) -> int:
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1h")
    strat = loaded.strategy
    probe_symbol = symbol or (symbols[0] if symbols else None)
    plan = strat.inspect(timeframe=timeframe, symbol=probe_symbol)

    traded = list(symbols or ())
    if symbol and symbol not in traded:
        traded.insert(0, symbol)
    if not traded:
        traded = list(plan.traded_symbols) or ["BTC"]

    inst_map = _dry_run_instruments(traded, plan.reference_symbols)
    bound_plan = strat.inspect(
        timeframe=timeframe,
        instruments=inst_map,
        symbol=probe_symbol,
        reference_only=plan.reference_symbols,
    )
    strat.compile(instruments=inst_map, timeframe=timeframe, reference_only=plan.reference_symbols)

    parity_payload: dict[str, Any] | None = None
    if args.verify_parity:
        data = _resolve_cli_data(args.data, loaded)
        if data is None:
            raise CliError(
                "--verify-parity requires an explicit dataset.",
                hint="Pass `--data <file_or_dir>` or define `load_data()` in your strategy module.",
                exit_code=2,
            )
        parity_data = data if isinstance(data, Mapping) else {traded[0]: data}
        report = nt.verify_parity(strat, data=parity_data, timeframe=timeframe)
        parity_payload = {
            "passed": report.passed,
            "compared_bars": report.compared_bars,
            "max_abs_diff": report.max_abs_diff,
            "mismatches": list(report.mismatches),
        }
        if not report.passed and not args.json:
            _print_error(f"Dry-run parity check failed: {report.mismatches}")
            return 1

    ok = parity_payload is None or bool(parity_payload["passed"])
    payload: dict[str, Any] = {
        "mode": "dry",
        "status": "ok" if ok else "failed",
        "strategy": bound_plan.strategy_name,
        "strategy_mode": bound_plan.mode.value,
        "timeframe": timeframe,
        "min_resolution": bound_plan.min_resolution,
        "warmup_by_tf": dict(bound_plan.warmup_by_tf),
        "traded_symbols": list(bound_plan.traded_symbols),
        "reference_symbols": list(bound_plan.reference_symbols),
        "required_streams": sorted(bound_plan.required_streams),
        "adapters": [type(a).__name__ for a in strat.adapters],
        "warnings": list(bound_plan.warnings),
        "compile": "ok",
    }
    if parity_payload is not None:
        payload["parity"] = parity_payload

    rc = 0 if ok else 1
    if args.json:
        _print_json(payload)
        return rc
    if args.quiet:
        return rc

    print(f"{_style('Dry run OK:', f'{_ANSI_BOLD}{_ANSI_GREEN}')} {bound_plan.strategy_name}")
    for label, key, always in (
        ("mode", "strategy_mode", True),
        ("timeframe", "timeframe", True),
        ("min_resolution", "min_resolution", True),
        ("warmup_by_tf", "warmup_by_tf", True),
        ("traded_symbols", "traded_symbols", True),
        ("reference_symbols", "reference_symbols", False),
        ("required_streams", "required_streams", False),
        ("adapters", "adapters", False),
    ):
        if always or payload[key]:
            print(f"  {f'{label}:':<18} {payload[key]}")
    if bound_plan.warnings:
        print(_style("  warnings:", _ANSI_YELLOW))
        for warn in bound_plan.warnings:
            print(f"    - {warn}")
    if parity_payload is not None:
        passed_label = _style("PASSED", f"{_ANSI_BOLD}{_ANSI_GREEN}")
        print(f"  parity:            {passed_label} ({parity_payload['compared_bars']} bars)")
    return 0


def _cmd_run_session(args: argparse.Namespace) -> int:
    is_live = args.mode == "live"
    is_signal_feed = args.mode == "signal-feed"
    capital = 0.0
    if is_live:
        if not args.confirm_live:
            raise CliError(
                "Refusing to start live trading without --confirm-live.",
                hint=(
                    "Live mode places real orders with real capital. Set your venue credentials "
                    "in your environment (e.g. `HL_PRIVATE_KEY` or `BINANCE_API_KEY` / "
                    "`BINANCE_API_SECRET`) and pass `--confirm-live`, or use `naughty run paper` "
                    "for simulated execution."
                ),
                exit_code=2,
            )
    else:
        capital = _validate_positive_float(args.capital, "--capital")

    venue_name: str | None = None
    if args.venue is not None:
        venue_name = str(args.venue).strip()
        if not venue_name:
            raise CliError("--venue must be a non-empty venue name.", exit_code=2)
        try:
            probe_venue = resolve_live_venue(venue_name)
        except (AdapterError, TypeError, ValueError) as exc:
            raise CliError(str(exc), exit_code=2) from exc
        close_probe = getattr(probe_venue, "close", None)
        if callable(close_probe):
            close_probe()

    signal_symbol_map: dict[str, str] | None = None
    signal_max_notional_usd: float | None = None
    signal_port = 8765
    signal_disconnect_ms = 30_000
    if is_signal_feed:
        if not (0 <= args.port <= 65_535):
            raise CliError(
                f"--port must be between 0 and 65535, got {args.port!r}.",
                exit_code=2,
            )
        signal_port = int(args.port)
        signal_disconnect_ms = _validate_nonneg_int(
            args.disconnect_flatten_after_ms, "--disconnect-flatten-after-ms"
        )
        if args.max_notional_usd is not None:
            signal_max_notional_usd = _validate_positive_float(
                args.max_notional_usd, "--max-notional-usd"
            )
        signal_symbol_map = _parse_symbol_map(args.symbol_map)

    max_seconds = (
        _validate_positive_float(args.max_seconds, "--max-seconds")
        if args.max_seconds is not None
        else None
    )
    warmup_minutes = _validate_positive_int(args.warmup_minutes, "--warmup-minutes")
    warmup_bars = (
        _validate_positive_int(args.warmup_bars, "--warmup-bars")
        if args.warmup_bars is not None
        else None
    )
    allocated_capital = (
        _validate_positive_float(args.allocated_capital, "--allocated-capital")
        if args.allocated_capital is not None
        else None
    )
    isolate_positions = bool(args.isolate_positions)
    flatten_on_stop = bool(args.flatten_on_stop)
    risk_limits: RiskLimits | None = None
    if any(
        val is not None
        for val in (
            args.max_drawdown_pct,
            args.max_daily_loss_pct,
            args.max_daily_loss_usd,
            args.max_order_notional_usd,
            args.max_gross_leverage,
            args.max_consecutive_rejections,
        )
    ):
        try:
            risk_limits = RiskLimits(
                max_drawdown_pct=args.max_drawdown_pct,
                max_daily_loss_pct=args.max_daily_loss_pct,
                max_daily_loss_usd=args.max_daily_loss_usd,
                max_order_notional_usd=args.max_order_notional_usd,
                max_gross_leverage=args.max_gross_leverage,
                max_consecutive_rejections=args.max_consecutive_rejections,
                on_trip=args.risk_on_trip,
                stop_on_trip=bool(args.stop_on_trip),
            )
        except InvalidExprError as exc:
            raise CliError(str(exc), exit_code=2) from exc
    try:
        wd_val = require_finite_secs(args.watchdog_secs, "--watchdog-secs", allow_zero=True)
        ev_mb = require_finite_secs(args.events_max_mb, "--events-max-mb", allow_zero=True)
        equity_snapshot_interval_secs = resolve_equity_snapshot_interval_secs(
            args.equity_snapshot_interval
        )
        universe_refresh_secs = (
            require_finite_secs(
                args.universe_refresh_secs, "--universe-refresh-secs", allow_zero=True
            )
            if args.universe_refresh_secs is not None
            else None
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc
    watchdog_sec: float | None = wd_val if wd_val else None
    events_max_bytes: int | None = max(1, round(ev_mb * 1024 * 1024)) if ev_mb else None
    events_backup_count = _validate_nonneg_int(args.events_backups, "--events-backups")

    stale_feed_spec = str(args.stale_feed_timeout).strip()
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1m")
    try:
        resolve_stale_feed_timeout_secs(
            stale_feed_spec,
            timeframe=timeframe,
            has_continuous_feed=False,
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc

    if args.env_file is not None and not args.service:
        raise CliError(
            "--env-file can only be used together with --service.",
            hint="Pass --service to install a systemd user unit with EnvironmentFile=.",
            exit_code=2,
        )
    if getattr(args, "webhook", None) is not None and args.service:
        raise CliError(
            "--webhook cannot be combined with --service (webhook URLs may contain secrets).",
            hint=(
                "Run `naughty ops serve --service --env-file ops.env` for fleet alerting, "
                "or pass webhook credentials via --env-file."
            ),
            exit_code=2,
        )

    env_file_path: Path | None = None
    if args.env_file is not None:
        env_candidate = Path(args.env_file).expanduser()
        if not env_candidate.is_file():
            raise CliError(
                f"Environment file not found: {env_candidate}",
                hint="Pass an existing file path to --env-file (e.g. ~/.config/naughty/live.env).",
                exit_code=2,
            )
        env_file_path = env_candidate.resolve()

    try:
        run_name = (
            sanitize_run_name(args.name)
            if args.name is not None
            else default_run_name(loaded.strategy.name, args.mode)
        )
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc

    resolved_state_dir: Path | None
    if args.state_dir is not None:
        resolved_state_dir = Path(args.state_dir).expanduser().resolve()
    elif args.service or args.name is not None:
        resolved_state_dir = default_runs_root() / run_name
    else:
        resolved_state_dir = None

    manifest_symbols: tuple[str, ...] = tuple(
        dict.fromkeys([*([] if symbol is None else [symbol]), *(symbols or ())])
    )

    if args.service:
        assert resolved_state_dir is not None
        service_target = _resolve_service_target_spec(args.target)
        signal_service_kwargs: dict[str, Any] = (
            {
                "signal_host": args.host if args.host != "127.0.0.1" else None,
                "signal_port": signal_port if signal_port != 8765 else None,
                "signal_account": args.account,
                "signal_advertise_url": args.advertise_url,
                "signal_exec_style": args.exec_style if args.exec_style != "market" else None,
                "signal_disconnect_flatten_after_ms": (
                    signal_disconnect_ms if signal_disconnect_ms != 30_000 else None
                ),
                "signal_max_notional_usd": signal_max_notional_usd,
                "signal_symbol_map": args.symbol_map,
                "signal_no_announce": bool(args.no_announce),
            }
            if is_signal_feed
            else {}
        )
        default_events_mb = DEFAULT_EVENTS_MAX_BYTES / (1024 * 1024)
        exec_start = build_service_exec_start(
            mode=args.mode,
            target=service_target,
            state_dir=resolved_state_dir,
            name=run_name,
            timeframe=timeframe,
            venue=venue_name,
            symbol=symbol,
            symbols=symbols,
            params=args.param,
            capital=capital if not is_live else None,
            max_seconds=max_seconds,
            hydrate_warmup=bool(args.hydrate_warmup),
            warmup_minutes=warmup_minutes if args.warmup_minutes != 90 else None,
            warmup_bars=warmup_bars,
            trader_id=args.trader_id,
            universe_refresh_secs=universe_refresh_secs,
            no_settle_funding=bool(args.no_settle_funding),
            stale_feed_timeout=stale_feed_spec if stale_feed_spec.lower() != "auto" else None,
            equity_snapshot_interval=(
                str(args.equity_snapshot_interval).strip()
                if equity_snapshot_interval_secs != DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
                else None
            ),
            events_max_mb=(ev_mb if ev_mb is not None and ev_mb != default_events_mb else None),
            events_backups=(
                events_backup_count if events_backup_count != DEFAULT_EVENTS_BACKUP_COUNT else None
            ),
            account_address=getattr(args, "account_address", None),
            vault_address=getattr(args, "vault_address", None),
            confirm_live=bool(getattr(args, "confirm_live", False)),
            risk_limits=risk_limits,
            flatten_on_stop=flatten_on_stop,
            on_disconnect=str(getattr(args, "on_disconnect", "restart")),
            allocated_capital=allocated_capital,
            isolate_positions=isolate_positions,
            **signal_service_kwargs,
        )
        install_res = install_and_start_service(
            name=run_name,
            mode=args.mode,
            strategy_name=loaded.strategy.name,
            target=service_target,
            timeframe=timeframe,
            symbols=manifest_symbols,
            state_dir=resolved_state_dir,
            exec_start=exec_start,
            env_file=env_file_path,
            watchdog_sec=watchdog_sec,
            command_runner=_SERVICE_COMMAND_RUNNER,
        )
        if args.json:
            _print_json(
                {
                    "action": "service_started",
                    "name": install_res.name,
                    "mode": args.mode,
                    "strategy": loaded.strategy.name,
                    "unit_name": install_res.unit_name,
                    "unit_path": str(install_res.unit_path),
                    "state_dir": str(install_res.state_dir),
                    "manifest_path": str(install_res.manifest_path),
                    "env_file": str(install_res.env_file) if install_res.env_file else None,
                }
            )
            return 0
        if not args.quiet:
            print(
                f"{_style('Started service:', f'{_ANSI_BOLD}{_ANSI_GREEN}')} "
                f"{install_res.unit_name}"
            )
            print(f"  name:      {install_res.name}")
            print(f"  unit:      {install_res.unit_path}")
            print(f"  state_dir: {install_res.state_dir}")
            if install_res.env_file is not None:
                print(f"  env_file:  {install_res.env_file}")
            elif is_live:
                note = _style("note:", f"{_ANSI_BOLD}{_ANSI_YELLOW}", stream=sys.stderr)
                print(
                    f"{note} Live credentials (e.g. HL_PRIVATE_KEY / BINANCE_API_SECRET) are never "
                    f"written inline in {install_res.unit_name}. Pass --env-file <path> or import "
                    "them into your systemd user environment.",
                    file=sys.stderr,
                )
            print(f"  report:    naughty report {install_res.name}")
            print(f"  logs:      naughty logs {install_res.name}")
            print(f"  stop:      naughty stop {install_res.name}")
        return 0

    webhook_url = getattr(args, "webhook", None)
    event_sink = WebhookSink(str(webhook_url)) if webhook_url else None

    common_kwargs: dict[str, Any] = {
        "timeframe": timeframe,
        "venue": venue_name,
        "symbol": symbol,
        "symbols": symbols,
        "universe_refresh_secs": universe_refresh_secs,
        "settle_funding": not bool(args.no_settle_funding),
        "state_dir": resolved_state_dir,
        "max_seconds": max_seconds,
        "hydrate_warmup": bool(args.hydrate_warmup),
        "warmup_minutes": warmup_minutes,
        "warmup_bars": warmup_bars,
        "risk_limits": risk_limits,
        "flatten_on_stop": flatten_on_stop,
        "on_disconnect": str(getattr(args, "on_disconnect", "restart")),
        "event_sink": event_sink,
        "allocated_capital": allocated_capital,
        "isolate_positions": isolate_positions,
        "stale_feed_timeout": stale_feed_spec,
        "equity_snapshot_interval_secs": equity_snapshot_interval_secs,
        "events_max_bytes": events_max_bytes,
        "events_backup_count": events_backup_count,
    }
    if resolved_state_dir is not None:
        common_kwargs["run_name"] = run_name
        common_kwargs["_manifest_target"] = _resolve_service_target_spec(args.target)

    with _graceful_shutdown_guard() as stop_event:
        if is_live:
            live_res = nt.live(
                loaded.strategy,
                **common_kwargs,
                trader_id=args.trader_id or "NAUGHTY-LIVE",
                account_address=args.account_address,
                vault_address=args.vault_address,
                confirm_live=True,
                stop_event=stop_event,
            )
        elif is_signal_feed:
            auth_token = os.environ.get("NAUGHTY_SIGNAL_AUTH_TOKEN") or None
            live_res = nt.signal_feed(
                loaded.strategy,
                host=args.host,
                port=signal_port,
                account=args.account,
                auth_token=auth_token,
                symbol_map=signal_symbol_map,
                max_notional_usd=signal_max_notional_usd,
                advertise_url=args.advertise_url,
                exec_style=args.exec_style,
                disconnect_flatten_after_ms=signal_disconnect_ms,
                announce=not bool(args.no_announce or args.json or args.quiet),
                **common_kwargs,
                capital=capital,
                fee_model=loaded.fee_model,
                trader_id=args.trader_id or "NAUGHTY-SIGNAL",
                stop_event=stop_event,
            )
        else:
            live_res = nt.paper(
                loaded.strategy,
                **common_kwargs,
                capital=capital,
                fee_model=loaded.fee_model,
                trader_id=args.trader_id or "NAUGHTY-PAPER",
                stop_event=stop_event,
            )

    if args.json:
        _print_json(asdict(live_res))
    elif not args.quiet:
        print(live_res.summary())
        if live_res.state_path is not None:
            print(f"State saved to {live_res.state_path}")
    return 0


def _resolve_run_dir_cli(target: str, *, hint: str) -> Path:
    try:
        return resolve_run_dir(target)
    except FileNotFoundError as exc:
        raise CliError(str(exc), hint=hint, exit_code=2) from exc


def _cmd_stop(args: argparse.Namespace) -> int:
    timeout = _validate_positive_float(args.timeout, "--timeout")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )

    res = stop_run(
        state_dir,
        timeout=timeout,
        force=bool(args.force),
        clean=bool(args.clean),
        flatten=bool(args.flatten),
        command_runner=_SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "previous_status": res.previous_status.value,
                "status": res.status.value,
                "stopped_via": res.stopped_via,
                "pid": res.pid,
                "unit_name": res.unit_name,
                "cleaned": res.cleaned,
                "removed_unit_path": str(res.removed_unit_path) if res.removed_unit_path else None,
                "flatten_requested": res.flatten_requested,
            }
        )
        return 0
    if args.quiet:
        return 0

    label = (
        _style("Already stopped:", _ANSI_CYAN)
        if res.stopped_via == "already_stopped"
        else _style("Stopped:", f"{_ANSI_BOLD}{_ANSI_GREEN}")
    )
    suffix = " [flatten requested]" if res.flatten_requested else ""
    print(f"{label} {res.name} (via {res.stopped_via}){suffix}")
    if res.removed_unit_path is not None:
        print(f"  removed unit: {res.removed_unit_path}")
    print(f"  state_dir:    {res.state_dir} (preserved for `naughty report`)")
    return 0


def _cmd_halt_or_resume(args: argparse.Namespace, *, action: str) -> int:
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )
    fn = halt_run if action == "halt" else resume_run
    res = fn(state_dir, reason=str(args.reason), command_runner=_SERVICE_COMMAND_RUNNER)
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "status": res.status.value,
                "action": res.action,
                "reason": res.reason,
                "request_written": res.request_written,
            }
        )
        return 0
    if not args.quiet:
        if not res.request_written:
            print(
                f"{_style('Not running:', f'{_ANSI_BOLD}{_ANSI_YELLOW}')} "
                f"{res.name} (status={res.status.value})"
            )
        elif action == "halt":
            print(
                f"{_style('Halt requested:', f'{_ANSI_BOLD}{_ANSI_YELLOW}')} "
                f"{res.name} (reduce-only mode; reason={res.reason})"
            )
        else:
            print(
                f"{_style('Resume requested:', f'{_ANSI_BOLD}{_ANSI_GREEN}')} "
                f"{res.name} (reason={res.reason})"
            )
    return 0


def _cmd_halt(args: argparse.Namespace) -> int:
    return _cmd_halt_or_resume(args, action="halt")


def _cmd_resume(args: argparse.Namespace) -> int:
    return _cmd_halt_or_resume(args, action="resume")


def _cmd_ops_serve(args: argparse.Namespace) -> int:
    poll_secs = _validate_positive_float(args.poll_interval, "--poll-interval")
    port = _validate_nonneg_int(args.port, "--port")
    if port > 65_535:
        raise CliError(f"--port must be in [0, 65535], got {port}.", exit_code=2)
    cfg = ops_config_from_env(
        runs_dir=args.runs_dir,
        host=str(args.host),
        port=port,
        allow_control=bool(args.allow_control),
        poll_interval_secs=poll_secs,
    )
    server = OpsServer(cfg)
    server.serve_forever()
    return 0


def _cmd_ops_schema(args: argparse.Namespace) -> int:
    prompt = ledger_schema_prompt()
    if args.json:
        _print_json({"prompt": prompt})
        return 0
    print(prompt)
    return 0


def _cmd_ops_sql(args: argparse.Namespace) -> int:
    max_rows = _validate_positive_int(args.max_rows, "--max-rows")
    timeout_ms = _validate_positive_int(args.timeout_ms, "--timeout-ms")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name or a state_dir containing ledger.db.",
    )
    db_path = state_dir / LEDGER_FILENAME
    if not db_path.is_file():
        raise CliError(
            f"Ledger not found: {db_path}",
            hint="Verify the run has started and created ledger.db.",
            exit_code=1,
        )
    try:
        with LiveLedgerReader(db_path) as rdr:
            res = rdr.query_sql(args.sql, max_rows=max_rows, timeout_ms=timeout_ms)
    except (ValueError, PermissionError, TimeoutError) as exc:
        raise CliError(str(exc), exit_code=2) from exc
    if args.json:
        _print_json(
            {
                "columns": list(res.columns),
                "rows": [list(r) for r in res.rows],
                "row_count": len(res.rows),
                "truncated": res.truncated,
                "elapsed_ms": res.elapsed_ms,
            }
        )
        return 0
    if not res.columns:
        return 0
    print(
        render_table(
            list(res.columns),
            [["" if v is None else str(v) for v in row] for row in res.rows],
        )
    )
    if res.truncated:
        print(f"(truncated at {len(res.rows)} rows; pass --max-rows to adjust)")
    return 0


def _cmd_flatten(args: argparse.Namespace) -> int:
    timeout = _validate_positive_float(args.timeout, "--timeout")
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty run --name/--service` or a valid --state-dir path.",
    )
    res = flatten_run(
        state_dir,
        timeout=timeout,
        force=bool(args.force),
        clean=bool(args.clean),
        reason=str(args.reason),
        command_runner=_SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(
            {
                "name": res.name,
                "state_dir": str(res.state_dir),
                "previous_status": res.previous_status.value,
                "status": res.status.value,
                "stopped_via": res.stopped_via,
                "flattened": res.flattened,
                "reason": res.reason,
                "pid": res.pid,
                "unit_name": res.unit_name,
                "cleaned": res.cleaned,
                "removed_unit_path": str(res.removed_unit_path) if res.removed_unit_path else None,
                "ledger_open_positions": res.ledger_open_positions,
            }
        )
        return 1 if res.ledger_open_positions > 0 else 0
    if not args.quiet:
        if res.stopped_via == "not_running":
            label = _style("Not running:", f"{_ANSI_BOLD}{_ANSI_YELLOW}")
            print(
                f"{label} {res.name} "
                f"(status={res.status.value}, ledger_open_positions={res.ledger_open_positions})"
            )
            if res.ledger_open_positions > 0:
                print(
                    "  hint: Run is not active; close remaining exchange positions manually or "
                    "restart with `--flatten-on-stop`.",
                    file=sys.stderr,
                )
        elif res.flattened:
            label = _style("Flattened & stopped:", f"{_ANSI_BOLD}{_ANSI_GREEN}")
            print(f"{label} {res.name} (via {res.stopped_via}, reason={res.reason})")
        else:
            label = _style("Stopped (flatten unconfirmed):", f"{_ANSI_BOLD}{_ANSI_YELLOW}")
            print(
                f"{label} {res.name} "
                f"(via {res.stopped_via}, ledger_open_positions={res.ledger_open_positions})"
            )
        if res.removed_unit_path is not None:
            print(f"  removed unit: {res.removed_unit_path}")
        print(f"  state_dir:    {res.state_dir} (preserved for `naughty report`)")
    return 1 if res.ledger_open_positions > 0 else 0


def _cmd_report(args: argparse.Namespace) -> int:
    limit = _validate_nonneg_int(args.limit, "--limit")
    duration_ns = (
        _parse_cli_duration_ns(args.duration, "--duration") if args.duration is not None else None
    )
    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name or a state_dir containing ledger.db.",
    )

    db_path = state_dir / LEDGER_FILENAME
    if not db_path.is_file():
        raise CliError(
            f"No ledger database found at {db_path}.",
            hint="Ensure the run was started with --state-dir, --name, or --service.",
            exit_code=1,
        )

    section: ReportSection = args.section
    data = build_run_report(
        state_dir,
        duration_spec=args.duration,
        duration_ns=duration_ns,
        export_csv_dir=args.export_csv,
        command_runner=_SERVICE_COMMAND_RUNNER,
    )
    if args.json:
        _print_json(report_to_json_payload(data, section=section, limit=limit))
        return 0
    if args.quiet:
        return 0
    print(format_run_report(data, section=section, limit=limit, stream=sys.stdout))
    return 0


def _parse_status_filter(raw_items: Sequence[str] | None) -> tuple[RunStatus, ...] | None:
    if not raw_items:
        return None
    valid = {s.value: s for s in RunStatus}
    chosen: list[RunStatus] = []
    for entry in raw_items:
        for tok in entry.split(","):
            key = tok.strip().lower()
            if not key:
                continue
            if key == "all":
                return None
            status = valid.get(key)
            if status is None:
                choices = ", ".join(sorted(valid))
                raise CliError(
                    f"Invalid --status value {tok!r} (expected one of: {choices}).",
                    hint=f"Pass one or more of {choices} (e.g. `--status running,stale`).",
                    exit_code=2,
                )
            if status not in chosen:
                chosen.append(status)
    return tuple(chosen) or None


def _parse_event_filter(raw_items: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_items:
        return None
    events = tuple(
        dict.fromkeys(ev for entry in raw_items for tok in entry.split(",") if (ev := tok.strip()))
    )
    return events or None


def _parse_logs_since(raw: str | None) -> tuple[int | None, str | None]:
    """Parse ``--since`` -> ``(events_since_ns, journalctl_since_arg)``."""
    if raw is None:
        return None, None
    text = raw.strip()
    if not text:
        raise CliError("--since cannot be empty.", exit_code=2)
    with contextlib.suppress(InvalidExprError):
        dur_ns = parse_wall_duration_ns(text)
        cutoff_ns = max(0, time.time_ns() - dur_ns)
        dt_utc = datetime.fromtimestamp(cutoff_ns / 1_000_000_000.0, tz=UTC)
        return cutoff_ns, dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    with contextlib.suppress(ValueError):
        dt = datetime.fromisoformat(text)
        dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        delta = dt_utc - datetime(1970, 1, 1, tzinfo=UTC)
        cutoff_ns = (
            delta.days * 86_400 + delta.seconds
        ) * 1_000_000_000 + delta.microseconds * 1_000
        return cutoff_ns, dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    return None, text


def _cmd_ps(args: argparse.Namespace) -> int:
    status_filter = _parse_status_filter(args.status)
    runs_dir: Path | None = None
    if args.runs_dir is not None:
        candidate = Path(args.runs_dir).expanduser()
        if candidate.exists() and not candidate.is_dir():
            raise CliError(
                f"--runs-dir path exists and is not a directory: {candidate}",
                exit_code=2,
            )
        runs_dir = candidate

    runs_root, entries = build_fleet_snapshot(
        runs_root=runs_dir,
        command_runner=_SERVICE_COMMAND_RUNNER,
        statuses=status_filter,
    )
    if args.json:
        _print_json(fleet_to_json_payload(runs_root, entries))
        return 0
    if args.quiet:
        return 0
    print(
        format_fleet_table(
            runs_root,
            entries,
            stream=sys.stdout,
            status_filter=status_filter,
        )
    )
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    lines = _validate_nonneg_int(args.lines, "--lines")
    event_filter = _parse_event_filter(args.event)
    since_ns, journal_since = _parse_logs_since(args.since)
    source_arg: LogSource = args.source

    state_dir = _resolve_run_dir_cli(
        args.target,
        hint="Pass a run name from `naughty ps` or a valid --state-dir path.",
    )
    inspection = inspect_run_status(state_dir, command_runner=_SERVICE_COMMAND_RUNNER)
    resolved_source, events_path, unit_name = resolve_log_source(inspection, source=source_arg)

    if resolved_source == "journal":
        if event_filter:
            raise CliError(
                "--event filtering is only supported for `events.jsonl` logs.",
                hint="Pass `--source events` to filter structured JSONL events.",
                exit_code=2,
            )
        if args.raw:
            raise CliError(
                "--raw is only supported for `events.jsonl` logs.",
                hint="Pass `--source events --raw` or omit `--raw` for `journalctl --user` output.",
                exit_code=2,
            )
        eff_unit = unit_name or unit_name_for_run(inspection.name)
        if args.follow:

            def _emit_journal(line: str) -> None:
                if not args.quiet:
                    print(line, flush=True)

            stream_journal_logs(
                eff_unit,
                lines=lines,
                follow=True,
                since=journal_since,
                output_json=bool(args.json),
                on_line=_emit_journal,
                command_runner=_SERVICE_COMMAND_RUNNER,
            )
            return 0

        res = stream_journal_logs(
            eff_unit,
            lines=lines,
            follow=False,
            since=journal_since,
            output_json=bool(args.json),
            command_runner=_SERVICE_COMMAND_RUNNER,
        )
        if args.json:
            entries: list[dict[str, Any]] = []
            for ln in res.stdout.splitlines():
                stripped = ln.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    entries.append({"raw": ln})
                else:
                    entries.append(
                        dict(parsed) if isinstance(parsed, Mapping) else {"value": parsed}
                    )
            _print_json(
                {
                    "name": inspection.name,
                    "status": inspection.status.value,
                    "state_dir": str(inspection.state_dir),
                    "source": "journal",
                    "unit_name": eff_unit,
                    "entries": entries,
                }
            )
            return 0
        if args.quiet:
            return 0
        if res.stdout:
            sys.stdout.write(res.stdout if res.stdout.endswith("\n") else f"{res.stdout}\n")
        else:
            print(_style(f"(no journal entries for {eff_unit})", _ANSI_DIM))
        return 0

    if args.since is not None and since_ns is None:
        raise CliError(
            f"Invalid --since value {args.since!r} for `events.jsonl` logs.",
            hint="Use a wall-clock duration like '30m', '24h', '7d' or an ISO-8601 timestamp.",
            exit_code=2,
        )
    if events_path is None or not events_path.is_file():
        raise CliError(
            f"Events log file not found: {events_path}",
            hint=(
                "Pass `--source journal` to inspect `journalctl --user` logs for a "
                "service-backed run."
            ),
            exit_code=1,
        )

    color = _use_color(sys.stdout)
    if args.follow:

        def _emit_event(raw: str, parsed: dict[str, Any] | None) -> None:
            if args.quiet:
                return
            if args.json:
                payload = parsed if parsed is not None else {"raw": raw}
                print(json.dumps(_sanitize_json_value(payload), allow_nan=False), flush=True)
            elif args.raw:
                print(raw, flush=True)
            else:
                print(format_event_line(raw, parsed, color=color), flush=True)

        follow_events_log(
            events_path,
            on_record=_emit_event,
            lines=lines,
            events=event_filter,
            since_ns=since_ns,
            stop_event=_LOGS_FOLLOW_STOP_EVENT,
        )
        return 0

    records, total_matched = read_events_log(
        events_path,
        lines=lines,
        events=event_filter,
        since_ns=since_ns,
    )
    if args.json:
        _print_json(
            {
                "name": inspection.name,
                "status": inspection.status.value,
                "state_dir": str(inspection.state_dir),
                "source": "events",
                "path": str(events_path),
                "total_matched": total_matched,
                "events": [
                    parsed if parsed is not None else {"raw": raw} for raw, parsed in records
                ],
            }
        )
        return 0
    if args.quiet:
        return 0
    if not records:
        print(_style(f"(no matching events in {events_path})", _ANSI_DIM))
        return 0
    for raw, parsed in records:
        print(raw if args.raw else format_event_line(raw, parsed, color=color))
    return 0


def _add_subparser(
    subparsers: _SubParsersAction,
    name: str,
    *,
    help_text: str,
    epilog: str,
    description: str | None = None,
    handler: _CommandHandler | None = None,
    with_target: bool = False,
    with_param: bool = True,
    aliases: Sequence[str] = (),
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        name,
        aliases=aliases,
        help=help_text,
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if with_target:
        parser.add_argument(
            "target",
            help="Strategy target: `path/to/strategy.py[:attr]` or `package.module[:attr]`.",
        )
        parser.add_argument("-t", "--timeframe", help="Bar timeframe (e.g. `1m`, `3m`, `1h`).")
        parser.add_argument("-s", "--symbol", help="Primary traded symbol (e.g. `BTC`).")
        parser.add_argument(
            "--symbols",
            action="append",
            help="Comma-separated or repeatable list of traded symbols.",
        )
        if with_param:
            parser.add_argument(
                "--param",
                action="append",
                metavar="KEY=VALUE",
                help="Override a `@nt.strategy` parameter (repeatable).",
            )
    if handler is not None:
        parser.add_argument("-q", "--quiet", action="store_true", help="Suppress human output.")
        parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
        parser.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show full Python tracebacks on errors (or set `NAUGHTY_DEBUG=1`).",
        )
        parser.set_defaults(handler=handler)
    return parser


def _add_backtest_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-d",
        "--data",
        help="Path to OHLCV `.parquet`/`.csv` file or directory of per-symbol files.",
    )
    parser.add_argument("--start", help="Backtest start ISO date/timestamp.")
    parser.add_argument("--end", help="Backtest end ISO date/timestamp.")
    parser.add_argument(
        "--duration",
        help="Wall-clock backtest window duration (e.g. `24h`, `7d`, `1d12h`).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Starting capital in quote currency (default: `100000.0`).",
    )
    parser.add_argument(
        "--venue",
        help=(
            "Venue preset (e.g. `HYPERLIQUID_PERP`, `HYPERLIQUID_HIP3`, `BINANCE_PERP`, `EQUITY`)."
        ),
    )


def _add_tearsheet_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tearsheet",
        metavar="PATH",
        help=(
            "Write a quant tearsheet to `PATH` (infers uPlot `.html`, `.md`, or `.txt` from "
            "extension; pass `-` to print to stdout)."
        ),
    )
    parser.add_argument(
        "--tearsheet-format",
        choices=("auto", "html", "markdown", "terminal"),
        default="auto",
        help=(
            "Tearsheet output format (default: `auto` from file extension, or `terminal` for `-`)."
        ),
    )
    parser.add_argument(
        "--theme",
        choices=("auto", "dark", "light"),
        default="auto",
        help="HTML tearsheet color theme (default: `auto` following system preference).",
    )


def _add_live_session_flags(
    parser: argparse.ArgumentParser,
    default_trader_id: str,
    *,
    with_capital: bool = False,
) -> None:
    if with_capital:
        parser.add_argument(
            "--capital",
            type=float,
            default=100_000.0,
            help="Sandbox starting capital (default: `100000.0`).",
        )
    parser.add_argument(
        "--venue",
        help=(
            "Live/paper venue override (e.g. `hyperliquid`, `binance`, `binance_spot`, "
            "`binance_coinm`, `okx`, `bybit`, `kraken`, `dydx`, `deribit`)."
        ),
    )
    parser.add_argument(
        "--name",
        help=(
            "Managed run slug (default: sanitized `<strategy>-<mode>`); implies default state dir."
        ),
    )
    parser.add_argument(
        "--state-dir",
        help=(
            "Directory for `ledger.db`, `run.json`, `state.json`, "
            "`strategy_state.json`, and `events.jsonl`."
        ),
    )
    parser.add_argument(
        "--service",
        action="store_true",
        help="Install, enable, and start a `systemd --user` unit (`naughty-<name>.service`).",
    )
    parser.add_argument(
        "--env-file",
        metavar="PATH",
        help="Optional `EnvironmentFile=` path for `--service` (recommended for live secrets).",
    )
    parser.add_argument(
        "--max-seconds", type=float, help="Optional session duration limit in seconds."
    )
    parser.add_argument(
        "--hydrate-warmup",
        action="store_true",
        help="Hydrate indicator warmup bars from attached adapters before start.",
    )
    parser.add_argument(
        "--warmup-minutes",
        type=int,
        default=90,
        help="Lookback minutes for warmup hydration (default: `90`).",
    )
    parser.add_argument(
        "--warmup-bars", type=int, help="Explicit warmup bar count override for hydration."
    )
    parser.add_argument(
        "--trader-id", help=f"Custom Nautilus TraderId (default: `{default_trader_id}`)."
    )
    parser.add_argument(
        "--universe-refresh-secs",
        type=float,
        metavar="SEC",
        help=(
            "Dynamic universe polling interval in seconds to hot-add new listings without "
            "restart (`0` disables; default: `300` for dynamic universes)."
        ),
    )
    parser.add_argument(
        "--no-settle-funding",
        action="store_true",
        help="Disable hourly perpetual funding ledger settlement.",
    )
    parser.add_argument(
        "--flatten-on-stop",
        action="store_true",
        help="Cancel open orders and submit reduce-only market closes on graceful shutdown.",
    )
    parser.add_argument(
        "--on-disconnect",
        choices=("restart", "flatten_and_halt"),
        default="restart",
        help=(
            "Action when stale-feed tripwire fires: `restart` (default) or "
            "`flatten_and_halt` (best-effort flatten + persist halted state)."
        ),
    )
    parser.add_argument(
        "--webhook",
        metavar="URL",
        help=(
            "Optional webhook URL for foreground runs (cannot be combined with `--service`; "
            "for fleet alerting use `naughty ops serve`)."
        ),
    )
    parser.add_argument(
        "--max-drawdown-pct",
        type=float,
        help="Hard max peak-to-trough drawdown circuit breaker in `(0, 1]` (e.g. `0.10` = 10%%).",
    )
    parser.add_argument(
        "--max-daily-loss-pct",
        type=float,
        help="Hard max UTC daily loss circuit breaker in `(0, 1]` (e.g. `0.05` = 5%%).",
    )
    parser.add_argument(
        "--max-daily-loss-usd",
        type=float,
        help="Hard max UTC daily dollar loss circuit breaker (`> 0`).",
    )
    parser.add_argument(
        "--max-order-notional-usd",
        type=float,
        help="Hard per-order fat-finger notional cap in USD (`> 0`).",
    )
    parser.add_argument(
        "--max-gross-leverage",
        type=float,
        help="Hard gross leverage cap (`gross_notional / equity`, `> 0`).",
    )
    parser.add_argument(
        "--max-consecutive-rejections",
        type=int,
        help="Trip risk circuit breaker after N consecutive order rejections (`>= 1`).",
    )
    parser.add_argument(
        "--risk-on-trip",
        choices=("flatten_and_halt", "halt"),
        default="flatten_and_halt",
        help="Action when a risk breaker trips (default: `flatten_and_halt`).",
    )
    parser.add_argument(
        "--stop-on-trip",
        action="store_true",
        help="Stop the node automatically after a risk circuit breaker trips.",
    )
    parser.add_argument(
        "--allocated-capital",
        type=float,
        help="Dedicated strategy capital budget in USD for shared-account equity isolation.",
    )
    parser.add_argument(
        "--isolate-positions",
        action="store_true",
        help="Restrict equity/gross valuation to this strategy's tradable instruments.",
    )
    parser.add_argument(
        "--watchdog-secs",
        type=float,
        default=float(DEFAULT_WATCHDOG_SECS),
        metavar="SEC",
        help=(
            f"Systemd `WatchdogSec=` timeout for `--service` units in seconds "
            f"(default: `{DEFAULT_WATCHDOG_SECS}`; `0` disables watchdog and uses `Type=simple`)."
        ),
    )
    parser.add_argument(
        "--stale-feed-timeout",
        default="auto",
        metavar="SPEC",
        help=(
            "Stale market-data liveness tripwire timeout (seconds or duration like `3m`, "
            "`auto` to scale from subscriptions/timeframe, or `off`/`0` to disable; "
            "default: `auto`)."
        ),
    )
    parser.add_argument(
        "--equity-snapshot-interval",
        default=f"{int(DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS)}s",
        metavar="SPEC",
        help=(
            "Minimum interval between bar-flush `equity_snapshots` rows in `ledger.db` "
            "(seconds or duration like `60s`/`5m`, or `0`/`off` for every bar; default: `60s`)."
        ),
    )
    parser.add_argument(
        "--events-max-mb",
        type=float,
        default=DEFAULT_EVENTS_MAX_BYTES / (1024 * 1024),
        metavar="MB",
        help="Rotate `events.jsonl` after this size in MiB (default: `10`; `0` disables rotation).",
    )
    parser.add_argument(
        "--events-backups",
        type=int,
        default=DEFAULT_EVENTS_BACKUP_COUNT,
        metavar="N",
        help=(
            "Rotated `events.jsonl.<N>` backups to retain "
            f"(default: `{DEFAULT_EVENTS_BACKUP_COUNT}`)."
        ),
    )


class _LazyVersionAction(argparse.Action):
    """Resolve ``nt.__version__`` only when ``-V``/``--version`` is passed."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",  # noqa: A002 - argparse.Action API
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del namespace, values, option_string
        sys.stdout.write(f"{parser.prog} {nt.__version__}\n")
        parser.exit()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="naughty",
        description="Declarative quantitative trading DSL CLI for NautilusTrader.",
        epilog=(
            "Examples:\n"
            "  `naughty init my-quant-project`\n"
            "  `naughty init --skill-only`\n"
            "  `naughty backtest strategies/ema_cross.py`\n"
            "  `naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21`\n"
            "  `naughty backtest strategies/ema_cross.py --validate`\n"
            "  `naughty sweep strategies/ema_cross.py --where 'fast < slow' --validate`\n"
            "  `naughty validate strategies/ema_cross.py --stress --walk-forward`\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --service`\n"
            "  `naughty ps`\n"
            "  `naughty logs ema-cross-paper -f`\n"
            "  `naughty report ema-cross-paper --duration 24h`\n"
            "  `naughty stop ema-cross-paper --clean`\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action=_LazyVersionAction)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show full Python tracebacks on errors (or set `NAUGHTY_DEBUG=1`).",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    init_p = _add_subparser(
        subparsers,
        "init",
        help_text="Scaffold a `uv`-managed naughty project with agent skill and starter strategy.",
        description=(
            "Create a ready-to-run `uv` project with `AGENTS.md`, `.agents/skills/naughty/`, "
            "`README.md`, and a classical EMA crossover starter in `strategies/ema_cross.py`."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty init my-bot`\n"
            "  `naughty init`                 # prompts for folder name in interactive terminals\n"
            "  `naughty init . --force`       # initialize inside the current directory\n"
            "  `naughty init --skill-only`    # refresh `.agents/skills/naughty/` in place\n"
        ),
        handler=_cmd_init,
    )
    init_p.add_argument(
        "folder", nargs="?", help="Target folder to create (prompts interactively when omitted)."
    )
    init_p.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Allow initializing into a non-empty directory and overwriting template files.",
    )
    init_p.add_argument(
        "--skill-only",
        action="store_true",
        help="Only copy/refresh `.agents/skills/naughty/` into the target folder (default: `.`).",
    )
    init_p.add_argument(
        "--no-input",
        action="store_true",
        help="Disable interactive prompts (fail fast if folder is omitted).",
    )

    bt_p = _add_subparser(
        subparsers,
        "backtest",
        help_text="Run a historical backtest on a naughty strategy file or module.",
        description="Load a naughty strategy target and execute a deterministic Nautilus backtest.",
        epilog=(
            "Examples:\n"
            "  `naughty backtest strategies/ema_cross.py`\n"
            "  `naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21`\n"
            "  `naughty backtest strategies/ema_cross.py --data data/btc_1h.parquet --symbol BTC`\n"
            "  `naughty backtest strategies/ema_cross.py --duration 7d --validate`\n"
            "  `naughty backtest strategies/ema_cross.py --diagnose --json`\n"
        ),
        handler=_cmd_backtest,
        with_target=True,
    )
    _add_backtest_common_flags(bt_p)
    _add_tearsheet_flags(bt_p)
    bt_p.add_argument(
        "--chart",
        action="store_true",
        help="Print a terminal Braille equity/drawdown chart and full quant tearsheet to stdout.",
    )
    bt_p.add_argument(
        "--diagnose", action="store_true", help="Print detailed execution and OMS diagnostics."
    )
    bt_p.add_argument(
        "--validate",
        action="store_true",
        help="Run Layer-1 statistical validation (PSR, DSR, Bootstrap, Trade MC, Stability).",
    )
    bt_p.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Trial count for DSR adjustment with `--validate` (default: `1`).",
    )
    bt_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for `--validate` bootstrap/Monte Carlo checks (default: `42`).",
    )

    sweep_p = _add_subparser(
        subparsers,
        "sweep",
        help_text="Run a parallel parameter-grid sweep on a `@nt.strategy` template.",
        description=(
            "Expand a `@nt.strategy` template's parameter grid, execute parallel backtests via "
            "`nt.sweep(...)`, rank results, and optionally run sweep-level DSR/PBO/Plateau checks."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty sweep strategies/ema_cross.py`\n"
            "  `naughty sweep strategies/ema_cross.py --where 'fast < slow' --sort-by sharpe`\n"
            "  `naughty sweep strategies/ema_cross.py --validate --export sweep.csv`\n"
            "  `naughty sweep strategies/ema_cross.py:ema_cross --tearsheet best.html --json`\n"
        ),
        handler=_cmd_sweep,
        with_target=True,
        with_param=False,
    )
    _add_backtest_common_flags(sweep_p)
    sweep_p.add_argument(
        "--where",
        metavar="EXPR",
        help="Safe boolean filter expression over parameter names (e.g. `'fast < slow'`).",
    )
    sweep_p.add_argument(
        "--max-workers",
        type=int,
        help="Maximum parallel worker processes (default: automatic).",
    )
    sweep_p.add_argument(
        "--sort-by",
        default="sharpe",
        help="Metric column to rank sweep combinations by (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--ascending",
        action="store_true",
        help="Sort ascending instead of maximizing `--sort-by`.",
    )
    sweep_p.add_argument(
        "--top",
        type=int,
        default=20,
        help="Maximum ranked rows to print (default: `20`; `0` = all).",
    )
    sweep_p.add_argument(
        "--export",
        metavar="PATH",
        help="Export full ranked sweep table to `.csv` or `.parquet`.",
    )
    sweep_p.add_argument(
        "--export-returns",
        metavar="PATH",
        help=(
            "Opt-in export of timestamped net returns and provenance metadata for every "
            "candidate (including losers) to `.parquet` or `.csv`."
        ),
    )
    sweep_p.add_argument(
        "--include-ledger",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Include prior exported return ledger(s) (`.parquet`/`.csv`, repeatable) when "
            "scoring `--validate` or writing `--export-returns`."
        ),
    )
    sweep_p.add_argument(
        "--validate",
        action="store_true",
        help=(
            "Run sweep-level overfitting checks "
            "(`grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()`)."
        ),
    )
    sweep_p.add_argument(
        "--rademacher-metric",
        choices=("sharpe", "mean_return"),
        default="sharpe",
        help="Rademacher complexity metric with `--validate` (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--rademacher-draws",
        type=int,
        default=10_000,
        help=(
            "Monte Carlo sign draws for Rademacher complexity with `--validate` (default: `10000`)."
        ),
    )
    sweep_p.add_argument(
        "--pbo-partitions",
        type=int,
        default=16,
        help="Even partition count >= 4 for CSCV/PBO with `--validate` (default: `16`).",
    )
    sweep_p.add_argument(
        "--pbo-metric",
        choices=("sharpe", "total_return"),
        default="sharpe",
        help="CSCV/PBO scoring metric with `--validate` (default: `sharpe`).",
    )
    sweep_p.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level in `(0, 1)` for DSR with `--validate` (default: `0.95`).",
    )
    sweep_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CSCV/PBO combination sampling (default: `42`).",
    )
    _add_tearsheet_flags(sweep_p)

    val_p = _add_subparser(
        subparsers,
        "validate",
        help_text="Run Layer-1 & Layer-2 statistical validation (PSR/DSR/MCPT/WFA/Stress).",
        description=(
            "Run statistical validation from `naughty.validation` on a strategy or `@nt.strategy` "
            "template. Defaults to the Layer-1 bundle (`PSR`, `DSR`, `Bootstrap`, `Trade MC`, "
            "`Stability`) when no Layer-2 flag (`--mcpt`, `--walk-forward`, `--stress`) is given."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty validate strategies/ema_cross.py`\n"
            "  `naughty validate strategies/ema_cross.py --n-trials 20 --json`\n"
            "  `naughty validate strategies/ema_cross.py --mcpt --n-perms 100`\n"
            "  `naughty validate strategies/ema_cross.py:ema_cross --walk-forward --n-splits 5`\n"
            "  `naughty validate strategies/ema_cross.py --stress --multipliers 1,1.5,2,3`\n"
            "  `naughty validate strategies/ema_cross.py --all --n-perms 50`\n"
        ),
        handler=_cmd_validate,
        with_target=True,
    )
    _add_backtest_common_flags(val_p)
    val_p.add_argument(
        "--template",
        action="store_true",
        help="Target the module's `@nt.strategy` template for grid-optimizing MCPT / WFA.",
    )
    val_p.add_argument(
        "--report",
        action="store_true",
        help=(
            "Run Layer-1 bundle (PSR, DSR, Bootstrap, Trade MC, Stability); "
            "default if no Layer-2 flag."
        ),
    )
    val_p.add_argument(
        "--mcpt",
        action="store_true",
        help="Run Timothy Masters' Monte Carlo Permutation Test (`nt.mcpt`).",
    )
    val_p.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run rolling or anchored Walk-Forward Analysis (`nt.walk_forward`).",
    )
    val_p.add_argument(
        "--stress",
        action="store_true",
        help="Run fee & slippage multiplier stress test (`nt.stress_test`).",
    )
    val_p.add_argument(
        "--all",
        action="store_true",
        help="Run Layer-1 report plus MCPT, Walk-Forward, and Cost Stress.",
    )
    val_p.add_argument(
        "--metric",
        default="sharpe",
        help="Objective metric for MCPT, Walk-Forward, and Stress (default: `sharpe`).",
    )
    val_p.add_argument(
        "--where",
        metavar="EXPR",
        help="Safe boolean filter expression for `@nt.strategy` grids in MCPT / WFA.",
    )
    val_p.add_argument(
        "--max-workers",
        type=int,
        help="Maximum parallel workers for MCPT / Walk-Forward (default: automatic).",
    )
    val_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Bootstrap, Trade MC, and MCPT (default: `42`).",
    )
    val_p.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level in `(0, 1)` for PSR, DSR, and Bootstrap (default: `0.95`).",
    )
    val_p.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Trial count for DSR multiple-testing adjustment (default: `1`).",
    )
    val_p.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Number of block bootstrap resamples (default: `1000`).",
    )
    val_p.add_argument(
        "--n-sims",
        type=int,
        default=1000,
        help="Number of trade-order Monte Carlo shuffles (default: `1000`).",
    )
    val_p.add_argument(
        "--n-blocks",
        type=int,
        default=6,
        help="Number of sub-period LOBO stability blocks (default: `6`).",
    )
    val_p.add_argument(
        "--benchmark-sharpe",
        type=float,
        default=0.0,
        help="Annualized benchmark Sharpe ratio for PSR (default: `0.0`).",
    )
    val_p.add_argument(
        "--n-perms",
        type=int,
        default=200,
        help="Number of bar permutations for `--mcpt` (default: `200`).",
    )
    val_p.add_argument(
        "--oos-start",
        help="Optional ISO date/timestamp splitting in-sample vs permuted OOS bars for `--mcpt`.",
    )
    val_p.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Leading unpermuted bars for `--mcpt` (default: `0`).",
    )
    val_p.add_argument(
        "--no-permute-volume",
        action="store_true",
        help="Keep bar volume unpermuted during `--mcpt`.",
    )
    val_p.add_argument(
        "--permute-aux",
        action="store_true",
        help="Also permute auxiliary streams during `--mcpt`.",
    )
    val_p.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of chronological folds for `--walk-forward` (default: `5`).",
    )
    val_p.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="In-sample training fraction in `(0, 1)` for `--walk-forward` (default: `0.7`).",
    )
    val_p.add_argument(
        "--anchored",
        action="store_true",
        help="Use expanding anchored training windows instead of rolling for `--walk-forward`.",
    )
    val_p.add_argument(
        "--embargo-bars",
        type=int,
        default=0,
        help="Embargo gap bars between train and test folds for `--walk-forward` (default: `0`).",
    )
    val_p.add_argument(
        "--warmup-bars",
        type=int,
        default=0,
        help="Indicator warmup bars prepended before each OOS test fold (default: `0`).",
    )
    val_p.add_argument(
        "--multipliers",
        default="1.0,1.5,2.0,3.0",
        help="Comma-separated cost multipliers for `--stress` (default: `1.0,1.5,2.0,3.0`).",
    )

    run_p = _add_subparser(
        subparsers,
        "run",
        help_text="Run a strategy in `dry`, `paper`, `signal-feed`, or `live` mode.",
        description=(
            "Validate or run a naughty strategy:\n"
            "  `dry`         - static inspect + compile check (zero network, zero orders)\n"
            "  `paper`       - live exchange feeds (`--venue`) + Nautilus Sandbox execution\n"
            "  `signal-feed` - paper session broadcasting desired positions to `trade-gw` over WS\n"
            "  `live`        - real exchange execution "
            "(requires venue credentials + `--confirm-live`)"
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run dry strategies/ema_cross.py --verify-parity`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
            "  `naughty run paper strategies/ema_cross.py --venue binance --symbol BTCUSDT`\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765`\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live`\n"
        ),
    )
    run_p.set_defaults(help_parser=run_p)
    run_sub = run_p.add_subparsers(dest="mode", metavar="{dry,paper,signal-feed,live}")

    dry_p = _add_subparser(
        run_sub,
        "dry",
        help_text="Static inspect + compile validation (zero network, zero orders).",
        epilog=(
            "Examples:\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run dry strategies/ema_cross.py --verify-parity --json`\n"
        ),
        handler=_cmd_run_dry,
        with_target=True,
    )
    dry_p.add_argument("-d", "--data", help="Data path used with `--verify-parity`.")
    dry_p.add_argument(
        "--verify-parity",
        action="store_true",
        help="Run 3-way batch/hydrated/checkpoint parity check.",
    )

    paper_p = _add_subparser(
        run_sub,
        "paper",
        help_text="Paper trade against live exchange feeds + Nautilus Sandbox.",
        epilog=(
            "Examples:\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
            "  `naughty run paper strategies/ema_cross.py --venue binance --symbol BTCUSDT`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC --state-dir state/paper`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    _add_live_session_flags(paper_p, "NAUGHTY-PAPER", with_capital=True)

    sf_p = _add_subparser(
        run_sub,
        "signal-feed",
        help_text="Broadcast paper desired positions to `trade-gw` over a local WebSocket.",
        description=(
            "Run a paper session against live exchange feeds + Nautilus Sandbox while "
            "broadcasting `desired_position` intents to `trade-gw`. "
            "Set `NAUGHTY_SIGNAL_AUTH_TOKEN` (or `--env-file` with `--service`) for bearer auth."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765`\n"
            "  `naughty run signal-feed strategies/ema_cross.py --symbol BTC "
            "--port 8765 --service`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    sf_p.add_argument(
        "--host", default="127.0.0.1", help="WebSocket bind host (default: `127.0.0.1`)."
    )
    sf_p.add_argument(
        "--port", type=int, default=8765, help="WebSocket bind port (default: `8765`)."
    )
    sf_p.add_argument(
        "--account", help="Optional target account name (default: routed by `trade-gw`)."
    )
    sf_p.add_argument(
        "--advertise-url",
        help="Optional `ws://` or `wss://` URL embedded in the `trade-gw` import token.",
    )
    sf_p.add_argument(
        "--exec-style",
        choices=("market", "passive_join", "chase_limit"),
        default="market",
        help="Execution style hint embedded in the import token (default: `market`).",
    )
    sf_p.add_argument(
        "--disconnect-flatten-after-ms",
        type=int,
        default=30_000,
        help="`trade-gw` disconnect-flatten safety timeout in ms (default: `30000`).",
    )
    sf_p.add_argument(
        "--max-notional-usd",
        type=float,
        help="Optional per-symbol max notional USD cap included in target intents.",
    )
    sf_p.add_argument(
        "--symbol-map",
        action="append",
        metavar="SRC=DST",
        help="Map strategy symbol `SRC` to wire symbol `DST` (repeatable).",
    )
    sf_p.add_argument(
        "--no-announce",
        action="store_true",
        help="Suppress printing the `naughty-import:v1` token on start.",
    )
    _add_live_session_flags(sf_p, "NAUGHTY-SIGNAL", with_capital=True)

    live_p = _add_subparser(
        run_sub,
        "live",
        help_text="Trade live with real capital (requires venue credentials + `--confirm-live`).",
        epilog=(
            "Examples:\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live`\n"
            "  `naughty run live strategies/ema_cross.py --venue binance --symbol BTCUSDT "
            "--confirm-live`\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC --state-dir state/live "
            "--confirm-live`\n"
        ),
        handler=_cmd_run_session,
        with_target=True,
    )
    _add_live_session_flags(live_p, "NAUGHTY-LIVE")
    live_p.add_argument("--account-address", help="Optional Hyperliquid account address.")
    live_p.add_argument("--vault-address", help="Optional Hyperliquid vault address.")
    live_p.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation to route real orders.",
    )

    ps_p = _add_subparser(
        subparsers,
        "ps",
        aliases=("list",),
        help_text="List managed runs under the runs root (surfacing RUNNING and STALE runs).",
        description=(
            "Inspect all run directories under `default_runs_root()` (or `--runs-dir`) via "
            "`inspect_run_status`, surfacing active `RUNNING` and crashed `STALE` runs first."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty ps`\n"
            "  `naughty list`\n"
            "  `naughty ps --status running,stale`\n"
            "  `naughty ps --runs-dir /path/to/runs --json`\n"
        ),
        handler=_cmd_ps,
    )
    ps_p.add_argument(
        "--status",
        action="append",
        metavar="STATUS",
        help=(
            "Filter by status (`running`, `stale`, `stopped`, `unknown`, or `all`; "
            "comma-separated or repeatable)."
        ),
    )
    ps_p.add_argument(
        "--runs-dir",
        metavar="DIR",
        help="Override runs root directory (default: `NAUGHTY_RUNS_DIR` or XDG data runs dir).",
    )

    logs_p = _add_subparser(
        subparsers,
        "logs",
        help_text="Inspect or tail `events.jsonl` or `journalctl --user` logs for a run.",
        description=(
            "Read or follow structured `<state_dir>/events.jsonl` logs or systemd user journal "
            "(`journalctl --user -u naughty-<name>.service`) for a managed run."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty logs ema-cross-paper`\n"
            "  `naughty logs ema-cross-paper -n 100 -f`\n"
            "  `naughty logs ema-cross-paper --event poll_warning --since 1h`\n"
            "  `naughty logs ema-cross-paper --source journal -f`\n"
            "  `naughty logs /path/to/state_dir --raw --lines 0`\n"
        ),
        handler=_cmd_logs,
    )
    logs_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    logs_p.add_argument(
        "-n",
        "--lines",
        type=int,
        default=50,
        help="Number of trailing log lines to display (default: `50`; `0` = all).",
    )
    logs_p.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Follow new log lines continuously until interrupted.",
    )
    logs_p.add_argument(
        "--source",
        choices=("auto", "events", "journal"),
        default="auto",
        help=(
            "Log source: `auto` (prefer non-empty `events.jsonl`, else systemd journal), "
            "`events`, or `journal` (default: `auto`)."
        ),
    )
    logs_p.add_argument(
        "--event",
        action="append",
        metavar="NAME",
        help="Filter `events.jsonl` records by event name (comma-separated or repeatable).",
    )
    logs_p.add_argument(
        "--since",
        help="Show logs since duration (e.g. `30m`, `24h`, `7d`) or ISO-8601 timestamp.",
    )
    logs_p.add_argument(
        "--raw",
        action="store_true",
        help="Print raw JSONL lines from `events.jsonl` without formatting.",
    )

    stop_p = _add_subparser(
        subparsers,
        "stop",
        help_text="Stop a running `systemd` service or PID-backed paper/live run.",
        description=(
            "Stop a managed run by name or `state_dir` path. Stops the `systemd --user` unit when "
            "service-backed, or sends `SIGTERM` to the locked PID."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty stop ema-cross-paper`\n"
            "  `naughty stop ema-cross-paper --clean`\n"
            "  `naughty stop /path/to/state_dir --timeout 10 --force`\n"
        ),
        handler=_cmd_stop,
    )
    stop_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    stop_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for graceful `SIGTERM` shutdown (default: `15.0`).",
    )
    stop_p.add_argument(
        "--force",
        action="store_true",
        help="Send `SIGKILL` if the process does not exit within `--timeout`.",
    )
    stop_p.add_argument(
        "--clean",
        "--remove-service",
        dest="clean",
        action="store_true",
        help="Disable and delete the systemd `.service` unit while preserving `state_dir` data.",
    )
    stop_p.add_argument(
        "--flatten",
        action="store_true",
        help="Request emergency flatten (cancel open orders + reduce-only closes) before stopping.",
    )

    halt_p = _add_subparser(
        subparsers,
        "halt",
        help_text="Put a running session into reduce-only halt mode (keeps stops/exits active).",
        epilog="Examples:\n  `naughty halt ema-cross-live --reason manual_pause`\n",
        handler=_cmd_halt,
    )
    halt_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    halt_p.add_argument(
        "--reason",
        default="cli_halt",
        help="Audit reason recorded in `.halt_request` and `events.jsonl`.",
    )

    resume_p = _add_subparser(
        subparsers,
        "resume",
        help_text="Clear halt state on a managed session so new entries may resume.",
        epilog="Examples:\n  `naughty resume ema-cross-live`\n",
        handler=_cmd_resume,
    )
    resume_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    resume_p.add_argument(
        "--reason",
        default="cli_resume",
        help="Audit reason recorded in `.resume_request` and `events.jsonl`.",
    )

    ops_p = _add_subparser(
        subparsers,
        "ops",
        help_text="Fleet operations HTTP daemon, LLM ledger schema, and read-only SQL queries.",
        epilog=(
            "Examples:\n"
            "  `naughty ops serve --port 8790`\n"
            "  `naughty ops schema`\n"
            '  `naughty ops sql ema-cross-live "SELECT * FROM v_execution_tca"`\n'
        ),
    )
    ops_p.set_defaults(help_parser=ops_p)
    ops_sub = ops_p.add_subparsers(dest="ops_cmd", metavar="{serve,schema,sql}")

    ops_serve_p = _add_subparser(
        ops_sub,
        "serve",
        help_text="Run the fleet operations HTTP server, Prometheus `/metrics`, and alert watcher.",
        epilog="Examples:\n  `naughty ops serve --host 127.0.0.1 --port 8790 --allow-control`\n",
        handler=_cmd_ops_serve,
    )
    ops_serve_p.add_argument(
        "--host",
        default=DEFAULT_OPS_HOST,
        help=f"Bind host (default: `{DEFAULT_OPS_HOST}`).",
    )
    ops_serve_p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_OPS_PORT,
        help=f"Bind port (default: `{DEFAULT_OPS_PORT}`).",
    )
    ops_serve_p.add_argument(
        "--runs-dir",
        metavar="DIR",
        help="Override runs root directory (default: `NAUGHTY_RUNS_DIR` or XDG data runs dir).",
    )
    ops_serve_p.add_argument(
        "--allow-control",
        action="store_true",
        help="Enable `/halt`, `/resume`, `/flatten` routes (requires `NAUGHTY_OPS_CONTROL_TOKEN`).",
    )
    ops_serve_p.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_OPS_POLL_SECS,
        help=f"Background watcher poll interval in seconds (default: `{DEFAULT_OPS_POLL_SECS}`).",
    )

    _add_subparser(
        ops_sub,
        "schema",
        help_text="Print the LLM-ready SQLite ledger schema & TCA/PnL views prompt.",
        epilog="Examples:\n  `naughty ops schema`\n",
        handler=_cmd_ops_schema,
    )

    ops_sql_p = _add_subparser(
        ops_sub,
        "sql",
        help_text="Execute a C-sandboxed read-only SQL query against a run's `ledger.db`.",
        epilog='Examples:\n  `naughty ops sql ema-cross-live "SELECT * FROM v_daily_pnl"`\n',
        handler=_cmd_ops_sql,
    )
    ops_sql_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    ops_sql_p.add_argument("sql", help="Single read-only SQL SELECT/PRAGMA statement.")
    ops_sql_p.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_SQL_MAX_ROWS,
        help=f"Maximum rows to return (default: `{DEFAULT_SQL_MAX_ROWS}`).",
    )
    ops_sql_p.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_SQL_TIMEOUT_MS,
        help=f"Query deadline in milliseconds (default: `{DEFAULT_SQL_TIMEOUT_MS}`).",
    )

    flatten_p = _add_subparser(
        subparsers,
        "flatten",
        help_text="Emergency flatten a running session (cancel open orders + reduce-only closes).",
        description=(
            "Write a flatten request and stop a running managed session so "
            "`NaughtyStrategy.on_stop()` cancels all open orders and submits `reduce_only` "
            "market closes before disconnecting."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty flatten ema-cross-live`\n"
            "  `naughty flatten /path/to/state_dir --timeout 20`\n"
            "  `naughty flatten ema-cross-live --clean --json`\n"
        ),
        handler=_cmd_flatten,
    )
    flatten_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    flatten_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for graceful flatten + shutdown (default: `15.0`).",
    )
    flatten_p.add_argument(
        "--force",
        action="store_true",
        help="Send `SIGKILL` if the process does not exit within `--timeout`.",
    )
    flatten_p.add_argument(
        "--clean",
        "--remove-service",
        dest="clean",
        action="store_true",
        help="Disable and delete the systemd `.service` unit while preserving `state_dir` data.",
    )
    flatten_p.add_argument(
        "--reason",
        default="cli_flatten",
        help="Audit reason recorded in `.flatten_request` and `events.jsonl`.",
    )

    report_p = _add_subparser(
        subparsers,
        "report",
        help_text="Display live/stopped PnL summary, open positions, and closed trades.",
        description=(
            "Read a run's SQLite WAL ledger (`<state_dir>/ledger.db`) concurrently without "
            "blocking live execution and render summary, positions, and closed trades tables."
        ),
        epilog=(
            "Examples:\n"
            "  `naughty report ema-cross-paper`\n"
            "  `naughty report ema-cross-paper --duration 24h`\n"
            "  `naughty report /path/to/state_dir --section trades --limit 50`\n"
            "  `naughty report ema-cross-paper --export-csv ./out_csv --json`\n"
        ),
        handler=_cmd_report,
    )
    report_p.add_argument("target", help="Run name (under runs root) or `state_dir` path.")
    report_p.add_argument(
        "--duration",
        help="Trailing wall-clock duration window (e.g. `1h`, `24h`, `7d`, `1d12h`).",
    )
    report_p.add_argument(
        "--section",
        choices=("all", "summary", "positions", "trades"),
        default="all",
        help="Output section to render (default: `all`).",
    )
    report_p.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum closed trades to display (default: `20`; `0` = all).",
    )
    report_p.add_argument(
        "--export-csv",
        metavar="DIR",
        help=(
            "Export `summary.csv`, `positions.csv`, `trades.csv`, `fills.csv`, "
            "and `equity.csv` to `DIR`."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``naughty`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    debug_enabled = bool(getattr(args, "debug", False) or os.environ.get("NAUGHTY_DEBUG"))
    if (handler := getattr(args, "handler", None)) is None:
        getattr(args, "help_parser", parser).print_help()
        return 0
    try:
        return int(handler(args))
    except (CliError, ServiceError) as exc:
        if debug_enabled and exc.__cause__ is not None:
            traceback.print_exception(exc.__cause__)
        _print_error(str(exc), hint=exc.hint)
        return exc.exit_code if isinstance(exc, CliError) else 1
    except (NaughtyError, ValueError, RuntimeError) as exc:
        if debug_enabled:
            traceback.print_exception(exc)
        _print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print(_style("\nInterrupted.", _ANSI_DIM, stream=sys.stderr), file=sys.stderr)
        return 130


__all__ = ["CliError", "LoadedTarget", "main"]
