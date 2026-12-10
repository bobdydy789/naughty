"""Command-line interface for ``naughty`` (init, backtest, run, stop, report)."""

import argparse
import contextlib
import os
import re
import sys
from dataclasses import dataclass
lazy import hashlib
lazy import importlib
lazy import importlib.resources
lazy import importlib.util
lazy import inspect
lazy import json
lazy import math
lazy import shlex
lazy import signal
lazy import threading
lazy import traceback
lazy from collections.abc import Callable, Generator, Mapping, Sequence
lazy from dataclasses import asdict
lazy from importlib.resources.abc import Traversable
lazy from pathlib import Path
lazy from types import ModuleType
lazy from typing import Any, Final, TextIO

lazy from nautilus_trader.execution import FeeModel

lazy import naughty as nt
lazy from naughty.adapters.hyperliquid import resolve_hl_instrument_id
lazy from naughty.expr import InvalidExprError, NaughtyError, parse_wall_duration_ns
lazy from naughty.live.ledger import LEDGER_FILENAME
lazy from naughty.live.report import (
    ReportSection,
    build_run_report,
    format_run_report,
    report_to_json_payload,
)
lazy from naughty.live.service import (
    CommandRunner,
    ServiceError,
    build_service_exec_start,
    default_run_name,
    default_runs_root,
    install_and_start_service,
    resolve_run_dir,
    sanitize_run_name,
    stop_run,
)
lazy from naughty.runner.data import _DATA_FILE_SUFFIXES
lazy from naughty.strategy import Strategy, StrategyTemplate

type _SubParsersAction = argparse._SubParsersAction[argparse.ArgumentParser]
type _CommandHandler = Callable[[argparse.Namespace], int]
type _Strategy = Strategy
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


def _load_strategy_target(target: str, params: Mapping[str, Any]) -> LoadedTarget:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)
    raw_syms = getattr(module, "SYMBOLS", None)
    default_syms = (
        tuple(raw_syms)
        if isinstance(raw_syms, list | tuple) and all(isinstance(s, str) for s in raw_syms)
        else None
    )
    raw_loader = getattr(module, "load_data", None)
    return LoadedTarget(
        strategy=strat,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=_str_attr(module, "TIMEFRAME"),
        default_symbol=_str_attr(module, "SYMBOL"),
        default_symbols=default_syms,
        default_data=getattr(module, "DATA", None),
        load_data_fn=raw_loader if callable(raw_loader) else None,
        fee_model=_discover_fee_model(module, strat, params),
    )


def _load_command_target(
    args: argparse.Namespace,
    *,
    fallback_timeframe: str,
) -> tuple[LoadedTarget, str, str | None, tuple[str, ...] | None]:
    loaded = _load_strategy_target(args.target, _parse_params(args.param))
    timeframe: str = args.timeframe or loaded.default_timeframe or fallback_timeframe
    symbols = _parse_symbols_arg(args.symbols)
    symbol: str | None = args.symbol
    if symbol is None and symbols is None:
        symbol = loaded.default_symbol
        symbols = loaded.default_symbols
    return loaded, timeframe, symbol, symbols


def _resolve_cli_data(raw_data: str | None, loaded: LoadedTarget) -> Any:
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

    if loaded.strategy.adapters:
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


def _cmd_backtest(args: argparse.Namespace) -> int:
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
    tearsheet_path: Path | None = None
    tearsheet_stdout: str | None = None
    if args.tearsheet:
        if args.tearsheet == "-":
            tearsheet_stdout = res.tearsheet(
                None,
                format=args.tearsheet_format,
                theme=args.theme,
            )
        else:
            tearsheet_path = res.tearsheet(
                args.tearsheet,
                format=args.tearsheet_format,
                theme=args.theme,
            )

    if args.json:
        _print_json(
            {
                "strategy": res.strategy_name,
                "timeframe": res.timeframe,
                "initial_capital": res.initial_capital,
                "final_equity": res.final_equity,
                "metrics": dict(res.metrics),
                "diagnostics": res.diagnose(),
                "tearsheet": str(tearsheet_path) if tearsheet_path is not None else None,
            }
        )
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
        if tearsheet_path is not None:
            print(f"Tearsheet written to {tearsheet_path}")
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
                    "Live mode places real orders with real capital. Set HL_PRIVATE_KEY in your "
                    "environment and pass `--confirm-live`, or use `naughty run paper` for "
                    "simulated execution."
                ),
                exit_code=2,
            )
    else:
        capital = _validate_positive_float(args.capital, "--capital")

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
    loaded, timeframe, symbol, symbols = _load_command_target(args, fallback_timeframe="1m")

    if args.env_file is not None and not args.service:
        raise CliError(
            "--env-file can only be used together with --service.",
            hint="Pass --service to install a systemd user unit with EnvironmentFile=.",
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
        exec_start = build_service_exec_start(
            mode=args.mode,
            target=service_target,
            state_dir=resolved_state_dir,
            name=run_name,
            timeframe=timeframe,
            symbol=symbol,
            symbols=symbols,
            params=args.param,
            capital=capital if not is_live else None,
            max_seconds=max_seconds,
            hydrate_warmup=bool(args.hydrate_warmup),
            warmup_minutes=warmup_minutes if args.warmup_minutes != 90 else None,
            warmup_bars=warmup_bars,
            trader_id=args.trader_id,
            no_settle_funding=bool(args.no_settle_funding),
            account_address=getattr(args, "account_address", None),
            vault_address=getattr(args, "vault_address", None),
            confirm_live=bool(getattr(args, "confirm_live", False)),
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
                    f"{note} Live credentials (HL_PRIVATE_KEY) are never written inline in "
                    f"{install_res.unit_name}. Pass --env-file <path> or import them into your "
                    "systemd user environment.",
                    file=sys.stderr,
                )
            print(f"  report:    naughty report {install_res.name}")
            print(f"  stop:      naughty stop {install_res.name}")
        return 0

    common_kwargs: dict[str, Any] = {
        "timeframe": timeframe,
        "symbol": symbol,
        "symbols": symbols,
        "settle_funding": not bool(args.no_settle_funding),
        "state_dir": resolved_state_dir,
        "max_seconds": max_seconds,
        "hydrate_warmup": bool(args.hydrate_warmup),
        "warmup_minutes": warmup_minutes,
        "warmup_bars": warmup_bars,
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
    print(f"{label} {res.name} (via {res.stopped_via})")
    if res.removed_unit_path is not None:
        print(f"  removed unit: {res.removed_unit_path}")
    print(f"  state_dir:    {res.state_dir} (preserved for `naughty report`)")
    return 0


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


def _add_subparser(
    subparsers: _SubParsersAction,
    name: str,
    *,
    help_text: str,
    epilog: str,
    description: str | None = None,
    handler: _CommandHandler | None = None,
    with_target: bool = False,
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        name,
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
        "--no-settle-funding",
        action="store_true",
        help="Disable hourly perpetual funding ledger settlement.",
    )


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
            "  `naughty backtest strategies/ema_cross.py --duration 7d`\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --service`\n"
            "  `naughty report ema-cross-paper --duration 24h`\n"
            "  `naughty stop ema-cross-paper --clean`\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {nt.__version__}")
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
            "  `naughty backtest strategies/ema_cross.py --duration 7d`\n"
            "  `naughty backtest strategies/ema_cross.py --diagnose --json`\n"
        ),
        handler=_cmd_backtest,
        with_target=True,
    )
    bt_p.add_argument(
        "-d",
        "--data",
        help="Path to OHLCV `.parquet`/`.csv` file or directory of per-symbol files.",
    )
    bt_p.add_argument("--start", help="Backtest start ISO date/timestamp.")
    bt_p.add_argument("--end", help="Backtest end ISO date/timestamp.")
    bt_p.add_argument(
        "--duration",
        help="Wall-clock backtest window duration (e.g. `24h`, `7d`, `1d12h`).",
    )
    bt_p.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Starting capital in quote currency (default: `100000.0`).",
    )
    bt_p.add_argument(
        "--venue",
        help=(
            "Venue preset (e.g. `HYPERLIQUID_PERP`, `HYPERLIQUID_HIP3`, `BINANCE_PERP`, `EQUITY`)."
        ),
    )
    bt_p.add_argument(
        "--tearsheet",
        metavar="PATH",
        help=(
            "Write a quant tearsheet to `PATH` (infers uPlot `.html`, `.md`, or `.txt` from "
            "extension; pass `-` to print to stdout)."
        ),
    )
    bt_p.add_argument(
        "--tearsheet-format",
        choices=("auto", "html", "markdown", "terminal"),
        default="auto",
        help=(
            "Tearsheet output format (default: `auto` from file extension, or `terminal` for `-`)."
        ),
    )
    bt_p.add_argument(
        "--theme",
        choices=("auto", "dark", "light"),
        default="auto",
        help="HTML tearsheet color theme (default: `auto` following system preference).",
    )
    bt_p.add_argument(
        "--chart",
        action="store_true",
        help="Print a terminal Braille equity/drawdown chart and full quant tearsheet to stdout.",
    )
    bt_p.add_argument(
        "--diagnose", action="store_true", help="Print detailed execution and OMS diagnostics."
    )

    run_p = _add_subparser(
        subparsers,
        "run",
        help_text="Run a strategy in `dry`, `paper`, `signal-feed`, or `live` mode.",
        description=(
            "Validate or run a naughty strategy:\n"
            "  `dry`         - static inspect + compile check (zero network, zero orders)\n"
            "  `paper`       - live Hyperliquid mainnet feeds + Nautilus Sandbox execution\n"
            "  `signal-feed` - paper session broadcasting desired positions to `trade-gw` over WS\n"
            "  `live`        - real Hyperliquid execution "
            "(requires `HL_PRIVATE_KEY` + `--confirm-live`)"
        ),
        epilog=(
            "Examples:\n"
            "  `naughty run dry strategies/ema_cross.py --symbol BTC`\n"
            "  `naughty run dry strategies/ema_cross.py --verify-parity`\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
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
        help_text="Paper trade against live Hyperliquid feeds + Nautilus Sandbox.",
        epilog=(
            "Examples:\n"
            "  `naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60`\n"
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
            "Run a paper session against live Hyperliquid feeds + Nautilus Sandbox while "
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
        help_text="Trade live with real capital (requires `HL_PRIVATE_KEY` + `--confirm-live`).",
        epilog=(
            "Examples:\n"
            "  `naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live`\n"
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
