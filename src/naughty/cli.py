"""Command-line interface for ``naughty`` (``init``, ``backtest``, ``run``).

Designed following https://clig.dev/ guidelines:
- Clear help text with concrete examples on every command and subcommand.
- Machine-readable strict RFC 8259 ``--json`` output, ``-q``/``--quiet``, and ``--no-input``.
- ANSI color on TTYs only, honoring ``NO_COLOR``, ``FORCE_COLOR``, and ``TERM=dumb``.
- Actionable ``error:`` / ``hint:`` diagnostics on ``stderr``, conventional exit codes
  (``0`` ok, ``1`` runtime error, ``2`` usage/validation error, ``130`` interrupted),
  and opt-in ``--debug`` / ``NAUGHTY_DEBUG`` tracebacks.
- Explicit finite-state two-stage ``SIGINT`` guard for live/paper sessions.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.resources
import importlib.util
import json
import math
import os
import re
import shlex
import signal
import sys
import threading
import traceback
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, TextIO

import naughty as nt
from naughty.adapters.hyperliquid import resolve_hl_instrument_id
from naughty.expr import NaughtyError
from naughty.strategy import Strategy, StrategyTemplate

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from importlib.resources.abc import Traversable
    from types import ModuleType

type _SubParsersAction = argparse._SubParsersAction[argparse.ArgumentParser]
type _CommandHandler = Callable[[argparse.Namespace], int]

_DEFAULT_PROJECT_FOLDER: Final[str] = "naughty-project"
_CONVENTIONAL_STRATEGY_NAMES: Final[tuple[str, ...]] = (
    "strategy",
    "STRATEGY",
    "strat",
    "STRAT",
    "build_strategy",
)
_DATA_FILE_SUFFIXES: Final[frozenset[str]] = frozenset({".parquet", ".pq", ".csv"})
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

_ANSI_RESET: Final[str] = "\033[0m"
_ANSI_BOLD: Final[str] = "\033[1m"
_ANSI_DIM: Final[str] = "\033[2m"
_ANSI_RED: Final[str] = "\033[31m"
_ANSI_GREEN: Final[str] = "\033[32m"
_ANSI_YELLOW: Final[str] = "\033[33m"
_ANSI_CYAN: Final[str] = "\033[36m"


@dataclass(frozen=True, slots=True)
class _TemplateFile:
    """Mapping from a bundled template resource path to its output path in a new project."""

    src: str
    dest: str
    render: bool = False


_PROJECT_TEMPLATE_FILES: Final[tuple[_TemplateFile, ...]] = (
    _TemplateFile("pyproject.toml.tmpl", "pyproject.toml", render=True),
    _TemplateFile("python-version.tmpl", ".python-version"),
    _TemplateFile("gitignore.tmpl", ".gitignore"),
    _TemplateFile("AGENTS.md.tmpl", "AGENTS.md", render=True),
    _TemplateFile("README.md.tmpl", "README.md", render=True),
    _TemplateFile("strategies/ema_cross.py.tmpl", "strategies/ema_cross.py"),
)


class CliError(Exception):
    """User-facing CLI error with an explicit exit code and optional remediation hint."""

    def __init__(self, message: str, *, hint: str | None = None, exit_code: int = 1) -> None:
        super().__init__(message)
        self.hint = hint
        self.exit_code = exit_code


class _ShutdownPhase(StrEnum):
    """Explicit 3-state lifecycle for two-stage interactive ``SIGINT`` handling."""

    RUNNING = "running"
    STOPPING = "stopping"
    FORCE_EXIT = "force_exit"


@dataclass(frozen=True, slots=True)
class LoadedTarget:
    """Resolved strategy plus optional module-level defaults discovered by the CLI."""

    strategy: Strategy
    module_name: str
    attr_name: str
    default_timeframe: str | None = None
    default_symbol: str | None = None
    default_symbols: tuple[str, ...] | None = None
    default_data: Any = None
    load_data_fn: Callable[[], Any] | None = None


def _use_color(stream: TextIO) -> bool:
    """Respect ``NO_COLOR``, ``FORCE_COLOR``, ``TERM=dumb``, and TTY status (clig.dev)."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return stream.isatty()


def _style(text: str, code: str, *, stream: TextIO | None = None) -> str:
    target_stream = sys.stdout if stream is None else stream
    return f"{code}{text}{_ANSI_RESET}" if _use_color(target_stream) else text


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
        case Path():
            return str(obj)
        case Mapping():
            return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
        case list() | tuple():
            return [_sanitize_json_value(item) for item in obj]
        case set() | frozenset():
            return [_sanitize_json_value(item) for item in sorted(obj, key=str)]
        case _:
            return str(obj)


def _dumps_strict_json(payload: Any) -> str:
    return json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False)


def _validate_positive_float(value: float, flag_name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise CliError(f"{flag_name} must be a positive finite number, got {value!r}.", exit_code=2)
    return value


def _validate_positive_int(value: int, flag_name: str) -> int:
    if value <= 0:
        raise CliError(f"{flag_name} must be a positive integer, got {value!r}.", exit_code=2)
    return value


def _sanitize_project_name(raw: str) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    if not slug:
        return _DEFAULT_PROJECT_FOLDER
    return f"naughty-{slug}" if slug[0].isdigit() else slug


def _render_template(text: str, replacements: Mapping[str, str]) -> str:
    rendered = text
    for key, value in replacements.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def _collect_traversable_files(
    src_root: Traversable,
    dest_root: Path,
    *,
    out: list[tuple[Path, bytes]],
) -> None:
    for child in sorted(src_root.iterdir(), key=lambda p: p.name):
        if child.name == "__pycache__" or child.name.endswith(".pyc"):
            continue
        dest_path = dest_root / child.name
        if child.is_dir():
            _collect_traversable_files(child, dest_path, out=out)
        else:
            out.append((dest_path, child.read_bytes()))


def _collect_skill_files(target_dir: Path) -> list[tuple[Path, bytes]]:
    templates_root = importlib.resources.files("naughty._templates")
    skill_src = templates_root.joinpath("skill", "naughty")
    if not skill_src.is_dir():
        raise CliError(
            "Bundled naughty agent skill assets are missing from this installation.",
            hint="Reinstall naughty (`uv sync --reinstall-package naughty`).",
        )
    planned: list[tuple[Path, bytes]] = []
    skill_dest = target_dir / ".agents" / "skills" / "naughty"
    _collect_traversable_files(skill_src, skill_dest, out=planned)
    if not planned:
        raise CliError(
            "Bundled naughty agent skill directory is empty.",
            hint="Reinstall naughty (`uv sync --reinstall-package naughty`).",
        )
    return planned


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

    # Read and validate all template payloads before mutating the filesystem.
    planned: list[tuple[Path, bytes]] = []
    if not skill_only:
        replacements = {
            "project_name": _sanitize_project_name(target_dir.name),
            "naughty_version": nt.__version__,
        }
        project_src = importlib.resources.files("naughty._templates").joinpath("project")
        for spec in _PROJECT_TEMPLATE_FILES:
            src_node = project_src.joinpath(*spec.src.split("/"))
            if not src_node.is_file():
                raise CliError(
                    f"Bundled template file is missing: {spec.src}",
                    hint="Reinstall naughty (`uv sync --reinstall-package naughty`).",
                )
            raw_text = src_node.read_text(encoding="utf-8")
            content = _render_template(raw_text, replacements) if spec.render else raw_text
            dest_path = target_dir / Path(*spec.dest.split("/"))
            planned.append((dest_path, content.encode("utf-8")))

    planned.extend(_collect_skill_files(target_dir))

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for dest_path, data in planned:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        written.append(dest_path)
    return written


def _prompt_init_folder(*, no_input: bool) -> str:
    if no_input or not sys.stdin.isatty():
        raise CliError(
            "Missing target folder in non-interactive mode.",
            hint="Pass a folder explicitly (e.g. `naughty init my-quant-project`).",
            exit_code=2,
        )
    # Write interactive prompt to stderr so stdout stays clean for piping (clig.dev).
    prompt = _style(f"Project folder [{_DEFAULT_PROJECT_FOLDER}]: ", _ANSI_BOLD, stream=sys.stderr)
    sys.stderr.write(prompt)
    sys.stderr.flush()
    entered = sys.stdin.readline()
    if entered == "":
        raise CliError("Aborted: no folder name provided.", exit_code=2)
    return entered.strip() or _DEFAULT_PROJECT_FOLDER


def _cmd_init(args: argparse.Namespace) -> int:
    skill_only = bool(args.skill_only)
    raw_folder: str | None = args.folder
    if raw_folder is None:
        raw_folder = "." if skill_only else _prompt_init_folder(no_input=bool(args.no_input))

    target_dir = Path(raw_folder).expanduser().resolve()
    written = _scaffold_project(target_dir, force=bool(args.force), skill_only=skill_only)
    rel_files = [p.relative_to(target_dir).as_posix() for p in written]

    if args.json:
        payload = {
            "action": "skill_only" if skill_only else "init",
            "directory": str(target_dir),
            "project_name": _sanitize_project_name(target_dir.name),
            "naughty_version": nt.__version__,
            "files": rel_files,
        }
        print(_dumps_strict_json(payload))
        return 0

    if args.quiet:
        return 0

    if skill_only:
        header = _style("Updated", f"{_ANSI_BOLD}{_ANSI_GREEN}")
        print(f"{header} naughty agent skill in {target_dir / '.agents' / 'skills' / 'naughty'}")
        for rel in rel_files:
            print(f"  {_style('~', _ANSI_CYAN)} {rel}")
        return 0

    header = _style("Initialized", f"{_ANSI_BOLD}{_ANSI_GREEN}")
    print(f"{header} naughty project in {target_dir}")
    for rel in rel_files:
        print(f"  {_style('+', _ANSI_GREEN)} {rel}")

    cd_hint = f"cd {shlex.quote(raw_folder)} && " if raw_folder not in {".", "./"} else ""
    print(_style("\nNext steps:", _ANSI_BOLD))
    print(f"  {cd_hint}uv sync")
    print("  uv run naughty backtest strategies/ema_cross.py")
    print("  uv run naughty run dry strategies/ema_cross.py --symbol BTC")
    return 0


def _split_target_spec(target: str) -> tuple[str, str | None]:
    """Split ``path_or_module[:attr]`` safely, preserving Windows drive letters like ``C:\\``."""
    raw = target.strip()
    if not raw:
        raise CliError("Strategy target cannot be empty.", exit_code=2)

    # Ignore drive-letter colon at index 1 (e.g. C:\foo\bar.py or C:/foo/bar.py).
    search_start = 2 if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha() else 0
    colon_idx = raw.rfind(":", search_start)
    if colon_idx == -1:
        return raw, None

    path_part = raw[:colon_idx]
    attr_part = raw[colon_idx + 1 :].strip()
    if not attr_part:
        raise CliError(
            f"Empty attribute name in target {target!r}.",
            hint="Use `path/to/strategy.py` or `path/to/strategy.py:strategy_name`.",
            exit_code=2,
        )
    return path_part, attr_part


def _parse_param_value(raw: str) -> Any:
    match raw.lower():
        case "true":
            return True
        case "false":
            return False
        case "none":
            return None
        case _:
            pass
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        val = float(raw)
    except ValueError:
        pass
    else:
        if math.isfinite(val):
            return val
    if raw.startswith(("[", "{", '"')):
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(raw)
    return raw


def _parse_params(raw_params: Sequence[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    if not raw_params:
        return parsed
    for item in raw_params:
        if "=" not in item:
            raise CliError(
                f"Invalid --param value {item!r}.",
                hint="Pass parameters as KEY=VALUE (e.g. `--param fast=12 --param slow=26`).",
                exit_code=2,
            )
        key, val = item.split("=", 1)
        key = key.strip()
        if not key or not key.isidentifier():
            raise CliError(
                f"Invalid parameter name {key!r} in --param {item!r}.",
                hint="Parameter names must be valid Python identifiers.",
                exit_code=2,
            )
        parsed[key] = _parse_param_value(val.strip())
    return parsed


def _parse_symbols_arg(raw_symbols: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_symbols:
        return None
    out: list[str] = []
    for entry in raw_symbols:
        for token in entry.split(","):
            sym = token.strip()
            if sym and sym not in out:
                out.append(sym)
    return tuple(out) if out else None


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


def _is_path_like_target(raw: str, candidate: Path) -> bool:
    return (
        candidate.is_file()
        or raw.endswith(".py")
        or "/" in raw
        or "\\" in raw
        or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
    )


def _import_target_module(path_or_module: str) -> ModuleType:
    candidate = Path(path_or_module).expanduser()
    if _is_path_like_target(path_or_module, candidate):
        if candidate.is_dir():
            raise CliError(
                f"Strategy target is a directory, not a Python file: {candidate}",
                hint="Point to a strategy file (e.g. `strategies/ema_cross.py`).",
                exit_code=2,
            )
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

    if candidate.is_dir() and not (candidate / "__init__.py").is_file():
        raise CliError(
            f"Strategy target is a directory, not a Python file or package: {candidate}",
            hint="Point to a strategy file (e.g. `strategies/ema_cross.py`).",
            exit_code=2,
        )

    with _temporary_sys_path(str(Path.cwd())):
        try:
            return importlib.import_module(path_or_module)
        except Exception as exc:
            raise CliError(
                f"Failed to import module {path_or_module!r}: {exc}",
                hint=(
                    "Pass a .py file path (e.g. `strategies/ema_cross.py`) or an importable module."
                ),
            ) from exc


def _public_module_attrs[T](module: ModuleType, cls: type[T]) -> list[tuple[str, T]]:
    return [
        (name, val)
        for name, val in vars(module).items()
        if not name.startswith("_") and isinstance(val, cls)
    ]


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

    templates = _public_module_attrs(module, StrategyTemplate)

    # When --param overrides are given without an explicit :attr, prefer a template or factory.
    if params:
        if len(templates) == 1:
            t_name, t_obj = templates[0]
            return t_name, _instantiate_strategy_obj(t_obj, t_name, params)
        if hasattr(module, "build_strategy") and callable(module.build_strategy):
            return "build_strategy", _instantiate_strategy_obj(
                module.build_strategy, "build_strategy", params
            )
        if len(templates) > 1:
            names = ", ".join(n for n, _ in templates)
            raise CliError(
                f"Multiple @nt.strategy templates found ({names}).",
                hint="Specify one explicitly as `path.py:<name>` when passing --param.",
                exit_code=2,
            )

    for candidate_name in _CONVENTIONAL_STRATEGY_NAMES:
        if hasattr(module, candidate_name):
            return candidate_name, _instantiate_strategy_obj(
                getattr(module, candidate_name), candidate_name, params
            )

    strategies = _public_module_attrs(module, Strategy)
    if len(strategies) == 1:
        s_name, s_obj = strategies[0]
        return s_name, _instantiate_strategy_obj(s_obj, s_name, params)
    if len(strategies) > 1:
        names = ", ".join(n for n, _ in strategies)
        raise CliError(
            f"Multiple Strategy objects found ({names}).",
            hint="Specify one explicitly as `path.py:<name>`.",
            exit_code=2,
        )

    if len(templates) == 1:
        t_name, t_obj = templates[0]
        return t_name, _instantiate_strategy_obj(t_obj, t_name, params)
    if len(templates) > 1:
        names = ", ".join(n for n, _ in templates)
        raise CliError(
            f"Multiple StrategyTemplate objects found ({names}).",
            hint="Specify one explicitly as `path.py:<name>`.",
            exit_code=2,
        )

    raise CliError(
        "No naughty Strategy or @nt.strategy template found in target module.",
        hint="Expose `strategy = nt.Strategy(...)` or specify `path.py:<attr>`.",
        exit_code=2,
    )


def _load_strategy_target(target: str, params: Mapping[str, Any]) -> LoadedTarget:
    path_or_mod, attr_name = _split_target_spec(target)
    module = _import_target_module(path_or_mod)
    resolved_attr, strat = _discover_strategy_in_module(module, attr_name, params)

    raw_tf = getattr(module, "TIMEFRAME", None)
    default_tf = raw_tf if isinstance(raw_tf, str) and raw_tf.strip() else None

    raw_sym = getattr(module, "SYMBOL", None)
    default_sym = raw_sym if isinstance(raw_sym, str) and raw_sym.strip() else None

    raw_syms = getattr(module, "SYMBOLS", None)
    default_syms: tuple[str, ...] | None = None
    if isinstance(raw_syms, list | tuple) and all(isinstance(s, str) for s in raw_syms):
        default_syms = tuple(raw_syms)

    default_data = getattr(module, "DATA", None)
    raw_loader = getattr(module, "load_data", None)
    load_data_fn = raw_loader if callable(raw_loader) else None

    return LoadedTarget(
        strategy=strat,
        module_name=module.__name__,
        attr_name=resolved_attr,
        default_timeframe=default_tf,
        default_symbol=default_sym,
        default_symbols=default_syms,
        default_data=default_data,
        load_data_fn=load_data_fn,
    )


def _resolve_symbols_and_tf(
    args: argparse.Namespace,
    loaded: LoadedTarget,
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
                if p.is_file() and p.suffix.lower() in _DATA_FILE_SUFFIXES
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
    capital = _validate_positive_float(float(args.capital), "--capital")
    params = _parse_params(args.param)
    loaded = _load_strategy_target(args.target, params)
    timeframe, symbol, symbols = _resolve_symbols_and_tf(args, loaded, fallback_timeframe="1h")
    data = _resolve_cli_data(args.data, loaded)

    res = nt.run(
        loaded.strategy,
        data=data,
        timeframe=timeframe,
        symbol=symbol,
        symbols=symbols,
        start=args.start,
        end=args.end,
        capital=capital,
        venue=args.venue,
    )

    tearsheet_path = res.tearsheet(args.tearsheet) if args.tearsheet else None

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
        print(_dumps_strict_json(payload))
        return 0

    if args.quiet:
        return 0

    print(res.summary())
    if args.diagnose:
        diag = res.diagnose()
        print(_style("\nDiagnostics:", _ANSI_BOLD))
        for key, value in diag.items():
            print(f"  {key}: {value}")
    if tearsheet_path is not None:
        print(f"Tearsheet written to {tearsheet_path}")
    return 0


@contextlib.contextmanager
def _graceful_shutdown_guard() -> Generator[threading.Event]:
    """Explicit 3-state ``SIGINT``/``SIGTERM`` guard (RUNNING -> STOPPING -> FORCE_EXIT)."""
    stop_event = threading.Event()
    phase = _ShutdownPhase.RUNNING
    previous: list[tuple[int, Any]] = []

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal phase
        if phase is _ShutdownPhase.RUNNING:
            phase = _ShutdownPhase.STOPPING
            stop_event.set()
            if signum == signal.SIGINT:
                msg = _style(
                    "\nStopping gracefully... (press Ctrl-C again to force exit)\n",
                    _ANSI_YELLOW,
                    stream=sys.stderr,
                )
                sys.stderr.write(msg)
                sys.stderr.flush()
            return
        phase = _ShutdownPhase.FORCE_EXIT
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is None:
                continue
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
    inst_map: dict[str, str] = {}
    for sym in traded_symbols:
        inst_map[sym] = sym if "." in sym else resolve_hl_instrument_id(sym, hip3=":" in sym)
    for sym in reference_symbols:
        if sym not in inst_map:
            inst_map[sym] = sym if "." in sym else f"{sym}.TRADFI"
    return inst_map


def _cmd_run_dry(args: argparse.Namespace) -> int:
    params = _parse_params(args.param)
    loaded = _load_strategy_target(args.target, params)
    timeframe, symbol, symbols = _resolve_symbols_and_tf(args, loaded, fallback_timeframe="1h")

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
    strat.compile(
        instruments=inst_map,
        timeframe=timeframe,
        reference_only=plan.reference_symbols,
    )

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

    status = "ok" if (parity_payload is None or parity_payload["passed"]) else "failed"
    payload: dict[str, Any] = {
        "mode": "dry",
        "status": status,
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

    if args.json:
        print(_dumps_strict_json(payload))
        return 0 if status == "ok" else 1

    if args.quiet:
        return 0 if status == "ok" else 1

    ok_badge = _style("Dry run OK:", f"{_ANSI_BOLD}{_ANSI_GREEN}")
    print(f"{ok_badge} {bound_plan.strategy_name}")
    print(f"  mode:              {bound_plan.mode.value}")
    print(f"  timeframe:         {timeframe}")
    print(f"  min_resolution:    {bound_plan.min_resolution}")
    print(f"  warmup_by_tf:      {dict(bound_plan.warmup_by_tf)}")
    print(f"  traded_symbols:    {list(bound_plan.traded_symbols)}")
    if bound_plan.reference_symbols:
        print(f"  reference_symbols: {list(bound_plan.reference_symbols)}")
    if bound_plan.required_streams:
        print(f"  required_streams:  {sorted(bound_plan.required_streams)}")
    if strat.adapters:
        print(f"  adapters:          {[type(a).__name__ for a in strat.adapters]}")
    if bound_plan.warnings:
        print(_style("  warnings:", _ANSI_YELLOW))
        for warn in bound_plan.warnings:
            print(f"    - {warn}")
    if parity_payload is not None:
        passed_label = _style("PASSED", f"{_ANSI_BOLD}{_ANSI_GREEN}")
        print(f"  parity:            {passed_label} ({parity_payload['compared_bars']} bars)")
    return 0


def _emit_live_result(live_res: nt.LiveResult, args: argparse.Namespace) -> int:
    if args.json:
        print(_dumps_strict_json(asdict(live_res)))
        return 0
    if args.quiet:
        return 0
    print(live_res.summary())
    if live_res.state_path is not None:
        print(f"State saved to {live_res.state_path}")
    return 0


def _validate_live_timing_args(args: argparse.Namespace) -> tuple[float | None, int, int | None]:
    max_seconds = (
        _validate_positive_float(float(args.max_seconds), "--max-seconds")
        if args.max_seconds is not None
        else None
    )
    warmup_minutes = _validate_positive_int(int(args.warmup_minutes), "--warmup-minutes")
    warmup_bars = (
        _validate_positive_int(int(args.warmup_bars), "--warmup-bars")
        if args.warmup_bars is not None
        else None
    )
    return max_seconds, warmup_minutes, warmup_bars


def _cmd_run_paper(args: argparse.Namespace) -> int:
    capital = _validate_positive_float(float(args.capital), "--capital")
    max_seconds, warmup_minutes, warmup_bars = _validate_live_timing_args(args)
    params = _parse_params(args.param)
    loaded = _load_strategy_target(args.target, params)
    timeframe, symbol, symbols = _resolve_symbols_and_tf(args, loaded, fallback_timeframe="1m")

    with _graceful_shutdown_guard() as stop_event:
        live_res = nt.paper(
            loaded.strategy,
            timeframe=timeframe,
            symbol=symbol,
            symbols=symbols,
            capital=capital,
            settle_funding=not bool(args.no_settle_funding),
            state_dir=args.state_dir,
            max_seconds=max_seconds,
            hydrate_warmup=bool(args.hydrate_warmup),
            warmup_minutes=warmup_minutes,
            warmup_bars=warmup_bars,
            trader_id=args.trader_id or "NAUGHTY-PAPER",
            stop_event=stop_event,
        )
    return _emit_live_result(live_res, args)


def _cmd_run_live(args: argparse.Namespace) -> int:
    if not args.confirm_live:
        raise CliError(
            "Refusing to start live trading without --confirm-live.",
            hint=(
                "Live mode places real orders with real capital. Set HL_PRIVATE_KEY in your "
                "environment and pass `--confirm-live`, or use `naughty run paper` for simulated "
                "execution."
            ),
            exit_code=2,
        )
    max_seconds, warmup_minutes, warmup_bars = _validate_live_timing_args(args)
    params = _parse_params(args.param)
    loaded = _load_strategy_target(args.target, params)
    timeframe, symbol, symbols = _resolve_symbols_and_tf(args, loaded, fallback_timeframe="1m")

    with _graceful_shutdown_guard() as stop_event:
        live_res = nt.live(
            loaded.strategy,
            timeframe=timeframe,
            symbol=symbol,
            symbols=symbols,
            settle_funding=not bool(args.no_settle_funding),
            state_dir=args.state_dir,
            max_seconds=max_seconds,
            hydrate_warmup=bool(args.hydrate_warmup),
            warmup_minutes=warmup_minutes,
            warmup_bars=warmup_bars,
            trader_id=args.trader_id or "NAUGHTY-LIVE",
            account_address=args.account_address,
            vault_address=args.vault_address,
            confirm_live=True,
            stop_event=stop_event,
        )
    return _emit_live_result(live_res, args)


def _make_help_handler(parser: argparse.ArgumentParser) -> _CommandHandler:
    def _handle(_args: argparse.Namespace) -> int:
        parser.print_help()
        return 0

    return _handle


def _add_common_output_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress human output.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    parser.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Show full Python tracebacks on errors (or set NAUGHTY_DEBUG=1).",
    )


def _add_strategy_target_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "target",
        help="Strategy target: path/to/strategy.py[:attr] or package.module[:attr].",
    )
    parser.add_argument("-t", "--timeframe", default=None, help="Bar timeframe (e.g. 1m, 3m, 1h).")
    parser.add_argument("-s", "--symbol", default=None, help="Primary traded symbol (e.g. BTC).")
    parser.add_argument(
        "--symbols",
        action="append",
        default=None,
        help="Comma-separated or repeatable list of traded symbols.",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Override a @nt.strategy parameter (repeatable).",
    )


def _add_live_session_flags(parser: argparse.ArgumentParser, *, default_trader_id: str) -> None:
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Directory for atomic state.json, strategy_state.json, and events.jsonl persistence.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional session duration limit in seconds.",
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
        help="Lookback minutes for warmup hydration (default: 90).",
    )
    parser.add_argument(
        "--warmup-bars",
        type=int,
        default=None,
        help="Explicit warmup bar count override for hydration.",
    )
    parser.add_argument(
        "--trader-id",
        default=None,
        help=f"Custom Nautilus TraderId (default: {default_trader_id}).",
    )
    parser.add_argument(
        "--no-settle-funding",
        action="store_true",
        help="Disable hourly perpetual funding ledger settlement.",
    )


def _register_init_parser(subparsers: _SubParsersAction) -> None:
    init_p = subparsers.add_parser(
        "init",
        help="Scaffold a uv-managed naughty project with agent skill and starter strategy.",
        description=(
            "Create a ready-to-run uv project with AGENTS.md, .agents/skills/naughty/, "
            "README.md, and a classical EMA crossover starter in strategies/ema_cross.py."
        ),
        epilog=(
            "Examples:\n"
            "  naughty init my-bot\n"
            "  naughty init                 # prompts for folder name in interactive terminals\n"
            "  naughty init . --force       # initialize inside the current directory\n"
            "  naughty init --skill-only    # refresh .agents/skills/naughty/ in place\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    init_p.add_argument(
        "folder",
        nargs="?",
        default=None,
        help="Target folder to create (prompts interactively when omitted).",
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
        help="Only copy/refresh .agents/skills/naughty/ into the target folder (default: '.').",
    )
    init_p.add_argument(
        "--no-input",
        action="store_true",
        help="Disable interactive prompts (fail fast if folder is omitted).",
    )
    _add_common_output_flags(init_p)
    init_p.set_defaults(handler=_cmd_init)


def _register_backtest_parser(subparsers: _SubParsersAction) -> None:
    bt_p = subparsers.add_parser(
        "backtest",
        help="Run a historical backtest on a naughty strategy file or module.",
        description="Load a naughty strategy target and execute a deterministic Nautilus backtest.",
        epilog=(
            "Examples:\n"
            "  naughty backtest strategies/ema_cross.py\n"
            "  naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21\n"
            "  naughty backtest strategies/ema_cross.py --data data/btc_1h.parquet --symbol BTC\n"
            "  naughty backtest strategies/ema_cross.py --diagnose --json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_strategy_target_flags(bt_p)
    bt_p.add_argument(
        "-d",
        "--data",
        default=None,
        help="Path to OHLCV .parquet/.csv file or directory of per-symbol files.",
    )
    bt_p.add_argument("--start", default=None, help="Backtest start ISO date/timestamp.")
    bt_p.add_argument("--end", default=None, help="Backtest end ISO date/timestamp.")
    bt_p.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Starting capital in quote currency (default: 100000.0).",
    )
    bt_p.add_argument(
        "--venue",
        default=None,
        help="Venue preset (e.g. HYPERLIQUID_PERP, HYPERLIQUID_HIP3, BINANCE_PERP, EQUITY).",
    )
    bt_p.add_argument(
        "--tearsheet",
        default=None,
        metavar="PATH",
        help="Write an interactive Nautilus Plotly HTML tearsheet to PATH.",
    )
    bt_p.add_argument(
        "--diagnose",
        action="store_true",
        help="Print detailed execution and OMS diagnostics.",
    )
    _add_common_output_flags(bt_p)
    bt_p.set_defaults(handler=_cmd_backtest)


def _register_run_parser(subparsers: _SubParsersAction) -> None:
    run_p = subparsers.add_parser(
        "run",
        help="Run a strategy in dry, paper, or live mode.",
        description=(
            "Validate or run a naughty strategy:\n"
            "  dry   - static inspect + compile check (zero network, zero orders)\n"
            "  paper - live Hyperliquid mainnet feeds + Nautilus Sandbox execution\n"
            "  live  - real Hyperliquid execution (requires HL_PRIVATE_KEY + --confirm-live)"
        ),
        epilog=(
            "Examples:\n"
            "  naughty run dry strategies/ema_cross.py --symbol BTC\n"
            "  naughty run dry strategies/ema_cross.py --verify-parity\n"
            "  naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60\n"
            "  naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run_sub = run_p.add_subparsers(dest="mode", metavar="{dry,paper,live}")

    dry_p = run_sub.add_parser(
        "dry",
        help="Static inspect + compile validation (zero network, zero orders).",
        epilog=(
            "Examples:\n"
            "  naughty run dry strategies/ema_cross.py --symbol BTC\n"
            "  naughty run dry strategies/ema_cross.py --verify-parity --json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_strategy_target_flags(dry_p)
    dry_p.add_argument("-d", "--data", default=None, help="Data path used with --verify-parity.")
    dry_p.add_argument(
        "--verify-parity",
        action="store_true",
        help="Run 3-way batch/hydrated/checkpoint parity check.",
    )
    _add_common_output_flags(dry_p)
    dry_p.set_defaults(handler=_cmd_run_dry)

    paper_p = run_sub.add_parser(
        "paper",
        help="Paper trade against live Hyperliquid feeds + Nautilus Sandbox.",
        epilog=(
            "Examples:\n"
            "  naughty run paper strategies/ema_cross.py --symbol BTC -t 1m --max-seconds 60\n"
            "  naughty run paper strategies/ema_cross.py --symbol BTC --state-dir state/paper\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_strategy_target_flags(paper_p)
    paper_p.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Sandbox starting capital (default: 100000.0).",
    )
    _add_live_session_flags(paper_p, default_trader_id="NAUGHTY-PAPER")
    _add_common_output_flags(paper_p)
    paper_p.set_defaults(handler=_cmd_run_paper)

    live_p = run_sub.add_parser(
        "live",
        help="Trade live with real capital (requires HL_PRIVATE_KEY + --confirm-live).",
        epilog=(
            "Examples:\n"
            "  naughty run live strategies/ema_cross.py --symbol BTC -t 1m --confirm-live\n"
            "  naughty run live strategies/ema_cross.py --symbol BTC --state-dir state/live "
            "--confirm-live\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_strategy_target_flags(live_p)
    _add_live_session_flags(live_p, default_trader_id="NAUGHTY-LIVE")
    live_p.add_argument(
        "--account-address",
        default=None,
        help="Optional Hyperliquid account address.",
    )
    live_p.add_argument(
        "--vault-address",
        default=None,
        help="Optional Hyperliquid vault address.",
    )
    live_p.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation to route real orders.",
    )
    _add_common_output_flags(live_p)
    live_p.set_defaults(handler=_cmd_run_live)

    run_p.set_defaults(handler=_make_help_handler(run_p))


def _build_parser() -> argparse.ArgumentParser:
    root_epilog = (
        "Examples:\n"
        "  naughty init my-quant-project\n"
        "  naughty init --skill-only\n"
        "  naughty backtest strategies/ema_cross.py\n"
        "  naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21\n"
        "  naughty run dry strategies/ema_cross.py --symbol BTC\n"
        "  naughty run paper strategies/ema_cross.py --symbol BTC --timeframe 1m --max-seconds 60\n"
        "  naughty run live strategies/ema_cross.py --symbol BTC --timeframe 1m --confirm-live\n"
    )
    parser = argparse.ArgumentParser(
        prog="naughty",
        description="Declarative quantitative trading DSL CLI for NautilusTrader.",
        epilog=root_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {nt.__version__}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Show full Python tracebacks on errors (or set NAUGHTY_DEBUG=1).",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    _register_init_parser(subparsers)
    _register_backtest_parser(subparsers)
    _register_run_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``naughty`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    debug_enabled = bool(getattr(args, "debug", False) or os.environ.get("NAUGHTY_DEBUG"))
    handler: _CommandHandler | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except CliError as exc:
        if debug_enabled and exc.__cause__ is not None:
            traceback.print_exception(exc.__cause__)
        _print_error(str(exc), hint=exc.hint)
        return exc.exit_code
    except (NaughtyError, ValueError, RuntimeError) as exc:
        if debug_enabled:
            traceback.print_exception(exc)
        _print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print(_style("\nInterrupted.", _ANSI_DIM, stream=sys.stderr), file=sys.stderr)
        return 130


__all__ = ["CliError", "LoadedTarget", "main"]
