# Development, Testing and Tooling

<details>
<summary>Relevant source files</summary>

- [pyproject.toml](../pyproject.toml)
- [tests/conftest.py](../tests/conftest.py)

</details>

This section covers the engineering surface of the repository rather than the trading domain: how `naughty` is packaged and built, which static-analysis gates it enforces, how the test suite is organized, and the templates/agent-skill assets shipped inside the distribution.

The project is a single `uv_build`-backed Python package (`naughty`, version `0.14.1`) requiring Python `>=3.15`, with runtime deps limited to `httpx`, `nautilus-trader>=2.0.0rc10`, `numpy`, `polars` and `websockets`, and a console entrypoint `naughty = "naughty.cli:main"` [pyproject.toml#L1-L46](../pyproject.toml#L1-L46) Development tooling (`pytest`, `pytest-asyncio`, `hypothesis`, `ruff`, `ty`, plus `pandas`/`pyarrow`) lives in the `dev` dependency group [pyproject.toml#L48-L57](../pyproject.toml#L48-L57)

Sources: [pyproject.toml#L1-L57](../pyproject.toml#L1-L57), [src/naughty/cli.py#L1-L2](../src/naughty/cli.py#L1-L2)

## Build, Dependencies and Static Analysis

The build backend is `uv_build>=0.13.12,<0.14.0` with `prerelease = "allow"` so that the NautilusTrader v2 release candidate resolves [pyproject.toml#L26-L60](../pyproject.toml#L26-L60) Linting uses `ruff` targeting `py315` at line length 100 with a broad rule selection (including `TC`, `DTZ`, `G`, `LOG`, `ASYNC`, `PT`, `TRY`) and only `TRY003`/`PT018` ignored [pyproject.toml#L74-L106](../pyproject.toml#L74-L106) Type checking uses `ty` with `error-on-warning = true` and several diagnostics promoted to errors, notably `possibly-unresolved-reference`, `blanket-ignore-comment` and `missing-direct-dependency` [pyproject.toml#L108-L125](../pyproject.toml#L108-L125)

The `TC` (type-checking) and lazy-import discipline is visible in the CLI, which keeps the import-time cost low by deferring most imports and only eagerly importing defaults [src/naughty/cli.py#L3-L58](../src/naughty/cli.py#L3-L58)

For details, see [Build, Dependencies and Static Analysis](./9.1-build-dependencies-and-static-analysis.md).

Sources: [pyproject.toml#L26-L125](../pyproject.toml#L26-L125), [src/naughty/cli.py#L3-L58](../src/naughty/cli.py#L3-L58)

## Test Suite Organization

Tests live under `tests/` and are discovered with `-q --strict-markers`; two custom markers are declared, `slow` (integration/dataset tests) and `live` (tests hitting live external endpoints), and an asyncio fixture loop scope of `function` is set for `pytest-asyncio` [pyproject.toml#L62-L72](../pyproject.toml#L62-L72) File names encode the suite family: `test_behavior_*`, `test_contracts_adapters`, `test_props_*` (Hypothesis property tests), `test_stateful_oms`, `test_pit_*` (point-in-time), plus `test_validation` and `test_tearsheet`.

`tests/conftest.py` provides the shared builders used across suites: instrument factories (`make_linear_perp`, `make_hl_instrument`), bar/dataframe builders (`make_bar_type`, `make_bars`, `make_bars_from_closes`, `make_bar_df`, `make_ohlcv_df`), a full `BacktestEngine` harness `run_engine` that wires venues/fees/instruments and returns orders, positions, equity points and strategy diagnostics [tests/conftest.py#L55-L249](../tests/conftest.py#L55-L249) ledger helpers (`start_ledger_session`, `upsert_open_position`, `make_fill_kwargs`) [tests/conftest.py#L305-L382](../tests/conftest.py#L305-L382) and polling helpers `wait_until`/`async_wait_until` [tests/conftest.py#L385-L414](../tests/conftest.py#L385-L414) A module-scoped autouse fixture forces `gc.collect()` between modules so cyclic Nautilus PyO3 objects finalize on the main thread [tests/conftest.py#L48-L53](../tests/conftest.py#L48-L53)

For details, see [Test Suite Organization](./9.2-test-suite-organization.md).

Sources: [pyproject.toml#L62-L72](../pyproject.toml#L62-L72), [tests/conftest.py#L1-L53](../tests/conftest.py#L1-L53), [tests/conftest.py#L183-L249](../tests/conftest.py#L183-L249), [tests/conftest.py#L252-L262](../tests/conftest.py#L252-L262), [tests/conftest.py#L305-L414](../tests/conftest.py#L305-L414)

## Agent Skill and Project Templates

Scaffolding assets ship inside the package under `src/naughty/_templates/` [src/naughty/_templates/__init__.py#L1](../src/naughty/_templates/__init__.py#L1). The `project/` subtree holds `.tmpl` files for a generated user project — `README.md.tmpl`, `AGENTS.md.tmpl`, `pyproject.toml.tmpl`, `gitignore.tmpl`, `python-version.tmpl` and an example `strategies/ema_cross.py.tmpl` — while `skill/naughty/SKILL.md` is the agent runbook (also checked into this repo at `.agents/skills/naughty/SKILL.md`). These are emitted by the CLI `init` command, which uses `importlib.resources` / `Traversable` to read packaged template files [src/naughty/cli.py#L1-L29](../src/naughty/cli.py#L1-L29)

For details, see [Agent Skill and Project Templates](./9.3-agent-skill-and-project-templates.md).

Sources: [src/naughty/_templates/__init__.py#L1](../src/naughty/_templates/__init__.py#L1), [src/naughty/cli.py#L1-L29](../src/naughty/cli.py#L1-L29)

## How the pieces fit

Build/packaging determines what is shipped (including `_templates/`), static analysis gates every file under `src` and `tests` (`[tool.ty.src] include = ["src", "tests"]`, `[tool.ruff] src = ["src", "tests"]`) [pyproject.toml#L74-L112](../pyproject.toml#L74-L112) and the pytest configuration drives the behavior/property/PIT suites that exercise the compiler, runner and live layers through the shared `conftest.py` harness.

Sources: [pyproject.toml#L62-L112](../pyproject.toml#L62-L112), [tests/conftest.py#L35-L41](../tests/conftest.py#L35-L41)
