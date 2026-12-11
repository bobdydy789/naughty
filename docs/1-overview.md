# Overview

<details>
<summary>Relevant source files</summary>

- [.agents/skills/naughty/SKILL.md](../.agents/skills/naughty/SKILL.md)
- [README.md](../README.md)
- [src/naughty/__init__.py](../src/naughty/__init__.py)

</details>

`naughty` is a declarative, strictly causal, statically typed Python 3.15 DSL that compiles immutable `Expr[float]` / `Expr[bool]` expression DAGs into native NautilusTrader v2 (`v2.0.0rc10`, Rust/PyO3) `Strategy` instances. The same `nt.Strategy` object is reused unchanged across backtests, parameter sweeps, statistical validation, paper trading, signal feeds and live execution.

The library is imported as `import naughty as nt` and exposes a single flat public surface — expression leaves, indicators, cross-sectional operators, strategy builders, adapters, runners, validation and live entrypoints — from [src/naughty/__init__.py#L155-L256](../src/naughty/__init__.py#L155-L256). PEP 810 `lazy from` imports keep `import naughty` cheap: `nautilus_trader`, `polars` and `numpy` are not pulled in until actually needed ([src/naughty/__init__.py#L12-L123](../src/naughty/__init__.py#L12-L123), [src/naughty/compiler/strategy.py#L15-L38](../src/naughty/compiler/strategy.py#L15-L38)).

Sources: [src/naughty/__init__.py#L1-L123](../src/naughty/__init__.py#L1-L123), [src/naughty/__init__.py#L155-L256](../src/naughty/__init__.py#L155-L256), [README.md#L1-L14](../README.md#L1-L14), [src/naughty/compiler/strategy.py#L1-L38](../src/naughty/compiler/strategy.py#L1-L38)

## End-to-End Flow

A strategy moves through four stages:

| Stage | Key symbols | Location |
| --- | --- | --- |
| 1. Author DSL | `Strategy`, `Universe`, `Order`, `PriceRule`, `strategy` (template decorator), expression leaves (`close`, `oi`, `premium`, `funding`), `.cs.*` operators | [src/naughty/__init__.py#L78-L113](../src/naughty/__init__.py#L78-L113) |
| 2. Static plan | `StrategyPlan`, `SlotSpec`, `_SlotBuilder` (CSE DAG interner), `UniverseSelectExpr` | [src/naughty/strategy/plan.py#L151-L430](../src/naughty/strategy/plan.py#L151-L430) |
| 3. Compile | `compile_strategy`, `NaughtyStrategy`, `NaughtyStrategyConfig`, `CompiledTape`, `BarrierFSM`, `LifecycleFSM`, `RebalancerFSM`, `RiskGuard` | [src/naughty/compiler/__init__.py#L3-L77](../src/naughty/compiler/__init__.py#L3-L77) |
| 4. Execute | `run` / `sweep` (`BacktestResult`, `SweepResult`), `paper` / `signal_feed` / `live` (`LiveResult`) | [src/naughty/runner/__init__.py#L20-L36](../src/naughty/runner/__init__.py#L20-L36), [src/naughty/live/__init__.py#L13-L23](../src/naughty/live/__init__.py#L13-L23) |

`Strategy.inspect(timeframe=...)` returns a frozen `StrategyPlan` carrying the topologically sorted flat-slot CSE IR (`slots`), the referenced/tradable/reference-only symbol sets, `required_streams`, `min_resolution`, per-timeframe warmup, the Mode A/Mode B root slot indices and compile-time `warnings` ([src/naughty/strategy/plan.py#L226-L285](../src/naughty/strategy/plan.py#L226-L285)). This static validation step is intended to run *before* any data is loaded; adapters attached with `.use(...)` are checked against `required_streams` and resolution capability and raise `CompilationError` on gaps ([.agents/skills/naughty/SKILL.md#L16-L23](../.agents/skills/naughty/SKILL.md#L16-L23), [src/naughty/strategy/plan.py#L27-L45](../src/naughty/strategy/plan.py#L27-L45)).

Sources: [src/naughty/strategy/plan.py#L151-L430](../src/naughty/strategy/plan.py#L151-L430), [src/naughty/compiler/__init__.py#L3-L77](../src/naughty/compiler/__init__.py#L3-L77), [src/naughty/runner/__init__.py#L1-L40](../src/naughty/runner/__init__.py#L1-L40), [src/naughty/live/__init__.py#L1-L48](../src/naughty/live/__init__.py#L1-L48), [.agents/skills/naughty/SKILL.md#L16-L23](../.agents/skills/naughty/SKILL.md#L16-L23)

## Sub-Topics

### Getting Started and the CLI

The project requires Python `>= 3.15` and `uv` ([README.md#L16-L33](../README.md#L16-L33)). A `naughty` console entrypoint scaffolds projects (`naughty init`, `--skill-only`) and drives the whole lifecycle: `backtest`, `sweep`, `validate`, `run dry|paper|signal-feed|live`, `ps`/`list`, `logs`, `report`, `halt`, `resume`, `flatten`, `stop`, `ops` ([README.md#L35-L62](../README.md#L35-L62), [src/naughty/cli.py](../src/naughty/cli.py)).

For details, see [Getting Started and the CLI](./1.1-getting-started-and-cli.md).

Sources: [README.md#L16-L62](../README.md#L16-L62), [src/naughty/cli.py](../src/naughty/cli.py)

### Package Layout and Public API

`src/naughty/__init__.py` declares every public symbol through lazy re-exports and installs a `_NaughtyModule` subclass that blocks submodule objects from shadowing same-named re-exports (`funding`, `live`, `strategy`) under PEP 810 lazy imports ([src/naughty/__init__.py#L125-L141](../src/naughty/__init__.py#L125-L141)). `__version__` is resolved on demand via `importlib.metadata` with a fallback ([src/naughty/__init__.py#L144-L152](../src/naughty/__init__.py#L144-L152)). Subpackages map one-to-one onto pipeline stages: `expr`/`ta`/`cs`/`streams` (DSL), `strategy` (builder + plan), `compiler` (runtime), `adapters` (data), `runner` (backtests), `live`, `validation`.

For details, see [Package Layout and Public API](./1.2-package-layout-and-public-api.md).

Sources: [src/naughty/__init__.py#L12-L152](../src/naughty/__init__.py#L12-L152)

### Core Concepts: Causality, Mode A vs Mode B

Every node is a frozen, immutable AST dataclass and all evaluation is strictly causal — no look-ahead. `StrategyPlan.mode` selects between **Mode A** (discrete long/short entry/exit signals with directional stops, take-profits, trailing stops and scale-outs, executed by `_ModeAExecutor`/`LifecycleFSM`) and **Mode B** (continuous portfolio weights rebalanced by `_ModeBExecutor`/`RebalancerFSM`), visible in the mutually exclusive root slot sets of the plan ([src/naughty/strategy/plan.py#L231](../src/naughty/strategy/plan.py#L231), [src/naughty/strategy/plan.py#L247-L275](../src/naughty/strategy/plan.py#L247-L275), [src/naughty/compiler/__init__.py#L7-L27](../src/naughty/compiler/__init__.py#L7-L27)). Point-in-time universes are modelled by `Universe` + `UniverseSelectExpr` with two-phase liveness, and bar-freshness semantics are split across three distinct leaves — `listing_age` (monotonic seasoning), `active_age` (contiguous active bars, resets on gaps) and `stale_bars` (consecutive forward-filled bars) ([src/naughty/strategy/plan.py#L151-L207](../src/naughty/strategy/plan.py#L151-L207), [src/naughty/__init__.py#L28-L42](../src/naughty/__init__.py#L28-L42), [.agents/skills/naughty/SKILL.md#L35-L38](../.agents/skills/naughty/SKILL.md#L35-L38)).

For details, see [Core Concepts: Causality, Mode A vs Mode B](./1.3-core-concepts-causality-mode-a-vs-mode-b.md).

Sources: [src/naughty/strategy/plan.py#L151-L275](../src/naughty/strategy/plan.py#L151-L275), [src/naughty/compiler/__init__.py#L7-L27](../src/naughty/compiler/__init__.py#L7-L27), [src/naughty/__init__.py#L23-L47](../src/naughty/__init__.py#L23-L47), [.agents/skills/naughty/SKILL.md#L35-L38](../.agents/skills/naughty/SKILL.md#L35-L38)

## Where to Go Next

- Expression layer and indicators: [Section 2](./2-expression-dsl.md) (`naughty.expr`, `naughty.ta`, `naughty.cs`, `naughty.streams`) — exports at [src/naughty/__init__.py#L23-L113](../src/naughty/__init__.py#L23-L113)
- Strategy authoring and plans: [Section 3](./3-strategy-authoring.md) — [src/naughty/strategy/plan.py#L226-L285](../src/naughty/strategy/plan.py#L226-L285)
- Compiler/OMS internals: [Section 4](./4-compiler-and-execution-engine.md) — [src/naughty/compiler/__init__.py#L3-L77](../src/naughty/compiler/__init__.py#L3-L77)
- Adapters: [Section 5](./5-data-adapters.md) — [src/naughty/__init__.py#L13-L21](../src/naughty/__init__.py#L13-L21)
- Backtesting and results: [Section 6](./6-backtesting-and-results.md) — [src/naughty/runner/__init__.py#L6-L39](../src/naughty/runner/__init__.py#L6-L39)
- Validation suite: [Section 7](./7-validation-and-robustness.md) — [src/naughty/__init__.py#L114-L123](../src/naughty/__init__.py#L114-L123)
- Live/paper trading: [Section 8](./8-live-and-paper-trading.md) — [src/naughty/live/__init__.py#L1-L48](../src/naughty/live/__init__.py#L1-L48)

Sources: [src/naughty/__init__.py#L13-L123](../src/naughty/__init__.py#L13-L123), [src/naughty/strategy/plan.py#L226-L285](../src/naughty/strategy/plan.py#L226-L285), [src/naughty/compiler/__init__.py#L3-L77](../src/naughty/compiler/__init__.py#L3-L77), [src/naughty/runner/__init__.py#L6-L39](../src/naughty/runner/__init__.py#L6-L39), [src/naughty/live/__init__.py#L1-L48](../src/naughty/live/__init__.py#L1-L48)
