# naughty

**Declarative, strictly causal, statically typed Python 3.15 DSL that compiles directly into native [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) (`v2.0.0rc10` Rust/PyO3) `Strategy` instances.**

`naughty` (`import naughty as nt`) lets you express single-asset setups, multi-timeframe filters, cross-sectional factor portfolios, and multi-leg stat-arb spreads as immutable typed ASTs—run 10-line backtests and parallel sweeps on `BacktestEngine`, then deploy the **exact same compiled `Strategy` object** to a live `LiveNode` with zero rewrite or research-to-live drift.

- **One Strategy, Research to Live:** Compiles to `nautilus_trader.trading.Strategy` + serializable `NaughtyStrategyConfig` (`on_save` / `on_load` state persistence, live bar hydration, `reduce_only` safety).
- **Zero-Lookahead 5D Grammar:** Orthogonal syntax for per-symbol time windows, stateful latches (`nt.hold`), closed higher-timeframe bars (`.tf("4h")`), reference assets (`.on("BTCUSDT")` / `close["BTCUSDT"]`), and universe-masked cross-sections (`.cs.*`).
- **Two Explicit Execution Modes:** **Mode A** discrete trade lifecycles (`.long` / `.short` + `.size`, limit/stop entries, dynamic ATR/pct brackets) and **Mode B** continuous target weights (`.weights`, two-phase reduce-then-increase margin-safe rebalancer).
- **Flat-Tape Runtime & Static Safety:** Toposorted expressions lower to a pre-allocated NumPy `float64` / `bool_` flat-slot execution tape with `NaN`-gated Rust/Cython indicators and 100% clean `ty` + `ruff` checking.

---

## Requirements & Installation

Requires **Python `>= 3.15`** and **[`uv`](https://docs.astral.sh/uv/)**.

> [!NOTE]
> `naughty` targets `nautilus-trader >= 2.0.0rc10`, so `pyproject.toml` sets `[tool.uv] prerelease = "allow"` (or pass `--prerelease=allow` on the `uv` CLI).

```bash
git clone https://github.com/voladelta/naughty.git
cd naughty
uv sync
```

To add `naughty` to an existing Python `>= 3.15` project managed by `uv`:

```toml
# pyproject.toml
[project]
requires-python = ">=3.15"
dependencies = ["naughty @ git+https://github.com/voladelta/naughty.git"]

[tool.uv]
prerelease = "allow"
```

---

## Quickstart & Strategy Examples

### 1. 10-Line Quickstart (Mode A Momentum)

```python
import naughty as nt
from naughty.ta import sma

fast, slow = sma(20), sma(50)
strat = (
    nt.Strategy("sma_momentum")
    .long(enter=fast.crosses_above(slow), exit=fast.crosses_below(slow))
    .size(pct_equity=0.25)
    .stop_loss(pct=0.03)
    .take_profit(pct=0.08)
)
result = nt.run(strat, data=bars, timeframe="1h", venue="BINANCE_PERP")
print(result.summary())
```

`nt.run(...)` accepts a Polars/Pandas `DataFrame`, `dict[symbol, DataFrame]`, Parquet file path, or Nautilus `ParquetDataCatalog`. Venue presets include `"BINANCE_PERP"`, `"BINANCE_SPOT"`, `"BYBIT_PERP"`, `"EQUITY"`, `"NASDAQ"`, and `"NYSE"`, with fee overrides via `nt.Fees(maker=nt.bps(2), taker=nt.bps(4))`.

### 2. Parameterized Multi-Timeframe Strategy & Parallel Sweep

`@nt.strategy` uses standard `typing.Annotated` sweep metadata so static type checkers (`ty`, `pyright`, `mypy`) validate parameters as concrete scalars while `nt.sweep(...)` expands and filters the grid in the parent process before worker dispatch:

```python
from typing import Annotated

import naughty as nt
from naughty.ta import atr, close, ema, rsi, sma


@nt.strategy
def momentum_pullback(
    fast_n: Annotated[int, nt.Range(10, 40, 5)] = 20,
    slow_n: Annotated[int, nt.Range(40, 120, 10)] = 50,
) -> nt.Strategy:
    fast, slow = sma(fast_n), sma(slow_n)
    trend_4h = (close > ema(200)).tf("4h")  # steps strictly on closed 4h bars

    return (
        nt.Strategy("momentum_pullback")
        .long(
            enter=nt.all_of(trend_4h, fast > slow, rsi(14) < 65),
            exit=fast.crosses_below(slow),
            order=nt.Order.limit(at=close - 0.5 * atr(14), post_only=True, expire="3b"),
            reenter="on_reset",
            on_opposite="ignore",
        )
        .size(risk_pct=0.01, max_gross=2.0)  # risks 1% of equity using stop distance
        .stop_loss(offset=atr(14) * 2.0, sl_anchor="fill_price")
        .take_profit(offset=atr(14) * 5.0)
        .max_hold("48b")
        .watch(fast=fast, slow=slow)
    )


# Single run with structured diagnostics & aligned watched telemetry frame
res = nt.run(momentum_pullback(20, 50), data=bars, timeframe="1h", capital=100_000)
diag = res.diagnose()  # dict: sharpe, calmar, max_drawdown, fee_drag_pct, stop_hit_rate, ...
watched = res.watched()  # Polars DataFrame aligned on (ts_event, symbol)

# Parallel parameter sweep filtered in parent before worker execution
grid = nt.sweep(
    momentum_pullback,
    data=bars,
    timeframe="1h",
    where=lambda p: p.fast_n < p.slow_n,
)
best = grid.best(metric="sharpe")
leaderboard = grid.to_polars()
```

### 3. Multi-Asset Cross-Sectional Factor Portfolio (Mode B)

Cross-sectional `.cs.*` transforms automatically mask out `NaN` warmups and instruments excluded by `.universe(where=...)` (assigning excluded symbols target weight `0.0`). At each rebalance, Mode B executes **Phase 1 exposure-reducing orders first** (`reduce_only=True`) before sizing **Phase 2 exposure-increasing orders** against realized free margin:

```python
import naughty as nt
from naughty.ta import close, volume

liquid = ((close * volume).sma(20) > 10_000_000).tf("1d")
alpha = -(close.ret(5) / close.ret_vol(20))

cs_reversion = (
    nt.Strategy("cs_reversion")
    .universe(where=liquid)
    .weights(
        alpha.cs.winsorize(0.05).cs.zscore().cs.demean().cs.scale(gross=1.0, max_abs=0.08),
        every="4h",
        drift=0.02,
    )
    .stop_loss(pct=0.06, ref="rebalance_px", cooldown="next_rebalance")
)

res = nt.run(cs_reversion, data=universe_bars, timeframe="1h", venue="BINANCE_PERP")
```

### 4. Multi-Leg Dynamic-Beta Stat-Arb Spread

Pair and basket strategies combine leaf symbol bindings (`close["ETHUSDT"]`), rolling OLS hedge ratios (`rolling_beta`), stateful SR-latches (`nt.hold`), exhaustive piecewise branching (`nt.when(...).otherwise(...)`), and atomic basket drift triggers (`drift_mode="basket_max"`):

```python
import naughty as nt
from naughty.ta import close, rolling_beta

eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
beta = rolling_beta(eth_ret, btc_ret, 60)
z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(60)

long_spread = nt.hold(enter=z < -2.0, exit=z > -0.2, on_conflict="exit")
short_spread = nt.hold(enter=z > 2.0, exit=z < 0.2, on_conflict="exit")
side = nt.when(long_spread, 1.0).when(short_spread, -1.0).otherwise(0.0)

pair_arb = (
    nt.Strategy("eth_btc_statarb")
    .weights(
        {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side},
        drift=0.03,
        drift_mode="basket_max",  # rebalance all legs atomically when max leg drift >= 3%
    )
    .watch(beta=beta, z=z, side=side)
)
```

### 5. Custom `@nt.indicator` Escape Hatch & Live `LiveNode` Deployment

`@nt.indicator` wraps any pure NumPy rolling function into a `NaN`-gated DSL node, decoupling the slice `window` from `warmup` (`int`, parameter name `str`, or `Callable`) and composing seamlessly with `.tf()`, `.on()`, and `.cs.*`. Calling `.compile(...)` emits a native `nautilus_trader.trading.Strategy` ready for a Nautilus v2 `LiveNode`:

```python
import numpy as np
from nautilus_trader.live import LiveNode

import naughty as nt
from naughty.ta import atr, close, high, low


@nt.indicator(window="period", warmup=lambda period: period * 2)
def hl_efficiency(h: np.ndarray, l_: np.ndarray, c: np.ndarray, period: int = 20) -> float:
    span = float(np.max(h) - np.min(l_))
    return 0.0 if span == 0.0 else float(abs(c[-1] - c[0]) / span)


regime_strat = (
    nt.Strategy("live_efficiency_breakout")
    .long(
        enter=nt.all_of(
            hl_efficiency(high, low, close, period=20).tf("4h") > 0.55,
            close > high.max(20).lag(1),
        ),
        exit=close < low.min(10).lag(1),
    )
    .size(risk_pct=0.01)
    .stop_loss(offset=atr(14) * 2.0)
)

# Static pre-flight validation without loading market data (CSE slots, warmup by TF, OMS rules)
plan = regime_strat.inspect(
    timeframe="1h",
    instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
)

# Compile directly into a native NautilusTrader Strategy instance
live_strategy = regime_strat.compile(
    instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
    timeframe="1h",
    missing_bar="ffill",
    sync_grace_ms=250,
)

# Attach to your configured Nautilus v2 LiveNode
node = LiveNode.build("live", config=node_config)
node.add_strategy(live_strategy)
```

---

## Core Invariants & Architecture

```mermaid
flowchart LR
    A["StrategyTemplate / Strategy & Typed Expr AST"] --> B["Static Validator & Scoped CSE (.inspect)"]
    B --> C["Flat-Slot Execution Tape + NaN Gates"]
    C --> D["Synchronized ts_event Barrier (BarrierFSM)"]
    D --> E["Explicit Enum Intent FSM (Mode A / Mode B)"]
    E --> F["Nautilus OrderFactory & Async OMS"]
```

1. **Polars-Style Immutability & Scoped CSE:** Every `Expr[T]` node and `Strategy` builder method returns a new frozen `@dataclass(frozen=True, slots=True)` object (no post-build mutation). Identical subtrees are deduplicated via Common Subexpression Elimination keyed by `(node_hash, symbol_scope, tf_scope)`, keeping per-symbol universe state, `.on("SYM")` singletons, and `.cs.*` cross-sectional barriers strictly isolated.
2. **One Decimal Ratio Scale (`0.0` to `1.0`):** Every percentage, portfolio weight, return, drift threshold, quantile, and fee uses standard decimals (`0.03` = 3%, `0.25` = 25%, `nt.bps(4)` = `0.0004`). Mixing `0..100` and `0..1` is banned across the entire API.
3. **Explicit Price Disambiguation (`pct=` vs `offset=` vs `at=`):** Stops, targets, trailing stops, and limit/stop orders require an explicit keyword—`pct=0.03` (fraction of reference price), `offset=atr(14) * 2.0` (quote distance), or `at=low.min(10)` (exact price level).
4. **Strict `Expr[float]` vs `Expr[bool]` Typing:** `Expr.__bool__` unconditionally raises `TypeError` at AST build time, immediately catching accidental Python `and`, `or`, `not`, or `if expr:`. Arithmetic on booleans raises `InvalidExprError`; combine conditions with `nt.all_of(...)`, `nt.any_of(...)`, `nt.not_(...)` and convert explicitly via `.as_float()` or `nt.when(...).otherwise(...)`.
5. **Causal 5D Grammar & Synchronized `ts_event` Barrier:** `.lag(n)` requires `n >= 1`; `.tf("4h")` evaluates strictly on closed higher-timeframe bars (rejecting nested or sub-base `.tf()`); `BarrierFSM` coalesces coincident multi-asset/multi-TF bar arrivals at `ts_event` before evaluating intents once—guaranteeing subscription-order invariance and zero backward lookahead.
6. **Explicit `Enum` + `match/case` FSMs over a Flat-Slot Tape:** Runtime execution evaluates a toposorted flat-slot tape over contiguous NumPy `float64`/`bool_` buffers (zero per-bar AST recursion or dict lookups) and drives Nautilus OMS orders via explicit `enum.Enum` + `match/case` state machines (`BarrierFSM`, Mode A `LifecycleFSM`, Mode B `RebalancerFSM`).

### Module Layout (`src/naughty/`)

| Module | Responsibility |
| :--- | :--- |
| `expr.py` | Frozen `Expr[float]` / `Expr[bool]` AST, `TypeError` `__bool__`, `all_of`, `any_of`, `not_`, `when`, `hold`, `bps`, `.as_float()`, `.lag()`, `.tf()`, `.on()`, scoped CSE |
| `ta.py` | Bar fields (`open_`, `high`, `low`, `close`, `volume` + `field["SYM"]`), `NaN`-gated Nautilus indicators (`sma`, `ema`, `rsi`, `atr`, `adx`, `bbands`, `macd`, `stoch`), rolling stats (`ret`, `ret_vol`, `std`, `zscore`, `min`, `max`, `rolling_beta`), `@indicator` UDFs |
| `cs.py` | `NaN`-safe, universe-masked cross-sectional operators (`Expr[float].cs`: `rank`, `zscore`, `demean`, `winsorize`, `top`, `bottom`, `scale`) |
| `strategy.py` | Immutable `Strategy`, `@strategy` -> `StrategyTemplate`, `Range` / `Choice`, `Order`, sizing/bracket specs, `.watch()`, static `.inspect()` validator |
| `compiler.py` | Compiles `Strategy` into `nautilus_trader.trading.Strategy` + `NaughtyStrategyConfig` (flat-slot tape, `BarrierFSM`, `LifecycleFSM`, `RebalancerFSM`, `on_save` / `on_load`) |
| `runner.py` | `nt.run()`, parent-filtered `nt.sweep()`, Polars/Pandas/Parquet/Catalog adapters, venue presets & `Fees`, `BacktestResult` (`.summary()`, `.diagnose()`, `.watched()`) |

---

## Using with Coding Agents (`SKILL.md`)

`naughty` ships a bundled AI Agent Skill at `.agents/skills/naughty/SKILL.md` (with full compiler and OMS semantics in `.agents/skills/naughty/references/spec.md`) designed to give coding and quant agents the exact workflow, static `.inspect()` guardrails, ratio/price invariants, and API signatures needed to author and iterate on strategies without hallucinated syntax.

- **Inside this workspace:** Antigravity and compatible coding agents that scan `.agents/skills/` discover the `naughty` skill automatically when this repository is open.
- **Global installation (for external strategy repos):** Copy or symlink `.agents/skills/naughty` into your agent's global skills directory:

```bash
# Antigravity global skills directory
ln -s "$(pwd)/.agents/skills/naughty" ~/.gemini/antigravity/skills/naughty

# Generic .agents global skills directory
ln -s "$(pwd)/.agents/skills/naughty" ~/.agents/skills/naughty
```

---

## Development & Verification

Run the test suite, linter, formatter check, and static type checker via `uv`:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```
