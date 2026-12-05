---
name: naughty
description: >-
  Author, validate, backtest, parameter-sweep, and compile declarative trading
  strategies using naughty (the type-safe Python 3.15 DSL on NautilusTrader v2).
  Use when writing, refactoring, debugging, optimizing, or deploying single-asset,
  multi-timeframe, cross-sectional factor, or multi-leg spread strategies with naughty.
---

# `naughty` Agent Runbook

`naughty` (`import naughty as nt`) compiles immutable, strictly causal `Expr[float]` / `Expr[bool]` DAGs into native `nautilus_trader` (`v2.0.0rc10`) `Strategy` instances for both `BacktestEngine` and live `LiveNode`.

## 1. Agent Workflow Checklist

1. **Author immutable AST & `Strategy`:** Compose `Expr` nodes and build a frozen `nt.Strategy` or `@nt.strategy` template (`StrategyTemplate`).
2. **Validate statically BEFORE touching data:** Always run `plan = strat.inspect(timeframe="1h", instruments=...)` first. Fix any `InvalidExprError` / `CompilationError` or `plan.warnings` before loading bars.
3. **Execute backtest or sweep:** Run `res = nt.run(strat, data=..., timeframe="1h", ...)` or `grid = nt.sweep(template, data=..., timeframe="1h", where=...)`.
4. **Diagnose & iterate:** Inspect `res.diagnose()` (structured metrics + OMS counters) and `res.watched()` (aligned `(ts_event, symbol)` telemetry) alongside `res.trades()` and `res.equity_curve()`.
5. **Compile for Nautilus v2 `LiveNode`:** Call `strat.compile(instruments=..., timeframe="1h")` (or `nt.compile_strategy(..., is_live=True)`) and register via `LiveNode.build("live", config=...).add_strategy(...)` (`from nautilus_trader.live import LiveNode`, NOT v1 `TradingNode`).

## 2. Non-Negotiable Guardrails

- **Single ratio scale (`0.0..1.0`) everywhere:** `0.03` = 3%, `0.25` = 25%, `nt.bps(4)` = `0.0004`. **NEVER** write `pct=3.0` or `Fees(taker=0.04)` for 4 bps.
- **Explicit price keyword required:** `.stop_loss()`, `.take_profit()`, `nt.Order.limit()`, and `nt.Order.stop()` require **exactly one** of `pct=`, `offset=`, or `at=`. `.trailing_stop()` accepts `pct=` or `offset=` only (no `at=`).
- **Strict `Expr[float]` vs `Expr[bool]`:**
  - `Expr.__bool__` raises `TypeError`: **NEVER** use Python `and`, `or`, `not`, `if expr:`, `min()`, or `max()`.
  - Combine booleans with `nt.all_of(*conds)`, `nt.any_of(*conds)`, `nt.not_(cond)` (avoids bitwise `&`/`|`/`~` precedence bugs like `a > 1 & b < 2`).
  - **NEVER** apply arithmetic (`+`, `-`, `*`, `/`) to `Expr[bool]` (`bool_a - bool_b` raises `InvalidExprError`); convert via `.as_float()` or `nt.when(c1, v1).when(c2, v2).otherwise(default)`.
- **Scoping, causality & `InstrumentId` format:**
  - Use `.tf("4h")` and `.on("BTCUSDT")`. Subscript `close["BTCUSDT"]` is valid **only** on leaf bar fields (`open_`, `high`, `low`, `close`, `volume`), never on compound `Expr`s.
  - **NEVER** use `@ "4h"`, nested `.tf()`, sub-base `.tf()` (`tf < timeframe`), re-binding an already bound `.on()` subtree, or `.lag(n)` with `n < 1`. Weekly `"1w"` aligns to ISO Monday `00:00 UTC`.
  - Whenever passing `instruments=` to `.inspect()`, `.compile()`, or `nt.run()`, values **MUST** be full Nautilus `<SYMBOL>.<VENUE>` IDs (e.g. `{"BTCUSDT": "BTCUSDT-PERP.BINANCE"}` or `["BTCUSDT.BINANCE"]` — **NEVER** bare `["BTCUSDT"]`). Omit `instruments=` in `nt.run`/`nt.sweep` to auto-derive IDs from `data` + `venue=`.
- **Intent modes & parameter templates:**
  - **Mode A** (`.long`/`.short` + `.size`) and **Mode B** (`.weights`) are mutually exclusive.
  - `.size(risk_pct=...)` requires `.stop_loss(...)`; `sl_anchor="limit_price"` requires `Order.limit` or `Order.stop`; multi-asset `max_slots` requires `rank_by=`; Mode B `dict` weights forbid unbound leaves and `.cs.*`.
  - `@nt.strategy` parameters use `Annotated[int, nt.Range(start, stop, step)] = default` (**`stop` is inclusive**) or `nt.Choice(*opts)` and return a `StrategyTemplate`. Build concrete strategies via `tmpl(...)` / `tmpl.build(...)` (`Strategy` has **no** `.with_params()`; note `nt.strategy` is the decorator—import submodule types from `naughty` directly).

## 3. Quick API Reference

| Module | Exact Signatures & Contracts |
| :--- | :--- |
| **`naughty.expr`** (`nt.*`) | Leaves: `open_`, `high`, `low`, `close`, `volume` (support `field["SYM"]`). Helpers: `bps(x) -> float`, `all_of(*conds)`, `any_of(*conds)`, `not_(cond)`, `when(cond, val).when(...).otherwise(default)`, `hold(enter, exit, *, on_conflict="exit" \| "enter")`. `Expr` methods: `.on(sym)`, `.tf(tf)`, `.lag(steps>=1)`, `.as_float()`, `.log()`, `.abs()`, `.clip(lower=None, upper=None)`, `.crosses_above(other)`, `.crosses_below(other)`. |
| **`naughty.ta`** (`from naughty.ta import ...` & `Expr` methods) | `sma(source=close, period=...)`, `ema(source=close, period=...)`, `rsi(source=close, period=14)`, `atr(period=14)`, `adx(period=14)`, `ret(source=close, n=1, *, log=False)`, `ret_vol(source=close, n=..., *, log=False)` (per-bar `ddof=1` return std), `std(source=close, n=...)`, `zscore(source=close, n=...)`, `rolling_min`/`lowest` (method `.min(n)`), `rolling_max`/`highest` (method `.max(n)`), `rolling_beta(y, x, window)` (method `y.rolling_beta(x, n)`). Multi-output `NamedTuple`s (support `.on()`/`.tf()`): `bbands(source=close, period=20, k=2.0) -> BBandsOutput(upper, mid, lower, width)`, `macd(source=close, fast=12, slow=26, signal=9) -> MacdOutput(line, signal, hist)` (method `.macd(fast_period=12, slow_period=26, signal_period=9)`), `stoch(period_k=14, period_d=3) -> StochOutput(k, d)`. UDF: `@nt.indicator(window, warmup=None)` (`int \| str \| Callable`). |
| **`naughty.cs`** (`expr.cs.*`) | Universe-masked, `NaN`-safe cross-sectional ops: `.rank(pct=True)`, `.zscore()`, `.demean()`, `.winsorize(p=0.05)`, `.top(k) -> Expr[bool]`, `.bottom(k) -> Expr[bool]`, `.scale(gross=1.0, max_abs=None)`. |
| **`naughty.strategy`** (`nt.*`) | `Strategy(name="unnamed")`: `.named(name)`, `.universe(*, where=None, exclude=())`, `.long(*, enter, exit, order=Order.market(), reenter="on_reset"\|"immediate", on_opposite="ignore"\|"reverse")`, `.short(...)`, `.size(*, pct_equity=None, risk_pct=None, equal_weight=False, max_slots=None, max_gross=None, max_leverage=None, rank_by=None)`, `.weights(target, *, every=None, drift=0.0, drift_mode="per_leg"\|"basket_max"\|"basket_l1"\|None)`, `.stop_loss(*, pct=None, offset=None, at=None, sl_anchor="fill_price"\|"limit_price", ref="rebalance_px"\|"avg_entry", cooldown="next_rebalance"\|"on_sign_flip")`, `.take_profit(*, pct=None, offset=None, at=None)`, `.trailing_stop(*, pct=None, offset=None)`, `.max_hold(duration)`, `.watch(**exprs)`, `.inspect(timeframe=None, instruments=None) -> StrategyPlan`, `.compile(*, instruments, timeframe, missing_bar="ffill", sync_grace_ms=250, rebalance_timeout_ms=5000, strategy_id=None)` (`nt.compile_strategy(..., is_live=None)` adds `is_live` override). Orders: `Order.market()`, `Order.limit(*, pct=..., offset=..., at=..., post_only=False, expire=None)`, `Order.stop(*, pct=..., offset=..., at=..., expire=None)` (`expire`/`max_hold`: `"<N>b"` bars or `"<N><s\|m\|h\|d\|w>"`). Sweeps: `@nt.strategy(name=None) -> StrategyTemplate` (`.build(...)`, `.expand_grid(where=None)`), `Range(start, stop, step=1)`, `Choice(*options)`. |
| **`naughty.runner`** (`nt.*`) | `nt.run(strategy, *, data, timeframe, instruments=None, symbol=None, missing_bar="ffill"\|"skip", capital=100_000.0, venue="BINANCE_PERP", fees=None, sync_grace_ms=250, rebalance_timeout_ms=5000, bar_timestamps="close"\|"open", fill_model=None) -> BacktestResult`. `nt.sweep(template, *, data, timeframe, where=None, max_workers=None, ...) -> SweepResult` (`.to_polars(sort_by="sharpe", descending=True)`, `.best(metric="sharpe", maximize=None)`). `venue` presets: `"BINANCE_PERP"`, `"BINANCE_SPOT"` (`"BINANCE"`), `"BYBIT_PERP"`, `"EQUITY"` (`"NASDAQ"`, `"NYSE"`), or `VenueSpec(...)`; `Fees(maker=0.0, taker=0.0)`. `BacktestResult`: `.summary() -> str`, `.watched() -> pl.DataFrame`, `.trades() -> pl.DataFrame`, `.equity_curve() -> pl.DataFrame`, `.diagnose() -> dict` with keys: `strategy_name`, `params`, `timeframe`, `initial_capital`, `final_equity`, `total_return`, `cagr`, `sharpe`, `sortino`, `max_drawdown`, `calmar`, `win_rate`, `profit_factor`, `trade_count`, `turnover`, `fee_drag_pct`, `stop_hit_rate`, `stop_hits`, `tp_hits`, `trail_hits`, `max_hold_exits`, `signal_exits`, `rebalances`, `dust_skips`, `conflict_skips`, `late_bars`, `diagnostics`. |

## 4. Canonical Blueprints

### 1) Mode A: Multi-Timeframe Limit Pullback + ATR Risk + Sweep
```python
from typing import Annotated
import naughty as nt
from naughty.ta import atr, close, ema, rsi, sma


@nt.strategy
def momentum_pullback(
    fast_n: Annotated[int, nt.Range(10, 30, 10)] = 10,
    slow_n: Annotated[int, nt.Range(30, 60, 15)] = 30,
) -> nt.Strategy:
    fast, slow = sma(fast_n), sma(slow_n)
    trend_4h = (close > ema(200)).tf("4h")
    return (
        nt.Strategy("momentum_pullback")
        .long(
            enter=nt.all_of(trend_4h, fast > slow, rsi(14) < 65),
            exit=fast.crosses_below(slow),
            order=nt.Order.limit(at=close - 0.5 * atr(14), post_only=True, expire="3b"),
            reenter="on_reset",
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(offset=atr(14) * 2.0, sl_anchor="fill_price")
        .take_profit(offset=atr(14) * 5.0)
        .max_hold("48b")
        .watch(fast=fast, slow=slow)
    )


momentum_pullback().inspect(timeframe="1h", instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"})
grid = nt.sweep(momentum_pullback, data=bars, timeframe="1h", where=lambda p: p.fast_n < p.slow_n)
best = grid.best(metric="sharpe")
```

### 2) Mode B: Cross-Sectional Factor Portfolio
```python
import naughty as nt
from naughty.ta import close, volume

liquid = ((close * volume).sma(20) > 10_000_000).tf("1d")
alpha = -(close.ret(5) / close.ret_vol(20))

cs_rev = (
    nt.Strategy("cs_reversion")
    .universe(where=liquid)
    .weights(
        alpha.cs.winsorize(0.05).cs.zscore().cs.demean().cs.scale(gross=1.0, max_abs=0.08),
        every="4h",
        drift=0.02,
    )
    .stop_loss(pct=0.06, ref="rebalance_px", cooldown="next_rebalance")
)
```

### 3) Mode B: Multi-Leg Dynamic-Beta Stat-Arb (`nt.hold` + `nt.when`)
```python
import naughty as nt
from naughty.ta import close

eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
beta = eth_ret.rolling_beta(btc_ret, 60)
z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(60)

long_sp = nt.hold(enter=z < -2.0, exit=z > -0.2, on_conflict="exit")
short_sp = nt.hold(enter=z > 2.0, exit=z < 0.2, on_conflict="exit")
side = nt.when(long_sp, 1.0).when(short_sp, -1.0).otherwise(0.0)

pair_arb = nt.Strategy("eth_btc_statarb").weights(
    {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side},
    drift=0.03,
    drift_mode="basket_max",
)
```

### 4) Custom `@nt.indicator` Escape Hatch & Live Compilation
```python
import numpy as np
import naughty as nt
from naughty.ta import close, high, low


@nt.indicator(window="period", warmup=lambda period: period * 2)
def hl_efficiency(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 20) -> float:
    span = float(np.sum(h - l))
    return abs(float(c[-1] - c[0])) / span if span > 0.0 else 0.0


eff = hl_efficiency(high, low, close, period=20).tf("4h")
strat = nt.Strategy("eff_breakout").long(enter=eff > 0.35, exit=eff < 0.15).size(pct_equity=0.5)
live_node_strategy = strat.compile(instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"}, timeframe="1h")
```

## 5. Verification & Deep Semantics

Run repository verification inside `/home/this_pc/naughty`:
```bash
uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run ty check
```

For full compiler internals, flat-slot execution tape, `BarrierFSM` (`"1w"` Monday UTC alignment & `sync_grace_ms`), Mode A `LifecycleFSM` (OCO/OTO `sl_anchor="limit_price"`, partial fills, `OrderDenied` recovery), Mode B two-phase `RebalancerFSM`, `BINANCE_SPOT` cash MTM, and live `request_bars` hydration / `on_save` persistence, read [references/spec.md](./references/spec.md).
