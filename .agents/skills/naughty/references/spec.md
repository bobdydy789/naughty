# `naughty` — Declarative DSL & Compiler Specification for NautilusTrader (v2.1)

`naughty` (`import naughty as nt`) is a thin, strictly causal, statically typed, immutable Python 3.15 DSL that compiles declarative trading expressions and execution rules directly into native `nautilus_trader.trading.Strategy` (`v2.0.0rc10`) instances. The exact same compiled strategy runs in `BacktestEngine` (research/sweeps) and `LiveNode` (live trading).

---

## 1. Core Design Invariants

1. **Immutability Everywhere (Polars-style):** Every `Expr[T]` node and every `Strategy` builder method (`.long()`, `.short()`, `.size()`, `.weights()`, `.stop_loss()`) returns a new frozen instance (`Strategy` exposes no post-build `.with_params()` mutation; parameterized sweeps instantiate concrete strategies via `@nt.strategy` -> `StrategyTemplate.build(...)`). Structurally identical expressions are automatically deduplicated via **Common Subexpression Elimination (CSE)** keyed by `(node_hash, symbol_scope, tf_scope)`, keeping per-symbol universe state, singleton `.on("SYM")` state, and cross-sectional `.cs` barrier nodes strictly isolated.
2. **One Ratio Scale (`0.0` to `1.0`):** Every percentage, weight, return, drift threshold, fee, and quantile across the library uses standard decimals (`0.03` = 3%, `0.25` = 25%, `nt.bps(4)` = `0.0004` via pure helper `nt.bps(x: float | int) -> float` returning `x * 1e-4`). Mixing `0..100` (`pct=3.0`) and `0..1` (`weight=0.25`) is banned to prevent 100x unit bugs.
3. **Explicit Price Semantics (`pct=` vs `offset=` vs `at=`):** Stops, targets, trails, and limit/stop orders never guess whether an expression is a percentage, a price distance, or an absolute price level:
   - `pct=0.03` or `pct=close.ret_vol(20) * 2.0` → relative fraction of reference/entry price.
   - `offset=atr(14) * 2.0` → signed distance in quote currency (`entry ∓ offset`).
   - `at=low.min(10)` → exact structural price level (not supported on `.trailing_stop()`).
4. **Type-Safe `Expr[float]` vs `Expr[bool]`:**
   - Every AST node is a `@dataclass(frozen=True, slots=True)` carrying both static generic type (`Expr[float]` or `Expr[bool]`) and runtime `dtype` (`ExprDType.FLOAT` or `ExprDType.BOOL`).
   - `Expr.__bool__` unconditionally raises `TypeError`, immediately catching accidental Python `and`, `or`, `not`, or `if expr:` at AST build time.
   - Arithmetic operators (`+`, `-`, `*`, `/`, `**`, unary `-`) accept **only** `Expr[float] | float | int` (`bool_a - bool_b` or `0.5 * bool_a` raises `InvalidExprError`). Logical operators (`nt.all_of`, `nt.any_of`, `nt.not_`, `&`, `|`, `~`) accept **only** `Expr[bool] | bool`.
   - Converting booleans to floats requires explicit `expr.as_float()` (`True -> 1.0`, `False -> 0.0`) or exhaustive conditional branching `nt.when(cond, val).when(...).otherwise(default)`.
5. **Causal & Precedence-Safe by Construction:**
   - `expr.lag(steps)` requires `int >= 1` at AST construction time (`steps <= 0` raises `InvalidExprError`).
   - Multi-timeframe `expr.tf("4h")` and reference-asset `expr.on("BTCUSDT")` use chainable methods rather than `@` or compound `[]`, eliminating Python operator-precedence traps. `expr.tf("4h")` steps strictly on **closed** `"4h"` bars; nested `.tf()` and sub-base `.tf()` (`tf < timeframe`) raise `InvalidExprError`. Weekly (`"1w"`, `"<N>w"`) boundaries align consistently to **ISO Monday `00:00 UTC`** (`1970-01-05T00:00:00Z`).
   - Synchronized `ts_event` coalescing updates all coincident bar feeds before evaluating intents once per timestamp, making multi-timeframe and multi-asset execution 100% invariant to subscription order.
6. **No Implicit State Machines:** Every runtime state machine—`BarrierFSM` (`BarrierPhase` `ts_event` sync barrier), Mode A `LifecycleFSM` (`LifecycleState` + `UnfilledTerminationOutcome` for entry/fill/OCO/OTO/closing/lockout), and Mode B `RebalancerFSM` (`RebalancePhase` + `StopCooldownState` for idle/phase-1-reducing/phase-2-increasing and per-leg stop cooldown)—uses explicit `enum.Enum` states, `@dataclass(slots=True)` context structs, and exhaustive `match / case` transition handlers—never scattered boolean flags.
7. **Flat-Tape Runtime & Strict Static Tooling:** `compiler.py` lowers the toposorted DAG into a **pre-compiled flat slot execution tape** (`CompiledTape` / `CompiledSubTape`) operating over contiguous pre-allocated NumPy `float64` / `bool_` arrays (zero per-bar AST recursion or `dict`/string lookups on the hot path). All modules enforce 100% clean `ty check` and strict `ruff check` / `ruff format` compliance on Python 3.15.

---

## 2. Architecture & Compilation Pipeline

```mermaid
flowchart LR
    A["StrategyTemplate / Strategy & Typed Expr AST"] --> B["Static Validator & Scoped CSE (.inspect)"]
    B --> C["Flat Slot Execution Tape + NaN Gates"]
    C --> D["Synchronized ts_event Barrier (BarrierFSM)"]
    D --> E["Explicit Enum Intent FSM (LifecycleFSM / RebalancerFSM)"]
    E --> F["Nautilus OrderFactory & Async OMS"]
```

### Module Layout (`src/naughty/` — 6 Orthogonal Modules)

| Module | Responsibility |
| :--- | :--- |
| `src/naughty/expr.py` | `@dataclass(frozen=True, slots=True)` `Expr[float]` / `Expr[bool]` AST, `TypeError` `__bool__`, typed math/logical dunders, `all_of`, `any_of`, `not_`, `when`, `hold`, `bps`, `.as_float()`, `.lag()`, `.tf()`, `.on()`, scoped CSE keys |
| `src/naughty/ta.py` | Leaf bar fields (`open_`, `high`, `low`, `close`, `volume` + leaf `field["SYM"]` alias), Nautilus Cython/Rust indicator bindings (`sma`, `ema`, `rsi`, `atr`, `adx`, named-struct `bbands`, `macd`, `stoch`), rolling stats (`ret`, `ret_vol`, `std`, `zscore`, `rolling_min`/`lowest`, `rolling_max`/`highest`, `rolling_beta`), `@indicator` UDF decorator |
| `src/naughty/cs.py` | `NaN`-safe, universe-masked cross-sectional ops (`Expr[float].cs`: `rank`, `zscore`, `demean`, `winsorize`, `top`, `bottom`, `scale`) |
| `src/naughty/strategy.py` | Immutable `Strategy`, `@strategy` -> `StrategyTemplate`, `Range` (inclusive `stop`) / `Choice` (`Annotated` sweep metadata), `Order`, sizing/risk specs, `.watch()`, static `.inspect(timeframe=..., instruments=...)` validator |
| `src/naughty/compiler.py` | Compiles `Strategy` into `NaughtyStrategy(nautilus_trader.trading.Strategy)` + `NaughtyStrategyConfig` (flat slot execution tape over contiguous `float64`/`bool_` buffers, selective HTF subscriptions, `NaN`-gated indicator hydration, explicit `Enum` + `match/case` `BarrierFSM` / `LifecycleFSM` / `RebalancerFSM`, live `request_bars` hydration, `on_save`/`on_load`) |
| `src/naughty/runner.py` | `nt.run()`, parent-filtered `nt.sweep()`, Polars/Pandas/Parquet/`ParquetDataCatalog` adapters, ISO-aligned closed-bar HTF resampling, venue/instrument presets (including multi-currency `BINANCE_SPOT` cash MTM), `BacktestResult` & `SweepResult` |

---

## 3. The 5D Expression Grammar & Core Semantics

Every market dimension has a distinct, non-overlapping syntax:

| Dimension | Syntax | Examples |
| :--- | :--- | :--- |
| **1. Time (per symbol)** | Functions / methods (`window: int`) | `sma(20)`, `rsi(14).ema(5)`, `close.ret(5)`, `close.ret_vol(20)`, `x.zscore(60)`, `close.lag(1)` |
| **2. Transitions & Memory** | Stateful temporal helpers | `fast.crosses_above(slow)`, `fast.crosses_below(slow)`, `nt.hold(enter=..., exit=..., on_conflict="exit")` |
| **3. Timeframe** | `.tf("<tf>")` | `(close > ema(200)).tf("4h")`, `atr(14).tf("1d")`, `sma(10).tf("1w")` |
| **4. Reference Asset** | `.on("<symbol>")` (or leaf `field["<symbol>"]`) | `close.on("BTCUSDT")`, `close["BTCUSDT"]`, `(close > ema(200)).on("BTCUSDT").tf("4h")` |
| **5. Cross-Section** | `.cs.*` | `x.cs.rank(pct=True)`, `x.cs.zscore()`, `x.cs.demean()`, `x.cs.top(5)`, `x.cs.scale(gross=1.0, max_abs=0.08)` |

### Scoping, Typing & `ta` Contracts

- **Timeframe Scoping (`.tf()` & Selective HTF Subscriptions):**
  - `expr.tf("<tf>")` (`"<N><s|m|h|d|w>"`) evaluates the entire `expr` sub-DAG on closed `"<tf>"` bars and holds its latest value across base-`timeframe` steps.
  - Wrapping `.tf()` around a subtree that already contains a `.tf()` node (nested `.tf()`) or specifying `<tf>` finer than the execution `timeframe` (sub-base `.tf()`, e.g., `.tf("5m")` when `timeframe="1h"`) raises `InvalidExprError` in `.inspect()` / `.compile()`.
  - Weekly timeframes (`"1w"`, `"<N>w"`, `tf_ns % 604_800_000_000_000 == 0`) align bucket closes and coincidence checks to **ISO Monday `00:00 UTC`** (`(ts_event - 4 * 86_400_000_000_000) % tf_ns == 0`, anchored to `1970-01-05T00:00:00Z`).
  - `CompiledSubTape.sym_indices` tracks which symbols actually appear in each HTF sub-tape: e.g., `(close > ema(200)).on("BTCUSDT").tf("4h")` subscribes, expects at the sync barrier, and steps `"4h"` **only** for `BTCUSDT`, not for every universe instrument.
- **Symbol Scoping (`.on()` & leaf `["SYM"]`):** `expr.on("<symbol>")` binds all unbound leaf bar fields in `expr` to `"<symbol>"`, leaving inner nodes that were already bound (e.g., `close["BTCUSDT"]` inside `(close / close["BTCUSDT"]).on("ETHUSDT")`) intact. Re-binding an already fully bound expression (`close.on("BTCUSDT").on("ETHUSDT")`) raises `InvalidExprError`. Leaf bar fields (`open_`, `high`, `low`, `close`, `volume`) support `close["BTCUSDT"]` as shorthand for `close.on("BTCUSDT")`; compound `Expr`s do **not** define `__getitem__`.
- **Boolean Combinators & `NaN` Comparisons:** Prefer `nt.all_of(*conds)`, `nt.any_of(*conds)`, and `nt.not_(cond)` over raw `&`/`|`/`~` when combining comparisons so Python's tighter bitwise precedence (`a > 1 & b < 2`) can never misfire. Any comparison (`<`, `<=`, `>`, `>=`, `==`, `!=`) with a `NaN` operand evaluates to `False`, keeping `Expr[bool]` strictly two-valued (`True` / `False`).
- **Crosses & `nt.hold`:**
  - `a.crosses_above(b)` (resp. `crosses_below`) evaluates to `True` at step $t$ iff `a[t-1], b[t-1], a[t], b[t]` are all finite (`not NaN`) and `a[t-1] <= b[t-1] and a[t] > b[t]` (resp. `>=` and `<`), stepping on its enclosing `.tf()` clock (`NaN -> finite` warmup transitions never fire).
  - `nt.hold(enter: Expr[bool] | bool, exit: Expr[bool] | bool, *, on_conflict: Literal["exit", "enter"] = "exit") -> HoldExpr` is an SR-latch initialized to `False` that steps on its enclosing `.tf()` clock. Upstream `NaN` comparisons evaluate to `False` both during and after warmup. Simultaneous `enter=True` and `exit=True` resolves via `on_conflict` (default `"exit"` -> `False`).
- **Piecewise Branching (`nt.when`):** `nt.when(c1, v1).when(c2, v2).otherwise(default) -> WhenExpr[T]` evaluates branches top-to-bottom (first `True` wins). `.otherwise(...)` is required to finalize into an `Expr[T]`, and all branch values must share the same `dtype`.
- **Disambiguated `naughty.ta` & Multi-Output Structs:**
  - Single-series indicators exist both as `Expr[float]` methods (`x.sma(20)`, `x.ema(20)`, `x.rsi(14)`, `x.min(10)`, `x.max(10)`) and top-level functions defaulting `source=close` (`sma(20)`, `ema(200)`, `rsi(14)`, `rolling_min(10)`/`lowest(10)`, `rolling_max(10)`/`highest(10)`); OHLC indicators (`atr(14)`, `adx(14)`, `stoch(14, 3)`) implicitly bind `(high, low, close)` of the enclosing scope.
  - `x.ret(n: int = 1, *, log: bool = False) -> Expr[float]`: `n`-bar simple return `x / x.lag(n) - 1.0` (`log=False`) or log return `(x / x.lag(n)).log()` (`log=True`), `n >= 1`.
  - `x.ret_vol(n: int, *, log: bool = False) -> Expr[float]`: rolling **per-bar** (unannualized) sample standard deviation (`ddof=1`, `n >= 2`, warmup = `n + 1` bars) of 1-bar returns `x.ret(1, log=log)`. `x.std(n)` and `x.zscore(n)` compute rolling sample std (`ddof=1`, `n >= 2`) and `(x - x.sma(n)) / x.std(n)` on raw `x` (`NaN` if `std == 0`). `y.rolling_beta(x, n)` (or `rolling_beta(y, x, window)`) computes rolling OLS slope $\text{Cov}_n(y, x) / \text{Var}_n(x)$ (`ddof=1`, `n >= 2`; `NaN` if $\text{Var}_n(x) == 0$).
  - Multi-output indicators return frozen `NamedTuple` structs backed by a single CSE node (and exposing `.on(sym)` and `.tf(tf)` convenience methods): `bb = bbands(20, 2.0)` → `BBandsOutput(upper, mid, lower, width)`; `m = macd(12, 26, 9)` → `MacdOutput(line, signal, hist)` (`x.macd(fast_period=12, slow_period=26, signal_period=9)`); `st = stoch(14, 3)` → `StochOutput(k, d)`.

> [!IMPORTANT]
> Cross-sectional `.cs` operations exclude uninitialized (`NaN`) instruments and instruments where `.universe(where=...)` evaluates to `False` (or listed in `exclude=(...)`). Excluded instruments receive target weight `0.0`.

---

## 4. Strategy Specification Surface

`@nt.strategy` decorates a typed Python function—using `typing.Annotated[T, nt.Range(start, stop, step=1) | nt.Choice(*options)] = default` (**`nt.Range.stop` is inclusive**) so `ty` validates parameters as concrete scalars—and returns a `StrategyTemplate`. Calling `template(...)` or `template.build(...)` binds concrete Python values and produces an immutable `nt.Strategy` with **two mutually exclusive intent modes** (enforced by `.inspect()`):

### Mode A: Discrete Trade Lifecycle (`.long` / `.short` + `.size`)
Designed for setups with asymmetric entry/exit conditions, limit/stop entries, and protective brackets. Quantity is computed **once at entry** and held without drift-churn until `exit`, `max_hold`, or a risk stop triggers.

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
    trend_4h = (close > ema(200)).tf("4h")

    return (
        nt.Strategy("momentum_pullback")
        .long(
            enter=nt.all_of(trend_4h, fast > slow, rsi(14) < 65),
            exit=fast.crosses_below(slow),
            order=nt.Order.limit(at=close - 0.5 * atr(14), post_only=True, expire="3b"),
            reenter="on_reset",  # "on_reset" | "immediate"
            on_opposite="ignore",  # "ignore" | "reverse" if .short(...) is also defined
        )
        .size(risk_pct=0.01, max_gross=2.0)  # risks 1% of equity based on stop_loss distance
        .stop_loss(offset=atr(14) * 2.0, sl_anchor="fill_price")
        .take_profit(offset=atr(14) * 5.0)
        .max_hold("48b")
        .watch(fast=fast, slow=slow)
    )
```

**Supported `.size(...)` policies for Mode A:**
- `pct_equity=0.25` — fixed fraction of mark-to-market portfolio equity per trade (capped by `max_gross` / `max_leverage`).
- `risk_pct=0.01` — volatility/stop-adjusted sizing (statically requires `.stop_loss(...)`).
- `equal_weight=True, max_slots=5, max_gross=1.0, rank_by=expr` — multi-asset slot sizing (`max_gross / max_slots` per slot). When simultaneous new `enter` signals exceed open slots, candidates are ranked descending by `rank_by: Expr[float]` (ties broken deterministically by `InstrumentId`); `.inspect()` requires `rank_by` whenever `max_slots` is used on a multi-asset strategy.

### Mode B: Continuous Target Weights (`.weights`)
Designed for cross-sectional factor portfolios, vol-targeting, and multi-leg stat-arb spreads. Rebalances on schedule `every=` (default: every base `timeframe` bar; `"1w"` aligns to ISO Monday `00:00 UTC`) when drift exceeds `drift`, executing **reduce/close orders before increase/open orders** to free live margin.

```python
# 1. Cross-sectional dollar-neutral factor portfolio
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

# 2. Multi-leg dynamic-beta pair using stateful `hold` + explicit `when`
eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
beta = eth_ret.rolling_beta(btc_ret, 60)
z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(60)

long_spread = nt.hold(enter=z < -2.0, exit=z > -0.2, on_conflict="exit")
short_spread = nt.hold(enter=z > 2.0, exit=z < 0.2, on_conflict="exit")
side = nt.when(long_spread, 1.0).when(short_spread, -1.0).otherwise(0.0)

pair_arb = nt.Strategy("eth_btc_statarb").weights(
    {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side},
    drift=0.03,
    drift_mode="basket_max",  # atomic multi-leg rebalance when max leg drift >= 0.03
)
```

### Structured Telemetry (`.watch(**named_exprs)`)
`.watch(fast=fast, slow=slow)` records named `Expr[float] | Expr[bool]` values at every synchronized base-`timeframe` step without altering trading behavior. Backtests expose watched series as an aligned `(ts_event, symbol)` Polars DataFrame via `res.watched()`; live `LiveNode` instances publish structured telemetry events on the Nautilus `MessageBus`.

---

## 5. Runtime, Sync Barrier & Nautilus OMS Contract

### 5.1 Synchronized `ts_event` Barrier (`BarrierFSM`, `missing_bar`, Flush & Watermark)
- **Missing-Bar Policy (`missing_bar: Literal["ffill", "skip"] = "ffill"`):**
  - `"ffill"` (default): if an initialized instrument emits no bar at an expected `ts_event` close, the barrier synthesizes a carry-forward bar (`open = high = low = close = prev_close`, `volume = 0.0`) so multi-asset/multi-TF state never deadlocks; instruments with no prior close remain `NaN`.
  - `"skip"`: feeds missing a bar at `ts_event` do not step their per-symbol indicators and emit `NaN` into `.cs` or multi-leg expressions for that step (excluding the symbol from `.cs` and suppressing rebalance of any `dict` basket referencing it).
- **Deterministic Flush & `SimulatedExchange` Fill Semantics (Zero Lookahead):**
  - **`BacktestEngine`:** `BarrierFSM` buffers incoming `on_bar` updates at `ts_event` (expecting only symbols referenced by each active timeframe's `CompiledSubTape.sym_indices`, with `"1w"` aligned to ISO Monday `00:00 UTC`) and flushes immediately once all expected feeds for `ts_event` arrive, or schedules a one-shot fallback alert at `ts_event + 1` so all coincident `Bar` events at `ts_event` drain before updating higher-TF/universe slots and evaluating intents once. Market orders submitted at bar close (`ts_event`) never fill backward into the already-elapsed bar's historical open/high/low.
  - **Live `LiveNode`:** Flushes immediately when all expected feeds for `ts_event` arrive, or when the wall-clock alert anchored to the **first received bar** for `ts_event` (`first_arrival_ns + sync_grace_ms * 1_000_000`, default `250ms`) fires—preventing premature `ffill` flushes if venue WebSocket delivery lags >250ms past bar close, while bounding inter-symbol arrival skew. Late bars arriving after a flushed watermark increment `late_bars` and log a warning without double-firing intents for `ts_event`.

### 5.2 Mode A OMS State Machine (`LifecycleFSM` & `UnfilledTerminationOutcome`)
- **Precedence & Conflict Rules:**
  - **Same-bar `exit` > `enter`:** If an open position's `exit` (or `max_hold`) and `enter` are both `True` on the same step, `exit` wins unconditionally and no new entry is placed on that bar.
  - **Opposite-side signals (`on_opposite: Literal["ignore", "reverse"] = "ignore"`):** Mode A enforces `OmsType.NETTING` per `(strategy_id, instrument_id)`. When an opposite side's `enter` fires while a position is open, `"ignore"` drops the opposite signal; `"reverse"` cancels resting protective orders, submits a `reduce_only=True` market close (`LifecycleState.REVERSING`), and submits the opposite entry upon flat confirmation. Simultaneous `long.enter & short.enter` while flat enters neither and increments `conflict_skips`.
- **Brackets (`sl_anchor`), Single-Leg OTO, Partial Fills & `reduce_only=True`:**
  - `sl_anchor="fill_price"` (default): evaluates and **freezes** dynamic `offset=` / `pct=` / `at=` risk values (`FrozenRiskSpec`) at entry-order submission time, submits the entry order standalone, and on `OrderFilled` (including partial fills) spawns or resizes a venue OCO (`ContingencyType.OCO`) SL/TP pair (or standalone single SL/TP leg) anchored to `avg_px_open ∓ frozen_distance` with `reduce_only=True`. If a partially filled limit/stop entry expires or cancels, the unfilled entry remainder terminates while the filled slice keeps its resized protective orders.
  - `sl_anchor="limit_price"`: anchored to the entry limit/stop price (`reduce_only=True` on exit legs; statically rejected by `.inspect()` if `order` is `Order.market()`). When **both** SL and TP are configured, submits an atomic `order_factory.bracket(...)`. When **only SL or only TP** is configured, submits a 2-order `ContingencyType.OTO` list `[oto_entry, oto_child]` (`oto_entry` with `contingency_type=ContingencyType.OTO, linked_order_ids=[child_cid]`; `oto_child` with `parent_order_id=entry_cid, reduce_only=True`). If a partially filled `limit_price` entry expires or cancels, resting `LIMIT_PRICE` protective orders are resized down to `filled_qty` (`UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION`).
  - **Trailing stops (`.trailing_stop(pct=... | offset=...)`):** Uses native venue `TRAILING_STOP_MARKET` (`reduce_only=True`) or bar-driven `ModifyOrder` ratcheting of the resting stop price.
  - **In-flight race & close-rejection recovery:** Every exit order carries `reduce_only=True`. Signal `exit` / `max_hold` cancels resting protective orders before submitting a `reduce_only=True` market close. `on_order_rejected`, `on_order_denied`, `on_order_canceled`, and `on_order_expired` all route through `LifecycleFSM.on_order_terminated_unfilled(...) -> UnfilledTerminationOutcome`: if an `exit_order_id` in `EXITING` or `REVERSING` terminates unfilled while `net_position != 0`, the FSM transitions back to `OPEN_PROTECTED` (clearing `exit_order_id` and restoring protective orders) so the next evaluation step retries closing cleanly without wedging; rejected/denied `sl_order_id` / `tp_order_id` / `trail_order_id` references are likewise cleared immediately.
- **Dual-Side Lockout (`reenter="on_reset"`) vs Unfilled Orders:** `reenter="on_reset"` engages `FLAT_LOCKOUT` **only after a filled position closes**, locking out `lockout_side` until that side's `enter` evaluates to `False` (immediately clearing lockout and evaluating new entries on the same bar `enter` turns `False`, while allowing immediate opposite-side `enter` even while `lockout_side` remains locked out). Unfilled `OrderRejected` / `OrderDenied` / `expire` events (`filled_qty == 0`) return to `FLAT_READY` without lockout.
- **Duration Literals (`expire=` & `max_hold=`):** `"<N>b"` (`N >= 1`, e.g., `"3b"`, `"48b"`) counts elapsed base-`timeframe` evaluation steps for that instrument. `"<N><s|m|h|d|w>"` (e.g., `"3h"`, `"2d"`) measures wall-clock duration from submission/fill `ts_event`.

### 5.3 Mode B OMS State Machine (`RebalancerFSM`)
- **Two-Phase Async Reduce-Then-Increase Rebalancer:**
  - **Phase 1 (`RebalancePhase.REDUCING`):** Submits all exposure-reducing deltas (`|w_target| < |w_actual|`, plus close-to-zero legs of sign flips) with `reduce_only=True`.
  - **Phase 2 (`RebalancePhase.INCREASING`):** Dispatched **only after** all Phase 1 orders reach terminal states (`OrderFilled`, `OrderCanceled`, `OrderRejected`, `OrderDenied`, `OrderExpired`) or `rebalance_timeout_ms` (default `5_000ms` live), sizing increases against realized free margin/cash. If a new `every=` rebalance arrives while a prior cycle is in-flight, stale open rebalance orders are canceled before starting the new cycle.
- **Quantization & Dust Suppression:** Target deltas are quantized toward zero via `instrument.make_qty(...)` (prices via `instrument.make_price(...)`). Orders with `qty < instrument.min_quantity` or notional `< instrument.min_notional` are suppressed as dust (`dust_skips` counter, except full `reduce_only` closes), preventing micro-order churn near `drift`.
- **Basket Drift & Dict-Mode Validation:** `drift_mode: Literal["per_leg", "basket_max", "basket_l1"]` defaults to `"per_leg"` for cross-sectional `Expr` weights and `"basket_max"` for `dict` multi-leg weights (rebalancing **all** legs atomically when $\max_i |w_{\text{target},i} - w_{\text{actual},i}| \ge \text{drift}$, or $\sum_i |\Delta w_i| \ge \text{drift}$ for `"basket_l1"`). `.inspect()` statically rejects unbound leaf bar fields and `.cs.*` operators inside `dict` weight expressions (`InvalidExprError`).
- **Emergency `.stop_loss(pct=..., *, ref="rebalance_px" | "avg_entry", cooldown="next_rebalance" | "on_sign_flip")`:**
  - Evaluated in-process against incoming closed bars: `ref="rebalance_px"` (default) measures adverse excursion from the leg's mark price at the latest executed rebalance (or initial entry fill); `ref="avg_entry"` uses position `avg_px_open`.
  - Upon breach, submits an immediate `reduce_only=True` market close for that leg and holds weight `0.0` until the next scheduled `every=` boundary (`cooldown="next_rebalance"`, default) or until `w_target` crosses `0.0` / flips sign (`cooldown="on_sign_flip"`).

### 5.4 Nautilus Integration: Spot Cash MTM, `NaN`-Gating, Live Hydration & Persistence
- **Unified `timeframe=` & Explicit `instruments=` Mapping:** `nt.run()`, `nt.sweep()`, `strat.compile()`, and `nt.compile_strategy()` uniformly use `timeframe: str`. `instruments` accepts `Mapping[str, str | InstrumentId]` (e.g., `{"BTCUSDT": "BTCUSDT-PERP.BINANCE"}`) or `Sequence[str | InstrumentId]` when aliases match `instrument_id.symbol.value` unambiguously. All `instruments` form the tradable universe unless restricted via `.universe(...)` or Mode B `dict` keys, while any extra `.on("SYM")` aliases subscribe as read-only reference bar feeds.
- **Margin vs Multi-Currency Spot `AccountType.CASH` Equity:**
  - For margin venues (`"BINANCE_PERP"`, `"BYBIT_PERP"`, `"EQUITY"`), portfolio `equity` equals `account.balance_total(base_ccy) + portfolio.unrealized_pnls(base_ccy)`.
  - For spot cash venues (`"BINANCE_SPOT"`, `"BINANCE"`, or `VenueSpec(..., account_type=AccountType.CASH)`), `runner.py` registers the venue with `base_currency=None` (seeding initial quote-currency cash) so multi-currency `CurrencyPair`s (`BTCUSDT.BINANCE`) trade natively without single-currency errors, and both `compiler.py` and `runner.py` compute mark-to-market `equity` as quote-currency cash balance plus $\sum_i \text{net\_position}_i \times \text{unit\_notional}_i(\text{mark\_px}_i)$.
- **`NaN`-Gating & Ring Buffers:** Native Nautilus Cython/Rust indicators (`SMA`, `EMA`, `RSI`, `ATR`, `BollingerBands`, `MACD`, `Stochastics`) are guarded by `math.isfinite` on all inputs before updating—preventing permanent `NaN` state poisoning—and output `NaN` until `indicator.initialized`. Windowed operators (`.lag`, `.ret`, `.ret_vol`, `.std`, `.zscore`, `.min`, `.max`, `.rolling_beta`, `@nt.indicator`) maintain pre-allocated `float64` `RingBuffer`s per `(symbol_scope, tf_scope)`.
- **Live Clock Detection, `request_bars` Warmup Hydration & `on_save` / `on_load`:**
  - `NaughtyStrategy` detects live execution via `NaughtyStrategyConfig.is_live` (exposed on `nt.compile_strategy(..., is_live: bool | None = None)`), `LiveClock` vs `TestClock` inspection, and O(1) virtual-clock capability checks (zero busy-wait).
  - When `is_live=True`, `on_start()` calls `self.request_bars(bt)` before `self.subscribe_bars(bt)` for every subscribed `BarType`; `on_historical_bars` / `on_historical_data` hydrate sub-tape indicators in chronological order without emitting live orders (and preserve restored `on_load()` `nt.hold` latches).
  - `on_save()` / `on_load()` persist FSM contexts (`LifecycleContext`, `RebalancerContext`), `nt.hold` latches, lockout flags, Mode B stop `cooldown` / `rebalance_px` state, and `"<N>b"` bar counters across live restarts, reconciled against `cache.positions_open()` and `cache.orders_open()`.

---

## 6. Custom Indicators, Static Validation & Execution API

### Escape Hatch (`@nt.indicator`)
Decouples rolling slice `window` from `warmup` (`warmup >= window`, defaulting to `window`; each accepts `int`, parameter name `str`, or `Callable`), supports single- or multi-series `np.ndarray` inputs (`NaN`-gated automatically via `StreamingUdf`), and composes with `.tf()`, `.on()`, and `.cs.*`:

```python
import numpy as np
import naughty as nt
from naughty.ta import close, high, low


@nt.indicator(window="period", warmup="period")
def hurst(x: np.ndarray, period: int = 30) -> float: ...


@nt.indicator(window="period", warmup=lambda period: period * 2)
def hl_efficiency(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 20) -> float:
    span = float(np.sum(h - l))
    return abs(float(c[-1] - c[0])) / span if span > 0.0 else 0.0


regime = (hurst(close, period=40) > 0.55).tf("4h")
```

### Static Introspection (`strat.inspect(timeframe=None, instruments=None)`)
Validates and returns a structured `StrategyPlan` **without loading market data** (and automatically re-runs with full context inside `.compile()`, `nt.run()`, and `nt.sweep()`):
- Deduplicated `(node_hash, symbol_scope, tf_scope)` CSE `SlotSpec`s and flat execution tape order.
- Required `referenced_symbols`, `timeframes`, and exact `warmup_by_tf`.
- Compile-time checks: rejects `lag <= 0`, nested `.tf()`, sub-base `.tf()`, conflicting `.on()`, `Expr[bool]` arithmetic, combining Mode A and Mode B, `risk_pct` without `stop_loss`, `sl_anchor="limit_price"` on market orders, multi-asset `max_slots` without `rank_by`, unbound leaves or `.cs.*` inside `dict` weights, ambiguous/missing `instruments` aliases, and `expire="0b"`; populates `plan.warnings` when Mode A `enter` has `nt.hold` as its root under `reenter="on_reset"`.

### Backtest, Sweep & Live Compilation

```python
# 1. Single backtest (accepts Polars/Pandas DataFrames, dict[symbol, df | path], Parquet paths, or ParquetDataCatalog)
res = nt.run(
    momentum_pullback(),  # StrategyTemplate() / .build() -> frozen nt.Strategy
    data=bars,
    timeframe="1h",
    missing_bar="ffill",
    capital=100_000.0,
    venue="BINANCE_PERP",  # BINANCE_PERP | BINANCE_SPOT | BYBIT_PERP | EQUITY | VenueSpec
    fees=nt.Fees(maker=nt.bps(2), taker=nt.bps(4)),
)
print(res.summary())  # human-readable performance table
diag = res.diagnose()  # metrics + stop_hits, tp_hits, trail_hits, rebalances, dust_skips, ...
watched_df = res.watched()  # aligned (ts_event, symbol) Polars DataFrame of .watch(...) expressions

# 2. Parallel parameter sweep (grid expansion + `where` filtering run in parent process before worker dispatch)
grid = nt.sweep(
    momentum_pullback,
    data=bars,
    timeframe="1h",
    where=lambda p: p.fast_n < p.slow_n,
)
best_res = grid.best(metric="sharpe")
df_grid = grid.to_polars(sort_by="sharpe")

# 3. Direct compilation to native NautilusTrader Strategy + NaughtyStrategyConfig for live TradingNode
live_strategy = momentum_pullback.build(fast_n=15, slow_n=60).compile(
    instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
    timeframe="1h",
    missing_bar="ffill",
    sync_grace_ms=250,
)
```
