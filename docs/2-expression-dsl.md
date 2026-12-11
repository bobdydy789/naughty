# Expression DSL

<details>
<summary>Relevant source files</summary>

- [src/naughty/_templates/project/AGENTS.md.tmpl](../src/naughty/_templates/project/AGENTS.md.tmpl)
- [src/naughty/expr/__init__.py](../src/naughty/expr/__init__.py)
- [src/naughty/runner/__init__.py](../src/naughty/runner/__init__.py)
- [src/naughty/streams.py](../src/naughty/streams.py)

</details>

The expression layer is the authoring surface of `naughty`: strategies are written as immutable, statically typed expression DAGs that the compiler later turns into vectorized tape evaluation. Everything in this section builds on one base class, `Expr[T: (float, bool)]`, defined in [src/naughty/expr/ast.py#L269-L297](../src/naughty/expr/ast.py#L269-L297) which is a frozen, slotted dataclass with `eq=False` so that `==` / `!=` can be overloaded to *build AST nodes* instead of comparing them.

## Type System: `Expr[float]` vs `Expr[bool]`

Every node reports an `ExprDType` of `FLOAT` or `BOOL` ([src/naughty/expr/ast.py#L28-L33](../src/naughty/expr/ast.py#L28-L33)), and dtype is enforced at construction time rather than at evaluation. `BinaryExpr.__post_init__` rejects arithmetic/ordered comparisons on bool operands and logical `and`/`or` on float operands ([src/naughty/expr/ast.py#L1003-L1026](../src/naughty/expr/ast.py#L1003-L1026)), while `UnaryExpr` applies the same rule to `neg`/`abs`/`log` vs `not`/`as_float` ([src/naughty/expr/ast.py#L968-L989](../src/naughty/expr/ast.py#L968-L989)). Helpers `require_float_expr` / `require_bool_expr` raise `InvalidExprError` with the offending node ([src/naughty/expr/ast.py#L102-L113](../src/naughty/expr/ast.py#L102-L113)).

Because an `Expr` is not a value, `Expr.__bool__` raises `TypeError` and points the author at `nt.all_of`, `nt.any_of`, `nt.not_`, or the `&`, `|`, `~` operators ([src/naughty/expr/ast.py#L293-L297](../src/naughty/expr/ast.py#L293-L297)). The same guidance appears in the project agent runbook ([src/naughty/_templates/project/AGENTS.md.tmpl#L48](../src/naughty/_templates/project/AGENTS.md.tmpl#L48)).

Structural identity (not value identity) powers CSE: `__hash__` folds type-exact, NaN-safe field keys ([src/naughty/expr/ast.py#L299-L309](../src/naughty/expr/ast.py#L299-L309), [src/naughty/expr/ast.py#L163-L179](../src/naughty/expr/ast.py#L163-L179)), `structural_eq` compares without invoking `__bool__` ([src/naughty/expr/ast.py#L311-L323](../src/naughty/expr/ast.py#L311-L323), [src/naughty/expr/ast.py#L182-L200](../src/naughty/expr/ast.py#L182-L200)), and `cse_key()` returns an `ExprKey` usable as a dict key ([src/naughty/expr/ast.py#L325-L327](../src/naughty/expr/ast.py#L325-L327)). `ScopedExprKey` adds symbol / timeframe scope to that key ([src/naughty/expr/ast.py#L230-L241](../src/naughty/expr/ast.py#L230-L241)).

Sources: [src/naughty/expr/ast.py#L28-L33](../src/naughty/expr/ast.py#L28-L33), [src/naughty/expr/ast.py#L102-L113](../src/naughty/expr/ast.py#L102-L113), [src/naughty/expr/ast.py#L163-L200](../src/naughty/expr/ast.py#L163-L200), [src/naughty/expr/ast.py#L230-L241](../src/naughty/expr/ast.py#L230-L241), [src/naughty/expr/ast.py#L269-L327](../src/naughty/expr/ast.py#L269-L327), [src/naughty/expr/ast.py#L968-L1026](../src/naughty/expr/ast.py#L968-L1026), [src/naughty/_templates/project/AGENTS.md.tmpl#L48](../src/naughty/_templates/project/AGENTS.md.tmpl#L48)

## Layer Map

Sources: [src/naughty/expr/__init__.py#L1-L97](../src/naughty/expr/__init__.py#L1-L97), [src/naughty/expr/ast.py#L84-L99](../src/naughty/expr/ast.py#L84-L99), [src/naughty/ta/__init__.py#L1-L80](../src/naughty/ta/__init__.py#L1-L80), [src/naughty/cs.py#L1-L45](../src/naughty/cs.py#L1-L45), [src/naughty/streams.py#L1-L91](../src/naughty/streams.py#L1-L91)

`naughty.ta` and `naughty.cs` are *plugins* to the AST, not dependencies of it: `register_ta_method` / `register_ta_methods` populate a `_TA_DISPATCH` table ([src/naughty/expr/ast.py#L84-L91](../src/naughty/expr/ast.py#L84-L91)) consumed by `Expr._call_ta`, which lazily imports `naughty.ta.builders` on first use ([src/naughty/expr/ast.py#L484-L494](../src/naughty/expr/ast.py#L484-L494)); `register_cs_factory` installs the `.cs` namespace constructor ([src/naughty/expr/ast.py#L94-L99](../src/naughty/expr/ast.py#L94-L99), [src/naughty/expr/ast.py#L620-L624](../src/naughty/expr/ast.py#L620-L624)).

## Leaves: Bars, Streams and Bar State

Leaf nodes derive from `_SymbolLeafExpr`, which carries an optional `symbol` and implements `.on('SYM')` / `leaf['SYM']` rebinding ([src/naughty/expr/ast.py#L843-L874](../src/naughty/expr/ast.py#L843-L874)). The OHLCV leaves `open_`, `high`, `low`, `close`, `volume` are module-level `BarField` singletons ([src/naughty/expr/ast.py#L877-L897](../src/naughty/expr/ast.py#L877-L897)). Auxiliary float64 feeds use `StreamField`, whose `required_streams()` reports any non-OHLCV name so the planner knows what data to request ([src/naughty/expr/ast.py#L900-L913](../src/naughty/expr/ast.py#L900-L913)). `stream(name, symbol)` dispatches to whichever of the two is appropriate ([src/naughty/expr/ast.py#L953-L958](../src/naughty/expr/ast.py#L953-L958)).

Standard auxiliary leaves (`oi`, `premium`, `funding`, `mark_px`, `spread`, `buy_vol`, `l1_depth_usd`, `liq_buy_usd`, `force_cancels`, …) are pre-instantiated in [src/naughty/streams.py#L77-L90](../src/naughty/streams.py#L77-L90) with their resample aggregation semantics (`last` / `sum` / `mean`) declared in `AUX_RESAMPLE_AGG` ([src/naughty/streams.py#L22-L74](../src/naughty/streams.py#L22-L74)). Causality / liveness leaves `stale_bars`, `active_age`, `listing_age` are `BarStateExpr` nodes ([src/naughty/expr/ast.py#L916-L950](../src/naughty/expr/ast.py#L916-L950)). For units, adapter plumbing and funding modelling, see [Market Data Streams and Funding](./2.5-market-data-streams-and-funding.md).

Sources: [src/naughty/expr/ast.py#L843-L958](../src/naughty/expr/ast.py#L843-L958), [src/naughty/streams.py#L20-L90](../src/naughty/streams.py#L20-L90)

## Combinators

Scalars are lifted to `LiteralExpr` via `as_expr` ([src/naughty/expr/ast.py#L764-L808](../src/naughty/expr/ast.py#L764-L808)). Operator overloads build `BinaryExpr`/`UnaryExpr` for arithmetic ([src/naughty/expr/ast.py#L652-L680](../src/naughty/expr/ast.py#L652-L680)), comparisons ([src/naughty/expr/ast.py#L700-L743](../src/naughty/expr/ast.py#L700-L743)) and logic ([src/naughty/expr/ast.py#L747-L761](../src/naughty/expr/ast.py#L747-L761)).

| DSL entry point | Node | Semantics |
| --- | --- | --- |
| `all_of` / `any_of` / `not_` | `BinaryExpr`, `UnaryExpr` | precedence-safe boolean folds [src/naughty/expr/ast.py#L1362-L1374](../src/naughty/expr/ast.py#L1362-L1374) |
| `when(...).otherwise(...)` | `WhenBuilder` → `WhenExpr` | piecewise, dtype-checked fallback [src/naughty/expr/ast.py#L1300-L1312](../src/naughty/expr/ast.py#L1300-L1312), [src/naughty/expr/ast.py#L1377-L1387](../src/naughty/expr/ast.py#L1377-L1387) |
| `hold(enter, exit)` | `HoldExpr` | SR-latch, `on_conflict` = EXIT/ENTER [src/naughty/expr/ast.py#L1128-L1149](../src/naughty/expr/ast.py#L1128-L1149), [src/naughty/expr/ast.py#L1390-L1407](../src/naughty/expr/ast.py#L1390-L1407) |
| `cooldown(src, bars)` | `CooldownExpr` | refractory suppression for `bars - 1` steps [src/naughty/expr/ast.py#L1152-L1168](../src/naughty/expr/ast.py#L1152-L1168) |
| `value_when(src, cond, reset=)` | `ValueWhenExpr` | causal O(1) float latch, NaN-initialized [src/naughty/expr/ast.py#L1171-L1180](../src/naughty/expr/ast.py#L1171-L1180), [src/naughty/expr/ast.py#L1415-L1432](../src/naughty/expr/ast.py#L1415-L1432) |
| `.lag(n)` | `LagExpr` | strict backward shift, contributes `intrinsic_warmup` [src/naughty/expr/ast.py#L1078-L1098](../src/naughty/expr/ast.py#L1078-L1098) |
| `.crosses_above/.crosses_below` | `CrossExpr` | two-step finite crossover [src/naughty/expr/ast.py#L1101-L1125](../src/naughty/expr/ast.py#L1101-L1125) |
| `.clip(lower, upper)` | `ClipExpr` | validated scalar clamp [src/naughty/expr/ast.py#L1036-L1068](../src/naughty/expr/ast.py#L1036-L1068) |
| `.tf("4h")` | `TimeframeExpr` | evaluate on closed higher-TF bars; nesting forbidden [src/naughty/expr/ast.py#L1315-L1340](../src/naughty/expr/ast.py#L1315-L1340) |
| `bps(4)` | `float` | basis points → decimal ratio [src/naughty/expr/ast.py#L1346-L1350](../src/naughty/expr/ast.py#L1346-L1350) |

Each node exposes `children()`, `intrinsic_warmup()` and `is_cs_node()` ([src/naughty/expr/ast.py#L334-L344](../src/naughty/expr/ast.py#L334-L344)); `_subtree_meta` caches the derived subtree facts (`has_unbound_leaves`, `has_cs_node`, `has_tf_node`, `referenced_symbols`, `required_streams`) the planner and compiler rely on ([src/naughty/expr/ast.py#L346-L383](../src/naughty/expr/ast.py#L346-L383)). For the full node catalogue, validation rules and the `NaughtyError` / `CompilationError` / `InvalidExprError` hierarchy, see [Expression AST, Validation and Errors](./2.1-expression-ast-validation-and-errors.md).

Sources: [src/naughty/expr/ast.py#L334-L383](../src/naughty/expr/ast.py#L334-L383), [src/naughty/expr/ast.py#L652-L808](../src/naughty/expr/ast.py#L652-L808), [src/naughty/expr/ast.py#L1036-L1180](../src/naughty/expr/ast.py#L1036-L1180), [src/naughty/expr/ast.py#L1300-L1432](../src/naughty/expr/ast.py#L1300-L1432), [src/naughty/expr/__init__.py#L61](../src/naughty/expr/__init__.py#L61)

## Symbol Binding and Timeframes

An expression written with bare leaves is *unbound* and is rebound per symbol by the compiler; `rebind_symbol` structurally rebuilds the node tree, short-circuiting when `has_unbound_leaves()` is false ([src/naughty/expr/ast.py#L385-L396](../src/naughty/expr/ast.py#L385-L396)). `.on('SYM')` additionally refuses to re-scope an already fully bound expression ([src/naughty/expr/ast.py#L398-L409](../src/naughty/expr/ast.py#L398-L409)). Multi-output indicator projections are rebound while preserving their shared CSE root ([src/naughty/expr/ast.py#L132-L160](../src/naughty/expr/ast.py#L132-L160)).

Sources: [src/naughty/expr/ast.py#L132-L160](../src/naughty/expr/ast.py#L132-L160), [src/naughty/expr/ast.py#L385-L409](../src/naughty/expr/ast.py#L385-L409), [src/naughty/expr/ast.py#L1315-L1340](../src/naughty/expr/ast.py#L1315-L1340), [src/naughty/expr/ast.py#L230-L241](../src/naughty/expr/ast.py#L230-L241), [src/naughty/cs.py#L31-L45](../src/naughty/cs.py#L31-L45)

## Indicators (`naughty.ta`)

Indicator methods appear directly on `Expr[float]` (`sma`, `ema`, `ewma`, `rma`, `wma`, `dema`, `hma`, `kama`, `vwma`, `rsi`, `ret`, `ret_vol`, …) and forward through `_call_ta` into the registered dispatch table ([src/naughty/expr/ast.py#L496-L560](../src/naughty/expr/ast.py#L496-L560)). The implementations live in `naughty.ta`: builder functions in `ta/builders.py`, AST nodes such as `SmaExpr`, `RsiExpr`, `AtrExpr`, `MacdNode`/`MacdOutput`, `RollingStatExpr`, `UdfExpr` and the `@indicator` decorator in `ta/nodes.py`, masked rolling statistics in `ta/masked.py`, and incremental evaluators in `ta/streaming.py` ([src/naughty/ta/__init__.py#L1-L80](../src/naughty/ta/__init__.py#L1-L80)). Multi-output indicators use `MultiOutputRoot` + `OutputFieldExpr` so that e.g. MACD line and signal share one computation ([src/naughty/ta/__init__.py#L60-L63](../src/naughty/ta/__init__.py#L60-L63)). For details, see [Technical Indicators (`naughty.ta`)](./2.3-technical-indicators-ta.md).

Sources: [src/naughty/expr/ast.py#L484-L560](../src/naughty/expr/ast.py#L484-L560), [src/naughty/ta/__init__.py#L1-L80](../src/naughty/ta/__init__.py#L1-L80)

## Cross-Sectional Operators (`.cs.*`)

`Expr[float].cs` returns the `CrossSection` namespace through the registered factory, raising `NotImplementedError` if `naughty.cs` is unavailable ([src/naughty/expr/ast.py#L620-L624](../src/naughty/expr/ast.py#L620-L624)). Cross-sectional nodes are `CsExpr`, operating across all valid universe instruments at step `t`, with a deterministic child order `(operand, factor, weight_by, where)` ([src/naughty/cs.py#L64-L70](../src/naughty/cs.py#L64-L70)). The supported operators are enumerated by `CsOp`: `rank`, `zscore`, `demean`, `winsorize`, `top`, `bottom`, `scale`, `sum`, `mean`, `neutralize`, `long_short` ([src/naughty/cs.py#L31-L44](../src/naughty/cs.py#L31-L44)); leg specs accept either integer counts or quantile floats ([src/naughty/cs.py#L47-L61](../src/naughty/cs.py#L47-L61)). Any subtree containing one of these marks `has_cs_node()` true, which the compiler uses to require a universe-wide evaluation pass ([src/naughty/expr/ast.py#L342-L367](../src/naughty/expr/ast.py#L342-L367)). For details, see [Cross-Sectional Operators (`.cs.*`)](./2.4-cross-sectional-operators-cs.md).

Sources: [src/naughty/expr/ast.py#L342-L367](../src/naughty/expr/ast.py#L342-L367), [src/naughty/expr/ast.py#L620-L624](../src/naughty/expr/ast.py#L620-L624), [src/naughty/cs.py#L1-L70](../src/naughty/cs.py#L1-L70)

## Session Clocks and Time

Calendar-aware predicates are separate modules so that timezone handling is testable in isolation: `SessionClockExpr` and `in_session` live in `expr/clock.py` ([src/naughty/expr/__init__.py#L60](../src/naughty/expr/__init__.py#L60), [src/naughty/expr/clock.py#L1-L31](../src/naughty/expr/clock.py#L1-L31)), with DST-aware local-clock kernels and weekday masks imported from `expr/_tz_clock.py` ([src/naughty/expr/clock.py#L13-L23](../src/naughty/expr/clock.py#L13-L23)). Intraday high/low/VWAP-style session aggregates use `SessionRangeNode` / `session_range` from `expr/session.py` ([src/naughty/expr/__init__.py#L62-L68](../src/naughty/expr/__init__.py#L62-L68)). Shared parsers — `parse_clock_time_sec`, `parse_timeframe_ns`, `parse_wall_duration_ns`, `resolve_zoneinfo`, `validate_symbol` — are in `expr/validation.py` ([src/naughty/expr/__init__.py#L69-L81](../src/naughty/expr/__init__.py#L69-L81)). For details, see [Session Clocks and Time Handling](./2.2-session-clocks-and-time-handling.md).

Sources: [src/naughty/expr/__init__.py#L60-L81](../src/naughty/expr/__init__.py#L60-L81), [src/naughty/expr/clock.py#L1-L31](../src/naughty/expr/clock.py#L1-L31)

## Where Expressions Go Next

Expressions are consumed by the `Strategy` builder (entry/exit conditions, sizes, weights, stop rules) and summarized by `StrategyPlan`, which uses `required_streams()` and `referenced_symbols()` to determine data requirements; `naughty.streams` imports `StreamField`/`stream` directly for this purpose ([src/naughty/streams.py#L13-L15](../src/naughty/streams.py#L13-L15)). At compile time, `ExprKey`-based structural dedup lets the tape evaluate each distinct subexpression once.

Sources: [src/naughty/streams.py#L13-L15](../src/naughty/streams.py#L13-L15), [src/naughty/expr/ast.py#L325-L379](../src/naughty/expr/ast.py#L325-L379)
