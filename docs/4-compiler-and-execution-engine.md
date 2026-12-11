# Compiler and Execution Engine

<details>
<summary>Relevant source files</summary>

- [src/naughty/compiler/__init__.py](../src/naughty/compiler/__init__.py)
- [src/naughty/compiler/strategy.py](../src/naughty/compiler/strategy.py)
- [src/naughty/live/bridge.py](../src/naughty/live/bridge.py)

</details>

`naughty/compiler/` is the bridge between the declarative layer (`Strategy` / `StrategyPlan`) and NautilusTrader v2. Its entry point is `compile_strategy()`, which validates runtime options, resolves a `StrategyPlan` (via `Strategy.inspect()` unless one is passed as `_plan`), builds a `NaughtyStrategyConfig`, and returns a `NaughtyStrategy` — a native `nautilus_trader.trading.Strategy` subclass that the backtest engine, paper node, and live node all run unchanged [src/naughty/compiler/strategy.py#L2037-L2126](../src/naughty/compiler/strategy.py#L2037-L2126), [src/naughty/compiler/strategy.py#L131-L219](../src/naughty/compiler/strategy.py#L131-L219)

The public surface of the package is re-exported lazily from [src/naughty/compiler/__init__.py#L1-L77](../src/naughty/compiler/__init__.py#L1-L77)

Sources: [src/naughty/compiler/strategy.py#L1-L105](../src/naughty/compiler/strategy.py#L1-L105), [src/naughty/compiler/strategy.py#L2037-L2126](../src/naughty/compiler/strategy.py#L2037-L2126), [src/naughty/compiler/__init__.py#L1-L77](../src/naughty/compiler/__init__.py#L1-L77)

## Module map

| Module | Role |
| --- | --- |
| `strategy.py` | `compile_strategy`, `NaughtyStrategyConfig`, `NaughtyStrategy` facade, run-phase FSM, Nautilus hooks [src/naughty/compiler/strategy.py#L1](../src/naughty/compiler/strategy.py#L1) |
| `tape.py` | `_compile_tape` → `CompiledTape`/`CompiledSubTape` flat-slot execution tape, "zero per-bar AST recursion" [src/naughty/compiler/tape.py#L1-L16](../src/naughty/compiler/tape.py#L1-L16) |
| `precompute.py` | `precompute_backtest_tape`, `PrecomputedTapeState` vectorized causal signal precompute [src/naughty/compiler/strategy.py#L70-L75](../src/naughty/compiler/strategy.py#L70-L75) |
| `hydration.py` | warmup ingest, OHLCV row writes, aux-stream cursors, bar freshness [src/naughty/compiler/strategy.py#L52-L60](../src/naughty/compiler/strategy.py#L52-L60) |
| `barrier.py` | `BarrierFSM` multi-timeframe bar synchronizer emitting `FlushBatch` [src/naughty/compiler/strategy.py#L51](../src/naughty/compiler/strategy.py#L51) |
| `lifecycle.py` | `LifecycleFSM`/`LifecycleContext`/`LifecycleState` per-symbol Mode A trade FSM [src/naughty/compiler/__init__.py#L7-L15](../src/naughty/compiler/__init__.py#L7-L15) |
| `oms_mode_a.py` | `_ModeAExecutor` discrete-trade OMS, dynamic targets, scale-out, fill protection [src/naughty/compiler/oms_mode_a.py#L1](../src/naughty/compiler/oms_mode_a.py#L1) |
| `oms_mode_b.py` | `_ModeBExecutor` two-phase sell-before-buy portfolio executor [src/naughty/compiler/oms_mode_b.py#L1](../src/naughty/compiler/oms_mode_b.py#L1) |
| `rebalancer.py` | `RebalancerFSM`, `RebalancePhase`, `LegStopContext`, `StopCooldownState` [src/naughty/compiler/__init__.py#L21-L27](../src/naughty/compiler/__init__.py#L21-L27) |
| `risk.py` | `RiskLimits`, `RiskGuard`, `RiskOnTrip`, `RiskTripRecord` circuit breakers [src/naughty/compiler/__init__.py#L28-L35](../src/naughty/compiler/__init__.py#L28-L35) |
| `invariants.py` | `OmsInvariantError` plus allowed-transition tables such as `MODE_A_ALLOWED_TRANSITIONS` [src/naughty/compiler/invariants.py#L1-L40](../src/naughty/compiler/invariants.py#L1-L40) |
| `valuation.py` | `_PortfolioValuation` equity/mark-price/capital-flow accounting [src/naughty/compiler/strategy.py#L79](../src/naughty/compiler/strategy.py#L79) |
| `persistence.py` | `save_strategy_state`/`load_strategy_state`, `compute_plan_fingerprint`, `reconcile_open_state` [src/naughty/compiler/strategy.py#L64-L69](../src/naughty/compiler/strategy.py#L64-L69) |
| `_primitives.py` | instrument metadata, quantization, bar tuples, bar-type construction [src/naughty/compiler/strategy.py#L40-L50](../src/naughty/compiler/strategy.py#L40-L50) |

Sources: [src/naughty/compiler/__init__.py#L1-L77](../src/naughty/compiler/__init__.py#L1-L77), [src/naughty/compiler/strategy.py#L40-L79](../src/naughty/compiler/strategy.py#L40-L79), [src/naughty/compiler/tape.py#L1-L16](../src/naughty/compiler/tape.py#L1-L16), [src/naughty/compiler/oms_mode_a.py#L1](../src/naughty/compiler/oms_mode_a.py#L1), [src/naughty/compiler/oms_mode_b.py#L1](../src/naughty/compiler/oms_mode_b.py#L1), [src/naughty/compiler/invariants.py#L1-L40](../src/naughty/compiler/invariants.py#L1-L40)

## NaughtyStrategy runtime

`NaughtyStrategy.__init__` requires a fully bound plan (`base_timeframe`, `instrument_map`, `tradable_symbols`), compiles the tape, maps every `(timeframe, symbol)` feed to an external `BarType`, and then calls `_build_runtime_wiring()` to construct the `BarrierFSM`, per-symbol `LifecycleFSM`s, `RebalancerFSM`, `_PortfolioValuation`, and both OMS executors [src/naughty/compiler/strategy.py#L238-L345](../src/naughty/compiler/strategy.py#L238-L345), [src/naughty/compiler/strategy.py#L346-L450](../src/naughty/compiler/strategy.py#L346-L450)

At runtime, `on_bar` feeds bars either through a fast precomputed-row path, a `_single_feed` shortcut, or the general `BarrierFSM.on_bar` path, each yielding `FlushBatch` dispatches [src/naughty/compiler/strategy.py#L1717-L1787](../src/naughty/compiler/strategy.py#L1717-L1787). `naughty_process_flush_batch` steps higher timeframes descending then the base timeframe, and `naughty_finalize_base_step` performs the per-step evaluation: portfolio-model notification, `.watch()` recording, risk-equity evaluation, Mode A or Mode B evaluation, and equity point append [src/naughty/compiler/strategy.py#L1461-L1476](../src/naughty/compiler/strategy.py#L1461-L1476), [src/naughty/compiler/strategy.py#L1395-L1460](../src/naughty/compiler/strategy.py#L1395-L1460) Operational controls live on the same object: `naughty_halt`/`naughty_resume` toggle a `_RunPhase` reduce-only halt, `naughty_emergency_flatten` cancels orders and submits reduce-only closes, and `naughty_add_symbols` hot-adds newly listed instruments by snapshotting state, recompiling the tape, and remapping symbol lanes [src/naughty/compiler/strategy.py#L120-L129](../src/naughty/compiler/strategy.py#L120-L129), [src/naughty/compiler/strategy.py#L562-L600](../src/naughty/compiler/strategy.py#L562-L600), [src/naughty/compiler/strategy.py#L789-L849](../src/naughty/compiler/strategy.py#L789-L849), [src/naughty/compiler/strategy.py#L1026-L1100](../src/naughty/compiler/strategy.py#L1026-L1100)

For details, see [NaughtyStrategy Runtime](./4.1-naughty-strategy-runtime.md), and its children [Tapes, Precompute, Hydration and Valuation](./4.1.1-tapes-precompute-hydration-and-valuation.md) and [Checkpointing and State Persistence](./4.1.2-checkpointing-and-state-persistence.md).

Sources: [src/naughty/compiler/strategy.py#L238-L450](../src/naughty/compiler/strategy.py#L238-L450), [src/naughty/compiler/strategy.py#L1395-L1476](../src/naughty/compiler/strategy.py#L1395-L1476), [src/naughty/compiler/strategy.py#L1717-L1787](../src/naughty/compiler/strategy.py#L1717-L1787), [src/naughty/compiler/strategy.py#L562-L600](../src/naughty/compiler/strategy.py#L562-L600), [src/naughty/compiler/strategy.py#L789-L849](../src/naughty/compiler/strategy.py#L789-L849)

### Per-bar data flow
```mermaid
sequenceDiagram
    participant NT as "NautilusTrader engine"
    participant S as "NaughtyStrategy"
    participant B as "BarrierFSM"
    participant T as "CompiledTape / PrecomputedTapeState"
    participant X as "_ModeAExecutor / _ModeBExecutor"
    NT->>S: "on_bar(bar)"
    S->>B: "on_bar(tf_idx | sym_idx | ts_event | ohlcv)"
    B-->>S: "FlushBatch[]"
    S->>S: "_dispatch_flush_batch(batch | allow_orders)"
    S->>T: "naughty_step_timeframe(htf... | base)"
    S->>S: "naughty_finalize_base_step(ts_event)"
    S->>X: "evaluate(ts_event | precomp | is_live)"
    X->>NT: "submit_order(...)"
    NT-->>S: "on_order_filled / on_position_* "
```

Sources: [src/naughty/compiler/strategy.py#L1700-L1790](../src/naughty/compiler/strategy.py#L1700-L1790), [src/naughty/compiler/strategy.py#L1461-L1476](../src/naughty/compiler/strategy.py#L1461-L1476), [src/naughty/compiler/strategy.py#L1395-L1460](../src/naughty/compiler/strategy.py#L1395-L1460), [src/naughty/compiler/strategy.py#L1865-L1890](../src/naughty/compiler/strategy.py#L1865-L1890), [src/naughty/compiler/strategy.py#L1997-L2035](../src/naughty/compiler/strategy.py#L1997-L2035)

## Order management: Mode A vs Mode B

The compiled plan's `StrategyMode` selects which executor is driven at every base-timeframe step and which event handlers route order/position callbacks [src/naughty/compiler/strategy.py#L1455-L1460](../src/naughty/compiler/strategy.py#L1455-L1460), [src/naughty/compiler/strategy.py#L1865-L1890](../src/naughty/compiler/strategy.py#L1865-L1890)

Mode A (discrete signals) drives one `LifecycleFSM` per tradable symbol through `FLAT_READY`/`ENTRY_WORKING`/`OPEN_PROTECTED`/`EXITING`/`REVERSING`, owning entry orders, bracket contingencies, stops/targets and scale-outs; `_ModeAExecutor` also supplies `cancel_lifecycle_orders`, `spawn_or_resize_fill_protection`, and reduce-only market builders used by halts and flattens [src/naughty/compiler/strategy.py#L415-L430](../src/naughty/compiler/strategy.py#L415-L430), [src/naughty/compiler/strategy.py#L677-L690](../src/naughty/compiler/strategy.py#L677-L690), [src/naughty/compiler/invariants.py#L28-L40](../src/naughty/compiler/invariants.py#L28-L40), [src/naughty/compiler/strategy.py#L1930-L1945](../src/naughty/compiler/strategy.py#L1930-L1945)

Mode B (portfolio weights) runs `_ModeBExecutor` on top of `RebalancerFSM`, with `rebalance_timeout_ms` alerts, stale-position policy and `max_stale` bars derived from the universe spec, plus `_abort_active_rebalance` / `cancel_all_exec_tasks` used by halt and flatten paths [src/naughty/compiler/strategy.py#L431-L450](../src/naughty/compiler/strategy.py#L431-L450), [src/naughty/compiler/strategy.py#L690-L700](../src/naughty/compiler/strategy.py#L690-L700), [src/naughty/compiler/strategy.py#L1824-L1828](../src/naughty/compiler/strategy.py#L1824-L1828)

For details, see [Order Management — Mode A Executor](./4.2-order-management-mode-a-executor.md) and [Order Management — Mode B Executor and Rebalancer](./4.3-order-management-mode-b-executor-and-rebalancer.md).

Sources: [src/naughty/compiler/strategy.py#L415-L450](../src/naughty/compiler/strategy.py#L415-L450), [src/naughty/compiler/strategy.py#L660-L700](../src/naughty/compiler/strategy.py#L660-L700), [src/naughty/compiler/strategy.py#L1455-L1460](../src/naughty/compiler/strategy.py#L1455-L1460), [src/naughty/compiler/strategy.py#L1865-L1890](../src/naughty/compiler/strategy.py#L1865-L1890), [src/naughty/compiler/invariants.py#L28-L40](../src/naughty/compiler/invariants.py#L28-L40)

## Risk guards and invariants

`RiskLimits` is an optional config field; when present a `RiskGuard` is built at construction and exposed via the `risk_guard` property [src/naughty/compiler/strategy.py#L131-L145](../src/naughty/compiler/strategy.py#L131-L145), [src/naughty/compiler/strategy.py#L329-L332](../src/naughty/compiler/strategy.py#L329-L332), [src/naughty/compiler/strategy.py#L617-L622](../src/naughty/compiler/strategy.py#L617-L622) Equity is evaluated before and after order evaluation each base step (`naughty_evaluate_risk_equity`), pre-trade gates run in `naughty_check_new_order` (reduce-only always passes), and a trip dispatches on `RiskOnTrip.FLATTEN_AND_HALT` / `HALT` with optional `stop_on_trip` callback [src/naughty/compiler/strategy.py#L1446-L1452](../src/naughty/compiler/strategy.py#L1446-L1452), [src/naughty/compiler/strategy.py#L626-L662](../src/naughty/compiler/strategy.py#L626-L662), [src/naughty/compiler/strategy.py#L706-L745](../src/naughty/compiler/strategy.py#L706-L745) Separately, `compiler/invariants.py` encodes hard OMS laws (e.g. allowed lifecycle transitions) and raises `OmsInvariantError` on violation [src/naughty/compiler/invariants.py#L1-L40](../src/naughty/compiler/invariants.py#L1-L40)

For details, see [Risk Guards and OMS Invariants](./4.4-risk-guards-and-oms-invariants.md).

Sources: [src/naughty/compiler/strategy.py#L131-L145](../src/naughty/compiler/strategy.py#L131-L145), [src/naughty/compiler/strategy.py#L329-L332](../src/naughty/compiler/strategy.py#L329-L332), [src/naughty/compiler/strategy.py#L617-L745](../src/naughty/compiler/strategy.py#L617-L745), [src/naughty/compiler/strategy.py#L1440-L1460](../src/naughty/compiler/strategy.py#L1440-L1460), [src/naughty/compiler/invariants.py#L1-L40](../src/naughty/compiler/invariants.py#L1-L40)

## Instrument primitives and quantization

`compiler/_primitives.py` provides the venue-facing details every executor needs: diagnostic key sets, quantity epsilon (`_QTY_EPS`), bar→OHLCV tuple extraction, timeframe-boundary tests, external `BarType` construction (`_make_external_bar_type`) and argument validators [src/naughty/compiler/strategy.py#L40-L50](../src/naughty/compiler/strategy.py#L40-L50), [src/naughty/compiler/strategy.py#L286-L292](../src/naughty/compiler/strategy.py#L286-L292). It is also imported by `tape.py` for streaming/indicator evaluation primitives [src/naughty/compiler/tape.py#L17-L33](../src/naughty/compiler/tape.py#L17-L33) and by `invariants.py` for size tolerances [src/naughty/compiler/invariants.py#L11](../src/naughty/compiler/invariants.py#L11)

For details, see [Instrument Primitives and Quantization](./4.5-instrument-primitives-and-quantization.md).

Sources: [src/naughty/compiler/strategy.py#L40-L50](../src/naughty/compiler/strategy.py#L40-L50), [src/naughty/compiler/strategy.py#L286-L292](../src/naughty/compiler/strategy.py#L286-L292), [src/naughty/compiler/tape.py#L17-L33](../src/naughty/compiler/tape.py#L17-L33), [src/naughty/compiler/invariants.py#L11](../src/naughty/compiler/invariants.py#L11)

## Persistence, checkpoints and reconciliation

`on_save`/`on_load` delegate to `compiler/persistence.py`, serializing tape cursors, barrier state, lifecycle contexts, rebalancer state, diagnostics, portfolio model, risk guard, valuation and halt flags; loading disables precompute and marks the strategy `_loaded_from_state` [src/naughty/compiler/strategy.py#L1631-L1680](../src/naughty/compiler/strategy.py#L1631-L1680). On `on_start`, `reconcile_open_state` reattaches cached open orders/positions to lifecycle state and spawns fill protection where needed [src/naughty/compiler/strategy.py#L1512-L1530](../src/naughty/compiler/strategy.py#L1512-L1530), [src/naughty/compiler/strategy.py#L1551-L1565](../src/naughty/compiler/strategy.py#L1551-L1565). `naughty_plan_fingerprint()` exposes the deterministic plan hash used for checkpoint compatibility [src/naughty/compiler/strategy.py#L607-L615](../src/naughty/compiler/strategy.py#L607-L615)

For details, see [Checkpointing and State Persistence](./4.1.2-checkpointing-and-state-persistence.md).

Sources: [src/naughty/compiler/strategy.py#L607-L615](../src/naughty/compiler/strategy.py#L607-L615), [src/naughty/compiler/strategy.py#L1512-L1565](../src/naughty/compiler/strategy.py#L1512-L1565), [src/naughty/compiler/strategy.py#L1631-L1680](../src/naughty/compiler/strategy.py#L1631-L1680)

## Live/paper integration points

In live and paper runs the strategy is driven by the same hooks but with a live clock detected by `_detect_live_clock()`, which disables precompute and switches `BarrierFSM` into live mode; warmup bars are requested per feed via `_request_live_warmup_bars` and arrive on `on_historical_bars` [src/naughty/compiler/strategy.py#L1497-L1510](../src/naughty/compiler/strategy.py#L1497-L1510), [src/naughty/compiler/strategy.py#L1531-L1550](../src/naughty/compiler/strategy.py#L1531-L1550), [src/naughty/compiler/strategy.py#L1551-L1580](../src/naughty/compiler/strategy.py#L1551-L1580) Auxiliary streams arrive as `AuxStreamUpdate` messages through `on_data` [src/naughty/compiler/strategy.py#L1484-L1495](../src/naughty/compiler/strategy.py#L1484-L1495) produced by the live bridge actor in [src/naughty/live/bridge.py#L1-L193](../src/naughty/live/bridge.py#L1-L193) Observability and ops wiring is attached from the live layer via `naughty_set_observer`, `naughty_set_risk_callback`, `naughty_set_stop_callback` and `naughty_set_flatten_request_checker` [src/naughty/compiler/strategy.py#L333-L340](../src/naughty/compiler/strategy.py#L333-L340), [src/naughty/compiler/strategy.py#L546-L560](../src/naughty/compiler/strategy.py#L546-L560), [src/naughty/compiler/strategy.py#L1000-L1005](../src/naughty/compiler/strategy.py#L1000-L1005)

Sources: [src/naughty/compiler/strategy.py#L333-L340](../src/naughty/compiler/strategy.py#L333-L340), [src/naughty/compiler/strategy.py#L546-L560](../src/naughty/compiler/strategy.py#L546-L560), [src/naughty/compiler/strategy.py#L1484-L1580](../src/naughty/compiler/strategy.py#L1484-L1580), [src/naughty/live/bridge.py#L1-L193](../src/naughty/live/bridge.py#L1-L193)
