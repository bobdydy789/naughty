# Glossary

<details>
<summary>Relevant source files</summary>

- [.agents/skills/naughty/SKILL.md](../.agents/skills/naughty/SKILL.md)
- [README.md](../README.md)
- [src/naughty/__init__.py](../src/naughty/__init__.py)
- [src/naughty/compiler/_primitives.py](../src/naughty/compiler/_primitives.py)
- [src/naughty/compiler/oms_mode_a.py](../src/naughty/compiler/oms_mode_a.py)
- [src/naughty/compiler/oms_mode_b.py](../src/naughty/compiler/oms_mode_b.py)
- [src/naughty/live/report.py](../src/naughty/live/report.py)
- [src/naughty/live/service.py](../src/naughty/live/service.py)
- [src/naughty/live/state.py](../src/naughty/live/state.py)
- [src/naughty/validation/__init__.py](../src/naughty/validation/__init__.py)
- [src/naughty/validation/stats.py](../src/naughty/validation/stats.py)

</details>

Codebase-specific vocabulary used throughout `naughty`, with the exact code entity that defines each term.

---

## Term → Code Entity Map

Sources: [src/naughty/expr/ast.py#L205-L241](../src/naughty/expr/ast.py#L205-L241), [src/naughty/cs.py#L31-L45](../src/naughty/cs.py#L31-L45), [src/naughty/strategy/specs.py#L882-L900](../src/naughty/strategy/specs.py#L882-L900), [src/naughty/strategy/specs.py#L778-L783](../src/naughty/strategy/specs.py#L778-L783), [src/naughty/compiler/__init__.py#L42-L43](../src/naughty/compiler/__init__.py#L42-L43), [src/naughty/compiler/barrier.py#L46-L61](../src/naughty/compiler/barrier.py#L46-L61), [src/naughty/compiler/lifecycle.py#L33-L42](../src/naughty/compiler/lifecycle.py#L33-L42), [src/naughty/compiler/rebalancer.py#L22-L36](../src/naughty/compiler/rebalancer.py#L22-L36), [src/naughty/compiler/risk.py#L60-L76](../src/naughty/compiler/risk.py#L60-L76), [src/naughty/streams.py#L221-L249](../src/naughty/streams.py#L221-L249), [src/naughty/streams.py#L41-L72](../src/naughty/streams.py#L41-L72), [src/naughty/live/state.py#L33-L46](../src/naughty/live/state.py#L33-L46), [src/naughty/live/service.py#L47-L137](../src/naughty/live/service.py#L47-L137), [src/naughty/live/ledger.py#L1-L12](../src/naughty/live/ledger.py#L1-L12), [src/naughty/funding.py#L1-L11](../src/naughty/funding.py#L1-L11), [src/naughty/live/feed.py#L157-L163](../src/naughty/live/feed.py#L157-L163), [src/naughty/live/parity.py#L546-L574](../src/naughty/live/parity.py#L546-L574), [src/naughty/validation/stats.py#L1](../src/naughty/validation/stats.py#L1), [src/naughty/validation/__init__.py#L3-L14](../src/naughty/validation/__init__.py#L3-L14)

---

## Strategy Modes and Universes

| Term | Definition | Code |
| --- | --- | --- |
| **Mode A** | Discrete directional trade mode (`StrategyMode.MODE_A`): per-symbol entries with brackets, stops, take-profits, scale-outs; driven by `LifecycleFSM` inside `_ModeAExecutor`. | [src/naughty/strategy/specs.py#L778-L783](../src/naughty/strategy/specs.py#L778-L783), [src/naughty/compiler/oms_mode_a.py#L1](../src/naughty/compiler/oms_mode_a.py#L1) |
| **Mode B** | Portfolio target-weight mode (`StrategyMode.MODE_B`): continuous weights rebalanced by `RebalancerFSM` in `_ModeBExecutor`. | [src/naughty/strategy/specs.py#L778-L783](../src/naughty/strategy/specs.py#L778-L783), [src/naughty/compiler/oms_mode_b.py#L1](../src/naughty/compiler/oms_mode_b.py#L1) |
| **PIT Universe** | `Universe` — point-in-time Stage-1 tradable universe spec with `where`, `by` ranking, `top`/`bottom`, `every`/`anchor` reconstitution schedule, `buffer` hysteresis, `min_age` seasoning, `min_size` underfill retry, `max_stale` mid-cycle delisting, `on_drop` policy and `exclude`. | [src/naughty/strategy/specs.py#L882-L900](../src/naughty/strategy/specs.py#L882-L900), [src/naughty/strategy/specs.py#L792-L802](../src/naughty/strategy/specs.py#L792-L802) |
| **`min_age` parsing** | Accepted as an integer base-bar count, `'<N>b'`, or a wall-clock duration, normalized to `DurationSpec`. | [src/naughty/strategy/specs.py#L804-L825](../src/naughty/strategy/specs.py#L804-L825) |
| **`listing_age`** | Monotonic elapsed days (or non-ffilled bar count) since a symbol's first finite bar; `NaN` pre-listing; never resets on gaps. Represented as `BarStateExpr(kind=BarStateKind.LISTING_AGE)`. | [.agents/skills/naughty/SKILL.md#L36](../.agents/skills/naughty/SKILL.md#L36), [src/naughty/live/parity.py#L483-L488](../src/naughty/live/parity.py#L483-L488) |
| **`active_age`** | Contiguous finite active-bar counter that resets to `0.0` on any gap. | [.agents/skills/naughty/SKILL.md#L36](../.agents/skills/naughty/SKILL.md#L36), [src/naughty/__init__.py#L28](../src/naughty/__init__.py#L28) |
| **`stale_bars`** | Count of consecutive forward-filled bars (`0.0` fresh, `1.0+` ffilled, `NaN` absent). | [.agents/skills/naughty/SKILL.md#L36](../.agents/skills/naughty/SKILL.md#L36), [src/naughty/__init__.py#L42](../src/naughty/__init__.py#L42) |
| **Two-phase PIT liveness** | Reconstitution-time eligibility (seasoning + `where` + finite `by` + fresh non-ffilled higher-TF activity) plus mid-cycle `max_stale` flattening. | [.agents/skills/naughty/SKILL.md#L37-L38](../.agents/skills/naughty/SKILL.md#L37-L38) |

Sources: [src/naughty/strategy/specs.py#L778-L900](../src/naughty/strategy/specs.py#L778-L900), [src/naughty/live/parity.py#L483-L488](../src/naughty/live/parity.py#L483-L488), [.agents/skills/naughty/SKILL.md#L35-L38](../.agents/skills/naughty/SKILL.md#L35-L38), [src/naughty/__init__.py#L23-L47](../src/naughty/__init__.py#L23-L47)

---

## Expression Layer

| Term | Definition | Code |
| --- | --- | --- |
| **CSE (common subexpression elimination)** | Identical AST subtrees share one tape slot. Keys are `ExprKey` (structural-equality hashable wrapper, needed because `a == b` builds a `BinaryExpr` whose `__bool__` raises) and `ScopedExprKey(node, symbol_scope, tf_scope)` for scope-aware slot dedup. Structural keying uses `_field_structural_key` / `_field_structural_eq` (NaN-safe, type-exact). | [src/naughty/expr/ast.py#L205-L241](../src/naughty/expr/ast.py#L205-L241), [src/naughty/expr/ast.py#L163-L202](../src/naughty/expr/ast.py#L163-L202) |
| **Immutable typed AST** | `Expr[T: (float, bool)]` frozen dataclass with `_ExprMeta` guarding `__eq__`/`__hash__` so DSL comparison operators are preserved. | [src/naughty/expr/ast.py#L254-L284](../src/naughty/expr/ast.py#L254-L284) |
| **Water-filling scale** | `CsOp.SCALE` cross-sectional kernel normalizing weights to a gross budget with iterative capping; tolerance constant `_WATERFILL_EPS`. | [src/naughty/cs.py#L31-L45](../src/naughty/cs.py#L31-L45), [src/naughty/cs.py#L19-L25](../src/naughty/cs.py#L19-L25) |
| **`.cs.*` operators** | `rank, zscore, demean, winsorize, top, bottom, scale, sum, mean, neutralize, long_short` over the active tradable universe at `ts_event`, NaN-safe and universe-masked; child order is `(operand, factor, weight_by, where)`. | [src/naughty/cs.py#L31-L45](../src/naughty/cs.py#L31-L45), [src/naughty/cs.py#L64-L70](../src/naughty/cs.py#L64-L70) |

Sources: [src/naughty/expr/ast.py#L163-L284](../src/naughty/expr/ast.py#L163-L284), [src/naughty/cs.py#L1-L70](../src/naughty/cs.py#L1-L70)

---

## Compiler Runtime

Sources: [src/naughty/compiler/barrier.py#L12-L27](../src/naughty/compiler/barrier.py#L12-L27), [src/naughty/compiler/__init__.py#L3-L43](../src/naughty/compiler/__init__.py#L3-L43), [src/naughty/compiler/oms_mode_a.py#L31-L62](../src/naughty/compiler/oms_mode_a.py#L31-L62), [src/naughty/compiler/oms_mode_b.py#L15-L51](../src/naughty/compiler/oms_mode_b.py#L15-L51), [src/naughty/compiler/risk.py#L60-L76](../src/naughty/compiler/risk.py#L60-L76)

| Term | Definition | Code |
| --- | --- | --- |
| **CompiledTape** | Pre-compiled flat-slot execution tape evaluated per bar with zero AST recursion; exported alongside `CompiledSubTape` and `BarFreshness`. | [src/naughty/compiler/tape.py#L1](../src/naughty/compiler/tape.py#L1), [src/naughty/compiler/__init__.py#L42-L43](../src/naughty/compiler/__init__.py#L42-L43) |
| **BarrierFSM** | Coalesces coincident `on_bar` arrivals that share a `ts_event` into a single `FlushBatch`, with `BarrierPhase` (`IDLE`/`COLLECTING`/`FLUSHED`), per-feed `expected_feeds`, a `sync_grace_ms` timeout and a `late_bars` counter. | [src/naughty/compiler/barrier.py#L12-L81](../src/naughty/compiler/barrier.py#L12-L81) |
| **LifecycleFSM** | Mode A per-symbol OMS state machine over `LifecycleState` (`FLAT_READY`, `FLAT_LOCKOUT`, `ENTRY_WORKING`, `OPEN_PROTECTED`, `EXITING`, `REVERSING`) emitting `LifecycleActionKind` commands via `LifecycleStepDecision`. | [src/naughty/compiler/lifecycle.py#L33-L73](../src/naughty/compiler/lifecycle.py#L33-L73) |
| **FrozenRiskSpec** | SL/TP/trail distances and anchor frozen at Mode A entry submission time. | [src/naughty/compiler/lifecycle.py#L75-L87](../src/naughty/compiler/lifecycle.py#L75-L87) |
| **RebalancerFSM** | Mode B two-phase sell-before-buy rebalance machine: `RebalancePhase.IDLE → PHASE1_REDUCING → PHASE2_INCREASING`, tracking `pending_p1_ids`, `pending_p2_ids`, `pending_p2_targets` and per-leg `LegStopContext`. | [src/naughty/compiler/rebalancer.py#L22-L28](../src/naughty/compiler/rebalancer.py#L22-L28), [src/naughty/compiler/rebalancer.py#L87-L110](../src/naughty/compiler/rebalancer.py#L87-L110) |
| **Stop cooldown** | Per-leg Mode B emergency-stop lockout (`StopCooldownState.ACTIVE / COOLDOWN_NEXT_REBALANCE / COOLDOWN_SIGN_FLIP`), configured by `StopCooldown` and referenced against `StopRef.REBALANCE_PX` or `AVG_ENTRY`. | [src/naughty/compiler/rebalancer.py#L30-L50](../src/naughty/compiler/rebalancer.py#L30-L50), [src/naughty/strategy/specs.py#L580-L591](../src/naughty/strategy/specs.py#L580-L591) |
| **Drift mode** | `DriftMode.PER_LEG`, `BASKET_MAX`, `BASKET_L1` — the metric used to decide whether Mode B target weights have drifted enough to trigger a rebalance. | [src/naughty/strategy/specs.py#L770-L775](../src/naughty/strategy/specs.py#L770-L775) |
| **OCO / OTO** | OCO = `EntryConflictPolicy.OCO`, used when both long and short entries fire on the same flat bar (straddle entry; the sibling is canceled via `UnfilledTerminationOutcome.CANCEL_OCO_SIBLING`). OTO brackets attach SL/TP children, canceled via `CANCEL_BRACKET_CHILDREN`; both are validated by `check_oco_entry_pair` and Nautilus `ContingencyType`. | [src/naughty/strategy/specs.py#L763-L767](../src/naughty/strategy/specs.py#L763-L767), [src/naughty/compiler/lifecycle.py#L55-L64](../src/naughty/compiler/lifecycle.py#L55-L64), [src/naughty/compiler/oms_mode_a.py#L54-L62](../src/naughty/compiler/oms_mode_a.py#L54-L62) |
| **Protection slot** | `ProtectionSlot` enum (`sl_order_id`, `tp_order_id`, `trail_order_id`) naming the resting protective order attached to a `LifecycleContext`. | [src/naughty/compiler/oms_mode_a.py#L135-L149](../src/naughty/compiler/oms_mode_a.py#L135-L149) |
| **Scale-out** | `ScaleOutSpec`: 2-leg partial exit (`fraction` strictly in `(0,1)`), optional breakeven move (`be_trigger`, `be_offset`), runner target and `runner_max_hold`, with directional long/short variants. | [src/naughty/strategy/specs.py#L699-L743](../src/naughty/strategy/specs.py#L699-L743) |
| **POST_ONLY / LIMIT_CHASE / TWAP** | Mode B execution policies in `OrderKind`; only `MARKET, POST_ONLY, LIMIT_CHASE, TWAP` are legal for Mode B (`_MODE_B_ORDER_KINDS`) while Mode A allows `MARKET, LIMIT, STOP`. Their runtime is `_ActiveExecTask` with `ExecTaskState` and timer actions (`DISPATCH_TWAP_SLICE`, `CHASE_REPRICE`, `FALLBACK_MARKET`, `CANCEL`). | [src/naughty/strategy/specs.py#L362-L396](../src/naughty/strategy/specs.py#L362-L396), [src/naughty/compiler/oms_mode_b.py#L115-L210](../src/naughty/compiler/oms_mode_b.py#L115-L210) |
| **RiskGuard / RiskLimits** | `RiskLimits` is the immutable validated config (`max_drawdown_pct`, `max_daily_loss_pct/usd`, `max_order_notional_usd`, `max_gross_leverage`, `max_consecutive_rejections`, `on_trip`, `stop_on_trip`); `RiskGuard` is the `ARMED → TRIPPED` breaker FSM with checkpoint persistence and zero overhead when `risk_limits=None`. Reduce-only exits are never blocked. | [src/naughty/compiler/risk.py#L1-L6](../src/naughty/compiler/risk.py#L1-L6), [src/naughty/compiler/risk.py#L23-L76](../src/naughty/compiler/risk.py#L23-L76) |
| **Reduce-only** | Exit/flatten orders built via `_build_reduce_only_market`; exempt from all limits and from a tripped breaker. | [src/naughty/compiler/_primitives.py#L1](../src/naughty/compiler/_primitives.py#L1), [src/naughty/compiler/risk.py#L62-L66](../src/naughty/compiler/risk.py#L62-L66), [src/naughty/compiler/oms_mode_a.py#L31-L44](../src/naughty/compiler/oms_mode_a.py#L31-L44) |
| **Plan fingerprint** | `compute_plan_fingerprint` + `CheckpointCompatibilityError` reject checkpoints produced by a different compiled plan. | [src/naughty/compiler/__init__.py#L16-L20](../src/naughty/compiler/__init__.py#L16-L20) |

Sources: [src/naughty/compiler/tape.py#L1](../src/naughty/compiler/tape.py#L1), [src/naughty/compiler/barrier.py#L12-L81](../src/naughty/compiler/barrier.py#L12-L81), [src/naughty/compiler/lifecycle.py#L33-L87](../src/naughty/compiler/lifecycle.py#L33-L87), [src/naughty/compiler/rebalancer.py#L22-L110](../src/naughty/compiler/rebalancer.py#L22-L110), [src/naughty/compiler/risk.py#L1-L76](../src/naughty/compiler/risk.py#L1-L76), [src/naughty/compiler/oms_mode_a.py#L31-L149](../src/naughty/compiler/oms_mode_a.py#L31-L149), [src/naughty/compiler/oms_mode_b.py#L115-L210](../src/naughty/compiler/oms_mode_b.py#L115-L210), [src/naughty/strategy/specs.py#L362-L396](../src/naughty/strategy/specs.py#L362-L396), [src/naughty/strategy/specs.py#L580-L775](../src/naughty/strategy/specs.py#L580-L775), [src/naughty/compiler/__init__.py#L3-L43](../src/naughty/compiler/__init__.py#L3-L43)

---

## Data Adapters and Streams

| Term | Definition | Code |
| --- | --- | --- |
| **`AdapterDataBundle`** | Normalized historical dataset returned by `AdapterProtocol.load_backtest()`: `bars[symbol][timeframe] -> pl.DataFrame`, `instruments`, `instrument_specs`, `tradeable_symbols`, `reference_symbols`, `ticks`, `venue_spec`, `fees`. | [src/naughty/streams.py#L237-L249](../src/naughty/streams.py#L237-L249) |
| **`AdapterCapabilities`** | Static capability advertisement inspected by `Strategy.inspect()` / `nt.run()`: `provides_streams`, `resolutions` (`"bar"`/`"tick"`), `supports_execution`, `supports_live`, `tradeable`, `symbols`, `venue_spec`, `default_fees`. | [src/naughty/streams.py#L221-L234](../src/naughty/streams.py#L221-L234) |
| **`AdapterProtocol`** | Runtime-checkable protocol: `name`, `capabilities()`, `can_provide_symbol()`, `load_backtest()`. Optional companions: `WarmupAdapterProtocol.hydrate_warmup_bulk`, `LiveAuxPollerProtocol.poll_live_aux`. | [src/naughty/streams.py#L251-L305](../src/naughty/streams.py#L251-L305) |
| **Aux streams** | Non-OHLCV per-bar series registered in `AUX_RESAMPLE_AGG` with their resample aggregation (`last`/`sum`/`mean`): `oi, premium, funding, oracle_px, mark_px, spread, buy_vol, sell_vol, bid_sz, ask_sz, l1_depth_usd, liq_buy_usd, liq_sell_usd, force_cancels` (the "standard" set, `STANDARD_AUX_STREAMS`) plus extended 0xArchive barbell/order-flow streams. | [src/naughty/streams.py#L22-L90](../src/naughty/streams.py#L22-L90) |
| **`AuxStreamUpdate`** | Causal live aux payload (`symbol`, `ts_event`, `values`, `timeframe`) routed to `NaughtyStrategy.on_data` as `CustomData(AUX_STREAM_DATA_TYPE, update)`. | [src/naughty/streams.py#L114-L130](../src/naughty/streams.py#L114-L130), [src/naughty/streams.py#L218](../src/naughty/streams.py#L218) |
| **Causal backward alignment** | Adapter invariant: `snap_ts_ms <= boundary_ms`, trade dedup on `(trade_id, order_id)` with `crossed is True`. Secrets never logged. | [src/naughty/adapters/base.py#L1-L9](../src/naughty/adapters/base.py#L1-L9) |
| **Stream units** | `premium`/`funding` are decimal ratios; `oi`, `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz` are coin units; `l1_depth_usd`, `liq_*_usd`, `quote_vol` are USD notional; `spread` is quote price points; `force_cancels` is a count. | [.agents/skills/naughty/SKILL.md#L29-L34](../.agents/skills/naughty/SKILL.md#L29-L34) |

Sources: [src/naughty/streams.py#L22-L305](../src/naughty/streams.py#L22-L305), [src/naughty/adapters/base.py#L1-L50](../src/naughty/adapters/base.py#L1-L50), [.agents/skills/naughty/SKILL.md#L29-L34](../.agents/skills/naughty/SKILL.md#L29-L34)

---

## Live Runtime Artifacts

Sources: [src/naughty/live/state.py#L33-L37](../src/naughty/live/state.py#L33-L37), [src/naughty/live/state.py#L111-L128](../src/naughty/live/state.py#L111-L128), [src/naughty/live/state.py#L175-L239](../src/naughty/live/state.py#L175-L239), [src/naughty/live/state.py#L242-L300](../src/naughty/live/state.py#L242-L300), [src/naughty/live/service.py#L26-L47](../src/naughty/live/service.py#L26-L47), [src/naughty/live/ledger.py#L44-L45](../src/naughty/live/ledger.py#L44-L45), [src/naughty/live/report.py#L17-L32](../src/naughty/live/report.py#L17-L32)

| Term | Definition | Code |
| --- | --- | --- |
| **`state_dir`** | Per-run directory holding the lock, JSON checkpoints, `events.jsonl`, `ledger.db`, `run.json` and control-request files. | [src/naughty/live/state.py#L33-L37](../src/naughty/live/state.py#L33-L37), [src/naughty/live/service.py#L47](../src/naughty/live/service.py#L47) |
| **`StateDirLock`** | Exclusive non-blocking advisory lock on `state_dir/.lock` (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows), writing the owning PID; raises `StateDirLockError` when another writer holds it. | [src/naughty/live/state.py#L41-L108](../src/naughty/live/state.py#L41-L108) |
| **`events.jsonl`** | Structured JSONL event log file (`EVENTS_FILENAME`), size-rotated via `DEFAULT_EVENTS_MAX_BYTES` / `DEFAULT_EVENTS_BACKUP_COUNT`; consumed by `naughty logs` / report. | [src/naughty/live/state.py#L16-L19](../src/naughty/live/state.py#L16-L19), [src/naughty/live/state.py#L33](../src/naughty/live/state.py#L33), [src/naughty/live/report.py#L32](../src/naughty/live/report.py#L32) |
| **Reduce-only halt** | Halt mode requested by `write_halt_request` (`.halt_request`), cleared by `.resume_request`; while halted the node opens no new positions and only reduce-only exits/flattens are allowed. Current halt state is read from `strategy_state.json` via `read_strategy_halt_status` → `(halted, risk_tripped, halt_reason)`. | [src/naughty/live/state.py#L190-L239](../src/naughty/live/state.py#L190-L239), [src/naughty/live/state.py#L242-L268](../src/naughty/live/state.py#L242-L268), [src/naughty/compiler/risk.py#L62-L66](../src/naughty/compiler/risk.py#L62-L66) |
| **Emergency flatten** | `.flatten_request` written by `write_flatten_request` and consumed by the node (`consume_flatten_request`). | [src/naughty/live/state.py#L175-L187](../src/naughty/live/state.py#L175-L187) |
| **Run manifest** | `RunManifest` persisted atomically as `run.json` (`RUN_MANIFEST_FILENAME`): `name`, `mode`, `strategy_name`, `target`, `timeframe`, `symbols`, `state_dir`, `pid`, `unit_name`, timestamps. Combined with lock/unit state into `RunInspection` carrying `RunStatus` (`RUNNING`/`STOPPED`/`STALE`/`UNKNOWN`), `halted` and `risk_tripped`. | [src/naughty/live/service.py#L47](../src/naughty/live/service.py#L47), [src/naughty/live/service.py#L122-L188](../src/naughty/live/service.py#L122-L188), [src/naughty/live/service.py#L91-L97](../src/naughty/live/service.py#L91-L97) |
| **`ledger.db` WAL** | SQLite ledger (`LEDGER_FILENAME`, `LEDGER_SCHEMA_VERSION = 3`) opened with `journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000` so `naughty report` readers never block the live writer; stdlib `sqlite3` only; tables include fills, trades, `capital_flows`, `events`, plus the `v_execution_tca` view computing maker ratio, slippage bps and latency. | [src/naughty/live/ledger.py#L1-L12](../src/naughty/live/ledger.py#L1-L12), [src/naughty/live/ledger.py#L44-L49](../src/naughty/live/ledger.py#L44-L49), [src/naughty/live/ledger.py#L51-L100](../src/naughty/live/ledger.py#L51-L100) |
| **`FundingLedgerFSM`** | Pure algebraic FSM tracking hourly `:00` perpetual funding settlements in paper/live, including pre-rebalance position-snapshot attribution for delayed settlements; snapshot dict carries `phase`, `watermark_ns`, `settlement_seq`, `cumulative_funding`, `pending_snapshots`, `settled_ts_by_symbol`. The backtest counterpart is `PerpFundingModule` settling `-signed_qty * mark_px * rate`. | [src/naughty/funding.py#L1-L11](../src/naughty/funding.py#L1-L11), [src/naughty/funding.py#L36-L59](../src/naughty/funding.py#L36-L59) |
| **`TradeGwSignalFeed`** | Thread-safe WebSocket server broadcasting trade-gw `desired_position` intents; naughty hosts the endpoint and trade-gw's `ws_client` connects out. Monotonic `seq`/`source_seq` with a per-start `source_epoch`, optional bearer `auth_token`, `symbol_map`, `target_mode` (`qty`/`notional_usd`/`equity_pct`), `exec_style` (`market`/`passive_join`/`chase_limit`), and a disconnect guard (`IDLE → CONNECTED → GRACE_PERIOD → TIMED_OUT`) with `disconnect_flatten_after_ms`. `import_token()` emits a pasteable trade-gw source config without the secret. | [src/naughty/live/feed.py#L1-L10](../src/naughty/live/feed.py#L1-L10), [src/naughty/live/feed.py#L38-L43](../src/naughty/live/feed.py#L38-L43), [src/naughty/live/feed.py#L150-L163](../src/naughty/live/feed.py#L150-L163), [src/naughty/live/feed.py#L242-L264](../src/naughty/live/feed.py#L242-L264), [src/naughty/live/feed.py#L315-L331](../src/naughty/live/feed.py#L315-L331) |
| **Secret redaction in units** | systemd unit generation rejects embedded secrets listed in `_FORBIDDEN_UNIT_SECRETS` / matched by `_FORBIDDEN_UNIT_SECRET_RE`. | [src/naughty/live/service.py#L53-L78](../src/naughty/live/service.py#L53-L78) |

Sources: [src/naughty/live/state.py#L16-L300](../src/naughty/live/state.py#L16-L300), [src/naughty/live/service.py#L26-L188](../src/naughty/live/service.py#L26-L188), [src/naughty/live/ledger.py#L1-L100](../src/naughty/live/ledger.py#L1-L100), [src/naughty/funding.py#L1-L59](../src/naughty/funding.py#L1-L59), [src/naughty/live/feed.py#L1-L331](../src/naughty/live/feed.py#L1-L331)

---

## Parity Verification

**Parity verification** = `verify_parity(...) -> ParityReport`, a 3-way differential check over the post-warmup window `[W .. N)`:

1. batch compiled strategy fed bars `[0 .. N)`,
2. fresh strategy hydrated with `naughty_hydrate_warmup_frames([0 .. W))` then fed `[W .. N)`,
3. same hydration, fed `[W .. R)`, `on_save()`, reloaded into a new compiled strategy via `on_load()`, then fed `[R .. N)`.

`ParityReport` reports `passed`, `mode`, `compared_bars`, `max_abs_diff`, `mismatches`, `batch_trades`, `hydrated_trades`, `trade_parity_checked`, `warmup_trades_skipped`. Warmup sizing uses `_required_checkpoint_warmup_bars` (per-timeframe warmup scaled by TF ratio plus portfolio-model history window), and IIR/stateful nodes (EMA/RMA/ADX/KAMA/MACD/Keltner/EMA-BBands and `BarStateKind.LISTING_AGE`) are detected to relax exact-equality expectations.

Sources: [src/naughty/live/parity.py#L546-L574](../src/naughty/live/parity.py#L546-L574), [src/naughty/live/parity.py#L58-L70](../src/naughty/live/parity.py#L58-L70), [src/naughty/live/parity.py#L483-L511](../src/naughty/live/parity.py#L483-L511), [src/naughty/live/parity.py#L514-L543](../src/naughty/live/parity.py#L514-L543)

---

## Validation Acronyms

| Acronym | Meaning | Code |
| --- | --- | --- |
| **PSR** | Probabilistic Sharpe Ratio — `probabilistic_sharpe_ratio` → `PSRResult`. | [src/naughty/validation/__init__.py#L15-L33](../src/naughty/validation/__init__.py#L15-L33) |
| **MinTRL** | Minimum Track Record Length, the sample length needed for a Sharpe to be significant; computed with PSR math in `validation/stats.py`. | [src/naughty/validation/stats.py#L1](../src/naughty/validation/stats.py#L1) |
| **DSR** | Deflated Sharpe Ratio — `deflated_sharpe_ratio` plus `estimate_effective_trials` for multiple-testing deflation. | [src/naughty/validation/__init__.py#L28-L29](../src/naughty/validation/__init__.py#L28-L29) |
| **CSCV / PBO** | Combinatorially Symmetric Cross-Validation producing the Probability of Backtest Overfitting — `cscv_pbo` → `PBOResult`, with `CSCVMetric` (`"sharpe"` / `"total_return"`) and chunked evaluation (`_CSCV_CHUNK_SIZE`). | [src/naughty/validation/stats.py#L15-L23](../src/naughty/validation/stats.py#L15-L23), [src/naughty/validation/__init__.py#L27](../src/naughty/validation/__init__.py#L27) |
| **LOBO** | Leave-One-Block-Out sub-period / outlier stability — `stability_report` → `StabilityResult`. | [src/naughty/validation/__init__.py#L32](../src/naughty/validation/__init__.py#L32) |
| **Block bootstrap** | Politis–Romano `stationary` or `circular` resampling (`BootstrapMethod`) via `block_bootstrap`, plus Carver left-tail checks. | [src/naughty/validation/stats.py#L14](../src/naughty/validation/stats.py#L14), [src/naughty/validation/__init__.py#L26](../src/naughty/validation/__init__.py#L26) |
| **Trade MC** | Trade-order Monte Carlo / risk-of-ruin — `trade_monte_carlo` → `TradeMonteCarloResult`. | [src/naughty/validation/__init__.py#L33](../src/naughty/validation/__init__.py#L33) |
| **MCPT** | Monte Carlo Permutation Test re-running the engine on permuted OHLCV log returns — `permute_bars`, `mcpt`, `MCPTMode`, `MCPTResult`. | [src/naughty/validation/__init__.py#L3-L11](../src/naughty/validation/__init__.py#L3-L11) |
| **WFA** | Walk-Forward Analysis — `walk_forward` → `WalkForwardResult` / `WalkForwardFold` (rolling or anchored, with `warmup_bars` and `embargo_bars`). | [src/naughty/validation/__init__.py#L4-L13](../src/naughty/validation/__init__.py#L4-L13) |
| **Plateau** | Parameter-plateau spike check — `parameter_plateau` → `PlateauResult`. | [src/naughty/validation/__init__.py#L30](../src/naughty/validation/__init__.py#L30) |
| **Stress test** | Cost-multiplier re-simulation — `stress_test` → `StressResult` / `StressPoint`. | [src/naughty/validation/__init__.py#L6-L12](../src/naughty/validation/__init__.py#L6-L12) |
| **`ValidationReport`** | Aggregated Layer-1 report object returned by `res.validate(...)`. | [src/naughty/validation/__init__.py#L25](../src/naughty/validation/__init__.py#L25) |

Sources: [src/naughty/validation/__init__.py#L1-L34](../src/naughty/validation/__init__.py#L1-L34), [src/naughty/validation/stats.py#L1-L23](../src/naughty/validation/stats.py#L1-L23)

---

## Package-Level Terms

| Term | Definition | Code |
| --- | --- | --- |
| **`_NaughtyModule`** | Module subclass overriding `__setattr__` so PEP 810 lazy imports never let submodules `naughty.funding`, `naughty.live`, `naughty.strategy` shadow the same-named public re-exports (`_SUBMODULE_SHADOWED_EXPORTS`). | [src/naughty/__init__.py#L125-L141](../src/naughty/__init__.py#L125-L141) |
| **Lazy import surface** | All public symbols are `lazy from ...` imports so `import naughty` does not eagerly pull `nautilus_trader` or `polars`. | [src/naughty/__init__.py#L12-L123](../src/naughty/__init__.py#L12-L123) |
| **`bps`** | Helper converting basis points to decimal ratio (`nt.bps(0.9) == 0.00009`). | [src/naughty/__init__.py#L31](../src/naughty/__init__.py#L31), [.agents/skills/naughty/SKILL.md#L27](../.agents/skills/naughty/SKILL.md#L27) |
| **Ratio vs price-point convention** | `pct=`/`*_pct` args and `RiskLimits` percentages are decimal ratios in `(0,1]`; `offset=`/`*_offset` args are raw quote price points. | [.agents/skills/naughty/SKILL.md#L26-L28](../.agents/skills/naughty/SKILL.md#L26-L28), [src/naughty/strategy/specs.py#L201-L229](../src/naughty/strategy/specs.py#L201-L229), [src/naughty/compiler/risk.py#L62-L66](../src/naughty/compiler/risk.py#L62-L66) |

Sources: [src/naughty/__init__.py#L12-L141](../src/naughty/__init__.py#L12-L141), [.agents/skills/naughty/SKILL.md#L24-L28](../.agents/skills/naughty/SKILL.md#L24-L28), [src/naughty/strategy/specs.py#L201-L229](../src/naughty/strategy/specs.py#L201-L229), [src/naughty/compiler/risk.py#L60-L76](../src/naughty/compiler/risk.py#L60-L76)
