# Live and Paper Trading

<details>
<summary>Relevant source files</summary>

- [src/naughty/live/__init__.py](../src/naughty/live/__init__.py)
- [src/naughty/live/node.py](../src/naughty/live/node.py)

</details>

`naughty.live` runs a compiled `NaughtyStrategy` against real exchange feeds on NautilusTrader v2's `LiveNode`, in three modes: paper (live data + Nautilus `SandboxExecutionClient`), signal-feed (paper fills, desired positions broadcast to `trade-gw`), and live (real orders, gated by `confirm_live=True`) [src/naughty/live/__init__.py#L1-L23](../src/naughty/live/__init__.py#L1-L23), [src/naughty/live/node.py#L1-L5](../src/naughty/live/node.py#L1-L5)

The package is lazily re-exported through `naughty.live.__init__`, so each submodule (node, bridge, state, ledger, service, report, ops, feed, parity, sinks, watchdog) is imported only when touched [src/naughty/live/__init__.py#L25-L201](../src/naughty/live/__init__.py#L25-L201)

Sources: [src/naughty/live/__init__.py](../src/naughty/live/__init__.py), [src/naughty/live/node.py](../src/naughty/live/node.py)

## Module map

| Module | Role | Details |
| --- | --- | --- |
| `live/node.py` | `paper()`, `signal_feed()`, `live()`, shared `_run_node`, `LiveResult` | [Live Node Orchestration](./8.1-live-node-orchestration.md) |
| `live/bridge.py` | `_LiveAuxBridgeActor`, `build_live_subscription_plan`, `_CoalescingPollBuffer` | [Auxiliary Feed Bridge and Subscription Planning](./8.2-auxiliary-feed-bridge-and-subscription-planning.md) |
| `live/state.py` | `StateDirLock`, atomic JSON, `_JsonlEventLogger`, flatten/halt/resume request files | [State Directory, Locking and Control Requests](./8.3-state-directory-locking-and-control-requests.md) |
| `live/ledger.py` | `LiveLedger`/`LiveLedgerReader` SQLite WAL ledger; `live/watchdog.py` holds `SystemdNotifier`, `StaleFeedError` | [Ledger, Funding Attribution and Watchdog](./8.4-ledger-funding-attribution-and-watchdog.md) |
| `live/service.py`, `live/report.py`, `live/ops.py`, `live/sinks.py` | systemd units, run manifests, fleet reports, ops HTTP server, webhook sinks | [Service Supervision, Reporting and Ops](./8.5-service-supervision-reporting-and-ops.md) |
| `live/feed.py`, `live/parity.py` | `TradeGwSignalFeed`, `verify_parity`/`ParityReport` | [Signal Feed and Backtest/Live Parity](./8.6-signal-feed-and-backtest-live-parity.md) |

Sources: [src/naughty/live/__init__.py#L25-L201](../src/naughty/live/__init__.py#L25-L201), [src/naughty/live/node.py#L1-L5](../src/naughty/live/node.py#L1-L5), [src/naughty/live/bridge.py#L1](../src/naughty/live/bridge.py#L1), [src/naughty/live/state.py#L1](../src/naughty/live/state.py#L1), [src/naughty/live/ledger.py#L1-L12](../src/naughty/live/ledger.py#L1-L12), [src/naughty/live/service.py#L1](../src/naughty/live/service.py#L1), [src/naughty/live/ops.py#L1](../src/naughty/live/ops.py#L1), [src/naughty/live/feed.py#L1-L10](../src/naughty/live/feed.py#L1-L10), [src/naughty/live/parity.py#L1](../src/naughty/live/parity.py#L1)

## Node orchestration

`paper()`, `signal_feed()` and `live()` are thin wrappers around `_run_node`, which validates arguments (`on_disconnect`, `max_seconds`, `warmup_bars`, stale-feed timeouts, signal-feed restrictions), extracts adapters from the strategy, resolves the venue and instrument map, inspects the plan, builds the `LiveNode` with data/exec clients, wires the bridge actor, and returns a `LiveResult` summary of counters, funding PnL and artifact paths [src/naughty/live/node.py#L633-L760](../src/naughty/live/node.py#L633-L760), [src/naughty/live/node.py#L162-L203](../src/naughty/live/node.py#L162-L203). `live()` refuses to start without `confirm_live=True` [src/naughty/live/node.py#L1518-L1524](../src/naughty/live/node.py#L1518-L1524); `signal_feed()` constructs a `TradeGwSignalFeed` and delegates to `paper()` [src/naughty/live/node.py#L1418-L1458](../src/naughty/live/node.py#L1418-L1458)

Mode selects the Nautilus environment and execution client: `Environment.SANDBOX` + `SandboxExecutionClientFactory` for paper, `Environment.LIVE` + the venue's live exec client otherwise [src/naughty/live/node.py#L1021-L1075](../src/naughty/live/node.py#L1021-L1075). For details, see [Live Node Orchestration](./8.1-live-node-orchestration.md).

Sources: [src/naughty/live/node.py#L162-L203](../src/naughty/live/node.py#L162-L203), [src/naughty/live/node.py#L633-L760](../src/naughty/live/node.py#L633-L760), [src/naughty/live/node.py#L1021-L1075](../src/naughty/live/node.py#L1021-L1075), [src/naughty/live/node.py#L1418-L1458](../src/naughty/live/node.py#L1418-L1458), [src/naughty/live/node.py#L1505-L1524](../src/naughty/live/node.py#L1505-L1524)

## Feed bridge and subscription planning

Subscriptions are capability-driven: `build_live_subscription_plan` turns `plan.required_streams` / `plan.min_resolution` plus `settle_funding` and adapter presence into a `LiveSubscriptionPlan` (quotes, trades, mark/index prices, funding, Hyperliquid `HyperliquidAllDexsAssetCtxs` WS, sub-minute bar synthesis) [src/naughty/live/node.py#L803-L824](../src/naughty/live/node.py#L803-L824), [src/naughty/live/bridge.py#L17-L80](../src/naughty/live/bridge.py#L17-L80). In paper mode on sub-minute timeframes quotes are forced on so sandbox orders can fill [src/naughty/live/node.py#L826-L836](../src/naughty/live/node.py#L826-L836)

`_LiveAuxBridgeActor` is a Nautilus `DataActor` configured with the compiled strategy, symbol map, venue/TradFi/OxArchive adapters, subscription plan, funding ledger, SQLite ledger and event logger; it feeds bars/aux updates into the strategy and drives liveness, equity snapshots and `stale_feed_tripped` → `StaleFeedError` [src/naughty/live/node.py#L1121-L1180](../src/naughty/live/node.py#L1121-L1180), [src/naughty/live/node.py#L1291-L1300](../src/naughty/live/node.py#L1291-L1300), [src/naughty/live/bridge.py#L52-L72](../src/naughty/live/bridge.py#L52-L72). For details, see [Auxiliary Feed Bridge and Subscription Planning](./8.2-auxiliary-feed-bridge-and-subscription-planning.md).

Sources: [src/naughty/live/node.py#L803-L836](../src/naughty/live/node.py#L803-L836), [src/naughty/live/node.py#L1121-L1180](../src/naughty/live/node.py#L1121-L1180), [src/naughty/live/node.py#L1291-L1300](../src/naughty/live/node.py#L1291-L1300), [src/naughty/live/bridge.py#L1-L80](../src/naughty/live/bridge.py#L1-L80)

## State directory, ledger and control protocol

When `state_dir` is given the session acquires an exclusive advisory `state_dir/.lock` via `StateDirLock`, opens `LiveLedger.for_state_dir()` (`ledger.db`), writes `state.json` / `strategy_state.json` atomically and appends structured events to `events.jsonl` [src/naughty/live/node.py#L850-L900](../src/naughty/live/node.py#L850-L900), [src/naughty/live/state.py#L33-L57](../src/naughty/live/state.py#L33-L57), [src/naughty/live/ledger.py#L44-L49](../src/naughty/live/ledger.py#L44-L49) Operator intents are file-based: `.flatten_request`, `.halt_request`, `.resume_request` consumed by the strategy/bridge [src/naughty/live/state.py#L33-L37](../src/naughty/live/state.py#L33-L37), [src/naughty/live/node.py#L1103-L1105](../src/naughty/live/node.py#L1103-L1105), [src/naughty/live/bridge.py#L62-L68](../src/naughty/live/bridge.py#L62-L68). See [State Directory, Locking and Control Requests](./8.3-state-directory-locking-and-control-requests.md).

The ledger is a stdlib `sqlite3` WAL database (schema version 3) recording fills, positions, funding, capital flows and equity snapshots, designed so `naughty report` readers never block the writer [src/naughty/live/ledger.py#L1-L49](../src/naughty/live/ledger.py#L1-L49); record types and the reader API are exported from the package [src/naughty/live/__init__.py#L49-L73](../src/naughty/live/__init__.py#L49-L73) Funding attribution uses `FundingLedgerFSM` with hourly settlement [src/naughty/live/__init__.py#L14-L17](../src/naughty/live/__init__.py#L14-L17), [src/naughty/live/node.py#L55-L64](../src/naughty/live/node.py#L55-L64). See [Ledger, Funding Attribution and Watchdog](./8.4-ledger-funding-attribution-and-watchdog.md).

Sources: [src/naughty/live/node.py#L55-L64](../src/naughty/live/node.py#L55-L64), [src/naughty/live/node.py#L850-L900](../src/naughty/live/node.py#L850-L900), [src/naughty/live/node.py#L1103-L1105](../src/naughty/live/node.py#L1103-L1105), [src/naughty/live/state.py#L1-L57](../src/naughty/live/state.py#L1-L57), [src/naughty/live/ledger.py#L1-L49](../src/naughty/live/ledger.py#L1-L49), [src/naughty/live/__init__.py#L14-L73](../src/naughty/live/__init__.py#L14-L73), [src/naughty/live/bridge.py#L62-L68](../src/naughty/live/bridge.py#L62-L68)

## Supervision, reporting and ops

`live/service.py` installs systemd `--user` units, maintains run manifests (`run.json`) and implements the fleet verbs — `install_and_start_service`, `list_runs`, `inspect_run_status`, `stop_run`, `halt_run`, `resume_run`, `flatten_run`, plus log access via `follow_events_log` / `stream_journal_logs` [src/naughty/live/__init__.py#L113-L154](../src/naughty/live/__init__.py#L113-L154), [src/naughty/live/service.py#L1-L50](../src/naughty/live/service.py#L1-L50) Secrets are explicitly forbidden from generated unit files [src/naughty/live/service.py#L53-L70](../src/naughty/live/service.py#L53-L70). `_run_node` participates by calling `mark_manifest_started` / `mark_manifest_stopped` around the session [src/naughty/live/node.py#L862-L897](../src/naughty/live/node.py#L862-L897)

`live/report.py` renders terminal/JSON run reports and fleet tables (`build_run_report`, `format_fleet_table`, `build_fleet_snapshot`) [src/naughty/live/__init__.py#L94-L112](../src/naughty/live/__init__.py#L94-L112) while `live/ops.py` exposes an HTTP ops server with Prometheus metrics and read-only ledger SQL over `LiveLedgerReader` [src/naughty/live/ops.py#L1-L40](../src/naughty/live/ops.py#L1-L40) Alerting goes through `live/sinks.py` (`EventBus`, `DiscordSink`, `TelegramSink`, `WebhookSink`) attachable via `event_sink=` [src/naughty/live/__init__.py#L155-L169](../src/naughty/live/__init__.py#L155-L169), [src/naughty/live/node.py#L144](../src/naughty/live/node.py#L144). See [Service Supervision, Reporting and Ops](./8.5-service-supervision-reporting-and-ops.md).

Sources: [src/naughty/live/service.py#L1-L70](../src/naughty/live/service.py#L1-L70), [src/naughty/live/node.py#L862-L897](../src/naughty/live/node.py#L862-L897), [src/naughty/live/ops.py#L1-L40](../src/naughty/live/ops.py#L1-L40), [src/naughty/live/__init__.py#L94-L169](../src/naughty/live/__init__.py#L94-L169), [src/naughty/live/node.py#L144](../src/naughty/live/node.py#L144)

## Signal feed and parity

`TradeGwSignalFeed` hosts a local WebSocket broadcasting `desired_position` intents in trade-gw's mapper shape, with monotonic `seq`/`source_seq` and per-start `source_epoch`; `_run_node` only allows it in paper mode and only with `target_mode="qty"`, then chains a disconnect-timeout callback into the event log and wires `_wire_signal_feed` as the bar-step hook [src/naughty/live/feed.py#L1-L42](../src/naughty/live/feed.py#L1-L42), [src/naughty/live/node.py#L689-L706](../src/naughty/live/node.py#L689-L706), [src/naughty/live/node.py#L1106-L1130](../src/naughty/live/node.py#L1106-L1130)

`live/parity.py` closes the loop on backtest/live equivalence: `verify_parity` re-runs a strategy as a batch backtest, a warmup-hydrated run and a checkpoint-restarted run, returning a `ParityReport` [src/naughty/live/parity.py#L1-L60](../src/naughty/live/parity.py#L1-L60). See [Signal Feed and Backtest/Live Parity](./8.6-signal-feed-and-backtest-live-parity.md).

Sources: [src/naughty/live/feed.py#L1-L42](../src/naughty/live/feed.py#L1-L42), [src/naughty/live/node.py#L689-L706](../src/naughty/live/node.py#L689-L706), [src/naughty/live/node.py#L1106-L1130](../src/naughty/live/node.py#L1106-L1130), [src/naughty/live/parity.py#L1-L60](../src/naughty/live/parity.py#L1-L60)
