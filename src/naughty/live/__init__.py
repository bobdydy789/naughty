"""Live, paper, and signal-feed runners on NautilusTrader v2 ``LiveNode``.

Design invariants:
- ZERO implicit state machine: runtime subscriptions, funding settlement, and snapshots use
  frozen ``slots=True`` dataclasses (``LiveResult``, ``LiveSubscriptionPlan``,
  ``FundingLedgerFSM``) with explicit atomic temp-file-then-``os.replace`` JSON state
  persistence, an exclusive advisory ``.lock`` guard, and structured JSONL logs.
- Capability-driven subscriptions: ``_LiveAuxBridgeActor`` (a ``DataActor``) subscribes only
  to the market data feeds (quotes, trades, mark/index prices, funding rates, native Rust WS
  ``HyperliquidAllDexsAssetCtxs``) actually required by ``plan.required_streams``,
  ``plan.min_resolution``, and ``settle_funding`` — scaling cleanly to 200+ perpetuals on bar
  timeframes.
- Native Nautilus v2 Rust execution & data:
  * ``nt.paper()`` wires Nautilus ``HyperliquidDataClient`` (real mainnet/testnet market
    data) + Nautilus ``SandboxExecutionClient`` (realistic paper fills + fees) +
    ``FundingLedgerFSM`` for hourly ``:00`` perpetual funding attribution.
  * ``nt.signal_feed()`` (or ``nt.paper(..., signal_feed=nt.TradeGwSignalFeed(...))``)
    broadcasts paper-session net positions to ``trade-gw`` over a local WebSocket on
    position changes and bar-close heartbeats without placing exchange orders directly.
  * ``nt.live()`` wires Nautilus ``HyperliquidDataClient`` + ``HyperliquidExecutionClient``
    and requires an explicit ``confirm_live=True`` safety flag.
"""

lazy from nautilus_trader.live import LiveNode as LiveNode

lazy from naughty.live.bridge import (
    LiveSubscriptionPlan,
    build_live_subscription_plan,
)
lazy from naughty.live.bridge import (
    _CoalescingPollBuffer as _CoalescingPollBuffer,
)
lazy from naughty.live.bridge import (
    _LiveAuxBridgeActor as _LiveAuxBridgeActor,
)
lazy from naughty.live.bridge import (
    _LiveAuxBridgeStrategy as _LiveAuxBridgeStrategy,
)
lazy from naughty.live.bridge import (
    _PollPayloadKind as _PollPayloadKind,
)
lazy from naughty.live.bridge import (
    _PollQueueItem as _PollQueueItem,
)
lazy from naughty.live.feed import (
    ExecStyleLiteral,
    SignalFeedProtocol,
    TargetModeLiteral,
    TradeGwSignalFeed,
)
lazy from naughty.live.ledger import (
    DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS,
    DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS,
    DEFAULT_EQUITY_RAW_RETENTION_SECS,
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    LEDGER_FILENAME,
    LEDGER_SCHEMA_VERSION,
    CapitalFlowRecord,
    EquitySnapshotRecord,
    FillRecord,
    FundingRecord,
    LedgerReport,
    LedgerSummary,
    LiveLedger,
    LiveLedgerObserver,
    LiveLedgerReader,
    PositionRecord,
    SessionMetaRecord,
    TradeRecord,
)
lazy from naughty.live.node import (
    CacheDatabaseConfig,
    LiveModeLiteral,
    LiveResult,
    live,
    paper,
    signal_feed,
)
lazy from naughty.live.node import _build_live_instrument_map as _build_live_instrument_map
lazy from naughty.live.parity import ParityReport, verify_parity
lazy from naughty.live.report import (
    CellAlign,
    FleetRunEntry,
    ReportSection,
    RunReportData,
    build_fleet_snapshot,
    build_run_report,
    display_width,
    fleet_to_json_payload,
    format_event_line,
    format_fleet_table,
    format_run_report,
    pad_cell,
    render_table,
    report_to_json_payload,
    strip_ansi,
    supports_unicode,
    use_color,
)
lazy from naughty.live.service import (
    RUN_MANIFEST_FILENAME,
    CommandResult,
    CommandRunner,
    FlattenResult,
    LogSource,
    ResolvedLogSource,
    RunInspection,
    RunManifest,
    RunStatus,
    ServiceError,
    ServiceInstallResult,
    StopResult,
    build_journalctl_command,
    build_service_exec_start,
    default_command_runner,
    default_run_name,
    default_runs_root,
    default_systemd_user_dir,
    flatten_run,
    follow_events_log,
    inspect_run_status,
    install_and_start_service,
    is_pid_alive,
    list_runs,
    load_run_manifest,
    mark_manifest_started,
    mark_manifest_stopped,
    probe_state_lock,
    read_events_log,
    render_systemd_unit,
    resolve_log_source,
    resolve_run_dir,
    sanitize_run_name,
    save_run_manifest,
    stop_run,
    stream_journal_logs,
    unit_name_for_run,
)
lazy from naughty.live.state import (
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
    EVENTS_FILENAME,
    FLATTEN_REQUEST_FILENAME,
    STRATEGY_STATE_ENVELOPE_VERSION,
    StateDirLock,
    StateDirLockError,
    consume_flatten_request,
    has_flatten_request,
    load_live_state,
    load_strategy_state,
    save_strategy_state,
    write_flatten_request,
)
lazy from naughty.live.state import (
    _atomic_write_json as _atomic_write_json,
)
lazy from naughty.live.state import (
    _JsonlEventLogger as _JsonlEventLogger,
)
lazy from naughty.live.watchdog import (
    DEFAULT_STALE_FEED_MIN_SECS,
    DEFAULT_WATCHDOG_SECS,
    EquitySnapshotIntervalInput,
    StaleFeedError,
    StaleFeedTimeoutInput,
    SystemdNotifier,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)
lazy from naughty.streams import LiveAuxPollerProtocol as LiveAuxPollerProtocol

__all__ = [
    "DEFAULT_EQUITY_COMPACTION_INTERVAL_SECS",
    "DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS",
    "DEFAULT_EQUITY_RAW_RETENTION_SECS",
    "DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS",
    "DEFAULT_EVENTS_BACKUP_COUNT",
    "DEFAULT_EVENTS_MAX_BYTES",
    "DEFAULT_STALE_FEED_MIN_SECS",
    "DEFAULT_WATCHDOG_SECS",
    "EVENTS_FILENAME",
    "FLATTEN_REQUEST_FILENAME",
    "LEDGER_FILENAME",
    "LEDGER_SCHEMA_VERSION",
    "RUN_MANIFEST_FILENAME",
    "STRATEGY_STATE_ENVELOPE_VERSION",
    "CacheDatabaseConfig",
    "CapitalFlowRecord",
    "CellAlign",
    "CommandResult",
    "CommandRunner",
    "EquitySnapshotIntervalInput",
    "EquitySnapshotRecord",
    "ExecStyleLiteral",
    "FillRecord",
    "FlattenResult",
    "FleetRunEntry",
    "FundingRecord",
    "LedgerReport",
    "LedgerSummary",
    "LiveAuxPollerProtocol",
    "LiveLedger",
    "LiveLedgerObserver",
    "LiveLedgerReader",
    "LiveModeLiteral",
    "LiveResult",
    "LiveSubscriptionPlan",
    "LogSource",
    "ParityReport",
    "PositionRecord",
    "ReportSection",
    "ResolvedLogSource",
    "RunInspection",
    "RunManifest",
    "RunReportData",
    "RunStatus",
    "ServiceError",
    "ServiceInstallResult",
    "SessionMetaRecord",
    "SignalFeedProtocol",
    "StaleFeedError",
    "StaleFeedTimeoutInput",
    "StateDirLock",
    "StateDirLockError",
    "StopResult",
    "SystemdNotifier",
    "TargetModeLiteral",
    "TradeGwSignalFeed",
    "TradeRecord",
    "build_fleet_snapshot",
    "build_journalctl_command",
    "build_live_subscription_plan",
    "build_run_report",
    "build_service_exec_start",
    "consume_flatten_request",
    "default_command_runner",
    "default_run_name",
    "default_runs_root",
    "default_systemd_user_dir",
    "display_width",
    "flatten_run",
    "fleet_to_json_payload",
    "follow_events_log",
    "format_event_line",
    "format_fleet_table",
    "format_run_report",
    "has_flatten_request",
    "inspect_run_status",
    "install_and_start_service",
    "is_pid_alive",
    "list_runs",
    "live",
    "load_live_state",
    "load_run_manifest",
    "load_strategy_state",
    "mark_manifest_started",
    "mark_manifest_stopped",
    "pad_cell",
    "paper",
    "probe_state_lock",
    "read_events_log",
    "render_systemd_unit",
    "render_table",
    "report_to_json_payload",
    "resolve_equity_snapshot_interval_secs",
    "resolve_log_source",
    "resolve_run_dir",
    "resolve_stale_feed_timeout_secs",
    "sanitize_run_name",
    "save_run_manifest",
    "save_strategy_state",
    "signal_feed",
    "stop_run",
    "stream_journal_logs",
    "strip_ansi",
    "supports_unicode",
    "unit_name_for_run",
    "use_color",
    "verify_parity",
    "write_flatten_request",
]
