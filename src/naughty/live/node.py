"""Live, paper, and signal-feed ``LiveNode`` orchestration.

Provides ``nt.paper()``, ``nt.signal_feed()``, and ``nt.live()`` runners on top of
NautilusTrader v2 ``LiveNode``.
"""

import logging
import sys
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypedDict
lazy import contextlib
lazy import math
lazy import threading
lazy import time
lazy from collections.abc import Callable, Mapping, Sequence
lazy from dataclasses import asdict, replace
lazy from datetime import UTC, datetime
lazy from pathlib import Path
lazy from typing import Unpack

lazy from nautilus_trader.adapters.sandbox import SandboxExecutionClientFactory
lazy from nautilus_trader.common import DataActorConfig, Environment, LoggerConfig, LogLevel
lazy from nautilus_trader.execution import FeeModel
lazy from nautilus_trader.infrastructure import PostgresCacheConfig, RedisCacheConfig
lazy from nautilus_trader.live import (
    LiveDataEngineConfig,
    LiveExecutionEngineConfig,
    LiveNode,
)
lazy from nautilus_trader.model import (
    BarType,
    InstrumentId,
    OrderFilled,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    TraderId,
)

from naughty.live.feed import TradeGwSignalFeed
lazy from naughty.adapters.base import is_tradfi_reference_symbol
lazy from naughty.adapters.binance import Binance
lazy from naughty.adapters.hyperliquid import Hyperliquid
lazy from naughty.adapters.hyperliquid_ws import SUB_MINUTE_THRESHOLD_NS
lazy from naughty.adapters.live_venue import (
    LiveVenueAdapter,
    is_live_venue_adapter,
    resolve_live_venue,
)
lazy from naughty.adapters.oxarchive import OxArchive
lazy from naughty.adapters.tradfi import ParquetTradFi, YahooTradFi
lazy from naughty.compiler import NaughtyStrategy, RiskLimits
lazy from naughty.compiler.strategy import StrategyLifecycleObserver
lazy from naughty.expr import CompilationError, FfillLimitInput, parse_timeframe_ns
lazy from naughty.funding import FundingLedgerFSM, floor_hour_ns
lazy from naughty.live.bridge import _LiveAuxBridgeActor, build_live_subscription_plan
lazy from naughty.live.feed import ExecStyleLiteral, SignalFeedProtocol
lazy from naughty.live.ledger import (
    DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS,
    DEFAULT_EQUITY_RAW_RETENTION_SECS,
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    LiveLedger,
    LiveLedgerObserver,
)
lazy from naughty.live.service import (
    RUN_MANIFEST_FILENAME,
    load_run_manifest,
    mark_manifest_started,
    mark_manifest_stopped,
)
lazy from naughty.live.sinks import EventBus, EventSinkProtocol
lazy from naughty.live.state import (
    DEFAULT_EVENTS_BACKUP_COUNT,
    DEFAULT_EVENTS_MAX_BYTES,
    EVENTS_FILENAME,
    StateDirLock,
    _atomic_write_json,
    _JsonlEventLogger,
    consume_flatten_request,
    load_strategy_state,
    save_strategy_state,
)
lazy from naughty.live.watchdog import (
    EquitySnapshotIntervalInput,
    StaleFeedError,
    StaleFeedTimeoutInput,
    SystemdNotifier,
    require_finite_secs,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)
lazy from naughty.portfolio import model_exclude_symbols
lazy from naughty.runner.venues import Fees
lazy from naughty.strategy import (
    DurationKind,
    InstrumentsInput,
    StalePositionPolicy,
    Strategy,
    StrategyPlan,
    resolve_instrument_map,
)
lazy from naughty.streams import LiveAuxPollerProtocol, WarmupAdapterProtocol


class _PaperKwargs(TypedDict, total=False, closed=True):
    timeframe: str
    venue: str | LiveVenueAdapter | None
    instruments: InstrumentsInput | None
    symbol: str | None
    symbols: Sequence[str] | None
    capital: float
    fees: Fees | None
    fee_model: FeeModel | None
    settle_funding: bool
    ffill_limit: FfillLimitInput
    stale_position: StalePositionPolicy
    state_dir: str | Path | None
    run_name: str | None
    max_seconds: float | None
    hydrate_warmup: bool
    warmup_minutes: int
    warmup_bars: int | None
    trader_id: str
    api_key: str | None
    api_secret: str | None
    api_passphrase: str | None
    universe_refresh_secs: float | None
    timeout_connection_secs: int
    stop_event: threading.Event | None
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None
    log_level: str | None
    stale_stream_recovery: bool | None
    stale_feed_timeout: StaleFeedTimeoutInput
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput
    equity_raw_retention_secs: float | None
    equity_downsample_bucket_secs: float
    events_max_bytes: int | None
    events_backup_count: int
    cache_database_config: CacheDatabaseConfig | None
    data_engine_config: LiveDataEngineConfig | None
    exec_engine_config: LiveExecutionEngineConfig | None
    risk_limits: RiskLimits | None
    flatten_on_stop: bool
    on_disconnect: Literal["restart", "flatten_and_halt"]
    event_sink: EventSinkProtocol | None
    allocated_capital: float | None
    isolate_positions: bool
    _manifest_target: str | None


logger = logging.getLogger(__name__)

type LiveModeLiteral = Literal["paper", "live"]
type OnDisconnectLiteral = Literal["restart", "flatten_and_halt"]
type CacheDatabaseConfig = PostgresCacheConfig | RedisCacheConfig

_ON_DISCONNECT_POLICIES: Final[frozenset[str]] = frozenset({"restart", "flatten_and_halt"})

_STOP_WATCHER_POLL_SECS: Final[float] = 0.05
_MINUTE_NS: Final[int] = 60 * 1_000_000_000


@dataclass(frozen=True, slots=True)
class LiveResult:
    """Immutable summary returned when ``nt.paper()`` or ``nt.live()`` exits cleanly."""

    mode: LiveModeLiteral
    strategy_name: str
    trader_id: str
    timeframe: str
    environment: str
    traded_symbols: tuple[str, ...]
    reference_symbols: tuple[str, ...]
    elapsed_seconds: float
    quotes_received: int
    trades_received: int
    bars_received: int
    mark_updates: int
    index_updates: int
    funding_updates: int
    aux_updates: int
    warmup_bars_loaded: int
    last_prices: dict[str, float] = field(default_factory=dict)
    last_aux: dict[str, dict[str, float]] = field(default_factory=dict)
    state_path: Path | None = None
    events_path: Path | None = None
    funding_pnl: float = 0.0
    funding_settlements: int = 0
    strategy_state_path: Path | None = None
    ledger_path: Path | None = None
    signal_feed_url: str | None = None
    risk_tripped: bool = False
    risk_trip_reason: str | None = None
    risk_blocks: int = 0
    flattened_on_stop: bool = False

    def summary(self) -> str:
        """Human-readable one-line summary of the live/paper session."""
        return (
            f"LiveResult(mode={self.mode}, strategy={self.strategy_name!r}, "
            f"env={self.environment}, elapsed={self.elapsed_seconds:.2f}s, "
            f"quotes={self.quotes_received}, trades={self.trades_received}, "
            f"bars={self.bars_received}, aux={self.aux_updates})"
        )


def _extract_adapters(
    strategy: Strategy,
) -> tuple[
    LiveVenueAdapter | None,
    OxArchive | None,
    tuple[YahooTradFi | ParquetTradFi, ...],
    tuple[WarmupAdapterProtocol, ...],
    tuple[LiveAuxPollerProtocol, ...],
    tuple[Any, ...],
]:
    raw_adapters = strategy.adapters
    live_venue = next((a for a in raw_adapters if is_live_venue_adapter(a)), None)
    ox = next((a for a in raw_adapters if isinstance(a, OxArchive)), None)
    tradfi = tuple(a for a in raw_adapters if isinstance(a, YahooTradFi | ParquetTradFi))
    warmup = tuple(a for a in raw_adapters if isinstance(a, WarmupAdapterProtocol))
    custom_aux_pollers = tuple(a for a in raw_adapters if isinstance(a, LiveAuxPollerProtocol))
    return live_venue, ox, tradfi, warmup, custom_aux_pollers, raw_adapters


def _strategy_excluded_symbols(strategy: Strategy) -> frozenset[str]:
    """Collect symbols excluded by ``universe_spec`` and any attached ``PortfolioModel``."""
    excluded = set(strategy.universe_spec.exclude)
    w_spec = strategy.weights_spec
    if w_spec is not None and w_spec.model is not None:
        excluded.update(model_exclude_symbols(w_spec.model))
    return frozenset(excluded)


def _strategy_uses_dynamic_universe(
    strategy: Strategy,
    *,
    plan_probe: StrategyPlan | None = None,
    timeframe: str = "1m",
) -> bool:
    """Return ``True`` when ``strategy`` requires multi-symbol Hyperliquid universe discovery."""
    probe = strategy.inspect(timeframe=timeframe) if plan_probe is None else plan_probe
    uni = strategy.universe_spec
    return (
        probe.uses_portfolio_model
        or uni.is_ranked
        or uni.where is not None
        or probe.universe_where_slot is not None
        or any(s.is_cs for s in probe.slots)
    )


def _discover_venue_universe(
    live_venue: Any,
    *,
    exclude: set[str] | frozenset[str],
) -> list[str]:
    """Discover tradeable symbols from any ``LiveVenueAdapter`` or duck-typed venue adapter."""
    excl = set(exclude)
    discover_fn = getattr(live_venue, "discover_live_universe", None)
    if callable(discover_fn):
        return list(discover_fn(exclude=excl))
    fetch_fn = getattr(live_venue, "fetch_perp_universe", None)
    if callable(fetch_fn):
        return list(fetch_fn(exclude=excl))
    raise CompilationError(
        f"Live venue {live_venue!r} does not implement dynamic universe discovery. "
        "Pass explicit symbols=/instruments= or provide a universe_fetcher."
    )


def _build_live_instrument_map(
    strategy: Strategy,
    live_venue: Any,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    symbols: Sequence[str] | None = None,
    raw_adapters: Sequence[Any] = (),
    timeframe: str = "1m",
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    """Resolve traded venue instruments and optional non-tradeable reference symbols."""
    venue_name = str(getattr(live_venue, "venue_name", "HYPERLIQUID")).upper()
    venue_suffix = f".{venue_name}"
    if instruments is not None:
        resolved = {k: str(v) for k, v in resolve_instrument_map(instruments).items()}
    else:
        plan_probe = strategy.inspect(timeframe=timeframe)
        exclude_set = _strategy_excluded_symbols(strategy)
        traded_candidates = list(
            dict.fromkeys([*([] if symbol is None else [symbol]), *(symbols or ())])
        )
        if not traded_candidates:
            traded_candidates = list(dict.fromkeys(plan_probe.traded_symbols))
        if not traded_candidates:
            for ad in raw_adapters:
                cap = ad.capabilities()
                if cap.tradeable and cap.symbols:
                    traded_candidates = sorted(cap.symbols)
                    break
        if not traded_candidates and _strategy_uses_dynamic_universe(
            strategy, plan_probe=plan_probe, timeframe=timeframe
        ):
            venue_label = "Hyperliquid" if venue_name == "HYPERLIQUID" else venue_name
            try:
                traded_candidates = _discover_venue_universe(live_venue, exclude=exclude_set)
            except CompilationError:
                raise
            except Exception as exc:
                raise CompilationError(
                    f"Failed to discover {venue_label} universe for strategy "
                    f"{strategy.name!r}: {exc}. "
                    f"Pass explicit symbols=/instruments= or verify {venue_label} connectivity."
                ) from exc
            if not traded_candidates:
                raise CompilationError(
                    f"{venue_label} universe discovery returned zero tradeable symbols "
                    f"for strategy {strategy.name!r}."
                )
        if exclude_set:
            traded_candidates = [s for s in traded_candidates if s not in exclude_set]

        extra_refs = [*plan_probe.reference_symbols, *sorted(plan_probe.referenced_symbols)]
        syms = list(dict.fromkeys([*traded_candidates, *extra_refs]))
        if not any(not is_tradfi_reference_symbol(s) for s in syms):
            if isinstance(live_venue, Hyperliquid) or venue_name == "HYPERLIQUID":
                syms.insert(0, "xyz:XYZ100" if getattr(live_venue, "hip3", False) else "BTC")
            elif isinstance(live_venue, Binance) or venue_name == "BINANCE":
                syms.insert(0, "BTCUSDT")
            else:
                raise CompilationError(
                    f"No symbols specified for venue {venue_name!r}. "
                    "Pass symbol=..., symbols=[...], or instruments={...}."
                )

        resolved = {
            s: (
                f"{s.replace('^', '').replace('=F', 'F').upper()}.TRADFI"
                if is_tradfi_reference_symbol(s)
                else live_venue.resolve_instrument_id(s)
            )
            for s in syms
        }

    traded_syms = tuple(s for s, iid in resolved.items() if iid.endswith(venue_suffix))
    ref_syms = tuple(s for s, iid in resolved.items() if not iid.endswith(venue_suffix))
    return resolved, traded_syms, ref_syms


def _seed_from_warmup_frame(
    sym: str,
    wdf: Any,
    seeded_aux: dict[str, dict[str, float]],
    seeded_prices: dict[str, float],
) -> None:
    if wdf.is_empty():
        return
    last_row = wdf.row(-1, named=True)
    raw_close = last_row.get("close")
    if raw_close is not None and math.isfinite(c_val := float(raw_close)) and c_val > 0.0:
        seeded_prices[sym] = c_val
    aux_vals = {
        k: fv
        for k, v in last_row.items()
        if k not in ("ts_event", "timestamp", "open", "high", "low", "close", "volume")
        and v is not None
        and not isinstance(v, bool | str)
        and math.isfinite(fv := float(v))
    }
    if aux_vals:
        seeded_aux[sym] = aux_vals


def _resolve_htf_warmup_lookback(plan: StrategyPlan, htf: str, htf_ns: int) -> int:
    """Compute required historical bar lookback for coarser timeframe ``htf``."""
    base_req = max(1, int(plan.warmup_by_tf.get(htf, 0)))
    age_spec = plan.universe_spec.min_age_spec
    if (
        age_spec is not None
        and age_spec.kind is DurationKind.WALL
        and age_spec.nanoseconds is not None
    ):
        base_req = max(base_req, math.ceil(age_spec.nanoseconds / htf_ns) + 1)
    return base_req


def _hydrate_live_warmup(
    compiled: NaughtyStrategy,
    *,
    plan: StrategyPlan,
    timeframe: str,
    traded_syms: tuple[str, ...],
    ref_syms: tuple[str, ...],
    hydrate_warmup: bool,
    warmup_minutes: int,
    warmup_bars: int | None,
    warmup_adapters: tuple[WarmupAdapterProtocol, ...],
    ox_adapter: OxArchive | None,
    tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...],
    event_logger: _JsonlEventLogger | EventBus,
) -> tuple[int, dict[str, dict[str, float]], dict[str, float]]:
    warmup_bars_loaded = 0
    seeded_aux: dict[str, dict[str, float]] = {}
    seeded_prices: dict[str, float] = {}
    tf_ns = parse_timeframe_ns(timeframe)
    coarser_htfs = sorted(
        (
            (htf, htf_ns)
            for htf in plan.timeframes
            if htf != timeframe and (htf_ns := parse_timeframe_ns(htf)) > tf_ns
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    def _ingest_frames(frames: Mapping[str, Any], tf: str, *, allow_single: bool = False) -> None:
        nonlocal warmup_bars_loaded
        if not frames:
            return
        if allow_single and len(frames) == 1:
            sym0, wdf0 = next(iter(frames.items()))
            warmup_bars_loaded += int(
                compiled.naughty_hydrate_warmup_frame(sym0, wdf0, base_timeframe=tf)
            )
        else:
            warmup_bars_loaded += int(
                compiled.naughty_hydrate_warmup_frames(frames, base_timeframe=tf)
            )
        for sym, wdf in frames.items():
            _seed_from_warmup_frame(sym, wdf, seeded_aux, seeded_prices)

    if hydrate_warmup and warmup_adapters:
        min_bars = max(1, math.ceil((warmup_minutes * _MINUTE_NS) / tf_ns))
        base_lookback = (
            int(warmup_bars)
            if warmup_bars is not None
            else max(int(plan.warmup_by_tf.get(timeframe, 0)), min_bars)
        )
        schedule = [
            *(
                (htf, _resolve_htf_warmup_lookback(plan, htf, htf_ns))
                for htf, htf_ns in coarser_htfs
            ),
            (timeframe, base_lookback),
        ]
        for tf, lookback in schedule:
            for w_ad in warmup_adapters:
                _ingest_frames(
                    w_ad.hydrate_warmup_bulk(
                        traded_syms,
                        timeframe=tf,
                        lookback_bars=lookback,
                        required_streams=plan.required_streams,
                    ),
                    tf,
                )
    elif hydrate_warmup and ox_adapter is not None:
        req_streams = plan.required_streams or frozenset({"oi", "premium", "l1_depth_usd"})
        base_mins = (
            math.ceil((int(warmup_bars) * tf_ns) / _MINUTE_NS)
            if warmup_bars is not None
            else warmup_minutes
        )
        ox_schedule = [
            *(
                (
                    htf,
                    max(
                        1,
                        math.ceil(
                            (_resolve_htf_warmup_lookback(plan, htf, htf_ns) * htf_ns) / _MINUTE_NS
                        ),
                    ),
                    False,
                )
                for htf, htf_ns in coarser_htfs
            ),
            (timeframe, base_mins, True),
        ]
        for tf, lookback_mins, allow_single in ox_schedule:
            frames_ox = {
                sym: wdf
                for sym in traded_syms
                if not (
                    wdf := ox_adapter.hydrate_warmup(
                        sym,
                        lookback_minutes=lookback_mins,
                        timeframe=tf,
                        required_streams=req_streams,
                    )
                ).is_empty()
            }
            _ingest_frames(frames_ox, tf, allow_single=allow_single)
    elif hydrate_warmup:
        # Pure HL strategies without an external warmup adapter use native Strategy.request_bars.
        event_logger.log(
            "warmup_native_request_bars",
            timeframe=timeframe,
            traded_symbols=list(traded_syms),
            warmup_bars=warmup_bars,
        )

    if ref_syms and tradfi_adapters:
        for tf_ad in tradfi_adapters:
            try:
                bundle = tf_ad.load_backtest(plan, timeframe=timeframe, symbols=ref_syms)
            except Exception as exc:
                event_logger.log("warmup_warning", source=tf_ad.name, error=str(exc))
                continue
            if bundle is None or not bundle.bars:
                continue
            for r_sym, tf_frames in bundle.bars.items():
                if r_sym not in ref_syms:
                    continue
                for r_tf, r_df in tf_frames.items():
                    if r_df.is_empty():
                        continue
                    n_loaded = int(
                        compiled.naughty_hydrate_warmup_frame(r_sym, r_df, base_timeframe=r_tf)
                    )
                    if n_loaded > 0:
                        warmup_bars_loaded += n_loaded
                        if math.isfinite(last_c := float(r_df["close"][-1])):
                            seeded_prices[r_sym] = last_c

    return warmup_bars_loaded, seeded_aux, seeded_prices


def _sanitize_positive_price(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        as_double = getattr(raw, "as_double", None)
        px = float(as_double()) if callable(as_double) else float(raw)
    except TypeError, ValueError:
        return None
    return px if math.isfinite(px) and px > 0.0 else None


class _SignalFeedObserver:
    """``StrategyLifecycleObserver`` publishing position events immediately to a signal feed."""

    __slots__ = ("_feed", "_inner", "_last_prices", "_symbol_by_inst_id")

    def __init__(
        self,
        feed: SignalFeedProtocol,
        *,
        symbol_by_inst_id: Mapping[InstrumentId, str],
        last_prices: Mapping[str, float],
        inner: StrategyLifecycleObserver | None = None,
    ) -> None:
        self._feed = feed
        self._symbol_by_inst_id = symbol_by_inst_id
        self._last_prices = last_prices
        self._inner = inner

    def _publish(self, event: Any, strategy: NaughtyStrategy) -> None:
        inst_id = event.instrument_id
        sym = self._symbol_by_inst_id.get(inst_id)
        if sym is None:
            return
        try:
            net = float(strategy.portfolio.net_position(inst_id)) or 0.0
            px = _sanitize_positive_price(self._last_prices.get(sym))
            if px is None:
                px = _sanitize_positive_price(getattr(event, "last_px", None))
            prices = {sym: px} if px is not None else None
            self._feed.publish_many({sym: net}, prices=prices, ts_ns=int(event.ts_event))
        except Exception as exc:
            logger.warning("signal_feed position publish failed for %s: %s", sym, exc)

    def on_order_filled(self, event: OrderFilled, *, strategy: NaughtyStrategy) -> None:
        if self._inner is not None:
            self._inner.on_order_filled(event, strategy=strategy)

    def on_position_opened(self, event: PositionOpened, *, strategy: NaughtyStrategy) -> None:
        if self._inner is not None:
            self._inner.on_position_opened(event, strategy=strategy)
        self._publish(event, strategy)

    def on_position_changed(self, event: PositionChanged, *, strategy: NaughtyStrategy) -> None:
        if self._inner is not None:
            self._inner.on_position_changed(event, strategy=strategy)
        self._publish(event, strategy)

    def on_position_closed(self, event: PositionClosed, *, strategy: NaughtyStrategy) -> None:
        if self._inner is not None:
            self._inner.on_position_closed(event, strategy=strategy)
        self._publish(event, strategy)


def _wire_signal_feed(
    feed: SignalFeedProtocol,
    *,
    compiled: NaughtyStrategy,
    symbol_by_inst_id: Mapping[InstrumentId, str],
    last_prices: Mapping[str, float],
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
) -> Callable[[int, Mapping[str, float]], None]:
    """Attach zero-lag position publishing to ``compiled`` and return a heartbeat ``on_bar_step``.

    Composes cleanly with any existing ``StrategyLifecycleObserver`` (such as
    ``LiveLedgerObserver``) already attached to ``compiled``.
    """
    inst_by_sym = tuple((sym, inst_id) for inst_id, sym in symbol_by_inst_id.items())
    compiled.naughty_set_observer(
        _SignalFeedObserver(
            feed,
            symbol_by_inst_id=symbol_by_inst_id,
            last_prices=last_prices,
            inner=compiled._observer,
        )
    )

    def _step(ts_ns: int, closes: Mapping[str, float]) -> None:
        try:
            portfolio = compiled.portfolio
            targets = {
                sym: float(portfolio.net_position(inst_id)) or 0.0 for sym, inst_id in inst_by_sym
            }
            prices = {
                sym: px
                for sym, raw_px in closes.items()
                if (px := _sanitize_positive_price(raw_px)) is not None
            }
            feed.publish_many(targets, prices=prices, ts_ns=ts_ns)
        except Exception as exc:
            logger.warning("signal_feed bar heartbeat publish failed at %d: %s", ts_ns, exc)
        if on_bar_step is not None:
            on_bar_step(ts_ns, closes)

    return _step


def _resolve_log_level(log_level: str | None) -> LogLevel | None:
    if log_level is None:
        return None
    if not isinstance(log_level, str) or not log_level.strip():
        raise ValueError(f"log_level must be a non-empty level string or None, got {log_level!r}")
    try:
        return LogLevel(log_level.strip().upper())
    except ValueError as exc:
        valid = ", ".join(str(v) for v in LogLevel.variants())
        raise ValueError(f"Invalid log_level {log_level!r}; expected one of: {valid}") from exc


def _run_node(
    strategy: Strategy,
    *,
    mode: LiveModeLiteral,
    timeframe: str = "1m",
    venue: str | LiveVenueAdapter | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    state_dir: str | Path | None = None,
    run_name: str | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-001",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    api_passphrase: str | None = None,
    universe_refresh_secs: float | None = None,
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
    stale_stream_recovery: bool | None = None,
    stale_feed_timeout: StaleFeedTimeoutInput = "auto",
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput = (
        DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
    ),
    equity_raw_retention_secs: float | None = float(DEFAULT_EQUITY_RAW_RETENTION_SECS),
    equity_downsample_bucket_secs: float = float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS),
    events_max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES,
    events_backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT,
    max_retries: int | None = None,
    reconciliation: bool | None = None,
    reconciliation_lookback_mins: int | None = None,
    cache_database_config: CacheDatabaseConfig | None = None,
    data_engine_config: LiveDataEngineConfig | None = None,
    exec_engine_config: LiveExecutionEngineConfig | None = None,
    risk_limits: RiskLimits | None = None,
    flatten_on_stop: bool = False,
    on_disconnect: OnDisconnectLiteral = "restart",
    event_sink: EventSinkProtocol | None = None,
    allocated_capital: float | None = None,
    isolate_positions: bool = False,
    log_level: str | None = None,
    _manifest_target: str | None = None,
    signal_feed: SignalFeedProtocol | None = None,
) -> LiveResult:
    if not isinstance(on_disconnect, str) or on_disconnect not in _ON_DISCONNECT_POLICIES:
        raise ValueError(
            f"on_disconnect must be 'restart' or 'flatten_and_halt', got {on_disconnect!r}."
        )
    if on_disconnect == "flatten_and_halt" and state_dir is None:
        raise ValueError(
            "on_disconnect='flatten_and_halt' requires state_dir so halted state persists "
            "across process restarts."
        )
    if signal_feed is not None:
        if mode != "paper":
            raise ValueError(
                "signal_feed is only supported in paper mode; nt.live() would double-execute "
                "orders on Hyperliquid in addition to trade-gw."
            )
        target_mode = getattr(signal_feed, "target_mode", "qty")
        if target_mode != "qty":
            raise ValueError(
                f"signal_feed.target_mode must be 'qty' for paper-position publishing, "
                f"got {target_mode!r}. Paper publishing emits base-asset contract quantities "
                "from portfolio.net_position()."
            )
    if max_seconds is not None and (
        isinstance(max_seconds, bool)
        or not math.isfinite(float(max_seconds))
        or float(max_seconds) <= 0.0
    ):
        raise ValueError(f"max_seconds must be a positive finite float, got {max_seconds!r}")
    if warmup_bars is not None and (isinstance(warmup_bars, bool) or int(warmup_bars) <= 0):
        raise ValueError(f"warmup_bars must be a positive integer or None, got {warmup_bars!r}")
    if reconciliation_lookback_mins is not None and (
        isinstance(reconciliation_lookback_mins, bool) or int(reconciliation_lookback_mins) < 0
    ):
        raise ValueError(
            "reconciliation_lookback_mins must be a non-negative integer or None, "
            f"got {reconciliation_lookback_mins!r}"
        )
    if isinstance(timeout_connection_secs, bool) or int(timeout_connection_secs) <= 0:
        raise ValueError(
            f"timeout_connection_secs must be a positive integer, got {timeout_connection_secs!r}"
        )
    eff_equity_snapshot_interval_secs = resolve_equity_snapshot_interval_secs(
        equity_snapshot_interval_secs
    )
    require_finite_secs(
        equity_raw_retention_secs, "equity_raw_retention_secs", allow_zero=True, allow_none=True
    )
    require_finite_secs(equity_downsample_bucket_secs, "equity_downsample_bucket_secs")
    if events_max_bytes is not None and (
        isinstance(events_max_bytes, bool) or int(events_max_bytes) < 0
    ):
        raise ValueError(
            f"events_max_bytes must be a non-negative integer or None, got {events_max_bytes!r}"
        )
    if isinstance(events_backup_count, bool) or int(events_backup_count) < 0:
        raise ValueError(
            f"events_backup_count must be a non-negative integer, got {events_backup_count!r}"
        )
    eff_log_level = _resolve_log_level(log_level)
    # Eagerly validate non-'auto' stale_feed_timeout syntax before acquiring locks or adapters.
    if not (isinstance(stale_feed_timeout, str) and stale_feed_timeout.strip().lower() == "auto"):
        resolve_stale_feed_timeout_secs(
            stale_feed_timeout, timeframe=timeframe, has_continuous_feed=False
        )

    (
        attached_venue,
        ox_adapter,
        tradfi_adapters,
        warmup_adapters,
        all_aux_pollers,
        raw_adapters,
    ) = _extract_adapters(strategy)
    probe_syms = [
        *([symbol] if symbol else ()),
        *(symbols or ()),
        *(
            instruments.keys()
            if isinstance(instruments, Mapping)
            else (str(x) for x in instruments)
            if isinstance(instruments, list | tuple | set)
            else ()
        ),
    ]
    if probe_syms:
        default_hip3 = any(":" in s or "XYZ100" in s.upper() for s in probe_syms)
    else:
        default_hip3 = not _strategy_uses_dynamic_universe(strategy, timeframe=timeframe)

    if venue is not None:
        live_venue: LiveVenueAdapter = resolve_live_venue(venue, default_hip3=default_hip3)
    elif attached_venue is not None:
        live_venue = attached_venue
    else:
        live_venue = Hyperliquid(hip3=default_hip3)

    venue_name = live_venue.venue_name
    venue_suffix = f".{venue_name}"
    is_hl = isinstance(live_venue, Hyperliquid)

    inst_map, traded_syms, ref_syms = _build_live_instrument_map(
        strategy,
        live_venue,
        instruments,
        symbol,
        symbols=symbols,
        raw_adapters=raw_adapters,
        timeframe=timeframe,
    )
    if not traded_syms:
        raise CompilationError(
            f"No {venue_name} traded instruments resolved for live/paper execution. "
            f"Pass instruments={{...}} ending with {venue_suffix!r}, explicit symbols=[...], "
            "or attach a matching live venue adapter."
        )

    plan = strategy.inspect(timeframe=timeframe, instruments=inst_map)
    active_poller_pairs = [
        (p, s) for p in all_aux_pollers if plan.required_streams & (s := p.live_poll_streams())
    ]
    active_aux_pollers = tuple(p for p, _ in active_poller_pairs)
    custom_poll_streams = frozenset().union(*(s for _, s in active_poller_pairs))
    base_tf_ns = parse_timeframe_ns(timeframe)
    has_htf_bars = any(parse_timeframe_ns(tf) != base_tf_ns for tf in plan.timeframes)
    sub_plan = build_live_subscription_plan(
        plan.required_streams,
        min_resolution=plan.min_resolution,
        settle_funding=settle_funding,
        has_tradfi_adapters=bool(tradfi_adapters),
        has_oxarchive_adapter=ox_adapter is not None,
        custom_aux_poll_streams=custom_poll_streams,
        timeframe=timeframe,
        has_htf_bars=has_htf_bars,
        is_hyperliquid=is_hl,
    )
    # In paper mode on sub-minute timeframes, SandboxExecutionClient does not receive native
    # exchange bars; ensure L1 quotes flow into Nautilus DataEngine so simulated orders can fill.
    if (
        mode == "paper"
        and sub_plan.synthesize_sub_minute_bars
        and not sub_plan.quotes
        and not sub_plan.trades
    ):
        sub_plan = replace(sub_plan, quotes=True)

    has_continuous_feed = bool(
        sub_plan.quotes
        or sub_plan.trades
        or sub_plan.mark_prices
        or sub_plan.index_prices
        or sub_plan.asset_ctxs_ws
    )
    eff_stale_feed_timeout_secs = resolve_stale_feed_timeout_secs(
        stale_feed_timeout,
        timeframe=timeframe,
        has_continuous_feed=has_continuous_feed,
    )
    notifier = SystemdNotifier()
    if notifier.enabled:
        notifier.notify_status(f"Starting {strategy.name} ({timeframe})...")

    state_root = Path(state_dir) if state_dir is not None else None
    state_path = (state_root / "state.json") if state_root is not None else None
    strategy_state_path = (state_root / "strategy_state.json") if state_root is not None else None
    events_path = (state_root / EVENTS_FILENAME) if state_root is not None else None
    ledger_path: Path | None = None

    with contextlib.ExitStack() as stack:
        ledger: LiveLedger | None = None
        eff_run_name = run_name or (state_root.name if state_root is not None else strategy.name)
        eff_manifest_mode = "signal-feed" if signal_feed is not None else mode
        manifest_started = False
        unhandled_crash = False

        def _maybe_mark_manifest_stopped() -> None:
            if manifest_started and not unhandled_crash and state_root is not None:
                mark_manifest_stopped(state_root)

        if state_root is not None:
            stack.enter_context(StateDirLock(state_root))
            if (
                _manifest_target is not None
                or run_name is not None
                or (state_root / RUN_MANIFEST_FILENAME).is_file()
            ):
                existing_manifest = load_run_manifest(state_root)
                eff_target = (
                    _manifest_target
                    if _manifest_target is not None
                    else (
                        existing_manifest.target
                        if existing_manifest is not None and existing_manifest.target
                        else strategy.name
                    )
                )
                mark_manifest_started(
                    state_dir=state_root,
                    name=eff_run_name,
                    mode=eff_manifest_mode,
                    strategy_name=strategy.name,
                    target=eff_target,
                    timeframe=timeframe,
                    symbols=traded_syms,
                )
                manifest_started = True
                stack.callback(_maybe_mark_manifest_stopped)
            ledger = LiveLedger.for_state_dir(state_root)
            stack.callback(ledger.close)
            ledger_path = ledger.path

        jsonl_logger = _JsonlEventLogger(
            events_path,
            max_bytes=events_max_bytes,
            backup_count=events_backup_count,
        )
        stack.callback(jsonl_logger.close)
        event_bus = EventBus(
            jsonl_logger=jsonl_logger,
            ledger=ledger,
            sink=event_sink,
            run_name=eff_run_name,
        )
        stack.callback(event_bus.close)
        event_logger = event_bus
        close_fn = getattr(live_venue, "close", None)
        if callable(close_fn):
            stack.callback(close_fn)

        compiled: NaughtyStrategy = strategy.compile(
            instruments=inst_map,
            timeframe=timeframe,
            ffill_limit=ffill_limit,
            stale_position=stale_position,
            reference_only=ref_syms,
            risk_limits=risk_limits,
            flatten_on_stop=flatten_on_stop,
            allocated_capital=allocated_capital,
            isolate_positions=isolate_positions,
        )

        funding_ledger: FundingLedgerFSM | None = None
        if strategy_state_path is not None and strategy_state_path.is_file():
            saved_strat_bytes, saved_ledger = load_strategy_state(
                strategy_state_path,
                expected_strategy_name=strategy.name,
                expected_timeframe=timeframe,
                expected_plan_hash=compiled.naughty_plan_fingerprint(),
            )
            if saved_strat_bytes is not None:
                compiled.on_load(saved_strat_bytes)
                event_logger.log("state_restored", path=str(strategy_state_path))
            if saved_ledger is not None:
                funding_ledger = saved_ledger

        if funding_ledger is None and settle_funding:
            funding_ledger = FundingLedgerFSM(initial_watermark_ns=floor_hour_ns(time.time_ns()))
        if funding_ledger is not None:
            compiled.naughty_set_funding_pnl(funding_ledger.cumulative_funding)

        symbol_by_inst_id = {InstrumentId.from_str(inst_map[sym]): sym for sym in traded_syms}
        if ledger is not None:
            init_cap = (
                float(capital)
                if mode == "paper"
                else (float(allocated_capital) if allocated_capital is not None else 0.0)
            )
            ledger.record_session_start(
                run_name=eff_run_name,
                mode=eff_manifest_mode,
                strategy_name=strategy.name,
                trader_id=trader_id,
                timeframe=timeframe,
                environment=live_venue.environment_label,
                symbols=traded_syms,
                reference_symbols=ref_syms,
                initial_capital=init_cap,
                quote_currency=getattr(live_venue, "quote_currency", "USDC" if is_hl else "USDT"),
            )
            compiled.naughty_set_observer(
                LiveLedgerObserver(
                    ledger,
                    symbol_by_inst_id=symbol_by_inst_id,
                    funding_ledger=funding_ledger,
                    add_funding_to_equity=(mode == "paper"),
                )
            )

        venue_bar_types = tuple(
            bt
            for bt in compiled._subscribe_bar_types
            if str(bt.instrument_id).endswith(venue_suffix)
        )
        sub_minute_bar_types: dict[str, BarType] = {}
        native_bar_types: list[BarType] = []
        sub_tapes = compiled._tape.sub_tapes
        bt_to_feed = compiled._bar_type_to_feed
        for bt in venue_bar_types:
            feed = bt_to_feed.get(bt)
            if is_hl and feed is not None:
                sub_tf = sub_tapes[feed[0]]
                if sub_tf.tf_ns < SUB_MINUTE_THRESHOLD_NS:
                    if sub_tf.tf_ns != base_tf_ns:
                        raise CompilationError(
                            f"Unsupported auxiliary sub-minute Hyperliquid timeframe "
                            f"{sub_tf.timeframe!r} with base timeframe {timeframe!r}; Hyperliquid "
                            "trades-WS synthesis supports only the base sub-minute timeframe "
                            "(use CausalBarRollup or >= 1m higher timeframes)."
                        )
                    sym = symbol_by_inst_id.get(bt.instrument_id)
                    if sym is not None:
                        sub_minute_bar_types[sym] = bt
                    continue
            native_bar_types.append(bt)
        compiled.naughty_set_subscribed_bar_types(tuple(native_bar_types))

        if hydrate_warmup and notifier.enabled:
            notifier.notify_status(f"Hydrating warmup for {strategy.name}...")
        warmup_bars_loaded, seeded_aux, seeded_prices = _hydrate_live_warmup(
            compiled,
            plan=plan,
            timeframe=timeframe,
            traded_syms=traded_syms,
            ref_syms=ref_syms,
            hydrate_warmup=hydrate_warmup,
            warmup_minutes=warmup_minutes,
            warmup_bars=warmup_bars,
            warmup_adapters=warmup_adapters,
            ox_adapter=ox_adapter,
            tradfi_adapters=tradfi_adapters,
            event_logger=event_logger,
        )

        live_node_cls = getattr(sys.modules.get("naughty.live"), "LiveNode", LiveNode)
        builder = live_node_cls.builder(
            trader_id,
            TraderId(trader_id),
            Environment.SANDBOX if mode == "paper" else Environment.LIVE,
        )
        eff_stale_recovery = True if stale_stream_recovery is None else bool(stale_stream_recovery)
        data_cfg_kwargs: dict[str, Any] = {}
        if is_hl:
            data_cfg_kwargs["stale_stream_recovery_enabled"] = eff_stale_recovery
        else:
            if api_key is not None:
                data_cfg_kwargs["api_key"] = api_key
            if api_secret is not None:
                data_cfg_kwargs["api_secret"] = api_secret
            if api_passphrase is not None:
                data_cfg_kwargs["api_passphrase"] = api_passphrase
            if max_retries is not None:
                data_cfg_kwargs["max_retries"] = max_retries
        builder.add_data_client(
            venue_name,
            live_venue.build_data_client_factory(),
            live_venue.build_data_client_config(**data_cfg_kwargs),
        )
        if mode == "paper":
            builder.add_simulated_exec_client(
                venue_name,
                SandboxExecutionClientFactory(),
                live_venue.build_sandbox_exec_config(
                    capital=capital, fees=fees, fee_model=fee_model
                ),
            )
        else:
            exec_cfg_kwargs: dict[str, Any] = {}
            if is_hl:
                exec_cfg_kwargs.update(
                    private_key=private_key,
                    account_address=account_address,
                    vault_address=vault_address,
                    max_retries=max_retries,
                )
            else:
                if api_key is not None:
                    exec_cfg_kwargs["api_key"] = api_key
                if api_secret is not None:
                    exec_cfg_kwargs["api_secret"] = api_secret
                if api_passphrase is not None:
                    exec_cfg_kwargs["api_passphrase"] = api_passphrase
                if max_retries is not None:
                    exec_cfg_kwargs["max_retries"] = max_retries
            builder.add_exec_client(
                venue_name,
                live_venue.build_exec_client_factory(),
                live_venue.build_live_exec_config(**exec_cfg_kwargs),
            )
        if cache_database_config is not None:
            builder.with_cache_database_factory(cache_database_config)
            builder.with_load_state(True)
            builder.with_save_state(True)
        if data_engine_config is not None:
            builder.with_data_engine_config(data_engine_config)
        if exec_engine_config is not None:
            builder.with_exec_engine_config(exec_engine_config)
        if reconciliation is not None:
            builder.with_reconciliation(bool(reconciliation))
        if reconciliation_lookback_mins is not None:
            builder.with_reconciliation_lookback_mins(int(reconciliation_lookback_mins))
        builder.with_timeout_connection_secs(int(timeout_connection_secs))
        builder.with_timeout_disconnection_secs(2)
        builder.with_delay_post_stop_secs(
            2 if (mode == "live" or flatten_on_stop or on_disconnect == "flatten_and_halt") else 1
        )
        if eff_log_level is not None:
            builder.with_logging(LoggerConfig(stdout_level=eff_log_level, print_config=False))
        node = builder.build()

        handle = node.handle()

        def _safe_stop() -> None:
            with contextlib.suppress(Exception):
                handle.stop()

        compiled.naughty_set_risk_callback(lambda ev, fields: event_logger.log(ev, **fields))
        compiled.naughty_set_stop_callback(_safe_stop)
        if state_root is not None:
            _sr = state_root
            compiled.naughty_set_flatten_request_checker(lambda: consume_flatten_request(_sr))
        if isinstance(signal_feed, TradeGwSignalFeed):
            prev_disconnect_cb = signal_feed._on_disconnect_timeout

            def _chained_disconnect_cb(info: dict[str, Any]) -> None:
                event_logger.log(
                    "signal_feed_disconnect_timeout",
                    severity="critical",
                    **info,
                )
                if prev_disconnect_cb is not None:
                    prev_disconnect_cb(info)

            signal_feed.set_disconnect_timeout_callback(_chained_disconnect_cb)
            stack.callback(signal_feed.set_disconnect_timeout_callback, prev_disconnect_cb)

        bridge = _LiveAuxBridgeActor(DataActorConfig())
        effective_on_bar_step = on_bar_step
        if signal_feed is not None:
            effective_on_bar_step = _wire_signal_feed(
                signal_feed,
                compiled=compiled,
                symbol_by_inst_id=symbol_by_inst_id,
                last_prices=bridge.last_prices,
                on_bar_step=on_bar_step,
            )
        used_dynamic_discovery = (
            instruments is None
            and symbol is None
            and not symbols
            and _strategy_uses_dynamic_universe(strategy, plan_probe=plan, timeframe=timeframe)
        )
        eff_universe_refresh_secs: float | None
        if universe_refresh_secs is None:
            eff_universe_refresh_secs = 300.0 if used_dynamic_discovery else None
        elif isinstance(universe_refresh_secs, bool) or not math.isfinite(
            float(universe_refresh_secs)
        ):
            raise ValueError(
                f"universe_refresh_secs must be a non-negative finite float or None, "
                f"got {universe_refresh_secs!r}"
            )
        elif float(universe_refresh_secs) < 0.0:
            raise ValueError(f"universe_refresh_secs must be >= 0, got {universe_refresh_secs!r}")
        elif float(universe_refresh_secs) == 0.0:
            eff_universe_refresh_secs = None
        else:
            eff_universe_refresh_secs = float(universe_refresh_secs)

        bridge.configure(
            compiled_strategy=compiled,
            symbol_by_inst_id=symbol_by_inst_id,
            hl_adapter=live_venue if is_hl else None,
            live_venue=live_venue,
            tradfi_adapters=tradfi_adapters,
            event_logger=event_logger,
            mode=mode,
            strategy_name=strategy.name,
            trader_id=trader_id,
            timeframe=timeframe,
            traded_symbols=traded_syms,
            reference_symbols=ref_syms,
            subscription_plan=sub_plan,
            funding_ledger=funding_ledger,
            ledger=ledger,
            strategy_state_path=strategy_state_path,
            ox_adapter=ox_adapter,
            custom_aux_pollers=active_aux_pollers,
            required_streams=plan.required_streams,
            on_bar_step=effective_on_bar_step,
            max_seconds=max_seconds,
            stop_callback=_safe_stop,
            sub_minute_bar_types=sub_minute_bar_types,
            equity_snapshot_interval_secs=eff_equity_snapshot_interval_secs,
            equity_raw_retention_secs=equity_raw_retention_secs,
            equity_downsample_bucket_secs=equity_downsample_bucket_secs,
            stale_feed_timeout_secs=eff_stale_feed_timeout_secs,
            systemd_notifier=notifier if notifier.enabled else None,
            universe_refresh_secs=eff_universe_refresh_secs,
            universe_exclude=_strategy_excluded_symbols(strategy),
            on_disconnect=on_disconnect,
            state_root=state_root,
        )
        bridge.last_aux.update(seeded_aux)
        bridge.last_prices.update(seeded_prices)

        node.add_actor(bridge)
        node.add_strategy(compiled)

        if signal_feed is not None and not signal_feed.is_running:
            stack.callback(signal_feed.stop)
            signal_feed.start()

        stop_watcher: threading.Thread | None = None
        watcher_done = threading.Event()
        t0 = time.monotonic()

        if stop_event is not None:

            def _watch_stop_event() -> None:
                while not watcher_done.is_set():
                    if stop_event.wait(timeout=_STOP_WATCHER_POLL_SECS):
                        _safe_stop()
                        return

            stop_watcher = threading.Thread(
                target=_watch_stop_event,
                name=f"naughty-stop-watcher-{trader_id}",
                daemon=True,
            )
            stop_watcher.start()

        try:
            node.run()
        except Exception as exc:
            unhandled_crash = True
            event_logger.log(
                "session_error",
                severity="critical",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        finally:
            watcher_done.set()
            if stop_watcher is not None and stop_watcher.is_alive():
                stop_watcher.join(timeout=1.0)
            bridge.shutdown(reason="stale_feed" if bridge.stale_feed_tripped else "shutdown")
            if ledger is not None:
                try:
                    ledger.record_session_stop(stopped_at_ns=time.time_ns())
                except Exception as exc:
                    event_logger.log("ledger_stop_warning", error=str(exc))
            if strategy_state_path is not None:
                try:
                    save_strategy_state(strategy_state_path, compiled, funding_ledger)
                except Exception as exc:
                    event_logger.log("checkpoint_warning", reason="shutdown", error=str(exc))
            node.dispose()

        final_traded_syms = bridge.traded_symbols
        rg = compiled.risk_guard
        result = LiveResult(
            mode=mode,
            strategy_name=strategy.name,
            trader_id=trader_id,
            timeframe=timeframe,
            environment=live_venue.environment_label,
            traded_symbols=final_traded_syms,
            reference_symbols=ref_syms,
            elapsed_seconds=time.monotonic() - t0,
            quotes_received=bridge.quotes_received,
            trades_received=bridge.trades_received,
            bars_received=bridge.bars_received,
            mark_updates=bridge.mark_updates,
            index_updates=bridge.index_updates,
            funding_updates=bridge.funding_updates,
            aux_updates=bridge.aux_updates,
            warmup_bars_loaded=warmup_bars_loaded,
            last_prices=dict(bridge.last_prices),
            last_aux={k: dict(v) for k, v in bridge.last_aux.items()},
            state_path=state_path,
            events_path=events_path,
            funding_pnl=funding_ledger.cumulative_funding if funding_ledger is not None else 0.0,
            funding_settlements=funding_ledger.settlement_seq if funding_ledger is not None else 0,
            strategy_state_path=strategy_state_path,
            ledger_path=ledger_path,
            signal_feed_url=(signal_feed.url if signal_feed is not None else None),
            risk_tripped=bool(rg is not None and rg.is_tripped),
            risk_trip_reason=(
                rg.trip_record.reason if rg is not None and rg.trip_record is not None else None
            ),
            risk_blocks=int(compiled.naughty_diagnostics().get("risk_blocks", 0)),
            flattened_on_stop=bool(compiled.flattened_on_stop),
        )

        if state_path is not None:
            _atomic_write_json(
                state_path,
                {
                    "saved_at_utc": datetime.now(tz=UTC).isoformat(),
                    **asdict(result),
                    "coin_ids": [live_venue.canonical_symbol(s) for s in final_traded_syms],
                },
            )

        if bridge.stale_feed_tripped:
            timeout_val = eff_stale_feed_timeout_secs or 0.0
            raise StaleFeedError(
                f"Stale market-data feed detected for {strategy.name!r} ({timeframe}): "
                f"no live market events received for {bridge.stale_feed_elapsed_secs:.1f}s "
                f"(timeout={timeout_val:.1f}s).",
                elapsed_secs=bridge.stale_feed_elapsed_secs,
                timeout_secs=timeout_val,
                result=result,
            )

        return result


def paper(
    strategy: Strategy,
    *,
    timeframe: str = "1m",
    venue: str | LiveVenueAdapter | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    state_dir: str | Path | None = None,
    run_name: str | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-PAPER",
    api_key: str | None = None,
    api_secret: str | None = None,
    api_passphrase: str | None = None,
    universe_refresh_secs: float | None = None,
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
    stale_stream_recovery: bool | None = None,
    stale_feed_timeout: StaleFeedTimeoutInput = "auto",
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput = (
        DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
    ),
    equity_raw_retention_secs: float | None = float(DEFAULT_EQUITY_RAW_RETENTION_SECS),
    equity_downsample_bucket_secs: float = float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS),
    events_max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES,
    events_backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT,
    cache_database_config: CacheDatabaseConfig | None = None,
    data_engine_config: LiveDataEngineConfig | None = None,
    exec_engine_config: LiveExecutionEngineConfig | None = None,
    risk_limits: RiskLimits | None = None,
    flatten_on_stop: bool = False,
    on_disconnect: OnDisconnectLiteral = "restart",
    event_sink: EventSinkProtocol | None = None,
    allocated_capital: float | None = None,
    isolate_positions: bool = False,
    log_level: str | None = None,
    _manifest_target: str | None = None,
    signal_feed: SignalFeedProtocol | None = None,
) -> LiveResult:
    """Run ``strategy`` in paper-trading mode against live exchange market data + Nautilus Sandbox.

    Uses NautilusTrader v2's native data client for the configured ``venue`` (default
    ``Hyperliquid``, or any ``LiveVenueAdapter`` such as ``Binance`` or ``NautilusVenue``)
    paired with ``SandboxExecutionClient``, capability-driven market data subscriptions,
    ``FundingLedgerFSM`` for hourly ``:00`` perpetual funding accounting, and
    atomic ``state_dir`` persistence protected by an exclusive ``.lock`` file.

    When ``signal_feed`` is provided (must have ``target_mode == "qty"``), position
    open/change/close events immediately publish updated per-symbol net quantities and
    each bar close emits a full-universe heartbeat snapshot. Lifecycle ownership: if
    ``signal_feed.is_running`` is ``False``, ``paper()`` starts it right before
    ``node.run()`` and stops it on exit; if already running, the caller retains
    start/stop ownership.
    """
    return _run_node(
        strategy,
        mode="paper",
        timeframe=timeframe,
        venue=venue,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        capital=capital,
        fees=fees,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ffill_limit=ffill_limit,
        stale_position=stale_position,
        state_dir=state_dir,
        run_name=run_name,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        warmup_bars=warmup_bars,
        trader_id=trader_id,
        api_key=api_key,
        api_secret=api_secret,
        api_passphrase=api_passphrase,
        universe_refresh_secs=universe_refresh_secs,
        timeout_connection_secs=timeout_connection_secs,
        stop_event=stop_event,
        on_bar_step=on_bar_step,
        stale_stream_recovery=stale_stream_recovery,
        stale_feed_timeout=stale_feed_timeout,
        equity_snapshot_interval_secs=equity_snapshot_interval_secs,
        equity_raw_retention_secs=equity_raw_retention_secs,
        equity_downsample_bucket_secs=equity_downsample_bucket_secs,
        events_max_bytes=events_max_bytes,
        events_backup_count=events_backup_count,
        cache_database_config=cache_database_config,
        data_engine_config=data_engine_config,
        exec_engine_config=exec_engine_config,
        risk_limits=risk_limits,
        flatten_on_stop=flatten_on_stop,
        on_disconnect=on_disconnect,
        event_sink=event_sink,
        allocated_capital=allocated_capital,
        isolate_positions=isolate_positions,
        log_level=log_level,
        _manifest_target=_manifest_target,
        signal_feed=signal_feed,
    )


def signal_feed(
    strategy: Strategy,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    account: str | None = None,
    auth_token: str | None = None,
    symbol_map: Mapping[str, str] | None = None,
    max_notional_usd: float | None = None,
    advertise_url: str | None = None,
    exec_style: ExecStyleLiteral = "market",
    disconnect_flatten_after_ms: int = 30_000,
    announce: bool = True,
    **paper_kwargs: Unpack[_PaperKwargs],
) -> LiveResult:
    """Run ``strategy`` in paper mode while broadcasting desired positions to trade-gw.

    Convenience wrapper that constructs a ``TradeGwSignalFeed`` (with
    ``strategy=strategy.name`` and ``target_mode="qty"``) and delegates to
    :func:`paper` with all remaining keyword arguments forwarded.

    Market data comes from NautilusTrader's Hyperliquid data client and fills are
    simulated by the Nautilus sandbox. Position opens, changes, and closes publish
    immediately with zero bar lag, and each bar close emits a full-universe heartbeat
    snapshot over a local WebSocket; trade-gw routes intents to whichever account is
    selected in its dashboard. Naughty never places an exchange order in this mode.
    """
    active_feed = TradeGwSignalFeed(
        strategy=strategy.name,
        host=host,
        port=port,
        account=account,
        auth_token=auth_token,
        symbol_map=symbol_map,
        max_notional_usd=max_notional_usd,
        advertise_url=advertise_url,
        exec_style=exec_style,
        disconnect_flatten_after_ms=disconnect_flatten_after_ms,
        announce=announce,
    )
    return paper(strategy, signal_feed=active_feed, **paper_kwargs)


def live(
    strategy: Strategy,
    *,
    timeframe: str = "1m",
    venue: str | LiveVenueAdapter | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    settle_funding: bool = True,
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    state_dir: str | Path | None = None,
    run_name: str | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-LIVE",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    api_passphrase: str | None = None,
    universe_refresh_secs: float | None = None,
    confirm_live: bool = False,
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
    stale_stream_recovery: bool | None = None,
    stale_feed_timeout: StaleFeedTimeoutInput = "auto",
    equity_snapshot_interval_secs: EquitySnapshotIntervalInput = (
        DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS
    ),
    equity_raw_retention_secs: float | None = float(DEFAULT_EQUITY_RAW_RETENTION_SECS),
    equity_downsample_bucket_secs: float = float(DEFAULT_EQUITY_DOWNSAMPLE_BUCKET_SECS),
    events_max_bytes: int | None = DEFAULT_EVENTS_MAX_BYTES,
    events_backup_count: int = DEFAULT_EVENTS_BACKUP_COUNT,
    max_retries: int | None = None,
    reconciliation: bool | None = None,
    reconciliation_lookback_mins: int | None = None,
    cache_database_config: CacheDatabaseConfig | None = None,
    data_engine_config: LiveDataEngineConfig | None = None,
    exec_engine_config: LiveExecutionEngineConfig | None = None,
    risk_limits: RiskLimits | None = None,
    flatten_on_stop: bool = False,
    on_disconnect: OnDisconnectLiteral = "restart",
    event_sink: EventSinkProtocol | None = None,
    allocated_capital: float | None = None,
    isolate_positions: bool = False,
    log_level: str | None = None,
    _manifest_target: str | None = None,
) -> LiveResult:
    """Run ``strategy`` live with real capital on the configured NautilusTrader v2 venue.

    Uses the attached ``LiveVenueAdapter`` or ``venue=`` override (default ``Hyperliquid``,
    plus ``Binance`` or any ``NautilusVenue``).

    Safety guard: requires explicit ``confirm_live=True`` to prevent accidental live order routing.
    """
    if not confirm_live:
        raise RuntimeError(
            "nt.live() places real orders with real capital. "
            "Pass confirm_live=True explicitly (or use nt.paper() for simulated execution)."
        )
    return _run_node(
        strategy,
        mode="live",
        timeframe=timeframe,
        venue=venue,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        settle_funding=settle_funding,
        ffill_limit=ffill_limit,
        stale_position=stale_position,
        state_dir=state_dir,
        run_name=run_name,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        warmup_bars=warmup_bars,
        trader_id=trader_id,
        private_key=private_key,
        account_address=account_address,
        vault_address=vault_address,
        api_key=api_key,
        api_secret=api_secret,
        api_passphrase=api_passphrase,
        universe_refresh_secs=universe_refresh_secs,
        timeout_connection_secs=timeout_connection_secs,
        stop_event=stop_event,
        on_bar_step=on_bar_step,
        stale_stream_recovery=stale_stream_recovery,
        stale_feed_timeout=stale_feed_timeout,
        equity_snapshot_interval_secs=equity_snapshot_interval_secs,
        equity_raw_retention_secs=equity_raw_retention_secs,
        equity_downsample_bucket_secs=equity_downsample_bucket_secs,
        events_max_bytes=events_max_bytes,
        events_backup_count=events_backup_count,
        max_retries=max_retries,
        reconciliation=reconciliation,
        reconciliation_lookback_mins=reconciliation_lookback_mins,
        cache_database_config=cache_database_config,
        data_engine_config=data_engine_config,
        exec_engine_config=exec_engine_config,
        risk_limits=risk_limits,
        flatten_on_stop=flatten_on_stop,
        on_disconnect=on_disconnect,
        event_sink=event_sink,
        allocated_capital=allocated_capital,
        isolate_positions=isolate_positions,
        log_level=log_level,
        _manifest_target=_manifest_target,
    )


__all__ = [
    "CacheDatabaseConfig",
    "LiveModeLiteral",
    "LiveResult",
    "OnDisconnectLiteral",
    "_build_live_instrument_map",
    "live",
    "paper",
    "signal_feed",
]
