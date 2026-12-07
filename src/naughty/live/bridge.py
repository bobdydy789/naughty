"""Capability-driven live subscription planning and Nautilus auxiliary bridge DataActor."""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_CLIENT_ID,
    HyperliquidAllDexsAssetCtxs,
    HyperliquidOpenInterest,
)
from nautilus_trader.common import DataActor, DataActorConfig
from nautilus_trader.model import AggressorSide, CustomData, DataType, InstrumentId

from naughty.adapters.hyperliquid import (
    Hyperliquid,
    canonical_hl_coin,
    parse_all_dex_asset_ctx_entry,
)
from naughty.adapters.tradfi import ParquetTradFi, YahooTradFi
from naughty.expr import parse_timeframe_ns
from naughty.funding import FundingLedgerFSM, floor_hour_ns
from naughty.live.state import _JsonlEventLogger, save_strategy_state
from naughty.streams import AUX_STREAM_DATA_TYPE, AuxStreamUpdate

if TYPE_CHECKING:
    from pathlib import Path

    from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

    from naughty.adapters.oxarchive import (
        LiquidationTick,
        OxArchive,
        OxArchiveLiveLiquidationStream,
    )

logger = logging.getLogger(__name__)

_HOUR_NS: Final[int] = 3_600 * 1_000_000_000
_QUOTE_STREAMS: Final[frozenset[str]] = frozenset({"spread", "bid_sz", "ask_sz", "l1_depth_usd"})
_TRADE_STREAMS: Final[frozenset[str]] = frozenset({"buy_vol", "sell_vol"})
_ASSET_CTX_POLL_STREAMS: Final[frozenset[str]] = frozenset({"oi", "premium"})
_MARK_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"mark_px", "premium"})
_INDEX_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"oracle_px", "premium"})
_LIQUIDATION_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_MAX_REF_BAR_QUEUE: Final[int] = 4_096
_FLOW_BUCKET_CAP: Final[int] = 4
_LOG_SAMPLE_INITIAL: Final[int] = 3
_LOG_SAMPLE_EVERY: Final[int] = 50
_HL_POLL_TIMEOUT_SECS: Final[float] = 4.0
_POLL_JOIN_TIMEOUT_SECS: Final[float] = 4.5


_ALL_DEXS_ASSET_CTXS_DATA_TYPE: Final[DataType] = DataType(HyperliquidAllDexsAssetCtxs.__name__)


@dataclass(frozen=True, slots=True)
class LiveSubscriptionPlan:
    """Explicit capability-driven subscription mask for ``_LiveAuxBridgeActor``."""

    quotes: bool = False
    trades: bool = False
    mark_prices: bool = False
    index_prices: bool = False
    funding_rates: bool = True
    asset_ctxs_ws: bool = False
    poll_asset_ctxs: bool = False
    poll_tradfi: bool = False
    liquidations: bool = False

    @property
    def needs_poller_thread(self) -> bool:
        return self.poll_asset_ctxs or self.poll_tradfi


def build_live_subscription_plan(
    required_streams: frozenset[str],
    *,
    min_resolution: str = "bar",
    settle_funding: bool = True,
    has_tradfi_adapters: bool = False,
    has_oxarchive_adapter: bool = False,
) -> LiveSubscriptionPlan:
    """Derive the minimal set of live subscriptions from static strategy capabilities."""
    is_tick = str(min_resolution).strip().lower() == "tick"
    return LiveSubscriptionPlan(
        quotes=is_tick or bool(required_streams & _QUOTE_STREAMS),
        trades=is_tick or bool(required_streams & _TRADE_STREAMS),
        mark_prices=bool(required_streams & _MARK_PRICE_STREAMS),
        index_prices=bool(required_streams & _INDEX_PRICE_STREAMS),
        funding_rates=bool(settle_funding) or ("funding" in required_streams),
        asset_ctxs_ws=bool(required_streams & _ASSET_CTX_POLL_STREAMS),
        poll_asset_ctxs=False,
        poll_tradfi=bool(has_tradfi_adapters),
        liquidations=bool(required_streams & _LIQUIDATION_STREAMS) and bool(has_oxarchive_adapter),
    )


class _PollPayloadKind(StrEnum):
    """Discriminant for background poller queue items delivered to the Nautilus event loop."""

    AUX = "aux"
    REF_BAR = "ref_bar"


@dataclass(frozen=True, slots=True)
class _PollQueueItem:
    """Typed queue message bridging background REST pollers to ``_LiveAuxBridgeStrategy``."""

    kind: _PollPayloadKind
    symbol: str
    ts_event: int
    aux_values: dict[str, float] = field(default_factory=dict)
    open: float = math.nan
    high: float = math.nan
    low: float = math.nan
    close: float = math.nan
    volume: float = 0.0
    timeframe: str | None = None


class _CoalescingPollBuffer:
    """Thread-safe bounded poll buffer coalescing latest ``AUX`` updates per symbol.

    Prevents unbounded memory growth and event-loop drain storms on bar-only multi-asset
    strategies while keeping ``REF_BAR`` deliveries bounded via ``deque(maxlen=...)``.
    """

    __slots__ = ("_aux_by_symbol", "_has_items", "_lock", "_ref_bars")

    def __init__(self, *, max_ref_bars: int = _MAX_REF_BAR_QUEUE) -> None:
        self._lock = threading.Lock()
        self._aux_by_symbol: dict[str, _PollQueueItem] = {}
        self._ref_bars: deque[_PollQueueItem] = deque(maxlen=max_ref_bars)
        self._has_items: bool = False

    def put(self, item: _PollQueueItem) -> None:
        with self._lock:
            if item.kind is _PollPayloadKind.AUX:
                prev = self._aux_by_symbol.get(item.symbol)
                if prev is not None:
                    merged_vals = dict(prev.aux_values)
                    merged_vals.update(item.aux_values)
                    self._aux_by_symbol[item.symbol] = _PollQueueItem(
                        kind=_PollPayloadKind.AUX,
                        symbol=item.symbol,
                        ts_event=max(prev.ts_event, item.ts_event),
                        aux_values=merged_vals,
                    )
                else:
                    self._aux_by_symbol[item.symbol] = item
            else:
                self._ref_bars.append(item)
            self._has_items = True

    def has_pending(self) -> bool:
        return self._has_items

    def __bool__(self) -> bool:
        return self._has_items

    def __len__(self) -> int:
        with self._lock:
            return len(self._aux_by_symbol) + len(self._ref_bars)

    def drain(self) -> list[_PollQueueItem]:
        if not self._has_items:
            return []
        with self._lock:
            if not self._aux_by_symbol and not self._ref_bars:
                self._has_items = False
                return []
            items: list[_PollQueueItem] = list(self._aux_by_symbol.values())
            self._aux_by_symbol.clear()
            if self._ref_bars:
                items.extend(self._ref_bars)
                self._ref_bars.clear()
            self._has_items = False
            return items


_DEFAULT_FULL_SUB_PLAN: Final[LiveSubscriptionPlan] = LiveSubscriptionPlan(
    quotes=True,
    trades=True,
    mark_prices=True,
    index_prices=True,
    funding_rates=True,
    asset_ctxs_ws=True,
    poll_asset_ctxs=False,
    poll_tradfi=False,
    liquidations=False,
)


class _LiveAuxBridgeActor(DataActor):
    """Lightweight Nautilus v2 ``DataActor`` bridging live HL/TradFi aux feeds into NaughtyStrategy.

    Runs on the exact same single-threaded Nautilus event loop as the compiled
    ``NaughtyStrategy`` so all ``AuxStreamUpdate`` publishing, funding ledger, and periodic
    state checkpoint operations are 100% thread-safe.
    """

    def __init__(
        self,
        config: DataActorConfig | NautilusStrategyConfig | None = None,
    ) -> None:
        super().__init__(config if config is not None else DataActorConfig())
        self._compiled: Any = None
        self._set_aux_fn: Callable[..., Any] | None = None
        self._update_ref_bar_fn: Callable[..., Any] | None = None
        self._symbol_by_inst_id: dict[InstrumentId, str] = {}
        self._symbol_by_inst_id_str: dict[str, str] = {}
        self._hl: Hyperliquid | None = None
        self._ox: OxArchive | None = None
        self._tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...] = ()
        self._logger: _JsonlEventLogger = _JsonlEventLogger(None)
        self._strategy_state_path: Path | None = None
        self._mode: str = "paper"
        self._strategy_name: str = ""
        self._trader_id: str = ""
        self._timeframe: str = "1m"
        self._tf_ns: int = parse_timeframe_ns(self._timeframe)
        self._traded_symbols: tuple[str, ...] = ()
        self._reference_symbols: tuple[str, ...] = ()
        self._coin_to_symbol: dict[str, str] = {}
        self._subscribe_bar_types: tuple[Any, ...] = ()
        self._bar_type_to_tf: dict[Any, str] = {}
        self._htf_tf_specs: tuple[tuple[str, int], ...] = ()
        self._sub_plan: LiveSubscriptionPlan = _DEFAULT_FULL_SUB_PLAN
        self._funding_ledger: FundingLedgerFSM | None = None
        self._on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None
        self._max_seconds: float | None = None
        self._stop_callback: Callable[[], None] | None = None
        self._max_seconds_alert_name: str | None = None
        self._last_cutoff_ts_ns: int = -1
        self._last_bar_ts_seen: int = -1
        self._last_checkpoint_ts_ns: int = -1
        self._last_bar_step_emitted_ts: int = -1
        self._bar_step_seen_syms: set[str] = set()
        self._aux_poll_events: int = 0
        self._shutdown_done: bool = False

        self.quotes_received: int = 0
        self.trades_received: int = 0
        self.bars_received: int = 0
        self.mark_updates: int = 0
        self.index_updates: int = 0
        self.funding_updates: int = 0
        self.aux_updates: int = 0
        self.liquidations_received: int = 0
        self.checkpoints_written: int = 0

        self.last_prices: dict[str, float] = {}
        self.last_aux: dict[str, dict[str, float]] = {}
        self._flow_buckets: dict[str, dict[int, tuple[float, float]]] = {}
        self._htf_flow_buckets: dict[tuple[str, str], dict[int, tuple[float, float]]] = {}
        self._liq_buckets: dict[str, dict[int, tuple[float, float]]] = {}
        self._htf_liq_buckets: dict[tuple[str, str], dict[int, tuple[float, float]]] = {}
        self._liq_stream: OxArchiveLiveLiquidationStream | None = None

        self._poll_queue: _CoalescingPollBuffer = _CoalescingPollBuffer()
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None

    @property
    def subscription_plan(self) -> LiveSubscriptionPlan:
        return self._sub_plan

    def configure(
        self,
        *,
        compiled_strategy: Any,
        symbol_by_inst_id: dict[InstrumentId, str],
        hl_adapter: Hyperliquid,
        tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...],
        event_logger: _JsonlEventLogger,
        state_path: Path | None = None,
        mode: str,
        strategy_name: str,
        trader_id: str,
        timeframe: str,
        traded_symbols: tuple[str, ...],
        reference_symbols: tuple[str, ...],
        subscription_plan: LiveSubscriptionPlan | None = None,
        funding_ledger: FundingLedgerFSM | None = None,
        strategy_state_path: Path | None = None,
        ox_adapter: OxArchive | None = None,
        on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
        max_seconds: float | None = None,
        stop_callback: Callable[[], None] | None = None,
    ) -> None:
        del state_path  # Retained for backward compatibility with callers/tests.
        self._compiled = compiled_strategy
        set_aux = getattr(compiled_strategy, "naughty_set_aux", None)
        self._set_aux_fn = set_aux if callable(set_aux) else None
        upd_ref = getattr(compiled_strategy, "naughty_update_reference_bar", None)
        self._update_ref_bar_fn = upd_ref if callable(upd_ref) else None
        self._symbol_by_inst_id = dict(symbol_by_inst_id)
        self._symbol_by_inst_id_str = {str(k): v for k, v in symbol_by_inst_id.items()}
        self._hl = hl_adapter
        self._ox = ox_adapter
        self._tradfi_adapters = tradfi_adapters
        self._logger = event_logger
        self._strategy_state_path = strategy_state_path
        self._mode = mode
        self._strategy_name = strategy_name
        self._trader_id = trader_id
        self._timeframe = timeframe
        self._tf_ns = parse_timeframe_ns(timeframe)
        self._traded_symbols = traded_symbols
        self._reference_symbols = reference_symbols
        self._coin_to_symbol = {}
        for sym in traded_symbols:
            self._coin_to_symbol[sym] = sym
            self._coin_to_symbol[canonical_hl_coin(sym)] = sym
        self._funding_ledger = funding_ledger
        self._on_bar_step = on_bar_step
        self._max_seconds = float(max_seconds) if max_seconds is not None else None
        self._stop_callback = stop_callback
        self._max_seconds_alert_name = None
        self._shutdown_done = False

        if subscription_plan is not None:
            self._sub_plan = subscription_plan
        elif hasattr(compiled_strategy, "naughty_plan"):
            raw_plan = compiled_strategy.naughty_plan
            plan_obj = raw_plan() if callable(raw_plan) else raw_plan
            self._sub_plan = build_live_subscription_plan(
                getattr(plan_obj, "required_streams", frozenset()),
                min_resolution=getattr(plan_obj, "min_resolution", "bar"),
                settle_funding=funding_ledger is not None,
                has_tradfi_adapters=bool(tradfi_adapters),
                has_oxarchive_adapter=ox_adapter is not None,
            )
        else:
            self._sub_plan = replace(_DEFAULT_FULL_SUB_PLAN, poll_tradfi=bool(tradfi_adapters))

        self._subscribe_bar_types = tuple(getattr(compiled_strategy, "_subscribe_bar_types", ()))
        self._bar_type_to_tf = {}
        htf_specs: list[tuple[str, int]] = []
        tape = getattr(compiled_strategy, "_tape", None)
        bt_to_feed = getattr(compiled_strategy, "_bar_type_to_feed", None)
        if tape is not None:
            htf_specs.extend(
                (str(sub.timeframe), int(sub.tf_ns))
                for sub in getattr(tape, "sub_tapes", ())
                if int(sub.tf_ns) != self._tf_ns
            )
            if isinstance(bt_to_feed, Mapping):
                sub_tapes = getattr(tape, "sub_tapes", ())
                for bt, (tf_idx, _sym_idx) in bt_to_feed.items():
                    if 0 <= int(tf_idx) < len(sub_tapes):
                        self._bar_type_to_tf[bt] = str(sub_tapes[int(tf_idx)].timeframe)
        self._htf_tf_specs = tuple(htf_specs)

    def _current_open_quantities(self) -> dict[str, float] | None:
        """Read current open positions from cache; return ``None`` on cache failure."""
        try:
            open_positions = self.cache.positions_open()
        except Exception as exc:
            self._logger.log("positions_cache_warning", error=str(exc))
            return None
        out: dict[str, float] = {}
        for pos in open_positions:
            sym = self._symbol_by_inst_id.get(pos.instrument_id)
            if sym is None:
                continue
            sq = float(pos.signed_qty)
            if math.isfinite(sq) and sq != 0.0:
                out[sym] = sq
        return out

    def _checkpoint_state(self, *, reason: str) -> None:
        if self._strategy_state_path is None or self._compiled is None:
            return
        try:
            save_strategy_state(
                self._strategy_state_path,
                self._compiled,
                self._funding_ledger,
            )
            self.checkpoints_written += 1
            self._logger.log("state_checkpoint", reason=reason, seq=self.checkpoints_written)
        except Exception as exc:
            self._logger.log("checkpoint_warning", reason=reason, error=str(exc))

    def _publish_aux_custom_data(
        self,
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        """Publish ``AuxStreamUpdate`` wrapped in NT ``CustomData`` when attached to a node."""
        if not self.is_running():
            return
        eff_ts = int(ts_event) if ts_event is not None else time.time_ns()
        update = AuxStreamUpdate(
            symbol=symbol,
            ts_event=eff_ts,
            values=dict(values),
            timeframe=timeframe,
        )
        with contextlib.suppress(RuntimeError):
            self.publish_data(AUX_STREAM_DATA_TYPE, CustomData(AUX_STREAM_DATA_TYPE, update))

    def _emit_aux(
        self,
        symbol: str,
        values: dict[str, float],
        *,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> None:
        clean: dict[str, float] = {}
        isfinite = math.isfinite
        for k, v in values.items():
            fv = float(v)
            if isfinite(fv):
                clean[k] = fv
        if not clean:
            return
        bucket = self.last_aux.setdefault(symbol, {})
        bucket.update(clean)
        if (
            "mark_px" in bucket
            and "oracle_px" in bucket
            and bucket["oracle_px"] > 0.0
            and "premium" not in clean
        ):
            bucket["premium"] = (bucket["mark_px"] - bucket["oracle_px"]) / bucket["oracle_px"]
            clean["premium"] = bucket["premium"]
        self._publish_aux_custom_data(symbol, clean, timeframe=timeframe, ts_event=ts_event)
        if self._set_aux_fn is not None:
            if timeframe is not None:
                self._set_aux_fn(symbol, clean, timeframe=timeframe, ts_event=ts_event)
            else:
                self._set_aux_fn(symbol, clean, ts_event=ts_event)
        self.aux_updates += 1

    def _drain_poll_queue(self) -> None:
        items = self._poll_queue.drain()
        if not items:
            return
        for item in items:
            match item.kind:
                case _PollPayloadKind.AUX:
                    self._emit_aux(item.symbol, item.aux_values, ts_event=item.ts_event)
                    self._aux_poll_events += 1
                    if (
                        self._aux_poll_events <= _LOG_SAMPLE_INITIAL
                        or self._aux_poll_events % _LOG_SAMPLE_EVERY == 0
                    ):
                        self._logger.log("aux_poll", symbol=item.symbol, values=item.aux_values)
                case _PollPayloadKind.REF_BAR:
                    updated = False
                    if self._update_ref_bar_fn is not None:
                        updated = bool(
                            self._update_ref_bar_fn(
                                item.symbol,
                                open=item.open,
                                high=item.high,
                                low=item.low,
                                close=item.close,
                                volume=item.volume,
                                ts_event=item.ts_event,
                                timeframe=item.timeframe,
                            )
                        )
                    if math.isfinite(item.close):
                        self.last_prices[item.symbol] = item.close
                    if updated:
                        self.aux_updates += 1
                        self._logger.log(
                            "ref_bar_poll",
                            symbol=item.symbol,
                            close=item.close,
                            ts_event=item.ts_event,
                            timeframe=item.timeframe,
                        )

    def _poll_loop(self) -> None:
        """Background daemon polling asset contexts (oi/premium) and/or TradFi feeds."""
        if self._hl is None:
            return
        interval = self._hl.poll_asset_ctx_secs
        tradfi_interval = max(60.0, interval)
        last_tradfi_poll_mono: float | None = None
        while not self._stop_event.is_set():
            ts_ns = time.time_ns()
            if self._sub_plan.poll_asset_ctxs:
                try:
                    ctxs = self._hl.fetch_asset_ctxs(
                        self._traded_symbols, timeout=_HL_POLL_TIMEOUT_SECS
                    )
                    if self._stop_event.is_set():
                        break
                    for sym, vals in ctxs.items():
                        if vals:
                            self._poll_queue.put(
                                _PollQueueItem(
                                    kind=_PollPayloadKind.AUX,
                                    symbol=sym,
                                    ts_event=ts_ns,
                                    aux_values=dict(vals),
                                )
                            )
                except Exception as exc:
                    if not self._stop_event.is_set():
                        self._logger.log("poll_warning", source="hyperliquid_ctx", error=str(exc))

            now_mono = time.monotonic()
            if (
                not self._stop_event.is_set()
                and self._sub_plan.poll_tradfi
                and self._tradfi_adapters
                and (
                    last_tradfi_poll_mono is None
                    or (now_mono - last_tradfi_poll_mono) >= tradfi_interval
                )
            ):
                for tf_ad in self._tradfi_adapters:
                    if self._stop_event.is_set():
                        break
                    if isinstance(tf_ad, YahooTradFi):
                        try:
                            latest = tf_ad.fetch_latest()
                            tf_iv = getattr(tf_ad, "_interval", None)
                            for sym, vals in latest.items():
                                raw_close = vals.get("close")
                                if raw_close is None or not math.isfinite(float(raw_close)):
                                    continue
                                close_v = float(raw_close)
                                bar_ts = int(vals.get("ts_event", ts_ns))
                                self._poll_queue.put(
                                    _PollQueueItem(
                                        kind=_PollPayloadKind.REF_BAR,
                                        symbol=sym,
                                        ts_event=bar_ts,
                                        open=float(vals.get("open", close_v)),
                                        high=float(vals.get("high", close_v)),
                                        low=float(vals.get("low", close_v)),
                                        close=close_v,
                                        volume=float(vals.get("volume", 0.0)),
                                        timeframe=tf_iv,
                                    )
                                )
                        except Exception as exc:
                            if not self._stop_event.is_set():
                                self._logger.log(
                                    "poll_warning", source="yahoo_tradfi", error=str(exc)
                                )
                last_tradfi_poll_mono = now_mono

            wait_secs = interval if self._sub_plan.poll_asset_ctxs else tradfi_interval
            self._stop_event.wait(wait_secs)

    def on_start(self) -> None:
        env_name = self._hl.environment if self._hl is not None else "mainnet"
        self._logger.log(
            "session_start",
            mode=self._mode,
            strategy=self._strategy_name,
            environment=env_name,
            traded_symbols=list(self._traded_symbols),
            reference_symbols=list(self._reference_symbols),
            subscriptions=asdict(self._sub_plan),
        )
        for inst_id in self._symbol_by_inst_id:
            if self.cache.instrument(inst_id) is None:
                self._logger.log("instrument_missing", instrument_id=str(inst_id))
                continue
            if self._sub_plan.quotes:
                self.subscribe_quotes(inst_id)
            if self._sub_plan.trades:
                self.subscribe_trades(inst_id)
            if self._sub_plan.mark_prices:
                self.subscribe_mark_prices(inst_id)
            if self._sub_plan.index_prices:
                self.subscribe_index_prices(inst_id)
            if self._sub_plan.funding_rates:
                self.subscribe_funding_rates(inst_id)
        if self._sub_plan.asset_ctxs_ws:
            self.subscribe_data(
                _ALL_DEXS_ASSET_CTXS_DATA_TYPE,
                client_id=HYPERLIQUID_CLIENT_ID,
            )
        for bt in self._subscribe_bar_types:
            self.subscribe_bars(bt)

        if self._max_seconds is not None and self._stop_callback is not None:
            alert_name = f"naughty-max-seconds-{self._trader_id}"
            with contextlib.suppress(RuntimeError):
                self.clock.set_time_alert_ns(
                    name=alert_name,
                    alert_time_ns=int(self.clock.timestamp_ns())
                    + max(1, round(self._max_seconds * 1_000_000_000)),
                    callback=self._on_max_seconds_alert,
                )
                self._max_seconds_alert_name = alert_name

        try:
            if self._sub_plan.needs_poller_thread:
                self._stop_event.clear()
                self._poller_thread = threading.Thread(
                    target=self._poll_loop,
                    name=f"naughty-aux-poller-{self._trader_id}",
                    daemon=True,
                )
                self._poller_thread.start()

            if self._sub_plan.liquidations and self._ox is not None and self._traded_symbols:
                coins = list(dict.fromkeys(canonical_hl_coin(s) for s in self._traded_symbols))
                self._liq_stream = self._ox.build_liquidation_stream(
                    coins,
                    on_status=lambda conn_name, msg: self._logger.log(
                        "oxarchive_liq_ws", conn=conn_name, **msg
                    ),
                )
                self._liq_stream.start()
        except BaseException:
            self.shutdown(reason="start_failure")
            raise

    def _on_max_seconds_alert(self, _event: Any) -> None:
        self._max_seconds_alert_name = None
        if self._stop_callback is not None:
            self._stop_callback()

    def on_data(self, data: Any) -> None:
        """Handle native Rust HL WS custom data (``AllDexsAssetCtxs`` / ``OpenInterest``)."""
        payload = data.data if isinstance(data, CustomData) else data
        if isinstance(payload, HyperliquidOpenInterest):
            sym = self._symbol_by_inst_id.get(payload.instrument_id)
            if sym is None:
                return
            self._emit_aux(
                sym,
                {"oi": float(payload.open_interest)},
                ts_event=int(payload.ts_event),
            )
            return
        if isinstance(payload, HyperliquidAllDexsAssetCtxs):
            ts_ns = int(payload.ts_event)
            for entry in payload.entries:
                if not isinstance(entry, Mapping):
                    continue
                raw_iid = entry.get("instrument_id")
                if raw_iid is None:
                    continue
                sym = self._symbol_by_inst_id_str.get(str(raw_iid))
                if sym is None:
                    continue
                vals = parse_all_dex_asset_ctx_entry(entry)
                if vals:
                    self._emit_aux(sym, vals, ts_event=ts_ns)
                    self._aux_poll_events += 1
                    if (
                        self._aux_poll_events <= _LOG_SAMPLE_INITIAL
                        or self._aux_poll_events % _LOG_SAMPLE_EVERY == 0
                    ):
                        self._logger.log("aux_ws", symbol=sym, values=vals)

    def _record_multi_tf_flow(
        self,
        base_store: dict[str, dict[int, tuple[float, float]]],
        htf_store: dict[tuple[str, str], dict[int, tuple[float, float]]],
        *,
        sym: str,
        ts_ns: int,
        size: float,
        is_buy: bool,
    ) -> tuple[float, float]:
        cur = self._record_flow_bucket(
            base_store.setdefault(sym, {}),
            ts_ns=ts_ns,
            tf_ns=self._tf_ns,
            size=size,
            is_buy=is_buy,
        )
        for htf_str, htf_ns in self._htf_tf_specs:
            self._record_flow_bucket(
                htf_store.setdefault((sym, htf_str), {}),
                ts_ns=ts_ns,
                tf_ns=htf_ns,
                size=size,
                is_buy=is_buy,
            )
        return cur

    def _record_liquidation_tick(self, tick: LiquidationTick) -> None:
        sym = self._coin_to_symbol.get(tick.coin)
        if sym is None:
            return
        self.liquidations_received += 1
        # side == "short" -> forced buy closing short -> liq_buy_usd
        # side == "long"  -> forced sell closing long -> liq_sell_usd
        self._record_multi_tf_flow(
            self._liq_buckets,
            self._htf_liq_buckets,
            sym=sym,
            ts_ns=int(tick.ts_ms) * 1_000_000,
            size=float(tick.usd),
            is_buy=tick.side == "short",
        )

    def _drain_liquidation_stream(self) -> None:
        if self._liq_stream is None:
            return
        for tick in self._liq_stream.drain():
            self._record_liquidation_tick(tick)

    @staticmethod
    def _pop_flow_bucket_up_to(
        buckets: dict[int, tuple[float, float]] | None,
        bar_ts: int,
    ) -> tuple[float, float]:
        """Consume all accumulated buckets with ``bucket_close_ns <= bar_ts`` and reset to 0."""
        if not buckets:
            return 0.0, 0.0
        buy_total = 0.0
        sell_total = 0.0
        for b_ts in [k for k in buckets if k <= bar_ts]:
            b_buy, b_sell = buckets.pop(b_ts)
            buy_total += b_buy
            sell_total += b_sell
        return buy_total, sell_total

    def _emit_bar_step(self, ts_event: int) -> None:
        if self._on_bar_step is None or ts_event <= self._last_bar_step_emitted_ts:
            return
        self._last_bar_step_emitted_ts = ts_event
        try:
            self._on_bar_step(ts_event, dict(self.last_prices))
        except Exception as exc:
            self._logger.log("on_bar_step_warning", ts_event=ts_event, error=str(exc))

    def _resolve_event_symbol(self, event: Any) -> str | None:
        if self._poll_queue.has_pending():
            self._drain_poll_queue()
        return self._symbol_by_inst_id.get(event.instrument_id)

    def _update_last_price_from_bar(self, sym: str, bar: Any) -> None:
        raw_close = getattr(bar, "close", None)
        if raw_close is None:
            return
        close_px = (
            float(raw_close.as_double()) if hasattr(raw_close, "as_double") else float(raw_close)
        )
        if math.isfinite(close_px) and close_px > 0.0:
            self.last_prices[sym] = close_px

    def on_quote(self, quote: Any) -> None:
        sym = self._resolve_event_symbol(quote)
        if sym is None:
            return
        self.quotes_received += 1
        bid = float(quote.bid_price.as_double())
        ask = float(quote.ask_price.as_double())
        bid_sz = float(quote.bid_size.as_double())
        ask_sz = float(quote.ask_size.as_double())
        mid = 0.5 * (bid + ask)
        spread = max(0.0, ask - bid)
        self.last_prices[sym] = mid
        vals = {
            "spread": spread,
            "bid_sz": bid_sz,
            "ask_sz": ask_sz,
            "l1_depth_usd": (bid_sz + ask_sz) * mid,
        }
        self._emit_aux(sym, vals, ts_event=int(quote.ts_event))
        if (
            self.quotes_received <= _LOG_SAMPLE_INITIAL
            or self.quotes_received % _LOG_SAMPLE_EVERY == 0
        ):
            self._logger.log(
                "quote",
                symbol=sym,
                bid=bid,
                ask=ask,
                spread=spread,
                l1_depth_usd=vals["l1_depth_usd"],
            )

    @staticmethod
    def _record_flow_bucket(
        buckets: dict[int, tuple[float, float]],
        *,
        ts_ns: int,
        tf_ns: int,
        size: float,
        is_buy: bool,
    ) -> tuple[float, float]:
        bucket_close_ns = ((max(1, ts_ns) - 1) // tf_ns + 1) * tf_ns
        prev_buy, prev_sell = buckets.get(bucket_close_ns, (0.0, 0.0))
        updated = (prev_buy + size, prev_sell) if is_buy else (prev_buy, prev_sell + size)
        buckets[bucket_close_ns] = updated
        if len(buckets) > _FLOW_BUCKET_CAP:
            for old_key in sorted(buckets)[:-_FLOW_BUCKET_CAP]:
                del buckets[old_key]
        return updated

    def on_trade(self, trade: Any) -> None:
        sym = self._resolve_event_symbol(trade)
        if sym is None:
            return
        self.trades_received += 1
        px = float(trade.price.as_double())
        sz = float(trade.size.as_double())
        ts_ns = int(trade.ts_event)
        cur_buy, cur_sell = self._record_multi_tf_flow(
            self._flow_buckets,
            self._htf_flow_buckets,
            sym=sym,
            ts_ns=ts_ns,
            size=sz,
            is_buy=trade.aggressor_side == AggressorSide.BUY,
        )
        self.last_prices[sym] = px
        self._emit_aux(sym, {"buy_vol": cur_buy, "sell_vol": cur_sell}, ts_event=ts_ns)
        if (
            self.trades_received <= _LOG_SAMPLE_INITIAL
            or self.trades_received % _LOG_SAMPLE_EVERY == 0
        ):
            self._logger.log("trade", symbol=sym, price=px, size=sz, side=str(trade.aggressor_side))

    def on_mark_price(self, mark_price: Any) -> None:
        sym = self._resolve_event_symbol(mark_price)
        if sym is None:
            return
        self.mark_updates += 1
        px = float(mark_price.value.as_double())
        self.last_prices.setdefault(sym, px)
        self._emit_aux(sym, {"mark_px": px}, ts_event=int(mark_price.ts_event))

    def on_index_price(self, index_price: Any) -> None:
        sym = self._resolve_event_symbol(index_price)
        if sym is None:
            return
        self.index_updates += 1
        px = float(index_price.value.as_double())
        self._emit_aux(sym, {"oracle_px": px}, ts_event=int(index_price.ts_event))

    def on_funding_rate(self, funding_rate: Any) -> None:
        sym = self._resolve_event_symbol(funding_rate)
        if sym is None:
            return
        self.funding_updates += 1
        rate = float(funding_rate.rate)
        ts_ns = int(funding_rate.ts_event)
        self._emit_aux(sym, {"funding": rate}, ts_event=ts_ns)

        if self._funding_ledger is not None:
            boundary_ns = floor_hour_ns(ts_ns)
            mark_px = self.last_aux.get(sym, {}).get("mark_px", math.nan)
            if not (math.isfinite(mark_px) and mark_px > 0.0):
                mark_px = self.last_prices.get(sym, math.nan)
            if math.isfinite(mark_px) and mark_px > 0.0:
                cur_qty = self._current_open_quantities()
                if cur_qty is None:
                    return
                rec = self._funding_ledger.settle(
                    ts_event=boundary_ns,
                    symbol=sym,
                    rate=rate,
                    mark_price=mark_px,
                    current_qty=cur_qty,
                )
                if rec is not None:
                    self._logger.log("funding_settlement", **rec.to_dict())
                    self._checkpoint_state(reason="funding_settlement")

    def on_bar(self, bar: Any) -> None:
        self._drain_poll_queue()
        self._drain_liquidation_stream()
        self.bars_received += 1
        bar_type = getattr(bar, "bar_type", None)
        inst_id = bar_type.instrument_id if bar_type is not None else None
        sym = self._symbol_by_inst_id.get(inst_id) if inst_id is not None else None
        if sym is None:
            return
        bar_ts = int(bar.ts_event)

        bar_tf = self._bar_type_to_tf.get(bar_type)
        if bar_tf is not None and bar_tf != self._timeframe:
            self._handle_htf_bar(sym, bar, bar_tf=bar_tf, bar_ts=bar_ts)
            return

        # Because bridge is registered before compiled, seeing a strictly newer base bar_ts means
        # the previous timestamp's flush/rebalance has finished in compiled -> checkpoint & emit
        # any pending bar-step callback BEFORE mutating last_prices for the new bar timestamp.
        if self._last_bar_ts_seen >= 0 and bar_ts > self._last_bar_ts_seen:
            if self._last_bar_ts_seen > self._last_checkpoint_ts_ns:
                self._checkpoint_state(reason="bar_flush")
                self._last_checkpoint_ts_ns = self._last_bar_ts_seen
            self._emit_bar_step(self._last_bar_ts_seen)
            self._bar_step_seen_syms.clear()

        self._update_last_price_from_bar(sym, bar)

        # Before compiled processes an hourly :00 bar (which may trigger a rebalance), capture
        # pre-rebalance open quantities so delayed :00 funding settlements attribute accurately.
        # If cache read fails (returns None), skip advancing watermark to avoid corrupt attribution.
        if (
            self._funding_ledger is not None
            and bar_ts % _HOUR_NS == 0
            and bar_ts > self._last_cutoff_ts_ns
        ):
            pre_qty = self._current_open_quantities()
            if pre_qty is not None:
                if pre_qty:
                    self._funding_ledger.record_rebalance_cutoff(bar_ts, pre_qty)
                else:
                    self._funding_ledger.advance_clock(bar_ts, pre_qty)
                self._last_cutoff_ts_ns = bar_ts

        if bar_ts > self._last_bar_ts_seen:
            self._last_bar_ts_seen = bar_ts
        self._bar_step_seen_syms.add(sym)

        if self._sub_plan.trades:
            b_buy, b_sell = self._flow_buckets.get(sym, {}).get(bar_ts, (0.0, 0.0))
            self._emit_aux(
                sym,
                {"buy_vol": b_buy, "sell_vol": b_sell},
                ts_event=bar_ts,
            )

        if self._sub_plan.liquidations:
            l_buy, l_sell = self._pop_flow_bucket_up_to(self._liq_buckets.get(sym), bar_ts)
            self._emit_aux(
                sym,
                {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                ts_event=bar_ts,
            )

        if not self._traded_symbols or len(self._bar_step_seen_syms) >= len(self._traded_symbols):
            self._emit_bar_step(bar_ts)

    def _handle_htf_bar(self, sym: str, bar: Any, *, bar_tf: str, bar_ts: int) -> None:
        self._update_last_price_from_bar(sym, bar)
        if self._sub_plan.trades:
            b_buy, b_sell = self._htf_flow_buckets.get((sym, bar_tf), {}).get(bar_ts, (0.0, 0.0))
            self._publish_aux_custom_data(
                sym, {"buy_vol": b_buy, "sell_vol": b_sell}, timeframe=bar_tf, ts_event=bar_ts
            )
            if self._set_aux_fn is not None:
                self._set_aux_fn(
                    sym,
                    {"buy_vol": b_buy, "sell_vol": b_sell},
                    timeframe=bar_tf,
                    ts_event=bar_ts,
                )
            self.aux_updates += 1
        if self._sub_plan.liquidations:
            l_buy, l_sell = self._pop_flow_bucket_up_to(
                self._htf_liq_buckets.get((sym, bar_tf)), bar_ts
            )
            self._publish_aux_custom_data(
                sym,
                {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                timeframe=bar_tf,
                ts_event=bar_ts,
            )
            if self._set_aux_fn is not None:
                self._set_aux_fn(
                    sym,
                    {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                    timeframe=bar_tf,
                    ts_event=bar_ts,
                )
            self.aux_updates += 1

    def shutdown(self, *, reason: str = "shutdown") -> None:
        """Idempotently stop background pollers/streams, drain queues, and checkpoint state."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._stop_event.set()
        if self._max_seconds_alert_name is not None:
            alert_name = self._max_seconds_alert_name
            self._max_seconds_alert_name = None
            with contextlib.suppress(Exception):
                self.clock.cancel_timer(alert_name)
        if self._liq_stream is not None:
            try:
                self._liq_stream.stop()
            except Exception as exc:
                self._logger.log("liq_stream_stop_warning", reason=reason, error=str(exc))
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=_POLL_JOIN_TIMEOUT_SECS)
            if self._poller_thread.is_alive():
                logger.warning(
                    "Background aux poller thread %s did not exit within %.1fs.",
                    self._poller_thread.name,
                    _POLL_JOIN_TIMEOUT_SECS,
                )
        self._drain_poll_queue()
        self._drain_liquidation_stream()
        if self._last_bar_ts_seen >= 0:
            self._emit_bar_step(self._last_bar_ts_seen)
        self._checkpoint_state(reason=reason)

    def on_stop(self) -> None:
        self.shutdown(reason="session_stop")
        self._logger.log(
            "session_stop",
            quotes=self.quotes_received,
            trades=self.trades_received,
            bars=self.bars_received,
            aux_updates=self.aux_updates,
            liquidations=self.liquidations_received,
            funding_pnl=(
                self._funding_ledger.cumulative_funding if self._funding_ledger is not None else 0.0
            ),
            funding_settlements=(
                self._funding_ledger.settlement_seq if self._funding_ledger is not None else 0
            ),
        )


# Backward-compatible alias for callers/tests referencing the former Strategy subclass name.
_LiveAuxBridgeStrategy = _LiveAuxBridgeActor

__all__ = [
    "LiveSubscriptionPlan",
    "_CoalescingPollBuffer",
    "_LiveAuxBridgeActor",
    "_LiveAuxBridgeStrategy",
    "_PollPayloadKind",
    "_PollQueueItem",
    "build_live_subscription_plan",
]
