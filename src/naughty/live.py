"""Live and paper runners (``nt.paper()`` and ``nt.live()``) on NautilusTrader v2 ``LiveNode``.

Design invariants:
- ZERO implicit state machine: runtime subscriptions, funding settlement, and snapshots use
  frozen ``slots=True`` dataclasses (``LiveResult``, ``LiveSubscriptionPlan``,
  ``FundingLedgerFSM``) with explicit atomic temp-file-then-``os.replace`` JSON state
  persistence, an exclusive advisory ``.lock`` guard, and structured JSONL logs.
- Capability-driven subscriptions: ``_LiveAuxBridgeStrategy`` subscribes only to the market
  data feeds (quotes, trades, mark/index prices, funding rates, REST ``metaAndAssetCtxs``
  poller) actually required by ``plan.required_streams``, ``plan.min_resolution``, and
  ``settle_funding`` — scaling cleanly to 200+ perpetuals on bar timeframes.
- Native Nautilus v2 Rust execution & data:
  * ``nt.paper()`` wires Nautilus ``HyperliquidDataClient`` (real mainnet/testnet market
    data) + Nautilus ``SandboxExecutionClient`` (realistic paper fills + fees) +
    ``FundingLedgerFSM`` for hourly ``:00`` perpetual funding attribution.
  * ``nt.live()`` wires Nautilus ``HyperliquidDataClient`` + ``HyperliquidExecutionClient``
    and requires an explicit ``confirm_live=True`` safety flag.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Self

import numpy as np
import polars as pl
from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID,
    HyperliquidDataClientFactory,
    HyperliquidExecutionClientFactory,
)
from nautilus_trader.adapters.sandbox import SandboxExecutionClientFactory
from nautilus_trader.common import Environment
from nautilus_trader.execution import FeeModel
from nautilus_trader.live import LiveNode
from nautilus_trader.model import (
    AggressorSide,
    InstrumentId,
    TraderId,
)
from nautilus_trader.trading import Strategy as NautilusStrategy
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

from naughty.adapters.hyperliquid import Hyperliquid, build_hl_fee_presets, canonical_hl_coin
from naughty.adapters.oxarchive import (
    LiquidationTick,
    OxArchive,
    OxArchiveLiveLiquidationStream,
)
from naughty.adapters.tradfi import ParquetTradFi, YahooTradFi
from naughty.compiler import BarrierPhase, FlushBatch, _is_timeframe_boundary
from naughty.expr import CompilationError, parse_timeframe_ns
from naughty.funding import FundingLedgerFSM, floor_hour_ns
from naughty.portfolio import (
    BarHistoryEntry,
    BarSnapshot,
    PortfolioContext,
    model_exclude_symbols,
)
from naughty.runner import (
    BarArraySeries,
    Fees,
    VenueSpec,
    _prepare_dataset,
    _PreparedDataset,
    execute_nautilus_backtest,
    resolve_venue_spec,
)
from naughty.strategy import InstrumentsInput, Strategy, StrategyMode, resolve_instrument_map
from naughty.streams import WarmupAdapterProtocol

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

type LiveModeLiteral = Literal["paper", "live"]

_HOUR_NS: Final[int] = 3_600 * 1_000_000_000
_QUOTE_STREAMS: Final[frozenset[str]] = frozenset({"spread", "bid_sz", "ask_sz", "l1_depth_usd"})
_TRADE_STREAMS: Final[frozenset[str]] = frozenset({"buy_vol", "sell_vol"})
_ASSET_CTX_POLL_STREAMS: Final[frozenset[str]] = frozenset({"oi", "premium"})
_MARK_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"mark_px", "premium"})
_INDEX_PRICE_STREAMS: Final[frozenset[str]] = frozenset({"oracle_px", "premium"})
_LIQUIDATION_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})


class StateDirLockError(RuntimeError):
    """Raised when an exclusive advisory lock on ``state_dir/.lock`` cannot be acquired."""


class StateDirLock:
    """Exclusive non-blocking advisory lock preventing concurrent writers on ``state_dir``."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.lock_path = self.state_dir / ".lock"
        self._fd: int | None = None

    def acquire(self) -> Self:
        if self._fd is not None:
            raise StateDirLockError(f"State lock already held: {self.lock_path}")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            os.fsync(fd)
        except BlockingIOError as exc:
            os.close(fd)
            raise StateDirLockError(
                f"State directory {self.state_dir} is locked by another process "
                f"({self.lock_path}); stop the other instance or pass a different state_dir."
            ) from exc
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class LiveSubscriptionPlan:
    """Explicit capability-driven subscription mask for ``_LiveAuxBridgeStrategy``."""

    quotes: bool = False
    trades: bool = False
    mark_prices: bool = False
    index_prices: bool = False
    funding_rates: bool = True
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
        poll_asset_ctxs=bool(required_streams & _ASSET_CTX_POLL_STREAMS),
        poll_tradfi=bool(has_tradfi_adapters),
        liquidations=bool(required_streams & _LIQUIDATION_STREAMS) and bool(has_oxarchive_adapter),
    )


class _PollPayloadKind(Enum):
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

    def summary(self) -> str:
        """Human-readable one-line summary of the live/paper session."""
        return (
            f"LiveResult(mode={self.mode}, strategy={self.strategy_name!r}, "
            f"env={self.environment}, elapsed={self.elapsed_seconds:.2f}s, "
            f"quotes={self.quotes_received}, trades={self.trades_received}, "
            f"bars={self.bars_received}, aux={self.aux_updates})"
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via temp sibling + ``fsync`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def load_live_state(state_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted JSON telemetry state from ``state_dir/state.json`` if present."""
    path = Path(state_dir) / "state.json"
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def save_strategy_state(
    path: Path,
    compiled_strategy: Any,
    funding_ledger: FundingLedgerFSM | None = None,
) -> None:
    """Atomically persist ``compiled_strategy.on_save()`` and ``FundingLedgerFSM`` state."""
    raw_state: dict[str, bytes] = {}
    if hasattr(compiled_strategy, "on_save"):
        saved = compiled_strategy.on_save()
        if isinstance(saved, Mapping):
            raw_state = {str(k): bytes(v) for k, v in saved.items()}
    encoded_state = {k: base64.b64encode(v).decode("ascii") for k, v in raw_state.items()}
    payload: dict[str, Any] = {
        "version": 1,
        "saved_at_utc": datetime.now(tz=UTC).isoformat(),
        "strategy_state_b64": encoded_state,
    }
    if funding_ledger is not None:
        payload["funding_ledger"] = funding_ledger.to_dict()
    _atomic_write_json(path, payload)


def load_strategy_state(
    path: Path,
) -> tuple[dict[str, bytes] | None, FundingLedgerFSM | None]:
    """Load ``(strategy_state_bytes, FundingLedgerFSM)`` from ``strategy_state.json`` if present."""
    if not path.is_file():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        return None, None

    raw_b64 = payload.get("strategy_state_b64")
    strategy_state: dict[str, bytes] | None = None
    if isinstance(raw_b64, Mapping):
        strategy_state = {
            str(k): base64.b64decode(str(v).encode("ascii")) for k, v in raw_b64.items()
        }

    raw_ledger = payload.get("funding_ledger")
    ledger: FundingLedgerFSM | None = None
    if isinstance(raw_ledger, Mapping):
        ledger = FundingLedgerFSM.from_dict(raw_ledger)

    return strategy_state, ledger


class _JsonlEventLogger:
    """Thread-safe structured JSONL logger for live/paper sessions."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path | None:
        return self._path

    def log(self, event: str, **fields: Any) -> None:
        if self._path is None:
            return
        record = {
            "ts_utc": datetime.now(tz=UTC).isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line)


class _LiveAuxBridgeStrategy(NautilusStrategy):
    """Lightweight Nautilus v2 strategy bridging live HL/TradFi aux feeds into NaughtyStrategy.

    Runs on the exact same single-threaded Nautilus event loop as the compiled
    ``NaughtyStrategy`` so all ``naughty_set_aux(...)``, funding ledger, and periodic
    state checkpoint operations are 100% thread-safe.
    """

    def __init__(self, config: NautilusStrategyConfig | None = None) -> None:
        super().__init__(config if config is not None else NautilusStrategyConfig())
        self._compiled: Any = None
        self._symbol_by_inst_id: dict[InstrumentId, str] = {}
        self._hl: Hyperliquid | None = None
        self._ox: OxArchive | None = None
        self._tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...] = ()
        self._logger: _JsonlEventLogger = _JsonlEventLogger(None)
        self._state_path: Path | None = None
        self._strategy_state_path: Path | None = None
        self._mode: LiveModeLiteral = "paper"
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
        self._sub_plan: LiveSubscriptionPlan = LiveSubscriptionPlan(
            quotes=True,
            trades=True,
            mark_prices=True,
            index_prices=True,
            funding_rates=True,
            poll_asset_ctxs=True,
            poll_tradfi=False,
            liquidations=False,
        )
        self._funding_ledger: FundingLedgerFSM | None = None
        self._on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None
        self._last_cutoff_ts_ns: int = -1
        self._last_bar_ts_seen: int = -1
        self._last_checkpoint_ts_ns: int = -1
        self._last_bar_step_emitted_ts: int = -1
        self._bar_step_seen_syms: set[str] = set()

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

        self._poll_queue: queue.Queue[_PollQueueItem] = queue.Queue()
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None

    @property
    def subscription_plan(self) -> LiveSubscriptionPlan:
        return self._sub_plan

    @property
    def funding_ledger(self) -> FundingLedgerFSM | None:
        return self._funding_ledger

    def configure(
        self,
        *,
        compiled_strategy: Any,
        symbol_by_inst_id: dict[InstrumentId, str],
        hl_adapter: Hyperliquid,
        tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...],
        event_logger: _JsonlEventLogger,
        state_path: Path | None,
        mode: LiveModeLiteral,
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
    ) -> None:
        self._compiled = compiled_strategy
        self._symbol_by_inst_id = dict(symbol_by_inst_id)
        self._hl = hl_adapter
        self._ox = ox_adapter
        self._tradfi_adapters = tradfi_adapters
        self._logger = event_logger
        self._state_path = state_path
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
            self._sub_plan = LiveSubscriptionPlan(
                quotes=True,
                trades=True,
                mark_prices=True,
                index_prices=True,
                funding_rates=True,
                poll_asset_ctxs=True,
                poll_tradfi=bool(tradfi_adapters),
                liquidations=False,
            )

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

    def _current_open_quantities(self) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            open_positions = self.cache.positions_open()
        except Exception:
            return out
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

    def _emit_aux(
        self, symbol: str, values: dict[str, float], *, ts_event: int | None = None
    ) -> None:
        clean = {k: float(v) for k, v in values.items() if math.isfinite(float(v))}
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
        if hasattr(self._compiled, "naughty_set_aux"):
            self._compiled.naughty_set_aux(symbol, clean, ts_event=ts_event)
        self.aux_updates += 1

    def _drain_poll_queue(self) -> None:
        while True:
            try:
                item = self._poll_queue.get_nowait()
            except queue.Empty:
                break
            match item.kind:
                case _PollPayloadKind.AUX:
                    self._emit_aux(item.symbol, item.aux_values, ts_event=item.ts_event)
                    self._logger.log("aux_poll", symbol=item.symbol, values=item.aux_values)
                case _PollPayloadKind.REF_BAR:
                    updated = False
                    if hasattr(self._compiled, "naughty_update_reference_bar"):
                        updated = bool(
                            self._compiled.naughty_update_reference_bar(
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
                    ctxs = self._hl.fetch_asset_ctxs(self._traded_symbols, timeout=4.0)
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
                    self._logger.log("poll_warning", source="hyperliquid_ctx", error=str(exc))

            now_mono = time.monotonic()
            if (
                self._sub_plan.poll_tradfi
                and self._tradfi_adapters
                and (
                    last_tradfi_poll_mono is None
                    or (now_mono - last_tradfi_poll_mono) >= tradfi_interval
                )
            ):
                for tf_ad in self._tradfi_adapters:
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
                            self._logger.log("poll_warning", source="yahoo_tradfi", error=str(exc))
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
        for bt in self._subscribe_bar_types:
            self.subscribe_bars(bt)

        if self._sub_plan.needs_poller_thread:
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

    def _record_liquidation_tick(self, tick: LiquidationTick) -> None:
        sym = self._coin_to_symbol.get(tick.coin)
        if sym is None:
            return
        self.liquidations_received += 1
        ts_ns = int(tick.ts_ms) * 1_000_000
        # side == "short" -> forced buy closing short -> liq_buy_usd
        # side == "long"  -> forced sell closing long -> liq_sell_usd
        is_liq_buy = tick.side == "short"
        sym_buckets = self._liq_buckets.setdefault(sym, {})
        self._record_flow_bucket(
            sym_buckets,
            ts_ns=ts_ns,
            tf_ns=self._tf_ns,
            size=float(tick.usd),
            is_buy=is_liq_buy,
        )
        for htf_str, htf_ns in self._htf_tf_specs:
            htf_buckets = self._htf_liq_buckets.setdefault((sym, htf_str), {})
            self._record_flow_bucket(
                htf_buckets,
                ts_ns=ts_ns,
                tf_ns=htf_ns,
                size=float(tick.usd),
                is_buy=is_liq_buy,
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

    def on_quote(self, quote: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(quote.instrument_id)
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
        if self.quotes_received <= 3 or self.quotes_received % 50 == 0:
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
        if len(buckets) > 4:
            for old_key in sorted(buckets)[:-4]:
                del buckets[old_key]
        return updated

    def on_trade(self, trade: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(trade.instrument_id)
        if sym is None:
            return
        self.trades_received += 1
        px = float(trade.price.as_double())
        sz = float(trade.size.as_double())
        ts_ns = int(trade.ts_event)
        is_buy = trade.aggressor_side == AggressorSide.BUY
        sym_buckets = self._flow_buckets.setdefault(sym, {})
        cur_buy, cur_sell = self._record_flow_bucket(
            sym_buckets,
            ts_ns=ts_ns,
            tf_ns=self._tf_ns,
            size=sz,
            is_buy=is_buy,
        )
        for htf_str, htf_ns in self._htf_tf_specs:
            htf_buckets = self._htf_flow_buckets.setdefault((sym, htf_str), {})
            self._record_flow_bucket(
                htf_buckets,
                ts_ns=ts_ns,
                tf_ns=htf_ns,
                size=sz,
                is_buy=is_buy,
            )
        self.last_prices[sym] = px
        self._emit_aux(
            sym,
            {
                "buy_vol": cur_buy,
                "sell_vol": cur_sell,
            },
            ts_event=ts_ns,
        )
        if self.trades_received <= 3 or self.trades_received % 50 == 0:
            self._logger.log("trade", symbol=sym, price=px, size=sz, side=str(trade.aggressor_side))

    def on_mark_price(self, mark_price: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(mark_price.instrument_id)
        if sym is None:
            return
        self.mark_updates += 1
        px = float(mark_price.value.as_double())
        self.last_prices.setdefault(sym, px)
        self._emit_aux(sym, {"mark_px": px}, ts_event=int(mark_price.ts_event))

    def on_index_price(self, index_price: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(index_price.instrument_id)
        if sym is None:
            return
        self.index_updates += 1
        px = float(index_price.value.as_double())
        self._emit_aux(sym, {"oracle_px": px}, ts_event=int(index_price.ts_event))

    def on_funding_rate(self, funding_rate: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(funding_rate.instrument_id)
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
            raw_close = getattr(bar, "close", None)
            if raw_close is not None:
                close_px = (
                    float(raw_close.as_double())
                    if hasattr(raw_close, "as_double")
                    else float(raw_close)
                )
                if math.isfinite(close_px) and close_px > 0.0:
                    self.last_prices[sym] = close_px
            if self._sub_plan.trades:
                b_buy, b_sell = self._htf_flow_buckets.get((sym, bar_tf), {}).get(
                    bar_ts, (0.0, 0.0)
                )
                if hasattr(self._compiled, "naughty_set_aux"):
                    self._compiled.naughty_set_aux(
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
                if hasattr(self._compiled, "naughty_set_aux"):
                    self._compiled.naughty_set_aux(
                        sym,
                        {"liq_buy_usd": l_buy, "liq_sell_usd": l_sell},
                        timeframe=bar_tf,
                        ts_event=bar_ts,
                    )
                self.aux_updates += 1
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

        raw_close = getattr(bar, "close", None)
        if raw_close is not None:
            close_px = (
                float(raw_close.as_double())
                if hasattr(raw_close, "as_double")
                else float(raw_close)
            )
            if math.isfinite(close_px) and close_px > 0.0:
                self.last_prices[sym] = close_px

        # Before compiled processes an hourly :00 bar (which may trigger a rebalance), capture
        # pre-rebalance open quantities so delayed :00 funding settlements attribute accurately.
        if (
            self._funding_ledger is not None
            and bar_ts % _HOUR_NS == 0
            and bar_ts > self._last_cutoff_ts_ns
        ):
            pre_qty = self._current_open_quantities()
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

    def on_stop(self) -> None:
        self._stop_event.set()
        if self._liq_stream is not None:
            self._liq_stream.stop()
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=2.0)
        self._drain_poll_queue()
        self._drain_liquidation_stream()
        if self._last_bar_ts_seen >= 0:
            self._emit_bar_step(self._last_bar_ts_seen)
        self._checkpoint_state(reason="session_stop")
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


def _extract_adapters(
    strategy: Strategy,
) -> tuple[
    Hyperliquid | None,
    OxArchive | None,
    tuple[YahooTradFi | ParquetTradFi, ...],
    tuple[WarmupAdapterProtocol, ...],
    tuple[Any, ...],
]:
    raw_adapters = tuple(getattr(strategy, "adapters", None) or getattr(strategy, "_adapters", ()))
    hl: Hyperliquid | None = None
    ox: OxArchive | None = None
    tradfi: list[YahooTradFi | ParquetTradFi] = []
    warmup: list[WarmupAdapterProtocol] = []
    for ad in raw_adapters:
        if isinstance(ad, Hyperliquid) and hl is None:
            hl = ad
        elif isinstance(ad, OxArchive) and ox is None:
            ox = ad
        elif isinstance(ad, (YahooTradFi, ParquetTradFi)):
            tradfi.append(ad)
        if isinstance(ad, WarmupAdapterProtocol):
            warmup.append(ad)
    return hl, ox, tuple(tradfi), tuple(warmup), raw_adapters


def _strategy_excluded_symbols(strategy: Strategy) -> frozenset[str]:
    """Collect symbols excluded by ``universe_spec`` and any attached ``PortfolioModel``."""
    excluded: set[str] = set()
    uni = getattr(strategy, "universe_spec", None)
    if uni is not None and getattr(uni, "exclude", None):
        excluded.update(str(s) for s in uni.exclude)
    w_spec = getattr(strategy, "weights_spec", None)
    if w_spec is not None and getattr(w_spec, "model", None) is not None:
        excluded.update(model_exclude_symbols(w_spec.model))
    return frozenset(excluded)


def _build_live_instrument_map(
    strategy: Strategy,
    hl_adapter: Hyperliquid,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    symbols: Sequence[str] | None = None,
    raw_adapters: Sequence[Any] = (),
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    """Resolve traded HL instruments and optional non-tradeable reference symbols."""
    if instruments is not None:
        resolved = {k: str(v) for k, v in resolve_instrument_map(instruments).items()}
    else:
        plan_probe = strategy.inspect(timeframe="1m")
        exclude_set = _strategy_excluded_symbols(strategy)
        syms: list[str] = []
        if symbol is not None:
            syms.append(symbol)
        if symbols is not None:
            for s in symbols:
                if s not in syms:
                    syms.append(s)
        if not syms:
            traded = list(
                getattr(plan_probe, "traded_symbols", ())
                or getattr(plan_probe, "tradable_symbols", ())
                or ()
            )
            refs = list(getattr(plan_probe, "reference_symbols", ()))
            syms.extend(traded)
            for r in refs:
                if r not in syms:
                    syms.append(r)
        if not syms:
            # Check attached tradeable adapters for an advertised symbol universe.
            for ad in raw_adapters:
                cap = ad.capabilities()
                if cap.tradeable and cap.symbols:
                    syms.extend(sorted(cap.symbols))
                    break
        if (
            not syms
            and not hl_adapter.hip3
            and bool(getattr(plan_probe, "uses_portfolio_model", False))
        ):
            try:
                syms = hl_adapter.fetch_perp_universe(exclude=exclude_set)
            except Exception:
                syms = []
        if exclude_set:
            syms = [s for s in syms if s not in exclude_set]
        if not syms:
            syms = ["xyz:XYZ100" if hl_adapter.hip3 else "BTC"]

        resolved = {}
        for s in syms:
            if s.startswith("^") or "=F" in s:
                clean = s.replace("^", "").replace("=F", "F").upper()
                resolved[s] = f"{clean}.TRADFI"
            else:
                resolved[s] = hl_adapter.resolve_instrument_id(s)

    traded_syms = tuple(s for s, iid in resolved.items() if iid.endswith(".HYPERLIQUID"))
    ref_syms = tuple(s for s, iid in resolved.items() if not iid.endswith(".HYPERLIQUID"))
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
    if raw_close is not None and math.isfinite(float(raw_close)) and float(raw_close) > 0.0:
        seeded_prices[sym] = float(raw_close)
    aux_vals = {
        k: float(v)
        for k, v in last_row.items()
        if k not in ("ts_event", "timestamp", "open", "high", "low", "close", "volume")
        and v is not None
        and not isinstance(v, (bool, str))
        and math.isfinite(float(v))
    }
    if aux_vals:
        seeded_aux[sym] = aux_vals


def _run_node(
    strategy: Strategy,
    *,
    mode: LiveModeLiteral,
    timeframe: str = "1m",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    ffill_limit: int | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-001",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
) -> LiveResult:
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds}")
    if warmup_bars is not None and (isinstance(warmup_bars, bool) or int(warmup_bars) <= 0):
        raise ValueError(f"warmup_bars must be a positive integer or None, got {warmup_bars!r}")

    hl_adapter, ox_adapter, tradfi_adapters, warmup_adapters, raw_adapters = _extract_adapters(
        strategy
    )
    if hl_adapter is None:
        probe_syms: list[str] = []
        if symbol:
            probe_syms.append(symbol)
        if symbols:
            probe_syms.extend(symbols)
        if isinstance(instruments, Mapping):
            probe_syms.extend(instruments.keys())
        elif isinstance(instruments, (list, tuple, set)):
            probe_syms.extend(str(x) for x in instruments)
        infer_hip3 = any(":" in s or "XYZ100" in s.upper() for s in probe_syms) or not probe_syms
        hl_adapter = Hyperliquid(hip3=infer_hip3)

    inst_map, traded_syms, ref_syms = _build_live_instrument_map(
        strategy,
        hl_adapter,
        instruments,
        symbol,
        symbols=symbols,
        raw_adapters=raw_adapters,
    )
    if not traded_syms:
        raise CompilationError(
            "No Hyperliquid traded instruments resolved for live/paper execution. "
            "Pass instruments={'xyz:XYZ100': 'xyz:XYZ100-USD-PERP.HYPERLIQUID'} or attach "
            ".use(nt.Hyperliquid(hip3=True))."
        )

    # Validate strategy statically before acquiring lock or connecting to live exchange feeds.
    plan = strategy.inspect(timeframe=timeframe, instruments=inst_map)
    sub_plan = build_live_subscription_plan(
        plan.required_streams,
        min_resolution=plan.min_resolution,
        settle_funding=settle_funding,
        has_tradfi_adapters=bool(tradfi_adapters),
        has_oxarchive_adapter=ox_adapter is not None,
    )

    state_root = Path(state_dir) if state_dir is not None else None
    state_path = (state_root / "state.json") if state_root is not None else None
    strategy_state_path = (state_root / "strategy_state.json") if state_root is not None else None
    events_path = (state_root / "events.jsonl") if state_root is not None else None

    with contextlib.ExitStack() as stack:
        if state_root is not None:
            stack.enter_context(StateDirLock(state_root))

        event_logger = _JsonlEventLogger(events_path)

        compiled: Any = strategy.compile(
            instruments=inst_map,
            timeframe=timeframe,
            ffill_limit=ffill_limit,
            reference_only=ref_syms,
        )

        # Restore persisted strategy + FundingLedgerFSM state BEFORE warmup hydration so
        # bulk warmup skips already-processed timestamps cleanly on restart.
        funding_ledger: FundingLedgerFSM | None = None
        if strategy_state_path is not None and strategy_state_path.is_file():
            saved_strat_bytes, saved_ledger = load_strategy_state(strategy_state_path)
            if saved_strat_bytes is not None and hasattr(compiled, "on_load"):
                compiled.on_load(saved_strat_bytes)
                event_logger.log("state_restored", path=str(strategy_state_path))
            if saved_ledger is not None:
                funding_ledger = saved_ledger

        if funding_ledger is None and settle_funding and mode == "paper":
            funding_ledger = FundingLedgerFSM(initial_watermark_ns=floor_hour_ns(time.time_ns()))

        # Filter subscribed bar types so Nautilus LiveNode never tries to subscribe to a
        # non-existent TRADFI venue data client and BarrierFSM does not wait for ref feeds.
        raw_sub_bts = getattr(compiled, "_subscribe_bar_types", None)
        if raw_sub_bts is not None:
            hl_sub_bts = tuple(
                bt for bt in raw_sub_bts if str(bt.instrument_id).endswith(".HYPERLIQUID")
            )
            if hasattr(compiled, "naughty_set_subscribed_bar_types"):
                compiled.naughty_set_subscribed_bar_types(hl_sub_bts)
            else:
                compiled._subscribe_bar_types = hl_sub_bts

        # Optional historical warmup hydration (prefer WarmupAdapterProtocol bulk path).
        warmup_bars_loaded = 0
        seeded_aux: dict[str, dict[str, float]] = {}
        seeded_prices: dict[str, float] = {}
        tf_ns = parse_timeframe_ns(timeframe)

        if hydrate_warmup and warmup_adapters:
            plan_warmup = int(getattr(plan, "warmup_by_tf", {}).get(timeframe, 0))
            min_bars = max(1, math.ceil((warmup_minutes * 60 * 1_000_000_000) / tf_ns))
            lookback_bars = (
                int(warmup_bars) if warmup_bars is not None else max(plan_warmup, min_bars)
            )
            for w_ad in warmup_adapters:
                frames = w_ad.hydrate_warmup_bulk(
                    traded_syms,
                    timeframe=timeframe,
                    lookback_bars=lookback_bars,
                    required_streams=plan.required_streams,
                )
                if not frames:
                    continue
                if hasattr(compiled, "naughty_hydrate_warmup_frames"):
                    warmup_bars_loaded += int(
                        compiled.naughty_hydrate_warmup_frames(frames, base_timeframe=timeframe)
                    )
                else:
                    for sym, wdf in frames.items():
                        if wdf.is_empty():
                            continue
                        if hasattr(compiled, "naughty_hydrate_warmup_frame"):
                            warmup_bars_loaded += int(
                                compiled.naughty_hydrate_warmup_frame(
                                    sym, wdf, base_timeframe=timeframe
                                )
                            )
                        else:
                            warmup_bars_loaded += len(wdf)
                for sym, wdf in frames.items():
                    _seed_from_warmup_frame(sym, wdf, seeded_aux, seeded_prices)
        elif hydrate_warmup and ox_adapter is not None:
            eff_warmup_minutes = (
                math.ceil((int(warmup_bars) * tf_ns) / (60 * 1_000_000_000))
                if warmup_bars is not None
                else warmup_minutes
            )
            for sym in traded_syms:
                wdf = ox_adapter.hydrate_warmup(
                    sym,
                    lookback_minutes=eff_warmup_minutes,
                    timeframe=timeframe,
                    required_streams=plan.required_streams
                    or frozenset({"oi", "premium", "l1_depth_usd"}),
                )
                if not wdf.is_empty():
                    if hasattr(compiled, "naughty_hydrate_warmup_frame"):
                        warmup_bars_loaded += int(
                            compiled.naughty_hydrate_warmup_frame(
                                sym,
                                wdf,
                                base_timeframe=timeframe,
                            )
                        )
                    else:
                        warmup_bars_loaded += len(wdf)
                    _seed_from_warmup_frame(sym, wdf, seeded_aux, seeded_prices)
                    if (
                        sym in seeded_aux
                        and not hasattr(compiled, "naughty_hydrate_warmup_frame")
                        and hasattr(compiled, "naughty_set_aux")
                    ):
                        last_row = wdf.row(-1, named=True)
                        compiled.naughty_set_aux(
                            sym, seeded_aux[sym], ts_event=int(last_row["ts_event"])
                        )

        # Seed TradFi / data-only reference symbols before LiveNode starts.
        if ref_syms and tradfi_adapters and hasattr(compiled, "naughty_hydrate_warmup_frame"):
            for tf_ad in tradfi_adapters:
                try:
                    bundle = tf_ad.load_backtest(plan, timeframe=timeframe, symbols=ref_syms)
                except Exception as exc:
                    event_logger.log(
                        "warmup_warning",
                        source=getattr(tf_ad, "name", type(tf_ad).__name__),
                        error=str(exc),
                    )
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
                            compiled.naughty_hydrate_warmup_frame(
                                r_sym,
                                r_df,
                                base_timeframe=r_tf,
                            )
                        )
                        if n_loaded > 0:
                            warmup_bars_loaded += n_loaded
                            last_c = float(r_df["close"][-1])
                            if math.isfinite(last_c):
                                seeded_prices[r_sym] = last_c

        # Build Nautilus v2 LiveNode.
        env = Environment.SANDBOX if mode == "paper" else Environment.LIVE
        builder = LiveNode.builder(trader_id, TraderId(trader_id), env)
        builder.add_data_client(
            HYPERLIQUID,
            HyperliquidDataClientFactory(),
            hl_adapter.build_data_client_config(),
        )
        if mode == "paper":
            builder.add_simulated_exec_client(
                HYPERLIQUID,
                SandboxExecutionClientFactory(),
                hl_adapter.build_sandbox_exec_config(
                    capital=capital,
                    fees=fees,
                    fee_model=fee_model,
                ),
            )
        else:
            builder.add_exec_client(
                HYPERLIQUID,
                HyperliquidExecutionClientFactory(),
                hl_adapter.build_live_exec_config(
                    private_key=private_key,
                    account_address=account_address,
                    vault_address=vault_address,
                ),
            )
        builder.with_timeout_connection_secs(int(timeout_connection_secs))
        builder.with_timeout_disconnection_secs(2)
        builder.with_delay_post_stop_secs(1)

        node = builder.build()

        symbol_by_inst_id = {InstrumentId.from_str(inst_map[sym]): sym for sym in traded_syms}
        bridge = _LiveAuxBridgeStrategy(NautilusStrategyConfig())
        bridge.configure(
            compiled_strategy=compiled,
            symbol_by_inst_id=symbol_by_inst_id,
            hl_adapter=hl_adapter,
            tradfi_adapters=tradfi_adapters,
            event_logger=event_logger,
            state_path=state_path,
            mode=mode,
            strategy_name=strategy.name,
            trader_id=trader_id,
            timeframe=timeframe,
            traded_symbols=traded_syms,
            reference_symbols=ref_syms,
            subscription_plan=sub_plan,
            funding_ledger=funding_ledger,
            strategy_state_path=strategy_state_path,
            ox_adapter=ox_adapter,
            on_bar_step=on_bar_step,
        )
        for sym, vals in seeded_aux.items():
            bridge.last_aux[sym] = dict(vals)
        for sym_k, px_v in seeded_prices.items():
            bridge.last_prices[sym_k] = px_v

        # Register bridge BEFORE compiled so MessageBus dispatches bridge.on_bar() before
        # compiled.on_bar() (capturing pre-rebalance funding snapshots and draining polls).
        node.add_strategy(bridge)
        node.add_strategy(compiled)

        handle = node.handle()
        timer: threading.Timer | None = None
        stop_watcher: threading.Thread | None = None
        watcher_done = threading.Event()
        t0 = time.monotonic()

        if max_seconds is not None:
            timer = threading.Timer(float(max_seconds), handle.stop)
            timer.daemon = True
            timer.start()

        if stop_event is not None:

            def _watch_stop_event() -> None:
                while not watcher_done.is_set():
                    if stop_event.wait(timeout=0.05):
                        with contextlib.suppress(Exception):
                            handle.stop()
                        return

            stop_watcher = threading.Thread(
                target=_watch_stop_event,
                name=f"naughty-stop-watcher-{trader_id}",
                daemon=True,
            )
            stop_watcher.start()

        try:
            node.run()
        finally:
            watcher_done.set()
            if timer is not None:
                timer.cancel()
            if stop_watcher is not None and stop_watcher.is_alive():
                stop_watcher.join(timeout=1.0)
            if strategy_state_path is not None:
                try:
                    save_strategy_state(strategy_state_path, compiled, funding_ledger)
                except Exception as exc:
                    event_logger.log("checkpoint_warning", reason="shutdown", error=str(exc))
            node.dispose()

        elapsed = time.monotonic() - t0

        # Final synchronous asset ctx snapshot only when strategy actually requires oi/premium.
        if sub_plan.poll_asset_ctxs and not any("oi" in v for v in bridge.last_aux.values()):
            try:
                ctxs = hl_adapter.fetch_asset_ctxs(traded_syms, timeout=3.0)
                for sym, vals in ctxs.items():
                    if vals:
                        bridge.last_aux.setdefault(sym, {}).update(vals)
                        bridge.aux_updates += 1
                        event_logger.log("aux_snapshot", symbol=sym, values=vals)
            except Exception:
                pass

        result = LiveResult(
            mode=mode,
            strategy_name=strategy.name,
            trader_id=trader_id,
            timeframe=timeframe,
            environment=hl_adapter.environment,
            traded_symbols=traded_syms,
            reference_symbols=ref_syms,
            elapsed_seconds=elapsed,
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
            funding_pnl=(funding_ledger.cumulative_funding if funding_ledger is not None else 0.0),
            funding_settlements=(
                funding_ledger.settlement_seq if funding_ledger is not None else 0
            ),
            strategy_state_path=strategy_state_path,
        )

        if state_path is not None:
            state_payload = {
                "saved_at_utc": datetime.now(tz=UTC).isoformat(),
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(result).items()},
                "coin_ids": [canonical_hl_coin(s) for s in traded_syms],
            }
            _atomic_write_json(state_path, state_payload)

        return result


def paper(
    strategy: Strategy,
    *,
    timeframe: str = "1m",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    ffill_limit: int | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-PAPER",
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
) -> LiveResult:
    """Run ``strategy`` in paper-trading mode against live exchange market data + Nautilus Sandbox.

    Uses NautilusTrader v2's native Rust ``HyperliquidDataClient`` paired with
    ``SandboxExecutionClient``, capability-driven market data subscriptions,
    ``FundingLedgerFSM`` for hourly ``:00`` perpetual funding accounting, and
    atomic ``state_dir`` persistence protected by an exclusive ``.lock`` file.
    """
    return _run_node(
        strategy,
        mode="paper",
        timeframe=timeframe,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        capital=capital,
        fees=fees,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ffill_limit=ffill_limit,
        state_dir=state_dir,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        warmup_bars=warmup_bars,
        trader_id=trader_id,
        timeout_connection_secs=timeout_connection_secs,
        stop_event=stop_event,
        on_bar_step=on_bar_step,
    )


def live(
    strategy: Strategy,
    *,
    timeframe: str = "1m",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    settle_funding: bool = True,
    ffill_limit: int | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    warmup_bars: int | None = None,
    trader_id: str = "NAUGHTY-LIVE",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    confirm_live: bool = False,
    timeout_connection_secs: int = 12,
    stop_event: threading.Event | None = None,
    on_bar_step: Callable[[int, Mapping[str, float]], None] | None = None,
) -> LiveResult:
    """Run ``strategy`` live with real capital on NautilusTrader v2 ``HyperliquidExecutionClient``.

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
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        settle_funding=settle_funding,
        ffill_limit=ffill_limit,
        state_dir=state_dir,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        warmup_bars=warmup_bars,
        trader_id=trader_id,
        private_key=private_key,
        account_address=account_address,
        vault_address=vault_address,
        timeout_connection_secs=timeout_connection_secs,
        stop_event=stop_event,
        on_bar_step=on_bar_step,
    )


@dataclass(frozen=True, slots=True)
class ParityReport:
    """3-way replay & checkpoint parity report across batch, hydrated, and restarted runs."""

    passed: bool
    mode: StrategyMode
    compared_bars: int
    max_abs_diff: float
    mismatches: tuple[str, ...]
    batch_trades: int
    hydrated_trades: int

    def summary(self) -> str:
        """Human-readable summary of the 3-way parity check."""
        verdict = "PASSED" if self.passed else "FAILED"
        lines = [
            f"ParityReport({verdict}, mode={self.mode.value}, "
            f"compared_bars={self.compared_bars}, max_abs_diff={self.max_abs_diff:.3e}, "
            f"batch_trades={self.batch_trades}, hydrated_trades={self.hydrated_trades}, "
            f"mismatches={len(self.mismatches)})"
        ]
        lines.extend(f"  - {item}" for item in self.mismatches[:20])
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _StepSnapshot:
    """Recorded per-step outputs used to compare batch, hydrated, and checkpointed paths."""

    ts_event: int
    watched: dict[str, dict[str, float | bool]]
    weights: dict[str, float]
    signals: dict[str, dict[str, float | bool]]
    hold_latches: dict[str, Any]


def _clone_strategy_fresh(strategy: Strategy) -> Strategy:
    """Return a strategy with a freshly cloned and reset ``PortfolioModel`` when present."""
    w_spec = strategy.weights_spec
    if w_spec is None or w_spec.model is None:
        return strategy
    try:
        model_copy = copy.deepcopy(w_spec.model)
        model_copy.reset()
        return replace(strategy, weights_spec=replace(w_spec, model=model_copy))
    except Exception:
        w_spec.model.reset()
        return strategy


def _bar_series_to_polars(
    series: BarArraySeries,
    *,
    ts_min: int | None = None,
    ts_max_exclusive: int | None = None,
) -> pl.DataFrame:
    ts = series.ts_event
    mask = np.ones(len(ts), dtype=np.bool_)
    if ts_min is not None:
        mask &= ts >= int(ts_min)
    if ts_max_exclusive is not None:
        mask &= ts < int(ts_max_exclusive)
    cols: dict[str, Any] = {
        "ts_event": ts[mask],
        "open": series.open[mask],
        "high": series.high[mask],
        "low": series.low[mask],
        "close": series.close[mask],
        "volume": series.volume[mask],
    }
    for k, arr in series.aux.items():
        cols[k] = arr[mask]
    return pl.DataFrame(cols)


def _slice_bar_series(
    series: BarArraySeries,
    *,
    ts_min: int | None = None,
    ts_max_exclusive: int | None = None,
) -> BarArraySeries:
    ts = series.ts_event
    mask = np.ones(len(ts), dtype=np.bool_)
    if ts_min is not None:
        mask &= ts >= int(ts_min)
    if ts_max_exclusive is not None:
        mask &= ts < int(ts_max_exclusive)
    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts[mask], dtype=np.int64),
        open=np.ascontiguousarray(series.open[mask], dtype=np.float64),
        high=np.ascontiguousarray(series.high[mask], dtype=np.float64),
        low=np.ascontiguousarray(series.low[mask], dtype=np.float64),
        close=np.ascontiguousarray(series.close[mask], dtype=np.float64),
        volume=np.ascontiguousarray(series.volume[mask], dtype=np.float64),
        aux={k: np.ascontiguousarray(arr[mask], dtype=np.float64) for k, arr in series.aux.items()},
    )


def _slice_prepared_dataset(
    dataset: _PreparedDataset,
    *,
    ts_min: int | None = None,
    ts_max_exclusive: int | None = None,
) -> _PreparedDataset:
    sliced_bars: dict[str, dict[str, BarArraySeries]] = {}
    for sym, tf_map in dataset.bars_by_symbol_tf.items():
        sliced_bars[sym] = {
            tf: _slice_bar_series(series, ts_min=ts_min, ts_max_exclusive=ts_max_exclusive)
            for tf, series in tf_map.items()
        }
    return _PreparedDataset(
        timeframe=dataset.timeframe,
        venue_spec=dataset.venue_spec,
        instrument_id_strs=dict(dataset.instrument_id_strs),
        price_precisions=dict(dataset.price_precisions),
        bars_by_symbol_tf=sliced_bars,
        reference_symbols=dataset.reference_symbols,
        instrument_specs=dict(dataset.instrument_specs),
        ticks_by_symbol={},
    )


def _build_aux_payload(
    dataset: _PreparedDataset,
) -> dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]]:
    payload: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for sym, tf_map in dataset.bars_by_symbol_tf.items():
        for tf_key, series in tf_map.items():
            if series.aux:
                payload[(sym, tf_key)] = (series.ts_event, series.aux)
    return payload


def _index_dataset_bars_by_ts(
    compiled: Any,
    dataset: _PreparedDataset,
) -> dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]]:
    tape = compiled._tape
    by_ts: dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]] = {}
    for sub in tape.sub_tapes:
        tf_idx = sub.tf_idx
        tf_name = sub.timeframe
        for sym_i in sub.sym_indices:
            sym = tape.all_symbols[sym_i]
            series = dataset.bars_by_symbol_tf.get(sym, {}).get(tf_name)
            if series is None or len(series) == 0:
                continue
            ts_arr = series.ts_event
            o_arr = series.open
            h_arr = series.high
            l_arr = series.low
            c_arr = series.close
            v_arr = series.volume
            for i in range(len(ts_arr)):
                t_val = int(ts_arr[i])
                by_ts.setdefault(t_val, {})[(tf_idx, sym_i)] = (
                    float(o_arr[i]),
                    float(h_arr[i]),
                    float(l_arr[i]),
                    float(c_arr[i]),
                    float(v_arr[i]),
                )
    return by_ts


def _capture_step_snapshot(
    compiled: Any,
    ts_event: int,
    *,
    capital: float,
) -> _StepSnapshot:
    tape = compiled._tape
    plan = compiled._plan
    fbuf = tape.fbuf
    bbuf = tape.bbuf
    base_idx = tape.base_tf_idx
    ohlcv_base = tape.ohlcv[base_idx]
    base_active = tape.step_active[base_idx]
    base_ffilled = tape.bar_is_ffilled[base_idx]
    tradable_syms: tuple[str, ...] = compiled._tradable_symbols

    watched: dict[str, dict[str, float | bool]] = {}
    if compiled._watch_items:
        for sym_i, sym in enumerate(tradable_syms):
            w_rec: dict[str, float | bool] = {}
            for w_name, sid, is_bool in compiled._watch_items:
                w_rec[w_name] = bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
            watched[sym] = w_rec

    weights: dict[str, float] = {}
    signals: dict[str, dict[str, float | bool]] = {}

    if plan.mode is StrategyMode.MODE_B:
        w_spec = compiled._spec.weights_spec
        every_ns = compiled._every_ns
        should_eval = every_ns is None or _is_timeframe_boundary(ts_event, every_ns)
        if should_eval and w_spec is not None:
            if w_spec.is_model and compiled._portfolio_model is not None:
                close_map: dict[str, float] = {}
                vol_map: dict[str, float] = {}
                aux_map: dict[str, Mapping[str, float]] = {}
                pos_map: dict[str, float] = {}
                act_w_map: dict[str, float] = {}
                active_map: dict[str, bool] = {}
                bars_map: dict[str, BarSnapshot] = {}
                empty_map: Mapping[str, float] = MappingProxyType({})
                for idx, sym in enumerate(tradable_syms):
                    is_act = bool(base_active[idx])
                    active_map[sym] = is_act
                    pos_map[sym] = 0.0
                    act_w_map[sym] = 0.0
                    if is_act:
                        o_v = float(ohlcv_base[idx, 0])
                        h_v = float(ohlcv_base[idx, 1])
                        l_v = float(ohlcv_base[idx, 2])
                        c_v = float(ohlcv_base[idx, 3])
                        v_v = float(ohlcv_base[idx, 4])
                        close_map[sym] = c_v
                        vol_map[sym] = v_v
                        bars_map[sym] = BarSnapshot(
                            open=o_v,
                            high=h_v,
                            low=l_v,
                            close=c_v,
                            volume=v_v,
                            is_ffilled=bool(base_ffilled[idx]),
                        )
                        sym_aux = compiled._extract_sym_aux(ohlcv_base, idx)
                        aux_map[sym] = MappingProxyType(sym_aux) if sym_aux else empty_map
                    else:
                        close_map[sym] = math.nan
                        vol_map[sym] = 0.0
                        aux_map[sym] = empty_map
                hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = (
                    MappingProxyType({s: tuple(compiled._bar_history[s]) for s in tradable_syms})
                    if compiled._model_history_window > 0
                    else MappingProxyType({})
                )
                ctx = PortfolioContext(
                    ts_event=ts_event,
                    symbols=tradable_syms,
                    close=MappingProxyType(close_map),
                    volume=MappingProxyType(vol_map),
                    aux=MappingProxyType(aux_map),
                    positions=MappingProxyType(pos_map),
                    actual_weights=MappingProxyType(act_w_map),
                    equity=float(capital),
                    active_mask=MappingProxyType(active_map),
                    bars=MappingProxyType(bars_map),
                    bar_history=hist_proxy,
                )
                raw_targets = compiled._portfolio_model.target_weights(ctx)
                for sym in tradable_syms:
                    val = float(raw_targets.get(sym, 0.0))
                    weights[sym] = val if math.isfinite(val) else 0.0
            elif w_spec.is_dict:
                for idx, sym in enumerate(tradable_syms):
                    sid = plan.leg_weight_slots[sym]
                    weights[sym] = float(fbuf[sid, idx])
            elif plan.weights_slot is not None:
                for idx, sym in enumerate(tradable_syms):
                    weights[sym] = float(fbuf[plan.weights_slot, idx])
    else:
        bool_slots = (
            ("universe_where", plan.universe_where_slot),
            ("long_enter", plan.long_enter_slot),
            ("long_exit", plan.long_exit_slot),
            ("short_enter", plan.short_enter_slot),
            ("short_exit", plan.short_exit_slot),
        )
        float_slots = (
            ("size", plan.size_slot),
            ("rank_by", plan.rank_by_slot),
            ("stop_loss", plan.stop_loss_slot),
            ("take_profit", plan.take_profit_slot),
            ("trailing_stop", plan.trailing_stop_slot),
        )
        for idx, sym in enumerate(tradable_syms):
            s_rec: dict[str, float | bool] = {}
            for name, sid in bool_slots:
                if sid is not None:
                    s_rec[name] = bool(bbuf[sid, idx])
            for name, sid in float_slots:
                if sid is not None:
                    s_rec[name] = float(fbuf[sid, idx])
            signals[sym] = s_rec

    return _StepSnapshot(
        ts_event=ts_event,
        watched=watched,
        weights=weights,
        signals=signals,
        hold_latches=tape.dump_hold_state(),
    )


def _step_compiled_range(
    compiled: Any,
    dataset: _PreparedDataset,
    ts_list: Sequence[int],
    *,
    record_from_ts: int,
    capital: float,
) -> list[_StepSnapshot]:
    aux_payload = _build_aux_payload(dataset)
    if aux_payload and hasattr(compiled, "naughty_ingest_aux_series"):
        compiled.naughty_ingest_aux_series(aux_payload)

    bars_by_ts = _index_dataset_bars_by_ts(compiled, dataset)
    tape = compiled._tape
    base_idx = tape.base_tf_idx
    snaps: list[_StepSnapshot] = []

    for ts_ev in ts_list:
        coincident = bars_by_ts.get(int(ts_ev), {})
        if not coincident:
            continue
        batch = FlushBatch(ts_event=int(ts_ev), bars=coincident)
        for htf_idx in tape.htf_indices_desc:
            if compiled._is_tf_coincident(htf_idx, batch):
                compiled._step_timeframe_sub_tape(htf_idx, batch)
        if not compiled._is_tf_coincident(base_idx, batch):
            continue
        compiled._step_timeframe_sub_tape(base_idx, batch)
        if compiled._portfolio_model is not None:
            compiled._notify_portfolio_model_bar(int(ts_ev))
        compiled._barrier.ctx.last_flushed_ts_event = int(ts_ev)
        if compiled._barrier.ctx.phase is BarrierPhase.IDLE:
            compiled._barrier.ctx.phase = BarrierPhase.FLUSHED
        if int(ts_ev) >= int(record_from_ts):
            snaps.append(_capture_step_snapshot(compiled, int(ts_ev), capital=capital))
    return snaps


def _attach_lifecycle_recorder(
    compiled: Any,
    *,
    record_from_ts: int,
) -> dict[int, dict[str, str]]:
    """Wrap ``_process_flush_batch`` on ``compiled`` to record Mode A lifecycle states per step."""
    recorded: dict[int, dict[str, str]] = {}
    orig_process = compiled._process_flush_batch

    def _wrapped(batch: FlushBatch, *, allow_orders: bool) -> None:
        orig_process(batch, allow_orders=allow_orders)
        if allow_orders and int(batch.ts_event) >= int(record_from_ts):
            recorded[int(batch.ts_event)] = {
                sym: lfsm.ctx.state.value
                for sym, lfsm in zip(compiled._tradable_symbols, compiled._lifecycles, strict=True)
            }

    compiled._process_flush_batch = _wrapped
    return recorded


def _compare_numeric_or_bool(
    a_val: float | bool,
    b_val: float | bool,
    *,
    atol: float,
) -> tuple[bool, float]:
    if isinstance(a_val, bool) or isinstance(b_val, bool):
        return (bool(a_val) == bool(b_val)), 0.0
    fa = float(a_val)
    fb = float(b_val)
    if math.isnan(fa) and math.isnan(fb):
        return True, 0.0
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return fa == fb, math.inf
    diff = abs(fa - fb)
    return diff <= atol, diff


def _compare_step_traces(
    label: str,
    ref_trace: Sequence[_StepSnapshot],
    other_trace: Sequence[_StepSnapshot],
    *,
    atol: float,
    mismatches: list[str],
) -> float:
    max_diff = 0.0
    if len(ref_trace) != len(other_trace):
        mismatches.append(
            f"{label}: step count mismatch (ref={len(ref_trace)} vs {label}={len(other_trace)})"
        )
    for ref_s, oth_s in zip(ref_trace, other_trace, strict=False):
        if ref_s.ts_event != oth_s.ts_event:
            mismatches.append(
                f"{label}: timestamp mismatch (ref={ref_s.ts_event} vs {label}={oth_s.ts_event})"
            )
            continue
        ts = ref_s.ts_event
        # 1. Watched expressions
        for sym in sorted(set(ref_s.watched) | set(oth_s.watched)):
            rw = ref_s.watched.get(sym, {})
            ow = oth_s.watched.get(sym, {})
            for w_name in sorted(set(rw) | set(ow)):
                if w_name not in rw or w_name not in ow:
                    mismatches.append(f"{label} ts={ts} watch[{sym}.{w_name}] missing")
                    continue
                ok, diff = _compare_numeric_or_bool(rw[w_name], ow[w_name], atol=atol)
                if math.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches.append(
                        f"{label} ts={ts} watch[{sym}.{w_name}] ref={rw[w_name]} != {ow[w_name]}"
                    )
        # 2. Mode B weights
        for sym in sorted(set(ref_s.weights) | set(oth_s.weights)):
            if sym not in ref_s.weights or sym not in oth_s.weights:
                mismatches.append(f"{label} ts={ts} weight[{sym}] missing")
                continue
            ok, diff = _compare_numeric_or_bool(ref_s.weights[sym], oth_s.weights[sym], atol=atol)
            if math.isfinite(diff):
                max_diff = max(max_diff, diff)
            if not ok:
                mismatches.append(
                    f"{label} ts={ts} weight[{sym}] "
                    f"ref={ref_s.weights[sym]} != {oth_s.weights[sym]}"
                )
        # 3. Mode A signals
        for sym in sorted(set(ref_s.signals) | set(oth_s.signals)):
            rs = ref_s.signals.get(sym, {})
            os_ = oth_s.signals.get(sym, {})
            for s_name in sorted(set(rs) | set(os_)):
                if s_name not in rs or s_name not in os_:
                    mismatches.append(f"{label} ts={ts} signal[{sym}.{s_name}] missing")
                    continue
                ok, diff = _compare_numeric_or_bool(rs[s_name], os_[s_name], atol=atol)
                if math.isfinite(diff):
                    max_diff = max(max_diff, diff)
                if not ok:
                    mismatches.append(
                        f"{label} ts={ts} signal[{sym}.{s_name}] ref={rs[s_name]} != {os_[s_name]}"
                    )
        # 4. Hold latches
        if ref_s.hold_latches != oth_s.hold_latches:
            mismatches.append(
                f"{label} ts={ts} hold_latches ref={ref_s.hold_latches} != {oth_s.hold_latches}"
            )
    return max_diff


def verify_parity(
    strategy: Strategy,
    *,
    data: Mapping[str, Any],
    timeframe: str,
    warmup_bars: int | None = None,
    restart_bar: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | str | None = None,
    atol: float = 1e-9,
) -> ParityReport:
    """Verify 3-way replay & checkpoint parity across batch, hydrated, and restarted execution.

    Compares across the post-warmup evaluation window ``[W .. N)``:
      (a) Full batch compiled strategy fed bars ``[0 .. N)`` (plus ``BacktestEngine`` trade check),
      (b) Fresh compiled strategy hydrated via ``naughty_hydrate_warmup_frames([0 .. W))`` then
          fed ``[W .. N)`` incrementally,
      (c) Fresh compiled strategy hydrated via ``naughty_hydrate_warmup_frames([0 .. W))``, fed
          ``[W .. R)``, checkpointed via ``on_save()``, loaded into a brand-new compiled strategy
          via ``on_load()``, and fed ``[R .. N)``.
    """
    if not isinstance(data, Mapping) or not data:
        raise ValueError("data must be a non-empty mapping of symbol -> DataFrame")
    if isinstance(atol, bool) or not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError(f"atol must be a finite non-negative float, got {atol!r}")
    eff_atol = float(atol)

    resolved_fees: Fees | None
    if isinstance(fees, str):
        presets = build_hl_fee_presets()
        key = fees.strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown fees preset {fees!r}; choose from {sorted(presets)}")
        resolved_fees = presets[key]
    else:
        resolved_fees = fees

    venue_spec = resolve_venue_spec(
        venue if venue is not None else "BINANCE_PERP",
        fees=resolved_fees,
    )
    pre_plan = strategy.inspect(timeframe=timeframe)
    full_dataset = _prepare_dataset(
        data,
        timeframe=timeframe,
        required_timeframes=pre_plan.timeframes,
        venue_spec=venue_spec,
        referenced_symbols=pre_plan.referenced_symbols,
        reference_symbols=frozenset(pre_plan.reference_symbols),
    )

    ref_set = full_dataset.reference_symbols
    ref_tuple = tuple(sorted(ref_set))
    tradable_ts_parts = [
        full_dataset.bars_by_symbol_tf[sym][timeframe].ts_event
        for sym in full_dataset.instrument_id_strs
        if sym not in ref_set and timeframe in full_dataset.bars_by_symbol_tf[sym]
    ]
    all_ts = (
        np.unique(np.concatenate(tradable_ts_parts))
        if tradable_ts_parts
        else np.empty(0, dtype=np.int64)
    )
    n_bars = int(all_ts.size)
    if n_bars < 3:
        raise ValueError(f"verify_parity requires at least 3 base bars, got {n_bars}")

    plan_warmup = int(pre_plan.warmup_by_tf.get(timeframe, 0))
    if warmup_bars is None:
        w_idx = (
            plan_warmup if (0 < plan_warmup < n_bars - 1) else max(1, min(n_bars - 2, n_bars // 3))
        )
    else:
        if isinstance(warmup_bars, bool) or not (1 <= int(warmup_bars) < n_bars - 1):
            raise ValueError(
                f"warmup_bars must satisfy 1 <= warmup_bars < {n_bars - 1}, got {warmup_bars!r}"
            )
        w_idx = int(warmup_bars)

    if restart_bar is None:
        r_idx = w_idx + max(1, (n_bars - w_idx) // 2)
    else:
        if isinstance(restart_bar, bool) or not (w_idx < int(restart_bar) < n_bars):
            raise ValueError(
                f"restart_bar must satisfy {w_idx} < restart_bar < {n_bars}, got {restart_bar!r}"
            )
        r_idx = int(restart_bar)

    ts_list = [int(t) for t in all_ts]
    ts_w = ts_list[w_idx]
    ts_r = ts_list[r_idx]
    eval_ts = ts_list[w_idx:]

    frames_0_w = {
        sym: _bar_series_to_polars(
            full_dataset.bars_by_symbol_tf[sym][timeframe],
            ts_max_exclusive=ts_w,
        )
        for sym in full_dataset.instrument_id_strs
    }
    frames_0_r = {
        sym: _bar_series_to_polars(
            full_dataset.bars_by_symbol_tf[sym][timeframe],
            ts_max_exclusive=ts_r,
        )
        for sym in full_dataset.instrument_id_strs
    }
    post_warmup_dataset = _slice_prepared_dataset(full_dataset, ts_min=ts_w)
    pre_restart_post_w_dataset = _slice_prepared_dataset(
        full_dataset,
        ts_min=ts_w,
        ts_max_exclusive=ts_r,
    )

    inst_ids = full_dataset.instrument_id_strs

    def _compile_fresh(strat_in: Strategy) -> Any:
        return strat_in.compile(
            instruments=inst_ids,
            timeframe=timeframe,
            reference_only=ref_tuple,
        )

    # Path (a): Full batch step-by-step on [0 .. N) + BacktestEngine sanity check
    comp_a = _compile_fresh(_clone_strategy_fresh(strategy))
    trace_a = _step_compiled_range(
        comp_a,
        full_dataset,
        ts_list,
        record_from_ts=ts_w,
        capital=capital,
    )

    comp_a_bt = _compile_fresh(_clone_strategy_fresh(strategy))
    batch_lifecycles = (
        _attach_lifecycle_recorder(comp_a_bt, record_from_ts=ts_w)
        if pre_plan.mode is StrategyMode.MODE_A
        else {}
    )
    batch_res = execute_nautilus_backtest(
        comp_a_bt,
        dataset=full_dataset,
        capital=capital,
        strategy_name=strategy.name,
    )
    batch_trades = int(batch_res.metrics["trade_count"])
    batch_trades_df = batch_res.trades()
    warmup_trades = (
        int(batch_trades_df.filter(pl.col("ts_opened") < ts_w).height)
        if batch_trades_df.height > 0 and "ts_opened" in batch_trades_df.columns
        else 0
    )

    # Path (b): Hydrated [0 .. W) -> incremental [W .. N) + BacktestEngine trade check
    comp_b = _compile_fresh(_clone_strategy_fresh(strategy))
    comp_b.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
    trace_b = _step_compiled_range(
        comp_b,
        full_dataset,
        eval_ts,
        record_from_ts=ts_w,
        capital=capital,
    )

    comp_b_bt = _compile_fresh(_clone_strategy_fresh(strategy))
    comp_b_bt.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
    hydrated_lifecycles = (
        _attach_lifecycle_recorder(comp_b_bt, record_from_ts=ts_w)
        if pre_plan.mode is StrategyMode.MODE_A
        else {}
    )
    hydrated_res = execute_nautilus_backtest(
        comp_b_bt,
        dataset=post_warmup_dataset,
        capital=capital,
        strategy_name=strategy.name,
    )
    hydrated_trades = int(hydrated_res.metrics["trade_count"])

    # Path (c): Hydrated [0 .. W) -> [W .. R) -> on_save() -> brand-new on_load() -> [R .. N)
    comp_c1 = _compile_fresh(_clone_strategy_fresh(strategy))
    comp_c1.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
    trace_c1 = _step_compiled_range(
        comp_c1,
        full_dataset,
        ts_list[w_idx:r_idx],
        record_from_ts=ts_w,
        capital=capital,
    )
    saved_blob = comp_c1.on_save()

    comp_c2 = _compile_fresh(_clone_strategy_fresh(strategy))
    comp_c2.on_load(saved_blob)
    comp_c2.naughty_hydrate_warmup_frames(frames_0_r, base_timeframe=timeframe)
    trace_c2 = _step_compiled_range(
        comp_c2,
        full_dataset,
        ts_list[r_idx:],
        record_from_ts=ts_r,
        capital=capital,
    )
    trace_c = [*trace_c1, *trace_c2]

    mismatches: list[str] = []
    max_diff = 0.0
    max_diff = max(
        max_diff,
        _compare_step_traces("hydrated", trace_a, trace_b, atol=eff_atol, mismatches=mismatches),
    )
    max_diff = max(
        max_diff,
        _compare_step_traces("checkpoint", trace_a, trace_c, atol=eff_atol, mismatches=mismatches),
    )

    if warmup_trades == 0:
        if batch_trades != hydrated_trades:
            mismatches.append(
                f"trade_count mismatch: batch_trades={batch_trades} != "
                f"hydrated_trades={hydrated_trades}"
            )
        if pre_plan.mode is StrategyMode.MODE_A:
            for ts_ev in sorted(set(batch_lifecycles) | set(hydrated_lifecycles)):
                b_lc = batch_lifecycles.get(ts_ev)
                h_lc = hydrated_lifecycles.get(ts_ev)
                if b_lc != h_lc:
                    mismatches.append(
                        f"hydrated ts={ts_ev} lifecycle ref={b_lc} != hydrated={h_lc}"
                    )

    # Verify Mode A lifecycle context round-trips losslessly across on_save() -> on_load() at R.
    if pre_plan.mode is StrategyMode.MODE_A:
        comp_c1_bt = _compile_fresh(_clone_strategy_fresh(strategy))
        comp_c1_bt.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
        execute_nautilus_backtest(
            comp_c1_bt,
            dataset=pre_restart_post_w_dataset,
            capital=capital,
            strategy_name=strategy.name,
        )
        bt_blob = comp_c1_bt.on_save()
        comp_c2_bt = _compile_fresh(_clone_strategy_fresh(strategy))
        comp_c2_bt.on_load(bt_blob)
        for sym, l1, l2 in zip(
            comp_c1_bt._tradable_symbols,
            comp_c1_bt._lifecycles,
            comp_c2_bt._lifecycles,
            strict=True,
        ):
            d1 = l1.ctx.to_dict()
            d2 = l2.ctx.to_dict()
            if d1 != d2:
                mismatches.append(
                    f"checkpoint lifecycle[{sym}] on_save/on_load mismatch: {d1} != {d2}"
                )

    return ParityReport(
        passed=len(mismatches) == 0,
        mode=pre_plan.mode,
        compared_bars=len(eval_ts),
        max_abs_diff=max_diff,
        mismatches=tuple(mismatches),
        batch_trades=batch_trades,
        hydrated_trades=hydrated_trades,
    )


__all__ = [
    "LiveModeLiteral",
    "LiveResult",
    "LiveSubscriptionPlan",
    "ParityReport",
    "StateDirLock",
    "StateDirLockError",
    "build_live_subscription_plan",
    "live",
    "load_live_state",
    "load_strategy_state",
    "paper",
    "save_strategy_state",
    "verify_parity",
]
