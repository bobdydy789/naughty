"""Live and paper runners (``nt.paper()`` and ``nt.live()``) on NautilusTrader v2 ``LiveNode``.

Design invariants:
- ZERO implicit state machine: runtime status and snapshots use frozen ``slots=True``
  dataclasses (``LiveResult``, ``LiveTelemetrySnapshot``) with explicit atomic
  temp-file-then-``os.replace`` JSON state persistence and structured JSONL logs.
- Native Nautilus v2 Rust execution & data:
  * ``nt.paper()`` wires Nautilus ``HyperliquidDataClient`` (real mainnet/testnet market
    data) + Nautilus ``SandboxExecutionClient`` (realistic paper fills + fees) +
    a lightweight companion HIP-3 ``metaAndAssetCtxs`` / TradFi poller so ``oi``,
    ``premium``, ``spread``, ``l1_depth_usd``, ``buy_vol``, ``sell_vol``, and TradFi
    reference symbols stream directly into ``CompiledTape``.
  * ``nt.live()`` wires Nautilus ``HyperliquidDataClient`` + ``HyperliquidExecutionClient``
    and requires an explicit ``confirm_live=True`` safety flag.
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID,
    HyperliquidDataClientFactory,
    HyperliquidExecutionClientFactory,
)
from nautilus_trader.adapters.sandbox import SandboxExecutionClientFactory
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNode
from nautilus_trader.model import (
    AggressorSide,
    InstrumentId,
    TraderId,
)
from nautilus_trader.trading import Strategy as NautilusStrategy
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

from naughty.adapters.hyperliquid import Hyperliquid, canonical_hl_coin
from naughty.adapters.oxarchive import OxArchive
from naughty.adapters.tradfi import ParquetTradFi, YahooTradFi
from naughty.expr import CompilationError
from naughty.runner import Fees
from naughty.strategy import InstrumentsInput, Strategy, resolve_instrument_map

type LiveModeLiteral = Literal["paper", "live"]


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

    def summary(self) -> str:
        """Human-readable one-line summary of the live/paper session."""
        return (
            f"LiveResult(mode={self.mode}, strategy={self.strategy_name!r}, "
            f"env={self.environment}, elapsed={self.elapsed_seconds:.2f}s, "
            f"quotes={self.quotes_received}, trades={self.trades_received}, "
            f"bars={self.bars_received}, aux={self.aux_updates})"
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via temp sibling + ``os.replace`` so crashes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str)
    tmp_path.write_text(data + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def load_live_state(state_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted JSON state from ``state_dir/state.json`` if present."""
    path = Path(state_dir) / "state.json"
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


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
    ``NaughtyStrategy`` so all ``naughty_set_aux(...)`` mutations are 100% thread-safe.
    """

    def __init__(self, config: NautilusStrategyConfig | None = None) -> None:
        super().__init__(config if config is not None else NautilusStrategyConfig())
        self._compiled: Any = None
        self._symbol_by_inst_id: dict[InstrumentId, str] = {}
        self._hl: Hyperliquid | None = None
        self._tradfi_adapters: tuple[YahooTradFi | ParquetTradFi, ...] = ()
        self._logger: _JsonlEventLogger = _JsonlEventLogger(None)
        self._state_path: Path | None = None
        self._mode: LiveModeLiteral = "paper"
        self._strategy_name: str = ""
        self._trader_id: str = ""
        self._timeframe: str = "1m"
        self._traded_symbols: tuple[str, ...] = ()
        self._reference_symbols: tuple[str, ...] = ()

        self.quotes_received: int = 0
        self.trades_received: int = 0
        self.bars_received: int = 0
        self.mark_updates: int = 0
        self.index_updates: int = 0
        self.funding_updates: int = 0
        self.aux_updates: int = 0

        self.last_prices: dict[str, float] = {}
        self.last_aux: dict[str, dict[str, float]] = {}
        self._flow_minute: dict[str, int] = {}
        self._flow_buy: dict[str, float] = {}
        self._flow_sell: dict[str, float] = {}

        self._poll_queue: queue.Queue[tuple[str, dict[str, float], int]] = queue.Queue()
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None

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
    ) -> None:
        self._compiled = compiled_strategy
        self._symbol_by_inst_id = dict(symbol_by_inst_id)
        self._hl = hl_adapter
        self._tradfi_adapters = tradfi_adapters
        self._logger = event_logger
        self._state_path = state_path
        self._mode = mode
        self._strategy_name = strategy_name
        self._trader_id = trader_id
        self._timeframe = timeframe
        self._traded_symbols = traded_symbols
        self._reference_symbols = reference_symbols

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
                sym, vals, ts_ns = self._poll_queue.get_nowait()
            except queue.Empty:
                break
            self._emit_aux(sym, vals, ts_event=ts_ns)
            self._logger.log("aux_poll", symbol=sym, values=vals)

    def _poll_loop(self) -> None:
        """Background daemon polling HIP-3 asset contexts (oi/premium) and TradFi feeds."""
        if self._hl is None:
            return
        interval = self._hl.poll_asset_ctx_secs
        tradfi_refreshed = False
        while not self._stop_event.is_set():
            ts_ns = time.time_ns()
            try:
                ctxs = self._hl.fetch_asset_ctxs(self._traded_symbols, timeout=4.0)
                for sym, vals in ctxs.items():
                    if vals:
                        self._poll_queue.put((sym, vals, ts_ns))
            except Exception as exc:
                self._logger.log("poll_warning", source="hyperliquid_ctx", error=str(exc))

            if not tradfi_refreshed and self._tradfi_adapters:
                for tf_ad in self._tradfi_adapters:
                    if isinstance(tf_ad, YahooTradFi):
                        try:
                            latest = tf_ad.fetch_latest()
                            for sym, vals in latest.items():
                                self._poll_queue.put((sym, vals, ts_ns))
                        except Exception as exc:
                            self._logger.log("poll_warning", source="yahoo_tradfi", error=str(exc))
                tradfi_refreshed = True

            self._stop_event.wait(interval)

    def on_start(self) -> None:
        env_name = self._hl.environment if self._hl is not None else "mainnet"
        self._logger.log(
            "session_start",
            mode=self._mode,
            strategy=self._strategy_name,
            environment=env_name,
            traded_symbols=list(self._traded_symbols),
            reference_symbols=list(self._reference_symbols),
        )
        for inst_id in self._symbol_by_inst_id:
            if self.cache.instrument(inst_id) is None:
                self._logger.log("instrument_missing", instrument_id=str(inst_id))
                continue
            self.subscribe_quotes(inst_id)
            self.subscribe_trades(inst_id)
            self.subscribe_mark_prices(inst_id)
            self.subscribe_index_prices(inst_id)
            self.subscribe_funding_rates(inst_id)

        self._poller_thread = threading.Thread(
            target=self._poll_loop,
            name=f"naughty-aux-poller-{self._trader_id}",
            daemon=True,
        )
        self._poller_thread.start()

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

    def on_trade(self, trade: Any) -> None:
        self._drain_poll_queue()
        sym = self._symbol_by_inst_id.get(trade.instrument_id)
        if sym is None:
            return
        self.trades_received += 1
        px = float(trade.price.as_double())
        sz = float(trade.size.as_double())
        ts_ns = int(trade.ts_event)
        minute_bucket = ts_ns // 60_000_000_000
        if self._flow_minute.get(sym) != minute_bucket:
            self._flow_minute[sym] = minute_bucket
            self._flow_buy[sym] = 0.0
            self._flow_sell[sym] = 0.0
        if trade.aggressor_side == AggressorSide.BUY:
            self._flow_buy[sym] = self._flow_buy.get(sym, 0.0) + sz
        else:
            self._flow_sell[sym] = self._flow_sell.get(sym, 0.0) + sz
        self.last_prices[sym] = px
        self._emit_aux(
            sym,
            {
                "buy_vol": self._flow_buy[sym],
                "sell_vol": self._flow_sell[sym],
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
        self._emit_aux(sym, {"funding": rate}, ts_event=int(funding_rate.ts_event))

    def on_bar(self, bar: Any) -> None:
        self._drain_poll_queue()
        self.bars_received += 1

    def on_stop(self) -> None:
        self._stop_event.set()
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=2.0)
        self._drain_poll_queue()
        self._logger.log(
            "session_stop",
            quotes=self.quotes_received,
            trades=self.trades_received,
            bars=self.bars_received,
            aux_updates=self.aux_updates,
        )


def _extract_adapters(
    strategy: Strategy,
) -> tuple[
    Hyperliquid | None,
    OxArchive | None,
    tuple[YahooTradFi | ParquetTradFi, ...],
]:
    raw_adapters = getattr(strategy, "adapters", None) or getattr(strategy, "_adapters", ())
    hl: Hyperliquid | None = None
    ox: OxArchive | None = None
    tradfi: list[YahooTradFi | ParquetTradFi] = []
    for ad in raw_adapters:
        if isinstance(ad, Hyperliquid) and hl is None:
            hl = ad
        elif isinstance(ad, OxArchive) and ox is None:
            ox = ad
        elif isinstance(ad, (YahooTradFi, ParquetTradFi)):
            tradfi.append(ad)
    return hl, ox, tuple(tradfi)


def _build_live_instrument_map(
    strategy: Strategy,
    hl_adapter: Hyperliquid,
    instruments: InstrumentsInput | None,
    symbol: str | None,
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]:
    """Resolve traded HL instruments and optional non-tradeable reference symbols."""
    if instruments is not None:
        resolved = {k: str(v) for k, v in resolve_instrument_map(instruments).items()}
    else:
        plan_probe = strategy.inspect(timeframe="1m")
        syms: list[str] = []
        if symbol is not None:
            syms.append(symbol)
        else:
            traded = list(
                getattr(plan_probe, "traded_symbols", ())
                or getattr(plan_probe, "tradable_symbols", ())
            )
            refs = list(getattr(plan_probe, "reference_symbols", ()))
            syms.extend(traded)
            for r in refs:
                if r not in syms:
                    syms.append(r)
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


def _run_node(
    strategy: Strategy,
    *,
    mode: LiveModeLiteral,
    timeframe: str = "1m",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    trader_id: str = "NAUGHTY-001",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    timeout_connection_secs: int = 12,
) -> LiveResult:
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds}")

    hl_adapter, ox_adapter, tradfi_adapters = _extract_adapters(strategy)
    if hl_adapter is None:
        # Infer HIP-3 default cleanly if user didn't explicitly attach Hyperliquid().
        probe_syms = []
        if symbol:
            probe_syms.append(symbol)
        if isinstance(instruments, Mapping):
            probe_syms.extend(instruments.keys())
        elif isinstance(instruments, (list, tuple, set)):
            probe_syms.extend(str(x) for x in instruments)
        infer_hip3 = any(":" in s or "XYZ100" in s.upper() for s in probe_syms) or not probe_syms
        hl_adapter = Hyperliquid(hip3=infer_hip3)

    inst_map, traded_syms, ref_syms = _build_live_instrument_map(
        strategy, hl_adapter, instruments, symbol
    )
    if not traded_syms:
        raise CompilationError(
            "No Hyperliquid traded instruments resolved for live/paper execution. "
            "Pass instruments={'xyz:XYZ100': 'xyz:XYZ100-USD-PERP.HYPERLIQUID'} or attach "
            ".use(nt.Hyperliquid(hip3=True))."
        )

    # Validate strategy statically before connecting to live exchange feeds.
    plan = strategy.inspect(timeframe=timeframe, instruments=inst_map)

    state_root = Path(state_dir) if state_dir is not None else None
    state_path = (state_root / "state.json") if state_root is not None else None
    events_path = (state_root / "events.jsonl") if state_root is not None else None
    event_logger = _JsonlEventLogger(events_path)

    # Compile NaughtyStrategy strictly for live-connected Hyperliquid instruments if any
    # non-HL reference symbols exist, while feeding reference symbols via aux bridge.
    compiled: Any = strategy.compile(
        instruments=inst_map,
        timeframe=timeframe,
        reference_only=ref_syms,
    )

    # Filter compiled._subscribe_bar_types so Nautilus LiveNode never tries to subscribe
    # to a non-existent TRADFI venue data client; TradFi ref symbols arrive via bridge.
    raw_sub_bts = getattr(compiled, "_subscribe_bar_types", None)
    if raw_sub_bts is not None:
        compiled._subscribe_bar_types = tuple(
            bt for bt in raw_sub_bts if str(bt.instrument_id).endswith(".HYPERLIQUID")
        )

    # Optional historical warmup hydration from OxArchive before LiveNode starts.
    warmup_bars_loaded = 0
    seeded_aux: dict[str, dict[str, float]] = {}
    if hydrate_warmup and ox_adapter is not None:
        for sym in traded_syms:
            wdf = ox_adapter.hydrate_warmup(
                sym,
                lookback_minutes=warmup_minutes,
                timeframe=timeframe,
                required_streams=plan.required_streams
                or frozenset({"oi", "premium", "l1_depth_usd"}),
            )
            if not wdf.is_empty():
                warmup_bars_loaded += len(wdf)
                last_row = wdf.row(-1, named=True)
                aux_vals = {
                    k: float(v)
                    for k, v in last_row.items()
                    if k not in ("ts_event", "open", "high", "low", "close", "volume")
                    and v is not None
                    and math.isfinite(float(v))
                }
                if aux_vals:
                    seeded_aux[sym] = aux_vals
                    if hasattr(compiled, "naughty_set_aux"):
                        compiled.naughty_set_aux(sym, aux_vals, ts_event=int(last_row["ts_event"]))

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
            hl_adapter.build_sandbox_exec_config(capital=capital, fees=fees),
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
    )
    for sym, vals in seeded_aux.items():
        bridge.last_aux[sym] = dict(vals)

    node.add_strategy(compiled)
    node.add_strategy(bridge)

    handle = node.handle()
    timer: threading.Timer | None = None
    t0 = time.monotonic()

    if max_seconds is not None:
        timer = threading.Timer(float(max_seconds), handle.stop)
        timer.daemon = True
        timer.start()

    try:
        node.run()
    finally:
        if timer is not None:
            timer.cancel()
        node.dispose()

    elapsed = time.monotonic() - t0

    # Final synchronous HIP-3 asset ctx snapshot if poller didn't complete in short smoke run.
    if not any("oi" in v for v in bridge.last_aux.values()):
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
    capital: float = 100_000.0,
    fees: Fees | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    trader_id: str = "NAUGHTY-PAPER",
    timeout_connection_secs: int = 12,
) -> LiveResult:
    """Run ``strategy`` in paper-trading mode against live exchange market data + Nautilus Sandbox.

    Uses NautilusTrader v2's native Rust ``HyperliquidDataClient`` (real mainnet/testnet quotes,
    trades, mark/index prices, funding, bars) paired with ``SandboxExecutionClient`` and
    a companion HIP-3 ``metaAndAssetCtxs`` poller for real-time ``oi`` and ``premium``.

    Args:
        strategy: Built ``nt.Strategy`` (optionally with ``.use(nt.Hyperliquid(...), ...)``).
        timeframe: Base strategy bar timeframe (e.g. ``"1m"``, ``"3m"``).
        instruments: Optional explicit ``{symbol: "SYM.HYPERLIQUID"}`` mapping.
        symbol: Optional single traded symbol shortcut (e.g. ``"xyz:XYZ100"``).
        capital: Starting simulated paper capital in USD (default ``100_000.0``).
        fees: Optional explicit ``nt.Fees`` override (defaults to attached ``Hyperliquid`` preset).
        state_dir: Optional directory for atomic ``state.json`` + structured ``events.jsonl``.
        max_seconds: Optional duration cap (ideal for smoke tests like ``max_seconds=6``).
        hydrate_warmup: If ``True`` and ``OxArchive`` is attached, pre-hydrate recent bars/aux.
        warmup_minutes: Minutes of warmup history to fetch when ``hydrate_warmup=True``.
        trader_id: Nautilus TraderId string.
        timeout_connection_secs: Connection timeout in seconds.
    """
    return _run_node(
        strategy,
        mode="paper",
        timeframe=timeframe,
        instruments=instruments,
        symbol=symbol,
        capital=capital,
        fees=fees,
        state_dir=state_dir,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        trader_id=trader_id,
        timeout_connection_secs=timeout_connection_secs,
    )


def live(
    strategy: Strategy,
    *,
    timeframe: str = "1m",
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    state_dir: str | Path | None = None,
    max_seconds: float | None = None,
    hydrate_warmup: bool = False,
    warmup_minutes: int = 90,
    trader_id: str = "NAUGHTY-LIVE",
    private_key: str | None = None,
    account_address: str | None = None,
    vault_address: str | None = None,
    confirm_live: bool = False,
    timeout_connection_secs: int = 12,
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
        state_dir=state_dir,
        max_seconds=max_seconds,
        hydrate_warmup=hydrate_warmup,
        warmup_minutes=warmup_minutes,
        trader_id=trader_id,
        private_key=private_key,
        account_address=account_address,
        vault_address=vault_address,
        timeout_connection_secs=timeout_connection_secs,
    )


__all__ = [
    "LiveModeLiteral",
    "LiveResult",
    "live",
    "load_live_state",
    "paper",
]
