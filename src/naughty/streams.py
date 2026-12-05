"""Pluggable auxiliary stream registry, standard stream leaves, and adapter protocols."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, runtime_checkable

import polars as pl

from naughty.expr import StreamField, stream

if TYPE_CHECKING:
    from naughty.strategy import StrategyPlan

type ResolutionLiteral = Literal["bar", "tick"]
type AuxAggLiteral = Literal["sum", "last", "mean"]

OHLCV_STREAMS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")

STANDARD_AUX_STREAMS: Final[tuple[str, ...]] = (
    "oi",
    "premium",
    "funding",
    "oracle_px",
    "mark_px",
    "spread",
    "buy_vol",
    "sell_vol",
    "bid_sz",
    "ask_sz",
    "l1_depth_usd",
    "liq_buy_usd",
    "liq_sell_usd",
)

AUX_RESAMPLE_AGG: Final[dict[str, AuxAggLiteral]] = {
    "buy_vol": "sum",
    "sell_vol": "sum",
    "liq_buy_usd": "sum",
    "liq_sell_usd": "sum",
    "oi": "last",
    "premium": "last",
    "funding": "last",
    "oracle_px": "last",
    "mark_px": "last",
    "spread": "last",
    "bid_sz": "last",
    "ask_sz": "last",
    "l1_depth_usd": "last",
}

# Pre-defined standard auxiliary stream leaf expressions
oi: StreamField = StreamField("oi")
premium: StreamField = StreamField("premium")
funding: StreamField = StreamField("funding")
oracle_px: StreamField = StreamField("oracle_px")
mark_px: StreamField = StreamField("mark_px")
spread: StreamField = StreamField("spread")
buy_vol: StreamField = StreamField("buy_vol")
sell_vol: StreamField = StreamField("sell_vol")
bid_sz: StreamField = StreamField("bid_sz")
ask_sz: StreamField = StreamField("ask_sz")
l1_depth_usd: StreamField = StreamField("l1_depth_usd")
liq_buy_usd: StreamField = StreamField("liq_buy_usd")
liq_sell_usd: StreamField = StreamField("liq_sell_usd")


@dataclass(frozen=True, slots=True)
class AuxStreamUpdate:
    """Causal auxiliary stream payload emitted to ``NaughtyStrategy.on_data`` in live/paper."""

    symbol: str
    ts_event: int
    values: Mapping[str, float]
    timeframe: str | None = None


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    """Static capability advertisement inspected by ``Strategy.inspect()`` and ``nt.run()``."""

    name: str
    provides_ohlcv: bool = True
    provides_streams: frozenset[str] = frozenset()
    resolutions: frozenset[ResolutionLiteral] = frozenset({"bar"})
    supports_execution: bool = False
    supports_live: bool = False
    tradeable: bool = True
    symbols: frozenset[str] | None = None
    venue_spec: Any | None = None
    default_fees: Any | None = None


@dataclass(frozen=True, slots=True)
class AdapterDataBundle:
    """Normalized historical dataset returned by ``AdapterProtocol.load_backtest()``."""

    bars: dict[str, dict[str, pl.DataFrame]]
    instruments: dict[str, str] = field(default_factory=dict)
    instrument_specs: dict[str, Any] = field(default_factory=dict)
    tradeable_symbols: frozenset[str] | None = None
    reference_symbols: frozenset[str] = frozenset()
    ticks: dict[str, list[Any]] = field(default_factory=dict)
    venue_spec: Any | None = None
    fees: Any | None = None


@runtime_checkable
class AdapterProtocol(Protocol):
    """Pluggable adapter protocol consumed by ``Strategy.use()``, ``inspect()``, ``run()``."""

    @property
    def name(self) -> str: ...

    def capabilities(self) -> AdapterCapabilities: ...

    def can_provide_symbol(self, symbol: str) -> bool: ...

    def load_backtest(
        self,
        plan: StrategyPlan,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None: ...


@runtime_checkable
class WarmupAdapterProtocol(Protocol):
    """Optional bulk multi-symbol warmup hydration protocol for fast live/paper startup.

    Adapters implementing this protocol (such as parquet/archive-backed adapters)
    can hydrate hundreds of symbols in seconds instead of issuing per-symbol REST calls.
    """

    def hydrate_warmup_bulk(
        self,
        symbols: Sequence[str],
        *,
        timeframe: str,
        lookback_bars: int,
        required_streams: frozenset[str] = frozenset(),
    ) -> Mapping[str, pl.DataFrame]: ...


__all__ = [
    "AUX_RESAMPLE_AGG",
    "OHLCV_STREAMS",
    "STANDARD_AUX_STREAMS",
    "AdapterCapabilities",
    "AdapterDataBundle",
    "AdapterProtocol",
    "AuxAggLiteral",
    "AuxStreamUpdate",
    "ResolutionLiteral",
    "StreamField",
    "WarmupAdapterProtocol",
    "ask_sz",
    "bid_sz",
    "buy_vol",
    "funding",
    "l1_depth_usd",
    "liq_buy_usd",
    "liq_sell_usd",
    "mark_px",
    "oi",
    "oracle_px",
    "premium",
    "sell_vol",
    "spread",
    "stream",
]
