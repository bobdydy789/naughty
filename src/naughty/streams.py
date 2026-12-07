"""Pluggable auxiliary stream registry, standard stream leaves, and adapter protocols."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, runtime_checkable

from nautilus_trader.model import DataType, register_custom_data_class

from naughty.expr import StreamField, stream

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl

    from naughty.runner.venues import Fees, VenueSpec
    from naughty.strategy import StrategyPlan

type ResolutionLiteral = Literal["bar", "tick"]
type AuxAggLiteral = Literal["sum", "last", "mean"]

OHLCV_STREAMS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")

_STANDARD_AUX_AGG: Final[dict[str, AuxAggLiteral]] = {
    "oi": "last",
    "premium": "last",
    "funding": "last",
    "oracle_px": "last",
    "mark_px": "last",
    "spread": "last",
    "buy_vol": "sum",
    "sell_vol": "sum",
    "bid_sz": "last",
    "ask_sz": "last",
    "l1_depth_usd": "last",
    "liq_buy_usd": "sum",
    "liq_sell_usd": "sum",
    "force_cancels": "sum",
}

AUX_RESAMPLE_AGG: Final[dict[str, AuxAggLiteral]] = {
    **_STANDARD_AUX_AGG,
    "funding_settlement": "sum",
}

STANDARD_AUX_STREAMS: Final[tuple[str, ...]] = tuple(_STANDARD_AUX_AGG)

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
force_cancels: StreamField = StreamField("force_cancels")


@dataclass(frozen=True, slots=True)
class AuxStreamUpdate:
    """Causal auxiliary stream payload emitted to ``NaughtyStrategy.on_data`` in live/paper.

    Registered with NautilusTrader v2 ``register_custom_data_class`` so instances can be
    wrapped in ``CustomData(AUX_STREAM_DATA_TYPE, update)`` and routed over the native
    Rust ``MessageBus`` or persisted to ``ParquetDataCatalog``.
    """

    symbol: str
    ts_event: int
    values: Mapping[str, float]
    timeframe: str | None = None
    ts_init: int | None = None

    def __post_init__(self) -> None:
        if self.ts_init is None:
            object.__setattr__(self, "ts_init", int(self.ts_event))

    @classmethod
    def type_name_static(cls) -> str:
        return cls.__name__

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "symbol": self.symbol,
            "values": json.dumps(
                {str(k): float(v) for k, v in self.values.items()},
                sort_keys=True,
            ),
            "timeframe": self.timeframe,
            "ts_event": int(self.ts_event),
            "ts_init": int(self.ts_event if self.ts_init is None else self.ts_init),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> AuxStreamUpdate:
        raw_vals = values.get("values")
        if raw_vals is None:
            parsed_vals: Mapping[str, Any] = {}
        elif isinstance(raw_vals, str):
            loaded = json.loads(raw_vals)
            parsed_vals = loaded if isinstance(loaded, Mapping) else {}
        else:
            parsed_vals = dict(raw_vals)
        ts_ev = int(values["ts_event"])
        raw_init = values.get("ts_init")
        return cls(
            symbol=str(values["symbol"]),
            ts_event=ts_ev,
            values={str(k): float(v) for k, v in parsed_vals.items()},
            timeframe=values.get("timeframe"),
            ts_init=ts_ev if raw_init is None else int(raw_init),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: bytes | str | Mapping[str, Any]) -> AuxStreamUpdate:
        return cls.from_dict(json.loads(data) if isinstance(data, (bytes, str)) else data)

    @classmethod
    def arrow_schema_py(cls) -> Any:
        import pyarrow as pa  # noqa: PLC0415

        return pa.schema(
            [
                pa.field("symbol", pa.string()),
                pa.field("values", pa.string()),
                pa.field("timeframe", pa.string()),
                pa.field("type", pa.string(), nullable=False),
                pa.field("ts_event", pa.timestamp("ns", tz="UTC"), nullable=False),
                pa.field("ts_init", pa.timestamp("ns", tz="UTC"), nullable=False),
            ]
        )

    @classmethod
    def encode_record_batch_py(cls, items: Sequence[AuxStreamUpdate]) -> Any:
        import pyarrow as pa  # noqa: PLC0415

        return pa.RecordBatch.from_pylist(
            [item.to_dict() for item in items],
            schema=cls.arrow_schema_py(),
        )

    @classmethod
    def decode_record_batch_py(
        cls,
        metadata: Mapping[str, Any],
        batch: Any,
    ) -> list[AuxStreamUpdate]:
        del metadata
        for name in ("ts_event", "ts_init"):
            idx = batch.schema.get_field_index(name)
            if idx >= 0:
                batch = batch.set_column(idx, name, batch.column(idx).cast("int64"))
        return [cls.from_dict(row) for row in batch.to_pylist()]


register_custom_data_class(AuxStreamUpdate)
AUX_STREAM_DATA_TYPE: Final[DataType] = DataType(AuxStreamUpdate.__name__)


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
    venue_spec: VenueSpec | None = None
    default_fees: Fees | None = None


@dataclass(frozen=True, slots=True)
class AdapterDataBundle:
    """Normalized historical dataset returned by ``AdapterProtocol.load_backtest()``."""

    bars: dict[str, dict[str, pl.DataFrame]]
    instruments: dict[str, str] = field(default_factory=dict)
    instrument_specs: dict[str, Any] = field(default_factory=dict)
    tradeable_symbols: frozenset[str] | None = None
    reference_symbols: frozenset[str] = frozenset()
    ticks: dict[str, list[Any]] = field(default_factory=dict)
    venue_spec: VenueSpec | None = None
    fees: Fees | None = None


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
    """Optional bulk multi-symbol warmup hydration protocol for fast live/paper startup."""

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
    "AUX_STREAM_DATA_TYPE",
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
    "force_cancels",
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
