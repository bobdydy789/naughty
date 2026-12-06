"""Venue presets, fee/slippage models, bar types, and synthetic Nautilus instruments."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final

import numpy as np
from nautilus_trader.execution import FeeModel
from nautilus_trader.model import (
    AccountType,
    AggregationSource,
    BarAggregation,
    BarSpecification,
    BarType,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    Equity,
    InstrumentId,
    LiquiditySide,
    Money,
    OmsType,
    OrderType,
    Price,
    PriceType,
    Quantity,
    Symbol,
)

from naughty.expr import CompilationError, InvalidExprError, parse_timeframe_spec

type NautilusInstrument = CryptoPerpetual | CurrencyPair | Equity

_UNIT_TO_BAR_AGG: Final[dict[str, BarAggregation]] = {
    "s": BarAggregation.SECOND,
    "m": BarAggregation.MINUTE,
    "h": BarAggregation.HOUR,
    "d": BarAggregation.DAY,
    "w": BarAggregation.WEEK,
}
_BAR_AGG_TO_UNIT: Final[dict[BarAggregation, str]] = {
    agg: unit for unit, agg in _UNIT_TO_BAR_AGG.items()
}


def _validate_fee_float(value: object, name: str, lo: float, hi: float | None = None) -> float:
    bounds = f"[{lo}, {hi})" if hi is not None else f">= {lo}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidExprError(f"Fees.{name} must be a finite float in {bounds}, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < lo or (hi is not None and fval >= hi):
        raise InvalidExprError(f"Fees.{name} must be finite and {bounds}, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


@dataclass(frozen=True, slots=True)
class Fees:
    """Maker/taker commission rates in decimal ratio scale (maker permits rebates down to -5bps)."""

    maker: float = 0.0
    taker: float = 0.0
    include_spread: bool = False
    stop_slip_offset: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "maker", _validate_fee_float(self.maker, "maker", -0.0005, 1.0))
        object.__setattr__(self, "taker", _validate_fee_float(self.taker, "taker", 0.0, 1.0))
        if not isinstance(self.include_spread, bool):
            raise InvalidExprError(
                f"Fees.include_spread must be a bool, got {self.include_spread!r}."
            )
        object.__setattr__(
            self,
            "stop_slip_offset",
            _validate_fee_float(self.stop_slip_offset, "stop_slip_offset", 0.0),
        )


class AssetClass(StrEnum):
    """Instrument asset class used when synthesizing venue instruments."""

    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    EQUITY = "equity"


@dataclass(frozen=True, slots=True)
class VenueSpec:
    """Simulated venue configuration preset for backtests and sweeps."""

    name: str
    asset_class: AssetClass
    oms_type: OmsType = OmsType.NETTING
    account_type: AccountType = AccountType.MARGIN
    base_currency: str = "USDT"
    fees: Fees = Fees(maker=0.0002, taker=0.0004)
    margin_init: float = 0.05
    margin_maint: float = 0.025
    symbol_suffix: str = ""
    allow_cash_borrowing: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidExprError(f"VenueSpec.name must be non-empty, got {self.name!r}.")
        if not isinstance(self.base_currency, str) or not self.base_currency.strip():
            raise InvalidExprError(
                f"VenueSpec.base_currency must be non-empty, got {self.base_currency!r}."
            )
        if not (0.0 < self.margin_init <= 1.0) or not (0.0 < self.margin_maint <= 1.0):
            raise InvalidExprError("VenueSpec margin_init and margin_maint must be in (0.0, 1.0].")

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_venue_spec,
            (
                self.name,
                self.asset_class,
                self.oms_type.name,
                self.account_type.name,
                self.base_currency,
                self.fees,
                self.margin_init,
                self.margin_maint,
                self.symbol_suffix,
                self.allow_cash_borrowing,
            ),
        )


def _reconstruct_venue_spec(
    name: str,
    asset_class: AssetClass,
    oms_name: str,
    account_name: str,
    base_currency: str,
    fees: Fees,
    margin_init: float,
    margin_maint: float,
    symbol_suffix: str,
    allow_cash_borrowing: bool,
) -> VenueSpec:
    return VenueSpec(
        name=name,
        asset_class=asset_class,
        oms_type=OmsType.from_str(oms_name),
        account_type=AccountType.from_str(account_name),
        base_currency=base_currency,
        fees=fees,
        margin_init=margin_init,
        margin_maint=margin_maint,
        symbol_suffix=symbol_suffix,
        allow_cash_borrowing=allow_cash_borrowing,
    )


_BINANCE_PERP_SPEC = VenueSpec(
    name="BINANCE",
    asset_class=AssetClass.CRYPTO_PERP,
    base_currency="USDT",
    fees=Fees(maker=0.0002, taker=0.0004),
    symbol_suffix="-PERP",
)
_BINANCE_SPOT_SPEC = VenueSpec(
    name="BINANCE",
    asset_class=AssetClass.CRYPTO_SPOT,
    account_type=AccountType.CASH,
    base_currency="USDT",
    fees=Fees(maker=0.001, taker=0.001),
    margin_init=1.0,
    margin_maint=1.0,
)
_EQUITY_SPEC = VenueSpec(
    name="EQUITY",
    asset_class=AssetClass.EQUITY,
    base_currency="USD",
    fees=Fees(maker=0.0, taker=0.0005),
    margin_init=0.25,
    margin_maint=0.125,
)
_HL_PERP_SPEC = VenueSpec(
    name="HYPERLIQUID",
    asset_class=AssetClass.CRYPTO_PERP,
    base_currency="USDC",
    fees=Fees(maker=0.00015, taker=0.00045),
    symbol_suffix="-USD-PERP",
)

PRESET_VENUES: Final[dict[str, VenueSpec]] = {
    "BINANCE_PERP": _BINANCE_PERP_SPEC,
    "BINANCE_SPOT": _BINANCE_SPOT_SPEC,
    "BINANCE": _BINANCE_SPOT_SPEC,
    "BYBIT_PERP": replace(_BINANCE_PERP_SPEC, name="BYBIT", fees=Fees(maker=0.0002, taker=0.00055)),
    "EQUITY": _EQUITY_SPEC,
    "NASDAQ": replace(_EQUITY_SPEC, name="NASDAQ"),
    "NYSE": replace(_EQUITY_SPEC, name="NYSE"),
    "HYPERLIQUID_PERP": _HL_PERP_SPEC,
    "HYPERLIQUID": _HL_PERP_SPEC,
    "HYPERLIQUID_HIP3": replace(_HL_PERP_SPEC, fees=Fees(maker=-0.00001, taker=0.00009)),
}


def resolve_venue_spec(venue: str | VenueSpec, fees: Fees | None = None) -> VenueSpec:
    """Resolve a preset venue name or custom ``VenueSpec``, applying optional ``fees`` override."""
    if isinstance(venue, VenueSpec):
        spec = venue
    elif isinstance(venue, str):
        key = venue.strip().upper()
        if key not in PRESET_VENUES:
            raise CompilationError(
                f"Unknown venue preset {venue!r}; expected one of {sorted(PRESET_VENUES)} "
                "or a custom VenueSpec."
            )
        spec = PRESET_VENUES[key]
    else:
        raise CompilationError(f"venue must be str or VenueSpec, got {type(venue).__name__!r}.")
    if fees is not None:
        if not isinstance(fees, Fees):
            raise InvalidExprError(f"fees must be a Fees instance, got {fees!r}.")
        return replace(spec, fees=fees)
    return spec


def make_bar_type(instrument_id: InstrumentId, timeframe: str) -> BarType:
    """Build standard external ``LAST`` ``BarType`` for ``(instrument_id, timeframe)``."""
    step, unit = parse_timeframe_spec(timeframe)
    spec = BarSpecification(step, _UNIT_TO_BAR_AGG[unit], PriceType.LAST)
    return BarType(instrument_id, spec, AggregationSource.EXTERNAL)


def build_synthetic_instrument(
    *,
    alias: str,
    instrument_id: InstrumentId,
    venue_spec: VenueSpec,
    price_precision: int = 4,
) -> NautilusInstrument:
    """Construct a Nautilus ``CryptoPerpetual``, ``CurrencyPair``, or ``Equity`` instrument."""
    prec = min(max(int(price_precision), 0), 8)
    px_step_str = "1" if prec == 0 else f"0.{'0' * (prec - 1)}1"
    price_inc = Price.from_str(px_step_str)
    quote_ccy = Currency.from_str(venue_spec.base_currency)
    raw_sym = Symbol(instrument_id.symbol.value)

    if venue_spec.asset_class is AssetClass.EQUITY:
        return Equity(
            instrument_id=instrument_id,
            raw_symbol=raw_sym,
            currency=quote_ccy,
            price_precision=prec,
            price_increment=price_inc,
            ts_event=0,
            ts_init=0,
            lot_size=Quantity.from_int(1),
            min_quantity=Quantity.from_int(1),
        )

    quote_code = venue_spec.base_currency.upper()
    upper_alias = alias.upper()
    if upper_alias.endswith(quote_code) and len(upper_alias) > len(quote_code):
        base_code = upper_alias[: -len(quote_code)]
    else:
        base_code = upper_alias
    base_ccy = Currency.from_str(base_code)
    size_inc = Quantity.from_str("0.000001")
    min_notional = Money(1.0, quote_ccy)

    if venue_spec.asset_class is AssetClass.CRYPTO_PERP:
        return CryptoPerpetual(
            instrument_id=instrument_id,
            raw_symbol=raw_sym,
            base_currency=base_ccy,
            quote_currency=quote_ccy,
            settlement_currency=quote_ccy,
            is_inverse=False,
            price_precision=prec,
            size_precision=6,
            price_increment=price_inc,
            size_increment=size_inc,
            ts_event=0,
            ts_init=0,
            min_quantity=size_inc,
            min_notional=min_notional,
            margin_init=Decimal(str(venue_spec.margin_init)),
            margin_maint=Decimal(str(venue_spec.margin_maint)),
        )

    return CurrencyPair(
        instrument_id=instrument_id,
        raw_symbol=raw_sym,
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        price_precision=prec,
        size_precision=6,
        price_increment=price_inc,
        size_increment=size_inc,
        ts_event=0,
        ts_init=0,
        min_quantity=size_inc,
        min_notional=min_notional,
    )


def _instrument_unit_notional(inst: NautilusInstrument, price: float) -> float:
    mult = float(inst.multiplier.as_double()) if inst.multiplier is not None else 1.0
    if bool(getattr(inst, "is_inverse", False)):
        return (mult / price) if price > 0.0 else 0.0
    return price * mult


class _SpreadSlipFeeModel(FeeModel):
    """Maker/taker fee model adding causal half-spread taker cost and stop-loss slippage."""

    def __init__(
        self,
        *,
        maker: float,
        taker: float,
        include_spread: bool,
        stop_slip_offset: float,
        spread_series_by_inst: Mapping[str, tuple[np.ndarray, np.ndarray]],
        quote_tick_insts: frozenset[str],
    ) -> None:
        super().__init__()
        self._maker = float(maker)
        self._taker = float(taker)
        self._include_spread = bool(include_spread)
        self._stop_slip_offset = float(stop_slip_offset)
        self._spread_series = dict(spread_series_by_inst)
        self._quote_tick_insts = quote_tick_insts

    def _lookup_spread(self, iid_str: str, ts_ns: int) -> float:
        entry = self._spread_series.get(iid_str)
        if entry is None:
            return 0.0
        ts_arr, sp_arr = entry
        if ts_arr.size == 0:
            return 0.0
        idx = int(np.searchsorted(ts_arr, ts_ns, side="right")) - 1
        if idx < 0:
            return 0.0
        val = float(sp_arr[idx])
        return val if (math.isfinite(val) and val > 0.0) else 0.0

    def get_commission(
        self,
        _order: Any,
        _fill_quantity: Any,
        _fill_px: Any,
        _instrument: Any,
    ) -> Money:
        qty_f = (
            float(_fill_quantity.as_double())
            if hasattr(_fill_quantity, "as_double")
            else float(_fill_quantity)
        )
        px_f = float(_fill_px.as_double()) if hasattr(_fill_px, "as_double") else float(_fill_px)
        mult = (
            float(_instrument.multiplier.as_double())
            if getattr(_instrument, "multiplier", None) is not None
            else 1.0
        )
        is_maker = getattr(_order, "liquidity_side", None) == LiquiditySide.MAKER
        rate = self._maker if is_maker else self._taker
        comm = qty_f * px_f * mult * rate

        iid_str = str(_instrument.id)
        if self._include_spread and not is_maker and iid_str not in self._quote_tick_insts:
            ts_ns = int(getattr(_order, "ts_last", 0))
            sp = self._lookup_spread(iid_str, ts_ns)
            if sp > 0.0:
                comm += 0.5 * sp * qty_f * mult

        if self._stop_slip_offset > 0.0 and getattr(_order, "order_type", None) in (
            OrderType.STOP_MARKET,
            OrderType.TRAILING_STOP_MARKET,
        ):
            comm += self._stop_slip_offset * qty_f * mult

        raw_ccy = getattr(_instrument, "quote_currency", None) or getattr(
            _instrument, "currency", None
        )
        q_ccy: Currency = raw_ccy if isinstance(raw_ccy, Currency) else Currency.from_str("USD")
        return Money(comm, q_ccy)


__all__ = [
    "PRESET_VENUES",
    "_BAR_AGG_TO_UNIT",
    "_UNIT_TO_BAR_AGG",
    "AssetClass",
    "Fees",
    "NautilusInstrument",
    "VenueSpec",
    "_SpreadSlipFeeModel",
    "_instrument_unit_notional",
    "_reconstruct_venue_spec",
    "build_synthetic_instrument",
    "make_bar_type",
    "resolve_venue_spec",
]
