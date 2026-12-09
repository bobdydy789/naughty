"""Venue presets, fee/slippage models, bar types, and synthetic Nautilus instruments."""

import math
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, assert_never
lazy from collections.abc import Callable, Mapping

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
type FeeRateProvider = Callable[[str, int], float | None]
type FeeSpreadProvider = Callable[[str, int], float | None]
type FeeScheduleMap = Mapping[str, tuple[np.ndarray, np.ndarray]]

_DEFAULT_TIERED_MAJORS: Final[frozenset[str]] = frozenset({"BTC", "ETH"})
_PERP_SUFFIXES: Final[tuple[str, ...]] = (
    "-USD-PERP",
    "-USDC-PERP",
    "-USDT-PERP",
    "-PERP",
)

_UNIT_TO_BAR_AGG: Final[frozendict[str, BarAggregation]] = frozendict(
    {
        "s": BarAggregation.SECOND,
        "m": BarAggregation.MINUTE,
        "h": BarAggregation.HOUR,
        "d": BarAggregation.DAY,
        "w": BarAggregation.WEEK,
    }
)
_BAR_AGG_TO_UNIT: Final[frozendict[BarAggregation, str]] = frozendict(
    {agg: unit for unit, agg in _UNIT_TO_BAR_AGG.items()}
)


def _validate_bounded_float(
    value: object,
    owner: str,
    name: str,
    lo: float,
    hi: float | None = None,
) -> float:
    bounds = f"[{lo}, {hi})" if hi is not None else f">= {lo}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidExprError(f"{owner}.{name} must be a finite float in {bounds}, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < lo or (hi is not None and fval >= hi):
        raise InvalidExprError(f"{owner}.{name} must be finite and {bounds}, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


def _validate_fee_float(value: object, name: str, lo: float, hi: float | None = None) -> float:
    return _validate_bounded_float(value, "Fees", name, lo, hi)


@dataclass(frozen=True, slots=True)
class Fees:
    """Maker/taker commission rates in decimal ratio scale (maker permits rebates down to -5bps)."""

    maker: float = 0.0
    taker: float = 0.0
    include_spread: bool = False
    stop_slip_offset: float = 0.0
    max_spread_bps: float | None = None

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
        if self.max_spread_bps is not None:
            object.__setattr__(
                self,
                "max_spread_bps",
                _validate_fee_float(self.max_spread_bps, "max_spread_bps", 0.0),
            )


class FeeTierMode(StrEnum):
    """Execution cost regime for :class:`TieredFeeModel`."""

    TIERED = "tiered"
    EMPIRICAL_SPREAD = "empirical_spread"
    FLAT = "flat"


def _validate_fee_tier_mode(value: object) -> FeeTierMode:
    if isinstance(value, FeeTierMode):
        return value
    if isinstance(value, str):
        try:
            return FeeTierMode(value)
        except ValueError:
            pass
    allowed = [m.value for m in FeeTierMode]
    raise InvalidExprError(f"TieredFeeConfig.mode must be one of {allowed}, got {value!r}.")


def _validate_majors(value: object) -> frozenset[str]:
    if isinstance(value, str | bytes) or not isinstance(value, frozenset | set | tuple | list):
        raise InvalidExprError(
            "TieredFeeConfig.majors must be a collection of non-empty symbol strings, "
            f"got {value!r}."
        )
    norm_majors: set[str] = set()
    for sym in value:
        if not isinstance(sym, str) or not sym.strip():
            raise InvalidExprError(
                f"TieredFeeConfig.majors entries must be non-empty strings, got {sym!r}."
            )
        norm_majors.add(sym.strip())
    return frozenset(norm_majors)


@dataclass(frozen=True, slots=True)
class TieredFeeConfig:
    """Immutable configuration for :class:`TieredFeeModel`."""

    mode: FeeTierMode = FeeTierMode.TIERED
    majors: frozenset[str] = _DEFAULT_TIERED_MAJORS
    major_rate: float = 0.0005
    top_n: int = 15
    top_n_rate: float = 0.0007
    other_rate: float = 0.0010
    flat_rate: float = 0.00045
    taker_rate: float = 0.00045
    max_spread_bps: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _validate_fee_tier_mode(self.mode))
        object.__setattr__(self, "majors", _validate_majors(self.majors))
        if isinstance(self.top_n, bool) or not isinstance(self.top_n, int) or self.top_n < 0:
            raise InvalidExprError(
                f"TieredFeeConfig.top_n must be an integer >= 0, got {self.top_n!r}."
            )
        for field_name in ("major_rate", "top_n_rate", "other_rate", "flat_rate", "taker_rate"):
            object.__setattr__(
                self,
                field_name,
                _validate_bounded_float(
                    getattr(self, field_name), "TieredFeeConfig", field_name, 0.0, 1.0
                ),
            )
        object.__setattr__(
            self,
            "max_spread_bps",
            _validate_bounded_float(self.max_spread_bps, "TieredFeeConfig", "max_spread_bps", 0.0),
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

PRESET_VENUES: Final[frozendict[str, VenueSpec]] = frozendict(
    {
        "BINANCE_PERP": _BINANCE_PERP_SPEC,
        "BINANCE_SPOT": _BINANCE_SPOT_SPEC,
        "BINANCE": _BINANCE_SPOT_SPEC,
        "BYBIT_PERP": replace(
            _BINANCE_PERP_SPEC, name="BYBIT", fees=Fees(maker=0.0002, taker=0.00055)
        ),
        "EQUITY": _EQUITY_SPEC,
        "NASDAQ": replace(_EQUITY_SPEC, name="NASDAQ"),
        "NYSE": replace(_EQUITY_SPEC, name="NYSE"),
        "HYPERLIQUID_PERP": _HL_PERP_SPEC,
        "HYPERLIQUID": _HL_PERP_SPEC,
        "HYPERLIQUID_HIP3": replace(_HL_PERP_SPEC, fees=Fees(maker=-0.00001, taker=0.00009)),
    }
)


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
            margin_init=Decimal(str(venue_spec.margin_init)),
            margin_maint=Decimal(str(venue_spec.margin_maint)),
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

    common_kwargs: dict[str, Any] = {
        "instrument_id": instrument_id,
        "raw_symbol": raw_sym,
        "base_currency": base_ccy,
        "quote_currency": quote_ccy,
        "price_precision": prec,
        "size_precision": 6,
        "price_increment": price_inc,
        "size_increment": size_inc,
        "ts_event": 0,
        "ts_init": 0,
        "min_quantity": size_inc,
        "min_notional": min_notional,
    }
    if venue_spec.asset_class is AssetClass.CRYPTO_PERP:
        return CryptoPerpetual(
            **common_kwargs,
            settlement_currency=quote_ccy,
            is_inverse=False,
            margin_init=Decimal(str(venue_spec.margin_init)),
            margin_maint=Decimal(str(venue_spec.margin_maint)),
        )
    return CurrencyPair(**common_kwargs)


def _extract_fill_context(
    fill_quantity: Any,
    fill_px: Any,
    instrument: Any,
) -> tuple[float, float, float, Currency]:
    qty_f = (
        float(fill_quantity.as_double())
        if hasattr(fill_quantity, "as_double")
        else float(fill_quantity)
    )
    px_f = float(fill_px.as_double()) if hasattr(fill_px, "as_double") else float(fill_px)
    mult = (
        float(instrument.multiplier.as_double())
        if getattr(instrument, "multiplier", None) is not None
        else 1.0
    )
    raw_ccy = getattr(instrument, "quote_currency", None) or getattr(instrument, "currency", None)
    q_ccy: Currency = raw_ccy if isinstance(raw_ccy, Currency) else Currency.from_str("USD")
    return qty_f, px_f, mult, q_ccy


def _canonical_fee_coin(symbol: str) -> str:
    s = symbol.strip()
    if "." in s:
        s = s.split(".", 1)[0]
    upper_s = s.upper()
    for suffix in _PERP_SUFFIXES:
        if upper_s.endswith(suffix) and len(s) > len(suffix):
            return s[: -len(suffix)]
    return s


def _coerce_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    fval = float(raw)
    return fval if math.isfinite(fval) else None


def _coerce_nonneg_float(raw: Any) -> float | None:
    fval = _coerce_finite_float(raw)
    return fval if fval is not None and fval >= 0.0 else None


def _normalize_fee_schedule(
    schedule_by_sym: FeeScheduleMap | None,
    *,
    param_name: str,
    allow_bool_values: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if schedule_by_sym is None:
        return {}
    if not isinstance(schedule_by_sym, Mapping):
        raise InvalidExprError(
            f"TieredFeeModel.{param_name} must be a mapping, "
            f"got {type(schedule_by_sym).__name__!r}."
        )
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sym, pair in schedule_by_sym.items():
        if not isinstance(sym, str) or not sym.strip():
            raise InvalidExprError(
                f"TieredFeeModel.{param_name} keys must be non-empty strings, got {sym!r}."
            )
        if not isinstance(pair, tuple | list) or len(pair) != 2:
            raise InvalidExprError(
                f"TieredFeeModel.{param_name}[{sym!r}] must be a (timestamps, values) pair."
            )
        raw_ts, raw_vals = pair
        ts_raw_arr = np.asarray(raw_ts)
        if ts_raw_arr.ndim != 1:
            raise InvalidExprError(
                f"TieredFeeModel.{param_name}[{sym!r}] timestamps must be 1D, "
                f"got shape {ts_raw_arr.shape}."
            )
        if ts_raw_arr.size > 0 and (
            ts_raw_arr.dtype == np.bool_ or not np.issubdtype(ts_raw_arr.dtype, np.integer)
        ):
            raise InvalidExprError(
                f"TieredFeeModel.{param_name}[{sym!r}] timestamps must be integer nanoseconds, "
                f"got dtype {ts_raw_arr.dtype}."
            )
        ts_arr = np.ascontiguousarray(ts_raw_arr, dtype=np.int64)

        val_raw_arr = np.asarray(raw_vals)
        if val_raw_arr.ndim != 1 or val_raw_arr.shape[0] != ts_arr.shape[0]:
            raise InvalidExprError(
                f"TieredFeeModel.{param_name}[{sym!r}] values must be 1D with length "
                f"{ts_arr.shape[0]}, got shape {val_raw_arr.shape}."
            )
        if val_raw_arr.dtype == np.bool_:
            if not allow_bool_values:
                raise InvalidExprError(
                    f"TieredFeeModel.{param_name}[{sym!r}] expects numeric values, not bool."
                )
            val_arr = np.ascontiguousarray(val_raw_arr, dtype=np.bool_)
        else:
            try:
                val_arr = np.ascontiguousarray(val_raw_arr, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise InvalidExprError(
                    f"TieredFeeModel.{param_name}[{sym!r}] values must be numeric."
                ) from exc

        if ts_arr.size > 1 and bool(np.any(ts_arr[1:] < ts_arr[:-1])):
            order = np.argsort(ts_arr, kind="mergesort")
            ts_arr = np.ascontiguousarray(ts_arr[order], dtype=np.int64)
            val_arr = np.ascontiguousarray(val_arr[order])
        out[sym.strip()] = (ts_arr, val_arr)
    return out


def _lookup_schedule_value(
    schedule: Mapping[str, tuple[np.ndarray, np.ndarray]],
    raw_sym: str,
    coin: str,
    ts_ns: int,
) -> bool | float | None:
    if not schedule:
        return None
    entry = schedule.get(coin)
    if entry is None and raw_sym != coin:
        entry = schedule.get(raw_sym)
    if entry is None and (upper := coin.upper()) != coin:
        entry = schedule.get(upper)
    if entry is None:
        return None
    ts_arr, val_arr = entry
    if ts_arr.size == 0:
        return None
    idx = int(np.searchsorted(ts_arr, ts_ns, side="right")) - 1
    if idx < 0:
        return None
    if val_arr.dtype == np.bool_:
        return bool(val_arr[idx])
    val = float(val_arr[idx])
    return val if math.isfinite(val) else None


def _reconstruct_tiered_fee_model(
    config: TieredFeeConfig,
    rate_provider: FeeRateProvider | None,
    spread_provider: FeeSpreadProvider | None,
    schedule_by_sym: dict[str, tuple[np.ndarray, np.ndarray]],
    tier_schedule_by_sym: dict[str, tuple[np.ndarray, np.ndarray]],
) -> TieredFeeModel:
    return TieredFeeModel(
        config,
        rate_provider=rate_provider,
        spread_provider=spread_provider,
        schedule_by_sym=schedule_by_sym or None,
        tier_schedule_by_sym=tier_schedule_by_sym or None,
    )


class TieredFeeModel(FeeModel):
    """Strictly causal dynamic/tiered execution fee model for NautilusTrader.

    Supports three regimes configured via :class:`TieredFeeConfig`:
    - ``"flat"``: constant ``config.flat_rate`` for every symbol.
    - ``"tiered"``: majors receive ``config.major_rate``; non-majors consult causal
      ``rate_provider(coin, ts_ns)`` and/or causal ``schedule_by_sym``
      (``np.searchsorted(..., side="right") - 1``) for rolling volume-ranked
      ``top_n_rate``, falling back to ``config.other_rate``.
    - ``"empirical_spread"``: causal
      ``taker_rate + 0.5 * clip(spread_bps, 0.0, max_spread_bps) * 1e-4`` via
      ``spread_provider`` / ``schedule_by_sym`` (or direct ``rate_provider``), falling
      back causally to tiered rates whenever spread data is unavailable.
    """

    def __init__(
        self,
        config: TieredFeeConfig | None = None,
        *,
        rate_provider: FeeRateProvider | None = None,
        spread_provider: FeeSpreadProvider | None = None,
        schedule_by_sym: FeeScheduleMap | None = None,
        tier_schedule_by_sym: FeeScheduleMap | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else TieredFeeConfig()
        if not isinstance(cfg, TieredFeeConfig):
            raise InvalidExprError(
                f"TieredFeeModel.config must be a TieredFeeConfig, got {type(cfg).__name__!r}."
            )
        if rate_provider is not None and not callable(rate_provider):
            raise InvalidExprError(
                f"TieredFeeModel.rate_provider must be callable or None, got {rate_provider!r}."
            )
        if spread_provider is not None and not callable(spread_provider):
            raise InvalidExprError(
                f"TieredFeeModel.spread_provider must be callable or None, got {spread_provider!r}."
            )
        self._config = cfg
        self._majors_upper: frozenset[str] = frozenset(m.upper() for m in cfg.majors)
        self._rate_provider = rate_provider
        self._spread_provider = spread_provider
        self._schedule_by_sym = _normalize_fee_schedule(
            schedule_by_sym,
            param_name="schedule_by_sym",
            allow_bool_values=(cfg.mode is not FeeTierMode.EMPIRICAL_SPREAD),
        )
        self._tier_schedule_by_sym = _normalize_fee_schedule(
            tier_schedule_by_sym,
            param_name="tier_schedule_by_sym",
            allow_bool_values=True,
        )

    @property
    def config(self) -> TieredFeeConfig:
        """Return the immutable :class:`TieredFeeConfig` backing this model."""
        return self._config

    @classmethod
    def flat(cls, rate: float = 0.00045) -> TieredFeeModel:
        """Build a flat-rate :class:`TieredFeeModel` applying ``rate`` to every symbol."""
        return cls(TieredFeeConfig(mode=FeeTierMode.FLAT, flat_rate=rate))

    @classmethod
    def tiered(
        cls,
        *,
        majors: frozenset[str] = _DEFAULT_TIERED_MAJORS,
        major_rate: float = 0.0005,
        top_n: int = 15,
        top_n_rate: float = 0.0007,
        other_rate: float = 0.0010,
        rate_provider: FeeRateProvider | None = None,
        schedule_by_sym: FeeScheduleMap | None = None,
    ) -> TieredFeeModel:
        """Build a liquidity-tiered :class:`TieredFeeModel` (majors / top-N / other)."""
        return cls(
            TieredFeeConfig(
                mode=FeeTierMode.TIERED,
                majors=majors,
                major_rate=major_rate,
                top_n=top_n,
                top_n_rate=top_n_rate,
                other_rate=other_rate,
            ),
            rate_provider=rate_provider,
            schedule_by_sym=schedule_by_sym,
        )

    @classmethod
    def empirical_spread(
        cls,
        *,
        taker_rate: float = 0.00045,
        max_spread_bps: float = 100.0,
        majors: frozenset[str] = _DEFAULT_TIERED_MAJORS,
        major_rate: float = 0.0005,
        top_n: int = 15,
        top_n_rate: float = 0.0007,
        other_rate: float = 0.0010,
        spread_provider: FeeSpreadProvider | None = None,
        rate_provider: FeeRateProvider | None = None,
        schedule_by_sym: FeeScheduleMap | None = None,
        tier_schedule_by_sym: FeeScheduleMap | None = None,
    ) -> TieredFeeModel:
        """Build an empirical half-spread + taker :class:`TieredFeeModel` with tiered fallback."""
        return cls(
            TieredFeeConfig(
                mode=FeeTierMode.EMPIRICAL_SPREAD,
                majors=majors,
                major_rate=major_rate,
                top_n=top_n,
                top_n_rate=top_n_rate,
                other_rate=other_rate,
                taker_rate=taker_rate,
                max_spread_bps=max_spread_bps,
            ),
            spread_provider=spread_provider,
            rate_provider=rate_provider,
            schedule_by_sym=schedule_by_sym,
            tier_schedule_by_sym=tier_schedule_by_sym,
        )

    def _empirical_rate_from_spread_bps(self, spread_bps: float) -> float:
        clipped = min(max(spread_bps, 0.0), self._config.max_spread_bps)
        return self._config.taker_rate + 0.5 * clipped * 1e-4

    def _tiered_rate(
        self,
        raw_sym: str,
        coin: str,
        ts_ns: int,
        *,
        schedule: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> float:
        cfg = self._config
        if coin in cfg.majors or coin.upper() in self._majors_upper:
            return cfg.major_rate
        if self._rate_provider is not None:
            provided = _coerce_nonneg_float(self._rate_provider(coin, ts_ns))
            if provided is not None:
                return provided
        val = _lookup_schedule_value(schedule, raw_sym, coin, ts_ns)
        if isinstance(val, bool):
            return cfg.top_n_rate if val else cfg.other_rate
        if val is not None and val >= 0.0:
            return val
        return cfg.other_rate

    def rate_for(self, symbol: str | InstrumentId, ts_ns: int = 0) -> float:
        """Return strictly causal all-in fee rate (decimal ratio) for ``symbol`` at ``ts_ns``."""
        cfg = self._config
        if cfg.mode is FeeTierMode.FLAT:
            return cfg.flat_rate

        raw_sym = str(symbol).strip()
        coin = _canonical_fee_coin(raw_sym)
        ts = int(ts_ns)

        match cfg.mode:
            case FeeTierMode.TIERED:
                return self._tiered_rate(raw_sym, coin, ts, schedule=self._schedule_by_sym)
            case FeeTierMode.EMPIRICAL_SPREAD:
                if self._spread_provider is not None:
                    sp = _coerce_finite_float(self._spread_provider(coin, ts))
                    if sp is not None:
                        return self._empirical_rate_from_spread_bps(sp)
                sp_val = _lookup_schedule_value(self._schedule_by_sym, raw_sym, coin, ts)
                if isinstance(sp_val, float):
                    return self._empirical_rate_from_spread_bps(sp_val)
                if (
                    self._spread_provider is None
                    and not self._schedule_by_sym
                    and self._rate_provider is not None
                ):
                    direct = _coerce_nonneg_float(self._rate_provider(coin, ts))
                    if direct is not None:
                        return direct
                return self._tiered_rate(raw_sym, coin, ts, schedule=self._tier_schedule_by_sym)
            case _:
                assert_never(cfg.mode)

    def get_commission(
        self,
        _order: Any,
        _fill_quantity: Any,
        _fill_px: Any,
        _instrument: Any,
    ) -> Money:
        qty_f, px_f, mult, q_ccy = _extract_fill_context(_fill_quantity, _fill_px, _instrument)
        ts_ns = int(getattr(_order, "ts_last", 0) or getattr(_order, "ts_init", 0) or 0)
        rate = self.rate_for(str(_instrument.id), ts_ns=ts_ns)
        return Money(qty_f * px_f * mult * rate, q_ccy)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_tiered_fee_model,
            (
                self._config,
                self._rate_provider,
                self._spread_provider,
                self._schedule_by_sym,
                self._tier_schedule_by_sym,
            ),
        )

    def __repr__(self) -> str:
        return f"TieredFeeModel(config={self._config!r})"


def _reconstruct_spread_slip_fee_model(
    maker: float,
    taker: float,
    include_spread: bool,
    stop_slip_offset: float,
    spread_series_by_inst: dict[str, tuple[np.ndarray, np.ndarray]],
    quote_tick_insts: frozenset[str],
    max_spread_bps: float | None,
) -> _SpreadSlipFeeModel:
    return _SpreadSlipFeeModel(
        maker=maker,
        taker=taker,
        include_spread=include_spread,
        stop_slip_offset=stop_slip_offset,
        spread_series_by_inst=spread_series_by_inst,
        quote_tick_insts=quote_tick_insts,
        max_spread_bps=max_spread_bps,
    )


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
        max_spread_bps: float | None = None,
    ) -> None:
        super().__init__()
        self._maker = float(maker)
        self._taker = float(taker)
        self._include_spread = bool(include_spread)
        self._stop_slip_offset = float(stop_slip_offset)
        self._spread_series = dict(spread_series_by_inst)
        self._quote_tick_insts = quote_tick_insts
        self._max_spread_bps = (
            _validate_fee_float(max_spread_bps, "max_spread_bps", 0.0)
            if max_spread_bps is not None
            else None
        )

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
        qty_f, px_f, mult, q_ccy = _extract_fill_context(_fill_quantity, _fill_px, _instrument)
        is_maker = getattr(_order, "liquidity_side", None) == LiquiditySide.MAKER
        rate = self._maker if is_maker else self._taker
        comm = qty_f * px_f * mult * rate

        iid_str = str(_instrument.id)
        if self._include_spread and not is_maker and iid_str not in self._quote_tick_insts:
            ts_ns = int(getattr(_order, "ts_last", 0) or getattr(_order, "ts_init", 0) or 0)
            sp = self._lookup_spread(iid_str, ts_ns)
            if sp > 0.0:
                if self._max_spread_bps is not None and px_f > 0.0:
                    sp = min(sp, px_f * self._max_spread_bps * 1e-4)
                comm += 0.5 * sp * qty_f * mult

        if self._stop_slip_offset > 0.0 and getattr(_order, "order_type", None) in (
            OrderType.STOP_MARKET,
            OrderType.TRAILING_STOP_MARKET,
        ):
            comm += self._stop_slip_offset * qty_f * mult

        return Money(comm, q_ccy)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _reconstruct_spread_slip_fee_model,
            (
                self._maker,
                self._taker,
                self._include_spread,
                self._stop_slip_offset,
                self._spread_series,
                self._quote_tick_insts,
                self._max_spread_bps,
            ),
        )


__all__ = [
    "PRESET_VENUES",
    "_BAR_AGG_TO_UNIT",
    "_UNIT_TO_BAR_AGG",
    "AssetClass",
    "FeeRateProvider",
    "FeeScheduleMap",
    "FeeSpreadProvider",
    "FeeTierMode",
    "Fees",
    "NautilusInstrument",
    "TieredFeeConfig",
    "TieredFeeModel",
    "VenueSpec",
    "_SpreadSlipFeeModel",
    "_reconstruct_spread_slip_fee_model",
    "_reconstruct_tiered_fee_model",
    "_reconstruct_venue_spec",
    "build_synthetic_instrument",
    "make_bar_type",
    "resolve_venue_spec",
]
