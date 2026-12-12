"""Binance Vision historical data adapter and NautilusTrader Binance config helpers."""

import asyncio
import logging
import time
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple
lazy from collections.abc import Callable, Mapping, Sequence
lazy from datetime import date, datetime

from nautilus_trader.adapters.binance import (
    BINANCE,
    BINANCE_VENUE,
    BinanceDataClientConfig,
    BinanceDataClientFactory,
    BinanceEnvironment,
    BinanceExecutionClientConfig,
    BinanceExecutionClientFactory,
    BinanceInstrumentProviderConfig,
    BinanceMarginType,
    BinanceProductType,
    BinanceSpotMarketDataMode,
    load_binance_instruments,
)
lazy import httpx
lazy import polars as pl
lazy from nautilus_trader.adapters.sandbox import SandboxExecutionClientConfig
lazy from nautilus_trader.execution import FeeModel
lazy from nautilus_trader.model import AccountId, AccountType

from naughty.adapters._http import (
    PooledHttpClientMixin,
    RetryPolicy,
    atomic_write_json,
    request_with_retry,
)
from naughty.adapters.base import (
    _MONDAY_EPOCH_OFFSET_NS,
    AdapterError,
    AdapterRequestError,
    BaseAdapter,
    is_tradfi_reference_symbol,
    require_finite_float,
    timeframe_to_ns,
)
from naughty.expr import bps
from naughty.runner.venues import PRESET_VENUES, Fees, VenueSpec
from naughty.streams import AdapterCapabilities, AdapterDataBundle
lazy from naughty.adapters.binance.cache import (
    discover_cached_kline_symbols,
    filter_archive_keys,
    get_cache_lock,
    is_cache_hit,
    read_meta,
    sync_archive_cache,
    ts_window_expr,
    validate_binance_symbol_token,
)
lazy from naughty.adapters.binance.parsers import (
    _FIVE_MIN_NS,
    _FUNDING_SCHEMA,
    _KLINE_SCHEMA,
    _ONE_MIN_NS,
    _parse_s3_common_prefixes_page,
    align_binance_funding,
    archive_date_span,
    parse_binance_funding_csv,
    parse_binance_klines_csv,
    parse_bound_utc_ns,
    parse_s3_listing_xml,
    resample_binance_bars,
)
lazy from naughty.adapters.live_venue import (
    build_sandbox_exec_config as _build_sandbox_exec_config,
)
lazy from naughty.strategy import StrategyPlan

logger = logging.getLogger("naughty.adapters.binance")

BINANCE_VISION_BASE_URL: Final[str] = "https://data.binance.vision"
BINANCE_VISION_LISTING_URL: Final[str] = (
    "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
)
BINANCE_VISION_TIMEFRAMES: Final[frozenset[str]] = frozenset(
    {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d"}
)
BINANCE_KLINE_STREAMS: Final[frozenset[str]] = frozenset({"quote_vol"})
BINANCE_PERP_STREAMS: Final[frozenset[str]] = frozenset({"funding", "funding_settlement"})
CATALOG_SYMBOLS_FILE: Final[str] = "catalog_symbols.json"
CATALOG_SYMBOLS_TTL_SECS: Final[float] = 86_400.0


class BinanceMarket(StrEnum):
    """Binance market segment supported by ``data.binance.vision`` and Nautilus."""

    USDM = "usdm"
    COINM = "coinm"
    SPOT = "spot"


type BinanceMarketLiteral = BinanceMarket | Literal["usdm", "coinm", "spot"]
type BinanceEnvironmentLiteral = Literal["live", "mainnet", "testnet", "demo"]
type BinanceSpotMarketDataModeLiteral = Literal["json", "sbe"]

_MARKET_PRODUCT_TYPES: Final[frozendict[BinanceMarket, BinanceProductType]] = frozendict(
    {
        BinanceMarket.USDM: BinanceProductType.USD_M,
        BinanceMarket.COINM: BinanceProductType.COIN_M,
        BinanceMarket.SPOT: BinanceProductType.SPOT,
    }
)
_MARKET_PREFIX_ROOTS: Final[frozendict[BinanceMarket, str]] = frozendict(
    {
        BinanceMarket.USDM: "data/futures/um",
        BinanceMarket.COINM: "data/futures/cm",
        BinanceMarket.SPOT: "data/spot",
    }
)
_BINANCE_ENVIRONMENTS: Final[frozendict[str, BinanceEnvironment]] = frozendict(
    {
        "live": BinanceEnvironment.LIVE,
        "mainnet": BinanceEnvironment.LIVE,
        "testnet": BinanceEnvironment.TESTNET,
        "demo": BinanceEnvironment.DEMO,
    }
)
_BINANCE_SPOT_MARKET_DATA_MODES: Final[frozendict[str, BinanceSpotMarketDataMode]] = frozendict(
    {
        "json": BinanceSpotMarketDataMode.Json,
        "sbe": BinanceSpotMarketDataMode.Sbe,
    }
)

BINANCE_FEE_PRESETS: Final[frozendict[str, Fees]] = frozendict(
    {
        "default": Fees(maker=bps(2.0), taker=bps(4.0)),
        "usdm": Fees(maker=bps(2.0), taker=bps(4.0)),
        "coinm": Fees(maker=bps(2.0), taker=bps(4.0)),
        "spot": Fees(maker=bps(10.0), taker=bps(10.0)),
        "tradfi_perp": Fees(maker=0.0, taker=bps(4.0)),
    }
)


def build_binance_fee_presets() -> dict[str, Fees]:
    """Return a mutable copy of standard Binance fee presets (including ``tradfi_perp``)."""
    return dict(BINANCE_FEE_PRESETS)


def _normalize_binance_market(market: BinanceMarketLiteral) -> BinanceMarket:
    if isinstance(market, BinanceMarket):
        return market
    try:
        return BinanceMarket(str(market).strip().lower())
    except ValueError:
        raise ValueError(f"market must be 'usdm', 'coinm', or 'spot', got {market!r}") from None


def _normalize_binance_environment(
    environment: BinanceEnvironment | BinanceEnvironmentLiteral,
) -> BinanceEnvironment:
    if isinstance(environment, BinanceEnvironment):
        return environment
    if (env := _BINANCE_ENVIRONMENTS.get(str(environment).strip().lower())) is not None:
        return env
    raise ValueError(
        f"environment must be 'live', 'mainnet', 'testnet', or 'demo', got {environment!r}"
    )


def _normalize_binance_spot_market_data_mode(
    mode: BinanceSpotMarketDataMode | BinanceSpotMarketDataModeLiteral | None,
) -> BinanceSpotMarketDataMode | None:
    if mode is None or isinstance(mode, BinanceSpotMarketDataMode):
        return mode
    if (resolved := _BINANCE_SPOT_MARKET_DATA_MODES.get(str(mode).strip().lower())) is not None:
        return resolved
    raise ValueError(f"spot_market_data_mode must be 'json', 'sbe', or None, got {mode!r}")


def canonical_binance_symbol(symbol: str) -> str:
    """Return the raw uppercase Binance symbol identifier (e.g. ``'XAUUSDT'``, ``'BTCUSDT'``)."""
    return symbol.strip().upper().removesuffix(".BINANCE").removesuffix("-PERP")


def resolve_binance_instrument_id(
    symbol: str,
    *,
    market: BinanceMarketLiteral = BinanceMarket.USDM,
) -> str:
    """Map a canonical symbol to its Nautilus ``InstrumentId`` string on ``BINANCE``."""
    mkt = _normalize_binance_market(market)
    s = symbol.strip().upper()
    if s.endswith(".BINANCE"):
        return s
    suffix = "" if (mkt is not BinanceMarket.USDM or s.endswith("-PERP")) else "-PERP"
    return f"{s}{suffix}.BINANCE"


class BinanceClientConfigs(NamedTuple):
    """Pair of upstream NautilusTrader Binance data & execution client configs."""

    data: BinanceDataClientConfig
    execution: BinanceExecutionClientConfig


def build_nautilus_binance_configs(
    *,
    market: BinanceMarketLiteral = BinanceMarket.USDM,
    environment: BinanceEnvironment | BinanceEnvironmentLiteral = "live",
    account_id: AccountId | str = "BINANCE-001",
    api_key: str | None = None,
    api_secret: str | None = None,
    us: bool = False,
    spot_market_data_mode: BinanceSpotMarketDataMode
    | BinanceSpotMarketDataModeLiteral
    | None = None,
    base_url_http: str | None = None,
    base_url_ws: str | None = None,
    base_url_ws_trading: str | None = None,
    use_ws_trading: bool = True,
    default_taker_fee: float | None = None,
    instrument_provider: BinanceInstrumentProviderConfig | None = None,
    max_retries: int | None = None,
    use_usdm_raw_trades: bool = False,
    futures_leverages: Mapping[str, int] | None = None,
    futures_margin_types: Mapping[str, BinanceMarginType] | None = None,
) -> BinanceClientConfigs:
    """Build upstream NautilusTrader Binance data and execution client configs."""
    product_type = _MARKET_PRODUCT_TYPES[_normalize_binance_market(market)]
    nt_env = _normalize_binance_environment(environment)
    resolved_acct = account_id if isinstance(account_id, AccountId) else AccountId(str(account_id))
    norm_spot_mode = _normalize_binance_spot_market_data_mode(spot_market_data_mode)
    resolved_spot_mode = (
        BinanceSpotMarketDataMode.Json
        if (norm_spot_mode is None and us and product_type == BinanceProductType.SPOT)
        else norm_spot_mode
    )
    return BinanceClientConfigs(
        data=BinanceDataClientConfig(
            product_type=product_type,
            environment=nt_env,
            base_url_http=base_url_http,
            base_url_ws=base_url_ws,
            api_key=api_key,
            api_secret=api_secret,
            spot_market_data_mode=resolved_spot_mode,
            instrument_provider=instrument_provider,
            us=bool(us),
            max_retries=max_retries,
            use_usdm_raw_trades=bool(use_usdm_raw_trades),
        ),
        execution=BinanceExecutionClientConfig(
            account_id=resolved_acct,
            product_type=product_type,
            environment=nt_env,
            base_url_http=base_url_http,
            base_url_ws=base_url_ws,
            base_url_ws_trading=base_url_ws_trading,
            use_ws_trading=bool(use_ws_trading),
            instrument_provider=instrument_provider,
            default_taker_fee=default_taker_fee,
            us=bool(us),
            api_key=api_key,
            api_secret=api_secret,
            futures_leverages=futures_leverages,
            futures_margin_types=futures_margin_types,
            max_retries=max_retries,
        ),
    )


def _compute_kline_scan_bounds(
    *,
    start_ns: int | None,
    end_ns: int | None,
    source_tf: str,
    target_tf: str,
    include_funding: bool,
) -> tuple[int | None, int | None]:
    """Compute causal Parquet scan bounds including bucket/funding lookback margin."""
    src_ns, tgt_ns = timeframe_to_ns(source_tf), timeframe_to_ns(target_tf)
    resampling = source_tf != target_tf
    scan_start: int | None = None
    if start_ns is not None:
        if resampling:
            origin_ns = _MONDAY_EPOCH_OFFSET_NS if target_tf.endswith("w") else 0
            scan_start = ((start_ns - origin_ns - 1) // tgt_ns) * tgt_ns + origin_ns - src_ns
        else:
            scan_start = start_ns - max(src_ns, _FIVE_MIN_NS) if include_funding else start_ns
    scan_end = (end_ns + tgt_ns) if (end_ns is not None and resampling) else end_ns
    return scan_start, scan_end


_DYNAMIC_UNIVERSE_SPEC_ATTRS: Final[tuple[str, ...]] = (
    "where",
    "by",
    "top",
    "bottom",
    "min_age",
)


def _plan_uses_dynamic_universe(plan: StrategyPlan | object | None) -> bool:
    """Return ``True`` when ``plan`` evaluates a multi-asset or cross-sectional universe."""
    if plan is None:
        return False
    if getattr(plan, "universe_where_slot", None) is not None or bool(
        getattr(plan, "uses_portfolio_model", False)
    ):
        return True
    uni_spec = getattr(plan, "universe_spec", None)
    if uni_spec is not None and any(
        getattr(uni_spec, attr, None) is not None for attr in _DYNAMIC_UNIVERSE_SPEC_ATTRS
    ):
        return True
    return any(bool(getattr(s, "is_cs", False)) for s in (getattr(plan, "slots", None) or ()))


def _plan_excluded_binance_symbols(plan: StrategyPlan | object | None) -> frozenset[str]:
    uni_spec = getattr(plan, "universe_spec", None)
    raw_excl = getattr(uni_spec, "exclude", None) or ()
    return frozenset(
        tok
        for item in raw_excl
        if isinstance(item, str) and (stripped := item.strip())
        for tok in (stripped, canonical_binance_symbol(stripped))
    )


class Binance(PooledHttpClientMixin, BaseAdapter):
    """Pluggable Binance data & venue adapter backed by free ``data.binance.vision`` archives.

    Downloads monthly (and optional daily) kline and perpetual ``fundingRate`` zip archives,
    aligns timestamps causally to UTC bar-close nanoseconds, caches Parquet locally, and
    provides Nautilus venue/fee presets and client config builders.
    """

    def __init__(
        self,
        *,
        market: BinanceMarketLiteral = "usdm",
        cache_dir: str | Path | None = None,
        fees: Fees | None = None,
        include_funding: bool = True,
        include_daily: bool = False,
        base_url: str = BINANCE_VISION_BASE_URL,
        listing_url: str = BINANCE_VISION_LISTING_URL,
        timeout_s: float = 60.0,
        fee_preset: str | None = None,
        symbols: Sequence[str] | None = None,
        transport: httpx.BaseTransport | None = None,
        retries: int = 3,
        sleeper: Callable[[float], None] | None = None,
        environment: BinanceEnvironment | BinanceEnvironmentLiteral = "live",
        us: bool = False,
        account_id: AccountId | str = "BINANCE-001",
    ) -> None:
        self.market: BinanceMarket = _normalize_binance_market(market)
        self._name = f"binance_{self.market.value}"
        self._environment: BinanceEnvironment = _normalize_binance_environment(environment)
        self._environment_label: str = (
            environment.strip().lower()
            if isinstance(environment, str)
            else str(self._environment).split(".")[-1].lower()
        )
        self._us: bool = bool(us)
        self._account_id: AccountId | str = account_id

        self.timeout_s = require_finite_float(timeout_s, "timeout_s", strict=True)

        if fees is not None and fee_preset is not None:
            raise ValueError("Specify either fees or fee_preset, not both.")

        base_venue = PRESET_VENUES[
            "BINANCE_SPOT" if self.market is BinanceMarket.SPOT else "BINANCE_PERP"
        ]
        if fees is not None:
            if not isinstance(fees, Fees):
                raise TypeError(f"fees must be a Fees instance, got {type(fees).__name__!r}")
            resolved_fees = fees
        elif fee_preset is not None:
            resolved_fees = self.fee_preset(fee_preset)
        else:
            resolved_fees = base_venue.fees

        self._fees = resolved_fees
        self._venue_spec = replace(base_venue, fees=resolved_fees)
        self.include_funding = bool(include_funding) and self.market is not BinanceMarket.SPOT
        self.include_daily = bool(include_daily)
        self.base_url = base_url.rstrip("/")
        self.listing_url = listing_url.rstrip("/")
        self._cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else (Path.home() / ".cache" / "naughty" / "binance" / self.market.value)
        )
        self._symbols: frozenset[str] | None = frozenset(symbols) if symbols is not None else None
        self._retry_policy = RetryPolicy(
            retries=max(1, int(retries)),
            status_backoff_factor=0.25,
            transport_backoff_factor=0.25,
            exponential=True,
            jitter=0.1,
            min_delay=0.05,
            max_delay=10.0,
        )
        self._sleeper = sleeper
        self._init_http_pool(timeout=self.timeout_s, transport=transport)

    def __repr__(self) -> str:
        return (
            f"Binance(market={self.market.value!r}, cache_dir={str(self._cache_dir)!r}, "
            f"include_funding={self.include_funding!r}, include_daily={self.include_daily!r})"
        )

    @classmethod
    def fee_preset(cls, name: str) -> Fees:
        """Look up a named Binance fee preset from ``BINANCE_FEE_PRESETS``."""
        key = name.strip().lower()
        if key not in BINANCE_FEE_PRESETS:
            raise ValueError(
                f"Unknown Binance fee_preset {name!r}; choose from {sorted(BINANCE_FEE_PRESETS)}"
            )
        return BINANCE_FEE_PRESETS[key]

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def venue_spec(self) -> VenueSpec:
        return self._venue_spec

    @property
    def default_fees(self) -> Fees:
        return self._fees

    @property
    def fees(self) -> Fees:
        return self._fees

    @property
    def venue_name(self) -> str:
        return BINANCE

    @property
    def environment_label(self) -> str:
        return self._environment_label

    @property
    def quote_currency(self) -> str:
        return "USDT" if self.market is not BinanceMarket.COINM else "USD"

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=True,
            provides_streams=(
                BINANCE_KLINE_STREAMS | BINANCE_PERP_STREAMS
                if self.include_funding
                else BINANCE_KLINE_STREAMS
            ),
            resolutions=frozenset({"bar", "tick"}),
            supports_execution=True,
            supports_live=True,
            tradeable=True,
            symbols=self._symbols,
            venue_spec=self._venue_spec,
            default_fees=self._fees,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return not is_tradfi_reference_symbol(symbol) and (
            self._symbols is None or symbol in self._symbols
        )

    def canonical_symbol(self, symbol: str) -> str:
        """Normalize ``symbol`` to its canonical Binance symbol (e.g. ``'BTCUSDT'``)."""
        return canonical_binance_symbol(symbol)

    def resolve_instrument_id(self, symbol: str) -> str:
        """Map ``symbol`` to its Nautilus ``InstrumentId`` on ``BINANCE``."""
        return resolve_binance_instrument_id(symbol, market=self.market)

    def build_data_client_factory(self) -> BinanceDataClientFactory:
        """Return the Nautilus v2 ``BinanceDataClientFactory``."""
        return BinanceDataClientFactory()

    def build_exec_client_factory(self) -> BinanceExecutionClientFactory:
        """Return the Nautilus v2 ``BinanceExecutionClientFactory``."""
        return BinanceExecutionClientFactory()

    def build_data_client_config(
        self,
        *,
        environment: BinanceEnvironment | BinanceEnvironmentLiteral | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        us: bool | None = None,
        spot_market_data_mode: BinanceSpotMarketDataMode
        | BinanceSpotMarketDataModeLiteral
        | None = None,
        base_url_http: str | None = None,
        base_url_ws: str | None = None,
        instrument_provider: BinanceInstrumentProviderConfig | None = None,
        max_retries: int | None = None,
        use_usdm_raw_trades: bool = False,
        **ignored: Any,
    ) -> BinanceDataClientConfig:
        """Build Nautilus v2 ``BinanceDataClientConfig`` for live/paper feeds."""
        del ignored
        return self.build_nautilus_configs(
            environment=self._environment if environment is None else environment,
            account_id=self._account_id,
            api_key=api_key,
            api_secret=api_secret,
            us=self._us if us is None else us,
            spot_market_data_mode=spot_market_data_mode,
            base_url_http=base_url_http,
            base_url_ws=base_url_ws,
            instrument_provider=instrument_provider,
            max_retries=max_retries,
            use_usdm_raw_trades=use_usdm_raw_trades,
        ).data

    def build_sandbox_exec_config(
        self,
        *,
        capital: float = 100_000.0,
        fees: Fees | None = None,
        fee_model: FeeModel | None = None,
    ) -> SandboxExecutionClientConfig:
        """Build Nautilus v2 ``SandboxExecutionClientConfig`` for paper trading on BINANCE."""
        return _build_sandbox_exec_config(
            venue=BINANCE_VENUE,
            quote_currency=self.quote_currency,
            default_fees=self._fees,
            capital=capital,
            fees=fees,
            fee_model=fee_model,
            account_type=(
                AccountType.CASH if self.market is BinanceMarket.SPOT else AccountType.MARGIN
            ),
        )

    def build_live_exec_config(
        self,
        *,
        environment: BinanceEnvironment | BinanceEnvironmentLiteral | None = None,
        account_id: AccountId | str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        us: bool | None = None,
        base_url_http: str | None = None,
        base_url_ws: str | None = None,
        base_url_ws_trading: str | None = None,
        use_ws_trading: bool = True,
        default_taker_fee: float | None = None,
        instrument_provider: BinanceInstrumentProviderConfig | None = None,
        max_retries: int | None = None,
        futures_leverages: Mapping[str, int] | None = None,
        futures_margin_types: Mapping[str, BinanceMarginType] | None = None,
        **ignored: Any,
    ) -> BinanceExecutionClientConfig:
        """Build Nautilus v2 ``BinanceExecutionClientConfig`` for live execution on BINANCE."""
        del ignored
        return self.build_nautilus_configs(
            environment=self._environment if environment is None else environment,
            account_id=self._account_id if account_id is None else account_id,
            api_key=api_key,
            api_secret=api_secret,
            us=self._us if us is None else us,
            base_url_http=base_url_http,
            base_url_ws=base_url_ws,
            base_url_ws_trading=base_url_ws_trading,
            use_ws_trading=use_ws_trading,
            default_taker_fee=default_taker_fee,
            instrument_provider=instrument_provider,
            max_retries=max_retries,
            futures_leverages=futures_leverages,
            futures_margin_types=futures_margin_types,
        ).execution

    def discover_live_universe(self, *, exclude: set[str] | None = None) -> tuple[str, ...]:
        """Discover live tradeable Binance symbols via NautilusTrader's instrument loader."""
        excl = {s.upper() for s in (exclude or set())}
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            raise AdapterError(
                "Binance.discover_live_universe() cannot block inside a running event loop; "
                "await load_nautilus_instruments() instead."
            )
        instruments = asyncio.run(
            self.load_nautilus_instruments(environment=self._environment, us=self._us)
        )
        out: list[str] = []
        for inst in instruments:
            inst_id = getattr(inst, "id", None)
            if inst_id is None:
                continue
            raw_sym = str(inst_id).split(".")[0].removesuffix("-PERP")
            if raw_sym.upper() not in excl:
                out.append(raw_sym)
        return tuple(sorted(set(out)))

    def build_nautilus_configs(
        self,
        *,
        environment: BinanceEnvironment | BinanceEnvironmentLiteral = "live",
        account_id: AccountId | str = "BINANCE-001",
        api_key: str | None = None,
        api_secret: str | None = None,
        us: bool = False,
        spot_market_data_mode: BinanceSpotMarketDataMode
        | BinanceSpotMarketDataModeLiteral
        | None = None,
        base_url_http: str | None = None,
        base_url_ws: str | None = None,
        base_url_ws_trading: str | None = None,
        use_ws_trading: bool = True,
        default_taker_fee: float | None = None,
        instrument_provider: BinanceInstrumentProviderConfig | None = None,
        max_retries: int | None = None,
        use_usdm_raw_trades: bool = False,
        futures_leverages: Mapping[str, int] | None = None,
        futures_margin_types: Mapping[str, BinanceMarginType] | None = None,
    ) -> BinanceClientConfigs:
        """Build upstream NautilusTrader Binance data & execution client configs for this market."""
        return build_nautilus_binance_configs(
            market=self.market,
            environment=environment,
            account_id=account_id,
            api_key=api_key,
            api_secret=api_secret,
            us=us,
            spot_market_data_mode=spot_market_data_mode,
            base_url_http=base_url_http,
            base_url_ws=base_url_ws,
            base_url_ws_trading=base_url_ws_trading,
            use_ws_trading=use_ws_trading,
            default_taker_fee=(
                self._fees.taker if default_taker_fee is None else default_taker_fee
            ),
            instrument_provider=instrument_provider,
            max_retries=max_retries,
            use_usdm_raw_trades=use_usdm_raw_trades,
            futures_leverages=futures_leverages,
            futures_margin_types=futures_margin_types,
        )

    async def load_nautilus_instruments(
        self,
        *,
        environment: BinanceEnvironment | BinanceEnvironmentLiteral = "live",
        api_key: str | None = None,
        api_secret: str | None = None,
        us: bool = False,
        spot_market_data_mode: BinanceSpotMarketDataMode
        | BinanceSpotMarketDataModeLiteral
        | None = None,
        load_ids: Sequence[str] | None = None,
        query_commission_rates: bool = False,
    ) -> list[object]:
        """Load authoritative Binance instrument definitions via NautilusTrader v2."""
        resolved_ids = (
            ([load_ids] if isinstance(load_ids, str) else list(load_ids))
            if load_ids is not None
            else None
        )
        provider_cfg = BinanceInstrumentProviderConfig(
            load_all=resolved_ids is None,
            load_ids=resolved_ids,
            query_commission_rates=bool(query_commission_rates),
        )
        cfg = self.build_nautilus_configs(
            environment=environment,
            api_key=api_key,
            api_secret=api_secret,
            us=us,
            spot_market_data_mode=spot_market_data_mode,
            instrument_provider=provider_cfg,
        ).data
        return await load_binance_instruments(cfg)

    def _vision_prefix(self, cadence: str, dataset: str, *parts: str) -> str:
        tail = f"{'/'.join(parts)}/" if parts else ""
        return f"{_MARKET_PREFIX_ROOTS[self.market]}/{cadence}/{dataset}/{tail}"

    def _cache_paths(self, kind: str, stem: str) -> tuple[Path, Path]:
        base = self._cache_dir / kind
        return base / f"{stem}.parquet", base / f"{stem}.meta.json"

    def _http_get(self, url: str, *, params: dict[str, str] | None = None) -> httpx.Response:
        return request_with_retry(
            self._get_http_client(self.timeout_s),
            "GET",
            url,
            policy=self._retry_policy,
            sleeper=self._sleeper,
            service_label="BinanceVision",
            params=params,
        )

    def _paginate_s3_listing(
        self,
        base_params: Mapping[str, str],
        *,
        cursor_param: str,
        parse_page: Callable[[str], tuple[list[str], str | None]],
        allow_not_found: bool = False,
    ) -> list[str]:
        items: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None
        while True:
            params = dict(base_params)
            if cursor is not None:
                params[cursor_param] = cursor
            try:
                resp = self._http_get(self.listing_url, params=params)
            except AdapterRequestError as exc:
                if allow_not_found and exc.status_code == 404:
                    return []
                raise
            page_items, next_cursor = parse_page(resp.text)
            items.update(page_items)
            if next_cursor is None or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return sorted(items)

    def _list_s3_zips(self, prefix: str, *, allow_not_found: bool = False) -> list[str]:
        return self._paginate_s3_listing(
            {"list-type": "2", "prefix": prefix},
            cursor_param="continuation-token",
            parse_page=parse_s3_listing_xml,
            allow_not_found=allow_not_found,
        )

    def _list_s3_common_prefixes(self, prefix: str, *, allow_not_found: bool = False) -> list[str]:
        return self._paginate_s3_listing(
            {"prefix": prefix, "delimiter": "/"},
            cursor_param="marker",
            parse_page=lambda xml: _parse_s3_common_prefixes_page(xml, prefix),
            allow_not_found=allow_not_found,
        )

    def _read_catalog_symbols_cache(
        self, catalog_path: Path, *, allow_expired: bool
    ) -> tuple[str, ...] | None:
        meta = read_meta(catalog_path)
        if not meta:
            return None
        if (cached_mkt := meta.get("market")) is not None and cached_mkt != self.market.value:
            return None
        if not allow_expired:
            if self.include_daily and not bool(meta.get("include_daily", False)):
                return None
            raw_ts = meta.get("updated_at")
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool):
                updated_at = float(raw_ts)
            else:
                try:
                    updated_at = catalog_path.stat().st_mtime
                except OSError:
                    return None
            if (time.time() - updated_at) >= CATALOG_SYMBOLS_TTL_SECS:
                return None
        raw_syms = meta.get("symbols")
        if not isinstance(raw_syms, list):
            return None
        cleaned: set[str] = set()
        for item in raw_syms:
            if not isinstance(item, str) or not item.strip():
                continue
            try:
                sym = validate_binance_symbol_token(canonical_binance_symbol(item))
            except ValueError:
                continue
            if self.can_provide_symbol(sym):
                cleaned.add(sym)
        return tuple(sorted(cleaned)) if cleaned else None

    def discover_symbols(self, *, refresh: bool = False) -> tuple[str, ...]:
        """Discover all historical Binance Vision symbols (including delisted pairs)."""
        if self._symbols is not None:
            return tuple(sorted(self._symbols))

        catalog_path = self._cache_dir / CATALOG_SYMBOLS_FILE
        with get_cache_lock(catalog_path):
            if (
                not refresh
                and (cached := self._read_catalog_symbols_cache(catalog_path, allow_expired=False))
                is not None
            ):
                return cached

            try:
                discovered = set(
                    self._list_s3_common_prefixes(self._vision_prefix("monthly", "klines"))
                )
                if self.include_daily:
                    discovered.update(
                        self._list_s3_common_prefixes(
                            self._vision_prefix("daily", "klines"), allow_not_found=True
                        )
                    )
                sorted_syms = sorted(s for s in discovered if self.can_provide_symbol(s))
                if sorted_syms:
                    atomic_write_json(
                        catalog_path,
                        {
                            "version": 1,
                            "market": self.market.value,
                            "include_daily": self.include_daily,
                            "updated_at": time.time(),
                            "symbols": sorted_syms,
                        },
                    )
                return tuple(sorted_syms)
            except AdapterError as exc:
                logger.warning(
                    "Binance.discover_symbols S3 listing failed (%s); falling back to local cache",
                    exc,
                )
                offline = set(discover_cached_kline_symbols(self._cache_dir))
                if (
                    stale := self._read_catalog_symbols_cache(catalog_path, allow_expired=True)
                ) is not None:
                    offline.update(stale)
                return tuple(sorted(s for s in offline if self.can_provide_symbol(s)))

    def _download_zip_bytes(self, key: str) -> bytes:
        return self._http_get(f"{self.base_url}/{key.lstrip('/')}").content

    def _resolve_kline_target_keys(
        self,
        sym_upper: str,
        tf: str,
        *,
        req_start: date | None,
        req_end: date | None,
        include_daily: bool,
    ) -> list[str]:
        monthly_keys = self._list_s3_zips(
            self._vision_prefix("monthly", "klines", sym_upper, tf), allow_not_found=True
        )
        monthly_months = frozenset(
            (span[0].year, span[0].month)
            for key in monthly_keys
            if (span := archive_date_span(key)) is not None and not span[2]
        )
        target_keys = filter_archive_keys(
            monthly_keys, req_start=req_start, req_end=req_end, buffer_days=1
        )
        if include_daily:
            daily_keys = self._list_s3_zips(
                self._vision_prefix("daily", "klines", sym_upper, tf), allow_not_found=True
            )
            target_keys.extend(
                filter_archive_keys(
                    daily_keys,
                    req_start=req_start,
                    req_end=req_end,
                    buffer_days=1,
                    exclude_months=monthly_months,
                )
            )
        return target_keys

    def load_bars(
        self,
        symbols: str | Sequence[str],
        *,
        timeframe: str = "1m",
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
        include_funding: bool | None = None,
        include_daily: bool | None = None,
        refresh: bool = False,
    ) -> AdapterDataBundle:
        """Load close-timestamped Binance OHLCV (and optional funding) bars into a bundle."""
        raw_syms = [symbols] if isinstance(symbols, str) else list(symbols)
        sym_list = list(dict.fromkeys(s.strip() for s in raw_syms if s.strip()))
        if not sym_list:
            raise ValueError("symbols must contain at least one symbol.")

        tf = timeframe.strip().lower()
        if timeframe_to_ns(tf) < _ONE_MIN_NS:
            raise ValueError(
                f"Unsupported Binance timeframe {timeframe!r}: minimum supported timeframe is '1m'."
            )

        start_ns, req_start = (
            parse_bound_utc_ns(start, bound="start") if start is not None else (None, None)
        )
        end_ns, req_end = parse_bound_utc_ns(end, bound="end") if end is not None else (None, None)
        if start_ns is not None and end_ns is not None and start_ns > end_ns:
            raise ValueError(f"start ({start!r}) must be <= end ({end!r}).")

        eff_funding = (
            self.include_funding
            if include_funding is None
            else (bool(include_funding) and self.market is not BinanceMarket.SPOT)
        )
        eff_daily = self.include_daily if include_daily is None else bool(include_daily)

        bars: dict[str, dict[str, pl.DataFrame]] = {}
        instruments: dict[str, str] = {}

        for sym in sym_list:
            sym_upper = validate_binance_symbol_token(canonical_binance_symbol(sym))

            preloaded_1m_meta: dict[str, object] | None = None
            source_tf = "1m" if (tf == "1m" or tf not in BINANCE_VISION_TIMEFRAMES) else tf
            if source_tf != "1m" and not refresh:
                pq_1m, meta_1m_path = self._cache_paths("klines", f"{sym_upper}_1m")
                cand_meta = read_meta(meta_1m_path) if pq_1m.is_file() else {}
                if is_cache_hit(
                    pq_1m, cand_meta, req_start=req_start, req_end=req_end, require_daily=eff_daily
                ):
                    source_tf = "1m"
                    preloaded_1m_meta = cand_meta

            scan_start_ns, scan_end_ns = _compute_kline_scan_bounds(
                start_ns=start_ns,
                end_ns=end_ns,
                source_tf=source_tf,
                target_tf=tf,
                include_funding=eff_funding,
            )

            k_pq, k_meta = self._cache_paths("klines", f"{sym_upper}_{source_tf}")
            df = sync_archive_cache(
                pq_path=k_pq,
                meta_path=k_meta,
                schema=_KLINE_SCHEMA,
                meta_fields={
                    "symbol": sym_upper,
                    "market": self.market.value,
                    "timeframe": source_tf,
                },
                req_start=req_start,
                req_end=req_end,
                require_daily=eff_daily,
                refresh=refresh,
                resolve_target_keys=lambda s=sym_upper, t=source_tf: (
                    self._resolve_kline_target_keys(
                        s, t, req_start=req_start, req_end=req_end, include_daily=eff_daily
                    )
                ),
                download_zip=self._download_zip_bytes,
                parse_csv=lambda raw, t=source_tf: parse_binance_klines_csv(raw, timeframe=t),
                slice_start_ns=scan_start_ns,
                slice_end_ns=scan_end_ns,
                preloaded_meta=preloaded_1m_meta if source_tf == "1m" else None,
            )

            if eff_funding and not df.is_empty():
                f_pq, f_meta = self._cache_paths("funding", f"{sym_upper}_funding")
                funding_df = sync_archive_cache(
                    pq_path=f_pq,
                    meta_path=f_meta,
                    schema=_FUNDING_SCHEMA,
                    meta_fields={"symbol": sym_upper, "market": self.market.value},
                    req_start=req_start,
                    req_end=req_end,
                    require_daily=False,
                    refresh=refresh,
                    resolve_target_keys=lambda s=sym_upper: filter_archive_keys(
                        self._list_s3_zips(
                            self._vision_prefix("monthly", "fundingRate", s), allow_not_found=True
                        ),
                        req_start=req_start,
                        req_end=req_end,
                        buffer_days=2,
                    ),
                    download_zip=self._download_zip_bytes,
                    parse_csv=parse_binance_funding_csv,
                    slice_start_ns=None,
                    slice_end_ns=scan_end_ns,
                )
                df = align_binance_funding(df, funding_df, timeframe=source_tf)

            if source_tf != tf and not df.is_empty():
                df = resample_binance_bars(df, source_timeframe=source_tf, target_timeframe=tf)

            if not df.is_empty() and (win_expr := ts_window_expr(start_ns, end_ns)) is not None:
                df = df.filter(win_expr)

            if not df.is_empty():
                bars[sym] = {tf: df}
                instruments[sym] = self.resolve_instrument_id(sym)

        return AdapterDataBundle(
            bars=bars,
            instruments=instruments,
            tradeable_symbols=frozenset(bars),
            reference_symbols=frozenset(),
            venue_spec=self._venue_spec,
            fees=self._fees,
        )

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> AdapterDataBundle | None:
        """Load historical Binance bars/funding for ``nt.run(strat.use(Binance(...)))``."""
        if symbols is not None:
            candidate_syms = [s for s in symbols if self.can_provide_symbol(s)]
        else:
            traded = (
                getattr(plan, "traded_symbols", None)
                or getattr(plan, "tradable_symbols", None)
                or ()
            )
            candidate_syms = [s for s in traded if self.can_provide_symbol(s)] or sorted(
                self._symbols or ()
            )
            if not candidate_syms and _plan_uses_dynamic_universe(plan):
                excluded = _plan_excluded_binance_symbols(plan)
                candidate_syms = [
                    s
                    for s in self.discover_symbols()
                    if self.can_provide_symbol(s)
                    and s not in excluded
                    and canonical_binance_symbol(s) not in excluded
                ]
        if not candidate_syms:
            return None
        bundle = self.load_bars(candidate_syms, timeframe=timeframe, start=start, end=end)
        return bundle if bundle.bars else None


BinanceVision = Binance

__all__ = [
    "BINANCE_FEE_PRESETS",
    "BINANCE_KLINE_STREAMS",
    "BINANCE_PERP_STREAMS",
    "BINANCE_VISION_BASE_URL",
    "BINANCE_VISION_LISTING_URL",
    "BINANCE_VISION_TIMEFRAMES",
    "CATALOG_SYMBOLS_FILE",
    "CATALOG_SYMBOLS_TTL_SECS",
    "Binance",
    "BinanceClientConfigs",
    "BinanceEnvironmentLiteral",
    "BinanceMarket",
    "BinanceMarketLiteral",
    "BinanceSpotMarketDataMode",
    "BinanceSpotMarketDataModeLiteral",
    "BinanceVision",
    "build_binance_fee_presets",
    "build_nautilus_binance_configs",
    "canonical_binance_symbol",
    "resolve_binance_instrument_id",
]
