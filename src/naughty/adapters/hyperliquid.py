"""Pluggable Hyperliquid adapter wrapping Nautilus v2's native Rust Hyperliquid & Sandbox clients.

Supports both standard Hyperliquid perps and HIP-3 perpetuals (e.g. ``xyz:XYZ100``):
- Backtest: supplies ``HYPERLIQUID_HIP3`` / ``HYPERLIQUID_PERP`` venue presets, instrument ID
  mapping (``xyz:XYZ100`` -> ``xyz:XYZ100-USD-PERP.HYPERLIQUID``), and Hyperliquid fee presets
  (including negative maker rebates such as ``conserv_tm``).
- Paper (``nt.paper``): wires Nautilus v2's native Rust ``HyperliquidDataClient`` (mainnet/testnet)
  paired with ``SandboxExecutionClient`` + native Rust WebSocket ``HyperliquidAllDexsAssetCtxs`` /
  ``HyperliquidOpenInterest`` subscriptions for real-time ``oi`` & ``premium``.
- Live (``nt.live``): wires Nautilus v2's native Rust ``HyperliquidDataClient`` +
  ``HyperliquidExecutionClient`` with safe env-based key handling.
"""

import asyncio
import json
import math
import time
from collections.abc import Callable, Collection, Coroutine, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import httpx
from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_VENUE,
    HyperliquidDataClientConfig,
    HyperliquidEnvironment,
    HyperliquidExecutionClientConfig,
    HyperliquidHttpClient,
    HyperliquidProductType,
)
from nautilus_trader.adapters.sandbox import SandboxExecutionClientConfig
from nautilus_trader.execution import FeeModel, MakerTakerFeeModel
from nautilus_trader.model import AccountType, Money, OmsType

from naughty.adapters._http import (
    PooledHttpClientMixin,
    RetryPolicy,
    atomic_write_json,
    request_with_retry,
)
from naughty.adapters.base import BaseAdapter, is_tradfi_reference_symbol, load_env_secret
from naughty.adapters.hyperliquid_ws import (
    HYPERLIQUID_MAINNET_WS_URL,
    HYPERLIQUID_TESTNET_WS_URL,
    HyperliquidLiveTradeBarStream,
    HyperliquidTradeBarAggregator,
    SynthesizedBar,
    is_sub_minute_timeframe,
)
from naughty.expr import bps
from naughty.runner.venues import PRESET_VENUES, Fees, VenueSpec
from naughty.streams import AdapterCapabilities, AdapterDataBundle
lazy from naughty.strategy import StrategyPlan


class HLEnvironment(StrEnum):
    """Hyperliquid deployment environment."""

    MAINNET = "mainnet"
    TESTNET = "testnet"


class HLFeePreset(StrEnum):
    """Standard Hyperliquid HIP-3 / perpetual fee tier presets."""

    RETAIL_TT = "retail_tt"
    MEDIAN_TT = "median_tt"
    CONSERV_TM = "conserv_tm"
    VIP_TT = "vip_tt"


type HLEnvironmentLiteral = HLEnvironment | HyperliquidEnvironment | Literal["mainnet", "testnet"]
type HLFeePresetLiteral = HLFeePreset | Literal["retail_tt", "median_tt", "conserv_tm", "vip_tt"]

HYPERLIQUID_MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
HL_PRIVATE_KEY_ENV_NAMES: tuple[str, ...] = (
    "HL_PRIVATE_KEY",
    "HYPERLIQUID_PRIVATE_KEY",
)

HYPERLIQUID_LIVE_POLL_STREAMS: Final[frozenset[str]] = frozenset(
    {
        "mid_px",
        "impact_bid",
        "impact_ask",
        "impact_spread_bps",
    }
)

HYPERLIQUID_LIVE_STREAMS: frozenset[str] = frozenset(
    {
        "oi",
        "premium",
        "funding",
        "oracle_px",
        "mark_px",
        "spread",
        "buy_vol",
        "sell_vol",
        "quote_vol",
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        *HYPERLIQUID_LIVE_POLL_STREAMS,
    }
)


_ASSET_CTX_FIELDS: tuple[tuple[str, str], ...] = (
    ("openInterest", "oi"),
    ("premium", "premium"),
    ("funding", "funding"),
    ("oraclePx", "oracle_px"),
    ("markPx", "mark_px"),
    ("midPx", "mid_px"),
)

_WS_ALL_DEX_CTX_FIELDS: tuple[tuple[str, str], ...] = (
    ("open_interest", "oi"),
    ("premium", "premium"),
    ("funding_rate", "funding"),
    ("oracle_price", "oracle_px"),
    ("mark_price", "mark_px"),
    ("mid_price", "mid_px"),
    ("mid_px", "mid_px"),
    ("midPx", "mid_px"),
    ("impact_bid_price", "impact_bid"),
    ("impact_ask_price", "impact_ask"),
    ("impact_bid", "impact_bid"),
    ("impact_ask", "impact_ask"),
)

_DEFAULT_HL_RETRY = RetryPolicy(
    retries=3,
    status_backoff_factor=0.25,
    transport_backoff_factor=0.25,
    exponential=True,
    jitter=0.1,
    min_delay=0.05,
    max_delay=5.0,
)


def build_hl_fee_presets() -> dict[str, Fees]:
    """Build standard Hyperliquid HIP-3 / perp fee presets (including negative maker rebate)."""
    rates = (
        (HLFeePreset.RETAIL_TT.value, bps(0.90), bps(0.90)),
        (HLFeePreset.MEDIAN_TT.value, bps(0.80), bps(0.80)),
        (HLFeePreset.CONSERV_TM.value, -bps(0.01), bps(0.90)),
        (HLFeePreset.VIP_TT.value, bps(0.35), bps(0.35)),
    )
    return {
        name: Fees(maker=maker, taker=taker, include_spread=True, stop_slip_offset=1.0)
        for name, maker, taker in rates
    }


def resolve_hl_instrument_id(symbol: str, *, hip3: bool = True) -> str:
    """Map a canonical symbol (e.g. ``'xyz:XYZ100'`` or ``'BTC'``) to its Nautilus InstrumentId."""
    s = symbol.strip()
    if s.endswith(".HYPERLIQUID"):
        return s
    if s.endswith("-USD-PERP"):
        return f"{s}.HYPERLIQUID"
    if hip3 and s.upper() == "XYZ100":
        return "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    return f"{s}-USD-PERP.HYPERLIQUID"


def canonical_hl_coin(symbol: str) -> str:
    """Return the raw Hyperliquid coin identifier (e.g. ``'xyz:XYZ100'`` or ``'BTC'``)."""
    s = symbol.strip()
    if ".HYPERLIQUID" in s:
        s = s.split(".HYPERLIQUID", 1)[0]
    if s.endswith("-USD-PERP"):
        s = s[: -len("-USD-PERP")]
    return s


def _run_coro_sync[T](coro_factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run a coroutine synchronously, safely falling back to a worker thread if a loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        fv = float(raw)
    except TypeError, ValueError:
        return None
    return fv if math.isfinite(fv) else None


_POSITIVE_ONLY_CTX_STREAMS: Final[frozenset[str]] = frozenset(
    {"mid_px", "impact_bid", "impact_ask"}
)


def _parse_ctx_fields(
    ctx: Mapping[str, Any], fields: tuple[tuple[str, str], ...]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for src, dest in fields:
        if dest in out:
            continue
        fv = _parse_finite_float(ctx.get(src))
        if fv is None:
            continue
        if dest in _POSITIVE_ONLY_CTX_STREAMS and fv <= 0.0:
            continue
        out[dest] = fv
    if "premium" not in out and "mark_px" in out and (oracle := out.get("oracle_px", 0.0)) > 0.0:
        prem = (out["mark_px"] - oracle) / oracle
        if math.isfinite(prem):
            out["premium"] = prem

    raw_impact = ctx.get("impactPxs")
    if raw_impact is None:
        raw_impact = ctx.get("impact_pxs")
    if (
        isinstance(raw_impact, Sequence)
        and not isinstance(raw_impact, (str, bytes))
        and len(raw_impact) >= 2
    ):
        bid = _parse_finite_float(raw_impact[0])
        ask = _parse_finite_float(raw_impact[1])
        if "impact_bid" not in out and bid is not None and bid > 0.0:
            out["impact_bid"] = bid
        if "impact_ask" not in out and ask is not None and ask > 0.0:
            out["impact_ask"] = ask

    imp_bid = out.get("impact_bid")
    imp_ask = out.get("impact_ask")
    if imp_bid is not None and imp_ask is not None and imp_bid > 0.0 and imp_ask >= imp_bid:
        mid_v = out.get("mid_px")
        mark_v = out.get("mark_px")
        if mid_v is not None and mid_v > 0.0:
            ref = mid_v
        elif mark_v is not None and mark_v > 0.0:
            ref = mark_v
        else:
            ref = 0.5 * (imp_bid + imp_ask)
        if ref > 0.0:
            sp_bps = (imp_ask - imp_bid) / ref * 1e4
            if math.isfinite(sp_bps):
                out["impact_spread_bps"] = sp_bps
    return out


def parse_asset_ctx_entry(ctx: Mapping[str, Any]) -> dict[str, float]:
    """Extract normalized aux stream values from a Hyperliquid REST ``assetCtx`` dict."""
    return _parse_ctx_fields(ctx, _ASSET_CTX_FIELDS)


def parse_all_dex_asset_ctx_entry(entry: Mapping[str, Any]) -> dict[str, float]:
    """Extract normalized aux streams from a Nautilus ``HyperliquidAllDexsAssetCtxs`` entry."""
    return _parse_ctx_fields(entry, _WS_ALL_DEX_CTX_FIELDS)


@contextmanager
def _hl_http_client(
    client: httpx.Client | None = None,
    *,
    timeout: float = 20.0,
    transport: httpx.BaseTransport | None = None,
) -> Generator[httpx.Client]:
    if client is not None:
        yield client
        return
    with httpx.Client(http2=False, timeout=timeout, transport=transport) as owned:
        yield owned


def _post_hl_info(
    http: httpx.Client,
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float | None = None,
    policy: RetryPolicy = _DEFAULT_HL_RETRY,
    sleeper: Callable[[float], None] | None = None,
) -> Any:
    req_kwargs: dict[str, Any] = {"json": payload}
    if timeout is not None:
        req_kwargs["timeout"] = timeout
    resp = request_with_retry(
        http,
        "POST",
        url,
        policy=policy,
        sleeper=sleeper,
        service_label="Hyperliquid",
        **req_kwargs,
    )
    return resp.json()


def _iter_meta_and_asset_ctxs(
    http: httpx.Client,
    url: str,
    dex: str | None = None,
    *,
    timeout: float | None = None,
    policy: RetryPolicy = _DEFAULT_HL_RETRY,
    sleeper: Callable[[float], None] | None = None,
) -> Iterator[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    payload: dict[str, Any] = {"type": "metaAndAssetCtxs"}
    if dex is not None and dex:
        payload["dex"] = dex
    body = _post_hl_info(http, url, payload, timeout=timeout, policy=policy, sleeper=sleeper)
    if not isinstance(body, list) or len(body) < 2:
        return
    meta, ctxs = body[0], body[1]
    universe = meta.get("universe") if isinstance(meta, Mapping) else []
    if not isinstance(universe, list) or not isinstance(ctxs, list):
        return
    for info, ctx in zip(universe, ctxs, strict=False):
        if isinstance(info, Mapping) and isinstance(ctx, Mapping):
            yield info, ctx


def _normalize_hl_environment(environment: HLEnvironmentLiteral) -> HLEnvironment:
    if isinstance(environment, HLEnvironment):
        return environment
    if isinstance(environment, HyperliquidEnvironment):
        return (
            HLEnvironment.MAINNET
            if environment == HyperliquidEnvironment.MAINNET
            else HLEnvironment.TESTNET
        )
    try:
        return HLEnvironment(str(environment).strip().lower())
    except ValueError:
        raise ValueError(
            f"environment must be 'mainnet' or 'testnet', got {environment!r}"
        ) from None


def _hl_info_url(environment: HLEnvironmentLiteral) -> str:
    env = _normalize_hl_environment(environment)
    return (
        HYPERLIQUID_MAINNET_INFO_URL
        if env is HLEnvironment.MAINNET
        else HYPERLIQUID_TESTNET_INFO_URL
    )


def _hl_ws_url(environment: HLEnvironmentLiteral) -> str:
    env = _normalize_hl_environment(environment)
    return (
        HYPERLIQUID_MAINNET_WS_URL if env is HLEnvironment.MAINNET else HYPERLIQUID_TESTNET_WS_URL
    )


def discover_hl_universe(
    *,
    environment: HLEnvironmentLiteral = HLEnvironment.MAINNET,
    top_n: int | None = None,
    min_day_ntl_vlm: float = 0.0,
    include_hip3: bool = False,
    dex: str = "xyz",
    exclude: Collection[str] = (),
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    timeout: float = 20.0,
    retries: int = 3,
    sleeper: Callable[[float], None] | None = None,
) -> list[str]:
    """Discover active Hyperliquid perpetual symbols ranked by 24h notional volume.

    Queries ``metaAndAssetCtxs`` (plus HIP-3 dex ``metaAndAssetCtxs`` when ``include_hip3=True``),
    skips ``isDelisted`` entries, filters ``dayNtlVlm >= min_day_ntl_vlm``, sorts by
    ``(dayNtlVlm desc, coin asc)``, and slices ``top_n`` if specified.
    """
    if top_n is not None and (isinstance(top_n, bool) or int(top_n) < 0):
        raise ValueError(f"top_n must be a non-negative integer or None, got {top_n!r}")
    min_vlm = float(min_day_ntl_vlm)
    if not math.isfinite(min_vlm):
        raise ValueError(f"min_day_ntl_vlm must be finite, got {min_day_ntl_vlm!r}")

    url = _hl_info_url(environment)
    policy = replace(_DEFAULT_HL_RETRY, retries=max(1, int(retries)))
    excluded = {str(s).strip() for s in exclude}
    dexes: list[str | None] = [None]
    if include_hip3 and (dex_clean := dex.strip()):
        dexes.append(dex_clean)

    vlm_by_coin: dict[str, float] = {}
    with _hl_http_client(client, timeout=timeout, transport=transport) as http:
        for dex_name in dexes:
            for info, ctx in _iter_meta_and_asset_ctxs(
                http, url, dex=dex_name, policy=policy, sleeper=sleeper
            ):
                if bool(info.get("isDelisted", False)):
                    continue
                coin = str(info.get("name", "")).strip()
                if not coin or coin in excluded:
                    continue
                raw_vlm = ctx.get("dayNtlVlm")
                try:
                    vlm = float(raw_vlm) if raw_vlm is not None else 0.0
                except TypeError, ValueError:
                    vlm = 0.0
                if not math.isfinite(vlm):
                    vlm = 0.0
                if vlm < min_vlm:
                    continue
                prev = vlm_by_coin.get(coin)
                if prev is None or vlm > prev:
                    vlm_by_coin[coin] = vlm

    ranked = sorted(vlm_by_coin.items(), key=lambda item: (-item[1], item[0]))
    coins = [coin for coin, _ in ranked]
    if top_n is not None:
        return coins[: int(top_n)]
    return coins


def fetch_hl_listing_timestamps_ms(
    coins: Sequence[str],
    *,
    environment: HLEnvironmentLiteral = HLEnvironment.MAINNET,
    cache_path: str | Path | None = None,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    timeout: float = 20.0,
    retries: int = 3,
    sleeper: Callable[[float], None] | None = None,
) -> dict[str, int]:
    """Fetch earliest daily candle open timestamp (UTC ms) for Hyperliquid ``coins``.

    Uses ``candleSnapshot`` (``interval='1d'``, ``startTime=0``) only for coins not already
    present in ``cache_path``. When ``cache_path`` is provided, updates are persisted
    atomically via temp sibling + ``Path.replace``.
    """
    url = _hl_info_url(environment)
    policy = replace(_DEFAULT_HL_RETRY, retries=max(1, int(retries)))
    requested = list(dict.fromkeys(canonical_hl_coin(c) for c in coins if str(c).strip()))
    path = Path(cache_path) if cache_path is not None else None

    cached: dict[str, int] = {}
    if path is not None and path.is_file():
        try:
            raw = json.loads(path.read_text())
            if isinstance(raw, Mapping):
                cached = {str(k): int(v) for k, v in raw.items()}
        except OSError, TypeError, ValueError:
            cached = {}

    unknown = [c for c in requested if c not in cached]
    dirty = False

    if unknown:
        now_ms = int(time.time() * 1000)
        with _hl_http_client(client, timeout=timeout, transport=transport) as http:
            for coin in unknown:
                rows = _post_hl_info(
                    http,
                    url,
                    {
                        "type": "candleSnapshot",
                        "req": {
                            "coin": coin,
                            "interval": "1d",
                            "startTime": 0,
                            "endTime": now_ms,
                        },
                    },
                    policy=policy,
                    sleeper=sleeper,
                )
                if not isinstance(rows, list) or not rows:
                    continue
                open_times = [
                    int(r["t"]) for r in rows if isinstance(r, Mapping) and r.get("t") is not None
                ]
                if open_times:
                    cached[coin] = min(open_times)
                    dirty = True

    if path is not None and (dirty or (not path.is_file() and cached)):
        atomic_write_json(path, cached)

    return {c: cached[c] for c in requested if c in cached}


class Hyperliquid(PooledHttpClientMixin, BaseAdapter):
    """Pluggable Hyperliquid venue, execution, and live-stream adapter (Nautilus v2 Rust native).

    Args:
        hip3: Enable HIP-3 builder-deployed perpetuals (default ``True``, e.g. ``xyz:XYZ100``).
        environment: ``"mainnet"`` or ``"testnet"`` (or ``HLEnvironment`` enum).
        fee_preset: Preset name (``"retail_tt"``, ``"median_tt"``, ``"conserv_tm"``, ``"vip_tt"``),
            ``HLFeePreset`` enum, or an explicit ``nt.Fees(...)`` instance.
        dex: Optional HIP-3 dex prefix for ``metaAndAssetCtxs`` companion polling
            (defaults to ``"xyz"`` when ``hip3=True``, ``""`` when ``hip3=False``).
        symbols: Optional explicit symbol allowlist.
        private_key: Optional wallet private key (used ONLY in ``nt.live()``, never logged).
        account_address: Optional Hyperliquid account address (live execution).
        vault_address: Optional Hyperliquid vault address (live execution).
        poll_asset_ctx_secs: Interval in seconds for companion ``oi``/``premium`` REST refresh.
        env_file: Optional ``.env`` path for secret resolution.
        transport: Optional ``httpx.BaseTransport`` for dependency injection / testing.
        retries: Bounded retry count for REST calls (default ``3``).
        sleeper: Optional sleep callable for retry backoff (useful in tests).
    """

    _name = "hyperliquid"

    def __init__(
        self,
        *,
        hip3: bool = True,
        environment: HLEnvironmentLiteral = HLEnvironment.MAINNET,
        fee_preset: HLFeePresetLiteral | Fees = HLFeePreset.RETAIL_TT,
        dex: str | None = None,
        symbols: Sequence[str] | None = None,
        private_key: str | None = None,
        account_address: str | None = None,
        vault_address: str | None = None,
        poll_asset_ctx_secs: float = 2.0,
        env_file: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
        retries: int = 3,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.hip3 = bool(hip3)
        self.environment: HLEnvironment = _normalize_hl_environment(environment)
        self.dex = dex.strip() if dex is not None else ("xyz" if self.hip3 else "")
        self._private_key = private_key
        self._account_address = account_address
        self._vault_address = vault_address
        self._env_file = Path(env_file) if env_file is not None else None
        self.poll_asset_ctx_secs = max(0.5, float(poll_asset_ctx_secs))
        self._retry_policy = replace(_DEFAULT_HL_RETRY, retries=max(1, int(retries)))
        self._sleeper = sleeper

        presets = build_hl_fee_presets()
        if isinstance(fee_preset, Fees):
            self.fees = fee_preset
            self.fee_preset_name = "custom"
        else:
            key = str(fee_preset).strip().lower()
            if key not in presets:
                raise ValueError(
                    f"Unknown Hyperliquid fee_preset {fee_preset!r}; choose from {sorted(presets)}"
                )
            self.fees = presets[key]
            self.fee_preset_name = key

        self._symbols: frozenset[str] | None = frozenset(symbols) if symbols is not None else None
        self._init_http_pool(timeout=20.0, transport=transport)

    def __repr__(self) -> str:
        return (
            f"Hyperliquid(hip3={self.hip3!r}, environment={self.environment.value!r}, "
            f"fee_preset={self.fee_preset_name!r}, dex={self.dex!r})"
        )

    @property
    def info_url(self) -> str:
        return _hl_info_url(self.environment)

    @property
    def ws_url(self) -> str:
        return _hl_ws_url(self.environment)

    def build_trade_bar_stream(
        self,
        symbols: Sequence[str],
        *,
        timeframe: str = "5s",
        ws_url: str | None = None,
        max_symbols_per_ws: int = 200,
        ping_interval_secs: float = 25.0,
        flush_grace_secs: float = 0.15,
        flush_poll_secs: float = 0.1,
        reconnect_initial_secs: float = 1.0,
        reconnect_max_secs: float = 60.0,
        on_bar: Callable[[SynthesizedBar], None] | None = None,
        on_status: Callable[[str, dict[str, Any]], None] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        clock_ns: Callable[[], int] | None = None,
    ) -> HyperliquidLiveTradeBarStream:
        """Build a live Hyperliquid ``trades`` WS bar synthesizer for sub-minute timeframes."""
        coins = tuple(dict.fromkeys(canonical_hl_coin(s) for s in symbols))
        return HyperliquidLiveTradeBarStream(
            coins,
            timeframe=timeframe,
            ws_url=ws_url if ws_url is not None else self.ws_url,
            max_symbols_per_ws=max_symbols_per_ws,
            ping_interval_secs=ping_interval_secs,
            flush_grace_secs=flush_grace_secs,
            flush_poll_secs=flush_poll_secs,
            reconnect_initial_secs=reconnect_initial_secs,
            reconnect_max_secs=reconnect_max_secs,
            on_bar=on_bar,
            on_status=on_status,
            ws_connect=ws_connect,
            clock_ns=clock_ns,
        )

    @property
    def nautilus_environment(self) -> HyperliquidEnvironment:
        return HyperliquidEnvironment.from_str(self.environment.value)

    @property
    def venue_spec(self) -> VenueSpec:
        preset_key = "HYPERLIQUID_HIP3" if self.hip3 else "HYPERLIQUID_PERP"
        return PRESET_VENUES.get(preset_key, PRESET_VENUES["HYPERLIQUID_PERP"])

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=False,
            provides_streams=HYPERLIQUID_LIVE_STREAMS,
            resolutions=frozenset({"bar", "tick"}),
            supports_execution=True,
            supports_live=True,
            tradeable=True,
            symbols=self._symbols,
            venue_spec=self.venue_spec,
            default_fees=self.fees,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return not is_tradfi_reference_symbol(symbol) and (
            self._symbols is None or symbol in self._symbols
        )

    def resolve_instrument_id(self, symbol: str) -> str:
        return resolve_hl_instrument_id(symbol, hip3=self.hip3)

    def build_data_client_config(
        self,
        *,
        http_timeout_secs: int | None = None,
        ws_timeout_secs: int | None = None,
        update_instruments_interval_mins: int | None = None,
        stale_stream_recovery_enabled: bool | None = None,
        stale_stream_receive_timeout_secs: int | None = None,
        book_feed: str | None = None,
        proxy_url: str | None = None,
    ) -> HyperliquidDataClientConfig:
        """Build Nautilus v2 native Rust ``HyperliquidDataClientConfig``."""
        return HyperliquidDataClientConfig(
            environment=self.nautilus_environment,
            proxy_url=proxy_url,
            http_timeout_secs=http_timeout_secs,
            ws_timeout_secs=ws_timeout_secs,
            update_instruments_interval_mins=update_instruments_interval_mins,
            stale_stream_receive_timeout_secs=stale_stream_receive_timeout_secs,
            stale_stream_recovery_enabled=stale_stream_recovery_enabled,
            book_feed=book_feed,
        )

    def build_sandbox_exec_config(
        self,
        *,
        capital: float = 100_000.0,
        fees: Fees | None = None,
        fee_model: FeeModel | None = None,
    ) -> SandboxExecutionClientConfig:
        """Build Nautilus v2 ``SandboxExecutionClientConfig`` for paper trading on HYPERLIQUID."""
        if fee_model is not None:
            if not isinstance(fee_model, FeeModel):
                raise TypeError(f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}")
            resolved_fee_model: FeeModel = fee_model
        else:
            active_fees = fees if fees is not None else self.fees
            maker_dec = Decimal(f"{active_fees.maker:.8f}")
            taker_dec = Decimal(f"{active_fees.taker:.8f}")
            resolved_fee_model = MakerTakerFeeModel(maker_dec, taker_dec)
        return SandboxExecutionClientConfig(
            venue=HYPERLIQUID_VENUE,
            starting_balances=[Money.from_str(f"{float(capital):.2f} USD")],
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            fee_model=resolved_fee_model,
        )

    def build_live_exec_config(
        self,
        *,
        private_key: str | None = None,
        account_address: str | None = None,
        vault_address: str | None = None,
        http_timeout_secs: int | None = None,
        max_retries: int | None = None,
        market_order_slippage_bps: int | None = None,
        normalize_prices: bool | None = None,
        include_builder_attribution: bool | None = None,
        scheduled_cancel_timeout_secs: int | None = None,
        proxy_url: str | None = None,
    ) -> HyperliquidExecutionClientConfig:
        """Build Nautilus v2 native Rust ``HyperliquidExecutionClientConfig`` for live trading."""
        resolved_pk = (
            private_key
            or self._private_key
            or load_env_secret(
                HL_PRIVATE_KEY_ENV_NAMES,
                env_file=self._env_file,
                label="Hyperliquid private key",
            )
        )
        product_types = [HyperliquidProductType.PERP] if not self.hip3 else None
        return HyperliquidExecutionClientConfig(
            private_key=resolved_pk,
            account_address=account_address or self._account_address,
            vault_address=vault_address or self._vault_address,
            environment=self.nautilus_environment,
            proxy_url=proxy_url,
            http_timeout_secs=http_timeout_secs,
            max_retries=max_retries,
            normalize_prices=normalize_prices,
            market_order_slippage_bps=market_order_slippage_bps,
            include_builder_attribution=include_builder_attribution,
            scheduled_cancel_timeout_secs=scheduled_cancel_timeout_secs,
            product_types=product_types,
        )

    @contextmanager
    def _resolve_http(
        self,
        *,
        timeout: float,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> Generator[httpx.Client]:
        if client is None and transport is None:
            yield self._get_http_client(timeout)
            return
        with _hl_http_client(client, timeout=timeout, transport=transport) as http:
            yield http

    def fetch_all_asset_ctxs(
        self,
        *,
        dex: str | None = None,
        include_hip3: bool = False,
        timeout: float = 6.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> dict[str, dict[str, float]]:
        """Fetch parsed asset contexts for ALL active coins in one ``metaAndAssetCtxs`` POST."""
        dexes: list[str | None]
        if dex is not None:
            dexes = [dex.strip() or None]
        elif self.hip3 and self.dex:
            dexes = [None, self.dex] if include_hip3 else [self.dex]
        else:
            dexes = [None]
            if include_hip3 and (hip3_dex := (self.dex or "xyz")):
                dexes.append(hip3_dex)

        out: dict[str, dict[str, float]] = {}
        with self._resolve_http(timeout=timeout, client=client, transport=transport) as http:
            for dex_name in dexes:
                for info, ctx in _iter_meta_and_asset_ctxs(
                    http,
                    self.info_url,
                    dex=dex_name,
                    timeout=timeout,
                    policy=self._retry_policy,
                    sleeper=self._sleeper,
                ):
                    if bool(info.get("isDelisted", False)):
                        continue
                    name = str(info.get("name", "")).strip()
                    if not name:
                        continue
                    parsed = parse_asset_ctx_entry(ctx)
                    if parsed:
                        out[name] = parsed
        return out

    def live_poll_streams(self) -> frozenset[str]:
        """Return auxiliary streams supported by Hyperliquid's bulk REST live aux poller."""
        return HYPERLIQUID_LIVE_POLL_STREAMS

    def live_poll_interval_secs(self, required_streams: frozenset[str]) -> float:
        """Return REST aux polling cadence in seconds for ``LiveAuxPollerProtocol``."""
        del required_streams
        return self.poll_asset_ctx_secs

    def poll_live_aux(
        self,
        symbols: Sequence[str],
        required_streams: frozenset[str],
        *,
        now_ms: int | None = None,
    ) -> dict[str, dict[str, float]]:
        """Poll bulk ``metaAndAssetCtxs`` in 1 POST for all core coins (1 per dex for HIP-3).

        Implements ``LiveAuxPollerProtocol`` so polling 200+ coins' ``mid_px``, ``impact_bid``,
        ``impact_ask``, and ``impact_spread_bps`` uses a single HTTP request.
        """
        del now_ms
        active = required_streams & HYPERLIQUID_LIVE_POLL_STREAMS
        if not active or not symbols:
            return {}

        wanted_by_coin: dict[str, list[str]] = {}
        dexes: list[str | None] = []
        seen_dexes: set[str | None] = set()
        for raw in symbols:
            sym = str(raw)
            if not self.can_provide_symbol(sym):
                continue
            coin = canonical_hl_coin(sym)
            wanted_by_coin.setdefault(coin, [])
            if sym not in wanted_by_coin[coin]:
                wanted_by_coin[coin].append(sym)
            dex_key: str | None = (
                coin.split(":", 1)[0]
                if ":" in coin
                else (self.dex if (self.hip3 and self.dex) else None)
            )
            if dex_key not in seen_dexes:
                seen_dexes.add(dex_key)
                dexes.append(dex_key)

        if not wanted_by_coin:
            return {}

        all_ctxs: dict[str, dict[str, float]] = {}
        for dex_key in dexes:
            all_ctxs.update(self.fetch_all_asset_ctxs(dex="" if dex_key is None else dex_key))

        out: dict[str, dict[str, float]] = {}
        for coin, orig_syms in wanted_by_coin.items():
            parsed = all_ctxs.get(coin)
            if not parsed:
                continue
            filtered = {
                k: float(v) for k, v in parsed.items() if k in required_streams and math.isfinite(v)
            }
            if not filtered:
                continue
            for sym in orig_syms:
                out[sym] = dict(filtered)
        return out

    def fetch_asset_ctxs(
        self,
        symbols: Sequence[str],
        *,
        timeout: float = 6.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> dict[str, dict[str, float]]:
        """Poll Hyperliquid ``/info`` ``metaAndAssetCtxs`` for real-time ``oi`` & ``premium``."""
        wanted_by_coin: dict[str, str] = {}
        dexes: set[str | None] = set()
        for sym in symbols:
            coin = canonical_hl_coin(sym)
            wanted_by_coin[coin] = sym
            if ":" in coin:
                dexes.add(coin.split(":", 1)[0])
            else:
                dexes.add(self.dex if (self.hip3 and self.dex) else None)

        out: dict[str, dict[str, float]] = {}
        with self._resolve_http(timeout=timeout, client=client, transport=transport) as http:
            for dex in dexes:
                for info, ctx in _iter_meta_and_asset_ctxs(
                    http,
                    self.info_url,
                    dex=dex,
                    timeout=timeout,
                    policy=self._retry_policy,
                    sleeper=self._sleeper,
                ):
                    name = str(info.get("name", ""))
                    if name in wanted_by_coin:
                        out[wanted_by_coin[name]] = parse_asset_ctx_entry(ctx)
        return out

    def discover_universe(
        self,
        *,
        top_n: int | None = None,
        min_day_ntl_vlm: float = 0.0,
        include_hip3: bool | None = None,
        exclude: Collection[str] = (),
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> list[str]:
        """Discover active Hyperliquid perpetuals sorted by ``(dayNtlVlm desc, coin asc)``."""
        eff_hip3 = self.hip3 if include_hip3 is None else bool(include_hip3)
        eff_dex = self.dex or "xyz"
        eff_transport = transport if transport is not None else self._http_transport
        discovered = discover_hl_universe(
            environment=self.environment,
            top_n=None if self._symbols is not None else top_n,
            min_day_ntl_vlm=min_day_ntl_vlm,
            include_hip3=eff_hip3,
            dex=eff_dex,
            exclude=exclude,
            transport=eff_transport,
            client=client,
            timeout=timeout,
            retries=self._retry_policy.retries,
            sleeper=self._sleeper,
        )
        if self._symbols is not None:
            discovered = [c for c in discovered if c in self._symbols]
            if top_n is not None:
                return discovered[: int(top_n)]
        return discovered

    def fetch_listing_timestamps_ms(
        self,
        coins: Sequence[str],
        *,
        cache_path: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> dict[str, int]:
        """Fetch earliest daily candle open timestamp (UTC ms) for ``coins`` with atomic cache."""
        eff_transport = transport if transport is not None else self._http_transport
        return fetch_hl_listing_timestamps_ms(
            coins,
            environment=self.environment,
            cache_path=cache_path,
            transport=eff_transport,
            client=client,
            timeout=timeout,
            retries=self._retry_policy.retries,
            sleeper=self._sleeper,
        )

    def _fetch_perp_universe_nautilus(
        self,
        *,
        excluded: set[str],
        timeout: float,
    ) -> list[str]:
        """Fetch active Hyperliquid perpetual symbols via native Rust ``HyperliquidHttpClient``."""
        eff_timeout = max(1, round(timeout)) if (math.isfinite(timeout) and timeout > 0.0) else 6
        nt_client = HyperliquidHttpClient(
            environment=self.nautilus_environment,
            timeout_secs=eff_timeout,
        )

        async def _load() -> list[Any]:
            return list(
                await nt_client.load_instrument_definitions(
                    include_spot=False,
                    include_perps=not (self.hip3 and bool(self.dex)),
                    include_perps_hip3=self.hip3,
                    include_outcomes=False,
                )
            )

        instruments = _run_coro_sync(_load)
        dex_prefix = f"{self.dex}:" if (self.hip3 and self.dex) else ""
        return list(
            dict.fromkeys(
                coin
                for inst in instruments
                if (coin := canonical_hl_coin(str(inst.id)))
                and coin not in excluded
                and (not dex_prefix or coin.startswith(dex_prefix))
                and (self.hip3 or ":" not in coin)
                and (self._symbols is None or coin in self._symbols)
            )
        )

    def fetch_perp_universe(
        self,
        *,
        exclude: Collection[str] = (),
        timeout: float = 6.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> list[str]:
        """Discover active Hyperliquid perpetual symbols via Nautilus Rust HTTP client.

        Delegates to ``HyperliquidHttpClient.load_instrument_definitions`` by default,
        falling back to the injected ``httpx`` client/transport path when unit-test DI is used.
        """
        excluded = {str(s).strip() for s in exclude}
        if client is None and transport is None and self._http_transport is None:
            return self._fetch_perp_universe_nautilus(excluded=excluded, timeout=timeout)

        payload: dict[str, Any] = {"type": "meta"}
        if self.hip3 and self.dex:
            payload["dex"] = self.dex
        with self._resolve_http(timeout=timeout, client=client, transport=transport) as http:
            body = _post_hl_info(
                http,
                self.info_url,
                payload,
                timeout=timeout,
                policy=self._retry_policy,
                sleeper=self._sleeper,
            )
        universe = body.get("universe") if isinstance(body, Mapping) else []
        if not isinstance(universe, list):
            return []
        return [
            name
            for entry in universe
            if isinstance(entry, Mapping)
            and not bool(entry.get("isDelisted", False))
            and (name := str(entry.get("name", "")).strip())
            and name not in excluded
            and (self._symbols is None or name in self._symbols)
        ]

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        """Supply Hyperliquid venue preset, instrument mapping, and default fees for backtests."""
        del timeframe, start, end
        traded = list(
            symbols
            if symbols is not None
            else (
                getattr(plan, "traded_symbols", ()) or getattr(plan, "tradable_symbols", ()) or ()
            )
        )
        matched = [s for s in traded if self.can_provide_symbol(s)]
        instruments = {s: self.resolve_instrument_id(s) for s in matched}
        return AdapterDataBundle(
            bars={},
            instruments=instruments,
            tradeable_symbols=frozenset(matched) if matched else None,
            reference_symbols=frozenset(),
            venue_spec=self.venue_spec,
            fees=self.fees,
        )


__all__ = [
    "HL_PRIVATE_KEY_ENV_NAMES",
    "HYPERLIQUID_LIVE_POLL_STREAMS",
    "HYPERLIQUID_LIVE_STREAMS",
    "HYPERLIQUID_MAINNET_INFO_URL",
    "HYPERLIQUID_MAINNET_WS_URL",
    "HYPERLIQUID_TESTNET_INFO_URL",
    "HYPERLIQUID_TESTNET_WS_URL",
    "HLEnvironment",
    "HLEnvironmentLiteral",
    "HLFeePreset",
    "HLFeePresetLiteral",
    "Hyperliquid",
    "HyperliquidLiveTradeBarStream",
    "HyperliquidTradeBarAggregator",
    "SynthesizedBar",
    "build_hl_fee_presets",
    "canonical_hl_coin",
    "discover_hl_universe",
    "fetch_hl_listing_timestamps_ms",
    "is_sub_minute_timeframe",
    "parse_all_dex_asset_ctx_entry",
    "parse_asset_ctx_entry",
    "resolve_hl_instrument_id",
]
