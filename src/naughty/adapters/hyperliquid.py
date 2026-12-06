"""Pluggable Hyperliquid adapter wrapping Nautilus v2's native Rust Hyperliquid & Sandbox clients.

Supports both standard Hyperliquid perps and HIP-3 perpetuals (e.g. ``xyz:XYZ100``):
- Backtest: supplies ``HYPERLIQUID_HIP3`` / ``HYPERLIQUID_PERP`` venue presets, instrument ID
  mapping (``xyz:XYZ100`` -> ``xyz:XYZ100-USD-PERP.HYPERLIQUID``), and Hyperliquid fee presets
  (including negative maker rebates such as ``conserv_tm``).
- Paper (``nt.paper``): wires Nautilus v2's native Rust ``HyperliquidDataClient`` (mainnet/testnet)
  paired with ``SandboxExecutionClient`` + a lightweight HIP-3 ``metaAndAssetCtxs`` companion
  poller for real-time ``oi`` & ``premium``.
- Live (``nt.live``): wires Nautilus v2's native Rust ``HyperliquidDataClient`` +
  ``HyperliquidExecutionClient`` with safe env-based key handling.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_VENUE,
    HyperliquidDataClientConfig,
    HyperliquidEnvironment,
    HyperliquidExecutionClientConfig,
    HyperliquidProductType,
)
from nautilus_trader.adapters.sandbox import SandboxExecutionClientConfig
from nautilus_trader.execution import FeeModel, MakerTakerFeeModel
from nautilus_trader.model import AccountType, Money, OmsType

from naughty.adapters.base import BaseAdapter, load_env_secret
from naughty.expr import bps
from naughty.runner import PRESET_VENUES, Fees, VenueSpec
from naughty.streams import AdapterCapabilities, AdapterDataBundle

type HLEnvironmentLiteral = Literal["mainnet", "testnet"]
type HLFeePresetLiteral = Literal["retail_tt", "median_tt", "conserv_tm", "vip_tt"]

HYPERLIQUID_MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
HL_PRIVATE_KEY_ENV_NAMES: tuple[str, ...] = (
    "HL_PRIVATE_KEY",
    "HYPERLIQUID_PRIVATE_KEY",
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
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
    }
)


def build_hl_fee_presets() -> dict[str, Fees]:
    """Build standard Hyperliquid HIP-3 / perp fee presets (including negative maker rebate)."""
    return {
        "retail_tt": Fees(
            maker=bps(0.90),
            taker=bps(0.90),
            include_spread=True,
            stop_slip_offset=1.0,
        ),
        "median_tt": Fees(
            maker=bps(0.80),
            taker=bps(0.80),
            include_spread=True,
            stop_slip_offset=1.0,
        ),
        "conserv_tm": Fees(
            maker=-bps(0.01),
            taker=bps(0.90),
            include_spread=True,
            stop_slip_offset=1.0,
        ),
        "vip_tt": Fees(
            maker=bps(0.35),
            taker=bps(0.35),
            include_spread=True,
            stop_slip_offset=1.0,
        ),
    }


def resolve_hl_instrument_id(symbol: str, *, hip3: bool = True) -> str:
    """Map a canonical symbol (e.g. ``'xyz:XYZ100'`` or ``'BTC'``) to its Nautilus InstrumentId."""
    s = symbol.strip()
    if s.endswith(".HYPERLIQUID"):
        return s
    if s.endswith("-USD-PERP"):
        return f"{s}.HYPERLIQUID"
    if ":" in s:
        return f"{s}-USD-PERP.HYPERLIQUID"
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


def parse_asset_ctx_entry(ctx: dict[str, Any]) -> dict[str, float]:
    """Extract normalized aux stream values from a Hyperliquid ``assetCtx`` dict."""
    out: dict[str, float] = {}
    raw_oi = ctx.get("openInterest")
    if raw_oi is not None:
        out["oi"] = float(raw_oi)
    raw_prem = ctx.get("premium")
    if raw_prem is not None:
        out["premium"] = float(raw_prem)
    raw_fr = ctx.get("funding")
    if raw_fr is not None:
        out["funding"] = float(raw_fr)
    raw_ora = ctx.get("oraclePx")
    if raw_ora is not None:
        out["oracle_px"] = float(raw_ora)
    raw_mrk = ctx.get("markPx")
    if raw_mrk is not None:
        out["mark_px"] = float(raw_mrk)
    if "premium" not in out and "mark_px" in out and "oracle_px" in out and out["oracle_px"] > 0.0:
        out["premium"] = (out["mark_px"] - out["oracle_px"]) / out["oracle_px"]
    return out


def _hl_info_url(environment: HLEnvironmentLiteral) -> str:
    env_low = environment.strip().lower()
    if env_low == "mainnet":
        return HYPERLIQUID_MAINNET_INFO_URL
    if env_low == "testnet":
        return HYPERLIQUID_TESTNET_INFO_URL
    raise ValueError(f"environment must be 'mainnet' or 'testnet', got {environment!r}")


def _atomic_write_json_map(path: Path, payload: Mapping[str, int]) -> None:
    """Atomically write a JSON mapping via temp sibling + ``fsync`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def discover_hl_universe(
    *,
    environment: HLEnvironmentLiteral = "mainnet",
    top_n: int | None = None,
    min_day_ntl_vlm: float = 0.0,
    include_hip3: bool = False,
    dex: str = "xyz",
    exclude: Collection[str] = (),
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    timeout: float = 20.0,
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
    excluded = {str(s).strip() for s in exclude}
    payloads: list[dict[str, Any]] = [{"type": "metaAndAssetCtxs"}]
    if include_hip3:
        dex_clean = dex.strip()
        if dex_clean:
            payloads.append({"type": "metaAndAssetCtxs", "dex": dex_clean})

    vlm_by_coin: dict[str, float] = {}

    def _run_with_client(http: httpx.Client) -> None:
        for payload in payloads:
            resp = http.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()
            if not isinstance(body, list) or len(body) < 2:
                continue
            meta, ctxs = body[0], body[1]
            universe = meta.get("universe") if isinstance(meta, Mapping) else []
            if not isinstance(universe, list) or not isinstance(ctxs, list):
                continue
            for info, ctx in zip(universe, ctxs, strict=False):
                if not isinstance(info, Mapping) or not isinstance(ctx, Mapping):
                    continue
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

    if client is not None:
        _run_with_client(client)
    else:
        with httpx.Client(http2=False, timeout=timeout, transport=transport) as owned:
            _run_with_client(owned)

    ranked = sorted(vlm_by_coin.items(), key=lambda item: (-item[1], item[0]))
    coins = [coin for coin, _ in ranked]
    if top_n is not None:
        return coins[: int(top_n)]
    return coins


def fetch_hl_listing_timestamps_ms(
    coins: Sequence[str],
    *,
    environment: HLEnvironmentLiteral = "mainnet",
    cache_path: str | Path | None = None,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    timeout: float = 20.0,
) -> dict[str, int]:
    """Fetch earliest daily candle open timestamp (UTC ms) for Hyperliquid ``coins``.

    Uses ``candleSnapshot`` (``interval='1d'``, ``startTime=0``) only for coins not already
    present in ``cache_path``. When ``cache_path`` is provided, updates are persisted
    atomically via temp sibling + ``os.replace``.
    """
    url = _hl_info_url(environment)
    requested = list(dict.fromkeys(canonical_hl_coin(c) for c in coins if str(c).strip()))
    path = Path(cache_path) if cache_path is not None else None

    cached: dict[str, int] = {}
    if path is not None and path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                cached = {str(k): int(v) for k, v in raw.items()}
        except OSError, TypeError, ValueError:
            cached = {}

    unknown = [c for c in requested if c not in cached]
    dirty = False

    if unknown:
        now_ms = int(time.time() * 1000)

        def _fetch_unknown(http: httpx.Client) -> None:
            nonlocal dirty
            for coin in unknown:
                resp = http.post(
                    url,
                    json={
                        "type": "candleSnapshot",
                        "req": {
                            "coin": coin,
                            "interval": "1d",
                            "startTime": 0,
                            "endTime": now_ms,
                        },
                    },
                )
                resp.raise_for_status()
                rows = resp.json()
                if not isinstance(rows, list) or not rows:
                    continue
                open_times = [
                    int(r["t"]) for r in rows if isinstance(r, Mapping) and r.get("t") is not None
                ]
                if open_times:
                    cached[coin] = min(open_times)
                    dirty = True

        if client is not None:
            _fetch_unknown(client)
        else:
            with httpx.Client(http2=False, timeout=timeout, transport=transport) as owned:
                _fetch_unknown(owned)

    if path is not None and (dirty or (not path.is_file() and cached)):
        _atomic_write_json_map(path, cached)

    return {c: cached[c] for c in requested if c in cached}


class Hyperliquid(BaseAdapter):
    """Pluggable Hyperliquid venue, execution, and live-stream adapter (Nautilus v2 Rust native).

    Args:
        hip3: Enable HIP-3 builder-deployed perpetuals (default ``True``, e.g. ``xyz:XYZ100``).
        environment: ``"mainnet"`` or ``"testnet"``.
        fee_preset: Preset name (``"retail_tt"``, ``"median_tt"``, ``"conserv_tm"``, ``"vip_tt"``)
            or an explicit ``nt.Fees(...)`` instance.
        dex: Optional HIP-3 dex prefix for ``metaAndAssetCtxs`` companion polling
            (defaults to ``"xyz"`` when ``hip3=True``, ``""`` when ``hip3=False``).
        symbols: Optional explicit symbol allowlist.
        private_key: Optional wallet private key (used ONLY in ``nt.live()``, never logged).
        account_address: Optional Hyperliquid account address (live execution).
        vault_address: Optional Hyperliquid vault address (live execution).
        poll_asset_ctx_secs: Interval in seconds for companion ``oi``/``premium`` REST refresh.
    """

    _name = "hyperliquid"

    def __init__(
        self,
        *,
        hip3: bool = True,
        environment: HLEnvironmentLiteral = "mainnet",
        fee_preset: HLFeePresetLiteral | Fees = "retail_tt",
        dex: str | None = None,
        symbols: Sequence[str] | None = None,
        private_key: str | None = None,
        account_address: str | None = None,
        vault_address: str | None = None,
        poll_asset_ctx_secs: float = 2.0,
        env_file: str | Path | None = None,
    ) -> None:
        env_low = environment.strip().lower()
        if env_low not in ("mainnet", "testnet"):
            raise ValueError(f"environment must be 'mainnet' or 'testnet', got {environment!r}")
        self.hip3 = bool(hip3)
        self.environment: HLEnvironmentLiteral = "mainnet" if env_low == "mainnet" else "testnet"
        self.dex = dex.strip() if dex is not None else ("xyz" if self.hip3 else "")
        self._private_key = private_key
        self._account_address = account_address
        self._vault_address = vault_address
        self._env_file = Path(env_file) if env_file is not None else None
        self.poll_asset_ctx_secs = max(0.5, float(poll_asset_ctx_secs))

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

    def __repr__(self) -> str:
        return (
            f"Hyperliquid(hip3={self.hip3!r}, environment={self.environment!r}, "
            f"fee_preset={self.fee_preset_name!r}, dex={self.dex!r})"
        )

    @property
    def info_url(self) -> str:
        return (
            HYPERLIQUID_MAINNET_INFO_URL
            if self.environment == "mainnet"
            else HYPERLIQUID_TESTNET_INFO_URL
        )

    @property
    def nautilus_environment(self) -> HyperliquidEnvironment:
        return (
            HyperliquidEnvironment.MAINNET
            if self.environment == "mainnet"
            else HyperliquidEnvironment.TESTNET
        )

    @property
    def venue_spec(self) -> VenueSpec:
        preset_key = "HYPERLIQUID_HIP3" if self.hip3 else "HYPERLIQUID_PERP"
        if preset_key in PRESET_VENUES:
            return PRESET_VENUES[preset_key]
        return PRESET_VENUES["HYPERLIQUID_PERP"]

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
        if symbol.startswith("^") or "=F" in symbol:
            return False
        if self._symbols is not None:
            return symbol in self._symbols
        return True

    def resolve_instrument_id(self, symbol: str) -> str:
        return resolve_hl_instrument_id(symbol, hip3=self.hip3)

    def build_data_client_config(self) -> HyperliquidDataClientConfig:
        """Build Nautilus v2 native Rust ``HyperliquidDataClientConfig``."""
        return HyperliquidDataClientConfig(
            environment=self.nautilus_environment,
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
            product_types=product_types,
        )

    def fetch_asset_ctxs(
        self,
        symbols: Sequence[str],
        *,
        timeout: float = 6.0,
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
        with httpx.Client(http2=False, timeout=timeout) as client:
            for dex in dexes:
                payload: dict[str, Any] = {"type": "metaAndAssetCtxs"}
                if dex:
                    payload["dex"] = dex
                resp = client.post(self.info_url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                if not isinstance(body, list) or len(body) < 2:
                    continue
                meta, ctxs = body[0], body[1]
                universe = meta.get("universe") if isinstance(meta, dict) else []
                if not isinstance(universe, list) or not isinstance(ctxs, list):
                    continue
                for info, ctx in zip(universe, ctxs, strict=False):
                    if not isinstance(info, dict) or not isinstance(ctx, dict):
                        continue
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
        discovered = discover_hl_universe(
            environment=self.environment,
            top_n=None if self._symbols is not None else top_n,
            min_day_ntl_vlm=min_day_ntl_vlm,
            include_hip3=eff_hip3,
            dex=eff_dex,
            exclude=exclude,
            transport=transport,
            client=client,
            timeout=timeout,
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
        return fetch_hl_listing_timestamps_ms(
            coins,
            environment=self.environment,
            cache_path=cache_path,
            transport=transport,
            client=client,
            timeout=timeout,
        )

    def fetch_perp_universe(
        self,
        *,
        exclude: Collection[str] = (),
        timeout: float = 6.0,
    ) -> list[str]:
        """Discover active Hyperliquid perpetual symbols via ``/info`` ``meta`` endpoint."""
        excluded = {str(s).strip() for s in exclude}
        payload: dict[str, Any] = {"type": "meta"}
        if self.hip3 and self.dex:
            payload["dex"] = self.dex
        with httpx.Client(http2=False, timeout=timeout) as client:
            resp = client.post(self.info_url, json=payload)
            resp.raise_for_status()
            body = resp.json()
        universe = body.get("universe") if isinstance(body, dict) else []
        if not isinstance(universe, list):
            return []
        active: list[str] = []
        for entry in universe:
            if not isinstance(entry, dict):
                continue
            if bool(entry.get("isDelisted", False)):
                continue
            name = str(entry.get("name", "")).strip()
            if not name or name in excluded:
                continue
            if self._symbols is not None and name not in self._symbols:
                continue
            active.append(name)
        return active

    def load_backtest(
        self,
        plan: Any,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        """Supply Hyperliquid venue preset, instrument mapping, and default fees for backtests."""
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
    "HYPERLIQUID_LIVE_STREAMS",
    "HYPERLIQUID_MAINNET_INFO_URL",
    "HYPERLIQUID_TESTNET_INFO_URL",
    "Hyperliquid",
    "build_hl_fee_presets",
    "canonical_hl_coin",
    "discover_hl_universe",
    "fetch_hl_listing_timestamps_ms",
    "parse_asset_ctx_entry",
    "resolve_hl_instrument_id",
]
