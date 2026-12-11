# Data Adapters

<details>
<summary>Relevant source files</summary>

- [src/naughty/adapters/__init__.py](../src/naughty/adapters/__init__.py)
- [src/naughty/adapters/base.py](../src/naughty/adapters/base.py)
- [src/naughty/adapters/tradfi.py](../src/naughty/adapters/tradfi.py)
- [src/naughty/cs.py](../src/naughty/cs.py)

</details>

The adapter layer is the single boundary between `naughty` strategies and the outside world: historical archives, exchange REST/WebSocket APIs, local parquet files and NautilusTrader live venue clients. Every adapter is plugged in through `Strategy.use()` and is consumed uniformly by `Strategy.inspect()`, backtests and live/paper runs via two contracts defined in [src/naughty/streams.py#L221-L270](../src/naughty/streams.py#L221-L270): `AdapterCapabilities` (static advertisement) and `AdapterDataBundle` (normalized historical dataset), tied together by the `runtime_checkable` `AdapterProtocol`.

Sources: [src/naughty/streams.py#L221-L270](../src/naughty/streams.py#L221-L270)

## The adapter contract

`AdapterProtocol` requires only four members — `name`, `capabilities()`, `can_provide_symbol(symbol)` and `load_backtest(plan, timeframe=..., symbols=..., start=..., end=...)` returning `AdapterDataBundle | None` [src/naughty/streams.py#L251-L270](../src/naughty/streams.py#L251-L270). `AdapterCapabilities` declares `provides_ohlcv`, the set of auxiliary streams `provides_streams`, supported `resolutions` (`"bar"` / `"tick"`), `supports_execution`, `supports_live`, `tradeable`, an optional symbol whitelist, and optional `venue_spec` / `default_fees` used for engine and fee setup [src/naughty/streams.py#L221-L234](../src/naughty/streams.py#L221-L234)

`AdapterDataBundle` carries per-symbol, per-timeframe Polars frames (`bars[symbol][timeframe]`), instrument ID mappings and specs, the `tradeable_symbols` / `reference_symbols` split, optionally synthesized `ticks`, plus `venue_spec` and `fees` [src/naughty/streams.py#L237-L248](../src/naughty/streams.py#L237-L248). The `tradeable` flag plus `reference_symbols` is what lets a cross-venue strategy compute signals on a data-only feed while executing on a perp venue.

Three optional protocols extend the base contract for live operation: `WarmupAdapterProtocol.hydrate_warmup_bulk()` for fast multi-symbol warmup hydration [src/naughty/streams.py#L273-L284](../src/naughty/streams.py#L273-L284). `LiveAuxPollerProtocol` (`live_poll_streams`, `live_poll_interval_secs`, `poll_live_aux`) for REST polling of auxiliary streams [src/naughty/streams.py#L287-L301](../src/naughty/streams.py#L287-L301) and `LiveVenueAdapter` for execution venues [src/naughty/adapters/live_venue.py#L88-L137](../src/naughty/adapters/live_venue.py#L88-L137)

Auxiliary values flowing in live/paper are delivered as `AuxStreamUpdate` custom Nautilus data (`symbol`, `ts_event`, `values`, `timeframe`), lazily registered with `register_custom_data_class` and routed under `AUX_STREAM_DATA_TYPE` [src/naughty/streams.py#L114-L134](../src/naughty/streams.py#L114-L134), [src/naughty/streams.py#L218](../src/naughty/streams.py#L218). The canonical stream names and their resample aggregations (`sum` / `last` / `mean`) live in `AUX_RESAMPLE_AGG` and `STANDARD_AUX_STREAMS` [src/naughty/streams.py#L22-L74](../src/naughty/streams.py#L22-L74)

Sources: [src/naughty/streams.py#L22-L74](../src/naughty/streams.py#L22-L74), [src/naughty/streams.py#L114-L134](../src/naughty/streams.py#L114-L134), [src/naughty/streams.py#L218-L301](../src/naughty/streams.py#L218-L301), [src/naughty/adapters/live_venue.py#L88-L137](../src/naughty/adapters/live_venue.py#L88-L137)

## Shared base infrastructure

`BaseAdapter` is the abstract implementation: it exposes `name` from `_name`, requires `capabilities()`, implements `can_provide_symbol()` against `capabilities().symbols`, and defaults `load_backtest()` to `None` [src/naughty/adapters/base.py#L804-L833](../src/naughty/adapters/base.py#L804-L833) Around it, `adapters/base.py` provides the cross-adapter toolkit: the `AdapterError` / `AdapterAuthError` / `AdapterRequestError` hierarchy [src/naughty/adapters/base.py#L53-L80](../src/naughty/adapters/base.py#L53-L80) secret loading from env or `~/.env` that never logs values (`load_env_secret`) [src/naughty/adapters/base.py#L134-L162](../src/naughty/adapters/base.py#L134-L162) the thread-safe `TokenBucket` rate limiter capped at `MAX_ALLOWED_RPS` [src/naughty/adapters/base.py#L165-L200](../src/naughty/adapters/base.py#L165-L200) normalized `LiquidationTick` / `LiquidationSide` and 1-minute liquidation bucketing [src/naughty/adapters/base.py#L82-L110](../src/naughty/adapters/base.py#L82-L110), [src/naughty/adapters/base.py#L580-L598](../src/naughty/adapters/base.py#L580-L598) causal resampling of enriched bars with Monday-anchored weekly buckets (`resample_enriched_bars`) [src/naughty/adapters/base.py#L607-L674](../src/naughty/adapters/base.py#L607-L674) and deterministic quote/trade tick synthesis for `resolution='tick'` backtests (`synthesize_ticks_from_bars`) [src/naughty/adapters/base.py#L677-L801](../src/naughty/adapters/base.py#L677-L801) HTTP pooling/retry (`PooledHttpClientMixin`, `RetryPolicy`, `request_with_retry`, `atomic_write_file`) lives in `adapters/_http.py` and WebSocket helpers in `adapters/_ws.py`.

For details, see [Adapter Base Infrastructure](./5.1-adapter-base-infrastructure.md).

Sources: [src/naughty/adapters/base.py#L53-L200](../src/naughty/adapters/base.py#L53-L200), [src/naughty/adapters/base.py#L580-L833](../src/naughty/adapters/base.py#L580-L833), [src/naughty/adapters/tradfi.py#L26-L31](../src/naughty/adapters/tradfi.py#L26-L31)

## Tradeable venues vs data-only references

Adapters fall into two roles. Tradeable venues advertise `supports_execution` / `supports_live` and additionally implement `LiveVenueAdapter` so `nt.paper()` / `nt.live()` can build Nautilus data/exec client factories and configs, or a `SandboxExecutionClientConfig` for paper trading [src/naughty/adapters/live_venue.py#L88-L144](../src/naughty/adapters/live_venue.py#L88-L144), [src/naughty/adapters/live_venue.py#L147-L184](../src/naughty/adapters/live_venue.py#L147-L184). `is_live_venue_adapter()` gates this by checking both capability flags [src/naughty/adapters/live_venue.py#L139-L144](../src/naughty/adapters/live_venue.py#L139-L144) Venue resolution is generic: `_discover_nautilus_adapter_exports()` introspects `nautilus_trader.adapters.<exchange>` using the `_EXCHANGE_MODULE_ALIASES` table (binance, bybit, okx, dydx, deribit, kraken, interactive_brokers, kalshi, polymarket, …), with per-venue default quote currencies [src/naughty/adapters/live_venue.py#L36-L71](../src/naughty/adapters/live_venue.py#L36-L71), [src/naughty/adapters/live_venue.py#L196-L198](../src/naughty/adapters/live_venue.py#L196-L198)

Data-only adapters set `tradeable=False` and their symbols land in `AdapterDataBundle.reference_symbols`, so signals can read e.g. `^VIX` while execution stays on a perp venue [src/naughty/adapters/tradfi.py#L1-L13](../src/naughty/adapters/tradfi.py#L1-L13), [src/naughty/streams.py#L244-L245](../src/naughty/streams.py#L244-L245). `is_tradfi_reference_symbol()` classifies such tickers (`^`-prefixed or containing `=F`) and is used by the venue adapters to skip them [src/naughty/adapters/base.py#L121-L123](../src/naughty/adapters/base.py#L121-L123), [src/naughty/adapters/hyperliquid.py#L48-L54](../src/naughty/adapters/hyperliquid.py#L48-L54)

Sources: [src/naughty/adapters/live_venue.py#L36-L198](../src/naughty/adapters/live_venue.py#L36-L198), [src/naughty/adapters/tradfi.py#L1-L13](../src/naughty/adapters/tradfi.py#L1-L13), [src/naughty/adapters/base.py#L121-L123](../src/naughty/adapters/base.py#L121-L123), [src/naughty/streams.py#L237-L248](../src/naughty/streams.py#L237-L248)

## Available integrations

| Adapter | Module | Role |
| --- | --- | --- |
| `Hyperliquid`, `HLEnvironment`, `HLFeePreset` | [src/naughty/adapters/hyperliquid.py#L1-L60](../src/naughty/adapters/hyperliquid.py#L1-L60) | Perp/HIP-3 venue: backtest data, paper (sandbox exec), live (native Rust data+exec clients) |
| `HyperliquidLiveTradeBarStream`, `HyperliquidTradeBarAggregator` | [src/naughty/adapters/hyperliquid_ws.py](../src/naughty/adapters/hyperliquid_ws.py) (exported at [src/naughty/adapters/__init__.py#L39-L55](../src/naughty/adapters/__init__.py#L39-L55)) | WS trade→bar synthesis for sub-minute timeframes |
| `BinanceVision`, `Binance`, `BinanceMarket` | [src/naughty/adapters/binance/adapter.py#L1-L70](../src/naughty/adapters/binance/adapter.py#L1-L70) | Public archive historical data + Nautilus Binance data/exec configs |
| `OxArchive`, `OxArchiveClient`, `OxArchiveLiveLiquidationStream` | [src/naughty/adapters/oxarchive/adapter.py#L1-L85](../src/naughty/adapters/oxarchive/adapter.py#L1-L85) | Microstructure/derivative aux streams (order flow, impact, liquidations, positioning) |
| `ParquetTradFi`, `YahooTradFi`, `TradFi` | [src/naughty/adapters/tradfi.py#L435-L615](../src/naughty/adapters/tradfi.py#L435-L615) | Data-only TradFi reference feeds (`^VIX`, `^VXN`, `NQ=F`, `QQQ`, …) |
| `LiveVenueAdapter`, `resolve_live_venue`, `list_supported_nautilus_venues` | [src/naughty/adapters/live_venue.py#L1-L144](../src/naughty/adapters/live_venue.py#L1-L144) | Generic Nautilus venue plumbing for any supported exchange |

All of the above are re-exported lazily from the package root in [src/naughty/adapters/__init__.py#L3-L137](../src/naughty/adapters/__init__.py#L3-L137)

Sources: [src/naughty/adapters/__init__.py#L3-L137](../src/naughty/adapters/__init__.py#L3-L137), [src/naughty/adapters/hyperliquid.py#L1-L60](../src/naughty/adapters/hyperliquid.py#L1-L60), [src/naughty/adapters/binance/adapter.py#L1-L70](../src/naughty/adapters/binance/adapter.py#L1-L70), [src/naughty/adapters/oxarchive/adapter.py#L1-L85](../src/naughty/adapters/oxarchive/adapter.py#L1-L85), [src/naughty/adapters/tradfi.py#L435-L615](../src/naughty/adapters/tradfi.py#L435-L615), [src/naughty/adapters/live_venue.py#L1-L144](../src/naughty/adapters/live_venue.py#L1-L144)

### Hyperliquid

The primary tradeable venue. It wraps Nautilus v2's native Rust `HyperliquidDataClient` / `HyperliquidExecutionClient` and `SandboxExecutionClient`, supplies `HYPERLIQUID_PERP` / `HYPERLIQUID_HIP3` venue presets, instrument ID mapping (`xyz:XYZ100` → `xyz:XYZ100-USD-PERP.HYPERLIQUID`) and fee presets including negative maker rebates [src/naughty/adapters/hyperliquid.py#L1-L36](../src/naughty/adapters/hyperliquid.py#L1-L36) REST asset contexts and WS subscriptions provide `oi`, `premium`, mark/oracle prices and L1 depth; helpers such as `discover_hl_universe`, `fetch_hl_listing_timestamps_ms`, `canonical_hl_coin`, `resolve_hl_instrument_id` and `is_sub_minute_timeframe` are exported from the package [src/naughty/adapters/__init__.py#L39-L55](../src/naughty/adapters/__init__.py#L39-L55)

For details, see [Hyperliquid Adapter](./5.2-hyperliquid-adapter.md).

Sources: [src/naughty/adapters/hyperliquid.py#L1-L60](../src/naughty/adapters/hyperliquid.py#L1-L60), [src/naughty/adapters/__init__.py#L39-L55](../src/naughty/adapters/__init__.py#L39-L55)

### Binance Vision

`adapters/binance/` is split into `adapter.py` (capabilities, bundle construction, Nautilus `BinanceDataClientConfig` / `BinanceExecutionClientConfig` helpers, fee presets), `cache.py` (archive key filtering, cache locks, sync and hit checks) and `parsers.py` (kline/funding CSV parsing, archive date spans, funding alignment) [src/naughty/adapters/binance/adapter.py#L13-L72](../src/naughty/adapters/binance/adapter.py#L13-L72) Public exports include `BINANCE_FEE_PRESETS`, `BINANCE_PERP_STREAMS`, `build_nautilus_binance_configs`, `canonical_binance_symbol` and `resolve_binance_instrument_id` [src/naughty/adapters/__init__.py#L21-L38](../src/naughty/adapters/__init__.py#L21-L38)

For details, see [Binance Vision Adapter](./5.3-binance-vision-adapter.md).

Sources: [src/naughty/adapters/binance/adapter.py#L1-L72](../src/naughty/adapters/binance/adapter.py#L1-L72), [src/naughty/adapters/__init__.py#L21-L38](../src/naughty/adapters/__init__.py#L21-L38)

### OxArchive microstructure

`OxArchive` is a capability-driven historical + live-warmup facade over `OxArchiveClient`, backed by a local cache (`bars_1m`, `bars_1h`, consolidated 1h/funding/OI-impact parquet files), order-book parsing in `books.py` (`parse_liq_book_snapshot`, `parse_trigger_book_snapshot`, `compute_downstream_fuel`, `compute_trigger_skew`) and a live liquidation WS stream [src/naughty/adapters/oxarchive/adapter.py#L1-L90](../src/naughty/adapters/oxarchive/adapter.py#L1-L90). It supplies the extended auxiliary stream families enumerated in `AUX_RESAMPLE_AGG` — order flow (`of_*`), impact (`impact_*`), positioning (`pos_*`), liquidation windows (`liq_*`, `maj_liq_*`), fuel/skew signals [src/naughty/streams.py#L41-L72](../src/naughty/streams.py#L41-L72) Symbols are normalized through Hyperliquid helpers, making it a natural aux companion to the HL venue [src/naughty/adapters/oxarchive/adapter.py#L32](../src/naughty/adapters/oxarchive/adapter.py#L32)

For details, see [OxArchive Microstructure Adapter](./5.4-oxarchive-microstructure-adapter.md).

Sources: [src/naughty/adapters/oxarchive/adapter.py#L1-L90](../src/naughty/adapters/oxarchive/adapter.py#L1-L90), [src/naughty/streams.py#L41-L72](../src/naughty/streams.py#L41-L72)

### TradFi reference feeds

`ParquetTradFi` reads local parquet files (resolved via `_SYMBOL_STEM_ALIASES` / `_candidate_stems`), while `YahooTradFi` fetches from the Yahoo chart endpoint with pooled HTTP, bounded retries and atomic parquet caching, plus `fetch_latest()` for live polling [src/naughty/adapters/tradfi.py#L53-L91](../src/naughty/adapters/tradfi.py#L53-L91), [src/naughty/adapters/tradfi.py#L435-L551](../src/naughty/adapters/tradfi.py#L435-L551). Both are strictly causal: daily `date` rows are stamped at 16:00 `America/New_York` converted to UTC ns, and intraday `ts_ny` opens are shifted by `+timeframe_to_ns(tf)` to the exact bar close in `_standardize_tradfi_frame` [src/naughty/adapters/tradfi.py#L110-L175](../src/naughty/adapters/tradfi.py#L110-L175). The `TradFi()` factory picks the implementation from its arguments [src/naughty/adapters/tradfi.py#L588-L615](../src/naughty/adapters/tradfi.py#L588-L615)

For details, see [TradFi Reference Adapters](./5.5-tradfi-reference-adapters.md).

Sources: [src/naughty/adapters/tradfi.py#L53-L175](../src/naughty/adapters/tradfi.py#L53-L175), [src/naughty/adapters/tradfi.py#L435-L615](../src/naughty/adapters/tradfi.py#L435-L615)
