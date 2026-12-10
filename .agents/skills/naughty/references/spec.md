# `naughty` — Unified DSL, Adapter & Live Runtime Specification (v0.8)

> Complete technical specification for `naughty` (`src/naughty/`): declarative strictly causal Python 3.15 AST (PEP 810 lazy imports), two-stage Point-in-Time (`nt.Universe`) cross-sectional selection & 0-ULP Stage-1 coarse pruning, auxiliary stream registry, pluggable adapters (`Hyperliquid`, `Binance` / `BinanceVision`, `OxArchive`, `ParquetTradFi` / `YahooTradFi`), Rust-backed `nautilus_trader.indicators` & `nautilus_trader.analysis` tearsheets, dynamic/tiered fee models, multi-sleeve vol-targeting composition, statistical validation suite, and NautilusTrader v2 `LiveNode` paper/signal-feed/live execution with SQLite WAL ledger & systemd services.

---

## 1. Core Design Invariants

1. **Zero Implicit State Machines & Hardened OMS:** Every AST node, strategy spec, adapter capability descriptor, lifecycle FSM transition, and live session result is an immutable frozen dataclass (`slots=True`), `frozendict`, or explicit algebraic sum type. Mode A/B OMS executors enforce runtime invariants (`src/naughty/compiler/invariants.py`, O(1) Mode B checks) and exact `Decimal` quantization to prevent closing dust.
2. **Strict Causality (Zero Lookahead):**
   - Higher timeframes (`.tf("4h")`) step exclusively on closed bars; `.tf()` is strictly `>= base_timeframe`.
   - Lag operator `.lag(n)` requires `n >= 1`.
   - `OxArchive` uses native `>=1h` (`can_use_1h_fast_path` / consolidated `hl_1h_all.parquet` cache) and `1m` server-side endpoints (`candles`/`liquidations/volume`/`orders/flow`) when neither L1 book sizes nor taker split are requested, falling back to raw L1 orderbook (`snap_ts_ms <= bar_close_ms`) + `crossed=True` `(trade_id, order_id)`-deduped trades; raw `/openinterest` & `/funding` snapshot endpoints omit `?interval=`. Causal liquidation/trigger book reductions (`oxarchive/books.py`) strictly align `snap_ts_ms <= bar_close_ms`.
   - `Binance` / `BinanceVision` shifts open-timestamped `data.binance.vision` klines to close timestamps (`open + bar_duration`, UTC ns) and snaps 4h/8h `fundingRate` `calc_time` to exact minute boundaries into `funding_settlement` (sum-aggregated on resample) and causally forward-filled `funding` (`snap_ts <= bar_close`).
   - `ParquetTradFi` / `YahooTradFi` stamp daily closes at `16:00 America/New_York` (UTC ns) and intraday bars at `open + bar_duration` (UTC ns), and backward-align causally (`ref_ts <= bar_ts`) onto finer base timeframes.
3. **Single Unified AST Across All Venues & Resolutions:** Microstructure (`buy_vol`, `sell_vol`, `spread`, `l1_depth_usd`), derivatives (`oi`, `premium`, `funding`, `liq_*`, extended positioning/order-flow/impact/book streams), cross-venue reference feeds (`^VIX`, `^VXN`, `NQ=F`, `QQQ`), and `bar` vs `tick` vs sub-minute `< 1m` live execution all compile through the exact same `nt.Strategy` -> `CompiledTape` -> `NaughtyStrategy` pipeline.
4. **Native NautilusTrader v2 Rust Backing & Python 3.15 Lazy Hygiene:** Wraps Nautilus v2's compiled Rust `nautilus_trader.indicators` (`sma`, `ema`, `rma`, `wma`, `dema`, `hma`, `kama`, `bbands`, `sum_`, `atr`, `keltner`, `donchian`, `adx`), guarded O(1) Welford + shifted-resync rolling stats (`std`, `zscore`, `ret_vol`, `rolling_beta`), `nautilus_trader.analysis` (`PortfolioAnalyzer` + Plotly `create_tearsheet`), `ParquetDataCatalog` Arrow IPC pushdown, `nautilus_trader.adapters.hyperliquid`, and `nautilus_trader.adapters.sandbox`. PEP 810 `lazy import` ensures `import naughty` does not eagerly import `nautilus_trader`, `polars`, or `pyarrow`.
5. **Safe Credential Hygiene:** API keys (`0XA_API_KEY`, `OXA_API_KEY`, `OXARCHIVE_API_KEY`), bearer tokens (`NAUGHTY_SIGNAL_AUTH_TOKEN`), and private keys (`HL_PRIVATE_KEY`, `HYPERLIQUID_PRIVATE_KEY`) are lazy-loaded from env or `~/.env` only when needed, never logged, never embedded in import tokens or systemd unit files, and redacted in `__repr__`.

---

## 2. Module Layout (`src/naughty/`)

| Module | Responsibility |
| :--- | :--- |
| `streams.py` | Auxiliary stream registry (`stream()`, standard & extended stream leaves, `AUX_RESAMPLE_AGG`), `AuxStreamUpdate` (lazy `pyarrow` / deferred `register_custom_data_class`), `AdapterCapabilities`, `AdapterDataBundle`, `AdapterProtocol`, `WarmupAdapterProtocol`, `LiveAuxPollerProtocol`. |
| `expr/` | Immutable typed AST (`Expr[float]`, `Expr[bool]`), `BarStateExpr` (`listing_age()`, `stale_bars()`, `active_age()`), `CooldownExpr`, `ValueWhenExpr` / `value_when()`, `SessionClockExpr` / `in_session(...)`, `SessionRangeNode` / `session_range(...)`, `hold(...)`, `when(...)`, `all_of`/`any_of`/`not_`, `bps()`, `parse_wall_duration_ns()`, `resolve_ffill_limit()`, scoping (`.on()`, `.tf()`, `.lag()`, `.cooldown()`, `.value_when()`). |
| `ta/` | Functional & fluent TA suite backed by Nautilus Rust indicators (`sma`, `ema`, `ewma`, `rma`, `wma`, `dema`, `hma`, `kama`, `vwma`, `bbands`, `std`, `atr`, `keltner`, `donchian`, `rsi`, `adx`, `median`, `sum_`, `ret`, `ret_vol`, `zscore`, `rolling_beta`), masked rolling stats (`masked_mean`, `masked_sum`, `masked_std`, `masked_max`, `masked_min`, `weekday_mask`), plus `@indicator(window=..., warmup=None, *, min_periods=None)` & checkpointable `StreamingUdf`. |
| `cs.py` | Two-stage universe-masked cross-sectional operators with optional per-operator `where=` (`.cs.rank`, `.cs.zscore`, `.cs.demean`, `.cs.winsorize`, `.cs.top`, `.cs.bottom`, `.cs.scale`, `.cs.neutralize`, `.cs.long_short`, `.cs.sum`, `.cs.mean`). |
| `portfolio.py` | Stateful Mode B `PortfolioModel` protocol (`BarSnapshot`, `BarHistoryEntry`, `PortfolioContext` with `universe_where_slot`-intersected `active_mask`), gap-flushing `CausalBarRollup` (`.ingest`, `.ingest_all`, `.flush_pending`), frozen `SleeveSpec`, `CompositePortfolioModel`, and `SleeveAllocator` / `EwmaVolTargetConfig` / `EwmaVolTargetAllocator`. |
| `funding.py` | Explicit perpetual funding accounting (`FundingLedgerFSM`, `PerpFundingModule`, `resolve_funding_settlement_rates` for causal sub-hourly `:00` / explicit `funding_settlement` schedules). |
| `strategy/` | Frozen `Strategy` (with typed `.compile(..., ffill_limit=..., stale_position=...) -> NaughtyStrategy`), `StrategyTemplate` (`@nt.strategy`, `Range`, `Choice`), Stage-1 `Universe` (`UniverseSpec`, `UniverseDropPolicy`, `Universe.top_k`, `Universe.bottom_k`, `UniverseSelectExpr`, `SlotSpec.uni_mask_slot`), Mode A (`.universe`, `.long`/`.short`, `.entry_conflict`, `.size`, shared or directional `.stop_loss`/`.take_profit`/`.max_hold`, `.trailing_stop`, `.scale_out`, `.session_flatten`), Mode B (`.universe`, `.weights`), `.use(*adapters)`, `.resolution(...)`, `StalePositionPolicy`, and static `strat.inspect(...) -> StrategyPlan`. |
| `compiler/` | Two-stage DAG toposort + `uni_mask_slot`-scoped CSE, flat NumPy `CompiledTape` (`_UniverseSelectExec`, O(1) `_CooldownExec`, `_ValueWhenExec`, `_SessionRangeExec`, bar-freshness/seasoning `BarStateExpr`, expanding `StreamingUdf`), vectorized batch `precompute` (`actual_arr` fast barrier), `BarrierFSM`, Mode A `LifecycleFSM` (universe `on_drop` & `ENTRY_WORKING` drop-cancellation, OCO straddle entries, `OrderFactory.bracket` / `ContingencyType.OUO`, 2-leg scale-out, directional risk & dynamic TP/SL), Mode B `RebalancerFSM` (immediate `check_stale_flattens`, `stale_position`, exact `Decimal` quantization), runtime OMS `invariants.py`, `NaughtyStrategy` (`on_save`/`on_load`, `naughty_set_stage1_universe_override`). |
| `runner/` | `nt.run(...)`, `nt.sweep(...)` (with `ParquetDataCatalog` Arrow IPC pushdown, out-of-window 0-bar symbol pruning, 0-ULP Stage-1 coarse universe pruning & `stage1_universe_overrides`, causal `[start, end]` / `duration` window slicing on explicit `data=`, and structural adapter deduplication), `PRESET_VENUES`, `Fees` (negative maker rebates, `include_spread`, `stop_slip_offset`, `max_spread_bps`), `TieredFeeModel` / `TieredFeeConfig` / `FeeTierMode`, `BacktestResult` (equity RTH vs crypto 24/7 annualization, `.summary`, `.diagnose`, `.stats`, `.monthly`, `.trades`, `.equity_curve`, `.watched`, `.tearsheet`, Layer-1 validation methods). |
| `adapters/` | `base.py` (causal alignment, dedup, resampling, tick synthesis), `_ws.py` (shared reconnectable WS base), `oxarchive/` (`OxArchive` with delisted-inclusive `discover_symbols()`, `OxArchiveClient`, `OxArchiveLiveLiquidationStream`, `books.py` causal book reductions, consolidated 1h `cache.py`), `binance/` (`Binance` / `BinanceVision` with S3 `CommonPrefixes` historical `discover_symbols()` & `quote_vol`, `BINANCE_FEE_PRESETS`, `build_nautilus_binance_configs`), `hyperliquid.py` (`Hyperliquid`, fee presets, native WS + bulk REST `fetch_all_asset_ctxs`, `discover_hl_universe(..., include_delisted=...)`, `fetch_hl_listing_timestamps_ms`), `hyperliquid_ws.py` (`HyperliquidLiveTradeBarStream`, `HyperliquidTradeBarAggregator`, `SynthesizedBar`, `is_sub_minute_timeframe`), `tradfi.py` (`ParquetTradFi`, `YahooTradFi`, `TradFi`). |
| `live/` | `nt.paper(...)`, `nt.signal_feed(...)`, `nt.live(...)` (with automatic dynamic-universe perp discovery & coarsest-to-finest multi-TF warmup hydration), `LiveResult`, `LiveSubscriptionPlan`, `DataActor` `_LiveAuxBridgeActor`/`_LiveAuxBridgeStrategy`, `TradeGwSignalFeed` / `SignalFeedProtocol` (`feed.py`), SQLite WAL `LiveLedger` / `LiveLedgerReader` (`ledger.py`), ANSI/CSV `report.py`, `systemd --user` `service.py` (`RunManifest`, `RunStatus`), `StateDirLock`, `StateDirLockError`, `load_live_state(...)`, `ParityReport`, `verify_parity(...)`. |
| `validation/` | Pure Python 3.15 + NumPy statistical validation & overfitting suite: Layer-1 `stats.py` (PSR, DSR, effective trials, Politis–Romano stationary/circular block bootstrap + Carver left-tail, trade MC, LOBO stability, BLAS CSCV/PBO, parameter plateau), `permute.py` (Masters single/multi-asset OHLCV log-return permutation), and Layer-2 `runner.py` (`mcpt`, `walk_forward`, `stress_test`). |
| `cli.py` | `naughty` CLI (`init`, `backtest`, `run dry\|paper\|signal-feed\|live`, `stop`, `report`) with `--duration`, `--service`, `FEE_MODEL`/`build_fee_model` auto-discovery, and bundled project & skill templates. |

---

## 3. Auxiliary Stream Registry & Unit Conventions

Standard pre-defined stream leaves (available via `from naughty.streams import ...` and `nt.*`):

| Stream Leaf | Unit / Scale | Resample Aggregation (`1m -> Nm`) | Typical Source |
| :--- | :--- | :--- | :--- |
| `oi` | Native coin units | `last` | `OxArchive`, `Hyperliquid` (`metaAndAssetCtxs`) |
| `premium` | Decimal ratio (`0.0005` = +5 bps) | `last` | `OxArchive`, `Hyperliquid` (`(mark - oracle) / oracle`) |
| `funding` | Decimal rate | `last` | `OxArchive`, `Hyperliquid` (`FundingRateUpdate`) |
| `oracle_px`, `mark_px` | Quote price | `last` | `OxArchive`, `Hyperliquid` (`IndexPriceUpdate` / `MarkPriceUpdate`) |
| `spread` | Quote points (`ask - bid`) | `last` | `OxArchive`, `Hyperliquid` (`QuoteTick`) |
| `bid_sz`, `ask_sz` | Native unscaled coin units | `last` | `OxArchive`, `Hyperliquid` (`QuoteTick`) |
| `l1_depth_usd` | USD (`(bid_sz + ask_sz) * close`) | `last` | `OxArchive`, `Hyperliquid` (`QuoteTick`) |
| `buy_vol`, `sell_vol` | Native coin volume | `sum` | `OxArchive`, `Hyperliquid` (`TradeTick`) |
| `liq_buy_usd`, `liq_sell_usd` | USD notional | `sum` | `OxArchive` |
| `force_cancels` | Non-negative count | `sum` | `OxArchive` (`/orders/{sym}/flow?interval=1m`) |

`AUX_RESAMPLE_AGG` also maps `"funding_settlement"` and `"quote_vol"` to `"sum"`, plus extended 0xArchive / Hyperliquid streams:
- **Impact & mid pricing (`last`):** `mid_px`, `impact_bid`, `impact_ask`, `impact_spread_bps` (bps).
- **Positioning & breadth (`last`):** `venue_is_hip3`, `pos_long_entry`, `pos_short_entry`, `pos_long_t10`, `pos_short_t10`, `pos_degraded`, `oi_one_side_usd`, `liq_long_24h_usd`, `liq_short_24h_usd`, `vwap_breadth_pct`.
- **Causal book reductions (`last`, `oxarchive/books.py`):** `s2_fuel_up_usd`, `s2_fuel_dn_usd` (downstream liquidation fuel in ±1.5% band), `s3_trigger_skew_2pct` (pending trigger skew in ±2.0% band).
- **Order-flow & 15m majors liquidations (`sum`):** `of_limit_placed`, `of_canceled`, `of_filled`, `of_force_canceled`, `of_triggered`, `maj_liq_long_15m_usd`, `maj_liq_short_15m_usd`.

Custom auxiliary streams are created with `nt.stream("custom_col")` (supports subscripting `nt.stream("custom_col")["SYM"]`, `.lag(n)`, `.tf(...)`, `.on("SYM")`, `.cs.*`). `AuxStreamUpdate` defers `register_custom_data_class` until first use and loads `pyarrow` lazily only on Arrow encoding/decoding.

---

## 4. Pluggable Adapter Protocol & Capability Inspection

### `AdapterProtocol`
Every adapter passed to `strat.use(*adapters)` implements:
- `name: str`
- `capabilities() -> AdapterCapabilities`: declares `provides_ohlcv`, `provides_streams`, `resolutions` (`{"bar"}` or `{"bar", "tick"}`), `supports_execution`, `supports_live`, `tradeable` (`False` for data-only reference adapters), `symbols`, `venue_spec`, `default_fees`.
- `can_provide_symbol(symbol: str) -> bool`
- `load_backtest(plan, *, timeframe, symbols=None, start=None, end=None) -> AdapterDataBundle | None`

### Static Inspection (`strat.inspect(timeframe=..., instruments=...) -> StrategyPlan`)
`StrategyPlan` exposes:
- `traded_symbols: tuple[str, ...]` — symbols eligible for order routing.
- `reference_symbols: tuple[str, ...]` — non-tradeable symbols referenced via `field["SYM"]` / `.on("SYM")` or served by `tradeable=False` adapters (`ParquetTradFi` / `YahooTradFi`).
- `required_streams: frozenset[str]` — exact set of auxiliary streams referenced anywhere in the AST.
- `min_resolution: Literal["bar", "tick"]` — `"bar"` by default; automatically `"tick"` if `.resolution("tick")` or resting `Order.limit(post_only=True)` is used.
- `adapter_names: tuple[str, ...]` — attached adapter names.
- `universe_spec: Universe` & `universe_where_slot: int | None` — resolved Stage-1 PIT universe configuration and compiled boolean mask slot (with per-slot `SlotSpec.uni_mask_slot: int | None`).
- `timeframes`, `warmup_by_tf`, `warnings`.

When adapters are attached via `.use(...)`, if a strategy references an auxiliary stream (e.g. `oi` or `premium`) or requests `"tick"` resolution and NO attached adapter provides it, `strat.inspect(...)` raises `CompilationError` with an actionable message naming the missing capability and recommended adapters. When zero adapters are attached (e.g. raw DataFrame `data=` mode) and `required_streams` is non-empty, `strat.inspect(...)` emits a reminder in `plan.warnings`.

### Built-In Adapters
1. **`Hyperliquid(hip3=True, environment="mainnet", fee_preset="retail_tt", *, dex="xyz", symbols=None, private_key=None, account_address=None, vault_address=None, poll_asset_ctx_secs=2.0)`**
   - Fee presets:
     - `"retail_tt"`: `maker=bps(0.90), taker=bps(0.90), include_spread=True, stop_slip_offset=1.0`
     - `"median_tt"`: `maker=bps(0.80), taker=bps(0.80), include_spread=True, stop_slip_offset=1.0`
     - `"conserv_tm"`: `maker=-bps(0.01), taker=bps(0.90), include_spread=True, stop_slip_offset=1.0` (negative maker rebate)
     - `"vip_tt"`: `maker=bps(0.35), taker=bps(0.35), include_spread=True, stop_slip_offset=1.0`
   - Resolves `"xyz:XYZ100"` -> `"xyz:XYZ100-USD-PERP.HYPERLIQUID"` and `"BTC"` -> `"BTC-USD-PERP.HYPERLIQUID"`.
   - Supplies Nautilus v2 `HyperliquidDataClientConfig` (via `build_data_client_config(...)` exposing timeout, `stale_stream_recovery_enabled`, `book_feed`, `proxy_url`), `SandboxExecutionClientConfig`, `HyperliquidExecutionClientConfig` (via `build_live_exec_config(...)` exposing `max_retries`, `market_order_slippage_bps`, `normalize_prices`, `include_builder_attribution`, `scheduled_cancel_timeout_secs`, `proxy_url`), native Rust WS `HyperliquidAllDexsAssetCtxs` / `HyperliquidOpenInterest`, and bulk REST `fetch_all_asset_ctxs(...)` implementing `LiveAuxPollerProtocol` for `mid_px`, `impact_bid`, `impact_ask`, `impact_spread_bps`.
   - Sub-minute (`< 1m`, e.g. `5s`) trade-bar synthesis (`naughty.adapters.hyperliquid_ws`): `is_sub_minute_timeframe(tf)`, `HyperliquidTradeBarAggregator(timeframe)` (strictly causal UTC `[bucket_start, bucket_end)` trade aggregation stamped at `bucket_end_ns`), `SynthesizedBar(coin, ts_event, open, high, low, close, volume, quote_vol, buy_vol, sell_vol, trade_count)`, and `HyperliquidLiveTradeBarStream` (exposed via `Hyperliquid.build_trade_bar_stream(...)`, automatically activated in `nt.paper()` / `nt.live()` when `is_sub_minute_timeframe(timeframe)`).
   - Universe & listing discovery (also exported in `naughty.adapters` as `discover_hl_universe` & `fetch_hl_listing_timestamps_ms`):
     - `Hyperliquid.discover_universe(*, top_n=None, min_day_ntl_vlm=0.0, include_hip3=None, include_delisted=False, exclude=(), transport=None, client=None, timeout=20.0) -> list[str]`: queries `metaAndAssetCtxs` (plus HIP-3 dex if enabled), skips `isDelisted` unless `include_delisted=True`, filters `dayNtlVlm >= min_day_ntl_vlm`, sorts `(-dayNtlVlm, coin)`, slices `top_n`.
     - `Hyperliquid.fetch_listing_timestamps_ms(coins, *, cache_path=None, transport=None, client=None, timeout=20.0) -> dict[str, int]`: queries `candleSnapshot` (`1d`, `startTime=0`) for uncached coins to find earliest candle open timestamp (UTC ms) and atomically updates `cache_path` via temp file + `fsync` + `os.replace`.
2. **`OxArchive(api_key=None, cache_dir=None, legacy_nq_dir=None, *, bars_dir=None, deriv_dir=None, symbols=None, max_rps=42.0, poll_interval_secs=60.0)`**
   - Reads local cache (`legacy_nq_dir` automatically unscales legacy `NQ_*.parquet` `bid_sz`/`ask_sz` by `1/1000` and aligns `deriv_*.parquet`; consolidated `1h` archives `hl_1h_all.parquet` via `has_consolidated_1h_cache` / `load_consolidated_1h_cache`) or fetches via rate-limited (`<= 42 req/s`) 0xArchive REST with native `>=1h` (`can_use_1h_fast_path`) and `1m` fast paths.
   - Historical PIT symbol discovery (`OxArchive.discover_symbols() -> tuple[str, ...]`): discovers all historical symbols—including delisted and late-listed coins—across explicit `self._symbols`, consolidated `hl_1h_all.parquet`, and cached per-symbol Parquets under `cache_dir`. Automatically invoked by `OxArchive.load_backtest` on dynamic/CS universe plans when `symbols=None` (honoring `plan.universe_spec.exclude` and skipping symbols with zero bars overlapping `[start, end]`, while falling back to `["xyz:XYZ100"]` strictly when neither explicit symbols nor local cache/catalog exists).
   - Capability-driven: only loads derivative / extended barbell streams if `required_streams` uses them; when `min_resolution == "tick"`, also emits Nautilus `QuoteTick` + `TradeTick` streams into `BacktestEngine`.
   - Implements `LiveAuxPollerProtocol` (`live_poll_streams()`, `poll_live_aux(...)`, `live_poll_interval_secs(...)`) for live REST polling of extended barbell, positioning, order-flow, and book streams in `nt.paper()` / `nt.live()`.
   - Live liquidation streaming (`OXARCHIVE_LIVE_STREAMS = frozenset({"liq_buy_usd", "liq_sell_usd"})`, `supports_live=True`):
     - Frozen `LiquidationTick(ts_ms: int, coin: str, side: Literal["long", "short"], usd: float)`: `side == "short"` maps to forced buy (`liq_buy_usd`), `side == "long"` maps to forced sell (`liq_sell_usd`), matching `aggregate_liquidations_1m`.
     - `OxArchiveClient.fetch_liquidations_window(coin, start_ms, end_ms) -> list[LiquidationTick]`.
     - `OxArchiveLiveLiquidationStream(symbols, *, api_key=None, max_symbols_per_ws=10, ws_url=OXARCHIVE_WS_URL, on_tick=None, on_status=None, ws_connect=None, ...)`: thread-safe WebSocket streamer over `wss://api.0xarchive.io/ws` chunking `<= max_symbols_per_ws` symbols per connection, exponential reconnect backoff, `start()`/`stop()`/`drain()`/`push()`, and redacted API keys in `__repr__` & error callbacks.
   - Exposes `hydrate_warmup(symbol, *, lookback_minutes=90, timeframe="1m")`, pooled multi-symbol `hydrate_warmup_bulk(symbols, *, timeframe, lookback_bars, required_streams=...)` (sharing venue-wide `vwap_breadth_pct` fetches), and `build_liquidation_stream(symbols, ...)` for live/paper warmup and liquidation streaming.
3. **`Binance(market="usdm"|"coinm"|"spot", cache_dir=None, *, fees=None, fee_preset=None, include_funding=True, include_daily=False, symbols=None, ...)`** (aliased `BinanceVision`)
   - Downloads free `data.binance.vision` monthly/daily klines (shifting open timestamps to close timestamps) and 4h/8h perpetual `fundingRate` archives into an atomic offline Parquet cache.
   - Exposes `"quote_vol"` (`nt.stream("quote_vol")`) in `capabilities().provides_streams` across `usdm`, `coinm`, and `spot` by parsing kline `quote_asset_volume` (column 7), summing causally during `resample_binance_bars`, and backward-compatibly aligning legacy 6-column cached Parquets.
   - Historical PIT symbol discovery (`Binance.discover_symbols(*, refresh=False) -> tuple[str, ...]`): paginates `data.binance.vision` S3 `CommonPrefixes` XML listings (`delimiter=/`, `<IsTruncated>` / `<NextMarker>` / `marker=`) over monthly (and optional daily) kline prefixes to discover the full historical catalog including delisted pairs, backed by an atomic 24h TTL `catalog_symbols.json` cache and offline local cached-kline fallback (`discover_cached_kline_symbols`). Automatically invoked by `Binance.load_backtest` on dynamic/CS universe plans when `symbols=None`, filtering `plan.universe_spec.exclude` and skipping symbols with zero bars in `[start, end]` (skipping redundant funding sync on empty windows).
   - Emits both `funding_settlement` (snapped to exact minute boundaries for `PerpFundingModule`) and causally forward-filled `funding` (for DSL guards).
   - Resolves Nautilus `InstrumentId`s as `<SYM>-PERP.BINANCE` (`usdm`) and `<SYM>.BINANCE` (`spot` and `coinm`).
   - Exposes `BINANCE_FEE_PRESETS` (including `"tradfi_perp"` at 0/4 bps) and zero-key `build_nautilus_binance_configs(..., spot_market_data_mode=..., use_usdm_raw_trades=..., futures_leverages=..., futures_margin_types=...)` (`BinanceClientConfigs` NamedTuple; automatically sets `spot_market_data_mode=Json` when `us=True` on spot).
4. **`ParquetTradFi(dir_or_map, *, symbols=None, default_tf="1d")` / `YahooTradFi(symbols, *, cache_dir=None, interval="1d")` / `TradFi(...)`**
   - Always `tradeable=False`.
   - Directory auto-discovery maps `^VIX` <-> `vix_1d.parquet`, `^VXN` <-> `vxn_1d.parquet`, `NQ=F` <-> `nqf_1h.parquet` / `nqf_1d.parquet`, `QQQ` <-> `qqq_1h.parquet` / `qqq_1d.parquet`, `^NDX` <-> `ndx_1d.parquet`, `^IRX` <-> `irx_1d.parquet`.

---

## 5. Session Clock, Mode A Exits & TA Suite

### DST-Aware Session Clock, Session Ranges & `value_when`
- `nt.in_session(tz="America/New_York", start="17:00", end="09:24", *, exclude=("02:00-05:00",), exclude_dates=(), exclude_month_days=(), sunday_start="18:00", skip_half_hour=False, weekdays=None) -> Expr[bool]`
  - Evaluates causally from each bar's UTC `ts_event` converted to `ZoneInfo(tz)`.
  - Overnight windows (`start > end`, e.g. `17:00` -> `09:24`) wrap cleanly across midnight.
  - `exclude` accepts strings (`"02:00-05:00"`) or tuples (`("02:00", "05:00")`); `exclude_dates` excludes exact local dates (`"YYYY-MM-DD"` / `date`); `exclude_month_days` excludes recurring annual holidays (`"MM-DD"` / `(month, day)`).
  - `sunday_start="18:00"` excludes Sunday bars prior to `18:00` local time; `skip_half_hour=True` excludes bars whose local minute is `:00` or `:30`.
- `nt.session_range(tz, start, end, *, weekdays=None, high_expr=None, low_expr=None) -> SessionRangeOutput(high, low, mid, width)`:
  - Accumulates causal running highs/lows over inclusive close-timestamp bounds `[start, end]`, resetting on each new session (including overnight wraps—where `weekdays` filters on the session anchor weekday—and DST transitions) and holding completed range values between sessions. Fully checkpointed across `on_save()`/`on_load()`.
- `expr.value_when(cond, *, reset=None)` / `nt.value_when(source, when, *, reset=None)`:
  - O(1) strictly causal float latch initialized to `NaN`; on same-bar conflict (`when[t]` and `reset[t]` both True), `reset` clears first and a finite `source[t]` latches immediately.
- `strat.session_flatten("09:30", tz="America/New_York")` forces a clean market flatten at the session bell.

### Mode A Sizing, Directional Risk, OCO Entries, Dynamic TP & 2-Leg Scale-Out
- `.size(pct_equity=..., risk_pct=..., equal_weight=..., qty=...)`: `qty=` sizes fixed contract/coin units (e.g. `qty=20.0`).
- `.entry_conflict("skip"|"oco")`: `"oco"` submits a paired `ContingencyType.OCO` resting buy + sell entry straddle when both `long.enter` and `short.enter` trigger on the same flat bar (requires non-market entries on both sides and `sl_anchor="fill_price"`; first fill cancels the sibling; unfilled leg expiry/rejection also cancels the sibling identically across backtest and live).
- `.stop_loss(pct=|offset=|at=|long=|short=|long_pct=|short_pct=|long_offset=|short_offset=|long_at=|short_at=..., sl_anchor="fill_price"|"limit_price")` (Mode A supports shared or directional per-side rules; Mode B supports shared only).
- `.take_profit(pct=|offset=|at=|long=|short=|long_pct=|short_pct=|long_offset=|short_offset=|long_at=|short_at=..., dynamic=False)`: `dynamic=True` re-evaluates the TP expression on each bar while open.
- `.stop_loss(..., dynamic=False)`: `dynamic=True` (Mode A, `sl_anchor="fill_price"`, incompatible with `.scale_out`) re-evaluates the SL expression at each bar close while open and submits/modifies a resting reduce-only `StopMarketOrder` at the resolved level (closing at market if the close has already breached it), so it fills intrabar at the stop or the gap open. A non-finite level at entry enters without a stop; a non-finite level later keeps the last resting stop. `at=` levels may cross the entry price (profit-locking ratchets); `pct=`/`offset=` stay on the adverse side of the average entry.
- `.max_hold(duration=None, *, long=None, short=None)`: supports shared or directional long/short hold limits.
- `.scale_out(fraction=0.5, *, target=None, long_target=None, short_target=None, pct=None, offset=None, at=None, be_trigger=None, long_be_trigger=None, short_be_trigger=None, be_offset=0.0, runner_target=None, long_runner_target=None, short_runner_target=None, runner_max_hold=None)`:
  - Exits `fraction` (e.g. `0.5`) at core `target` (or side-specific `long_target`/`short_target`), ratchets the runner stop to `entry +/- be_offset` once price crosses `be_trigger` (or `long_be_trigger`/`short_be_trigger`), and exits the remaining `1 - fraction` runner at `runner_target` (or `long_runner_target`/`short_runner_target`), ratcheted stop, or `runner_max_hold`.
  - Directional kwargs (`long_target`/`short_target`, `long_be_trigger`/`short_be_trigger`, `long_runner_target`/`short_runner_target`) are mutually exclusive with their symmetric counterparts (`target`/`pct`/`offset`/`at`, `be_trigger`, `runner_target`) and compile to separate slots selected automatically from the open position's side (`OrderSide.BUY` vs `OrderSide.SELL`) without requiring `nt.hold(...)`.

### Complete TA Suite (`naughty.ta` & `Expr.*`)
- **Moving Averages (Rust-backed where native in Nautilus):** `sma(x, n)`, `ema(x, n)`, `ewma(x, *, alpha=None, span=None, halflife=None, com=None)`, `rma(x, n)`, `wma(x, n)`, `dema(x, n)`, `hma(x, n)`, `kama(x, n)`, `vwma(price, n)`.
- **Volatility & Channels:**
  - `bbands(x, period=20, k=2.0, *, ddof=1, ma="sma"|"ema")`: returns 4-tuple `BBandsOutput(upper, mid, lower, width)` with properties `.middle` (alias for `.mid`) and `.pct_b`; **prefer attribute access** (`bb = bbands(...); mean, upper, lower = bb.middle, bb.upper, bb.lower`) rather than 3-tuple unpacking.
  - `std(x, period, *, ddof=1)`
  - `atr(period=14, *, method="wilder"|"sma"|"ema")` (Rust `AverageTrueRange`)
  - `keltner(period=20, mult=2.0, atr_period=14)` (Rust `KeltnerChannel`)
  - `donchian(period=20)` (Rust `DonchianChannel`)
- **Rolling Reducers, Masked Stats & Oscillators:** `median(x, n)` / `.median(n)`, `sum_(x, n)` / `.sum(n)`, `rsi(14)`, `adx(14)`, `ret(n)`, `ret_vol(n)`, `zscore(n)`, `rolling_beta(other, n)`, plus `masked_mean`, `masked_sum`, `masked_std`, `masked_max`, `masked_min` (`source, where, period, *, lookback=None`; bounded `lookback` calendar-bar ring buffer defaults to `max(period * 2, period + 14)`—pass larger `lookback=` for sparse `<50%` masks, and note `plan.warmup_by_tf` reports `period` bars) and `weekday_mask(tz="UTC", *, closed_bar=True)` (`closed_bar=True` requires `tz="UTC"` for `00:00Z`-closing `.tf("1d")` bars; use `closed_bar=False` for intraday or non-UTC bars).
- **Causal Cooldown (`CooldownExpr`):**
  - `expr.cooldown(bars)` or `nt.cooldown(source, bars)` on any `Expr[bool]` with `bars >= 1` (`int`, not `bool`).
  - Greedy non-retriggering refractory window in O(1) per bar (`_CooldownExec` in `CompiledTape`): fires `True` at step `t` when `source` is valid `True` and `t - last_fired >= bars` (`last_fired` initialized to `-1_000_000_000`), suppresses `t+1 .. t+bars-1` to `False`, and re-arms at `t+bars`. `intrinsic_warmup() == 0` (so `warmup == source.warmup`). Full `.on()`, `.tf()`, `.lag()`, CSE, `reset()`, and `on_save()`/`on_load()` serialization.
- **Expanding-Window Custom UDFs (`@nt.indicator`):**
  - `@nt.indicator(window=W, warmup=None, *, min_periods=None)` wraps any pure NumPy callable into a causal `UdfIndicator` / `UdfExpr` / `StreamingUdf`.
  - When `min_periods is None`, preserves legacy behavior (`warmup` defaults to `window` and `warmup >= window` is enforced).
  - When `min_periods` is specified, validates `1 <= resolved_min_periods <= resolved_window`, sets effective warmup to `max(resolved_min_periods, resolved_warmup)` (or `resolved_min_periods` if `warmup is None`), invokes the UDF once `valid_count >= min_periods` with zero-copy read-only causal prefix slices of length `min(valid_count, resolved_window)`, and serializes ring-buffer state via `on_save()`/`on_load()`.
- **Cross-Sectional Masking, Factor Neutralization, Disjoint `long_short` & Seasoning (`cs.py`, `expr/`):**
  - Every `.cs.*` operator (`rank`, `zscore`, `demean`, `winsorize`, `top`, `bottom`, `scale`, `neutralize`, `long_short`, `sum`, `mean`) accepts an optional per-operator `where: Expr[bool] | None = None` mask intersected with the slot's stage universe mask (`SlotSpec.uni_mask_slot`).
  - `.cs.neutralize(factor, *, gross=None, max_abs=None, where=None)` projects out `factor` (`dot(w, factor) == 0`) with optional waterfill/bisection per-name cap `max_abs` and target gross exposure `gross`.
  - `.cs.long_short(*, top=None, bottom=None, sides="both"|"long"|"short", gross=1.0, max_abs=None, weight_by=None, where=None)` builds tie-safe disjoint cross-sectional portfolios with symmetric `max_abs` waterfill capping (see Section 6).
  - `nt.listing_age(symbol=None)` emits strictly monotonic elapsed days `(ts_event - first_valid_ts_ns) / 86_400e9` since first finite bar (`NaN` pre-listing; never resets on gaps); `nt.stale_bars(symbol=None)` emits consecutive forward-filled bars (`0.0` fresh, `1.0+` ffilled, `NaN` stale/absent); `nt.active_age(symbol=None)` emits contiguous finite active bars (`1.0, 2.0, ...`) and resets to `0.0` on gaps.
  - `ffill_limit` (`FfillLimitInput = int | str | None`, resolved via `nt.resolve_ffill_limit(ffill_limit, timeframe)`) accepts integer bar counts or wall-clock duration strings (`"1h"`, `"30m"`, `"90s"` -> `ceil(duration_ns / tf_ns)` bars). Mode B `stale_position: StalePositionPolicy = "flatten" | "hold"` controls whether symbols stale beyond `ffill_limit` flatten open positions (`"flatten"`, default) or hold without submitting orders (`"hold"`).

---

## 6. Point-in-Time (PIT) Universe & Cross-Sectional Portfolio Architecture

### 6.1 `nt.Universe`, Two-Stage `.cs` DAG & `_UniverseSelectExec` (`strategy/`, `compiler/`)
- **Specification (`src/naughty/strategy/specs.py`):**
  - Frozen `Universe` (`UniverseSpec = Universe`, `UniverseDropPolicy = Literal["hold", "exit"]`, plus typed `Universe.top_k(k, /, *, by=..., ...)` and `Universe.bottom_k(k, /, *, by=..., ...)`):
    - `where: Expr[bool] | None = None`, `by: Expr[float] | None = None`, `top: int | None = None`, `bottom: int | None = None` (`top` and `bottom` mutually exclusive; either requires `by=Expr[float]`).
    - `every: str | None = None`: defaults to `"1d"` when ranked (auto-lifted to `base_tf` when implicit and `base_tf > 1d`; explicit `every < base_tf` raises `InvalidExprError`), `None` when unranked, or `"base"` to reconstitute on every base bar.
    - `anchor: str | date | None = None`: defaults to `1970-01-05T00:00:00Z` (Monday UTC) for multiples of `7d`/`1w`, else `1970-01-01T00:00:00Z`.
    - `buffer: int = 0` (incumbent rank hysteresis `rank <= k + buffer`, requires `top`/`bottom`), `min_age: int | str | None = None` (monotonic wall duration `"30d"`, `"168h"` or bar count `int`/`"60b"`), `min_size: int | None = None` (`>= 1`), `max_stale: FfillLimitInput = ...` (sentinel default `"1d"` when ranked, `None` when unranked; explicit `max_stale=None` opts out), `on_drop: UniverseDropPolicy = "hold"`, `exclude: tuple[str, ...] = ()`.
  - `Strategy.universe` supports both `strat.universe(spec)` and keyword `strat.universe(where=..., by=..., ...)` across **Mode A and Mode B**.
- **Two-Stage Slot Interning (`SlotSpec.uni_mask_slot`) & Scoped CSE (`plan.py`, `precompute.py`):**
  1. `Universe.where` interns under `uni_mask_slot = None` -> `uni_where_slot`.
  2. `Universe.by` interns under `uni_mask_slot = uni_where_slot` -> `uni_by_slot` (so unseasoned/illiquid symbols rejected by `where` never distort `.cs.rank()` / `.cs.zscore()` inside `by`).
  3. `UniverseSelectExpr(spec, where, by, by_timeframes)` interns to `plan.universe_where_slot` (`ExprDType.BOOL`; skipped via fast path when `not spec.needs_select_exec`).
  4. All Stage-2 strategy roots intern under `uni_mask_slot = plan.universe_where_slot`.
  - `_SlotBuilder._key_to_id` keys on `(ExprKey(expr), sym_scope, tf_scope, uni_mask_slot if expr.has_cs_node() else None)`: pure per-symbol subtrees (`close * volume`, `sma(30)`) CSE-share across Stage 1 and Stage 2, while `.cs` nodes never collide across stages.
  - Batch `precompute.py` `cse_cache` keys `u_key` on `plan.universe_spec.cse_key()` for Stage-2 `.cs` slots vs `("__stage1_where__", where_cse)` for Stage-1 `by` slots, preventing both intra-run stage collisions and cross-variant cache poisoning when `nt.sweep` varies `top`, `by`, `every`, `buffer`, or `min_age`.
  - **Static HTF `.cs` guard:** Interning a masked Stage-2 `CsExpr` (`uni_mask_slot is not None`) under `tf_scope != base_tf` (e.g. `(expr.cs.rank()).tf("1d")`) raises `InvalidExprError` directing authors to write `expr.tf("1d").cs.rank()`.
- **0-ULP Streaming `_UniverseSelectExec` & Batch `_eval_universe_select_batch` (`tape.py`, `precompute.py`):**
  - **Two-phase liveness:** At reconstitution (`bucket_id != latched_bucket_id`), candidate `i` must satisfy monotonic `min_age`, `where[i]`, `isfinite(by[i])`, base-TF freshness, **and** `step_active[tf_i, i] & ~bar_is_ffilled[tf_i, i]` across every higher timeframe in `expr.by_timeframes`. Between reconstitutions, latched members are masked per step by `max_stale`.
  - **Retry-on-underfill (`min_size`):** When `eligible_count < min_size`, transitions `UniverseCohortState` to `UniverseCohortPhase.UNDERFILLED` and emits all-`False` on that bar *without* updating `latched_bucket_id` while preserving the incumbent cohort, retrying on the next clean bar instead of locking cash for an entire `every` period.
  - **Hysteresis (`buffer`) & deterministic ties:** Incumbents within `k + buffer` retain membership up to `k` before challengers fill remaining slots (ties broken deterministically by `(score, symbol_idx)`).
  - **Checkpointing:** Serializes `UniverseCohortState` (`phase: UniverseCohortPhase`, `latched_bucket_id`, `latched_symbols`) + `outputs` (`bbuf[universe_where_slot]`) across `PrecompFinalSync` (`UniverseSelectFinalState`) and `on_save()`/`on_load()` (with backward-compatible decoding of legacy `has_initial_pick` / `underfilled_this_step` payloads), dropping any symbols no longer present in the reloaded instrument map.

### 6.2 Monotonic Listing Seasoning (`nt.listing_age`)
- `BarStateKind.LISTING_AGE` (`nt.listing_age(symbol=None)`) maintains monotonic per-(timeframe, symbol) `first_valid_ts_ns[tf_i, sym_i]` (initialized to `-1`, latched once on first finite close bar, never reset) and `valid_bars_seen[tf_i, sym_i]` (incremented strictly on non-ffilled finite bars, never reset on missing-bar gaps), emitting `(ts_event - first_valid_ts_ns) / 86_400e9` days (`NaN` before listing) with bound-symbol broadcasting and full `PrecompFinalSync` + `on_save()`/`on_load()` persistence.

### 6.3 Tie-Safe Disjoint `Expr[float].cs.long_short` & Symmetric Waterfill (`src/naughty/cs.py`)
- `CsOp.LONG_SHORT` (`CsExpr.children()` deterministic non-`None` order: `(operand, factor, weight_by, where)`):
  - Validates `sides: Literal["both", "long", "short"] = "both"`, `top` / `bottom` (`int >= 1` or float quantile in `(0.0, 0.5]` for `"both"` / `(0.0, 1.0]` for one-sided, rejecting `bool`; defaults to `0.2` and `bottom=top` on `"both"`), and canonicalizes unused fields in `CsExpr.__post_init__` for CSE equivalence.
  - Pre-filters `valid = universe_mask & where & isfinite(signal) & (isfinite(weight_by) & (weight_by > 0.0))` *before* computing `N_valid`, `k_long`, `k_short`, and sorting.
  - Short-circuits to `0.0` everywhere on `"both"` when `min(active) == max(active)` (zero dispersion), `k_long == 0`, `k_short == 0`, or `k_long + k_short > N_valid`.
  - Executes a **single ascending `mergesort`** (`short_idx = order[:k_short]`, `long_idx = order[m - k_long:]`), guaranteeing strictly disjoint long and short legs even across partial boundary ties.
  - Applies symmetric `_scale_waterfill_1d` capping with `leg_gross = min(0.5 * gross, max_abs * k_long, max_abs * k_short)` for `"both"` (`min(gross, max_abs * k_leg)` for one-sided), preserving exact `sum(w) == 0.0` dollar neutrality under asymmetric leg counts or binding per-name caps.

### 6.4 Mode A/B `on_drop`, Immediate Delist Flattens, `PortfolioModel` Masking & Fast Barrier
- **Mode B immediate stale/delist flatten (`oms_mode_b.py`):** Runs `check_stale_flattens` *before* the `every=` rebalance early-return (alongside emergency stops) so any open leg breaching `stale_expired` (`stale_position="flatten"`) or `Universe.max_stale` submits an immediate `reduce_only` market flatten at its cached last close and increments `"universe_drop_exits"`.
- **Mode A `on_drop` & `ENTRY_WORKING` drop-cancellation (`oms_mode_a.py`):** Pass 1 inspects non-flat lifecycles *before* `if not is_active: continue`. Dropping out of `universe_where_slot` cancels resting `ENTRY_WORKING` orders (`entry_order_id` + `oco_entry_order_id`) and unfilled partial-entry remainders under both `on_drop="hold"` and `"exit"` (freeing `max_slots`), closes `OPEN_PROTECTED` positions (`reverse_to=None`, incrementing `"universe_drop_exits"`) when `is_stale` or `on_drop == "exit"`, and downgrades `REVERSE_POSITION` to `CLOSE_SIGNAL(target_side=None)` when dropped under `"hold"`. Static `Strategy` validation requires `SizeSpec.rank_by` whenever `max_slots` is combined with `universe_spec.is_ranked`.
- **`PortfolioModel` / `CompositePortfolioModel` masking (`valuation.py`, `portfolio.py`):** Feeds `model.on_bar` on all `base_active` bars (avoiding cold-start `NaN` on universe rotation) while intersecting `PortfolioContext.active_mask` with `universe_where_slot` and masking `CompositePortfolioModel` sleeve weights by `active_mask` prior to caps, gross leverage scaling, and `EwmaVolTargetAllocator` return tracking.
- **Fast Barrier (`precompute.py`):** `PrecomputedTapeState` computes exact per-timestamp `actual_arr` bar counts (`fast_barrier_ready = schedule.all_strictly_mono and (not is_live) and all(actual_arr > 0) and schedule.htf_all_aligned`), eliminating `+1ns` Rust timer alerts across staggered listings and delistings.

### 6.5 Out-of-Window Slicing & 0-ULP Stage-1 Coarse Pruning (`runner/_stage1.py`, `runner/data.py`, `runner/sweep.py`)
- **Out-of-window 0-bar pruning (`_prepare_dataset`):** Silently drops unpinned tradable symbols whose `[start, end]` / `duration` base series has `0` bars while still raising `CompilationError` if an explicitly pinned symbol (`symbol=`, `symbols=`, `instruments=`, `referenced_symbols`) or the entire tradable set is empty.
- **0-ULP Stage-1 coarse pruning & `stage1_universe_overrides`:**
  - Adapter two-stage fast path (`_try_adapter_two_stage_pruning` when `data is None` and `base_timeframe < "1h"` or `min_resolution == "tick"`, provided Stage 1 uses `>= 1h` timeframes/streams and non-bar-count `min_age`/`max_stale`) and dataset-level `prune_never_picked_universe_symbols` (enabled in `nt.run` and unioned across all distinct `Universe` variants in `nt.sweep`; disabled in `nt.mcpt` so bar permutations retain full candidate pools).
  - Evaluates Stage-1 `Universe` specs via vectorized `compiler.precompute.evaluate_stage1_universe_mask` over the full historical candidate pool, records transition-deduplicated `{ts_ns: frozenset[str]}` `stage1_universe_overrides` (`NaughtyStrategy.naughty_set_stage1_universe_override`) whenever Stage 1 uses `.cs`, `min_size > 1`, or `buffer > 0` (preventing subset re-evaluation from shifting Stage-1 percentiles or `min_size` gates), and loads fine Stage-2 data strictly for `ever_picked | referenced_symbols` with exact 0-ULP parity.

---

## 7. Multi-Sleeve Mode B Composition & Vol Targeting (`src/naughty/portfolio.py`)

- **`CausalBarRollup(target_timeframe, *, base_timeframe=None, sum_streams=(), sum_funding=True)`**
  - Strictly causal online aggregator accumulating sub-bars in UTC buckets `(bucket_end_ns - target_tf_ns, bucket_end_ns]`.
  - **Normal close & gap-flush across skipped boundaries:** Closes immediately on exact boundaries (`ts_event % target_tf_ns == 0`), and when a sparse sub-bar stream skips an exact boundary (e.g. `19:59:55 -> 20:00:05`), causally flushes the prior bucket with its true UTC close timestamp (`20:00:00`) before folding the newer bar. Exposes `.ingest(...)`, `.ingest_all(...)` (chronological multi-bucket flushes), and `.flush_pending(before_ts)`.
  - Protects against double-counting volume on `BarSnapshot.is_ffilled` bars, sums `AUX_RESAMPLE_AGG == "sum"` streams (`buy_vol`, `sell_vol`, `liq_buy_usd`, `liq_sell_usd`, `quote_vol`, plus `funding` when `sum_funding=True` and any custom `sum_streams`), takes latest finite reading for `"last"` streams, and implements JSON-safe `save_state()` / `load_state()` / `reset()`.
- **`SleeveSpec(name: str, model: PortfolioModel, *, timeframe: str | None = None, weight_scale: float = 1.0, enabled: bool = True)`**
  - Frozen `slots=True` descriptor validating trimmed non-empty `name`, `PortfolioModel` protocol conformance, valid `timeframe`, and finite `weight_scale >= 0.0`.
- **`CompositePortfolioModel(sleeves, *, base_timeframe="1m", max_long_weight_per_symbol=None, max_short_weight_per_symbol=None, max_gross_leverage=None, cap_mode="sleeve_gross"|"net", exclude_symbols=(), allocator=None)`**
  - Implements `PortfolioModel` across heterogeneous base-timeframe and integer-multiple coarser-timeframe sleeves.
  - Exposes static `required_streams` (union over enabled sleeves), `exclude_symbols` (explicit union intersection of enabled sleeves), `warmup_bars` (`max(sleeve_warmup * tf_ratio)`), and `history_window`.
  - Drives per-sleeve `CausalBarRollup` + internal coarser `bar_history` for coarser sleeves, stepping and refreshing weights only on exact coarser UTC boundaries and holding cached weights between boundaries.
  - Applies dynamic `allocator` (any `SleeveAllocator`, e.g. `EwmaVolTargetAllocator`), `weight_scale`, per-symbol `max_long_weight_per_symbol` / `max_short_weight_per_symbol` (`"sleeve_gross"` caps same-side sleeve sum BEFORE cross-sleeve netting; `"net"` caps post-netting symbol weight), algebraic cross-sleeve netting, and proportional `max_gross_leverage` scaling.
  - Exposes exit-only `paused: bool` gate (allows weight reductions toward `0.0`, blocks new entries/increases/flips), read-only `sleeve_weights` mapping, and full JSON-safe `save_state()` / `load_state()` / `reset()`.
- **`SleeveAllocator` / `EwmaVolTargetConfig` / `EwmaVolTargetAllocator`**
  - Strictly causal reactive EWMA covariance vol-targeting sleeve allocator: aggregates intraday sleeve returns into completed UTC days `(day_end - 1d, day_end]`, winsorizes each daily return at `±winsor_sigma` times prior reactive daily vol, updates bias-corrected fast/slow EWMA second moments (`fast_halflife_days=10.0`, `slow_halflife_days=40.0`), and combines `max(ewma_fast, ewma_slow)` per-sleeve volatilities with `ewma_slow` inter-sleeve correlations to target `target_vol` under `sleeve_mix` (bounded by `min_scale`, `max_scale`, `max_total_scale`, `min_vol_floor`, with `.annualized_vols()`, `.correlation_matrix()`, and full `save_state()`/`load_state()`/`reset()`).

---

## 8. Backtest Results, Tiered Fees, Equity Annualization & Tearsheets

- **Data Ingestion & Venues (`src/naughty/runner/`):**
  - `nt.run(...)` and `nt.sweep(...)` accept Polars/pandas DataFrames, symbol/TF mappings, `AdapterDataBundle`, Nautilus `Bar`/`QuoteTick`/`TradeTick` sequences, or Nautilus `ParquetDataCatalog` (Arrow IPC pushdown loading).
  - `PRESET_VENUES` includes `"HYPERLIQUID_HIP3"`, `"HYPERLIQUID_PERP"`, `"HYPERLIQUID"`, `"BINANCE_PERP"`, `"BINANCE_SPOT"`, `"BINANCE"`, `"BYBIT_PERP"`, `"EQUITY"`, `"NASDAQ"`, and `"NYSE"`. Synthetic `Equity` instruments forward `VenueSpec.margin_init` and `VenueSpec.margin_maint` to NautilusTrader.
  - **Dynamic / Tiered Fees:** `Fees(maker=0.0, taker=0.0, include_spread=False, stop_slip_offset=0.0, max_spread_bps=None)` plus `TieredFeeModel(config=TieredFeeConfig(mode="flat"|"tiered"|"empirical_spread", ...), *, rate_provider=None, spread_provider=None, schedule_by_sym=None, tier_schedule_by_sym=None)` supporting causal rolling volume-ranked tier rates and causal `taker_rate + 0.5 * clip(spread_bps, 0.0, max_spread_bps) * 1e-4` with tiered fallback. CLI `backtest` / `run paper` / `run signal-feed` auto-discover module-level `FEE_MODEL` or `build_fee_model(strategy, **params)`.
  - **Asset-Class-Aware Annualization:** `BacktestResult` Sharpe/Sortino annualize using `365.25d` (24/7) for crypto and `252d x 6.5h` RTH (`252.0` on daily bars) for `AssetClass.EQUITY`.

`BacktestResult` (returned by `nt.run(...)`):
- `.summary() -> str`: formatted performance overview.
- `.diagnose() -> dict[str, Any]`: structured metrics + OMS counters (`net_pnl`, `initial_capital`, `final_equity`, `sharpe`, `sortino`, `calmar`, `profit_factor`, `win_rate`, `expectancy`, `max_drawdown`, `max_drawdown_pct`, `t_stat`, `skewness`, `kurtosis`, `fee_drag_pct`, `stop_hits`, `tp_hits`, `scale_outs`, `session_flattens`, `max_hold_exits`, `signal_exits`, `universe_drop_exits`, etc.; `skewness` and excess `kurtosis` use consistent `ddof=0` population moments).
- `.stats() -> dict[str, Any]`: full Nautilus Rust `PortfolioAnalyzer` statistics dictionary.
- `.monthly() -> pl.DataFrame`: monthly returns, net P&L, trade count, and win rate.
- `.trades() -> pl.DataFrame`: closed trade ledger.
- `.equity_curve() -> pl.DataFrame`: aligned equity & drawdown series.
- `.watched() -> pl.DataFrame`: aligned `(ts_event, symbol, ...)` telemetry from `.watch(...)`.
- `.tearsheet(path="tearsheet.html", *, title=None, theme="nautilus_dark") -> Path`: delegates to Nautilus v2's `nautilus_trader.analysis.tearsheet.create_tearsheet` (interactive Plotly HTML).
- Layer-1 statistical validation methods directly on `BacktestResult`: `.psr(benchmark_sharpe=0.0, *, confidence=0.95)`, `.dsr(n_trials=1, *, n_effective_trials=None, sr_variance=None, trial_sharpes=None, confidence=0.95)`, `.bootstrap(*, n_boot=1000, block_len=None, method="stationary"|"circular", confidence=0.95, kelly_frac=0.5, seed=42)`, `.trade_mc(*, n_sims=1000, ruin_drawdown=0.25, seed=42)`, `.stability(*, n_blocks=6, top_pct=0.05)`, and `.validate(*, n_trials=1, n_boot=1000, n_sims=1000, n_blocks=6, confidence=0.95, benchmark_sharpe=0.0, seed=42) -> ValidationReport`.
- Layer-1 sweep validation methods on `SweepResult`: `.dsr(metric="sharpe", *, effective_trials=True, maximize=None, confidence=0.95)` (aligns variant return series on sorted timestamp intersection and estimates `n_effective_trials`), `.pbo(*, n_partitions=16, metric="sharpe"|"total_return", max_combinations=13_000, seed=42)`, and `.plateau(metric="sharpe", *, maximize=None)`.

---

## 9. Paper, Signal Feed, SQLite WAL Ledger, Services, Live & 3-Way Parity

- `nt.paper(strat, *, timeframe="1m", instruments=None, symbol=None, symbols=None, capital=100_000.0, fees=None, fee_model=None, settle_funding=True, ffill_limit=None, stale_position="flatten", state_dir=None, run_name=None, max_seconds=None, hydrate_warmup=False, warmup_minutes=90, warmup_bars=None, trader_id="NAUGHTY-PAPER", timeout_connection_secs=12, stop_event=None, on_bar_step=None, stale_stream_recovery=None, cache_database_config=None, data_engine_config=None, exec_engine_config=None, signal_feed=None) -> LiveResult`
  - Builds a Nautilus v2 `LiveNode` (`Environment.SANDBOX`) with native Rust `HyperliquidDataClient` + `SandboxExecutionClient` + `FundingLedgerFSM` and Nautilus `Clock.set_time_alert_ns` for `max_seconds`.
  - **Dynamic Universe Auto-Discovery (`_build_live_instrument_map`):** When `symbol`, `symbols`, and `instruments` are omitted and the plan uses dynamic selection (`universe_spec.is_ranked`, `universe_spec.where is not None`, any `slot.is_cs`, or `uses_portfolio_model`), `LiveNode` automatically discovers active Hyperliquid perpetuals via `hl_adapter.fetch_perp_universe(exclude=...)` (with `discover_universe` fallback) rather than collapsing to `["BTC"]`, while coexisting cleanly with non-tradeable TradFi reference symbols (`^VIX`).
  - Capability-driven subscriptions via `LiveSubscriptionPlan(quotes, trades, mark_prices, index_prices, funding_rates, asset_ctxs_ws, poll_asset_ctxs, poll_tradfi, liquidations, poll_custom_aux, synthesize_sub_minute_bars)` driven by Nautilus `DataActor` `_LiveAuxBridgeActor` (aliased `_LiveAuxBridgeStrategy`) publishing `AuxStreamUpdate` over `CustomData`/`MessageBus`:
    - Streams live quotes (`spread`, `bid_sz`, `ask_sz`, `l1_depth_usd`), timeframe-aligned trade aggressor flow (`buy_vol`, `sell_vol`, `quote_vol`), mark/index prices (`mark_px`, `oracle_px`, derived `premium`), funding rates (`funding`), and native Rust WS `HyperliquidAllDexsAssetCtxs` / `HyperliquidOpenInterest` (`oi`, `premium`) directly into `CompiledTape` via `naughty_set_aux(...)`.
    - When `is_sub_minute_timeframe(timeframe)` (e.g. `5s`), automatically runs `HyperliquidLiveTradeBarStream` (`synthesize_sub_minute_bars=True`) to synthesize closed bars + `buy_vol`/`sell_vol`/`quote_vol` from Hyperliquid's `trades` WebSocket.
    - When `plan.required_streams & {"liq_buy_usd", "liq_sell_usd"}` is non-empty and an `OxArchive` adapter is attached, runs `OxArchiveLiveLiquidationStream`, accumulates per-bar `liq_buy_usd` / `liq_sell_usd` causally before bar evaluation, resets accumulators to `0.0` after each bar flush, and tears down cleanly in `on_stop()`.
    - When attached adapters implement `LiveAuxPollerProtocol` (`Hyperliquid` bulk `impactPxs` / `OxArchive` extended barbell streams), coalesces and dispatches REST aux polls (`poll_custom_aux=True`) causally without blocking the event loop.
  - **Multi-Timeframe Warmup Hydration (`_hydrate_live_warmup`):** When `hydrate_warmup=True`, hydrates coarser higher timeframes in `plan.timeframes` (`htf > timeframe`, ordered coarsest-to-finest with `min_age`-aware lookback depths) *before* base `timeframe` across `WarmupAdapterProtocol` (`hydrate_warmup_bulk`) and `OxArchive` (`hydrate_warmup`) into `CompiledTape` (`hydrate_frames`) so `.tf("1d")` Stage-1 `Universe` masks warm up and latch immediately on startup without duplicate `request_bars(...)`.
  - Pre-seeds attached `ParquetTradFi` / `YahooTradFi` reference symbols before startup and periodically refreshes `YahooTradFi.fetch_latest()` via idempotent `naughty_update_reference_bar(...)`.
  - Lifecycle hooks: `stop_event: threading.Event | None` cleanly stops `LiveNode` when set externally (alongside `max_seconds`); `on_bar_step(ts_event, latest_closes)` fires after each flushed bar step.
  - Persistence & SQLite WAL Ledger: guards `state_dir` with exclusive non-blocking `StateDirLock` (`StateDirLockError` on contention), writes atomic `run.json` (`RunManifest`), `state.json`, `strategy_state.json`, structured `events.jsonl`, and automatic concurrent SQLite WAL `<state_dir>/ledger.db` (`LiveLedger` / `LiveLedgerReader`), queryable live without blocking via `naughty report` (`--duration`, `--section`, `--limit`, `--export-csv`, `--json`) and `nt.load_live_state(state_dir)`.
  - Service management (`live/service.py`): CLI `--service` installs, enables, and starts a `systemd --user` unit (`naughty-<name>.service`, secrets strictly via `--env-file` / environment, never inline); `naughty stop <name|state_dir>` performs graceful `SIGTERM` / `--force` `SIGKILL` shutdown and optional `--clean` unit removal while preserving `state_dir` and `ledger.db`.
- `nt.signal_feed(strat, *, host="127.0.0.1", port=8765, account=None, auth_token=None, symbol_map=None, max_notional_usd=None, advertise_url=None, exec_style="market", disconnect_flatten_after_ms=30_000, announce=True, **paper_kwargs) -> LiveResult` & `nt.TradeGwSignalFeed` / `nt.SignalFeedProtocol` (`src/naughty/live/feed.py`):
  - Runs a paper session while hosting a thread-safe WebSocket server broadcasting trade-gw `desired_position` intents (`target_mode="qty"`). Composes a zero-lag `StrategyLifecycleObserver` alongside `LiveLedgerObserver` to publish immediately on position opens/changes/closes plus full-universe bar-close heartbeats, with strictly monotonic `source_seq`, atomic hello+snapshot reconnect replay, bounded per-client queues, RFC 9110 constant-time bearer auth (`NAUGHTY_SIGNAL_AUTH_TOKEN`), and a single-line `naughty-import:v1:...` import token (never containing the bearer secret).
- `nt.live(strat, *, confirm_live=True, private_key=None, ffill_limit=None, stale_position="flatten", stop_event=None, on_bar_step=None, max_retries=None, reconciliation=None, reconciliation_lookback_mins=None, ...) -> LiveResult`
  - Requires explicit `confirm_live=True`; uses native Rust `HyperliquidExecutionClient` on `Environment.LIVE`.
- `nt.verify_parity(strategy, *, data, timeframe, warmup_bars=None, restart_bar=None, capital=100_000.0, venue=None, fees=None, bar_timestamps="close", missing_bar="ffill", ffill_limit=None, stale_position="flatten", atol=1e-9) -> ParityReport`
  - Frozen `ParityReport(passed, mode, compared_bars, max_abs_diff, mismatches, batch_trades, hydrated_trades)`.
  - Verifies exact 3-way parity over post-warmup bars `[W .. N)` across: (a) full batch `[0 .. N)` (+ `BacktestEngine` trade/lifecycle check), (b) hydrated `[0 .. W)` + incremental `[W .. N)`, and (c) hydrated `[0 .. W)` + `[W .. R)` -> `on_save()` -> fresh `on_load()` -> `[R .. N)` for Mode A signals/lifecycles/watches, stateful Stage-1 `nt.Universe` (`latched_symbols` + `listing_age`), and Mode B `PortfolioModel` weights.

---

## 10. Statistical Validation Suite (`src/naughty/validation/`)

Pure Python 3.15 + NumPy (zero SciPy dependency) with full PEP 810 lazy-import hygiene: importing `naughty.validation`, `nt.permute_bars`, `nt.mcpt`, or any result dataclass does not eagerly load `nautilus_trader` or `polars`. All 13 result dataclasses are `frozen=True, slots=True`, hide large arrays / nested `BacktestResult` fields from `repr`, implement NaN/array-safe `__eq__` where applicable, and expose `.summary() -> str` and strict JSON-safe `.to_dict() -> dict[str, Any]`.

- **Pure Statistical Math (`src/naughty/validation/stats.py`):**
  - `probabilistic_sharpe_ratio(returns, *, periods_per_year, benchmark_sharpe=0.0, confidence=0.95) -> PSRResult`: Bailey & Lopez de Prado (2012) PSR and `min_trl_bars` / `min_trl_years` using `ddof=0` skewness and Pearson kurtosis (`gamma_4 >= 1.0`, matching `scipy.stats(..., bias=True, fisher=False)` and Lo/Mertens normal-return variance `1 + 0.5 * SR^2`).
  - `deflated_sharpe_ratio(returns, *, periods_per_year, n_trials=1, n_effective_trials=None, sr_variance=None, trial_sharpes=None, confidence=0.95) -> DSRResult`: Bailey & Lopez de Prado (2014) EVT hurdle (`sr_variance` and `trial_sharpes` are in annualized Sharpe units; `expected_max_sharpe` is clamped `>= 0.0` for `1.0 < n_effective_trials < ~1.29`). `estimate_effective_trials(return_matrix)` computes `N^2 / ||max(C, 0)||_F^2` via in-place `einsum` standardization so anti-correlated strategies do not collapse `N_eff`.
  - `block_bootstrap(returns, *, periods_per_year, n_boot=1000, block_len=None, method="stationary"|"circular", confidence=0.95, kelly_frac=0.5, seed=42) -> BootstrapResult`: vectorized Politis–Romano stationary or circular block bootstrap using 1D precomputed `log1p` arrays, log-space MaxDD (`-expm1(min(log_eq - log_peaks))`), adaptive memory-bounded chunking, and Carver left-tail diagnostics (`geometric_mean_bps`, `boot_gm_q10_bps`, `boot_gm_q25_bps`, `lower_tail_ratio`, `left_tail_ok`). Validates `kelly_frac` in `[0.05, 2.0]`.
  - `trade_monte_carlo(trade_pnls, *, initial_capital=100_000.0, n_sims=1000, ruin_drawdown=0.25, seed=42) -> TradeMonteCarloResult`: in-place shuffled closed-trade drawdown quantiles (`median`, `q90`, `q95`, `q99`) and `risk_of_ruin`.
  - `stability_report(returns, *, periods_per_year, trade_pnls=None, trade_sides=None, n_blocks=6, top_pct=0.05) -> StabilityResult`: contiguous sub-period returns/Sharpes, LOBO trimmed mean return/Sharpe (index-excluded max to avoid `inf - inf`), top-1 / top-`top_pct` outlier dependence, and long/short count, mean PnL, and win rate.
  - `cscv_pbo(returns_matrix, *, periods_per_year, n_partitions=16, metric="sharpe"|"total_return", max_combinations=13_000, seed=42) -> PBOResult`: Bailey et al. (2017) CSCV using `np.array_split` (zero trailing-bar truncation), mean-centered block statistics (avoiding variance cancellation), BLAS `ind @ blk_sum_*` matmul, half-combo complement symmetry (exact `C(16, 8) = 12,870` splits by default), and tie-safe PBO `0.5 * (mean(logits < 0) + mean(logits <= 0))`.
  - `parameter_plateau(param_rows, scores, *, metric="sharpe", maximize=None) -> PlateauResult`: 1-step Manhattan grid-neighbor retention and spike detection (`bool`/`int`-safe axis keys; recognizes `max_drawdown` and `max_drawdown_pct` as minimized).
- **OHLCV Bar Permutation (`src/naughty/validation/permute.py`):**
  - `permute_bars(bars, *, seed=None, start_index=0, permute_volume=True, permute_aux=False)`: Timothy Masters' log-return decomposition shuffling inter-bar gaps (`log(O_t / C_{t-1})`) independently of intra-bar shapes (`log(H/O, L/O, C/O)`). Validates strictly finite `> 0.0` OHLC inputs, preserves start/end closes and valid OHLC ordering, supports `BarArraySeries`, Polars `DataFrame`, and mappings of either.
  - Multi-asset mappings preserve contemporaneous cross-asset correlation across both aligned and staggered/gapped timestamps via active-symbol presence-mask equivalence classes (`uint64` fast path up to 64 symbols, `np.packbits` above). Internal `_DatasetPermuter` caches log-returns and equivalence classes once per MCPT worker chunk and re-resamples higher timeframes automatically.
- **Engine-Level Validation Runners (`src/naughty/validation/runner.py`):**
  - Shared `_PreparedGrid`, `_prepare_grid_and_dataset`, `_resolve_worker_count`, `_dispatch_pool_chunks`, and `_run_prepared_items` in `src/naughty/runner/sweep.py` plus `_ReusableBacktestSession.reload_dataset()` in `src/naughty/runner/session.py` (reuses `BacktestEngine`, venues, instruments, funding modules, and spread/slippage models with verified zero state leakage).
  - `mcpt(strategy_or_template, *, data=None, timeframe, n_perms=200, metric="sharpe", maximize=None, seed=42, where=None, start_index=0, oos_start=None, permute_volume=True, permute_aux=False, max_workers=None, ...) -> MCPTResult`: runs in `"fixed"`, `"in_sample"`, or `"oos"` mode with deterministic `SeedSequence.spawn(n_perms)` parity across worker counts, `+tf_ns` `oos_start` alignment under `bar_timestamps="open"`, OOS metric whitelist (`sharpe`, `sortino`, `total_return`, `cagr`, `max_drawdown`, `max_drawdown_pct`, `calmar`, `trade_count`, `win_rate`, `expectancy`, `profit_factor`, `t_stat`, `net_pnl`), and Phipson–Smyth empirical p-value `(1 + n_extreme) / (n_perms + 1)`.
  - `walk_forward(strategy_or_template, *, data=None, timeframe, n_splits=5, train_ratio=0.7, anchored=False, embargo_bars=0, warmup_bars=0, metric="sharpe", maximize=None, ...) -> WalkForwardResult`: contiguous non-overlapping chronological OOS folds (rolling or anchored), optional indicator `warmup_bars` sliced before `test_start` while scoring/stitching strictly `>= test_start`, bankruptcy-clamped multiplicative OOS equity stitching, per-fold `to_polars()`, and Walk-Forward Efficiency (`wfe`).
  - `stress_test(strategy, *, data=None, timeframe, multipliers=(1.0, 1.5, 2.0, 3.0), metric="sharpe", ...) -> StressResult`: scales `VenueSpec.fees` (`Fees`, including `0x` frictionless rebates and `stop_slip_offset` / `max_spread_bps`) across deduplicated multipliers with shared `cse_cache`, metric-aware breakeven thresholds (`1.0` for `profit_factor`, `0.0` for standard maximize metrics, `None` for minimized metrics), and exact/bracket-interpolated `survives_2x`.
