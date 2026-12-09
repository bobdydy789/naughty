# `naughty` — Unified DSL, Adapter & Live Runtime Specification (v0.4)

> Complete technical specification for `naughty` (`src/naughty/`): declarative strictly causal AST, auxiliary stream registry, pluggable adapters (`Hyperliquid`, `Binance` / `BinanceVision`, `OxArchive`, `ParquetTradFi` / `YahooTradFi`), Rust-backed `nautilus_trader.indicators` & `nautilus_trader.analysis` tearsheets, and NautilusTrader v2 `LiveNode` paper/live execution.

---

## 1. Core Design Invariants

1. **Zero Implicit State Machines:** Every AST node, strategy spec, adapter capability descriptor, lifecycle FSM transition, and live session result is an immutable frozen dataclass (`slots=True`) or explicit algebraic sum type.
2. **Strict Causality (Zero Lookahead):**
   - Higher timeframes (`.tf("4h")`) step exclusively on closed bars; `.tf()` is strictly `>= base_timeframe`.
   - Lag operator `.lag(n)` requires `n >= 1`.
   - `OxArchive` uses server-side `1m` endpoints (`candles`/`liquidations/volume`/`orders/flow` with `?interval=1m`) when neither L1 book sizes nor taker split are requested, falling back to raw L1 orderbook (`snap_ts_ms <= bar_close_ms`) + `crossed=True` `(trade_id, order_id)`-deduped trades; raw `/openinterest` & `/funding` snapshot endpoints omit `?interval=`.
   - `Binance` / `BinanceVision` shifts open-timestamped `data.binance.vision` klines to close timestamps (`open + bar_duration`, UTC ns) and snaps 4h/8h `fundingRate` `calc_time` to exact minute boundaries into `funding_settlement` (sum-aggregated on resample) and causally forward-filled `funding` (`snap_ts <= bar_close`).
   - `ParquetTradFi` / `YahooTradFi` stamp daily closes at `16:00 America/New_York` (UTC ns) and intraday bars at `open + bar_duration` (UTC ns), and backward-align causally (`ref_ts <= bar_ts`) onto finer base timeframes.
3. **Single Unified AST Across All Venues & Resolutions:** Microstructure (`buy_vol`, `sell_vol`, `spread`, `l1_depth_usd`), derivatives (`oi`, `premium`, `funding`, `liq_*`), cross-venue reference feeds (`^VIX`, `^VXN`, `NQ=F`, `QQQ`), and `bar` vs `tick` execution all compile through the exact same `nt.Strategy` -> `CompiledTape` -> `NaughtyStrategy` pipeline.
4. **Native NautilusTrader v2 Rust Backing:** Wraps Nautilus v2's compiled Rust `nautilus_trader.indicators`, `nautilus_trader.analysis` (`PortfolioAnalyzer` + Plotly `create_tearsheet`), `nautilus_trader.adapters.hyperliquid`, and `nautilus_trader.adapters.sandbox`.
5. **Safe Credential Hygiene:** API keys (`0XA_API_KEY`, `OXA_API_KEY`, `OXARCHIVE_API_KEY`) and private keys (`HL_PRIVATE_KEY`, `HYPERLIQUID_PRIVATE_KEY`) are lazy-loaded from env or `~/.env` only when needed, never logged, and redacted in `__repr__`.

---

## 2. Module Layout (`src/naughty/`)

| Module | Responsibility |
| :--- | :--- |
| `streams.py` | Auxiliary stream registry (`stream()`, standard stream leaves, `AUX_RESAMPLE_AGG`), `AuxStreamUpdate`, `AdapterCapabilities`, `AdapterDataBundle`, `AdapterProtocol`. |
| `expr/` | Immutable typed AST (`Expr[float]`, `Expr[bool]`), `CooldownExpr`, `ValueWhenExpr` / `value_when()`, `SessionClockExpr` / `in_session(...)`, `SessionRangeNode` / `session_range(...)`, `hold(...)`, `when(...)`, `all_of`/`any_of`/`not_`, `bps()`, scoping (`.on()`, `.tf()`, `.lag()`, `.cooldown()`, `.value_when()`). |
| `ta/` | Functional & fluent TA suite backed by Nautilus Rust indicators (`sma`, `ema`, `ewma`, `rma`, `wma`, `dema`, `hma`, `kama`, `vwma`, `bbands`, `std`, `atr`, `keltner`, `donchian`, `rsi`, `adx`, `median`, `sum_`, `ret`, `zscore`, `rolling_beta`), masked rolling stats (`masked_mean`, `masked_sum`, `masked_std`, `masked_max`, `masked_min`, `weekday_mask`), plus `@indicator(window=..., warmup=None, *, min_periods=None)` & checkpointable `StreamingUdf`. |
| `cs.py` | Universe-masked cross-sectional operators (`.cs.rank`, `.cs.zscore`, `.cs.demean`, `.cs.winsorize`, `.cs.top`, `.cs.bottom`, `.cs.scale`, `.cs.sum`, `.cs.mean`). |
| `portfolio.py` | Stateful Mode B `PortfolioModel` protocol (`BarSnapshot`, `BarHistoryEntry`, `PortfolioContext`), `CausalBarRollup`, frozen `SleeveSpec`, and `CompositePortfolioModel`. |
| `funding.py` | Explicit perpetual funding accounting (`FundingLedgerFSM`, `PerpFundingModule`, `resolve_funding_settlement_rates` for causal sub-hourly `:00` / explicit `funding_settlement` schedules). |
| `strategy/` | Frozen `Strategy` (with typed `.compile(...) -> NaughtyStrategy`), `StrategyTemplate` (`@nt.strategy`, `Range`, `Choice`), Mode A (`.long`/`.short`, `.entry_conflict`, `.size`, shared or directional `.stop_loss`/`.take_profit`/`.max_hold`, `.trailing_stop`, `.scale_out`, `.session_flatten`), Mode B (`.weights`, `.universe`), `.use(*adapters)`, `.resolution(...)`, and static `strat.inspect(...) -> StrategyPlan`. |
| `compiler/` | DAG toposort + scoped CSE, flat NumPy `CompiledTape` (O(1) `_CooldownExec`, `_ValueWhenExec`, `_SessionRangeExec`, expanding `StreamingUdf`), vectorized batch `precompute`, `BarrierFSM`, Mode A `LifecycleFSM` (including OCO straddle entries, 2-leg scale-out, directional risk & dynamic TP), Mode B `RebalancerFSM`, `NaughtyStrategy` (`on_save`/`on_load`). |
| `runner/` | `nt.run(...)`, `nt.sweep(...)` (with causal `[start, end]` window slicing on explicit `data=` and structural adapter deduplication), `PRESET_VENUES`, `Fees` (negative maker rebates, `include_spread`, `stop_slip_offset`), `BacktestResult` (`.summary`, `.diagnose`, `.stats`, `.monthly`, `.trades`, `.equity_curve`, `.watched`, `.tearsheet`). |
| `adapters/` | `base.py` (causal alignment, dedup, resampling, tick synthesis), `oxarchive/` (`OxArchive`, `OxArchiveClient`, `OxArchiveLiveLiquidationStream`), `binance/` (`Binance`, `BinanceVision`, `BINANCE_FEE_PRESETS`, `build_nautilus_binance_configs`), `hyperliquid.py` (`Hyperliquid`, fee presets, HIP-3 `metaAndAssetCtxs`, `discover_hl_universe`, `fetch_hl_listing_timestamps_ms`), `tradfi.py` (`ParquetTradFi`, `YahooTradFi`, `TradFi`). |
| `live/` | `nt.paper(...)`, `nt.live(...)`, `LiveResult`, `LiveSubscriptionPlan`, `StateDirLock`, `StateDirLockError`, `load_live_state(...)`, `ParityReport`, `verify_parity(..., bar_timestamps="close")`, Nautilus v2 `LiveNode` + `HyperliquidDataClient` + `SandboxExecutionClient` / `HyperliquidExecutionClient` + live `OxArchiveLiveLiquidationStream` bridge + atomic JSON state & JSONL logs. |
| `cli.py` | `naughty` CLI (`init`, `backtest`, `run dry|paper|live`) with bundled project and skill templates. |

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

`AUX_RESAMPLE_AGG` also maps `"funding_settlement"` to `"sum"` so explicit per-bar funding settlement schedules (such as `Binance` 4h/8h settlements) sum cleanly across higher-timeframe resamples and `CausalBarRollup`. Custom auxiliary streams are created with `nt.stream("custom_col")` (supports subscripting `nt.stream("custom_col")["SYM"]`, `.lag(n)`, `.tf(...)`, `.on("SYM")`, `.cs.*`).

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
   - Supplies Nautilus v2 `HyperliquidDataClientConfig`, `SandboxExecutionClientConfig`, `HyperliquidExecutionClientConfig`, and HIP-3 `metaAndAssetCtxs` polling.
   - Universe & listing discovery (also exported in `naughty.adapters` as `discover_hl_universe` & `fetch_hl_listing_timestamps_ms`):
     - `Hyperliquid.discover_universe(*, top_n=None, min_day_ntl_vlm=0.0, include_hip3=None, exclude=(), transport=None, client=None, timeout=20.0) -> list[str]`: queries `metaAndAssetCtxs` (plus HIP-3 dex if enabled), skips `isDelisted`, filters `dayNtlVlm >= min_day_ntl_vlm`, sorts `(-dayNtlVlm, coin)`, slices `top_n`.
     - `Hyperliquid.fetch_listing_timestamps_ms(coins, *, cache_path=None, transport=None, client=None, timeout=20.0) -> dict[str, int]`: queries `candleSnapshot` (`1d`, `startTime=0`) for uncached coins to find earliest candle open timestamp (UTC ms) and atomically updates `cache_path` via temp file + `fsync` + `os.replace`.
2. **`OxArchive(api_key=None, cache_dir=None, legacy_nq_dir=None, *, bars_dir=None, deriv_dir=None, symbols=None, max_rps=42.0)`**
   - Reads local cache (`legacy_nq_dir` automatically unscales legacy `NQ_*.parquet` `bid_sz`/`ask_sz` by `1/1000` and aligns `deriv_*.parquet`) or fetches via rate-limited (`<= 42 req/s`) 0xArchive REST.
   - Capability-driven: only loads derivative columns if `required_streams` uses them; when `min_resolution == "tick"`, also emits Nautilus `QuoteTick` + `TradeTick` streams into `BacktestEngine`.
   - Live liquidation streaming (`OXARCHIVE_LIVE_STREAMS = frozenset({"liq_buy_usd", "liq_sell_usd"})`, `supports_live=True`):
     - Frozen `LiquidationTick(ts_ms: int, coin: str, side: Literal["long", "short"], usd: float)`: `side == "short"` maps to forced buy (`liq_buy_usd`), `side == "long"` maps to forced sell (`liq_sell_usd`), matching `aggregate_liquidations_1m`.
     - `OxArchiveClient.fetch_liquidations_window(coin, start_ms, end_ms) -> list[LiquidationTick]`.
     - `OxArchiveLiveLiquidationStream(symbols, *, api_key=None, max_symbols_per_ws=10, ws_url=OXARCHIVE_WS_URL, on_tick=None, on_status=None, ws_connect=None, ...)`: thread-safe WebSocket streamer over `wss://api.0xarchive.io/ws` chunking `<= max_symbols_per_ws` symbols per connection, exponential reconnect backoff, `start()`/`stop()`/`drain()`/`push()`, and redacted API keys in `__repr__` & error callbacks.
   - Exposes `hydrate_warmup(symbol, *, lookback_minutes=90, timeframe="1m")` and `build_liquidation_stream(symbols, ...)` for live/paper warmup and liquidation streaming.
3. **`Binance(market="usdm"|"coinm"|"spot", cache_dir=None, *, fees=None, fee_preset=None, include_funding=True, include_daily=False, ...)`** (aliased `BinanceVision`)
   - Downloads free `data.binance.vision` monthly/daily klines (shifting open timestamps to close timestamps) and 4h/8h perpetual `fundingRate` archives into an atomic offline Parquet cache.
   - Emits both `funding_settlement` (snapped to exact minute boundaries for `PerpFundingModule`) and causally forward-filled `funding` (for DSL guards).
   - Resolves Nautilus `InstrumentId`s as `<SYM>-PERP.BINANCE` (`usdm`) and `<SYM>.BINANCE` (`spot` and `coinm`).
   - Exposes `BINANCE_FEE_PRESETS` (including `"tradfi_perp"` at 0/4 bps) and zero-key `build_nautilus_binance_configs(...)` (`BinanceClientConfigs` NamedTuple).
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

---

## 6. Multi-Sleeve Mode B Composition (`src/naughty/portfolio.py`)

- **`CausalBarRollup(target_timeframe, *, base_timeframe=None, sum_streams=(), sum_funding=True)`**
  - Strictly causal online aggregator accumulating sub-bars in UTC buckets `(bucket_end_ns - target_tf_ns, bucket_end_ns]` and emitting `(closed_bars, closed_aux)` from `.ingest(ts_event, bars, aux)` strictly when `ts_event % target_tf_ns == 0`.
  - Protects against double-counting volume on `BarSnapshot.is_ffilled` bars, sums `AUX_RESAMPLE_AGG == "sum"` streams (`buy_vol`, `sell_vol`, `liq_buy_usd`, `liq_sell_usd`, plus `funding` when `sum_funding=True` and any custom `sum_streams`), takes latest finite reading for `"last"` streams, and implements JSON-safe `save_state()` / `load_state()` / `reset()`.
- **`SleeveSpec(name: str, model: PortfolioModel, *, timeframe: str | None = None, weight_scale: float = 1.0, enabled: bool = True)`**
  - Frozen `slots=True` descriptor validating trimmed non-empty `name`, `PortfolioModel` protocol conformance, valid `timeframe`, and finite `weight_scale >= 0.0`.
- **`CompositePortfolioModel(sleeves, *, base_timeframe="1m", max_long_weight_per_symbol=None, max_short_weight_per_symbol=None, max_gross_leverage=None, cap_mode="sleeve_gross"|"net", exclude_symbols=())`**
  - Implements `PortfolioModel` across heterogeneous base-timeframe and integer-multiple coarser-timeframe sleeves.
  - Exposes static `required_streams` (union over enabled sleeves), `exclude_symbols` (explicit union intersection of enabled sleeves), `warmup_bars` (`max(sleeve_warmup * tf_ratio)`), and `history_window`.
  - Drives per-sleeve `CausalBarRollup` + internal coarser `bar_history` for coarser sleeves, stepping and refreshing weights only on exact coarser UTC boundaries and holding cached weights between boundaries.
  - Applies `weight_scale`, per-symbol `max_long_weight_per_symbol` / `max_short_weight_per_symbol` (`"sleeve_gross"` caps same-side sleeve sum BEFORE cross-sleeve netting; `"net"` caps post-netting symbol weight), algebraic cross-sleeve netting, and proportional `max_gross_leverage` scaling.
  - Exposes exit-only `paused: bool` gate (allows weight reductions toward `0.0`, blocks new entries/increases/flips), read-only `sleeve_weights` mapping, and full JSON-safe `save_state()` / `load_state()` / `reset()`.

---

## 7. Backtest Results, Nautilus Rust Stats & Tearsheets

`BacktestResult` (returned by `nt.run(...)`):
- `.summary() -> str`: formatted performance overview.
- `.diagnose() -> dict[str, Any]`: structured metrics + OMS counters (`net_pnl`, `initial_capital`, `final_equity`, `sharpe`, `sortino`, `calmar`, `profit_factor`, `win_rate`, `expectancy`, `max_drawdown`, `max_drawdown_pct`, `t_stat`, `skewness`, `kurtosis`, `fee_drag_pct`, `stop_hits`, `tp_hits`, `scale_outs`, `session_flattens`, `max_hold_exits`, `signal_exits`, etc.; `skewness` and excess `kurtosis` use consistent `ddof=0` population moments).
- `.stats() -> dict[str, Any]`: full Nautilus Rust `PortfolioAnalyzer` statistics dictionary.
- `.monthly() -> pl.DataFrame`: monthly returns, net P&L, trade count, and win rate.
- `.trades() -> pl.DataFrame`: closed trade ledger.
- `.equity_curve() -> pl.DataFrame`: aligned equity & drawdown series.
- `.watched() -> pl.DataFrame`: aligned `(ts_event, symbol, ...)` telemetry from `.watch(...)`.
- `.tearsheet(path="tearsheet.html", *, title=None, theme="nautilus_dark") -> Path`: delegates to Nautilus v2's `nautilus_trader.analysis.tearsheet.create_tearsheet` (interactive Plotly HTML).
- Layer-1 statistical validation methods directly on `BacktestResult`: `.psr(benchmark_sharpe=0.0, *, confidence=0.95)`, `.dsr(n_trials=1, *, n_effective_trials=None, sr_variance=None, trial_sharpes=None, confidence=0.95)`, `.bootstrap(*, n_boot=1000, block_len=None, method="stationary"|"circular", confidence=0.95, kelly_frac=0.5, seed=42)`, `.trade_mc(*, n_sims=1000, ruin_drawdown=0.25, seed=42)`, `.stability(*, n_blocks=6, top_pct=0.05)`, and `.validate(*, n_trials=1, n_boot=1000, n_sims=1000, n_blocks=6, confidence=0.95, benchmark_sharpe=0.0, seed=42) -> ValidationReport`.
- Layer-1 sweep validation methods on `SweepResult`: `.dsr(metric="sharpe", *, effective_trials=True, maximize=None, confidence=0.95)` (aligns variant return series on sorted timestamp intersection and estimates `n_effective_trials`), `.pbo(*, n_partitions=16, metric="sharpe"|"total_return", max_combinations=13_000, seed=42)`, and `.plateau(metric="sharpe", *, maximize=None)`.

---

## 8. Paper, Live & 3-Way Parity (`nt.paper`, `nt.live`, `nt.verify_parity`)

- `nt.paper(strat, *, timeframe="1m", instruments=None, symbol=None, symbols=None, capital=100_000.0, fees=None, fee_model=None, settle_funding=True, ffill_limit=None, state_dir=None, max_seconds=None, hydrate_warmup=False, warmup_minutes=90, warmup_bars=None, trader_id="NAUGHTY-PAPER", timeout_connection_secs=12, stop_event=None, on_bar_step=None) -> LiveResult`
  - Builds a Nautilus v2 `LiveNode` (`Environment.SANDBOX`) with native Rust `HyperliquidDataClient` + `SandboxExecutionClient` + `FundingLedgerFSM`.
  - Capability-driven subscriptions via `LiveSubscriptionPlan(quotes, trades, mark_prices, index_prices, funding_rates, poll_asset_ctxs, poll_tradfi, liquidations)`:
    - Streams live quotes (`spread`, `bid_sz`, `ask_sz`, `l1_depth_usd`), timeframe-aligned trade aggressor flow (`buy_vol`, `sell_vol`), mark/index prices (`mark_px`, `oracle_px`, derived `premium`), funding rates (`funding`), and companion-polled HIP-3 `metaAndAssetCtxs` (`oi`, `premium`) directly into `CompiledTape` via `naughty_set_aux(...)`.
    - When `plan.required_streams & {"liq_buy_usd", "liq_sell_usd"}` is non-empty and an `OxArchive` adapter is attached, `_LiveAuxBridgeStrategy` runs `OxArchiveLiveLiquidationStream`, accumulates per-bar `liq_buy_usd` / `liq_sell_usd` causally before bar evaluation, resets accumulators to `0.0` after each bar flush, and tears down cleanly in `on_stop()`.
  - When `hydrate_warmup=True` with an attached `OxArchive`, chronologically hydrates closed historical bars + aux streams (and resampled higher timeframes) into `CompiledTape` via `naughty_hydrate_warmup_frame(...)` and skips duplicate `request_bars(...)` on startup.
  - Pre-seeds attached `ParquetTradFi` / `YahooTradFi` reference symbols via `naughty_hydrate_warmup_frame(...)` before startup and periodically refreshes `YahooTradFi.fetch_latest()` via idempotent `naughty_update_reference_bar(...)`.
  - Lifecycle hooks: `stop_event: threading.Event | None` cleanly stops `LiveNode` when set externally (alongside `max_seconds`); `on_bar_step(ts_event, latest_closes)` fires after each flushed bar step.
  - Guards `state_dir` with exclusive non-blocking `StateDirLock` (`StateDirLockError` on contention), writes atomic `state.json` + `strategy_state.json` (temp file + `fsync` + `os.replace`) and structured `events.jsonl`, readable via `nt.load_live_state(state_dir)`.
- `nt.live(strat, *, confirm_live=True, private_key=None, stop_event=None, on_bar_step=None, ...) -> LiveResult`
  - Requires explicit `confirm_live=True`; uses native Rust `HyperliquidExecutionClient` on `Environment.LIVE`.
- `nt.verify_parity(strategy, *, data, timeframe, warmup_bars=None, restart_bar=None, capital=100_000.0, venue=None, fees=None, bar_timestamps="close", atol=1e-9) -> ParityReport`
  - Frozen `ParityReport(passed, mode, compared_bars, max_abs_diff, mismatches, batch_trades, hydrated_trades)`.
  - Verifies exact 3-way parity over post-warmup bars `[W .. N)` across: (a) full batch `[0 .. N)` (+ `BacktestEngine` trade/lifecycle check), (b) hydrated `[0 .. W)` + incremental `[W .. N)`, and (c) hydrated `[0 .. W)` + `[W .. R)` -> `on_save()` -> fresh `on_load()` -> `[R .. N)` for both Mode A signals/lifecycles/watches and Mode B `PortfolioModel` weights.

---

## 9. Statistical Validation Suite (`src/naughty/validation/`)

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
