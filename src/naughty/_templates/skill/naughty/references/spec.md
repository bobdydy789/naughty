# `naughty` — Unified DSL, Adapter & Live Runtime Specification (v0.3)

> Complete technical specification for `naughty` (`src/naughty/`): declarative strictly causal AST, auxiliary stream registry, pluggable adapters (`Hyperliquid`, `OxArchive`, `ParquetTradFi` / `YahooTradFi`), Rust-backed `nautilus_trader.indicators` & `nautilus_trader.analysis` tearsheets, and NautilusTrader v2 `LiveNode` paper/live execution.

---

## 1. Core Design Invariants

1. **Zero Implicit State Machines:** Every AST node, strategy spec, adapter capability descriptor, lifecycle FSM transition, and live session result is an immutable frozen dataclass (`slots=True`) or explicit algebraic sum type.
2. **Strict Causality (Zero Lookahead):**
   - Higher timeframes (`.tf("4h")`) step exclusively on closed bars; `.tf()` is strictly `>= base_timeframe`.
   - Lag operator `.lag(n)` requires `n >= 1`.
   - `OxArchive` L1 orderbook alignment enforces `snap_ts_ms <= bar_close_ms`; trades require `crossed is True` and deduplicate strictly on `(trade_id, order_id)`; derivatives endpoints are queried without `?interval=`.
   - `ParquetTradFi` / `YahooTradFi` stamp daily closes at `16:00 America/New_York` (UTC ns) and intraday bars at `open + bar_duration` (UTC ns), and backward-align causally (`ref_ts <= bar_ts`) onto finer base timeframes.
3. **Single Unified AST Across All Venues & Resolutions:** Microstructure (`buy_vol`, `sell_vol`, `spread`, `l1_depth_usd`), derivatives (`oi`, `premium`, `funding`, `liq_*`), cross-venue reference feeds (`^VIX`, `^VXN`, `NQ=F`, `QQQ`), and `bar` vs `tick` execution all compile through the exact same `nt.Strategy` -> `CompiledTape` -> `NaughtyStrategy` pipeline.
4. **Native NautilusTrader v2 Rust Backing:** Wraps Nautilus v2's compiled Rust `nautilus_trader.indicators`, `nautilus_trader.analysis` (`PortfolioAnalyzer` + Plotly `create_tearsheet`), `nautilus_trader.adapters.hyperliquid`, and `nautilus_trader.adapters.sandbox`.
5. **Safe Credential Hygiene:** API keys (`0XA_API_KEY`, `OXA_API_KEY`, `OXARCHIVE_API_KEY`) and private keys (`HL_PRIVATE_KEY`, `HYPERLIQUID_PRIVATE_KEY`) are lazy-loaded from env or `~/.env` only when needed, never logged, and redacted in `__repr__`.

---

## 2. Module Layout (`src/naughty/`)

| Module | Responsibility |
| :--- | :--- |
| `streams.py` | Auxiliary stream registry (`stream()`, standard stream leaves, `AUX_RESAMPLE_AGG`), `AuxStreamUpdate`, `AdapterCapabilities`, `AdapterDataBundle`, `AdapterProtocol`. |
| `expr.py` | Immutable typed AST (`Expr[float]`, `Expr[bool]`), `CooldownExpr` / `cooldown()`, `in_session(...)`, `hold(...)`, `when(...)`, `all_of`/`any_of`/`not_`, `bps()`, scoping (`.on()`, `.tf()`, `.lag()`, `.cooldown()`). |
| `ta.py` | Functional & fluent TA suite backed by Nautilus Rust indicators (`sma`, `ema`, `ewma`, `rma`, `wma`, `dema`, `hma`, `kama`, `vwma`, `bbands`, `std`, `atr`, `keltner`, `donchian`, `rsi`, `adx`, `median`, `sum_`, `ret`, `zscore`, `rolling_beta`), plus `@indicator(window=..., warmup=None, *, min_periods=None)` & checkpointable `StreamingUdf`. |
| `cs.py` | Universe-masked cross-sectional operators (`.cs.rank`, `.cs.zscore`, `.cs.demean`, `.cs.winsorize`, `.cs.scale`). |
| `portfolio.py` | Stateful Mode B `PortfolioModel` protocol (`BarSnapshot`, `BarHistoryEntry`, `PortfolioContext`), `CausalBarRollup`, frozen `SleeveSpec`, and `CompositePortfolioModel`. |
| `funding.py` | Explicit perpetual funding accounting (`FundingLedgerFSM`, `PerpFundingModule`, hourly `:00` settlement records). |
| `strategy.py` | Frozen `Strategy` (with typed `.compile(...) -> NaughtyStrategy`), `StrategyTemplate` (`@nt.strategy`, `Range`, `Choice`), Mode A (`.long`/`.short`, `.size`, `.stop_loss`, `.take_profit`, `.trailing_stop`, `.scale_out`, `.max_hold`, `.session_flatten`), Mode B (`.weights`, `.universe`), `.use(*adapters)`, `.resolution(...)`, and static `strat.inspect(...) -> StrategyPlan`. |
| `compiler.py` | DAG toposort + scoped CSE, flat NumPy `CompiledTape` (including O(1) `_CooldownExec` & expanding `StreamingUdf` serialization), `BarrierFSM`, Mode A `LifecycleFSM` (including 2-leg scale-out & dynamic TP), Mode B `RebalancerFSM`, `NaughtyStrategy` (`naughty_set_aux`, `naughty_hydrate_warmup_frames`, `on_save`/`on_load`). |
| `runner.py` | `nt.run(...)`, `nt.sweep(...)`, `PRESET_VENUES` (`HYPERLIQUID_HIP3`, `HYPERLIQUID_PERP`, `BINANCE_PERP`, `BINANCE_SPOT`, `BYBIT_PERP`, `EQUITY`), `Fees` (including negative maker rebates, `include_spread`, `stop_slip_offset`), `BacktestResult` (`.summary`, `.diagnose`, `.stats`, `.monthly`, `.trades`, `.equity_curve`, `.watched`, `.tearsheet`). |
| `adapters/` | `base.py` (causal alignment, dedup, resampling, tick synthesis), `oxarchive.py` (`OxArchive`, `OxArchiveClient`, `LiquidationTick`, `OxArchiveLiveLiquidationStream`), `hyperliquid.py` (`Hyperliquid`, fee presets, HIP-3 `metaAndAssetCtxs`, `discover_hl_universe`, `fetch_hl_listing_timestamps_ms`), `tradfi.py` (`ParquetTradFi`, `YahooTradFi`, `TradFi`). |
| `live.py` | `nt.paper(...)`, `nt.live(...)`, `LiveResult`, `LiveSubscriptionPlan`, `StateDirLock`, `StateDirLockError`, `load_live_state(...)`, `ParityReport`, `verify_parity(...)`, Nautilus v2 `LiveNode` + `HyperliquidDataClient` + `SandboxExecutionClient` / `HyperliquidExecutionClient` + live `OxArchiveLiveLiquidationStream` bridge + atomic JSON state & JSONL logs. |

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

Custom auxiliary streams are created with `nt.stream("custom_col")` (supports subscripting `nt.stream("custom_col")["SYM"]`, `.lag(n)`, `.tf(...)`, `.on("SYM")`, `.cs.*`).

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
3. **`ParquetTradFi(dir_or_map, *, symbols=None, default_tf="1d")` / `YahooTradFi(symbols, *, cache_dir=None, interval="1d")` / `TradFi(...)`**
   - Always `tradeable=False`.
   - Directory auto-discovery maps `^VIX` <-> `vix_1d.parquet`, `^VXN` <-> `vxn_1d.parquet`, `NQ=F` <-> `nqf_1h.parquet` / `nqf_1d.parquet`, `QQQ` <-> `qqq_1h.parquet` / `qqq_1d.parquet`, `^NDX` <-> `ndx_1d.parquet`, `^IRX` <-> `irx_1d.parquet`.

---

## 5. Session Clock, Mode A Exits & TA Suite

### DST-Aware Session Clock
- `nt.in_session(tz="America/New_York", start="17:00", end="09:24", *, exclude=("02:00-05:00",), sunday_start="18:00", skip_half_hour=False, weekdays=None) -> Expr[bool]`
  - Evaluates causally from each bar's UTC `ts_event` converted to `ZoneInfo(tz)`.
  - Overnight windows (`start > end`, e.g. `17:00` -> `09:24`) wrap cleanly across midnight.
  - `exclude` accepts strings (`"02:00-05:00"`) or tuples (`("02:00", "05:00")`).
  - `sunday_start="18:00"` excludes Sunday bars prior to `18:00` local time.
  - `skip_half_hour=True` excludes bars whose local minute is `:00` or `:30`.
- `strat.session_flatten("09:30", tz="America/New_York")` forces a clean market flatten at the session bell.

### Mode A Sizing, Dynamic TP & 2-Leg Scale-Out
- `.size(pct_equity=..., risk_pct=..., equal_weight=..., qty=...)`: `qty=` sizes fixed contract/coin units (e.g. `qty=20.0`).
- `.stop_loss(pct=|offset=|at=...)`
- `.take_profit(pct=|offset=|at=..., dynamic=False)`: `dynamic=True` re-evaluates the TP expression on each bar while open.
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
- **Rolling Reducers & Oscillators:** `median(x, n)` / `.median(n)`, `sum_(x, n)` / `.sum(n)`, `rsi(14)`, `adx(14)`, `ret(n)`, `ret_vol(n)`, `zscore(n)`, `rolling_beta(other, n)`.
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
- `.diagnose() -> dict[str, Any]`: structured metrics + OMS counters (`net_pnl`, `initial_capital`, `final_equity`, `sharpe`, `sortino`, `calmar`, `profit_factor`, `win_rate`, `expectancy`, `max_drawdown`, `max_drawdown_pct`, `t_stat`, `fee_drag_pct`, `stop_hits`, `tp_hits`, `scale_outs`, `session_flattens`, `max_hold_exits`, `signal_exits`, etc.).
- `.stats() -> dict[str, Any]`: full Nautilus Rust `PortfolioAnalyzer` statistics dictionary.
- `.monthly() -> pl.DataFrame`: monthly returns, net P&L, trade count, and win rate.
- `.trades() -> pl.DataFrame`: closed trade ledger.
- `.equity_curve() -> pl.DataFrame`: aligned equity & drawdown series.
- `.watched() -> pl.DataFrame`: aligned `(ts_event, symbol, ...)` telemetry from `.watch(...)`.
- `.tearsheet(path="tearsheet.html", *, title=None, theme="nautilus_dark") -> Path`: delegates to Nautilus v2's `nautilus_trader.analysis.tearsheet.create_tearsheet` (interactive Plotly HTML).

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
- `nt.verify_parity(strategy, *, data, timeframe, warmup_bars=None, restart_bar=None, capital=100_000.0, venue=None, fees=None, atol=1e-9) -> ParityReport`
  - Frozen `ParityReport(passed, mode, compared_bars, max_abs_diff, mismatches, batch_trades, hydrated_trades)`.
  - Verifies exact 3-way parity over post-warmup bars `[W .. N)` across: (a) full batch `[0 .. N)` (+ `BacktestEngine` trade/lifecycle check), (b) hydrated `[0 .. W)` + incremental `[W .. N)`, and (c) hydrated `[0 .. W)` + `[W .. R)` -> `on_save()` -> fresh `on_load()` -> `[R .. N)` for both Mode A signals/lifecycles/watches and Mode B `PortfolioModel` weights.
