---
name: naughty
description: >-
  Author, validate, backtest, parameter-sweep, tearsheet, and paper/live-deploy
  declarative trading strategies using naughty (the type-safe Python 3.15 DSL on
  NautilusTrader v2 with pluggable Hyperliquid, Binance, 0xArchive, and TradFi adapters).
  Use when writing, refactoring, debugging, optimizing, or deploying single-asset,
  microstructure/derivative, cross-venue (TradFi -> Hyperliquid), multi-timeframe,
  point-in-time (PIT) universe / cross-sectional factor, or multi-leg spread strategies with naughty.
---

# `naughty` Agent Runbook

`naughty` (`import naughty as nt`) compiles immutable, strictly causal `Expr[float]` / `Expr[bool]` DAGs into native `nautilus_trader` (`v2.0.0rc10` Rust/PyO3) `Strategy` instances for `BacktestEngine` (`nt.run` / `nt.sweep`), paper trading (`nt.paper`), and live trading (`nt.live`)—using **one unified AST** across OHLCV, microstructure/derivatives, cross-venue TradFi reference feeds, and bar/tick resolutions.

## 1. Agent Workflow Checklist

1. **Author immutable AST & attach adapters via `.use(...)`:** Compose OHLCV, auxiliary stream (`oi`, `premium`, `buy_vol`, `l1_depth_usd`), and reference-symbol (`close["^VIX"]`, `close["NQ=F"]`) expressions on `nt.Strategy` (or `@nt.strategy` template), and attach `.use(nt.Hyperliquid(...), nt.OxArchive(...), nt.ParquetTradFi(...))`.
2. **Validate statically BEFORE loading data:** Always call `plan = strat.inspect(timeframe="3m")` first. Check `plan.traded_symbols`, `plan.reference_symbols`, `plan.required_streams`, `plan.min_resolution`, and `plan.warnings`. When adapters are attached via `.use(...)`, any uncovered `required_streams` or missing `"tick"` resolution capability raises `CompilationError` immediately (with zero adapters attached, `plan.warnings` reminds you to pass aux streams via `data=` or `.use(...)`).
3. **Run backtest or parallel sweep:** Call `res = nt.run(strat, timeframe="3m")` (data auto-loads from attached adapters when `data=` is omitted) or `grid = nt.sweep(template, timeframe="3m", where=...)`.
4. **Inspect diagnostics & statistical validation:** Check `res.summary()`, `res.diagnose()`, `res.stats()`, `res.monthly()`, `res.trades()`, `res.watched()`, and tearsheets (`res.tearsheet("tearsheet.html")`). Gate overfitting before deployment with Layer-1 instant checks (`res.validate(n_trials=...)`, `grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()`, `nt.validation.ReturnLedger.from_runs(...)`) and Layer-2 re-simulation tests (`nt.mcpt(...)`, `nt.walk_forward(...)`, `nt.stress_test(...)`).
5. **Deploy to live paper/sandbox:** Call `live_res = nt.paper(strat, timeframe="1m", venue="hyperliquid"|"binance"|"okx"|..., universe_refresh_secs=300.0, state_dir="/tmp/paper_state", max_seconds=8)` to stream live venue data into Nautilus v2's Rust `SandboxExecutionClient` with atomic state persistence and dynamic listing refresh (use `nt.live(..., confirm_live=True)` for real execution).

## 2. Non-Negotiable Guardrails & Unit Conventions

- **Ratio vs price-point scales (ZERO ambiguity):**
  - `pct=` / `long_pct=` / `short_pct=` parameters, `nt.RiskLimits(max_drawdown_pct=..., max_daily_loss_pct=...)`, and `Fees(maker=..., taker=..., include_spread=False, stop_slip_offset=0.0, max_spread_bps=None)` are **decimal ratios (`0.0..1.0`)**: `0.03` = 3%, `nt.bps(0.9)` = `0.00009`. Negative maker rebates are valid: `Fees(maker=-nt.bps(0.01), taker=nt.bps(0.90), include_spread=True, stop_slip_offset=1.0)`. For dynamic/tiered fees, pass `fee_model=nt.TieredFeeModel(nt.TieredFeeConfig(mode="flat"|"tiered"|"empirical_spread", ...))` (CLI `backtest` / `run paper` / `run signal-feed` auto-discover module-level `FEE_MODEL` or `build_fee_model(strategy, **params)`). `nt.RiskLimits` USD fields (`max_daily_loss_usd`, `max_order_notional_usd`) and `allocated_capital` are in **USD**; reduce-only exits/flattens are never blocked by any limit or tripped breaker.
  - `offset=` / `long_offset=` / `short_offset=` parameters (e.g. `.stop_loss(offset=60.0)`, `be_offset=2.0`, `stop_slip_offset=1.0`) are in **raw quote price points**.
  - Auxiliary stream units from `OxArchive` & `Hyperliquid`:
    - `premium` & `funding`: **decimal ratios** (e.g. `+5 bps` is `0.0005`; `premium > 0.0` or `premium * 1e4 > 0.0`). On sub-hourly bars (`timeframe < 1h`, e.g. `1m`/`3m`/`5m`/`15m`), forward-filled `nt.funding` remains continuous across `:01..:59` for DSL guards while `PerpFundingModule` masks settlement strictly to `1x/hour` on exact `:00` UTC boundaries (or uses an optional `funding_settlement` column directly when provided).
    - `oi`, `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz`: **native unscaled coin units** (`OxArchive(legacy_nq_dir=...)` automatically unscales legacy `bid_sz`/`ask_sz` by `/ 1000.0`).
    - `l1_depth_usd`, `liq_buy_usd`, `liq_sell_usd`, `quote_vol`: **USD notional** (`l1_depth_usd = (bid_sz + ask_sz) * close`; `LiquidationTick.side == "short"` -> forced buy `liq_buy_usd`, `side == "long"` -> forced sell `liq_sell_usd`).
    - `force_cancels`: **non-negative count (`float64`)** of force-canceled orders per bar (`AUX_RESAMPLE_AGG["force_cancels"] = "sum"`, mapped from 0xArchive `/orders/{sym}/flow?interval=1m` `orders_force_canceled` or local deriv Parquet).
    - `spread`: **quote price points** (`ask - bid`, or causal `impact_ask_price - impact_bid_price` from OI snapshots on `OxArchive`'s fast `1m`/`>=1h` paths when neither L1 book sizes nor taker split are requested). Extended `OxArchive` / `Hyperliquid` streams also register `mid_px`, `impact_bid`, `impact_ask`, `impact_spread_bps` (bps), positioning (`pos_long_entry`, `pos_short_entry`, `pos_long_t10`, `pos_short_t10`, `pos_degraded`, `oi_one_side_usd`), order-flow (`of_*`), `vwap_breadth_pct`, `liq_*_24h_usd`, `maj_liq_*_15m_usd`, `venue_is_hip3`, and liquidation/trigger book reductions (`s2_fuel_up_usd`, `s2_fuel_dn_usd`, `s3_trigger_skew_2pct`).
- **Bar Freshness, Listing Seasoning & PIT Universe:**
  - **Monotonic seasoning vs contiguous streak:** Always use `nt.listing_age(symbol=None)` or `nt.Universe(min_age="30d")` (`"168h"`, or bar count `int`/`"60b"`) for **listing seasoning**—it tracks strictly monotonic elapsed days `(ts_event - first_valid_ts_ns) / 86_400e9` (or non-ffilled valid bars seen) since a symbol's first finite bar (`NaN` pre-listing) and **never resets on transient gaps** or `missing_bar="skip"`. By contrast, `nt.active_age(symbol=None)` counts contiguous finite active bars (`1.0, 2.0, ...`) and **resets to `0.0` on any gap**, while `nt.stale_bars(symbol=None)` counts consecutive forward-filled bars (`0.0` fresh, `1.0+` ffilled, `NaN` stale/absent).
  - **Two-phase PIT liveness (`nt.Universe`):**
    1. *At reconstitution (`every` / `anchor`)*: candidate `i` must satisfy `min_age`, `where[i]`, `isfinite(by[i])`, base-TF freshness, **and** fresh non-ffilled activity (`step_active & ~bar_is_ffilled`) across every higher timeframe referenced inside `Universe.by` (a coin delisting mid-day is never picked on a forward-filled `1d` bar). Underfill (`eligible_count < min_size`) emits all-`False` on that bar *without* advancing the latched bucket so transient outages retry on the next clean bar while preserving `prev_latched` for `buffer` hysteresis.
    2. *Between reconstitutions*: latched members remain tradable only while within `Universe.max_stale` (defaults to `"1d"` when `top`/`bottom` is set, `None` otherwise; pass `max_stale=None` explicitly to opt out) and `ffill_limit`. Breaching `max_stale` or `ffill_limit` triggers **immediate mid-cycle delisting flattens** (`diagnose()["universe_drop_exits"]`): Mode B flattens open legs via `reduce_only` market orders *before* the `every=` boundary check, and Mode A cancels resting `ENTRY_WORKING` / OCO entry orders under both `on_drop="hold"` and `"exit"` (freeing `max_slots`) while market-closing open positions when stale or `on_drop="exit"`.
  - **Two-stage `.cs` scoping & `.tf(...).cs.*` ordering rule:** Stage-1 `Universe.by` may freely compose `.cs.*` operators (e.g. `by=dvol_7d.cs.rank() + oi_usd_7d.cs.rank()`), which mask strictly against `Universe.where` (`SlotSpec.uni_mask_slot`) so unseasoned/illiquid coins rejected by `where` never distort Stage-1 percentiles; all Stage-2 `.cs.*` operators (in both Mode B `.weights(...)` and Mode A `.long`/`.short`/`.size(rank_by=...)`) mask strictly against the latched Stage-1 PIT universe mask. In Stage 2, **ALWAYS** apply `.tf(...)` *before* `.cs.*`: write `expr.tf("1d").cs.rank()`, **NEVER** `(expr.cs.rank()).tf("1d")` (statically rejected with `InvalidExprError` because HTF sub-tapes step before the base-TF PIT universe mask).
  - `ffill_limit` (`int | str | None`, resolved via `naughty.expr.resolve_ffill_limit(ffill_limit, timeframe)`) accepts either a non-negative bar count OR a wall-clock duration string (`"1h"`, `"30m"`, `"90s"` -> `ceil(duration_ns / tf_ns)` bars). Mode B `stale_position="flatten" | "hold"` (default `"flatten"`) controls whether symbols stale beyond `ffill_limit` flatten open positions or hold them without submitting orders across `compile`, `run`, `sweep`, `paper`, `live`, `verify_parity`, and Layer-2 validation runners.
- **Asset-Class Annualization:** `BacktestResult` Sharpe/Sortino automatically annualize using `365.25d` (24/7) for crypto venues and `252d x 6.5h` RTH (or `252` on daily bars) for `AssetClass.EQUITY` (`"EQUITY"`, `"NASDAQ"`, `"NYSE"`), which also forward `VenueSpec.margin_init`/`margin_maint`.
- **Causal Stateful Ops, Session Ranges & Expanding UDFs:**
  - `expr.cooldown(bars)` / `nt.cooldown(source, bars)` requires `Expr[bool]` and integer `bars >= 1` (raises `InvalidExprError` otherwise). Greedy non-retriggering refractory lockout: fires at `t`, suppresses `t+1..t+bars-1`, re-arms at `t+bars`, with `warmup == source.warmup` and full `on_save()`/`on_load()` persistence.
  - `expr.value_when(cond, *, reset=None)` / `nt.value_when(source, when, *, reset=None)` is a strictly causal O(1) stateful float latch initialized to `NaN` with full `.tf()`/`.on()`/`on_save()`/`on_load()` support. On same-bar conflict (`when[t]` and `reset[t]` both True), `reset` clears first and a finite `source[t]` latches immediately.
  - `nt.session_range(tz, start, end, *, weekdays=None, high_expr=None, low_expr=None)` returns `SessionRangeOutput(high, low, mid, width)` (with `.on(symbol)` and `.tf(tf)`), accumulating running intraday highs/lows over inclusive close-timestamp bounds `[start, end]`, resetting on each new session (including overnight wraps—where `weekdays` filters by the session's anchor weekday—DST transitions, and missing-bar gaps), and holding the completed session range until the next session starts.
  - `@nt.indicator(window=W, warmup=None, *, min_periods=None)`: when `min_periods` is omitted, legacy `warmup >= window` holds; when `min_periods` is provided, requires `1 <= min_periods <= window`, emits as soon as `valid_count >= min_periods` using causal prefix slices of length `min(valid_count, window)`, and round-trips cleanly across `on_save()`/`on_load()`.
- **Explicit price keyword required:** `nt.Order.limit()` and `nt.Order.stop()` require **exactly one** of `pct=`, `offset=`, or `at=`. `.stop_loss()` and `.take_profit()` require **either** one shared keyword (`pct=`, `offset=`, or `at=`) **or** Mode-A-only directional keywords (`long_pct=`/`short_pct=`, `long_offset=`/`short_offset=`, `long_at=`/`short_at=`, or `long=`/`short=` taking `nt.PriceRule` instances—at most one specifier per side, asymmetric one-sided configs allowed, never mixing shared and directional kwargs; Mode B `.weights()` only supports shared `.stop_loss`). `.trailing_stop()` accepts shared `pct=` or `offset=` only.
- **Strict `Expr[float]` vs `Expr[bool]`:**
  - `Expr.__bool__` raises `TypeError`: **NEVER** use Python `and`, `or`, `not`, `if expr:`, `min()`, or `max()`.
  - Combine booleans with `nt.all_of(*conds)`, `nt.any_of(*conds)`, `nt.not_(cond)`.
  - **NEVER** apply arithmetic (`+`, `-`, `*`, `/`) to `Expr[bool]`; use `.as_float()` or `nt.when(c1, v1).when(c2, v2).otherwise(default)`.
- **Scoping, causality & reference symbols (`TradFi -> HL`):**
  - Subscript `field["SYM"]` works on ALL leaf streams (`open_`, `high`, `low`, `close`, `volume`, `oi`, `premium`, `l1_depth_usd`, `nt.stream("...")`), never on compound expressions (use `.on("SYM")` on compound expressions).
  - Symbols served by `ParquetTradFi` / `YahooTradFi` / `TradFi` always have `tradeable=False` and become `plan.reference_symbols`—they can NEVER receive orders!
  - Coarser TradFi reference feeds (`1d` `^VIX`/`^VXN`, `1h` `NQ=F`/`QQQ`) are causally backward-aligned (`ref_ts <= bar_ts`, prior US `16:00 ET` close for `1d`, closed bar end for `1h`) whether written as `close["^VIX"] / close["^VXN"]` or `(close["^VIX"] / close["^VXN"]).tf("1d")`. `ParquetTradFi(dir_path)` defaults to `default_tf="1d"` (so daily macro pairs stay on identical frequency); use `.tf("1h")` or an explicit dict map (e.g. `nt.ParquetTradFi({"NQ=F": ".../nqf_1h.parquet", "^VIX": ".../vix_1d.parquet", "^VXN": ".../vxn_1d.parquet"})`) to mix hourly futures with daily volatility indices cleanly!
  - **NEVER** use nested `.tf()`, sub-base `.tf()` (`tf < timeframe`), re-binding `.on()`, or `.lag(n)` with `n < 1`.
- **Intent modes & parameter templates:**
  - **Mode A** (`.long`/`.short` + `.size`) and **Mode B** (`.weights`) are mutually exclusive.
  - `.size(...)` accepts `pct_equity=`, `risk_pct=` (requires shared or per-active-side `.stop_loss`), `equal_weight=True`, or `qty=` (fixed coin/contract units, e.g. `.size(qty=20.0)`).
  - `@nt.strategy` parameters use `Annotated[int, nt.Range(start, stop, step)] = default` (`stop` is inclusive) or `nt.Choice(*opts)` and return a `StrategyTemplate`. Build concrete strategies via `tmpl(...)`.

## 3. Quick API Reference

| Module / Surface | Exact Signatures & Contracts |
| :--- | :--- |
| **Core Streams & Logic** (`nt.*` / `naughty.streams`) | OHLCV leaves: `open_`, `high`, `low`, `close`, `volume`. Bar-freshness & seasoning leaves: `nt.listing_age(symbol=None)` (monotonic elapsed days since first finite bar; never resets on gaps), `nt.stale_bars(symbol=None)`, `nt.active_age(symbol=None)`. Standard auxiliary stream leaves: `oi`, `premium`, `funding`, `oracle_px`, `mark_px`, `spread`, `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz`, `l1_depth_usd`, `liq_buy_usd`, `liq_sell_usd`, `force_cancels`, plus custom/extended `nt.stream("name")` (e.g. `nt.stream("quote_vol")`, `nt.stream("impact_spread_bps")`). Cross-sectional `.cs.*` (on `Expr[float]`; EVERY operator accepts optional per-operator `where: Expr[bool] \| None = None` intersected with the active stage universe mask): `.rank(pct=True, *, where=None)`, `.zscore(*, where=None)`, `.demean(*, where=None)`, `.winsorize(p=0.05, *, where=None)`, `.top(k, *, where=None)`, `.bottom(k, *, where=None)`, `.scale(gross=1.0, max_abs=None, *, where=None)`, `.neutralize(factor, *, gross=None, max_abs=None, where=None)` (projects out `factor` with optional cap & gross target), `.long_short(*, top=None, bottom=None, sides="both"\|"long"\|"short", gross=1.0, max_abs=None, weight_by=None, where=None)` (tie-safe single-sort disjoint L/S or 1-sided portfolio; `top`/`bottom` accept `int >= 1` or float quantile in `(0, 0.5]` for `"both"` / `(0, 1.0]` for 1-sided, defaulting to `0.2`; pre-filters `isfinite(weight_by) & (weight_by > 0)` and caps both legs symmetrically under `max_abs` so `sum(w) == 0.0`), `.sum(*, where=None)`, `.mean(*, where=None)` (all NaN-safe; `.sum()`/`.mean()` broadcast across active lanes and emit `NaN`—never `0.0`—when zero active lanes are finite). Logic & durations: `nt.all_of(*c)`, `nt.any_of(*c)`, `nt.not_(c)`, `nt.when(c, v).when(...).otherwise(d)`, `nt.hold(enter, exit, *, on_conflict="exit"\|"enter")`, `expr.cooldown(bars)` / `nt.cooldown(source, bars)`, `expr.value_when(cond, *, reset=None)` / `nt.value_when(source, when, *, reset=None)` (O(1) float latch), `nt.bps(x)`, `naughty.expr.parse_wall_duration_ns(spec)`, `naughty.expr.resolve_ffill_limit(ffill_limit, timeframe)`. |
| **Session Clock & Range** (`nt.*`) | `nt.in_session(tz="America/New_York", start="17:00", end="09:24", *, exclude=(), exclude_dates=(), exclude_month_days=(), sunday_start=None, skip_half_hour=False, weekdays=None) -> Expr[bool]`. `exclude` accepts `["02:00-05:00"]` or `[("02:00", "05:00")]`; `exclude_dates` accepts exact local dates (`"YYYY-MM-DD"` / `date`); `exclude_month_days` accepts recurring annual holidays (`"MM-DD"` / `(month, day)`). `nt.session_range(tz, start, end, *, weekdays=None, high_expr=None, low_expr=None) -> SessionRangeOutput(high, low, mid, width)`. Strategy method: `.session_flatten("09:30", tz="America/New_York")`. |
| **TA Suite & Custom UDFs** (`from naughty.ta import ...` & `Expr.*` methods) | Rust-backed MAs: `sma(x, n)`, `ema(x, n)`, `ewma(x, *, alpha=None, span=None, halflife=None, com=None)`, `rma(x, n)`, `wma(x, n)`, `dema(x, n)`, `hma(x, n)`, `kama(x, n)`, `vwma(price, n)`. Volatility & channels: `bbands(x, period=20, k=2.0, *, ddof=1, ma="sma"\|"ema")` (returns 4-tuple `BBandsOutput(upper, mid, lower, width)` + `.middle`/`.pct_b`; **prefer attribute access** `bb.middle, bb.upper, bb.lower`), `std(x, period, *, ddof=1)`, `atr(period=14, *, method="wilder"\|"sma"\|"ema")`, `sma_atr(period=14)`, `keltner(period=20, mult=2.0, atr_period=14)` (3-tuple `(middle, upper, lower)`), `donchian(period=20)` (3-tuple `(middle, upper, lower)`). Rolling & masked stats: `median(x, n)` / `.median(n)`, `sum_(x, n)` / `.sum(n)`, `rsi(14)`, `adx(14)`, `ret(n)`, `zscore(n)`, `rolling_beta(other, n)`, plus `masked_mean`, `masked_sum`, `masked_std`, `masked_max`, `masked_min` (`source, where, period, *, lookback=None`; scans a bounded `lookback` calendar-bar ring buffer defaulting to `max(period * 2, period + 14)`—pass a larger `lookback=` for sparse `<50%` masks, and note `plan.warmup_by_tf` reports `period` bars so live hydration may need `lookback` bars) and `weekday_mask(tz="UTC", *, closed_bar=True)` (`closed_bar=True` requires `tz="UTC"` for `00:00Z`-closing `.tf("1d")` bars on 24/7 perps; pass `closed_bar=False` for intraday or non-UTC bars). Custom causal UDFs: `@nt.indicator(window=W, warmup=None, *, min_periods=None)`. |
| **Mode A Exits & Sizing** (`nt.Strategy`) | `.long(enter=..., exit=False, order=..., reenter=..., on_opposite=...)`, `.short(enter=..., exit=False, ...)`, `.entry_conflict("skip"\|"oco")` (opt-in two-sided `ContingencyType.OCO` stop/limit straddle entries when both `long.enter` and `short.enter` fire on the same flat bar; requires non-market orders on both sides and `sl_anchor="fill_price"`), `.size(pct_equity=\|risk_pct=\|equal_weight=\|qty=...)`, `.stop_loss(pct=\|offset=\|at=\|long=\|short=\|long_pct=\|short_pct=\|long_offset=\|short_offset=\|long_at=\|short_at=..., sl_anchor="fill_price"\|"limit_price", dynamic=False)` (`dynamic=True`: Mode A + `sl_anchor="fill_price"` only, not with `.scale_out`; re-rests the stop order at the expression each bar close so it fills intrabar at its level or the gap open; non-finite at entry enters unprotected, later keeps the last stop; `at=` may cross entry for ratchets) (plus Mode-B `ref="rebalance_px"`, `cooldown="next_rebalance"`, `resting=True` for venue-side reduce-only `StopMarketOrder`s), `.take_profit(pct=\|offset=\|at=\|long=\|short=\|long_pct=\|short_pct=\|long_offset=\|short_offset=\|long_at=\|short_at=..., dynamic=False)`, `.trailing_stop(pct=\|offset=...)`, `.scale_out(fraction=0.5, *, target=None, long_target=None, short_target=None, pct=None, offset=None, at=None, be_trigger=None, long_be_trigger=None, short_be_trigger=None, be_offset=0.0, runner_target=None, long_runner_target=None, short_runner_target=None, runner_max_hold=None)`, `.max_hold(duration=None, *, long=None, short=None)` (e.g. `.max_hold("30b")` or `.max_hold(long="60b", short="180b")`), `.session_flatten("09:30", tz="America/New_York")`, `.resolution("auto"\|"bar"\|"tick")`, `.use(*adapters)`, `.watch(**exprs)`, `.compile(..., ffill_limit=None, stale_position="flatten", risk_limits=None, flatten_on_stop=False, allocated_capital=None, isolate_positions=False) -> NaughtyStrategy`. |
| **PIT Universe & Mode B Weights** (`nt.Universe`, `nt.Strategy`) | `nt.Universe(where=None, by=None, top=None, bottom=None, every=None, anchor=None, buffer=0, min_age=None, min_size=None, max_stale=..., on_drop="hold"\|"exit", exclude=())` (aliased `naughty.strategy.UniverseSpec`; `naughty.strategy.UniverseDropPolicy = Literal["hold", "exit"]`) + typed constructors `nt.Universe.top_k(k, /, *, by=..., where=None, every=None, anchor=None, buffer=0, min_age=None, min_size=None, max_stale="1d", on_drop="hold", exclude=())` and `nt.Universe.bottom_k(k, /, *, by=..., ...)`. Defaults when ranked (`top` or `bottom` set): `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` re-evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for multiples of `7d`/`1w`, else `1970-01-01`), `max_stale="1d"` (`None` when unranked; explicit `max_stale=None` opts out). `Strategy.universe(spec, /)` or `Strategy.universe(*, where=..., by=..., top=..., bottom=..., every=..., anchor=..., buffer=..., min_age=..., min_size=..., max_stale=..., on_drop=..., exclude=...)` applies to BOTH Mode A (requiring `.size(..., rank_by=...)` when `max_slots` is paired with a ranked `Universe`) and Mode B (`.weights(target=None, *, model=None, every=None, drift=None, rel_drift=None, always_close_zero=True, drift_mode=None, order=Order.market())` supporting `Order.market()`, `Order.post_only(offset_bps=0.0, fallback_after_secs=None)`, `Order.limit_chase(offset_bps=0.0, chase_interval_secs=2.0, max_chases=3, fallback_to_market=True)`, and `Order.twap(slices=4, interval_secs=15.0, post_only=False, offset_bps=0.0)`). |
| **Multi-Sleeve Mode B Composition** (`nt.*` / `naughty.portfolio`) | `nt.CausalBarRollup(target_timeframe, *, base_timeframe=None, sum_streams=(), sum_funding=True)` (`.ingest()`, `.ingest_all()` for multi-bucket gap-flushes across skipped boundaries, `.flush_pending(before_ts)`, `.save_state()`, `.load_state()`, `.reset()`). `nt.SleeveSpec(name, model, *, timeframe=None, weight_scale=1.0, enabled=True)`. `nt.CompositePortfolioModel(sleeves, *, base_timeframe="1m", max_long_weight_per_symbol=None, max_short_weight_per_symbol=None, max_gross_leverage=None, cap_mode="sleeve_gross"\|"net", exclude_symbols=(), allocator=None)` (`.paused`, `.sleeve_weights`, `.save_state()`, `.load_state()`, `.reset()`). Dynamic vol targeting: `naughty.portfolio.SleeveAllocator` protocol + `nt.EwmaVolTargetAllocator(config=None, *, target_vol=0.15, sleeve_mix={}, fast_halflife_days=10.0, slow_halflife_days=40.0, winsor_sigma=3.0, min_days=5, annualization_days=365.0, min_scale=0.0, max_scale=3.0, max_total_scale=None)` / `nt.EwmaVolTargetConfig`. |
| **Pluggable Adapters** (`nt.*` / `naughty.adapters`) | `nt.Binance(market="usdm"\|"coinm"\|"spot", cache_dir=None, fees=None, fee_preset=None, include_funding=True, include_daily=False, symbols=None)` (aliased `nt.BinanceVision`; `supports_live=True`, `supports_execution=True`; `naughty.adapters.BINANCE_FEE_PRESETS` including `"tradfi_perp"` 0/4 bps, `naughty.adapters.build_nautilus_binance_configs(..., spot_market_data_mode=...)`): fetches free `data.binance.vision` klines (auto-shifted to bar-close UTC ns, exposing `nt.stream("quote_vol")` across `usdm`/`coinm`/`spot`) + snapped 4h/8h `fundingRate` (`funding` + `funding_settlement`) with offline Parquet caching, plus `.discover_symbols(*, refresh=False) -> tuple[str, ...]` (paginated S3 `CommonPrefixes` historical catalog discovery including delisted pairs, 24h TTL cache + offline fallback, auto-used when `symbols=None` on dynamic/CS plans) and live/paper Nautilus client factories. Generic live venues (`naughty.adapters`): `LiveVenueAdapter` protocol, `NautilusVenue(venue, ...)` (auto-discovers any installed Nautilus data/exec factory such as `"okx"`, `"bybit"`, `"kraken"`), `resolve_live_venue(...)`, `list_supported_nautilus_venues()`. `nt.Hyperliquid(hip3=True, environment="mainnet"\|"testnet", fee_preset="retail_tt"\|"median_tt"\|"conserv_tm"\|"vip_tt")` with `.discover_universe(..., include_delisted=False)`, `.fetch_listing_timestamps_ms(...)`, bulk `.fetch_all_asset_ctxs(...)` (`impact_bid`/`impact_ask`/`impact_spread_bps`/`mid_px`), native WS `HyperliquidAllDexsAssetCtxs`, and sub-minute `< 1m` (`5s`) trade-bar synthesis (`naughty.adapters.HyperliquidLiveTradeBarStream`, `HyperliquidTradeBarAggregator`, `SynthesizedBar`, `is_sub_minute_timeframe`). `nt.OxArchive(api_key=None, cache_dir=None, legacy_nq_dir=None, *, bars_dir=None, deriv_dir=None, symbols=None, poll_interval_secs=60.0)` with `.discover_symbols() -> tuple[str, ...]` (delisted-inclusive historical discovery from `hl_1h_all.parquet` / local cache, auto-used when `symbols=None`), native `>=1h` & `1m` fast paths, `hydrate_warmup_bulk`, extended barbell/positioning/order-flow/book streams, live WS `naughty.adapters.OxArchiveLiveLiquidationStream`, and `LiveAuxPollerProtocol` REST polling. `nt.ParquetTradFi(dir_or_map, *, symbols=None, default_tf="1d")`, `nt.YahooTradFi(symbols, *, cache_dir=None, interval="1d")`, `nt.TradFi(...)`. |
| **Backtest, Sweep, Fees & Tearsheets** (`nt.*`) | `nt.run(strat, *, data=None, timeframe, symbol=None, symbols=None, instruments=None, start=None, end=None, duration=None, missing_bar="ffill", ffill_limit=None, stale_position="flatten", capital=100_000.0, venue=None, fees=None, fee_model=None, ...) -> BacktestResult` (accepts Polars/pandas frames, dicts, `AdapterDataBundle`, or Nautilus `ParquetDataCatalog` with Arrow IPC pushdown). `nt.sweep(template, *, data=None, timeframe, where=None, max_workers=None, start=None, end=None, duration=None, ffill_limit=None, stale_position="flatten", fee_model=None, ...) -> SweepResult`. Dynamic/tiered fees: `nt.TieredFeeModel(config=..., *, rate_provider=None, spread_provider=None, schedule_by_sym=None, tier_schedule_by_sym=None)` + `nt.TieredFeeConfig(mode="flat"\|"tiered"\|"empirical_spread", ...)` + `nt.FeeTierMode`. `start`/`end` (`str \| datetime \| date`; date-only `"YYYY-MM-DD"`/`date` spans full UTC day `[00:00:00Z, 23:59:59.999999999Z]`, ISO-8601/`datetime` exact UTC ns with naive treated as UTC; `start > end` -> `InvalidExprError`, empty sliced tradable base series -> `CompilationError`) and wall-clock `duration` (`'24h'`, `'7d'`, `'1d12h'`, `'2h30m'`, `timedelta`—rejects all three of `start`+`end`+`duration`, zero/negative, and bar-based `'10b'`; anchors to `now(UTC)` for adapters or dataset `max_ts` for local `data=`) causally slice explicit `data=` (OHLCV + `aux` frames/`BarArraySeries` + non-adapter ticks) to inclusive `[start, end]` before HTF resampling. `BacktestResult`: `.summary()`, `.diagnose()` (includes `net_pnl`, `sharpe`, `win_rate`, `max_drawdown`, `skewness`, `kurtosis`, OMS counts; Sharpe/Sortino auto-annualize `252d x 6.5h` RTH for `AssetClass.EQUITY` vs `365.25d` for crypto), `.stats()`, `.monthly()`, `.trades()`, `.equity_curve()`, `.watched()`, `.tearsheet(path=None, *, format="auto", title=None, theme="auto", benchmark=None, width=80)` (zero-dep terminal Braille, Markdown, or CDN uPlot HTML with IBM Plex Mono & auto light/dark theme), `.drawdowns(top=5)`, `.tearsheet_stats(benchmark=None)`, plus `.psr()`, `.dsr()`, `.bootstrap()`, `.trade_mc()`, `.stability()`, `.validate()`. `SweepResult`: `.to_polars()`, `.best()`, `.dsr()`, `.rademacher()`, `.pbo()`, `.plateau()`, `.to_ledger()`, `.returns_frame()`, `.export_returns()`. Venue presets: `"HYPERLIQUID_HIP3"`, `"HYPERLIQUID_PERP"`, `"HYPERLIQUID"`, `"BINANCE_PERP"`, `"BINANCE_SPOT"`, `"BINANCE"`, `"BYBIT_PERP"`, `"EQUITY"`, `"NASDAQ"`, `"NYSE"`. |
| **Statistical Validation** (`nt.*` / `naughty.validation`) | **Layer 1 (`naughty.validation.*` or methods on `BacktestResult`/`SweepResult`; instant, zero re-runs; all results support `.summary()` & JSON-safe `.to_dict()`):** `nt.validation.probabilistic_sharpe_ratio(returns, *, periods_per_year, benchmark_sharpe=0.0, confidence=0.95) -> PSRResult` (Pearson kurtosis + `min_trl_bars`/`min_trl_years`); `nt.validation.deflated_sharpe_ratio(returns, *, periods_per_year, n_trials=1, n_effective_trials=None, sr_variance=None, trial_sharpes=None, confidence=0.95) -> DSRResult` (annualized `sr_variance`/`trial_sharpes`, clamped `expected_max_sharpe >= 0`); `nt.validation.estimate_effective_trials(return_matrix) -> float`; `nt.validation.block_bootstrap(returns, *, periods_per_year, n_boot=1000, block_len=None, method="stationary"\|"circular", confidence=0.95, kelly_frac=0.5, seed=42) -> BootstrapResult` (Politis–Romano stationary / circular CIs + Carver left-tail `lower_tail_ratio`/`left_tail_ok`, `kelly_frac` in `[0.05, 2.0]`); `nt.validation.trade_monte_carlo(trade_pnls, *, initial_capital=100_000.0, n_sims=1000, ruin_drawdown=0.25, seed=42) -> TradeMonteCarloResult`; `nt.validation.stability_report(returns, *, periods_per_year, trade_pnls=None, trade_sides=None, n_blocks=6, top_pct=0.05) -> StabilityResult` (LOBO trimmed mean, outlier dependence, L/S asymmetry); `nt.validation.cscv_pbo(returns_matrix, *, periods_per_year, n_partitions=16, metric="sharpe"\|"total_return", max_combinations=13_000, seed=42) -> PBOResult`; `nt.validation.rademacher_complexity(returns_matrix, *, periods_per_year, metric="sharpe"\|"mean_return", n_draws=10_000, block_len=1, block_lengths=(1, 4, 16), delta=0.05, kappa=None, seed=42) -> RademacherResult` (duplicate-invariant antithetic Rademacher complexity `R`, `2R` search haircut, Massart bound, block sensitivity, and optional bounded lower bound); `nt.validation.parameter_plateau(param_rows, scores, *, metric="sharpe", maximize=None) -> PlateauResult`; `nt.validation.ReturnLedger` (`from_runs(*runs)`, `from_matrix(...)`, `load(*paths)`, `.save(path)`, `.to_polars()`, `.candidates_polars()`, `.aligned_return_matrix()`, `.rademacher()`, `.dsr()`, `.pbo()`). **Layer 2 (engine-level, top-level `nt.*`):** `nt.permute_bars(bars, *, seed=None, start_index=0, permute_volume=True, permute_aux=False)` (Timothy Masters OHLCV log-return permutation with multi-asset presence-mask synchronization); `nt.mcpt(strategy_or_template, *, data=None, timeframe, n_perms=200, metric="sharpe", maximize=None, seed=42, start_index=0, oos_start=None, permute_volume=True, permute_aux=False, max_workers=None, ...)` -> `MCPTResult` (`mode="fixed"\|"in_sample"\|"oos"`, Phipson–Smyth p-value); `nt.walk_forward(strategy_or_template, *, data=None, timeframe, n_splits=5, train_ratio=0.7, anchored=False, embargo_bars=0, warmup_bars=0, metric="sharpe", ...)` -> `WalkForwardResult` (`.oos_equity_curve()`, `.to_polars()`, `wfe`); `nt.stress_test(strategy, *, data=None, timeframe, multipliers=(1.0, 1.5, 2.0, 3.0), metric="sharpe", ...)` -> `StressResult` (scales `VenueSpec.fees`, reports `breakeven_multiplier` & `survives_2x`). |
| **Paper, Signal Feed, Live & Parity** (`nt.*` / `naughty.live`) | `nt.paper(strat, *, timeframe="1m", instruments=None, symbol=None, symbols=None, venue=None, api_key=None, api_secret=None, api_passphrase=None, universe_refresh_secs=None, capital=100_000.0, fees=None, fee_model=None, settle_funding=True, ffill_limit=None, stale_position="flatten", state_dir=None, run_name=None, max_seconds=None, hydrate_warmup=False, warmup_minutes=90, warmup_bars=None, stop_event=None, on_bar_step=None, stale_stream_recovery=None, stale_feed_timeout="auto", equity_snapshot_interval_secs=60.0, equity_raw_retention_secs=604_800.0, equity_downsample_bucket_secs=3_600.0, events_max_bytes=10_485_760, events_backup_count=5, cache_database_config=None, data_engine_config=None, exec_engine_config=None, risk_limits=None, flatten_on_stop=False, allocated_capital=None, isolate_positions=False, signal_feed=None) -> LiveResult` (defaults to Hyperliquid or accepts `"binance"`, `"okx"`, `nt.Binance(...)`, `NautilusVenue(...)`; hot-adds newly listed contracts without restart via `universe_refresh_secs` + `NaughtyStrategy.naughty_add_symbols()`; auto-synthesizes sub-minute `< 1m` bars like `5s` via Hyperliquid `trades` WS, polls `LiveAuxPollerProtocol` adapters, emits `sd_notify` `READY=1`/`WATCHDOG=1`/`STOPPING=1` heartbeats under systemd, and raises `nt.StaleFeedError` on silent WS stalls). `nt.signal_feed(strat, *, host="127.0.0.1", port=8765, account=None, auth_token=None, symbol_map=None, max_notional_usd=None, advertise_url=None, exec_style="market", disconnect_flatten_after_ms=30_000, announce=True, **paper_kwargs) -> LiveResult` + `nt.TradeGwSignalFeed(...)` / `naughty.live.SignalFeedProtocol` (zero-lag WebSocket `desired_position` broadcast to `trade-gw` on position changes + bar-close heartbeats, printing a single `naughty-import:v1:...` token). `nt.live(strat, *, confirm_live=True, venue=None, private_key=None, api_key=None, api_secret=None, api_passphrase=None, universe_refresh_secs=None, ffill_limit=None, stale_position="flatten", stop_event=None, on_bar_step=None, max_retries=None, reconciliation=None, reconciliation_lookback_mins=None, risk_limits=None, flatten_on_stop=False, allocated_capital=None, isolate_positions=False, ...) -> LiveResult`. **Risk circuit breakers & emergency flatten:** `nt.RiskLimits(max_drawdown_pct=None, max_daily_loss_pct=None, max_daily_loss_usd=None, max_order_notional_usd=None, max_gross_leverage=None, max_consecutive_rejections=None, on_trip="flatten_and_halt"\|"halt", stop_on_trip=False)` (`naughty.compiler.RiskGuard`, `RiskOnTrip`; reduce-only exits/flattens are never blocked; shared-account isolation via `allocated_capital` & `isolate_positions`); `naughty.live.flatten_run(state_dir, *, timeout=15.0, force=False, clean=False, reason="cli_flatten") -> FlattenResult`, `stop_run(..., flatten=False)`, and `.flatten_request` (`write_flatten_request`, `consume_flatten_request`, `has_flatten_request`). **Persistence, checkpoint validation, SQLite WAL ledger & parity:** `naughty.live.load_strategy_state(..., expected_strategy_name=..., expected_timeframe=..., expected_plan_hash=...)` validates `STRATEGY_STATE_VERSION` / `STRATEGY_STATE_ENVELOPE_VERSION` and `naughty.compiler.compute_plan_fingerprint(...)`, raising `naughty.compiler.CheckpointCompatibilityError` on mismatch; SQLite WAL `<state_dir>/ledger.db` (automatic when `state_dir` is set; tracks fills, trades, hourly funding attribution via `FundingRecord`, external capital flows via `CapitalFlowRecord`/`LedgerSummary.net_capital_flows`, throttled 60s-default `equity_snapshots` & drawdown-preserving `compact_equity_snapshots`), rotating `events.jsonl`, `naughty.live.LiveLedger`, `LiveLedgerReader`, `SystemdNotifier`, `StaleFeedError`, `RunStatus`, `RunManifest`, `StateDirLock`, `StateDirLockError`, `nt.load_live_state(state_dir)`, `nt.verify_parity(strat, *, data, timeframe, warmup_bars=None, restart_bar=None, capital=100_000.0, venue=None, fees=None, bar_timestamps="close", missing_bar="ffill", ffill_limit=None, stale_position="flatten", atol=1e-9) -> nt.ParityReport`. |

## 4. Canonical Blueprints (Copy-Pasteable)

### Pattern 1: Microstructure + Derivatives + TradFi Guard on HL HIP-3 (`v1A` & `v1B`)
```python
import naughty as nt
from naughty.streams import ask_sz, bid_sz, buy_vol, l1_depth_usd, oi, premium, sell_vol
from naughty.ta import bbands, close, high, low

bb = bbands(close, 20, 3.0, ddof=0)
mean, upper, lower = bb.middle, bb.upper, bb.lower
sd = (upper - mean) / 3.0

# Poke on previous bar, first in run, confirmed back inside on current bar
# (Outside-bar precedence: upper band poke takes precedence over lower band)
st_up = high > upper
st_dn = nt.all_of(low < lower, nt.not_(st_up))
poke_up = nt.all_of(st_up.lag(1), nt.not_(st_up.lag(2)), nt.not_(st_up))
poke_dn = nt.all_of(st_dn.lag(1), nt.not_(st_dn.lag(2)), nt.not_(st_dn))

# Poke-bar wick rejection + aggressor flow + confirm-bar L1 book absorption
span_prev = (high.lag(1) - low.lag(1)).clip(lower=1e-9)
vol_prev = (buy_vol.lag(1) + sell_vol.lag(1)).clip(lower=1e-9)
tot_book = (bid_sz + ask_sz).clip(lower=1e-9)

wick_short = (high.lag(1) - close.lag(1)) / span_prev > 0.40
wick_long = (close.lag(1) - low.lag(1)) / span_prev > 0.40
push_short = (buy_vol.lag(1) - sell_vol.lag(1)) / vol_prev > 0.0
push_long = (sell_vol.lag(1) - buy_vol.lag(1)) / vol_prev > 0.0
book_short = (ask_sz - bid_sz) / tot_book >= -0.35
book_long = (bid_sz - ask_sz) / tot_book >= -0.35

# Hyperliquid derivatives (6m OI build = 2x 3m bars) + 60m L1 depth + TradFi macro guard
doi_6m_ok = (oi - oi.lag(2)) / oi.lag(2).clip(lower=1e-9) >= 0.0
l1_ok = l1_depth_usd.median(20) >= 100_000.0
vix_ok = (close["^VIX"] / close["^VXN"]) <= 0.78
sess_ok = nt.in_session(
    tz="America/New_York",
    start="17:00",
    end="09:24",
    exclude=["02:00-05:00"],
    sunday_start="18:00",
    skip_half_hour=True,
)

enter_short = nt.all_of(
    poke_up, wick_short, push_short, book_short, doi_6m_ok, premium > 0.0, l1_ok, vix_ok, sess_ok
)
enter_long = nt.all_of(
    poke_dn, wick_long, push_long, book_long, doi_6m_ok, premium < 0.0, l1_ok, vix_ok, sess_ok
)

adapters = (
    nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
    nt.OxArchive(cache_dir="./data"),
    nt.ParquetTradFi("./data/tradfi"),
)

# v1A: single +0.25*sd overshoot exit
strat_v1a = (
    nt.Strategy("xyz100_fade_v1a")
    .use(*adapters)
    .short(enter=enter_short, exit=close <= mean - 0.25 * sd)
    .long(enter=enter_long, exit=close >= mean + 0.25 * sd)
    .size(qty=20.0)
    .stop_loss(offset=60.0)
    .max_hold("30b")
    .session_flatten("09:30", tz="America/New_York")
)

# v1B: 50/50 scale-out (+0.25*sd core, BE+2 runner to +1.0*sd)
# First-class directional scale_out (and optional directional .stop_loss/.take_profit/.max_hold)
# selects long vs short rules directly from the open position side!
strat_v1b = (
    nt.Strategy("xyz100_fade_v1b")
    .use(*adapters)
    .short(enter=enter_short)  # exit defaults to False when exiting via stop/scale_out/max_hold
    .long(enter=enter_long)
    .size(qty=20.0)
    .stop_loss(offset=60.0)
    .scale_out(
        fraction=0.5,
        long_target=mean + 0.25 * sd,
        short_target=mean - 0.25 * sd,
        be_trigger=mean,
        be_offset=2.0,
        long_runner_target=mean + 1.0 * sd,
        short_runner_target=mean - 1.0 * sd,
        runner_max_hold="50b",
    )
    .max_hold("30b")
    .session_flatten("09:30", tz="America/New_York")
)

plan = strat_v1a.inspect(timeframe="3m")
# plan.traded_symbols == ('xyz:XYZ100',), plan.reference_symbols == ('^VIX', '^VXN')
res = nt.run(strat_v1a, timeframe="3m", symbol="xyz:XYZ100")
print(res.summary())
```

### Pattern 2: Cross-Venue `TradFi -> Hyperliquid` Signal & Parallel Sweep
```python
from typing import Annotated
import naughty as nt
from naughty.streams import oi, premium
from naughty.ta import close, ema


@nt.strategy
def cme_lead_hl(
    lookback: Annotated[int, nt.Range(5, 15, 5)] = 10,
    vix_cap: Annotated[float, nt.Choice(0.78, 0.85)] = 0.85,
) -> nt.Strategy:
    # Signal from TradFi reference feeds (tradeable=False), execution strictly on xyz:XYZ100
    nq_up = close["NQ=F"] > ema(close["NQ=F"], lookback)
    qqq_up = close["QQQ"] > close["QQQ"].lag(1)
    calm_vol = (close["^VIX"] / close["^VXN"]) <= vix_cap
    hl_ok = nt.all_of(oi > oi.lag(1), premium < 0.002)

    return (
        nt.Strategy("cme_lead_hl")
        .use(
            nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
            nt.OxArchive(cache_dir="./data"),
            nt.ParquetTradFi("./data/tradfi"),
        )
        .long(enter=nt.all_of(nq_up, qqq_up, calm_vol, hl_ok), exit=nt.not_(nq_up))
        .size(qty=5.0)
        .stop_loss(pct=0.01)
        .max_hold("20b")
    )


plan = cme_lead_hl().inspect(timeframe="3m")
# plan.reference_symbols includes ('NQ=F', 'QQQ', '^VIX', '^VXN') -> NEVER traded!
grid = nt.sweep(
    cme_lead_hl, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-15"
)
best = grid.best(metric="sharpe")
```

### Pattern 3: Capability-Driven `bar` vs `tick` Resolution & Live Paper Smoke
```python
import naughty as nt
from naughty.ta import atr, close, sma

# 1. Bar resolution (default fast path) vs Tick resolution (auto-selected by post_only limit or .resolution("tick"))
limit_strat = (
    nt.Strategy("hl_post_only_pullback")
    .use(
        nt.Hyperliquid(hip3=True, environment="mainnet", fee_preset="conserv_tm"),
        nt.OxArchive(cache_dir="./data"),
    )
    .long(
        enter=close > sma(20),
        exit=close < sma(20),
        order=nt.Order.limit(at=close - 0.25 * atr(14, method="sma"), post_only=True, expire="3b"),
    )
    .size(qty=1.0)
    .stop_loss(offset=40.0)
)

plan = limit_strat.inspect(timeframe="3m")
assert plan.min_resolution == "tick"  # Auto-detected from Order.limit(post_only=True)!

res_tick = nt.run(
    limit_strat, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-05"
)
res_tick.tearsheet("/tmp/pullback_tearsheet.html")

# 2. Live paper trading against real Hyperliquid mainnet + Nautilus Rust Sandbox
live_res = nt.paper(
    limit_strat,
    timeframe="1m",
    symbol="xyz:XYZ100",
    state_dir="/tmp/hl_paper_smoke",
    max_seconds=6,
)
print(live_res.summary())
```

### Pattern 4: Point-in-Time (PIT) Universe, Cross-Sectional `.cs.long_short` & Multi-Leg Stat-Arb (Mode B)
```python
import naughty as nt
from naughty.ta import close

# 1. Stage-1 PIT Universe: symbols=None auto-discovers full historical pool (including delisted perps)
# Apply .tf("1d") BEFORE any .cs.*; Stage-1 `by` masks strictly against `where`
dvol_7d = nt.stream("quote_vol").sma(7).tf("1d")

pit_universe = nt.Universe.top_k(
    20,
    where=dvol_7d >= 5_000_000.0,
    by=dvol_7d,
    every="7d",
    buffer=5,  # Incumbents hold while rank <= 25 -> cuts boundary churn
    min_age="30d",  # Monotonic listing seasoning (never resets on transient gaps)
    min_size=10,  # Retry-on-underfill guard without locking empty buckets
    max_stale="1d",  # Immediate mid-cycle flatten on delisting / series termination
    exclude=("BTC",),
)

# 2. Stage-2 7-day cross-sectional momentum with inverse-volatility sizing (4h bars)
ret_7d = close.ret(42)
vol_7d = close.ret_vol(42).clip(lower=1e-4)
weights = ret_7d.cs.zscore().cs.long_short(
    top=5,
    bottom=5,
    gross=1.0,
    max_abs=0.12,
    weight_by=1.0 / vol_7d,
)

pit_cs_strat = (
    nt.Strategy("pit_cs_momentum")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.OxArchive(cache_dir="./hl_cache"))
    .universe(pit_universe)
    .weights(weights, every="24h", drift=0.02)
    .stop_loss(pct=0.10, ref="rebalance_px", cooldown="next_rebalance")
)
plan = pit_cs_strat.inspect(timeframe="4h")
# Omit symbol=/symbols= so OxArchive.discover_symbols() loads the full historical listed+delisted pool:
# res = nt.run(pit_cs_strat, timeframe="4h", start="2025-01-01", end="2025-12-31")

# 3. Explicit multi-leg stat-arb
eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
beta = eth_ret.rolling_beta(btc_ret, 60)
z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(60)
side = (
    nt.when(nt.hold(z < -2.0, z > -0.2), 1.0).when(nt.hold(z > 2.0, z < 0.2), -1.0).otherwise(0.0)
)
pair_arb = nt.Strategy("eth_btc_statarb").weights(
    {"ETHUSDT": 0.5 * side, "BTCUSDT": -0.5 * beta * side}, drift=0.03, drift_mode="basket_max"
)
```

### Pattern 5: Multi-Sleeve `CompositePortfolioModel`, `.cooldown()`, Expanding `@indicator`, HL Discovery & 3-Way Parity
```python
import threading
import numpy as np
import naughty as nt
from naughty.streams import liq_buy_usd, liq_sell_usd
from naughty.ta import close, indicator


# 1. Expanding-window @indicator (fires at bar 16, grows to full 96-bar window) + O(1) .cooldown(24)
@indicator(window=96, min_periods=16)
def exhaustion_score(liq_arr: np.ndarray) -> float:
    return float(liq_arr[-1]) / max(float(np.mean(liq_arr)), 1.0)


squeeze_entry = (exhaustion_score(liq_buy_usd) > 4.0).cooldown(24)
squeeze_strat = (
    nt.Strategy("squeeze_fade")
    .use(nt.Hyperliquid(hip3=False), nt.OxArchive())
    .short(enter=squeeze_entry)
    .size(pct_equity=0.10)
    .max_hold("6b")
)

# 2. Multi-sleeve mixed-timeframe composition (1m + 1h sleeves + gap-flushing rollup + EWMA vol targeting)
# alloc = nt.EwmaVolTargetAllocator(target_vol=0.15, sleeve_mix={"liq_1m": 0.4, "squeeze_1h": 0.3, "listing_1h": 0.3})
# comp = nt.CompositePortfolioModel(
#     [
#         nt.SleeveSpec("liq_1m", liq_model, timeframe="1m"),
#         nt.SleeveSpec("squeeze_1h", squeeze_model, timeframe="1h", weight_scale=0.5),
#         nt.SleeveSpec("listing_1h", listing_model, timeframe="1h", weight_scale=0.5),
#     ],
#     base_timeframe="1m",
#     max_short_weight_per_symbol=0.25,
#     cap_mode="sleeve_gross",
#     max_gross_leverage=1.5,
#     allocator=alloc,
# )
# desk_strat = nt.Strategy("hl_desk").use(nt.Hyperliquid(hip3=False), nt.OxArchive()).weights(comp, every="1m")
# fees = nt.TieredFeeModel(nt.TieredFeeConfig(mode=nt.FeeTierMode.TIERED))

# 3. Hyperliquid universe discovery + listing timestamps + 3-way parity check
hl = nt.Hyperliquid(hip3=False)
coins = hl.discover_universe(top_n=40, min_day_ntl_vlm=2_000_000.0)
listings = hl.fetch_listing_timestamps_ms(coins, cache_path="/tmp/hl_listings.json")

parity = nt.verify_parity(squeeze_strat, data=bars_by_sym, timeframe="1h", warmup_bars=24)
assert parity.passed, parity.mismatches

# 4. Paper runner with external stop_event, on_bar_step telemetry, and live OxArchive liquidations
stop_ev = threading.Event()
live_res = nt.paper(
    squeeze_strat,
    timeframe="1m",
    symbols=coins[:10],
    state_dir="/tmp/desk_state",
    stop_event=stop_ev,
    on_bar_step=lambda ts_ns, closes: None,
)
snapshot = nt.load_live_state("/tmp/desk_state")
```

### Pattern 6: Binance Vision ORB Straddle (`session_range` + `.entry_conflict("oco")` + `masked_mean`)
```python
import naughty as nt

# Intraday Asian/London session range + weekday-masked daily volatility filter on 24/7 Binance XAUUSDT perp
box = nt.session_range("UTC", "00:01", "06:00")
trigger = nt.in_session("UTC", "06:00", "06:00", exclude_month_days=("12-25", "01-01"))
wk_atr = nt.masked_mean((nt.high - nt.low), nt.weekday_mask(), 10).tf("1d")
armed_width = box.width.value_when(trigger)

orb_straddle = (
    nt.Strategy("xau_asian_orb_oco")
    .use(nt.Binance(market="usdm", fee_preset="tradfi_perp", include_funding=True))
    .long(enter=trigger & (box.width <= wk_atr), order=nt.Order.stop(at=box.high, expire="3h"))
    .short(enter=trigger & (box.width <= wk_atr), order=nt.Order.stop(at=box.low, expire="3h"))
    .entry_conflict("oco")  # Resting buy-stop + sell-stop OCO pair; first fill cancels opposite
    .size(risk_pct=0.01)
    .stop_loss(at=box.mid)
    .take_profit(offset=2.0 * armed_width)
    .session_flatten("20:00", tz="UTC")
)
res = nt.run(orb_straddle, timeframe="1m", symbol="XAUUSDT")
```

### Pattern 7: Statistical Validation, MCPT, Walk-Forward & Cost Stress (`naughty.validation`)
```python
import naughty as nt

# 1. Instant Layer-1 checks on BacktestResult & SweepResult (zero engine re-runs)
report = res.validate(n_trials=20, n_boot=1000, n_sims=1000, n_blocks=6, seed=42)
print(report.summary())  # PSR, DSR, Stationary Bootstrap, Trade MC, LOBO Stability
payload = report.to_dict()  # Strict JSON-safe dict across all validation results

dsr_grid = grid.dsr()  # Duplicate-invariant Rademacher-backed expected max SR + effective trials
rad_grid = grid.rademacher()  # Empirical Rademacher complexity R, 2R haircut & block sensitivity
pbo_grid = grid.pbo(n_partitions=16)  # Exact CSCV PBO (12,870 splits via BLAS matmul)
plat_grid = grid.plateau("sharpe")  # 1-step neighbor retention + spike warning

# 2. Masters OHLCV MCPT (fixed rule, in-sample template, or single-split OOS with oos_start)
mcpt_fixed = nt.mcpt(strat, data=tapes, timeframe="15m", n_perms=200, seed=42)
mcpt_oos = nt.mcpt(template, data=tapes, timeframe="15m", oos_start="2026-10-01", n_perms=200)
print(mcpt_fixed.summary(), mcpt_oos.p_value)

# 3. Rolling or anchored Walk-Forward Analysis (with optional embargo & indicator warmup)
wf = nt.walk_forward(
    template,
    data=tapes,
    timeframe="15m",
    n_splits=5,
    train_ratio=0.7,
    anchored=False,
    embargo_bars=4,
    warmup_bars=60,
)
print(wf.summary())
oos_eq = wf.oos_equity_curve()
fold_tbl = wf.to_polars()

# 4. Friction stress test across fee & slippage multipliers (scales VenueSpec.fees)
stress = nt.stress_test(strat, data=tapes, timeframe="15m", multipliers=(1.0, 1.5, 2.0, 3.0))
print(stress.summary())
```

## 5. CLI Commands (`naughty`)

| Command | Purpose & Key Flags |
| :--- | :--- |
| `naughty init [folder]` | Scaffold a `uv` project with `AGENTS.md`, `.agents/skills/naughty/`, `README.md`, and `strategies/ema_cross.py`. Prompts for a folder on TTY when omitted; supports `-f`/`--force`, `--skill-only` (refresh skill in-place, defaults to `.`), `--no-input`, `-q`/`--quiet`, `--json`. |
| `naughty backtest <target>` | Load `path.py[:attr]` or `pkg.mod[:attr]` and run `nt.run(...)` (auto-discovers module-level `FEE_MODEL` or `build_fee_model(strategy, **params)` when present). Supports `-t`/`--timeframe`, `-s`/`--symbol`, `--symbols`, `-d`/`--data`, `--start`, `--end`, `--duration` (wall-clock e.g. `24h`, `7d`, `1d12h`; at most two of `--start`/`--end`/`--duration`), `--capital`, `--venue`, `--param KEY=VALUE`, `--tearsheet PATH\|-`, `--tearsheet-format {auto,html,markdown,terminal}`, `--theme {auto,dark,light}`, `--chart`, `--diagnose`, `--validate` (Layer-1 bundle with `--n-trials`, `--seed`), `-q`/`--quiet`, `--json`. |
| `naughty sweep <target>` | Expand a `@nt.strategy` template parameter grid and run `nt.sweep(...)` (auto-discovers the unique `@nt.strategy` template or explicit `path.py:<template>`). Supports `--where EXPR` (safe AST filter over param names, e.g. `'fast < slow'`), `--max-workers`, `--sort-by`, `--ascending`, `--top`, `--export PATH` (`.csv`/`.parquet`), `--export-returns PATH` (timestamped net returns + provenance metadata for all candidates including losers), `--include-ledger PATH` (repeatable; jointly evaluate multi-sweep campaigns), `--validate` (`grid.dsr()`, `grid.rademacher()`, `grid.pbo()`, `grid.plateau()` with `--rademacher-metric`, `--rademacher-draws`, `--pbo-partitions`, `--pbo-metric`, `--confidence`, `--seed`), `--tearsheet` (for winning params), `-q`/`--quiet`, `--json`. |
| `naughty validate <target>` | Run statistical validation from `naughty.validation`. Defaults to Layer-1 `--report` (`PSR`, `DSR`, `Bootstrap`, `Trade MC`, `Stability` with `--n-trials`, `--n-boot`, `--n-sims`, `--n-blocks`, `--confidence`, `--benchmark-sharpe`, `--seed`) when no Layer-2 flag is passed; supports `--mcpt` (`--n-perms`, `--oos-start`, `--start-index`, `--no-permute-volume`, `--permute-aux`), `--walk-forward` (`--n-splits`, `--train-ratio`, `--anchored`, `--embargo-bars`, `--warmup-bars`), `--stress` (`--multipliers`), `--all`, `--template`, `--where EXPR`, `--metric`, `--max-workers`, `-q`/`--quiet`, `--json`. |
| `naughty run dry <target>` | Static `inspect()` + `compile()` check with zero network calls and zero orders (optional `--verify-parity`, `--data`, `--json`). |
| `naughty run paper <target>` | Run `nt.paper(...)` against live exchange feeds (`--venue`, default `hyperliquid`, plus `binance`, `okx`, `bybit`, etc.) + Nautilus Sandbox with optional live listing hot-adds (`--universe-refresh-secs`), graceful two-stage Ctrl-C shutdown, `FEE_MODEL`/`build_fee_model` auto-discovery, and automatic `<state_dir>/ledger.db` WAL persistence (schema v3 with TCA columns + `events` table + `v_execution_tca`/`v_daily_pnl`/`v_symbol_pnl` views). Supports `--on-disconnect {restart,flatten_and_halt}`, `--webhook URL` (disallowed with `--service`; use `--env-file` or `naughty ops serve`), `--venue`, `--universe-refresh-secs`, `--name`, `--state-dir`, `--service`, `--env-file`, `--capital`, `--max-seconds`, `--hydrate-warmup`, `--warmup-minutes`, `--warmup-bars`, `--trader-id`, `--no-settle-funding`, `--flatten-on-stop`, `--max-drawdown-pct`, `--max-daily-loss-pct`, `--max-daily-loss-usd`, `--max-order-notional-usd`, `--max-gross-leverage`, `--max-consecutive-rejections`, `--risk-on-trip {flatten_and_halt,halt}`, `--stop-on-trip`, `--allocated-capital`, `--isolate-positions`, `--watchdog-secs` [default `60`, `0` = `Type=simple`], `--stale-feed-timeout` [default `auto`, `0`/`off` disables], `--equity-snapshot-interval` [default `60s`, `0`/`off` = every bar], `--events-max-mb` [default `10`, `0` disables], `--events-backups` [default `5`], `--json`. |
| `naughty run signal-feed <target>` | Run `nt.signal_feed(...)` to broadcast paper desired positions to `trade-gw` over WebSocket (`--host`, `--port`, `--account`, `--advertise-url`, `--exec-style`, `--disconnect-flatten-after-ms`, `--max-notional-usd`, `--symbol-map SRC=DST`, `--no-announce`, plus all `paper` / `--venue` / `--universe-refresh-secs` / `--service` / `--env-file` / `FEE_MODEL` flags; reads `NAUGHTY_SIGNAL_AUTH_TOKEN` strictly from env). |
| `naughty run live <target>` | Run `nt.live(...)` with real capital on any supported `--venue`; requires `--confirm-live` and reads venue credentials (`HL_PRIVATE_KEY` / `HYPERLIQUID_PRIVATE_KEY`, `BINANCE_API_KEY` / `BINANCE_API_SECRET`, etc.) strictly from the environment (with `--service`, NEVER written inline in the unit file—supply via `--env-file` or systemd user environment). Supports `--account-address`, `--vault-address`, plus all `paper` venue, refresh, risk, isolation, watchdog, disconnect, and retention flags. |
| `naughty ps` / `naughty list` | Inspect all managed runs under `default_runs_root()` (or `--runs-dir`) via `inspect_run_status`, surfacing active `RUNNING` and crashed `STALE` runs first (including `halted` / `risk_tripped` / `halt_reason`). Supports `--status {running,stale,stopped,unknown,all}` (repeatable/comma-separated), `--runs-dir DIR`, `-q`/`--quiet`, `--json`. |
| `naughty logs <target>` | Inspect or tail structured `<state_dir>/events.jsonl` or `journalctl --user -u naughty-<name>.service` logs (accepts run name or `state_dir` path). Supports `-n`/`--lines N` (default `50`, `0` = all), `-f`/`--follow`, `--source {auto,events,journal}`, `--event NAME` (filter `events.jsonl` events), `--since SPEC` (wall-clock duration or ISO-8601), `--raw`, `-q`/`--quiet`, `--json`. |
| `naughty stop <target>` | Stop a running systemd `--user` unit or PID-backed run (accepts run name or `state_dir` path). Supports `--timeout` (default `15.0`s), `--force` (`SIGKILL`), `--flatten` (request emergency flatten before stopping), `--clean`/`--remove-service` (disables/deletes `.service` unit & reloads daemon while preserving `state_dir` and `ledger.db`), `-q`/`--quiet`, `--json`. |
| `naughty halt <target>` | Put a running strategy into durable reduce-only mode (cancels resting entry orders while keeping stops/exits active; persists across restarts until `naughty resume`). Supports `--reason` (default `cli_halt`), `--runs-dir`, `-q`/`--quiet`, `--json`. |
| `naughty resume <target>` | Clear durable halt state on a halted strategy so new entries resume. Supports `--reason` (default `cli_resume`), `--runs-dir`, `-q`/`--quiet`, `--json`. |
| `naughty flatten <target>` | Emergency flatten a running session (accepts run name or `state_dir` path): writes `.flatten_request` and stops the run so `on_stop()` cancels all open orders and submits `reduce_only` market closes before disconnecting (requires zero open ledger positions to confirm). Supports `--timeout` (default `15.0`s), `--force` (`SIGKILL`), `--clean`/`--remove-service`, `--reason` (default `cli_flatten`), `-q`/`--quiet`, `--json`. |
| `naughty report <target>` | Query `<state_dir>/ledger.db` concurrently in WAL read-only mode (accepts run name or `state_dir` path) and display Run & PnL Summary, Open Positions, and Closed Trades tables. Supports `--duration` (trailing wall-clock window), `--section {all,summary,positions,trades}`, `--limit N` (default `20`, `0` = all), `--export-csv DIR`, `-q`/`--quiet`, `--json`. |
| `naughty ops serve` | Run the fleet observability & control HTTP daemon (`GET /healthz`, `/v1/runs`, `/v1/exposure`, `/v1/events`, `/v1/schema`, `/metrics`, `POST /v1/runs/{run}/sql`, plus `--allow-control` routes `/halt`, `/resume`, `/flatten`) and alert relayer (`NAUGHTY_WEBHOOK_URL`, `NAUGHTY_TELEGRAM_BOT_TOKEN`, `NAUGHTY_DISCORD_WEBHOOK_URL`). Reads `NAUGHTY_OPS_TOKEN` (read) and `NAUGHTY_OPS_CONTROL_TOKEN` (control) strictly from env; supports `--host`, `--port`, `--runs-dir`, `--poll-interval`, `--allow-control`, `--service`, `--env-file`. |
| `naughty ops sql <target> <sql>` | Execute a C-sandboxed read-only SQL query against `<state_dir>/ledger.db` (`v_execution_tca`, `v_daily_pnl`, `v_symbol_pnl`, `fills`, `trades`, `positions`, `events`, etc.). Supports `--max-rows` (default `500`), `--timeout` (default `2.0`s), `--runs-dir`, `--json`. |
| `naughty ops schema` | Print `ledger_schema_prompt()` — the complete schema v3 DDL, views, units, and example queries for humans and LLM agents (`--json`). |
