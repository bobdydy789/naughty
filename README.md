# naughty

**Declarative, strictly causal, statically typed Python 3.15 DSL that compiles directly into native [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) (`v2.0.0rc10` Rust/PyO3) `Strategy` instances—with pluggable Hyperliquid (HIP-3 + Perps), Binance (Vision + Nautilus), 0xArchive, and TradFi adapters.**

`naughty` (`import naughty as nt`) unifies OHLCV, microstructure/derivative streams (`oi`, `premium`, `funding`, `buy_vol`, `sell_vol`, `spread`, `l1_depth_usd`, `force_cancels`, plus extended positioning, order-flow, impact-price, and liquidation/trigger book streams), cross-venue reference feeds (`TradFi -> Hyperliquid`), two-stage Point-in-Time universe selection (`nt.Universe` + 0-ULP Stage-1 coarse pruning), DST-aware session clocks & intraday `session_range`, O(1) `value_when` / `cooldown` latches, bar-freshness & listing-seasoning leaves (`listing_age`, `stale_bars`, `active_age`), masked rolling stats, factor-neutralized & tie-safe cross-sectional portfolios (`.cs.*`, `.cs.long_short`), Mode-A directional risk & OCO straddle entries, dynamic/tiered fee models, bar/tick/sub-minute resolutions, zero-dependency quant tearsheets (terminal Braille, Markdown, and uPlot HTML), and live paper/signal-feed/live execution through **one declarative `nt.Strategy` AST**.

- **One Unified AST, Research to Live:** The exact same `nt.Strategy` runs fast backtests (`nt.run` with `ParquetDataCatalog` Arrow IPC pushdown and asset-class-aware Sharpe/Sortino annualization), parallel sweeps (`nt.sweep`), statistical validation (`nt.mcpt`, `nt.walk_forward`, `nt.stress_test`, `res.validate`, `grid.pbo`), lightweight multi-format quant tearsheets (`res.tearsheet` in terminal Braille, Markdown, or interactive uPlot HTML), paper trading on live exchange feeds (`nt.paper`), desired-position WebSocket feeds (`nt.signal_feed`), and live execution (`nt.live`).
- **Built-In Statistical Validation & Overfitting Suite (`naughty.validation`):** Zero-extra-dependency quant validation directly on `BacktestResult` and `SweepResult`—Probabilistic & Deflated Sharpe Ratios (`res.psr`, `res.dsr`, `grid.dsr` with effective-trial estimation), Politis–Romano stationary & circular block bootstrap + Carver left-tail checks (`res.bootstrap`), trade-order Monte Carlo (`res.trade_mc`), LOBO sub-period & outlier stability (`res.stability`), exact BLAS-accelerated CSCV/PBO (`grid.pbo`), parameter-plateau spike checks (`grid.plateau`), Timothy Masters' single/multi-asset OHLCV log-return permutation (`nt.permute_bars`, `nt.mcpt` in fixed / in-sample / OOS modes), rolling & anchored walk-forward optimization (`nt.walk_forward` with `warmup_bars` & `embargo_bars`), and cost-multiplier stress tests (`nt.stress_test`).
- **Pluggable, Capability-Driven Adapters (`.use(...)`):**
  - `nt.Hyperliquid(hip3=True, ...)` wraps Nautilus v2's native Rust `HyperliquidDataClient`, `HyperliquidExecutionClient`, `SandboxExecutionClient`, and native WS `HyperliquidAllDexsAssetCtxs` / `HyperliquidOpenInterest` (including negative maker rebates, HIP-3 `xyz:XYZ100`, bulk `fetch_all_asset_ctxs` with `impactPxs` / `impact_spread_bps`, `discover_universe()`, `fetch_listing_timestamps_ms()`, and automatic sub-minute `< 1m` trade-bar synthesis via `HyperliquidLiveTradeBarStream`).
  - `nt.Binance(market="usdm"|"coinm"|"spot", ...)` (aliased `nt.BinanceVision`) fetches free `data.binance.vision` historical klines (auto-shifted to bar-close UTC ns, exposing `nt.stream("quote_vol")`) and snapped 4h/8h `fundingRate` streams (`funding` + `funding_settlement`) with offline Parquet caching, S3 `CommonPrefixes` delisted-inclusive historical `discover_symbols()`, fee presets (`BINANCE_FEE_PRESETS`), and live/paper Nautilus factory + config builders (`supports_live=True`, `supports_execution=True`). Any other Nautilus-supported exchange (e.g. `"okx"`, `"bybit"`, `"kraken"`) is also selectable via `venue=` on `nt.paper()` / `nt.live()` (`naughty.adapters.NautilusVenue`, `resolve_live_venue`, `list_supported_nautilus_venues`).
  - `nt.OxArchive(...)` inspects `strat.inspect()` to load/fetch ONLY the auxiliary streams (`oi`, `premium`, `buy_vol`, `l1_depth_usd`, `liq_*`, `force_cancels`, plus extended barbell positioning/order-flow/book streams) and resolution (`bar` vs `tick`) your strategy actually requires—with delisted-inclusive `discover_symbols()`, native `>=1h` and `1m` fast paths, consolidated `hl_1h_all.parquet` caching, pooled `hydrate_warmup_bulk`, strict `snap_ts_ms <= bar_close_ms` causality, `crossed=True` `(trade_id, order_id)` dedup, live WebSocket liquidation streaming (`OxArchiveLiveLiquidationStream`), and live REST aux polling (`LiveAuxPollerProtocol`) wired directly into `nt.paper()` / `nt.live()`.
  - `nt.ParquetTradFi(...)` / `nt.YahooTradFi(...)` / `nt.TradFi(...)` stream data-only (`tradeable=False`) reference series (`^VIX`, `^VXN`, `NQ=F`, `QQQ`) causally into `CompiledTape` so TradFi signals can trade Hyperliquid without ever routing orders to TradFi symbols.
- **Point-in-Time (`nt.Universe`) Selection, Multi-Sleeve Composition & Parity Verification:** Two-stage survivorship-free `nt.Universe` (`min_age` monotonic seasoning, `where` + Stage-1 `.cs` `by` ranking, `top`/`bottom` latching, `buffer` hysteresis, `min_size` retry-on-underfill, `max_stale` immediate mid-cycle delisting flattens, and 0-ULP Stage-1 coarse dead-symbol pruning), tie-safe disjoint `.cs.long_short(..., weight_by=...)`, first-class O(1) greedy `Expr.cooldown(bars)`, `Expr.value_when(cond, reset=...)`, `nt.session_range(...)`, `nt.listing_age()` / `nt.stale_bars()` / `nt.active_age()`, duration `ffill_limit` & Mode-B `stale_position="flatten"|"hold"`, `masked_*` + `weekday_mask()`, per-operator `.cs.*(..., where=...)` + `.cs.neutralize(factor, ...)`, `.entry_conflict("oco")`, directional Mode-A `.stop_loss`/`.take_profit`/`.max_hold`, resting ratchet stops via `.stop_loss(at=..., dynamic=True)`, expanding-window `@nt.indicator(window=..., min_periods=...)`, mixed-timeframe Mode B `nt.CompositePortfolioModel` + `nt.SleeveSpec` + gap-flushing `nt.CausalBarRollup` + reactive `nt.EwmaVolTargetAllocator`, causal `nt.TieredFeeModel` (`"flat"`, `"tiered"`, `"empirical_spread"`), and 3-way batch/hydrated/checkpoint `nt.verify_parity(...)`.
- **Native Nautilus Rust Indicators & Zero-Dep Quant Tearsheets:** Wraps Nautilus v2's compiled Rust `nautilus_trader.indicators` (`sma`, `ema`, `rma`, `wma`, `dema`, `hma`, `kama`, `bbands`, `sum_`, `atr`, `keltner`, `donchian`, `adx`) alongside guarded O(1) Welford + shifted-resync rolling stats (`std`, `zscore`, `ret_vol`, `rolling_beta`) and pure-NumPy/Polars quant metrics + multi-format tearsheets (`res.tearsheet()` in terminal Braille, Markdown, or interactive uPlot HTML with IBM Plex Mono and auto light/dark paper/blueprint themes—zero `pandas` or `plotly`).
- **Python 3.15 Hygiene, Live Safety & Hardened OMS:** PEP 810 lazy imports (`import naughty` stays fast without eagerly importing `nautilus_trader` or `polars`), immutable frozen AST nodes & `frozendict`, exact `Decimal` quantity quantization preventing closing dust, runtime Mode A/B OMS invariants, hard risk circuit breakers (`nt.RiskLimits`), emergency flatten (`naughty flatten` / `naughty stop --flatten`), shared-account equity isolation (`allocated_capital` / `isolate_positions`), strict checkpoint plan-fingerprint validation (`naughty.compiler.CheckpointCompatibilityError`), atomic JSON + SQLite WAL ledger persistence with live funding & capital-flow attribution (`naughty.live.StateDirLock`, `naughty.live.LiveLedger`, `nt.load_live_state`), and 100% clean `ruff` + `ty` static checking.

---

## Requirements & Installation

Requires **Python `>= 3.15`** and **[`uv`](https://docs.astral.sh/uv/)**.

```bash
uv sync --all-extras
```

`pandas` is optional and lazily imported; install the `pandas` extra only if you pass `pandas.DataFrame` inputs (quant tearsheets work out of the box with zero extra dependencies).

To add `naughty` to a Python `>= 3.15` project managed by `uv`:

```toml
[project]
requires-python = ">=3.15"
dependencies = ["naughty>=0.12.0"]

[tool.uv]
prerelease = "allow"
```

---

## CLI Quickstart

Bootstrap a ready-to-run `uv` quant workspace (with `AGENTS.md`, `.agents/skills/naughty/`, `README.md`, and a commented classical EMA crossover strategy in `strategies/ema_cross.py`):

```bash
# Scaffold a new project (omit the folder to be prompted interactively)
naughty init my-quant-project
cd my-quant-project
uv sync

# Refresh only .agents/skills/naughty/ inside an existing project after upgrading naughty
uv run naughty init --skill-only

# Run a backtest (supports --data, --duration 7d, --param KEY=VALUE, --tearsheet, --validate, --diagnose, --json;
# auto-discovers module-level FEE_MODEL or build_fee_model(strategy, **params) when defined)
uv run naughty backtest strategies/ema_cross.py
uv run naughty backtest strategies/ema_cross.py --param fast=9 --param slow=21 --duration 7d --validate --diagnose

# Parallel parameter-grid sweep + DSR/PBO/Plateau checks + CSV/Parquet export
uv run naughty sweep strategies/ema_cross.py --where 'fast < slow' --validate --export sweep.csv

# Statistical validation (Layer-1 PSR/DSR/Bootstrap/Trade MC/Stability + Layer-2 MCPT, Walk-Forward, Cost Stress)
uv run naughty validate strategies/ema_cross.py --n-trials 20
uv run naughty validate strategies/ema_cross.py:ema_cross --walk-forward --stress --mcpt --n-perms 100

# Validate statically & compile without touching the network (add --verify-parity for 3-way parity)
uv run naughty run dry strategies/ema_cross.py --symbol BTC

# Paper trade on live Hyperliquid mainnet feeds + Nautilus Sandbox (add --service for a Type=notify systemd watchdog unit)
uv run naughty run paper strategies/ema_cross.py --symbol BTC --timeframe 1m --max-seconds 60
uv run naughty run paper strategies/ema_cross.py --symbol BTC --timeframe 1m --service --equity-snapshot-interval 60s

# Inspect all managed runs (RUNNING, crashed STALE, STOPPED), tail logs, query ledger, flatten, and stop runs
uv run naughty ps
uv run naughty list --status running,stale
uv run naughty logs ema-cross-paper -n 100 -f
uv run naughty logs ema-cross-paper --source journal -f
uv run naughty report ema-cross-paper --duration 24h
uv run naughty flatten ema-cross-paper
uv run naughty stop ema-cross-paper --flatten --clean

# Live execution (requires HL_PRIVATE_KEY in environment + explicit --confirm-live; optional risk breakers & isolation)
uv run naughty run live strategies/ema_cross.py --symbol BTC --timeframe 1m --max-drawdown-pct 0.10 --flatten-on-stop --confirm-live
```

---

## Quickstart Examples

### 1. Microstructure + Derivatives + TradFi Guard on Hyperliquid HIP-3

```python
import naughty as nt
from naughty.streams import ask_sz, bid_sz, buy_vol, l1_depth_usd, oi, premium, sell_vol
from naughty.ta import bbands, close, high, low

bb = bbands(close, 20, 3.0, ddof=0)
mean, upper, lower = bb.middle, bb.upper, bb.lower
sd = (upper - mean) / 3.0

poke_up = nt.all_of(high.lag(1) > upper.lag(1), high.lag(2) <= upper.lag(2), high <= upper)
poke_dn = nt.all_of(low.lag(1) < lower.lag(1), low.lag(2) >= lower.lag(2), low >= lower)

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

strat = (
    nt.Strategy("xyz100_fade")
    .use(
        nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
        nt.OxArchive(cache_dir="./data"),
        nt.ParquetTradFi("./data/tradfi"),
    )
    .short(
        enter=nt.all_of(poke_up, doi_6m_ok, premium > 0.0, l1_ok, vix_ok, sess_ok),
        exit=close <= mean - 0.25 * sd,
    )
    .long(
        enter=nt.all_of(poke_dn, doi_6m_ok, premium < 0.0, l1_ok, vix_ok, sess_ok),
        exit=close >= mean + 0.25 * sd,
    )
    .size(qty=20.0)
    .stop_loss(offset=60.0)
    .max_hold("30b")
    .session_flatten("09:30", tz="America/New_York")
)

plan = strat.inspect(timeframe="3m")
res = nt.run(strat, timeframe="3m", symbol="xyz:XYZ100")
print(res.summary())
res.tearsheet("xyz100_tearsheet.html")
```

### 2. Cross-Venue `TradFi -> Hyperliquid` + Parameter Sweep

```python
from typing import Annotated
import naughty as nt
from naughty.streams import oi
from naughty.ta import close, ema


@nt.strategy
def tradfi_lead_hl(
    ema_n: Annotated[int, nt.Range(5, 15, 5)] = 10,
    vix_max: Annotated[float, nt.Choice(0.78, 0.85)] = 0.85,
) -> nt.Strategy:
    signal = nt.all_of(
        close["NQ=F"] > ema(close["NQ=F"], ema_n),
        (close["^VIX"] / close["^VXN"]) <= vix_max,
        oi > oi.lag(1),
    )
    return (
        nt.Strategy("tradfi_lead_hl")
        .use(
            nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
            nt.OxArchive(cache_dir="./data"),
            nt.ParquetTradFi("./data/tradfi"),
        )
        .long(enter=signal, exit=close["NQ=F"] < ema(close["NQ=F"], ema_n))
        .size(qty=5.0)
        .stop_loss(pct=0.01)
    )


grid = nt.sweep(
    tradfi_lead_hl, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-15"
)
print(grid.to_polars())
```

### 2b. Statistical Validation, MCPT, Walk-Forward & Cost Stress (`naughty.validation`)

```python
import naughty as nt

# Layer 1: instant post-hoc validation on existing BacktestResult & SweepResult (zero re-runs)
report = res.validate(n_trials=20, n_boot=1000, n_sims=1000, seed=42)
print(report.summary())

print(grid.dsr().summary())  # Deflated Sharpe with effective independent trials
print(grid.pbo().summary())  # Exact CSCV Probability of Backtest Overfitting (S=16)
print(grid.plateau("sharpe").summary())  # 1-step grid-neighbor plateau vs. spike check

# Layer 2: engine-level permutation, walk-forward, and friction stress (reuses worker pool & engine)
mcpt_res = nt.mcpt(strat, data=tapes, timeframe="15m", n_perms=200, seed=42)
print(mcpt_res.summary())  # Fixed, in-sample template, or oos_start=... MCPT

wf_res = nt.walk_forward(
    tradfi_lead_hl,
    data=tapes,
    timeframe="15m",
    n_splits=5,
    train_ratio=0.7,
    anchored=False,
    embargo_bars=4,
    warmup_bars=60,
)
print(wf_res.summary())  # Stitched OOS equity, per-fold table, and WFE

stress_res = nt.stress_test(strat, data=tapes, timeframe="15m", multipliers=(1.0, 1.5, 2.0, 3.0))
print(stress_res.summary())  # Break-even cost multiplier and >=2x survival
```

### 3. Point-in-Time (PIT) Universe & Survivorship-Free Crypto Perps

Eliminate hindsight survivor bias by separating **Stage-1 universe membership** (`nt.Universe`—which markets are in the room at timestamp $t$) from **Stage-2 cross-sectional alpha & portfolio construction** (`.cs.long_short`, `.cs.neutralize`, Mode A/B OMS). When `symbols=None`, `OxArchive.discover_symbols()` and `Binance.discover_symbols()` automatically discover the full historical candidate pool—including late listings and delisted coins—while 0-ULP Stage-1 coarse pruning skips loading fine-grained execution data for dead coins that never enter the universe:

```python
import naughty as nt
from naughty.ta import close

dvol_7d = nt.stream("quote_vol").sma(7).tf("1d")

# Stage 1: monotonic 30d listing seasoning + dollar-volume gate + hysteresis
pit_universe = nt.Universe.top_k(
    20,
    where=dvol_7d >= 5_000_000.0,
    by=dvol_7d,
    every="7d",
    buffer=5,  # Incumbents stay while rank <= 25
    min_age="30d",  # Monotonic seasoning via nt.listing_age() (never resets on transient gaps)
    min_size=10,  # Retry-on-underfill without locking empty buckets
    max_stale="1d",  # Immediate mid-cycle flatten on delisting / series termination
    exclude=("BTC",),
)

# Stage 2: 7-day cross-sectional momentum with inverse-volatility sizing (4h bars)
ret_7d = close.ret(42)
vol_7d = close.ret_vol(42).clip(lower=1e-4)
weights = ret_7d.cs.zscore().cs.long_short(
    top=5,
    bottom=5,
    gross=1.0,
    max_abs=0.12,
    weight_by=1.0 / vol_7d,
)

pit_strat = (
    nt.Strategy("pit_cs_momentum")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.OxArchive(cache_dir="./hl_cache"))
    .universe(pit_universe)
    .weights(weights, every="24h", drift=0.02)
)
res = nt.run(
    pit_strat, timeframe="4h", start="2025-01-01", end="2025-12-31"
)  # symbols=None -> full PIT
```

Passing `symbols=None` invokes `OxArchive.discover_symbols()` or `Binance.discover_symbols()` to resolve every historical symbol active during the window (including late listings and delisted contracts). `nt.listing_age()` (and `min_age=`) enforces strictly monotonic post-listing seasoning that never resets across transient gaps, `max_stale` triggers immediate mid-cycle delisting flattens before the next rebalance boundary, and 0-ULP Stage-1 coarse pruning pre-evaluates the `Universe` DAG on coarse bars so fine-grained execution data is loaded only for symbols that enter at least one cohort.

### 4. Cooldown, Expanding `@indicator(..., min_periods=...)`, Multi-Sleeve Portfolio & 3-Way Parity

```python
import numpy as np
import naughty as nt
from naughty.streams import liq_buy_usd, liq_sell_usd
from naughty.ta import close, indicator


# 1. O(1) greedy refractory cooldown (warmup == source.warmup) + expanding-window @indicator
@indicator(window=96, min_periods=16)
def rolling_liq_z(liq_arr: np.ndarray) -> float:
    sd = float(np.std(liq_arr))
    return (float(liq_arr[-1]) - float(np.mean(liq_arr))) / sd if sd > 0.0 else 0.0


raw_trigger = rolling_liq_z(liq_sell_usd) > 3.0
entry = raw_trigger.cooldown(24)  # fires on bar t, suppresses t+1..t+23, re-arms at t+24

# 2. Mixed-timeframe Mode B portfolio composition + gap-flushing rollup + reactive EWMA vol targeting
# rollup = nt.CausalBarRollup("1h", base_timeframe="1m")
# alloc = nt.EwmaVolTargetAllocator(target_vol=0.15, sleeve_mix={"liq_1m": 0.6, "squeeze_1h": 0.4})
# comp = nt.CompositePortfolioModel(
#     [
#         nt.SleeveSpec("liq_1m", liq_model, timeframe="1m"),
#         nt.SleeveSpec("squeeze_1h", squeeze_model, timeframe="1h", weight_scale=0.5),
#     ],
#     base_timeframe="1m",
#     max_short_weight_per_symbol=0.25,
#     cap_mode="sleeve_gross",
#     max_gross_leverage=1.5,
#     allocator=alloc,
# )
# fees = nt.TieredFeeModel(nt.TieredFeeConfig(mode=nt.FeeTierMode.TIERED))

# 3. Hyperliquid universe discovery & earliest-listing timestamps
hl = nt.Hyperliquid(hip3=False)
top_coins = hl.discover_universe(top_n=50, min_day_ntl_vlm=1_000_000.0)
listing_ts = hl.fetch_listing_timestamps_ms(top_coins, cache_path="/tmp/hl_listings.json")

# 4. 3-way batch vs hydrated vs on_save/on_load checkpoint parity verification
report = nt.verify_parity(strat, data=bars_by_symbol, timeframe="1h", warmup_bars=24)
assert report.passed, report.mismatches
```

### 5. Paper & Live Trading Across Venues (`nt.paper`, `nt.live`), Dynamic Universe & Mode B Execution

```python
import threading

stop = threading.Event()
live_res = nt.paper(
    strat,
    timeframe="1m",
    symbol="xyz:XYZ100",
    venue="hyperliquid",  # or "binance", "okx", nt.Binance(market="usdm"), NautilusVenue("bybit")
    universe_refresh_secs=300.0,  # hot-add newly listed contracts without restart
    risk_limits=nt.RiskLimits(
        max_drawdown_pct=0.10,
        max_daily_loss_pct=0.05,
        max_order_notional_usd=25_000.0,
        on_trip="flatten_and_halt",
    ),
    flatten_on_stop=True,
    # allocated_capital=50_000.0, isolate_positions=True,  # shared-account isolation
    state_dir="/tmp/hl_paper_state",
    max_seconds=8,
    stop_event=stop,
    on_bar_step=lambda ts_ns, closes: print(ts_ns, closes),
)
print(live_res.summary())
saved = nt.load_live_state("/tmp/hl_paper_state")

# Mode B execution policies & venue-side resting reduce-only StopMarketOrders:
# strat.weights(w, every="24h", order=nt.Order.limit_chase(offset_bps=1.0, max_chases=3))
# strat.weights(w, every="24h", order=nt.Order.post_only(fallback_after_secs=10.0))
# strat.weights(w, every="24h", order=nt.Order.twap(slices=4, interval_secs=15.0))
# strat.stop_loss(pct=0.05, resting=True)
```

`nt.paper(...)` connects NautilusTrader v2's native Rust `HyperliquidDataClient` to live Hyperliquid mainnet quotes, trades, mark/index prices, funding, native WS `HyperliquidAllDexsAssetCtxs`, and bars (automatically synthesizing sub-minute `< 1m` bars such as `5s` via `HyperliquidLiveTradeBarStream`), routes orders into Nautilus's `SandboxExecutionClient`, polls bulk `impactPxs` / extended 0xArchive barbell streams via `LiveAuxPollerProtocol`, streams live `liq_buy_usd`/`liq_sell_usd` over `OxArchiveLiveLiquidationStream` whenever an `OxArchive` adapter is attached and required by the strategy, supports external `stop_event` and `on_bar_step` lifecycle hooks, enforces runtime risk circuit breakers (`nt.RiskLimits` with `"flatten_and_halt"`/`"halt"` and optional `stop_on_trip=True`, never blocking reduce-only exits), emergency flatten (`naughty flatten <target>` / `naughty stop --flatten` / `flatten_on_stop=True`), shared-account equity isolation (`allocated_capital`, `isolate_positions`), emits `sd_notify` `READY=1`/`WATCHDOG=1`/`STOPPING=1` heartbeats under `--service` (`Type=notify`, `WatchdogSec=60s` via `--watchdog-secs`) alongside a stale-feed liveness tripwire (`--stale-feed-timeout`, default `auto`, raising `nt.StaleFeedError` on silent WS stalls), and persists atomic `state.json` + plan-fingerprint-validated `strategy_state.json` (raising `naughty.compiler.CheckpointCompatibilityError` on strategy/timeframe/plan mismatch) + size-rotated `events.jsonl` (10 MiB x 5 backups via `--events-max-mb`/`--events-backups`) + concurrent SQLite WAL `ledger.db` (queryable via `naughty report` / `naughty.live.LiveLedgerReader`, tracking fills, trades, hourly funding attribution, and external capital flows, with bar-flush `equity_snapshots` throttled to `60s` by default via `--equity-snapshot-interval` / `equity_snapshot_interval_secs`—pass any duration or `0`/`off` for every bar—and automatic drawdown-preserving 7d-raw / 1h-bucket compaction) guarded by `naughty.live.StateDirLock` in `state_dir`.

### 6. Desired-Position WebSocket Feed into `trade-gw` (`nt.signal_feed`)

Broadcast a paper session's net position as trade-gw `desired_position` intents. Position opens, changes, and closes publish immediately with zero bar lag, and each bar close emits a full-universe heartbeat snapshot. Naughty hosts the WebSocket; trade-gw's `ws_client` signal source connects out, and the destination account is selected in the trade-gw dashboard. No exchange order is placed by naughty.

```python
import naughty as nt

feed = nt.TradeGwSignalFeed(strategy=strat.name, port=8765)  # account=None -> routed by trade-gw
res = nt.paper(strat, timeframe="1m", signal_feed=feed, stop_event=stop)
# or the convenience wrapper:
# res = nt.signal_feed(strat, timeframe="1m", port=8765, stop_event=stop)
```

Or via the CLI (including `--service` for a systemd user unit; supply bearer auth via `NAUGHTY_SIGNAL_AUTH_TOKEN` / `--env-file`):

```bash
naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765
```

When the feed starts it prints one line: an import token (`naughty-import:v1:...`). Paste it into trade-gw's **Signals → Import from naughty** box, pick the account, and press Import. trade-gw decodes the token, creates (or refreshes) the `ws_client` source with the full JSON-Pointer mapping, and binds it to the selected account. Re-pasting the same token updates the existing source instead of duplicating it. The token never contains the bearer secret; supply it separately in the import form if you set `auth_token=` / `NAUGHTY_SIGNAL_AUTH_TOKEN`.

When trade-gw runs in Docker, trade-gw automatically rewrites a loopback URL (`127.0.0.1`/`localhost`) to `host.docker.internal` on import so the container can reach the feed on the host. Pass `advertise_url="ws://..."` (or `--advertise-url`) if the feed must be reached through another address. Set `disconnect_flatten_after_ms` (default `30_000` ms in `nt.signal_feed(...)`) as the safety net; reconnects replay the latest per-symbol target.

---

## Backpack perpetual market making

Naughty can broadcast two-sided post-only quotes over the signal WebSocket to trade-gw. The example includes a public-data paper mode, a reproducible five-market replay, and instructions for connecting the gateway. [Strategy and run instructions](examples/backpack_mm/README.md)

## Documentation & Verification

- Agent Skill Runbook: [`.agents/skills/naughty/SKILL.md`](./.agents/skills/naughty/SKILL.md)

```bash
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest -v
```

---

## Disclaimer

**Not financial advice. Use entirely at your own risk.**

`naughty` is provided strictly for educational, research, and software development purposes. Nothing in this repository constitutes financial, investment, trading, legal, or tax advice. Algorithmic trading—especially in cryptocurrency, perpetual futures, and leveraged derivatives—carries a substantial risk of financial loss, including the complete loss of deployed capital, due to market volatility, slippage, liquidation, strategy or software defects, data feed issues, network interruptions, and exchange outages.

The authors, maintainers, and contributors (`voladelta`) make no warranties of any kind and **accept zero responsibility or liability for any financial loss, trading loss, lost profits, or other damages** resulting from the use or misuse of this software, whether in historical backtesting, paper trading, signal feeds, or live order execution. You are solely responsible for validating your strategies, configuring risk limits, safeguarding private keys, and all orders submitted from your accounts.

## License

Licensed under the [MIT License](./LICENSE).

