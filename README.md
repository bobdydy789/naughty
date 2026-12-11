# naughty

**A declarative, strictly causal Python 3.15 DSL that compiles trading strategies into native [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) v2 (`Rust/PyO3`) strategies.**

Define a strategy once as an immutable `nt.Strategy` AST and run the exact same object across historical backtests, parallel parameter sweeps, statistical validation, paper trading, `trade-gw` signal feeds, and live execution—with pluggable Hyperliquid, Binance, 0xArchive, and TradFi adapters.

## Why `naughty`

- **One strictly causal AST, research to live** — immutable `Expr` DAGs with zero look-ahead compile into native NautilusTrader v2 strategies, supporting both discrete Mode A entries/brackets and continuous Mode B portfolio weights ([Core Concepts](./docs/1.3-core-concepts-causality-mode-a-vs-mode-b.md)).
- **Pluggable, capability-driven adapters** — attach Hyperliquid (Perps + HIP-3), Binance (Vision + Nautilus), 0xArchive microstructure streams, or data-only TradFi reference feeds via `.use(...)`; `strat.inspect()` verifies stream and resolution coverage before loading data ([Data Adapters](./docs/5-data-adapters.md)).
- **Survivorship-free PIT universes & cross-sectional portfolios** — separate Stage-1 Point-in-Time universe selection (`nt.Universe`, seasoning, hysteresis, delisting flattens, 0-ULP coarse pruning) from Stage-2 cross-sectional alpha (`.cs.*`, `.cs.long_short`, `.cs.neutralize`) ([PIT Universe & Portfolios](./docs/3.2-pit-universe-and-portfolio-models.md)).
- **Built-in overfitting & robustness validation** — Layer-1 tests (PSR, DSR, stationary/circular block bootstrap, trade MC, LOBO stability, CSCV/PBO, plateau checks) and Layer-2 engine validators (MCPT, walk-forward, friction stress) with zero extra dependencies ([Validation](./docs/7-validation-and-robustness.md)).
- **Hardened live execution & operations** — hard risk circuit breakers (`nt.RiskLimits`), atomic checkpoints with plan-fingerprint validation, SQLite WAL ledger with hourly funding attribution, systemd `--user` supervision, HTTP ops/Prometheus endpoint, `trade-gw` signal feed, and 3-way backtest/live parity verification ([Live & Paper Trading](./docs/8-live-and-paper-trading.md)).
- **Fast Python 3.15 ergonomics** — PEP 810 lazy imports keep startup cheap, zero-dependency quant tearsheets render to terminal Braille, Markdown, or uPlot HTML, and the codebase is 100% typed (`ruff` + `ty`) ([Package Layout](./docs/1.2-package-layout-and-public-api.md)).

## Requirements & Installation

Requires **Python `>= 3.15`** and **[`uv`](https://docs.astral.sh/uv/)**.

```bash
uv sync --all-extras
```

To add `naughty` to a `uv` project (`pandas` is optional and lazily imported):

```toml
[project]
requires-python = ">=3.15"
dependencies = ["naughty>=0.13.0"]

[tool.uv]
prerelease = "allow"
```

## CLI Quickstart

```bash
# Scaffold a ready-to-run quant project (includes AGENTS.md, agent skill, and starter strategy)
naughty init my-quant-project
cd my-quant-project && uv sync

# Backtest, sweep, and validate
uv run naughty backtest strategies/ema_cross.py --duration 7d --validate --tearsheet
uv run naughty sweep strategies/ema_cross.py --where 'fast < slow' --validate --export sweep.csv
uv run naughty validate strategies/ema_cross.py --walk-forward --stress --mcpt --n-perms 100

# Dry-run compile, paper trade, signal-feed, or go live
uv run naughty run dry strategies/ema_cross.py --symbol BTC
uv run naughty run paper strategies/ema_cross.py --symbol BTC --timeframe 1m --service
uv run naughty run signal-feed strategies/ema_cross.py --symbol BTC -t 1m --port 8765
uv run naughty run live strategies/ema_cross.py --symbol BTC -t 1m --max-drawdown-pct 0.10 --confirm-live

# Supervise running services
uv run naughty ps
uv run naughty logs ema-cross-paper -n 100 -f
uv run naughty report ema-cross-paper --duration 24h
uv run naughty halt ema-cross-paper
uv run naughty flatten ema-cross-paper
uv run naughty stop ema-cross-paper --flatten --clean
```

See [Getting Started and the CLI](./docs/1.1-getting-started-and-cli.md) for all flags, `--json` output, and `naughty ops`.

## Code Examples

### 1. Quickstart: Dual-EMA Crossover, Backtest to Paper/Live

```python
import naughty as nt
from naughty.ta import close, ema

fast, slow = ema(close, 12), ema(close, 26)
cross_up = nt.all_of(fast.lag(1) <= slow.lag(1), fast > slow)
cross_down = nt.all_of(fast.lag(1) >= slow.lag(1), fast < slow)

strat = (
    nt.Strategy("ema_cross")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.Binance(market="usdm"))
    .long(enter=cross_up, exit=cross_down)
    .short(enter=cross_down, exit=cross_up)
    .size(pct_equity=0.25)
    .stop_loss(pct=0.02)
)

plan = strat.inspect(timeframe="1h")  # static check before loading any data
res = nt.run(strat, timeframe="1h", symbol="BTC", start="2026-01-01", end="2026-06-01")
print(res.summary())
res.tearsheet("ema_cross.html")

# Run the exact same strategy object in paper mode (or nt.live(..., confirm_live=True))
live_res = nt.paper(
    strat,
    timeframe="1m",
    symbol="BTC",
    risk_limits=nt.RiskLimits(
        max_drawdown_pct=0.10, max_daily_loss_pct=0.05, on_trip="flatten_and_halt"
    ),
    state_dir="./state/ema_cross",
)
```

### 2. Mode A: Microstructure + TradFi Guard on Hyperliquid HIP-3

```python
import naughty as nt
from naughty.streams import l1_depth_usd, oi, premium
from naughty.ta import bbands, close, high, low

bb = bbands(close, 20, 3.0, ddof=0)
sd = (bb.upper - bb.middle) / 3.0

poke_up = nt.all_of(high.lag(1) > bb.upper.lag(1), high.lag(2) <= bb.upper.lag(2), high <= bb.upper)
poke_dn = nt.all_of(low.lag(1) < bb.lower.lag(1), low.lag(2) >= bb.lower.lag(2), low >= bb.lower)
filters = nt.all_of(
    (oi - oi.lag(2)) / oi.lag(2).clip(lower=1e-9) >= 0.0,
    l1_depth_usd.median(20) >= 100_000.0,
    (close["^VIX"] / close["^VXN"]) <= 0.78,
    nt.in_session(tz="America/New_York", start="17:00", end="09:24", exclude=["02:00-05:00"]),
)

strat = (
    nt.Strategy("xyz100_fade")
    .use(
        nt.Hyperliquid(hip3=True, fee_preset="retail_tt"),
        nt.OxArchive(cache_dir="./data"),
        nt.ParquetTradFi("./data/tradfi"),
    )
    .short(enter=nt.all_of(poke_up, premium > 0.0, filters), exit=close <= bb.middle - 0.25 * sd)
    .long(enter=nt.all_of(poke_dn, premium < 0.0, filters), exit=close >= bb.middle + 0.25 * sd)
    .size(qty=20.0)
    .stop_loss(offset=60.0)
    .max_hold("30b")
    .session_flatten("09:30", tz="America/New_York")
)

res = nt.run(strat, timeframe="3m", symbol="xyz:XYZ100")
print(res.summary())
```

### 3. Mode B: Survivorship-Free PIT Cross-Sectional Portfolio

```python
import naughty as nt
from naughty.ta import close

dvol_7d = nt.stream("quote_vol").sma(7).tf("1d")

# Stage 1: monotonic 30d seasoning + liquidity gate + hysteresis + delisting flatten
pit_universe = nt.Universe.top_k(
    20,
    where=dvol_7d >= 5_000_000.0,
    by=dvol_7d,
    every="7d",
    buffer=5,
    min_age="30d",
    min_size=10,
    max_stale="1d",
    exclude=("BTC",),
)

# Stage 2: 7-day cross-sectional momentum with inverse-volatility weighting
ret_7d = close.ret(42)
vol_7d = close.ret_vol(42).clip(lower=1e-4)
weights = ret_7d.cs.zscore().cs.long_short(
    top=5, bottom=5, gross=1.0, max_abs=0.12, weight_by=1.0 / vol_7d
)

pit_strat = (
    nt.Strategy("pit_cs_momentum")
    .use(nt.Hyperliquid(hip3=False, fee_preset="retail_tt"), nt.OxArchive(cache_dir="./hl_cache"))
    .universe(pit_universe)
    .weights(weights, every="24h", drift=0.02)
)

# symbols=None discovers the full historical pool (including delisted coins) and prunes dead symbols
res = nt.run(pit_strat, timeframe="4h", start="2025-01-01", end="2025-12-31")
```

### 4. Parameterized Templates, Parallel Sweeps & Statistical Validation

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
print(grid.dsr().summary())  # Deflated Sharpe Ratio with effective trials
print(grid.pbo().summary())  # Exact CSCV Probability of Backtest Overfitting
print(grid.plateau("sharpe").summary())

wf = nt.walk_forward(
    tradfi_lead_hl, data=tapes, timeframe="15m", n_splits=5, embargo_bars=4, warmup_bars=60
)
mcpt = nt.mcpt(
    tradfi_lead_hl(ema_n=10, vix_max=0.85), data=tapes, timeframe="15m", n_perms=200, seed=42
)
stress = nt.stress_test(tradfi_lead_hl(ema_n=10, vix_max=0.85), data=tapes, timeframe="15m")
```

## Documentation

Full architecture and API reference lives in [`docs/`](./docs/README.md):

| Section | Covers |
| --- | --- |
| [1. Foundations](./docs/1-overview.md) | Overview, CLI reference, package layout, causality, Mode A vs Mode B |
| [2. Expression DSL](./docs/2-expression-dsl.md) | AST nodes, session clocks, `naughty.ta`, `.cs.*` operators, aux streams & funding |
| [3. Strategy Authoring](./docs/3-strategy-authoring.md) | `Strategy` builder, PIT `Universe`, multi-sleeve portfolios, `StrategyPlan`, `@nt.strategy` |
| [4. Compiler & Execution Engine](./docs/4-compiler-and-execution-engine.md) | `NaughtyStrategy` runtime, tapes, checkpointing, Mode A/B OMS, risk guards & invariants |
| [5. Data Adapters](./docs/5-data-adapters.md) | Base infrastructure, Hyperliquid, Binance Vision, 0xArchive, TradFi reference feeds |
| [6. Backtesting & Results](./docs/6-backtesting-and-results.md) | Data prep, sessions, metrics, tearsheets, parallel sweeps |
| [7. Validation & Robustness](./docs/7-validation-and-robustness.md) | Layer-1 stats (PSR, DSR, bootstrap, PBO) and Layer-2 validators (MCPT, WFA, stress) |
| [8. Live & Paper Trading](./docs/8-live-and-paper-trading.md) | LiveNode, aux bridge, state/locks/control, SQLite WAL ledger, systemd/ops, `trade-gw` signal feed, parity |
| [9. Development & Tooling](./docs/9-development-testing-and-tooling.md) | Build, static analysis, test suite organization, agent skill & templates |
| [10. Glossary](./docs/10-glossary.md) | Definitions and module index |

- Agent Skill Runbook: [`.agents/skills/naughty/SKILL.md`](./.agents/skills/naughty/SKILL.md)

## Verification

```bash
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest -v
```

## Disclaimer

**Not financial advice. Use entirely at your own risk.**

`naughty` is provided strictly for educational, research, and software development purposes. Nothing in this repository constitutes financial, investment, trading, legal, or tax advice. Algorithmic trading—especially in cryptocurrency, perpetual futures, and leveraged derivatives—carries a substantial risk of financial loss, including the complete loss of deployed capital, due to market volatility, slippage, liquidation, strategy or software defects, data feed issues, network interruptions, and exchange outages.

The authors, maintainers, and contributors (`voladelta`) make no warranties of any kind and **accept zero responsibility or liability for any financial loss, trading loss, lost profits, or other damages** resulting from the use or misuse of this software, whether in historical backtesting, paper trading, signal feeds, or live order execution. You are solely responsible for validating your strategies, configuring risk limits, safeguarding private keys, and all orders submitted from your accounts.

## License

Licensed under the [MIT License](./LICENSE).
