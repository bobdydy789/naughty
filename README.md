# naughty

**Declarative, strictly causal, statically typed Python 3.15 DSL that compiles directly into native [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) (`v2.0.0rc10` Rust/PyO3) `Strategy` instances—with pluggable Hyperliquid (HIP-3 + Perps), 0xArchive, and TradFi adapters.**

`naughty` (`import naughty as nt`) unifies OHLCV, microstructure/derivative streams (`oi`, `premium`, `funding`, `buy_vol`, `sell_vol`, `spread`, `l1_depth_usd`), cross-venue reference feeds (`TradFi -> Hyperliquid`), DST-aware session clocks, bar/tick resolutions, Nautilus Rust tearsheets, and live paper/sandbox execution through **one declarative `nt.Strategy` AST**.

- **One Unified AST, Research to Live:** The exact same `nt.Strategy` runs fast backtests (`nt.run`), parallel sweeps (`nt.sweep`), interactive Plotly tearsheets (`res.tearsheet`), paper trading on live exchange feeds (`nt.paper`), and live execution (`nt.live`).
- **Pluggable, Capability-Driven Adapters (`.use(...)`):**
  - `nt.Hyperliquid(hip3=True, ...)` wraps Nautilus v2's native Rust `HyperliquidDataClient`, `HyperliquidExecutionClient`, and `SandboxExecutionClient` (including negative maker rebates and HIP-3 `xyz:XYZ100`).
  - `nt.OxArchive(...)` inspects `strat.inspect()` to load/fetch ONLY the auxiliary streams (`oi`, `premium`, `buy_vol`, `l1_depth_usd`, `liq_*`) and resolution (`bar` vs `tick`) your strategy actually requires—with strict `snap_ts_ms <= bar_close_ms` causality and `crossed=True` `(trade_id, order_id)` dedup.
  - `nt.ParquetTradFi(...)` / `nt.YahooTradFi(...)` / `nt.TradFi(...)` stream data-only (`tradeable=False`) reference series (`^VIX`, `^VXN`, `NQ=F`, `QQQ`) causally into `CompiledTape` so TradFi signals can trade Hyperliquid without ever routing orders to TradFi symbols.
- **Native Nautilus Rust Indicators & Tearsheets:** Wraps Nautilus v2's compiled Rust `nautilus_trader.indicators` (`sma`, `ema`, `rma`, `wma`, `dema`, `hma`, `kama`, `bbands`, `atr`, `keltner`, `donchian`) and `nautilus_trader.analysis` (`PortfolioAnalyzer` + interactive Plotly `create_tearsheet`).
- **Zero Implicit State Machines:** Immutable frozen AST nodes, explicit algebraic FSMs, atomic JSON state persistence, and 100% clean `ruff` + `ty` static checking.

---

## Requirements & Installation

Requires **Python `>= 3.15`** and **[`uv`](https://docs.astral.sh/uv/)**.

```bash
uv sync --all-extras
```

`pandas` is optional and lazily imported; install the `pandas` (or `tearsheet`) extra only if you pass `pandas.DataFrame` inputs or call `res.tearsheet()`.

To add `naughty` to a Python `>= 3.15` project managed by `uv`:

```toml
[project]
requires-python = ">=3.15"
dependencies = ["naughty"]

[tool.uv]
prerelease = "allow"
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
        nt.OxArchive(legacy_nq_dir="/home/this_pc/nq-absorption-fade/data"),
        nt.ParquetTradFi("/home/this_pc/nq-absorption-fade/data/tradfi_2026"),
    )
    .short(enter=nt.all_of(poke_up, doi_6m_ok, premium > 0.0, l1_ok, vix_ok, sess_ok), exit=close <= mean - 0.25 * sd)
    .long(enter=nt.all_of(poke_dn, doi_6m_ok, premium < 0.0, l1_ok, vix_ok, sess_ok), exit=close >= mean + 0.25 * sd)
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
            nt.OxArchive(legacy_nq_dir="/home/this_pc/nq-absorption-fade/data"),
            nt.ParquetTradFi("/home/this_pc/nq-absorption-fade/data/tradfi_2026"),
        )
        .long(enter=signal, exit=close["NQ=F"] < ema(close["NQ=F"], ema_n))
        .size(qty=5.0)
        .stop_loss(pct=0.01)
    )

grid = nt.sweep(tradfi_lead_hl, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-15")
print(grid.to_polars())
```

### 3. Paper Trading Against Real Hyperliquid Mainnet (`nt.paper`)

```python
live_res = nt.paper(
    strat,
    timeframe="1m",
    symbol="xyz:XYZ100",
    state_dir="/tmp/hl_paper_state",
    max_seconds=8,
)
print(live_res.summary())
```

`nt.paper(...)` connects NautilusTrader v2's native Rust `HyperliquidDataClient` to live Hyperliquid mainnet quotes, trades, mark/index prices, funding, and bars, routes orders into Nautilus's `SandboxExecutionClient`, refreshes HIP-3 `oi`/`premium` via `metaAndAssetCtxs`, and persists atomic `state.json` + structured `events.jsonl` in `state_dir`.

---

## Documentation & Verification

- Agent Skill Runbook: [`.agents/skills/naughty/SKILL.md`](./.agents/skills/naughty/SKILL.md)
- Full Technical Specification: [`.agents/skills/naughty/references/spec.md`](./.agents/skills/naughty/references/spec.md)

```bash
uv run ruff check . && uv run ty check && uv run pytest -v
```
