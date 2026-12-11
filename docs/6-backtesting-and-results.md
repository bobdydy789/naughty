# Backtesting and Results

<details>
<summary>Relevant source files</summary>

- [src/naughty/_templates/project/AGENTS.md.tmpl](../src/naughty/_templates/project/AGENTS.md.tmpl)
- [src/naughty/expr/__init__.py](../src/naughty/expr/__init__.py)
- [src/naughty/runner/__init__.py](../src/naughty/runner/__init__.py)
- [src/naughty/runner/session.py](../src/naughty/runner/session.py)
- [src/naughty/runner/venues.py](../src/naughty/runner/venues.py)

</details>

The `naughty.runner` package is the batch-execution half of the system: it turns raw OHLCV sources into a prepared, quantized dataset, drives a NautilusTrader `BacktestEngine` with a compiled `NaughtyStrategy`, and converts engine output into analytics objects (`BacktestResult`, `SweepResult`) and tearsheets.

The public surface is re-exported lazily from [src/naughty/runner/__init__.py#L6-L82](../src/naughty/runner/__init__.py#L6-L82) which also installs a `_RunnerModule` subclass so the lazily-exported `sweep`*function* is not shadowed by the `naughty.runner.sweep`*module* [src/naughty/runner/__init__.py#L42-L51](../src/naughty/runner/__init__.py#L42-L51)

Sources: [src/naughty/runner/__init__.py#L1-L82](../src/naughty/runner/__init__.py#L1-L82)

## Module Map

| Module | Role | Key symbols |
| --- | --- | --- |
| `runner/data.py` | OHLCV ingestion, resampling, precision inference, dataset assembly | `BarArraySeries`, `QuantizedOhlcv`, `DataInput`, `_prepare_execution_dataset`, `_PreparedDataset` [src/naughty/runner/data.py#L1-L80](../src/naughty/runner/data.py#L1-L80) |
| `runner/_stage1.py` | Coarse universe pruning before full dataset build | `prune_never_picked_universe_symbols`, `_build_stage1_quantized_ohlcv`, `universe_with_common_excludes` [src/naughty/runner/data.py#L43-L47](../src/naughty/runner/data.py#L43-L47), [src/naughty/runner/sweep.py#L28](../src/naughty/runner/sweep.py#L28) |
| `runner/venues.py` | Venue presets, fee/slippage models, synthetic instruments | `VenueSpec`, `Fees`, `TieredFeeConfig`, `AssetClass`, `make_bar_type`, `build_synthetic_instrument` [src/naughty/runner/venues.py#L76-L200](../src/naughty/runner/venues.py#L76-L200) |
| `runner/session.py` | Reusable engine/venue/funding session and run driver | `_ReusableBacktestSession`, `execute_nautilus_backtest` [src/naughty/runner/session.py#L146-L153](../src/naughty/runner/session.py#L146-L153), [src/naughty/runner/session.py#L693-L721](../src/naughty/runner/session.py#L693-L721) |
| `runner/results.py` | Metrics, frames, statistics, sweep aggregation | `BacktestResult`, `SweepResult`, `_compute_metrics_and_frames` [src/naughty/runner/results.py#L133-L135](../src/naughty/runner/results.py#L133-L135), [src/naughty/runner/results.py#L641-L646](../src/naughty/runner/results.py#L641-L646) |
| `runner/tearsheet.py` | Terminal / markdown / HTML rendering | `TearsheetFormat`, `TearsheetTheme`, `render_tearsheet`, `detect_drawdown_episodes`, `build_tearsheet_data` [src/naughty/runner/results.py#L370-L432](../src/naughty/runner/results.py#L370-L432) |
| `runner/sweep.py` | Public `run()` / `sweep()` APIs, process pool | `run`, `sweep`, `shutdown_sweep_pool` [src/naughty/runner/sweep.py#L573-L574](../src/naughty/runner/sweep.py#L573-L574), [src/naughty/runner/sweep.py#L662-L663](../src/naughty/runner/sweep.py#L662-L663) |

Sources: [src/naughty/runner/__init__.py#L6-L39](../src/naughty/runner/__init__.py#L6-L39), [src/naughty/runner/data.py#L1-L80](../src/naughty/runner/data.py#L1-L80), [src/naughty/runner/venues.py#L76-L200](../src/naughty/runner/venues.py#L76-L200), [src/naughty/runner/session.py#L146-L153](../src/naughty/runner/session.py#L146-L153), [src/naughty/runner/results.py#L133-L135](../src/naughty/runner/results.py#L133-L135), [src/naughty/runner/sweep.py#L1-L54](../src/naughty/runner/sweep.py#L1-L54)

## Data Preparation and Backtest Sessions

`run()` first calls `strategy.inspect(timeframe=..., symbol=...)` to obtain a `StrategyPlan`, then hands the plan's timeframes, referenced symbols and reference-only symbols to `_prepare_execution_dataset()`, which resolves data sources/adapters, venue spec and fees, window bounds, missing-bar policy and optional stage-1 pruning [src/naughty/runner/sweep.py#L608-L642](../src/naughty/runner/sweep.py#L608-L642). The resulting `_PreparedDataset` carries per-symbol/per-timeframe `BarArraySeries` with auxiliary streams, instrument-id strings and the `VenueSpec` [src/naughty/runner/session.py#L69-L81](../src/naughty/runner/session.py#L69-L81)

`_ReusableBacktestSession` builds venues, `PerpFundingModule`s, synthetic instruments, Nautilus `Bar` objects and `QuantizedOhlcv` arrays once, then resets between sweep combinations via `engine.reset()` / `clear_strategies()` / `mod.reset()` so no state leaks across runs [src/naughty/runner/session.py#L146-L153](../src/naughty/runner/session.py#L146-L153), [src/naughty/runner/session.py#L620-L647](../src/naughty/runner/session.py#L620-L647) Fee modelling picks `_SpreadSlipFeeModel` when the venue includes spread or stop slippage, otherwise Nautilus `MakerTakerFeeModel` [src/naughty/runner/session.py#L84-L103](../src/naughty/runner/session.py#L84-L103); perp funding series are assembled per venue from `funding`/`mark_px` aux arrays only for `AssetClass.CRYPTO_PERP` [src/naughty/runner/session.py#L106-L143](../src/naughty/runner/session.py#L106-L143)

For details, see [Data Preparation and Backtest Sessions](./6.1-data-preparation-and-backtest-sessions.md).

Sources: [src/naughty/runner/sweep.py#L608-L642](../src/naughty/runner/sweep.py#L608-L642), [src/naughty/runner/session.py#L69-L153](../src/naughty/runner/session.py#L69-L153), [src/naughty/runner/session.py#L620-L647](../src/naughty/runner/session.py#L620-L647)

### Session run sequence
```mermaid
sequenceDiagram
    participant Caller as "run()"
    participant Sess as "_ReusableBacktestSession"
    participant Strat as "NaughtyStrategy"
    participant Eng as "BacktestEngine"
    participant Res as "_compute_metrics_and_frames"
    Caller->>Sess: "run_strategy(nautilus_strategy | strategy_name | params)"
    Sess->>Strat: "naughty_ingest_aux_series(_aux_payload)"
    Sess->>Strat: "naughty_precompute_backtest_tape(_quantized_ohlcv | cse_cache)"
    Sess->>Eng: "add_strategy() + run()"
    Eng-->>Sess: "cache.positions(), cache.orders()"
    Sess->>Sess: "_compute_final_equity(), _extract_nautilus_stats()"
    Sess->>Res: "equity_points, positions, orders, diagnostics, funding pnl"
    Res-->>Caller: "BacktestResult"
```

Sources: [src/naughty/runner/session.py#L620-L688](../src/naughty/runner/session.py#L620-L688)

## Results, Metrics and Tearsheets

`BacktestResult` is a frozen slotted dataclass holding `metrics`, `compiler_diagnostics` and lazily materialized Polars frames behind raw NumPy arrays (`_equity_raw`, `_trades_raw`, `_watched_raw`) [src/naughty/runner/results.py#L133-L162](../src/naughty/runner/results.py#L133-L162), [src/naughty/runner/results.py#L232-L268](../src/naughty/runner/results.py#L232-L268) Public accessors include `equity_curve()`, `trades()`, `watched()`, `monthly()`, `drawdowns(top=...)`, `stats()` (native Nautilus `PortfolioAnalyzer` stats alongside naughty metrics), `summary()`, `diagnose()` and `metric_value()` [src/naughty/runner/results.py#L270-L290](../src/naughty/runner/results.py#L270-L290), [src/naughty/runner/results.py#L291-L375](../src/naughty/runner/results.py#L291-L375), [src/naughty/runner/results.py#L427-L470](../src/naughty/runner/results.py#L427-L470)

Metrics are computed from the equity step-return array: drawdown/Sharpe/Sortino/CAGR/Calmar in `_compute_return_metrics` [src/naughty/runner/results.py#L898-L940](../src/naughty/runner/results.py#L898-L940) and tail/drawdown-episode extensions (ulcer index, time underwater, VaR/CVaR, omega, martin ratio) in `_compute_extended_return_metrics` [src/naughty/runner/results.py#L941-L1000](../src/naughty/runner/results.py#L941-L1000) Robustness statistics are delegated to `naughty.validation.stats` (`psr()`, `dsr()`, bootstrap/trade-Monte-Carlo/stability reports) [src/naughty/runner/results.py#L493-L520](../src/naughty/runner/results.py#L493-L520), [src/naughty/runner/results.py#L620-L639](../src/naughty/runner/results.py#L620-L639) Rendering goes through `runner/tearsheet.py` via `tearsheet_stats()` and `tearsheet(path=None, format=...)`, which supports terminal Braille, markdown and uPlot HTML and infers format from file extension [src/naughty/runner/results.py#L370-L432](../src/naughty/runner/results.py#L370-L432)

For details, see [Results, Metrics and Tearsheets](./6.2-results-metrics-and-tearsheets.md).

Sources: [src/naughty/runner/results.py#L133-L162](../src/naughty/runner/results.py#L133-L162), [src/naughty/runner/results.py#L232-L470](../src/naughty/runner/results.py#L232-L470), [src/naughty/runner/results.py#L493-L520](../src/naughty/runner/results.py#L493-L520), [src/naughty/runner/results.py#L898-L1000](../src/naughty/runner/results.py#L898-L1000)

## Parameter Sweeps

`sweep(template, ...)` requires a `@nt.strategy` `StrategyTemplate`, expands its grid (optionally filtered by `where`) in the parent process and builds **one** shared dataset from the union of all variants' plans — union of timeframes, referenced symbols, required streams, reference-only symbols, tradable symbols and `min_resolution` — before binding each variant's own plan against the resolved instrument map [src/naughty/runner/sweep.py#L348-L466](../src/naughty/runner/sweep.py#L348-L466), [src/naughty/runner/sweep.py#L662-L743](../src/naughty/runner/sweep.py#L662-L743). Each grid entry becomes a `_SweepIndexedItem`, and a shared `_SweepSharedConfig` carries dataset, capital, missing-bar/ffill, stale-position and timeout settings into execution [src/naughty/runner/sweep.py#L449-L466](../src/naughty/runner/sweep.py#L449-L466), [src/naughty/runner/sweep.py#L716-L730](../src/naughty/runner/sweep.py#L716-L730)

Execution is serial or multiprocess: `_resolve_worker_count` falls back to a single worker when the grid is small, below `_PARALLEL_BAR_WORK_THRESHOLD` work units, or when the supplied `fill_model`/`fee_model` is not picklable (checked by `_is_picklable`) [src/naughty/runner/sweep.py#L466-L500](../src/naughty/runner/sweep.py#L466-L500), [src/naughty/runner/sweep.py#L309-L316](../src/naughty/runner/sweep.py#L309-L316), [src/naughty/runner/sweep.py#L57-L58](../src/naughty/runner/sweep.py#L57-L58) Chunks are dispatched over a cached `ProcessPoolExecutor` with `BrokenProcessPool` retry [src/naughty/runner/sweep.py#L503-L517](../src/naughty/runner/sweep.py#L503-L517). The output `SweepResult` exposes `to_polars(sort_by=...)`, `best(metric)`, and overfitting diagnostics `dsr()`, `pbo()` (CSCV) and `plateau()` built on an aligned per-variant return matrix [src/naughty/runner/results.py#L641-L760](../src/naughty/runner/results.py#L641-L760)

For details, see [Parameter Sweeps](./6.3-parameter-sweeps.md).

Sources: [src/naughty/runner/sweep.py#L56-L70](../src/naughty/runner/sweep.py#L56-L70), [src/naughty/runner/sweep.py#L309-L517](../src/naughty/runner/sweep.py#L309-L517), [src/naughty/runner/sweep.py#L662-L743](../src/naughty/runner/sweep.py#L662-L743), [src/naughty/runner/results.py#L641-L760](../src/naughty/runner/results.py#L641-L760)

## How the pieces relate

The same `_PreparedDataset` + session objects serve both the single-run `run()` path and the sweep path, which is why sweeps can reuse a single engine per worker; and `BacktestResult`'s raw return arrays are the input contract for the validation layer described in [Section 7](./7-validation-and-robustness.md).

Sources: [src/naughty/runner/sweep.py#L573-L743](../src/naughty/runner/sweep.py#L573-L743), [src/naughty/runner/session.py#L146-L153](../src/naughty/runner/session.py#L146-L153), [src/naughty/runner/results.py#L133-L162](../src/naughty/runner/results.py#L133-L162), [src/naughty/runner/results.py#L641-L760](../src/naughty/runner/results.py#L641-L760)
