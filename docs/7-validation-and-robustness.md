# Validation and Robustness

<details>
<summary>Relevant source files</summary>

- [src/naughty/validation/__init__.py](../src/naughty/validation/__init__.py)
- [src/naughty/validation/stats.py](../src/naughty/validation/stats.py)
- [tests/test_validation.py](../tests/test_validation.py)

</details>

`naughty.validation` is a two-layer overfitting-defense suite that sits between a backtest/sweep and deployment. Layer 1 is pure statistics computed from an already-finished run's step returns and closed-trade PnLs (no re-simulation). Layer 2 re-runs the Nautilus engine on permuted bars, walk-forward splits, or inflated cost assumptions.

The package re-exports everything under `naughty.validation` with lazy imports, and the Layer-2 entry points (`mcpt`, `walk_forward`, `stress_test`, `permute_bars`) are also top-level `nt.*` symbols [src/naughty/validation/__init__.py#L1-L65](../src/naughty/validation/__init__.py#L1-L65)

Sources: [src/naughty/validation/__init__.py#L1-L65](../src/naughty/validation/__init__.py#L1-L65)

## Module layout

| File | Role |
| --- | --- |
| `validation/stats.py` | Layer-1 math: PSR/MinTRL, DSR, block bootstrap, trade Monte Carlo, LOBO stability, CSCV/PBO, parameter plateau, plus shared validators/JSON helpers [src/naughty/validation/stats.py#L1-L24](../src/naughty/validation/stats.py#L1-L24) |
| `validation/permute.py` | Timothy Masters OHLCV log-return bar permutation, single- and multi-asset synchronized [src/naughty/validation/permute.py#L1-L28](../src/naughty/validation/permute.py#L1-L28) |
| `validation/runner.py` | Engine-level re-run harness: MCPT, walk-forward analysis, cost stress testing [src/naughty/validation/runner.py#L1-L69](../src/naughty/validation/runner.py#L1-L69) |

Layer 1 result dataclasses (`PSRResult`, `DSRResult`, `BootstrapResult`, `TradeMonteCarloResult`, `StabilityResult`, `PBOResult`, `PlateauResult`) all expose a `summary()` ASCII table and a JSON-safe `to_dict()` via the `_JsonResult` / `_dataclass_to_dict` helpers [src/naughty/validation/stats.py#L97-L166](../src/naughty/validation/stats.py#L97-L166), [src/naughty/validation/stats.py#L225-L521](../src/naughty/validation/stats.py#L225-L521) Non-finite floats are serialized as `None` so payloads survive `json.dumps(..., allow_nan=False)` [src/naughty/validation/stats.py#L97-L109](../src/naughty/validation/stats.py#L97-L109)

Sources: [src/naughty/validation/stats.py#L1-L24](../src/naughty/validation/stats.py#L1-L24), [src/naughty/validation/stats.py#L97-L166](../src/naughty/validation/stats.py#L97-L166), [src/naughty/validation/stats.py#L225-L521](../src/naughty/validation/stats.py#L225-L521), [src/naughty/validation/permute.py#L1-L28](../src/naughty/validation/permute.py#L1-L28), [src/naughty/validation/runner.py#L1-L69](../src/naughty/validation/runner.py#L1-L69)

## Layer 1 — statistics on an existing run

Layer-1 functions take only arrays: `returns` (bar-step returns), optional `trade_pnls`/`trade_sides`, and `periods_per_year`. They are surfaced as methods on `BacktestResult` — `.psr()`, `.dsr()`, `.bootstrap()`, `.trade_mc()`, `.stability()` — each forwarding `self._step_return_array()` and `self._periods_per_year()` into `naughty.validation.stats` [src/naughty/runner/results.py#L490-L588](../src/naughty/runner/results.py#L490-L588). `BacktestResult.validate()` bundles all five into a single `ValidationReport` whose `summary()` concatenates the sub-table summaries [src/naughty/runner/results.py#L590-L638](../src/naughty/runner/results.py#L590-L638), [src/naughty/validation/stats.py#L524-L535](../src/naughty/validation/stats.py#L524-L535)

Grid-level and multi-run checks live on `SweepResult` and `ReturnLedger`: `.dsr()` deflates the winner's Sharpe by the expected maximum noise Sharpe across the aligned return matrix (duplicate-invariant and correlation-preserving); `.rademacher()` computes empirical Rademacher complexity `R`, the simultaneous `2R` search haircut, Massart's bound, and block-size sensitivity; `.pbo()` runs CSCV over that same matrix; `.plateau()` asks whether the winning grid cell is a plateau or an isolated spike by scoring its 1-step grid neighbors. `ReturnLedger` (`grid.to_ledger()`, `wf.to_ledger()`, `ReturnLedger.from_runs(...)`, `ReturnLedger.load(...)`) archives timestamped net returns and provenance metadata for all candidates—including losers—so multiple sweeps and walk-forward runs can be evaluated jointly.

For the underlying formulas — Lo/Mertens PSR variance with Pearson kurtosis and MinTRL [src/naughty/validation/stats.py#L538-L593](../src/naughty/validation/stats.py#L538-L593) Politis–Romano stationary/circular bootstrap with Carver left-tail flags [src/naughty/validation/stats.py#L295-L350](../src/naughty/validation/stats.py#L295-L350) risk of ruin [src/naughty/validation/stats.py#L353-L384](../src/naughty/validation/stats.py#L353-L384) LOBO/outlier/long-short asymmetry [src/naughty/validation/stats.py#L387-L411](../src/naughty/validation/stats.py#L387-L411) and CSCV logit/PBO construction [src/naughty/validation/stats.py#L1192-L1238](../src/naughty/validation/stats.py#L1192-L1238) — see [Layer-1 Statistical Tests](./7.1-layer-1-statistical-tests.md).

Sources: [src/naughty/runner/results.py#L490-L638](../src/naughty/runner/results.py#L490-L638), [src/naughty/runner/results.py#L683-L772](../src/naughty/runner/results.py#L683-L772), [src/naughty/validation/stats.py#L295-L411](../src/naughty/validation/stats.py#L295-L411), [src/naughty/validation/stats.py#L524-L593](../src/naughty/validation/stats.py#L524-L593), [src/naughty/validation/stats.py#L1192-L1331](../src/naughty/validation/stats.py#L1192-L1331)

## Layer 2 — engine re-runs

Layer 2 re-enters the backtest machinery, so it reuses the sweep infrastructure directly: `_prepare_grid_and_dataset`, `_SweepSharedConfig`, `_SweepIndexedItem`, `_dispatch_pool_chunks` and `_ReusableBacktestSession` [src/naughty/validation/runner.py#L22-L54](../src/naughty/validation/runner.py#L22-L54)

- **`mcpt`** — Monte Carlo Permutation Test over Masters-style OHLCV log-return permutations, with `mode="fixed" | "in_sample" | "oos"` and a Phipson–Smyth `(1 + extreme) / (N + 1)` p-value [src/naughty/validation/runner.py#L71-L78](../src/naughty/validation/runner.py#L71-L78), [src/naughty/validation/runner.py#L659-L683](../src/naughty/validation/runner.py#L659-L683), [src/naughty/validation/runner.py#L686-L719](../src/naughty/validation/runner.py#L686-L719). Each permutation is produced by `_DatasetPermuter.permute(rng)` and replayed through a reused session to avoid engine re-construction [src/naughty/validation/runner.py#L563-L606](../src/naughty/validation/runner.py#L563-L606)
- **`walk_forward`** — rolling or anchored folds with `embargo_bars` and `warmup_bars`, stitched into a compounded OOS equity curve; walk-forward efficiency comes from `_compute_wfe(is_score, oos_score)` [src/naughty/validation/runner.py#L96-L105](../src/naughty/validation/runner.py#L96-L105), [src/naughty/validation/runner.py#L863-L900](../src/naughty/validation/runner.py#L863-L900), [src/naughty/validation/runner.py#L903-L917](../src/naughty/validation/runner.py#L903-L917), [src/naughty/validation/runner.py#L920-L952](../src/naughty/validation/runner.py#L920-L952)
- **`stress_test`** — re-runs a concrete `Strategy` across fee/slippage `multipliers`, scaling declarative `VenueSpec.fees` via `_scale_fees` (maker rebates are shrunk rather than amplified) and interpolating `breakeven_multiplier` / `survives_2x` with `_compute_stress_breakeven` [src/naughty/validation/runner.py#L1129-L1181](../src/naughty/validation/runner.py#L1129-L1181), [src/naughty/validation/runner.py#L1184-L1223](../src/naughty/validation/runner.py#L1184-L1223)

Permutation itself decomposes each bar into gap, close, high and low log-return components anchored at the previous close, guaranteeing OHLC consistency after reshuffling [src/naughty/validation/permute.py#L45-L61](../src/naughty/validation/permute.py#L45-L61) and rejects non-finite or non-positive prices before the log transform [src/naughty/validation/permute.py#L30-L43](../src/naughty/validation/permute.py#L30-L43). For permutation schemes, multi-asset presence-mask synchronization and the worker/chunking harness, see [Layer-2 Engine Validators](./7.2-layer-2-engine-validators.md).

### Layer-2 re-run harness data flow
```mermaid
sequenceDiagram
    participant User
    participant mcpt as "mcpt() (validation/runner.py)"
    participant prep as "_prepare_grid_and_dataset"
    participant perm as "_DatasetPermuter.permute"
    participant sess as "_ReusableBacktestSession"
    participant score as "_extract_score / _summarize_mcpt_scores"
    User->>mcpt: "strategy_or_template, data, timeframe, n_perms"
    mcpt->>prep: "expand grid + build _PreparedDataset"
    mcpt->>perm: "np.random.default_rng(seed_seq)"
    perm-->>mcpt: "permuted _PreparedDataset"
    mcpt->>sess: "reload_dataset(perm_ds | cse_cache)"
    sess-->>mcpt: "BacktestResult per item"
    mcpt->>score: "perm_scores vs real_score"
    score-->>User: "MCPTResult(p_value | z_score | percentile)"
```

Sources: [src/naughty/validation/runner.py#L22-L54](../src/naughty/validation/runner.py#L22-L54), [src/naughty/validation/runner.py#L555-L623](../src/naughty/validation/runner.py#L555-L623), [src/naughty/validation/runner.py#L659-L719](../src/naughty/validation/runner.py#L659-L719), [src/naughty/validation/runner.py#L833-L860](../src/naughty/validation/runner.py#L833-L860), [src/naughty/validation/permute.py#L30-L61](../src/naughty/validation/permute.py#L30-L61)

## How the layers are used together

The documented workflow gates deployment in order: inspect diagnostics, then run Layer-1 instant checks (`res.validate(n_trials=...)`, `grid.dsr()`, `grid.pbo()`, `grid.plateau()`), then the more expensive Layer-2 re-simulations (`nt.mcpt(...)`, `nt.walk_forward(...)`, `nt.stress_test(...)`) before paper/live [.agents/skills/naughty/SKILL.md#L21-L22](../.agents/skills/naughty/SKILL.md#L21-L22). The full signature catalogue for both layers is tabulated in the agent runbook [.agents/skills/naughty/SKILL.md#L75](../.agents/skills/naughty/SKILL.md#L75)

Guard-rail behavior is uniform across both layers: argument validation raises `InvalidExprError` (e.g. `_validate_int`, `_validate_finite_float`, `_validate_open_unit_float`, `_resolve_rng`) [src/naughty/validation/stats.py#L32-L74](../src/naughty/validation/stats.py#L32-L74) and Layer-2 adds domain checks such as minimum in-sample/out-of-sample bar counts for an MCPT OOS split [src/naughty/validation/runner.py#L626-L656](../src/naughty/validation/runner.py#L626-L656) and sufficient bars for the requested walk-forward geometry [src/naughty/validation/runner.py#L873-L882](../src/naughty/validation/runner.py#L873-L882)

Metric direction is centralized: `_MINIMIZED_METRICS` (`max_drawdown`, `max_drawdown_pct`) flips `_should_maximize` / `_best_score_index` so the same ranking code serves sweeps, MCPT, walk-forward and plateau analysis [src/naughty/validation/stats.py#L23-L94](../src/naughty/validation/stats.py#L23-L94), [src/naughty/validation/runner.py#L56-L67](../src/naughty/validation/runner.py#L56-L67)

Sources: [.agents/skills/naughty/SKILL.md#L21-L22](../.agents/skills/naughty/SKILL.md#L21-L22), [.agents/skills/naughty/SKILL.md#L75](../.agents/skills/naughty/SKILL.md#L75), [src/naughty/validation/stats.py#L23-L94](../src/naughty/validation/stats.py#L23-L94), [src/naughty/validation/runner.py#L56-L67](../src/naughty/validation/runner.py#L56-L67), [src/naughty/validation/runner.py#L626-L656](../src/naughty/validation/runner.py#L626-L656), [src/naughty/validation/runner.py#L873-L882](../src/naughty/validation/runner.py#L873-L882)

## Child pages

- [Layer-1 Statistical Tests](./7.1-layer-1-statistical-tests.md) — PSR/MinTRL, DSR and effective trials, block bootstrap with Carver left-tail checks, trade Monte Carlo and risk of ruin, LOBO stability, CSCV/PBO, parameter plateau.
- [Layer-2 Engine Validators](./7.2-layer-2-engine-validators.md) — `permute_bars` permutation schemes plus the `mcpt` / `walk_forward` / `stress_test` re-run harness in `validation/runner.py`.

Sources: [src/naughty/validation/__init__.py#L1-L65](../src/naughty/validation/__init__.py#L1-L65)
