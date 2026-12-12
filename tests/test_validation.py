"""Tests for naughty.validation (PSR, DSR, Bootstrap, Trade MC, Stability, PBO, MCPT, WFA)."""

import dataclasses
import json
import math
import subprocess
import sys
from typing import Annotated, Any, cast
lazy from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

import naughty as nt
import naughty.validation.runner as val_runner
from conftest import HOUR_NS, T0_NS
from naughty.expr import InvalidExprError
from naughty.runner.data import BarArraySeries, _prepare_execution_dataset
from naughty.runner.results import BacktestResult, SweepResult
from naughty.runner.session import _ReusableBacktestSession
from naughty.validation.permute import _DatasetPermuter, _permute_prepared_dataset
from naughty.validation.runner import (
    MCPTResult,
    StressResult,
    WalkForwardResult,
    _compute_stress_breakeven,
    _compute_wfe,
    _extract_score,
    _finite_perm_mean_std,
    _scale_fees,
)

_STRESS_FLOAT_COLS = (
    "multiplier",
    "maker_bps",
    "taker_bps",
    "score",
    "total_return",
    "sharpe",
    "max_drawdown",
)


def _to_series(frame: pl.DataFrame) -> BarArraySeries:
    return BarArraySeries(
        frame["ts_event"].to_numpy(),
        frame["open"].to_numpy(),
        frame["high"].to_numpy(),
        frame["low"].to_numpy(),
        frame["close"].to_numpy(),
        frame["volume"].to_numpy(),
    )


def _make_ohlcv_df(n: int = 360, *, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rets = (
        0.0004
        + 0.003 * np.sin(np.arange(n, dtype=np.float64) / 18.0)
        + 0.008 * rng.standard_normal(n)
    )
    closes = 100.0 * np.exp(np.cumsum(rets))
    gaps = 0.001 * rng.standard_normal(n)
    opens = np.concatenate(([100.0], closes[:-1] * np.exp(gaps[1:])))
    shi, slo = np.abs(0.004 * rng.standard_normal((2, n))) + 0.0005
    return pl.DataFrame(
        {
            "ts_event": T0_NS + np.arange(n, dtype=np.int64) * HOUR_NS,
            "open": opens,
            "high": np.maximum(opens, closes) * (1.0 + shi),
            "low": np.minimum(opens, closes) * np.maximum(1.0 - slo, 0.5),
            "close": closes,
            "volume": 1_000.0 + 500.0 * np.abs(rng.standard_normal(n)),
        }
    )


def _make_correlated_pair(n: int = 240, *, seed: int = 11) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    common = 0.008 * rng.standard_normal(n)
    ts = T0_NS + np.arange(n, dtype=np.int64) * HOUR_NS
    vol = np.full(n, 500.0, dtype=np.float64)
    out: dict[str, pl.DataFrame] = {}
    for sym, drift, beta in (("BTC", 0.0003, 1.0), ("ETH", 0.0002, 1.1)):
        c = 100.0 * np.exp(np.cumsum(drift + beta * common + 0.003 * rng.standard_normal(n)))
        o = np.concatenate(([100.0], c[:-1]))
        out[sym] = pl.DataFrame(
            {
                "ts_event": ts,
                "open": o,
                "high": np.maximum(o, c) * 1.003,
                "low": np.minimum(o, c) * 0.997,
                "close": c,
                "volume": vol,
            }
        )
    return out


@nt.strategy
def _ema_cross(
    fast: Annotated[int, nt.Choice(5, 10)] = 5,
    slow: Annotated[int, nt.Choice(20, 35)] = 20,
) -> nt.Strategy:
    f, s = nt.close.ema(fast), nt.close.ema(slow)
    return (
        nt.Strategy("ema_cross")
        .long(enter=f.crosses_above(s), exit=f.crosses_below(s))
        .size(pct_equity=0.5)
    )


_EMA = _ema_cross(fast=5, slow=20)


def _dt_at(df: pl.DataFrame, idx: int) -> Any:
    return pl.Series([int(df["ts_event"][idx])]).cast(pl.Datetime("ns", "UTC"))[0]


def _prep_ds(
    frame: pl.DataFrame,
    *,
    venue: str | None = None,
    fees: nt.Fees | None = None,
) -> Any:
    return _prepare_execution_dataset(
        frame,
        adapters=(),
        plan=_EMA.inspect(timeframe="1h", symbol="BTC"),
        timeframe="1h",
        required_timeframes=("1h",),
        referenced_symbols=frozenset({"BTC"}),
        base_reference_symbols=frozenset(),
        symbol="BTC",
        symbols=None,
        instruments=None,
        start=None,
        end=None,
        duration=None,
        venue=venue,
        fees=fees,
        bar_timestamps="close",
    )


def _mcpt(strat: Any, data: Any, **kw: Any) -> MCPTResult:
    opts: dict[str, Any] = {"timeframe": "1h", "symbol": "BTC", "max_workers": 1, **kw}
    return nt.mcpt(strat, data=data, **opts)


def _wf(strat: Any, data: Any, **kw: Any) -> WalkForwardResult:
    opts: dict[str, Any] = {"timeframe": "1h", "symbol": "BTC", "max_workers": 1, **kw}
    return nt.walk_forward(strat, data=data, **opts)


def _stress(data: pl.DataFrame, **kw: Any) -> StressResult:
    opts: dict[str, Any] = {
        "timeframe": "1h",
        "symbol": "BTC",
        "fees": nt.Fees(maker=0.0002, taker=0.0005),
        **kw,
    }
    return nt.stress_test(_EMA, data=data, **opts)


def _assert_json_dict(obj: Any) -> dict[str, Any]:
    payload = obj.to_dict()
    assert isinstance(payload, dict)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    return payload


@pytest.fixture(scope="module")
def df_260() -> pl.DataFrame:
    return _make_ohlcv_df(260, seed=43)


@pytest.fixture(scope="module")
def df_30() -> pl.DataFrame:
    return _make_ohlcv_df(30, seed=41)


# ---------------------------------------------------------------------------
# Layer 1: Pure statistical validation math
# ---------------------------------------------------------------------------


def test_psr_exact_normal_and_non_normal_penalty() -> None:
    rng = np.random.default_rng(101)
    r = 0.0015 + 0.01 * rng.standard_normal(500)
    res = nt.validation.probabilistic_sharpe_ratio(r, periods_per_year=252.0, benchmark_sharpe=0.0)
    assert 0.5 < res.psr <= 1.0
    assert res.z_score > 0.0
    assert math.isfinite(res.min_trl_bars)
    assert res.min_trl_years == pytest.approx(res.min_trl_bars / 252.0)
    assert "Probabilistic Sharpe Ratio" in res.summary()

    # Exact parity when benchmark equals observed Sharpe -> PSR == 0.5 and MinTRL == inf.
    at_bench = nt.validation.probabilistic_sharpe_ratio(
        r, periods_per_year=252.0, benchmark_sharpe=res.sharpe
    )
    assert at_bench.psr == pytest.approx(0.5, abs=1e-12)
    assert math.isinf(at_bench.min_trl_bars)
    assert at_bench.to_dict()["min_trl_bars"] is None

    # Left-tail crash with preserved mean -> negative skew & high kurtosis penalizes PSR.
    r_crash = r.copy()
    r_crash[50] = -0.18
    r_crash += float(np.mean(r)) - float(np.mean(r_crash))
    res_crash = nt.validation.probabilistic_sharpe_ratio(r_crash, periods_per_year=252.0)
    assert res_crash.skewness < -2.0
    assert res_crash.excess_kurtosis > 10.0
    assert res_crash.psr < res.psr

    # Exact ddof=0 moments on symmetric two-point distribution & low-confidence MinTRL == 1.
    psr_2pt = nt.validation.probabilistic_sharpe_ratio(
        np.array([0.01, -0.01, 0.01, -0.01]), periods_per_year=252.0
    )
    assert (psr_2pt.skewness, psr_2pt.kurtosis, psr_2pt.excess_kurtosis) == pytest.approx(
        (0.0, 1.0, -2.0), abs=1e-12
    )
    pos = np.array([0.01, 0.02, 0.015, 0.018, 0.012, 0.016])
    for conf in (0.25, 0.5):
        assert nt.validation.probabilistic_sharpe_ratio(
            pos, periods_per_year=252.0, confidence=conf
        ).min_trl_bars == pytest.approx(1.0)


def test_dsr_monotonic_in_trials_and_effective_trials() -> None:
    rng = np.random.default_rng(202)
    r = 0.001 + 0.01 * rng.standard_normal(400)

    psr0 = nt.validation.probabilistic_sharpe_ratio(r, periods_per_year=252.0)
    dsr1 = nt.validation.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=1)
    dsr10 = nt.validation.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=10)
    dsr200 = nt.validation.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=200)

    assert dsr1.dsr == pytest.approx(psr0.psr, abs=1e-12)
    assert dsr1.expected_max_sharpe == 0.0
    assert 0.0 < dsr10.expected_max_sharpe < dsr200.expected_max_sharpe
    assert dsr1.dsr > dsr10.dsr > dsr200.dsr
    assert "Deflated Sharpe Ratio" in dsr200.summary()

    for eff_n in (1.01, 1.05, 1.15, 1.25):
        dsr_small = nt.validation.deflated_sharpe_ratio(
            r, periods_per_year=252.0, n_trials=4, n_effective_trials=eff_n
        )
        assert dsr_small.expected_max_sharpe > 0.0
        assert dsr_small.dsr < psr0.psr
        assert dsr_small.excess_kurtosis == pytest.approx(dsr_small.kurtosis - 3.0)

    # Exact normal order-statistic moments: E[max(Z1, Z2)] = 1/sqrt(pi), N=3 -> 1.5/sqrt(pi)
    dsr_n2 = nt.validation.deflated_sharpe_ratio(
        r, periods_per_year=252.0, n_trials=2, sr_variance=1.0
    )
    dsr_n3 = nt.validation.deflated_sharpe_ratio(
        r, periods_per_year=252.0, n_trials=3, sr_variance=1.0
    )
    assert dsr_n2.expected_max_sharpe == pytest.approx(1.0 / math.sqrt(math.pi), abs=1e-13)
    assert dsr_n3.expected_max_sharpe == pytest.approx(1.5 / math.sqrt(math.pi), abs=1e-13)

    # Effective trials: clones -> 1.0, anti-correlated -> 2.0, independent -> ~N, dup-invariant.
    assert nt.validation.estimate_effective_trials(np.column_stack([r, r, r, r])) == pytest.approx(
        1.0, abs=1e-6
    )
    assert nt.validation.estimate_effective_trials(np.column_stack([r, -r])) == pytest.approx(
        2.0, abs=1e-6
    )
    ind6 = rng.standard_normal((2000, 6))
    eff6 = nt.validation.estimate_effective_trials(ind6)
    assert 5.5 < eff6 <= 6.0
    ind6_dup = np.hstack([ind6, np.repeat(ind6[:, [-1]], 50, axis=1)])
    assert nt.validation.estimate_effective_trials(ind6_dup) == pytest.approx(eff6, abs=1e-12)


def test_block_bootstrap_stationary_and_circular_and_left_tail() -> None:
    rng = np.random.default_rng(303)
    good = 0.0015 + 0.008 * rng.standard_normal(400)
    kw: dict[str, Any] = {"periods_per_year": 252.0, "n_boot": 300, "method": "stationary"}
    b_stat_1 = nt.validation.block_bootstrap(good, seed=7, **kw)
    b_stat_2 = nt.validation.block_bootstrap(good, seed=np.random.default_rng(7), **kw)
    assert b_stat_1 == b_stat_2
    assert b_stat_1.sharpe_ci[0] <= b_stat_1.sharpe_median <= b_stat_1.sharpe_ci[1]
    assert b_stat_1.max_drawdown_ci[0] <= b_stat_1.max_drawdown_q90 <= b_stat_1.max_drawdown_q95
    assert b_stat_1.left_tail_ok is True
    assert "Block Bootstrap" in b_stat_1.summary()

    b_circ = nt.validation.block_bootstrap(
        good, periods_per_year=252.0, n_boot=300, method="circular", seed=7
    )
    assert b_circ.method == "circular"
    assert b_circ.sharpe_ci[0] <= b_circ.sharpe_median <= b_circ.sharpe_ci[1]

    # Left-skewed steamroller series -> left_tail_ok False.
    steamroller = np.full(200, 0.002, dtype=np.float64)
    steamroller[3::8] = -0.045
    b_bad = nt.validation.block_bootstrap(steamroller, periods_per_year=252.0, n_boot=250, seed=9)
    assert b_bad.return_skew < -1.5
    assert b_bad.lower_tail_ratio > 1.5
    assert b_bad.boot_gm_q10_bps < 0.0
    assert b_bad.left_tail_ok is False

    # Small sample block_len clamp & high-frequency finite CAGR clipping.
    for small_n in (1, 2, 3):
        b_small = nt.validation.block_bootstrap(
            np.full(small_n, 0.01), periods_per_year=252.0, n_boot=20, seed=1
        )
        assert b_small.block_len == small_n
    short_hf = np.full(10, 0.02) + 0.005 * rng.standard_normal(10)
    b_hf = nt.validation.block_bootstrap(short_hf, periods_per_year=525_960.0, n_boot=100, seed=3)
    assert all(math.isfinite(x) for x in (b_hf.cagr_median, *b_hf.cagr_ci))


def test_trade_mc_and_stability_report() -> None:
    pnls = [-100.0] * 19 + [5_000.0]
    sides = ["BUY"] * 10 + ["SELL"] * 10

    mc_kw: dict[str, Any] = {"initial_capital": 10_000.0, "n_sims": 400, "ruin_drawdown": 0.15}
    mc = nt.validation.trade_monte_carlo(pnls, seed=5, **mc_kw)
    assert mc == nt.validation.trade_monte_carlo(pnls, seed=np.random.default_rng(5), **mc_kw)
    assert mc.n_trades == 20
    assert mc.observed_max_drawdown == pytest.approx(1900.0 / 10_000.0, rel=1e-6)
    assert 0.0 <= mc.max_drawdown_median <= mc.max_drawdown_q95 <= mc.max_drawdown_q99
    assert 0.0 <= mc.risk_of_ruin <= 1.0
    assert "Trade-Order Monte Carlo" in mc.summary()

    rets = np.full(120, 0.001, dtype=np.float64)
    rets[:20] = 0.02
    stab = nt.validation.stability_report(
        rets, periods_per_year=252.0, trade_pnls=pnls, trade_sides=sides, n_blocks=6, top_pct=0.05
    )
    assert (stab.n_blocks, stab.positive_blocks, stab.long_trades, stab.short_trades) == (
        6,
        6,
        10,
        10,
    )
    assert stab.lobo_mean_return < float(np.mean(stab.block_returns))
    assert stab.total_trade_pnl == pytest.approx(3_100.0)
    assert stab.pnl_without_top_1 == pytest.approx(-1_900.0)
    assert stab.outlier_dependent is True
    assert stab.short_win_rate == pytest.approx(0.1)
    assert "Stability & Outlier Report" in stab.summary()

    # Overflowing best block (inf) must not produce NaN via inf - inf in LOBO mean.
    inf_rets = np.concatenate((np.full(40, 25.0), np.full(80, 0.01)))
    assert math.isfinite(
        nt.validation.stability_report(
            inf_rets, periods_per_year=252.0, n_blocks=3
        ).lobo_mean_return
    )


def test_rademacher_complexity_hand_example_invariance_and_bounds() -> None:
    # 1. Lecture Slide 36 & 44 four-date hand example: exact R = 0.375, Massart = 0.5*sqrt(2*log 3).
    hand_x = np.array(
        [[1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    rad_hand = nt.validation.rademacher_complexity(
        hand_x,
        periods_per_year=252.0,
        metric="mean_return",
        n_draws=20_000,
        block_lengths=(1, 2),
        seed=0,
    )
    assert rad_hand.units == "return_per_bar"
    assert rad_hand.rademacher == pytest.approx(0.375, abs=0.01)
    assert rad_hand.haircut == pytest.approx(2.0 * rad_hand.rademacher, abs=1e-12)
    assert rad_hand.massart_bound == pytest.approx(0.5 * math.sqrt(2.0 * math.log(3.0)), rel=1e-12)
    assert rad_hand.best_observed == pytest.approx(0.0, abs=1e-12)
    assert rad_hand.rademacher_positive is False
    assert "Rademacher Complexity" in rad_hand.summary()

    # Duplicating every column 50x leaves Rademacher identical while Massart grows with log(N).
    hand_dup = np.tile(hand_x, (1, 50))
    rad_dup = nt.validation.rademacher_complexity(
        hand_dup,
        periods_per_year=252.0,
        metric="mean_return",
        n_draws=20_000,
        block_lengths=(1, 2),
        seed=0,
    )
    assert rad_dup.rademacher == pytest.approx(rad_hand.rademacher, abs=1e-12)
    assert rad_dup.massart_bound > rad_hand.massart_bound

    # 2. Single strategy & collinear clones yield exact R == 0.0 and SE == 0.0 on even draws.
    rng = np.random.default_rng(707)
    single_col = 0.01 * rng.standard_normal((120, 1))
    rad_1 = nt.validation.rademacher_complexity(single_col, periods_per_year=252.0, n_draws=200)
    rad_clones = nt.validation.rademacher_complexity(
        np.repeat(single_col, 8, axis=1), periods_per_year=252.0, n_draws=200
    )
    assert (rad_1.rademacher, rad_1.mc_std_error, rad_1.massart_bound) == (0.0, 0.0, 0.0)
    assert (rad_clones.rademacher, rad_clones.mc_std_error) == (0.0, 0.0)

    # Odd draw counts (1 and 7) execute cleanly.
    assert math.isfinite(
        nt.validation.rademacher_complexity(hand_x, periods_per_year=252.0, n_draws=1).rademacher
    )
    assert (
        nt.validation.rademacher_complexity(hand_x, periods_per_year=252.0, n_draws=7).mc_std_error
        >= 0.0
    )

    # 3. Leverage / volatility invariance in default "sharpe" mode vs sensitivity in "mean_return".
    base_mat = 0.005 * rng.standard_normal((400, 5))
    base_mat[:, 0] += 0.0025  # genuine high-Sharpe winner
    lev_mat = base_mat.copy()
    lev_mat[:, -1] *= 15.0  # 15x levered noisy loser
    rad_sr_base = nt.validation.rademacher_complexity(base_mat, periods_per_year=252.0, seed=11)
    rad_sr_lev = nt.validation.rademacher_complexity(lev_mat, periods_per_year=252.0, seed=11)
    rad_ret_base = nt.validation.rademacher_complexity(
        base_mat, periods_per_year=252.0, metric="mean_return", seed=11
    )
    rad_ret_lev = nt.validation.rademacher_complexity(
        lev_mat, periods_per_year=252.0, metric="mean_return", seed=11
    )
    assert rad_sr_lev.rademacher == pytest.approx(rad_sr_base.rademacher, rel=1e-12)
    assert rad_sr_lev.best_adjusted == pytest.approx(rad_sr_base.best_adjusted, rel=1e-12)
    assert rad_sr_lev.rademacher_positive is True
    assert rad_ret_lev.rademacher > 3.0 * rad_ret_base.rademacher

    # 4. Slide 47 & 82 bounded-theorem estimation term: 3 * kappa * sqrt(2 * log(2/delta) / T).
    small_ic = np.clip(0.004 + 0.005 * rng.standard_normal((2500, 4)), -0.019, 0.019)
    rad_ok = nt.validation.rademacher_complexity(
        small_ic,
        periods_per_year=251.0,
        metric="mean_return",
        n_draws=1_000,
        delta=0.01,
        kappa=0.02,
        seed=3,
    )
    expected_est = 3.0 * 0.02 * math.sqrt(2.0 * math.log(2.0 / 0.01) / 2500.0)
    assert rad_ok.kappa_satisfied is True
    assert rad_ok.estimation_haircut == pytest.approx(expected_est, rel=1e-12)
    assert rad_ok.best_lower_bound == pytest.approx(rad_ok.best_adjusted - expected_est, rel=1e-12)
    assert "(ok)" in rad_ok.summary()

    rad_viol = nt.validation.rademacher_complexity(
        small_ic,
        periods_per_year=251.0,
        metric="mean_return",
        n_draws=500,
        delta=0.01,
        kappa=0.001,
        seed=3,
    )
    assert rad_viol.kappa_satisfied is False
    assert "(VIOLATED)" in rad_viol.summary()


def test_dsr_equicorrelated_calibration_and_duplicate_loser_invariance() -> None:
    # Slide 55 equicorrelated Gaussian null: N=500, a=0.8 (corr c=0.64), T=2500, ppy=251.
    rng = np.random.default_rng(42)
    t_len, n_vars, ppy, a = 2500, 500, 251.0, 0.8
    c = a * a
    mat = a * rng.standard_normal((t_len, 1)) + math.sqrt(1.0 - c) * rng.standard_normal(
        (t_len, n_vars)
    )
    stds = np.std(mat, axis=0, ddof=1)
    trial_srs = (np.mean(mat, axis=0) / stds) * math.sqrt(ppy)
    best_i = int(np.argmax(trial_srs))

    dsr_mat = nt.validation.deflated_sharpe_ratio(
        mat[:, best_i],
        periods_per_year=ppy,
        n_trials=n_vars,
        trial_sharpes=trial_srs,
        return_matrix=mat,
        seed=0,
    )
    # Slide 55 formula: sqrt((1 - 0.64) / 2500) * 3.037 * sqrt(251) = 0.577.
    assert dsr_mat.expected_max_sharpe == pytest.approx(0.577, abs=0.06)

    # Duplicate-loser invariance on correlated strategy returns.
    mat_sub = mat[:, :18]
    srs_sub = trial_srs[:18]
    best_sub = int(np.argmax(srs_sub))
    worst_sub = int(np.argmin(srs_sub))
    worst_col = mat_sub[:, [worst_sub]]
    worst_sr = float(srs_sub[worst_sub])

    dsr_base = nt.validation.deflated_sharpe_ratio(
        mat_sub[:, best_sub],
        periods_per_year=ppy,
        n_trials=18,
        trial_sharpes=srs_sub,
        return_matrix=mat_sub,
        seed=0,
    )
    for extra in (10, 100):
        mat_aug = np.hstack([mat_sub, np.repeat(worst_col, extra, axis=1)])
        srs_aug = np.concatenate([srs_sub, np.full(extra, worst_sr)])
        dsr_aug = nt.validation.deflated_sharpe_ratio(
            mat_sub[:, best_sub],
            periods_per_year=ppy,
            n_trials=18 + extra,
            trial_sharpes=srs_aug,
            return_matrix=mat_aug,
            seed=0,
        )
        assert dsr_aug.n_effective_trials == pytest.approx(dsr_base.n_effective_trials, abs=1e-12)
        assert dsr_aug.expected_max_sharpe == pytest.approx(dsr_base.expected_max_sharpe, abs=1e-12)
        assert dsr_aug.dsr == pytest.approx(dsr_base.dsr, abs=1e-12)


def test_cscv_pbo_distinguishes_real_alpha_from_overfit() -> None:
    rng = np.random.default_rng(404)
    t_len = 320

    # Dominant alpha variant 0 consistently beats noise in every partition -> PBO near 0.
    mat_alpha = 0.01 * rng.standard_normal((t_len, 12))
    mat_alpha[:, 0] = 0.006 + 0.005 * rng.standard_normal(t_len)
    pbo_alpha = nt.validation.cscv_pbo(mat_alpha, periods_per_year=252.0, n_partitions=8, seed=1)
    assert pbo_alpha.pbo < 0.05
    assert pbo_alpha.prob_oos_loss < 0.05
    assert pbo_alpha.n_combinations == math.comb(8, 4)
    assert "CSCV / PBO" in pbo_alpha.summary()

    # Centered zero-edge noise variants -> PBO near 1.0.
    mat_overfit = 0.01 * rng.standard_normal((t_len, 20))
    mat_overfit -= np.mean(mat_overfit, axis=0, keepdims=True)
    pbo_overfit = nt.validation.cscv_pbo(
        mat_overfit, periods_per_year=252.0, n_partitions=8, seed=2
    )
    assert pbo_overfit.pbo > 0.75
    assert pbo_overfit.prob_oos_loss > 0.75

    # Total-return metric path with Generator seed + non-divisible tail + exact C(16, 8).
    pbo_ret = nt.validation.cscv_pbo(
        mat_alpha,
        periods_per_year=252.0,
        n_partitions=8,
        metric="total_return",
        seed=np.random.default_rng(1),
    )
    assert pbo_ret.pbo < 0.05

    mat_tail = np.zeros((47, 2), dtype=np.float64)
    mat_tail[32:, 0] = 0.05
    pbo_tail = nt.validation.cscv_pbo(
        mat_tail,
        periods_per_year=252.0,
        n_partitions=16,
        metric="total_return",
        max_combinations=200,
    )
    assert pbo_tail.mean_is_score > 0.0
    assert pbo_tail.mean_oos_score > 0.0
    assert nt.validation.cscv_pbo(
        0.01 * rng.standard_normal((64, 3)), periods_per_year=252.0
    ).n_combinations == math.comb(16, 8)


@pytest.mark.parametrize(
    ("mat", "n_parts", "check_zero_scores"),
    [
        (np.full((64, 4), 0.003), 8, True),
        (np.zeros((40, 3)), 4, False),
    ],
)
def test_cscv_pbo_degenerate_matrices(
    mat: np.ndarray, n_parts: int, check_zero_scores: bool
) -> None:
    pbo = nt.validation.cscv_pbo(mat, periods_per_year=252.0, n_partitions=n_parts, seed=1)
    assert pbo.pbo == pytest.approx(0.5, abs=1e-12)
    if check_zero_scores:
        assert pbo.mean_is_score == pytest.approx(0.0, abs=1e-12)
        assert pbo.mean_oos_score == pytest.approx(0.0, abs=1e-12)


_GRID_3X3 = [{"a": a, "b": b} for a in (1, 2, 3) for b in (10, 20, 30)]
_GRID_1D = [{"a": 1}, {"a": 2}, {"a": 3}]


@pytest.mark.parametrize(
    ("grid", "scores", "kw", "best", "neighbors", "is_spike"),
    [
        (
            _GRID_3X3,
            [3.0 if (p["a"] == 2 and p["b"] == 20) else -0.2 for p in _GRID_3X3],
            {"metric": "sharpe"},
            {"a": 2, "b": 20},
            4,
            True,
        ),
        (
            _GRID_3X3,
            [2.0 if (p["a"] == 2 and p["b"] == 20) else 1.8 for p in _GRID_3X3],
            {"metric": "sharpe"},
            {"a": 2, "b": 20},
            4,
            False,
        ),
        (_GRID_1D, [0.30, 0.02, 0.30], {"metric": "max_drawdown_pct"}, {"a": 2}, 2, True),
        (
            [{"x": False}, {"x": True}, {"x": 0}, {"x": 1}],
            [1.0, 2.0, 1.9, 1.8],
            {"metric": "sharpe"},
            {"x": True},
            2,
            False,
        ),
        (_GRID_1D, [-0.2, -3.0, -0.2], {"metric": "loss", "maximize": False}, {"a": 2}, 2, True),
        (_GRID_1D, [-2.8, -3.0, -2.7], {"metric": "loss", "maximize": False}, {"a": 2}, 2, False),
    ],
)
def test_parameter_plateau_detects_spike_vs_smooth(
    grid: list[dict[str, Any]],
    scores: list[float],
    kw: dict[str, Any],
    best: dict[str, Any],
    neighbors: int,
    is_spike: bool,
) -> None:
    res = nt.validation.parameter_plateau(grid, scores, **kw)
    assert res.best_params == best
    assert res.neighbor_count == neighbors
    assert res.is_spike is is_spike
    assert "Parameter Plateau" in res.summary()
    if best == {"a": 2, "b": 20}:
        assert res.retention_ratio < 0.0 if is_spike else res.retention_ratio == pytest.approx(0.9)


@pytest.mark.parametrize(
    "fn",
    [
        lambda: nt.validation.probabilistic_sharpe_ratio([0.01, 0.02], periods_per_year=-1.0),
        lambda: nt.validation.cscv_pbo(np.zeros((20, 1)), periods_per_year=252.0),
        lambda: nt.validation.cscv_pbo(np.zeros((20, 4)), periods_per_year=252.0, n_partitions=5),
        lambda: nt.permute_bars(cast("Any", "not_valid")),
        lambda: nt.validation.deflated_sharpe_ratio(
            [0.01, -0.01, 0.02], periods_per_year=252.0, n_effective_trials=cast("Any", True)
        ),
        lambda: nt.validation.deflated_sharpe_ratio(
            [0.01, -0.01, 0.02], periods_per_year=252.0, n_effective_trials=cast("Any", "bad")
        ),
        lambda: nt.validation.parameter_plateau([{"x": [1, 2]}, {"x": [3, 4]}], [1.0, 2.0]),
        lambda: nt.validation.rademacher_complexity(np.zeros(10), periods_per_year=252.0),
        lambda: nt.validation.rademacher_complexity(np.zeros((1, 3)), periods_per_year=252.0),
        lambda: nt.validation.rademacher_complexity(
            np.zeros((6, 3)), periods_per_year=252.0, block_len=4
        ),
        lambda: nt.validation.rademacher_complexity(
            np.zeros((20, 3)), periods_per_year=252.0, metric=cast("Any", "bad")
        ),
        lambda: nt.validation.rademacher_complexity(
            np.zeros((20, 3)), periods_per_year=252.0, kappa=-0.1
        ),
        lambda: nt.validation.deflated_sharpe_ratio(
            [0.01, -0.01, 0.02], periods_per_year=252.0, return_matrix=np.zeros(3)
        ),
    ],
)
def test_validation_error_guards(fn: Callable[[], object]) -> None:
    with pytest.raises(InvalidExprError):
        fn()


def test_block_bootstrap_kelly_bounds() -> None:
    rets = [0.01, -0.005, 0.008, 0.002] * 10
    for bad_kf in (0.0, -0.5, 0.049, 2.01, float("nan"), float("inf"), cast("Any", True)):
        with pytest.raises(InvalidExprError):
            nt.validation.block_bootstrap(
                rets, periods_per_year=252.0, n_boot=10, kelly_frac=bad_kf
            )
    for kf in (0.05, 2.0):
        assert nt.validation.block_bootstrap(
            rets, periods_per_year=252.0, n_boot=10, kelly_frac=kf
        ).kelly_frac == pytest.approx(kf)


# ---------------------------------------------------------------------------
# OHLCV Bar Permutation Engine (Timothy Masters)
# ---------------------------------------------------------------------------


def test_permute_bars_preserves_invariants_and_prefix() -> None:
    df = _make_ohlcv_df(300, seed=55)
    p1 = nt.permute_bars(df, seed=123)
    assert p1.equals(nt.permute_bars(df, seed=123))
    assert not np.allclose(p1["close"].to_numpy(), df["close"].to_numpy())
    assert np.array_equal(p1["ts_event"].to_numpy(), df["ts_event"].to_numpy())
    for col in ("open", "high", "low", "close"):
        assert float(p1[col][0]) == pytest.approx(float(df[col][0]), rel=1e-12)
    assert float(p1["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)

    o, h, lo, c = (p1[k].to_numpy() for k in ("open", "high", "low", "close"))
    assert bool(np.all(lo > 0.0))
    assert bool(np.all(h >= np.maximum(o, c) - 1e-12))
    assert bool(np.all(lo <= np.minimum(o, c) + 1e-12))

    p_tail = nt.permute_bars(df, seed=123, start_index=100)
    assert np.array_equal(p_tail["close"].to_numpy()[:100], df["close"].to_numpy()[:100])
    assert not np.allclose(p_tail["close"].to_numpy()[100:], df["close"].to_numpy()[100:])
    assert float(p_tail["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), 0.0, -5.0])
def test_permute_rejects_invalid_ohlc_values(df_30: pl.DataFrame, bad_val: float) -> None:
    arr = df_30["close"].to_numpy().copy()
    arr[0] = bad_val
    with pytest.raises(InvalidExprError):
        nt.permute_bars(df_30.with_columns(pl.Series("close", arr)), seed=1)

    arr2 = df_30["low"].to_numpy().copy()
    arr2[10] = bad_val
    with pytest.raises(InvalidExprError):
        nt.permute_bars(dataclasses.replace(_to_series(df_30), low=arr2), seed=1)


def test_permute_inputs_timestamps_and_dataset_permuter(df_30: pl.DataFrame) -> None:
    null_close = df_30["close"].to_list()
    null_close[5] = None
    with pytest.raises(InvalidExprError):
        nt.permute_bars(df_30.with_columns(pl.Series("close", null_close)), seed=1)

    ts_expr = pl.from_epoch(pl.col("ts_event"), time_unit="ns")
    for conv_df in (
        df_30.with_columns(
            ts_expr.dt.replace_time_zone("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("ts_event")
        ),
        df_30.with_columns(ts_expr.alias("ts_event")),
    ):
        perm_df = nt.permute_bars(conv_df, seed=7)
        assert perm_df.height == df_30.height
        assert float(perm_df["close"][-1]) == pytest.approx(float(df_30["close"][-1]), rel=1e-9)

    with pytest.raises(InvalidExprError):
        nt.permute_bars(
            df_30.with_columns(
                pl.Series("ts_event", [f"not-a-date-{i}" for i in range(df_30.height)])
            ),
            seed=7,
        )

    s_ok = _to_series(df_30)
    with pytest.raises(InvalidExprError):
        nt.permute_bars(cast("Any", {"BTC": s_ok, "ETH": df_30}), seed=7)

    ds = _prep_ds(df_30)
    ds.bars_by_symbol_tf["REF_ONLY"] = {"4h": s_ok}
    perm_ds = _permute_prepared_dataset(ds, rng=np.random.default_rng(12))
    assert "4h" in perm_ds.bars_by_symbol_tf["REF_ONLY"]

    fast_ds = _DatasetPermuter(ds).permute(np.random.default_rng(12))
    assert np.array_equal(
        fast_ds.bars_by_symbol_tf["BTC"]["1h"].close,
        perm_ds.bars_by_symbol_tf["BTC"]["1h"].close,
    )


def test_permute_bars_multi_asset_and_staggered() -> None:
    pair = _make_correlated_pair(400, seed=101)
    btc_df, eth_df = pair["BTC"], pair["ETH"]

    # Aligned DataFrame mapping preserves cross-asset correlation.
    perm_pair = nt.permute_bars(pair, seed=99)
    orig_corr = float(
        np.corrcoef(
            np.diff(np.log(btc_df["close"].to_numpy())),
            np.diff(np.log(eth_df["close"].to_numpy())),
        )[0, 1]
    )
    perm_corr = float(
        np.corrcoef(
            np.diff(np.log(perm_pair["BTC"]["close"].to_numpy())),
            np.diff(np.log(perm_pair["ETH"]["close"].to_numpy())),
        )[0, 1]
    )
    assert orig_corr > 0.85
    assert perm_corr == pytest.approx(orig_corr, abs=0.05)

    # Staggered-start BarArraySeries mappings preserve correlation, endpoints, and OHLC brackets.
    s_btc = _to_series(btc_df)
    for offset in (1, 10, 50):
        s_eth = _to_series(eth_df.slice(offset))
        perm = nt.permute_bars({"BTC": s_btc, "ETH": s_eth}, seed=42)
        oc = float(
            np.corrcoef(np.diff(np.log(s_btc.close[offset:])), np.diff(np.log(s_eth.close)))[0, 1]
        )
        pc = float(
            np.corrcoef(
                np.diff(np.log(perm["BTC"].close[offset:])), np.diff(np.log(perm["ETH"].close))
            )[0, 1]
        )
        assert oc > 0.85
        assert pc == pytest.approx(oc, abs=0.05)
        assert float(perm["BTC"].close[-1]) == pytest.approx(float(s_btc.close[-1]), rel=1e-9)
        assert float(perm["ETH"].close[-1]) == pytest.approx(float(s_eth.close[-1]), rel=1e-9)
        eth_hi_ok = perm["ETH"].high >= np.maximum(perm["ETH"].open, perm["ETH"].close)
        assert bool(np.all(eth_hi_ok | np.isclose(perm["ETH"].high, perm["ETH"].close)))

    # RTH subset (24/7 BTC + 8h/day SPY) preserves exact contemporaneous intra-bar correlation.
    s_rth = _to_series(eth_df.filter(pl.Series((np.arange(400) % 24) < 8)))
    perm_rth = nt.permute_bars({"BTC": s_btc, "SPY": s_rth}, seed=17)
    btc_pos = np.searchsorted(s_btc.ts_event, s_rth.ts_event[1:])
    orig_intra_corr = float(
        np.corrcoef(
            np.log(s_btc.close[btc_pos] / s_btc.open[btc_pos]),
            np.log(s_rth.close[1:] / s_rth.open[1:]),
        )[0, 1]
    )
    perm_intra_corr = float(
        np.corrcoef(
            np.log(perm_rth["BTC"].close[btc_pos] / perm_rth["BTC"].open[btc_pos]),
            np.log(perm_rth["SPY"].close[1:] / perm_rth["SPY"].open[1:]),
        )[0, 1]
    )
    assert perm_intra_corr == pytest.approx(orig_intra_corr, abs=1e-12)
    assert float(perm_rth["BTC"].close[-1]) == pytest.approx(float(s_btc.close[-1]), rel=1e-9)
    assert float(perm_rth["SPY"].close[-1]) == pytest.approx(float(s_rth.close[-1]), rel=1e-9)

    # >64 symbols exercises packbits staggered presence-mask path.
    many_map = {f"SYM_{i}": _to_series(btc_df.slice(i % 5, 40)) for i in range(66)}
    perm_many = nt.permute_bars(many_map, seed=9)
    assert len(perm_many) == 66
    for sym, orig_s in many_map.items():
        assert float(perm_many[sym].close[-1]) == pytest.approx(float(orig_s.close[-1]), rel=1e-9)


# ---------------------------------------------------------------------------
# End-to-End Nautilus Integration: Result methods, MCPT, Walk-Forward, Stress
# ---------------------------------------------------------------------------


def test_result_and_sweep_validation_methods_end_to_end() -> None:
    df = _make_ohlcv_df(320, seed=13)
    fees = nt.Fees(maker=0.0002, taker=0.0004)
    res = nt.run(_EMA, data=df, timeframe="1h", symbol="BTC", fees=fees)

    # Moment parity between BacktestResult.metrics, PSRResult, and DSRResult.
    psr, dsr3 = res.psr(), res.dsr(n_trials=3)
    assert res.metrics["skewness"] == pytest.approx(psr.skewness, abs=1e-12)
    assert res.metrics["kurtosis"] == pytest.approx(psr.excess_kurtosis, abs=1e-12)
    assert dsr3.excess_kurtosis == pytest.approx(psr.excess_kurtosis, abs=1e-12)

    report = res.validate(
        n_trials=12,
        n_boot=100,
        n_sims=100,
        n_blocks=4,
        confidence=0.90,
        benchmark_sharpe=0.25,
        seed=7,
    )
    assert 0.0 <= report.psr.psr <= 1.0
    assert report.psr.confidence == pytest.approx(0.90)
    assert report.psr.benchmark_sharpe == pytest.approx(0.25)
    assert 0.0 <= report.dsr.dsr <= 1.0
    assert (report.dsr.n_trials, report.bootstrap.n_boot, report.stability.n_blocks) == (12, 100, 4)
    assert report.bootstrap.confidence == pytest.approx(0.90)
    assert "Probabilistic Sharpe Ratio" in report.summary()

    dsr_eff = res.dsr(n_trials=10, n_effective_trials=3.5)
    assert dsr_eff.n_trials == 10
    assert dsr_eff.n_effective_trials == pytest.approx(3.5)

    sw = nt.sweep(_ema_cross, data=df, timeframe="1h", symbol="BTC", fees=fees, max_workers=1)
    dsr_sw = sw.dsr()
    assert dsr_sw.n_trials == 4
    assert 1.0 <= dsr_sw.n_effective_trials <= 4.0
    assert sw.dsr(metric="sharpe", maximize=False).sharpe <= dsr_sw.sharpe + 1e-12

    pbo_sw = sw.pbo(n_partitions=8, seed=42)
    assert 0.0 <= pbo_sw.pbo <= 1.0
    assert pbo_sw.n_variants == 4
    assert sw.plateau("sharpe").neighbor_count == 2

    rad_sw = sw.rademacher(n_draws=2_000, seed=42)
    assert rad_sw.n_variants == 4
    assert rad_sw.best_observed == pytest.approx(float(sw.best("sharpe").metrics["sharpe"]))
    assert rad_sw.rademacher >= 0.0

    # Adding 25 copies of the worst variant leaves both sw.dsr() and sw.rademacher() unchanged.
    worst_variant = min(sw.results, key=lambda item: float(item.metrics["sharpe"]))
    sw_padded = SweepResult(
        template_name=sw.template_name, results=sw.results + (worst_variant,) * 25
    )
    assert sw_padded.dsr().dsr == pytest.approx(dsr_sw.dsr, abs=1e-12)
    assert sw_padded.rademacher(n_draws=2_000, seed=42).rademacher == pytest.approx(
        rad_sw.rademacher, abs=1e-12
    )


def test_return_ledger_persistence_multi_run_and_mixed_timeframe(tmp_path: Any) -> None:
    df = _make_ohlcv_df(320, seed=13)
    fees = nt.Fees(maker=0.0002, taker=0.0004)
    sw = nt.sweep(_ema_cross, data=df, timeframe="1h", symbol="BTC", fees=fees, max_workers=1)
    wf = _wf(_ema_cross, df, n_splits=2, train_ratio=0.5, fees=fees)
    bt = nt.run(_EMA, data=df, timeframe="1h", symbol="BTC", fees=fees)

    # 1. Export sweep returns to Parquet and walk-forward OOS returns to CSV, then load jointly.
    pq_path = tmp_path / "sweep_rets.parquet"
    csv_path = tmp_path / "wf_rets.csv"
    assert (
        sw.export_returns(pq_path, code_version="v-test", recorded_at_utc="2026-12-12T00:00:00Z")
        == pq_path
    )
    assert (
        wf.to_ledger(code_version="v-test", recorded_at_utc="2026-12-12T00:00:00Z").save(csv_path)
        == csv_path
    )

    loaded = nt.validation.ReturnLedger.load(pq_path, csv_path)
    direct = nt.validation.ReturnLedger.from_runs(
        sw, wf, code_version="v-test", recorded_at_utc="2026-12-12T00:00:00Z"
    )
    assert len(loaded) == 5
    assert [rec.run_order for rec in loaded] == [0, 1, 2, 3, 4]
    assert [rec.source_kind for rec in loaded] == [
        "sweep",
        "sweep",
        "sweep",
        "sweep",
        "walk_forward",
    ]
    assert loaded.candidates_polars().height == 5
    assert "Return Ledger (5 candidates)" in loaded.summary()
    _assert_json_dict(loaded)

    # Parquet + CSV round-trip preserves joint Rademacher, DSR, and PBO.
    assert loaded.rademacher(n_draws=1_000, seed=7).rademacher == pytest.approx(
        direct.rademacher(n_draws=1_000, seed=7).rademacher, rel=1e-9
    )
    assert loaded.dsr(seed=7).dsr == pytest.approx(direct.dsr(seed=7).dsr, rel=1e-9)
    assert 0.0 <= loaded.pbo(n_partitions=4, seed=7).pbo <= 1.0

    combined = direct + nt.validation.ReturnLedger.from_runs(bt)
    assert len(combined) == 6
    assert combined[-1].run_order == 5
    assert combined[-1].source_kind == "backtest"

    # 2. Mixed-timeframe causal rollup: 15m returns compound to exact 1h returns.
    rng = np.random.default_rng(808)
    n_15m = 80  # 20 hours of 15m bars
    q_ns = HOUR_NS // 4
    ts_15m = T0_NS + np.arange(1, n_15m + 1, dtype=np.int64) * q_ns
    rets_15m = 0.002 * rng.standard_normal((n_15m, 1))
    ts_1h = T0_NS + np.arange(1, 21, dtype=np.int64) * HOUR_NS
    expected_1h = np.expm1(np.sum(np.log1p(rets_15m[:, 0].reshape(20, 4)), axis=1))

    led_15m = nt.validation.ReturnLedger.from_matrix(
        rets_15m, timeframe="15m", ts_event=ts_15m, strategy_name="fine_15m"
    )
    led_1h = nt.validation.ReturnLedger.from_matrix(
        expected_1h[:, None], timeframe="1h", ts_event=ts_1h, strategy_name="coarse_1h"
    )
    mixed = led_15m + led_1h
    c_ts, c_mat, c_ppy = mixed.aligned_return_matrix()
    assert c_ts.size == 20
    assert c_ppy == pytest.approx(led_1h[0].periods_per_year)
    assert np.allclose(c_mat[:, 0], c_mat[:, 1], atol=1e-12)
    assert mixed.rademacher(n_draws=500, seed=1).rademacher == pytest.approx(0.0, abs=1e-12)

    # Incompatible crypto vs equity RTH periods_per_year raises InvalidExprError.
    led_eq = nt.validation.ReturnLedger.from_matrix(
        expected_1h[:, None],
        timeframe="1h",
        periods_per_year=252.0 * 6.5,
        ts_event=ts_1h,
        strategy_name="equity_rth",
    )
    with pytest.raises(InvalidExprError, match="Incompatible annualization"):
        (led_1h + led_eq).aligned_return_matrix()


def test_sweep_aligned_return_matrix_and_metric_guards() -> None:
    rng = np.random.default_rng(123)
    rets_full = 0.001 + 0.01 * rng.standard_normal(50)
    ts_full = np.arange(50, dtype=np.int64) * HOUR_NS
    eq_full = 100_000.0 * np.cumprod(1.0 + rets_full)
    eq_sub = 100_000.0 * np.cumprod(1.0 + rets_full[10:])

    def _mk_res(k: int, ts: np.ndarray, eq: np.ndarray, sharpe: float, dd: float) -> BacktestResult:
        return BacktestResult(
            "s",
            {"k": k},
            "1h",
            100_000.0,
            float(eq[-1]),
            {"sharpe": sharpe, "max_drawdown": dd, "max_drawdown_pct": dd},
            {},
            _equity_raw=(ts, eq, np.zeros(eq.size)),
        )

    sw = SweepResult(
        template_name="s",
        results=(
            _mk_res(1, ts_full, eq_full, 1.0, 0.10),
            _mk_res(2, ts_full[10:], eq_sub, 0.8, 0.05),
        ),
    )
    mat, _ = sw._aligned_return_matrix()
    assert mat.shape == (40, 2)
    assert np.allclose(mat[:, 0], mat[:, 1])
    assert nt.validation.estimate_effective_trials(mat) == pytest.approx(1.0, abs=1e-6)
    assert sw.best("max_drawdown_pct").params == {"k": 2}
    with pytest.raises(InvalidExprError):
        sw.plateau("not_a_metric")


def test_mcpt_fixed_insample_oos_and_multitf() -> None:
    df = _make_ohlcv_df(260, seed=21)

    # 1. Fixed strategy MCPT: deterministic across max_workers=1 vs 2 & SeedSequence.
    m1 = _mcpt(_EMA, df, n_perms=8, seed=42)
    m2 = _mcpt(_EMA, df, n_perms=8, seed=np.random.SeedSequence(42), max_workers=2)
    assert m1.mode == "fixed"
    assert m1.n_perms == 8
    assert np.allclose(m1.perm_scores, m2.perm_scores)
    assert m1.p_value == pytest.approx(m2.p_value)
    assert m1 == m2
    assert 0.0 < m1.p_value <= 1.0
    assert "MCPT (fixed" in m1.summary()
    assert m1.to_dict()["n_perms"] == 8

    # 2. Template in-sample MCPT.
    m_is = _mcpt(_ema_cross, df, n_perms=4, seed=17)
    assert m_is.mode == "in_sample"
    assert set(m_is.selected_params) == {"fast", "slow"}

    # 3. Template OOS MCPT with oos_start.
    m_oos = _mcpt(_ema_cross, df, oos_start=_dt_at(df, 160), n_perms=4, seed=19)
    assert m_oos.mode == "oos"
    assert m_oos.oos_start_ts == int(df["ts_event"][160])

    # 4. Multi-timeframe strategy re-resamples HTF bars inside MCPT.
    mtf_strat = (
        nt.Strategy("mtf_trend")
        .long(
            enter=(nt.close > nt.close.ema(8)) & (nt.close.tf("4h") > nt.close.tf("4h").ema(5)),
            exit=nt.close < nt.close.ema(8),
        )
        .size(pct_equity=0.5)
    )
    assert _mcpt(mtf_strat, df, n_perms=3, seed=23).perm_scores.size == 3

    # 5. Multi-asset portfolio strategy runs synchronized MCPT across symbols.
    pair_strat = nt.Strategy("pair_mom").weights(
        nt.when(nt.close > nt.close.ema(8), 0.4).otherwise(0.0), drift=0.05
    )
    m_pair = _mcpt(pair_strat, _make_correlated_pair(200, seed=29), symbol=None, n_perms=3, seed=31)
    assert m_pair.perm_scores.size == 3
    assert 0.0 < m_pair.p_value <= 1.0


def test_mcpt_oos_and_boundary_regressions(df_260: pl.DataFrame) -> None:
    res = nt.run(_EMA, data=df_260, timeframe="1h", symbol="BTC")
    oos_ts = int(df_260["ts_event"][120])
    assert math.isfinite(_extract_score(res, "t_stat", oos_start_ts_ns=oos_ts))
    for bad_m in ("turnover", "unknown_metric"):
        with pytest.raises(InvalidExprError):
            _extract_score(res, bad_m, oos_start_ts_ns=oos_ts)

    m_open = _mcpt(
        _ema_cross, df_260, bar_timestamps="open", oos_start=_dt_at(df_260, 100), n_perms=3, seed=5
    )
    assert m_open.oos_start_ts == int(df_260["ts_event"][100]) + HOUR_NS

    assert _mcpt(_EMA, df_260, metric="max_drawdown_pct", n_perms=3).maximize is False
    pm, ps = _finite_perm_mean_std(np.array([1.0, 2.0, float("inf"), float("nan")]))
    assert (pm, ps) == pytest.approx((1.5, math.sqrt(0.5)))


@pytest.mark.parametrize(
    ("strat", "idx", "extra"),
    [
        (_EMA, 100, {"start_index": 5}),
        (_EMA, -1, {}),
        (_ema_cross, 0, {}),
        (_EMA, 100, {"metric": "turnover"}),
    ],
)
def test_mcpt_invalid_oos_args(
    df_260: pl.DataFrame, strat: Any, idx: int, extra: dict[str, Any]
) -> None:
    with pytest.raises(InvalidExprError):
        _mcpt(strat, df_260, oos_start=_dt_at(df_260, idx), n_perms=2, **extra)


def test_mcpt_worker_nan_selection_and_nan_real_score(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_ohlcv_df(80, seed=61)
    real_extract = val_runner._extract_score

    def _fake_extract(res: Any, metric: str, **kwargs: Any) -> float:
        if res.params.get("fast") == 5:
            return float("nan")
        return 2.5 if res.params.get("fast") == 10 else real_extract(res, metric, **kwargs)

    monkeypatch.setattr(val_runner, "_extract_score", _fake_extract)
    m_res = _mcpt(_ema_cross, df, n_perms=2, seed=7)
    assert m_res.real_score == pytest.approx(2.5)
    assert np.allclose(m_res.perm_scores, 2.5)

    monkeypatch.setattr(val_runner, "_extract_score", lambda *a, **kw: float("nan"))
    m_nan = _mcpt(_EMA, df, n_perms=4, seed=7)
    assert math.isnan(m_nan.real_score)
    assert (m_nan.p_value, m_nan.z_score, m_nan.percentile) == (1.0, 0.0, 0.0)


def test_walk_forward_rolling_anchored_and_warmup() -> None:
    df = _make_ohlcv_df(400, seed=31)
    wf_roll = _wf(
        _ema_cross,
        df,
        n_splits=3,
        train_ratio=0.6,
        anchored=False,
        embargo_bars=2,
        fees=nt.Fees(maker=0.0002, taker=0.0004),
    )
    assert len(wf_roll.folds) == 3
    assert wf_roll.anchored is False
    for f in wf_roll.folds:
        assert f.train_end_ts < f.test_start_ts
    for prev_f, next_f in zip(wf_roll.folds, wf_roll.folds[1:], strict=False):
        assert prev_f.test_end_ts < next_f.test_start_ts
    assert wf_roll.oos_equity_curve().height > 0
    assert wf_roll.to_polars().height == 3
    assert "Walk-Forward Analysis" in wf_roll.summary()

    wf_anch = _wf(_ema_cross, df, n_splits=3, train_ratio=0.6, anchored=True, embargo_bars=0)
    assert wf_anch.anchored is True
    assert wf_anch.folds[0].train_start_ts == wf_anch.folds[2].train_start_ts
    assert wf_anch.folds[0].train_end_ts < wf_anch.folds[2].train_end_ts

    # Warmup bars unlock long-lookback indicators without leaking into OOS equity curve.
    slow_strat = (
        nt.Strategy("slow_sma")
        .long(enter=nt.close > nt.close.sma(50), exit=nt.close < nt.close.sma(50))
        .size(pct_equity=0.5)
    )
    df_wf = _make_ohlcv_df(240, seed=91)
    wf_cold = _wf(slow_strat, df_wf, n_splits=4, train_ratio=0.5, warmup_bars=0)
    wf_warm = _wf(slow_strat, df_wf, n_splits=4, train_ratio=0.5, warmup_bars=60)
    assert wf_warm.warmup_bars == 60
    warm_ts = wf_warm.oos_equity_curve()["ts_event"].to_numpy()
    assert bool(np.all(warm_ts[1:] > warm_ts[:-1]))
    assert warm_ts.size == wf_cold.oos_equity_curve().height
    assert int(wf_cold.to_polars()["oos_trades"].sum()) == 0
    assert int(wf_warm.to_polars()["oos_trades"].sum()) > 0

    for is_s, oos_s, smax, expected in (
        (-1.0, -2.5, True, 0.0),
        (float("inf"), 1.5, True, 0.0),
        (0.10, 0.20, False, 0.5),
        (0.10, 0.05, False, 2.0),
    ):
        assert _compute_wfe(is_s, oos_s, should_maximize=smax) == pytest.approx(expected)


def test_walk_forward_bankruptcy_clamp_and_dd_pct(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_ohlcv_df(120, seed=71)
    assert math.isfinite(
        _wf(_ema_cross, df, n_splits=2, train_ratio=0.5, metric="max_drawdown_pct").wfe
    )

    call_count = 0
    real_run = val_runner._run_prepared_items

    def _fake_run(cfg: Any, items: Any, **kwargs: Any) -> list[BacktestResult]:
        nonlocal call_count
        call_count += 1
        out = real_run(cfg, items, **kwargs)
        if call_count in (2, 4):
            ts, eq, dd = out[0]._equity_raw or (np.empty(0), np.empty(0), np.empty(0))
            if call_count == 2:
                new_eq = eq.copy()
                new_eq[-1] = -20_000.0
                return [
                    dataclasses.replace(
                        out[0], final_equity=-20_000.0, _equity_raw=(ts, new_eq, dd)
                    )
                ]
            pos_eq = np.linspace(100_000.0, 130_000.0, eq.size)
            return [
                dataclasses.replace(
                    out[0],
                    initial_capital=100_000.0,
                    final_equity=130_000.0,
                    _equity_raw=(ts, pos_eq, dd),
                )
            ]
        return out

    monkeypatch.setattr(val_runner, "_run_prepared_items", _fake_run)
    wf_bankrupt = _wf(_EMA, df, n_splits=2, train_ratio=0.5)
    assert bool(np.all(wf_bankrupt.oos_equity_curve()["equity"].to_numpy() >= 0.0))
    assert wf_bankrupt.final_equity == 0.0


def test_stress_test_multipliers_rebates_thresholds_and_schema(df_260: pl.DataFrame) -> None:
    st = _stress(df_260, multipliers=(0.0, 1.0, 2.0, 5.0), fees=nt.Fees(maker=0.0005, taker=0.0010))
    assert len(st.points) == 4
    assert st.points[0].total_return >= st.points[-1].total_return - 1e-9
    assert st.to_polars().height == 4
    assert "Cost Stress Test" in st.summary()

    rebate_fees = nt.Fees(maker=-0.0002, taker=0.0005)
    assert _scale_fees(rebate_fees, 0.0).maker == 0.0
    assert _scale_fees(rebate_fees, 2.0).maker == pytest.approx(-0.0001)

    assert [p.multiplier for p in _stress(df_260, multipliers=(2.0, 1.0, 2.0, 1.0)).points] == [
        1.0,
        2.0,
    ]

    st_dd = _stress(df_260, multipliers=(1.0, 2.0), metric="max_drawdown_pct")
    assert (st_dd.breakeven_multiplier, st_dd.survives_2x) == (None, None)

    assert _stress(df_260, multipliers=(0.5, 1.0)).survives_2x is None

    st_bracket = _stress(df_260, multipliers=(1.0, 3.0))
    assert st_bracket.survives_2x is (
        0.5 * (st_bracket.points[0].score + st_bracket.points[1].score) > 0.0
    )

    st_pf = _stress(
        df_260,
        multipliers=(0.0, 1.0, 2.0, 5.0),
        metric="profit_factor",
        fees=nt.Fees(maker=0.0005, taker=0.0010),
    )
    p2x = next(p for p in st_pf.points if p.multiplier == 2.0)
    assert st_pf.survives_2x is (p2x.score > 1.0)

    empty_df = StressResult("empty", "sharpe", (), None, None).to_polars()
    assert empty_df.height == 0
    assert empty_df.schema == {
        **dict.fromkeys(_STRESS_FLOAT_COLS, pl.Float64),
        "trade_count": pl.Int64,
    }

    # NaN score bracketing 2x must leave survives_2x=None (not False via IEEE-754 negation).
    p_ref = st.points[0]
    nan_pts = (
        dataclasses.replace(p_ref, multiplier=1.0, score=float("nan")),
        dataclasses.replace(p_ref, multiplier=3.0, score=-1.0),
    )
    assert _compute_stress_breakeven(nan_pts, "sharpe")[1] is None


# ---------------------------------------------------------------------------
# Dataclass ergonomics (repr, ==, field order, to_dict), lazy hygiene, reload
# ---------------------------------------------------------------------------


def test_validation_dataclass_eq_repr_to_dict_and_field_order() -> None:
    df = _make_ohlcv_df(200, seed=83)
    res1, res2 = (nt.run(_EMA, data=df, timeframe="1h", symbol="BTC") for _ in range(2))
    _ = res1.equity_curve()
    assert (res1 == res2) is True

    report = res1.validate(n_trials=4, n_boot=50, n_sims=50, n_blocks=4, seed=11)
    mat = 0.01 * np.random.default_rng(19).standard_normal((80, 4))
    pbo1, pbo2 = (
        nt.validation.cscv_pbo(mat, periods_per_year=252.0, n_partitions=8, seed=1)
        for _ in range(2)
    )
    pbo_diff = nt.validation.cscv_pbo(
        mat * 2.0 + 0.01, periods_per_year=252.0, n_partitions=8, seed=1
    )
    assert (pbo1 == pbo2) is True
    assert (pbo1 == pbo_diff) is False

    plat = nt.validation.parameter_plateau([{"a": 1}, {"a": 2}], [1.0, 2.0])
    plat_nan = nt.validation.parameter_plateau([{"a": 1}, {"a": 2}], [float("nan"), float("nan")])
    m1, m2 = (_mcpt(_EMA, df, n_perms=3, seed=5) for _ in range(2))
    assert (m1 == m2) is True

    wf_fields = [f.name for f in dataclasses.fields(WalkForwardResult)]
    assert wf_fields.index("warmup_bars") < wf_fields.index("_oos_eq_ts")
    wf1, wf2 = (_wf(_EMA, df, n_splits=2, train_ratio=0.5) for _ in range(2))
    assert (wf1 == wf2) is True

    st = _stress(df, multipliers=(1.0, 2.0), fees=nt.Fees())

    rad = nt.validation.rademacher_complexity(mat, periods_per_year=252.0, n_draws=500, seed=1)
    assert rad == nt.validation.rademacher_complexity(
        mat, periods_per_year=252.0, n_draws=500, seed=1
    )

    for obj in (
        report.psr,
        report.dsr,
        report.bootstrap,
        report.trade_mc,
        report.stability,
        report,
        pbo1,
        rad,
        plat,
        plat_nan,
        m1,
        wf1,
        st,
    ):
        d = _assert_json_dict(obj)
        if obj is pbo1:
            assert "logits_median" in d
        if obj is rad:
            assert "block_sensitivity" in d
            assert "observed_scores" not in d

    for obj, hidden in (
        (pbo1, ("logits=",)),
        (rad, ("observed_scores=", "adjusted_scores=")),
        (m1, ("perm_scores=", "real_result=")),
        (wf1, ("_oos_eq_ts=",)),
        (wf1.folds[0], ("train_result=", "test_result=")),
        (st.points[0], ("result=",)),
    ):
        r_txt = repr(obj)
        assert all(tok not in r_txt for tok in hidden)


@pytest.mark.parametrize(
    ("stmt", "forbidden"),
    [
        ("from naughty import permute_bars", ("nautilus_trader", "polars")),
        (
            "from naughty import MCPTResult, WalkForwardResult, StressResult",
            ("nautilus_trader", "polars", "numpy"),
        ),
        ("from naughty.validation import MCPTResult", ("nautilus_trader", "polars", "numpy")),
    ],
)
def test_lazy_import_hygiene_permute_and_runner(stmt: str, forbidden: tuple[str, ...]) -> None:
    code = (
        f"{stmt}; import sys; "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        f"assert not bad, f'Eagerly imported: {{bad}}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{stmt} failed: {proc.stderr}"


def test_reusable_session_reload_dataset_bit_identical_parity() -> None:
    rng = np.random.default_rng(99)
    base_df = _make_ohlcv_df(160, seed=99)
    n = base_df.height
    df1 = base_df.with_columns(
        pl.Series("funding", 0.0002 + 0.0003 * rng.standard_normal(n)),
        pl.Series("spread", 0.01 + 0.03 * np.abs(rng.standard_normal(n))),
    )
    df2 = nt.permute_bars(df1, seed=17, permute_aux=True)

    fees = nt.Fees(maker=0.0002, taker=0.0005, include_spread=True)
    ds1, ds2 = (_prep_ds(frame, venue="HYPERLIQUID", fees=fees) for frame in (df1, df2))
    bound = _EMA.inspect(timeframe="1h", instruments=ds1.instrument_id_strs, symbol="BTC")

    def _compile(ds: Any) -> Any:
        return _EMA.compile(instruments=ds.instrument_id_strs, timeframe="1h", _plan=bound)

    fresh_sess = _ReusableBacktestSession(dataset=ds2, capital=100_000.0, run_analysis=False)
    try:
        ref_r2 = fresh_sess.run_strategy(_compile(ds2), strategy_name=_EMA.name)
    finally:
        fresh_sess.dispose()

    sess = _ReusableBacktestSession(
        dataset=ds1, capital=100_000.0, cse_cache={}, run_analysis=False
    )
    try:
        c1 = _compile(ds1)
        _ = sess.run_strategy(c1, strategy_name=_EMA.name)

        sess.reload_dataset(ds2, keep_strategies=True, cse_cache={})
        reused_keep = sess.run_strategy(c1, strategy_name=_EMA.name)

        sess.reload_dataset(ds2, keep_strategies=False, cse_cache={})
        reused_fresh_strat = sess.run_strategy(_compile(ds2), strategy_name=_EMA.name)
    finally:
        sess.dispose()

    for reused in (reused_keep, reused_fresh_strat):
        assert reused.final_equity == ref_r2.final_equity
        assert reused.metrics == ref_r2.metrics
        assert reused == ref_r2
