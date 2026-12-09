"""Tests for naughty.validation (PSR, DSR, Bootstrap, Trade MC, Stability, PBO, MCPT, WFA)."""

import dataclasses
import json
import math
import subprocess
import sys
from typing import Annotated, Any, cast

import numpy as np
import polars as pl
import pytest

import naughty as nt
import naughty.validation.runner as val_runner
from naughty.expr import InvalidExprError
from naughty.runner.data import BarArraySeries, _prepare_execution_dataset
from naughty.runner.results import BacktestResult, SweepResult
from naughty.runner.session import _ReusableBacktestSession
from naughty.validation.permute import _DatasetPermuter, _permute_prepared_dataset
from naughty.validation.runner import (
    StressResult,
    WalkForwardResult,
    _compute_wfe,
    _extract_score,
    _finite_perm_mean_std,
    _scale_fees,
)

_HOUR_NS = 3_600 * 1_000_000_000


def _to_series(frame: pl.DataFrame) -> BarArraySeries:
    return BarArraySeries(
        ts_event=frame["ts_event"].to_numpy(),
        open=frame["open"].to_numpy(),
        high=frame["high"].to_numpy(),
        low=frame["low"].to_numpy(),
        close=frame["close"].to_numpy(),
        volume=frame["volume"].to_numpy(),
    )


def _make_ohlcv_df(
    n: int = 360,
    *,
    seed: int = 7,
    drift: float = 0.0004,
    vol: float = 0.008,
    start_ns: int = 1_704_067_200 * 1_000_000_000,  # 2024-01-01T00:00:00Z
    step_ns: int = _HOUR_NS,
    regime_wave: bool = True,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    wave = 0.003 * np.sin(t / 18.0) if regime_wave else 0.0
    rets = drift + wave + vol * rng.standard_normal(n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    gaps = 0.001 * rng.standard_normal(n)
    opens = np.empty(n, dtype=np.float64)
    opens[0] = 100.0
    opens[1:] = closes[:-1] * np.exp(gaps[1:])
    spread_hi = np.abs(0.004 * rng.standard_normal(n)) + 0.0005
    spread_lo = np.abs(0.004 * rng.standard_normal(n)) + 0.0005
    highs = np.maximum(opens, closes) * (1.0 + spread_hi)
    lows = np.minimum(opens, closes) * np.maximum(1.0 - spread_lo, 0.5)
    vols = 1_000.0 + 500.0 * np.abs(rng.standard_normal(n))
    ts = start_ns + np.arange(n, dtype=np.int64) * step_ns
    return pl.DataFrame(
        {
            "ts_event": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def _make_correlated_pair(n: int = 240, *, seed: int = 11) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    common = 0.008 * rng.standard_normal(n)
    r_a = 0.0003 + common + 0.003 * rng.standard_normal(n)
    r_b = 0.0002 + 1.1 * common + 0.003 * rng.standard_normal(n)
    ts = 1_704_067_200 * 1_000_000_000 + np.arange(n, dtype=np.int64) * _HOUR_NS
    out: dict[str, pl.DataFrame] = {}
    for sym, r in (("BTC", r_a), ("ETH", r_b)):
        c = 100.0 * np.exp(np.cumsum(r))
        o = np.concatenate(([100.0], c[:-1]))
        h = np.maximum(o, c) * 1.003
        lo = np.minimum(o, c) * 0.997
        v = np.full(n, 500.0, dtype=np.float64)
        out[sym] = pl.DataFrame(
            {"ts_event": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v}
        )
    return out


# ---------------------------------------------------------------------------
# Layer 1: Pure statistical validation math
# ---------------------------------------------------------------------------


def test_psr_exact_normal_and_non_normal_penalty() -> None:
    rng = np.random.default_rng(101)
    r = 0.0015 + 0.01 * rng.standard_normal(500)
    res = nt.probabilistic_sharpe_ratio(r, periods_per_year=252.0, benchmark_sharpe=0.0)
    assert 0.5 < res.psr <= 1.0
    assert res.z_score > 0.0
    assert math.isfinite(res.min_trl_bars)
    assert res.min_trl_years == pytest.approx(res.min_trl_bars / 252.0)
    assert "Probabilistic Sharpe Ratio" in res.summary()

    # Exact parity when benchmark equals observed Sharpe -> PSR == 0.5 and MinTRL == inf.
    at_bench = nt.probabilistic_sharpe_ratio(r, periods_per_year=252.0, benchmark_sharpe=res.sharpe)
    assert at_bench.psr == pytest.approx(0.5, abs=1e-12)
    assert math.isinf(at_bench.min_trl_bars)
    assert at_bench.to_dict()["min_trl_bars"] is None

    # Inject a left-tail crash while preserving positive mean -> negative skew & high kurtosis
    # should increase sr_std relative to normal formula.
    r_crash = r.copy()
    r_crash[50] = -0.18
    r_crash += float(np.mean(r)) - float(np.mean(r_crash))
    res_crash = nt.probabilistic_sharpe_ratio(r_crash, periods_per_year=252.0)
    assert res_crash.skewness < -2.0
    assert res_crash.excess_kurtosis > 10.0
    assert res_crash.psr < res.psr


def test_dsr_monotonic_in_trials_and_effective_trials() -> None:
    rng = np.random.default_rng(202)
    r = 0.001 + 0.01 * rng.standard_normal(400)

    psr0 = nt.probabilistic_sharpe_ratio(r, periods_per_year=252.0)
    dsr1 = nt.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=1)
    dsr10 = nt.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=10)
    dsr200 = nt.deflated_sharpe_ratio(r, periods_per_year=252.0, n_trials=200)

    assert dsr1.dsr == pytest.approx(psr0.psr, abs=1e-12)
    assert dsr1.expected_max_sharpe == 0.0
    assert 0.0 < dsr10.expected_max_sharpe < dsr200.expected_max_sharpe
    assert dsr1.dsr > dsr10.dsr > dsr200.dsr
    assert "Deflated Sharpe Ratio" in dsr200.summary()

    # Effective trials: identical clones -> 1.0, independent columns -> ~N.
    clones = np.column_stack([r, r, r, r])
    assert nt.estimate_effective_trials(clones) == pytest.approx(1.0, abs=1e-6)
    indep = rng.standard_normal((2000, 6))
    n_eff = nt.estimate_effective_trials(indep)
    assert 5.5 < n_eff <= 6.0


def test_block_bootstrap_stationary_and_circular_and_left_tail() -> None:
    rng = np.random.default_rng(303)
    good = 0.0015 + 0.008 * rng.standard_normal(400)

    b_stat_1 = nt.block_bootstrap(
        good, periods_per_year=252.0, n_boot=300, method="stationary", seed=7
    )
    b_stat_2 = nt.block_bootstrap(
        good,
        periods_per_year=252.0,
        n_boot=300,
        method="stationary",
        seed=np.random.default_rng(7),
    )
    assert b_stat_1 == b_stat_2
    assert b_stat_1.sharpe_ci[0] <= b_stat_1.sharpe_median <= b_stat_1.sharpe_ci[1]
    assert b_stat_1.max_drawdown_ci[0] <= b_stat_1.max_drawdown_q90 <= b_stat_1.max_drawdown_q95
    assert b_stat_1.left_tail_ok is True
    assert "Block Bootstrap" in b_stat_1.summary()

    b_circ = nt.block_bootstrap(good, periods_per_year=252.0, n_boot=300, method="circular", seed=7)
    assert b_circ.method == "circular"
    assert b_circ.sharpe_ci[0] <= b_circ.sharpe_median <= b_circ.sharpe_ci[1]

    # Left-skewed "picking up pennies in front of a steamroller" series -> left_tail_ok False.
    steamroller = np.full(200, 0.002, dtype=np.float64)
    steamroller[3::8] = -0.045
    b_bad = nt.block_bootstrap(steamroller, periods_per_year=252.0, n_boot=250, seed=9)
    assert b_bad.return_skew < -1.5
    assert b_bad.lower_tail_ratio > 1.5
    assert b_bad.boot_gm_q10_bps < 0.0
    assert b_bad.left_tail_ok is False


def test_trade_mc_and_stability_report() -> None:
    # 19 small losses + 1 huge outlier winner -> outlier_dependent=True.
    pnls = [-100.0] * 19 + [5_000.0]
    sides = ["BUY"] * 10 + ["SELL"] * 10

    mc = nt.trade_monte_carlo(
        pnls, initial_capital=10_000.0, n_sims=400, ruin_drawdown=0.15, seed=5
    )
    mc_gen = nt.trade_monte_carlo(
        pnls,
        initial_capital=10_000.0,
        n_sims=400,
        ruin_drawdown=0.15,
        seed=np.random.default_rng(5),
    )
    assert mc == mc_gen
    assert mc.n_trades == 20
    assert mc.observed_max_drawdown == pytest.approx(1900.0 / 10_000.0, rel=1e-6)
    assert 0.0 <= mc.max_drawdown_median <= mc.max_drawdown_q95 <= mc.max_drawdown_q99
    assert 0.0 <= mc.risk_of_ruin <= 1.0
    assert "Trade-Order Monte Carlo" in mc.summary()

    rets = np.full(120, 0.001, dtype=np.float64)
    rets[:20] = 0.02  # Block 0 is much stronger than the rest.
    stab = nt.stability_report(
        rets,
        periods_per_year=252.0,
        trade_pnls=pnls,
        trade_sides=sides,
        n_blocks=6,
        top_pct=0.05,
    )
    assert stab.n_blocks == 6
    assert stab.positive_blocks == 6
    assert stab.lobo_mean_return < float(np.mean(stab.block_returns))
    assert stab.total_trade_pnl == pytest.approx(3_100.0)
    assert stab.pnl_without_top_1 == pytest.approx(-1_900.0)
    assert stab.outlier_dependent is True
    assert stab.long_trades == 10
    assert stab.short_trades == 10
    assert stab.short_win_rate == pytest.approx(0.1)
    assert "Stability & Outlier Report" in stab.summary()


def test_cscv_pbo_distinguishes_real_alpha_from_overfit() -> None:
    rng = np.random.default_rng(404)
    t_len, n_vars = 320, 12

    # Dominant alpha variant 0 consistently beats noise in every partition -> PBO == 0.
    mat_alpha = 0.01 * rng.standard_normal((t_len, n_vars))
    mat_alpha[:, 0] = 0.006 + 0.005 * rng.standard_normal(t_len)
    pbo_alpha = nt.cscv_pbo(mat_alpha, periods_per_year=252.0, n_partitions=8, seed=1)
    assert pbo_alpha.pbo < 0.05
    assert pbo_alpha.prob_oos_loss < 0.05
    assert pbo_alpha.n_combinations == math.comb(8, 4)
    assert "CSCV / PBO" in pbo_alpha.summary()

    # Centered zero-edge noise variants (every variant has zero full-sample drift, so any IS
    # outperformance necessarily flips negative OOS) -> PBO near 1.0.
    mat_overfit = 0.01 * rng.standard_normal((t_len, 20))
    mat_overfit -= np.mean(mat_overfit, axis=0, keepdims=True)
    pbo_overfit = nt.cscv_pbo(mat_overfit, periods_per_year=252.0, n_partitions=8, seed=2)
    assert pbo_overfit.pbo > 0.75
    assert pbo_overfit.prob_oos_loss > 0.75

    # Total-return metric path also works cleanly (including Generator seed).
    pbo_ret = nt.cscv_pbo(
        mat_alpha,
        periods_per_year=252.0,
        n_partitions=8,
        metric="total_return",
        seed=np.random.default_rng(1),
    )
    assert pbo_ret.pbo < 0.05


def test_parameter_plateau_detects_spike_vs_smooth() -> None:
    grid = [{"a": a, "b": b} for a in (1, 2, 3) for b in (10, 20, 30)]

    # Spike at (a=2, b=20): score 3.0, all 4 Manhattan neighbors -0.2.
    spike_scores = [3.0 if (p["a"] == 2 and p["b"] == 20) else -0.2 for p in grid]
    res_spike = nt.parameter_plateau(grid, spike_scores, metric="sharpe")
    assert res_spike.neighbor_count == 4
    assert res_spike.is_spike is True
    assert res_spike.retention_ratio < 0.0
    assert "Parameter Plateau" in res_spike.summary()

    # Smooth plateau around (a=2, b=20).
    smooth_scores = [2.0 if (p["a"] == 2 and p["b"] == 20) else 1.8 for p in grid]
    res_smooth = nt.parameter_plateau(grid, smooth_scores, metric="sharpe")
    assert res_smooth.neighbor_count == 4
    assert res_smooth.is_spike is False
    assert res_smooth.retention_ratio == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# OHLCV Bar Permutation Engine (Timothy Masters)
# ---------------------------------------------------------------------------


def test_permute_bars_preserves_invariants_and_prefix() -> None:
    df = _make_ohlcv_df(300, seed=55)
    p1 = nt.permute_bars(df, seed=123)
    p2 = nt.permute_bars(df, seed=123)
    assert p1.equals(p2)
    assert not np.allclose(p1["close"].to_numpy(), df["close"].to_numpy())

    # Exact timestamps, anchor bar 0, and final close preserved.
    assert np.array_equal(p1["ts_event"].to_numpy(), df["ts_event"].to_numpy())
    for col in ("open", "high", "low", "close"):
        assert float(p1[col][0]) == pytest.approx(float(df[col][0]), rel=1e-12)
    assert float(p1["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)

    # Valid OHLC bracket on every single bar.
    o = p1["open"].to_numpy()
    h = p1["high"].to_numpy()
    lo = p1["low"].to_numpy()
    c = p1["close"].to_numpy()
    assert bool(np.all(lo > 0.0))
    assert bool(np.all(h >= np.maximum(o, c) - 1e-12))
    assert bool(np.all(lo <= np.minimum(o, c) + 1e-12))

    # start_index keeps prefix bit-identical and preserves final close.
    p_tail = nt.permute_bars(df, seed=123, start_index=100)
    assert np.array_equal(p_tail["close"].to_numpy()[:100], df["close"].to_numpy()[:100])
    assert not np.allclose(p_tail["close"].to_numpy()[100:], df["close"].to_numpy()[100:])
    assert float(p_tail["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)


def test_permute_bars_multi_asset_preserves_cross_correlation() -> None:
    pair = _make_correlated_pair(300, seed=77)
    perm_pair = nt.permute_bars(pair, seed=99)

    def _log_ret(frame: pl.DataFrame) -> np.ndarray:
        c = frame["close"].to_numpy()
        return np.diff(np.log(c))

    orig_corr = float(np.corrcoef(_log_ret(pair["BTC"]), _log_ret(pair["ETH"]))[0, 1])
    perm_corr = float(np.corrcoef(_log_ret(perm_pair["BTC"]), _log_ret(perm_pair["ETH"]))[0, 1])
    assert orig_corr > 0.85
    assert perm_corr == pytest.approx(orig_corr, abs=0.05)

    # Staggered-start BarArraySeries mapping also preserves endpoints and valid OHLC.
    s_btc = _to_series(pair["BTC"])
    s_eth = _to_series(pair["ETH"].slice(50, 250))
    perm_stag = nt.permute_bars({"BTC": s_btc, "ETH": s_eth}, seed=42)
    assert float(perm_stag["BTC"].close[-1]) == pytest.approx(float(s_btc.close[-1]), rel=1e-9)
    assert float(perm_stag["ETH"].close[-1]) == pytest.approx(float(s_eth.close[-1]), rel=1e-9)
    eth_hi_ok = perm_stag["ETH"].high >= np.maximum(perm_stag["ETH"].open, perm_stag["ETH"].close)
    assert bool(np.all(eth_hi_ok | np.isclose(perm_stag["ETH"].high, perm_stag["ETH"].close)))


# ---------------------------------------------------------------------------
# End-to-End Nautilus Integration: Result methods, MCPT, Walk-Forward, Stress
# ---------------------------------------------------------------------------


@nt.strategy
def _ema_cross(
    fast: Annotated[int, nt.Choice(5, 10)] = 5,
    slow: Annotated[int, nt.Choice(20, 35)] = 20,
) -> nt.Strategy:
    f = nt.close.ema(fast)
    s = nt.close.ema(slow)
    return (
        nt.Strategy("ema_cross")
        .long(enter=f.crosses_above(s), exit=f.crosses_below(s))
        .size(pct_equity=0.5)
    )


def test_result_and_sweep_validation_methods_end_to_end() -> None:
    df = _make_ohlcv_df(320, seed=13)
    res = nt.run(
        _ema_cross(fast=5, slow=20),
        data=df,
        timeframe="1h",
        symbol="BTC",
        fees=nt.Fees(maker=0.0002, taker=0.0004),
    )
    assert "skewness" in res.metrics
    assert "kurtosis" in res.metrics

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
    assert report.dsr.n_trials == 12
    assert report.bootstrap.n_boot == 100
    assert report.bootstrap.confidence == pytest.approx(0.90)
    assert report.stability.n_blocks == 4
    assert "Probabilistic Sharpe Ratio" in report.summary()

    # Forwarded n_effective_trials on BacktestResult.dsr().
    dsr_eff = res.dsr(n_trials=10, n_effective_trials=3.5)
    assert dsr_eff.n_trials == 10
    assert dsr_eff.n_effective_trials == pytest.approx(3.5)

    sw = nt.sweep(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        fees=nt.Fees(maker=0.0002, taker=0.0004),
        max_workers=1,
    )
    dsr_sw = sw.dsr()
    assert dsr_sw.n_trials == 4
    assert 1.0 <= dsr_sw.n_effective_trials <= 4.0
    # Forwarded maximize kwarg on SweepResult.dsr().
    dsr_min = sw.dsr(metric="sharpe", maximize=False)
    assert dsr_min.sharpe <= dsr_sw.sharpe + 1e-12

    pbo_sw = sw.pbo(n_partitions=8, seed=42)
    assert 0.0 <= pbo_sw.pbo <= 1.0
    assert pbo_sw.n_variants == 4

    plat_sw = sw.plateau("sharpe")
    assert plat_sw.neighbor_count == 2


def test_mcpt_fixed_insample_oos_and_multitf() -> None:
    df = _make_ohlcv_df(260, seed=21)
    strat = _ema_cross(fast=5, slow=20)

    # 1. Fixed strategy MCPT: deterministic across max_workers=1 vs max_workers=2 & SeedSequence.
    m1 = nt.mcpt(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=8,
        seed=42,
        max_workers=1,
    )
    m2 = nt.mcpt(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=8,
        seed=np.random.SeedSequence(42),
        max_workers=2,
    )
    assert m1.mode == "fixed"
    assert m1.n_perms == 8
    assert np.allclose(m1.perm_scores, m2.perm_scores)
    assert m1.p_value == pytest.approx(m2.p_value)
    assert m1 == m2
    assert 0.0 < m1.p_value <= 1.0
    assert "MCPT (fixed" in m1.summary()
    assert m1.to_dict()["n_perms"] == 8

    # 2. Template in-sample MCPT (re-optimizes full grid per permutation).
    m_is = nt.mcpt(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=4,
        seed=17,
        max_workers=1,
    )
    assert m_is.mode == "in_sample"
    assert set(m_is.selected_params) == {"fast", "slow"}

    # 3. Template OOS MCPT with oos_start.
    oos_ts = int(df["ts_event"][160])
    oos_dt = pl.Series([oos_ts]).cast(pl.Datetime("ns", "UTC"))[0]
    m_oos = nt.mcpt(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        oos_start=oos_dt,
        n_perms=4,
        seed=19,
        max_workers=1,
    )
    assert m_oos.mode == "oos"
    assert m_oos.oos_start_ts == oos_ts

    # 4. Multi-timeframe strategy re-resamples HTF bars cleanly inside MCPT.
    mtf_strat = (
        nt.Strategy("mtf_trend")
        .long(
            enter=(nt.close > nt.close.ema(8)) & (nt.close.tf("4h") > nt.close.tf("4h").ema(5)),
            exit=nt.close < nt.close.ema(8),
        )
        .size(pct_equity=0.5)
    )
    m_mtf = nt.mcpt(
        mtf_strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=3,
        seed=23,
        max_workers=1,
    )
    assert m_mtf.perm_scores.size == 3

    # 5. Multi-asset portfolio strategy runs synchronized MCPT across symbols.
    pair_data = _make_correlated_pair(200, seed=29)
    pair_strat = nt.Strategy("pair_mom").weights(
        nt.when(nt.close > nt.close.ema(8), 0.4).otherwise(0.0),
        drift=0.05,
    )
    m_pair = nt.mcpt(
        pair_strat,
        data=pair_data,
        timeframe="1h",
        n_perms=3,
        seed=31,
        max_workers=1,
    )
    assert m_pair.perm_scores.size == 3
    assert 0.0 < m_pair.p_value <= 1.0


def test_walk_forward_rolling_and_anchored_and_stress_test() -> None:
    df = _make_ohlcv_df(400, seed=31)

    wf_roll = nt.walk_forward(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_splits=3,
        train_ratio=0.6,
        anchored=False,
        embargo_bars=2,
        fees=nt.Fees(maker=0.0002, taker=0.0004),
        max_workers=1,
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

    wf_anch = nt.walk_forward(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_splits=3,
        train_ratio=0.6,
        anchored=True,
        embargo_bars=0,
        max_workers=1,
    )
    assert wf_anch.anchored is True
    assert wf_anch.folds[0].train_start_ts == wf_anch.folds[2].train_start_ts
    assert wf_anch.folds[0].train_end_ts < wf_anch.folds[2].train_end_ts

    # Stress test across rising fee multipliers.
    st = nt.stress_test(
        _ema_cross(fast=5, slow=20),
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(0.0, 1.0, 2.0, 5.0),
        fees=nt.Fees(maker=0.0005, taker=0.0010),
    )
    assert len(st.points) == 4
    assert st.points[0].total_return >= st.points[-1].total_return - 1e-9
    assert st.to_polars().height == 4
    assert "Cost Stress Test" in st.summary()


def test_validation_error_guards_and_kelly_bounds() -> None:
    with pytest.raises(InvalidExprError):
        nt.probabilistic_sharpe_ratio([0.01, 0.02], periods_per_year=-1.0)
    with pytest.raises(InvalidExprError):
        nt.cscv_pbo(np.zeros((20, 1)), periods_per_year=252.0)
    with pytest.raises(InvalidExprError):
        nt.cscv_pbo(np.zeros((20, 4)), periods_per_year=252.0, n_partitions=5)
    with pytest.raises(InvalidExprError):
        nt.permute_bars(cast("Any", "not_valid"))

    # kelly_frac must be validated in [0.05, 2.0], never silently clamped.
    rets = [0.01, -0.005, 0.008, 0.002] * 10
    for bad_kf in (0.0, -0.5, 0.049, 2.01, float("nan"), float("inf"), cast("Any", True)):
        with pytest.raises(InvalidExprError):
            nt.block_bootstrap(rets, periods_per_year=252.0, n_boot=10, kelly_frac=bad_kf)
    # Boundary endpoints 0.05 and 2.0 are accepted.
    assert nt.block_bootstrap(
        rets, periods_per_year=252.0, n_boot=10, kelly_frac=0.05
    ).kelly_frac == pytest.approx(0.05)
    assert nt.block_bootstrap(
        rets, periods_per_year=252.0, n_boot=10, kelly_frac=2.0
    ).kelly_frac == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Regression tests for permute, stats, runner, and results audit fixes
# ---------------------------------------------------------------------------


def test_permute_ohlc_validation_and_inputs() -> None:
    df = _make_ohlcv_df(30, seed=41)

    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
        arr = df["close"].to_numpy().copy()
        arr[0] = bad_val
        bad_df = df.with_columns(pl.Series("close", arr))
        with pytest.raises(InvalidExprError):
            nt.permute_bars(bad_df, seed=1)

        arr2 = df["low"].to_numpy().copy()
        arr2[10] = bad_val
        bad_series = BarArraySeries(
            ts_event=df["ts_event"].to_numpy(),
            open=df["open"].to_numpy(),
            high=df["high"].to_numpy(),
            low=arr2,
            close=df["close"].to_numpy(),
            volume=df["volume"].to_numpy(),
        )
        with pytest.raises(InvalidExprError):
            nt.permute_bars(bad_series, seed=1)

    null_close = df["close"].to_list()
    null_close[5] = None
    with pytest.raises(InvalidExprError):
        nt.permute_bars(df.with_columns(pl.Series("close", null_close)), seed=1)

    iso_df = df.with_columns(
        pl.from_epoch(pl.col("ts_event"), time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        .alias("ts_event")
    )
    iso_perm = nt.permute_bars(iso_df, seed=7)
    assert iso_perm.height == df.height
    assert float(iso_perm["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)

    naive_dt_df = df.with_columns(
        pl.from_epoch(pl.col("ts_event"), time_unit="ns").alias("ts_event")
    )
    naive_perm = nt.permute_bars(naive_dt_df, seed=7)
    assert float(naive_perm["close"][-1]) == pytest.approx(float(df["close"][-1]), rel=1e-9)

    bad_ts_df = df.with_columns(
        pl.Series("ts_event", [f"not-a-date-{i}" for i in range(df.height)])
    )
    with pytest.raises(InvalidExprError):
        nt.permute_bars(bad_ts_df, seed=7)

    s_ok = _to_series(df)
    with pytest.raises(InvalidExprError):
        nt.permute_bars(cast("Any", {"BTC": s_ok, "ETH": df}), seed=7)

    strat = _ema_cross(fast=5, slow=20)
    plan = strat.inspect(timeframe="1h", symbol="BTC")
    ds = _prepare_execution_dataset(
        df,
        adapters=(),
        plan=plan,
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
        venue=None,
        fees=None,
        bar_timestamps="close",
    )
    ds.bars_by_symbol_tf["REF_ONLY"] = {"4h": s_ok}
    perm_ds = _permute_prepared_dataset(ds, rng=np.random.default_rng(12))
    assert "REF_ONLY" in perm_ds.bars_by_symbol_tf
    assert "4h" in perm_ds.bars_by_symbol_tf["REF_ONLY"]

    # _DatasetPermuter matches _permute_prepared_dataset bit-for-bit.
    permuter = _DatasetPermuter(ds)
    fast_ds = permuter.permute(np.random.default_rng(12))
    assert np.array_equal(
        fast_ds.bars_by_symbol_tf["BTC"]["1h"].close,
        perm_ds.bars_by_symbol_tf["BTC"]["1h"].close,
    )


def test_permute_staggered_multi_asset_preserves_correlation() -> None:
    pair = _make_correlated_pair(400, seed=101)
    btc_df = pair["BTC"]
    eth_df = pair["ETH"]

    for offset in (1, 10, 50):
        s_btc = _to_series(btc_df)
        s_eth = _to_series(eth_df.slice(offset))
        perm = nt.permute_bars({"BTC": s_btc, "ETH": s_eth}, seed=42)

        orig_r_btc = np.diff(np.log(s_btc.close[offset:]))
        orig_r_eth = np.diff(np.log(s_eth.close))
        perm_r_btc = np.diff(np.log(perm["BTC"].close[offset:]))
        perm_r_eth = np.diff(np.log(perm["ETH"].close))

        orig_corr = float(np.corrcoef(orig_r_btc, orig_r_eth)[0, 1])
        perm_corr = float(np.corrcoef(perm_r_btc, perm_r_eth)[0, 1])
        assert orig_corr > 0.85
        assert perm_corr == pytest.approx(orig_corr, abs=0.05)
        assert float(perm["BTC"].close[-1]) == pytest.approx(float(s_btc.close[-1]), rel=1e-9)
        assert float(perm["ETH"].close[-1]) == pytest.approx(float(s_eth.close[-1]), rel=1e-9)

    rth_mask = (np.arange(400) % 24) < 8
    rth_idx = np.flatnonzero(rth_mask)
    s_btc = _to_series(btc_df)
    s_rth = BarArraySeries(
        ts_event=eth_df["ts_event"].to_numpy()[rth_idx],
        open=eth_df["open"].to_numpy()[rth_idx],
        high=eth_df["high"].to_numpy()[rth_idx],
        low=eth_df["low"].to_numpy()[rth_idx],
        close=eth_df["close"].to_numpy()[rth_idx],
        volume=eth_df["volume"].to_numpy()[rth_idx],
    )
    perm_rth = nt.permute_bars({"BTC": s_btc, "SPY": s_rth}, seed=17)
    shared_ts = s_rth.ts_event[1:]
    btc_pos = np.searchsorted(s_btc.ts_event, shared_ts)
    orig_intra_btc = np.log(s_btc.close[btc_pos] / s_btc.open[btc_pos])
    orig_intra_spy = np.log(s_rth.close[1:] / s_rth.open[1:])
    perm_intra_btc = np.log(perm_rth["BTC"].close[btc_pos] / perm_rth["BTC"].open[btc_pos])
    perm_intra_spy = np.log(perm_rth["SPY"].close[1:] / perm_rth["SPY"].open[1:])
    assert float(np.corrcoef(perm_intra_btc, perm_intra_spy)[0, 1]) == pytest.approx(
        float(np.corrcoef(orig_intra_btc, orig_intra_spy)[0, 1]), abs=1e-12
    )
    assert float(perm_rth["BTC"].close[-1]) == pytest.approx(float(s_btc.close[-1]), rel=1e-9)
    assert float(perm_rth["SPY"].close[-1]) == pytest.approx(float(s_rth.close[-1]), rel=1e-9)

    many_map: dict[str, BarArraySeries] = {}
    for idx_s in range(66):
        start_i = idx_s % 5
        many_map[f"SYM_{idx_s}"] = _to_series(btc_df.slice(start_i, 40))
    perm_many = nt.permute_bars(many_map, seed=9)
    assert len(perm_many) == 66
    for sym, orig_s in many_map.items():
        assert float(perm_many[sym].close[-1]) == pytest.approx(float(orig_s.close[-1]), rel=1e-9)


def test_stats_moments_psr_dsr_neff_bootstrap_regressions() -> None:
    two_pt = np.array([0.01, -0.01, 0.01, -0.01], dtype=np.float64)
    psr_2pt = nt.probabilistic_sharpe_ratio(two_pt, periods_per_year=252.0)
    assert psr_2pt.skewness == pytest.approx(0.0, abs=1e-12)
    assert psr_2pt.kurtosis == pytest.approx(1.0, abs=1e-12)
    assert psr_2pt.excess_kurtosis == pytest.approx(-2.0, abs=1e-12)

    pos = np.array([0.01, 0.02, 0.015, 0.018, 0.012, 0.016], dtype=np.float64)
    psr_low_conf = nt.probabilistic_sharpe_ratio(pos, periods_per_year=252.0, confidence=0.25)
    assert psr_low_conf.min_trl_bars == pytest.approx(1.0)
    psr_half_conf = nt.probabilistic_sharpe_ratio(pos, periods_per_year=252.0, confidence=0.5)
    assert psr_half_conf.min_trl_bars == pytest.approx(1.0)

    rng = np.random.default_rng(77)
    r = 0.0005 + 0.01 * rng.standard_normal(250)
    psr0 = nt.probabilistic_sharpe_ratio(r, periods_per_year=252.0)
    for eff_n in (1.01, 1.05, 1.15, 1.25):
        dsr_small = nt.deflated_sharpe_ratio(
            r, periods_per_year=252.0, n_trials=4, n_effective_trials=eff_n
        )
        assert dsr_small.expected_max_sharpe >= 0.0
        assert dsr_small.dsr <= psr0.psr + 1e-12
        assert dsr_small.excess_kurtosis == pytest.approx(dsr_small.kurtosis - 3.0)

    with pytest.raises(InvalidExprError):
        nt.deflated_sharpe_ratio(r, periods_per_year=252.0, n_effective_trials=cast("Any", True))
    with pytest.raises(InvalidExprError):
        nt.deflated_sharpe_ratio(r, periods_per_year=252.0, n_effective_trials=cast("Any", "bad"))

    anti = np.column_stack([r, -r])
    assert nt.estimate_effective_trials(anti) == pytest.approx(2.0, abs=1e-6)

    for small_n in (1, 2, 3):
        b_small = nt.block_bootstrap(
            np.full(small_n, 0.01, dtype=np.float64),
            periods_per_year=252.0,
            n_boot=20,
            seed=1,
        )
        assert b_small.block_len == small_n

    short_hf = np.full(10, 0.02, dtype=np.float64) + 0.005 * rng.standard_normal(10)
    b_hf = nt.block_bootstrap(short_hf, periods_per_year=525_960.0, n_boot=100, seed=3)
    assert math.isfinite(b_hf.cagr_median)
    assert math.isfinite(b_hf.cagr_ci[0])
    assert math.isfinite(b_hf.cagr_ci[1])


def test_cscv_pbo_and_parameter_plateau_regressions() -> None:
    const_mat = np.full((64, 4), 0.003, dtype=np.float64)
    pbo_const = nt.cscv_pbo(const_mat, periods_per_year=252.0, n_partitions=8, seed=1)
    assert pbo_const.mean_is_score == pytest.approx(0.0, abs=1e-12)
    assert pbo_const.mean_oos_score == pytest.approx(0.0, abs=1e-12)
    assert pbo_const.pbo == pytest.approx(0.5, abs=1e-12)

    pbo_odd = nt.cscv_pbo(
        np.zeros((40, 3), dtype=np.float64), periods_per_year=252.0, n_partitions=4
    )
    assert pbo_odd.pbo == pytest.approx(0.5, abs=1e-12)

    mat_tail = np.zeros((47, 2), dtype=np.float64)
    mat_tail[32:, 0] = 0.05
    pbo_tail = nt.cscv_pbo(
        mat_tail,
        periods_per_year=252.0,
        n_partitions=16,
        metric="total_return",
        max_combinations=200,
    )
    assert pbo_tail.mean_is_score > 0.0
    assert pbo_tail.mean_oos_score > 0.0

    rng = np.random.default_rng(55)
    pbo_exact = nt.cscv_pbo(0.01 * rng.standard_normal((64, 3)), periods_per_year=252.0)
    assert pbo_exact.n_combinations == math.comb(16, 8)

    dd_grid = [{"a": 1}, {"a": 2}, {"a": 3}]
    plat_dd = nt.parameter_plateau(dd_grid, [0.30, 0.02, 0.30], metric="max_drawdown_pct")
    assert plat_dd.best_params == {"a": 2}
    assert plat_dd.is_spike is True

    bool_int_grid = [{"x": False}, {"x": True}, {"x": 0}, {"x": 1}]
    plat_bi = nt.parameter_plateau(bool_int_grid, [1.0, 2.0, 1.9, 1.8], metric="sharpe")
    assert plat_bi.best_params == {"x": True}
    assert plat_bi.neighbor_count == 2

    with pytest.raises(InvalidExprError):
        nt.parameter_plateau([{"x": [1, 2]}, {"x": [3, 4]}], [1.0, 2.0])

    neg_grid = [{"a": 1}, {"a": 2}, {"a": 3}]
    plat_neg_spike = nt.parameter_plateau(
        neg_grid, [-0.2, -3.0, -0.2], metric="loss", maximize=False
    )
    assert plat_neg_spike.best_params == {"a": 2}
    assert plat_neg_spike.is_spike is True
    plat_neg_smooth = nt.parameter_plateau(
        neg_grid, [-2.8, -3.0, -2.7], metric="loss", maximize=False
    )
    assert plat_neg_smooth.is_spike is False


def test_sweep_aligned_return_matrix_and_results_regressions() -> None:
    rng = np.random.default_rng(123)
    rets_full = 0.001 + 0.01 * rng.standard_normal(50)
    ts_full = np.arange(50, dtype=np.int64) * _HOUR_NS
    eq_full = 100_000.0 * np.cumprod(1.0 + rets_full)
    eq_sub = 100_000.0 * np.cumprod(1.0 + rets_full[10:])

    r1 = BacktestResult(
        strategy_name="s",
        params={"k": 1},
        timeframe="1h",
        initial_capital=100_000.0,
        final_equity=float(eq_full[-1]),
        metrics={"sharpe": 1.0, "max_drawdown": 0.10, "max_drawdown_pct": 0.10},
        compiler_diagnostics={},
        _equity_raw=(ts_full, eq_full, np.zeros(50)),
    )
    r2 = BacktestResult(
        strategy_name="s",
        params={"k": 2},
        timeframe="1h",
        initial_capital=100_000.0,
        final_equity=float(eq_sub[-1]),
        metrics={"sharpe": 0.8, "max_drawdown": 0.05, "max_drawdown_pct": 0.05},
        compiler_diagnostics={},
        _equity_raw=(ts_full[10:], eq_sub, np.zeros(40)),
    )
    sw = SweepResult(template_name="s", results=(r1, r2))
    mat, _ = sw._aligned_return_matrix()
    assert mat.shape == (40, 2)
    assert np.allclose(mat[:, 0], mat[:, 1])
    assert nt.estimate_effective_trials(mat) == pytest.approx(1.0, abs=1e-6)
    assert sw.best("max_drawdown_pct").params == {"k": 2}

    with pytest.raises(InvalidExprError):
        sw.plateau("not_a_metric")

    df = _make_ohlcv_df(160, seed=19)
    res = nt.run(_ema_cross(fast=5, slow=20), data=df, timeframe="1h", symbol="BTC")
    psr = res.psr()
    dsr = res.dsr(n_trials=3)
    assert res.metrics["skewness"] == pytest.approx(psr.skewness, abs=1e-12)
    assert res.metrics["kurtosis"] == pytest.approx(psr.excess_kurtosis, abs=1e-12)
    assert dsr.excess_kurtosis == pytest.approx(psr.excess_kurtosis, abs=1e-12)


def test_mcpt_oos_and_boundary_regressions() -> None:
    df = _make_ohlcv_df(260, seed=43)
    strat = _ema_cross(fast=5, slow=20)

    res = nt.run(strat, data=df, timeframe="1h", symbol="BTC")
    oos_ts = int(df["ts_event"][120])
    assert math.isfinite(_extract_score(res, "t_stat", oos_start_ts_ns=oos_ts))
    with pytest.raises(InvalidExprError):
        _extract_score(res, "turnover", oos_start_ts_ns=oos_ts)
    with pytest.raises(InvalidExprError):
        _extract_score(res, "unknown_metric", oos_start_ts_ns=oos_ts)

    open_oos_ts = int(df["ts_event"][100])
    open_oos_dt = pl.Series([open_oos_ts]).cast(pl.Datetime("ns", "UTC"))[0]
    m_open = nt.mcpt(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        bar_timestamps="open",
        oos_start=open_oos_dt,
        n_perms=3,
        seed=5,
        max_workers=1,
    )
    assert m_open.oos_start_ts == open_oos_ts + _HOUR_NS

    with pytest.raises(InvalidExprError):
        nt.mcpt(
            strat,
            data=df,
            timeframe="1h",
            symbol="BTC",
            oos_start=open_oos_dt,
            start_index=5,
            n_perms=2,
        )
    last_dt = pl.Series([int(df["ts_event"][-1])]).cast(pl.Datetime("ns", "UTC"))[0]
    with pytest.raises(InvalidExprError):
        nt.mcpt(strat, data=df, timeframe="1h", symbol="BTC", oos_start=last_dt, n_perms=2)
    first_dt = pl.Series([int(df["ts_event"][0])]).cast(pl.Datetime("ns", "UTC"))[0]
    with pytest.raises(InvalidExprError):
        nt.mcpt(_ema_cross, data=df, timeframe="1h", symbol="BTC", oos_start=first_dt, n_perms=2)
    with pytest.raises(InvalidExprError):
        nt.mcpt(
            strat,
            data=df,
            timeframe="1h",
            symbol="BTC",
            oos_start=open_oos_dt,
            metric="turnover",
            n_perms=2,
        )

    m_dd = nt.mcpt(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        metric="max_drawdown_pct",
        n_perms=3,
        max_workers=1,
    )
    assert m_dd.maximize is False
    pm, ps = _finite_perm_mean_std(np.array([1.0, 2.0, float("inf"), float("nan")]))
    assert pm == pytest.approx(1.5)
    assert ps == pytest.approx(math.sqrt(0.5))


def test_walk_forward_warmup_and_wfe_regressions() -> None:
    slow_strat = (
        nt.Strategy("slow_sma")
        .long(
            enter=nt.close > nt.close.sma(50),
            exit=nt.close < nt.close.sma(50),
        )
        .size(pct_equity=0.5)
    )
    df_wf = _make_ohlcv_df(240, seed=91)
    wf_cold = nt.walk_forward(
        slow_strat,
        data=df_wf,
        timeframe="1h",
        symbol="BTC",
        n_splits=4,
        train_ratio=0.5,
        warmup_bars=0,
        max_workers=1,
    )
    wf_warm = nt.walk_forward(
        slow_strat,
        data=df_wf,
        timeframe="1h",
        symbol="BTC",
        n_splits=4,
        train_ratio=0.5,
        warmup_bars=60,
        max_workers=1,
    )
    assert wf_warm.warmup_bars == 60
    warm_ts = wf_warm.oos_equity_curve()["ts_event"].to_numpy()
    assert bool(np.all(warm_ts[1:] > warm_ts[:-1]))
    assert warm_ts.size == wf_cold.oos_equity_curve().height
    assert int(wf_cold.to_polars()["oos_trades"].sum()) == 0
    assert int(wf_warm.to_polars()["oos_trades"].sum()) > 0

    assert _compute_wfe(-1.0, -2.5, should_maximize=True) == 0.0
    assert _compute_wfe(float("inf"), 1.5, should_maximize=True) == 0.0
    assert _compute_wfe(0.10, 0.20, should_maximize=False) == pytest.approx(0.5)
    assert _compute_wfe(0.10, 0.05, should_maximize=False) == pytest.approx(2.0)


def test_stress_test_rebates_thresholds_and_interpolation_regressions() -> None:
    df = _make_ohlcv_df(260, seed=43)
    strat = _ema_cross(fast=5, slow=20)

    rebate_fees = nt.Fees(maker=-0.0002, taker=0.0005)
    assert _scale_fees(rebate_fees, 0.0).maker == 0.0
    assert _scale_fees(rebate_fees, 2.0).maker == pytest.approx(-0.0001)

    st_dedup = nt.stress_test(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(2.0, 1.0, 2.0, 1.0),
        fees=nt.Fees(maker=0.0002, taker=0.0005),
    )
    assert [p.multiplier for p in st_dedup.points] == [1.0, 2.0]

    st_dd = nt.stress_test(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(1.0, 2.0),
        metric="max_drawdown_pct",
        fees=nt.Fees(maker=0.0002, taker=0.0005),
    )
    assert st_dd.breakeven_multiplier is None
    assert st_dd.survives_2x is None

    st_no_bracket = nt.stress_test(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(0.5, 1.0),
        fees=nt.Fees(maker=0.0002, taker=0.0005),
    )
    assert st_no_bracket.survives_2x is None

    st_bracket = nt.stress_test(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(1.0, 3.0),
        fees=nt.Fees(maker=0.0002, taker=0.0005),
    )
    assert st_bracket.survives_2x is not None
    expected_2x = 0.5 * (st_bracket.points[0].score + st_bracket.points[1].score) > 0.0
    assert st_bracket.survives_2x is expected_2x

    st_pf = nt.stress_test(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        multipliers=(0.0, 1.0, 2.0, 5.0),
        metric="profit_factor",
        fees=nt.Fees(maker=0.0005, taker=0.0010),
    )
    p2x = next(p for p in st_pf.points if p.multiplier == 2.0)
    assert st_pf.survives_2x is (p2x.score > 1.0)

    # Empty StressResult.to_polars() returns explicit typed empty schema.
    empty_st = StressResult(
        strategy_name="empty",
        metric="sharpe",
        points=(),
        breakeven_multiplier=None,
        survives_2x=None,
    )
    empty_df = empty_st.to_polars()
    assert empty_df.height == 0
    assert empty_df.schema == {
        "multiplier": pl.Float64,
        "maker_bps": pl.Float64,
        "taker_bps": pl.Float64,
        "score": pl.Float64,
        "total_return": pl.Float64,
        "sharpe": pl.Float64,
        "max_drawdown": pl.Float64,
        "trade_count": pl.Int64,
    }


def test_mcpt_worker_nan_selection_and_nan_real_score(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_ohlcv_df(80, seed=61)
    real_extract = val_runner._extract_score

    def _fake_extract(res: Any, metric: str, **kwargs: Any) -> float:
        if res.params.get("fast") == 5:
            return float("nan")
        if res.params.get("fast") == 10:
            return 2.5
        return real_extract(res, metric, **kwargs)

    monkeypatch.setattr(val_runner, "_extract_score", _fake_extract)
    m_res = nt.mcpt(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=2,
        seed=7,
        max_workers=1,
    )
    assert m_res.real_score == pytest.approx(2.5)
    assert np.allclose(m_res.perm_scores, 2.5)

    monkeypatch.setattr(val_runner, "_extract_score", lambda *a, **kw: float("nan"))
    m_nan = nt.mcpt(
        _ema_cross(fast=5, slow=20),
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_perms=4,
        seed=7,
        max_workers=1,
    )
    assert math.isnan(m_nan.real_score)
    assert m_nan.p_value == 1.0
    assert m_nan.z_score == 0.0
    assert m_nan.percentile == 0.0


def test_walk_forward_bankruptcy_clamp_and_dd_pct(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_ohlcv_df(120, seed=71)
    wf_dd = nt.walk_forward(
        _ema_cross,
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_splits=2,
        train_ratio=0.5,
        metric="max_drawdown_pct",
        max_workers=1,
    )
    assert math.isfinite(wf_dd.wfe)

    call_count = 0
    real_run = val_runner._run_prepared_items

    def _fake_run(dataset: Any, items: Any, **kwargs: Any) -> list[BacktestResult]:
        nonlocal call_count
        call_count += 1
        out = real_run(dataset, items, **kwargs)
        if call_count == 2:
            ts, eq, dd = out[0]._equity_raw or (np.empty(0), np.empty(0), np.empty(0))
            bankrupt_eq = eq.copy()
            bankrupt_eq[-1] = -20_000.0
            return [
                BacktestResult(
                    strategy_name=out[0].strategy_name,
                    params=out[0].params,
                    timeframe=out[0].timeframe,
                    initial_capital=out[0].initial_capital,
                    final_equity=-20_000.0,
                    metrics=out[0].metrics,
                    compiler_diagnostics=out[0].compiler_diagnostics,
                    _equity_raw=(ts, bankrupt_eq, dd),
                )
            ]
        if call_count == 4:
            ts, eq, dd = out[0]._equity_raw or (np.empty(0), np.empty(0), np.empty(0))
            pos_eq = np.linspace(100_000.0, 130_000.0, eq.size)
            return [
                BacktestResult(
                    strategy_name=out[0].strategy_name,
                    params=out[0].params,
                    timeframe=out[0].timeframe,
                    initial_capital=100_000.0,
                    final_equity=130_000.0,
                    metrics=out[0].metrics,
                    compiler_diagnostics=out[0].compiler_diagnostics,
                    _equity_raw=(ts, pos_eq, dd),
                )
            ]
        return out

    monkeypatch.setattr(val_runner, "_run_prepared_items", _fake_run)
    wf_bankrupt = nt.walk_forward(
        _ema_cross(fast=5, slow=20),
        data=df,
        timeframe="1h",
        symbol="BTC",
        n_splits=2,
        train_ratio=0.5,
        max_workers=1,
    )
    stitched_eq = wf_bankrupt.oos_equity_curve()["equity"].to_numpy()
    assert bool(np.all(stitched_eq >= 0.0))
    assert wf_bankrupt.final_equity == 0.0


# ---------------------------------------------------------------------------
# Dataclass ergonomics (repr, ==, field order, to_dict), lazy hygiene, reload
# ---------------------------------------------------------------------------


def test_validation_dataclass_eq_repr_to_dict_and_field_order() -> None:
    df = _make_ohlcv_df(200, seed=83)
    strat = _ema_cross(fast=5, slow=20)
    res1 = nt.run(strat, data=df, timeframe="1h", symbol="BTC")
    res2 = nt.run(strat, data=df, timeframe="1h", symbol="BTC")
    # Triggering lazy equity_curve() on one side must not break BacktestResult equality.
    _ = res1.equity_curve()
    assert (res1 == res2) is True

    # Layer-1 validation results: JSON-safe to_dict() across every result type.
    report = res1.validate(n_trials=4, n_boot=50, n_sims=50, n_blocks=4, seed=11)
    for obj in (
        report.psr,
        report.dsr,
        report.bootstrap,
        report.trade_mc,
        report.stability,
        report,
    ):
        payload = obj.to_dict()
        assert isinstance(payload, dict)
        assert json.loads(json.dumps(payload, allow_nan=False)) == payload

    # PBOResult: array-safe == returns plain bool, repr omits logits, to_dict summarizes logits.
    rng = np.random.default_rng(19)
    mat = 0.01 * rng.standard_normal((80, 4))
    pbo1 = nt.cscv_pbo(mat, periods_per_year=252.0, n_partitions=8, seed=1)
    pbo2 = nt.cscv_pbo(mat, periods_per_year=252.0, n_partitions=8, seed=1)
    pbo_diff = nt.cscv_pbo(mat * 2.0 + 0.01, periods_per_year=252.0, n_partitions=8, seed=1)
    assert (pbo1 == pbo2) is True
    assert (pbo1 == pbo_diff) is False
    assert "logits=" not in repr(pbo1)
    pbo_dict = pbo1.to_dict()
    assert "logits_median" in pbo_dict
    assert json.loads(json.dumps(pbo_dict, allow_nan=False)) == pbo_dict

    # PlateauResult to_dict().
    plat = nt.parameter_plateau([{"a": 1}, {"a": 2}], [1.0, 2.0])
    assert json.loads(json.dumps(plat.to_dict(), allow_nan=False)) == plat.to_dict()

    # MCPTResult: array-safe ==, concise repr, JSON-safe to_dict.
    m1 = nt.mcpt(strat, data=df, timeframe="1h", symbol="BTC", n_perms=3, seed=5, max_workers=1)
    m2 = nt.mcpt(strat, data=df, timeframe="1h", symbol="BTC", n_perms=3, seed=5, max_workers=1)
    assert (m1 == m2) is True
    m_repr = repr(m1)
    assert "perm_scores=" not in m_repr
    assert "real_result=" not in m_repr
    assert json.loads(json.dumps(m1.to_dict(), allow_nan=False)) == m1.to_dict()

    # WalkForwardResult: warmup_bars precedes _oos_* private fields; ==, repr, to_dict.
    wf_field_names = [f.name for f in dataclasses.fields(WalkForwardResult)]
    assert wf_field_names.index("warmup_bars") < wf_field_names.index("_oos_eq_ts")

    wf1 = nt.walk_forward(
        strat, data=df, timeframe="1h", symbol="BTC", n_splits=2, train_ratio=0.5, max_workers=1
    )
    wf2 = nt.walk_forward(
        strat, data=df, timeframe="1h", symbol="BTC", n_splits=2, train_ratio=0.5, max_workers=1
    )
    assert (wf1 == wf2) is True
    assert "_oos_eq_ts=" not in repr(wf1)
    assert "train_result=" not in repr(wf1.folds[0])
    assert "test_result=" not in repr(wf1.folds[0])
    assert json.loads(json.dumps(wf1.to_dict(), allow_nan=False)) == wf1.to_dict()

    # StressResult & StressPoint: repr omits nested BacktestResult, to_dict is JSON-safe.
    st = nt.stress_test(
        strat, data=df, timeframe="1h", symbol="BTC", multipliers=(1.0, 2.0), fees=nt.Fees()
    )
    assert "result=" not in repr(st.points[0])
    assert json.loads(json.dumps(st.to_dict(), allow_nan=False)) == st.to_dict()


def test_lazy_import_hygiene_permute_and_runner() -> None:
    checks = (
        ("from naughty import permute_bars", ("nautilus_trader", "polars")),
        (
            "from naughty import MCPTResult, WalkForwardResult, StressResult",
            ("nautilus_trader", "polars", "numpy"),
        ),
        ("from naughty.validation import MCPTResult", ("nautilus_trader", "polars", "numpy")),
    )
    for stmt, forbidden in checks:
        code = (
            f"{stmt}; import sys; "
            f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
            f"assert not bad, f'Eagerly imported: {{bad}}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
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

    strat = _ema_cross(fast=5, slow=20)
    plan = strat.inspect(timeframe="1h", symbol="BTC")
    fees = nt.Fees(maker=0.0002, taker=0.0005, include_spread=True)

    def _prep(frame: pl.DataFrame) -> Any:
        return _prepare_execution_dataset(
            frame,
            adapters=(),
            plan=plan,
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
            venue="HYPERLIQUID",
            fees=fees,
            bar_timestamps="close",
        )

    ds1 = _prep(df1)
    ds2 = _prep(df2)
    bound = strat.inspect(timeframe="1h", instruments=ds1.instrument_id_strs, symbol="BTC")

    # Fresh reference run on ds2.
    fresh_sess = _ReusableBacktestSession(dataset=ds2, capital=100_000.0, run_analysis=False)
    try:
        ref_r2 = fresh_sess.run_strategy(
            strat.compile(instruments=ds2.instrument_id_strs, timeframe="1h", _plan=bound),
            strategy_name=strat.name,
        )
    finally:
        fresh_sess.dispose()

    # Reload ds1 -> ds2 with keep_strategies=False AND keep_strategies=True.
    sess = _ReusableBacktestSession(
        dataset=ds1, capital=100_000.0, cse_cache={}, run_analysis=False
    )
    try:
        c1 = strat.compile(instruments=ds1.instrument_id_strs, timeframe="1h", _plan=bound)
        _ = sess.run_strategy(c1, strategy_name=strat.name)

        sess.reload_dataset(ds2, keep_strategies=True, cse_cache={})
        reused_keep = sess.run_strategy(c1, strategy_name=strat.name)

        sess.reload_dataset(ds2, keep_strategies=False, cse_cache={})
        c2 = strat.compile(instruments=ds2.instrument_id_strs, timeframe="1h", _plan=bound)
        reused_fresh_strat = sess.run_strategy(c2, strategy_name=strat.name)
    finally:
        sess.dispose()

    assert reused_keep.final_equity == ref_r2.final_equity
    assert reused_keep.metrics == ref_r2.metrics
    assert reused_keep == ref_r2
    assert reused_fresh_strat.final_equity == ref_r2.final_equity
    assert reused_fresh_strat.metrics == ref_r2.metrics
    assert reused_fresh_strat == ref_r2
