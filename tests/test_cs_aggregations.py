"""Unit, parity, and end-to-end integration tests for `.cs.sum()` and `.cs.mean()`."""

from __future__ import annotations

import decimal
import warnings
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.compiler.precompute import precompute_backtest_tape
from naughty.compiler.tape import _compile_tape
from naughty.cs import CsExpr, CsOp, eval_cs_op, eval_cs_op_2d
from naughty.expr import (
    BinaryExpr,
    BinaryOp,
    ExprDType,
    InvalidExprError,
    ScopedExprKey,
    as_expr,
    close,
    volume,
)
from naughty.live.parity import ParityReport, verify_parity
from naughty.strategy import StrategyMode

_START = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
_SUM = close.cs.sum()
_MEAN = close.cs.mean()


def _make_ohlcv_df(
    n_bars: int,
    close_vals: list[float] | np.ndarray,
    vol_vals: list[float] | np.ndarray | None = None,
    **aux_cols: list[float] | np.ndarray,
) -> pl.DataFrame:
    c = np.asarray(close_vals, dtype=np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    v = np.full(n_bars, 1000.0) if vol_vals is None else np.asarray(vol_vals, dtype=np.float64)
    cols: dict[str, Any] = {
        "timestamp": [_START + timedelta(hours=i) for i in range(n_bars)],
        "open": o,
        "high": np.maximum(o, c) + 0.5,
        "low": np.maximum(0.01, np.minimum(o, c) - 0.5),
        "close": c,
        "volume": v,
        **{k: np.asarray(vals, dtype=np.float64) for k, vals in aux_cols.items()},
    }
    return pl.DataFrame(cols)


def _make_parity_dataset(n_bars: int = 40) -> dict[str, pl.DataFrame]:
    idx = np.arange(n_bars, dtype=np.float64)
    liq_a = [0.0 if (i % 10) < 6 else 400_000.0 for i in range(n_bars)]
    liq_b = [0.0 if (i % 10) < 6 else 250_000.0 for i in range(n_bars)]
    vol_c = [10.0 if (i % 7) == 0 else 500.0 for i in range(n_bars)]
    specs = (
        ("AAA", 100.0 + 2.0 * np.sin(idx / 4.0), [500.0] * n_bars, liq_a, 1e-4),
        ("BBB", 80.0 + 1.5 * np.cos(idx / 5.0), [500.0] * n_bars, liq_b, 3e-4),
        ("CCC", 60.0 + 1.0 * np.sin(idx / 3.0), vol_c, [0.0] * n_bars, 5e-4),
    )
    return {
        sym: _make_ohlcv_df(
            n_bars, c_vals, v_vals, liq_buy_usd=liq, oi=[100_000.0] * n_bars, funding=[fr] * n_bars
        )
        for sym, c_vals, v_vals, liq, fr in specs
    }


def test_cs_sum_and_mean_ast_dtype_cse_and_chaining() -> None:
    assert CsOp.SUM == "sum" and CsOp.MEAN == "mean"
    for op, node, dup in ((CsOp.SUM, _SUM, close.cs.sum()), (CsOp.MEAN, _MEAN, close.cs.mean())):
        direct = CsExpr(op, close, pct=False, p=0.1, k=9, gross=2.5, max_abs=0.4)
        assert isinstance(node, CsExpr) and node.op is op
        assert node.dtype is ExprDType.FLOAT
        assert node.is_cs_node() and node.has_cs_node()
        assert node.children() == (close,) and node.intrinsic_warmup() == 0
        assert node.structural_eq(dup) and node.structural_eq(direct)
        assert hash(node) == hash(dup) == hash(direct)
        assert f"CsOp.{op.name}" in repr(node) or f"{op.value!r}" in repr(node)

    assert not _SUM.structural_eq(_MEAN) and not _SUM.structural_eq(close.cs.demean())
    eq_expr, ne_expr = (_SUM == _MEAN), (_SUM != _MEAN)
    assert isinstance(eq_expr, BinaryExpr) and eq_expr.op is BinaryOp.EQ
    assert isinstance(ne_expr, BinaryExpr) and ne_expr.op is BinaryOp.NE
    with pytest.raises(TypeError):
        bool(eq_expr)

    rebound = (close / close["BTCUSDT"]).cs.mean().on("ETHUSDT")
    assert not rebound.has_unbound_leaves()
    assert rebound.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})

    s_direct = CsExpr(CsOp.SUM, close, pct=False, p=0.1, k=9, gross=2.5, max_abs=0.4)
    m_direct = CsExpr(CsOp.MEAN, close, pct=False, p=0.2, k=4, gross=3.0, max_abs=0.5)
    keys = {
        ScopedExprKey.of(_SUM),
        ScopedExprKey.of(close.cs.sum()),
        ScopedExprKey.of(s_direct),
        ScopedExprKey.of(_MEAN),
        ScopedExprKey.of(close.cs.mean()),
        ScopedExprKey.of(m_direct),
        ScopedExprKey.of(_SUM, tf_scope="4h"),
    }
    assert len(keys) == 3

    ratio = nt.liq_buy_usd.sum(5).cs.sum() / (nt.oi * nt.close).cs.sum()
    assert ratio.dtype is ExprDType.FLOAT and ratio.has_cs_node()
    assert (ratio > 0.01).dtype is ExprDType.BOOL

    for bad in (
        lambda: (close > 0).cs,
        lambda: CsExpr(CsOp.SUM, cast("Any", close > 0)),
        lambda: CsExpr(CsOp.MEAN, cast("Any", close > 0)),
    ):
        with pytest.raises(InvalidExprError):
            bad()


@pytest.mark.parametrize(
    ("vals", "mask", "exp_sum", "exp_mean"),
    [
        ([2.0, 4.0, 6.0], None, [12.0, 12.0, 12.0], [4.0, 4.0, 4.0]),
        ([-5.0, 5.0, 0.0], None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([np.nan, np.nan, np.nan], None, [np.nan] * 3, [np.nan] * 3),
        ([2.0, 4.0, 6.0], [False, False, False], [np.nan] * 3, [np.nan] * 3),
        ([10.0, np.nan], [False, True], [np.nan, np.nan], [np.nan, np.nan]),
        (
            [10.0, 20.0, np.nan, 30.0, 999.0],
            [True, True, True, True, False],
            [60.0, 60.0, 60.0, 60.0, np.nan],
            [20.0, 20.0, 20.0, 20.0, np.nan],
        ),
        ([42.0, np.nan, 100.0], [True, True, False], [42.0, 42.0, np.nan], [42.0, 42.0, np.nan]),
        (
            [10.0, 20.0, np.inf, -np.inf, 999.0],
            [True, True, True, True, False],
            [30.0, 30.0, 30.0, 30.0, np.nan],
            [15.0, 15.0, 15.0, 15.0, np.nan],
        ),
        ([np.inf, -np.inf, np.nan], None, [np.nan] * 3, [np.nan] * 3),
        ([1.0, 2.0, 3.0], [True, False, True], [4.0, np.nan, 4.0], [2.0, np.nan, 2.0]),
    ],
)
def test_cs_sum_and_mean_1d_cases(
    vals: list[float],
    mask: list[bool] | None,
    exp_sum: list[float],
    exp_mean: list[float],
) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_s = eval_cs_op(_SUM, arr, cast("Any", mask))
        out_m = eval_cs_op(_MEAN, arr, cast("Any", mask))
    np.testing.assert_allclose(out_s, exp_sum, equal_nan=True)
    np.testing.assert_allclose(out_m, exp_mean, equal_nan=True)
    if np.all(np.isnan(exp_sum)):
        assert not np.any(out_s < 2_000_000.0) and not np.any(out_m < 2_000_000.0)


def test_cs_sum_and_mean_demean_identity_and_empty_shapes() -> None:
    partial = np.array([10.0, 20.0, np.nan, 30.0, 999.0], dtype=np.float64)
    mask = np.array([True, True, True, True, False], dtype=np.bool_)
    np.testing.assert_allclose(
        partial - eval_cs_op(_MEAN, partial, mask),
        eval_cs_op(close.cs.demean(), partial, mask),
        equal_nan=True,
    )
    empty_1d = np.array([], dtype=np.float64)
    for node in (_SUM, _MEAN):
        assert eval_cs_op(node, empty_1d).shape == (0,)
        assert eval_cs_op(node, empty_1d, np.array([], dtype=np.bool_)).shape == (0,)
        assert eval_cs_op(node, empty_1d, np.array([], dtype=object)).shape == (0,)
        assert eval_cs_op_2d(node, np.empty((0, 4), dtype=np.float64)).shape == (0, 4)
        assert eval_cs_op_2d(node, np.empty((4, 0), dtype=np.float64)).shape == (4, 0)


@pytest.mark.parametrize("node", [_SUM, _MEAN])
@pytest.mark.parametrize("use_mask", [True, False])
def test_cs_sum_and_mean_1d_vs_2d_exact_parity(node: CsExpr[float], use_mask: bool) -> None:
    rng = np.random.default_rng(2025)
    t_len, n_cols = 40, 10
    vals = rng.normal(loc=0.0, scale=25.0, size=(t_len, n_cols))
    mask = rng.random((t_len, n_cols)) > 0.2

    # Adversarial rows: all-NaN, all-inf/NaN, all-masked, single-finite, only-finite-masked,
    # exact-zero cancellation with NaN/inf/masked, mixed NaN+inf, and all-negative.
    vals[0, :] = np.nan
    vals[1, :] = [np.inf, -np.inf, np.nan, np.nan, np.inf, -np.inf, np.nan, np.nan, np.inf, -np.inf]
    mask[2, :] = False
    vals[3, :] = np.nan
    vals[3, 4] = 17.25
    mask[3, :] = True
    vals[4, :] = np.nan
    vals[4, 2] = 99.0
    mask[4, :] = True
    mask[4, 2] = False
    vals[5, :] = [-5.0, 5.0, 0.0, 0.0, -3.0, 3.0, np.nan, np.inf, -np.inf, 100.0]
    mask[5, :] = [True] * 9 + [False]
    vals[6, [1, 3, 7]] = np.nan
    vals[6, [2, 8]] = [np.inf, -np.inf]
    vals[7, :] = -10.0

    m_arg = mask if use_mask else None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_2d = eval_cs_op_2d(node, vals, m_arg)
        assert out_2d.shape == (t_len, n_cols) and out_2d.dtype == np.float64
        assert out_2d.flags.writeable
        for r in range(t_len):
            out_1d = eval_cs_op(node, vals[r], mask[r] if use_mask else None)
            np.testing.assert_allclose(out_2d[r], out_1d, equal_nan=True, rtol=1e-13, atol=1e-13)


def test_cs_sum_and_mean_universe_where_and_reference_only_exclusion() -> None:
    n_bars = 12
    vol_ab = [100.0 if i not in (2, 3) else 10.0 for i in range(n_bars)]
    vol_c = [10.0 if i < 6 else 100.0 for i in range(n_bars)]
    data = {
        "AAA": _make_ohlcv_df(n_bars, [10.0 + i for i in range(n_bars)], vol_ab),
        "BBB": _make_ohlcv_df(n_bars, [20.0 + i for i in range(n_bars)], vol_ab),
        "CCC": _make_ohlcv_df(n_bars, [300.0 + i for i in range(n_bars)], vol_c),
        "REF": _make_ohlcv_df(n_bars, [1_000_000.0] * n_bars, [10_000.0] * n_bars),
    }
    strat = (
        nt.Strategy("uni_and_ref_exclusion")
        .universe(exclude=("REF",), where=volume > 50.0)
        .weights(
            nt.when(close["REF"] > 0.0, (close / _SUM).cs.scale(gross=0.5)).otherwise(0.0),
            drift=0.05,
        )
        .watch(cs_sum=_SUM, cs_mean=_MEAN)
    )
    watched = nt.run(strat, data=data, timeframe="1h", capital=100_000.0).watched()
    ts_list = sorted(watched["ts_event"].unique().to_list())
    assert len(ts_list) == n_bars

    for bar_i, ts in enumerate(ts_list):
        rows = {
            r["symbol"]: (r["cs_sum"], r["cs_mean"])
            for r in watched.filter(pl.col("ts_event") == ts).to_dicts()
        }
        assert "REF" not in rows
        a_px, b_px, c_px = 10.0 + bar_i, 20.0 + bar_i, 300.0 + bar_i
        if bar_i in (2, 3):
            assert all(np.isnan(rows[s][0]) and np.isnan(rows[s][1]) for s in ("AAA", "BBB", "CCC"))
        elif bar_i < 6:
            exp_sum = a_px + b_px
            for sym in ("AAA", "BBB"):
                assert rows[sym] == pytest.approx((exp_sum, exp_sum / 2.0))
            assert np.isnan(rows["CCC"][0]) and np.isnan(rows["CCC"][1])
        else:
            exp_sum = a_px + b_px + c_px
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym] == pytest.approx((exp_sum, exp_sum / 3.0))


def test_cs_sum_and_mean_warmup_never_emits_zero_in_backtest() -> None:
    n_bars = 12
    data = {
        "BTC": _make_ohlcv_df(
            n_bars, [100.0 + i for i in range(n_bars)], liq_buy_usd=[1e6] * n_bars
        ),
        "ETH": _make_ohlcv_df(
            n_bars, [50.0 + i for i in range(n_bars)], liq_buy_usd=[1e6] * n_bars
        ),
    }
    liq_sum = nt.liq_buy_usd.sum(5).cs.sum()
    px_mean = nt.close.sma(5).cs.mean()
    false_trigger = liq_sum < 2_000_000.0

    strat = (
        nt.Strategy("warmup_guard")
        .long(enter=false_trigger, exit=nt.close < 0.0)
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=nt.close)
        .watch(liq_sum=liq_sum, px_mean=px_mean, trig=false_trigger)
    )
    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0)
    assert res.diagnose()["trade_count"] == 0

    watched = res.watched().sort(["ts_event", "symbol"])
    for bar_i, ts in enumerate(sorted(watched["ts_event"].unique().to_list())):
        sub = watched.filter(pl.col("ts_event") == ts)
        assert all(v is False for v in sub["trig"].to_list())
        if bar_i < 4:
            assert all(np.isnan(v) for v in sub["liq_sum"].to_list())
            assert all(np.isnan(v) for v in sub["px_mean"].to_list())
        else:
            assert all(v == pytest.approx(10_000_000.0) for v in sub["liq_sum"].to_list())


def test_e2e_mode_b_weights_with_cs_sum_and_mean() -> None:
    n_bars = 24
    idx = np.arange(n_bars, dtype=np.float64)
    data = {
        "AAA": _make_ohlcv_df(n_bars, 100.0 + 1.5 * idx, 500.0 + 20.0 * idx),
        "BBB": _make_ohlcv_df(n_bars, 80.0 + 0.5 * np.sin(idx), 300.0 + 10.0 * idx),
        "CCC": _make_ohlcv_df(n_bars, 60.0 + 2.0 * np.cos(idx / 3.0), 200.0 + 5.0 * idx),
    }
    raw_w = (volume / volume.cs.sum()) * ((close > _MEAN).as_float() * 2.0 - 1.0)
    strat = (
        nt.Strategy("mode_b_cs_agg")
        .weights(raw_w.cs.scale(gross=1.0, max_abs=0.6), drift=0.02)
        .watch(vol_sum=volume.cs.sum(), px_mean=_MEAN)
    )
    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0, venue="BINANCE_PERP")
    diag = res.diagnose()
    assert diag["strategy_name"] == "mode_b_cs_agg"
    assert float(diag["final_equity"]) > 0.0 and float(diag["turnover"]) > 0.0
    assert res.equity_curve().height == n_bars and res.trades().height >= 3

    watched = res.watched()
    row0 = watched.filter(pl.col("ts_event") == watched["ts_event"].min()).to_dicts()
    assert len(row0) == 3
    for r in row0:
        assert r["vol_sum"] == pytest.approx(1000.0)
        assert r["px_mean"] == pytest.approx((100.0 + 80.0 + 62.0) / 3.0)


def test_e2e_mode_a_short_liq_oi_ratio_max_slots_and_rank_by() -> None:
    n_bars = 26
    liq_a = [0.0] * 10 + [500_000.0] * 5 + [0.0] * 11
    liq_b = [0.0] * 10 + [100_000.0] * 5 + [0.0] * 11
    close_curve = [100.0] * 11 + [100.0 - 0.5 * (i - 10) for i in range(11, n_bars)]
    specs = (
        ("AAA", liq_a, 1e-4),
        ("BBB", liq_b, 2e-4),
        ("CCC", [0.0] * n_bars, 3e-4),
        ("DDD", [0.0] * n_bars, 4e-4),
    )
    data = {
        sym: _make_ohlcv_df(
            n_bars, close_curve, liq_buy_usd=liq, oi=[100_000.0] * n_bars, funding=[fr] * n_bars
        )
        for sym, liq, fr in specs
    }

    mkt_liq = nt.liq_buy_usd.sum(5).cs.sum()
    mkt_oi_usd = (nt.oi * nt.close).cs.sum()
    ratio = mkt_liq / mkt_oi_usd
    strat = (
        nt.Strategy("liq_cascade_short")
        .short(enter=ratio > 0.01, exit=ratio < 0.002)
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=nt.funding)
        .watch(mkt_liq=mkt_liq, mkt_oi_usd=mkt_oi_usd, ratio=ratio)
    )

    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0, venue="BINANCE_PERP")
    trades = res.trades()
    assert trades.height == 2
    assert sorted(iid.split(".", 1)[0] for iid in trades["instrument_id"].to_list()) == [
        "CCC-PERP",
        "DDD-PERP",
    ]
    assert all(side == "SELL" for side in trades["side"].to_list())
    ts_bar10_ns = int((_START + timedelta(hours=10)).timestamp() * 1_000_000_000)
    assert all(ts >= ts_bar10_ns for ts in trades["ts_opened"].to_list())

    watched = res.watched()
    ts_bar10 = sorted(watched["ts_event"].unique().to_list())[10]
    for r in watched.filter(pl.col("ts_event") == ts_bar10).to_dicts():
        assert r["mkt_liq"] == pytest.approx(600_000.0)
        assert r["mkt_oi_usd"] == pytest.approx(40_000_000.0)
        assert r["ratio"] == pytest.approx(0.015)


@pytest.mark.parametrize("mode", [StrategyMode.MODE_A, StrategyMode.MODE_B])
def test_cs_sum_and_mean_live_streaming_3way_parity(mode: StrategyMode) -> None:
    data = _make_parity_dataset(40)
    if mode is StrategyMode.MODE_A:
        mkt_liq = nt.liq_buy_usd.sum(5).cs.sum()
        mkt_oi = (nt.oi * nt.close).cs.sum()
        ratio = mkt_liq / mkt_oi
        strat = (
            nt.Strategy("cs_agg_parity_mode_a")
            .universe(where=volume > 50.0)
            .short(enter=ratio > 0.01, exit=ratio < 0.005)
            .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=nt.funding)
            .watch(mkt_liq=mkt_liq, mkt_oi=mkt_oi, px_mean=_MEAN)
        )
        warmup, restart = 8, 22
    else:
        strat = (
            nt.Strategy("cs_agg_parity_mode_b")
            .universe(where=volume > 50.0)
            .weights(((close - _MEAN) / _SUM).cs.scale(gross=1.0, max_abs=0.6), drift=0.05)
            .watch(cs_sum=_SUM, cs_mean=_MEAN)
        )
        warmup, restart = 6, 20

    report = verify_parity(
        strat,
        data=data,
        timeframe="1h",
        warmup_bars=warmup,
        restart_bar=restart,
        capital=100_000.0,
    )
    assert isinstance(report, ParityReport) and report.passed is True, report.summary()
    assert report.mode is mode
    assert report.max_abs_diff <= 1e-12 and report.mismatches == ()
    if mode is StrategyMode.MODE_A:
        assert report.batch_trades == report.hydrated_trades >= 1


def test_cs_sum_and_mean_precompute_vs_step_exactness_with_ref_and_mask() -> None:
    n_bars = 40
    strat_ref = (
        nt.Strategy("cs_agg_tape_parity")
        .universe(exclude=("REF",), where=volume > 50.0)
        .weights(
            nt.when(close["REF"] > 0.0, ((close - _MEAN) / _SUM).cs.scale(gross=1.0)).otherwise(
                0.0
            ),
            drift=0.05,
        )
        .watch(cs_sum=_SUM, cs_mean=_MEAN)
    )
    plan = strat_ref.inspect(
        instruments={s: f"{s}.BINANCE" for s in ("AAA", "BBB", "CCC", "REF")},
        timeframe="1h",
    )
    tape_pre, tape_step = _compile_tape(plan), _compile_tape(plan)
    tape_step.reset()

    n_all, n_trad = len(tape_pre.all_symbols), tape_pre.num_tradable
    assert n_trad == 3 and n_all == 4
    ts_ns = np.array(
        [int((_START + timedelta(hours=i)).timestamp() * 1_000_000_000) for i in range(n_bars)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(99)
    quantized: dict[tuple[str, str], tuple[Any, ...]] = {}
    ohlcv_all = np.zeros((n_bars, n_all, 5), dtype=np.float64)
    for s_idx, sym in enumerate(tape_pre.all_symbols):
        base_px = 1_000_000.0 if sym == "REF" else 50.0 + 10.0 * s_idx
        c_arr = base_px + rng.normal(0.0, 2.0, size=n_bars)
        v_arr = np.array(
            [
                10_000.0 if sym == "REF" else (10.0 if (t + s_idx) % 5 == 0 else 100.0)
                for t in range(n_bars)
            ],
            dtype=np.float64,
        )
        if sym != "REF":
            v_arr[0] = 10.0  # Bar 0: all tradable lanes fail universe(where) -> NaN
        o_arr, h_arr, l_arr = c_arr.copy(), c_arr + 1.0, c_arr - 1.0
        ohlcv_all[:, s_idx, :] = np.column_stack((o_arr, h_arr, l_arr, c_arr, v_arr))
        quantized[(sym, "1h")] = (ts_ns, o_arr, h_arr, l_arr, c_arr, v_arr, {})

    sum_slot, mean_slot = plan.watch_slots["cs_sum"], plan.watch_slots["cs_mean"]
    pre_res = precompute_backtest_tape(
        plan=plan,
        tape=tape_pre,
        quantized_ohlcv_by_sym_tf=quantized,
        missing_bar="ffill",
        ffill_limit=None,
        is_live=False,
        needed_f={sum_slot, mean_slot},
        needed_b=set(),
        watch_items=(),
        watched_cols={},
        has_portfolio_model=False,
    )
    assert pre_res is not None
    pre_state, _ = pre_res

    assert tape_step.fbuf.shape[1] == n_trad
    sub_base = tape_step.sub_tapes[tape_step.base_tf_idx]
    active_all = np.ones(n_all, dtype=np.bool_)
    for t in range(n_bars):
        tape_step.ts_box[0] = int(ts_ns[t])
        sub_base.step(tape_step.fbuf, tape_step.bbuf, ohlcv_all[t], active_all)
        step_sum = tape_step.fbuf[sum_slot, :n_trad]
        step_mean = tape_step.fbuf[mean_slot, :n_trad]
        np.testing.assert_allclose(
            pre_state.fslots[sum_slot][t], step_sum, equal_nan=True, rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            pre_state.fslots[mean_slot][t], step_mean, equal_nan=True, rtol=1e-13, atol=1e-13
        )
        if t == 0:
            assert np.all(np.isnan(step_sum)) and np.all(np.isnan(step_mean))
        else:
            assert np.all(step_sum[np.isfinite(step_sum)] < 10_000.0)


def test_cs_sum_and_mean_nulls_overflow_and_views() -> None:
    # 1. Polars 1D/2D & object-dtype masks containing nulls, None, float/np/Decimal NaN
    pl_vals_1d, pl_mask_1d = pl.Series([10.0, None, 30.0]), pl.Series([True, True, None])
    for node in (_SUM, _MEAN):
        np.testing.assert_allclose(
            eval_cs_op(node, cast("Any", pl_vals_1d), cast("Any", pl_mask_1d)),
            [10.0, 10.0, np.nan],
            equal_nan=True,
        )

    pl_vals_2d = pl.DataFrame({"a": [2.0, None], "b": [500.0, None], "c": [6.0, None]})
    pl_mask_2d = pl.DataFrame({"a": [True, True], "b": [None, None], "c": [True, True]})
    for node, v in ((_SUM, 8.0), (_MEAN, 4.0)):
        np.testing.assert_allclose(
            eval_cs_op_2d(node, cast("Any", pl_vals_2d), cast("Any", pl_mask_2d)),
            [[v, np.nan, v], [np.nan, np.nan, np.nan]],
            equal_nan=True,
        )

    obj_mask = np.array(
        [True, float("nan"), np.float32("nan"), decimal.Decimal("NaN"), None, False], dtype=object
    )
    obj_vals = np.array([12.0, 100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float64)
    exp_obj = [12.0, np.nan, np.nan, np.nan, np.nan, np.nan]
    np.testing.assert_allclose(eval_cs_op(_SUM, obj_vals, obj_mask), exp_obj, equal_nan=True)
    np.testing.assert_allclose(
        eval_cs_op_2d(_SUM, obj_vals[None, :], obj_mask[None, :]), [exp_obj], equal_nan=True
    )

    # 2. Extreme float64 overflow recovery & 1D/2D parity with zero RuntimeWarnings under -Werror
    huge_same = np.array([[1e308, 1e308]], dtype=np.float64)
    huge_opp = np.array([[1e308, -1e308]], dtype=np.float64)
    huge_cancel = np.array([[1e308, 1e308, -1e308, 999.0]], dtype=np.float64)
    huge_mask = np.array([[True, True, True, False]], dtype=np.bool_)
    overflow_cases: tuple[tuple[CsExpr[float], np.ndarray, np.ndarray | None, list[float]], ...] = (
        (_MEAN, huge_same, None, [1e308, 1e308]),
        (close.cs.demean(), huge_same, None, [0.0, 0.0]),
        (close.cs.zscore(), huge_opp, None, [0.0, 0.0]),
        (close.cs.scale(1.0), huge_same, None, [0.0, 0.0]),
        (_SUM, huge_same, None, [np.inf, np.inf]),
        (_SUM, huge_cancel, huge_mask, [1e308, 1e308, 1e308, np.nan]),
        (_MEAN, huge_cancel, huge_mask, [1e308 / 3.0, 1e308 / 3.0, 1e308 / 3.0, np.nan]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for node, mat, m_2d, exp in overflow_cases:
            r_1d = eval_cs_op(node, mat[0], None if m_2d is None else m_2d[0])
            r_2d = eval_cs_op_2d(node, mat, m_2d)
            np.testing.assert_allclose(r_1d, exp, equal_nan=True)
            np.testing.assert_allclose(r_2d, [exp], equal_nan=True)

    # 3. Read-only strided Fortran-contiguous views + caller input immutability
    base_2d = np.asfortranarray(
        np.array([[1.0, 99.0, 3.0, 88.0, 5.0], [np.nan, 0.0, np.nan, 0.0, np.nan]])
    )
    strided_2d = base_2d[:, ::2]
    strided_mask = np.array([[True, False, True], [True, True, True]], dtype=np.bool_)
    strided_2d.flags.writeable = False
    strided_mask.flags.writeable = False
    snap_vals, snap_mask = strided_2d.copy(), strided_mask.copy()

    for node, exp_row0 in ((_SUM, [6.0, np.nan, 6.0]), (_MEAN, [3.0, np.nan, 3.0])):
        res_2d = eval_cs_op_2d(node, strided_2d, strided_mask)
        res_1d_0 = eval_cs_op(node, strided_2d[0], strided_mask[0])
        res_1d_1 = eval_cs_op(node, strided_2d[1], strided_mask[1])
        assert res_2d.flags.writeable and res_1d_0.flags.writeable
        np.testing.assert_allclose(res_2d[0], exp_row0, equal_nan=True)
        np.testing.assert_allclose(res_1d_0, exp_row0, equal_nan=True)
        assert np.all(np.isnan(res_2d[1])) and np.all(np.isnan(res_1d_1))

    np.testing.assert_array_equal(strided_2d, snap_vals)
    np.testing.assert_array_equal(strided_mask, snap_mask)


@pytest.mark.parametrize(
    ("fn", "node", "vals", "mask", "match"),
    [
        (eval_cs_op, _SUM, np.ones((2, 2)), None, "1D"),
        (eval_cs_op, _MEAN, np.ones(3), np.ones(2, dtype=np.bool_), "shape"),
        (eval_cs_op_2d, _SUM, np.ones(3), None, "2D"),
        (eval_cs_op_2d, _MEAN, np.empty((0, 4)), np.empty((0, 3), dtype=np.bool_), "shape"),
    ],
)
def test_cs_sum_and_mean_shape_validation(
    fn: Any,
    node: CsExpr[float],
    vals: np.ndarray,
    mask: np.ndarray | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fn(node, vals, mask)


def test_cs_sum_and_mean_dsl_compositions_chaining_and_htf() -> None:
    n_bars = 24
    idx = np.arange(n_bars, dtype=np.float64)
    # Bar 4 has identical prices across symbols -> centered == 0.0 -> abs().cs.sum() == 0.0
    data = {
        "AAA": _make_ohlcv_df(
            n_bars, np.where(idx == 4, 100.0, 100.0 + 2.0 * idx), [300.0] * n_bars
        ),
        "BBB": _make_ohlcv_df(
            n_bars, np.where(idx == 4, 100.0, 90.0 + 1.0 * idx), [250.0] * n_bars
        ),
        "CCC": _make_ohlcv_df(
            n_bars,
            np.where(idx == 4, 100.0, 80.0 + 0.5 * idx),
            [10.0 if i in (8, 9) else 200.0 for i in range(n_bars)],
        ),
    }

    centered = close - _MEAN
    l1_weights = centered / centered.abs().cs.sum()
    strat = (
        nt.Strategy("cs_agg_compositions")
        .universe(where=volume > 50.0)
        .weights(nt.when(l1_weights.abs() >= 0.0, l1_weights).otherwise(0.0), drift=0.02)
        .watch(
            centered=centered,
            demeaned=close.cs.demean(),
            l1_w=l1_weights,
            active_cnt=as_expr(1.0).cs.sum(),
            breadth=(close > close.sma(3)).as_float().cs.mean(),
            demean_sum=close.cs.demean().cs.sum(),
            sum_zscore=_SUM.cs.zscore(),
            htf_cs_mean=close.tf("4h").cs.mean(),
            cs_sum_htf=_SUM.tf("4h"),
        )
    )

    watched = nt.run(strat, data=data, timeframe="1h", capital=100_000.0).watched()
    ts_list = sorted(watched["ts_event"].unique().to_list())
    assert len(ts_list) == n_bars

    for bar_i, ts in enumerate(ts_list):
        rows = {r["symbol"]: r for r in watched.filter(pl.col("ts_event") == ts).to_dicts()}
        for sym in ("AAA", "BBB", "CCC"):
            np.testing.assert_allclose(
                rows[sym]["centered"], rows[sym]["demeaned"], equal_nan=True, rtol=1e-13, atol=1e-13
            )
        if bar_i in (8, 9):
            assert rows["AAA"]["active_cnt"] == pytest.approx(2.0)
            assert rows["BBB"]["active_cnt"] == pytest.approx(2.0)
            assert np.isnan(rows["CCC"]["active_cnt"]) and np.isnan(rows["CCC"]["l1_w"])
            assert abs(rows["AAA"]["l1_w"]) + abs(rows["BBB"]["l1_w"]) == pytest.approx(1.0)
        elif bar_i == 4:
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym]["active_cnt"] == pytest.approx(3.0)
                assert np.isnan(rows[sym]["l1_w"])
        else:
            assert sum(abs(rows[s]["l1_w"]) for s in ("AAA", "BBB", "CCC")) == pytest.approx(1.0)
            assert sum(rows[s]["l1_w"] for s in ("AAA", "BBB", "CCC")) == pytest.approx(
                0.0, abs=1e-14
            )
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym]["active_cnt"] == pytest.approx(3.0)
                assert rows[sym]["demean_sum"] == pytest.approx(0.0, abs=1e-12)
                assert rows[sym]["sum_zscore"] == pytest.approx(0.0, abs=1e-15)
                if bar_i >= 2:
                    assert 0.0 <= rows[sym]["breadth"] <= 1.0

    report = verify_parity(
        strat, data=data, timeframe="1h", warmup_bars=6, restart_bar=14, capital=100_000.0
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12
