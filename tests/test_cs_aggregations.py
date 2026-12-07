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


def _make_ohlcv_df(
    n_bars: int,
    *,
    close_vals: list[float] | np.ndarray,
    vol_vals: list[float] | np.ndarray | None = None,
    liq_buy_vals: list[float] | np.ndarray | None = None,
    oi_vals: list[float] | np.ndarray | None = None,
    funding_vals: list[float] | np.ndarray | None = None,
    step_hours: int = 1,
) -> pl.DataFrame:
    ts = [_START + timedelta(hours=i * step_hours) for i in range(n_bars)]
    c = np.asarray(close_vals, dtype=np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + 0.5
    lo = np.maximum(0.01, np.minimum(o, c) - 0.5)
    v = (
        np.full(n_bars, 1000.0, dtype=np.float64)
        if vol_vals is None
        else np.asarray(vol_vals, dtype=np.float64)
    )
    cols: dict[str, Any] = {
        "timestamp": ts,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": v,
    }
    if liq_buy_vals is not None:
        cols["liq_buy_usd"] = np.asarray(liq_buy_vals, dtype=np.float64)
    if oi_vals is not None:
        cols["oi"] = np.asarray(oi_vals, dtype=np.float64)
    if funding_vals is not None:
        cols["funding"] = np.asarray(funding_vals, dtype=np.float64)
    return pl.DataFrame(cols)


def test_cs_sum_and_mean_ast_dtype_cse_and_chaining() -> None:
    s_expr = close.cs.sum()
    m_expr = close.cs.mean()

    assert CsOp.SUM == "sum"
    assert CsOp.MEAN == "mean"
    assert isinstance(s_expr, CsExpr) and s_expr.op is CsOp.SUM
    assert isinstance(m_expr, CsExpr) and m_expr.op is CsOp.MEAN
    assert s_expr.dtype is ExprDType.FLOAT
    assert m_expr.dtype is ExprDType.FLOAT
    assert s_expr.is_cs_node() is True
    assert m_expr.is_cs_node() is True
    assert s_expr.has_cs_node() is True
    assert m_expr.has_cs_node() is True
    assert s_expr.children() == (close,)
    assert m_expr.children() == (close,)

    # CSE deduplication, unused-parameter canonicalization & structural distinction
    s_dup = close.cs.sum()
    m_dup = close.cs.mean()
    s_direct = CsExpr(CsOp.SUM, close, pct=False, p=0.1, k=9, gross=2.5, max_abs=0.4)
    m_direct = CsExpr(CsOp.MEAN, close, pct=False, p=0.2, k=4, gross=3.0, max_abs=0.5)
    assert s_expr.structural_eq(s_dup)
    assert s_expr.structural_eq(s_direct)
    assert m_expr.structural_eq(m_dup)
    assert m_expr.structural_eq(m_direct)
    assert not s_expr.structural_eq(m_expr)
    assert not s_expr.structural_eq(close.cs.demean())
    assert hash(s_expr) == hash(s_dup) == hash(s_direct)
    assert hash(m_expr) == hash(m_dup) == hash(m_direct)
    assert "CsOp.SUM" in repr(s_expr) or "'sum'" in repr(s_expr)
    assert "CsOp.MEAN" in repr(m_expr) or "'mean'" in repr(m_expr)

    # DSL == / != build BinaryExpr nodes and forbid truthiness coercion
    eq_expr = s_expr == m_expr
    ne_expr = s_expr != m_expr
    assert isinstance(eq_expr, BinaryExpr) and eq_expr.op is BinaryOp.EQ
    assert isinstance(ne_expr, BinaryExpr) and ne_expr.op is BinaryOp.NE
    with pytest.raises(TypeError):
        bool(eq_expr)

    # Warmup & symbol rebinding
    assert s_expr.intrinsic_warmup() == 0
    assert m_expr.intrinsic_warmup() == 0
    rebound = (close / close["BTCUSDT"]).cs.mean().on("ETHUSDT")
    assert rebound.has_unbound_leaves() is False
    assert rebound.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})

    keys = {
        ScopedExprKey.of(s_expr),
        ScopedExprKey.of(s_dup),
        ScopedExprKey.of(s_direct),
        ScopedExprKey.of(m_expr),
        ScopedExprKey.of(m_dup),
        ScopedExprKey.of(m_direct),
        ScopedExprKey.of(s_expr, tf_scope="4h"),
    }
    assert len(keys) == 3

    # Composing with streams, rolling ops, and comparisons
    ratio = nt.liq_buy_usd.sum(5).cs.sum() / (nt.oi * nt.close).cs.sum()
    assert ratio.dtype is ExprDType.FLOAT
    assert ratio.has_cs_node() is True
    assert (ratio > 0.01).dtype is ExprDType.BOOL

    # Reject non-float operands
    with pytest.raises(InvalidExprError):
        _ = (close > 0).cs
    with pytest.raises(InvalidExprError):
        CsExpr(CsOp.SUM, cast("Any", close > 0))
    with pytest.raises(InvalidExprError):
        CsExpr(CsOp.MEAN, cast("Any", close > 0))


def test_cs_sum_and_mean_1d_edge_cases() -> None:
    sum_node = close.cs.sum()
    mean_node = close.cs.mean()

    # Basic finite vector
    vals = np.array([2.0, 4.0, 6.0], dtype=np.float64)
    np.testing.assert_allclose(eval_cs_op(sum_node, vals), [12.0, 12.0, 12.0])
    np.testing.assert_allclose(eval_cs_op(mean_node, vals), [4.0, 4.0, 4.0])

    # Negative and zero values cancelling to exact 0.0 must emit 0.0 (NOT NaN)
    cancel = np.array([-5.0, 5.0, 0.0], dtype=np.float64)
    np.testing.assert_array_equal(eval_cs_op(sum_node, cancel), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(eval_cs_op(mean_node, cancel), [0.0, 0.0, 0.0])

    # All-NaN warmup MUST emit NaN (NEVER 0.0 -> prevents false `< threshold` triggers)
    all_nan = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    s_nan = eval_cs_op(sum_node, all_nan)
    m_nan = eval_cs_op(mean_node, all_nan)
    assert np.all(np.isnan(s_nan))
    assert np.all(np.isnan(m_nan))
    assert not np.any(s_nan < 2_000_000.0)
    assert not np.any(m_nan < 2_000_000.0)

    # All-masked-out or only-finite-lane-masked-out -> all NaN
    assert np.all(np.isnan(eval_cs_op(sum_node, vals, np.array([False, False, False]))))
    assert np.all(np.isnan(eval_cs_op(mean_node, vals, np.array([False, False, False]))))
    only_masked = np.array([10.0, np.nan], dtype=np.float64)
    only_masked_u = np.array([False, True], dtype=np.bool_)
    assert np.all(np.isnan(eval_cs_op(sum_node, only_masked, only_masked_u)))
    assert np.all(np.isnan(eval_cs_op(mean_node, only_masked, only_masked_u)))

    # Partial NaN + masked-out lane:
    # - Masked lane (index 4) does NOT contribute and receives NaN.
    # - Active NaN lane (index 2) does not dilute mean and receives the universe aggregate.
    partial = np.array([10.0, 20.0, np.nan, 30.0, 999.0], dtype=np.float64)
    mask = np.array([True, True, True, True, False], dtype=np.bool_)
    s_part = eval_cs_op(sum_node, partial, mask)
    m_part = eval_cs_op(mean_node, partial, mask)
    np.testing.assert_allclose(s_part[:4], [60.0, 60.0, 60.0, 60.0])
    assert np.isnan(s_part[4])
    np.testing.assert_allclose(m_part[:4], [20.0, 20.0, 20.0, 20.0])
    assert np.isnan(m_part[4])

    # Algebraic consistency: `x - x.cs.mean()` matches `x.cs.demean()` on finite/NaN/masked lanes.
    dm = eval_cs_op(close.cs.demean(), partial, mask)
    np.testing.assert_allclose(partial - m_part, dm, equal_nan=True)

    # Single finite active symbol
    single = np.array([42.0, np.nan, 100.0], dtype=np.float64)
    single_mask = np.array([True, True, False], dtype=np.bool_)
    np.testing.assert_allclose(
        eval_cs_op(sum_node, single, single_mask), [42.0, 42.0, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        eval_cs_op(mean_node, single, single_mask), [42.0, 42.0, np.nan], equal_nan=True
    )

    # Non-finite (+/-inf) lanes are ignored in aggregation; all non-finite yields all NaN
    with_inf = np.array([10.0, 20.0, np.inf, -np.inf, 999.0], dtype=np.float64)
    inf_mask = np.array([True, True, True, True, False], dtype=np.bool_)
    np.testing.assert_allclose(
        eval_cs_op(sum_node, with_inf, inf_mask),
        [30.0, 30.0, 30.0, 30.0, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        eval_cs_op(mean_node, with_inf, inf_mask),
        [15.0, 15.0, 15.0, 15.0, np.nan],
        equal_nan=True,
    )
    all_nonfinite = np.array([np.inf, -np.inf, np.nan], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isnan(eval_cs_op(sum_node, all_nonfinite)))
        assert np.all(np.isnan(eval_cs_op(mean_node, all_nonfinite)))

    # Empty arrays (1D & 2D)
    empty_1d = np.array([], dtype=np.float64)
    for node in (sum_node, mean_node):
        assert eval_cs_op(node, empty_1d).shape == (0,)
        assert eval_cs_op(node, empty_1d, np.array([], dtype=np.bool_)).shape == (0,)
        assert eval_cs_op_2d(node, np.empty((0, 4), dtype=np.float64)).shape == (0, 4)
        assert eval_cs_op_2d(node, np.empty((4, 0), dtype=np.float64)).shape == (4, 0)

    # Non-ndarray bool mask sequence
    np.testing.assert_allclose(
        eval_cs_op(sum_node, np.array([1.0, 2.0, 3.0]), cast("Any", [True, False, True])),
        [4.0, np.nan, 4.0],
        equal_nan=True,
    )


def test_cs_sum_and_mean_1d_vs_2d_exact_parity() -> None:
    rng = np.random.default_rng(2025)
    t_len, n_cols = 40, 10
    vals = rng.normal(loc=0.0, scale=25.0, size=(t_len, n_cols))
    mask = rng.random((t_len, n_cols)) > 0.2

    # Inject adversarial edge-case rows
    vals[0, :] = np.nan  # all-NaN warmup row
    vals[1, :] = [np.inf, -np.inf, np.nan, np.nan, np.inf, -np.inf, np.nan, np.nan, np.inf, -np.inf]
    mask[2, :] = False  # all-masked-out row
    vals[3, :] = np.nan
    vals[3, 4] = 17.25
    mask[3, :] = True  # single finite active lane
    vals[4, :] = np.nan
    vals[4, 2] = 99.0
    mask[4, :] = True
    mask[4, 2] = False  # only finite value is masked out -> all NaN
    vals[5, :] = [-5.0, 5.0, 0.0, 0.0, -3.0, 3.0, np.nan, np.inf, -np.inf, 100.0]
    mask[5, :] = [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]  # exact zero sum/mean
    vals[6, [1, 3, 7]] = np.nan
    vals[6, [2, 8]] = [np.inf, -np.inf]
    vals[7, :] = -10.0  # all negative

    for node in (close.cs.sum(), close.cs.mean()):
        # With dynamic universe mask
        out_2d = eval_cs_op_2d(node, vals, mask)
        assert out_2d.shape == (t_len, n_cols)
        assert out_2d.dtype == np.float64
        assert out_2d.flags.writeable
        for r in range(t_len):
            out_1d = eval_cs_op(node, vals[r], mask[r])
            np.testing.assert_allclose(out_2d[r], out_1d, equal_nan=True, rtol=1e-13, atol=1e-13)

        # Without universe mask (mask_2d=None), strictly zero RuntimeWarnings under -Werror
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out_2d_nomask = eval_cs_op_2d(node, vals, None)
            assert out_2d_nomask.flags.writeable
            for r in range(t_len):
                out_1d_nomask = eval_cs_op(node, vals[r], None)
                np.testing.assert_allclose(
                    out_2d_nomask[r],
                    out_1d_nomask,
                    equal_nan=True,
                    rtol=1e-13,
                    atol=1e-13,
                )


def test_cs_sum_and_mean_universe_where_and_reference_only_exclusion() -> None:
    n_bars = 12
    # AAA, BBB always pass `volume > 50` except bars 2..3 (all fail).
    # CCC fails `volume > 50` on bars 0..5, passes on bars 6..11.
    # REF has huge price 1_000_000.0 and is reference_only -> MUST NEVER leak into cs.sum/cs.mean!
    vol_a = [100.0 if i not in (2, 3) else 10.0 for i in range(n_bars)]
    vol_b = [100.0 if i not in (2, 3) else 10.0 for i in range(n_bars)]
    vol_c = [10.0 if i < 6 else 100.0 for i in range(n_bars)]

    data = {
        "AAA": _make_ohlcv_df(n_bars, close_vals=[10.0 + i for i in range(n_bars)], vol_vals=vol_a),
        "BBB": _make_ohlcv_df(n_bars, close_vals=[20.0 + i for i in range(n_bars)], vol_vals=vol_b),
        "CCC": _make_ohlcv_df(
            n_bars, close_vals=[300.0 + i for i in range(n_bars)], vol_vals=vol_c
        ),
        "REF": _make_ohlcv_df(
            n_bars, close_vals=[1_000_000.0] * n_bars, vol_vals=[10_000.0] * n_bars
        ),
    }

    strat = (
        nt.Strategy("uni_and_ref_exclusion")
        .universe(exclude=("REF",), where=volume > 50.0)
        .weights(
            nt.when(close["REF"] > 0.0, (close / close.cs.sum()).cs.scale(gross=0.5)).otherwise(
                0.0
            ),
            drift=0.05,
        )
        .watch(cs_sum=close.cs.sum(), cs_mean=close.cs.mean())
    )

    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0)
    watched = res.watched()
    ts_list = sorted(watched["ts_event"].unique().to_list())
    assert len(ts_list) == n_bars

    for bar_i, ts in enumerate(ts_list):
        rows = {
            r["symbol"]: (r["cs_sum"], r["cs_mean"])
            for r in watched.filter(pl.col("ts_event") == ts).to_dicts()
        }
        assert "REF" not in rows
        a_px = 10.0 + bar_i
        b_px = 20.0 + bar_i
        c_px = 300.0 + bar_i
        if bar_i in (2, 3):
            # Zero active tradable symbols pass universe(where=...) -> all NaN (never 0.0)
            for sym in ("AAA", "BBB", "CCC"):
                assert np.isnan(rows[sym][0])
                assert np.isnan(rows[sym][1])
        elif bar_i < 6:
            # Only AAA & BBB active; CCC masked out -> NaN; REF excluded
            exp_sum = a_px + b_px
            exp_mean = exp_sum / 2.0
            for sym in ("AAA", "BBB"):
                assert rows[sym][0] == pytest.approx(exp_sum)
                assert rows[sym][1] == pytest.approx(exp_mean)
            assert np.isnan(rows["CCC"][0])
            assert np.isnan(rows["CCC"][1])
        else:
            # AAA, BBB, CCC all active; REF still excluded
            exp_sum = a_px + b_px + c_px
            exp_mean = exp_sum / 3.0
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym][0] == pytest.approx(exp_sum)
                assert rows[sym][1] == pytest.approx(exp_mean)


def test_cs_sum_and_mean_warmup_never_emits_zero_in_backtest() -> None:
    n_bars = 12
    data = {
        "BTC": _make_ohlcv_df(
            n_bars,
            close_vals=[100.0 + i for i in range(n_bars)],
            liq_buy_vals=[1_000_000.0] * n_bars,
        ),
        "ETH": _make_ohlcv_df(
            n_bars,
            close_vals=[50.0 + i for i in range(n_bars)],
            liq_buy_vals=[1_000_000.0] * n_bars,
        ),
    }

    liq_sum = nt.liq_buy_usd.sum(5).cs.sum()
    px_mean = nt.close.sma(5).cs.mean()
    # Real rolling sum(5).cs.sum() is 10_000_000 >= 2_000_000; if warmup emitted 0.0 this fires!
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
    ts_list = sorted(watched["ts_event"].unique().to_list())
    for bar_i, ts in enumerate(ts_list):
        sub = watched.filter(pl.col("ts_event") == ts)
        if bar_i < 4:
            assert all(np.isnan(v) for v in sub["liq_sum"].to_list())
            assert all(np.isnan(v) for v in sub["px_mean"].to_list())
            assert all(v is False for v in sub["trig"].to_list())
        else:
            assert all(v == pytest.approx(10_000_000.0) for v in sub["liq_sum"].to_list())
            assert all(v is False for v in sub["trig"].to_list())


def test_e2e_mode_b_weights_with_cs_sum_and_mean() -> None:
    n_bars = 24
    idx = np.arange(n_bars, dtype=np.float64)
    data = {
        "AAA": _make_ohlcv_df(n_bars, close_vals=100.0 + 1.5 * idx, vol_vals=500.0 + 20.0 * idx),
        "BBB": _make_ohlcv_df(
            n_bars, close_vals=80.0 + 0.5 * np.sin(idx), vol_vals=300.0 + 10.0 * idx
        ),
        "CCC": _make_ohlcv_df(
            n_bars, close_vals=60.0 + 2.0 * np.cos(idx / 3.0), vol_vals=200.0 + 5.0 * idx
        ),
    }

    vol_share = volume / volume.cs.sum()
    above_mean = (close > close.cs.mean()).as_float()
    raw_w = vol_share * (above_mean * 2.0 - 1.0)
    weights = raw_w.cs.scale(gross=1.0, max_abs=0.6)

    strat = (
        nt.Strategy("mode_b_cs_agg")
        .weights(weights, drift=0.02)
        .watch(vol_sum=volume.cs.sum(), px_mean=close.cs.mean())
    )

    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0, venue="BINANCE_PERP")
    diag = res.diagnose()
    assert diag["strategy_name"] == "mode_b_cs_agg"
    assert float(diag["final_equity"]) > 0.0
    assert res.equity_curve().height == n_bars
    assert float(diag["turnover"]) > 0.0
    assert res.trades().height >= 3

    watched = res.watched()
    ts0 = watched["ts_event"].min()
    row0 = watched.filter(pl.col("ts_event") == ts0).to_dicts()
    assert len(row0) == 3
    for r in row0:
        assert r["vol_sum"] == pytest.approx(1000.0)
        assert r["px_mean"] == pytest.approx((100.0 + 80.0 + 62.0) / 3.0)


def test_e2e_mode_a_short_liq_oi_ratio_max_slots_and_rank_by() -> None:
    n_bars = 26
    # Bars 0..3: warmup for rolling_sum(5) -> NaN -> no entry
    # Bars 4..9: tiny liq -> ratio << 0.01 -> no entry
    # Bars 10..14: liquidation cascade on AAA & BBB pushes ratio > 0.01 -> short top 2 (DDD, CCC)
    # Bars 15..25: zero liq -> rolling_sum(5) drops to 0 by bar 19 -> ratio < 0.002 -> exit shorts
    liq_a = [0.0] * 10 + [500_000.0] * 5 + [0.0] * 11
    liq_b = [0.0] * 10 + [100_000.0] * 5 + [0.0] * 11
    liq_c = [0.0] * n_bars
    liq_d = [0.0] * n_bars

    # Total OI USD across 4 symbols = 4 * (100_000 * 100) = 40_000_000
    # At bar 10, 5-bar sum = 600_000 -> ratio = 600_000 / 40_000_000 = 0.015 > 0.01!
    close_curve = [100.0] * 11 + [100.0 - 0.5 * (i - 10) for i in range(11, n_bars)]
    data = {
        "AAA": _make_ohlcv_df(
            n_bars,
            close_vals=close_curve,
            liq_buy_vals=liq_a,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0001] * n_bars,
        ),
        "BBB": _make_ohlcv_df(
            n_bars,
            close_vals=close_curve,
            liq_buy_vals=liq_b,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0002] * n_bars,
        ),
        "CCC": _make_ohlcv_df(
            n_bars,
            close_vals=close_curve,
            liq_buy_vals=liq_c,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0003] * n_bars,
        ),
        "DDD": _make_ohlcv_df(
            n_bars,
            close_vals=close_curve,
            liq_buy_vals=liq_d,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0004] * n_bars,
        ),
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
    traded_syms = sorted(iid.split(".", 1)[0] for iid in trades["instrument_id"].to_list())
    # Top 2 by funding are CCC (0.0003) and DDD (0.0004)
    assert traded_syms == ["CCC-PERP", "DDD-PERP"]
    assert all(side == "SELL" for side in trades["side"].to_list())
    # All trades entered at/after bar 10 (never during warmup bars 0..3)
    ts_bar10_ns = int((_START + timedelta(hours=10)).timestamp() * 1_000_000_000)
    assert all(ts >= ts_bar10_ns for ts in trades["ts_opened"].to_list())

    # Verify watched market-wide aggregates on bar 10
    watched = res.watched()
    ts_list = sorted(watched["ts_event"].unique().to_list())
    bar10_rows = watched.filter(pl.col("ts_event") == ts_list[10]).to_dicts()
    for r in bar10_rows:
        assert r["mkt_liq"] == pytest.approx(600_000.0)
        assert r["mkt_oi_usd"] == pytest.approx(40_000_000.0)
        assert r["ratio"] == pytest.approx(0.015)


def test_cs_sum_and_mean_live_streaming_parity_and_precompute_step_exactness() -> None:
    n_bars = 40
    idx = np.arange(n_bars, dtype=np.float64)
    liq_a = [0.0 if (i % 10) < 6 else 400_000.0 for i in range(n_bars)]
    liq_b = [0.0 if (i % 10) < 6 else 250_000.0 for i in range(n_bars)]
    liq_c = [0.0] * n_bars
    vol_c = [10.0 if (i % 7) == 0 else 500.0 for i in range(n_bars)]

    data = {
        "AAA": _make_ohlcv_df(
            n_bars,
            close_vals=100.0 + 2.0 * np.sin(idx / 4.0),
            vol_vals=[500.0] * n_bars,
            liq_buy_vals=liq_a,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0001] * n_bars,
        ),
        "BBB": _make_ohlcv_df(
            n_bars,
            close_vals=80.0 + 1.5 * np.cos(idx / 5.0),
            vol_vals=[500.0] * n_bars,
            liq_buy_vals=liq_b,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0003] * n_bars,
        ),
        "CCC": _make_ohlcv_df(
            n_bars,
            close_vals=60.0 + 1.0 * np.sin(idx / 3.0),
            vol_vals=vol_c,
            liq_buy_vals=liq_c,
            oi_vals=[100_000.0] * n_bars,
            funding_vals=[0.0005] * n_bars,
        ),
    }

    # 1. Mode A 3-way parity (batch backtest vs live-hydrated vs restarted)
    mkt_liq = nt.liq_buy_usd.sum(5).cs.sum()
    mkt_oi = (nt.oi * nt.close).cs.sum()
    px_mean = nt.close.cs.mean()
    ratio = mkt_liq / mkt_oi

    strat_a = (
        nt.Strategy("cs_agg_parity_mode_a")
        .universe(where=volume > 50.0)
        .short(enter=ratio > 0.01, exit=ratio < 0.005)
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=nt.funding)
        .watch(mkt_liq=mkt_liq, mkt_oi=mkt_oi, px_mean=px_mean)
    )

    report_a = verify_parity(
        strat_a,
        data=data,
        timeframe="1h",
        warmup_bars=8,
        restart_bar=22,
        capital=100_000.0,
    )
    assert isinstance(report_a, ParityReport)
    assert report_a.passed is True, report_a.summary()
    assert report_a.mode is StrategyMode.MODE_A
    assert report_a.max_abs_diff <= 1e-12
    assert report_a.mismatches == ()
    assert report_a.batch_trades == report_a.hydrated_trades
    assert report_a.batch_trades >= 1

    # 2. Mode B 3-way parity
    strat_b = (
        nt.Strategy("cs_agg_parity_mode_b")
        .universe(where=volume > 50.0)
        .weights(
            ((close - close.cs.mean()) / close.cs.sum()).cs.scale(gross=1.0, max_abs=0.6),
            drift=0.05,
        )
        .watch(cs_sum=close.cs.sum(), cs_mean=close.cs.mean())
    )
    report_b = verify_parity(
        strat_b,
        data=data,
        timeframe="1h",
        warmup_bars=6,
        restart_bar=20,
        capital=100_000.0,
    )
    assert report_b.passed is True, report_b.summary()
    assert report_b.mode is StrategyMode.MODE_B
    assert report_b.max_abs_diff <= 1e-12
    assert report_b.mismatches == ()

    # 3. Direct 2D precompute vs 1D step-by-step parity with dynamic mask & reference_only
    strat_ref = (
        nt.Strategy("cs_agg_tape_parity")
        .universe(exclude=("REF",), where=volume > 50.0)
        .weights(
            nt.when(
                close["REF"] > 0.0,
                ((close - close.cs.mean()) / close.cs.sum()).cs.scale(gross=1.0),
            ).otherwise(0.0),
            drift=0.05,
        )
        .watch(cs_sum=close.cs.sum(), cs_mean=close.cs.mean())
    )
    plan = strat_ref.inspect(
        instruments={
            "AAA": "AAA.BINANCE",
            "BBB": "BBB.BINANCE",
            "CCC": "CCC.BINANCE",
            "REF": "REF.BINANCE",
        },
        timeframe="1h",
    )
    tape_pre = _compile_tape(plan)
    tape_step = _compile_tape(plan)
    tape_step.reset()

    n_all = len(tape_pre.all_symbols)
    n_trad = tape_pre.num_tradable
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
        o_arr = c_arr.copy()
        h_arr = c_arr + 1.0
        l_arr = c_arr - 1.0
        # Bar 0: all tradable lanes fail universe(where) -> NaN
        if sym != "REF":
            v_arr[0] = 10.0
        ohlcv_all[:, s_idx, 0] = o_arr
        ohlcv_all[:, s_idx, 1] = h_arr
        ohlcv_all[:, s_idx, 2] = l_arr
        ohlcv_all[:, s_idx, 3] = c_arr
        ohlcv_all[:, s_idx, 4] = v_arr
        quantized[(sym, "1h")] = (ts_ns, o_arr, h_arr, l_arr, c_arr, v_arr, {})

    sum_slot = plan.watch_slots["cs_sum"]
    mean_slot = plan.watch_slots["cs_mean"]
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
    pre_sum = pre_state.fslots[sum_slot]
    pre_mean = pre_state.fslots[mean_slot]

    assert tape_step.fbuf.shape[1] == n_trad
    sub_base = tape_step.sub_tapes[tape_step.base_tf_idx]
    active_all = np.ones(n_all, dtype=np.bool_)
    for t in range(n_bars):
        tape_step.ts_box[0] = int(ts_ns[t])
        sub_base.step(tape_step.fbuf, tape_step.bbuf, ohlcv_all[t], active_all)
        step_sum = tape_step.fbuf[sum_slot, :n_trad]
        step_mean = tape_step.fbuf[mean_slot, :n_trad]
        np.testing.assert_allclose(pre_sum[t], step_sum, equal_nan=True, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(pre_mean[t], step_mean, equal_nan=True, rtol=1e-13, atol=1e-13)
        if t == 0:
            assert np.all(np.isnan(step_sum))
            assert np.all(np.isnan(step_mean))
        else:
            # REF (price ~1_000_000) must never leak into tradable aggregates
            finite_s = step_sum[np.isfinite(step_sum)]
            assert np.all(finite_s < 10_000.0)


def test_cs_sum_and_mean_nulls_overflow_views_and_validation() -> None:
    sum_node = close.cs.sum()
    mean_node = close.cs.mean()

    # 1. Polars Series / DataFrames & Python sequences with nulls/None in values and masks
    pl_vals_1d = pl.Series([10.0, None, 30.0])
    pl_mask_1d = pl.Series([True, True, None])
    np.testing.assert_allclose(
        eval_cs_op(sum_node, cast("Any", pl_vals_1d), cast("Any", pl_mask_1d)),
        [10.0, 10.0, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        eval_cs_op(mean_node, cast("Any", pl_vals_1d), cast("Any", pl_mask_1d)),
        [10.0, 10.0, np.nan],
        equal_nan=True,
    )

    # All-null Polars column in mask DataFrame exports float32 NaN -> must treat as False (masked)!
    pl_vals_2d = pl.DataFrame({"a": [2.0, None], "b": [500.0, None], "c": [6.0, None]})
    pl_mask_2d = pl.DataFrame({"a": [True, True], "b": [None, None], "c": [True, True]})
    s_pl_2d = eval_cs_op_2d(sum_node, cast("Any", pl_vals_2d), cast("Any", pl_mask_2d))
    m_pl_2d = eval_cs_op_2d(mean_node, cast("Any", pl_vals_2d), cast("Any", pl_mask_2d))
    np.testing.assert_allclose(
        s_pl_2d, [[8.0, np.nan, 8.0], [np.nan, np.nan, np.nan]], equal_nan=True
    )
    np.testing.assert_allclose(
        m_pl_2d, [[4.0, np.nan, 4.0], [np.nan, np.nan, np.nan]], equal_nan=True
    )

    # Object-dtype masks containing float("nan"), np.nan, Decimal("NaN"), and None -> all False!
    obj_mask_1d = np.array(
        [True, float("nan"), np.float32("nan"), decimal.Decimal("NaN"), None, False],
        dtype=object,
    )
    obj_vals_1d = np.array([12.0, 100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float64)
    np.testing.assert_allclose(
        eval_cs_op(sum_node, obj_vals_1d, obj_mask_1d),
        [12.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        eval_cs_op_2d(sum_node, obj_vals_1d[None, :], obj_mask_1d[None, :]),
        [[12.0, np.nan, np.nan, np.nan, np.nan, np.nan]],
        equal_nan=True,
    )
    assert eval_cs_op(
        sum_node, np.array([], dtype=np.float64), np.array([], dtype=object)
    ).shape == (0,)

    # 2. Extreme float64 overflow recovery & 1D/2D parity (zero RuntimeWarnings under -Werror!)
    huge_same = np.array([[1e308, 1e308]], dtype=np.float64)
    huge_opp = np.array([[1e308, -1e308]], dtype=np.float64)
    huge_cancel = np.array([[1e308, 1e308, -1e308, 999.0]], dtype=np.float64)
    huge_mask = np.array([[True, True, True, False]], dtype=np.bool_)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Mean of [1e308, 1e308] is finite 1e308; demean is exact 0.0 matching x - x.cs.mean()
        np.testing.assert_array_equal(eval_cs_op(mean_node, huge_same[0]), [1e308, 1e308])
        np.testing.assert_array_equal(eval_cs_op_2d(mean_node, huge_same), [[1e308, 1e308]])
        np.testing.assert_array_equal(eval_cs_op(close.cs.demean(), huge_same[0]), [0.0, 0.0])
        np.testing.assert_array_equal(eval_cs_op_2d(close.cs.demean(), huge_same), [[0.0, 0.0]])
        np.testing.assert_array_equal(eval_cs_op(close.cs.zscore(), huge_opp[0]), [0.0, 0.0])
        np.testing.assert_array_equal(eval_cs_op_2d(close.cs.zscore(), huge_opp), [[0.0, 0.0]])
        np.testing.assert_array_equal(eval_cs_op(close.cs.scale(1.0), huge_same[0]), [0.0, 0.0])
        np.testing.assert_array_equal(eval_cs_op_2d(close.cs.scale(1.0), huge_same), [[0.0, 0.0]])
        # Genuine sum > DBL_MAX yields +inf in both 1D and 2D
        np.testing.assert_array_equal(eval_cs_op(sum_node, huge_same[0]), [np.inf, np.inf])
        np.testing.assert_array_equal(eval_cs_op_2d(sum_node, huge_same), [[np.inf, np.inf]])
        # Order-only sum overflow [1e308, 1e308, -1e308] recovers finite 1e308 sum & 1e308/3 mean
        s_hc_1d = eval_cs_op(sum_node, huge_cancel[0], huge_mask[0])
        s_hc_2d = eval_cs_op_2d(sum_node, huge_cancel, huge_mask)[0]
        m_hc_1d = eval_cs_op(mean_node, huge_cancel[0], huge_mask[0])
        m_hc_2d = eval_cs_op_2d(mean_node, huge_cancel, huge_mask)[0]
        np.testing.assert_allclose(s_hc_1d, [1e308, 1e308, 1e308, np.nan], equal_nan=True)
        np.testing.assert_allclose(s_hc_2d, s_hc_1d, equal_nan=True)
        np.testing.assert_allclose(
            m_hc_1d, [1e308 / 3.0, 1e308 / 3.0, 1e308 / 3.0, np.nan], equal_nan=True
        )
        np.testing.assert_allclose(m_hc_2d, m_hc_1d, equal_nan=True)

    # 3. Read-only, strided, and Fortran-contiguous views + caller input immutability
    base_2d = np.asfortranarray(
        np.array(
            [[1.0, 99.0, 3.0, 88.0, 5.0], [np.nan, 0.0, np.nan, 0.0, np.nan]], dtype=np.float64
        )
    )
    strided_2d = base_2d[:, ::2]
    strided_2d.flags.writeable = False
    strided_mask = np.array([[True, False, True], [True, True, True]], dtype=np.bool_)
    strided_mask.flags.writeable = False
    snap_vals = strided_2d.copy()
    snap_mask = strided_mask.copy()

    for node, exp_row0 in ((sum_node, [6.0, np.nan, 6.0]), (mean_node, [3.0, np.nan, 3.0])):
        res_2d = eval_cs_op_2d(node, strided_2d, strided_mask)
        res_1d_0 = eval_cs_op(node, strided_2d[0], strided_mask[0])
        res_1d_1 = eval_cs_op(node, strided_2d[1], strided_mask[1])
        assert res_2d.flags.writeable and res_1d_0.flags.writeable
        np.testing.assert_allclose(res_2d[0], exp_row0, equal_nan=True)
        np.testing.assert_allclose(res_1d_0, exp_row0, equal_nan=True)
        assert np.all(np.isnan(res_2d[1])) and np.all(np.isnan(res_1d_1))

    np.testing.assert_array_equal(strided_2d, snap_vals)
    np.testing.assert_array_equal(strided_mask, snap_mask)

    # 4. Shape and dimensionality validation
    with pytest.raises(ValueError, match="1D"):
        eval_cs_op(sum_node, np.ones((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        eval_cs_op(mean_node, np.ones(3), np.ones(2, dtype=np.bool_))
    with pytest.raises(ValueError, match="2D"):
        eval_cs_op_2d(sum_node, np.ones(3))
    with pytest.raises(ValueError, match="shape"):
        eval_cs_op_2d(mean_node, np.empty((0, 4)), np.empty((0, 3), dtype=np.bool_))


def test_cs_sum_and_mean_dsl_compositions_chaining_and_htf() -> None:
    n_bars = 24
    idx = np.arange(n_bars, dtype=np.float64)
    # Bar 4 has identical prices across symbols -> centered signal == 0.0 -> abs().cs.sum() == 0.0
    c_a = np.where(idx == 4, 100.0, 100.0 + 2.0 * idx)
    c_b = np.where(idx == 4, 100.0, 90.0 + 1.0 * idx)
    c_c = np.where(idx == 4, 100.0, 80.0 + 0.5 * idx)
    vol_c = [10.0 if i in (8, 9) else 200.0 for i in range(n_bars)]

    data = {
        "AAA": _make_ohlcv_df(n_bars, close_vals=c_a, vol_vals=[300.0] * n_bars),
        "BBB": _make_ohlcv_df(n_bars, close_vals=c_b, vol_vals=[250.0] * n_bars),
        "CCC": _make_ohlcv_df(n_bars, close_vals=c_c, vol_vals=vol_c),
    }

    centered = close - close.cs.mean()
    l1_weights = centered / centered.abs().cs.sum()
    active_cnt = as_expr(1.0).cs.sum()
    breadth = (close > close.sma(3)).as_float().cs.mean()
    demean_sum = close.cs.demean().cs.sum()
    sum_zscore = close.cs.sum().cs.zscore()
    htf_cs_mean = close.tf("4h").cs.mean()
    cs_sum_htf = close.cs.sum().tf("4h")

    strat = (
        nt.Strategy("cs_agg_compositions")
        .universe(where=volume > 50.0)
        .weights(nt.when(l1_weights.abs() >= 0.0, l1_weights).otherwise(0.0), drift=0.02)
        .watch(
            centered=centered,
            demeaned=close.cs.demean(),
            l1_w=l1_weights,
            active_cnt=active_cnt,
            breadth=breadth,
            demean_sum=demean_sum,
            sum_zscore=sum_zscore,
            htf_cs_mean=htf_cs_mean,
            cs_sum_htf=cs_sum_htf,
        )
    )

    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0)
    watched = res.watched().sort(["ts_event", "symbol"])
    ts_list = sorted(watched["ts_event"].unique().to_list())
    assert len(ts_list) == n_bars

    for bar_i, ts in enumerate(ts_list):
        sub = watched.filter(pl.col("ts_event") == ts)
        rows = {r["symbol"]: r for r in sub.to_dicts()}

        # `x - x.cs.mean()` matches `x.cs.demean()` across every bar and symbol
        for sym in ("AAA", "BBB", "CCC"):
            np.testing.assert_allclose(
                rows[sym]["centered"], rows[sym]["demeaned"], equal_nan=True, rtol=1e-13, atol=1e-13
            )

        if bar_i in (8, 9):
            # CCC masked out by universe(where=...) -> active_cnt == 2.0 on AAA/BBB, NaN on CCC
            assert rows["AAA"]["active_cnt"] == pytest.approx(2.0)
            assert rows["BBB"]["active_cnt"] == pytest.approx(2.0)
            assert np.isnan(rows["CCC"]["active_cnt"])
            assert np.isnan(rows["CCC"]["l1_w"])
            assert abs(rows["AAA"]["l1_w"]) + abs(rows["BBB"]["l1_w"]) == pytest.approx(1.0)
        elif bar_i == 4:
            # Zero L1 denominator (`0.0 / 0.0`) safely yields NaN weights (never +/-inf)
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym]["active_cnt"] == pytest.approx(3.0)
                assert np.isnan(rows[sym]["l1_w"])
        else:
            w_l1 = sum(abs(rows[s]["l1_w"]) for s in ("AAA", "BBB", "CCC"))
            w_net = sum(rows[s]["l1_w"] for s in ("AAA", "BBB", "CCC"))
            assert w_l1 == pytest.approx(1.0)
            assert w_net == pytest.approx(0.0, abs=1e-14)
            for sym in ("AAA", "BBB", "CCC"):
                assert rows[sym]["active_cnt"] == pytest.approx(3.0)
                assert rows[sym]["demean_sum"] == pytest.approx(0.0, abs=1e-12)
                assert rows[sym]["sum_zscore"] == pytest.approx(0.0, abs=1e-15)
                if bar_i >= 2:
                    assert 0.0 <= rows[sym]["breadth"] <= 1.0

    # Verify 3-way batch / hydrated / restarted parity on the full composed DAG
    report = verify_parity(
        strat,
        data=data,
        timeframe="1h",
        warmup_bars=6,
        restart_bar=14,
        capital=100_000.0,
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12
