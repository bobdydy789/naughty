"""Unit and numerical parity tests for naughty.ta AST nodes, CSE structs, UDFs, and evaluators."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from naughty.expr import (
    BarField,
    BinaryExpr,
    BinaryOp,
    ExprDType,
    InvalidExprError,
    ScopedExprKey,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
)
from naughty.expr import (
    close as expr_close,
)
from naughty.expr import (
    high as expr_high,
)
from naughty.expr import (
    low as expr_low,
)
from naughty.expr import (
    open_ as expr_open,
)
from naughty.expr import (
    volume as expr_volume,
)
from naughty.ta import (
    AdxExpr,
    AtrExpr,
    BBandsNode,
    BBandsOutput,
    EmaExpr,
    MacdNode,
    MacdOutput,
    MultiOutputRoot,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RingBuffer,
    RollingBetaExpr,
    RollingOp,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StochNode,
    StochOutput,
    StreamingAdx,
    StreamingRollingBeta,
    StreamingRollingStats,
    StreamingStatOp,
    StreamingUdf,
    UdfExpr,
    UdfIndicator,
    adx,
    atr,
    bbands,
    close,
    compute_bbands_width,
    ema,
    high,
    highest,
    indicator,
    low,
    lowest,
    macd,
    open_,
    ret,
    ret_vol,
    rolling_beta,
    rolling_max,
    rolling_min,
    rsi,
    sma,
    std,
    stoch,
    volume,
    zscore,
)


def _assert_frozen_and_slotted(obj: object, attr: str) -> None:
    assert not hasattr(obj, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(cast("Any", obj), attr, 999)
    with pytest.raises((AttributeError, TypeError)):
        cast("Any", obj).nonexistent_slot_attr = 123


def test_bar_field_reexports_match_expr_module() -> None:
    assert open_ is expr_open
    assert high is expr_high
    assert low is expr_low
    assert close is expr_close
    assert volume is expr_volume


def test_all_ta_dataclasses_are_frozen_and_slotted() -> None:
    @indicator(window=5)
    def sample_udf(x: np.ndarray) -> float:
        return float(x[-1])

    udf_expr = sample_udf(close)
    bb = bbands(20, 2.0)
    assert isinstance(bb.upper, OutputFieldExpr)

    _assert_frozen_and_slotted(sma(20), "period")
    _assert_frozen_and_slotted(ema(20), "period")
    _assert_frozen_and_slotted(rsi(14), "period")
    _assert_frozen_and_slotted(atr(14), "period")
    _assert_frozen_and_slotted(adx(14), "period")
    _assert_frozen_and_slotted(bb.upper.root, "period")
    _assert_frozen_and_slotted(bb.upper, "field_name")
    _assert_frozen_and_slotted(macd().line, "field_name")
    _assert_frozen_and_slotted(stoch().k, "field_name")
    _assert_frozen_and_slotted(ret(5), "n")
    _assert_frozen_and_slotted(ret_vol(20), "n")
    _assert_frozen_and_slotted(std(20), "window")
    _assert_frozen_and_slotted(rolling_beta(close, volume, 30), "window")
    _assert_frozen_and_slotted(sample_udf, "window")
    _assert_frozen_and_slotted(udf_expr, "window")
    _assert_frozen_and_slotted(RingBuffer(5), "capacity")
    _assert_frozen_and_slotted(StreamingRollingStats("std", 5), "window")
    _assert_frozen_and_slotted(StreamingRollingBeta(5), "window")
    _assert_frozen_and_slotted(StreamingAdx(5), "period")
    _assert_frozen_and_slotted(StreamingUdf.from_expr(udf_expr), "window")


def test_single_series_ta_nodes_and_cse_equality() -> None:
    s_top = sma(20)
    s_kw = sma(period=20)
    s_explicit = sma(close, 20)
    s_method = close.sma(20)

    assert isinstance(s_top, SmaExpr)
    assert isinstance(s_method, SmaExpr)
    assert s_top.dtype is ExprDType.FLOAT
    assert s_top.intrinsic_warmup() == 20
    assert s_top.children() == (close,)

    # DSL `==` builds a BinaryExpr rather than Python bool
    eq_node = s_top == s_method
    assert isinstance(eq_node, BinaryExpr) and eq_node.op is BinaryOp.EQ
    with pytest.raises(TypeError, match="Expr cannot be evaluated as a Python bool"):
        bool(eq_node)

    # Structural & ScopedExprKey CSE deduplication
    assert s_top.structural_eq(s_kw)
    assert s_top.structural_eq(s_explicit)
    assert s_top.structural_eq(s_method)
    cse_set = {
        ScopedExprKey.of(s_top, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_kw, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_explicit, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_method, "BTCUSDT", "1h"),
    }
    assert len(cse_set) == 1

    # Chained & custom-source single-series indicators
    vol_sma = sma(volume, 15)
    assert vol_sma.structural_eq(volume.sma(15))
    assert not vol_sma.structural_eq(sma(15))

    smoothed_rsi = rsi(14).ema(5)
    assert isinstance(smoothed_rsi, EmaExpr)
    assert isinstance(smoothed_rsi.source, RsiExpr)
    assert smoothed_rsi.intrinsic_warmup() == 5
    assert smoothed_rsi.source.intrinsic_warmup() == 14
    assert rsi().structural_eq(close.rsi(14))
    assert ema(volume, 50).structural_eq(volume.ema(50))


def test_single_series_validation_errors() -> None:
    cond = close > 100.0
    for fn in (sma, ema, rsi):
        with pytest.raises(InvalidExprError):
            fn(0)
        with pytest.raises(InvalidExprError):
            fn(-3)
        with pytest.raises(InvalidExprError):
            fn(cast("Any", True))
        with pytest.raises(InvalidExprError):
            fn(cast("Any", cond), 10)
        with pytest.raises(InvalidExprError):
            cast("Any", fn)(20, 10)

    with pytest.raises(InvalidExprError):
        cast("Any", sma)(close)
    with pytest.raises(InvalidExprError):
        cond.sma(10)


def test_ohlc_implicit_scope_atr_and_adx_scoping() -> None:
    a = atr(14)
    d = adx(14)

    assert isinstance(a, AtrExpr)
    assert isinstance(d, AdxExpr)
    assert a.intrinsic_warmup() == 14
    assert d.intrinsic_warmup() == 28
    assert a.children() == (high, low, close)
    assert d.children() == (high, low, close)
    assert a.has_unbound_leaves() is True
    assert a.referenced_symbols() == frozenset()
    assert a.symbol is None

    a_btc = a.on("BTCUSDT")
    d_btc = d.on("BTCUSDT")
    assert a_btc.symbol == "BTCUSDT"
    assert d_btc.symbol == "BTCUSDT"
    assert a_btc.has_unbound_leaves() is False
    assert d_btc.has_unbound_leaves() is False
    assert a_btc.referenced_symbols() == frozenset({"BTCUSDT"})
    assert d_btc.referenced_symbols() == frozenset({"BTCUSDT"})
    assert tuple(c.cse_key() for c in a_btc.children()) == (
        high["BTCUSDT"].cse_key(),
        low["BTCUSDT"].cse_key(),
        close["BTCUSDT"].cse_key(),
    )

    # Re-binding an already bound OHLC indicator is rejected
    with pytest.raises(InvalidExprError, match="Cannot rebind already fully bound expression"):
        a_btc.on("ETHUSDT")
    with pytest.raises(InvalidExprError, match="Cannot rebind already fully bound expression"):
        d_btc.on("ETHUSDT")

    # Validation
    with pytest.raises(InvalidExprError):
        atr(0)
    with pytest.raises(InvalidExprError):
        adx(0)
    with pytest.raises(InvalidExprError):
        atr(cast("Any", False))


def test_bbands_macd_stoch_single_root_cse_and_scoping() -> None:
    # 1. Bollinger Bands call styles & single-root CSE sharing
    bb1 = bbands(20, 2.0)
    bb2 = close.bbands(20, 2.0)
    bb_default = bbands()
    bb_kw = bbands(period=20, k=2.0)
    bb_vol = bbands(volume, 30, 2.5)

    assert isinstance(bb1, BBandsOutput)
    u, m, lo, w = bb1
    assert isinstance(u, OutputFieldExpr)
    assert isinstance(m, OutputFieldExpr)
    assert isinstance(lo, OutputFieldExpr)
    assert isinstance(w, OutputFieldExpr)
    assert isinstance(u.root, BBandsNode)
    assert isinstance(u.root, MultiOutputRoot)

    # All 4 fields share the exact same root node
    assert u.root is m.root is lo.root is w.root
    assert u.root.intrinsic_warmup() == 20
    assert u.intrinsic_warmup() == 0

    # Separate calls produce roots that deduplicate to one ScopedExprKey in CSE
    assert isinstance(bb2.lower, OutputFieldExpr)
    assert isinstance(bb_default.upper, OutputFieldExpr)
    assert isinstance(bb_kw.mid, OutputFieldExpr)
    root_keys = {
        ScopedExprKey.of(u.root, "BTCUSDT", "1h"),
        ScopedExprKey.of(lo.root, "BTCUSDT", "1h"),
        ScopedExprKey.of(bb2.lower.root, "BTCUSDT", "1h"),
        ScopedExprKey.of(bb_default.upper.root, "BTCUSDT", "1h"),
        ScopedExprKey.of(bb_kw.mid.root, "BTCUSDT", "1h"),
    }
    assert len(root_keys) == 1

    assert isinstance(bb_vol.upper, OutputFieldExpr)
    assert bb_vol.upper.structural_eq(volume.bbands(30, 2.5).upper)
    assert compute_bbands_width(110.0, 100.0, 90.0) == pytest.approx(0.20)
    assert math.isnan(compute_bbands_width(10.0, 0.0, -10.0))

    # 2. MACD call styles & warmup = slow + signal - 1
    m1 = macd(12, 26, 9)
    m2 = macd(close, 12, 26, 9)
    m3 = close.macd(12, 26, 9)
    m_kw = macd(fast=8, slow=21, signal=5)
    m_pos = macd(8, 21, 5)

    assert isinstance(m1, MacdOutput)
    assert isinstance(m1.line, OutputFieldExpr)
    assert isinstance(m1.signal, OutputFieldExpr)
    assert isinstance(m1.hist, OutputFieldExpr)
    assert isinstance(m1.line.root, MacdNode)
    assert m1.line.root is m1.signal.root is m1.hist.root
    assert m1.line.root.intrinsic_warmup() == 26 + 9 - 1
    assert m1.line.structural_eq(m2.line)
    assert m1.hist.structural_eq(m3.hist)
    assert m_kw.signal.structural_eq(m_pos.signal)
    assert isinstance(m_pos.line, OutputFieldExpr)
    assert m_pos.line.root.intrinsic_warmup() == 21 + 5 - 1

    with pytest.raises(InvalidExprError, match="fast < slow"):
        macd(26, 12, 9)
    with pytest.raises(InvalidExprError, match="fast < slow"):
        macd(12, 12, 9)

    # 3. Stochastic CSE & .on("BTCUSDT") scoping
    st = stoch(14, 3)
    assert isinstance(st, StochOutput)
    assert isinstance(st.k, OutputFieldExpr)
    assert isinstance(st.d, OutputFieldExpr)
    assert isinstance(st.k.root, StochNode)
    assert st.k.root is st.d.root
    assert st.k.root.intrinsic_warmup() == 14 + 3 - 1
    assert st.k.has_unbound_leaves() is True
    assert st.k.root.symbol is None

    st_btc = st.on("BTCUSDT")
    k_btc_direct = st.k.on("BTCUSDT")
    d_btc_direct = st.d.on("BTCUSDT")
    assert isinstance(st_btc.k, OutputFieldExpr)
    assert isinstance(st_btc.d, OutputFieldExpr)
    assert st_btc.k.root is st_btc.d.root
    assert isinstance(st_btc.k.root, StochNode)
    assert st_btc.k.root.symbol == "BTCUSDT"
    assert st_btc.k.has_unbound_leaves() is False
    assert st_btc.k.referenced_symbols() == frozenset({"BTCUSDT"})
    assert st_btc.k.structural_eq(k_btc_direct)
    assert st_btc.d.structural_eq(d_btc_direct)
    assert ScopedExprKey.of(st_btc.k.root) == ScopedExprKey.of(k_btc_direct.root)

    with pytest.raises(InvalidExprError, match="Cannot rebind already fully bound expression"):
        st_btc.on("ETHUSDT")

    # .tf("4h") helper on multi-output structs
    st_4h = st.tf("4h")
    assert isinstance(st_4h.k, TimeframeExpr) and st_4h.k.timeframe == "4h"
    assert isinstance(st_4h.d, TimeframeExpr) and st_4h.d.timeframe == "4h"

    with pytest.raises(InvalidExprError, match="Invalid output field"):
        OutputFieldExpr(st.k.root, "upper")


def test_rolling_and_return_ast_nodes_and_partial_scoping() -> None:
    r1 = close.ret()
    r5_log = close.ret(5, log=True)
    rv = close.ret_vol(20, log=True)
    sd = close.std(20)
    zs = close.zscore(60)
    mn = low.min(10)
    mx = high.max(10)

    assert isinstance(r1, RetExpr) and r1.n == 1 and r1.is_log is False
    assert r1.structural_eq(ret())
    assert isinstance(r5_log, RetExpr) and r5_log.n == 5 and r5_log.is_log is True
    assert r5_log.structural_eq(ret(5, log=True))
    assert r5_log.intrinsic_warmup() == 5

    # Ensure Expr.log() natural logarithm method is NOT shadowed on RetExpr or RetVolExpr
    ln_ret = (1.0 + close.ret(1)).log()
    direct_ln = close.ret(1).log()
    rv_ln = rv.log()
    assert isinstance(ln_ret, UnaryExpr) and ln_ret.op is UnaryOp.LOG
    assert isinstance(direct_ln, UnaryExpr) and direct_ln.op is UnaryOp.LOG
    assert isinstance(rv_ln, UnaryExpr) and rv_ln.op is UnaryOp.LOG

    assert isinstance(rv, RetVolExpr) and rv.intrinsic_warmup() == 20
    assert rv.structural_eq(ret_vol(20, log=True))
    assert isinstance(sd, RollingStatExpr) and sd.op is RollingOp.STD and sd.window == 20
    assert sd.structural_eq(std(20))
    assert isinstance(zs, RollingStatExpr) and zs.op is RollingOp.ZSCORE and zs.window == 60
    assert zs.structural_eq(zscore(60))
    assert mn.structural_eq(rolling_min(low, 10)) and mn.structural_eq(lowest(low, 10))
    assert mx.structural_eq(rolling_max(high, 10)) and mx.structural_eq(highest(high, 10))
    assert low.min(1).intrinsic_warmup() == 1
    assert high.max(1).intrinsic_warmup() == 1

    # Partial symbol rebinding on RollingBetaExpr
    spread_beta = close.ret(1).rolling_beta(close["BTCUSDT"].ret(1), 60)
    assert isinstance(spread_beta, RollingBetaExpr)
    assert spread_beta.intrinsic_warmup() == 60
    assert spread_beta.has_unbound_leaves() is True
    assert spread_beta.referenced_symbols() == frozenset({"BTCUSDT"})

    bound_beta = spread_beta.on("ETHUSDT")
    assert bound_beta.has_unbound_leaves() is False
    assert bound_beta.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    assert bound_beta.y.structural_eq(close["ETHUSDT"].ret(1))
    assert bound_beta.x.structural_eq(close["BTCUSDT"].ret(1))

    # Validation constraints
    with pytest.raises(InvalidExprError):
        close.ret(0)
    with pytest.raises(InvalidExprError):
        close.ret_vol(1)
    with pytest.raises(InvalidExprError):
        close.std(1)
    with pytest.raises(InvalidExprError):
        close.zscore(1)
    with pytest.raises(InvalidExprError):
        close.min(0)
    with pytest.raises(InvalidExprError):
        close.max(0)
    with pytest.raises(InvalidExprError):
        close.rolling_beta(volume, 1)


def test_udf_indicator_dynamic_window_warmup_and_scoping() -> None:
    @indicator(window="period", warmup="period")
    def hurst(x: np.ndarray, period: int = 30) -> float:
        return float(np.mean(x))

    @indicator(window="period", warmup=lambda period: period * 2)
    def hl_efficiency(
        h: np.ndarray,
        l_: np.ndarray,
        c: np.ndarray,
        period: int = 20,
        power: float = 1.0,
    ) -> float:
        span = float(np.max(h) - np.min(l_))
        return 0.0 if span == 0.0 else float((abs(c[-1] - c[0]) / span) ** power)

    @indicator(window=5, warmup=8)
    def varargs_spread(*series: np.ndarray, scale: float = 2.0) -> float:
        return float((series[0][-1] - series[1][-1]) * scale)

    assert isinstance(hurst, UdfIndicator)
    u_default = hurst(close)
    u_40 = hurst(close, period=40)
    u_40_pos = hurst(close, 40)

    assert isinstance(u_default, UdfExpr)
    assert u_default.window == 30 and u_default.warmup == 30
    assert u_default.intrinsic_warmup() == 30
    assert u_40.window == 40 and u_40.warmup == 40
    assert u_40.structural_eq(u_40_pos)
    assert ScopedExprKey.of(u_40, "BTCUSDT", "4h") == ScopedExprKey.of(u_40_pos, "BTCUSDT", "4h")
    assert ScopedExprKey.of(u_default, "BTCUSDT", "4h") != ScopedExprKey.of(u_40, "BTCUSDT", "4h")

    # Composes with comparisons, .tf(), and .on()
    regime = (hurst(close, period=40) > 0.55).tf("4h").on("BTCUSDT")
    assert regime.dtype is ExprDType.BOOL
    assert regime.has_unbound_leaves() is False
    assert regime.referenced_symbols() == frozenset({"BTCUSDT"})

    eff = hl_efficiency(high, low, close, period=25, power=1.5)
    assert eff.window == 25
    assert eff.warmup == 50
    assert eff.intrinsic_warmup() == 50
    assert eff.children() == (high, low, close)
    eff_btc = eff.on("BTCUSDT")
    assert tuple(c.cse_key() for c in eff_btc.children()) == (
        BarField("high", "BTCUSDT").cse_key(),
        BarField("low", "BTCUSDT").cse_key(),
        BarField("close", "BTCUSDT").cse_key(),
    )

    va = varargs_spread(high, low, scale=0.5)
    assert va.window == 5 and va.warmup == 8
    assert va.inputs == (high, low)
    assert va.params == (("scale", 0.5),)

    # Call-time validation errors
    with pytest.raises(InvalidExprError):
        hurst(close, period=0)

    @indicator(window="period", warmup=lambda period: period - 1)
    def bad_warmup(x: np.ndarray, period: int = 10) -> float:
        return float(x[-1])

    with pytest.raises(InvalidExprError, match="warmup"):
        bad_warmup(close, period=10)

    with pytest.raises(InvalidExprError):
        hurst(cast("Any", close > 0))

    @indicator(window=3)
    def unhashable_udf(x: np.ndarray, weights: object = None) -> float:
        return float(x[-1])

    with pytest.raises(InvalidExprError, match="hashable"):
        unhashable_udf(close, weights=[1, 2, 3])


def test_ring_buffer_operations() -> None:
    rb = RingBuffer(3)
    assert rb.count == 0 and not rb.full
    assert math.isnan(rb.oldest()) and math.isnan(rb.latest()) and math.isnan(rb.lag(0))
    assert rb.to_array().shape == (0,)

    assert math.isnan(rb.push(10.0))
    assert math.isnan(rb.push(20.0))
    assert rb.count == 2 and not rb.full
    assert rb.oldest() == 10.0 and rb.latest() == 20.0
    assert rb.lag(0) == 20.0 and rb.lag(1) == 10.0 and math.isnan(rb.lag(2))
    np.testing.assert_array_equal(rb.to_array(), np.array([10.0, 20.0]))

    assert math.isnan(rb.push(30.0))
    assert rb.full and rb.count == 3
    evicted = rb.push(40.0)
    assert evicted == 10.0
    assert rb.oldest() == 20.0 and rb.latest() == 40.0
    assert rb.lag(0) == 40.0 and rb.lag(1) == 30.0 and rb.lag(2) == 20.0

    scratch = np.empty(3, dtype=np.float64)
    out = rb.to_array(scratch)
    assert out is scratch
    np.testing.assert_array_equal(out, np.array([20.0, 30.0, 40.0]))

    rb.reset()
    assert rb.count == 0 and not rb.full and math.isnan(rb.latest())


def test_streaming_rolling_stats_numerical_parity_against_numpy_pandas() -> None:
    rng = np.random.default_rng(42)
    n_bars = 650
    log_rets = rng.normal(0.0005, 0.015, size=n_bars)
    prices = 100.0 * np.exp(np.cumsum(log_rets))
    s_px = pd.Series(prices)

    # 1. Simple & log returns
    ev_ret5 = StreamingRollingStats.from_expr(close.ret(5, log=False))
    ev_lret5 = StreamingRollingStats.from_expr(close.ret(5, log=True))
    got_ret5 = np.array([ev_ret5.update(float(p)) for p in prices])
    got_lret5 = np.array([ev_lret5.update(float(p)) for p in prices])
    exp_ret5 = s_px.pct_change(5).to_numpy()
    exp_lret5 = np.asarray(np.log(s_px / s_px.shift(5)), dtype=np.float64)
    np.testing.assert_allclose(got_ret5, exp_ret5, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_lret5, exp_lret5, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 2. Return volatility (ddof=1, warmup = n -> valid at index n, needing n+1 prices)
    ev_rv = StreamingRollingStats.from_expr(close.ret_vol(20, log=False))
    ev_lrv = StreamingRollingStats.from_expr(close.ret_vol(20, log=True))
    got_rv = np.array([ev_rv.update(float(p)) for p in prices])
    got_lrv = np.array([ev_lrv.update(float(p)) for p in prices])
    exp_rv = s_px.pct_change(1).rolling(20).std(ddof=1).to_numpy()
    lret1_series = pd.Series(np.asarray(np.log(s_px / s_px.shift(1)), dtype=np.float64))
    exp_lrv = lret1_series.rolling(20).std(ddof=1).to_numpy()
    assert np.all(np.isnan(got_rv[:20])) and np.isfinite(got_rv[20])
    np.testing.assert_allclose(got_rv, exp_rv, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_lrv, exp_lrv, rtol=1e-11, atol=1e-12, equal_nan=True)

    # 3a. Exact std & zscore parity on normal-scale prices against Pandas
    ev_std_px = StreamingRollingStats(StreamingStatOp.STD, 25)
    ev_zs_px = StreamingRollingStats.from_expr(close.zscore(25))
    got_std_px = np.array([ev_std_px.update(float(v)) for v in prices])
    got_zs_px = np.array([ev_zs_px.update(float(v)) for v in prices])
    exp_std_px = s_px.rolling(25).std(ddof=1).to_numpy()
    exp_zs_px = ((s_px - s_px.rolling(25).mean()) / exp_std_px).to_numpy()
    np.testing.assert_allclose(got_std_px, exp_std_px, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_zs_px, exp_zs_px, rtol=1e-11, atol=1e-12, equal_nan=True)

    # 3b. Rolling std & zscore on extreme 1e9 offset series against centered NumPy std
    shifted = 1.0e9 + rng.normal(0.0, 0.05, size=n_bars)
    ev_std = StreamingRollingStats(StreamingStatOp.STD, 25)
    ev_zs = StreamingRollingStats.from_expr(close.zscore(25))
    got_std = np.array([ev_std.update(float(v)) for v in shifted])
    got_zs = np.array([ev_zs.update(float(v)) for v in shifted])
    exp_std = np.array(
        [
            math.nan if i < 24 else float(np.std(shifted[i - 24 : i + 1], ddof=1))
            for i in range(n_bars)
        ]
    )
    exp_zs = np.array(
        [
            math.nan
            if i < 24
            else float((shifted[i] - np.mean(shifted[i - 24 : i + 1])) / exp_std[i])
            for i in range(n_bars)
        ]
    )
    np.testing.assert_allclose(got_std, exp_std, rtol=1e-5, atol=1e-7, equal_nan=True)
    np.testing.assert_allclose(got_zs, exp_zs, rtol=1e-4, atol=1e-4, equal_nan=True)

    # Constant plateau after spike -> std == 0.0 and zscore == NaN
    plateau_series = [100.0, 250.0] + [0.1 + 0.2] * 15
    ev_std_c = StreamingRollingStats("std", 5)
    ev_zs_c = StreamingRollingStats("zscore", 5)
    out_std_c = [ev_std_c.update(v) for v in plateau_series]
    out_zs_c = [ev_zs_c.update(v) for v in plateau_series]
    assert out_std_c[-1] == 0.0
    assert math.isnan(out_zs_c[-1])

    # 4. Monotonic deque rolling min & max
    ev_min = StreamingRollingStats.from_expr(low.min(15))
    ev_max = StreamingRollingStats.from_expr(high.max(15))
    got_min = np.array([ev_min.update(float(p)) for p in prices])
    got_max = np.array([ev_max.update(float(p)) for p in prices])
    exp_min = s_px.rolling(15).min().to_numpy()
    exp_max = s_px.rolling(15).max().to_numpy()
    np.testing.assert_array_equal(got_min, exp_min)
    np.testing.assert_array_equal(got_max, exp_max)

    # 5. NaN-gating does not poison state
    ev_nan = StreamingRollingStats("std", 3)
    assert math.isnan(ev_nan.update(math.nan))
    assert math.isnan(ev_nan.update(10.0))
    assert math.isnan(ev_nan.update(math.nan))  # skipped bar emits NaN without poisoning
    assert math.isnan(ev_nan.update(20.0))
    val = ev_nan.update(30.0)
    assert val == pytest.approx(float(np.std([10.0, 20.0, 30.0], ddof=1)))


def test_streaming_rolling_beta_numerical_parity_and_zero_var() -> None:
    rng = np.random.default_rng(123)
    n_bars = 600
    x = 1.0e8 + rng.normal(0.0, 1.5, size=n_bars)
    y = -50.0 + 1.75 * (x - 1.0e8) + rng.normal(0.0, 0.4, size=n_bars)

    win = 40
    ev_beta = StreamingRollingBeta.from_expr(close.rolling_beta(volume, win))
    got = np.empty(n_bars, dtype=np.float64)
    ref = np.full(n_bars, np.nan, dtype=np.float64)

    # Inject a NaN step first to verify NaN-gating before warmup
    assert math.isnan(ev_beta.update(math.nan, 1.0))
    assert math.isnan(ev_beta.update(1.0, math.nan))

    for i in range(n_bars):
        got[i] = ev_beta.update(float(y[i]), float(x[i]))
        if i >= win - 1:
            xs = x[i - win + 1 : i + 1]
            ys = y[i - win + 1 : i + 1]
            vx = float(np.var(xs, ddof=1))
            ref[i] = math.nan if vx == 0.0 else float(np.cov(ys, xs, ddof=1)[0, 1] / vx)

    # Normal-scale beta parity (rtol=1e-11) + extreme 1e8-offset beta parity (rtol=1e-6)
    x_norm = rng.normal(0.0, 1.5, size=n_bars)
    y_norm = 0.25 + 1.75 * x_norm + rng.normal(0.0, 0.4, size=n_bars)
    ev_norm = StreamingRollingBeta(win)
    got_norm = np.array([ev_norm.update(float(y_norm[i]), float(x_norm[i])) for i in range(n_bars)])
    ref_norm = np.array(
        [
            math.nan
            if i < win - 1
            else float(
                np.cov(y_norm[i - win + 1 : i + 1], x_norm[i - win + 1 : i + 1], ddof=1)[0, 1]
                / np.var(x_norm[i - win + 1 : i + 1], ddof=1)
            )
            for i in range(n_bars)
        ]
    )
    np.testing.assert_allclose(got_norm, ref_norm, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8, equal_nan=True)

    # Constant x window -> Var(x) == 0 -> beta is NaN
    ev_flat = StreamingRollingBeta(4)
    for y_v in (1.0, 2.0, 3.0, 4.0, 5.0):
        out = ev_flat.update(y_v, 42.0)
    assert math.isnan(out)


def _reference_wilder_adx(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int,
) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2 * period:
        return out

    trs = np.zeros(n, dtype=np.float64)
    pdm = np.zeros(n, dtype=np.float64)
    mdm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0.0) else 0.0
        trs[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )

    tr_s = float(np.sum(trs[1 : period + 1]))
    pdm_s = float(np.sum(pdm[1 : period + 1]))
    mdm_s = float(np.sum(mdm[1 : period + 1]))

    dxs: list[float] = []
    for i in range(period, n):
        if i > period:
            tr_s = tr_s - (tr_s / period) + float(trs[i])
            pdm_s = pdm_s - (pdm_s / period) + float(pdm[i])
            mdm_s = mdm_s - (mdm_s / period) + float(mdm[i])
        pdi = 0.0 if tr_s <= 0.0 else 100.0 * (pdm_s / tr_s)
        mdi = 0.0 if tr_s <= 0.0 else 100.0 * (mdm_s / tr_s)
        denom = pdi + mdi
        dx = 0.0 if denom <= 0.0 else 100.0 * abs(pdi - mdi) / denom
        dxs.append(dx)
        if len(dxs) == period:
            out[i] = float(np.mean(dxs))
        elif len(dxs) > period:
            out[i] = (out[i - 1] * (period - 1) + dx) / period
    return out


def test_streaming_adx_parity_and_nan_gating() -> None:
    rng = np.random.default_rng(7)
    n = 250
    closes = 100.0 + np.cumsum(rng.normal(0.05, 1.2, size=n))
    highs = closes + rng.uniform(0.2, 2.0, size=n)
    lows = closes - rng.uniform(0.2, 2.0, size=n)

    for p in (14, 1):
        ev = StreamingAdx.from_expr(adx(p))
        assert math.isnan(ev.update(math.nan, 100.0, 100.0))
        got = np.array(
            [ev.update(float(highs[i]), float(lows[i]), float(closes[i])) for i in range(n)]
        )
        ref = _reference_wilder_adx(highs, lows, closes, p)
        assert np.all(np.isnan(got[: 2 * p - 1]))
        assert np.isfinite(got[2 * p - 1])
        assert ev.initialized is True
        finite_vals = got[2 * p - 1 :]
        assert np.all((finite_vals >= 0.0) & (finite_vals <= 100.0))
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Flat bars -> TR == 0 -> ADX == 0.0 without ZeroDivisionError
    ev_flat = StreamingAdx(3)
    vals = [ev_flat.update(50.0, 50.0, 50.0) for _ in range(8)]
    assert all(math.isnan(v) for v in vals[:5])
    assert vals[5] == 0.0 and vals[7] == 0.0


def test_streaming_udf_decoupled_warmup_and_readonly_views() -> None:
    seen_writeable: list[bool] = []

    @indicator(window="period", warmup=lambda period: period * 2)
    def weighted_hlc(
        h: np.ndarray,
        l_: np.ndarray,
        c: np.ndarray,
        period: int = 5,
        alpha: float = 0.5,
    ) -> float:
        seen_writeable.append(h.flags.writeable or l_.flags.writeable or c.flags.writeable)
        weights = np.arange(1, period + 1, dtype=np.float64)
        hl_mid = 0.5 * (h + l_)
        return float(np.dot(weights, alpha * c + (1.0 - alpha) * hl_mid) / np.sum(weights))

    expr = weighted_hlc(high, low, close, period=4, alpha=0.7)
    ev = StreamingUdf.from_expr(expr)
    assert ev.window == 4 and ev.warmup == 8

    rng = np.random.default_rng(99)
    n = 30
    c_arr = 50.0 + np.cumsum(rng.normal(0.0, 0.5, size=n))
    h_arr = c_arr + 0.5
    l_arr = c_arr - 0.5

    # NaN bar ignored cleanly
    assert math.isnan(ev.update(math.nan, 50.0, 50.0))
    assert ev.valid_count == 0

    got = np.empty(n, dtype=np.float64)
    ref = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        got[i] = ev.update(float(h_arr[i]), float(l_arr[i]), float(c_arr[i]))
        if i >= 7:  # 8th finite bar (warmup == 8), using latest window == 4 slice
            s = slice(i - 3, i + 1)
            weights = np.arange(1, 5, dtype=np.float64)
            hl_mid = 0.5 * (h_arr[s] + l_arr[s])
            ref[i] = float(np.dot(weights, 0.7 * c_arr[s] + 0.3 * hl_mid) / np.sum(weights))

    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13, equal_nan=True)
    assert len(seen_writeable) == n - 7 and not any(seen_writeable)

    ev.reset()
    assert ev.valid_count == 0 and not ev.initialized and math.isnan(ev.value)


def test_streaming_factories_reset_and_domain_guards() -> None:
    # Negative / zero prices produce NaN on log returns and zero prev_price produces NaN on simple
    ev_simple = StreamingRollingStats.for_ret(1, log=False)
    assert math.isnan(ev_simple.update(0.0))
    assert math.isnan(ev_simple.update(10.0))  # 10.0 / 0.0 -> NaN
    assert ev_simple.update(15.0) == pytest.approx(0.5)
    ev_simple.reset()
    assert not ev_simple.initialized and math.isnan(ev_simple.value)

    ev_log = StreamingRollingStats.for_ret(1, log=True)
    assert math.isnan(ev_log.update(10.0))
    assert math.isnan(ev_log.update(-5.0))  # log(-5 / 10) -> NaN
    assert math.isnan(ev_log.update(10.0))  # prev was -5.0 -> NaN
    assert ev_log.update(20.0) == pytest.approx(math.log(2.0))

    ev_rv = StreamingRollingStats.for_ret_vol(2, log=True)
    assert math.isnan(ev_rv.update(100.0))
    assert math.isnan(ev_rv.update(110.0))
    val = ev_rv.update(121.0)
    assert val == pytest.approx(0.0, abs=1e-14)  # identical log returns ln(1.1), ln(1.1)

    ev_min1 = StreamingRollingStats.for_stat(RollingOp.MIN, 1)
    assert ev_min1.update(7.5) == 7.5
    assert ev_min1.initialized is True


def test_multi_output_on_scoping_for_bbands_and_macd() -> None:
    bb_eth = bbands(20, 2.0).on("ETHUSDT")
    m_eth = macd(12, 26, 9).on("ETHUSDT")

    assert isinstance(bb_eth.upper, OutputFieldExpr)
    assert isinstance(bb_eth.lower, OutputFieldExpr)
    assert bb_eth.upper.root is bb_eth.lower.root
    assert bb_eth.upper.referenced_symbols() == frozenset({"ETHUSDT"})
    assert bb_eth.upper.has_unbound_leaves() is False

    assert isinstance(m_eth.line, OutputFieldExpr)
    assert isinstance(m_eth.signal, OutputFieldExpr)
    assert isinstance(m_eth.line.root, MacdNode)
    assert m_eth.line.root is m_eth.signal.root
    assert m_eth.line.root.fast_period == 12
    assert m_eth.line.root.slow_period == 26
    assert m_eth.line.root.signal_period == 9
    assert m_eth.line.referenced_symbols() == frozenset({"ETHUSDT"})
    assert m_eth.line.has_unbound_leaves() is False

    bb_tf = bbands(20, 2.0).tf("1d")
    m_tf = macd(12, 26, 9).tf("1d")
    assert isinstance(bb_tf.width, TimeframeExpr) and bb_tf.width.timeframe == "1d"
    assert isinstance(m_tf.hist, TimeframeExpr) and m_tf.hist.timeframe == "1d"


def test_strategy_inspect_cse_integration_across_ta_nodes() -> None:
    from naughty.strategy import Strategy

    @indicator(window="period", warmup="period")
    def hurst_udf(x: np.ndarray, period: int = 30) -> float:
        return float(np.mean(x))

    bb = bbands(20, 2.0)
    st_btc = stoch(14, 3).on("BTCUSDT")
    strat = (
        Strategy("ta_cse_check")
        .long(
            enter=(close > bb.upper) & (hurst_udf(close, period=40).tf("4h") > 0.5),
            exit=(close < bb.lower) | (st_btc.k < st_btc.d),
        )
        .size(pct_equity=0.25)
        .stop_loss(offset=atr(14) * 2.0)
        .watch(mid=bb.mid, adx_val=adx(14))
    )

    plan = strat.inspect(timeframe="1h")
    bb_roots = [s for s in plan.slots if isinstance(s.expr, BBandsNode)]
    stoch_roots = [s for s in plan.slots if isinstance(s.expr, StochNode)]
    assert len(bb_roots) == 1  # upper, lower, mid share ONE BBandsNode CSE slot!
    assert len(stoch_roots) == 1  # st_btc.k and st_btc.d share ONE StochNode CSE slot!
    assert stoch_roots[0].symbol_scope == "BTCUSDT"
    assert plan.warmup_by_tf["1h"] == 28  # adx(14) -> 28 bars on 1h
    assert plan.warmup_by_tf["4h"] == 40  # hurst_udf(period=40) -> 40 bars on 4h
    assert "BTCUSDT" in plan.referenced_symbols
