"""Unit and numerical parity tests for naughty.ta AST nodes, CSE structs, UDFs, and evaluators."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.indicators import ExponentialMovingAverage, KeltnerChannel

import naughty as nt
from naughty.compiler._primitives import (
    _extract_multi_output_values,
    _make_multi_output_spec,
)
from naughty.compiler.precompute import precompute_backtest_tape
from naughty.compiler.tape import _compile_tape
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
from naughty.strategy import Strategy
from naughty.ta import (
    AdxExpr,
    AtrExpr,
    BBandsNode,
    BBandsOutput,
    DemaExpr,
    DonchianNode,
    DonchianOutput,
    EmaExpr,
    EwmaExpr,
    HmaExpr,
    KamaExpr,
    KeltnerNode,
    KeltnerOutput,
    MacdNode,
    MacdOutput,
    MultiOutputRoot,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RingBuffer,
    RmaExpr,
    RollingBetaExpr,
    RollingOp,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StochNode,
    StochOutput,
    StreamingAdx,
    StreamingEwma,
    StreamingRollingBeta,
    StreamingRollingStats,
    StreamingStatOp,
    StreamingUdf,
    UdfExpr,
    UdfIndicator,
    WmaExpr,
    adx,
    atr,
    bbands,
    close,
    compute_bbands_width,
    dema,
    donchian,
    ema,
    ewma,
    high,
    highest,
    hma,
    indicator,
    kama,
    keltner,
    low,
    lowest,
    macd,
    median,
    ret,
    ret_vol,
    rma,
    rolling_beta,
    rolling_max,
    rolling_min,
    rsi,
    sma,
    sma_atr,
    std,
    stoch,
    sum_,
    volume,
    vwma,
    wma,
    zscore,
)


def test_single_series_ta_nodes_ewma_vwma_and_cse_equality() -> None:
    s_top = sma(20)
    s_kw = sma(period=20)
    s_explicit = sma(close, 20)
    s_method = close.sma(20)

    assert isinstance(s_top, SmaExpr) and s_top.dtype is ExprDType.FLOAT
    assert s_top.intrinsic_warmup() == 20 and s_top.children() == (close,)

    # DSL `==` builds a BinaryExpr rather than Python bool
    eq_node = s_top == s_method
    assert isinstance(eq_node, BinaryExpr) and eq_node.op is BinaryOp.EQ
    with pytest.raises(TypeError, match="Expr cannot be evaluated as a Python bool"):
        bool(eq_node)

    # Structural & ScopedExprKey CSE deduplication across call styles
    assert s_top.structural_eq(s_kw) and s_top.structural_eq(s_explicit)
    assert s_top.structural_eq(s_method)
    cse_set = {
        ScopedExprKey.of(s_top, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_kw, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_explicit, "BTCUSDT", "1h"),
        ScopedExprKey.of(s_method, "BTCUSDT", "1h"),
    }
    assert len(cse_set) == 1

    # Chained & custom-source indicators
    vol_sma = sma(volume, 15)
    assert vol_sma.structural_eq(volume.sma(15))
    assert not vol_sma.structural_eq(sma(15))

    smoothed_rsi = rsi(14).ema(5)
    assert isinstance(smoothed_rsi, EmaExpr) and isinstance(smoothed_rsi.source, RsiExpr)
    assert smoothed_rsi.intrinsic_warmup() == 5 and smoothed_rsi.source.intrinsic_warmup() == 14
    assert rsi().structural_eq(close.rsi(14))
    assert ema(volume, 50).structural_eq(volume.ema(50))

    # Extended Rust-backed moving averages: rma, wma, dema, hma, kama
    assert isinstance(rma(14), RmaExpr) and rma(14).structural_eq(close.rma(14))
    assert isinstance(wma(10), WmaExpr) and wma(10).structural_eq(close.wma(10))
    assert isinstance(dema(10), DemaExpr) and dema(10).structural_eq(close.dema(10))
    assert isinstance(hma(9), HmaExpr) and hma(9).structural_eq(close.hma(9))
    k_node = kama(close, 10, 2, 30)
    assert isinstance(k_node, KamaExpr) and k_node.structural_eq(close.kama(10, 2, 30))
    assert k_node.on("BTCUSDT").referenced_symbols() == frozenset({"BTCUSDT"})

    # EWMA decay parameter conversions (alpha / span / halflife / com)
    ew_a = ewma(alpha=0.2, min_periods=3)
    ew_span = close.ewma(span=9.0, min_periods=3)
    ew_com = ewma(close, com=4.0, min_periods=3)
    ew_hl = ewma(close, halflife=1.0)
    assert isinstance(ew_a, EwmaExpr) and ew_a.intrinsic_warmup() == 3
    assert isinstance(ew_span, EwmaExpr) and ew_span.alpha == pytest.approx(0.2)
    assert ew_com.alpha == pytest.approx(0.2)
    assert ew_hl.alpha == pytest.approx(0.5)
    assert ew_a.structural_eq(ew_span) and ew_a.structural_eq(ew_com)

    # VWMA propagates single-symbol binding to implicit volume, leaves multi-symbol unbound
    v_unbound = vwma(5)
    assert v_unbound.structural_eq(close.vwma(5))
    assert v_unbound.has_unbound_leaves() is True

    v_btc = close["BTCUSDT"].vwma(5)
    assert v_btc.has_unbound_leaves() is False
    assert v_btc.referenced_symbols() == frozenset({"BTCUSDT"})

    v_pair = (close["BTCUSDT"] + close["ETHUSDT"]).vwma(5)
    assert v_pair.has_unbound_leaves() is True
    assert v_pair.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})


def test_single_series_validation_errors() -> None:
    cond = close > 100.0
    for fn in (sma, ema, rsi, rma, wma, dema, vwma):
        for bad_call in [
            lambda f=fn: f(0),
            lambda f=fn: f(-3),
            lambda f=fn: f(cast("Any", True)),
            lambda f=fn: f(cast("Any", cond), 10),
            lambda f=fn: cast("Any", f)(20, 10),
        ]:
            with pytest.raises(InvalidExprError):
                bad_call()

    for bad in [
        lambda: cast("Any", sma)(close),
        lambda: cond.sma(10),
        lambda: hma(1),
        lambda: kama(close, period=0),
        lambda: kama(close, fast_period=0),
        lambda: kama(close, slow_period=1),
        lambda: ewma(close),  # missing decay parameter
        lambda: ewma(close, alpha=0.2, span=9.0),  # ambiguous multiple decay params
        lambda: ewma(close, alpha=0.0),
        lambda: ewma(close, alpha=1.1),
        lambda: ewma(close, alpha=float("nan")),
        lambda: ewma(close, span=0.5),
        lambda: ewma(close, halflife=0.0),
        lambda: ewma(close, com=-0.1),
        lambda: ewma(close, com=cast("Any", False)),
        lambda: ewma(close, alpha=0.5, min_periods=0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_ohlc_implicit_scope_atr_and_adx_scoping() -> None:
    a = atr(14)
    a_sma = sma_atr(14)
    a_ema = atr(14, method="ema")
    d = adx(14)

    assert isinstance(a, AtrExpr) and a.method == "wilder" and a.intrinsic_warmup() == 14
    assert a_sma.structural_eq(atr(14, method="sma"))
    assert a_ema.method == "ema"
    assert isinstance(d, AdxExpr) and d.intrinsic_warmup() == 28
    assert a.children() == (high, low, close) and d.children() == (high, low, close)
    assert a.has_unbound_leaves() is True and a.symbol is None

    a_btc = a.on("BTCUSDT")
    d_btc = d.on("BTCUSDT")
    assert a_btc.symbol == "BTCUSDT" and d_btc.symbol == "BTCUSDT"
    assert a_btc.has_unbound_leaves() is False and d_btc.has_unbound_leaves() is False
    assert a_btc.referenced_symbols() == frozenset({"BTCUSDT"})
    assert tuple(c.cse_key() for c in a_btc.children()) == (
        high["BTCUSDT"].cse_key(),
        low["BTCUSDT"].cse_key(),
        close["BTCUSDT"].cse_key(),
    )

    # Mixed-symbol OHLC node reports .symbol as None
    mixed_atr = AtrExpr(high["BTCUSDT"], low["ETHUSDT"], close["ETHUSDT"], period=14)
    assert mixed_atr.symbol is None

    with pytest.raises(InvalidExprError, match="Cannot rebind already fully bound expression"):
        a_btc.on("ETHUSDT")
    with pytest.raises(InvalidExprError, match="Cannot rebind already fully bound expression"):
        d_btc.on("ETHUSDT")

    for bad in [
        lambda: atr(0),
        lambda: adx(0),
        lambda: atr(cast("Any", False)),
        lambda: atr(14, method=cast("Any", "wma")),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_multi_output_bbands_macd_stoch_keltner_donchian_cse_and_scoping() -> None:
    # 1. Bollinger Bands: single-root CSE, aliases, pct_b source fidelity, .on()/.tf(), validation
    bb1 = bbands(20, 2.0)
    bb2 = close.bbands(20, 2.0)
    bb_default = bbands()
    bb_kw = bbands(period=20, k=2.0)
    bb_vol = bbands(volume, 30, 2.5, ddof=0, ma="ema")

    assert isinstance(bb1, BBandsOutput)
    u, m, lo, w = bb1
    assert isinstance(u, OutputFieldExpr) and isinstance(u.root, BBandsNode)
    assert isinstance(u.root, MultiOutputRoot)
    assert isinstance(m, OutputFieldExpr) and isinstance(lo, OutputFieldExpr)
    assert isinstance(w, OutputFieldExpr)
    assert u.root is m.root is lo.root is w.root
    assert bb1.middle is bb1.mid
    assert u.root.intrinsic_warmup() == 20 and u.intrinsic_warmup() == 0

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

    # Custom source & ddof/ma variants; pct_b uses root.source (volume), not hardcoded close
    assert isinstance(bb_vol.upper, OutputFieldExpr) and isinstance(bb_vol.upper.root, BBandsNode)
    assert bb_vol.upper.root.ddof == 0 and bb_vol.upper.root.ma == "ema"
    assert bb_vol.upper.structural_eq(volume.bbands(30, 2.5, ddof=0, ma="ema").upper)
    assert bb_vol.pct_b.structural_eq((volume - bb_vol.lower) / (bb_vol.upper - bb_vol.lower))

    bb_eth = bb1.on("ETHUSDT")
    assert isinstance(bb_eth.upper, OutputFieldExpr) and isinstance(bb_eth.lower, OutputFieldExpr)
    assert bb_eth.upper.root is bb_eth.lower.root
    assert bb_eth.upper.referenced_symbols() == frozenset({"ETHUSDT"})
    assert bb_eth.upper.has_unbound_leaves() is False
    assert bb_eth.pct_b.referenced_symbols() == frozenset({"ETHUSDT"})
    assert isinstance(bb1.tf("1d").width, TimeframeExpr)

    assert compute_bbands_width(110.0, 100.0, 90.0) == pytest.approx(0.20)
    assert math.isnan(compute_bbands_width(10.0, 0.0, -10.0))
    assert math.isnan(compute_bbands_width(math.nan, 100.0, 90.0))
    assert math.isnan(compute_bbands_width(math.inf, 100.0, 90.0))

    # 2. MACD: single-root CSE, call styles, .on()/.tf(), fast < slow guard
    m1 = macd(12, 26, 9)
    m2 = macd(close, 12, 26, 9)
    m3 = close.macd(12, 26, 9)
    m_kw = macd(fast=8, slow=21, signal=5)
    m_pos = macd(8, 21, 5)

    assert isinstance(m1, MacdOutput)
    assert isinstance(m1.line, OutputFieldExpr) and isinstance(m1.signal, OutputFieldExpr)
    assert isinstance(m1.hist, OutputFieldExpr) and isinstance(m1.line.root, MacdNode)
    assert m1.line.root is m1.signal.root is m1.hist.root
    assert m1.line.root.intrinsic_warmup() == 26 + 9 - 1
    assert m1.line.structural_eq(m2.line) and m1.hist.structural_eq(m3.hist)
    assert m_kw.signal.structural_eq(m_pos.signal)

    m_eth = m1.on("ETHUSDT")
    assert isinstance(m_eth.line, OutputFieldExpr) and isinstance(m_eth.signal, OutputFieldExpr)
    assert m_eth.line.root is m_eth.signal.root
    assert isinstance(m_eth.line.root, MacdNode)
    m_root = m_eth.line.root
    assert (m_root.fast_period, m_root.slow_period, m_root.signal_period) == (12, 26, 9)
    assert m_eth.line.referenced_symbols() == frozenset({"ETHUSDT"})
    assert isinstance(m1.tf("1d").hist, TimeframeExpr)

    # 3. Stochastic: single-root CSE, .on() preserves shared root, .tf()
    st = stoch(14, 3)
    assert isinstance(st, StochOutput)
    assert isinstance(st.k, OutputFieldExpr) and isinstance(st.d, OutputFieldExpr)
    assert isinstance(st.k.root, StochNode) and st.k.root is st.d.root
    assert st.k.root.intrinsic_warmup() == 14 + 3 - 1 and st.k.root.symbol is None

    st_btc = st.on("BTCUSDT")
    k_btc_direct = st.k.on("BTCUSDT")
    assert isinstance(st_btc.k, OutputFieldExpr) and isinstance(st_btc.d, OutputFieldExpr)
    assert isinstance(k_btc_direct, OutputFieldExpr)
    assert st_btc.k.root is st_btc.d.root
    assert isinstance(st_btc.k.root, StochNode) and st_btc.k.root.symbol == "BTCUSDT"
    assert st_btc.k.structural_eq(k_btc_direct)
    assert ScopedExprKey.of(st_btc.k.root) == ScopedExprKey.of(k_btc_direct.root)
    st_4h = st.tf("4h")
    assert isinstance(st_4h.k, TimeframeExpr) and st_4h.k.timeframe == "4h"

    # 4. Keltner (single KeltnerNode vs split atr_period EMA+ATR) & Donchian
    kc = keltner(20, 2.0)
    assert isinstance(kc, KeltnerOutput) and kc.mid is kc.middle
    assert isinstance(kc.middle, OutputFieldExpr) and isinstance(kc.upper, OutputFieldExpr)
    assert isinstance(kc.lower, OutputFieldExpr) and isinstance(kc.middle.root, KeltnerNode)
    assert kc.middle.root is kc.upper.root is kc.lower.root
    assert kc.middle.root.intrinsic_warmup() == 20
    kc_btc = kc.on("BTCUSDT")
    assert isinstance(kc_btc.middle, OutputFieldExpr) and isinstance(kc_btc.upper, OutputFieldExpr)
    assert kc_btc.middle.root is kc_btc.upper.root
    assert kc_btc.middle.referenced_symbols() == frozenset({"BTCUSDT"})
    assert isinstance(kc.tf("1h").lower, TimeframeExpr)

    kc_split = keltner(20, 1.5, atr_period=10)
    assert isinstance(kc_split.middle, OutputFieldExpr)
    assert isinstance(kc_split.upper, OutputFieldExpr)
    assert isinstance(kc_split.lower, OutputFieldExpr)
    assert isinstance(kc_split.middle.root, KeltnerNode)
    assert kc_split.middle.root is kc_split.upper.root is kc_split.lower.root
    assert kc_split.middle.root.period == 20 and kc_split.middle.root.atr_period == 10
    assert kc_split.middle.root.intrinsic_warmup() == 20
    kc_split_btc = kc_split.on("BTCUSDT")
    assert kc_split_btc.upper.referenced_symbols() == frozenset({"BTCUSDT"})
    kc_long_atr = keltner(10, 1.5, atr_period=20)
    assert isinstance(kc_long_atr.middle, OutputFieldExpr)
    assert isinstance(kc_long_atr.middle.root, KeltnerNode)
    assert kc_long_atr.middle.root.intrinsic_warmup() == 20
    kc_eq = keltner(20, 2.0, atr_period=20)
    assert kc_eq.middle.structural_eq(kc.middle)

    dc = donchian(15)
    assert isinstance(dc, DonchianOutput) and dc.mid is dc.middle
    assert isinstance(dc.middle, OutputFieldExpr) and isinstance(dc.upper, OutputFieldExpr)
    assert isinstance(dc.middle.root, DonchianNode) and dc.middle.root is dc.upper.root
    assert dc.middle.root.intrinsic_warmup() == 15
    dc_btc = dc.on("BTCUSDT")
    assert isinstance(dc_btc.middle, OutputFieldExpr) and isinstance(dc_btc.lower, OutputFieldExpr)
    assert dc_btc.middle.root is dc_btc.lower.root
    assert dc_btc.middle.referenced_symbols() == frozenset({"BTCUSDT"})
    assert isinstance(dc.tf("4h").upper, TimeframeExpr)

    st_k_root = st.k.root
    # Validation across multi-output builders & OutputFieldExpr
    for bad in [
        lambda: macd(26, 12, 9),
        lambda: macd(12, 12, 9),
        lambda: cast("Any", macd)(12, fast=12),
        lambda: cast("Any", macd)(12, 26, 9, 5),
        lambda: bbands(20, k=0.0),
        lambda: bbands(20, k=float("nan")),
        lambda: bbands(20, ddof=2),
        lambda: bbands(20, ma=cast("Any", "wma")),
        lambda: cast("Any", bbands)(20, period=20),
        lambda: keltner(0, 2.0),
        lambda: keltner(20, 0.0),
        lambda: keltner(20, 2.0, atr_period=0),
        lambda: donchian(0),
        lambda: st_btc.on("ETHUSDT"),
        lambda: OutputFieldExpr(st_k_root, "upper"),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_rolling_and_return_ast_nodes_and_partial_scoping() -> None:
    r1 = close.ret()
    r5_log = close.ret(5, log=True)
    rv = close.ret_vol(20, log=True)
    sd = close.std(20)
    sd_pop1 = close.std(1, ddof=0)
    md = close.median(5)
    sm = volume.sum(10)
    zs = close.zscore(60)
    mn = low.min(10)
    mx = high.max(10)

    assert isinstance(r1, RetExpr) and r1.n == 1 and r1.is_log is False
    assert r1.structural_eq(ret())
    assert isinstance(r5_log, RetExpr) and r5_log.n == 5 and r5_log.is_log is True
    assert r5_log.structural_eq(ret(5, log=True))
    assert r5_log.structural_eq(RetExpr(close, 5, is_log=True))
    assert r5_log.intrinsic_warmup() == 5

    # Ensure Expr.log() natural logarithm method is NOT shadowed on RetExpr or RetVolExpr
    ln_direct = close.ret(1).log()
    ln_rv = rv.log()
    assert isinstance((1.0 + close.ret(1)).log(), UnaryExpr)
    assert isinstance(ln_direct, UnaryExpr) and ln_direct.op is UnaryOp.LOG
    assert isinstance(ln_rv, UnaryExpr) and ln_rv.op is UnaryOp.LOG

    assert isinstance(rv, RetVolExpr) and rv.intrinsic_warmup() == 20
    assert rv.structural_eq(ret_vol(20, log=True))
    assert isinstance(sd, RollingStatExpr) and sd.op is RollingOp.STD and sd.ddof == 1
    assert sd.structural_eq(std(20))
    assert isinstance(sd_pop1, RollingStatExpr) and sd_pop1.window == 1 and sd_pop1.ddof == 0
    assert sd_pop1.structural_eq(std(1, ddof=0))
    assert isinstance(md, RollingStatExpr) and md.op is RollingOp.MEDIAN
    assert md.structural_eq(median(5))
    assert isinstance(sm, RollingStatExpr) and sm.op is RollingOp.SUM
    assert sm.structural_eq(sum_(volume, 10))
    assert isinstance(zs, RollingStatExpr) and zs.op is RollingOp.ZSCORE
    assert zs.structural_eq(zscore(60))
    assert mn.structural_eq(rolling_min(low, 10)) and mn.structural_eq(lowest(low, 10))
    assert mx.structural_eq(rolling_max(high, 10)) and mx.structural_eq(highest(high, 10))
    assert low.min(1).intrinsic_warmup() == 1 and high.max(1).intrinsic_warmup() == 1

    # Partial symbol rebinding & scalar coercion on RollingBetaExpr
    spread_beta = close.ret(1).rolling_beta(close["BTCUSDT"].ret(1), 60)
    assert isinstance(spread_beta, RollingBetaExpr) and spread_beta.intrinsic_warmup() == 60
    assert spread_beta.has_unbound_leaves() is True
    assert spread_beta.referenced_symbols() == frozenset({"BTCUSDT"})

    bound_beta = spread_beta.on("ETHUSDT")
    assert bound_beta.has_unbound_leaves() is False
    assert bound_beta.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    assert bound_beta.y.structural_eq(close["ETHUSDT"].ret(1))
    assert bound_beta.x.structural_eq(close["BTCUSDT"].ret(1))

    scalar_beta = rolling_beta(close, 1.0, 10)
    assert isinstance(scalar_beta, RollingBetaExpr)

    for bad in [
        lambda: close.ret(0),
        lambda: close.ret_vol(1),
        lambda: close.std(1),
        lambda: close.std(5, ddof=2),
        lambda: close.std(5, ddof=cast("Any", True)),
        lambda: close.median(0),
        lambda: close.sum(0),
        lambda: close.zscore(1),
        lambda: close.min(0),
        lambda: close.max(0),
        lambda: close.rolling_beta(volume, 1),
        lambda: rolling_beta(close, cast("Any", True), 10),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_udf_indicator_dynamic_window_warmup_scoping_and_validation() -> None:
    @indicator(window="period")
    def default_warmup_udf(x: np.ndarray, period: int = 12) -> float:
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

    @indicator(window=lambda: 4, warmup=lambda **kw: int(kw["mult"]) * 4)
    def kw_warmup_udf(x: np.ndarray, mult: int = 3) -> float:
        return float(x[-1] * mult)

    assert isinstance(default_warmup_udf, UdfIndicator)
    u_default = default_warmup_udf(close)
    u_40 = default_warmup_udf(close, period=40)
    u_40_pos = default_warmup_udf(close, 40)

    assert isinstance(u_default, UdfExpr) and u_default.window == 12 and u_default.warmup == 12
    assert u_40.window == 40 and u_40.warmup == 40
    assert u_40.structural_eq(u_40_pos)
    assert ScopedExprKey.of(u_40, "BTCUSDT", "4h") == ScopedExprKey.of(u_40_pos, "BTCUSDT", "4h")
    assert ScopedExprKey.of(u_default, "BTCUSDT", "4h") != ScopedExprKey.of(u_40, "BTCUSDT", "4h")

    kw_u = kw_warmup_udf(close, mult=2)
    assert kw_u.window == 4 and kw_u.warmup == 8

    # Composes with comparisons, .tf(), and .on()
    regime = (default_warmup_udf(close, period=40) > 0.55).tf("4h").on("BTCUSDT")
    assert regime.dtype is ExprDType.BOOL and regime.has_unbound_leaves() is False
    assert regime.referenced_symbols() == frozenset({"BTCUSDT"})

    eff = hl_efficiency(high, low, close, period=25, power=1.5)
    assert eff.window == 25 and eff.warmup == 50 and eff.children() == (high, low, close)
    eff_btc = eff.on("BTCUSDT")
    assert tuple(c.cse_key() for c in eff_btc.children()) == (
        BarField("high", "BTCUSDT").cse_key(),
        BarField("low", "BTCUSDT").cse_key(),
        BarField("close", "BTCUSDT").cse_key(),
    )

    va = varargs_spread(high, low, scale=0.5)
    assert va.window == 5 and va.warmup == 8
    assert va.inputs == (high, low) and va.params == (("scale", 0.5),)

    @indicator(window="period", warmup=lambda period: period - 1)
    def bad_warmup(x: np.ndarray, period: int = 10) -> float:
        return float(x[-1])

    @indicator(window=3)
    def unhashable_udf(x: np.ndarray, weights: object = None) -> float:
        return float(x[-1])

    @indicator(window=3)
    def scalar_before_series(k: int, x: np.ndarray) -> float:
        return float(x[-1] * k)

    @indicator(window=3)
    def kw_series(x: np.ndarray, **kwargs: Any) -> float:
        return float(x[-1])

    @indicator(window="missing_param")
    def missing_window_param(x: np.ndarray, period: int = 5) -> float:
        return float(x[-1])

    for bad in [
        lambda: default_warmup_udf(close, period=0),
        lambda: bad_warmup(close, period=10),
        lambda: default_warmup_udf(cast("Any", close > 0)),
        lambda: unhashable_udf(close, weights=[1, 2, 3]),
        lambda: scalar_before_series(2, cast("Any", close)),
        lambda: varargs_spread(scale=1.0),  # zero series inputs
        lambda: kw_series(close, extra=high),  # Expr inside **kwargs
        lambda: missing_window_param(close, period=5),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_ring_buffer_operations_and_edge_cases() -> None:
    with pytest.raises(InvalidExprError):
        RingBuffer(0)

    rb = RingBuffer(3)
    assert rb.count == 0 and not rb.full
    assert math.isnan(rb.oldest()) and math.isnan(rb.latest())
    assert math.isnan(rb.lag(0)) and math.isnan(rb.lag(-1))
    assert rb.to_array().shape == (0,)

    assert math.isnan(rb.push(10.0))
    assert math.isnan(rb.push(20.0))
    assert rb.count == 2 and not rb.full
    assert rb.oldest() == 10.0 and rb.latest() == 20.0
    assert rb.lag(0) == 20.0 and rb.lag(1) == 10.0 and math.isnan(rb.lag(2))

    # Partial to_array with matching scratch buffer
    part_scratch = np.empty(2, dtype=np.float64)
    assert rb.to_array(part_scratch) is part_scratch
    np.testing.assert_array_equal(part_scratch, np.array([10.0, 20.0]))

    # Full at head == 0 (exact capacity fill)
    assert math.isnan(rb.push(30.0))
    assert rb.full and rb.count == 3
    scratch = np.empty(3, dtype=np.float64)
    out0 = rb.to_array(scratch)
    assert out0 is scratch
    np.testing.assert_array_equal(out0, np.array([10.0, 20.0, 30.0]))

    # Wrap-around (head != 0) & eviction
    assert rb.push(40.0) == 10.0
    assert rb.oldest() == 20.0 and rb.latest() == 40.0
    assert rb.lag(0) == 40.0 and rb.lag(1) == 30.0 and rb.lag(2) == 20.0
    np.testing.assert_array_equal(rb.to_array(scratch), np.array([20.0, 30.0, 40.0]))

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

    # 3a. Exact std (ddof=1 and ddof=0) & zscore parity against Pandas
    ev_std_px = StreamingRollingStats(StreamingStatOp.STD, 25, ddof=1)
    ev_std0_px = StreamingRollingStats.from_expr(close.std(25, ddof=0))
    ev_zs_px = StreamingRollingStats.from_expr(close.zscore(25))
    got_std_px = np.array([ev_std_px.update(float(v)) for v in prices])
    got_std0_px = np.array([ev_std0_px.update(float(v)) for v in prices])
    got_zs_px = np.array([ev_zs_px.update(float(v)) for v in prices])
    exp_std_px = s_px.rolling(25).std(ddof=1).to_numpy()
    exp_std0_px = s_px.rolling(25).std(ddof=0).to_numpy()
    exp_zs_px = ((s_px - s_px.rolling(25).mean()) / exp_std_px).to_numpy()
    np.testing.assert_allclose(got_std_px, exp_std_px, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_std0_px, exp_std0_px, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_zs_px, exp_zs_px, rtol=1e-11, atol=1e-12, equal_nan=True)

    # std(window=1, ddof=0) is exact 0.0 immediately
    ev_std1 = StreamingRollingStats("std", 1, ddof=0)
    assert ev_std1.update(42.0) == 0.0 and ev_std1.initialized is True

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
    assert out_std_c[-1] == 0.0 and math.isnan(out_zs_c[-1])

    # 4. Monotonic deque rolling min & max
    ev_min = StreamingRollingStats.from_expr(low.min(15))
    ev_max = StreamingRollingStats.from_expr(high.max(15))
    got_min = np.array([ev_min.update(float(p)) for p in prices])
    got_max = np.array([ev_max.update(float(p)) for p in prices])
    np.testing.assert_array_equal(got_min, s_px.rolling(15).min().to_numpy())
    np.testing.assert_array_equal(got_max, s_px.rolling(15).max().to_numpy())

    # 5. Rolling median (odd, even, window=1) & sum (exercising periodic >256-bar resync)
    ev_med_odd = StreamingRollingStats.from_expr(close.median(7))
    ev_med_even = StreamingRollingStats.from_expr(close.median(8))
    ev_sum = StreamingRollingStats.from_expr(close.sum(10))
    got_med_odd = np.array([ev_med_odd.update(float(p)) for p in prices])
    got_med_even = np.array([ev_med_even.update(float(p)) for p in prices])
    got_sum = np.array([ev_sum.update(float(p)) for p in prices])
    np.testing.assert_allclose(
        got_med_odd, s_px.rolling(7).median().to_numpy(), rtol=1e-13, atol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        got_med_even, s_px.rolling(8).median().to_numpy(), rtol=1e-13, atol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        got_sum, s_px.rolling(10).sum().to_numpy(), rtol=1e-11, atol=1e-11, equal_nan=True
    )
    assert StreamingRollingStats("median", 1).update(9.5) == 9.5
    ev_sum.reset()
    assert not ev_sum.initialized and math.isnan(ev_sum.value)

    # 6. NaN-gating does not poison state; from_expr rejects non-rolling AST nodes
    ev_nan = StreamingRollingStats("std", 3)
    assert math.isnan(ev_nan.update(math.nan))
    assert math.isnan(ev_nan.update(10.0))
    assert math.isnan(ev_nan.update(math.nan))
    assert math.isnan(ev_nan.update(20.0))
    assert ev_nan.update(30.0) == pytest.approx(float(np.std([10.0, 20.0, 30.0], ddof=1)))

    with pytest.raises(InvalidExprError):
        StreamingRollingStats.from_expr(sma(10))
    with pytest.raises(InvalidExprError):
        StreamingRollingStats(cast("Any", "bogus"), 5)


def test_streaming_ewma_and_bbands_parity_and_guards() -> None:
    rng = np.random.default_rng(314)
    vals = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=80))

    # StreamingEwma: exact recurrence, min_periods gating, NaN-gating, alpha=1.0 identity, reset
    ew = StreamingEwma(alpha=0.25, min_periods=3)
    assert math.isnan(ew.update(math.nan))
    ref = math.nan
    for idx, v in enumerate(vals):
        # Inject an intermittent NaN mid-stream -> must emit NaN without altering state
        if idx == 10:
            assert math.isnan(ew.update(math.nan))
        got = ew.update(float(v))
        ref = float(v) if idx == 0 else (0.25 * float(v) + 0.75 * ref)
        if idx < 2:
            assert math.isnan(got) and not ew.initialized
        else:
            assert got == pytest.approx(ref, rel=1e-13, abs=1e-13)
            assert ew.initialized is True and ew.value == pytest.approx(ref)

    ew.reset()
    assert not ew.initialized and math.isnan(ew.value)
    ew_id = StreamingEwma(alpha=1.0, min_periods=1)
    assert ew_id.update(12.5) == 12.5 and ew_id.update(-3.0) == -3.0

    # Unified Rust BollingerBands via _make_multi_output_spec: sma (ddof=0/1), ema (ddof=0/1), p=1
    spec_s0 = _make_multi_output_spec(BBandsNode(source=close, period=10, k=2.0, ddof=0, ma="sma"))
    spec_s1 = _make_multi_output_spec(BBandsNode(source=close, period=10, k=2.0, ddof=1, ma="sma"))
    spec_e0 = _make_multi_output_spec(BBandsNode(source=close, period=10, k=1.5, ddof=0, ma="ema"))
    spec_e1 = _make_multi_output_spec(BBandsNode(source=close, period=10, k=1.5, ddof=1, ma="ema"))
    bb_s0, bb_s1, bb_e0, bb_e1 = spec_s0[3](), spec_s1[3](), spec_e0[3](), spec_e1[3]()
    ema_nt = ExponentialMovingAverage(10)

    for idx, v in enumerate(vals):
        fv = float(v)
        bb_s0.update_raw(fv)
        bb_s1.update_raw(fv)
        bb_e0.update_raw(fv)
        bb_e1.update_raw(fv)
        ema_nt.update_raw(fv)
        if idx < 9:
            assert not bb_s0.initialized and not bb_s1.initialized
            assert not bb_e0.initialized and not bb_e1.initialized
        else:
            win = vals[idx - 9 : idx + 1]
            mu = float(np.mean(win))
            sd0 = float(np.std(win, ddof=0))
            sd1 = float(np.std(win, ddof=1))
            u_s0, m_s0, l_s0, w_s0 = _extract_multi_output_values(spec_s0[0], bb_s0)
            u_s1, m_s1, l_s1, w_s1 = _extract_multi_output_values(spec_s1[0], bb_s1)
            u_e0, m_e0, l_e0, w_e0 = _extract_multi_output_values(spec_e0[0], bb_e0)
            u_e1, m_e1, l_e1, w_e1 = _extract_multi_output_values(spec_e1[0], bb_e1)
            assert m_s0 == pytest.approx(mu)
            assert u_s0 == pytest.approx(mu + 2.0 * sd0)
            assert l_s0 == pytest.approx(mu - 2.0 * sd0)
            assert w_s0 == pytest.approx((4.0 * sd0) / mu)
            assert m_s1 == pytest.approx(mu)
            assert u_s1 == pytest.approx(mu + 2.0 * sd1)
            assert l_s1 == pytest.approx(mu - 2.0 * sd1)
            assert w_s1 == pytest.approx((4.0 * sd1) / mu)
            # Unified NT BollingerBands(Exponential): EMA middle + RMS deviation around EMA
            em = float(ema_nt.value)
            rms_e0 = float(np.sqrt(np.mean((win - em) ** 2)))
            rms_e1 = rms_e0 * math.sqrt(10.0 / 9.0)
            assert m_e0 == pytest.approx(em) and m_e1 == pytest.approx(em)
            assert u_e0 == pytest.approx(em + 1.5 * rms_e0)
            assert l_e0 == pytest.approx(em - 1.5 * rms_e0)
            assert w_e0 == pytest.approx((3.0 * rms_e0) / em)
            assert u_e1 == pytest.approx(em + 1.5 * rms_e1)
            assert l_e1 == pytest.approx(em - 1.5 * rms_e1)
            assert w_e1 == pytest.approx((3.0 * rms_e1) / em)

    bb_s0.reset()
    bb_s1.reset()
    bb_e0.reset()
    bb_e1.reset()
    assert not bb_s0.initialized and not bb_s1.initialized
    assert not bb_e0.initialized and not bb_e1.initialized

    # period=1 -> sd == 0.0, upper == mid == lower; zero-mid -> width is NaN
    spec_p1 = _make_multi_output_spec(BBandsNode(source=close, period=1, k=2.0, ddof=1))
    bb1 = spec_p1[3]()
    bb1.update_raw(50.0)
    assert _extract_multi_output_values(spec_p1[0], bb1) == (50.0, 50.0, 50.0, 0.0)
    bb1.update_raw(0.0)
    u0, m0, l0, w0 = _extract_multi_output_values(spec_p1[0], bb1)
    assert (u0, m0, l0) == (0.0, 0.0, 0.0) and math.isnan(w0)

    # Verify KeltnerNode with atr_period != period delegates directly to Rust KeltnerChannel
    kc_spec = _make_multi_output_spec(
        KeltnerNode(high=high, low=low, close=close, period=10, mult=1.5, atr_period=5)
    )
    kc_ind = kc_spec[3]()
    kc_ref = KeltnerChannel(10, 1.5, atr_period=5)
    for v in vals:
        h_v, l_v, c_v = float(v) + 0.8, float(v) - 0.7, float(v)
        kc_ind.update_raw(h_v, l_v, c_v)
        kc_ref.update_raw(h_v, l_v, c_v)
        if kc_ind.initialized:
            assert _extract_multi_output_values(kc_spec[0], kc_ind) == (
                float(kc_ref.middle),
                float(kc_ref.upper),
                float(kc_ref.lower),
            )

    for bad in [
        lambda: StreamingEwma(alpha=0.0),
        lambda: StreamingEwma(alpha=1.5),
        lambda: StreamingEwma(alpha=0.2, min_periods=0),
        lambda: BBandsNode(source=close, period=0),
        lambda: BBandsNode(source=close, k=0.0),
        lambda: BBandsNode(source=close, ddof=2),
        lambda: BBandsNode(source=close, ma=cast("Any", "wma")),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_streaming_rolling_beta_numerical_parity_and_zero_var() -> None:
    rng = np.random.default_rng(123)
    n_bars = 600
    x = 1.0e8 + rng.normal(0.0, 1.5, size=n_bars)
    y = -50.0 + 1.75 * (x - 1.0e8) + rng.normal(0.0, 0.4, size=n_bars)

    win = 40
    ev_beta = StreamingRollingBeta.from_expr(close.rolling_beta(volume, win))
    got = np.empty(n_bars, dtype=np.float64)
    ref = np.full(n_bars, np.nan, dtype=np.float64)

    # NaN-gating before warmup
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

    # Post-spike flat-x plateau -> Var(x) == 0 -> beta is NaN
    ev_flat = StreamingRollingBeta(4)
    ev_flat.update(1.0, 100.0)
    ev_flat.update(2.0, 200.0)
    out = 0.0
    for y_v in (1.0, 2.0, 3.0, 4.0, 5.0):
        out = ev_flat.update(y_v, 42.0)
    assert math.isnan(out)

    ev_flat.reset()
    assert not ev_flat.initialized and math.isnan(ev_flat.value)
    with pytest.raises(InvalidExprError):
        StreamingRollingBeta.from_expr(sma(10))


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
        assert np.all(np.isnan(got[: 2 * p - 1])) and np.isfinite(got[2 * p - 1])
        assert ev.initialized is True
        assert 0.0 <= ev.plus_di <= 100.0 and 0.0 <= ev.minus_di <= 100.0
        finite_vals = got[2 * p - 1 :]
        assert np.all((finite_vals >= 0.0) & (finite_vals <= 100.0))
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

        ev.reset()
        assert not ev.initialized and math.isnan(ev.value)
        assert math.isnan(ev.plus_di) and math.isnan(ev.minus_di)

    # Flat bars -> TR == 0 -> ADX == 0.0 without ZeroDivisionError
    ev_flat = StreamingAdx(3)
    vals = [ev_flat.update(50.0, 50.0, 50.0) for _ in range(8)]
    assert all(math.isnan(v) for v in vals[:5])
    assert vals[5] == 0.0 and vals[7] == 0.0

    with pytest.raises(InvalidExprError):
        StreamingAdx.from_expr(atr(14))


def test_streaming_udf_decoupled_warmup_readonly_and_guards() -> None:
    seen_writeable: list[bool] = []
    mutation_blocked = False

    @indicator(window="period", warmup=lambda period: period * 2)
    def weighted_hlc(
        h: np.ndarray,
        l_: np.ndarray,
        c: np.ndarray,
        period: int = 5,
        alpha: float = 0.5,
    ) -> float:
        nonlocal mutation_blocked
        seen_writeable.append(h.flags.writeable or l_.flags.writeable or c.flags.writeable)
        if not mutation_blocked:
            with pytest.raises(ValueError, match="read-only"):
                h[0] = -1.0
            mutation_blocked = True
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

    # NaN bar ignored cleanly; wrong arity raises InvalidExprError
    assert math.isnan(ev.update(math.nan, 50.0, 50.0)) and ev.valid_count == 0
    with pytest.raises(InvalidExprError, match="expected 3"):
        ev.update(50.0, 50.0)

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
    assert len(seen_writeable) == n - 7 and not any(seen_writeable) and mutation_blocked

    # Non-finite UDF return value (inf) is sanitized to NaN
    ev_inf = StreamingUdf(lambda _x: float("inf"), num_inputs=1, window=1)
    assert math.isnan(ev_inf.update(1.0)) and math.isnan(ev_inf.value)

    ev.reset()
    assert ev.valid_count == 0 and not ev.initialized and math.isnan(ev.value)
    with pytest.raises(InvalidExprError):
        StreamingUdf.from_expr(sma(5))


def test_streaming_factories_reset_and_domain_guards() -> None:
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
    assert ev_rv.update(121.0) == pytest.approx(0.0, abs=1e-14)

    ev_min1 = StreamingRollingStats.for_stat(RollingOp.MIN, 1)
    assert ev_min1.update(7.5) == 7.5 and ev_min1.initialized is True


def test_strategy_inspect_cse_integration_across_ta_nodes() -> None:
    @indicator(window="period", warmup="period")
    def hurst_udf(x: np.ndarray, period: int = 30) -> float:
        return float(np.mean(x))

    bb = bbands(20, 2.0)
    st_btc = stoch(14, 3).on("BTCUSDT")
    kc = keltner(15, 2.0)
    dc = donchian(10)
    strat = (
        Strategy("ta_cse_check")
        .long(
            enter=(close > bb.upper) & (hurst_udf(close, period=40).tf("4h") > 0.5),
            exit=(close < bb.lower) | (st_btc.k < st_btc.d),
        )
        .size(pct_equity=0.25)
        .stop_loss(offset=atr(14) * 2.0)
        .watch(
            mid=bb.mid,
            adx_val=adx(14),
            kc_u=kc.upper,
            kc_l=kc.lower,
            dc_u=dc.upper,
            dc_l=dc.lower,
        )
    )

    plan = strat.inspect(timeframe="1h")
    bb_roots = [s for s in plan.slots if isinstance(s.expr, BBandsNode)]
    stoch_roots = [s for s in plan.slots if isinstance(s.expr, StochNode)]
    kc_roots = [s for s in plan.slots if isinstance(s.expr, KeltnerNode)]
    dc_roots = [s for s in plan.slots if isinstance(s.expr, DonchianNode)]
    assert len(bb_roots) == 1  # upper, lower, mid share ONE BBandsNode CSE slot
    assert len(stoch_roots) == 1  # st_btc.k and st_btc.d share ONE StochNode CSE slot
    assert len(kc_roots) == 1  # kc.upper and kc.lower share ONE KeltnerNode CSE slot
    assert len(dc_roots) == 1  # dc.upper and dc.lower share ONE DonchianNode CSE slot
    assert stoch_roots[0].symbol_scope == "BTCUSDT"
    assert plan.warmup_by_tf["1h"] == 28  # adx(14) -> 28 bars on 1h
    assert plan.warmup_by_tf["4h"] == 40  # hurst_udf(period=40) -> 40 bars on 4h
    assert "BTCUSDT" in plan.referenced_symbols


def test_bbands_pct_b_preserves_source_and_tf_on_wrappers() -> None:
    bb_vol = bbands(volume, 20)
    bb_vol_tf = bb_vol.tf("1h")
    bb_vol_on = bb_vol.on("ETH")
    bb_vol_on_tf = bb_vol.on("ETH").tf("1h")
    bb_vol_tf_on = bb_vol.tf("1h").on("ETH")

    # 1. .tf("1h").pct_b wraps custom source (volume) in .tf("1h"), never falling back to close
    expected_tf = (volume.tf("1h") - bb_vol_tf.lower) / (bb_vol_tf.upper - bb_vol_tf.lower)
    assert bb_vol_tf.pct_b.structural_eq(expected_tf)
    assert bb_vol_tf.pct_b.has_tf_node() is True
    assert bb_vol_tf.pct_b.has_unbound_leaves() is True
    assert bb_vol_tf.pct_b.referenced_symbols() == frozenset()

    # 2. .on("ETH").pct_b binds custom source to ETH
    expected_on = (volume["ETH"] - bb_vol_on.lower) / (bb_vol_on.upper - bb_vol_on.lower)
    assert bb_vol_on.pct_b.structural_eq(expected_on)
    assert bb_vol_on.pct_b.has_tf_node() is False
    assert bb_vol_on.pct_b.has_unbound_leaves() is False
    assert bb_vol_on.pct_b.referenced_symbols() == frozenset({"ETH"})

    # 3. .on("ETH").tf("1h").pct_b and .tf("1h").on("ETH").pct_b are structurally identical
    expected_eth_tf = (volume["ETH"].tf("1h") - bb_vol_on_tf.lower) / (
        bb_vol_on_tf.upper - bb_vol_on_tf.lower
    )
    assert bb_vol_on_tf.pct_b.structural_eq(expected_eth_tf)
    assert bb_vol_tf_on.pct_b.structural_eq(expected_eth_tf)
    assert bb_vol_tf.pct_b.on("ETH").structural_eq(expected_eth_tf)
    for expr in (bb_vol_on_tf.pct_b, bb_vol_tf_on.pct_b):
        assert expr.has_tf_node() is True
        assert expr.has_unbound_leaves() is False
        assert expr.referenced_symbols() == frozenset({"ETH"})

    # 4. Shared CSE root identity preserved across .tf("1h").on("ETH") for all multi-output structs
    assert isinstance(bb_vol_tf_on.upper, TimeframeExpr)
    assert isinstance(bb_vol_tf_on.lower, TimeframeExpr)
    assert isinstance(bb_vol_tf_on.upper.operand, OutputFieldExpr)
    assert isinstance(bb_vol_tf_on.lower.operand, OutputFieldExpr)
    assert bb_vol_tf_on.upper.operand.root is bb_vol_tf_on.lower.operand.root

    m_tf_on = macd().tf("1h").on("ETH")
    assert isinstance(m_tf_on.line, TimeframeExpr) and isinstance(m_tf_on.hist, TimeframeExpr)
    assert isinstance(m_tf_on.line.operand, OutputFieldExpr)
    assert isinstance(m_tf_on.hist.operand, OutputFieldExpr)
    assert m_tf_on.line.operand.root is m_tf_on.hist.operand.root

    st_tf_on = stoch().tf("1h").on("ETH")
    assert isinstance(st_tf_on.k, TimeframeExpr) and isinstance(st_tf_on.d, TimeframeExpr)
    assert isinstance(st_tf_on.k.operand, OutputFieldExpr)
    assert isinstance(st_tf_on.d.operand, OutputFieldExpr)
    assert st_tf_on.k.operand.root is st_tf_on.d.operand.root

    kc_tf_on = keltner().tf("1h").on("ETH")
    assert isinstance(kc_tf_on.upper, TimeframeExpr) and isinstance(kc_tf_on.lower, TimeframeExpr)
    assert isinstance(kc_tf_on.upper.operand, OutputFieldExpr)
    assert isinstance(kc_tf_on.lower.operand, OutputFieldExpr)
    assert kc_tf_on.upper.operand.root is kc_tf_on.lower.operand.root

    dc_tf_on = donchian().tf("1h").on("ETH")
    assert isinstance(dc_tf_on.upper, TimeframeExpr) and isinstance(dc_tf_on.lower, TimeframeExpr)
    assert isinstance(dc_tf_on.upper.operand, OutputFieldExpr)
    assert isinstance(dc_tf_on.lower.operand, OutputFieldExpr)
    assert dc_tf_on.upper.operand.root is dc_tf_on.lower.operand.root

    # 5. Default close source with .tf("1h") also wraps close in .tf("1h")
    bb_close_tf = bbands(20).tf("1h")
    assert bb_close_tf.pct_b.structural_eq(
        (close.tf("1h") - bb_close_tf.lower) / (bb_close_tf.upper - bb_close_tf.lower)
    )

    # 6. Manual BBandsOutput (non-OutputFieldExpr) preserves single-symbol binding and .tf()
    manual_mid = close.sma(10)
    manual_bb = BBandsOutput(
        upper=manual_mid + 2.0,
        mid=manual_mid,
        lower=manual_mid - 2.0,
        width=(4.0 / manual_mid),
    )
    manual_eth_tf = manual_bb.on("ETH").tf("1h")
    assert manual_eth_tf.pct_b.structural_eq(
        (close["ETH"].tf("1h") - manual_eth_tf.lower) / (manual_eth_tf.upper - manual_eth_tf.lower)
    )

    # 7. Strategy.inspect CSE: single BBandsNode slot on 1h, no spurious base-tf close slot
    strat = (
        Strategy("bb_pct_b_cse")
        .long(enter=bb_vol_tf.pct_b > 0.8, exit=bb_vol_tf.pct_b < 0.2)
        .size(pct_equity=0.1)
        .watch(
            u=bb_vol_tf.upper,
            lo=bb_vol_tf.lower,
            eth_a=bb_vol_on_tf.pct_b,
            eth_b=bb_vol_tf_on.pct_b,
        )
    )
    plan = strat.inspect(timeframe="15m")
    bb_slots = [s for s in plan.slots if isinstance(s.expr, BBandsNode)]
    assert len(bb_slots) == 2  # 1 unbound (volume@1h) + 1 deduplicated ETH (volume[ETH]@1h)
    assert all(s.tf_scope == "1h" for s in bb_slots)
    assert not any(isinstance(s.expr, BarField) and s.expr.field == "close" for s in plan.slots)
    vol_slots = [s for s in plan.slots if isinstance(s.expr, BarField) and s.expr.field == "volume"]
    assert vol_slots and all(s.tf_scope == "1h" for s in vol_slots)
    assert plan.referenced_symbols == frozenset({"ETH"})
    assert plan.warmup_by_tf["1h"] == 20
    assert plan.warmup_by_tf["15m"] == 0


def test_bbands_pct_b_tf_and_on_numerical_evaluation() -> None:
    n_bars = 40  # 40 x 15m = 10 closed 1h bars
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    ts = [t0 + timedelta(minutes=15 * i) for i in range(n_bars)]

    # Keep close around ~100 / ~50 while volume varies sharply around ~1000..5000 so any fallback
    # to close would produce wildly different %B values.
    btc_vol = [1000.0 + 150.0 * (i % 7) + 40.0 * (i // 4) for i in range(n_bars)]
    eth_vol = [2500.0 + 220.0 * ((i + 3) % 5) + 80.0 * (i // 4) for i in range(n_bars)]
    btc_close = [100.0 + 0.1 * i for i in range(n_bars)]
    eth_close = [50.0 + 0.05 * i for i in range(n_bars)]

    def _make_df(closes: list[float], vols: list[float]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": ts,
                "open": closes,
                "high": [c + 1.0 for c in closes],
                "low": [c - 1.0 for c in closes],
                "close": closes,
                "volume": vols,
            }
        )

    bb_vol_1h = bbands(volume, 3).tf("1h")
    bb_eth_on = bbands(volume, 3).on("ETH")
    bb_eth_on_tf = bbands(volume, 3).on("ETH").tf("1h")
    bb_eth_tf_on = bbands(volume, 3).tf("1h").on("ETH")

    strat = (
        nt.Strategy("bb_pct_b_eval")
        .long(enter=bb_vol_1h.pct_b > 10.0, exit=bb_vol_1h.pct_b < -10.0)
        .size(pct_equity=0.1)
        .watch(
            vol_1h=volume.tf("1h"),
            u_1h=bb_vol_1h.upper,
            lo_1h=bb_vol_1h.lower,
            pct_b_1h=bb_vol_1h.pct_b,
            eth_vol=volume["ETH"],
            eth_u=bb_eth_on.upper,
            eth_lo=bb_eth_on.lower,
            eth_pct_b=bb_eth_on.pct_b,
            eth_vol_1h=volume["ETH"].tf("1h"),
            eth_u_1h=bb_eth_on_tf.upper,
            eth_lo_1h=bb_eth_on_tf.lower,
            eth_pct_b_on_tf=bb_eth_on_tf.pct_b,
            eth_pct_b_tf_on=bb_eth_tf_on.pct_b,
        )
    )

    res = nt.run(
        strat,
        data={"BTC": _make_df(btc_close, btc_vol), "ETH": _make_df(eth_close, eth_vol)},
        timeframe="15m",
    )
    watched = res.watched()
    btc_rows = watched.filter(pl.col("symbol") == "BTC")
    assert btc_rows.height == n_bars

    # Verify unbound .tf("1h").pct_b matches (volume.tf("1h") - lower) / (upper - lower)
    v1h = btc_rows["vol_1h"].to_numpy()
    u1h = btc_rows["u_1h"].to_numpy()
    lo1h = btc_rows["lo_1h"].to_numpy()
    got_1h = btc_rows["pct_b_1h"].to_numpy()
    exp_1h = (v1h - lo1h) / (u1h - lo1h)
    finite_1h = np.isfinite(exp_1h)
    assert int(np.sum(finite_1h)) > 0
    np.testing.assert_allclose(got_1h[finite_1h], exp_1h[finite_1h], rtol=1e-12, atol=1e-12)
    # Must NOT match close-based fallback
    bad_close_pct_b = (np.array(btc_close) - lo1h) / (u1h - lo1h)
    assert not np.allclose(got_1h[finite_1h], bad_close_pct_b[finite_1h])

    # Verify .on("ETH").pct_b matches ETH base-timeframe volume
    ev = btc_rows["eth_vol"].to_numpy()
    eu = btc_rows["eth_u"].to_numpy()
    elo = btc_rows["eth_lo"].to_numpy()
    got_eth = btc_rows["eth_pct_b"].to_numpy()
    exp_eth = (ev - elo) / (eu - elo)
    finite_eth = np.isfinite(exp_eth)
    assert int(np.sum(finite_eth)) > 0
    np.testing.assert_allclose(got_eth[finite_eth], exp_eth[finite_eth], rtol=1e-12, atol=1e-12)

    # Verify .on("ETH").tf("1h").pct_b and .tf("1h").on("ETH").pct_b match ETH 1h volume exactly
    ev1h = btc_rows["eth_vol_1h"].to_numpy()
    eu1h = btc_rows["eth_u_1h"].to_numpy()
    elo1h = btc_rows["eth_lo_1h"].to_numpy()
    got_on_tf = btc_rows["eth_pct_b_on_tf"].to_numpy()
    got_tf_on = btc_rows["eth_pct_b_tf_on"].to_numpy()
    exp_eth_1h = (ev1h - elo1h) / (eu1h - elo1h)
    finite_eth_1h = np.isfinite(exp_eth_1h)
    assert int(np.sum(finite_eth_1h)) > 0
    np.testing.assert_allclose(
        got_on_tf[finite_eth_1h], exp_eth_1h[finite_eth_1h], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        got_tf_on[finite_eth_1h], exp_eth_1h[finite_eth_1h], rtol=1e-12, atol=1e-12
    )


def test_streaming_rolling_stats_edge_cases_reset_and_log_ratio_guard() -> None:
    # Extreme positive ratios whose quotient underflows to 0.0 or overflows to inf must emit NaN
    # without raising ValueError: math domain error.
    for is_rv in (False, True):
        st = (
            StreamingRollingStats(StreamingStatOp.RET_VOL, 2, log=True)
            if is_rv
            else StreamingRollingStats(StreamingStatOp.RET, 1, log=True)
        )
        assert math.isnan(st.update(1e300))
        assert math.isnan(st.update(1e-300))
        assert math.isnan(st.update(1e300))

    # ddof=1 requires window >= 2; ddof=0 allows window=1 (std == 0.0, zscore == NaN)
    for bad_op in (StreamingStatOp.STD, StreamingStatOp.ZSCORE, StreamingStatOp.RET_VOL):
        with pytest.raises(InvalidExprError):
            StreamingRollingStats(bad_op, 1, ddof=1)

    st_std_w1 = StreamingRollingStats(StreamingStatOp.STD, 1, ddof=0)
    st_z_w1 = StreamingRollingStats(StreamingStatOp.ZSCORE, 1, ddof=0)
    assert st_std_w1.update(42.0) == 0.0 and st_std_w1.initialized
    assert math.isnan(st_z_w1.update(42.0)) and st_z_w1.initialized

    st_std_w2 = StreamingRollingStats(StreamingStatOp.STD, 2, ddof=1)
    st_z_w2 = StreamingRollingStats(StreamingStatOp.ZSCORE, 2, ddof=1)
    assert math.isnan(st_std_w2.update(10.0)) and math.isnan(st_z_w2.update(10.0))
    assert st_std_w2.update(12.0) == pytest.approx(math.sqrt(2.0), rel=1e-14)
    assert st_z_w2.update(12.0) == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-14)

    # Flat non-dyadic plateaus after a large spike must return exact 0.0 std and NaN zscore
    for val in (0.1, 100.1):
        st_s = StreamingRollingStats(StreamingStatOp.STD, 5, ddof=1)
        st_z = StreamingRollingStats(StreamingStatOp.ZSCORE, 5, ddof=1)
        st_s.update(1e12)
        st_z.update(1e12)
        for _ in range(7):
            sv = st_s.update(val)
            zv = st_z.update(val)
        assert sv == 0.0 and math.isnan(zv)

    # Full reset() bit-for-bit replay + NaN/±inf gating across all 8 StreamingStatOp ops
    seq = [10.0, math.nan, 11.5, math.inf, 9.25, -math.inf, 12.0, 11.0, 13.5, 12.5, 14.0]
    for op in StreamingStatOp:
        st = StreamingRollingStats(op, 3, ddof=1)
        first_run = [st.update(x) for x in seq]
        st.reset()
        assert not st.initialized and math.isnan(st.value)
        second_run = [st.update(x) for x in seq]
        np.testing.assert_array_equal(
            np.asarray(first_run, dtype=np.float64),
            np.asarray(second_run, dtype=np.float64),
        )


def test_keltner_and_bbands_streaming_vs_precompute_exact_parity() -> None:
    n_bars = 60
    ts = np.arange(1, n_bars + 1, dtype=np.int64) * 60_000_000_000

    def _ohlcv(seed: int, *, zero_mid: bool = False) -> tuple[Any, ...]:
        rng = np.random.default_rng(seed)
        c = 100.0 + np.cumsum(rng.normal(0.0, 1.2, n_bars))
        if zero_mid:
            c[20:26] = 0.0
        h = c + rng.uniform(0.1, 1.5, n_bars)
        l_ = c - rng.uniform(0.1, 1.5, n_bars)
        o = c + rng.normal(0.0, 0.2, n_bars)
        v = rng.uniform(10.0, 500.0, n_bars)
        return (ts, o, h, l_, c, v, {})

    data = {("BTC", "1m"): _ohlcv(11, zero_mid=True), ("ETH", "1m"): _ohlcv(22)}
    inst_map = {"BTC": "BTCUSDT.BINANCE", "ETH": "ETHUSDT.BINANCE"}

    bb_s0 = bbands(close, 5, 2.0, ddof=0, ma="sma")
    bb_s1 = bbands(close, 5, 2.0, ddof=1, ma="sma")
    bb_e0 = bbands(close, 5, 1.5, ddof=0, ma="ema")
    bb_e1 = bbands(close, 5, 1.5, ddof=1, ma="ema")
    bb_p1 = bbands(close, 1, 2.0, ddof=1, ma="sma")
    kc_def = keltner(10, 2.0)
    kc_sh = keltner(10, 1.5, atr_period=5)
    kc_lg = keltner(5, 1.5, atr_period=10)
    kc_p1 = keltner(1, 2.0)

    watches = {
        "bb_s0_u": bb_s0.upper,
        "bb_s0_m": bb_s0.mid,
        "bb_s0_l": bb_s0.lower,
        "bb_s0_w": bb_s0.width,
        "bb_s1_u": bb_s1.upper,
        "bb_s1_w": bb_s1.width,
        "bb_e0_u": bb_e0.upper,
        "bb_e1_u": bb_e1.upper,
        "bb_e1_w": bb_e1.width,
        "bb_p1_u": bb_p1.upper,
        "bb_p1_w": bb_p1.width,
        "kc_def_m": kc_def.middle,
        "kc_def_u": kc_def.upper,
        "kc_sh_u": kc_sh.upper,
        "kc_sh_l": kc_sh.lower,
        "kc_lg_m": kc_lg.middle,
        "kc_lg_u": kc_lg.upper,
        "kc_p1_u": kc_p1.upper,
        "adx1": adx(1),
        "adx5": adx(5),
    }

    for syms in (("BTC",), ("BTC", "ETH")):
        strat = Strategy("parity_ta").long(enter=close > 0.0).size(pct_equity=0.5).watch(**watches)
        plan = strat.inspect(timeframe="1m", instruments={s: inst_map[s] for s in syms})
        tape = _compile_tape(plan)
        needed_f = {
            sid for sid in plan.watch_slots.values() if plan.slots[sid].dtype is ExprDType.FLOAT
        }
        needed_b = {s.slot_id for s in plan.slots if s.dtype is ExprDType.BOOL}
        watch_items = tuple(
            (k, sid, plan.slots[sid].dtype is ExprDType.BOOL) for k, sid in plan.watch_slots.items()
        )
        res = precompute_backtest_tape(
            plan=plan,
            tape=tape,
            quantized_ohlcv_by_sym_tf={k: v for k, v in data.items() if k[0] in syms},
            missing_bar="ffill",
            ffill_limit=None,
            is_live=False,
            needed_f=needed_f,
            needed_b=needed_b,
            watch_items=watch_items,
            watched_cols={k: [] for k in plan.watch_slots},
            has_portfolio_model=False,
        )
        assert res is not None
        pstate, _ = res

        tape.reset()
        sub = tape.sub_tapes[tape.base_tf_idx]
        for t in range(n_bars):
            tape.ts_box[0] = int(ts[t])
            for sym_i, sym in enumerate(syms):
                _, o, h, l_, c, v, _ = data[(sym, "1m")]
                tape.ohlcv[0, sym_i, :5] = (o[t], h[t], l_[t], c[t], v[t])
                tape.step_active[0, sym_i] = True
            sub.step(tape.fbuf, tape.bbuf, tape.ohlcv[0], tape.step_active[0])
            for sid in plan.watch_slots.values():
                for sym_i in range(len(syms)):
                    s_val = float(tape.fbuf[sid, sym_i])
                    b_val = float(pstate.flists[sid][sym_i][t])
                    assert math.isnan(s_val) == math.isnan(b_val)
                    if not math.isnan(s_val):
                        assert s_val == b_val
