"""Hypothesis properties & behavioral tests for naughty.cs, sessions, value_when, streams, DSL."""

import decimal
import math
import operator
import subprocess
import sys
import warnings
from dataclasses import FrozenInstanceError, dataclass
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nautilus_trader.model import CustomData, NautilusDataType, register_custom_data_class
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from naughty.cs import CsExpr, CsOp, eval_cs_op, eval_cs_op_2d
from naughty.expr import (
    BarField,
    BinaryExpr,
    BinaryOp,
    Expr,
    ExprDType,
    HoldConflict,
    InvalidExprError,
    ScopedExprKey,
    SessionClockExpr,
    SessionRangeFieldExpr,
    StreamField,
    WhenBuilder,
    active_age,
    all_of,
    any_of,
    as_expr,
    bps,
    close,
    cooldown,
    hold,
    in_session,
    not_,
    open_,
    parse_clock_time_sec,
    parse_timeframe_ns,
    parse_timeframe_spec,
    resolve_zoneinfo,
    session_range,
    stale_bars,
    stream,
    value_when,
    volume,
    when,
)
from naughty.live.parity import ParityReport, verify_parity
from naughty.strategy import Strategy, StrategyMode, strategy
from naughty.streams import (
    AUX_RESAMPLE_AGG,
    AUX_STREAM_DATA_TYPE,
    STANDARD_AUX_STREAMS,
    AuxStreamUpdate,
)
from naughty.ta import (
    StreamingEwma,
    StreamingUdf,
    adx,
    atr,
    bbands,
    dema,
    donchian,
    ema,
    ewma,
    hma,
    indicator,
    kama,
    keltner,
    macd,
    masked_max,
    masked_mean,
    masked_min,
    masked_std,
    masked_sum,
    rma,
    rolling_beta,
    rsi,
    sma,
    vwma,
    weekday_mask,
    wma,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_START = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
_NY = ZoneInfo("America/New_York")
_NS_PER_SEC = 1_000_000_000


def _ns(dt: datetime) -> int:
    return int(dt.timestamp()) * _NS_PER_SEC


def _make_df(
    ts: list[datetime],
    closes: list[float] | np.ndarray,
    vols: list[float] | np.ndarray | None = None,
    *,
    highs: list[float] | np.ndarray | None = None,
    lows: list[float] | np.ndarray | None = None,
    **aux: list[float] | np.ndarray,
) -> pl.DataFrame:
    c = np.asarray(closes, dtype=np.float64)
    n = c.shape[0]
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + 0.5 if highs is None else np.asarray(highs, dtype=np.float64)
    lo = (
        np.maximum(0.01, np.minimum(o, c) - 0.5)
        if lows is None
        else np.asarray(lows, dtype=np.float64)
    )
    v = np.full(n, 500.0, dtype=np.float64) if vols is None else np.asarray(vols, dtype=np.float64)
    cols: dict[str, Any] = {
        "timestamp": ts,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": v,
    }
    for k, vals in aux.items():
        cols[k] = np.asarray(vals, dtype=np.float64)
    return pl.DataFrame(cols)


def _assert_close_nan(actual: np.ndarray | list[float], expected: np.ndarray | list[float]) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 1. Hypothesis Properties for Cross-Sectional Ops (naughty.cs)
# ---------------------------------------------------------------------------

_CS_ELEM = st.one_of(
    st.floats(
        min_value=-1e3,
        max_value=1e3,
        allow_nan=False,
        allow_infinity=False,
    ),
    st.sampled_from([0.0, 1.0, -1.0, 5.0, 5e-324, 5.5e-43, math.nan, math.inf, -math.inf]),
)


@st.composite
def _cs_matrix_and_mask(
    draw: st.DrawFn,
    *,
    min_rows: int = 1,
    max_rows: int = 10,
    min_cols: int = 1,
    max_cols: int = 12,
) -> tuple[np.ndarray, np.ndarray | None]:
    t_len = draw(st.integers(min_value=min_rows, max_value=max_rows))
    n_cols = draw(st.integers(min_value=min_cols, max_value=max_cols))
    rows: list[list[float]] = []
    for _ in range(t_len):
        kind = draw(st.sampled_from(["mixed", "constant", "ties", "subnormal", "all_nan"]))
        if kind == "constant":
            v = draw(
                st.floats(
                    min_value=-50.0,
                    max_value=50.0,
                    allow_nan=False,
                    allow_infinity=False,
                )
            )
            rows.append([v] * n_cols)
        elif kind == "ties":
            rows.append(
                draw(
                    st.lists(
                        st.sampled_from([-2.0, 0.0, 2.0, math.nan]),
                        min_size=n_cols,
                        max_size=n_cols,
                    )
                )
            )
        elif kind == "subnormal":
            rows.append(
                draw(
                    st.lists(
                        st.sampled_from([-1e-323, -5e-324, 0.0, 5e-324, 1e-323, math.nan]),
                        min_size=n_cols,
                        max_size=n_cols,
                    )
                )
            )
        elif kind == "all_nan":
            rows.append([math.nan] * n_cols)
        else:
            rows.append(draw(st.lists(_CS_ELEM, min_size=n_cols, max_size=n_cols)))
    mat = np.asarray(rows, dtype=np.float64)
    use_mask = draw(st.booleans())
    if not use_mask:
        return mat, None
    mask_rows = [
        draw(st.lists(st.booleans(), min_size=n_cols, max_size=n_cols)) for _ in range(t_len)
    ]
    return mat, np.asarray(mask_rows, dtype=np.bool_)


@st.composite
def _cs_pair_and_mask(
    draw: st.DrawFn,
    *,
    min_rows: int = 1,
    max_rows: int = 6,
    min_cols: int = 2,
    max_cols: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Generate aligned ``(values, factor, optional_mask)`` sharing exact ``(T, N)`` shape."""
    t_len = draw(st.integers(min_value=min_rows, max_value=max_rows))
    n_cols = draw(st.integers(min_value=min_cols, max_value=max_cols))

    def _draw_mat() -> np.ndarray:
        rows: list[list[float]] = []
        for _ in range(t_len):
            kind = draw(st.sampled_from(["mixed", "constant", "ties", "subnormal", "all_nan"]))
            if kind == "constant":
                v = draw(
                    st.floats(
                        min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False
                    )
                )
                rows.append([v] * n_cols)
            elif kind == "ties":
                rows.append(
                    draw(
                        st.lists(
                            st.sampled_from([-2.0, 0.0, 2.0, math.nan]),
                            min_size=n_cols,
                            max_size=n_cols,
                        )
                    )
                )
            elif kind == "subnormal":
                rows.append(
                    draw(
                        st.lists(
                            st.sampled_from([-1e-323, -5e-324, 0.0, 5e-324, 1e-323, math.nan]),
                            min_size=n_cols,
                            max_size=n_cols,
                        )
                    )
                )
            elif kind == "all_nan":
                rows.append([math.nan] * n_cols)
            else:
                rows.append(draw(st.lists(_CS_ELEM, min_size=n_cols, max_size=n_cols)))
        return np.asarray(rows, dtype=np.float64)

    mat = _draw_mat()
    fac = _draw_mat()
    if not draw(st.booleans()):
        return mat, fac, None
    mask_rows = [
        draw(st.lists(st.booleans(), min_size=n_cols, max_size=n_cols)) for _ in range(t_len)
    ]
    return mat, fac, np.asarray(mask_rows, dtype=np.bool_)


@settings(max_examples=60, deadline=None)
@given(
    mat_mask=_cs_matrix_and_mask(),
    p_win=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
    k_sel=st.integers(min_value=1, max_value=8),
    gross=st.floats(min_value=0.1, max_value=4.0, allow_nan=False, allow_infinity=False),
    cap_opt=st.one_of(
        st.none(), st.floats(min_value=0.05, max_value=1.5, allow_nan=False, allow_infinity=False)
    ),
)
def test_prop_cs_1d_2d_parity_and_invariants_all_ops(
    mat_mask: tuple[np.ndarray, np.ndarray | None],
    p_win: float,
    k_sel: int,
    gross: float,
    cap_opt: float | None,
) -> None:
    mat, mask = mat_mask
    t_len, n_cols = mat.shape
    nodes: tuple[CsExpr[Any], ...] = (
        close.cs.rank(pct=True),
        close.cs.rank(pct=False),
        close.cs.demean(),
        close.cs.zscore(),
        close.cs.winsorize(p_win),
        close.cs.top(k_sel),
        close.cs.bottom(k_sel),
        close.cs.scale(gross=gross, max_abs=cap_opt),
        close.cs.sum(),
        close.cs.mean(),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for node in nodes:
            out_2d = eval_cs_op_2d(node, mat, mask)
            assert out_2d.shape == (t_len, n_cols)
            for r in range(t_len):
                row_v = mat[r]
                row_m = None if mask is None else mask[r]
                out_1d = eval_cs_op(node, row_v, row_m)
                if node.op in (CsOp.TOP, CsOp.BOTTOM):
                    np.testing.assert_array_equal(out_2d[r], out_1d)
                else:
                    np.testing.assert_allclose(
                        out_2d[r], out_1d, equal_nan=True, rtol=1e-12, atol=1e-12
                    )

                valid = np.isfinite(row_v) if row_m is None else (np.isfinite(row_v) & row_m)
                n_val = int(np.count_nonzero(valid))

                if node.op is CsOp.RANK:
                    assert bool(np.all(np.isnan(out_1d[~valid])))
                    if n_val > 0:
                        rv = out_1d[valid]
                        av = row_v[valid]
                        if node.pct:
                            assert bool(np.all((rv >= -1e-12) & (rv <= 1.0 + 1e-12)))
                            assert float(np.mean(rv)) == pytest.approx(0.5, abs=1e-12)
                        else:
                            assert bool(np.all((rv >= 1.0 - 1e-12) & (rv <= n_val + 1e-12)))
                            assert float(np.sum(rv)) == pytest.approx(
                                0.5 * n_val * (n_val + 1), abs=1e-11
                            )
                        # Strict order & tie equality
                        for i in range(n_val):
                            for j in range(i + 1, n_val):
                                if av[i] < av[j]:
                                    assert rv[i] < rv[j]
                                elif av[i] > av[j]:
                                    assert rv[i] > rv[j]
                                else:
                                    assert rv[i] == rv[j]

                elif node.op is CsOp.DEMEAN:
                    assert bool(np.all(np.isnan(out_1d[~valid])))
                    if n_val > 0:
                        assert float(np.sum(out_1d[valid])) == pytest.approx(
                            0.0, abs=1e-9 * max(1.0, float(np.max(np.abs(row_v[valid]))))
                        )

                elif node.op is CsOp.ZSCORE:
                    assert bool(np.all(np.isnan(out_1d[~valid])))
                    if n_val > 0:
                        zv = out_1d[valid]
                        av = row_v[valid]
                        assert bool(np.all(np.isfinite(zv)))
                        if n_val == 1 or bool(np.all(av == av[0])):
                            np.testing.assert_array_equal(zv, 0.0)
                        elif float(np.std(av, ddof=1)) > 1e-12:
                            assert float(np.mean(zv)) == pytest.approx(0.0, abs=1e-9)
                            assert float(np.std(zv, ddof=1)) == pytest.approx(
                                1.0, rel=1e-9, abs=1e-9
                            )

                elif node.op is CsOp.WINSORIZE:
                    assert bool(np.all(np.isnan(out_1d[~valid])))
                    if n_val > 0:
                        wv = out_1d[valid]
                        av = row_v[valid]
                        lo_q, hi_q = np.quantile(av, [p_win, 1.0 - p_win])
                        np.testing.assert_allclose(
                            wv, np.clip(av, lo_q, hi_q), rtol=1e-11, atol=1e-11
                        )
                        order = np.argsort(av, kind="mergesort")
                        assert bool(np.all(np.diff(wv[order]) >= -1e-12))

                elif node.op in (CsOp.TOP, CsOp.BOTTOM):
                    assert out_1d.dtype == np.bool_
                    assert not bool(np.any(out_1d[~valid]))
                    assert int(np.count_nonzero(out_1d)) == min(k_sel, n_val)
                    if 0 < k_sel < n_val:
                        sel_v = row_v[out_1d]
                        unsel_v = row_v[valid & (~out_1d)]
                        if node.op is CsOp.TOP:
                            assert float(np.min(sel_v)) >= float(np.max(unsel_v))
                        else:
                            assert float(np.max(sel_v)) <= float(np.min(unsel_v))

                elif node.op is CsOp.SCALE:
                    assert bool(np.all(out_1d[~valid] == 0.0))
                    if n_val > 0:
                        wv = out_1d[valid]
                        av = row_v[valid]
                        # Sign preservation & zero preservation
                        assert bool(np.all(wv[av == 0.0] == 0.0))
                        assert bool(np.all(wv * av >= -1e-15))
                        if cap_opt is not None:
                            assert float(np.max(np.abs(wv))) <= cap_opt + 1e-11
                        nz_cnt = int(np.count_nonzero(av != 0.0))
                        if nz_cnt == 0:
                            np.testing.assert_array_equal(wv, 0.0)
                        elif cap_opt is None or nz_cnt * cap_opt >= gross - 1e-12:
                            assert float(np.sum(np.abs(wv))) == pytest.approx(
                                gross, rel=1e-9, abs=1e-9
                            )
                        else:
                            # Infeasible cap: every nonzero valid lane pins at +/-cap
                            np.testing.assert_allclose(
                                np.abs(wv[av != 0.0]), cap_opt, rtol=1e-11, atol=1e-11
                            )

                elif node.op in (CsOp.SUM, CsOp.MEAN):
                    if n_val == 0:
                        assert bool(np.all(np.isnan(out_1d)))
                    else:
                        exp_agg = (
                            float(np.sum(row_v[valid]))
                            if node.op is CsOp.SUM
                            else float(np.mean(row_v[valid]))
                        )
                        active_lanes = np.ones(n_cols, dtype=np.bool_) if row_m is None else row_m
                        np.testing.assert_allclose(
                            out_1d[active_lanes], exp_agg, rtol=1e-11, atol=1e-11
                        )
                        assert bool(np.all(np.isnan(out_1d[~active_lanes])))


@settings(max_examples=60, deadline=None)
@given(
    pair_mask=_cs_pair_and_mask(min_rows=1, max_rows=6, min_cols=2, max_cols=10),
    gross_opt=st.one_of(
        st.none(), st.floats(min_value=0.2, max_value=2.0, allow_nan=False, allow_infinity=False)
    ),
    cap_opt=st.one_of(
        st.none(), st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False)
    ),
)
def test_prop_cs_neutralize_orthogonality_caps_and_1d_2d_parity(
    pair_mask: tuple[np.ndarray, np.ndarray, np.ndarray | None],
    gross_opt: float | None,
    cap_opt: float | None,
) -> None:
    mat, fac, mask = pair_mask
    t_len = mat.shape[0]

    node = close.cs.neutralize(volume, gross=gross_opt, max_abs=cap_opt)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_2d = eval_cs_op_2d(node, mat, mask, factor_2d=fac)
        for r in range(t_len):
            row_m = None if mask is None else mask[r]
            out_1d = eval_cs_op(node, mat[r], row_m, factor=fac[r])
            np.testing.assert_allclose(out_2d[r], out_1d, equal_nan=True, rtol=1e-11, atol=1e-11)

            valid = np.isfinite(mat[r]) & np.isfinite(fac[r])
            if row_m is not None:
                valid &= row_m
            assert bool(np.all(np.isnan(out_1d[~valid])))
            if bool(np.any(valid)):
                wv = out_1d[valid]
                fv = fac[r, valid]
                assert bool(np.all(np.isfinite(wv)))
                scale_ref = max(1.0, float(np.linalg.norm(wv)) * float(np.linalg.norm(fv)))
                assert abs(float(np.dot(wv, fv))) <= 1e-10 * scale_ref
                if cap_opt is not None:
                    assert float(np.max(np.abs(wv))) <= cap_opt + 1e-10
                if gross_opt is not None:
                    l1_w = float(np.sum(np.abs(wv)))
                    assert l1_w <= gross_opt + 1e-9
                    if cap_opt is None and l1_w > 0.0:
                        assert l1_w == pytest.approx(gross_opt, rel=1e-9, abs=1e-9)


def test_cs_edge_cases_ties_waterfill_overflow_nulls_and_neutralize_identities() -> None:
    """Cover tie-breaking, extreme waterfill precision, overflow, nulls, and neutralize."""
    # Deterministic lowest-index tie-breaking in top/bottom
    vals = np.array([999.0, 10.0, -5.0, 10.0, 10.0, np.nan, -5.0, -5.0], dtype=np.float64)
    mask = np.array([False, True, True, True, True, True, True, True], dtype=np.bool_)
    np.testing.assert_array_equal(
        eval_cs_op(close.cs.top(2), vals, mask),
        [False, True, False, True, False, False, False, False],
    )
    np.testing.assert_array_equal(
        eval_cs_op(close.cs.bottom(2), vals, mask),
        [False, False, True, False, False, False, True, False],
    )

    # Extreme dynamic range waterfill precision (1e12 vs 1e-6) + large universe (N=500)
    extreme = np.array([1e12, -1e12, 1e-6, -2e-6, 3e-6], dtype=np.float64)
    w_ext = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.25), extreme)
    np.testing.assert_allclose(w_ext, [0.25, -0.25, 0.5 / 6.0, -1.0 / 6.0, 0.25])
    rng = np.random.default_rng(42)
    big = rng.lognormal(0.0, 2.5, size=500) * rng.choice([-1.0, 1.0], size=500)
    w_big = eval_cs_op(close.cs.scale(gross=2.0, max_abs=0.01), big)
    assert float(np.max(np.abs(w_big))) <= 0.01 + 1e-12
    assert float(np.sum(np.abs(w_big))) == pytest.approx(2.0, rel=1e-9)

    # Neutralize identities: constant factor == demean, collinear -> zeros, zero factor -> scale
    v_n = np.array([2.0, 4.0, 6.0, np.nan, 100.0], dtype=np.float64)
    m_n = np.array([True, True, True, True, False], dtype=np.bool_)
    np.testing.assert_allclose(
        eval_cs_op(close.cs.neutralize(as_expr(1.0)), v_n, m_n, factor=np.ones_like(v_n)),
        eval_cs_op(close.cs.demean(), v_n, m_n),
        equal_nan=True,
        atol=1e-14,
    )
    fac = np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float64)
    np.testing.assert_array_equal(
        eval_cs_op(close.cs.neutralize(volume, gross=1.0), 5.0 * fac, factor=fac),
        np.zeros(4),
    )
    np.testing.assert_allclose(
        eval_cs_op(
            close.cs.neutralize(volume, gross=1.0, max_abs=0.4),
            np.array([10.0, 2.0, -1.0, -1.0]),
            factor=np.zeros(4),
        ),
        eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.4), np.array([10.0, 2.0, -1.0, -1.0])),
        atol=1e-13,
    )
    # Infeasible gross + cap + neutrality: 3 assets, factor=[1,1,1], cap=0.4 -> max gross = 0.8
    w_inf = eval_cs_op(
        close.cs.neutralize(volume, gross=1.0, max_abs=0.4),
        np.array([10.0, 1.0, 1.0]),
        factor=np.ones(3),
    )
    assert abs(float(np.dot(w_inf, np.ones(3)))) < 1e-12
    assert float(np.max(np.abs(w_inf))) <= 0.4 + 1e-12
    assert float(np.sum(np.abs(w_inf))) == pytest.approx(0.8, abs=1e-10)

    # Polars / object nullable masks, float64 overflow recovery, read-only Fortran strided views
    pl_v = pl.Series([10.0, None, 30.0])
    pl_m = pl.Series([True, True, None])
    _assert_close_nan(
        eval_cs_op(close.cs.sum(), cast("Any", pl_v), cast("Any", pl_m)), [10.0, 10.0, np.nan]
    )
    obj_m = np.array(
        [True, float("nan"), np.float32("nan"), decimal.Decimal("NaN"), None, False], dtype=object
    )
    obj_v = np.array([12.0, 100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float64)
    _assert_close_nan(
        eval_cs_op(close.cs.sum(), obj_v, obj_m), [12.0, np.nan, np.nan, np.nan, np.nan, np.nan]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge_same = np.array([[1e308, 1e308]], dtype=np.float64)
        huge_opp = np.array([[1e308, -1e308]], dtype=np.float64)
        _assert_close_nan(eval_cs_op_2d(close.cs.mean(), huge_same)[0], [1e308, 1e308])
        _assert_close_nan(eval_cs_op_2d(close.cs.demean(), huge_same)[0], [0.0, 0.0])
        _assert_close_nan(eval_cs_op_2d(close.cs.zscore(), huge_opp)[0], [0.0, 0.0])
        _assert_close_nan(eval_cs_op_2d(close.cs.scale(1.0), huge_same)[0], [0.0, 0.0])

    base_2d = np.asfortranarray(np.array([[1.0, 99.0, 3.0, 88.0, 5.0]]))
    strided = base_2d[:, ::2]
    strided.flags.writeable = False
    snap = strided.copy()
    out_s = eval_cs_op_2d(close.cs.sum(), strided, np.array([[True, False, True]]))
    assert out_s.flags.writeable
    _assert_close_nan(out_s[0], [6.0, np.nan, 6.0])
    np.testing.assert_array_equal(strided, snap)

    # Empty shapes & shape/missing-factor validation errors
    assert eval_cs_op(close.cs.sum(), np.array([], dtype=np.float64)).shape == (0,)
    assert eval_cs_op_2d(close.cs.mean(), np.empty((0, 4), dtype=np.float64)).shape == (0, 4)
    for fn_call, pat in (
        (lambda: eval_cs_op(close.cs.demean(), np.ones((2, 2))), "1D"),
        (lambda: eval_cs_op(close.cs.demean(), np.ones(3), np.ones(2, dtype=bool)), "shape"),
        (lambda: eval_cs_op_2d(close.cs.sum(), np.ones(3)), "2D"),
        (lambda: eval_cs_op(close.cs.neutralize(volume), np.ones(3)), "factor"),
        (lambda: eval_cs_op(close.cs.neutralize(volume), np.ones(3), factor=np.ones(2)), "shape"),
        (lambda: eval_cs_op_2d(close.cs.neutralize(volume), np.ones((2, 3))), "factor_2d"),
    ):
        with pytest.raises(ValueError, match=pat):
            fn_call()


def test_cs_scale_subnormal_l1_overflow_preserves_zeros_and_gross() -> None:
    """Subnormal finite values (5e-324) scale cleanly to gross without inf/NaN in 1D and 2D."""
    mat = np.array([[5e-324, 0.0], [5e-324, -1e-323]], dtype=np.float64)
    for node, exp0, exp1 in (
        (close.cs.scale(gross=1.0, max_abs=None), [1.0, 0.0], [1.0 / 3.0, -2.0 / 3.0]),
        (close.cs.scale(gross=1.0, max_abs=0.4), [0.4, 0.0], [0.4, -0.4]),
    ):
        out_2d = eval_cs_op_2d(node, mat)
        out_1d_0 = eval_cs_op(node, mat[0])
        out_1d_1 = eval_cs_op(node, mat[1])
        np.testing.assert_allclose(out_1d_0, exp0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_1d_1, exp1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_2d[0], out_1d_0, equal_nan=True, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_2d[1], out_1d_1, equal_nan=True, rtol=1e-12, atol=1e-12)

    # Mixed normal + subnormal tail waterfill: pinning 1.0s leaves rem_gross=1.0 over 5e-324
    mixed = np.array([[0.0, 0.0, 1.0, 1.0, 5e-324]], dtype=np.float64)
    node_m = close.cs.scale(gross=4.0, max_abs=1.5)
    m_1d = eval_cs_op(node_m, mixed[0])
    m_2d = eval_cs_op_2d(node_m, mixed)
    np.testing.assert_allclose(m_1d, [0.0, 0.0, 1.5, 1.5, 1.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_2d[0], m_1d, equal_nan=True, rtol=1e-12, atol=1e-12)

    # Tiny relative waterfill cap (< 1e-15) still pins infeasible entries accurately
    tiny_node = close.cs.scale(gross=1e-16, max_abs=1e-17)
    tiny_v = np.array([[10.0, 1.0, 1.0]], dtype=np.float64)
    np.testing.assert_allclose(eval_cs_op(tiny_node, tiny_v[0]), [1e-17, 1e-17, 1e-17], rtol=1e-12)
    np.testing.assert_allclose(
        eval_cs_op_2d(tiny_node, tiny_v)[0], [1e-17, 1e-17, 1e-17], rtol=1e-12
    )


def test_cs_neutralize_capped_tiny_factor_entry_preserves_orthogonality() -> None:
    """Capped neutralize keeps dot(w, factor) == 0 on tiny factors, subnormals, and large norms."""
    vals = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    fac = np.array([[0.0, 2.0, 5.5e-43, -1.0]], dtype=np.float64)
    for gross_opt in (None, 1.0):
        node = close.cs.neutralize(volume, gross=gross_opt, max_abs=0.5)
        w_1d = eval_cs_op(node, vals[0], factor=fac[0])
        w_2d = eval_cs_op_2d(node, vals, factor_2d=fac)
        np.testing.assert_allclose(w_2d[0], w_1d, equal_nan=True, rtol=1e-12, atol=1e-12)
        assert float(np.max(np.abs(w_1d))) <= 0.5 + 1e-12
        assert abs(float(np.dot(w_1d, fac[0]))) <= 1e-12

    # Subnormal neutralize(gross=...) keeps finiteness & 1D/2D parity for nonzero and zero factors
    sub_mat = np.array([[5e-324, -5e-324, 0.0], [5e-324, 0.0, 0.0]], dtype=np.float64)
    sub_fac = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    for max_abs, exp0, exp1 in (
        (None, [0.5, -0.5, 0.0], [1.0, 0.0, 0.0]),
        (0.4, [0.4, -0.4, 0.0], [0.4, 0.0, 0.0]),
    ):
        node = close.cs.neutralize(volume, gross=1.0, max_abs=max_abs)
        w2 = eval_cs_op_2d(node, sub_mat, factor_2d=sub_fac)
        w1_0 = eval_cs_op(node, sub_mat[0], factor=sub_fac[0])
        w1_1 = eval_cs_op(node, sub_mat[1], factor=sub_fac[1])
        np.testing.assert_allclose(w1_0, exp0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w1_1, exp1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w2[0], w1_0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w2[1], w1_1, rtol=1e-12, atol=1e-12)

    # Large factor norm (f_norm ~ 1e6 -> tol ~ 1e-20) exercises post-kink fallback without collapse
    hi_vals = np.array([[12.0, -7.0, 3.5, -1.2, 8.8]], dtype=np.float64)
    hi_fac = np.array([[1e6, -2.5e6, 5e-10, 8e5, -4e5]], dtype=np.float64)
    hi_node = close.cs.neutralize(volume, gross=1.0, max_abs=0.35)
    w_hi_1d = eval_cs_op(hi_node, hi_vals[0], factor=hi_fac[0])
    w_hi_2d = eval_cs_op_2d(hi_node, hi_vals, factor_2d=hi_fac)
    np.testing.assert_allclose(w_hi_2d[0], w_hi_1d, rtol=1e-12, atol=1e-12)
    assert float(np.max(np.abs(w_hi_1d))) <= 0.35 + 1e-12
    assert abs(float(np.dot(w_hi_1d, hi_fac[0]))) <= 1e-9 * float(np.linalg.norm(hi_fac[0]))


def test_cs_e2e_where_neutralize_warmup_ref_exclusion_and_3way_parity() -> None:
    """End-to-end .cs.*(where=), .cs.neutralize(), .cs.sum/mean warmup guard & 3-way parity."""
    n_bars = 32
    ts = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    data = {
        "AAA": _make_df(
            ts,
            100.0 + 1.5 * idx,
            [300.0] * n_bars,
            oi=[200.0 + i for i in range(n_bars)],
            liq_buy_usd=[0.0 if i < 10 else 500_000.0 for i in range(n_bars)],
            funding=[1e-4] * n_bars,
        ),
        "BBB": _make_df(
            ts,
            90.0 + 0.5 * np.sin(idx),
            [300.0] * n_bars,
            oi=[10.0 if i % 3 == 0 else 200.0 for i in range(n_bars)],
            liq_buy_usd=[0.0 if i < 10 else 100_000.0 for i in range(n_bars)],
            funding=[2e-4] * n_bars,
        ),
        "CCC": _make_df(
            ts,
            80.0 + 0.5 * np.cos(idx),
            [20.0 if i % 5 == 0 else 300.0 for i in range(n_bars)],
            oi=[250.0] * n_bars,
            liq_buy_usd=[0.0] * n_bars,
            funding=[3e-4] * n_bars,
        ),
        "DDD": _make_df(
            ts,
            70.0 - 0.5 * idx,
            [300.0] * n_bars,
            oi=[300.0] * n_bars,
            liq_buy_usd=[0.0] * n_bars,
            funding=[4e-4] * n_bars,
        ),
        "REF": _make_df(
            ts,
            [1_000_000.0] * n_bars,
            [10_000.0] * n_bars,
            oi=[1_000_000.0] * n_bars,
            liq_buy_usd=[0.0] * n_bars,
            funding=[0.0] * n_bars,
        ),
    }

    # 1. Mode B: universe(exclude=("REF",), where=...) + per-op where + neutralize + 3-way parity
    sub_mask = nt.oi >= 100.0
    w_neu = close.ret(3).cs.neutralize(nt.oi, gross=1.0, max_abs=0.45, where=sub_mask)
    strat_b = (
        Strategy("cs_mode_b_e2e")
        .universe(exclude=("REF",), where=volume > 50.0)
        .weights(nt.when(close["REF"] > 0.0, w_neu).otherwise(0.0), drift=0.05)
        .watch(
            w=w_neu,
            fac=nt.oi,
            rk=close.cs.rank(where=sub_mask),
            sm=close.cs.sum(where=sub_mask),
            mn=close.cs.mean(where=sub_mask),
            t1=close.cs.top(1, where=sub_mask),
            rk_scalar_w=close.cs.rank(where=close["AAA"] > 105.0),
            warm_sum=nt.liq_buy_usd.sum(5).cs.sum(),
        )
    )
    plan_b = strat_b.inspect(timeframe="1h")
    assert plan_b.universe_where_slot is not None and plan_b.weights_slot is not None
    assert plan_b.universe_where_slot < plan_b.weights_slot

    watched = nt.run(strat_b, data=data, timeframe="1h", capital=100_000.0).watched()
    ts_list = sorted(watched["ts_event"].unique().to_list())
    assert len(ts_list) == n_bars
    assert "REF" not in set(watched["symbol"].unique().to_list())

    # Bar 0: BBB fails sub_mask (oi=10), CCC fails universe (vol=20); only AAA & DDD active
    row0 = {r["symbol"]: r for r in watched.filter(pl.col("ts_event") == ts_list[0]).to_dicts()}
    for excl in ("BBB", "CCC"):
        assert math.isnan(row0[excl]["rk"]) and math.isnan(row0[excl]["sm"])
        assert row0[excl]["t1"] is False
    assert row0["AAA"]["sm"] == pytest.approx(170.0)
    assert row0["DDD"]["mn"] == pytest.approx(85.0)
    assert row0["AAA"]["t1"] is True
    assert all(math.isnan(row0[s]["rk_scalar_w"]) for s in ("AAA", "BBB", "CCC", "DDD"))
    # Warmup guard: cs.sum over 5-bar rolling sum must emit NaN on bars 0..3, never 0.0
    for b_i in range(4):
        sub_b = watched.filter(pl.col("ts_event") == ts_list[b_i])
        assert all(math.isnan(v) for v in sub_b["warm_sum"].to_list())

    # Orthogonality, cap, and gross invariants on post-warmup bars
    for b_i in range(4, n_bars):
        rows = watched.filter(pl.col("ts_event") == ts_list[b_i]).to_dicts()
        ws = [r["w"] for r in rows if math.isfinite(r["w"])]
        fs = [r["fac"] for r in rows if math.isfinite(r["w"])]
        if len(ws) >= 2:
            assert abs(sum(w_i * f_i for w_i, f_i in zip(ws, fs, strict=True))) < 1e-9
            assert max(abs(w_i) for w_i in ws) <= 0.45 + 1e-12

    report_b = verify_parity(
        strat_b, data=data, timeframe="1h", warmup_bars=6, restart_bar=16, capital=100_000.0
    )
    assert isinstance(report_b, ParityReport) and report_b.passed, report_b.summary()
    assert report_b.mode is StrategyMode.MODE_B and report_b.max_abs_diff <= 1e-12

    # 2. Mode A: cs.sum ratio trigger + max_slots + rank_by + 3-way parity
    mkt_liq = nt.liq_buy_usd.sum(5).cs.sum()
    mkt_oi = (nt.oi * close).cs.sum()
    ratio = mkt_liq / mkt_oi
    data_a = {k: v for k, v in data.items() if k != "REF"}
    strat_a = (
        Strategy("cs_mode_a_e2e")
        .universe(where=volume > 50.0)
        .short(enter=ratio > 1.0, exit=ratio < 0.1)
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=nt.funding)
        .watch(mkt_liq=mkt_liq, ratio=ratio)
    )
    report_a = verify_parity(
        strat_a, data=data_a, timeframe="1h", warmup_bars=8, restart_bar=18, capital=100_000.0
    )
    assert report_a.passed and report_a.mode is StrategyMode.MODE_A
    assert report_a.max_abs_diff <= 1e-12


# ---------------------------------------------------------------------------
# 2. Stale Bars & Active Age Semantics + 3-Way Parity
# ---------------------------------------------------------------------------


def test_stale_bars_and_active_age_ffill_skip_scoping_and_3way_parity() -> None:
    """Verify causal stale_bars() & active_age() under ffill_limit, skip, late start, restart."""
    n_bars = 24
    ts_all = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    ts_bbb = [ts_all[i] for i in range(n_bars) if i not in (3, 4, 5, 6, 15, 16)]
    ts_ccc = ts_all[2:]
    data = {
        "AAA": _make_df(ts_all, [100.0 + i for i in range(n_bars)]),
        "BBB": _make_df(ts_bbb, [50.0 + i for i in range(len(ts_bbb))]),
        "CCC": _make_df(ts_ccc, [25.0 + i for i in range(len(ts_ccc))]),
    }

    strat = (
        Strategy("bar_state_props")
        .universe(where=(stale_bars() <= 1.0) & (active_age() >= 2.0))
        .weights(close.cs.rank().cs.scale(gross=1.0), drift=0.05)
        .watch(sb=stale_bars(), age=active_age(), sb_bbb=stale_bars("BBB"))
    )

    # ffill_limit=2: bars 3,4 ffilled (stale=1,2; age=4,5); bars 5,6 expire (NaN; 0); bar 7 resumes
    w_ff = nt.run(strat, data=data, timeframe="1h", missing_bar="ffill", ffill_limit=2).watched()
    bbb_ff = w_ff.filter(pl.col("symbol") == "BBB")
    ccc_ff = w_ff.filter(pl.col("symbol") == "CCC")
    _assert_close_nan(
        bbb_ff["sb"].to_list()[:10],
        [0.0, 0.0, 0.0, 1.0, 2.0, math.nan, math.nan, 0.0, 0.0, 0.0],
    )
    _assert_close_nan(
        bbb_ff["age"].to_list()[:10],
        [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 2.0, 3.0],
    )
    _assert_close_nan(ccc_ff["sb"].to_list()[:5], [math.nan, math.nan, 0.0, 0.0, 0.0])
    _assert_close_nan(ccc_ff["age"].to_list()[:5], [0.0, 0.0, 1.0, 2.0, 3.0])
    # Scalar .on("BBB") broadcasts BBB's staleness onto every symbol lane
    _assert_close_nan(
        w_ff.filter(pl.col("symbol") == "AAA")["sb_bbb"].to_list(), bbb_ff["sb"].to_list()
    )

    # missing_bar="skip": missing bars emit NaN stale_bars and reset active_age to 0.0
    w_sk = nt.run(strat, data=data, timeframe="1h", missing_bar="skip").watched()
    bbb_sk = w_sk.filter(pl.col("symbol") == "BBB")
    _assert_close_nan(
        bbb_sk["sb"].to_list()[:10],
        [0.0, 0.0, 0.0, math.nan, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0],
    )
    _assert_close_nan(
        bbb_sk["age"].to_list()[:10],
        [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
    )

    # 3-way parity with gap right across restart_bar=16
    report = verify_parity(
        strat,
        data=data,
        timeframe="1h",
        warmup_bars=4,
        restart_bar=16,
        missing_bar="ffill",
        ffill_limit=2,
    )
    assert report.passed, report.summary()
    assert report.max_abs_diff <= 1e-12


# ---------------------------------------------------------------------------
# 3. Hypothesis Properties & Behavioral Tests: Sessions, SessionRange, Masked
# ---------------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(
    tz=st.sampled_from(["UTC", "America/New_York", "Europe/London", "Asia/Tokyo"]),
    start_h=st.integers(min_value=0, max_value=23),
    end_h=st.integers(min_value=0, max_value=23),
    skip_hh=st.booleans(),
    use_weekdays=st.booleans(),
    use_holidays=st.booleans(),
    bar_mins=st.sampled_from([0, 3, 15, 30]),
    minute_offsets=st.lists(st.integers(min_value=-180, max_value=360), min_size=4, max_size=12),
)
def test_prop_session_clock_and_range_scalar_vs_vectorized_parity(
    tz: str,
    start_h: int,
    end_h: int,
    skip_hh: bool,
    use_weekdays: bool,
    use_holidays: bool,
    bar_mins: int,
    minute_offsets: list[int],
) -> None:
    """Scalar vs vectorized session clock & range ID parity across DST, holidays, negative ts."""
    start_s = f"{start_h:02d}:00"
    end_s = f"{end_h:02d}:30"
    weekdays = (0, 1, 2, 3, 4) if use_weekdays else None
    excl_dates: tuple[str, ...] = ("2026-03-08", "2026-07-03") if use_holidays else ()
    excl_md: tuple[tuple[int, int], ...] = ((12, 25), (1, 1), (2, 29)) if use_holidays else ()

    clk = in_session(
        tz=tz,
        start=start_s,
        end=end_s,
        exclude=("12:00-12:30",),
        exclude_dates=excl_dates,
        exclude_month_days=excl_md,
        sunday_start="18:00" if not use_weekdays else None,
        skip_half_hour=skip_hh,
        weekdays=weekdays,
    )

    # Sample around DST spring/fall, leap day, Christmas, plus negative & sub-second ns
    anchors = (
        datetime(2024, 2, 29, 0, 0, tzinfo=UTC),
        datetime(2025, 12, 25, 0, 0, tzinfo=UTC),
        datetime(2026, 3, 8, 4, 0, tzinfo=UTC),
        datetime(2026, 7, 3, 10, 0, tzinfo=UTC),
        datetime(2026, 11, 1, 3, 0, tzinfo=UTC),
    )
    samples = [_ns(a + timedelta(minutes=off)) for a in anchors for off in minute_offsets]
    samples.extend(
        [
            -86_400 * _NS_PER_SEC,  # pre-epoch fallback
            _ns(datetime(2026, 3, 8, 6, 59, 59, tzinfo=UTC)) + 999_999_500,  # rounding guard
        ]
    )
    arr = np.asarray(samples, dtype=np.int64)
    tf_ns = bar_mins * 60 * _NS_PER_SEC

    vec_clk = clk.evaluate_ts_ns_array(arr, bar_tf_ns=tf_ns)
    scalar_clk = np.array([clk.evaluate_ts_ns(int(t), tf_ns=tf_ns) for t in arr], dtype=np.bool_)
    np.testing.assert_array_equal(vec_clk, scalar_clk)

    # SessionRangeNode scalar vs vectorized session_id parity + daytime equivalence with in_session
    sr = session_range(tz, start_s, end_s, weekdays=weekdays)
    root = cast("SessionRangeFieldExpr", sr.high).root
    vec_ids = root.evaluate_session_id_ns_array(arr)
    scalar_ids = np.array([root.evaluate_session_id_ns(int(t)) for t in arr], dtype=np.int64)
    np.testing.assert_array_equal(vec_ids, scalar_ids)
    if start_h <= end_h:
        simple_clk = in_session(tz=tz, start=start_s, end=end_s, weekdays=weekdays)
        np.testing.assert_array_equal(
            vec_ids != -1_000_000_000, simple_clk.evaluate_ts_ns_array(arr, 0)
        )


def test_session_range_orb_london_open_ts_overnight_dst_and_3way_parity() -> None:
    """Cover NY ORB, open-ts London, overnight anchor weekdays, DST fall-back, verify_parity."""
    # 1. NY ORB 09:31..09:45 across 2 trading days: causal running, latch, reset
    ts_orb, h_orb, l_orb, c_orb = [], [], [], []
    for day_i, day in enumerate((6, 7)):
        d0 = datetime(2025, 1, day, 14, 0, tzinfo=UTC)
        base = 100.0 if day_i == 0 else 200.0
        for m in range(1, 91):
            ts_orb.append(d0 + timedelta(minutes=m))
            if 31 <= m <= 45:
                off = m - 30
                hi, lo = base + off * 0.5, base - (16 - off) * 0.25
            else:
                hi, lo = base + 50.0, base - 50.0
            h_orb.append(hi)
            l_orb.append(lo)
            c_orb.append(0.5 * (hi + lo))

    orb = session_range("America/New_York", "09:31", "09:45")
    w_orb = nt.run(
        Strategy("ny_orb")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(h=orb.high, l=orb.low, m=orb.mid, w=orb.width),
        data={"ES": _make_df(ts_orb, c_orb, highs=h_orb, lows=l_orb)},
        timeframe="1m",
    ).watched()
    assert all(math.isnan(v) for v in w_orb["h"].to_list()[:30])
    assert w_orb["h"][44] == pytest.approx(107.5) and w_orb["l"][44] == pytest.approx(96.25)
    assert w_orb["m"][80] == pytest.approx(101.875) and w_orb["w"][80] == pytest.approx(11.25)
    assert w_orb["h"][120] == pytest.approx(200.5) and w_orb["h"][150] == pytest.approx(207.5)

    # 2. bar_timestamps="open" London 00:01..06:00 -> exact 360 1m bars
    t_lon = datetime(2025, 1, 6, 0, 0, tzinfo=UTC) - timedelta(minutes=5)
    ts_lon = [t_lon + timedelta(minutes=i) for i in range(420)]
    h_lon, l_lon = [100.0] * 420, [100.0] * 420
    h_lon[4] = 999.0  # closes 00:00 -> OUT
    h_lon[5], l_lon[5] = 110.0, 95.0  # closes 00:01 -> IN
    h_lon[364], l_lon[364] = 125.0, 92.0  # closes 06:00 -> IN
    h_lon[365], l_lon[365] = 888.0, 10.0  # closes 06:01 -> OUT
    lon = session_range("UTC", "00:01", "06:00")
    w_lon = nt.run(
        Strategy("london_open").long(enter=close < 0.0).size(qty=1.0).watch(h=lon.high, l=lon.low),
        data={"XAU": _make_df(ts_lon, [100.0] * 420, highs=h_lon, lows=l_lon)},
        timeframe="1m",
        bar_timestamps="open",
    ).watched()
    assert math.isnan(float(w_lon["h"][4]))
    assert float(w_lon["h"][5]) == pytest.approx(110.0) and float(w_lon["l"][5]) == pytest.approx(
        95.0
    )
    assert float(w_lon["h"][365]) == pytest.approx(125.0) and float(
        w_lon["l"][365]
    ) == pytest.approx(92.0)

    # 3. Overnight anchor-day weekdays (Fri 22:00 -> Sat 02:00 kept, Sat/Sun skipped) + DST fall
    sr_on = session_range("UTC", "22:00", "02:00", weekdays=(0, 1, 2, 3, 4))
    on_root = cast("SessionRangeFieldExpr", sr_on.high).root
    fri_id = on_root.evaluate_session_id_ns(_ns(datetime(2025, 1, 10, 22, 0, tzinfo=UTC)))
    assert on_root.evaluate_session_id_ns(_ns(datetime(2025, 1, 11, 1, 0, tzinfo=UTC))) == fri_id
    assert (
        on_root.evaluate_session_id_ns(_ns(datetime(2025, 1, 11, 22, 0, tzinfo=UTC)))
        == -1_000_000_000
    )
    assert (
        on_root.evaluate_session_id_ns(_ns(datetime(2025, 1, 13, 1, 0, tzinfo=UTC)))
        == -1_000_000_000
    )

    # Fall-back DST continuity (2024-11-03): spike in first 01:xx EDT survives into second 01:xx EST
    fall_t0 = datetime(2024, 11, 3, 3, 30, tzinfo=UTC)
    ts_f = [fall_t0 + timedelta(minutes=m) for m in range(540)]
    h_f, l_f = [100.0] * 540, [100.0] * 540
    h_f[105], l_f[165] = 155.0, 85.0
    sr_ny = session_range("America/New_York", "00:01", "06:00")
    w_f = nt.run(
        Strategy("dst_fall").long(enter=close < 0.0).size(qty=1.0).watch(h=sr_ny.high, l=sr_ny.low),
        data={"ES": _make_df(ts_f, [100.0] * 540, highs=h_f, lows=l_f)},
        timeframe="1m",
    ).watched()
    assert float(w_f["h"][-1]) == pytest.approx(155.0) and float(w_f["l"][-1]) == pytest.approx(
        85.0
    )

    # 4. 3-way verify_parity combining session_range, value_when, and .tf("5m")
    breakout = in_session("America/New_York", "09:46", "10:25") & (close > orb.high)
    entry_ref = close.value_when(breakout, reset=in_session("America/New_York", "09:01", "09:05"))
    sr5 = session_range("America/New_York", "09:35", "09:45").tf("5m")
    strat_p = (
        Strategy("orb_vw_parity")
        .long(enter=breakout, exit=close < orb.mid)
        .size(qty=1.0)
        .watch(
            orb_h=orb.high,
            orb_l=orb.low,
            entry_ref=entry_ref,
            sr5_h=sr5.high,
            vw5=value_when(close, close > close.sma(3)).tf("5m"),
        )
    )
    report = verify_parity(
        strat_p,
        data={"ES": _make_df(ts_orb, c_orb, highs=h_orb, lows=l_orb)},
        timeframe="1m",
        warmup_bars=25,
        restart_bar=100,
    )
    assert report.passed, report.summary()
    assert report.max_abs_diff == 0.0


def test_weekday_mask_and_masked_stats_weekend_filtering_inf_guard_and_parity() -> None:
    """Verify weekday_mask defaults, masked_* weekend exclusion, +/-inf as NaN, & parity."""
    m_closed = weekday_mask()
    assert isinstance(m_closed, SessionClockExpr)
    assert m_closed.structural_eq(
        in_session(tz="UTC", start="00:00", end="23:59:59", weekdays=(1, 2, 3, 4, 5))
    )
    assert weekday_mask(tz="America/New_York", closed_bar=False).structural_eq(
        in_session(tz="America/New_York", start="00:00", end="23:59:59", weekdays=(0, 1, 2, 3, 4))
    )
    # Mon closes Tue 00:00Z (True), Fri closes Sat 00:00Z (True), Sat closes Sun 00:00Z (False)
    assert m_closed.evaluate_ts_ns(_ns(datetime(2026, 3, 3, 0, 0, tzinfo=UTC))) is True
    assert m_closed.evaluate_ts_ns(_ns(datetime(2026, 3, 7, 0, 0, tzinfo=UTC))) is True
    assert m_closed.evaluate_ts_ns(_ns(datetime(2026, 3, 8, 0, 0, tzinfo=UTC))) is False

    # 12 full 24/7 calendar days (Mon..Fri, Sat=9999, Sun=1, Mon..Fri) at 1h -> 1d
    day_closes = [100.0, 110.0, 130.0, 120.0, 150.0, 9999.0, 1.0, 160.0, 140.0, 180.0, 170.0, 190.0]
    t0 = datetime(2026, 3, 2, 1, 0, tzinfo=UTC)
    ts_1h = [t0 + timedelta(hours=i) for i in range(len(day_closes) * 24)]
    c_1h = [c for c in day_closes for _ in range(24)]
    df_1h = _make_df(ts_1h, c_1h)

    strat_1d = (
        Strategy("masked_247_1d")
        .long(enter=close > masked_mean(close, m_closed, 3).tf("1d"), exit=close < 0.0)
        .size(pct_equity=0.25)
        .watch(
            m_mean=masked_mean(close, m_closed, 3).tf("1d"),
            m_sum=masked_sum(close, m_closed, 3).tf("1d"),
            m_std1=masked_std(close, m_closed, 3, ddof=1).tf("1d"),
            m_std0=masked_std(close, m_closed, 3, ddof=0).tf("1d"),
            m_max=masked_max(close, m_closed, 3).tf("1d"),
            m_min=masked_min(close, m_closed, 3).tf("1d"),
        )
    )
    w = nt.run(strat_1d, data={"BTC": df_1h}, timeframe="1h").watched()
    # Day 5 (Sat=9999) and Day 6 (Sun=1) must keep Friday's [130, 120, 150] window!
    for day_i in (4, 5, 6):
        row = (day_i + 1) * 24 - 1
        assert float(w["m_mean"][row]) == pytest.approx(400.0 / 3.0)
        assert float(w["m_max"][row]) == pytest.approx(150.0)
        assert float(w["m_min"][row]) == pytest.approx(120.0)
    # Day 7 (Mon=160) drops 130 -> [120, 150, 160]
    assert float(w["m_mean"][8 * 24 - 1]) == pytest.approx(430.0 / 3.0)

    report = verify_parity(
        strat_1d, data={"BTC": df_1h}, timeframe="1h", warmup_bars=96, restart_bar=168
    )
    assert report.passed and report.max_abs_diff <= 1e-12

    # +/-inf ignored like NaN; tight lookback emits NaN when window lacks valid samples
    sig_vals = [10.0, 20.0, math.inf, -math.inf, 30.0, 40.0]
    ts_d = [datetime(2026, 3, 3 + i, 0, 0, tzinfo=UTC) for i in range(len(sig_vals))]
    df_inf = _make_df(ts_d, [100.0 + i for i in range(len(sig_vals))], sig=sig_vals)
    always, sig_e = close > 0.0, stream("sig")
    w_inf = nt.run(
        Strategy("masked_inf")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            m_def=masked_mean(sig_e, always, 2).on("BTC"),
            m_tight=masked_mean(sig_e, always, 2, lookback=2).on("BTC"),
        ),
        data={"BTC": df_inf},
        timeframe="1d",
    ).watched()
    _assert_close_nan(w_inf["m_def"].to_list(), [math.nan, 15.0, 15.0, 15.0, 25.0, 35.0])
    _assert_close_nan(
        w_inf["m_tight"].to_list(), [math.nan, 15.0, math.nan, math.nan, math.nan, 35.0]
    )


# ---------------------------------------------------------------------------
# 4. Hypothesis Differential & Behavioral Tests: value_when
# ---------------------------------------------------------------------------


_VW_SRC_ELEM = st.one_of(
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False).map(
        lambda x: round(x, 2)
    ),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)


@settings(max_examples=12, deadline=None)
@given(
    rows=st.lists(
        st.tuples(st.booleans(), st.booleans(), _VW_SRC_ELEM),
        min_size=6,
        max_size=24,
    ),
)
def test_prop_value_when_differential_vs_state_machine_reference(
    rows: list[tuple[bool, bool, float]],
) -> None:
    """Differential test for value_when (latch, reset, same-bar conflict, NaN/inf source guard)."""
    n_bars = len(rows)
    when_b = np.array([r[0] for r in rows], dtype=np.bool_)
    reset_b = np.array([r[1] for r in rows], dtype=np.bool_)
    raw_src = np.array([r[2] for r in rows], dtype=np.float64)

    ts = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    df = _make_df(
        ts,
        [100.0 + i for i in range(n_bars)],
        src_s=raw_src,
        when_s=when_b.astype(np.float64),
        rst_s=reset_b.astype(np.float64),
    )

    src_e = stream("src_s")
    when_e = stream("when_s") > 0.5
    rst_e = stream("rst_s") > 0.5
    w = nt.run(
        Strategy("vw_prop")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            vw_no_rst=src_e.value_when(when_e),
            vw_rst=value_when(src_e, when_e, reset=rst_e),
        ),
        data={"BTC": df},
        timeframe="1h",
    ).watched()

    def _ref_vw(use_reset: bool) -> list[float]:
        latched = math.nan
        out: list[float] = []
        for i in range(n_bars):
            if use_reset and bool(reset_b[i]):
                latched = math.nan
            if bool(when_b[i]) and math.isfinite(float(raw_src[i])):
                latched = float(raw_src[i])
            out.append(latched)
        return out

    _assert_close_nan(w["vw_no_rst"].to_list(), _ref_vw(use_reset=False))
    _assert_close_nan(w["vw_rst"].to_list(), _ref_vw(use_reset=True))


def test_value_when_multisymbol_tf_missing_bar_skip_and_3way_parity() -> None:
    """Verify multi-symbol lanes, .tf('5m'), .on('BTC'), missing_bar='skip', and verify_parity."""
    ts_all = [_START + timedelta(minutes=i + 1) for i in range(30)]
    btc_c = [100.0 + i for i in range(30)]
    eth_c = [200.0 + 2.0 * i for i in range(30)]
    keep_eth = [i for i in range(30) if i not in (7, 8)]
    data = {
        "BTC": _make_df(ts_all, btc_c),
        "ETH": _make_df([ts_all[i] for i in keep_eth], [eth_c[i] for i in keep_eth]),
    }
    strat = (
        Strategy("vw_multi_parity")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            vw_base=close.value_when(close >= 105.0, reset=close >= 115.0),
            vw_tf5=value_when(close, close >= 104.0).tf("5m"),
            vw_ref=close.on("BTC").value_when(close.on("BTC") >= 103.0),
        )
    )
    report = verify_parity(
        strat, data=data, timeframe="1m", warmup_bars=6, restart_bar=16, missing_bar="skip"
    )
    assert report.passed, report.summary()
    assert report.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 5. Core Streams: Registry, HTF Resampling, AuxStreamUpdate, Optional PyArrow
# ---------------------------------------------------------------------------


def test_core_streams_registry_nan_gating_and_htf_resampling() -> None:
    assert set(STANDARD_AUX_STREAMS) <= set(AUX_RESAMPLE_AGG)
    assert AUX_RESAMPLE_AGG["funding_settlement"] == "sum"
    assert set(AUX_RESAMPLE_AGG.values()) <= {"sum", "last", "mean"}
    for name in STANDARD_AUX_STREAMS:
        leaf = getattr(nt, name)
        assert isinstance(leaf, StreamField) and leaf.name == name
        assert leaf.required_streams() == frozenset({name}) and stream(name).structural_eq(leaf)

    n = 30
    ts = [_START + timedelta(minutes=3 * (i + 1)) for i in range(n)]
    df = _make_df(
        ts,
        [100.0 + 0.2 * i for i in range(n)],
        oi=[math.nan, math.nan, *[1000.0 + 10.0 * i for i in range(n - 2)]],
        buy_vol=[float(i + 1) for i in range(n)],
        funding_settlement=[0.0001 if (i % 5 in (1, 3)) else 0.0 for i in range(n)],
        custom_gamma=[math.nan] * 5 + [float(10 + i) for i in range(n - 5)],
    )
    strat = (
        Strategy("aux_htf")
        .long(enter=nt.oi > 1050.0, exit=nt.oi < 0.0)
        .size(pct_equity=0.1)
        .watch(
            oi_v=nt.oi,
            bv_15m=nt.buy_vol.tf("15m"),
            oi_15m=nt.oi.tf("15m"),
            fsettle_15m=stream("funding_settlement").tf("15m"),
            gamma_15m=stream("custom_gamma").tf("15m"),
        )
    )
    plan = strat.inspect(timeframe="3m")
    assert plan.required_streams == frozenset(
        {"oi", "buy_vol", "funding_settlement", "custom_gamma"}
    )
    assert plan.timeframes == ("3m", "15m")

    w = nt.run(strat, data=df, timeframe="3m", symbol="BTCUSDT").watched()
    assert math.isnan(float(w["oi_v"][0])) and math.isnan(float(w["oi_v"][1]))
    assert float(w["oi_v"][2]) == pytest.approx(1000.0)
    assert all(math.isnan(float(w["bv_15m"][i])) for i in range(4))
    assert float(w["bv_15m"][4]) == pytest.approx(15.0)
    assert float(w["oi_15m"][4]) == pytest.approx(1020.0)
    assert float(w["fsettle_15m"][4]) == pytest.approx(0.0002)
    assert math.isnan(float(w["gamma_15m"][4])) and float(w["gamma_15m"][9]) == pytest.approx(14.0)


def test_aux_stream_update_roundtrips_catalog_and_optional_lazy_pyarrow(tmp_path: Path) -> None:
    register_custom_data_class(AuxStreamUpdate)
    register_custom_data_class(AuxStreamUpdate)  # idempotent

    u_nan = AuxStreamUpdate(
        symbol="BTC",
        ts_event=1_700_000_000_000_000_000,
        values={"nan_v": math.nan, "pos_inf": math.inf, "neg_inf": -math.inf, "ok": 42.5},
    )
    assert u_nan.ts_init == u_nan.ts_event
    u_empty = AuxStreamUpdate(
        symbol="ETH",
        ts_event=1_700_000_060_000_000_000,
        values={},
        timeframe="1m",
        ts_init=1_700_000_060_000_000_001,
    )

    u_rt = AuxStreamUpdate.from_json(u_nan.to_json().encode("utf-8"))
    assert math.isnan(u_rt.values["nan_v"]) and math.isinf(u_rt.values["pos_inf"])
    assert u_rt.values["ok"] == pytest.approx(42.5)
    assert AuxStreamUpdate.from_json(u_empty.to_json()) == u_empty
    assert AuxStreamUpdate.from_dict({"symbol": "SOL", "ts_event": 100, "values": None}) == (
        AuxStreamUpdate(symbol="SOL", ts_event=100, values={}, ts_init=100)
    )

    cd_rt = CustomData.from_json_bytes(CustomData(AUX_STREAM_DATA_TYPE, u_nan).to_json_bytes())
    assert math.isnan(cd_rt.data.values["nan_v"]) and cd_rt.ts_event == u_nan.ts_event
    assert (
        AuxStreamUpdate.decode_record_batch_py({}, AuxStreamUpdate.encode_record_batch_py([])) == []
    )

    cat_dir = tmp_path / "aux_cat"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    catalog.write_custom_data(
        [CustomData(AUX_STREAM_DATA_TYPE, u_nan), CustomData(AUX_STREAM_DATA_TYPE, u_empty)]
    )
    loaded = catalog.query_custom_data(NautilusDataType.Custom("AuxStreamUpdate"))
    assert (
        len(loaded) == 2
        and math.isnan(loaded[0].data.values["nan_v"])
        and loaded[1].data == u_empty
    )

    # Verify pyarrow stays lazy on import/compile and missing pyarrow raises actionable ImportError
    blocked_script = """
import sys
from importlib.abc import MetaPathFinder

class BlockPyarrow(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pyarrow" or fullname.startswith("pyarrow."):
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        return None

sys.meta_path.insert(0, BlockPyarrow())
from nautilus_trader.model import CustomData
import naughty as nt
from naughty.streams import AUX_STREAM_DATA_TYPE, AuxStreamUpdate

assert "pyarrow" not in sys.modules
strat = nt.Strategy("no_pa").long(enter=nt.oi > 500.0).size(pct_equity=0.5)
assert nt.compile_strategy(strat, instruments=["BTCUSDT.BINANCE"], timeframe="1h") is not None
upd = AuxStreamUpdate(symbol="BTC", ts_event=555, values={"oi": 900.0}, timeframe="1m")
assert AuxStreamUpdate.arrow_schema_py() is None
cd = CustomData(AUX_STREAM_DATA_TYPE, upd)
assert CustomData.from_json_bytes(cd.to_json_bytes()).data == upd
try:
    AuxStreamUpdate.encode_record_batch_py([upd])
except ImportError as exc:
    assert "pyarrow" in str(exc) and "naughty[pandas]" in str(exc)
else:
    raise AssertionError("Expected ImportError")
assert "pyarrow" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", blocked_script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 6. Expression & DSL Error Handling, Type Safety, Scoping & Subclass Contracts
# ---------------------------------------------------------------------------


def test_expr_bool_guard_immutability_subclass_and_scoping_contracts() -> None:
    cond = close > 100.0
    for bad_bool in (
        lambda: bool(close),
        lambda: bool(cond),
        lambda: cond and (open_ > 50.0),
        lambda: cond or (open_ > 50.0),
        lambda: not cond,
    ):
        with pytest.raises(TypeError, match="Expr cannot be evaluated as a Python bool"):
            bad_bool()

    b1 = when(cond, 1.0)
    assert isinstance(b1, WhenBuilder) and not isinstance(b1, Expr)
    with pytest.raises(TypeError, match="WhenBuilder cannot be evaluated as a Python bool"):
        bool(b1)
    # WhenBuilder is immutable
    b2 = b1.when(close < 50.0, -1.0)
    assert len(b1.branches) == 1 and len(b2.branches) == 2

    # AST nodes are frozen
    with pytest.raises(FrozenInstanceError):
        cast("Any", close).symbol = "BTC"

    # Non-Expr / non-scalar == returns Python False/True identity fallback
    assert (close == None) is False  # noqa: E711
    assert (close != None) is True  # noqa: E711
    assert (close == "close") is False

    # Custom Expr subclass without slots=True/eq=False still preserves DSL == and structural hash
    @dataclass(frozen=True)
    class CustomExpr(Expr[float]):
        val: float

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

    a, b, c = CustomExpr(1.5), CustomExpr(1.5), CustomExpr(2.0)
    eq_ab = a == b
    assert isinstance(eq_ab, BinaryExpr) and eq_ab.op is BinaryOp.EQ
    assert a.structural_eq(b) and not a.structural_eq(c) and hash(a) == hash(b)

    # Partial vs full .on() rebind & symbol-free no-op
    lit = as_expr(1.0)
    assert lit.on("BTC") is lit
    assert as_expr(-0.0).structural_eq(as_expr(0.0))
    ratio = (close / close["BTC"]).on("ETH")
    assert not ratio.has_unbound_leaves() and ratio.referenced_symbols() == frozenset(
        {"BTC", "ETH"}
    )
    with pytest.raises(InvalidExprError, match="Cannot rebind"):
        ratio.on("SOL")
    # Leaf-only indexing
    with pytest.raises(TypeError):
        _ = cast("Any", close + open_)["BTC"]

    # Nested .tf() rejected directly and transitively
    for bad_tf in (
        lambda: close.tf("1h").tf("4h"),
        lambda: (close.tf("1h") + open_).tf("4h"),
        lambda: when(close.tf("1h") > 0, 1.0).otherwise(0.0).tf("4h"),
    ):
        with pytest.raises(InvalidExprError, match=r"Nested \.tf"):
            bad_tf()

    # ScopedExprKey deduplication across equivalent expressions and distinct scopes
    e1 = when((close.lag(2) + 1) > 0, close / open_).otherwise(0)
    e2 = when((close.lag(2) + 1.0) > 0.0, close / open_).otherwise(0.0)
    assert len({ScopedExprKey.of(e1), ScopedExprKey.of(e2), ScopedExprKey.of(e1, "BTC")}) == 2
    assert as_expr(math.nan).structural_eq(as_expr(math.nan))


def test_dsl_validation_errors_across_expr_ta_cs_sessions_and_strategy_annotations() -> None:
    """Comprehensive black-box validation error checks across Expr, TA, CS, Sessions, @strategy."""
    cond = close > 0.0

    @indicator(window="period")
    def dyn_udf(x: np.ndarray, period: int = 5) -> float:
        return float(np.mean(x))

    @indicator(window="win", min_periods="mp")
    def mp_udf(x: np.ndarray, win: int = 10, mp: int = 2) -> float:
        return float(np.mean(x))

    bad_calls: list[Callable[[], object]] = [
        # Bool rejected in arithmetic, unary math, ordered comparisons, equality mismatch, TA, CS
        lambda: close + cast("Any", True),
        lambda: cast("Any", False) * close,
        lambda: cast("Any", cond) + 1.0,
        lambda: -cast("Any", cond),
        cond.log,
        lambda: close > cast("Any", True),
        lambda: operator.eq(close, True),
        lambda: close == cond,
        all_of,
        any_of,
        lambda: all_of(cond, cast("Any", close)),
        lambda: not_(cast("Any", close)),
        lambda: cond.sma(5),
        lambda: cond.cs,
        # Clip, lag, crosses, hold, cooldown, value_when
        close.clip,
        lambda: close.clip(5.0, 2.0),
        lambda: close.clip(math.nan, 1.0),
        lambda: close.lag(0),
        lambda: close.lag(-1),
        lambda: close.lag(cast("Any", True)),
        lambda: close.crosses_above(cast("Any", True)),
        lambda: hold(enter=cast("Any", close), exit=cond),
        lambda: hold(enter=cond, exit=cond, on_conflict=cast("Any", "ignore")),
        lambda: close.cooldown(3),
        lambda: cooldown(cond, 0),
        lambda: cooldown(cond, cast("Any", True)),
        lambda: value_when(cast("Any", cond), cond),
        lambda: value_when(close, cast("Any", close)),
        lambda: value_when(close, cond, reset=cast("Any", 1)),
        # Timeframes, clock times, timezones, bps, BarField/stream
        lambda: parse_timeframe_ns("0m"),
        lambda: parse_timeframe_ns("3b"),
        lambda: parse_timeframe_ns("4H"),
        lambda: parse_clock_time_sec("24:00"),
        lambda: parse_clock_time_sec("12:60"),
        lambda: resolve_zoneinfo("Not/A_Zone"),
        lambda: bps(cast("Any", True)),
        lambda: BarField(cast("Any", "vwap")),
        lambda: stream(" "),
        # Sessions, session_range, weekday_mask, masked_*
        lambda: in_session(exclude=cast("Any", "12:00-13:00")),
        lambda: in_session(exclude=("12:00",)),
        lambda: in_session(weekdays=[]),
        lambda: in_session(weekdays=[7]),
        lambda: in_session(exclude_dates=cast("Any", "2026-12-25")),
        lambda: in_session(exclude_dates=["2026-02-29"]),
        lambda: in_session(exclude_dates=[cast("Any", datetime(2026, 12, 25, tzinfo=UTC))]),
        lambda: in_session(exclude_month_days=cast("Any", "12-25")),
        lambda: in_session(exclude_month_days=[(2, 30)]),
        lambda: in_session(skip_half_hour=cast("Any", 1)),
        lambda: session_range("Invalid/Zone", "09:00", "10:00"),
        lambda: session_range("UTC", "09:00", "10:00", weekdays=()),
        lambda: session_range("UTC", "09:00", "10:00", high_expr=cast("Any", cond)),
        lambda: weekday_mask(tz="America/New_York", closed_bar=True),
        lambda: weekday_mask(closed_bar=cast("Any", 1)),
        lambda: masked_mean(cast("Any", 1.0), cond, 3),
        lambda: masked_mean(close, cast("Any", True), 3),
        lambda: masked_mean(close, cond, 0),
        lambda: masked_mean(close, cond, 5, lookback=4),
        lambda: masked_std(close, cond, 1, ddof=1),
        lambda: masked_std(close, cond, 5, ddof=2),
        # TA builders & UDFs
        lambda: sma(0),
        lambda: ema(-1),
        lambda: rma(0),
        lambda: wma(0),
        lambda: dema(0),
        lambda: hma(1),
        lambda: kama(close, slow_period=1),
        lambda: vwma(0),
        lambda: rsi(0),
        lambda: atr(0),
        lambda: atr(14, method=cast("Any", "wma")),
        lambda: adx(0),
        lambda: bbands(20, k=0.0),
        lambda: bbands(20, ddof=2),
        lambda: bbands(20, ma=cast("Any", "wma")),
        lambda: keltner(0, 2.0),
        lambda: keltner(10, 2.0, atr_period=0),
        lambda: donchian(0),
        lambda: macd(26, 12, 9),
        lambda: ewma(close),
        lambda: ewma(close, alpha=0.2, span=9.0),
        lambda: ewma(close, alpha=1.1),
        lambda: ewma(close, span=0.5),
        lambda: ewma(close, halflife=0.0),
        lambda: ewma(close, com=-0.1),
        lambda: StreamingEwma(alpha=0.0),
        lambda: close.ret(0),
        lambda: close.ret_vol(1),
        lambda: close.std(1, ddof=1),
        lambda: close.zscore(1),
        lambda: rolling_beta(close, volume, 1),
        lambda: dyn_udf(close, period=0),
        lambda: mp_udf(close, win=5, mp=6),
        lambda: mp_udf(close, win=5, mp=0),
        lambda: StreamingUdf(lambda x: float(x[-1]), num_inputs=1, window=10, warmup=5),
        # CS parameter & where/neutralize validation
        lambda: close.cs.winsorize(-0.01),
        lambda: close.cs.winsorize(0.5),
        lambda: close.cs.top(0),
        lambda: close.cs.bottom(cast("Any", True)),
        lambda: close.cs.scale(gross=0.0),
        lambda: close.cs.scale(gross=1.0, max_abs=0.0),
        lambda: close.cs.rank(pct=cast("Any", 1)),
        lambda: close.cs.rank(where=cast("Any", close)),
        lambda: close.cs.neutralize(cast("Any", cond)),
        lambda: close.cs.neutralize(close, gross=0.0),
        lambda: close.cs.neutralize(close, max_abs=-0.1),
        lambda: close.cs.neutralize(close, where=cast("Any", close)),
    ]
    for call in bad_calls:
        with pytest.raises(InvalidExprError):
            call()

    # Valid parsing smoke checks
    assert parse_timeframe_spec("15m") == (15, "m")
    assert parse_timeframe_ns("1d") == 86_400 * _NS_PER_SEC
    assert parse_clock_time_sec("9:05:00") == ("09:05", 9 * 3600 + 5 * 60)
    assert bps(4) == pytest.approx(0.0004)
    assert HoldConflict("exit") is HoldConflict.EXIT

    # @strategy unresolved return / benign scalar annotations vs unresolvable sweep domain
    def with_unresolved_return(fast: int, label: str = "ok") -> Strategy:
        return Strategy(str(label)).long(enter=sma(fast) > close).size(pct_equity=0.5)

    with_unresolved_return.__annotations__ = {
        "fast": "Annotated[int, Range(5, 15, 5)]",
        "label": "UnknownLabelType",
        "return": "NonExistentReturnType",
    }
    tmpl = strategy(with_unresolved_return)
    assert tmpl.params[0].values() == (5, 10, 15) and tmpl.params[1].values() == ("ok",)

    def bad_sweep_domain(fast: int) -> Strategy:
        return Strategy().long(enter=sma(fast) > close).size(pct_equity=0.5)

    bad_sweep_domain.__annotations__ = {
        "fast": "Annotated[int, NonExistentRange(1, 5)]",
        "return": "Strategy",
    }
    with pytest.raises(InvalidExprError, match="Failed to resolve sweep annotation"):
        strategy(bad_sweep_domain)

    # in_session date/month-day deduplication & canonical equality
    clk_a = in_session(
        tz="America/New_York",
        start="9:30",
        end="16:00:00",
        exclude_dates=["2026-07-03", date(2026, 7, 3)],
        exclude_month_days=[(12, 25), "01-01", "12-25"],
        weekdays=[2, 0, 2],
    )
    clk_b = in_session(
        tz="America/New_York",
        start="09:30",
        end="16:00",
        exclude_dates=(date(2026, 7, 3),),
        exclude_month_days=((1, 1), (12, 25)),
        weekdays=(0, 2),
    )
    assert isinstance(clk_a, SessionClockExpr) and clk_a.structural_eq(clk_b)
    assert hash(clk_a) == hash(clk_b)
