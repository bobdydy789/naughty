"""Unit tests for naughty.cs AST nodes, parameter validation, CSE, and 1D NumPy kernels."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest

from naughty.cs import CrossSection, CsExpr, CsOp, eval_cs_op
from naughty.expr import (
    BinaryExpr,
    BinaryOp,
    ExprDType,
    InvalidExprError,
    ScopedExprKey,
    close,
    open_,
)


def test_cs_fluent_pipeline_chaining_and_dtypes() -> None:
    alpha = -(close - open_)
    pipeline = alpha.cs.winsorize(0.05).cs.zscore().cs.demean().cs.scale(gross=1.0, max_abs=0.08)
    assert isinstance(pipeline, CsExpr)
    assert pipeline.op is CsOp.SCALE
    assert pipeline.dtype is ExprDType.FLOAT
    assert pipeline.is_cs_node() is True
    assert pipeline.has_cs_node() is True
    assert (pipeline * 2.0).has_cs_node() is True
    kids = pipeline.children()
    assert len(kids) == 1
    assert kids[0].structural_eq(alpha.cs.winsorize(0.05).cs.zscore().cs.demean())


def test_cs_top_and_bottom_return_bool_expr_and_forbid_cs_chaining() -> None:
    alpha = close - open_
    top_mask = alpha.cs.top(5)
    bot_mask = alpha.cs.bottom(3)

    assert top_mask.dtype is ExprDType.BOOL
    assert bot_mask.dtype is ExprDType.BOOL
    assert top_mask.is_cs_node() is True

    with pytest.raises(InvalidExprError):
        _ = top_mask.cs
    # Explicit .as_float() enables downstream float / cs operations
    assert top_mask.as_float().cs.demean().dtype is ExprDType.FLOAT


def test_cs_parameter_validation_and_normalization() -> None:
    w_neg_zero = close.cs.winsorize(-0.0)
    assert w_neg_zero.p == 0.0 and math.copysign(1.0, w_neg_zero.p) > 0.0
    assert w_neg_zero.structural_eq(close.cs.winsorize(0.0))
    assert close.cs.winsorize(0.499).p == pytest.approx(0.499)
    assert close.cs.top(1).k == 1
    assert close.cs.bottom(10).k == 10
    s = close.cs.scale(gross=2, max_abs=0.25)
    assert s.gross == 2.0 and s.max_abs == 0.25

    for bad_p in (-0.01, 0.5, 0.9, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(InvalidExprError):
            close.cs.winsorize(cast("Any", bad_p))

    for bad_k in (0, -1, -50, True, False, 1.5, "3"):
        with pytest.raises(InvalidExprError):
            close.cs.top(cast("Any", bad_k))
        with pytest.raises(InvalidExprError):
            close.cs.bottom(cast("Any", bad_k))

    for bad in [
        lambda: close.cs.scale(gross=0.0),
        lambda: close.cs.scale(gross=-1.0),
        lambda: close.cs.scale(gross=float("inf")),
        lambda: close.cs.scale(gross=float("-inf")),
        lambda: close.cs.scale(gross=float("nan")),
        lambda: close.cs.scale(gross=cast("Any", True)),
        lambda: close.cs.scale(gross=1.0, max_abs=0.0),
        lambda: close.cs.scale(gross=1.0, max_abs=-0.05),
        lambda: close.cs.scale(gross=1.0, max_abs=float("nan")),
        lambda: close.cs.scale(gross=1.0, max_abs=float("inf")),
        lambda: close.cs.scale(gross=1.0, max_abs=float("-inf")),
        lambda: close.cs.scale(gross=1.0, max_abs=cast("Any", False)),
        lambda: close.cs.rank(pct=cast("Any", 1)),
        lambda: CrossSection(cast("Any", close > 0)),
        lambda: CsExpr(cast("Any", "rank"), close),
        lambda: CsExpr(CsOp.RANK, cast("Any", close > 0)),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_cs_expr_dsl_equality_rebind_and_scoped_cse_deduplication() -> None:
    a = (close / open_).cs.rank(pct=True)
    b = (close / open_).cs.rank(pct=True)
    c = (close / open_).cs.rank(pct=False)

    eq_node = a == b
    assert isinstance(eq_node, BinaryExpr) and eq_node.op is BinaryOp.EQ
    assert a.structural_eq(b)
    assert not a.structural_eq(c)
    assert hash(a) == hash(b)

    keys = {
        ScopedExprKey.of(a),
        ScopedExprKey.of(b),
        ScopedExprKey.of(c),
        ScopedExprKey.of(a, tf_scope="4h"),
    }
    assert len(keys) == 3

    rebound = (close / close["BTCUSDT"]).cs.zscore().on("ETHUSDT")
    assert rebound.has_unbound_leaves() is False
    assert rebound.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    with pytest.raises(InvalidExprError):
        rebound.on("SOLUSDT")


def test_eval_rank_pct_and_ordinal_with_ties_nonfinite_and_universe_mask() -> None:
    vals = np.array([10.0, 20.0, np.nan, 20.0, 50.0, 999.0, np.inf, -np.inf], dtype=np.float64)
    mask = np.array([True, True, True, True, True, False, True, True], dtype=np.bool_)

    r_ord = eval_cs_op(close.cs.rank(pct=False), vals, mask)
    assert np.all(np.isnan(r_ord[[2, 5, 6, 7]]))
    np.testing.assert_allclose(r_ord[[0, 1, 3, 4]], [1.0, 2.5, 2.5, 4.0])

    r_pct = eval_cs_op(close.cs.rank(pct=True), vals, mask)
    assert np.all(np.isnan(r_pct[[2, 5, 6, 7]]))
    np.testing.assert_allclose(r_pct[[0, 1, 3, 4]], [0.0, 0.5, 0.5, 1.0])

    # All-tied active cross-section centers at 0.5 when pct=True
    r_tied = eval_cs_op(
        close.cs.rank(pct=True),
        np.array([7.0, 7.0, 7.0, np.nan]),
        np.array([True, True, True, True]),
    )
    np.testing.assert_allclose(r_tied[:3], [0.5, 0.5, 0.5])
    assert np.isnan(r_tied[3])

    # Single valid element returns 0.5 for pct=True and 1.0 for pct=False
    single_mask = np.array([False, True, False, False, False, False, False, False])
    assert eval_cs_op(close.cs.rank(pct=True), vals, single_mask)[1] == pytest.approx(0.5)
    assert eval_cs_op(close.cs.rank(pct=False), vals, single_mask)[1] == pytest.approx(1.0)


def test_eval_demean_excludes_nonfinite_and_masked_instruments() -> None:
    vals = np.array([2.0, 4.0, 6.0, np.nan, 100.0, np.inf], dtype=np.float64)
    mask = np.array([True, True, True, True, False, True], dtype=np.bool_)

    dm = eval_cs_op(close.cs.demean(), vals, mask)
    assert np.all(np.isnan(dm[3:]))
    np.testing.assert_allclose(dm[:3], [-2.0, 0.0, 2.0])
    assert float(np.sum(dm[:3])) == pytest.approx(0.0, abs=1e-15)

    # Single valid instrument demeans to exact 0.0
    dm_one = eval_cs_op(close.cs.demean(), np.array([42.0, np.nan]))
    assert dm_one[0] == 0.0 and np.isnan(dm_one[1])


def test_eval_zscore_standardization_zero_variance_overflow_and_small_n() -> None:
    vals = np.array([2.0, 4.0, 6.0, np.nan, 100.0], dtype=np.float64)
    mask = np.array([True, True, True, True, False], dtype=np.bool_)

    zs = eval_cs_op(close.cs.zscore(), vals, mask)
    assert np.isnan(zs[3]) and np.isnan(zs[4])
    np.testing.assert_allclose(zs[:3], [-1.0, 0.0, 1.0])

    # General vector satisfies mean==0 and sample std(ddof=1)==1 invariants
    gen = np.array([-3.5, 0.25, 1.8, 7.2, 11.0], dtype=np.float64)
    zs_gen = eval_cs_op(close.cs.zscore(), gen)
    assert float(np.mean(zs_gen)) == pytest.approx(0.0, abs=1e-14)
    assert float(np.std(zs_gen, ddof=1)) == pytest.approx(1.0, abs=1e-14)

    # IEEE-754 constant array (0.1 rounding trap) must return exact 0.0
    const_vals = np.array([0.1, 0.1, 0.1, np.nan], dtype=np.float64)
    zs_const = eval_cs_op(close.cs.zscore(), const_vals)
    np.testing.assert_array_equal(zs_const[:3], [0.0, 0.0, 0.0])
    assert np.isnan(zs_const[3])

    # Single valid item -> 0.0; extreme std overflow -> safe 0.0 (never NaN)
    zs_one = eval_cs_op(close.cs.zscore(), np.array([42.0, np.nan]))
    assert zs_one[0] == 0.0 and np.isnan(zs_one[1])
    with np.errstate(over="ignore"):
        zs_overflow = eval_cs_op(close.cs.zscore(), np.array([1e308, -1e308], dtype=np.float64))
    np.testing.assert_array_equal(zs_overflow, [0.0, 0.0])


def test_eval_winsorize_quantiles_single_valid_and_p_zero_identity() -> None:
    vals = np.array([-100.0, 1.0, 2.0, 3.0, 100.0, np.nan, 500.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, True, False], dtype=np.bool_)

    win = eval_cs_op(close.cs.winsorize(0.25), vals, mask)
    assert np.isnan(win[5]) and np.isnan(win[6])
    np.testing.assert_allclose(win[:5], [1.0, 1.0, 2.0, 3.0, 3.0])

    win0 = eval_cs_op(close.cs.winsorize(0.0), vals, mask)
    np.testing.assert_allclose(win0[:5], vals[:5])

    # Single valid item is unchanged regardless of p
    win1 = eval_cs_op(close.cs.winsorize(0.2), np.array([7.5, np.nan]))
    assert win1[0] == 7.5 and np.isnan(win1[1])


def test_eval_top_and_bottom_deterministic_tie_breaking_and_exclusions() -> None:
    vals = np.array([999.0, 10.0, -5.0, 10.0, 10.0, np.nan, -5.0, -5.0], dtype=np.float64)
    mask = np.array([False, True, True, True, True, True, True, True], dtype=np.bool_)

    # Mergesort breaks ties deterministically by lowest array index for both top and bottom
    top2 = eval_cs_op(close.cs.top(2), vals, mask)
    assert top2.dtype == np.bool_
    np.testing.assert_array_equal(top2, [False, True, False, True, False, False, False, False])

    bot2 = eval_cs_op(close.cs.bottom(2), vals, mask)
    assert bot2.dtype == np.bool_
    np.testing.assert_array_equal(bot2, [False, False, True, False, False, False, True, False])

    # k > n_valid selects all valid instruments only
    top99 = eval_cs_op(close.cs.top(99), vals, mask)
    np.testing.assert_array_equal(top99, [False, True, True, True, True, False, True, True])


def test_eval_scale_waterfilling_cascading_caps_sign_preservation_and_guards() -> None:
    vals = np.array([10.0, 2.0, -1.0, -1.0, np.nan, 50.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, False], dtype=np.bool_)

    w_uncapped = eval_cs_op(close.cs.scale(gross=1.0), vals, mask)
    assert w_uncapped[4] == 0.0 and w_uncapped[5] == 0.0
    assert float(np.sum(np.abs(w_uncapped))) == pytest.approx(1.0)

    # Single-pass cap
    w_capped = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.4), vals, mask)
    np.testing.assert_allclose(w_capped, [0.4, 0.3, -0.15, -0.15, 0.0, 0.0])

    # Multi-pass cascading water-fill: pinning index 0 causes index 1 to overflow in pass 2
    cascade = np.array([100.0, -20.0, 2.0, -2.0], dtype=np.float64)
    w_cascade = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.4), cascade)
    np.testing.assert_allclose(w_cascade, [0.4, -0.4, 0.1, -0.1])
    assert float(np.sum(np.abs(w_cascade))) == pytest.approx(1.0)
    assert float(np.max(np.abs(w_cascade))) <= 0.4 + 1e-12

    # Zero inputs stay exactly 0.0 even when non-zero elements pin below target gross
    w_with_zeros = eval_cs_op(
        close.cs.scale(gross=1.0, max_abs=0.4),
        np.array([-10.0, 0.0, 0.0], dtype=np.float64),
    )
    np.testing.assert_allclose(w_with_zeros, [-0.4, 0.0, 0.0])

    # Infeasible cap (n_valid * max_abs < gross) pins all non-zero valid items at +/-max_abs
    w_infeasible = eval_cs_op(
        close.cs.scale(gross=1.0, max_abs=0.2),
        np.array([5.0, -3.0, np.nan]),
    )
    np.testing.assert_allclose(w_infeasible, [0.2, -0.2, 0.0])

    # All-zero or L1-overflow inputs return exact zeros without NaN
    w_zero = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.1), np.zeros(4))
    np.testing.assert_array_equal(w_zero, np.zeros(4))
    with np.errstate(over="ignore"):
        w_overflow = eval_cs_op(
            close.cs.scale(gross=1.0), np.array([1e308, 1e308], dtype=np.float64)
        )
    np.testing.assert_array_equal(w_overflow, [0.0, 0.0])


def test_full_pipeline_empty_all_nan_and_shape_validation() -> None:
    raw = np.array([12.0, -3.0, 1.5, 4.0, -8.0, 0.5, np.nan, 99.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, True, True, False], dtype=np.bool_)

    s1 = eval_cs_op(close.cs.winsorize(0.05), raw, mask)
    s2 = eval_cs_op(close.cs.zscore(), s1, mask)
    s3 = eval_cs_op(close.cs.demean(), s2, mask)
    weights = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.35), s3, mask)

    assert weights[6] == 0.0 and weights[7] == 0.0
    assert float(np.sum(np.abs(weights))) == pytest.approx(1.0)
    assert float(np.max(np.abs(weights))) <= 0.35 + 1e-12

    # All-NaN and empty (length-0) inputs across every operator
    for arr in (np.array([np.nan, np.nan]), np.array([], dtype=np.float64)):
        n = arr.shape[0]
        float_nodes = (
            close.cs.rank(),
            close.cs.zscore(),
            close.cs.demean(),
            close.cs.winsorize(0.1),
        )
        for node in float_nodes:
            out = eval_cs_op(node, arr)
            assert out.shape == (n,) and np.all(np.isnan(out))
        for bool_node in (close.cs.top(1), close.cs.bottom(1)):
            out_b = eval_cs_op(bool_node, arr)
            assert out_b.shape == (n,) and out_b.dtype == np.bool_ and not np.any(out_b)
        out_s = eval_cs_op(close.cs.scale(1.0), arr)
        assert out_s.shape == (n,) and np.all(out_s == 0.0)

    with pytest.raises(ValueError, match="1D"):
        eval_cs_op(close.cs.demean(), np.ones((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        eval_cs_op(close.cs.demean(), np.ones(3), np.ones(2, dtype=bool))
