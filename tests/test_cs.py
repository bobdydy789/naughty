"""Unit tests for naughty.cs AST nodes, parameter validation, CSE, and 1D NumPy kernels."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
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


def test_cs_enum_and_frozen_slots() -> None:
    node = close.cs.rank()
    assert not hasattr(node, "__dict__")
    assert not hasattr(close.cs, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast("Any", node).pct = False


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


def test_winsorize_parameter_validation() -> None:
    assert close.cs.winsorize(0.0).p == 0.0
    assert close.cs.winsorize(0.499).p == pytest.approx(0.499)
    for bad_p in (-0.01, 0.5, 0.9, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError):
            close.cs.winsorize(cast("Any", bad_p))


def test_top_and_bottom_parameter_validation() -> None:
    assert close.cs.top(1).k == 1
    assert close.cs.bottom(10).k == 10
    for bad_k in (0, -1, -50, True, False, 1.5, "3"):
        with pytest.raises(InvalidExprError):
            close.cs.top(cast("Any", bad_k))
        with pytest.raises(InvalidExprError):
            close.cs.bottom(cast("Any", bad_k))


def test_scale_parameter_validation() -> None:
    s = close.cs.scale(gross=2, max_abs=0.25)
    assert s.gross == 2.0 and s.max_abs == 0.25
    for bad in [
        lambda: close.cs.scale(gross=0.0),
        lambda: close.cs.scale(gross=-1.0),
        lambda: close.cs.scale(gross=float("inf")),
        lambda: close.cs.scale(gross=float("nan")),
        lambda: close.cs.scale(gross=cast("Any", True)),
        lambda: close.cs.scale(gross=1.0, max_abs=0.0),
        lambda: close.cs.scale(gross=1.0, max_abs=-0.05),
        lambda: close.cs.scale(gross=1.0, max_abs=float("nan")),
        lambda: close.cs.scale(gross=1.0, max_abs=float("inf")),
        lambda: close.cs.scale(gross=1.0, max_abs=cast("Any", False)),
        lambda: close.cs.rank(pct=cast("Any", 1)),
        lambda: CrossSection(cast("Any", close > 0)),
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


def test_eval_rank_pct_and_ordinal_with_ties_nan_and_universe_mask() -> None:
    vals = np.array([10.0, 20.0, np.nan, 20.0, 50.0, 999.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, False], dtype=np.bool_)

    r_ord = eval_cs_op(close.cs.rank(pct=False), vals, mask)
    assert np.isnan(r_ord[2]) and np.isnan(r_ord[5])
    np.testing.assert_allclose(r_ord[[0, 1, 3, 4]], [1.0, 2.5, 2.5, 4.0])

    r_pct = eval_cs_op(close.cs.rank(pct=True), vals, mask)
    assert np.isnan(r_pct[2]) and np.isnan(r_pct[5])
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
    single_mask = np.array([False, True, False, False, False, False])
    assert eval_cs_op(close.cs.rank(pct=True), vals, single_mask)[1] == pytest.approx(0.5)
    assert eval_cs_op(close.cs.rank(pct=False), vals, single_mask)[1] == pytest.approx(1.0)


def test_eval_demean_excludes_nan_and_masked_instruments() -> None:
    vals = np.array([2.0, 4.0, 6.0, np.nan, 100.0, np.inf], dtype=np.float64)
    mask = np.array([True, True, True, True, False, True], dtype=np.bool_)

    dm = eval_cs_op(close.cs.demean(), vals, mask)
    assert np.all(np.isnan(dm[3:]))
    np.testing.assert_allclose(dm[:3], [-2.0, 0.0, 2.0])
    assert float(np.sum(dm[:3])) == pytest.approx(0.0, abs=1e-15)


def test_eval_zscore_standardization_zero_variance_and_small_n() -> None:
    vals = np.array([2.0, 4.0, 6.0, np.nan, 100.0], dtype=np.float64)
    mask = np.array([True, True, True, True, False], dtype=np.bool_)

    zs = eval_cs_op(close.cs.zscore(), vals, mask)
    assert np.isnan(zs[3]) and np.isnan(zs[4])
    np.testing.assert_allclose(zs[:3], [-1.0, 0.0, 1.0])

    # IEEE-754 constant array (0.1 rounding trap) must return exact 0.0
    const_vals = np.array([0.1, 0.1, 0.1, np.nan], dtype=np.float64)
    zs_const = eval_cs_op(close.cs.zscore(), const_vals, np.array([True, True, True, True]))
    np.testing.assert_array_equal(zs_const[:3], [0.0, 0.0, 0.0])
    assert np.isnan(zs_const[3])

    # Single valid item -> 0.0 for valid, NaN for excluded
    zs_one = eval_cs_op(close.cs.zscore(), np.array([42.0, np.nan]), np.array([True, True]))
    assert zs_one[0] == 0.0 and np.isnan(zs_one[1])


def test_eval_winsorize_quantiles_and_p_zero_identity() -> None:
    vals = np.array([-100.0, 1.0, 2.0, 3.0, 100.0, np.nan, 500.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, True, False], dtype=np.bool_)

    win = eval_cs_op(close.cs.winsorize(0.25), vals, mask)
    assert np.isnan(win[5]) and np.isnan(win[6])
    np.testing.assert_allclose(win[:5], [1.0, 1.0, 2.0, 3.0, 3.0])

    win0 = eval_cs_op(close.cs.winsorize(0.0), vals, mask)
    np.testing.assert_allclose(win0[:5], vals[:5])


def test_eval_top_and_bottom_deterministic_tie_breaking_and_exclusions() -> None:
    vals = np.array([999.0, 10.0, 5.0, 10.0, 10.0, np.nan, -20.0], dtype=np.float64)
    mask = np.array([False, True, True, True, True, True, True], dtype=np.bool_)

    top2 = eval_cs_op(close.cs.top(2), vals, mask)
    assert top2.dtype == np.bool_
    np.testing.assert_array_equal(top2, [False, True, False, True, False, False, False])

    bot2 = eval_cs_op(close.cs.bottom(2), vals, mask)
    np.testing.assert_array_equal(bot2, [False, False, True, False, False, False, True])

    top99 = eval_cs_op(close.cs.top(99), vals, mask)
    np.testing.assert_array_equal(top99, [False, True, True, True, True, False, True])


def test_eval_scale_waterfilling_excluded_zero_weight_and_zero_sum() -> None:
    vals = np.array([10.0, 2.0, -1.0, -1.0, np.nan, 50.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, False], dtype=np.bool_)

    w_uncapped = eval_cs_op(close.cs.scale(gross=1.0), vals, mask)
    assert w_uncapped[4] == 0.0 and w_uncapped[5] == 0.0
    assert float(np.sum(np.abs(w_uncapped))) == pytest.approx(1.0)

    w_capped = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.4), vals, mask)
    np.testing.assert_allclose(w_capped, [0.4, 0.3, -0.15, -0.15, 0.0, 0.0])
    assert float(np.sum(np.abs(w_capped))) == pytest.approx(1.0)
    assert float(np.max(np.abs(w_capped))) <= 0.4 + 1e-12

    w_infeasible = eval_cs_op(
        close.cs.scale(gross=1.0, max_abs=0.2),
        np.array([5.0, -3.0, np.nan]),
        np.array([True, True, True]),
    )
    np.testing.assert_allclose(w_infeasible, [0.2, -0.2, 0.0])

    w_zero = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.1), np.zeros(4), np.ones(4, bool))
    np.testing.assert_array_equal(w_zero, np.zeros(4))


def test_full_pipeline_empty_universe_and_shape_validation() -> None:
    raw = np.array([12.0, -3.0, 1.5, 4.0, -8.0, 0.5, np.nan, 99.0], dtype=np.float64)
    mask = np.array([True, True, True, True, True, True, True, False], dtype=np.bool_)

    s1 = eval_cs_op(close.cs.winsorize(0.05), raw, mask)
    s2 = eval_cs_op(close.cs.zscore(), s1, mask)
    s3 = eval_cs_op(close.cs.demean(), s2, mask)
    weights = eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.35), s3, mask)

    assert weights[6] == 0.0 and weights[7] == 0.0
    assert float(np.sum(np.abs(weights))) == pytest.approx(1.0)
    assert float(np.max(np.abs(weights))) <= 0.35 + 1e-12

    all_nan = np.array([np.nan, np.nan])
    assert np.all(np.isnan(eval_cs_op(close.cs.rank(), all_nan)))
    assert np.all(np.isnan(eval_cs_op(close.cs.zscore(), all_nan)))
    assert np.all(np.isnan(eval_cs_op(close.cs.demean(), all_nan)))
    assert np.all(np.isnan(eval_cs_op(close.cs.winsorize(0.1), all_nan)))
    np.testing.assert_array_equal(eval_cs_op(close.cs.top(1), all_nan), [False, False])
    np.testing.assert_array_equal(eval_cs_op(close.cs.scale(1.0), all_nan), [0.0, 0.0])

    with pytest.raises(ValueError, match="1D"):
        eval_cs_op(close.cs.demean(), np.ones((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        eval_cs_op(close.cs.demean(), np.ones(3), np.ones(2, dtype=bool))
