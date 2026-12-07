"""Regression tests for DSL core hardening, subpackage decomposition, and Python 3.15 idioms."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, get_overloads

import numpy as np
import pytest

import naughty as nt
from naughty import cs, expr, streams, ta
from naughty.compiler._primitives import (
    _extract_multi_output_values,
    _make_multi_output_spec,
)
from naughty.expr import (
    BinaryExpr,
    BinaryOp,
    Expr,
    ExprDType,
    HoldConflict,
    InvalidExprError,
    UnaryOp,
    close,
    in_session,
    stream,
)
from naughty.strategy import (
    DriftMode,
    DurationKind,
    OppositePolicy,
    OrderKind,
    PriceRuleKind,
    ReenterMode,
    SizeKind,
    StopAnchor,
    StopCooldown,
    StopRef,
    Strategy,
    StrategyMode,
    strategy,
)
from naughty.ta import (
    BBandsNode,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RollingOp,
    StreamingRollingStats,
    StreamingStatOp,
)


def test_bbands_overloads_attached_and_all_call_forms() -> None:
    assert len(get_overloads(ta.bbands)) == 6
    forms = (
        ta.bbands(),
        ta.bbands(14),
        ta.bbands(14, 2.5),
        ta.bbands(14, k=2.5),
        ta.bbands(close, 14, 2.5),
        ta.bbands(close, 14, k=2.5),
        ta.bbands(close, period=14, k=2.5),
        ta.bbands(source=close, period=14, k=2.5),
        close.bbands(14, 2.5),
    )
    roots: list[BBandsNode] = []
    for out in forms:
        assert isinstance(out.upper, OutputFieldExpr) and isinstance(out.upper.root, BBandsNode)
        roots.append(out.upper.root)
    assert all(root.structural_eq(roots[2]) for root in roots[3:])


def test_symbol_leaf_exprs_are_strictly_slotted() -> None:
    leaves = (
        nt.open_,
        nt.high,
        nt.low,
        nt.close,
        nt.volume,
        nt.close.on("BTC"),
        nt.oi,
        nt.funding.on("ETH"),
        nt.force_cancels,
        nt.force_cancels.on("BTC"),
        stream("custom_alpha"),
        stream("custom_alpha", "SOL"),
    )
    for leaf in leaves:
        assert not hasattr(leaf, "__dict__"), f"{type(leaf).__name__} unexpectedly has __dict__"


def test_strategy_preserves_sweep_domains_despite_unresolved_return_annotation() -> None:
    def with_unresolved_return(fast: int, mode: str = "a") -> Strategy:
        return Strategy(f"s_{mode}").long(enter=close.sma(fast) > close).size(pct_equity=0.5)

    with_unresolved_return.__annotations__ = {
        "fast": "Annotated[int, Range(5, 15, 5)]",
        "mode": "Annotated[str, Choice('a', 'b')]",
        "return": "NonExistentReturnType",
    }
    tmpl = strategy(with_unresolved_return)
    assert len(tmpl.params) == 2
    assert tmpl.params[0].values() == (5, 10, 15) and tmpl.params[1].values() == ("a", "b")
    assert len(tmpl.expand_grid()) == 6


def test_strategy_raises_on_unresolvable_sweep_annotation() -> None:
    def bad_sweep_domain(fast: int) -> Strategy:
        return Strategy().long(enter=close.sma(fast) > close).size(pct_equity=0.5)

    bad_sweep_domain.__annotations__ = {
        "fast": "Annotated[int, NonExistentRange(1, 5)]",
        "return": "Strategy",
    }
    with pytest.raises(InvalidExprError, match="Failed to resolve sweep annotation"):
        strategy(bad_sweep_domain)


def test_strategy_allows_benign_unresolved_scalar_annotation_with_default() -> None:
    def mixed_hints(fast: int, label: str = "ok") -> Strategy:
        return Strategy(str(label)).long(enter=close.sma(fast) > close).size(pct_equity=0.5)

    mixed_hints.__annotations__ = {
        "fast": "Annotated[int, Range(10, 20, 10)]",
        "label": "UnknownLabelType",
        "return": "Strategy",
    }
    tmpl = strategy(mixed_hints)
    assert tmpl.params[0].values() == (10, 20) and tmpl.params[1].values() == ("ok",)


def test_expr_subclass_without_slots_or_eq_false_preserves_dsl_equality() -> None:
    @dataclass(frozen=True)
    class CustomNoSlotsExpr(Expr[float]):
        val: float

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

    a, b, c = CustomNoSlotsExpr(1.5), CustomNoSlotsExpr(1.5), CustomNoSlotsExpr(2.0)
    eq_node, ne_node = (a == b), (a != c)
    assert isinstance(eq_node, BinaryExpr) and eq_node.op is BinaryOp.EQ
    assert isinstance(ne_node, BinaryExpr) and ne_node.op is BinaryOp.NE
    assert a.structural_eq(b) and not a.structural_eq(c)
    assert hash(a) == hash(b)
    with pytest.raises(TypeError):
        bool(eq_node)


def test_ret_exprs_initialize_expr_cache_slots_and_preserve_compat() -> None:
    r_simple = RetExpr(close, 5)
    r_log_kw = RetExpr(close, 5, log=True)
    r_is_log_kw = RetExpr(close, 5, is_log=True)
    r_method = close.ret(5, log=True)
    rv = RetVolExpr(close, 10, log=True)

    for node in (r_simple, r_log_kw, r_is_log_kw, r_method, rv):
        assert node._cached_hash is None and node._cached_meta is None
        assert not hasattr(node, "__dict__")

    assert not r_simple.is_log and r_log_kw.is_log and r_is_log_kw.is_log
    assert r_log_kw.structural_eq(r_is_log_kw) and r_log_kw.structural_eq(r_method)
    bound = r_log_kw.on("BTC")
    assert bound.referenced_symbols() == frozenset({"BTC"}) and bound.is_log


def test_streaming_rolling_stats_op_specific_allocation_and_bbands_parity() -> None:
    st_min = StreamingRollingStats(RollingOp.MIN, 5)
    assert (
        st_min._ring is None
        and st_min._scratch is None
        and st_min._zscore is None
        and st_min._dq_idx is not None
    )

    st_std = StreamingRollingStats(RollingOp.STD, 5, ddof=1)
    assert st_std._zscore is not None and st_std._ring is None and st_std._dq_idx is None

    bb_kind, _, _, bb_factory = _make_multi_output_spec(
        BBandsNode(source=close, period=5, k=2.0, ddof=1, ma="sma")
    )
    bb = bb_factory()
    for x in (100.0, 102.0, 101.0, 105.0, 104.0, 108.0, 107.0):
        sd = st_std.update(x)
        bb.update_raw(x)
        if math.isfinite(sd):
            assert bb.initialized
            upper, mid, lower, width = _extract_multi_output_values(bb_kind, bb)
            assert math.isclose(upper - mid, 2.0 * sd, rel_tol=1e-12)
            assert math.isclose(mid - lower, 2.0 * sd, rel_tol=1e-12)
            assert math.isclose(width, (upper - lower) / mid, rel_tol=1e-12)


def test_all_dsl_enums_are_strenum() -> None:
    enums = (
        ExprDType,
        BinaryOp,
        UnaryOp,
        HoldConflict,
        RollingOp,
        StreamingStatOp,
        cs.CsOp,
        DurationKind,
        PriceRuleKind,
        OrderKind,
        StopAnchor,
        StopRef,
        StopCooldown,
        SizeKind,
        ReenterMode,
        OppositePolicy,
        DriftMode,
        StrategyMode,
    )
    assert len(enums) == 18
    for enum_cls in enums:
        assert issubclass(enum_cls, StrEnum)
        first = next(iter(enum_cls))
        assert isinstance(first, str) and first == first.value


def test_cs_1d_and_2d_parity_after_refactor() -> None:
    rng = np.random.default_rng(7)
    vals = rng.normal(size=(12, 8))
    vals[0, :] = np.nan
    vals[1, [2, 5]] = np.nan
    vals[2, :4] = 1.0
    vals[3, :] = 3.0
    mask = np.ones((12, 8), dtype=np.bool_)
    mask[:, 7] = False

    nodes: tuple[cs.CsExpr[Any], ...] = (
        close.cs.rank(pct=True),
        close.cs.rank(pct=False),
        close.cs.zscore(),
        close.cs.demean(),
        close.cs.winsorize(0.15),
        close.cs.top(3),
        close.cs.bottom(2),
        close.cs.scale(gross=1.0, max_abs=0.25),
    )
    for node in nodes:
        out_2d = cs.eval_cs_op_2d(node, vals, mask)
        for row in range(vals.shape[0]):
            out_1d = cs.eval_cs_op(node, vals[row], mask[row])
            np.testing.assert_allclose(out_2d[row], out_1d, equal_nan=True, rtol=1e-12, atol=1e-12)


def test_session_clock_scalar_vs_vectorized_parity_across_dst() -> None:
    clk = in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=("20:00-20:30",),
        sunday_start="18:00",
        skip_half_hour=True,
    )
    base_ts = int(datetime(2025, 3, 8, 22, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    bar_tf_ns = 15 * 60 * 1_000_000_000
    ts_arr = np.array([base_ts + i * bar_tf_ns for i in range(96)], dtype=np.int64)
    vec = clk.evaluate_ts_ns_array(ts_arr, bar_tf_ns=bar_tf_ns)
    scalar = np.array([clk.evaluate_ts_ns(int(t), tf_ns=bar_tf_ns) for t in ts_arr], dtype=np.bool_)
    np.testing.assert_array_equal(vec, scalar)


def test_package_contracts_version_and_strategy_shadowing_preserved() -> None:
    assert isinstance(nt.__version__, str) and len(nt.__version__) > 0
    assert callable(nt.strategy) and nt.strategy is strategy
    strategy_pkg = importlib.import_module("naughty.strategy")
    assert strategy_pkg.Strategy is Strategy
    assert len(nt.__all__) == 137
    assert len(expr.__all__) == 64
    assert len(ta.__all__) == 83
    assert len(cs.__all__) == 5
    assert len(streams.__all__) == 27
    assert len(strategy_pkg.__all__) == 43


def test_universe_where_slot_precedes_cs_weights_slot() -> None:
    strat = (
        Strategy("u_order")
        .universe(where=(close > 10.0))
        .weights(close.ret(5).cs.zscore().cs.scale(gross=1.0))
    )
    plan = strat.inspect(timeframe="1h")
    assert plan.universe_where_slot is not None and plan.weights_slot is not None
    assert plan.universe_where_slot < plan.weights_slot


def test_cs_scale_waterfill_prefix_sum_precision_and_large_universe() -> None:
    # Extreme dynamic range where subtracting pinned weights from total l1 would lose precision
    vals = np.array([1e12, -1e12, 1e-6, -2e-6, 3e-6], dtype=np.float64)
    out = cs.eval_cs_op(close.cs.scale(gross=1.0, max_abs=0.25), vals)
    assert out == pytest.approx([0.25, -0.25, 0.5 / 6.0, -1.0 / 6.0, 0.25])
    assert float(np.sum(np.abs(out))) == pytest.approx(1.0)

    # Larger universe (many pinned iterations) stays exact and sums to gross
    rng = np.random.default_rng(42)
    big = rng.lognormal(mean=0.0, sigma=2.5, size=500) * rng.choice([-1.0, 1.0], size=500)
    out_big = cs.eval_cs_op(close.cs.scale(gross=2.0, max_abs=0.01), big)
    assert float(np.max(np.abs(out_big))) <= 0.01 + 1e-12
    assert float(np.sum(np.abs(out_big))) == pytest.approx(2.0, rel=1e-9)


def test_require_bool_expr_export_and_validation() -> None:
    cond = close > 0.0
    assert expr.require_bool_expr(cond, "test") is cond
    for bad in (close, True, 1, "x"):
        with pytest.raises(InvalidExprError, match="Expr\\[bool\\]"):
            expr.require_bool_expr(bad, "test")
