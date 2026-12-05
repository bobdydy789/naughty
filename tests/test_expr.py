"""Unit tests for naughty.expr AST typing, scoping, causality, and CSE invariants."""

from __future__ import annotations

import operator
from dataclasses import FrozenInstanceError, dataclass
from typing import Any, Self, cast

import pytest

import naughty.expr as expr_mod
from naughty.expr import (
    ARITHMETIC_BINARY_OPS,
    COMPARISON_BINARY_OPS,
    LOGICAL_BINARY_OPS,
    BarField,
    BinaryExpr,
    BinaryOp,
    ClipExpr,
    CompilationError,
    CrossExpr,
    Expr,
    ExprDType,
    ExprKey,
    HoldConflict,
    HoldExpr,
    InvalidExprError,
    LagExpr,
    LiteralExpr,
    NaughtyError,
    ScopedExprKey,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
    WhenBuilder,
    WhenExpr,
    all_of,
    any_of,
    as_expr,
    bps,
    close,
    high,
    hold,
    low,
    not_,
    open_,
    parse_timeframe_ns,
    parse_timeframe_spec,
    register_cs_factory,
    register_ta_method,
    register_ta_methods,
    volume,
    when,
)


def test_exception_hierarchy() -> None:
    assert issubclass(InvalidExprError, NaughtyError)
    assert issubclass(CompilationError, NaughtyError)
    assert issubclass(NaughtyError, Exception)


def test_enums_and_operator_sets() -> None:
    assert ExprDType.FLOAT.value == "float"
    assert ExprDType.BOOL.value == "bool"
    assert HoldConflict.EXIT.value == "exit"
    assert HoldConflict.ENTER.value == "enter"
    assert len(ARITHMETIC_BINARY_OPS) == 5
    assert len(COMPARISON_BINARY_OPS) == 6
    assert len(LOGICAL_BINARY_OPS) == 2
    assert len(UnaryOp) == 5


def test_ast_nodes_are_frozen_and_slotted() -> None:
    expr = close + 1.0
    assert not hasattr(expr, "__dict__")
    assert not hasattr(close, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast("Any", close).symbol = "BTCUSDT"
    with pytest.raises((AttributeError, TypeError)):
        cast("Any", expr).extra_attr = 42


def test_dunder_bool_raises_type_error_on_float_and_bool_expr() -> None:
    cond = close > 100.0
    msg = "Expr cannot be evaluated as a Python bool"
    with pytest.raises(TypeError, match=msg):
        bool(close)
    with pytest.raises(TypeError, match=msg):
        bool(cond)
    with pytest.raises(TypeError, match=msg):
        if cond:
            pass
    with pytest.raises(TypeError, match=msg):
        _ = cond and (open_ > 50.0)
    with pytest.raises(TypeError, match=msg):
        _ = cond or (open_ > 50.0)
    with pytest.raises(TypeError, match=msg):
        _ = not cond


def test_when_builder_dunder_bool_raises_type_error() -> None:
    builder = when(close > 100.0, 1.0)
    with pytest.raises(TypeError, match="WhenBuilder cannot be evaluated as a Python bool"):
        bool(builder)


def test_as_expr_coerces_bool_before_int_and_float() -> None:
    b_true = as_expr(True)
    b_false = as_expr(False)
    f_int = as_expr(1)
    f_flt = as_expr(2.5)

    assert b_true.dtype is ExprDType.BOOL
    assert b_true.value is True
    assert b_false.dtype is ExprDType.BOOL
    assert b_false.value is False
    assert f_int.dtype is ExprDType.FLOAT
    assert isinstance(f_int.value, float) and f_int.value == 1.0
    assert f_flt.dtype is ExprDType.FLOAT
    assert as_expr(close) is close


def test_literal_expr_rejects_mismatched_scalar_types() -> None:
    with pytest.raises(InvalidExprError):
        LiteralExpr(True, ExprDType.FLOAT)
    with pytest.raises(InvalidExprError):
        LiteralExpr(1, ExprDType.BOOL)
    with pytest.raises(InvalidExprError):
        as_expr(cast("Any", "invalid"))


def test_float_binary_and_reflected_arithmetic() -> None:
    expr = ((1.0 + close) - (2 * open_)) / (high**2) + (10.0 / low) + (2.0**volume)
    assert expr.dtype is ExprDType.FLOAT
    assert len(expr.children()) == 2

    sub_ref = 100 - close
    assert isinstance(sub_ref, BinaryExpr) and sub_ref.op is BinaryOp.SUB
    assert sub_ref.left.structural_eq(as_expr(100.0))


def test_float_unary_math_methods_and_dunders() -> None:
    neg = -close
    pos = +close
    ab = abs(close)
    ab2 = close.abs()
    lg = close.log()

    assert isinstance(neg, UnaryExpr) and neg.op is UnaryOp.NEG and neg.dtype is ExprDType.FLOAT
    assert pos is close
    assert isinstance(ab, UnaryExpr) and ab.op is UnaryOp.ABS
    assert ab.structural_eq(ab2)
    assert isinstance(lg, UnaryExpr) and lg.op is UnaryOp.LOG and lg.dtype is ExprDType.FLOAT


def test_bool_vs_int_literal_trap_rejected_in_arithmetic() -> None:
    one = as_expr(1)
    with pytest.raises(InvalidExprError):
        _ = one + cast("Any", True)
    with pytest.raises(InvalidExprError):
        _ = cast("Any", True) + one
    with pytest.raises(InvalidExprError):
        _ = close + cast("Any", True)
    with pytest.raises(InvalidExprError):
        _ = cast("Any", False) * close


def test_bool_expr_rejected_in_arithmetic_and_unary_math() -> None:
    cond = cast("Any", close > open_)
    for fn in [
        lambda: 0.5 * cond,
        lambda: cond * 0.5,
        lambda: cond + 1.0,
        lambda: cond - cond,
        lambda: cond / 2.0,
        lambda: cond**2,
        lambda: -cond,
        lambda: +cond,
        lambda: abs(cond),
        lambda: cond.abs(),
        lambda: cond.log(),
    ]:
        with pytest.raises(InvalidExprError):
            fn()


def test_ordered_comparisons_produce_bool_and_reject_bool_operands() -> None:
    lt = close < 100
    le = close <= open_
    gt = close > 0.0
    ge = operator.le(50.0, close)  # reflected into close >= 50.0

    for node, expected_op in [
        (lt, BinaryOp.LT),
        (le, BinaryOp.LE),
        (gt, BinaryOp.GT),
        (ge, BinaryOp.GE),
    ]:
        assert isinstance(node, BinaryExpr)
        assert node.op is expected_op
        assert node.dtype is ExprDType.BOOL

    for bad in [
        lambda: close > cast("Any", True),
        lambda: cast("Any", True) < close,
        lambda: cast("Any", close > 0) < cast("Any", open_ > 0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_equality_comparisons_and_dtype_mismatch_rejection() -> None:
    eq_f = close == open_
    ne_f = close != 0
    eq_b = (close > 0) == True  # noqa: E712
    ne_b = (close > 0) != (open_ > 0)

    for node, expected_op in [
        (eq_f, BinaryOp.EQ),
        (ne_f, BinaryOp.NE),
        (eq_b, BinaryOp.EQ),
        (ne_b, BinaryOp.NE),
    ]:
        assert isinstance(node, BinaryExpr)
        assert node.op is expected_op
        assert node.dtype is ExprDType.BOOL

    assert (close == None) is False  # noqa: E711
    assert (close != None) is True  # noqa: E711

    for bad in [
        lambda: operator.eq(close, True),
        lambda: operator.eq(True, close),
        lambda: (close > 0) == 1,
        lambda: operator.ne(1, close > 0),
        lambda: close == (close > 0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_logical_dunders_and_combinators() -> None:
    c1 = close > 100.0
    c2 = open_ < 99.0
    c3 = volume > 1_000.0

    conj = all_of(c1, c2, c3)
    disj = any_of(c1, False, c2)
    neg = not_(c1)
    dunder_logic = (~c1 & c2) | (True & c3) | (False | c1)

    assert conj.dtype is ExprDType.BOOL
    assert disj.dtype is ExprDType.BOOL
    assert isinstance(neg, UnaryExpr) and neg.op is UnaryOp.NOT
    assert dunder_logic.dtype is ExprDType.BOOL
    assert all_of(c1) is c1
    assert any_of(c1) is c1


def test_logical_operators_reject_float_and_int_operands() -> None:
    c1 = close > 100.0
    for bad in [
        lambda: all_of(),
        lambda: any_of(),
        lambda: all_of(c1, cast("Any", close)),
        lambda: all_of(cast("Any", 1)),
        lambda: any_of(cast("Any", 0)),
        lambda: not_(cast("Any", close)),
        lambda: not_(cast("Any", 1)),
        lambda: c1 & cast("Any", 1),
        lambda: cast("Any", 1) | c1,
        lambda: cast("Any", close) & cast("Any", open_),
        lambda: ~cast("Any", close),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_as_float_explicit_boolean_cast() -> None:
    cond = close > open_
    casted = cond.as_float()
    assert isinstance(casted, UnaryExpr)
    assert casted.op is UnaryOp.AS_FLOAT
    assert casted.dtype is ExprDType.FLOAT
    assert (0.5 * casted).dtype is ExprDType.FLOAT
    assert close.as_float() is close


def test_clip_expr_bounds_and_validation() -> None:
    c_both = close.clip(-1, 2)
    c_lo = close.clip(lower=0.0)
    c_hi = close.clip(upper=10.0)

    assert isinstance(c_both, ClipExpr)
    assert isinstance(c_lo, ClipExpr)
    assert isinstance(c_hi, ClipExpr)
    assert c_both.lower == -1.0 and c_both.upper == 2.0
    assert c_lo.lower == 0.0 and c_lo.upper is None
    assert c_hi.lower is None and c_hi.upper == 10.0

    for bad in [
        lambda: close.clip(),
        lambda: close.clip(5.0, 2.0),
        lambda: close.clip(cast("Any", True), 2.0),
        lambda: close.clip(0.0, cast("Any", False)),
        lambda: close.clip(float("nan"), 1.0),
        lambda: (close > 0).clip(0.0, 1.0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_lag_positive_integer_causality_and_intrinsic_warmup() -> None:
    lag_f = close.lag(3)
    lag_b = (close > 0).lag(1)

    assert isinstance(lag_f, LagExpr)
    assert lag_f.dtype is ExprDType.FLOAT
    assert lag_f.intrinsic_warmup() == 3
    assert lag_b.dtype is ExprDType.BOOL
    assert lag_b.intrinsic_warmup() == 1

    for bad_steps in (0, -1, -100, True, False, 1.5):
        with pytest.raises(InvalidExprError):
            close.lag(cast("Any", bad_steps))


def test_crosses_above_and_below_semantics() -> None:
    up = close.crosses_above(open_)
    dn = close.crosses_below(100)

    assert isinstance(up, CrossExpr) and up.direction == "above"
    assert up.dtype is ExprDType.BOOL and up.intrinsic_warmup() == 1
    assert isinstance(dn, CrossExpr) and dn.direction == "below"
    assert dn.dtype is ExprDType.BOOL and dn.intrinsic_warmup() == 1

    for bad in [
        lambda: (close > 0).crosses_above(0.0),
        lambda: close.crosses_above(cast("Any", True)),
        lambda: close.crosses_below(cast("Any", close > 0)),
        lambda: CrossExpr(close, open_, cast("Any", "flat")),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_hold_expr_and_conflict_modes() -> None:
    h_default = hold(enter=close > 105.0, exit=close < 95.0)
    h_enter = hold(enter=close > 105.0, exit=False, on_conflict="enter")
    h_enum = hold(enter=True, exit=close < 95.0, on_conflict=HoldConflict.EXIT)

    assert isinstance(h_default, HoldExpr)
    assert h_default.dtype is ExprDType.BOOL
    assert h_default.on_conflict is HoldConflict.EXIT
    assert h_enter.on_conflict is HoldConflict.ENTER
    assert h_enum.on_conflict is HoldConflict.EXIT
    assert len(h_default.children()) == 2

    for bad in [
        lambda: hold(enter=cast("Any", close), exit=close < 95.0),
        lambda: hold(enter=close > 105.0, exit=cast("Any", 1)),
        lambda: hold(enter=close > 105.0, exit=close < 95.0, on_conflict=cast("Any", "ignore")),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_when_builder_is_immutable_and_not_an_expr_until_otherwise() -> None:
    b1 = when(close > 10.0, 1.0)
    assert isinstance(b1, WhenBuilder)
    assert not isinstance(b1, Expr)

    b2 = b1.when(close < -10.0, -1)
    assert len(b1.branches) == 1
    assert len(b2.branches) == 2

    side = b2.otherwise(0.0)
    assert isinstance(side, WhenExpr)
    assert side.dtype is ExprDType.FLOAT
    assert len(side.children()) == 5

    flag = when(close > open_, True).otherwise(False)
    assert flag.dtype is ExprDType.BOOL


def test_when_rejects_mismatched_branch_or_otherwise_dtypes() -> None:
    for bad in [
        lambda: when(cast("Any", close), 1.0),
        lambda: when(cast("Any", 1), 1.0),
        lambda: when(close > 0, 1.0).when(close < 0, cast("Any", True)),
        lambda: when(close > 0, 1.0).otherwise(cast("Any", False)),
        lambda: when(close > 0, True).otherwise(cast("Any", 0.0)),
        lambda: WhenExpr((), as_expr(0.0)),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_parse_timeframe_ns_valid_and_invalid_formats() -> None:
    assert parse_timeframe_spec("15m") == (15, "m")
    assert parse_timeframe_ns("1s") == 1_000_000_000
    assert parse_timeframe_ns("1m") == 60_000_000_000
    assert parse_timeframe_ns("5m") == 300_000_000_000
    assert parse_timeframe_ns("30m") == 1_800_000_000_000
    assert parse_timeframe_ns("1h") == 3_600_000_000_000
    assert parse_timeframe_ns("4h") == 14_400_000_000_000
    assert parse_timeframe_ns("1d") == 86_400_000_000_000
    assert parse_timeframe_ns("1w") == 604_800_000_000_000

    for invalid_tf in ("", "0m", "-5m", "3b", "4H", "1m ", " 1m", "abc"):
        with pytest.raises(InvalidExprError):
            parse_timeframe_ns(invalid_tf)


def test_nested_tf_rejected_directly_and_transitively() -> None:
    tf_expr = (close > 100.0).tf("4h")
    assert isinstance(tf_expr, TimeframeExpr)
    assert tf_expr.dtype is ExprDType.BOOL
    assert tf_expr.has_tf_node() is True
    assert (tf_expr & (open_ > 0)).has_tf_node() is True
    assert close.has_tf_node() is False

    with pytest.raises(InvalidExprError, match=r"Nested \.tf"):
        close.tf("1h").tf("4h")
    with pytest.raises(InvalidExprError, match=r"Nested \.tf"):
        (close.tf("1h") + open_).tf("4h")
    with pytest.raises(InvalidExprError, match=r"Nested \.tf"):
        when(close.tf("1h") > 0, 1.0).otherwise(0.0).tf("4h")


def test_bar_field_getitem_shorthand_and_compound_getitem_type_error() -> None:
    for bf, expected_name in [
        (open_, "open"),
        (high, "high"),
        (low, "low"),
        (close, "close"),
        (volume, "volume"),
    ]:
        assert bf.field == expected_name
        assert bf.has_unbound_leaves() is True
        assert bf.referenced_symbols() == frozenset()

    btc_close = close["BTCUSDT"]
    assert isinstance(btc_close, BarField)
    assert btc_close.symbol == "BTCUSDT"
    assert btc_close.structural_eq(close.on("BTCUSDT"))
    assert btc_close.has_unbound_leaves() is False
    assert btc_close.referenced_symbols() == frozenset({"BTCUSDT"})

    for bad_sym in ("", "   ", " BTCUSDT", "BTCUSDT "):
        with pytest.raises(InvalidExprError):
            _ = close[bad_sym]

    with pytest.raises(InvalidExprError):
        _ = close["BTCUSDT"]["ETHUSDT"]
    with pytest.raises(InvalidExprError):
        _ = close.on("BTCUSDT").on("BTCUSDT")
    with pytest.raises(InvalidExprError):
        _ = BarField(cast("Any", "vwap"))

    compound = cast("Any", close + open_)
    with pytest.raises(TypeError):
        _ = compound["BTCUSDT"]


def test_partial_vs_full_on_rebind_preserves_bound_subtrees() -> None:
    ratio = close / close["BTCUSDT"]
    assert ratio.has_unbound_leaves() is True
    assert ratio.referenced_symbols() == frozenset({"BTCUSDT"})

    bound_ratio = ratio.on("ETHUSDT")
    assert bound_ratio.has_unbound_leaves() is False
    assert bound_ratio.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    assert isinstance(bound_ratio, BinaryExpr)
    assert bound_ratio.left.structural_eq(close["ETHUSDT"])
    assert bound_ratio.right.structural_eq(close["BTCUSDT"])

    with pytest.raises(InvalidExprError):
        bound_ratio.on("SOLUSDT")

    complex_unbound = when(
        hold(
            enter=close.lag(2).crosses_above(high["BTCUSDT"]),
            exit=(low.log().clip(-5.0, 5.0) < 0.0).tf("4h"),
        ),
        close - open_["BTCUSDT"],
    ).otherwise(0.0)
    complex_bound = complex_unbound.on("ETHUSDT")
    assert complex_bound.has_unbound_leaves() is False
    assert complex_bound.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    with pytest.raises(InvalidExprError):
        complex_bound.on("ADAUSDT")


def test_bps_ratio_helper() -> None:
    assert bps(4) == pytest.approx(0.0004)
    assert bps(25.5) == pytest.approx(0.00255)
    assert bps(0) == 0.0
    with pytest.raises(InvalidExprError):
        bps(cast("Any", True))
    with pytest.raises(InvalidExprError):
        bps(cast("Any", "4"))


def test_ta_and_cs_forwarding_float_guards_and_subclass_hooks() -> None:
    cond = close > 0.0
    for bad in [
        lambda: cond.sma(20),
        lambda: cond.ema(20),
        lambda: cond.rsi(14),
        lambda: cond.ret(1),
        lambda: cond.ret_vol(20),
        lambda: cond.std(20),
        lambda: cond.zscore(20),
        lambda: cond.min(10),
        lambda: cond.max(10),
        lambda: cond.rolling_beta(close, 20),
        lambda: close.rolling_beta(cast("Any", cond), 20),
        lambda: cond.cs,
    ]:
        with pytest.raises(InvalidExprError):
            bad()

    @dataclass(frozen=True, slots=True)
    class DummySmaExpr(Expr[float]):
        source: Expr[float]
        period: int

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

        def intrinsic_warmup(self) -> int:
            return self.period - 1

        def children(self) -> tuple[Expr[Any], ...]:
            return (self.source,)

        def rebind_symbol(self, symbol: str) -> Self:
            if not self.has_unbound_leaves():
                return self
            return type(self)(self.source.rebind_symbol(symbol), self.period)

    @dataclass(frozen=True, slots=True)
    class DummyCsRankExpr(Expr[float]):
        source: Expr[float]

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

        def is_cs_node(self) -> bool:
            return True

        def children(self) -> tuple[Expr[Any], ...]:
            return (self.source,)

        def rebind_symbol(self, symbol: str) -> Self:
            if not self.has_unbound_leaves():
                return self
            return type(self)(self.source.rebind_symbol(symbol))

    class DummyCsNamespace:
        def __init__(self, expr: Expr[float]) -> None:
            self._expr = expr

        def rank(self) -> Expr[float]:
            return DummyCsRankExpr(self._expr)

    prev_ta = expr_mod._TA_DISPATCH.copy()
    prev_cs = expr_mod._CS_FACTORY
    register_ta_method("sma", DummySmaExpr)
    register_ta_methods({"ema": DummySmaExpr})
    register_cs_factory(DummyCsNamespace)
    try:
        s1 = close.sma(20)
        s2 = close.sma(20)
        assert isinstance(s1, DummySmaExpr)
        assert s1.intrinsic_warmup() == 19
        eq_expr = s1 == s2
        assert isinstance(eq_expr, BinaryExpr) and eq_expr.op is BinaryOp.EQ
        assert s1.structural_eq(s2)
        assert len({s1.cse_key(), s2.cse_key()}) == 1

        ranked = s1.cs.rank()
        assert ranked.is_cs_node() is True
        assert (ranked * 2.0).has_cs_node() is True
        assert s1.has_cs_node() is False
    finally:
        expr_mod._TA_DISPATCH.clear()
        expr_mod._TA_DISPATCH.update(prev_ta)
        register_cs_factory(prev_cs)


def test_structural_equality_hashing_and_scoped_cse_deduplication() -> None:
    e1 = when((close.lag(2) + 1) > 0, close / open_).otherwise(0)
    e2 = when((close.lag(2) + 1.0) > 0.0, close / open_).otherwise(0.0)
    e3 = when((close.lag(3) + 1.0) > 0.0, close / open_).otherwise(0.0)

    assert e1 is not e2
    assert e1.structural_eq(e2)
    assert not e1.structural_eq(e3)
    assert hash(e1) == hash(e2)

    cse_table: dict[ExprKey, int] = {e1.cse_key(): 0}
    assert e2.cse_key() in cse_table
    assert e3.cse_key() not in cse_table
    assert e1.cse_key() != "not_a_key"

    k_uni = ScopedExprKey.of(e1, symbol_scope=None, tf_scope=None)
    k_uni_dup = ScopedExprKey.of(e2, symbol_scope=None, tf_scope=None)
    k_btc = ScopedExprKey.of(e1, symbol_scope="BTCUSDT", tf_scope=None)
    k_4h = ScopedExprKey.of(e1, symbol_scope=None, tf_scope="4h")
    assert len({k_uni, k_uni_dup, k_btc, k_4h}) == 3

    lit_float_one = as_expr(1.0)
    lit_bool_true = as_expr(True)
    assert not lit_float_one.structural_eq(lit_bool_true)
    assert len({lit_float_one.cse_key(), lit_bool_true.cse_key()}) == 2

    nan1 = as_expr(float("nan"))
    nan2 = as_expr(float("nan"))
    assert nan1.structural_eq(nan2)
    assert hash(nan1) == hash(nan2)
    assert len({nan1.cse_key(), nan2.cse_key()}) == 1
