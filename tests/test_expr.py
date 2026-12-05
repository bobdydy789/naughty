"""Unit tests for naughty.expr AST typing, scoping, sessions, causality, and CSE invariants."""

from __future__ import annotations

import math
import operator
from dataclasses import FrozenInstanceError, dataclass
from datetime import UTC, datetime
from typing import Any, Self, cast
from zoneinfo import ZoneInfo

import pytest

import naughty.expr as expr_mod
from naughty.expr import (
    BarField,
    BinaryExpr,
    BinaryOp,
    ClipExpr,
    CrossExpr,
    Expr,
    ExprDType,
    ExprKey,
    HoldConflict,
    HoldExpr,
    InvalidExprError,
    LagExpr,
    LiteralExpr,
    ScopedExprKey,
    SessionClockExpr,
    StreamField,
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
    in_session,
    low,
    not_,
    open_,
    parse_clock_time_sec,
    parse_timeframe_ns,
    parse_timeframe_spec,
    register_cs_factory,
    register_ta_method,
    register_ta_methods,
    resolve_zoneinfo,
    stream,
    volume,
    when,
)


def test_dunder_bool_raises_type_error_on_expr_and_when_builder() -> None:
    cond = close > 100.0
    msg = "Expr cannot be evaluated as a Python bool"
    for bad in [
        lambda: bool(close),
        lambda: bool(cond),
        lambda: cond and (open_ > 50.0),
        lambda: cond or (open_ > 50.0),
        lambda: not cond,
    ]:
        with pytest.raises(TypeError, match=msg):
            bad()

    builder = when(cond, 1.0)
    with pytest.raises(TypeError, match="WhenBuilder cannot be evaluated as a Python bool"):
        bool(builder)


def test_as_expr_and_literal_normalization_and_type_guards() -> None:
    b_true = as_expr(True)
    b_false = as_expr(False)
    f_int = as_expr(1)
    f_flt = as_expr(2.5)
    f_neg_zero = as_expr(-0.0)

    assert b_true.dtype is ExprDType.BOOL and b_true.value is True
    assert b_false.dtype is ExprDType.BOOL and b_false.value is False
    assert f_int.dtype is ExprDType.FLOAT
    assert isinstance(f_int.value, float) and f_int.value == 1.0
    assert f_flt.dtype is ExprDType.FLOAT
    assert as_expr(close) is close

    # -0.0 normalizes to +0.0 so CSE deduplicates signed zeros identically
    assert isinstance(f_neg_zero.value, float)
    assert math.copysign(1.0, f_neg_zero.value) > 0.0
    assert f_neg_zero.structural_eq(as_expr(0.0))
    assert hash(f_neg_zero) == hash(as_expr(0.0))

    for bad in [
        lambda: LiteralExpr(True, ExprDType.FLOAT),
        lambda: LiteralExpr(1, ExprDType.BOOL),
        lambda: LiteralExpr(1.0, cast("Any", "float")),
        lambda: as_expr(cast("Any", "invalid")),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_float_arithmetic_and_unary_math_including_reflected_ops() -> None:
    expr = ((1.0 + close) - (2 * open_)) / (high**2) + (10.0 / low) + (2.0**volume)
    assert expr.dtype is ExprDType.FLOAT
    assert len(expr.children()) == 2

    sub_ref = 100 - close
    assert isinstance(sub_ref, BinaryExpr) and sub_ref.op is BinaryOp.SUB
    assert sub_ref.left.structural_eq(as_expr(100.0))
    assert sub_ref.right.structural_eq(close)

    div_ref = 10.0 / low
    assert isinstance(div_ref, BinaryExpr) and div_ref.op is BinaryOp.DIV
    assert div_ref.left.structural_eq(as_expr(10.0))

    pow_ref = 2.0**volume
    assert isinstance(pow_ref, BinaryExpr) and pow_ref.op is BinaryOp.POW
    assert pow_ref.left.structural_eq(as_expr(2.0))

    neg = -close
    pos = +close
    ab = abs(close)
    lg = close.log()
    assert isinstance(neg, UnaryExpr) and neg.op is UnaryOp.NEG and neg.dtype is ExprDType.FLOAT
    assert pos is close
    assert isinstance(ab, UnaryExpr) and ab.op is UnaryOp.ABS and ab.structural_eq(close.abs())
    assert isinstance(lg, UnaryExpr) and lg.op is UnaryOp.LOG and lg.dtype is ExprDType.FLOAT


def test_bool_literals_and_exprs_rejected_in_arithmetic_and_unary_math() -> None:
    one = as_expr(1)
    cond = cast("Any", close > open_)
    for bad in [
        lambda: one + cast("Any", True),
        lambda: cast("Any", True) + one,
        lambda: close - cast("Any", True),
        lambda: cast("Any", False) * close,
        lambda: close / cast("Any", True),
        lambda: close ** cast("Any", False),
        lambda: 0.5 * cond,
        lambda: cond * 0.5,
        lambda: cond + 1.0,
        lambda: 1.0 - cond,
        lambda: cond - cond,
        lambda: cond / 2.0,
        lambda: 2.0 / cond,
        lambda: cond**2,
        lambda: 2.0**cond,
        lambda: -cond,
        lambda: +cond,
        lambda: abs(cond),
        lambda: cond.abs(),
        lambda: cond.log(),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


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


def test_equality_comparisons_fallback_and_dtype_mismatch_rejection() -> None:
    eq_f = close == open_
    ne_f = close != 0
    eq_f_ref = operator.eq(1, close)
    eq_b = (close > 0) == True  # noqa: E712
    eq_b_ref = operator.eq(True, close > 0)
    ne_b = (close > 0) != (open_ > 0)

    for node, expected_op in [
        (eq_f, BinaryOp.EQ),
        (ne_f, BinaryOp.NE),
        (eq_f_ref, BinaryOp.EQ),
        (eq_b, BinaryOp.EQ),
        (eq_b_ref, BinaryOp.EQ),
        (ne_b, BinaryOp.NE),
    ]:
        assert isinstance(node, BinaryExpr)
        assert node.op is expected_op
        assert node.dtype is ExprDType.BOOL

    # Non-Expr / non-scalar comparisons return NotImplemented -> Python identity fallback
    assert (close == None) is False  # noqa: E711
    assert (close != None) is True  # noqa: E711
    assert (close == "close") is False
    assert (close != "close") is True

    for bad in [
        lambda: operator.eq(close, True),
        lambda: operator.eq(True, close),
        lambda: (close > 0) == 1,
        lambda: operator.ne(1, close > 0),
        lambda: close == (close > 0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_logical_dunders_combinators_and_type_guards() -> None:
    c1 = close > 100.0
    c2 = open_ < 99.0
    c3 = volume > 1_000.0

    conj = all_of(c1, c2, c3)
    disj = any_of(c1, False, c2)
    neg = not_(c1)
    dunder_logic = (~c1 & c2) | (True & c3) | (False | c1)

    assert conj.dtype is ExprDType.BOOL
    assert isinstance(conj, BinaryExpr) and conj.op is BinaryOp.AND
    assert conj.left.structural_eq(c1 & c2) and conj.right.structural_eq(c3)
    assert disj.dtype is ExprDType.BOOL
    assert isinstance(neg, UnaryExpr) and neg.op is UnaryOp.NOT
    assert dunder_logic.dtype is ExprDType.BOOL
    assert all_of(c1) is c1
    assert any_of(c1) is c1
    assert all_of(True).structural_eq(as_expr(True))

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


def test_clip_expr_bounds_normalization_and_validation() -> None:
    c_both = close.clip(-1, 2)
    c_lo = close.clip(lower=0.0)
    c_hi = close.clip(upper=10.0)
    c_eq = close.clip(1.5, 1.5)
    c_neg_zero = close.clip(-0.0, -0.0)

    assert isinstance(c_both, ClipExpr) and c_both.lower == -1.0 and c_both.upper == 2.0
    assert isinstance(c_lo, ClipExpr) and c_lo.lower == 0.0 and c_lo.upper is None
    assert isinstance(c_hi, ClipExpr) and c_hi.lower is None and c_hi.upper == 10.0
    assert isinstance(c_eq, ClipExpr) and c_eq.lower == 1.5 and c_eq.upper == 1.5
    assert c_neg_zero.structural_eq(close.clip(0.0, 0.0))

    for bad in [
        lambda: close.clip(),
        lambda: close.clip(5.0, 2.0),
        lambda: close.clip(cast("Any", True), 2.0),
        lambda: close.clip(0.0, cast("Any", False)),
        lambda: close.clip(float("nan"), 1.0),
        lambda: close.clip(0.0, float("nan")),
        lambda: (close > 0).clip(0.0, 1.0),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_lag_positive_integer_causality_and_intrinsic_warmup() -> None:
    lag_f = close.lag(3)
    lag_b = (close > 0).lag(1)

    assert isinstance(lag_f, LagExpr)
    assert lag_f.dtype is ExprDType.FLOAT and lag_f.intrinsic_warmup() == 3
    assert lag_b.dtype is ExprDType.BOOL and lag_b.intrinsic_warmup() == 1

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


def test_when_builder_immutability_children_order_and_dtype_validation() -> None:
    c1 = close > 10.0
    c2 = close < -10.0
    b1 = when(c1, 1.0)
    assert isinstance(b1, WhenBuilder) and not isinstance(b1, Expr)

    b2 = b1.when(c2, -1)
    assert len(b1.branches) == 1
    assert len(b2.branches) == 2

    side = b2.otherwise(0.0)
    assert isinstance(side, WhenExpr) and side.dtype is ExprDType.FLOAT
    kids = side.children()
    assert len(kids) == 5
    assert kids[0].structural_eq(c1)
    assert kids[1].structural_eq(as_expr(1.0))
    assert kids[2].structural_eq(c2)
    assert kids[3].structural_eq(as_expr(-1.0))
    assert kids[4].structural_eq(as_expr(0.0))

    flag = when(close > open_, True).otherwise(False)
    assert flag.dtype is ExprDType.BOOL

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

    for invalid_tf in ("", "0m", "05m", "-5m", "3b", "4H", "1m ", " 1m", "abc", 60):
        with pytest.raises(InvalidExprError):
            parse_timeframe_ns(cast("Any", invalid_tf))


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


def test_bar_field_and_stream_field_scoping_and_required_streams() -> None:
    btc_close = close["BTCUSDT"]
    assert isinstance(btc_close, BarField)
    assert btc_close.symbol == "BTCUSDT"
    assert btc_close.structural_eq(close.on("BTCUSDT"))
    assert btc_close.has_unbound_leaves() is False
    assert btc_close.referenced_symbols() == frozenset({"BTCUSDT"})
    assert btc_close.required_streams() == frozenset()

    # stream() routes OHLCV names to BarField and non-OHLCV names to StreamField
    s_close = stream("close", "BTCUSDT")
    assert isinstance(s_close, BarField)
    assert s_close.structural_eq(btc_close)
    assert StreamField("close").required_streams() == frozenset()

    oi_leaf = stream("oi")
    assert isinstance(oi_leaf, StreamField)
    assert oi_leaf.has_unbound_leaves() is True
    assert oi_leaf.required_streams() == frozenset({"oi"})
    assert oi_leaf["ETHUSDT"].structural_eq(oi_leaf.on("ETHUSDT"))

    combo = (oi_leaf + stream("funding")["BTCUSDT"] - close).on("ETHUSDT")
    assert combo.has_unbound_leaves() is False
    assert combo.referenced_symbols() == frozenset({"BTCUSDT", "ETHUSDT"})
    assert combo.required_streams() == frozenset({"oi", "funding"})

    for bad_sym in ("", "   ", " BTCUSDT", "BTCUSDT "):
        with pytest.raises(InvalidExprError):
            _ = close[bad_sym]
        with pytest.raises(InvalidExprError):
            _ = oi_leaf[bad_sym]

    for bad_name in ("", "   ", " oi", "oi ", 123):
        with pytest.raises(InvalidExprError):
            stream(cast("Any", bad_name))

    with pytest.raises(InvalidExprError):
        _ = close["BTCUSDT"]["ETHUSDT"]
    with pytest.raises(InvalidExprError):
        _ = close.on("BTCUSDT").on("BTCUSDT")
    with pytest.raises(InvalidExprError):
        _ = oi_leaf["BTCUSDT"].on("ETHUSDT")
    with pytest.raises(InvalidExprError):
        _ = BarField(cast("Any", "vwap"))

    compound = cast("Any", close + open_)
    with pytest.raises(TypeError):
        _ = compound["BTCUSDT"]


def test_partial_vs_full_on_rebind_and_symbol_free_noop() -> None:
    # Pure symbol-free nodes accept .on(sym) as a validated no-op
    lit = as_expr(1.0)
    assert lit.on("BTCUSDT") is lit
    clk = in_session("UTC", "09:00", "17:00")
    assert clk.on("BTCUSDT") is clk
    with pytest.raises(InvalidExprError):
        lit.on(" ")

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


def test_parse_clock_time_and_resolve_zoneinfo() -> None:
    assert parse_clock_time_sec("9:05") == ("09:05", 9 * 3600 + 5 * 60)
    assert parse_clock_time_sec("09:05:00") == ("09:05", 9 * 3600 + 5 * 60)
    assert parse_clock_time_sec("09:05:30") == ("09:05:30", 9 * 3600 + 5 * 60 + 30)
    assert parse_clock_time_sec("23:59:59") == ("23:59:59", 86_399)

    for bad_time in ("24:00", "12:60", "12:00:60", "-1:00", "9:5", "abc", 900):
        with pytest.raises(InvalidExprError):
            parse_clock_time_sec(cast("Any", bad_time))

    z1 = resolve_zoneinfo("America/New_York")
    z2 = resolve_zoneinfo("America/New_York")
    assert isinstance(z1, ZoneInfo)
    assert z1 is z2

    for bad_tz in ("", "  ", " UTC", "Not/A_Real_Zone", 123):
        with pytest.raises(InvalidExprError):
            resolve_zoneinfo(cast("Any", bad_tz))


def test_session_clock_daytime_overnight_exclude_weekdays_and_validation() -> None:
    def _ts_utc(y: int, mo: int, d: int, h: int, mi: int, s: int = 0) -> int:
        return int(datetime(y, mo, d, h, mi, s, tzinfo=UTC).timestamp() * 1_000_000_000)

    # 1. Daytime inclusive window [09:30, 16:00] on Mon/Wed with half-open exclude [12:00, 13:00)
    day_clk = in_session(
        tz="UTC",
        start="9:30",
        end="16:00:00",
        exclude=("12:00-13:00",),
        weekdays=[2, 0, 2],  # deduplicated & sorted -> (0, 2)
    )
    assert isinstance(day_clk, SessionClockExpr)
    assert day_clk.dtype is ExprDType.BOOL
    assert day_clk.weekdays == (0, 2)

    # Canonical CSE equality across equivalent clock strings and weekday orderings
    day_clk_canon = in_session(
        tz="UTC",
        start="09:30",
        end="16:00",
        exclude=(("12:00", "13:00"),),
        weekdays=(0, 2),
    )
    assert day_clk.structural_eq(day_clk_canon)
    assert hash(day_clk) == hash(day_clk_canon)

    # 2026-01-05 is Monday (weekday=0); 2026-01-06 is Tuesday (weekday=1)
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 9, 30)) is True
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 16, 0)) is True
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 9, 29, 59)) is False
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 16, 0, 1)) is False
    # Exclude is half-open [12:00, 13:00)
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 12, 0)) is False
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 12, 59, 59)) is False
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 5, 13, 0)) is True
    # Excluded weekday (Tuesday)
    assert day_clk.evaluate_ts_ns(_ts_utc(2026, 1, 6, 10, 0)) is False

    # 2. Overnight exclude [23:00, 01:00) and skip_half_hour with tf_ns=0 vs tf_ns>0
    night_excl = in_session(
        tz="UTC",
        start="00:00",
        end="23:59:59",
        exclude=("23:00-01:00",),
        skip_half_hour=True,
    )
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 5, 23, 15)) is False
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 6, 0, 45)) is False
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 6, 1, 0)) is False  # half-hour when tf_ns=0
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 6, 1, 0, 1)) is True  # non-zero second
    tf_5m = parse_timeframe_ns("5m")
    # Bar closing at 01:05 opened at 01:00 -> skipped; bar closing at 01:00 opened at 00:55 -> ok
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 6, 1, 5), tf_5m) is False
    assert night_excl.evaluate_ts_ns(_ts_utc(2026, 1, 6, 1, 0), tf_5m) is True

    # 3. Validation errors
    for bad in [
        lambda: in_session(exclude=cast("Any", "12:00-13:00")),
        lambda: in_session(exclude=("12:00",)),
        lambda: in_session(exclude=(cast("Any", ("12:00",)),)),
        lambda: in_session(weekdays=[]),
        lambda: in_session(weekdays=[-1]),
        lambda: in_session(weekdays=[7]),
        lambda: in_session(weekdays=[cast("Any", True)]),
        lambda: in_session(skip_half_hour=cast("Any", 1)),
        lambda: in_session(tz="Invalid/TZ"),
        lambda: in_session(sunday_start="25:00"),
    ]:
        with pytest.raises(InvalidExprError):
            bad()


def test_bps_ratio_helper() -> None:
    assert bps(4) == pytest.approx(0.0004)
    assert bps(25.5) == pytest.approx(0.00255)
    assert bps(0) == 0.0
    for bad in (True, False, "4"):
        with pytest.raises(InvalidExprError):
            bps(cast("Any", bad))


def test_ta_and_cs_forwarding_float_guards_and_subclass_contract() -> None:
    cond = close > 0.0
    for bad in [
        lambda: cond.sma(20),
        lambda: cond.ema(20),
        lambda: cond.ewma(alpha=0.2),
        lambda: cond.rma(14),
        lambda: cond.wma(10),
        lambda: cond.dema(10),
        lambda: cond.hma(10),
        lambda: cond.kama(10),
        lambda: cond.vwma(10),
        lambda: cond.rsi(14),
        lambda: cond.ret(1),
        lambda: cond.ret_vol(20),
        lambda: cond.std(20),
        lambda: cond.median(5),
        lambda: cond.sum(5),
        lambda: cond.zscore(20),
        lambda: cond.min(10),
        lambda: cond.max(10),
        lambda: cond.bbands(20),
        lambda: cond.macd(12, 26, 9),
        lambda: cond.rolling_beta(close, 20),
        lambda: close.rolling_beta(cast("Any", cond), 20),
        lambda: cond.cs,
    ]:
        with pytest.raises(InvalidExprError):
            bad()

    # Subclass hook: @dataclass(frozen=True, slots=True) preserves DSL == and structural __hash__
    @dataclass(frozen=True, slots=True)
    class DummyTaExpr(Expr[float]):
        source: Expr[float]
        period: int

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

        def children(self) -> tuple[Expr[Any], ...]:
            return (self.source,)

        def rebind_symbol(self, symbol: str) -> Self:
            return type(self)(self.source.rebind_symbol(symbol), self.period)

    @dataclass(frozen=True, slots=True)
    class DummyCsExpr(Expr[float]):
        source: Expr[float]

        @property
        def dtype(self) -> ExprDType:
            return ExprDType.FLOAT

        def is_cs_node(self) -> bool:
            return True

        def children(self) -> tuple[Expr[Any], ...]:
            return (self.source,)

        def rebind_symbol(self, symbol: str) -> Self:
            return type(self)(self.source.rebind_symbol(symbol))

    prev_ta = expr_mod._TA_DISPATCH.copy()
    prev_cs = expr_mod._CS_FACTORY
    register_ta_method("sma", DummyTaExpr)
    register_ta_methods({"ema": DummyTaExpr})
    register_cs_factory(lambda expr: type("Ns", (), {"rank": lambda _s: DummyCsExpr(expr)})())
    try:
        s1 = close.sma(20)
        s2 = close.sma(20)
        assert isinstance(s1, DummyTaExpr)
        assert isinstance(s1 == s2, BinaryExpr)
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


def test_immutability_structural_equality_hashing_and_scoped_cse_deduplication() -> None:
    # AST nodes are immutable so CSE keys cannot be corrupted after insertion
    with pytest.raises(FrozenInstanceError):
        cast("Any", close).symbol = "BTCUSDT"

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
