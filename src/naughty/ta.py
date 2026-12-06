"""Technical analysis AST nodes, multi-output CSE structs, UDFs, and streaming evaluators."""

from __future__ import annotations

import inspect
import math
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, NamedTuple, Self, cast, overload

import numpy as np

from naughty.expr import (
    BarField,
    Expr,
    ExprDType,
    InvalidExprError,
    TimeframeExpr,
    as_expr,
    close,
    high,
    low,
    open_,
    register_ta_methods,
    validate_symbol,
    volume,
)

type WindowSpec = int | str | Callable[..., int]
type AtrMethodLiteral = Literal["wilder", "sma", "ema"]
type BBandsMaLiteral = Literal["sma", "ema"]
type StreamingOpLiteral = Literal["ret", "ret_vol", "std", "zscore", "min", "max", "median", "sum"]


# --- Validation helpers ---


def _require_float_expr(val: object, op_name: str) -> Expr[float]:
    if not isinstance(val, Expr) or val.dtype is not ExprDType.FLOAT:
        got = f"Expr[{val.dtype.value}]" if isinstance(val, Expr) else type(val).__name__
        raise InvalidExprError(f"{op_name} requires an Expr[float] operand, got {got}.")
    return cast("Expr[float]", val)


def _coerce_float_expr(val: object, op_name: str) -> Expr[float]:
    if isinstance(val, Expr):
        return _require_float_expr(val, op_name)
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(
            f"{op_name} requires Expr[float], float, or int (not bool), got {val!r}."
        )
    return as_expr(float(val))


def _require_int_ge(val: object, min_val: int, param_name: str, op_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise InvalidExprError(
            f"{op_name} parameter {param_name!r} must be an int >= {min_val}, got {val!r}."
        )
    return val


def _require_bool_flag(val: object, param_name: str, op_name: str) -> bool:
    if not isinstance(val, bool):
        raise InvalidExprError(f"{op_name} parameter {param_name!r} must be a bool, got {val!r}.")
    return val


def _require_ddof(val: object, op_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
        raise InvalidExprError(f"{op_name} parameter 'ddof' must be 0 or 1, got {val!r}.")
    return val


def _require_positive_finite_float(val: object, param_name: str, op_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(
            f"{op_name} parameter {param_name!r} must be a positive finite float, got {val!r}."
        )
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise InvalidExprError(
            f"{op_name} parameter {param_name!r} must be finite and > 0.0, got {val!r}."
        )
    return fval


def _ensure_hashable_scalar(val: object, param_name: str) -> None:
    if isinstance(val, Expr):
        raise InvalidExprError(
            f"UdfExpr parameter {param_name!r} cannot be an Expr; "
            "series inputs must precede scalar parameters."
        )
    if isinstance(val, tuple):
        for item in val:
            _ensure_hashable_scalar(item, param_name)
        return
    try:
        hash(val)
    except TypeError as exc:
        raise InvalidExprError(
            f"UdfExpr scalar parameter {param_name!r} must be hashable for CSE: {exc}"
        ) from exc


def _shared_ohlc_symbol(h: Expr[float], l_: Expr[float], c: Expr[float]) -> str | None:
    if (
        isinstance(h, BarField)
        and isinstance(l_, BarField)
        and isinstance(c, BarField)
        and h.symbol == l_.symbol == c.symbol
    ):
        return c.symbol
    return None


def _resolve_source_and_int(
    source_or_param: Expr[float] | int,
    param: int | None,
    *,
    min_val: int,
    param_name: str,
    op_name: str,
    default_param: int | None = None,
) -> tuple[Expr[float], int]:
    if isinstance(source_or_param, Expr):
        src = _require_float_expr(source_or_param, op_name)
        resolved = default_param if param is None else param
        if resolved is None:
            raise InvalidExprError(
                f"{op_name}() missing required integer parameter {param_name!r}."
            )
        checked = _require_int_ge(resolved, min_val, param_name, op_name)
        return src, checked
    if isinstance(source_or_param, bool) or not isinstance(source_or_param, int):
        raise InvalidExprError(
            f"{op_name}() expected Expr[float] or int {param_name}, got {source_or_param!r}."
        )
    if param is not None:
        raise InvalidExprError(
            f"{op_name}() received integer as first argument ({source_or_param!r}) and "
            f"an extra {param_name}={param!r}; pass either {op_name}({source_or_param}) "
            f"or {op_name}(source, {param})."
        )
    checked = _require_int_ge(source_or_param, min_val, param_name, op_name)
    return close, checked


# --- Single-series Nautilus-backed TA AST nodes ---


@dataclass(frozen=True, slots=True)
class SmaExpr(Expr[float]):
    """Simple Moving Average AST node over ``period >= 1`` bars."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "SmaExpr")
        _require_int_ge(self.period, 1, "period", "SmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class EmaExpr(Expr[float]):
    """Exponential Moving Average AST node over ``period >= 1`` bars."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "EmaExpr")
        _require_int_ge(self.period, 1, "period", "EmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class RmaExpr(Expr[float]):
    """Wilder's Moving Average (RMA) AST node backed by Nautilus Rust ``WilderMovingAverage``."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "RmaExpr")
        _require_int_ge(self.period, 1, "period", "RmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class WmaExpr(Expr[float]):
    """Weighted Moving Average AST node backed by Nautilus Rust ``WeightedMovingAverage``."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "WmaExpr")
        _require_int_ge(self.period, 1, "period", "WmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class DemaExpr(Expr[float]):
    """Double Exponential Moving Average backed by Rust ``DoubleExponentialMovingAverage``."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "DemaExpr")
        _require_int_ge(self.period, 1, "period", "DemaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class HmaExpr(Expr[float]):
    """Hull Moving Average backed by Nautilus Rust ``HullMovingAverage``."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "HmaExpr")
        _require_int_ge(self.period, 2, "period", "HmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


@dataclass(frozen=True, slots=True)
class KamaExpr(Expr[float]):
    """Kaufman Adaptive Moving Average backed by Nautilus Rust ``AdaptiveMovingAverage``."""

    source: Expr[float]
    period: int = 10
    fast_period: int = 2
    slow_period: int = 30

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "KamaExpr")
        _require_int_ge(self.period, 1, "period", "KamaExpr")
        _require_int_ge(self.fast_period, 1, "fast_period", "KamaExpr")
        _require_int_ge(self.slow_period, 2, "slow_period", "KamaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.source.rebind_symbol(symbol),
            self.period,
            self.fast_period,
            self.slow_period,
        )


@dataclass(frozen=True, slots=True)
class EwmaExpr(Expr[float]):
    """Exact exponentially weighted moving average parameterized by float ``alpha in (0, 1]``."""

    source: Expr[float]
    alpha: float
    min_periods: int = 1

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "EwmaExpr")
        a = _require_positive_finite_float(self.alpha, "alpha", "EwmaExpr")
        if a > 1.0:
            raise InvalidExprError(f"EwmaExpr.alpha must be in (0.0, 1.0], got {a}.")
        object.__setattr__(self, "alpha", a)
        _require_int_ge(self.min_periods, 1, "min_periods", "EwmaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.min_periods

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.alpha, self.min_periods)


@dataclass(frozen=True, slots=True)
class RsiExpr(Expr[float]):
    """Relative Strength Index (0..100 scale) AST node over ``period >= 1`` bars."""

    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "RsiExpr")
        _require_int_ge(self.period, 1, "period", "RsiExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.period)


# --- OHLC implicit-scope TA AST nodes ---


@dataclass(frozen=True, slots=True)
class AtrExpr(Expr[float]):
    """Average True Range AST node bound to ``(high, low, close)`` of enclosing scope."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 14
    method: AtrMethodLiteral = "wilder"

    def __post_init__(self) -> None:
        _require_float_expr(self.high, "AtrExpr.high")
        _require_float_expr(self.low, "AtrExpr.low")
        _require_float_expr(self.close, "AtrExpr.close")
        _require_int_ge(self.period, 1, "period", "AtrExpr")
        if self.method not in ("wilder", "sma", "ema"):
            raise InvalidExprError(
                f"AtrExpr.method must be 'wilder', 'sma', or 'ema', got {self.method!r}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        return _shared_ohlc_symbol(self.high, self.low, self.close)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.high.rebind_symbol(symbol),
            self.low.rebind_symbol(symbol),
            self.close.rebind_symbol(symbol),
            self.period,
            self.method,
        )


@dataclass(frozen=True, slots=True)
class AdxExpr(Expr[float]):
    """Wilder Average Directional Index (0..100 scale) AST node (``warmup = period * 2``)."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 14

    def __post_init__(self) -> None:
        _require_float_expr(self.high, "AdxExpr.high")
        _require_float_expr(self.low, "AdxExpr.low")
        _require_float_expr(self.close, "AdxExpr.close")
        _require_int_ge(self.period, 1, "period", "AdxExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        return _shared_ohlc_symbol(self.high, self.low, self.close)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period * 2

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.high.rebind_symbol(symbol),
            self.low.rebind_symbol(symbol),
            self.close.rebind_symbol(symbol),
            self.period,
        )


# --- Multi-output CSE root nodes & OutputFieldExpr ---


@dataclass(frozen=True, slots=True)
class MultiOutputRoot(Expr[float]):
    """Abstract shared CSE core node backing multi-output indicator structs."""

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def output_fields(self) -> tuple[str, ...]:
        """Return valid scalar output field names emitted by this multi-output node."""
        raise NotImplementedError(f"{type(self).__name__} must implement output_fields()")


@dataclass(frozen=True, slots=True)
class BBandsNode(MultiOutputRoot):
    """Shared CSE core node for Bollinger Bands ``(upper, mid, lower, width)``."""

    source: Expr[float]
    period: int = 20
    k: float = 2.0
    ddof: int = 1
    ma: BBandsMaLiteral = "sma"

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "BBandsNode")
        _require_int_ge(self.period, 1, "period", "BBandsNode")
        norm_k = _require_positive_finite_float(self.k, "k", "BBandsNode")
        object.__setattr__(self, "k", norm_k)
        _require_ddof(self.ddof, "BBandsNode")
        if self.ma not in ("sma", "ema"):
            raise InvalidExprError(f"BBandsNode.ma must be 'sma' or 'ema', got {self.ma!r}.")

    def output_fields(self) -> tuple[str, ...]:
        return ("upper", "mid", "lower", "width")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.source.rebind_symbol(symbol), self.period, self.k, self.ddof, self.ma
        )


@dataclass(frozen=True, slots=True)
class KeltnerNode(MultiOutputRoot):
    """Shared CSE core node for Keltner Channel backed by Rust ``KeltnerChannel``."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 20
    mult: float = 2.0

    def __post_init__(self) -> None:
        _require_float_expr(self.high, "KeltnerNode.high")
        _require_float_expr(self.low, "KeltnerNode.low")
        _require_float_expr(self.close, "KeltnerNode.close")
        _require_int_ge(self.period, 1, "period", "KeltnerNode")
        m = _require_positive_finite_float(self.mult, "mult", "KeltnerNode")
        object.__setattr__(self, "mult", m)

    def output_fields(self) -> tuple[str, ...]:
        return ("middle", "upper", "lower")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.high.rebind_symbol(symbol),
            self.low.rebind_symbol(symbol),
            self.close.rebind_symbol(symbol),
            self.period,
            self.mult,
        )


@dataclass(frozen=True, slots=True)
class DonchianNode(MultiOutputRoot):
    """Shared CSE core node for Donchian Channel backed by Rust ``DonchianChannel``."""

    high: Expr[float]
    low: Expr[float]
    period: int = 20

    def __post_init__(self) -> None:
        _require_float_expr(self.high, "DonchianNode.high")
        _require_float_expr(self.low, "DonchianNode.low")
        _require_int_ge(self.period, 1, "period", "DonchianNode")

    def output_fields(self) -> tuple[str, ...]:
        return ("middle", "upper", "lower")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low)

    def intrinsic_warmup(self) -> int:
        return self.period

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.high.rebind_symbol(symbol),
            self.low.rebind_symbol(symbol),
            self.period,
        )


@dataclass(frozen=True, slots=True)
class MacdNode(MultiOutputRoot):
    """Shared CSE core node for MACD ``(line, signal, hist)`` (``warmup = slow + signal - 1``)."""

    source: Expr[float]
    fast: int = 12
    slow: int = 26
    signal: int = 9

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "MacdNode")
        _require_int_ge(self.fast, 1, "fast", "MacdNode")
        _require_int_ge(self.slow, 2, "slow", "MacdNode")
        _require_int_ge(self.signal, 1, "signal", "MacdNode")
        if self.fast >= self.slow:
            raise InvalidExprError(
                f"macd() requires fast < slow, got fast={self.fast}, slow={self.slow}."
            )

    @property
    def fast_period(self) -> int:
        return self.fast

    @property
    def slow_period(self) -> int:
        return self.slow

    @property
    def signal_period(self) -> int:
        return self.signal

    def output_fields(self) -> tuple[str, ...]:
        return ("line", "signal", "hist")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.slow + self.signal - 1

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.source.rebind_symbol(symbol),
            self.fast,
            self.slow,
            self.signal,
        )


@dataclass(frozen=True, slots=True)
class StochNode(MultiOutputRoot):
    """Shared CSE core node for Stochastic ``(k, d)`` (``warmup = period_k + period_d - 1``)."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period_k: int = 14
    period_d: int = 3

    def __post_init__(self) -> None:
        _require_float_expr(self.high, "StochNode.high")
        _require_float_expr(self.low, "StochNode.low")
        _require_float_expr(self.close, "StochNode.close")
        _require_int_ge(self.period_k, 1, "period_k", "StochNode")
        _require_int_ge(self.period_d, 1, "period_d", "StochNode")

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        return _shared_ohlc_symbol(self.high, self.low, self.close)

    def output_fields(self) -> tuple[str, ...]:
        return ("k", "d")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period_k + self.period_d - 1

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.high.rebind_symbol(symbol),
            self.low.rebind_symbol(symbol),
            self.close.rebind_symbol(symbol),
            self.period_k,
            self.period_d,
        )


@dataclass(frozen=True, slots=True)
class OutputFieldExpr(Expr[float]):
    """Zero-lag scalar projection of ``field_name`` from a shared ``MultiOutputRoot`` CSE node."""

    root: MultiOutputRoot
    field_name: str

    def __post_init__(self) -> None:
        if not isinstance(self.root, MultiOutputRoot):
            raise InvalidExprError(
                f"OutputFieldExpr root must be a MultiOutputRoot, got {type(self.root).__name__}."
            )
        valid = self.root.output_fields()
        if not isinstance(self.field_name, str) or self.field_name not in valid:
            raise InvalidExprError(
                f"Invalid output field {self.field_name!r} for {type(self.root).__name__}; "
                f"expected one of {valid}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.root,)

    def intrinsic_warmup(self) -> int:
        return 0

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.root.rebind_symbol(symbol), self.field_name)


def _rebind_multi_output_fields(
    exprs: tuple[Expr[float], ...],
    symbol: str,
) -> tuple[Expr[float], ...]:
    """Rebind multi-output struct fields to ``symbol`` while preserving shared CSE roots."""
    if all(isinstance(expr, OutputFieldExpr) for expr in exprs):
        of_exprs = cast("tuple[OutputFieldExpr, ...]", exprs)
        root = of_exprs[0].root
        if all(expr.root is root for expr in of_exprs[1:]):
            bound_root = root.on(symbol)
            return tuple(OutputFieldExpr(bound_root, expr.field_name) for expr in of_exprs)
    if all(isinstance(expr, TimeframeExpr) for expr in exprs):
        tf_exprs = cast("tuple[TimeframeExpr[float], ...]", exprs)
        tf_name = tf_exprs[0].timeframe
        if all(
            expr.timeframe == tf_name and isinstance(expr.operand, OutputFieldExpr)
            for expr in tf_exprs
        ):
            of_ops = cast("tuple[OutputFieldExpr, ...]", tuple(expr.operand for expr in tf_exprs))
            root = of_ops[0].root
            if all(op.root is root for op in of_ops[1:]):
                bound_root = root.on(symbol)
                return tuple(
                    TimeframeExpr(OutputFieldExpr(bound_root, op.field_name), tf_name)
                    for op in of_ops
                )
    return tuple(expr.on(symbol) for expr in exprs)


class BBandsOutput(NamedTuple):
    """Named multi-output struct ``(upper, mid, lower, width)`` for Bollinger Bands.

    ``width`` is normalized decimal Bollinger BandWidth ``(upper - lower) / mid``
    (evaluating to ``NaN`` if ``mid == 0``). Also exposes ``.middle`` (alias for ``.mid``)
    and ``.pct_b`` (``(source - lower) / (upper - lower)``).
    """

    upper: Expr[float]
    mid: Expr[float]
    lower: Expr[float]
    width: Expr[float]

    @property
    def middle(self) -> Expr[float]:
        """Alias for ``.mid``."""
        return self.mid

    @property
    def pct_b(self) -> Expr[float]:
        """Normalized Bollinger %B ``(source - lower) / (upper - lower)``."""
        tf_name: str | None = None
        upper_node: Expr[float] = self.upper
        if isinstance(upper_node, TimeframeExpr):
            tf_name = upper_node.timeframe
            upper_node = upper_node.operand

        if isinstance(upper_node, OutputFieldExpr) and isinstance(upper_node.root, BBandsNode):
            src: Expr[float] = upper_node.root.source
        else:
            src = close
            if not upper_node.has_unbound_leaves():
                syms = upper_node.referenced_symbols()
                if len(syms) == 1:
                    src = close.on(next(iter(syms)))

        if tf_name is not None:
            src = src.tf(tf_name)
        return (src - self.lower) / (self.upper - self.lower)

    def on(self, symbol: str) -> BBandsOutput:
        """Scope all unbound leaves in ``(upper, mid, lower, width)`` to ``symbol``."""
        u, m, lo, w = _rebind_multi_output_fields(
            (self.upper, self.mid, self.lower, self.width), symbol
        )
        return BBandsOutput(upper=u, mid=m, lower=lo, width=w)

    def tf(self, timeframe: str) -> BBandsOutput:
        """Evaluate all Bollinger Band outputs on closed ``timeframe`` bars."""
        return BBandsOutput(
            upper=self.upper.tf(timeframe),
            mid=self.mid.tf(timeframe),
            lower=self.lower.tf(timeframe),
            width=self.width.tf(timeframe),
        )


class MacdOutput(NamedTuple):
    """Named multi-output struct ``(line, signal, hist)`` for MACD."""

    line: Expr[float]
    signal: Expr[float]
    hist: Expr[float]

    def on(self, symbol: str) -> MacdOutput:
        """Scope all unbound leaves in ``(line, signal, hist)`` to ``symbol``."""
        ln, sig, h = _rebind_multi_output_fields((self.line, self.signal, self.hist), symbol)
        return MacdOutput(line=ln, signal=sig, hist=h)

    def tf(self, timeframe: str) -> MacdOutput:
        """Evaluate all MACD outputs on closed ``timeframe`` bars."""
        return MacdOutput(
            line=self.line.tf(timeframe),
            signal=self.signal.tf(timeframe),
            hist=self.hist.tf(timeframe),
        )


class StochOutput(NamedTuple):
    """Named multi-output struct ``(k, d)`` for Stochastic Oscillator."""

    k: Expr[float]
    d: Expr[float]

    def on(self, symbol: str) -> StochOutput:
        """Scope all unbound OHLC leaves in ``(k, d)`` to ``symbol``."""
        k, d = _rebind_multi_output_fields((self.k, self.d), symbol)
        return StochOutput(k=k, d=d)

    def tf(self, timeframe: str) -> StochOutput:
        """Evaluate all Stochastic outputs on closed ``timeframe`` bars."""
        return StochOutput(k=self.k.tf(timeframe), d=self.d.tf(timeframe))


class KeltnerOutput(NamedTuple):
    """Named multi-output struct ``(middle, upper, lower)`` for Keltner Channel."""

    middle: Expr[float]
    upper: Expr[float]
    lower: Expr[float]

    @property
    def mid(self) -> Expr[float]:
        """Alias for ``.middle``."""
        return self.middle

    def on(self, symbol: str) -> KeltnerOutput:
        """Scope all unbound leaves in ``(middle, upper, lower)`` to ``symbol``."""
        m, u, lo = _rebind_multi_output_fields((self.middle, self.upper, self.lower), symbol)
        return KeltnerOutput(middle=m, upper=u, lower=lo)

    def tf(self, timeframe: str) -> KeltnerOutput:
        """Evaluate all Keltner Channel outputs on closed ``timeframe`` bars."""
        return KeltnerOutput(
            middle=self.middle.tf(timeframe),
            upper=self.upper.tf(timeframe),
            lower=self.lower.tf(timeframe),
        )


class DonchianOutput(NamedTuple):
    """Named multi-output struct ``(middle, upper, lower)`` for Donchian Channel."""

    middle: Expr[float]
    upper: Expr[float]
    lower: Expr[float]

    @property
    def mid(self) -> Expr[float]:
        """Alias for ``.middle``."""
        return self.middle

    def on(self, symbol: str) -> DonchianOutput:
        """Scope all unbound leaves in ``(middle, upper, lower)`` to ``symbol``."""
        m, u, lo = _rebind_multi_output_fields((self.middle, self.upper, self.lower), symbol)
        return DonchianOutput(middle=m, upper=u, lower=lo)

    def tf(self, timeframe: str) -> DonchianOutput:
        """Evaluate all Donchian Channel outputs on closed ``timeframe`` bars."""
        return DonchianOutput(
            middle=self.middle.tf(timeframe),
            upper=self.upper.tf(timeframe),
            lower=self.lower.tf(timeframe),
        )


# --- Rolling & return statistical AST nodes ---


@dataclass(frozen=True, slots=True)
class RetExpr(Expr[float]):
    """Causal ``n``-bar simple or log return AST node (``n >= 1``, ``warmup = n``)."""

    source: Expr[float]
    n: int = 1
    is_log: bool = False

    def __init__(
        self,
        source: Expr[float],
        n: int = 1,
        log: bool = False,
        *,
        is_log: bool | None = None,
    ) -> None:
        resolved_log = log if is_log is None else is_log
        _require_float_expr(source, "RetExpr")
        _require_int_ge(n, 1, "n", "RetExpr")
        _require_bool_flag(resolved_log, "log", "RetExpr")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "is_log", resolved_log)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.n

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.n, self.is_log)


@dataclass(frozen=True, slots=True)
class RetVolExpr(Expr[float]):
    """Rolling per-bar sample std (``ddof=1``) of 1-bar returns over ``n >= 2`` bars."""

    source: Expr[float]
    n: int
    is_log: bool = False

    def __init__(
        self,
        source: Expr[float],
        n: int,
        log: bool = False,
        *,
        is_log: bool | None = None,
    ) -> None:
        resolved_log = log if is_log is None else is_log
        _require_float_expr(source, "RetVolExpr")
        _require_int_ge(n, 2, "n", "RetVolExpr")
        _require_bool_flag(resolved_log, "log", "RetVolExpr")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "is_log", resolved_log)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.n

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.n, self.is_log)


class RollingOp(Enum):
    """Univariate rolling statistical operators supported by ``RollingStatExpr``."""

    STD = "std"
    ZSCORE = "zscore"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    SUM = "sum"


@dataclass(frozen=True, slots=True)
class RollingStatExpr(Expr[float]):
    """Univariate rolling statistical AST node (std, zscore, min, max, median, sum)."""

    source: Expr[float]
    op: RollingOp
    window: int
    ddof: int = 1

    def __post_init__(self) -> None:
        _require_float_expr(self.source, "RollingStatExpr")
        if not isinstance(self.op, RollingOp):
            raise InvalidExprError(f"Expected RollingOp, got {self.op!r}.")
        _require_ddof(self.ddof, f"RollingStatExpr({self.op.value})")
        min_w = 2 if (self.op in (RollingOp.STD, RollingOp.ZSCORE) and self.ddof == 1) else 1
        _require_int_ge(self.window, min_w, "window", f"RollingStatExpr({self.op.value})")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.window

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.op, self.window, self.ddof)


@dataclass(frozen=True, slots=True)
class RollingBetaExpr(Expr[float]):
    """Rolling OLS slope ``Cov_n(y, x) / Var_n(x)`` AST node (``ddof=1``, ``window >= 2``)."""

    y: Expr[float]
    x: Expr[float]
    window: int

    def __post_init__(self) -> None:
        _require_float_expr(self.y, "RollingBetaExpr.y")
        _require_float_expr(self.x, "RollingBetaExpr.x")
        _require_int_ge(self.window, 2, "window", "RollingBetaExpr")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.y, self.x)

    def intrinsic_warmup(self) -> int:
        return self.window

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.y.rebind_symbol(symbol),
            self.x.rebind_symbol(symbol),
            self.window,
        )


# --- Custom UDF AST node & @indicator decorator ---


@dataclass(frozen=True, slots=True)
class UdfExpr(Expr[float]):
    """Custom rolling NumPy user-defined indicator AST node."""

    fn: Callable[..., float]
    inputs: tuple[Expr[float], ...]
    params: tuple[tuple[str, Any], ...]
    window: int
    warmup: int
    min_periods: int | None = None

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise InvalidExprError(f"UdfExpr fn must be callable, got {self.fn!r}.")
        if not isinstance(self.inputs, tuple) or len(self.inputs) == 0:
            raise InvalidExprError("UdfExpr requires a non-empty tuple of Expr[float] inputs.")
        for idx, inp in enumerate(self.inputs):
            _require_float_expr(inp, f"UdfExpr.inputs[{idx}]")
        if not isinstance(self.params, tuple):
            raise InvalidExprError("UdfExpr params must be a tuple of (name, value) pairs.")
        for item in self.params:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
                raise InvalidExprError(
                    f"UdfExpr params entries must be (str, Any) 2-tuples, got {item!r}."
                )
            _ensure_hashable_scalar(item[1], item[0])
        _require_int_ge(self.window, 1, "window", "UdfExpr")
        _require_int_ge(self.warmup, 1, "warmup", "UdfExpr")
        if self.min_periods is None:
            if self.warmup < self.window:
                raise InvalidExprError(
                    f"UdfExpr warmup ({self.warmup}) must be >= window ({self.window})."
                )
        else:
            _require_int_ge(self.min_periods, 1, "min_periods", "UdfExpr")
            if self.min_periods > self.window:
                raise InvalidExprError(
                    f"UdfExpr min_periods ({self.min_periods}) must be <= window ({self.window})."
                )
            if self.warmup < self.min_periods:
                raise InvalidExprError(
                    f"UdfExpr warmup ({self.warmup}) must be >= min_periods ({self.min_periods})."
                )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return self.inputs

    def intrinsic_warmup(self) -> int:
        return self.warmup

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        rebound_inputs = tuple(inp.rebind_symbol(symbol) for inp in self.inputs)
        return type(self)(
            fn=self.fn,
            inputs=rebound_inputs,
            params=self.params,
            window=self.window,
            warmup=self.warmup,
            min_periods=self.min_periods,
        )


def _validate_window_spec(spec: object, name: str) -> None:
    if isinstance(spec, bool) or not (isinstance(spec, int | str) or callable(spec)):
        raise InvalidExprError(
            f"@indicator {name} must be an int, parameter name str, or Callable, got {spec!r}."
        )


def _resolve_window_spec(
    spec: WindowSpec,
    params_dict: Mapping[str, Any],
    *,
    label: str,
    fn_name: str,
) -> int:
    if isinstance(spec, int) and not isinstance(spec, bool):
        resolved: object = spec
    elif isinstance(spec, str):
        if spec not in params_dict:
            raise InvalidExprError(
                f"@indicator({label}={spec!r}) on {fn_name!r} could not find scalar parameter "
                f"{spec!r} in bound parameters {sorted(params_dict)}."
            )
        resolved = params_dict[spec]
    elif callable(spec):
        sig = inspect.signature(spec)
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            resolved = spec(**params_dict)
        elif len(sig.parameters) == 0:
            resolved = spec()
        elif all(name in params_dict for name in sig.parameters):
            call_kw = {name: params_dict[name] for name in sig.parameters}
            resolved = spec(**call_kw)
        elif len(sig.parameters) == 1 and len(params_dict) == 1:
            resolved = spec(next(iter(params_dict.values())))
        else:
            missing = [name for name in sig.parameters if name not in params_dict]
            raise InvalidExprError(
                f"@indicator({label}=...) callable on {fn_name!r} requested unknown parameter(s) "
                f"{missing}; available scalar parameters: {sorted(params_dict)}."
            )
    else:
        raise InvalidExprError(f"Invalid @indicator {label} specification: {spec!r}.")

    return _require_int_ge(resolved, 1, label, f"@indicator({fn_name})")


@dataclass(frozen=True, slots=True)
class UdfIndicator:
    """Immutable callable wrapper produced by ``@indicator(window=..., min_periods=...)``."""

    fn: Callable[..., float]
    window: WindowSpec
    warmup: WindowSpec | None = None
    min_periods: WindowSpec | None = None

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise InvalidExprError(f"@indicator target must be callable, got {self.fn!r}.")
        _validate_window_spec(self.window, "window")
        if self.warmup is not None:
            _validate_window_spec(self.warmup, "warmup")
        if self.min_periods is not None:
            _validate_window_spec(self.min_periods, "min_periods")

    @property
    def __name__(self) -> str:
        return getattr(self.fn, "__name__", "udf_indicator")

    @property
    def __wrapped__(self) -> Callable[..., float]:
        return self.fn

    def __call__(self, *args: Any, **kwargs: Any) -> UdfExpr:
        fn_name = self.__name__
        sig = inspect.signature(self.fn)
        try:
            bound = sig.bind(*args, **kwargs)
        except TypeError as exc:
            raise InvalidExprError(f"Invalid arguments to indicator {fn_name!r}: {exc}") from exc
        bound.apply_defaults()

        inputs: list[Expr[float]] = []
        params_list: list[tuple[str, Any]] = []
        seen_scalar_param = False

        for param_name, param_meta in sig.parameters.items():
            val = bound.arguments[param_name]
            if param_meta.kind is inspect.Parameter.VAR_POSITIONAL:
                for idx, item in enumerate(val):
                    if isinstance(item, Expr):
                        if seen_scalar_param:
                            raise InvalidExprError(
                                f"Indicator {fn_name!r}: Expr[float] series inputs must precede "
                                "scalar parameters."
                            )
                        inputs.append(_require_float_expr(item, f"{fn_name}[{idx}]"))
                    else:
                        raise InvalidExprError(
                            f"Indicator {fn_name!r} varargs *{param_name} must all be "
                            f"Expr[float], got {type(item).__name__}."
                        )
            elif param_meta.kind is inspect.Parameter.VAR_KEYWORD:
                seen_scalar_param = True
                for kw_name, kw_val in val.items():
                    if isinstance(kw_val, Expr):
                        raise InvalidExprError(
                            f"Indicator {fn_name!r} **kwargs cannot contain Expr {kw_name!r}; "
                            "pass series inputs before scalar parameters."
                        )
                    params_list.append((kw_name, kw_val))
            elif isinstance(val, Expr):
                if seen_scalar_param:
                    raise InvalidExprError(
                        f"Indicator {fn_name!r}: Expr[float] series input {param_name!r} must "
                        "precede scalar parameters."
                    )
                inputs.append(_require_float_expr(val, f"{fn_name}.{param_name}"))
            else:
                seen_scalar_param = True
                params_list.append((param_name, val))

        if not inputs:
            raise InvalidExprError(
                f"Indicator {fn_name!r} requires at least one Expr[float] input series."
            )

        params_dict = dict(params_list)
        win_val = _resolve_window_spec(self.window, params_dict, label="window", fn_name=fn_name)
        resolved_mp: int | None = None
        if self.min_periods is None:
            if self.warmup is None:
                warm_val = win_val
            else:
                warm_val = _resolve_window_spec(
                    self.warmup, params_dict, label="warmup", fn_name=fn_name
                )
            if warm_val < win_val:
                raise InvalidExprError(
                    f"Indicator {fn_name!r} resolved warmup ({warm_val}) < window ({win_val}); "
                    "warmup must be >= window."
                )
        else:
            resolved_mp = _resolve_window_spec(
                self.min_periods, params_dict, label="min_periods", fn_name=fn_name
            )
            if resolved_mp > win_val:
                raise InvalidExprError(
                    f"Indicator {fn_name!r} resolved min_periods ({resolved_mp}) > "
                    f"window ({win_val}); min_periods must be <= window."
                )
            if self.warmup is None:
                warm_val = resolved_mp
            else:
                explicit_warm = _resolve_window_spec(
                    self.warmup, params_dict, label="warmup", fn_name=fn_name
                )
                warm_val = max(resolved_mp, explicit_warm)

        return UdfExpr(
            fn=self.fn,
            inputs=tuple(inputs),
            params=tuple(params_list),
            window=win_val,
            warmup=warm_val,
            min_periods=resolved_mp,
        )


def indicator(
    window: WindowSpec,
    warmup: WindowSpec | None = None,
    *,
    min_periods: WindowSpec | None = None,
) -> Callable[[Callable[..., float]], UdfIndicator]:
    """Decorate ``fn(*arrays: np.ndarray, **params) -> float`` into a DSL ``UdfIndicator``."""
    _validate_window_spec(window, "window")
    if warmup is not None:
        _validate_window_spec(warmup, "warmup")
    if min_periods is not None:
        _validate_window_spec(min_periods, "min_periods")

    def _decorator(fn: Callable[..., float]) -> UdfIndicator:
        return UdfIndicator(fn=fn, window=window, warmup=warmup, min_periods=min_periods)

    return _decorator


# --- Top-level TA builder functions ---


@overload
def sma(period: int, /) -> SmaExpr: ...
@overload
def sma(source: Expr[float] = ..., *, period: int) -> SmaExpr: ...
@overload
def sma(source: Expr[float], period: int) -> SmaExpr: ...
def sma(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> SmaExpr:
    """Simple Moving Average over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="sma")
    return SmaExpr(source=src, period=p)


@overload
def ema(period: int, /) -> EmaExpr: ...
@overload
def ema(source: Expr[float] = ..., *, period: int) -> EmaExpr: ...
@overload
def ema(source: Expr[float], period: int) -> EmaExpr: ...
def ema(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> EmaExpr:
    """Exponential Moving Average over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="ema")
    return EmaExpr(source=src, period=p)


def ewma(
    source: Expr[float] = close,
    *,
    alpha: float | None = None,
    span: float | None = None,
    halflife: float | None = None,
    com: float | None = None,
    min_periods: int = 1,
) -> EwmaExpr:
    """Exact exponentially weighted moving average parameterized by alpha/span/halflife/com."""
    src = _require_float_expr(source, "ewma")
    supplied = [
        name
        for name, val in (
            ("alpha", alpha),
            ("span", span),
            ("halflife", halflife),
            ("com", com),
        )
        if val is not None
    ]
    if len(supplied) != 1:
        raise InvalidExprError(
            "ewma() requires exactly one of alpha=, span=, halflife=, or com=; "
            f"got {supplied or 'none'}."
        )
    if alpha is not None:
        a = _require_positive_finite_float(alpha, "alpha", "ewma")
        if a > 1.0:
            raise InvalidExprError(f"ewma(alpha=...) must be in (0.0, 1.0], got {a}.")
    elif span is not None:
        s = _require_positive_finite_float(span, "span", "ewma")
        if s < 1.0:
            raise InvalidExprError(f"ewma(span=...) must be >= 1.0, got {s}.")
        a = 2.0 / (s + 1.0)
    elif halflife is not None:
        h = _require_positive_finite_float(halflife, "halflife", "ewma")
        a = 1.0 - math.exp(-math.log(2.0) / h)
    else:
        assert com is not None
        if (
            isinstance(com, bool)
            or not isinstance(com, int | float)
            or not math.isfinite(float(com))
            or float(com) < 0.0
        ):
            raise InvalidExprError(f"ewma(com=...) must be finite and >= 0.0, got {com!r}.")
        a = 1.0 / (1.0 + float(com))
    mp = _require_int_ge(min_periods, 1, "min_periods", "ewma")
    return EwmaExpr(source=src, alpha=a, min_periods=mp)


@overload
def rma(period: int, /) -> RmaExpr: ...
@overload
def rma(source: Expr[float] = ..., *, period: int) -> RmaExpr: ...
@overload
def rma(source: Expr[float], period: int) -> RmaExpr: ...
def rma(source: Expr[float] | int = close, period: int | None = None) -> RmaExpr:
    """Wilder's Moving Average (RMA, ``alpha=1/period``) backed by Rust ``WilderMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="rma")
    return RmaExpr(source=src, period=p)


@overload
def wma(period: int, /) -> WmaExpr: ...
@overload
def wma(source: Expr[float] = ..., *, period: int) -> WmaExpr: ...
@overload
def wma(source: Expr[float], period: int) -> WmaExpr: ...
def wma(source: Expr[float] | int = close, period: int | None = None) -> WmaExpr:
    """Linearly Weighted Moving Average backed by Rust ``WeightedMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="wma")
    return WmaExpr(source=src, period=p)


@overload
def dema(period: int, /) -> DemaExpr: ...
@overload
def dema(source: Expr[float] = ..., *, period: int) -> DemaExpr: ...
@overload
def dema(source: Expr[float], period: int) -> DemaExpr: ...
def dema(source: Expr[float] | int = close, period: int | None = None) -> DemaExpr:
    """Double Exponential Moving Average backed by Rust ``DoubleExponentialMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="dema")
    return DemaExpr(source=src, period=p)


@overload
def hma(period: int, /) -> HmaExpr: ...
@overload
def hma(source: Expr[float] = ..., *, period: int) -> HmaExpr: ...
@overload
def hma(source: Expr[float], period: int) -> HmaExpr: ...
def hma(source: Expr[float] | int = close, period: int | None = None) -> HmaExpr:
    """Hull Moving Average backed by Rust ``HullMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=2, param_name="period", op_name="hma")
    return HmaExpr(source=src, period=p)


def kama(
    source: Expr[float] = close,
    period: int = 10,
    fast_period: int = 2,
    slow_period: int = 30,
) -> KamaExpr:
    """Kaufman Adaptive Moving Average backed by Rust ``AdaptiveMovingAverage``."""
    src = _require_float_expr(source, "kama")
    return KamaExpr(source=src, period=period, fast_period=fast_period, slow_period=slow_period)


@overload
def vwma(period: int, /) -> Expr[float]: ...
@overload
def vwma(source: Expr[float] = ..., *, period: int) -> Expr[float]: ...
@overload
def vwma(source: Expr[float], period: int) -> Expr[float]: ...
def vwma(source: Expr[float] | int = close, period: int | None = None) -> Expr[float]:
    """Volume-weighted moving average ``sum(price * volume, n) / sum(volume, n)``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="vwma")
    vol_expr: Expr[float] = volume
    if not src.has_unbound_leaves():
        syms = src.referenced_symbols()
        if len(syms) == 1:
            vol_expr = volume.on(next(iter(syms)))
    return sum_(src * vol_expr, p) / sum_(vol_expr, p)


@overload
def rsi(period: int = 14, /) -> RsiExpr: ...
@overload
def rsi(source: Expr[float] = ..., *, period: int = 14) -> RsiExpr: ...
@overload
def rsi(source: Expr[float], period: int) -> RsiExpr: ...
def rsi(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> RsiExpr:
    """Relative Strength Index (0..100 scale) over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(
        source, period, min_val=1, param_name="period", op_name="rsi", default_param=14
    )
    return RsiExpr(source=src, period=p)


def atr(period: int = 14, *, method: AtrMethodLiteral = "wilder") -> AtrExpr:
    """Average True Range over ``period`` bars on enclosing ``(high, low, close)``."""
    return AtrExpr(high=high, low=low, close=close, period=period, method=method)


def sma_atr(period: int = 14) -> AtrExpr:
    """Simple-moving-average True Range over ``period`` bars on enclosing ``(high, low, close)``."""
    return AtrExpr(high=high, low=low, close=close, period=period, method="sma")


def adx(period: int = 14) -> AdxExpr:
    """Wilder Average Directional Index over ``period`` bars on enclosing ``(high, low, close)``."""
    return AdxExpr(high=high, low=low, close=close, period=period)


@overload
def bbands(
    period: int = 20, k: float = 2.0, /, *, ddof: int = 1, ma: BBandsMaLiteral = "sma"
) -> BBandsOutput: ...
@overload
def bbands(
    period: int, /, *, k: float = 2.0, ddof: int = 1, ma: BBandsMaLiteral = "sma"
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    period: int = 20,
    k: float = 2.0,
    /,
    *,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    period: int,
    /,
    *,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    /,
    *,
    period: int = 20,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    *,
    source: Expr[float] = ...,
    period: int = 20,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
def bbands(
    source_or_period: Expr[float] | int = close,
    period_or_k: int | float | None = None,
    k_arg: float | None = None,
    /,
    *,
    source: Expr[float] | None = None,
    period: int | None = None,
    k: float | None = None,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput:
    """Bollinger Bands ``(upper, mid, lower, width)`` backed by a single ``BBandsNode``."""
    if isinstance(source_or_period, Expr):
        if source is not None and source is not source_or_period:
            raise InvalidExprError("bbands() received both positional and keyword 'source'.")
        src = _require_float_expr(source_or_period, "bbands")
        if period_or_k is not None and period is not None:
            raise InvalidExprError("bbands() received both positional and keyword 'period'.")
        if k_arg is not None and k is not None:
            raise InvalidExprError("bbands() received both positional and keyword 'k'.")
        raw_period: object = (
            period if period is not None else (20 if period_or_k is None else period_or_k)
        )
        raw_k: object = k if k is not None else (2.0 if k_arg is None else k_arg)
    elif not isinstance(source_or_period, bool) and isinstance(source_or_period, int):
        if source is not None:
            raise InvalidExprError(
                "bbands() cannot combine positional period with keyword 'source'."
            )
        if k_arg is not None:
            raise InvalidExprError(
                "bbands() takes at most 2 positional arguments (period, k) when source is omitted."
            )
        if period is not None:
            raise InvalidExprError("bbands() received period both positionally and by keyword.")
        if period_or_k is not None and k is not None:
            raise InvalidExprError("bbands() received 'k' both positionally and by keyword.")
        src = close
        raw_period = source_or_period
        raw_k = period_or_k if period_or_k is not None else (2.0 if k is None else k)
    else:
        raise InvalidExprError(
            f"bbands() first argument must be Expr[float] or int period, got {source_or_period!r}."
        )

    if source is not None:
        src = _require_float_expr(source, "bbands")

    p = _require_int_ge(raw_period, 1, "period", "bbands")
    mult = _require_positive_finite_float(raw_k, "k", "bbands")
    checked_ddof = _require_ddof(ddof, "bbands")
    root = BBandsNode(source=src, period=p, k=mult, ddof=checked_ddof, ma=ma)
    return BBandsOutput(
        upper=OutputFieldExpr(root, "upper"),
        mid=OutputFieldExpr(root, "mid"),
        lower=OutputFieldExpr(root, "lower"),
        width=OutputFieldExpr(root, "width"),
    )


def keltner(period: int = 20, mult: float = 2.0, atr_period: int | None = None) -> KeltnerOutput:
    """Keltner Channel ``(middle, upper, lower)`` backed by Rust ``KeltnerChannel`` / EMA+ATR."""
    p = _require_int_ge(period, 1, "period", "keltner")
    m = _require_positive_finite_float(mult, "mult", "keltner")
    if atr_period is None or atr_period == p:
        root = KeltnerNode(high=high, low=low, close=close, period=p, mult=m)
        return KeltnerOutput(
            middle=OutputFieldExpr(root, "middle"),
            upper=OutputFieldExpr(root, "upper"),
            lower=OutputFieldExpr(root, "lower"),
        )
    ap = _require_int_ge(atr_period, 1, "atr_period", "keltner")
    mid = EmaExpr(source=close, period=p)
    band = AtrExpr(high=high, low=low, close=close, period=ap, method="wilder") * m
    return KeltnerOutput(middle=mid, upper=mid + band, lower=mid - band)


def donchian(period: int = 20) -> DonchianOutput:
    """Donchian Channel ``(middle, upper, lower)`` backed by Rust ``DonchianChannel``."""
    p = _require_int_ge(period, 1, "period", "donchian")
    root = DonchianNode(high=high, low=low, period=p)
    return DonchianOutput(
        middle=OutputFieldExpr(root, "middle"),
        upper=OutputFieldExpr(root, "upper"),
        lower=OutputFieldExpr(root, "lower"),
    )


@overload
def macd(fast: int = 12, slow: int = 26, signal: int = 9, /) -> MacdOutput: ...
@overload
def macd(
    source: Expr[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    /,
) -> MacdOutput: ...
@overload
def macd(
    source: Expr[float],
    /,
    *,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MacdOutput: ...
@overload
def macd(
    *,
    source: Expr[float] = ...,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MacdOutput: ...
def macd(
    source_or_fast: Expr[float] | int = close,
    fast_or_slow: int | None = None,
    slow_or_signal: int | None = None,
    signal_arg: int | None = None,
    /,
    *,
    source: Expr[float] | None = None,
    fast: int | None = None,
    slow: int | None = None,
    signal: int | None = None,
) -> MacdOutput:
    """MACD ``(line, signal, hist)`` backed by a single ``MacdNode``."""
    if isinstance(source_or_fast, Expr):
        if source is not None and source is not source_or_fast:
            raise InvalidExprError("macd() received both positional and keyword 'source'.")
        src = _require_float_expr(source_or_fast, "macd")
        if fast_or_slow is not None and fast is not None:
            raise InvalidExprError("macd() received both positional and keyword 'fast'.")
        if slow_or_signal is not None and slow is not None:
            raise InvalidExprError("macd() received both positional and keyword 'slow'.")
        if signal_arg is not None and signal is not None:
            raise InvalidExprError("macd() received both positional and keyword 'signal'.")
        f_val: object = fast if fast is not None else (12 if fast_or_slow is None else fast_or_slow)
        s_val: object = (
            slow if slow is not None else (26 if slow_or_signal is None else slow_or_signal)
        )
        sig_val: object = (
            signal if signal is not None else (9 if signal_arg is None else signal_arg)
        )
    elif not isinstance(source_or_fast, bool) and isinstance(source_or_fast, int):
        if source is not None:
            raise InvalidExprError("macd() cannot combine positional fast with keyword 'source'.")
        if signal_arg is not None:
            raise InvalidExprError(
                "macd() takes at most 3 integer arguments (fast, slow, signal) "
                "when source is omitted."
            )
        if fast is not None:
            raise InvalidExprError("macd() received 'fast' both positionally and by keyword.")
        if fast_or_slow is not None and slow is not None:
            raise InvalidExprError("macd() received 'slow' both positionally and by keyword.")
        if slow_or_signal is not None and signal is not None:
            raise InvalidExprError("macd() received 'signal' both positionally and by keyword.")
        src = close
        f_val = source_or_fast
        s_val = slow if slow is not None else (26 if fast_or_slow is None else fast_or_slow)
        sig_val = (
            signal if signal is not None else (9 if slow_or_signal is None else slow_or_signal)
        )
    else:
        raise InvalidExprError(
            f"macd() first argument must be Expr[float] or int fast, got {source_or_fast!r}."
        )

    if source is not None:
        src = _require_float_expr(source, "macd")

    f_int = _require_int_ge(f_val, 1, "fast", "macd")
    s_int = _require_int_ge(s_val, 2, "slow", "macd")
    sig_int = _require_int_ge(sig_val, 1, "signal", "macd")
    root = MacdNode(source=src, fast=f_int, slow=s_int, signal=sig_int)
    return MacdOutput(
        line=OutputFieldExpr(root, "line"),
        signal=OutputFieldExpr(root, "signal"),
        hist=OutputFieldExpr(root, "hist"),
    )


def stoch(period_k: int = 14, period_d: int = 3) -> StochOutput:
    """Stochastic Oscillator ``(k, d)`` on enclosing ``(high, low, close)``."""
    root = StochNode(high=high, low=low, close=close, period_k=period_k, period_d=period_d)
    return StochOutput(
        k=OutputFieldExpr(root, "k"),
        d=OutputFieldExpr(root, "d"),
    )


@overload
def ret(n: int = 1, /, *, log: bool = False) -> RetExpr: ...
@overload
def ret(source: Expr[float] = ..., *, n: int = 1, log: bool = False) -> RetExpr: ...
@overload
def ret(source: Expr[float], n: int = 1, *, log: bool = False) -> RetExpr: ...
def ret(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    log: bool = False,
) -> RetExpr:
    """Causal ``n``-bar simple or log return (defaults ``source=close``, ``n=1``)."""
    src, steps = _resolve_source_and_int(
        source, n, min_val=1, param_name="n", op_name="ret", default_param=1
    )
    return RetExpr(source=src, n=steps, log=log)


@overload
def ret_vol(n: int, /, *, log: bool = False) -> RetVolExpr: ...
@overload
def ret_vol(source: Expr[float] = ..., *, n: int, log: bool = False) -> RetVolExpr: ...
@overload
def ret_vol(source: Expr[float], n: int, *, log: bool = False) -> RetVolExpr: ...
def ret_vol(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    log: bool = False,
) -> RetVolExpr:
    """Rolling per-bar sample std (``ddof=1``) of 1-bar returns over ``n >= 2`` bars."""
    src, steps = _resolve_source_and_int(source, n, min_val=2, param_name="n", op_name="ret_vol")
    return RetVolExpr(source=src, n=steps, log=log)


@overload
def std(n: int, /, *, ddof: int = 1) -> RollingStatExpr: ...
@overload
def std(source: Expr[float] = ..., *, n: int, ddof: int = 1) -> RollingStatExpr: ...
@overload
def std(source: Expr[float], n: int, *, ddof: int = 1) -> RollingStatExpr: ...
def std(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    ddof: int = 1,
) -> RollingStatExpr:
    """Rolling standard deviation over ``n`` bars (``ddof=1`` sample or ``ddof=0`` population)."""
    checked_ddof = _require_ddof(ddof, "std")
    min_w = 2 if checked_ddof == 1 else 1
    src, win = _resolve_source_and_int(source, n, min_val=min_w, param_name="n", op_name="std")
    return RollingStatExpr(source=src, op=RollingOp.STD, window=win, ddof=checked_ddof)


@overload
def median(n: int, /) -> RollingStatExpr: ...
@overload
def median(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def median(source: Expr[float], n: int) -> RollingStatExpr: ...
def median(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling median over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="median")
    return RollingStatExpr(source=src, op=RollingOp.MEDIAN, window=win)


@overload
def sum_(n: int, /) -> RollingStatExpr: ...
@overload
def sum_(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def sum_(source: Expr[float], n: int) -> RollingStatExpr: ...
def sum_(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling sum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="sum_")
    return RollingStatExpr(source=src, op=RollingOp.SUM, window=win)


@overload
def zscore(n: int, /) -> RollingStatExpr: ...
@overload
def zscore(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def zscore(source: Expr[float], n: int) -> RollingStatExpr: ...
def zscore(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling time-series z-score ``(x - sma(n)) / std(n)`` over ``n >= 2`` bars."""
    src, win = _resolve_source_and_int(source, n, min_val=2, param_name="n", op_name="zscore")
    return RollingStatExpr(source=src, op=RollingOp.ZSCORE, window=win)


@overload
def rolling_min(n: int, /) -> RollingStatExpr: ...
@overload
def rolling_min(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def rolling_min(source: Expr[float], n: int) -> RollingStatExpr: ...
def rolling_min(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling minimum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="rolling_min")
    return RollingStatExpr(source=src, op=RollingOp.MIN, window=win)


@overload
def rolling_max(n: int, /) -> RollingStatExpr: ...
@overload
def rolling_max(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def rolling_max(source: Expr[float], n: int) -> RollingStatExpr: ...
def rolling_max(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling maximum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="rolling_max")
    return RollingStatExpr(source=src, op=RollingOp.MAX, window=win)


lowest = rolling_min
highest = rolling_max


def rolling_beta(
    y: Expr[float],
    x: Expr[float] | float | int,
    window: int,
) -> RollingBetaExpr:
    """Rolling OLS slope ``Cov_n(y, x) / Var_n(x)`` over ``window >= 2`` bars."""
    y_expr = _require_float_expr(y, "rolling_beta")
    x_expr = _coerce_float_expr(x, "rolling_beta")
    win = _require_int_ge(window, 2, "window", "rolling_beta")
    return RollingBetaExpr(y=y_expr, x=x_expr, window=win)


def compute_bbands_width(upper: float, mid: float, lower: float) -> float:
    """Compute normalized decimal Bollinger BandWidth ``(upper - lower) / mid``."""
    if not (math.isfinite(upper) and math.isfinite(mid) and math.isfinite(lower)) or mid == 0.0:
        return math.nan
    return (upper - lower) / mid


# --- Standalone NaN-gated O(1) / Ring-Buffer Streaming Evaluators ---


@dataclass(frozen=True, slots=True)
class RingBuffer:
    """Pre-allocated contiguous ``float64`` circular buffer with O(1) push and lag access."""

    capacity: int
    _buf: np.ndarray = field(init=False, repr=False, compare=False)
    _state: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_int_ge(self.capacity, 1, "capacity", "RingBuffer")
        object.__setattr__(self, "_buf", np.full(self.capacity, np.nan, dtype=np.float64))
        # _state[0] = head (next write index), _state[1] = count
        object.__setattr__(self, "_state", np.zeros(2, dtype=np.int64))

    @property
    def count(self) -> int:
        """Number of valid elements currently stored (``0 <= count <= capacity``)."""
        return int(self._state[1])

    @property
    def full(self) -> bool:
        """Return ``True`` iff ``count == capacity``."""
        return int(self._state[1]) == self.capacity

    def push(self, value: float) -> float:
        """Push ``value`` in O(1), returning the evicted oldest value if full else ``NaN``."""
        head = int(self._state[0])
        cnt = int(self._state[1])
        evicted = float(self._buf[head]) if cnt == self.capacity else math.nan
        self._buf[head] = value
        self._state[0] = (head + 1) % self.capacity
        if cnt < self.capacity:
            self._state[1] = cnt + 1
        return evicted

    def oldest(self) -> float:
        """Return the oldest element in the buffer, or ``NaN`` if empty."""
        cnt = int(self._state[1])
        if cnt == 0:
            return math.nan
        if cnt < self.capacity:
            return float(self._buf[0])
        return float(self._buf[int(self._state[0])])

    def latest(self) -> float:
        """Return the most recently pushed element, or ``NaN`` if empty."""
        cnt = int(self._state[1])
        if cnt == 0:
            return math.nan
        idx = (int(self._state[0]) - 1) % self.capacity
        return float(self._buf[idx])

    def lag(self, steps: int) -> float:
        """Return element ``steps`` bars back (``0`` = latest), or ``NaN`` if unavailable."""
        cnt = int(self._state[1])
        if steps < 0 or steps >= cnt:
            return math.nan
        idx = (int(self._state[0]) - 1 - steps) % self.capacity
        return float(self._buf[idx])

    def to_array(self, out: np.ndarray | None = None) -> np.ndarray:
        """Extract stored values in chronological order ``oldest -> newest``."""
        cnt = int(self._state[1])
        if cnt == 0:
            return np.empty(0, dtype=np.float64)
        if cnt < self.capacity:
            if out is not None and out.shape == (cnt,):
                np.copyto(out, self._buf[:cnt])
                return out
            return self._buf[:cnt].copy()
        head = int(self._state[0])
        target = (
            out
            if (out is not None and out.shape == (self.capacity,))
            else np.empty(self.capacity, dtype=np.float64)
        )
        if head == 0:
            np.copyto(target, self._buf)
        else:
            first_len = self.capacity - head
            target[:first_len] = self._buf[head:]
            target[first_len:] = self._buf[:head]
        return target

    def reset(self) -> None:
        """Clear all stored elements and reset cursor state."""
        self._buf.fill(np.nan)
        self._state.fill(0)


class StreamingStatOp(Enum):
    """Streaming univariate operator kind handled by ``StreamingRollingStats``."""

    RET = "ret"
    RET_VOL = "ret_vol"
    STD = "std"
    ZSCORE = "zscore"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    SUM = "sum"


def _normalize_streaming_op(
    op: RollingOp | StreamingStatOp | StreamingOpLiteral,
) -> StreamingStatOp:
    if isinstance(op, StreamingStatOp):
        return op
    if isinstance(op, RollingOp):
        return StreamingStatOp(op.value)
    if isinstance(op, str):
        try:
            return StreamingStatOp(op)
        except ValueError as exc:
            raise InvalidExprError(f"Unsupported StreamingRollingStats op {op!r}.") from exc
    raise InvalidExprError(f"Unsupported StreamingRollingStats op {op!r}.")


@dataclass(frozen=True, slots=True)
class StreamingRollingStats:
    """NaN-gated streaming evaluator for ret, ret_vol, std, zscore, min, max, median, sum."""

    op: StreamingStatOp
    window: int
    log: bool = False
    ddof: int = 1
    _buf: RingBuffer = field(init=False, repr=False, compare=False)
    _scratch: np.ndarray = field(init=False, repr=False, compare=False)
    _fstate: np.ndarray = field(init=False, repr=False, compare=False)
    _istate: np.ndarray = field(init=False, repr=False, compare=False)
    _deque: deque[tuple[int, float]] = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        op: RollingOp | StreamingStatOp | StreamingOpLiteral,
        window: int,
        *,
        log: bool = False,
        ddof: int = 1,
    ) -> None:
        norm_op = _normalize_streaming_op(op)
        checked_ddof = _require_ddof(ddof, f"StreamingRollingStats({norm_op.value})")
        min_w = (
            2
            if (
                norm_op is StreamingStatOp.RET_VOL
                or (norm_op in (StreamingStatOp.STD, StreamingStatOp.ZSCORE) and checked_ddof == 1)
            )
            else 1
        )
        checked_win = _require_int_ge(
            window, min_w, "window", f"StreamingRollingStats({norm_op.value})"
        )
        checked_log = _require_bool_flag(log, "log", "StreamingRollingStats")
        object.__setattr__(self, "op", norm_op)
        object.__setattr__(self, "window", checked_win)
        object.__setattr__(self, "log", checked_log)
        object.__setattr__(self, "ddof", checked_ddof)
        object.__setattr__(self, "_buf", RingBuffer(checked_win))
        object.__setattr__(self, "_scratch", np.empty(checked_win, dtype=np.float64))
        # _fstate: [mean, m2, prev_price, last_value, prev_wx, peak_m2]
        object.__setattr__(
            self,
            "_fstate",
            np.array([0.0, 0.0, math.nan, math.nan, math.nan, 0.0], dtype=np.float64),
        )
        # _istate: [step_count, resync_counter, initialized, flat_run]
        object.__setattr__(self, "_istate", np.zeros(4, dtype=np.int64))
        object.__setattr__(self, "_deque", deque())

    @classmethod
    def for_ret(cls, n: int = 1, *, log: bool = False) -> StreamingRollingStats:
        """Create a streaming ``n``-bar simple or log return evaluator."""
        return cls(StreamingStatOp.RET, n, log=log)

    @classmethod
    def for_ret_vol(cls, n: int, *, log: bool = False) -> StreamingRollingStats:
        """Create a streaming ``n``-bar return volatility (``ddof=1``) evaluator."""
        return cls(StreamingStatOp.RET_VOL, n, log=log)

    @classmethod
    def for_stat(cls, op: RollingOp, window: int, *, ddof: int = 1) -> StreamingRollingStats:
        """Create a streaming ``std``, ``zscore``, ``min``, ``max``, or ``median`` evaluator."""
        return cls(op, window, ddof=ddof)

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingRollingStats:
        """Instantiate the matching ``StreamingRollingStats`` directly from an AST node."""
        match expr:
            case RetExpr(n=n, is_log=is_log):
                return cls(StreamingStatOp.RET, n, log=is_log)
            case RetVolExpr(n=n, is_log=is_log):
                return cls(StreamingStatOp.RET_VOL, n, log=is_log)
            case RollingStatExpr(op=op, window=win, ddof=ddof):
                return cls(op, win, ddof=ddof)
            case _:
                raise InvalidExprError(f"Unsupported AST node for StreamingRollingStats: {expr!r}.")

    @property
    def initialized(self) -> bool:
        return bool(self._istate[2])

    @property
    def value(self) -> float:
        return float(self._fstate[3])

    def _welford_push_and_std(self, x: float) -> tuple[bool, float, float]:
        """Push finite ``x`` into Welford ring buffer; return ``(ready, mean, sample_std)``."""
        win = self.window
        prev_wx = float(self._fstate[4])
        flat_run = int(self._istate[3]) + 1 if x == prev_wx else 1
        self._fstate[4] = x
        self._istate[3] = flat_run

        if not self._buf.full:
            self._buf.push(x)
            cnt = self._buf.count
            mean = float(self._fstate[0])
            delta = x - mean
            new_mean = mean + delta / cnt
            m2 = float(self._fstate[1]) + delta * (x - new_mean)
            self._fstate[0] = new_mean
            self._fstate[1] = m2
            self._fstate[5] = max(float(self._fstate[5]), m2)
            if cnt < win:
                return False, new_mean, math.nan
        else:
            old_x = self._buf.push(x)
            old_mean = float(self._fstate[0])
            dx = x - old_x
            new_mean = old_mean + dx / win
            m2 = float(self._fstate[1]) + dx * ((x - new_mean) + (old_x - old_mean))
            self._fstate[0] = new_mean
            self._fstate[1] = m2

        if flat_run >= win:
            self._fstate[0] = x
            self._fstate[1] = 0.0
            self._fstate[5] = 0.0
            self._istate[1] = 0
            return True, x, 0.0

        peak_m2 = max(float(self._fstate[5]), m2)
        self._fstate[5] = peak_m2
        resync_cnt = int(self._istate[1]) + 1
        resync_period = max(256, 4 * win)
        scale_guard = 1e-22 * max(1.0, new_mean * new_mean) * win
        if resync_cnt >= resync_period or m2 <= scale_guard or m2 <= 1e-10 * peak_m2:
            arr = self._buf.to_array(self._scratch)
            if bool(np.all(arr == arr[0])):
                new_mean = float(arr[0])
                m2 = 0.0
            else:
                new_mean = float(np.mean(arr))
                diff = arr - new_mean
                m2 = float(np.dot(diff, diff))
            self._fstate[0] = new_mean
            self._fstate[1] = m2
            self._fstate[5] = m2
            resync_cnt = 0
        self._istate[1] = resync_cnt

        denom = win - self.ddof
        var = max(0.0, m2) / denom if denom > 0 else 0.0
        return True, new_mean, math.sqrt(var)

    def _compute_return(self, curr: float, prev: float) -> float:
        if self.log:
            if curr <= 0.0 or prev <= 0.0:
                return math.nan
            return math.log(curr / prev)
        if prev == 0.0:
            return math.nan
        return curr / prev - 1.0

    def update(self, x: float) -> float:
        """Ingest one step value (NaN-gated) and return current indicator output."""
        if not math.isfinite(x):
            self._fstate[3] = math.nan
            return math.nan

        match self.op:
            case StreamingStatOp.RET:
                was_full = self._buf.full
                prev = self._buf.oldest() if was_full else math.nan
                self._buf.push(x)
                if not was_full:
                    self._fstate[3] = math.nan
                    return math.nan
                out = self._compute_return(x, prev)
                if math.isfinite(out):
                    self._istate[2] = 1
                self._fstate[3] = out
                return out

            case StreamingStatOp.SUM:
                evicted = self._buf.push(x)
                run_sum = float(self._fstate[0]) + x - (evicted if math.isfinite(evicted) else 0.0)
                self._fstate[0] = run_sum
                if not self._buf.full:
                    self._fstate[3] = math.nan
                    return math.nan
                resync_cnt = int(self._istate[1]) + 1
                if resync_cnt >= max(256, 4 * self.window):
                    run_sum = float(np.sum(self._buf.to_array(self._scratch)))
                    self._fstate[0] = run_sum
                    resync_cnt = 0
                self._istate[1] = resync_cnt
                self._istate[2] = 1
                self._fstate[3] = run_sum
                return run_sum

            case StreamingStatOp.RET_VOL:
                prev_px = float(self._fstate[2])
                self._fstate[2] = x
                if not math.isfinite(prev_px):
                    self._fstate[3] = math.nan
                    return math.nan
                r = self._compute_return(x, prev_px)
                if not math.isfinite(r):
                    self._fstate[3] = math.nan
                    return math.nan
                ready, _, s_std = self._welford_push_and_std(r)
                if not ready:
                    self._fstate[3] = math.nan
                    return math.nan
                self._istate[2] = 1
                self._fstate[3] = s_std
                return s_std

            case StreamingStatOp.STD:
                ready, _, s_std = self._welford_push_and_std(x)
                if not ready:
                    self._fstate[3] = math.nan
                    return math.nan
                self._istate[2] = 1
                self._fstate[3] = s_std
                return s_std

            case StreamingStatOp.ZSCORE:
                ready, mean, s_std = self._welford_push_and_std(x)
                if not ready:
                    self._fstate[3] = math.nan
                    return math.nan
                self._istate[2] = 1
                out = math.nan if s_std == 0.0 else (x - mean) / s_std
                self._fstate[3] = out
                return out

            case StreamingStatOp.MIN:
                step = int(self._istate[0])
                cutoff = step - self.window
                dq = self._deque
                while dq and dq[0][0] <= cutoff:
                    dq.popleft()
                while dq and dq[-1][1] >= x:
                    dq.pop()
                dq.append((step, x))
                step += 1
                self._istate[0] = step
                if step < self.window:
                    self._fstate[3] = math.nan
                    return math.nan
                self._istate[2] = 1
                out = dq[0][1]
                self._fstate[3] = out
                return out

            case StreamingStatOp.MEDIAN:
                self._buf.push(x)
                if not self._buf.full:
                    self._fstate[3] = math.nan
                    return math.nan
                arr = self._buf.to_array(self._scratch)
                mid = self.window // 2
                if self.window % 2 == 1:
                    arr.partition(mid)
                    out = float(arr[mid])
                else:
                    arr.partition((mid - 1, mid))
                    out = 0.5 * (float(arr[mid - 1]) + float(arr[mid]))
                self._istate[2] = 1
                self._fstate[3] = out
                return out

            case StreamingStatOp.MAX:
                step = int(self._istate[0])
                cutoff = step - self.window
                dq = self._deque
                while dq and dq[0][0] <= cutoff:
                    dq.popleft()
                while dq and dq[-1][1] <= x:
                    dq.pop()
                dq.append((step, x))
                step += 1
                self._istate[0] = step
                if step < self.window:
                    self._fstate[3] = math.nan
                    return math.nan
                self._istate[2] = 1
                out = dq[0][1]
                self._fstate[3] = out
                return out

    def reset(self) -> None:
        """Reset all streaming buffers and running accumulators."""
        self._buf.reset()
        self._fstate[:] = [0.0, 0.0, math.nan, math.nan, math.nan, 0.0]
        self._istate.fill(0)
        self._deque.clear()


@dataclass(frozen=True, slots=True)
class StreamingRollingBeta:
    """NaN-gated O(1) bivariate Welford streaming evaluator for ``Cov_n(y, x) / Var_n(x)``."""

    window: int
    _buf_y: RingBuffer = field(init=False, repr=False, compare=False)
    _buf_x: RingBuffer = field(init=False, repr=False, compare=False)
    _scratch_y: np.ndarray = field(init=False, repr=False, compare=False)
    _scratch_x: np.ndarray = field(init=False, repr=False, compare=False)
    _fstate: np.ndarray = field(init=False, repr=False, compare=False)
    _istate: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_int_ge(self.window, 2, "window", "StreamingRollingBeta")
        object.__setattr__(self, "_buf_y", RingBuffer(self.window))
        object.__setattr__(self, "_buf_x", RingBuffer(self.window))
        object.__setattr__(self, "_scratch_y", np.empty(self.window, dtype=np.float64))
        object.__setattr__(self, "_scratch_x", np.empty(self.window, dtype=np.float64))
        # _fstate: [mean_y, mean_x, m2_x, cov_xy, last_value, prev_x, peak_m2_x]
        object.__setattr__(
            self,
            "_fstate",
            np.array([0.0, 0.0, 0.0, 0.0, math.nan, math.nan, 0.0], dtype=np.float64),
        )
        # _istate: [resync_counter, initialized, flat_run_x]
        object.__setattr__(self, "_istate", np.zeros(3, dtype=np.int64))

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingRollingBeta:
        """Instantiate from a ``RollingBetaExpr`` AST node."""
        if not isinstance(expr, RollingBetaExpr):
            raise InvalidExprError(f"Expected RollingBetaExpr, got {expr!r}.")
        return cls(window=expr.window)

    @property
    def initialized(self) -> bool:
        return bool(self._istate[1])

    @property
    def value(self) -> float:
        return float(self._fstate[4])

    def update(self, y: float, x: float) -> float:
        """Ingest synchronized ``(y, x)`` pair (NaN-gated) and return OLS beta."""
        if not (math.isfinite(y) and math.isfinite(x)):
            self._fstate[4] = math.nan
            return math.nan

        win = self.window
        prev_x = float(self._fstate[5])
        flat_run_x = int(self._istate[2]) + 1 if x == prev_x else 1
        self._fstate[5] = x
        self._istate[2] = flat_run_x

        if not self._buf_x.full:
            self._buf_y.push(y)
            self._buf_x.push(x)
            cnt = self._buf_x.count
            mean_y = float(self._fstate[0])
            mean_x = float(self._fstate[1])
            dx = x - mean_x
            new_mean_x = mean_x + dx / cnt
            dy = y - mean_y
            new_mean_y = mean_y + dy / cnt
            m2_x = float(self._fstate[2]) + dx * (x - new_mean_x)
            cov_xy = float(self._fstate[3]) + dx * (y - new_mean_y)
            self._fstate[0] = new_mean_y
            self._fstate[1] = new_mean_x
            self._fstate[2] = m2_x
            self._fstate[3] = cov_xy
            self._fstate[6] = max(float(self._fstate[6]), m2_x)
            if cnt < win:
                self._fstate[4] = math.nan
                return math.nan
        else:
            old_y = self._buf_y.push(y)
            old_x = self._buf_x.push(x)
            old_mean_y = float(self._fstate[0])
            old_mean_x = float(self._fstate[1])
            u_n = x - old_mean_x
            u_o = old_x - old_mean_x
            v_n = y - old_mean_y
            v_o = old_y - old_mean_y
            du = u_n - u_o
            dv = v_n - v_o
            new_mean_x = old_mean_x + du / win
            new_mean_y = old_mean_y + dv / win
            m2_x = float(self._fstate[2]) + (u_n * u_n - u_o * u_o) - (du * du) / win
            cov_xy = float(self._fstate[3]) + (u_n * v_n - u_o * v_o) - (du * dv) / win
            self._fstate[0] = new_mean_y
            self._fstate[1] = new_mean_x
            self._fstate[2] = m2_x
            self._fstate[3] = cov_xy

        if flat_run_x >= win:
            self._fstate[1] = x
            self._fstate[2] = 0.0
            self._fstate[3] = 0.0
            self._fstate[4] = math.nan
            self._fstate[6] = 0.0
            self._istate[0] = 0
            self._istate[1] = 1
            return math.nan

        peak_m2_x = max(float(self._fstate[6]), m2_x)
        self._fstate[6] = peak_m2_x
        resync_cnt = int(self._istate[0]) + 1
        resync_period = max(256, 4 * win)
        scale_guard = 1e-22 * max(1.0, new_mean_x * new_mean_x) * win
        if resync_cnt >= resync_period or m2_x <= scale_guard or m2_x <= 1e-10 * peak_m2_x:
            arr_x = self._buf_x.to_array(self._scratch_x)
            arr_y = self._buf_y.to_array(self._scratch_y)
            if bool(np.all(arr_x == arr_x[0])):
                new_mean_x = float(arr_x[0])
                new_mean_y = float(np.mean(arr_y))
                m2_x = 0.0
                cov_xy = 0.0
            else:
                new_mean_x = float(np.mean(arr_x))
                new_mean_y = float(np.mean(arr_y))
                dx_arr = arr_x - new_mean_x
                dy_arr = arr_y - new_mean_y
                m2_x = float(np.dot(dx_arr, dx_arr))
                cov_xy = float(np.dot(dx_arr, dy_arr))
            self._fstate[0] = new_mean_y
            self._fstate[1] = new_mean_x
            self._fstate[2] = m2_x
            self._fstate[3] = cov_xy
            self._fstate[6] = m2_x
            resync_cnt = 0
        self._istate[0] = resync_cnt
        self._istate[1] = 1

        out = math.nan if m2_x <= 0.0 else cov_xy / m2_x
        self._fstate[4] = out
        return out

    def reset(self) -> None:
        """Reset streaming buffers and bivariate accumulators."""
        self._buf_y.reset()
        self._buf_x.reset()
        self._fstate[:] = [0.0, 0.0, 0.0, 0.0, math.nan, math.nan, 0.0]
        self._istate.fill(0)


@dataclass(frozen=True, slots=True)
class StreamingAdx:
    """NaN-gated O(1) Wilder Average Directional Index evaluator (0..100 scale)."""

    period: int = 14
    _fstate: np.ndarray = field(init=False, repr=False, compare=False)
    _istate: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_int_ge(self.period, 1, "period", "StreamingAdx")
        # _fstate:
        # [0]=prev_h, [1]=prev_l, [2]=prev_c,
        # [3]=tr_smooth, [4]=plus_dm_smooth, [5]=minus_dm_smooth,
        # [6]=dx_sum, [7]=adx_val, [8]=plus_di, [9]=minus_di
        object.__setattr__(
            self,
            "_fstate",
            np.array(
                [math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0, math.nan, math.nan, math.nan],
                dtype=np.float64,
            ),
        )
        # _istate: [valid_bar_count, initialized]
        object.__setattr__(self, "_istate", np.zeros(2, dtype=np.int64))

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingAdx:
        """Instantiate from an ``AdxExpr`` AST node."""
        if not isinstance(expr, AdxExpr):
            raise InvalidExprError(f"Expected AdxExpr, got {expr!r}.")
        return cls(period=expr.period)

    @property
    def initialized(self) -> bool:
        return bool(self._istate[1])

    @property
    def value(self) -> float:
        return float(self._fstate[7])

    @property
    def plus_di(self) -> float:
        return float(self._fstate[8])

    @property
    def minus_di(self) -> float:
        return float(self._fstate[9])

    def update(self, high_px: float, low_px: float, close_px: float) -> float:
        """Ingest one OHLC bar (NaN-gated) and return Wilder ADX (``NaN`` during warmup)."""
        if not (math.isfinite(high_px) and math.isfinite(low_px) and math.isfinite(close_px)):
            return math.nan

        cnt = int(self._istate[0])
        p = self.period

        if cnt == 0:
            self._fstate[0] = high_px
            self._fstate[1] = low_px
            self._fstate[2] = close_px
            self._istate[0] = 1
            return math.nan

        prev_h = float(self._fstate[0])
        prev_l = float(self._fstate[1])
        prev_c = float(self._fstate[2])
        self._fstate[0] = high_px
        self._fstate[1] = low_px
        self._fstate[2] = close_px

        up_move = high_px - prev_h
        down_move = prev_l - low_px
        plus_dm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        tr = max(high_px - low_px, abs(high_px - prev_c), abs(low_px - prev_c))

        transitions = cnt
        cnt += 1
        self._istate[0] = cnt

        if transitions <= p:
            tr_s = float(self._fstate[3]) + tr
            pdm_s = float(self._fstate[4]) + plus_dm
            mdm_s = float(self._fstate[5]) + minus_dm
            self._fstate[3] = tr_s
            self._fstate[4] = pdm_s
            self._fstate[5] = mdm_s
            if transitions < p:
                return math.nan
        else:
            prev_tr = float(self._fstate[3])
            prev_pdm = float(self._fstate[4])
            prev_mdm = float(self._fstate[5])
            tr_s = prev_tr - (prev_tr / p) + tr
            pdm_s = prev_pdm - (prev_pdm / p) + plus_dm
            mdm_s = prev_mdm - (prev_mdm / p) + minus_dm
            self._fstate[3] = tr_s
            self._fstate[4] = pdm_s
            self._fstate[5] = mdm_s

        if tr_s <= 0.0:
            pdi = 0.0
            mdi = 0.0
        else:
            pdi = min(100.0, max(0.0, 100.0 * (pdm_s / tr_s)))
            mdi = min(100.0, max(0.0, 100.0 * (mdm_s / tr_s)))
        self._fstate[8] = pdi
        self._fstate[9] = mdi

        dm_sum = pdm_s + mdm_s
        dx = 0.0 if dm_sum <= 0.0 else min(100.0, max(0.0, 100.0 * abs(pdm_s - mdm_s) / dm_sum))

        dx_count = transitions - p + 1
        if dx_count < p:
            self._fstate[6] = float(self._fstate[6]) + dx
            return math.nan
        if dx_count == p:
            adx_val = min(100.0, max(0.0, (float(self._fstate[6]) + dx) / p))
            self._fstate[7] = adx_val
            self._istate[1] = 1
            return adx_val

        prev_adx = float(self._fstate[7])
        adx_val = min(100.0, max(0.0, ((prev_adx * (p - 1)) + dx) / p))
        self._fstate[7] = adx_val
        return adx_val

    def reset(self) -> None:
        """Reset all Wilder smoothing accumulators."""
        self._fstate[:] = [
            math.nan,
            math.nan,
            math.nan,
            0.0,
            0.0,
            0.0,
            0.0,
            math.nan,
            math.nan,
            math.nan,
        ]
        self._istate.fill(0)


@dataclass(frozen=True, slots=True)
class StreamingUdf:
    """NaN-gated ring-buffer streaming evaluator for ``@indicator`` user-defined functions."""

    fn: Callable[..., float]
    num_inputs: int
    window: int
    warmup: int
    params: tuple[tuple[str, Any], ...] = ()
    min_periods: int | None = None
    _buffers: tuple[RingBuffer, ...] = field(init=False, repr=False, compare=False)
    _slices: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _views: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _kwargs: dict[str, Any] = field(init=False, repr=False, compare=False)
    _istate: np.ndarray = field(init=False, repr=False, compare=False)
    _fstate: np.ndarray = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        fn: Callable[..., float],
        num_inputs: int,
        window: int,
        warmup: int | None = None,
        params: Mapping[str, Any] | tuple[tuple[str, Any], ...] = (),
        *,
        min_periods: int | None = None,
    ) -> None:
        if not callable(fn):
            raise InvalidExprError(f"StreamingUdf fn must be callable, got {fn!r}.")
        checked_inputs = _require_int_ge(num_inputs, 1, "num_inputs", "StreamingUdf")
        checked_win = _require_int_ge(window, 1, "window", "StreamingUdf")
        checked_mp: int | None = None
        if min_periods is None:
            checked_warm = (
                checked_win
                if warmup is None
                else _require_int_ge(warmup, 1, "warmup", "StreamingUdf")
            )
            if checked_warm < checked_win:
                raise InvalidExprError(
                    f"StreamingUdf warmup ({checked_warm}) must be >= window ({checked_win})."
                )
        else:
            checked_mp = _require_int_ge(min_periods, 1, "min_periods", "StreamingUdf")
            if checked_mp > checked_win:
                raise InvalidExprError(
                    f"StreamingUdf min_periods ({checked_mp}) must be <= window ({checked_win})."
                )
            if warmup is None:
                checked_warm = checked_mp
            else:
                explicit_warm = _require_int_ge(warmup, 1, "warmup", "StreamingUdf")
                checked_warm = max(checked_mp, explicit_warm)
        params_tup = tuple(params.items()) if isinstance(params, Mapping) else tuple(params)
        kwargs_dict = dict(params_tup)
        buffers = tuple(RingBuffer(checked_win) for _ in range(checked_inputs))
        slices = tuple(np.empty(checked_win, dtype=np.float64) for _ in range(checked_inputs))
        views: list[np.ndarray] = []
        for s in slices:
            v = s.view()
            v.flags.writeable = False
            views.append(v)

        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "num_inputs", checked_inputs)
        object.__setattr__(self, "window", checked_win)
        object.__setattr__(self, "warmup", checked_warm)
        object.__setattr__(self, "params", params_tup)
        object.__setattr__(self, "min_periods", checked_mp)
        object.__setattr__(self, "_buffers", buffers)
        object.__setattr__(self, "_slices", slices)
        object.__setattr__(self, "_views", tuple(views))
        object.__setattr__(self, "_kwargs", kwargs_dict)
        object.__setattr__(self, "_istate", np.zeros(1, dtype=np.int64))
        object.__setattr__(self, "_fstate", np.array([math.nan], dtype=np.float64))

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingUdf:
        """Instantiate directly from a ``UdfExpr`` AST node."""
        if not isinstance(expr, UdfExpr):
            raise InvalidExprError(f"Expected UdfExpr, got {expr!r}.")
        return cls(
            fn=expr.fn,
            num_inputs=len(expr.inputs),
            window=expr.window,
            warmup=expr.warmup,
            params=expr.params,
            min_periods=expr.min_periods,
        )

    @property
    def valid_count(self) -> int:
        return int(self._istate[0])

    @property
    def initialized(self) -> bool:
        return int(self._istate[0]) >= self.warmup

    @property
    def value(self) -> float:
        return float(self._fstate[0])

    def update(self, *values: float) -> float:
        """Ingest one synchronized tuple of input values (NaN-gated) and evaluate ``fn``."""
        if len(values) != self.num_inputs:
            raise InvalidExprError(
                f"StreamingUdf expected {self.num_inputs} input values, got {len(values)}."
            )
        if not all(math.isfinite(v) for v in values):
            self._fstate[0] = math.nan
            return math.nan

        for buf, val in zip(self._buffers, values, strict=True):
            buf.push(val)

        cnt = int(self._istate[0]) + 1
        self._istate[0] = cnt
        if cnt < self.warmup:
            self._fstate[0] = math.nan
            return math.nan

        eff_len = self._buffers[0].count
        if eff_len < self.window:
            for buf, scratch in zip(self._buffers, self._slices, strict=True):
                buf.to_array(scratch[:eff_len])
            views = tuple(v[:eff_len] for v in self._views)
        else:
            for buf, scratch in zip(self._buffers, self._slices, strict=True):
                buf.to_array(scratch)
            views = self._views

        raw = float(self.fn(*views, **self._kwargs))
        out = raw if math.isfinite(raw) else math.nan
        self._fstate[0] = out
        return out

    def save_state(self) -> dict[str, Any]:
        """Serialize ring buffers, valid counter, and last output into JSON-safe state."""
        last_val = float(self._fstate[0])
        return {
            "valid_count": int(self._istate[0]),
            "last_value": last_val if math.isfinite(last_val) else None,
            "buffers": [buf.to_array().tolist() for buf in self._buffers],
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore ring buffers, valid counter, and last output from serialized state."""
        self.reset()
        raw_bufs = state.get("buffers")
        if isinstance(raw_bufs, list) and len(raw_bufs) == len(self._buffers):
            for buf, items in zip(self._buffers, raw_bufs, strict=True):
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, int | float) and not isinstance(item, bool):
                            fval = float(item)
                            if math.isfinite(fval):
                                buf.push(fval)
        raw_cnt = state.get("valid_count")
        if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 0:
            self._istate[0] = raw_cnt
        else:
            self._istate[0] = self._buffers[0].count if self._buffers else 0
        raw_last = state.get("last_value")
        if isinstance(raw_last, int | float) and not isinstance(raw_last, bool):
            fval = float(raw_last)
            self._fstate[0] = fval if math.isfinite(fval) else math.nan
        else:
            self._fstate[0] = math.nan

    def reset(self) -> None:
        """Reset all input ring buffers and warmup counter."""
        for buf in self._buffers:
            buf.reset()
        self._istate.fill(0)
        self._fstate[0] = math.nan


@dataclass(frozen=True, slots=True)
class StreamingEwma:
    """NaN-gated O(1) exact exponentially weighted moving average evaluator."""

    alpha: float
    min_periods: int = 1
    _fstate: np.ndarray = field(init=False, repr=False, compare=False)
    _istate: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        a = _require_positive_finite_float(self.alpha, "alpha", "StreamingEwma")
        if a > 1.0:
            raise InvalidExprError(f"StreamingEwma.alpha must be in (0.0, 1.0], got {a}.")
        object.__setattr__(self, "alpha", a)
        _require_int_ge(self.min_periods, 1, "min_periods", "StreamingEwma")
        object.__setattr__(self, "_fstate", np.array([math.nan, math.nan], dtype=np.float64))
        object.__setattr__(self, "_istate", np.zeros(2, dtype=np.int64))

    @property
    def initialized(self) -> bool:
        return bool(self._istate[1])

    @property
    def value(self) -> float:
        return float(self._fstate[1])

    def update(self, x: float) -> float:
        """Ingest one finite value (NaN-gated) and return exact EWMA."""
        if not math.isfinite(x):
            self._fstate[1] = math.nan
            return math.nan
        cnt = int(self._istate[0]) + 1
        self._istate[0] = cnt
        prev = float(self._fstate[0])
        ewm = x if not math.isfinite(prev) else (self.alpha * x + (1.0 - self.alpha) * prev)
        self._fstate[0] = ewm
        if cnt < self.min_periods:
            self._fstate[1] = math.nan
            return math.nan
        self._istate[1] = 1
        self._fstate[1] = ewm
        return ewm

    def reset(self) -> None:
        """Reset EWMA accumulator."""
        self._fstate[:] = [math.nan, math.nan]
        self._istate.fill(0)


@dataclass(frozen=True, slots=True)
class StreamingBBands:
    """NaN-gated O(1) Bollinger Bands evaluator used when ``ddof=1`` (sample std)."""

    period: int = 20
    k: float = 2.0
    ddof: int = 1
    ma: BBandsMaLiteral = "sma"
    _stats: StreamingRollingStats = field(init=False, repr=False, compare=False)
    _ema: StreamingEwma | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_int_ge(self.period, 1, "period", "StreamingBBands")
        _require_positive_finite_float(self.k, "k", "StreamingBBands")
        _require_ddof(self.ddof, "StreamingBBands")
        if self.ma not in ("sma", "ema"):
            raise InvalidExprError(f"StreamingBBands.ma must be 'sma' or 'ema', got {self.ma!r}.")
        min_w = 2 if self.ddof == 1 else 1
        if self.period < min_w:
            object.__setattr__(self, "_stats", StreamingRollingStats(RollingOp.STD, 1, ddof=0))
        else:
            object.__setattr__(
                self, "_stats", StreamingRollingStats(RollingOp.STD, self.period, ddof=self.ddof)
            )
        if self.ma == "ema":
            object.__setattr__(
                self,
                "_ema",
                StreamingEwma(alpha=2.0 / (self.period + 1.0), min_periods=self.period),
            )
        else:
            object.__setattr__(self, "_ema", None)

    @property
    def initialized(self) -> bool:
        return self._stats.initialized

    def update(self, x: float) -> tuple[float, float, float, float]:
        """Ingest one finite value (NaN-gated) and return ``(upper, mid, lower, width)``."""
        if not math.isfinite(x):
            return math.nan, math.nan, math.nan, math.nan
        ema_val = self._ema.update(x) if self._ema is not None else math.nan
        ready, mean, sd = self._stats._welford_push_and_std(x)
        if not ready:
            return math.nan, math.nan, math.nan, math.nan
        self._stats._istate[2] = 1
        mid = ema_val if self._ema is not None else mean
        if self.period == 1:
            sd = 0.0
        upper = mid + self.k * sd
        lower = mid - self.k * sd
        width = compute_bbands_width(upper, mid, lower)
        return upper, mid, lower, width

    def reset(self) -> None:
        """Reset underlying Welford ring buffer (and EMA if configured)."""
        self._stats.reset()
        if self._ema is not None:
            self._ema.reset()


# --- Expr method registration ---


def _method_sma(self_expr: Expr[float], period: int) -> SmaExpr:
    return SmaExpr(source=self_expr, period=period)


def _method_ema(self_expr: Expr[float], period: int) -> EmaExpr:
    return EmaExpr(source=self_expr, period=period)


def _method_ewma(
    self_expr: Expr[float],
    *,
    alpha: float | None = None,
    span: float | None = None,
    halflife: float | None = None,
    com: float | None = None,
    min_periods: int = 1,
) -> EwmaExpr:
    return ewma(
        self_expr, alpha=alpha, span=span, halflife=halflife, com=com, min_periods=min_periods
    )


def _method_rma(self_expr: Expr[float], period: int) -> RmaExpr:
    return RmaExpr(source=self_expr, period=period)


def _method_wma(self_expr: Expr[float], period: int) -> WmaExpr:
    return WmaExpr(source=self_expr, period=period)


def _method_dema(self_expr: Expr[float], period: int) -> DemaExpr:
    return DemaExpr(source=self_expr, period=period)


def _method_hma(self_expr: Expr[float], period: int) -> HmaExpr:
    return HmaExpr(source=self_expr, period=period)


def _method_kama(
    self_expr: Expr[float],
    period: int = 10,
    fast_period: int = 2,
    slow_period: int = 30,
) -> KamaExpr:
    return KamaExpr(
        source=self_expr, period=period, fast_period=fast_period, slow_period=slow_period
    )


def _method_vwma(self_expr: Expr[float], period: int) -> Expr[float]:
    return vwma(self_expr, period)


def _method_rsi(self_expr: Expr[float], period: int = 14) -> RsiExpr:
    return RsiExpr(source=self_expr, period=period)


def _method_ret(self_expr: Expr[float], n: int = 1, *, log: bool = False) -> RetExpr:
    return RetExpr(source=self_expr, n=n, log=log)


def _method_ret_vol(self_expr: Expr[float], n: int, *, log: bool = False) -> RetVolExpr:
    return RetVolExpr(source=self_expr, n=n, log=log)


def _method_std(self_expr: Expr[float], n: int, *, ddof: int = 1) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.STD, window=n, ddof=ddof)


def _method_median(self_expr: Expr[float], n: int) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.MEDIAN, window=n)


def _method_sum(self_expr: Expr[float], n: int) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.SUM, window=n)


def _method_zscore(self_expr: Expr[float], n: int) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.ZSCORE, window=n)


def _method_min(self_expr: Expr[float], n: int) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.MIN, window=n)


def _method_max(self_expr: Expr[float], n: int) -> RollingStatExpr:
    return RollingStatExpr(source=self_expr, op=RollingOp.MAX, window=n)


def _method_rolling_beta(
    self_expr: Expr[float],
    other: Expr[float] | float | int,
    n: int,
) -> RollingBetaExpr:
    return rolling_beta(self_expr, other, n)


def _method_bbands(
    self_expr: Expr[float],
    period: int = 20,
    k: float = 2.0,
    *,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput:
    return bbands(self_expr, period, k, ddof=ddof, ma=ma)


def _method_macd(
    self_expr: Expr[float],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> MacdOutput:
    return macd(self_expr, fast_period, slow_period, signal_period)


register_ta_methods(
    {
        "sma": _method_sma,
        "ema": _method_ema,
        "ewma": _method_ewma,
        "rma": _method_rma,
        "wma": _method_wma,
        "dema": _method_dema,
        "hma": _method_hma,
        "kama": _method_kama,
        "vwma": _method_vwma,
        "rsi": _method_rsi,
        "ret": _method_ret,
        "ret_vol": _method_ret_vol,
        "std": _method_std,
        "median": _method_median,
        "sum": _method_sum,
        "zscore": _method_zscore,
        "min": _method_min,
        "max": _method_max,
        "rolling_beta": _method_rolling_beta,
        "bbands": _method_bbands,
        "macd": _method_macd,
    }
)


__all__ = [
    "AdxExpr",
    "AtrExpr",
    "AtrMethodLiteral",
    "BBandsMaLiteral",
    "BBandsNode",
    "BBandsOutput",
    "DemaExpr",
    "DonchianNode",
    "DonchianOutput",
    "EmaExpr",
    "EwmaExpr",
    "HmaExpr",
    "KamaExpr",
    "KeltnerNode",
    "KeltnerOutput",
    "MacdNode",
    "MacdOutput",
    "MultiOutputRoot",
    "OutputFieldExpr",
    "RetExpr",
    "RetVolExpr",
    "RingBuffer",
    "RmaExpr",
    "RollingBetaExpr",
    "RollingOp",
    "RollingStatExpr",
    "RsiExpr",
    "SmaExpr",
    "StochNode",
    "StochOutput",
    "StreamingAdx",
    "StreamingBBands",
    "StreamingEwma",
    "StreamingOpLiteral",
    "StreamingRollingBeta",
    "StreamingRollingStats",
    "StreamingStatOp",
    "StreamingUdf",
    "UdfExpr",
    "UdfIndicator",
    "WindowSpec",
    "WmaExpr",
    "adx",
    "atr",
    "bbands",
    "close",
    "compute_bbands_width",
    "dema",
    "donchian",
    "ema",
    "ewma",
    "high",
    "highest",
    "hma",
    "indicator",
    "kama",
    "keltner",
    "low",
    "lowest",
    "macd",
    "median",
    "open_",
    "ret",
    "ret_vol",
    "rma",
    "rolling_beta",
    "rolling_max",
    "rolling_min",
    "rsi",
    "sma",
    "sma_atr",
    "std",
    "stoch",
    "sum_",
    "volume",
    "vwma",
    "wma",
    "zscore",
]
