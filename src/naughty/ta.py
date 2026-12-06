"""Technical analysis AST nodes, multi-output CSE structs, UDFs, and streaming evaluators."""

from __future__ import annotations

import inspect
import math
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Literal, NamedTuple, cast, overload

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
    volume,
)
from naughty.expr import (
    _require_bool_flag as _expr_require_bool_flag,
)
from naughty.expr import (
    _require_float_expr as _expr_require_float_expr,
)
from naughty.expr import (
    _require_int_ge as _expr_require_int_ge,
)
from naughty.expr import (
    _require_positive_finite_float as _expr_require_positive_finite_float,
)

type WindowSpec = int | str | Callable[..., int]
type AtrMethodLiteral = Literal["wilder", "sma", "ema"]
type BBandsMaLiteral = Literal["sma", "ema"]
type StreamingOpLiteral = Literal["ret", "ret_vol", "std", "zscore", "min", "max", "median", "sum"]

_UNSET: Any = object()


# --- Validation helpers ---


def _require_float_expr(val: object, op_name: str) -> Expr[float]:
    return _expr_require_float_expr(val, op_name)


def _coerce_float_expr(val: object, op_name: str) -> Expr[float]:
    if isinstance(val, Expr):
        return _require_float_expr(val, op_name)
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(
            f"{op_name} requires Expr[float], float, or int (not bool), got {val!r}."
        )
    return as_expr(float(val))


def _require_int_ge(val: object, min_val: int, param_name: str, op_name: str) -> int:
    return _expr_require_int_ge(val, f"{op_name} parameter {param_name!r}", min_val)


def _require_bool_flag(val: object, param_name: str, op_name: str) -> bool:
    return _expr_require_bool_flag(val, f"{op_name} parameter {param_name!r}")


def _require_ddof(val: object, op_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
        raise InvalidExprError(f"{op_name} parameter 'ddof' must be 0 or 1, got {val!r}.")
    return val


def _require_positive_finite_float(val: object, param_name: str, op_name: str) -> float:
    return _expr_require_positive_finite_float(val, f"{op_name} parameter {param_name!r}")


def _validate_ohlc(h: Expr[float], l_: Expr[float], c: Expr[float], name: str) -> None:
    _require_float_expr(h, f"{name}.high")
    _require_float_expr(l_, f"{name}.low")
    _require_float_expr(c, f"{name}.close")


def _bind_if_single_symbol(leaf: BarField, ref_expr: Expr[Any]) -> Expr[float]:
    if not ref_expr.has_unbound_leaves():
        syms = ref_expr.referenced_symbols()
        if len(syms) == 1:
            return leaf.on(next(iter(syms)))
    return leaf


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
class _FloatTaExpr(Expr[float]):
    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT


@dataclass(frozen=True, slots=True)
class _SinglePeriodTaExpr(_FloatTaExpr):
    _min_period: ClassVar[int] = 1
    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        name = type(self).__name__
        _require_float_expr(self.source, name)
        _require_int_ge(self.period, self._min_period, "period", name)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True)
class SmaExpr(_SinglePeriodTaExpr):
    """Simple Moving Average AST node over ``period >= 1`` bars."""


@dataclass(frozen=True, slots=True)
class EmaExpr(_SinglePeriodTaExpr):
    """Exponential Moving Average AST node over ``period >= 1`` bars."""


@dataclass(frozen=True, slots=True)
class RmaExpr(_SinglePeriodTaExpr):
    """Wilder's Moving Average (RMA) AST node backed by Nautilus Rust ``WilderMovingAverage``."""


@dataclass(frozen=True, slots=True)
class WmaExpr(_SinglePeriodTaExpr):
    """Weighted Moving Average AST node backed by Nautilus Rust ``WeightedMovingAverage``."""


@dataclass(frozen=True, slots=True)
class DemaExpr(_SinglePeriodTaExpr):
    """Double Exponential Moving Average backed by Rust ``DoubleExponentialMovingAverage``."""


@dataclass(frozen=True, slots=True)
class HmaExpr(_SinglePeriodTaExpr):
    """Hull Moving Average backed by Nautilus Rust ``HullMovingAverage``."""

    _min_period: ClassVar[int] = 2


@dataclass(frozen=True, slots=True)
class KamaExpr(_FloatTaExpr):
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

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True)
class EwmaExpr(_FloatTaExpr):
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

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.min_periods


@dataclass(frozen=True, slots=True)
class RsiExpr(_SinglePeriodTaExpr):
    """Relative Strength Index (0..100 scale) AST node over ``period >= 1`` bars."""


# --- OHLC implicit-scope TA AST nodes ---


@dataclass(frozen=True, slots=True)
class AtrExpr(_FloatTaExpr):
    """Average True Range AST node bound to ``(high, low, close)`` of enclosing scope."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 14
    method: AtrMethodLiteral = "wilder"

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "AtrExpr")
        _require_int_ge(self.period, 1, "period", "AtrExpr")
        if self.method not in ("wilder", "sma", "ema"):
            raise InvalidExprError(
                f"AtrExpr.method must be 'wilder', 'sma', or 'ema', got {self.method!r}."
            )

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        return _shared_ohlc_symbol(self.high, self.low, self.close)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True)
class AdxExpr(_FloatTaExpr):
    """Wilder Average Directional Index (0..100 scale) AST node (``warmup = period * 2``)."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 14

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "AdxExpr")
        _require_int_ge(self.period, 1, "period", "AdxExpr")

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        return _shared_ohlc_symbol(self.high, self.low, self.close)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period * 2


# --- Multi-output CSE root nodes & OutputFieldExpr ---


@dataclass(frozen=True, slots=True)
class MultiOutputRoot(_FloatTaExpr):
    """Abstract shared CSE core node backing multi-output indicator structs."""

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
        object.__setattr__(self, "k", _require_positive_finite_float(self.k, "k", "BBandsNode"))
        _require_ddof(self.ddof, "BBandsNode")
        if self.ma not in ("sma", "ema"):
            raise InvalidExprError(f"BBandsNode.ma must be 'sma' or 'ema', got {self.ma!r}.")

    def output_fields(self) -> tuple[str, ...]:
        return ("upper", "mid", "lower", "width")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True)
class KeltnerNode(MultiOutputRoot):
    """Shared CSE core node for Keltner Channel backed by Rust ``KeltnerChannel``."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period: int = 20
    mult: float = 2.0

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "KeltnerNode")
        _require_int_ge(self.period, 1, "period", "KeltnerNode")
        object.__setattr__(
            self, "mult", _require_positive_finite_float(self.mult, "mult", "KeltnerNode")
        )

    def output_fields(self) -> tuple[str, ...]:
        return ("middle", "upper", "lower")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)

    def intrinsic_warmup(self) -> int:
        return self.period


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


@dataclass(frozen=True, slots=True)
class StochNode(MultiOutputRoot):
    """Shared CSE core node for Stochastic ``(k, d)`` (``warmup = period_k + period_d - 1``)."""

    high: Expr[float]
    low: Expr[float]
    close: Expr[float]
    period_k: int = 14
    period_d: int = 3

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "StochNode")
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


@dataclass(frozen=True, slots=True)
class OutputFieldExpr(_FloatTaExpr):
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

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.root,)


def _rebind_multi_output_fields(
    exprs: tuple[Expr[float], ...],
    symbol: str,
) -> tuple[Expr[float], ...]:
    """Rebind multi-output struct fields to ``symbol`` while preserving shared CSE roots."""
    tf_name: str | None = None
    inner = exprs
    if all(isinstance(expr, TimeframeExpr) for expr in exprs):
        tf_exprs = cast("tuple[TimeframeExpr[float], ...]", exprs)
        if len({e.timeframe for e in tf_exprs}) == 1:
            tf_name = tf_exprs[0].timeframe
            inner = tuple(e.operand for e in tf_exprs)
    if all(isinstance(expr, OutputFieldExpr) for expr in inner):
        of_exprs = cast("tuple[OutputFieldExpr, ...]", inner)
        root = of_exprs[0].root
        if all(expr.root is root for expr in of_exprs[1:]):
            bound_root = root.on(symbol)
            rebound = tuple(OutputFieldExpr(bound_root, expr.field_name) for expr in of_exprs)
            if tf_name is not None:
                return tuple(TimeframeExpr(expr, tf_name) for expr in rebound)
            return rebound
    return tuple(expr.on(symbol) for expr in exprs)


def _project_outputs[NT: tuple[Any, ...]](out_cls: type[NT], root: MultiOutputRoot) -> NT:
    return cast("Any", out_cls)._make(OutputFieldExpr(root, f) for f in root.output_fields())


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
            src = _bind_if_single_symbol(close, upper_node)

        if tf_name is not None:
            src = src.tf(tf_name)
        return (src - self.lower) / (self.upper - self.lower)

    def on(self, symbol: str) -> BBandsOutput:
        """Scope all unbound leaves in ``(upper, mid, lower, width)`` to ``symbol``."""
        return self._make(_rebind_multi_output_fields(self, symbol))

    def tf(self, timeframe: str) -> BBandsOutput:
        """Evaluate all Bollinger Band outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


class MacdOutput(NamedTuple):
    """Named multi-output struct ``(line, signal, hist)`` for MACD."""

    line: Expr[float]
    signal: Expr[float]
    hist: Expr[float]

    def on(self, symbol: str) -> MacdOutput:
        """Scope all unbound leaves in ``(line, signal, hist)`` to ``symbol``."""
        return self._make(_rebind_multi_output_fields(self, symbol))

    def tf(self, timeframe: str) -> MacdOutput:
        """Evaluate all MACD outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


class StochOutput(NamedTuple):
    """Named multi-output struct ``(k, d)`` for Stochastic Oscillator."""

    k: Expr[float]
    d: Expr[float]

    def on(self, symbol: str) -> StochOutput:
        """Scope all unbound OHLC leaves in ``(k, d)`` to ``symbol``."""
        return self._make(_rebind_multi_output_fields(self, symbol))

    def tf(self, timeframe: str) -> StochOutput:
        """Evaluate all Stochastic outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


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
        return self._make(_rebind_multi_output_fields(self, symbol))

    def tf(self, timeframe: str) -> KeltnerOutput:
        """Evaluate all Keltner Channel outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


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
        return self._make(_rebind_multi_output_fields(self, symbol))

    def tf(self, timeframe: str) -> DonchianOutput:
        """Evaluate all Donchian Channel outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


# --- Rolling & return statistical AST nodes ---


@dataclass(frozen=True, slots=True)
class _RetBaseExpr(_FloatTaExpr):
    _min_n: ClassVar[int] = 1
    source: Expr[float]
    n: int
    is_log: bool = False

    def _init_ret(self, source: Expr[float], n: int, log: bool, is_log: bool | None) -> None:
        name = type(self).__name__
        resolved_log = log if is_log is None else is_log
        _require_float_expr(source, name)
        _require_int_ge(n, self._min_n, "n", name)
        _require_bool_flag(resolved_log, "log", name)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "is_log", resolved_log)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.n


@dataclass(frozen=True, slots=True)
class RetExpr(_RetBaseExpr):
    """Causal ``n``-bar simple or log return AST node (``n >= 1``, ``warmup = n``)."""

    n: int = 1

    def __init__(
        self,
        source: Expr[float],
        n: int = 1,
        log: bool = False,
        *,
        is_log: bool | None = None,
    ) -> None:
        self._init_ret(source, n, log, is_log)


@dataclass(frozen=True, slots=True)
class RetVolExpr(_RetBaseExpr):
    """Rolling per-bar sample std (``ddof=1``) of 1-bar returns over ``n >= 2`` bars."""

    _min_n: ClassVar[int] = 2

    def __init__(
        self,
        source: Expr[float],
        n: int,
        log: bool = False,
        *,
        is_log: bool | None = None,
    ) -> None:
        self._init_ret(source, n, log, is_log)


class RollingOp(Enum):
    """Univariate rolling statistical operators supported by ``RollingStatExpr``."""

    STD = "std"
    ZSCORE = "zscore"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    SUM = "sum"


@dataclass(frozen=True, slots=True)
class RollingStatExpr(_FloatTaExpr):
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

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.window


@dataclass(frozen=True, slots=True)
class RollingBetaExpr(_FloatTaExpr):
    """Rolling OLS slope ``Cov_n(y, x) / Var_n(x)`` AST node (``ddof=1``, ``window >= 2``)."""

    y: Expr[float]
    x: Expr[float]
    window: int

    def __post_init__(self) -> None:
        _require_float_expr(self.y, "RollingBetaExpr.y")
        _require_float_expr(self.x, "RollingBetaExpr.x")
        _require_int_ge(self.window, 2, "window", "RollingBetaExpr")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.y, self.x)

    def intrinsic_warmup(self) -> int:
        return self.window


# --- Custom UDF AST node & @indicator decorator ---


def _resolve_udf_warmup(
    window: int,
    warmup: int | None,
    min_periods: int | None,
    label: str,
    *,
    clamp_warmup: bool = True,
) -> tuple[int, int | None]:
    if min_periods is None:
        warm = window if warmup is None else _require_int_ge(warmup, 1, "warmup", label)
        if warm < window:
            raise InvalidExprError(f"{label} warmup ({warm}) must be >= window ({window}).")
        return warm, None
    mp = _require_int_ge(min_periods, 1, "min_periods", label)
    if mp > window:
        raise InvalidExprError(f"{label} min_periods ({mp}) must be <= window ({window}).")
    if warmup is None:
        return mp, mp
    explicit_warm = _require_int_ge(warmup, 1, "warmup", label)
    if not clamp_warmup and explicit_warm < mp:
        raise InvalidExprError(f"{label} warmup ({explicit_warm}) must be >= min_periods ({mp}).")
    return max(mp, explicit_warm), mp


@dataclass(frozen=True, slots=True)
class UdfExpr(_FloatTaExpr):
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
        _resolve_udf_warmup(
            self.window, self.warmup, self.min_periods, "UdfExpr", clamp_warmup=False
        )

    def children(self) -> tuple[Expr[Any], ...]:
        return self.inputs

    def intrinsic_warmup(self) -> int:
        return self.warmup


def _validate_window_spec(spec: object, name: str) -> None:
    if isinstance(spec, bool) or not (isinstance(spec, int | str) or callable(spec)):
        raise InvalidExprError(
            f"@indicator {name} must be an int, parameter name str, or Callable, got {spec!r}."
        )


def _validate_udf_specs(window: object, warmup: object | None, min_periods: object | None) -> None:
    _validate_window_spec(window, "window")
    if warmup is not None:
        _validate_window_spec(warmup, "warmup")
    if min_periods is not None:
        _validate_window_spec(min_periods, "min_periods")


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
        _validate_udf_specs(self.window, self.warmup, self.min_periods)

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
        raw_warm = (
            None
            if self.warmup is None
            else _resolve_window_spec(self.warmup, params_dict, label="warmup", fn_name=fn_name)
        )
        raw_mp = (
            None
            if self.min_periods is None
            else _resolve_window_spec(
                self.min_periods, params_dict, label="min_periods", fn_name=fn_name
            )
        )
        warm_val, resolved_mp = _resolve_udf_warmup(
            win_val, raw_warm, raw_mp, f"Indicator {fn_name!r}"
        )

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
    _validate_udf_specs(window, warmup, min_periods)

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
    vol_expr = _bind_if_single_symbol(volume, src)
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
def _resolve_source_and_params(
    op_name: str,
    first: object,
    pos_rest: tuple[object, ...],
    kw_source: Expr[float] | None,
    kw_params: tuple[tuple[str, object, object], ...],
) -> tuple[Expr[float], tuple[object, ...]]:
    """Resolve optional leading ``Expr`` source plus positional/keyword scalar parameters."""
    if first is _UNSET:
        src = close if kw_source is None else _require_float_expr(kw_source, op_name)
        pos_vals: tuple[object, ...] = pos_rest
    elif isinstance(first, Expr):
        if kw_source is not None and kw_source is not first:
            raise InvalidExprError(f"{op_name}() received both positional and keyword 'source'.")
        src = _require_float_expr(first, op_name)
        pos_vals = pos_rest
    elif not isinstance(first, bool) and isinstance(first, int):
        if kw_source is not None:
            raise InvalidExprError(
                f"{op_name}() cannot combine positional {kw_params[0][0]} with keyword 'source'."
            )
        if pos_rest and pos_rest[-1] is not None:
            names = ", ".join(p[0] for p in kw_params)
            raise InvalidExprError(
                f"{op_name}() takes at most {len(kw_params)} positional arguments ({names}) "
                "when source is omitted."
            )
        src = close
        pos_vals = (first, *pos_rest[:-1])
    else:
        raise InvalidExprError(
            f"{op_name}() first argument must be Expr[float] or int {kw_params[0][0]}, "
            f"got {first!r}."
        )
    resolved: list[object] = []
    for pos_v, (p_name, kw_v, default_v) in zip(pos_vals, kw_params, strict=True):
        if pos_v is not None and kw_v is not None:
            raise InvalidExprError(
                f"{op_name}() received {p_name!r} both positionally and by keyword."
            )
        resolved.append(kw_v if kw_v is not None else (default_v if pos_v is None else pos_v))
    return src, tuple(resolved)


def bbands(
    source_or_period: Expr[float] | int = _UNSET,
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
    src, (raw_period, raw_k) = _resolve_source_and_params(
        "bbands",
        source_or_period,
        (period_or_k, k_arg),
        source,
        (("period", period, 20), ("k", k, 2.0)),
    )
    p = _require_int_ge(raw_period, 1, "period", "bbands")
    mult = _require_positive_finite_float(raw_k, "k", "bbands")
    checked_ddof = _require_ddof(ddof, "bbands")
    return _project_outputs(
        BBandsOutput, BBandsNode(source=src, period=p, k=mult, ddof=checked_ddof, ma=ma)
    )


def keltner(period: int = 20, mult: float = 2.0, atr_period: int | None = None) -> KeltnerOutput:
    """Keltner Channel ``(middle, upper, lower)`` backed by Rust ``KeltnerChannel`` / EMA+ATR."""
    p = _require_int_ge(period, 1, "period", "keltner")
    m = _require_positive_finite_float(mult, "mult", "keltner")
    if atr_period is None or atr_period == p:
        return _project_outputs(
            KeltnerOutput, KeltnerNode(high=high, low=low, close=close, period=p, mult=m)
        )
    ap = _require_int_ge(atr_period, 1, "atr_period", "keltner")
    mid = EmaExpr(source=close, period=p)
    band = AtrExpr(high=high, low=low, close=close, period=ap, method="wilder") * m
    return KeltnerOutput(middle=mid, upper=mid + band, lower=mid - band)


def donchian(period: int = 20) -> DonchianOutput:
    """Donchian Channel ``(middle, upper, lower)`` backed by Rust ``DonchianChannel``."""
    p = _require_int_ge(period, 1, "period", "donchian")
    return _project_outputs(DonchianOutput, DonchianNode(high=high, low=low, period=p))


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
    source_or_fast: Expr[float] | int = _UNSET,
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
    src, (f_val, s_val, sig_val) = _resolve_source_and_params(
        "macd",
        source_or_fast,
        (fast_or_slow, slow_or_signal, signal_arg),
        source,
        (("fast", fast, 12), ("slow", slow, 26), ("signal", signal, 9)),
    )
    f_int = _require_int_ge(f_val, 1, "fast", "macd")
    s_int = _require_int_ge(s_val, 2, "slow", "macd")
    sig_int = _require_int_ge(sig_val, 1, "signal", "macd")
    return _project_outputs(
        MacdOutput, MacdNode(source=src, fast=f_int, slow=s_int, signal=sig_int)
    )


def stoch(period_k: int = 14, period_d: int = 3) -> StochOutput:
    """Stochastic Oscillator ``(k, d)`` on enclosing ``(high, low, close)``."""
    return _project_outputs(
        StochOutput,
        StochNode(high=high, low=low, close=close, period_k=period_k, period_d=period_d),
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


@dataclass(slots=True)
class RingBuffer:
    """Pre-allocated contiguous ``float64`` circular buffer with O(1) push and lag access."""

    capacity: int
    _buf: np.ndarray = field(init=False, repr=False, compare=False)
    _head: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        _require_int_ge(self.capacity, 1, "capacity", "RingBuffer")
        self._buf = np.full(self.capacity, np.nan, dtype=np.float64)

    @property
    def count(self) -> int:
        """Number of valid elements currently stored (``0 <= count <= capacity``)."""
        return self._count

    @property
    def full(self) -> bool:
        """Return ``True`` iff ``count == capacity``."""
        return self._count == self.capacity

    def push(self, value: float) -> float:
        """Push ``value`` in O(1), returning the evicted oldest value if full else ``NaN``."""
        head = self._head
        evicted = float(self._buf[head]) if self._count == self.capacity else math.nan
        self._buf[head] = value
        self._head = (head + 1) % self.capacity
        if self._count < self.capacity:
            self._count += 1
        return evicted

    def oldest(self) -> float:
        """Return the oldest element in the buffer, or ``NaN`` if empty."""
        if self._count == 0:
            return math.nan
        return float(self._buf[0] if self._count < self.capacity else self._buf[self._head])

    def latest(self) -> float:
        """Return the most recently pushed element, or ``NaN`` if empty."""
        if self._count == 0:
            return math.nan
        return float(self._buf[(self._head - 1) % self.capacity])

    def lag(self, steps: int) -> float:
        """Return element ``steps`` bars back (``0`` = latest), or ``NaN`` if unavailable."""
        if steps < 0 or steps >= self._count:
            return math.nan
        return float(self._buf[(self._head - 1 - steps) % self.capacity])

    def to_array(self, out: np.ndarray | None = None) -> np.ndarray:
        """Extract stored values in chronological order ``oldest -> newest``."""
        cnt = self._count
        if cnt == 0:
            return np.empty(0, dtype=np.float64)
        if cnt < self.capacity:
            if out is not None and out.shape == (cnt,):
                np.copyto(out, self._buf[:cnt])
                return out
            return self._buf[:cnt].copy()
        head = self._head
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
        self._head = 0
        self._count = 0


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


@dataclass(slots=True)
class StreamingRollingStats:
    """NaN-gated streaming evaluator for ret, ret_vol, std, zscore, min, max, median, sum."""

    op: StreamingStatOp
    window: int
    log: bool = False
    ddof: int = 1
    _buf: RingBuffer = field(init=False, repr=False, compare=False)
    _scratch: np.ndarray = field(init=False, repr=False, compare=False)
    _deque: deque[tuple[int, float]] = field(init=False, repr=False, compare=False)
    _mean: float = field(init=False, repr=False, compare=False, default=0.0)
    _m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _prev_price: float = field(init=False, repr=False, compare=False, default=math.nan)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_wx: float = field(init=False, repr=False, compare=False, default=math.nan)
    _peak_m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _step_count: int = field(init=False, repr=False, compare=False, default=0)
    _resync_counter: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)
    _flat_run: int = field(init=False, repr=False, compare=False, default=0)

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
        self.op = norm_op
        self.window = checked_win
        self.log = _require_bool_flag(log, "log", "StreamingRollingStats")
        self.ddof = checked_ddof
        self._buf = RingBuffer(checked_win)
        self._scratch = np.empty(checked_win, dtype=np.float64)
        self._deque = deque()
        self.reset()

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
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def _welford_push_and_std(self, x: float) -> tuple[bool, float, float]:
        """Push finite ``x`` into Welford ring buffer; return ``(ready, mean, sample_std)``."""
        win = self.window
        self._flat_run = self._flat_run + 1 if x == self._prev_wx else 1
        self._prev_wx = x

        if not self._buf.full:
            self._buf.push(x)
            cnt = self._buf.count
            delta = x - self._mean
            new_mean = self._mean + delta / cnt
            m2 = self._m2 + delta * (x - new_mean)
            self._mean = new_mean
            self._m2 = m2
            self._peak_m2 = max(self._peak_m2, m2)
            if cnt < win:
                return False, new_mean, math.nan
        else:
            old_x = self._buf.push(x)
            old_mean = self._mean
            dx = x - old_x
            new_mean = old_mean + dx / win
            m2 = self._m2 + dx * ((x - new_mean) + (old_x - old_mean))
            self._mean = new_mean
            self._m2 = m2

        if self._flat_run >= win:
            self._mean = x
            self._m2 = 0.0
            self._peak_m2 = 0.0
            self._resync_counter = 0
            return True, x, 0.0

        self._peak_m2 = max(self._peak_m2, m2)
        self._resync_counter += 1
        scale_guard = 1e-22 * max(1.0, new_mean * new_mean) * win
        if (
            self._resync_counter >= max(256, 4 * win)
            or m2 <= scale_guard
            or m2 <= 1e-10 * self._peak_m2
        ):
            arr = self._buf.to_array(self._scratch)
            if bool(np.all(arr == arr[0])):
                new_mean = float(arr[0])
                m2 = 0.0
            else:
                new_mean = float(np.mean(arr))
                diff = arr - new_mean
                m2 = float(np.dot(diff, diff))
            self._mean = new_mean
            self._m2 = m2
            self._peak_m2 = m2
            self._resync_counter = 0

        denom = win - self.ddof
        var = max(0.0, m2) / denom if denom > 0 else 0.0
        return True, new_mean, math.sqrt(var)

    def _compute_return(self, curr: float, prev: float) -> float:
        if self.log:
            return math.nan if (curr <= 0.0 or prev <= 0.0) else math.log(curr / prev)
        return math.nan if prev == 0.0 else curr / prev - 1.0

    def update(self, x: float) -> float:
        """Ingest one step value (NaN-gated) and return current indicator output."""
        if not math.isfinite(x):
            self._value = math.nan
            return math.nan

        out = math.nan
        mark_init = False

        match self.op:
            case StreamingStatOp.RET:
                was_full = self._buf.full
                prev = self._buf.oldest() if was_full else math.nan
                self._buf.push(x)
                if was_full:
                    out = self._compute_return(x, prev)
                    mark_init = math.isfinite(out)

            case StreamingStatOp.SUM:
                evicted = self._buf.push(x)
                run_sum = self._mean + x - (evicted if math.isfinite(evicted) else 0.0)
                self._mean = run_sum
                if self._buf.full:
                    self._resync_counter += 1
                    if self._resync_counter >= max(256, 4 * self.window):
                        run_sum = float(np.sum(self._buf.to_array(self._scratch)))
                        self._mean = run_sum
                        self._resync_counter = 0
                    out = run_sum
                    mark_init = True

            case StreamingStatOp.RET_VOL:
                prev_px = self._prev_price
                self._prev_price = x
                if math.isfinite(prev_px):
                    r = self._compute_return(x, prev_px)
                    if math.isfinite(r):
                        ready, _, s_std = self._welford_push_and_std(r)
                        if ready:
                            out = s_std
                            mark_init = True

            case StreamingStatOp.STD | StreamingStatOp.ZSCORE:
                ready, mean, s_std = self._welford_push_and_std(x)
                if ready:
                    mark_init = True
                    if self.op is StreamingStatOp.STD:
                        out = s_std
                    else:
                        out = math.nan if s_std == 0.0 else (x - mean) / s_std

            case StreamingStatOp.MIN | StreamingStatOp.MAX:
                step = self._step_count
                cutoff = step - self.window
                dq = self._deque
                while dq and dq[0][0] <= cutoff:
                    dq.popleft()
                if self.op is StreamingStatOp.MIN:
                    while dq and dq[-1][1] >= x:
                        dq.pop()
                else:
                    while dq and dq[-1][1] <= x:
                        dq.pop()
                dq.append((step, x))
                self._step_count = step + 1
                if self._step_count >= self.window:
                    out = dq[0][1]
                    mark_init = True

            case StreamingStatOp.MEDIAN:
                self._buf.push(x)
                if self._buf.full:
                    arr = self._buf.to_array(self._scratch)
                    mid = self.window // 2
                    if self.window % 2 == 1:
                        arr.partition(mid)
                        out = float(arr[mid])
                    else:
                        arr.partition((mid - 1, mid))
                        out = 0.5 * (float(arr[mid - 1]) + float(arr[mid]))
                    mark_init = True

        if mark_init:
            self._initialized = True
        self._value = out
        return out

    def reset(self) -> None:
        """Reset all streaming buffers and running accumulators."""
        self._buf.reset()
        self._mean = 0.0
        self._m2 = 0.0
        self._prev_price = math.nan
        self._value = math.nan
        self._prev_wx = math.nan
        self._peak_m2 = 0.0
        self._step_count = 0
        self._resync_counter = 0
        self._initialized = False
        self._flat_run = 0
        self._deque.clear()


@dataclass(slots=True)
class StreamingRollingBeta:
    """NaN-gated O(1) bivariate Welford streaming evaluator for ``Cov_n(y, x) / Var_n(x)``."""

    window: int
    _buf_y: RingBuffer = field(init=False, repr=False, compare=False)
    _buf_x: RingBuffer = field(init=False, repr=False, compare=False)
    _scratch_y: np.ndarray = field(init=False, repr=False, compare=False)
    _scratch_x: np.ndarray = field(init=False, repr=False, compare=False)
    _mean_y: float = field(init=False, repr=False, compare=False, default=0.0)
    _mean_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _m2_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _cov_xy: float = field(init=False, repr=False, compare=False, default=0.0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_x: float = field(init=False, repr=False, compare=False, default=math.nan)
    _peak_m2_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _resync_counter: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)
    _flat_run_x: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        _require_int_ge(self.window, 2, "window", "StreamingRollingBeta")
        self._buf_y = RingBuffer(self.window)
        self._buf_x = RingBuffer(self.window)
        self._scratch_y = np.empty(self.window, dtype=np.float64)
        self._scratch_x = np.empty(self.window, dtype=np.float64)

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingRollingBeta:
        """Instantiate from a ``RollingBetaExpr`` AST node."""
        if not isinstance(expr, RollingBetaExpr):
            raise InvalidExprError(f"Expected RollingBetaExpr, got {expr!r}.")
        return cls(window=expr.window)

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def update(self, y: float, x: float) -> float:
        """Ingest synchronized ``(y, x)`` pair (NaN-gated) and return OLS beta."""
        if not (math.isfinite(y) and math.isfinite(x)):
            self._value = math.nan
            return math.nan

        win = self.window
        self._flat_run_x = self._flat_run_x + 1 if x == self._prev_x else 1
        self._prev_x = x

        if not self._buf_x.full:
            self._buf_y.push(y)
            self._buf_x.push(x)
            cnt = self._buf_x.count
            dx = x - self._mean_x
            new_mean_x = self._mean_x + dx / cnt
            dy = y - self._mean_y
            new_mean_y = self._mean_y + dy / cnt
            m2_x = self._m2_x + dx * (x - new_mean_x)
            cov_xy = self._cov_xy + dx * (y - new_mean_y)
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy
            self._peak_m2_x = max(self._peak_m2_x, m2_x)
            if cnt < win:
                self._value = math.nan
                return math.nan
        else:
            old_y = self._buf_y.push(y)
            old_x = self._buf_x.push(x)
            u_n = x - self._mean_x
            u_o = old_x - self._mean_x
            v_n = y - self._mean_y
            v_o = old_y - self._mean_y
            du = u_n - u_o
            dv = v_n - v_o
            new_mean_x = self._mean_x + du / win
            new_mean_y = self._mean_y + dv / win
            m2_x = self._m2_x + (u_n * u_n - u_o * u_o) - (du * du) / win
            cov_xy = self._cov_xy + (u_n * v_n - u_o * v_o) - (du * dv) / win
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy

        if self._flat_run_x >= win:
            self._mean_x = x
            self._m2_x = 0.0
            self._cov_xy = 0.0
            self._value = math.nan
            self._peak_m2_x = 0.0
            self._resync_counter = 0
            self._initialized = True
            return math.nan

        self._peak_m2_x = max(self._peak_m2_x, m2_x)
        self._resync_counter += 1
        scale_guard = 1e-22 * max(1.0, new_mean_x * new_mean_x) * win
        if (
            self._resync_counter >= max(256, 4 * win)
            or m2_x <= scale_guard
            or m2_x <= 1e-10 * self._peak_m2_x
        ):
            arr_x = self._buf_x.to_array(self._scratch_x)
            arr_y = self._buf_y.to_array(self._scratch_y)
            new_mean_y = float(np.mean(arr_y))
            if bool(np.all(arr_x == arr_x[0])):
                new_mean_x = float(arr_x[0])
                m2_x = 0.0
                cov_xy = 0.0
            else:
                new_mean_x = float(np.mean(arr_x))
                dx_arr = arr_x - new_mean_x
                dy_arr = arr_y - new_mean_y
                m2_x = float(np.dot(dx_arr, dx_arr))
                cov_xy = float(np.dot(dx_arr, dy_arr))
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy
            self._peak_m2_x = m2_x
            self._resync_counter = 0

        self._initialized = True
        self._value = math.nan if m2_x <= 0.0 else cov_xy / m2_x
        return self._value

    def reset(self) -> None:
        """Reset streaming buffers and bivariate accumulators."""
        self._buf_y.reset()
        self._buf_x.reset()
        self._mean_y = 0.0
        self._mean_x = 0.0
        self._m2_x = 0.0
        self._cov_xy = 0.0
        self._value = math.nan
        self._prev_x = math.nan
        self._peak_m2_x = 0.0
        self._resync_counter = 0
        self._initialized = False
        self._flat_run_x = 0


@dataclass(slots=True)
class StreamingAdx:
    """NaN-gated O(1) Wilder Average Directional Index evaluator (0..100 scale)."""

    period: int = 14
    _prev_h: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_l: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_c: float = field(init=False, repr=False, compare=False, default=math.nan)
    _tr_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _pdm_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _mdm_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _dx_sum: float = field(init=False, repr=False, compare=False, default=0.0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _plus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _minus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _valid_bars: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __post_init__(self) -> None:
        _require_int_ge(self.period, 1, "period", "StreamingAdx")

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingAdx:
        """Instantiate from an ``AdxExpr`` AST node."""
        if not isinstance(expr, AdxExpr):
            raise InvalidExprError(f"Expected AdxExpr, got {expr!r}.")
        return cls(period=expr.period)

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    @property
    def plus_di(self) -> float:
        return self._plus_di

    @property
    def minus_di(self) -> float:
        return self._minus_di

    def update(self, high_px: float, low_px: float, close_px: float) -> float:
        """Ingest one OHLC bar (NaN-gated) and return Wilder ADX (``NaN`` during warmup)."""
        if not (math.isfinite(high_px) and math.isfinite(low_px) and math.isfinite(close_px)):
            return math.nan

        p = self.period
        if self._valid_bars == 0:
            self._prev_h, self._prev_l, self._prev_c = high_px, low_px, close_px
            self._valid_bars = 1
            return math.nan

        up_move = high_px - self._prev_h
        down_move = self._prev_l - low_px
        plus_dm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        tr = max(high_px - low_px, abs(high_px - self._prev_c), abs(low_px - self._prev_c))
        self._prev_h, self._prev_l, self._prev_c = high_px, low_px, close_px

        transitions = self._valid_bars
        self._valid_bars += 1

        if transitions <= p:
            self._tr_smooth += tr
            self._pdm_smooth += plus_dm
            self._mdm_smooth += minus_dm
            if transitions < p:
                return math.nan
        else:
            self._tr_smooth = self._tr_smooth - (self._tr_smooth / p) + tr
            self._pdm_smooth = self._pdm_smooth - (self._pdm_smooth / p) + plus_dm
            self._mdm_smooth = self._mdm_smooth - (self._mdm_smooth / p) + minus_dm

        if self._tr_smooth <= 0.0:
            self._plus_di = self._minus_di = 0.0
        else:
            self._plus_di = min(100.0, max(0.0, 100.0 * (self._pdm_smooth / self._tr_smooth)))
            self._minus_di = min(100.0, max(0.0, 100.0 * (self._mdm_smooth / self._tr_smooth)))

        dm_sum = self._pdm_smooth + self._mdm_smooth
        dx = (
            0.0
            if dm_sum <= 0.0
            else min(100.0, max(0.0, 100.0 * abs(self._pdm_smooth - self._mdm_smooth) / dm_sum))
        )

        dx_count = transitions - p + 1
        if dx_count < p:
            self._dx_sum += dx
            return math.nan
        if dx_count == p:
            self._value = min(100.0, max(0.0, (self._dx_sum + dx) / p))
            self._initialized = True
            return self._value

        self._value = min(100.0, max(0.0, ((self._value * (p - 1)) + dx) / p))
        return self._value

    def reset(self) -> None:
        """Reset all Wilder smoothing accumulators."""
        self._prev_h = self._prev_l = self._prev_c = math.nan
        self._tr_smooth = self._pdm_smooth = self._mdm_smooth = self._dx_sum = 0.0
        self._value = self._plus_di = self._minus_di = math.nan
        self._valid_bars = 0
        self._initialized = False


@dataclass(slots=True)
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
    _valid_count: int = field(init=False, repr=False, compare=False, default=0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)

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
        checked_warm, checked_mp = _resolve_udf_warmup(
            checked_win, warmup, min_periods, "StreamingUdf"
        )
        params_tup = tuple(params.items()) if isinstance(params, Mapping) else tuple(params)
        slices = tuple(np.empty(checked_win, dtype=np.float64) for _ in range(checked_inputs))
        views: list[np.ndarray] = []
        for s in slices:
            v = s.view()
            v.flags.writeable = False
            views.append(v)

        self.fn = fn
        self.num_inputs = checked_inputs
        self.window = checked_win
        self.warmup = checked_warm
        self.params = params_tup
        self.min_periods = checked_mp
        self._buffers = tuple(RingBuffer(checked_win) for _ in range(checked_inputs))
        self._slices = slices
        self._views = tuple(views)
        self._kwargs = dict(params_tup)
        self._valid_count = 0
        self._value = math.nan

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
        return self._valid_count

    @property
    def initialized(self) -> bool:
        return self._valid_count >= self.warmup

    @property
    def value(self) -> float:
        return self._value

    def update(self, *values: float) -> float:
        """Ingest one synchronized tuple of input values (NaN-gated) and evaluate ``fn``."""
        if len(values) != self.num_inputs:
            raise InvalidExprError(
                f"StreamingUdf expected {self.num_inputs} input values, got {len(values)}."
            )
        if not all(math.isfinite(v) for v in values):
            self._value = math.nan
            return math.nan

        for buf, val in zip(self._buffers, values, strict=True):
            buf.push(val)

        self._valid_count += 1
        if self._valid_count < self.warmup:
            self._value = math.nan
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
        self._value = raw if math.isfinite(raw) else math.nan
        return self._value

    def save_state(self) -> dict[str, Any]:
        """Serialize ring buffers, valid counter, and last output into JSON-safe state."""
        return {
            "valid_count": self._valid_count,
            "last_value": self._value if math.isfinite(self._value) else None,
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
            self._valid_count = raw_cnt
        else:
            self._valid_count = self._buffers[0].count if self._buffers else 0
        raw_last = state.get("last_value")
        if isinstance(raw_last, int | float) and not isinstance(raw_last, bool):
            fval = float(raw_last)
            self._value = fval if math.isfinite(fval) else math.nan

    def reset(self) -> None:
        """Reset all input ring buffers and warmup counter."""
        for buf in self._buffers:
            buf.reset()
        self._valid_count = 0
        self._value = math.nan


@dataclass(slots=True)
class StreamingEwma:
    """NaN-gated O(1) exact exponentially weighted moving average evaluator."""

    alpha: float
    min_periods: int = 1
    _ewm: float = field(init=False, repr=False, compare=False, default=math.nan)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __post_init__(self) -> None:
        a = _require_positive_finite_float(self.alpha, "alpha", "StreamingEwma")
        if a > 1.0:
            raise InvalidExprError(f"StreamingEwma.alpha must be in (0.0, 1.0], got {a}.")
        self.alpha = a
        _require_int_ge(self.min_periods, 1, "min_periods", "StreamingEwma")

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def update(self, x: float) -> float:
        """Ingest one finite value (NaN-gated) and return exact EWMA."""
        if not math.isfinite(x):
            self._value = math.nan
            return math.nan
        self._count += 1
        self._ewm = (
            x if not math.isfinite(self._ewm) else (self.alpha * x + (1.0 - self.alpha) * self._ewm)
        )
        if self._count < self.min_periods:
            self._value = math.nan
            return math.nan
        self._initialized = True
        self._value = self._ewm
        return self._ewm

    def reset(self) -> None:
        """Reset EWMA accumulator."""
        self._ewm = self._value = math.nan
        self._count = 0
        self._initialized = False


@dataclass(slots=True)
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
        self._stats = (
            StreamingRollingStats(RollingOp.STD, 1, ddof=0)
            if self.period < min_w
            else StreamingRollingStats(RollingOp.STD, self.period, ddof=self.ddof)
        )
        self._ema = (
            StreamingEwma(alpha=2.0 / (self.period + 1.0), min_periods=self.period)
            if self.ma == "ema"
            else None
        )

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
        self._stats._initialized = True
        mid = ema_val if self._ema is not None else mean
        if self.period == 1:
            sd = 0.0
        upper = mid + self.k * sd
        lower = mid - self.k * sd
        return upper, mid, lower, compute_bbands_width(upper, mid, lower)

    def reset(self) -> None:
        """Reset underlying Welford ring buffer (and EMA if configured)."""
        self._stats.reset()
        if self._ema is not None:
            self._ema.reset()


# --- Expr method registration ---


register_ta_methods(
    {
        "sma": SmaExpr,
        "ema": EmaExpr,
        "ewma": ewma,
        "rma": RmaExpr,
        "wma": WmaExpr,
        "dema": DemaExpr,
        "hma": HmaExpr,
        "kama": KamaExpr,
        "vwma": vwma,
        "rsi": rsi,
        "ret": RetExpr,
        "ret_vol": RetVolExpr,
        "std": std,
        "median": median,
        "sum": sum_,
        "zscore": zscore,
        "min": rolling_min,
        "max": rolling_max,
        "rolling_beta": rolling_beta,
        "bbands": bbands,
        "macd": macd,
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
