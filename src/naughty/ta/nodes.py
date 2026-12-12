"""Technical analysis AST nodes, multi-output CSE structs, and @indicator UDFs."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Literal, NamedTuple, cast
lazy import importlib
lazy import inspect
lazy import sys
lazy from collections.abc import Callable, Mapping

from naughty.expr import (
    BarField,
    Expr,
    ExprDType,
    InvalidExprError,
    TimeframeExpr,
    close,
)
from naughty.expr.ast import _rebind_projected_fields, require_float_expr
from naughty.expr.validation import (
    require_bool_flag,
    require_ddof,
    require_int_ge,
    require_positive_finite_float,
)

type WindowSpec = int | str | Callable[..., int]
type AtrMethodLiteral = Literal["wilder", "sma", "ema"]
type BBandsMaLiteral = Literal["sma", "ema"]
type StreamingOpLiteral = Literal["ret", "ret_vol", "std", "zscore", "min", "max", "median", "sum"]


# --- Shared TA validation & binding helpers ---


def _require_param_int_ge(val: object, min_val: int, param_name: str, op_name: str) -> int:
    return require_int_ge(val, f"{op_name} parameter {param_name!r}", min_val)


def _require_param_bool(val: object, param_name: str, op_name: str) -> bool:
    return require_bool_flag(val, f"{op_name} parameter {param_name!r}")


def _require_param_pos_float(val: object, param_name: str, op_name: str) -> float:
    return require_positive_finite_float(val, f"{op_name} parameter {param_name!r}")


def _validate_ohlc(h: Expr[float], l_: Expr[float], c: Expr[float], name: str) -> None:
    require_float_expr(h, f"{name}.high")
    require_float_expr(l_, f"{name}.low")
    require_float_expr(c, f"{name}.close")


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


class _OhlcMixin:
    __slots__ = ()
    high: Expr[float]
    low: Expr[float]
    close: Expr[float]

    @property
    def symbol(self) -> str | None:
        """Return shared explicit symbol if OHLC leaves are bound to one symbol, else ``None``."""
        if (
            isinstance(self.high, BarField)
            and isinstance(self.low, BarField)
            and isinstance(self.close, BarField)
            and self.high.symbol == self.low.symbol == self.close.symbol
        ):
            return self.close.symbol
        return None

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low, self.close)


# --- Single-series Nautilus-backed TA AST nodes ---


@dataclass(frozen=True, slots=True, eq=False)
class _FloatTaExpr(Expr[float]):
    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT


@dataclass(frozen=True, slots=True, eq=False)
class _SinglePeriodTaExpr(_FloatTaExpr):
    _min_period: ClassVar[int] = 1
    source: Expr[float]
    period: int

    def __post_init__(self) -> None:
        name = type(self).__name__
        require_float_expr(self.source, name)
        _require_param_int_ge(self.period, self._min_period, "period", name)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True, eq=False)
class SmaExpr(_SinglePeriodTaExpr):
    """Simple Moving Average AST node over ``period >= 1`` bars."""


@dataclass(frozen=True, slots=True, eq=False)
class EmaExpr(_SinglePeriodTaExpr):
    """Exponential Moving Average AST node over ``period >= 1`` bars."""


@dataclass(frozen=True, slots=True, eq=False)
class RmaExpr(_SinglePeriodTaExpr):
    """Wilder's Moving Average (RMA) AST node backed by Nautilus Rust ``WilderMovingAverage``."""


@dataclass(frozen=True, slots=True, eq=False)
class WmaExpr(_SinglePeriodTaExpr):
    """Weighted Moving Average AST node backed by Nautilus Rust ``WeightedMovingAverage``."""


@dataclass(frozen=True, slots=True, eq=False)
class DemaExpr(_SinglePeriodTaExpr):
    """Double Exponential Moving Average backed by Rust ``DoubleExponentialMovingAverage``."""


@dataclass(frozen=True, slots=True, eq=False)
class HmaExpr(_SinglePeriodTaExpr):
    """Hull Moving Average backed by Nautilus Rust ``HullMovingAverage``."""

    _min_period: ClassVar[int] = 2


@dataclass(frozen=True, slots=True, eq=False)
class KamaExpr(_FloatTaExpr):
    """Kaufman Adaptive Moving Average backed by Nautilus Rust ``AdaptiveMovingAverage``."""

    source: Expr[float]
    period: int = 10
    fast_period: int = 2
    slow_period: int = 30

    def __post_init__(self) -> None:
        require_float_expr(self.source, "KamaExpr")
        _require_param_int_ge(self.period, 1, "period", "KamaExpr")
        _require_param_int_ge(self.fast_period, 1, "fast_period", "KamaExpr")
        _require_param_int_ge(self.slow_period, 2, "slow_period", "KamaExpr")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True, eq=False)
class EwmaExpr(_FloatTaExpr):
    """Exact exponentially weighted moving average parameterized by float ``alpha in (0, 1]``."""

    source: Expr[float]
    alpha: float
    min_periods: int = 1

    def __post_init__(self) -> None:
        require_float_expr(self.source, "EwmaExpr")
        a = _require_param_pos_float(self.alpha, "alpha", "EwmaExpr")
        if a > 1.0:
            raise InvalidExprError(f"EwmaExpr.alpha must be in (0.0, 1.0], got {a}.")
        object.__setattr__(self, "alpha", a)
        _require_param_int_ge(self.min_periods, 1, "min_periods", "EwmaExpr")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.min_periods


@dataclass(frozen=True, slots=True, eq=False)
class RsiExpr(_SinglePeriodTaExpr):
    """Relative Strength Index (0..100 scale) AST node over ``period >= 1`` bars."""


# --- OHLC implicit-scope TA AST nodes ---


@dataclass(frozen=True, slots=True, eq=False)
class _OhlcTaExpr(_OhlcMixin, _FloatTaExpr):
    high: Expr[float]
    low: Expr[float]
    close: Expr[float]


@dataclass(frozen=True, slots=True, eq=False)
class AtrExpr(_OhlcTaExpr):
    """Average True Range AST node bound to ``(high, low, close)`` of enclosing scope."""

    period: int = 14
    method: AtrMethodLiteral = "wilder"

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "AtrExpr")
        _require_param_int_ge(self.period, 1, "period", "AtrExpr")
        if self.method not in ("wilder", "sma", "ema"):
            raise InvalidExprError(
                f"AtrExpr.method must be 'wilder', 'sma', or 'ema', got {self.method!r}."
            )

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True, eq=False)
class AdxExpr(_OhlcTaExpr):
    """Wilder Average Directional Index (0..100 scale) AST node (``warmup = period * 2``)."""

    period: int = 14

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "AdxExpr")
        _require_param_int_ge(self.period, 1, "period", "AdxExpr")

    def intrinsic_warmup(self) -> int:
        return self.period * 2


# --- Multi-output CSE root nodes & OutputFieldExpr ---


@dataclass(frozen=True, slots=True, eq=False)
class MultiOutputRoot(_FloatTaExpr):
    """Abstract shared CSE core node backing multi-output indicator structs."""

    def output_fields(self) -> tuple[str, ...]:
        """Return valid scalar output field names emitted by this multi-output node."""
        raise NotImplementedError(f"{type(self).__name__} must implement output_fields()")


@dataclass(frozen=True, slots=True, eq=False)
class BBandsNode(MultiOutputRoot):
    """Shared CSE core node for Bollinger Bands ``(upper, mid, lower, width)``."""

    source: Expr[float]
    period: int = 20
    k: float = 2.0
    ddof: int = 1
    ma: BBandsMaLiteral = "sma"

    def __post_init__(self) -> None:
        require_float_expr(self.source, "BBandsNode")
        _require_param_int_ge(self.period, 1, "period", "BBandsNode")
        object.__setattr__(self, "k", _require_param_pos_float(self.k, "k", "BBandsNode"))
        require_ddof(self.ddof, "BBandsNode")
        if self.ma not in ("sma", "ema"):
            raise InvalidExprError(f"BBandsNode.ma must be 'sma' or 'ema', got {self.ma!r}.")

    def output_fields(self) -> tuple[str, ...]:
        return ("upper", "mid", "lower", "width")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True, eq=False)
class _OhlcMultiOutputRoot(_OhlcMixin, MultiOutputRoot):
    high: Expr[float]
    low: Expr[float]
    close: Expr[float]


@dataclass(frozen=True, slots=True, eq=False)
class KeltnerNode(_OhlcMultiOutputRoot):
    """Shared CSE core node for Keltner Channel backed by Rust ``KeltnerChannel``."""

    period: int = 20
    mult: float = 2.0
    atr_period: int | None = None

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "KeltnerNode")
        _require_param_int_ge(self.period, 1, "period", "KeltnerNode")
        object.__setattr__(self, "mult", _require_param_pos_float(self.mult, "mult", "KeltnerNode"))
        if self.atr_period is not None:
            ap = _require_param_int_ge(self.atr_period, 1, "atr_period", "KeltnerNode")
            if ap == self.period:
                object.__setattr__(self, "atr_period", None)

    def output_fields(self) -> tuple[str, ...]:
        return ("middle", "upper", "lower")

    def intrinsic_warmup(self) -> int:
        return self.period if self.atr_period is None else max(self.period, self.atr_period)


@dataclass(frozen=True, slots=True, eq=False)
class DonchianNode(MultiOutputRoot):
    """Shared CSE core node for Donchian Channel backed by Rust ``DonchianChannel``."""

    high: Expr[float]
    low: Expr[float]
    period: int = 20

    def __post_init__(self) -> None:
        require_float_expr(self.high, "DonchianNode.high")
        require_float_expr(self.low, "DonchianNode.low")
        _require_param_int_ge(self.period, 1, "period", "DonchianNode")

    def output_fields(self) -> tuple[str, ...]:
        return ("middle", "upper", "lower")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.high, self.low)

    def intrinsic_warmup(self) -> int:
        return self.period


@dataclass(frozen=True, slots=True, eq=False)
class MacdNode(MultiOutputRoot):
    """Shared CSE core node for MACD ``(line, signal, hist)`` (``warmup = slow + signal - 1``)."""

    source: Expr[float]
    fast: int = 12
    slow: int = 26
    signal: int = 9

    def __post_init__(self) -> None:
        require_float_expr(self.source, "MacdNode")
        _require_param_int_ge(self.fast, 1, "fast", "MacdNode")
        _require_param_int_ge(self.slow, 2, "slow", "MacdNode")
        _require_param_int_ge(self.signal, 1, "signal", "MacdNode")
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


@dataclass(frozen=True, slots=True, eq=False)
class StochNode(_OhlcMultiOutputRoot):
    """Shared CSE core node for Stochastic ``(k, d)`` (``warmup = period_k + period_d - 1``)."""

    period_k: int = 14
    period_d: int = 3

    def __post_init__(self) -> None:
        _validate_ohlc(self.high, self.low, self.close, "StochNode")
        _require_param_int_ge(self.period_k, 1, "period_k", "StochNode")
        _require_param_int_ge(self.period_d, 1, "period_d", "StochNode")

    def output_fields(self) -> tuple[str, ...]:
        return ("k", "d")

    def intrinsic_warmup(self) -> int:
        return self.period_k + self.period_d - 1


@dataclass(frozen=True, slots=True, eq=False)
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


def _rebind_multi_output(exprs: tuple[Expr[float], ...], symbol: str) -> tuple[Expr[float], ...]:
    return _rebind_projected_fields(exprs, OutputFieldExpr, symbol)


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
        return self._make(_rebind_multi_output(self, symbol))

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
        return self._make(_rebind_multi_output(self, symbol))

    def tf(self, timeframe: str) -> MacdOutput:
        """Evaluate all MACD outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


class StochOutput(NamedTuple):
    """Named multi-output struct ``(k, d)`` for Stochastic Oscillator."""

    k: Expr[float]
    d: Expr[float]

    def on(self, symbol: str) -> StochOutput:
        """Scope all unbound OHLC leaves in ``(k, d)`` to ``symbol``."""
        return self._make(_rebind_multi_output(self, symbol))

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
        return self._make(_rebind_multi_output(self, symbol))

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
        return self._make(_rebind_multi_output(self, symbol))

    def tf(self, timeframe: str) -> DonchianOutput:
        """Evaluate all Donchian Channel outputs on closed ``timeframe`` bars."""
        return self._make(e.tf(timeframe) for e in self)


# --- Rolling & return statistical AST nodes ---


@dataclass(frozen=True, slots=True, eq=False)
class _RetBaseExpr(_FloatTaExpr):
    _min_n: ClassVar[int] = 1
    source: Expr[float]
    n: int
    is_log: bool = False

    def _init_ret(self, source: Expr[float], n: int, log: bool, is_log: bool | None) -> None:
        name = type(self).__name__
        resolved_log = log if is_log is None else is_log
        require_float_expr(source, name)
        _require_param_int_ge(n, self._min_n, "n", name)
        _require_param_bool(resolved_log, "log", name)
        object.__setattr__(self, "_cached_hash", None)
        object.__setattr__(self, "_cached_meta", None)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "is_log", resolved_log)

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.n


@dataclass(frozen=True, slots=True, eq=False)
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


@dataclass(frozen=True, slots=True, eq=False)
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


class RollingOp(StrEnum):
    """Univariate rolling statistical operators supported by ``RollingStatExpr``."""

    STD = "std"
    ZSCORE = "zscore"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    SUM = "sum"


@dataclass(frozen=True, slots=True, eq=False)
class RollingStatExpr(_FloatTaExpr):
    """Univariate rolling statistical AST node (std, zscore, min, max, median, sum)."""

    source: Expr[float]
    op: RollingOp
    window: int
    ddof: int = 1

    def __post_init__(self) -> None:
        require_float_expr(self.source, "RollingStatExpr")
        if not isinstance(self.op, RollingOp):
            raise InvalidExprError(f"Expected RollingOp, got {self.op!r}.")
        require_ddof(self.ddof, f"RollingStatExpr({self.op.value})")
        min_w = 2 if (self.op in (RollingOp.STD, RollingOp.ZSCORE) and self.ddof == 1) else 1
        _require_param_int_ge(self.window, min_w, "window", f"RollingStatExpr({self.op.value})")

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def intrinsic_warmup(self) -> int:
        return self.window


@dataclass(frozen=True, slots=True, eq=False)
class RollingBetaExpr(_FloatTaExpr):
    """Rolling OLS slope ``Cov_n(y, x) / Var_n(x)`` AST node (``ddof=1``, ``window >= 2``)."""

    y: Expr[float]
    x: Expr[float]
    window: int

    def __post_init__(self) -> None:
        require_float_expr(self.y, "RollingBetaExpr.y")
        require_float_expr(self.x, "RollingBetaExpr.x")
        _require_param_int_ge(self.window, 2, "window", "RollingBetaExpr")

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
        warm = window if warmup is None else _require_param_int_ge(warmup, 1, "warmup", label)
        if warm < window:
            raise InvalidExprError(f"{label} warmup ({warm}) must be >= window ({window}).")
        return warm, None
    mp = _require_param_int_ge(min_periods, 1, "min_periods", label)
    if mp > window:
        raise InvalidExprError(f"{label} min_periods ({mp}) must be <= window ({window}).")
    if warmup is None:
        return mp, mp
    explicit_warm = _require_param_int_ge(warmup, 1, "warmup", label)
    if not clamp_warmup and explicit_warm < mp:
        raise InvalidExprError(f"{label} warmup ({explicit_warm}) must be >= min_periods ({mp}).")
    return max(mp, explicit_warm), mp


def _resolve_module_attr(module_name: str, qualname: str) -> Any:
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _find_decorated_ref(fn: Callable[..., Any], wrapper_cls: type[Any]) -> tuple[str, str] | None:
    mod_name = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if (
        not isinstance(mod_name, str)
        or not mod_name
        or not isinstance(qualname, str)
        or not qualname
        or "<locals>" in qualname
    ):
        return None
    obj: Any = sys.modules.get(mod_name)
    if obj is None:
        return None
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None
    if isinstance(obj, wrapper_cls) and obj.fn is fn:
        return (mod_name, qualname)
    return None


def _unpickle_udf_fn(module_name: str, qualname: str) -> Callable[..., float]:
    obj = _resolve_module_attr(module_name, qualname)
    if isinstance(obj, UdfIndicator):
        return obj.fn
    if callable(obj):
        return cast("Callable[..., float]", obj)
    raise TypeError(f"Resolved UDF target {module_name}.{qualname} is not callable: {obj!r}")


def _unpickle_udf_expr(
    fn_or_ref: Callable[..., float] | tuple[str, str],
    fn_is_ref: bool,
    inputs: tuple[Expr[float], ...],
    params: tuple[tuple[str, Any], ...],
    window: int,
    warmup: int,
    min_periods: int | None,
) -> UdfExpr:
    fn = (
        _unpickle_udf_fn(*cast("tuple[str, str]", fn_or_ref))
        if fn_is_ref
        else cast("Callable[..., float]", fn_or_ref)
    )
    return UdfExpr(
        fn=fn,
        inputs=inputs,
        params=params,
        window=window,
        warmup=warmup,
        min_periods=min_periods,
    )


@dataclass(frozen=True, slots=True, eq=False)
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
            require_float_expr(inp, f"UdfExpr.inputs[{idx}]")
        if not isinstance(self.params, tuple):
            raise InvalidExprError("UdfExpr params must be a tuple of (name, value) pairs.")
        for item in self.params:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
                raise InvalidExprError(
                    f"UdfExpr params entries must be (str, Any) 2-tuples, got {item!r}."
                )
            _ensure_hashable_scalar(item[1], item[0])
        _require_param_int_ge(self.window, 1, "window", "UdfExpr")
        _resolve_udf_warmup(
            self.window, self.warmup, self.min_periods, "UdfExpr", clamp_warmup=False
        )

    def children(self) -> tuple[Expr[Any], ...]:
        return self.inputs

    def intrinsic_warmup(self) -> int:
        return self.warmup

    def __reduce__(self) -> tuple[Any, ...]:
        ref = _find_decorated_ref(self.fn, UdfIndicator)
        fn_payload: Any = ref if ref is not None else self.fn
        return (
            _unpickle_udf_expr,
            (
                fn_payload,
                ref is not None,
                self.inputs,
                self.params,
                self.window,
                self.warmup,
                self.min_periods,
            ),
        )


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

    return _require_param_int_ge(resolved, 1, label, f"@indicator({fn_name})")


@dataclass(frozen=True, slots=True)
class UdfIndicator:
    """Immutable callable wrapper produced by ``@indicator(window=..., min_periods=...)``."""

    fn: Callable[..., float]
    window: WindowSpec
    warmup: WindowSpec | None = None
    min_periods: WindowSpec | None = None
    _signature: inspect.Signature = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise InvalidExprError(f"@indicator target must be callable, got {self.fn!r}.")
        _validate_udf_specs(self.window, self.warmup, self.min_periods)
        object.__setattr__(self, "_signature", inspect.signature(self.fn))

    @property
    def __name__(self) -> str:
        return getattr(self.fn, "__name__", "udf_indicator")

    @property
    def __wrapped__(self) -> Callable[..., float]:
        return self.fn

    def __reduce__(self) -> tuple[Any, ...]:
        ref = _find_decorated_ref(self.fn, UdfIndicator)
        if ref is not None:
            return (_resolve_module_attr, ref)
        return (UdfIndicator, (self.fn, self.window, self.warmup, self.min_periods))

    def __call__(self, *args: Any, **kwargs: Any) -> UdfExpr:
        fn_name = self.__name__
        sig = self._signature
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
                        inputs.append(require_float_expr(item, f"{fn_name}[{idx}]"))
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
                inputs.append(require_float_expr(val, f"{fn_name}.{param_name}"))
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
    "RmaExpr",
    "RollingBetaExpr",
    "RollingOp",
    "RollingStatExpr",
    "RsiExpr",
    "SmaExpr",
    "StochNode",
    "StochOutput",
    "StreamingOpLiteral",
    "UdfExpr",
    "UdfIndicator",
    "WindowSpec",
    "WmaExpr",
    "indicator",
]
