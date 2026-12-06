"""Immutable, statically typed 5D expression AST and scoped CSE primitives."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal, NoReturn, Self, cast, overload
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

type BarFieldName = Literal["open", "high", "low", "close", "volume"]
type CrossDirection = Literal["above", "below"]
type HoldConflictLiteral = Literal["exit", "enter"]
type TimeframeUnit = Literal["s", "m", "h", "d", "w"]


class NaughtyError(Exception):
    """Base exception for all naughty DSL and compilation errors."""


class InvalidExprError(NaughtyError):
    """Raised when an expression violates DSL typing, causality, or scoping invariants."""


class CompilationError(NaughtyError):
    """Raised when strategy compilation or instrument binding fails."""


class ExprDType(Enum):
    """Runtime value domain of an Expr node."""

    FLOAT = "float"
    BOOL = "bool"


class BinaryOp(Enum):
    """Binary operators supported by BinaryExpr."""

    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    POW = "pow"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    AND = "and"
    OR = "or"


class UnaryOp(Enum):
    """Unary operators supported by UnaryExpr."""

    NEG = "neg"
    ABS = "abs"
    LOG = "log"
    NOT = "not"
    AS_FLOAT = "as_float"


class HoldConflict(Enum):
    """Resolution policy when HoldExpr enter and exit both evaluate to True."""

    EXIT = "exit"
    ENTER = "enter"


ARITHMETIC_BINARY_OPS: frozenset[BinaryOp] = frozenset(
    {BinaryOp.ADD, BinaryOp.SUB, BinaryOp.MUL, BinaryOp.DIV, BinaryOp.POW}
)
ORDERED_COMPARISON_OPS: frozenset[BinaryOp] = frozenset(
    {BinaryOp.LT, BinaryOp.LE, BinaryOp.GT, BinaryOp.GE}
)
EQUALITY_COMPARISON_OPS: frozenset[BinaryOp] = frozenset({BinaryOp.EQ, BinaryOp.NE})
COMPARISON_BINARY_OPS: frozenset[BinaryOp] = ORDERED_COMPARISON_OPS | EQUALITY_COMPARISON_OPS
LOGICAL_BINARY_OPS: frozenset[BinaryOp] = frozenset({BinaryOp.AND, BinaryOp.OR})

_VALID_BAR_FIELDS: frozenset[str] = frozenset({"open", "high", "low", "close", "volume"})
_TIMEFRAME_RE = re.compile(r"^([1-9][0-9]*)([smhdw])$")
_CLOCK_TIME_RE = re.compile(r"^([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?$")
_ZONE_CACHE: dict[str, ZoneInfo] = {}
_UNIT_NS: dict[str, int] = {
    "s": 1_000_000_000,
    "m": 60 * 1_000_000_000,
    "h": 3_600 * 1_000_000_000,
    "d": 86_400 * 1_000_000_000,
    "w": 7 * 86_400 * 1_000_000_000,
}

_TA_DISPATCH: dict[str, Callable[..., Any]] = {}
_CS_FACTORY: Callable[[Expr[float]], Any] | None = None


def register_ta_method(name: str, fn: Callable[..., Any]) -> None:
    """Register a technical-analysis method ``fn(self_expr, *args, **kwargs)`` on ``Expr``."""
    _TA_DISPATCH[name] = fn


def register_ta_methods(methods: Mapping[str, Callable[..., Any]]) -> None:
    """Register multiple technical-analysis method implementations on ``Expr``."""
    _TA_DISPATCH.update(methods)


def register_cs_factory(factory: Callable[[Expr[float]], Any] | None) -> None:
    """Register the ``CrossSection`` namespace factory for ``Expr[float].cs``."""
    global _CS_FACTORY
    _CS_FACTORY = factory


def validate_symbol(symbol: str) -> str:
    """Validate that a symbol scope alias is a non-empty, trimmed string."""
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise InvalidExprError(
            f"Symbol must be a non-empty string without surrounding whitespace, got {symbol!r}."
        )
    return symbol


def parse_timeframe_spec(tf: str) -> tuple[int, TimeframeUnit]:
    """Parse a timeframe string (e.g. ``'1m'``, ``'4h'``, ``'1d'``) into ``(step, unit)``."""
    if not isinstance(tf, str):
        raise InvalidExprError(f"Timeframe must be a string, got {type(tf).__name__!r}.")
    match = _TIMEFRAME_RE.match(tf)
    if match is None:
        raise InvalidExprError(
            f"Invalid timeframe {tf!r}; expected positive integer + unit in "
            "{'s','m','h','d','w'} (e.g. '1m', '5m', '15m', '1h', '4h', '1d', '1w')."
        )
    step = int(match.group(1))
    unit = cast("TimeframeUnit", match.group(2))
    return step, unit


def parse_timeframe_ns(tf: str) -> int:
    """Parse a timeframe string into its exact duration in nanoseconds."""
    step, unit = parse_timeframe_spec(tf)
    return step * _UNIT_NS[unit]


def resolve_zoneinfo(tz: str) -> ZoneInfo:
    """Validate and cache an IANA timezone name into a ``ZoneInfo`` instance."""
    if not isinstance(tz, str) or not tz or tz != tz.strip():
        raise InvalidExprError(f"Timezone must be a non-empty IANA string, got {tz!r}.")
    cached = _ZONE_CACHE.get(tz)
    if cached is not None:
        return cached
    try:
        zone = ZoneInfo(tz)
    except ZoneInfoNotFoundError as exc:
        raise InvalidExprError(f"Unknown IANA timezone {tz!r}.") from exc
    _ZONE_CACHE[tz] = zone
    return zone


def parse_clock_time_sec(raw: str) -> tuple[str, int]:
    """Parse ``'HH:MM'`` or ``'HH:MM:SS'`` into canonical string and seconds since midnight."""
    if not isinstance(raw, str):
        raise InvalidExprError(f"Clock time must be a string 'HH:MM', got {raw!r}.")
    match = _CLOCK_TIME_RE.match(raw.strip())
    if match is None:
        raise InvalidExprError(
            f"Invalid clock time {raw!r}; expected 'HH:MM' or 'HH:MM:SS' (24-hour clock)."
        )
    hour = int(match.group(1))
    minute = int(match.group(2))
    second = int(match.group(3)) if match.group(3) is not None else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise InvalidExprError(
            f"Clock time {raw!r} out of range (hour 0..23, minute 0..59, second 0..59)."
        )
    canon = f"{hour:02d}:{minute:02d}" if second == 0 else f"{hour:02d}:{minute:02d}:{second:02d}"
    return canon, hour * 3600 + minute * 60 + second


def _field_structural_key(val: Any) -> Any:
    """Build a hashable, type-exact, NaN-safe structural key without calling ``Expr.__eq__``."""
    if isinstance(val, Expr):
        return (ExprKey(val),)
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, float):
        if math.isnan(val):
            return ("float_nan",)
        return ("float", 0.0 if val == 0.0 else val)
    if isinstance(val, tuple):
        return ("tuple", tuple(_field_structural_key(item) for item in val))
    if isinstance(val, frozenset):
        return ("frozenset", frozenset(_field_structural_key(item) for item in val))
    return (type(val), val)


def _field_structural_eq(left: Any, right: Any) -> bool:
    """Compare two dataclass field values structurally without invoking ``Expr.__bool__``."""
    if isinstance(left, Expr):
        return isinstance(right, Expr) and left.structural_eq(right)
    if isinstance(right, Expr):
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
        return left == right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _field_structural_eq(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, frozenset) and isinstance(right, frozenset):
        return _field_structural_key(left) == _field_structural_key(right)
    return type(left) is type(right) and bool(left == right)


@dataclass(frozen=True, slots=True)
class ExprKey:
    """Hashable structural-equality wrapper around an ``Expr`` for ``dict``/``set`` CSE tables.

    Direct ``expr_a == expr_b`` constructs a ``BinaryExpr(BinaryOp.EQ, ...)`` whose ``__bool__``
    raises ``TypeError``; wrap AST nodes with ``expr.cse_key()`` / ``ExprKey(expr)`` when storing
    nodes as Python ``dict`` keys or ``set`` members.
    """

    expr: Expr[Any]

    def __hash__(self) -> int:
        return hash(self.expr)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExprKey):
            return False
        return self.expr.structural_eq(other.expr)


@dataclass(frozen=True, slots=True)
class ScopedExprKey:
    """Scoped CSE key ``(ExprKey(expr), symbol_scope, tf_scope)`` for DAG slot deduplication."""

    node: ExprKey
    symbol_scope: str | None = None
    tf_scope: str | None = None

    @classmethod
    def of(
        cls,
        expr: Expr[Any],
        symbol_scope: str | None = None,
        tf_scope: str | None = None,
    ) -> ScopedExprKey:
        """Construct a ``ScopedExprKey`` from an ``Expr`` and enclosing scopes."""
        return cls(node=ExprKey(expr), symbol_scope=symbol_scope, tf_scope=tf_scope)


@dataclass(frozen=True, slots=True, eq=False)
class Expr[T: (float, bool)]:
    """Immutable, statically typed AST base class for ``Expr[float]`` and ``Expr[bool]``.

    Subclass Contract (for ``ta.py`` / ``cs.py``):
    - Decorate concrete nodes with ``@dataclass(frozen=True, slots=True)`` (``__init_subclass__``
      automatically preserves DSL ``==``/``!=`` and structural ``__hash__``).
    - Implement ``dtype``, ``children()``, and ``rebind_symbol()`` (if ``children()`` is non-empty),
      plus ``intrinsic_warmup()`` or ``is_cs_node()`` when applicable.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        if "__eq__" in cls.__dict__ and cls.__dict__["__eq__"] is not Expr.__eq__:
            type.__setattr__(cls, "__eq__", Expr.__eq__)
            type.__setattr__(cls, "__ne__", Expr.__ne__)
            type.__setattr__(cls, "__hash__", Expr.__hash__)

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "Expr cannot be evaluated as a Python bool; "
            "use nt.all_of, nt.any_of, nt.not_, or &, |, ~."
        )

    def __hash__(self) -> int:
        field_keys = tuple(_field_structural_key(getattr(self, f.name)) for f in fields(self))
        return hash((type(self), field_keys))

    def structural_eq(self, other: object) -> bool:
        """Return ``True`` iff ``self`` and ``other`` are structurally identical AST nodes."""
        if self is other:
            return True
        if type(self) is not type(other):
            return False
        return all(
            _field_structural_eq(getattr(self, f.name), getattr(other, f.name))
            for f in fields(self)
        )

    def cse_key(self) -> ExprKey:
        """Return a ``dict``/``set``-safe structural key for Common Subexpression Elimination."""
        return ExprKey(self)

    @property
    def dtype(self) -> ExprDType:
        """Return the runtime ``ExprDType`` (``FLOAT`` or ``BOOL``) of this node."""
        raise NotImplementedError(f"{type(self).__name__} must implement .dtype")

    def children(self) -> tuple[Expr[Any], ...]:
        """Return direct child ``Expr`` operands in deterministic evaluation order."""
        return ()

    def intrinsic_warmup(self) -> int:
        """Return this node's own warmup step requirement (excluding child warmups)."""
        return 0

    def is_cs_node(self) -> bool:
        """Return ``True`` if this node itself is a cross-sectional (``.cs``) operator."""
        return False

    def has_cs_node(self) -> bool:
        """Return ``True`` if this subtree contains any cross-sectional (``.cs``) operator."""
        return self.is_cs_node() or any(child.has_cs_node() for child in self.children())

    def has_unbound_leaves(self) -> bool:
        """Return ``True`` if this subtree contains at least one unbound leaf (e.g. ``close``)."""
        return any(child.has_unbound_leaves() for child in self.children())

    def referenced_symbols(self) -> frozenset[str]:
        """Return all explicit ``.on('SYM')`` / ``field['SYM']`` symbol aliases in this subtree."""
        kids = self.children()
        if not kids:
            return frozenset()
        acc: set[str] = set()
        for child in kids:
            acc.update(child.referenced_symbols())
        return frozenset(acc)

    def required_streams(self) -> frozenset[str]:
        """Return all non-OHLCV auxiliary stream names referenced in this subtree."""
        kids = self.children()
        if not kids:
            return frozenset()
        acc: set[str] = set()
        for child in kids:
            acc.update(child.required_streams())
        return frozenset(acc)

    def has_tf_node(self) -> bool:
        """Return ``True`` if this subtree contains any ``.tf(...)`` timeframe node."""
        return any(child.has_tf_node() for child in self.children())

    def rebind_symbol(self, symbol: str) -> Self:
        """Bind unbound leaf bar fields in this subtree to ``symbol``, preserving bound nodes."""
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        raise NotImplementedError(f"{type(self).__name__} must implement rebind_symbol()")

    def on(self, symbol: str) -> Self:
        """Scope unbound leaves in this expression to ``symbol``.

        Raises ``InvalidExprError`` if ``symbol`` is invalid or if this expression already has
        bound leaves and zero remaining unbound leaves.
        """
        validate_symbol(symbol)
        if not self.has_unbound_leaves() and self.referenced_symbols():
            raise InvalidExprError(
                f"Cannot rebind already fully bound expression {self!r} to {symbol!r}."
            )
        return self.rebind_symbol(symbol)

    def tf(self, timeframe: str) -> TimeframeExpr[T]:
        """Evaluate this expression on closed ``timeframe`` bars."""
        return TimeframeExpr(self, timeframe)

    def lag(self, steps: int) -> LagExpr[T]:
        """Shift this expression backward by ``steps`` (>= 1) causal evaluation bars."""
        return LagExpr(self, steps)

    def cooldown(self, bars: int) -> CooldownExpr:
        """Suppress re-triggers for ``bars - 1`` causal steps after each valid ``True``."""
        self._require_bool("cooldown")
        return CooldownExpr(cast("Expr[bool]", self), bars)

    def as_float(self) -> Expr[float]:
        """Explicitly cast ``Expr[bool]`` to ``Expr[float]`` (``True -> 1.0``, ``False -> 0.0``)."""
        if self.dtype is ExprDType.FLOAT:
            return cast("Expr[float]", self)
        return UnaryExpr(UnaryOp.AS_FLOAT, self)

    def log(self) -> Expr[float]:
        """Natural logarithm ``ln(x)`` of a float expression."""
        self._require_float("log")
        return UnaryExpr(UnaryOp.LOG, self)

    def abs(self) -> Expr[float]:
        """Absolute value ``|x|`` of a float expression."""
        self._require_float("abs")
        return UnaryExpr(UnaryOp.ABS, self)

    def clip(
        self,
        lower: float | int | None = None,
        upper: float | int | None = None,
    ) -> ClipExpr:
        """Clamp a float expression to ``[lower, upper]``."""
        self._require_float("clip")
        return ClipExpr(cast("Expr[float]", self), lower=lower, upper=upper)

    def crosses_above(self, other: Expr[float] | float | int) -> CrossExpr:
        """True on step ``t`` iff ``self[t-1] <= other[t-1]`` and ``self[t] > other[t]``."""
        self._require_float("crosses_above")
        right = _as_float_expr(other, "crosses_above")
        return CrossExpr(cast("Expr[float]", self), right, "above")

    def crosses_below(self, other: Expr[float] | float | int) -> CrossExpr:
        """True on step ``t`` iff ``self[t-1] >= other[t-1]`` and ``self[t] < other[t]``."""
        self._require_float("crosses_below")
        right = _as_float_expr(other, "crosses_below")
        return CrossExpr(cast("Expr[float]", self), right, "below")

    # --- Pluggable TA & CS forwarding methods ---

    def _require_float(self, op_name: str) -> None:
        if self.dtype is not ExprDType.FLOAT:
            raise InvalidExprError(
                f"Operation {op_name!r} requires Expr[float], got Expr[{self.dtype.value}]."
            )

    def _require_bool(self, op_name: str) -> None:
        if self.dtype is not ExprDType.BOOL:
            raise InvalidExprError(
                f"Operation {op_name!r} requires Expr[bool], got Expr[{self.dtype.value}]."
            )

    def _call_ta(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self._require_float(name)
        fn = _TA_DISPATCH.get(name)
        if fn is None:
            try:
                importlib.import_module("naughty.ta")
            except ModuleNotFoundError as exc:
                if exc.name != "naughty.ta":
                    raise
            fn = _TA_DISPATCH.get(name)
        if fn is None:
            raise NotImplementedError(
                f"Technical indicator method {name!r} is not registered (naughty.ta unavailable)."
            )
        return fn(self, *args, **kwargs)

    def sma(self, period: int) -> Expr[float]:
        """Simple moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("sma", period))

    def ema(self, period: int) -> Expr[float]:
        """Exponential moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("ema", period))

    def ewma(
        self,
        *,
        alpha: float | None = None,
        span: float | None = None,
        halflife: float | None = None,
        com: float | None = None,
        min_periods: int = 1,
    ) -> Expr[float]:
        """Exponentially weighted moving average parameterized by alpha/span/halflife/com."""
        return cast(
            "Expr[float]",
            self._call_ta(
                "ewma",
                alpha=alpha,
                span=span,
                halflife=halflife,
                com=com,
                min_periods=min_periods,
            ),
        )

    def rma(self, period: int) -> Expr[float]:
        """Wilder's moving average (RMA, ``alpha=1/period``) over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("rma", period))

    def wma(self, period: int) -> Expr[float]:
        """Linearly weighted moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("wma", period))

    def dema(self, period: int) -> Expr[float]:
        """Double exponential moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("dema", period))

    def hma(self, period: int) -> Expr[float]:
        """Hull moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("hma", period))

    def kama(
        self,
        period: int = 10,
        fast_period: int = 2,
        slow_period: int = 30,
    ) -> Expr[float]:
        """Kaufman adaptive moving average."""
        return cast("Expr[float]", self._call_ta("kama", period, fast_period, slow_period))

    def vwma(self, period: int) -> Expr[float]:
        """Volume-weighted moving average over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("vwma", period))

    def rsi(self, period: int) -> Expr[float]:
        """Relative Strength Index (0..100 scale) over ``period`` bars."""
        return cast("Expr[float]", self._call_ta("rsi", period))

    def ret(self, n: int = 1, *, log: bool = False) -> Expr[float]:
        """Simple or log ``n``-bar return."""
        return cast("Expr[float]", self._call_ta("ret", n, log=log))

    def ret_vol(self, n: int, *, log: bool = False) -> Expr[float]:
        """Rolling per-bar sample standard deviation (ddof=1) of 1-bar returns over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("ret_vol", n, log=log))

    def std(self, n: int, *, ddof: int = 1) -> Expr[float]:
        """Rolling standard deviation over ``n`` bars (``ddof=1`` sample or ``ddof=0`` pop)."""
        return cast("Expr[float]", self._call_ta("std", n, ddof=ddof))

    def median(self, n: int) -> Expr[float]:
        """Rolling median over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("median", n))

    def sum(self, n: int) -> Expr[float]:
        """Rolling sum over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("sum", n))

    def zscore(self, n: int) -> Expr[float]:
        """Rolling time-series z-score ``(x - x.sma(n)) / x.std(n)`` over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("zscore", n))

    def min(self, n: int) -> Expr[float]:
        """Rolling minimum over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("min", n))

    def max(self, n: int) -> Expr[float]:
        """Rolling maximum over ``n`` bars."""
        return cast("Expr[float]", self._call_ta("max", n))

    def rolling_beta(self, other: Expr[float] | float | int, n: int) -> Expr[float]:
        """Rolling OLS beta ``Cov_n(self, other) / Var_n(other)`` over ``n`` bars."""
        self._require_float("rolling_beta")
        other_expr = _as_float_expr(other, "rolling_beta")
        return cast("Expr[float]", self._call_ta("rolling_beta", other_expr, n))

    def bbands(
        self,
        period: int = 20,
        k: float = 2.0,
        *,
        ddof: int = 1,
        ma: Literal["sma", "ema"] = "sma",
    ) -> Any:
        """Bollinger Bands ``(upper, mid, lower, width)`` over ``period`` bars."""
        return self._call_ta("bbands", period, k, ddof=ddof, ma=ma)

    def macd(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
    ) -> Any:
        """MACD ``(line, signal, hist)`` over ``(fast_period, slow_period, signal_period)``."""
        return self._call_ta("macd", fast_period, slow_period, signal_period)

    @property
    def cs(self) -> Any:
        """Access cross-sectional universe operators (``rank``, ``zscore``, ``demean``, etc.)."""
        self._require_float("cs")
        if _CS_FACTORY is None:
            try:
                importlib.import_module("naughty.cs")
            except ModuleNotFoundError as exc:
                if exc.name != "naughty.cs":
                    raise
        if _CS_FACTORY is None:
            raise NotImplementedError(
                "Cross-sectional namespace 'cs' is not registered (naughty.cs unavailable)."
            )
        return _CS_FACTORY(cast("Expr[float]", self))

    # --- Arithmetic dunder methods (Expr[float] only) ---

    def __add__(self, other: Expr[float] | float | int) -> Expr[float]:
        self._require_float("+")
        return BinaryExpr(BinaryOp.ADD, self, _as_float_expr(other, "+"))

    def __radd__(self, other: float | int) -> Expr[float]:
        self._require_float("+")
        return BinaryExpr(BinaryOp.ADD, _as_float_expr(other, "+"), self)

    def __sub__(self, other: Expr[float] | float | int) -> Expr[float]:
        self._require_float("-")
        return BinaryExpr(BinaryOp.SUB, self, _as_float_expr(other, "-"))

    def __rsub__(self, other: float | int) -> Expr[float]:
        self._require_float("-")
        return BinaryExpr(BinaryOp.SUB, _as_float_expr(other, "-"), self)

    def __mul__(self, other: Expr[float] | float | int) -> Expr[float]:
        self._require_float("*")
        return BinaryExpr(BinaryOp.MUL, self, _as_float_expr(other, "*"))

    def __rmul__(self, other: float | int) -> Expr[float]:
        self._require_float("*")
        return BinaryExpr(BinaryOp.MUL, _as_float_expr(other, "*"), self)

    def __truediv__(self, other: Expr[float] | float | int) -> Expr[float]:
        self._require_float("/")
        return BinaryExpr(BinaryOp.DIV, self, _as_float_expr(other, "/"))

    def __rtruediv__(self, other: float | int) -> Expr[float]:
        self._require_float("/")
        return BinaryExpr(BinaryOp.DIV, _as_float_expr(other, "/"), self)

    def __pow__(self, other: Expr[float] | float | int) -> Expr[float]:
        self._require_float("**")
        return BinaryExpr(BinaryOp.POW, self, _as_float_expr(other, "**"))

    def __rpow__(self, other: float | int) -> Expr[float]:
        self._require_float("**")
        return BinaryExpr(BinaryOp.POW, _as_float_expr(other, "**"), self)

    def __neg__(self) -> Expr[float]:
        self._require_float("unary -")
        return UnaryExpr(UnaryOp.NEG, self)

    def __pos__(self) -> Expr[float]:
        self._require_float("unary +")
        return cast("Expr[float]", self)

    def __abs__(self) -> Expr[float]:
        return self.abs()

    # --- Ordered comparison dunder methods (Expr[float] -> Expr[bool]) ---

    def __lt__(self, other: Expr[float] | float | int) -> Expr[bool]:
        self._require_float("<")
        return BinaryExpr(BinaryOp.LT, self, _as_float_expr(other, "<"))

    def __le__(self, other: Expr[float] | float | int) -> Expr[bool]:
        self._require_float("<=")
        return BinaryExpr(BinaryOp.LE, self, _as_float_expr(other, "<="))

    def __gt__(self, other: Expr[float] | float | int) -> Expr[bool]:
        self._require_float(">")
        return BinaryExpr(BinaryOp.GT, self, _as_float_expr(other, ">"))

    def __ge__(self, other: Expr[float] | float | int) -> Expr[bool]:
        self._require_float(">=")
        return BinaryExpr(BinaryOp.GE, self, _as_float_expr(other, ">="))

    # --- Equality comparison dunder methods (matching dtype -> Expr[bool]) ---

    @overload
    def __eq__(self, other: Expr[Any] | float | int | bool, /) -> Expr[bool]: ...
    @overload
    def __eq__(self, other: object, /) -> Any: ...
    def __eq__(self, other: object, /) -> Any:
        return self._compare_eq(BinaryOp.EQ, other)

    @overload
    def __ne__(self, other: Expr[Any] | float | int | bool, /) -> Expr[bool]: ...
    @overload
    def __ne__(self, other: object, /) -> Any: ...
    def __ne__(self, other: object, /) -> Any:
        return self._compare_eq(BinaryOp.NE, other)

    def _compare_eq(self, op: BinaryOp, other: object) -> Any:
        op_str = "==" if op is BinaryOp.EQ else "!="
        if isinstance(other, Expr):
            if self.dtype is not other.dtype:
                raise InvalidExprError(
                    f"Operator {op_str!r} requires matching Expr dtypes, "
                    f"got {self.dtype.value} and {other.dtype.value}."
                )
            return BinaryExpr(op, self, other)
        if isinstance(other, bool):
            if self.dtype is not ExprDType.BOOL:
                raise InvalidExprError(
                    f"Operator {op_str!r} cannot compare Expr[{self.dtype.value}] with bool."
                )
            return BinaryExpr(op, self, as_expr(other))
        if isinstance(other, int | float):
            if self.dtype is not ExprDType.FLOAT:
                raise InvalidExprError(
                    f"Operator {op_str!r} cannot compare Expr[{self.dtype.value}] with float/int."
                )
            return BinaryExpr(op, self, as_expr(other))
        return NotImplemented

    # --- Logical dunder methods (Expr[bool] only) ---

    def __and__(self, other: Expr[bool] | bool) -> Expr[bool]:
        self._require_bool("&")
        return BinaryExpr(BinaryOp.AND, self, _as_bool_expr(other, "&"))

    def __rand__(self, other: bool) -> Expr[bool]:
        self._require_bool("&")
        return BinaryExpr(BinaryOp.AND, _as_bool_expr(other, "&"), self)

    def __or__(self, other: Expr[bool] | bool) -> Expr[bool]:
        self._require_bool("|")
        return BinaryExpr(BinaryOp.OR, self, _as_bool_expr(other, "|"))

    def __ror__(self, other: bool) -> Expr[bool]:
        self._require_bool("|")
        return BinaryExpr(BinaryOp.OR, _as_bool_expr(other, "|"), self)

    def __invert__(self) -> Expr[bool]:
        self._require_bool("~")
        return UnaryExpr(UnaryOp.NOT, self)


@dataclass(frozen=True, slots=True, eq=False)
class LiteralExpr[T: (float, bool)](Expr[T]):
    """Constant scalar ``float`` or ``bool`` literal AST node."""

    value: float | bool
    _dtype: ExprDType

    def __post_init__(self) -> None:
        if not isinstance(self._dtype, ExprDType):
            raise InvalidExprError(f"Expected ExprDType, got {self._dtype!r}.")
        if self._dtype is ExprDType.BOOL:
            if not isinstance(self.value, bool):
                raise InvalidExprError(
                    f"BOOL LiteralExpr requires a Python bool value, got {self.value!r}."
                )
        else:
            if isinstance(self.value, bool) or not isinstance(self.value, int | float):
                raise InvalidExprError(
                    f"FLOAT LiteralExpr requires an int or float (not bool), got {self.value!r}."
                )
            fval = float(self.value)
            if fval == 0.0 and not math.isnan(fval):
                fval = 0.0
            object.__setattr__(self, "value", fval)

    @property
    def dtype(self) -> ExprDType:
        return self._dtype

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        return self


@overload
def as_expr[T: (float, bool)](val: Expr[T]) -> Expr[T]: ...
@overload
def as_expr(val: bool) -> LiteralExpr[bool]: ...
@overload
def as_expr(val: int | float) -> LiteralExpr[float]: ...
def as_expr(val: Expr[Any] | float | int | bool) -> Expr[Any]:
    """Convert a Python scalar (``bool``, ``int``, ``float``) or ``Expr`` into an ``Expr``."""
    if isinstance(val, Expr):
        return val
    if isinstance(val, bool):
        return LiteralExpr(val, ExprDType.BOOL)
    if isinstance(val, int | float):
        return LiteralExpr(float(val), ExprDType.FLOAT)
    raise InvalidExprError(
        f"Cannot convert {type(val).__name__!r} to Expr; expected Expr, float, int, or bool."
    )


def _as_float_expr(val: object, op_name: str) -> Expr[float]:
    if isinstance(val, Expr):
        if val.dtype is not ExprDType.FLOAT:
            raise InvalidExprError(
                f"Operation {op_name!r} requires float operands, got Expr[{val.dtype.value}]."
            )
        return cast("Expr[float]", val)
    if isinstance(val, bool):
        raise InvalidExprError(
            f"Operation {op_name!r} requires float operands, got Python bool {val!r}."
        )
    if isinstance(val, int | float):
        return LiteralExpr(float(val), ExprDType.FLOAT)
    raise InvalidExprError(
        f"Operation {op_name!r} requires Expr[float], float, or int, got {type(val).__name__!r}."
    )


def _as_bool_expr(val: object, op_name: str) -> Expr[bool]:
    if isinstance(val, Expr):
        if val.dtype is not ExprDType.BOOL:
            raise InvalidExprError(
                f"Operation {op_name!r} requires bool operands, got Expr[{val.dtype.value}]."
            )
        return cast("Expr[bool]", val)
    if isinstance(val, bool):
        return LiteralExpr(val, ExprDType.BOOL)
    raise InvalidExprError(
        f"Operation {op_name!r} requires Expr[bool] or bool, got {type(val).__name__!r}."
    )


@dataclass(frozen=True, slots=True, eq=False)
class BarField(Expr[float]):
    """Leaf OHLCV bar field (``open``, ``high``, ``low``, ``close``, ``volume``)."""

    field: BarFieldName
    symbol: str | None = None

    def __post_init__(self) -> None:
        if self.field not in _VALID_BAR_FIELDS:
            raise InvalidExprError(
                f"Invalid bar field {self.field!r}; expected one of {sorted(_VALID_BAR_FIELDS)}."
            )
        if self.symbol is not None:
            validate_symbol(self.symbol)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def has_unbound_leaves(self) -> bool:
        return self.symbol is None

    def referenced_symbols(self) -> frozenset[str]:
        if self.symbol is None:
            return frozenset()
        return frozenset((self.symbol,))

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if self.symbol is not None:
            return self
        return type(self)(self.field, symbol=symbol)

    def __getitem__(self, symbol: str) -> BarField:
        """Leaf-only shorthand ``field['SYM']`` equivalent to ``field.on('SYM')``."""
        return self.on(symbol)


open_: BarField = BarField("open")
high: BarField = BarField("high")
low: BarField = BarField("low")
close: BarField = BarField("close")
volume: BarField = BarField("volume")


@dataclass(frozen=True, slots=True, eq=False)
class StreamField(Expr[float]):
    """Leaf auxiliary float64 stream (e.g. ``oi``, ``premium``, ``l1_depth_usd``, custom)."""

    name: str
    symbol: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name != self.name.strip():
            raise InvalidExprError(
                "Stream name must be a non-empty string without surrounding whitespace, "
                f"got {self.name!r}."
            )
        if self.symbol is not None:
            validate_symbol(self.symbol)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def has_unbound_leaves(self) -> bool:
        return self.symbol is None

    def referenced_symbols(self) -> frozenset[str]:
        if self.symbol is None:
            return frozenset()
        return frozenset((self.symbol,))

    def required_streams(self) -> frozenset[str]:
        if self.name in _VALID_BAR_FIELDS:
            return frozenset()
        return frozenset((self.name,))

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if self.symbol is not None:
            return self
        return type(self)(self.name, symbol=symbol)

    def __getitem__(self, symbol: str) -> StreamField:
        """Leaf-only shorthand ``stream['SYM']`` equivalent to ``stream.on('SYM')``."""
        return self.on(symbol)


def stream(name: str, symbol: str | None = None) -> BarField | StreamField:
    """Reference any named OHLCV or auxiliary float64 stream (e.g. ``nt.stream('oi')``)."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise InvalidExprError(
            "stream() name must be a non-empty string without surrounding whitespace, "
            f"got {name!r}."
        )
    if name in _VALID_BAR_FIELDS:
        return BarField(cast("BarFieldName", name), symbol=symbol)
    return StreamField(name=name, symbol=symbol)


@dataclass(frozen=True, slots=True, eq=False)
class SessionClockExpr(Expr[bool]):
    """DST-aware session window predicate evaluated causally from bar ``ts_event``."""

    tz: str = "America/New_York"
    start: str = "17:00"
    end: str = "09:24"
    exclude: tuple[tuple[str, str], ...] = ()
    sunday_start: str | None = None
    skip_half_hour: bool = False
    weekdays: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        resolve_zoneinfo(self.tz)
        canon_start, _ = parse_clock_time_sec(self.start)
        canon_end, _ = parse_clock_time_sec(self.end)
        object.__setattr__(self, "start", canon_start)
        object.__setattr__(self, "end", canon_end)

        norm_excl: list[tuple[str, str]] = []
        for item in self.exclude:
            if not isinstance(item, tuple) or len(item) != 2:
                raise InvalidExprError(
                    f"SessionClockExpr.exclude entries must be (start, end) pairs, got {item!r}."
                )
            lo_str, _ = parse_clock_time_sec(item[0])
            hi_str, _ = parse_clock_time_sec(item[1])
            norm_excl.append((lo_str, hi_str))
        object.__setattr__(self, "exclude", tuple(norm_excl))

        if self.sunday_start is not None:
            canon_sun, _ = parse_clock_time_sec(self.sunday_start)
            object.__setattr__(self, "sunday_start", canon_sun)

        if not isinstance(self.skip_half_hour, bool):
            raise InvalidExprError(f"skip_half_hour must be a bool, got {self.skip_half_hour!r}.")

        if self.weekdays is not None:
            norm_days: list[int] = []
            for d in self.weekdays:
                if isinstance(d, bool) or not isinstance(d, int) or not (0 <= d <= 6):
                    raise InvalidExprError(
                        f"weekdays entries must be ints in 0..6 (Mon..Sun), got {d!r}."
                    )
                if d not in norm_days:
                    norm_days.append(d)
            if not norm_days:
                raise InvalidExprError("weekdays cannot be empty when specified.")
            object.__setattr__(self, "weekdays", tuple(sorted(norm_days)))

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        return self

    def evaluate_ts_ns(self, ts_event_ns: int, tf_ns: int = 0) -> bool:
        """Evaluate this DST-aware session clock causally for bar close ``ts_event_ns``."""
        zone = resolve_zoneinfo(self.tz)
        dt_local = datetime.fromtimestamp(ts_event_ns / 1_000_000_000.0, tz=UTC).astimezone(zone)
        if self.weekdays is not None and dt_local.weekday() not in self.weekdays:
            return False

        sec_of_day = dt_local.hour * 3600 + dt_local.minute * 60 + dt_local.second
        _, start_sec = parse_clock_time_sec(self.start)
        _, end_sec = parse_clock_time_sec(self.end)

        if start_sec <= end_sec:
            in_win = start_sec <= sec_of_day <= end_sec
        else:
            in_win = sec_of_day >= start_sec or sec_of_day <= end_sec
        if not in_win:
            return False

        if self.sunday_start is not None and dt_local.weekday() == 6:
            _, sun_sec = parse_clock_time_sec(self.sunday_start)
            if sec_of_day < sun_sec:
                return False

        for lo_s, hi_s in self.exclude:
            _, lo_sec = parse_clock_time_sec(lo_s)
            _, hi_sec = parse_clock_time_sec(hi_s)
            if lo_sec <= hi_sec:
                if lo_sec <= sec_of_day < hi_sec:
                    return False
            elif sec_of_day >= lo_sec or sec_of_day < hi_sec:
                return False

        if self.skip_half_hour:
            open_ns = ts_event_ns - tf_ns if tf_ns > 0 else ts_event_ns
            dt_open = datetime.fromtimestamp(open_ns / 1_000_000_000.0, tz=UTC).astimezone(zone)
            if (dt_open.minute % 30) == 0 and dt_open.second == 0:
                return False

        return True


def in_session(
    tz: str = "America/New_York",
    start: str = "17:00",
    end: str = "09:24",
    *,
    exclude: Sequence[tuple[str, str] | str] = (),
    sunday_start: str | None = None,
    skip_half_hour: bool = False,
    weekdays: Sequence[int] | None = None,
) -> SessionClockExpr:
    """Build a DST-aware ``Expr[bool]`` session clock evaluated causally from bar ``ts_event``.

    ``exclude`` accepts ``(start, end)`` 2-tuples or ``'HH:MM-HH:MM'`` strings.
    """
    if isinstance(exclude, str | bytes):
        raise InvalidExprError(
            "in_session(exclude=...) must be a sequence of (start, end) pairs or 'HH:MM-HH:MM' "
            f"strings, not a bare {type(exclude).__name__}."
        )
    parsed_excl: list[tuple[str, str]] = []
    for item in exclude:
        if isinstance(item, str):
            parts = item.split("-")
            if len(parts) != 2:
                raise InvalidExprError(
                    f"Invalid exclude range string {item!r}; expected 'HH:MM-HH:MM'."
                )
            parsed_excl.append((parts[0].strip(), parts[1].strip()))
        elif isinstance(item, Sequence) and len(item) == 2:
            parsed_excl.append((str(item[0]), str(item[1])))
        else:
            raise InvalidExprError(
                f"Invalid exclude entry {item!r}; expected (start, end) pair or 'HH:MM-HH:MM'."
            )
    days_tup = tuple(weekdays) if weekdays is not None else None
    return SessionClockExpr(
        tz=tz,
        start=start,
        end=end,
        exclude=tuple(parsed_excl),
        sunday_start=sunday_start,
        skip_half_hour=skip_half_hour,
        weekdays=days_tup,
    )


@dataclass(frozen=True, slots=True, eq=False)
class UnaryExpr[T: (float, bool)](Expr[T]):
    """Unary arithmetic, math, logical negation, or boolean-to-float cast AST node."""

    op: UnaryOp
    operand: Expr[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.op, UnaryOp):
            raise InvalidExprError(f"Expected UnaryOp, got {self.op!r}.")
        if not isinstance(self.operand, Expr):
            raise InvalidExprError(f"Expected Expr operand, got {type(self.operand).__name__!r}.")
        match self.op:
            case UnaryOp.NEG | UnaryOp.ABS | UnaryOp.LOG:
                if self.operand.dtype is not ExprDType.FLOAT:
                    raise InvalidExprError(
                        f"Unary op {self.op.value!r} requires Expr[float], "
                        f"got Expr[{self.operand.dtype.value}]."
                    )
            case UnaryOp.NOT | UnaryOp.AS_FLOAT:
                if self.operand.dtype is not ExprDType.BOOL:
                    raise InvalidExprError(
                        f"Unary op {self.op.value!r} requires Expr[bool], "
                        f"got Expr[{self.operand.dtype.value}]."
                    )

    @property
    def dtype(self) -> ExprDType:
        if self.op is UnaryOp.NOT:
            return ExprDType.BOOL
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.op, self.operand.rebind_symbol(symbol))


@dataclass(frozen=True, slots=True, eq=False)
class BinaryExpr[T: (float, bool)](Expr[T]):
    """Binary arithmetic, comparison, or logical AST node."""

    op: BinaryOp
    left: Expr[Any]
    right: Expr[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.op, BinaryOp):
            raise InvalidExprError(f"Expected BinaryOp, got {self.op!r}.")
        if not isinstance(self.left, Expr) or not isinstance(self.right, Expr):
            raise InvalidExprError("BinaryExpr operands must both be Expr instances.")
        if self.op in ARITHMETIC_BINARY_OPS or self.op in ORDERED_COMPARISON_OPS:
            if self.left.dtype is not ExprDType.FLOAT or self.right.dtype is not ExprDType.FLOAT:
                raise InvalidExprError(
                    f"Binary op {self.op.value!r} requires float operands, "
                    f"got ({self.left.dtype.value}, {self.right.dtype.value})."
                )
        elif self.op in EQUALITY_COMPARISON_OPS:
            if self.left.dtype is not self.right.dtype:
                raise InvalidExprError(
                    f"Binary op {self.op.value!r} requires matching operand dtypes, "
                    f"got ({self.left.dtype.value}, {self.right.dtype.value})."
                )
        elif self.op in LOGICAL_BINARY_OPS and (
            self.left.dtype is not ExprDType.BOOL or self.right.dtype is not ExprDType.BOOL
        ):
            raise InvalidExprError(
                f"Binary op {self.op.value!r} requires bool operands, "
                f"got ({self.left.dtype.value}, {self.right.dtype.value})."
            )

    @property
    def dtype(self) -> ExprDType:
        if self.op in ARITHMETIC_BINARY_OPS:
            return ExprDType.FLOAT
        return ExprDType.BOOL

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.left, self.right)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.op,
            self.left.rebind_symbol(symbol),
            self.right.rebind_symbol(symbol),
        )


@dataclass(frozen=True, slots=True, eq=False)
class ClipExpr(Expr[float]):
    """Clamp a float expression between optional ``lower`` and ``upper`` scalar bounds."""

    operand: Expr[float]
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Expr) or self.operand.dtype is not ExprDType.FLOAT:
            raise InvalidExprError("ClipExpr operand must be an Expr[float].")
        if self.lower is None and self.upper is None:
            raise InvalidExprError("clip() requires at least one of lower or upper.")
        norm_lower: float | None = None
        norm_upper: float | None = None
        if self.lower is not None:
            if isinstance(self.lower, bool) or not isinstance(self.lower, int | float):
                raise InvalidExprError(f"clip() lower must be float or None, got {self.lower!r}.")
            norm_lower = float(self.lower)
            if math.isnan(norm_lower):
                raise InvalidExprError("clip() lower bound cannot be NaN.")
            if norm_lower == 0.0:
                norm_lower = 0.0
            object.__setattr__(self, "lower", norm_lower)
        if self.upper is not None:
            if isinstance(self.upper, bool) or not isinstance(self.upper, int | float):
                raise InvalidExprError(f"clip() upper must be float or None, got {self.upper!r}.")
            norm_upper = float(self.upper)
            if math.isnan(norm_upper):
                raise InvalidExprError("clip() upper bound cannot be NaN.")
            if norm_upper == 0.0:
                norm_upper = 0.0
            object.__setattr__(self, "upper", norm_upper)
        if norm_lower is not None and norm_upper is not None and norm_lower > norm_upper:
            raise InvalidExprError(
                f"clip() lower bound ({norm_lower}) cannot exceed upper bound ({norm_upper})."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.operand.rebind_symbol(symbol), self.lower, self.upper)


@dataclass(frozen=True, slots=True, eq=False)
class LagExpr[T: (float, bool)](Expr[T]):
    """Strictly causal backward shift by ``steps >= 1`` evaluation steps."""

    operand: Expr[T]
    steps: int

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Expr):
            raise InvalidExprError("LagExpr operand must be an Expr.")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise InvalidExprError(
                f"lag(steps) requires an integer >= 1 for strict causality, got {self.steps!r}."
            )

    @property
    def dtype(self) -> ExprDType:
        return self.operand.dtype

    def intrinsic_warmup(self) -> int:
        return self.steps

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.operand.rebind_symbol(symbol), self.steps)


@dataclass(frozen=True, slots=True, eq=False)
class CrossExpr(Expr[bool]):
    """Causal finite two-step crossover detector (``above`` or ``below``)."""

    left: Expr[float]
    right: Expr[float]
    direction: CrossDirection

    def __post_init__(self) -> None:
        if not isinstance(self.left, Expr) or self.left.dtype is not ExprDType.FLOAT:
            raise InvalidExprError("CrossExpr left operand must be Expr[float].")
        if not isinstance(self.right, Expr) or self.right.dtype is not ExprDType.FLOAT:
            raise InvalidExprError("CrossExpr right operand must be Expr[float].")
        if self.direction not in ("above", "below"):
            raise InvalidExprError(
                f"CrossExpr direction must be 'above' or 'below', got {self.direction!r}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def intrinsic_warmup(self) -> int:
        return 1

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.left, self.right)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.left.rebind_symbol(symbol),
            self.right.rebind_symbol(symbol),
            self.direction,
        )


@dataclass(frozen=True, slots=True, eq=False)
class HoldExpr(Expr[bool]):
    """Stateful SR-latch boolean expression initialized to ``False``."""

    enter: Expr[bool]
    exit: Expr[bool]
    on_conflict: HoldConflict = HoldConflict.EXIT

    def __post_init__(self) -> None:
        if not isinstance(self.enter, Expr) or self.enter.dtype is not ExprDType.BOOL:
            raise InvalidExprError("HoldExpr enter must be Expr[bool].")
        if not isinstance(self.exit, Expr) or self.exit.dtype is not ExprDType.BOOL:
            raise InvalidExprError("HoldExpr exit must be Expr[bool].")
        if not isinstance(self.on_conflict, HoldConflict):
            raise InvalidExprError(
                f"HoldExpr on_conflict must be a HoldConflict enum, got {self.on_conflict!r}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.enter, self.exit)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(
            self.enter.rebind_symbol(symbol),
            self.exit.rebind_symbol(symbol),
            self.on_conflict,
        )


@dataclass(frozen=True, slots=True, eq=False)
class CooldownExpr(Expr[bool]):
    """Causal greedy non-retriggering refractory cooldown on ``Expr[bool]``."""

    source: Expr[bool]
    bars: int

    def __post_init__(self) -> None:
        if not isinstance(self.source, Expr) or self.source.dtype is not ExprDType.BOOL:
            raise InvalidExprError("CooldownExpr source must be Expr[bool].")
        if isinstance(self.bars, bool) or not isinstance(self.bars, int) or self.bars < 1:
            raise InvalidExprError(f"cooldown(bars) requires an integer >= 1, got {self.bars!r}.")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.source.rebind_symbol(symbol), self.bars)


@dataclass(frozen=True, slots=True, eq=False)
class WhenExpr[T: (float, bool)](Expr[T]):
    """Exhaustive piecewise conditional expression ``when(c1, v1)...otherwise(default)``."""

    branches: tuple[tuple[Expr[bool], Expr[T]], ...]
    otherwise_val: Expr[T]

    def __post_init__(self) -> None:
        if not isinstance(self.branches, tuple) or len(self.branches) == 0:
            raise InvalidExprError("WhenExpr requires a non-empty tuple of (cond, val) branches.")
        if not isinstance(self.otherwise_val, Expr):
            raise InvalidExprError("WhenExpr otherwise_val must be an Expr.")
        expected_dtype = self.otherwise_val.dtype
        for idx, item in enumerate(self.branches):
            if not isinstance(item, tuple) or len(item) != 2:
                raise InvalidExprError(f"WhenExpr branch {idx} must be a (cond, val) 2-tuple.")
            cond, val = item
            if not isinstance(cond, Expr) or cond.dtype is not ExprDType.BOOL:
                raise InvalidExprError(f"WhenExpr branch {idx} condition must be Expr[bool].")
            if not isinstance(val, Expr) or val.dtype is not expected_dtype:
                raise InvalidExprError(
                    f"WhenExpr branch {idx} value dtype "
                    f"({val.dtype.value if isinstance(val, Expr) else type(val).__name__}) "
                    f"does not match otherwise dtype ({expected_dtype.value})."
                )

    @property
    def dtype(self) -> ExprDType:
        return self.otherwise_val.dtype

    def children(self) -> tuple[Expr[Any], ...]:
        flat: list[Expr[Any]] = []
        for cond, val in self.branches:
            flat.append(cond)
            flat.append(val)
        flat.append(self.otherwise_val)
        return tuple(flat)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        rebound_branches = tuple(
            (cond.rebind_symbol(symbol), val.rebind_symbol(symbol)) for cond, val in self.branches
        )
        return type(self)(rebound_branches, self.otherwise_val.rebind_symbol(symbol))


@dataclass(frozen=True, slots=True)
class WhenBuilder[T: (float, bool)]:
    """Intermediate immutable builder for ``nt.when(cond, val)...otherwise(default)``.

    ``WhenBuilder`` is intentionally NOT an ``Expr``; calling ``.otherwise(...)`` is required to
    produce an exhaustive ``WhenExpr[T]``.
    """

    branches: tuple[tuple[Expr[bool], Expr[T]], ...]
    _value_dtype: ExprDType

    def __post_init__(self) -> None:
        if not self.branches:
            raise InvalidExprError("WhenBuilder requires at least one branch.")
        for idx, (cond, val) in enumerate(self.branches):
            if not isinstance(cond, Expr) or cond.dtype is not ExprDType.BOOL:
                raise InvalidExprError(f"WhenBuilder branch {idx} condition must be Expr[bool].")
            if not isinstance(val, Expr) or val.dtype is not self._value_dtype:
                raise InvalidExprError(
                    f"WhenBuilder branch {idx} value must have dtype {self._value_dtype.value}."
                )

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "WhenBuilder cannot be evaluated as a Python bool; "
            "call .otherwise(default) to finalize into an Expr."
        )

    @overload
    def when(
        self: WhenBuilder[float],
        cond: Expr[bool] | bool,
        val: Expr[float] | float | int,
    ) -> WhenBuilder[float]: ...
    @overload
    def when(
        self: WhenBuilder[bool],
        cond: Expr[bool] | bool,
        val: Expr[bool] | bool,
    ) -> WhenBuilder[bool]: ...
    def when(
        self,
        cond: Expr[bool] | bool,
        val: Expr[Any] | float | int | bool,
    ) -> WhenBuilder[Any]:
        """Append another ``(cond, val)`` branch with identical value dtype."""
        cond_expr = _as_bool_expr(cond, "when")
        val_expr = as_expr(val)
        if val_expr.dtype is not self._value_dtype:
            raise InvalidExprError(
                f"when() branch value dtype ({val_expr.dtype.value}) must match "
                f"initial branch dtype ({self._value_dtype.value})."
            )
        return WhenBuilder((*self.branches, (cond_expr, val_expr)), self._value_dtype)

    @overload
    def otherwise(
        self: WhenBuilder[float],
        default: Expr[float] | float | int,
    ) -> WhenExpr[float]: ...
    @overload
    def otherwise(
        self: WhenBuilder[bool],
        default: Expr[bool] | bool,
    ) -> WhenExpr[bool]: ...
    def otherwise(self, default: Expr[Any] | float | int | bool) -> WhenExpr[Any]:
        """Finalize piecewise branches with an exhaustive fallback value into a ``WhenExpr``."""
        default_expr = as_expr(default)
        if default_expr.dtype is not self._value_dtype:
            raise InvalidExprError(
                f"otherwise() value dtype ({default_expr.dtype.value}) must match "
                f"branch dtype ({self._value_dtype.value})."
            )
        return WhenExpr(self.branches, default_expr)


@dataclass(frozen=True, slots=True, eq=False)
class TimeframeExpr[T: (float, bool)](Expr[T]):
    """Evaluate ``operand`` on closed bars of ``timeframe`` and hold across base steps."""

    operand: Expr[T]
    timeframe: str

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Expr):
            raise InvalidExprError("TimeframeExpr operand must be an Expr.")
        parse_timeframe_ns(self.timeframe)
        if self.operand.has_tf_node():
            raise InvalidExprError(
                f"Nested .tf() expressions are forbidden: operand already contains a .tf() node "
                f"when wrapping with .tf({self.timeframe!r})."
            )

    @property
    def dtype(self) -> ExprDType:
        return self.operand.dtype

    def has_tf_node(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        return type(self)(self.operand.rebind_symbol(symbol), self.timeframe)


# --- Top-level DSL helper functions ---


def bps(x: float | int) -> float:
    """Convert basis points to decimal ratio scale (``bps(4) == 0.0004``)."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        raise InvalidExprError(f"bps() requires a numeric float or int, got {x!r}.")
    return float(x) * 1e-4


def all_of(*conds: Expr[bool] | bool) -> Expr[bool]:
    """Precedence-safe logical conjunction across one or more boolean conditions."""
    if not conds:
        raise InvalidExprError("all_of() requires at least one boolean condition.")
    acc = _as_bool_expr(conds[0], "all_of")
    for cond in conds[1:]:
        acc = BinaryExpr(BinaryOp.AND, acc, _as_bool_expr(cond, "all_of"))
    return acc


def any_of(*conds: Expr[bool] | bool) -> Expr[bool]:
    """Precedence-safe logical disjunction across one or more boolean conditions."""
    if not conds:
        raise InvalidExprError("any_of() requires at least one boolean condition.")
    acc = _as_bool_expr(conds[0], "any_of")
    for cond in conds[1:]:
        acc = BinaryExpr(BinaryOp.OR, acc, _as_bool_expr(cond, "any_of"))
    return acc


def not_(cond: Expr[bool] | bool) -> Expr[bool]:
    """Precedence-safe logical negation of a boolean condition."""
    return UnaryExpr(UnaryOp.NOT, _as_bool_expr(cond, "not_"))


@overload
def when(cond: Expr[bool] | bool, val: bool) -> WhenBuilder[bool]: ...
@overload
def when(cond: Expr[bool] | bool, val: Expr[bool]) -> WhenBuilder[bool]: ...
@overload
def when(cond: Expr[bool] | bool, val: Expr[float] | float | int) -> WhenBuilder[float]: ...
def when(cond: Expr[bool] | bool, val: Expr[Any] | float | int | bool) -> WhenBuilder[Any]:
    """Start a piecewise conditional expression ``when(cond, val)...otherwise(default)``."""
    cond_expr = _as_bool_expr(cond, "when")
    val_expr = as_expr(val)
    return WhenBuilder(((cond_expr, val_expr),), val_expr.dtype)


def hold(
    enter: Expr[bool] | bool,
    exit: Expr[bool] | bool,
    *,
    on_conflict: HoldConflictLiteral | HoldConflict = "exit",
) -> HoldExpr:
    """Construct a stateful SR-latch ``HoldExpr`` initialized to ``False``."""
    enter_expr = _as_bool_expr(enter, "hold")
    exit_expr = _as_bool_expr(exit, "hold")
    if isinstance(on_conflict, HoldConflict):
        conflict_enum = on_conflict
    elif on_conflict == "exit":
        conflict_enum = HoldConflict.EXIT
    elif on_conflict == "enter":
        conflict_enum = HoldConflict.ENTER
    else:
        raise InvalidExprError(
            f"hold() on_conflict must be 'exit', 'enter', or HoldConflict, got {on_conflict!r}."
        )
    return HoldExpr(enter=enter_expr, exit=exit_expr, on_conflict=conflict_enum)


def cooldown(source: Expr[bool], bars: int) -> CooldownExpr:
    """Construct a causal greedy ``CooldownExpr`` suppressing re-triggers for ``bars - 1`` bars."""
    return CooldownExpr(source=source, bars=bars)


__all__ = [
    "ARITHMETIC_BINARY_OPS",
    "COMPARISON_BINARY_OPS",
    "EQUALITY_COMPARISON_OPS",
    "LOGICAL_BINARY_OPS",
    "ORDERED_COMPARISON_OPS",
    "BarField",
    "BarFieldName",
    "BinaryExpr",
    "BinaryOp",
    "ClipExpr",
    "CompilationError",
    "CooldownExpr",
    "CrossDirection",
    "CrossExpr",
    "Expr",
    "ExprDType",
    "ExprKey",
    "HoldConflict",
    "HoldConflictLiteral",
    "HoldExpr",
    "InvalidExprError",
    "LagExpr",
    "LiteralExpr",
    "NaughtyError",
    "ScopedExprKey",
    "SessionClockExpr",
    "StreamField",
    "TimeframeExpr",
    "TimeframeUnit",
    "UnaryExpr",
    "UnaryOp",
    "WhenBuilder",
    "WhenExpr",
    "all_of",
    "any_of",
    "as_expr",
    "bps",
    "close",
    "cooldown",
    "high",
    "hold",
    "in_session",
    "low",
    "not_",
    "open_",
    "parse_clock_time_sec",
    "parse_timeframe_ns",
    "parse_timeframe_spec",
    "register_cs_factory",
    "register_ta_method",
    "register_ta_methods",
    "resolve_zoneinfo",
    "stream",
    "validate_symbol",
    "volume",
    "when",
]
