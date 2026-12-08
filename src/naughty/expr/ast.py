"""Immutable, statically typed 5D expression AST and scoped CSE primitives."""

import importlib
import math
import sys
from dataclasses import dataclass, field, fields
from enum import StrEnum
from functools import lru_cache
from typing import Any, Literal, NoReturn, Self, cast, overload
lazy from collections.abc import Callable, Mapping

from naughty.expr.errors import InvalidExprError
from naughty.expr.validation import (
    OHLCV_BAR_FIELDS,
    BarFieldName,
    parse_timeframe_ns,
    require_int_ge,
    validate_symbol,
)
lazy from naughty.cs import CrossSection
lazy from naughty.ta import BBandsOutput, MacdOutput

type CrossDirection = Literal["above", "below"]
type HoldConflictLiteral = Literal["exit", "enter"]


class ExprDType(StrEnum):
    """Runtime value domain of an Expr node."""

    FLOAT = "float"
    BOOL = "bool"


class BinaryOp(StrEnum):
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


class UnaryOp(StrEnum):
    """Unary operators supported by UnaryExpr."""

    NEG = "neg"
    ABS = "abs"
    LOG = "log"
    NOT = "not"
    AS_FLOAT = "as_float"


class HoldConflict(StrEnum):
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

_TA_DISPATCH: dict[str, Callable[..., Any]] = {}
_CS_FACTORY: Callable[[Expr[float]], CrossSection] | None = None


def register_ta_method(name: str, fn: Callable[..., Any]) -> None:
    """Register a technical-analysis method ``fn(self_expr, *args, **kwargs)`` on ``Expr``."""
    _TA_DISPATCH[name] = fn


def register_ta_methods(methods: Mapping[str, Callable[..., Any]]) -> None:
    """Register multiple technical-analysis method implementations on ``Expr``."""
    _TA_DISPATCH.update(methods)


def register_cs_factory(factory: Callable[[Expr[float]], Any] | None) -> None:
    """Register the ``CrossSection`` namespace factory for ``Expr[float].cs``."""
    globals()["_CS_FACTORY"] = factory
    pkg: Any = sys.modules.get("naughty.expr")
    if pkg is not None and pkg is not sys.modules.get(__name__):
        pkg._CS_FACTORY = factory


def require_float_expr(expr: object, label: str) -> Expr[float]:
    """Validate that ``expr`` is an ``Expr[float]`` instance."""
    if not isinstance(expr, Expr) or expr.dtype is not ExprDType.FLOAT:
        raise InvalidExprError(f"{label} requires an Expr[float], got {expr!r}.")
    return cast("Expr[float]", expr)


def require_bool_expr(expr: object, label: str) -> Expr[bool]:
    """Validate that ``expr`` is an ``Expr[bool]`` instance."""
    if not isinstance(expr, Expr) or expr.dtype is not ExprDType.BOOL:
        raise InvalidExprError(f"{label} requires an Expr[bool], got {expr!r}.")
    return cast("Expr[bool]", expr)


def _try_import_optional(module_name: str) -> None:
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise


def _validate_stream_name(name: str, label: str) -> None:
    if not isinstance(name, str) or not name or name != name.strip():
        raise InvalidExprError(
            f"{label} must be a non-empty string without surrounding whitespace, got {name!r}."
        )


def _rebind_field_value(val: Any, symbol: str) -> Any:
    if isinstance(val, Expr):
        return val.rebind_symbol(symbol)
    if isinstance(val, tuple):
        return tuple(_rebind_field_value(item, symbol) for item in val)
    return val


def _rebind_projected_fields(
    exprs: tuple[Expr[float], ...],
    field_cls: type[Any],
    symbol: str,
) -> tuple[Expr[float], ...]:
    """Rebind projected multi-output struct fields to ``symbol`` while keeping shared CSE root."""
    if not exprs:
        return ()
    tf_name: str | None = None
    inner = exprs
    if all(isinstance(e, TimeframeExpr) for e in exprs):
        tf_exprs = cast("tuple[TimeframeExpr[float], ...]", exprs)
        if len({e.timeframe for e in tf_exprs}) == 1:
            tf_name = tf_exprs[0].timeframe
            inner = tuple(e.operand for e in tf_exprs)
    if all(isinstance(e, field_cls) for e in inner):
        proj = cast("tuple[Any, ...]", inner)
        root = proj[0].root
        if all(e.root is root for e in proj[1:]):
            bound_root = root.on(symbol)
            rebound: tuple[Expr[float], ...] = tuple(
                field_cls(bound_root, e.field_name) for e in proj
            )
            return (
                tuple(TimeframeExpr(e, tf_name) for e in rebound)
                if tf_name is not None
                else rebound
            )
    return tuple(e.on(symbol) for e in exprs)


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


@lru_cache(maxsize=256)
def _get_compare_field_names(cls: type[Expr[Any]]) -> tuple[str, ...]:
    return tuple(f.name for f in fields(cls) if f.compare)


@lru_cache(maxsize=256)
def _get_init_field_names(cls: type[Expr[Any]]) -> tuple[str, ...]:
    return tuple(f.name for f in fields(cls) if f.init)


class _ExprMeta(type):
    """Metaclass ensuring ``@dataclass`` never overwrites DSL ``==``/``!=``/``__hash__``."""

    def __setattr__(cls, name: str, value: Any, /) -> None:
        if name in ("__eq__", "__ne__", "__hash__") and "Expr" in globals():
            base_expr = globals()["Expr"]
            if (
                cls is not base_expr
                and issubclass(cls, base_expr)
                and value is not getattr(base_expr, name)
            ):
                return
        super().__setattr__(name, value)


@dataclass(frozen=True, slots=True, eq=False)
class Expr[T: (float, bool)](metaclass=_ExprMeta):
    """Immutable, statically typed AST base class for ``Expr[float]`` and ``Expr[bool]``.

    Subclass Contract (for ``ta`` / ``cs`` / user nodes):
    - Decorate concrete nodes with ``@dataclass(frozen=True, slots=True, eq=False)``
      (``_ExprMeta`` and ``__init_subclass__`` also guard DSL ``==``/``!=`` and structural
      ``__hash__`` if ``eq=False`` or ``slots=True`` is omitted).
    - Implement ``dtype``, ``children()``, and ``rebind_symbol()`` (if ``children()`` is non-empty),
      plus ``intrinsic_warmup()`` or ``is_cs_node()`` when applicable.
    """

    _cached_hash: int | None = field(default=None, init=False, repr=False, compare=False)
    _cached_meta: tuple[bool, bool, bool, frozenset[str], frozenset[str]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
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
        cached = getattr(self, "_cached_hash", None)
        if cached is not None:
            return cached
        cls = type(self)
        field_keys = tuple(
            _field_structural_key(getattr(self, name)) for name in _get_compare_field_names(cls)
        )
        h = hash((cls, field_keys))
        object.__setattr__(self, "_cached_hash", h)
        return h

    def structural_eq(self, other: object) -> bool:
        """Return ``True`` iff ``self`` and ``other`` are structurally identical AST nodes."""
        if self is other:
            return True
        cls = type(self)
        if cls is not type(other):
            return False
        if hash(self) != hash(other):
            return False
        return all(
            _field_structural_eq(getattr(self, name), getattr(other, name))
            for name in _get_compare_field_names(cls)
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

    def _subtree_meta(self) -> tuple[bool, bool, bool, frozenset[str], frozenset[str]]:
        """Cached ``(has_unbound, has_cs, has_tf, referenced_symbols, required_streams)``."""
        meta = getattr(self, "_cached_meta", None)
        if meta is not None:
            return meta
        kids = self.children()
        if not kids:
            meta = (False, self.is_cs_node(), False, frozenset(), frozenset())
        else:
            meta = (
                any(c.has_unbound_leaves() for c in kids),
                self.is_cs_node() or any(c.has_cs_node() for c in kids),
                any(c.has_tf_node() for c in kids),
                frozenset().union(*(c.referenced_symbols() for c in kids)),
                frozenset().union(*(c.required_streams() for c in kids)),
            )
        object.__setattr__(self, "_cached_meta", meta)
        return meta

    def has_cs_node(self) -> bool:
        """Return ``True`` if this subtree contains any cross-sectional (``.cs``) operator."""
        return self._subtree_meta()[1]

    def has_unbound_leaves(self) -> bool:
        """Return ``True`` if this subtree contains at least one unbound leaf (e.g. ``close``)."""
        return self._subtree_meta()[0]

    def referenced_symbols(self) -> frozenset[str]:
        """Return all explicit ``.on('SYM')`` / ``field['SYM']`` symbol aliases in this subtree."""
        return self._subtree_meta()[3]

    def required_streams(self) -> frozenset[str]:
        """Return all non-OHLCV auxiliary stream names referenced in this subtree."""
        return self._subtree_meta()[4]

    def has_tf_node(self) -> bool:
        """Return ``True`` if this subtree contains any ``.tf(...)`` timeframe node."""
        return self._subtree_meta()[2]

    def rebind_symbol(self, symbol: str) -> Self:
        """Bind unbound leaf bar fields in this subtree to ``symbol``, preserving bound nodes."""
        validate_symbol(symbol)
        if not self.has_unbound_leaves():
            return self
        cls = type(self)
        return cls(
            **{
                name: _rebind_field_value(getattr(self, name), symbol)
                for name in _get_init_field_names(cls)
            }
        )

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

    def value_when(
        self,
        cond: Expr[bool] | bool,
        *,
        reset: Expr[bool] | bool | None = None,
    ) -> ValueWhenExpr:
        """Latch this float expression whenever ``cond`` is True (optionally reset to NaN)."""
        self._require_float("value_when")
        return value_when(cast("Expr[float]", self), cond, reset=reset)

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
            _try_import_optional("naughty.ta.builders")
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
    ) -> BBandsOutput:
        """Bollinger Bands ``(upper, mid, lower, width)`` over ``period`` bars."""
        return cast("BBandsOutput", self._call_ta("bbands", period, k, ddof=ddof, ma=ma))

    def macd(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
    ) -> MacdOutput:
        """MACD ``(line, signal, hist)`` over ``(fast_period, slow_period, signal_period)``."""
        return cast("MacdOutput", self._call_ta("macd", fast_period, slow_period, signal_period))

    @property
    def cs(self) -> CrossSection:
        """Access cross-sectional universe operators (``rank``, ``zscore``, ``demean``, etc.)."""
        self._require_float("cs")
        if _CS_FACTORY is None:
            _try_import_optional("naughty.cs")
        if _CS_FACTORY is None:
            raise NotImplementedError(
                "Cross-sectional namespace 'cs' is not registered (naughty.cs unavailable)."
            )
        return _CS_FACTORY(cast("Expr[float]", self))

    # --- Arithmetic dunder methods (Expr[float] only) ---

    def _bin_float(
        self,
        op: BinaryOp,
        sym: str,
        other: Expr[float] | float | int,
        *,
        reflected: bool = False,
    ) -> BinaryExpr[Any]:
        self._require_float(sym)
        rhs = _as_float_expr(other, sym)
        return BinaryExpr(op, rhs, self) if reflected else BinaryExpr(op, self, rhs)

    def _bin_bool(
        self,
        op: BinaryOp,
        sym: str,
        other: Expr[bool] | bool,
        *,
        reflected: bool = False,
    ) -> BinaryExpr[bool]:
        self._require_bool(sym)
        rhs = _as_bool_expr(other, sym)
        return BinaryExpr(op, rhs, self) if reflected else BinaryExpr(op, self, rhs)

    def __add__(self, other: Expr[float] | float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.ADD, "+", other)

    def __radd__(self, other: float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.ADD, "+", other, reflected=True)

    def __sub__(self, other: Expr[float] | float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.SUB, "-", other)

    def __rsub__(self, other: float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.SUB, "-", other, reflected=True)

    def __mul__(self, other: Expr[float] | float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.MUL, "*", other)

    def __rmul__(self, other: float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.MUL, "*", other, reflected=True)

    def __truediv__(self, other: Expr[float] | float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.DIV, "/", other)

    def __rtruediv__(self, other: float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.DIV, "/", other, reflected=True)

    def __pow__(self, other: Expr[float] | float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.POW, "**", other)

    def __rpow__(self, other: float | int) -> Expr[float]:
        return self._bin_float(BinaryOp.POW, "**", other, reflected=True)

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
        return self._bin_float(BinaryOp.LT, "<", other)

    def __le__(self, other: Expr[float] | float | int) -> Expr[bool]:
        return self._bin_float(BinaryOp.LE, "<=", other)

    def __gt__(self, other: Expr[float] | float | int) -> Expr[bool]:
        return self._bin_float(BinaryOp.GT, ">", other)

    def __ge__(self, other: Expr[float] | float | int) -> Expr[bool]:
        return self._bin_float(BinaryOp.GE, ">=", other)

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
        return self._bin_bool(BinaryOp.AND, "&", other)

    def __rand__(self, other: bool) -> Expr[bool]:
        return self._bin_bool(BinaryOp.AND, "&", other, reflected=True)

    def __or__(self, other: Expr[bool] | bool) -> Expr[bool]:
        return self._bin_bool(BinaryOp.OR, "|", other)

    def __ror__(self, other: bool) -> Expr[bool]:
        return self._bin_bool(BinaryOp.OR, "|", other, reflected=True)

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
            if fval == 0.0:
                fval = 0.0
            object.__setattr__(self, "value", fval)

    @property
    def dtype(self) -> ExprDType:
        return self._dtype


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


class _SymbolLeafExpr(Expr[float]):
    """Shared base for unbound/symbol-scoped float leaf nodes."""

    __slots__ = ()

    symbol: str | None

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def has_unbound_leaves(self) -> bool:
        return self.symbol is None

    def referenced_symbols(self) -> frozenset[str]:
        return frozenset() if self.symbol is None else frozenset((self.symbol,))

    def __getitem__(self, symbol: str) -> Self:
        """Leaf-only shorthand ``leaf['SYM']`` equivalent to ``leaf.on('SYM')``."""
        return self.on(symbol)


@dataclass(frozen=True, slots=True, eq=False)
class BarField(_SymbolLeafExpr):
    """Leaf OHLCV bar field (``open``, ``high``, ``low``, ``close``, ``volume``)."""

    field: BarFieldName
    symbol: str | None = None

    def __post_init__(self) -> None:
        if self.field not in OHLCV_BAR_FIELDS:
            raise InvalidExprError(
                f"Invalid bar field {self.field!r}; expected one of {sorted(OHLCV_BAR_FIELDS)}."
            )
        if self.symbol is not None:
            validate_symbol(self.symbol)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        return self if self.symbol is not None else type(self)(self.field, symbol=symbol)


open_: BarField = BarField("open")
high: BarField = BarField("high")
low: BarField = BarField("low")
close: BarField = BarField("close")
volume: BarField = BarField("volume")


@dataclass(frozen=True, slots=True, eq=False)
class StreamField(_SymbolLeafExpr):
    """Leaf auxiliary float64 stream (e.g. ``oi``, ``premium``, ``l1_depth_usd``, custom)."""

    name: str
    symbol: str | None = None

    def __post_init__(self) -> None:
        _validate_stream_name(self.name, "Stream name")
        if self.symbol is not None:
            validate_symbol(self.symbol)

    def required_streams(self) -> frozenset[str]:
        return frozenset() if self.name in OHLCV_BAR_FIELDS else frozenset((self.name,))

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        return self if self.symbol is not None else type(self)(self.name, symbol=symbol)


class BarStateKind(StrEnum):
    """Per-bar freshness / active-age leaf kinds evaluated directly from tape bar state."""

    STALE_BARS = "stale_bars"
    ACTIVE_AGE = "active_age"


@dataclass(frozen=True, slots=True, eq=False)
class BarStateExpr(_SymbolLeafExpr):
    """Strictly causal per-bar freshness or active-age leaf expression (``Expr[float]``)."""

    kind: BarStateKind
    symbol: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, BarStateKind):
            raise InvalidExprError(f"Expected BarStateKind, got {self.kind!r}.")
        if self.symbol is not None:
            validate_symbol(self.symbol)

    def rebind_symbol(self, symbol: str) -> Self:
        validate_symbol(symbol)
        return self if self.symbol is not None else type(self)(self.kind, symbol=symbol)


def stale_bars(symbol: str | None = None) -> BarStateExpr:
    """Consecutive forward-filled bars (``0.0`` fresh, ``1.0+`` ffilled, ``NaN`` stale/absent)."""
    return BarStateExpr(BarStateKind.STALE_BARS, symbol=symbol)


def active_age(symbol: str | None = None) -> BarStateExpr:
    """Contiguous count (``1.0, 2.0, ...``) of finite active bars; resets to ``0.0`` on gaps."""
    return BarStateExpr(BarStateKind.ACTIVE_AGE, symbol=symbol)


def stream(name: str, symbol: str | None = None) -> BarField | StreamField:
    """Reference any named OHLCV or auxiliary float64 stream (e.g. ``nt.stream('oi')``)."""
    _validate_stream_name(name, "stream() name")
    if name in OHLCV_BAR_FIELDS:
        return BarField(cast("BarFieldName", name), symbol=symbol)
    return StreamField(name=name, symbol=symbol)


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


@dataclass(frozen=True, slots=True, eq=False)
class ClipExpr(Expr[float]):
    """Clamp a float expression between optional ``lower`` and ``upper`` scalar bounds."""

    operand: Expr[float]
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        require_float_expr(self.operand, "ClipExpr operand")
        if self.lower is None and self.upper is None:
            raise InvalidExprError("clip() requires at least one of lower or upper.")

        def _norm_bound(val: Any, name: str) -> float | None:
            if val is None:
                return None
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise InvalidExprError(f"clip() {name} must be float or None, got {val!r}.")
            fval = float(val)
            if math.isnan(fval):
                raise InvalidExprError(f"clip() {name} bound cannot be NaN.")
            return 0.0 if fval == 0.0 else fval

        norm_lower = _norm_bound(self.lower, "lower")
        norm_upper = _norm_bound(self.upper, "upper")
        if norm_lower is not None:
            object.__setattr__(self, "lower", norm_lower)
        if norm_upper is not None:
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


@dataclass(frozen=True, slots=True, eq=False)
class LagExpr[T: (float, bool)](Expr[T]):
    """Strictly causal backward shift by ``steps >= 1`` evaluation steps."""

    operand: Expr[T]
    steps: int

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Expr):
            raise InvalidExprError("LagExpr operand must be an Expr.")
        require_int_ge(self.steps, "lag(steps)", 1)

    @property
    def dtype(self) -> ExprDType:
        return self.operand.dtype

    def intrinsic_warmup(self) -> int:
        return self.steps

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.operand,)


@dataclass(frozen=True, slots=True, eq=False)
class CrossExpr(Expr[bool]):
    """Causal finite two-step crossover detector (``above`` or ``below``)."""

    left: Expr[float]
    right: Expr[float]
    direction: CrossDirection

    def __post_init__(self) -> None:
        require_float_expr(self.left, "CrossExpr left operand")
        require_float_expr(self.right, "CrossExpr right operand")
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


@dataclass(frozen=True, slots=True, eq=False)
class HoldExpr(Expr[bool]):
    """Stateful SR-latch boolean expression initialized to ``False``."""

    enter: Expr[bool]
    exit: Expr[bool]
    on_conflict: HoldConflict = HoldConflict.EXIT

    def __post_init__(self) -> None:
        require_bool_expr(self.enter, "HoldExpr enter")
        require_bool_expr(self.exit, "HoldExpr exit")
        if not isinstance(self.on_conflict, HoldConflict):
            raise InvalidExprError(
                f"HoldExpr on_conflict must be a HoldConflict enum, got {self.on_conflict!r}."
            )

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.enter, self.exit)


@dataclass(frozen=True, slots=True, eq=False)
class CooldownExpr(Expr[bool]):
    """Causal greedy non-retriggering refractory cooldown on ``Expr[bool]``."""

    source: Expr[bool]
    bars: int

    def __post_init__(self) -> None:
        require_bool_expr(self.source, "CooldownExpr source")
        require_int_ge(self.bars, "cooldown(bars)", 1)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def children(self) -> tuple[Expr[Any], ...]:
        return (self.source,)


@dataclass(frozen=True, slots=True, eq=False)
class ValueWhenExpr(Expr[float]):
    """Strictly causal O(1) stateful float latch initialized to ``NaN``.

    On each active bar ``t``:
    - If ``reset`` is provided and ``reset[t]`` is True, the latch clears to ``NaN`` first.
    - If ``when[t]`` is True and ``isfinite(source[t])``, the latch updates to ``source[t]``
      (taking priority over a simultaneous ``reset[t]`` on the same bar when ``source[t]``
      is finite; if ``source[t]`` is non-finite and ``reset[t]`` is True, the latch stays
      reset to ``NaN``).
    - Otherwise, the previously latched float (or ``NaN`` if never latched or reset) is emitted.
    """

    source: Expr[float]
    when: Expr[bool]
    reset: Expr[bool] | None = None

    def __post_init__(self) -> None:
        require_float_expr(self.source, "ValueWhenExpr source")
        require_bool_expr(self.when, "ValueWhenExpr when")
        if self.reset is not None:
            require_bool_expr(self.reset, "ValueWhenExpr reset")

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.FLOAT

    def children(self) -> tuple[Expr[Any], ...]:
        if self.reset is not None:
            return (self.source, self.when, self.reset)
        return (self.source, self.when)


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
            require_bool_expr(cond, f"WhenExpr branch {idx} condition")
            if not isinstance(val, Expr):
                raise InvalidExprError(
                    f"WhenExpr branch {idx} value must be an Expr, got {type(val).__name__}."
                )
            if val.dtype is not expected_dtype:
                raise InvalidExprError(
                    f"WhenExpr branch {idx} value dtype ({val.dtype.value}) "
                    f"does not match otherwise dtype ({expected_dtype.value})."
                )

    @property
    def dtype(self) -> ExprDType:
        return self.otherwise_val.dtype

    def children(self) -> tuple[Expr[Any], ...]:
        return (*(*pair for pair in self.branches), self.otherwise_val)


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
            require_bool_expr(cond, f"WhenBuilder branch {idx} condition")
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


# --- Top-level DSL helper functions ---


def bps(x: float | int) -> float:
    """Convert basis points to decimal ratio scale (``bps(4) == 0.0004``)."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        raise InvalidExprError(f"bps() requires a numeric float or int, got {x!r}.")
    return float(x) * 1e-4


def _fold_bool_op(op: BinaryOp, name: str, conds: tuple[Expr[bool] | bool, ...]) -> Expr[bool]:
    if not conds:
        raise InvalidExprError(f"{name}() requires at least one boolean condition.")
    acc = _as_bool_expr(conds[0], name)
    for cond in conds[1:]:
        acc = BinaryExpr(op, acc, _as_bool_expr(cond, name))
    return acc


def all_of(*conds: Expr[bool] | bool) -> Expr[bool]:
    """Precedence-safe logical conjunction across one or more boolean conditions."""
    return _fold_bool_op(BinaryOp.AND, "all_of", conds)


def any_of(*conds: Expr[bool] | bool) -> Expr[bool]:
    """Precedence-safe logical disjunction across one or more boolean conditions."""
    return _fold_bool_op(BinaryOp.OR, "any_of", conds)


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
    exit: Expr[bool] | bool,  # noqa: A002 - public DSL keyword argument
    *,
    on_conflict: HoldConflictLiteral | HoldConflict = "exit",
) -> HoldExpr:
    """Construct a stateful SR-latch ``HoldExpr`` initialized to ``False``."""
    try:
        conflict_enum = HoldConflict(on_conflict)
    except ValueError as exc:
        raise InvalidExprError(
            f"hold() on_conflict must be 'exit', 'enter', or HoldConflict, got {on_conflict!r}."
        ) from exc
    return HoldExpr(
        enter=_as_bool_expr(enter, "hold"),
        exit=_as_bool_expr(exit, "hold"),
        on_conflict=conflict_enum,
    )


def cooldown(source: Expr[bool], bars: int) -> CooldownExpr:
    """Construct a causal greedy ``CooldownExpr`` suppressing re-triggers for ``bars - 1`` bars."""
    return CooldownExpr(source=source, bars=bars)


def value_when(
    source: Expr[float] | float | int,
    when: Expr[bool] | bool,
    *,
    reset: Expr[bool] | bool | None = None,
) -> ValueWhenExpr:
    """Construct a causal O(1) stateful float latch ``ValueWhenExpr`` initialized to ``NaN``.

    Same-bar conflict rule when both ``when`` and ``reset`` are True on bar ``t``:
    ``reset`` clears the latch to ``NaN`` first, and then ``when`` latches ``source[t]`` if
    ``isfinite(source[t])`` (so a simultaneous ``when`` with a finite ``source`` latches the
    fresh value, while a simultaneous ``when`` with a non-finite ``source`` leaves the latch
    reset to ``NaN``).
    """
    src_expr = _as_float_expr(source, "value_when")
    when_expr = _as_bool_expr(when, "value_when")
    reset_expr = _as_bool_expr(reset, "value_when") if reset is not None else None
    return ValueWhenExpr(source=src_expr, when=when_expr, reset=reset_expr)


__all__ = [
    "ARITHMETIC_BINARY_OPS",
    "COMPARISON_BINARY_OPS",
    "EQUALITY_COMPARISON_OPS",
    "LOGICAL_BINARY_OPS",
    "ORDERED_COMPARISON_OPS",
    "BarField",
    "BarStateExpr",
    "BarStateKind",
    "BinaryExpr",
    "BinaryOp",
    "ClipExpr",
    "CooldownExpr",
    "CrossDirection",
    "CrossExpr",
    "Expr",
    "ExprDType",
    "ExprKey",
    "HoldConflict",
    "HoldConflictLiteral",
    "HoldExpr",
    "LagExpr",
    "LiteralExpr",
    "ScopedExprKey",
    "StreamField",
    "TimeframeExpr",
    "UnaryExpr",
    "UnaryOp",
    "ValueWhenExpr",
    "WhenBuilder",
    "WhenExpr",
    "active_age",
    "all_of",
    "any_of",
    "as_expr",
    "bps",
    "close",
    "cooldown",
    "high",
    "hold",
    "low",
    "not_",
    "open_",
    "register_cs_factory",
    "register_ta_method",
    "register_ta_methods",
    "require_bool_expr",
    "require_float_expr",
    "stale_bars",
    "stream",
    "value_when",
    "volume",
    "when",
]
