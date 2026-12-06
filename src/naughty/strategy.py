"""Immutable Strategy builders, @strategy sweep templates, and static CSE validator."""

from __future__ import annotations

import inspect
import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from nautilus_trader.model import InstrumentId

if TYPE_CHECKING:
    from naughty.compiler import NaughtyStrategy

from naughty.expr import (
    CompilationError,
    Expr,
    ExprDType,
    ExprKey,
    HoldExpr,
    InvalidExprError,
    LiteralExpr,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
    as_expr,
    parse_clock_time_sec,
    parse_timeframe_ns,
    resolve_zoneinfo,
    validate_symbol,
)
from naughty.portfolio import (
    PortfolioModel,
    model_exclude_symbols,
    model_history_window,
    model_required_streams,
    model_warmup_bars,
)
from naughty.streams import AdapterProtocol, ResolutionLiteral

type ReenterLiteral = Literal["on_reset", "immediate"]
type OppositeLiteral = Literal["ignore", "reverse"]
type StopAnchorLiteral = Literal["fill_price", "limit_price"]
type StopRefLiteral = Literal["rebalance_px", "avg_entry"]
type StopCooldownLiteral = Literal["next_rebalance", "on_sign_flip"]
type DriftModeLiteral = Literal["per_leg", "basket_max", "basket_l1"]
type MissingBarPolicy = Literal["ffill", "skip"]
type ResolutionModeLiteral = Literal["auto", "bar", "tick"]
type InstrumentsInput = Mapping[str, str | InstrumentId] | Sequence[str | InstrumentId]

_DURATION_RE: Final[re.Pattern[str]] = re.compile(r"^([0-9]+)(b|ms|s|m|h|d|w)$")
_WALL_DURATION_NS: Final[dict[str, int]] = {
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60 * 1_000_000_000,
    "h": 3_600 * 1_000_000_000,
    "d": 86_400 * 1_000_000_000,
    "w": 7 * 86_400 * 1_000_000_000,
}


def _validate_strategy_name(name: str) -> str:
    if not isinstance(name, str) or not name or name != name.strip():
        raise InvalidExprError(
            "Strategy name must be a non-empty string without surrounding whitespace, "
            f"got {name!r}."
        )
    return name


def _validate_finite_number(val: object, context: str) -> int | float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise InvalidExprError(f"{context} requires a finite int or float, got {val!r}.")
    if not math.isfinite(float(val)):
        raise InvalidExprError(f"{context} must be finite, got {val!r}.")
    return val


def _coerce_float_expr(val: object, context: str) -> Expr[float]:
    if isinstance(val, Expr):
        if val.dtype is not ExprDType.FLOAT:
            raise InvalidExprError(f"{context} requires Expr[float], got Expr[{val.dtype.value}].")
        return cast("Expr[float]", val)
    num = _validate_finite_number(val, context)
    return LiteralExpr(float(num), ExprDType.FLOAT)


def _coerce_bool_expr(val: object, context: str) -> Expr[bool]:
    if isinstance(val, Expr):
        if val.dtype is not ExprDType.BOOL:
            raise InvalidExprError(f"{context} requires Expr[bool], got Expr[{val.dtype.value}].")
        return cast("Expr[bool]", val)
    if isinstance(val, bool):
        return LiteralExpr(val, ExprDType.BOOL)
    raise InvalidExprError(f"{context} requires Expr[bool] or bool, got {val!r}.")


def _extract_constant_float(expr: Expr[float]) -> float | None:
    """Extract constant scalar value when ``expr`` is a float literal or negated literal."""
    if isinstance(expr, LiteralExpr) and expr.dtype is ExprDType.FLOAT:
        return float(expr.value)
    if (
        isinstance(expr, UnaryExpr)
        and expr.op is UnaryOp.NEG
        and isinstance(expr.operand, LiteralExpr)
        and expr.operand.dtype is ExprDType.FLOAT
    ):
        return -float(expr.operand.value)
    return None


# --- 1. Sweep Metadata & @strategy (StrategyTemplate) ---


@dataclass(frozen=True, slots=True)
class Range:
    """Inclusive numeric sweep range ``[start, stop]`` stepped by ``step``."""

    start: int | float
    stop: int | float
    step: int | float = 1

    def __post_init__(self) -> None:
        start = _validate_finite_number(self.start, "Range.start")
        stop = _validate_finite_number(self.stop, "Range.stop")
        step = _validate_finite_number(self.step, "Range.step")
        if step == 0:
            raise InvalidExprError("Range.step must be non-zero.")
        if step > 0 and stop < start:
            raise InvalidExprError(
                f"Range with positive step ({step}) requires stop ({stop}) >= start ({start})."
            )
        if step < 0 and stop > start:
            raise InvalidExprError(
                f"Range with negative step ({step}) requires stop ({stop}) <= start ({start})."
            )

    def values(self) -> tuple[int | float, ...]:
        """Materialize all grid points from ``start`` through ``stop`` inclusive."""
        if (
            isinstance(self.start, int)
            and isinstance(self.stop, int)
            and isinstance(self.step, int)
        ):
            return tuple(range(self.start, self.stop + (1 if self.step > 0 else -1), self.step))

        d_start = Decimal(str(self.start))
        d_stop = Decimal(str(self.stop))
        d_step = Decimal(str(self.step))
        floats: list[float] = []
        idx = 0
        while True:
            cur_d = d_start + idx * d_step
            if (cur_d > d_stop) if d_step > 0 else (cur_d < d_stop):
                break
            floats.append(0.0 if cur_d == 0 else float(cur_d))
            idx += 1
        return tuple(floats)


@dataclass(frozen=True, slots=True, init=False)
class Choice[T]:
    """Discrete sweep domain over explicit candidate options."""

    options: tuple[T, ...]

    def __init__(self, *options: T) -> None:
        if not options:
            raise InvalidExprError("Choice() requires at least one option.")
        object.__setattr__(self, "options", tuple(options))

    def values(self) -> tuple[T, ...]:
        """Return candidate options in declaration order."""
        return self.options


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Extracted parameter metadata from a ``@strategy`` function signature."""

    name: str
    annotation: Any
    default: Any = None
    has_default: bool = False
    domain: Range | Choice[Any] | None = None

    def values(self) -> tuple[Any, ...]:
        """Return sweep candidate values (from ``domain`` or singleton ``default``)."""
        if self.domain is not None:
            return self.domain.values()
        if self.has_default:
            return (self.default,)
        raise InvalidExprError(
            f"Parameter {self.name!r} has neither a Range/Choice sweep domain nor a default value."
        )


@dataclass(frozen=True, slots=True)
class StrategyTemplate[**P]:
    """Immutable parameterized strategy template produced by ``@strategy``."""

    name: str
    fn: Callable[P, Strategy]
    params: tuple[ParamSpec, ...]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Strategy:
        """Instantiate an immutable ``Strategy`` with the given scalar arguments."""
        return self.build(*args, **kwargs)

    def build(self, *args: P.args, **kwargs: P.kwargs) -> Strategy:
        """Bind concrete parameters and return an immutable ``Strategy``."""
        strat = self.fn(*args, **kwargs)
        if not isinstance(strat, Strategy):
            raise InvalidExprError(
                f"@strategy function {self.name!r} must return a Strategy instance, "
                f"got {type(strat).__name__!r}."
            )
        if strat.name == "unnamed":
            return replace(strat, name=self.name)
        return strat

    def expand_grid(
        self,
        where: Callable[[SimpleNamespace], bool] | None = None,
    ) -> list[tuple[dict[str, Any], Strategy]]:
        """Expand cartesian parameter grid and evaluate ``where`` in the parent process."""
        call_fn = cast("Callable[..., Strategy]", self.build)
        if not self.params:
            if where is not None and not bool(where(SimpleNamespace())):
                return []
            return [({}, call_fn())]

        names = [p.name for p in self.params]
        domains = [p.values() for p in self.params]
        expanded: list[tuple[dict[str, Any], Strategy]] = []
        for combo in itertools.product(*domains):
            param_dict = dict(zip(names, combo, strict=True))
            if where is not None and not bool(where(SimpleNamespace(**param_dict))):
                continue
            expanded.append((param_dict, call_fn(**param_dict)))
        return expanded


def _callable_name(fn: object) -> str:
    raw = getattr(fn, "__name__", None)
    return raw if isinstance(raw, str) and raw else type(fn).__name__


def _extract_param_specs(fn: Callable[..., Any]) -> tuple[ParamSpec, ...]:
    fn_name = _callable_name(fn)
    sig = inspect.signature(fn)
    fallback_ns: dict[str, Any] = {
        "Annotated": Annotated,
        "Choice": Choice,
        "Range": Range,
        "Strategy": Strategy,
    }
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        fallback_ns.update(fn_globals)
    try:
        hints = get_type_hints(fn, globalns=fallback_ns, localns=fallback_ns, include_extras=True)
    except Exception:
        hints = {}

    specs: list[ParamSpec] = []
    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise InvalidExprError(
                f"@strategy function {fn_name!r} cannot use variadic parameter {param_name!r}; "
                "declare explicit scalar parameters."
            )
        raw_hint = hints.get(param_name, param.annotation)
        base_ann: Any = raw_hint
        domain: Range | Choice[Any] | None = None
        if get_origin(raw_hint) is Annotated:
            ann_args = get_args(raw_hint)
            base_ann = ann_args[0]
            for extra in ann_args[1:]:
                if isinstance(extra, Range | Choice):
                    if domain is not None:
                        raise InvalidExprError(
                            f"Parameter {param_name!r} in {fn_name!r} has multiple "
                            "Range/Choice sweep annotations."
                        )
                    domain = extra

        has_default = param.default is not inspect.Parameter.empty
        default_val = param.default if has_default else None
        specs.append(
            ParamSpec(
                name=param_name,
                annotation=base_ann,
                default=default_val,
                has_default=has_default,
                domain=domain,
            )
        )
    return tuple(specs)


@overload
def strategy[**P](fn: Callable[P, Strategy], /) -> StrategyTemplate[P]: ...
@overload
def strategy[**P](
    fn: None = None,
    /,
    *,
    name: str | None = None,
) -> Callable[[Callable[P, Strategy]], StrategyTemplate[P]]: ...
def strategy[**P](
    fn: Callable[P, Strategy] | None = None,
    /,
    *,
    name: str | None = None,
) -> StrategyTemplate[P] | Callable[[Callable[P, Strategy]], StrategyTemplate[P]]:
    """Decorate a typed strategy builder function into a ``StrategyTemplate``."""

    def _wrap(target: Callable[P, Strategy]) -> StrategyTemplate[P]:
        if not callable(target):
            raise InvalidExprError(f"@strategy expected a callable, got {target!r}.")
        resolved_name = _validate_strategy_name(
            name if name is not None else _callable_name(target)
        )
        params = _extract_param_specs(target)
        return StrategyTemplate(name=resolved_name, fn=target, params=params)

    if fn is not None:
        return _wrap(fn)
    return _wrap


# --- 2. Typed Order, Duration, Size & Risk Value Objects ---


class DurationKind(Enum):
    """Domain of a parsed duration literal (bar count vs wall-clock time)."""

    BARS = "bars"
    WALL = "wall"


@dataclass(frozen=True, slots=True)
class DurationSpec:
    """Immutable duration specification for order expiry or ``max_hold``."""

    raw: str
    kind: DurationKind
    bars: int | None = None
    nanoseconds: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw, str) or not self.raw:
            raise InvalidExprError(
                f"DurationSpec.raw must be a non-empty string, got {self.raw!r}."
            )
        if not isinstance(self.kind, DurationKind):
            raise InvalidExprError(f"Expected DurationKind, got {self.kind!r}.")
        if self.kind is DurationKind.BARS:
            if (
                isinstance(self.bars, bool)
                or not isinstance(self.bars, int)
                or self.bars < 1
                or self.nanoseconds is not None
            ):
                raise InvalidExprError(
                    "BARS DurationSpec requires integer bars >= 1 and nanoseconds=None."
                )
        elif (
            isinstance(self.nanoseconds, bool)
            or not isinstance(self.nanoseconds, int)
            or self.nanoseconds <= 0
            or self.bars is not None
        ):
            raise InvalidExprError(
                "WALL DurationSpec requires integer nanoseconds > 0 and bars=None."
            )


def parse_duration(spec: str) -> DurationSpec:
    """Parse ``'<N>b'`` (``N >= 1``) or ``'<N><ms|s|m|h|d|w>'`` into a ``DurationSpec``."""
    if not isinstance(spec, str):
        raise InvalidExprError(f"Duration literal must be a string, got {type(spec).__name__!r}.")
    match = _DURATION_RE.match(spec)
    if match is None:
        raise InvalidExprError(
            f"Invalid duration {spec!r}; expected '<N>b' or '<N><ms|s|m|h|d|w>' "
            "(e.g. '3b', '48b', '250ms', '30s', '15m', '4h', '2d', '1w')."
        )
    count = int(match.group(1))
    unit = match.group(2)
    if count < 1:
        raise InvalidExprError(f"Duration {spec!r} must specify a strictly positive count >= 1.")
    if unit == "b":
        return DurationSpec(raw=spec, kind=DurationKind.BARS, bars=count)
    return DurationSpec(
        raw=spec,
        kind=DurationKind.WALL,
        nanoseconds=count * _WALL_DURATION_NS[unit],
    )


class PriceRuleKind(Enum):
    """Explicit price offset/level semantics (ratio ``pct``, quote ``offset``, or exact ``at``)."""

    PCT = "pct"
    OFFSET = "offset"
    AT = "at"


@dataclass(frozen=True, slots=True)
class PriceRule:
    """Typed price rule for limit/stop orders, stop-loss, take-profit, and trailing stops."""

    kind: PriceRuleKind
    expr: Expr[float]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, PriceRuleKind):
            raise InvalidExprError(f"Expected PriceRuleKind, got {self.kind!r}.")
        if not isinstance(self.expr, Expr) or self.expr.dtype is not ExprDType.FLOAT:
            raise InvalidExprError("PriceRule.expr must be an Expr[float].")
        if self.kind in (PriceRuleKind.PCT, PriceRuleKind.OFFSET):
            const_val = _extract_constant_float(self.expr)
            if const_val is not None and const_val < 0.0:
                raise InvalidExprError(
                    f"Negative literal {self.kind.value}={const_val} is forbidden; "
                    "specify a non-negative distance."
                )

    @classmethod
    def from_kwargs(
        cls,
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        allow_at: bool = True,
        context: str = "PriceRule",
    ) -> PriceRule:
        """Construct a ``PriceRule`` enforcing that exactly one price specifier is supplied."""
        if not allow_at and at is not None:
            raise InvalidExprError(f"{context} only supports pct= or offset=, not at=.")
        provided = (
            ("pct", PriceRuleKind.PCT, pct),
            ("offset", PriceRuleKind.OFFSET, offset),
            ("at", PriceRuleKind.AT, at),
        )
        active = [(label, kind, val) for label, kind, val in provided if val is not None]
        if len(active) != 1:
            allowed = "pct=, offset=, or at=" if allow_at else "pct= or offset="
            raise InvalidExprError(
                f"{context} requires exactly one of {allowed}; got {len(active)}."
            )
        label, kind, raw_val = active[0]
        expr_val = _coerce_float_expr(raw_val, f"{context}({label}=...)")
        return cls(kind=kind, expr=expr_val)


class OrderKind(Enum):
    """Mode A entry order execution type."""

    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class OrderSpec:
    """Immutable Mode A entry order specification built via ``Order``."""

    kind: OrderKind
    price: PriceRule | None = None
    post_only: bool = False
    expire: DurationSpec | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OrderKind):
            raise InvalidExprError(f"Expected OrderKind, got {self.kind!r}.")
        if not isinstance(self.post_only, bool):
            raise InvalidExprError(f"post_only must be a bool, got {self.post_only!r}.")
        if self.expire is not None and not isinstance(self.expire, DurationSpec):
            raise InvalidExprError(f"expire must be a DurationSpec or None, got {self.expire!r}.")
        match self.kind:
            case OrderKind.MARKET:
                if self.price is not None or self.post_only or self.expire is not None:
                    raise InvalidExprError(
                        "Order.market() cannot specify price, post_only=True, or expire."
                    )
            case OrderKind.LIMIT:
                if not isinstance(self.price, PriceRule):
                    raise InvalidExprError("Order.limit() requires a PriceRule.")
            case OrderKind.STOP:
                if not isinstance(self.price, PriceRule):
                    raise InvalidExprError("Order.stop() requires a PriceRule.")
                if self.post_only:
                    raise InvalidExprError("Order.stop() cannot set post_only=True.")


_DEFAULT_MARKET_ORDER: Final[OrderSpec] = OrderSpec(kind=OrderKind.MARKET)


class Order:
    """Namespace factory for immutable Mode A ``OrderSpec`` instances."""

    def __init__(self) -> None:
        raise TypeError(
            "Order is a static factory; use Order.market(), Order.limit(), Order.stop()."
        )

    @staticmethod
    def market() -> OrderSpec:
        """Create an immediate market entry order."""
        return _DEFAULT_MARKET_ORDER

    @staticmethod
    def limit(
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        post_only: bool = False,
        expire: str | DurationSpec | None = None,
    ) -> OrderSpec:
        """Create a limit entry order requiring exactly one of ``pct``, ``offset``, or ``at``."""
        rule = PriceRule.from_kwargs(
            pct=pct, offset=offset, at=at, allow_at=True, context="Order.limit"
        )
        return OrderSpec(
            kind=OrderKind.LIMIT,
            price=rule,
            post_only=post_only,
            expire=_parse_opt_duration(expire),
        )

    @staticmethod
    def stop(
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        expire: str | DurationSpec | None = None,
    ) -> OrderSpec:
        """Create a stop entry order requiring exactly one of ``pct``, ``offset``, or ``at``."""
        rule = PriceRule.from_kwargs(
            pct=pct, offset=offset, at=at, allow_at=True, context="Order.stop"
        )
        return OrderSpec(kind=OrderKind.STOP, price=rule, expire=_parse_opt_duration(expire))


class StopAnchor(Enum):
    """Mode A bracket anchor reference price."""

    FILL_PRICE = "fill_price"
    LIMIT_PRICE = "limit_price"


class StopRef(Enum):
    """Mode B emergency stop-loss reference mark."""

    REBALANCE_PX = "rebalance_px"
    AVG_ENTRY = "avg_entry"


class StopCooldown(Enum):
    """Mode B emergency stop-loss re-entry lockout policy."""

    NEXT_REBALANCE = "next_rebalance"
    ON_SIGN_FLIP = "on_sign_flip"


@dataclass(frozen=True, slots=True)
class StopLossSpec:
    """Unified stop-loss rule carrying Mode A anchor and Mode B emergency stop metadata."""

    rule: PriceRule
    sl_anchor: StopAnchor = StopAnchor.FILL_PRICE
    ref: StopRef = StopRef.REBALANCE_PX
    cooldown: StopCooldown = StopCooldown.NEXT_REBALANCE

    def __post_init__(self) -> None:
        if not isinstance(self.rule, PriceRule):
            raise InvalidExprError(f"Expected PriceRule, got {self.rule!r}.")
        if not isinstance(self.sl_anchor, StopAnchor):
            raise InvalidExprError(f"Expected StopAnchor, got {self.sl_anchor!r}.")
        if not isinstance(self.ref, StopRef):
            raise InvalidExprError(f"Expected StopRef, got {self.ref!r}.")
        if not isinstance(self.cooldown, StopCooldown):
            raise InvalidExprError(f"Expected StopCooldown, got {self.cooldown!r}.")


class SizeKind(Enum):
    """Mode A position sizing policy."""

    PCT_EQUITY = "pct_equity"
    RISK_PCT = "risk_pct"
    EQUAL_WEIGHT = "equal_weight"
    QTY = "qty"


@dataclass(frozen=True, slots=True)
class SizeSpec:
    """Validated Mode A sizing policy, gross leverage cap, slot limit, and tie-break ranker."""

    kind: SizeKind
    expr: Expr[float] | None = None
    max_slots: int | None = None
    max_gross: float = 1.0
    rank_by: Expr[float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SizeKind):
            raise InvalidExprError(f"Expected SizeKind, got {self.kind!r}.")
        if self.kind in (SizeKind.PCT_EQUITY, SizeKind.RISK_PCT, SizeKind.QTY):
            if not isinstance(self.expr, Expr) or self.expr.dtype is not ExprDType.FLOAT:
                raise InvalidExprError(f"SizeSpec ({self.kind.value}) requires an Expr[float].")
            const_val = _extract_constant_float(self.expr)
            if const_val is not None and const_val <= 0.0:
                raise InvalidExprError(
                    f"SizeSpec {self.kind.value} literal must be > 0.0, got {const_val}."
                )
        elif self.expr is not None:
            raise InvalidExprError("SizeSpec (equal_weight) cannot carry a scalar sizing expr.")

        if self.max_slots is not None and (
            isinstance(self.max_slots, bool)
            or not isinstance(self.max_slots, int)
            or self.max_slots < 1
        ):
            raise InvalidExprError(
                f"max_slots must be an integer >= 1 or None, got {self.max_slots!r}."
            )

        gross = _validate_finite_number(self.max_gross, "max_gross")
        if gross <= 0.0:
            raise InvalidExprError(f"max_gross must be > 0.0, got {gross}.")
        object.__setattr__(self, "max_gross", float(gross))

        if self.rank_by is not None and (
            not isinstance(self.rank_by, Expr) or self.rank_by.dtype is not ExprDType.FLOAT
        ):
            raise InvalidExprError("rank_by must be an Expr[float] or None.")


@dataclass(frozen=True, slots=True)
class SessionFlattenSpec:
    """DST-aware session bell flatten rule (e.g. ``'09:30'`` in ``'America/New_York'``)."""

    time: str
    tz: str = "America/New_York"

    def __post_init__(self) -> None:
        canon_time, _ = parse_clock_time_sec(self.time)
        resolve_zoneinfo(self.tz)
        object.__setattr__(self, "time", canon_time)


@dataclass(frozen=True, slots=True)
class ScaleOutSpec:
    """Mode A 2-leg partial scale-out + breakeven move + runner target/max-hold spec."""

    fraction: float
    target: PriceRule | None = None
    be_trigger: Expr[float] | None = None
    be_offset: float = 0.0
    runner_target: PriceRule | None = None
    runner_max_hold: DurationSpec | None = None
    long_target: PriceRule | None = None
    short_target: PriceRule | None = None
    long_be_trigger: Expr[float] | None = None
    short_be_trigger: Expr[float] | None = None
    long_runner_target: PriceRule | None = None
    short_runner_target: PriceRule | None = None

    def __post_init__(self) -> None:
        frac = float(_validate_finite_number(self.fraction, "scale_out(fraction=...)"))
        if not (0.0 < frac < 1.0):
            raise InvalidExprError(
                f"scale_out(fraction=...) must be strictly in (0.0, 1.0), got {frac}."
            )
        object.__setattr__(self, "fraction", frac)

        def _check_group(
            base: str,
            shared: Any,
            long_v: Any,
            short_v: Any,
            validator: Callable[[str, Any], None],
            *,
            required: bool = False,
        ) -> None:
            has_dir = long_v is not None or short_v is not None
            if shared is not None and has_dir:
                raise InvalidExprError(
                    f"scale_out() cannot combine {base}= with long_{base}= or short_{base}=."
                )
            if required and shared is None and not has_dir:
                raise InvalidExprError(
                    "scale_out() requires target= (or pct=/offset=/at=) or directional "
                    "long_target=/short_target=."
                )
            for label, val in (
                (base, shared),
                (f"long_{base}", long_v),
                (f"short_{base}", short_v),
            ):
                if val is not None:
                    validator(label, val)

        def _check_rule(label: str, val: Any) -> None:
            if not isinstance(val, PriceRule):
                raise InvalidExprError(f"scale_out.{label} must be a PriceRule, got {val!r}.")

        def _check_float_expr(label: str, val: Any) -> None:
            if not isinstance(val, Expr) or val.dtype is not ExprDType.FLOAT:
                raise InvalidExprError(f"scale_out.{label} must be Expr[float] or None.")

        _check_group(
            "target", self.target, self.long_target, self.short_target, _check_rule, required=True
        )
        _check_group(
            "be_trigger",
            self.be_trigger,
            self.long_be_trigger,
            self.short_be_trigger,
            _check_float_expr,
        )
        object.__setattr__(
            self,
            "be_offset",
            float(_validate_finite_number(self.be_offset, "scale_out(be_offset=...)")),
        )
        _check_group(
            "runner_target",
            self.runner_target,
            self.long_runner_target,
            self.short_runner_target,
            _check_rule,
        )
        if self.runner_max_hold is not None and not isinstance(self.runner_max_hold, DurationSpec):
            raise InvalidExprError(
                "scale_out.runner_max_hold must be DurationSpec or None, "
                f"got {self.runner_max_hold!r}."
            )


# --- 3. Strategy Rule Containers & Immutable Strategy ---


class ReenterMode(Enum):
    """Post-close re-entry arming behavior for Mode A discrete trades."""

    ON_RESET = "on_reset"
    IMMEDIATE = "immediate"


class OppositePolicy(Enum):
    """Behavior when the opposite Mode A side signals while a position is open."""

    IGNORE = "ignore"
    REVERSE = "reverse"


class DriftMode(Enum):
    """Portfolio rebalance drift metric for Mode B target weights."""

    PER_LEG = "per_leg"
    BASKET_MAX = "basket_max"
    BASKET_L1 = "basket_l1"


class StrategyMode(Enum):
    """Mutually exclusive strategy execution mode."""

    MODE_A = "mode_a"
    MODE_B = "mode_b"


@dataclass(frozen=True, slots=True)
class UniverseSpec:
    """Dynamic universe filter expression and static symbol exclusion set."""

    where: Expr[bool] | None = None
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.where is not None and (
            not isinstance(self.where, Expr) or self.where.dtype is not ExprDType.BOOL
        ):
            raise InvalidExprError("UniverseSpec.where must be Expr[bool] or None.")
        for sym in self.exclude:
            validate_symbol(sym)


@dataclass(frozen=True, slots=True)
class SideRule:
    """Mode A directional entry/exit specification (``.long(...)`` or ``.short(...)``)."""

    enter: Expr[bool]
    exit: Expr[bool]
    order: OrderSpec = _DEFAULT_MARKET_ORDER
    reenter: ReenterMode = ReenterMode.ON_RESET
    on_opposite: OppositePolicy = OppositePolicy.IGNORE

    def __post_init__(self) -> None:
        if not isinstance(self.enter, Expr) or self.enter.dtype is not ExprDType.BOOL:
            raise InvalidExprError("SideRule.enter must be Expr[bool].")
        if not isinstance(self.exit, Expr) or self.exit.dtype is not ExprDType.BOOL:
            raise InvalidExprError("SideRule.exit must be Expr[bool].")
        if not isinstance(self.order, OrderSpec):
            raise InvalidExprError(f"SideRule.order must be OrderSpec, got {self.order!r}.")
        if not isinstance(self.reenter, ReenterMode):
            raise InvalidExprError(f"Expected ReenterMode, got {self.reenter!r}.")
        if not isinstance(self.on_opposite, OppositePolicy):
            raise InvalidExprError(f"Expected OppositePolicy, got {self.on_opposite!r}.")


@dataclass(frozen=True, slots=True)
class WeightsSpec:
    """Mode B continuous target-weight specification."""

    expr: Expr[float] | None = None
    legs: tuple[tuple[str, Expr[float]], ...] | None = None
    model: PortfolioModel | None = None
    every: str | None = None
    drift: float = 0.0
    rel_drift: float = 0.0
    always_close_zero: bool = True
    drift_mode: DriftMode = DriftMode.PER_LEG

    def __post_init__(self) -> None:
        active_sources = (
            int(self.expr is not None) + int(self.legs is not None) + int(self.model is not None)
        )
        if active_sources != 1:
            raise InvalidExprError("WeightsSpec requires exactly one of expr, legs, or model.")
        if self.expr is not None and (
            not isinstance(self.expr, Expr) or self.expr.dtype is not ExprDType.FLOAT
        ):
            raise InvalidExprError("WeightsSpec.expr must be an Expr[float].")
        if self.legs is not None:
            if len(self.legs) == 0:
                raise InvalidExprError("Mode B dict weights cannot be empty.")
            seen: set[str] = set()
            for sym, leg_expr in self.legs:
                validate_symbol(sym)
                if sym in seen:
                    raise InvalidExprError(f"Duplicate symbol {sym!r} in Mode B dict weights.")
                seen.add(sym)
                if not isinstance(leg_expr, Expr) or leg_expr.dtype is not ExprDType.FLOAT:
                    raise InvalidExprError(
                        f"Mode B weight for {sym!r} must be Expr[float], got {leg_expr!r}."
                    )
        if self.model is not None:
            if not isinstance(self.model, PortfolioModel):
                raise InvalidExprError(
                    "WeightsSpec.model must implement the PortfolioModel protocol "
                    "(on_bar, target_weights, save_state, load_state, reset), "
                    f"got {type(self.model).__name__!r}."
                )
            model_required_streams(self.model)
            model_exclude_symbols(self.model)
            model_warmup_bars(self.model)
            model_history_window(self.model)
        if self.every is not None:
            parse_timeframe_ns(self.every)
        drift_num = _validate_finite_number(self.drift, "weights(drift=...)")
        if drift_num < 0.0:
            raise InvalidExprError(f"weights(drift=...) must be >= 0.0, got {drift_num}.")
        object.__setattr__(self, "drift", float(drift_num))
        rel_drift_num = _validate_finite_number(self.rel_drift, "weights(rel_drift=...)")
        if rel_drift_num < 0.0:
            raise InvalidExprError(f"weights(rel_drift=...) must be >= 0.0, got {rel_drift_num}.")
        object.__setattr__(self, "rel_drift", float(rel_drift_num))
        if not isinstance(self.always_close_zero, bool):
            raise InvalidExprError(
                f"weights(always_close_zero=...) must be a bool, got {self.always_close_zero!r}."
            )
        if not isinstance(self.drift_mode, DriftMode):
            raise InvalidExprError(f"Expected DriftMode, got {self.drift_mode!r}.")

    @property
    def is_dict(self) -> bool:
        """Return ``True`` when weights were specified as an explicit ``{symbol: expr}`` mapping."""
        return self.legs is not None

    @property
    def is_model(self) -> bool:
        """Return ``True`` when weights are driven by a stateful ``PortfolioModel``."""
        return self.model is not None


# --- 4. Instrument Alias Resolution & Flat-Slot CSE IR ---


_INST_ID_CACHE: dict[str, InstrumentId] = {}
_INST_ID_CACHE_MAX = 16_384


def _parse_instrument_id(raw: str | InstrumentId) -> InstrumentId:
    if isinstance(raw, InstrumentId):
        return raw
    if isinstance(raw, str):
        cached = _INST_ID_CACHE.get(raw)
        if cached is not None:
            return cached
        try:
            parsed = InstrumentId.from_str(raw)
        except ValueError as exc:
            raise CompilationError(
                f"Invalid Nautilus InstrumentId {raw!r}; expected '<SYMBOL>.<VENUE>' "
                "(e.g. 'BTCUSDT.BINANCE' or 'BTCUSDT-PERP.BINANCE')."
            ) from exc
        if len(_INST_ID_CACHE) >= _INST_ID_CACHE_MAX:
            _INST_ID_CACHE.clear()
        _INST_ID_CACHE[raw] = parsed
        return parsed
    raise CompilationError(
        f"Instrument entry must be str or InstrumentId, got {type(raw).__name__!r}."
    )


def resolve_instrument_map(instruments: InstrumentsInput) -> dict[str, InstrumentId]:
    """Resolve ``instruments`` into an unambiguous ``{alias: InstrumentId}`` mapping."""
    if isinstance(instruments, str | bytes):
        raise CompilationError(
            "instruments must be a Mapping[str, str | InstrumentId] or "
            f"Sequence[str | InstrumentId], not a bare {type(instruments).__name__}."
        )

    resolved: dict[str, InstrumentId] = {}
    seen_ids: dict[InstrumentId, str] = {}

    if isinstance(instruments, Mapping):
        if not instruments:
            raise CompilationError("instruments mapping cannot be empty.")
        for raw_alias, raw_inst in instruments.items():
            try:
                alias = validate_symbol(raw_alias)
            except InvalidExprError as exc:
                raise CompilationError(str(exc)) from exc
            inst_id = _parse_instrument_id(raw_inst)
            if inst_id in seen_ids:
                prev_alias = seen_ids[inst_id]
                raise CompilationError(
                    f"Duplicate InstrumentId {inst_id!s} mapped by both "
                    f"{prev_alias!r} and {alias!r}."
                )
            seen_ids[inst_id] = alias
            resolved[alias] = inst_id
        return resolved

    if isinstance(instruments, Sequence):
        if not instruments:
            raise CompilationError("instruments sequence cannot be empty.")
        for raw_inst in instruments:
            inst_id = _parse_instrument_id(raw_inst)
            alias = inst_id.symbol.value
            if alias in resolved:
                existing = resolved[alias]
                raise CompilationError(
                    f"Ambiguous symbol alias {alias!r} shared by {existing!s} and {inst_id!s}; "
                    "pass an explicit dict mapping aliases to InstrumentIds."
                )
            resolved[alias] = inst_id
        return resolved

    raise CompilationError(
        f"Unsupported instruments container {type(instruments).__name__!r}; "
        "expected Mapping or Sequence."
    )


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Single deduplicated node in the topologically sorted flat-slot CSE tape."""

    slot_id: int
    expr: Expr[Any]
    child_slots: tuple[int, ...]
    symbol_scope: str | None
    tf_scope: str | None
    dtype: ExprDType
    warmup_bars: int
    is_per_symbol: bool = False
    is_cs: bool = False


@dataclass(frozen=True, slots=True)
class StrategyPlan:
    """Validated static execution plan and flat-slot CSE IR returned by ``Strategy.inspect``."""

    strategy_name: str
    mode: StrategyMode
    base_timeframe: str | None
    slots: tuple[SlotSpec, ...]
    timeframes: tuple[str, ...]
    warmup_by_tf: dict[str, int]
    referenced_symbols: frozenset[str]
    warnings: tuple[str, ...] = ()
    instrument_map: dict[str, InstrumentId] | None = None
    tradable_symbols: tuple[str, ...] | None = None
    reference_only_symbols: tuple[str, ...] = ()
    required_streams: frozenset[str] = frozenset()
    min_resolution: ResolutionLiteral = "bar"
    adapter_names: tuple[str, ...] = ()
    uses_portfolio_model: bool = False
    # Root slot indices into `slots`
    universe_where_slot: int | None = None
    long_enter_slot: int | None = None
    long_exit_slot: int | None = None
    long_order_price_slot: int | None = None
    short_enter_slot: int | None = None
    short_exit_slot: int | None = None
    short_order_price_slot: int | None = None
    size_slot: int | None = None
    rank_by_slot: int | None = None
    weights_slot: int | None = None
    leg_weight_slots: dict[str, int] = field(default_factory=dict)
    stop_loss_slot: int | None = None
    take_profit_slot: int | None = None
    trailing_stop_slot: int | None = None
    scale_out_target_slot: int | None = None
    scale_out_long_target_slot: int | None = None
    scale_out_short_target_slot: int | None = None
    scale_out_be_trigger_slot: int | None = None
    scale_out_long_be_trigger_slot: int | None = None
    scale_out_short_be_trigger_slot: int | None = None
    scale_out_runner_target_slot: int | None = None
    scale_out_long_runner_target_slot: int | None = None
    scale_out_short_runner_target_slot: int | None = None
    watch_slots: dict[str, int] = field(default_factory=dict)

    @property
    def traded_symbols(self) -> tuple[str, ...]:
        """Tuple of actively traded symbol aliases (empty when instruments are unresolved)."""
        return self.tradable_symbols if self.tradable_symbols is not None else ()

    @property
    def reference_symbols(self) -> tuple[str, ...]:
        """Tuple of data-only reference symbol aliases (``tradeable=False``)."""
        return self.reference_only_symbols

    def __str__(self) -> str:
        tf_str = ", ".join(self.timeframes) if self.timeframes else "<unspecified>"
        warmup_str = ", ".join(f"{tf}: {bars}" for tf, bars in self.warmup_by_tf.items()) or "none"
        syms_str = ", ".join(sorted(self.referenced_symbols)) or "<universe>"
        streams_str = ", ".join(sorted(self.required_streams)) or "ohlcv_only"
        lines: list[str] = [
            f"StrategyPlan({self.strategy_name!r}, mode={self.mode.value})",
            f"  base_timeframe: {self.base_timeframe or '<unspecified>'}",
            f"  timeframes: [{tf_str}]",
            f"  warmup_by_tf: {{{warmup_str}}}",
            f"  referenced_symbols: [{syms_str}]",
            f"  required_streams: [{streams_str}]",
            f"  min_resolution: {self.min_resolution}",
        ]
        if self.adapter_names:
            lines.append(f"  adapters: [{', '.join(self.adapter_names)}]")
        if self.uses_portfolio_model:
            lines.append("  uses_portfolio_model: True")
        if self.tradable_symbols is not None:
            lines.append(f"  tradable_symbols: [{', '.join(self.tradable_symbols)}]")
        if self.reference_only_symbols:
            lines.append(f"  reference_only_symbols: [{', '.join(self.reference_only_symbols)}]")
        lines.append(f"  slots ({len(self.slots)}):")
        for slot in self.slots:
            scope_parts: list[str] = [slot.dtype.value]
            if slot.symbol_scope is not None:
                scope_parts.append(f"sym={slot.symbol_scope}")
            elif slot.is_cs:
                scope_parts.append("cs")
            elif slot.is_per_symbol:
                scope_parts.append("per_sym")
            else:
                scope_parts.append("scalar")
            if slot.tf_scope is not None:
                scope_parts.append(f"tf={slot.tf_scope}")
            kids = ",".join(f"#{c}" for c in slot.child_slots)
            lines.append(
                f"    [{slot.slot_id}] {type(slot.expr).__name__}({kids}) "
                f"[{' '.join(scope_parts)} warmup={slot.warmup_bars}]"
            )
        roots: list[str] = []
        root_pairs: tuple[tuple[str, int | None], ...] = (
            ("universe.where", self.universe_where_slot),
            ("long.enter", self.long_enter_slot),
            ("long.exit", self.long_exit_slot),
            ("long.order.price", self.long_order_price_slot),
            ("short.enter", self.short_enter_slot),
            ("short.exit", self.short_exit_slot),
            ("short.order.price", self.short_order_price_slot),
            ("size", self.size_slot),
            ("size.rank_by", self.rank_by_slot),
            ("weights", self.weights_slot),
            ("stop_loss", self.stop_loss_slot),
            ("take_profit", self.take_profit_slot),
            ("trailing_stop", self.trailing_stop_slot),
            ("scale_out.target", self.scale_out_target_slot),
            ("scale_out.long_target", self.scale_out_long_target_slot),
            ("scale_out.short_target", self.scale_out_short_target_slot),
            ("scale_out.be_trigger", self.scale_out_be_trigger_slot),
            ("scale_out.long_be_trigger", self.scale_out_long_be_trigger_slot),
            ("scale_out.short_be_trigger", self.scale_out_short_be_trigger_slot),
            ("scale_out.runner_target", self.scale_out_runner_target_slot),
            ("scale_out.long_runner_target", self.scale_out_long_runner_target_slot),
            ("scale_out.short_runner_target", self.scale_out_short_runner_target_slot),
        )
        for label, sid in root_pairs:
            if sid is not None:
                roots.append(f"{label}=#{sid}")
        for sym, sid in self.leg_weight_slots.items():
            roots.append(f"weights[{sym!r}]=#{sid}")
        for watch_name, sid in self.watch_slots.items():
            roots.append(f"watch.{watch_name}=#{sid}")
        if roots:
            lines.append(f"  roots: {', '.join(roots)}")
        if self.warnings:
            lines.append("  warnings:")
            lines.extend(f"    - {w}" for w in self.warnings)
        return "\n".join(lines)


def _infer_symbol_scope(expr: Expr[Any]) -> str | None:
    if expr.has_unbound_leaves() or expr.has_cs_node():
        return None
    syms = expr.referenced_symbols()
    if len(syms) == 1:
        return next(iter(syms))
    return None


class _SlotBuilder:
    """Topological DAG walker deduplicating AST nodes by ``(ExprKey, symbol_scope, tf_scope)``."""

    __slots__ = (
        "_base_ns",
        "_base_tf",
        "_has_any_cs",
        "_key_to_id",
        "_referenced_symbols",
        "_required_streams",
        "_slots",
        "_tf_set",
    )

    def __init__(self, base_tf: str | None) -> None:
        self._base_tf = base_tf
        self._base_ns = parse_timeframe_ns(base_tf) if base_tf is not None else None
        self._key_to_id: dict[tuple[ExprKey, str | None, str | None], int] = {}
        self._slots: list[SlotSpec] = []
        self._tf_set: set[str] = set()
        if base_tf is not None:
            self._tf_set.add(base_tf)
        self._has_any_cs = False
        self._referenced_symbols: set[str] = set()
        self._required_streams: set[str] = set()

    @property
    def slots(self) -> tuple[SlotSpec, ...]:
        return tuple(self._slots)

    @property
    def has_any_cs(self) -> bool:
        return self._has_any_cs

    @property
    def referenced_symbols(self) -> frozenset[str]:
        return frozenset(self._referenced_symbols)

    @property
    def required_streams(self) -> frozenset[str]:
        return frozenset(self._required_streams)

    def add_explicit_symbol(self, symbol: str) -> None:
        self._referenced_symbols.add(symbol)

    def intern_root(self, expr: Expr[Any]) -> int:
        return self._intern(expr, tf_scope=self._base_tf)

    def intern_opt(self, expr: Expr[Any] | None) -> int | None:
        return self.intern_root(expr) if expr is not None else None

    def intern_rule(self, rule: PriceRule | None) -> int | None:
        return self.intern_root(rule.expr) if rule is not None else None

    def _intern(self, expr: Expr[Any], tf_scope: str | None) -> int:
        is_per_sym = expr.has_unbound_leaves() or expr.has_cs_node()
        ref_syms = expr.referenced_symbols()
        sym_scope = next(iter(ref_syms)) if (not is_per_sym and len(ref_syms) == 1) else None
        key = (ExprKey(expr), sym_scope, tf_scope)
        existing = self._key_to_id.get(key)
        if existing is not None:
            return existing

        if isinstance(expr, TimeframeExpr):
            tf_ns = parse_timeframe_ns(expr.timeframe)
            if self._base_ns is not None and tf_ns < self._base_ns:
                raise InvalidExprError(
                    f"Sub-base .tf({expr.timeframe!r}) is finer than execution timeframe "
                    f"{self._base_tf!r}."
                )
            self._tf_set.add(expr.timeframe)
            operand_slot = self._intern(expr.operand, tf_scope=expr.timeframe)
            child_slots: tuple[int, ...] = (operand_slot,)
            warmup_bars = expr.intrinsic_warmup()
        else:
            child_slots = tuple(self._intern(child, tf_scope=tf_scope) for child in expr.children())
            slots = self._slots
            child_max = 0
            for cid in child_slots:
                w = slots[cid].warmup_bars
                if w > child_max:
                    child_max = w
            warmup_bars = child_max + expr.intrinsic_warmup()

        is_cs = expr.is_cs_node()
        if is_cs:
            self._has_any_cs = True
        if ref_syms:
            self._referenced_symbols.update(ref_syms)
        req_streams = expr.required_streams()
        if req_streams:
            self._required_streams.update(req_streams)

        slot_id = len(self._slots)
        slot = SlotSpec(
            slot_id=slot_id,
            expr=expr,
            child_slots=child_slots,
            symbol_scope=sym_scope,
            tf_scope=tf_scope,
            dtype=expr.dtype,
            warmup_bars=warmup_bars,
            is_per_symbol=is_per_sym,
            is_cs=is_cs,
        )
        self._slots.append(slot)
        self._key_to_id[key] = slot_id
        return slot_id

    def build_timeframes_and_warmup(self) -> tuple[tuple[str, ...], dict[str, int]]:
        sorted_tfs = tuple(sorted(self._tf_set, key=parse_timeframe_ns))
        warmup: dict[str, int] = {}
        if self._base_tf is None and any(s.tf_scope is None for s in self._slots):
            warmup["base"] = max(
                (s.warmup_bars for s in self._slots if s.tf_scope is None),
                default=0,
            )
        for tf in sorted_tfs:
            warmup[tf] = max(
                (s.warmup_bars for s in self._slots if s.tf_scope == tf),
                default=0,
            )
        return sorted_tfs, warmup


def _parse_opt_duration(dur: str | DurationSpec | None) -> DurationSpec | None:
    if dur is None or isinstance(dur, DurationSpec):
        return dur
    return parse_duration(dur)


def _parse_enum[E: Enum](val: str | E, enum_cls: type[E], param: str) -> E:
    if isinstance(val, enum_cls):
        return val
    try:
        return enum_cls(val)
    except ValueError as exc:
        opts = [repr(m.value) for m in enum_cls]
        fmt = (
            f"{opts[0]} or {opts[1]}"
            if len(opts) == 2
            else f"{', '.join(opts[:-1])}, or {opts[-1]}"
        )
        raise InvalidExprError(f"{param} must be {fmt}, got {val!r}.") from exc


@dataclass(frozen=True, slots=True)
class Strategy:
    """Immutable Polars-style declarative trading strategy specification."""

    name: str = "unnamed"
    universe_spec: UniverseSpec = UniverseSpec()
    long_rule: SideRule | None = None
    short_rule: SideRule | None = None
    size_spec: SizeSpec | None = None
    weights_spec: WeightsSpec | None = None
    stop_loss_spec: StopLossSpec | None = None
    take_profit_rule: PriceRule | None = None
    take_profit_dynamic: bool = False
    trailing_stop_rule: PriceRule | None = None
    max_hold_spec: DurationSpec | None = None
    session_flatten_spec: SessionFlattenSpec | None = None
    scale_out_spec: ScaleOutSpec | None = None
    adapters: tuple[Any, ...] = ()
    resolution_mode: ResolutionModeLiteral = "auto"
    watched: tuple[tuple[str, Expr[Any]], ...] = ()

    def __post_init__(self) -> None:
        _validate_strategy_name(self.name)
        if self.resolution_mode not in ("auto", "bar", "tick"):
            raise InvalidExprError(
                f"resolution_mode must be 'auto', 'bar', or 'tick', got {self.resolution_mode!r}."
            )

    def named(self, name: str) -> Strategy:
        """Return a new ``Strategy`` with updated ``name``."""
        return replace(self, name=_validate_strategy_name(name))

    def use(self, *adapters: Any) -> Strategy:
        """Attach data/execution adapters (e.g. ``Hyperliquid``, ``OxArchive``, ``TradFi``)."""
        if not adapters:
            raise InvalidExprError("use() requires at least one adapter instance.")
        merged: list[Any] = list(self.adapters)
        for adapter in adapters:
            if not isinstance(adapter, AdapterProtocol):
                raise InvalidExprError(
                    f"use() expected an AdapterProtocol instance with .name/.capabilities(), "
                    f"got {type(adapter).__name__!r}."
                )
            if adapter not in merged:
                merged.append(adapter)
        return replace(self, adapters=tuple(merged))

    def resolution(self, mode: ResolutionModeLiteral) -> Strategy:
        """Explicitly set execution/data resolution (``'auto'``, ``'bar'``, or ``'tick'``)."""
        if mode not in ("auto", "bar", "tick"):
            raise InvalidExprError(f"resolution() must be 'auto', 'bar', or 'tick', got {mode!r}.")
        return replace(self, resolution_mode=mode)

    def universe(
        self,
        *,
        where: Expr[bool] | bool | None = None,
        exclude: Sequence[str] = (),
    ) -> Strategy:
        """Return a new ``Strategy`` restricting the tradable instrument universe."""
        if isinstance(exclude, str | bytes):
            raise InvalidExprError("universe(exclude=...) must be a sequence of symbol strings.")
        where_expr = _coerce_bool_expr(where, "universe(where=...)") if where is not None else None
        dedup_exclude = tuple(dict.fromkeys(validate_symbol(s) for s in exclude))
        return replace(
            self,
            universe_spec=UniverseSpec(where=where_expr, exclude=dedup_exclude),
        )

    @staticmethod
    def _build_side_rule(
        side: str,
        *,
        enter: Expr[bool] | bool,
        exit: Expr[bool] | bool,
        order: OrderSpec,
        reenter: ReenterLiteral | ReenterMode,
        on_opposite: OppositeLiteral | OppositePolicy,
    ) -> SideRule:
        return SideRule(
            enter=_coerce_bool_expr(enter, f"{side}(enter=...)"),
            exit=_coerce_bool_expr(exit, f"{side}(exit=...)"),
            order=order,
            reenter=_parse_enum(reenter, ReenterMode, "reenter"),
            on_opposite=_parse_enum(on_opposite, OppositePolicy, "on_opposite"),
        )

    def long(
        self,
        *,
        enter: Expr[bool] | bool,
        exit: Expr[bool] | bool = False,
        order: OrderSpec = _DEFAULT_MARKET_ORDER,
        reenter: ReenterLiteral | ReenterMode = "on_reset",
        on_opposite: OppositeLiteral | OppositePolicy = "ignore",
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A long entry/exit rules."""
        return replace(
            self,
            long_rule=self._build_side_rule(
                "long",
                enter=enter,
                exit=exit,
                order=order,
                reenter=reenter,
                on_opposite=on_opposite,
            ),
        )

    def short(
        self,
        *,
        enter: Expr[bool] | bool,
        exit: Expr[bool] | bool = False,
        order: OrderSpec = _DEFAULT_MARKET_ORDER,
        reenter: ReenterLiteral | ReenterMode = "on_reset",
        on_opposite: OppositeLiteral | OppositePolicy = "ignore",
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A short entry/exit rules."""
        return replace(
            self,
            short_rule=self._build_side_rule(
                "short",
                enter=enter,
                exit=exit,
                order=order,
                reenter=reenter,
                on_opposite=on_opposite,
            ),
        )

    def size(
        self,
        *,
        pct_equity: Expr[float] | float | int | None = None,
        risk_pct: Expr[float] | float | int | None = None,
        equal_weight: bool = False,
        qty: Expr[float] | float | int | None = None,
        max_slots: int | None = None,
        max_gross: float | int | None = None,
        max_leverage: float | int | None = None,
        rank_by: Expr[float] | None = None,
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A position sizing policy."""
        if not isinstance(equal_weight, bool):
            raise InvalidExprError(f"equal_weight must be a bool, got {equal_weight!r}.")
        if max_gross is not None and max_leverage is not None:
            raise InvalidExprError("Specify at most one of max_gross or max_leverage.")
        resolved_gross = (
            float(_validate_finite_number(max_leverage, "size(max_leverage=...)"))
            if max_leverage is not None
            else (
                float(_validate_finite_number(max_gross, "size(max_gross=...)"))
                if max_gross is not None
                else (1e9 if qty is not None else 1.0)
            )
        )

        candidates: list[tuple[SizeKind, str | None, Any]] = [
            (k, label, raw)
            for k, label, raw, active in (
                (SizeKind.PCT_EQUITY, "size(pct_equity=...)", pct_equity, pct_equity is not None),
                (SizeKind.RISK_PCT, "size(risk_pct=...)", risk_pct, risk_pct is not None),
                (SizeKind.QTY, "size(qty=...)", qty, qty is not None),
                (SizeKind.EQUAL_WEIGHT, None, None, equal_weight),
            )
            if active
        ]
        if len(candidates) != 1:
            raise InvalidExprError(
                "size() requires exactly one of pct_equity=, risk_pct=, equal_weight=True, "
                f"or qty=; got {len(candidates)}."
            )
        kind, label, raw_val = candidates[0]
        expr = _coerce_float_expr(raw_val, label) if label is not None else None
        spec = SizeSpec(
            kind=kind, expr=expr, max_slots=max_slots, max_gross=resolved_gross, rank_by=rank_by
        )
        return replace(self, size_spec=spec)

    @overload
    def weights(
        self,
        target: Expr[float] | Mapping[str, Expr[float] | float | int],
        *,
        model: None = None,
        every: str | None = None,
        drift: float = 0.0,
        rel_drift: float = 0.0,
        always_close_zero: bool = True,
        drift_mode: DriftModeLiteral | DriftMode | None = None,
    ) -> Strategy: ...

    @overload
    def weights(
        self,
        target: None = None,
        *,
        model: PortfolioModel,
        every: str | None = None,
        drift: float = 0.0,
        rel_drift: float = 0.0,
        always_close_zero: bool = True,
        drift_mode: DriftModeLiteral | DriftMode | None = None,
    ) -> Strategy: ...

    def weights(
        self,
        target: Expr[float] | Mapping[str, Expr[float] | float | int] | None = None,
        *,
        model: PortfolioModel | None = None,
        every: str | None = None,
        drift: float = 0.0,
        rel_drift: float = 0.0,
        always_close_zero: bool = True,
        drift_mode: DriftModeLiteral | DriftMode | None = None,
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode B continuous target portfolio weights."""
        if target is not None and model is not None:
            raise InvalidExprError(
                "weights() cannot combine positional target with keyword model=."
            )
        if target is None and model is None:
            raise InvalidExprError("weights() requires either target or model=.")

        w_expr: Expr[float] | None = None
        w_legs: tuple[tuple[str, Expr[float]], ...] | None = None
        default_mode = DriftMode.PER_LEG

        if model is not None:
            if not isinstance(model, PortfolioModel):
                raise InvalidExprError(
                    "weights(model=...) requires an instance implementing PortfolioModel "
                    "(on_bar, target_weights, save_state, load_state, reset), "
                    f"got {type(model).__name__!r}."
                )
        elif isinstance(target, Mapping):
            if not target:
                raise InvalidExprError("weights() target dict cannot be empty.")
            w_legs = tuple(
                (
                    valid_sym := validate_symbol(sym),
                    _coerce_float_expr(raw_expr, f"weights[{valid_sym!r}]"),
                )
                for sym, raw_expr in target.items()
            )
            default_mode = DriftMode.BASKET_MAX
        elif isinstance(target, Expr):
            if target.dtype is not ExprDType.FLOAT:
                raise InvalidExprError(
                    f"weights() target Expr must be Expr[float], got Expr[{target.dtype.value}]."
                )
            w_expr = cast("Expr[float]", target)
        elif isinstance(target, PortfolioModel):
            raise InvalidExprError(
                "Pass a PortfolioModel via weights(model=...), not as a positional target."
            )
        else:
            raise InvalidExprError(
                "weights() target must be an Expr[float] or Mapping[str, Expr[float] | float], "
                f"got {type(target).__name__!r}."
            )

        resolved_mode = (
            _parse_enum(drift_mode, DriftMode, "drift_mode")
            if drift_mode is not None
            else default_mode
        )
        w_spec = WeightsSpec(
            expr=w_expr,
            legs=w_legs,
            model=model,
            every=every,
            drift=drift,
            rel_drift=rel_drift,
            always_close_zero=always_close_zero,
            drift_mode=resolved_mode,
        )
        return replace(self, weights_spec=w_spec)

    def stop_loss(
        self,
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        sl_anchor: StopAnchorLiteral | StopAnchor = "fill_price",
        ref: StopRefLiteral | StopRef = "rebalance_px",
        cooldown: StopCooldownLiteral | StopCooldown = "next_rebalance",
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A bracket or Mode B emergency stop-loss."""
        rule = PriceRule.from_kwargs(
            pct=pct, offset=offset, at=at, allow_at=True, context="stop_loss"
        )
        spec = StopLossSpec(
            rule=rule,
            sl_anchor=_parse_enum(sl_anchor, StopAnchor, "sl_anchor"),
            ref=_parse_enum(ref, StopRef, "ref"),
            cooldown=_parse_enum(cooldown, StopCooldown, "cooldown"),
        )
        return replace(self, stop_loss_spec=spec)

    def take_profit(
        self,
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        dynamic: bool = False,
    ) -> Strategy:
        """Return a new ``Strategy`` with a Mode A take-profit target."""
        if not isinstance(dynamic, bool):
            raise InvalidExprError(f"take_profit(dynamic=...) must be a bool, got {dynamic!r}.")
        rule = PriceRule.from_kwargs(
            pct=pct,
            offset=offset,
            at=at,
            allow_at=True,
            context="take_profit",
        )
        return replace(self, take_profit_rule=rule, take_profit_dynamic=dynamic)

    def trailing_stop(
        self,
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
    ) -> Strategy:
        """Return a new ``Strategy`` with a Mode A trailing stop (``pct=`` or ``offset=``)."""
        rule = PriceRule.from_kwargs(
            pct=pct,
            offset=offset,
            at=None,
            allow_at=False,
            context="trailing_stop",
        )
        return replace(self, trailing_stop_rule=rule)

    def max_hold(self, duration: str | DurationSpec) -> Strategy:
        """Return a new ``Strategy`` capping Mode A open position duration."""
        return replace(self, max_hold_spec=_parse_opt_duration(duration))

    def session_flatten(self, time: str, *, tz: str = "America/New_York") -> Strategy:
        """Force clean position flatten at the local session bell (e.g. ``'09:30'`` ET)."""
        return replace(self, session_flatten_spec=SessionFlattenSpec(time=time, tz=tz))

    def scale_out(
        self,
        fraction: float = 0.5,
        *,
        target: PriceRule | Expr[float] | float | int | None = None,
        long_target: PriceRule | Expr[float] | float | int | None = None,
        short_target: PriceRule | Expr[float] | float | int | None = None,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        be_trigger: Expr[float] | float | int | None = None,
        long_be_trigger: Expr[float] | float | int | None = None,
        short_be_trigger: Expr[float] | float | int | None = None,
        be_offset: float = 0.0,
        runner_target: PriceRule | Expr[float] | float | int | None = None,
        long_runner_target: PriceRule | Expr[float] | float | int | None = None,
        short_runner_target: PriceRule | Expr[float] | float | int | None = None,
        runner_max_hold: str | DurationSpec | None = None,
    ) -> Strategy:
        """Configure optional 2-leg Mode A partial scale-out + breakeven + runner target."""

        def _opt_rule(
            raw: PriceRule | Expr[float] | float | int | None, name: str
        ) -> PriceRule | None:
            if raw is None or isinstance(raw, PriceRule):
                return raw
            return PriceRule(PriceRuleKind.AT, _coerce_float_expr(raw, f"scale_out({name}=...)"))

        def _opt_expr(raw: Expr[float] | float | int | None, name: str) -> Expr[float] | None:
            return None if raw is None else _coerce_float_expr(raw, f"scale_out({name}=...)")

        has_dir_target = long_target is not None or short_target is not None
        if has_dir_target:
            if target is not None or pct is not None or offset is not None or at is not None:
                raise InvalidExprError(
                    "scale_out() cannot combine long_target=/short_target= with "
                    "target=, pct=, offset=, or at=."
                )
            target_rule: PriceRule | None = None
        elif target is not None:
            if pct is not None or offset is not None or at is not None:
                raise InvalidExprError(
                    "scale_out() cannot combine target= with pct=, offset=, or at=."
                )
            target_rule = _opt_rule(target, "target")
        else:
            target_rule = PriceRule.from_kwargs(
                pct=pct, offset=offset, at=at, allow_at=True, context="scale_out"
            )

        if be_trigger is not None and (long_be_trigger is not None or short_be_trigger is not None):
            raise InvalidExprError(
                "scale_out() cannot combine be_trigger= with long_be_trigger= or short_be_trigger=."
            )
        if runner_target is not None and (
            long_runner_target is not None or short_runner_target is not None
        ):
            raise InvalidExprError(
                "scale_out() cannot combine runner_target= with long_runner_target= or "
                "short_runner_target=."
            )

        spec = ScaleOutSpec(
            fraction=fraction,
            target=target_rule,
            be_trigger=_opt_expr(be_trigger, "be_trigger"),
            be_offset=be_offset,
            runner_target=_opt_rule(runner_target, "runner_target"),
            runner_max_hold=_parse_opt_duration(runner_max_hold),
            long_target=_opt_rule(long_target, "long_target"),
            short_target=_opt_rule(short_target, "short_target"),
            long_be_trigger=_opt_expr(long_be_trigger, "long_be_trigger"),
            short_be_trigger=_opt_expr(short_be_trigger, "short_be_trigger"),
            long_runner_target=_opt_rule(long_runner_target, "long_runner_target"),
            short_runner_target=_opt_rule(short_runner_target, "short_runner_target"),
        )
        return replace(self, scale_out_spec=spec)

    def watch(self, **exprs: Expr[Any] | float | int | bool) -> Strategy:
        """Return a new ``Strategy`` recording named telemetry expressions on each base bar."""
        if not exprs:
            raise InvalidExprError("watch() requires at least one named expression.")
        merged: dict[str, Expr[Any]] = dict(self.watched)
        for key, val in exprs.items():
            if not key or not key.isidentifier():
                raise InvalidExprError(f"Invalid watch field name {key!r}.")
            merged[key] = as_expr(val)
        return replace(self, watched=tuple(merged.items()))

    def inspect(
        self,
        timeframe: str | None = None,
        instruments: InstrumentsInput | None = None,
        *,
        symbol: str | None = None,
        reference_only: Sequence[str] = (),
    ) -> StrategyPlan:
        """Validate DSL invariants, adapter capabilities, and lower AST into ``StrategyPlan``."""
        if timeframe is not None:
            parse_timeframe_ns(timeframe)
        if symbol is not None:
            validate_symbol(symbol)
        ref_only_set = frozenset(validate_symbol(s) for s in reference_only)

        if self.universe_spec.where is not None and self.universe_spec.where.has_cs_node():
            raise InvalidExprError(
                "universe(where=...) cannot contain cross-sectional (.cs) operators."
            )

        has_mode_a = self.long_rule is not None or self.short_rule is not None
        has_mode_b = self.weights_spec is not None
        if has_mode_a and has_mode_b:
            raise InvalidExprError(
                f"Strategy {self.name!r} cannot combine Mode A (.long/.short) "
                "and Mode B (.weights)."
            )
        if not has_mode_a and not has_mode_b:
            raise InvalidExprError(
                f"Strategy {self.name!r} must define either Mode A (.long/.short) "
                "or Mode B (.weights)."
            )

        mode = StrategyMode.MODE_A if has_mode_a else StrategyMode.MODE_B
        model_obj = self.weights_spec.model if self.weights_spec is not None else None
        uses_portfolio_model = model_obj is not None
        excluded_set = frozenset(self.universe_spec.exclude)
        if model_obj is not None:
            excluded_set = excluded_set | model_exclude_symbols(model_obj)
        warnings: list[str] = []

        if mode is StrategyMode.MODE_A:
            self._validate_mode_a(warnings)
        else:
            self._validate_mode_b(timeframe=timeframe, excluded_set=excluded_set)

        builder = _SlotBuilder(base_tf=timeframe)

        def _intern_side(side: SideRule | None) -> tuple[int | None, int | None, int | None]:
            if side is None:
                return None, None, None
            return (
                builder.intern_root(side.enter),
                builder.intern_root(side.exit),
                builder.intern_rule(side.order.price),
            )

        universe_where_slot = builder.intern_opt(self.universe_spec.where)
        long_enter_slot, long_exit_slot, long_order_price_slot = _intern_side(self.long_rule)
        short_enter_slot, short_exit_slot, short_order_price_slot = _intern_side(self.short_rule)
        size_slot = builder.intern_opt(self.size_spec.expr) if self.size_spec else None
        rank_by_slot = builder.intern_opt(self.size_spec.rank_by) if self.size_spec else None

        weights_slot: int | None = None
        leg_weight_slots: dict[str, int] = {}
        if self.weights_spec is not None:
            if self.weights_spec.expr is not None:
                weights_slot = builder.intern_root(self.weights_spec.expr)
            elif self.weights_spec.legs is not None:
                for sym, leg_expr in self.weights_spec.legs:
                    builder.add_explicit_symbol(sym)
                    leg_weight_slots[sym] = builder.intern_root(leg_expr)

        stop_loss_slot = builder.intern_rule(
            self.stop_loss_spec.rule if self.stop_loss_spec is not None else None
        )
        take_profit_slot = builder.intern_rule(self.take_profit_rule)
        trailing_stop_slot = builder.intern_rule(self.trailing_stop_rule)
        so = self.scale_out_spec
        scale_out_target_slot = builder.intern_rule(so.target if so else None)
        scale_out_long_target_slot = builder.intern_rule(so.long_target if so else None)
        scale_out_short_target_slot = builder.intern_rule(so.short_target if so else None)
        scale_out_be_trigger_slot = builder.intern_opt(so.be_trigger if so else None)
        scale_out_long_be_trigger_slot = builder.intern_opt(so.long_be_trigger if so else None)
        scale_out_short_be_trigger_slot = builder.intern_opt(so.short_be_trigger if so else None)
        scale_out_runner_target_slot = builder.intern_rule(so.runner_target if so else None)
        scale_out_long_runner_target_slot = builder.intern_rule(
            so.long_runner_target if so else None
        )
        scale_out_short_runner_target_slot = builder.intern_rule(
            so.short_runner_target if so else None
        )

        watch_slots = {
            watch_name: builder.intern_root(watch_expr) for watch_name, watch_expr in self.watched
        }

        ref_symbols = builder.referenced_symbols
        required_streams = builder.required_streams
        if model_obj is not None:
            required_streams = required_streams | model_required_streams(model_obj)
        adapter_names = tuple(a.name for a in self.adapters)

        # Compute min_resolution statically from AST order specs + explicit resolution override
        has_post_only_limit = any(
            r is not None and r.order.kind is OrderKind.LIMIT and r.order.post_only
            for r in (self.long_rule, self.short_rule)
        )
        min_resolution: ResolutionLiteral = (
            ("tick" if has_post_only_limit else "bar")
            if self.resolution_mode == "auto"
            else self.resolution_mode
        )

        # Static adapter capability validation when adapters are attached via .use(...)
        adapter_ref_syms: set[str] = set()
        adapter_tradable_syms: list[str] = []
        seen_tradable: set[str] = set()
        if self.adapters:
            caps = [a.capabilities() for a in self.adapters]
            provided_streams: set[str] = set()
            supported_res: set[str] = set()
            tradable_res: set[str] = set()
            has_tradable_adapter = False
            for cap in caps:
                provided_streams.update(cap.provides_streams)
                supported_res.update(cap.resolutions)
                if cap.tradeable:
                    has_tradable_adapter = True
                    tradable_res.update(cap.resolutions)
                    if cap.symbols is not None:
                        for s in sorted(cap.symbols):
                            if s not in excluded_set and s not in seen_tradable:
                                seen_tradable.add(s)
                                adapter_tradable_syms.append(s)

            missing_streams = sorted(required_streams - provided_streams)
            if missing_streams:
                raise CompilationError(
                    f"Strategy {self.name!r} requires auxiliary stream(s) {missing_streams}, "
                    f"which none of the attached adapters {list(adapter_names)} provide "
                    f"(available streams: {sorted(provided_streams)}). "
                    "Attach an adapter that supplies these streams (e.g. OxArchive() or "
                    "Hyperliquid()) or pass pre-enriched DataFrames."
                )

            effective_tick_res = tradable_res if has_tradable_adapter else supported_res
            if min_resolution == "tick" and "tick" not in effective_tick_res:
                raise CompilationError(
                    f"Strategy {self.name!r} requires min_resolution='tick', but attached "
                    f"adapters {list(adapter_names)} only support resolutions "
                    f"{sorted(effective_tick_res)}. Attach a tick-capable adapter (e.g. "
                    "OxArchive() or Hyperliquid())."
                )

            for sym in ref_symbols:
                claimed_ref = any(
                    (not cap.tradeable) and a.can_provide_symbol(sym)
                    for a, cap in zip(self.adapters, caps, strict=True)
                )
                if claimed_ref and sym not in seen_tradable:
                    adapter_ref_syms.add(sym)
        elif required_streams:
            warnings.append(
                f"Strategy {self.name!r} references auxiliary stream(s) "
                f"{sorted(required_streams)} without attached .use(...) adapters; "
                "ensure these columns are present in data= or attach an adapter "
                "(e.g. OxArchive() or Hyperliquid())."
            )

        inst_map: dict[str, InstrumentId] | None = None
        tradable_symbols: tuple[str, ...] | None = None
        reference_only_symbols: tuple[str, ...] = ()

        if instruments is not None:
            inst_map = resolve_instrument_map(instruments)
            missing_refs = sorted(sym for sym in ref_symbols if sym not in inst_map)
            if missing_refs:
                raise CompilationError(
                    f"Strategy {self.name!r} references symbol alias(es) {missing_refs} "
                    f"not present in instruments {sorted(inst_map)}."
                )
            non_tradable = excluded_set | ref_only_set | adapter_ref_syms
            if self.weights_spec is not None and self.weights_spec.legs is not None:
                tradable_symbols = tuple(sym for sym, _ in self.weights_spec.legs)
            elif symbol is not None and symbol in inst_map:
                tradable_symbols = (symbol,)
            else:
                tradable_symbols = tuple(alias for alias in inst_map if alias not in non_tradable)
            if not tradable_symbols:
                raise CompilationError(
                    f"Strategy {self.name!r} has zero tradable instruments "
                    "after universe exclusions."
                )
            tradable_set = frozenset(tradable_symbols)
            reference_only_symbols = tuple(
                sorted(sym for sym in ref_symbols if sym not in tradable_set)
            )
        else:
            if symbol is not None:
                tradable_symbols = (symbol,)
                reference_only_symbols = tuple(sorted(sym for sym in ref_symbols if sym != symbol))
            elif adapter_tradable_syms or adapter_ref_syms or ref_only_set:
                if adapter_tradable_syms:
                    tradable_symbols = tuple(adapter_tradable_syms)
                ref_set = adapter_ref_syms | (ref_symbols & ref_only_set)
                if tradable_symbols is not None:
                    ref_set |= ref_symbols - frozenset(tradable_symbols)
                reference_only_symbols = tuple(sorted(ref_set))

        if (
            mode is StrategyMode.MODE_A
            and self.size_spec is not None
            and self.size_spec.max_slots is not None
            and self.size_spec.rank_by is None
            and (builder.has_any_cs or (tradable_symbols is not None and len(tradable_symbols) > 1))
        ):
            raise InvalidExprError(
                "Mode A .size(max_slots=...) on a multi-asset or cross-sectional strategy "
                "requires an explicit rank_by=Expr[float] tie-breaker."
            )

        timeframes, warmup_by_tf = builder.build_timeframes_and_warmup()
        if model_obj is not None:
            m_warmup = model_warmup_bars(model_obj)
            if m_warmup > 0:
                tf_key = timeframe if timeframe is not None else "base"
                warmup_by_tf[tf_key] = max(warmup_by_tf.get(tf_key, 0), m_warmup)
        return StrategyPlan(
            strategy_name=self.name,
            mode=mode,
            base_timeframe=timeframe,
            slots=builder.slots,
            timeframes=timeframes,
            warmup_by_tf=warmup_by_tf,
            referenced_symbols=ref_symbols,
            warnings=tuple(warnings),
            instrument_map=inst_map,
            tradable_symbols=tradable_symbols,
            reference_only_symbols=reference_only_symbols,
            required_streams=required_streams,
            min_resolution=min_resolution,
            adapter_names=adapter_names,
            uses_portfolio_model=uses_portfolio_model,
            universe_where_slot=universe_where_slot,
            long_enter_slot=long_enter_slot,
            long_exit_slot=long_exit_slot,
            long_order_price_slot=long_order_price_slot,
            short_enter_slot=short_enter_slot,
            short_exit_slot=short_exit_slot,
            short_order_price_slot=short_order_price_slot,
            size_slot=size_slot,
            rank_by_slot=rank_by_slot,
            weights_slot=weights_slot,
            leg_weight_slots=leg_weight_slots,
            stop_loss_slot=stop_loss_slot,
            take_profit_slot=take_profit_slot,
            trailing_stop_slot=trailing_stop_slot,
            scale_out_target_slot=scale_out_target_slot,
            scale_out_long_target_slot=scale_out_long_target_slot,
            scale_out_short_target_slot=scale_out_short_target_slot,
            scale_out_be_trigger_slot=scale_out_be_trigger_slot,
            scale_out_long_be_trigger_slot=scale_out_long_be_trigger_slot,
            scale_out_short_be_trigger_slot=scale_out_short_be_trigger_slot,
            scale_out_runner_target_slot=scale_out_runner_target_slot,
            scale_out_long_runner_target_slot=scale_out_long_runner_target_slot,
            scale_out_short_runner_target_slot=scale_out_short_runner_target_slot,
            watch_slots=watch_slots,
        )

    def _validate_mode_a(self, warnings: list[str]) -> None:
        if self.size_spec is None:
            raise InvalidExprError(
                f"Mode A strategy {self.name!r} requires an explicit .size(...) policy."
            )
        if self.size_spec.kind is SizeKind.RISK_PCT and self.stop_loss_spec is None:
            raise InvalidExprError(
                f"Mode A strategy {self.name!r} uses .size(risk_pct=...) without .stop_loss(...)."
            )
        if self.stop_loss_spec is not None:
            if (
                self.stop_loss_spec.ref is not StopRef.REBALANCE_PX
                or self.stop_loss_spec.cooldown is not StopCooldown.NEXT_REBALANCE
            ):
                raise InvalidExprError(
                    "stop_loss(ref=..., cooldown=...) options are only valid in Mode B (.weights)."
                )
            if self.stop_loss_spec.sl_anchor is StopAnchor.LIMIT_PRICE:
                for side_label, side_rule in (
                    ("long", self.long_rule),
                    ("short", self.short_rule),
                ):
                    if side_rule is not None and side_rule.order.kind is OrderKind.MARKET:
                        raise InvalidExprError(
                            f"sl_anchor='limit_price' cannot be used when {side_label} side "
                            "uses Order.market(); use Order.limit()/Order.stop() or "
                            "sl_anchor='fill_price'."
                        )

        for side_label, side_rule in (("long", self.long_rule), ("short", self.short_rule)):
            if (
                side_rule is not None
                and isinstance(side_rule.enter, HoldExpr)
                and side_rule.reenter is ReenterMode.ON_RESET
            ):
                warnings.append(
                    f"{side_label}.enter has HoldExpr (nt.hold) as root with reenter='on_reset'; "
                    "nt.hold does not auto-reset when a position closes via stop-loss or "
                    "take-profit."
                )

    def _validate_mode_b(
        self,
        *,
        timeframe: str | None,
        excluded_set: frozenset[str],
    ) -> None:
        assert self.weights_spec is not None
        for spec_val, msg in (
            (
                self.size_spec,
                ".size(...) is only valid for Mode A (.long/.short), not Mode B (.weights).",
            ),
            (self.take_profit_rule, ".take_profit(...) is not supported in Mode B (.weights)."),
            (self.trailing_stop_rule, ".trailing_stop(...) is not supported in Mode B (.weights)."),
            (self.max_hold_spec, ".max_hold(...) is not supported in Mode B (.weights)."),
            (self.scale_out_spec, ".scale_out(...) is only supported in Mode A (.long/.short)."),
        ):
            if spec_val is not None:
                raise InvalidExprError(msg)
        if self.stop_loss_spec is not None:
            if self.stop_loss_spec.sl_anchor is not StopAnchor.FILL_PRICE:
                raise InvalidExprError(
                    "stop_loss(sl_anchor=...) is only valid for Mode A (.long/.short)."
                )
            if self.stop_loss_spec.rule.kind is PriceRuleKind.AT:
                raise InvalidExprError(
                    "Mode B emergency .stop_loss(...) requires pct= or offset=, not at=."
                )

        if (
            timeframe is not None
            and self.weights_spec.every is not None
            and parse_timeframe_ns(self.weights_spec.every) < parse_timeframe_ns(timeframe)
        ):
            raise InvalidExprError(
                f"Mode B rebalance schedule every={self.weights_spec.every!r} cannot be finer "
                f"than execution timeframe {timeframe!r}."
            )

        if self.weights_spec.legs is not None:
            for sym, leg_expr in self.weights_spec.legs:
                if sym in excluded_set:
                    raise InvalidExprError(
                        f"Mode B dict weight symbol {sym!r} cannot be excluded in .universe()."
                    )
                if leg_expr.has_unbound_leaves():
                    raise InvalidExprError(
                        f"Mode B dict weight for {sym!r} contains unbound leaf bar fields; "
                        "bind all leaves explicitly via .on('SYM') or field['SYM']."
                    )
                if leg_expr.has_cs_node():
                    raise InvalidExprError(
                        f"Mode B dict weight for {sym!r} cannot contain cross-sectional (.cs) "
                        "operators."
                    )

    def compile(
        self,
        *,
        instruments: InstrumentsInput,
        timeframe: str,
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        strategy_id: str | None = None,
        reference_only: Sequence[str] = (),
        _plan: StrategyPlan | None = None,
    ) -> NaughtyStrategy:
        """Compile this ``Strategy`` into a native ``NaughtyStrategy``."""
        from naughty.compiler import compile_strategy

        if _plan is not None:
            return cast("Any", compile_strategy)(
                self,
                instruments=instruments,
                timeframe=timeframe,
                missing_bar=missing_bar,
                ffill_limit=ffill_limit,
                sync_grace_ms=sync_grace_ms,
                rebalance_timeout_ms=rebalance_timeout_ms,
                strategy_id=strategy_id,
                reference_only=reference_only,
                _plan=_plan,
            )
        return compile_strategy(
            self,
            instruments=instruments,
            timeframe=timeframe,
            missing_bar=missing_bar,
            ffill_limit=ffill_limit,
            sync_grace_ms=sync_grace_ms,
            rebalance_timeout_ms=rebalance_timeout_ms,
            strategy_id=strategy_id,
            reference_only=reference_only,
        )


__all__ = [
    "Choice",
    "DriftMode",
    "DriftModeLiteral",
    "DurationKind",
    "DurationSpec",
    "InstrumentsInput",
    "MissingBarPolicy",
    "OppositeLiteral",
    "OppositePolicy",
    "Order",
    "OrderKind",
    "OrderSpec",
    "ParamSpec",
    "PriceRule",
    "PriceRuleKind",
    "Range",
    "ReenterLiteral",
    "ReenterMode",
    "ResolutionModeLiteral",
    "ScaleOutSpec",
    "SessionFlattenSpec",
    "SideRule",
    "SizeKind",
    "SizeSpec",
    "SlotSpec",
    "StopAnchor",
    "StopAnchorLiteral",
    "StopCooldown",
    "StopCooldownLiteral",
    "StopLossSpec",
    "StopRef",
    "StopRefLiteral",
    "Strategy",
    "StrategyMode",
    "StrategyPlan",
    "StrategyTemplate",
    "UniverseSpec",
    "WeightsSpec",
    "parse_duration",
    "resolve_instrument_map",
    "strategy",
]
