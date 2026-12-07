"""Typed order, duration, price rule, sizing, risk, and mode specification value objects."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal, cast

from nautilus_trader.model import InstrumentId

from naughty.expr import (
    Expr,
    ExprDType,
    InvalidExprError,
    LiteralExpr,
    UnaryExpr,
    UnaryOp,
    parse_clock_time_sec,
    parse_timeframe_ns,
    resolve_zoneinfo,
    validate_symbol,
)
from naughty.expr.validation import UNIT_NS, require_finite_number
from naughty.portfolio import (
    PortfolioModel,
    model_exclude_symbols,
    model_history_window,
    model_required_streams,
    model_warmup_bars,
)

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
_WALL_DURATION_NS: Final[dict[str, int]] = {"ms": 1_000_000, **UNIT_NS}


def _validate_strategy_name(name: str) -> str:
    if not isinstance(name, str) or not name or name != name.strip():
        raise InvalidExprError(
            "Strategy name must be a non-empty string without surrounding whitespace, "
            f"got {name!r}."
        )
    return name


def _coerce_float_expr(val: object, context: str) -> Expr[float]:
    if isinstance(val, Expr):
        if val.dtype is not ExprDType.FLOAT:
            raise InvalidExprError(f"{context} requires Expr[float], got Expr[{val.dtype.value}].")
        return cast("Expr[float]", val)
    num = require_finite_number(val, context)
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


def _parse_opt_duration(dur: str | DurationSpec | None) -> DurationSpec | None:
    if dur is None or isinstance(dur, DurationSpec):
        return dur
    return parse_duration(dur)


def _parse_enum[E: StrEnum](val: str | E, enum_cls: type[E], param: str) -> E:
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


# --- Typed Order, Duration, Size & Risk Value Objects ---


class DurationKind(StrEnum):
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


class PriceRuleKind(StrEnum):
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
        const_val = _extract_constant_float(self.expr)
        if const_val is not None:
            if not math.isfinite(const_val):
                raise InvalidExprError(
                    f"Non-finite literal {self.kind.value}={const_val} is forbidden."
                )
            if self.kind in (PriceRuleKind.PCT, PriceRuleKind.OFFSET) and const_val < 0.0:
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


def _validate_positive_risk_rule(rule: PriceRule, context: str) -> None:
    """Reject constant ``<= 0.0`` or non-finite literals on risk exit ``PriceRule`` specs."""
    const_val = _extract_constant_float(rule.expr)
    if const_val is not None and (not math.isfinite(const_val) or const_val <= 0.0):
        raise InvalidExprError(
            f"{context} literal {rule.kind.value}={const_val} must be finite and > 0.0."
        )


def _parse_side_price_rule(
    *,
    side: str,
    rule: PriceRule | None,
    pct: Expr[float] | float | int | None,
    offset: Expr[float] | float | int | None,
    at: Expr[float] | float | int | None,
    allow_at: bool,
    context: str,
) -> PriceRule | None:
    has_kw = pct is not None or offset is not None or at is not None
    if rule is not None:
        if not isinstance(rule, PriceRule):
            raise InvalidExprError(f"{context}({side}=...) must be a PriceRule, got {rule!r}.")
        if not allow_at and rule.kind is PriceRuleKind.AT:
            raise InvalidExprError(f"{context}({side}=...) only supports pct or offset, not at.")
        if has_kw:
            raise InvalidExprError(
                f"{context}() cannot combine {side}= with {side}_pct=, {side}_offset=, "
                f"or {side}_at=."
            )
        return rule
    if not has_kw:
        return None
    return PriceRule.from_kwargs(
        pct=pct,
        offset=offset,
        at=at,
        allow_at=allow_at,
        context=f"{context}({side})",
    )


def _parse_directional_price_rules(
    *,
    pct: Expr[float] | float | int | None,
    offset: Expr[float] | float | int | None,
    at: Expr[float] | float | int | None,
    long: PriceRule | None,
    short: PriceRule | None,
    long_pct: Expr[float] | float | int | None,
    short_pct: Expr[float] | float | int | None,
    long_offset: Expr[float] | float | int | None,
    short_offset: Expr[float] | float | int | None,
    long_at: Expr[float] | float | int | None,
    short_at: Expr[float] | float | int | None,
    allow_at: bool,
    context: str,
) -> tuple[PriceRule | None, PriceRule | None, PriceRule | None]:
    """Parse shared ``(pct/offset/at)`` or directional ``(long_*/short_*)`` price rules."""
    has_shared = pct is not None or offset is not None or at is not None
    has_dir = any(
        val is not None
        for val in (
            long,
            short,
            long_pct,
            short_pct,
            long_offset,
            short_offset,
            long_at,
            short_at,
        )
    )
    if has_shared and has_dir:
        raise InvalidExprError(
            f"{context}() cannot mix shared pct=/offset=/at= with directional "
            "long=/short=/long_*/short_* arguments."
        )
    if has_dir:
        long_rule = _parse_side_price_rule(
            side="long",
            rule=long,
            pct=long_pct,
            offset=long_offset,
            at=long_at,
            allow_at=allow_at,
            context=context,
        )
        short_rule = _parse_side_price_rule(
            side="short",
            rule=short,
            pct=short_pct,
            offset=short_offset,
            at=short_at,
            allow_at=allow_at,
            context=context,
        )
        return None, long_rule, short_rule
    shared = PriceRule.from_kwargs(
        pct=pct,
        offset=offset,
        at=at,
        allow_at=allow_at,
        context=context,
    )
    return shared, None, None


class OrderKind(StrEnum):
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


class StopAnchor(StrEnum):
    """Mode A bracket anchor reference price."""

    FILL_PRICE = "fill_price"
    LIMIT_PRICE = "limit_price"


class StopRef(StrEnum):
    """Mode B emergency stop-loss reference mark."""

    REBALANCE_PX = "rebalance_px"
    AVG_ENTRY = "avg_entry"


class StopCooldown(StrEnum):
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
        _validate_positive_risk_rule(self.rule, "stop_loss")
        if not isinstance(self.sl_anchor, StopAnchor):
            raise InvalidExprError(f"Expected StopAnchor, got {self.sl_anchor!r}.")
        if not isinstance(self.ref, StopRef):
            raise InvalidExprError(f"Expected StopRef, got {self.ref!r}.")
        if not isinstance(self.cooldown, StopCooldown):
            raise InvalidExprError(f"Expected StopCooldown, got {self.cooldown!r}.")


class SizeKind(StrEnum):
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
            if const_val is not None and (not math.isfinite(const_val) or const_val <= 0.0):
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

        gross = require_finite_number(self.max_gross, "max_gross")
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


def _check_scale_out_group(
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


def _check_scale_out_rule(label: str, val: Any) -> None:
    if not isinstance(val, PriceRule):
        raise InvalidExprError(f"scale_out.{label} must be a PriceRule, got {val!r}.")


def _check_scale_out_float_expr(label: str, val: Any) -> None:
    if not isinstance(val, Expr) or val.dtype is not ExprDType.FLOAT:
        raise InvalidExprError(f"scale_out.{label} must be Expr[float] or None.")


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
        frac = float(require_finite_number(self.fraction, "scale_out(fraction=...)"))
        if not (0.0 < frac < 1.0):
            raise InvalidExprError(
                f"scale_out(fraction=...) must be strictly in (0.0, 1.0), got {frac}."
            )
        object.__setattr__(self, "fraction", frac)

        _check_scale_out_group(
            "target",
            self.target,
            self.long_target,
            self.short_target,
            _check_scale_out_rule,
            required=True,
        )
        _check_scale_out_group(
            "be_trigger",
            self.be_trigger,
            self.long_be_trigger,
            self.short_be_trigger,
            _check_scale_out_float_expr,
        )
        object.__setattr__(
            self,
            "be_offset",
            float(require_finite_number(self.be_offset, "scale_out(be_offset=...)")),
        )
        _check_scale_out_group(
            "runner_target",
            self.runner_target,
            self.long_runner_target,
            self.short_runner_target,
            _check_scale_out_rule,
        )
        if self.runner_max_hold is not None and not isinstance(self.runner_max_hold, DurationSpec):
            raise InvalidExprError(
                "scale_out.runner_max_hold must be DurationSpec or None, "
                f"got {self.runner_max_hold!r}."
            )


# --- Strategy Rule Containers ---


class ReenterMode(StrEnum):
    """Post-close re-entry arming behavior for Mode A discrete trades."""

    ON_RESET = "on_reset"
    IMMEDIATE = "immediate"


class OppositePolicy(StrEnum):
    """Behavior when the opposite Mode A side signals while a position is open."""

    IGNORE = "ignore"
    REVERSE = "reverse"


class DriftMode(StrEnum):
    """Portfolio rebalance drift metric for Mode B target weights."""

    PER_LEG = "per_leg"
    BASKET_MAX = "basket_max"
    BASKET_L1 = "basket_l1"


class StrategyMode(StrEnum):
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
        drift_num = require_finite_number(self.drift, "weights(drift=...)")
        if drift_num < 0.0:
            raise InvalidExprError(f"weights(drift=...) must be >= 0.0, got {drift_num}.")
        object.__setattr__(self, "drift", float(drift_num))
        rel_drift_num = require_finite_number(self.rel_drift, "weights(rel_drift=...)")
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


__all__ = [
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
    "PriceRule",
    "PriceRuleKind",
    "ReenterLiteral",
    "ReenterMode",
    "ResolutionModeLiteral",
    "ScaleOutSpec",
    "SessionFlattenSpec",
    "SideRule",
    "SizeKind",
    "SizeSpec",
    "StopAnchor",
    "StopAnchorLiteral",
    "StopCooldown",
    "StopCooldownLiteral",
    "StopLossSpec",
    "StopRef",
    "StopRefLiteral",
    "StrategyMode",
    "UniverseSpec",
    "WeightsSpec",
    "parse_duration",
]
