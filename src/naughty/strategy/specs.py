"""Typed order, duration, price rule, sizing, risk, and mode specification value objects."""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal, TypedDict, Unpack
lazy import math
lazy from collections.abc import Mapping, Sequence
lazy from datetime import date, datetime

lazy from nautilus_trader.model import InstrumentId

from naughty.expr import (
    Expr,
    ExprDType,
    ExprKey,
    FfillLimitInput,
    InvalidExprError,
    LiteralExpr,
    UnaryExpr,
    UnaryOp,
    parse_clock_time_sec,
    parse_timeframe_ns,
    parse_wall_duration_ns,
    require_bool_expr,
    require_float_expr,
    resolve_ffill_limit,
    resolve_zoneinfo,
    validate_symbol,
)
from naughty.expr.validation import (
    UNIT_NS,
    require_bool_flag,
    require_finite_number,
    require_int_ge,
    require_trimmed_str,
)
lazy from naughty.portfolio import (
    PortfolioModel,
    model_exclude_symbols,
    model_history_window,
    model_required_streams,
    model_warmup_bars,
)

type ReenterLiteral = Literal["on_reset", "immediate"]
type OppositeLiteral = Literal["ignore", "reverse"]
type EntryConflictLiteral = Literal["skip", "oco"]
type StopAnchorLiteral = Literal["fill_price", "limit_price"]
type StopRefLiteral = Literal["rebalance_px", "avg_entry"]
type StopCooldownLiteral = Literal["next_rebalance", "on_sign_flip"]
type DriftModeLiteral = Literal["per_leg", "basket_max", "basket_l1"]
type MissingBarPolicy = Literal["ffill", "skip"]
type StalePositionPolicy = Literal["flatten", "hold"]
type UniverseDropPolicy = Literal["hold", "exit"]
type ResolutionModeLiteral = Literal["auto", "bar", "tick"]
type InstrumentsInput = Mapping[str, str | InstrumentId] | Sequence[str | InstrumentId]

_DURATION_RE: Final[re.Pattern[str]] = re.compile(r"([0-9]+)(b|ms|s|m|h|d|w)")
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_WALL_DURATION_NS: Final[frozendict[str, int]] = frozendict({"ms": 1_000_000, **UNIT_NS})
_EPOCH_ORDINAL: Final[int] = 719_163
_DAY_NS: Final[int] = 86_400 * 1_000_000_000
_WEEK_NS: Final[int] = 7 * _DAY_NS
_MONDAY_1970_01_05_NS: Final[int] = 4 * _DAY_NS


_UNSET = sentinel("_UNSET")


def _require_type[T](val: object, cls: type[T], label: str | None = None) -> T:
    if not isinstance(val, cls):
        prefix = f"{label} must be {cls.__name__}" if label else f"Expected {cls.__name__}"
        raise InvalidExprError(f"{prefix}, got {val!r}.")
    return val


def _validate_strategy_name(name: str) -> str:
    return require_trimmed_str(name, "Strategy name")


def _coerce_float_expr(val: object, context: str) -> Expr[float]:
    if isinstance(val, Expr):
        return require_float_expr(val, context)
    return LiteralExpr(float(require_finite_number(val, context)), ExprDType.FLOAT)


def _coerce_bool_expr(val: object, context: str) -> Expr[bool]:
    if isinstance(val, Expr):
        return require_bool_expr(val, context)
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
        _require_type(self.kind, DurationKind)
        active, other, err = (
            (
                self.bars,
                self.nanoseconds,
                "BARS DurationSpec requires integer bars >= 1 and nanoseconds=None.",
            )
            if self.kind is DurationKind.BARS
            else (
                self.nanoseconds,
                self.bars,
                "WALL DurationSpec requires integer nanoseconds > 0 and bars=None.",
            )
        )
        if (
            isinstance(active, bool)
            or not isinstance(active, int)
            or active < 1
            or other is not None
        ):
            raise InvalidExprError(err)


def parse_duration(spec: str) -> DurationSpec:
    """Parse ``'<N>b'`` (``N >= 1``) or ``'<N><ms|s|m|h|d|w>'`` into a ``DurationSpec``."""
    if not isinstance(spec, str):
        raise InvalidExprError(f"Duration literal must be a string, got {type(spec).__name__!r}.")
    match = _DURATION_RE.fullmatch(spec)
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
        _require_type(self.kind, PriceRuleKind)
        require_float_expr(self.expr, "PriceRule.expr")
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


def _resolve_directional_pair[T](
    shared: T | None, long_val: T | None, short_val: T | None
) -> tuple[T | None, T | None]:
    """Resolve effective ``(long, short)`` values with symmetric ``shared`` fallback."""
    return (shared, shared) if shared is not None else (long_val, short_val)


def _pick_directional[T](
    shared: T | None, long_val: T | None, short_val: T | None, is_long: bool
) -> T | None:
    """Select active side value with symmetric ``shared`` fallback."""
    return shared if shared is not None else (long_val if is_long else short_val)


def _validate_positive_risk_rule(rule: PriceRule, context: str) -> None:
    """Reject constant ``<= 0.0`` or non-finite literals on risk exit ``PriceRule`` specs."""
    const_val = _extract_constant_float(rule.expr)
    if const_val is not None and (not math.isfinite(const_val) or const_val <= 0.0):
        raise InvalidExprError(
            f"{context} literal {rule.kind.value}={const_val} must be finite and > 0.0."
        )


def _parse_side_price_rule(
    side: str,
    rule: PriceRule | None,
    pct: Expr[float] | float | int | None,
    offset: Expr[float] | float | int | None,
    at: Expr[float] | float | int | None,
    *,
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
        pct=pct, offset=offset, at=at, allow_at=allow_at, context=f"{context}({side})"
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
    context: str,
    allow_at: bool = True,
) -> tuple[PriceRule | None, PriceRule | None, PriceRule | None]:
    """Parse shared ``(pct/offset/at)`` or directional ``(long_*/short_*)`` price rules."""
    has_shared = pct is not None or offset is not None or at is not None
    has_dir = any(
        v is not None
        for v in (long, short, long_pct, short_pct, long_offset, short_offset, long_at, short_at)
    )
    if has_shared and has_dir:
        raise InvalidExprError(
            f"{context}() cannot mix shared pct=/offset=/at= with directional "
            "long=/short=/long_*/short_* arguments."
        )
    if has_dir:
        return (
            None,
            _parse_side_price_rule(
                "long", long, long_pct, long_offset, long_at, allow_at=allow_at, context=context
            ),
            _parse_side_price_rule(
                "short",
                short,
                short_pct,
                short_offset,
                short_at,
                allow_at=allow_at,
                context=context,
            ),
        )
    return (
        PriceRule.from_kwargs(pct=pct, offset=offset, at=at, allow_at=allow_at, context=context),
        None,
        None,
    )


class OrderKind(StrEnum):
    """Order execution policy type for Mode A entries and Mode B rebalancing."""

    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    POST_ONLY = "post_only"
    LIMIT_CHASE = "limit_chase"
    TWAP = "twap"


_MODE_A_ORDER_KINDS: Final[frozenset[OrderKind]] = frozenset(
    {OrderKind.MARKET, OrderKind.LIMIT, OrderKind.STOP}
)
_MODE_B_ORDER_KINDS: Final[frozenset[OrderKind]] = frozenset(
    {OrderKind.MARKET, OrderKind.POST_ONLY, OrderKind.LIMIT_CHASE, OrderKind.TWAP}
)


@dataclass(frozen=True, slots=True)
class OrderSpec:
    """Immutable order execution specification built via ``Order``."""

    kind: OrderKind
    price: PriceRule | None = None
    post_only: bool = False
    expire: DurationSpec | None = None
    offset_bps: float = 0.0
    chase_interval_secs: float = 2.0
    max_chases: int = 3
    fallback_to_market: bool = True
    fallback_after_secs: float | None = None
    twap_slices: int = 1
    twap_interval_secs: float = 15.0
    dynamic: bool = False

    def __post_init__(self) -> None:
        _require_type(self.kind, OrderKind)
        require_bool_flag(self.post_only, "post_only")
        require_bool_flag(self.fallback_to_market, "fallback_to_market")
        require_bool_flag(self.dynamic, "dynamic")
        if self.dynamic and (
            self.kind is not OrderKind.LIMIT
            or not isinstance(self.price, PriceRule)
            or self.price.kind is not PriceRuleKind.AT
        ):
            raise InvalidExprError("Dynamic entry prices require Order.limit(at=...).")
        if self.expire is not None:
            _require_type(self.expire, DurationSpec, "expire")
        offset_f = require_finite_number(self.offset_bps, "Order(offset_bps=...)")
        object.__setattr__(self, "offset_bps", float(offset_f))
        if self.kind is OrderKind.MARKET:
            if self.price is not None or self.post_only or self.expire is not None:
                raise InvalidExprError(
                    "Order.market() cannot specify price, post_only=True, or expire."
                )
        elif self.kind in (OrderKind.LIMIT, OrderKind.STOP):
            if not isinstance(self.price, PriceRule):
                raise InvalidExprError(f"Order.{self.kind.value}() requires a PriceRule.")
            if self.kind is OrderKind.STOP and self.post_only:
                raise InvalidExprError("Order.stop() cannot set post_only=True.")
        elif self.kind is OrderKind.POST_ONLY:
            if not self.post_only:
                object.__setattr__(self, "post_only", True)
            if self.fallback_after_secs is not None:
                fb = require_finite_number(
                    self.fallback_after_secs, "Order.post_only(fallback_after_secs=...)"
                )
                if fb <= 0.0:
                    raise InvalidExprError(
                        f"Order.post_only(fallback_after_secs=...) must be > 0, got {fb}."
                    )
                object.__setattr__(self, "fallback_after_secs", float(fb))
        elif self.kind is OrderKind.LIMIT_CHASE:
            iv = require_finite_number(
                self.chase_interval_secs, "Order.limit_chase(chase_interval_secs=...)"
            )
            if iv <= 0.0:
                raise InvalidExprError(
                    f"Order.limit_chase(chase_interval_secs=...) must be > 0, got {iv}."
                )
            object.__setattr__(self, "chase_interval_secs", float(iv))
            if (
                isinstance(self.max_chases, bool)
                or not isinstance(self.max_chases, int)
                or self.max_chases < 1
            ):
                raise InvalidExprError(
                    "Order.limit_chase(max_chases=...) must be a positive int, "
                    f"got {self.max_chases!r}."
                )
        else:
            if (
                isinstance(self.twap_slices, bool)
                or not isinstance(self.twap_slices, int)
                or self.twap_slices < 2
            ):
                raise InvalidExprError(
                    f"Order.twap(slices=...) must be an int >= 2, got {self.twap_slices!r}."
                )
            t_iv = require_finite_number(self.twap_interval_secs, "Order.twap(interval_secs=...)")
            if t_iv <= 0.0:
                raise InvalidExprError(f"Order.twap(interval_secs=...) must be > 0, got {t_iv}.")
            object.__setattr__(self, "twap_interval_secs", float(t_iv))


_DEFAULT_MARKET_ORDER: Final[OrderSpec] = OrderSpec(kind=OrderKind.MARKET)


class Order:
    """Namespace factory for immutable ``OrderSpec`` instances."""

    def __init__(self) -> None:
        raise TypeError(
            "Order is a static factory; use Order.market(), Order.limit(), Order.stop(), "
            "Order.post_only(), Order.limit_chase(), or Order.twap()."
        )

    @staticmethod
    def market() -> OrderSpec:
        """Create an immediate market order."""
        return _DEFAULT_MARKET_ORDER

    @staticmethod
    def limit(
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        post_only: bool = False,
        expire: str | DurationSpec | None = None,
        dynamic: bool = False,
    ) -> OrderSpec:
        """Create a limit entry; dynamic absolute prices reprice and resize unfilled orders."""
        rule = PriceRule.from_kwargs(pct=pct, offset=offset, at=at, context="Order.limit")
        return OrderSpec(
            kind=OrderKind.LIMIT,
            price=rule,
            post_only=post_only,
            expire=_parse_opt_duration(expire),
            dynamic=dynamic,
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
        rule = PriceRule.from_kwargs(pct=pct, offset=offset, at=at, context="Order.stop")
        return OrderSpec(kind=OrderKind.STOP, price=rule, expire=_parse_opt_duration(expire))

    @staticmethod
    def post_only(
        *,
        offset_bps: float = 0.0,
        fallback_after_secs: float | None = None,
    ) -> OrderSpec:
        """Create a Mode B passive post-only limit execution policy.

        Places passive ``LIMIT(post_only=True)`` orders at ``offset_bps`` away from the
        passive touch (best bid for buys, best ask for sells; falling back to mark price).
        If ``fallback_after_secs`` is set, any unfilled remainder crosses via market order
        after that timeout.
        """
        return OrderSpec(
            kind=OrderKind.POST_ONLY,
            post_only=True,
            offset_bps=offset_bps,
            fallback_after_secs=fallback_after_secs,
        )

    @staticmethod
    def limit_chase(
        *,
        offset_bps: float = 0.0,
        chase_interval_secs: float = 2.0,
        max_chases: int = 3,
        post_only: bool = True,
        fallback_to_market: bool = True,
    ) -> OrderSpec:
        """Create a Mode B iterative limit-chase execution policy.

        Submits a limit order (post-only by default), then every ``chase_interval_secs``
        cancels and reprices any unfilled remainder up to ``max_chases`` times before
        optionally crossing via market order when ``fallback_to_market=True``.
        """
        return OrderSpec(
            kind=OrderKind.LIMIT_CHASE,
            post_only=post_only,
            offset_bps=offset_bps,
            chase_interval_secs=chase_interval_secs,
            max_chases=max_chases,
            fallback_to_market=fallback_to_market,
        )

    @staticmethod
    def twap(
        *,
        slices: int = 4,
        interval_secs: float = 15.0,
        post_only: bool = False,
        offset_bps: float = 0.0,
    ) -> OrderSpec:
        """Create a Mode B time-weighted sliced (TWAP) execution policy.

        Splits each rebalance leg into ``slices`` equal child orders spaced by
        ``interval_secs`` (automatically clamping slices when the leg is near min qty).
        """
        return OrderSpec(
            kind=OrderKind.TWAP,
            post_only=post_only,
            offset_bps=offset_bps,
            twap_slices=slices,
            twap_interval_secs=interval_secs,
        )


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
    dynamic: bool = False
    resting: bool = False

    def __post_init__(self) -> None:
        _require_type(self.rule, PriceRule)
        _validate_positive_risk_rule(self.rule, "stop_loss")
        _require_type(self.sl_anchor, StopAnchor)
        _require_type(self.ref, StopRef)
        _require_type(self.cooldown, StopCooldown)
        require_bool_flag(self.dynamic, "stop_loss(dynamic=...)")
        require_bool_flag(self.resting, "stop_loss(resting=...)")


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
        _require_type(self.kind, SizeKind)
        if self.kind in (SizeKind.PCT_EQUITY, SizeKind.RISK_PCT, SizeKind.QTY):
            expr = require_float_expr(self.expr, f"SizeSpec ({self.kind.value})")
            const_val = _extract_constant_float(expr)
            if const_val is not None and (not math.isfinite(const_val) or const_val <= 0.0):
                raise InvalidExprError(
                    f"SizeSpec {self.kind.value} literal must be > 0.0, got {const_val}."
                )
        elif self.expr is not None:
            raise InvalidExprError("SizeSpec (equal_weight) cannot carry a scalar sizing expr.")

        if self.max_slots is not None:
            require_int_ge(self.max_slots, "max_slots", 1)

        gross = require_finite_number(self.max_gross, "max_gross")
        if gross <= 0.0:
            raise InvalidExprError(f"max_gross must be > 0.0, got {gross}.")
        object.__setattr__(self, "max_gross", float(gross))

        if self.rank_by is not None:
            require_float_expr(self.rank_by, "rank_by")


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
    *,
    is_rule: bool = True,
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
    for label, val in ((base, shared), (f"long_{base}", long_v), (f"short_{base}", short_v)):
        if val is None:
            continue
        if is_rule:
            _require_type(val, PriceRule, f"scale_out.{label}")
        else:
            require_float_expr(val, f"scale_out.{label}")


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
            "target", self.target, self.long_target, self.short_target, required=True
        )
        _check_scale_out_group(
            "be_trigger",
            self.be_trigger,
            self.long_be_trigger,
            self.short_be_trigger,
            is_rule=False,
        )
        object.__setattr__(
            self,
            "be_offset",
            float(require_finite_number(self.be_offset, "scale_out(be_offset=...)")),
        )
        _check_scale_out_group(
            "runner_target", self.runner_target, self.long_runner_target, self.short_runner_target
        )
        if self.runner_max_hold is not None:
            _require_type(self.runner_max_hold, DurationSpec, "scale_out.runner_max_hold")


# --- Strategy Rule Containers ---


class ReenterMode(StrEnum):
    """Post-close re-entry arming behavior for Mode A discrete trades."""

    ON_RESET = "on_reset"
    IMMEDIATE = "immediate"


class OppositePolicy(StrEnum):
    """Behavior when the opposite Mode A side signals while a position is open."""

    IGNORE = "ignore"
    REVERSE = "reverse"


class EntryConflictPolicy(StrEnum):
    """Behavior when both Mode A long and short enter signals fire on the same flat bar."""

    SKIP = "skip"
    OCO = "oco"


class DriftMode(StrEnum):
    """Portfolio rebalance drift metric for Mode B target weights."""

    PER_LEG = "per_leg"
    BASKET_MAX = "basket_max"
    BASKET_L1 = "basket_l1"


class StrategyMode(StrEnum):
    """Mutually exclusive strategy execution mode."""

    MODE_A = "mode_a"
    MODE_B = "mode_b"


class ScheduleOrigin(StrEnum):
    """Origin of ``Universe.every`` (implicit default vs explicit caller value)."""

    DEFAULT = "default"
    EXPLICIT = "explicit"


class _RankedUniverseKwargs(TypedDict, total=False, closed=True):
    where: Expr[bool] | bool | None
    every: str | None
    anchor: str | date | None
    buffer: int
    min_age: int | str | None
    min_size: int | None
    max_stale: FfillLimitInput
    on_drop: UniverseDropPolicy
    exclude: Sequence[str]


def _parse_min_age_spec(min_age: object) -> DurationSpec:
    """Parse ``Universe(min_age=...)`` (integer base bars, ``'<N>b'``, or wall duration)."""
    if isinstance(min_age, int) and not isinstance(min_age, bool):
        require_int_ge(min_age, "Universe(min_age=...)", 1)
        return DurationSpec(raw=f"{min_age}b", kind=DurationKind.BARS, bars=min_age)
    if isinstance(min_age, str):
        raw = min_age.strip()
        if not raw:
            raise InvalidExprError("Universe(min_age=...) cannot be an empty string.")
        try:
            return parse_duration(raw)
        except InvalidExprError as first_exc:
            if "b" not in raw:
                try:
                    ns = parse_wall_duration_ns(raw)
                    return DurationSpec(raw=raw, kind=DurationKind.WALL, nanoseconds=ns)
                except InvalidExprError:
                    pass
            raise InvalidExprError(f"Invalid Universe(min_age={min_age!r}): {first_exc}") from None
    raise InvalidExprError(
        f"Universe(min_age=...) must be an integer >= 1 or duration string, got {min_age!r}."
    )


def _normalize_anchor(anchor: object) -> str | None:
    """Validate and normalize ``Universe(anchor=...)`` into canonical ISO ``'YYYY-MM-DD'``."""
    if anchor is None:
        return None
    if isinstance(anchor, datetime):
        raise InvalidExprError(
            "Universe(anchor=...) must be an ISO 'YYYY-MM-DD' string or datetime.date "
            f"(not datetime), got {anchor!r}."
        )
    if isinstance(anchor, date):
        return anchor.isoformat()
    if isinstance(anchor, str):
        raw = anchor.strip()
        if _ISO_DATE_RE.fullmatch(raw) is not None:
            try:
                return date.fromisoformat(raw).isoformat()
            except ValueError as exc:
                raise InvalidExprError(f"Invalid Universe(anchor={anchor!r}): {exc}.") from exc
    raise InvalidExprError(
        f"Invalid Universe(anchor={anchor!r}); expected ISO 'YYYY-MM-DD' or datetime.date."
    )


def _normalize_exclude(exclude: object) -> tuple[str, ...]:
    """Validate and deduplicate ``Universe(exclude=...)`` into a ``tuple[str, ...]``."""
    if isinstance(exclude, str | bytes):
        raise InvalidExprError("Universe(exclude=...) must be a sequence of symbol strings.")
    if isinstance(exclude, set | frozenset):
        return tuple(sorted(validate_symbol(s) for s in exclude))
    if isinstance(exclude, Sequence):
        return tuple(dict.fromkeys(validate_symbol(s) for s in exclude))
    raise InvalidExprError(
        "Universe(exclude=...) must be a sequence of symbol strings, "
        f"got {type(exclude).__name__!r}."
    )


_UNIVERSE_COPY_FIELDS: Final[tuple[str, ...]] = (
    "where",
    "by",
    "top",
    "bottom",
    "every",
    "anchor",
    "buffer",
    "min_age",
    "min_size",
    "max_stale",
    "on_drop",
    "exclude",
    "_schedule_origin",
)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Universe:
    """Point-in-time Stage-1 tradable instrument universe specification."""

    where: Expr[bool] | None = None
    by: Expr[float] | None = None
    top: int | None = None
    bottom: int | None = None
    every: str | None = None
    anchor: str | None = None
    buffer: int = 0
    min_age: int | str | None = None
    min_size: int | None = None
    max_stale: FfillLimitInput = None
    on_drop: UniverseDropPolicy = "hold"
    exclude: tuple[str, ...] = ()
    _schedule_origin: ScheduleOrigin = field(
        default=ScheduleOrigin.DEFAULT, init=False, repr=False, compare=False
    )
    _min_age_spec: DurationSpec | None = field(default=None, init=False, repr=False, compare=False)

    def __init__(
        self,
        where: Expr[bool] | bool | None = None,
        by: Expr[float] | None = None,
        top: int | None = None,
        bottom: int | None = None,
        every: str | None = None,
        anchor: str | date | None = None,
        buffer: int = 0,
        min_age: int | str | None = None,
        min_size: int | None = None,
        max_stale: FfillLimitInput | _UNSET = _UNSET,
        on_drop: UniverseDropPolicy = "hold",
        exclude: Sequence[str] = (),
        *,
        _schedule_origin: ScheduleOrigin | None = None,
    ) -> None:
        where_expr = _coerce_bool_expr(where, "Universe(where=...)") if where is not None else None
        if top is not None:
            require_int_ge(top, "Universe(top=...)", 1)
        if bottom is not None:
            require_int_ge(bottom, "Universe(bottom=...)", 1)
        if top is not None and bottom is not None:
            raise InvalidExprError("Universe cannot specify both top= and bottom=.")

        ranked = top is not None or bottom is not None
        if ranked:
            if by is None:
                raise InvalidExprError("Universe with top= or bottom= requires by=Expr[float].")
            require_float_expr(by, "Universe(by=...)")
        elif by is not None:
            raise InvalidExprError("Universe(by=...) requires top= or bottom= to be set.")

        require_int_ge(buffer, "Universe(buffer=...)", 0)
        if buffer > 0 and not ranked:
            raise InvalidExprError("Universe(buffer=...) > 0 requires top= or bottom= to be set.")

        if every is None:
            resolved_every: str | None = "1d" if ranked else None
        else:
            if not isinstance(every, str):
                raise InvalidExprError(
                    "Universe(every=...) must be a timeframe string, 'base', or None, "
                    f"got {every!r}."
                )
            if every != "base":
                parse_timeframe_ns(every)
            resolved_every = every

        if _schedule_origin is not None:
            origin = _require_type(
                _schedule_origin, ScheduleOrigin, "Universe(_schedule_origin=...)"
            )
        else:
            origin = ScheduleOrigin.DEFAULT if every is None else ScheduleOrigin.EXPLICIT

        canon_anchor = _normalize_anchor(anchor)

        norm_min_age: int | str | None = min_age
        parsed_min_age: DurationSpec | None = None
        if norm_min_age is not None:
            if isinstance(norm_min_age, str):
                norm_min_age = norm_min_age.strip()
            parsed_min_age = _parse_min_age_spec(norm_min_age)

        if min_size is not None:
            require_int_ge(min_size, "Universe(min_size=...)", 1)

        if max_stale is _UNSET:
            resolved_max_stale: FfillLimitInput = "1d" if ranked else None
        else:
            resolved_max_stale = max_stale.strip() if isinstance(max_stale, str) else max_stale
            if resolved_max_stale is not None:
                resolve_ffill_limit(resolved_max_stale, "1m")

        if not isinstance(on_drop, str) or on_drop not in ("hold", "exit"):
            raise InvalidExprError(
                f"Universe(on_drop=...) must be 'hold' or 'exit', got {on_drop!r}."
            )

        dedup_exclude = _normalize_exclude(exclude)

        object.__setattr__(self, "where", where_expr)
        object.__setattr__(self, "by", by)
        object.__setattr__(self, "top", top)
        object.__setattr__(self, "bottom", bottom)
        object.__setattr__(self, "every", resolved_every)
        object.__setattr__(self, "anchor", canon_anchor)
        object.__setattr__(self, "buffer", buffer)
        object.__setattr__(self, "min_age", norm_min_age)
        object.__setattr__(self, "min_size", min_size)
        object.__setattr__(self, "max_stale", resolved_max_stale)
        object.__setattr__(self, "on_drop", on_drop)
        object.__setattr__(self, "exclude", dedup_exclude)
        object.__setattr__(self, "_schedule_origin", origin)
        object.__setattr__(self, "_min_age_spec", parsed_min_age)

    @classmethod
    def _from_ranked_k(
        cls, k: int, *, is_top: bool, by: Expr[float], kwargs: dict[str, Any]
    ) -> Universe:
        require_int_ge(k, f"Universe.{'top' if is_top else 'bottom'}_k(k)", 1)
        return cls(by=by, top=k, **kwargs) if is_top else cls(by=by, bottom=k, **kwargs)

    @classmethod
    def top_k(
        cls,
        k: int,
        /,
        *,
        by: Expr[float],
        **kwargs: Unpack[_RankedUniverseKwargs],
    ) -> Universe:
        """Construct a top-K ranked point-in-time ``Universe``."""
        return cls._from_ranked_k(k, is_top=True, by=by, kwargs=dict(kwargs))

    @classmethod
    def bottom_k(
        cls,
        k: int,
        /,
        *,
        by: Expr[float],
        **kwargs: Unpack[_RankedUniverseKwargs],
    ) -> Universe:
        """Construct a bottom-K ranked point-in-time ``Universe``."""
        return cls._from_ranked_k(k, is_top=False, by=by, kwargs=dict(kwargs))

    def _copy(self, **overrides: Any) -> Universe:
        return Universe(**{k: overrides.get(k, getattr(self, k)) for k in _UNIVERSE_COPY_FIELDS})

    def with_exclude(self, exclude: Sequence[str]) -> Universe:
        """Return a copy of this ``Universe`` with updated ``exclude``, keeping schedule origin."""
        dedup = _normalize_exclude(exclude)
        return self if dedup == self.exclude else self._copy(exclude=dedup)

    @property
    def schedule_origin(self) -> ScheduleOrigin:
        """Whether ``every`` was implicitly defaulted or explicitly provided."""
        return self._schedule_origin

    @property
    def is_ranked(self) -> bool:
        """Return ``True`` when cross-sectional top-K or bottom-K selection is enabled."""
        return self.top is not None or self.bottom is not None

    @property
    def needs_select_exec(self) -> bool:
        """Return ``True`` when Stage-1 ``UniverseSelectExpr`` execution is required."""
        return (
            self.is_ranked
            or self.every is not None
            or self.min_age is not None
            or self.min_size is not None
            or self.max_stale is not None
        )

    @property
    def min_age_spec(self) -> DurationSpec | None:
        """Return pre-parsed ``DurationSpec`` for ``min_age`` (or ``None`` when unset)."""
        return self._min_age_spec

    def resolve_anchor_ns(self, every_ns: int) -> int:
        """Resolve bucket anchor epoch timestamp in UTC nanoseconds for ``every_ns``."""
        require_int_ge(every_ns, "every_ns", 1)
        if self.anchor is not None:
            return (date.fromisoformat(self.anchor).toordinal() - _EPOCH_ORDINAL) * _DAY_NS
        return _MONDAY_1970_01_05_NS if (every_ns % _WEEK_NS == 0) else 0

    def resolve_for_timeframe(self, base_timeframe: str | None) -> Universe:
        """Validate ``every`` against ``base_timeframe``, lifting implicit ``'1d'`` if coarser."""
        if base_timeframe is None or self.every is None or self.every == "base":
            return self
        base_ns = parse_timeframe_ns(base_timeframe)
        every_ns = parse_timeframe_ns(self.every)
        if every_ns >= base_ns:
            return self
        if self._schedule_origin is ScheduleOrigin.EXPLICIT:
            raise InvalidExprError(
                f"Universe rebalance schedule every={self.every!r} cannot be finer than "
                f"execution timeframe {base_timeframe!r}."
            )
        return self._copy(every=base_timeframe, _schedule_origin=ScheduleOrigin.DEFAULT)

    def resolve_every_ns(self, base_timeframe: str) -> int | None:
        """Resolve effective reconstitution interval in nanoseconds for ``base_timeframe``."""
        resolved = self.resolve_for_timeframe(base_timeframe)
        if resolved.every is None:
            return None
        if resolved.every == "base":
            return parse_timeframe_ns(base_timeframe)
        return parse_timeframe_ns(resolved.every)

    def cse_key(self) -> tuple[Any, ...]:
        """Return a hashable, ``Expr``-safe structural key covering all canonicalized fields."""
        every_key: tuple[Any, ...] | None
        if self.every is None:
            every_key = None
        elif self.every == "base":
            every_key = ("base",)
        else:
            every_key = ("ns", parse_timeframe_ns(self.every))

        age_spec = self._min_age_spec
        age_key = (
            (age_spec.kind.value, age_spec.bars, age_spec.nanoseconds)
            if age_spec is not None
            else None
        )

        stale_key: tuple[Any, ...] | None
        if self.max_stale is None:
            stale_key = None
        elif isinstance(self.max_stale, int):
            stale_key = ("bars", self.max_stale)
        else:
            stale_key = ("ns", parse_wall_duration_ns(self.max_stale))

        return (
            ExprKey(self.where) if self.where is not None else None,
            ExprKey(self.by) if self.by is not None else None,
            self.top,
            self.bottom,
            every_key,
            self.anchor,
            self.buffer,
            age_key,
            self.min_size,
            stale_key,
            self.on_drop,
            tuple(sorted(self.exclude)),
        )

    def __hash__(self) -> int:
        return hash(self.cse_key())

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Universe):
            return False
        return self.cse_key() == other.cse_key()


UniverseSpec = Universe


@dataclass(frozen=True, slots=True)
class SideRule:
    """Mode A directional entry/exit specification (``.long(...)`` or ``.short(...)``)."""

    enter: Expr[bool]
    exit: Expr[bool]
    order: OrderSpec = _DEFAULT_MARKET_ORDER
    reenter: ReenterMode = ReenterMode.ON_RESET
    on_opposite: OppositePolicy = OppositePolicy.IGNORE

    def __post_init__(self) -> None:
        require_bool_expr(self.enter, "SideRule.enter")
        require_bool_expr(self.exit, "SideRule.exit")
        _require_type(self.order, OrderSpec, "SideRule.order")
        if self.order.kind not in _MODE_A_ORDER_KINDS:
            raise InvalidExprError(
                f"Mode A entry order cannot use Order.{self.order.kind.value}(); "
                "use Order.market(), Order.limit(), or Order.stop()."
            )
        _require_type(self.reenter, ReenterMode)
        _require_type(self.on_opposite, OppositePolicy)


type RebalanceTimeoutLiteral = Literal["proceed", "abort_increases"]
_REBALANCE_TIMEOUT_POLICIES: Final[frozenset[str]] = frozenset({"proceed", "abort_increases"})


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
    order: OrderSpec = _DEFAULT_MARKET_ORDER
    on_timeout: RebalanceTimeoutLiteral = "proceed"

    def __post_init__(self) -> None:
        active_sources = (
            int(self.expr is not None) + int(self.legs is not None) + int(self.model is not None)
        )
        if active_sources != 1:
            raise InvalidExprError("WeightsSpec requires exactly one of expr, legs, or model.")
        if self.expr is not None:
            require_float_expr(self.expr, "WeightsSpec.expr")
        if self.legs is not None:
            if len(self.legs) == 0:
                raise InvalidExprError("Mode B dict weights cannot be empty.")
            seen: set[str] = set()
            for sym, leg_expr in self.legs:
                validate_symbol(sym)
                if sym in seen:
                    raise InvalidExprError(f"Duplicate symbol {sym!r} in Mode B dict weights.")
                seen.add(sym)
                require_float_expr(leg_expr, f"Mode B weight for {sym!r}")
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
        for attr in ("drift", "rel_drift"):
            num = require_finite_number(getattr(self, attr), f"weights({attr}=...)")
            if num < 0.0:
                raise InvalidExprError(f"weights({attr}=...) must be >= 0.0, got {num}.")
            object.__setattr__(self, attr, float(num))
        require_bool_flag(self.always_close_zero, "weights(always_close_zero=...)")
        _require_type(self.drift_mode, DriftMode)
        _require_type(self.order, OrderSpec, "weights(order=...)")
        if self.order.kind not in _MODE_B_ORDER_KINDS:
            raise InvalidExprError(
                f"Mode B weights(order=...) does not support Order.{self.order.kind.value}(); "
                "use Order.market(), Order.post_only(), Order.limit_chase(), or Order.twap()."
            )
        if (
            not isinstance(self.on_timeout, str)
            or self.on_timeout not in _REBALANCE_TIMEOUT_POLICIES
        ):
            raise InvalidExprError(
                "weights(on_timeout=...) must be 'proceed' or 'abort_increases', "
                f"got {self.on_timeout!r}."
            )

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
    "EntryConflictLiteral",
    "EntryConflictPolicy",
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
    "ScheduleOrigin",
    "SessionFlattenSpec",
    "SideRule",
    "SizeKind",
    "SizeSpec",
    "StalePositionPolicy",
    "StopAnchor",
    "StopAnchorLiteral",
    "StopCooldown",
    "StopCooldownLiteral",
    "StopLossSpec",
    "StopRef",
    "StopRefLiteral",
    "StrategyMode",
    "Universe",
    "UniverseDropPolicy",
    "UniverseSpec",
    "WeightsSpec",
    "parse_duration",
]
