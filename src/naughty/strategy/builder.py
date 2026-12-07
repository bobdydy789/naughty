"""Immutable Polars-style declarative ``Strategy`` builder and static CSE validator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, cast, overload

from naughty.expr import (
    CompilationError,
    Expr,
    ExprDType,
    HoldExpr,
    InvalidExprError,
    as_expr,
    parse_timeframe_ns,
    validate_symbol,
)
from naughty.expr.validation import require_finite_number
from naughty.portfolio import (
    PortfolioModel,
    model_exclude_symbols,
    model_required_streams,
    model_warmup_bars,
)
from naughty.strategy.plan import StrategyPlan, _SlotBuilder, resolve_instrument_map
from naughty.strategy.specs import (
    _DEFAULT_MARKET_ORDER,
    DriftMode,
    DriftModeLiteral,
    DurationSpec,
    InstrumentsInput,
    MissingBarPolicy,
    OppositeLiteral,
    OppositePolicy,
    OrderKind,
    OrderSpec,
    PriceRule,
    PriceRuleKind,
    ReenterLiteral,
    ReenterMode,
    ResolutionModeLiteral,
    ScaleOutSpec,
    SessionFlattenSpec,
    SideRule,
    SizeKind,
    SizeSpec,
    StopAnchor,
    StopAnchorLiteral,
    StopCooldown,
    StopCooldownLiteral,
    StopLossSpec,
    StopRef,
    StopRefLiteral,
    StrategyMode,
    UniverseSpec,
    WeightsSpec,
    _coerce_bool_expr,
    _coerce_float_expr,
    _parse_directional_price_rules,
    _parse_enum,
    _parse_opt_duration,
    _validate_positive_risk_rule,
    _validate_strategy_name,
)
from naughty.streams import AdapterProtocol, ResolutionLiteral

if TYPE_CHECKING:
    from nautilus_trader.model import InstrumentId

    from naughty.compiler import NaughtyStrategy

_UNBOUNDED_QTY_GROSS_CAP: Final[float] = 1e9


@dataclass(frozen=True, slots=True)
class _InternedRoots:
    universe_where_slot: int | None
    long_enter_slot: int | None
    long_exit_slot: int | None
    long_order_price_slot: int | None
    short_enter_slot: int | None
    short_exit_slot: int | None
    short_order_price_slot: int | None
    size_slot: int | None
    rank_by_slot: int | None
    weights_slot: int | None
    leg_weight_slots: dict[str, int]
    stop_loss_slot: int | None
    stop_loss_long_slot: int | None
    stop_loss_short_slot: int | None
    take_profit_slot: int | None
    take_profit_long_slot: int | None
    take_profit_short_slot: int | None
    trailing_stop_slot: int | None
    scale_out_target_slot: int | None
    scale_out_long_target_slot: int | None
    scale_out_short_target_slot: int | None
    scale_out_be_trigger_slot: int | None
    scale_out_long_be_trigger_slot: int | None
    scale_out_short_be_trigger_slot: int | None
    scale_out_runner_target_slot: int | None
    scale_out_long_runner_target_slot: int | None
    scale_out_short_runner_target_slot: int | None
    watch_slots: dict[str, int]


@dataclass(frozen=True, slots=True)
class Strategy:
    """Immutable Polars-style declarative trading strategy specification."""

    name: str = "unnamed"
    universe_spec: UniverseSpec = field(default_factory=UniverseSpec)
    long_rule: SideRule | None = None
    short_rule: SideRule | None = None
    size_spec: SizeSpec | None = None
    weights_spec: WeightsSpec | None = None
    stop_loss_spec: StopLossSpec | None = None
    long_stop_loss_spec: StopLossSpec | None = None
    short_stop_loss_spec: StopLossSpec | None = None
    take_profit_rule: PriceRule | None = None
    long_take_profit_rule: PriceRule | None = None
    short_take_profit_rule: PriceRule | None = None
    take_profit_dynamic: bool = False
    trailing_stop_rule: PriceRule | None = None
    max_hold_spec: DurationSpec | None = None
    long_max_hold_spec: DurationSpec | None = None
    short_max_hold_spec: DurationSpec | None = None
    session_flatten_spec: SessionFlattenSpec | None = None
    scale_out_spec: ScaleOutSpec | None = None
    adapters: tuple[AdapterProtocol, ...] = ()
    resolution_mode: ResolutionModeLiteral = "auto"
    watched: tuple[tuple[str, Expr[Any]], ...] = ()

    def __post_init__(self) -> None:
        _validate_strategy_name(self.name)
        if not isinstance(self.universe_spec, UniverseSpec):
            raise InvalidExprError(
                f"Strategy.universe_spec must be UniverseSpec, got {self.universe_spec!r}."
            )
        for attr, val, cls in (
            ("long_rule", self.long_rule, SideRule),
            ("short_rule", self.short_rule, SideRule),
            ("size_spec", self.size_spec, SizeSpec),
            ("weights_spec", self.weights_spec, WeightsSpec),
            ("stop_loss_spec", self.stop_loss_spec, StopLossSpec),
            ("long_stop_loss_spec", self.long_stop_loss_spec, StopLossSpec),
            ("short_stop_loss_spec", self.short_stop_loss_spec, StopLossSpec),
            ("take_profit_rule", self.take_profit_rule, PriceRule),
            ("long_take_profit_rule", self.long_take_profit_rule, PriceRule),
            ("short_take_profit_rule", self.short_take_profit_rule, PriceRule),
            ("trailing_stop_rule", self.trailing_stop_rule, PriceRule),
            ("max_hold_spec", self.max_hold_spec, DurationSpec),
            ("long_max_hold_spec", self.long_max_hold_spec, DurationSpec),
            ("short_max_hold_spec", self.short_max_hold_spec, DurationSpec),
            ("session_flatten_spec", self.session_flatten_spec, SessionFlattenSpec),
            ("scale_out_spec", self.scale_out_spec, ScaleOutSpec),
        ):
            if val is not None and not isinstance(val, cls):
                raise InvalidExprError(
                    f"Strategy.{attr} must be {cls.__name__} or None, got {val!r}."
                )
        if not isinstance(self.take_profit_dynamic, bool):
            raise InvalidExprError(
                f"Strategy.take_profit_dynamic must be a bool, got {self.take_profit_dynamic!r}."
            )
        for tp_rule in (
            self.take_profit_rule,
            self.long_take_profit_rule,
            self.short_take_profit_rule,
        ):
            if tp_rule is not None:
                _validate_positive_risk_rule(tp_rule, "take_profit")
        if self.trailing_stop_rule is not None:
            if self.trailing_stop_rule.kind is PriceRuleKind.AT:
                raise InvalidExprError("trailing_stop only supports pct= or offset=, not at=.")
            _validate_positive_risk_rule(self.trailing_stop_rule, "trailing_stop")
        if self.resolution_mode not in ("auto", "bar", "tick"):
            raise InvalidExprError(
                f"resolution_mode must be 'auto', 'bar', or 'tick', got {self.resolution_mode!r}."
            )
        if self.stop_loss_spec is not None and (
            self.long_stop_loss_spec is not None or self.short_stop_loss_spec is not None
        ):
            raise InvalidExprError(
                "Strategy cannot combine shared stop_loss_spec with directional "
                "long_stop_loss_spec/short_stop_loss_spec."
            )
        if self.take_profit_rule is not None and (
            self.long_take_profit_rule is not None or self.short_take_profit_rule is not None
        ):
            raise InvalidExprError(
                "Strategy cannot combine shared take_profit_rule with directional "
                "long_take_profit_rule/short_take_profit_rule."
            )
        if self.max_hold_spec is not None and (
            self.long_max_hold_spec is not None or self.short_max_hold_spec is not None
        ):
            raise InvalidExprError(
                "Strategy cannot combine shared max_hold_spec with directional "
                "long_max_hold_spec/short_max_hold_spec."
            )

    def named(self, name: str) -> Strategy:
        """Return a new ``Strategy`` with updated ``name``."""
        return replace(self, name=_validate_strategy_name(name))

    def use(self, *adapters: AdapterProtocol | Any) -> Strategy:
        """Attach data/execution adapters (e.g. ``Hyperliquid``, ``OxArchive``, ``TradFi``)."""
        if not adapters:
            raise InvalidExprError("use() requires at least one adapter instance.")
        merged: list[AdapterProtocol] = list(self.adapters)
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
        exit_expr: Expr[bool] | bool,
        order: OrderSpec,
        reenter: ReenterLiteral | ReenterMode,
        on_opposite: OppositeLiteral | OppositePolicy,
    ) -> SideRule:
        return SideRule(
            enter=_coerce_bool_expr(enter, f"{side}(enter=...)"),
            exit=_coerce_bool_expr(exit_expr, f"{side}(exit=...)"),
            order=order,
            reenter=_parse_enum(reenter, ReenterMode, "reenter"),
            on_opposite=_parse_enum(on_opposite, OppositePolicy, "on_opposite"),
        )

    def long(
        self,
        *,
        enter: Expr[bool] | bool,
        exit: Expr[bool] | bool = False,  # noqa: A002 - public DSL keyword argument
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
                exit_expr=exit,
                order=order,
                reenter=reenter,
                on_opposite=on_opposite,
            ),
        )

    def short(
        self,
        *,
        enter: Expr[bool] | bool,
        exit: Expr[bool] | bool = False,  # noqa: A002 - public DSL keyword argument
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
                exit_expr=exit,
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
            float(require_finite_number(max_leverage, "size(max_leverage=...)"))
            if max_leverage is not None
            else (
                float(require_finite_number(max_gross, "size(max_gross=...)"))
                if max_gross is not None
                else (_UNBOUNDED_QTY_GROSS_CAP if qty is not None else 1.0)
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
        long: PriceRule | None = None,
        short: PriceRule | None = None,
        long_pct: Expr[float] | float | int | None = None,
        short_pct: Expr[float] | float | int | None = None,
        long_offset: Expr[float] | float | int | None = None,
        short_offset: Expr[float] | float | int | None = None,
        long_at: Expr[float] | float | int | None = None,
        short_at: Expr[float] | float | int | None = None,
        sl_anchor: StopAnchorLiteral | StopAnchor = "fill_price",
        ref: StopRefLiteral | StopRef = "rebalance_px",
        cooldown: StopCooldownLiteral | StopCooldown = "next_rebalance",
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A (shared or directional) or Mode B stop-loss."""
        shared_rule, long_rule, short_rule = _parse_directional_price_rules(
            pct=pct,
            offset=offset,
            at=at,
            long=long,
            short=short,
            long_pct=long_pct,
            short_pct=short_pct,
            long_offset=long_offset,
            short_offset=short_offset,
            long_at=long_at,
            short_at=short_at,
            allow_at=True,
            context="stop_loss",
        )
        anchor_enum = _parse_enum(sl_anchor, StopAnchor, "sl_anchor")
        ref_enum = _parse_enum(ref, StopRef, "ref")
        cooldown_enum = _parse_enum(cooldown, StopCooldown, "cooldown")

        def _make_sl(rule: PriceRule | None) -> StopLossSpec | None:
            if rule is None:
                return None
            return StopLossSpec(
                rule=rule,
                sl_anchor=anchor_enum,
                ref=ref_enum,
                cooldown=cooldown_enum,
            )

        return replace(
            self,
            stop_loss_spec=_make_sl(shared_rule),
            long_stop_loss_spec=_make_sl(long_rule),
            short_stop_loss_spec=_make_sl(short_rule),
        )

    def take_profit(
        self,
        *,
        pct: Expr[float] | float | int | None = None,
        offset: Expr[float] | float | int | None = None,
        at: Expr[float] | float | int | None = None,
        long: PriceRule | None = None,
        short: PriceRule | None = None,
        long_pct: Expr[float] | float | int | None = None,
        short_pct: Expr[float] | float | int | None = None,
        long_offset: Expr[float] | float | int | None = None,
        short_offset: Expr[float] | float | int | None = None,
        long_at: Expr[float] | float | int | None = None,
        short_at: Expr[float] | float | int | None = None,
        dynamic: bool = False,
    ) -> Strategy:
        """Return a new ``Strategy`` with a Mode A (shared or directional) take-profit target."""
        if not isinstance(dynamic, bool):
            raise InvalidExprError(f"take_profit(dynamic=...) must be a bool, got {dynamic!r}.")
        shared_rule, long_rule, short_rule = _parse_directional_price_rules(
            pct=pct,
            offset=offset,
            at=at,
            long=long,
            short=short,
            long_pct=long_pct,
            short_pct=short_pct,
            long_offset=long_offset,
            short_offset=short_offset,
            long_at=long_at,
            short_at=short_at,
            allow_at=True,
            context="take_profit",
        )
        return replace(
            self,
            take_profit_rule=shared_rule,
            long_take_profit_rule=long_rule,
            short_take_profit_rule=short_rule,
            take_profit_dynamic=dynamic,
        )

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

    def max_hold(
        self,
        duration: str | DurationSpec | None = None,
        *,
        long: str | DurationSpec | None = None,
        short: str | DurationSpec | None = None,
    ) -> Strategy:
        """Return a new ``Strategy`` capping Mode A open position duration (shared or per side)."""
        has_shared = duration is not None
        has_dir = long is not None or short is not None
        if has_shared and has_dir:
            raise InvalidExprError(
                "max_hold() cannot combine positional duration with directional long= or short=."
            )
        if not has_shared and not has_dir:
            raise InvalidExprError(
                "max_hold() requires either duration or at least one of long= or short=."
            )
        if has_dir:
            return replace(
                self,
                max_hold_spec=None,
                long_max_hold_spec=_parse_opt_duration(long),
                short_max_hold_spec=_parse_opt_duration(short),
            )
        return replace(
            self,
            max_hold_spec=_parse_opt_duration(duration),
            long_max_hold_spec=None,
            short_max_hold_spec=None,
        )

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

        has_kw_price = pct is not None or offset is not None or at is not None
        has_dir_target = long_target is not None or short_target is not None
        if has_dir_target:
            if target is not None or has_kw_price:
                raise InvalidExprError(
                    "scale_out() cannot combine long_target=/short_target= with "
                    "target=, pct=, offset=, or at=."
                )
            target_rule: PriceRule | None = None
        elif target is not None:
            if has_kw_price:
                raise InvalidExprError(
                    "scale_out() cannot combine target= with pct=, offset=, or at=."
                )
            target_rule = _opt_rule(target, "target")
        else:
            target_rule = PriceRule.from_kwargs(
                pct=pct, offset=offset, at=at, allow_at=True, context="scale_out"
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

        model_obj = self.weights_spec.model if self.weights_spec is not None else None
        excluded_set = frozenset(self.universe_spec.exclude)
        if model_obj is not None:
            excluded_set = excluded_set | model_exclude_symbols(model_obj)
        warnings: list[str] = []

        mode = self._validate_mode_and_specs(
            timeframe=timeframe, excluded_set=excluded_set, warnings=warnings
        )

        builder = _SlotBuilder(base_tf=timeframe)
        roots = self._intern_all_slots(builder)

        ref_symbols = builder.referenced_symbols
        required_streams = builder.required_streams
        if model_obj is not None:
            required_streams = required_streams | model_required_streams(model_obj)
        adapter_names = tuple(a.name for a in self.adapters)
        min_resolution = self._resolve_min_resolution()

        adapter_tradable_syms, adapter_ref_syms = self._validate_adapter_capabilities(
            ref_symbols=ref_symbols,
            required_streams=required_streams,
            min_resolution=min_resolution,
            adapter_names=adapter_names,
            excluded_set=excluded_set,
            warnings=warnings,
        )

        inst_map, tradable_symbols, reference_only_symbols = self._resolve_symbols_and_instruments(
            instruments=instruments,
            symbol=symbol,
            ref_symbols=ref_symbols,
            excluded_set=excluded_set,
            ref_only_set=ref_only_set,
            adapter_tradable_syms=adapter_tradable_syms,
            adapter_ref_syms=adapter_ref_syms,
        )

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
            uses_portfolio_model=model_obj is not None,
            universe_where_slot=roots.universe_where_slot,
            long_enter_slot=roots.long_enter_slot,
            long_exit_slot=roots.long_exit_slot,
            long_order_price_slot=roots.long_order_price_slot,
            short_enter_slot=roots.short_enter_slot,
            short_exit_slot=roots.short_exit_slot,
            short_order_price_slot=roots.short_order_price_slot,
            size_slot=roots.size_slot,
            rank_by_slot=roots.rank_by_slot,
            weights_slot=roots.weights_slot,
            leg_weight_slots=roots.leg_weight_slots,
            stop_loss_slot=roots.stop_loss_slot,
            stop_loss_long_slot=roots.stop_loss_long_slot,
            stop_loss_short_slot=roots.stop_loss_short_slot,
            take_profit_slot=roots.take_profit_slot,
            take_profit_long_slot=roots.take_profit_long_slot,
            take_profit_short_slot=roots.take_profit_short_slot,
            trailing_stop_slot=roots.trailing_stop_slot,
            scale_out_target_slot=roots.scale_out_target_slot,
            scale_out_long_target_slot=roots.scale_out_long_target_slot,
            scale_out_short_target_slot=roots.scale_out_short_target_slot,
            scale_out_be_trigger_slot=roots.scale_out_be_trigger_slot,
            scale_out_long_be_trigger_slot=roots.scale_out_long_be_trigger_slot,
            scale_out_short_be_trigger_slot=roots.scale_out_short_be_trigger_slot,
            scale_out_runner_target_slot=roots.scale_out_runner_target_slot,
            scale_out_long_runner_target_slot=roots.scale_out_long_runner_target_slot,
            scale_out_short_runner_target_slot=roots.scale_out_short_runner_target_slot,
            watch_slots=roots.watch_slots,
        )

    def _validate_mode_and_specs(
        self,
        *,
        timeframe: str | None,
        excluded_set: frozenset[str],
        warnings: list[str],
    ) -> StrategyMode:
        if self.universe_spec.where is not None and self.universe_spec.where.has_cs_node():
            raise InvalidExprError(
                "universe(where=...) cannot contain cross-sectional (.cs) operators."
            )

        has_mode_a = self.long_rule is not None or self.short_rule is not None
        weights_spec = self.weights_spec
        has_mode_b = weights_spec is not None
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
        if has_mode_a:
            self._validate_mode_a(warnings)
            return StrategyMode.MODE_A
        if weights_spec is None:
            raise InvalidExprError(f"Mode B strategy {self.name!r} requires .weights(...).")
        self._validate_mode_b(weights_spec, timeframe=timeframe, excluded_set=excluded_set)
        return StrategyMode.MODE_B

    def _intern_all_slots(self, builder: _SlotBuilder) -> _InternedRoots:
        def _intern_side(side: SideRule | None) -> tuple[int | None, int | None, int | None]:
            if side is None:
                return None, None, None
            return (
                builder.intern_root(side.enter),
                builder.intern_root(side.exit),
                builder.intern_rule(side.order.price),
            )

        # Preserve strict topological interning order: universe_where MUST precede
        # cross-sectional weights/signals so compiled tapes evaluate the universe mask first.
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
        stop_loss_long_slot = builder.intern_rule(
            self.long_stop_loss_spec.rule if self.long_stop_loss_spec is not None else None
        )
        stop_loss_short_slot = builder.intern_rule(
            self.short_stop_loss_spec.rule if self.short_stop_loss_spec is not None else None
        )
        take_profit_slot = builder.intern_rule(self.take_profit_rule)
        take_profit_long_slot = builder.intern_rule(self.long_take_profit_rule)
        take_profit_short_slot = builder.intern_rule(self.short_take_profit_rule)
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

        return _InternedRoots(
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
            stop_loss_long_slot=stop_loss_long_slot,
            stop_loss_short_slot=stop_loss_short_slot,
            take_profit_slot=take_profit_slot,
            take_profit_long_slot=take_profit_long_slot,
            take_profit_short_slot=take_profit_short_slot,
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

    def _resolve_min_resolution(self) -> ResolutionLiteral:
        if self.resolution_mode != "auto":
            return self.resolution_mode
        has_post_only_limit = any(
            r is not None and r.order.kind is OrderKind.LIMIT and r.order.post_only
            for r in (self.long_rule, self.short_rule)
        )
        return "tick" if has_post_only_limit else "bar"

    def _validate_adapter_capabilities(
        self,
        *,
        ref_symbols: frozenset[str],
        required_streams: frozenset[str],
        min_resolution: ResolutionLiteral,
        adapter_names: tuple[str, ...],
        excluded_set: frozenset[str],
        warnings: list[str],
    ) -> tuple[list[str], set[str]]:
        adapter_ref_syms: set[str] = set()
        adapter_tradable_syms: list[str] = []
        seen_tradable: set[str] = set()
        if not self.adapters:
            if required_streams:
                warnings.append(
                    f"Strategy {self.name!r} references auxiliary stream(s) "
                    f"{sorted(required_streams)} without attached .use(...) adapters; "
                    "ensure these columns are present in data= or attach an adapter "
                    "(e.g. OxArchive() or Hyperliquid())."
                )
            return adapter_tradable_syms, adapter_ref_syms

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

        return adapter_tradable_syms, adapter_ref_syms

    def _resolve_symbols_and_instruments(
        self,
        *,
        instruments: InstrumentsInput | None,
        symbol: str | None,
        ref_symbols: frozenset[str],
        excluded_set: frozenset[str],
        ref_only_set: frozenset[str],
        adapter_tradable_syms: list[str],
        adapter_ref_syms: set[str],
    ) -> tuple[dict[str, InstrumentId] | None, tuple[str, ...] | None, tuple[str, ...]]:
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
        elif symbol is not None:
            tradable_symbols = (symbol,)
            reference_only_symbols = tuple(sorted(sym for sym in ref_symbols if sym != symbol))
        elif adapter_tradable_syms or adapter_ref_syms or ref_only_set:
            if adapter_tradable_syms:
                tradable_symbols = tuple(adapter_tradable_syms)
            ref_set = adapter_ref_syms | (ref_symbols & ref_only_set)
            if tradable_symbols is not None:
                ref_set |= ref_symbols - frozenset(tradable_symbols)
            reference_only_symbols = tuple(sorted(ref_set))

        return inst_map, tradable_symbols, reference_only_symbols

    def _validate_mode_a(self, warnings: list[str]) -> None:
        if self.size_spec is None:
            raise InvalidExprError(
                f"Mode A strategy {self.name!r} requires an explicit .size(...) policy."
            )
        all_sl_specs = (self.stop_loss_spec, self.long_stop_loss_spec, self.short_stop_loss_spec)
        long_sl = self.stop_loss_spec or self.long_stop_loss_spec
        short_sl = self.stop_loss_spec or self.short_stop_loss_spec
        if self.size_spec.kind is SizeKind.RISK_PCT:
            if not any(sl is not None for sl in all_sl_specs):
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} uses .size(risk_pct=...) without "
                    ".stop_loss(...)."
                )
            if self.long_rule is not None and long_sl is None:
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} uses .size(risk_pct=...) with .long(...) "
                    "but has no long or shared .stop_loss(...)."
                )
            if self.short_rule is not None and short_sl is None:
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} uses .size(risk_pct=...) with .short(...) "
                    "but has no short or shared .stop_loss(...)."
                )
        for sl_spec in all_sl_specs:
            if sl_spec is not None and (
                sl_spec.ref is not StopRef.REBALANCE_PX
                or sl_spec.cooldown is not StopCooldown.NEXT_REBALANCE
            ):
                raise InvalidExprError(
                    "stop_loss(ref=..., cooldown=...) options are only valid in Mode B (.weights)."
                )
        for side_label, side_rule, side_sl in (
            ("long", self.long_rule, long_sl),
            ("short", self.short_rule, short_sl),
        ):
            if (
                side_rule is not None
                and side_sl is not None
                and side_sl.sl_anchor is StopAnchor.LIMIT_PRICE
                and side_rule.order.kind is OrderKind.MARKET
            ):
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
        weights_spec: WeightsSpec,
        *,
        timeframe: str | None,
        excluded_set: frozenset[str],
    ) -> None:
        for spec_val, msg in (
            (
                self.size_spec,
                ".size(...) is only valid for Mode A (.long/.short), not Mode B (.weights).",
            ),
            (
                self.take_profit_rule or self.long_take_profit_rule or self.short_take_profit_rule,
                ".take_profit(...) is not supported in Mode B (.weights).",
            ),
            (self.trailing_stop_rule, ".trailing_stop(...) is not supported in Mode B (.weights)."),
            (
                self.max_hold_spec or self.long_max_hold_spec or self.short_max_hold_spec,
                ".max_hold(...) is not supported in Mode B (.weights).",
            ),
            (self.scale_out_spec, ".scale_out(...) is only supported in Mode A (.long/.short)."),
            (
                self.long_stop_loss_spec or self.short_stop_loss_spec,
                "Directional .stop_loss(long_*/short_*) is only supported in Mode A "
                "(.long/.short), not Mode B (.weights).",
            ),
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
            and weights_spec.every is not None
            and parse_timeframe_ns(weights_spec.every) < parse_timeframe_ns(timeframe)
        ):
            raise InvalidExprError(
                f"Mode B rebalance schedule every={weights_spec.every!r} cannot be finer "
                f"than execution timeframe {timeframe!r}."
            )

        if weights_spec.legs is not None:
            for sym, leg_expr in weights_spec.legs:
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
        from naughty.compiler import (  # noqa: PLC0415 - breaks strategy <-> compiler cycle
            compile_strategy,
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
            _plan=_plan,
        )


__all__ = [
    "Strategy",
]
