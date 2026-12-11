"""Immutable Polars-style declarative ``Strategy`` builder and static CSE validator."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, overload
lazy from collections.abc import Sequence
lazy from datetime import date

lazy from nautilus_trader.model import InstrumentId

from naughty.expr import (
    CompilationError,
    Expr,
    FfillLimitInput,
    HoldExpr,
    InvalidExprError,
    as_expr,
    parse_timeframe_ns,
    require_float_expr,
    validate_symbol,
)
from naughty.expr.validation import require_bool_flag, require_finite_number
from naughty.strategy.specs import (
    _DEFAULT_MARKET_ORDER,
    _UNSET,
    DriftMode,
    DriftModeLiteral,
    DurationSpec,
    EntryConflictLiteral,
    EntryConflictPolicy,
    InstrumentsInput,
    MissingBarPolicy,
    OppositeLiteral,
    OppositePolicy,
    OrderKind,
    OrderSpec,
    PriceRule,
    PriceRuleKind,
    RebalanceTimeoutLiteral,
    ReenterLiteral,
    ReenterMode,
    ResolutionModeLiteral,
    ScaleOutSpec,
    SessionFlattenSpec,
    SideRule,
    SizeKind,
    SizeSpec,
    StalePositionPolicy,
    StopAnchor,
    StopAnchorLiteral,
    StopCooldown,
    StopCooldownLiteral,
    StopLossSpec,
    StopRef,
    StopRefLiteral,
    StrategyMode,
    Universe,
    UniverseDropPolicy,
    UniverseSpec,
    WeightsSpec,
    _coerce_bool_expr,
    _coerce_float_expr,
    _parse_directional_price_rules,
    _parse_enum,
    _parse_opt_duration,
    _require_type,
    _resolve_directional_pair,
    _validate_positive_risk_rule,
    _validate_strategy_name,
)
lazy from naughty.compiler import NaughtyStrategy, RiskLimits, compile_strategy
lazy from naughty.portfolio import (
    PortfolioModel,
    model_exclude_symbols,
    model_required_streams,
    model_warmup_bars,
)
lazy from naughty.strategy.plan import (
    StrategyPlan,
    UniverseSelectExpr,
    _collect_by_timeframes,
    _SlotBuilder,
    resolve_instrument_map,
)
lazy from naughty.streams import AdapterProtocol, ResolutionLiteral

_UNBOUNDED_QTY_GROSS_CAP: Final[float] = 1e9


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
    entry_conflict_policy: EntryConflictPolicy = EntryConflictPolicy.SKIP
    adapters: tuple[AdapterProtocol, ...] = ()
    resolution_mode: ResolutionModeLiteral = "auto"
    watched: tuple[tuple[str, Expr[Any]], ...] = ()
    long_limit_levels: tuple[Expr[float], ...] = ()

    def __post_init__(self) -> None:
        _validate_strategy_name(self.name)
        _require_type(self.universe_spec, UniverseSpec, "Strategy.universe_spec")
        _require_type(
            self.entry_conflict_policy, EntryConflictPolicy, "Strategy.entry_conflict_policy"
        )
        require_bool_flag(self.take_profit_dynamic, "Strategy.take_profit_dynamic")
        for attr, cls in (
            ("long_rule", SideRule),
            ("short_rule", SideRule),
            ("size_spec", SizeSpec),
            ("weights_spec", WeightsSpec),
            ("stop_loss_spec", StopLossSpec),
            ("long_stop_loss_spec", StopLossSpec),
            ("short_stop_loss_spec", StopLossSpec),
            ("take_profit_rule", PriceRule),
            ("long_take_profit_rule", PriceRule),
            ("short_take_profit_rule", PriceRule),
            ("trailing_stop_rule", PriceRule),
            ("max_hold_spec", DurationSpec),
            ("long_max_hold_spec", DurationSpec),
            ("short_max_hold_spec", DurationSpec),
            ("session_flatten_spec", SessionFlattenSpec),
            ("scale_out_spec", ScaleOutSpec),
        ):
            if (val := getattr(self, attr)) is not None:
                _require_type(val, cls, f"Strategy.{attr}")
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
        for base_attr in ("stop_loss_spec", "take_profit_rule", "max_hold_spec"):
            if getattr(self, base_attr) is not None and (
                getattr(self, f"long_{base_attr}") is not None
                or getattr(self, f"short_{base_attr}") is not None
            ):
                raise InvalidExprError(
                    f"Strategy cannot combine shared {base_attr} with directional "
                    f"long_{base_attr}/short_{base_attr}."
                )

    def named(self, name: str) -> Strategy:
        """Return a new ``Strategy`` with updated ``name``."""
        return replace(self, name=name)

    def long_limit_ladder(self, *levels: Expr[float] | float) -> Strategy:
        """Use independent, per-level working buys with one shared limit exit in backtests.

        The long condition arms the ladder. Configure sizing per level and an absolute,
        dynamic take-profit for the entire filled position.
        """
        if not 2 <= len(levels) <= 5:
            raise InvalidExprError("A long limit ladder requires two to five price levels.")
        return replace(
            self, long_limit_levels=tuple(_coerce_float_expr(x, "ladder price") for x in levels)
        )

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
        return replace(self, resolution_mode=mode)

    @overload
    def universe(self, spec: Universe, /) -> Strategy: ...

    @overload
    def universe(
        self,
        /,
        *,
        where: Expr[bool] | bool | None = None,
        by: Expr[float] | None = None,
        top: int | None = None,
        bottom: int | None = None,
        every: str | None = None,
        anchor: str | date | None = None,
        buffer: int = 0,
        min_age: int | str | None = None,
        min_size: int | None = None,
        max_stale: FfillLimitInput = None,
        on_drop: UniverseDropPolicy = "hold",
        exclude: Sequence[str] = (),
    ) -> Strategy: ...

    def universe(
        self,
        spec: Universe | _UNSET = _UNSET,
        /,
        *,
        where: Expr[bool] | bool | _UNSET | None = _UNSET,
        by: Expr[float] | _UNSET | None = _UNSET,
        top: int | _UNSET | None = _UNSET,
        bottom: int | _UNSET | None = _UNSET,
        every: str | _UNSET | None = _UNSET,
        anchor: str | date | _UNSET | None = _UNSET,
        buffer: int | _UNSET = _UNSET,
        min_age: int | str | _UNSET | None = _UNSET,
        min_size: int | _UNSET | None = _UNSET,
        max_stale: FfillLimitInput | _UNSET = _UNSET,
        on_drop: UniverseDropPolicy | _UNSET = _UNSET,
        exclude: Sequence[str] | _UNSET = _UNSET,
    ) -> Strategy:
        """Return a new ``Strategy`` configuring the Stage-1 point-in-time tradable universe."""
        kw: dict[str, Any] = {
            k: v
            for k, v in (
                ("where", where),
                ("by", by),
                ("top", top),
                ("bottom", bottom),
                ("every", every),
                ("anchor", anchor),
                ("buffer", buffer),
                ("min_age", min_age),
                ("min_size", min_size),
                ("max_stale", max_stale),
                ("on_drop", on_drop),
                ("exclude", exclude),
            )
            if v is not _UNSET
        }
        if spec is not _UNSET:
            _require_type(spec, Universe, "universe(spec)")
            if kw:
                raise InvalidExprError(
                    "universe() cannot combine a positional Universe instance with "
                    "keyword arguments."
                )
            return replace(self, universe_spec=spec)
        return replace(self, universe_spec=Universe(**kw))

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

    def entry_conflict(
        self,
        policy: EntryConflictLiteral | EntryConflictPolicy,
    ) -> Strategy:
        """Configure behavior when both Mode A long and short enter signals fire on a flat bar."""
        return replace(
            self,
            entry_conflict_policy=_parse_enum(policy, EntryConflictPolicy, "entry_conflict"),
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
        require_bool_flag(equal_weight, "equal_weight")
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
        order: OrderSpec | None = None,
        on_timeout: RebalanceTimeoutLiteral = "proceed",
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
        order: OrderSpec | None = None,
        on_timeout: RebalanceTimeoutLiteral = "proceed",
    ) -> Strategy: ...

    def weights(
        self,
        target: object = None,
        *,
        model: PortfolioModel | None = None,
        every: str | None = None,
        drift: float = 0.0,
        rel_drift: float = 0.0,
        always_close_zero: bool = True,
        drift_mode: DriftModeLiteral | DriftMode | None = None,
        order: OrderSpec | None = None,
        on_timeout: RebalanceTimeoutLiteral = "proceed",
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

        if target is not None:
            if isinstance(target, Mapping):
                w_legs = tuple(
                    (
                        valid_sym := validate_symbol(sym),
                        _coerce_float_expr(raw_expr, f"weights[{valid_sym!r}]"),
                    )
                    for sym, raw_expr in target.items()
                )
                default_mode = DriftMode.BASKET_MAX
            elif isinstance(target, Expr):
                w_expr = require_float_expr(target, "weights()")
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
            order=_DEFAULT_MARKET_ORDER if order is None else order,
            on_timeout=on_timeout,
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
        dynamic: bool = False,
        resting: bool = False,
    ) -> Strategy:
        """Return a new ``Strategy`` with Mode A (shared or directional) or Mode B stop-loss.

        ``dynamic=True`` (Mode A, ``sl_anchor="fill_price"``) re-evaluates the stop expression
        on each bar while open and moves the resting stop to it; a non-finite value at entry
        enters unprotected, and a non-finite value later keeps the last resting stop.

        ``resting=True`` (Mode B) maintains venue-side reduce-only ``StopMarketOrder``s for
        each open leg rather than relying solely on bar-close emergency stop checks.
        """
        require_bool_flag(dynamic, "stop_loss(dynamic=...)")
        require_bool_flag(resting, "stop_loss(resting=...)")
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
            context="stop_loss",
        )
        anchor_enum = _parse_enum(sl_anchor, StopAnchor, "sl_anchor")
        ref_enum = _parse_enum(ref, StopRef, "ref")
        cooldown_enum = _parse_enum(cooldown, StopCooldown, "cooldown")

        def _make_sl(rule: PriceRule | None) -> StopLossSpec | None:
            return (
                None
                if rule is None
                else StopLossSpec(
                    rule=rule,
                    sl_anchor=anchor_enum,
                    ref=ref_enum,
                    cooldown=cooldown_enum,
                    dynamic=dynamic,
                    resting=resting,
                )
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
        require_bool_flag(dynamic, "take_profit(dynamic=...)")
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
        has_dir = long is not None or short is not None
        if duration is not None and has_dir:
            raise InvalidExprError(
                "max_hold() cannot combine positional duration with directional long= or short=."
            )
        if duration is None and not has_dir:
            raise InvalidExprError(
                "max_hold() requires either duration or at least one of long= or short=."
            )
        return replace(
            self,
            max_hold_spec=_parse_opt_duration(duration),
            long_max_hold_spec=_parse_opt_duration(long),
            short_max_hold_spec=_parse_opt_duration(short),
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
        resolved_uni = self.universe_spec.resolve_for_timeframe(timeframe)

        builder = _SlotBuilder(base_tf=timeframe)

        # Preserve strict topological interning order: Stage-1 universe MUST precede
        # Stage-2 cross-sectional weights/signals so tapes evaluate the universe mask first.
        if resolved_uni.needs_select_exec:
            uni_select_expr = UniverseSelectExpr(
                spec=resolved_uni,
                where=resolved_uni.where,
                by=resolved_uni.by,
                by_timeframes=_collect_by_timeframes(resolved_uni.by),
            )
            universe_where_slot: int | None = builder.intern_root(uni_select_expr)
        else:
            universe_where_slot = builder.intern_opt(resolved_uni.where)

        stage2 = builder.for_mask(universe_where_slot)

        def _intern_side(side: SideRule | None) -> tuple[int | None, int | None, int | None]:
            if side is None:
                return None, None, None
            return (
                stage2.root(side.enter),
                stage2.root(side.exit),
                stage2.rule(side.order.price),
            )

        long_enter_slot, long_exit_slot, long_order_price_slot = _intern_side(self.long_rule)
        long_limit_slots = tuple(builder.intern_root(level) for level in self.long_limit_levels)
        short_enter_slot, short_exit_slot, short_order_price_slot = _intern_side(self.short_rule)
        size_slot = stage2.opt(self.size_spec.expr) if self.size_spec else None
        rank_by_slot = stage2.opt(self.size_spec.rank_by) if self.size_spec else None

        weights_slot: int | None = None
        leg_weight_slots: dict[str, int] = {}
        if self.weights_spec is not None:
            if self.weights_spec.expr is not None:
                weights_slot = stage2.root(self.weights_spec.expr)
            elif self.weights_spec.legs is not None:
                for sym, leg_expr in self.weights_spec.legs:
                    builder.add_explicit_symbol(sym)
                    leg_weight_slots[sym] = stage2.root(leg_expr)

        stop_loss_slot, stop_loss_long_slot, stop_loss_short_slot = (
            stage2.rule(s.rule if s is not None else None)
            for s in (self.stop_loss_spec, self.long_stop_loss_spec, self.short_stop_loss_spec)
        )
        take_profit_slot, take_profit_long_slot, take_profit_short_slot = (
            stage2.rule(r)
            for r in (
                self.take_profit_rule,
                self.long_take_profit_rule,
                self.short_take_profit_rule,
            )
        )
        trailing_stop_slot = stage2.rule(self.trailing_stop_rule)
        so = self.scale_out_spec

        def _intern_so(
            attr: str, *, is_rule: bool = True
        ) -> tuple[int | None, int | None, int | None]:
            if so is None:
                return None, None, None
            fn = stage2.rule if is_rule else stage2.opt
            return (
                fn(getattr(so, attr)),
                fn(getattr(so, f"long_{attr}")),
                fn(getattr(so, f"short_{attr}")),
            )

        scale_out_target_slot, scale_out_long_target_slot, scale_out_short_target_slot = _intern_so(
            "target"
        )
        (
            scale_out_be_trigger_slot,
            scale_out_long_be_trigger_slot,
            scale_out_short_be_trigger_slot,
        ) = _intern_so("be_trigger", is_rule=False)
        (
            scale_out_runner_target_slot,
            scale_out_long_runner_target_slot,
            scale_out_short_runner_target_slot,
        ) = _intern_so("runner_target")
        watch_slots = {
            watch_name: stage2.root(watch_expr) for watch_name, watch_expr in self.watched
        }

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
            and (
                resolved_uni.is_ranked
                or builder.has_any_cs
                or (tradable_symbols is not None and len(tradable_symbols) > 1)
            )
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
            warmup_by_tf=frozendict(warmup_by_tf),
            referenced_symbols=ref_symbols,
            warnings=tuple(warnings),
            instrument_map=frozendict(inst_map) if inst_map is not None else None,
            tradable_symbols=tradable_symbols,
            reference_only_symbols=reference_only_symbols,
            required_streams=required_streams,
            min_resolution=min_resolution,
            adapter_names=adapter_names,
            uses_portfolio_model=model_obj is not None,
            entry_conflict_policy=self.entry_conflict_policy,
            universe_spec=resolved_uni,
            universe_where_slot=universe_where_slot,
            long_enter_slot=long_enter_slot,
            long_exit_slot=long_exit_slot,
            long_order_price_slot=long_order_price_slot,
            long_limit_slots=long_limit_slots,
            short_enter_slot=short_enter_slot,
            short_exit_slot=short_exit_slot,
            short_order_price_slot=short_order_price_slot,
            size_slot=size_slot,
            rank_by_slot=rank_by_slot,
            weights_slot=weights_slot,
            leg_weight_slots=frozendict(leg_weight_slots),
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
            watch_slots=frozendict(watch_slots),
        )

    def _validate_mode_and_specs(
        self,
        *,
        timeframe: str | None,
        excluded_set: frozenset[str],
        warnings: list[str],
    ) -> StrategyMode:
        has_mode_a = self.long_rule is not None or self.short_rule is not None
        if self.long_limit_levels and not has_mode_a:
            raise InvalidExprError("A long limit ladder requires .long(...).")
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
        assert weights_spec is not None
        self._validate_mode_b(weights_spec, timeframe=timeframe, excluded_set=excluded_set)
        return StrategyMode.MODE_B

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
        if not self.adapters:
            if required_streams:
                warnings.append(
                    f"Strategy {self.name!r} references auxiliary stream(s) "
                    f"{sorted(required_streams)} without attached .use(...) adapters; "
                    "ensure these columns are present in data= or attach an adapter "
                    "(e.g. OxArchive() or Hyperliquid())."
                )
            return [], set()

        caps = [a.capabilities() for a in self.adapters]
        provided_streams = {*cap.provides_streams for cap in caps}
        tradable_caps = [cap for cap in caps if cap.tradeable]
        effective_tick_res = {*cap.resolutions for cap in (tradable_caps or caps)}
        adapter_tradable_syms = list(
            dict.fromkeys(
                s
                for cap in tradable_caps
                if cap.symbols is not None
                for s in sorted(cap.symbols)
                if s not in excluded_set
            )
        )
        seen_tradable = set(adapter_tradable_syms)

        missing_streams = sorted(required_streams - provided_streams)
        if missing_streams:
            raise CompilationError(
                f"Strategy {self.name!r} requires auxiliary stream(s) {missing_streams}, "
                f"which none of the attached adapters {list(adapter_names)} provide "
                f"(available streams: {sorted(provided_streams)}). "
                "Attach an adapter that supplies these streams (e.g. OxArchive() or "
                "Hyperliquid()) or pass pre-enriched DataFrames."
            )

        if min_resolution == "tick" and "tick" not in effective_tick_res:
            raise CompilationError(
                f"Strategy {self.name!r} requires min_resolution='tick', but attached "
                f"adapters {list(adapter_names)} only support resolutions "
                f"{sorted(effective_tick_res)}. Attach a tick-capable adapter (e.g. "
                "OxArchive() or Hyperliquid())."
            )

        adapter_ref_syms = {
            sym
            for sym in ref_symbols
            if sym not in seen_tradable
            and any(
                (not cap.tradeable) and a.can_provide_symbol(sym)
                for a, cap in zip(self.adapters, caps, strict=True)
            )
        }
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
        if self.long_limit_levels and (
            self.long_rule is None
            or self.short_rule is not None
            or self.long_rule.order.kind is not OrderKind.MARKET
            or self.take_profit_rule is None
            or self.take_profit_rule.kind is not PriceRuleKind.AT
            or not self.take_profit_dynamic
            or self.size_spec.kind is not SizeKind.PCT_EQUITY
            or any(all_sl_specs)
            or self.trailing_stop_rule is not None
            or self.scale_out_spec is not None
            or any((self.max_hold_spec, self.long_max_hold_spec, self.short_max_hold_spec))
            or self.session_flatten_spec is not None
            or self.entry_conflict_policy is not EntryConflictPolicy.SKIP
            or self.size_spec.rank_by is not None
            or self.size_spec.max_slots is not None
            or self.universe_spec.where is not None
            or not self.long_rule.exit.structural_eq(_coerce_bool_expr(False, "exit"))
        ):
            raise InvalidExprError(
                "A long limit ladder needs a long signal, per-level equity sizing, "
                "and a shared dynamic absolute take-profit without other order rules."
            )
        if self.entry_conflict_policy is EntryConflictPolicy.OCO:
            if self.long_rule is None or self.short_rule is None:
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} with .entry_conflict('oco') requires both "
                    ".long(...) and .short(...) rules."
                )
            if OrderKind.MARKET in (self.long_rule.order.kind, self.short_rule.order.kind):
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} with .entry_conflict('oco') requires "
                    "non-market orders (Order.stop() or Order.limit()) on both .long() and "
                    ".short()."
                )
            if any(
                sl_spec is not None and sl_spec.sl_anchor is StopAnchor.LIMIT_PRICE
                for sl_spec in all_sl_specs
            ):
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} cannot combine .entry_conflict('oco') with "
                    "stop_loss(sl_anchor='limit_price'); use sl_anchor='fill_price'."
                )
        long_sl, short_sl = _resolve_directional_pair(
            self.stop_loss_spec, self.long_stop_loss_spec, self.short_stop_loss_spec
        )
        sides = (("long", self.long_rule, long_sl), ("short", self.short_rule, short_sl))
        for side_label, side_rule, side_sl in sides:
            if (
                side_rule is not None
                and side_rule.order.dynamic
                and side_sl is not None
                and side_sl.sl_anchor is StopAnchor.LIMIT_PRICE
            ):
                raise InvalidExprError(
                    f"Dynamic {side_label} limit entries require a fill-price stop anchor."
                )
        if self.size_spec.kind is SizeKind.RISK_PCT:
            if not any(all_sl_specs):
                raise InvalidExprError(
                    f"Mode A strategy {self.name!r} uses .size(risk_pct=...) without "
                    ".stop_loss(...)."
                )
            for side_label, side_rule, side_sl in sides:
                if side_rule is not None and side_sl is None:
                    raise InvalidExprError(
                        f"Mode A strategy {self.name!r} uses .size(risk_pct=...) with "
                        f".{side_label}(...) but has no {side_label} or shared .stop_loss(...)."
                    )
        for sl_spec in all_sl_specs:
            if sl_spec is not None and (
                sl_spec.ref is not StopRef.REBALANCE_PX
                or sl_spec.cooldown is not StopCooldown.NEXT_REBALANCE
            ):
                raise InvalidExprError(
                    "stop_loss(ref=..., cooldown=...) options are only valid in Mode B (.weights)."
                )
            if sl_spec is not None and sl_spec.dynamic:
                if sl_spec.sl_anchor is not StopAnchor.FILL_PRICE:
                    raise InvalidExprError(
                        "stop_loss(dynamic=True) requires sl_anchor='fill_price'."
                    )
                if self.scale_out_spec is not None:
                    raise InvalidExprError(
                        "stop_loss(dynamic=True) cannot be combined with .scale_out(...); both "
                        "move the resting stop."
                    )
        for side_label, side_rule, side_sl in sides:
            if side_rule is None:
                continue
            if (
                side_sl is not None
                and side_sl.sl_anchor is StopAnchor.LIMIT_PRICE
                and side_rule.order.kind is OrderKind.MARKET
            ):
                raise InvalidExprError(
                    f"sl_anchor='limit_price' cannot be used when {side_label} side "
                    "uses Order.market(); use Order.limit()/Order.stop() or "
                    "sl_anchor='fill_price'."
                )
            if isinstance(side_rule.enter, HoldExpr) and side_rule.reenter is ReenterMode.ON_RESET:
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
                self.entry_conflict_policy
                if self.entry_conflict_policy is not EntryConflictPolicy.SKIP
                else None,
                f".entry_conflict({self.entry_conflict_policy.value!r}) is only valid for Mode A "
                "(.long/.short), not Mode B (.weights).",
            ),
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
            if self.stop_loss_spec.dynamic:
                raise InvalidExprError(
                    "stop_loss(dynamic=True) is only valid for Mode A (.long/.short)."
                )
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
        ffill_limit: FfillLimitInput = None,
        stale_position: StalePositionPolicy = "flatten",
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        strategy_id: str | None = None,
        reference_only: Sequence[str] = (),
        risk_limits: RiskLimits | None = None,
        flatten_on_stop: bool = False,
        allocated_capital: float | None = None,
        isolate_positions: bool = False,
        _plan: StrategyPlan | None = None,
    ) -> NaughtyStrategy:
        """Compile this ``Strategy`` into a native ``NaughtyStrategy``."""
        return compile_strategy(
            self,
            instruments=instruments,
            timeframe=timeframe,
            missing_bar=missing_bar,
            ffill_limit=ffill_limit,
            stale_position=stale_position,
            sync_grace_ms=sync_grace_ms,
            rebalance_timeout_ms=rebalance_timeout_ms,
            strategy_id=strategy_id,
            reference_only=reference_only,
            risk_limits=risk_limits,
            flatten_on_stop=flatten_on_stop,
            allocated_capital=allocated_capital,
            isolate_positions=isolate_positions,
            _plan=_plan,
        )


__all__ = [
    "Strategy",
]
