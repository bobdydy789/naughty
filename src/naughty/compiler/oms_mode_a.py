"""Mode A discrete-trade OMS execution, dynamic targets, scale-out, and fill protection."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import TYPE_CHECKING, Any, Protocol

from nautilus_trader.core import UUID4
from nautilus_trader.model import (
    ClientOrderId,
    ContingencyType,
    InstrumentId,
    LimitOrder,
    OrderAccepted,
    OrderFilled,
    OrderSide,
    OrderType,
    Price,
    Quantity,
    StopMarketOrder,
    StrategyId,
    TimeInForce,
    TraderId,
    TrailingOffsetType,
    TriggerType,
)

from naughty.compiler._primitives import (
    _QTY_EPS,
    _compute_sl_price,
    _compute_tp_price,
    _eval_entry_order_price,
    _InstMeta,
    _meets_min_limits,
    _quantize_qty_down,
    _resolve_target_price_unrestricted,
    _unit_notional,
)
from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleActionKind,
    LifecycleContext,
    LifecycleFSM,
    LifecycleState,
    LifecycleStepDecision,
    UnfilledTerminationOutcome,
)
from naughty.strategy import (
    DurationKind,
    OrderKind,
    OrderSpec,
    PriceRule,
    PriceRuleKind,
    ScaleOutSpec,
    SizeKind,
    StopAnchor,
    StopLossSpec,
    Strategy,
    StrategyPlan,
)
from naughty.strategy.specs import EntryConflictPolicy, _pick_directional

if TYPE_CHECKING:
    from naughty.compiler.precompute import PrecomputedTapeState
    from naughty.compiler.tape import CompiledTape
    from naughty.compiler.valuation import _PortfolioValuation


class _StrategyOmsHost(Protocol):
    @property
    def trader_id(self) -> TraderId | None: ...
    @property
    def strategy_id(self) -> StrategyId: ...
    @property
    def clock(self) -> Any: ...
    @property
    def cache(self) -> Any: ...
    @property
    def portfolio(self) -> Any: ...
    @property
    def order_factory(self) -> Any: ...

    def submit_order(self, order: Any) -> None: ...
    def submit_order_list(self, order_list: Any) -> None: ...
    def cancel_order(self, client_order_id: ClientOrderId) -> None: ...
    def modify_order(
        self,
        client_order_id: ClientOrderId,
        quantity: Quantity | None = ...,
        price: Price | None = ...,
        trigger_price: Price | None = ...,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class _PreparedEntryLeg:
    side: OrderSide
    order_spec: OrderSpec
    entry_ref_px: float
    entry_px_obj: Price | None
    qty_obj: Quantity
    tif: TimeInForce
    deadline_ns: int | None
    frozen: FrozenRiskSpec
    sl_f: float
    tp_f: float


@dataclass(frozen=True, slots=True)
class _SideRiskBindings:
    sl_spec: StopLossSpec | None
    sl_slot: int | None
    tp_rule: PriceRule | None
    tp_slot: int | None
    so_t1_rule: PriceRule | None
    so_t1_slot: int | None
    so_be_slot: int | None
    so_runner_rule: PriceRule | None
    so_runner_slot: int | None


def _build_side_risk(spec: Strategy, plan: StrategyPlan, *, is_long: bool) -> _SideRiskBindings:
    so = spec.scale_out_spec
    return _SideRiskBindings(
        sl_spec=_pick_directional(
            spec.stop_loss_spec, spec.long_stop_loss_spec, spec.short_stop_loss_spec, is_long
        ),
        sl_slot=_pick_directional(
            plan.stop_loss_slot, plan.stop_loss_long_slot, plan.stop_loss_short_slot, is_long
        ),
        tp_rule=_pick_directional(
            spec.take_profit_rule, spec.long_take_profit_rule, spec.short_take_profit_rule, is_long
        ),
        tp_slot=_pick_directional(
            plan.take_profit_slot, plan.take_profit_long_slot, plan.take_profit_short_slot, is_long
        ),
        so_t1_rule=(
            _pick_directional(so.target, so.long_target, so.short_target, is_long) if so else None
        ),
        so_t1_slot=_pick_directional(
            plan.scale_out_target_slot,
            plan.scale_out_long_target_slot,
            plan.scale_out_short_target_slot,
            is_long,
        ),
        so_be_slot=_pick_directional(
            plan.scale_out_be_trigger_slot,
            plan.scale_out_long_be_trigger_slot,
            plan.scale_out_short_be_trigger_slot,
            is_long,
        ),
        so_runner_rule=(
            _pick_directional(
                so.runner_target, so.long_runner_target, so.short_runner_target, is_long
            )
            if so
            else None
        ),
        so_runner_slot=_pick_directional(
            plan.scale_out_runner_target_slot,
            plan.scale_out_long_runner_target_slot,
            plan.scale_out_short_runner_target_slot,
            is_long,
        ),
    )


class _ModeAExecutor:
    """Executes Mode A entries, exits, dynamic targets, scale-out, and fill protection."""

    __slots__ = (
        "_canceling_oco_siblings",
        "_diagnostics",
        "_has_dynamic_tp_or_scaleout",
        "_host",
        "_inst_id_to_tradable_idx",
        "_lifecycles",
        "_long_risk",
        "_order_to_tradable_idx",
        "_plan",
        "_scale_out_spec",
        "_short_risk",
        "_spec",
        "_tape",
        "_tp_dynamic",
        "_tradable_inst_id_strs",
        "_tradable_inst_ids",
        "_tradable_symbols",
        "_valuation",
    )

    def __init__(
        self,
        *,
        host: _StrategyOmsHost,
        spec: Strategy,
        plan: StrategyPlan,
        tape: CompiledTape,
        valuation: _PortfolioValuation,
        lifecycles: tuple[LifecycleFSM, ...],
        tradable_symbols: tuple[str, ...],
        tradable_inst_ids: tuple[InstrumentId, ...],
        tradable_inst_id_strs: tuple[str, ...],
        inst_id_to_tradable_idx: dict[InstrumentId, int],
        order_to_tradable_idx: dict[ClientOrderId, int],
        diagnostics: dict[str, int],
    ) -> None:
        self._host = host
        self._spec = spec
        self._plan = plan
        self._tape = tape
        self._valuation = valuation
        self._lifecycles = lifecycles
        self._tradable_symbols = tradable_symbols
        self._tradable_inst_ids = tradable_inst_ids
        self._tradable_inst_id_strs = tradable_inst_id_strs
        self._inst_id_to_tradable_idx = inst_id_to_tradable_idx
        self._order_to_tradable_idx = order_to_tradable_idx
        self._canceling_oco_siblings: dict[ClientOrderId, int] = {}
        self._diagnostics = diagnostics
        self._long_risk = _build_side_risk(spec, plan, is_long=True)
        self._short_risk = _build_side_risk(spec, plan, is_long=False)
        self._tp_dynamic: bool = spec.take_profit_dynamic
        self._scale_out_spec: ScaleOutSpec | None = spec.scale_out_spec
        has_any_tp = self._long_risk.tp_rule is not None or self._short_risk.tp_rule is not None
        self._has_dynamic_tp_or_scaleout = bool(
            (self._tp_dynamic and has_any_tp) or self._scale_out_spec is not None
        )

    def reset(self) -> None:
        """Reset transient runtime tracking state between strategy runs."""
        self._canceling_oco_siblings.clear()

    # --- Low-level Order Helpers ---

    def _read_bool(self, precomp: PrecomputedTapeState, slot_id: int | None, sym_idx: int) -> bool:
        if slot_id is None:
            return False
        if precomp.active and precomp.row >= 0:
            return precomp.blists[slot_id][sym_idx][precomp.row]
        return bool(self._tape.bbuf[slot_id, sym_idx])

    def _read_float(
        self, precomp: PrecomputedTapeState, slot_id: int | None, sym_idx: int
    ) -> float:
        if slot_id is None:
            return _NAN
        if precomp.active and precomp.row >= 0:
            return precomp.flists[slot_id][sym_idx][precomp.row]
        return float(self._tape.fbuf[slot_id, sym_idx])

    def _build_reduce_only_market(
        self,
        meta: _InstMeta,
        iid: InstrumentId,
        signed_pos: float,
        qty_abs: float | None = None,
    ) -> Any | None:
        raw = abs(signed_pos) if qty_abs is None else qty_abs
        _, qty_obj = _quantize_qty_down(meta, raw)
        if qty_obj is None:
            return None
        return self._host.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.SELL if signed_pos > 0.0 else OrderSide.BUY,
            quantity=qty_obj,
            reduce_only=True,
        )

    def _make_contingent_order(
        self,
        *,
        is_limit: bool,
        iid: InstrumentId,
        cid: ClientOrderId,
        side: OrderSide,
        quantity: Quantity,
        price: Price,
        tif: TimeInForce,
        reduce_only: bool,
        now_ns: int,
        contingency_type: ContingencyType | None,
        order_list_id: Any,
        post_only: bool = False,
        expire_time: int | None = None,
        linked_order_ids: list[ClientOrderId] | None = None,
        parent_order_id: ClientOrderId | None = None,
    ) -> LimitOrder | StopMarketOrder:
        assert self._host.trader_id is not None
        common: dict[str, Any] = {
            "trader_id": self._host.trader_id,
            "strategy_id": self._host.strategy_id,
            "instrument_id": iid,
            "client_order_id": cid,
            "order_side": side,
            "quantity": quantity,
            "time_in_force": tif,
            "reduce_only": reduce_only,
            "quote_quantity": False,
            "init_id": UUID4(),
            "ts_init": now_ns,
            "expire_time": expire_time,
            "contingency_type": contingency_type,
            "order_list_id": order_list_id,
            "linked_order_ids": linked_order_ids,
            "parent_order_id": parent_order_id,
        }
        if is_limit:
            return LimitOrder(**common, price=price, post_only=post_only)
        return StopMarketOrder(**common, trigger_price=price, trigger_type=TriggerType.DEFAULT)

    def _submit_protection_order(
        self, idx: int, ctx: LifecycleContext, attr: str, order: Any, qty_f: float
    ) -> None:
        cid = order.client_order_id
        setattr(ctx, attr, cid)
        ctx.protected_qty = qty_f
        self._order_to_tradable_idx[cid] = idx
        self._host.submit_order(order)

    def safe_cancel_order(self, cid: ClientOrderId | None) -> None:
        if cid is None:
            return
        cache = self._host.cache
        if cache.is_order_open(cid) and not cache.is_order_pending_cancel_local(cid):
            self._host.cancel_order(cid)

    def safe_modify_order(
        self,
        cid: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        price: Price | None = None,
        trigger_price: Price | None = None,
    ) -> bool:
        """Issue ``modify_order`` only when at least one requested field actually changes."""
        kwargs: dict[str, Any] = {
            k: v
            for k, v in (("quantity", quantity), ("price", price), ("trigger_price", trigger_price))
            if v is not None
        }
        if not kwargs:
            return False
        order_fn = getattr(self._host.cache, "order", None)
        if (
            callable(order_fn)
            and (ord_obj := order_fn(cid)) is not None
            and all(getattr(ord_obj, k, None) == v for k, v in kwargs.items())
        ):
            return False
        self._host.modify_order(cid, **kwargs)
        return True

    def cancel_lifecycle_orders(self, ctx: LifecycleContext) -> None:
        for cid in (
            ctx.entry_order_id,
            ctx.oco_entry_order_id,
            ctx.sl_order_id,
            ctx.tp_order_id,
            ctx.trail_order_id,
            ctx.scale_out_order_id,
        ):
            self.safe_cancel_order(cid)

    def is_order_fully_filled(self, cid: ClientOrderId) -> bool:
        ord_obj = self._host.cache.order(cid)
        return ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= _QTY_EPS

    def resolve_tradable_idx(self, cid: ClientOrderId, inst_id: InstrumentId) -> int | None:
        idx = self._order_to_tradable_idx.get(cid)
        return idx if idx is not None else self._inst_id_to_tradable_idx.get(inst_id)

    def handle_position_flat(
        self, idx: int, ts_event: int, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        rev = self._lifecycles[idx].on_position_flat()
        if rev is not None:
            self.submit_entry(
                idx=idx, side=rev, ts_event=ts_event, precomp=precomp, is_live=is_live
            )

    # --- Step Evaluation ---

    def _dispatch_step_decision(
        self,
        *,
        idx: int,
        lfsm: LifecycleFSM,
        decision: LifecycleStepDecision,
        conflict: bool,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        if conflict:
            self._diagnostics["conflict_skips"] += 1
        match decision.action:
            case LifecycleActionKind.NONE:
                if (
                    self._has_dynamic_tp_or_scaleout
                    and lfsm.ctx.state is LifecycleState.OPEN_PROTECTED
                ):
                    self.check_dynamic_targets_and_scale_out(
                        idx, ts_event, precomp=precomp, is_live=is_live
                    )
            case LifecycleActionKind.CANCEL_EXPIRED_ENTRY:
                self.safe_cancel_order(lfsm.ctx.entry_order_id)
                self.safe_cancel_order(lfsm.ctx.oco_entry_order_id)
            case (
                LifecycleActionKind.CLOSE_SIGNAL
                | LifecycleActionKind.REVERSE_POSITION
                | LifecycleActionKind.CLOSE_MAX_HOLD
                | LifecycleActionKind.CLOSE_SESSION_FLATTEN
            ):
                diag_key = (
                    "max_hold_exits"
                    if decision.action is LifecycleActionKind.CLOSE_MAX_HOLD
                    else (
                        "session_flattens"
                        if decision.action is LifecycleActionKind.CLOSE_SESSION_FLATTEN
                        else "signal_exits"
                    )
                )
                self._diagnostics[diag_key] += 1
                self.close_position(
                    idx, reverse_to=decision.target_side, precomp=precomp, is_live=is_live
                )

    def _resolve_flat_entry_side(
        self, ctx: LifecycleContext, long_en: bool, short_en: bool
    ) -> tuple[bool, OrderSide | None]:
        """Apply lockout mask and conflict policy -> ``(should_enter, side_or_none_for_oco)``."""
        if ctx.state is LifecycleState.FLAT_LOCKOUT:
            if ctx.lockout_side is OrderSide.BUY:
                long_en = False
            elif ctx.lockout_side is OrderSide.SELL:
                short_en = False
            else:
                return False, None
        if not long_en and not short_en:
            return False, None
        if long_en and short_en:
            if self._spec.entry_conflict_policy is not EntryConflictPolicy.OCO:
                self._diagnostics["conflict_skips"] += 1
                return False, None
            return True, None
        return True, OrderSide.BUY if long_en else OrderSide.SELL

    def _submit_side_or_oco(
        self,
        *,
        idx: int,
        side: OrderSide | None,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        if side is None:
            self.submit_oco_entry(idx=idx, ts_event=ts_event, precomp=precomp, is_live=is_live)
        else:
            self.submit_entry(
                idx=idx, side=side, ts_event=ts_event, precomp=precomp, is_live=is_live
            )

    def _try_single_asset_flat_entry(
        self,
        *,
        ctx: LifecycleContext,
        long_en: bool,
        short_en: bool,
        ts_event: int,
        precomp: PrecomputedTapeState,
        use_precomp: bool,
        prow: int,
        is_live: bool,
    ) -> None:
        if not long_en and not short_en:
            return
        plan = self._plan
        if use_precomp:
            if precomp.sa_uni is not None and not precomp.sa_uni[prow]:
                return
        elif plan.universe_where_slot is not None and not self._read_bool(
            precomp, plan.universe_where_slot, 0
        ):
            return
        should_enter, side = self._resolve_flat_entry_side(ctx, long_en, short_en)
        if not should_enter:
            return
        if plan.rank_by_slot is not None:
            rank_val = (
                precomp.flists[plan.rank_by_slot][0][prow]
                if use_precomp
                else self._read_float(precomp, plan.rank_by_slot, 0)
            )
            if not _isfinite(rank_val):
                return
        size_spec = self._spec.size_spec
        assert size_spec is not None
        if size_spec.max_slots is not None and size_spec.max_slots <= 0:
            return
        self._submit_side_or_oco(
            idx=0, side=side, ts_event=ts_event, precomp=precomp, is_live=is_live
        )

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        plan = self._plan
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        lifecycles = self._lifecycles
        long_en_slot = plan.long_enter_slot
        long_ex_slot = plan.long_exit_slot
        short_en_slot = plan.short_enter_slot
        short_ex_slot = plan.short_exit_slot
        uni_slot = plan.universe_where_slot

        # Fast path for single-asset Mode A (~80%+ common case)
        if len(lifecycles) == 1:
            lfsm0 = lifecycles[0]
            if use_precomp:
                if not precomp.sa_active[prow]:
                    return
                long_en = precomp.sa_long_en[prow] if precomp.sa_long_en is not None else False
                short_en = precomp.sa_short_en[prow] if precomp.sa_short_en is not None else False
            else:
                if not self._tape.step_active[self._tape.base_tf_idx][0]:
                    return
                long_en = self._read_bool(precomp, long_en_slot, 0)
                short_en = self._read_bool(precomp, short_en_slot, 0)

            st0 = lfsm0.ctx.state
            if st0 is LifecycleState.FLAT_READY:
                self._try_single_asset_flat_entry(
                    ctx=lfsm0.ctx,
                    long_en=long_en,
                    short_en=short_en,
                    ts_event=ts_event,
                    precomp=precomp,
                    use_precomp=use_precomp,
                    prow=prow,
                    is_live=is_live,
                )
                return

            if use_precomp:
                long_ex = precomp.sa_long_ex[prow] if precomp.sa_long_ex is not None else False
                short_ex = precomp.sa_short_ex[prow] if precomp.sa_short_ex is not None else False
            else:
                long_ex = self._read_bool(precomp, long_ex_slot, 0)
                short_ex = self._read_bool(precomp, short_ex_slot, 0)

            decision, conflict = lfsm0.on_step(
                ts_event=ts_event,
                long_enter=long_en,
                long_exit=long_ex,
                short_enter=short_en,
                short_exit=short_ex,
            )
            if st0 is LifecycleState.FLAT_LOCKOUT:
                self._try_single_asset_flat_entry(
                    ctx=lfsm0.ctx,
                    long_en=long_en,
                    short_en=short_en,
                    ts_event=ts_event,
                    precomp=precomp,
                    use_precomp=use_precomp,
                    prow=prow,
                    is_live=is_live,
                )
                return

            self._dispatch_step_decision(
                idx=0,
                lfsm=lfsm0,
                decision=decision,
                conflict=conflict,
                ts_event=ts_event,
                precomp=precomp,
                is_live=is_live,
            )
            return

        if use_precomp:
            act_lists = precomp.active_lists
            blists = precomp.blists
            flists = precomp.flists
            le_cols = blists[long_en_slot] if long_en_slot is not None else None
            lx_cols = blists[long_ex_slot] if long_ex_slot is not None else None
            se_cols = blists[short_en_slot] if short_en_slot is not None else None
            sx_cols = blists[short_ex_slot] if short_ex_slot is not None else None
            u_cols = blists[uni_slot] if uni_slot is not None else None
            r_cols = flists[plan.rank_by_slot] if plan.rank_by_slot is not None else None
            base_active = None
        else:
            act_lists = ()
            le_cols = lx_cols = se_cols = sx_cols = u_cols = None
            r_cols = None
            base_active = self._tape.step_active[self._tape.base_tf_idx]

        eligible_flat_indices: list[int] = []

        # Pass 1: Process open, working, and lockout symbols first (same-bar exit > enter)
        for idx, lfsm in enumerate(lifecycles):
            if use_precomp:
                if not act_lists[idx][prow]:
                    continue
            else:
                assert base_active is not None
                if not base_active[idx]:
                    continue

            state = lfsm.ctx.state
            if state is LifecycleState.FLAT_READY:
                eligible_flat_indices.append(idx)
                continue

            if use_precomp:
                long_en = le_cols[idx][prow] if le_cols is not None else False
                long_ex = lx_cols[idx][prow] if lx_cols is not None else False
                short_en = se_cols[idx][prow] if se_cols is not None else False
                short_ex = sx_cols[idx][prow] if sx_cols is not None else False
            else:
                long_en = self._read_bool(precomp, long_en_slot, idx)
                long_ex = self._read_bool(precomp, long_ex_slot, idx)
                short_en = self._read_bool(precomp, short_en_slot, idx)
                short_ex = self._read_bool(precomp, short_ex_slot, idx)

            started_lockout = state is LifecycleState.FLAT_LOCKOUT
            decision, conflict = lfsm.on_step(
                ts_event=ts_event,
                long_enter=long_en,
                long_exit=long_ex,
                short_enter=short_en,
                short_exit=short_ex,
            )
            if started_lockout:
                eligible_flat_indices.append(idx)
                continue
            self._dispatch_step_decision(
                idx=idx,
                lfsm=lfsm,
                decision=decision,
                conflict=conflict,
                ts_event=ts_event,
                precomp=precomp,
                is_live=is_live,
            )

        # Pass 2: Rank & size new entries among symbols that began the step flat
        if not eligible_flat_indices:
            return

        size_spec = self._spec.size_spec
        assert size_spec is not None
        candidates: list[tuple[float, str, int, OrderSide | None]] = []
        id_strs = self._tradable_inst_id_strs
        rank_slot = plan.rank_by_slot
        for idx in eligible_flat_indices:
            lf_ctx = lifecycles[idx].ctx
            st = lf_ctx.state
            if st is not LifecycleState.FLAT_READY and st is not LifecycleState.FLAT_LOCKOUT:
                continue
            if use_precomp:
                if u_cols is not None and not u_cols[idx][prow]:
                    continue
                long_en = le_cols[idx][prow] if le_cols is not None else False
                short_en = se_cols[idx][prow] if se_cols is not None else False
            else:
                if uni_slot is not None and not self._read_bool(precomp, uni_slot, idx):
                    continue
                long_en = self._read_bool(precomp, long_en_slot, idx)
                short_en = self._read_bool(precomp, short_en_slot, idx)
            should_enter, side = self._resolve_flat_entry_side(lf_ctx, long_en, short_en)
            if not should_enter:
                continue
            if rank_slot is not None:
                rank_val = (
                    r_cols[idx][prow]
                    if (use_precomp and r_cols is not None)
                    else self._read_float(precomp, rank_slot, idx)
                )
                if not _isfinite(rank_val):
                    continue
                sort_score = -rank_val
            else:
                sort_score = 0.0
            candidates.append((sort_score, id_strs[idx], idx, side))

        if not candidates:
            return
        if rank_slot is not None or len(candidates) > 1:
            candidates.sort(key=lambda item: (item[0], item[1]))

        max_slots = size_spec.max_slots
        occupied = sum(1 for lf in lifecycles if lf.occupies_slot) if max_slots is not None else 0
        for _, _, idx, side in candidates:
            if max_slots is not None and occupied >= max_slots:
                break
            was_occupied = lifecycles[idx].occupies_slot
            self._submit_side_or_oco(
                idx=idx, side=side, ts_event=ts_event, precomp=precomp, is_live=is_live
            )
            if max_slots is not None and not was_occupied and lifecycles[idx].occupies_slot:
                occupied += 1

    # --- Dynamic Targets & 2-Leg Scale-Out ---

    def _eval_target_hit(
        self,
        rule: PriceRule | None,
        slot: int | None,
        idx: int,
        side: OrderSide,
        avg_entry_px: float,
        close_px: float,
        precomp: PrecomputedTapeState,
    ) -> tuple[bool, float, float]:
        if rule is None:
            return False, _NAN, _NAN
        raw = self._read_float(precomp, slot, idx)
        px = _resolve_target_price_unrestricted(rule.kind, raw, side, avg_entry_px)
        if not _isfinite(px) or px <= 0.0:
            return False, _NAN, _NAN
        hit = (close_px >= px) if side is OrderSide.BUY else (close_px <= px)
        return hit, px, raw

    def check_dynamic_targets_and_scale_out(
        self,
        idx: int,
        ts_event: int,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        """Evaluate dynamic ``take_profit(..., dynamic=True)`` and optional 2-leg ``scale_out``."""
        ctx = self._lifecycles[idx].ctx
        if ctx.side is None or not _isfinite(ctx.avg_entry_px):
            return
        iid = self._tradable_inst_ids[idx]
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return
        inst = meta.inst
        close_px = self._valuation.latest_mark_price(
            idx, tape=self._tape, precomp=precomp, cache=self._host.cache
        )
        if not _isfinite(close_px) or close_px <= 0.0:
            return
        is_long = ctx.side is OrderSide.BUY
        risk = self._long_risk if is_long else self._short_risk

        # 1. Dynamic take_profit(..., dynamic=True)
        if self._tp_dynamic and risk.tp_rule is not None:
            hit_tp, tp_px, tp_raw = self._eval_target_hit(
                risk.tp_rule, risk.tp_slot, idx, ctx.side, ctx.avg_entry_px, close_px, precomp
            )
            if hit_tp:
                self._diagnostics["tp_hits"] += 1
                self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
                return
            if _isfinite(tp_px):
                ctx.frozen_risk.tp_val = tp_raw
                if ctx.tp_order_id is not None and self._host.cache.is_order_open(ctx.tp_order_id):
                    self.safe_modify_order(ctx.tp_order_id, price=inst.make_price(tp_px))

        # 2. Optional 2-leg scale_out
        so: ScaleOutSpec | None = self._scale_out_spec
        if so is None:
            return

        net_qty = abs(float(self._host.portfolio.net_position(iid)))
        if net_qty <= _QTY_EPS:
            return
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY

        # Leg 1 partial scale-out
        if (
            not ctx.scale_out_done
            and ctx.scale_out_order_id is None
            and risk.so_t1_rule is not None
        ):
            hit_t1, _, _ = self._eval_target_hit(
                risk.so_t1_rule,
                risk.so_t1_slot,
                idx,
                ctx.side,
                ctx.avg_entry_px,
                close_px,
                precomp,
            )
            if hit_t1:
                trim_f, trim_obj = _quantize_qty_down(meta, net_qty * so.fraction)
                rem_f, rem_obj = _quantize_qty_down(meta, max(0.0, net_qty - trim_f))
                if trim_obj is None or rem_obj is None or rem_f <= 0.0:
                    self._diagnostics["tp_hits"] += 1
                    self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
                    return
                trim_ord = self._host.order_factory.market(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=trim_obj,
                    reduce_only=True,
                )
                ctx.scale_out_order_id = trim_ord.client_order_id
                ctx.scale_out_done = True
                ctx.scale_out_ts_event = ts_event
                self._order_to_tradable_idx[trim_ord.client_order_id] = idx
                self._diagnostics["scale_outs"] += 1
                for prot_cid in (ctx.sl_order_id, ctx.tp_order_id, ctx.trail_order_id):
                    if prot_cid is not None and self._host.cache.is_order_open(prot_cid):
                        self.safe_modify_order(prot_cid, quantity=rem_obj)
                ctx.protected_qty = rem_f
                self._host.submit_order(trim_ord)

        # Breakeven stop adjustment
        if not ctx.be_moved:
            if risk.so_be_slot is not None:
                be_val = self._read_float(precomp, risk.so_be_slot, idx)
                be_triggered = (
                    _isfinite(be_val)
                    and be_val > 0.0
                    and ((close_px >= be_val) if is_long else (close_px <= be_val))
                )
            else:
                be_triggered = ctx.scale_out_done

            if be_triggered:
                be_px = self._effective_be_price(ctx)
                if _isfinite(be_px):
                    cur_rem = abs(float(self._host.portfolio.net_position(iid)))
                    if ctx.scale_out_done and ctx.protected_qty > 0.0:
                        cur_rem = min(cur_rem, ctx.protected_qty)
                    ctx.be_price = be_px
                    ctx.be_moved = True
                    if cur_rem > _QTY_EPS:
                        cur_rem_f, cur_rem_obj = _quantize_qty_down(meta, cur_rem)
                        if ctx.sl_order_id is not None and self._host.cache.is_order_open(
                            ctx.sl_order_id
                        ):
                            self.safe_modify_order(
                                ctx.sl_order_id,
                                quantity=cur_rem_obj,
                                trigger_price=inst.make_price(be_px),
                            )
                            if cur_rem_obj is not None:
                                ctx.protected_qty = cur_rem_f
                        elif cur_rem_obj is not None:
                            self._submit_protection_order(
                                idx,
                                ctx,
                                "sl_order_id",
                                self._host.order_factory.stop_market(
                                    instrument_id=iid,
                                    order_side=exit_side,
                                    quantity=cur_rem_obj,
                                    trigger_price=inst.make_price(be_px),
                                    reduce_only=True,
                                ),
                                cur_rem_f,
                            )

        # Leg 2 runner target
        if ctx.scale_out_done and risk.so_runner_rule is not None:
            hit_runner, _, _ = self._eval_target_hit(
                risk.so_runner_rule,
                risk.so_runner_slot,
                idx,
                ctx.side,
                ctx.avg_entry_px,
                close_px,
                precomp,
            )
            if hit_runner:
                self._diagnostics["tp_hits"] += 1
                self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)

    # --- Entry / Exit / Protection Submission ---

    def close_position(
        self,
        idx: int,
        *,
        reverse_to: OrderSide | None,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return

        self.cancel_lifecycle_orders(lfsm.ctx)

        net_qty = float(self._host.portfolio.net_position(iid))
        if abs(net_qty) <= _QTY_EPS:
            self.handle_position_flat(idx, int(self._host.clock.timestamp_ns()), precomp, is_live)
            return

        close_order = self._build_reduce_only_market(meta, iid, net_qty)
        if close_order is None:
            return
        self._valuation.invalidate_step_equity()
        close_cid = close_order.client_order_id
        self._order_to_tradable_idx[close_cid] = idx
        lfsm.begin_exit(exit_order_id=close_cid, reverse_to=reverse_to)
        self._host.submit_order(close_order)

    def _capture_frozen_risk(
        self, idx: int, side: OrderSide, precomp: PrecomputedTapeState
    ) -> FrozenRiskSpec:
        risk = self._long_risk if side is OrderSide.BUY else self._short_risk
        sl_spec = risk.sl_spec
        tp_rule = risk.tp_rule
        tr_rule: PriceRule | None = self._spec.trailing_stop_rule
        return FrozenRiskSpec(
            sl_anchor=sl_spec.sl_anchor if sl_spec is not None else StopAnchor.FILL_PRICE,
            sl_kind=sl_spec.rule.kind if sl_spec is not None else None,
            sl_val=self._read_float(precomp, risk.sl_slot, idx) if sl_spec is not None else _NAN,
            tp_kind=tp_rule.kind if tp_rule is not None else None,
            tp_val=self._read_float(precomp, risk.tp_slot, idx) if tp_rule is not None else _NAN,
            trail_kind=tr_rule.kind if tr_rule is not None else None,
            trail_val=(
                self._read_float(precomp, self._plan.trailing_stop_slot, idx)
                if tr_rule is not None
                else _NAN
            ),
        )

    def _compute_qty(
        self,
        *,
        idx: int,
        meta: _InstMeta,
        entry_ref_px: float,
        sl_px: float,
        precomp: PrecomputedTapeState,
        is_live: bool,
        record_dust_skip: bool = True,
    ) -> tuple[Quantity | None, bool]:
        size_spec = self._spec.size_spec
        assert size_spec is not None
        equity = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
            is_live=is_live,
        )
        if equity <= 0.0 or not _isfinite(entry_ref_px) or entry_ref_px <= 0.0:
            return None, False

        unit_not = _unit_notional(meta, entry_ref_px)
        if not _isfinite(unit_not) or unit_not <= 0.0:
            return None, False

        gross_now = self._valuation.current_gross_notional(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
        )
        rem_gross = max(0.0, equity * size_spec.max_gross - gross_now)
        if rem_gross <= 0.0:
            return None, False

        match size_spec.kind:
            case SizeKind.PCT_EQUITY:
                pct = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(pct) or pct <= 0.0:
                    return None, False
                raw_qty = min(equity * pct, rem_gross) / unit_not

            case SizeKind.QTY:
                fixed_qty = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(fixed_qty) or fixed_qty <= 0.0:
                    return None, False
                raw_qty = min(fixed_qty, rem_gross / unit_not)

            case SizeKind.EQUAL_WEIGHT:
                slots_denom = (
                    size_spec.max_slots
                    if size_spec.max_slots is not None
                    else len(self._tradable_symbols)
                )
                slot_notional = equity * (size_spec.max_gross / float(max(1, slots_denom)))
                raw_qty = min(slot_notional, rem_gross) / unit_not

            case SizeKind.RISK_PCT:
                risk_pct = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(risk_pct) or risk_pct <= 0.0 or not _isfinite(sl_px):
                    return None, False
                stop_dist = abs(entry_ref_px - sl_px)
                if stop_dist <= 0.0:
                    return None, False
                loss_per_unit = (
                    meta.multiplier * stop_dist / (entry_ref_px * sl_px)
                    if meta.is_inverse
                    else stop_dist * meta.multiplier
                )
                if loss_per_unit <= 0.0:
                    return None, False
                raw_qty = min((equity * risk_pct) / loss_per_unit, rem_gross / unit_not)

        qty_f, qty_obj = _quantize_qty_down(meta, raw_qty)
        if qty_obj is None or not _meets_min_limits(meta, qty_f, entry_ref_px):
            if record_dust_skip:
                self._diagnostics["dust_skips"] += 1
            return None, True
        return qty_obj, False

    def _resolve_entry_context(
        self, idx: int, *, precomp: PrecomputedTapeState
    ) -> tuple[InstrumentId, _InstMeta, float, int] | None:
        iid = self._tradable_inst_ids[idx]
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return None
        close_px = self._valuation.latest_mark_price(
            idx, tape=self._tape, precomp=precomp, cache=self._host.cache
        )
        if not _isfinite(close_px) or close_px <= 0.0:
            return None
        return iid, meta, close_px, int(self._host.clock.timestamp_ns())

    def _prepare_entry_leg(
        self,
        *,
        idx: int,
        side: OrderSide,
        meta: _InstMeta,
        close_px: float,
        now_ns: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
        record_dust_skip: bool = True,
    ) -> tuple[_PreparedEntryLeg | None, bool]:
        rule = self._spec.long_rule if side is OrderSide.BUY else self._spec.short_rule
        if rule is None:
            return None, False
        inst = meta.inst
        order_spec = rule.order
        entry_px_obj: Price | None = None
        if order_spec.kind is OrderKind.MARKET:
            entry_ref_px = close_px
        else:
            px_slot = (
                self._plan.long_order_price_slot
                if side is OrderSide.BUY
                else self._plan.short_order_price_slot
            )
            assert order_spec.price is not None
            raw_ord_px = _eval_entry_order_price(
                order_spec.kind,
                order_spec.price.kind,
                self._read_float(precomp, px_slot, idx),
                side,
                close_px,
            )
            if not _isfinite(raw_ord_px) or raw_ord_px <= 0.0:
                return None, False
            entry_px_obj = inst.make_price(raw_ord_px)
            entry_ref_px = float(entry_px_obj.as_double())

        frozen = self._capture_frozen_risk(idx, side, precomp)

        sl_f = (
            _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
            if frozen.sl_kind is not None
            else _NAN
        )
        if frozen.sl_kind is not None and not _isfinite(sl_f):
            return None, False
        tp_f = (
            _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
            if frozen.tp_kind is not None
            else _NAN
        )
        if frozen.tp_kind is not None and not _isfinite(tp_f):
            return None, False
        if frozen.trail_kind is not None and (
            not _isfinite(frozen.trail_val) or frozen.trail_val <= 0.0
        ):
            return None, False

        qty_obj, was_dust = self._compute_qty(
            idx=idx,
            meta=meta,
            entry_ref_px=entry_ref_px,
            sl_px=sl_f,
            precomp=precomp,
            is_live=is_live,
            record_dust_skip=record_dust_skip,
        )
        if qty_obj is None:
            return None, was_dust

        deadline_ns: int | None = None
        tif = TimeInForce.GTC
        if order_spec.expire is not None and order_spec.expire.kind is DurationKind.WALL:
            assert order_spec.expire.nanoseconds is not None
            deadline_ns = now_ns + order_spec.expire.nanoseconds
            tif = TimeInForce.GTD

        return (
            _PreparedEntryLeg(
                side=side,
                order_spec=order_spec,
                entry_ref_px=entry_ref_px,
                entry_px_obj=entry_px_obj,
                qty_obj=qty_obj,
                tif=tif,
                deadline_ns=deadline_ns,
                frozen=frozen,
                sl_f=sl_f,
                tp_f=tp_f,
            ),
            False,
        )

    def _submit_prepared_single_entry(
        self,
        *,
        idx: int,
        lfsm: LifecycleFSM,
        iid: InstrumentId,
        inst: Any,
        leg: _PreparedEntryLeg,
        ts_event: int,
    ) -> None:
        self._valuation.invalidate_step_equity()
        if leg.frozen.sl_anchor is StopAnchor.LIMIT_PRICE and (
            leg.frozen.sl_kind is not None or leg.frozen.tp_kind is not None
        ):
            self._submit_contingent_bracket_or_oto(
                idx=idx, lfsm=lfsm, iid=iid, inst=inst, leg=leg, ts_event=ts_event
            )
            return

        if leg.order_spec.kind is OrderKind.MARKET:
            entry_order = self._host.order_factory.market(
                instrument_id=iid, order_side=leg.side, quantity=leg.qty_obj
            )
        else:
            px_obj = leg.entry_px_obj or inst.make_price(leg.entry_ref_px)
            if leg.order_spec.kind is OrderKind.LIMIT:
                entry_order = self._host.order_factory.limit(
                    instrument_id=iid,
                    order_side=leg.side,
                    quantity=leg.qty_obj,
                    price=px_obj,
                    time_in_force=leg.tif,
                    expire_time=leg.deadline_ns,
                    post_only=leg.order_spec.post_only,
                )
            else:
                entry_order = self._host.order_factory.stop_market(
                    instrument_id=iid,
                    order_side=leg.side,
                    quantity=leg.qty_obj,
                    trigger_price=px_obj,
                    time_in_force=leg.tif,
                    expire_time=leg.deadline_ns,
                )

        entry_cid = entry_order.client_order_id
        self._order_to_tradable_idx[entry_cid] = idx
        lfsm.begin_entry(
            side=leg.side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=leg.deadline_ns,
            frozen_risk=leg.frozen,
        )
        self._host.submit_order(entry_order)

    def _build_oco_entry_order(
        self,
        *,
        iid: InstrumentId,
        inst: Any,
        cid: ClientOrderId,
        linked_cid: ClientOrderId,
        order_list_id: Any,
        now_ns: int,
        leg: _PreparedEntryLeg,
    ) -> LimitOrder | StopMarketOrder:
        if leg.order_spec.kind not in (OrderKind.LIMIT, OrderKind.STOP):
            raise RuntimeError(
                f"OCO entry requires OrderKind.LIMIT or OrderKind.STOP, "
                f"got {leg.order_spec.kind!r}."
            )
        return self._make_contingent_order(
            is_limit=leg.order_spec.kind is OrderKind.LIMIT,
            iid=iid,
            cid=cid,
            side=leg.side,
            quantity=leg.qty_obj,
            price=leg.entry_px_obj or inst.make_price(leg.entry_ref_px),
            tif=leg.tif,
            post_only=leg.order_spec.post_only,
            reduce_only=False,
            now_ns=now_ns,
            expire_time=leg.deadline_ns,
            contingency_type=ContingencyType.OCO,
            order_list_id=order_list_id,
            linked_order_ids=[linked_cid],
        )

    def submit_oco_entry(
        self,
        *,
        idx: int,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        lfsm = self._lifecycles[idx]
        if lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return
        if lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT and lfsm.ctx.lockout_side is not None:
            other_side = OrderSide.SELL if lfsm.ctx.lockout_side is OrderSide.BUY else OrderSide.BUY
            self.submit_entry(
                idx=idx, side=other_side, ts_event=ts_event, precomp=precomp, is_live=is_live
            )
            return

        prep = self._resolve_entry_context(idx, precomp=precomp)
        if prep is None:
            return
        iid, meta, close_px, now_ns = prep

        (buy_leg, buy_dust), (sell_leg, sell_dust) = (
            self._prepare_entry_leg(
                idx=idx,
                side=side,
                meta=meta,
                close_px=close_px,
                now_ns=now_ns,
                precomp=precomp,
                is_live=is_live,
                record_dust_skip=False,
            )
            for side in (OrderSide.BUY, OrderSide.SELL)
        )
        if buy_leg is None or sell_leg is None:
            sole = sell_leg if buy_leg is None else buy_leg
            if sole is not None:
                self._submit_prepared_single_entry(
                    idx=idx, lfsm=lfsm, iid=iid, inst=meta.inst, leg=sole, ts_event=ts_event
                )
            elif buy_dust or sell_dust:
                self._diagnostics["dust_skips"] += 1
            return

        self._valuation.invalidate_step_equity()
        factory = self._host.order_factory
        buy_cid, sell_cid = factory.generate_client_order_id(), factory.generate_client_order_id()
        ol_id = factory.generate_order_list_id()
        orders = [
            self._build_oco_entry_order(
                iid=iid,
                inst=meta.inst,
                cid=cid,
                linked_cid=other_cid,
                order_list_id=ol_id,
                now_ns=now_ns,
                leg=leg,
            )
            for cid, other_cid, leg in ((buy_cid, sell_cid, buy_leg), (sell_cid, buy_cid, sell_leg))
        ]
        self._order_to_tradable_idx[buy_cid] = idx
        self._order_to_tradable_idx[sell_cid] = idx
        lfsm.begin_entry(
            side=OrderSide.BUY,
            entry_order_id=buy_cid,
            ts_event=ts_event,
            deadline_ns=buy_leg.deadline_ns,
            frozen_risk=buy_leg.frozen,
            oco_side=OrderSide.SELL,
            oco_entry_order_id=sell_cid,
            oco_deadline_ns=sell_leg.deadline_ns,
            oco_frozen_risk=sell_leg.frozen,
        )
        self._host.submit_order_list(orders)

    def submit_entry(
        self,
        *,
        idx: int,
        side: OrderSide,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        lfsm = self._lifecycles[idx]
        if lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return
        if lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT and lfsm.ctx.lockout_side is side:
            return

        prep = self._resolve_entry_context(idx, precomp=precomp)
        if prep is None:
            return
        iid, meta, close_px, now_ns = prep

        leg, _ = self._prepare_entry_leg(
            idx=idx,
            side=side,
            meta=meta,
            close_px=close_px,
            now_ns=now_ns,
            precomp=precomp,
            is_live=is_live,
        )
        if leg is None:
            return
        self._submit_prepared_single_entry(
            idx=idx, lfsm=lfsm, iid=iid, inst=meta.inst, leg=leg, ts_event=ts_event
        )

    @staticmethod
    def _resolve_trailing_stop_params(
        inst: Any,
        side: OrderSide,
        ref_px: float,
        trail_kind: PriceRuleKind,
        trail_val: float,
    ) -> tuple[Decimal, TrailingOffsetType, Price] | None:
        if not (_isfinite(ref_px) and ref_px > 0.0 and _isfinite(trail_val) and trail_val > 0.0):
            return None
        match trail_kind:
            case PriceRuleKind.PCT:
                offset_dec = Decimal(f"{trail_val * 10_000.0:.6f}")
                offset_type = TrailingOffsetType.BASIS_POINTS
                trig_f = (
                    ref_px * (1.0 - trail_val)
                    if side is OrderSide.BUY
                    else ref_px * (1.0 + trail_val)
                )
            case PriceRuleKind.OFFSET:
                trig_px_step = inst.make_price(trail_val)
                offset_dec = Decimal(str(trig_px_step))
                offset_type = TrailingOffsetType.PRICE
                trig_f = ref_px - trail_val if side is OrderSide.BUY else ref_px + trail_val
            case PriceRuleKind.AT:
                return None
        if not (_isfinite(trig_f) and trig_f > 0.0):
            return None
        return offset_dec, offset_type, inst.make_price(trig_f)

    def _submit_contingent_bracket_or_oto(
        self,
        *,
        idx: int,
        lfsm: LifecycleFSM,
        iid: InstrumentId,
        inst: Any,
        leg: _PreparedEntryLeg,
        ts_event: int,
    ) -> None:
        frozen = leg.frozen
        sl_px_obj = inst.make_price(leg.sl_f) if frozen.sl_kind is not None else None
        tp_px_obj = inst.make_price(leg.tp_f) if frozen.tp_kind is not None else None
        factory = self._host.order_factory
        entry_cid = factory.generate_client_order_id()
        sl_cid = factory.generate_client_order_id() if sl_px_obj is not None else None
        tp_cid = factory.generate_client_order_id() if tp_px_obj is not None else None
        trail_cid: ClientOrderId | None = None
        is_limit_entry = leg.order_spec.kind is OrderKind.LIMIT
        quant_px = leg.entry_px_obj or inst.make_price(leg.entry_ref_px)

        trail_params = (
            self._resolve_trailing_stop_params(
                inst, leg.side, float(quant_px.as_double()), frozen.trail_kind, frozen.trail_val
            )
            if (sl_px_obj is None and tp_px_obj is not None and frozen.trail_kind is not None)
            else None
        )

        if sl_px_obj is not None and tp_px_obj is not None:
            contingent_orders: list[Any] = list(
                factory.bracket(
                    instrument_id=iid,
                    order_side=leg.side,
                    quantity=leg.qty_obj,
                    entry_order_type=OrderType.LIMIT if is_limit_entry else OrderType.STOP_MARKET,
                    entry_price=quant_px if is_limit_entry else None,
                    entry_trigger_price=None if is_limit_entry else quant_px,
                    expire_time=leg.deadline_ns,
                    time_in_force=leg.tif,
                    entry_post_only=leg.order_spec.post_only,
                    entry_client_order_id=entry_cid,
                    tp_price=tp_px_obj,
                    tp_post_only=False,
                    tp_client_order_id=tp_cid,
                    sl_trigger_price=sl_px_obj,
                    sl_client_order_id=sl_cid,
                    tp_reduce_only=True,
                    sl_reduce_only=True,
                )
            )
        elif trail_params is not None and tp_px_obj is not None:
            offset_dec, offset_type, trig_px_obj = trail_params
            trail_cid = factory.generate_client_order_id()
            contingent_orders = list(
                factory.bracket(
                    instrument_id=iid,
                    order_side=leg.side,
                    quantity=leg.qty_obj,
                    entry_order_type=OrderType.LIMIT if is_limit_entry else OrderType.STOP_MARKET,
                    entry_price=quant_px if is_limit_entry else None,
                    entry_trigger_price=None if is_limit_entry else quant_px,
                    expire_time=leg.deadline_ns,
                    time_in_force=leg.tif,
                    entry_post_only=leg.order_spec.post_only,
                    entry_client_order_id=entry_cid,
                    tp_price=tp_px_obj,
                    tp_post_only=False,
                    tp_client_order_id=tp_cid,
                    sl_order_type=OrderType.TRAILING_STOP_MARKET,
                    sl_trailing_offset=offset_dec,
                    sl_trailing_offset_type=offset_type,
                    sl_trigger_price=trig_px_obj,
                    sl_client_order_id=trail_cid,
                    tp_reduce_only=True,
                    sl_reduce_only=True,
                )
            )
        else:
            child_cid = sl_cid if sl_cid is not None else tp_cid
            child_px = sl_px_obj if sl_px_obj is not None else tp_px_obj
            assert child_cid is not None and child_px is not None
            ol_id = factory.generate_order_list_id()
            now_ns = int(self._host.clock.timestamp_ns())
            exit_side = OrderSide.SELL if leg.side is OrderSide.BUY else OrderSide.BUY
            contingent_orders = [
                self._make_contingent_order(
                    is_limit=is_limit_entry,
                    iid=iid,
                    cid=entry_cid,
                    side=leg.side,
                    quantity=leg.qty_obj,
                    price=quant_px,
                    tif=leg.tif,
                    post_only=leg.order_spec.post_only,
                    reduce_only=False,
                    now_ns=now_ns,
                    expire_time=leg.deadline_ns,
                    contingency_type=ContingencyType.OTO,
                    order_list_id=ol_id,
                    linked_order_ids=[child_cid],
                ),
                self._make_contingent_order(
                    is_limit=sl_px_obj is None,
                    iid=iid,
                    cid=child_cid,
                    side=exit_side,
                    quantity=leg.qty_obj,
                    price=child_px,
                    tif=TimeInForce.GTC,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.NO_CONTINGENCY,
                    order_list_id=ol_id,
                    parent_order_id=entry_cid,
                ),
            ]

        for cid in (entry_cid, sl_cid, tp_cid, trail_cid):
            if cid is not None:
                self._order_to_tradable_idx[cid] = idx

        lfsm.begin_entry(
            side=leg.side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=leg.deadline_ns,
            frozen_risk=frozen,
            sl_order_id=sl_cid,
            tp_order_id=tp_cid,
            trail_order_id=trail_cid,
        )
        self._host.submit_order_list(contingent_orders)

    def _effective_be_price(self, ctx: LifecycleContext) -> float:
        if _isfinite(ctx.be_price) and ctx.be_price > 0.0:
            return ctx.be_price
        so = self._scale_out_spec
        if so is not None and ctx.side is not None and _isfinite(ctx.avg_entry_px):
            be_px = (
                ctx.avg_entry_px + so.be_offset
                if ctx.side is OrderSide.BUY
                else ctx.avg_entry_px - so.be_offset
            )
            if _isfinite(be_px) and be_px > 0.0:
                return be_px
        return _NAN

    def _resize_open_sl_tp(
        self,
        ctx: LifecycleContext,
        qty_f: float,
        qty_obj: Quantity,
        *,
        sl_px: Price | None = None,
        tp_px: Price | None = None,
    ) -> None:
        resized = False
        if ctx.sl_order_id is not None and self._host.cache.is_order_open(ctx.sl_order_id):
            self.safe_modify_order(ctx.sl_order_id, quantity=qty_obj, trigger_price=sl_px)
            resized = True
        if ctx.tp_order_id is not None and self._host.cache.is_order_open(ctx.tp_order_id):
            self.safe_modify_order(ctx.tp_order_id, quantity=qty_obj, price=tp_px)
            resized = True
        if resized:
            ctx.protected_qty = qty_f

    def spawn_or_resize_fill_protection(self, idx: int, *, precomp: PrecomputedTapeState) -> None:
        """Spawn or resize OCO ``[sl, tp]`` and/or ``trailing_stop_market`` on fill/recovery."""
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx
        if ctx.side is None or ctx.filled_qty <= 0.0 or not _isfinite(ctx.avg_entry_px):
            return

        iid = self._tradable_inst_ids[idx]
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return
        inst = meta.inst

        target_qty = ctx.filled_qty
        if ctx.scale_out_done:
            net_qty = abs(float(self._host.portfolio.net_position(iid)))
            if net_qty <= _QTY_EPS:
                return
            target_qty = min(net_qty, ctx.protected_qty) if ctx.protected_qty > 0.0 else net_qty

        qty_f, qty_obj = _quantize_qty_down(meta, target_qty)
        if qty_obj is None:
            return

        exit_side = OrderSide.SELL if ctx.side is OrderSide.BUY else OrderSide.BUY
        frozen = ctx.frozen_risk
        anchor_px = ctx.avg_entry_px

        # 1. SL / TP protection
        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE:
            be_px_f = self._effective_be_price(ctx) if ctx.be_moved else _NAN
            be_px_obj = inst.make_price(be_px_f) if _isfinite(be_px_f) else None
            self._resize_open_sl_tp(ctx, qty_f, qty_obj, sl_px=be_px_obj)
        else:
            # StopAnchor.FILL_PRICE
            sl_px: Price | None = None
            tp_px: Price | None = None
            if ctx.be_moved:
                be_px_f = self._effective_be_price(ctx)
                if _isfinite(be_px_f):
                    sl_px = inst.make_price(be_px_f)
            elif frozen.sl_kind is not None:
                sl_f = _compute_sl_price(frozen.sl_kind, frozen.sl_val, ctx.side, anchor_px)
                if _isfinite(sl_f):
                    sl_px = inst.make_price(sl_f)
            if frozen.tp_kind is not None:
                tp_f = (
                    _resolve_target_price_unrestricted(
                        frozen.tp_kind, frozen.tp_val, ctx.side, anchor_px
                    )
                    if self._tp_dynamic
                    else _compute_tp_price(frozen.tp_kind, frozen.tp_val, ctx.side, anchor_px)
                )
                if _isfinite(tp_f):
                    tp_px = inst.make_price(tp_f)

            if ctx.sl_order_id is not None or ctx.tp_order_id is not None:
                self._resize_open_sl_tp(ctx, qty_f, qty_obj, sl_px=sl_px, tp_px=tp_px)
            elif sl_px is not None and tp_px is not None:
                factory = self._host.order_factory
                sl_cid, tp_cid = (
                    factory.generate_client_order_id(),
                    factory.generate_client_order_id(),
                )
                ol_id = factory.generate_order_list_id()
                now_ns = int(self._host.clock.timestamp_ns())
                oco_orders = [
                    self._make_contingent_order(
                        is_limit=is_lim,
                        iid=iid,
                        cid=cid,
                        side=exit_side,
                        quantity=qty_obj,
                        price=px,
                        tif=TimeInForce.GTC,
                        reduce_only=True,
                        now_ns=now_ns,
                        contingency_type=ContingencyType.OUO,
                        order_list_id=ol_id,
                        linked_order_ids=[other_cid],
                    )
                    for is_lim, cid, other_cid, px in (
                        (False, sl_cid, tp_cid, sl_px),
                        (True, tp_cid, sl_cid, tp_px),
                    )
                ]
                ctx.sl_order_id = sl_cid
                ctx.tp_order_id = tp_cid
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[sl_cid] = idx
                self._order_to_tradable_idx[tp_cid] = idx
                self._host.submit_order_list(oco_orders)
            elif sl_px is not None:
                self._submit_protection_order(
                    idx,
                    ctx,
                    "sl_order_id",
                    self._host.order_factory.stop_market(
                        instrument_id=iid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        trigger_price=sl_px,
                        reduce_only=True,
                    ),
                    qty_f,
                )
            elif tp_px is not None:
                self._submit_protection_order(
                    idx,
                    ctx,
                    "tp_order_id",
                    self._host.order_factory.limit(
                        instrument_id=iid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        price=tp_px,
                        post_only=False,
                        reduce_only=True,
                    ),
                    qty_f,
                )

        # 2. Trailing stop protection
        if frozen.trail_kind is not None and _isfinite(frozen.trail_val) and frozen.trail_val > 0.0:
            if ctx.trail_order_id is not None and self._host.cache.is_order_open(
                ctx.trail_order_id
            ):
                self.safe_modify_order(ctx.trail_order_id, quantity=qty_obj)
                ctx.protected_qty = qty_f
            elif ctx.trail_order_id is None:
                cur_m = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
                ref_px = (
                    max(anchor_px, cur_m) if ctx.side is OrderSide.BUY else min(anchor_px, cur_m)
                )
                if not _isfinite(ref_px) or ref_px <= 0.0:
                    ref_px = anchor_px
                trail_params = self._resolve_trailing_stop_params(
                    inst, ctx.side, ref_px, frozen.trail_kind, frozen.trail_val
                )
                if trail_params is not None:
                    offset_dec, offset_type, trig_px_obj = trail_params
                    self._submit_protection_order(
                        idx,
                        ctx,
                        "trail_order_id",
                        self._host.order_factory.trailing_stop_market(
                            instrument_id=iid,
                            order_side=exit_side,
                            quantity=qty_obj,
                            trailing_offset=offset_dec,
                            trailing_offset_type=offset_type,
                            trigger_price=trig_px_obj,
                            reduce_only=True,
                        ),
                        qty_f,
                    )

    # --- Event Routing ---

    def on_order_filled(
        self,
        event: OrderFilled,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool = False,
    ) -> None:
        cid = event.client_order_id
        idx = self.resolve_tradable_idx(cid, event.instrument_id)
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx

        if cid == ctx.entry_order_id or cid == ctx.oco_entry_order_id:
            if cid == ctx.oco_entry_order_id:
                sibling_cid = lfsm.promote_oco_entry()
            else:
                sibling_cid = lfsm.clear_oco_entry()
            ord_obj = self._host.cache.order(cid)
            leaves = float(ord_obj.leaves_qty.as_double()) if ord_obj is not None else 0.0
            lfsm.on_entry_fill(
                fill_qty=float(event.last_qty.as_double()),
                fill_px=float(event.last_px.as_double()),
                leaves_qty=leaves,
                ts_event=int(event.ts_event),
            )
            if leaves <= _QTY_EPS:
                self._order_to_tradable_idx.pop(cid, None)
            if sibling_cid is not None:
                if self._host.cache.is_order_open(sibling_cid):
                    self._canceling_oco_siblings[sibling_cid] = idx
                self.safe_cancel_order(sibling_cid)
            is_market_sweep = (
                ord_obj is not None and ord_obj.order_type is OrderType.MARKET and leaves > _QTY_EPS
            )
            if not is_market_sweep:
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)
        elif cid in self._canceling_oco_siblings:
            fully_filled = self.is_order_fully_filled(cid)
            if fully_filled:
                self._canceling_oco_siblings.pop(cid, None)
                self._order_to_tradable_idx.pop(cid, None)
            else:
                self.safe_cancel_order(cid)
            iid = self._tradable_inst_ids[idx]
            net_qty = float(self._host.portfolio.net_position(iid))
            if abs(net_qty) <= _QTY_EPS:
                self.cancel_lifecycle_orders(ctx)
            else:
                actual_side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
                if ctx.side is not None and actual_side is not ctx.side:
                    self.cancel_lifecycle_orders(ctx)
                    ctx.side = actual_side
                    ctx.filled_qty = abs(net_qty)
                    self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
                else:
                    ctx.filled_qty = abs(net_qty)
                    self.spawn_or_resize_fill_protection(idx, precomp=precomp)
        elif cid == ctx.scale_out_order_id and self.is_order_fully_filled(cid):
            ctx.scale_out_order_id = None
            self._order_to_tradable_idx.pop(cid, None)
        elif cid == ctx.exit_order_id and self.is_order_fully_filled(cid):
            self._order_to_tradable_idx.pop(cid, None)
        else:
            for attr, diag_key, others in (
                ("sl_order_id", "stop_hits", ("tp_order_id", "trail_order_id")),
                ("tp_order_id", "tp_hits", ("sl_order_id", "trail_order_id")),
                ("trail_order_id", "trail_hits", ("sl_order_id", "tp_order_id")),
            ):
                if cid == getattr(ctx, attr) and self.is_order_fully_filled(cid):
                    self._diagnostics[diag_key] += 1
                    setattr(ctx, attr, None)
                    self._order_to_tradable_idx.pop(cid, None)
                    for other in others:
                        self.safe_cancel_order(getattr(ctx, other))
                    return

    def on_order_accepted(self, event: OrderAccepted, *, precomp: PrecomputedTapeState) -> None:
        cid = event.client_order_id
        idx = self._order_to_tradable_idx.get(cid)
        if idx is None:
            return
        ctx = self._lifecycles[idx].ctx
        if ctx.state is LifecycleState.OPEN_PROTECTED and cid in (
            ctx.sl_order_id,
            ctx.tp_order_id,
            ctx.trail_order_id,
        ):
            expected_qty = (
                ctx.protected_qty
                if (ctx.scale_out_done and ctx.protected_qty > 0.0)
                else ctx.filled_qty
            )
            ord_obj = self._host.cache.order(cid)
            qty_mismatch = (
                ord_obj is not None
                and abs(float(ord_obj.quantity.as_double()) - expected_qty) > _QTY_EPS
            )
            if abs(expected_qty - ctx.protected_qty) > _QTY_EPS or qty_mismatch:
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)

    def handle_terminal_nonfill(
        self,
        cid: ClientOrderId,
        inst_id: InstrumentId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        idx = self.resolve_tradable_idx(cid, inst_id)
        self._canceling_oco_siblings.pop(cid, None)
        self._order_to_tradable_idx.pop(cid, None)
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        sl_cid = lfsm.ctx.sl_order_id
        tp_cid = lfsm.ctx.tp_order_id
        trail_cid = lfsm.ctx.trail_order_id
        is_flat = abs(float(self._host.portfolio.net_position(iid))) <= _QTY_EPS
        outcome = lfsm.on_order_terminated_unfilled(cid, is_position_flat=is_flat)
        match outcome:
            case UnfilledTerminationOutcome.NONE:
                pass
            case UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN:
                self.safe_cancel_order(sl_cid)
                self.safe_cancel_order(tp_cid)
                self.safe_cancel_order(trail_cid)
            case UnfilledTerminationOutcome.CANCEL_OCO_SIBLING:
                self.safe_cancel_order(lfsm.ctx.entry_order_id)
            case (
                UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
                | UnfilledTerminationOutcome.RECOVER_OPEN_POSITION
                | UnfilledTerminationOutcome.RECOVER_SCALE_OUT
            ):
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)
            case UnfilledTerminationOutcome.RECOVER_FLAT_POSITION:
                self.handle_position_flat(
                    idx, int(self._host.clock.timestamp_ns()), precomp, is_live
                )
