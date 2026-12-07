"""Mode A discrete-trade OMS execution, dynamic targets, scale-out, and fill protection."""

from __future__ import annotations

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
    PriceRule,
    PriceRuleKind,
    ScaleOutSpec,
    SizeKind,
    StopAnchor,
    StopLossSpec,
    Strategy,
    StrategyPlan,
)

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


class _ModeAExecutor:
    """Executes Mode A entries, exits, dynamic targets, scale-out, and fill protection."""

    __slots__ = (
        "_diagnostics",
        "_has_dynamic_tp_or_scaleout",
        "_host",
        "_inst_id_to_tradable_idx",
        "_lifecycles",
        "_long_sl_slot",
        "_long_sl_spec",
        "_long_tp_rule",
        "_long_tp_slot",
        "_order_to_tradable_idx",
        "_plan",
        "_scale_out_spec",
        "_short_sl_slot",
        "_short_sl_spec",
        "_short_tp_rule",
        "_short_tp_slot",
        "_so_long_be_slot",
        "_so_long_runner_rule",
        "_so_long_runner_slot",
        "_so_long_t1_rule",
        "_so_long_t1_slot",
        "_so_short_be_slot",
        "_so_short_runner_rule",
        "_so_short_runner_slot",
        "_so_short_t1_rule",
        "_so_short_t1_slot",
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
        self._diagnostics = diagnostics

        shared_sl = spec.stop_loss_spec
        self._long_sl_spec: StopLossSpec | None = (
            shared_sl if shared_sl is not None else spec.long_stop_loss_spec
        )
        self._short_sl_spec: StopLossSpec | None = (
            shared_sl if shared_sl is not None else spec.short_stop_loss_spec
        )
        self._long_sl_slot: int | None = (
            plan.stop_loss_slot if shared_sl is not None else plan.stop_loss_long_slot
        )
        self._short_sl_slot: int | None = (
            plan.stop_loss_slot if shared_sl is not None else plan.stop_loss_short_slot
        )

        shared_tp = spec.take_profit_rule
        self._tp_dynamic: bool = spec.take_profit_dynamic
        self._long_tp_rule: PriceRule | None = (
            shared_tp if shared_tp is not None else spec.long_take_profit_rule
        )
        self._short_tp_rule: PriceRule | None = (
            shared_tp if shared_tp is not None else spec.short_take_profit_rule
        )
        self._long_tp_slot: int | None = (
            plan.take_profit_slot if shared_tp is not None else plan.take_profit_long_slot
        )
        self._short_tp_slot: int | None = (
            plan.take_profit_slot if shared_tp is not None else plan.take_profit_short_slot
        )

        so = spec.scale_out_spec
        self._scale_out_spec: ScaleOutSpec | None = so
        self._so_long_t1_rule: PriceRule | None = (
            (so.target if so.target is not None else so.long_target) if so is not None else None
        )
        self._so_short_t1_rule: PriceRule | None = (
            (so.target if so.target is not None else so.short_target) if so is not None else None
        )
        self._so_long_t1_slot: int | None = (
            plan.scale_out_target_slot
            if plan.scale_out_target_slot is not None
            else plan.scale_out_long_target_slot
        )
        self._so_short_t1_slot: int | None = (
            plan.scale_out_target_slot
            if plan.scale_out_target_slot is not None
            else plan.scale_out_short_target_slot
        )
        self._so_long_be_slot: int | None = (
            plan.scale_out_be_trigger_slot
            if plan.scale_out_be_trigger_slot is not None
            else plan.scale_out_long_be_trigger_slot
        )
        self._so_short_be_slot: int | None = (
            plan.scale_out_be_trigger_slot
            if plan.scale_out_be_trigger_slot is not None
            else plan.scale_out_short_be_trigger_slot
        )
        self._so_long_runner_rule: PriceRule | None = (
            (so.runner_target if so.runner_target is not None else so.long_runner_target)
            if so is not None
            else None
        )
        self._so_short_runner_rule: PriceRule | None = (
            (so.runner_target if so.runner_target is not None else so.short_runner_target)
            if so is not None
            else None
        )
        self._so_long_runner_slot: int | None = (
            plan.scale_out_runner_target_slot
            if plan.scale_out_runner_target_slot is not None
            else plan.scale_out_long_runner_target_slot
        )
        self._so_short_runner_slot: int | None = (
            plan.scale_out_runner_target_slot
            if plan.scale_out_runner_target_slot is not None
            else plan.scale_out_short_runner_target_slot
        )

        has_any_tp = self._long_tp_rule is not None or self._short_tp_rule is not None
        self._has_dynamic_tp_or_scaleout = bool((self._tp_dynamic and has_any_tp) or so is not None)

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

    def _make_contingent_limit(
        self,
        *,
        iid: InstrumentId,
        cid: ClientOrderId,
        side: OrderSide,
        quantity: Quantity,
        price: Price,
        tif: TimeInForce,
        post_only: bool,
        reduce_only: bool,
        now_ns: int,
        contingency_type: ContingencyType | None,
        order_list_id: Any,
        expire_time: int | None = None,
        linked_order_ids: list[ClientOrderId] | None = None,
        parent_order_id: ClientOrderId | None = None,
    ) -> LimitOrder:
        assert self._host.trader_id is not None
        return LimitOrder(
            trader_id=self._host.trader_id,
            strategy_id=self._host.strategy_id,
            instrument_id=iid,
            client_order_id=cid,
            order_side=side,
            quantity=quantity,
            price=price,
            time_in_force=tif,
            post_only=post_only,
            reduce_only=reduce_only,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=now_ns,
            expire_time=expire_time,
            contingency_type=contingency_type,
            order_list_id=order_list_id,
            linked_order_ids=linked_order_ids,
            parent_order_id=parent_order_id,
        )

    def _make_contingent_stop(
        self,
        *,
        iid: InstrumentId,
        cid: ClientOrderId,
        side: OrderSide,
        quantity: Quantity,
        trigger_price: Price,
        tif: TimeInForce,
        reduce_only: bool,
        now_ns: int,
        contingency_type: ContingencyType | None,
        order_list_id: Any,
        expire_time: int | None = None,
        linked_order_ids: list[ClientOrderId] | None = None,
        parent_order_id: ClientOrderId | None = None,
    ) -> StopMarketOrder:
        assert self._host.trader_id is not None
        return StopMarketOrder(
            trader_id=self._host.trader_id,
            strategy_id=self._host.strategy_id,
            instrument_id=iid,
            client_order_id=cid,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            trigger_type=TriggerType.DEFAULT,
            time_in_force=tif,
            reduce_only=reduce_only,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=now_ns,
            expire_time=expire_time,
            contingency_type=contingency_type,
            order_list_id=order_list_id,
            linked_order_ids=linked_order_ids,
            parent_order_id=parent_order_id,
        )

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
        order_fn = getattr(self._host.cache, "order", None)
        if callable(order_fn):
            ord_obj = order_fn(cid)
            if ord_obj is not None:
                q_same = quantity is None or ord_obj.quantity == quantity
                p_same = price is None or getattr(ord_obj, "price", None) == price
                tp_same = (
                    trigger_price is None
                    or getattr(ord_obj, "trigger_price", None) == trigger_price
                )
                if q_same and p_same and tp_same:
                    return False
        kwargs: dict[str, Any] = {}
        if quantity is not None:
            kwargs["quantity"] = quantity
        if price is not None:
            kwargs["price"] = price
        if trigger_price is not None:
            kwargs["trigger_price"] = trigger_price
        if not kwargs:
            return False
        self._host.modify_order(cid, **kwargs)
        return True

    def cancel_lifecycle_orders(self, ctx: LifecycleContext) -> None:
        for cid in (
            ctx.entry_order_id,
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
            case LifecycleActionKind.CLOSE_SIGNAL:
                self._diagnostics["signal_exits"] += 1
                self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
            case LifecycleActionKind.CLOSE_MAX_HOLD:
                self._diagnostics["max_hold_exits"] += 1
                self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
            case LifecycleActionKind.CLOSE_SESSION_FLATTEN:
                self._diagnostics["session_flattens"] += 1
                self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
            case LifecycleActionKind.REVERSE_POSITION:
                self._diagnostics["signal_exits"] += 1
                self.close_position(
                    idx, reverse_to=decision.target_side, precomp=precomp, is_live=is_live
                )

    def _try_single_asset_flat_entry(
        self,
        *,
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
        if long_en and short_en:
            self._diagnostics["conflict_skips"] += 1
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
        self.submit_entry(
            idx=0,
            side=OrderSide.BUY if long_en else OrderSide.SELL,
            ts_event=ts_event,
            precomp=precomp,
            is_live=is_live,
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
                if lfsm0.ctx.state is LifecycleState.FLAT_LOCKOUT:
                    if lfsm0.ctx.lockout_side is OrderSide.BUY:
                        long_en = False
                    elif lfsm0.ctx.lockout_side is OrderSide.SELL:
                        short_en = False
                    else:
                        return
                self._try_single_asset_flat_entry(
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
        candidates: list[tuple[float, str, int, OrderSide]] = []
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
            if st is LifecycleState.FLAT_LOCKOUT:
                if lf_ctx.lockout_side is OrderSide.BUY:
                    long_en = False
                elif lf_ctx.lockout_side is OrderSide.SELL:
                    short_en = False
                else:
                    continue

            if long_en and short_en:
                self._diagnostics["conflict_skips"] += 1
                continue
            if not long_en and not short_en:
                continue

            side = OrderSide.BUY if long_en else OrderSide.SELL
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
        for _, _, idx, side in candidates:
            if max_slots is not None:
                occupied = sum(1 for lf in lifecycles if lf.occupies_slot)
                if occupied >= max_slots:
                    break
            self.submit_entry(
                idx=idx, side=side, ts_event=ts_event, precomp=precomp, is_live=is_live
            )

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
    ) -> tuple[bool, float]:
        if rule is None:
            return False, _NAN
        px = _resolve_target_price_unrestricted(
            rule.kind, self._read_float(precomp, slot, idx), side, avg_entry_px
        )
        if not _isfinite(px) or px <= 0.0:
            return False, _NAN
        hit = (close_px >= px) if side is OrderSide.BUY else (close_px <= px)
        return hit, px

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

        # 1. Dynamic take_profit(..., dynamic=True)
        if self._tp_dynamic:
            tp_rule = self._long_tp_rule if is_long else self._short_tp_rule
            if tp_rule is not None:
                tp_slot = self._long_tp_slot if is_long else self._short_tp_slot
                tp_raw = self._read_float(precomp, tp_slot, idx)
                tp_px = _resolve_target_price_unrestricted(
                    tp_rule.kind, tp_raw, ctx.side, ctx.avg_entry_px
                )
                if _isfinite(tp_px) and tp_px > 0.0:
                    if (close_px >= tp_px) if is_long else (close_px <= tp_px):
                        self._diagnostics["tp_hits"] += 1
                        self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
                        return
                    ctx.frozen_risk.tp_val = tp_raw
                    if ctx.tp_order_id is not None and self._host.cache.is_order_open(
                        ctx.tp_order_id
                    ):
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
        t1_rule = self._so_long_t1_rule if is_long else self._so_short_t1_rule
        t1_slot = self._so_long_t1_slot if is_long else self._so_short_t1_slot
        if not ctx.scale_out_done and ctx.scale_out_order_id is None and t1_rule is not None:
            hit_t1, _ = self._eval_target_hit(
                t1_rule, t1_slot, idx, ctx.side, ctx.avg_entry_px, close_px, precomp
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
            be_slot = self._so_long_be_slot if is_long else self._so_short_be_slot
            if be_slot is not None:
                be_val = self._read_float(precomp, be_slot, idx)
                be_triggered = (
                    _isfinite(be_val)
                    and be_val > 0.0
                    and ((close_px >= be_val) if is_long else (close_px <= be_val))
                )
            else:
                be_triggered = ctx.scale_out_done

            if be_triggered:
                be_px = (
                    ctx.avg_entry_px + so.be_offset if is_long else ctx.avg_entry_px - so.be_offset
                )
                if _isfinite(be_px) and be_px > 0.0:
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
                            be_sl = self._host.order_factory.stop_market(
                                instrument_id=iid,
                                order_side=exit_side,
                                quantity=cur_rem_obj,
                                trigger_price=inst.make_price(be_px),
                                reduce_only=True,
                            )
                            ctx.sl_order_id = be_sl.client_order_id
                            ctx.protected_qty = cur_rem_f
                            self._order_to_tradable_idx[be_sl.client_order_id] = idx
                            self._host.submit_order(be_sl)

        # Leg 2 runner target
        runner_rule = self._so_long_runner_rule if is_long else self._so_short_runner_rule
        runner_slot = self._so_long_runner_slot if is_long else self._so_short_runner_slot
        if ctx.scale_out_done and runner_rule is not None:
            hit_runner, _ = self._eval_target_hit(
                runner_rule, runner_slot, idx, ctx.side, ctx.avg_entry_px, close_px, precomp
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
        is_long = side is OrderSide.BUY
        sl_spec = self._long_sl_spec if is_long else self._short_sl_spec
        sl_slot = self._long_sl_slot if is_long else self._short_sl_slot
        tp_rule = self._long_tp_rule if is_long else self._short_tp_rule
        tp_slot = self._long_tp_slot if is_long else self._short_tp_slot
        tr_rule: PriceRule | None = self._spec.trailing_stop_rule
        return FrozenRiskSpec(
            sl_anchor=sl_spec.sl_anchor if sl_spec is not None else StopAnchor.FILL_PRICE,
            sl_kind=sl_spec.rule.kind if sl_spec is not None else None,
            sl_val=self._read_float(precomp, sl_slot, idx) if sl_spec is not None else _NAN,
            tp_kind=tp_rule.kind if tp_rule is not None else None,
            tp_val=self._read_float(precomp, tp_slot, idx) if tp_rule is not None else _NAN,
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
    ) -> Quantity | None:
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
            return None

        unit_not = _unit_notional(meta, entry_ref_px)
        if not _isfinite(unit_not) or unit_not <= 0.0:
            return None

        gross_now = self._valuation.current_gross_notional(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
        )
        rem_gross = max(0.0, equity * size_spec.max_gross - gross_now)
        if rem_gross <= 0.0:
            return None

        match size_spec.kind:
            case SizeKind.PCT_EQUITY:
                pct = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(pct) or pct <= 0.0:
                    return None
                raw_qty = min(equity * pct, rem_gross) / unit_not

            case SizeKind.QTY:
                fixed_qty = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(fixed_qty) or fixed_qty <= 0.0:
                    return None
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
                    return None
                stop_dist = abs(entry_ref_px - sl_px)
                if stop_dist <= 0.0:
                    return None
                loss_per_unit = (
                    meta.multiplier * stop_dist / (entry_ref_px * sl_px)
                    if meta.is_inverse
                    else stop_dist * meta.multiplier
                )
                if loss_per_unit <= 0.0:
                    return None
                raw_qty = min((equity * risk_pct) / loss_per_unit, rem_gross / unit_not)

        qty_f, qty_obj = _quantize_qty_down(meta, raw_qty)
        if qty_obj is None or not _meets_min_limits(meta, qty_f, entry_ref_px):
            self._diagnostics["dust_skips"] += 1
            return None
        return qty_obj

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
        rule = self._spec.long_rule if side is OrderSide.BUY else self._spec.short_rule
        if rule is None:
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

        order_spec = rule.order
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
                return
            entry_ref_px = float(inst.make_price(raw_ord_px).as_double())

        frozen = self._capture_frozen_risk(idx, side, precomp)

        sl_f = (
            _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
            if frozen.sl_kind is not None
            else _NAN
        )
        if frozen.sl_kind is not None and not _isfinite(sl_f):
            return
        tp_f = (
            _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
            if frozen.tp_kind is not None
            else _NAN
        )
        if frozen.tp_kind is not None and not _isfinite(tp_f):
            return
        if frozen.trail_kind is not None and (
            not _isfinite(frozen.trail_val) or frozen.trail_val <= 0.0
        ):
            return

        qty_obj = self._compute_qty(
            idx=idx,
            meta=meta,
            entry_ref_px=entry_ref_px,
            sl_px=sl_f,
            precomp=precomp,
            is_live=is_live,
        )
        if qty_obj is None:
            return
        self._valuation.invalidate_step_equity()

        deadline_ns: int | None = None
        tif = TimeInForce.GTC
        if order_spec.expire is not None and order_spec.expire.kind is DurationKind.WALL:
            assert order_spec.expire.nanoseconds is not None
            deadline_ns = int(self._host.clock.timestamp_ns()) + order_spec.expire.nanoseconds
            tif = TimeInForce.GTD

        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE and (
            frozen.sl_kind is not None or frozen.tp_kind is not None
        ):
            self._submit_contingent_bracket_or_oto(
                idx=idx,
                lfsm=lfsm,
                iid=iid,
                inst=inst,
                side=side,
                order_spec=order_spec,
                entry_ref_px=entry_ref_px,
                qty_obj=qty_obj,
                tif=tif,
                deadline_ns=deadline_ns,
                ts_event=ts_event,
                frozen=frozen,
                sl_f=sl_f,
                tp_f=tp_f,
            )
            return

        match order_spec.kind:
            case OrderKind.MARKET:
                entry_order = self._host.order_factory.market(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                )
            case OrderKind.LIMIT:
                entry_order = self._host.order_factory.limit(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    price=inst.make_price(entry_ref_px),
                    time_in_force=tif,
                    expire_time=deadline_ns,
                    post_only=order_spec.post_only,
                )
            case OrderKind.STOP:
                entry_order = self._host.order_factory.stop_market(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    trigger_price=inst.make_price(entry_ref_px),
                    time_in_force=tif,
                    expire_time=deadline_ns,
                )

        entry_cid = entry_order.client_order_id
        self._order_to_tradable_idx[entry_cid] = idx
        lfsm.begin_entry(
            side=side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=deadline_ns,
            frozen_risk=frozen,
        )
        self._host.submit_order(entry_order)

    def _submit_contingent_bracket_or_oto(
        self,
        *,
        idx: int,
        lfsm: LifecycleFSM,
        iid: InstrumentId,
        inst: Any,
        side: OrderSide,
        order_spec: Any,
        entry_ref_px: float,
        qty_obj: Quantity,
        tif: TimeInForce,
        deadline_ns: int | None,
        ts_event: int,
        frozen: FrozenRiskSpec,
        sl_f: float,
        tp_f: float,
    ) -> None:
        sl_px_obj = inst.make_price(sl_f) if frozen.sl_kind is not None else None
        tp_px_obj = inst.make_price(tp_f) if frozen.tp_kind is not None else None
        factory = self._host.order_factory
        entry_cid = factory.generate_client_order_id()
        sl_cid = factory.generate_client_order_id() if sl_px_obj is not None else None
        tp_cid = factory.generate_client_order_id() if tp_px_obj is not None else None
        entry_type = (
            OrderType.LIMIT if order_spec.kind is OrderKind.LIMIT else OrderType.STOP_MARKET
        )
        entry_px = inst.make_price(entry_ref_px) if entry_type is OrderType.LIMIT else None
        entry_trig = inst.make_price(entry_ref_px) if entry_type is OrderType.STOP_MARKET else None

        if sl_px_obj is not None and tp_px_obj is not None:
            contingent_orders: list[Any] = list(
                factory.bracket(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    entry_order_type=entry_type,
                    entry_price=entry_px,
                    entry_trigger_price=entry_trig,
                    expire_time=deadline_ns,
                    time_in_force=tif,
                    entry_post_only=order_spec.post_only,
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
        else:
            child_cid = sl_cid if sl_cid is not None else tp_cid
            assert child_cid is not None
            ol_id = factory.generate_order_list_id()
            now_ns = int(self._host.clock.timestamp_ns())
            exit_side = OrderSide.SELL if side is OrderSide.BUY else OrderSide.BUY

            if entry_type is OrderType.LIMIT:
                assert entry_px is not None
                oto_entry: Any = self._make_contingent_limit(
                    iid=iid,
                    cid=entry_cid,
                    side=side,
                    quantity=qty_obj,
                    price=entry_px,
                    tif=tif,
                    post_only=order_spec.post_only,
                    reduce_only=False,
                    now_ns=now_ns,
                    expire_time=deadline_ns,
                    contingency_type=ContingencyType.OTO,
                    order_list_id=ol_id,
                    linked_order_ids=[child_cid],
                )
            else:
                assert entry_trig is not None
                oto_entry = self._make_contingent_stop(
                    iid=iid,
                    cid=entry_cid,
                    side=side,
                    quantity=qty_obj,
                    trigger_price=entry_trig,
                    tif=tif,
                    reduce_only=False,
                    now_ns=now_ns,
                    expire_time=deadline_ns,
                    contingency_type=ContingencyType.OTO,
                    order_list_id=ol_id,
                    linked_order_ids=[child_cid],
                )

            if sl_px_obj is not None:
                oto_child: Any = self._make_contingent_stop(
                    iid=iid,
                    cid=child_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px_obj,
                    tif=TimeInForce.GTC,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.NO_CONTINGENCY,
                    order_list_id=ol_id,
                    parent_order_id=entry_cid,
                )
            else:
                assert tp_px_obj is not None
                oto_child = self._make_contingent_limit(
                    iid=iid,
                    cid=child_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    price=tp_px_obj,
                    tif=TimeInForce.GTC,
                    post_only=False,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.NO_CONTINGENCY,
                    order_list_id=ol_id,
                    parent_order_id=entry_cid,
                )
            contingent_orders = [oto_entry, oto_child]

        for cid in (entry_cid, sl_cid, tp_cid):
            if cid is not None:
                self._order_to_tradable_idx[cid] = idx

        lfsm.begin_entry(
            side=side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=deadline_ns,
            frozen_risk=frozen,
            sl_order_id=sl_cid,
            tp_order_id=tp_cid,
        )
        self._host.submit_order_list(contingent_orders)

    def _effective_be_price(self, ctx: LifecycleContext) -> float:
        if _isfinite(ctx.be_price) and ctx.be_price > 0.0:
            return ctx.be_price
        so = self._spec.scale_out_spec
        if so is not None and ctx.side is not None and _isfinite(ctx.avg_entry_px):
            be_px = (
                ctx.avg_entry_px + so.be_offset
                if ctx.side is OrderSide.BUY
                else ctx.avg_entry_px - so.be_offset
            )
            if _isfinite(be_px) and be_px > 0.0:
                return be_px
        return _NAN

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
            resized_limit = False
            be_px_f = self._effective_be_price(ctx) if ctx.be_moved else _NAN
            be_px_obj = inst.make_price(be_px_f) if _isfinite(be_px_f) else None
            if ctx.sl_order_id is not None and self._host.cache.is_order_open(ctx.sl_order_id):
                self.safe_modify_order(ctx.sl_order_id, quantity=qty_obj, trigger_price=be_px_obj)
                resized_limit = True
            if ctx.tp_order_id is not None and self._host.cache.is_order_open(ctx.tp_order_id):
                self.safe_modify_order(ctx.tp_order_id, quantity=qty_obj)
                resized_limit = True
            if resized_limit:
                ctx.protected_qty = qty_f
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
                resized_any = False
                if ctx.sl_order_id is not None and self._host.cache.is_order_open(ctx.sl_order_id):
                    self.safe_modify_order(ctx.sl_order_id, quantity=qty_obj, trigger_price=sl_px)
                    resized_any = True
                if ctx.tp_order_id is not None and self._host.cache.is_order_open(ctx.tp_order_id):
                    self.safe_modify_order(ctx.tp_order_id, quantity=qty_obj, price=tp_px)
                    resized_any = True
                if resized_any:
                    ctx.protected_qty = qty_f
            elif sl_px is not None and tp_px is not None:
                factory = self._host.order_factory
                sl_cid = factory.generate_client_order_id()
                tp_cid = factory.generate_client_order_id()
                ol_id = factory.generate_order_list_id()
                now_ns = int(self._host.clock.timestamp_ns())
                sl_ord = self._make_contingent_stop(
                    iid=iid,
                    cid=sl_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px,
                    tif=TimeInForce.GTC,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[tp_cid],
                )
                tp_ord = self._make_contingent_limit(
                    iid=iid,
                    cid=tp_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    price=tp_px,
                    tif=TimeInForce.GTC,
                    post_only=False,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[sl_cid],
                )
                ctx.sl_order_id = sl_cid
                ctx.tp_order_id = tp_cid
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[sl_cid] = idx
                self._order_to_tradable_idx[tp_cid] = idx
                self._host.submit_order_list([sl_ord, tp_ord])
            elif sl_px is not None:
                sl_only = self._host.order_factory.stop_market(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px,
                    reduce_only=True,
                )
                ctx.sl_order_id = sl_only.client_order_id
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[sl_only.client_order_id] = idx
                self._host.submit_order(sl_only)
            elif tp_px is not None:
                tp_only = self._host.order_factory.limit(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    price=tp_px,
                    post_only=False,
                    reduce_only=True,
                )
                ctx.tp_order_id = tp_only.client_order_id
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[tp_only.client_order_id] = idx
                self._host.submit_order(tp_only)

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
                match frozen.trail_kind:
                    case PriceRuleKind.PCT:
                        offset_dec = Decimal(f"{frozen.trail_val * 10_000.0:.6f}")
                        offset_type = TrailingOffsetType.BASIS_POINTS
                        trig_f = (
                            ref_px * (1.0 - frozen.trail_val)
                            if ctx.side is OrderSide.BUY
                            else ref_px * (1.0 + frozen.trail_val)
                        )
                    case PriceRuleKind.OFFSET:
                        trig_px_step = inst.make_price(frozen.trail_val)
                        offset_dec = Decimal(str(trig_px_step))
                        offset_type = TrailingOffsetType.PRICE
                        trig_f = (
                            ref_px - frozen.trail_val
                            if ctx.side is OrderSide.BUY
                            else ref_px + frozen.trail_val
                        )
                    case PriceRuleKind.AT:
                        return

                if _isfinite(trig_f) and trig_f > 0.0:
                    trail_ord = self._host.order_factory.trailing_stop_market(
                        instrument_id=iid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        trailing_offset=offset_dec,
                        trailing_offset_type=offset_type,
                        trigger_price=inst.make_price(trig_f),
                        reduce_only=True,
                    )
                    ctx.trail_order_id = trail_ord.client_order_id
                    ctx.protected_qty = qty_f
                    self._order_to_tradable_idx[trail_ord.client_order_id] = idx
                    self._host.submit_order(trail_ord)

    # --- Event Routing ---

    def on_order_filled(self, event: OrderFilled, *, precomp: PrecomputedTapeState) -> None:
        cid = event.client_order_id
        idx = self.resolve_tradable_idx(cid, event.instrument_id)
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx

        if cid == ctx.entry_order_id:
            ord_obj = self._host.cache.order(cid)
            leaves = float(ord_obj.leaves_qty.as_double()) if ord_obj is not None else 0.0
            lfsm.on_entry_fill(
                fill_qty=float(event.last_qty.as_double()),
                fill_px=float(event.last_px.as_double()),
                leaves_qty=leaves,
                ts_event=int(event.ts_event),
            )
            is_market_sweep = (
                ord_obj is not None and ord_obj.order_type is OrderType.MARKET and leaves > _QTY_EPS
            )
            if not is_market_sweep:
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)
        elif cid == ctx.scale_out_order_id and self.is_order_fully_filled(cid):
            ctx.scale_out_order_id = None
        elif cid == ctx.sl_order_id and self.is_order_fully_filled(cid):
            self._diagnostics["stop_hits"] += 1
            ctx.sl_order_id = None
            self.safe_cancel_order(ctx.tp_order_id)
            self.safe_cancel_order(ctx.trail_order_id)
        elif cid == ctx.tp_order_id and self.is_order_fully_filled(cid):
            self._diagnostics["tp_hits"] += 1
            ctx.tp_order_id = None
            self.safe_cancel_order(ctx.sl_order_id)
            self.safe_cancel_order(ctx.trail_order_id)
        elif cid == ctx.trail_order_id and self.is_order_fully_filled(cid):
            self._diagnostics["trail_hits"] += 1
            ctx.trail_order_id = None
            self.safe_cancel_order(ctx.sl_order_id)
            self.safe_cancel_order(ctx.tp_order_id)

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
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        sl_cid = lfsm.ctx.sl_order_id
        tp_cid = lfsm.ctx.tp_order_id
        is_flat = abs(float(self._host.portfolio.net_position(iid))) <= _QTY_EPS
        outcome = lfsm.on_order_terminated_unfilled(cid, is_position_flat=is_flat)
        match outcome:
            case UnfilledTerminationOutcome.NONE:
                pass
            case UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN:
                self.safe_cancel_order(sl_cid)
                self.safe_cancel_order(tp_cid)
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
