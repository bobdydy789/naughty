"""Mode A discrete-trade OMS execution, dynamic targets, scale-out, and fill protection."""

from dataclasses import dataclass
from enum import StrEnum
from math import fmax as _fmax
from math import fmin as _fmin
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any, Final, Protocol, TypeGuard, assert_never
lazy from decimal import Decimal

lazy from nautilus_trader.core import UUID4
lazy from nautilus_trader.model import (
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
    TimeInForce,
    TraderId,
    TrailingOffsetType,
    TriggerType,
)

from naughty.compiler._primitives import (
    _QTY_EPS,
    _build_reduce_only_market,
    _compute_sl_price,
    _compute_tp_price,
    _eval_entry_order_price,
    _InstMeta,
    _meets_min_limits,
    _OmsHostBase,
    _quantize_qty_down,
    _safe_cancel_order,
    _to_qty_decimal,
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
from naughty.compiler.oms_ladder import _LongLimitLadder
lazy from naughty.compiler.invariants import (
    check_mode_a_entry_notional,
    check_mode_a_lifecycle_invariant,
    check_mode_a_risk_prices,
    check_mode_a_slot_cap,
    check_mode_a_transition,
    check_oco_entry_pair,
    check_order_invariants,
)
lazy from naughty.compiler.precompute import PrecomputedTapeState
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.compiler.valuation import _PortfolioValuation
lazy from naughty.strategy import (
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
lazy from naughty.strategy.specs import EntryConflictPolicy, _pick_directional


class _StrategyOmsHost(_OmsHostBase, Protocol):
    @property
    def trader_id(self) -> TraderId | None: ...

    def submit_order_list(self, order_list: Any) -> None: ...
    def modify_order(
        self,
        client_order_id: ClientOrderId,
        quantity: Quantity | None = ...,
        price: Price | None = ...,
        trigger_price: Price | None = ...,
    ) -> None: ...
    def naughty_can_open_positions(self) -> bool: ...
    def naughty_risk_max_gross(self) -> float | None: ...
    def naughty_check_new_order(
        self,
        symbol: str,
        *,
        order_notional: float,
        current_gross_notional: float,
        equity: float,
        is_reduce_only: bool = False,
    ) -> bool: ...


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
    sl_dynamic: bool
    tp_rule: PriceRule | None
    tp_slot: int | None
    so_t1_rule: PriceRule | None
    so_t1_slot: int | None
    so_be_slot: int | None
    so_runner_rule: PriceRule | None
    so_runner_slot: int | None


class ProtectionSlot(StrEnum):
    """Typed resting protection order slots on ``LifecycleContext``."""

    STOP_LOSS = "sl_order_id"
    TAKE_PROFIT = "tp_order_id"
    TRAILING_STOP = "trail_order_id"


_PROTECTION_DIAG_KEY: Final[frozendict[ProtectionSlot, str]] = frozendict(
    {
        ProtectionSlot.STOP_LOSS: "stop_hits",
        ProtectionSlot.TAKE_PROFIT: "tp_hits",
        ProtectionSlot.TRAILING_STOP: "trail_hits",
    }
)


def _opposite_side(side: OrderSide) -> OrderSide:
    return OrderSide.SELL if side is OrderSide.BUY else OrderSide.BUY


def _get_protection_id(ctx: LifecycleContext, slot: ProtectionSlot) -> ClientOrderId | None:
    match slot:
        case ProtectionSlot.STOP_LOSS:
            return ctx.sl_order_id
        case ProtectionSlot.TAKE_PROFIT:
            return ctx.tp_order_id
        case ProtectionSlot.TRAILING_STOP:
            return ctx.trail_order_id
        case _ as unreachable:
            assert_never(unreachable)


def _set_protection_id(
    ctx: LifecycleContext, slot: ProtectionSlot, cid: ClientOrderId | None
) -> None:
    match slot:
        case ProtectionSlot.STOP_LOSS:
            ctx.sl_order_id = cid
        case ProtectionSlot.TAKE_PROFIT:
            ctx.tp_order_id = cid
        case ProtectionSlot.TRAILING_STOP:
            ctx.trail_order_id = cid
        case _ as unreachable:
            assert_never(unreachable)


_CLOSE_DIAG_KEY: Final[frozendict[LifecycleActionKind, str]] = frozendict(
    {
        LifecycleActionKind.CLOSE_MAX_HOLD: "max_hold_exits",
        LifecycleActionKind.CLOSE_SESSION_FLATTEN: "session_flattens",
    }
)


def _build_side_risk(spec: Strategy, plan: StrategyPlan, *, is_long: bool) -> _SideRiskBindings:
    def pick[T](shared: T | None, long_v: T | None, short_v: T | None) -> T | None:
        return _pick_directional(shared, long_v, short_v, is_long)

    sl_spec = pick(spec.stop_loss_spec, spec.long_stop_loss_spec, spec.short_stop_loss_spec)
    so = spec.scale_out_spec
    return _SideRiskBindings(
        sl_spec=sl_spec,
        sl_slot=pick(plan.stop_loss_slot, plan.stop_loss_long_slot, plan.stop_loss_short_slot),
        sl_dynamic=sl_spec is not None and sl_spec.dynamic,
        tp_rule=pick(
            spec.take_profit_rule, spec.long_take_profit_rule, spec.short_take_profit_rule
        ),
        tp_slot=pick(
            plan.take_profit_slot, plan.take_profit_long_slot, plan.take_profit_short_slot
        ),
        so_t1_rule=pick(so.target, so.long_target, so.short_target) if so else None,
        so_t1_slot=pick(
            plan.scale_out_target_slot,
            plan.scale_out_long_target_slot,
            plan.scale_out_short_target_slot,
        ),
        so_be_slot=pick(
            plan.scale_out_be_trigger_slot,
            plan.scale_out_long_be_trigger_slot,
            plan.scale_out_short_be_trigger_slot,
        ),
        so_runner_rule=(
            pick(so.runner_target, so.long_runner_target, so.short_runner_target) if so else None
        ),
        so_runner_slot=pick(
            plan.scale_out_runner_target_slot,
            plan.scale_out_long_runner_target_slot,
            plan.scale_out_short_runner_target_slot,
        ),
    )


class _ModeAExecutor:
    """Executes Mode A entries, exits, dynamic targets, scale-out, and fill protection."""

    __slots__ = (
        "_canceling_oco_siblings",
        "_canceling_partial_entries",
        "_diagnostics",
        "_has_dynamic_limit",
        "_has_dynamic_risk",
        "_host",
        "_inst_id_to_tradable_idx",
        "_ladder",
        "_lifecycles",
        "_long_risk",
        "_order_to_tradable_idx",
        "_pending_modify_req",
        "_plan",
        "_scale_out_spec",
        "_short_risk",
        "_spec",
        "_stray_flatten_cids",
        "_stray_flatten_retry_idxs",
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
        self._ladder: _LongLimitLadder | None = (
            _LongLimitLadder(self, len(plan.long_limit_slots)) if plan.long_limit_slots else None
        )
        self._tradable_symbols = tradable_symbols
        self._tradable_inst_ids = tradable_inst_ids
        self._tradable_inst_id_strs = tradable_inst_id_strs
        self._inst_id_to_tradable_idx = inst_id_to_tradable_idx
        self._order_to_tradable_idx = order_to_tradable_idx
        self._canceling_oco_siblings: dict[ClientOrderId, int] = {}
        self._canceling_partial_entries: dict[ClientOrderId, int] = {}
        self._stray_flatten_cids: dict[ClientOrderId, int] = {}
        self._stray_flatten_retry_idxs: set[int] = set()
        self._pending_modify_req: dict[
            ClientOrderId, tuple[Quantity | None, Price | None, Price | None]
        ] = {}
        self._diagnostics = diagnostics
        self._long_risk = _build_side_risk(spec, plan, is_long=True)
        self._short_risk = _build_side_risk(spec, plan, is_long=False)
        self._tp_dynamic: bool = spec.take_profit_dynamic
        self._scale_out_spec: ScaleOutSpec | None = spec.scale_out_spec
        has_any_tp = self._long_risk.tp_rule is not None or self._short_risk.tp_rule is not None
        self._has_dynamic_risk = bool(
            (self._tp_dynamic and has_any_tp)
            or self._long_risk.sl_dynamic
            or self._short_risk.sl_dynamic
            or self._scale_out_spec is not None
        )
        self._has_dynamic_limit = bool(
            (spec.long_rule is not None and spec.long_rule.order.dynamic)
            or (spec.short_rule is not None and spec.short_rule.order.dynamic)
        )

    def reset(self) -> None:
        """Reset transient runtime tracking state between strategy runs."""
        self._canceling_oco_siblings.clear()
        self._canceling_partial_entries.clear()
        self._stray_flatten_cids.clear()
        self._stray_flatten_retry_idxs.clear()
        self._pending_modify_req.clear()
        if self._ladder is not None:
            self._ladder.reset()

    def track_canceling_oco_sibling(self, cid: ClientOrderId, idx: int) -> None:
        """Register an in-flight OCO sibling cancel (e.g. during post-restart reconciliation)."""
        self._canceling_oco_siblings[cid] = idx
        self._order_to_tradable_idx[cid] = idx

    def _has_pending_stray_flatten(self, idx: int) -> bool:
        return idx in self._stray_flatten_retry_idxs or (
            bool(self._stray_flatten_cids) and idx in self._stray_flatten_cids.values()
        )

    def _check_lifecycle(
        self, lfsm: LifecycleFSM, prev_state: LifecycleState | None = None
    ) -> None:
        if prev_state is not None:
            check_mode_a_transition(prev_state, lfsm.ctx.state, symbol=lfsm.symbol)
        check_mode_a_lifecycle_invariant(lfsm.ctx, symbol=lfsm.symbol)

    def _build_checked_reduce_only_market(
        self,
        idx: int,
        iid: InstrumentId,
        net_pos: float | Decimal,
        qty_override: float | Decimal | None = None,
        *,
        detail: str,
    ) -> Any | None:
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return None
        order = _build_reduce_only_market(
            self._host.order_factory, meta, iid, net_pos, qty_override=qty_override
        )
        if order is None:
            return None
        check_order_invariants(
            order,
            expected_side=OrderSide.SELL if float(net_pos) > 0.0 else OrderSide.BUY,
            expected_reduce_only=True,
            context=self._tradable_symbols[idx],
            detail=detail,
        )
        return order

    def _close_with_diag(
        self,
        idx: int,
        diag_key: str,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        self._diagnostics[diag_key] += 1
        self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)

    def _submit_stray_flatten(
        self,
        idx: int,
        iid: InstrumentId,
        net_pos: float | Decimal,
        stray_abs: float | Decimal,
        *,
        detail: str,
    ) -> bool:
        stray_ord = self._build_checked_reduce_only_market(
            idx, iid, net_pos, stray_abs, detail=detail
        )
        if stray_ord is None:
            return False
        stray_cid = stray_ord.client_order_id
        self._stray_flatten_cids[stray_cid] = idx
        self._order_to_tradable_idx[stray_cid] = idx
        self._valuation.invalidate_step_equity()
        self._host.submit_order(stray_ord)
        return True

    def _flatten_stray_fill(
        self,
        idx: int,
        ctx: LifecycleContext,
        iid: InstrumentId,
        net_pos: float | Decimal,
        event: OrderFilled,
        *,
        detail: str,
    ) -> None:
        net_abs = abs(net_pos)
        net_qty = float(net_pos)
        actual_side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
        if (
            ctx.state in (LifecycleState.EXITING, LifecycleState.REVERSING)
            and ctx.side is not actual_side
        ):
            # Position flipped opposite to the active exit order: replace exit order cleanly
            replacement = self._build_checked_reduce_only_market(
                idx, iid, net_pos, net_abs, detail=detail
            )
            if replacement is None:
                return
            old_exit_cid = ctx.exit_order_id
            new_exit_cid = replacement.client_order_id
            ctx.side = actual_side
            ctx.filled_qty = abs(net_qty)
            ctx.exit_order_id = new_exit_cid
            self._order_to_tradable_idx[new_exit_cid] = idx
            check_mode_a_lifecycle_invariant(ctx, symbol=self._tradable_symbols[idx])
            self._valuation.invalidate_step_equity()
            self.safe_cancel_order(old_exit_cid)
            self._host.submit_order(replacement)
            return

        last_abs: float | Decimal = (
            event.last_qty.as_decimal()
            if isinstance(net_abs, Decimal)
            else float(event.last_qty.as_double())
        )
        stray_abs: float | Decimal = (
            net_abs
            if ctx.state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT)
            else min(net_abs, last_abs)
        )
        self._submit_stray_flatten(idx, iid, net_pos, stray_abs, detail=detail)

    # --- Low-level Order Helpers ---

    def _read_float(
        self, precomp: PrecomputedTapeState, slot_id: int | None, sym_idx: int
    ) -> float:
        return precomp.read_float(self._tape, slot_id, sym_idx)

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

    def _net_abs_decimal(self, iid: InstrumentId) -> Decimal | None:
        return _to_qty_decimal(abs(self._host.portfolio.net_position(iid)))

    def _submit_protection_order(
        self, idx: int, slot: ProtectionSlot, order: Any, qty_f: float
    ) -> None:
        ctx = self._lifecycles[idx].ctx
        cid = order.client_order_id
        expected_side = _opposite_side(ctx.side) if ctx.side is not None else None
        check_order_invariants(
            order,
            expected_side=expected_side,
            expected_reduce_only=True,
            context=self._tradable_symbols[idx],
            detail=slot.value,
        )
        _set_protection_id(ctx, slot, cid)
        ctx.protected_qty = qty_f
        check_mode_a_lifecycle_invariant(ctx, symbol=self._tradable_symbols[idx])
        self._order_to_tradable_idx[cid] = idx
        self._host.submit_order(order)

    def _submit_sl_or_tp(
        self, idx: int, slot: ProtectionSlot, qty_obj: Quantity, qty_f: float, price: Price
    ) -> None:
        ctx = self._lifecycles[idx].ctx
        assert ctx.side is not None
        iid = self._tradable_inst_ids[idx]
        exit_side = _opposite_side(ctx.side)
        factory = self._host.order_factory
        order = (
            factory.stop_market(
                instrument_id=iid,
                order_side=exit_side,
                quantity=qty_obj,
                trigger_price=price,
                reduce_only=True,
            )
            if slot is ProtectionSlot.STOP_LOSS
            else factory.limit(
                instrument_id=iid,
                order_side=exit_side,
                quantity=qty_obj,
                price=price,
                post_only=False,
                reduce_only=True,
            )
        )
        self._submit_protection_order(idx, slot, order, qty_f)

    @staticmethod
    def _make_positive_price(inst: Any, px_f: float) -> Price | None:
        if not _isfinite(px_f) or px_f <= 0.0:
            return None
        px_obj = inst.make_price(px_f)
        return px_obj if float(px_obj.as_double()) > 0.0 else None

    def _cache_order(self, cid: ClientOrderId) -> Any | None:
        order_fn = getattr(self._host.cache, "order", None)
        return order_fn(cid) if callable(order_fn) else None

    def _is_open(self, cid: ClientOrderId | None) -> TypeGuard[ClientOrderId]:
        return cid is not None and bool(self._host.cache.is_order_open(cid))

    def _manages_contingent_orders(self) -> bool:
        cfg = getattr(self._host, "config", None)
        return bool(getattr(cfg, "manage_contingent_orders", False))

    def _is_ouo_linked(self, cid_a: ClientOrderId, cid_b: ClientOrderId) -> bool:
        if not self._manages_contingent_orders():
            return False
        ord_a = self._cache_order(cid_a)
        if ord_a is None or getattr(ord_a, "contingency_type", None) is not ContingencyType.OUO:
            return False
        linked = getattr(ord_a, "linked_order_ids", None)
        return linked is not None and cid_b in linked

    def safe_cancel_order(self, cid: ClientOrderId | None) -> None:
        _safe_cancel_order(self._host, cid)

    def _cancel_orders(self, *cids: ClientOrderId | None) -> None:
        for cid in cids:
            _safe_cancel_order(self._host, cid)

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
        req = (quantity, price, trigger_price)
        if (ord_obj := self._cache_order(cid)) is not None:
            if self._host.cache.is_order_pending_cancel_local(cid):
                return False
            if all(getattr(ord_obj, k, None) == v for k, v in kwargs.items()):
                return False
            if bool(getattr(ord_obj, "is_pending_update", False)):
                if self._pending_modify_req.get(cid) == req:
                    return False
                # Nautilus OrderManager already queued the OTO partial-fill quantity resize
                if (
                    price is None
                    and trigger_price is None
                    and getattr(ord_obj, "parent_order_id", None) is not None
                    and self._manages_contingent_orders()
                ):
                    return False
            else:
                self._pending_modify_req.pop(cid, None)
        self._pending_modify_req[cid] = req
        self._host.modify_order(cid, **kwargs)
        return True

    def cancel_lifecycle_orders(
        self, ctx: LifecycleContext, *, track_canceling_entry_idx: int | None = None
    ) -> None:
        if track_canceling_entry_idx is not None and self._is_open(ctx.entry_order_id):
            self._canceling_partial_entries[ctx.entry_order_id] = track_canceling_entry_idx
        self._cancel_orders(
            ctx.entry_order_id,
            ctx.oco_entry_order_id,
            ctx.sl_order_id,
            ctx.tp_order_id,
            ctx.trail_order_id,
            ctx.scale_out_order_id,
        )

    def is_order_fully_filled(self, cid: ClientOrderId) -> bool:
        ord_obj = self._host.cache.order(cid)
        return ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= _QTY_EPS

    def resolve_tradable_idx(self, cid: ClientOrderId, inst_id: InstrumentId) -> int | None:
        idx = self._order_to_tradable_idx.get(cid)
        return idx if idx is not None else self._inst_id_to_tradable_idx.get(inst_id)

    def handle_position_flat(
        self, idx: int, ts_event: int, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        self._stray_flatten_retry_idxs.discard(idx)
        lfsm = self._lifecycles[idx]
        prev_state = lfsm.ctx.state
        rev = lfsm.on_position_flat()
        self._check_lifecycle(lfsm, prev_state)
        if rev is not None and self._host.naughty_can_open_positions():
            _, _, _, base_stale = precomp.base_step_arrays(self._tape)
            uni_slot = self._plan.universe_where_slot
            if not bool(base_stale[idx]) and (
                uni_slot is None or precomp.read_bool(self._tape, uni_slot, idx)
            ):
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
            case LifecycleActionKind.NONE | LifecycleActionKind.CANCEL_EXPIRED_ENTRY:
                if (
                    decision.action is LifecycleActionKind.NONE
                    and lfsm.ctx.state is LifecycleState.ENTRY_WORKING
                ):
                    ctx = lfsm.ctx
                    self._refresh_entry_limit(
                        idx, ctx.side, ctx.entry_order_id, ctx.frozen_risk, precomp, is_live=is_live
                    )
                    if ctx.oco_entry_order_id is not None:
                        self._refresh_entry_limit(
                            idx,
                            ctx.oco_side,
                            ctx.oco_entry_order_id,
                            ctx.oco_frozen_risk,
                            precomp,
                            is_live=is_live,
                        )
                elif self._has_dynamic_risk and lfsm.ctx.state is LifecycleState.OPEN_PROTECTED:
                    self.check_dynamic_targets_and_scale_out(
                        idx, ts_event, precomp=precomp, is_live=is_live
                    )
                if (
                    decision.action is LifecycleActionKind.CANCEL_EXPIRED_ENTRY
                    and lfsm.ctx.state
                    in (LifecycleState.ENTRY_WORKING, LifecycleState.OPEN_PROTECTED)
                ):
                    self._cancel_orders(lfsm.ctx.entry_order_id, lfsm.ctx.oco_entry_order_id)
            case (
                LifecycleActionKind.CLOSE_SIGNAL
                | LifecycleActionKind.REVERSE_POSITION
                | LifecycleActionKind.CLOSE_MAX_HOLD
                | LifecycleActionKind.CLOSE_SESSION_FLATTEN
            ):
                self._diagnostics[_CLOSE_DIAG_KEY.get(decision.action, "signal_exits")] += 1
                self.close_position(
                    idx, reverse_to=decision.target_side, precomp=precomp, is_live=is_live
                )

    def _refresh_entry_limit(
        self,
        idx: int,
        side: OrderSide | None,
        cid: ClientOrderId | None,
        frozen: FrozenRiskSpec | None,
        precomp: PrecomputedTapeState,
        *,
        is_live: bool,
    ) -> None:
        if side is None or frozen is None:
            return
        is_long = side is OrderSide.BUY
        rule = self._spec.long_rule if is_long else self._spec.short_rule
        if rule is None or not rule.order.dynamic or not self._is_open(cid):
            return
        enter_slot = self._plan.long_enter_slot if is_long else self._plan.short_enter_slot
        if not precomp.read_bool(self._tape, enter_slot, idx):
            return
        if getattr(self._cache_order(cid), "is_pending_cancel", False):
            return
        price_slot = (
            self._plan.long_order_price_slot if is_long else self._plan.short_order_price_slot
        )
        price = self._read_float(precomp, price_slot, idx)
        if not _isfinite(price) or price <= 0.0:
            return
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return
        risk = self._long_risk if is_long else self._short_risk
        next_sl_val = frozen.sl_val
        if risk.sl_dynamic and risk.sl_spec is not None:
            cand_sl = self._read_float(precomp, risk.sl_slot, idx)
            if _isfinite(cand_sl):
                next_sl_val = cand_sl
        next_tp_val = frozen.tp_val
        if self._tp_dynamic and risk.tp_rule is not None:
            cand_tp = self._read_float(precomp, risk.tp_slot, idx)
            if _isfinite(cand_tp):
                next_tp_val = cand_tp
        price_obj = meta.inst.make_price(price)
        reference = float(price_obj.as_double())
        stop = (
            _compute_sl_price(frozen.sl_kind, next_sl_val, side, reference)
            if frozen.sl_kind is not None
            else _NAN
        )
        qty, _, _ = self._compute_qty(
            idx=idx,
            meta=meta,
            entry_ref_px=reference,
            sl_px=stop,
            precomp=precomp,
            is_live=is_live,
            record_dust_skip=False,
            skip_resting_idxs={idx},
        )
        if qty is None:
            return
        frozen.sl_val = next_sl_val
        frozen.tp_val = next_tp_val
        self.safe_modify_order(cid, quantity=qty, price=price_obj)

    def _handle_universe_drop(
        self,
        idx: int,
        ctx: LifecycleContext,
        *,
        uni_slot: int | None,
        is_stale: bool,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> tuple[bool, bool]:
        """Handle universe exclusion / staleness for active lifecycles -> ``(out_of_uni, skip)``."""
        state = ctx.state
        if state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return False, False
        out_of_uni = is_stale or (
            uni_slot is not None and not precomp.read_bool(self._tape, uni_slot, idx)
        )
        if not out_of_uni:
            return False, False
        if state is LifecycleState.ENTRY_WORKING:
            self._cancel_orders(ctx.entry_order_id, ctx.oco_entry_order_id)
            return True, True
        if state is LifecycleState.OPEN_PROTECTED:
            if self._is_open(ctx.entry_order_id):
                self._canceling_partial_entries[ctx.entry_order_id] = idx
                self.safe_cancel_order(ctx.entry_order_id)
            if is_stale or self._spec.universe_spec.on_drop == "exit":
                self._close_with_diag(idx, "universe_drop_exits", precomp=precomp, is_live=is_live)
                return True, True
        return True, False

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

    def is_all_flat_ready(self) -> bool:
        """True when every tradable symbol is ``FLAT_READY`` with no pending stray retries."""
        if self._ladder is not None or self._stray_flatten_retry_idxs:
            return False
        lfs = self._lifecycles
        if len(lfs) == 1:
            return lfs[0].ctx.state is LifecycleState.FLAT_READY
        return all(lf.ctx.state is LifecycleState.FLAT_READY for lf in lfs)

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        if self._ladder is not None:
            self._ladder.evaluate(precomp)
            return
        plan = self._plan
        uni_slot = plan.universe_where_slot
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        lifecycles = self._lifecycles
        tape = self._tape
        _, base_active, _, base_stale = precomp.base_step_arrays(tape)
        eligible_flat_indices: list[int] = []
        can_open = self._host.naughty_can_open_positions()
        has_dynamic_risk = self._has_dynamic_risk
        stray_retry = self._stray_flatten_retry_idxs

        if use_precomp:
            blists = precomp.blists
            flat_entry_mask = precomp.flat_entry_mask
            le_lists = blists[plan.long_enter_slot] if plan.long_enter_slot is not None else None
            lx_lists = blists[plan.long_exit_slot] if plan.long_exit_slot is not None else None
            se_lists = blists[plan.short_enter_slot] if plan.short_enter_slot is not None else None
            sx_lists = blists[plan.short_exit_slot] if plan.short_exit_slot is not None else None
            uni_lists = blists[uni_slot] if uni_slot is not None else None
        else:
            flat_entry_mask = ()
            le_lists = lx_lists = se_lists = sx_lists = uni_lists = None

        # Pass 1: Process open, working, and lockout symbols first (same-bar exit > enter)
        for idx, lfsm in enumerate(lifecycles):
            if stray_retry and idx in stray_retry:
                iid = self._tradable_inst_ids[idx]
                net_pos = self._host.portfolio.net_position(iid)
                if abs(float(net_pos)) <= _QTY_EPS or self._submit_stray_flatten(
                    idx, iid, net_pos, abs(net_pos), detail="stray_retry"
                ):
                    stray_retry.discard(idx)
                continue

            ctx = lfsm.ctx
            state = ctx.state
            # Lockouts and working orders must still advance on bars without signals.
            if (
                use_precomp
                and state is LifecycleState.FLAT_READY
                and not flat_entry_mask[idx][prow]
            ):
                continue

            is_stale = bool(base_stale[idx])
            out_of_uni = False
            if (is_stale or uni_slot is not None) and state not in (
                LifecycleState.FLAT_READY,
                LifecycleState.FLAT_LOCKOUT,
            ):
                out_of_uni, skip_step = self._handle_universe_drop(
                    idx,
                    ctx,
                    uni_slot=uni_slot,
                    is_stale=is_stale,
                    precomp=precomp,
                    is_live=is_live,
                )
                if skip_step:
                    continue

            if not base_active[idx]:
                continue

            if state is LifecycleState.FLAT_READY:
                eligible_flat_indices.append(idx)
                continue

            if use_precomp:
                long_en = le_lists[idx][prow] if le_lists is not None else False
                long_ex = lx_lists[idx][prow] if lx_lists is not None else False
                short_en = se_lists[idx][prow] if se_lists is not None else False
                short_ex = sx_lists[idx][prow] if sx_lists is not None else False
            else:
                long_en = precomp.read_bool(tape, plan.long_enter_slot, idx)
                long_ex = precomp.read_bool(tape, plan.long_exit_slot, idx)
                short_en = precomp.read_bool(tape, plan.short_enter_slot, idx)
                short_ex = precomp.read_bool(tape, plan.short_exit_slot, idx)

            decision, conflict = lfsm.on_step(
                ts_event=ts_event,
                long_enter=long_en,
                long_exit=long_ex,
                short_enter=short_en,
                short_exit=short_ex,
            )
            if ctx.state is not state:
                self._check_lifecycle(lfsm, state)
            if state is LifecycleState.FLAT_LOCKOUT:
                eligible_flat_indices.append(idx)
                continue
            if (
                decision.action is LifecycleActionKind.NONE
                and not conflict
                and not has_dynamic_risk
                and not self._has_dynamic_limit
            ):
                continue
            if (out_of_uni or not can_open) and (
                decision.action is LifecycleActionKind.REVERSE_POSITION
            ):
                decision = LifecycleStepDecision(
                    action=LifecycleActionKind.CLOSE_SIGNAL,
                    target_side=None,
                )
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
        if not eligible_flat_indices or not self._host.naughty_can_open_positions():
            return

        size_spec = self._spec.size_spec
        assert size_spec is not None
        candidates: list[tuple[float, str, int, OrderSide | None]] = []
        id_strs = self._tradable_inst_id_strs
        rank_slot = plan.rank_by_slot
        for idx in eligible_flat_indices:
            if self._has_pending_stray_flatten(idx):
                continue
            lf_ctx = lifecycles[idx].ctx
            if lf_ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                continue
            if uni_slot is not None and not (
                uni_lists[idx][prow]
                if uni_lists is not None
                else precomp.read_bool(tape, uni_slot, idx)
            ):
                continue
            if use_precomp:
                long_en = le_lists[idx][prow] if le_lists is not None else False
                short_en = se_lists[idx][prow] if se_lists is not None else False
            else:
                long_en = precomp.read_bool(tape, plan.long_enter_slot, idx)
                short_en = precomp.read_bool(tape, plan.short_enter_slot, idx)
            should_enter, side = self._resolve_flat_entry_side(lf_ctx, long_en, short_en)
            if not should_enter:
                continue
            if rank_slot is not None:
                rank_val = self._read_float(precomp, rank_slot, idx)
                if not _isfinite(rank_val):
                    continue
                sort_score = -rank_val
            else:
                sort_score = 0.0
            candidates.append((sort_score, id_strs[idx], idx, side))

        if not candidates:
            return
        if len(candidates) > 1:
            candidates.sort(key=lambda item: (item[0], item[1]))

        max_slots = size_spec.max_slots
        occupied = sum(1 for lf in lifecycles if lf.occupies_slot) if max_slots is not None else 0
        pre_occupied = occupied
        pending_step_notional = 0.0
        step_submitted_idxs: set[int] = set()
        for _, _, idx, side in candidates:
            if max_slots is not None and occupied >= max_slots:
                break
            was_occupied = lifecycles[idx].occupies_slot
            if side is None:
                added_not = self.submit_oco_entry(
                    idx=idx,
                    ts_event=ts_event,
                    precomp=precomp,
                    is_live=is_live,
                    extra_pending_notional=pending_step_notional,
                    skip_resting_idxs=step_submitted_idxs,
                )
            else:
                added_not = self.submit_entry(
                    idx=idx,
                    side=side,
                    ts_event=ts_event,
                    precomp=precomp,
                    is_live=is_live,
                    extra_pending_notional=pending_step_notional,
                    skip_resting_idxs=step_submitted_idxs,
                )
            if added_not > 0.0:
                pending_step_notional += added_not
                step_submitted_idxs.add(idx)
            if max_slots is not None and not was_occupied and lifecycles[idx].occupies_slot:
                occupied += 1
        if max_slots is not None and occupied > pre_occupied:
            check_mode_a_slot_cap(
                occupied_count=sum(1 for lf in lifecycles if lf.occupies_slot),
                max_slots=max_slots,
                pre_occupied=pre_occupied,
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
    ) -> tuple[bool, float, float]:
        if rule is None:
            return False, _NAN, _NAN
        raw = self._read_float(precomp, slot, idx)
        px = _compute_tp_price(rule.kind, raw, side, avg_entry_px, strict_side=False)
        if not _isfinite(px) or px <= 0.0:
            return False, _NAN, _NAN
        hit = (close_px >= px) if side is OrderSide.BUY else (close_px <= px)
        return hit, px, raw

    def _is_be_triggered(
        self,
        risk: _SideRiskBindings,
        idx: int,
        is_long: bool,
        close_px: float,
        scale_out_done: bool,
        precomp: PrecomputedTapeState,
    ) -> bool:
        if risk.so_be_slot is None:
            return scale_out_done
        be_val = self._read_float(precomp, risk.so_be_slot, idx)
        return (
            _isfinite(be_val)
            and be_val > 0.0
            and ((close_px >= be_val) if is_long else (close_px <= be_val))
        )

    @staticmethod
    def _clamp_to_protected_qty(ctx: LifecycleContext, qty_dec: Decimal) -> Decimal:
        if ctx.scale_out_done and ctx.protected_qty > 0.0:
            prot_dec = _to_qty_decimal(ctx.protected_qty)
            if prot_dec is not None:
                return min(qty_dec, prot_dec)
        return qty_dec

    def check_dynamic_targets_and_scale_out(
        self,
        idx: int,
        ts_event: int,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        """Evaluate dynamic ``stop_loss``/``take_profit(..., dynamic=True)`` and ``scale_out``."""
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
        exit_side = _opposite_side(ctx.side)
        risk = self._long_risk if is_long else self._short_risk

        # 1. Evaluate dynamic stop-loss & take-profit close triggers first (adverse side first;
        #    never submit/modify resting orders on a bar that immediately closes the position).
        sl_px: Price | None = None
        sl_raw = _NAN
        if risk.sl_dynamic:
            hit_sl, sl_px, sl_raw = self._eval_dynamic_stop(risk, idx, ctx, close_px, inst, precomp)
            if hit_sl:
                self._close_with_diag(idx, "stop_hits", precomp=precomp, is_live=is_live)
                return

        tp_px_f = _NAN
        tp_raw = _NAN
        if self._tp_dynamic and risk.tp_rule is not None:
            hit_tp, tp_px_f, tp_raw = self._eval_target_hit(
                risk.tp_rule, risk.tp_slot, idx, ctx.side, ctx.avg_entry_px, close_px, precomp
            )
            if hit_tp:
                self._close_with_diag(idx, "tp_hits", precomp=precomp, is_live=is_live)
                return

        # 2. Apply resting order updates for dynamic stop-loss and take-profit
        if sl_px is not None:
            ctx.frozen_risk.sl_val = sl_raw
            if self._is_open(ctx.sl_order_id):
                self.safe_modify_order(ctx.sl_order_id, trigger_price=sl_px)
            elif ctx.sl_order_id is None:
                net_abs_dec = self._net_abs_decimal(iid)
                if net_abs_dec is not None and float(net_abs_dec) > _QTY_EPS:
                    qty_f, qty_obj = _quantize_qty_down(meta, net_abs_dec)
                    if qty_obj is not None:
                        self._submit_sl_or_tp(idx, ProtectionSlot.STOP_LOSS, qty_obj, qty_f, sl_px)

        if (tp_px_obj := self._make_positive_price(inst, tp_px_f)) is not None:
            ctx.frozen_risk.tp_val = tp_raw
            if self._is_open(ctx.tp_order_id):
                self.safe_modify_order(ctx.tp_order_id, price=tp_px_obj)

        # 3. Optional 2-leg scale_out
        so: ScaleOutSpec | None = self._scale_out_spec
        if so is None:
            return

        net_abs_dec = self._net_abs_decimal(iid)
        if net_abs_dec is None or float(net_abs_dec) <= _QTY_EPS:
            return
        net_qty = float(net_abs_dec)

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
                _, trim_obj = _quantize_qty_down(meta, net_qty * so.fraction)
                rem_f, rem_obj = (
                    _quantize_qty_down(meta, net_abs_dec - trim_obj.as_decimal())
                    if trim_obj is not None
                    else (0.0, None)
                )
                if trim_obj is None or rem_obj is None or rem_f <= 0.0:
                    self._close_with_diag(idx, "tp_hits", precomp=precomp, is_live=is_live)
                    return
                trim_ord = self._host.order_factory.market(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=trim_obj,
                    reduce_only=True,
                )
                ctx.scale_out_order_id = trim_ord.client_order_id
                ctx.scale_out_done = True
                self._order_to_tradable_idx[trim_ord.client_order_id] = idx
                self._diagnostics["scale_outs"] += 1
                # Coalesce same-bar breakeven SL trigger update with quantity resize when SL is open
                coalesced_be_px_obj: Price | None = None
                if (
                    not ctx.be_moved
                    and self._is_open(ctx.sl_order_id)
                    and self._is_be_triggered(risk, idx, is_long, close_px, True, precomp)
                ):
                    be_px_now = self._effective_be_price(ctx)
                    if _isfinite(be_px_now):
                        ctx.be_price = be_px_now
                        ctx.be_moved = True
                        coalesced_be_px_obj = inst.make_price(be_px_now)
                self._resize_open_sl_tp(ctx, rem_f, rem_obj, sl_px=coalesced_be_px_obj)
                if self._is_open(ctx.trail_order_id):
                    self.safe_modify_order(ctx.trail_order_id, quantity=rem_obj)
                ctx.protected_qty = rem_f
                check_order_invariants(
                    trim_ord,
                    expected_side=exit_side,
                    expected_reduce_only=True,
                    context=self._tradable_symbols[idx],
                    detail="scale_out",
                )
                check_mode_a_lifecycle_invariant(ctx, symbol=self._tradable_symbols[idx])
                self._host.submit_order(trim_ord)

        # Breakeven stop adjustment
        if not ctx.be_moved and self._is_be_triggered(
            risk, idx, is_long, close_px, ctx.scale_out_done, precomp
        ):
            be_px = self._effective_be_price(ctx)
            if _isfinite(be_px):
                cur_rem_dec = self._net_abs_decimal(iid)
                if cur_rem_dec is not None:
                    cur_rem_dec = self._clamp_to_protected_qty(ctx, cur_rem_dec)
                ctx.be_price = be_px
                ctx.be_moved = True
                if cur_rem_dec is not None and float(cur_rem_dec) > _QTY_EPS:
                    cur_rem_f, cur_rem_obj = _quantize_qty_down(meta, cur_rem_dec)
                    if self._is_open(ctx.sl_order_id):
                        self.safe_modify_order(
                            ctx.sl_order_id,
                            quantity=cur_rem_obj,
                            trigger_price=inst.make_price(be_px),
                        )
                        if cur_rem_obj is not None:
                            ctx.protected_qty = cur_rem_f
                    elif cur_rem_obj is not None:
                        self._submit_sl_or_tp(
                            idx,
                            ProtectionSlot.STOP_LOSS,
                            cur_rem_obj,
                            cur_rem_f,
                            inst.make_price(be_px),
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
                self._close_with_diag(idx, "tp_hits", precomp=precomp, is_live=is_live)

    def _eval_dynamic_stop(
        self,
        risk: _SideRiskBindings,
        idx: int,
        ctx: LifecycleContext,
        close_px: float,
        inst: Any,
        precomp: PrecomputedTapeState,
    ) -> tuple[bool, Price | None, float]:
        """Resolve and quantize this bar's dynamic stop -> ``(breached, sl_px, raw)``."""
        assert ctx.side is not None and risk.sl_spec is not None
        kind = risk.sl_spec.rule.kind
        raw = self._read_float(precomp, risk.sl_slot, idx)
        sl_f = _compute_sl_price(kind, raw, ctx.side, ctx.avg_entry_px, strict_side=False)
        if not _isfinite(sl_f):
            # When the resting stop is already open, a non-finite bar keeps it with zero work.
            # Fall back to the last armed level only if the stop order is missing (e.g. rejected).
            if ctx.sl_order_id is not None or not _isfinite(ctx.frozen_risk.sl_val):
                return False, None, _NAN
            raw = ctx.frozen_risk.sl_val
            sl_f = _compute_sl_price(kind, raw, ctx.side, ctx.avg_entry_px, strict_side=False)
        sl_px = self._make_positive_price(inst, sl_f)
        if sl_px is None:
            return False, None, _NAN
        sl_px_f = float(sl_px.as_double())
        breached = (close_px <= sl_px_f) if ctx.side is OrderSide.BUY else (close_px >= sl_px_f)
        return breached, sl_px, raw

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
        if self._valuation.get_inst_meta(idx, self._host.cache) is None:
            return

        self.cancel_lifecycle_orders(lfsm.ctx, track_canceling_entry_idx=idx)

        net_pos = self._host.portfolio.net_position(iid)
        if abs(float(net_pos)) <= _QTY_EPS:
            self.handle_position_flat(idx, int(self._host.clock.timestamp_ns()), precomp, is_live)
            return

        close_order = self._build_checked_reduce_only_market(idx, iid, net_pos, detail="close")
        if close_order is None:
            return
        self._valuation.invalidate_step_equity()
        close_cid = close_order.client_order_id
        self._order_to_tradable_idx[close_cid] = idx
        prev_state = lfsm.ctx.state
        lfsm.begin_exit(exit_order_id=close_cid, reverse_to=reverse_to)
        self._check_lifecycle(lfsm, prev_state)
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

    def _resting_entry_notional(
        self,
        precomp: PrecomputedTapeState,
        *,
        skip_idxs: set[int] | None = None,
    ) -> float:
        """Estimate gross notional of working non-reduce-only entry orders from prior bars."""
        cache = self._host.cache
        total = 0.0
        for sym_i, lfsm in enumerate(self._lifecycles):
            if skip_idxs and sym_i in skip_idxs:
                continue
            lctx = lfsm.ctx
            if lctx.state is not LifecycleState.ENTRY_WORKING:
                continue
            meta = self._valuation.get_inst_meta(sym_i, cache)
            if meta is None:
                continue
            sym_notional = 0.0
            for cid in (lctx.entry_order_id, lctx.oco_entry_order_id):
                if cid is None:
                    continue
                order = cache.order(cid)
                if order is None or order.is_closed or bool(order.is_reduce_only):
                    continue
                raw_qty = getattr(order, "leaves_qty", None)
                if raw_qty is None:
                    raw_qty = getattr(order, "quantity", 0.0)
                qty_f = abs(float(raw_qty))
                if not _isfinite(qty_f) or qty_f <= _QTY_EPS:
                    continue
                px_obj = getattr(order, "price", None) or getattr(order, "trigger_price", None)
                ref_px = (
                    float(px_obj.as_double() if hasattr(px_obj, "as_double") else px_obj)
                    if px_obj is not None
                    else self._valuation.latest_mark_price(
                        sym_i, tape=self._tape, precomp=precomp, cache=cache
                    )
                )
                if not _isfinite(ref_px) or ref_px <= 0.0:
                    continue
                unit_not = _unit_notional(meta, ref_px)
                if _isfinite(unit_not) and unit_not > 0.0:
                    # OCO siblings are mutually exclusive; count the larger leg notional.
                    sym_notional = max(sym_notional, qty_f * unit_not)
            total += sym_notional
        return total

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
        extra_pending_notional: float = 0.0,
        skip_resting_idxs: set[int] | None = None,
    ) -> tuple[Quantity | None, bool, float]:
        size_spec = self._spec.size_spec
        assert size_spec is not None
        equity = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            is_live=is_live,
            tape=self._tape,
            precomp=precomp,
        )
        if equity <= 0.0 or not _isfinite(entry_ref_px) or entry_ref_px <= 0.0:
            return None, False, 0.0

        unit_not = _unit_notional(meta, entry_ref_px)
        if not _isfinite(unit_not) or unit_not <= 0.0:
            return None, False, 0.0

        gross_now = (
            self._valuation.current_gross_notional(
                portfolio=self._host.portfolio,
                cache=self._host.cache,
                tape=self._tape,
                precomp=precomp,
            )
            + self._resting_entry_notional(precomp, skip_idxs=skip_resting_idxs)
            + extra_pending_notional
        )
        eff_max_gross = size_spec.max_gross
        risk_max_gross = self._host.naughty_risk_max_gross()
        if risk_max_gross is not None:
            eff_max_gross = min(eff_max_gross, risk_max_gross)
        rem_gross = max(0.0, equity * eff_max_gross - gross_now)
        if rem_gross <= 0.0:
            if risk_max_gross is not None and gross_now >= equity * risk_max_gross:
                self._host.naughty_check_new_order(
                    self._tradable_symbols[idx],
                    order_notional=unit_not,
                    current_gross_notional=gross_now,
                    equity=equity,
                    is_reduce_only=False,
                )
            return None, False, 0.0

        match size_spec.kind:
            case SizeKind.PCT_EQUITY:
                pct = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(pct) or pct <= 0.0:
                    return None, False, 0.0
                raw_qty = min(equity * pct, rem_gross) / unit_not

            case SizeKind.QTY:
                fixed_qty = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(fixed_qty) or fixed_qty <= 0.0:
                    return None, False, 0.0
                raw_qty = min(fixed_qty, rem_gross / unit_not)

            case SizeKind.EQUAL_WEIGHT:
                slots_denom = (
                    size_spec.max_slots
                    if size_spec.max_slots is not None
                    else len(self._tradable_symbols)
                )
                slot_notional = equity * (eff_max_gross / float(max(1, slots_denom)))
                raw_qty = min(slot_notional, rem_gross) / unit_not

            case SizeKind.RISK_PCT:
                risk_pct = self._read_float(precomp, self._plan.size_slot, idx)
                if not _isfinite(risk_pct) or risk_pct <= 0.0 or not _isfinite(sl_px):
                    return None, False, 0.0
                stop_dist = abs(entry_ref_px - sl_px)
                if stop_dist <= 0.0:
                    return None, False, 0.0
                loss_per_unit = (
                    meta.multiplier * stop_dist / (entry_ref_px * sl_px)
                    if meta.is_inverse
                    else stop_dist * meta.multiplier
                )
                if loss_per_unit <= 0.0:
                    return None, False, 0.0
                raw_qty = min((equity * risk_pct) / loss_per_unit, rem_gross / unit_not)

        qty_f, qty_obj = _quantize_qty_down(meta, raw_qty)
        if qty_obj is None or not _meets_min_limits(meta, qty_f, entry_ref_px):
            if record_dust_skip:
                self._diagnostics["dust_skips"] += 1
            return None, True, 0.0

        order_notional = qty_f * unit_not
        if not self._host.naughty_check_new_order(
            self._tradable_symbols[idx],
            order_notional=order_notional,
            current_gross_notional=gross_now,
            equity=equity,
            is_reduce_only=False,
        ):
            return None, False, 0.0

        check_mode_a_entry_notional(
            qty_f=qty_f,
            unit_notional=unit_not,
            rem_gross=rem_gross,
            equity=equity,
            max_gross=eff_max_gross,
            symbol=self._tradable_symbols[idx],
        )
        return qty_obj, False, order_notional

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
        extra_pending_notional: float = 0.0,
        skip_resting_idxs: set[int] | None = None,
    ) -> tuple[_PreparedEntryLeg | None, bool, float]:
        rule = self._spec.long_rule if side is OrderSide.BUY else self._spec.short_rule
        if rule is None:
            return None, False, 0.0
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
                return None, False, 0.0
            entry_px_obj = inst.make_price(raw_ord_px)
            entry_ref_px = float(entry_px_obj.as_double())

        frozen = self._capture_frozen_risk(idx, side, precomp)
        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE:
            frozen.limit_anchor_px = entry_ref_px

        sl_f = (
            _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
            if frozen.sl_kind is not None
            else _NAN
        )
        if frozen.sl_kind is not None and not _isfinite(sl_f):
            # A dynamic stop with no level yet enters unprotected; any other bad level skips.
            sl_dynamic = (self._long_risk if side is OrderSide.BUY else self._short_risk).sl_dynamic
            if not (sl_dynamic and not _isfinite(frozen.sl_val)):
                return None, False, 0.0
        tp_f = (
            _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
            if frozen.tp_kind is not None
            else _NAN
        )
        if frozen.tp_kind is not None and not _isfinite(tp_f):
            return None, False, 0.0
        if frozen.trail_kind is not None and (
            not _isfinite(frozen.trail_val) or frozen.trail_val <= 0.0
        ):
            return None, False, 0.0

        qty_obj, was_dust, order_notional = self._compute_qty(
            idx=idx,
            meta=meta,
            entry_ref_px=entry_ref_px,
            sl_px=sl_f,
            precomp=precomp,
            is_live=is_live,
            record_dust_skip=record_dust_skip,
            extra_pending_notional=extra_pending_notional,
            skip_resting_idxs=skip_resting_idxs,
        )
        if qty_obj is None:
            return None, was_dust, 0.0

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
            order_notional,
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
        prev_state = lfsm.ctx.state
        lfsm.begin_entry(
            side=leg.side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=leg.deadline_ns,
            frozen_risk=leg.frozen,
        )
        check_order_invariants(
            entry_order,
            expected_side=leg.side,
            expected_reduce_only=False,
            context=lfsm.symbol,
            detail="entry",
        )
        self._check_lifecycle(lfsm, prev_state)
        self._host.submit_order(entry_order)

    def submit_oco_entry(
        self,
        *,
        idx: int,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
        extra_pending_notional: float = 0.0,
        skip_resting_idxs: set[int] | None = None,
    ) -> float:
        lfsm = self._lifecycles[idx]
        if self._has_pending_stray_flatten(idx) or not self._host.naughty_can_open_positions():
            return 0.0
        if lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return 0.0
        if lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT and lfsm.ctx.lockout_side is not None:
            return self.submit_entry(
                idx=idx,
                side=_opposite_side(lfsm.ctx.lockout_side),
                ts_event=ts_event,
                precomp=precomp,
                is_live=is_live,
                extra_pending_notional=extra_pending_notional,
            )

        prep = self._resolve_entry_context(idx, precomp=precomp)
        if prep is None:
            return 0.0
        iid, meta, close_px, now_ns = prep

        (buy_leg, buy_dust, buy_not), (sell_leg, sell_dust, sell_not) = (
            self._prepare_entry_leg(
                idx=idx,
                side=side,
                meta=meta,
                close_px=close_px,
                now_ns=now_ns,
                precomp=precomp,
                is_live=is_live,
                record_dust_skip=False,
                extra_pending_notional=extra_pending_notional,
                skip_resting_idxs=skip_resting_idxs,
            )
            for side in (OrderSide.BUY, OrderSide.SELL)
        )
        if buy_leg is None or sell_leg is None:
            sole, sole_not = (sell_leg, sell_not) if buy_leg is None else (buy_leg, buy_not)
            if sole is not None:
                self._submit_prepared_single_entry(
                    idx=idx, lfsm=lfsm, iid=iid, inst=meta.inst, leg=sole, ts_event=ts_event
                )
                return sole_not
            if buy_dust or sell_dust:
                self._diagnostics["dust_skips"] += 1
            return 0.0

        self._valuation.invalidate_step_equity()
        factory = self._host.order_factory
        buy_cid, sell_cid = factory.generate_client_order_id(), factory.generate_client_order_id()
        ol_id = factory.generate_order_list_id()
        orders: list[LimitOrder | StopMarketOrder] = []
        for cid, other_cid, leg in ((buy_cid, sell_cid, buy_leg), (sell_cid, buy_cid, sell_leg)):
            if leg.order_spec.kind not in (OrderKind.LIMIT, OrderKind.STOP):
                raise RuntimeError(
                    f"OCO entry requires OrderKind.LIMIT or OrderKind.STOP, "
                    f"got {leg.order_spec.kind!r}."
                )
            orders.append(
                self._make_contingent_order(
                    is_limit=leg.order_spec.kind is OrderKind.LIMIT,
                    iid=iid,
                    cid=cid,
                    side=leg.side,
                    quantity=leg.qty_obj,
                    price=leg.entry_px_obj or meta.inst.make_price(leg.entry_ref_px),
                    tif=leg.tif,
                    post_only=leg.order_spec.post_only,
                    reduce_only=False,
                    now_ns=now_ns,
                    expire_time=leg.deadline_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[other_cid],
                )
            )
        self._order_to_tradable_idx[buy_cid] = idx
        self._order_to_tradable_idx[sell_cid] = idx
        prev_state = lfsm.ctx.state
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
        check_oco_entry_pair(orders, symbol=lfsm.symbol)
        self._check_lifecycle(lfsm, prev_state)
        self._host.submit_order_list(orders)
        return max(buy_not, sell_not)

    def submit_entry(
        self,
        *,
        idx: int,
        side: OrderSide,
        ts_event: int,
        precomp: PrecomputedTapeState,
        is_live: bool,
        extra_pending_notional: float = 0.0,
        skip_resting_idxs: set[int] | None = None,
    ) -> float:
        lfsm = self._lifecycles[idx]
        if self._has_pending_stray_flatten(idx) or not self._host.naughty_can_open_positions():
            return 0.0
        if lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return 0.0
        if lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT and lfsm.ctx.lockout_side is side:
            return 0.0

        prep = self._resolve_entry_context(idx, precomp=precomp)
        if prep is None:
            return 0.0
        iid, meta, close_px, now_ns = prep

        leg, _, order_notional = self._prepare_entry_leg(
            idx=idx,
            side=side,
            meta=meta,
            close_px=close_px,
            now_ns=now_ns,
            precomp=precomp,
            is_live=is_live,
            extra_pending_notional=extra_pending_notional,
            skip_resting_idxs=skip_resting_idxs,
        )
        if leg is None:
            return 0.0
        self._submit_prepared_single_entry(
            idx=idx, lfsm=lfsm, iid=iid, inst=meta.inst, leg=leg, ts_event=ts_event
        )
        return order_notional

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
        is_limit_entry = leg.order_spec.kind is OrderKind.LIMIT
        quant_px = leg.entry_px_obj or inst.make_price(leg.entry_ref_px)
        check_mode_a_risk_prices(
            side=leg.side,
            entry_ref_px=float(quant_px.as_double()),
            sl_f=float(sl_px_obj.as_double()) if sl_px_obj is not None else _NAN,
            tp_f=float(tp_px_obj.as_double()) if tp_px_obj is not None else _NAN,
            symbol=lfsm.symbol,
        )

        if tp_px_obj is not None and sl_px_obj is not None and is_limit_entry:
            contingent_orders: list[Any] = list(
                factory.bracket(
                    instrument_id=iid,
                    order_side=leg.side,
                    quantity=leg.qty_obj,
                    entry_order_type=OrderType.LIMIT,
                    entry_price=quant_px,
                    entry_trigger_price=None,
                    expire_time=leg.deadline_ns,
                    time_in_force=leg.tif,
                    entry_post_only=leg.order_spec.post_only,
                    entry_client_order_id=entry_cid,
                    tp_price=tp_px_obj,
                    tp_post_only=False,
                    tp_client_order_id=tp_cid,
                    tp_reduce_only=True,
                    sl_trigger_price=sl_px_obj,
                    sl_client_order_id=sl_cid,
                    sl_reduce_only=True,
                )
            )
        else:
            # Stop-entry bracket (OrderFactory.bracket rejects STOP_MARKET) or single-child OTO.
            ol_id = factory.generate_order_list_id()
            now_ns = int(self._host.clock.timestamp_ns())
            exit_side = _opposite_side(leg.side)
            if tp_px_obj is not None and sl_px_obj is not None:
                assert sl_cid is not None and tp_cid is not None
                child_specs = (
                    (True, tp_cid, tp_px_obj, ContingencyType.OUO, [sl_cid]),
                    (False, sl_cid, sl_px_obj, ContingencyType.OUO, [tp_cid]),
                )
            else:
                child_cid = sl_cid if sl_cid is not None else tp_cid
                child_px = sl_px_obj if sl_px_obj is not None else tp_px_obj
                assert child_cid is not None and child_px is not None
                child_specs = (
                    (sl_px_obj is None, child_cid, child_px, ContingencyType.NO_CONTINGENCY, None),
                )
            contingent_orders = [
                self._make_contingent_order(
                    is_limit=is_limit_entry,
                    iid=iid,
                    cid=entry_cid,
                    side=leg.side,
                    quantity=leg.qty_obj,
                    price=quant_px,
                    tif=leg.tif,
                    post_only=leg.order_spec.post_only if is_limit_entry else False,
                    reduce_only=False,
                    now_ns=now_ns,
                    expire_time=leg.deadline_ns,
                    contingency_type=ContingencyType.OTO,
                    order_list_id=ol_id,
                    linked_order_ids=[c_cid for _, c_cid, _, _, _ in child_specs],
                ),
                *(
                    self._make_contingent_order(
                        is_limit=is_lim,
                        iid=iid,
                        cid=c_cid,
                        side=exit_side,
                        quantity=leg.qty_obj,
                        price=c_px,
                        tif=TimeInForce.GTC,
                        reduce_only=True,
                        now_ns=now_ns,
                        contingency_type=c_type,
                        order_list_id=ol_id,
                        linked_order_ids=c_linked,
                        parent_order_id=entry_cid,
                    )
                    for is_lim, c_cid, c_px, c_type, c_linked in child_specs
                ),
            ]

        for cid in (entry_cid, sl_cid, tp_cid):
            if cid is not None:
                self._order_to_tradable_idx[cid] = idx

        prev_state = lfsm.ctx.state
        lfsm.begin_entry(
            side=leg.side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=leg.deadline_ns,
            frozen_risk=frozen,
            sl_order_id=sl_cid,
            tp_order_id=tp_cid,
        )
        exit_side_chk = _opposite_side(leg.side)
        check_order_invariants(
            contingent_orders[0],
            expected_side=leg.side,
            expected_reduce_only=False,
            context=lfsm.symbol,
            detail="bracket_entry",
        )
        for child_ord in contingent_orders[1:]:
            check_order_invariants(
                child_ord,
                expected_side=exit_side_chk,
                expected_reduce_only=True,
                context=lfsm.symbol,
                detail="bracket_child",
            )
        self._check_lifecycle(lfsm, prev_state)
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
        sl_cid = ctx.sl_order_id
        tp_cid = ctx.tp_order_id
        sl_qty_propagated = False
        if self._is_open(sl_cid):
            prev_sl_qty = getattr(self._cache_order(sl_cid), "quantity", None)
            if self.safe_modify_order(sl_cid, quantity=qty_obj, trigger_price=sl_px):
                sl_qty_propagated = prev_sl_qty != qty_obj
            resized = True
        if self._is_open(tp_cid):
            skip_ouo_dup = (
                tp_px is None
                and sl_qty_propagated
                and sl_cid is not None
                and self._is_ouo_linked(sl_cid, tp_cid)
            )
            if not skip_ouo_dup:
                self.safe_modify_order(tp_cid, quantity=qty_obj, price=tp_px)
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

        net_abs_dec = self._net_abs_decimal(iid)
        target_qty: float | Decimal = ctx.filled_qty
        if ctx.scale_out_done:
            if net_abs_dec is None or float(net_abs_dec) <= _QTY_EPS:
                return
            target_qty = self._clamp_to_protected_qty(ctx, net_abs_dec)
        elif net_abs_dec is not None and abs(float(net_abs_dec) - ctx.filled_qty) <= max(
            _QTY_EPS, 1e-9 * ctx.filled_qty
        ):
            target_qty = net_abs_dec

        qty_f, qty_obj = _quantize_qty_down(meta, target_qty)
        if qty_obj is None:
            return

        exit_side = _opposite_side(ctx.side)
        frozen = ctx.frozen_risk
        anchor_px = ctx.avg_entry_px

        # 1. SL / TP protection
        be_px_f = self._effective_be_price(ctx) if ctx.be_moved else _NAN
        be_px_obj = inst.make_price(be_px_f) if _isfinite(be_px_f) else None
        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE and (
            ctx.sl_order_id is not None or ctx.tp_order_id is not None
        ):
            self._resize_open_sl_tp(ctx, qty_f, qty_obj, sl_px=be_px_obj)
        else:
            # StopAnchor.FILL_PRICE, or LIMIT_PRICE recovery when OTO legs were rejected/canceled
            prot_anchor_px = (
                frozen.limit_anchor_px
                if (
                    frozen.sl_anchor is StopAnchor.LIMIT_PRICE
                    and _isfinite(frozen.limit_anchor_px)
                    and frozen.limit_anchor_px > 0.0
                )
                else anchor_px
            )
            sl_dynamic = (
                self._long_risk if ctx.side is OrderSide.BUY else self._short_risk
            ).sl_dynamic
            sl_px: Price | None = be_px_obj
            tp_px: Price | None = None
            if not ctx.be_moved and frozen.sl_kind is not None:
                sl_f = _compute_sl_price(
                    frozen.sl_kind,
                    frozen.sl_val,
                    ctx.side,
                    prot_anchor_px,
                    strict_side=not sl_dynamic,
                )
                sl_px = self._make_positive_price(inst, sl_f)
            if frozen.tp_kind is not None:
                tp_f = _compute_tp_price(
                    frozen.tp_kind,
                    frozen.tp_val,
                    ctx.side,
                    prot_anchor_px,
                    strict_side=not self._tp_dynamic,
                )
                tp_px = self._make_positive_price(inst, tp_f)

            sl_chk = (
                float(sl_px.as_double())
                if (sl_px is not None and not ctx.be_moved and not sl_dynamic)
                else _NAN
            )
            tp_chk = (
                float(tp_px.as_double()) if (tp_px is not None and not self._tp_dynamic) else _NAN
            )
            if _isfinite(sl_chk) or _isfinite(tp_chk):
                check_mode_a_risk_prices(
                    side=ctx.side,
                    entry_ref_px=prot_anchor_px,
                    sl_f=sl_chk,
                    tp_f=tp_chk,
                    symbol=lfsm.symbol,
                )

            if (
                ctx.sl_order_id is None
                and ctx.tp_order_id is None
                and sl_px is not None
                and tp_px is not None
            ):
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
                for prot_ord in oco_orders:
                    check_order_invariants(
                        prot_ord,
                        expected_side=exit_side,
                        expected_reduce_only=True,
                        context=lfsm.symbol,
                        detail="ouo_protection",
                    )
                check_mode_a_lifecycle_invariant(ctx, symbol=lfsm.symbol)
                self._host.submit_order_list(oco_orders)
            else:
                if ctx.sl_order_id is not None or ctx.tp_order_id is not None:
                    self._resize_open_sl_tp(ctx, qty_f, qty_obj, sl_px=sl_px, tp_px=tp_px)
                if ctx.sl_order_id is None and sl_px is not None:
                    self._submit_sl_or_tp(idx, ProtectionSlot.STOP_LOSS, qty_obj, qty_f, sl_px)
                if ctx.tp_order_id is None and tp_px is not None:
                    self._submit_sl_or_tp(idx, ProtectionSlot.TAKE_PROFIT, qty_obj, qty_f, tp_px)

        # 2. Trailing stop protection
        if frozen.trail_kind is not None and _isfinite(frozen.trail_val) and frozen.trail_val > 0.0:
            if self._is_open(ctx.trail_order_id):
                self.safe_modify_order(ctx.trail_order_id, quantity=qty_obj)
                ctx.protected_qty = qty_f
            elif ctx.trail_order_id is None:
                cur_m = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
                ref_px = (
                    _fmax(anchor_px, cur_m)
                    if ctx.side is OrderSide.BUY
                    else _fmin(anchor_px, cur_m)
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
                        ProtectionSlot.TRAILING_STOP,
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

    def _on_canceling_entry_fill(
        self,
        tracking: dict[ClientOrderId, int],
        cid: ClientOrderId,
        idx: int,
        ctx: LifecycleContext,
        event: OrderFilled,
        *,
        is_oco_sibling: bool,
        precomp: PrecomputedTapeState,
        is_live: bool,
    ) -> None:
        if self.is_order_fully_filled(cid):
            tracking.pop(cid, None)
            self._order_to_tradable_idx.pop(cid, None)
        else:
            self.safe_cancel_order(cid)
        iid = self._tradable_inst_ids[idx]
        net_pos = self._host.portfolio.net_position(iid)
        net_qty = float(net_pos)
        if abs(net_qty) <= _QTY_EPS:
            if is_oco_sibling:
                self.cancel_lifecycle_orders(ctx)
            return
        if ctx.state is not LifecycleState.OPEN_PROTECTED:
            self._flatten_stray_fill(
                idx,
                ctx,
                iid,
                net_pos,
                event,
                detail="stray_oco" if is_oco_sibling else "stray_partial",
            )
            return
        actual_side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
        if is_oco_sibling and ctx.side is not None and actual_side is not ctx.side:
            self.cancel_lifecycle_orders(ctx)
            ctx.side = actual_side
            ctx.filled_qty = abs(net_qty)
            self.close_position(idx, reverse_to=None, precomp=precomp, is_live=is_live)
        else:
            ctx.filled_qty = abs(net_qty)
            self.spawn_or_resize_fill_protection(idx, precomp=precomp)

    def on_order_filled(
        self,
        event: OrderFilled,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool = False,
    ) -> None:
        cid = event.client_order_id
        if self._ladder is not None:
            self._ladder.on_order_filled(cid)
            return
        idx = self.resolve_tradable_idx(cid, event.instrument_id)
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx

        if cid == ctx.entry_order_id or cid == ctx.oco_entry_order_id:
            sibling_cid = (
                lfsm.promote_oco_entry()
                if cid == ctx.oco_entry_order_id
                else lfsm.clear_oco_entry()
            )
            ord_obj = self._host.cache.order(cid)
            leaves = float(ord_obj.leaves_qty.as_double()) if ord_obj is not None else 0.0
            prev_state = ctx.state
            lfsm.on_entry_fill(
                fill_qty=float(event.last_qty.as_double()),
                fill_px=float(event.last_px.as_double()),
                leaves_qty=leaves,
                ts_event=int(event.ts_event),
            )
            self._check_lifecycle(lfsm, prev_state)
            if leaves <= _QTY_EPS:
                self._order_to_tradable_idx.pop(cid, None)
            if self._is_open(sibling_cid):
                self._canceling_oco_siblings[sibling_cid] = idx
                self.safe_cancel_order(sibling_cid)
            is_market_sweep = (
                ord_obj is not None and ord_obj.order_type is OrderType.MARKET and leaves > _QTY_EPS
            )
            if not is_market_sweep:
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)
        elif cid in self._canceling_oco_siblings:
            self._on_canceling_entry_fill(
                self._canceling_oco_siblings,
                cid,
                idx,
                ctx,
                event,
                is_oco_sibling=True,
                precomp=precomp,
                is_live=is_live,
            )
        elif cid in self._canceling_partial_entries:
            self._on_canceling_entry_fill(
                self._canceling_partial_entries,
                cid,
                idx,
                ctx,
                event,
                is_oco_sibling=False,
                precomp=precomp,
                is_live=is_live,
            )
        elif cid in self._stray_flatten_cids:
            if self.is_order_fully_filled(cid):
                self._stray_flatten_cids.pop(cid, None)
                self._order_to_tradable_idx.pop(cid, None)
        elif cid == ctx.scale_out_order_id and self.is_order_fully_filled(cid):
            ctx.scale_out_order_id = None
            self._order_to_tradable_idx.pop(cid, None)
        elif cid == ctx.exit_order_id and self.is_order_fully_filled(cid):
            self._order_to_tradable_idx.pop(cid, None)
        else:
            for slot in ProtectionSlot:
                if cid == _get_protection_id(ctx, slot) and self.is_order_fully_filled(cid):
                    self._diagnostics[_PROTECTION_DIAG_KEY[slot]] += 1
                    _set_protection_id(ctx, slot, None)
                    self._pending_modify_req.pop(cid, None)
                    self._order_to_tradable_idx.pop(cid, None)
                    for other in ProtectionSlot:
                        if other is not slot:
                            self.safe_cancel_order(_get_protection_id(ctx, other))
                    return

    def on_order_accepted(self, event: OrderAccepted, *, precomp: PrecomputedTapeState) -> None:
        cid = event.client_order_id
        if self._ladder is not None:
            self._ladder.on_order_accepted(cid)
            return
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
            if ord_obj is not None and bool(getattr(ord_obj, "is_pending_update", False)):
                return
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
        if self._ladder is not None:
            self._ladder.forget(cid)
            return
        idx = self.resolve_tradable_idx(cid, inst_id)
        self._canceling_oco_siblings.pop(cid, None)
        self._canceling_partial_entries.pop(cid, None)
        was_stray = self._stray_flatten_cids.pop(cid, None) is not None
        self._pending_modify_req.pop(cid, None)
        self._order_to_tradable_idx.pop(cid, None)
        if idx is None:
            return
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        net_qty = float(self._host.portfolio.net_position(iid))
        is_flat = abs(net_qty) <= _QTY_EPS
        if was_stray:
            if not is_flat and lfsm.ctx.state in (
                LifecycleState.FLAT_READY,
                LifecycleState.FLAT_LOCKOUT,
            ):
                self._stray_flatten_retry_idxs.add(idx)
            return
        sl_cid = lfsm.ctx.sl_order_id
        tp_cid = lfsm.ctx.tp_order_id
        trail_cid = lfsm.ctx.trail_order_id
        prev_state = lfsm.ctx.state
        outcome = lfsm.on_order_terminated_unfilled(cid, is_position_flat=is_flat)
        if outcome is UnfilledTerminationOutcome.RECOVER_FLAT_POSITION:
            self.handle_position_flat(idx, int(self._host.clock.timestamp_ns()), precomp, is_live)
            return
        if outcome is UnfilledTerminationOutcome.RECOVER_OPEN_POSITION and not is_flat:
            lfsm.ctx.side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            lfsm.ctx.filled_qty = abs(net_qty)
        self._check_lifecycle(lfsm, prev_state)
        match outcome:
            case UnfilledTerminationOutcome.NONE:
                pass
            case UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN:
                self._cancel_orders(sl_cid, tp_cid, trail_cid)
            case UnfilledTerminationOutcome.CANCEL_OCO_SIBLING:
                self.safe_cancel_order(lfsm.ctx.entry_order_id)
            case (
                UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
                | UnfilledTerminationOutcome.RECOVER_OPEN_POSITION
                | UnfilledTerminationOutcome.RECOVER_SCALE_OUT
            ):
                self.spawn_or_resize_fill_protection(idx, precomp=precomp)
