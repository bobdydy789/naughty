"""Mode B portfolio emergency-stop & two-phase sell-before-buy rebalancer executor."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any, Protocol, assert_never
lazy from collections.abc import Callable, Iterator, Mapping
lazy from decimal import Decimal

lazy import numpy as np
lazy from nautilus_trader.common import TimeEvent
lazy from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide

from naughty.compiler._primitives import (
    _QTY_EPS,
    _build_reduce_only_market,
    _cancel_timer_if_active,
    _compute_sl_price,
    _is_timeframe_boundary,
    _meets_min_limits,
    _next_flatten_ts_ns,
    _OmsHostBase,
    _quantize_qty_down,
    _safe_cancel_order,
    _unit_notional,
)
lazy from naughty.compiler.invariants import (
    check_mode_b_cooldown_enforcement,
    check_mode_b_leg_invariant,
    check_mode_b_phase_invariant,
    check_mode_b_phase_order,
    check_mode_b_rebalancer_invariant,
    check_order_invariants,
)
lazy from naughty.compiler.precompute import PrecomputedTapeState
lazy from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM, StopCooldownState
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.compiler.valuation import _PortfolioValuation
lazy from naughty.portfolio import PortfolioContext, PortfolioModel
lazy from naughty.strategy import (
    DriftMode,
    PriceRuleKind,
    StalePositionPolicy,
    StopRef,
    Strategy,
    StrategyPlan,
)


class _ModeBHost(_OmsHostBase, Protocol):
    def cancel_all_orders(self, instrument_id: InstrumentId) -> None: ...
    def close_all_positions(
        self,
        instrument_id: InstrumentId,
        *,
        reduce_only: bool | None = ...,
    ) -> None: ...
    def naughty_can_open_positions(self) -> bool: ...
    def naughty_check_new_order(
        self,
        symbol: str,
        *,
        order_notional: float,
        current_gross_notional: float,
        equity: float,
        is_reduce_only: bool = False,
    ) -> bool: ...


class LegDisposition(IntEnum):
    """Mutually exclusive per-leg disposition for a Mode B rebalance step."""

    EVALUATE = 0
    SKIP = 1
    FORCE_FLATTEN = 2


@dataclass(slots=True)
class _ModeBScratch:
    """Pre-allocated NumPy scratch buffers for Mode B rebalance steps."""

    actual_weights: np.ndarray
    signed_qtys: np.ndarray
    mark_prices: np.ndarray
    raw_weights: np.ndarray
    eff_weights: np.ndarray
    disposition: np.ndarray

    @classmethod
    def allocate(cls, num_tradable: int) -> _ModeBScratch:
        return cls(
            actual_weights=np.zeros(num_tradable, dtype=np.float64),
            signed_qtys=np.zeros(num_tradable, dtype=np.float64),
            mark_prices=np.full(num_tradable, _NAN, dtype=np.float64),
            raw_weights=np.zeros(num_tradable, dtype=np.float64),
            eff_weights=np.zeros(num_tradable, dtype=np.float64),
            disposition=np.zeros(num_tradable, dtype=np.int8),
        )


class _ModeBExecutor:
    """Executes Mode B emergency stops, session flatten, and two-phase rebalancing."""

    __slots__ = (
        "_build_ctx_cb",
        "_diagnostics",
        "_every_ns",
        "_host",
        "_max_stale_bars",
        "_plan",
        "_portfolio_model",
        "_rebalance_timeout_ns",
        "_rebalancer",
        "_scratch",
        "_spec",
        "_stale_flatten_cids",
        "_stale_position",
        "_tape",
        "_timeout_cb",
        "_tradable_inst_ids",
        "_tradable_symbols",
        "_valuation",
        "next_flatten_ns",
    )

    def __init__(
        self,
        *,
        host: _ModeBHost,
        spec: Strategy,
        plan: StrategyPlan,
        tape: CompiledTape,
        valuation: _PortfolioValuation,
        rebalancer: RebalancerFSM,
        portfolio_model: PortfolioModel | None,
        every_ns: int | None,
        rebalance_timeout_ns: int,
        tradable_symbols: tuple[str, ...],
        tradable_inst_ids: tuple[InstrumentId, ...],
        diagnostics: dict[str, int],
        build_ctx_cb: Callable[..., PortfolioContext],
        timeout_cb: Callable[[TimeEvent], None],
        stale_position: StalePositionPolicy = "flatten",
        max_stale_bars: int | None = None,
    ) -> None:
        self._host = host
        self._spec = spec
        self._plan = plan
        self._tape = tape
        self._valuation = valuation
        self._rebalancer = rebalancer
        self._portfolio_model = portfolio_model
        self._every_ns = every_ns
        self._rebalance_timeout_ns = rebalance_timeout_ns
        self._tradable_symbols = tradable_symbols
        self._tradable_inst_ids = tradable_inst_ids
        self._diagnostics = diagnostics
        self._build_ctx_cb = build_ctx_cb
        self._timeout_cb = timeout_cb
        self._stale_position: StalePositionPolicy = stale_position
        self._max_stale_bars: int | None = max_stale_bars
        self._stale_flatten_cids: dict[int, ClientOrderId] = {}
        self._scratch = _ModeBScratch.allocate(len(tradable_symbols))
        self.next_flatten_ns: int | None = None

    def reset(self) -> None:
        self._stale_flatten_cids.clear()

    def _abort_active_rebalance(self) -> None:
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            self.cancel_rebalance_timeout_timer()
            for stale_cid in self._rebalancer.reset_to_idle():
                _safe_cancel_order(self._host, stale_cid)

    def cancel_rebalance_timeout_timer(self) -> None:
        _cancel_timer_if_active(self._host.clock, self._rebalancer.ctx.timeout_alert_name)
        self._rebalancer.ctx.timeout_alert_name = None

    def on_rebalance_timeout_alert(
        self, event: TimeEvent, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        ctx = self._rebalancer.ctx
        if ctx.timeout_alert_name != str(event.name):
            return
        ctx.timeout_alert_name = None
        if ctx.phase is RebalancePhase.PHASE1_REDUCING:
            stale_p1 = list(ctx.pending_p1_ids)
            ctx.pending_p1_ids.clear()
            ctx.dispatching_batch = True
            try:
                for cid in stale_p1:
                    _safe_cancel_order(self._host, cid)
            finally:
                ctx.dispatching_batch = False
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)

    def on_order_filled(
        self, cid: ClientOrderId, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        ord_obj = self._host.cache.order(cid)
        if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= _QTY_EPS:
            self.on_order_terminal(cid, precomp=precomp, is_live=is_live)

    def _build_reduce_only_flatten(
        self, idx: int, net_pos: float | Decimal, *, detail: str | None = None
    ) -> Any | None:
        meta = self._valuation.get_inst_meta(idx, self._host.cache)
        if meta is None:
            return None
        order = _build_reduce_only_market(
            self._host.order_factory, meta, self._tradable_inst_ids[idx], net_pos
        )
        if order is None:
            return None
        if detail is not None:
            check_order_invariants(
                order,
                expected_side=OrderSide.SELL if float(net_pos) > 0.0 else OrderSide.BUY,
                expected_reduce_only=True,
                context=self._tradable_symbols[idx],
                detail=detail,
            )
        return order

    def _submit_reduce_only_flatten(
        self,
        idx: int,
        net_pos: float | Decimal,
        *,
        detail: str,
        diag_key: str,
        on_built: Callable[[ClientOrderId], object],
    ) -> bool:
        order = self._build_reduce_only_flatten(idx, net_pos, detail=detail)
        if order is None:
            return False
        self._valuation.invalidate_step_equity()
        self._diagnostics[diag_key] += 1
        on_built(order.client_order_id)
        self._host.cancel_all_orders(self._tradable_inst_ids[idx])
        self._host.submit_order(order)
        return True

    def _dispatch_phase_orders(
        self, phase: RebalancePhase, orders: list[tuple[int, float, Any]]
    ) -> None:
        ctx = self._rebalancer.ctx
        ctx.dispatching_batch = True
        for leg_i, px, ord_obj in orders:
            check_mode_b_phase_order(
                ord_obj,
                phase=phase,
                leg_ctx=ctx.legs[leg_i],
                symbol=self._tradable_symbols[leg_i],
            )
            ctx.legs[leg_i].rebalance_px = px
            self._host.submit_order(ord_obj)
        ctx.dispatching_batch = False

    def on_order_terminal(
        self, cid: ClientOrderId, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        for leg_i, flat_cid in self._stale_flatten_cids.items():
            if flat_cid == cid:
                del self._stale_flatten_cids[leg_i]
                break
        if self._rebalancer.on_order_terminal(cid):
            self.cancel_rebalance_timeout_timer()
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            return
        check_mode_b_phase_invariant(self._rebalancer.ctx)

    def _iter_open_legs(self) -> Iterator[tuple[int, InstrumentId]]:
        open_ids = (
            self._valuation.open_inst_ids if self._valuation.venue_meta_list is not None else None
        )
        if open_ids is not None and not open_ids:
            return
        for idx, iid in enumerate(self._tradable_inst_ids):
            if open_ids is None or iid in open_ids:
                yield idx, iid

    def check_stale_flattens(self, *, precomp: PrecomputedTapeState) -> None:
        """Immediately flatten any open leg breaching ``stale_expired`` or ``max_stale``."""
        max_sb = self._max_stale_bars
        flatten_stale = self._stale_position == "flatten"
        if not flatten_stale and max_sb is None:
            return
        _, _, _, base_stale = precomp.base_step_arrays(self._tape)
        streak_base = precomp.base_missing_streak(self._tape)
        rebal_legs = self._rebalancer.ctx.legs

        for idx, iid in self._iter_open_legs():
            is_stale_flat = flatten_stale and bool(base_stale[idx])
            is_max_stale = max_sb is not None and int(streak_base[idx]) > max_sb
            if not (is_stale_flat or is_max_stale):
                continue
            if rebal_legs[idx].stop_close_order_id is not None:
                continue
            if (pending_cid := self._stale_flatten_cids.get(idx)) is not None:
                if self._host.cache.is_order_open(pending_cid):
                    continue
                del self._stale_flatten_cids[idx]
            net_pos = self._host.portfolio.net_position(iid)
            if abs(float(net_pos)) <= _QTY_EPS:
                continue
            self._submit_reduce_only_flatten(
                idx,
                net_pos,
                detail="stale_flatten",
                diag_key="universe_drop_exits",
                on_built=lambda cid, i=idx: self._stale_flatten_cids.__setitem__(i, cid),
            )

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        # 1. Emergency .stop_loss(...) on every base step
        if self._spec.stop_loss_spec is not None:
            self.check_emergency_stops(ts_event, precomp=precomp)

        # 1b. Optional session_flatten for Mode B
        if (sf_spec := self._spec.session_flatten_spec) is not None:
            if self.next_flatten_ns is None:
                self.next_flatten_ns = _next_flatten_ts_ns(ts_event, sf_spec)
            elif ts_event >= self.next_flatten_ns:
                self.next_flatten_ns = _next_flatten_ts_ns(ts_event, sf_spec)
                self._abort_active_rebalance()
                flattened = [
                    iid
                    for iid in self._tradable_inst_ids
                    if abs(float(self._host.portfolio.net_position(iid))) > _QTY_EPS
                ]
                for iid in flattened:
                    self._host.cancel_all_orders(iid)
                    self._host.close_all_positions(iid, reduce_only=True)
                if flattened:
                    self._valuation.invalidate_step_equity()
                    self._diagnostics["session_flattens"] += 1
                    return

        # 1c. Immediate stale_expired / Universe.max_stale flatten on every base step
        self.check_stale_flattens(precomp=precomp)

        # 2. Scheduled every= rebalance boundary
        if self._every_ns is not None and not _is_timeframe_boundary(ts_event, self._every_ns):
            return

        w_spec = self._spec.weights_spec
        assert w_spec is not None
        plan = self._plan
        _, base_active, _, base_stale = precomp.base_step_arrays(self._tape)
        streak_base = precomp.base_missing_streak(self._tape)
        max_sb = self._max_stale_bars
        num_legs = len(self._tradable_symbols)

        # Suppress dict basket rebalance if any referenced symbol missed a bar under 'skip'
        if w_spec.is_dict:
            for ref_sym in plan.referenced_symbols:
                ref_idx = self._tape.sym_to_idx[ref_sym]
                if not base_active[ref_idx] and not base_stale[ref_idx]:
                    return
            for idx, sym in enumerate(self._tradable_symbols):
                if base_stale[idx]:
                    continue
                sid = plan.leg_weight_slots[sym]
                if not _isfinite(precomp.read_float(self._tape, sid, idx)):
                    return

        # Cancel stale orders if a previous rebalance cycle is still in-flight
        self._abort_active_rebalance()

        equity = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            is_live=is_live,
            cache_ts_event=ts_event,
            tape=self._tape,
            precomp=precomp,
        )
        if equity <= 0.0:
            return

        sc = self._scratch
        sc.actual_weights.fill(0.0)
        sc.signed_qtys.fill(0.0)
        sc.mark_prices.fill(_NAN)
        has_open_track = self._valuation.venue_meta_list is not None
        open_ids = self._valuation.open_inst_ids
        inv_eq = 1.0 / equity

        for idx, iid in enumerate(self._tradable_inst_ids):
            px = self._valuation.latest_mark_price(
                idx, tape=self._tape, precomp=precomp, cache=self._host.cache
            )
            sc.mark_prices[idx] = px
            if has_open_track and iid not in open_ids:
                continue
            sqty = float(self._host.portfolio.net_position(iid))
            sc.signed_qtys[idx] = sqty
            if abs(sqty) > _QTY_EPS and _isfinite(px) and px > 0.0:
                meta = self._valuation.get_inst_meta(idx, self._host.cache)
                if meta is not None:
                    sc.actual_weights[idx] = (sqty * _unit_notional(meta, px)) * inv_eq

        sc.raw_weights.fill(0.0)
        sc.disposition.fill(LegDisposition.EVALUATE)

        model_targets: Mapping[str, float] | None = None
        if w_spec.is_model:
            assert self._portfolio_model is not None
            ctx = self._build_ctx_cb(
                ts_event,
                equity=equity,
                signed_qtys=sc.signed_qtys,
                actual_weights=sc.actual_weights,
            )
            model_targets = self._portfolio_model.target_weights(ctx)

        uni_slot = plan.universe_where_slot
        w_slot = plan.weights_slot
        for idx, sym in enumerate(self._tradable_symbols):
            if (pending_flat_cid := self._stale_flatten_cids.get(idx)) is not None:
                if self._host.cache.is_order_open(pending_flat_cid):
                    sc.disposition[idx] = LegDisposition.SKIP
                    continue
                del self._stale_flatten_cids[idx]
            is_max_stale = max_sb is not None and int(streak_base[idx]) > max_sb
            if base_stale[idx] or is_max_stale:
                if (is_max_stale or self._stale_position == "flatten") and abs(
                    float(sc.signed_qtys[idx])
                ) > _QTY_EPS:
                    sc.disposition[idx] = LegDisposition.FORCE_FLATTEN
                else:
                    sc.disposition[idx] = LegDisposition.SKIP
                continue
            if w_spec.is_dict:
                sc.raw_weights[idx] = precomp.read_float(
                    self._tape, plan.leg_weight_slots[sym], idx
                )
                continue
            if not base_active[idx]:
                sc.disposition[idx] = LegDisposition.SKIP
                continue
            if uni_slot is not None and not precomp.read_bool(self._tape, uni_slot, idx):
                continue
            if model_targets is not None:
                val = float(model_targets.get(sym, 0.0))
            else:
                assert w_slot is not None
                val = precomp.read_float(self._tape, w_slot, idx)
            sc.raw_weights[idx] = val if _isfinite(val) else 0.0

        sc.eff_weights.fill(0.0)
        rebal_legs = self._rebalancer.ctx.legs
        resolve_eff = self._rebalancer.resolve_effective_weight
        for idx in range(num_legs):
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                sc.disposition[idx] = LegDisposition.SKIP
            match LegDisposition(int(sc.disposition[idx])):
                case LegDisposition.SKIP | LegDisposition.FORCE_FLATTEN:
                    continue
                case LegDisposition.EVALUATE:
                    pass
                case _ as unreachable:
                    assert_never(unreachable)
            if leg_ctx.state is StopCooldownState.ACTIVE:
                sc.eff_weights[idx] = sc.raw_weights[idx]
            else:
                prev_state, prev_sign, prev_ts = (
                    leg_ctx.state,
                    leg_ctx.cooldown_from_sign,
                    leg_ctx.cooldown_ts_event,
                )
                raw_w = float(sc.raw_weights[idx])
                eff_w = resolve_eff(leg_idx=idx, raw_weight=raw_w, ts_event=ts_event)
                check_mode_b_cooldown_enforcement(
                    prev_state=prev_state,
                    cooldown_from_sign=prev_sign,
                    cooldown_ts_event=prev_ts,
                    ts_event=ts_event,
                    raw_weight=raw_w,
                    eff_weight=eff_w,
                    symbol=self._tradable_symbols[idx],
                )
                sc.eff_weights[idx] = eff_w

        # DriftMode filter
        deltas = np.abs(sc.eff_weights - sc.actual_weights)
        active_leg = sc.disposition != LegDisposition.SKIP
        force_flat = sc.disposition == LegDisposition.FORCE_FLATTEN
        if w_spec.always_close_zero:
            zero_close_mask = (
                active_leg
                & (np.abs(sc.eff_weights) <= _QTY_EPS)
                & (np.abs(sc.signed_qtys) > _QTY_EPS)
            )
            force_mask = force_flat | zero_close_mask
        else:
            force_mask = force_flat
        leg_thresh = np.maximum(w_spec.drift, w_spec.rel_drift * np.abs(sc.eff_weights))
        leg_exceeded = active_leg & (deltas >= leg_thresh) & (deltas > _QTY_EPS)

        dm = w_spec.drift_mode
        if dm is DriftMode.PER_LEG:
            rebal_mask = force_mask | leg_exceeded
        elif dm is DriftMode.BASKET_MAX:
            rebal_mask = active_leg if bool(np.any(leg_exceeded)) else force_mask
        else:
            l1_d = float(deltas[active_leg].sum())
            l1_tgt = float(np.abs(sc.eff_weights[active_leg]).sum())
            l1_thresh = max(w_spec.drift, w_spec.rel_drift * l1_tgt)
            rebal_mask = active_leg if (l1_d >= l1_thresh and l1_d > _QTY_EPS) else force_mask

        if not bool(np.any(rebal_mask)):
            return

        can_open = self._host.naughty_can_open_positions()
        p1_orders: list[tuple[int, float, Any]] = []
        p2_targets: list[tuple[int, float]] = []

        for idx in range(num_legs):
            if not rebal_mask[idx]:
                continue
            meta = self._valuation.get_inst_meta(idx, self._host.cache)
            px = float(sc.mark_prices[idx])
            if meta is None or not _isfinite(px) or px <= 0.0:
                continue
            iid = self._tradable_inst_ids[idx]
            cur_qty = float(sc.signed_qtys[idx])
            w_tgt = float(sc.eff_weights[idx])
            w_act = float(sc.actual_weights[idx])
            unit_not = _unit_notional(meta, px)

            is_flat_tgt = abs(w_tgt) <= _QTY_EPS
            is_sign_flip = abs(cur_qty) > _QTY_EPS and (cur_qty * w_tgt < 0.0)
            if is_flat_tgt or is_sign_flip:
                if abs(cur_qty) > _QTY_EPS:
                    ord_p1 = self._build_reduce_only_flatten(
                        idx, self._host.portfolio.net_position(iid)
                    )
                    if ord_p1 is not None:
                        p1_orders.append((idx, px, ord_p1))
                if is_sign_flip and can_open:
                    p2_targets.append((idx, w_tgt))
                continue

            if abs(cur_qty) > _QTY_EPS and abs(w_tgt) < abs(w_act):
                tgt_abs_qty, tgt_obj = _quantize_qty_down(meta, (equity * abs(w_tgt)) / unit_not)
                exact_abs_pos = abs(self._host.portfolio.net_position(iid))
                trim_raw: float | Decimal = (
                    exact_abs_pos - (tgt_obj.as_decimal() if tgt_obj is not None else Decimal(0))
                    if isinstance(exact_abs_pos, Decimal)
                    else abs(cur_qty) - tgt_abs_qty
                )
                trim_f, trim_obj = _quantize_qty_down(meta, trim_raw)
                if trim_obj is None or not _meets_min_limits(meta, trim_f, px):
                    self._diagnostics["dust_skips"] += 1
                    continue
                ord_p1 = self._host.order_factory.market(
                    instrument_id=iid,
                    order_side=OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY,
                    quantity=trim_obj,
                    reduce_only=True,
                )
                p1_orders.append((idx, px, ord_p1))
                continue

            if can_open:
                p2_targets.append((idx, w_tgt))

        if not p1_orders and not p2_targets:
            return

        if p1_orders:
            self._valuation.invalidate_step_equity()
            p1_cids = {ord_obj.client_order_id for _, _, ord_obj in p1_orders}
            self._rebalancer.start_phase1(
                ts_event=ts_event,
                p1_ids=p1_cids,
                p2_targets=p2_targets,
                alert_name=None,
            )
            self._diagnostics["rebalances"] += 1
            self._dispatch_phase_orders(RebalancePhase.PHASE1_REDUCING, p1_orders)

            if not self._rebalancer.ctx.pending_p1_ids:
                self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            else:
                if self._rebalance_timeout_ns > 0:
                    alert_name = f"naughty_rebal_timeout_{ts_event}"
                    _cancel_timer_if_active(self._host.clock, alert_name)
                    self._host.clock.set_time_alert_ns(
                        alert_name,
                        int(self._host.clock.timestamp_ns()) + self._rebalance_timeout_ns,
                        self._timeout_cb,
                    )
                    self._rebalancer.ctx.timeout_alert_name = alert_name
                check_mode_b_rebalancer_invariant(self._rebalancer.ctx)
        else:
            self._rebalancer.start_phase2_direct(ts_event=ts_event, p2_targets=p2_targets)
            if self.execute_phase2_increases(precomp=precomp, is_live=is_live):
                self._diagnostics["rebalances"] += 1

    def execute_phase2_increases(self, *, precomp: PrecomputedTapeState, is_live: bool) -> bool:
        """Size and submit Phase 2 increase orders against realized post-Phase-1 equity."""
        ctx = self._rebalancer.ctx
        ctx.phase = RebalancePhase.PHASE2_INCREASING
        targets = list(ctx.pending_p2_targets)
        ctx.pending_p2_targets.clear()

        if (
            not targets
            or not self._host.naughty_can_open_positions()
            or (
                realized_eq := self._valuation.compute_portfolio_equity(
                    portfolio=self._host.portfolio,
                    cache=self._host.cache,
                    is_live=is_live,
                    tape=self._tape,
                    precomp=precomp,
                )
            )
            <= 0.0
        ):
            ctx.phase = RebalancePhase.IDLE
            check_mode_b_phase_invariant(ctx)
            return False

        gross_now = self._valuation.current_gross_notional(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
        )
        pending_batch_notional = 0.0
        p2_orders: list[tuple[int, float, Any]] = []
        for leg_i, w_tgt in targets:
            leg_ctx = ctx.legs[leg_i]
            if (
                leg_ctx.stop_close_order_id is not None
                or leg_ctx.state is not StopCooldownState.ACTIVE
            ):
                continue
            meta = self._valuation.get_inst_meta(leg_i, self._host.cache)
            px = self._valuation.latest_mark_price(
                leg_i, tape=self._tape, precomp=precomp, cache=self._host.cache
            )
            if meta is None or not _isfinite(px) or px <= 0.0:
                continue
            iid = self._tradable_inst_ids[leg_i]

            unit_not = _unit_notional(meta, px)
            cur_qty = float(self._host.portfolio.net_position(iid))
            desired_signed_qty = (realized_eq * w_tgt) / unit_not
            delta_signed = desired_signed_qty - cur_qty
            if delta_signed * w_tgt <= 0.0:
                continue

            inc_f, inc_obj = _quantize_qty_down(meta, abs(delta_signed))
            if inc_obj is None or not _meets_min_limits(meta, inc_f, px):
                self._diagnostics["dust_skips"] += 1
                continue

            order_notional = inc_f * unit_not
            if not self._host.naughty_check_new_order(
                self._tradable_symbols[leg_i],
                order_notional=order_notional,
                current_gross_notional=gross_now + pending_batch_notional,
                equity=realized_eq,
                is_reduce_only=False,
            ):
                continue
            pending_batch_notional += order_notional

            side = OrderSide.BUY if delta_signed > 0.0 else OrderSide.SELL
            ord_p2 = self._host.order_factory.market(
                instrument_id=iid,
                order_side=side,
                quantity=inc_obj,
                reduce_only=False,
            )
            p2_orders.append((leg_i, px, ord_p2))

        if not p2_orders:
            ctx.phase = RebalancePhase.IDLE
            check_mode_b_phase_invariant(ctx)
            return False

        self._valuation.invalidate_step_equity()
        ctx.pending_p2_ids = {ord_obj.client_order_id for _, _, ord_obj in p2_orders}
        self._dispatch_phase_orders(RebalancePhase.PHASE2_INCREASING, p2_orders)

        if not ctx.pending_p2_ids:
            ctx.phase = RebalancePhase.IDLE
        check_mode_b_rebalancer_invariant(ctx)
        return True

    def check_emergency_stops(self, ts_event: int, *, precomp: PrecomputedTapeState) -> None:
        sl_spec = self._spec.stop_loss_spec
        if sl_spec is None or sl_spec.rule.kind is PriceRuleKind.AT:
            return
        _, base_active, _, _ = precomp.base_step_arrays(self._tape)
        sl_slot = self._plan.stop_loss_slot
        rebal_legs = self._rebalancer.ctx.legs

        for idx, iid in self._iter_open_legs():
            if not base_active[idx]:
                continue
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                continue
            net_pos = self._host.portfolio.net_position(iid)
            net_qty = float(net_pos)
            if abs(net_qty) <= _QTY_EPS:
                continue
            close_px = self._valuation.latest_mark_price(
                idx, tape=self._tape, precomp=precomp, cache=self._host.cache
            )
            if not (_isfinite(close_px) and close_px > 0.0):
                continue

            if (
                sl_spec.ref is StopRef.REBALANCE_PX
                and _isfinite(leg_ctx.rebalance_px)
                and leg_ctx.rebalance_px > 0.0
            ):
                ref_px = leg_ctx.rebalance_px
            else:
                open_pos = self._host.cache.positions_open(
                    instrument_id=iid, strategy_id=self._host.strategy_id
                )
                fallback = _NAN if sl_spec.ref is StopRef.REBALANCE_PX else leg_ctx.rebalance_px
                ref_px = float(open_pos[0].avg_px_open) if open_pos else fallback

            sl_px = _compute_sl_price(
                sl_spec.rule.kind,
                precomp.read_float(self._tape, sl_slot, idx),
                OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL,
                ref_px,
            )
            if not _isfinite(sl_px) or not (
                (close_px <= sl_px) if net_qty > 0.0 else (close_px >= sl_px)
            ):
                continue

            self._submit_reduce_only_flatten(
                idx,
                net_pos,
                detail="emergency_stop",
                diag_key="stop_hits",
                on_built=lambda cid, i=idx, sign=1 if net_qty > 0.0 else -1: (
                    self._rebalancer.trigger_leg_stop(
                        leg_idx=i, position_sign=sign, ts_event=ts_event, close_order_id=cid
                    ),
                    check_mode_b_leg_invariant(rebal_legs[i], idx=i),
                ),
            )
