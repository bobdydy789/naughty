"""Mode B portfolio emergency-stop & two-phase sell-before-buy rebalancer executor."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, StrategyId

from naughty.compiler._primitives import (
    _QTY_EPS,
    _cancel_timer_if_active,
    _compute_sl_price,
    _InstMeta,
    _is_timeframe_boundary,
    _meets_min_limits,
    _next_flatten_ts_ns,
    _quantize_qty_down,
    _unit_notional,
)
from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM, StopCooldownState
from naughty.strategy import DriftMode, PriceRuleKind, StopRef, Strategy, StrategyPlan

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from nautilus_trader.common import TimeEvent

    from naughty.compiler.precompute import PrecomputedTapeState
    from naughty.compiler.tape import CompiledTape
    from naughty.compiler.valuation import _PortfolioValuation
    from naughty.portfolio import PortfolioContext, PortfolioModel


class _ModeBHost(Protocol):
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
    def cancel_order(self, client_order_id: ClientOrderId) -> None: ...
    def cancel_all_orders(self, instrument_id: InstrumentId) -> None: ...


@dataclass(slots=True)
class _ModeBScratch:
    """Pre-allocated NumPy scratch buffers for Mode B rebalance steps."""

    actual_weights: np.ndarray
    signed_qtys: np.ndarray
    mark_prices: np.ndarray
    raw_weights: np.ndarray
    eff_weights: np.ndarray
    skip_leg: np.ndarray
    force_flatten: np.ndarray

    @classmethod
    def allocate(cls, num_tradable: int) -> _ModeBScratch:
        return cls(
            actual_weights=np.zeros(num_tradable, dtype=np.float64),
            signed_qtys=np.zeros(num_tradable, dtype=np.float64),
            mark_prices=np.full(num_tradable, _NAN, dtype=np.float64),
            raw_weights=np.zeros(num_tradable, dtype=np.float64),
            eff_weights=np.zeros(num_tradable, dtype=np.float64),
            skip_leg=np.zeros(num_tradable, dtype=np.bool_),
            force_flatten=np.zeros(num_tradable, dtype=np.bool_),
        )


class _ModeBExecutor:
    """Executes Mode B emergency stops, session flatten, and two-phase rebalancing."""

    __slots__ = (
        "_build_ctx_cb",
        "_diagnostics",
        "_every_ns",
        "_host",
        "_plan",
        "_portfolio_model",
        "_rebalance_timeout_ns",
        "_rebalancer",
        "_scratch",
        "_spec",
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
        self._scratch = _ModeBScratch.allocate(len(tradable_symbols))
        self.next_flatten_ns: int | None = None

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

    def _safe_cancel_order(self, cid: ClientOrderId | None) -> None:
        if cid is None:
            return
        cache = self._host.cache
        if cache.is_order_open(cid) and not cache.is_order_pending_cancel_local(cid):
            self._host.cancel_order(cid)

    def _build_reduce_only_market(
        self, meta: _InstMeta, iid: InstrumentId, signed_pos: float
    ) -> Any | None:
        _, qty_obj = _quantize_qty_down(meta, abs(signed_pos))
        if qty_obj is None:
            return None
        return self._host.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.SELL if signed_pos > 0.0 else OrderSide.BUY,
            quantity=qty_obj,
            reduce_only=True,
        )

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
            for cid in list(ctx.pending_p1_ids):
                self._safe_cancel_order(cid)
            ctx.pending_p1_ids.clear()
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)

    def evaluate(self, ts_event: int, *, precomp: PrecomputedTapeState, is_live: bool) -> None:
        every_ns = self._every_ns
        if (
            self._spec.stop_loss_spec is None
            and self._spec.session_flatten_spec is None
            and every_ns is not None
            and not _is_timeframe_boundary(ts_event, every_ns)
        ):
            return

        # 1. Emergency .stop_loss(...) on every base step
        if self._spec.stop_loss_spec is not None:
            self.check_emergency_stops(ts_event, precomp=precomp)

        # 1b. Optional session_flatten for Mode B
        if self._spec.session_flatten_spec is not None:
            if self.next_flatten_ns is None:
                self.next_flatten_ns = _next_flatten_ts_ns(
                    ts_event, self._spec.session_flatten_spec
                )
            elif ts_event >= self.next_flatten_ns:
                self.next_flatten_ns = _next_flatten_ts_ns(
                    ts_event, self._spec.session_flatten_spec
                )
                flattened_any = False
                for idx, iid in enumerate(self._tradable_inst_ids):
                    sqty = float(self._host.portfolio.net_position(iid))
                    if abs(sqty) <= _QTY_EPS:
                        continue
                    meta = self._valuation.get_inst_meta(idx, self._host.cache)
                    if meta is None:
                        continue
                    self._host.cancel_all_orders(iid)
                    close_ord = self._build_reduce_only_market(meta, iid, sqty)
                    if close_ord is not None:
                        self._host.submit_order(close_ord)
                        flattened_any = True
                if flattened_any:
                    self._diagnostics["session_flattens"] += 1
                    return

        # 2. Scheduled every= rebalance boundary
        if every_ns is not None and not _is_timeframe_boundary(ts_event, every_ns):
            return

        w_spec = self._spec.weights_spec
        assert w_spec is not None
        plan = self._plan
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        if use_precomp:
            assert precomp.active_base is not None
            assert precomp.stale_base is not None
            base_active = precomp.active_base[prow]
            base_stale = precomp.stale_base[prow]
        else:
            base_idx = self._tape.base_tf_idx
            base_active = self._tape.step_active[base_idx]
            base_stale = self._tape.stale_expired[base_idx]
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
                if not _isfinite(self._read_float(precomp, sid, idx)):
                    return

        # Cancel stale orders if a previous rebalance cycle is still in-flight
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            self.cancel_rebalance_timeout_timer()
            for stale_cid in self._rebalancer.reset_to_idle():
                self._safe_cancel_order(stale_cid)

        equity = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
            is_live=is_live,
            cache_ts_event=ts_event,
        )
        if equity <= 0.0:
            return

        sc = self._scratch
        sc.actual_weights.fill(0.0)
        sc.signed_qtys.fill(0.0)
        sc.mark_prices.fill(_NAN)
        has_open = self._valuation.venue_meta_list is None or bool(self._valuation.open_inst_ids)
        open_ids = self._valuation.open_inst_ids
        use_pos_state = self._valuation.can_use_pos_state()
        open_pos_state = self._valuation.open_pos_state
        precomp_close = precomp.close_lists if use_precomp else None
        inv_eq = 1.0 / equity

        for idx, iid in enumerate(self._tradable_inst_ids):
            px = (
                precomp_close[idx][prow]
                if precomp_close is not None
                else self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            )
            if not (_isfinite(px) and px > 0.0):
                px = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            sc.mark_prices[idx] = px
            if has_open:
                if use_pos_state:
                    pst = open_pos_state.get(idx)
                    if pst is None:
                        continue
                    sqty = pst[0]
                elif self._valuation.venue_meta_list is not None and iid not in open_ids:
                    continue
                else:
                    sqty = float(self._host.portfolio.net_position(iid))
                sc.signed_qtys[idx] = sqty
                if abs(sqty) > _QTY_EPS and _isfinite(px) and px > 0.0:
                    meta = self._valuation.get_inst_meta(idx, self._host.cache)
                    if meta is not None:
                        sc.actual_weights[idx] = (sqty * _unit_notional(meta, px)) * inv_eq

        sc.raw_weights.fill(0.0)
        sc.skip_leg.fill(False)
        sc.force_flatten.fill(False)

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
            if base_stale[idx]:
                if abs(float(sc.signed_qtys[idx])) > _QTY_EPS:
                    sc.raw_weights[idx] = 0.0
                    sc.force_flatten[idx] = True
                else:
                    sc.skip_leg[idx] = True
                continue
            if w_spec.is_dict:
                sc.raw_weights[idx] = self._read_float(precomp, plan.leg_weight_slots[sym], idx)
                continue
            if not base_active[idx]:
                sc.skip_leg[idx] = True
                continue
            if uni_slot is not None and not self._read_bool(precomp, uni_slot, idx):
                sc.raw_weights[idx] = 0.0
                continue
            if model_targets is not None:
                val = float(model_targets.get(sym, 0.0))
            else:
                assert w_slot is not None
                val = self._read_float(precomp, w_slot, idx)
            sc.raw_weights[idx] = val if _isfinite(val) else 0.0

        sc.eff_weights.fill(0.0)
        rebal_legs = self._rebalancer.ctx.legs
        resolve_eff = self._rebalancer.resolve_effective_weight
        for idx in range(num_legs):
            if rebal_legs[idx].stop_close_order_id is not None:
                sc.skip_leg[idx] = True
            if sc.skip_leg[idx]:
                continue
            if sc.force_flatten[idx]:
                sc.eff_weights[idx] = 0.0
                continue
            if rebal_legs[idx].state is StopCooldownState.ACTIVE:
                sc.eff_weights[idx] = sc.raw_weights[idx]
            else:
                sc.eff_weights[idx] = resolve_eff(
                    leg_idx=idx,
                    raw_weight=float(sc.raw_weights[idx]),
                    ts_event=ts_event,
                )

        # DriftMode filter
        deltas = np.abs(sc.eff_weights - sc.actual_weights)
        active_leg = ~sc.skip_leg
        if w_spec.always_close_zero:
            zero_close_mask = (
                active_leg
                & (np.abs(sc.eff_weights) <= _QTY_EPS)
                & (np.abs(sc.actual_weights) > _QTY_EPS)
            )
            force_mask = active_leg & (sc.force_flatten | zero_close_mask)
        else:
            force_mask = active_leg & sc.force_flatten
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

        p1_orders: list[tuple[int, Any]] = []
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
                    ord_p1 = self._build_reduce_only_market(meta, iid, cur_qty)
                    if ord_p1 is not None:
                        p1_orders.append((idx, ord_p1))
                if is_sign_flip:
                    p2_targets.append((idx, w_tgt))
                continue

            if abs(cur_qty) > _QTY_EPS and abs(w_tgt) < abs(w_act):
                tgt_abs_qty, _ = _quantize_qty_down(meta, (equity * abs(w_tgt)) / unit_not)
                trim_f, trim_obj = _quantize_qty_down(meta, abs(cur_qty) - tgt_abs_qty)
                if trim_obj is None or not _meets_min_limits(meta, trim_f, px):
                    self._diagnostics["dust_skips"] += 1
                    continue
                ord_p1 = self._host.order_factory.market(
                    instrument_id=iid,
                    order_side=OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY,
                    quantity=trim_obj,
                    reduce_only=True,
                )
                p1_orders.append((idx, ord_p1))
                continue

            p2_targets.append((idx, w_tgt))

        if not p1_orders and not p2_targets:
            return

        if p1_orders:
            self._valuation.invalidate_step_equity()
            p1_cids = {ord_obj.client_order_id for _, ord_obj in p1_orders}
            self._rebalancer.start_phase1(
                ts_event=ts_event,
                p1_ids=p1_cids,
                p2_targets=p2_targets,
                alert_name=None,
            )
            self._diagnostics["rebalances"] += 1

            self._rebalancer.ctx.dispatching_batch = True
            for leg_i, ord_obj in p1_orders:
                self._rebalancer.ctx.legs[leg_i].rebalance_px = float(sc.mark_prices[leg_i])
                self._host.submit_order(ord_obj)
            self._rebalancer.ctx.dispatching_batch = False

            if not self._rebalancer.ctx.pending_p1_ids:
                self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            elif self._rebalance_timeout_ns > 0:
                alert_name = f"naughty_rebal_timeout_{ts_event}"
                if alert_name in self._host.clock.timer_names():
                    self._host.clock.cancel_timer(alert_name)
                self._host.clock.set_time_alert_ns(
                    alert_name,
                    int(self._host.clock.timestamp_ns()) + self._rebalance_timeout_ns,
                    self._timeout_cb,
                )
                self._rebalancer.ctx.timeout_alert_name = alert_name
        else:
            self._rebalancer.start_phase2_direct(ts_event=ts_event, p2_targets=p2_targets)
            submitted_any = self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            if submitted_any:
                self._diagnostics["rebalances"] += 1

    def execute_phase2_increases(self, *, precomp: PrecomputedTapeState, is_live: bool) -> bool:
        """Size and submit Phase 2 increase orders against realized post-Phase-1 equity."""
        ctx = self._rebalancer.ctx
        ctx.phase = RebalancePhase.PHASE2_INCREASING
        targets = list(ctx.pending_p2_targets)
        ctx.pending_p2_targets.clear()

        if not targets:
            ctx.phase = RebalancePhase.IDLE
            return False

        realized_eq = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            tape=self._tape,
            precomp=precomp,
            is_live=is_live,
        )
        if realized_eq <= 0.0:
            ctx.phase = RebalancePhase.IDLE
            return False

        p2_orders: list[tuple[int, float, Any]] = []
        for leg_i, w_tgt in targets:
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
            return False

        self._valuation.invalidate_step_equity()
        ctx.pending_p2_ids = {ord_obj.client_order_id for _, _, ord_obj in p2_orders}
        ctx.dispatching_batch = True
        for leg_i, px, ord_obj in p2_orders:
            ctx.legs[leg_i].rebalance_px = px
            self._host.submit_order(ord_obj)
        ctx.dispatching_batch = False

        if not ctx.pending_p2_ids:
            ctx.phase = RebalancePhase.IDLE
        return True

    def check_emergency_stops(self, ts_event: int, *, precomp: PrecomputedTapeState) -> None:
        sl_spec = self._spec.stop_loss_spec
        if sl_spec is None or sl_spec.rule.kind is PriceRuleKind.AT:
            return
        if self._valuation.venue_meta_list is not None and not self._valuation.open_inst_ids:
            return

        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        sl_slot = self._plan.stop_loss_slot
        sl_rule_kind = sl_spec.rule.kind
        sl_ref = sl_spec.ref
        rebal_legs = self._rebalancer.ctx.legs
        use_pos_state = self._valuation.can_use_pos_state()

        act_lists = precomp.active_lists if use_precomp else None
        close_lists = precomp.close_lists if use_precomp else None
        sl_cols = precomp.flists[sl_slot] if (use_precomp and sl_slot is not None) else None
        base_active = None if use_precomp else self._tape.step_active[self._tape.base_tf_idx]

        if use_pos_state:
            candidates: list[tuple[int, float, float | None]] = [
                (idx, net_qty, avg_px)
                for idx, (net_qty, avg_px) in self._valuation.open_pos_state.items()
            ]
        else:
            has_open_track = self._valuation.venue_meta_list is not None
            open_ids = self._valuation.open_inst_ids
            candidates = []
            for idx, iid in enumerate(self._tradable_inst_ids):
                if has_open_track and iid not in open_ids:
                    continue
                net_qty = float(self._host.portfolio.net_position(iid))
                if abs(net_qty) > _QTY_EPS:
                    candidates.append((idx, net_qty, None))

        for idx, net_qty, cached_avg_px in candidates:
            if abs(net_qty) <= _QTY_EPS:
                continue
            if act_lists is not None:
                if not act_lists[idx][prow]:
                    continue
            else:
                assert base_active is not None
                if not base_active[idx]:
                    continue
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                continue

            close_px = (
                close_lists[idx][prow]
                if close_lists is not None
                else self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            )
            if not (_isfinite(close_px) and close_px > 0.0):
                close_px = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
                if not (_isfinite(close_px) and close_px > 0.0):
                    continue

            iid = self._tradable_inst_ids[idx]
            if sl_ref is StopRef.REBALANCE_PX:
                ref_px = leg_ctx.rebalance_px
                if not (_isfinite(ref_px) and ref_px > 0.0):
                    ref_px = self._resolve_avg_open_px(iid, cached_avg_px, fallback=_NAN)
            else:
                ref_px = self._resolve_avg_open_px(
                    iid, cached_avg_px, fallback=leg_ctx.rebalance_px
                )

            sl_val = (
                sl_cols[idx][prow]
                if sl_cols is not None
                else self._read_float(precomp, sl_slot, idx)
            )
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            sl_px = _compute_sl_price(sl_rule_kind, sl_val, side, ref_px)
            if not _isfinite(sl_px):
                continue
            if not ((close_px <= sl_px) if net_qty > 0.0 else (close_px >= sl_px)):
                continue

            meta = self._valuation.get_inst_meta(idx, self._host.cache)
            if meta is None:
                continue
            self._host.cancel_all_orders(iid)
            stop_ord = self._build_reduce_only_market(meta, iid, net_qty)
            if stop_ord is None:
                continue
            self._valuation.invalidate_step_equity()
            self._diagnostics["stop_hits"] += 1
            self._rebalancer.trigger_leg_stop(
                leg_idx=idx,
                position_sign=1 if net_qty > 0.0 else -1,
                ts_event=ts_event,
                close_order_id=stop_ord.client_order_id,
            )
            self._host.submit_order(stop_ord)

    def _resolve_avg_open_px(
        self, iid: InstrumentId, cached_avg_px: float | None, *, fallback: float
    ) -> float:
        if cached_avg_px is not None:
            return cached_avg_px if _isfinite(cached_avg_px) else fallback
        open_pos = self._host.cache.positions_open(
            instrument_id=iid, strategy_id=self._host.strategy_id
        )
        return float(open_pos[0].avg_px_open) if open_pos else fallback
