"""Mode B portfolio emergency-stop & two-phase sell-before-buy rebalancer executor."""

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from math import inf as _INF
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any, Protocol, assert_never
lazy from collections.abc import Callable, Mapping
lazy from decimal import Decimal

lazy import numpy as np
lazy from nautilus_trader.common import TimeEvent
lazy from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, TimeInForce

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
    Order,
    OrderKind,
    OrderSpec,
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
    def naughty_emit_operational_event(self, event: str, **fields: Any) -> None: ...
    def naughty_track_order_tca(
        self,
        cid: ClientOrderId,
        *,
        decision_px: float | None,
        reduce_only: bool,
        order_context: str,
        ts_submitted: int | None = None,
    ) -> None: ...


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


class ExecTaskState(StrEnum):
    """Explicit lifecycle state for an in-flight Mode B execution policy task."""

    WORKING = "working"
    CANCELING_FOR_REPRICE = "canceling_for_reprice"
    CANCELING_FOR_FALLBACK = "canceling_for_fallback"
    FALLBACK_MARKET = "fallback_market"
    COMPLETED = "completed"


class _ExecTimerAction(StrEnum):
    """Exhaustive action returned by ``_ActiveExecTask.on_timer()``."""

    NOOP = "noop"
    DISPATCH_TWAP_SLICE = "dispatch_twap_slice"
    CHASE_REPRICE = "chase_reprice"
    FALLBACK_MARKET = "fallback_market"
    CANCEL = "cancel"


class _ExecTerminalAction(StrEnum):
    """Exhaustive action returned by ``_ActiveExecTask.on_terminal()``."""

    CLEAR = "clear"
    HOLD_TWAP = "hold_twap"
    CHASE_REPRICE = "chase_reprice"
    FALLBACK_MARKET = "fallback_market"


@dataclass(slots=True)
class _ActiveExecTask:
    """Explicit FSM for a single leg's post-only, limit-chase, or TWAP execution policy."""

    kind: OrderKind
    phase: RebalancePhase
    leg_idx: int
    side: OrderSide
    reduce_only: bool
    mark_px: float
    is_live: bool
    state: ExecTaskState = ExecTaskState.WORKING
    alert_name: str | None = None
    chases_done: int = 0
    max_chases: int = 0
    alert_interval_ns: int = 0
    fallback_to_market: bool = False
    remaining_slices: list[Any] | None = None

    @classmethod
    def from_policy(
        cls,
        policy: OrderSpec,
        *,
        phase: RebalancePhase,
        leg_idx: int,
        side: OrderSide,
        mark_px: float,
        is_live: bool,
        twap_tail: list[Any] | None = None,
    ) -> _ActiveExecTask | None:
        reduce_only = phase is RebalancePhase.PHASE1_REDUCING
        if twap_tail:
            return cls(
                kind=OrderKind.TWAP,
                phase=phase,
                leg_idx=leg_idx,
                side=side,
                reduce_only=reduce_only,
                mark_px=mark_px,
                is_live=is_live,
                alert_interval_ns=int(policy.twap_interval_secs * 1_000_000_000),
                remaining_slices=twap_tail,
            )
        if policy.kind is OrderKind.LIMIT_CHASE:
            return cls(
                kind=OrderKind.LIMIT_CHASE,
                phase=phase,
                leg_idx=leg_idx,
                side=side,
                reduce_only=reduce_only,
                mark_px=mark_px,
                is_live=is_live,
                max_chases=policy.max_chases,
                alert_interval_ns=int(policy.chase_interval_secs * 1_000_000_000),
                fallback_to_market=policy.fallback_to_market,
            )
        if policy.kind is OrderKind.POST_ONLY and policy.fallback_after_secs is not None:
            return cls(
                kind=OrderKind.POST_ONLY,
                phase=phase,
                leg_idx=leg_idx,
                side=side,
                reduce_only=reduce_only,
                mark_px=mark_px,
                is_live=is_live,
                alert_interval_ns=int(policy.fallback_after_secs * 1_000_000_000),
                fallback_to_market=True,
            )
        return None

    def next_alert_delay_ns(self, *, is_order_open: bool) -> int | None:
        if self.state is not ExecTaskState.WORKING or self.alert_interval_ns <= 0:
            return None
        if self.kind is OrderKind.TWAP:
            return self.alert_interval_ns if self.remaining_slices else None
        return self.alert_interval_ns if is_order_open else None

    def on_timer(self, *, is_order_open: bool) -> _ExecTimerAction:
        if self.state is not ExecTaskState.WORKING:
            return _ExecTimerAction.NOOP
        if self.kind is OrderKind.TWAP:
            if self.remaining_slices:
                return _ExecTimerAction.DISPATCH_TWAP_SLICE
            self.state = ExecTaskState.COMPLETED
            return _ExecTimerAction.NOOP
        if not is_order_open:
            self.state = ExecTaskState.COMPLETED
            return _ExecTimerAction.NOOP
        if self.kind is OrderKind.POST_ONLY:
            self.state = ExecTaskState.CANCELING_FOR_FALLBACK
            return _ExecTimerAction.FALLBACK_MARKET
        if self.kind is OrderKind.LIMIT_CHASE:
            if self.chases_done < self.max_chases:
                self.chases_done += 1
                self.state = ExecTaskState.CANCELING_FOR_REPRICE
                return _ExecTimerAction.CHASE_REPRICE
            if self.fallback_to_market:
                self.state = ExecTaskState.CANCELING_FOR_FALLBACK
                return _ExecTimerAction.FALLBACK_MARKET
            self.state = ExecTaskState.COMPLETED
            return _ExecTimerAction.CANCEL
        self.state = ExecTaskState.COMPLETED
        return _ExecTimerAction.NOOP

    def on_terminal(self, *, is_fill: bool, is_rejected: bool) -> _ExecTerminalAction:
        if self.state is ExecTaskState.CANCELING_FOR_REPRICE:
            if is_fill:
                self.state = ExecTaskState.COMPLETED
                return _ExecTerminalAction.CLEAR
            self.state = ExecTaskState.WORKING
            return _ExecTerminalAction.CHASE_REPRICE
        if self.state is ExecTaskState.CANCELING_FOR_FALLBACK:
            if is_fill:
                self.state = ExecTaskState.COMPLETED
                return _ExecTerminalAction.CLEAR
            self.state = ExecTaskState.FALLBACK_MARKET
            return _ExecTerminalAction.FALLBACK_MARKET
        if self.state is not ExecTaskState.WORKING:
            return _ExecTerminalAction.CLEAR
        if self.kind is OrderKind.TWAP and self.remaining_slices:
            return _ExecTerminalAction.HOLD_TWAP
        if is_rejected and not is_fill and self.fallback_to_market:
            self.state = ExecTaskState.FALLBACK_MARKET
            return _ExecTerminalAction.FALLBACK_MARKET
        self.state = ExecTaskState.COMPLETED
        return _ExecTerminalAction.CLEAR


class _ModeBExecutor:
    """Executes Mode B emergency stops, session flatten, and two-phase rebalancing."""

    __slots__ = (
        "_build_ctx_cb",
        "_diagnostics",
        "_every_ns",
        "_exec_tasks",
        "_exec_timers",
        "_host",
        "_last_precomp",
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
        self._exec_tasks: dict[ClientOrderId, _ActiveExecTask] = {}
        self._exec_timers: dict[str, ClientOrderId] = {}
        self._last_precomp: PrecomputedTapeState | None = None
        self._scratch = _ModeBScratch.allocate(len(tradable_symbols))
        self.next_flatten_ns: int | None = None

    def reset(self) -> None:
        self.cancel_all_timers()
        self._stale_flatten_cids.clear()
        self._exec_tasks.clear()
        self._exec_timers.clear()

    def cancel_all_timers(self) -> None:
        self.cancel_rebalance_timeout_timer()
        for alert_name in list(self._exec_timers):
            _cancel_timer_if_active(self._host.clock, alert_name)
        self._exec_timers.clear()
        for task in self._exec_tasks.values():
            task.alert_name = None

    def cancel_all_exec_tasks(self) -> None:
        for alert_name in list(self._exec_timers):
            _cancel_timer_if_active(self._host.clock, alert_name)
        self._exec_timers.clear()
        self._exec_tasks.clear()

    def _abort_active_rebalance(self) -> None:
        self.cancel_rebalance_timeout_timer()
        self.cancel_all_exec_tasks()
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            for stale_cid in self._rebalancer.reset_to_idle():
                _safe_cancel_order(self._host, stale_cid)

    def _order_policy(self) -> OrderSpec:
        w_spec = self._spec.weights_spec
        return w_spec.order if w_spec is not None else Order.market()

    def _passive_limit_price(
        self,
        meta: Any,
        iid: InstrumentId,
        side: OrderSide,
        mark_px: float,
        offset_bps: float,
    ) -> Any | None:
        base_px = mark_px
        quote = self._host.cache.quote_tick(iid)
        if quote is not None:
            q_px = (
                float(quote.bid_price.as_double())
                if side is OrderSide.BUY
                else float(quote.ask_price.as_double())
            )
            if _isfinite(q_px) and q_px > 0.0:
                base_px = q_px
        if not (_isfinite(base_px) and base_px > 0.0):
            return None
        factor = (
            (1.0 - offset_bps / 10_000.0)
            if side is OrderSide.BUY
            else (1.0 + offset_bps / 10_000.0)
        )
        raw_px = base_px * factor
        if not (_isfinite(raw_px) and raw_px > 0.0):
            return None
        return meta.inst.make_price(raw_px)

    def _plan_twap_slices(
        self,
        meta: Any,
        total_qty: float | Decimal,
        mark_px: float,
        slices: int,
    ) -> list[Any]:
        total_f, total_obj = _quantize_qty_down(meta, total_qty)
        if total_obj is None or not _meets_min_limits(meta, total_f, mark_px):
            return []
        if slices <= 1:
            return [total_obj]
        per_slice_raw = total_f / float(slices)
        s_f, s_obj = _quantize_qty_down(meta, per_slice_raw)
        if s_obj is None or not _meets_min_limits(meta, s_f, mark_px):
            return [total_obj]
        result: list[Any] = [s_obj] * (slices - 1)
        rem = total_f - s_f * (slices - 1)
        last_f, last_obj = _quantize_qty_down(meta, rem)
        if last_obj is None or not _meets_min_limits(meta, last_f, mark_px):
            return [total_obj]
        result.append(last_obj)
        return result

    def _build_policy_order(
        self,
        *,
        leg_idx: int,
        side: OrderSide,
        qty_obj: Any,
        mark_px: float,
        reduce_only: bool,
        force_market: bool = False,
        policy: OrderSpec | None = None,
    ) -> Any:
        iid = self._tradable_inst_ids[leg_idx]
        spec = self._order_policy() if policy is None else policy
        use_limit = not force_market and (
            spec.kind in (OrderKind.POST_ONLY, OrderKind.LIMIT_CHASE)
            or (spec.kind is OrderKind.TWAP and spec.post_only)
        )
        if use_limit:
            meta = self._valuation.get_inst_meta(leg_idx, self._host.cache)
            limit_px = (
                self._passive_limit_price(meta, iid, side, mark_px, spec.offset_bps)
                if meta is not None
                else None
            )
            if limit_px is not None:
                return self._host.order_factory.limit(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    price=limit_px,
                    time_in_force=TimeInForce.GTC,
                    post_only=spec.post_only,
                    reduce_only=reduce_only,
                )
        return self._host.order_factory.market(
            instrument_id=iid,
            order_side=side,
            quantity=qty_obj,
            reduce_only=reduce_only,
        )

    def transfer_inflight_tasks_to(
        self,
        target: _ModeBExecutor,
        *,
        old_tradable_symbols: tuple[str, ...],
        new_tradable_sym_to_idx: dict[str, int],
    ) -> None:
        """Migrate in-flight execution tasks, timers, and stale-flatten IDs after hot-add."""
        for cid, task in list(self._exec_tasks.items()):
            if task.alert_name is not None:
                _cancel_timer_if_active(self._host.clock, task.alert_name)
                self._exec_timers.pop(task.alert_name, None)
                task.alert_name = None
            self._exec_tasks.pop(cid, None)
            if not (0 <= task.leg_idx < len(old_tradable_symbols)):
                continue
            new_idx = new_tradable_sym_to_idx.get(old_tradable_symbols[task.leg_idx])
            if new_idx is None:
                continue
            task.leg_idx = new_idx
            target._exec_tasks[cid] = task
            delay = task.next_alert_delay_ns(is_order_open=target._host.cache.is_order_open(cid))
            if delay is not None:
                target._schedule_exec_alert(cid, task, delay)
        for old_idx, flat_cid in list(self._stale_flatten_cids.items()):
            if 0 <= old_idx < len(old_tradable_symbols):
                new_idx = new_tradable_sym_to_idx.get(old_tradable_symbols[old_idx])
                if new_idx is not None:
                    target._stale_flatten_cids[new_idx] = flat_cid
        self._stale_flatten_cids.clear()
        self._exec_timers.clear()

    def _schedule_exec_alert(
        self, cid: ClientOrderId, task: _ActiveExecTask, delay_ns: int
    ) -> None:
        if delay_ns <= 0:
            return
        if task.alert_name is not None:
            _cancel_timer_if_active(self._host.clock, task.alert_name)
            self._exec_timers.pop(task.alert_name, None)
        alert_name = f"naughty_mb_exec_{cid}"
        _cancel_timer_if_active(self._host.clock, alert_name)
        self._exec_timers[alert_name] = cid
        task.alert_name = alert_name
        self._host.clock.set_time_alert_ns(
            alert_name,
            int(self._host.clock.timestamp_ns()) + delay_ns,
            self._on_exec_alert,
        )

    def _clear_exec_task(self, cid: ClientOrderId) -> _ActiveExecTask | None:
        task = self._exec_tasks.pop(cid, None)
        if task is not None and task.alert_name is not None:
            _cancel_timer_if_active(self._host.clock, task.alert_name)
            self._exec_timers.pop(task.alert_name, None)
            task.alert_name = None
        return task

    def _phase_pending_set(self, phase: RebalancePhase) -> set[ClientOrderId]:
        ctx = self._rebalancer.ctx
        return ctx.pending_p1_ids if phase is RebalancePhase.PHASE1_REDUCING else ctx.pending_p2_ids

    def _effective_rebalance_timeout_ns(self) -> int:
        if self._rebalance_timeout_ns <= 0:
            return 0
        policy = self._order_policy()
        horizon_secs = 0.0
        if policy.kind is OrderKind.TWAP and policy.twap_slices > 1:
            horizon_secs = (policy.twap_slices - 1) * policy.twap_interval_secs
        elif policy.kind is OrderKind.LIMIT_CHASE:
            horizon_secs = (policy.max_chases + 1) * policy.chase_interval_secs
        elif policy.kind is OrderKind.POST_ONLY and policy.fallback_after_secs is not None:
            horizon_secs = policy.fallback_after_secs
        return self._rebalance_timeout_ns + int(horizon_secs * 1_000_000_000)

    def _fresh_mark_price(self, leg_idx: int, fallback: float) -> float:
        precomp = self._last_precomp
        px = (
            self._valuation.latest_mark_price(
                leg_idx, tape=self._tape, precomp=precomp, cache=self._host.cache
            )
            if precomp is not None
            else fallback
        )
        return px if (_isfinite(px) and px > 0.0) else fallback

    def _settle_phase_if_empty(
        self,
        phase: RebalancePhase,
        *,
        precomp: PrecomputedTapeState | None,
        is_live: bool,
    ) -> bool:
        """Advance or close the active rebalance phase once its pending set drains."""
        if self._phase_pending_set(phase):
            return False
        if phase is RebalancePhase.PHASE1_REDUCING and precomp is not None:
            self.cancel_rebalance_timeout_timer()
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)
        elif phase is RebalancePhase.PHASE2_INCREASING:
            self._rebalancer.ctx.phase = RebalancePhase.IDLE
            if precomp is not None:
                self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
        return True

    def _plan_leg_order(
        self,
        *,
        leg_idx: int,
        meta: Any,
        side: OrderSide,
        qty_raw: float | Decimal,
        mark_px: float,
        reduce_only: bool,
        policy: OrderSpec,
        twap_tails: dict[ClientOrderId, list[Any]],
        check_min_limits: bool = True,
        pre_quantized: tuple[float, Any] | None = None,
    ) -> Any | None:
        """Build the initial order (and optional TWAP slice tail) for a single leg."""
        if policy.kind is OrderKind.TWAP:
            slices = self._plan_twap_slices(meta, qty_raw, mark_px, policy.twap_slices)
            if not slices:
                return None
            ord_obj = self._build_policy_order(
                leg_idx=leg_idx,
                side=side,
                qty_obj=slices[0],
                mark_px=mark_px,
                reduce_only=reduce_only,
                policy=policy,
            )
            if len(slices) > 1:
                twap_tails[ord_obj.client_order_id] = slices[1:]
            return ord_obj

        if pre_quantized is not None:
            q_f, q_obj = pre_quantized
        else:
            q_f, q_obj = _quantize_qty_down(meta, qty_raw)
            if q_obj is None or q_f <= _QTY_EPS:
                return None
            if check_min_limits and not _meets_min_limits(meta, q_f, mark_px):
                return None
        return self._build_policy_order(
            leg_idx=leg_idx,
            side=side,
            qty_obj=q_obj,
            mark_px=mark_px,
            reduce_only=reduce_only,
            policy=policy,
        )

    def _submit_followup_order(
        self,
        old_cid: ClientOrderId,
        task: _ActiveExecTask,
        *,
        qty_obj: Any,
        force_market: bool,
        cancel_old: bool,
        discard_old_pending: bool = False,
    ) -> None:
        ctx = self._rebalancer.ctx
        leg_ctx = ctx.legs[task.leg_idx]
        if (
            not self._host.naughty_can_open_positions()
            or leg_ctx.stop_close_order_id is not None
            or (
                task.phase is RebalancePhase.PHASE2_INCREASING
                and leg_ctx.state is not StopCooldownState.ACTIVE
            )
        ):
            task.state = ExecTaskState.COMPLETED
            if discard_old_pending:
                self._phase_pending_set(task.phase).discard(old_cid)
            self._settle_phase_if_empty(
                task.phase, precomp=self._last_precomp, is_live=task.is_live
            )
            return
        px = self._fresh_mark_price(task.leg_idx, task.mark_px)
        new_ord = self._build_policy_order(
            leg_idx=task.leg_idx,
            side=task.side,
            qty_obj=qty_obj,
            mark_px=px,
            reduce_only=task.reduce_only,
            force_market=force_market,
        )
        check_mode_b_phase_order(
            new_ord,
            phase=task.phase,
            leg_ctx=ctx.legs[task.leg_idx],
            symbol=self._tradable_symbols[task.leg_idx],
        )
        new_cid = new_ord.client_order_id
        pending_ids = self._phase_pending_set(task.phase)
        pending_ids.add(new_cid)
        if discard_old_pending:
            pending_ids.discard(old_cid)
        if task.state is ExecTaskState.WORKING and (
            task.kind is OrderKind.LIMIT_CHASE or bool(task.remaining_slices)
        ):
            self._exec_tasks[new_cid] = task
        ctx.dispatching_batch = True
        try:
            if cancel_old:
                _safe_cancel_order(self._host, old_cid)
            ctx.legs[task.leg_idx].rebalance_px = px
            self._host.submit_order(new_ord)
        finally:
            ctx.dispatching_batch = False
        if not self._settle_phase_if_empty(
            task.phase, precomp=self._last_precomp, is_live=task.is_live
        ):
            delay = task.next_alert_delay_ns(is_order_open=self._host.cache.is_order_open(new_cid))
            if delay is not None:
                self._schedule_exec_alert(new_cid, task, delay)

    def _replace_working_order(
        self,
        old_cid: ClientOrderId,
        task: _ActiveExecTask,
        *,
        force_market: bool,
        cancel_old: bool,
    ) -> bool:
        if self._rebalancer.ctx.phase is not task.phase:
            return False
        ord_old = self._host.cache.order(old_cid)
        if ord_old is None:
            return False
        leaves_f = float(ord_old.leaves_qty.as_double())
        if leaves_f <= _QTY_EPS:
            return False
        meta = self._valuation.get_inst_meta(task.leg_idx, self._host.cache)
        if meta is None:
            return False
        rem_f, rem_obj = _quantize_qty_down(meta, leaves_f)
        if rem_obj is None or rem_f <= _QTY_EPS:
            return False
        self._submit_followup_order(
            old_cid,
            task,
            qty_obj=rem_obj,
            force_market=force_market,
            cancel_old=cancel_old,
        )
        return True

    def _request_cancel_and_replace(
        self,
        cid: ClientOrderId,
        task: _ActiveExecTask,
        *,
        force_market: bool,
    ) -> None:
        """Cancel a working order and submit its replacement only after cancel is confirmed."""
        self._exec_tasks[cid] = task
        _safe_cancel_order(self._host, cid)
        if cid in self._exec_tasks and not self._host.cache.is_order_open(cid):
            self._exec_tasks.pop(cid, None)
            task.state = ExecTaskState.FALLBACK_MARKET if force_market else ExecTaskState.WORKING
            self._replace_working_order(cid, task, force_market=force_market, cancel_old=False)

    def _on_exec_alert(self, event: TimeEvent) -> None:
        cid = self._exec_timers.pop(str(event.name), None)
        if cid is None:
            return
        task = self._exec_tasks.pop(cid, None)
        if task is None:
            return
        task.alert_name = None
        if self._rebalancer.ctx.phase is not task.phase:
            task.state = ExecTaskState.COMPLETED
            return

        action = task.on_timer(is_order_open=self._host.cache.is_order_open(cid))
        match action:
            case _ExecTimerAction.NOOP:
                return
            case _ExecTimerAction.DISPATCH_TWAP_SLICE:
                assert task.remaining_slices
                next_qty = task.remaining_slices.pop(0)
                if not task.remaining_slices:
                    task.state = ExecTaskState.COMPLETED
                self._submit_followup_order(
                    cid,
                    task,
                    qty_obj=next_qty,
                    force_market=False,
                    cancel_old=False,
                    discard_old_pending=not self._host.cache.is_order_open(cid),
                )
            case _ExecTimerAction.CHASE_REPRICE:
                self._request_cancel_and_replace(cid, task, force_market=False)
            case _ExecTimerAction.FALLBACK_MARKET:
                self._request_cancel_and_replace(cid, task, force_market=True)
            case _ExecTimerAction.CANCEL:
                _safe_cancel_order(self._host, cid)
            case _ as unreachable:
                assert_never(unreachable)

    def _resolve_stop_ref_price(self, iid: InstrumentId, leg_ctx: Any, sl_spec: Any) -> float:
        if (
            sl_spec.ref is StopRef.REBALANCE_PX
            and _isfinite(leg_ctx.rebalance_px)
            and leg_ctx.rebalance_px > 0.0
        ):
            return float(leg_ctx.rebalance_px)
        open_pos = self._host.cache.positions_open(
            instrument_id=iid, strategy_id=self._host.strategy_id
        )
        fallback = _NAN if sl_spec.ref is StopRef.REBALANCE_PX else leg_ctx.rebalance_px
        return float(open_pos[0].avg_px_open) if open_pos else float(fallback)

    def _cancel_resting_stop(self, leg_idx: int) -> None:
        old_cid = self._rebalancer.clear_resting_stop(leg_idx)
        if old_cid is not None:
            _safe_cancel_order(self._host, old_cid)

    def _sync_resting_stops(self, ts_event: int, *, precomp: PrecomputedTapeState) -> None:
        """Maintain venue-side reduce-only StopMarketOrders for Mode B legs when resting=True."""
        sl_spec = self._spec.stop_loss_spec
        if sl_spec is None or not sl_spec.resting or sl_spec.rule.kind is PriceRuleKind.AT:
            return
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            return
        sl_slot = self._plan.stop_loss_slot
        rebal_legs = self._rebalancer.ctx.legs
        for idx, iid in enumerate(self._tradable_inst_ids):
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                self._cancel_resting_stop(idx)
                continue
            net_pos = self._host.portfolio.net_position(iid)
            net_qty = float(net_pos)
            if abs(net_qty) <= _QTY_EPS:
                self._cancel_resting_stop(idx)
                continue
            meta = self._valuation.get_inst_meta(idx, self._host.cache)
            if meta is None:
                continue
            ref_px = self._resolve_stop_ref_price(iid, leg_ctx, sl_spec)

            sl_px = _compute_sl_price(
                sl_spec.rule.kind,
                precomp.read_float(self._tape, sl_slot, idx),
                OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL,
                ref_px,
            )
            if not (_isfinite(sl_px) and sl_px > 0.0):
                continue
            trig_price = meta.inst.make_price(sl_px)
            abs_pos = abs(net_pos) if isinstance(net_pos, Decimal) else abs(net_qty)
            qty_f, qty_obj = _quantize_qty_down(meta, abs_pos)
            if trig_price is None or qty_obj is None or qty_f <= _QTY_EPS:
                continue
            trig_f = float(trig_price.as_double())
            pos_sign = 1 if net_qty > 0.0 else -1
            if (
                leg_ctx.resting_stop_order_id is not None
                and self._host.cache.is_order_open(leg_ctx.resting_stop_order_id)
                and leg_ctx.resting_stop_side == pos_sign
                and abs(leg_ctx.resting_stop_px - trig_f) <= 1e-12
                and abs(leg_ctx.resting_stop_qty - qty_f) <= _QTY_EPS
            ):
                continue

            self._cancel_resting_stop(idx)
            stop_order = self._host.order_factory.stop_market(
                instrument_id=iid,
                order_side=OrderSide.SELL if pos_sign > 0 else OrderSide.BUY,
                quantity=qty_obj,
                trigger_price=trig_price,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            check_order_invariants(
                stop_order,
                expected_side=OrderSide.SELL if pos_sign > 0 else OrderSide.BUY,
                expected_reduce_only=True,
                context=self._tradable_symbols[idx],
                detail="mode_b_resting_stop",
            )
            self._rebalancer.register_resting_stop(
                leg_idx=idx,
                order_id=stop_order.client_order_id,
                trigger_px=trig_f,
                qty=qty_f,
                position_sign=pos_sign,
            )
            self._host.naughty_track_order_tca(
                stop_order.client_order_id,
                decision_px=trig_f,
                reduce_only=True,
                order_context="stop",
            )
            self._host.submit_order(stop_order)

    def cancel_rebalance_timeout_timer(self) -> None:
        _cancel_timer_if_active(self._host.clock, self._rebalancer.ctx.timeout_alert_name)
        self._rebalancer.ctx.timeout_alert_name = None

    def _portfolio_skew_snapshot(
        self, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> dict[str, float]:
        """Compute current net/gross exposure (USD), equity, and net leverage across Mode B legs."""
        net_usd = 0.0
        gross_usd = 0.0
        for idx, iid in enumerate(self._tradable_inst_ids):
            net_qty = float(self._host.portfolio.net_position(iid))
            if abs(net_qty) <= _QTY_EPS:
                continue
            mark_px = self._valuation.latest_mark_price(
                idx, tape=self._tape, precomp=precomp, cache=self._host.cache
            )
            if not _isfinite(mark_px) or mark_px <= 0.0:
                continue
            meta = self._valuation.get_inst_meta(idx, self._host.cache)
            if meta is None:
                continue
            signed = _unit_notional(meta, mark_px) * net_qty
            net_usd += signed
            gross_usd += abs(signed)
        equity = self._valuation.compute_portfolio_equity(
            portfolio=self._host.portfolio,
            cache=self._host.cache,
            is_live=is_live,
            tape=self._tape,
            precomp=precomp,
        )
        net_lev = (net_usd / equity) if (_isfinite(equity) and equity > 0.0) else 0.0
        return {
            "net_exposure_usd": round(net_usd, 2),
            "gross_exposure_usd": round(gross_usd, 2),
            "equity": round(equity, 2) if _isfinite(equity) else 0.0,
            "net_leverage": round(net_lev, 4),
        }

    def on_rebalance_timeout_alert(
        self, event: TimeEvent, *, precomp: PrecomputedTapeState, is_live: bool
    ) -> None:
        ctx = self._rebalancer.ctx
        if ctx.timeout_alert_name != str(event.name):
            return
        ctx.timeout_alert_name = None
        if ctx.phase is RebalancePhase.PHASE1_REDUCING:
            stale_p1 = list(ctx.pending_p1_ids)
            unfilled_orders = [
                {
                    "client_order_id": str(cid),
                    "symbol": (
                        self._tradable_symbols[task.leg_idx]
                        if (task := self._exec_tasks.get(cid)) is not None
                        else None
                    ),
                }
                for cid in stale_p1
            ]
            ctx.pending_p1_ids.clear()
            ctx.dispatching_batch = True
            try:
                for cid in stale_p1:
                    _safe_cancel_order(self._host, cid)
            finally:
                ctx.dispatching_batch = False
            self._diagnostics["rebalance_timeouts"] += 1
            on_timeout = (
                self._spec.weights_spec.on_timeout
                if self._spec.weights_spec is not None
                else "proceed"
            )
            skew = self._portfolio_skew_snapshot(precomp=precomp, is_live=is_live)
            self._host.naughty_emit_operational_event(
                "rebalance_timeout",
                severity="error" if on_timeout == "abort_increases" else "warning",
                on_timeout=on_timeout,
                unfilled_count=len(unfilled_orders),
                unfilled_orders=unfilled_orders,
                pending_p2_count=len(ctx.pending_p2_targets),
                **skew,
            )
            if on_timeout == "abort_increases":
                self.cancel_all_exec_tasks()
                ctx.pending_p2_targets.clear()
                ctx.pending_p2_ids.clear()
                ctx.phase = RebalancePhase.IDLE
                self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
                return
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)

    def on_order_filled(
        self,
        cid: ClientOrderId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
        ts_event: int | None = None,
    ) -> None:
        self._last_precomp = precomp
        stop_leg = self._rebalancer.leg_for_resting_stop(cid)
        if stop_leg is not None:
            ord_obj = self._host.cache.order(cid)
            if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= _QTY_EPS:
                leg_ctx = self._rebalancer.ctx.legs[stop_leg]
                pos_sign = leg_ctx.resting_stop_side or 1
                self._rebalancer.clear_resting_stop(stop_leg)
                self._diagnostics["stop_hits"] += 1
                eff_ts = int(self._host.clock.timestamp_ns()) if ts_event is None else ts_event
                self._rebalancer.trigger_leg_stop(
                    leg_idx=stop_leg,
                    position_sign=pos_sign,
                    ts_event=eff_ts,
                    close_order_id=None,
                )
                check_mode_b_leg_invariant(leg_ctx, idx=stop_leg)
            return

        ord_obj = self._host.cache.order(cid)
        if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= _QTY_EPS:
            self.on_order_terminal(cid, precomp=precomp, is_live=is_live, is_fill=True)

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
        self._host.naughty_track_order_tca(
            order.client_order_id,
            decision_px=self._fresh_mark_price(idx, _NAN),
            reduce_only=True,
            order_context="stop" if diag_key == "stop_hits" else "flatten",
        )
        self._host.cancel_all_orders(self._tradable_inst_ids[idx])
        self._host.submit_order(order)
        return True

    def _dispatch_phase_orders(
        self,
        phase: RebalancePhase,
        orders: list[tuple[int, float, Any]],
        *,
        twap_tails: dict[ClientOrderId, list[Any]] | None = None,
        is_live: bool = False,
    ) -> None:
        ctx = self._rebalancer.ctx
        policy = self._order_policy()
        is_market = policy.kind is OrderKind.MARKET
        ctx.dispatching_batch = True
        for leg_i, px, ord_obj in orders:
            check_mode_b_phase_order(
                ord_obj,
                phase=phase,
                leg_ctx=ctx.legs[leg_i],
                symbol=self._tradable_symbols[leg_i],
            )
            self._cancel_resting_stop(leg_i)
            ctx.legs[leg_i].rebalance_px = px
            cid = ord_obj.client_order_id
            if not is_market:
                task = _ActiveExecTask.from_policy(
                    policy,
                    phase=phase,
                    leg_idx=leg_i,
                    side=ord_obj.side,
                    mark_px=px,
                    is_live=is_live,
                    twap_tail=twap_tails.get(cid) if twap_tails is not None else None,
                )
                if task is not None:
                    self._exec_tasks[cid] = task
            self._host.naughty_track_order_tca(
                cid,
                decision_px=px,
                reduce_only=bool(getattr(ord_obj, "is_reduce_only", False)),
                order_context=(
                    "rebalance_p1" if phase is RebalancePhase.PHASE1_REDUCING else "rebalance_p2"
                ),
            )
            self._host.submit_order(ord_obj)
        ctx.dispatching_batch = False

        if self._exec_tasks:
            for _, _, ord_obj in orders:
                cid = ord_obj.client_order_id
                task = self._exec_tasks.get(cid)
                if task is None:
                    continue
                delay = task.next_alert_delay_ns(is_order_open=self._host.cache.is_order_open(cid))
                if delay is not None:
                    self._schedule_exec_alert(cid, task, delay)
                else:
                    self._clear_exec_task(cid)

    def on_order_terminal(
        self,
        cid: ClientOrderId,
        *,
        precomp: PrecomputedTapeState,
        is_live: bool,
        is_fill: bool = False,
        is_rejected: bool = False,
    ) -> None:
        self._last_precomp = precomp
        stop_leg = self._rebalancer.leg_for_resting_stop(cid)
        if stop_leg is not None:
            self._rebalancer.clear_resting_stop(stop_leg)
            return

        if self._stale_flatten_cids:
            for leg_i, flat_cid in self._stale_flatten_cids.items():
                if flat_cid == cid:
                    del self._stale_flatten_cids[leg_i]
                    break

        task = self._exec_tasks.get(cid)
        if task is not None:
            match task.on_terminal(is_fill=is_fill, is_rejected=is_rejected):
                case _ExecTerminalAction.HOLD_TWAP:
                    return
                case _ExecTerminalAction.CHASE_REPRICE:
                    self._clear_exec_task(cid)
                    self._replace_working_order(cid, task, force_market=False, cancel_old=False)
                case _ExecTerminalAction.FALLBACK_MARKET:
                    self._clear_exec_task(cid)
                    self._replace_working_order(cid, task, force_market=True, cancel_old=False)
                case _ExecTerminalAction.CLEAR:
                    self._clear_exec_task(cid)
                case _ as unreachable:
                    assert_never(unreachable)

        if self._rebalancer.on_order_terminal(cid):
            self.cancel_rebalance_timeout_timer()
            self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            return
        if self._rebalancer.ctx.phase is RebalancePhase.IDLE:
            self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
        check_mode_b_phase_invariant(self._rebalancer.ctx)

    def check_stale_flattens(self, *, precomp: PrecomputedTapeState) -> None:
        """Immediately flatten any open leg breaching ``stale_expired`` or ``max_stale``."""
        max_sb = self._max_stale_bars
        flatten_stale = self._stale_position == "flatten"
        if not flatten_stale and max_sb is None:
            return
        if (
            max_sb is None
            and precomp.active
            and precomp.row >= 0
            and precomp.any_stale is not None
            and not precomp.any_stale[precomp.row]
        ):
            return
        open_ids = (
            self._valuation.open_inst_ids if self._valuation.venue_meta_list is not None else None
        )
        if open_ids is not None and not open_ids:
            return
        _, _, _, base_stale = precomp.base_step_arrays(self._tape)
        streak_base = precomp.base_missing_streak(self._tape)
        rebal_legs = self._rebalancer.ctx.legs

        for idx, iid in enumerate(self._tradable_inst_ids):
            if open_ids is not None and iid not in open_ids:
                continue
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
        self._last_precomp = precomp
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
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        close_lists = precomp.close_lists if use_precomp else ()
        raw_net_pos: list[Any] = [None] * num_legs

        for idx, iid in enumerate(self._tradable_inst_ids):
            px = close_lists[idx][prow] if use_precomp else _NAN
            if not (0.0 < px < _INF):
                px = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            sc.mark_prices[idx] = px
            if has_open_track and iid not in open_ids:
                continue
            net_pos_obj = self._host.portfolio.net_position(iid)
            raw_net_pos[idx] = net_pos_obj
            sqty = float(net_pos_obj)
            sc.signed_qtys[idx] = sqty
            if abs(sqty) > _QTY_EPS and 0.0 < px < _INF:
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
        uni_lists = precomp.blists[uni_slot] if (use_precomp and uni_slot is not None) else None
        w_lists = precomp.flists[w_slot] if (use_precomp and w_slot is not None) else None
        stale_cids = self._stale_flatten_cids
        for idx, sym in enumerate(self._tradable_symbols):
            if (pending_flat_cid := stale_cids.get(idx)) is not None:
                if self._host.cache.is_order_open(pending_flat_cid):
                    sc.disposition[idx] = LegDisposition.SKIP
                    continue
                del stale_cids[idx]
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
            if uni_slot is not None and not (
                uni_lists[idx][prow]
                if uni_lists is not None
                else precomp.read_bool(self._tape, uni_slot, idx)
            ):
                continue
            if model_targets is not None:
                val = float(model_targets.get(sym, 0.0))
            else:
                assert w_slot is not None
                val = (
                    w_lists[idx][prow]
                    if w_lists is not None
                    else precomp.read_float(self._tape, w_slot, idx)
                )
            sc.raw_weights[idx] = val if _isfinite(val) else 0.0

        sc.eff_weights.fill(0.0)
        rebal_legs = self._rebalancer.ctx.legs
        resolve_eff = self._rebalancer.resolve_effective_weight
        eval_code = int(LegDisposition.EVALUATE)
        for idx in range(num_legs):
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                sc.disposition[idx] = LegDisposition.SKIP
                continue
            if sc.disposition[idx] != eval_code:
                continue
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
        policy = self._order_policy()
        p1_orders: list[tuple[int, float, Any]] = []
        p1_twap_tails: dict[ClientOrderId, list[Any]] = {}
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
                    net_pos_raw = raw_net_pos[idx]
                    assert net_pos_raw is not None
                    if policy.kind is OrderKind.MARKET:
                        ord_p1 = self._build_reduce_only_flatten(idx, net_pos_raw)
                    else:
                        abs_raw = (
                            abs(net_pos_raw)
                            if isinstance(net_pos_raw, Decimal)
                            else abs(float(net_pos_raw))
                        )
                        ord_p1 = self._plan_leg_order(
                            leg_idx=idx,
                            meta=meta,
                            side=OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY,
                            qty_raw=abs_raw,
                            mark_px=px,
                            reduce_only=True,
                            policy=policy,
                            twap_tails=p1_twap_tails,
                            check_min_limits=False,
                        )
                    if ord_p1 is not None:
                        p1_orders.append((idx, px, ord_p1))
                if is_sign_flip and can_open:
                    p2_targets.append((idx, w_tgt))
                continue

            if abs(cur_qty) > _QTY_EPS and abs(w_tgt) < abs(w_act):
                tgt_abs_qty, tgt_obj = _quantize_qty_down(meta, (equity * abs(w_tgt)) / unit_not)
                net_pos_cached = raw_net_pos[idx]
                assert net_pos_cached is not None
                exact_abs_pos = abs(net_pos_cached)
                trim_raw: float | Decimal = (
                    exact_abs_pos - (tgt_obj.as_decimal() if tgt_obj is not None else Decimal(0))
                    if isinstance(exact_abs_pos, Decimal)
                    else abs(cur_qty) - tgt_abs_qty
                )
                ord_p1 = self._plan_leg_order(
                    leg_idx=idx,
                    meta=meta,
                    side=OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY,
                    qty_raw=trim_raw,
                    mark_px=px,
                    reduce_only=True,
                    policy=policy,
                    twap_tails=p1_twap_tails,
                )
                if ord_p1 is None:
                    self._diagnostics["dust_skips"] += 1
                    continue
                p1_orders.append((idx, px, ord_p1))
                continue

            if can_open:
                p2_targets.append((idx, w_tgt))

        if not p1_orders and not p2_targets:
            self._sync_resting_stops(ts_event, precomp=precomp)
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
            self._dispatch_phase_orders(
                RebalancePhase.PHASE1_REDUCING,
                p1_orders,
                twap_tails=p1_twap_tails,
                is_live=is_live,
            )

            if not self._rebalancer.ctx.pending_p1_ids:
                self.execute_phase2_increases(precomp=precomp, is_live=is_live)
            else:
                timeout_ns = self._effective_rebalance_timeout_ns()
                if timeout_ns > 0:
                    alert_name = f"naughty_rebal_timeout_{ts_event}"
                    _cancel_timer_if_active(self._host.clock, alert_name)
                    self._host.clock.set_time_alert_ns(
                        alert_name,
                        int(self._host.clock.timestamp_ns()) + timeout_ns,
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
            self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
            check_mode_b_phase_invariant(ctx)
            return False

        gross_now = (
            self._valuation.current_gross_notional(
                portfolio=self._host.portfolio,
                cache=self._host.cache,
                tape=self._tape,
                precomp=precomp,
            )
            if self._host.naughty_risk_max_gross() is not None
            else 0.0
        )
        pending_batch_notional = 0.0
        policy = self._order_policy()
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        close_lists = precomp.close_lists if use_precomp else ()
        p2_orders: list[tuple[int, float, Any]] = []
        p2_twap_tails: dict[ClientOrderId, list[Any]] = {}
        for leg_i, w_tgt in targets:
            leg_ctx = ctx.legs[leg_i]
            if (
                leg_ctx.stop_close_order_id is not None
                or leg_ctx.state is not StopCooldownState.ACTIVE
            ):
                continue
            meta = self._valuation.get_inst_meta(leg_i, self._host.cache)
            px = close_lists[leg_i][prow] if use_precomp else _NAN
            if not (0.0 < px < _INF):
                px = self._valuation.latest_mark_price(
                    leg_i, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            if meta is None or not (0.0 < px < _INF):
                continue
            iid = self._tradable_inst_ids[leg_i]

            unit_not = _unit_notional(meta, px)
            cur_qty = float(self._host.portfolio.net_position(iid))
            desired_signed_qty = (realized_eq * w_tgt) / unit_not
            delta_signed = desired_signed_qty - cur_qty
            if delta_signed * w_tgt <= 0.0:
                continue

            inc_f, inc_obj = _quantize_qty_down(meta, abs(delta_signed))
            if inc_obj is None or inc_f <= _QTY_EPS or not _meets_min_limits(meta, inc_f, px):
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

            ord_p2 = self._plan_leg_order(
                leg_idx=leg_i,
                meta=meta,
                side=OrderSide.BUY if delta_signed > 0.0 else OrderSide.SELL,
                qty_raw=abs(delta_signed),
                mark_px=px,
                reduce_only=False,
                policy=policy,
                twap_tails=p2_twap_tails,
                pre_quantized=(inc_f, inc_obj),
            )
            if ord_p2 is None:
                self._diagnostics["dust_skips"] += 1
                continue
            p2_orders.append((leg_i, px, ord_p2))

        if not p2_orders:
            ctx.phase = RebalancePhase.IDLE
            self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
            check_mode_b_phase_invariant(ctx)
            return False

        self._valuation.invalidate_step_equity()
        ctx.pending_p2_ids = {ord_obj.client_order_id for _, _, ord_obj in p2_orders}
        self._dispatch_phase_orders(
            RebalancePhase.PHASE2_INCREASING,
            p2_orders,
            twap_tails=p2_twap_tails,
            is_live=is_live,
        )

        if not ctx.pending_p2_ids:
            ctx.phase = RebalancePhase.IDLE
            self._sync_resting_stops(int(self._host.clock.timestamp_ns()), precomp=precomp)
        check_mode_b_rebalancer_invariant(ctx)
        return True

    def check_emergency_stops(self, ts_event: int, *, precomp: PrecomputedTapeState) -> None:
        sl_spec = self._spec.stop_loss_spec
        if sl_spec is None or sl_spec.rule.kind is PriceRuleKind.AT:
            return
        open_ids = (
            self._valuation.open_inst_ids if self._valuation.venue_meta_list is not None else None
        )
        if open_ids is not None and not open_ids:
            return
        _, base_active, _, _ = precomp.base_step_arrays(self._tape)
        sl_slot = self._plan.stop_loss_slot
        rebal_legs = self._rebalancer.ctx.legs
        use_precomp = precomp.active and precomp.row >= 0
        prow = precomp.row
        close_lists = precomp.close_lists if use_precomp else ()
        sl_lists = precomp.flists[sl_slot] if (use_precomp and sl_slot is not None) else None
        is_pct = sl_spec.rule.kind is PriceRuleKind.PCT
        is_rebal_ref = sl_spec.ref is StopRef.REBALANCE_PX
        is_resting = sl_spec.resting

        for idx, iid in enumerate(self._tradable_inst_ids):
            if open_ids is not None and iid not in open_ids:
                continue
            if not base_active[idx]:
                continue
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                continue
            if (
                is_resting
                and leg_ctx.resting_stop_order_id is not None
                and self._host.cache.is_order_open(leg_ctx.resting_stop_order_id)
            ):
                continue
            close_px = close_lists[idx][prow] if use_precomp else _NAN
            if not (0.0 < close_px < _INF):
                close_px = self._valuation.latest_mark_price(
                    idx, tape=self._tape, precomp=precomp, cache=self._host.cache
                )
            if not (0.0 < close_px < _INF):
                continue

            ref_px = leg_ctx.rebalance_px
            if not (is_rebal_ref and 0.0 < ref_px < _INF):
                ref_px = self._resolve_stop_ref_price(iid, leg_ctx, sl_spec)
            if close_px == ref_px or not (0.0 < ref_px < _INF):
                continue

            sl_val = (
                sl_lists[idx][prow]
                if sl_lists is not None
                else precomp.read_float(self._tape, sl_slot, idx)
            )
            if not (0.0 < sl_val < _INF):
                continue

            # A valid strict stop is below its anchor for a long and above it for a short.
            # Only a position on the side implied by the price move can trigger.
            check_long = close_px < ref_px
            if is_pct:
                sl_px = ref_px * (1.0 - sl_val) if check_long else ref_px * (1.0 + sl_val)
            else:
                sl_px = ref_px - sl_val if check_long else ref_px + sl_val
            if not (0.0 < sl_px < _INF) or (sl_px >= ref_px if check_long else sl_px <= ref_px):
                continue
            if not (close_px <= sl_px if check_long else close_px >= sl_px):
                continue

            net_pos = self._host.portfolio.net_position(iid)
            net_qty = float(net_pos)
            if abs(net_qty) <= _QTY_EPS or (net_qty > 0.0) != check_long:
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
