"""Strategy state serialization, restoration, and live open-state reconciliation."""

from typing import Any
lazy import json
lazy from collections.abc import Callable, Mapping

lazy import numpy as np
lazy from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType, StrategyId

lazy from naughty.compiler._primitives import (
    _DIAGNOSTIC_KEYS,
    _QTY_EPS,
    _STATE_BLOB_KEY,
    _decode_opt_float,
    _encode_opt_float,
    _next_flatten_ts_ns,
    _parse_opt_int,
)
lazy from naughty.compiler.barrier import BarrierFSM, BarrierPhase
lazy from naughty.compiler.hydration import sync_timeframe_bridges
lazy from naughty.compiler.invariants import (
    check_mode_a_lifecycle_invariant,
    check_mode_b_rebalancer_invariant,
)
lazy from naughty.compiler.lifecycle import LifecycleContext, LifecycleFSM, LifecycleState
lazy from naughty.compiler.precompute import PrecomputedTapeState, sync_precomp_final_state_to_tape
lazy from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.portfolio import PortfolioModel
lazy from naughty.strategy import StrategyMode


def _load_2d_array(raw: object, target: np.ndarray, cast_fn: Callable[[Any], Any]) -> None:
    if isinstance(raw, list) and len(raw) == target.shape[0]:
        for r_i, row in enumerate(raw):
            if isinstance(row, list) and len(row) == target.shape[1]:
                for c_i, v in enumerate(row):
                    target[r_i, c_i] = cast_fn(v)


def save_strategy_state(
    *,
    strategy_name: str,
    tape: CompiledTape,
    precomp: PrecomputedTapeState,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    rebalancer: RebalancerFSM,
    mode_b_next_flatten_ns: int | None,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
) -> dict[str, bytes]:
    sync_precomp_final_state_to_tape(precomp, tape)
    payload: dict[str, Any] = {
        "version": 1,
        "strategy_name": strategy_name,
        "last_flushed_ts_event": barrier.ctx.last_flushed_ts_event,
        "prev_close": [
            [_encode_opt_float(float(v)) for v in row] for row in tape.prev_close.tolist()
        ],
        "has_init_bar": tape.has_init_bar.tolist(),
        "step_active": tape.step_active.tolist(),
        "missing_streak": tape.missing_streak.tolist(),
        "bar_is_ffilled": tape.bar_is_ffilled.tolist(),
        "stale_expired": tape.stale_expired.tolist(),
        "active_age": tape.active_age.tolist(),
        "first_valid_ts_ns": tape.first_valid_ts_ns.tolist(),
        "valid_bars_seen": tape.valid_bars_seen.tolist(),
        **tape.dump_stateful_slots(),
        "lifecycles": {
            sym: lfsm.ctx.to_dict() for sym, lfsm in zip(tradable_symbols, lifecycles, strict=True)
        },
        "rebalancer": rebalancer.ctx.to_dict(),
        "mode_b_next_flatten_ns": mode_b_next_flatten_ns,
        "diagnostics": diagnostics,
    }
    if portfolio_model is not None:
        payload["portfolio_model"] = portfolio_model.save_state()
    return {_STATE_BLOB_KEY: json.dumps(payload, allow_nan=False).encode()}


def load_strategy_state(
    state: dict[str, bytes],
    *,
    tape: CompiledTape,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
) -> tuple[bool, int, int | None]:
    """Restore persisted strategy state.

    Returns ``(loaded_ok, last_flushed_ts, mode_b_next_flatten_ns)``.
    """
    raw_bytes = state.get(_STATE_BLOB_KEY)
    if raw_bytes is None:
        return False, -1, None
    payload = json.loads(raw_bytes.decode())
    if not isinstance(payload, Mapping):
        return False, -1, None

    last_ts = int(payload.get("last_flushed_ts_event", -1))
    barrier.ctx.last_flushed_ts_event = last_ts
    if last_ts >= 0:
        barrier.ctx.phase = BarrierPhase.FLUSHED

    _load_2d_array(payload.get("prev_close"), tape.prev_close, _decode_opt_float)
    _load_2d_array(payload.get("has_init_bar"), tape.has_init_bar, bool)
    _load_2d_array(payload.get("step_active"), tape.step_active, bool)
    _load_2d_array(payload.get("missing_streak"), tape.missing_streak, int)
    _load_2d_array(payload.get("bar_is_ffilled"), tape.bar_is_ffilled, bool)
    _load_2d_array(payload.get("stale_expired"), tape.stale_expired, bool)
    _load_2d_array(payload.get("active_age"), tape.active_age, int)
    _load_2d_array(payload.get("first_valid_ts_ns"), tape.first_valid_ts_ns, int)
    _load_2d_array(payload.get("valid_bars_seen"), tape.valid_bars_seen, int)

    tape.load_stateful_slots(payload)
    sync_timeframe_bridges(tape)

    lc_map = payload.get("lifecycles")
    order_to_tradable_idx.clear()
    if isinstance(lc_map, Mapping):
        for idx, (sym, lfsm) in enumerate(zip(tradable_symbols, lifecycles, strict=True)):
            sym_raw = lc_map.get(sym)
            if isinstance(sym_raw, Mapping):
                lfsm.ctx = LifecycleContext.from_dict(sym_raw)
                for cid in lfsm.ctx.tracked_order_ids():
                    order_to_tradable_idx[cid] = idx

    reb_raw = payload.get("rebalancer")
    if isinstance(reb_raw, Mapping):
        rebalancer.ctx.load_from_dict(reb_raw)
        rebalancer.rebuild_stop_index()

    mode_b_next_flatten_ns = _parse_opt_int(payload.get("mode_b_next_flatten_ns"))

    diag_raw = payload.get("diagnostics")
    if isinstance(diag_raw, Mapping):
        for k in (*_DIAGNOSTIC_KEYS, "universe_drop_exits"):
            if k in diag_raw:
                diagnostics[k] = int(diag_raw[k])
        barrier.late_bars = diagnostics["late_bars"]

    if portfolio_model is not None:
        pm_raw = payload.get("portfolio_model")
        if isinstance(pm_raw, Mapping):
            portfolio_model.load_state(pm_raw)

    return True, last_ts, mode_b_next_flatten_ns


def reconcile_open_state(
    *,
    mode: StrategyMode,
    tradable_inst_ids: tuple[InstrumentId, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    loaded_from_state: bool,
    cache: Any,
    portfolio: Any,
    clock: Any,
    strategy_id: StrategyId,
    cancel_order_cb: Callable[[ClientOrderId | None], None] | None = None,
    protect_position_cb: Callable[[int], None] | None = None,
    track_canceling_oco_cb: Callable[[ClientOrderId, int], None] | None = None,
) -> None:
    """Reconcile persisted/fresh OMS FSM state against live venue open positions and orders."""
    del loaded_from_state
    if mode is StrategyMode.MODE_B:
        ctx = rebalancer.ctx
        if ctx.phase is not RebalancePhase.IDLE:
            ctx.pending_p1_ids = {cid for cid in ctx.pending_p1_ids if cache.is_order_open(cid)}
            ctx.pending_p2_ids = {cid for cid in ctx.pending_p2_ids if cache.is_order_open(cid)}
            if (ctx.phase is RebalancePhase.PHASE1_REDUCING and not ctx.pending_p1_ids) or (
                ctx.phase is RebalancePhase.PHASE2_INCREASING and not ctx.pending_p2_ids
            ):
                rebalancer.reset_to_idle()
        changed_stops = False
        for leg in ctx.legs:
            if leg.stop_close_order_id is not None and not cache.is_order_open(
                leg.stop_close_order_id
            ):
                leg.stop_close_order_id = None
                changed_stops = True
        if changed_stops:
            rebalancer.rebuild_stop_index()
        check_mode_b_rebalancer_invariant(ctx)
        return

    resolved_track_oco = track_canceling_oco_cb or getattr(
        getattr(cancel_order_cb, "__self__", None), "track_canceling_oco_sibling", None
    )
    track_oco_fn = resolved_track_oco if callable(resolved_track_oco) else None

    def _cancel_stale(cid: ClientOrderId, sym_idx: int, *, track_oco: bool) -> None:
        if track_oco and track_oco_fn is not None:
            track_oco_fn(cid, sym_idx)
        if cancel_order_cb is not None:
            cancel_order_cb(cid)

    for idx, iid in enumerate(tradable_inst_ids):
        lfsm = lifecycles[idx]
        lctx = lfsm.ctx
        net_qty = float(portfolio.net_position(iid))
        open_orders = cache.orders_open(instrument_id=iid, strategy_id=strategy_id)
        open_by_cid = {o.client_order_id: o for o in open_orders}

        if abs(net_qty) > _QTY_EPS:
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            open_pos = cache.positions_open(instrument_id=iid, strategy_id=strategy_id)
            avg_px = float(open_pos[0].avg_px_open) if open_pos else lctx.avg_entry_px
            parsed_ts = _parse_opt_int(
                getattr(open_pos[0], "ts_opened", None) if open_pos else None
            )
            opened_ts = (
                parsed_ts if parsed_ts is not None and parsed_ts > 0 else int(clock.timestamp_ns())
            )
            was_entry_working = lctx.state is LifecycleState.ENTRY_WORKING
            recovered_from_exit = False

            if was_entry_working:
                sibling_cid = (
                    lfsm.promote_oco_entry()
                    if (lctx.oco_side is side and lctx.oco_entry_order_id is not None)
                    else lfsm.clear_oco_entry()
                )
                if sibling_cid is not None and sibling_cid in open_by_cid:
                    _cancel_stale(sibling_cid, idx, track_oco=True)
                lctx.opened_ts_event = opened_ts
                lctx.hold_bars_elapsed = 0
                if lfsm._session_flatten is not None and opened_ts > 0:
                    lctx.flatten_deadline_ns = _next_flatten_ts_ns(opened_ts, lfsm._session_flatten)
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lctx.lockout_side = None
                lctx.opened_ts_event = opened_ts
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.EXITING, LifecycleState.REVERSING):
                if lctx.exit_order_id is not None and lctx.exit_order_id in open_by_cid:
                    lctx.side = side
                    lctx.filled_qty = abs(net_qty)
                    lctx.avg_entry_px = avg_px
                    order_to_tradable_idx[lctx.exit_order_id] = idx
                    for o in open_orders:
                        if o.client_order_id != lctx.exit_order_id:
                            _cancel_stale(
                                o.client_order_id, idx, track_oco=not bool(o.is_reduce_only)
                            )
                    check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
                    continue
                # Exit order disappeared offline while position remains open: recover protection
                lctx.exit_order_id = None
                lctx.pending_reverse_side = None
                lctx.state = LifecycleState.OPEN_PROTECTED
                recovered_from_exit = True

            lctx.side = side
            lctx.filled_qty = abs(net_qty)
            lctx.avg_entry_px = avg_px

            had_sl = lctx.sl_order_id is not None
            had_tp = lctx.tp_order_id is not None
            had_trail = lctx.trail_order_id is not None

            for attr in (
                "entry_order_id",
                "sl_order_id",
                "tp_order_id",
                "trail_order_id",
                "scale_out_order_id",
            ):
                cid = getattr(lctx, attr)
                if cid is not None and cid not in open_by_cid:
                    setattr(lctx, attr, None)

            for o in open_orders:
                cid = o.client_order_id
                order_to_tradable_idx[cid] = idx
                if not bool(o.is_reduce_only):
                    if cid != lctx.entry_order_id:
                        _cancel_stale(cid, idx, track_oco=True)
                elif o.order_type is OrderType.STOP_MARKET:
                    lctx.sl_order_id = cid
                elif o.order_type is OrderType.LIMIT:
                    lctx.tp_order_id = cid
                elif o.order_type is OrderType.TRAILING_STOP_MARKET:
                    lctx.trail_order_id = cid

            lost_protection = (
                (had_sl and lctx.sl_order_id is None)
                or (had_tp and lctx.tp_order_id is None)
                or (had_trail and lctx.trail_order_id is None)
            )
            if (
                was_entry_working or recovered_from_exit or lost_protection
            ) and protect_position_cb is not None:
                protect_position_cb(idx)
        elif lctx.state is LifecycleState.ENTRY_WORKING:
            primary_open = lctx.entry_order_id is not None and lctx.entry_order_id in open_by_cid
            oco_open = (
                lctx.oco_entry_order_id is not None and lctx.oco_entry_order_id in open_by_cid
            )
            if primary_open and oco_open:
                assert lctx.entry_order_id is not None and lctx.oco_entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                order_to_tradable_idx[lctx.oco_entry_order_id] = idx
            elif primary_open or oco_open:
                should_cancel = oco_open or lctx.oco_entry_order_id is not None
                if oco_open:
                    lfsm.promote_oco_entry()
                else:
                    lfsm.clear_oco_entry()
                assert lctx.entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                if should_cancel and cancel_order_cb is not None:
                    cancel_order_cb(lctx.entry_order_id)
            else:
                if cancel_order_cb is not None:
                    for stale_cid in (lctx.sl_order_id, lctx.tp_order_id, lctx.trail_order_id):
                        if stale_cid is not None and stale_cid in open_by_cid:
                            cancel_order_cb(stale_cid)
                lctx.clear_position_fields()
                lctx.state = LifecycleState.FLAT_READY
        else:
            for o in open_orders:
                _cancel_stale(o.client_order_id, idx, track_oco=not bool(o.is_reduce_only))
            if lctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lfsm.on_position_flat()

        check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
