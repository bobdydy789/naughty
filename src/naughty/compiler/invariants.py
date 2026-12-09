"""Fast runtime OMS invariants enforcing core trading laws for Mode A and Mode B."""

from math import isfinite as _isfinite
from math import isnan as _isnan
from typing import TYPE_CHECKING, Any, Final

from naughty.compiler._primitives import _QTY_EPS
from naughty.compiler.lifecycle import LifecycleContext, LifecycleState
from naughty.compiler.rebalancer import (
    LegStopContext,
    RebalancePhase,
    RebalancerContext,
    StopCooldownState,
)
from naughty.expr import NaughtyError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nautilus_trader.model import OrderSide


class OmsInvariantError(NaughtyError, RuntimeError):
    """Raised when a runtime OMS trading invariant is violated."""


MODE_A_ALLOWED_TRANSITIONS: Final[frozendict[LifecycleState, frozenset[LifecycleState]]] = (
    frozendict(
        {
            LifecycleState.FLAT_READY: frozenset(
                {
                    LifecycleState.FLAT_READY,
                    LifecycleState.ENTRY_WORKING,
                    LifecycleState.OPEN_PROTECTED,
                }
            ),
            LifecycleState.FLAT_LOCKOUT: frozenset(
                {
                    LifecycleState.FLAT_LOCKOUT,
                    LifecycleState.FLAT_READY,
                    LifecycleState.ENTRY_WORKING,
                    LifecycleState.OPEN_PROTECTED,
                }
            ),
            LifecycleState.ENTRY_WORKING: frozenset(
                {
                    LifecycleState.ENTRY_WORKING,
                    LifecycleState.OPEN_PROTECTED,
                    LifecycleState.FLAT_READY,
                    LifecycleState.FLAT_LOCKOUT,
                }
            ),
            LifecycleState.OPEN_PROTECTED: frozenset(
                {
                    LifecycleState.OPEN_PROTECTED,
                    LifecycleState.EXITING,
                    LifecycleState.REVERSING,
                    LifecycleState.FLAT_READY,
                    LifecycleState.FLAT_LOCKOUT,
                }
            ),
            LifecycleState.EXITING: frozenset(
                {
                    LifecycleState.EXITING,
                    LifecycleState.OPEN_PROTECTED,
                    LifecycleState.FLAT_READY,
                    LifecycleState.FLAT_LOCKOUT,
                }
            ),
            LifecycleState.REVERSING: frozenset(
                {
                    LifecycleState.REVERSING,
                    LifecycleState.OPEN_PROTECTED,
                    LifecycleState.FLAT_READY,
                }
            ),
        }
    )
)


def _to_float(val: Any) -> float:
    as_double = getattr(val, "as_double", None)
    return float(as_double()) if callable(as_double) else float(val)


def _order_side(order: Any) -> Any:
    side = getattr(order, "side", None)
    return side if side is not None else getattr(order, "order_side", None)


def _order_reduce_only(order: Any) -> bool | None:
    ro = getattr(order, "is_reduce_only", None)
    if ro is not None:
        return bool(ro)
    ro = getattr(order, "reduce_only", None)
    return bool(ro) if ro is not None else None


def check_order_invariants(
    order: Any,
    *,
    expected_side: OrderSide | None = None,
    expected_reduce_only: bool | None = None,
    context: str = "",
) -> None:
    """Assert finite strictly positive size/prices and side/reduce-only discipline on an order."""
    prefix = f"[{context}] " if context else ""
    qty = getattr(order, "quantity", None)
    if qty is not None:
        qty_f = _to_float(qty)
        if not (_isfinite(qty_f) and qty_f > 0.0):
            raise OmsInvariantError(
                f"{prefix}Order quantity must be finite and > 0, got {qty_f!r}."
            )

    for attr in ("price", "trigger_price", "trailing_offset"):
        raw = getattr(order, attr, None)
        if raw is not None:
            px_f = _to_float(raw)
            if not (_isfinite(px_f) and px_f > 0.0):
                raise OmsInvariantError(
                    f"{prefix}Order {attr} must be finite and > 0, got {px_f!r}."
                )

    if expected_side is not None:
        side = _order_side(order)
        if side is not None and side is not expected_side:
            raise OmsInvariantError(
                f"{prefix}Order side mismatch: expected {expected_side!r}, got {side!r}."
            )

    if expected_reduce_only is not None:
        ro = _order_reduce_only(order)
        if ro is not None and ro is not expected_reduce_only:
            raise OmsInvariantError(
                f"{prefix}Order reduce_only mismatch: expected {expected_reduce_only!r}, "
                f"got {ro!r}."
            )


def check_oco_entry_pair(orders: Sequence[Any], *, symbol: str = "") -> None:
    """Assert OCO entry mutual-exclusion laws on a submitted 2-leg entry order list."""
    prefix = f"[{symbol}] " if symbol else ""
    if len(orders) != 2:
        raise OmsInvariantError(f"{prefix}OCO entry must submit exactly 2 legs, got {len(orders)}.")
    o0, o1 = orders[0], orders[1]
    check_order_invariants(o0, expected_reduce_only=False, context=f"{symbol}:oco_leg0")
    check_order_invariants(o1, expected_reduce_only=False, context=f"{symbol}:oco_leg1")

    s0, s1 = _order_side(o0), _order_side(o1)
    if s0 is None or s1 is None or s0 is s1:
        raise OmsInvariantError(
            f"{prefix}OCO entry legs must have opposite sides, got {s0!r} and {s1!r}."
        )

    cid0 = getattr(o0, "client_order_id", None)
    cid1 = getattr(o1, "client_order_id", None)
    if cid0 is None or cid1 is None or cid0 == cid1:
        raise OmsInvariantError(
            f"{prefix}OCO entry legs must have distinct non-None client_order_ids, "
            f"got {cid0!r} and {cid1!r}."
        )

    ct0 = getattr(o0, "contingency_type", None)
    ct1 = getattr(o1, "contingency_type", None)
    if ct0 is not None and ct1 is not None and (str(ct0) != str(ct1) or "OCO" not in str(ct0)):
        raise OmsInvariantError(
            f"{prefix}OCO entry legs must have OCO contingency_type, got {ct0!r}, {ct1!r}."
        )

    l0 = getattr(o0, "linked_order_ids", None)
    l1 = getattr(o1, "linked_order_ids", None)
    if l0 is not None and cid1 not in l0:
        raise OmsInvariantError(f"{prefix}OCO leg 0 missing link to sibling {cid1!r}.")
    if l1 is not None and cid0 not in l1:
        raise OmsInvariantError(f"{prefix}OCO leg 1 missing link to sibling {cid0!r}.")


def check_mode_a_risk_prices(
    *,
    side: OrderSide,
    entry_ref_px: float,
    sl_f: float,
    tp_f: float,
    symbol: str = "",
) -> None:
    """Assert finite positive entry/SL/TP prices on the proper directional side of entry."""
    prefix = f"[{symbol}] " if symbol else ""
    if not (_isfinite(entry_ref_px) and entry_ref_px > 0.0):
        raise OmsInvariantError(
            f"{prefix}Entry reference price must be finite and > 0, got {entry_ref_px!r}."
        )
    is_buy = side.name == "BUY"
    if not _isnan(sl_f):
        if not (_isfinite(sl_f) and sl_f > 0.0):
            raise OmsInvariantError(f"{prefix}Stop-loss price must be finite > 0, got {sl_f!r}.")
        if (is_buy and sl_f >= entry_ref_px) or (not is_buy and sl_f <= entry_ref_px):
            raise OmsInvariantError(
                f"{prefix}Stop-loss {sl_f} is not on adverse side of "
                f"{side.name} entry {entry_ref_px}."
            )
    if not _isnan(tp_f):
        if not (_isfinite(tp_f) and tp_f > 0.0):
            raise OmsInvariantError(f"{prefix}Take-profit price must be finite > 0, got {tp_f!r}.")
        if (is_buy and tp_f <= entry_ref_px) or (not is_buy and tp_f >= entry_ref_px):
            raise OmsInvariantError(
                f"{prefix}Take-profit {tp_f} is not on favorable side of "
                f"{side.name} entry {entry_ref_px}."
            )


def check_mode_a_entry_notional(
    *,
    qty_f: float,
    unit_notional: float,
    rem_gross: float,
    equity: float,
    max_gross: float,
    symbol: str = "",
) -> None:
    """Assert quantized entry notional is finite, positive, and within remaining gross cap."""
    prefix = f"[{symbol}] " if symbol else ""
    if not (_isfinite(qty_f) and qty_f > 0.0):
        raise OmsInvariantError(f"{prefix}Entry qty must be finite > 0, got {qty_f!r}.")
    if not (_isfinite(unit_notional) and unit_notional > 0.0):
        raise OmsInvariantError(
            f"{prefix}Entry unit notional must be finite > 0, got {unit_notional!r}."
        )
    notional = qty_f * unit_notional
    tol = max(1e-6, 1e-6 * equity * max_gross)
    if notional > rem_gross + tol:
        raise OmsInvariantError(
            f"{prefix}Entry notional {notional:.6f} exceeds remaining gross cap {rem_gross:.6f}."
        )


def check_mode_a_transition(
    prev_state: LifecycleState,
    next_state: LifecycleState,
    *,
    symbol: str = "",
) -> None:
    """Assert Mode A lifecycle transition is permitted by the state graph."""
    allowed = MODE_A_ALLOWED_TRANSITIONS.get(prev_state)
    if allowed is None or next_state not in allowed:
        prefix = f"[{symbol}] " if symbol else ""
        raise OmsInvariantError(
            f"{prefix}Illegal Mode A lifecycle transition: "
            f"{prev_state.value} -> {next_state.value}."
        )


def check_mode_a_lifecycle_invariant(ctx: LifecycleContext, *, symbol: str = "") -> None:
    """Assert structural Mode A ``LifecycleContext`` invariants for every state."""
    prefix = f"[{symbol}] " if symbol else ""
    state = ctx.state

    if state is not LifecycleState.FLAT_LOCKOUT and ctx.lockout_side is not None:
        raise OmsInvariantError(
            f"{prefix}lockout_side={ctx.lockout_side!r} is only valid in FLAT_LOCKOUT, "
            f"got state={state.value}."
        )

    tracked = ctx.tracked_order_ids()
    if len(tracked) != len(set(tracked)):
        raise OmsInvariantError(
            f"{prefix}Duplicate ClientOrderId across tracked lifecycle slots: {tracked!r}."
        )

    match state:
        case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
            if tracked:
                raise OmsInvariantError(
                    f"{prefix}{state.value} must not hold tracked orders, found {tracked!r}."
                )
            if ctx.side is not None or ctx.oco_side is not None:
                raise OmsInvariantError(
                    f"{prefix}{state.value} must have side=None/oco_side=None, "
                    f"got side={ctx.side!r}, oco_side={ctx.oco_side!r}."
                )
            if ctx.pending_reverse_side is not None:
                raise OmsInvariantError(
                    f"{prefix}{state.value} must have pending_reverse_side=None."
                )
            if ctx.filled_qty != 0.0 or ctx.protected_qty != 0.0:
                raise OmsInvariantError(
                    f"{prefix}{state.value} must have zero filled/protected qty, "
                    f"got filled={ctx.filled_qty}, protected={ctx.protected_qty}."
                )
            if ctx.scale_out_done or ctx.be_moved:
                raise OmsInvariantError(
                    f"{prefix}{state.value} must have scale_out_done=False and be_moved=False."
                )

        case LifecycleState.ENTRY_WORKING:
            if ctx.side is None or ctx.entry_order_id is None:
                raise OmsInvariantError(
                    f"{prefix}ENTRY_WORKING requires non-None side and entry_order_id."
                )
            if ctx.exit_order_id is not None or ctx.scale_out_order_id is not None:
                raise OmsInvariantError(
                    f"{prefix}ENTRY_WORKING cannot have exit_order_id or scale_out_order_id."
                )
            if ctx.pending_reverse_side is not None or ctx.filled_qty != 0.0:
                raise OmsInvariantError(
                    f"{prefix}ENTRY_WORKING must have filled_qty=0 and pending_reverse_side=None."
                )
            if ctx.oco_entry_order_id is not None:
                if ctx.oco_side is None or ctx.oco_side is ctx.side:
                    raise OmsInvariantError(
                        f"{prefix}OCO ENTRY_WORKING requires opposite oco_side, "
                        f"got side={ctx.side!r}, oco_side={ctx.oco_side!r}."
                    )
                if (
                    ctx.sl_order_id is not None
                    or ctx.tp_order_id is not None
                    or ctx.trail_order_id is not None
                ):
                    raise OmsInvariantError(
                        f"{prefix}OCO ENTRY_WORKING cannot carry pre-submitted bracket children."
                    )

        case LifecycleState.OPEN_PROTECTED:
            if ctx.side is None:
                raise OmsInvariantError(f"{prefix}OPEN_PROTECTED requires non-None side.")
            if ctx.oco_entry_order_id is not None or ctx.oco_side is not None:
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED violates OCO mutual exclusion: "
                    f"oco_entry_order_id={ctx.oco_entry_order_id!r}, oco_side={ctx.oco_side!r}."
                )
            if ctx.exit_order_id is not None or ctx.pending_reverse_side is not None:
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED cannot hold exit_order_id or pending_reverse_side."
                )
            if not (_isfinite(ctx.filled_qty) and ctx.filled_qty > 0.0):
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED requires finite filled_qty > 0, "
                    f"got {ctx.filled_qty!r}."
                )
            if not (_isfinite(ctx.protected_qty) and ctx.protected_qty >= 0.0):
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED requires finite protected_qty >= 0, "
                    f"got {ctx.protected_qty!r}."
                )
            if not _isnan(ctx.avg_entry_px) and not (
                _isfinite(ctx.avg_entry_px) and ctx.avg_entry_px > 0.0
            ):
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED avg_entry_px must be finite > 0 when set, "
                    f"got {ctx.avg_entry_px!r}."
                )
            if ctx.scale_out_order_id is not None and not ctx.scale_out_done:
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED has scale_out_order_id while scale_out_done is False."
                )
            if ctx.be_moved and not (_isfinite(ctx.be_price) and ctx.be_price > 0.0):
                raise OmsInvariantError(
                    f"{prefix}OPEN_PROTECTED has be_moved=True with invalid "
                    f"be_price={ctx.be_price!r}."
                )

        case LifecycleState.EXITING | LifecycleState.REVERSING:
            if ctx.exit_order_id is None:
                raise OmsInvariantError(f"{prefix}{state.value} requires non-None exit_order_id.")
            if any(
                cid is not None
                for cid in (
                    ctx.entry_order_id,
                    ctx.oco_entry_order_id,
                    ctx.sl_order_id,
                    ctx.tp_order_id,
                    ctx.trail_order_id,
                    ctx.scale_out_order_id,
                )
            ):
                raise OmsInvariantError(
                    f"{prefix}{state.value} must have cleared entry/protection/scale-out IDs."
                )
            if state is LifecycleState.EXITING and ctx.pending_reverse_side is not None:
                raise OmsInvariantError(f"{prefix}EXITING must have pending_reverse_side=None.")
            if state is LifecycleState.REVERSING and ctx.pending_reverse_side is None:
                raise OmsInvariantError(
                    f"{prefix}REVERSING requires non-None pending_reverse_side."
                )


def check_mode_a_slot_cap(
    *,
    occupied_count: int,
    max_slots: int | None,
    pre_occupied: int | None = None,
) -> None:
    """Assert Mode A active slot count never exceeds ``max_slots`` via new entries."""
    if max_slots is None:
        return
    if pre_occupied is not None and pre_occupied > max_slots:
        return
    if occupied_count > max_slots:
        raise OmsInvariantError(
            f"Mode A slot cap violated: occupied={occupied_count} > max_slots={max_slots}."
        )


def check_mode_b_rebalancer_invariant(ctx: RebalancerContext) -> None:
    """Assert Mode B two-phase rebalancer and per-leg emergency-stop cooldown laws."""
    phase = ctx.phase
    if not ctx.pending_p1_ids.isdisjoint(ctx.pending_p2_ids):
        overlap = ctx.pending_p1_ids & ctx.pending_p2_ids
        raise OmsInvariantError(f"Mode B pending P1 and P2 order IDs overlap: {overlap!r}.")

    num_legs = len(ctx.legs)
    for leg_i, w_tgt in ctx.pending_p2_targets:
        if not (0 <= leg_i < num_legs):
            raise OmsInvariantError(
                f"Mode B pending P2 target leg index {leg_i} out of range [0, {num_legs})."
            )
        if not _isfinite(w_tgt):
            raise OmsInvariantError(
                f"Mode B pending P2 target weight must be finite, got {w_tgt!r}."
            )

    match phase:
        case RebalancePhase.IDLE:
            if (
                ctx.pending_p1_ids
                or ctx.pending_p2_ids
                or ctx.pending_p2_targets
                or ctx.timeout_alert_name is not None
                or ctx.dispatching_batch
            ):
                raise OmsInvariantError(
                    "Mode B IDLE phase must have empty pending IDs/targets, no timer, "
                    "and dispatching_batch=False."
                )
        case RebalancePhase.PHASE1_REDUCING:
            if ctx.pending_p2_ids:
                raise OmsInvariantError(
                    f"Mode B PHASE1_REDUCING cannot have pending_p2_ids={ctx.pending_p2_ids!r}."
                )
            if not ctx.dispatching_batch and not ctx.pending_p1_ids:
                raise OmsInvariantError(
                    "Mode B PHASE1_REDUCING requires non-empty pending_p1_ids outside dispatch."
                )
        case RebalancePhase.PHASE2_INCREASING:
            if ctx.pending_p1_ids:
                raise OmsInvariantError(
                    f"Mode B PHASE2_INCREASING cannot have pending_p1_ids={ctx.pending_p1_ids!r}."
                )
            if not ctx.dispatching_batch and not ctx.pending_p2_ids:
                raise OmsInvariantError(
                    "Mode B PHASE2_INCREASING requires non-empty pending_p2_ids outside dispatch."
                )

    for idx, leg in enumerate(ctx.legs):
        if not _isnan(leg.rebalance_px) and not (
            _isfinite(leg.rebalance_px) and leg.rebalance_px > 0.0
        ):
            raise OmsInvariantError(
                f"Mode B leg[{idx}] rebalance_px must be finite > 0 when set, "
                f"got {leg.rebalance_px!r}."
            )
        if leg.state is StopCooldownState.ACTIVE:
            if leg.cooldown_from_sign != 0:
                raise OmsInvariantError(
                    f"Mode B ACTIVE leg[{idx}] must have cooldown_from_sign=0, "
                    f"got {leg.cooldown_from_sign}."
                )
        elif leg.cooldown_from_sign not in (-1, 1) or leg.cooldown_ts_event < 0:
            raise OmsInvariantError(
                f"Mode B cooldown leg[{idx}] ({leg.state.value}) requires cooldown_from_sign "
                f"in (-1, 1) and cooldown_ts_event >= 0, got sign={leg.cooldown_from_sign}, "
                f"ts={leg.cooldown_ts_event}."
            )


def check_mode_b_cooldown_enforcement(
    *,
    prev_state: StopCooldownState,
    cooldown_from_sign: int,
    cooldown_ts_event: int,
    ts_event: int,
    raw_weight: float,
    eff_weight: float,
    symbol: str = "",
) -> None:
    """Assert Mode B emergency-stop cooldown laws on resolved effective target weight."""
    prefix = f"[{symbol}] " if symbol else ""
    if not _isfinite(eff_weight):
        raise OmsInvariantError(
            f"{prefix}Mode B effective weight must be finite, got {eff_weight!r}."
        )
    if prev_state is StopCooldownState.ACTIVE:
        return
    if ts_event <= cooldown_ts_event and eff_weight != 0.0:
        raise OmsInvariantError(
            f"{prefix}Mode B cooldown violated on stop bar (ts={ts_event} <= {cooldown_ts_event}): "
            f"eff_weight={eff_weight!r} must be 0.0."
        )
    if (
        prev_state is StopCooldownState.COOLDOWN_SIGN_FLIP
        and abs(raw_weight) > _QTY_EPS
        and raw_weight * cooldown_from_sign > 0.0
        and eff_weight != 0.0
    ):
        raise OmsInvariantError(
            f"{prefix}Mode B COOLDOWN_SIGN_FLIP violated: raw_weight={raw_weight!r} matches "
            f"stopped sign {cooldown_from_sign}, eff_weight={eff_weight!r} must be 0.0."
        )


def check_mode_b_phase_order(
    order: Any,
    *,
    phase: RebalancePhase,
    leg_ctx: LegStopContext,
    symbol: str = "",
) -> None:
    """Assert Mode B Phase 1/2 order reduce-only discipline and emergency-stop exclusion."""
    prefix = f"[{symbol}] " if symbol else ""
    if phase not in (RebalancePhase.PHASE1_REDUCING, RebalancePhase.PHASE2_INCREASING):
        raise OmsInvariantError(
            f"{prefix}Mode B rebalance order submitted in unexpected phase {phase.value}."
        )
    expected_ro = phase is RebalancePhase.PHASE1_REDUCING
    check_order_invariants(
        order,
        expected_reduce_only=expected_ro,
        context=f"{symbol}:{phase.value}",
    )
    if leg_ctx.stop_close_order_id is not None:
        raise OmsInvariantError(
            f"{prefix}Mode B {phase.value} order submitted while emergency stop close "
            f"{leg_ctx.stop_close_order_id!r} is still open."
        )
    if phase is RebalancePhase.PHASE2_INCREASING and leg_ctx.state is not StopCooldownState.ACTIVE:
        raise OmsInvariantError(
            f"{prefix}Mode B Phase 2 increase submitted while leg is in cooldown "
            f"({leg_ctx.state.value})."
        )


__all__ = [
    "MODE_A_ALLOWED_TRANSITIONS",
    "OmsInvariantError",
    "check_mode_a_entry_notional",
    "check_mode_a_lifecycle_invariant",
    "check_mode_a_risk_prices",
    "check_mode_a_slot_cap",
    "check_mode_a_transition",
    "check_mode_b_cooldown_enforcement",
    "check_mode_b_phase_order",
    "check_mode_b_rebalancer_invariant",
    "check_oco_entry_pair",
    "check_order_invariants",
]
