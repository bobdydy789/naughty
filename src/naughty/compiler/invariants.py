"""Fast runtime OMS invariants enforcing core trading laws for Mode A and Mode B."""

from math import isfinite as _isfinite
from math import isnan as _isnan
from typing import TYPE_CHECKING, Any, Final, NoReturn

lazy from nautilus_trader.model import ContingencyType

from naughty.compiler.lifecycle import LifecycleContext, LifecycleState
from naughty.expr import NaughtyError
lazy from naughty.compiler._primitives import _QTY_EPS
lazy from naughty.compiler.rebalancer import (
    LegStopContext,
    RebalancePhase,
    RebalancerContext,
    StopCooldownState,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nautilus_trader.model import OrderSide


class OmsInvariantError(NaughtyError, RuntimeError):
    """Raised when a runtime OMS trading invariant is violated."""


_FLAT = LifecycleState.FLAT_READY
_LOCK = LifecycleState.FLAT_LOCKOUT
_ENTRY = LifecycleState.ENTRY_WORKING
_OPEN = LifecycleState.OPEN_PROTECTED
_EXIT = LifecycleState.EXITING
_REV = LifecycleState.REVERSING

MODE_A_ALLOWED_TRANSITIONS: Final[frozendict[LifecycleState, frozenset[LifecycleState]]] = (
    frozendict(
        {
            _FLAT: frozenset({_FLAT, _ENTRY, _OPEN}),
            _LOCK: frozenset({_LOCK, _FLAT, _ENTRY, _OPEN}),
            _ENTRY: frozenset({_ENTRY, _OPEN, _FLAT, _LOCK}),
            _OPEN: frozenset({_OPEN, _EXIT, _REV, _FLAT, _LOCK}),
            _EXIT: frozenset({_EXIT, _OPEN, _FLAT, _LOCK}),
            _REV: frozenset({_REV, _OPEN, _FLAT}),
        }
    )
)


def _fail(msg: str, context: str = "", detail: str = "") -> NoReturn:
    tag = ":".join(part for part in (context, detail) if part)
    raise OmsInvariantError(f"[{tag}] {msg}" if tag else msg)


def _check_pos_finite(val: float, label: str, context: str = "", detail: str = "") -> None:
    if not (_isfinite(val) and val > 0.0):
        _fail(f"{label} must be finite and > 0, got {val!r}.", context, detail)


def _to_float(val: Any) -> float:
    as_double = getattr(val, "as_double", None)
    return float(as_double()) if as_double is not None else float(val)


def _order_side(order: Any) -> Any:
    side = getattr(order, "side", None)
    return side if side is not None else getattr(order, "order_side", None)


def _order_reduce_only(order: Any) -> bool | None:
    ro = getattr(order, "is_reduce_only", None)
    if ro is None:
        ro = getattr(order, "reduce_only", None)
    return None if ro is None else bool(ro)


def check_order_invariants(
    order: Any,
    *,
    expected_side: OrderSide | None = None,
    expected_reduce_only: bool | None = None,
    context: str = "",
    detail: str = "",
) -> None:
    """Assert finite strictly positive size/prices and side/reduce-only discipline on an order."""
    qty = getattr(order, "quantity", None)
    if qty is None:
        _fail("Order quantity is missing.", context, detail)
    _check_pos_finite(_to_float(qty), "Order quantity", context, detail)

    for attr in ("price", "trigger_price", "trailing_offset"):
        if (raw := getattr(order, attr, None)) is not None:
            _check_pos_finite(_to_float(raw), f"Order {attr}", context, detail)

    if expected_side is not None and (side := _order_side(order)) is not expected_side:
        _fail(f"Order side mismatch: expected {expected_side!r}, got {side!r}.", context, detail)

    if (
        expected_reduce_only is not None
        and (ro := _order_reduce_only(order)) is not expected_reduce_only
    ):
        _fail(
            f"Order reduce_only mismatch: expected {expected_reduce_only!r}, got {ro!r}.",
            context,
            detail,
        )


def check_oco_entry_pair(orders: Sequence[Any], *, symbol: str = "") -> None:
    """Assert OCO entry mutual-exclusion laws on a submitted 2-leg entry order list."""
    if len(orders) != 2:
        _fail(f"OCO entry must submit exactly 2 legs, got {len(orders)}.", symbol)
    o0, o1 = orders[0], orders[1]
    for leg_idx, order in enumerate(orders):
        check_order_invariants(
            order, expected_reduce_only=False, context=symbol, detail=f"oco_leg{leg_idx}"
        )

    s0, s1 = _order_side(o0), _order_side(o1)
    if s0 is None or s1 is None or s0 is s1:
        _fail(f"OCO entry legs must have opposite sides, got {s0!r} and {s1!r}.", symbol)

    cid0, cid1 = getattr(o0, "client_order_id", None), getattr(o1, "client_order_id", None)
    if cid0 is None or cid1 is None or cid0 == cid1:
        _fail(
            f"OCO entry legs must have distinct non-None client_order_ids, "
            f"got {cid0!r} and {cid1!r}.",
            symbol,
        )

    ct0, ct1 = getattr(o0, "contingency_type", None), getattr(o1, "contingency_type", None)
    if ct0 is not ContingencyType.OCO or ct1 is not ContingencyType.OCO:
        _fail(f"OCO entry legs must have OCO contingency_type, got {ct0!r}, {ct1!r}.", symbol)

    for leg_idx, (order, sibling_cid) in enumerate(((o0, cid1), (o1, cid0))):
        linked = getattr(order, "linked_order_ids", None)
        if not linked or sibling_cid not in linked:
            _fail(f"OCO leg {leg_idx} missing link to sibling {sibling_cid!r}.", symbol)


def check_mode_a_risk_prices(
    *,
    side: OrderSide,
    entry_ref_px: float,
    sl_f: float,
    tp_f: float,
    symbol: str = "",
) -> None:
    """Assert finite positive entry/SL/TP prices on the proper directional side of entry."""
    _check_pos_finite(entry_ref_px, "Entry reference price", symbol)
    is_buy = side.name == "BUY"
    if not _isnan(sl_f):
        _check_pos_finite(sl_f, "Stop-loss price", symbol)
        if (sl_f >= entry_ref_px) if is_buy else (sl_f <= entry_ref_px):
            _fail(
                f"Stop-loss {sl_f} is not on adverse side of {side.name} entry {entry_ref_px}.",
                symbol,
            )
    if not _isnan(tp_f):
        _check_pos_finite(tp_f, "Take-profit price", symbol)
        if (tp_f <= entry_ref_px) if is_buy else (tp_f >= entry_ref_px):
            _fail(
                f"Take-profit {tp_f} is not on favorable side of {side.name} entry {entry_ref_px}.",
                symbol,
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
    _check_pos_finite(qty_f, "Entry qty", symbol)
    _check_pos_finite(unit_notional, "Entry unit notional", symbol)
    notional = qty_f * unit_notional
    if notional > rem_gross + max(1e-6, 1e-6 * equity * max_gross):
        _fail(
            f"Entry notional {notional:.6f} exceeds remaining gross cap {rem_gross:.6f}.",
            symbol,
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
        _fail(
            f"Illegal Mode A lifecycle transition: {prev_state.value} -> {next_state.value}.",
            symbol,
        )


def check_mode_a_lifecycle_invariant(ctx: LifecycleContext, *, symbol: str = "") -> None:
    """Assert structural Mode A ``LifecycleContext`` invariants for every state."""
    state = ctx.state
    if state is not _LOCK and ctx.lockout_side is not None:
        _fail(
            f"lockout_side={ctx.lockout_side!r} is only valid in FLAT_LOCKOUT, "
            f"got state={state.value}.",
            symbol,
        )

    slots = (
        ctx.entry_order_id,
        ctx.oco_entry_order_id,
        ctx.sl_order_id,
        ctx.tp_order_id,
        ctx.trail_order_id,
        ctx.exit_order_id,
        ctx.scale_out_order_id,
    )
    e_id, oco_id, sl_id, tp_id, tr_id, ex_id, so_id = slots

    match state:
        case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
            if any(cid is not None for cid in slots):
                _fail(
                    f"{state.value} must not hold tracked orders, "
                    f"found {ctx.tracked_order_ids()!r}.",
                    symbol,
                )
            if ctx.side is not None or ctx.oco_side is not None:
                _fail(
                    f"{state.value} must have side=None/oco_side=None, "
                    f"got side={ctx.side!r}, oco_side={ctx.oco_side!r}.",
                    symbol,
                )
            if ctx.pending_reverse_side is not None:
                _fail(f"{state.value} must have pending_reverse_side=None.", symbol)
            if ctx.filled_qty != 0.0 or ctx.protected_qty != 0.0:
                _fail(
                    f"{state.value} must have zero filled/protected qty, "
                    f"got filled={ctx.filled_qty}, protected={ctx.protected_qty}.",
                    symbol,
                )
            if ctx.scale_out_done or ctx.be_moved:
                _fail(f"{state.value} must have scale_out_done=False and be_moved=False.", symbol)
            return

        case LifecycleState.EXITING | LifecycleState.REVERSING:
            if ex_id is None:
                _fail(f"{state.value} requires non-None exit_order_id.", symbol)
            if any(cid is not None for cid in (e_id, oco_id, sl_id, tp_id, tr_id, so_id)):
                _fail(f"{state.value} must have cleared entry/protection/scale-out IDs.", symbol)
            if (state is _REV) != (ctx.pending_reverse_side is not None):
                expected = "non-None" if state is _REV else "None"
                _fail(f"{state.value} requires {expected} pending_reverse_side.", symbol)
            return

        case LifecycleState.ENTRY_WORKING:
            if ctx.side is None or e_id is None:
                _fail("ENTRY_WORKING requires non-None side and entry_order_id.", symbol)
            if ex_id is not None or so_id is not None:
                _fail("ENTRY_WORKING cannot have exit_order_id or scale_out_order_id.", symbol)
            if ctx.pending_reverse_side is not None or ctx.filled_qty != 0.0:
                _fail("ENTRY_WORKING must have filled_qty=0 and pending_reverse_side=None.", symbol)
            if oco_id is not None:
                if ctx.oco_side is None or ctx.oco_side is ctx.side:
                    _fail(
                        f"OCO ENTRY_WORKING requires opposite oco_side, "
                        f"got side={ctx.side!r}, oco_side={ctx.oco_side!r}.",
                        symbol,
                    )
                if sl_id is not None or tp_id is not None or tr_id is not None:
                    _fail("OCO ENTRY_WORKING cannot carry pre-submitted bracket children.", symbol)

        case LifecycleState.OPEN_PROTECTED:
            if ctx.side is None:
                _fail("OPEN_PROTECTED requires non-None side.", symbol)
            if oco_id is not None or ctx.oco_side is not None:
                _fail(
                    f"OPEN_PROTECTED violates OCO mutual exclusion: "
                    f"oco_entry_order_id={oco_id!r}, oco_side={ctx.oco_side!r}.",
                    symbol,
                )
            if ex_id is not None or ctx.pending_reverse_side is not None:
                _fail("OPEN_PROTECTED cannot hold exit_order_id or pending_reverse_side.", symbol)
            _check_pos_finite(ctx.filled_qty, "OPEN_PROTECTED filled_qty", symbol)
            if not (_isfinite(ctx.protected_qty) and ctx.protected_qty >= 0.0):
                _fail(
                    f"OPEN_PROTECTED requires finite protected_qty >= 0, "
                    f"got {ctx.protected_qty!r}.",
                    symbol,
                )
            if not _isnan(ctx.avg_entry_px):
                _check_pos_finite(ctx.avg_entry_px, "OPEN_PROTECTED avg_entry_px", symbol)
            if so_id is not None and not ctx.scale_out_done:
                _fail(
                    "OPEN_PROTECTED has scale_out_order_id while scale_out_done is False.", symbol
                )
            if ctx.be_moved:
                _check_pos_finite(ctx.be_price, "OPEN_PROTECTED be_price", symbol)

    # Duplicate ClientOrderId check across active slots (avoid set allocation for <= 2 IDs)
    cids = [c for c in slots if c is not None]
    n_cids = len(cids)
    if (n_cids == 2 and cids[0] == cids[1]) or (n_cids > 2 and n_cids != len(set(cids))):
        _fail(f"Duplicate ClientOrderId across tracked lifecycle slots: {tuple(cids)!r}.", symbol)


def check_mode_a_slot_cap(
    *,
    occupied_count: int,
    max_slots: int | None,
    pre_occupied: int | None = None,
) -> None:
    """Assert Mode A active slot count never exceeds ``max_slots`` via new entries."""
    if max_slots is None or (pre_occupied is not None and pre_occupied > max_slots):
        return
    if occupied_count > max_slots:
        _fail(f"Mode A slot cap violated: occupied={occupied_count} > max_slots={max_slots}.")


def check_mode_b_leg_invariant(leg: LegStopContext, *, idx: int = 0) -> None:
    """Assert O(1) structural invariants on a single Mode B ``LegStopContext``."""
    rebal_px = leg.rebalance_px
    if not _isnan(rebal_px) and not (_isfinite(rebal_px) and rebal_px > 0.0):
        _fail(f"Mode B leg[{idx}] rebalance_px must be finite > 0 when set, got {rebal_px!r}.")
    if leg.state is StopCooldownState.ACTIVE:
        if leg.cooldown_from_sign != 0:
            _fail(
                f"Mode B ACTIVE leg[{idx}] must have cooldown_from_sign=0, "
                f"got {leg.cooldown_from_sign}."
            )
    elif leg.cooldown_from_sign not in (-1, 1) or leg.cooldown_ts_event < 0:
        _fail(
            f"Mode B cooldown leg[{idx}] ({leg.state.value}) requires cooldown_from_sign "
            f"in (-1, 1) and cooldown_ts_event >= 0, got sign={leg.cooldown_from_sign}, "
            f"ts={leg.cooldown_ts_event}."
        )


def check_mode_b_phase_invariant(ctx: RebalancerContext) -> None:
    """Assert O(1) Mode B two-phase rebalancer phase & pending-set invariants."""
    phase = ctx.phase
    if (
        ctx.pending_p1_ids
        and ctx.pending_p2_ids
        and (overlap := ctx.pending_p1_ids & ctx.pending_p2_ids)
    ):
        _fail(f"Mode B pending P1 and P2 order IDs overlap: {overlap!r}.")

    if phase is RebalancePhase.IDLE:
        if (
            ctx.pending_p1_ids
            or ctx.pending_p2_ids
            or ctx.pending_p2_targets
            or ctx.timeout_alert_name is not None
            or ctx.dispatching_batch
        ):
            _fail(
                "Mode B IDLE phase must have empty pending IDs/targets, no timer, "
                "and dispatching_batch=False."
            )
    elif phase in (RebalancePhase.PHASE1_REDUCING, RebalancePhase.PHASE2_INCREASING):
        is_p1 = phase is RebalancePhase.PHASE1_REDUCING
        active_ids, other_ids = (
            (ctx.pending_p1_ids, ctx.pending_p2_ids)
            if is_p1
            else (ctx.pending_p2_ids, ctx.pending_p1_ids)
        )
        if other_ids:
            other_name = "pending_p2_ids" if is_p1 else "pending_p1_ids"
            _fail(f"Mode B {phase.name} cannot have {other_name}={other_ids!r}.")
        if not ctx.dispatching_batch and not active_ids:
            active_name = "pending_p1_ids" if is_p1 else "pending_p2_ids"
            _fail(f"Mode B {phase.name} requires non-empty {active_name} outside dispatch.")


def check_mode_b_rebalancer_invariant(ctx: RebalancerContext) -> None:
    """Assert full Mode B two-phase rebalancer and per-leg emergency-stop cooldown laws."""
    check_mode_b_phase_invariant(ctx)

    num_legs = len(ctx.legs)
    for leg_i, w_tgt in ctx.pending_p2_targets:
        if not (0 <= leg_i < num_legs):
            _fail(f"Mode B pending P2 target leg index {leg_i} out of range [0, {num_legs}).")
        if not _isfinite(w_tgt):
            _fail(f"Mode B pending P2 target weight must be finite, got {w_tgt!r}.")

    for idx, leg in enumerate(ctx.legs):
        check_mode_b_leg_invariant(leg, idx=idx)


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
    if not _isfinite(eff_weight):
        _fail(f"Mode B effective weight must be finite, got {eff_weight!r}.", symbol)
    if prev_state is StopCooldownState.ACTIVE:
        return
    if ts_event <= cooldown_ts_event and eff_weight != 0.0:
        _fail(
            f"Mode B cooldown violated on stop bar (ts={ts_event} <= {cooldown_ts_event}): "
            f"eff_weight={eff_weight!r} must be 0.0.",
            symbol,
        )
    if (
        prev_state is StopCooldownState.COOLDOWN_SIGN_FLIP
        and abs(raw_weight) > _QTY_EPS
        and raw_weight * cooldown_from_sign > 0.0
        and eff_weight != 0.0
    ):
        _fail(
            f"Mode B COOLDOWN_SIGN_FLIP violated: raw_weight={raw_weight!r} "
            f"matches stopped sign {cooldown_from_sign}, eff_weight={eff_weight!r} must be 0.0.",
            symbol,
        )


def check_mode_b_phase_order(
    order: Any,
    *,
    phase: RebalancePhase,
    leg_ctx: LegStopContext,
    symbol: str = "",
) -> None:
    """Assert Mode B Phase 1/2 order reduce-only discipline and emergency-stop exclusion."""
    if phase not in (RebalancePhase.PHASE1_REDUCING, RebalancePhase.PHASE2_INCREASING):
        _fail(f"Mode B rebalance order submitted in unexpected phase {phase.value}.", symbol)
    check_order_invariants(
        order,
        expected_reduce_only=phase is RebalancePhase.PHASE1_REDUCING,
        context=symbol,
        detail=phase.value,
    )
    if leg_ctx.stop_close_order_id is not None:
        _fail(
            f"Mode B {phase.value} order submitted while emergency stop "
            f"close {leg_ctx.stop_close_order_id!r} is still open.",
            symbol,
        )
    if phase is RebalancePhase.PHASE2_INCREASING and leg_ctx.state is not StopCooldownState.ACTIVE:
        _fail(
            f"Mode B Phase 2 increase submitted while leg is in cooldown ({leg_ctx.state.value}).",
            symbol,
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
    "check_mode_b_leg_invariant",
    "check_mode_b_phase_invariant",
    "check_mode_b_phase_order",
    "check_mode_b_rebalancer_invariant",
    "check_oco_entry_pair",
    "check_order_invariants",
]
