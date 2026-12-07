"""Mode A per-symbol OMS lifecycle state machine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from nautilus_trader.model import ClientOrderId, OrderSide

from naughty.compiler._primitives import (
    _QTY_EPS,
    _decode_opt_float,
    _encode_opt_float,
    _fmt_cid,
    _next_flatten_ts_ns,
    _parse_cid,
)
from naughty.strategy import (
    DurationKind,
    DurationSpec,
    OppositePolicy,
    OrderSpec,
    PriceRuleKind,
    ReenterMode,
    SessionFlattenSpec,
    SideRule,
    StopAnchor,
)
from naughty.strategy.specs import EntryConflictPolicy, _resolve_directional_pair


class LifecycleState(StrEnum):
    """Explicit per-symbol OMS lifecycle state for Mode A discrete trades."""

    FLAT_READY = "flat_ready"
    FLAT_LOCKOUT = "flat_lockout"
    ENTRY_WORKING = "entry_working"
    OPEN_PROTECTED = "open_protected"
    EXITING = "exiting"
    REVERSING = "reversing"


class LifecycleActionKind(StrEnum):
    """Command emitted by ``LifecycleFSM`` step evaluation."""

    NONE = "none"
    CANCEL_EXPIRED_ENTRY = "cancel_expired_entry"
    CLOSE_SIGNAL = "close_signal"
    CLOSE_MAX_HOLD = "close_max_hold"
    CLOSE_SESSION_FLATTEN = "close_session_flatten"
    REVERSE_POSITION = "reverse_position"


class UnfilledTerminationOutcome(StrEnum):
    """Explicit action returned by ``LifecycleFSM.on_order_terminated_unfilled``."""

    NONE = "none"
    CANCEL_BRACKET_CHILDREN = "cancel_bracket_children"
    CANCEL_OCO_SIBLING = "cancel_oco_sibling"
    RESIZE_PARTIAL_PROTECTION = "resize_partial_protection"
    RECOVER_OPEN_POSITION = "recover_open_position"
    RECOVER_FLAT_POSITION = "recover_flat_position"
    RECOVER_SCALE_OUT = "recover_scale_out"


@dataclass(frozen=True, slots=True)
class LifecycleStepDecision:
    """Pure decision returned by ``LifecycleFSM.on_step`` for open/working/lockout states."""

    action: LifecycleActionKind = LifecycleActionKind.NONE
    target_side: OrderSide | None = None


@dataclass(slots=True)
class FrozenRiskSpec:
    """Risk distances frozen at Mode A entry-order submission time."""

    sl_anchor: StopAnchor = StopAnchor.FILL_PRICE
    sl_kind: PriceRuleKind | None = None
    sl_val: float = math.nan
    tp_kind: PriceRuleKind | None = None
    tp_val: float = math.nan
    trail_kind: PriceRuleKind | None = None
    trail_val: float = math.nan

    def to_dict(self) -> dict[str, str | float | None]:
        return {
            "sl_anchor": self.sl_anchor.value,
            "sl_kind": self.sl_kind.value if self.sl_kind is not None else None,
            "sl_val": _encode_opt_float(self.sl_val),
            "tp_kind": self.tp_kind.value if self.tp_kind is not None else None,
            "tp_val": _encode_opt_float(self.tp_val),
            "trail_kind": self.trail_kind.value if self.trail_kind is not None else None,
            "trail_val": _encode_opt_float(self.trail_val),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FrozenRiskSpec:
        sl_k = raw.get("sl_kind")
        tp_k = raw.get("tp_kind")
        tr_k = raw.get("trail_kind")
        return cls(
            sl_anchor=StopAnchor(str(raw.get("sl_anchor", StopAnchor.FILL_PRICE.value))),
            sl_kind=PriceRuleKind(str(sl_k)) if sl_k is not None else None,
            sl_val=_decode_opt_float(raw.get("sl_val")),
            tp_kind=PriceRuleKind(str(tp_k)) if tp_k is not None else None,
            tp_val=_decode_opt_float(raw.get("tp_val")),
            trail_kind=PriceRuleKind(str(tr_k)) if tr_k is not None else None,
            trail_val=_decode_opt_float(raw.get("trail_val")),
        )


def _parse_side(val: object) -> OrderSide | None:
    if val == "BUY":
        return OrderSide.BUY
    if val == "SELL":
        return OrderSide.SELL
    return None


def _fmt_side(side: OrderSide | None) -> str | None:
    return side.name if side is not None else None


@dataclass(slots=True)
class LifecycleContext:
    """Explicit mutable state context for one tradable instrument's ``LifecycleFSM``."""

    state: LifecycleState = LifecycleState.FLAT_READY
    side: OrderSide | None = None
    lockout_side: OrderSide | None = None
    pending_reverse_side: OrderSide | None = None
    entry_order_id: ClientOrderId | None = None
    oco_side: OrderSide | None = None
    oco_entry_order_id: ClientOrderId | None = None
    oco_entry_deadline_ns: int | None = None
    oco_frozen_risk: FrozenRiskSpec | None = None
    sl_order_id: ClientOrderId | None = None
    tp_order_id: ClientOrderId | None = None
    trail_order_id: ClientOrderId | None = None
    exit_order_id: ClientOrderId | None = None
    entry_submitted_ts: int = 0
    entry_bars_elapsed: int = 0
    entry_deadline_ns: int | None = None
    opened_ts_event: int = 0
    hold_bars_elapsed: int = 0
    filled_qty: float = 0.0
    protected_qty: float = 0.0
    avg_entry_px: float = math.nan
    flatten_deadline_ns: int | None = None
    scale_out_done: bool = False
    scale_out_order_id: ClientOrderId | None = None
    scale_out_ts_event: int = 0
    be_moved: bool = False
    be_price: float = math.nan
    frozen_risk: FrozenRiskSpec = field(default_factory=FrozenRiskSpec)

    def clear_position_fields(self) -> None:
        self.side = None
        self.entry_order_id = None
        self.oco_side = None
        self.oco_entry_order_id = None
        self.oco_entry_deadline_ns = None
        self.oco_frozen_risk = None
        self.sl_order_id = None
        self.tp_order_id = None
        self.trail_order_id = None
        self.exit_order_id = None
        self.entry_submitted_ts = 0
        self.entry_bars_elapsed = 0
        self.entry_deadline_ns = None
        self.opened_ts_event = 0
        self.hold_bars_elapsed = 0
        self.filled_qty = 0.0
        self.protected_qty = 0.0
        self.avg_entry_px = math.nan
        self.flatten_deadline_ns = None
        self.scale_out_done = False
        self.scale_out_order_id = None
        self.scale_out_ts_event = 0
        self.be_moved = False
        self.be_price = math.nan
        self.frozen_risk = FrozenRiskSpec()

    def tracked_order_ids(self) -> tuple[ClientOrderId, ...]:
        """Return all non-None order IDs currently tracked by this lifecycle."""
        return tuple(
            cid
            for cid in (
                self.entry_order_id,
                self.oco_entry_order_id,
                self.sl_order_id,
                self.tp_order_id,
                self.trail_order_id,
                self.exit_order_id,
                self.scale_out_order_id,
            )
            if cid is not None
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "side": _fmt_side(self.side),
            "lockout_side": _fmt_side(self.lockout_side),
            "pending_reverse_side": _fmt_side(self.pending_reverse_side),
            "entry_order_id": _fmt_cid(self.entry_order_id),
            "oco_side": _fmt_side(self.oco_side),
            "oco_entry_order_id": _fmt_cid(self.oco_entry_order_id),
            "oco_entry_deadline_ns": self.oco_entry_deadline_ns,
            "oco_frozen_risk": (
                self.oco_frozen_risk.to_dict() if self.oco_frozen_risk is not None else None
            ),
            "sl_order_id": _fmt_cid(self.sl_order_id),
            "tp_order_id": _fmt_cid(self.tp_order_id),
            "trail_order_id": _fmt_cid(self.trail_order_id),
            "exit_order_id": _fmt_cid(self.exit_order_id),
            "entry_submitted_ts": self.entry_submitted_ts,
            "entry_bars_elapsed": self.entry_bars_elapsed,
            "entry_deadline_ns": self.entry_deadline_ns,
            "opened_ts_event": self.opened_ts_event,
            "hold_bars_elapsed": self.hold_bars_elapsed,
            "filled_qty": self.filled_qty,
            "protected_qty": self.protected_qty,
            "avg_entry_px": _encode_opt_float(self.avg_entry_px),
            "flatten_deadline_ns": self.flatten_deadline_ns,
            "scale_out_done": self.scale_out_done,
            "scale_out_order_id": _fmt_cid(self.scale_out_order_id),
            "scale_out_ts_event": self.scale_out_ts_event,
            "be_moved": self.be_moved,
            "be_price": _encode_opt_float(self.be_price),
            "frozen_risk": self.frozen_risk.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LifecycleContext:
        fr_raw = raw.get("frozen_risk")
        oco_fr_raw = raw.get("oco_frozen_risk")
        filled_raw = raw.get("filled_qty", 0.0)
        filled_f = float(filled_raw) if isinstance(filled_raw, int | float) else 0.0
        prot_raw = raw.get("protected_qty", filled_f)
        prot_f = float(prot_raw) if isinstance(prot_raw, int | float) else filled_f

        def _as_opt_int(key: str) -> int | None:
            v = raw.get(key)
            return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

        def _as_int(key: str, default: int = 0) -> int:
            v = _as_opt_int(key)
            return default if v is None else v

        return cls(
            state=LifecycleState(str(raw.get("state", LifecycleState.FLAT_READY.value))),
            side=_parse_side(raw.get("side")),
            lockout_side=_parse_side(raw.get("lockout_side")),
            pending_reverse_side=_parse_side(raw.get("pending_reverse_side")),
            entry_order_id=_parse_cid(raw.get("entry_order_id")),
            oco_side=_parse_side(raw.get("oco_side")),
            oco_entry_order_id=_parse_cid(raw.get("oco_entry_order_id")),
            oco_entry_deadline_ns=_as_opt_int("oco_entry_deadline_ns"),
            oco_frozen_risk=(
                FrozenRiskSpec.from_dict(oco_fr_raw) if isinstance(oco_fr_raw, Mapping) else None
            ),
            sl_order_id=_parse_cid(raw.get("sl_order_id")),
            tp_order_id=_parse_cid(raw.get("tp_order_id")),
            trail_order_id=_parse_cid(raw.get("trail_order_id")),
            exit_order_id=_parse_cid(raw.get("exit_order_id")),
            entry_submitted_ts=_as_int("entry_submitted_ts"),
            entry_bars_elapsed=_as_int("entry_bars_elapsed"),
            entry_deadline_ns=_as_opt_int("entry_deadline_ns"),
            opened_ts_event=_as_int("opened_ts_event"),
            hold_bars_elapsed=_as_int("hold_bars_elapsed"),
            filled_qty=filled_f,
            protected_qty=prot_f,
            avg_entry_px=_decode_opt_float(raw.get("avg_entry_px")),
            flatten_deadline_ns=_as_opt_int("flatten_deadline_ns"),
            scale_out_done=bool(raw.get("scale_out_done", False)),
            scale_out_order_id=_parse_cid(raw.get("scale_out_order_id")),
            scale_out_ts_event=_as_int("scale_out_ts_event"),
            be_moved=bool(raw.get("be_moved", False)),
            be_price=_decode_opt_float(raw.get("be_price")),
            frozen_risk=(
                FrozenRiskSpec.from_dict(fr_raw)
                if isinstance(fr_raw, Mapping)
                else FrozenRiskSpec()
            ),
        )


class LifecycleFSM:
    """Explicit ``match/case`` OMS state machine for a single Mode A symbol."""

    __slots__ = (
        "_entry_conflict",
        "_long_max_hold",
        "_long_rule",
        "_runner_max_hold",
        "_session_flatten",
        "_short_max_hold",
        "_short_rule",
        "ctx",
        "symbol",
    )

    def __init__(
        self,
        *,
        symbol: str,
        long_rule: SideRule | None,
        short_rule: SideRule | None,
        max_hold: DurationSpec | None,
        long_max_hold: DurationSpec | None = None,
        short_max_hold: DurationSpec | None = None,
        runner_max_hold: DurationSpec | None = None,
        session_flatten: SessionFlattenSpec | None = None,
        entry_conflict: EntryConflictPolicy = EntryConflictPolicy.SKIP,
    ) -> None:
        self.symbol = symbol
        self._long_rule = long_rule
        self._short_rule = short_rule
        self._long_max_hold, self._short_max_hold = _resolve_directional_pair(
            max_hold, long_max_hold, short_max_hold
        )
        self._runner_max_hold = runner_max_hold
        self._session_flatten = session_flatten
        self._entry_conflict = entry_conflict
        self.ctx = LifecycleContext()

    @property
    def occupies_slot(self) -> bool:
        return self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT)

    def _rule_for_side(self, side: OrderSide | None) -> SideRule | None:
        if side is OrderSide.BUY:
            return self._long_rule
        return self._short_rule if side is OrderSide.SELL else None

    def _is_order_expired(
        self,
        ts_event: int,
        order_spec: OrderSpec,
        deadline_ns: int | None,
    ) -> bool:
        exp = order_spec.expire
        if exp is None:
            return False
        match exp.kind:
            case DurationKind.BARS:
                assert exp.bars is not None
                return self.ctx.entry_bars_elapsed >= exp.bars
            case DurationKind.WALL:
                return deadline_ns is not None and ts_event >= deadline_ns

    def _check_entry_expiry(
        self,
        ts_event: int,
        legs: tuple[tuple[SideRule | None, int | None], ...],
    ) -> bool:
        active = [(r.order, dl) for r, dl in legs if r is not None]
        if ts_event > self.ctx.entry_submitted_ts and any(
            o.expire is not None and o.expire.kind is DurationKind.BARS for o, _ in active
        ):
            self.ctx.entry_bars_elapsed += 1
        return any(self._is_order_expired(ts_event, o, dl) for o, dl in active)

    def _max_hold_reached(self, ts_event: int) -> bool:
        if ts_event > self.ctx.opened_ts_event:
            self.ctx.hold_bars_elapsed += 1
        mh = (
            self._runner_max_hold
            if (self.ctx.scale_out_done and self._runner_max_hold is not None)
            else (
                self._long_max_hold
                if self.ctx.side is OrderSide.BUY
                else (self._short_max_hold if self.ctx.side is OrderSide.SELL else None)
            )
        )
        if mh is None:
            return False
        match mh.kind:
            case DurationKind.BARS:
                assert mh.bars is not None
                return self.ctx.hold_bars_elapsed >= mh.bars
            case DurationKind.WALL:
                assert mh.nanoseconds is not None
                return (ts_event - self.ctx.opened_ts_event) >= mh.nanoseconds

    def _session_flatten_reached(self, ts_event: int) -> bool:
        if self._session_flatten is None:
            return False
        if self.ctx.flatten_deadline_ns is None:
            anchor_ts = (
                self.ctx.opened_ts_event
                if self.ctx.opened_ts_event > 0
                else self.ctx.entry_submitted_ts
            )
            if anchor_ts <= 0:
                return False
            self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(anchor_ts, self._session_flatten)
        return ts_event >= self.ctx.flatten_deadline_ns

    def on_step(
        self,
        *,
        ts_event: int,
        long_enter: bool,
        long_exit: bool,
        short_enter: bool,
        short_exit: bool,
    ) -> tuple[LifecycleStepDecision, bool]:
        """Advance working/open/lockout state on an active base bar.

        Returns ``(decision, conflict_detected)``.
        """
        match self.ctx.state:
            case LifecycleState.FLAT_READY:
                return LifecycleStepDecision(), False

            case LifecycleState.FLAT_LOCKOUT:
                locked = self.ctx.lockout_side
                still_signaling = (
                    long_enter
                    if locked is OrderSide.BUY
                    else (short_enter if locked is OrderSide.SELL else (long_enter or short_enter))
                )
                if not still_signaling:
                    self.ctx.lockout_side = None
                    self.ctx.state = LifecycleState.FLAT_READY
                return LifecycleStepDecision(), False

            case LifecycleState.ENTRY_WORKING:
                oco_rule = (
                    self._rule_for_side(self.ctx.oco_side)
                    if self.ctx.oco_entry_order_id is not None
                    else None
                )
                if self._session_flatten_reached(ts_event) or self._check_entry_expiry(
                    ts_event,
                    (
                        (self._rule_for_side(self.ctx.side), self.ctx.entry_deadline_ns),
                        (oco_rule, self.ctx.oco_entry_deadline_ns),
                    ),
                ):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                return LifecycleStepDecision(), False

            case LifecycleState.OPEN_PROTECTED:
                rule = self._rule_for_side(self.ctx.side)
                expired_partial = (
                    self._check_entry_expiry(ts_event, ((rule, self.ctx.entry_deadline_ns),))
                    if self.ctx.entry_order_id is not None
                    else False
                )

                if self._session_flatten_reached(ts_event):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SESSION_FLATTEN),
                        False,
                    )

                if self._max_hold_reached(ts_event):
                    return LifecycleStepDecision(action=LifecycleActionKind.CLOSE_MAX_HOLD), False

                same_enter = long_enter if self.ctx.side is OrderSide.BUY else short_enter
                same_exit = long_exit if self.ctx.side is OrderSide.BUY else short_exit
                opp_enter = short_enter if self.ctx.side is OrderSide.BUY else long_enter
                opp_side = OrderSide.SELL if self.ctx.side is OrderSide.BUY else OrderSide.BUY

                # Simultaneous long.enter & short.enter conflict
                if same_enter and opp_enter:
                    is_conflict = self._entry_conflict is EntryConflictPolicy.SKIP
                    if same_exit:
                        return (
                            LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SIGNAL),
                            is_conflict,
                        )
                    if expired_partial:
                        return (
                            LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                            is_conflict,
                        )
                    return LifecycleStepDecision(), is_conflict

                # Opposite signal with REVERSE policy (unless same-side enter is also True)
                if (
                    opp_enter
                    and rule is not None
                    and rule.on_opposite is OppositePolicy.REVERSE
                    and not same_enter
                ):
                    return (
                        LifecycleStepDecision(
                            action=LifecycleActionKind.REVERSE_POSITION,
                            target_side=opp_side,
                        ),
                        False,
                    )

                # Same-bar exit > enter precedence
                if same_exit:
                    return LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SIGNAL), False

                if expired_partial:
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                return LifecycleStepDecision(), False

            case LifecycleState.EXITING | LifecycleState.REVERSING:
                return LifecycleStepDecision(), False

    def begin_entry(
        self,
        *,
        side: OrderSide,
        entry_order_id: ClientOrderId,
        ts_event: int,
        deadline_ns: int | None,
        frozen_risk: FrozenRiskSpec,
        sl_order_id: ClientOrderId | None = None,
        tp_order_id: ClientOrderId | None = None,
        trail_order_id: ClientOrderId | None = None,
        oco_side: OrderSide | None = None,
        oco_entry_order_id: ClientOrderId | None = None,
        oco_deadline_ns: int | None = None,
        oco_frozen_risk: FrozenRiskSpec | None = None,
    ) -> None:
        """Transition ``FLAT_READY | FLAT_LOCKOUT -> ENTRY_WORKING`` BEFORE submitting entry."""
        if self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            raise RuntimeError(
                f"Invalid begin_entry transition for {self.symbol} from {self.ctx.state}."
            )
        if (
            self.ctx.state is LifecycleState.FLAT_LOCKOUT
            and self.ctx.lockout_side is not None
            and (
                side is self.ctx.lockout_side
                or (oco_side is not None and oco_side is self.ctx.lockout_side)
            )
        ):
            raise RuntimeError(
                f"Cannot enter locked-out side {self.ctx.lockout_side} "
                f"for {self.symbol} in FLAT_LOCKOUT."
            )
        self.ctx.clear_position_fields()
        self.ctx.state = LifecycleState.ENTRY_WORKING
        self.ctx.side = side
        self.ctx.lockout_side = None
        self.ctx.pending_reverse_side = None
        self.ctx.entry_order_id = entry_order_id
        self.ctx.oco_side = oco_side
        self.ctx.oco_entry_order_id = oco_entry_order_id
        self.ctx.oco_entry_deadline_ns = oco_deadline_ns
        self.ctx.oco_frozen_risk = oco_frozen_risk
        self.ctx.sl_order_id = sl_order_id
        self.ctx.tp_order_id = tp_order_id
        self.ctx.trail_order_id = trail_order_id
        self.ctx.entry_submitted_ts = ts_event
        self.ctx.entry_deadline_ns = deadline_ns
        self.ctx.flatten_deadline_ns = (
            _next_flatten_ts_ns(ts_event, self._session_flatten)
            if self._session_flatten is not None and ts_event > 0
            else None
        )
        self.ctx.frozen_risk = frozen_risk

    def clear_oco_entry(self) -> ClientOrderId | None:
        """Clear sibling OCO entry metadata and return its order ID if present."""
        oco_cid = self.ctx.oco_entry_order_id
        self.ctx.oco_entry_order_id = None
        self.ctx.oco_side = None
        self.ctx.oco_entry_deadline_ns = None
        self.ctx.oco_frozen_risk = None
        return oco_cid

    def promote_oco_entry(self) -> ClientOrderId | None:
        """Promote the sibling OCO entry leg into the primary slot, returning old primary ID."""
        old_primary = self.ctx.entry_order_id
        self.ctx.entry_order_id = self.ctx.oco_entry_order_id
        self.ctx.side = self.ctx.oco_side
        self.ctx.entry_deadline_ns = self.ctx.oco_entry_deadline_ns
        if self.ctx.oco_frozen_risk is not None:
            self.ctx.frozen_risk = self.ctx.oco_frozen_risk
        self.clear_oco_entry()
        return old_primary

    def begin_exit(
        self,
        *,
        exit_order_id: ClientOrderId,
        reverse_to: OrderSide | None = None,
    ) -> None:
        """Transition ``OPEN_PROTECTED -> EXITING | REVERSING`` BEFORE submitting market close."""
        if self.ctx.state is not LifecycleState.OPEN_PROTECTED:
            return
        self.ctx.entry_order_id = None
        self.clear_oco_entry()
        self.ctx.sl_order_id = None
        self.ctx.tp_order_id = None
        self.ctx.trail_order_id = None
        self.ctx.scale_out_order_id = None
        self.ctx.exit_order_id = exit_order_id
        self.ctx.pending_reverse_side = reverse_to
        self.ctx.state = (
            LifecycleState.REVERSING if reverse_to is not None else LifecycleState.EXITING
        )

    def on_entry_fill(
        self,
        *,
        fill_qty: float,
        fill_px: float,
        leaves_qty: float,
        ts_event: int,
    ) -> None:
        """Record full or partial entry fill and transition ``ENTRY_WORKING -> OPEN_PROTECTED``."""
        prev_qty = self.ctx.filled_qty
        new_qty = prev_qty + fill_qty
        if prev_qty <= 0.0 or not math.isfinite(self.ctx.avg_entry_px):
            self.ctx.avg_entry_px = fill_px
        elif new_qty > 0.0:
            self.ctx.avg_entry_px = (
                prev_qty * self.ctx.avg_entry_px + fill_qty * fill_px
            ) / new_qty
        self.ctx.filled_qty = new_qty

        if leaves_qty <= _QTY_EPS:
            self.ctx.entry_order_id = None

        if self.ctx.state is LifecycleState.ENTRY_WORKING:
            self.clear_oco_entry()
            self.ctx.opened_ts_event = ts_event
            self.ctx.hold_bars_elapsed = 0
            if self._session_flatten is not None and ts_event > 0:
                self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(ts_event, self._session_flatten)
            self.ctx.state = LifecycleState.OPEN_PROTECTED

    def on_order_terminated_unfilled(
        self,
        cid: ClientOrderId,
        *,
        is_position_flat: bool,
    ) -> UnfilledTerminationOutcome:
        """Handle ``OrderRejected`` / ``OrderCanceled`` / ``OrderExpired`` / ``OrderDenied``.

        Unfilled entry terminations ALWAYS return to ``FLAT_READY`` (NEVER ``FLAT_LOCKOUT``).
        Rejected/denied/canceled close orders in ``EXITING``/``REVERSING`` recover cleanly to
        ``OPEN_PROTECTED`` (or ``on_position_flat`` if already flat) without wedging.
        Unfilled scale-out orders revert ``scale_out_done`` and trigger protection restoration.
        """
        match self.ctx.state:
            case LifecycleState.ENTRY_WORKING:
                if self.ctx.entry_order_id == cid:
                    if self.ctx.oco_entry_order_id is not None:
                        self.promote_oco_entry()
                        return UnfilledTerminationOutcome.CANCEL_OCO_SIBLING
                    has_children = (
                        self.ctx.sl_order_id is not None
                        or self.ctx.tp_order_id is not None
                        or self.ctx.trail_order_id is not None
                    )
                    self.ctx.clear_position_fields()
                    self.ctx.state = LifecycleState.FLAT_READY
                    return (
                        UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN
                        if has_children
                        else UnfilledTerminationOutcome.NONE
                    )
                if self.ctx.oco_entry_order_id == cid:
                    self.clear_oco_entry()
                    if self.ctx.entry_order_id is None:
                        self.ctx.clear_position_fields()
                        self.ctx.state = LifecycleState.FLAT_READY
                        return UnfilledTerminationOutcome.NONE
                    return UnfilledTerminationOutcome.CANCEL_OCO_SIBLING
                if self.ctx.sl_order_id == cid:
                    self.ctx.sl_order_id = None
                elif self.ctx.tp_order_id == cid:
                    self.ctx.tp_order_id = None
                elif self.ctx.trail_order_id == cid:
                    self.ctx.trail_order_id = None
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.OPEN_PROTECTED:
                # Partial fill remainder canceled/expired: keep OPEN_PROTECTED & resize SL/TP!
                if self.ctx.entry_order_id == cid:
                    self.ctx.entry_order_id = None
                    return UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
                if self.ctx.scale_out_order_id == cid:
                    self.ctx.scale_out_order_id = None
                    self.ctx.scale_out_done = False
                    self.ctx.scale_out_ts_event = 0
                    return UnfilledTerminationOutcome.RECOVER_SCALE_OUT
                if self.ctx.sl_order_id == cid:
                    self.ctx.sl_order_id = None
                elif self.ctx.tp_order_id == cid:
                    self.ctx.tp_order_id = None
                elif self.ctx.trail_order_id == cid:
                    self.ctx.trail_order_id = None
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.EXITING | LifecycleState.REVERSING:
                if self.ctx.exit_order_id == cid:
                    self.ctx.exit_order_id = None
                    if is_position_flat:
                        return UnfilledTerminationOutcome.RECOVER_FLAT_POSITION
                    self.ctx.pending_reverse_side = None
                    self.ctx.state = LifecycleState.OPEN_PROTECTED
                    return UnfilledTerminationOutcome.RECOVER_OPEN_POSITION
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                return UnfilledTerminationOutcome.NONE

    def on_position_flat(self) -> OrderSide | None:
        """Transition open/exiting/reversing state upon confirmed flat position.

        Returns ``OrderSide`` to immediately enter if ``REVERSING``, else ``None``.
        """
        closed_side = self.ctx.side
        rule = self._rule_for_side(closed_side)

        match self.ctx.state:
            case LifecycleState.REVERSING:
                rev_side = self.ctx.pending_reverse_side
                self.ctx.pending_reverse_side = None
                self.ctx.clear_position_fields()
                self.ctx.state = LifecycleState.FLAT_READY
                return rev_side

            case (
                LifecycleState.OPEN_PROTECTED
                | LifecycleState.EXITING
                | LifecycleState.ENTRY_WORKING
            ):
                self.ctx.pending_reverse_side = None
                self.ctx.clear_position_fields()
                if rule is not None and rule.reenter is ReenterMode.ON_RESET:
                    self.ctx.lockout_side = closed_side
                    self.ctx.state = LifecycleState.FLAT_LOCKOUT
                else:
                    self.ctx.lockout_side = None
                    self.ctx.state = LifecycleState.FLAT_READY
                return None

            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                return None
