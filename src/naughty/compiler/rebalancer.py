"""Mode B two-phase sell-before-buy portfolio rebalancer & stop-cooldown FSM."""

import math
from dataclasses import dataclass, field
from enum import StrEnum
lazy from collections.abc import Mapping

lazy from nautilus_trader.model import ClientOrderId

lazy from naughty.compiler._primitives import (
    _QTY_EPS,
    _decode_opt_float,
    _encode_opt_float,
    _fmt_cid,
    _parse_cid,
    _parse_int,
    _parse_opt_int,
)
lazy from naughty.strategy import StopCooldown


class RebalancePhase(StrEnum):
    """Explicit async two-phase sell-before-buy portfolio rebalance state."""

    IDLE = "idle"
    PHASE1_REDUCING = "phase1_reducing"
    PHASE2_INCREASING = "phase2_increasing"


class StopCooldownState(StrEnum):
    """Explicit per-leg Mode B emergency stop-loss cooldown state."""

    ACTIVE = "active"
    COOLDOWN_NEXT_REBALANCE = "cooldown_next_rebalance"
    COOLDOWN_SIGN_FLIP = "cooldown_sign_flip"


@dataclass(slots=True)
class LegStopContext:
    """Mutable emergency-stop & reference-price state for a single Mode B leg."""

    state: StopCooldownState = StopCooldownState.ACTIVE
    rebalance_px: float = math.nan
    cooldown_from_sign: int = 0
    cooldown_ts_event: int = -1
    stop_close_order_id: ClientOrderId | None = None
    resting_stop_order_id: ClientOrderId | None = None
    resting_stop_px: float = math.nan
    resting_stop_qty: float = 0.0
    resting_stop_side: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "rebalance_px": _encode_opt_float(self.rebalance_px),
            "cooldown_from_sign": self.cooldown_from_sign,
            "cooldown_ts_event": self.cooldown_ts_event,
            "stop_close_order_id": _fmt_cid(self.stop_close_order_id),
            "resting_stop_order_id": _fmt_cid(self.resting_stop_order_id),
            "resting_stop_px": _encode_opt_float(self.resting_stop_px),
            "resting_stop_qty": _encode_opt_float(self.resting_stop_qty),
            "resting_stop_side": self.resting_stop_side,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LegStopContext:
        qty_val = _decode_opt_float(raw.get("resting_stop_qty"))
        return cls(
            state=StopCooldownState(str(raw.get("state", StopCooldownState.ACTIVE.value))),
            rebalance_px=_decode_opt_float(raw.get("rebalance_px")),
            cooldown_from_sign=_parse_int(raw.get("cooldown_from_sign"), 0),
            cooldown_ts_event=_parse_int(raw.get("cooldown_ts_event"), -1),
            stop_close_order_id=_parse_cid(raw.get("stop_close_order_id")),
            resting_stop_order_id=_parse_cid(raw.get("resting_stop_order_id")),
            resting_stop_px=_decode_opt_float(raw.get("resting_stop_px")),
            resting_stop_qty=qty_val if math.isfinite(qty_val) else 0.0,
            resting_stop_side=_parse_int(raw.get("resting_stop_side"), 0),
        )


def _parse_cid_set(raw: object) -> set[ClientOrderId]:
    if not isinstance(raw, list):
        return set()
    return {cid for item in raw if (cid := _parse_cid(item)) is not None}


@dataclass(slots=True)
class RebalancerContext:
    """Explicit mutable state context for Mode B ``RebalancerFSM``."""

    phase: RebalancePhase = RebalancePhase.IDLE
    cycle_ts_event: int = -1
    timeout_alert_name: str | None = None
    dispatching_batch: bool = False
    pending_p1_ids: set[ClientOrderId] = field(default_factory=set)
    pending_p2_ids: set[ClientOrderId] = field(default_factory=set)
    pending_p2_targets: list[tuple[int, float]] = field(default_factory=list)
    legs: list[LegStopContext] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase.value,
            "cycle_ts_event": self.cycle_ts_event,
            "pending_p1_ids": sorted(str(cid) for cid in self.pending_p1_ids),
            "pending_p2_ids": sorted(str(cid) for cid in self.pending_p2_ids),
            "pending_p2_targets": [
                [leg_i, float(w_tgt)]
                for leg_i, w_tgt in self.pending_p2_targets
                if math.isfinite(w_tgt)
            ],
            "legs": [leg.to_dict() for leg in self.legs],
        }

    def load_from_dict(
        self,
        raw: Mapping[str, object],
        *,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        if isinstance(phase_str := raw.get("phase"), str):
            self.phase = RebalancePhase(phase_str)
        if (cycle_ts := _parse_opt_int(raw.get("cycle_ts_event"))) is not None:
            self.cycle_ts_event = cycle_ts
        self.pending_p1_ids = _parse_cid_set(raw.get("pending_p1_ids"))
        self.pending_p2_ids = _parse_cid_set(raw.get("pending_p2_ids"))
        old_to_new: dict[int, int] | None = (
            {
                old_idx: new_idx
                for new_idx, old_idx in enumerate(lane_map)
                if old_idx is not None
            }
            if lane_map is not None
            else None
        )
        p2_tgts_raw = raw.get("pending_p2_targets")
        parsed_p2: list[tuple[int, float]] = []
        if isinstance(p2_tgts_raw, list):
            for pair in p2_tgts_raw:
                if (
                    isinstance(pair, list)
                    and len(pair) == 2
                    and (leg_i := _parse_opt_int(pair[0])) is not None
                    and isinstance(pair[1], int | float)
                    and not isinstance(pair[1], bool)
                ):
                    if old_to_new is not None:
                        mapped_i = old_to_new.get(leg_i)
                        if mapped_i is not None:
                            parsed_p2.append((mapped_i, float(pair[1])))
                    elif 0 <= leg_i < len(self.legs):
                        parsed_p2.append((leg_i, float(pair[1])))
        self.pending_p2_targets = parsed_p2

        legs_raw = raw.get("legs")
        if isinstance(legs_raw, list):
            if lane_map is not None:
                for new_idx, old_idx in enumerate(lane_map):
                    if new_idx >= len(self.legs):
                        break
                    if (
                        old_idx is not None
                        and 0 <= old_idx < len(legs_raw)
                        and isinstance(item := legs_raw[old_idx], Mapping)
                    ):
                        self.legs[new_idx] = LegStopContext.from_dict(item)
                    else:
                        self.legs[new_idx] = LegStopContext()
            elif len(legs_raw) == len(self.legs):
                for idx, item in enumerate(legs_raw):
                    if isinstance(item, Mapping):
                        self.legs[idx] = LegStopContext.from_dict(item)


class RebalancerFSM:
    """Explicit ``match/case`` state machine for Mode B two-phase portfolio rebalancing."""

    __slots__ = ("_cooldown_policy", "_resting_stop_cid_to_leg", "_stop_cid_to_leg", "ctx")

    def __init__(self, *, num_legs: int, cooldown_policy: StopCooldown) -> None:
        self._cooldown_policy = cooldown_policy
        self._stop_cid_to_leg: dict[ClientOrderId, int] = {}
        self._resting_stop_cid_to_leg: dict[ClientOrderId, int] = {}
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])

    def rebuild_stop_index(self) -> None:
        """Rebuild O(1) stop order ID -> leg_idx indices (e.g. after ``on_load``)."""
        self._stop_cid_to_leg.clear()
        self._resting_stop_cid_to_leg.clear()
        for idx, leg in enumerate(self.ctx.legs):
            if leg.stop_close_order_id is not None:
                self._stop_cid_to_leg[leg.stop_close_order_id] = idx
            if leg.resting_stop_order_id is not None:
                self._resting_stop_cid_to_leg[leg.resting_stop_order_id] = idx

    def register_resting_stop(
        self,
        *,
        leg_idx: int,
        order_id: ClientOrderId,
        trigger_px: float,
        qty: float,
        position_sign: int,
    ) -> None:
        leg = self.ctx.legs[leg_idx]
        if leg.resting_stop_order_id is not None:
            self._resting_stop_cid_to_leg.pop(leg.resting_stop_order_id, None)
        leg.resting_stop_order_id = order_id
        leg.resting_stop_px = trigger_px
        leg.resting_stop_qty = qty
        leg.resting_stop_side = position_sign
        self._resting_stop_cid_to_leg[order_id] = leg_idx

    def clear_resting_stop(self, leg_idx: int) -> ClientOrderId | None:
        leg = self.ctx.legs[leg_idx]
        old_cid = leg.resting_stop_order_id
        if old_cid is not None:
            self._resting_stop_cid_to_leg.pop(old_cid, None)
        leg.resting_stop_order_id = None
        leg.resting_stop_px = math.nan
        leg.resting_stop_qty = 0.0
        leg.resting_stop_side = 0
        return old_cid

    def leg_for_resting_stop(self, cid: ClientOrderId) -> int | None:
        return self._resting_stop_cid_to_leg.get(cid)

    def trigger_leg_stop(
        self,
        *,
        leg_idx: int,
        position_sign: int,
        ts_event: int,
        close_order_id: ClientOrderId | None,
    ) -> None:
        leg = self.ctx.legs[leg_idx]
        if leg.stop_close_order_id is not None:
            self._stop_cid_to_leg.pop(leg.stop_close_order_id, None)
        leg.stop_close_order_id = close_order_id
        if close_order_id is not None:
            self._stop_cid_to_leg[close_order_id] = leg_idx
        leg.cooldown_from_sign = position_sign
        leg.cooldown_ts_event = ts_event
        match self._cooldown_policy:
            case StopCooldown.NEXT_REBALANCE:
                leg.state = StopCooldownState.COOLDOWN_NEXT_REBALANCE
            case StopCooldown.ON_SIGN_FLIP:
                leg.state = StopCooldownState.COOLDOWN_SIGN_FLIP

    def resolve_effective_weight(
        self,
        *,
        leg_idx: int,
        raw_weight: float,
        ts_event: int,
    ) -> float:
        """Apply ``StopCooldownState`` transition rules to ``raw_weight`` on a rebalance step."""
        leg = self.ctx.legs[leg_idx]
        if leg.state is StopCooldownState.ACTIVE:
            return raw_weight
        if ts_event <= leg.cooldown_ts_event:
            return 0.0
        if leg.state is StopCooldownState.COOLDOWN_SIGN_FLIP:
            raw_sign = 1 if raw_weight > _QTY_EPS else (-1 if raw_weight < -_QTY_EPS else 0)
            if raw_sign != 0 and raw_sign != -leg.cooldown_from_sign:
                return 0.0
        leg.state = StopCooldownState.ACTIVE
        leg.cooldown_from_sign = 0
        return raw_weight

    def start_phase1(
        self,
        *,
        ts_event: int,
        p1_ids: set[ClientOrderId],
        p2_targets: list[tuple[int, float]],
        alert_name: str | None,
    ) -> None:
        self.ctx.phase = RebalancePhase.PHASE1_REDUCING
        self.ctx.cycle_ts_event = ts_event
        self.ctx.timeout_alert_name = alert_name
        self.ctx.pending_p1_ids = p1_ids
        self.ctx.pending_p2_ids.clear()
        self.ctx.pending_p2_targets = p2_targets

    def start_phase2_direct(self, *, ts_event: int, p2_targets: list[tuple[int, float]]) -> None:
        self.ctx.phase = RebalancePhase.PHASE2_INCREASING
        self.ctx.cycle_ts_event = ts_event
        self.ctx.timeout_alert_name = None
        self.ctx.pending_p1_ids.clear()
        self.ctx.pending_p2_ids.clear()
        self.ctx.pending_p2_targets = p2_targets

    def on_order_terminal(self, cid: ClientOrderId) -> bool:
        """Record terminal order event; return ``True`` iff Phase 1 just completed."""
        if self._stop_cid_to_leg:
            leg_idx = self._stop_cid_to_leg.pop(cid, None)
            if leg_idx is not None:
                self.ctx.legs[leg_idx].stop_close_order_id = None

        ctx = self.ctx
        phase = ctx.phase
        if phase is RebalancePhase.IDLE:
            return False
        if phase is RebalancePhase.PHASE1_REDUCING:
            ctx.pending_p1_ids.discard(cid)
            return not ctx.pending_p1_ids and not ctx.dispatching_batch
        # RebalancePhase.PHASE2_INCREASING
        ctx.pending_p2_ids.discard(cid)
        if not ctx.pending_p2_ids and not ctx.dispatching_batch:
            ctx.phase = RebalancePhase.IDLE
        return False

    def reset_to_idle(self) -> list[ClientOrderId]:
        stale = [*self.ctx.pending_p1_ids, *self.ctx.pending_p2_ids]
        self.ctx.pending_p1_ids.clear()
        self.ctx.pending_p2_ids.clear()
        self.ctx.pending_p2_targets.clear()
        self.ctx.timeout_alert_name = None
        self.ctx.dispatching_batch = False
        self.ctx.phase = RebalancePhase.IDLE
        return stale

    def reset(self) -> None:
        num_legs = len(self.ctx.legs)
        self._stop_cid_to_leg.clear()
        self._resting_stop_cid_to_leg.clear()
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])
