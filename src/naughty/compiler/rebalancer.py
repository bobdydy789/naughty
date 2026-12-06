"""Mode B two-phase sell-before-buy portfolio rebalancer & stop-cooldown FSM."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from naughty.compiler._primitives import (
    _QTY_EPS,
    _decode_opt_float,
    _encode_opt_float,
    _fmt_cid,
    _parse_cid,
)
from naughty.strategy import StopCooldown

if TYPE_CHECKING:
    from nautilus_trader.model import ClientOrderId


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

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "rebalance_px": _encode_opt_float(self.rebalance_px),
            "cooldown_from_sign": self.cooldown_from_sign,
            "cooldown_ts_event": self.cooldown_ts_event,
            "stop_close_order_id": _fmt_cid(self.stop_close_order_id),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> LegStopContext:
        sign_raw = raw.get("cooldown_from_sign", 0)
        ts_raw = raw.get("cooldown_ts_event", -1)
        return cls(
            state=StopCooldownState(str(raw.get("state", StopCooldownState.ACTIVE.value))),
            rebalance_px=_decode_opt_float(raw.get("rebalance_px")),
            cooldown_from_sign=int(sign_raw) if isinstance(sign_raw, int) else 0,
            cooldown_ts_event=int(ts_raw) if isinstance(ts_raw, int) else -1,
            stop_close_order_id=_parse_cid(raw.get("stop_close_order_id")),
        )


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

    def load_from_dict(self, raw: Mapping[str, object]) -> None:
        phase_str = raw.get("phase")
        if isinstance(phase_str, str):
            self.phase = RebalancePhase(phase_str)
        cycle_raw = raw.get("cycle_ts_event")
        if isinstance(cycle_raw, int) and not isinstance(cycle_raw, bool):
            self.cycle_ts_event = cycle_raw
        self.pending_p1_ids.clear()
        p1_raw = raw.get("pending_p1_ids")
        if isinstance(p1_raw, list):
            for item in p1_raw:
                cid = _parse_cid(item)
                if cid is not None:
                    self.pending_p1_ids.add(cid)
        self.pending_p2_ids.clear()
        p2_raw = raw.get("pending_p2_ids")
        if isinstance(p2_raw, list):
            for item in p2_raw:
                cid = _parse_cid(item)
                if cid is not None:
                    self.pending_p2_ids.add(cid)
        self.pending_p2_targets.clear()
        p2_tgts_raw = raw.get("pending_p2_targets")
        if isinstance(p2_tgts_raw, list):
            for pair in p2_tgts_raw:
                if (
                    isinstance(pair, list)
                    and len(pair) == 2
                    and isinstance(pair[0], int)
                    and not isinstance(pair[0], bool)
                    and isinstance(pair[1], int | float)
                    and not isinstance(pair[1], bool)
                ):
                    self.pending_p2_targets.append((pair[0], float(pair[1])))
        legs_raw = raw.get("legs")
        if isinstance(legs_raw, list) and len(legs_raw) == len(self.legs):
            for idx, item in enumerate(legs_raw):
                if isinstance(item, Mapping):
                    self.legs[idx] = LegStopContext.from_dict(item)


class RebalancerFSM:
    """Explicit ``match/case`` state machine for Mode B two-phase portfolio rebalancing."""

    __slots__ = ("_cooldown_policy", "_stop_cid_to_leg", "ctx")

    def __init__(self, *, num_legs: int, cooldown_policy: StopCooldown) -> None:
        self._cooldown_policy = cooldown_policy
        self._stop_cid_to_leg: dict[ClientOrderId, int] = {}
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])

    def rebuild_stop_index(self) -> None:
        """Rebuild O(1) ``stop_close_order_id -> leg_idx`` index (e.g. after ``on_load``)."""
        self._stop_cid_to_leg.clear()
        for idx, leg in enumerate(self.ctx.legs):
            if leg.stop_close_order_id is not None:
                self._stop_cid_to_leg[leg.stop_close_order_id] = idx

    def trigger_leg_stop(
        self,
        *,
        leg_idx: int,
        position_sign: int,
        ts_event: int,
        close_order_id: ClientOrderId,
    ) -> None:
        leg = self.ctx.legs[leg_idx]
        if leg.stop_close_order_id is not None:
            self._stop_cid_to_leg.pop(leg.stop_close_order_id, None)
        leg.stop_close_order_id = close_order_id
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
        match leg.state:
            case StopCooldownState.ACTIVE:
                return raw_weight

            case StopCooldownState.COOLDOWN_NEXT_REBALANCE:
                if ts_event > leg.cooldown_ts_event:
                    leg.state = StopCooldownState.ACTIVE
                    leg.cooldown_from_sign = 0
                    return raw_weight
                return 0.0

            case StopCooldownState.COOLDOWN_SIGN_FLIP:
                raw_sign = 1 if raw_weight > _QTY_EPS else (-1 if raw_weight < -_QTY_EPS else 0)
                if ts_event > leg.cooldown_ts_event and (
                    raw_sign == 0 or raw_sign == -leg.cooldown_from_sign
                ):
                    leg.state = StopCooldownState.ACTIVE
                    leg.cooldown_from_sign = 0
                    return raw_weight
                return 0.0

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
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])
