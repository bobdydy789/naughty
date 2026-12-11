"""Strategy- and account-level runtime risk circuit breakers.

Provides immutable, validated ``RiskLimits`` configuration and an explicit algebraic
``RiskGuard`` finite-state machine (``ARMED`` -> ``TRIPPED``) with full JSON checkpoint
persistence and zero overhead when disabled (``risk_limits=None``).
"""

import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Final, Literal
lazy from collections.abc import Mapping

from naughty.compiler._primitives import _decode_opt_float, _encode_opt_float, _parse_opt_int
from naughty.expr import InvalidExprError

_DAY_NS: Final[int] = 86_400 * 1_000_000_000
_GROSS_EPS_REL: Final[float] = 1e-6

type RiskOnTripLiteral = Literal["flatten_and_halt", "halt"]


class RiskOnTrip(StrEnum):
    """Action taken when a hard risk circuit breaker trips."""

    FLATTEN_AND_HALT = "flatten_and_halt"
    HALT = "halt"


class RiskBreakerState(StrEnum):
    """Explicit lifecycle phase of ``RiskGuard``."""

    ARMED = "armed"
    TRIPPED = "tripped"


def _validate_opt_float(
    val: float | None, name: str, *, max_val: float | None = None
) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int | float):
        bound = f"in (0.0, {max_val}]" if max_val is not None else "positive finite float"
        raise InvalidExprError(f"RiskLimits.{name} must be a {bound}, got {val!r}.")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0 or (max_val is not None and fv > max_val):
        bound = f"in (0.0, {max_val}]" if max_val is not None else "> 0.0"
        raise InvalidExprError(f"RiskLimits.{name} must be finite and {bound}, got {val!r}.")
    return fv


def _validate_opt_pos_int(val: int | None, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise InvalidExprError(f"RiskLimits.{name} must be an integer >= 1, got {val!r}.")
    return int(val)


@dataclass(frozen=True, slots=True)
class RiskLimits:
    """Hard strategy- and account-level runtime risk gates and circuit breakers.

    All percentage fields use decimal ratios in ``(0.0, 1.0]`` (e.g. ``0.10`` = 10%).
    Reduce-only exit/flatten orders are NEVER blocked by any limit or tripped breaker.
    """

    max_drawdown_pct: float | None = None
    max_daily_loss_pct: float | None = None
    max_daily_loss_usd: float | None = None
    max_order_notional_usd: float | None = None
    max_gross_leverage: float | None = None
    max_consecutive_rejections: int | None = None
    on_trip: RiskOnTrip | RiskOnTripLiteral = RiskOnTrip.FLATTEN_AND_HALT
    stop_on_trip: bool = False

    def __post_init__(self) -> None:
        for field_name, max_val in (
            ("max_drawdown_pct", 1.0),
            ("max_daily_loss_pct", 1.0),
            ("max_daily_loss_usd", None),
            ("max_order_notional_usd", None),
            ("max_gross_leverage", None),
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_opt_float(getattr(self, field_name), field_name, max_val=max_val),
            )
        object.__setattr__(
            self,
            "max_consecutive_rejections",
            _validate_opt_pos_int(self.max_consecutive_rejections, "max_consecutive_rejections"),
        )
        if not isinstance(self.on_trip, RiskOnTrip):
            try:
                object.__setattr__(self, "on_trip", RiskOnTrip(str(self.on_trip)))
            except ValueError as exc:
                raise InvalidExprError(
                    "RiskLimits.on_trip must be 'flatten_and_halt' or 'halt', "
                    f"got {self.on_trip!r}."
                ) from exc
        if not isinstance(self.stop_on_trip, bool):
            raise InvalidExprError(
                f"RiskLimits.stop_on_trip must be a bool, got {self.stop_on_trip!r}."
            )

    @property
    def has_any_limit(self) -> bool:
        """Return ``True`` if at least one numeric risk gate is configured."""
        return any(
            getattr(self, f) is not None
            for f in (
                "max_drawdown_pct",
                "max_daily_loss_pct",
                "max_daily_loss_usd",
                "max_order_notional_usd",
                "max_gross_leverage",
                "max_consecutive_rejections",
            )
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["on_trip"] = str(self.on_trip)
        return out


@dataclass(frozen=True, slots=True)
class RiskTripRecord:
    """Immutable audit record emitted when a risk circuit breaker trips."""

    reason: str
    detail: str
    ts_event: int
    equity: float
    high_water_mark: float
    daily_anchor_equity: float
    consecutive_rejections: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RiskTripRecord:
        return cls(
            reason=str(data.get("reason", "")),
            detail=str(data.get("detail", "")),
            ts_event=_parse_opt_int(data.get("ts_event")) or 0,
            equity=_decode_opt_float(data.get("equity")),
            high_water_mark=_decode_opt_float(data.get("high_water_mark")),
            daily_anchor_equity=_decode_opt_float(data.get("daily_anchor_equity")),
            consecutive_rejections=_parse_opt_int(data.get("consecutive_rejections")) or 0,
        )


class RiskGuard:
    """Explicit ``ARMED`` -> ``TRIPPED`` runtime risk circuit breaker state machine."""

    __slots__ = (
        "_limits",
        "blocked_orders",
        "consecutive_rejections",
        "daily_anchor_day",
        "daily_anchor_equity",
        "high_water_mark",
        "last_equity",
        "state",
        "trip_record",
    )

    def __init__(self, limits: RiskLimits) -> None:
        self._limits = limits
        self.reset()

    @property
    def limits(self) -> RiskLimits:
        return self._limits

    @property
    def is_tripped(self) -> bool:
        return self.state is RiskBreakerState.TRIPPED

    def reset(self) -> None:
        self.state: RiskBreakerState = RiskBreakerState.ARMED
        self.high_water_mark: float = math.nan
        self.daily_anchor_day: int = -1
        self.daily_anchor_equity: float = math.nan
        self.last_equity: float = math.nan
        self.consecutive_rejections: int = 0
        self.blocked_orders: int = 0
        self.trip_record: RiskTripRecord | None = None

    def reset_trip(self) -> None:
        """Explicitly re-arm a tripped breaker while resetting rejection streak."""
        self.state = RiskBreakerState.ARMED
        self.consecutive_rejections = 0
        self.trip_record = None

    def _trip(
        self, *, reason: str, detail: str, ts_event: int, equity: float
    ) -> RiskTripRecord:
        record = RiskTripRecord(
            reason=reason,
            detail=detail,
            ts_event=int(ts_event),
            equity=equity,
            high_water_mark=self.high_water_mark,
            daily_anchor_equity=self.daily_anchor_equity,
            consecutive_rejections=self.consecutive_rejections,
        )
        self.state = RiskBreakerState.TRIPPED
        self.trip_record = record
        return record

    def _block(self, reason: str) -> str:
        self.blocked_orders += 1
        return reason

    def adjust_for_capital_flow(
        self, amount: float, *, equity_before: float | None = None
    ) -> None:
        """Adjust HWM & daily anchor for an external deposit/withdrawal without false trips."""
        flow = float(amount)
        if not math.isfinite(flow) or flow == 0.0:
            return
        ref_eq = (
            float(equity_before)
            if equity_before is not None and math.isfinite(float(equity_before))
            else self.last_equity
        )
        if math.isfinite(self.high_water_mark) and self.high_water_mark > 0.0:
            if math.isfinite(ref_eq) and ref_eq > 0.0 and (ref_eq + flow) > 0.0:
                self.high_water_mark *= (ref_eq + flow) / ref_eq
            else:
                self.high_water_mark = max(0.0, self.high_water_mark + flow)
        if math.isfinite(self.daily_anchor_equity):
            self.daily_anchor_equity = max(0.0, self.daily_anchor_equity + flow)
        if math.isfinite(self.last_equity):
            self.last_equity = max(0.0, self.last_equity + flow)

    def evaluate_equity(self, equity: float, ts_event: int) -> RiskTripRecord | None:
        """Update equity watermarks and check drawdown / daily-loss kill-switches."""
        eq = float(equity)
        if not math.isfinite(eq):
            return None
        self.last_equity = eq

        if eq > 0.0 and (not math.isfinite(self.high_water_mark) or eq > self.high_water_mark):
            self.high_water_mark = eq

        day_ord = int(ts_event) // _DAY_NS if ts_event > 0 else -1
        if day_ord >= 0 and day_ord != self.daily_anchor_day:
            self.daily_anchor_day = day_ord
            self.daily_anchor_equity = eq
        elif not math.isfinite(self.daily_anchor_equity) and eq > 0.0:
            self.daily_anchor_equity = eq

        match self.state:
            case RiskBreakerState.TRIPPED:
                return None
            case RiskBreakerState.ARMED:
                pass

        lim = self._limits
        if (
            lim.max_drawdown_pct is not None
            and math.isfinite(self.high_water_mark)
            and self.high_water_mark > 0.0
        ):
            dd = (self.high_water_mark - eq) / self.high_water_mark
            if dd >= lim.max_drawdown_pct:
                return self._trip(
                    reason="max_drawdown",
                    detail=(
                        f"drawdown {dd * 100.0:.2f}% >= limit {lim.max_drawdown_pct * 100.0:.2f}% "
                        f"(equity={eq:.2f}, hwm={self.high_water_mark:.2f})"
                    ),
                    ts_event=ts_event,
                    equity=eq,
                )

        if math.isfinite(self.daily_anchor_equity) and self.daily_anchor_equity > 0.0:
            daily_loss = self.daily_anchor_equity - eq
            if lim.max_daily_loss_usd is not None and daily_loss >= lim.max_daily_loss_usd:
                return self._trip(
                    reason="max_daily_loss_usd",
                    detail=(
                        f"daily loss ${daily_loss:.2f} >= limit ${lim.max_daily_loss_usd:.2f} "
                        f"(equity={eq:.2f}, day_open={self.daily_anchor_equity:.2f})"
                    ),
                    ts_event=ts_event,
                    equity=eq,
                )
            if lim.max_daily_loss_pct is not None:
                daily_loss_pct = daily_loss / self.daily_anchor_equity
                if daily_loss_pct >= lim.max_daily_loss_pct:
                    return self._trip(
                        reason="max_daily_loss_pct",
                        detail=(
                            f"daily loss {daily_loss_pct * 100.0:.2f}% >= limit "
                            f"{lim.max_daily_loss_pct * 100.0:.2f}% "
                            f"(equity={eq:.2f}, day_open={self.daily_anchor_equity:.2f})"
                        ),
                        ts_event=ts_event,
                        equity=eq,
                    )

        return None

    def check_new_order(
        self,
        *,
        order_notional: float,
        current_gross_notional: float,
        equity: float,
        is_reduce_only: bool = False,
    ) -> str | None:
        """Validate a prospective order; reduce-only exits are never blocked."""
        if is_reduce_only:
            return None
        match self.state:
            case RiskBreakerState.TRIPPED:
                reason = self.trip_record.reason if self.trip_record is not None else "tripped"
                return self._block(f"risk_breaker_tripped:{reason}")
            case RiskBreakerState.ARMED:
                pass

        notional = float(order_notional)
        if not math.isfinite(notional) or notional < 0.0:
            return self._block("invalid_order_notional")

        lim = self._limits
        if lim.max_order_notional_usd is not None and notional > lim.max_order_notional_usd:
            return self._block(
                f"max_order_notional_usd:order={notional:.2f}>cap={lim.max_order_notional_usd:.2f}"
            )

        if lim.max_gross_leverage is not None:
            eq = float(equity)
            gross_now = max(0.0, float(current_gross_notional))
            if not math.isfinite(eq) or eq <= 0.0:
                return self._block("max_gross_leverage:non_positive_equity")
            max_gross_usd = eq * lim.max_gross_leverage
            tol = max(1e-6, _GROSS_EPS_REL * max_gross_usd)
            if (gross_now + notional) > (max_gross_usd + tol):
                return self._block(
                    f"max_gross_leverage:projected={gross_now + notional:.2f}>"
                    f"cap={max_gross_usd:.2f}"
                )

        return None

    def on_order_accepted(self) -> None:
        """Reset consecutive rejection counter on any accepted or filled order."""
        self.consecutive_rejections = 0

    def on_order_rejected(
        self, *, ts_event: int, client_order_id: str = "", reason: str = ""
    ) -> RiskTripRecord | None:
        """Record an order rejection/denial and trip if ``max_consecutive_rejections`` is hit."""
        self.consecutive_rejections += 1
        match self.state:
            case RiskBreakerState.TRIPPED:
                return None
            case RiskBreakerState.ARMED:
                cap = self._limits.max_consecutive_rejections
                if cap is not None and self.consecutive_rejections >= cap:
                    return self._trip(
                        reason="max_consecutive_rejections",
                        detail=(
                            f"{self.consecutive_rejections} consecutive order rejections >= "
                            f"limit {cap} (last_order={client_order_id}, reason={reason!r})"
                        ),
                        ts_event=ts_event,
                        equity=self.last_equity,
                    )
                return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "high_water_mark": _encode_opt_float(self.high_water_mark),
            "daily_anchor_day": int(self.daily_anchor_day),
            "daily_anchor_equity": _encode_opt_float(self.daily_anchor_equity),
            "last_equity": _encode_opt_float(self.last_equity),
            "consecutive_rejections": int(self.consecutive_rejections),
            "blocked_orders": int(self.blocked_orders),
            "trip_record": self.trip_record.to_dict() if self.trip_record is not None else None,
        }

    def load_from_dict(self, data: Mapping[str, Any]) -> None:
        raw_state = data.get("state")
        try:
            self.state = (
                RiskBreakerState(raw_state)
                if isinstance(raw_state, str)
                else RiskBreakerState.ARMED
            )
        except ValueError:
            self.state = RiskBreakerState.ARMED
        self.high_water_mark = _decode_opt_float(data.get("high_water_mark"))
        day = _parse_opt_int(data.get("daily_anchor_day"))
        self.daily_anchor_day = day if day is not None else -1
        self.daily_anchor_equity = _decode_opt_float(data.get("daily_anchor_equity"))
        self.last_equity = _decode_opt_float(data.get("last_equity"))
        self.consecutive_rejections = _parse_opt_int(data.get("consecutive_rejections")) or 0
        self.blocked_orders = _parse_opt_int(data.get("blocked_orders")) or 0
        raw_trip = data.get("trip_record")
        self.trip_record = (
            RiskTripRecord.from_dict(raw_trip) if isinstance(raw_trip, Mapping) else None
        )


__all__ = [
    "RiskBreakerState",
    "RiskGuard",
    "RiskLimits",
    "RiskOnTrip",
    "RiskOnTripLiteral",
    "RiskTripRecord",
]
