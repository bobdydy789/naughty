"""Strategy compiler mapping declarative Strategy ASTs to NautilusTrader v2."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, Self

import numpy as np

if TYPE_CHECKING:
    import polars as pl
from nautilus_trader.common import Clock, TimeEvent
from nautilus_trader.core import UUID4
from nautilus_trader.indicators import (
    AdaptiveMovingAverage,
    AverageTrueRange,
    BollingerBands,
    DonchianChannel,
    DoubleExponentialMovingAverage,
    ExponentialMovingAverage,
    HullMovingAverage,
    KeltnerChannel,
    MovingAverageConvergenceDivergence,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
    Stochastics,
    StochasticsDMethod,
    WeightedMovingAverage,
    WilderMovingAverage,
)
from nautilus_trader.model import (
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    ContingencyType,
    Currency,
    InstrumentId,
    LimitOrder,
    OmsType,
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
    OrderSide,
    OrderType,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    Price,
    PriceType,
    Quantity,
    StopMarketOrder,
    StrategyId,
    TimeInForce,
    TrailingOffsetType,
    TriggerType,
    Venue,
)
from nautilus_trader.trading import Strategy as NautilusStrategy
from nautilus_trader.trading import StrategyConfig

from naughty.cs import CsExpr, CsOp, eval_cs_op
from naughty.expr import (
    BarField,
    BinaryExpr,
    BinaryOp,
    ClipExpr,
    CompilationError,
    CooldownExpr,
    CrossExpr,
    ExprDType,
    HoldConflict,
    HoldExpr,
    InvalidExprError,
    LagExpr,
    LiteralExpr,
    SessionClockExpr,
    StreamField,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
    WhenExpr,
    parse_clock_time_sec,
    parse_timeframe_ns,
    parse_timeframe_spec,
    resolve_zoneinfo,
)
from naughty.portfolio import (
    BarHistoryEntry,
    BarSnapshot,
    PortfolioContext,
    PortfolioModel,
    model_history_window,
)
from naughty.strategy import (
    DriftMode,
    DurationKind,
    DurationSpec,
    InstrumentsInput,
    MissingBarPolicy,
    OppositePolicy,
    OrderKind,
    OrderSpec,
    PriceRule,
    PriceRuleKind,
    ReenterMode,
    ScaleOutSpec,
    SessionFlattenSpec,
    SideRule,
    SizeKind,
    SlotSpec,
    StopAnchor,
    StopCooldown,
    StopLossSpec,
    StopRef,
    Strategy,
    StrategyMode,
    StrategyPlan,
)
from naughty.streams import AuxStreamUpdate
from naughty.ta import (
    AdxExpr,
    AtrExpr,
    BBandsNode,
    DemaExpr,
    DonchianNode,
    EmaExpr,
    EwmaExpr,
    HmaExpr,
    KamaExpr,
    KeltnerNode,
    MacdNode,
    MultiOutputRoot,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RingBuffer,
    RmaExpr,
    RollingBetaExpr,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StochNode,
    StreamingAdx,
    StreamingBBands,
    StreamingEwma,
    StreamingRollingBeta,
    StreamingRollingStats,
    StreamingUdf,
    UdfExpr,
    WmaExpr,
    compute_bbands_width,
)

_BAR_FIELD_COL: Final[dict[str, int]] = {
    "open": 0,
    "high": 1,
    "low": 2,
    "close": 3,
    "volume": 4,
}

_UNIT_TO_BAR_AGG: Final[dict[str, BarAggregation]] = {
    "s": BarAggregation.SECOND,
    "m": BarAggregation.MINUTE,
    "h": BarAggregation.HOUR,
    "d": BarAggregation.DAY,
    "w": BarAggregation.WEEK,
}

_DIAGNOSTIC_KEYS: Final[tuple[str, ...]] = (
    "stop_hits",
    "tp_hits",
    "trail_hits",
    "max_hold_exits",
    "signal_exits",
    "session_flattens",
    "scale_outs",
    "rebalances",
    "dust_skips",
    "conflict_skips",
    "late_bars",
)

_STATE_BLOB_KEY: Final[str] = "naughty_state_v1"
_COOLDOWN_NEVER_FIRED: Final[int] = -1_000_000_000
_EMPTY_FLOAT_MAP: Final[Mapping[str, float]] = MappingProxyType({})
_EMPTY_HISTORY_MAP: Final[Mapping[str, tuple[BarHistoryEntry, ...]]] = MappingProxyType({})
_DAY_NS: Final[int] = 86_400_000_000_000
_WEEK_NS: Final[int] = 7 * _DAY_NS
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS  # 1970-01-05T00:00:00Z (ISO Monday)


def _is_timeframe_boundary(ts_event: int, tf_ns: int) -> bool:
    """Return ``True`` when ``ts_event`` aligns to ``tf_ns`` (ISO Monday 00:00 UTC for ``w``)."""
    if tf_ns % _WEEK_NS == 0:
        return (ts_event - _MONDAY_EPOCH_OFFSET_NS) % tf_ns == 0
    return ts_event % tf_ns == 0


def _next_flatten_ts_ns(after_ts_ns: int, spec: SessionFlattenSpec) -> int:
    """Compute the next DST-aware flatten bell UTC timestamp strictly after ``after_ts_ns``."""
    zone = resolve_zoneinfo(spec.tz)
    _, target_sec = parse_clock_time_sec(spec.time)
    hh, rem = divmod(target_sec, 3600)
    mm, ss = divmod(rem, 60)
    target_t = time(hh, mm, ss)

    dt_local = datetime.fromtimestamp(after_ts_ns / 1_000_000_000.0, tz=UTC).astimezone(zone)
    cand_day = dt_local.date()
    cand_local = datetime.combine(cand_day, target_t, tzinfo=zone)
    cand_ns = int(cand_local.astimezone(UTC).timestamp() * 1_000_000_000)
    if cand_ns <= after_ts_ns:
        cand_local = datetime.combine(cand_day + timedelta(days=1), target_t, tzinfo=zone)
        cand_ns = int(cand_local.astimezone(UTC).timestamp() * 1_000_000_000)
    return cand_ns


def _resolve_target_price_unrestricted(
    rule_kind: PriceRuleKind,
    val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    """Resolve target price allowing dynamic AT prices that have crossed entry."""
    if not math.isfinite(val) or not math.isfinite(anchor_px) or anchor_px <= 0.0:
        return math.nan
    match rule_kind:
        case PriceRuleKind.AT:
            return val if val > 0.0 else math.nan
        case PriceRuleKind.OFFSET:
            if val <= 0.0:
                return math.nan
            return anchor_px + val if side is OrderSide.BUY else anchor_px - val
        case PriceRuleKind.PCT:
            if val <= 0.0:
                return math.nan
            return anchor_px * (1.0 + val) if side is OrderSide.BUY else anchor_px * (1.0 - val)


def _make_external_bar_type(instrument_id: InstrumentId, timeframe: str) -> BarType:
    step, unit = parse_timeframe_spec(timeframe)
    spec = BarSpecification(step, _UNIT_TO_BAR_AGG[unit], PriceType.LAST)
    return BarType(instrument_id, spec, AggregationSource.EXTERNAL)


def _encode_opt_float(val: float) -> float | None:
    return val if math.isfinite(val) else None


def _decode_opt_float(val: object) -> float:
    if isinstance(val, int | float) and not isinstance(val, bool):
        return float(val)
    return math.nan


def _instrument_multiplier(inst: Any) -> float:
    mult = getattr(inst, "multiplier", None)
    if mult is None:
        return 1.0
    if hasattr(mult, "as_double"):
        val = float(mult.as_double())
        return val if val > 0.0 else 1.0
    val = float(mult)
    return val if val > 0.0 else 1.0


def _unit_notional(inst: Any, price: float) -> float:
    if not math.isfinite(price) or price <= 0.0:
        return math.nan
    mult = _instrument_multiplier(inst)
    if bool(getattr(inst, "is_inverse", False)):
        return mult / price
    return price * mult


def _quantize_qty_down(inst: Any, raw_qty: float) -> tuple[float, Quantity | None]:
    """Quantize ``raw_qty`` toward zero using ``inst.size_increment`` and ``make_qty``."""
    if not math.isfinite(raw_qty) or raw_qty <= 0.0:
        return 0.0, None
    size_inc_obj = getattr(inst, "size_increment", None)
    inc_dec = (
        Decimal(str(size_inc_obj))
        if size_inc_obj is not None
        else Decimal(10) ** (-int(getattr(inst, "size_precision", 6)))
    )
    if inc_dec <= 0:
        inc_dec = Decimal("0.000001")
    raw_dec = Decimal(f"{raw_qty:.12f}")
    steps = (raw_dec / inc_dec).to_integral_value(rounding=ROUND_DOWN)
    floored_dec = steps * inc_dec
    if floored_dec <= 0:
        return 0.0, None
    qty_obj = inst.make_qty(floored_dec)
    qty_f = float(qty_obj.as_double())
    if qty_f <= 0.0:
        return 0.0, None
    return qty_f, qty_obj


def _meets_min_limits(inst: Any, qty_f: float, ref_price: float) -> bool:
    if qty_f <= 0.0 or not math.isfinite(ref_price) or ref_price <= 0.0:
        return False
    min_qty_obj = getattr(inst, "min_quantity", None)
    if min_qty_obj is not None and qty_f + 1e-12 < float(min_qty_obj.as_double()):
        return False
    min_notional_obj = getattr(inst, "min_notional", None)
    if min_notional_obj is not None:
        notional = qty_f * _unit_notional(inst, ref_price)
        if notional + 1e-9 < float(min_notional_obj.as_double()):
            return False
    return True


def _eval_entry_order_price(
    kind: OrderKind,
    rule_kind: PriceRuleKind,
    rule_val: float,
    side: OrderSide,
    close_px: float,
) -> float:
    if not math.isfinite(rule_val) or not math.isfinite(close_px) or close_px <= 0.0:
        return math.nan
    match rule_kind:
        case PriceRuleKind.AT:
            return rule_val
        case PriceRuleKind.OFFSET:
            if rule_val < 0.0:
                return math.nan
            if kind is OrderKind.LIMIT:
                return close_px - rule_val if side is OrderSide.BUY else close_px + rule_val
            return close_px + rule_val if side is OrderSide.BUY else close_px - rule_val
        case PriceRuleKind.PCT:
            if rule_val < 0.0:
                return math.nan
            if kind is OrderKind.LIMIT:
                return (
                    close_px * (1.0 - rule_val)
                    if side is OrderSide.BUY
                    else close_px * (1.0 + rule_val)
                )
            return (
                close_px * (1.0 + rule_val)
                if side is OrderSide.BUY
                else close_px * (1.0 - rule_val)
            )


def _compute_sl_price(
    rule_kind: PriceRuleKind,
    frozen_val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    if not math.isfinite(frozen_val) or not math.isfinite(anchor_px) or anchor_px <= 0.0:
        return math.nan
    match rule_kind:
        case PriceRuleKind.PCT:
            if frozen_val <= 0.0:
                return math.nan
            px = (
                anchor_px * (1.0 - frozen_val)
                if side is OrderSide.BUY
                else anchor_px * (1.0 + frozen_val)
            )
        case PriceRuleKind.OFFSET:
            if frozen_val <= 0.0:
                return math.nan
            px = anchor_px - frozen_val if side is OrderSide.BUY else anchor_px + frozen_val
        case PriceRuleKind.AT:
            px = frozen_val
    if not math.isfinite(px) or px <= 0.0:
        return math.nan
    if side is OrderSide.BUY and px >= anchor_px:
        return math.nan
    if side is OrderSide.SELL and px <= anchor_px:
        return math.nan
    return px


def _compute_tp_price(
    rule_kind: PriceRuleKind,
    frozen_val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    if not math.isfinite(frozen_val) or not math.isfinite(anchor_px) or anchor_px <= 0.0:
        return math.nan
    match rule_kind:
        case PriceRuleKind.PCT:
            if frozen_val <= 0.0:
                return math.nan
            px = (
                anchor_px * (1.0 + frozen_val)
                if side is OrderSide.BUY
                else anchor_px * (1.0 - frozen_val)
            )
        case PriceRuleKind.OFFSET:
            if frozen_val <= 0.0:
                return math.nan
            px = anchor_px + frozen_val if side is OrderSide.BUY else anchor_px - frozen_val
        case PriceRuleKind.AT:
            px = frozen_val
    if not math.isfinite(px) or px <= 0.0:
        return math.nan
    if side is OrderSide.BUY and px <= anchor_px:
        return math.nan
    if side is OrderSide.SELL and px >= anchor_px:
        return math.nan
    return px


# ============================================================================
# 1. Pre-Compiled Flat-Slot Execution Tape (Zero Per-Bar AST Recursion)
# ============================================================================


class _SlotExecutor(Protocol):
    slot_id: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None: ...

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None: ...


def _lane_active(
    step_active_tf: np.ndarray,
    lane_idx: int,
    sym_idx: int | None,
    ref_indices: tuple[int, ...],
    is_vec: bool,
) -> bool:
    if sym_idx is not None and not bool(step_active_tf[sym_idx]):
        return False
    if is_vec and not bool(step_active_tf[lane_idx]):
        return False
    return all(bool(step_active_tf[r]) for r in ref_indices)


@dataclass(slots=True)
class _LiteralFloatExec:
    slot_id: int
    value: float

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf, step_active_tf
        fbuf[self.slot_id, :] = self.value

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = self.value


@dataclass(slots=True)
class _LiteralBoolExec:
    slot_id: int
    value: bool

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del fbuf, ohlcv_tf, step_active_tf
        bbuf[self.slot_id, :] = self.value

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        bbuf[self.slot_id, :] = self.value


@dataclass(slots=True)
class _BarFieldVecExec:
    slot_id: int
    col_idx: int
    num_tradable: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, step_active_tf
        fbuf[self.slot_id, : self.num_tradable] = ohlcv_tf[: self.num_tradable, self.col_idx]

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _BarFieldSymExec:
    slot_id: int
    sym_idx: int
    col_idx: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, step_active_tf
        fbuf[self.slot_id, :] = float(ohlcv_tf[self.sym_idx, self.col_idx])

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _SessionClockExec:
    slot_id: int
    expr: SessionClockExpr
    tf_ns: int
    ts_box: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del fbuf, ohlcv_tf, step_active_tf
        ts_ns = int(self.ts_box[0])
        bbuf[self.slot_id, :] = self.expr.evaluate_ts_ns(ts_ns, self.tf_ns) if ts_ns > 0 else False

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        bbuf[self.slot_id, :] = False


@dataclass(slots=True)
class _TimeframeBridgeExec:
    slot_id: int
    src_slot_id: int
    is_bool: bool

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf, step_active_tf
        if self.is_bool:
            bbuf[self.slot_id, :] = bbuf[self.src_slot_id, :]
        else:
            fbuf[self.slot_id, :] = fbuf[self.src_slot_id, :]

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.is_bool:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _UnaryExec:
    slot_id: int
    src_slot_id: int
    op: UnaryOp
    is_vec: bool
    width: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf, step_active_tf
        sid = self.slot_id
        src = self.src_slot_id
        if self.is_vec:
            w = self.width
            match self.op:
                case UnaryOp.NEG:
                    fbuf[sid, :w] = -fbuf[src, :w]
                case UnaryOp.ABS:
                    fbuf[sid, :w] = np.abs(fbuf[src, :w])
                case UnaryOp.LOG:
                    arr = fbuf[src, :w]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        fbuf[sid, :w] = np.where(arr > 0.0, np.log(arr), np.nan)
                case UnaryOp.NOT:
                    bbuf[sid, :w] = ~bbuf[src, :w]
                case UnaryOp.AS_FLOAT:
                    fbuf[sid, :w] = np.where(bbuf[src, :w], 1.0, 0.0)
        else:
            match self.op:
                case UnaryOp.NEG:
                    fbuf[sid, :] = -float(fbuf[src, 0])
                case UnaryOp.ABS:
                    fbuf[sid, :] = abs(float(fbuf[src, 0]))
                case UnaryOp.LOG:
                    x = float(fbuf[src, 0])
                    fbuf[sid, :] = math.log(x) if (math.isfinite(x) and x > 0.0) else math.nan
                case UnaryOp.NOT:
                    bbuf[sid, :] = not bool(bbuf[src, 0])
                case UnaryOp.AS_FLOAT:
                    fbuf[sid, :] = 1.0 if bool(bbuf[src, 0]) else 0.0

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.op is UnaryOp.NOT:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _BinaryExec:
    slot_id: int
    left_slot_id: int
    right_slot_id: int
    op: BinaryOp
    left_dtype: ExprDType
    is_vec: bool
    width: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf, step_active_tf
        sid = self.slot_id
        ls = self.left_slot_id
        rs = self.right_slot_id
        if self.is_vec:
            w = self.width
            match self.op:
                case BinaryOp.ADD:
                    fbuf[sid, :w] = fbuf[ls, :w] + fbuf[rs, :w]
                case BinaryOp.SUB:
                    fbuf[sid, :w] = fbuf[ls, :w] - fbuf[rs, :w]
                case BinaryOp.MUL:
                    fbuf[sid, :w] = fbuf[ls, :w] * fbuf[rs, :w]
                case BinaryOp.DIV:
                    num = fbuf[ls, :w]
                    den = fbuf[rs, :w]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        raw = np.where(den != 0.0, num / den, np.nan)
                    fbuf[sid, :w] = np.where(np.isfinite(raw), raw, np.nan)
                case BinaryOp.POW:
                    base = fbuf[ls, :w]
                    exp = fbuf[rs, :w]
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        raw = np.power(base, exp)
                    fbuf[sid, :w] = np.where(np.isfinite(raw), raw, np.nan)
                case BinaryOp.LT:
                    with np.errstate(invalid="ignore"):
                        bbuf[sid, :w] = fbuf[ls, :w] < fbuf[rs, :w]
                case BinaryOp.LE:
                    with np.errstate(invalid="ignore"):
                        bbuf[sid, :w] = fbuf[ls, :w] <= fbuf[rs, :w]
                case BinaryOp.GT:
                    with np.errstate(invalid="ignore"):
                        bbuf[sid, :w] = fbuf[ls, :w] > fbuf[rs, :w]
                case BinaryOp.GE:
                    with np.errstate(invalid="ignore"):
                        bbuf[sid, :w] = fbuf[ls, :w] >= fbuf[rs, :w]
                case BinaryOp.EQ:
                    if self.left_dtype is ExprDType.BOOL:
                        bbuf[sid, :w] = bbuf[ls, :w] == bbuf[rs, :w]
                    else:
                        with np.errstate(invalid="ignore"):
                            bbuf[sid, :w] = fbuf[ls, :w] == fbuf[rs, :w]
                case BinaryOp.NE:
                    if self.left_dtype is ExprDType.BOOL:
                        bbuf[sid, :w] = bbuf[ls, :w] != bbuf[rs, :w]
                    else:
                        la = fbuf[ls, :w]
                        ra = fbuf[rs, :w]
                        with np.errstate(invalid="ignore"):
                            bbuf[sid, :w] = np.isfinite(la) & np.isfinite(ra) & (la != ra)
                case BinaryOp.AND:
                    bbuf[sid, :w] = bbuf[ls, :w] & bbuf[rs, :w]
                case BinaryOp.OR:
                    bbuf[sid, :w] = bbuf[ls, :w] | bbuf[rs, :w]
        else:
            match self.op:
                case BinaryOp.ADD:
                    fbuf[sid, :] = float(fbuf[ls, 0]) + float(fbuf[rs, 0])
                case BinaryOp.SUB:
                    fbuf[sid, :] = float(fbuf[ls, 0]) - float(fbuf[rs, 0])
                case BinaryOp.MUL:
                    fbuf[sid, :] = float(fbuf[ls, 0]) * float(fbuf[rs, 0])
                case BinaryOp.DIV:
                    a = float(fbuf[ls, 0])
                    b = float(fbuf[rs, 0])
                    if not (math.isfinite(a) and math.isfinite(b)) or b == 0.0:
                        fbuf[sid, :] = math.nan
                    else:
                        res = a / b
                        fbuf[sid, :] = res if math.isfinite(res) else math.nan
                case BinaryOp.POW:
                    a = float(fbuf[ls, 0])
                    b = float(fbuf[rs, 0])
                    fbuf[sid, :] = _safe_scalar_pow(a, b)
                case BinaryOp.LT:
                    bbuf[sid, :] = float(fbuf[ls, 0]) < float(fbuf[rs, 0])
                case BinaryOp.LE:
                    bbuf[sid, :] = float(fbuf[ls, 0]) <= float(fbuf[rs, 0])
                case BinaryOp.GT:
                    bbuf[sid, :] = float(fbuf[ls, 0]) > float(fbuf[rs, 0])
                case BinaryOp.GE:
                    bbuf[sid, :] = float(fbuf[ls, 0]) >= float(fbuf[rs, 0])
                case BinaryOp.EQ:
                    if self.left_dtype is ExprDType.BOOL:
                        bbuf[sid, :] = bool(bbuf[ls, 0]) is bool(bbuf[rs, 0])
                    else:
                        bbuf[sid, :] = float(fbuf[ls, 0]) == float(fbuf[rs, 0])
                case BinaryOp.NE:
                    if self.left_dtype is ExprDType.BOOL:
                        bbuf[sid, :] = bool(bbuf[ls, 0]) is not bool(bbuf[rs, 0])
                    else:
                        a = float(fbuf[ls, 0])
                        b = float(fbuf[rs, 0])
                        bbuf[sid, :] = math.isfinite(a) and math.isfinite(b) and (a != b)
                case BinaryOp.AND:
                    bbuf[sid, :] = bool(bbuf[ls, 0]) and bool(bbuf[rs, 0])
                case BinaryOp.OR:
                    bbuf[sid, :] = bool(bbuf[ls, 0]) or bool(bbuf[rs, 0])

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.op in (
            BinaryOp.ADD,
            BinaryOp.SUB,
            BinaryOp.MUL,
            BinaryOp.DIV,
            BinaryOp.POW,
        ):
            fbuf[self.slot_id, :] = math.nan
        else:
            bbuf[self.slot_id, :] = False


def _safe_scalar_pow(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.nan
    if a < 0.0 and not b.is_integer():
        return math.nan
    if a == 0.0 and b < 0.0:
        return math.nan
    try:
        res = math.pow(a, b)
    except OverflowError, ValueError:
        return math.nan
    return res if math.isfinite(res) else math.nan


@dataclass(slots=True)
class _ClipExec:
    slot_id: int
    src_slot_id: int
    lower: float | None
    upper: float | None
    is_vec: bool
    width: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf, step_active_tf
        if self.is_vec:
            arr = fbuf[self.src_slot_id, : self.width]
            out = arr.copy()
            if self.lower is not None:
                with np.errstate(invalid="ignore"):
                    out = np.where(np.isnan(out), np.nan, np.maximum(out, self.lower))
            if self.upper is not None:
                with np.errstate(invalid="ignore"):
                    out = np.where(np.isnan(out), np.nan, np.minimum(out, self.upper))
            fbuf[self.slot_id, : self.width] = out
        else:
            val = float(fbuf[self.src_slot_id, 0])
            if not math.isfinite(val):
                fbuf[self.slot_id, :] = math.nan
            else:
                if self.lower is not None and val < self.lower:
                    val = self.lower
                if self.upper is not None and val > self.upper:
                    val = self.upper
                fbuf[self.slot_id, :] = val

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _WhenExec:
    slot_id: int
    branch_pairs: tuple[tuple[int, int], ...]
    otherwise_slot_id: int
    is_bool: bool
    is_vec: bool
    width: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf, step_active_tf
        if self.is_vec:
            w = self.width
            if self.is_bool:
                res_b = bbuf[self.otherwise_slot_id, :w].copy()
                for cond_sid, val_sid in reversed(self.branch_pairs):
                    res_b = np.where(bbuf[cond_sid, :w], bbuf[val_sid, :w], res_b)
                bbuf[self.slot_id, :w] = res_b
            else:
                res_f = fbuf[self.otherwise_slot_id, :w].copy()
                for cond_sid, val_sid in reversed(self.branch_pairs):
                    res_f = np.where(bbuf[cond_sid, :w], fbuf[val_sid, :w], res_f)
                fbuf[self.slot_id, :w] = res_f
        else:
            chosen_sid = self.otherwise_slot_id
            for cond_sid, val_sid in self.branch_pairs:
                if bool(bbuf[cond_sid, 0]):
                    chosen_sid = val_sid
                    break
            if self.is_bool:
                bbuf[self.slot_id, :] = bool(bbuf[chosen_sid, 0])
            else:
                fbuf[self.slot_id, :] = float(fbuf[chosen_sid, 0])

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.is_bool:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _LagExec:
    slot_id: int
    src_slot_id: int
    is_bool: bool
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    buffers: tuple[RingBuffer, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf
        for idx, buf in enumerate(self.buffers):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                if self.is_bool:
                    if self.is_vec:
                        bbuf[self.slot_id, idx] = False
                    else:
                        bbuf[self.slot_id, :] = False
                elif self.is_vec:
                    fbuf[self.slot_id, idx] = math.nan
                else:
                    fbuf[self.slot_id, :] = math.nan
                continue

            if self.is_bool:
                curr_b = 1.0 if bool(bbuf[self.src_slot_id, idx]) else 0.0
                prev_b = buf.oldest() if buf.full else math.nan
                buf.push(curr_b)
                out_b = bool(prev_b == 1.0) if math.isfinite(prev_b) else False
                if self.is_vec:
                    bbuf[self.slot_id, idx] = out_b
                else:
                    bbuf[self.slot_id, :] = out_b
            else:
                curr_f = float(fbuf[self.src_slot_id, idx])
                prev_f = buf.oldest() if buf.full else math.nan
                buf.push(curr_f)
                if self.is_vec:
                    fbuf[self.slot_id, idx] = prev_f
                else:
                    fbuf[self.slot_id, :] = prev_f

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        for buf in self.buffers:
            buf.reset()
        if self.is_bool:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _CrossExec:
    slot_id: int
    left_slot_id: int
    right_slot_id: int
    is_above: bool
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    prev_left: np.ndarray
    prev_right: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf
        lanes = self.prev_left.shape[0]
        for idx in range(lanes):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                if self.is_vec:
                    bbuf[self.slot_id, idx] = False
                else:
                    bbuf[self.slot_id, :] = False
                continue

            cl = float(fbuf[self.left_slot_id, idx])
            cr = float(fbuf[self.right_slot_id, idx])
            pl = float(self.prev_left[idx])
            pr = float(self.prev_right[idx])
            self.prev_left[idx] = cl
            self.prev_right[idx] = cr
            ok = math.isfinite(pl) and math.isfinite(pr) and math.isfinite(cl) and math.isfinite(cr)
            if not ok:
                fired = False
            elif self.is_above:
                fired = pl <= pr and cl > cr
            else:
                fired = pl >= pr and cl < cr
            if self.is_vec:
                bbuf[self.slot_id, idx] = fired
            else:
                bbuf[self.slot_id, :] = fired

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        self.prev_left.fill(math.nan)
        self.prev_right.fill(math.nan)
        bbuf[self.slot_id, :] = False


@dataclass(slots=True)
class _HoldExec:
    slot_id: int
    enter_slot_id: int
    exit_slot_id: int
    conflict_enter: bool
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    latches: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del fbuf, ohlcv_tf
        lanes = self.latches.shape[0]
        for idx in range(lanes):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                cur = bool(self.latches[idx])
                if self.is_vec:
                    bbuf[self.slot_id, idx] = cur
                else:
                    bbuf[self.slot_id, :] = cur
                continue

            en = bool(bbuf[self.enter_slot_id, idx])
            ex = bool(bbuf[self.exit_slot_id, idx])
            if en and ex:
                nxt = self.conflict_enter
            elif en:
                nxt = True
            elif ex:
                nxt = False
            else:
                nxt = bool(self.latches[idx])
            self.latches[idx] = nxt
            if self.is_vec:
                bbuf[self.slot_id, idx] = nxt
            else:
                bbuf[self.slot_id, :] = nxt

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        self.latches.fill(False)
        bbuf[self.slot_id, :] = False


@dataclass(slots=True)
class _CooldownExec:
    slot_id: int
    src_slot_id: int
    bars: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    step_counts: np.ndarray
    last_fired: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del fbuf, ohlcv_tf
        lanes = self.last_fired.shape[0]
        for idx in range(lanes):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                if self.is_vec:
                    bbuf[self.slot_id, idx] = False
                else:
                    bbuf[self.slot_id, :] = False
                continue

            t = int(self.step_counts[idx])
            self.step_counts[idx] = t + 1
            src_val = bool(bbuf[self.src_slot_id, idx])
            lf = int(self.last_fired[idx])
            if src_val and (lf < 0 or (t - lf) >= self.bars):
                self.last_fired[idx] = t
                emitted = True
            else:
                emitted = False
            if self.is_vec:
                bbuf[self.slot_id, idx] = emitted
            else:
                bbuf[self.slot_id, :] = emitted

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        self.step_counts.fill(0)
        self.last_fired.fill(_COOLDOWN_NEVER_FIRED)
        bbuf[self.slot_id, :] = False


@dataclass(slots=True)
class _CsExec:
    slot_id: int
    src_slot_id: int
    node: CsExpr[Any]
    universe_where_slot: int | None
    apply_universe_where: bool
    num_tradable: int

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf
        u = self.num_tradable
        active_mask = step_active_tf[:u]
        if self.apply_universe_where and self.universe_where_slot is not None:
            mask = active_mask & bbuf[self.universe_where_slot, :u]
        else:
            mask = active_mask
        res = eval_cs_op(self.node, fbuf[self.src_slot_id, :u], universe_mask=mask)
        if self.node.op in (CsOp.TOP, CsOp.BOTTOM):
            bbuf[self.slot_id, :u] = res
        else:
            fbuf[self.slot_id, :u] = res

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.node.op in (CsOp.TOP, CsOp.BOTTOM):
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _NautilusSingleExec:
    slot_id: int
    src_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    indicators: tuple[Any, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ind in enumerate(self.indicators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                val = float(fbuf[self.src_slot_id, idx])
                if math.isfinite(val):
                    ind.update_raw(val)
                    out = float(ind.value) if bool(ind.initialized) else math.nan
                else:
                    out = math.nan
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _NautilusAtrExec:
    slot_id: int
    high_slot_id: int
    low_slot_id: int
    close_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    indicators: tuple[AverageTrueRange, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ind in enumerate(self.indicators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                h = float(fbuf[self.high_slot_id, idx])
                lo = float(fbuf[self.low_slot_id, idx])
                c = float(fbuf[self.close_slot_id, idx])
                if math.isfinite(h) and math.isfinite(lo) and math.isfinite(c):
                    ind.update_raw(h, lo, c)
                    out = float(ind.value) if bool(ind.initialized) else math.nan
                else:
                    out = math.nan
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _AdxExec:
    slot_id: int
    high_slot_id: int
    low_slot_id: int
    close_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingAdx, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                h = float(fbuf[self.high_slot_id, idx])
                lo = float(fbuf[self.low_slot_id, idx])
                c = float(fbuf[self.close_slot_id, idx])
                out = ev.update(h, lo, c)
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = math.nan


class _MultiKind(Enum):
    BBANDS = "bbands"
    MACD = "macd"
    STOCH = "stoch"
    KELTNER = "keltner"
    DONCHIAN = "donchian"


@dataclass(slots=True)
class _MultiOutputRootExec:
    slot_id: int
    kind: _MultiKind
    child_slots: tuple[int, ...]
    min_valid_bars: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    indicators: tuple[Any, ...]
    valid_counts: np.ndarray
    multi_buf: np.ndarray  # shape = (num_fields, width)

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ind in enumerate(self.indicators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                self._write_nan(idx, fbuf)
                continue

            match self.kind:
                case _MultiKind.BBANDS:
                    val = float(fbuf[self.child_slots[0], idx])
                    if not math.isfinite(val):
                        self._write_nan(idx, fbuf)
                        continue
                    ind.update_raw(val)
                    self.valid_counts[idx] += 1
                    if (
                        not bool(ind.initialized)
                        or int(self.valid_counts[idx]) < self.min_valid_bars
                    ):
                        self._write_nan(idx, fbuf)
                        continue
                    u = float(ind.upper)
                    m = float(ind.middle)
                    lo = float(ind.lower)
                    w = compute_bbands_width(u, m, lo)
                    self._write_vals(idx, (u, m, lo, w), fbuf)

                case _MultiKind.MACD:
                    val = float(fbuf[self.child_slots[0], idx])
                    if not math.isfinite(val):
                        self._write_nan(idx, fbuf)
                        continue
                    ind.update_raw(val)
                    self.valid_counts[idx] += 1
                    if (
                        not bool(ind.initialized)
                        or int(self.valid_counts[idx]) < self.min_valid_bars
                    ):
                        self._write_nan(idx, fbuf)
                        continue
                    self._write_vals(
                        idx,
                        (float(ind.value), float(ind.signal), float(ind.histogram)),
                        fbuf,
                    )

                case _MultiKind.STOCH:
                    h = float(fbuf[self.child_slots[0], idx])
                    lo = float(fbuf[self.child_slots[1], idx])
                    c = float(fbuf[self.child_slots[2], idx])
                    if not (math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
                        self._write_nan(idx, fbuf)
                        continue
                    ind.update_raw(h, lo, c)
                    self.valid_counts[idx] += 1
                    if (
                        not bool(ind.initialized)
                        or int(self.valid_counts[idx]) < self.min_valid_bars
                    ):
                        self._write_nan(idx, fbuf)
                        continue
                    self._write_vals(idx, (float(ind.value_k), float(ind.value_d)), fbuf)

                case _MultiKind.KELTNER:
                    h = float(fbuf[self.child_slots[0], idx])
                    lo = float(fbuf[self.child_slots[1], idx])
                    c = float(fbuf[self.child_slots[2], idx])
                    if not (math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
                        self._write_nan(idx, fbuf)
                        continue
                    ind.update_raw(h, lo, c)
                    self.valid_counts[idx] += 1
                    if (
                        not bool(ind.initialized)
                        or int(self.valid_counts[idx]) < self.min_valid_bars
                    ):
                        self._write_nan(idx, fbuf)
                        continue
                    self._write_vals(
                        idx,
                        (float(ind.middle), float(ind.upper), float(ind.lower)),
                        fbuf,
                    )

                case _MultiKind.DONCHIAN:
                    h = float(fbuf[self.child_slots[0], idx])
                    lo = float(fbuf[self.child_slots[1], idx])
                    if not (math.isfinite(h) and math.isfinite(lo)):
                        self._write_nan(idx, fbuf)
                        continue
                    ind.update_raw(h, lo)
                    self.valid_counts[idx] += 1
                    if (
                        not bool(ind.initialized)
                        or int(self.valid_counts[idx]) < self.min_valid_bars
                    ):
                        self._write_nan(idx, fbuf)
                        continue
                    self._write_vals(
                        idx,
                        (float(ind.middle), float(ind.upper), float(ind.lower)),
                        fbuf,
                    )

    def _write_nan(self, idx: int, fbuf: np.ndarray) -> None:
        if self.is_vec:
            self.multi_buf[:, idx] = math.nan
            fbuf[self.slot_id, idx] = math.nan
        else:
            self.multi_buf[:, :] = math.nan
            fbuf[self.slot_id, :] = math.nan

    def _write_vals(self, idx: int, vals: tuple[float, ...], fbuf: np.ndarray) -> None:
        if self.is_vec:
            for f_i, v in enumerate(vals):
                self.multi_buf[f_i, idx] = v
            fbuf[self.slot_id, idx] = vals[0]
        else:
            for f_i, v in enumerate(vals):
                self.multi_buf[f_i, :] = v
            fbuf[self.slot_id, :] = vals[0]

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        self.valid_counts.fill(0)
        self.multi_buf.fill(math.nan)
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _OutputFieldProjExec:
    slot_id: int
    field_idx: int
    multi_buf: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf, step_active_tf
        fbuf[self.slot_id, :] = self.multi_buf[self.field_idx, :]

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _StreamingBBandsExec:
    slot_id: int
    src_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingBBands, ...]
    multi_buf: np.ndarray

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                u, m, lo, w = math.nan, math.nan, math.nan, math.nan
            else:
                u, m, lo, w = ev.update(float(fbuf[self.src_slot_id, idx]))
            if self.is_vec:
                self.multi_buf[0, idx] = u
                self.multi_buf[1, idx] = m
                self.multi_buf[2, idx] = lo
                self.multi_buf[3, idx] = w
                fbuf[self.slot_id, idx] = u
            else:
                self.multi_buf[0, :] = u
                self.multi_buf[1, :] = m
                self.multi_buf[2, :] = lo
                self.multi_buf[3, :] = w
                fbuf[self.slot_id, :] = u

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        self.multi_buf.fill(math.nan)
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _EwmaExec:
    slot_id: int
    src_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingEwma, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                out = ev.update(float(fbuf[self.src_slot_id, idx]))
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _RollingStatsExec:
    slot_id: int
    src_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingRollingStats, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                out = ev.update(float(fbuf[self.src_slot_id, idx]))
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _RollingBetaExec:
    slot_id: int
    y_slot_id: int
    x_slot_id: int
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingRollingBeta, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                out = ev.update(
                    float(fbuf[self.y_slot_id, idx]),
                    float(fbuf[self.x_slot_id, idx]),
                )
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _UdfExec:
    slot_id: int
    input_slot_ids: tuple[int, ...]
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[StreamingUdf, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            else:
                vals = tuple(float(fbuf[s, idx]) for s in self.input_slot_ids)
                out = ev.update(*vals)
            if self.is_vec:
                fbuf[self.slot_id, idx] = out
            else:
                fbuf[self.slot_id, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class CompiledSubTape:
    """Contiguous pre-compiled executor sequence for a single timeframe clock."""

    timeframe: str
    tf_idx: int
    tf_ns: int
    sym_indices: tuple[int, ...]
    executors: tuple[_SlotExecutor, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        for ex in self.executors:
            ex.step(fbuf, bbuf, ohlcv_tf, step_active_tf)


class BarFreshness(Enum):
    """Explicit bar availability state for a ``(timeframe, symbol)`` lane on a step."""

    UNINITIALIZED = "uninitialized"
    FRESH = "fresh"
    FFILLED = "ffilled"
    STALE_EXPIRED = "stale_expired"
    SKIPPED = "skipped"


@dataclass(slots=True)
class CompiledTape:
    """Flat array-indexed execution tape over contiguous float64/bool_ buffers."""

    num_slots: int
    num_tradable: int
    width: int
    all_symbols: tuple[str, ...]
    sym_to_idx: dict[str, int]
    aux_names: tuple[str, ...]
    aux_name_to_col: dict[str, int]
    base_tf_idx: int
    htf_indices_desc: tuple[int, ...]
    sub_tapes: tuple[CompiledSubTape, ...]
    hold_execs: dict[int, _HoldExec]
    cooldown_execs: dict[int, _CooldownExec]
    udf_execs: dict[int, _UdfExec]
    fbuf: np.ndarray
    bbuf: np.ndarray
    ohlcv: np.ndarray
    prev_close: np.ndarray
    has_init_bar: np.ndarray
    step_active: np.ndarray
    missing_streak: np.ndarray
    bar_is_ffilled: np.ndarray
    stale_expired: np.ndarray
    ts_box: np.ndarray

    def reset(self) -> None:
        self.fbuf.fill(math.nan)
        self.bbuf.fill(False)
        self.ohlcv.fill(math.nan)
        self.prev_close.fill(math.nan)
        self.has_init_bar.fill(False)
        self.step_active.fill(False)
        self.missing_streak.fill(0)
        self.bar_is_ffilled.fill(False)
        self.stale_expired.fill(False)
        self.ts_box[0] = 0
        for sub in self.sub_tapes:
            for ex in sub.executors:
                ex.reset(self.fbuf, self.bbuf)

    def dump_hold_state(self) -> dict[str, list[bool]]:
        return {
            str(sid): [bool(v) for v in ex.latches.tolist()] for sid, ex in self.hold_execs.items()
        }

    def load_hold_state(self, raw: dict[str, Any]) -> None:
        for sid_str, vals in raw.items():
            sid = int(sid_str)
            ex = self.hold_execs.get(sid)
            if ex is not None and isinstance(vals, list) and len(vals) == ex.latches.shape[0]:
                for idx, v in enumerate(vals):
                    b_val = bool(v)
                    ex.latches[idx] = b_val
                    if ex.is_vec:
                        self.bbuf[sid, idx] = b_val
                    else:
                        self.bbuf[sid, :] = b_val

    def dump_cooldown_state(self) -> dict[str, dict[str, list[Any]]]:
        out: dict[str, dict[str, list[Any]]] = {}
        for sid, ex in self.cooldown_execs.items():
            lanes = ex.last_fired.shape[0]
            outputs = [bool(self.bbuf[sid, idx]) for idx in range(lanes)]
            out[str(sid)] = {
                "step_counts": [int(v) for v in ex.step_counts.tolist()],
                "last_fired": [int(v) for v in ex.last_fired.tolist()],
                "outputs": outputs,
            }
        return out

    def load_cooldown_state(self, raw: Mapping[str, Any]) -> None:
        for sid_str, entry in raw.items():
            sid = int(sid_str)
            ex = self.cooldown_execs.get(sid)
            if ex is None or not isinstance(entry, Mapping):
                continue
            lanes = ex.last_fired.shape[0]
            sc_raw = entry.get("step_counts")
            lf_raw = entry.get("last_fired")
            out_raw = entry.get("outputs")
            if isinstance(sc_raw, list) and len(sc_raw) == lanes:
                for idx, v in enumerate(sc_raw):
                    ex.step_counts[idx] = int(v)
            if isinstance(lf_raw, list) and len(lf_raw) == lanes:
                for idx, v in enumerate(lf_raw):
                    ex.last_fired[idx] = int(v)
            if isinstance(out_raw, list) and len(out_raw) == lanes:
                for idx, v in enumerate(out_raw):
                    b_val = bool(v)
                    if ex.is_vec:
                        self.bbuf[sid, idx] = b_val
                    else:
                        self.bbuf[sid, :] = b_val
            else:
                for idx in range(lanes):
                    lf = int(ex.last_fired[idx])
                    sc = int(ex.step_counts[idx])
                    b_val = lf >= 0 and lf == sc - 1
                    if ex.is_vec:
                        self.bbuf[sid, idx] = b_val
                    else:
                        self.bbuf[sid, :] = b_val

    def dump_udf_state(self) -> dict[str, list[dict[str, Any]]]:
        return {
            str(sid): [ev.save_state() for ev in ex.evaluators]
            for sid, ex in self.udf_execs.items()
        }

    def load_udf_state(self, raw: Mapping[str, Any]) -> None:
        for sid_str, lane_states in raw.items():
            sid = int(sid_str)
            ex = self.udf_execs.get(sid)
            if (
                ex is None
                or not isinstance(lane_states, list)
                or len(lane_states) != len(ex.evaluators)
            ):
                continue
            for idx, (ev, st) in enumerate(zip(ex.evaluators, lane_states, strict=True)):
                if isinstance(st, Mapping):
                    ev.load_state(st)
                    val = ev.value
                    if ex.is_vec:
                        self.fbuf[sid, idx] = val
                    else:
                        self.fbuf[sid, :] = val


def _build_slot_executor(
    slot: SlotSpec,
    *,
    plan: StrategyPlan,
    sym_to_idx: dict[str, int],
    aux_name_to_col: dict[str, int],
    ts_box: np.ndarray,
    num_tradable: int,
    width: int,
    multi_buffers: dict[int, np.ndarray],
    hold_execs: dict[int, _HoldExec],
    cooldown_execs: dict[int, _CooldownExec],
    udf_execs: dict[int, _UdfExec],
) -> _SlotExecutor:
    sid = slot.slot_id
    expr = slot.expr
    is_vec = slot.is_per_symbol
    lanes = num_tradable if is_vec else 1
    sym_idx = sym_to_idx[slot.symbol_scope] if slot.symbol_scope is not None else None
    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))

    match expr:
        case LiteralExpr(value=val, _dtype=dt):
            if dt is ExprDType.BOOL:
                return _LiteralBoolExec(slot_id=sid, value=bool(val))
            return _LiteralFloatExec(slot_id=sid, value=float(val))

        case BarField(field=fname, symbol=sym):
            col = _BAR_FIELD_COL[fname]
            if sym is not None:
                return _BarFieldSymExec(slot_id=sid, sym_idx=sym_to_idx[sym], col_idx=col)
            return _BarFieldVecExec(slot_id=sid, col_idx=col, num_tradable=num_tradable)

        case StreamField(name=sname, symbol=sym):
            col = _BAR_FIELD_COL[sname] if sname in _BAR_FIELD_COL else aux_name_to_col[sname]
            if sym is not None:
                return _BarFieldSymExec(slot_id=sid, sym_idx=sym_to_idx[sym], col_idx=col)
            return _BarFieldVecExec(slot_id=sid, col_idx=col, num_tradable=num_tradable)

        case SessionClockExpr():
            tf_str = slot.tf_scope if slot.tf_scope is not None else plan.base_timeframe
            tf_ns = parse_timeframe_ns(tf_str) if tf_str is not None else 0
            return _SessionClockExec(slot_id=sid, expr=expr, tf_ns=tf_ns, ts_box=ts_box)

        case TimeframeExpr():
            return _TimeframeBridgeExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_bool=slot.dtype is ExprDType.BOOL,
            )

        case UnaryExpr(op=uop):
            return _UnaryExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                op=uop,
                is_vec=is_vec,
                width=width,
            )

        case BinaryExpr(op=bop, left=left_expr):
            return _BinaryExec(
                slot_id=sid,
                left_slot_id=slot.child_slots[0],
                right_slot_id=slot.child_slots[1],
                op=bop,
                left_dtype=left_expr.dtype,
                is_vec=is_vec,
                width=width,
            )

        case ClipExpr(lower=lo, upper=hi):
            return _ClipExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                lower=lo,
                upper=hi,
                is_vec=is_vec,
                width=width,
            )

        case WhenExpr(branches=branches):
            n_b = len(branches)
            pairs = tuple(
                (slot.child_slots[2 * i], slot.child_slots[2 * i + 1]) for i in range(n_b)
            )
            otherwise_sid = slot.child_slots[2 * n_b]
            return _WhenExec(
                slot_id=sid,
                branch_pairs=pairs,
                otherwise_slot_id=otherwise_sid,
                is_bool=slot.dtype is ExprDType.BOOL,
                is_vec=is_vec,
                width=width,
            )

        case LagExpr(steps=steps):
            return _LagExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_bool=slot.dtype is ExprDType.BOOL,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                buffers=tuple(RingBuffer(steps) for _ in range(lanes)),
            )

        case CrossExpr(direction=direction):
            return _CrossExec(
                slot_id=sid,
                left_slot_id=slot.child_slots[0],
                right_slot_id=slot.child_slots[1],
                is_above=(direction == "above"),
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                prev_left=np.full(lanes, math.nan, dtype=np.float64),
                prev_right=np.full(lanes, math.nan, dtype=np.float64),
            )

        case HoldExpr(on_conflict=conflict):
            h_exec = _HoldExec(
                slot_id=sid,
                enter_slot_id=slot.child_slots[0],
                exit_slot_id=slot.child_slots[1],
                conflict_enter=(conflict is HoldConflict.ENTER),
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                latches=np.zeros(lanes, dtype=np.bool_),
            )
            hold_execs[sid] = h_exec
            return h_exec

        case CooldownExpr(bars=bars):
            cd_exec = _CooldownExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                bars=bars,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                step_counts=np.zeros(lanes, dtype=np.int64),
                last_fired=np.full(lanes, _COOLDOWN_NEVER_FIRED, dtype=np.int64),
            )
            cooldown_execs[sid] = cd_exec
            return cd_exec

        case CsExpr():
            return _CsExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                node=expr,
                universe_where_slot=plan.universe_where_slot,
                apply_universe_where=(slot.tf_scope == plan.base_timeframe),
                num_tradable=num_tradable,
            )

        case SmaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(SimpleMovingAverage(p) for _ in range(lanes)),
            )

        case EmaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(ExponentialMovingAverage(p) for _ in range(lanes)),
            )

        case RmaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(WilderMovingAverage(p) for _ in range(lanes)),
            )

        case WmaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(WeightedMovingAverage(p) for _ in range(lanes)),
            )

        case DemaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(DoubleExponentialMovingAverage(p) for _ in range(lanes)),
            )

        case HmaExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(HullMovingAverage(p) for _ in range(lanes)),
            )

        case KamaExpr(period=p, fast_period=fp, slow_period=sp):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(AdaptiveMovingAverage(p, fp, sp) for _ in range(lanes)),
            )

        case EwmaExpr(alpha=a, min_periods=mp):
            return _EwmaExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(StreamingEwma(a, mp) for _ in range(lanes)),
            )

        case RsiExpr(period=p):
            return _NautilusSingleExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(RelativeStrengthIndex(p) for _ in range(lanes)),
            )

        case AtrExpr(period=p, method=m):
            ma_t = (
                MovingAverageType.Simple
                if m == "sma"
                else (MovingAverageType.Exponential if m == "ema" else MovingAverageType.Wilder)
            )
            return _NautilusAtrExec(
                slot_id=sid,
                high_slot_id=slot.child_slots[0],
                low_slot_id=slot.child_slots[1],
                close_slot_id=slot.child_slots[2],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(AverageTrueRange(p, ma_t) for _ in range(lanes)),
            )

        case AdxExpr(period=p):
            return _AdxExec(
                slot_id=sid,
                high_slot_id=slot.child_slots[0],
                low_slot_id=slot.child_slots[1],
                close_slot_id=slot.child_slots[2],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(StreamingAdx(p) for _ in range(lanes)),
            )

        case BBandsNode(period=p, k=k, ddof=ddof, ma=ma_kind):
            mbuf = np.full((4, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
            if ddof == 0:
                bb_ma = (
                    MovingAverageType.Exponential if ma_kind == "ema" else MovingAverageType.Simple
                )
                return _MultiOutputRootExec(
                    slot_id=sid,
                    kind=_MultiKind.BBANDS,
                    child_slots=slot.child_slots,
                    min_valid_bars=p,
                    is_vec=is_vec,
                    sym_idx=sym_idx,
                    ref_indices=ref_indices,
                    indicators=tuple(BollingerBands(p, k, bb_ma) for _ in range(lanes)),
                    valid_counts=np.zeros(lanes, dtype=np.int64),
                    multi_buf=mbuf,
                )
            return _StreamingBBandsExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(
                    StreamingBBands(p, k, ddof=ddof, ma=ma_kind) for _ in range(lanes)
                ),
                multi_buf=mbuf,
            )

        case KeltnerNode(period=p, mult=m):
            mbuf = np.full((3, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
            return _MultiOutputRootExec(
                slot_id=sid,
                kind=_MultiKind.KELTNER,
                child_slots=slot.child_slots,
                min_valid_bars=p,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(KeltnerChannel(p, m) for _ in range(lanes)),
                valid_counts=np.zeros(lanes, dtype=np.int64),
                multi_buf=mbuf,
            )

        case DonchianNode(period=p):
            mbuf = np.full((3, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
            return _MultiOutputRootExec(
                slot_id=sid,
                kind=_MultiKind.DONCHIAN,
                child_slots=slot.child_slots,
                min_valid_bars=p,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(DonchianChannel(p) for _ in range(lanes)),
                valid_counts=np.zeros(lanes, dtype=np.int64),
                multi_buf=mbuf,
            )

        case MacdNode(fast=f, slow=s, signal=sig):
            mbuf = np.full((3, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
            return _MultiOutputRootExec(
                slot_id=sid,
                kind=_MultiKind.MACD,
                child_slots=slot.child_slots,
                min_valid_bars=s + sig - 1,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(
                    MovingAverageConvergenceDivergence(f, s, sig) for _ in range(lanes)
                ),
                valid_counts=np.zeros(lanes, dtype=np.int64),
                multi_buf=mbuf,
            )

        case StochNode(period_k=pk, period_d=pd):
            mbuf = np.full((2, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
            return _MultiOutputRootExec(
                slot_id=sid,
                kind=_MultiKind.STOCH,
                child_slots=slot.child_slots,
                min_valid_bars=pk + pd - 1,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                indicators=tuple(
                    Stochastics(
                        pk,
                        pd,
                        1,
                        MovingAverageType.Simple,
                        StochasticsDMethod.Ratio,
                    )
                    for _ in range(lanes)
                ),
                valid_counts=np.zeros(lanes, dtype=np.int64),
                multi_buf=mbuf,
            )

        case OutputFieldExpr(root=root_node, field_name=fname):
            root_sid = slot.child_slots[0]
            field_idx = root_node.output_fields().index(fname)
            return _OutputFieldProjExec(
                slot_id=sid,
                field_idx=field_idx,
                multi_buf=multi_buffers[root_sid],
            )

        case RetExpr() | RetVolExpr() | RollingStatExpr():
            return _RollingStatsExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(StreamingRollingStats.from_expr(expr) for _ in range(lanes)),
            )

        case RollingBetaExpr():
            return _RollingBetaExec(
                slot_id=sid,
                y_slot_id=slot.child_slots[0],
                x_slot_id=slot.child_slots[1],
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(StreamingRollingBeta.from_expr(expr) for _ in range(lanes)),
            )

        case UdfExpr():
            u_exec = _UdfExec(
                slot_id=sid,
                input_slot_ids=slot.child_slots,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                evaluators=tuple(StreamingUdf.from_expr(expr) for _ in range(lanes)),
            )
            udf_execs[sid] = u_exec
            return u_exec

        case MultiOutputRoot():
            raise CompilationError(f"Unsupported MultiOutputRoot subclass {type(expr).__name__}.")

        case _:
            raise CompilationError(f"Unsupported AST node in compiler: {type(expr).__name__}.")


def _compile_tape(plan: StrategyPlan) -> CompiledTape:
    if plan.base_timeframe is None or plan.tradable_symbols is None:
        raise CompilationError("StrategyPlan requires resolved base_timeframe and instruments.")

    tradable = plan.tradable_symbols
    all_symbols = (*tradable, *plan.reference_only_symbols)
    sym_to_idx = {sym: i for i, sym in enumerate(all_symbols)}
    aux_names = tuple(sorted(plan.required_streams))
    aux_name_to_col = {name: 5 + i for i, name in enumerate(aux_names)}
    num_cols = 5 + len(aux_names)

    num_slots = len(plan.slots)
    num_tradable = len(tradable)
    width = max(1, num_tradable)
    num_all_syms = len(all_symbols)
    num_tfs = len(plan.timeframes)

    fbuf = np.full((num_slots, width), math.nan, dtype=np.float64)
    bbuf = np.zeros((num_slots, width), dtype=np.bool_)
    ohlcv = np.full((num_tfs, num_all_syms, num_cols), math.nan, dtype=np.float64)
    prev_close = np.full((num_tfs, num_all_syms), math.nan, dtype=np.float64)
    has_init_bar = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    step_active = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    missing_streak = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    bar_is_ffilled = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    stale_expired = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    ts_box = np.zeros(1, dtype=np.int64)

    multi_buffers: dict[int, np.ndarray] = {}
    hold_execs: dict[int, _HoldExec] = {}
    cooldown_execs: dict[int, _CooldownExec] = {}
    udf_execs: dict[int, _UdfExec] = {}
    execs_by_tf: dict[str, list[_SlotExecutor]] = {tf: [] for tf in plan.timeframes}
    sym_sets_by_tf: dict[str, set[int]] = {tf: set() for tf in plan.timeframes}
    sym_sets_by_tf[plan.base_timeframe].update(range(num_tradable))

    for slot in plan.slots:
        tf_key = slot.tf_scope if slot.tf_scope is not None else plan.base_timeframe
        if isinstance(slot.expr, BarField | StreamField):
            if slot.expr.symbol is not None:
                sym_sets_by_tf[tf_key].add(sym_to_idx[slot.expr.symbol])
            else:
                sym_sets_by_tf[tf_key].update(range(num_tradable))
        ex = _build_slot_executor(
            slot,
            plan=plan,
            sym_to_idx=sym_to_idx,
            aux_name_to_col=aux_name_to_col,
            ts_box=ts_box,
            num_tradable=num_tradable,
            width=width,
            multi_buffers=multi_buffers,
            hold_execs=hold_execs,
            cooldown_execs=cooldown_execs,
            udf_execs=udf_execs,
        )
        ex.reset(fbuf, bbuf)
        execs_by_tf[tf_key].append(ex)

    for tf in plan.timeframes:
        if not sym_sets_by_tf[tf]:
            sym_sets_by_tf[tf].update(range(num_tradable))

    sub_tapes = tuple(
        CompiledSubTape(
            timeframe=tf,
            tf_idx=tf_i,
            tf_ns=parse_timeframe_ns(tf),
            sym_indices=tuple(sorted(sym_sets_by_tf[tf])),
            executors=tuple(execs_by_tf[tf]),
        )
        for tf_i, tf in enumerate(plan.timeframes)
    )
    base_tf_idx = plan.timeframes.index(plan.base_timeframe)
    htf_indices_desc = tuple(i for i in reversed(range(num_tfs)) if i != base_tf_idx)

    return CompiledTape(
        num_slots=num_slots,
        num_tradable=num_tradable,
        width=width,
        all_symbols=all_symbols,
        sym_to_idx=sym_to_idx,
        aux_names=aux_names,
        aux_name_to_col=aux_name_to_col,
        base_tf_idx=base_tf_idx,
        htf_indices_desc=htf_indices_desc,
        sub_tapes=sub_tapes,
        hold_execs=hold_execs,
        cooldown_execs=cooldown_execs,
        udf_execs=udf_execs,
        fbuf=fbuf,
        bbuf=bbuf,
        ohlcv=ohlcv,
        prev_close=prev_close,
        has_init_bar=has_init_bar,
        step_active=step_active,
        missing_streak=missing_streak,
        bar_is_ffilled=bar_is_ffilled,
        stale_expired=stale_expired,
        ts_box=ts_box,
    )


# ============================================================================
# 2. Synchronized ts_event Barrier FSM (BarrierPhase + BarrierContext)
# ============================================================================


class BarrierPhase(Enum):
    """Explicit state of the ``ts_event`` synchronized bar coalescing barrier."""

    IDLE = "idle"
    COLLECTING = "collecting"
    FLUSHED = "flushed"


@dataclass(frozen=True, slots=True)
class FlushBatch:
    """Coalesced ``(tf_idx, sym_idx) -> (open, high, low, close, volume)`` batch at ``ts_event``."""

    ts_event: int
    bars: dict[tuple[int, int], tuple[float, float, float, float, float]]


@dataclass(slots=True)
class BarrierContext:
    """Explicit mutable state context for ``BarrierFSM``."""

    phase: BarrierPhase = BarrierPhase.IDLE
    active_ts_event: int = -1
    last_flushed_ts_event: int = -1
    first_arrival_ns: int = 0
    alert_name: str | None = None
    expected_feeds: set[tuple[int, int]] = field(default_factory=set)
    buffered_bars: dict[tuple[int, int], tuple[float, float, float, float, float]] = field(
        default_factory=dict
    )


class BarrierFSM:
    """Explicit ``match/case`` state machine coalescing coincident ``on_bar`` updates."""

    __slots__ = (
        "_base_tf_idx",
        "_is_live",
        "_num_symbols",
        "_sync_grace_ns",
        "_tf_ns",
        "_tf_sym_indices",
        "ctx",
        "late_bars",
    )

    def __init__(
        self,
        *,
        tf_ns: tuple[int, ...],
        base_tf_idx: int,
        num_symbols: int,
        sync_grace_ms: int,
        is_live: bool = False,
        tf_sym_indices: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        self._tf_ns = tf_ns
        self._base_tf_idx = base_tf_idx
        self._num_symbols = num_symbols
        self._sync_grace_ns = sync_grace_ms * 1_000_000
        self._is_live = is_live
        self._tf_sym_indices = (
            tf_sym_indices
            if tf_sym_indices is not None
            else tuple(tuple(range(num_symbols)) for _ in tf_ns)
        )
        self.ctx = BarrierContext()
        self.late_bars = 0

    @property
    def is_live(self) -> bool:
        return self._is_live

    def set_live_mode(self, is_live: bool) -> None:
        self._is_live = is_live

    def set_tf_sym_indices(self, tf_sym_indices: tuple[tuple[int, ...], ...]) -> None:
        """Restrict expected barrier feeds (e.g. live mode excluding non-subscribed ref feeds)."""
        self._tf_sym_indices = tf_sym_indices

    def _compute_expected_feeds(self, ts_event: int) -> set[tuple[int, int]]:
        expected: set[tuple[int, int]] = set()
        for tf_i, ns in enumerate(self._tf_ns):
            if tf_i == self._base_tf_idx or _is_timeframe_boundary(ts_event, ns):
                for sym_i in self._tf_sym_indices[tf_i]:
                    expected.add((tf_i, sym_i))
        return expected

    def _cancel_active_timer(self, clock: Clock) -> None:
        name = self.ctx.alert_name
        if name is not None:
            if name in clock.timer_names():
                clock.cancel_timer(name)
            self.ctx.alert_name = None

    def _start_collecting(
        self,
        *,
        tf_idx: int,
        sym_idx: int,
        ts_event: int,
        ohlcv: tuple[float, float, float, float, float],
        now_ns: int,
        clock: Clock,
        alert_cb: Callable[[TimeEvent], None],
    ) -> FlushBatch | None:
        self.ctx.phase = BarrierPhase.COLLECTING
        self.ctx.active_ts_event = ts_event
        self.ctx.first_arrival_ns = now_ns
        self.ctx.expected_feeds = self._compute_expected_feeds(ts_event)
        self.ctx.buffered_bars.clear()
        self.ctx.buffered_bars[(tf_idx, sym_idx)] = ohlcv

        if self.ctx.expected_feeds.issubset(self.ctx.buffered_bars.keys()):
            return self._transition_to_flushed()

        if self._is_live and self._sync_grace_ns == 0:
            return self._transition_to_flushed()

        alert_name = f"naughty_flush_{ts_event}"
        alert_ns = now_ns + self._sync_grace_ns if self._is_live else max(ts_event + 1, now_ns + 1)
        if alert_name in clock.timer_names():
            clock.cancel_timer(alert_name)
        clock.set_time_alert_ns(alert_name, alert_ns, alert_cb)
        self.ctx.alert_name = alert_name
        return None

    def _transition_to_flushed(self) -> FlushBatch:
        ts = self.ctx.active_ts_event
        batch = FlushBatch(ts_event=ts, bars=dict(self.ctx.buffered_bars))
        self.ctx.buffered_bars.clear()
        self.ctx.expected_feeds.clear()
        self.ctx.last_flushed_ts_event = ts
        self.ctx.alert_name = None
        self.ctx.phase = BarrierPhase.FLUSHED
        return batch

    def on_bar(
        self,
        *,
        tf_idx: int,
        sym_idx: int,
        ts_event: int,
        ohlcv: tuple[float, float, float, float, float],
        now_ns: int,
        clock: Clock,
        alert_cb: Callable[[TimeEvent], None],
    ) -> tuple[FlushBatch, ...]:
        """Ingest one bar event and return zero, one, or two ready ``FlushBatch`` items."""
        if ts_event <= self.ctx.last_flushed_ts_event:
            self.late_bars += 1
            return ()

        match self.ctx.phase:
            case BarrierPhase.IDLE | BarrierPhase.FLUSHED:
                batch = self._start_collecting(
                    tf_idx=tf_idx,
                    sym_idx=sym_idx,
                    ts_event=ts_event,
                    ohlcv=ohlcv,
                    now_ns=now_ns,
                    clock=clock,
                    alert_cb=alert_cb,
                )
                return (batch,) if batch is not None else ()

            case BarrierPhase.COLLECTING:
                if ts_event < self.ctx.active_ts_event:
                    self.late_bars += 1
                    return ()
                if ts_event > self.ctx.active_ts_event:
                    self._cancel_active_timer(clock)
                    first_batch = self._transition_to_flushed()
                    second_batch = self._start_collecting(
                        tf_idx=tf_idx,
                        sym_idx=sym_idx,
                        ts_event=ts_event,
                        ohlcv=ohlcv,
                        now_ns=now_ns,
                        clock=clock,
                        alert_cb=alert_cb,
                    )
                    if second_batch is not None:
                        return (first_batch, second_batch)
                    return (first_batch,)

                self.ctx.buffered_bars[(tf_idx, sym_idx)] = ohlcv
                if self.ctx.expected_feeds.issubset(self.ctx.buffered_bars.keys()):
                    self._cancel_active_timer(clock)
                    return (self._transition_to_flushed(),)
                return ()

    def on_alert(self, alert_name: str, clock: Clock) -> FlushBatch | None:
        """Handle scheduled flush alert event."""
        match self.ctx.phase:
            case BarrierPhase.COLLECTING:
                if self.ctx.alert_name != alert_name:
                    return None
                self._cancel_active_timer(clock)
                return self._transition_to_flushed()
            case BarrierPhase.IDLE | BarrierPhase.FLUSHED:
                return None

    def flush_pending(self, clock: Clock) -> FlushBatch | None:
        """Flush any pending ``COLLECTING`` batch on strategy stop."""
        match self.ctx.phase:
            case BarrierPhase.COLLECTING:
                self._cancel_active_timer(clock)
                return self._transition_to_flushed()
            case BarrierPhase.IDLE | BarrierPhase.FLUSHED:
                return None

    def reset(self) -> None:
        self.ctx = BarrierContext()
        self.late_bars = 0


# ============================================================================
# 3. Mode A Per-Symbol Lifecycle FSM (LifecycleState + LifecycleContext)
# ============================================================================


class LifecycleState(Enum):
    """Explicit per-symbol OMS lifecycle state for Mode A discrete trades."""

    FLAT_READY = "flat_ready"
    FLAT_LOCKOUT = "flat_lockout"
    ENTRY_WORKING = "entry_working"
    OPEN_PROTECTED = "open_protected"
    EXITING = "exiting"
    REVERSING = "reversing"


class LifecycleActionKind(Enum):
    """Command emitted by ``LifecycleFSM`` step evaluation."""

    NONE = "none"
    CANCEL_EXPIRED_ENTRY = "cancel_expired_entry"
    CLOSE_SIGNAL = "close_signal"
    CLOSE_MAX_HOLD = "close_max_hold"
    CLOSE_SESSION_FLATTEN = "close_session_flatten"
    REVERSE_POSITION = "reverse_position"


class UnfilledTerminationOutcome(Enum):
    """Explicit action returned by ``LifecycleFSM.on_order_terminated_unfilled``."""

    NONE = "none"
    CANCEL_BRACKET_CHILDREN = "cancel_bracket_children"
    RESIZE_PARTIAL_PROTECTION = "resize_partial_protection"
    RECOVER_OPEN_POSITION = "recover_open_position"
    RECOVER_FLAT_POSITION = "recover_flat_position"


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

    def to_dict(self) -> dict[str, Any]:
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
    def from_dict(cls, raw: dict[str, Any]) -> FrozenRiskSpec:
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


@dataclass(slots=True)
class LifecycleContext:
    """Explicit mutable state context for one tradable instrument's ``LifecycleFSM``."""

    state: LifecycleState = LifecycleState.FLAT_READY
    side: OrderSide | None = None
    lockout_side: OrderSide | None = None
    pending_reverse_side: OrderSide | None = None
    entry_order_id: ClientOrderId | None = None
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
    frozen_risk: FrozenRiskSpec = field(default_factory=FrozenRiskSpec)

    def clear_position_fields(self) -> None:
        self.side = None
        self.entry_order_id = None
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
        self.frozen_risk = FrozenRiskSpec()

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "side": self.side.name if self.side is not None else None,
            "lockout_side": self.lockout_side.name if self.lockout_side is not None else None,
            "pending_reverse_side": (
                self.pending_reverse_side.name if self.pending_reverse_side is not None else None
            ),
            "entry_order_id": str(self.entry_order_id) if self.entry_order_id else None,
            "sl_order_id": str(self.sl_order_id) if self.sl_order_id else None,
            "tp_order_id": str(self.tp_order_id) if self.tp_order_id else None,
            "trail_order_id": str(self.trail_order_id) if self.trail_order_id else None,
            "exit_order_id": str(self.exit_order_id) if self.exit_order_id else None,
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
            "scale_out_order_id": (
                str(self.scale_out_order_id) if self.scale_out_order_id else None
            ),
            "scale_out_ts_event": self.scale_out_ts_event,
            "be_moved": self.be_moved,
            "frozen_risk": self.frozen_risk.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LifecycleContext:
        def _parse_side(val: object) -> OrderSide | None:
            if val == "BUY":
                return OrderSide.BUY
            if val == "SELL":
                return OrderSide.SELL
            return None

        def _parse_cid(val: object) -> ClientOrderId | None:
            return ClientOrderId(str(val)) if isinstance(val, str) and val else None

        dl = raw.get("entry_deadline_ns")
        fdl = raw.get("flatten_deadline_ns")
        return cls(
            state=LifecycleState(str(raw.get("state", LifecycleState.FLAT_READY.value))),
            side=_parse_side(raw.get("side")),
            lockout_side=_parse_side(raw.get("lockout_side")),
            pending_reverse_side=_parse_side(raw.get("pending_reverse_side")),
            entry_order_id=_parse_cid(raw.get("entry_order_id")),
            sl_order_id=_parse_cid(raw.get("sl_order_id")),
            tp_order_id=_parse_cid(raw.get("tp_order_id")),
            trail_order_id=_parse_cid(raw.get("trail_order_id")),
            exit_order_id=_parse_cid(raw.get("exit_order_id")),
            entry_submitted_ts=int(raw.get("entry_submitted_ts", 0)),
            entry_bars_elapsed=int(raw.get("entry_bars_elapsed", 0)),
            entry_deadline_ns=int(dl) if isinstance(dl, int) else None,
            opened_ts_event=int(raw.get("opened_ts_event", 0)),
            hold_bars_elapsed=int(raw.get("hold_bars_elapsed", 0)),
            filled_qty=float(raw.get("filled_qty", 0.0)),
            protected_qty=float(raw.get("protected_qty", raw.get("filled_qty", 0.0))),
            avg_entry_px=_decode_opt_float(raw.get("avg_entry_px")),
            flatten_deadline_ns=int(fdl) if isinstance(fdl, int) else None,
            scale_out_done=bool(raw.get("scale_out_done", False)),
            scale_out_order_id=_parse_cid(raw.get("scale_out_order_id")),
            scale_out_ts_event=int(raw.get("scale_out_ts_event", 0)),
            be_moved=bool(raw.get("be_moved", False)),
            frozen_risk=FrozenRiskSpec.from_dict(dict(raw.get("frozen_risk", {}))),
        )


class LifecycleFSM:
    """Explicit ``match/case`` OMS state machine for a single Mode A symbol."""

    __slots__ = (
        "_long_rule",
        "_max_hold",
        "_runner_max_hold",
        "_session_flatten",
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
        runner_max_hold: DurationSpec | None = None,
        session_flatten: SessionFlattenSpec | None = None,
    ) -> None:
        self.symbol = symbol
        self._long_rule = long_rule
        self._short_rule = short_rule
        self._max_hold = max_hold
        self._runner_max_hold = runner_max_hold
        self._session_flatten = session_flatten
        self.ctx = LifecycleContext()

    @property
    def occupies_slot(self) -> bool:
        match self.ctx.state:
            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                return False
            case (
                LifecycleState.ENTRY_WORKING
                | LifecycleState.OPEN_PROTECTED
                | LifecycleState.EXITING
                | LifecycleState.REVERSING
            ):
                return True

    def _rule_for_side(self, side: OrderSide | None) -> SideRule | None:
        if side is OrderSide.BUY:
            return self._long_rule
        if side is OrderSide.SELL:
            return self._short_rule
        return None

    def _entry_expired(self, ts_event: int, order_spec: OrderSpec) -> bool:
        exp = order_spec.expire
        if exp is None:
            return False
        match exp.kind:
            case DurationKind.BARS:
                assert exp.bars is not None
                if ts_event > self.ctx.entry_submitted_ts:
                    self.ctx.entry_bars_elapsed += 1
                return self.ctx.entry_bars_elapsed >= exp.bars
            case DurationKind.WALL:
                return (
                    self.ctx.entry_deadline_ns is not None
                    and ts_event >= self.ctx.entry_deadline_ns
                )

    def _max_hold_reached(self, ts_event: int) -> bool:
        mh = (
            self._runner_max_hold
            if (self.ctx.scale_out_done and self._runner_max_hold is not None)
            else self._max_hold
        )
        if mh is None:
            return False
        match mh.kind:
            case DurationKind.BARS:
                assert mh.bars is not None
                if ts_event > self.ctx.opened_ts_event:
                    self.ctx.hold_bars_elapsed += 1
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
                if self._session_flatten_reached(ts_event):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                rule = self._rule_for_side(self.ctx.side)
                if rule is not None and self._entry_expired(ts_event, rule.order):
                    return (
                        LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                        False,
                    )
                return LifecycleStepDecision(), False

            case LifecycleState.OPEN_PROTECTED:
                rule = self._rule_for_side(self.ctx.side)
                expired_partial = (
                    self.ctx.entry_order_id is not None
                    and rule is not None
                    and self._entry_expired(ts_event, rule.order)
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
                    if same_exit:
                        return LifecycleStepDecision(action=LifecycleActionKind.CLOSE_SIGNAL), True
                    if expired_partial:
                        return (
                            LifecycleStepDecision(action=LifecycleActionKind.CANCEL_EXPIRED_ENTRY),
                            True,
                        )
                    return LifecycleStepDecision(), True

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
    ) -> None:
        """Transition ``FLAT_READY | FLAT_LOCKOUT -> ENTRY_WORKING`` BEFORE submitting entry."""
        match self.ctx.state:
            case LifecycleState.FLAT_READY | LifecycleState.FLAT_LOCKOUT:
                if (
                    self.ctx.state is LifecycleState.FLAT_LOCKOUT
                    and self.ctx.lockout_side is not None
                    and side is self.ctx.lockout_side
                ):
                    raise RuntimeError(
                        f"Cannot enter locked-out side {side} for {self.symbol} in FLAT_LOCKOUT."
                    )
                self.ctx.state = LifecycleState.ENTRY_WORKING
                self.ctx.side = side
                self.ctx.lockout_side = None
                self.ctx.pending_reverse_side = None
                self.ctx.entry_order_id = entry_order_id
                self.ctx.sl_order_id = sl_order_id
                self.ctx.tp_order_id = tp_order_id
                self.ctx.trail_order_id = None
                self.ctx.exit_order_id = None
                self.ctx.entry_submitted_ts = ts_event
                self.ctx.entry_bars_elapsed = 0
                self.ctx.entry_deadline_ns = deadline_ns
                self.ctx.opened_ts_event = 0
                self.ctx.hold_bars_elapsed = 0
                self.ctx.filled_qty = 0.0
                self.ctx.protected_qty = 0.0
                self.ctx.avg_entry_px = math.nan
                self.ctx.flatten_deadline_ns = (
                    _next_flatten_ts_ns(ts_event, self._session_flatten)
                    if self._session_flatten is not None and ts_event > 0
                    else None
                )
                self.ctx.scale_out_done = False
                self.ctx.scale_out_order_id = None
                self.ctx.scale_out_ts_event = 0
                self.ctx.be_moved = False
                self.ctx.frozen_risk = frozen_risk
            case _:
                raise RuntimeError(
                    f"Invalid begin_entry transition for {self.symbol} from {self.ctx.state}."
                )

    def begin_exit(
        self,
        *,
        exit_order_id: ClientOrderId,
        reverse_to: OrderSide | None = None,
    ) -> None:
        """Transition ``OPEN_PROTECTED -> EXITING | REVERSING`` BEFORE submitting market close."""
        match self.ctx.state:
            case LifecycleState.OPEN_PROTECTED:
                self.ctx.entry_order_id = None
                self.ctx.sl_order_id = None
                self.ctx.tp_order_id = None
                self.ctx.trail_order_id = None
                self.ctx.exit_order_id = exit_order_id
                if reverse_to is not None:
                    self.ctx.pending_reverse_side = reverse_to
                    self.ctx.state = LifecycleState.REVERSING
                else:
                    self.ctx.pending_reverse_side = None
                    self.ctx.state = LifecycleState.EXITING
            case _:
                return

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

        if leaves_qty <= 1e-12:
            self.ctx.entry_order_id = None

        match self.ctx.state:
            case LifecycleState.ENTRY_WORKING:
                self.ctx.opened_ts_event = ts_event
                self.ctx.hold_bars_elapsed = 0
                if self._session_flatten is not None and ts_event > 0:
                    self.ctx.flatten_deadline_ns = _next_flatten_ts_ns(
                        ts_event, self._session_flatten
                    )
                self.ctx.state = LifecycleState.OPEN_PROTECTED
            case LifecycleState.OPEN_PROTECTED:
                return
            case _:
                return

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
        """
        match self.ctx.state:
            case LifecycleState.ENTRY_WORKING:
                if self.ctx.entry_order_id == cid:
                    has_children = (
                        self.ctx.sl_order_id is not None or self.ctx.tp_order_id is not None
                    )
                    self.ctx.clear_position_fields()
                    self.ctx.state = LifecycleState.FLAT_READY
                    return (
                        UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN
                        if has_children
                        else UnfilledTerminationOutcome.NONE
                    )
                if self.ctx.sl_order_id == cid:
                    self.ctx.sl_order_id = None
                elif self.ctx.tp_order_id == cid:
                    self.ctx.tp_order_id = None
                return UnfilledTerminationOutcome.NONE

            case LifecycleState.OPEN_PROTECTED:
                # Partial fill remainder canceled/expired: keep OPEN_PROTECTED & resize SL/TP!
                if self.ctx.entry_order_id == cid:
                    self.ctx.entry_order_id = None
                    return UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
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


# ============================================================================
# 4. Mode B Two-Phase Rebalancer & Stop-Cooldown FSM
# ============================================================================


class RebalancePhase(Enum):
    """Explicit async two-phase sell-before-buy portfolio rebalance state."""

    IDLE = "idle"
    PHASE1_REDUCING = "phase1_reducing"
    PHASE2_INCREASING = "phase2_increasing"


class StopCooldownState(Enum):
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "rebalance_px": _encode_opt_float(self.rebalance_px),
            "cooldown_from_sign": self.cooldown_from_sign,
            "cooldown_ts_event": self.cooldown_ts_event,
            "stop_close_order_id": (
                str(self.stop_close_order_id) if self.stop_close_order_id else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LegStopContext:
        cid_raw = raw.get("stop_close_order_id")
        return cls(
            state=StopCooldownState(str(raw.get("state", StopCooldownState.ACTIVE.value))),
            rebalance_px=_decode_opt_float(raw.get("rebalance_px")),
            cooldown_from_sign=int(raw.get("cooldown_from_sign", 0)),
            cooldown_ts_event=int(raw.get("cooldown_ts_event", -1)),
            stop_close_order_id=(
                ClientOrderId(str(cid_raw)) if isinstance(cid_raw, str) and cid_raw else None
            ),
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


class RebalancerFSM:
    """Explicit ``match/case`` state machine for Mode B two-phase portfolio rebalancing."""

    __slots__ = ("_cooldown_policy", "ctx")

    def __init__(self, *, num_legs: int, cooldown_policy: StopCooldown) -> None:
        self._cooldown_policy = cooldown_policy
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])

    def trigger_leg_stop(
        self,
        *,
        leg_idx: int,
        position_sign: int,
        ts_event: int,
        close_order_id: ClientOrderId,
    ) -> None:
        leg = self.ctx.legs[leg_idx]
        leg.stop_close_order_id = close_order_id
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
                raw_sign = 1 if raw_weight > 1e-12 else (-1 if raw_weight < -1e-12 else 0)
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
        for leg in self.ctx.legs:
            if leg.stop_close_order_id == cid:
                leg.stop_close_order_id = None

        match self.ctx.phase:
            case RebalancePhase.IDLE:
                return False

            case RebalancePhase.PHASE1_REDUCING:
                self.ctx.pending_p1_ids.discard(cid)
                return not self.ctx.pending_p1_ids and not self.ctx.dispatching_batch

            case RebalancePhase.PHASE2_INCREASING:
                self.ctx.pending_p2_ids.discard(cid)
                if not self.ctx.pending_p2_ids and not self.ctx.dispatching_batch:
                    self.ctx.phase = RebalancePhase.IDLE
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
        self.ctx = RebalancerContext(legs=[LegStopContext() for _ in range(num_legs)])


# ============================================================================
# 5. PyO3 NaughtyStrategyConfig & Compiled NaughtyStrategy
# ============================================================================


class NaughtyStrategyConfig(StrategyConfig):
    """PyO3-compatible configuration for compiled ``NaughtyStrategy`` instances."""

    timeframe: str
    missing_bar: MissingBarPolicy
    ffill_limit: int | None
    sync_grace_ms: int
    rebalance_timeout_ms: int
    is_live: bool | None

    def __new__(
        cls,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = False,
        manage_gtd_expiry: bool = False,
    ) -> Self:
        del timeframe, missing_bar, ffill_limit, sync_grace_ms, rebalance_timeout_ms, is_live
        return StrategyConfig.__new__(
            cls,
            strategy_id=strategy_id,  # ty: ignore[unknown-argument]
            order_id_tag=order_id_tag,  # ty: ignore[unknown-argument]
            oms_type=oms_type,  # ty: ignore[unknown-argument]
            manage_contingent_orders=manage_contingent_orders,  # ty: ignore[unknown-argument]
            manage_gtd_expiry=manage_gtd_expiry,  # ty: ignore[unknown-argument]
        )

    def __init__(
        self,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = False,
        manage_gtd_expiry: bool = False,
    ) -> None:
        del strategy_id, order_id_tag, oms_type, manage_contingent_orders, manage_gtd_expiry
        self.timeframe = timeframe
        self.missing_bar = missing_bar
        self.ffill_limit = ffill_limit
        self.sync_grace_ms = sync_grace_ms
        self.rebalance_timeout_ms = rebalance_timeout_ms
        self.is_live = is_live


class NaughtyStrategy(NautilusStrategy):
    """Native ``nautilus_trader.trading.Strategy`` executing a compiled ``StrategyPlan``."""

    def __new__(
        cls,
        config: NaughtyStrategyConfig | None = None,
        *args: object,
        **kwargs: object,
    ) -> Self:
        del args, kwargs
        return NautilusStrategy.__new__(cls, config)  # ty: ignore[too-many-positional-arguments]

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: StrategyPlan,
    ) -> None:
        super().__init__(config)
        if (
            plan.base_timeframe is None
            or plan.instrument_map is None
            or plan.tradable_symbols is None
        ):
            raise CompilationError("NaughtyStrategy requires a fully bound StrategyPlan.")

        self._cfg = config
        self._spec = strategy_spec
        self._plan = plan
        self._missing_bar: MissingBarPolicy = config.missing_bar
        self._ffill_limit: int | None = config.ffill_limit
        self._rebalance_timeout_ns = config.rebalance_timeout_ms * 1_000_000
        self._portfolio_model: PortfolioModel | None = (
            strategy_spec.weights_spec.model if strategy_spec.weights_spec is not None else None
        )
        self._model_history_window: int = (
            model_history_window(self._portfolio_model) if self._portfolio_model is not None else 0
        )

        self._inst_map: dict[str, InstrumentId] = dict(plan.instrument_map)
        self._tradable_symbols: tuple[str, ...] = plan.tradable_symbols
        self._tradable_inst_ids: tuple[InstrumentId, ...] = tuple(
            self._inst_map[s] for s in self._tradable_symbols
        )
        self._inst_id_to_tradable_idx: dict[InstrumentId, int] = {
            iid: idx for idx, iid in enumerate(self._tradable_inst_ids)
        }
        self._venues: tuple[Venue, ...] = tuple(
            dict.fromkeys(iid.venue for iid in self._tradable_inst_ids)
        )

        self._tape = _compile_tape(plan)
        self._aux_series: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray], int]] = {}
        self._live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]] = {}
        self._bar_type_to_feed: dict[BarType, tuple[int, int]] = {}
        self._feed_to_bar_type: dict[tuple[int, int], BarType] = {}
        self._subscribe_bar_types: list[BarType] = []
        self._pre_hydrated_bar_types: set[BarType] = set()
        self._last_ref_bar_ts: dict[tuple[int, int], int] = {}
        for tf_i, sub in enumerate(self._tape.sub_tapes):
            for sym_i in sub.sym_indices:
                sym = self._tape.all_symbols[sym_i]
                bt = _make_external_bar_type(self._inst_map[sym], sub.timeframe)
                self._bar_type_to_feed[bt] = (tf_i, sym_i)
                self._feed_to_bar_type[(tf_i, sym_i)] = bt
                self._subscribe_bar_types.append(bt)

        tf_ns_tuple = tuple(sub.tf_ns for sub in self._tape.sub_tapes)
        tf_sym_indices = tuple(sub.sym_indices for sub in self._tape.sub_tapes)
        self._barrier = BarrierFSM(
            tf_ns=tf_ns_tuple,
            base_tf_idx=self._tape.base_tf_idx,
            num_symbols=len(self._tape.all_symbols),
            sync_grace_ms=config.sync_grace_ms,
            is_live=bool(config.is_live) if config.is_live is not None else False,
            tf_sym_indices=tf_sym_indices,
        )

        runner_mh = (
            strategy_spec.scale_out_spec.runner_max_hold
            if strategy_spec.scale_out_spec is not None
            else None
        )
        self._lifecycles: tuple[LifecycleFSM, ...] = tuple(
            LifecycleFSM(
                symbol=sym,
                long_rule=strategy_spec.long_rule,
                short_rule=strategy_spec.short_rule,
                max_hold=strategy_spec.max_hold_spec,
                runner_max_hold=runner_mh,
                session_flatten=strategy_spec.session_flatten_spec,
            )
            for sym in self._tradable_symbols
        )
        self._order_to_tradable_idx: dict[ClientOrderId, int] = {}
        self._mode_b_next_flatten_ns: int | None = None

        cooldown_pol = (
            strategy_spec.stop_loss_spec.cooldown
            if strategy_spec.stop_loss_spec is not None
            else StopCooldown.NEXT_REBALANCE
        )
        self._rebalancer = RebalancerFSM(
            num_legs=len(self._tradable_symbols),
            cooldown_policy=cooldown_pol,
        )
        self._every_ns: int | None = (
            parse_timeframe_ns(strategy_spec.weights_spec.every)
            if (
                strategy_spec.weights_spec is not None
                and strategy_spec.weights_spec.every is not None
                and strategy_spec.weights_spec.every != plan.base_timeframe
            )
            else None
        )

        self._diagnostics: dict[str, int] = dict.fromkeys(_DIAGNOSTIC_KEYS, 0)
        self._watched_records: list[dict[str, Any]] = []
        self._equity_points: list[tuple[int, float]] = []
        self._watch_items: tuple[tuple[str, int, bool], ...] = tuple(
            (name, sid, plan.slots[sid].dtype is ExprDType.BOOL)
            for name, sid in plan.watch_slots.items()
        )
        self._bar_history: dict[str, deque[BarHistoryEntry]] = (
            {sym: deque(maxlen=self._model_history_window) for sym in self._tape.all_symbols}
            if self._model_history_window > 0
            else {}
        )
        self._loaded_from_state = False
        self._loaded_last_flushed_ts = -1

    # --- Public Introspection & Telemetry Hooks ---

    @property
    def naughty_plan(self) -> StrategyPlan:
        """Return the validated ``StrategyPlan`` compiled into this strategy."""
        return self._plan

    @property
    def barrier_fsm(self) -> BarrierFSM:
        """Expose ``BarrierFSM`` for state inspection."""
        return self._barrier

    @property
    def lifecycle_fsms(self) -> tuple[LifecycleFSM, ...]:
        """Expose per-symbol Mode A ``LifecycleFSM`` instances."""
        return self._lifecycles

    @property
    def rebalancer_fsm(self) -> RebalancerFSM:
        """Expose Mode B ``RebalancerFSM`` instance."""
        return self._rebalancer

    @property
    def portfolio_model(self) -> PortfolioModel | None:
        """Expose optional Mode B stateful ``PortfolioModel`` instance."""
        return self._portfolio_model

    def naughty_watched_records(self) -> list[dict[str, Any]]:
        """Return aligned ``.watch(...)`` records collected across base-timeframe flushes."""
        return list(self._watched_records)

    def naughty_diagnostics(self) -> dict[str, int]:
        """Return execution diagnostic counters."""
        out = dict(self._diagnostics)
        out["late_bars"] = self._barrier.late_bars
        return out

    def naughty_equity_points(self) -> list[tuple[int, float]]:
        """Return mark-to-market ``(ts_event, equity)`` series recorded on base flushes."""
        return list(self._equity_points)

    def naughty_set_subscribed_bar_types(self, bar_types: Sequence[BarType]) -> None:
        """Restrict live bar subscriptions and ``BarrierFSM`` expected feeds to ``bar_types``."""
        filtered = list(bar_types)
        self._subscribe_bar_types = filtered
        by_tf: list[set[int]] = [set() for _ in self._tape.sub_tapes]
        for bt in filtered:
            feed = self._bar_type_to_feed.get(bt)
            if feed is not None:
                by_tf[feed[0]].add(feed[1])
        self._barrier.set_tf_sym_indices(tuple(tuple(sorted(s)) for s in by_tf))

    def naughty_ingest_aux_series(
        self,
        aux_by_sym_tf: Mapping[tuple[str, str], tuple[np.ndarray, Mapping[str, np.ndarray]]],
    ) -> None:
        """Attach pre-indexed backtest auxiliary float64 streams aligned to bar ``ts_event``."""
        if not self._tape.aux_name_to_col:
            return
        tf_to_idx = {sub.timeframe: sub.tf_idx for sub in self._tape.sub_tapes}
        for (sym, tf), (ts_arr, col_map) in aux_by_sym_tf.items():
            sym_i = self._tape.sym_to_idx.get(sym)
            tf_i = tf_to_idx.get(tf)
            if sym_i is None or tf_i is None:
                continue
            mapped: dict[int, np.ndarray] = {}
            for sname, vals in col_map.items():
                col_i = self._tape.aux_name_to_col.get(sname)
                if col_i is not None:
                    mapped[col_i] = np.ascontiguousarray(vals, dtype=np.float64)
            if mapped:
                self._aux_series[(tf_i, sym_i)] = (
                    np.ascontiguousarray(ts_arr, dtype=np.int64),
                    mapped,
                    0,
                )

    def naughty_set_aux(
        self,
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        """Push causal auxiliary stream snapshot for live/paper evaluation."""
        del ts_event
        if not self._tape.aux_name_to_col:
            return
        sym_i = self._tape.sym_to_idx.get(symbol)
        if sym_i is None:
            return
        tf_i: int | None = None
        if timeframe is not None:
            for sub in self._tape.sub_tapes:
                if sub.timeframe == timeframe:
                    tf_i = sub.tf_idx
                    break
            if tf_i is None:
                return
        slot_map = self._live_aux_by_tf_sym.setdefault((tf_i, sym_i), {})
        for sname, raw_v in values.items():
            col_i = self._tape.aux_name_to_col.get(sname)
            if col_i is not None:
                slot_map[col_i] = float(raw_v)

    def _sync_timeframe_bridges(self) -> None:
        """Propagate higher-timeframe slot values into base ``_TimeframeBridgeExec`` slots."""
        tape = self._tape
        base_sub = tape.sub_tapes[tape.base_tf_idx]
        ohlcv_base = tape.ohlcv[tape.base_tf_idx]
        active_base = tape.step_active[tape.base_tf_idx]
        for ex in base_sub.executors:
            if isinstance(ex, _TimeframeBridgeExec):
                ex.step(tape.fbuf, tape.bbuf, ohlcv_base, active_base)

    def naughty_hydrate_warmup_frame(
        self,
        symbol: str,
        df: pl.DataFrame,
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically step historical OHLCV + aux warmup bars through ``CompiledTape``.

        Normalizes ``df``, resamples via ``resample_closed_bars`` for higher timeframes
        containing ``symbol``, steps every closed bar + causal aux snapshot in exact
        chronological order (higher timeframes before base on coincident timestamps),
        seeds ``prev_close`` / ``has_init_bar`` / ``_live_aux_by_tf_sym``, records
        hydrated ``BarType`` feeds in ``_pre_hydrated_bar_types``, and updates
        ``_barrier.ctx.last_flushed_ts_event`` for tradable symbols to prevent
        duplicate re-stepping on live startup.
        """
        if df.is_empty():
            return 0
        sym_idx = self._tape.sym_to_idx.get(symbol)
        if sym_idx is None:
            return 0

        from naughty.runner import normalize_ohlcv_frame, resample_closed_bars

        base_ns = parse_timeframe_ns(base_timeframe)
        base_series = normalize_ohlcv_frame(df, timeframe=base_timeframe)
        if len(base_series) == 0:
            return 0

        tape = self._tape
        tf_series_list: list[tuple[CompiledSubTape, Any, list[tuple[int, np.ndarray]]]] = []
        events: list[tuple[int, int, int, int]] = []

        for sub in tape.sub_tapes:
            if sym_idx not in sub.sym_indices:
                continue
            if sub.tf_ns <= base_ns:
                series_tf = base_series
            else:
                series_tf = resample_closed_bars(
                    base_series,
                    base_timeframe=base_timeframe,
                    target_timeframe=sub.timeframe,
                )
            if len(series_tf) == 0:
                continue
            mapped_aux: list[tuple[int, np.ndarray]] = []
            for sname, arr in series_tf.aux.items():
                col_i = tape.aux_name_to_col.get(sname)
                if col_i is not None:
                    mapped_aux.append((col_i, arr))
            list_idx = len(tf_series_list)
            tf_series_list.append((sub, series_tf, mapped_aux))
            ts_arr = series_tf.ts_event
            neg_tf_ns = -sub.tf_ns
            events.extend(
                (int(ts_arr[row_i]), neg_tf_ns, list_idx, row_i) for row_i in range(len(series_tf))
            )

        if not events:
            return 0

        events.sort()
        saved_latches = tape.dump_hold_state() if self._loaded_from_state else None
        saved_cooldowns = tape.dump_cooldown_state() if self._loaded_from_state else None
        saved_udfs = tape.dump_udf_state() if self._loaded_from_state else None
        max_ts_by_tf: dict[int, int] = {}
        latest_finite_aux: dict[int, float] = {}
        max_ts_overall = -1

        for ts_ev, _neg_tf_ns, list_idx, row_i in events:
            sub, series_tf, mapped_aux = tf_series_list[list_idx]
            tf_idx = sub.tf_idx
            ohlcv_tf = tape.ohlcv[tf_idx]
            active_tf = tape.step_active[tf_idx]

            ohlcv_tf[sym_idx, :] = math.nan
            o_v = float(series_tf.open[row_i])
            h_v = float(series_tf.high[row_i])
            l_v = float(series_tf.low[row_i])
            c_v = float(series_tf.close[row_i])
            v_v = float(series_tf.volume[row_i])
            ohlcv_tf[sym_idx, 0] = o_v
            ohlcv_tf[sym_idx, 1] = h_v
            ohlcv_tf[sym_idx, 2] = l_v
            ohlcv_tf[sym_idx, 3] = c_v
            ohlcv_tf[sym_idx, 4] = v_v

            sym_aux: dict[str, float] = {}
            for col_i, arr in mapped_aux:
                a_v = float(arr[row_i])
                ohlcv_tf[sym_idx, col_i] = a_v
                if math.isfinite(a_v):
                    if tf_idx == tape.base_tf_idx or col_i not in latest_finite_aux:
                        latest_finite_aux[col_i] = a_v
                    if tf_idx == tape.base_tf_idx:
                        sym_aux[tape.aux_names[col_i - 5]] = a_v

            if math.isfinite(c_v):
                tape.prev_close[tf_idx, sym_idx] = c_v
                tape.has_init_bar[tf_idx, sym_idx] = True
            tape.missing_streak[tf_idx, sym_idx] = 0
            tape.bar_is_ffilled[tf_idx, sym_idx] = False
            tape.stale_expired[tf_idx, sym_idx] = False

            active_tf.fill(False)
            active_tf[sym_idx] = True
            tape.ts_box[0] = ts_ev
            sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)

            if (
                self._portfolio_model is not None
                and tf_idx == tape.base_tf_idx
                and (not self._loaded_from_state or ts_ev > self._loaded_last_flushed_ts)
            ):
                snap = BarSnapshot(
                    open=o_v,
                    high=h_v,
                    low=l_v,
                    close=c_v,
                    volume=v_v,
                    is_ffilled=False,
                )
                aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                if self._model_history_window > 0:
                    self._bar_history[symbol].append(
                        BarHistoryEntry(ts_event=ts_ev, bar=snap, aux=aux_proxy)
                    )
                self._portfolio_model.on_bar(
                    ts_ev,
                    MappingProxyType({symbol: snap}),
                    MappingProxyType({symbol: aux_proxy}),
                )

            if ts_ev > max_ts_by_tf.get(tf_idx, -1):
                max_ts_by_tf[tf_idx] = ts_ev
            if ts_ev > max_ts_overall:
                max_ts_overall = ts_ev

        if saved_latches is not None:
            tape.load_hold_state(saved_latches)
        if saved_cooldowns is not None:
            tape.load_cooldown_state(saved_cooldowns)
        if saved_udfs is not None:
            tape.load_udf_state(saved_udfs)

        if latest_finite_aux:
            live_slot_map = self._live_aux_by_tf_sym.setdefault((None, sym_idx), {})
            live_slot_map.update(latest_finite_aux)

        for tf_idx, max_tf_ts in max_ts_by_tf.items():
            key = (tf_idx, sym_idx)
            if max_tf_ts > self._last_ref_bar_ts.get(key, -1):
                self._last_ref_bar_ts[key] = max_tf_ts
            bt = self._feed_to_bar_type.get(key)
            if bt is not None:
                self._pre_hydrated_bar_types.add(bt)

        if sym_idx < tape.num_tradable and max_ts_overall > self._barrier.ctx.last_flushed_ts_event:
            self._barrier.ctx.last_flushed_ts_event = max_ts_overall
            if self._barrier.ctx.phase is BarrierPhase.IDLE:
                self._barrier.ctx.phase = BarrierPhase.FLUSHED

        self._sync_timeframe_bridges()
        return len(base_series)

    def naughty_hydrate_warmup_frames(
        self,
        frames: Mapping[str, pl.DataFrame],
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically hydrate multi-symbol OHLCV + aux warmup bars in cross-sectional order.

        Merges all symbols in ``frames`` by ``(ts_event, -tf_ns)``, steps ``CompiledTape``
        once per coincident ``(ts_event, tf_idx)`` batch using the same ``ffill_limit``
        semantics as live/backtest, and invokes ``PortfolioModel.on_bar(...)`` once per
        base-timeframe timestamp (skipping ``ts_event <= saved_last_flushed_ts`` when
        restored via ``on_load`` to avoid double-feeding state).
        """
        if not frames:
            return 0

        from naughty.runner import normalize_ohlcv_frame, resample_closed_bars

        tape = self._tape
        base_ns = parse_timeframe_ns(base_timeframe)
        tf_series_list: list[tuple[CompiledSubTape, int, Any, list[tuple[int, np.ndarray]]]] = []
        events: list[tuple[int, int, int, int, int, int]] = []
        total_base_bars = 0

        for symbol, df in frames.items():
            if df.is_empty():
                continue
            sym_idx = tape.sym_to_idx.get(symbol)
            if sym_idx is None:
                continue
            base_series = normalize_ohlcv_frame(df, timeframe=base_timeframe)
            if len(base_series) == 0:
                continue
            total_base_bars += len(base_series)

            for sub in tape.sub_tapes:
                if sym_idx not in sub.sym_indices:
                    continue
                if sub.tf_ns <= base_ns:
                    series_tf = base_series
                else:
                    series_tf = resample_closed_bars(
                        base_series,
                        base_timeframe=base_timeframe,
                        target_timeframe=sub.timeframe,
                    )
                if len(series_tf) == 0:
                    continue
                mapped_aux: list[tuple[int, np.ndarray]] = []
                for sname, arr in series_tf.aux.items():
                    col_i = tape.aux_name_to_col.get(sname)
                    if col_i is not None:
                        mapped_aux.append((col_i, arr))
                list_idx = len(tf_series_list)
                tf_series_list.append((sub, sym_idx, series_tf, mapped_aux))
                ts_arr = series_tf.ts_event
                neg_tf_ns = -sub.tf_ns
                tf_idx = sub.tf_idx
                events.extend(
                    (int(ts_arr[row_i]), neg_tf_ns, tf_idx, sym_idx, list_idx, row_i)
                    for row_i in range(len(series_tf))
                )

        if not events:
            return 0

        events.sort()
        saved_latches = tape.dump_hold_state() if self._loaded_from_state else None
        saved_cooldowns = tape.dump_cooldown_state() if self._loaded_from_state else None
        saved_udfs = tape.dump_udf_state() if self._loaded_from_state else None
        max_ts_by_tf_sym: dict[tuple[int, int], int] = {}
        latest_finite_aux_by_sym: dict[int, dict[int, float]] = {}
        max_tradable_ts = -1

        n_events = len(events)
        pos = 0
        while pos < n_events:
            ts_ev, _neg_tf_ns, tf_idx, _sym_i, _l_idx, _r_i = events[pos]
            present_by_sym: dict[int, tuple[int, int]] = {}
            while pos < n_events and events[pos][0] == ts_ev and events[pos][2] == tf_idx:
                _, _, _, e_sym, e_list_idx, e_row_i = events[pos]
                present_by_sym[e_sym] = (e_list_idx, e_row_i)
                pos += 1

            sub = tape.sub_tapes[tf_idx]
            ohlcv_tf = tape.ohlcv[tf_idx]
            active_tf = tape.step_active[tf_idx]
            prev_c_tf = tape.prev_close[tf_idx]
            init_tf = tape.has_init_bar[tf_idx]
            streak_tf = tape.missing_streak[tf_idx]
            ffilled_tf = tape.bar_is_ffilled[tf_idx]
            stale_tf = tape.stale_expired[tf_idx]

            ohlcv_tf.fill(math.nan)
            active_tf.fill(False)
            ffilled_tf.fill(False)
            stale_tf.fill(False)
            tape.ts_box[0] = ts_ev

            for sym_i in sub.sym_indices:
                item = present_by_sym.get(sym_i)
                freshness, new_streak = self._classify_bar_freshness(
                    has_bar=item is not None,
                    has_init=bool(init_tf[sym_i]),
                    prev_streak=int(streak_tf[sym_i]),
                )
                streak_tf[sym_i] = new_streak
                match freshness:
                    case BarFreshness.FRESH:
                        assert item is not None
                        l_idx, row_i = item
                        _, _, series_tf, mapped_aux = tf_series_list[l_idx]
                        o_v = float(series_tf.open[row_i])
                        h_v = float(series_tf.high[row_i])
                        l_v = float(series_tf.low[row_i])
                        c_v = float(series_tf.close[row_i])
                        v_v = float(series_tf.volume[row_i])
                        ohlcv_tf[sym_i, 0] = o_v
                        ohlcv_tf[sym_i, 1] = h_v
                        ohlcv_tf[sym_i, 2] = l_v
                        ohlcv_tf[sym_i, 3] = c_v
                        ohlcv_tf[sym_i, 4] = v_v
                        sym_aux_latest = latest_finite_aux_by_sym.setdefault(sym_i, {})
                        for col_i, arr in mapped_aux:
                            a_v = float(arr[row_i])
                            ohlcv_tf[sym_i, col_i] = a_v
                            if math.isfinite(a_v) and (
                                tf_idx == tape.base_tf_idx or col_i not in sym_aux_latest
                            ):
                                sym_aux_latest[col_i] = a_v
                        if math.isfinite(c_v):
                            prev_c_tf[sym_i] = c_v
                            init_tf[sym_i] = True
                        active_tf[sym_i] = True
                        key = (tf_idx, sym_i)
                        if ts_ev > max_ts_by_tf_sym.get(key, -1):
                            max_ts_by_tf_sym[key] = ts_ev
                        if sym_i < tape.num_tradable and ts_ev > max_tradable_ts:
                            max_tradable_ts = ts_ev
                    case BarFreshness.FFILLED:
                        c_prev = float(prev_c_tf[sym_i])
                        ohlcv_tf[sym_i, 0] = c_prev
                        ohlcv_tf[sym_i, 1] = c_prev
                        ohlcv_tf[sym_i, 2] = c_prev
                        ohlcv_tf[sym_i, 3] = c_prev
                        ohlcv_tf[sym_i, 4] = 0.0
                        active_tf[sym_i] = True
                        ffilled_tf[sym_i] = True
                    case BarFreshness.STALE_EXPIRED:
                        stale_tf[sym_i] = True
                    case BarFreshness.UNINITIALIZED | BarFreshness.SKIPPED:
                        pass

            sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
            if (
                self._portfolio_model is not None
                and tf_idx == tape.base_tf_idx
                and (not self._loaded_from_state or ts_ev > self._loaded_last_flushed_ts)
            ):
                self._notify_portfolio_model_bar(ts_ev)

        if saved_latches is not None:
            tape.load_hold_state(saved_latches)
        if saved_cooldowns is not None:
            tape.load_cooldown_state(saved_cooldowns)
        if saved_udfs is not None:
            tape.load_udf_state(saved_udfs)

        for sym_i, aux_vals in latest_finite_aux_by_sym.items():
            if aux_vals:
                live_slot_map = self._live_aux_by_tf_sym.setdefault((None, sym_i), {})
                live_slot_map.update(aux_vals)

        for key, max_tf_ts in max_ts_by_tf_sym.items():
            if max_tf_ts > self._last_ref_bar_ts.get(key, -1):
                self._last_ref_bar_ts[key] = max_tf_ts
            bt = self._feed_to_bar_type.get(key)
            if bt is not None:
                self._pre_hydrated_bar_types.add(bt)

        if max_tradable_ts > self._barrier.ctx.last_flushed_ts_event:
            self._barrier.ctx.last_flushed_ts_event = max_tradable_ts
            if self._barrier.ctx.phase is BarrierPhase.IDLE:
                self._barrier.ctx.phase = BarrierPhase.FLUSHED

        self._sync_timeframe_bridges()
        return total_base_bars

    def naughty_update_reference_bar(
        self,
        symbol: str,
        *,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> bool:
        """Causally step one closed reference symbol OHLCV bar into matching sub-tape(s).

        Idempotent on duplicate/older ``ts_event`` (``ts_event <= _last_ref_bar_ts``) so
        periodic polling never double-steps reference indicators like ``ema(close["NQ=F"], 10)``.
        Updates ``prev_close`` and ``has_init_bar`` so ``missing_bar="ffill"`` carries the
        reference values onto every subsequent traded-symbol flush.
        """
        tape = self._tape
        sym_idx = tape.sym_to_idx.get(symbol)
        if sym_idx is None:
            return False

        o_v = float(open)
        h_v = float(high)
        l_v = float(low)
        c_v = float(close)
        vol_v = float(volume)
        if not (
            math.isfinite(o_v)
            and math.isfinite(h_v)
            and math.isfinite(l_v)
            and math.isfinite(c_v)
            and math.isfinite(vol_v)
        ):
            return False

        matching_subs: list[CompiledSubTape] = []
        if timeframe is not None:
            exact = [
                sub
                for sub in tape.sub_tapes
                if sub.timeframe == timeframe and sym_idx in sub.sym_indices
            ]
            if exact:
                matching_subs = exact
            else:
                req_ns = parse_timeframe_ns(timeframe)
                matching_subs = [
                    sub
                    for sub in tape.sub_tapes
                    if sym_idx in sub.sym_indices and sub.tf_ns <= req_ns
                ]
        else:
            matching_subs = [sub for sub in tape.sub_tapes if sym_idx in sub.sym_indices]

        if not matching_subs:
            return False

        matching_subs.sort(key=lambda s: -s.tf_ns)
        updated = False
        ts_int = int(ts_event) if ts_event is not None else int(tape.ts_box[0])

        for sub in matching_subs:
            tf_idx = sub.tf_idx
            key = (tf_idx, sym_idx)
            if ts_event is not None:
                last_ts = self._last_ref_bar_ts.get(key)
                if last_ts is not None and ts_int <= last_ts:
                    continue

            ohlcv_tf = tape.ohlcv[tf_idx]
            active_tf = tape.step_active[tf_idx]
            ohlcv_tf[sym_idx, 0] = o_v
            ohlcv_tf[sym_idx, 1] = h_v
            ohlcv_tf[sym_idx, 2] = l_v
            ohlcv_tf[sym_idx, 3] = c_v
            ohlcv_tf[sym_idx, 4] = vol_v
            tape.prev_close[tf_idx, sym_idx] = c_v
            tape.has_init_bar[tf_idx, sym_idx] = True

            active_tf.fill(False)
            active_tf[sym_idx] = True
            if ts_event is not None:
                tape.ts_box[0] = ts_int
                self._last_ref_bar_ts[key] = ts_int
            self._populate_aux_for_step(tf_idx, sym_idx, ts_int, ohlcv_tf)
            sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
            updated = True

        if updated:
            self._sync_timeframe_bridges()
        return updated

    def on_data(self, data: Any) -> None:
        """Consume causal ``AuxStreamUpdate`` messages published over Nautilus MessageBus."""
        if isinstance(data, AuxStreamUpdate):
            self.naughty_set_aux(
                data.symbol,
                data.values,
                timeframe=data.timeframe,
                ts_event=data.ts_event,
            )

    # --- Nautilus Lifecycle Hooks ---

    def _detect_live_clock(self) -> bool:
        if self._cfg.is_live is not None:
            return self._cfg.is_live
        clock_cls_name = type(self.clock).__name__
        if clock_cls_name == "LiveClock":
            return True
        if clock_cls_name == "TestClock":
            return False
        try:
            self.clock.set_time(int(self.clock.timestamp_ns()))
        except ValueError:
            return True
        return False

    def on_start(self) -> None:
        is_live = self._detect_live_clock()
        self._barrier.set_live_mode(is_live)
        self._reconcile_open_state()
        for bt in self._subscribe_bar_types:
            if is_live and bt not in self._pre_hydrated_bar_types:
                self.request_bars(bt)
            self.subscribe_bars(bt)

    def _ingest_historical_warmup_bars(self, bars: Sequence[Bar]) -> None:
        if not bars:
            return
        saved_latches = self._tape.dump_hold_state() if self._loaded_from_state else None
        saved_cooldowns = self._tape.dump_cooldown_state() if self._loaded_from_state else None
        saved_udfs = self._tape.dump_udf_state() if self._loaded_from_state else None
        tape = self._tape
        sorted_bars = sorted(bars, key=lambda b: int(b.ts_event))
        pending_model_ts: int | None = None
        pending_model_bars: dict[str, BarSnapshot] = {}
        pending_model_aux: dict[str, Mapping[str, float]] = {}

        def _flush_pending_model() -> None:
            nonlocal pending_model_ts
            if self._portfolio_model is not None and pending_model_ts is not None:
                if not self._loaded_from_state or pending_model_ts > self._loaded_last_flushed_ts:
                    if self._model_history_window > 0:
                        for m_sym, m_snap in pending_model_bars.items():
                            self._bar_history[m_sym].append(
                                BarHistoryEntry(
                                    ts_event=pending_model_ts,
                                    bar=m_snap,
                                    aux=pending_model_aux[m_sym],
                                )
                            )
                    self._portfolio_model.on_bar(
                        pending_model_ts,
                        MappingProxyType(dict(pending_model_bars)),
                        MappingProxyType(dict(pending_model_aux)),
                    )
                pending_model_bars.clear()
                pending_model_aux.clear()
                pending_model_ts = None

        for bar in sorted_bars:
            if bar.bar_type in self._pre_hydrated_bar_types:
                continue
            feed = self._bar_type_to_feed.get(bar.bar_type)
            if feed is None:
                continue
            tf_idx, sym_idx = feed
            bar_ts = int(bar.ts_event)
            last_ts = self._last_ref_bar_ts.get((tf_idx, sym_idx))
            if last_ts is not None and bar_ts <= last_ts:
                continue
            if pending_model_ts is not None and bar_ts != pending_model_ts:
                _flush_pending_model()
            ohlcv_tf = tape.ohlcv[tf_idx]
            active_tf = tape.step_active[tf_idx]
            o_v = float(bar.open.as_double())
            h_v = float(bar.high.as_double())
            l_v = float(bar.low.as_double())
            c_v = float(bar.close.as_double())
            v_v = float(bar.volume.as_double())
            ohlcv_tf[sym_idx, 0] = o_v
            ohlcv_tf[sym_idx, 1] = h_v
            ohlcv_tf[sym_idx, 2] = l_v
            ohlcv_tf[sym_idx, 3] = c_v
            ohlcv_tf[sym_idx, 4] = v_v
            if math.isfinite(c_v):
                tape.prev_close[tf_idx, sym_idx] = c_v
                tape.has_init_bar[tf_idx, sym_idx] = True
            tape.missing_streak[tf_idx, sym_idx] = 0
            tape.bar_is_ffilled[tf_idx, sym_idx] = False
            tape.stale_expired[tf_idx, sym_idx] = False
            active_tf.fill(False)
            active_tf[sym_idx] = True
            tape.ts_box[0] = bar_ts
            self._populate_aux_for_step(tf_idx, sym_idx, bar_ts, ohlcv_tf)
            tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
            self._last_ref_bar_ts[(tf_idx, sym_idx)] = bar_ts
            if self._portfolio_model is not None and tf_idx == tape.base_tf_idx:
                pending_model_ts = bar_ts
                sym = tape.all_symbols[sym_idx]
                pending_model_bars[sym] = BarSnapshot(
                    open=o_v,
                    high=h_v,
                    low=l_v,
                    close=c_v,
                    volume=v_v,
                    is_ffilled=False,
                )
                sym_aux = self._extract_sym_aux(ohlcv_tf, sym_idx)
                pending_model_aux[sym] = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
        _flush_pending_model()
        if saved_latches is not None:
            tape.load_hold_state(saved_latches)
        if saved_cooldowns is not None:
            tape.load_cooldown_state(saved_cooldowns)
        if saved_udfs is not None:
            tape.load_udf_state(saved_udfs)

    def on_historical_bars(self, bars: Sequence[Bar]) -> None:
        self._ingest_historical_warmup_bars(bars)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar):
            self._ingest_historical_warmup_bars((data,))

    def on_stop(self) -> None:
        pending = self._barrier.flush_pending(self.clock)
        if pending is not None:
            self._process_flush_batch(pending, allow_orders=False)
        if self._rebalancer.ctx.timeout_alert_name is not None:
            tname = self._rebalancer.ctx.timeout_alert_name
            if tname in self.clock.timer_names():
                self.clock.cancel_timer(tname)
            self._rebalancer.ctx.timeout_alert_name = None

    def on_reset(self) -> None:
        self._tape.reset()
        self._barrier.reset()
        for lfsm in self._lifecycles:
            lfsm.ctx = LifecycleContext()
        self._order_to_tradable_idx.clear()
        self._rebalancer.reset()
        for k in _DIAGNOSTIC_KEYS:
            self._diagnostics[k] = 0
        self._watched_records.clear()
        self._equity_points.clear()
        self._live_aux_by_tf_sym.clear()
        self._pre_hydrated_bar_types.clear()
        self._last_ref_bar_ts.clear()
        for key, (ts_arr, col_map, _) in list(self._aux_series.items()):
            self._aux_series[key] = (ts_arr, col_map, 0)
        for hist in self._bar_history.values():
            hist.clear()
        if self._portfolio_model is not None:
            self._portfolio_model.reset()
        self._mode_b_next_flatten_ns = None
        self._loaded_from_state = False
        self._loaded_last_flushed_ts = -1

    def on_save(self) -> dict[str, bytes]:
        payload: dict[str, Any] = {
            "version": 1,
            "strategy_name": self._plan.strategy_name,
            "last_flushed_ts_event": self._barrier.ctx.last_flushed_ts_event,
            "prev_close": [
                [_encode_opt_float(float(v)) for v in row] for row in self._tape.prev_close.tolist()
            ],
            "has_init_bar": self._tape.has_init_bar.tolist(),
            "missing_streak": self._tape.missing_streak.tolist(),
            "stale_expired": self._tape.stale_expired.tolist(),
            "hold_latches": self._tape.dump_hold_state(),
            "cooldown_states": self._tape.dump_cooldown_state(),
            "udf_states": self._tape.dump_udf_state(),
            "lifecycles": {
                sym: lfsm.ctx.to_dict()
                for sym, lfsm in zip(self._tradable_symbols, self._lifecycles, strict=True)
            },
            "rebalancer": {
                "phase": self._rebalancer.ctx.phase.value,
                "legs": [leg.to_dict() for leg in self._rebalancer.ctx.legs],
            },
            "diagnostics": self.naughty_diagnostics(),
        }
        if self._portfolio_model is not None:
            payload["portfolio_model"] = self._portfolio_model.save_state()
        return {_STATE_BLOB_KEY: json.dumps(payload, allow_nan=False).encode("utf-8")}

    def on_load(self, state: dict[str, bytes]) -> None:
        raw_bytes = state.get(_STATE_BLOB_KEY)
        if raw_bytes is None:
            return
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            return

        last_ts = int(payload.get("last_flushed_ts_event", -1))
        self._barrier.ctx.last_flushed_ts_event = last_ts
        self._loaded_last_flushed_ts = last_ts
        if last_ts >= 0:
            self._barrier.ctx.phase = BarrierPhase.FLUSHED

        prev_c = payload.get("prev_close")
        if isinstance(prev_c, list) and len(prev_c) == self._tape.prev_close.shape[0]:
            for r_i, row in enumerate(prev_c):
                if isinstance(row, list) and len(row) == self._tape.prev_close.shape[1]:
                    for c_i, v in enumerate(row):
                        self._tape.prev_close[r_i, c_i] = _decode_opt_float(v)

        init_b = payload.get("has_init_bar")
        if isinstance(init_b, list) and len(init_b) == self._tape.has_init_bar.shape[0]:
            for r_i, row in enumerate(init_b):
                if isinstance(row, list) and len(row) == self._tape.has_init_bar.shape[1]:
                    for c_i, v in enumerate(row):
                        self._tape.has_init_bar[r_i, c_i] = bool(v)

        streak_raw = payload.get("missing_streak")
        if isinstance(streak_raw, list) and len(streak_raw) == self._tape.missing_streak.shape[0]:
            for r_i, row in enumerate(streak_raw):
                if isinstance(row, list) and len(row) == self._tape.missing_streak.shape[1]:
                    for c_i, v in enumerate(row):
                        self._tape.missing_streak[r_i, c_i] = int(v)

        stale_raw = payload.get("stale_expired")
        if isinstance(stale_raw, list) and len(stale_raw) == self._tape.stale_expired.shape[0]:
            for r_i, row in enumerate(stale_raw):
                if isinstance(row, list) and len(row) == self._tape.stale_expired.shape[1]:
                    for c_i, v in enumerate(row):
                        self._tape.stale_expired[r_i, c_i] = bool(v)

        hold_raw = payload.get("hold_latches")
        if isinstance(hold_raw, dict):
            self._tape.load_hold_state(hold_raw)

        cd_raw = payload.get("cooldown_states")
        if isinstance(cd_raw, dict):
            self._tape.load_cooldown_state(cd_raw)

        udf_raw = payload.get("udf_states")
        if isinstance(udf_raw, dict):
            self._tape.load_udf_state(udf_raw)

        self._sync_timeframe_bridges()

        lc_map = payload.get("lifecycles")
        self._order_to_tradable_idx.clear()
        if isinstance(lc_map, dict):
            for idx, (sym, lfsm) in enumerate(
                zip(self._tradable_symbols, self._lifecycles, strict=True)
            ):
                sym_raw = lc_map.get(sym)
                if isinstance(sym_raw, dict):
                    lfsm.ctx = LifecycleContext.from_dict(sym_raw)
                    for cid in (
                        lfsm.ctx.entry_order_id,
                        lfsm.ctx.sl_order_id,
                        lfsm.ctx.tp_order_id,
                        lfsm.ctx.trail_order_id,
                        lfsm.ctx.exit_order_id,
                    ):
                        if cid is not None:
                            self._order_to_tradable_idx[cid] = idx

        reb_raw = payload.get("rebalancer")
        if isinstance(reb_raw, dict):
            phase_str = reb_raw.get("phase")
            if isinstance(phase_str, str):
                self._rebalancer.ctx.phase = RebalancePhase(phase_str)
            legs_raw = reb_raw.get("legs")
            if isinstance(legs_raw, list) and len(legs_raw) == len(self._rebalancer.ctx.legs):
                for idx, item in enumerate(legs_raw):
                    if isinstance(item, dict):
                        self._rebalancer.ctx.legs[idx] = LegStopContext.from_dict(item)

        diag_raw = payload.get("diagnostics")
        if isinstance(diag_raw, dict):
            for k in _DIAGNOSTIC_KEYS:
                if k in diag_raw:
                    self._diagnostics[k] = int(diag_raw[k])
            self._barrier.late_bars = self._diagnostics["late_bars"]

        if self._portfolio_model is not None:
            pm_raw = payload.get("portfolio_model")
            if isinstance(pm_raw, Mapping):
                self._portfolio_model.load_state(pm_raw)

        self._loaded_from_state = True

    def _reconcile_open_state(self) -> None:
        """Reconcile FSM state with ``cache.positions_open()`` and ``cache.orders_open()``."""
        if self._plan.mode is not StrategyMode.MODE_A:
            return
        for idx, iid in enumerate(self._tradable_inst_ids):
            lfsm = self._lifecycles[idx]
            net_dec = self.portfolio.net_position(iid)
            net_qty = float(net_dec)
            open_orders = self.cache.orders_open(instrument_id=iid, strategy_id=self.strategy_id)

            if abs(net_qty) > 1e-12:
                side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
                open_pos = self.cache.positions_open(
                    instrument_id=iid, strategy_id=self.strategy_id
                )
                avg_px = float(open_pos[0].avg_px_open) if open_pos else lfsm.ctx.avg_entry_px
                lfsm.ctx.side = side
                lfsm.ctx.filled_qty = abs(net_qty)
                lfsm.ctx.avg_entry_px = avg_px
                if lfsm.ctx.state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                    lfsm.ctx.opened_ts_event = self.clock.timestamp_ns()
                    lfsm.ctx.state = LifecycleState.OPEN_PROTECTED
                for o in open_orders:
                    cid = o.client_order_id
                    self._order_to_tradable_idx[cid] = idx
                    if o.order_type is OrderType.STOP_MARKET and bool(o.is_reduce_only):
                        lfsm.ctx.sl_order_id = cid
                    elif o.order_type is OrderType.LIMIT and bool(o.is_reduce_only):
                        lfsm.ctx.tp_order_id = cid
                    elif o.order_type is OrderType.TRAILING_STOP_MARKET:
                        lfsm.ctx.trail_order_id = cid
            elif (
                not self._loaded_from_state
                and not open_orders
                and lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT)
            ):
                lfsm.ctx.clear_position_fields()
                lfsm.ctx.state = LifecycleState.FLAT_READY

    # --- Bar Ingestion & Synchronized Barrier Flush ---

    def on_bar(self, bar: Bar) -> None:
        feed = self._bar_type_to_feed.get(bar.bar_type)
        if feed is None:
            return
        tf_idx, sym_idx = feed
        ohlcv = (
            float(bar.open.as_double()),
            float(bar.high.as_double()),
            float(bar.low.as_double()),
            float(bar.close.as_double()),
            float(bar.volume.as_double()),
        )
        batches = self._barrier.on_bar(
            tf_idx=tf_idx,
            sym_idx=sym_idx,
            ts_event=int(bar.ts_event),
            ohlcv=ohlcv,
            now_ns=int(self.clock.timestamp_ns()),
            clock=self.clock,
            alert_cb=self._on_flush_alert,
        )
        for batch in batches:
            self._process_flush_batch(batch, allow_orders=True)

    def _on_flush_alert(self, event: TimeEvent) -> None:
        batch = self._barrier.on_alert(str(event.name), self.clock)
        if batch is not None:
            self._process_flush_batch(batch, allow_orders=True)

    def _on_rebalance_timeout_alert(self, event: TimeEvent) -> None:
        ctx = self._rebalancer.ctx
        if ctx.timeout_alert_name != str(event.name):
            return
        ctx.timeout_alert_name = None
        if ctx.phase is RebalancePhase.PHASE1_REDUCING:
            for cid in list(ctx.pending_p1_ids):
                self._safe_cancel_order(cid)
            ctx.pending_p1_ids.clear()
            self._execute_phase2_increases()

    def _populate_aux_for_step(
        self,
        tf_idx: int,
        sym_i: int,
        ts_event: int,
        ohlcv_tf: np.ndarray,
    ) -> None:
        if not self._tape.aux_name_to_col:
            return
        entry = self._aux_series.get((tf_idx, sym_i))
        if entry is not None:
            ts_arr, col_map, cursor = entry
            n_ts = int(ts_arr.shape[0])
            while cursor < n_ts and int(ts_arr[cursor]) < ts_event:
                cursor += 1
            if cursor < n_ts and int(ts_arr[cursor]) == ts_event:
                for col_i, arr in col_map.items():
                    ohlcv_tf[sym_i, col_i] = float(arr[cursor])
                cursor += 1
            self._aux_series[(tf_idx, sym_i)] = (ts_arr, col_map, cursor)
            return
        default_vals = self._live_aux_by_tf_sym.get((None, sym_i))
        if default_vals is not None:
            for col_i, val in default_vals.items():
                ohlcv_tf[sym_i, col_i] = val
        tf_vals = self._live_aux_by_tf_sym.get((tf_idx, sym_i))
        if tf_vals is not None:
            for col_i, val in tf_vals.items():
                ohlcv_tf[sym_i, col_i] = val

    def _classify_bar_freshness(
        self,
        *,
        has_bar: bool,
        has_init: bool,
        prev_streak: int,
    ) -> tuple[BarFreshness, int]:
        """Pure algebraic transition for per-(tf, sym) bar freshness and missing streak."""
        if has_bar:
            return BarFreshness.FRESH, 0
        if not has_init:
            return BarFreshness.UNINITIALIZED, 0
        next_streak = prev_streak + 1
        if self._missing_bar == "skip":
            return BarFreshness.SKIPPED, next_streak
        if self._ffill_limit is not None and next_streak > self._ffill_limit:
            return BarFreshness.STALE_EXPIRED, next_streak
        return BarFreshness.FFILLED, next_streak

    def _extract_sym_aux(self, ohlcv_tf: np.ndarray, sym_i: int) -> dict[str, float]:
        if not self._tape.aux_name_to_col:
            return {}
        out: dict[str, float] = {}
        for sname, col_i in self._tape.aux_name_to_col.items():
            val = float(ohlcv_tf[sym_i, col_i])
            if math.isfinite(val):
                out[sname] = val
        return out

    def _notify_portfolio_model_bar(self, ts_event: int) -> None:
        model = self._portfolio_model
        if model is None:
            return
        tape = self._tape
        base_idx = tape.base_tf_idx
        ohlcv_base = tape.ohlcv[base_idx]
        active_base = tape.step_active[base_idx]
        ffilled_base = tape.bar_is_ffilled[base_idx]

        bars_snap: dict[str, BarSnapshot] = {}
        aux_snap: dict[str, Mapping[str, float]] = {}
        for sym_i in tape.sub_tapes[base_idx].sym_indices:
            if not bool(active_base[sym_i]):
                continue
            sym = tape.all_symbols[sym_i]
            snap = BarSnapshot(
                open=float(ohlcv_base[sym_i, 0]),
                high=float(ohlcv_base[sym_i, 1]),
                low=float(ohlcv_base[sym_i, 2]),
                close=float(ohlcv_base[sym_i, 3]),
                volume=float(ohlcv_base[sym_i, 4]),
                is_ffilled=bool(ffilled_base[sym_i]),
            )
            sym_aux = self._extract_sym_aux(ohlcv_base, sym_i)
            aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
            bars_snap[sym] = snap
            aux_snap[sym] = aux_proxy
            if self._model_history_window > 0:
                self._bar_history[sym].append(
                    BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy)
                )
        model.on_bar(ts_event, MappingProxyType(bars_snap), MappingProxyType(aux_snap))

    def _step_timeframe_sub_tape(self, tf_idx: int, batch: FlushBatch) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[tf_idx]
        active_tf = tape.step_active[tf_idx]
        prev_c_tf = tape.prev_close[tf_idx]
        init_tf = tape.has_init_bar[tf_idx]
        streak_tf = tape.missing_streak[tf_idx]
        ffilled_tf = tape.bar_is_ffilled[tf_idx]
        stale_tf = tape.stale_expired[tf_idx]
        ohlcv_tf.fill(math.nan)
        active_tf.fill(False)
        ffilled_tf.fill(False)
        stale_tf.fill(False)
        tape.ts_box[0] = batch.ts_event

        for sym_i in tape.sub_tapes[tf_idx].sym_indices:
            bar_vals = batch.bars.get((tf_idx, sym_i))
            freshness, new_streak = self._classify_bar_freshness(
                has_bar=bar_vals is not None,
                has_init=bool(init_tf[sym_i]),
                prev_streak=int(streak_tf[sym_i]),
            )
            streak_tf[sym_i] = new_streak
            match freshness:
                case BarFreshness.FRESH:
                    assert bar_vals is not None
                    o_v, h_v, l_v, c_v, vol_v = bar_vals
                    ohlcv_tf[sym_i, 0] = o_v
                    ohlcv_tf[sym_i, 1] = h_v
                    ohlcv_tf[sym_i, 2] = l_v
                    ohlcv_tf[sym_i, 3] = c_v
                    ohlcv_tf[sym_i, 4] = vol_v
                    if math.isfinite(c_v):
                        prev_c_tf[sym_i] = c_v
                        init_tf[sym_i] = True
                    active_tf[sym_i] = True
                    self._populate_aux_for_step(tf_idx, sym_i, batch.ts_event, ohlcv_tf)
                case BarFreshness.FFILLED:
                    c_prev = float(prev_c_tf[sym_i])
                    ohlcv_tf[sym_i, 0] = c_prev
                    ohlcv_tf[sym_i, 1] = c_prev
                    ohlcv_tf[sym_i, 2] = c_prev
                    ohlcv_tf[sym_i, 3] = c_prev
                    ohlcv_tf[sym_i, 4] = 0.0
                    active_tf[sym_i] = True
                    ffilled_tf[sym_i] = True
                    self._populate_aux_for_step(tf_idx, sym_i, batch.ts_event, ohlcv_tf)
                case BarFreshness.STALE_EXPIRED:
                    stale_tf[sym_i] = True
                case BarFreshness.UNINITIALIZED | BarFreshness.SKIPPED:
                    pass

        tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)

    def _is_tf_coincident(self, tf_idx: int, batch: FlushBatch) -> bool:
        if any(k[0] == tf_idx for k in batch.bars):
            return True
        tf_ns = self._tape.sub_tapes[tf_idx].tf_ns
        return _is_timeframe_boundary(batch.ts_event, tf_ns) and bool(
            np.any(self._tape.has_init_bar[tf_idx])
        )

    def _process_flush_batch(self, batch: FlushBatch, *, allow_orders: bool) -> None:
        # 1. Step higher timeframes BEFORE base_timeframe when coincident!
        for htf_idx in self._tape.htf_indices_desc:
            if self._is_tf_coincident(htf_idx, batch):
                self._step_timeframe_sub_tape(htf_idx, batch)

        # 2. Step base_timeframe if coincident
        base_idx = self._tape.base_tf_idx
        if not self._is_tf_coincident(base_idx, batch):
            return
        self._step_timeframe_sub_tape(base_idx, batch)

        # 2b. Notify stateful Mode B PortfolioModel on every flushed base bar
        if self._portfolio_model is not None:
            self._notify_portfolio_model_bar(batch.ts_event)

        # 3. Record .watch(...) telemetry
        self._record_watched(batch.ts_event)

        # 4. Evaluate Mode A or Mode B OMS FSMs
        if allow_orders:
            match self._plan.mode:
                case StrategyMode.MODE_A:
                    self._evaluate_mode_a(batch.ts_event)
                case StrategyMode.MODE_B:
                    self._evaluate_mode_b(batch.ts_event)

        # 5. Record mark-to-market portfolio equity point
        self._equity_points.append((batch.ts_event, self._compute_portfolio_equity()))

    def _record_watched(self, ts_event: int) -> None:
        if not self._watch_items:
            return
        fbuf = self._tape.fbuf
        bbuf = self._tape.bbuf
        for sym_i, sym in enumerate(self._tradable_symbols):
            rec: dict[str, Any] = {"ts_event": ts_event, "symbol": sym}
            for w_name, sid, is_bool in self._watch_items:
                rec[w_name] = bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
            self._watched_records.append(rec)
            if self._barrier.is_live and self.is_running():
                self.publish_message(f"naughty.watch.{self._plan.strategy_name}", rec)

    # --- Portfolio Valuation & Order Helpers ---

    def _latest_mark_price(self, sym_idx: int) -> float:
        base_idx = self._tape.base_tf_idx
        px = float(self._tape.ohlcv[base_idx, sym_idx, 3])
        if math.isfinite(px) and px > 0.0:
            return px
        prev = float(self._tape.prev_close[base_idx, sym_idx])
        if math.isfinite(prev) and prev > 0.0:
            return prev
        iid = self._tradable_inst_ids[sym_idx]
        cached = self.cache.price(iid, PriceType.LAST)
        return float(cached.as_double()) if cached is not None else math.nan

    def _quote_currency_for_venue(self, venue: Venue, account: Any) -> Currency:
        if account.base_currency is not None:
            return account.base_currency
        for iid in self._inst_map.values():
            if iid.venue == venue:
                inst = self.cache.instrument(iid)
                if inst is not None:
                    q_ccy = getattr(inst, "quote_currency", None) or getattr(inst, "currency", None)
                    if q_ccy is not None:
                        return q_ccy
        currencies = account.currencies()
        return currencies[0] if currencies else Currency.from_str("USDT")

    def _compute_portfolio_equity(self) -> float:
        total_eq = 0.0
        for venue in self._venues:
            account = self.portfolio.account(venue)
            if account is None:
                continue
            quote_ccy = self._quote_currency_for_venue(venue, account)
            bal = account.balance_total(quote_ccy)
            cash = float(bal.as_double()) if bal is not None else 0.0
            if bool(account.is_cash_account()):
                holdings_val = 0.0
                for idx, iid in enumerate(self._tradable_inst_ids):
                    if iid.venue != venue:
                        continue
                    sqty = float(self.portfolio.net_position(iid))
                    if abs(sqty) <= 1e-12:
                        continue
                    inst = self.cache.instrument(iid)
                    px = self._latest_mark_price(idx)
                    if inst is not None and math.isfinite(px) and px > 0.0:
                        holdings_val += sqty * _unit_notional(inst, px)
                total_eq += cash + holdings_val
            else:
                unreal_map = self.portfolio.unrealized_pnls(venue)
                unreal_money = unreal_map.get(quote_ccy) if unreal_map else None
                unreal = float(unreal_money.as_double()) if unreal_money is not None else 0.0
                total_eq += cash + unreal
        return total_eq

    def _current_gross_notional(self) -> float:
        gross = 0.0
        for idx, iid in enumerate(self._tradable_inst_ids):
            net_qty = abs(float(self.portfolio.net_position(iid)))
            if net_qty <= 1e-12:
                continue
            inst = self.cache.instrument(iid)
            px = self._latest_mark_price(idx)
            if inst is not None and math.isfinite(px) and px > 0.0:
                gross += net_qty * _unit_notional(inst, px)
        return gross

    def _safe_cancel_order(self, cid: ClientOrderId | None) -> None:
        if cid is None:
            return
        if self.cache.is_order_open(cid) and not self.cache.is_order_pending_cancel_local(cid):
            self.cancel_order(cid)

    # --- Mode A Execution & OMS Event Routing ---

    def _read_bool_signal(self, slot_id: int | None, sym_idx: int) -> bool:
        if slot_id is None:
            return False
        return bool(self._tape.bbuf[slot_id, sym_idx])

    def _read_float_signal(self, slot_id: int | None, sym_idx: int) -> float:
        if slot_id is None:
            return math.nan
        return float(self._tape.fbuf[slot_id, sym_idx])

    def _evaluate_mode_a(self, ts_event: int) -> None:
        plan = self._plan
        base_active = self._tape.step_active[self._tape.base_tf_idx]
        eligible_flat_indices: list[int] = []

        # Pass 1: Process open, working, and lockout symbols first (same-bar exit > enter)
        for idx, lfsm in enumerate(self._lifecycles):
            if not bool(base_active[idx]):
                continue

            if lfsm.ctx.state is LifecycleState.FLAT_READY:
                eligible_flat_indices.append(idx)
                continue

            long_en = self._read_bool_signal(plan.long_enter_slot, idx)
            long_ex = self._read_bool_signal(plan.long_exit_slot, idx)
            short_en = self._read_bool_signal(plan.short_enter_slot, idx)
            short_ex = self._read_bool_signal(plan.short_exit_slot, idx)

            started_lockout = lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT
            decision, conflict = lfsm.on_step(
                ts_event=ts_event,
                long_enter=long_en,
                long_exit=long_ex,
                short_enter=short_en,
                short_exit=short_ex,
            )
            if started_lockout:
                eligible_flat_indices.append(idx)
                continue
            if conflict:
                self._diagnostics["conflict_skips"] += 1

            match decision.action:
                case LifecycleActionKind.NONE:
                    if lfsm.ctx.state is LifecycleState.OPEN_PROTECTED:
                        self._check_mode_a_dynamic_targets_and_scale_out(idx, ts_event)
                case LifecycleActionKind.CANCEL_EXPIRED_ENTRY:
                    self._safe_cancel_order(lfsm.ctx.entry_order_id)
                case LifecycleActionKind.CLOSE_SIGNAL:
                    self._diagnostics["signal_exits"] += 1
                    self._close_mode_a_position(idx, reverse_to=None)
                case LifecycleActionKind.CLOSE_MAX_HOLD:
                    self._diagnostics["max_hold_exits"] += 1
                    self._close_mode_a_position(idx, reverse_to=None)
                case LifecycleActionKind.CLOSE_SESSION_FLATTEN:
                    self._diagnostics["session_flattens"] += 1
                    self._close_mode_a_position(idx, reverse_to=None)
                case LifecycleActionKind.REVERSE_POSITION:
                    self._diagnostics["signal_exits"] += 1
                    self._close_mode_a_position(idx, reverse_to=decision.target_side)

        # Pass 2: Rank & size new entries among symbols that began the step flat
        if not eligible_flat_indices:
            return

        size_spec = self._spec.size_spec
        assert size_spec is not None

        candidates: list[tuple[float, str, int, OrderSide]] = []
        for idx in eligible_flat_indices:
            lf_ctx = self._lifecycles[idx].ctx
            if lf_ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                continue
            if plan.universe_where_slot is not None and not self._read_bool_signal(
                plan.universe_where_slot, idx
            ):
                continue

            long_en = self._read_bool_signal(plan.long_enter_slot, idx)
            short_en = self._read_bool_signal(plan.short_enter_slot, idx)
            if lf_ctx.state is LifecycleState.FLAT_LOCKOUT:
                if lf_ctx.lockout_side is OrderSide.BUY:
                    long_en = False
                elif lf_ctx.lockout_side is OrderSide.SELL:
                    short_en = False
                else:
                    continue

            if long_en and short_en:
                self._diagnostics["conflict_skips"] += 1
                continue
            if not long_en and not short_en:
                continue

            side = OrderSide.BUY if long_en else OrderSide.SELL
            if plan.rank_by_slot is not None:
                rank_val = self._read_float_signal(plan.rank_by_slot, idx)
                if not math.isfinite(rank_val):
                    continue
                sort_score = -rank_val
            else:
                sort_score = 0.0
            candidates.append((sort_score, str(self._tradable_inst_ids[idx]), idx, side))

        if not candidates:
            return

        if plan.rank_by_slot is not None or len(candidates) > 1:
            candidates.sort(key=lambda item: (item[0], item[1]))

        max_slots = size_spec.max_slots
        for _, _, idx, side in candidates:
            if max_slots is not None:
                occupied = sum(1 for lf in self._lifecycles if lf.occupies_slot)
                if occupied >= max_slots:
                    break
            self._submit_mode_a_entry(idx=idx, side=side, ts_event=ts_event)

    def _check_mode_a_dynamic_targets_and_scale_out(self, idx: int, ts_event: int) -> None:
        """Evaluate dynamic ``take_profit(..., dynamic=True)`` and optional 2-leg ``scale_out``."""
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx
        if ctx.side is None or not math.isfinite(ctx.avg_entry_px):
            return
        iid = self._tradable_inst_ids[idx]
        inst = self.cache.instrument(iid)
        if inst is None:
            return
        close_px = self._latest_mark_price(idx)
        if not math.isfinite(close_px) or close_px <= 0.0:
            return
        is_long = ctx.side is OrderSide.BUY

        # 1. Dynamic take_profit(..., dynamic=True)
        if self._spec.take_profit_dynamic and self._spec.take_profit_rule is not None:
            tp_val = self._read_float_signal(self._plan.take_profit_slot, idx)
            tp_px = _resolve_target_price_unrestricted(
                self._spec.take_profit_rule.kind, tp_val, ctx.side, ctx.avg_entry_px
            )
            if math.isfinite(tp_px) and tp_px > 0.0:
                hit = (close_px >= tp_px) if is_long else (close_px <= tp_px)
                if hit:
                    self._diagnostics["tp_hits"] += 1
                    self._close_mode_a_position(idx, reverse_to=None)
                    return
                if ctx.tp_order_id is not None and self.cache.is_order_open(ctx.tp_order_id):
                    self.modify_order(ctx.tp_order_id, price=inst.make_price(tp_px))

        # 2. Optional 2-leg scale_out
        so: ScaleOutSpec | None = self._spec.scale_out_spec
        if so is None:
            return

        net_qty = abs(float(self.portfolio.net_position(iid)))
        if net_qty <= 1e-12:
            return
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY

        # Leg 1 partial scale-out
        t1_rule = (
            so.target if so.target is not None else (so.long_target if is_long else so.short_target)
        )
        t1_slot = (
            self._plan.scale_out_target_slot
            if so.target is not None
            else (
                self._plan.scale_out_long_target_slot
                if is_long
                else self._plan.scale_out_short_target_slot
            )
        )
        if not ctx.scale_out_done and ctx.scale_out_order_id is None and t1_rule is not None:
            t1_val = self._read_float_signal(t1_slot, idx)
            t1_px = _resolve_target_price_unrestricted(
                t1_rule.kind, t1_val, ctx.side, ctx.avg_entry_px
            )
            if math.isfinite(t1_px) and t1_px > 0.0:
                hit_t1 = (close_px >= t1_px) if is_long else (close_px <= t1_px)
                if hit_t1:
                    trim_f, trim_obj = _quantize_qty_down(inst, net_qty * so.fraction)
                    rem_f, rem_obj = _quantize_qty_down(inst, max(0.0, net_qty - trim_f))
                    if trim_obj is None or rem_obj is None or rem_f <= 0.0:
                        self._diagnostics["tp_hits"] += 1
                        self._close_mode_a_position(idx, reverse_to=None)
                        return
                    trim_ord = self.order_factory.market(
                        instrument_id=iid,
                        order_side=exit_side,
                        quantity=trim_obj,
                        reduce_only=True,
                    )
                    ctx.scale_out_order_id = trim_ord.client_order_id
                    ctx.scale_out_done = True
                    ctx.scale_out_ts_event = ts_event
                    self._order_to_tradable_idx[trim_ord.client_order_id] = idx
                    self._diagnostics["scale_outs"] += 1
                    # Resize resting SL to remaining runner quantity before submitting trim
                    if ctx.sl_order_id is not None and self.cache.is_order_open(ctx.sl_order_id):
                        self.modify_order(ctx.sl_order_id, quantity=rem_obj)
                    ctx.protected_qty = rem_f
                    self.submit_order(trim_ord)

        # Breakeven stop adjustment
        if not ctx.be_moved:
            be_slot = (
                self._plan.scale_out_be_trigger_slot
                if self._plan.scale_out_be_trigger_slot is not None
                else (
                    self._plan.scale_out_long_be_trigger_slot
                    if is_long
                    else self._plan.scale_out_short_be_trigger_slot
                )
            )
            be_triggered = False
            if be_slot is not None:
                be_val = self._read_float_signal(be_slot, idx)
                if math.isfinite(be_val) and be_val > 0.0:
                    be_triggered = (close_px >= be_val) if is_long else (close_px <= be_val)
            else:
                be_triggered = ctx.scale_out_done

            if be_triggered:
                be_px = (
                    ctx.avg_entry_px + so.be_offset if is_long else ctx.avg_entry_px - so.be_offset
                )
                if math.isfinite(be_px) and be_px > 0.0:
                    cur_rem = abs(float(self.portfolio.net_position(iid)))
                    if ctx.scale_out_done and ctx.protected_qty > 0.0:
                        cur_rem = min(cur_rem, ctx.protected_qty)
                    if cur_rem > 1e-12:
                        _, cur_rem_obj = _quantize_qty_down(inst, cur_rem)
                        if ctx.sl_order_id is not None and self.cache.is_order_open(
                            ctx.sl_order_id
                        ):
                            self.modify_order(
                                ctx.sl_order_id,
                                quantity=cur_rem_obj,
                                trigger_price=inst.make_price(be_px),
                            )
                        elif cur_rem_obj is not None:
                            be_sl = self.order_factory.stop_market(
                                instrument_id=iid,
                                order_side=exit_side,
                                quantity=cur_rem_obj,
                                trigger_price=inst.make_price(be_px),
                                reduce_only=True,
                            )
                            ctx.sl_order_id = be_sl.client_order_id
                            self._order_to_tradable_idx[be_sl.client_order_id] = idx
                            self.submit_order(be_sl)
                    ctx.be_moved = True

        # Leg 2 runner target
        runner_rule = (
            so.runner_target
            if so.runner_target is not None
            else (so.long_runner_target if is_long else so.short_runner_target)
        )
        runner_slot = (
            self._plan.scale_out_runner_target_slot
            if so.runner_target is not None
            else (
                self._plan.scale_out_long_runner_target_slot
                if is_long
                else self._plan.scale_out_short_runner_target_slot
            )
        )
        if ctx.scale_out_done and runner_rule is not None:
            r_val = self._read_float_signal(runner_slot, idx)
            r_px = _resolve_target_price_unrestricted(
                runner_rule.kind, r_val, ctx.side, ctx.avg_entry_px
            )
            if math.isfinite(r_px) and r_px > 0.0:
                hit_runner = (close_px >= r_px) if is_long else (close_px <= r_px)
                if hit_runner:
                    self._diagnostics["tp_hits"] += 1
                    self._close_mode_a_position(idx, reverse_to=None)

    def _close_mode_a_position(self, idx: int, *, reverse_to: OrderSide | None) -> None:
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        inst = self.cache.instrument(iid)
        if inst is None:
            return

        # Cancel resting entry remainder & protective OCO/trail orders first
        for cid in (
            lfsm.ctx.entry_order_id,
            lfsm.ctx.sl_order_id,
            lfsm.ctx.tp_order_id,
            lfsm.ctx.trail_order_id,
        ):
            self._safe_cancel_order(cid)

        net_dec = self.portfolio.net_position(iid)
        net_qty = float(net_dec)
        if abs(net_qty) <= 1e-12:
            rev = lfsm.on_position_flat()
            if rev is not None:
                self._submit_mode_a_entry(
                    idx=idx, side=rev, ts_event=int(self.clock.timestamp_ns())
                )
            return

        close_side = OrderSide.SELL if net_qty > 0.0 else OrderSide.BUY
        _, qty_obj = _quantize_qty_down(inst, abs(net_qty))
        if qty_obj is None:
            return
        close_order = self.order_factory.market(
            instrument_id=iid,
            order_side=close_side,
            quantity=qty_obj,
            reduce_only=True,
        )
        close_cid = close_order.client_order_id
        self._order_to_tradable_idx[close_cid] = idx
        lfsm.begin_exit(exit_order_id=close_cid, reverse_to=reverse_to)
        self.submit_order(close_order)

    def _capture_frozen_risk(self, idx: int) -> FrozenRiskSpec:
        plan = self._plan
        sl_spec: StopLossSpec | None = self._spec.stop_loss_spec
        tp_rule: PriceRule | None = self._spec.take_profit_rule
        tr_rule: PriceRule | None = self._spec.trailing_stop_rule
        return FrozenRiskSpec(
            sl_anchor=sl_spec.sl_anchor if sl_spec is not None else StopAnchor.FILL_PRICE,
            sl_kind=sl_spec.rule.kind if sl_spec is not None else None,
            sl_val=(
                self._read_float_signal(plan.stop_loss_slot, idx)
                if sl_spec is not None
                else math.nan
            ),
            tp_kind=tp_rule.kind if tp_rule is not None else None,
            tp_val=(
                self._read_float_signal(plan.take_profit_slot, idx)
                if tp_rule is not None
                else math.nan
            ),
            trail_kind=tr_rule.kind if tr_rule is not None else None,
            trail_val=(
                self._read_float_signal(plan.trailing_stop_slot, idx)
                if tr_rule is not None
                else math.nan
            ),
        )

    def _compute_mode_a_qty(
        self,
        *,
        idx: int,
        inst: Any,
        side: OrderSide,
        entry_ref_px: float,
        frozen: FrozenRiskSpec,
    ) -> Quantity | None:
        size_spec = self._spec.size_spec
        assert size_spec is not None
        equity = self._compute_portfolio_equity()
        if equity <= 0.0 or not math.isfinite(entry_ref_px) or entry_ref_px <= 0.0:
            return None

        unit_not = _unit_notional(inst, entry_ref_px)
        if not math.isfinite(unit_not) or unit_not <= 0.0:
            return None

        rem_gross = max(0.0, equity * size_spec.max_gross - self._current_gross_notional())
        if rem_gross <= 0.0:
            return None

        match size_spec.kind:
            case SizeKind.PCT_EQUITY:
                pct = self._read_float_signal(self._plan.size_slot, idx)
                if not math.isfinite(pct) or pct <= 0.0:
                    return None
                raw_qty = min(equity * pct, rem_gross) / unit_not

            case SizeKind.QTY:
                fixed_qty = self._read_float_signal(self._plan.size_slot, idx)
                if not math.isfinite(fixed_qty) or fixed_qty <= 0.0:
                    return None
                raw_qty = min(fixed_qty, rem_gross / unit_not)

            case SizeKind.EQUAL_WEIGHT:
                slots_denom = (
                    size_spec.max_slots
                    if size_spec.max_slots is not None
                    else len(self._tradable_symbols)
                )
                slot_notional = equity * (size_spec.max_gross / float(max(1, slots_denom)))
                raw_qty = min(slot_notional, rem_gross) / unit_not

            case SizeKind.RISK_PCT:
                risk_pct = self._read_float_signal(self._plan.size_slot, idx)
                if not math.isfinite(risk_pct) or risk_pct <= 0.0 or frozen.sl_kind is None:
                    return None
                sl_px = _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
                if not math.isfinite(sl_px) or sl_px <= 0.0:
                    return None
                stop_dist = abs(entry_ref_px - sl_px)
                if stop_dist <= 0.0:
                    return None
                mult = _instrument_multiplier(inst)
                if bool(getattr(inst, "is_inverse", False)):
                    loss_per_unit = mult * stop_dist / (entry_ref_px * sl_px)
                else:
                    loss_per_unit = stop_dist * mult
                if loss_per_unit <= 0.0:
                    return None
                risk_qty = (equity * risk_pct) / loss_per_unit
                raw_qty = min(risk_qty, rem_gross / unit_not)

        qty_f, qty_obj = _quantize_qty_down(inst, raw_qty)
        if qty_obj is None or not _meets_min_limits(inst, qty_f, entry_ref_px):
            self._diagnostics["dust_skips"] += 1
            return None
        return qty_obj

    def _submit_mode_a_entry(self, *, idx: int, side: OrderSide, ts_event: int) -> None:
        lfsm = self._lifecycles[idx]
        if lfsm.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            return
        if lfsm.ctx.state is LifecycleState.FLAT_LOCKOUT and lfsm.ctx.lockout_side is side:
            return
        rule = self._spec.long_rule if side is OrderSide.BUY else self._spec.short_rule
        if rule is None:
            return

        iid = self._tradable_inst_ids[idx]
        inst = self.cache.instrument(iid)
        if inst is None:
            return

        close_px = self._latest_mark_price(idx)
        if not math.isfinite(close_px) or close_px <= 0.0:
            return

        order_spec = rule.order
        if order_spec.kind is OrderKind.MARKET:
            entry_ref_px = close_px
        else:
            px_slot = (
                self._plan.long_order_price_slot
                if side is OrderSide.BUY
                else self._plan.short_order_price_slot
            )
            assert order_spec.price is not None
            raw_rule_val = self._read_float_signal(px_slot, idx)
            raw_ord_px = _eval_entry_order_price(
                order_spec.kind,
                order_spec.price.kind,
                raw_rule_val,
                side,
                close_px,
            )
            if not math.isfinite(raw_ord_px) or raw_ord_px <= 0.0:
                return
            entry_ref_px = float(inst.make_price(raw_ord_px).as_double())

        frozen = self._capture_frozen_risk(idx)

        # Validate protective risk levels if configured
        if frozen.sl_kind is not None:
            check_sl = _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
            if not math.isfinite(check_sl):
                return
        if frozen.tp_kind is not None:
            check_tp = _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
            if not math.isfinite(check_tp):
                return
        if frozen.trail_kind is not None and (
            not math.isfinite(frozen.trail_val) or frozen.trail_val <= 0.0
        ):
            return

        qty_obj = self._compute_mode_a_qty(
            idx=idx,
            inst=inst,
            side=side,
            entry_ref_px=entry_ref_px,
            frozen=frozen,
        )
        if qty_obj is None:
            return

        deadline_ns: int | None = None
        tif = TimeInForce.GTC
        if order_spec.expire is not None and order_spec.expire.kind is DurationKind.WALL:
            assert order_spec.expire.nanoseconds is not None
            deadline_ns = int(self.clock.timestamp_ns()) + order_spec.expire.nanoseconds
            tif = TimeInForce.GTD

        # Atomic venue bracket or 2-order OTO when sl_anchor == LIMIT_PRICE
        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE and (
            frozen.sl_kind is not None or frozen.tp_kind is not None
        ):
            sl_px_obj: Price | None = None
            tp_px_obj: Price | None = None
            if frozen.sl_kind is not None:
                sl_f = _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
                if not math.isfinite(sl_f):
                    return
                sl_px_obj = inst.make_price(sl_f)
            if frozen.tp_kind is not None:
                tp_f = _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
                if not math.isfinite(tp_f):
                    return
                tp_px_obj = inst.make_price(tp_f)

            entry_cid = self.order_factory.generate_client_order_id()
            sl_cid = (
                self.order_factory.generate_client_order_id() if sl_px_obj is not None else None
            )
            tp_cid = (
                self.order_factory.generate_client_order_id() if tp_px_obj is not None else None
            )

            entry_type = (
                OrderType.LIMIT if order_spec.kind is OrderKind.LIMIT else OrderType.STOP_MARKET
            )
            entry_px = inst.make_price(entry_ref_px) if entry_type is OrderType.LIMIT else None
            entry_trig = (
                inst.make_price(entry_ref_px) if entry_type is OrderType.STOP_MARKET else None
            )

            if sl_px_obj is not None and tp_px_obj is not None:
                contingent_orders: list[Any] = list(
                    self.order_factory.bracket(
                        instrument_id=iid,
                        order_side=side,
                        quantity=qty_obj,
                        entry_order_type=entry_type,
                        entry_price=entry_px,
                        entry_trigger_price=entry_trig,
                        expire_time=deadline_ns,
                        time_in_force=tif,
                        entry_post_only=order_spec.post_only,
                        entry_client_order_id=entry_cid,
                        tp_price=tp_px_obj,
                        tp_post_only=False,
                        tp_client_order_id=tp_cid,
                        sl_trigger_price=sl_px_obj,
                        sl_client_order_id=sl_cid,
                        tp_reduce_only=True,
                        sl_reduce_only=True,
                    )
                )
            else:
                assert self.trader_id is not None
                child_cid = sl_cid if sl_cid is not None else tp_cid
                assert child_cid is not None
                ol_id = self.order_factory.generate_order_list_id()
                now_ns = int(self.clock.timestamp_ns())
                exit_side = OrderSide.SELL if side is OrderSide.BUY else OrderSide.BUY

                if entry_type is OrderType.LIMIT:
                    assert entry_px is not None
                    oto_entry: Any = LimitOrder(
                        trader_id=self.trader_id,
                        strategy_id=self.strategy_id,
                        instrument_id=iid,
                        client_order_id=entry_cid,
                        order_side=side,
                        quantity=qty_obj,
                        price=entry_px,
                        time_in_force=tif,
                        post_only=order_spec.post_only,
                        reduce_only=False,
                        quote_quantity=False,
                        init_id=UUID4(),
                        ts_init=now_ns,
                        expire_time=deadline_ns,
                        contingency_type=ContingencyType.OTO,
                        order_list_id=ol_id,
                        linked_order_ids=[child_cid],
                    )
                else:
                    assert entry_trig is not None
                    oto_entry = StopMarketOrder(
                        trader_id=self.trader_id,
                        strategy_id=self.strategy_id,
                        instrument_id=iid,
                        client_order_id=entry_cid,
                        order_side=side,
                        quantity=qty_obj,
                        trigger_price=entry_trig,
                        trigger_type=TriggerType.DEFAULT,
                        time_in_force=tif,
                        reduce_only=False,
                        quote_quantity=False,
                        init_id=UUID4(),
                        ts_init=now_ns,
                        expire_time=deadline_ns,
                        contingency_type=ContingencyType.OTO,
                        order_list_id=ol_id,
                        linked_order_ids=[child_cid],
                    )

                if sl_px_obj is not None:
                    oto_child: Any = StopMarketOrder(
                        trader_id=self.trader_id,
                        strategy_id=self.strategy_id,
                        instrument_id=iid,
                        client_order_id=child_cid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        trigger_price=sl_px_obj,
                        trigger_type=TriggerType.DEFAULT,
                        time_in_force=TimeInForce.GTC,
                        reduce_only=True,
                        quote_quantity=False,
                        init_id=UUID4(),
                        ts_init=now_ns,
                        contingency_type=ContingencyType.NO_CONTINGENCY,
                        order_list_id=ol_id,
                        parent_order_id=entry_cid,
                    )
                else:
                    assert tp_px_obj is not None
                    oto_child = LimitOrder(
                        trader_id=self.trader_id,
                        strategy_id=self.strategy_id,
                        instrument_id=iid,
                        client_order_id=child_cid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        price=tp_px_obj,
                        time_in_force=TimeInForce.GTC,
                        post_only=False,
                        reduce_only=True,
                        quote_quantity=False,
                        init_id=UUID4(),
                        ts_init=now_ns,
                        contingency_type=ContingencyType.NO_CONTINGENCY,
                        order_list_id=ol_id,
                        parent_order_id=entry_cid,
                    )
                contingent_orders = [oto_entry, oto_child]

            self._order_to_tradable_idx[entry_cid] = idx
            if sl_cid is not None:
                self._order_to_tradable_idx[sl_cid] = idx
            if tp_cid is not None:
                self._order_to_tradable_idx[tp_cid] = idx

            lfsm.begin_entry(
                side=side,
                entry_order_id=entry_cid,
                ts_event=ts_event,
                deadline_ns=deadline_ns,
                frozen_risk=frozen,
                sl_order_id=sl_cid,
                tp_order_id=tp_cid,
            )
            self.submit_order_list(contingent_orders)
            return

        # Standalone entry order (MARKET, LIMIT, or STOP with sl_anchor='fill_price')
        match order_spec.kind:
            case OrderKind.MARKET:
                entry_order = self.order_factory.market(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                )
            case OrderKind.LIMIT:
                entry_order = self.order_factory.limit(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    price=inst.make_price(entry_ref_px),
                    time_in_force=tif,
                    expire_time=deadline_ns,
                    post_only=order_spec.post_only,
                )
            case OrderKind.STOP:
                entry_order = self.order_factory.stop_market(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    trigger_price=inst.make_price(entry_ref_px),
                    time_in_force=tif,
                    expire_time=deadline_ns,
                )

        entry_cid = entry_order.client_order_id
        self._order_to_tradable_idx[entry_cid] = idx
        lfsm.begin_entry(
            side=side,
            entry_order_id=entry_cid,
            ts_event=ts_event,
            deadline_ns=deadline_ns,
            frozen_risk=frozen,
        )
        self.submit_order(entry_order)

    def _spawn_or_resize_fill_protection(self, idx: int) -> None:
        """Spawn or resize OCO ``[sl, tp]`` and/or ``trailing_stop_market`` on ``OrderFilled``."""
        lfsm = self._lifecycles[idx]
        ctx = lfsm.ctx
        if ctx.side is None or ctx.filled_qty <= 0.0 or not math.isfinite(ctx.avg_entry_px):
            return

        iid = self._tradable_inst_ids[idx]
        inst = self.cache.instrument(iid)
        if inst is None:
            return
        qty_f, qty_obj = _quantize_qty_down(inst, ctx.filled_qty)
        if qty_obj is None:
            return

        exit_side = OrderSide.SELL if ctx.side is OrderSide.BUY else OrderSide.BUY
        frozen = ctx.frozen_risk
        anchor_px = ctx.avg_entry_px

        # 1. SL / TP protection (spawn/resize for FILL_PRICE; resize qty for LIMIT_PRICE partials)
        if frozen.sl_anchor is StopAnchor.LIMIT_PRICE:
            resized_limit = False
            for cid in (ctx.sl_order_id, ctx.tp_order_id):
                if cid is not None and self.cache.is_order_open(cid):
                    ord_obj = self.cache.order(cid)
                    if ord_obj is not None and ord_obj.quantity != qty_obj:
                        self.modify_order(cid, quantity=qty_obj)
                    resized_limit = True
            if resized_limit:
                ctx.protected_qty = qty_f
        elif frozen.sl_anchor is StopAnchor.FILL_PRICE:
            sl_px: Price | None = None
            tp_px: Price | None = None
            if frozen.sl_kind is not None:
                sl_f = _compute_sl_price(frozen.sl_kind, frozen.sl_val, ctx.side, anchor_px)
                if math.isfinite(sl_f):
                    sl_px = inst.make_price(sl_f)
            if frozen.tp_kind is not None:
                tp_f = _compute_tp_price(frozen.tp_kind, frozen.tp_val, ctx.side, anchor_px)
                if math.isfinite(tp_f):
                    tp_px = inst.make_price(tp_f)

            # Resize in place if already spawned on an earlier partial fill
            if ctx.sl_order_id is not None or ctx.tp_order_id is not None:
                resized_any = False
                if ctx.sl_order_id is not None and self.cache.is_order_open(ctx.sl_order_id):
                    self.modify_order(ctx.sl_order_id, quantity=qty_obj, trigger_price=sl_px)
                    resized_any = True
                if ctx.tp_order_id is not None and self.cache.is_order_open(ctx.tp_order_id):
                    self.modify_order(ctx.tp_order_id, quantity=qty_obj, price=tp_px)
                    resized_any = True
                if resized_any:
                    ctx.protected_qty = qty_f
            elif sl_px is not None and tp_px is not None:
                assert self.trader_id is not None
                sl_cid = self.order_factory.generate_client_order_id()
                tp_cid = self.order_factory.generate_client_order_id()
                ol_id = self.order_factory.generate_order_list_id()
                now_ns = int(self.clock.timestamp_ns())
                sl_ord = StopMarketOrder(
                    trader_id=self.trader_id,
                    strategy_id=self.strategy_id,
                    instrument_id=iid,
                    client_order_id=sl_cid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px,
                    trigger_type=TriggerType.DEFAULT,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                    quote_quantity=False,
                    init_id=UUID4(),
                    ts_init=now_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[tp_cid],
                )
                tp_ord = LimitOrder(
                    trader_id=self.trader_id,
                    strategy_id=self.strategy_id,
                    instrument_id=iid,
                    client_order_id=tp_cid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    price=tp_px,
                    time_in_force=TimeInForce.GTC,
                    post_only=False,
                    reduce_only=True,
                    quote_quantity=False,
                    init_id=UUID4(),
                    ts_init=now_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[sl_cid],
                )
                ctx.sl_order_id = sl_cid
                ctx.tp_order_id = tp_cid
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[sl_cid] = idx
                self._order_to_tradable_idx[tp_cid] = idx
                self.submit_order_list([sl_ord, tp_ord])
            elif sl_px is not None:
                sl_only = self.order_factory.stop_market(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px,
                    reduce_only=True,
                )
                ctx.sl_order_id = sl_only.client_order_id
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[sl_only.client_order_id] = idx
                self.submit_order(sl_only)
            elif tp_px is not None:
                tp_only = self.order_factory.limit(
                    instrument_id=iid,
                    order_side=exit_side,
                    quantity=qty_obj,
                    price=tp_px,
                    post_only=False,
                    reduce_only=True,
                )
                ctx.tp_order_id = tp_only.client_order_id
                ctx.protected_qty = qty_f
                self._order_to_tradable_idx[tp_only.client_order_id] = idx
                self.submit_order(tp_only)

        # 2. Trailing stop protection (ALWAYS pass explicit initial trigger_price per #21!)
        if (
            frozen.trail_kind is not None
            and math.isfinite(frozen.trail_val)
            and frozen.trail_val > 0.0
        ):
            if ctx.trail_order_id is not None and self.cache.is_order_open(ctx.trail_order_id):
                self.modify_order(ctx.trail_order_id, quantity=qty_obj)
                ctx.protected_qty = qty_f
            elif ctx.trail_order_id is None:
                cur_m = self._latest_mark_price(idx)
                ref_px = (
                    max(anchor_px, cur_m) if ctx.side is OrderSide.BUY else min(anchor_px, cur_m)
                )
                if not math.isfinite(ref_px) or ref_px <= 0.0:
                    ref_px = anchor_px
                match frozen.trail_kind:
                    case PriceRuleKind.PCT:
                        offset_dec = Decimal(f"{frozen.trail_val * 10_000.0:.6f}")
                        offset_type = TrailingOffsetType.BASIS_POINTS
                        trig_f = (
                            ref_px * (1.0 - frozen.trail_val)
                            if ctx.side is OrderSide.BUY
                            else ref_px * (1.0 + frozen.trail_val)
                        )
                    case PriceRuleKind.OFFSET:
                        trig_px_step = inst.make_price(frozen.trail_val)
                        offset_dec = Decimal(str(trig_px_step))
                        offset_type = TrailingOffsetType.PRICE
                        trig_f = (
                            ref_px - frozen.trail_val
                            if ctx.side is OrderSide.BUY
                            else ref_px + frozen.trail_val
                        )
                    case PriceRuleKind.AT:
                        return

                if math.isfinite(trig_f) and trig_f > 0.0:
                    trail_ord = self.order_factory.trailing_stop_market(
                        instrument_id=iid,
                        order_side=exit_side,
                        quantity=qty_obj,
                        trailing_offset=offset_dec,
                        trailing_offset_type=offset_type,
                        trigger_price=inst.make_price(trig_f),
                        reduce_only=True,
                    )
                    ctx.trail_order_id = trail_ord.client_order_id
                    ctx.protected_qty = qty_f
                    self._order_to_tradable_idx[trail_ord.client_order_id] = idx
                    self.submit_order(trail_ord)

    # --- Mode B Emergency Stop & Two-Phase Sell-Before-Buy Rebalancer ---

    def _evaluate_mode_b(self, ts_event: int) -> None:
        # 1. Evaluate in-process Mode B emergency .stop_loss(...) on every base step
        self._check_mode_b_emergency_stops(ts_event)

        # 1b. Optional session_flatten for Mode B
        if self._spec.session_flatten_spec is not None:
            if self._mode_b_next_flatten_ns is None:
                self._mode_b_next_flatten_ns = _next_flatten_ts_ns(
                    ts_event, self._spec.session_flatten_spec
                )
            elif ts_event >= self._mode_b_next_flatten_ns:
                self._mode_b_next_flatten_ns = _next_flatten_ts_ns(
                    ts_event, self._spec.session_flatten_spec
                )
                flattened_any = False
                for iid in self._tradable_inst_ids:
                    sqty = float(self.portfolio.net_position(iid))
                    if abs(sqty) <= 1e-12:
                        continue
                    inst = self.cache.instrument(iid)
                    if inst is None:
                        continue
                    self.cancel_all_orders(iid)
                    _, q_obj = _quantize_qty_down(inst, abs(sqty))
                    if q_obj is not None:
                        c_side = OrderSide.SELL if sqty > 0.0 else OrderSide.BUY
                        self.submit_order(
                            self.order_factory.market(
                                instrument_id=iid,
                                order_side=c_side,
                                quantity=q_obj,
                                reduce_only=True,
                            )
                        )
                        flattened_any = True
                if flattened_any:
                    self._diagnostics["session_flattens"] += 1
                    return

        # 2. Check if ts_event is a scheduled every= rebalance boundary
        if self._every_ns is not None and not _is_timeframe_boundary(ts_event, self._every_ns):
            return

        w_spec = self._spec.weights_spec
        assert w_spec is not None
        plan = self._plan
        base_idx = self._tape.base_tf_idx
        ohlcv_base = self._tape.ohlcv[base_idx]
        base_active = self._tape.step_active[base_idx]
        base_ffilled = self._tape.bar_is_ffilled[base_idx]
        base_stale = self._tape.stale_expired[base_idx]
        num_legs = len(self._tradable_symbols)

        # Suppress dict basket rebalance if any referenced symbol missed a bar under 'skip'
        if w_spec.is_dict:
            for ref_sym in plan.referenced_symbols:
                ref_idx = self._tape.sym_to_idx[ref_sym]
                if not bool(base_active[ref_idx]) and not bool(base_stale[ref_idx]):
                    return
            for idx, sym in enumerate(self._tradable_symbols):
                if bool(base_stale[idx]):
                    continue
                sid = plan.leg_weight_slots[sym]
                if not math.isfinite(self._read_float_signal(sid, idx)):
                    return

        # Cancel stale orders if a previous rebalance cycle is still in-flight
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            if self._rebalancer.ctx.timeout_alert_name is not None:
                tname = self._rebalancer.ctx.timeout_alert_name
                if tname in self.clock.timer_names():
                    self.clock.cancel_timer(tname)
            for stale_cid in self._rebalancer.reset_to_idle():
                self._safe_cancel_order(stale_cid)

        equity = self._compute_portfolio_equity()
        if equity <= 0.0:
            return

        actual_weights = np.zeros(num_legs, dtype=np.float64)
        signed_qtys = np.zeros(num_legs, dtype=np.float64)
        mark_prices = np.full(num_legs, math.nan, dtype=np.float64)
        for idx, iid in enumerate(self._tradable_inst_ids):
            px = self._latest_mark_price(idx)
            mark_prices[idx] = px
            inst = self.cache.instrument(iid)
            sqty = float(self.portfolio.net_position(iid))
            signed_qtys[idx] = sqty
            if inst is not None and math.isfinite(px) and px > 0.0 and abs(sqty) > 1e-12:
                actual_weights[idx] = (sqty * _unit_notional(inst, px)) / equity

        raw_weights = np.zeros(num_legs, dtype=np.float64)
        skip_leg = np.zeros(num_legs, dtype=np.bool_)
        force_flatten = np.zeros(num_legs, dtype=np.bool_)

        if w_spec.is_dict:
            for idx, sym in enumerate(self._tradable_symbols):
                if bool(base_stale[idx]):
                    if abs(float(signed_qtys[idx])) > 1e-12:
                        raw_weights[idx] = 0.0
                        force_flatten[idx] = True
                    else:
                        skip_leg[idx] = True
                    continue
                sid = plan.leg_weight_slots[sym]
                raw_weights[idx] = self._read_float_signal(sid, idx)
        elif w_spec.is_model:
            assert self._portfolio_model is not None
            close_map: dict[str, float] = {}
            vol_map: dict[str, float] = {}
            aux_map: dict[str, Mapping[str, float]] = {}
            pos_map: dict[str, float] = {}
            act_w_map: dict[str, float] = {}
            active_map: dict[str, bool] = {}
            bars_map: dict[str, BarSnapshot] = {}

            for idx, sym in enumerate(self._tradable_symbols):
                is_act = bool(base_active[idx])
                active_map[sym] = is_act
                pos_map[sym] = float(signed_qtys[idx])
                act_w_map[sym] = float(actual_weights[idx])
                if is_act:
                    o_v = float(ohlcv_base[idx, 0])
                    h_v = float(ohlcv_base[idx, 1])
                    l_v = float(ohlcv_base[idx, 2])
                    c_v = float(ohlcv_base[idx, 3])
                    v_v = float(ohlcv_base[idx, 4])
                    close_map[sym] = c_v
                    vol_map[sym] = v_v
                    bars_map[sym] = BarSnapshot(
                        open=o_v,
                        high=h_v,
                        low=l_v,
                        close=c_v,
                        volume=v_v,
                        is_ffilled=bool(base_ffilled[idx]),
                    )
                    sym_aux = self._extract_sym_aux(ohlcv_base, idx)
                    aux_map[sym] = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                else:
                    close_map[sym] = math.nan
                    vol_map[sym] = 0.0
                    aux_map[sym] = _EMPTY_FLOAT_MAP

            hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]]
            if self._model_history_window > 0:
                hist_proxy = MappingProxyType(
                    {sym: tuple(self._bar_history[sym]) for sym in self._tradable_symbols}
                )
            else:
                hist_proxy = _EMPTY_HISTORY_MAP

            ctx = PortfolioContext(
                ts_event=ts_event,
                symbols=self._tradable_symbols,
                close=MappingProxyType(close_map),
                volume=MappingProxyType(vol_map),
                aux=MappingProxyType(aux_map),
                positions=MappingProxyType(pos_map),
                actual_weights=MappingProxyType(act_w_map),
                equity=equity,
                active_mask=MappingProxyType(active_map),
                bars=MappingProxyType(bars_map),
                bar_history=hist_proxy,
            )
            model_targets = self._portfolio_model.target_weights(ctx)
            for idx, sym in enumerate(self._tradable_symbols):
                if bool(base_stale[idx]):
                    if abs(float(signed_qtys[idx])) > 1e-12:
                        raw_weights[idx] = 0.0
                        force_flatten[idx] = True
                    else:
                        skip_leg[idx] = True
                    continue
                if not bool(base_active[idx]):
                    skip_leg[idx] = True
                    continue
                if plan.universe_where_slot is not None and not self._read_bool_signal(
                    plan.universe_where_slot, idx
                ):
                    raw_weights[idx] = 0.0
                    continue
                raw_val = model_targets.get(sym, 0.0)
                val = float(raw_val)
                raw_weights[idx] = val if math.isfinite(val) else 0.0
        else:
            assert plan.weights_slot is not None
            for idx in range(num_legs):
                if bool(base_stale[idx]):
                    if abs(float(signed_qtys[idx])) > 1e-12:
                        raw_weights[idx] = 0.0
                        force_flatten[idx] = True
                    else:
                        skip_leg[idx] = True
                    continue
                if not bool(base_active[idx]):
                    skip_leg[idx] = True
                    continue
                if plan.universe_where_slot is not None and not self._read_bool_signal(
                    plan.universe_where_slot, idx
                ):
                    raw_weights[idx] = 0.0
                    continue
                val = self._read_float_signal(plan.weights_slot, idx)
                raw_weights[idx] = val if math.isfinite(val) else 0.0

        eff_weights = np.zeros(num_legs, dtype=np.float64)
        for idx in range(num_legs):
            if self._rebalancer.ctx.legs[idx].stop_close_order_id is not None:
                skip_leg[idx] = True
            if bool(skip_leg[idx]):
                continue
            if bool(force_flatten[idx]):
                eff_weights[idx] = 0.0
                continue
            eff_weights[idx] = self._rebalancer.resolve_effective_weight(
                leg_idx=idx,
                raw_weight=float(raw_weights[idx]),
                ts_event=ts_event,
            )

        # Apply DriftMode filter with hybrid relative band and always_close_zero override
        deltas = np.abs(eff_weights - actual_weights)
        rebal_mask = np.zeros(num_legs, dtype=np.bool_)
        zero_close_mask = np.zeros(num_legs, dtype=np.bool_)
        if w_spec.always_close_zero:
            for idx in range(num_legs):
                if (
                    not bool(skip_leg[idx])
                    and abs(float(eff_weights[idx])) <= 1e-12
                    and abs(float(actual_weights[idx])) > 1e-12
                ):
                    zero_close_mask[idx] = True

        match w_spec.drift_mode:
            case DriftMode.PER_LEG:
                for idx in range(num_legs):
                    if bool(skip_leg[idx]):
                        continue
                    if bool(force_flatten[idx]) or bool(zero_close_mask[idx]):
                        rebal_mask[idx] = True
                        continue
                    leg_thresh = max(
                        w_spec.drift,
                        w_spec.rel_drift * abs(float(eff_weights[idx])),
                    )
                    if deltas[idx] >= leg_thresh and deltas[idx] > 1e-12:
                        rebal_mask[idx] = True
            case DriftMode.BASKET_MAX:
                triggered = False
                for idx in range(num_legs):
                    if bool(skip_leg[idx]):
                        continue
                    leg_thresh = max(
                        w_spec.drift,
                        w_spec.rel_drift * abs(float(eff_weights[idx])),
                    )
                    if deltas[idx] >= leg_thresh and deltas[idx] > 1e-12:
                        triggered = True
                        break
                if triggered:
                    rebal_mask[:] = ~skip_leg
                else:
                    rebal_mask[:] = (~skip_leg) & (force_flatten | zero_close_mask)
            case DriftMode.BASKET_L1:
                l1_d = sum(float(deltas[i]) for i in range(num_legs) if not bool(skip_leg[i]))
                l1_tgt = sum(
                    abs(float(eff_weights[i])) for i in range(num_legs) if not bool(skip_leg[i])
                )
                l1_thresh = max(w_spec.drift, w_spec.rel_drift * l1_tgt)
                if l1_d >= l1_thresh and l1_d > 1e-12:
                    rebal_mask[:] = ~skip_leg
                else:
                    rebal_mask[:] = (~skip_leg) & (force_flatten | zero_close_mask)

        if not bool(np.any(rebal_mask)):
            return

        # Partition into Phase 1 (reduce_only=True closes/trims) and Phase 2 (increases/opens)
        p1_orders: list[tuple[int, Any]] = []
        p2_targets: list[tuple[int, float]] = []

        for idx in range(num_legs):
            if not bool(rebal_mask[idx]):
                continue
            iid = self._tradable_inst_ids[idx]
            inst = self.cache.instrument(iid)
            px = float(mark_prices[idx])
            if inst is None or not math.isfinite(px) or px <= 0.0:
                continue

            cur_qty = float(signed_qtys[idx])
            w_tgt = float(eff_weights[idx])
            w_act = float(actual_weights[idx])
            unit_not = _unit_notional(inst, px)

            # Case A: Target is flat -> full reduce_only close in Phase 1
            if abs(w_tgt) <= 1e-12:
                if abs(cur_qty) > 1e-12:
                    _, qty_obj = _quantize_qty_down(inst, abs(cur_qty))
                    if qty_obj is not None:
                        side = OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY
                        ord_p1 = self.order_factory.market(
                            instrument_id=iid,
                            order_side=side,
                            quantity=qty_obj,
                            reduce_only=True,
                        )
                        p1_orders.append((idx, ord_p1))
                continue

            # Case B: Sign flip -> close existing side to 0 in Phase 1, open new side in Phase 2
            if abs(cur_qty) > 1e-12 and (cur_qty * w_tgt < 0.0):
                _, close_qty_obj = _quantize_qty_down(inst, abs(cur_qty))
                if close_qty_obj is not None:
                    close_side = OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY
                    ord_p1 = self.order_factory.market(
                        instrument_id=iid,
                        order_side=close_side,
                        quantity=close_qty_obj,
                        reduce_only=True,
                    )
                    p1_orders.append((idx, ord_p1))
                p2_targets.append((idx, w_tgt))
                continue

            # Case C: Same direction exposure reduction -> Phase 1 reduce_only
            if abs(cur_qty) > 1e-12 and abs(w_tgt) < abs(w_act):
                tgt_abs_qty, _ = _quantize_qty_down(inst, (equity * abs(w_tgt)) / unit_not)
                trim_raw = abs(cur_qty) - tgt_abs_qty
                trim_f, trim_obj = _quantize_qty_down(inst, trim_raw)
                if trim_obj is None or not _meets_min_limits(inst, trim_f, px):
                    self._diagnostics["dust_skips"] += 1
                    continue
                trim_side = OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY
                ord_p1 = self.order_factory.market(
                    instrument_id=iid,
                    order_side=trim_side,
                    quantity=trim_obj,
                    reduce_only=True,
                )
                p1_orders.append((idx, ord_p1))
                continue

            # Case D: Pure exposure increase / new entry -> Phase 2
            p2_targets.append((idx, w_tgt))

        if not p1_orders and not p2_targets:
            return

        if p1_orders:
            p1_cids = {ord_obj.client_order_id for _, ord_obj in p1_orders}
            alert_name: str | None = None
            if self._rebalance_timeout_ns > 0:
                alert_name = f"naughty_rebal_timeout_{ts_event}"
                if alert_name in self.clock.timer_names():
                    self.clock.cancel_timer(alert_name)
                self.clock.set_time_alert_ns(
                    alert_name,
                    int(self.clock.timestamp_ns()) + self._rebalance_timeout_ns,
                    self._on_rebalance_timeout_alert,
                )

            self._rebalancer.start_phase1(
                ts_event=ts_event,
                p1_ids=p1_cids,
                p2_targets=p2_targets,
                alert_name=alert_name,
            )
            self._diagnostics["rebalances"] += 1

            self._rebalancer.ctx.dispatching_batch = True
            for leg_i, ord_obj in p1_orders:
                self._rebalancer.ctx.legs[leg_i].rebalance_px = float(mark_prices[leg_i])
                self.submit_order(ord_obj)
            self._rebalancer.ctx.dispatching_batch = False

            if not self._rebalancer.ctx.pending_p1_ids:
                self._cancel_rebalance_timeout_timer()
                self._execute_phase2_increases()
        else:
            self._rebalancer.start_phase2_direct(ts_event=ts_event, p2_targets=p2_targets)
            submitted_any = self._execute_phase2_increases()
            if submitted_any:
                self._diagnostics["rebalances"] += 1

    def _cancel_rebalance_timeout_timer(self) -> None:
        tname = self._rebalancer.ctx.timeout_alert_name
        if tname is not None:
            if tname in self.clock.timer_names():
                self.clock.cancel_timer(tname)
            self._rebalancer.ctx.timeout_alert_name = None

    def _execute_phase2_increases(self) -> bool:
        """Size and submit Phase 2 increase orders against realized post-Phase-1 equity."""
        ctx = self._rebalancer.ctx
        ctx.phase = RebalancePhase.PHASE2_INCREASING
        targets = list(ctx.pending_p2_targets)
        ctx.pending_p2_targets.clear()

        if not targets:
            ctx.phase = RebalancePhase.IDLE
            return False

        realized_eq = self._compute_portfolio_equity()
        if realized_eq <= 0.0:
            ctx.phase = RebalancePhase.IDLE
            return False

        p2_orders: list[tuple[int, float, Any]] = []
        for leg_i, w_tgt in targets:
            iid = self._tradable_inst_ids[leg_i]
            inst = self.cache.instrument(iid)
            px = self._latest_mark_price(leg_i)
            if inst is None or not math.isfinite(px) or px <= 0.0:
                continue

            unit_not = _unit_notional(inst, px)
            cur_qty = float(self.portfolio.net_position(iid))
            desired_signed_qty = (realized_eq * w_tgt) / unit_not
            delta_signed = desired_signed_qty - cur_qty
            # Phase 2 strictly increases magnitude in the direction of w_tgt
            if delta_signed * w_tgt <= 0.0:
                continue

            inc_f, inc_obj = _quantize_qty_down(inst, abs(delta_signed))
            if inc_obj is None or not _meets_min_limits(inst, inc_f, px):
                self._diagnostics["dust_skips"] += 1
                continue

            side = OrderSide.BUY if delta_signed > 0.0 else OrderSide.SELL
            ord_p2 = self.order_factory.market(
                instrument_id=iid,
                order_side=side,
                quantity=inc_obj,
                reduce_only=False,
            )
            p2_orders.append((leg_i, px, ord_p2))

        if not p2_orders:
            ctx.phase = RebalancePhase.IDLE
            return False

        ctx.pending_p2_ids = {ord_obj.client_order_id for _, _, ord_obj in p2_orders}
        ctx.dispatching_batch = True
        for leg_i, px, ord_obj in p2_orders:
            ctx.legs[leg_i].rebalance_px = px
            self.submit_order(ord_obj)
        ctx.dispatching_batch = False

        if not ctx.pending_p2_ids:
            ctx.phase = RebalancePhase.IDLE
        return True

    def _check_mode_b_emergency_stops(self, ts_event: int) -> None:
        sl_spec = self._spec.stop_loss_spec
        if sl_spec is None:
            return
        base_active = self._tape.step_active[self._tape.base_tf_idx]

        for idx, iid in enumerate(self._tradable_inst_ids):
            if not bool(base_active[idx]):
                continue
            leg_ctx = self._rebalancer.ctx.legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                continue

            net_qty = float(self.portfolio.net_position(iid))
            if abs(net_qty) <= 1e-12:
                continue

            close_px = self._latest_mark_price(idx)
            if not math.isfinite(close_px) or close_px <= 0.0:
                continue

            match sl_spec.ref:
                case StopRef.REBALANCE_PX:
                    ref_px = leg_ctx.rebalance_px
                    if not math.isfinite(ref_px) or ref_px <= 0.0:
                        open_pos = self.cache.positions_open(
                            instrument_id=iid, strategy_id=self.strategy_id
                        )
                        ref_px = float(open_pos[0].avg_px_open) if open_pos else math.nan
                case StopRef.AVG_ENTRY:
                    open_pos = self.cache.positions_open(
                        instrument_id=iid, strategy_id=self.strategy_id
                    )
                    ref_px = float(open_pos[0].avg_px_open) if open_pos else leg_ctx.rebalance_px

            sl_val = self._read_float_signal(self._plan.stop_loss_slot, idx)
            if not (
                math.isfinite(ref_px) and ref_px > 0.0 and math.isfinite(sl_val) and sl_val > 0.0
            ):
                continue

            match sl_spec.rule.kind:
                case PriceRuleKind.PCT:
                    breached = (
                        close_px <= ref_px * (1.0 - sl_val)
                        if net_qty > 0.0
                        else close_px >= ref_px * (1.0 + sl_val)
                    )
                case PriceRuleKind.OFFSET:
                    breached = (
                        close_px <= ref_px - sl_val
                        if net_qty > 0.0
                        else close_px >= ref_px + sl_val
                    )
                case PriceRuleKind.AT:
                    breached = False

            if not breached:
                continue

            inst = self.cache.instrument(iid)
            if inst is None:
                continue
            self.cancel_all_orders(iid)
            _, close_qty_obj = _quantize_qty_down(inst, abs(net_qty))
            if close_qty_obj is None:
                continue
            close_side = OrderSide.SELL if net_qty > 0.0 else OrderSide.BUY
            stop_ord = self.order_factory.market(
                instrument_id=iid,
                order_side=close_side,
                quantity=close_qty_obj,
                reduce_only=True,
            )
            pos_sign = 1 if net_qty > 0.0 else -1
            self._diagnostics["stop_hits"] += 1
            self._rebalancer.trigger_leg_stop(
                leg_idx=idx,
                position_sign=pos_sign,
                ts_event=ts_event,
                close_order_id=stop_ord.client_order_id,
            )
            self.submit_order(stop_ord)

    # --- Nautilus Order & Position Event Callbacks ---

    def on_order_filled(self, event: OrderFilled) -> None:
        cid = event.client_order_id
        match self._plan.mode:
            case StrategyMode.MODE_A:
                idx = self._order_to_tradable_idx.get(cid)
                if idx is None:
                    idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
                if idx is None:
                    return
                lfsm = self._lifecycles[idx]
                ctx = lfsm.ctx

                if cid == ctx.entry_order_id:
                    ord_obj = self.cache.order(cid)
                    leaves = float(ord_obj.leaves_qty.as_double()) if ord_obj is not None else 0.0
                    lfsm.on_entry_fill(
                        fill_qty=float(event.last_qty.as_double()),
                        fill_px=float(event.last_px.as_double()),
                        leaves_qty=leaves,
                        ts_event=int(event.ts_event),
                    )
                    is_market_sweep = (
                        ord_obj is not None
                        and ord_obj.order_type is OrderType.MARKET
                        and leaves > 1e-12
                    )
                    if not is_market_sweep:
                        self._spawn_or_resize_fill_protection(idx)
                elif cid == ctx.sl_order_id:
                    ord_obj = self.cache.order(cid)
                    if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= 1e-12:
                        self._diagnostics["stop_hits"] += 1
                        ctx.sl_order_id = None
                        self._safe_cancel_order(ctx.trail_order_id)
                elif cid == ctx.tp_order_id:
                    ord_obj = self.cache.order(cid)
                    if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= 1e-12:
                        self._diagnostics["tp_hits"] += 1
                        ctx.tp_order_id = None
                        self._safe_cancel_order(ctx.trail_order_id)
                elif cid == ctx.trail_order_id:
                    ord_obj = self.cache.order(cid)
                    if ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= 1e-12:
                        self._diagnostics["trail_hits"] += 1
                        ctx.trail_order_id = None
                        self._safe_cancel_order(ctx.sl_order_id)
                        self._safe_cancel_order(ctx.tp_order_id)

            case StrategyMode.MODE_B:
                ord_obj = self.cache.order(cid)
                if (
                    ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= 1e-12
                ) and self._rebalancer.on_order_terminal(cid):
                    self._cancel_rebalance_timeout_timer()
                    self._execute_phase2_increases()

    def _handle_terminal_nonfill_order(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        match self._plan.mode:
            case StrategyMode.MODE_A:
                idx = self._order_to_tradable_idx.get(cid)
                if idx is None:
                    idx = self._inst_id_to_tradable_idx.get(inst_id)
                if idx is None:
                    return
                lfsm = self._lifecycles[idx]
                iid = self._tradable_inst_ids[idx]
                sl_cid = lfsm.ctx.sl_order_id
                tp_cid = lfsm.ctx.tp_order_id
                is_flat = abs(float(self.portfolio.net_position(iid))) <= 1e-12
                outcome = lfsm.on_order_terminated_unfilled(cid, is_position_flat=is_flat)
                match outcome:
                    case UnfilledTerminationOutcome.NONE:
                        pass
                    case UnfilledTerminationOutcome.CANCEL_BRACKET_CHILDREN:
                        self._safe_cancel_order(sl_cid)
                        self._safe_cancel_order(tp_cid)
                    case (
                        UnfilledTerminationOutcome.RESIZE_PARTIAL_PROTECTION
                        | UnfilledTerminationOutcome.RECOVER_OPEN_POSITION
                    ):
                        self._spawn_or_resize_fill_protection(idx)
                    case UnfilledTerminationOutcome.RECOVER_FLAT_POSITION:
                        reverse_side = lfsm.on_position_flat()
                        if reverse_side is not None:
                            self._submit_mode_a_entry(
                                idx=idx,
                                side=reverse_side,
                                ts_event=int(self.clock.timestamp_ns()),
                            )

            case StrategyMode.MODE_B:
                if self._rebalancer.on_order_terminal(cid):
                    self._cancel_rebalance_timeout_timer()
                    self._execute_phase2_increases()

    def on_order_accepted(self, event: OrderAccepted) -> None:
        if self._plan.mode is not StrategyMode.MODE_A:
            return
        cid = event.client_order_id
        idx = self._order_to_tradable_idx.get(cid)
        if idx is None:
            return
        ctx = self._lifecycles[idx].ctx
        if ctx.state is LifecycleState.OPEN_PROTECTED and cid in (
            ctx.sl_order_id,
            ctx.tp_order_id,
            ctx.trail_order_id,
        ):
            ord_obj = self.cache.order(cid)
            qty_mismatch = (
                ord_obj is not None
                and abs(float(ord_obj.quantity.as_double()) - ctx.filled_qty) > 1e-12
            )
            if abs(ctx.filled_qty - ctx.protected_qty) > 1e-12 or qty_mismatch:
                self._spawn_or_resize_fill_protection(idx)

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_denied(self, event: OrderDenied) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_expired(self, event: OrderExpired) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_position_opened(self, event: PositionOpened) -> None:
        if self._plan.mode is StrategyMode.MODE_B:
            idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
            if idx is not None and not math.isfinite(self._rebalancer.ctx.legs[idx].rebalance_px):
                self._rebalancer.ctx.legs[idx].rebalance_px = float(event.avg_px_open)

    def on_position_changed(self, event: PositionChanged) -> None:
        if self._plan.mode is StrategyMode.MODE_A:
            idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
            if idx is not None:
                self._lifecycles[idx].ctx.avg_entry_px = float(event.avg_px_open)

    def on_position_closed(self, event: PositionClosed) -> None:
        if self._plan.mode is not StrategyMode.MODE_A:
            return
        idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
        if idx is None:
            return
        if abs(float(self.portfolio.net_position(event.instrument_id))) > 1e-12:
            return

        lfsm = self._lifecycles[idx]
        for cid in (
            lfsm.ctx.entry_order_id,
            lfsm.ctx.sl_order_id,
            lfsm.ctx.tp_order_id,
            lfsm.ctx.trail_order_id,
        ):
            self._safe_cancel_order(cid)

        reverse_side = lfsm.on_position_flat()
        if reverse_side is not None:
            self._submit_mode_a_entry(
                idx=idx,
                side=reverse_side,
                ts_event=int(event.ts_event),
            )


def compile_strategy(
    strategy: Strategy,
    *,
    instruments: InstrumentsInput,
    timeframe: str,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    strategy_id: str | None = None,
    is_live: bool | None = None,
    reference_only: Sequence[str] = (),
) -> NaughtyStrategy:
    """Compile an immutable ``Strategy`` into a native ``NaughtyStrategy``."""
    if not isinstance(strategy, Strategy):
        raise InvalidExprError(
            f"compile_strategy() expects a Strategy instance, got {type(strategy).__name__!r}."
        )
    if missing_bar not in ("ffill", "skip"):
        raise InvalidExprError(f"missing_bar must be 'ffill' or 'skip', got {missing_bar!r}.")
    if ffill_limit is not None and (
        isinstance(ffill_limit, bool) or not isinstance(ffill_limit, int) or ffill_limit < 0
    ):
        raise InvalidExprError(
            f"ffill_limit must be a non-negative integer or None, got {ffill_limit!r}."
        )
    if isinstance(sync_grace_ms, bool) or not isinstance(sync_grace_ms, int) or sync_grace_ms < 0:
        raise InvalidExprError(
            f"sync_grace_ms must be a non-negative integer, got {sync_grace_ms!r}."
        )
    if (
        isinstance(rebalance_timeout_ms, bool)
        or not isinstance(rebalance_timeout_ms, int)
        or rebalance_timeout_ms < 0
    ):
        raise InvalidExprError(
            f"rebalance_timeout_ms must be a non-negative integer, got {rebalance_timeout_ms!r}."
        )
    if is_live is not None and not isinstance(is_live, bool):
        raise InvalidExprError(f"is_live must be bool | None, got {is_live!r}.")

    plan = strategy.inspect(
        timeframe=timeframe,
        instruments=instruments,
        reference_only=reference_only,
    )
    oms_type = OmsType.NETTING
    resolved_sid: StrategyId | None = None
    if strategy_id is not None:
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise InvalidExprError(f"strategy_id must be a non-empty string, got {strategy_id!r}.")
        sid_str = strategy_id if "-" in strategy_id else f"{strategy_id}-001"
        resolved_sid = StrategyId(sid_str)

    cfg = NaughtyStrategyConfig(
        timeframe=timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        is_live=is_live,
        strategy_id=resolved_sid,
        oms_type=oms_type,
        manage_contingent_orders=False,
        manage_gtd_expiry=False,
    )
    return NaughtyStrategy(config=cfg, strategy_spec=strategy, plan=plan)


__all__ = [
    "BarFreshness",
    "BarrierContext",
    "BarrierFSM",
    "BarrierPhase",
    "CompiledSubTape",
    "CompiledTape",
    "FlushBatch",
    "FrozenRiskSpec",
    "LegStopContext",
    "LifecycleActionKind",
    "LifecycleContext",
    "LifecycleFSM",
    "LifecycleState",
    "LifecycleStepDecision",
    "NaughtyStrategy",
    "NaughtyStrategyConfig",
    "RebalancePhase",
    "RebalancerContext",
    "RebalancerFSM",
    "StopCooldownState",
    "UnfilledTerminationOutcome",
    "compile_strategy",
]
