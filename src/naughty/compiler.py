"""Strategy compiler mapping declarative Strategy ASTs to NautilusTrader v2."""

from __future__ import annotations

import json
import math
from array import array
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from enum import Enum
from math import isfinite as _isfinite
from math import isnan as _isnan
from math import nan as _NAN
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, Self

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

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

import naughty.cs as _cs_mod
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
    RollingOp,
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


def _resolve_price_rule(
    rule_kind: PriceRuleKind,
    val: float,
    side: OrderSide,
    anchor_px: float,
    *,
    favorable: bool,
    strict_side: bool,
) -> float:
    if not math.isfinite(val) or not math.isfinite(anchor_px) or anchor_px <= 0.0:
        return math.nan
    sign = 1.0 if (side is OrderSide.BUY) == favorable else -1.0
    match rule_kind:
        case PriceRuleKind.AT:
            px = val
        case PriceRuleKind.OFFSET:
            if val <= 0.0:
                return math.nan
            px = anchor_px + sign * val
        case PriceRuleKind.PCT:
            if val <= 0.0:
                return math.nan
            px = anchor_px * (1.0 + sign * val)
    if not math.isfinite(px) or px <= 0.0:
        return math.nan
    if strict_side and ((sign > 0.0 and px <= anchor_px) or (sign < 0.0 and px >= anchor_px)):
        return math.nan
    return px


def _resolve_target_price_unrestricted(
    rule_kind: PriceRuleKind,
    val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    """Resolve target price allowing dynamic AT prices that have crossed entry."""
    return _resolve_price_rule(rule_kind, val, side, anchor_px, favorable=True, strict_side=False)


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


def _parse_cid(val: object) -> ClientOrderId | None:
    return ClientOrderId(str(val)) if isinstance(val, str) and val else None


def _fmt_cid(cid: ClientOrderId | None) -> str | None:
    return str(cid) if cid else None


def _cancel_timer_if_active(clock: Clock, name: str | None) -> None:
    if name is not None and name in clock.timer_names():
        clock.cancel_timer(name)


def _bar_snapshot_from_row(ohlcv_tf: np.ndarray, sym_i: int, *, is_ffilled: bool) -> BarSnapshot:
    row = ohlcv_tf[sym_i]
    return BarSnapshot(
        open=float(row[0]),
        high=float(row[1]),
        low=float(row[2]),
        close=float(row[3]),
        volume=float(row[4]),
        is_ffilled=is_ffilled,
    )


@dataclass(frozen=True, slots=True)
class _InstMeta:
    """Cached immutable instrument metadata eliminating per-bar getattr/Decimal churn."""

    inst: Any
    multiplier: float
    is_inverse: bool
    size_inc_dec: Decimal
    size_precision: int
    is_pow10_size_inc: bool
    min_qty: float
    has_min_qty: bool
    min_notional: float
    has_min_notional: bool


@dataclass(frozen=True, slots=True)
class _VenueEquityMeta:
    """Cached immutable per-venue settlement currency & account-type metadata."""

    venue: Venue
    quote_ccy: Currency
    quote_prec: int
    is_cash_account: bool
    fast_linear_unreal: bool


def _build_inst_meta(inst: Any) -> _InstMeta:
    mult = _instrument_multiplier(inst)
    is_inv = bool(getattr(inst, "is_inverse", False))
    s_prec = int(getattr(inst, "size_precision", 6))
    size_inc_obj = getattr(inst, "size_increment", None)
    inc_dec = Decimal(str(size_inc_obj)) if size_inc_obj is not None else (Decimal(10) ** (-s_prec))
    if inc_dec <= 0:
        inc_dec = Decimal("0.000001")
    is_pow10_size = inc_dec == (Decimal(10) ** (-s_prec))
    min_qty_obj = getattr(inst, "min_quantity", None)
    has_min_qty = min_qty_obj is not None
    min_qty_f = float(min_qty_obj.as_double()) if has_min_qty else 0.0
    min_not_obj = getattr(inst, "min_notional", None)
    has_min_not = min_not_obj is not None
    min_not_f = float(min_not_obj.as_double()) if has_min_not else 0.0
    return _InstMeta(
        inst=inst,
        multiplier=mult,
        is_inverse=is_inv,
        size_inc_dec=inc_dec,
        size_precision=s_prec,
        is_pow10_size_inc=is_pow10_size,
        min_qty=min_qty_f,
        has_min_qty=has_min_qty,
        min_notional=min_not_f,
        has_min_notional=has_min_not,
    )


def _unit_notional_fast(meta: _InstMeta, price: float) -> float:
    if not _isfinite(price) or price <= 0.0:
        return _NAN
    if meta.is_inverse:
        return meta.multiplier / price
    return price * meta.multiplier


def _quantize_qty_down_fast(meta: _InstMeta, raw_qty: float) -> tuple[float, Quantity | None]:
    if not _isfinite(raw_qty) or raw_qty <= 0.0:
        return 0.0, None
    inc_dec = meta.size_inc_dec
    raw_dec = Decimal(f"{raw_qty:.12f}")
    steps = (raw_dec / inc_dec).to_integral_value(rounding=ROUND_DOWN)
    floored_dec = steps * inc_dec
    if floored_dec <= 0:
        return 0.0, None
    if meta.is_pow10_size_inc:
        qty_f = float(floored_dec)
        if qty_f <= 0.0:
            return 0.0, None
        return qty_f, Quantity(qty_f, meta.size_precision)
    qty_obj = meta.inst.make_qty(floored_dec)
    qty_f = float(qty_obj.as_double())
    if qty_f <= 0.0:
        return 0.0, None
    return qty_f, qty_obj


def _meets_min_limits_fast(meta: _InstMeta, qty_f: float, ref_price: float) -> bool:
    if qty_f <= 0.0 or not _isfinite(ref_price) or ref_price <= 0.0:
        return False
    if meta.has_min_qty and qty_f + 1e-12 < meta.min_qty:
        return False
    if meta.has_min_notional:
        notional = qty_f * (
            (meta.multiplier / ref_price) if meta.is_inverse else (ref_price * meta.multiplier)
        )
        if notional + 1e-9 < meta.min_notional:
            return False
    return True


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
    if rule_kind is PriceRuleKind.AT:
        return rule_val
    if rule_val < 0.0:
        return math.nan
    sign = -1.0 if (kind is OrderKind.LIMIT) == (side is OrderSide.BUY) else 1.0
    if rule_kind is PriceRuleKind.OFFSET:
        return close_px + sign * rule_val
    return close_px * (1.0 + sign * rule_val)


def _compute_sl_price(
    rule_kind: PriceRuleKind,
    frozen_val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    return _resolve_price_rule(
        rule_kind, frozen_val, side, anchor_px, favorable=False, strict_side=True
    )


def _compute_tp_price(
    rule_kind: PriceRuleKind,
    frozen_val: float,
    side: OrderSide,
    anchor_px: float,
) -> float:
    return _resolve_price_rule(
        rule_kind, frozen_val, side, anchor_px, favorable=True, strict_side=True
    )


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


def _write_slot(buf: np.ndarray, slot_id: int, idx: int, val: Any, is_vec: bool) -> None:
    if is_vec:
        buf[slot_id, idx] = val
    else:
        buf[slot_id, :] = val


@dataclass(slots=True)
class _LiteralExec:
    slot_id: int
    value: float | bool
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
            bbuf[self.slot_id, :] = self.value
        else:
            fbuf[self.slot_id, :] = self.value

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.is_bool:
            bbuf[self.slot_id, :] = self.value
        else:
            fbuf[self.slot_id, :] = self.value


@dataclass(slots=True)
class _BarFieldExec:
    slot_id: int
    col_idx: int
    num_tradable: int
    sym_idx: int | None = None

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, step_active_tf
        if self.sym_idx is not None:
            fbuf[self.slot_id, :] = float(ohlcv_tf[self.sym_idx, self.col_idx])
        else:
            fbuf[self.slot_id, : self.num_tradable] = ohlcv_tf[: self.num_tradable, self.col_idx]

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
        if self.is_vec and self.width > 1:
            w = self.width
            match self.op:
                case UnaryOp.NEG:
                    fbuf[sid, :w] = -fbuf[src, :w]
                case UnaryOp.ABS:
                    fbuf[sid, :w] = np.abs(fbuf[src, :w])
                case UnaryOp.LOG:
                    arr = fbuf[src, :w]
                    fbuf[sid, :w] = np.where(arr > 0.0, np.log(arr), np.nan)
                case UnaryOp.NOT:
                    bbuf[sid, :w] = ~bbuf[src, :w]
                case UnaryOp.AS_FLOAT:
                    fbuf[sid, :w] = np.where(bbuf[src, :w], 1.0, 0.0)
        elif self.width == 1:
            match self.op:
                case UnaryOp.NEG:
                    fbuf[sid, 0] = -float(fbuf[src, 0])
                case UnaryOp.ABS:
                    fbuf[sid, 0] = abs(float(fbuf[src, 0]))
                case UnaryOp.LOG:
                    x = float(fbuf[src, 0])
                    fbuf[sid, 0] = math.log(x) if (_isfinite(x) and x > 0.0) else _NAN
                case UnaryOp.NOT:
                    bbuf[sid, 0] = not bool(bbuf[src, 0])
                case UnaryOp.AS_FLOAT:
                    fbuf[sid, 0] = 1.0 if bool(bbuf[src, 0]) else 0.0
        else:
            match self.op:
                case UnaryOp.NEG:
                    fbuf[sid, :] = -float(fbuf[src, 0])
                case UnaryOp.ABS:
                    fbuf[sid, :] = abs(float(fbuf[src, 0]))
                case UnaryOp.LOG:
                    x = float(fbuf[src, 0])
                    fbuf[sid, :] = math.log(x) if (_isfinite(x) and x > 0.0) else _NAN
                case UnaryOp.NOT:
                    bbuf[sid, :] = not bool(bbuf[src, 0])
                case UnaryOp.AS_FLOAT:
                    fbuf[sid, :] = 1.0 if bool(bbuf[src, 0]) else 0.0

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.op is UnaryOp.NOT:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = _NAN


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
        if self.is_vec and self.width > 1:
            w = self.width
            if self.left_dtype is ExprDType.BOOL:
                lb, rb = bbuf[ls, :w], bbuf[rs, :w]
                match self.op:
                    case BinaryOp.EQ:
                        bbuf[sid, :w] = lb == rb
                    case BinaryOp.NE:
                        bbuf[sid, :w] = lb != rb
                    case BinaryOp.AND:
                        bbuf[sid, :w] = lb & rb
                    case BinaryOp.OR:
                        bbuf[sid, :w] = lb | rb
                return
            la, ra = fbuf[ls, :w], fbuf[rs, :w]
            match self.op:
                case BinaryOp.ADD:
                    fbuf[sid, :w] = la + ra
                case BinaryOp.SUB:
                    fbuf[sid, :w] = la - ra
                case BinaryOp.MUL:
                    fbuf[sid, :w] = la * ra
                case BinaryOp.DIV:
                    raw = np.where(ra != 0.0, la / ra, np.nan)
                    fbuf[sid, :w] = np.where(np.isfinite(raw), raw, np.nan)
                case BinaryOp.POW:
                    raw = np.power(la, ra)
                    fbuf[sid, :w] = np.where(np.isfinite(raw), raw, np.nan)
                case BinaryOp.LT:
                    bbuf[sid, :w] = la < ra
                case BinaryOp.LE:
                    bbuf[sid, :w] = la <= ra
                case BinaryOp.GT:
                    bbuf[sid, :w] = la > ra
                case BinaryOp.GE:
                    bbuf[sid, :w] = la >= ra
                case BinaryOp.EQ:
                    bbuf[sid, :w] = la == ra
                case BinaryOp.NE:
                    bbuf[sid, :w] = np.isfinite(la) & np.isfinite(ra) & (la != ra)
        elif self.width == 1:
            if self.left_dtype is ExprDType.BOOL:
                lb_s, rb_s = bool(bbuf[ls, 0]), bool(bbuf[rs, 0])
                match self.op:
                    case BinaryOp.EQ:
                        bbuf[sid, 0] = lb_s is rb_s
                    case BinaryOp.NE:
                        bbuf[sid, 0] = lb_s is not rb_s
                    case BinaryOp.AND:
                        bbuf[sid, 0] = lb_s and rb_s
                    case BinaryOp.OR:
                        bbuf[sid, 0] = lb_s or rb_s
                return
            a, b = float(fbuf[ls, 0]), float(fbuf[rs, 0])
            match self.op:
                case BinaryOp.ADD:
                    fbuf[sid, 0] = a + b
                case BinaryOp.SUB:
                    fbuf[sid, 0] = a - b
                case BinaryOp.MUL:
                    fbuf[sid, 0] = a * b
                case BinaryOp.DIV:
                    if not (_isfinite(a) and _isfinite(b)) or b == 0.0:
                        fbuf[sid, 0] = _NAN
                    else:
                        res = a / b
                        fbuf[sid, 0] = res if _isfinite(res) else _NAN
                case BinaryOp.POW:
                    fbuf[sid, 0] = _safe_scalar_pow(a, b)
                case BinaryOp.LT:
                    bbuf[sid, 0] = a < b
                case BinaryOp.LE:
                    bbuf[sid, 0] = a <= b
                case BinaryOp.GT:
                    bbuf[sid, 0] = a > b
                case BinaryOp.GE:
                    bbuf[sid, 0] = a >= b
                case BinaryOp.EQ:
                    bbuf[sid, 0] = a == b
                case BinaryOp.NE:
                    bbuf[sid, 0] = _isfinite(a) and _isfinite(b) and (a != b)
        else:
            if self.left_dtype is ExprDType.BOOL:
                lb_s, rb_s = bool(bbuf[ls, 0]), bool(bbuf[rs, 0])
                match self.op:
                    case BinaryOp.EQ:
                        bbuf[sid, :] = lb_s is rb_s
                    case BinaryOp.NE:
                        bbuf[sid, :] = lb_s is not rb_s
                    case BinaryOp.AND:
                        bbuf[sid, :] = lb_s and rb_s
                    case BinaryOp.OR:
                        bbuf[sid, :] = lb_s or rb_s
                return
            a, b = float(fbuf[ls, 0]), float(fbuf[rs, 0])
            match self.op:
                case BinaryOp.ADD:
                    fbuf[sid, :] = a + b
                case BinaryOp.SUB:
                    fbuf[sid, :] = a - b
                case BinaryOp.MUL:
                    fbuf[sid, :] = a * b
                case BinaryOp.DIV:
                    if not (_isfinite(a) and _isfinite(b)) or b == 0.0:
                        fbuf[sid, :] = _NAN
                    else:
                        res = a / b
                        fbuf[sid, :] = res if _isfinite(res) else _NAN
                case BinaryOp.POW:
                    fbuf[sid, :] = _safe_scalar_pow(a, b)
                case BinaryOp.LT:
                    bbuf[sid, :] = a < b
                case BinaryOp.LE:
                    bbuf[sid, :] = a <= b
                case BinaryOp.GT:
                    bbuf[sid, :] = a > b
                case BinaryOp.GE:
                    bbuf[sid, :] = a >= b
                case BinaryOp.EQ:
                    bbuf[sid, :] = a == b
                case BinaryOp.NE:
                    bbuf[sid, :] = _isfinite(a) and _isfinite(b) and (a != b)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.op in (
            BinaryOp.ADD,
            BinaryOp.SUB,
            BinaryOp.MUL,
            BinaryOp.DIV,
            BinaryOp.POW,
        ):
            fbuf[self.slot_id, :] = _NAN
        else:
            bbuf[self.slot_id, :] = False


def _safe_scalar_pow(a: float, b: float) -> float:
    if not (_isfinite(a) and _isfinite(b)):
        return _NAN
    if a < 0.0 and not b.is_integer():
        return _NAN
    if a == 0.0 and b < 0.0:
        return _NAN
    try:
        res = math.pow(a, b)
    except OverflowError, ValueError:
        return _NAN
    return res if _isfinite(res) else _NAN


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
        if self.is_vec and self.width > 1:
            arr = fbuf[self.src_slot_id, : self.width]
            out = arr.copy()
            if self.lower is not None:
                out = np.where(np.isnan(out), np.nan, np.maximum(out, self.lower))
            if self.upper is not None:
                out = np.where(np.isnan(out), np.nan, np.minimum(out, self.upper))
            fbuf[self.slot_id, : self.width] = out
        else:
            val = float(fbuf[self.src_slot_id, 0])
            if _isnan(val):
                out_s = _NAN
            else:
                if self.lower is not None and val < self.lower:
                    val = self.lower
                if self.upper is not None and val > self.upper:
                    val = self.upper
                out_s = val
            if self.width == 1:
                fbuf[self.slot_id, 0] = out_s
            else:
                fbuf[self.slot_id, :] = out_s

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = _NAN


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
        if self.is_vec and self.width > 1:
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
            if self.width == 1:
                if self.is_bool:
                    bbuf[self.slot_id, 0] = bool(bbuf[chosen_sid, 0])
                else:
                    fbuf[self.slot_id, 0] = float(fbuf[chosen_sid, 0])
            elif self.is_bool:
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
                    _write_slot(bbuf, self.slot_id, idx, False, self.is_vec)
                else:
                    _write_slot(fbuf, self.slot_id, idx, math.nan, self.is_vec)
                continue

            if self.is_bool:
                curr_b = 1.0 if bool(bbuf[self.src_slot_id, idx]) else 0.0
                prev_b = buf.oldest() if buf.full else math.nan
                buf.push(curr_b)
                out_b = bool(prev_b == 1.0) if math.isfinite(prev_b) else False
                _write_slot(bbuf, self.slot_id, idx, out_b, self.is_vec)
            else:
                curr_f = float(fbuf[self.src_slot_id, idx])
                prev_f = buf.oldest() if buf.full else math.nan
                buf.push(curr_f)
                _write_slot(fbuf, self.slot_id, idx, prev_f, self.is_vec)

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
        for idx in range(self.prev_left.shape[0]):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                _write_slot(bbuf, self.slot_id, idx, False, self.is_vec)
                continue

            cl = float(fbuf[self.left_slot_id, idx])
            cr = float(fbuf[self.right_slot_id, idx])
            pl = float(self.prev_left[idx])
            pr = float(self.prev_right[idx])
            self.prev_left[idx] = cl
            self.prev_right[idx] = cr
            ok = math.isfinite(pl) and math.isfinite(pr) and math.isfinite(cl) and math.isfinite(cr)
            fired = (
                False
                if not ok
                else ((pl <= pr and cl > cr) if self.is_above else (pl >= pr and cl < cr))
            )
            _write_slot(bbuf, self.slot_id, idx, fired, self.is_vec)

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
        for idx in range(self.latches.shape[0]):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                _write_slot(bbuf, self.slot_id, idx, bool(self.latches[idx]), self.is_vec)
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
            _write_slot(bbuf, self.slot_id, idx, nxt, self.is_vec)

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
        for idx in range(self.last_fired.shape[0]):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                _write_slot(bbuf, self.slot_id, idx, False, self.is_vec)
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
            _write_slot(bbuf, self.slot_id, idx, emitted, self.is_vec)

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
class _NautilusScalarExec:
    slot_id: int
    input_slot_ids: tuple[int, ...]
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
        in_slots = self.input_slot_ids
        n_in = len(in_slots)
        sid = self.slot_id
        is_vec = self.is_vec
        sym_idx = self.sym_idx
        ref_indices = self.ref_indices
        simple_active = sym_idx is None and not ref_indices
        if n_in == 1:
            s0 = in_slots[0]
            for idx, ind in enumerate(self.indicators):
                out = _NAN
                active = (
                    (bool(step_active_tf[idx]) if is_vec else True)
                    if simple_active
                    else _lane_active(step_active_tf, idx, sym_idx, ref_indices, is_vec)
                )
                if active:
                    val = float(fbuf[s0, idx])
                    if _isfinite(val):
                        ind.update_raw(val)
                        if ind.initialized:
                            out = float(ind.value)
                if is_vec:
                    fbuf[sid, idx] = out
                else:
                    fbuf[sid, :] = out
        elif n_in == 3:
            s0, s1, s2 = in_slots
            for idx, ind in enumerate(self.indicators):
                out = _NAN
                active = (
                    (bool(step_active_tf[idx]) if is_vec else True)
                    if simple_active
                    else _lane_active(step_active_tf, idx, sym_idx, ref_indices, is_vec)
                )
                if active:
                    v0 = float(fbuf[s0, idx])
                    v1 = float(fbuf[s1, idx])
                    v2 = float(fbuf[s2, idx])
                    if _isfinite(v0) and _isfinite(v1) and _isfinite(v2):
                        ind.update_raw(v0, v1, v2)
                        if ind.initialized:
                            out = float(ind.value)
                if is_vec:
                    fbuf[sid, idx] = out
                else:
                    fbuf[sid, :] = out
        else:
            for idx, ind in enumerate(self.indicators):
                out = _NAN
                if _lane_active(step_active_tf, idx, sym_idx, ref_indices, is_vec):
                    vals = tuple(float(fbuf[s, idx]) for s in in_slots)
                    if all(_isfinite(v) for v in vals):
                        ind.update_raw(*vals)
                        if ind.initialized:
                            out = float(ind.value)
                if is_vec:
                    fbuf[sid, idx] = out
                else:
                    fbuf[sid, :] = out

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        fbuf[self.slot_id, :] = _NAN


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
            vals = tuple(float(fbuf[s, idx]) for s in self.child_slots)
            if not all(math.isfinite(v) for v in vals):
                self._write_nan(idx, fbuf)
                continue
            ind.update_raw(*vals)
            self.valid_counts[idx] += 1
            if not bool(ind.initialized) or int(self.valid_counts[idx]) < self.min_valid_bars:
                self._write_nan(idx, fbuf)
                continue
            match self.kind:
                case _MultiKind.BBANDS:
                    u, m, lo = float(ind.upper), float(ind.middle), float(ind.lower)
                    out_vals: tuple[float, ...] = (u, m, lo, compute_bbands_width(u, m, lo))
                case _MultiKind.MACD:
                    out_vals = (float(ind.value), float(ind.signal), float(ind.histogram))
                case _MultiKind.STOCH:
                    out_vals = (float(ind.value_k), float(ind.value_d))
                case _MultiKind.KELTNER | _MultiKind.DONCHIAN:
                    out_vals = (float(ind.middle), float(ind.upper), float(ind.lower))
            self._write_vals(idx, out_vals, fbuf)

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
                vals: tuple[float, float, float, float] = (
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                )
            else:
                vals = ev.update(float(fbuf[self.src_slot_id, idx]))
            for f_i, v in enumerate(vals):
                _write_slot(self.multi_buf, f_i, idx, v, self.is_vec)
            _write_slot(fbuf, self.slot_id, idx, vals[0], self.is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        self.multi_buf.fill(math.nan)
        fbuf[self.slot_id, :] = math.nan


@dataclass(slots=True)
class _StreamingExec:
    slot_id: int
    input_slot_ids: tuple[int, ...]
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    evaluators: tuple[Any, ...]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        in_slots = self.input_slot_ids
        n_in = len(in_slots)
        for idx, ev in enumerate(self.evaluators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                out = math.nan
            elif n_in == 1:
                out = ev.update(float(fbuf[in_slots[0], idx]))
            elif n_in == 2:
                out = ev.update(float(fbuf[in_slots[0], idx]), float(fbuf[in_slots[1], idx]))
            elif n_in == 3:
                out = ev.update(
                    float(fbuf[in_slots[0], idx]),
                    float(fbuf[in_slots[1], idx]),
                    float(fbuf[in_slots[2], idx]),
                )
            else:
                out = ev.update(*(float(fbuf[s, idx]) for s in in_slots))
            _write_slot(fbuf, self.slot_id, idx, out, self.is_vec)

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
    const_executors: tuple[_LiteralExec, ...] = ()
    needs_errstate: bool = False

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        if self.needs_errstate:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                for ex in self.executors:
                    ex.step(fbuf, bbuf, ohlcv_tf, step_active_tf)
        else:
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
    udf_execs: dict[int, _StreamingExec]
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
            for cex in sub.const_executors:
                cex.reset(self.fbuf, self.bbuf)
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
                    _write_slot(self.bbuf, sid, idx, b_val, ex.is_vec)

    def dump_cooldown_state(self) -> dict[str, dict[str, list[Any]]]:
        out: dict[str, dict[str, list[Any]]] = {}
        for sid, ex in self.cooldown_execs.items():
            lanes = ex.last_fired.shape[0]
            out[str(sid)] = {
                "step_counts": [int(v) for v in ex.step_counts.tolist()],
                "last_fired": [int(v) for v in ex.last_fired.tolist()],
                "outputs": [bool(self.bbuf[sid, idx]) for idx in range(lanes)],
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
            has_outputs = isinstance(out_raw, list) and len(out_raw) == lanes
            for idx in range(lanes):
                b_val = (
                    bool(out_raw[idx])
                    if has_outputs
                    else (
                        int(ex.last_fired[idx]) >= 0
                        and int(ex.last_fired[idx]) == int(ex.step_counts[idx]) - 1
                    )
                )
                _write_slot(self.bbuf, sid, idx, b_val, ex.is_vec)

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
                    _write_slot(self.fbuf, sid, idx, ev.value, ex.is_vec)


_SINGLE_PERIOD_NAUTILUS: Final[dict[type[Any], Any]] = {
    SmaExpr: SimpleMovingAverage,
    EmaExpr: ExponentialMovingAverage,
    RmaExpr: WilderMovingAverage,
    WmaExpr: WeightedMovingAverage,
    DemaExpr: DoubleExponentialMovingAverage,
    HmaExpr: HullMovingAverage,
    RsiExpr: RelativeStrengthIndex,
}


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
    udf_execs: dict[int, _StreamingExec],
) -> _SlotExecutor:
    sid = slot.slot_id
    expr = slot.expr
    is_vec = slot.is_per_symbol
    lanes = num_tradable if is_vec else 1
    sym_idx = sym_to_idx[slot.symbol_scope] if slot.symbol_scope is not None else None
    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))

    def _make_nautilus(factory: Callable[[], Any]) -> _NautilusScalarExec:
        return _NautilusScalarExec(
            slot_id=sid,
            input_slot_ids=slot.child_slots,
            is_vec=is_vec,
            sym_idx=sym_idx,
            ref_indices=ref_indices,
            indicators=tuple(factory() for _ in range(lanes)),
        )

    def _make_streaming(factory: Callable[[], Any]) -> _StreamingExec:
        return _StreamingExec(
            slot_id=sid,
            input_slot_ids=slot.child_slots,
            is_vec=is_vec,
            sym_idx=sym_idx,
            ref_indices=ref_indices,
            evaluators=tuple(factory() for _ in range(lanes)),
        )

    def _make_multi(
        kind: _MultiKind, n_fields: int, min_valid: int, factory: Callable[[], Any]
    ) -> _MultiOutputRootExec:
        mbuf = np.full((n_fields, width), math.nan, dtype=np.float64)
        multi_buffers[sid] = mbuf
        return _MultiOutputRootExec(
            slot_id=sid,
            kind=kind,
            child_slots=slot.child_slots,
            min_valid_bars=min_valid,
            is_vec=is_vec,
            sym_idx=sym_idx,
            ref_indices=ref_indices,
            indicators=tuple(factory() for _ in range(lanes)),
            valid_counts=np.zeros(lanes, dtype=np.int64),
            multi_buf=mbuf,
        )

    match expr:
        case (
            SmaExpr(period=p)
            | EmaExpr(period=p)
            | RmaExpr(period=p)
            | WmaExpr(period=p)
            | DemaExpr(period=p)
            | HmaExpr(period=p)
            | RsiExpr(period=p)
        ):
            naut_cls = _SINGLE_PERIOD_NAUTILUS[type(expr)]
            return _make_nautilus(lambda: naut_cls(p))

        case LiteralExpr(value=val, _dtype=dt):
            is_b = dt is ExprDType.BOOL
            return _LiteralExec(slot_id=sid, value=bool(val) if is_b else float(val), is_bool=is_b)

        case BarField(field=fname, symbol=sym):
            return _BarFieldExec(
                slot_id=sid,
                col_idx=_BAR_FIELD_COL[fname],
                num_tradable=num_tradable,
                sym_idx=sym_to_idx[sym] if sym is not None else None,
            )

        case StreamField(name=sname, symbol=sym):
            col = _BAR_FIELD_COL[sname] if sname in _BAR_FIELD_COL else aux_name_to_col[sname]
            return _BarFieldExec(
                slot_id=sid,
                col_idx=col,
                num_tradable=num_tradable,
                sym_idx=sym_to_idx[sym] if sym is not None else None,
            )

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
            return _WhenExec(
                slot_id=sid,
                branch_pairs=pairs,
                otherwise_slot_id=slot.child_slots[2 * n_b],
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

        case KamaExpr(period=p, fast_period=fp, slow_period=sp):
            return _make_nautilus(lambda: AdaptiveMovingAverage(p, fp, sp))

        case EwmaExpr(alpha=a, min_periods=mp):
            return _make_streaming(lambda: StreamingEwma(a, mp))

        case AtrExpr(period=p, method=m):
            ma_t = (
                MovingAverageType.Simple
                if m == "sma"
                else (MovingAverageType.Exponential if m == "ema" else MovingAverageType.Wilder)
            )
            return _make_nautilus(lambda: AverageTrueRange(p, ma_t))

        case AdxExpr(period=p):
            return _make_streaming(lambda: StreamingAdx(p))

        case BBandsNode(period=p, k=k, ddof=ddof, ma=ma_kind):
            if ddof == 0:
                bb_ma = (
                    MovingAverageType.Exponential if ma_kind == "ema" else MovingAverageType.Simple
                )
                return _make_multi(_MultiKind.BBANDS, 4, p, lambda: BollingerBands(p, k, bb_ma))
            mbuf = np.full((4, width), math.nan, dtype=np.float64)
            multi_buffers[sid] = mbuf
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
            return _make_multi(_MultiKind.KELTNER, 3, p, lambda: KeltnerChannel(p, m))

        case DonchianNode(period=p):
            return _make_multi(_MultiKind.DONCHIAN, 3, p, lambda: DonchianChannel(p))

        case MacdNode(fast=f, slow=s, signal=sig):
            return _make_multi(
                _MultiKind.MACD,
                3,
                s + sig - 1,
                lambda: MovingAverageConvergenceDivergence(f, s, sig),
            )

        case StochNode(period_k=pk, period_d=pd):
            return _make_multi(
                _MultiKind.STOCH,
                2,
                pk + pd - 1,
                lambda: Stochastics(pk, pd, 1, MovingAverageType.Simple, StochasticsDMethod.Ratio),
            )

        case OutputFieldExpr(root=root_node, field_name=fname):
            return _OutputFieldProjExec(
                slot_id=sid,
                field_idx=root_node.output_fields().index(fname),
                multi_buf=multi_buffers[slot.child_slots[0]],
            )

        case RetExpr() | RetVolExpr() | RollingStatExpr():
            return _make_streaming(lambda: StreamingRollingStats.from_expr(expr))

        case RollingBetaExpr():
            return _make_streaming(lambda: StreamingRollingBeta.from_expr(expr))

        case UdfExpr():
            u_exec = _make_streaming(lambda: StreamingUdf.from_expr(expr))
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
    udf_execs: dict[int, _StreamingExec] = {}
    execs_by_tf: dict[str, list[_SlotExecutor]] = {tf: [] for tf in plan.timeframes}
    consts_by_tf: dict[str, list[_LiteralExec]] = {tf: [] for tf in plan.timeframes}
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
        if isinstance(ex, _LiteralExec):
            consts_by_tf[tf_key].append(ex)
        else:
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
            const_executors=tuple(consts_by_tf[tf]),
            needs_errstate=(
                width > 1
                and any(
                    isinstance(e, (_UnaryExec, _BinaryExec, _ClipExec)) and e.is_vec
                    for e in execs_by_tf[tf]
                )
            ),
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
    present_tf_mask: int = -1


@dataclass(slots=True)
class BarrierContext:
    """Explicit mutable state context for ``BarrierFSM``."""

    phase: BarrierPhase = BarrierPhase.IDLE
    active_ts_event: int = -1
    last_flushed_ts_event: int = -1
    first_arrival_ns: int = 0
    alert_name: str | None = None
    expected_feeds: set[tuple[int, int]] | frozenset[tuple[int, int]] = field(default_factory=set)
    buffered_bars: dict[tuple[int, int], tuple[float, float, float, float, float]] = field(
        default_factory=dict
    )
    matched_expected: int = 0
    present_tf_mask: int = 0


class BarrierFSM:
    """Explicit ``match/case`` state machine coalescing coincident ``on_bar`` updates."""

    __slots__ = (
        "_base_expected",
        "_base_tf_idx",
        "_expected_by_mask",
        "_expected_counts",
        "_has_htf",
        "_incomplete_ts",
        "_is_live",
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
        self._sync_grace_ns = sync_grace_ms * 1_000_000
        self._is_live = is_live
        self._tf_sym_indices = (
            tf_sym_indices
            if tf_sym_indices is not None
            else tuple(tuple(range(num_symbols)) for _ in tf_ns)
        )
        self._has_htf = len(tf_ns) > 1
        self._base_expected: frozenset[tuple[int, int]] = frozenset()
        self._expected_by_mask: dict[int, frozenset[tuple[int, int]]] = {}
        self._incomplete_ts: frozenset[int] | None = None
        self._expected_counts: Mapping[int, int] | None = None
        self._rebuild_expected_caches()
        self.ctx = BarrierContext()
        self.late_bars = 0

    def _rebuild_expected_caches(self) -> None:
        self._base_expected = frozenset(
            (self._base_tf_idx, sym_i) for sym_i in self._tf_sym_indices[self._base_tf_idx]
        )
        self._expected_by_mask.clear()
        self._expected_by_mask[1 << self._base_tf_idx] = self._base_expected

    @property
    def is_live(self) -> bool:
        return self._is_live

    def set_live_mode(self, is_live: bool) -> None:
        self._is_live = is_live

    def set_tf_sym_indices(self, tf_sym_indices: tuple[tuple[int, ...], ...]) -> None:
        """Restrict expected barrier feeds (e.g. live mode excluding non-subscribed ref feeds)."""
        self._tf_sym_indices = tf_sym_indices
        self._rebuild_expected_caches()

    def set_incomplete_ts(self, incomplete_ts: frozenset[int] | None) -> None:
        """Hint exact backtest timestamps with missing feeds so complete steps skip Rust timers."""
        self._incomplete_ts = incomplete_ts

    def set_expected_counts(self, counts_by_ts: Mapping[int, int] | None) -> None:
        """Optional fallback hint for non-precomputed backtests."""
        self._expected_counts = counts_by_ts

    def _compute_expected_feeds(self, ts_event: int) -> frozenset[tuple[int, int]]:
        if not self._has_htf:
            return self._base_expected
        mask = 1 << self._base_tf_idx
        base_idx = self._base_tf_idx
        for tf_i, ns in enumerate(self._tf_ns):
            if tf_i != base_idx and _is_timeframe_boundary(ts_event, ns):
                mask |= 1 << tf_i
        cached = self._expected_by_mask.get(mask)
        if cached is not None:
            return cached
        expected = frozenset(
            (tf_i, sym_i)
            for tf_i in range(len(self._tf_ns))
            if (mask >> tf_i) & 1
            for sym_i in self._tf_sym_indices[tf_i]
        )
        self._expected_by_mask[mask] = expected
        return expected

    def _cancel_active_timer(self, clock: Clock) -> None:
        name = self.ctx.alert_name
        if name is not None:
            self.ctx.alert_name = None
            _cancel_timer_if_active(clock, name)

    def _can_skip_backtest_timer(self, ts_event: int, expected_len: int) -> bool:
        if self._is_live:
            return False
        inc = self._incomplete_ts
        if inc is not None:
            return ts_event not in inc
        counts = self._expected_counts
        if counts is not None and not self._has_htf:
            return counts.get(ts_event, 0) == expected_len
        return False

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
        ctx = self.ctx
        ctx.phase = BarrierPhase.COLLECTING
        ctx.active_ts_event = ts_event
        ctx.first_arrival_ns = now_ns
        expected = self._compute_expected_feeds(ts_event)
        ctx.expected_feeds = expected
        buf = ctx.buffered_bars
        buf.clear()
        key = (tf_idx, sym_idx)
        buf[key] = ohlcv
        ctx.present_tf_mask = 1 << tf_idx
        matched = 1 if key in expected else 0
        ctx.matched_expected = matched

        if matched == len(expected):
            return self._transition_to_flushed()

        if self._is_live and self._sync_grace_ns == 0:
            return self._transition_to_flushed()

        if self._can_skip_backtest_timer(ts_event, len(expected)):
            ctx.alert_name = None
            return None

        alert_name = f"naughty_flush_{ts_event}"
        alert_ns = now_ns + self._sync_grace_ns if self._is_live else max(ts_event + 1, now_ns + 1)
        if alert_name in clock.timer_names():
            clock.cancel_timer(alert_name)
        clock.set_time_alert_ns(alert_name, alert_ns, alert_cb)
        ctx.alert_name = alert_name
        return None

    def _transition_to_flushed(self) -> FlushBatch:
        ctx = self.ctx
        ts = ctx.active_ts_event
        batch = FlushBatch(
            ts_event=ts,
            bars=dict(ctx.buffered_bars),
            present_tf_mask=ctx.present_tf_mask,
        )
        ctx.buffered_bars.clear()
        ctx.expected_feeds = frozenset()
        ctx.matched_expected = 0
        ctx.present_tf_mask = 0
        ctx.last_flushed_ts_event = ts
        ctx.alert_name = None
        ctx.phase = BarrierPhase.FLUSHED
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
        ctx = self.ctx
        if ts_event <= ctx.last_flushed_ts_event:
            self.late_bars += 1
            return ()

        phase = ctx.phase
        if phase is BarrierPhase.IDLE or phase is BarrierPhase.FLUSHED:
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

        # BarrierPhase.COLLECTING
        if ts_event < ctx.active_ts_event:
            self.late_bars += 1
            return ()
        if ts_event > ctx.active_ts_event:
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

        key = (tf_idx, sym_idx)
        buf = ctx.buffered_bars
        is_new = key not in buf
        buf[key] = ohlcv
        ctx.present_tf_mask |= 1 << tf_idx
        if is_new and key in ctx.expected_feeds:
            ctx.matched_expected += 1
        if ctx.matched_expected == len(ctx.expected_feeds):
            self._cancel_active_timer(clock)
            return (self._transition_to_flushed(),)
        return ()

    def on_alert(self, alert_name: str, clock: Clock) -> FlushBatch | None:
        """Handle scheduled flush alert event."""
        if self.ctx.alert_name != alert_name:
            return None
        return self.flush_pending(clock)

    def flush_pending(self, clock: Clock) -> FlushBatch | None:
        """Flush any pending ``COLLECTING`` batch on strategy stop."""
        if self.ctx.phase is not BarrierPhase.COLLECTING:
            return None
        self._cancel_active_timer(clock)
        return self._transition_to_flushed()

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
            "entry_order_id": _fmt_cid(self.entry_order_id),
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
        return self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT)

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
        if self.ctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
            raise RuntimeError(
                f"Invalid begin_entry transition for {self.symbol} from {self.ctx.state}."
            )
        if (
            self.ctx.state is LifecycleState.FLAT_LOCKOUT
            and self.ctx.lockout_side is not None
            and side is self.ctx.lockout_side
        ):
            raise RuntimeError(
                f"Cannot enter locked-out side {side} for {self.symbol} in FLAT_LOCKOUT."
            )
        self.ctx.clear_position_fields()
        self.ctx.state = LifecycleState.ENTRY_WORKING
        self.ctx.side = side
        self.ctx.lockout_side = None
        self.ctx.pending_reverse_side = None
        self.ctx.entry_order_id = entry_order_id
        self.ctx.sl_order_id = sl_order_id
        self.ctx.tp_order_id = tp_order_id
        self.ctx.entry_submitted_ts = ts_event
        self.ctx.entry_deadline_ns = deadline_ns
        self.ctx.flatten_deadline_ns = (
            _next_flatten_ts_ns(ts_event, self._session_flatten)
            if self._session_flatten is not None and ts_event > 0
            else None
        )
        self.ctx.frozen_risk = frozen_risk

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
        self.ctx.sl_order_id = None
        self.ctx.tp_order_id = None
        self.ctx.trail_order_id = None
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

        if leaves_qty <= 1e-12:
            self.ctx.entry_order_id = None

        if self.ctx.state is LifecycleState.ENTRY_WORKING:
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
            "stop_close_order_id": _fmt_cid(self.stop_close_order_id),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LegStopContext:
        return cls(
            state=StopCooldownState(str(raw.get("state", StopCooldownState.ACTIVE.value))),
            rebalance_px=_decode_opt_float(raw.get("rebalance_px")),
            cooldown_from_sign=int(raw.get("cooldown_from_sign", 0)),
            cooldown_ts_event=int(raw.get("cooldown_ts_event", -1)),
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


def _make_nautilus_scalar_indicator(expr: Any) -> Any:
    if isinstance(expr, KamaExpr):
        return AdaptiveMovingAverage(expr.period, expr.fast_period, expr.slow_period)
    if isinstance(expr, AtrExpr):
        ma_t = (
            MovingAverageType.Simple
            if expr.method == "sma"
            else (
                MovingAverageType.Exponential
                if expr.method == "ema"
                else MovingAverageType.Wilder
            )
        )
        return AverageTrueRange(expr.period, ma_t)
    return _SINGLE_PERIOD_NAUTILUS[type(expr)](expr.period)


def _make_multi_output_spec(
    expr: MultiOutputRoot,
) -> tuple[_MultiKind, int, int, Callable[[], Any]]:
    if isinstance(expr, BBandsNode):
        bb_ma = MovingAverageType.Exponential if expr.ma == "ema" else MovingAverageType.Simple
        p, k = expr.period, expr.k
        return _MultiKind.BBANDS, 4, p, lambda: BollingerBands(p, k, bb_ma)
    if isinstance(expr, KeltnerNode):
        p, m = expr.period, expr.mult
        return _MultiKind.KELTNER, 3, p, lambda: KeltnerChannel(p, m)
    if isinstance(expr, DonchianNode):
        p = expr.period
        return _MultiKind.DONCHIAN, 3, p, lambda: DonchianChannel(p)
    if isinstance(expr, MacdNode):
        f, s, sig = expr.fast, expr.slow, expr.signal
        return (
            _MultiKind.MACD,
            3,
            s + sig - 1,
            lambda: MovingAverageConvergenceDivergence(f, s, sig),
        )
    if isinstance(expr, StochNode):
        pk, pd = expr.period_k, expr.period_d
        return (
            _MultiKind.STOCH,
            2,
            pk + pd - 1,
            lambda: Stochastics(pk, pd, 1, MovingAverageType.Simple, StochasticsDMethod.Ratio),
        )
    raise CompilationError(f"Unsupported MultiOutputRoot subclass {type(expr).__name__}.")


def _make_streaming_evaluator(expr: Any) -> Any:
    if isinstance(expr, EwmaExpr):
        return StreamingEwma(expr.alpha, expr.min_periods)
    if isinstance(expr, AdxExpr):
        return StreamingAdx(expr.period)
    if isinstance(expr, RollingBetaExpr):
        return StreamingRollingBeta.from_expr(expr)
    if isinstance(expr, UdfExpr):
        return StreamingUdf.from_expr(expr)
    return StreamingRollingStats.from_expr(expr)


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
        self._watch_items: tuple[tuple[str, int, bool], ...] = tuple(
            (name, sid, plan.slots[sid].dtype is ExprDType.BOOL)
            for name, sid in plan.watch_slots.items()
        )
        self._watched_cols: dict[str, list[Any]] = (
            {"ts_event": [], "symbol": [], **{name: [] for name, _, _ in self._watch_items}}
            if self._watch_items
            else {}
        )
        self._equity_ts: array[int] = array("q")
        self._equity_vals: array[float] = array("d")
        self._bar_history: dict[str, deque[BarHistoryEntry]] = (
            {sym: deque(maxlen=self._model_history_window) for sym in self._tape.all_symbols}
            if self._model_history_window > 0
            else {}
        )
        self._loaded_from_state = False
        self._loaded_last_flushed_ts = -1

        # Cached immutable metadata & hot-path scratch state (populated on_start, cleared on_reset)
        num_tradable = len(self._tradable_symbols)
        self._tradable_inst_id_strs: tuple[str, ...] = tuple(
            str(iid) for iid in self._tradable_inst_ids
        )
        self._inst_meta_by_idx: list[_InstMeta | None] = [None] * num_tradable
        self._venue_meta_list: list[_VenueEquityMeta] | None = None
        self._open_inst_ids: set[InstrumentId] = set()
        self._open_pos_state: dict[int, tuple[float, float]] = {}
        self._open_pos_state_valid: bool = True
        self._open_pos_state_dirty: bool = False
        self._has_ticks: bool = False
        self._flat_bar_streak: int = 0
        self._flat_cash_valid: bool = False
        self._flat_cash_total: float = 0.0
        self._step_equity_ts: int = -1
        self._step_equity_val: float = _NAN
        self._has_dynamic_tp_or_scaleout: bool = bool(
            (strategy_spec.take_profit_dynamic and strategy_spec.take_profit_rule is not None)
            or strategy_spec.scale_out_spec is not None
        )
        self._single_feed: bool = (
            len(self._tape.sub_tapes) == 1
            and len(self._tape.sub_tapes[0].sym_indices) == 1
            and self._tape.base_tf_idx == 0
        )
        self._last_model_bar_ts: int = -1
        self._last_model_bars: dict[str, BarSnapshot] = {}
        self._last_model_aux: dict[str, Mapping[str, float]] = {}

        # Mode B pre-allocated scratch buffers
        self._mb_actual_weights = np.zeros(num_tradable, dtype=np.float64)
        self._mb_signed_qtys = np.zeros(num_tradable, dtype=np.float64)
        self._mb_mark_prices = np.full(num_tradable, _NAN, dtype=np.float64)
        self._mb_raw_weights = np.zeros(num_tradable, dtype=np.float64)
        self._mb_eff_weights = np.zeros(num_tradable, dtype=np.float64)
        self._mb_skip_leg = np.zeros(num_tradable, dtype=np.bool_)
        self._mb_force_flatten = np.zeros(num_tradable, dtype=np.bool_)

        # Optional Tier-1 precomputed backtest tape state (100% causal, bit-identical)
        self._precomp_active: bool = False
        self._precomp_base_ts: np.ndarray = np.empty(0, dtype=np.int64)
        self._precomp_base_ts_list: list[int] = []
        self._precomp_ts_to_row: dict[int, int] = {}
        self._precomp_cursor: int = 0
        self._precomp_row: int = -1
        self._precomp_ohlcv_base: np.ndarray | None = None
        self._precomp_prev_close_base: np.ndarray | None = None
        self._precomp_active_base: np.ndarray | None = None
        self._precomp_ffilled_base: np.ndarray | None = None
        self._precomp_stale_base: np.ndarray | None = None
        self._precomp_fslots: dict[int, np.ndarray] = {}
        self._precomp_bslots: dict[int, np.ndarray] = {}
        self._precomp_flists: dict[int, tuple[list[float], ...]] = {}
        self._precomp_blists: dict[int, tuple[list[bool], ...]] = {}
        self._precomp_close_lists: tuple[list[float], ...] = ()
        self._precomp_active_lists: tuple[list[bool], ...] = ()
        self._precomp_stale_lists: tuple[list[bool], ...] = ()
        self._precomp_watch_cols: list[tuple[list[Any], tuple[list[Any], ...]]] = []
        self._precomp_model_base_cols: list[
            tuple[
                str,
                list[float],
                list[float],
                list[float],
                list[float],
                list[float],
                list[bool],
                list[bool],
                tuple[tuple[str, list[float]], ...],
            ]
        ] = []
        self._precomp_model_aux_has_any: list[bool] = []
        self._sa_active: list[bool] = []
        self._sa_uni: list[bool] | None = None
        self._sa_long_en: list[bool] | None = None
        self._sa_short_en: list[bool] | None = None
        self._sa_long_ex: list[bool] | None = None
        self._sa_short_ex: list[bool] | None = None
        self._precomp_fast_barrier_ready: bool = False
        self._precomp_all_ts: list[int] = []
        self._precomp_expected_counts: list[int] = []
        self._precomp_flush_cursor: int = 0
        self._precomp_cur_ts: int = -1
        self._precomp_cur_count: int = 0
        self._precomp_cur_expected: int = 0
        self._precomp_final_sync: dict[str, Any] | None = None
        self._precomp_synced: bool = False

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
        if not self._watched_cols:
            return []
        ts_col = self._watched_cols["ts_event"]
        if not ts_col:
            return []
        sym_col = self._watched_cols["symbol"]
        w_names = [name for name, _, _ in self._watch_items]
        w_cols = [self._watched_cols[name] for name in w_names]
        n = len(ts_col)
        return [
            {
                "ts_event": ts_col[i],
                "symbol": sym_col[i],
                **{w_names[j]: w_cols[j][i] for j in range(len(w_names))},
            }
            for i in range(n)
        ]

    def naughty_watched_columns(self) -> dict[str, list[Any]]:
        """Return columnar ``.watch(...)`` telemetry lists (empty dict if no watched records)."""
        if not self._watched_cols or not self._watched_cols["ts_event"]:
            return {}
        return {k: list(v) for k, v in self._watched_cols.items()}

    def naughty_diagnostics(self) -> dict[str, int]:
        """Return execution diagnostic counters."""
        out = dict(self._diagnostics)
        out["late_bars"] = self._barrier.late_bars
        return out

    def naughty_equity_points(self) -> list[tuple[int, float]]:
        """Return mark-to-market ``(ts_event, equity)`` series recorded on base flushes."""
        return list(zip(self._equity_ts, self._equity_vals, strict=True))

    def naughty_equity_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return mark-to-market ``(ts_event_i64, equity_f64)`` NumPy arrays."""
        if not self._equity_ts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        return (
            np.frombuffer(self._equity_ts, dtype=np.int64).copy(),
            np.frombuffer(self._equity_vals, dtype=np.float64).copy(),
        )

    def naughty_set_expected_bar_counts(self, counts_by_ts: Mapping[int, int] | None) -> None:
        """Hint expected bar counts per timestamp for backtest ``BarrierFSM`` timer elision."""
        self._barrier.set_expected_counts(counts_by_ts)

    def _collect_needed_output_slots(self) -> tuple[set[int], set[int]]:
        """Return ``(float_slots, bool_slots)`` read directly during Mode A/B/watch execution."""
        plan = self._plan
        fslots: set[int] = set()
        bslots: set[int] = set()
        for b_sid in (
            plan.universe_where_slot,
            plan.long_enter_slot,
            plan.long_exit_slot,
            plan.short_enter_slot,
            plan.short_exit_slot,
        ):
            if b_sid is not None:
                bslots.add(b_sid)
        for f_sid in (
            plan.size_slot,
            plan.rank_by_slot,
            plan.stop_loss_slot,
            plan.take_profit_slot,
            plan.trailing_stop_slot,
            plan.long_order_price_slot,
            plan.short_order_price_slot,
            plan.weights_slot,
            plan.scale_out_target_slot,
            plan.scale_out_long_target_slot,
            plan.scale_out_short_target_slot,
            plan.scale_out_be_trigger_slot,
            plan.scale_out_long_be_trigger_slot,
            plan.scale_out_short_be_trigger_slot,
            plan.scale_out_runner_target_slot,
            plan.scale_out_long_runner_target_slot,
            plan.scale_out_short_runner_target_slot,
        ):
            if f_sid is not None:
                fslots.add(f_sid)
        for sid in plan.leg_weight_slots.values():
            fslots.add(sid)
        for _, sid, is_bool in self._watch_items:
            if is_bool:
                bslots.add(sid)
            else:
                fslots.add(sid)
        return fslots, bslots

    def naughty_precompute_backtest_tape(
        self,
        quantized_ohlcv_by_sym_tf: Mapping[
            tuple[str, str],
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                Mapping[str, np.ndarray],
            ],
        ],
        *,
        cse_cache: dict[Any, Any] | None = None,
    ) -> bool:
        """Causally precompute pure ``CompiledTape`` signals over exact quantized backtest bars.

        Uses the exact quantized float64 OHLCV values carried by Nautilus ``Bar`` objects, exact
        ``missing_bar``/``ffill_limit`` masks, exact Nautilus Rust indicator ``update_raw`` loops,
        vectorized NumPy ops, 2D ``eval_cs_op_2d``, and causal ``searchsorted`` HTF bridges.
        """
        if (
            self._loaded_from_state
            or self._pre_hydrated_bar_types
            or self._cfg.is_live is True
            or not quantized_ohlcv_by_sym_tf
        ):
            return False

        tape = self._tape
        plan = self._plan
        base_tf_idx = tape.base_tf_idx
        sub_tapes = tape.sub_tapes
        num_tfs = len(sub_tapes)
        num_all_syms = len(tape.all_symbols)
        num_cols = tape.ohlcv.shape[2]
        width = tape.width
        num_tradable = tape.num_tradable
        aux_name_to_col = tape.aux_name_to_col

        # 1. Gather subscribed feed arrays & build sorted unique all_flush_ts union
        feed_data: dict[tuple[int, int], tuple[Any, ...]] = {}
        ts_parts: list[np.ndarray] = []
        for sub in sub_tapes:
            tf_name = sub.timeframe
            tf_i = sub.tf_idx
            for sym_i in sub.sym_indices:
                sym = tape.all_symbols[sym_i]
                entry = quantized_ohlcv_by_sym_tf.get((sym, tf_name))
                if entry is not None and entry[0].size > 0:
                    feed_data[(tf_i, sym_i)] = entry
                    ts_parts.append(entry[0])
        if not ts_parts:
            return False

        first_ts = ts_parts[0]
        if len(ts_parts) == 1 or all(
            a.shape == first_ts.shape and bool(np.array_equal(a, first_ts)) for a in ts_parts[1:]
        ):
            all_flush_ts: Any = np.ascontiguousarray(first_ts, dtype=np.int64)
        else:
            all_flush_ts = np.ascontiguousarray(np.unique(np.concatenate(ts_parts)), dtype=np.int64)
        n_flush = int(all_flush_ts.shape[0])
        if n_flush == 0:
            return False

        # 2. Compute per-timeframe boundary masks & exact incomplete_ts for BarrierFSM timer elision
        tf_bmasks: list[np.ndarray] = []
        expected_arr = np.zeros(n_flush, dtype=np.int64)
        for sub in sub_tapes:
            tf_ns = sub.tf_ns
            if tf_ns % _WEEK_NS == 0:
                bmask = ((all_flush_ts - _MONDAY_EPOCH_OFFSET_NS) % tf_ns) == 0
            else:
                bmask = (all_flush_ts % tf_ns) == 0
            tf_bmasks.append(bmask)
            if sub.tf_idx == base_tf_idx:
                expected_arr += len(sub.sym_indices)
            else:
                expected_arr += bmask.astype(np.int64) * len(sub.sym_indices)

        actual_arr = np.zeros(n_flush, dtype=np.int64)
        feed_pos_in_flush: dict[tuple[int, int], np.ndarray] = {}
        for (tf_i, sym_i), entry in feed_data.items():
            fts = entry[0]
            if fts.shape == all_flush_ts.shape and bool(np.array_equal(fts, all_flush_ts)):
                pos = np.arange(n_flush, dtype=np.intp)
            else:
                pos = np.searchsorted(all_flush_ts, fts)
            feed_pos_in_flush[(tf_i, sym_i)] = pos
            if tf_i == base_tf_idx:
                actual_arr[pos] += 1
            else:
                in_exp = tf_bmasks[tf_i][pos]
                actual_arr[pos[in_exp]] += 1

        inc_mask = actual_arr < expected_arr
        incomplete_ts: frozenset[int] = (
            frozenset(all_flush_ts[inc_mask].tolist()) if bool(np.any(inc_mask)) else frozenset()
        )
        self._barrier.set_incomplete_ts(incomplete_ts)

        # 3. Build per-timeframe OHLCV+aux tensors and freshness masks (optionally CSE-cached)
        tf_ts_grids: list[np.ndarray] = []
        tf_ohlcv_3d: list[np.ndarray] = []
        tf_active_2d: list[np.ndarray] = []
        tf_ffilled_2d: list[np.ndarray] = []
        tf_stale_2d: list[np.ndarray] = []
        base_prev_close_2d: np.ndarray | None = None

        final_prev_close = np.full((num_tfs, num_all_syms), _NAN, dtype=np.float64)
        final_has_init = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
        final_streak = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
        final_stale = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)

        is_skip = self._missing_bar == "skip"
        ffill_lim = self._ffill_limit
        flush_sig = (n_flush, int(all_flush_ts[0]), int(all_flush_ts[-1]))

        for sub in sub_tapes:
            tf_i = sub.tf_idx
            frame_key = (
                "__frame__",
                sub.timeframe,
                sub.sym_indices,
                tape.all_symbols,
                tape.aux_names,
                self._missing_bar,
                ffill_lim,
                flush_sig,
                tf_i == base_tf_idx,
            )
            cached_frame = cse_cache.get(frame_key) if cse_cache is not None else None
            if cached_frame is not None:
                (
                    tf_step_ts,
                    ohlcv_3d,
                    active_2d,
                    ffilled_2d,
                    stale_2d,
                    prev_c_2d,
                    f_pc,
                    f_hi,
                    f_st,
                    f_se,
                ) = cached_frame
            else:
                has_any_bar = np.zeros(n_flush, dtype=np.bool_)
                first_init_pos = n_flush
                for sym_i in sub.sym_indices:
                    pos = feed_pos_in_flush.get((tf_i, sym_i))
                    if pos is None or pos.size == 0:
                        continue
                    has_any_bar[pos] = True
                    c_arr = feed_data[(tf_i, sym_i)][4]
                    fin_idx = np.flatnonzero(np.isfinite(c_arr))
                    if fin_idx.size > 0:
                        p0 = int(pos[int(fin_idx[0])])
                        if p0 < first_init_pos:
                            first_init_pos = p0

                if first_init_pos < n_flush:
                    after_init = np.zeros(n_flush, dtype=np.bool_)
                    after_init[first_init_pos:] = True
                    step_mask = has_any_bar | (tf_bmasks[tf_i] & after_init)
                else:
                    step_mask = has_any_bar

                tf_step_ts = (
                    all_flush_ts
                    if bool(np.all(step_mask))
                    else np.ascontiguousarray(all_flush_ts[step_mask], dtype=np.int64)
                )
                t_tf = int(tf_step_ts.shape[0])
                ohlcv_3d = np.full((t_tf, num_all_syms, num_cols), _NAN, dtype=np.float64)
                active_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
                ffilled_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
                stale_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
                prev_c_2d: np.ndarray | None = None
                has_any_gap_in_base = False

                f_pc = np.full(num_all_syms, _NAN, dtype=np.float64)
                f_hi = np.zeros(num_all_syms, dtype=np.bool_)
                f_st = np.zeros(num_all_syms, dtype=np.int64)
                f_se = np.zeros(num_all_syms, dtype=np.bool_)

                for sym_i in sub.sym_indices:
                    entry = feed_data.get((tf_i, sym_i))
                    if entry is None:
                        continue
                    fts, fo, fh, fl, fc, fv, faux = entry
                    if fts.shape == tf_step_ts.shape and bool(np.array_equal(fts, tf_step_ts)):
                        ohlcv_3d[:, sym_i, 0] = fo
                        ohlcv_3d[:, sym_i, 1] = fh
                        ohlcv_3d[:, sym_i, 2] = fl
                        ohlcv_3d[:, sym_i, 3] = fc
                        ohlcv_3d[:, sym_i, 4] = fv
                        if aux_name_to_col and faux:
                            for sname, arr in faux.items():
                                col_i = aux_name_to_col.get(sname)
                                if col_i is not None:
                                    ohlcv_3d[:, sym_i, col_i] = arr
                        active_2d[:, sym_i] = True
                        fin_c = np.flatnonzero(np.isfinite(fc))
                        if fin_c.size > 0:
                            f_pc[sym_i] = float(fc[int(fin_c[-1])])
                            f_hi[sym_i] = True
                    else:
                        if tf_i == base_tf_idx and prev_c_2d is None:
                            prev_c_2d = np.full((t_tf, num_all_syms), _NAN, dtype=np.float64)
                            has_any_gap_in_base = True
                        pos_tf = np.searchsorted(tf_step_ts, fts)
                        present = np.full(t_tf, -1, dtype=np.int64)
                        present[pos_tf] = np.arange(fts.shape[0], dtype=np.int64)
                        mapped_aux = (
                            [
                                (col_i, faux[sname])
                                for sname, col_i in aux_name_to_col.items()
                                if sname in faux
                            ]
                            if (aux_name_to_col and faux)
                            else []
                        )
                        p_close = _NAN
                        has_init = False
                        streak = 0
                        for t in range(t_tf):
                            ri = int(present[t])
                            if ri >= 0:
                                streak = 0
                                cv = float(fc[ri])
                                ohlcv_3d[t, sym_i, 0] = float(fo[ri])
                                ohlcv_3d[t, sym_i, 1] = float(fh[ri])
                                ohlcv_3d[t, sym_i, 2] = float(fl[ri])
                                ohlcv_3d[t, sym_i, 3] = cv
                                ohlcv_3d[t, sym_i, 4] = float(fv[ri])
                                for col_i, arr in mapped_aux:
                                    ohlcv_3d[t, sym_i, col_i] = float(arr[ri])
                                if _isfinite(cv):
                                    p_close = cv
                                    has_init = True
                                active_2d[t, sym_i] = True
                            elif has_init:
                                streak += 1
                                if not is_skip:
                                    if ffill_lim is not None and streak > ffill_lim:
                                        stale_2d[t, sym_i] = True
                                    else:
                                        ohlcv_3d[t, sym_i, 0] = p_close
                                        ohlcv_3d[t, sym_i, 1] = p_close
                                        ohlcv_3d[t, sym_i, 2] = p_close
                                        ohlcv_3d[t, sym_i, 3] = p_close
                                        ohlcv_3d[t, sym_i, 4] = 0.0
                                        active_2d[t, sym_i] = True
                                        ffilled_2d[t, sym_i] = True
                            if prev_c_2d is not None:
                                prev_c_2d[t, sym_i] = p_close
                        f_pc[sym_i] = p_close
                        f_hi[sym_i] = has_init
                        f_st[sym_i] = streak
                        if t_tf > 0:
                            f_se[sym_i] = bool(stale_2d[t_tf - 1, sym_i])

                if has_any_gap_in_base and prev_c_2d is not None:
                    # Backfill columns that took the fast path into prev_c_2d
                    for sym_i in sub.sym_indices:
                        if bool(np.all(active_2d[:, sym_i])) and not bool(
                            np.any(ffilled_2d[:, sym_i])
                        ):
                            prev_c_2d[:, sym_i] = ohlcv_3d[:, sym_i, 3]

                if cse_cache is not None:
                    cse_cache[frame_key] = (
                        tf_step_ts,
                        ohlcv_3d,
                        active_2d,
                        ffilled_2d,
                        stale_2d,
                        prev_c_2d,
                        f_pc,
                        f_hi,
                        f_st,
                        f_se,
                    )

            tf_ts_grids.append(tf_step_ts)
            tf_ohlcv_3d.append(ohlcv_3d)
            tf_active_2d.append(active_2d)
            tf_ffilled_2d.append(ffilled_2d)
            tf_stale_2d.append(stale_2d)
            if tf_i == base_tf_idx:
                base_prev_close_2d = prev_c_2d
            final_prev_close[tf_i] = f_pc
            final_has_init[tf_i] = f_hi
            final_streak[tf_i] = f_st
            final_stale[tf_i] = f_se

        base_ts_grid = tf_ts_grids[base_tf_idx]
        if base_ts_grid.size == 0:
            return False

        # 4. Evaluate all slots topologically over axis T
        tf_name_to_idx = {sub.timeframe: sub.tf_idx for sub in sub_tapes}
        sym_to_idx = tape.sym_to_idx
        slot_vals: dict[int, np.ndarray] = {}
        slot_tf: dict[int, int] = {}
        multi_slot_vals: dict[int, np.ndarray] = {}
        hold_final: dict[int, np.ndarray] = {}
        cooldown_final: dict[int, tuple[np.ndarray, np.ndarray, list[bool]]] = {}
        udf_final: dict[int, list[dict[str, Any]]] = {}

        eval_cs_2d = getattr(_cs_mod, "eval_cs_op_2d", None)
        uni_where_slot = plan.universe_where_slot
        uni_where_cse = (
            plan.slots[uni_where_slot].expr.cse_key() if uni_where_slot is not None else None
        )

        def _lane_active_2d(
            active_tf: np.ndarray,
            t_len: int,
            lanes: int,
            sym_idx: int | None,
            ref_indices: tuple[int, ...],
            is_vec: bool,
        ) -> np.ndarray:
            mask = active_tf[:, :lanes].copy() if is_vec else np.ones((t_len, 1), dtype=np.bool_)
            if sym_idx is not None:
                mask &= active_tf[:, sym_idx : sym_idx + 1]
            for r in ref_indices:
                mask &= active_tf[:, r : r + 1]
            return mask

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for slot in plan.slots:
                sid = slot.slot_id
                expr = slot.expr
                tf_key = slot.tf_scope if slot.tf_scope is not None else plan.base_timeframe
                assert tf_key is not None
                tf_i = tf_name_to_idx[tf_key]
                slot_tf[sid] = tf_i
                ts_tf = tf_ts_grids[tf_i]
                t_tf = int(ts_tf.shape[0])
                ohlcv_tf = tf_ohlcv_3d[tf_i]
                active_tf = tf_active_2d[tf_i]
                is_vec = slot.is_per_symbol
                lanes = num_tradable if is_vec else 1
                sym_idx = sym_to_idx[slot.symbol_scope] if slot.symbol_scope is not None else None

                # Trivial zero-cost slots (never need CSE cache lookup)
                if isinstance(expr, LiteralExpr):
                    is_b = expr.dtype is ExprDType.BOOL
                    slot_vals[sid] = np.full(
                        (t_tf, 1),
                        bool(expr.value) if is_b else float(expr.value),
                        dtype=np.bool_ if is_b else np.float64,
                    )
                    continue
                if isinstance(expr, BarField):
                    col_i = _BAR_FIELD_COL[expr.field]
                    if expr.symbol is not None:
                        si = sym_to_idx[expr.symbol]
                        slot_vals[sid] = ohlcv_tf[:, si : si + 1, col_i]
                    else:
                        slot_vals[sid] = ohlcv_tf[:, :num_tradable, col_i]
                    continue
                if isinstance(expr, StreamField):
                    col_i = (
                        _BAR_FIELD_COL[expr.name]
                        if expr.name in _BAR_FIELD_COL
                        else aux_name_to_col[expr.name]
                    )
                    if expr.symbol is not None:
                        si = sym_to_idx[expr.symbol]
                        slot_vals[sid] = ohlcv_tf[:, si : si + 1, col_i]
                    else:
                        slot_vals[sid] = ohlcv_tf[:, :num_tradable, col_i]
                    continue
                if isinstance(expr, OutputFieldExpr):
                    f_idx = expr.root.output_fields().index(expr.field_name)
                    slot_vals[sid] = multi_slot_vals[slot.child_slots[0]][f_idx]
                    continue

                # Check sweep-scoped CSE cache for non-trivial slots
                s_cache_key: Any = None
                if cse_cache is not None:
                    u_key = uni_where_cse if expr.has_cs_node() else None
                    tf_sig = (t_tf, int(ts_tf[0]), int(ts_tf[-1])) if t_tf > 0 else (0, 0, 0)
                    s_cache_key = (
                        "__slot__",
                        expr.cse_key(),
                        tf_key,
                        sub_tapes[tf_i].sym_indices,
                        num_tradable,
                        slot.symbol_scope,
                        is_vec,
                        tape.all_symbols,
                        self._missing_bar,
                        ffill_lim,
                        u_key,
                        flush_sig,
                        tf_sig,
                    )
                    hit = cse_cache.get(s_cache_key)
                    if hit is not None:
                        if isinstance(expr, MultiOutputRoot):
                            root_arr, m_arr = hit
                            slot_vals[sid] = root_arr
                            multi_slot_vals[sid] = m_arr
                        elif isinstance(expr, HoldExpr):
                            out_arr, st_latches = hit
                            slot_vals[sid] = out_arr
                            hold_final[sid] = st_latches
                        elif isinstance(expr, CooldownExpr):
                            out_arr, cd_st = hit
                            slot_vals[sid] = out_arr
                            cooldown_final[sid] = cd_st
                        elif isinstance(expr, UdfExpr):
                            out_arr, udf_st = hit
                            slot_vals[sid] = out_arr
                            udf_final[sid] = udf_st
                        else:
                            slot_vals[sid] = hit
                        continue

                # Compute slot over full axis T
                if isinstance(expr, SessionClockExpr):
                    tf_ns = sub_tapes[tf_i].tf_ns
                    eval_arr_fn = getattr(expr, "evaluate_ts_ns_array", None)
                    if callable(eval_arr_fn):
                        b_1d = np.asarray(eval_arr_fn(ts_tf, tf_ns), dtype=np.bool_)
                        if t_tf > 0 and bool(np.any(ts_tf <= 0)):
                            b_1d = b_1d & (ts_tf > 0)
                    else:
                        b_1d = np.asarray(
                            [expr.evaluate_ts_ns(int(t), tf_ns) if t > 0 else False for t in ts_tf],
                            dtype=np.bool_,
                        )
                    res_arr = b_1d.reshape(t_tf, 1)

                elif isinstance(expr, TimeframeExpr):
                    src_sid = slot.child_slots[0]
                    src_arr = slot_vals[src_sid]
                    src_ts = tf_ts_grids[slot_tf[src_sid]]
                    is_b = slot.dtype is ExprDType.BOOL
                    out_w = src_arr.shape[1]
                    res_arr = np.full(
                        (t_tf, out_w),
                        False if is_b else _NAN,
                        dtype=np.bool_ if is_b else np.float64,
                    )
                    if src_ts.size > 0 and t_tf > 0:
                        idx_map = np.searchsorted(src_ts, ts_tf, side="right") - 1
                        valid = idx_map >= 0
                        if bool(np.any(valid)):
                            res_arr[valid] = src_arr[idx_map[valid]]

                elif isinstance(expr, UnaryExpr):
                    src_arr = slot_vals[slot.child_slots[0]]
                    match expr.op:
                        case UnaryOp.NEG:
                            res_arr = -src_arr
                        case UnaryOp.ABS:
                            res_arr = np.abs(src_arr)
                        case UnaryOp.LOG:
                            res_arr = np.where(
                                np.isfinite(src_arr) & (src_arr > 0.0), np.log(src_arr), np.nan
                            )
                        case UnaryOp.NOT:
                            res_arr = ~src_arr
                        case UnaryOp.AS_FLOAT:
                            res_arr = np.where(src_arr, 1.0, 0.0)

                elif isinstance(expr, BinaryExpr):
                    la = slot_vals[slot.child_slots[0]]
                    ra = slot_vals[slot.child_slots[1]]
                    if expr.left.dtype is ExprDType.BOOL:
                        match expr.op:
                            case BinaryOp.EQ:
                                res_arr = la == ra
                            case BinaryOp.NE:
                                res_arr = la != ra
                            case BinaryOp.AND:
                                res_arr = la & ra
                            case BinaryOp.OR:
                                res_arr = la | ra
                            case _:
                                raise CompilationError(f"Unsupported bool BinaryOp {expr.op}")
                    else:
                        match expr.op:
                            case BinaryOp.ADD:
                                res_arr = la + ra
                            case BinaryOp.SUB:
                                res_arr = la - ra
                            case BinaryOp.MUL:
                                res_arr = la * ra
                            case BinaryOp.DIV:
                                raw = np.where(ra != 0.0, la / ra, np.nan)
                                res_arr = np.where(np.isfinite(raw), raw, np.nan)
                            case BinaryOp.POW:
                                raw = np.power(la, ra)
                                res_arr = np.where(np.isfinite(raw), raw, np.nan)
                            case BinaryOp.LT:
                                res_arr = la < ra
                            case BinaryOp.LE:
                                res_arr = la <= ra
                            case BinaryOp.GT:
                                res_arr = la > ra
                            case BinaryOp.GE:
                                res_arr = la >= ra
                            case BinaryOp.EQ:
                                res_arr = la == ra
                            case BinaryOp.NE:
                                res_arr = np.isfinite(la) & np.isfinite(ra) & (la != ra)
                            case _:
                                raise CompilationError(f"Unsupported float BinaryOp {expr.op}")

                elif isinstance(expr, ClipExpr):
                    src_arr = slot_vals[slot.child_slots[0]]
                    res_arr = src_arr.copy()
                    if expr.lower is not None:
                        res_arr = np.where(
                            np.isnan(res_arr), np.nan, np.maximum(res_arr, expr.lower)
                        )
                    if expr.upper is not None:
                        res_arr = np.where(
                            np.isnan(res_arr), np.nan, np.minimum(res_arr, expr.upper)
                        )

                elif isinstance(expr, WhenExpr):
                    n_b = len(expr.branches)
                    ow_arr = slot_vals[slot.child_slots[2 * n_b]]
                    out_w = width if is_vec else 1
                    res_arr = np.broadcast_to(ow_arr, (t_tf, out_w)).copy()
                    for b_i in range(n_b - 1, -1, -1):
                        c_arr = slot_vals[slot.child_slots[2 * b_i]]
                        v_arr = slot_vals[slot.child_slots[2 * b_i + 1]]
                        res_arr = np.where(c_arr, v_arr, res_arr)

                elif isinstance(expr, CsExpr):
                    src_arr = np.broadcast_to(
                        slot_vals[slot.child_slots[0]], (t_tf, num_tradable)
                    )
                    mask_2d = active_tf[:, :num_tradable]
                    if tf_key == plan.base_timeframe and uni_where_slot is not None:
                        u_arr = slot_vals[uni_where_slot]
                        mask_2d = mask_2d & np.broadcast_to(u_arr, (t_tf, num_tradable))
                    if callable(eval_cs_2d):
                        res_arr = np.asarray(eval_cs_2d(expr, src_arr, mask_2d))
                    else:
                        is_bool_cs = expr.op in (CsOp.TOP, CsOp.BOTTOM)
                        res_arr = np.empty(
                            (t_tf, num_tradable), dtype=np.bool_ if is_bool_cs else np.float64
                        )
                        for t in range(t_tf):
                            res_arr[t] = eval_cs_op(expr, src_arr[t], universe_mask=mask_2d[t])

                elif isinstance(expr, LagExpr):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
                    steps = expr.steps
                    is_b = slot.dtype is ExprDType.BOOL
                    res_arr = np.full(
                        (t_tf, lanes),
                        False if is_b else _NAN,
                        dtype=np.bool_ if is_b else np.float64,
                    )
                    if t_tf > steps:
                        if bool(np.all(l_act)):
                            res_arr[steps:] = src_arr[:-steps]
                        else:
                            for idx in range(lanes):
                                act_rows = np.flatnonzero(l_act[:, idx])
                                if act_rows.size > steps:
                                    res_arr[act_rows[steps:], idx] = src_arr[
                                        act_rows[:-steps], idx
                                    ]

                elif isinstance(expr, CrossExpr):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    la = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
                    ra = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
                    is_above = expr.direction == "above"
                    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
                    if t_tf > 1:
                        if bool(np.all(l_act)):
                            pl, pr = la[:-1], ra[:-1]
                            cl, cr = la[1:], ra[1:]
                            ok = (
                                np.isfinite(pl)
                                & np.isfinite(pr)
                                & np.isfinite(cl)
                                & np.isfinite(cr)
                            )
                            res_arr[1:] = ok & (
                                ((pl <= pr) & (cl > cr)) if is_above else ((pl >= pr) & (cl < cr))
                            )
                        else:
                            for idx in range(lanes):
                                act_rows = np.flatnonzero(l_act[:, idx])
                                if act_rows.size > 1:
                                    al = la[act_rows, idx]
                                    ar = ra[act_rows, idx]
                                    pl, pr = al[:-1], ar[:-1]
                                    cl, cr = al[1:], ar[1:]
                                    ok = (
                                        np.isfinite(pl)
                                        & np.isfinite(pr)
                                        & np.isfinite(cl)
                                        & np.isfinite(cr)
                                    )
                                    res_arr[act_rows[1:], idx] = ok & (
                                        ((pl <= pr) & (cl > cr))
                                        if is_above
                                        else ((pl >= pr) & (cl < cr))
                                    )

                elif isinstance(expr, HoldExpr):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    all_act = bool(np.all(l_act))
                    en_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
                    ex_arr = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
                    conflict_enter = expr.on_conflict is HoldConflict.ENTER
                    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
                    final_latches = np.zeros(lanes, dtype=np.bool_)
                    for idx in range(lanes):
                        en_l = en_arr[:, idx].tolist()
                        ex_l = ex_arr[:, idx].tolist()
                        out_l = [False] * t_tf
                        latch = False
                        if all_act:
                            for t in range(t_tf):
                                en = en_l[t]
                                ex = ex_l[t]
                                if en and ex:
                                    latch = conflict_enter
                                elif en:
                                    latch = True
                                elif ex:
                                    latch = False
                                out_l[t] = latch
                        else:
                            act_l = l_act[:, idx].tolist()
                            for t in range(t_tf):
                                if act_l[t]:
                                    en = en_l[t]
                                    ex = ex_l[t]
                                    if en and ex:
                                        latch = conflict_enter
                                    elif en:
                                        latch = True
                                    elif ex:
                                        latch = False
                                out_l[t] = latch
                        res_arr[:, idx] = out_l
                        final_latches[idx] = latch
                    hold_final[sid] = final_latches
                    slot_vals[sid] = res_arr
                    if cse_cache is not None and s_cache_key is not None:
                        cse_cache[s_cache_key] = (res_arr, final_latches)
                    continue

                elif isinstance(expr, CooldownExpr):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    all_act = bool(np.all(l_act))
                    src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
                    cd_bars = expr.bars
                    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
                    final_sc = np.zeros(lanes, dtype=np.int64)
                    final_lf = np.full(lanes, _COOLDOWN_NEVER_FIRED, dtype=np.int64)
                    final_out: list[bool] = [False] * lanes
                    for idx in range(lanes):
                        src_l = src_arr[:, idx].tolist()
                        out_l = [False] * t_tf
                        sc = 0
                        lf = _COOLDOWN_NEVER_FIRED
                        if all_act:
                            for t in range(t_tf):
                                if src_l[t] and (lf < 0 or (sc - lf) >= cd_bars):
                                    lf = sc
                                    out_l[t] = True
                                sc += 1
                        else:
                            act_l = l_act[:, idx].tolist()
                            for t in range(t_tf):
                                if act_l[t]:
                                    if src_l[t] and (lf < 0 or (sc - lf) >= cd_bars):
                                        lf = sc
                                        out_l[t] = True
                                    sc += 1
                        res_arr[:, idx] = out_l
                        final_sc[idx] = sc
                        final_lf[idx] = lf
                        final_out[idx] = out_l[-1] if t_tf > 0 else False
                    cd_st = (final_sc, final_lf, final_out)
                    cooldown_final[sid] = cd_st
                    slot_vals[sid] = res_arr
                    if cse_cache is not None and s_cache_key is not None:
                        cse_cache[s_cache_key] = (res_arr, cd_st)
                    continue

                elif isinstance(
                    expr,
                    (
                        SmaExpr,
                        EmaExpr,
                        RmaExpr,
                        WmaExpr,
                        DemaExpr,
                        HmaExpr,
                        RsiExpr,
                        KamaExpr,
                        AtrExpr,
                    ),
                ):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    all_act = bool(np.all(l_act))
                    in_arrs = [
                        np.broadcast_to(slot_vals[cs], (t_tf, lanes)) for cs in slot.child_slots
                    ]
                    n_in = len(in_arrs)
                    res_arr = np.full((t_tf, lanes), _NAN, dtype=np.float64)

                    for idx in range(lanes):
                        ind: Any = _make_nautilus_scalar_indicator(expr)
                        upd = ind.update_raw
                        out_l = [_NAN] * t_tf
                        if n_in == 1:
                            v0_l = in_arrs[0][:, idx].tolist()
                            if all_act:
                                for t in range(t_tf):
                                    v0 = v0_l[t]
                                    if _isfinite(v0):
                                        upd(v0)
                                        if ind.initialized:
                                            out_l[t] = float(ind.value)
                            else:
                                act_l = l_act[:, idx].tolist()
                                for t in range(t_tf):
                                    if act_l[t]:
                                        v0 = v0_l[t]
                                        if _isfinite(v0):
                                            upd(v0)
                                            if ind.initialized:
                                                out_l[t] = float(ind.value)
                        elif n_in == 3:
                            v0_l = in_arrs[0][:, idx].tolist()
                            v1_l = in_arrs[1][:, idx].tolist()
                            v2_l = in_arrs[2][:, idx].tolist()
                            if all_act:
                                for t in range(t_tf):
                                    v0, v1, v2 = v0_l[t], v1_l[t], v2_l[t]
                                    if _isfinite(v0) and _isfinite(v1) and _isfinite(v2):
                                        upd(v0, v1, v2)
                                        if ind.initialized:
                                            out_l[t] = float(ind.value)
                            else:
                                act_l = l_act[:, idx].tolist()
                                for t in range(t_tf):
                                    if act_l[t]:
                                        v0, v1, v2 = v0_l[t], v1_l[t], v2_l[t]
                                        if _isfinite(v0) and _isfinite(v1) and _isfinite(v2):
                                            upd(v0, v1, v2)
                                            if ind.initialized:
                                                out_l[t] = float(ind.value)
                        else:
                            v_lists = [a[:, idx].tolist() for a in in_arrs]
                            act_l = None if all_act else l_act[:, idx].tolist()
                            for t in range(t_tf):
                                if act_l is not None and not act_l[t]:
                                    continue
                                vals = tuple(vl[t] for vl in v_lists)
                                if all(_isfinite(v) for v in vals):
                                    upd(*vals)
                                    if ind.initialized:
                                        out_l[t] = float(ind.value)
                        res_arr[:, idx] = out_l

                elif isinstance(expr, MultiOutputRoot):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    all_act = bool(np.all(l_act))
                    in_arrs = [
                        np.broadcast_to(slot_vals[cs], (t_tf, lanes)) for cs in slot.child_slots
                    ]
                    if isinstance(expr, BBandsNode) and expr.ddof != 0:
                        m_arr = np.full((4, t_tf, lanes), _NAN, dtype=np.float64)
                        for idx in range(lanes):
                            ev = StreamingBBands(expr.period, expr.k, ddof=expr.ddof, ma=expr.ma)
                            ev_upd = ev.update
                            v0_l = in_arrs[0][:, idx].tolist()
                            act_l = None if all_act else l_act[:, idx].tolist()
                            o0 = [_NAN] * t_tf
                            o1 = [_NAN] * t_tf
                            o2 = [_NAN] * t_tf
                            o3 = [_NAN] * t_tf
                            for t in range(t_tf):
                                if act_l is not None and not act_l[t]:
                                    continue
                                u_v, m_v, l_v, w_v = ev_upd(v0_l[t])
                                o0[t], o1[t], o2[t], o3[t] = u_v, m_v, l_v, w_v
                            m_arr[0, :, idx] = o0
                            m_arr[1, :, idx] = o1
                            m_arr[2, :, idx] = o2
                            m_arr[3, :, idx] = o3
                    else:
                        mkind, n_f, min_v, factory = _make_multi_output_spec(expr)
                        m_arr = np.full((n_f, t_tf, lanes), _NAN, dtype=np.float64)
                        n_in = len(in_arrs)
                        for idx in range(lanes):
                            ind_m: Any = factory()
                            upd = ind_m.update_raw
                            v_lists = [a[:, idx].tolist() for a in in_arrs]
                            act_l = None if all_act else l_act[:, idx].tolist()
                            outs = [[_NAN] * t_tf for _ in range(n_f)]
                            vc = 0
                            for t in range(t_tf):
                                if act_l is not None and not act_l[t]:
                                    continue
                                if n_in == 1:
                                    v0 = v_lists[0][t]
                                    if not _isfinite(v0):
                                        continue
                                    upd(v0)
                                elif n_in == 2:
                                    v0, v1 = v_lists[0][t], v_lists[1][t]
                                    if not (_isfinite(v0) and _isfinite(v1)):
                                        continue
                                    upd(v0, v1)
                                elif n_in == 3:
                                    v0, v1, v2 = v_lists[0][t], v_lists[1][t], v_lists[2][t]
                                    if not (_isfinite(v0) and _isfinite(v1) and _isfinite(v2)):
                                        continue
                                    upd(v0, v1, v2)
                                else:
                                    vals = tuple(vl[t] for vl in v_lists)
                                    if not all(_isfinite(v) for v in vals):
                                        continue
                                    upd(*vals)
                                vc += 1
                                if vc < min_v or not ind_m.initialized:
                                    continue
                                if mkind is _MultiKind.BBANDS:
                                    u_v, m_v, l_v = (
                                        float(ind_m.upper),
                                        float(ind_m.middle),
                                        float(ind_m.lower),
                                    )
                                    outs[0][t] = u_v
                                    outs[1][t] = m_v
                                    outs[2][t] = l_v
                                    outs[3][t] = compute_bbands_width(u_v, m_v, l_v)
                                elif mkind is _MultiKind.MACD:
                                    outs[0][t] = float(ind_m.value)
                                    outs[1][t] = float(ind_m.signal)
                                    outs[2][t] = float(ind_m.histogram)
                                elif mkind is _MultiKind.STOCH:
                                    outs[0][t] = float(ind_m.value_k)
                                    outs[1][t] = float(ind_m.value_d)
                                else:
                                    outs[0][t] = float(ind_m.middle)
                                    outs[1][t] = float(ind_m.upper)
                                    outs[2][t] = float(ind_m.lower)
                            for f_i in range(n_f):
                                m_arr[f_i, :, idx] = outs[f_i]
                    res_arr = m_arr[0]
                    slot_vals[sid] = res_arr
                    multi_slot_vals[sid] = m_arr
                    if cse_cache is not None and s_cache_key is not None:
                        cse_cache[s_cache_key] = (res_arr, m_arr)
                    continue

                elif isinstance(
                    expr,
                    (
                        EwmaExpr,
                        AdxExpr,
                        RetExpr,
                        RetVolExpr,
                        RollingStatExpr,
                        RollingBetaExpr,
                        UdfExpr,
                    ),
                ):
                    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
                    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
                    all_act = bool(np.all(l_act))
                    in_arrs = [
                        np.broadcast_to(slot_vals[cs], (t_tf, lanes)) for cs in slot.child_slots
                    ]
                    n_in = len(in_arrs)
                    res_arr = np.full((t_tf, lanes), _NAN, dtype=np.float64)
                    is_udf = isinstance(expr, UdfExpr)
                    udf_lane_states: list[dict[str, Any]] = []

                    # Vectorized exact NaN-free fast paths for Ret / RetVol / RollingStat
                    vec_done = False
                    if all_act and n_in == 1 and t_tf > 0:
                        v2d = in_arrs[0]
                        if _isfinite(float(v2d.sum())):
                            if isinstance(expr, RetExpr):
                                n_step = expr.n
                                if t_tf > n_step:
                                    prev = v2d[:-n_step]
                                    curr = v2d[n_step:]
                                    if expr.is_log:
                                        ok = (curr > 0.0) & (prev > 0.0)
                                        raw = np.where(ok, np.log(curr / prev), _NAN)
                                    else:
                                        raw = np.where(prev != 0.0, curr / prev - 1.0, _NAN)
                                    res_arr[n_step:] = np.where(np.isfinite(raw), raw, _NAN)
                                vec_done = True
                            elif isinstance(expr, RetVolExpr):
                                w_rv = expr.n
                                if (
                                    w_rv <= 512
                                    and t_tf > w_rv
                                    and (
                                        bool(np.all(v2d > 0.0))
                                        if expr.is_log
                                        else bool(np.all(v2d != 0.0))
                                    )
                                ):
                                    r2d = (
                                        np.log(v2d[1:] / v2d[:-1])
                                        if expr.is_log
                                        else (v2d[1:] / v2d[:-1] - 1.0)
                                    )
                                    if _isfinite(float(r2d.sum())):
                                        sw = sliding_window_view(r2d, w_rv, axis=0)
                                        a0_rv = sw[:, :, :1]
                                        sh_rv = sw - a0_rv
                                        mean_rv = sh_rv.mean(axis=2)
                                        diff_rv = sh_rv - mean_rv[:, :, None]
                                        m2_rv = np.einsum("ijk,ijk->ij", diff_rv, diff_rv)
                                        all_eq = np.all(sh_rv == 0.0, axis=2)
                                        m2_rv = np.where(all_eq, 0.0, m2_rv)
                                        denom_rv = w_rv - 1
                                        var_rv = (
                                            np.where(m2_rv > 0.0, m2_rv / denom_rv, 0.0)
                                            if denom_rv > 0
                                            else np.zeros_like(m2_rv)
                                        )
                                        res_arr[w_rv:] = np.sqrt(var_rv)
                                        vec_done = True
                            elif isinstance(expr, RollingStatExpr):
                                w_rs = expr.window
                                if w_rs <= 512 and expr.op is not RollingOp.MEDIAN:
                                    if t_tf >= w_rs:
                                        sw = sliding_window_view(v2d, w_rs, axis=0)
                                        if expr.op is RollingOp.SUM:
                                            res_arr[w_rs - 1 :] = sw.sum(axis=2)
                                            vec_done = True
                                        elif expr.op is RollingOp.MIN:
                                            res_arr[w_rs - 1 :] = sw.min(axis=2)
                                            vec_done = True
                                        elif expr.op is RollingOp.MAX:
                                            res_arr[w_rs - 1 :] = sw.max(axis=2)
                                            vec_done = True
                                        elif expr.op in (RollingOp.STD, RollingOp.ZSCORE):
                                            a0_rs = sw[:, :, :1]
                                            sh_rs = sw - a0_rs
                                            mean_rs = sh_rs.mean(axis=2)
                                            diff_rs = sh_rs - mean_rs[:, :, None]
                                            m2_rs = np.einsum("ijk,ijk->ij", diff_rs, diff_rs)
                                            all_eq = np.all(sh_rs == 0.0, axis=2)
                                            m2_rs = np.where(all_eq, 0.0, m2_rs)
                                            denom_rs = w_rs - expr.ddof
                                            var_rs = (
                                                np.where(m2_rs > 0.0, m2_rs / denom_rs, 0.0)
                                                if denom_rs > 0
                                                else np.zeros_like(m2_rs)
                                            )
                                            std_rs = np.sqrt(var_rs)
                                            if expr.op is RollingOp.STD:
                                                res_arr[w_rs - 1 :] = std_rs
                                            else:
                                                res_arr[w_rs - 1 :] = np.where(
                                                    std_rs == 0.0,
                                                    _NAN,
                                                    ((v2d[w_rs - 1 :] - a0_rs[:, :, 0]) - mean_rs)
                                                    / std_rs,
                                                )
                                            vec_done = True
                                    else:
                                        vec_done = True

                    if not vec_done:
                        for idx in range(lanes):
                            ev: Any = _make_streaming_evaluator(expr)
                            ev_upd = ev.update
                            out_l = [_NAN] * t_tf
                            act_l = None if all_act else l_act[:, idx].tolist()
                            if n_in == 1:
                                v0_l = in_arrs[0][:, idx].tolist()
                                if act_l is None:
                                    for t in range(t_tf):
                                        out_l[t] = ev_upd(v0_l[t])
                                else:
                                    for t in range(t_tf):
                                        if act_l[t]:
                                            out_l[t] = ev_upd(v0_l[t])
                            elif n_in == 2:
                                v0_l = in_arrs[0][:, idx].tolist()
                                v1_l = in_arrs[1][:, idx].tolist()
                                if act_l is None:
                                    for t in range(t_tf):
                                        out_l[t] = ev_upd(v0_l[t], v1_l[t])
                                else:
                                    for t in range(t_tf):
                                        if act_l[t]:
                                            out_l[t] = ev_upd(v0_l[t], v1_l[t])
                            elif n_in == 3:
                                v0_l = in_arrs[0][:, idx].tolist()
                                v1_l = in_arrs[1][:, idx].tolist()
                                v2_l = in_arrs[2][:, idx].tolist()
                                if act_l is None:
                                    for t in range(t_tf):
                                        out_l[t] = ev_upd(v0_l[t], v1_l[t], v2_l[t])
                                else:
                                    for t in range(t_tf):
                                        if act_l[t]:
                                            out_l[t] = ev_upd(v0_l[t], v1_l[t], v2_l[t])
                            else:
                                v_lists = [a[:, idx].tolist() for a in in_arrs]
                                for t in range(t_tf):
                                    if act_l is not None and not act_l[t]:
                                        continue
                                    out_l[t] = ev_upd(*(vl[t] for vl in v_lists))
                            res_arr[:, idx] = out_l
                            if is_udf:
                                udf_lane_states.append(ev.save_state())

                    if is_udf:
                        udf_final[sid] = udf_lane_states
                        slot_vals[sid] = res_arr
                        if cse_cache is not None and s_cache_key is not None:
                            cse_cache[s_cache_key] = (res_arr, udf_lane_states)
                        continue
                else:
                    raise CompilationError(
                        f"Unsupported AST node in backtest precompute: {type(expr).__name__}."
                    )

                slot_vals[sid] = res_arr
                if cse_cache is not None and s_cache_key is not None:
                    cse_cache[s_cache_key] = res_arr

        # 5. Retain only needed base-timeframe output arrays + flat Python lists + final sync
        needed_f, needed_b = self._collect_needed_output_slots()
        self._precomp_fslots = {
            sid: np.ascontiguousarray(slot_vals[sid], dtype=np.float64)
            for sid in needed_f
            if sid in slot_vals
        }
        self._precomp_bslots = {
            sid: np.ascontiguousarray(slot_vals[sid], dtype=np.bool_)
            for sid in needed_b
            if sid in slot_vals
        }

        flists: dict[int, tuple[list[float], ...]] = {}
        for sid, arr in self._precomp_fslots.items():
            if arr.shape[1] == 1:
                c0 = arr[:, 0].tolist()
                flists[sid] = (c0,) * num_tradable
            else:
                flists[sid] = tuple(arr[:, i].tolist() for i in range(num_tradable))
        blists: dict[int, tuple[list[bool], ...]] = {}
        for sid, arr in self._precomp_bslots.items():
            if arr.shape[1] == 1:
                c0_b = arr[:, 0].tolist()
                blists[sid] = (c0_b,) * num_tradable
            else:
                blists[sid] = tuple(arr[:, i].tolist() for i in range(num_tradable))
        self._precomp_flists = flists
        self._precomp_blists = blists

        base_ohlcv_3d = tf_ohlcv_3d[base_tf_idx]
        base_active_2d = tf_active_2d[base_tf_idx]
        base_ffilled_2d = tf_ffilled_2d[base_tf_idx]
        base_stale_2d = tf_stale_2d[base_tf_idx]
        self._precomp_close_lists = tuple(
            base_ohlcv_3d[:, i, 3].tolist() for i in range(num_tradable)
        )
        self._precomp_active_lists = tuple(
            base_active_2d[:, i].tolist() for i in range(num_tradable)
        )
        self._precomp_stale_lists = tuple(base_stale_2d[:, i].tolist() for i in range(num_tradable))

        if self._watch_items:
            self._precomp_watch_cols = [
                (
                    self._watched_cols[w_name],
                    blists[sid] if is_bool else flists[sid],
                )
                for w_name, sid, is_bool in self._watch_items
            ]
        else:
            self._precomp_watch_cols = []

        if self._portfolio_model is not None:
            aux_items = tuple(aux_name_to_col.items())
            m_cols = []
            for sym_i in sub_tapes[base_tf_idx].sym_indices:
                sym = tape.all_symbols[sym_i]
                aux_pairs = tuple(
                    (sname, base_ohlcv_3d[:, sym_i, col_i].tolist())
                    for sname, col_i in aux_items
                )
                m_cols.append(
                    (
                        sym,
                        base_ohlcv_3d[:, sym_i, 0].tolist(),
                        base_ohlcv_3d[:, sym_i, 1].tolist(),
                        base_ohlcv_3d[:, sym_i, 2].tolist(),
                        base_ohlcv_3d[:, sym_i, 3].tolist(),
                        base_ohlcv_3d[:, sym_i, 4].tolist(),
                        base_active_2d[:, sym_i].tolist(),
                        base_ffilled_2d[:, sym_i].tolist(),
                        aux_pairs,
                    )
                )
            self._precomp_model_base_cols = m_cols
            if aux_items:
                aux_col_indices = [col_i for _, col_i in aux_items]
                sub_syms = list(sub_tapes[base_tf_idx].sym_indices)
                aux_slice = base_ohlcv_3d[:, sub_syms, :][:, :, aux_col_indices]
                self._precomp_model_aux_has_any = np.any(
                    np.isfinite(aux_slice), axis=(1, 2)
                ).tolist()
            else:
                self._precomp_model_aux_has_any = []
        else:
            self._precomp_model_base_cols = []
            self._precomp_model_aux_has_any = []

        if num_tradable == 1:
            self._sa_active = self._precomp_active_lists[0]
            self._sa_uni = (
                blists[plan.universe_where_slot][0]
                if plan.universe_where_slot is not None
                else None
            )
            self._sa_long_en = (
                blists[plan.long_enter_slot][0] if plan.long_enter_slot is not None else None
            )
            self._sa_short_en = (
                blists[plan.short_enter_slot][0] if plan.short_enter_slot is not None else None
            )
            self._sa_long_ex = (
                blists[plan.long_exit_slot][0] if plan.long_exit_slot is not None else None
            )
            self._sa_short_ex = (
                blists[plan.short_exit_slot][0] if plan.short_exit_slot is not None else None
            )
        else:
            self._sa_active = []
            self._sa_uni = None
            self._sa_long_en = None
            self._sa_short_en = None
            self._sa_long_ex = None
            self._sa_short_ex = None

        all_strictly_mono = all(
            entry[0].shape[0] <= 1 or bool(np.all(entry[0][1:] > entry[0][:-1]))
            for entry in feed_data.values()
        )
        self._precomp_all_ts = all_flush_ts.tolist()
        self._precomp_expected_counts = expected_arr.tolist()
        self._precomp_fast_barrier_ready = (
            (not incomplete_ts) and all_strictly_mono and (not self._barrier.is_live)
        )
        self._precomp_flush_cursor = 0
        self._precomp_cur_ts = -1
        self._precomp_cur_count = 0
        self._precomp_cur_expected = 0

        self._precomp_base_ts = base_ts_grid
        base_ts_list = base_ts_grid.tolist()
        self._precomp_base_ts_list = base_ts_list
        self._precomp_ts_to_row = {ts: i for i, ts in enumerate(base_ts_list)}
        self._precomp_cursor = 0
        self._precomp_row = -1
        self._precomp_ohlcv_base = base_ohlcv_3d
        self._precomp_prev_close_base = base_prev_close_2d
        self._precomp_active_base = base_active_2d
        self._precomp_ffilled_base = base_ffilled_2d
        self._precomp_stale_base = base_stale_2d
        self._precomp_final_sync = {
            "prev_close": final_prev_close,
            "has_init_bar": final_has_init,
            "missing_streak": final_streak,
            "stale_expired": final_stale,
            "hold": hold_final,
            "cooldown": cooldown_final,
            "udf": udf_final,
        }
        self._precomp_synced = False
        self._precomp_active = True
        return True

    def naughty_set_has_ticks(self, has_ticks: bool) -> None:
        """Disable bar-close linear unrealized PnL shortcut when intrabar ticks exist."""
        self._has_ticks = bool(has_ticks)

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
        self._precomp_fast_barrier_ready = False
        self._single_feed = (
            len(self._tape.sub_tapes) == 1
            and len(by_tf[0]) == 1
            and self._tape.base_tf_idx == 0
        )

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

    def _save_tape_state(self) -> tuple[Any, Any, Any] | None:
        if not self._loaded_from_state:
            return None
        return (
            self._tape.dump_hold_state(),
            self._tape.dump_cooldown_state(),
            self._tape.dump_udf_state(),
        )

    def _restore_tape_state(self, saved: tuple[Any, Any, Any] | None) -> None:
        if saved is None:
            return
        latches, cooldowns, udfs = saved
        self._tape.load_hold_state(latches)
        self._tape.load_cooldown_state(cooldowns)
        self._tape.load_udf_state(udfs)

    def _hydrate_frames_impl(
        self,
        frames: Mapping[str, pl.DataFrame],
        *,
        base_timeframe: str,
        cross_sectional: bool,
    ) -> int:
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
                series_tf = (
                    base_series
                    if sub.tf_ns <= base_ns
                    else resample_closed_bars(
                        base_series,
                        base_timeframe=base_timeframe,
                        target_timeframe=sub.timeframe,
                    )
                )
                if len(series_tf) == 0:
                    continue
                mapped_aux = [
                    (col_i, arr)
                    for sname, arr in series_tf.aux.items()
                    if (col_i := tape.aux_name_to_col.get(sname)) is not None
                ]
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
        saved_state = self._save_tape_state()
        max_ts_by_tf_sym: dict[tuple[int, int], int] = {}
        latest_finite_aux_by_sym: dict[int, dict[int, float]] = {}
        max_tradable_ts = -1

        def _write_fresh_row(tf_idx: int, sym_i: int, l_idx: int, row_i: int, ts_ev: int) -> None:
            nonlocal max_tradable_ts
            _, _, series_tf, mapped_aux = tf_series_list[l_idx]
            ohlcv_tf = tape.ohlcv[tf_idx]
            c_v = float(series_tf.close[row_i])
            ohlcv_tf[sym_i, 0] = float(series_tf.open[row_i])
            ohlcv_tf[sym_i, 1] = float(series_tf.high[row_i])
            ohlcv_tf[sym_i, 2] = float(series_tf.low[row_i])
            ohlcv_tf[sym_i, 3] = c_v
            ohlcv_tf[sym_i, 4] = float(series_tf.volume[row_i])
            sym_aux_latest = latest_finite_aux_by_sym.setdefault(sym_i, {})
            for col_i, arr in mapped_aux:
                a_v = float(arr[row_i])
                ohlcv_tf[sym_i, col_i] = a_v
                if math.isfinite(a_v) and (
                    tf_idx == tape.base_tf_idx or col_i not in sym_aux_latest
                ):
                    sym_aux_latest[col_i] = a_v
            if math.isfinite(c_v):
                tape.prev_close[tf_idx, sym_i] = c_v
                tape.has_init_bar[tf_idx, sym_i] = True
            key = (tf_idx, sym_i)
            if ts_ev > max_ts_by_tf_sym.get(key, -1):
                max_ts_by_tf_sym[key] = ts_ev
            if sym_i < tape.num_tradable and ts_ev > max_tradable_ts:
                max_tradable_ts = ts_ev

        def _maybe_notify_model(tf_idx: int, ts_ev: int) -> None:
            if (
                self._portfolio_model is not None
                and tf_idx == tape.base_tf_idx
                and (not self._loaded_from_state or ts_ev > self._loaded_last_flushed_ts)
            ):
                self._notify_portfolio_model_bar(ts_ev)

        if not cross_sectional:
            for ts_ev, _neg_tf_ns, tf_idx, sym_i, l_idx, row_i in events:
                sub = tape.sub_tapes[tf_idx]
                ohlcv_tf = tape.ohlcv[tf_idx]
                active_tf = tape.step_active[tf_idx]
                ohlcv_tf[sym_i, :] = math.nan
                _write_fresh_row(tf_idx, sym_i, l_idx, row_i, ts_ev)
                tape.missing_streak[tf_idx, sym_i] = 0
                tape.bar_is_ffilled[tf_idx, sym_i] = False
                tape.stale_expired[tf_idx, sym_i] = False
                active_tf.fill(False)
                active_tf[sym_i] = True
                tape.ts_box[0] = ts_ev
                sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
                _maybe_notify_model(tf_idx, ts_ev)
        else:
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
                            _write_fresh_row(tf_idx, sym_i, item[0], item[1], ts_ev)
                            active_tf[sym_i] = True
                        case BarFreshness.FFILLED:
                            c_prev = float(prev_c_tf[sym_i])
                            ohlcv_tf[sym_i, :4] = c_prev
                            ohlcv_tf[sym_i, 4] = 0.0
                            active_tf[sym_i] = True
                            ffilled_tf[sym_i] = True
                        case BarFreshness.STALE_EXPIRED:
                            stale_tf[sym_i] = True
                        case BarFreshness.UNINITIALIZED | BarFreshness.SKIPPED:
                            pass

                sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
                _maybe_notify_model(tf_idx, ts_ev)

        self._restore_tape_state(saved_state)

        for sym_i, aux_vals in latest_finite_aux_by_sym.items():
            if aux_vals:
                self._live_aux_by_tf_sym.setdefault((None, sym_i), {}).update(aux_vals)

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

    def naughty_hydrate_warmup_frame(
        self,
        symbol: str,
        df: pl.DataFrame,
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically step historical OHLCV + aux warmup bars through ``CompiledTape``."""
        return self._hydrate_frames_impl(
            {symbol: df}, base_timeframe=base_timeframe, cross_sectional=False
        )

    def naughty_hydrate_warmup_frames(
        self,
        frames: Mapping[str, pl.DataFrame],
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically hydrate multi-symbol OHLCV + aux warmup bars in cross-sectional order."""
        return self._hydrate_frames_impl(
            frames, base_timeframe=base_timeframe, cross_sectional=True
        )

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
        if is_live:
            self._precomp_active = False
            self._precomp_fast_barrier_ready = False
        self._init_runtime_caches()
        self._reconcile_open_state()
        for bt in self._subscribe_bar_types:
            if is_live and bt not in self._pre_hydrated_bar_types:
                self.request_bars(bt)
            self.subscribe_bars(bt)

    def _init_runtime_caches(self) -> None:
        """Populate cached immutable instrument & venue equity metadata."""
        try:
            for idx, iid in enumerate(self._tradable_inst_ids):
                inst = self.cache.instrument(iid)
                self._inst_meta_by_idx[idx] = _build_inst_meta(inst) if inst is not None else None
            is_live = self._barrier.is_live
            venue_metas: list[_VenueEquityMeta] = []
            for venue in self._venues:
                account = self.portfolio.account(venue)
                if account is None:
                    continue
                quote_ccy = self._quote_currency_for_venue(venue, account)
                is_cash = bool(account.is_cash_account())
                fast_lin = (not is_cash) and (not is_live) and (not self._has_ticks)
                if fast_lin:
                    for idx, iid in enumerate(self._tradable_inst_ids):
                        if iid.venue != venue:
                            continue
                        meta = self._inst_meta_by_idx[idx]
                        if meta is None or meta.is_inverse:
                            fast_lin = False
                            break
                        settle_ccy = getattr(meta.inst, "settlement_currency", quote_ccy)
                        if settle_ccy is not None and settle_ccy != quote_ccy:
                            fast_lin = False
                            break
                venue_metas.append(
                    _VenueEquityMeta(
                        venue=venue,
                        quote_ccy=quote_ccy,
                        quote_prec=int(quote_ccy.precision),
                        is_cash_account=is_cash,
                        fast_linear_unreal=fast_lin,
                    )
                )
            self._venue_meta_list = venue_metas if len(venue_metas) == len(self._venues) else None
            self._open_inst_ids.clear()
            self._open_pos_state.clear()
            self._open_pos_state_valid = True
            self._open_pos_state_dirty = False
            self._flat_bar_streak = 0
            self._flat_cash_valid = False
            for idx, iid in enumerate(self._tradable_inst_ids):
                net_q = float(self.portfolio.net_position(iid))
                if abs(net_q) > 1e-12:
                    self._open_inst_ids.add(iid)
                    open_pos = self.cache.positions_open(
                        instrument_id=iid, strategy_id=self.strategy_id
                    )
                    if len(open_pos) == 1:
                        self._open_pos_state[idx] = (
                            float(open_pos[0].signed_qty),
                            float(open_pos[0].avg_px_open),
                        )
                    else:
                        self._open_pos_state_valid = False
        except RuntimeError:
            # Strategy invoked outside a registered Trader (e.g. direct on_start unit tests)
            self._venue_meta_list = None
            return

    def _get_inst_meta(self, idx: int) -> _InstMeta | None:
        meta = self._inst_meta_by_idx[idx]
        if meta is not None:
            return meta
        inst = self.cache.instrument(self._tradable_inst_ids[idx])
        if inst is None:
            return None
        meta = _build_inst_meta(inst)
        self._inst_meta_by_idx[idx] = meta
        return meta

    def _sync_precomp_final_state_to_tape(self) -> None:
        """Copy precomputed final streaming tape state back into ``self._tape`` for ``on_save``."""
        if not self._precomp_active or self._precomp_synced or self._precomp_final_sync is None:
            return
        sync = self._precomp_final_sync
        tape = self._tape
        if "prev_close" in sync:
            tape.prev_close[...] = sync["prev_close"]
            tape.has_init_bar[...] = sync["has_init_bar"]
            tape.missing_streak[...] = sync["missing_streak"]
            tape.stale_expired[...] = sync["stale_expired"]
        if "hold" in sync:
            for sid, latches in sync["hold"].items():
                ex = tape.hold_execs.get(sid)
                if ex is not None:
                    ex.latches[...] = latches
        if "cooldown" in sync:
            for sid, (sc, lf, out_b) in sync["cooldown"].items():
                ex = tape.cooldown_execs.get(sid)
                if ex is not None:
                    ex.step_counts[...] = sc
                    ex.last_fired[...] = lf
                    for idx, b_val in enumerate(out_b):
                        _write_slot(tape.bbuf, sid, idx, bool(b_val), ex.is_vec)
        if "udf" in sync:
            for sid, states in sync["udf"].items():
                ex = tape.udf_execs.get(sid)
                if ex is not None:
                    for idx, (ev, st) in enumerate(zip(ex.evaluators, states, strict=True)):
                        ev.load_state(st)
                        _write_slot(tape.fbuf, sid, idx, ev.value, ex.is_vec)
        self._precomp_synced = True

    def _ingest_historical_warmup_bars(self, bars: Sequence[Bar]) -> None:
        if not bars:
            return
        saved_state = self._save_tape_state()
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
            c_v = float(bar.close.as_double())
            ohlcv_tf[sym_idx, 0] = float(bar.open.as_double())
            ohlcv_tf[sym_idx, 1] = float(bar.high.as_double())
            ohlcv_tf[sym_idx, 2] = float(bar.low.as_double())
            ohlcv_tf[sym_idx, 3] = c_v
            ohlcv_tf[sym_idx, 4] = float(bar.volume.as_double())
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
                pending_model_bars[sym] = _bar_snapshot_from_row(
                    ohlcv_tf, sym_idx, is_ffilled=False
                )
                sym_aux = self._extract_sym_aux(ohlcv_tf, sym_idx)
                pending_model_aux[sym] = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
        _flush_pending_model()
        self._restore_tape_state(saved_state)

    def on_historical_bars(self, bars: Sequence[Bar]) -> None:
        self._ingest_historical_warmup_bars(bars)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar):
            self._ingest_historical_warmup_bars((data,))

    def on_stop(self) -> None:
        if self._precomp_fast_barrier_ready and self._precomp_cur_count > 0:
            cur_ts = self._precomp_cur_ts
            self._precomp_cur_count = 0
            self._precomp_cur_ts = -1
            self._barrier.ctx.last_flushed_ts_event = cur_ts
            self._barrier.ctx.phase = BarrierPhase.FLUSHED
            self._process_precomputed_step(cur_ts, allow_orders=False)
        pending = self._barrier.flush_pending(self.clock)
        if pending is not None:
            if self._precomp_active:
                self._process_precomputed_step(pending.ts_event, allow_orders=False)
            else:
                self._process_flush_batch(pending, allow_orders=False)
        self._sync_precomp_final_state_to_tape()
        self._cancel_rebalance_timeout_timer()

    def on_reset(self) -> None:
        self._tape.reset()
        self._barrier.reset()
        for lfsm in self._lifecycles:
            lfsm.ctx = LifecycleContext()
        self._order_to_tradable_idx.clear()
        self._rebalancer.reset()
        for k in _DIAGNOSTIC_KEYS:
            self._diagnostics[k] = 0
        for col in self._watched_cols.values():
            col.clear()
        self._equity_ts = array("q")
        self._equity_vals = array("d")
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
        for i in range(len(self._inst_meta_by_idx)):
            self._inst_meta_by_idx[i] = None
        self._venue_meta_list = None
        self._open_inst_ids.clear()
        self._open_pos_state.clear()
        self._open_pos_state_valid = True
        self._open_pos_state_dirty = False
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
        self._flat_cash_total = 0.0
        self._step_equity_ts = -1
        self._step_equity_val = _NAN
        self._last_model_bar_ts = -1
        self._last_model_bars = {}
        self._last_model_aux = {}
        self._precomp_cursor = 0
        self._precomp_row = -1
        self._precomp_flush_cursor = 0
        self._precomp_cur_ts = -1
        self._precomp_cur_count = 0
        self._precomp_cur_expected = 0
        self._precomp_synced = False

    def on_save(self) -> dict[str, bytes]:
        self._sync_precomp_final_state_to_tape()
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

        def _load_2d_array(raw: object, target: np.ndarray, cast_fn: Callable[[Any], Any]) -> None:
            if isinstance(raw, list) and len(raw) == target.shape[0]:
                for r_i, row in enumerate(raw):
                    if isinstance(row, list) and len(row) == target.shape[1]:
                        for c_i, v in enumerate(row):
                            target[r_i, c_i] = cast_fn(v)

        _load_2d_array(payload.get("prev_close"), self._tape.prev_close, _decode_opt_float)
        _load_2d_array(payload.get("has_init_bar"), self._tape.has_init_bar, bool)
        _load_2d_array(payload.get("missing_streak"), self._tape.missing_streak, int)
        _load_2d_array(payload.get("stale_expired"), self._tape.stale_expired, bool)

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
            self._rebalancer.rebuild_stop_index()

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

        self._precomp_active = False
        self._precomp_fast_barrier_ready = False
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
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
        # O(1) precomputed complete-barrier fast path: waits for exact base+HTF bar count
        # at each timestamp with zero BarrierFSM/dict/set/FlushBatch/OHLCV overhead.
        if self._precomp_fast_barrier_ready:
            if bar.bar_type not in self._bar_type_to_feed:
                return
            ts_event = int(bar.ts_event)
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                if ts_event == self._precomp_cur_ts:
                    cnt = self._precomp_cur_count + 1
                    if cnt < self._precomp_cur_expected:
                        self._precomp_cur_count = cnt
                        return
                    self._precomp_cur_count = 0
                    self._precomp_cur_ts = -1
                    bctx.last_flushed_ts_event = ts_event
                    bctx.phase = BarrierPhase.FLUSHED
                    self._process_precomputed_step(ts_event, allow_orders=True)
                    return
                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                fc = self._precomp_flush_cursor
                all_ts = self._precomp_all_ts
                if fc < len(all_ts) and all_ts[fc] == ts_event:
                    exp = self._precomp_expected_counts[fc]
                    self._precomp_flush_cursor = fc + 1
                    if exp == 1:
                        bctx.last_flushed_ts_event = ts_event
                        bctx.phase = BarrierPhase.FLUSHED
                        self._process_precomputed_step(ts_event, allow_orders=True)
                        return
                    self._precomp_cur_ts = ts_event
                    self._precomp_cur_expected = exp
                    self._precomp_cur_count = 1
                    return
                self._precomp_fast_barrier_ready = False

        feed = self._bar_type_to_feed.get(bar.bar_type)
        if feed is None:
            return
        ts_event = int(bar.ts_event)

        # Single-feed fast path: skips BarrierFSM set/dict/FlushBatch churn completely
        if self._single_feed:
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                bctx.last_flushed_ts_event = ts_event
                bctx.phase = BarrierPhase.FLUSHED
                if self._precomp_active:
                    self._process_precomputed_step(ts_event, allow_orders=True)
                    return
                self._step_single_feed_streaming(
                    ts_event,
                    float(bar.open.as_double()),
                    float(bar.high.as_double()),
                    float(bar.low.as_double()),
                    float(bar.close.as_double()),
                    float(bar.volume.as_double()),
                    allow_orders=True,
                )
                return

        tf_idx, sym_idx = feed
        if self._precomp_active:
            ohlcv = (_NAN, _NAN, _NAN, _NAN, _NAN)
        else:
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
            ts_event=ts_event,
            ohlcv=ohlcv,
            now_ns=int(self.clock.timestamp_ns()),
            clock=self.clock,
            alert_cb=self._on_flush_alert,
        )
        if self._precomp_active:
            for batch in batches:
                self._process_precomputed_step(batch.ts_event, allow_orders=True)
        else:
            for batch in batches:
                self._process_flush_batch(batch, allow_orders=True)

    def _step_single_feed_streaming(
        self,
        ts_event: int,
        o_v: float,
        h_v: float,
        l_v: float,
        c_v: float,
        vol_v: float,
        *,
        allow_orders: bool,
    ) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[0]
        active_tf = tape.step_active[0]
        ohlcv_tf[0, 0] = o_v
        ohlcv_tf[0, 1] = h_v
        ohlcv_tf[0, 2] = l_v
        ohlcv_tf[0, 3] = c_v
        ohlcv_tf[0, 4] = vol_v
        if ohlcv_tf.shape[1] > 5:
            ohlcv_tf[0, 5:] = _NAN
            self._populate_aux_for_step(0, 0, ts_event, ohlcv_tf)
        if _isfinite(c_v):
            tape.prev_close[0, 0] = c_v
            tape.has_init_bar[0, 0] = True
        tape.missing_streak[0, 0] = 0
        tape.bar_is_ffilled[0, 0] = False
        tape.stale_expired[0, 0] = False
        active_tf[0] = True
        tape.ts_box[0] = ts_event
        tape.sub_tapes[0].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
        self._finalize_base_step(ts_event, allow_orders=allow_orders)

    def _on_flush_alert(self, event: TimeEvent) -> None:
        batch = self._barrier.on_alert(str(event.name), self.clock)
        if batch is not None:
            if self._precomp_active:
                self._process_precomputed_step(batch.ts_event, allow_orders=True)
            else:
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
        has_hist = self._model_history_window > 0
        bar_history = self._bar_history
        bars_snap: dict[str, BarSnapshot] = {}
        aux_snap: dict[str, Mapping[str, float]] = {}

        if self._precomp_active and self._precomp_row >= 0 and self._precomp_model_base_cols:
            row = self._precomp_row
            aux_has_any = self._precomp_model_aux_has_any
            row_has_aux = bool(aux_has_any[row]) if aux_has_any else False
            for (
                sym,
                o_l,
                h_l,
                l_l,
                c_l,
                v_l,
                act_l,
                ff_l,
                aux_pairs,
            ) in self._precomp_model_base_cols:
                if not act_l[row]:
                    continue
                snap = BarSnapshot(
                    open=o_l[row],
                    high=h_l[row],
                    low=l_l[row],
                    close=c_l[row],
                    volume=v_l[row],
                    is_ffilled=ff_l[row],
                )
                if row_has_aux:
                    sym_aux: dict[str, float] = {}
                    for sname, col_l in aux_pairs:
                        val = col_l[row]
                        if _isfinite(val):
                            sym_aux[sname] = val
                    aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                else:
                    aux_proxy = _EMPTY_FLOAT_MAP
                bars_snap[sym] = snap
                aux_snap[sym] = aux_proxy
                if has_hist:
                    bar_history[sym].append(
                        BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy)
                    )
            self._last_model_bar_ts = ts_event
            self._last_model_bars = bars_snap
            self._last_model_aux = aux_snap
            model.on_bar(ts_event, MappingProxyType(bars_snap), MappingProxyType(aux_snap))
            return

        tape = self._tape
        base_idx = tape.base_tf_idx
        if self._precomp_active and self._precomp_row >= 0:
            assert self._precomp_ohlcv_base is not None
            assert self._precomp_active_base is not None
            assert self._precomp_ffilled_base is not None
            row = self._precomp_row
            ohlcv_base = self._precomp_ohlcv_base[row]
            active_base = self._precomp_active_base[row]
            ffilled_base = self._precomp_ffilled_base[row]
        else:
            ohlcv_base = tape.ohlcv[base_idx]
            active_base = tape.step_active[base_idx]
            ffilled_base = tape.bar_is_ffilled[base_idx]

        has_aux = bool(tape.aux_name_to_col)
        all_syms = tape.all_symbols
        for sym_i in tape.sub_tapes[base_idx].sym_indices:
            if not active_base[sym_i]:
                continue
            sym = all_syms[sym_i]
            snap = _bar_snapshot_from_row(ohlcv_base, sym_i, is_ffilled=bool(ffilled_base[sym_i]))
            if has_aux:
                sym_aux = self._extract_sym_aux(ohlcv_base, sym_i)
                aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
            else:
                aux_proxy = _EMPTY_FLOAT_MAP
            bars_snap[sym] = snap
            aux_snap[sym] = aux_proxy
            if has_hist:
                bar_history[sym].append(BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy))
        self._last_model_bar_ts = ts_event
        self._last_model_bars = bars_snap
        self._last_model_aux = aux_snap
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
        ohlcv_tf.fill(_NAN)
        active_tf.fill(False)
        ffilled_tf.fill(False)
        stale_tf.fill(False)
        ts_ev = batch.ts_event
        tape.ts_box[0] = ts_ev

        bars = batch.bars
        is_skip = self._missing_bar == "skip"
        ffill_lim = self._ffill_limit
        has_aux = bool(tape.aux_name_to_col)

        for sym_i in tape.sub_tapes[tf_idx].sym_indices:
            bar_vals = bars.get((tf_idx, sym_i))
            if bar_vals is not None:
                streak_tf[sym_i] = 0
                o_v, h_v, l_v, c_v, vol_v = bar_vals
                ohlcv_tf[sym_i, 0] = o_v
                ohlcv_tf[sym_i, 1] = h_v
                ohlcv_tf[sym_i, 2] = l_v
                ohlcv_tf[sym_i, 3] = c_v
                ohlcv_tf[sym_i, 4] = vol_v
                if _isfinite(c_v):
                    prev_c_tf[sym_i] = c_v
                    init_tf[sym_i] = True
                active_tf[sym_i] = True
                if has_aux:
                    self._populate_aux_for_step(tf_idx, sym_i, ts_ev, ohlcv_tf)
            elif init_tf[sym_i]:
                next_streak = int(streak_tf[sym_i]) + 1
                streak_tf[sym_i] = next_streak
                if is_skip:
                    continue
                if ffill_lim is not None and next_streak > ffill_lim:
                    stale_tf[sym_i] = True
                    continue
                c_prev = float(prev_c_tf[sym_i])
                ohlcv_tf[sym_i, 0] = c_prev
                ohlcv_tf[sym_i, 1] = c_prev
                ohlcv_tf[sym_i, 2] = c_prev
                ohlcv_tf[sym_i, 3] = c_prev
                ohlcv_tf[sym_i, 4] = 0.0
                active_tf[sym_i] = True
                ffilled_tf[sym_i] = True
                if has_aux:
                    self._populate_aux_for_step(tf_idx, sym_i, ts_ev, ohlcv_tf)
            else:
                streak_tf[sym_i] = 0

        tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)

    def _is_tf_coincident(self, tf_idx: int, batch: FlushBatch) -> bool:
        if batch.present_tf_mask >= 0:
            if (batch.present_tf_mask >> tf_idx) & 1:
                return True
        elif any(k[0] == tf_idx for k in batch.bars):
            return True
        tf_ns = self._tape.sub_tapes[tf_idx].tf_ns
        return _is_timeframe_boundary(batch.ts_event, tf_ns) and bool(
            np.any(self._tape.has_init_bar[tf_idx])
        )

    def _process_precomputed_step(self, ts_event: int, *, allow_orders: bool) -> None:
        base_ts_list = self._precomp_base_ts_list
        cur = self._precomp_cursor
        if cur < len(base_ts_list) and base_ts_list[cur] == ts_event:
            row = cur
            self._precomp_cursor = cur + 1
        else:
            mapped = self._precomp_ts_to_row.get(ts_event)
            if mapped is None:
                return
            row = mapped
            self._precomp_cursor = row + 1
        self._precomp_row = row
        self._finalize_base_step(ts_event, allow_orders=allow_orders)

    def _finalize_base_step(self, ts_event: int, *, allow_orders: bool) -> None:
        # Ultra-fast flat no-signal path for precomputed single-asset Mode A
        if (
            allow_orders
            and self._precomp_active
            and self._plan.mode is StrategyMode.MODE_A
            and len(self._lifecycles) == 1
            and self._flat_cash_valid
            and not self._open_inst_ids
            and self._lifecycles[0].ctx.state is LifecycleState.FLAT_READY
        ):
            row = self._precomp_row
            if row >= 0:
                if self._watch_items:
                    cols = self._watched_cols
                    cols["ts_event"].append(ts_event)
                    cols["symbol"].append(self._tradable_symbols[0])
                    for dst_col, src_cols in self._precomp_watch_cols:
                        dst_col.append(src_cols[0][row])
                sa_long_en = self._sa_long_en
                sa_short_en = self._sa_short_en
                sa_uni = self._sa_uni
                if (
                    not self._sa_active[row]
                    or (sa_uni is not None and not sa_uni[row])
                    or (
                        (sa_long_en is None or not sa_long_en[row])
                        and (sa_short_en is None or not sa_short_en[row])
                    )
                ):
                    self._equity_ts.append(ts_event)
                    self._equity_vals.append(self._flat_cash_total)
                    return
                self._evaluate_mode_a(ts_event)
                eq = (
                    self._step_equity_val
                    if self._step_equity_ts == ts_event
                    else self._compute_portfolio_equity(ts_event, exact_unrealized=False)
                )
                self._equity_ts.append(ts_event)
                self._equity_vals.append(eq)
                return

        # 2b. Notify stateful Mode B PortfolioModel on every flushed base bar
        if self._portfolio_model is not None:
            self._notify_portfolio_model_bar(ts_event)

        # 3. Record .watch(...) telemetry
        if self._watch_items:
            self._record_watched(ts_event)

        # 4. Evaluate Mode A or Mode B OMS FSMs
        if allow_orders:
            if self._plan.mode is StrategyMode.MODE_A:
                self._evaluate_mode_a(ts_event)
            else:
                self._evaluate_mode_b(ts_event)

        # 5. Record mark-to-market portfolio equity point (reuse cached step equity if clean)
        eq = (
            self._step_equity_val
            if self._step_equity_ts == ts_event
            else self._compute_portfolio_equity(ts_event, exact_unrealized=False)
        )
        self._equity_ts.append(ts_event)
        self._equity_vals.append(eq)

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
        self._finalize_base_step(batch.ts_event, allow_orders=allow_orders)

    def _record_watched(self, ts_event: int) -> None:
        watch_items = self._watch_items
        if not watch_items:
            return
        cols = self._watched_cols
        ts_col = cols["ts_event"]
        sym_col = cols["symbol"]
        is_live_pub = self._barrier.is_live and self.is_running()
        if self._precomp_active and self._precomp_row >= 0:
            row = self._precomp_row
            w_cols = self._precomp_watch_cols
            for sym_i, sym in enumerate(self._tradable_symbols):
                ts_col.append(ts_event)
                sym_col.append(sym)
                for dst_col, src_cols in w_cols:
                    dst_col.append(src_cols[sym_i][row])
            return

        fbuf = self._tape.fbuf
        bbuf = self._tape.bbuf
        for sym_i, sym in enumerate(self._tradable_symbols):
            ts_col.append(ts_event)
            sym_col.append(sym)
            if is_live_pub:
                rec: dict[str, Any] = {"ts_event": ts_event, "symbol": sym}
                for w_name, sid, is_bool in watch_items:
                    val = bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                    cols[w_name].append(val)
                    rec[w_name] = val
                self.publish_message(f"naughty.watch.{self._plan.strategy_name}", rec)
            else:
                for w_name, sid, is_bool in watch_items:
                    cols[w_name].append(
                        bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                    )

    # --- Portfolio Valuation & Order Helpers ---

    def _latest_mark_price(self, sym_idx: int) -> float:
        if self._precomp_active and self._precomp_row >= 0:
            row = self._precomp_row
            px = self._precomp_close_lists[sym_idx][row]
            if _isfinite(px) and px > 0.0:
                return px
            if self._precomp_prev_close_base is not None:
                prev = float(self._precomp_prev_close_base[row, sym_idx])
                if _isfinite(prev) and prev > 0.0:
                    return prev
        else:
            base_idx = self._tape.base_tf_idx
            px = float(self._tape.ohlcv[base_idx, sym_idx, 3])
            if _isfinite(px) and px > 0.0:
                return px
            prev = float(self._tape.prev_close[base_idx, sym_idx])
            if _isfinite(prev) and prev > 0.0:
                return prev
        iid = self._tradable_inst_ids[sym_idx]
        cached = self.cache.price(iid, PriceType.LAST)
        return float(cached.as_double()) if cached is not None else _NAN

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

    def _compute_portfolio_equity(
        self, cache_ts_event: int = -1, *, exact_unrealized: bool = True
    ) -> float:
        vmetas = self._venue_meta_list
        if vmetas is not None:
            has_open = bool(self._open_inst_ids)
            if (
                not has_open
                and not exact_unrealized
                and self._flat_cash_valid
                and not self._barrier.is_live
            ):
                total_eq = self._flat_cash_total
                if cache_ts_event >= 0:
                    self._step_equity_ts = cache_ts_event
                    self._step_equity_val = total_eq
                return total_eq

            total_eq = 0.0
            can_use_pos_state = (
                self._open_pos_state_valid
                and not self._open_pos_state_dirty
                and len(self._open_pos_state) == len(self._open_inst_ids)
            )
            precomp_close = (
                self._precomp_close_lists
                if (self._precomp_active and self._precomp_row >= 0)
                else None
            )
            prow = self._precomp_row
            inst_metas = self._inst_meta_by_idx
            inst_ids = self._tradable_inst_ids

            for vm in vmetas:
                account = self.portfolio.account(vm.venue)
                if account is None:
                    continue
                bal = account.balance_total(vm.quote_ccy)
                cash = float(bal.as_double()) if bal is not None else 0.0
                if not has_open:
                    total_eq += cash
                    continue
                if vm.is_cash_account:
                    holdings_val = 0.0
                    if can_use_pos_state:
                        for idx, (sqty, _) in self._open_pos_state.items():
                            if inst_ids[idx].venue != vm.venue or abs(sqty) <= 1e-12:
                                continue
                            meta = inst_metas[idx]
                            if meta is None:
                                meta = self._get_inst_meta(idx)
                            px = (
                                precomp_close[idx][prow]
                                if precomp_close is not None
                                else self._latest_mark_price(idx)
                            )
                            if not (_isfinite(px) and px > 0.0):
                                px = self._latest_mark_price(idx)
                            if meta is not None and _isfinite(px) and px > 0.0:
                                holdings_val += sqty * _unit_notional_fast(meta, px)
                    else:
                        for idx, iid in enumerate(inst_ids):
                            if iid.venue != vm.venue or iid not in self._open_inst_ids:
                                continue
                            sqty = float(self.portfolio.net_position(iid))
                            if abs(sqty) <= 1e-12:
                                continue
                            meta = self._get_inst_meta(idx)
                            px = self._latest_mark_price(idx)
                            if meta is not None and _isfinite(px) and px > 0.0:
                                holdings_val += sqty * _unit_notional_fast(meta, px)
                    total_eq += cash + holdings_val
                elif (
                    not exact_unrealized
                    and not self._has_ticks
                    and vm.fast_linear_unreal
                    and can_use_pos_state
                ):
                    unreal = 0.0
                    prec = vm.quote_prec
                    fast_ok = True
                    for idx, (sqty, avg_px) in self._open_pos_state.items():
                        if inst_ids[idx].venue != vm.venue:
                            continue
                        meta = inst_metas[idx]
                        if meta is None:
                            fast_ok = False
                            break
                        px = (
                            precomp_close[idx][prow]
                            if precomp_close is not None
                            else self._latest_mark_price(idx)
                        )
                        if not (_isfinite(px) and px > 0.0):
                            px = self._latest_mark_price(idx)
                            if not (_isfinite(px) and px > 0.0):
                                fast_ok = False
                                break
                        unreal += round((px - avg_px) * sqty * meta.multiplier, prec)
                    if fast_ok:
                        total_eq += cash + round(unreal, prec)
                    else:
                        unreal_map = self.portfolio.unrealized_pnls(vm.venue)
                        unreal_money = unreal_map.get(vm.quote_ccy) if unreal_map else None
                        u_val = float(unreal_money.as_double()) if unreal_money is not None else 0.0
                        total_eq += cash + u_val
                else:
                    unreal_map = self.portfolio.unrealized_pnls(vm.venue)
                    unreal_money = unreal_map.get(vm.quote_ccy) if unreal_map else None
                    u_val = float(unreal_money.as_double()) if unreal_money is not None else 0.0
                    total_eq += cash + u_val

            if not has_open and not exact_unrealized and not self._barrier.is_live:
                self._flat_bar_streak += 1
                self._flat_cash_total = total_eq
                if self._flat_bar_streak >= 2:
                    self._flat_cash_valid = True
        else:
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
                        meta = self._get_inst_meta(idx)
                        px = self._latest_mark_price(idx)
                        if meta is not None and _isfinite(px) and px > 0.0:
                            holdings_val += sqty * _unit_notional_fast(meta, px)
                    total_eq += cash + holdings_val
                else:
                    unreal_map = self.portfolio.unrealized_pnls(venue)
                    unreal_money = unreal_map.get(quote_ccy) if unreal_map else None
                    u_val = float(unreal_money.as_double()) if unreal_money is not None else 0.0
                    total_eq += cash + u_val

        if cache_ts_event >= 0:
            self._step_equity_ts = cache_ts_event
            self._step_equity_val = total_eq
        return total_eq

    def _current_gross_notional(self) -> float:
        if self._venue_meta_list is not None and not self._open_inst_ids:
            return 0.0
        gross = 0.0
        for idx, iid in enumerate(self._tradable_inst_ids):
            if self._venue_meta_list is not None and iid not in self._open_inst_ids:
                continue
            net_qty = abs(float(self.portfolio.net_position(iid)))
            if net_qty <= 1e-12:
                continue
            meta = self._get_inst_meta(idx)
            px = self._latest_mark_price(idx)
            if meta is not None and _isfinite(px) and px > 0.0:
                gross += net_qty * _unit_notional_fast(meta, px)
        return gross

    def _build_portfolio_context(
        self,
        ts_event: int,
        *,
        equity: float,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        if self._precomp_active and self._precomp_row >= 0:
            assert self._precomp_ohlcv_base is not None
            assert self._precomp_active_base is not None
            assert self._precomp_ffilled_base is not None
            row = self._precomp_row
            ohlcv_base = self._precomp_ohlcv_base[row]
            base_active = self._precomp_active_base[row]
            base_ffilled = self._precomp_ffilled_base[row]
        else:
            base_idx = self._tape.base_tf_idx
            ohlcv_base = self._tape.ohlcv[base_idx]
            base_active = self._tape.step_active[base_idx]
            base_ffilled = self._tape.bar_is_ffilled[base_idx]

        reuse_snaps = self._last_model_bar_ts == ts_event
        cached_bars = self._last_model_bars if reuse_snaps else None
        cached_aux = self._last_model_aux if reuse_snaps else None
        has_aux = bool(self._tape.aux_name_to_col)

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
            pos_map[sym] = float(signed_qtys[idx]) if signed_qtys is not None else 0.0
            act_w_map[sym] = float(actual_weights[idx]) if actual_weights is not None else 0.0
            if is_act:
                snap = cached_bars.get(sym) if cached_bars is not None else None
                if snap is None:
                    snap = _bar_snapshot_from_row(
                        ohlcv_base, idx, is_ffilled=bool(base_ffilled[idx])
                    )
                close_map[sym] = snap.close
                vol_map[sym] = snap.volume
                bars_map[sym] = snap
                if cached_aux is not None:
                    aux_map[sym] = cached_aux.get(sym, _EMPTY_FLOAT_MAP)
                elif has_aux:
                    sym_aux = self._extract_sym_aux(ohlcv_base, idx)
                    aux_map[sym] = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                else:
                    aux_map[sym] = _EMPTY_FLOAT_MAP
            else:
                close_map[sym] = _NAN
                vol_map[sym] = 0.0
                aux_map[sym] = _EMPTY_FLOAT_MAP

        hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = (
            MappingProxyType({sym: tuple(self._bar_history[sym]) for sym in self._tradable_symbols})
            if self._model_history_window > 0
            else _EMPTY_HISTORY_MAP
        )
        return PortfolioContext(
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

    def _build_reduce_only_market(
        self,
        inst: Any,
        iid: InstrumentId,
        signed_pos: float,
        qty_abs: float | None = None,
        *,
        meta: _InstMeta | None = None,
    ) -> Any | None:
        raw = abs(signed_pos) if qty_abs is None else qty_abs
        if meta is not None:
            _, qty_obj = _quantize_qty_down_fast(meta, raw)
        else:
            _, qty_obj = _quantize_qty_down(inst, raw)
        if qty_obj is None:
            return None
        return self.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.SELL if signed_pos > 0.0 else OrderSide.BUY,
            quantity=qty_obj,
            reduce_only=True,
        )

    def _make_contingent_limit(
        self,
        *,
        iid: InstrumentId,
        cid: ClientOrderId,
        side: OrderSide,
        quantity: Quantity,
        price: Price,
        tif: TimeInForce,
        post_only: bool,
        reduce_only: bool,
        now_ns: int,
        contingency_type: Any,
        order_list_id: Any,
        expire_time: int | None = None,
        linked_order_ids: list[ClientOrderId] | None = None,
        parent_order_id: ClientOrderId | None = None,
    ) -> LimitOrder:
        assert self.trader_id is not None
        return LimitOrder(
            trader_id=self.trader_id,
            strategy_id=self.strategy_id,
            instrument_id=iid,
            client_order_id=cid,
            order_side=side,
            quantity=quantity,
            price=price,
            time_in_force=tif,
            post_only=post_only,
            reduce_only=reduce_only,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=now_ns,
            expire_time=expire_time,
            contingency_type=contingency_type,
            order_list_id=order_list_id,
            linked_order_ids=linked_order_ids,
            parent_order_id=parent_order_id,
        )

    def _make_contingent_stop(
        self,
        *,
        iid: InstrumentId,
        cid: ClientOrderId,
        side: OrderSide,
        quantity: Quantity,
        trigger_price: Price,
        tif: TimeInForce,
        reduce_only: bool,
        now_ns: int,
        contingency_type: Any,
        order_list_id: Any,
        expire_time: int | None = None,
        linked_order_ids: list[ClientOrderId] | None = None,
        parent_order_id: ClientOrderId | None = None,
    ) -> StopMarketOrder:
        assert self.trader_id is not None
        return StopMarketOrder(
            trader_id=self.trader_id,
            strategy_id=self.strategy_id,
            instrument_id=iid,
            client_order_id=cid,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            trigger_type=TriggerType.DEFAULT,
            time_in_force=tif,
            reduce_only=reduce_only,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=now_ns,
            expire_time=expire_time,
            contingency_type=contingency_type,
            order_list_id=order_list_id,
            linked_order_ids=linked_order_ids,
            parent_order_id=parent_order_id,
        )

    def _safe_cancel_order(self, cid: ClientOrderId | None) -> None:
        if cid is None:
            return
        if self.cache.is_order_open(cid) and not self.cache.is_order_pending_cancel_local(cid):
            self.cancel_order(cid)

    def _safe_modify_order(
        self,
        cid: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        price: Price | None = None,
        trigger_price: Price | None = None,
    ) -> bool:
        """Issue ``modify_order`` only when at least one requested field actually changes."""
        order_fn = getattr(self.cache, "order", None)
        if order_fn is not None:
            ord_obj = order_fn(cid)
            if ord_obj is not None:
                q_same = quantity is None or ord_obj.quantity == quantity
                p_same = price is None or getattr(ord_obj, "price", None) == price
                tp_same = (
                    trigger_price is None
                    or getattr(ord_obj, "trigger_price", None) == trigger_price
                )
                if q_same and p_same and tp_same:
                    return False
        kwargs: dict[str, Any] = {}
        if quantity is not None:
            kwargs["quantity"] = quantity
        if price is not None:
            kwargs["price"] = price
        if trigger_price is not None:
            kwargs["trigger_price"] = trigger_price
        if not kwargs:
            return False
        self.modify_order(cid, **kwargs)
        return True

    def _cancel_lifecycle_orders(self, ctx: LifecycleContext) -> None:
        for cid in (ctx.entry_order_id, ctx.sl_order_id, ctx.tp_order_id, ctx.trail_order_id):
            self._safe_cancel_order(cid)

    def _handle_position_flat(self, idx: int, ts_event: int) -> None:
        rev = self._lifecycles[idx].on_position_flat()
        if rev is not None:
            self._submit_mode_a_entry(idx=idx, side=rev, ts_event=ts_event)

    def _is_order_fully_filled(self, cid: ClientOrderId) -> bool:
        ord_obj = self.cache.order(cid)
        return ord_obj is None or float(ord_obj.leaves_qty.as_double()) <= 1e-12

    def _resolve_tradable_idx(self, cid: ClientOrderId, inst_id: InstrumentId) -> int | None:
        idx = self._order_to_tradable_idx.get(cid)
        return idx if idx is not None else self._inst_id_to_tradable_idx.get(inst_id)

    # --- Mode A Execution & OMS Event Routing ---

    def _read_bool_signal(self, slot_id: int | None, sym_idx: int) -> bool:
        if slot_id is None:
            return False
        if self._precomp_active and self._precomp_row >= 0:
            return self._precomp_blists[slot_id][sym_idx][self._precomp_row]
        return bool(self._tape.bbuf[slot_id, sym_idx])

    def _read_float_signal(self, slot_id: int | None, sym_idx: int) -> float:
        if slot_id is None:
            return _NAN
        if self._precomp_active and self._precomp_row >= 0:
            return self._precomp_flists[slot_id][sym_idx][self._precomp_row]
        return float(self._tape.fbuf[slot_id, sym_idx])

    def _evaluate_mode_a(self, ts_event: int) -> None:
        plan = self._plan
        precomp = self._precomp_active and self._precomp_row >= 0
        prow = self._precomp_row
        lifecycles = self._lifecycles
        long_en_slot = plan.long_enter_slot
        long_ex_slot = plan.long_exit_slot
        short_en_slot = plan.short_enter_slot
        short_ex_slot = plan.short_exit_slot
        uni_slot = plan.universe_where_slot

        # Ultra-fast path for single-asset Mode A when flat (the ~80%+ common case)
        if len(lifecycles) == 1:
            if precomp:
                if not self._sa_active[prow]:
                    return
                lfsm0 = lifecycles[0]
                if lfsm0.ctx.state is LifecycleState.FLAT_READY:
                    if self._sa_uni is not None and not self._sa_uni[prow]:
                        return
                    long_en = self._sa_long_en[prow] if self._sa_long_en is not None else False
                    short_en = self._sa_short_en[prow] if self._sa_short_en is not None else False
                    if not long_en and not short_en:
                        return
                    if long_en and short_en:
                        self._diagnostics["conflict_skips"] += 1
                        return
                    if plan.rank_by_slot is not None and not _isfinite(
                        self._precomp_flists[plan.rank_by_slot][0][prow]
                    ):
                        return
                    size_spec = self._spec.size_spec
                    assert size_spec is not None
                    if size_spec.max_slots is not None and size_spec.max_slots <= 0:
                        return
                    self._submit_mode_a_entry(
                        idx=0, side=OrderSide.BUY if long_en else OrderSide.SELL, ts_event=ts_event
                    )
                    return
                # Open/working/lockout single-asset precomputed path
                long_en = self._sa_long_en[prow] if self._sa_long_en is not None else False
                long_ex = self._sa_long_ex[prow] if self._sa_long_ex is not None else False
                short_en = self._sa_short_en[prow] if self._sa_short_en is not None else False
                short_ex = self._sa_short_ex[prow] if self._sa_short_ex is not None else False
                started_lockout = lfsm0.ctx.state is LifecycleState.FLAT_LOCKOUT
                decision, conflict = lfsm0.on_step(
                    ts_event=ts_event,
                    long_enter=long_en,
                    long_exit=long_ex,
                    short_enter=short_en,
                    short_exit=short_ex,
                )
                if not started_lockout:
                    if conflict:
                        self._diagnostics["conflict_skips"] += 1
                    act = decision.action
                    if act is LifecycleActionKind.NONE:
                        if (
                            self._has_dynamic_tp_or_scaleout
                            and lfsm0.ctx.state is LifecycleState.OPEN_PROTECTED
                        ):
                            self._check_mode_a_dynamic_targets_and_scale_out(0, ts_event)
                    elif act is LifecycleActionKind.CANCEL_EXPIRED_ENTRY:
                        self._safe_cancel_order(lfsm0.ctx.entry_order_id)
                    elif act is LifecycleActionKind.CLOSE_SIGNAL:
                        self._diagnostics["signal_exits"] += 1
                        self._close_mode_a_position(0, reverse_to=None)
                    elif act is LifecycleActionKind.CLOSE_MAX_HOLD:
                        self._diagnostics["max_hold_exits"] += 1
                        self._close_mode_a_position(0, reverse_to=None)
                    elif act is LifecycleActionKind.CLOSE_SESSION_FLATTEN:
                        self._diagnostics["session_flattens"] += 1
                        self._close_mode_a_position(0, reverse_to=None)
                    elif act is LifecycleActionKind.REVERSE_POSITION:
                        self._diagnostics["signal_exits"] += 1
                        self._close_mode_a_position(0, reverse_to=decision.target_side)
                    return
            else:
                base_active0 = self._tape.step_active[self._tape.base_tf_idx]
                if not base_active0[0]:
                    return
                lfsm0 = lifecycles[0]
                if lfsm0.ctx.state is LifecycleState.FLAT_READY:
                    if uni_slot is not None and not self._read_bool_signal(uni_slot, 0):
                        return
                    long_en = self._read_bool_signal(long_en_slot, 0)
                    short_en = self._read_bool_signal(short_en_slot, 0)
                    if not long_en and not short_en:
                        return
                    if long_en and short_en:
                        self._diagnostics["conflict_skips"] += 1
                        return
                    if plan.rank_by_slot is not None and not _isfinite(
                        self._read_float_signal(plan.rank_by_slot, 0)
                    ):
                        return
                    size_spec = self._spec.size_spec
                    assert size_spec is not None
                    if size_spec.max_slots is not None and size_spec.max_slots <= 0:
                        return
                    self._submit_mode_a_entry(
                        idx=0, side=OrderSide.BUY if long_en else OrderSide.SELL, ts_event=ts_event
                    )
                    return

        if precomp:
            act_lists = self._precomp_active_lists
            blists = self._precomp_blists
            flists = self._precomp_flists
            le_cols = blists[long_en_slot] if long_en_slot is not None else None
            lx_cols = blists[long_ex_slot] if long_ex_slot is not None else None
            se_cols = blists[short_en_slot] if short_en_slot is not None else None
            sx_cols = blists[short_ex_slot] if short_ex_slot is not None else None
            u_cols = blists[uni_slot] if uni_slot is not None else None
            r_cols = flists[plan.rank_by_slot] if plan.rank_by_slot is not None else None
            base_active = None
        else:
            act_lists = ()
            le_cols = lx_cols = se_cols = sx_cols = u_cols = None
            r_cols = None
            base_active = self._tape.step_active[self._tape.base_tf_idx]

        eligible_flat_indices: list[int] = []
        has_dyn_so = self._has_dynamic_tp_or_scaleout

        # Pass 1: Process open, working, and lockout symbols first (same-bar exit > enter)
        for idx, lfsm in enumerate(lifecycles):
            if precomp:
                if not act_lists[idx][prow]:
                    continue
            else:
                assert base_active is not None
                if not base_active[idx]:
                    continue

            state = lfsm.ctx.state
            if state is LifecycleState.FLAT_READY:
                eligible_flat_indices.append(idx)
                continue

            if precomp:
                long_en = le_cols[idx][prow] if le_cols is not None else False
                long_ex = lx_cols[idx][prow] if lx_cols is not None else False
                short_en = se_cols[idx][prow] if se_cols is not None else False
                short_ex = sx_cols[idx][prow] if sx_cols is not None else False
            else:
                long_en = self._read_bool_signal(long_en_slot, idx)
                long_ex = self._read_bool_signal(long_ex_slot, idx)
                short_en = self._read_bool_signal(short_en_slot, idx)
                short_ex = self._read_bool_signal(short_ex_slot, idx)

            started_lockout = state is LifecycleState.FLAT_LOCKOUT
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

            act = decision.action
            if act is LifecycleActionKind.NONE:
                if has_dyn_so and lfsm.ctx.state is LifecycleState.OPEN_PROTECTED:
                    self._check_mode_a_dynamic_targets_and_scale_out(idx, ts_event)
            elif act is LifecycleActionKind.CANCEL_EXPIRED_ENTRY:
                self._safe_cancel_order(lfsm.ctx.entry_order_id)
            elif act is LifecycleActionKind.CLOSE_SIGNAL:
                self._diagnostics["signal_exits"] += 1
                self._close_mode_a_position(idx, reverse_to=None)
            elif act is LifecycleActionKind.CLOSE_MAX_HOLD:
                self._diagnostics["max_hold_exits"] += 1
                self._close_mode_a_position(idx, reverse_to=None)
            elif act is LifecycleActionKind.CLOSE_SESSION_FLATTEN:
                self._diagnostics["session_flattens"] += 1
                self._close_mode_a_position(idx, reverse_to=None)
            elif act is LifecycleActionKind.REVERSE_POSITION:
                self._diagnostics["signal_exits"] += 1
                self._close_mode_a_position(idx, reverse_to=decision.target_side)

        # Pass 2: Rank & size new entries among symbols that began the step flat
        if not eligible_flat_indices:
            return

        size_spec = self._spec.size_spec
        assert size_spec is not None

        candidates: list[tuple[float, str, int, OrderSide]] = []
        id_strs = self._tradable_inst_id_strs
        rank_slot = plan.rank_by_slot
        for idx in eligible_flat_indices:
            lf_ctx = lifecycles[idx].ctx
            st = lf_ctx.state
            if st is not LifecycleState.FLAT_READY and st is not LifecycleState.FLAT_LOCKOUT:
                continue
            if precomp:
                if u_cols is not None and not u_cols[idx][prow]:
                    continue
                long_en = le_cols[idx][prow] if le_cols is not None else False
                short_en = se_cols[idx][prow] if se_cols is not None else False
            else:
                if uni_slot is not None and not self._read_bool_signal(uni_slot, idx):
                    continue
                long_en = self._read_bool_signal(long_en_slot, idx)
                short_en = self._read_bool_signal(short_en_slot, idx)
            if st is LifecycleState.FLAT_LOCKOUT:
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
            if rank_slot is not None:
                rank_val = (
                    r_cols[idx][prow]
                    if (precomp and r_cols is not None)
                    else self._read_float_signal(rank_slot, idx)
                )
                if not _isfinite(rank_val):
                    continue
                sort_score = -rank_val
            else:
                sort_score = 0.0
            candidates.append((sort_score, id_strs[idx], idx, side))

        if not candidates:
            return

        if rank_slot is not None or len(candidates) > 1:
            candidates.sort(key=lambda item: (item[0], item[1]))

        max_slots = size_spec.max_slots
        for _, _, idx, side in candidates:
            if max_slots is not None:
                occupied = sum(1 for lf in lifecycles if lf.occupies_slot)
                if occupied >= max_slots:
                    break
            self._submit_mode_a_entry(idx=idx, side=side, ts_event=ts_event)

    def _eval_target_hit(
        self,
        rule: PriceRule | None,
        slot: int | None,
        idx: int,
        side: OrderSide,
        avg_entry_px: float,
        close_px: float,
    ) -> tuple[bool, float]:
        if rule is None:
            return False, math.nan
        px = _resolve_target_price_unrestricted(
            rule.kind, self._read_float_signal(slot, idx), side, avg_entry_px
        )
        if not math.isfinite(px) or px <= 0.0:
            return False, math.nan
        hit = (close_px >= px) if side is OrderSide.BUY else (close_px <= px)
        return hit, px

    def _check_mode_a_dynamic_targets_and_scale_out(self, idx: int, ts_event: int) -> None:
        """Evaluate dynamic ``take_profit(..., dynamic=True)`` and optional 2-leg ``scale_out``."""
        ctx = self._lifecycles[idx].ctx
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

        def _pick[T](shared: T | None, long_v: T | None, short_v: T | None) -> T | None:
            return shared if shared is not None else (long_v if is_long else short_v)

        # 1. Dynamic take_profit(..., dynamic=True)
        if self._spec.take_profit_dynamic and self._spec.take_profit_rule is not None:
            hit_tp, tp_px = self._eval_target_hit(
                self._spec.take_profit_rule,
                self._plan.take_profit_slot,
                idx,
                ctx.side,
                ctx.avg_entry_px,
                close_px,
            )
            if hit_tp:
                self._diagnostics["tp_hits"] += 1
                self._close_mode_a_position(idx, reverse_to=None)
                return
            if (
                math.isfinite(tp_px)
                and ctx.tp_order_id is not None
                and self.cache.is_order_open(ctx.tp_order_id)
            ):
                self._safe_modify_order(ctx.tp_order_id, price=inst.make_price(tp_px))

        # 2. Optional 2-leg scale_out
        so: ScaleOutSpec | None = self._spec.scale_out_spec
        if so is None:
            return

        net_qty = abs(float(self.portfolio.net_position(iid)))
        if net_qty <= 1e-12:
            return
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY

        # Leg 1 partial scale-out
        t1_rule = _pick(so.target, so.long_target, so.short_target)
        t1_slot = _pick(
            self._plan.scale_out_target_slot,
            self._plan.scale_out_long_target_slot,
            self._plan.scale_out_short_target_slot,
        )
        if not ctx.scale_out_done and ctx.scale_out_order_id is None and t1_rule is not None:
            hit_t1, _ = self._eval_target_hit(
                t1_rule, t1_slot, idx, ctx.side, ctx.avg_entry_px, close_px
            )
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
                if ctx.sl_order_id is not None and self.cache.is_order_open(ctx.sl_order_id):
                    self._safe_modify_order(ctx.sl_order_id, quantity=rem_obj)
                ctx.protected_qty = rem_f
                self.submit_order(trim_ord)

        # Breakeven stop adjustment
        if not ctx.be_moved:
            be_slot = _pick(
                self._plan.scale_out_be_trigger_slot,
                self._plan.scale_out_long_be_trigger_slot,
                self._plan.scale_out_short_be_trigger_slot,
            )
            if be_slot is not None:
                be_val = self._read_float_signal(be_slot, idx)
                be_triggered = (
                    math.isfinite(be_val)
                    and be_val > 0.0
                    and ((close_px >= be_val) if is_long else (close_px <= be_val))
                )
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
                            self._safe_modify_order(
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
        runner_rule = _pick(so.runner_target, so.long_runner_target, so.short_runner_target)
        runner_slot = _pick(
            self._plan.scale_out_runner_target_slot,
            self._plan.scale_out_long_runner_target_slot,
            self._plan.scale_out_short_runner_target_slot,
        )
        if ctx.scale_out_done and runner_rule is not None:
            hit_runner, _ = self._eval_target_hit(
                runner_rule, runner_slot, idx, ctx.side, ctx.avg_entry_px, close_px
            )
            if hit_runner:
                self._diagnostics["tp_hits"] += 1
                self._close_mode_a_position(idx, reverse_to=None)

    def _close_mode_a_position(self, idx: int, *, reverse_to: OrderSide | None) -> None:
        lfsm = self._lifecycles[idx]
        iid = self._tradable_inst_ids[idx]
        meta = self._get_inst_meta(idx)
        if meta is None:
            return

        self._cancel_lifecycle_orders(lfsm.ctx)

        net_qty = float(self.portfolio.net_position(iid))
        if abs(net_qty) <= 1e-12:
            self._handle_position_flat(idx, int(self.clock.timestamp_ns()))
            return

        close_order = self._build_reduce_only_market(meta.inst, iid, net_qty, meta=meta)
        if close_order is None:
            return
        self._step_equity_ts = -1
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
                else _NAN
            ),
            tp_kind=tp_rule.kind if tp_rule is not None else None,
            tp_val=(
                self._read_float_signal(plan.take_profit_slot, idx)
                if tp_rule is not None
                else _NAN
            ),
            trail_kind=tr_rule.kind if tr_rule is not None else None,
            trail_val=(
                self._read_float_signal(plan.trailing_stop_slot, idx)
                if tr_rule is not None
                else _NAN
            ),
        )

    def _compute_mode_a_qty(
        self,
        *,
        idx: int,
        inst: Any,
        entry_ref_px: float,
        sl_px: float,
        meta: _InstMeta | None = None,
    ) -> Quantity | None:
        size_spec = self._spec.size_spec
        assert size_spec is not None
        equity = self._compute_portfolio_equity()
        if equity <= 0.0 or not _isfinite(entry_ref_px) or entry_ref_px <= 0.0:
            return None

        unit_not = (
            _unit_notional_fast(meta, entry_ref_px)
            if meta is not None
            else _unit_notional(inst, entry_ref_px)
        )
        if not _isfinite(unit_not) or unit_not <= 0.0:
            return None

        rem_gross = max(0.0, equity * size_spec.max_gross - self._current_gross_notional())
        if rem_gross <= 0.0:
            return None

        match size_spec.kind:
            case SizeKind.PCT_EQUITY:
                pct = self._read_float_signal(self._plan.size_slot, idx)
                if not _isfinite(pct) or pct <= 0.0:
                    return None
                raw_qty = min(equity * pct, rem_gross) / unit_not

            case SizeKind.QTY:
                fixed_qty = self._read_float_signal(self._plan.size_slot, idx)
                if not _isfinite(fixed_qty) or fixed_qty <= 0.0:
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
                if not _isfinite(risk_pct) or risk_pct <= 0.0 or not _isfinite(sl_px):
                    return None
                stop_dist = abs(entry_ref_px - sl_px)
                if stop_dist <= 0.0:
                    return None
                mult = meta.multiplier if meta is not None else _instrument_multiplier(inst)
                is_inv = (
                    meta.is_inverse
                    if meta is not None
                    else bool(getattr(inst, "is_inverse", False))
                )
                loss_per_unit = (
                    mult * stop_dist / (entry_ref_px * sl_px) if is_inv else stop_dist * mult
                )
                if loss_per_unit <= 0.0:
                    return None
                raw_qty = min((equity * risk_pct) / loss_per_unit, rem_gross / unit_not)

        if meta is not None:
            qty_f, qty_obj = _quantize_qty_down_fast(meta, raw_qty)
            ok_min = qty_obj is not None and _meets_min_limits_fast(meta, qty_f, entry_ref_px)
        else:
            qty_f, qty_obj = _quantize_qty_down(inst, raw_qty)
            ok_min = qty_obj is not None and _meets_min_limits(inst, qty_f, entry_ref_px)
        if not ok_min:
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
        meta = self._get_inst_meta(idx)
        if meta is None:
            return
        inst = meta.inst

        close_px = self._latest_mark_price(idx)
        if not _isfinite(close_px) or close_px <= 0.0:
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
            raw_ord_px = _eval_entry_order_price(
                order_spec.kind,
                order_spec.price.kind,
                self._read_float_signal(px_slot, idx),
                side,
                close_px,
            )
            if not _isfinite(raw_ord_px) or raw_ord_px <= 0.0:
                return
            entry_ref_px = float(inst.make_price(raw_ord_px).as_double())

        frozen = self._capture_frozen_risk(idx)

        sl_f = (
            _compute_sl_price(frozen.sl_kind, frozen.sl_val, side, entry_ref_px)
            if frozen.sl_kind is not None
            else _NAN
        )
        if frozen.sl_kind is not None and not _isfinite(sl_f):
            return
        tp_f = (
            _compute_tp_price(frozen.tp_kind, frozen.tp_val, side, entry_ref_px)
            if frozen.tp_kind is not None
            else _NAN
        )
        if frozen.tp_kind is not None and not _isfinite(tp_f):
            return
        if frozen.trail_kind is not None and (
            not _isfinite(frozen.trail_val) or frozen.trail_val <= 0.0
        ):
            return

        qty_obj = self._compute_mode_a_qty(
            idx=idx, inst=inst, entry_ref_px=entry_ref_px, sl_px=sl_f, meta=meta
        )
        if qty_obj is None:
            return
        self._step_equity_ts = -1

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
            sl_px_obj = inst.make_price(sl_f) if frozen.sl_kind is not None else None
            tp_px_obj = inst.make_price(tp_f) if frozen.tp_kind is not None else None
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
                child_cid = sl_cid if sl_cid is not None else tp_cid
                assert child_cid is not None
                ol_id = self.order_factory.generate_order_list_id()
                now_ns = int(self.clock.timestamp_ns())
                exit_side = OrderSide.SELL if side is OrderSide.BUY else OrderSide.BUY

                if entry_type is OrderType.LIMIT:
                    assert entry_px is not None
                    oto_entry: Any = self._make_contingent_limit(
                        iid=iid,
                        cid=entry_cid,
                        side=side,
                        quantity=qty_obj,
                        price=entry_px,
                        tif=tif,
                        post_only=order_spec.post_only,
                        reduce_only=False,
                        now_ns=now_ns,
                        expire_time=deadline_ns,
                        contingency_type=ContingencyType.OTO,
                        order_list_id=ol_id,
                        linked_order_ids=[child_cid],
                    )
                else:
                    assert entry_trig is not None
                    oto_entry = self._make_contingent_stop(
                        iid=iid,
                        cid=entry_cid,
                        side=side,
                        quantity=qty_obj,
                        trigger_price=entry_trig,
                        tif=tif,
                        reduce_only=False,
                        now_ns=now_ns,
                        expire_time=deadline_ns,
                        contingency_type=ContingencyType.OTO,
                        order_list_id=ol_id,
                        linked_order_ids=[child_cid],
                    )

                if sl_px_obj is not None:
                    oto_child: Any = self._make_contingent_stop(
                        iid=iid,
                        cid=child_cid,
                        side=exit_side,
                        quantity=qty_obj,
                        trigger_price=sl_px_obj,
                        tif=TimeInForce.GTC,
                        reduce_only=True,
                        now_ns=now_ns,
                        contingency_type=ContingencyType.NO_CONTINGENCY,
                        order_list_id=ol_id,
                        parent_order_id=entry_cid,
                    )
                else:
                    assert tp_px_obj is not None
                    oto_child = self._make_contingent_limit(
                        iid=iid,
                        cid=child_cid,
                        side=exit_side,
                        quantity=qty_obj,
                        price=tp_px_obj,
                        tif=TimeInForce.GTC,
                        post_only=False,
                        reduce_only=True,
                        now_ns=now_ns,
                        contingency_type=ContingencyType.NO_CONTINGENCY,
                        order_list_id=ol_id,
                        parent_order_id=entry_cid,
                    )
                contingent_orders = [oto_entry, oto_child]

            for cid in (entry_cid, sl_cid, tp_cid):
                if cid is not None:
                    self._order_to_tradable_idx[cid] = idx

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
                    self._safe_modify_order(cid, quantity=qty_obj)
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
                    self._safe_modify_order(ctx.sl_order_id, quantity=qty_obj, trigger_price=sl_px)
                    resized_any = True
                if ctx.tp_order_id is not None and self.cache.is_order_open(ctx.tp_order_id):
                    self._safe_modify_order(ctx.tp_order_id, quantity=qty_obj, price=tp_px)
                    resized_any = True
                if resized_any:
                    ctx.protected_qty = qty_f
            elif sl_px is not None and tp_px is not None:
                sl_cid = self.order_factory.generate_client_order_id()
                tp_cid = self.order_factory.generate_client_order_id()
                ol_id = self.order_factory.generate_order_list_id()
                now_ns = int(self.clock.timestamp_ns())
                sl_ord = self._make_contingent_stop(
                    iid=iid,
                    cid=sl_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    trigger_price=sl_px,
                    tif=TimeInForce.GTC,
                    reduce_only=True,
                    now_ns=now_ns,
                    contingency_type=ContingencyType.OCO,
                    order_list_id=ol_id,
                    linked_order_ids=[tp_cid],
                )
                tp_ord = self._make_contingent_limit(
                    iid=iid,
                    cid=tp_cid,
                    side=exit_side,
                    quantity=qty_obj,
                    price=tp_px,
                    tif=TimeInForce.GTC,
                    post_only=False,
                    reduce_only=True,
                    now_ns=now_ns,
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
                self._safe_modify_order(ctx.trail_order_id, quantity=qty_obj)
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
        # Ultra-fast skip on non-rebalance bars when no stop-loss / session-flatten work exists
        every_ns = self._every_ns
        if (
            self._spec.stop_loss_spec is None
            and self._spec.session_flatten_spec is None
            and every_ns is not None
            and not _is_timeframe_boundary(ts_event, every_ns)
        ):
            return

        # 1. Evaluate in-process Mode B emergency .stop_loss(...) on every base step
        if self._spec.stop_loss_spec is not None:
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
                    close_ord = self._build_reduce_only_market(inst, iid, sqty)
                    if close_ord is not None:
                        self.submit_order(close_ord)
                        flattened_any = True
                if flattened_any:
                    self._diagnostics["session_flattens"] += 1
                    return

        # 2. Check if ts_event is a scheduled every= rebalance boundary
        if every_ns is not None and not _is_timeframe_boundary(ts_event, every_ns):
            return

        w_spec = self._spec.weights_spec
        assert w_spec is not None
        plan = self._plan
        precomp = self._precomp_active and self._precomp_row >= 0
        prow = self._precomp_row
        if precomp:
            assert self._precomp_active_base is not None
            assert self._precomp_stale_base is not None
            base_active = self._precomp_active_base[prow]
            base_stale = self._precomp_stale_base[prow]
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
                if not _isfinite(self._read_float_signal(sid, idx)):
                    return

        # Cancel stale orders if a previous rebalance cycle is still in-flight
        if self._rebalancer.ctx.phase is not RebalancePhase.IDLE:
            self._cancel_rebalance_timeout_timer()
            for stale_cid in self._rebalancer.reset_to_idle():
                self._safe_cancel_order(stale_cid)

        equity = self._compute_portfolio_equity(ts_event)
        if equity <= 0.0:
            return

        actual_weights = self._mb_actual_weights
        signed_qtys = self._mb_signed_qtys
        mark_prices = self._mb_mark_prices
        actual_weights.fill(0.0)
        signed_qtys.fill(0.0)
        mark_prices.fill(_NAN)
        has_open = self._venue_meta_list is None or bool(self._open_inst_ids)
        open_ids = self._open_inst_ids
        use_pos_state = (
            self._venue_meta_list is not None
            and self._open_pos_state_valid
            and not self._open_pos_state_dirty
            and len(self._open_pos_state) == len(open_ids)
        )
        open_pos_state = self._open_pos_state
        precomp_close = self._precomp_close_lists if precomp else None
        inv_eq = 1.0 / equity
        for idx, iid in enumerate(self._tradable_inst_ids):
            px = (
                precomp_close[idx][prow]
                if precomp_close is not None
                else self._latest_mark_price(idx)
            )
            if not (_isfinite(px) and px > 0.0):
                px = self._latest_mark_price(idx)
            mark_prices[idx] = px
            if has_open:
                if use_pos_state:
                    pst = open_pos_state.get(idx)
                    if pst is None:
                        continue
                    sqty = pst[0]
                elif self._venue_meta_list is not None and iid not in open_ids:
                    continue
                else:
                    sqty = float(self.portfolio.net_position(iid))
                signed_qtys[idx] = sqty
                if abs(sqty) > 1e-12 and _isfinite(px) and px > 0.0:
                    meta = self._get_inst_meta(idx)
                    if meta is not None:
                        actual_weights[idx] = (sqty * _unit_notional_fast(meta, px)) * inv_eq

        raw_weights = self._mb_raw_weights
        skip_leg = self._mb_skip_leg
        force_flatten = self._mb_force_flatten
        raw_weights.fill(0.0)
        skip_leg.fill(False)
        force_flatten.fill(False)

        model_targets: Mapping[str, float] | None = None
        if w_spec.is_model:
            assert self._portfolio_model is not None
            ctx = self._build_portfolio_context(
                ts_event, equity=equity, signed_qtys=signed_qtys, actual_weights=actual_weights
            )
            model_targets = self._portfolio_model.target_weights(ctx)

        uni_slot = plan.universe_where_slot
        w_slot = plan.weights_slot
        for idx, sym in enumerate(self._tradable_symbols):
            if base_stale[idx]:
                if abs(float(signed_qtys[idx])) > 1e-12:
                    raw_weights[idx] = 0.0
                    force_flatten[idx] = True
                else:
                    skip_leg[idx] = True
                continue
            if w_spec.is_dict:
                raw_weights[idx] = self._read_float_signal(plan.leg_weight_slots[sym], idx)
                continue
            if not base_active[idx]:
                skip_leg[idx] = True
                continue
            if uni_slot is not None and not self._read_bool_signal(uni_slot, idx):
                raw_weights[idx] = 0.0
                continue
            if model_targets is not None:
                val = float(model_targets.get(sym, 0.0))
            else:
                assert w_slot is not None
                val = self._read_float_signal(w_slot, idx)
            raw_weights[idx] = val if _isfinite(val) else 0.0

        eff_weights = self._mb_eff_weights
        eff_weights.fill(0.0)
        rebal_legs = self._rebalancer.ctx.legs
        resolve_eff = self._rebalancer.resolve_effective_weight
        for idx in range(num_legs):
            if rebal_legs[idx].stop_close_order_id is not None:
                skip_leg[idx] = True
            if skip_leg[idx]:
                continue
            if force_flatten[idx]:
                eff_weights[idx] = 0.0
                continue
            if rebal_legs[idx].state is StopCooldownState.ACTIVE:
                eff_weights[idx] = raw_weights[idx]
            else:
                eff_weights[idx] = resolve_eff(
                    leg_idx=idx,
                    raw_weight=float(raw_weights[idx]),
                    ts_event=ts_event,
                )

        # Apply DriftMode filter with hybrid relative band and always_close_zero override
        deltas = np.abs(eff_weights - actual_weights)
        active_leg = ~skip_leg
        if w_spec.always_close_zero:
            zero_close_mask = (
                active_leg & (np.abs(eff_weights) <= 1e-12) & (np.abs(actual_weights) > 1e-12)
            )
            force_mask = active_leg & (force_flatten | zero_close_mask)
        else:
            force_mask = active_leg & force_flatten
        leg_thresh = np.maximum(w_spec.drift, w_spec.rel_drift * np.abs(eff_weights))
        leg_exceeded = active_leg & (deltas >= leg_thresh) & (deltas > 1e-12)

        dm = w_spec.drift_mode
        if dm is DriftMode.PER_LEG:
            rebal_mask = force_mask | leg_exceeded
        elif dm is DriftMode.BASKET_MAX:
            rebal_mask = active_leg if bool(np.any(leg_exceeded)) else force_mask
        else:
            l1_d = float(deltas[active_leg].sum())
            l1_tgt = float(np.abs(eff_weights[active_leg]).sum())
            l1_thresh = max(w_spec.drift, w_spec.rel_drift * l1_tgt)
            rebal_mask = active_leg if (l1_d >= l1_thresh and l1_d > 1e-12) else force_mask

        if not bool(np.any(rebal_mask)):
            return

        # Partition into Phase 1 (reduce_only=True closes/trims) and Phase 2 (increases/opens)
        p1_orders: list[tuple[int, Any]] = []
        p2_targets: list[tuple[int, float]] = []

        for idx in range(num_legs):
            if not rebal_mask[idx]:
                continue
            meta = self._get_inst_meta(idx)
            px = float(mark_prices[idx])
            if meta is None or not _isfinite(px) or px <= 0.0:
                continue
            iid = self._tradable_inst_ids[idx]

            cur_qty = float(signed_qtys[idx])
            w_tgt = float(eff_weights[idx])
            w_act = float(actual_weights[idx])
            unit_not = _unit_notional_fast(meta, px)

            # Case A (flat) & Case B (sign flip): full reduce_only close in Phase 1
            is_flat_tgt = abs(w_tgt) <= 1e-12
            is_sign_flip = abs(cur_qty) > 1e-12 and (cur_qty * w_tgt < 0.0)
            if is_flat_tgt or is_sign_flip:
                if abs(cur_qty) > 1e-12:
                    ord_p1 = self._build_reduce_only_market(meta.inst, iid, cur_qty, meta=meta)
                    if ord_p1 is not None:
                        p1_orders.append((idx, ord_p1))
                if is_sign_flip:
                    p2_targets.append((idx, w_tgt))
                continue

            # Case C: Same direction exposure reduction -> Phase 1 reduce_only
            if abs(cur_qty) > 1e-12 and abs(w_tgt) < abs(w_act):
                tgt_abs_qty, _ = _quantize_qty_down_fast(meta, (equity * abs(w_tgt)) / unit_not)
                trim_f, trim_obj = _quantize_qty_down_fast(meta, abs(cur_qty) - tgt_abs_qty)
                if trim_obj is None or not _meets_min_limits_fast(meta, trim_f, px):
                    self._diagnostics["dust_skips"] += 1
                    continue
                ord_p1 = self.order_factory.market(
                    instrument_id=iid,
                    order_side=OrderSide.SELL if cur_qty > 0.0 else OrderSide.BUY,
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
            self._step_equity_ts = -1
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
                self._rebalancer.ctx.legs[leg_i].rebalance_px = float(mark_prices[leg_i])
                self.submit_order(ord_obj)
            self._rebalancer.ctx.dispatching_batch = False

            if not self._rebalancer.ctx.pending_p1_ids:
                self._execute_phase2_increases()
            elif self._rebalance_timeout_ns > 0:
                alert_name = f"naughty_rebal_timeout_{ts_event}"
                if alert_name in self.clock.timer_names():
                    self.clock.cancel_timer(alert_name)
                self.clock.set_time_alert_ns(
                    alert_name,
                    int(self.clock.timestamp_ns()) + self._rebalance_timeout_ns,
                    self._on_rebalance_timeout_alert,
                )
                self._rebalancer.ctx.timeout_alert_name = alert_name
        else:
            self._rebalancer.start_phase2_direct(ts_event=ts_event, p2_targets=p2_targets)
            submitted_any = self._execute_phase2_increases()
            if submitted_any:
                self._diagnostics["rebalances"] += 1

    def _cancel_rebalance_timeout_timer(self) -> None:
        _cancel_timer_if_active(self.clock, self._rebalancer.ctx.timeout_alert_name)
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
            meta = self._get_inst_meta(leg_i)
            px = self._latest_mark_price(leg_i)
            if meta is None or not _isfinite(px) or px <= 0.0:
                continue
            iid = self._tradable_inst_ids[leg_i]

            unit_not = _unit_notional_fast(meta, px)
            cur_qty = float(self.portfolio.net_position(iid))
            desired_signed_qty = (realized_eq * w_tgt) / unit_not
            delta_signed = desired_signed_qty - cur_qty
            # Phase 2 strictly increases magnitude in the direction of w_tgt
            if delta_signed * w_tgt <= 0.0:
                continue

            inc_f, inc_obj = _quantize_qty_down_fast(meta, abs(delta_signed))
            if inc_obj is None or not _meets_min_limits_fast(meta, inc_f, px):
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

        self._step_equity_ts = -1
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
        if sl_spec is None or sl_spec.rule.kind is PriceRuleKind.AT:
            return
        if self._venue_meta_list is not None and not self._open_inst_ids:
            return
        precomp = self._precomp_active and self._precomp_row >= 0
        prow = self._precomp_row
        sl_slot = self._plan.stop_loss_slot
        sl_rule_kind = sl_spec.rule.kind
        sl_ref = sl_spec.ref
        rebal_legs = self._rebalancer.ctx.legs

        if (
            self._venue_meta_list is not None
            and self._open_pos_state_valid
            and not self._open_pos_state_dirty
            and len(self._open_pos_state) == len(self._open_inst_ids)
        ):
            act_lists = self._precomp_active_lists if precomp else None
            close_lists = self._precomp_close_lists if precomp else None
            sl_cols = (
                self._precomp_flists[sl_slot] if (precomp and sl_slot is not None) else None
            )
            base_active = None if precomp else self._tape.step_active[self._tape.base_tf_idx]
            inst_ids = self._tradable_inst_ids

            for idx, (net_qty, avg_px_open) in list(self._open_pos_state.items()):
                if abs(net_qty) <= 1e-12:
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
                    else self._latest_mark_price(idx)
                )
                if not (_isfinite(close_px) and close_px > 0.0):
                    close_px = self._latest_mark_price(idx)
                    if not (_isfinite(close_px) and close_px > 0.0):
                        continue

                if sl_ref is StopRef.REBALANCE_PX:
                    ref_px = leg_ctx.rebalance_px
                    if not (_isfinite(ref_px) and ref_px > 0.0):
                        ref_px = avg_px_open
                else:
                    ref_px = avg_px_open if _isfinite(avg_px_open) else leg_ctx.rebalance_px

                sl_val = (
                    sl_cols[idx][prow]
                    if sl_cols is not None
                    else self._read_float_signal(sl_slot, idx)
                )
                side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
                sl_px = _compute_sl_price(sl_rule_kind, sl_val, side, ref_px)
                if not _isfinite(sl_px):
                    continue
                if not ((close_px <= sl_px) if net_qty > 0.0 else (close_px >= sl_px)):
                    continue

                meta = self._get_inst_meta(idx)
                if meta is None:
                    continue
                iid = inst_ids[idx]
                self.cancel_all_orders(iid)
                stop_ord = self._build_reduce_only_market(meta.inst, iid, net_qty, meta=meta)
                if stop_ord is None:
                    continue
                self._step_equity_ts = -1
                self._diagnostics["stop_hits"] += 1
                self._rebalancer.trigger_leg_stop(
                    leg_idx=idx,
                    position_sign=1 if net_qty > 0.0 else -1,
                    ts_event=ts_event,
                    close_order_id=stop_ord.client_order_id,
                )
                self.submit_order(stop_ord)
            return

        if precomp:
            assert self._precomp_active_base is not None
            base_active = self._precomp_active_base[prow]
        else:
            base_active = self._tape.step_active[self._tape.base_tf_idx]

        open_ids = self._open_inst_ids
        has_open_track = self._venue_meta_list is not None
        for idx, iid in enumerate(self._tradable_inst_ids):
            if has_open_track and iid not in open_ids:
                continue
            if not base_active[idx]:
                continue
            leg_ctx = rebal_legs[idx]
            if leg_ctx.stop_close_order_id is not None:
                continue

            net_qty = float(self.portfolio.net_position(iid))
            if abs(net_qty) <= 1e-12:
                continue

            close_px = self._latest_mark_price(idx)
            if not _isfinite(close_px) or close_px <= 0.0:
                continue

            match sl_ref:
                case StopRef.REBALANCE_PX:
                    ref_px = leg_ctx.rebalance_px
                    if not _isfinite(ref_px) or ref_px <= 0.0:
                        open_pos = self.cache.positions_open(
                            instrument_id=iid, strategy_id=self.strategy_id
                        )
                        ref_px = float(open_pos[0].avg_px_open) if open_pos else _NAN
                case StopRef.AVG_ENTRY:
                    open_pos = self.cache.positions_open(
                        instrument_id=iid, strategy_id=self.strategy_id
                    )
                    ref_px = float(open_pos[0].avg_px_open) if open_pos else leg_ctx.rebalance_px

            sl_val = self._read_float_signal(sl_slot, idx)
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            sl_px = _compute_sl_price(sl_rule_kind, sl_val, side, ref_px)
            if not _isfinite(sl_px):
                continue
            if not ((close_px <= sl_px) if net_qty > 0.0 else (close_px >= sl_px)):
                continue

            meta = self._get_inst_meta(idx)
            if meta is None:
                continue
            self.cancel_all_orders(iid)
            stop_ord = self._build_reduce_only_market(meta.inst, iid, net_qty, meta=meta)
            if stop_ord is None:
                continue
            self._step_equity_ts = -1
            self._diagnostics["stop_hits"] += 1
            self._rebalancer.trigger_leg_stop(
                leg_idx=idx,
                position_sign=1 if net_qty > 0.0 else -1,
                ts_event=ts_event,
                close_order_id=stop_ord.client_order_id,
            )
            self.submit_order(stop_ord)

    # --- Nautilus Order & Position Event Callbacks ---

    def on_order_filled(self, event: OrderFilled) -> None:
        self._step_equity_ts = -1
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
        self._open_pos_state_dirty = True
        cid = event.client_order_id
        match self._plan.mode:
            case StrategyMode.MODE_A:
                idx = self._resolve_tradable_idx(cid, event.instrument_id)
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
                elif cid == ctx.sl_order_id and self._is_order_fully_filled(cid):
                    self._diagnostics["stop_hits"] += 1
                    ctx.sl_order_id = None
                    self._safe_cancel_order(ctx.trail_order_id)
                elif cid == ctx.tp_order_id and self._is_order_fully_filled(cid):
                    self._diagnostics["tp_hits"] += 1
                    ctx.tp_order_id = None
                    self._safe_cancel_order(ctx.trail_order_id)
                elif cid == ctx.trail_order_id and self._is_order_fully_filled(cid):
                    self._diagnostics["trail_hits"] += 1
                    ctx.trail_order_id = None
                    self._safe_cancel_order(ctx.sl_order_id)
                    self._safe_cancel_order(ctx.tp_order_id)

            case StrategyMode.MODE_B:
                if self._is_order_fully_filled(cid) and self._rebalancer.on_order_terminal(cid):
                    self._cancel_rebalance_timeout_timer()
                    self._execute_phase2_increases()

    def _handle_terminal_nonfill_order(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        match self._plan.mode:
            case StrategyMode.MODE_A:
                idx = self._resolve_tradable_idx(cid, inst_id)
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
                        self._handle_position_flat(idx, int(self.clock.timestamp_ns()))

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
        self._step_equity_ts = -1
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
        self._open_pos_state_dirty = False
        self._open_inst_ids.add(event.instrument_id)
        idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
        if idx is not None:
            avg_px = float(event.avg_px_open)
            if idx in self._open_pos_state:
                self._open_pos_state_valid = False
            else:
                self._open_pos_state[idx] = (float(event.signed_qty), avg_px)
            if self._plan.mode is StrategyMode.MODE_B and not _isfinite(
                self._rebalancer.ctx.legs[idx].rebalance_px
            ):
                self._rebalancer.ctx.legs[idx].rebalance_px = avg_px

    def on_position_changed(self, event: PositionChanged) -> None:
        self._step_equity_ts = -1
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
        self._open_pos_state_dirty = False
        sqty = float(event.signed_qty)
        idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
        if abs(sqty) > 1e-12:
            self._open_inst_ids.add(event.instrument_id)
            if idx is not None:
                self._open_pos_state[idx] = (sqty, float(event.avg_px_open))
        else:
            self._open_inst_ids.discard(event.instrument_id)
            if idx is not None:
                self._open_pos_state.pop(idx, None)
        if self._plan.mode is StrategyMode.MODE_A and idx is not None:
            self._lifecycles[idx].ctx.avg_entry_px = float(event.avg_px_open)

    def on_position_closed(self, event: PositionClosed) -> None:
        self._step_equity_ts = -1
        self._flat_bar_streak = 0
        self._flat_cash_valid = False
        self._open_pos_state_dirty = False
        is_flat = abs(float(self.portfolio.net_position(event.instrument_id))) <= 1e-12
        idx = self._inst_id_to_tradable_idx.get(event.instrument_id)
        if is_flat:
            self._open_inst_ids.discard(event.instrument_id)
            if idx is not None:
                self._open_pos_state.pop(idx, None)
        if self._plan.mode is not StrategyMode.MODE_A:
            return
        if idx is None or not is_flat:
            return

        self._cancel_lifecycle_orders(self._lifecycles[idx].ctx)
        self._handle_position_flat(idx, int(event.ts_event))


def _require_nonneg_int(val: object, name: str, *, allow_none: bool = False) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        suffix = " or None" if allow_none else ""
        raise InvalidExprError(f"{name} must be a non-negative integer{suffix}, got {val!r}.")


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
    _plan: StrategyPlan | None = None,
) -> NaughtyStrategy:
    """Compile an immutable ``Strategy`` into a native ``NaughtyStrategy``."""
    if not isinstance(strategy, Strategy):
        raise InvalidExprError(
            f"compile_strategy() expects a Strategy instance, got {type(strategy).__name__!r}."
        )
    if missing_bar not in ("ffill", "skip"):
        raise InvalidExprError(f"missing_bar must be 'ffill' or 'skip', got {missing_bar!r}.")
    _require_nonneg_int(ffill_limit, "ffill_limit", allow_none=True)
    _require_nonneg_int(sync_grace_ms, "sync_grace_ms")
    _require_nonneg_int(rebalance_timeout_ms, "rebalance_timeout_ms")
    if is_live is not None and not isinstance(is_live, bool):
        raise InvalidExprError(f"is_live must be bool | None, got {is_live!r}.")

    plan = (
        _plan
        if _plan is not None
        else strategy.inspect(
            timeframe=timeframe,
            instruments=instruments,
            reference_only=reference_only,
        )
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
