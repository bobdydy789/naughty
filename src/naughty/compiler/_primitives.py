"""Shared low-level constants, helpers, metadata, and indicator factories for the compiler."""

import math
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any, Final, Protocol
lazy from collections.abc import Callable, Mapping
lazy from datetime import UTC, datetime, time, timedelta
lazy from decimal import ROUND_DOWN, Decimal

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
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    InstrumentId,
    OrderSide,
    PriceType,
    Quantity,
)
lazy import numpy as np
lazy from nautilus_trader.common import Clock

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
    RetExpr,
    RetVolExpr,
    RmaExpr,
    RollingBetaExpr,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StochNode,
    StreamingAdx,
    StreamingEwma,
    StreamingRollingBeta,
    StreamingRollingStats,
    StreamingUdf,
    UdfExpr,
    WmaExpr,
    compute_bbands_width,
)
lazy from naughty.expr import (
    BarField,
    BinaryOp,
    CompilationError,
    InvalidExprError,
    StreamField,
    UnaryOp,
    parse_clock_time_sec,
    parse_timeframe_spec,
    resolve_zoneinfo,
)
lazy from naughty.portfolio import BarHistoryEntry, BarSnapshot
lazy from naughty.strategy import OrderKind, PriceRuleKind, SessionFlattenSpec

_BAR_FIELD_COL: Final[frozendict[str, int]] = frozendict(
    {
        "open": 0,
        "high": 1,
        "low": 2,
        "close": 3,
        "volume": 4,
    }
)

_UNIT_TO_BAR_AGG: Final[frozendict[str, BarAggregation]] = frozendict(
    {
        "s": BarAggregation.SECOND,
        "m": BarAggregation.MINUTE,
        "h": BarAggregation.HOUR,
        "d": BarAggregation.DAY,
        "w": BarAggregation.WEEK,
    }
)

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
_EMPTY_FLOAT_MAP: Final[frozendict[str, float]] = frozendict()
_EMPTY_HISTORY_MAP: Final[frozendict[str, tuple[BarHistoryEntry, ...]]] = frozendict()
_NS_PER_SEC: Final[int] = 1_000_000_000
_DAY_NS: Final[int] = 86_400 * _NS_PER_SEC
_WEEK_NS: Final[int] = 7 * _DAY_NS
_MONDAY_EPOCH_OFFSET_NS: Final[int] = 4 * _DAY_NS  # 1970-01-05T00:00:00Z (ISO Monday)

_QTY_EPS: Final[float] = 1e-12
_NOTIONAL_EPS: Final[float] = 1e-9
_MAX_VEC_WINDOW: Final[int] = 512

_SINGLE_PERIOD_NAUTILUS: Final[frozendict[type[Any], Any]] = frozendict(
    {
        SmaExpr: SimpleMovingAverage,
        EmaExpr: ExponentialMovingAverage,
        RmaExpr: WilderMovingAverage,
        WmaExpr: WeightedMovingAverage,
        DemaExpr: DoubleExponentialMovingAverage,
        HmaExpr: HullMovingAverage,
        RsiExpr: RelativeStrengthIndex,
    }
)
_NAUTILUS_SCALAR_EXPRS: Final[tuple[type[Any], ...]] = (
    *_SINGLE_PERIOD_NAUTILUS,
    KamaExpr,
    AtrExpr,
)
_STREAMING_EXPRS: Final[tuple[type[Any], ...]] = (
    EwmaExpr,
    AdxExpr,
    RetExpr,
    RetVolExpr,
    RollingStatExpr,
    RollingBetaExpr,
    UdfExpr,
)
_ATR_MA_TYPE: Final[frozendict[str, MovingAverageType]] = frozendict(
    {
        "sma": MovingAverageType.Simple,
        "ema": MovingAverageType.Exponential,
        "wilder": MovingAverageType.Wilder,
    }
)


class _MultiKind(StrEnum):
    BBANDS = "bbands"
    MACD = "macd"
    STOCH = "stoch"
    KELTNER = "keltner"
    DONCHIAN = "donchian"


def _resolve_field_col(expr: BarField | StreamField, aux_name_to_col: Mapping[str, int]) -> int:
    if isinstance(expr, BarField):
        return _BAR_FIELD_COL[expr.field]
    return _BAR_FIELD_COL[expr.name] if expr.name in _BAR_FIELD_COL else aux_name_to_col[expr.name]


def _eval_unary_arr(op: UnaryOp, src: np.ndarray) -> np.ndarray:
    match op:
        case UnaryOp.NEG:
            return -src
        case UnaryOp.ABS:
            return np.abs(src)
        case UnaryOp.LOG:
            return np.where(np.isfinite(src) & (src > 0.0), np.log(src), np.nan)
        case UnaryOp.NOT:
            return ~src
        case UnaryOp.AS_FLOAT:
            return np.where(src, 1.0, 0.0)


def _eval_binary_arr(op: BinaryOp, is_bool: bool, la: np.ndarray, ra: np.ndarray) -> np.ndarray:
    if is_bool:
        match op:
            case BinaryOp.EQ:
                return la == ra
            case BinaryOp.NE:
                return la != ra
            case BinaryOp.AND:
                return la & ra
            case BinaryOp.OR:
                return la | ra
            case _:
                raise CompilationError(f"Unsupported bool BinaryOp {op}")
    match op:
        case BinaryOp.ADD:
            return la + ra
        case BinaryOp.SUB:
            return la - ra
        case BinaryOp.MUL:
            return la * ra
        case BinaryOp.DIV:
            valid = np.isfinite(la) & np.isfinite(ra) & (ra != 0.0)
            raw = np.where(valid, la / ra, np.nan)
            return np.where(np.isfinite(raw), raw, np.nan)
        case BinaryOp.POW:
            valid = np.isfinite(la) & np.isfinite(ra)
            raw = np.where(valid, np.power(la, ra), np.nan)
            return np.where(np.isfinite(raw), raw, np.nan)
        case BinaryOp.LT:
            return la < ra
        case BinaryOp.LE:
            return la <= ra
        case BinaryOp.GT:
            return la > ra
        case BinaryOp.GE:
            return la >= ra
        case BinaryOp.EQ:
            return la == ra
        case BinaryOp.NE:
            return np.isfinite(la) & np.isfinite(ra) & (la != ra)
        case _:
            raise CompilationError(f"Unsupported float BinaryOp {op}")


def _clip_arr(arr: np.ndarray, lower: float | None, upper: float | None) -> np.ndarray:
    if lower is None and upper is None:
        return arr.copy()
    return np.clip(arr, lower, upper)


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

    after_sec, _ = divmod(after_ts_ns, _NS_PER_SEC)
    dt_local = datetime.fromtimestamp(after_sec, tz=UTC).astimezone(zone)
    cand_day = dt_local.date()
    cand_local = datetime.combine(cand_day, target_t, tzinfo=zone)
    cand_ns = int(cand_local.astimezone(UTC).timestamp()) * _NS_PER_SEC
    if cand_ns <= after_ts_ns:
        cand_local = datetime.combine(cand_day + timedelta(days=1), target_t, tzinfo=zone)
        cand_ns = int(cand_local.astimezone(UTC).timestamp()) * _NS_PER_SEC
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


def _parse_opt_int(val: object) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _parse_int(val: object, default: int = 0) -> int:
    parsed = _parse_opt_int(val)
    return default if parsed is None else parsed


def _parse_cid(val: object) -> ClientOrderId | None:
    return ClientOrderId(str(val)) if isinstance(val, str) and val else None


def _fmt_cid(cid: ClientOrderId | None) -> str | None:
    return str(cid) if cid else None


def _cancel_timer_if_active(clock: Clock, name: str | None) -> None:
    if name is not None and name in clock.timer_names():
        clock.cancel_timer(name)


def _bar_ohlcv_tuple(bar: Any) -> tuple[float, float, float, float, float]:
    return (
        float(bar.open.as_double()),
        float(bar.high.as_double()),
        float(bar.low.as_double()),
        float(bar.close.as_double()),
        float(bar.volume.as_double()),
    )


def _extract_sym_aux_frozen(
    aux_name_to_col: Mapping[str, int], ohlcv_tf: np.ndarray, sym_i: int
) -> Mapping[str, float]:
    if not aux_name_to_col:
        return _EMPTY_FLOAT_MAP
    sym_aux = {
        sname: val
        for sname, col_i in aux_name_to_col.items()
        if _isfinite(val := float(ohlcv_tf[sym_i, col_i]))
    }
    return frozendict(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP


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


def _require_nonneg_int(val: object, name: str, *, allow_none: bool = False) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        suffix = " or None" if allow_none else ""
        raise InvalidExprError(f"{name} must be a non-negative integer{suffix}, got {val!r}.")


# --- Immutable Instrument & Venue Metadata + Unified Sizing Helpers ---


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


class _OmsHostBase(Protocol):
    @property
    def strategy_id(self) -> Any: ...
    @property
    def clock(self) -> Any: ...
    @property
    def cache(self) -> Any: ...
    @property
    def portfolio(self) -> Any: ...
    @property
    def order_factory(self) -> Any: ...

    def submit_order(self, order: Any) -> None: ...
    def cancel_order(self, client_order_id: ClientOrderId) -> None: ...


def _safe_cancel_order(host: _OmsHostBase, cid: ClientOrderId | None) -> None:
    if cid is None:
        return
    cache = host.cache
    if cache.is_order_open(cid) and not cache.is_order_pending_cancel_local(cid):
        host.cancel_order(cid)


def _build_reduce_only_market(
    order_factory: Any,
    meta: _InstMeta,
    iid: InstrumentId,
    signed_pos: float | Decimal,
    *,
    qty_override: float | Decimal | None = None,
) -> Any | None:
    _, qty_obj = _quantize_qty_down(meta, abs(signed_pos) if qty_override is None else qty_override)
    if qty_obj is None:
        return None
    return order_factory.market(
        instrument_id=iid,
        order_side=OrderSide.SELL if signed_pos > 0 else OrderSide.BUY,
        quantity=qty_obj,
        reduce_only=True,
    )


def _instrument_multiplier(inst: Any) -> float:
    mult = getattr(inst, "multiplier", None)
    if mult is None:
        return 1.0
    as_double = getattr(mult, "as_double", None)
    val = float(as_double()) if callable(as_double) else float(mult)
    return val if val > 0.0 else 1.0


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


def _unit_notional(meta: _InstMeta, price: float) -> float:
    if not _isfinite(price) or price <= 0.0:
        return _NAN
    if meta.is_inverse:
        return meta.multiplier / price
    return price * meta.multiplier


def _to_qty_decimal(raw_qty: float | Decimal) -> Decimal | None:
    """Convert a positive finite ``float`` or ``Decimal`` quantity without ``.12f`` noise."""
    if isinstance(raw_qty, Decimal):
        return raw_qty if (raw_qty.is_finite() and raw_qty > 0) else None
    if not _isfinite(raw_qty) or raw_qty <= 0.0:
        return None
    return Decimal(str(raw_qty))


def _quantize_qty_down(meta: _InstMeta, raw_qty: float | Decimal) -> tuple[float, Quantity | None]:
    """Quantize ``raw_qty`` toward zero using cached ``_InstMeta``."""
    raw_dec = _to_qty_decimal(raw_qty)
    if raw_dec is None:
        return 0.0, None
    inc_dec = meta.size_inc_dec
    steps = (raw_dec / inc_dec).to_integral_value(rounding=ROUND_DOWN)
    floored_dec = steps * inc_dec
    if floored_dec <= 0:
        return 0.0, None
    if meta.is_pow10_size_inc:
        qty_obj = Quantity.from_decimal_dp(floored_dec, meta.size_precision)
        qty_f = float(floored_dec)
        if qty_f <= 0.0:
            return 0.0, None
        return qty_f, qty_obj
    qty_obj = meta.inst.make_qty(floored_dec)
    qty_f = float(qty_obj.as_double())
    if qty_f <= 0.0:
        return 0.0, None
    return qty_f, qty_obj


def _meets_min_limits(meta: _InstMeta, qty_f: float, ref_price: float) -> bool:
    if qty_f <= 0.0 or not _isfinite(ref_price) or ref_price <= 0.0:
        return False
    if meta.has_min_qty and qty_f + _QTY_EPS < meta.min_qty:
        return False
    if meta.has_min_notional:
        notional = qty_f * _unit_notional(meta, ref_price)
        if notional + _NOTIONAL_EPS < meta.min_notional:
            return False
    return True


# --- Unified Indicator Factories & Multi-Output Value Extraction ---


def _make_nautilus_scalar_indicator(expr: Any) -> Any:
    if isinstance(expr, KamaExpr):
        return AdaptiveMovingAverage(expr.period, expr.fast_period, expr.slow_period)
    if isinstance(expr, AtrExpr):
        return AverageTrueRange(expr.period, _ATR_MA_TYPE[expr.method])
    return _SINGLE_PERIOD_NAUTILUS[type(expr)](expr.period)


@dataclass(slots=True)
class _FlatGuardedBollingerBands:
    """Wrap ``BollingerBands`` so constant windows emit exact zero-spread bands.

    Eliminates ~1 ULP running-sum drift in Rust ``BollingerBands``:
    - For ``ma="sma"`` (``_pure_const_only=False``): any flat run of length ``>= period`` emits
      ``upper == middle == lower == x``, ``width == 0.0`` (``NaN`` if ``x == 0.0``), ``%B == NaN``.
    - For ``ma="ema"`` (``_pure_const_only=True``): only pure constant series from bar 0 emit exact
      zero-spread bands, preserving asymptotic exponential decay on post-trend plateaus.
    """

    _inner: BollingerBands
    _period: int
    _pure_const_only: bool = False
    _inner_update: Any = None
    initialized: bool = False
    _prev_x: float = _NAN
    _flat_run: int = 0
    _all_const: bool = True
    _flat_active: bool = False

    def __post_init__(self) -> None:
        self._inner_update = self._inner.update_raw

    @property
    def upper(self) -> float:
        return self._prev_x if self._flat_active else float(self._inner.upper)

    @property
    def middle(self) -> float:
        return self._prev_x if self._flat_active else float(self._inner.middle)

    @property
    def lower(self) -> float:
        return self._prev_x if self._flat_active else float(self._inner.lower)

    def extract_with_width(self) -> tuple[float, float, float, float]:
        if self._flat_active:
            x = self._prev_x
            return (x, x, x, _NAN if (x == 0.0 or not _isfinite(x)) else 0.0)
        inner = self._inner
        u = float(inner.upper)
        m = float(inner.middle)
        lo = float(inner.lower)
        return (u, m, lo, compute_bbands_width(u, m, lo))

    def update_raw(self, value: float) -> None:
        self._inner_update(value)
        if value == self._prev_x:
            run = self._flat_run + 1
            self._flat_run = run
            if run >= self._period and (self._all_const or not self._pure_const_only):
                self._flat_active = True
        else:
            if self._flat_run > 0:
                self._all_const = False
            self._prev_x = value
            self._flat_run = 1
            self._flat_active = (self._period == 1) and (
                self._all_const or not self._pure_const_only
            )
        if not self.initialized and self._inner.initialized:
            self.initialized = True

    def reset(self) -> None:
        self._inner.reset()
        self.initialized = False
        self._prev_x = _NAN
        self._flat_run = 0
        self._all_const = True
        self._flat_active = False


def _make_multi_output_spec(
    expr: MultiOutputRoot,
) -> tuple[_MultiKind, int, int, Callable[[], Any]]:
    if isinstance(expr, BBandsNode):
        is_ema = expr.ma == "ema"
        bb_ma = MovingAverageType.Exponential if is_ema else MovingAverageType.Simple
        p = expr.period
        k_eff = expr.k * math.sqrt(p / (p - 1)) if (expr.ddof == 1 and p >= 2) else expr.k
        return (
            _MultiKind.BBANDS,
            4,
            p,
            lambda: _FlatGuardedBollingerBands(
                BollingerBands(p, k_eff, bb_ma), p, _pure_const_only=is_ema
            ),
        )
    if isinstance(expr, KeltnerNode):
        p, m, ap = expr.period, expr.mult, expr.atr_period
        min_v = p if ap is None else max(p, ap)
        return _MultiKind.KELTNER, 3, min_v, lambda: KeltnerChannel(p, m, atr_period=ap)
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


def _extract_multi_output_values(kind: _MultiKind, ind: Any) -> tuple[float, ...]:
    match kind:
        case _MultiKind.BBANDS:
            if isinstance(ind, _FlatGuardedBollingerBands):
                return ind.extract_with_width()
            u, m, lo = float(ind.upper), float(ind.middle), float(ind.lower)
            return (u, m, lo, compute_bbands_width(u, m, lo))
        case _MultiKind.MACD:
            return (float(ind.value), float(ind.signal), float(ind.histogram))
        case _MultiKind.STOCH:
            return (float(ind.value_k), float(ind.value_d))
        case _MultiKind.KELTNER | _MultiKind.DONCHIAN:
            return (float(ind.middle), float(ind.upper), float(ind.lower))


def _make_streaming_evaluator(expr: Any) -> Any:
    if isinstance(expr, EwmaExpr):
        return StreamingEwma(expr.alpha, expr.min_periods)
    if isinstance(expr, AdxExpr):
        return StreamingAdx(expr.period)
    if isinstance(expr, RollingBetaExpr):
        return StreamingRollingBeta.from_expr(expr)
    if isinstance(expr, UdfExpr):
        return StreamingUdf.from_expr(expr)
    if isinstance(expr, (RetExpr, RetVolExpr, RollingStatExpr)):
        return StreamingRollingStats.from_expr(expr)
    raise CompilationError(f"Unsupported streaming evaluator node: {type(expr).__name__}.")
