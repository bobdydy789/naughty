"""Pre-compiled flat-slot execution tape (zero per-bar AST recursion)."""

import math
import operator
from dataclasses import dataclass, field
from enum import StrEnum
from math import fmax as _fmax
from math import fmin as _fmin
from math import isfinite as _isfinite
from math import isnan as _isnan
from math import nan as _NAN
from typing import Any, Final, Protocol
lazy from collections.abc import Callable, Mapping, Sequence

lazy import numpy as np

from naughty.compiler._primitives import (
    _COOLDOWN_NEVER_FIRED,
    _NAUTILUS_SCALAR_EXPRS,
    _STREAMING_EXPRS,
    _clip_arr,
    _decode_opt_float,
    _encode_opt_float,
    _eval_binary_arr,
    _eval_unary_arr,
    _extract_multi_output_values,
    _make_multi_output_spec,
    _make_nautilus_scalar_indicator,
    _make_streaming_evaluator,
    _MultiKind,
    _resolve_field_col,
    _safe_scalar_pow,
)
from naughty.expr import (
    ARITHMETIC_BINARY_OPS,
    BarField,
    BarStateExpr,
    BarStateKind,
    BinaryExpr,
    BinaryOp,
    ClipExpr,
    CompilationError,
    CooldownExpr,
    CrossExpr,
    ExprDType,
    HoldConflict,
    HoldExpr,
    LagExpr,
    LiteralExpr,
    SessionClockExpr,
    StreamField,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
    WhenExpr,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.cs import CsExpr, CsOp, eval_cs_op
lazy from naughty.expr.ast import ValueWhenExpr
lazy from naughty.expr.session import _NO_SESSION, SessionRangeFieldExpr, SessionRangeNode
lazy from naughty.strategy import (
    DurationKind,
    DurationSpec,
    SlotSpec,
    StrategyPlan,
    UniverseSelectExpr,
)
lazy from naughty.ta import (
    MultiOutputRoot,
    OutputFieldExpr,
    RingBuffer,
    UdfExpr,
)

_DAY_NS_F: Final[float] = 86_400_000_000_000.0


def _unpack_cs_child_slots(
    expr: CsExpr[Any], child_slots: tuple[int, ...]
) -> tuple[int, int | None, int | None, int | None]:
    """Unpack ``CsExpr`` child slots in ``(operand, factor, weight_by, where)`` order."""
    src_sid = child_slots[0]
    idx = 1
    fac_sid: int | None = None
    wb_sid: int | None = None
    where_sid: int | None = None
    if expr.factor is not None:
        fac_sid = child_slots[idx]
        idx += 1
    if expr.weight_by is not None:
        wb_sid = child_slots[idx]
        idx += 1
    if expr.where is not None:
        where_sid = child_slots[idx]
    return src_sid, fac_sid, wb_sid, where_sid


def _select_ranked_cohort(
    eligible: list[int],
    by_vals: Any,
    tradable_symbols: tuple[str, ...],
    *,
    is_top: bool,
    k: int,
    buffer: int,
    prev_latched: frozenset[int],
) -> frozenset[int]:
    """Select ``k`` ranked indices from ``eligible`` with deterministic tie-break and hysteresis."""
    if is_top:
        ranked = sorted(eligible, key=lambda i: (-float(by_vals[i]), tradable_symbols[i]))
    else:
        ranked = sorted(eligible, key=lambda i: (float(by_vals[i]), tradable_symbols[i]))
    if len(ranked) <= k:
        return frozenset(ranked)
    if buffer <= 0 or not prev_latched:
        return frozenset(ranked[:k])
    window = ranked[: k + buffer]
    kept = [i for i in window if i in prev_latched]
    if len(kept) >= k:
        return frozenset(kept[:k])
    kept_set = set(kept)
    need = k - len(kept)
    fill = [i for i in ranked if i not in kept_set][:need]
    return frozenset((*kept, *fill))


class UniverseCohortPhase(StrEnum):
    """Explicit lifecycle phase of a ``UniverseSelectExpr`` cohort state machine."""

    UNINITIALIZED = "uninitialized"
    UNDERFILLED = "underfilled"
    LATCHED = "latched"


@dataclass(slots=True)
class UniverseCohortState:
    """Explicit cohort reconstitution state shared by streaming and batch evaluators."""

    phase: UniverseCohortPhase = UniverseCohortPhase.UNINITIALIZED
    bucket_id: int | None = None
    cohort: frozenset[int] = frozenset()

    @property
    def is_active(self) -> bool:
        return self.phase is UniverseCohortPhase.LATCHED

    def copy(self) -> UniverseCohortState:
        return UniverseCohortState(
            phase=self.phase,
            bucket_id=self.bucket_id,
            cohort=self.cohort,
        )

    def reset(self) -> None:
        self.phase = UniverseCohortPhase.UNINITIALIZED
        self.bucket_id = None
        self.cohort = frozenset()

    def should_reconstitute(self, every_ns: int | None, bucket_id: int | None) -> bool:
        return (
            every_ns is None
            or self.phase is not UniverseCohortPhase.LATCHED
            or bucket_id != self.bucket_id
        )

    def apply_reconstitution(
        self,
        eligible: list[int],
        *,
        eff_min_size: int,
        is_ranked: bool,
        by_vals: Any,
        tradable_symbols: tuple[str, ...],
        is_top: bool,
        k: int,
        buffer: int,
        every_ns: int | None,
        bucket_id: int | None,
    ) -> bool:
        """Apply a reconstitution step; return ``True`` when the cohort is latched active."""
        if len(eligible) < eff_min_size:
            self.phase = UniverseCohortPhase.UNDERFILLED
            return False
        if is_ranked:
            assert by_vals is not None
            new_cohort = _select_ranked_cohort(
                eligible,
                by_vals,
                tradable_symbols,
                is_top=is_top,
                k=k,
                buffer=buffer,
                prev_latched=self.cohort,
            )
        else:
            new_cohort = frozenset(eligible)
        self.phase = UniverseCohortPhase.LATCHED
        if every_ns is not None:
            self.bucket_id = bucket_id
        self.cohort = new_cohort
        return True

    def to_payload(
        self,
        tradable_symbols: tuple[str, ...],
        outputs: list[bool],
    ) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "latched_bucket_id": self.bucket_id,
            "latched_symbols": [tradable_symbols[i] for i in sorted(self.cohort)],
            "outputs": outputs,
        }

    @classmethod
    def from_payload(
        cls,
        entry: Mapping[str, object],
        *,
        tradable_sym_to_idx: Mapping[str, int],
        excluded_mask: np.ndarray,
    ) -> UniverseCohortState:
        raw_phase = entry.get("phase")
        if isinstance(raw_phase, str):
            try:
                phase = UniverseCohortPhase(raw_phase)
            except ValueError:
                phase = UniverseCohortPhase.UNINITIALIZED
        else:
            underfilled = bool(entry.get("underfilled_this_step", False))
            has_init = bool(entry.get("has_initial_pick", False))
            if underfilled:
                phase = UniverseCohortPhase.UNDERFILLED
            elif has_init:
                phase = UniverseCohortPhase.LATCHED
            else:
                phase = UniverseCohortPhase.UNINITIALIZED

        raw_bid = entry.get("latched_bucket_id")
        bucket_id = (
            int(raw_bid) if isinstance(raw_bid, int) and not isinstance(raw_bid, bool) else None
        )
        raw_syms = entry.get("latched_symbols")
        if isinstance(raw_syms, list):
            cohort = frozenset(
                idx
                for s in raw_syms
                if isinstance(s, str)
                and (idx := tradable_sym_to_idx.get(s)) is not None
                and not bool(excluded_mask[idx])
            )
        else:
            cohort = frozenset()
        return cls(phase=phase, bucket_id=bucket_id, cohort=cohort)


def _compute_universe_live_mask(
    active_base: np.ndarray,
    stale_base: np.ndarray,
    streak_base: np.ndarray,
    max_stale_bars: int | None,
) -> np.ndarray:
    """Compute per-step live tradability mask (1D ``(u,)`` or 2D ``(t, u)``)."""
    live = active_base & (~stale_base)
    if max_stale_bars is not None:
        live = live & (streak_base <= max_stale_bars)
    return live


def _compute_universe_candidate_mask(
    *,
    active_base: np.ndarray,
    ffilled_base: np.ndarray,
    stale_base: np.ndarray,
    live_base: np.ndarray,
    excluded_mask: np.ndarray,
    htf_fresh_masks: Sequence[np.ndarray],
    min_age_spec: DurationSpec | None,
    valid_bars_base: np.ndarray,
    first_valid_ts_base: np.ndarray,
    ts_ns: int | np.ndarray,
    where_vals: np.ndarray | None,
    by_vals: np.ndarray | None,
) -> np.ndarray:
    """Compute reconstitution candidate eligibility mask (1D ``(u,)`` or 2D ``(t, u)``)."""
    if htf_fresh_masks:
        cand = live_base.copy()
        for htf_ok in htf_fresh_masks:
            cand &= htf_ok
    else:
        cand = active_base & (~stale_base) & (~ffilled_base)

    cand &= ~excluded_mask

    if min_age_spec is not None:
        if min_age_spec.kind is DurationKind.BARS:
            assert min_age_spec.bars is not None
            cand &= valid_bars_base >= min_age_spec.bars
        else:
            assert min_age_spec.nanoseconds is not None
            if isinstance(ts_ns, int):
                cand &= (first_valid_ts_base >= 0) & (
                    (ts_ns - first_valid_ts_base) >= min_age_spec.nanoseconds
                )
            else:
                cand &= (valid_bars_base > 0) & (
                    (ts_ns[:, None] - first_valid_ts_base[None, :]) >= min_age_spec.nanoseconds
                )

    if where_vals is not None:
        cand &= where_vals
    if by_vals is not None:
        cand &= np.isfinite(by_vals)
    return cand


@dataclass(frozen=True, slots=True)
class _Stage1OverrideSchedule:
    """Pre-indexed causal Stage-1 universe cohort override schedule."""

    sorted_ts: np.ndarray
    masks_2d: np.ndarray

    def mask_at(self, ts_event: int, num_tradable: int) -> np.ndarray | None:
        if self.sorted_ts.size == 0:
            return np.zeros(num_tradable, dtype=np.bool_)
        row = int(np.searchsorted(self.sorted_ts, ts_event, side="right")) - 1
        if row < 0:
            return np.zeros(num_tradable, dtype=np.bool_)
        return self.masks_2d[row, :num_tradable]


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


def _write_slot(buf: np.ndarray, slot_id: int, idx: int, val: float | bool, is_vec: bool) -> None:
    if is_vec:
        buf[slot_id, idx] = val
    else:
        buf[slot_id, :] = val


def _write_scalar(buf: np.ndarray, slot_id: int, val: float | bool, width: int) -> None:
    if width == 1:
        buf[slot_id, 0] = val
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
        self.reset(fbuf, bbuf)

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
        fbuf[self.slot_id, :] = _NAN


@dataclass(slots=True)
class _BarStateExec:
    slot_id: int
    kind: BarStateKind
    num_tradable: int
    missing_streak_tf: np.ndarray
    active_age_tf: np.ndarray
    first_valid_ts_ns_tf: np.ndarray
    ts_box: np.ndarray
    sym_idx: int | None = None

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf
        if self.kind is BarStateKind.STALE_BARS:
            if self.sym_idx is not None:
                si = self.sym_idx
                val = (
                    float(self.missing_streak_tf[si])
                    if (bool(step_active_tf[si]) and _isfinite(float(ohlcv_tf[si, 3])))
                    else _NAN
                )
                fbuf[self.slot_id, :] = val
            else:
                u = self.num_tradable
                valid = step_active_tf[:u] & np.isfinite(ohlcv_tf[:u, 3])
                fbuf[self.slot_id, :u] = np.where(
                    valid, self.missing_streak_tf[:u].astype(np.float64), _NAN
                )
        elif self.kind is BarStateKind.LISTING_AGE:
            ts_ev = int(self.ts_box[0])
            if self.sym_idx is not None:
                fv = int(self.first_valid_ts_ns_tf[self.sym_idx])
                fbuf[self.slot_id, :] = float(ts_ev - fv) / _DAY_NS_F if fv >= 0 else _NAN
            else:
                u = self.num_tradable
                fv_arr = self.first_valid_ts_ns_tf[:u]
                fbuf[self.slot_id, :u] = np.where(
                    fv_arr >= 0,
                    (ts_ev - fv_arr).astype(np.float64) / _DAY_NS_F,
                    _NAN,
                )
        elif self.sym_idx is not None:
            fbuf[self.slot_id, :] = float(self.active_age_tf[self.sym_idx])
        else:
            u = self.num_tradable
            fbuf[self.slot_id, :u] = self.active_age_tf[:u].astype(np.float64)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        fbuf[self.slot_id, :] = 0.0 if self.kind is BarStateKind.ACTIVE_AGE else _NAN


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
            fbuf[self.slot_id, :] = _NAN


def _safe_scalar_log(x: float) -> float:
    return math.log(x) if (_isfinite(x) and x > 0.0) else _NAN


def _scalar_as_float(b: bool) -> float:
    return 1.0 if b else 0.0


def _safe_scalar_div(a: float, b: float) -> float:
    if not (_isfinite(a) and _isfinite(b)) or b == 0.0:
        return _NAN
    res = a / b
    return res if _isfinite(res) else _NAN


def _safe_scalar_ne(a: float, b: float) -> bool:
    return _isfinite(a) and _isfinite(b) and (a != b)


_SCALAR_UNARY_OPS: Final[frozendict[UnaryOp, Callable[[Any], Any]]] = frozendict(
    {
        UnaryOp.NEG: operator.neg,
        UnaryOp.ABS: abs,
        UnaryOp.LOG: _safe_scalar_log,
        UnaryOp.NOT: operator.not_,
        UnaryOp.AS_FLOAT: _scalar_as_float,
    }
)
_SCALAR_BOOL_BINOPS: Final[frozendict[BinaryOp, Callable[[bool, bool], bool]]] = frozendict(
    {
        BinaryOp.EQ: operator.is_,
        BinaryOp.NE: operator.is_not,
        BinaryOp.AND: operator.and_,
        BinaryOp.OR: operator.or_,
    }
)
_SCALAR_FLOAT_BINOPS: Final[Mapping[BinaryOp, Callable[[float, float], float | bool]]] = frozendict(
    {
        BinaryOp.ADD: operator.add,
        BinaryOp.SUB: operator.sub,
        BinaryOp.MUL: operator.mul,
        BinaryOp.DIV: _safe_scalar_div,
        BinaryOp.POW: _safe_scalar_pow,
        BinaryOp.LT: operator.lt,
        BinaryOp.LE: operator.le,
        BinaryOp.GT: operator.gt,
        BinaryOp.GE: operator.ge,
        BinaryOp.EQ: operator.eq,
        BinaryOp.NE: _safe_scalar_ne,
    }
)


@dataclass(slots=True)
class _UnaryExec:
    slot_id: int
    src_slot_id: int
    op: UnaryOp
    is_vec: bool
    width: int
    _is_bool_in: bool = field(init=False, repr=False)
    _is_bool_out: bool = field(init=False, repr=False)
    _use_vec: bool = field(init=False, repr=False)
    _scalar_fn: Callable[[Any], Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._is_bool_in = self.op in (UnaryOp.NOT, UnaryOp.AS_FLOAT)
        self._is_bool_out = self.op is UnaryOp.NOT
        self._use_vec = self.is_vec and self.width > 1
        self._scalar_fn = _SCALAR_UNARY_OPS[self.op]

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
        w = self.width
        dst_buf = bbuf if self._is_bool_out else fbuf
        if self._use_vec:
            src_buf = bbuf if self._is_bool_in else fbuf
            dst_buf[sid, :w] = _eval_unary_arr(self.op, src_buf[src, :w])
            return
        raw_in: float | bool = bool(bbuf[src, 0]) if self._is_bool_in else float(fbuf[src, 0])
        _write_scalar(dst_buf, sid, self._scalar_fn(raw_in), w)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self._is_bool_out:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = _NAN


@dataclass(slots=True)
class _BinaryExec:
    slot_id: int
    left_slot_id: int
    right_slot_id: int
    op: BinaryOp
    is_bool_in: bool
    is_vec: bool
    width: int
    _is_arith: bool = field(init=False, repr=False)
    _use_vec: bool = field(init=False, repr=False)
    _scalar_fn: Callable[[Any, Any], Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._is_arith = self.op in ARITHMETIC_BINARY_OPS
        self._use_vec = self.is_vec and self.width > 1
        self._scalar_fn = (
            _SCALAR_BOOL_BINOPS[self.op] if self.is_bool_in else _SCALAR_FLOAT_BINOPS[self.op]
        )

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
        w = self.width
        dst_buf = fbuf if self._is_arith else bbuf
        if self._use_vec:
            src_buf = bbuf if self.is_bool_in else fbuf
            dst_buf[sid, :w] = _eval_binary_arr(
                self.op, self.is_bool_in, src_buf[ls, :w], src_buf[rs, :w]
            )
            return
        if self.is_bool_in:
            out: float | bool = self._scalar_fn(bool(bbuf[ls, 0]), bool(bbuf[rs, 0]))
        else:
            out = self._scalar_fn(float(fbuf[ls, 0]), float(fbuf[rs, 0]))
        _write_scalar(dst_buf, sid, out, w)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self._is_arith:
            fbuf[self.slot_id, :] = _NAN
        else:
            bbuf[self.slot_id, :] = False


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
            fbuf[self.slot_id, : self.width] = _clip_arr(
                fbuf[self.src_slot_id, : self.width], self.lower, self.upper
            )
            return

        val = float(fbuf[self.src_slot_id, 0])
        if _isnan(val):
            out_s = _NAN
        else:
            if self.lower is not None and val < self.lower:
                val = self.lower
            if self.upper is not None and val > self.upper:
                val = self.upper
            out_s = val
        _write_scalar(fbuf, self.slot_id, out_s, self.width)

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
        buf = bbuf if self.is_bool else fbuf
        if self.is_vec and self.width > 1:
            w = self.width
            res = buf[self.otherwise_slot_id, :w].copy()
            for cond_sid, val_sid in reversed(self.branch_pairs):
                res = np.where(bbuf[cond_sid, :w], buf[val_sid, :w], res)
            buf[self.slot_id, :w] = res
            return

        chosen_sid = self.otherwise_slot_id
        for cond_sid, val_sid in self.branch_pairs:
            if bool(bbuf[cond_sid, 0]):
                chosen_sid = val_sid
                break
        val: float | bool = (
            bool(bbuf[chosen_sid, 0]) if self.is_bool else float(fbuf[chosen_sid, 0])
        )
        _write_scalar(buf, self.slot_id, val, self.width)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.is_bool:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = _NAN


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
        is_bool = self.is_bool
        dst = bbuf if is_bool else fbuf
        for idx, buf in enumerate(self.buffers):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                _write_slot(dst, self.slot_id, idx, False if is_bool else _NAN, self.is_vec)
                continue
            curr = (
                (1.0 if bool(bbuf[self.src_slot_id, idx]) else 0.0)
                if is_bool
                else float(fbuf[self.src_slot_id, idx])
            )
            prev = buf.push(curr)
            out: float | bool = (
                (bool(prev == 1.0) if _isfinite(prev) else False) if is_bool else prev
            )
            _write_slot(dst, self.slot_id, idx, out, self.is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        for buf in self.buffers:
            buf.reset()
        if self.is_bool:
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = _NAN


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
            ok = _isfinite(pl) and _isfinite(pr) and _isfinite(cl) and _isfinite(cr)
            fired = (
                False
                if not ok
                else ((pl <= pr and cl > cr) if self.is_above else (pl >= pr and cl < cr))
            )
            _write_slot(bbuf, self.slot_id, idx, fired, self.is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        self.prev_left.fill(_NAN)
        self.prev_right.fill(_NAN)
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
class _ValueWhenExec:
    slot_id: int
    src_slot_id: int
    when_slot_id: int
    reset_slot_id: int | None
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
        del ohlcv_tf
        rst_sid = self.reset_slot_id
        for idx in range(self.latches.shape[0]):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                continue

            do_rst = rst_sid is not None and bool(bbuf[rst_sid, idx])
            do_when = bool(bbuf[self.when_slot_id, idx])
            if not do_rst and not do_when:
                continue

            val = _NAN if do_rst else float(self.latches[idx])
            if do_when:
                sv = float(fbuf[self.src_slot_id, idx])
                if _isfinite(sv):
                    val = sv
            self.latches[idx] = val
            _write_slot(fbuf, self.slot_id, idx, val, self.is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        self.latches.fill(_NAN)
        fbuf[self.slot_id, :] = _NAN


@dataclass(slots=True)
class _SessionRangeExec:
    slot_id: int
    expr: SessionRangeNode
    high_slot_id: int
    low_slot_id: int
    ts_box: np.ndarray
    is_vec: bool
    sym_idx: int | None
    ref_indices: tuple[int, ...]
    last_session_ids: np.ndarray
    running_high: np.ndarray
    running_low: np.ndarray
    multi_buf: np.ndarray
    proj_slots: list[tuple[int, int]]

    def _write_lane(self, fbuf: np.ndarray, idx: int) -> None:
        rh = float(self.running_high[idx])
        rl = float(self.running_low[idx])
        col: int | slice = idx if self.is_vec else slice(None)
        for f_i, v in enumerate((rh, rl, 0.5 * (rh + rl), rh - rl)):
            self.multi_buf[f_i, col] = v
        fbuf[self.slot_id, col] = rh

    def sync_outputs(self, fbuf: np.ndarray) -> None:
        """Refresh ``multi_buf``, root ``fbuf``, and dependent projection slots from state."""
        for idx in range(self.last_session_ids.shape[0]):
            self._write_lane(fbuf, idx)
        for proj_sid, f_idx in self.proj_slots:
            fbuf[proj_sid, :] = self.multi_buf[f_idx, :]

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del bbuf, ohlcv_tf
        ts_ns = int(self.ts_box[0])
        if ts_ns <= 0:
            return
        sess_id = self.expr.evaluate_session_id_ns(ts_ns)
        if sess_id == _NO_SESSION:
            return
        for idx in range(self.last_session_ids.shape[0]):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                continue
            changed = False
            if int(self.last_session_ids[idx]) != sess_id:
                self.last_session_ids[idx] = sess_id
                self.running_high[idx] = _NAN
                self.running_low[idx] = _NAN
                changed = True
            hv = float(fbuf[self.high_slot_id, idx])
            lv = float(fbuf[self.low_slot_id, idx])
            if _isfinite(hv):
                rh = float(self.running_high[idx])
                new_rh = _fmax(rh, hv)
                if new_rh != rh:
                    self.running_high[idx] = new_rh
                    changed = True
            if _isfinite(lv):
                rl = float(self.running_low[idx])
                new_rl = _fmin(rl, lv)
                if new_rl != rl:
                    self.running_low[idx] = new_rl
                    changed = True
            if changed:
                self._write_lane(fbuf, idx)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        self.last_session_ids.fill(_NO_SESSION)
        self.running_high.fill(_NAN)
        self.running_low.fill(_NAN)
        self.multi_buf.fill(_NAN)
        fbuf[self.slot_id, :] = _NAN


@dataclass(slots=True)
class _CsExec:
    slot_id: int
    src_slot_id: int
    node: CsExpr[Any]
    uni_mask_slot: int | None
    num_tradable: int
    factor_slot_id: int | None = None
    weight_by_slot_id: int | None = None
    where_slot_id: int | None = None

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf
        u = self.num_tradable
        mask = step_active_tf[:u]
        if self.uni_mask_slot is not None:
            mask = mask & bbuf[self.uni_mask_slot, :u]
        if self.where_slot_id is not None:
            mask = mask & bbuf[self.where_slot_id, :u]
        fac = fbuf[self.factor_slot_id, :u] if self.factor_slot_id is not None else None
        wb = fbuf[self.weight_by_slot_id, :u] if self.weight_by_slot_id is not None else None
        res = eval_cs_op(
            self.node,
            fbuf[self.src_slot_id, :u],
            universe_mask=mask,
            factor=fac,
            weight_by=wb,
        )
        if self.node.op in (CsOp.TOP, CsOp.BOTTOM):
            bbuf[self.slot_id, :u] = res
        else:
            fbuf[self.slot_id, :u] = res

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        if self.node.op in (CsOp.TOP, CsOp.BOTTOM):
            bbuf[self.slot_id, :] = False
        else:
            fbuf[self.slot_id, :] = _NAN


@dataclass(slots=True)
class _UniverseSelectExec:
    slot_id: int
    where_slot_id: int | None
    by_slot_id: int | None
    is_ranked: bool
    is_top: bool
    k: int
    buffer: int
    eff_min_size: int
    every_ns: int | None
    anchor_ns: int
    min_age_spec: DurationSpec | None
    max_stale_bars: int | None
    by_htf_indices: tuple[int, ...]
    tradable_symbols: tuple[str, ...]
    tradable_sym_to_idx: dict[str, int]
    excluded_mask: np.ndarray
    num_tradable: int
    base_tf_idx: int
    ts_box: np.ndarray
    step_active: np.ndarray
    bar_is_ffilled: np.ndarray
    stale_expired: np.ndarray
    missing_streak: np.ndarray
    first_valid_ts_ns: np.ndarray
    valid_bars_seen: np.ndarray
    stage1_override_box: list[_Stage1OverrideSchedule | None]
    state: UniverseCohortState = field(default_factory=UniverseCohortState)

    def step(
        self,
        fbuf: np.ndarray,
        bbuf: np.ndarray,
        ohlcv_tf: np.ndarray,
        step_active_tf: np.ndarray,
    ) -> None:
        del ohlcv_tf
        u = self.num_tradable
        sid = self.slot_id
        if u <= 0:
            bbuf[sid, :] = False
            return

        ts_ev = int(self.ts_box[0])
        b_idx = self.base_tf_idx
        active_base = step_active_tf[:u]
        stale_base = self.stale_expired[b_idx, :u]
        streak_base = self.missing_streak[b_idx, :u]
        live = _compute_universe_live_mask(
            active_base, stale_base, streak_base, self.max_stale_bars
        )

        override = self.stage1_override_box[0]
        if override is not None:
            ov_mask = override.mask_at(ts_ev, u)
            assert ov_mask is not None
            bbuf[sid, :u] = ov_mask & live & (~self.excluded_mask)
            return

        every_ns = self.every_ns
        bucket_id = (ts_ev - self.anchor_ns) // every_ns if every_ns is not None else None
        if self.state.should_reconstitute(every_ns, bucket_id):
            where_vals = bbuf[self.where_slot_id, :u] if self.where_slot_id is not None else None
            by_vals = fbuf[self.by_slot_id, :u] if self.by_slot_id is not None else None
            htf_fresh = tuple(
                self.step_active[tf_i, :u] & (~self.bar_is_ffilled[tf_i, :u])
                for tf_i in self.by_htf_indices
            )
            cand_mask = _compute_universe_candidate_mask(
                active_base=active_base,
                ffilled_base=self.bar_is_ffilled[b_idx, :u],
                stale_base=stale_base,
                live_base=live,
                excluded_mask=self.excluded_mask,
                htf_fresh_masks=htf_fresh,
                min_age_spec=self.min_age_spec,
                valid_bars_base=self.valid_bars_seen[b_idx, :u],
                first_valid_ts_base=self.first_valid_ts_ns[b_idx, :u],
                ts_ns=ts_ev,
                where_vals=where_vals,
                by_vals=by_vals,
            )
            eligible = np.flatnonzero(cand_mask).tolist()
            self.state.apply_reconstitution(
                eligible,
                eff_min_size=self.eff_min_size,
                is_ranked=self.is_ranked,
                by_vals=by_vals,
                tradable_symbols=self.tradable_symbols,
                is_top=self.is_top,
                k=self.k,
                buffer=self.buffer,
                every_ns=every_ns,
                bucket_id=bucket_id,
            )

        bbuf[sid, :] = False
        if self.state.is_active:
            for i in self.state.cohort:
                if bool(live[i]):
                    bbuf[sid, i] = True

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del fbuf
        self.state.reset()
        bbuf[self.slot_id, :] = False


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
        for idx, ind in enumerate(self.indicators):
            out = _NAN
            active = (
                (bool(step_active_tf[idx]) if is_vec else True)
                if simple_active
                else _lane_active(step_active_tf, idx, sym_idx, ref_indices, is_vec)
            )
            if active:
                if n_in == 1:
                    v0 = float(fbuf[in_slots[0], idx])
                    if _isfinite(v0):
                        ind.update_raw(v0)
                        if ind.initialized:
                            out = float(ind.value)
                else:
                    vals = tuple(float(fbuf[s, idx]) for s in in_slots)
                    if all(_isfinite(v) for v in vals):
                        ind.update_raw(*vals)
                        if ind.initialized:
                            out = float(ind.value)
            _write_slot(fbuf, sid, idx, out, is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        fbuf[self.slot_id, :] = _NAN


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
        c_slots = self.child_slots
        n_in = len(c_slots)
        for idx, ind in enumerate(self.indicators):
            if not _lane_active(step_active_tf, idx, self.sym_idx, self.ref_indices, self.is_vec):
                self._write_nan(idx, fbuf)
                continue
            if n_in == 1:
                v0 = float(fbuf[c_slots[0], idx])
                if not _isfinite(v0):
                    self._write_nan(idx, fbuf)
                    continue
                ind.update_raw(v0)
            else:
                vals = tuple(float(fbuf[s, idx]) for s in c_slots)
                if not all(_isfinite(v) for v in vals):
                    self._write_nan(idx, fbuf)
                    continue
                ind.update_raw(*vals)
            self.valid_counts[idx] += 1
            if not bool(ind.initialized) or int(self.valid_counts[idx]) < self.min_valid_bars:
                self._write_nan(idx, fbuf)
                continue
            self._write_vals(idx, _extract_multi_output_values(self.kind, ind), fbuf)

    def _write_nan(self, idx: int, fbuf: np.ndarray) -> None:
        col: int | slice = idx if self.is_vec else slice(None)
        self.multi_buf[:, col] = _NAN
        fbuf[self.slot_id, col] = _NAN

    def _write_vals(self, idx: int, vals: tuple[float, ...], fbuf: np.ndarray) -> None:
        col: int | slice = idx if self.is_vec else slice(None)
        for f_i, v in enumerate(vals):
            self.multi_buf[f_i, col] = v
        fbuf[self.slot_id, col] = vals[0]

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ind in self.indicators:
            ind.reset()
        self.valid_counts.fill(0)
        self.multi_buf.fill(_NAN)
        fbuf[self.slot_id, :] = _NAN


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
        fbuf[self.slot_id, :] = _NAN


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
                out = _NAN
            elif n_in == 1:
                out = ev.update(float(fbuf[in_slots[0], idx]))
            else:
                out = ev.update(*(float(fbuf[s, idx]) for s in in_slots))
            _write_slot(fbuf, self.slot_id, idx, out, self.is_vec)

    def reset(self, fbuf: np.ndarray, bbuf: np.ndarray) -> None:
        del bbuf
        for ev in self.evaluators:
            ev.reset()
        fbuf[self.slot_id, :] = _NAN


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


class BarFreshness(StrEnum):
    """Explicit bar availability state for a ``(timeframe, symbol)`` lane on a step."""

    UNINITIALIZED = "uninitialized"
    FRESH = "fresh"
    FFILLED = "ffilled"
    STALE_EXPIRED = "stale_expired"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class BarStateSnapshot:
    """Defensive snapshot of causal bar-freshness, active-age, and listing-age arrays."""

    prev_close: np.ndarray
    has_init_bar: np.ndarray
    step_active: np.ndarray
    missing_streak: np.ndarray
    bar_is_ffilled: np.ndarray
    stale_expired: np.ndarray
    active_age: np.ndarray
    first_valid_ts_ns: np.ndarray
    valid_bars_seen: np.ndarray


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
    value_when_execs: dict[int, _ValueWhenExec]
    session_range_execs: dict[int, _SessionRangeExec]
    udf_execs: dict[int, _StreamingExec]
    universe_select_execs: dict[int, _UniverseSelectExec]
    fbuf: np.ndarray
    bbuf: np.ndarray
    ohlcv: np.ndarray
    prev_close: np.ndarray
    has_init_bar: np.ndarray
    step_active: np.ndarray
    missing_streak: np.ndarray
    bar_is_ffilled: np.ndarray
    stale_expired: np.ndarray
    active_age: np.ndarray
    first_valid_ts_ns: np.ndarray
    valid_bars_seen: np.ndarray
    ts_box: np.ndarray
    stage1_override_box: list[_Stage1OverrideSchedule | None] = field(
        default_factory=lambda: [None]
    )
    raw_stage1_override: Mapping[int, frozenset[str]] | None = None

    def set_stage1_universe_override(
        self, ts_to_symbols: Mapping[int, frozenset[str]] | None
    ) -> None:
        """Install or clear an exact pre-computed Stage-1 universe cohort override schedule."""
        self.raw_stage1_override = ts_to_symbols
        if ts_to_symbols is None:
            self.stage1_override_box[0] = None
            return
        u = self.num_tradable
        if not ts_to_symbols or u <= 0:
            self.stage1_override_box[0] = _Stage1OverrideSchedule(
                sorted_ts=np.empty(0, dtype=np.int64),
                masks_2d=np.empty((0, max(1, u)), dtype=np.bool_),
            )
            return
        sorted_items = sorted((int(k), v) for k, v in ts_to_symbols.items())
        sorted_ts = np.asarray([k for k, _ in sorted_items], dtype=np.int64)
        masks_2d = np.zeros((len(sorted_items), u), dtype=np.bool_)
        trad_map = {self.all_symbols[i]: i for i in range(u)}
        for row_i, (_, syms) in enumerate(sorted_items):
            for s in syms:
                col_i = trad_map.get(s)
                if col_i is not None:
                    masks_2d[row_i, col_i] = True
        self.stage1_override_box[0] = _Stage1OverrideSchedule(
            sorted_ts=sorted_ts,
            masks_2d=masks_2d,
        )

    def reset(self) -> None:
        self.fbuf.fill(_NAN)
        self.bbuf.fill(False)
        self.ohlcv.fill(_NAN)
        self.step_active.fill(False)
        self.reset_bar_state()
        self.ts_box[0] = 0
        for sub in self.sub_tapes:
            for cex in sub.const_executors:
                cex.reset(self.fbuf, self.bbuf)
            for ex in sub.executors:
                ex.reset(self.fbuf, self.bbuf)

    def snapshot_bar_state(self) -> BarStateSnapshot:
        """Return defensive copies of causal bar-freshness, active-age, and listing-age arrays."""
        return BarStateSnapshot(
            prev_close=self.prev_close.copy(),
            has_init_bar=self.has_init_bar.copy(),
            step_active=self.step_active.copy(),
            missing_streak=self.missing_streak.copy(),
            bar_is_ffilled=self.bar_is_ffilled.copy(),
            stale_expired=self.stale_expired.copy(),
            active_age=self.active_age.copy(),
            first_valid_ts_ns=self.first_valid_ts_ns.copy(),
            valid_bars_seen=self.valid_bars_seen.copy(),
        )

    def reset_bar_state(self) -> None:
        """Reset causal bar-freshness, active-age, and listing-age arrays prior to replay."""
        self.prev_close.fill(_NAN)
        self.has_init_bar.fill(False)
        self.step_active.fill(False)
        self.missing_streak.fill(0)
        self.bar_is_ffilled.fill(False)
        self.stale_expired.fill(False)
        self.active_age.fill(0)
        self.first_valid_ts_ns.fill(-1)
        self.valid_bars_seen.fill(0)

    def restore_bar_state(self, snap: BarStateSnapshot) -> None:
        """Restore causal bar-freshness, active-age, and listing-age arrays from snapshot."""
        self.prev_close[...] = snap.prev_close
        self.has_init_bar[...] = snap.has_init_bar
        self.step_active[...] = snap.step_active
        self.missing_streak[...] = snap.missing_streak
        self.bar_is_ffilled[...] = snap.bar_is_ffilled
        self.stale_expired[...] = snap.stale_expired
        self.active_age[...] = snap.active_age
        self.first_valid_ts_ns[...] = snap.first_valid_ts_ns
        self.valid_bars_seen[...] = snap.valid_bars_seen

    def _load_1d_list(
        self,
        raw: object,
        target: np.ndarray,
        cast_fn: Callable[[Any], Any],
        *,
        is_vec: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> bool:
        if not isinstance(raw, list):
            return False
        if is_vec and lane_map is not None:
            if len(lane_map) != target.shape[0]:
                return False
            for dst_idx, src_idx in enumerate(lane_map):
                if src_idx is not None and 0 <= src_idx < len(raw):
                    target[dst_idx] = cast_fn(raw[src_idx])
            return True
        if len(raw) != target.shape[0]:
            return False
        for idx, v in enumerate(raw):
            target[idx] = cast_fn(v)
        return True

    def dump_hold_state(self) -> dict[str, list[bool]]:
        return {str(sid): ex.latches.tolist() for sid, ex in self.hold_execs.items()}

    def load_hold_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        for sid_str, vals in raw.items():
            sid = int(sid_str)
            ex = self.hold_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown hold slot_id {sid} in checkpoint.")
                continue
            ok = self._load_1d_list(vals, ex.latches, bool, is_vec=ex.is_vec, lane_map=lane_map)
            if not ok:
                if strict:
                    raise ValueError(f"Mismatched hold_latches shape for slot_id {sid}.")
                continue
            for idx, v in enumerate(ex.latches.tolist()):
                _write_slot(self.bbuf, sid, idx, bool(v), ex.is_vec)

    def dump_cooldown_state(self) -> dict[str, dict[str, list[int] | list[bool]]]:
        return {
            str(sid): {
                "step_counts": ex.step_counts.tolist(),
                "last_fired": ex.last_fired.tolist(),
                "outputs": self.bbuf[sid, : ex.last_fired.shape[0]].tolist(),
            }
            for sid, ex in self.cooldown_execs.items()
        }

    def load_cooldown_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        for sid_str, entry in raw.items():
            sid = int(sid_str)
            ex = self.cooldown_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown cooldown slot_id {sid} in checkpoint.")
                continue
            if not isinstance(entry, Mapping):
                if strict:
                    raise ValueError(f"Invalid cooldown_states entry for slot_id {sid}.")
                continue
            lanes = ex.last_fired.shape[0]
            ok_sc = self._load_1d_list(
                entry.get("step_counts"), ex.step_counts, int, is_vec=ex.is_vec, lane_map=lane_map
            )
            ok_lf = self._load_1d_list(
                entry.get("last_fired"), ex.last_fired, int, is_vec=ex.is_vec, lane_map=lane_map
            )
            if strict and not (ok_sc and ok_lf):
                raise ValueError(f"Mismatched cooldown_states shape for slot_id {sid}.")
            out_raw = entry.get("outputs")
            out_list = out_raw if isinstance(out_raw, list) else None
            for idx in range(lanes):
                src_idx = lane_map[idx] if (ex.is_vec and lane_map is not None) else idx
                if out_list is not None and src_idx is not None and 0 <= src_idx < len(out_list):
                    b_val = bool(out_list[src_idx])
                else:
                    b_val = (
                        int(ex.last_fired[idx]) >= 0
                        and int(ex.last_fired[idx]) == int(ex.step_counts[idx]) - 1
                    )
                _write_slot(self.bbuf, sid, idx, b_val, ex.is_vec)

    def dump_value_when_state(self) -> dict[str, list[float | None]]:
        return {
            str(sid): [_encode_opt_float(float(v)) for v in ex.latches.tolist()]
            for sid, ex in self.value_when_execs.items()
        }

    def load_value_when_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        for sid_str, vals in raw.items():
            sid = int(sid_str)
            ex = self.value_when_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown value_when slot_id {sid} in checkpoint.")
                continue
            ok = self._load_1d_list(
                vals, ex.latches, _decode_opt_float, is_vec=ex.is_vec, lane_map=lane_map
            )
            if not ok:
                if strict:
                    raise ValueError(f"Mismatched value_when_latches shape for slot_id {sid}.")
                continue
            for idx, v in enumerate(ex.latches.tolist()):
                _write_slot(self.fbuf, sid, idx, float(v), ex.is_vec)

    def dump_session_range_state(self) -> dict[str, dict[str, list[int] | list[float | None]]]:
        return {
            str(sid): {
                "last_session_ids": ex.last_session_ids.tolist(),
                "running_high": [_encode_opt_float(float(v)) for v in ex.running_high.tolist()],
                "running_low": [_encode_opt_float(float(v)) for v in ex.running_low.tolist()],
            }
            for sid, ex in self.session_range_execs.items()
        }

    def load_session_range_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        for sid_str, entry in raw.items():
            sid = int(sid_str)
            ex = self.session_range_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown session_range slot_id {sid} in checkpoint.")
                continue
            if not isinstance(entry, Mapping):
                if strict:
                    raise ValueError(f"Invalid session_range_states entry for slot_id {sid}.")
                continue
            ok_id = self._load_1d_list(
                entry.get("last_session_ids"),
                ex.last_session_ids,
                int,
                is_vec=ex.is_vec,
                lane_map=lane_map,
            )
            ok_hi = self._load_1d_list(
                entry.get("running_high"),
                ex.running_high,
                _decode_opt_float,
                is_vec=ex.is_vec,
                lane_map=lane_map,
            )
            ok_lo = self._load_1d_list(
                entry.get("running_low"),
                ex.running_low,
                _decode_opt_float,
                is_vec=ex.is_vec,
                lane_map=lane_map,
            )
            if strict and not (ok_id and ok_hi and ok_lo):
                raise ValueError(f"Mismatched session_range_states shape for slot_id {sid}.")
            ex.sync_outputs(self.fbuf)

    def dump_udf_state(self) -> dict[str, list[dict[str, Any]]]:
        return {
            str(sid): [ev.save_state() for ev in ex.evaluators]
            for sid, ex in self.udf_execs.items()
        }

    def load_udf_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        for sid_str, lane_states in raw.items():
            sid = int(sid_str)
            ex = self.udf_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown udf slot_id {sid} in checkpoint.")
                continue
            if not isinstance(lane_states, list):
                if strict:
                    raise ValueError(f"Invalid udf_states entry for slot_id {sid}.")
                continue
            if ex.is_vec and lane_map is not None:
                for dst_idx, src_idx in enumerate(lane_map):
                    if src_idx is not None and 0 <= src_idx < len(lane_states):
                        st = lane_states[src_idx]
                        if isinstance(st, Mapping):
                            ev = ex.evaluators[dst_idx]
                            ev.load_state(st)
                            _write_slot(self.fbuf, sid, dst_idx, ev.value, ex.is_vec)
                continue
            if len(lane_states) != len(ex.evaluators):
                if strict:
                    raise ValueError(f"Mismatched udf_states lane count for slot_id {sid}.")
                continue
            for idx, (ev, st) in enumerate(zip(ex.evaluators, lane_states, strict=True)):
                if isinstance(st, Mapping):
                    ev.load_state(st)
                    _write_slot(self.fbuf, sid, idx, ev.value, ex.is_vec)

    def dump_universe_select_state(self) -> dict[str, dict[str, Any]]:
        return {
            str(sid): ex.state.to_payload(
                ex.tradable_symbols,
                self.bbuf[sid, : self.num_tradable].tolist(),
            )
            for sid, ex in self.universe_select_execs.items()
        }

    def load_universe_select_state(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        del lane_map
        u = self.num_tradable
        b_idx = self.base_tf_idx
        for sid_str, entry in raw.items():
            sid = int(sid_str)
            ex = self.universe_select_execs.get(sid)
            if ex is None:
                if strict:
                    raise ValueError(f"Unknown universe_select slot_id {sid} in checkpoint.")
                continue
            if not isinstance(entry, Mapping):
                if strict:
                    raise ValueError(f"Invalid universe_select_states entry for slot_id {sid}.")
                continue
            ex.state = UniverseCohortState.from_payload(
                entry,
                tradable_sym_to_idx=ex.tradable_sym_to_idx,
                excluded_mask=ex.excluded_mask,
            )
            self.bbuf[sid, :] = False
            out_raw = entry.get("outputs")
            if isinstance(out_raw, list) and len(out_raw) == u:
                for i, v in enumerate(out_raw):
                    self.bbuf[sid, i] = bool(v)
            elif ex.state.is_active:
                max_sb = ex.max_stale_bars
                for i in ex.state.cohort:
                    self.bbuf[sid, i] = (
                        bool(self.has_init_bar[b_idx, i])
                        and not bool(self.stale_expired[b_idx, i])
                        and (max_sb is None or int(self.missing_streak[b_idx, i]) <= max_sb)
                    )

    def dump_stateful_slots(self) -> dict[str, Any]:
        """Dump all stateful slot maps under their canonical persisted-payload keys."""
        return {
            "hold_latches": self.dump_hold_state(),
            "cooldown_states": self.dump_cooldown_state(),
            "value_when_latches": self.dump_value_when_state(),
            "session_range_states": self.dump_session_range_state(),
            "udf_states": self.dump_udf_state(),
            "universe_select_states": self.dump_universe_select_state(),
        }

    def load_stateful_slots(
        self,
        raw: Mapping[str, object],
        *,
        strict: bool = False,
        tradable_lane_map: tuple[int | None, ...] | None = None,
    ) -> None:
        """Restore all present stateful slot maps from a persisted payload or snapshot."""
        for key, loader in (
            ("hold_latches", self.load_hold_state),
            ("cooldown_states", self.load_cooldown_state),
            ("value_when_latches", self.load_value_when_state),
            ("session_range_states", self.load_session_range_state),
            ("udf_states", self.load_udf_state),
            ("universe_select_states", self.load_universe_select_state),
        ):
            section = raw.get(key)
            if isinstance(section, Mapping):
                loader(section, strict=strict, lane_map=tradable_lane_map)


def _build_slot_executor(
    slot: SlotSpec,
    *,
    plan: StrategyPlan,
    sym_to_idx: dict[str, int],
    tf_to_idx: dict[str, int],
    base_tf_idx: int,
    aux_name_to_col: dict[str, int],
    ts_box: np.ndarray,
    step_active: np.ndarray,
    bar_is_ffilled: np.ndarray,
    stale_expired: np.ndarray,
    missing_streak: np.ndarray,
    active_age: np.ndarray,
    first_valid_ts_ns: np.ndarray,
    valid_bars_seen: np.ndarray,
    tf_i: int,
    stage1_override_box: list[_Stage1OverrideSchedule | None],
    num_tradable: int,
    width: int,
    multi_buffers: dict[int, np.ndarray],
    hold_execs: dict[int, _HoldExec],
    cooldown_execs: dict[int, _CooldownExec],
    value_when_execs: dict[int, _ValueWhenExec],
    session_range_execs: dict[int, _SessionRangeExec],
    udf_execs: dict[int, _StreamingExec],
    universe_select_execs: dict[int, _UniverseSelectExec],
) -> _SlotExecutor:
    sid = slot.slot_id
    expr = slot.expr
    is_vec = slot.is_per_symbol
    lanes = num_tradable if is_vec else 1
    sym_idx = sym_to_idx[slot.symbol_scope] if slot.symbol_scope is not None else None
    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))

    if isinstance(expr, _NAUTILUS_SCALAR_EXPRS):
        return _NautilusScalarExec(
            slot_id=sid,
            input_slot_ids=slot.child_slots,
            is_vec=is_vec,
            sym_idx=sym_idx,
            ref_indices=ref_indices,
            indicators=tuple(_make_nautilus_scalar_indicator(expr) for _ in range(lanes)),
        )
    if isinstance(expr, _STREAMING_EXPRS):
        s_exec = _StreamingExec(
            slot_id=sid,
            input_slot_ids=slot.child_slots,
            is_vec=is_vec,
            sym_idx=sym_idx,
            ref_indices=ref_indices,
            evaluators=tuple(_make_streaming_evaluator(expr) for _ in range(lanes)),
        )
        if isinstance(expr, UdfExpr):
            udf_execs[sid] = s_exec
        return s_exec

    match expr:
        case LiteralExpr(value=val, _dtype=dt):
            is_b = dt is ExprDType.BOOL
            return _LiteralExec(slot_id=sid, value=bool(val) if is_b else float(val), is_bool=is_b)

        case BarField() | StreamField():
            return _BarFieldExec(
                slot_id=sid,
                col_idx=_resolve_field_col(expr, aux_name_to_col),
                num_tradable=num_tradable,
                sym_idx=sym_to_idx[expr.symbol] if expr.symbol is not None else None,
            )

        case BarStateExpr(kind=bs_kind, symbol=bs_sym):
            return _BarStateExec(
                slot_id=sid,
                kind=bs_kind,
                num_tradable=num_tradable,
                missing_streak_tf=missing_streak[tf_i],
                active_age_tf=active_age[tf_i],
                first_valid_ts_ns_tf=first_valid_ts_ns[tf_i],
                ts_box=ts_box,
                sym_idx=sym_to_idx[bs_sym] if bs_sym is not None else None,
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
                is_bool_in=left_expr.dtype is ExprDType.BOOL,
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
                prev_left=np.full(lanes, _NAN, dtype=np.float64),
                prev_right=np.full(lanes, _NAN, dtype=np.float64),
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

        case ValueWhenExpr(reset=reset_expr):
            vw_exec = _ValueWhenExec(
                slot_id=sid,
                src_slot_id=slot.child_slots[0],
                when_slot_id=slot.child_slots[1],
                reset_slot_id=slot.child_slots[2] if reset_expr is not None else None,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                latches=np.full(lanes, _NAN, dtype=np.float64),
            )
            value_when_execs[sid] = vw_exec
            return vw_exec

        case SessionRangeNode():
            mbuf = np.full((4, width), _NAN, dtype=np.float64)
            multi_buffers[sid] = mbuf
            sr_exec = _SessionRangeExec(
                slot_id=sid,
                expr=expr,
                high_slot_id=slot.child_slots[0],
                low_slot_id=slot.child_slots[1],
                ts_box=ts_box,
                is_vec=is_vec,
                sym_idx=sym_idx,
                ref_indices=ref_indices,
                last_session_ids=np.full(lanes, _NO_SESSION, dtype=np.int64),
                running_high=np.full(lanes, _NAN, dtype=np.float64),
                running_low=np.full(lanes, _NAN, dtype=np.float64),
                multi_buf=mbuf,
                proj_slots=[],
            )
            session_range_execs[sid] = sr_exec
            return sr_exec

        case (
            OutputFieldExpr(root=root_node, field_name=fname)
            | SessionRangeFieldExpr(root=root_node, field_name=fname)
        ):
            root_sid = slot.child_slots[0]
            f_idx = root_node.output_fields().index(fname)
            if isinstance(expr, SessionRangeFieldExpr):
                session_range_execs[root_sid].proj_slots.append((sid, f_idx))
            return _OutputFieldProjExec(
                slot_id=sid,
                field_idx=f_idx,
                multi_buf=multi_buffers[root_sid],
            )

        case CsExpr():
            src_sid, fac_sid, wb_sid, where_sid = _unpack_cs_child_slots(expr, slot.child_slots)
            return _CsExec(
                slot_id=sid,
                src_slot_id=src_sid,
                node=expr,
                uni_mask_slot=slot.uni_mask_slot,
                num_tradable=num_tradable,
                factor_slot_id=fac_sid,
                weight_by_slot_id=wb_sid,
                where_slot_id=where_sid,
            )

        case UniverseSelectExpr():
            assert plan.base_timeframe is not None and plan.tradable_symbols is not None
            base_tf = plan.base_timeframe
            u_spec = expr.spec
            where_sid, by_sid = expr.resolve_child_slots(slot.child_slots)
            every_ns = (
                None
                if u_spec.every is None or u_spec.every == "base"
                else u_spec.resolve_every_ns(base_tf)
            )
            anchor_ns = u_spec.resolve_anchor_ns(every_ns) if every_ns is not None else 0
            max_stale_bars = resolve_ffill_limit(u_spec.max_stale, base_tf)
            by_htf_indices = tuple(tf_to_idx[tf] for tf in expr.by_timeframes if tf != base_tf)
            trad_syms = plan.tradable_symbols
            excl_set = frozenset(u_spec.exclude)
            excl_mask = np.asarray([s in excl_set for s in trad_syms], dtype=np.bool_)
            is_top = u_spec.top is not None
            k_val = u_spec.top if u_spec.top is not None else (u_spec.bottom or 0)
            us_exec = _UniverseSelectExec(
                slot_id=sid,
                where_slot_id=where_sid,
                by_slot_id=by_sid,
                is_ranked=u_spec.is_ranked,
                is_top=is_top,
                k=k_val,
                buffer=u_spec.buffer,
                eff_min_size=u_spec.min_size if u_spec.min_size is not None else 1,
                every_ns=every_ns,
                anchor_ns=anchor_ns,
                min_age_spec=u_spec.min_age_spec,
                max_stale_bars=max_stale_bars,
                by_htf_indices=by_htf_indices,
                tradable_symbols=trad_syms,
                tradable_sym_to_idx={s: i for i, s in enumerate(trad_syms)},
                excluded_mask=excl_mask,
                num_tradable=num_tradable,
                base_tf_idx=base_tf_idx,
                ts_box=ts_box,
                step_active=step_active,
                bar_is_ffilled=bar_is_ffilled,
                stale_expired=stale_expired,
                missing_streak=missing_streak,
                first_valid_ts_ns=first_valid_ts_ns,
                valid_bars_seen=valid_bars_seen,
                stage1_override_box=stage1_override_box,
            )
            universe_select_execs[sid] = us_exec
            return us_exec

        case MultiOutputRoot():
            kind, n_fields, min_valid, factory = _make_multi_output_spec(expr)
            mbuf = np.full((n_fields, width), _NAN, dtype=np.float64)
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

    fbuf = np.full((num_slots, width), _NAN, dtype=np.float64)
    bbuf = np.zeros((num_slots, width), dtype=np.bool_)
    ohlcv = np.full((num_tfs, num_all_syms, num_cols), _NAN, dtype=np.float64)
    prev_close = np.full((num_tfs, num_all_syms), _NAN, dtype=np.float64)
    has_init_bar = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    step_active = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    missing_streak = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    bar_is_ffilled = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    stale_expired = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    active_age = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    first_valid_ts_ns = np.full((num_tfs, num_all_syms), -1, dtype=np.int64)
    valid_bars_seen = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    ts_box = np.zeros(1, dtype=np.int64)
    stage1_override_box: list[_Stage1OverrideSchedule | None] = [None]
    tf_to_idx = {tf: i for i, tf in enumerate(plan.timeframes)}
    base_tf_idx = tf_to_idx[plan.base_timeframe]

    multi_buffers: dict[int, np.ndarray] = {}
    hold_execs: dict[int, _HoldExec] = {}
    cooldown_execs: dict[int, _CooldownExec] = {}
    value_when_execs: dict[int, _ValueWhenExec] = {}
    session_range_execs: dict[int, _SessionRangeExec] = {}
    udf_execs: dict[int, _StreamingExec] = {}
    universe_select_execs: dict[int, _UniverseSelectExec] = {}
    execs_by_tf: dict[str, list[_SlotExecutor]] = {tf: [] for tf in plan.timeframes}
    consts_by_tf: dict[str, list[_LiteralExec]] = {tf: [] for tf in plan.timeframes}
    sym_sets_by_tf: dict[str, set[int]] = {tf: set() for tf in plan.timeframes}
    sym_sets_by_tf[plan.base_timeframe].update(range(num_tradable))

    for slot in plan.slots:
        tf_key = slot.tf_scope if slot.tf_scope is not None else plan.base_timeframe
        tf_i = tf_to_idx[tf_key]
        if isinstance(slot.expr, BarField | StreamField | BarStateExpr):
            if slot.expr.symbol is not None:
                sym_sets_by_tf[tf_key].add(sym_to_idx[slot.expr.symbol])
            else:
                sym_sets_by_tf[tf_key].update(range(num_tradable))
        elif isinstance(slot.expr, UniverseSelectExpr):
            for htf in slot.expr.by_timeframes:
                if htf in sym_sets_by_tf:
                    sym_sets_by_tf[htf].update(range(num_tradable))
        ex = _build_slot_executor(
            slot,
            plan=plan,
            sym_to_idx=sym_to_idx,
            tf_to_idx=tf_to_idx,
            base_tf_idx=base_tf_idx,
            aux_name_to_col=aux_name_to_col,
            ts_box=ts_box,
            step_active=step_active,
            bar_is_ffilled=bar_is_ffilled,
            stale_expired=stale_expired,
            missing_streak=missing_streak,
            active_age=active_age,
            first_valid_ts_ns=first_valid_ts_ns,
            valid_bars_seen=valid_bars_seen,
            tf_i=tf_i,
            stage1_override_box=stage1_override_box,
            num_tradable=num_tradable,
            width=width,
            multi_buffers=multi_buffers,
            hold_execs=hold_execs,
            cooldown_execs=cooldown_execs,
            value_when_execs=value_when_execs,
            session_range_execs=session_range_execs,
            udf_execs=udf_execs,
            universe_select_execs=universe_select_execs,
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
        value_when_execs=value_when_execs,
        session_range_execs=session_range_execs,
        udf_execs=udf_execs,
        universe_select_execs=universe_select_execs,
        fbuf=fbuf,
        bbuf=bbuf,
        ohlcv=ohlcv,
        prev_close=prev_close,
        has_init_bar=has_init_bar,
        step_active=step_active,
        missing_streak=missing_streak,
        bar_is_ffilled=bar_is_ffilled,
        stale_expired=stale_expired,
        active_age=active_age,
        first_valid_ts_ns=first_valid_ts_ns,
        valid_bars_seen=valid_bars_seen,
        ts_box=ts_box,
        stage1_override_box=stage1_override_box,
    )
