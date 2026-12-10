"""Standalone NaN-gated O(1) and ring-buffer streaming TA evaluators."""

import bisect
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final
lazy from collections import deque
lazy from collections.abc import Callable, Mapping

lazy import numpy as np
lazy from nautilus_trader.indicators import (
    DirectionalMovement,
    SimpleMovingAverage,
    WilderMovingAverage,
)

from naughty.expr import Expr, InvalidExprError
from naughty.expr.validation import require_ddof
from naughty.ta.nodes import (
    AdxExpr,
    RetExpr,
    RetVolExpr,
    RollingBetaExpr,
    RollingOp,
    RollingStatExpr,
    StreamingOpLiteral,
    UdfExpr,
    _require_param_bool,
    _require_param_int_ge,
    _require_param_pos_float,
    _resolve_udf_warmup,
)

_MEDIAN_BISECT_MAX_WINDOW: Final[int] = 2048
_UDF_PREALLOC_VIEWS_MAX_W: Final[int] = 2048
_MIN_RESYNC_INTERVAL: Final[int] = 256
_WELFORD_SCALE_GUARD: Final[float] = 1e-22
_WELFORD_PEAK_DROP_RATIO: Final[float] = 1e-10
_WELFORD_VAR_PEAK_DROP_RATIO: Final[float] = 1e-4
_WELFORD_VAR_MEAN_GUARD: Final[float] = 1e-10

_isfinite = math.isfinite
_sqrt = math.sqrt
_log = math.log
_nan = math.nan
_bisect_left = bisect.bisect_left
_insort = bisect.insort


def _copy_list_ring(buf: list[float], head: int, cap: int, out: np.ndarray) -> np.ndarray:
    if head == 0:
        out[:] = buf
    else:
        first_len = cap - head
        out[:first_len] = buf[head:]
        out[first_len:] = buf[:head]
    return out


def _clamp_0_100(val: float) -> float:
    return 0.0 if val < 0.0 else (100.0 if val > 100.0 else val)


def _bar_return(x: float, prev: float, is_log: bool) -> float:
    if is_log:
        if x <= 0.0 or prev <= 0.0:
            return _nan
        ratio = x / prev
        return _log(ratio) if (ratio > 0.0 and _isfinite(ratio)) else _nan
    return (x / prev - 1.0) if prev != 0.0 else _nan


@dataclass(slots=True)
class RingBuffer:
    """Pre-allocated circular ``float`` buffer with O(1) push and lag access."""

    capacity: int
    _buf: list[float] = field(init=False, repr=False, compare=False)
    _head: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        _require_param_int_ge(self.capacity, 1, "capacity", "RingBuffer")
        self._buf = [math.nan] * self.capacity

    @property
    def count(self) -> int:
        """Number of valid elements currently stored (``0 <= count <= capacity``)."""
        return self._count

    @property
    def full(self) -> bool:
        """Return ``True`` iff ``count == capacity``."""
        return self._count == self.capacity

    def push(self, value: float) -> float:
        """Push ``value`` in O(1), returning the evicted oldest value if full else ``NaN``."""
        head = self._head
        buf = self._buf
        cap = self.capacity
        if self._count == cap:
            evicted = buf[head]
            buf[head] = value
        else:
            evicted = math.nan
            buf[head] = value
            self._count += 1
        nxt = head + 1
        self._head = 0 if nxt == cap else nxt
        return evicted

    def oldest(self) -> float:
        """Return the oldest element in the buffer, or ``NaN`` if empty."""
        cnt = self._count
        if cnt == 0:
            return math.nan
        return self._buf[0] if cnt < self.capacity else self._buf[self._head]

    def latest(self) -> float:
        """Return the most recently pushed element, or ``NaN`` if empty."""
        if self._count == 0:
            return math.nan
        idx = self._head - 1
        return self._buf[idx if idx >= 0 else self.capacity - 1]

    def lag(self, steps: int) -> float:
        """Return element ``steps`` bars back (``0`` = latest), or ``NaN`` if unavailable."""
        if steps < 0 or steps >= self._count:
            return math.nan
        return self._buf[(self._head - 1 - steps) % self.capacity]

    def to_array(self, out: np.ndarray | None = None) -> np.ndarray:
        """Extract stored values in chronological order ``oldest -> newest``."""
        cnt = self._count
        if cnt == 0:
            return np.empty(0, dtype=np.float64)
        buf = self._buf
        cap = self.capacity
        if cnt < cap:
            if out is not None and out.shape == (cnt,):
                out[:] = buf[:cnt]
                return out
            return np.array(buf[:cnt], dtype=np.float64)
        target = (
            out if (out is not None and out.shape == (cap,)) else np.empty(cap, dtype=np.float64)
        )
        return _copy_list_ring(buf, self._head, cap, target)

    def reset(self) -> None:
        """Clear all stored elements and reset cursor state."""
        self._buf = [math.nan] * self.capacity
        self._head = 0
        self._count = 0


class StreamingStatOp(StrEnum):
    """Streaming univariate operator kind handled by ``StreamingRollingStats``."""

    RET = "ret"
    RET_VOL = "ret_vol"
    STD = "std"
    ZSCORE = "zscore"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    SUM = "sum"


def _normalize_streaming_op(
    op: RollingOp | StreamingStatOp | StreamingOpLiteral,
) -> StreamingStatOp:
    if isinstance(op, StreamingStatOp):
        return op
    if isinstance(op, RollingOp):
        return StreamingStatOp(op.value)
    if isinstance(op, str):
        try:
            return StreamingStatOp(op)
        except ValueError as exc:
            raise InvalidExprError(f"Unsupported StreamingRollingStats op {op!r}.") from exc
    raise InvalidExprError(f"Unsupported StreamingRollingStats op {op!r}.")


@dataclass(slots=True)
class _StreamingVariance:
    """Guarded O(1) sliding Welford variance/z-score kernel with shifted ring resync."""

    window: int
    denom: int
    _ring: list[float] = field(init=False, repr=False, compare=False)
    _scratch: np.ndarray = field(init=False, repr=False, compare=False)
    _resync_interval: int = field(init=False, repr=False, compare=False)
    _head: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _mean: float = field(init=False, repr=False, compare=False, default=0.0)
    _m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _peak_m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _prev_x: float = field(init=False, repr=False, compare=False, default=math.nan)
    _flat_run: int = field(init=False, repr=False, compare=False, default=0)
    _resync_counter: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        self._ring = [_nan] * self.window
        self._scratch = np.empty(self.window, dtype=np.float64)
        self._resync_interval = max(_MIN_RESYNC_INTERVAL, 4 * self.window)

    def reset(self) -> None:
        self._ring = [_nan] * self.window
        self._head = 0
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._peak_m2 = 0.0
        self._prev_x = _nan
        self._flat_run = 0
        self._resync_counter = 0

    def push(self, x: float) -> tuple[bool, float, float]:
        """Push a finite sample and return ``(ready, std, x - mean)``."""
        win = self.window
        self._flat_run = self._flat_run + 1 if x == self._prev_x else 1
        self._prev_x = x

        ring = self._ring
        head = self._head
        cnt = self._count
        if cnt < win:
            ring[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            cnt += 1
            self._count = cnt
            dx = x - self._mean
            new_mean = self._mean + dx / cnt
            m2 = self._m2 + dx * (x - new_mean)
            self._mean = new_mean
            self._m2 = m2
            if m2 > self._peak_m2:
                self._peak_m2 = m2
            if cnt < win:
                return False, _nan, _nan
        else:
            old = ring[head]
            ring[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            mx = self._mean
            u_n = x - mx
            u_o = old - mx
            du = u_n - u_o
            new_mean = mx + du / win
            m2 = self._m2 + (u_n * u_n - u_o * u_o) - (du * du) / win
            self._mean = new_mean
            self._m2 = m2

        if self._flat_run >= win:
            self._mean = x
            self._m2 = 0.0
            self._peak_m2 = 0.0
            self._resync_counter = 0
            return True, 0.0, 0.0

        peak = self._peak_m2
        if m2 > peak:
            peak = m2
            self._peak_m2 = m2
        rc = self._resync_counter + 1
        self._resync_counter = rc

        mm = new_mean * new_mean
        xx = x * x
        scale_guard = _WELFORD_VAR_MEAN_GUARD * (mm if mm > xx else xx) * win
        floor_guard = _WELFORD_SCALE_GUARD * win
        if scale_guard < floor_guard:
            scale_guard = floor_guard

        if rc >= self._resync_interval or not (
            m2 > scale_guard and m2 > _WELFORD_VAR_PEAK_DROP_RATIO * peak
        ):
            arr = _copy_list_ring(ring, self._head, win, self._scratch)
            a0 = float(arr[0])
            shifted = arr - a0
            if bool(np.all(shifted == 0.0)):
                self._mean = a0
                self._m2 = 0.0
                self._peak_m2 = 0.0
                self._resync_counter = 0
                return True, 0.0, 0.0
            mean_sh = float(shifted.mean())
            diff = shifted - mean_sh
            m2 = float(np.dot(diff, diff))
            self._mean = a0 + mean_sh
            self._m2 = m2
            self._peak_m2 = m2
            self._resync_counter = 0
            sd = _sqrt(m2 / self.denom) if (m2 > 0.0 and self.denom > 0) else 0.0
            return True, sd, (x - a0) - mean_sh

        sd = _sqrt(m2 / self.denom) if (m2 > 0.0 and self.denom > 0) else 0.0
        return True, sd, x - new_mean


@dataclass(slots=True)
class StreamingRollingStats:
    """NaN-gated streaming evaluator for ret, ret_vol, std, zscore, min, max, median, sum."""

    op: StreamingStatOp
    window: int
    log: bool = False
    ddof: int = 1
    update: Callable[[float], float] = field(init=False, repr=False, compare=False)
    _reset_op: Callable[[], None] = field(init=False, repr=False, compare=False)
    _ring: RingBuffer | None = field(init=False, repr=False, compare=False, default=None)
    _scratch: np.ndarray | None = field(init=False, repr=False, compare=False, default=None)
    _dq_idx: deque[int] | None = field(init=False, repr=False, compare=False, default=None)
    _var: _StreamingVariance | None = field(init=False, repr=False, compare=False, default=None)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __init__(
        self,
        op: RollingOp | StreamingStatOp | StreamingOpLiteral,
        window: int,
        *,
        log: bool = False,
        ddof: int = 1,
    ) -> None:
        norm_op = _normalize_streaming_op(op)
        checked_ddof = require_ddof(ddof, f"StreamingRollingStats({norm_op.value})")
        min_w = (
            2
            if (
                norm_op is StreamingStatOp.RET_VOL
                or (norm_op in (StreamingStatOp.STD, StreamingStatOp.ZSCORE) and checked_ddof == 1)
            )
            else 1
        )
        checked_win = _require_param_int_ge(
            window, min_w, "window", f"StreamingRollingStats({norm_op.value})"
        )
        self.op = norm_op
        self.window = checked_win
        self.log = _require_param_bool(log, "log", "StreamingRollingStats")
        self.ddof = checked_ddof
        self._ring = None
        self._scratch = None
        self._dq_idx = None
        self._var = None
        self._value = _nan
        self._initialized = False
        self.update, self._reset_op = self._build_op_handlers(norm_op)

    def _emit(self, val: float) -> float:
        self._initialized = True
        self._value = val
        return val

    def _emit_nan(self) -> float:
        self._value = _nan
        return _nan

    def _build_op_handlers(
        self, op: StreamingStatOp
    ) -> tuple[Callable[[float], float], Callable[[], None]]:
        win = self.window
        is_log = self.log
        ddof = self.ddof

        match op:
            case StreamingStatOp.RET:
                ring = RingBuffer(win)
                self._ring = ring

                def _update_ret(x: float) -> float:
                    if not _isfinite(x):
                        return self._emit_nan()
                    prev = ring.push(x)
                    if prev != prev:
                        return self._emit_nan()
                    out = _bar_return(x, prev, is_log)
                    return self._emit(out) if _isfinite(out) else self._emit_nan()

                return _update_ret, ring.reset

            case StreamingStatOp.RET_VOL:
                sv = _StreamingVariance(win, win - ddof)
                self._var = sv
                prev_px = _nan

                def _update_ret_vol(x: float) -> float:
                    nonlocal prev_px
                    if not _isfinite(x):
                        return self._emit_nan()
                    p = prev_px
                    prev_px = x
                    if p == p:
                        r = _bar_return(x, p, is_log)
                        if _isfinite(r):
                            ready, sd, _ = sv.push(r)
                            if ready:
                                return self._emit(sd)
                    return self._emit_nan()

                def _reset_ret_vol() -> None:
                    nonlocal prev_px
                    prev_px = _nan
                    sv.reset()

                return _update_ret_vol, _reset_ret_vol

            case StreamingStatOp.SUM:
                sma = SimpleMovingAverage(win)

                def _update_sum(x: float) -> float:
                    if not _isfinite(x):
                        return self._emit_nan()
                    sma.update_raw(x)
                    return self._emit(sma.value * win) if sma.initialized else self._emit_nan()

                return _update_sum, sma.reset

            case StreamingStatOp.STD:
                sv = _StreamingVariance(win, win - ddof)
                self._var = sv

                def _update_std(x: float) -> float:
                    if not _isfinite(x):
                        return self._emit_nan()
                    ready, sd, _ = sv.push(x)
                    return self._emit(sd) if ready else self._emit_nan()

                return _update_std, sv.reset

            case StreamingStatOp.ZSCORE:
                sv = _StreamingVariance(win, win - ddof)
                self._var = sv

                def _update_zscore(x: float) -> float:
                    if not _isfinite(x):
                        return self._emit_nan()
                    ready, sd, z_num = sv.push(x)
                    if ready:
                        return self._emit(_nan if sd == 0.0 else z_num / sd)
                    return self._emit_nan()

                return _update_zscore, sv.reset

            case StreamingStatOp.MIN | StreamingStatOp.MAX:
                is_max = op is StreamingStatOp.MAX
                dq_i: deque[int] = deque()
                self._dq_idx = dq_i
                dq_v: deque[float] = deque()
                step = 0

                def _update_extrema(x: float) -> float:
                    nonlocal step
                    if not _isfinite(x):
                        return self._emit_nan()
                    cutoff = step - win
                    while dq_i and dq_i[0] <= cutoff:
                        dq_i.popleft()
                        dq_v.popleft()
                    if is_max:
                        while dq_v and dq_v[-1] <= x:
                            dq_i.pop()
                            dq_v.pop()
                    else:
                        while dq_v and dq_v[-1] >= x:
                            dq_i.pop()
                            dq_v.pop()
                    dq_i.append(step)
                    dq_v.append(x)
                    step += 1
                    return self._emit(dq_v[0]) if step >= win else self._emit_nan()

                def _reset_extrema() -> None:
                    nonlocal step
                    dq_i.clear()
                    dq_v.clear()
                    step = 0

                return _update_extrema, _reset_extrema

            case StreamingStatOp.MEDIAN:
                ring = RingBuffer(win)
                self._ring = ring
                mid = win >> 1
                odd_win = bool(win & 1)
                if win <= _MEDIAN_BISECT_MAX_WINDOW:
                    s: list[float] = []

                    def _update_median_bisect(x: float) -> float:
                        if not _isfinite(x):
                            return self._emit_nan()
                        evicted = ring.push(x)
                        if evicted == evicted:
                            del s[_bisect_left(s, evicted)]
                        _insort(s, x)
                        if not ring.full:
                            return self._emit_nan()
                        return self._emit(s[mid] if odd_win else 0.5 * (s[mid - 1] + s[mid]))

                    def _reset_median_bisect() -> None:
                        ring.reset()
                        s.clear()

                    return _update_median_bisect, _reset_median_bisect

                scratch = np.empty(win, dtype=np.float64)
                self._scratch = scratch

                def _update_median_partition(x: float) -> float:
                    if not _isfinite(x):
                        return self._emit_nan()
                    ring.push(x)
                    if not ring.full:
                        return self._emit_nan()
                    arr = ring.to_array(scratch)
                    if odd_win:
                        arr.partition(mid)
                        return self._emit(float(arr[mid]))
                    arr.partition((mid - 1, mid))
                    return self._emit(0.5 * (float(arr[mid - 1]) + float(arr[mid])))

                return _update_median_partition, ring.reset

    @classmethod
    def for_ret(cls, n: int = 1, *, log: bool = False) -> StreamingRollingStats:
        """Create a streaming ``n``-bar simple or log return evaluator."""
        return cls(StreamingStatOp.RET, n, log=log)

    @classmethod
    def for_ret_vol(cls, n: int, *, log: bool = False) -> StreamingRollingStats:
        """Create a streaming ``n``-bar return volatility (``ddof=1``) evaluator."""
        return cls(StreamingStatOp.RET_VOL, n, log=log)

    @classmethod
    def for_stat(cls, op: RollingOp, window: int, *, ddof: int = 1) -> StreamingRollingStats:
        """Create a streaming ``std``, ``zscore``, ``min``, ``max``, or ``median`` evaluator."""
        return cls(op, window, ddof=ddof)

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingRollingStats:
        """Instantiate the matching ``StreamingRollingStats`` directly from an AST node."""
        match expr:
            case RetExpr(n=n, is_log=is_log):
                return cls(StreamingStatOp.RET, n, log=is_log)
            case RetVolExpr(n=n, is_log=is_log):
                return cls(StreamingStatOp.RET_VOL, n, log=is_log)
            case RollingStatExpr(op=op, window=win, ddof=ddof):
                return cls(op, win, ddof=ddof)
            case _:
                raise InvalidExprError(f"Unsupported AST node for StreamingRollingStats: {expr!r}.")

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def reset(self) -> None:
        """Reset all streaming buffers and running accumulators."""
        self._reset_op()
        self._value = _nan
        self._initialized = False


@dataclass(slots=True)
class StreamingRollingBeta:
    """NaN-gated O(1) bivariate Welford streaming evaluator for ``Cov_n(y, x) / Var_n(x)``."""

    window: int
    _ring_y: list[float] = field(init=False, repr=False, compare=False)
    _ring_x: list[float] = field(init=False, repr=False, compare=False)
    _head: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _scratch_y: np.ndarray = field(init=False, repr=False, compare=False)
    _scratch_x: np.ndarray = field(init=False, repr=False, compare=False)
    _resync_interval: int = field(init=False, repr=False, compare=False)
    _mean_y: float = field(init=False, repr=False, compare=False, default=0.0)
    _mean_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _m2_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _cov_xy: float = field(init=False, repr=False, compare=False, default=0.0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_x: float = field(init=False, repr=False, compare=False, default=math.nan)
    _peak_m2_x: float = field(init=False, repr=False, compare=False, default=0.0)
    _resync_counter: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)
    _flat_run_x: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        _require_param_int_ge(self.window, 2, "window", "StreamingRollingBeta")
        self._ring_y = [_nan] * self.window
        self._ring_x = [_nan] * self.window
        self._scratch_y = np.empty(self.window, dtype=np.float64)
        self._scratch_x = np.empty(self.window, dtype=np.float64)
        self._resync_interval = max(_MIN_RESYNC_INTERVAL, 4 * self.window)

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingRollingBeta:
        """Instantiate from a ``RollingBetaExpr`` AST node."""
        if not isinstance(expr, RollingBetaExpr):
            raise InvalidExprError(f"Expected RollingBetaExpr, got {expr!r}.")
        return cls(window=expr.window)

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def update(self, y: float, x: float) -> float:
        """Ingest synchronized ``(y, x)`` pair (NaN-gated) and return OLS beta."""
        if not (_isfinite(y) and _isfinite(x)):
            self._value = _nan
            return _nan

        win = self.window
        self._flat_run_x = self._flat_run_x + 1 if x == self._prev_x else 1
        self._prev_x = x

        ry = self._ring_y
        rx = self._ring_x
        head = self._head
        cnt = self._count
        if cnt < win:
            ry[head] = y
            rx[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            cnt += 1
            self._count = cnt
            dx = x - self._mean_x
            new_mean_x = self._mean_x + dx / cnt
            dy = y - self._mean_y
            new_mean_y = self._mean_y + dy / cnt
            m2_x = self._m2_x + dx * (x - new_mean_x)
            cov_xy = self._cov_xy + dx * (y - new_mean_y)
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy
            if m2_x > self._peak_m2_x:
                self._peak_m2_x = m2_x
            if cnt < win:
                self._value = _nan
                return _nan
        else:
            old_y = ry[head]
            old_x = rx[head]
            ry[head] = y
            rx[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            mx = self._mean_x
            my = self._mean_y
            u_n = x - mx
            u_o = old_x - mx
            v_n = y - my
            v_o = old_y - my
            du = u_n - u_o
            dv = v_n - v_o
            new_mean_x = mx + du / win
            new_mean_y = my + dv / win
            m2_x = self._m2_x + (u_n * u_n - u_o * u_o) - (du * du) / win
            cov_xy = self._cov_xy + (u_n * v_n - u_o * v_o) - (du * dv) / win
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy

        if self._flat_run_x >= win:
            self._mean_x = x
            self._m2_x = 0.0
            self._cov_xy = 0.0
            self._value = _nan
            self._peak_m2_x = 0.0
            self._resync_counter = 0
            self._initialized = True
            return _nan

        peak = self._peak_m2_x
        if m2_x > peak:
            peak = m2_x
            self._peak_m2_x = m2_x
        rc = self._resync_counter + 1
        self._resync_counter = rc
        mm_x = new_mean_x * new_mean_x
        scale_guard = _WELFORD_SCALE_GUARD * (mm_x if mm_x > 1.0 else 1.0) * win
        if (
            rc >= self._resync_interval
            or m2_x <= scale_guard
            or m2_x <= _WELFORD_PEAK_DROP_RATIO * peak
        ):
            arr_x = _copy_list_ring(rx, self._head, win, self._scratch_x)
            arr_y = _copy_list_ring(ry, self._head, win, self._scratch_y)
            new_mean_y = float(arr_y.mean())
            if bool(np.all(arr_x == arr_x[0])):
                new_mean_x = float(arr_x[0])
                m2_x = 0.0
                cov_xy = 0.0
            else:
                new_mean_x = float(arr_x.mean())
                dx_arr = arr_x - new_mean_x
                dy_arr = arr_y - new_mean_y
                m2_x = float(np.dot(dx_arr, dx_arr))
                cov_xy = float(np.dot(dx_arr, dy_arr))
            self._mean_y = new_mean_y
            self._mean_x = new_mean_x
            self._m2_x = m2_x
            self._cov_xy = cov_xy
            self._peak_m2_x = m2_x
            self._resync_counter = 0

        self._initialized = True
        out = _nan if m2_x <= 0.0 else cov_xy / m2_x
        self._value = out
        return out

    def reset(self) -> None:
        """Reset streaming buffers and bivariate accumulators."""
        self._ring_y = [_nan] * self.window
        self._ring_x = [_nan] * self.window
        self._head = self._count = self._resync_counter = self._flat_run_x = 0
        self._mean_y = self._mean_x = self._m2_x = self._cov_xy = self._peak_m2_x = 0.0
        self._value = self._prev_x = _nan
        self._initialized = False


@dataclass(slots=True)
class StreamingAdx:
    """NaN-gated O(1) Wilder Average Directional Index backed by Rust DM + Wilder MA."""

    period: int = 14
    _dm: DirectionalMovement = field(init=False, repr=False, compare=False)
    _dx_rma: WilderMovingAverage = field(init=False, repr=False, compare=False)
    _prev_c: float = field(init=False, repr=False, compare=False, default=math.nan)
    _tr_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _plus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _minus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _valid_bars: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __post_init__(self) -> None:
        _require_param_int_ge(self.period, 1, "period", "StreamingAdx")
        self._dm = DirectionalMovement(self.period)
        self._dx_rma = WilderMovingAverage(self.period)

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingAdx:
        """Instantiate from an ``AdxExpr`` AST node."""
        if not isinstance(expr, AdxExpr):
            raise InvalidExprError(f"Expected AdxExpr, got {expr!r}.")
        return cls(period=expr.period)

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    @property
    def plus_di(self) -> float:
        return self._plus_di

    @property
    def minus_di(self) -> float:
        return self._minus_di

    def update(self, high_px: float, low_px: float, close_px: float) -> float:
        """Ingest one OHLC bar (NaN-gated) and return Wilder ADX (``NaN`` during warmup)."""
        if not (_isfinite(high_px) and _isfinite(low_px) and _isfinite(close_px)):
            return _nan

        dm = self._dm
        dm.update_raw(high_px, low_px)

        vb = self._valid_bars
        if vb == 0:
            self._prev_c = close_px
            self._valid_bars = 1
            return _nan

        p = self.period
        prev_c = self._prev_c
        tr = max(high_px - low_px, abs(high_px - prev_c), abs(low_px - prev_c))
        self._prev_c = close_px
        self._valid_bars = vb + 1
        tr_s = self._tr_smooth - (self._tr_smooth / p) + tr if vb > p else self._tr_smooth + tr
        self._tr_smooth = tr_s

        if not dm.initialized:
            return _nan

        pdm_s = dm.pos
        mdm_s = dm.neg
        if tr_s <= 0.0:
            self._plus_di = 0.0
            self._minus_di = 0.0
        else:
            self._plus_di = _clamp_0_100(100.0 * (pdm_s / tr_s))
            self._minus_di = _clamp_0_100(100.0 * (mdm_s / tr_s))

        dm_sum = pdm_s + mdm_s
        dx = 0.0 if dm_sum <= 0.0 else _clamp_0_100(100.0 * abs(pdm_s - mdm_s) / dm_sum)
        dx_rma = self._dx_rma
        dx_rma.update_raw(dx)
        if not dx_rma.initialized:
            return _nan
        val = _clamp_0_100(dx_rma.value)
        self._value = val
        self._initialized = True
        return val

    def reset(self) -> None:
        """Reset all Wilder smoothing accumulators."""
        self._dm.reset()
        self._dx_rma.reset()
        self._prev_c = _nan
        self._tr_smooth = 0.0
        self._value = self._plus_di = self._minus_di = _nan
        self._valid_bars = 0
        self._initialized = False


@dataclass(slots=True)
class StreamingUdf:
    """NaN-gated mirrored-ring-buffer streaming evaluator for ``@indicator`` UDFs."""

    fn: Callable[..., float]
    num_inputs: int
    window: int
    warmup: int
    params: tuple[tuple[str, Any], ...] = ()
    min_periods: int | None = None
    _mbufs: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _ro_mbufs: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _full_views: tuple[tuple[np.ndarray, ...], ...] | None = field(
        init=False, repr=False, compare=False
    )
    _pos: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _kwargs: dict[str, Any] = field(init=False, repr=False, compare=False)
    _has_kwargs: bool = field(init=False, repr=False, compare=False)
    _valid_count: int = field(init=False, repr=False, compare=False, default=0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)

    def __init__(
        self,
        fn: Callable[..., float],
        num_inputs: int,
        window: int,
        warmup: int | None = None,
        params: Mapping[str, Any] | tuple[tuple[str, Any], ...] = (),
        *,
        min_periods: int | None = None,
    ) -> None:
        if not callable(fn):
            raise InvalidExprError(f"StreamingUdf fn must be callable, got {fn!r}.")
        checked_inputs = _require_param_int_ge(num_inputs, 1, "num_inputs", "StreamingUdf")
        checked_win = _require_param_int_ge(window, 1, "window", "StreamingUdf")
        checked_warm, checked_mp = _resolve_udf_warmup(
            checked_win, warmup, min_periods, "StreamingUdf"
        )
        params_tup = tuple(params.items()) if isinstance(params, Mapping) else tuple(params)
        mbufs = tuple(
            np.full(2 * checked_win, np.nan, dtype=np.float64) for _ in range(checked_inputs)
        )
        ro_mbufs = tuple(mb.view() for mb in mbufs)
        for rv in ro_mbufs:
            rv.flags.writeable = False

        full_views: tuple[tuple[np.ndarray, ...], ...] | None = (
            tuple(tuple(rv[p : p + checked_win] for rv in ro_mbufs) for p in range(checked_win))
            if checked_win <= _UDF_PREALLOC_VIEWS_MAX_W
            else None
        )

        self.fn = fn
        self.num_inputs = checked_inputs
        self.window = checked_win
        self.warmup = checked_warm
        self.params = params_tup
        self.min_periods = checked_mp
        self._mbufs = mbufs
        self._ro_mbufs = ro_mbufs
        self._full_views = full_views
        self._pos = 0
        self._count = 0
        self._kwargs = dict(params_tup)
        self._has_kwargs = bool(self._kwargs)
        self._valid_count = 0
        self._value = math.nan

    @classmethod
    def from_expr(cls, expr: Expr[Any]) -> StreamingUdf:
        """Instantiate directly from a ``UdfExpr`` AST node."""
        if not isinstance(expr, UdfExpr):
            raise InvalidExprError(f"Expected UdfExpr, got {expr!r}.")
        return cls(
            fn=expr.fn,
            num_inputs=len(expr.inputs),
            window=expr.window,
            warmup=expr.warmup,
            params=expr.params,
            min_periods=expr.min_periods,
        )

    @property
    def valid_count(self) -> int:
        return self._valid_count

    @property
    def initialized(self) -> bool:
        return self._valid_count >= self.warmup

    @property
    def value(self) -> float:
        return self._value

    def _advance_cursors(self) -> tuple[int, int, int]:
        win = self.window
        nxt = self._pos + 1
        pos = 0 if nxt == win else nxt
        self._pos = pos
        cnt = self._count
        if cnt < win:
            cnt += 1
            self._count = cnt
        vc = self._valid_count + 1
        self._valid_count = vc
        return pos, cnt, vc

    def update(self, *values: float) -> float:
        """Ingest one synchronized tuple of input values (NaN-gated) and evaluate ``fn``."""
        n_in = self.num_inputs
        if len(values) != n_in:
            raise InvalidExprError(f"StreamingUdf expected {n_in} input values, got {len(values)}.")

        win = self.window
        if n_in == 1:
            v0 = values[0]
            if not _isfinite(v0):
                self._value = _nan
                return _nan
            pos = self._pos
            mb0 = self._mbufs[0]
            mb0[pos] = v0
            mb0[pos + win] = v0
            pos, cnt, vc = self._advance_cursors()
            if vc < self.warmup:
                self._value = _nan
                return _nan
            if cnt < win:
                view0 = self._ro_mbufs[0][:cnt]
            elif self._full_views is not None:
                view0 = self._full_views[pos][0]
            else:
                view0 = self._ro_mbufs[0][pos : pos + win]
            raw = float(self.fn(view0, **self._kwargs) if self._has_kwargs else self.fn(view0))
            self._value = raw if _isfinite(raw) else _nan
            return self._value

        for v in values:
            if not _isfinite(v):
                self._value = _nan
                return _nan

        pos = self._pos
        for mb, val in zip(self._mbufs, values, strict=True):
            mb[pos] = val
            mb[pos + win] = val
        pos, cnt, vc = self._advance_cursors()
        if vc < self.warmup:
            self._value = _nan
            return _nan

        if cnt < win:
            views = tuple(rv[:cnt] for rv in self._ro_mbufs)
        elif self._full_views is not None:
            views = self._full_views[pos]
        else:
            views = tuple(rv[pos : pos + win] for rv in self._ro_mbufs)

        raw = float(self.fn(*views, **self._kwargs) if self._has_kwargs else self.fn(*views))
        self._value = raw if _isfinite(raw) else _nan
        return self._value

    def save_state(self) -> dict[str, Any]:
        """Serialize ring buffers, valid counter, and last output into JSON-safe state."""
        cnt = self._count
        pos = self._pos
        win = self.window
        if cnt == 0:
            buf_lists: list[list[float]] = [[] for _ in self._ro_mbufs]
        elif cnt < win:
            buf_lists = [rv[:cnt].tolist() for rv in self._ro_mbufs]
        else:
            buf_lists = [rv[pos : pos + win].tolist() for rv in self._ro_mbufs]
        return {
            "valid_count": self._valid_count,
            "last_value": self._value if _isfinite(self._value) else None,
            "buffers": buf_lists,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore ring buffers, valid counter, and last output from serialized state."""
        self.reset()
        raw_bufs = state.get("buffers")
        win = self.window
        if isinstance(raw_bufs, list) and len(raw_bufs) == len(self._mbufs):
            loaded_cnt = loaded_pos = 0
            for idx, (mb, items) in enumerate(zip(self._mbufs, raw_bufs, strict=True)):
                if not isinstance(items, list):
                    continue
                valid_vals = [
                    float(item)
                    for item in items
                    if isinstance(item, int | float)
                    and not isinstance(item, bool)
                    and _isfinite(float(item))
                ]
                if valid_vals:
                    tail = valid_vals[-win:]
                    cnt = len(tail)
                    mb[:cnt] = tail
                    mb[win : win + cnt] = tail
                    pos = 0 if cnt == win else cnt
                else:
                    cnt = pos = 0
                if idx == 0:
                    loaded_cnt, loaded_pos = cnt, pos
            self._count = loaded_cnt
            self._pos = loaded_pos
        raw_cnt = state.get("valid_count")
        if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 0:
            self._valid_count = raw_cnt
        else:
            self._valid_count = self._count
        raw_last = state.get("last_value")
        if isinstance(raw_last, int | float) and not isinstance(raw_last, bool):
            fval = float(raw_last)
            self._value = fval if _isfinite(fval) else _nan

    def reset(self) -> None:
        """Reset all input ring buffers and warmup counter."""
        for mb in self._mbufs:
            mb.fill(np.nan)
        self._pos = 0
        self._count = 0
        self._valid_count = 0
        self._value = math.nan


@dataclass(slots=True)
class StreamingEwma:
    """NaN-gated O(1) exact exponentially weighted moving average evaluator."""

    alpha: float
    min_periods: int = 1
    _one_minus_alpha: float = field(init=False, repr=False, compare=False)
    _ewm: float = field(init=False, repr=False, compare=False, default=math.nan)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __post_init__(self) -> None:
        a = _require_param_pos_float(self.alpha, "alpha", "StreamingEwma")
        if a > 1.0:
            raise InvalidExprError(f"StreamingEwma.alpha must be in (0.0, 1.0], got {a}.")
        self.alpha = a
        self._one_minus_alpha = 1.0 - a
        _require_param_int_ge(self.min_periods, 1, "min_periods", "StreamingEwma")

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def value(self) -> float:
        return self._value

    def update(self, x: float) -> float:
        """Ingest one finite value (NaN-gated) and return exact EWMA."""
        if not _isfinite(x):
            self._value = _nan
            return _nan
        cnt = self._count + 1
        self._count = cnt
        ewm = x if cnt == 1 else (self.alpha * x + self._one_minus_alpha * self._ewm)
        self._ewm = ewm
        if cnt < self.min_periods:
            self._value = _nan
            return _nan
        self._initialized = True
        self._value = ewm
        return ewm

    def reset(self) -> None:
        """Reset EWMA accumulator."""
        self._ewm = self._value = math.nan
        self._count = 0
        self._initialized = False


__all__ = [
    "RingBuffer",
    "StreamingAdx",
    "StreamingEwma",
    "StreamingRollingBeta",
    "StreamingRollingStats",
    "StreamingStatOp",
    "StreamingUdf",
]
