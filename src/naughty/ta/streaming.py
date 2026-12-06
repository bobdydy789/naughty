"""Standalone NaN-gated O(1) and ring-buffer streaming TA evaluators."""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

import numpy as np

from naughty.expr import Expr, InvalidExprError
from naughty.expr.validation import require_ddof
from naughty.ta.nodes import (
    AdxExpr,
    BBandsMaLiteral,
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
    if val < 0.0:
        return 0.0
    if val > 100.0:
        return 100.0
    return val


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


_OPS_USING_RING: Final[frozenset[StreamingStatOp]] = frozenset(
    {
        StreamingStatOp.RET,
        StreamingStatOp.SUM,
        StreamingStatOp.RET_VOL,
        StreamingStatOp.STD,
        StreamingStatOp.ZSCORE,
        StreamingStatOp.MEDIAN,
    }
)
_OPS_USING_SCRATCH: Final[frozenset[StreamingStatOp]] = frozenset(
    {
        StreamingStatOp.SUM,
        StreamingStatOp.RET_VOL,
        StreamingStatOp.STD,
        StreamingStatOp.ZSCORE,
    }
)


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
class StreamingRollingStats:
    """NaN-gated streaming evaluator for ret, ret_vol, std, zscore, min, max, median, sum."""

    op: StreamingStatOp
    window: int
    log: bool = False
    ddof: int = 1
    update: Callable[[float], float] = field(init=False, repr=False, compare=False)
    _ring: list[float] | None = field(init=False, repr=False, compare=False)
    _head: int = field(init=False, repr=False, compare=False, default=0)
    _count: int = field(init=False, repr=False, compare=False, default=0)
    _scratch: np.ndarray | None = field(init=False, repr=False, compare=False)
    _dq_idx: deque[int] | None = field(init=False, repr=False, compare=False)
    _dq_val: deque[float] | None = field(init=False, repr=False, compare=False)
    _sorted: list[float] | None = field(init=False, repr=False, compare=False)
    _resync_interval: int = field(init=False, repr=False, compare=False)
    _denom: int = field(init=False, repr=False, compare=False)
    _mid: int = field(init=False, repr=False, compare=False)
    _odd_win: bool = field(init=False, repr=False, compare=False)
    _mean: float = field(init=False, repr=False, compare=False, default=0.0)
    _m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _prev_price: float = field(init=False, repr=False, compare=False, default=math.nan)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_wx: float = field(init=False, repr=False, compare=False, default=math.nan)
    _peak_m2: float = field(init=False, repr=False, compare=False, default=0.0)
    _step_count: int = field(init=False, repr=False, compare=False, default=0)
    _resync_counter: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)
    _flat_run: int = field(init=False, repr=False, compare=False, default=0)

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

        uses_ring = norm_op in _OPS_USING_RING
        uses_scratch = norm_op in _OPS_USING_SCRATCH or (
            norm_op is StreamingStatOp.MEDIAN and checked_win > _MEDIAN_BISECT_MAX_WINDOW
        )
        uses_deque = norm_op in (StreamingStatOp.MIN, StreamingStatOp.MAX)
        uses_sorted = norm_op is StreamingStatOp.MEDIAN and checked_win <= _MEDIAN_BISECT_MAX_WINDOW

        self._ring = [_nan] * checked_win if uses_ring else None
        self._scratch = np.empty(checked_win, dtype=np.float64) if uses_scratch else None
        self._dq_idx = deque() if uses_deque else None
        self._dq_val = deque() if uses_deque else None
        self._sorted = [] if uses_sorted else None

        self._head = 0
        self._count = 0
        self._resync_interval = max(_MIN_RESYNC_INTERVAL, 4 * checked_win)
        self._denom = checked_win - checked_ddof
        self._mid = checked_win >> 1
        self._odd_win = bool(checked_win & 1)
        self.update = self._bind_update_fn(norm_op)
        self.reset()

    def _bind_update_fn(self, op: StreamingStatOp) -> Callable[[float], float]:
        match op:
            case StreamingStatOp.RET:
                return self._make_ret_updater(is_log=self.log)
            case StreamingStatOp.SUM:
                return self._update_sum
            case StreamingStatOp.RET_VOL:
                return self._make_ret_vol_updater(is_log=self.log)
            case StreamingStatOp.STD:
                return self._update_std
            case StreamingStatOp.ZSCORE:
                return self._update_zscore
            case StreamingStatOp.MIN:
                return self._make_extrema_updater(is_max=False)
            case StreamingStatOp.MAX:
                return self._make_extrema_updater(is_max=True)
            case StreamingStatOp.MEDIAN:
                if self.window <= _MEDIAN_BISECT_MAX_WINDOW:
                    return self._update_median_bisect
                return self._update_median_partition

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

    def _welford_step(self, x: float) -> float:
        """Push finite ``x`` into Welford ring; return ``sample_std`` if ready else ``NaN``."""
        win = self.window
        self._flat_run = self._flat_run + 1 if x == self._prev_wx else 1
        self._prev_wx = x

        buf = self._ring
        scratch = self._scratch
        if buf is None or scratch is None:
            raise InvalidExprError("Welford step requires an initialized ring and scratch buffer.")
        head = self._head
        cnt = self._count
        if cnt < win:
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            cnt += 1
            self._count = cnt
            delta = x - self._mean
            new_mean = self._mean + delta / cnt
            m2 = self._m2 + delta * (x - new_mean)
            self._mean = new_mean
            self._m2 = m2
            if m2 > self._peak_m2:
                self._peak_m2 = m2
            if cnt < win:
                return _nan
        else:
            old_x = buf[head]
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            old_mean = self._mean
            dx = x - old_x
            new_mean = old_mean + dx / win
            m2 = self._m2 + dx * ((x - new_mean) + (old_x - old_mean))
            self._mean = new_mean
            self._m2 = m2

        if self._flat_run >= win:
            self._mean = x
            self._m2 = 0.0
            self._peak_m2 = 0.0
            self._resync_counter = 0
            return 0.0

        peak = self._peak_m2
        if m2 > peak:
            peak = m2
            self._peak_m2 = m2
        rc = self._resync_counter + 1
        self._resync_counter = rc
        mm = new_mean * new_mean
        scale_guard = _WELFORD_SCALE_GUARD * (mm if mm > 1.0 else 1.0) * win
        if (
            rc >= self._resync_interval
            or m2 <= scale_guard
            or m2 <= _WELFORD_PEAK_DROP_RATIO * peak
        ):
            arr = _copy_list_ring(buf, self._head, win, scratch)
            if bool(np.all(arr == arr[0])):
                new_mean = float(arr[0])
                m2 = 0.0
            else:
                new_mean = float(arr.mean())
                diff = arr - new_mean
                m2 = float(np.dot(diff, diff))
            self._mean = new_mean
            self._m2 = m2
            self._peak_m2 = m2
            self._resync_counter = 0

        denom = self._denom
        return _sqrt(m2 / denom) if (denom > 0 and m2 > 0.0) else 0.0

    def step_mean_std(self, x: float) -> tuple[float, float]:
        """Ingest finite ``x`` into Welford stats and return ``(mean, std)`` or ``(NaN, NaN)``."""
        sd = self._welford_step(x)
        if sd == sd:
            self._initialized = True
            self._value = sd
            return self._mean, sd
        self._value = _nan
        return _nan, _nan

    def _make_ret_updater(self, *, is_log: bool) -> Callable[[float], float]:
        win = self.window

        def _update_ret(x: float) -> float:
            if not _isfinite(x):
                self._value = _nan
                return _nan
            buf = self._ring
            if buf is None:
                return _nan
            head = self._head
            if self._count == win:
                prev = buf[head]
                buf[head] = x
                nxt = head + 1
                self._head = 0 if nxt == win else nxt
                if is_log:
                    if x <= 0.0 or prev <= 0.0:
                        self._value = _nan
                        return _nan
                    out = _log(x / prev)
                else:
                    if prev == 0.0:
                        self._value = _nan
                        return _nan
                    out = x / prev - 1.0
                if _isfinite(out):
                    self._initialized = True
                    self._value = out
                    return out
                self._value = _nan
                return _nan
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            self._count += 1
            self._value = _nan
            return _nan

        return _update_ret

    def _make_ret_vol_updater(self, *, is_log: bool) -> Callable[[float], float]:
        def _update_ret_vol(x: float) -> float:
            if not _isfinite(x):
                self._value = _nan
                return _nan
            prev_px = self._prev_price
            self._prev_price = x
            if prev_px == prev_px:
                if is_log:
                    r = _log(x / prev_px) if (x > 0.0 and prev_px > 0.0) else _nan
                else:
                    r = (x / prev_px - 1.0) if prev_px != 0.0 else _nan
                if _isfinite(r):
                    s_std = self._welford_step(r)
                    if s_std == s_std:
                        self._initialized = True
                        self._value = s_std
                        return s_std
            self._value = _nan
            return _nan

        return _update_ret_vol

    def _update_sum(self, x: float) -> float:
        if not _isfinite(x):
            self._value = _nan
            return _nan
        buf = self._ring
        scratch = self._scratch
        if buf is None or scratch is None:
            return _nan
        head = self._head
        win = self.window
        if self._count == win:
            evicted = buf[head]
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            run_sum = self._mean + x - evicted
            self._mean = run_sum
            rc = self._resync_counter + 1
            if rc >= self._resync_interval:
                run_sum = float(_copy_list_ring(buf, self._head, win, scratch).sum())
                self._mean = run_sum
                rc = 0
            self._resync_counter = rc
            self._initialized = True
            self._value = run_sum
            return run_sum
        buf[head] = x
        nxt = head + 1
        self._head = 0 if nxt == win else nxt
        cnt = self._count + 1
        self._count = cnt
        run_sum = self._mean + x
        self._mean = run_sum
        if cnt == win:
            self._resync_counter += 1
            self._initialized = True
            self._value = run_sum
            return run_sum
        self._value = _nan
        return _nan

    def _update_std(self, x: float) -> float:
        if not _isfinite(x):
            self._value = _nan
            return _nan
        s_std = self._welford_step(x)
        if s_std == s_std:
            self._initialized = True
            self._value = s_std
            return s_std
        self._value = _nan
        return _nan

    def _update_zscore(self, x: float) -> float:
        if not _isfinite(x):
            self._value = _nan
            return _nan
        s_std = self._welford_step(x)
        if s_std == s_std:
            self._initialized = True
            out = _nan if s_std == 0.0 else (x - self._mean) / s_std
            self._value = out
            return out
        self._value = _nan
        return _nan

    def _make_extrema_updater(self, *, is_max: bool) -> Callable[[float], float]:
        win = self.window

        def _update_extrema(x: float) -> float:
            if not _isfinite(x):
                self._value = _nan
                return _nan
            dq_i = self._dq_idx
            dq_v = self._dq_val
            if dq_i is None or dq_v is None:
                return _nan
            step = self._step_count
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
            self._step_count = step
            if step >= win:
                out = dq_v[0]
                self._initialized = True
                self._value = out
                return out
            self._value = _nan
            return _nan

        return _update_extrema

    def _update_median_bisect(self, x: float) -> float:
        if not _isfinite(x):
            self._value = _nan
            return _nan
        buf = self._ring
        s = self._sorted
        if buf is None or s is None:
            return _nan
        head = self._head
        win = self.window
        if self._count == win:
            evicted = buf[head]
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            del s[_bisect_left(s, evicted)]
            _insort(s, x)
        else:
            buf[head] = x
            nxt = head + 1
            self._head = 0 if nxt == win else nxt
            cnt = self._count + 1
            self._count = cnt
            _insort(s, x)
            if cnt < win:
                self._value = _nan
                return _nan
        mid = self._mid
        out = s[mid] if self._odd_win else 0.5 * (s[mid - 1] + s[mid])
        self._initialized = True
        self._value = out
        return out

    def _update_median_partition(self, x: float) -> float:
        if not _isfinite(x):
            self._value = _nan
            return _nan
        buf = self._ring
        scratch = self._scratch
        if buf is None or scratch is None:
            return _nan
        head = self._head
        win = self.window
        buf[head] = x
        nxt = head + 1
        self._head = 0 if nxt == win else nxt
        if self._count < win:
            self._count += 1
            if self._count < win:
                self._value = _nan
                return _nan
        arr = _copy_list_ring(buf, self._head, win, scratch)
        mid = self._mid
        if self._odd_win:
            arr.partition(mid)
            out = float(arr[mid])
        else:
            arr.partition((mid - 1, mid))
            out = 0.5 * (float(arr[mid - 1]) + float(arr[mid]))
        self._initialized = True
        self._value = out
        return out

    def reset(self) -> None:
        """Reset all streaming buffers and running accumulators."""
        if self._ring is not None:
            self._ring = [_nan] * self.window
        self._head = 0
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._prev_price = _nan
        self._value = _nan
        self._prev_wx = _nan
        self._peak_m2 = 0.0
        self._step_count = 0
        self._resync_counter = 0
        self._initialized = False
        self._flat_run = 0
        if self._dq_idx is not None:
            self._dq_idx.clear()
        if self._dq_val is not None:
            self._dq_val.clear()
        if self._sorted is not None:
            self._sorted.clear()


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
        self._head = 0
        self._count = 0
        self._mean_y = 0.0
        self._mean_x = 0.0
        self._m2_x = 0.0
        self._cov_xy = 0.0
        self._value = _nan
        self._prev_x = _nan
        self._peak_m2_x = 0.0
        self._resync_counter = 0
        self._initialized = False
        self._flat_run_x = 0


@dataclass(slots=True)
class StreamingAdx:
    """NaN-gated O(1) Wilder Average Directional Index evaluator (0..100 scale)."""

    period: int = 14
    _period_m1: int = field(init=False, repr=False, compare=False)
    _prev_h: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_l: float = field(init=False, repr=False, compare=False, default=math.nan)
    _prev_c: float = field(init=False, repr=False, compare=False, default=math.nan)
    _tr_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _pdm_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _mdm_smooth: float = field(init=False, repr=False, compare=False, default=0.0)
    _dx_sum: float = field(init=False, repr=False, compare=False, default=0.0)
    _value: float = field(init=False, repr=False, compare=False, default=math.nan)
    _plus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _minus_di: float = field(init=False, repr=False, compare=False, default=math.nan)
    _valid_bars: int = field(init=False, repr=False, compare=False, default=0)
    _initialized: bool = field(init=False, repr=False, compare=False, default=False)

    def __post_init__(self) -> None:
        _require_param_int_ge(self.period, 1, "period", "StreamingAdx")
        self._period_m1 = self.period - 1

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

        vb = self._valid_bars
        if vb == 0:
            self._prev_h = high_px
            self._prev_l = low_px
            self._prev_c = close_px
            self._valid_bars = 1
            return _nan

        p = self.period
        up_move = high_px - self._prev_h
        down_move = self._prev_l - low_px
        plus_dm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        prev_c = self._prev_c
        tr = max(high_px - low_px, abs(high_px - prev_c), abs(low_px - prev_c))
        self._prev_h = high_px
        self._prev_l = low_px
        self._prev_c = close_px

        self._valid_bars = vb + 1
        if vb > p:
            tr_s = self._tr_smooth - (self._tr_smooth / p) + tr
            pdm_s = self._pdm_smooth - (self._pdm_smooth / p) + plus_dm
            mdm_s = self._mdm_smooth - (self._mdm_smooth / p) + minus_dm
            self._tr_smooth = tr_s
            self._pdm_smooth = pdm_s
            self._mdm_smooth = mdm_s
        else:
            tr_s = self._tr_smooth + tr
            pdm_s = self._pdm_smooth + plus_dm
            mdm_s = self._mdm_smooth + minus_dm
            self._tr_smooth = tr_s
            self._pdm_smooth = pdm_s
            self._mdm_smooth = mdm_s
            if vb < p:
                return _nan

        if tr_s <= 0.0:
            self._plus_di = 0.0
            self._minus_di = 0.0
        else:
            self._plus_di = _clamp_0_100(100.0 * (pdm_s / tr_s))
            self._minus_di = _clamp_0_100(100.0 * (mdm_s / tr_s))

        dm_sum = pdm_s + mdm_s
        dx = 0.0 if dm_sum <= 0.0 else _clamp_0_100(100.0 * abs(pdm_s - mdm_s) / dm_sum)

        dx_count = vb - p + 1
        if dx_count > p:
            val = _clamp_0_100(((self._value * self._period_m1) + dx) / p)
            self._value = val
            return val
        if dx_count < p:
            self._dx_sum += dx
            return _nan
        val = _clamp_0_100((self._dx_sum + dx) / p)
        self._value = val
        self._initialized = True
        return val

    def reset(self) -> None:
        """Reset all Wilder smoothing accumulators."""
        self._prev_h = self._prev_l = self._prev_c = _nan
        self._tr_smooth = self._pdm_smooth = self._mdm_smooth = self._dx_sum = 0.0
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
    _full_views_1: tuple[np.ndarray, ...] | None = field(init=False, repr=False, compare=False)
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
        ro_list: list[np.ndarray] = []
        for mb in mbufs:
            rv = mb.view()
            rv.flags.writeable = False
            ro_list.append(rv)
        ro_mbufs = tuple(ro_list)

        if checked_win <= _UDF_PREALLOC_VIEWS_MAX_W:
            if checked_inputs == 1:
                ro0 = ro_mbufs[0]
                full_views_1: tuple[np.ndarray, ...] | None = tuple(
                    ro0[p : p + checked_win] for p in range(checked_win)
                )
                full_views: tuple[tuple[np.ndarray, ...], ...] | None = None
            else:
                full_views_1 = None
                full_views = tuple(
                    tuple(rv[p : p + checked_win] for rv in ro_mbufs) for p in range(checked_win)
                )
        else:
            full_views_1 = None
            full_views = None

        self.fn = fn
        self.num_inputs = checked_inputs
        self.window = checked_win
        self.warmup = checked_warm
        self.params = params_tup
        self.min_periods = checked_mp
        self._mbufs = mbufs
        self._ro_mbufs = ro_mbufs
        self._full_views = full_views
        self._full_views_1 = full_views_1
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
            elif self._full_views_1 is not None:
                view0 = self._full_views_1[pos]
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
        for idx in range(n_in):
            mb = self._mbufs[idx]
            val = values[idx]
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
            loaded_cnt = 0
            loaded_pos = 0
            for idx, (mb, items) in enumerate(zip(self._mbufs, raw_bufs, strict=True)):
                if isinstance(items, list):
                    pos = 0
                    cnt = 0
                    for item in items:
                        if isinstance(item, int | float) and not isinstance(item, bool):
                            fval = float(item)
                            if _isfinite(fval):
                                mb[pos] = fval
                                mb[pos + win] = fval
                                nxt = pos + 1
                                pos = 0 if nxt == win else nxt
                                if cnt < win:
                                    cnt += 1
                    if idx == 0:
                        loaded_cnt = cnt
                        loaded_pos = pos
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


@dataclass(slots=True)
class StreamingBBands:
    """NaN-gated O(1) Bollinger Bands evaluator used when ``ddof=1`` (sample std)."""

    period: int = 20
    k: float = 2.0
    ddof: int = 1
    ma: BBandsMaLiteral = "sma"
    _stats: StreamingRollingStats = field(init=False, repr=False, compare=False)
    _ema: StreamingEwma | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_param_int_ge(self.period, 1, "period", "StreamingBBands")
        self.k = _require_param_pos_float(self.k, "k", "StreamingBBands")
        require_ddof(self.ddof, "StreamingBBands")
        if self.ma not in ("sma", "ema"):
            raise InvalidExprError(f"StreamingBBands.ma must be 'sma' or 'ema', got {self.ma!r}.")
        min_w = 2 if self.ddof == 1 else 1
        self._stats = (
            StreamingRollingStats(RollingOp.STD, 1, ddof=0)
            if self.period < min_w
            else StreamingRollingStats(RollingOp.STD, self.period, ddof=self.ddof)
        )
        self._ema = (
            StreamingEwma(alpha=2.0 / (self.period + 1.0), min_periods=self.period)
            if self.ma == "ema"
            else None
        )

    @property
    def initialized(self) -> bool:
        return self._stats.initialized

    def update(self, x: float) -> tuple[float, float, float, float]:
        """Ingest one finite value (NaN-gated) and return ``(upper, mid, lower, width)``."""
        if not _isfinite(x):
            return _nan, _nan, _nan, _nan
        ema = self._ema
        ema_val = ema.update(x) if ema is not None else _nan
        mean, sd = self._stats.step_mean_std(x)
        if sd != sd:
            return _nan, _nan, _nan, _nan
        mid = ema_val if ema is not None else mean
        if self.period == 1:
            sd = 0.0
        ksd = self.k * sd
        upper = mid + ksd
        lower = mid - ksd
        width = (
            (upper - lower) / mid
            if (mid != 0.0 and _isfinite(upper) and _isfinite(lower))
            else _nan
        )
        return upper, mid, lower, width

    def reset(self) -> None:
        """Reset underlying Welford ring buffer (and EMA if configured)."""
        self._stats.reset()
        if self._ema is not None:
            self._ema.reset()


__all__ = [
    "RingBuffer",
    "StreamingAdx",
    "StreamingBBands",
    "StreamingEwma",
    "StreamingRollingBeta",
    "StreamingRollingStats",
    "StreamingStatOp",
    "StreamingUdf",
]
