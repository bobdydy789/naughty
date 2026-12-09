"""Hypothesis differential & causality tests for naughty.ta and naughty.expr."""

import math
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import naughty as nt
from naughty.expr import (
    InvalidExprError,
    all_of,
    any_of,
    close,
    cooldown,
    high,
    hold,
    low,
    not_,
    open_,
    session_range,
    stream,
    value_when,
    volume,
    when,
)
from naughty.ta import (
    RingBuffer,
    StreamingAdx,
    StreamingEwma,
    StreamingRollingBeta,
    StreamingRollingStats,
    StreamingStatOp,
    StreamingUdf,
    adx,
    atr,
    bbands,
    compute_bbands_width,
    dema,
    donchian,
    ema,
    ewma,
    highest,
    hma,
    indicator,
    kama,
    keltner,
    lowest,
    macd,
    masked_max,
    masked_mean,
    masked_min,
    masked_std,
    masked_sum,
    median,
    ret,
    ret_vol,
    rma,
    rolling_beta,
    rolling_max,
    rolling_min,
    rsi,
    sma,
    sma_atr,
    std,
    stoch,
    sum_,
    vwma,
    wma,
    zscore,
)

_T0 = datetime(2025, 1, 6, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Reference implementations (simple, vectorized/naive NumPy & Pandas)
# ---------------------------------------------------------------------------


def _assert_array_close_nan(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)


def _assert_conditioned_close_nan(
    actual: np.ndarray,
    expected: np.ndarray,
    xs: list[float],
    window: int,
    *,
    base_tol: float = 1e-9,
    ys: list[float] | None = None,
) -> None:
    """Compare streaming Welford/variance output against reference with condition-aware tolerance.

    Well-conditioned windows are checked at ``base_tol`` (1e-9); when a large historical spike
    drops to a tiny window variance just above ``_WELFORD_PEAK_DROP_RATIO = 1e-10`` (losing up to
    ~10 digits of float64 mantissa before resync triggers), tolerance scales with the window's
    exact IEEE-754 conditioning ``peak_m2 / win_m2``.
    """
    assert actual.shape == expected.shape
    fin_x: list[float] = []
    fin_y: list[float] = []
    peak_m2 = 0.0
    peak_y_span = 0.0

    for i in range(actual.shape[0]):
        a_v, e_v = float(actual[i]), float(expected[i])
        x_v = xs[i]
        y_v = 0.0 if ys is None else ys[i]
        is_pair_fin = math.isfinite(x_v) and (ys is None or math.isfinite(y_v))
        win_tol = base_tol

        if is_pair_fin:
            fin_x.append(x_v)
            if ys is not None:
                fin_y.append(y_v)
            if len(fin_x) >= window:
                wx = np.asarray(fin_x[-window:], dtype=np.float64)
                dx = wx - float(np.mean(wx))
                m2 = float(np.dot(dx, dx))
                if m2 > peak_m2:
                    peak_m2 = m2
                if ys is not None:
                    wy = np.asarray(fin_y[-window:], dtype=np.float64)
                    y_span = float(np.max(np.abs(wy - float(np.mean(wy)))))
                    if y_span > peak_y_span:
                        peak_y_span = y_span
                if m2 > 0.0:
                    mean_sq = float(np.mean(wx)) ** 2 * window
                    cond = max(1.0, peak_m2 / m2, mean_sq / m2)
                    if ys is not None:
                        y_amp = max(1.0, peak_y_span / max(math.sqrt(m2), 1e-15))
                        cond = max(cond, cond * min(y_amp, 1e4))
                    # Cap tolerance at 1e-2 so Welford resync regressions cannot go vacuous.
                    win_tol = min(1e-2, max(base_tol, 1e-12 * cond))

        if math.isnan(e_v):
            assert math.isnan(a_v), f"index {i}: expected NaN, got {a_v!r}"
        else:
            assert math.isfinite(a_v), f"index {i}: expected {e_v!r}, got {a_v!r}"
            assert math.isclose(a_v, e_v, rel_tol=win_tol, abs_tol=win_tol), (
                f"index {i}: actual={a_v!r}, expected={e_v!r}, tol={win_tol:.2e}"
            )


def _assert_exact_with_nan(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape
    if actual.dtype == np.bool_ or expected.dtype == np.bool_:
        np.testing.assert_array_equal(actual, expected)
        return
    act_nan = np.isnan(actual)
    exp_nan = np.isnan(expected)
    np.testing.assert_array_equal(act_nan, exp_nan)
    np.testing.assert_array_equal(actual[~act_nan], expected[~exp_nan])


def _ref_sma_seeded_ewm(arr: np.ndarray, period: int, alpha: float) -> np.ndarray:
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out
    out[period - 1] = float(np.mean(arr[:period]))
    for i in range(period, n):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * float(out[i - 1])
    return out


def _ref_wma(arr: np.ndarray, period: int) -> np.ndarray:
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    weights = np.arange(1, period + 1, dtype=np.float64)
    w_sum = float(np.sum(weights))
    for i in range(period - 1, n):
        out[i] = float(np.dot(arr[i - period + 1 : i + 1], weights) / w_sum)
    return out


def _ref_dema(arr: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1.0)
    e1 = _ref_sma_seeded_ewm(arr, period, alpha)
    e2 = np.full(arr.shape[0], np.nan, dtype=np.float64)
    if arr.shape[0] >= period:
        e2[period - 1 :] = _ref_sma_seeded_ewm(e1[period - 1 :], period, alpha)
    return 2.0 * e1 - e2


def _ref_hma(arr: np.ndarray, period: int) -> np.ndarray:
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out
    diff_w = 2.0 * _ref_wma(arr, period // 2) - _ref_wma(arr, period)
    sqrt_p = max(1, int(math.sqrt(period)))
    out[period - 1 :] = _ref_wma(diff_w[period - 1 :], sqrt_p)
    return out


def _ref_true_range(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    prev_c = np.concatenate(([closes[0]], closes[:-1]))
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
    if tr.size > 0:
        tr[0] = highs[0] - lows[0]
    return tr


def _ref_rsi(closes: np.ndarray, period: int) -> np.ndarray:
    n = closes.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    diffs = np.diff(closes)
    gains = np.where(diffs > 0.0, diffs, 0.0)
    losses = np.where(diffs < 0.0, -diffs, 0.0)
    avg_g = _ref_sma_seeded_ewm(gains, period, 1.0 / period)
    avg_l = _ref_sma_seeded_ewm(losses, period, 1.0 / period)
    for i in range(period - 1, n - 1):
        g = float(avg_g[i])
        loss = float(avg_l[i])
        if g + loss == 0.0:
            out[i + 1] = 50.0
        elif loss == 0.0:
            out[i + 1] = 100.0
        else:
            out[i + 1] = 100.0 * g / (g + loss)
    return out


def _ref_wilder_adx(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int,
) -> np.ndarray:
    """Naive NaN-gated Wilder ADX reference matching StreamingAdx."""
    n = closes.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    valid_h: list[float] = []
    valid_l: list[float] = []
    valid_c: list[float] = []
    trs: list[float] = []
    pdms: list[float] = []
    mdms: list[float] = []
    dxs: list[float] = []
    tr_s = pdm_s = mdm_s = 0.0
    adx_val = math.nan

    for idx in range(n):
        h_v, l_v, c_v = float(highs[idx]), float(lows[idx]), float(closes[idx])
        if not (math.isfinite(h_v) and math.isfinite(l_v) and math.isfinite(c_v)):
            continue
        valid_h.append(h_v)
        valid_l.append(l_v)
        valid_c.append(c_v)
        k = len(valid_c)
        if k == 1:
            continue
        up = h_v - valid_h[-2]
        dn = valid_l[-2] - l_v
        pdm = up if (up > dn and up > 0.0) else 0.0
        mdm = dn if (dn > up and dn > 0.0) else 0.0
        tr = max(h_v - l_v, abs(h_v - valid_c[-2]), abs(l_v - valid_c[-2]))
        trs.append(tr)
        pdms.append(pdm)
        mdms.append(mdm)
        if len(trs) < period:
            tr_s += tr
            pdm_s += pdm
            mdm_s += mdm
            continue
        if len(trs) == period:
            tr_s += tr
            pdm_s += pdm
            mdm_s += mdm
        else:
            tr_s = tr_s - tr_s / period + tr
            pdm_s = pdm_s - pdm_s / period + pdm
            mdm_s = mdm_s - mdm_s / period + mdm
        dm_sum = pdm_s + mdm_s
        dx = 0.0 if dm_sum <= 0.0 else min(100.0, max(0.0, 100.0 * abs(pdm_s - mdm_s) / dm_sum))
        dxs.append(dx)
        if len(dxs) == period:
            adx_val = float(np.mean(dxs))
            out[idx] = min(100.0, max(0.0, adx_val))
        elif len(dxs) > period:
            adx_val = (adx_val * (period - 1) + dx) / period
            out[idx] = min(100.0, max(0.0, adx_val))
    return out


def _ref_streaming_stat(
    xs: list[float],
    op: StreamingStatOp,
    window: int,
    *,
    log: bool = False,
    ddof: int = 1,
) -> np.ndarray:
    """Reference implementation for NaN-gated StreamingRollingStats."""
    out = np.full(len(xs), np.nan, dtype=np.float64)
    finite_hist: list[float] = []
    ret_hist: list[float] = []
    prev_px = math.nan

    for idx, x in enumerate(xs):
        if not math.isfinite(x):
            continue
        if op is StreamingStatOp.RET:
            if len(finite_hist) >= window:
                prev = finite_hist[-window]
                if log:
                    if x > 0.0 and prev > 0.0:
                        ratio = x / prev
                        if ratio > 0.0 and math.isfinite(ratio):
                            out[idx] = math.log(ratio)
                elif prev != 0.0:
                    val = x / prev - 1.0
                    if math.isfinite(val):
                        out[idx] = val
            finite_hist.append(x)
            continue

        if op is StreamingStatOp.RET_VOL:
            if math.isfinite(prev_px):
                r = math.nan
                if log:
                    if x > 0.0 and prev_px > 0.0:
                        ratio = x / prev_px
                        if ratio > 0.0 and math.isfinite(ratio):
                            r = math.log(ratio)
                elif prev_px != 0.0:
                    cand = x / prev_px - 1.0
                    if math.isfinite(cand):
                        r = cand
                if math.isfinite(r):
                    ret_hist.append(r)
                    if len(ret_hist) >= window:
                        arr = np.asarray(ret_hist[-window:], dtype=np.float64)
                        out[idx] = float(np.std(arr, ddof=ddof))
            prev_px = x
            continue

        finite_hist.append(x)
        if len(finite_hist) < window:
            continue
        arr = np.asarray(finite_hist[-window:], dtype=np.float64)
        match op:
            case StreamingStatOp.SUM:
                out[idx] = float(np.sum(arr))
            case StreamingStatOp.STD:
                out[idx] = 0.0 if (arr == arr[0]).all() else float(np.std(arr, ddof=ddof))
            case StreamingStatOp.ZSCORE:
                if (arr == arr[0]).all():
                    out[idx] = math.nan
                else:
                    sd = float(np.std(arr, ddof=ddof))
                    out[idx] = math.nan if sd == 0.0 else float((x - np.mean(arr)) / sd)
            case StreamingStatOp.MIN:
                out[idx] = float(np.min(arr))
            case StreamingStatOp.MAX:
                out[idx] = float(np.max(arr))
            case StreamingStatOp.MEDIAN:
                out[idx] = float(np.median(arr))
    return out


def _ref_ewma(xs: list[float], alpha: float, min_periods: int) -> np.ndarray:
    finite_vals = [x for x in xs if math.isfinite(x)]
    if not finite_vals:
        return np.full(len(xs), np.nan, dtype=np.float64)
    ewm_fin = (
        pd.Series(finite_vals, dtype="float64")
        .ewm(alpha=alpha, adjust=False, min_periods=min_periods)
        .mean()
        .to_numpy()
    )
    out = np.full(len(xs), np.nan, dtype=np.float64)
    pos = 0
    for idx, x in enumerate(xs):
        if math.isfinite(x):
            out[idx] = ewm_fin[pos]
            pos += 1
    return out


def _ref_rolling_beta(ys: list[float], xs: list[float], window: int) -> np.ndarray:
    out = np.full(len(xs), np.nan, dtype=np.float64)
    vy: list[float] = []
    vx: list[float] = []
    for idx, (y_v, x_v) in enumerate(zip(ys, xs, strict=True)):
        if not (math.isfinite(y_v) and math.isfinite(x_v)):
            continue
        vy.append(y_v)
        vx.append(x_v)
        if len(vx) < window:
            continue
        ax = np.asarray(vx[-window:], dtype=np.float64)
        ay = np.asarray(vy[-window:], dtype=np.float64)
        if bool(np.all(ax == ax[0])):
            out[idx] = math.nan
            continue
        dx = ax - float(np.mean(ax))
        dy = ay - float(np.mean(ay))
        m2x = float(np.dot(dx, dx))
        out[idx] = math.nan if m2x <= 0.0 else float(np.dot(dx, dy) / m2x)
    return out


def _ref_hold(enter: np.ndarray, exit_: np.ndarray, *, on_conflict: str) -> np.ndarray:
    out = np.zeros(enter.shape[0], dtype=np.bool_)
    state = False
    for i in range(enter.shape[0]):
        en = bool(enter[i])
        ex = bool(exit_[i])
        if en and ex:
            state = on_conflict == "enter"
        elif en:
            state = True
        elif ex:
            state = False
        out[i] = state
    return out


def _ref_cooldown(sig: np.ndarray, bars: int) -> np.ndarray:
    out = np.zeros(sig.shape[0], dtype=np.bool_)
    lockout = 0
    for i in range(sig.shape[0]):
        if lockout > 0:
            lockout -= 1
            out[i] = False
        elif bool(sig[i]):
            out[i] = True
            lockout = bars - 1
    return out


def _ref_cross(left: np.ndarray, right: np.ndarray, direction: str) -> np.ndarray:
    n = left.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in range(1, n):
        a0, b0 = float(left[i - 1]), float(right[i - 1])
        a1, b1 = float(left[i]), float(right[i])
        if not (
            math.isfinite(a0) and math.isfinite(b0) and math.isfinite(a1) and math.isfinite(b1)
        ):
            continue
        out[i] = (a0 <= b0 and a1 > b1) if direction == "above" else (a0 >= b0 and a1 < b1)
    return out


def _ref_masked_stat(
    values: np.ndarray,
    mask: np.ndarray,
    op: str,
    period: int,
    *,
    lookback: int | None = None,
    ddof: int = 0,
) -> np.ndarray:
    lb = max(period * 2, period + 14) if lookback is None else lookback
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - lb + 1)
        win_v = values[lo : i + 1]
        win_m = mask[lo : i + 1] & np.isfinite(win_v)
        valid = win_v[win_m]
        if valid.size < period:
            continue
        tail = valid[-period:]
        if op == "std":
            out[i] = float(tail.std(ddof=ddof))
        else:
            out[i] = float(getattr(tail, op)())
    return out


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

_FINITE_VAL = st.one_of(
    st.just(0.0),
    st.floats(
        min_value=-1e4,
        max_value=-1e-100,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    st.floats(
        min_value=1e-100,
        max_value=1e4,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
)
_POS_PRICE = st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False)
_MAYBE_NAN_VAL = st.one_of(
    _FINITE_VAL,
    st.just(math.nan),
    st.just(math.inf),
    st.just(-math.inf),
)


@st.composite
def _series_with_regimes(
    draw: st.DrawFn,
    *,
    min_size: int = 1,
    max_size: int = 45,
    allow_nonfinite: bool = True,
    positive_only: bool = False,
) -> list[float]:
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    regime = draw(st.sampled_from(["random", "constant", "spike_plateau", "mixed_nan"]))
    if regime == "constant":
        val = draw(_POS_PRICE if positive_only else _FINITE_VAL)
        return [val] * n
    if regime == "spike_plateau":
        base = draw(_POS_PRICE if positive_only else _FINITE_VAL)
        spike = draw(st.floats(min_value=1e3, max_value=1e6, allow_nan=False, allow_infinity=False))
        xs = [base] * n
        if n >= 2:
            xs[0] = spike
        if allow_nonfinite and n >= 4:
            xs[n // 2] = math.nan
        return xs
    if regime == "mixed_nan" and allow_nonfinite:
        elem = st.one_of(_POS_PRICE, st.just(math.nan)) if positive_only else _MAYBE_NAN_VAL
        return draw(st.lists(elem, min_size=n, max_size=n))
    elem = _POS_PRICE if positive_only else _FINITE_VAL
    return draw(st.lists(elem, min_size=n, max_size=n))


@st.composite
def _quantized_ohlcv_df(
    draw: st.DrawFn,
    *,
    min_bars: int = 12,
    max_bars: int = 36,
    step_minutes: int = 60,
    include_aux: bool = True,
) -> pl.DataFrame:
    n = draw(st.integers(min_value=min_bars, max_value=max_bars))
    regime = draw(st.sampled_from(["walk", "constant", "spike"]))
    base_px = round(draw(st.floats(min_value=20.0, max_value=500.0)), 2)

    if regime == "constant":
        closes = [base_px] * n
        highs = [round(base_px + 0.5, 2)] * n
        lows = [round(max(0.5, base_px - 0.5), 2)] * n
    else:
        steps = draw(
            st.lists(
                st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        closes = []
        cur = base_px
        for idx, s in enumerate(steps):
            cur = round(max(2.0, cur + s), 2)
            if regime == "spike" and idx == n // 3:
                cur = round(cur * 2.5, 2)
            closes.append(cur)
        spreads = draw(
            st.lists(
                st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        highs = [round(c + sp, 2) for c, sp in zip(closes, spreads, strict=True)]
        lows = [round(max(0.5, c - sp), 2) for c, sp in zip(closes, spreads, strict=True)]

    opens = [closes[0], *closes[:-1]]
    highs = [max(h, o, c) for h, o, c in zip(highs, opens, closes, strict=True)]
    lows = [min(lo, o, c) for lo, o, c in zip(lows, opens, closes, strict=True)]
    vols = [
        round(v, 2)
        for v in draw(
            st.lists(
                st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
    ]
    ts = [_T0 + timedelta(minutes=step_minutes * (i + 1)) for i in range(n)]
    cols: dict[str, Any] = {
        "timestamp": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    }
    if include_aux:
        aux_vals = draw(
            st.lists(
                st.one_of(
                    st.floats(
                        min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False
                    ),
                    st.just(math.nan),
                ),
                min_size=n,
                max_size=n,
            )
        )
        cols["aux_x"] = [round(v, 2) if math.isfinite(v) else math.nan for v in aux_vals]
    return pl.DataFrame(cols)


# ---------------------------------------------------------------------------
# 1. Hypothesis Differential Tests: Standalone Streaming Evaluators
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    cap=st.integers(min_value=1, max_value=16),
    vals=_series_with_regimes(min_size=1, max_size=40, allow_nonfinite=False),
)
def test_prop_ring_buffer_matches_deque_reference(cap: int, vals: list[float]) -> None:
    rb = RingBuffer(cap)
    ref: deque[float] = deque(maxlen=cap)

    assert rb.count == 0 and not rb.full
    assert math.isnan(rb.oldest()) and math.isnan(rb.latest())
    assert rb.to_array().shape == (0,)

    for v in vals:
        expected_evicted = ref[0] if len(ref) == cap else math.nan
        got_evicted = rb.push(v)
        ref.append(v)

        assert math.isnan(got_evicted) == math.isnan(expected_evicted)
        if not math.isnan(expected_evicted):
            assert got_evicted == expected_evicted
        assert rb.count == len(ref)
        assert rb.full == (len(ref) == cap)
        assert rb.oldest() == ref[0]
        assert rb.latest() == ref[-1]
        for lag_i in range(len(ref)):
            assert rb.lag(lag_i) == ref[-1 - lag_i]
        assert math.isnan(rb.lag(-1)) and math.isnan(rb.lag(len(ref)))
        np.testing.assert_array_equal(rb.to_array(), np.asarray(ref, dtype=np.float64))

    rb.reset()
    assert rb.count == 0 and not rb.full and math.isnan(rb.latest())


@settings(max_examples=80, deadline=None)
@given(
    op=st.sampled_from(list(StreamingStatOp)),
    window=st.integers(min_value=1, max_value=12),
    ddof=st.sampled_from([0, 1]),
    log=st.booleans(),
    xs=_series_with_regimes(min_size=1, max_size=45, allow_nonfinite=True),
)
def test_prop_streaming_rolling_stats_differential_and_reset(
    op: StreamingStatOp,
    window: int,
    ddof: int,
    log: bool,
    xs: list[float],
) -> None:
    if op is StreamingStatOp.RET_VOL and window < 2:
        window = 2
    if op in (StreamingStatOp.STD, StreamingStatOp.ZSCORE) and ddof == 1 and window < 2:
        window = 2

    ev = StreamingRollingStats(op, window, log=log, ddof=ddof)
    got = np.array([ev.update(x) for x in xs], dtype=np.float64)
    ref = _ref_streaming_stat(xs, op, window, log=log, ddof=ddof)

    if op in (StreamingStatOp.STD, StreamingStatOp.ZSCORE):
        _assert_conditioned_close_nan(got, ref, xs, window, base_tol=1e-9)
    elif op is StreamingStatOp.RET_VOL:
        # Compute per-bar return stream so conditioning tracks return variance, not price scale.
        r_stream = _ref_streaming_stat(xs, StreamingStatOp.RET, 1, log=log).tolist()
        _assert_conditioned_close_nan(got, ref, r_stream, window, base_tol=1e-9)
    elif op is StreamingStatOp.SUM:
        fin_vals = [abs(x) for x in xs if math.isfinite(x)]
        peak_abs = max(fin_vals) if fin_vals else 1.0
        sum_atol = max(1e-10, 1e-12 * window * peak_abs)
        _assert_array_close_nan(got, ref, rtol=1e-10, atol=sum_atol)
    else:
        _assert_array_close_nan(got, ref, rtol=1e-10, atol=1e-10)

    # Exact reset() bit-for-bit replay idempotency
    ev.reset()
    assert not ev.initialized and math.isnan(ev.value)
    replay = np.array([ev.update(x) for x in xs], dtype=np.float64)
    _assert_exact_with_nan(replay, got)

    # Causal prefix invariance: mutating tail never alters prefix 0..cut
    if len(xs) >= 2:
        cut = len(xs) // 2
        ev_prefix = StreamingRollingStats(op, window, log=log, ddof=ddof)
        prefix_out = np.array([ev_prefix.update(x) for x in xs[: cut + 1]], dtype=np.float64)
        _assert_exact_with_nan(prefix_out, got[: cut + 1])


@settings(max_examples=60, deadline=None)
@given(
    alpha=st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_periods=st.integers(min_value=1, max_value=8),
    xs=_series_with_regimes(min_size=1, max_size=40, allow_nonfinite=True),
)
def test_prop_streaming_ewma_differential_and_reset(
    alpha: float,
    min_periods: int,
    xs: list[float],
) -> None:
    ev = StreamingEwma(alpha=alpha, min_periods=min_periods)
    got = np.array([ev.update(x) for x in xs], dtype=np.float64)
    ref = _ref_ewma(xs, alpha, min_periods)
    fin_abs = [abs(x) for x in xs if math.isfinite(x)]
    ewm_atol = max(1e-11, 1e-13 * (max(fin_abs) if fin_abs else 1.0))
    _assert_array_close_nan(got, ref, rtol=1e-11, atol=ewm_atol)

    ev.reset()
    assert not ev.initialized and math.isnan(ev.value)
    replay = np.array([ev.update(x) for x in xs], dtype=np.float64)
    _assert_exact_with_nan(replay, got)


@st.composite
def _paired_series_with_regimes(
    draw: st.DrawFn,
    *,
    min_size: int = 2,
    max_size: int = 40,
    allow_nonfinite: bool = True,
) -> tuple[list[float], list[float]]:
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    xs = draw(_series_with_regimes(min_size=n, max_size=n, allow_nonfinite=allow_nonfinite))
    ys = draw(_series_with_regimes(min_size=n, max_size=n, allow_nonfinite=allow_nonfinite))
    return xs, ys


@st.composite
def _ohlc_bars_for_adx(
    draw: st.DrawFn,
    *,
    min_bars: int = 2,
    max_bars: int = 45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n = draw(st.integers(min_value=min_bars, max_value=max_bars))
    flat_bars = draw(st.booleans())
    if flat_bars:
        base = draw(
            st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False)
        )
        closes = np.full(n, base, dtype=np.float64)
        highs = closes.copy()
        lows = closes.copy()
    else:
        deltas = draw(
            st.lists(
                st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        up_sp = draw(
            st.lists(
                st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        dn_sp = draw(
            st.lists(
                st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
        closes = 100.0 + np.cumsum(np.asarray(deltas, dtype=np.float64))
        highs = closes + np.asarray(up_sp, dtype=np.float64)
        lows = closes - np.asarray(dn_sp, dtype=np.float64)
    # Inject arbitrary non-finite values across any of high/low/close at Hypothesis-chosen indices
    corruptions = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=n - 1),
                st.sampled_from(["h", "l", "c"]),
                st.sampled_from([math.nan, math.inf, -math.inf]),
            ),
            max_size=3,
        )
    )
    for idx, field, bad_val in corruptions:
        if field == "h":
            highs[idx] = bad_val
        elif field == "l":
            lows[idx] = bad_val
        else:
            closes[idx] = bad_val
    return highs, lows, closes, flat_bars


@settings(max_examples=60, deadline=None)
@given(
    window=st.integers(min_value=2, max_value=12),
    pair=_paired_series_with_regimes(min_size=2, max_size=40, allow_nonfinite=True),
)
def test_prop_streaming_rolling_beta_differential_and_linear_recovery(
    window: int,
    pair: tuple[list[float], list[float]],
) -> None:
    xs, ys = pair

    ev = StreamingRollingBeta(window=window)
    got = np.array([ev.update(y_v, x_v) for y_v, x_v in zip(ys, xs, strict=True)], dtype=np.float64)
    ref = _ref_rolling_beta(ys, xs, window)
    _assert_conditioned_close_nan(got, ref, xs, window, base_tol=1e-9, ys=ys)

    # Exact linear recovery: y = 3.5 - 2.25 * x yields beta == -2.25 whenever Var(x) >> ulp(3.5)^2
    ev.reset()
    assert not ev.initialized and math.isnan(ev.value)
    lin_y = [3.5 - 2.25 * x_v if math.isfinite(x_v) else math.nan for x_v in xs]
    got_lin = np.array(
        [ev.update(y_v, x_v) for y_v, x_v in zip(lin_y, xs, strict=True)], dtype=np.float64
    )
    ref_lin = _ref_rolling_beta(lin_y, xs, window)
    _assert_conditioned_close_nan(got_lin, ref_lin, xs, window, base_tol=1e-9, ys=lin_y)
    fin_xs: list[float] = []
    peak_m2_lin = 0.0
    for i, x_v in enumerate(xs):
        if math.isfinite(x_v):
            fin_xs.append(x_v)
            if len(fin_xs) >= window:
                wx = np.asarray(fin_xs[-window:], dtype=np.float64)
                dx = wx - float(np.mean(wx))
                m2 = float(np.dot(dx, dx))
                if m2 > peak_m2_lin:
                    peak_m2_lin = m2
                if float(np.std(wx)) > 1e-9 and m2 > 0.0:
                    cond = max(1.0, peak_m2_lin / m2, (float(np.mean(wx)) ** 2 * window) / m2)
                    lin_tol = max(1e-8, 1e-12 * cond)
                    assert got_lin[i] == pytest.approx(-2.25, rel=lin_tol, abs=lin_tol)


@settings(max_examples=60, deadline=None)
@given(
    period=st.integers(min_value=1, max_value=10),
    bars=_ohlc_bars_for_adx(min_bars=2, max_bars=45),
)
def test_prop_streaming_adx_differential_bounds_and_nan_gating(
    period: int,
    bars: tuple[np.ndarray, np.ndarray, np.ndarray, bool],
) -> None:
    highs, lows, closes, flat_bars = bars
    n_bars = closes.shape[0]

    ev = StreamingAdx(period=period)
    got = np.empty(n_bars, dtype=np.float64)
    for i in range(n_bars):
        got[i] = ev.update(float(highs[i]), float(lows[i]), float(closes[i]))
        if math.isfinite(ev.plus_di):
            assert 0.0 <= ev.plus_di <= 100.0
        if math.isfinite(ev.minus_di):
            assert 0.0 <= ev.minus_di <= 100.0

    ref = _ref_wilder_adx(highs, lows, closes, period)
    _assert_array_close_nan(got, ref, rtol=1e-11, atol=1e-11)
    fin = got[np.isfinite(got)]
    if fin.size > 0:
        assert bool(np.all((fin >= 0.0) & (fin <= 100.0)))
        if flat_bars:
            np.testing.assert_array_equal(fin, 0.0)

    ev.reset()
    assert not ev.initialized and math.isnan(ev.value)
    assert math.isnan(ev.plus_di) and math.isnan(ev.minus_di)


@settings(max_examples=50, deadline=None)
@given(
    window=st.integers(min_value=2, max_value=14),
    min_periods=st.integers(min_value=1, max_value=14),
    pair=_paired_series_with_regimes(min_size=3, max_size=35, allow_nonfinite=True),
)
def test_prop_streaming_udf_expanding_window_readonly_and_checkpoint(
    window: int,
    min_periods: int,
    pair: tuple[list[float], list[float]],
) -> None:
    mp = min(min_periods, window)
    xs, ys = pair
    n = len(xs)
    seen_lengths: list[int] = []

    @indicator(window="win", min_periods="mp")
    def weighted_spread(a: np.ndarray, b: np.ndarray, win: int = 5, mp: int = 2) -> float:
        del win, mp
        assert not a.flags.writeable and not b.flags.writeable
        assert a.shape == b.shape
        seen_lengths.append(int(a.shape[0]))
        w = np.arange(1, a.shape[0] + 1, dtype=np.float64)
        return float(np.dot(w, a - b) / np.sum(w))

    expr = weighted_spread(high, low, win=window, mp=mp)
    ev = StreamingUdf.from_expr(expr)

    got = np.empty(n, dtype=np.float64)
    ref = np.full(n, np.nan, dtype=np.float64)
    buf_x: list[float] = []
    buf_y: list[float] = []
    expected_lengths: list[int] = []

    for i, (xv, yv) in enumerate(zip(xs, ys, strict=True)):
        got[i] = ev.update(xv, yv)
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        buf_x.append(xv)
        buf_y.append(yv)
        if len(buf_x) < mp:
            continue
        ax = np.asarray(buf_x[-window:], dtype=np.float64)
        ay = np.asarray(buf_y[-window:], dtype=np.float64)
        expected_lengths.append(int(ax.shape[0]))
        w = np.arange(1, ax.shape[0] + 1, dtype=np.float64)
        val = float(np.dot(w, ax - ay) / np.sum(w))
        ref[i] = val if math.isfinite(val) else math.nan

    _assert_array_close_nan(got, ref, rtol=1e-11, atol=1e-11)
    assert seen_lengths == expected_lengths

    # Save/load checkpoint parity at mid-stream cut point
    cut = n // 2
    ev1 = StreamingUdf.from_expr(expr)
    first = [ev1.update(xs[i], ys[i]) for i in range(cut)]
    state = ev1.save_state()

    ev2 = StreamingUdf.from_expr(expr)
    ev2.load_state(state)
    second = [ev2.update(xs[i], ys[i]) for i in range(cut, n)]
    _assert_exact_with_nan(np.asarray(first + second, dtype=np.float64), got)


def test_streaming_numerical_stress_extreme_offset_and_log_domain_guards() -> None:
    """Verify extreme 1e9 offset Welford resync, log ratio underflow/overflow, and UDF inf guard."""
    rng = np.random.default_rng(2026)
    n_bars = 400  # Exceeds 256-bar periodic resync interval
    shifted = 1.0e9 + rng.normal(0.0, 0.05, size=n_bars)
    ev_std = StreamingRollingStats(StreamingStatOp.STD, 25, ddof=1)
    ev_zs = StreamingRollingStats(StreamingStatOp.ZSCORE, 25, ddof=1)
    got_std = np.array([ev_std.update(float(v)) for v in shifted])
    got_zs = np.array([ev_zs.update(float(v)) for v in shifted])
    exp_std = np.array(
        [
            math.nan if i < 24 else float(np.std(shifted[i - 24 : i + 1], ddof=1))
            for i in range(n_bars)
        ]
    )
    exp_zs = np.array(
        [
            math.nan
            if i < 24
            else float((shifted[i] - np.mean(shifted[i - 24 : i + 1])) / exp_std[i])
            for i in range(n_bars)
        ]
    )
    _assert_array_close_nan(got_std, exp_std, rtol=1e-5, atol=1e-7)
    _assert_array_close_nan(got_zs, exp_zs, rtol=1e-4, atol=1e-4)

    # Log ratio underflow / overflow never raises math domain error
    for op, win in ((StreamingStatOp.RET, 1), (StreamingStatOp.RET_VOL, 2)):
        st_log = StreamingRollingStats(op, win, log=True)
        assert math.isnan(st_log.update(1e300))
        assert math.isnan(st_log.update(1e-300))
        assert math.isnan(st_log.update(1e300))

    # Dedicated tight-precision RollingBeta check (normal-scale 1e-11 & 1e8-offset 1e-6)
    x_norm = rng.normal(0.0, 1.5, size=n_bars)
    y_norm = 0.25 + 1.75 * x_norm + rng.normal(0.0, 0.4, size=n_bars)
    ev_beta = StreamingRollingBeta(40)
    got_beta = np.array([ev_beta.update(float(y_norm[i]), float(x_norm[i])) for i in range(n_bars)])
    ref_beta = _ref_rolling_beta(y_norm.tolist(), x_norm.tolist(), 40)
    _assert_array_close_nan(got_beta, ref_beta, rtol=1e-11, atol=1e-12)

    # Non-finite UDF return is sanitized to NaN; wrong arity raises InvalidExprError
    ev_inf = StreamingUdf(lambda _x: math.inf, num_inputs=1, window=1)
    assert math.isnan(ev_inf.update(1.0)) and math.isnan(ev_inf.value)
    with pytest.raises(InvalidExprError, match="expected 1"):
        ev_inf.update(1.0, 2.0)


# ---------------------------------------------------------------------------
# 2. Hypothesis Differential Tests: End-to-End nt.run() TA & Expr Evaluation
# ---------------------------------------------------------------------------


@settings(max_examples=10, deadline=None)
@given(
    df=_quantized_ohlcv_df(min_bars=18, max_bars=32, step_minutes=60, include_aux=True),
    period=st.integers(min_value=3, max_value=6),
)
def test_prop_end_to_end_ta_differential_vs_numpy_pandas(
    df: pl.DataFrame,
    period: int,
) -> None:
    c = df["close"].to_numpy()
    h = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    v = df["volume"].to_numpy()
    aux = df["aux_x"].to_numpy()
    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(lo)
    s_v = pd.Series(v)

    bb_s1 = bbands(close, period, 2.0, ddof=1, ma="sma")
    bb_e0 = bbands(close, period, 1.5, ddof=0, ma="ema")
    dc = donchian(period)
    kc = keltner(period, 1.5, atr_period=max(2, period - 1))
    mc = macd(2, period + 2, 3)
    st_osc = stoch(period, 3)
    mask_cond = close > open_

    strat = (
        nt.Strategy("ta_diff")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            sma_v=sma(period),
            ema_v=ema(period),
            rma_v=rma(period),
            wma_v=wma(period),
            ewma_v=ewma(close, span=float(period), min_periods=2),
            vwma_v=vwma(period),
            dema_v=dema(period),
            hma_v=hma(period),
            kama_v=kama(close, period, 2, period + 4),
            rsi_v=rsi(period),
            atr_w=atr(period, method="wilder"),
            atr_s=sma_atr(period),
            atr_e=atr(period, method="ema"),
            adx_v=adx(period),
            bb_su=bb_s1.upper,
            bb_sm=bb_s1.mid,
            bb_sl=bb_s1.lower,
            bb_sw=bb_s1.width,
            bb_spb=bb_s1.pct_b,
            bb_eu=bb_e0.upper,
            bb_em=bb_e0.mid,
            bb_el=bb_e0.lower,
            bb_ew=bb_e0.width,
            bb_epb=bb_e0.pct_b,
            dc_u=dc.upper,
            dc_m=dc.middle,
            dc_l=dc.lower,
            kc_u=kc.upper,
            kc_m=kc.middle,
            kc_l=kc.lower,
            mc_l=mc.line,
            mc_s=mc.signal,
            mc_h=mc.hist,
            st_k=st_osc.k,
            st_d=st_osc.d,
            ret_s=ret(2, log=False),
            ret_l=ret(2, log=True),
            rvol=ret_vol(period, log=False),
            sd1=std(period, ddof=1),
            sd0=std(period, ddof=0),
            med=median(period),
            sm=sum_(period),
            zs=zscore(period),
            rmin=rolling_min(period),
            rmax=rolling_max(period),
            beta_v=rolling_beta(close, stream("aux_x"), period),
            m_mean=masked_mean(stream("aux_x"), mask_cond, 2),
            m_sum=masked_sum(stream("aux_x"), mask_cond, 2),
            m_std=masked_std(stream("aux_x"), mask_cond, 2, ddof=1),
            m_max=masked_max(stream("aux_x"), mask_cond, 2),
            m_min=masked_min(stream("aux_x"), mask_cond, 2),
        )
    )
    w = nt.run(strat, data=df, timeframe="1h", symbol="BTCUSDT").watched()

    # Core moving averages
    _assert_array_close_nan(w["sma_v"].to_numpy(), s_c.rolling(period).mean().to_numpy())
    _assert_array_close_nan(
        w["ema_v"].to_numpy(), _ref_sma_seeded_ewm(c, period, 2.0 / (period + 1.0))
    )
    _assert_array_close_nan(w["rma_v"].to_numpy(), _ref_sma_seeded_ewm(c, period, 1.0 / period))
    _assert_array_close_nan(w["wma_v"].to_numpy(), _ref_wma(c, period))
    _assert_array_close_nan(
        w["ewma_v"].to_numpy(),
        s_c.ewm(span=float(period), adjust=False, min_periods=2).mean().to_numpy(),
    )
    vwma_ref = ((s_c * s_v).rolling(period).sum() / s_v.rolling(period).sum()).to_numpy()
    _assert_array_close_nan(w["vwma_v"].to_numpy(), vwma_ref)

    # DEMA, HMA differential checks + KAMA finiteness/bounds & constant-series fixed point
    _assert_array_close_nan(w["dema_v"].to_numpy(), _ref_dema(c, period), rtol=1e-9, atol=1e-9)
    _assert_array_close_nan(w["hma_v"].to_numpy(), _ref_hma(c, period), rtol=1e-9, atol=1e-9)
    kama_got = w["kama_v"].to_numpy()
    kama_fin = kama_got[np.isfinite(kama_got)]
    assert kama_fin.size > 0
    assert float(np.min(kama_fin)) >= float(np.min(c)) - 1e-9
    assert float(np.max(kama_fin)) <= float(np.max(c)) + 1e-9
    if bool(np.all(c == c[0])):
        np.testing.assert_allclose(kama_fin, c[0], rtol=1e-9, atol=1e-9)

    # ATR (wilder, sma, ema) and ADX
    tr = _ref_true_range(h, lo, c)
    _assert_array_close_nan(w["atr_s"].to_numpy(), pd.Series(tr).rolling(period).mean().to_numpy())
    _assert_array_close_nan(w["atr_w"].to_numpy(), _ref_sma_seeded_ewm(tr, period, 1.0 / period))
    _assert_array_close_nan(
        w["atr_e"].to_numpy(), _ref_sma_seeded_ewm(tr, period, 2.0 / (period + 1.0))
    )
    _assert_array_close_nan(w["adx_v"].to_numpy(), _ref_wilder_adx(h, lo, c, period))

    # RSI: exact reference when price is not completely flat (flat RSI is 50/100 convention)
    rsi_got = w["rsi_v"].to_numpy()
    rsi_fin = rsi_got[np.isfinite(rsi_got)]
    if rsi_fin.size > 0:
        assert bool(np.all((rsi_fin >= 0.0) & (rsi_fin <= 100.0)))
    if not bool(np.all(c == c[0])):
        rsi_ref = _ref_rsi(c, period)
        _assert_array_close_nan(rsi_got, rsi_ref, rtol=1e-9, atol=1e-9)

    # Bollinger Bands (SMA ddof=1 & EMA ddof=0) — exact per-window NumPy mean/std avoids
    # pandas.rolling().std() catastrophic cancellation (~1e-7) on flat plateaus.
    bb_m_ref = np.array(
        [
            math.nan if i < period - 1 else float(np.mean(c[i - period + 1 : i + 1]))
            for i in range(c.shape[0])
        ],
        dtype=np.float64,
    )
    bb_sd1_ref = np.array(
        [
            math.nan
            if i < period - 1
            else (
                0.0
                if bool(np.all(c[i - period + 1 : i + 1] == c[i]))
                else float(np.std(c[i - period + 1 : i + 1], ddof=1))
            )
            for i in range(c.shape[0])
        ],
        dtype=np.float64,
    )
    bb_u_ref = bb_m_ref + 2.0 * bb_sd1_ref
    bb_l_ref = bb_m_ref - 2.0 * bb_sd1_ref
    bb_w_ref = np.where(bb_m_ref != 0.0, (bb_u_ref - bb_l_ref) / bb_m_ref, np.nan)
    _assert_array_close_nan(w["bb_sm"].to_numpy(), bb_m_ref)
    _assert_array_close_nan(w["bb_su"].to_numpy(), bb_u_ref, rtol=1e-9, atol=1e-9)
    _assert_array_close_nan(w["bb_sl"].to_numpy(), bb_l_ref, rtol=1e-9, atol=1e-9)
    _assert_array_close_nan(w["bb_sw"].to_numpy(), bb_w_ref, rtol=1e-9, atol=1e-9)
    span_bb = bb_u_ref - bb_l_ref
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_b_ref = np.where(span_bb > 0.0, (c - bb_l_ref) / span_bb, np.nan)
    _assert_array_close_nan(w["bb_spb"].to_numpy(), pct_b_ref, rtol=1e-9, atol=1e-9)

    bb_em_ref = _ref_sma_seeded_ewm(c, period, 2.0 / (period + 1.0))
    _assert_array_close_nan(w["bb_em"].to_numpy(), bb_em_ref)
    bb_eu = w["bb_eu"].to_numpy()
    bb_el = w["bb_el"].to_numpy()
    bb_ew = w["bb_ew"].to_numpy()
    bb_epb = w["bb_epb"].to_numpy()
    fin_e = np.isfinite(bb_em_ref)
    assert bool(np.all(bb_eu[fin_e] >= bb_em_ref[fin_e] - 1e-12))
    assert bool(np.all(bb_el[fin_e] <= bb_em_ref[fin_e] + 1e-12))
    np.testing.assert_allclose(
        bb_eu[fin_e] - bb_em_ref[fin_e], bb_em_ref[fin_e] - bb_el[fin_e], rtol=1e-9, atol=1e-9
    )
    if bool(np.all(c == c[0])):
        np.testing.assert_array_equal(bb_eu[fin_e], c[0])
        np.testing.assert_array_equal(w["bb_em"].to_numpy()[fin_e], c[0])
        np.testing.assert_array_equal(bb_el[fin_e], c[0])
        np.testing.assert_array_equal(bb_ew[fin_e], 0.0)
        assert bool(np.all(np.isnan(bb_epb)))

    # Donchian & Keltner exact middle + symmetric channel ordering
    dc_u_ref = s_h.rolling(period).max().to_numpy()
    dc_l_ref = s_l.rolling(period).min().to_numpy()
    _assert_array_close_nan(w["dc_u"].to_numpy(), dc_u_ref)
    _assert_array_close_nan(w["dc_l"].to_numpy(), dc_l_ref)
    _assert_array_close_nan(w["dc_m"].to_numpy(), 0.5 * (dc_u_ref + dc_l_ref))
    kc_u, kc_m, kc_l = w["kc_u"].to_numpy(), w["kc_m"].to_numpy(), w["kc_l"].to_numpy()
    kc_mid_ref = _ref_sma_seeded_ewm((h + lo + c) / 3.0, period, 2.0 / (period + 1.0))
    _assert_array_close_nan(kc_m, kc_mid_ref, rtol=1e-9, atol=1e-9)
    fin_kc = np.isfinite(kc_m)
    assert bool(np.all(kc_u[fin_kc] >= kc_m[fin_kc] - 1e-12))
    assert bool(np.all(kc_m[fin_kc] >= kc_l[fin_kc] - 1e-12))
    np.testing.assert_allclose(
        kc_u[fin_kc] - kc_m[fin_kc], kc_m[fin_kc] - kc_l[fin_kc], rtol=1e-10, atol=1e-10
    )

    # MACD (line, signal, hist)
    slow_p = period + 2
    mc_line_raw = _ref_sma_seeded_ewm(c, 2, 2.0 / 3.0) - _ref_sma_seeded_ewm(
        c, slow_p, 2.0 / (slow_p + 1.0)
    )
    mc_sig_ref = np.full(c.shape[0], np.nan, dtype=np.float64)
    if c.shape[0] >= slow_p:
        mc_sig_ref[slow_p - 1 :] = _ref_sma_seeded_ewm(mc_line_raw[slow_p - 1 :], 3, 2.0 / 4.0)
    mc_warm = slow_p + 3 - 2  # first valid index
    mc_line_ref = np.where(np.arange(c.shape[0]) >= mc_warm, mc_line_raw, np.nan)
    _assert_array_close_nan(w["mc_l"].to_numpy(), mc_line_ref)
    _assert_array_close_nan(w["mc_s"].to_numpy(), mc_sig_ref)
    _assert_array_close_nan(w["mc_h"].to_numpy(), mc_line_ref - mc_sig_ref)

    # Stochastic bounds & raw %K parity when high > low over window
    st_k_got = w["st_k"].to_numpy()
    st_d_got = w["st_d"].to_numpy()
    fin_sk = np.isfinite(st_k_got)
    if bool(np.any(fin_sk)):
        assert bool(np.all((st_k_got[fin_sk] >= -1e-9) & (st_k_got[fin_sk] <= 100.0 + 1e-9)))
        assert bool(np.all((st_d_got[fin_sk] >= -1e-9) & (st_d_got[fin_sk] <= 100.0 + 1e-9)))
        hl_span = dc_u_ref - dc_l_ref
        pos_span = fin_sk & (hl_span > 1e-9)
        if bool(np.any(pos_span)):
            exp_k = 100.0 * (c[pos_span] - dc_l_ref[pos_span]) / hl_span[pos_span]
            _assert_array_close_nan(st_k_got[pos_span], exp_k, rtol=1e-9, atol=1e-9)
        d_num = pd.Series(c - dc_l_ref).rolling(3).sum().to_numpy()
        d_den = pd.Series(hl_span).rolling(3).sum().to_numpy()
        pos_d = fin_sk & np.isfinite(d_den) & (d_den > 1e-9)
        if bool(np.any(pos_d)):
            _assert_array_close_nan(
                st_d_got[pos_d], 100.0 * d_num[pos_d] / d_den[pos_d], rtol=1e-9, atol=1e-9
            )

    # Rolling stats & beta
    c_list = c.tolist()
    _assert_array_close_nan(
        w["ret_s"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.RET, 2)
    )
    _assert_array_close_nan(
        w["ret_l"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.RET, 2, log=True)
    )
    _assert_array_close_nan(
        w["rvol"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.RET_VOL, period)
    )
    _assert_array_close_nan(
        w["sd1"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.STD, period, ddof=1)
    )
    _assert_array_close_nan(
        w["sd0"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.STD, period, ddof=0)
    )
    _assert_array_close_nan(
        w["med"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.MEDIAN, period)
    )
    _assert_array_close_nan(
        w["sm"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.SUM, period)
    )
    _assert_array_close_nan(
        w["zs"].to_numpy(),
        _ref_streaming_stat(c_list, StreamingStatOp.ZSCORE, period),
        rtol=1e-8,
        atol=1e-8,
    )
    _assert_array_close_nan(
        w["rmin"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.MIN, period)
    )
    _assert_array_close_nan(
        w["rmax"].to_numpy(), _ref_streaming_stat(c_list, StreamingStatOp.MAX, period)
    )
    _assert_array_close_nan(
        w["beta_v"].to_numpy(),
        _ref_rolling_beta(c_list, aux.tolist(), period),
        rtol=1e-7,
        atol=1e-7,
    )

    # Masked rolling statistics with NaN aux stream
    m_arr = c > df["open"].to_numpy()
    _assert_array_close_nan(w["m_mean"].to_numpy(), _ref_masked_stat(aux, m_arr, "mean", 2))
    _assert_array_close_nan(w["m_sum"].to_numpy(), _ref_masked_stat(aux, m_arr, "sum", 2))
    _assert_array_close_nan(w["m_std"].to_numpy(), _ref_masked_stat(aux, m_arr, "std", 2, ddof=1))
    _assert_array_close_nan(w["m_max"].to_numpy(), _ref_masked_stat(aux, m_arr, "max", 2))
    _assert_array_close_nan(w["m_min"].to_numpy(), _ref_masked_stat(aux, m_arr, "min", 2))


@settings(max_examples=10, deadline=None)
@given(
    df=_quantized_ohlcv_df(min_bars=12, max_bars=28, step_minutes=60, include_aux=True),
    cd_bars=st.integers(min_value=1, max_value=5),
    lag_k=st.integers(min_value=1, max_value=4),
)
def test_prop_end_to_end_expr_operators_differential_vs_numpy(
    df: pl.DataFrame,
    cd_bars: int,
    lag_k: int,
) -> None:
    o = df["open"].to_numpy()
    c = df["close"].to_numpy()
    aux = df["aux_x"].to_numpy()

    s_aux = stream("aux_x")
    enter_cond = c > o
    exit_cond = c < o
    enter_expr = close > open_
    exit_expr = close < open_

    strat = (
        nt.Strategy("expr_diff")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            arith=((close - open_) * 2.0 + 1.5) / (open_ + 0.5),
            div_zero=close / (close - close),
            pow_nan_base=s_aux**0.0,
            pow_nan_exp=1.0**s_aux,
            neg_abs=(-s_aux).abs(),
            log_aux=s_aux.log(),
            clipped=s_aux.clip(-10.0, 10.0),
            lag_c=close.lag(lag_k),
            lag_b=enter_expr.lag(lag_k),
            x_up=close.crosses_above(open_),
            x_dn=close.crosses_below(open_),
            h_exit=hold(enter=enter_expr, exit=exit_expr, on_conflict="exit"),
            h_enter=hold(enter=enter_expr, exit=enter_expr, on_conflict="enter"),
            h_conflict_exit=hold(enter=enter_expr, exit=enter_expr, on_conflict="exit"),
            cd_sig=cooldown(enter_expr, cd_bars),
            logic_all=all_of(enter_expr, not_(exit_expr)),
            logic_any=any_of(enter_expr, exit_expr),
            as_flt=enter_expr.as_float(),
            pw=when(enter_expr, close).when(exit_expr, -close).otherwise(0.0),
            nan_cmp=s_aux > 0.0,
            nan_ne=s_aux != s_aux,
        )
    )
    w = nt.run(strat, data=df, timeframe="1h", symbol="BTCUSDT").watched()

    _assert_array_close_nan(w["arith"].to_numpy(), ((c - o) * 2.0 + 1.5) / (o + 0.5))
    assert bool(np.all(np.isnan(w["div_zero"].to_numpy())))
    # Warmup / NaN safety on POW: NaN ** 0.0 and 1.0 ** NaN must remain NaN
    exp_pow = np.where(np.isfinite(aux), 1.0, np.nan)
    _assert_array_close_nan(w["pow_nan_base"].to_numpy(), exp_pow)
    _assert_array_close_nan(w["pow_nan_exp"].to_numpy(), exp_pow)
    _assert_array_close_nan(w["neg_abs"].to_numpy(), np.abs(-aux))
    with np.errstate(divide="ignore", invalid="ignore"):
        exp_log = np.where(np.isfinite(aux) & (aux > 0.0), np.log(aux), np.nan)
    _assert_array_close_nan(w["log_aux"].to_numpy(), exp_log)
    _assert_array_close_nan(w["clipped"].to_numpy(), np.clip(aux, -10.0, 10.0))

    # Lag
    exp_lag_c = np.concatenate((np.full(lag_k, np.nan), c[:-lag_k]))
    exp_lag_b = np.concatenate((np.zeros(lag_k, dtype=np.bool_), enter_cond[:-lag_k]))
    _assert_array_close_nan(w["lag_c"].to_numpy(), exp_lag_c)
    np.testing.assert_array_equal(w["lag_b"].to_numpy(), exp_lag_b)

    # Crosses, hold, cooldown, logical, piecewise, NaN comparisons
    np.testing.assert_array_equal(w["x_up"].to_numpy(), _ref_cross(c, o, "above"))
    np.testing.assert_array_equal(w["x_dn"].to_numpy(), _ref_cross(c, o, "below"))
    np.testing.assert_array_equal(
        w["h_exit"].to_numpy(), _ref_hold(enter_cond, exit_cond, on_conflict="exit")
    )
    np.testing.assert_array_equal(
        w["h_enter"].to_numpy(), _ref_hold(enter_cond, enter_cond, on_conflict="enter")
    )
    np.testing.assert_array_equal(
        w["h_conflict_exit"].to_numpy(), _ref_hold(enter_cond, enter_cond, on_conflict="exit")
    )
    np.testing.assert_array_equal(w["cd_sig"].to_numpy(), _ref_cooldown(enter_cond, cd_bars))
    np.testing.assert_array_equal(w["logic_all"].to_numpy(), enter_cond & (~exit_cond))
    np.testing.assert_array_equal(w["logic_any"].to_numpy(), enter_cond | exit_cond)
    _assert_array_close_nan(w["as_flt"].to_numpy(), enter_cond.astype(np.float64))
    exp_pw = np.where(enter_cond, c, np.where(exit_cond, -c, 0.0))
    _assert_array_close_nan(w["pw"].to_numpy(), exp_pw)
    np.testing.assert_array_equal(w["nan_cmp"].to_numpy(), np.isfinite(aux) & (aux > 0.0))
    # NaN != NaN is False in naughty DSL (non-finite equality/inequality guard)
    np.testing.assert_array_equal(w["nan_ne"].to_numpy(), np.zeros(c.shape[0], dtype=np.bool_))


# ---------------------------------------------------------------------------
# 3. Hypothesis Strict Causal / No-Lookahead Property Tests
# ---------------------------------------------------------------------------


@settings(max_examples=8, deadline=None)
@given(
    df_btc=_quantized_ohlcv_df(min_bars=24, max_bars=32, step_minutes=60, include_aux=True),
    df_eth=_quantized_ohlcv_df(min_bars=24, max_bars=32, step_minutes=60, include_aux=True),
    cut_frac=st.floats(min_value=0.25, max_value=0.75),
)
def test_prop_strict_no_lookahead_under_future_bar_mutation(
    df_btc: pl.DataFrame,
    df_eth: pl.DataFrame,
    cut_frac: float,
) -> None:
    """Mutating bars T+1..end must NEVER alter any TA/Expr/MTF/CS output at 0..T."""
    n = min(df_btc.height, df_eth.height)
    df_btc = df_btc.head(n)
    df_eth = df_eth.head(n)
    # Align timestamps identically across both symbols
    df_eth = df_eth.with_columns(df_btc["timestamp"])
    cut = max(1, min(n - 2, int(n * cut_frac)))

    @indicator(window=8, min_periods=2)
    def expand_mean(x: np.ndarray) -> float:
        return float(np.mean(x))

    bb = bbands(5, 2.0)
    mc = macd(2, 5, 3)
    dc = donchian(4)
    kc = keltner(5, 1.5, atr_period=3)
    sr = session_range("UTC", "02:00", "10:00")
    s_aux = stream("aux_x")

    watch_exprs: dict[str, Any] = {
        "sma5": sma(5),
        "ema5": ema(5),
        "rma5": rma(5),
        "wma5": wma(5),
        "dema5": dema(5),
        "hma5": hma(5),
        "kama5": kama(close, 5, 2, 10),
        "vwma5": vwma(5),
        "ewma5": ewma(close, alpha=0.3, min_periods=2),
        "rsi5": rsi(5),
        "atr5": atr(5),
        "adx5": adx(4),
        "bb_u": bb.upper,
        "bb_pb": bb.pct_b,
        "mc_h": mc.hist,
        "dc_m": dc.middle,
        "kc_u": kc.upper,
        "ret3": ret(3),
        "rvol5": ret_vol(5),
        "std5": std(5),
        "med5": median(5),
        "zs5": zscore(5),
        "beta5": rolling_beta(close, close["BTC"], 5),
        "udf_mp": expand_mean(close),
        "masked_m": masked_mean(s_aux, close > 0.0, 2),
        "lag2": close.lag(2),
        "x_up": close.crosses_above(open_),
        "hold_s": hold(enter=close > open_, exit=close < open_),
        "cd3": cooldown(close > open_, 3),
        "vw": value_when(close, close > open_, reset=close < open_),
        "sr_h": sr.high,
        "htf_sma": sma(3).tf("4h"),
        "cs_rk": close.cs.rank(),
        "cs_zs": close.cs.zscore(),
        "cs_mean": close.cs.mean(),
        "cs_neu": close.cs.neutralize(volume, gross=1.0, max_abs=0.6),
    }

    strat = nt.Strategy("no_lookahead").long(enter=close < 0.0).size(qty=1.0).watch(**watch_exprs)

    def _mutate_tail(frame: pl.DataFrame, factor: float) -> pl.DataFrame:
        head = frame.head(cut + 1)
        tail = frame.slice(cut + 1).with_columns(
            (pl.col("open") * factor + 777.0).round(2),
            (pl.col("high") * factor + 999.0).round(2),
            (pl.col("low") * factor + 111.0).round(2),
            (pl.col("close") * factor + 555.0).round(2),
            (pl.col("volume") * 9.0 + 1.0).round(2),
            pl.lit(math.nan).cast(pl.Float64).alias("aux_x"),
        )
        return pl.concat([head, tail])

    w_orig = nt.run(strat, data={"BTC": df_btc, "ETH": df_eth}, timeframe="1h").watched()
    w_mut = nt.run(
        strat,
        data={"BTC": _mutate_tail(df_btc, 3.0), "ETH": _mutate_tail(df_eth, 0.25)},
        timeframe="1h",
    ).watched()

    for sym in ("BTC", "ETH"):
        orig_sub = w_orig.filter(pl.col("symbol") == sym).head(cut + 1)
        mut_sub = w_mut.filter(pl.col("symbol") == sym).head(cut + 1)
        for col in watch_exprs:
            _assert_exact_with_nan(orig_sub[col].to_numpy(), mut_sub[col].to_numpy())


# ---------------------------------------------------------------------------
# 4. Behavioral TA Multi-Output Scoping, Overloads & 3-Way Parity Contracts
# ---------------------------------------------------------------------------


def test_ta_call_overloads_aliases_ewma_decay_and_bbands_pct_b_scoping() -> None:
    """Verify public builder overloads, aliases, EWMA decay conversions, and BBands %B scoping."""
    # All BBands call forms produce structurally identical outputs
    bb_forms = (
        bbands(14, 2.5),
        bbands(14, k=2.5),
        bbands(close, 14, 2.5),
        bbands(close, 14, k=2.5),
        bbands(close, period=14, k=2.5),
        bbands(source=close, period=14, k=2.5),
        close.bbands(14, 2.5),
    )
    for other in bb_forms[1:]:
        assert bb_forms[0].upper.structural_eq(other.upper)
        assert bb_forms[0].mid.structural_eq(other.middle)

    assert compute_bbands_width(110.0, 100.0, 90.0) == pytest.approx(0.20)
    assert math.isnan(compute_bbands_width(10.0, 0.0, -10.0))
    assert math.isnan(compute_bbands_width(math.nan, 100.0, 90.0))
    assert math.isnan(compute_bbands_width(math.inf, 100.0, 90.0))

    # Aliases & EWMA decay parameter equivalence (alpha=0.2 <=> span=9 <=> com=4)
    assert lowest(low, 10).structural_eq(rolling_min(low, 10))
    assert highest(high, 10).structural_eq(rolling_max(high, 10))
    assert ewma(alpha=0.2, min_periods=3).structural_eq(close.ewma(span=9.0, min_periods=3))
    assert ewma(alpha=0.2, min_periods=3).structural_eq(ewma(close, com=4.0, min_periods=3))
    assert ewma(close, halflife=1.0).alpha == pytest.approx(0.5)

    # VWMA single-symbol vs multi-symbol binding
    assert close["BTC"].vwma(5).referenced_symbols() == frozenset({"BTC"})
    assert not close["BTC"].vwma(5).has_unbound_leaves()
    assert (close["BTC"] + close["ETH"]).vwma(5).has_unbound_leaves()

    # BBands %B preserves custom source (volume) across .tf("1h") and .on("ETH") numerically
    n_bars = 40
    ts = [_T0 + timedelta(minutes=15 * (i + 1)) for i in range(n_bars)]
    btc_vol = [1000.0 + 150.0 * (i % 7) + 40.0 * (i // 4) for i in range(n_bars)]
    eth_vol = [2500.0 + 220.0 * ((i + 3) % 5) + 80.0 * (i // 4) for i in range(n_bars)]
    btc_c = [100.0 + 0.1 * i for i in range(n_bars)]
    eth_c = [50.0 + 0.05 * i for i in range(n_bars)]

    def _df(c_vals: list[float], v_vals: list[float]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": ts,
                "open": c_vals,
                "high": [x + 1.0 for x in c_vals],
                "low": [x - 1.0 for x in c_vals],
                "close": c_vals,
                "volume": v_vals,
            }
        )

    bb_v_1h = bbands(volume, 3).tf("1h")
    bb_eth_on_tf = bbands(volume, 3).on("ETH").tf("1h")
    bb_eth_tf_on = bbands(volume, 3).tf("1h").on("ETH")
    assert bb_eth_on_tf.pct_b.structural_eq(bb_eth_tf_on.pct_b)

    strat = (
        nt.Strategy("bb_pct_b_num")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(
            v1h=volume.tf("1h"),
            u1h=bb_v_1h.upper,
            l1h=bb_v_1h.lower,
            pb1h=bb_v_1h.pct_b,
            ev1h=volume["ETH"].tf("1h"),
            eu1h=bb_eth_on_tf.upper,
            el1h=bb_eth_on_tf.lower,
            pb_on_tf=bb_eth_on_tf.pct_b,
            pb_tf_on=bb_eth_tf_on.pct_b,
        )
    )
    w = (
        nt.run(
            strat, data={"BTC": _df(btc_c, btc_vol), "ETH": _df(eth_c, eth_vol)}, timeframe="15m"
        )
        .watched()
        .filter(pl.col("symbol") == "BTC")
    )
    exp_1h = (w["v1h"].to_numpy() - w["l1h"].to_numpy()) / (
        w["u1h"].to_numpy() - w["l1h"].to_numpy()
    )
    exp_eth_1h = (w["ev1h"].to_numpy() - w["el1h"].to_numpy()) / (
        w["eu1h"].to_numpy() - w["el1h"].to_numpy()
    )
    assert int(np.sum(np.isfinite(exp_1h))) > 0
    _assert_array_close_nan(w["pb1h"].to_numpy(), exp_1h, rtol=1e-12, atol=1e-12)
    _assert_array_close_nan(w["pb_on_tf"].to_numpy(), exp_eth_1h, rtol=1e-12, atol=1e-12)
    _assert_array_close_nan(w["pb_tf_on"].to_numpy(), exp_eth_1h, rtol=1e-12, atol=1e-12)
    # Must NOT fall back to close
    bad_close_pb = (np.asarray(btc_c) - w["l1h"].to_numpy()) / (
        w["u1h"].to_numpy() - w["l1h"].to_numpy()
    )
    fin = np.isfinite(exp_1h)
    assert not np.allclose(w["pb1h"].to_numpy()[fin], bad_close_pb[fin])


def test_ta_cooldown_min_periods_and_pow_nan_3way_verify_parity() -> None:
    """Verify exact 3-way batch/streaming/checkpoint parity across TA, UDF min_periods, cooldown."""
    n_bars = 55
    ts = [_T0 + timedelta(hours=i + 1) for i in range(n_bars)]

    def _make(seed: int) -> pl.DataFrame:
        r = np.random.default_rng(seed)
        c = np.round(100.0 + np.cumsum(r.normal(0.05, 1.2, n_bars)), 2)
        h = np.round(c + r.uniform(0.3, 1.8, n_bars), 2)
        lo = np.round(np.maximum(1.0, c - r.uniform(0.3, 1.8, n_bars)), 2)
        v = np.round(r.uniform(50.0, 400.0, n_bars), 2)
        return pl.DataFrame(
            {"timestamp": ts, "open": c, "high": h, "low": lo, "close": c, "volume": v}
        )

    @indicator(window=20, min_periods=4)
    def expanding_wma(x: np.ndarray) -> float:
        w = np.arange(1, x.shape[0] + 1, dtype=np.float64)
        return float(np.dot(w, x) / np.sum(w))

    bb_s0 = bbands(close, 5, 2.0, ddof=0, ma="sma")
    bb_e1 = bbands(close, 5, 1.5, ddof=1, ma="ema")
    kc_split = keltner(8, 1.5, atr_period=4)
    dc = donchian(6)
    mc = macd(3, 7, 3)
    st_osc = stoch(6, 3)
    cd_enter = (close > sma(5)).cooldown(4)

    strat = (
        nt.Strategy("ta_3way_parity")
        .long(enter=cd_enter, exit=close < sma(5))
        .size(pct_equity=0.25)
        .watch(
            bb_s0_w=bb_s0.width,
            bb_e1_u=bb_e1.upper,
            kc_u=kc_split.upper,
            dc_m=dc.middle,
            mc_h=mc.hist,
            st_k=st_osc.k,
            adx5=adx(5),
            dema5=dema(5),
            hma5=hma(5),
            kama5=kama(close, 5, 2, 12),
            vwma5=vwma(5),
            pow_nan_b=sma(6) ** 0.0,
            pow_nan_e=1.0 ** sma(6),
            udf_mp=expanding_wma(close),
            cd_flag=cd_enter,
        )
    )
    report = nt.verify_parity(
        strat,
        data={"BTC": _make(11), "ETH": _make(22)},
        timeframe="1h",
        warmup_bars=12,
        restart_bar=30,
        capital=100_000.0,
    )
    assert report.passed, report.summary()
    assert report.max_abs_diff <= 1e-12 and report.mismatches == ()


def test_bbands_pct_b_flat_plateau_after_trend_emits_nan() -> None:
    """Flat plateau [341.88, 341.88, 341.88] after trend has exact zero bandwidth and NaN %B."""
    closes = [round(281.88 + 4.0 * i, 2) for i in range(16)] + [341.88, 341.88]
    ts = [_T0 + timedelta(hours=i + 1) for i in range(len(closes))]
    df = pl.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1.0] * len(closes),
        }
    )
    bb = bbands(close, 3, 2.0, ddof=1, ma="sma")
    w = nt.run(
        nt.Strategy("bb_flat_bug")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(u=bb.upper, m=bb.mid, lo=bb.lower, w=bb.width, pb=bb.pct_b),
        data=df,
        timeframe="1h",
    ).watched()
    assert float(w["u"][-1]) == 341.88
    assert float(w["m"][-1]) == 341.88
    assert float(w["lo"][-1]) == 341.88
    assert float(w["w"][-1]) == 0.0
    assert math.isnan(float(w["pb"][-1]))

    # Pure-constant EMA BBands emits exact zero-spread bands & NaN %B (no ~1 ULP drift),
    # whereas post-trend EMA plateau preserves asymptotic exponential decay.
    const_ema = [6823.52] * 18
    ts_e = [_T0 + timedelta(hours=i + 1) for i in range(len(const_ema))]
    df_const = pl.DataFrame(
        {
            "timestamp": ts_e,
            "open": const_ema,
            "high": const_ema,
            "low": const_ema,
            "close": const_ema,
            "volume": [1.0] * len(const_ema),
        }
    )
    bb_e = bbands(close, 12, 2.0, ddof=1, ma="ema")
    w_e = nt.run(
        nt.Strategy("bb_ema_const")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(u=bb_e.upper, m=bb_e.mid, lo=bb_e.lower, w=bb_e.width, pb=bb_e.pct_b),
        data=df_const,
        timeframe="1h",
    ).watched()
    assert float(w_e["u"][-1]) == 6823.52
    assert float(w_e["m"][-1]) == 6823.52
    assert float(w_e["lo"][-1]) == 6823.52
    assert float(w_e["w"][-1]) == 0.0
    assert math.isnan(float(w_e["pb"][-1]))

    trend_ema = [6900.0] + [6823.52] * 17
    df_decay = df_const.with_columns(
        pl.Series("open", trend_ema),
        pl.Series("high", trend_ema),
        pl.Series("low", trend_ema),
        pl.Series("close", trend_ema),
    )
    w_decay = nt.run(
        nt.Strategy("bb_ema_decay")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(u=bb_e.upper, lo=bb_e.lower),
        data=df_decay,
        timeframe="1h",
    ).watched()
    assert float(w_decay["u"][-1]) > float(w_decay["lo"][-1])
