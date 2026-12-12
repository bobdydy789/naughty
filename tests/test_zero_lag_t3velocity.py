"""Independent audit tests for the Zero-Lag MA + T3 Velocity port.

This module contains a pure-Python (NumPy) reference implementation of the
Pine logic described in ``research/zero_lag_t3velocity/BRIEF.md`` plus
integration tests that run the naughty strategy built by
``strategies/zero_lag_t3velocity.py`` on a deterministic synthetic series
and compare its watched indicators against that reference.

Reference seeding choices (documented tolerance)
------------------------------------------------
* EMA is SMA-seeded: the first finite value is the mean of the first
  ``period`` finite inputs, then the usual ``alpha = 2 / (period + 1)``
  recursion.  This matches both TradingView-style EMA seeding and
  naughty's SMA-seeded ``ema`` (see the differential tests in
  ``tests/test_props_ta_expr_differential.py``).
* Wilder ATR is the corresponding RMA: SMA seed over the first ``period``
  true ranges, then ``alpha = 1 / period`` recursion.
* Crossovers use ``prev <= level_prev and now > level_now`` (and the
  mirror image for crosses below).
* Volatility is a full-window rolling maximum, so it is NaN until 210
  finite ATR(70) values exist (bar index 278 on gap-free data).

Agreement with naughty is asserted after bar 300.  That cut removes any
residual seed-convention difference: an EMA(70) seed discrepancy decays
by ``(1 - 2/71) ** 197 ~= 0.004`` between bars 103 and 300, and a Wilder
ATR(70) discrepancy by ``(1 - 1/70) ** 231 ~= 0.036``.  Numeric
agreement is therefore allowed a loose 1-2% median tolerance (wrong
periods/windows produce far larger deviations), while the Pine bull
entry is allowed 20% disagreement after bar 300 in each direction.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.ta import close

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATEGY_PATH = REPO_ROOT / "strategies" / "zero_lag_t3velocity.py"
SYMBOL = "BTCUSDT"
TIMEFRAME = "15m"
N_BARS = 1200
AGREE_FROM = 300
WARMUP_GUARD = 210
ZLEMA_LEN = 70
ZLEMA_MULT = 1.2
T3_LEN = 10
T3_V = 0.7
VEL_LAG = 1


# ---------------------------------------------------------------------------
# Pure-Python Pine reference (causal; NumPy only)
# ---------------------------------------------------------------------------
def _first_finite(values: np.ndarray) -> int | None:
    finite = np.flatnonzero(np.isfinite(values))
    return int(finite[0]) if finite.size else None


def _ema_sma_seeded(values: Sequence[float] | np.ndarray, period: int) -> np.ndarray:
    """SMA-seeded EMA: NaN until ``period`` finite inputs exist."""
    x = np.asarray(values, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    start = _first_finite(x)
    if start is None or start + period > x.size:
        return out
    seed = x[start : start + period]
    if not np.all(np.isfinite(seed)):
        return out
    alpha = 2.0 / (period + 1.0)
    out[start + period - 1] = float(np.mean(seed))
    for i in range(start + period, x.size):
        if np.isfinite(x[i]) and np.isfinite(out[i - 1]):
            out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rma_sma_seeded(values: Sequence[float] | np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA with an SMA seed (``alpha = 1 / period``)."""
    x = np.asarray(values, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    start = _first_finite(x)
    if start is None or start + period > x.size:
        return out
    seed = x[start : start + period]
    if not np.all(np.isfinite(seed)):
        return out
    alpha = 1.0 / period
    out[start + period - 1] = float(np.mean(seed))
    for i in range(start + period, x.size):
        if np.isfinite(x[i]) and np.isfinite(out[i - 1]):
            out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    """Full-window rolling maximum; NaN until ``window`` finite inputs exist."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for i in range(window - 1, values.size):
        segment = values[i - window + 1 : i + 1]
        if np.all(np.isfinite(segment)):
            out[i] = float(np.max(segment))
    return out


def _crosses_above(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(a.shape, dtype=bool)
    for i in range(1, a.size):
        a_ok = np.isfinite(a[i]) and np.isfinite(a[i - 1])
        b_ok = np.isfinite(b[i]) and np.isfinite(b[i - 1])
        if a_ok and b_ok:
            out[i] = bool(a[i - 1] <= b[i - 1] and a[i] > b[i])
    return out


def _crosses_below(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(a.shape, dtype=bool)
    for i in range(1, a.size):
        a_ok = np.isfinite(a[i]) and np.isfinite(a[i - 1])
        b_ok = np.isfinite(b[i]) and np.isfinite(b[i - 1])
        if a_ok and b_ok:
            out[i] = bool(a[i - 1] >= b[i - 1] and a[i] < b[i])
    return out


def _hold_latch(enter: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Pine ``var`` latch: enter wins on a (practically impossible) tie."""
    out = np.zeros(enter.shape, dtype=bool)
    state = False
    for i in range(enter.size):
        if enter[i]:
            state = True
        elif exit_[i]:
            state = False
        out[i] = state
    return out


def t3_coefficients(v: float = T3_V) -> tuple[float, float, float, float]:
    """Tillson T3 coefficients for volume factor ``v``; they sum to 1."""
    v2 = v * v
    v3 = v2 * v
    c1 = -v3
    c2 = 3.0 * v2 + 3.0 * v3
    c3 = -6.0 * v2 - 3.0 * v - 3.0 * v3
    c4 = 1.0 + 3.0 * v + v3 + 3.0 * v2
    return (c1, c2, c3, c4)


def _t3(source: np.ndarray, length: int, v: float) -> np.ndarray:
    """Tillson T3: six nested EMAs combined ``c1*e6 + c2*e5 + c3*e4 + c4*e3``."""
    e1 = _ema_sma_seeded(source, length)
    e2 = _ema_sma_seeded(e1, length)
    e3 = _ema_sma_seeded(e2, length)
    e4 = _ema_sma_seeded(e3, length)
    e5 = _ema_sma_seeded(e4, length)
    e6 = _ema_sma_seeded(e5, length)
    c1, c2, c3, c4 = t3_coefficients(v)
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def pine_reference(
    high: np.ndarray,
    low: np.ndarray,
    close_arr: np.ndarray,
    *,
    length: int = ZLEMA_LEN,
    mult: float = ZLEMA_MULT,
    t3_length: int = T3_LEN,
    t3_v: float = T3_V,
    velocity_lag: int = VEL_LAG,
) -> dict[str, np.ndarray]:
    """Causal Pine reference for zlema / volatility / trend latch / T3.

    Every output at bar ``t`` depends only on bars ``<= t`` (asserted by
    the prefix-invariance test below).
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close_arr = np.asarray(close_arr, dtype=np.float64)
    n = close_arr.size
    lag = (length - 1) // 2

    close_lagged = np.full(n, np.nan, dtype=np.float64)
    if lag:
        close_lagged[lag:] = close_arr[:-lag]
    else:
        close_lagged[:] = close_arr
    zlema = _ema_sma_seeded(close_arr + (close_arr - close_lagged), length)

    true_range = np.empty(n, dtype=np.float64)
    true_range[0] = high[0] - low[0]
    true_range[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close_arr[:-1]), np.abs(low[1:] - close_arr[:-1])),
    )
    atr_wilder = _rma_sma_seeded(true_range, length)
    volatility = _rolling_max(atr_wilder, 3 * length) * mult
    upper = zlema + volatility
    lower = zlema - volatility

    cross_up_band = _crosses_above(close_arr, upper)
    cross_down_band = _crosses_below(close_arr, lower)
    bull_latch = _hold_latch(cross_up_band, cross_down_band)
    bear_latch = _hold_latch(cross_down_band, cross_up_band)
    trend = np.where(bull_latch, 1, np.where(bear_latch, -1, 0)).astype(np.int64)

    cross_up_zlema = _crosses_above(close_arr, zlema)
    cross_down_zlema = _crosses_below(close_arr, zlema)
    pine_bull = np.zeros(n, dtype=bool)
    pine_bear = np.zeros(n, dtype=bool)
    pine_bull[1:] = cross_up_zlema[1:] & bull_latch[1:] & bull_latch[:-1]
    pine_bear[1:] = cross_down_zlema[1:] & bear_latch[1:] & bear_latch[:-1]

    t3 = _t3(close_arr, t3_length, t3_v)
    velocity = np.full(n, np.nan, dtype=np.float64)
    if velocity_lag:
        velocity[velocity_lag:] = t3[velocity_lag:] - t3[:-velocity_lag]
    else:
        velocity[:] = 0.0

    return {
        "zlema": zlema,
        "atr_wilder": atr_wilder,
        "atr14": _rma_sma_seeded(true_range, 14),
        "volatility": volatility,
        "upper": upper,
        "lower": lower,
        "bull_latch": bull_latch,
        "bear_latch": bear_latch,
        "trend": trend,
        "pine_bull_entry": pine_bull,
        "pine_bear_entry": pine_bear,
        "t3": t3,
        "t3_velocity": velocity,
    }


# ---------------------------------------------------------------------------
# Synthetic data (deterministic drift random walk; BTCUSDT 15m shape)
# ---------------------------------------------------------------------------
def synthetic_ohlcv(
    n: int = N_BARS,
    *,
    seed: int = 7,
    drift: float = 15.0,
    vol: float = 60.0,
    start_price: float = 50_000.0,
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    increments = rng.normal(drift, vol, n)
    close_arr = np.empty(n, dtype=np.float64)
    close_arr[0] = start_price
    for i in range(1, n):
        close_arr[i] = close_arr[i - 1] + increments[i]
    open_arr = np.empty(n, dtype=np.float64)
    open_arr[0] = close_arr[0]
    open_arr[1:] = close_arr[:-1]
    high = np.maximum(open_arr, close_arr) + np.abs(rng.normal(0.0, 0.3 * vol, n)) + 10.0
    low = np.minimum(open_arr, close_arr) - np.abs(rng.normal(0.0, 0.3 * vol, n)) - 10.0
    volume = rng.uniform(10.0, 100.0, n)
    start_ns = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1_000_000_000)
    step_ns = int(timedelta(minutes=15).total_seconds() * 1_000_000_000)
    ts_event = start_ns + step_ns * (np.arange(n, dtype=np.int64) + 1)
    frame = pl.DataFrame(
        {
            "ts_event": ts_event,
            "open": open_arr,
            "high": high,
            "low": low,
            "close": close_arr,
            "volume": volume,
        }
    )
    arrays = {
        "open": open_arr,
        "high": high,
        "low": low,
        "close": close_arr,
        "volume": volume,
        "ts_event": ts_event,
    }
    return frame, arrays


# ---------------------------------------------------------------------------
# Strategy module loading / expression introspection
# ---------------------------------------------------------------------------
def _load_strategy_module() -> Any:
    if not STRATEGY_PATH.exists():
        pytest.fail(
            f"strategy module not found at {STRATEGY_PATH} "
            "(Agent A file must land before these audit tests can run)",
            pytrace=False,
        )
    spec = importlib.util.spec_from_file_location("zero_lag_t3velocity_audit", STRATEGY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def strategy_module() -> Any:
    return _load_strategy_module()


@pytest.fixture(scope="module")
def built_strategy(strategy_module: Any) -> Any:
    return strategy_module.build_strategy()


def _walk_expr(expr: Any, seen: set[int] | None = None) -> Iterator[Any]:
    if seen is None:
        seen = set()
    if id(expr) in seen:
        return
    seen.add(id(expr))
    yield expr
    children: list[Any] = []
    children_fn = getattr(expr, "children", None)
    if callable(children_fn):
        try:
            children = list(children_fn())
        except Exception:
            children = []
    if not children:
        for attr in ("source", "operand", "left", "right", "high", "low", "close"):
            child = getattr(expr, attr, None)
            if isinstance(child, nt.Expr):
                children.append(child)
    for child in children:
        yield from _walk_expr(child, seen)


def _expressions_from_plan(plan: Any) -> list[Any]:
    exprs: list[Any] = []
    for slot in plan.slots:
        exprs.extend(_walk_expr(slot.expr))
    return exprs


def _find_exprs(exprs: Sequence[Any], type_name: str) -> list[Any]:
    return [e for e in exprs if type(e).__name__ == type_name]


def _call_helper(fn: Any, **kwargs: Any) -> Any:
    """Call a DSL helper adapting to its parameter names (brief API first)."""
    params = list(inspect.signature(fn).parameters)
    args: list[Any] = []
    for name in params:
        if name in kwargs:
            args.append(kwargs[name])
        elif name in {"close_expr", "source", "src", "expr"}:
            args.append(kwargs["close"])
        elif name in {"length", "len_", "n", "period"}:
            args.append(kwargs["length"])
        elif name in {"mult", "multiplier"}:
            args.append(kwargs["mult"])
        elif name in {"v", "volume_factor"}:
            args.append(kwargs["v"])
    return fn(*args)


def _literal_values(exprs: Sequence[Any]) -> list[float]:
    values: list[float] = []
    for expr in exprs:
        if type(expr).__name__ != "LiteralExpr":
            continue
        value = getattr(expr, "value", None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def _watched_column(frame: pl.DataFrame, concepts: Sequence[Sequence[str]]) -> str:
    """Find a watched column by trying concept token sets in order."""
    columns = {name.lower(): name for name in frame.columns}
    for tokens in concepts:
        for lowered, original in columns.items():
            if all(token in lowered for token in tokens):
                return original
    pytest.fail(
        f"no watched column matching any of {concepts} in {frame.columns}",
        pytrace=False,
    )
    raise AssertionError("unreachable")  # pragma: no cover


def _as_float_array(series: pl.Series) -> np.ndarray:
    if series.dtype == pl.Boolean:
        return series.fill_null(False).to_numpy().astype(np.float64)
    return series.to_numpy().astype(np.float64)


def _bool_from_watched(series: pl.Series) -> np.ndarray:
    values = _as_float_array(series)
    return np.where(np.isfinite(values), values, 0.0) > 0.5


# ---------------------------------------------------------------------------
# Pure-reference tests
# ---------------------------------------------------------------------------
def test_tillson_coefficients_at_v_0_7_sum_to_one() -> None:
    c1, c2, c3, c4 = t3_coefficients(0.7)
    assert (c1, c2, c3, c4) == pytest.approx((-0.343, 2.499, -6.069, 4.913), abs=1e-12)
    assert c1 + c2 + c3 + c4 == pytest.approx(1.0, abs=1e-12)
    for v in (0.0, 0.3, 0.5, 1.0):
        assert sum(t3_coefficients(v)) == pytest.approx(1.0, abs=1e-12)


def test_reference_first_valid_bars_and_velocity_fraction() -> None:
    _, arrays = synthetic_ohlcv()
    ref = pine_reference(arrays["high"], arrays["low"], arrays["close"])
    # zlema: lag 34 NaNs, then EMA(70) needs 70 finite raws -> index 103.
    assert int(np.flatnonzero(np.isfinite(ref["zlema"]))[0]) == 103
    # ATR(70) first finite at 69; rolling max over 210 -> first vol at 278.
    assert int(np.flatnonzero(np.isfinite(ref["atr_wilder"]))[0]) == 69
    assert int(np.flatnonzero(np.isfinite(ref["volatility"]))[0]) == 278
    # T3: six SMA-seeded EMA(10) stages -> first finite at 54, velocity at 55.
    assert int(np.flatnonzero(np.isfinite(ref["t3"]))[0]) == 54
    assert int(np.flatnonzero(np.isfinite(ref["t3_velocity"]))[0]) == 55
    pine_idx = np.flatnonzero(ref["pine_bull_entry"])
    assert pine_idx.size >= 3
    assert int(pine_idx[0]) >= 278
    velocity = ref["t3_velocity"][AGREE_FROM:]
    fraction_positive = float(np.mean(velocity[np.isfinite(velocity)] > 0))
    assert 0.2 <= fraction_positive <= 0.8


def test_reference_is_causal_prefix_invariant() -> None:
    _, arrays = synthetic_ohlcv()
    full = pine_reference(arrays["high"], arrays["low"], arrays["close"])
    cut = 700
    prefix = pine_reference(arrays["high"][:cut], arrays["low"][:cut], arrays["close"][:cut])
    for key in ("zlema", "volatility", "t3", "t3_velocity", "atr_wilder"):
        np.testing.assert_allclose(prefix[key], full[key][:cut], rtol=0, atol=0, equal_nan=True)
    for key in ("bull_latch", "bear_latch", "pine_bull_entry", "pine_bear_entry"):
        np.testing.assert_array_equal(prefix[key], full[key][:cut])
    np.testing.assert_array_equal(prefix["trend"], full["trend"][:cut])


def test_reference_pine_bull_requires_bullish_latch_at_t_and_t_minus_1() -> None:
    _, arrays = synthetic_ohlcv()
    ref = pine_reference(arrays["high"], arrays["low"], arrays["close"])
    idx = np.flatnonzero(ref["pine_bull_entry"])
    assert idx.size >= 3
    assert np.all(ref["bull_latch"][idx])
    assert np.all(ref["bull_latch"][idx - 1])
    assert np.all(ref["trend"][idx] == 1)
    assert np.all(ref["trend"][idx - 1] == 1)


# ---------------------------------------------------------------------------
# DSL / plan tests
# ---------------------------------------------------------------------------
def test_zlema_lag_and_volatility_window_helpers(strategy_module: Any, built_strategy: Any) -> None:
    """Lag must be (70-1)//2 == 34 and volatility window 3*70 == 210."""
    plan = built_strategy.inspect(timeframe=TIMEFRAME)
    plan_exprs = _expressions_from_plan(plan)

    lag_steps = [int(e.steps) for e in _find_exprs(plan_exprs, "LagExpr")]
    assert 34 in lag_steps, f"plan LagExpr steps {sorted(set(lag_steps))} lacks 34"
    rolling_windows = [int(e.window) for e in _find_exprs(plan_exprs, "RollingStatExpr")]
    assert 210 in rolling_windows, f"plan rolling windows {rolling_windows} lacks 210"
    atr_exprs = _find_exprs(plan_exprs, "AtrExpr")
    atr_periods = [int(e.period) for e in atr_exprs]
    assert 70 in atr_periods
    assert any(
        "wilder" in str(getattr(e, "method", "")).lower() for e in atr_exprs if int(e.period) == 70
    )

    zlema_fn = getattr(strategy_module, "zlema_expr", None)
    if zlema_fn is not None:
        expr70 = _call_helper(zlema_fn, close=close, length=70)
        steps70 = [int(e.steps) for e in _find_exprs(list(_walk_expr(expr70)), "LagExpr")]
        assert 34 in steps70
        periods70 = [int(e.period) for e in _find_exprs(list(_walk_expr(expr70)), "EmaExpr")]
        assert 70 in periods70
        expr35 = _call_helper(zlema_fn, close=close, length=35)
        steps35 = [int(e.steps) for e in _find_exprs(list(_walk_expr(expr35)), "LagExpr")]
        assert 17 in steps35  # (35 - 1) // 2, proving the formula not a constant

    vol_fn = getattr(strategy_module, "volatility_expr", None)
    if vol_fn is not None:
        vol70 = _call_helper(vol_fn, close=close, length=70, mult=1.2)
        windows70 = [int(e.window) for e in _find_exprs(list(_walk_expr(vol70)), "RollingStatExpr")]
        assert 210 in windows70
        vol35 = _call_helper(vol_fn, close=close, length=35, mult=1.2)
        windows35 = [int(e.window) for e in _find_exprs(list(_walk_expr(vol35)), "RollingStatExpr")]
        assert 105 in windows35  # 3 * 35

    warmup = plan.warmup_by_tf[TIMEFRAME]
    assert warmup >= WARMUP_GUARD, f"plan warmup {warmup} < {WARMUP_GUARD}"
    assert warmup <= 400, f"plan warmup {warmup} unexpectedly large"


def test_t3_helper_coefficients_and_nested_emas(strategy_module: Any, built_strategy: Any) -> None:
    """Built plan must carry the Tillson coefficients and six EMA(10) stages."""
    plan = built_strategy.inspect(timeframe=TIMEFRAME)
    plan_exprs = _expressions_from_plan(plan)
    literals = _literal_values(plan_exprs)
    for coeff in (-0.343, 2.499, -6.069, 4.913):
        assert any(abs(value - coeff) < 1e-9 for value in literals), (
            f"Tillson coefficient {coeff} not present as a literal in the plan"
        )

    t3_fn = getattr(strategy_module, "t3_expr", None) or getattr(
        strategy_module, "tillson_t3_expr", None
    )
    if t3_fn is not None:
        expr = _call_helper(t3_fn, close=close, length=10, v=0.7)
        walked = list(_walk_expr(expr))
        ema_periods = [int(e.period) for e in _find_exprs(walked, "EmaExpr")]
        assert ema_periods.count(10) >= 6
        helper_literals = _literal_values(walked)
        for coeff in (-0.343, 2.499, -6.069, 4.913):
            assert any(abs(value - coeff) < 1e-9 for value in helper_literals)


def test_build_strategy_inspect_15m_plan_sanity(built_strategy: Any) -> None:
    plan = built_strategy.inspect(timeframe=TIMEFRAME)
    assert plan.base_timeframe == TIMEFRAME
    assert TIMEFRAME in plan.timeframes
    assert "mode_a" in str(plan.mode)
    assert plan.warmup_by_tf[TIMEFRAME] >= WARMUP_GUARD
    # No adapter is attached by the default builder, so traded_symbols may
    # legitimately be empty.  Assert only that anything listed is BTCUSDT.
    assert set(plan.traded_symbols) <= {SYMBOL}
    assert int(plan.long_enter_slot) >= 0
    # Canonical default is long-only: no short rule is lowered into the plan.
    assert plan.short_enter_slot is None
    assert plan.stop_loss_slot is not None
    assert plan.take_profit_slot is not None
    watch_names = {str(name).lower() for name in plan.watch_slots}
    assert any("zlema" in name or "zlma" in name for name in watch_names), watch_names
    assert any("volat" in name for name in watch_names), watch_names
    assert any("t3" in name and "vel" in name for name in watch_names), watch_names
    assert any("pine" in name and "bull" in name for name in watch_names), watch_names
    assert math.isfinite(float(plan.warmup_by_tf[TIMEFRAME]))


# ---------------------------------------------------------------------------
# Integration tests on the synthetic series
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_run(built_strategy: Any) -> dict[str, Any]:
    frame, arrays = synthetic_ohlcv()
    ref = pine_reference(arrays["high"], arrays["low"], arrays["close"])
    # Fees omitted on purpose: nt.run default (fees=None -> venue preset).
    result = nt.run(
        built_strategy,
        data={SYMBOL: frame},
        timeframe=TIMEFRAME,
        symbol=SYMBOL,
    )
    return {
        "frame": frame,
        "arrays": arrays,
        "ref": ref,
        "result": result,
        "watched": result.watched(),
    }


def test_watched_alignment_and_no_early_pine_bull(synthetic_run: dict[str, Any]) -> None:
    watched: pl.DataFrame = synthetic_run["watched"]
    frame: pl.DataFrame = synthetic_run["frame"]
    assert watched.height == frame.height == N_BARS
    assert set(watched["symbol"].to_list()) == {SYMBOL}
    # Row i of watched must be bar i of the input (same ts_event grid).
    np.testing.assert_array_equal(watched["ts_event"].to_numpy(), frame["ts_event"].to_numpy())
    pine_col = _watched_column(watched, (("pine", "bull"), ("pine_bull",)))
    pine = _bool_from_watched(watched[pine_col])
    pine_idx = np.flatnonzero(pine)
    assert pine_idx.size >= 3, "expected several Pine bull entries on a trending series"
    assert int(pine_idx[0]) >= WARMUP_GUARD, (
        f"first watched pine_bull_entry at bar {int(pine_idx[0])} < {WARMUP_GUARD} "
        "(causality/warmup guard)"
    )


def test_watched_pine_bull_agrees_with_reference_latch(
    synthetic_run: dict[str, Any],
) -> None:
    watched: pl.DataFrame = synthetic_run["watched"]
    ref: Mapping[str, np.ndarray] = synthetic_run["ref"]
    pine_col = _watched_column(watched, (("pine", "bull"), ("pine_bull",)))
    pine = _bool_from_watched(watched[pine_col])
    ref_pine = np.asarray(ref["pine_bull_entry"], dtype=bool)
    bull = np.asarray(ref["bull_latch"], dtype=bool)

    tail = slice(AGREE_FROM, None)
    watched_tail = pine[tail]
    ref_tail = ref_pine[tail]
    overlap = int(np.sum(watched_tail & ref_tail))
    assert int(np.sum(ref_tail)) >= 3
    assert int(np.sum(watched_tail)) >= 3
    precision = overlap / int(np.sum(watched_tail))
    recall = overlap / int(np.sum(ref_tail))
    # Documented tolerance: up to 20% seed/crossover-boundary disagreement.
    assert precision >= 0.8, f"watched pine precision vs reference {precision:.3f} < 0.8"
    assert recall >= 0.8, f"watched pine recall vs reference {recall:.3f} < 0.8"

    # Direction agreement: watched entries should sit inside reference
    # bullish-latch runs (latch true at t and t-1), after bar 300.
    idx = np.flatnonzero(pine[AGREE_FROM:]) + AGREE_FROM
    latch_ok = bull[idx] & bull[idx - 1]
    assert float(np.mean(latch_ok)) >= 0.8, (
        f"only {float(np.mean(latch_ok)):.3f} of watched pine entries have a "
        "bullish reference latch at t and t-1"
    )


def test_watched_numeric_indicators_agree_with_reference(
    synthetic_run: dict[str, Any],
) -> None:
    watched: pl.DataFrame = synthetic_run["watched"]
    ref: Mapping[str, np.ndarray] = synthetic_run["ref"]
    concepts: list[tuple[str, np.ndarray, float]] = []
    zlema_col = _watched_column(watched, (("zlema",), ("zlma",)))
    concepts.append((zlema_col, np.asarray(ref["zlema"], dtype=float), 0.01))
    vol_col = _watched_column(watched, (("volatility",), ("vol_band",), ("band",)))
    concepts.append((vol_col, np.asarray(ref["volatility"], dtype=float), 0.02))
    vel_col = _watched_column(watched, (("t3", "vel"), ("velocity",)))
    # Velocity agreement is checked via sign agreement below, plus a loose
    # median relative check on the T3 level when watched.
    for col, ref_arr, tol in concepts:
        actual = _as_float_array(watched[col])[AGREE_FROM:]
        expected = ref_arr[AGREE_FROM:]
        mask = np.isfinite(actual) & np.isfinite(expected)
        assert int(np.sum(mask)) > 100, col
        rel = np.abs(actual[mask] - expected[mask]) / np.maximum(1.0, np.abs(expected[mask]))
        assert float(np.median(rel)) <= tol, (
            f"{col}: median relative error vs reference {float(np.median(rel)):.4g} > {tol}"
        )

    t3_col_names = [c for c in watched.columns if c.lower() == "t3"]
    if t3_col_names:
        actual_t3 = _as_float_array(watched[t3_col_names[0]])[AGREE_FROM:]
        expected_t3 = np.asarray(ref["t3"], dtype=float)[AGREE_FROM:]
        mask = np.isfinite(actual_t3) & np.isfinite(expected_t3)
        rel_t3 = np.abs(actual_t3[mask] - expected_t3[mask]) / np.maximum(
            1.0, np.abs(expected_t3[mask])
        )
        assert float(np.median(rel_t3)) <= 0.01

    velocity = _as_float_array(watched[vel_col])[AGREE_FROM:]
    ref_velocity = np.asarray(ref["t3_velocity"], dtype=float)[AGREE_FROM:]
    finite = np.isfinite(velocity)
    fraction_positive = float(np.mean(velocity[finite] > 0))
    assert 0.2 <= fraction_positive <= 0.8, (
        f"watched t3_velocity>0 fraction {fraction_positive:.3f} outside [0.2, 0.8]"
    )
    both = finite & np.isfinite(ref_velocity)
    sign_agreement = float(np.mean((velocity[both] > 0) == (ref_velocity[both] > 0)))
    assert sign_agreement >= 0.9, f"t3_velocity sign agreement {sign_agreement:.3f} < 0.9"


def test_truncated_run_prefix_matches_full_run_causality(
    built_strategy: Any, synthetic_run: dict[str, Any]
) -> None:
    """Running on a prefix must not change earlier watched values."""
    frame: pl.DataFrame = synthetic_run["frame"]
    cut = 800
    truncated = nt.run(
        built_strategy,
        data={SYMBOL: frame.head(cut)},
        timeframe=TIMEFRAME,
        symbol=SYMBOL,
    )
    watched_prefix = truncated.watched()
    watched_full = synthetic_run["watched"].head(cut)
    assert watched_prefix.height == cut
    pine_col = _watched_column(watched_full, (("pine", "bull"), ("pine_bull",)))
    np.testing.assert_array_equal(
        _bool_from_watched(watched_prefix[pine_col]),
        _bool_from_watched(watched_full[pine_col]),
    )
    for tokens in (("zlema",), ("volatility",), ("t3", "vel")):
        col = _watched_column(watched_full, (tokens,))
        np.testing.assert_allclose(
            _as_float_array(watched_prefix[col]),
            _as_float_array(watched_full[col]),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_synthetic_run_produces_trades_only_after_warmup(
    synthetic_run: dict[str, Any],
) -> None:
    result = synthetic_run["result"]
    trades = result.trades()
    assert trades.height >= 1, "canonical strategy never traded on the trending synthetic series"
    frame: pl.DataFrame = synthetic_run["frame"]
    ts_to_index = {int(ts): i for i, ts in enumerate(frame["ts_event"].to_list())}
    opened = trades["ts_opened"].to_list()
    indices = [ts_to_index[int(ts)] for ts in opened if int(ts) in ts_to_index]
    assert indices, "no trade ts_opened fell on an input bar timestamp"
    assert min(indices) >= WARMUP_GUARD


def test_symmetric_bear_entry_matches_reference_when_allow_short(
    strategy_module: Any, synthetic_run: dict[str, Any]
) -> None:
    """allow_short=True must reproduce the symmetric Pine bearish arrows."""
    strat = strategy_module.build_strategy(allow_short=True)
    plan = strat.inspect(timeframe=TIMEFRAME)
    assert plan.short_enter_slot is not None
    frame: pl.DataFrame = synthetic_run["frame"]
    ref: Mapping[str, np.ndarray] = synthetic_run["ref"]
    result = nt.run(strat, data={SYMBOL: frame}, timeframe=TIMEFRAME, symbol=SYMBOL)
    watched = result.watched()
    bear_col = _watched_column(watched, (("pine", "bear"), ("pine_bear",)))
    bear = _bool_from_watched(watched[bear_col])
    ref_bear = np.asarray(ref["pine_bear_entry"], dtype=bool)
    watched_tail = bear[AGREE_FROM:]
    ref_tail = ref_bear[AGREE_FROM:]
    assert int(np.sum(ref_tail)) >= 3
    assert int(np.sum(watched_tail)) >= 3
    overlap = int(np.sum(watched_tail & ref_tail))
    assert overlap / int(np.sum(watched_tail)) >= 0.8
    assert overlap / int(np.sum(ref_tail)) >= 0.8
    trades = result.trades()
    assert trades.height >= 1
    assert "SELL" in set(trades["side"].to_list())


def test_band_sl_mode_inspects_compiles_and_trades(
    strategy_module: Any, synthetic_run: dict[str, Any]
) -> None:
    """sl_mode='band' directional stop/TP forms must lower and run."""
    strat = strategy_module.build_strategy(sl_mode="band")
    plan = strat.inspect(timeframe=TIMEFRAME)
    assert plan.stop_loss_long_slot is not None
    assert plan.take_profit_long_slot is not None
    assert plan.warmup_by_tf[TIMEFRAME] >= WARMUP_GUARD
    strat.compile(timeframe=TIMEFRAME, instruments=["BTCUSDT.BINANCE"])
    frame: pl.DataFrame = synthetic_run["frame"]
    result = nt.run(strat, data={SYMBOL: frame}, timeframe=TIMEFRAME, symbol=SYMBOL)
    trades = result.trades()
    assert trades.height >= 1
    ts_to_index = {int(ts): i for i, ts in enumerate(frame["ts_event"].to_list())}
    indices = [
        ts_to_index[int(ts)] for ts in trades["ts_opened"].to_list() if int(ts) in ts_to_index
    ]
    assert indices and min(indices) >= WARMUP_GUARD


def test_sweep_template_defaults_are_canonical_long_only(strategy_module: Any) -> None:
    template_fn = getattr(strategy_module, "zero_lag_t3velocity_template", None)
    assert template_fn is not None, "sweep template missing (Agent A deliverable)"
    strat = template_fn()
    plan = strat.inspect(timeframe=TIMEFRAME)
    assert plan.short_enter_slot is None
    assert plan.stop_loss_slot is not None
    assert plan.warmup_by_tf[TIMEFRAME] >= WARMUP_GUARD
