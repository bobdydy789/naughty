"""Parity tests for the Loxx T3 Velocity replication.

Pure-NumPy reference implements Pine _iT3 semantics literally: six EWMA
cascades at alpha = 2/(2+(per-1)/2) (defaults per=14, original=false),
each stage seeded nz(prev)=0 as in Pine, Tillson coefficients for hot=1.0
and hot/2=0.5, velocity = T3(1.0) - T3(0.5). The naughty EWMA seeds at
the first input value instead; at alpha=0.2353 that seed gap decays as
(1-alpha)^t, i.e. it is gone long before bar 300, so watched agreement is
asserted from bar 300 onward (same convention as the Zero-Lag audit).
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import naughty as nt

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATEGY_PATH = REPO_ROOT / "strategies" / "zero_lag_loxx_t3velocity.py"
SYMBOL = "BTCUSDT"
N_BARS = 1200
AGREE_FROM = 300


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("zero_lag_loxx_audit", STRATEGY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


def _ema_alpha_pine(x: np.ndarray, alpha: float) -> np.ndarray:
    """EWMA with Pine nz() seeding: previous stage value starts at 0."""
    y = np.empty_like(x)
    prev = 0.0
    for i, v in enumerate(x):
        prev = prev + alpha * (float(v) - prev)
        y[i] = prev
    return y


def _coeffs(hot: float) -> tuple[float, float, float, float]:
    a = hot
    return (
        -(a**3),
        3 * a * a + 3 * a**3,
        -6 * a * a - 3 * a - 3 * a**3,
        1 + 3 * a + a**3 + 3 * a * a,
    )


def loxx_velocity_reference(close_arr: np.ndarray, per: int = 14, hot: float = 1.0) -> np.ndarray:
    """Pine-literal Loxx velocity for the non-original alpha branch."""
    alpha = 2.0 / (2.0 + (per - 1.0) / 2.0)
    stages: list[np.ndarray] = []
    e = close_arr.astype(np.float64)
    for _ in range(6):
        e = _ema_alpha_pine(e, alpha)
        stages.append(e)
    e3, e4, e5, e6 = stages[2:]
    c1, c2, c3, c4 = _coeffs(hot)
    d1, d2, d3, d4 = _coeffs(hot / 2.0)
    fast = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
    slow = d1 * e6 + d2 * e5 + d3 * e4 + d4 * e3
    return fast - slow


def synthetic_frame(n: int = N_BARS, seed: int = 7) -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    close_arr = np.empty(n, dtype=np.float64)
    close_arr[0] = 50_000.0
    increments = rng.normal(15.0, 60.0, n)
    for i in range(1, n):
        close_arr[i] = close_arr[i - 1] + increments[i]
    open_arr = np.empty(n, dtype=np.float64)
    open_arr[0] = close_arr[0]
    open_arr[1:] = close_arr[:-1]
    high = np.maximum(open_arr, close_arr) + np.abs(rng.normal(0.0, 18.0, n)) + 10.0
    low = np.minimum(open_arr, close_arr) - np.abs(rng.normal(0.0, 18.0, n)) - 10.0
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
    return frame, close_arr


def test_loxx_constants_match_pine_defaults(mod: Any) -> None:
    assert mod.loxx_alpha(14, False) == pytest.approx(2.0 / 8.5)
    assert mod.loxx_alpha(14, True) == pytest.approx(2.0 / 15.0)
    assert mod.loxx_coeffs(1.0) == pytest.approx((-1.0, 6.0, -12.0, 8.0))
    assert mod.loxx_coeffs(0.5) == pytest.approx((-0.125, 1.125, -3.375, 3.375))
    assert sum(mod.loxx_coeffs(1.0)) == pytest.approx(1.0)
    assert sum(mod.loxx_coeffs(0.5)) == pytest.approx(1.0)


def test_plan_sanity(mod: Any) -> None:
    plan = mod.build_strategy().inspect(timeframe="1h")
    assert plan.min_resolution == "bar"
    assert int(plan.warmup_by_tf["1h"]) == 282


@pytest.fixture(scope="module")
def synthetic_run(mod: Any) -> dict[str, Any]:
    frame, close_arr = synthetic_frame()
    strat = mod.build_strategy()
    result = nt.run(strat, data={SYMBOL: frame}, timeframe="15m", symbol=SYMBOL)
    return {"result": result, "watched": result.watched(), "close": close_arr}


def test_watched_t3_velocity_matches_pine_reference(synthetic_run: dict[str, Any]) -> None:
    watched: pl.DataFrame = synthetic_run["watched"]
    cols = [c for c in watched.columns if "t3_velocity" in c]
    assert cols, f"no t3_velocity watched column in {watched.columns}"
    got = watched[cols[0]].to_numpy().astype(np.float64)
    ref = loxx_velocity_reference(synthetic_run["close"])
    assert got.shape == ref.shape == (N_BARS,)
    sl = slice(AGREE_FROM, None)
    g, r = got[sl], ref[sl]
    finite = np.isfinite(g) & np.isfinite(r)
    assert finite.mean() > 0.99
    med_abs_diff = float(np.median(np.abs(g[finite] - r[finite])))
    scale = 1.0 + float(np.median(np.abs(r[finite])))
    assert med_abs_diff < 1e-3 * scale, f"median |diff|={med_abs_diff}, scale={scale}"
    strong = np.abs(r[finite]) > 0.05 * scale
    sign_agree = float(np.mean(np.sign(g[finite][strong]) == np.sign(r[finite][strong])))
    assert sign_agree > 0.99, f"sign agreement {sign_agree}"


def test_no_pine_bull_entry_before_warmup(synthetic_run: dict[str, Any]) -> None:
    watched: pl.DataFrame = synthetic_run["watched"]
    cols = [c for c in watched.columns if "pine_bull" in c]
    assert cols, f"no pine_bull watched column in {watched.columns}"
    pine = np.nan_to_num(watched[cols[0]].to_numpy().astype(np.float64)) > 0.5
    idx = np.flatnonzero(pine)
    assert idx.size >= 1
    assert int(idx[0]) >= 210
