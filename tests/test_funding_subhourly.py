"""Tests verifying sub-hourly (1m/5m) funding settles 1x/hour while nt.funding stays continuous."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.funding import resolve_funding_settlement_rates

_MIN_NS = 60 * 1_000_000_000
_HOUR_NS = 3_600 * 1_000_000_000
_T0_DT = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
_T0_NS = int(_T0_DT.timestamp() * 1_000_000_000)
_ZERO_FEES = nt.Fees(0.0, 0.0)


def _make_subhourly_df(
    n_bars: int | None = None,
    *,
    minutes: Sequence[int] | None = None,
    step_minutes: int = 1,
    start_dt: datetime = _T0_DT,
    price: float = 100.0,
    funding_rates: Sequence[float] | float | None = 0.01,
    mark_prices: Sequence[float] | None = None,
    funding_settlement: Sequence[float] | None = None,
) -> pl.DataFrame:
    if minutes is not None:
        ts_list = [start_dt + timedelta(minutes=m) for m in minutes]
    else:
        assert n_bars is not None
        ts_list = [start_dt + timedelta(minutes=step_minutes * (i + 1)) for i in range(n_bars)]
    n = len(ts_list)
    data: dict[str, Any] = {
        "timestamp": ts_list,
        "open": [price] * n,
        "high": [price + 1.0] * n,
        "low": [max(0.01, price - 1.0)] * n,
        "close": [price] * n,
        "volume": [100.0] * n,
    }
    if funding_rates is not None:
        data["funding"] = (
            [funding_rates] * n if isinstance(funding_rates, int | float) else list(funding_rates)
        )
    if mark_prices is not None:
        data["mark_px"] = list(mark_prices)
    if funding_settlement is not None:
        data["funding_settlement"] = list(funding_settlement)
    return pl.DataFrame(data)


def _run_hl_funding(
    strat: nt.Strategy, df: pl.DataFrame, timeframe: str = "1m"
) -> nt.BacktestResult:
    return nt.run(
        strat,
        data=df,
        timeframe=timeframe,
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=_ZERO_FEES,
        settle_funding=True,
    )


_DUP_H1 = np.array([_T0_NS + _HOUR_NS] * 2, dtype=np.int64)
_DUP_15M = np.array([_T0_NS + 15 * _MIN_NS] * 2, dtype=np.int64)


def _sparse(n: int, entries: dict[int, float]) -> np.ndarray:
    arr = np.zeros(n, dtype=np.float64)
    for idx, val in entries.items():
        arr[idx] = val
    return arr


@pytest.mark.parametrize(
    ("ts", "rates", "tf_ns", "explicit", "expected_idx", "expected_vals"),
    [
        # 1m continuous forward-filled across 2h (00:01..02:00) -> masks strictly to :00
        (
            np.array([_T0_NS + (i + 1) * _MIN_NS for i in range(120)], dtype=np.int64),
            np.full(120, 0.001, dtype=np.float64),
            _MIN_NS,
            None,
            [59, 119],
            [0.001, 0.001],
        ),
        # 1m window with NO :00 boundary (00:10..00:39) and continuous funding -> 0 settlements
        (
            np.array([_T0_NS + (10 + i) * _MIN_NS for i in range(30)], dtype=np.int64),
            np.full(30, 0.001, dtype=np.float64),
            _MIN_NS,
            None,
            [],
            [],
        ),
        # Synthetic sparse single off-:00 settlement inside a window without :00 -> preserved
        (
            np.array([_T0_NS + (10 + i) * _MIN_NS for i in range(30)], dtype=np.int64),
            _sparse(30, {5: 0.002}),
            _MIN_NS,
            None,
            [5],
            [0.002],
        ),
        # Multi-hour sparse off-:00 events (00:30 & 01:30) -> preserved
        (
            np.array([_T0_NS + (i + 1) * _MIN_NS for i in range(120)], dtype=np.int64),
            _sparse(120, {29: 0.002, 89: -0.003}),
            _MIN_NS,
            None,
            [29, 89],
            [0.002, -0.003],
        ),
        # Explicit funding_settlement takes precedence directly
        (
            np.array([_T0_NS + (i + 1) * _MIN_NS for i in range(120)], dtype=np.int64),
            np.full(120, 0.001, dtype=np.float64),
            _MIN_NS,
            _sparse(120, {59: 0.005}),
            [59],
            [0.005],
        ),
        # Hourly (1h) and multi-hour (8h) per-bar rates preserved identically
        (
            np.array([_T0_NS + (i + 1) * _HOUR_NS for i in range(5)], dtype=np.int64),
            np.full(5, 0.01, dtype=np.float64),
            _HOUR_NS,
            None,
            [0, 1, 2, 3, 4],
            [0.01] * 5,
        ),
        (
            np.array([8 * _HOUR_NS, 16 * _HOUR_NS, 24 * _HOUR_NS], dtype=np.int64),
            np.array([0.001, -0.002, 0.003], dtype=np.float64),
            8 * _HOUR_NS,
            None,
            [0, 1, 2],
            [0.001, -0.002, 0.003],
        ),
        # Single-bar continuous 1m slice off :00 (00:15) MUST NOT settle; on :00 (01:00) DOES
        (
            np.array([_T0_NS + 15 * _MIN_NS], dtype=np.int64),
            np.array([0.01], dtype=np.float64),
            _MIN_NS,
            None,
            [],
            [],
        ),
        (
            np.array([_T0_NS + 60 * _MIN_NS], dtype=np.int64),
            np.array([0.01], dtype=np.float64),
            _MIN_NS,
            None,
            [0],
            [0.01],
        ),
        # Missing :00 candle (02:00 dropped: 01:59 -> 02:01) settles 3x at [01:00, 02:01, 03:00]
        (
            np.array([_T0_NS + m * _MIN_NS for m in range(1, 181) if m != 120], dtype=np.int64),
            np.full(179, 0.01, dtype=np.float64),
            _MIN_NS,
            None,
            [59, 119, 178],
            [0.01, 0.01, 0.01],
        ),
        # Multi-hour session break (> 1h: 13:30 -> 21:01) must NOT fire on 21:01 open; only 22:00
        (
            np.array([_T0_NS + m * _MIN_NS for m in (809, 810, 1261, 1262, 1320)], dtype=np.int64),
            np.full(5, 0.01, dtype=np.float64),
            _MIN_NS,
            None,
            [4],
            [0.01],
        ),
        # Non-divisor 45m sub-hourly timeframe (with and without :00 bar)
        (
            np.array([_T0_NS + (i + 1) * 45 * _MIN_NS for i in range(4)], dtype=np.int64),
            np.full(4, 0.01, dtype=np.float64),
            45 * _MIN_NS,
            None,
            [1, 2, 3],
            [0.01, 0.01, 0.01],
        ),
        (
            np.array([_T0_NS + (i + 1) * 45 * _MIN_NS for i in range(3)], dtype=np.int64),
            np.full(3, 0.01, dtype=np.float64),
            45 * _MIN_NS,
            None,
            [1, 2],
            [0.01, 0.01],
        ),
        # Duplicate :00 rows (leading 0.0 / NaN kept; double non-zero 1x) & degenerate off-:00 dup
        (_DUP_H1, np.array([0.0, 0.002]), _MIN_NS, None, [1], [0.002]),
        (_DUP_H1, np.array([np.nan, 0.002]), _MIN_NS, None, [1], [0.002]),
        (_DUP_H1, np.array([0.002, 0.002]), _MIN_NS, None, [0], [0.002]),
        (_DUP_15M, np.array([0.0, 0.002]), _MIN_NS, None, [], []),
    ],
)
def test_resolve_funding_settlement_rates_schedules(
    ts: np.ndarray,
    rates: np.ndarray,
    tf_ns: int,
    explicit: np.ndarray | None,
    expected_idx: list[int],
    expected_vals: list[float],
) -> None:
    rates_orig = rates.copy()
    exp_orig = explicit.copy() if explicit is not None else None
    resolved = resolve_funding_settlement_rates(
        ts, rates, timeframe_ns=tf_ns, explicit_settlement=explicit
    )
    assert resolved is not None
    np.testing.assert_array_equal(rates, rates_orig)
    if exp_orig is not None and explicit is not None:
        np.testing.assert_array_equal(explicit, exp_orig)
    nz_idx = np.flatnonzero(resolved != 0.0)
    assert nz_idx.tolist() == expected_idx
    assert resolved[nz_idx].tolist() == pytest.approx(expected_vals)


def test_resolve_funding_settlement_rates_none_empty_unsorted_and_copy_safety() -> None:
    ts = np.array([_MIN_NS, 2 * _MIN_NS, 3 * _MIN_NS], dtype=np.int64)
    assert resolve_funding_settlement_rates(ts, None, timeframe_ns=_MIN_NS) is None

    resolved_empty = resolve_funding_settlement_rates(
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), timeframe_ns=_MIN_NS
    )
    assert resolved_empty is not None and resolved_empty.size == 0

    # Returned arrays are fresh copies (mutating output never mutates caller arrays)
    exp = np.array([0.0, 0.0, 0.005], dtype=np.float64)
    out_exp = resolve_funding_settlement_rates(
        ts, np.full(3, 0.001), timeframe_ns=_MIN_NS, explicit_settlement=exp
    )
    assert out_exp is not None
    out_exp[2] = 999.0
    assert exp[2] == pytest.approx(0.005)

    rates_1h = np.array([0.01, 0.02, 0.03], dtype=np.float64)
    out_1h = resolve_funding_settlement_rates(ts * 60, rates_1h, timeframe_ns=_HOUR_NS)
    assert out_1h is not None
    out_1h[0] = -1.0
    assert rates_1h[0] == pytest.approx(0.01)

    # Unsorted timestamps preserve original caller element alignment
    tf_45m = 45 * _MIN_NS
    ts_45m = np.array([_T0_NS + (i + 1) * tf_45m for i in range(4)], dtype=np.int64)
    out_sorted = resolve_funding_settlement_rates(ts_45m, np.full(4, 0.01), timeframe_ns=tf_45m)
    perm = np.array([3, 1, 0, 2], dtype=np.intp)
    out_unsorted = resolve_funding_settlement_rates(
        ts_45m[perm], np.full(4, 0.01), timeframe_ns=tf_45m
    )
    assert out_sorted is not None and out_unsorted is not None
    assert out_unsorted.tolist() == pytest.approx(out_sorted[perm].tolist())


@pytest.mark.parametrize(
    ("ts", "rates", "tf_ns", "explicit", "err_match"),
    [
        (np.arange(3, dtype=np.int64), np.ones(3), 0, None, "timeframe_ns"),
        (np.arange(3, dtype=np.int64), np.ones(3), -_MIN_NS, None, "timeframe_ns"),
        (np.arange(3, dtype=np.int64), np.ones(3), True, None, "timeframe_ns"),
        (np.arange(3, dtype=np.int64), np.ones(3), False, None, "timeframe_ns"),
        (np.zeros((1, 3), dtype=np.int64), np.ones(3), _MIN_NS, None, "1D"),
        (np.arange(3, dtype=np.int64), np.ones(2), _MIN_NS, None, "funding_rates"),
        (np.arange(3, dtype=np.int64), np.ones(2), _HOUR_NS, None, "funding_rates"),
        (np.arange(3, dtype=np.int64), np.ones(3), _MIN_NS, np.zeros(2), "explicit_settlement"),
    ],
)
def test_resolve_funding_settlement_rates_validation_errors(
    ts: np.ndarray,
    rates: np.ndarray,
    tf_ns: Any,
    explicit: np.ndarray | None,
    err_match: str,
) -> None:
    with pytest.raises(ValueError, match=err_match):
        resolve_funding_settlement_rates(
            ts, rates, timeframe_ns=cast("int", tf_ns), explicit_settlement=explicit
        )


def test_1m_continuous_funding_long_short_and_dsl_guard_on_30() -> None:
    """Continuous 1m funding settles 1x/hour on :00 while nt.funding stays live on :30."""
    df = _make_subhourly_df(180, step_minutes=1, funding_rates=0.01)

    res_long = _run_hl_funding(
        nt.Strategy("long_1m_hold").long(enter=nt.close > 0.0).size(qty=1.0), df
    )
    assert res_long.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)
    assert res_long.final_equity == pytest.approx(997.0, abs=1e-6)

    res_short = _run_hl_funding(
        nt.Strategy("short_1m_hold").short(enter=nt.close > 0.0).size(qty=1.0), df
    )
    assert res_short.metrics["total_funding_pnl"] == pytest.approx(3.0, abs=1e-6)
    assert res_short.final_equity == pytest.approx(1_003.0, abs=1e-6)

    # Guard evaluated strictly on 00:30 (idx 29), exiting at 02:30 (idx 149) -> 2 settlements (-2.0)
    df_guarded = df.with_columns(
        pl.Series("enter_30", _sparse(180, {29: 1.0})),
        pl.Series("exit_30", _sparse(180, {149: 1.0})),
    )
    guarded_strat = (
        nt.Strategy("guarded_1m_30")
        .long(
            enter=nt.all_of(nt.stream("enter_30") > 0.5, nt.funding >= 0.005),
            exit=nt.stream("exit_30") > 0.5,
        )
        .size(qty=1.0)
        .watch(fr=nt.funding)
    )
    res_guarded = _run_hl_funding(guarded_strat, df_guarded)
    assert len(res_guarded.trades()) == 1
    assert res_guarded.metrics["total_funding_pnl"] == pytest.approx(-2.0, abs=1e-6)
    assert res_guarded.final_equity == pytest.approx(998.0, abs=1e-6)
    watched = res_guarded.watched()
    for idx in (29, 44, 89):
        assert watched["fr"][idx] == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("df", "timeframe", "expected_funding_pnl", "watch_check"),
    [
        # 5m over 3h (00:05..03:00) with varying mark_px at :00 -> -(110+120+130)*0.01 = -3.60
        (
            _make_subhourly_df(
                36,
                step_minutes=5,
                funding_rates=0.01,
                mark_prices=[
                    110.0 if i == 11 else (120.0 if i == 23 else (130.0 if i == 35 else 100.0))
                    for i in range(36)
                ],
            ),
            "5m",
            -3.60,
            (5, 0.01),
        ),
        # 1m slice with NO :00 boundary (00:10..00:39 UTC) -> 0.0 funding settled
        (
            _make_subhourly_df(
                30,
                step_minutes=1,
                start_dt=datetime(2026, 8, 1, 0, 9, tzinfo=UTC),
                funding_rates=0.01,
            ),
            "1m",
            0.0,
            (15, 0.01),
        ),
        # Explicit funding_settlement overrides settlement while nt.funding stays continuous (0.006)
        (
            _make_subhourly_df(
                120,
                step_minutes=1,
                funding_rates=0.006,
                funding_settlement=_sparse(120, {59: 0.02, 119: 0.03}).tolist(),
            ),
            "1m",
            -5.0,
            (29, 0.006),
        ),
        # Missing 02:00 1m candle settles all 3 hours (-3.0 via causal 02:01 fallback)
        (
            _make_subhourly_df(minutes=[m for m in range(1, 181) if m != 120], funding_rates=0.01),
            "1m",
            -3.0,
            None,
        ),
        # Missing 01:00 15m candle (00:45 -> 01:15) settles 2x at 01:15 and 02:00 (-2.0)
        (
            _make_subhourly_df(minutes=[15, 30, 45, 75, 90, 105, 120], funding_rates=0.01),
            "15m",
            -2.0,
            None,
        ),
    ],
)
def test_subhourly_run_cadence_marks_explicit_and_missing_boundaries(
    df: pl.DataFrame,
    timeframe: str,
    expected_funding_pnl: float,
    watch_check: tuple[int, float] | None,
) -> None:
    strat = (
        nt.Strategy("long_subhourly")
        .long(enter=nt.all_of(nt.close > 0.0, nt.funding >= 0.005))
        .size(qty=1.0)
        .watch(fr=nt.funding)
    )
    res = _run_hl_funding(strat, df, timeframe=timeframe)
    assert res.metrics["total_funding_pnl"] == pytest.approx(expected_funding_pnl, abs=1e-6)
    if watch_check is not None:
        idx, expected_fr = watch_check
        assert res.watched()["fr"][idx] == pytest.approx(expected_fr)
