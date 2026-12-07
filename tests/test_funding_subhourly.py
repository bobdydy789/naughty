"""Tests verifying sub-hourly (1m/5m) funding settles 1x/hour while nt.funding stays continuous."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.funding import resolve_funding_settlement_rates

_MIN_NS = 60 * 1_000_000_000
_HOUR_NS = 3_600 * 1_000_000_000


def _make_subhourly_df(
    n_bars: int,
    *,
    step_minutes: int = 1,
    start_dt: datetime | None = None,
    prices: list[float] | None = None,
    funding_rates: list[float] | None = None,
    mark_prices: list[float] | None = None,
    funding_settlement: list[float] | None = None,
) -> pl.DataFrame:
    base = start_dt or datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    ts_list = [base + timedelta(minutes=step_minutes * (i + 1)) for i in range(n_bars)]
    closes = prices if prices is not None else [100.0] * n_bars
    data: dict[str, Any] = {
        "timestamp": ts_list,
        "open": list(closes),
        "high": [c + 1.0 for c in closes],
        "low": [max(0.01, c - 1.0) for c in closes],
        "close": list(closes),
        "volume": [100.0] * n_bars,
    }
    if funding_rates is not None:
        data["funding"] = list(funding_rates)
    if mark_prices is not None:
        data["mark_px"] = list(mark_prices)
    if funding_settlement is not None:
        data["funding_settlement"] = list(funding_settlement)
    return pl.DataFrame(data)


def test_resolve_funding_settlement_rates_unit_cases() -> None:
    t0_ns = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1_000_000_000)

    # 1. 1m continuous forward-filled across 2 hours (00:01 .. 02:00) -> masks strictly to :00
    ts_1m = np.array([t0_ns + (i + 1) * _MIN_NS for i in range(120)], dtype=np.int64)
    rates_cont = np.full(120, 0.001, dtype=np.float64)
    resolved = resolve_funding_settlement_rates(ts_1m, rates_cont, timeframe_ns=_MIN_NS)
    assert resolved is not None
    # Original array must NOT be mutated
    assert np.all(rates_cont == 0.001)
    nz_idx = np.flatnonzero(resolved != 0.0)
    assert nz_idx.tolist() == [59, 119]
    assert resolved[nz_idx].tolist() == pytest.approx([0.001, 0.001])

    # 2. 1m window with NO :00 boundary (00:10 .. 00:40) and continuous funding -> 0 settlements
    ts_mid = np.array([t0_ns + (10 + i) * _MIN_NS for i in range(30)], dtype=np.int64)
    rates_mid = np.full(30, 0.001, dtype=np.float64)
    resolved_mid = resolve_funding_settlement_rates(ts_mid, rates_mid, timeframe_ns=_MIN_NS)
    assert resolved_mid is not None
    assert np.all(resolved_mid == 0.0)

    # 3. Synthetic sparse single non-:00 settlement inside a window without :00 -> preserved
    rates_sparse = np.zeros(30, dtype=np.float64)
    rates_sparse[5] = 0.002
    resolved_sparse = resolve_funding_settlement_rates(ts_mid, rates_sparse, timeframe_ns=_MIN_NS)
    assert resolved_sparse is not None
    assert np.flatnonzero(resolved_sparse != 0.0).tolist() == [5]

    # 4. Explicit funding_settlement takes precedence directly
    explicit = np.zeros(120, dtype=np.float64)
    explicit[59] = 0.005
    resolved_exp = resolve_funding_settlement_rates(
        ts_1m, rates_cont, timeframe_ns=_MIN_NS, explicit_settlement=explicit
    )
    assert resolved_exp is not None
    assert np.flatnonzero(resolved_exp != 0.0).tolist() == [59]
    assert resolved_exp[59] == pytest.approx(0.005)

    # 5. Hourly timeframe untouched
    ts_1h = np.array([t0_ns + (i + 1) * _HOUR_NS for i in range(5)], dtype=np.int64)
    rates_1h = np.full(5, 0.01, dtype=np.float64)
    resolved_1h = resolve_funding_settlement_rates(ts_1h, rates_1h, timeframe_ns=_HOUR_NS)
    assert resolved_1h is not None
    assert resolved_1h.tolist() == pytest.approx([0.01] * 5)


def test_1m_continuous_funding_settles_1x_per_hour_not_60x_and_keeps_dsl_guard_on_30() -> None:
    """Continuous 1m funding settles once per UTC hour on :00 while nt.funding stays live on :30."""
    # 180 1m bars: 00:01 .. 03:00 UTC -> 3 exact :00 UTC boundaries (01:00, 02:00, 03:00).
    df = _make_subhourly_df(
        180,
        step_minutes=1,
        prices=[100.0] * 180,
        funding_rates=[0.01] * 180,
    )
    zero_fees = nt.Fees(0.0, 0.0)

    # Long entered at bar 0 (00:01) held to 03:00 -> pays 3 hourly settlements (-3.0, NOT -179.0!)
    long_strat = nt.Strategy("long_1m_hold").long(enter=nt.close > 0.0).size(qty=1.0)
    res_long = nt.run(
        long_strat,
        data=df,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_long.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)
    assert res_long.final_equity == pytest.approx(997.0, abs=1e-6)

    # Short receives exactly +3.0
    short_strat = nt.Strategy("short_1m_hold").short(enter=nt.close > 0.0).size(qty=1.0)
    res_short = nt.run(
        short_strat,
        data=df,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_short.metrics["total_funding_pnl"] == pytest.approx(3.0, abs=1e-6)
    assert res_short.final_equity == pytest.approx(1_003.0, abs=1e-6)

    # DSL guard evaluated strictly on :30 bar (index 29 = 00:30 UTC), exiting at 02:30 (index 149):
    # nt.funding MUST be 0.01 (non-zero!) on :30 so entry fires, and position held across
    # 01:00 and 02:00 pays strictly 2 hourly settlements (-2.0)!
    enter_trig = [0.0] * 180
    exit_trig = [0.0] * 180
    enter_trig[29] = 1.0  # 00:30 UTC
    exit_trig[149] = 1.0  # 02:30 UTC
    df_guarded = df.with_columns(
        pl.Series("enter_30", enter_trig),
        pl.Series("exit_30", exit_trig),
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
    res_guarded = nt.run(
        guarded_strat,
        data=df_guarded,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert len(res_guarded.trades()) == 1
    assert res_guarded.metrics["total_funding_pnl"] == pytest.approx(-2.0, abs=1e-6)
    assert res_guarded.final_equity == pytest.approx(998.0, abs=1e-6)
    watched = res_guarded.watched()
    # Verify nt.funding is continuously populated on :01..:59 (including :30 and :45)
    assert watched["fr"][29] == pytest.approx(0.01)
    assert watched["fr"][44] == pytest.approx(0.01)
    assert watched["fr"][89] == pytest.approx(0.01)


def test_5m_continuous_funding_no_hour_boundary_and_explicit_settlement_override() -> None:
    zero_fees = nt.Fees(0.0, 0.0)
    long_strat = (
        nt.Strategy("long_subhourly")
        .long(enter=nt.all_of(nt.close > 0.0, nt.funding >= 0.005))
        .size(qty=1.0)
        .watch(fr=nt.funding)
    )

    # 1. 5m bars over 3 hours (36 bars: 00:05 .. 03:00) with varying mark_px at each :00
    marks = [100.0] * 36
    marks[11] = 110.0  # 01:00
    marks[23] = 120.0  # 02:00
    marks[35] = 130.0  # 03:00
    df_5m = _make_subhourly_df(
        36,
        step_minutes=5,
        prices=[100.0] * 36,
        funding_rates=[0.01] * 36,
        mark_prices=marks,
    )
    res_5m = nt.run(
        long_strat,
        data=df_5m,
        timeframe="5m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    # Settles 3x using mark_px at 01:00, 02:00, 03:00: -(110 + 120 + 130) * 0.01 = -3.60
    assert res_5m.metrics["total_funding_pnl"] == pytest.approx(-3.60, abs=1e-6)
    assert res_5m.watched()["fr"][5] == pytest.approx(0.01)  # 00:30 UTC

    # 2. 1m slice with NO :00 boundary (00:10 .. 00:40 UTC) -> 0.0 funding settled
    df_no_hour = _make_subhourly_df(
        30,
        step_minutes=1,
        start_dt=datetime(2026, 8, 1, 0, 9, tzinfo=UTC),
        prices=[100.0] * 30,
        funding_rates=[0.01] * 30,
    )
    res_no_hour = nt.run(
        long_strat,
        data=df_no_hour,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_no_hour.metrics["total_funding_pnl"] == pytest.approx(0.0, abs=1e-12)
    assert res_no_hour.watched()["fr"][15] == pytest.approx(0.01)

    # 3. Explicit funding_settlement column overrides settlement while nt.funding stays continuous
    explicit_settle = [0.0] * 120
    explicit_settle[59] = 0.02  # 01:00 settles at 2%
    explicit_settle[119] = 0.03  # 02:00 settles at 3%
    df_explicit = _make_subhourly_df(
        120,
        step_minutes=1,
        prices=[100.0] * 120,
        funding_rates=[0.006] * 120,
        funding_settlement=explicit_settle,
    )
    res_explicit = nt.run(
        long_strat,
        data=df_explicit,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    # 01:00 (-2.0) + 02:00 (-3.0) = -5.0; nt.funding stays 0.006 across all bars
    assert res_explicit.metrics["total_funding_pnl"] == pytest.approx(-5.0, abs=1e-6)
    assert res_explicit.watched()["fr"][29] == pytest.approx(0.006)
