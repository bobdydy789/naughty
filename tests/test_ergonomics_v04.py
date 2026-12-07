"""Tests for naughty v0.4.0 ergonomics: bar_timestamps parity, holiday clocks, masked stats."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.expr import ExprDType, InvalidExprError, SessionClockExpr, in_session
from naughty.live.parity import ParityReport, verify_parity
from naughty.strategy import StrategyMode
from naughty.ta.masked import (
    masked_max,
    masked_mean,
    masked_min,
    masked_std,
    masked_sum,
    weekday_mask,
)

_NY = ZoneInfo("America/New_York")
_NS_PER_SEC = 1_000_000_000
_HOUR_NS = 3_600 * _NS_PER_SEC
_MIN_NS = 60 * _NS_PER_SEC


def _ts(
    y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0, ns: int = 0, *, tz: Any = UTC
) -> int:
    dt_utc = datetime(y, mo, d, h, mi, s, tzinfo=tz).astimezone(UTC)
    return int(dt_utc.timestamp()) * _NS_PER_SEC + ns


def _make_ohlcv_df(
    start_close_utc: datetime,
    n_bars: int,
    *,
    step_minutes: int,
    closes: list[float] | None = None,
    aux_cols: dict[str, list[float]] | None = None,
    bar_timestamps: str = "close",
) -> pl.DataFrame:
    step = timedelta(minutes=step_minutes)
    shift = -step if bar_timestamps == "open" else timedelta(0)
    ts_ns = [
        int((start_close_utc + i * step + shift).timestamp() * _NS_PER_SEC) for i in range(n_bars)
    ]
    closes = closes or [100.0 + 4.0 * math.sin(i * 0.45) + 0.1 * i for i in range(n_bars)]
    opens = [closes[0], *closes[:-1]]
    payload: dict[str, Any] = {
        "ts_event": ts_ns,
        "open": opens,
        "high": [max(o, c) + 0.5 for o, c in zip(opens, closes, strict=True)],
        "low": [min(o, c) - 0.5 for o, c in zip(opens, closes, strict=True)],
        "close": closes,
        "volume": [100.0 + float(i % 7) * 10.0 for i in range(n_bars)],
        **(aux_cols or {}),
    }
    return pl.DataFrame(payload)


def _assert_clock_parity(clk: SessionClockExpr, ts_arr: np.ndarray, tf_ns: int) -> None:
    vec = clk.evaluate_ts_ns_array(ts_arr, tf_ns)
    scalar = np.asarray([clk.evaluate_ts_ns(int(t), tf_ns) for t in ts_arr], dtype=np.bool_)
    assert np.array_equal(vec, scalar)


def _assert_val_or_nan(val: float, expected: float) -> None:
    assert math.isnan(val) if math.isnan(expected) else val == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 1. verify_parity(..., bar_timestamps="open" | "close")
# ---------------------------------------------------------------------------


def test_verify_parity_bar_timestamps_open_matches_close_and_passes_3way() -> None:
    start_close = datetime(2026, 3, 2, 1, 0, tzinfo=UTC)  # Mon 01:00Z close (00:00Z open)
    n_bars = 96  # 4 full days of 1h bars -> 24 closed 4h bars

    df_close = _make_ohlcv_df(start_close, n_bars, step_minutes=60, bar_timestamps="close")
    df_open = _make_ohlcv_df(start_close, n_bars, step_minutes=60, bar_timestamps="open")
    assert df_open["ts_event"].to_list() == [t - _HOUR_NS for t in df_close["ts_event"].to_list()]

    sess = in_session(
        tz="UTC", start="00:00", end="16:00", exclude_dates=("2026-03-02", "2026-03-04")
    )
    fast, slow, htf_mid = nt.close.ema(4), nt.close.sma(8), nt.close.sma(3).tf("4h")
    strat = (
        nt.Strategy("parity_open_ts")
        .long(enter=nt.all_of(sess, fast.crosses_above(slow)), exit=fast.crosses_below(slow))
        .size(pct_equity=0.5)
        .watch(fast=fast, slow=slow, htf_mid=htf_mid, sess=sess)
    )

    rep_close, rep_open = (
        verify_parity(
            strat,
            data={"BTC": df},
            timeframe="1h",
            warmup_bars=20,
            restart_bar=56,
            capital=100_000.0,
            bar_timestamps=cast("Any", ts_mode),
        )
        for df, ts_mode in ((df_close, "close"), (df_open, "open"))
    )
    assert isinstance(rep_open, ParityReport)
    assert rep_close.passed is True, rep_close.summary()
    assert rep_open.passed is True, rep_open.summary()
    assert rep_open.mode is StrategyMode.MODE_A
    assert rep_open.compared_bars == rep_close.compared_bars == n_bars - 20
    assert rep_open.max_abs_diff <= 1e-12 and rep_open.mismatches == ()
    assert rep_open.trade_parity_checked is True
    assert rep_open.batch_trades == rep_open.hydrated_trades == rep_close.batch_trades >= 1
    assert rep_open == rep_close

    # Mode B multi-symbol parity with bar_timestamps="open"
    df_eth_open = _make_ohlcv_df(
        start_close,
        n_bars,
        step_minutes=60,
        closes=[2000.0 + 30.0 * math.cos(i * 0.3) for i in range(n_bars)],
        bar_timestamps="open",
    )
    mode_b_strat = (
        nt.Strategy("parity_open_mode_b")
        .weights(nt.when(sess, nt.close.ret(1).clip(-0.2, 0.2)).otherwise(0.0), every="4h")
        .watch(htf_mid=htf_mid, sess=sess)
    )
    rep_b = verify_parity(
        mode_b_strat,
        data={"BTC": df_open, "ETH": df_eth_open},
        timeframe="1h",
        warmup_bars=20,
        restart_bar=56,
        bar_timestamps="open",
    )
    assert rep_b.passed is True, rep_b.summary()
    assert rep_b.mode is StrategyMode.MODE_B and rep_b.max_abs_diff <= 1e-12


def test_verify_parity_invalid_bar_timestamps_raises() -> None:
    df = _make_ohlcv_df(datetime(2026, 3, 2, 1, 0, tzinfo=UTC), 10, step_minutes=60)
    strat = nt.Strategy("bad_ts").long(enter=nt.close > 0.0).size(qty=1.0)
    with pytest.raises(InvalidExprError, match="bar_timestamps"):
        verify_parity(strat, data={"BTC": df}, timeframe="1h", bar_timestamps=cast("Any", "middle"))


# ---------------------------------------------------------------------------
# 2. SessionClockExpr / in_session Holiday & Date Exclusions
# ---------------------------------------------------------------------------


def test_in_session_exclude_dates_and_month_days_scalar_vs_vectorized_parity() -> None:
    clk = in_session(
        tz="America/New_York",
        start="00:00",
        end="23:59:59",
        exclude_dates=["2026-03-08", date(2026, 11, 1), "2026-07-03", date(2026, 7, 3)],
        exclude_month_days=[(12, 25), "01-01", "12-25", (2, 29)],
    )
    assert isinstance(clk, SessionClockExpr)
    assert clk.exclude_dates == ((2026, 3, 8), (2026, 7, 3), (2026, 11, 1))
    assert clk.exclude_month_days == ((1, 1), (2, 29), (12, 25))

    clk_equiv = in_session(
        tz="America/New_York",
        start="00:00",
        end="23:59:59",
        exclude_dates=("2026-11-01", "2026-07-03", date(2026, 3, 8)),
        exclude_month_days=("02-29", (1, 1), "12-25"),
    )
    assert clk.structural_eq(clk_equiv) and hash(clk) == hash(clk_equiv)

    # Boundary assertions in local America/New_York calendar dates (Christmas, NYD, leap, DST)
    for ts_val, expected in (
        (_ts(2025, 12, 25, 4, 59), True),  # Dec 24 23:59 EST
        (_ts(2025, 12, 25, 5, 0), False),  # Dec 25 00:00 EST (Christmas)
        (_ts(2026, 12, 25, 12, 0, tz=_NY), False),
        (_ts(2026, 12, 26, 5, 0), True),  # Dec 26 00:00 EST
        (_ts(2025, 12, 31, 23, 59, tz=_NY), True),
        (_ts(2026, 1, 1, 0, 0, tz=_NY), False),
        (_ts(2027, 1, 1, 15, 30, tz=_NY), False),
        (_ts(2027, 1, 2, 0, 0, tz=_NY), True),
        (_ts(2024, 2, 28, 12, 0, tz=_NY), True),
        (_ts(2024, 2, 29, 12, 0, tz=_NY), False),  # Leap day
        (_ts(2024, 3, 1, 12, 0, tz=_NY), True),
        (_ts(2026, 7, 3, 10, 0, tz=_NY), False),  # Exact 2026-07-03 only
        (_ts(2027, 7, 3, 10, 0, tz=_NY), True),
        (_ts(2026, 3, 8, 4, 59), True),  # DST spring-forward 2026-03-08
        (_ts(2026, 3, 8, 5, 0), False),
        (_ts(2026, 3, 8, 6, 59), False),
        (_ts(2026, 3, 8, 7, 0), False),  # 03:00 EDT transition hour
        (_ts(2026, 3, 9, 3, 59), False),
        (_ts(2026, 3, 9, 4, 0), True),
    ):
        assert clk.evaluate_ts_ns(ts_val) is expected

    # Dense grid across DST, holidays, leap day, and sub-second rounding-guard fallbacks
    windows = (
        (datetime(2024, 2, 28, 0, 0, tzinfo=UTC), 96),
        (datetime(2025, 12, 24, 0, 0, tzinfo=UTC), 96),
        (datetime(2025, 12, 31, 0, 0, tzinfo=UTC), 72),
        (datetime(2026, 3, 7, 0, 0, tzinfo=UTC), 72),
        (datetime(2026, 7, 2, 0, 0, tzinfo=UTC), 72),
        (datetime(2026, 10, 31, 0, 0, tzinfo=UTC), 72),
    )
    ts_samples = [
        int(start_dt.timestamp()) * _NS_PER_SEC + h_i * _HOUR_NS + off
        for start_dt, hours in windows
        for h_i in range(hours)
        for off in (0, 1800 * _NS_PER_SEC)
    ] + [
        _ts(2026, 3, 8, 6, 59, 59, ns=999_999_500),
        _ts(2026, 12, 25, 4, 59, 59, ns=999_999_900),
        _ts(2026, 12, 25, 5, 0, 0, ns=999_999_500),
        _ts(2026, 7, 3, 12, 0, 0, ns=999_999_500),
    ]
    arr = np.asarray(ts_samples, dtype=np.int64)
    tf_ns = 30 * _MIN_NS
    _assert_clock_parity(clk, arr, tf_ns)

    overnight_clk = in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=("02:00-05:00",),
        exclude_dates=("2026-03-08",),
        exclude_month_days=((12, 25), (1, 1)),
        sunday_start="18:00",
        skip_half_hour=True,
    )
    _assert_clock_parity(overnight_clk, arr, tf_ns)


def test_in_session_holiday_exclusions_validation() -> None:
    for kw_name, bad_val in (("exclude_dates", "2026-12-25"), ("exclude_month_days", "12-25")):
        with pytest.raises(InvalidExprError, match=kw_name):
            in_session(**cast("Any", {kw_name: bad_val}))

    bad_entries: dict[str, tuple[Any, ...]] = {
        "exclude_dates": (
            "2026-02-29",
            "2026-13-01",
            "2026/12/25",
            "2026-1-5",
            "",
            datetime(2026, 12, 25, 0, 0, tzinfo=UTC),
            12345,
            (2026, 12, 25),
        ),
        "exclude_month_days": (
            (0, 1),
            (13, 1),
            (2, 30),
            (4, 31),
            (True, 1),
            (12, False),
            "13-01",
            "02-30",
            "12/25",
            "2026-12-25",
            "",
            (12,),
            (12, 25, 1),
            999,
        ),
    }
    for kw_name, vals in bad_entries.items():
        for bad in vals:
            with pytest.raises(InvalidExprError):
                in_session(**cast("Any", {kw_name: [bad]}))

    for direct_kw in (
        {"exclude_dates": "2026-12-25"},
        {"exclude_dates": ((2026, 2, 29),)},
        {"exclude_dates": ((True, 12, 25),)},
        {"exclude_month_days": "12-25"},
        {"exclude_month_days": ((2, 30),)},
    ):
        with pytest.raises(InvalidExprError):
            SessionClockExpr(**cast("Any", direct_kw))

    for ctor in (in_session, SessionClockExpr):
        for field in ("weekdays", "exclude"):
            for bad_seq in (123, bytearray(b"01"), {0, 1}):
                with pytest.raises(InvalidExprError):
                    ctor(**cast("Any", {field: bad_seq}))

    # Out-of-range timestamps mixed with normal timestamps safely hit fallback in vectorized path
    clk = in_session(tz="America/New_York", start="09:30", end="16:00", skip_half_hour=True)
    mixed_ts = np.array(
        [-86_400 * _NS_PER_SEC, _ts(2026, 3, 2, 10, 15, tz=_NY), _ts(2026, 3, 2, 10, 30, tz=_NY)],
        dtype=np.int64,
    )
    _assert_clock_parity(clk, mixed_ts, 0)


# ---------------------------------------------------------------------------
# 3. Masked Rolling Statistics & weekday_mask on 24/7 1m -> 1d Bars
# ---------------------------------------------------------------------------


def test_weekday_mask_defaults_and_validation() -> None:
    m_closed = weekday_mask()
    assert isinstance(m_closed, SessionClockExpr) and m_closed.dtype is ExprDType.BOOL
    assert m_closed.structural_eq(
        in_session(tz="UTC", start="00:00", end="23:59:59", weekdays=(1, 2, 3, 4, 5))
    )
    assert weekday_mask(tz="America/New_York", closed_bar=False).structural_eq(
        in_session(tz="America/New_York", start="00:00", end="23:59:59", weekdays=(0, 1, 2, 3, 4))
    )

    for ts_val, expected in (
        (_ts(2026, 3, 3, 0, 0), True),  # Mon closes Tue 00:00Z
        (_ts(2026, 3, 3, 23, 59, 30), True),  # Final-minute sub-minute timestamps
        (_ts(2026, 3, 3, 23, 59, 59), True),
        (_ts(2026, 3, 7, 0, 0), True),  # Fri closes Sat 00:00Z
        (_ts(2026, 3, 8, 0, 0), False),  # Sat closes Sun 00:00Z
        (_ts(2026, 3, 9, 0, 0), False),  # Sun closes Mon 00:00Z
    ):
        assert m_closed.evaluate_ts_ns(ts_val) is expected

    for kw, match in (
        ({"closed_bar": 1}, "closed_bar"),
        ({"tz": "America/New_York", "closed_bar": True}, "closed_bar=False"),
        ({"tz": "Invalid/Zone"}, None),
    ):
        with pytest.raises(InvalidExprError, match=match):
            weekday_mask(**cast("Any", kw))


def test_masked_stats_with_weekday_mask_on_247_1m_to_1d_and_3way_parity() -> None:
    # 12 full 24/7 calendar days (Mon..Fri, Sat=9999, Sun=1, Mon..Fri); weekend outliers ignored
    day_closes = [100.0, 110.0, 130.0, 120.0, 150.0, 9999.0, 1.0, 160.0, 140.0, 180.0, 170.0, 190.0]
    n_days, bars_per_day = len(day_closes), 1440
    df_1m = _make_ohlcv_df(
        datetime(2026, 3, 2, 0, 1, tzinfo=UTC),
        n_days * bars_per_day,
        step_minutes=1,
        closes=[c for c in day_closes for _ in range(bars_per_day)],
    )

    mask, period = weekday_mask(), 3
    m_mean = masked_mean(nt.close, mask, period).tf("1d")
    m_min = masked_min(nt.close, mask, period).tf("1d")
    strat = (
        nt.Strategy("masked_247_1d")
        .long(enter=nt.close > m_mean, exit=nt.close < m_min)
        .size(pct_equity=0.25)
        .watch(
            m_mean=m_mean,
            m_sum=masked_sum(nt.close, mask, period).tf("1d"),
            m_std1=masked_std(nt.close, mask, period, ddof=1).tf("1d"),
            m_std0=masked_std(nt.close, mask, period, ddof=0).tf("1d"),
            m_max=masked_max(nt.close, mask, period).tf("1d"),
            m_min=m_min,
        )
    )

    w = nt.run(strat, data=df_1m, timeframe="1m", symbol="BTCUSDT").watched()
    assert w.height == n_days * bars_per_day

    stat_fns: dict[str, Any] = {
        "m_mean": np.mean,
        "m_sum": np.sum,
        "m_std1": lambda a: np.std(a, ddof=1),
        "m_std0": lambda a: np.std(a, ddof=0),
        "m_max": np.max,
        "m_min": np.min,
    }
    expected_windows: list[list[float] | None] = [
        None,
        None,
        [100.0, 110.0, 130.0],
        [110.0, 130.0, 120.0],
        [130.0, 120.0, 150.0],
        [130.0, 120.0, 150.0],  # Sat 9999 ignored
        [130.0, 120.0, 150.0],  # Sun 1 ignored
        [120.0, 150.0, 160.0],
        [150.0, 160.0, 140.0],
        [160.0, 140.0, 180.0],
        [140.0, 180.0, 170.0],
        [180.0, 170.0, 190.0],
    ]
    for day_i, exp_vals in enumerate(expected_windows):
        row_idx = (day_i + 1) * bars_per_day - 1
        arr_e = np.asarray(exp_vals, dtype=np.float64) if exp_vals is not None else None
        for col, fn in stat_fns.items():
            val = float(w[col][row_idx])
            if arr_e is None:
                assert math.isnan(val), f"day {day_i} col {col}"
            else:
                assert val == pytest.approx(float(fn(arr_e)))

    # 3-way parity check (batch vs hydrated vs on_save/on_load restarted) using 1h -> 1d bars
    df_1h = _make_ohlcv_df(
        datetime(2026, 3, 2, 1, 0, tzinfo=UTC),
        n_days * 24,
        step_minutes=60,
        closes=[c for c in day_closes for _ in range(24)],
    )
    report = verify_parity(
        strat,
        data={"BTC": df_1h},
        timeframe="1h",
        warmup_bars=96,
        restart_bar=168,
        capital=100_000.0,
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12 and report.mismatches == ()


def test_masked_stats_nan_handling_custom_lookback_and_on_scoping() -> None:
    aux_vals = [math.nan, 10.0, 20.0, 30.0, 40.0, math.nan, 999.0, 50.0]
    df_btc = _make_ohlcv_df(
        datetime(2026, 3, 3, 0, 0, tzinfo=UTC),
        len(aux_vals),
        step_minutes=1440,
        closes=[100.0 + i for i in range(len(aux_vals))],
        aux_cols={"oi": aux_vals},
    )
    m_tight = masked_mean(nt.oi, weekday_mask(), 3, lookback=3).on("BTC")
    m_default = masked_mean(nt.oi, weekday_mask(), 3).on("BTC")
    strat = (
        nt.Strategy("masked_nan_lb")
        .long(enter=m_default > 0.0)
        .size(qty=1.0)
        .watch(m_tight=m_tight, m_default=m_default)
    )
    w = nt.run(strat, data={"BTC": df_btc}, timeframe="1d").watched()

    expected = (
        (math.nan, math.nan),
        (math.nan, math.nan),
        (math.nan, math.nan),
        (20.0, 20.0),
        (30.0, 30.0),
        (30.0, math.nan),
        (30.0, math.nan),
        (40.0, math.nan),
    )
    for i, (exp_def, exp_tight) in enumerate(expected):
        _assert_val_or_nan(float(w["m_default"][i]), exp_def)
        _assert_val_or_nan(float(w["m_tight"][i]), exp_tight)


def test_masked_stats_input_validation() -> None:
    mask = weekday_mask()
    bad_calls: tuple[tuple[Any, Any, Any, dict[str, Any]], ...] = (
        (1.0, mask, 5, {}),
        (mask, mask, 5, {}),
        (nt.close, True, 5, {}),
        (nt.close, nt.close, 5, {}),
        (nt.close, mask, 0, {}),
        (nt.close, mask, True, {}),
        (nt.close, mask, 5, {"lookback": 4}),
        (nt.close, mask, 5, {"lookback": True}),
    )
    for fn in (masked_mean, masked_sum, masked_std, masked_max, masked_min):
        fn_any = cast("Any", fn)
        for src, where, period, kw in bad_calls:
            with pytest.raises(InvalidExprError):
                fn_any(src, where, period, **kw)

    for period, ddof in ((1, 1), (5, 2), (5, True)):
        with pytest.raises(InvalidExprError):
            masked_std(nt.close, mask, period, ddof=cast("Any", ddof))

    assert masked_std(nt.close, mask, 1, ddof=0).dtype is ExprDType.FLOAT


def test_masked_stats_ignore_pos_and_neg_infinity_identically_to_nan() -> None:
    sig_vals = [10.0, 20.0, float("inf"), float("-inf"), 30.0, 40.0]
    df = _make_ohlcv_df(
        datetime(2026, 3, 3, 0, 0, tzinfo=UTC),
        len(sig_vals),
        step_minutes=1440,
        closes=[100.0 + i for i in range(len(sig_vals))],
        aux_cols={"sig": sig_vals},
    )
    always, sig = nt.close > 0.0, nt.stream("sig")
    strat = (
        nt.Strategy("masked_inf_guard")
        .long(enter=nt.close < 0.0)
        .size(qty=1.0)
        .watch(
            m_mean=masked_mean(sig, always, 2),
            m_sum=masked_sum(sig, always, 2),
            m_std=masked_std(sig, always, 2, ddof=1),
            m_max=masked_max(sig, always, 2),
            m_min=masked_min(sig, always, 2),
            m_tight=masked_mean(sig, always, 2, lookback=2),
        )
    )
    w = nt.run(strat, data={"BTC": df}, timeframe="1d").watched()

    assert math.isnan(float(w["m_mean"][0]))
    for idx in (1, 2, 3):
        for col, exp in (
            ("m_mean", 15.0),
            ("m_sum", 30.0),
            ("m_std", math.sqrt(50.0)),
            ("m_max", 20.0),
            ("m_min", 10.0),
        ):
            assert float(w[col][idx]) == pytest.approx(exp)
    assert float(w["m_mean"][4]) == pytest.approx(25.0)
    assert float(w["m_mean"][5]) == pytest.approx(35.0)

    for idx, exp in (
        (1, 15.0),
        (2, math.nan),
        (3, math.nan),
        (4, math.nan),
        (5, 35.0),
    ):
        _assert_val_or_nan(float(w["m_tight"][idx]), exp)
