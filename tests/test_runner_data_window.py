"""Tests for causal [start, end] window slicing on explicit user data in nt.run() / nt.sweep()."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest

import naughty as nt
from naughty.adapters.base import AdapterCapabilities, BaseAdapter
from naughty.expr import CompilationError, InvalidExprError
from naughty.runner.data import (
    _parse_time_bound_ns,
    _parse_window_bounds_ns,
    _prepare_dataset,
    _slice_bar_series,
    normalize_ohlcv_frame,
)
from naughty.runner.venues import PRESET_VENUES
from naughty.streams import AdapterDataBundle
from naughty.ta import sma

_NS_PER_SEC = 1_000_000_000
_DAY_NS = 86_400 * _NS_PER_SEC
_FIVE_MIN_NS = 5 * 60 * _NS_PER_SEC


def _utc_ns(dt: datetime) -> int:
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt_utc - epoch
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SEC + delta.microseconds * 1_000


def _make_5m_frame(
    start_dt: datetime,
    n_bars: int,
    *,
    base_price: float = 100.0,
    slope: float = 0.25,
    symbol: str | None = None,
    with_aux: bool = False,
    day_price_offsets: dict[date, float] | None = None,
) -> pl.DataFrame:
    timestamps = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]
    closes: list[float] = []
    for i, ts in enumerate(timestamps):
        offset = day_price_offsets.get(ts.date(), 0.0) if day_price_offsets else 0.0
        # Deterministic gentle oscillation + trend so strategies trade across days
        wave = 2.0 * np.sin(i / 6.0)
        closes.append(round(base_price + offset + slope * (i % 48) + float(wave), 4))
    opens = [round(c - 0.1, 4) for c in closes]
    highs = [round(c + 0.5, 4) for c in closes]
    lows = [round(c - 0.5, 4) for c in closes]
    vols = [10.0 + float(i % 20) for i in range(n_bars)]

    cols: dict[str, Any] = {
        "timestamp": timestamps,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    }
    if symbol is not None:
        cols["symbol"] = [symbol] * n_bars
    if with_aux:
        cols["oi"] = [1_000.0 + float(i) * 10.0 for i in range(n_bars)]
        cols["funding"] = [0.0001 * float((i % 12) - 5) for i in range(n_bars)]
        cols["liq_buy_usd"] = [500.0 + float(i) * 5.0 for i in range(n_bars)]
    return pl.DataFrame(cols)


@dataclass(frozen=True)
class _DummyTick:
    ts_event: int
    price: float


class _StaticRefAdapter(BaseAdapter):
    """Test adapter returning daily reference bars (including pre-start warmup bars)."""

    _name = "static_ref"

    def __init__(self, ref_df: pl.DataFrame, *, ticks: dict[str, list[Any]] | None = None) -> None:
        self._ref_df = ref_df
        self._ticks = ticks or {}
        self.seen_bounds: list[tuple[str | None, str | None]] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            tradeable=False,
            symbols=frozenset({"SPY"}),
        )

    def load_backtest(
        self,
        plan: object | None,
        *,
        timeframe: str,
        symbols: object = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle:
        del plan, timeframe, symbols
        self.seen_bounds.append((start, end))
        return AdapterDataBundle(
            bars={"SPY": {"1d": self._ref_df}},
            reference_symbols=frozenset({"SPY"}),
            ticks=self._ticks,
        )


# --- 1. Time Bound Parsing & Validation ---


def test_parse_time_bound_ns_date_datetime_and_iso_variants() -> None:
    d_start = _utc_ns(datetime(2026, 8, 5, 0, 0, 0, tzinfo=UTC))
    d_end = d_start + _DAY_NS - 1

    # Date-only string: start=00:00:00.000000000 UTC, end=23:59:59.999999999 UTC
    assert _parse_time_bound_ns("2026-08-05", bound="start") == d_start
    assert _parse_time_bound_ns("2026-08-05", bound="end") == d_end
    assert _parse_time_bound_ns(" 2026-08-05 ", bound="end") == d_end

    # Exact datetime.date (not datetime)
    assert _parse_time_bound_ns(date(2026, 8, 5), bound="start") == d_start
    assert _parse_time_bound_ns(date(2026, 8, 5), bound="end") == d_end

    # Exact datetime (UTC aware, naive treated as UTC, non-UTC offset converted to UTC)
    dt_midnight_utc = datetime(2026, 8, 5, 0, 0, 0, tzinfo=UTC)
    assert _parse_time_bound_ns(dt_midnight_utc, bound="start") == d_start
    assert _parse_time_bound_ns(dt_midnight_utc, bound="end") == d_start

    dt_naive = datetime(2026, 8, 5, 12, 30, 0)  # noqa: DTZ001 - intentional naive UTC test
    expected_1230 = _utc_ns(datetime(2026, 8, 5, 12, 30, 0, tzinfo=UTC))
    assert _parse_time_bound_ns(dt_naive, bound="start") == expected_1230
    assert _parse_time_bound_ns(dt_naive, bound="end") == expected_1230

    dt_edt = datetime(2026, 8, 5, 8, 30, 0, tzinfo=timezone(timedelta(hours=-4)))
    assert _parse_time_bound_ns(dt_edt, bound="start") == expected_1230

    # Full ISO-8601 strings with Z, explicit offset, and nanosecond precision
    assert _parse_time_bound_ns("2026-08-05T00:00:00Z", bound="start") == d_start
    assert _parse_time_bound_ns("2026-08-05T00:00:00Z", bound="end") == d_start
    assert _parse_time_bound_ns("2026-08-05T12:30:00+00:00", bound="end") == expected_1230
    assert _parse_time_bound_ns("2026-08-05T08:30:00-04:00", bound="start") == expected_1230
    assert _parse_time_bound_ns("2026-08-05 12:30:00", bound="start") == expected_1230
    assert _parse_time_bound_ns("2026-08-05T23:59:59.999999999Z", bound="end") == d_end

    # Same-day date range covers the entire UTC day
    s_ns, e_ns = _parse_window_bounds_ns("2026-08-05", "2026-08-05")
    assert s_ns == d_start
    assert e_ns == d_end


def test_parse_window_bounds_validation_errors() -> None:
    with pytest.raises(InvalidExprError, match="start"):
        _parse_window_bounds_ns("2026-08-06", "2026-08-05")

    with pytest.raises(InvalidExprError, match="start"):
        _parse_window_bounds_ns("2026-08-05T12:00:01Z", "2026-08-05T12:00:00Z")

    for bad in (
        "",
        "   ",
        "not-a-date",
        "2026/08/05",
        "2026-02-30",
        "2026-08-05T25:00:00Z",
        "2026-08-05T12:00:00.1234567890Z",
        12345,
        True,
    ):
        with pytest.raises(InvalidExprError):
            _parse_time_bound_ns(cast("Any", bad), bound="start")


# --- 2. BarArraySeries, Ticks, Nested TF, Pandas, and Combined Adapter Slicing ---


def test_slice_bar_series_and_prepare_dataset_aux_ticks_nested_and_pandas() -> None:
    # 3 full days of 5m bars: 2026-08-04, 2026-08-05, 2026-08-06
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    df = _make_5m_frame(start_dt, n_bars=3 * 288, with_aux=True)

    series = normalize_ohlcv_frame(df, timeframe="5m")
    s_ns, e_ns = _parse_window_bounds_ns("2026-08-05", "2026-08-05")
    sliced = _slice_bar_series(series, start_ns=s_ns, end_ns=e_ns)
    assert len(sliced) == 288
    assert int(sliced.ts_event[0]) == _utc_ns(datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
    assert int(sliced.ts_event[-1]) == _utc_ns(datetime(2026, 8, 5, 23, 55, tzinfo=UTC))
    # Every aux column is sliced and aligned to the exact same [288:576] rows
    for aux_name in ("oi", "funding", "liq_buy_usd"):
        np.testing.assert_array_equal(sliced.aux[aux_name], series.aux[aux_name][288:576])

    # Direct BarArraySeries + user ticks_by_symbol slicing in _prepare_dataset
    ticks = [
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 4, 23, 59, tzinfo=UTC)), price=99.0),
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 5, 0, 0, tzinfo=UTC)), price=100.0),
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 5, 12, 0, tzinfo=UTC)), price=101.0),
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 6, 0, 0, tzinfo=UTC)), price=102.0),
    ]
    ds_series = _prepare_dataset(
        series,
        timeframe="5m",
        required_timeframes=("5m", "15m"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        ticks_by_symbol={"BTC": ticks},
        start="2026-08-05",
        end="2026-08-05",
    )
    assert len(ds_series.bars_by_symbol_tf["BTC"]["5m"]) == 288
    assert [t.price for t in ds_series.ticks_by_symbol["BTC"]] == [100.0, 101.0]
    # Derived 15m bars strictly inside [start, end]
    htf_15m = ds_series.bars_by_symbol_tf["BTC"]["15m"]
    assert len(htf_15m) > 0
    assert s_ns is not None and e_ns is not None
    assert int(htf_15m.ts_event[0]) >= s_ns
    assert int(htf_15m.ts_event[-1]) <= e_ns

    # Nested timeframe mapping slices BOTH base and pre-supplied HTF series
    df_15m = _make_5m_frame(start_dt, n_bars=3 * 96).with_columns(
        pl.Series(
            "timestamp",
            [start_dt + timedelta(minutes=15 * i) for i in range(3 * 96)],
        )
    )
    ds_nested = _prepare_dataset(
        {"BTC": {"5m": df, "15m": df_15m}},
        timeframe="5m",
        required_timeframes=("5m", "15m"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        start="2026-08-05T01:00:00Z",
        end="2026-08-05T03:00:00Z",
    )
    assert len(ds_nested.bars_by_symbol_tf["BTC"]["5m"]) == 25  # 01:00..03:00 inclusive
    assert len(ds_nested.bars_by_symbol_tf["BTC"]["15m"]) == 9  # 01:00..03:00 inclusive

    # Pandas DataFrame input also respects start/end
    pdf = pd.DataFrame(
        {
            "timestamp": df["timestamp"].to_list(),
            "open": df["open"].to_list(),
            "high": df["high"].to_list(),
            "low": df["low"].to_list(),
            "close": df["close"].to_list(),
            "volume": df["volume"].to_list(),
        }
    )
    ds_pd = _prepare_dataset(
        pdf,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start=date(2026, 8, 5),
        end=date(2026, 8, 5),
    )
    assert len(ds_pd.bars_by_symbol_tf["BTC"]["5m"]) == 288


# --- 3. End-to-End nt.run() Tests ---


def test_run_single_symbol_date_iso_datetime_start_only_and_end_only() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    full_df = _make_5m_frame(
        start_dt,
        n_bars=3 * 288,
        day_price_offsets={
            date(2026, 8, 4): -20.0,
            date(2026, 8, 5): 0.0,
            date(2026, 8, 6): 30.0,
        },
    )

    strat = (
        nt.Strategy("window_single")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )

    # A. Date-only full UTC day: start="2026-08-05", end="2026-08-05"
    day5_df = full_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )
    res_win = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    res_ref = nt.run(strat, data=day5_df, timeframe="5m", symbol="BTC")
    assert res_win.final_equity == pytest.approx(res_ref.final_equity)
    assert res_win.equity_curve().equals(res_ref.equity_curve())
    assert res_win.trades().drop("position_id").equals(res_ref.trades().drop("position_id"))
    assert res_win.equity_curve().height == 288

    # B. Exact date objects match date-only strings identically
    res_date_obj = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start=date(2026, 8, 5),
        end=date(2026, 8, 5),
    )
    assert res_date_obj.equity_curve().equals(res_ref.equity_curve())

    # C. ISO-8601 Z / +00:00 sub-day window (exact inclusive endpoints)
    sub_start = datetime(2026, 8, 5, 4, 0, tzinfo=UTC)
    sub_end = datetime(2026, 8, 5, 12, 0, tzinfo=UTC)
    sub_df = full_df.filter((pl.col("timestamp") >= sub_start) & (pl.col("timestamp") <= sub_end))
    res_iso = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05T04:00:00Z",
        end="2026-08-05T12:00:00+00:00",
    )
    res_sub_ref = nt.run(strat, data=sub_df, timeframe="5m", symbol="BTC")
    assert res_iso.equity_curve().equals(res_sub_ref.equity_curve())
    assert res_iso.trades().drop("position_id").equals(res_sub_ref.trades().drop("position_id"))
    assert res_iso.equity_curve().height == sub_df.height
    assert int(res_iso.equity_curve()["ts_event"][0]) == _utc_ns(sub_start)
    assert int(res_iso.equity_curve()["ts_event"][-1]) == _utc_ns(sub_end)

    # Naive datetime treated as UTC matches ISO-8601 Z identically
    res_naive_dt = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start=datetime(2026, 8, 5, 4, 0),  # noqa: DTZ001 - intentional naive UTC test
        end=datetime(2026, 8, 5, 12, 0),  # noqa: DTZ001 - intentional naive UTC test
    )
    assert res_naive_dt.equity_curve().equals(res_sub_ref.equity_curve())

    # D. start-only window
    start_only_df = full_df.filter(pl.col("timestamp") >= datetime(2026, 8, 6, 0, 0, tzinfo=UTC))
    res_start_only = nt.run(strat, data=full_df, timeframe="5m", symbol="BTC", start="2026-08-06")
    res_start_only_ref = nt.run(strat, data=start_only_df, timeframe="5m", symbol="BTC")
    assert res_start_only.equity_curve().equals(res_start_only_ref.equity_curve())
    assert res_start_only.equity_curve().height == 288

    # E. end-only window
    end_only_df = full_df.filter(
        pl.col("timestamp") <= datetime(2026, 8, 4, 23, 59, 59, 999999, tzinfo=UTC)
    )
    res_end_only = nt.run(strat, data=full_df, timeframe="5m", symbol="BTC", end="2026-08-04")
    res_end_only_ref = nt.run(strat, data=end_only_df, timeframe="5m", symbol="BTC")
    assert res_end_only.equity_curve().equals(res_end_only_ref.equity_curve())
    assert res_end_only.equity_curve().height == 288


def test_run_multi_symbol_mapping_and_stacked_frame() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    btc_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=200.0, slope=0.3)
    eth_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=50.0, slope=-0.1)

    strat = nt.Strategy("window_multi").weights(
        (nt.close / sma(nt.close, 4) - 1.0).cs.demean().cs.scale(1.0),
        every="1h",
    )

    s_dt = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
    e_dt = datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC)
    btc_day5 = btc_df.filter((pl.col("timestamp") >= s_dt) & (pl.col("timestamp") <= e_dt))
    eth_day5 = eth_df.filter((pl.col("timestamp") >= s_dt) & (pl.col("timestamp") <= e_dt))

    res_map_win = nt.run(
        strat,
        data={"BTC": btc_df, "ETH": eth_df},
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
    )
    res_map_ref = nt.run(strat, data={"BTC": btc_day5, "ETH": eth_day5}, timeframe="5m")
    assert res_map_win.final_equity == pytest.approx(res_map_ref.final_equity)
    assert res_map_win.equity_curve().equals(res_map_ref.equity_curve())

    # Stacked Polars DataFrame with "symbol" column
    stacked_df = pl.concat(
        [
            btc_df.with_columns(pl.lit("BTC").alias("symbol")),
            eth_df.with_columns(pl.lit("ETH").alias("symbol")),
        ]
    )
    res_stacked_win = nt.run(
        strat,
        data=stacked_df,
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_stacked_win.equity_curve().equals(res_map_ref.equity_curve())


def test_run_multi_timeframe_causal_slicing_before_resampling() -> None:
    # Make day 4 have wildly different prices (10_000) and day 6 have 20_000 so any
    # pre-slicing HTF leakage into day 5's close.tf("15m") would immediately show up!
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    full_df = _make_5m_frame(
        start_dt,
        n_bars=3 * 288,
        base_price=100.0,
        day_price_offsets={
            date(2026, 8, 4): 10_000.0,
            date(2026, 8, 5): 0.0,
            date(2026, 8, 6): 20_000.0,
        },
    )
    day5_df = full_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )

    htf_close = nt.close.tf("15m")
    strat = (
        nt.Strategy("window_mtf")
        .long(enter=nt.close > htf_close, exit=nt.close < htf_close)
        .size(pct_equity=0.5)
        .watch(htf_close=htf_close)
    )

    res_win = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    res_ref = nt.run(strat, data=day5_df, timeframe="5m", symbol="BTC")

    assert res_win.equity_curve().equals(res_ref.equity_curve())
    assert res_win.watched().equals(res_ref.watched())
    # Verify NO day-4 (10_000+) or day-6 (20_000+) value leaked into close.tf("15m")
    watched_vals = res_win.watched()["htf_close"].drop_nulls().drop_nans()
    assert watched_vals.len() > 0
    assert float(np.max(watched_vals.to_numpy())) < 500.0


def test_run_aux_columns_preserved_and_aligned() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    full_df = _make_5m_frame(start_dt, n_bars=3 * 288, with_aux=True)
    # Inject extreme aux values outside the window and distinct values inside the window
    win_start = datetime(2026, 8, 5, 2, 0, tzinfo=UTC)
    win_end = datetime(2026, 8, 5, 10, 0, tzinfo=UTC)
    full_df = full_df.with_columns(
        pl.when((pl.col("timestamp") >= win_start) & (pl.col("timestamp") <= win_end))
        .then(pl.col("oi"))
        .otherwise(pl.lit(999_999.0))
        .alias("oi")
    )
    sliced_df = full_df.filter(
        (pl.col("timestamp") >= win_start) & (pl.col("timestamp") <= win_end)
    )

    strat = (
        nt.Strategy("window_aux")
        .long(enter=nt.oi > sma(nt.oi, 4), exit=nt.oi < sma(nt.oi, 4))
        .size(pct_equity=0.5)
        .watch(oi_val=nt.oi, fr_val=nt.funding, liq_val=nt.liq_buy_usd)
    )

    res_win = nt.run(
        strat,
        data=full_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05T02:00:00Z",
        end="2026-08-05T10:00:00Z",
    )
    res_ref = nt.run(strat, data=sliced_df, timeframe="5m", symbol="BTC")

    assert res_win.equity_curve().equals(res_ref.equity_curve())
    assert res_win.watched().equals(res_ref.watched())
    # Exact 1-to-1 aux alignment with sliced DataFrame
    np.testing.assert_allclose(
        res_win.watched()["oi_val"].to_numpy(),
        sliced_df["oi"].to_numpy(),
    )
    np.testing.assert_allclose(
        res_win.watched()["fr_val"].to_numpy(),
        sliced_df["funding"].to_numpy(),
    )
    np.testing.assert_allclose(
        res_win.watched()["liq_val"].to_numpy(),
        sliced_df["liq_buy_usd"].to_numpy(),
    )


def test_run_combined_adapter_and_data_leaves_adapter_bars_untouched() -> None:
    # Adapter supplies SPY daily bar BEFORE start (2026-08-04 20:00 UTC) as causal warmup
    spy_df = pl.DataFrame(
        {
            "timestamp": [
                datetime(2026, 8, 4, 20, 0, tzinfo=UTC),
                datetime(2026, 8, 5, 20, 0, tzinfo=UTC),
            ],
            "open": [500.0, 510.0],
            "high": [505.0, 515.0],
            "low": [495.0, 505.0],
            "close": [502.0, 512.0],
            "volume": [1_000.0, 1_100.0],
        }
    )
    adapter = _StaticRefAdapter(spy_df)

    # User data supplies 3 days of BTC 5m bars
    btc_full = _make_5m_frame(datetime(2026, 8, 4, 0, 0, tzinfo=UTC), n_bars=3 * 288)

    strat = (
        nt.Strategy("combined_adapter_data")
        .use(adapter)
        .long(enter=nt.close.on("SPY") > 500.0, exit=False)
        .size(pct_equity=0.5)
        .watch(spy_close=nt.close.on("SPY"))
    )

    res = nt.run(
        strat,
        data=btc_full,
        timeframe="5m",
        symbol="BTC",
        start=date(2026, 8, 5),
        end=date(2026, 8, 5),
    )
    # Adapter received ISO-formatted bounds
    assert adapter.seen_bounds == [("2026-08-05", "2026-08-05")]
    # User BTC data was sliced to exactly day 5 (288 bars)
    assert res.equity_curve().height == 288
    # Because adapter's SPY bars were NOT sliced away, SPY's 2026-08-04 close (502.0) is
    # causally available at the very first BTC bar of 2026-08-05 00:00 UTC!
    watched = res.watched()
    assert float(watched["spy_close"][0]) == pytest.approx(502.0)
    assert float(watched["spy_close"][-1]) == pytest.approx(512.0)


# --- 4. End-to-End nt.sweep() Tests ---


def test_sweep_respects_start_and_end_single_and_multi_symbol() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    btc_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=100.0, slope=0.2)
    eth_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=50.0, slope=-0.15)

    win_start = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
    win_end = datetime(2026, 8, 5, 12, 0, tzinfo=UTC)
    btc_sub = btc_df.filter((pl.col("timestamp") >= win_start) & (pl.col("timestamp") <= win_end))

    @nt.strategy
    def sma_sweep(fast: Annotated[int, nt.Range(3, 6, 3)] = 3) -> nt.Strategy:
        return (
            nt.Strategy("sma_sweep")
            .long(enter=nt.close > sma(nt.close, fast), exit=nt.close < sma(nt.close, fast))
            .size(pct_equity=0.5)
        )

    sw_win = nt.sweep(
        sma_sweep,
        data=btc_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05T00:00:00Z",
        end="2026-08-05T12:00:00Z",
        max_workers=1,
    )
    sw_ref = nt.sweep(sma_sweep, data=btc_sub, timeframe="5m", symbol="BTC", max_workers=1)
    assert len(sw_win.results) == len(sw_ref.results) == 2
    for r_win, r_ref in zip(sw_win.results, sw_ref.results, strict=True):
        assert r_win.final_equity == pytest.approx(r_ref.final_equity)
        assert r_win.equity_curve().equals(r_ref.equity_curve())

    # Multi-symbol sweep with date-only strings
    @nt.strategy
    def cs_sweep(lookback: Annotated[int, nt.Range(2, 4, 2)] = 2) -> nt.Strategy:
        return nt.Strategy("cs_sweep").weights(
            (nt.close / sma(nt.close, lookback) - 1.0).cs.demean().cs.scale(1.0),
            every="1h",
        )

    btc_day5 = btc_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )
    eth_day5 = eth_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )
    sw_multi_win = nt.sweep(
        cs_sweep,
        data={"BTC": btc_df, "ETH": eth_df},
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    sw_multi_ref = nt.sweep(
        cs_sweep,
        data={"BTC": btc_day5, "ETH": eth_day5},
        timeframe="5m",
        max_workers=1,
    )
    for r_win, r_ref in zip(sw_multi_win.results, sw_multi_ref.results, strict=True):
        assert r_win.equity_curve().equals(r_ref.equity_curve())


# --- 5. Error Cases in nt.run() and nt.sweep() ---


def test_run_and_sweep_window_error_cases() -> None:
    df = _make_5m_frame(datetime(2026, 8, 5, 0, 0, tzinfo=UTC), n_bars=48)
    strat = nt.Strategy("err_strat").long(enter=nt.close > 0, exit=False).size(pct_equity=0.5)

    @nt.strategy
    def err_tmpl(n: Annotated[int, nt.Range(2, 2, 1)] = 2) -> nt.Strategy:
        return (
            nt.Strategy("err_tmpl")
            .long(enter=nt.close > sma(nt.close, n), exit=False)
            .size(pct_equity=0.5)
        )

    # start > end -> InvalidExprError
    with pytest.raises(InvalidExprError, match="start"):
        nt.run(strat, data=df, timeframe="5m", symbol="BTC", start="2026-08-06", end="2026-08-05")
    with pytest.raises(InvalidExprError, match="start"):
        nt.sweep(
            err_tmpl,
            data=df,
            timeframe="5m",
            symbol="BTC",
            start="2026-08-06",
            end="2026-08-05",
            max_workers=1,
        )

    # Malformed start/end -> InvalidExprError
    with pytest.raises(InvalidExprError, match="Invalid start"):
        nt.run(strat, data=df, timeframe="5m", symbol="BTC", start="not-a-timestamp")
    with pytest.raises(InvalidExprError, match="Invalid end"):
        nt.run(strat, data=df, timeframe="5m", symbol="BTC", end="2026/08/05")
    with pytest.raises(InvalidExprError, match="Invalid end"):
        nt.sweep(err_tmpl, data=df, timeframe="5m", symbol="BTC", end="bad-end", max_workers=1)

    # Empty sliced window -> CompilationError
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        nt.run(strat, data=df, timeframe="5m", symbol="BTC", start="2026-09-01", end="2026-09-02")
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        nt.run(
            strat,
            data=df,
            timeframe="5m",
            symbol="BTC",
            start="2026-08-05T00:01:00Z",
            end="2026-08-05T00:04:00Z",
        )
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        nt.sweep(
            err_tmpl,
            data=df,
            timeframe="5m",
            symbol="BTC",
            start="2026-09-01",
            end="2026-09-02",
            max_workers=1,
        )

    # Multi-symbol where one tradable symbol has 0 bars in window -> CompilationError
    df_day4_only = _make_5m_frame(datetime(2026, 8, 4, 0, 0, tzinfo=UTC), n_bars=48)
    multi_strat = nt.Strategy("err_multi").weights(nt.close.cs.scale(1.0), every="1h")
    with pytest.raises(CompilationError, match="ETH"):
        nt.run(
            multi_strat,
            data={"BTC": df, "ETH": df_day4_only},
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
        )
