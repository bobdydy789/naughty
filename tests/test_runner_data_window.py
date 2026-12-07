"""Tests for causal [start, end] window slicing on explicit user data in nt.run() / nt.sweep()."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.model import Bar, InstrumentId, QuoteTick
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from naughty.adapters.base import AdapterCapabilities, BaseAdapter
from naughty.expr import CompilationError, InvalidExprError
from naughty.runner.data import (
    BarArraySeries,
    _format_adapter_bound,
    _parse_time_bound_ns,
    _parse_window_bounds_ns,
    _prepare_dataset,
    _prepare_execution_dataset,
    _slice_bar_series,
    _slice_ticks_window,
    _validate_or_normalize_bar_series,
    normalize_ohlcv_frame,
    series_to_nautilus_bars,
)
from naughty.runner.venues import PRESET_VENUES, build_synthetic_instrument, make_bar_type
from naughty.streams import AdapterDataBundle
from naughty.ta import sma

if TYPE_CHECKING:
    from pathlib import Path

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


# --- 6. Hardening: Nanoseconds, Adapter/Data Overrides, Causality & All Data Shapes ---


@dataclass(frozen=True)
class _DummyLatencyTick:
    ts_event: int
    ts_init: int
    price: float
    instrument_id: InstrumentId | None = None


class _MultiSymTickAndHtfAdapter(BaseAdapter):
    """Adapter supplying both a tradable symbol (with HTFs + ticks) and a reference symbol."""

    _name = "multi_sym_tick_htf"

    def __init__(
        self,
        *,
        btc_5m: pl.DataFrame,
        btc_15m: pl.DataFrame,
        spy_1d: pl.DataFrame,
        btc_ticks: list[Any],
        spy_ticks: list[Any],
    ) -> None:
        self._btc_5m = btc_5m
        self._btc_15m = btc_15m
        self._spy_1d = spy_1d
        self._btc_ticks = btc_ticks
        self._spy_ticks = spy_ticks
        self.seen_bounds: list[tuple[str | None, str | None]] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            tradeable=True,
            resolutions=frozenset({"bar", "tick"}),
            symbols=frozenset({"BTC", "SPY"}),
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
            bars={
                "BTC": {"5m": self._btc_5m, "15m": self._btc_15m},
                "SPY": {"1d": self._spy_1d},
            },
            tradeable_symbols=frozenset({"BTC"}),
            reference_symbols=frozenset({"SPY"}),
            ticks={"BTC": list(self._btc_ticks), "SPY": list(self._spy_ticks)},
        )


def test_pandas_timestamp_nanosecond_precision_and_nat_rejection() -> None:
    base_ns = _utc_ns(datetime(2026, 8, 5, 12, 0, 0, tzinfo=UTC))
    expected_ns = base_ns + 123_456_789

    ts_utc = pd.Timestamp("2026-08-05T12:00:00.123456789Z")
    ts_naive = pd.Timestamp("2026-08-05 12:00:00.123456789")
    ts_edt = pd.Timestamp("2026-08-05 08:00:00.123456789", tz="America/New_York")
    assert isinstance(ts_utc, pd.Timestamp)
    assert isinstance(ts_naive, pd.Timestamp)
    assert isinstance(ts_edt, pd.Timestamp)
    for bound_kind in ("start", "end"):
        b_lit = cast("Any", bound_kind)
        assert _parse_time_bound_ns(ts_utc, bound=b_lit) == expected_ns
        assert _parse_time_bound_ns(ts_naive, bound=b_lit) == expected_ns
        assert _parse_time_bound_ns(ts_edt, bound=b_lit) == expected_ns

    with pytest.raises(InvalidExprError, match="NaT"):
        _parse_time_bound_ns(cast("Any", pd.NaT), bound="start")
    with pytest.raises(InvalidExprError, match="NaT"):
        _format_adapter_bound(cast("Any", pd.NaT))

    # Boundary slicing with pd.Timestamp preserving exact 1..999 ns
    ns_stamps = [base_ns + i * _FIVE_MIN_NS + 123_456_789 for i in range(6)]
    pdf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ns_stamps, unit="ns", utc=True),
            "open": [100.0 + i for i in range(6)],
            "high": [101.0 + i for i in range(6)],
            "low": [99.0 + i for i in range(6)],
            "close": [100.5 + i for i in range(6)],
            "volume": [10.0] * 6,
        }
    )
    ds_inc = _prepare_dataset(
        pdf,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start=pdf["timestamp"].iloc[1],
        end=pdf["timestamp"].iloc[4],
    )
    np.testing.assert_array_equal(
        ds_inc.bars_by_symbol_tf["BTC"]["5m"].ts_event,
        np.asarray(ns_stamps[1:5], dtype=np.int64),
    )

    # Subtracting 1 single nanosecond from end drops bar 4; adding 1 ns to start drops bar 1
    ds_tight = _prepare_dataset(
        pdf,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start=pdf["timestamp"].iloc[1] + pd.Timedelta(1, unit="ns"),
        end=pdf["timestamp"].iloc[4] - pd.Timedelta(1, unit="ns"),
    )
    np.testing.assert_array_equal(
        ds_tight.bars_by_symbol_tf["BTC"]["5m"].ts_event,
        np.asarray(ns_stamps[2:4], dtype=np.int64),
    )


def test_format_adapter_bound_string_and_datetime_parity() -> None:
    edt = timezone(timedelta(hours=-4))
    dt_edt = datetime(2026, 8, 4, 21, 0, 0, tzinfo=edt)
    assert _format_adapter_bound(dt_edt) == "2026-08-05T01:00:00+00:00"
    assert _format_adapter_bound(" 2026-08-04T21:00:00-04:00 ") == "2026-08-05T01:00:00+00:00"
    assert _format_adapter_bound("2026-08-04T21:00:00-0400") == "2026-08-05T01:00:00+00:00"
    assert _format_adapter_bound("2026-08-05 01:00:00") == "2026-08-05T01:00:00+00:00"
    assert _format_adapter_bound("2026-08-05T00:00:00,500Z") == ("2026-08-05T00:00:00.500000+00:00")
    assert _format_adapter_bound(" 2026-08-05 ") == _format_adapter_bound(date(2026, 8, 5))
    ts_bound_edt = pd.Timestamp("2026-08-04T21:00:00.123456789-04:00")
    assert isinstance(ts_bound_edt, pd.Timestamp)
    assert _format_adapter_bound("2026-08-04T21:00:00.123456789-04:00") == _format_adapter_bound(
        ts_bound_edt
    )


def test_combined_adapter_and_data_override_slices_overridden_ticks_and_htfs_only() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    user_btc_5m = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=100.0)
    # Poison adapter's BTC 5m and 15m frames with 99_999 prices so any stale adapter HTF shows up
    adapter_btc_5m = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=99_999.0)
    adapter_btc_15m = _make_5m_frame(start_dt, n_bars=3 * 96, base_price=99_999.0).with_columns(
        pl.Series("timestamp", [start_dt + timedelta(minutes=15 * i) for i in range(3 * 96)])
    )
    spy_1d = pl.DataFrame(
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

    t_before = _utc_ns(datetime(2026, 8, 5, 0, 30, tzinfo=UTC))
    t_inside = _utc_ns(datetime(2026, 8, 5, 2, 0, tzinfo=UTC))
    t_after = _utc_ns(datetime(2026, 8, 5, 6, 0, tzinfo=UTC))
    btc_ticks = [
        _DummyTick(ts_event=t_before, price=1.0),
        _DummyTick(ts_event=t_inside, price=2.0),
        _DummyTick(ts_event=t_after, price=3.0),
    ]
    spy_ticks = [
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 4, 20, 0, tzinfo=UTC)), price=502.0),
        _DummyTick(ts_event=t_inside, price=505.0),
    ]

    adapter = _MultiSymTickAndHtfAdapter(
        btc_5m=adapter_btc_5m,
        btc_15m=adapter_btc_15m,
        spy_1d=spy_1d,
        btc_ticks=btc_ticks,
        spy_ticks=spy_ticks,
    )
    strat = (
        nt.Strategy("override_check")
        .use(adapter)
        .long(
            enter=nt.all_of(nt.close > nt.close.tf("15m"), nt.close.on("SPY") > 500.0), exit=False
        )
        .size(pct_equity=0.5)
    )
    pre_plan = strat.inspect(timeframe="5m", symbol="BTC")
    ds = _prepare_execution_dataset(
        user_btc_5m,
        adapters=strat.adapters,
        plan=pre_plan,
        timeframe="5m",
        required_timeframes=pre_plan.timeframes,
        referenced_symbols=pre_plan.referenced_symbols,
        base_reference_symbols=frozenset(pre_plan.reference_symbols),
        symbol="BTC",
        symbols=None,
        instruments=None,
        start=" 2026-08-04T21:00:00-04:00 ",  # -> 2026-08-05T01:00:00+00:00 UTC
        end="2026-08-05T03:00:00Z",
        venue=None,
        fees=None,
        bar_timestamps="close",
    )
    assert adapter.seen_bounds == [("2026-08-05T01:00:00+00:00", "2026-08-05T03:00:00+00:00")]
    # Overridden symbol BTC: 5m sliced to [01:00, 03:00], 15m resampled strictly from user BTC 5m
    assert len(ds.bars_by_symbol_tf["BTC"]["5m"]) == 25
    btc_15m_s = ds.bars_by_symbol_tf["BTC"]["15m"]
    assert len(btc_15m_s) > 0
    assert float(np.max(btc_15m_s.close)) < 500.0  # zero 99_999 leak from stale adapter 15m!
    # Overridden symbol BTC ticks sliced to [01:00, 03:00]; adapter-only SPY warmup ticks untouched!
    assert [t.price for t in ds.ticks_by_symbol["BTC"]] == [2.0]
    assert [t.price for t in ds.ticks_by_symbol["SPY"]] == [502.0, 505.0]

    # Also verify bar_timestamps="open" shifts user data (+5m) WITHOUT shifting adapter SPY bars!
    open_btc_df = user_btc_5m.with_columns(
        (pl.col("timestamp") - pl.duration(minutes=5)).alias("timestamp")
    )
    ds_open = _prepare_execution_dataset(
        open_btc_df,
        adapters=strat.adapters,
        plan=pre_plan,
        timeframe="5m",
        required_timeframes=pre_plan.timeframes,
        referenced_symbols=pre_plan.referenced_symbols,
        base_reference_symbols=frozenset(pre_plan.reference_symbols),
        symbol="BTC",
        symbols=None,
        instruments=None,
        start="2026-08-05T01:00:00Z",
        end="2026-08-05T03:00:00Z",
        venue=None,
        fees=None,
        bar_timestamps="open",
    )
    np.testing.assert_array_equal(
        ds_open.bars_by_symbol_tf["BTC"]["5m"].ts_event,
        ds.bars_by_symbol_tf["BTC"]["5m"].ts_event,
    )
    assert int(ds_open.bars_by_symbol_tf["SPY"]["1d"].ts_event[0]) == _utc_ns(
        datetime(2026, 8, 4, 20, 0, tzinfo=UTC)
    )
    assert float(ds_open.bars_by_symbol_tf["SPY"]["5m"].close[0]) == pytest.approx(502.0)


def test_bar_array_series_validation_autosort_and_caller_immutability() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    df = _make_5m_frame(start_dt, n_bars=3 * 288, with_aux=True)
    sorted_series = normalize_ohlcv_frame(df, timeframe="5m")

    # Permute BarArraySeries out of order and verify auto-sort + exact window slice
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(sorted_series))
    orig_ts = sorted_series.ts_event[perm].copy()
    orig_open = sorted_series.open[perm].copy()
    orig_oi = sorted_series.aux["oi"][perm].copy()
    user_aux = {k: v[perm].copy() for k, v in sorted_series.aux.items()}
    unsorted_series = BarArraySeries(
        ts_event=orig_ts.copy(),
        open=orig_open.copy(),
        high=sorted_series.high[perm].copy(),
        low=sorted_series.low[perm].copy(),
        close=sorted_series.close[perm].copy(),
        volume=sorted_series.volume[perm].copy(),
        aux=user_aux,
    )

    ds_unsorted = _prepare_dataset(
        unsorted_series,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    ds_ref = _prepare_dataset(
        sorted_series,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    np.testing.assert_array_equal(
        ds_unsorted.bars_by_symbol_tf["BTC"]["5m"].ts_event,
        ds_ref.bars_by_symbol_tf["BTC"]["5m"].ts_event,
    )
    np.testing.assert_array_equal(
        ds_unsorted.bars_by_symbol_tf["BTC"]["5m"].aux["oi"],
        ds_ref.bars_by_symbol_tf["BTC"]["5m"].aux["oi"],
    )
    # Caller's BarArraySeries arrays & aux dict were NOT mutated in place
    np.testing.assert_array_equal(unsorted_series.ts_event, orig_ts)
    np.testing.assert_array_equal(unsorted_series.open, orig_open)
    np.testing.assert_array_equal(unsorted_series.aux["oi"], orig_oi)
    assert ds_unsorted.bars_by_symbol_tf["BTC"]["5m"].aux is not user_aux

    # Also check caller immutability on ticks_by_symbol & pandas DataFrame with nullable dtypes
    caller_ticks = [_DummyTick(ts_event=int(sorted_series.ts_event[300]), price=123.0)]
    ds_no_win = _prepare_dataset(
        sorted_series,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        ticks_by_symbol={"BTC": caller_ticks},
    )
    assert ds_no_win.ticks_by_symbol["BTC"] is not caller_ticks
    assert ds_no_win.bars_by_symbol_tf["BTC"]["5m"].aux is not sorted_series.aux

    # Invalid BarArraySeries shapes / duplicates / NaNs / negative volume -> CompilationError
    empty_a = np.empty(0, dtype=np.float64)
    with pytest.raises(CompilationError, match="empty"):
        _validate_or_normalize_bar_series(
            BarArraySeries(np.empty(0, dtype=np.int64), empty_a, empty_a, empty_a, empty_a, empty_a)
        )
    dup_ts = np.array([1_000, 1_000], dtype=np.int64)
    two_f = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(CompilationError, match="Duplicate"):
        _validate_or_normalize_bar_series(BarArraySeries(dup_ts, two_f, two_f, two_f, two_f, two_f))
    with pytest.raises(CompilationError, match="shape"):
        _validate_or_normalize_bar_series(
            BarArraySeries(
                np.array([1_000, 2_000], dtype=np.int64),
                np.array([1.0], dtype=np.float64),
                two_f,
                two_f,
                two_f,
                two_f,
            )
        )
    with pytest.raises(CompilationError, match="aux"):
        _validate_or_normalize_bar_series(
            BarArraySeries(
                np.array([1_000, 2_000], dtype=np.int64),
                two_f,
                two_f,
                two_f,
                two_f,
                two_f,
                aux={"oi": np.array([1.0], dtype=np.float64)},
            )
        )
    with pytest.raises(CompilationError, match="NaN"):
        _validate_or_normalize_bar_series(
            BarArraySeries(
                np.array([1_000, 2_000], dtype=np.int64),
                np.array([1.0, float("nan")], dtype=np.float64),
                two_f,
                two_f,
                two_f,
                two_f,
            )
        )
    with pytest.raises(CompilationError, match="negative"):
        _validate_or_normalize_bar_series(
            BarArraySeries(
                np.array([1_000, 2_000], dtype=np.int64),
                two_f,
                two_f,
                two_f,
                two_f,
                np.array([1.0, -0.5], dtype=np.float64),
            )
        )


def test_lazyframe_catalog_parquet_bundle_and_nautilus_bar_lists_window_slicing(
    tmp_path: Path,
) -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    btc_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=150.0, with_aux=True)
    day5_df = btc_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )
    strat = (
        nt.Strategy("all_shapes")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )
    res_ref = nt.run(strat, data=day5_df, timeframe="5m", symbol="BTC", settle_funding=False)

    # 1. Polars LazyFrame (top-level and inside dict mapping)
    res_lf = nt.run(
        strat,
        data=btc_df.lazy(),
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    assert res_lf.equity_curve().equals(res_ref.equity_curve())

    res_lf_map = nt.run(
        strat,
        data={"BTC": btc_df.lazy()},
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    assert res_lf_map.equity_curve().equals(res_ref.equity_curve())

    # 2. Single Parquet file & directory of Parquet files
    pq_dir = tmp_path / "pq_dir"
    pq_dir.mkdir()
    pq_file = pq_dir / "BTC.parquet"
    btc_df.write_parquet(pq_file)
    for pq_src in (pq_file, pq_dir):
        res_pq = nt.run(
            strat,
            data=pq_src,
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
            settle_funding=False,
        )
        assert res_pq.equity_curve().equals(res_ref.equity_curve())

    # 3. Pre-built Nautilus list[Bar] (top-level & inside mapping) + ParquetDataCatalog
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    full_series = normalize_ohlcv_frame(btc_df, timeframe="5m")
    naut_bars = series_to_nautilus_bars(full_series, instrument=inst, timeframe="5m")

    res_bars = nt.run(
        strat,
        data=naut_bars,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    assert res_bars.equity_curve().equals(res_ref.equity_curve())

    res_bars_map = nt.run(
        strat,
        data={"BTC": naut_bars},
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    assert res_bars_map.equity_curve().equals(res_ref.equity_curve())

    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    catalog.write_instruments([inst])
    catalog.write_bars(naut_bars)
    res_cat = nt.run(
        strat,
        data=catalog,
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    assert res_cat.equity_curve().equals(res_ref.equity_curve())

    # 4. AdapterDataBundle passed directly as data= (slices OHLCV, aux, funding, and bundle ticks)
    t_pre = _utc_ns(datetime(2026, 8, 4, 23, 55, tzinfo=UTC))
    t_in = _utc_ns(datetime(2026, 8, 5, 12, 0, tzinfo=UTC))
    t_post = _utc_ns(datetime(2026, 8, 6, 0, 5, tzinfo=UTC))
    q_pre = QuoteTick(
        inst.id,
        inst.make_price(149.9),
        inst.make_price(150.1),
        inst.make_qty(1.0),
        inst.make_qty(1.0),
        t_pre,
        t_pre,
    )
    q_in = QuoteTick(
        inst.id,
        inst.make_price(150.9),
        inst.make_price(151.1),
        inst.make_qty(1.0),
        inst.make_qty(1.0),
        t_in,
        t_in,
    )
    q_post = QuoteTick(
        inst.id,
        inst.make_price(151.9),
        inst.make_price(152.1),
        inst.make_qty(1.0),
        inst.make_qty(1.0),
        t_post,
        t_post,
    )
    bundle_with_ticks = AdapterDataBundle(
        bars={"BTC": {"5m": btc_df}},
        ticks={"BTC": [q_pre, q_in, q_post]},
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    ds_bundle = _prepare_dataset(
        bundle_with_ticks,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        start="2026-08-05",
        end="2026-08-05",
    )
    assert len(ds_bundle.bars_by_symbol_tf["BTC"]["5m"]) == 288
    assert [int(t.ts_event) for t in ds_bundle.ticks_by_symbol["BTC"]] == [t_in]

    # Mixed Nautilus [Bar, ..., QuoteTick] list also slices both bars and ticks causally
    ds_mixed_seq = _prepare_dataset(
        [*naut_bars, q_pre, q_in, q_post],
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert len(ds_mixed_seq.bars_by_symbol_tf["BTC"]["5m"]) == 288
    assert [int(t.ts_event) for t in ds_mixed_seq.ticks_by_symbol["BTC"]] == [t_in]

    bundle_bars_only = AdapterDataBundle(
        bars={"BTC": {"5m": btc_df}},
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    res_bundle = nt.run(
        strat,
        data=bundle_bars_only,
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=True,
    )
    res_ref_funding = nt.run(strat, data=day5_df, timeframe="5m", symbol="BTC", settle_funding=True)
    assert res_bundle.equity_curve().equals(res_ref_funding.equity_curve())


def test_ts_init_vs_ts_event_zero_lookahead_and_null_timestamp_rejection() -> None:
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    bt = make_bar_type(inst.id, "5m")
    t_0000 = _utc_ns(datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
    t_0005 = t_0000 + _FIVE_MIN_NS
    t_0010 = t_0005 + _FIVE_MIN_NS

    # Bar 1: open=00:00 (ts_event), close=00:05 (ts_init)
    # Bar 2: open=00:05 (ts_event), close=00:10 (ts_init) -> MUST NOT leak into end=00:05!
    b1 = Bar(
        bt,
        inst.make_price(100.0),
        inst.make_price(101.0),
        inst.make_price(99.0),
        inst.make_price(100.5),
        inst.make_qty(10.0),
        t_0000,
        t_0005,
    )
    b2 = Bar(
        bt,
        inst.make_price(200.0),
        inst.make_price(201.0),
        inst.make_price(199.0),
        inst.make_price(200.5),
        inst.make_qty(10.0),
        t_0005,
        t_0010,
    )
    ds_bars = _prepare_dataset(
        [b1, b2],
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05T00:00:00Z",
        end="2026-08-05T00:05:00Z",
    )
    sliced_b = ds_bars.bars_by_symbol_tf["BTC"]["5m"]
    assert len(sliced_b) == 1
    assert int(sliced_b.ts_event[0]) == t_0005
    assert float(sliced_b.close[0]) == pytest.approx(100.5)

    # DataFrame with both ts_event (open) and ts_init (close) enforces max(ts_event, ts_init)
    # and never leaks ts_init into aux streams
    df_init = pl.DataFrame(
        {
            "ts_event": [t_0000, t_0005],
            "ts_init": [t_0005, t_0010],
            "open": [100.0, 200.0],
            "high": [101.0, 201.0],
            "low": [99.0, 199.0],
            "close": [100.5, 200.5],
            "volume": [10.0, 10.0],
        }
    )
    ds_df_init = _prepare_dataset(
        df_init,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05T00:00:00Z",
        end="2026-08-05T00:05:00Z",
    )
    s_df_init = ds_df_init.bars_by_symbol_tf["BTC"]["5m"]
    assert len(s_df_init) == 1
    assert int(s_df_init.ts_event[0]) == t_0005
    assert "ts_init" not in s_df_init.aux

    # Ticks with ts_event <= end_ns < ts_init are excluded (zero post-end arrival lookahead)
    lat_ticks = [
        _DummyLatencyTick(ts_event=t_0000, ts_init=t_0000 + 100, price=1.0),
        _DummyLatencyTick(ts_event=t_0005 - 50, ts_init=t_0005 + 50, price=2.0),
    ]
    kept_ticks = _slice_ticks_window(lat_ticks, start_ns=t_0000, end_ns=t_0005)
    assert [t.price for t in kept_ticks] == [1.0]

    # Pandas nullable Float64/Int64 aux columns succeed; null/NaT/NaN timestamps fail cleanly
    pdf_nullable = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-08-05", periods=2, freq="5min", tz="UTC"),
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [10.0, 20.0],
            "oi": pd.array([100.0, pd.NA], dtype="Float64"),
            "force_cancels": pd.array([3, pd.NA], dtype="Int64"),
        }
    )
    s_nullable = normalize_ohlcv_frame(pdf_nullable, timeframe="5m")
    assert s_nullable.aux["force_cancels"][0] == pytest.approx(3.0)
    assert np.isnan(s_nullable.aux["force_cancels"][1])
    assert np.isnan(s_nullable.aux["oi"][1])

    for bad_ts_col in (
        pl.Series("timestamp", [None, datetime(2026, 8, 5, 0, 0, tzinfo=UTC)]),
        pl.Series("timestamp", [None, 1_754_352_000], dtype=pl.Int64),
        pl.Series("timestamp", [float("nan"), 1_754_352_000.0], dtype=pl.Float64),
        pl.Series("timestamp", ["not-a-ts", "2026-08-05T00:00:00Z"]),
    ):
        bad_df = pl.DataFrame(
            {
                "timestamp": bad_ts_col,
                "open": [1.0, 2.0],
                "high": [2.0, 3.0],
                "low": [0.5, 1.5],
                "close": [1.5, 2.5],
                "volume": [10.0, 10.0],
            }
        )
        with pytest.raises(CompilationError):
            normalize_ohlcv_frame(bad_df, timeframe="5m")


def test_sweep_multiprocess_window_parity_and_empty_grid_fail_fast() -> None:
    start_dt = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    btc_df = _make_5m_frame(start_dt, n_bars=3 * 288, base_price=100.0, slope=0.2)
    day5_df = btc_df.filter(
        (pl.col("timestamp") >= datetime(2026, 8, 5, 0, 0, tzinfo=UTC))
        & (pl.col("timestamp") <= datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC))
    )

    @nt.strategy
    def mp_sweep(fast: Annotated[int, nt.Range(3, 6, 3)] = 3) -> nt.Strategy:
        return (
            nt.Strategy("mp_sweep")
            .long(enter=nt.close > sma(nt.close, fast), exit=nt.close < sma(nt.close, fast))
            .size(pct_equity=0.5)
        )

    sw_mp = nt.sweep(
        mp_sweep,
        data=btc_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=2,
    )
    sw_ref = nt.sweep(mp_sweep, data=day5_df, timeframe="5m", symbol="BTC", max_workers=1)
    assert len(sw_mp.results) == len(sw_ref.results) == 2
    for r_mp, r_ref in zip(sw_mp.results, sw_ref.results, strict=True):
        assert r_mp.final_equity == pytest.approx(r_ref.final_equity)
        assert r_mp.equity_curve().equals(r_ref.equity_curve())

    # Invalid window bounds fail fast even when where= filters out every combination
    with pytest.raises(InvalidExprError, match="start"):
        nt.sweep(
            mp_sweep,
            data=btc_df,
            timeframe="5m",
            symbol="BTC",
            where=lambda _p: False,
            start="2026-08-06",
            end="2026-08-05",
        )


def test_sweep_per_trial_adapter_instantiation_loads_backtest_once() -> None:
    calls_by_sym: dict[str, list[tuple[str | None, str | None]]] = {"SPY": [], "QQQ": []}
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

    class _CountingRefAdapter(BaseAdapter):
        _name = "counting_ref"

        def __init__(self, ref_sym: str, ref_df: pl.DataFrame) -> None:
            self._ref_sym = ref_sym
            self._ref_df = ref_df

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(
                name=f"{self._name}_{self._ref_sym.lower()}",
                tradeable=False,
                symbols=frozenset({self._ref_sym}),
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
            calls_by_sym[self._ref_sym].append((start, end))
            return AdapterDataBundle(
                bars={self._ref_sym: {"1d": self._ref_df}},
                reference_symbols=frozenset({self._ref_sym}),
            )

    btc_df = _make_5m_frame(datetime(2026, 8, 4, 0, 0, tzinfo=UTC), n_bars=3 * 288)

    # 4 parameter combinations constructing a fresh _CountingRefAdapter("SPY", ...) per trial
    @nt.strategy
    def per_trial_use(fast: Annotated[int, nt.Range(2, 8, 2)] = 2) -> nt.Strategy:
        return (
            nt.Strategy("per_trial_use")
            .use(_CountingRefAdapter("SPY", spy_df.clone()))
            .long(
                enter=nt.all_of(nt.close > sma(nt.close, fast), nt.close.on("SPY") > 500.0),
                exit=nt.close < sma(nt.close, fast),
            )
            .size(pct_equity=0.5)
        )

    sw = nt.sweep(
        per_trial_use,
        data=btc_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    assert len(sw.results) == 4
    assert calls_by_sym["SPY"] == [("2026-08-05", "2026-08-05")]

    # Distinct adapter configs across Choice(["SPY", "QQQ"]) each load once (2 total, not 4)
    calls_by_sym["SPY"].clear()
    calls_by_sym["QQQ"].clear()

    @nt.strategy
    def multi_cfg_use(
        fast: Annotated[int, nt.Range(3, 6, 3)] = 3,
        ref_sym: Annotated[str, nt.Choice("SPY", "QQQ")] = "SPY",
    ) -> nt.Strategy:
        return (
            nt.Strategy("multi_cfg_use")
            .use(_CountingRefAdapter(ref_sym, spy_df))
            .long(
                enter=nt.all_of(nt.close > sma(nt.close, fast), nt.close.on(ref_sym) > 500.0),
                exit=nt.close < sma(nt.close, fast),
            )
            .size(pct_equity=0.5)
        )

    sw_multi = nt.sweep(
        multi_cfg_use,
        data=btc_df,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    assert len(sw_multi.results) == 4
    assert len(calls_by_sym["SPY"]) == 1
    assert len(calls_by_sym["QQQ"]) == 1


def test_symbol_and_symbols_scoping_on_multi_symbol_data() -> None:
    aug_start = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
    sep_start = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    btc_df = _make_5m_frame(aug_start, n_bars=3 * 288, base_price=200.0, slope=0.3)
    eth_df = _make_5m_frame(aug_start, n_bars=3 * 288, base_price=50.0, slope=-0.1)
    # SOL only exists in September (0 bars in August window!)
    sol_sep_df = _make_5m_frame(sep_start, n_bars=288, base_price=15.0, slope=0.2)
    sol_aug_df = _make_5m_frame(aug_start, n_bars=3 * 288, base_price=5_000.0, slope=2.0)

    s_dt = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
    e_dt = datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC)
    btc_day5 = btc_df.filter((pl.col("timestamp") >= s_dt) & (pl.col("timestamp") <= e_dt))
    eth_day5 = eth_df.filter((pl.col("timestamp") >= s_dt) & (pl.col("timestamp") <= e_dt))

    single_strat = (
        nt.Strategy("scoped_single")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )
    res_single_ref = nt.run(single_strat, data=btc_day5, timeframe="5m", symbol="BTC")

    # 1. Stacked DataFrame & dict mapping with symbol="BTC" ignores out-of-window unselected SOL
    stacked_btc_sol = pl.concat(
        [
            btc_df.with_columns(pl.lit("BTC").alias("symbol")),
            sol_sep_df.with_columns(pl.lit("SOL").alias("symbol")),
        ]
    )
    res_stacked_scoped = nt.run(
        single_strat,
        data=stacked_btc_sol,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_stacked_scoped.equity_curve().equals(res_single_ref.equity_curve())

    res_map_scoped = nt.run(
        single_strat,
        data={"BTC": btc_df, "SOL": sol_sep_df},
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_map_scoped.equity_curve().equals(res_single_ref.equity_curve())

    # Single-symbol unnamed DataFrame with symbols=["BTC"] aliases cleanly to "BTC"
    res_syms_one = nt.run(
        single_strat,
        data=btc_df,
        timeframe="5m",
        symbols=["BTC"],
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_syms_one.equity_curve().equals(res_single_ref.equity_curve())

    # 2. Cross-sectional symbols=["BTC", "ETH"] excludes unselected SOL from trading & universe
    cs_strat = nt.Strategy("scoped_cs").weights(
        (nt.close / sma(nt.close, 4) - 1.0).cs.demean().cs.scale(1.0),
        every="1h",
    )
    res_cs_scoped = nt.run(
        cs_strat,
        data={"BTC": btc_df, "ETH": eth_df, "SOL": sol_aug_df},
        timeframe="5m",
        symbols=["BTC", "ETH"],
        start="2026-08-05",
        end="2026-08-05",
    )
    res_cs_ref = nt.run(cs_strat, data={"BTC": btc_day5, "ETH": eth_day5}, timeframe="5m")
    assert res_cs_scoped.equity_curve().equals(res_cs_ref.equity_curve())
    traded_iids = set(res_cs_scoped.trades()["instrument_id"].to_list())
    assert all("SOL" not in iid for iid in traded_iids)

    @nt.strategy
    def cs_tmpl(lookback: Annotated[int, nt.Range(2, 4, 2)] = 2) -> nt.Strategy:
        return nt.Strategy("scoped_cs_sweep").weights(
            (nt.close / sma(nt.close, lookback) - 1.0).cs.demean().cs.scale(1.0),
            every="1h",
        )

    sw_scoped = nt.sweep(
        cs_tmpl,
        data={"BTC": btc_df, "ETH": eth_df, "SOL": sol_sep_df},
        timeframe="5m",
        symbols=["BTC", "ETH"],
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    sw_cs_ref = nt.sweep(
        cs_tmpl,
        data={"BTC": btc_day5, "ETH": eth_day5},
        timeframe="5m",
        max_workers=1,
    )
    for r_sc, r_rf in zip(sw_scoped.results, sw_cs_ref.results, strict=True):
        assert r_sc.equity_curve().equals(r_rf.equity_curve())

    # 3. Referenced symbols (nt.close.on("SPY")) stay preserved when scoping traded symbol="BTC"
    ref_strat = (
        nt.Strategy("scoped_with_ref")
        .long(enter=nt.close.on("SPY") > 40.0, exit=False)
        .size(pct_equity=0.5)
        .watch(spy_px=nt.close.on("SPY"))
    )
    res_with_ref = nt.run(
        ref_strat,
        data={"BTC": btc_df, "SOL": sol_sep_df, "SPY": eth_df},
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_with_ref.equity_curve().height == 288
    assert float(res_with_ref.watched()["spy_px"][0]) == pytest.approx(float(eth_day5["close"][0]))

    # 4. Missing requested symbol / invalid symbols= validation
    with pytest.raises(CompilationError, match="DOGE"):
        nt.run(
            single_strat,
            data={"BTC": btc_df, "ETH": eth_df},
            timeframe="5m",
            symbol="DOGE",
        )
    with pytest.raises(InvalidExprError, match="symbols"):
        nt.run(single_strat, data=btc_df, timeframe="5m", symbols=cast("Any", "BTC"))
    with pytest.raises(InvalidExprError, match="empty"):
        nt.run(single_strat, data=btc_df, timeframe="5m", symbols=[])
