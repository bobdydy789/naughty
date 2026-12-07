"""Tests for causal [start, end] window slicing on explicit user data in nt.run() / nt.sweep()."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.model import Bar, InstrumentId, Price, Quantity, QuoteTick
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from naughty.adapters.base import AdapterCapabilities, BaseAdapter
from naughty.expr import CompilationError, InvalidExprError
from naughty.runner.data import (
    BarArraySeries,
    TimeBound,
    _format_adapter_bound,
    _ingest_catalog,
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
_START_3D = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
_DAY5_START = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
_DAY5_END = datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC)
_EDT = timezone(timedelta(hours=-4))


def _utc_ns(dt: datetime) -> int:
    dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    delta = dt_utc - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SEC + delta.microseconds * 1_000


def _make_5m_frame(
    start_dt: datetime = _START_3D,
    n_bars: int = 3 * 288,
    *,
    base_price: float = 100.0,
    slope: float = 0.25,
    symbol: str | None = None,
    with_aux: bool = False,
    day_price_offsets: dict[date, float] | None = None,
) -> pl.DataFrame:
    timestamps = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]
    closes = [
        round(
            base_price
            + (day_price_offsets.get(ts.date(), 0.0) if day_price_offsets else 0.0)
            + slope * (i % 48)
            + float(2.0 * np.sin(i / 6.0)),
            4,
        )
        for i, ts in enumerate(timestamps)
    ]
    cols: dict[str, Any] = {
        "timestamp": timestamps,
        "open": [round(c - 0.1, 4) for c in closes],
        "high": [round(c + 0.5, 4) for c in closes],
        "low": [round(c - 0.5, 4) for c in closes],
        "close": closes,
        "volume": [10.0 + float(i % 20) for i in range(n_bars)],
    }
    if symbol is not None:
        cols["symbol"] = [symbol] * n_bars
    if with_aux:
        cols["oi"] = [1_000.0 + float(i) * 10.0 for i in range(n_bars)]
        cols["funding"] = [0.0001 * float((i % 12) - 5) for i in range(n_bars)]
        cols["liq_buy_usd"] = [500.0 + float(i) * 5.0 for i in range(n_bars)]
    return pl.DataFrame(cols)


def _filter_window(
    df: pl.DataFrame,
    start_dt: datetime | None = _DAY5_START,
    end_dt: datetime | None = _DAY5_END,
) -> pl.DataFrame:
    out = df
    if start_dt is not None:
        out = out.filter(pl.col("timestamp") >= start_dt)
    if end_dt is not None:
        out = out.filter(pl.col("timestamp") <= end_dt)
    return out


def _assert_run_parity(res_win: nt.BacktestResult, res_ref: nt.BacktestResult) -> None:
    assert res_win.final_equity == pytest.approx(res_ref.final_equity)
    assert res_win.equity_curve().equals(res_ref.equity_curve())
    assert res_win.trades().drop("position_id").equals(res_ref.trades().drop("position_id"))


@pytest.fixture(scope="module")
def spy_1d_df() -> pl.DataFrame:
    return pl.DataFrame(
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


@dataclass(frozen=True)
class _DummyTick:
    ts_event: int
    price: float


@dataclass(frozen=True)
class _DummyLatencyTick:
    ts_event: int
    ts_init: int
    price: float
    instrument_id: InstrumentId | None = None


class _StaticRefAdapter(BaseAdapter):
    """Test adapter returning daily reference bars (including pre-start warmup bars)."""

    _name = "static_ref"

    def __init__(
        self,
        ref_df: pl.DataFrame,
        *,
        ref_sym: str = "SPY",
        ticks: dict[str, list[Any]] | None = None,
    ) -> None:
        self._ref_sym = ref_sym
        self._ref_df = ref_df
        self._ticks = ticks or {}
        self.seen_bounds: list[tuple[str | None, str | None]] = []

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
        self.seen_bounds.append((start, end))
        return AdapterDataBundle(
            bars={self._ref_sym: {"1d": self._ref_df}},
            reference_symbols=frozenset({self._ref_sym}),
            ticks=self._ticks,
        )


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


# --- 1. Time Bound Parsing, Nanosecond Precision, Adapter Formatting & Validation ---

_D_START = _utc_ns(_DAY5_START)
_D_END = _D_START + _DAY_NS - 1
_NS_1230 = _utc_ns(datetime(2026, 8, 5, 12, 30, 0, tzinfo=UTC))
_NS_1200_SUB = _utc_ns(datetime(2026, 8, 5, 12, 0, 0, tzinfo=UTC)) + 123_456_789


@pytest.mark.parametrize(
    ("raw_bound", "expected_start_ns", "expected_end_ns"),
    [
        ("2026-08-05", _D_START, _D_END),
        (" 2026-08-05 ", _D_START, _D_END),
        (date(2026, 8, 5), _D_START, _D_END),
        (_DAY5_START, _D_START, _D_START),
        (datetime(2026, 8, 5, 12, 30, 0), _NS_1230, _NS_1230),  # noqa: DTZ001
        (datetime(2026, 8, 5, 8, 30, 0, tzinfo=_EDT), _NS_1230, _NS_1230),
        ("2026-08-05T00:00:00Z", _D_START, _D_START),
        ("2026-08-05T12:30:00+00:00", _NS_1230, _NS_1230),
        ("2026-08-05T08:30:00-04:00", _NS_1230, _NS_1230),
        ("2026-08-05 12:30:00", _NS_1230, _NS_1230),
        ("2026-08-05T23:59:59.999999999Z", _D_END, _D_END),
        (pd.Timestamp("2026-08-05T12:00:00.123456789Z"), _NS_1200_SUB, _NS_1200_SUB),
        (pd.Timestamp("2026-08-05 12:00:00.123456789"), _NS_1200_SUB, _NS_1200_SUB),
        (
            pd.Timestamp("2026-08-05 08:00:00.123456789", tz="America/New_York"),
            _NS_1200_SUB,
            _NS_1200_SUB,
        ),
    ],
)
def test_parse_time_bound_ns_variants(
    raw_bound: TimeBound,
    expected_start_ns: int,
    expected_end_ns: int,
) -> None:
    assert _parse_time_bound_ns(raw_bound, bound="start") == expected_start_ns
    assert _parse_time_bound_ns(raw_bound, bound="end") == expected_end_ns
    assert _parse_window_bounds_ns("2026-08-05", "2026-08-05") == (_D_START, _D_END)


@pytest.mark.parametrize(
    "bad_bound",
    [
        "",
        "   ",
        "not-a-date",
        "2026/08/05",
        "2026-02-30",
        "2026-08-05T25:00:00Z",
        "2026-08-05T12:00:00.1234567890Z",
        12345,
        True,
        pd.NaT,
    ],
)
def test_parse_and_format_bound_errors(bad_bound: Any) -> None:
    with pytest.raises(InvalidExprError):
        _parse_time_bound_ns(bad_bound, bound="start")
    with pytest.raises(InvalidExprError):
        _format_adapter_bound(bad_bound)


def test_parse_window_reversed_bounds_and_format_parity() -> None:
    for s_val, e_val in (
        ("2026-08-06", "2026-08-05"),
        ("2026-08-05T12:00:01Z", "2026-08-05T12:00:00Z"),
    ):
        with pytest.raises(InvalidExprError, match="start"):
            _parse_window_bounds_ns(s_val, e_val)

    for raw, expected in (
        (None, None),
        (datetime(2026, 8, 4, 21, 0, 0, tzinfo=_EDT), "2026-08-05T01:00:00+00:00"),
        (" 2026-08-04T21:00:00-04:00 ", "2026-08-05T01:00:00+00:00"),
        ("2026-08-04T21:00:00-0400", "2026-08-05T01:00:00+00:00"),
        ("2026-08-05 01:00:00", "2026-08-05T01:00:00+00:00"),
        ("2026-08-05T00:00:00,500Z", "2026-08-05T00:00:00.500000+00:00"),
        (" 2026-08-05 ", _format_adapter_bound(date(2026, 8, 5))),
        (
            "2026-08-04T21:00:00.123456789-04:00",
            _format_adapter_bound(cast("Any", pd.Timestamp("2026-08-04T21:00:00.123456789-04:00"))),
        ),
    ):
        assert _format_adapter_bound(raw) == expected


def test_pandas_nanosecond_boundary_inclusivity() -> None:
    base_ns = _utc_ns(datetime(2026, 8, 5, 12, 0, 0, tzinfo=UTC))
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


# --- 2. BarArraySeries, Ticks, Nested TF, Pandas, Validation & ts_init Causality ---


def test_slice_bar_series_and_prepare_dataset_containers() -> None:
    df = _make_5m_frame(with_aux=True)
    series = normalize_ohlcv_frame(df, timeframe="5m")
    s_ns, e_ns = _parse_window_bounds_ns("2026-08-05", "2026-08-05")
    sliced = _slice_bar_series(series, start_ns=s_ns, end_ns=e_ns)
    assert len(sliced) == 288
    assert int(sliced.ts_event[0]) == _D_START
    assert int(sliced.ts_event[-1]) == _utc_ns(datetime(2026, 8, 5, 23, 55, tzinfo=UTC))
    for aux_name in ("oi", "funding", "liq_buy_usd"):
        np.testing.assert_array_equal(sliced.aux[aux_name], series.aux[aux_name][288:576])

    ticks = [
        _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 4, 23, 59, tzinfo=UTC)), price=99.0),
        _DummyTick(ts_event=_D_START, price=100.0),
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
    htf_15m = ds_series.bars_by_symbol_tf["BTC"]["15m"]
    assert s_ns is not None and e_ns is not None and len(htf_15m) > 0
    assert int(htf_15m.ts_event[0]) >= s_ns and int(htf_15m.ts_event[-1]) <= e_ns

    df_15m = _make_5m_frame(n_bars=3 * 96).with_columns(
        pl.Series("timestamp", [_START_3D + timedelta(minutes=15 * i) for i in range(3 * 96)])
    )
    ds_nested = _prepare_dataset(
        {"BTC": {"5m": df, "15m": df_15m}},
        timeframe="5m",
        required_timeframes=("5m", "15m"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        start="2026-08-05T01:00:00Z",
        end="2026-08-05T03:00:00Z",
    )
    assert len(ds_nested.bars_by_symbol_tf["BTC"]["5m"]) == 25
    assert len(ds_nested.bars_by_symbol_tf["BTC"]["15m"]) == 9

    pdf = pd.DataFrame(
        {col: df[col].to_list() for col in ("timestamp", "open", "high", "low", "close", "volume")}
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


def test_bar_array_series_autosort_and_immutability() -> None:
    sorted_series = normalize_ohlcv_frame(_make_5m_frame(with_aux=True), timeframe="5m")
    perm = np.random.default_rng(42).permutation(len(sorted_series))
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
    np.testing.assert_array_equal(unsorted_series.ts_event, orig_ts)
    np.testing.assert_array_equal(unsorted_series.open, orig_open)
    np.testing.assert_array_equal(unsorted_series.aux["oi"], orig_oi)
    assert ds_unsorted.bars_by_symbol_tf["BTC"]["5m"].aux is not user_aux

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


_TWO_TS = np.array([1_000, 2_000], dtype=np.int64)
_TWO_F = np.array([1.0, 2.0], dtype=np.float64)
_EMPTY_F = np.empty(0, dtype=np.float64)


@pytest.mark.parametrize(
    ("bad_series", "err_match"),
    [
        (
            BarArraySeries(
                np.empty(0, dtype=np.int64), _EMPTY_F, _EMPTY_F, _EMPTY_F, _EMPTY_F, _EMPTY_F
            ),
            "empty",
        ),
        (
            BarArraySeries(
                np.array([1_000, 1_000], dtype=np.int64), _TWO_F, _TWO_F, _TWO_F, _TWO_F, _TWO_F
            ),
            "Duplicate",
        ),
        (BarArraySeries(_TWO_TS, np.array([1.0]), _TWO_F, _TWO_F, _TWO_F, _TWO_F), "shape"),
        (
            BarArraySeries(
                _TWO_TS, _TWO_F, _TWO_F, _TWO_F, _TWO_F, _TWO_F, aux={"oi": np.array([1.0])}
            ),
            "aux",
        ),
        (
            BarArraySeries(_TWO_TS, np.array([1.0, float("nan")]), _TWO_F, _TWO_F, _TWO_F, _TWO_F),
            "NaN",
        ),
        (
            BarArraySeries(_TWO_TS, _TWO_F, _TWO_F, _TWO_F, _TWO_F, np.array([1.0, -0.5])),
            "negative",
        ),
    ],
)
def test_validate_bar_series_errors(bad_series: BarArraySeries, err_match: str) -> None:
    with pytest.raises(CompilationError, match=err_match):
        _validate_or_normalize_bar_series(bad_series)


def test_ts_init_causality_nullable_pandas_and_bad_timestamps() -> None:
    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    bt = make_bar_type(inst.id, "5m")
    t_0000 = _D_START
    t_0005 = t_0000 + _FIVE_MIN_NS
    t_0010 = t_0005 + _FIVE_MIN_NS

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
    assert len(sliced_b) == 1 and int(sliced_b.ts_event[0]) == t_0005
    assert float(sliced_b.close[0]) == pytest.approx(100.5)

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
    s_df_init = _prepare_dataset(
        df_init,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05T00:00:00Z",
        end="2026-08-05T00:05:00Z",
    ).bars_by_symbol_tf["BTC"]["5m"]
    assert len(s_df_init) == 1 and int(s_df_init.ts_event[0]) == t_0005
    assert "ts_init" not in s_df_init.aux

    lat_ticks = [
        _DummyLatencyTick(ts_event=t_0000, ts_init=t_0000 + 100, price=1.0),
        _DummyLatencyTick(ts_event=t_0005 - 50, ts_init=t_0005 + 50, price=2.0),
    ]
    assert [t.price for t in _slice_ticks_window(lat_ticks, start_ns=t_0000, end_ns=t_0005)] == [
        1.0
    ]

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
    assert np.isnan(s_nullable.aux["force_cancels"][1]) and np.isnan(s_nullable.aux["oi"][1])

    for bad_ts_col in (
        pl.Series("timestamp", [None, _DAY5_START]),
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


# --- 3. End-to-End nt.run() Across Windows, Containers, MTF, Aux & Adapters ---


@pytest.mark.parametrize(
    ("start_arg", "end_arg", "ref_start_dt", "ref_end_dt", "expected_len"),
    [
        ("2026-08-05", "2026-08-05", _DAY5_START, _DAY5_END, 288),
        (date(2026, 8, 5), date(2026, 8, 5), _DAY5_START, _DAY5_END, 288),
        (
            "2026-08-05T04:00:00Z",
            "2026-08-05T12:00:00+00:00",
            datetime(2026, 8, 5, 4, 0, tzinfo=UTC),
            datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            97,
        ),
        (
            datetime(2026, 8, 5, 4, 0),  # noqa: DTZ001
            datetime(2026, 8, 5, 12, 0),  # noqa: DTZ001
            datetime(2026, 8, 5, 4, 0, tzinfo=UTC),
            datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            97,
        ),
        ("2026-08-06", None, datetime(2026, 8, 6, 0, 0, tzinfo=UTC), None, 288),
        (None, "2026-08-04", None, datetime(2026, 8, 4, 23, 59, 59, 999999, tzinfo=UTC), 288),
    ],
)
def test_run_single_symbol_window_variants(
    start_arg: TimeBound | None,
    end_arg: TimeBound | None,
    ref_start_dt: datetime | None,
    ref_end_dt: datetime | None,
    expected_len: int,
) -> None:
    full_df = _make_5m_frame(
        day_price_offsets={
            date(2026, 8, 4): -20.0,
            date(2026, 8, 5): 0.0,
            date(2026, 8, 6): 30.0,
        }
    )
    strat = (
        nt.Strategy("window_single")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )
    res_win = nt.run(
        strat, data=full_df, timeframe="5m", symbol="BTC", start=start_arg, end=end_arg
    )
    res_ref = nt.run(
        strat, data=_filter_window(full_df, ref_start_dt, ref_end_dt), timeframe="5m", symbol="BTC"
    )
    _assert_run_parity(res_win, res_ref)
    assert res_win.equity_curve().height == expected_len
    if ref_start_dt is not None and ref_end_dt is not None and expected_len == 97:
        assert int(res_win.equity_curve()["ts_event"][0]) == _utc_ns(ref_start_dt)
        assert int(res_win.equity_curve()["ts_event"][-1]) == _utc_ns(ref_end_dt)


def test_run_all_data_container_shapes_window_slicing(tmp_path: Path) -> None:
    btc_df = _make_5m_frame(base_price=150.0, slope=0.3, with_aux=True)
    btc_ohlcv = btc_df.select("timestamp", "open", "high", "low", "close", "volume")
    eth_df = _make_5m_frame(base_price=50.0, slope=-0.1)
    btc_day5 = _filter_window(btc_df)
    eth_day5 = _filter_window(eth_df)

    # Multi-symbol dict mapping and stacked DataFrame with "symbol" column
    cs_strat = nt.Strategy("window_multi").weights(
        (nt.close / sma(nt.close, 4) - 1.0).cs.demean().cs.scale(1.0), every="1h"
    )
    res_map_ref = nt.run(
        cs_strat, data={"BTC": _filter_window(btc_ohlcv), "ETH": eth_day5}, timeframe="5m"
    )
    stacked_df = pl.concat(
        [
            btc_ohlcv.with_columns(pl.lit("BTC").alias("symbol")),
            eth_df.with_columns(pl.lit("ETH").alias("symbol")),
        ]
    )
    for multi_src in ({"BTC": btc_ohlcv, "ETH": eth_df}, stacked_df):
        res_m = nt.run(
            cs_strat,
            data=cast("Any", multi_src),
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
        )
        assert res_m.final_equity == pytest.approx(res_map_ref.final_equity)
        assert res_m.equity_curve().equals(res_map_ref.equity_curve())

    # Single-symbol LazyFrame, Parquet file, Parquet directory, Nautilus Bar list, and Catalog
    strat = (
        nt.Strategy("all_shapes")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )
    res_ref = nt.run(strat, data=btc_day5, timeframe="5m", symbol="BTC", settle_funding=False)

    pq_dir = tmp_path / "pq_dir"
    pq_dir.mkdir()
    pq_file = pq_dir / "BTC.parquet"
    btc_df.write_parquet(pq_file)

    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    naut_bars = series_to_nautilus_bars(
        normalize_ohlcv_frame(btc_df, timeframe="5m"), instrument=inst, timeframe="5m"
    )
    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    catalog.write_instruments([inst])
    catalog.write_bars(naut_bars)

    for data_src, sym_arg in (
        (btc_df.lazy(), "BTC"),
        ({"BTC": btc_df.lazy()}, None),
        (pq_file, None),
        (pq_dir, None),
        (naut_bars, "BTC"),
        ({"BTC": naut_bars}, None),
        (catalog, None),
    ):
        res_c = nt.run(
            strat,
            data=cast("Any", data_src),
            timeframe="5m",
            symbol=sym_arg,
            start="2026-08-05",
            end="2026-08-05",
            settle_funding=False,
        )
        assert res_c.equity_curve().equals(res_ref.equity_curve())

    # AdapterDataBundle (with ticks + funding) & mixed Nautilus [Bar, ..., QuoteTick] sequence
    t_pre = _utc_ns(datetime(2026, 8, 4, 23, 55, tzinfo=UTC))
    t_in = _utc_ns(datetime(2026, 8, 5, 12, 0, tzinfo=UTC))
    t_post = _utc_ns(datetime(2026, 8, 6, 0, 5, tzinfo=UTC))
    ticks_3 = [
        QuoteTick(
            inst.id,
            inst.make_price(px - 0.1),
            inst.make_price(px + 0.1),
            inst.make_qty(1.0),
            inst.make_qty(1.0),
            ts_val,
            ts_val,
        )
        for ts_val, px in ((t_pre, 150.0), (t_in, 151.0), (t_post, 152.0))
    ]
    for tick_data, sym_kw in (
        (
            AdapterDataBundle(
                bars={"BTC": {"5m": btc_df}},
                ticks={"BTC": ticks_3},
                venue_spec=PRESET_VENUES["BINANCE_PERP"],
            ),
            None,
        ),
        ([*naut_bars, *ticks_3], "BTC"),
    ):
        ds_t = _prepare_dataset(
            cast("Any", tick_data),
            timeframe="5m",
            required_timeframes=("5m",),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
            symbol=sym_kw,
            start="2026-08-05",
            end="2026-08-05",
        )
        assert len(ds_t.bars_by_symbol_tf["BTC"]["5m"]) == 288
        assert [int(t.ts_event) for t in ds_t.ticks_by_symbol["BTC"]] == [t_in]

    res_bundle = nt.run(
        strat,
        data=AdapterDataBundle(
            bars={"BTC": {"5m": btc_df}}, venue_spec=PRESET_VENUES["BINANCE_PERP"]
        ),
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=True,
    )
    res_ref_funding = nt.run(
        strat, data=btc_day5, timeframe="5m", symbol="BTC", settle_funding=True
    )
    assert res_bundle.equity_curve().equals(res_ref_funding.equity_curve())


def test_run_mtf_causal_slicing_and_aux_alignment() -> None:
    full_mtf = _make_5m_frame(
        day_price_offsets={
            date(2026, 8, 4): 10_000.0,
            date(2026, 8, 5): 0.0,
            date(2026, 8, 6): 20_000.0,
        }
    )
    htf_close = nt.close.tf("15m")
    mtf_strat = (
        nt.Strategy("window_mtf")
        .long(enter=nt.close > htf_close, exit=nt.close < htf_close)
        .size(pct_equity=0.5)
        .watch(htf_close=htf_close)
    )
    res_mtf = nt.run(
        mtf_strat, data=full_mtf, timeframe="5m", symbol="BTC", start="2026-08-05", end="2026-08-05"
    )
    res_mtf_ref = nt.run(mtf_strat, data=_filter_window(full_mtf), timeframe="5m", symbol="BTC")
    assert res_mtf.equity_curve().equals(res_mtf_ref.equity_curve())
    assert res_mtf.watched().equals(res_mtf_ref.watched())
    watched_vals = res_mtf.watched()["htf_close"].drop_nulls().drop_nans()
    assert watched_vals.len() > 0 and float(np.max(watched_vals.to_numpy())) < 500.0

    win_start = datetime(2026, 8, 5, 2, 0, tzinfo=UTC)
    win_end = datetime(2026, 8, 5, 10, 0, tzinfo=UTC)
    full_aux = _make_5m_frame(with_aux=True).with_columns(
        pl.when((pl.col("timestamp") >= win_start) & (pl.col("timestamp") <= win_end))
        .then(pl.col("oi"))
        .otherwise(pl.lit(999_999.0))
        .alias("oi")
    )
    sliced_aux = _filter_window(full_aux, win_start, win_end)
    aux_strat = (
        nt.Strategy("window_aux")
        .long(enter=nt.oi > sma(nt.oi, 4), exit=nt.oi < sma(nt.oi, 4))
        .size(pct_equity=0.5)
        .watch(oi_val=nt.oi, fr_val=nt.funding, liq_val=nt.liq_buy_usd)
    )
    res_aux = nt.run(
        aux_strat,
        data=full_aux,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05T02:00:00Z",
        end="2026-08-05T10:00:00Z",
    )
    res_aux_ref = nt.run(aux_strat, data=sliced_aux, timeframe="5m", symbol="BTC")
    assert res_aux.equity_curve().equals(res_aux_ref.equity_curve())
    assert res_aux.watched().equals(res_aux_ref.watched())
    for watch_k, df_k in (("oi_val", "oi"), ("fr_val", "funding"), ("liq_val", "liq_buy_usd")):
        np.testing.assert_allclose(
            res_aux.watched()[watch_k].to_numpy(), sliced_aux[df_k].to_numpy()
        )


def test_combined_adapter_and_data_warmup_override_and_open_timestamps(
    spy_1d_df: pl.DataFrame,
) -> None:
    # 1. Adapter supplies pre-start SPY 1d warmup bar; user BTC 5m sliced to day 5
    ref_adapter = _StaticRefAdapter(spy_1d_df)
    btc_full = _make_5m_frame()
    ref_strat = (
        nt.Strategy("combined_adapter_data")
        .use(ref_adapter)
        .long(enter=nt.close.on("SPY") > 500.0, exit=False)
        .size(pct_equity=0.5)
        .watch(spy_close=nt.close.on("SPY"))
    )
    res = nt.run(
        ref_strat,
        data=btc_full,
        timeframe="5m",
        symbol="BTC",
        start=date(2026, 8, 5),
        end=date(2026, 8, 5),
    )
    assert ref_adapter.seen_bounds == [("2026-08-05", "2026-08-05")]
    assert res.equity_curve().height == 288
    assert float(res.watched()["spy_close"][0]) == pytest.approx(502.0)
    assert float(res.watched()["spy_close"][-1]) == pytest.approx(512.0)

    # 2. Overridden symbol slices user data/HTF/ticks while keeping adapter-only SPY warmup intact
    adapter_btc_15m = _make_5m_frame(n_bars=3 * 96, base_price=99_999.0).with_columns(
        pl.Series("timestamp", [_START_3D + timedelta(minutes=15 * i) for i in range(3 * 96)])
    )
    t_inside = _utc_ns(datetime(2026, 8, 5, 2, 0, tzinfo=UTC))
    override_adapter = _MultiSymTickAndHtfAdapter(
        btc_5m=_make_5m_frame(base_price=99_999.0),
        btc_15m=adapter_btc_15m,
        spy_1d=spy_1d_df,
        btc_ticks=[
            _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 5, 0, 30, tzinfo=UTC)), price=1.0),
            _DummyTick(ts_event=t_inside, price=2.0),
            _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 5, 6, 0, tzinfo=UTC)), price=3.0),
        ],
        spy_ticks=[
            _DummyTick(ts_event=_utc_ns(datetime(2026, 8, 4, 20, 0, tzinfo=UTC)), price=502.0),
            _DummyTick(ts_event=t_inside, price=505.0),
        ],
    )
    ov_strat = (
        nt.Strategy("override_check")
        .use(override_adapter)
        .long(
            enter=nt.all_of(nt.close > nt.close.tf("15m"), nt.close.on("SPY") > 500.0), exit=False
        )
        .size(pct_equity=0.5)
    )
    pre_plan = ov_strat.inspect(timeframe="5m", symbol="BTC")
    ds = _prepare_execution_dataset(
        btc_full,
        adapters=ov_strat.adapters,
        plan=pre_plan,
        timeframe="5m",
        required_timeframes=pre_plan.timeframes,
        referenced_symbols=pre_plan.referenced_symbols,
        base_reference_symbols=frozenset(pre_plan.reference_symbols),
        symbol="BTC",
        symbols=None,
        instruments=None,
        start=" 2026-08-04T21:00:00-04:00 ",
        end="2026-08-05T03:00:00Z",
        venue=None,
        fees=None,
        bar_timestamps="close",
    )
    assert override_adapter.seen_bounds == [
        ("2026-08-05T01:00:00+00:00", "2026-08-05T03:00:00+00:00")
    ]
    assert len(ds.bars_by_symbol_tf["BTC"]["5m"]) == 25
    assert float(np.max(ds.bars_by_symbol_tf["BTC"]["15m"].close)) < 500.0
    assert [t.price for t in ds.ticks_by_symbol["BTC"]] == [2.0]
    assert [t.price for t in ds.ticks_by_symbol["SPY"]] == [502.0, 505.0]

    # 3. bar_timestamps="open" shifts user BTC (+5m) WITHOUT shifting adapter SPY 1d bars
    open_btc_df = btc_full.with_columns(
        (pl.col("timestamp") - pl.duration(minutes=5)).alias("timestamp")
    )
    ds_open = _prepare_execution_dataset(
        open_btc_df,
        adapters=ov_strat.adapters,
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


# --- 4. nt.sweep(), Window Errors, Per-Trial Adapter Dedup & Symbol Scoping ---


def test_sweep_window_parity_and_empty_grid_fail_fast() -> None:
    btc_df = _make_5m_frame(base_price=100.0, slope=0.2)
    eth_df = _make_5m_frame(base_price=50.0, slope=-0.15)

    @nt.strategy
    def sma_sweep(fast: Annotated[int, nt.Range(3, 6, 3)] = 3) -> nt.Strategy:
        return (
            nt.Strategy("sma_sweep")
            .long(enter=nt.close > sma(nt.close, fast), exit=nt.close < sma(nt.close, fast))
            .size(pct_equity=0.5)
        )

    # Single-symbol sub-day ISO (max_workers=1) and full-day multiprocess (max_workers=2)
    for s_arg, e_arg, ref_df, workers in (
        (
            "2026-08-05T00:00:00Z",
            "2026-08-05T12:00:00Z",
            _filter_window(btc_df, _DAY5_START, datetime(2026, 8, 5, 12, 0, tzinfo=UTC)),
            1,
        ),
        ("2026-08-05", "2026-08-05", _filter_window(btc_df), 2),
    ):
        sw_win = nt.sweep(
            sma_sweep,
            data=btc_df,
            timeframe="5m",
            symbol="BTC",
            start=s_arg,
            end=e_arg,
            max_workers=workers,
        )
        sw_ref = nt.sweep(sma_sweep, data=ref_df, timeframe="5m", symbol="BTC", max_workers=1)
        assert len(sw_win.results) == len(sw_ref.results) == 2
        for r_win, r_ref in zip(sw_win.results, sw_ref.results, strict=True):
            assert r_win.final_equity == pytest.approx(r_ref.final_equity)
            assert r_win.equity_curve().equals(r_ref.equity_curve())

    # Multi-symbol sweep with date-only strings
    @nt.strategy
    def cs_sweep(lookback: Annotated[int, nt.Range(2, 4, 2)] = 2) -> nt.Strategy:
        return nt.Strategy("cs_sweep").weights(
            (nt.close / sma(nt.close, lookback) - 1.0).cs.demean().cs.scale(1.0), every="1h"
        )

    sw_multi = nt.sweep(
        cs_sweep,
        data={"BTC": btc_df, "ETH": eth_df},
        timeframe="5m",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    sw_multi_ref = nt.sweep(
        cs_sweep,
        data={"BTC": _filter_window(btc_df), "ETH": _filter_window(eth_df)},
        timeframe="5m",
        max_workers=1,
    )
    for r_win, r_ref in zip(sw_multi.results, sw_multi_ref.results, strict=True):
        assert r_win.equity_curve().equals(r_ref.equity_curve())

    # Invalid window bounds fail fast even when where= filters out every combination
    with pytest.raises(InvalidExprError, match="start"):
        nt.sweep(
            sma_sweep,
            data=btc_df,
            timeframe="5m",
            symbol="BTC",
            where=lambda _p: False,
            start="2026-08-06",
            end="2026-08-05",
        )


@pytest.mark.parametrize(
    ("start_arg", "end_arg", "exc_cls", "err_match", "check_sweep"),
    [
        ("2026-08-06", "2026-08-05", InvalidExprError, "start", True),
        ("not-a-timestamp", None, InvalidExprError, "Invalid start", False),
        (None, "2026/08/05", InvalidExprError, "Invalid end", True),
        ("2026-09-01", "2026-09-02", CompilationError, "zero base-timeframe", True),
        (
            "2026-08-05T00:01:00Z",
            "2026-08-05T00:04:00Z",
            CompilationError,
            "zero base-timeframe",
            False,
        ),
    ],
)
def test_run_and_sweep_window_errors(
    start_arg: str | None,
    end_arg: str | None,
    exc_cls: type[Exception],
    err_match: str,
    check_sweep: bool,
) -> None:
    df = _make_5m_frame(_DAY5_START, n_bars=48)
    strat = nt.Strategy("err_strat").long(enter=nt.close > 0, exit=False).size(pct_equity=0.5)
    with pytest.raises(exc_cls, match=err_match):
        nt.run(strat, data=df, timeframe="5m", symbol="BTC", start=start_arg, end=end_arg)

    if check_sweep:

        @nt.strategy
        def err_tmpl(n: Annotated[int, nt.Range(2, 2, 1)] = 2) -> nt.Strategy:
            return (
                nt.Strategy("err_tmpl")
                .long(enter=nt.close > sma(nt.close, n), exit=False)
                .size(pct_equity=0.5)
            )

        with pytest.raises(exc_cls, match=err_match):
            nt.sweep(
                err_tmpl,
                data=df,
                timeframe="5m",
                symbol="BTC",
                start=start_arg,
                end=end_arg,
                max_workers=1,
            )


def test_run_multi_symbol_one_symbol_empty_in_window_raises() -> None:
    df_day5 = _make_5m_frame(_DAY5_START, n_bars=48)
    df_day4_only = _make_5m_frame(_START_3D, n_bars=48)
    multi_strat = nt.Strategy("err_multi").weights(nt.close.cs.scale(1.0), every="1h")
    with pytest.raises(CompilationError, match="ETH"):
        nt.run(
            multi_strat,
            data={"BTC": df_day5, "ETH": df_day4_only},
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
        )


def test_sweep_per_trial_adapter_dedup(spy_1d_df: pl.DataFrame) -> None:
    calls_by_sym: dict[str, list[tuple[str | None, str | None]]] = {"SPY": [], "QQQ": []}

    class _CountingRefAdapter(_StaticRefAdapter):
        def load_backtest(
            self,
            plan: object | None,
            *,
            timeframe: str,
            symbols: object = None,
            start: str | None = None,
            end: str | None = None,
        ) -> AdapterDataBundle:
            calls_by_sym[self._ref_sym].append((start, end))
            return super().load_backtest(
                plan, timeframe=timeframe, symbols=symbols, start=start, end=end
            )

    btc_df = _make_5m_frame()

    @nt.strategy
    def per_trial_use(fast: Annotated[int, nt.Range(2, 8, 2)] = 2) -> nt.Strategy:
        return (
            nt.Strategy("per_trial_use")
            .use(_CountingRefAdapter(spy_1d_df.clone(), ref_sym="SPY"))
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

    calls_by_sym["SPY"].clear()
    calls_by_sym["QQQ"].clear()

    @nt.strategy
    def multi_cfg_use(
        fast: Annotated[int, nt.Range(3, 6, 3)] = 3,
        ref_sym: Annotated[str, nt.Choice("SPY", "QQQ")] = "SPY",
    ) -> nt.Strategy:
        return (
            nt.Strategy("multi_cfg_use")
            .use(_CountingRefAdapter(spy_1d_df, ref_sym=ref_sym))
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
    assert len(calls_by_sym["SPY"]) == 1 and len(calls_by_sym["QQQ"]) == 1


def test_symbol_and_symbols_scoping_and_errors() -> None:
    btc_df = _make_5m_frame(base_price=200.0, slope=0.3)
    eth_df = _make_5m_frame(base_price=50.0, slope=-0.1)
    sol_sep_df = _make_5m_frame(datetime(2026, 9, 1, 0, 0, tzinfo=UTC), n_bars=288, base_price=15.0)
    sol_aug_df = _make_5m_frame(base_price=5_000.0, slope=2.0)

    btc_day5 = _filter_window(btc_df)
    eth_day5 = _filter_window(eth_df)

    single_strat = (
        nt.Strategy("scoped_single")
        .long(enter=nt.close > sma(nt.close, 6), exit=nt.close < sma(nt.close, 6))
        .size(pct_equity=0.5)
    )
    res_single_ref = nt.run(single_strat, data=btc_day5, timeframe="5m", symbol="BTC")

    stacked_btc_sol = pl.concat(
        [
            btc_df.with_columns(pl.lit("BTC").alias("symbol")),
            sol_sep_df.with_columns(pl.lit("SOL").alias("symbol")),
        ]
    )
    for scoped_src, kw in (
        (stacked_btc_sol, {"symbol": "BTC"}),
        ({"BTC": btc_df, "SOL": sol_sep_df}, {"symbol": "BTC"}),
        (btc_df, {"symbols": ["BTC"]}),
    ):
        res_sc = nt.run(
            single_strat,
            data=cast("Any", scoped_src),
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
            **cast("Any", kw),
        )
        assert res_sc.equity_curve().equals(res_single_ref.equity_curve())

    # Cross-sectional symbols=["BTC", "ETH"] excludes unselected SOL in run and sweep
    cs_strat = nt.Strategy("scoped_cs").weights(
        (nt.close / sma(nt.close, 4) - 1.0).cs.demean().cs.scale(1.0), every="1h"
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
    assert all("SOL" not in iid for iid in res_cs_scoped.trades()["instrument_id"].to_list())

    @nt.strategy
    def cs_tmpl(lookback: Annotated[int, nt.Range(2, 4, 2)] = 2) -> nt.Strategy:
        return nt.Strategy("scoped_cs_sweep").weights(
            (nt.close / sma(nt.close, lookback) - 1.0).cs.demean().cs.scale(1.0), every="1h"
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
        cs_tmpl, data={"BTC": btc_day5, "ETH": eth_day5}, timeframe="5m", max_workers=1
    )
    for r_sc, r_rf in zip(sw_scoped.results, sw_cs_ref.results, strict=True):
        assert r_sc.equity_curve().equals(r_rf.equity_curve())

    # Referenced symbols (nt.close.on("SPY")) stay preserved when scoping traded symbol="BTC"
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

    with pytest.raises(CompilationError, match="DOGE"):
        nt.run(single_strat, data={"BTC": btc_df, "ETH": eth_df}, timeframe="5m", symbol="DOGE")
    with pytest.raises(InvalidExprError, match="symbols"):
        nt.run(single_strat, data=btc_df, timeframe="5m", symbols=cast("Any", "BTC"))
    with pytest.raises(InvalidExprError, match="empty"):
        nt.run(single_strat, data=btc_df, timeframe="5m", symbols=[])


def test_catalog_reference_symbols_csv_dir_and_canonical_tick_keys(
    tmp_path: Path, spy_1d_df: pl.DataFrame
) -> None:
    """Verify catalog reference_symbols forwarding, CSV directory loading, and tick key norm."""
    btc_5m = _make_5m_frame(_DAY5_START, n_bars=48, base_price=100.0, slope=0.2)
    prep_kw: dict[str, Any] = {
        "timeframe": "5m",
        "required_timeframes": ("5m",),
        "venue_spec": PRESET_VENUES["HYPERLIQUID_PERP"],
    }

    # 1. ParquetDataCatalog with 5m traded symbol + 1d reference symbol (no 5m ^VIX bars)
    cat_dir = tmp_path / "ref_catalog"
    cat_dir.mkdir()
    cat = ParquetDataCatalog(str(cat_dir))
    btc_inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID"),
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        price_precision=2,
    )
    vix_inst = build_synthetic_instrument(
        alias="^VIX",
        instrument_id=InstrumentId.from_str("^VIX.TRADFI"),
        venue_spec=PRESET_VENUES["EQUITY"],
        price_precision=2,
    )
    cat.write_instruments([btc_inst, vix_inst])
    for df_s, inst, tf in ((btc_5m, btc_inst, "5m"), (spy_1d_df, vix_inst, "1d")):
        cat.write_bars(
            series_to_nautilus_bars(
                normalize_ohlcv_frame(df_s, timeframe=tf), instrument=inst, timeframe=tf
            )
        )
    prepared_cat = _prepare_dataset(cat, **prep_kw, reference_symbols=frozenset({"^VIX"}))
    assert "^VIX" in prepared_cat.reference_symbols
    assert len(prepared_cat.bars_by_symbol_tf["^VIX"]["5m"]) == 48
    assert float(prepared_cat.bars_by_symbol_tf["^VIX"]["5m"].close[0]) == pytest.approx(502.0)

    # 2. AdapterDataBundle & ticks_by_symbol validate and canonicalize tick keys
    first_ts = int(normalize_ohlcv_frame(btc_5m, timeframe="5m").ts_event[0])
    tick = QuoteTick(
        btc_inst.id,
        Price(100.0, 2),
        Price(100.01, 2),
        Quantity(1.0, 4),
        Quantity(1.0, 4),
        first_ts,
        first_ts,
    )
    bundle = AdapterDataBundle(bars={"BTC": {"5m": btc_5m}}, ticks={"BTC": [tick]})
    prepared_bundle = _prepare_dataset(bundle, **prep_kw)
    assert list(prepared_bundle.ticks_by_symbol) == ["BTC"]
    assert len(prepared_bundle.ticks_by_symbol["BTC"]) == 1
    with pytest.raises(InvalidExprError, match="Symbol"):
        _prepare_dataset({"BTC": btc_5m}, **prep_kw, ticks_by_symbol={" BTC ": [tick]})

    # 3. Direct nt.run(data=csv_dir) loads per-symbol CSV files cleanly
    csv_dir = tmp_path / "direct_csvs"
    csv_dir.mkdir()
    btc_5m.write_csv(csv_dir / "BTC.csv")
    strat = (
        nt.Strategy("csv_dir_test")
        .long(enter=nt.close > sma(nt.close, 4), exit=nt.close < sma(nt.close, 4))
        .size(pct_equity=0.5)
    )
    res_csv = nt.run(strat, data=csv_dir, timeframe="5m", symbol="BTC")
    res_df = nt.run(strat, data=btc_5m, timeframe="5m", symbol="BTC")
    assert res_csv.equity_curve().equals(res_df.equity_curve())


def test_catalog_pushdown_arrow_ipc_open_timestamps_and_empty_window(tmp_path: Path) -> None:
    """Verify ParquetDataCatalog pushdown (identifiers/start/end) via Arrow IPC & open stamps."""
    btc_df = _make_5m_frame(base_price=150.0, slope=0.3)
    eth_df = _make_5m_frame(base_price=50.0, slope=-0.1)

    cat_dir = tmp_path / "pushdown_catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    btc_inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    eth_inst = build_synthetic_instrument(
        alias="ETH",
        instrument_id=InstrumentId.from_str("ETH-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    catalog.write_instruments([btc_inst, eth_inst])
    catalog.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(btc_df, timeframe="5m"), instrument=btc_inst, timeframe="5m"
        )
    )
    catalog.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(eth_df, timeframe="5m"), instrument=eth_inst, timeframe="5m"
        )
    )

    # 1. Scoped symbol + window pushdown returns exact BTC day-5 slice without loading ETH
    ds_close = _prepare_dataset(
        catalog,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert list(ds_close.instrument_id_strs) == ["BTC"]
    ref_day5 = normalize_ohlcv_frame(_filter_window(btc_df), timeframe="5m")
    np.testing.assert_array_equal(
        ds_close.bars_by_symbol_tf["BTC"]["5m"].ts_event, ref_day5.ts_event
    )
    np.testing.assert_allclose(ds_close.bars_by_symbol_tf["BTC"]["5m"].close, ref_day5.close)

    # 2. bar_timestamps="open" pads pushdown start backwards so boundary open-stamped bar is kept
    open_cat_dir = tmp_path / "open_pushdown_catalog"
    open_cat_dir.mkdir()
    open_cat = ParquetDataCatalog(str(open_cat_dir))
    open_btc_df = btc_df.with_columns(
        (pl.col("timestamp") - pl.duration(minutes=5)).alias("timestamp")
    )
    open_cat.write_instruments([btc_inst])
    open_cat.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(open_btc_df, timeframe="5m", bar_timestamps="close"),
            instrument=btc_inst,
            timeframe="5m",
        )
    )
    ds_open = _prepare_dataset(
        open_cat,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        bar_timestamps="open",
        start="2026-08-05",
        end="2026-08-05",
    )
    np.testing.assert_array_equal(
        ds_open.bars_by_symbol_tf["BTC"]["5m"].ts_event, ref_day5.ts_event
    )
    np.testing.assert_allclose(ds_open.bars_by_symbol_tf["BTC"]["5m"].close, ref_day5.close)

    # 3. Empty time window on ParquetDataCatalog raises CompilationError ("zero base-timeframe")
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        _prepare_dataset(
            catalog,
            timeframe="5m",
            required_timeframes=("5m",),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
            symbol="BTC",
            start="2026-09-01",
            end="2026-09-02",
        )


def test_catalog_pushdown_empty_ref_window_2w_open_pad_and_query_bars_fallback(
    tmp_path: Path,
) -> None:
    """Verify catalog pushdown handles empty-window ref symbols, >7d open pad, and fallback."""
    btc_df = _make_5m_frame(base_price=150.0, slope=0.3)
    # Reference symbol only has bars in July, outside the August [2026-08-05] window
    ref_df = pl.DataFrame(
        {
            "timestamp": [
                datetime(2026, 7, 1, 0, 0, tzinfo=UTC) + timedelta(days=i) for i in range(3)
            ],
            "open": [10.0, 11.0, 12.0],
            "high": [10.5, 11.5, 12.5],
            "low": [9.5, 10.5, 11.5],
            "close": [10.2, 11.2, 12.2],
            "volume": [100.0, 100.0, 100.0],
        }
    )

    cat_dir = tmp_path / "ref_window_catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    btc_inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    ref_inst = build_synthetic_instrument(
        alias="DXY",
        instrument_id=InstrumentId.from_str("DXY.TRADFI"),
        venue_spec=PRESET_VENUES["EQUITY"],
        price_precision=4,
    )
    catalog.write_instruments([btc_inst, ref_inst])
    catalog.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(btc_df, timeframe="5m"), instrument=btc_inst, timeframe="5m"
        )
    )
    catalog.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(ref_df, timeframe="1d"), instrument=ref_inst, timeframe="1d"
        )
    )

    # 1. Reference symbol with 0 bars in window yields empty series instead of crashing
    ds_ref = _prepare_dataset(
        catalog,
        timeframe="5m",
        required_timeframes=("5m",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        referenced_symbols=frozenset({"DXY"}),
        reference_symbols=frozenset({"DXY"}),
        start="2026-08-05",
        end="2026-08-05",
    )
    assert len(ds_ref.bars_by_symbol_tf["BTC"]["5m"]) > 0
    assert len(ds_ref.bars_by_symbol_tf["DXY"]["5m"]) == 0

    # 2. bar_timestamps="open" with required_timeframes=("2w",) pads >= 14d backwards
    open_2w_dir = tmp_path / "open_2w_catalog"
    open_2w_dir.mkdir()
    open_2w_cat = ParquetDataCatalog(str(open_2w_dir))
    day_df = pl.DataFrame(
        {
            "timestamp": [
                datetime(2026, 8, 1, 0, 0, tzinfo=UTC) + timedelta(days=i) for i in range(25)
            ],
            "open": [100.0 + i for i in range(25)],
            "high": [101.0 + i for i in range(25)],
            "low": [99.0 + i for i in range(25)],
            "close": [100.5 + i for i in range(25)],
            "volume": [10.0] * 25,
        }
    )
    # 2w open-stamped bar at 2026-08-01 closes at 2026-08-15 (inside [2026-08-14, 2026-08-20])
    biweek_open_df = pl.DataFrame(
        {
            "timestamp": [datetime(2026, 8, 1, 0, 0, tzinfo=UTC)],
            "open": [100.0],
            "high": [120.0],
            "low": [95.0],
            "close": [115.0],
            "volume": [500.0],
        }
    )
    open_2w_cat.write_instruments([btc_inst])
    open_2w_cat.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(day_df, timeframe="1d", bar_timestamps="close"),
            instrument=btc_inst,
            timeframe="1d",
        )
    )
    open_2w_cat.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(biweek_open_df, timeframe="2w", bar_timestamps="close"),
            instrument=btc_inst,
            timeframe="2w",
        )
    )
    ds_2w = _prepare_dataset(
        open_2w_cat,
        timeframe="1d",
        required_timeframes=("1d", "2w"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        symbol="BTC",
        bar_timestamps="open",
        start="2026-08-14",
        end="2026-08-20",
    )
    assert len(ds_2w.bars_by_symbol_tf["BTC"]["2w"]) == 1
    assert ds_2w.bars_by_symbol_tf["BTC"]["2w"].close[0] == pytest.approx(115.0)

    # 3. Fallback to query_bars when query_data_arrow_bytes raises NotImplementedError
    class _NoArrowCatalog:
        def __init__(self, inner: ParquetDataCatalog) -> None:
            self._inner = inner

        def instruments(self) -> Any:
            return self._inner.instruments()

        def query_data_arrow_bytes(self, *args: Any, **kwargs: Any) -> bytes:
            raise NotImplementedError("forced fallback")

        def query_bars(self, **kwargs: Any) -> Any:
            return self._inner.query_bars(**kwargs)

    arrow_series, _, _, _ = _ingest_catalog(
        catalog,
        timeframe="5m",
        instruments=None,
        start_ns=int(datetime(2026, 8, 5, 0, 0, tzinfo=UTC).timestamp() * 1_000_000_000),
        end_ns=int(datetime(2026, 8, 5, 23, 59, 59, tzinfo=UTC).timestamp() * 1_000_000_000),
        keep_syms=frozenset({"BTC"}),
    )
    no_arrow: Any = _NoArrowCatalog(catalog)
    fb_series, _, _, _ = _ingest_catalog(
        no_arrow,
        timeframe="5m",
        instruments=None,
        start_ns=int(datetime(2026, 8, 5, 0, 0, tzinfo=UTC).timestamp() * 1_000_000_000),
        end_ns=int(datetime(2026, 8, 5, 23, 59, 59, tzinfo=UTC).timestamp() * 1_000_000_000),
        keep_syms=frozenset({"BTC"}),
    )
    np.testing.assert_array_equal(
        arrow_series["BTC"]["5m"].ts_event, fb_series["BTC"]["5m"].ts_event
    )
    np.testing.assert_allclose(arrow_series["BTC"]["5m"].close, fb_series["BTC"]["5m"].close)
