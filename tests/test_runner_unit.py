"""Unit and engine-integration tests for naughty.runner."""

from __future__ import annotations

import pickle
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.model import (
    AccountType,
    Bar,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    Equity,
    InstrumentId,
    OmsType,
    OrderSide,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog
from nautilus_trader.trading import Strategy as NautilusStrategy

import naughty.compiler
from naughty.expr import CompilationError, InvalidExprError, close, open_
from naughty.runner import (
    PRESET_VENUES,
    AssetClass,
    BacktestResult,
    Fees,
    SweepResult,
    VenueSpec,
    _prepare_dataset,
    build_synthetic_instrument,
    execute_nautilus_backtest,
    infer_price_precision,
    make_bar_type,
    normalize_ohlcv_frame,
    resample_closed_bars,
    resolve_venue_spec,
    run,
    series_to_nautilus_bars,
    sweep,
)
from naughty.strategy import Range, Strategy, strategy

_HOUR_NS = 3_600 * 1_000_000_000


def _make_1h_polars_df(
    n_bars: int = 12,
    *,
    start_hour: int = 1,
    prices: list[float] | None = None,
) -> pl.DataFrame:
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    timestamps = [base_dt + timedelta(hours=start_hour + i) for i in range(n_bars)]
    closes = prices if prices is not None else [100.0 + float(i) * 2.0 for i in range(n_bars)]
    opens = [c - 0.5 for c in closes]
    highs = [c + 1.5 for c in closes]
    lows = [c - 1.5 for c in closes]
    vols = [10.0 + float(i) for i in range(n_bars)]
    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


# --- 1. Fees & Venue Preset Tests ---


def test_fees_ratio_scale_validation() -> None:
    f = Fees(maker=0.0002, taker=0.0004)
    assert f.maker == 0.0002
    assert f.taker == 0.0004
    assert Fees() == Fees(0.0, 0.0)

    for bad in (-0.001, 1.0, 3.0, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError):
            Fees(maker=cast("Any", bad))
        with pytest.raises(InvalidExprError):
            Fees(taker=cast("Any", bad))


def test_resolve_venue_presets_and_fee_override() -> None:
    perp = resolve_venue_spec("binance_perp")
    assert perp.name == "BINANCE"
    assert perp.asset_class is AssetClass.CRYPTO_PERP
    assert perp.account_type is AccountType.MARGIN
    assert perp.oms_type is OmsType.NETTING
    assert perp.base_currency == "USDT"
    assert perp.symbol_suffix == "-PERP"
    assert perp.fees == Fees(0.0002, 0.0004)

    spot = resolve_venue_spec("BINANCE_SPOT", fees=Fees(0.0, 0.0005))
    assert spot.asset_class is AssetClass.CRYPTO_SPOT
    assert spot.account_type is AccountType.CASH
    assert spot.fees == Fees(0.0, 0.0005)

    nasdaq = resolve_venue_spec("NASDAQ")
    assert nasdaq.asset_class is AssetClass.EQUITY
    assert nasdaq.base_currency == "USD"

    custom = VenueSpec(name="CUSTOM", asset_class=AssetClass.CRYPTO_PERP, fees=Fees(0.0001, 0.0003))
    assert resolve_venue_spec(custom) == custom

    with pytest.raises(CompilationError, match="Unknown venue preset"):
        resolve_venue_spec("UNKNOWN_EXCHANGE")


def test_infer_price_precision_and_synthetic_instruments() -> None:
    assert infer_price_precision(np.array([50_000.0, 50_100.25])) == 2
    assert infer_price_precision(np.array([12.345, 12.500])) == 4
    assert infer_price_precision(np.array([0.054321, 0.06])) == 6
    assert infer_price_precision(np.array([0.00001234, 0.00001500])) == 8

    perp_inst = build_synthetic_instrument(
        alias="BTCUSDT",
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    assert isinstance(perp_inst, CryptoPerpetual)
    assert perp_inst.price_precision == 2

    spot_inst = build_synthetic_instrument(
        alias="ETHUSDT",
        instrument_id=InstrumentId.from_str("ETHUSDT.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_SPOT"],
        price_precision=2,
    )
    assert isinstance(spot_inst, CurrencyPair)

    eq_inst = build_synthetic_instrument(
        alias="AAPL",
        instrument_id=InstrumentId.from_str("AAPL.NASDAQ"),
        venue_spec=PRESET_VENUES["NASDAQ"],
        price_precision=2,
    )
    assert isinstance(eq_inst, Equity)


# --- 2. Flexible Data Ingestion & Closed-Bar Zero-Lookahead HTF Resampling ---


def test_normalize_polars_and_pandas_datetime_and_epoch_formats() -> None:
    pl_df = _make_1h_polars_df(4)
    s_pl = normalize_ohlcv_frame(pl_df, timeframe="1h")
    assert len(s_pl) == 4
    assert int(s_pl.ts_event[1] - s_pl.ts_event[0]) == _HOUR_NS

    # Pandas with DatetimeIndex (no explicit timestamp column, zero pyarrow dependency)
    pd_idx = pd.DatetimeIndex(pl_df.get_column("timestamp").to_list())
    pd_df = pd.DataFrame(
        {
            "open": pl_df.get_column("open").to_list(),
            "high": pl_df.get_column("high").to_list(),
            "low": pl_df.get_column("low").to_list(),
            "close": pl_df.get_column("close").to_list(),
            "volume": pl_df.get_column("volume").to_list(),
        },
        index=pd_idx,
    )
    s_pd = normalize_ohlcv_frame(pd_df, timeframe="1h")
    np.testing.assert_array_equal(s_pl.ts_event, s_pd.ts_event)
    np.testing.assert_allclose(s_pl.close, s_pd.close)

    # ISO string timestamps & millisecond integer timestamps
    iso_df = pl_df.with_columns(
        pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("timestamp")
    )
    s_iso = normalize_ohlcv_frame(iso_df, timeframe="1h")
    np.testing.assert_array_equal(s_pl.ts_event, s_iso.ts_event)

    ms_df = pl_df.with_columns((pl.col("timestamp").dt.epoch("ms")).alias("timestamp"))
    s_ms = normalize_ohlcv_frame(ms_df, timeframe="1h")
    np.testing.assert_array_equal(s_pl.ts_event, s_ms.ts_event)

    # Open-stamped alignment shifts timestamps +1h to bar close
    s_open = normalize_ohlcv_frame(pl_df, timeframe="1h", bar_timestamps="open")
    np.testing.assert_array_equal(s_open.ts_event, s_pl.ts_event + _HOUR_NS)


def test_closed_bar_htf_resampling_zero_lookahead() -> None:
    # 10 x 1h bars with close timestamps 01:00 .. 10:00 UTC:
    # Bucket 1: (00:00, 04:00] -> bars 0..3 -> closes at 04:00
    # Bucket 2: (04:00, 08:00] -> bars 4..7 -> closes at 08:00
    # Bucket 3: (08:00, 12:00] -> bars 8..9 (09:00, 10:00) -> INCOMPLETE, must NOT be emitted!
    df_1h = _make_1h_polars_df(10, start_hour=1)
    base = normalize_ohlcv_frame(df_1h, timeframe="1h")
    htf_4h = resample_closed_bars(base, base_timeframe="1h", target_timeframe="4h")

    assert len(htf_4h) == 2
    expected_t0 = int(base.ts_event[3])  # 04:00 UTC (exact close of 4th 1h bar!)
    expected_t1 = int(base.ts_event[7])  # 08:00 UTC (exact close of 8th 1h bar!)
    assert list(htf_4h.ts_event) == [expected_t0, expected_t1]

    assert htf_4h.open[0] == pytest.approx(float(base.open[0]))
    assert htf_4h.high[0] == pytest.approx(float(np.max(base.high[0:4])))
    assert htf_4h.low[0] == pytest.approx(float(np.min(base.low[0:4])))
    assert htf_4h.close[0] == pytest.approx(float(base.close[3]))
    assert htf_4h.volume[0] == pytest.approx(float(np.sum(base.volume[0:4])))

    assert htf_4h.open[1] == pytest.approx(float(base.open[4]))
    assert htf_4h.close[1] == pytest.approx(float(base.close[7]))


def test_prepare_dataset_multi_symbol_parquet_and_catalog(tmp_path: Path) -> None:
    df_btc = _make_1h_polars_df(8, prices=[100.0 + i for i in range(8)])
    df_eth = _make_1h_polars_df(8, prices=[20.0 + 0.5 * i for i in range(8)])

    # 1. Single stacked DataFrame with "symbol" column
    stacked = pl.concat(
        [
            df_btc.with_columns(pl.lit("BTCUSDT").alias("symbol")),
            df_eth.with_columns(pl.lit("ETHUSDT").alias("symbol")),
        ]
    )
    ds_stacked = _prepare_dataset(
        stacked,
        timeframe="1h",
        required_timeframes=("1h", "4h"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    assert set(ds_stacked.instrument_id_strs) == {"BTCUSDT", "ETHUSDT"}
    assert len(ds_stacked.bars_by_symbol_tf["BTCUSDT"]["4h"]) == 2
    # _PreparedDataset is 100% pickleable for ProcessPoolExecutor workers
    unpickled = pickle.loads(pickle.dumps(ds_stacked))
    assert unpickled.instrument_id_strs == ds_stacked.instrument_id_strs

    # 2. Parquet file directory
    pq_dir = tmp_path / "pq_bars"
    pq_dir.mkdir()
    df_btc.write_parquet(pq_dir / "BTCUSDT.parquet")
    df_eth.write_parquet(pq_dir / "ETHUSDT.parquet")
    ds_dir = _prepare_dataset(
        pq_dir,
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    assert set(ds_dir.instrument_id_strs) == {"BTCUSDT", "ETHUSDT"}

    # 3. Native ParquetDataCatalog
    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    inst = build_synthetic_instrument(
        alias="BTCUSDT",
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    base_series = normalize_ohlcv_frame(df_btc, timeframe="1h")
    naut_bars = series_to_nautilus_bars(base_series, instrument=inst, timeframe="1h")
    catalog.write_instruments([inst])
    catalog.write_bars(naut_bars)

    ds_cat = _prepare_dataset(
        catalog,
        timeframe="1h",
        required_timeframes=("1h", "4h"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    assert ds_cat.instrument_id_strs == {"BTCUSDT": "BTCUSDT-PERP.BINANCE"}
    assert len(ds_cat.bars_by_symbol_tf["BTCUSDT"]["1h"]) == 8
    assert len(ds_cat.bars_by_symbol_tf["BTCUSDT"]["4h"]) == 2


# --- 3. Real BacktestEngine Execution, Diagnostics, Watched & Sweep Tests ---


class _MockTwoTradeNautilusStrategy(NautilusStrategy):
    """Minimal native Nautilus Strategy executing 2 netting round-trips and recording hooks."""

    def __new__(cls, *args: object, **kwargs: object) -> _MockTwoTradeNautilusStrategy:
        return NautilusStrategy.__new__(cls)

    def __init__(
        self,
        instrument_id: InstrumentId,
        timeframe: str = "1h",
        qty_units: float = 10.0,
    ) -> None:
        super().__init__()
        self._inst_id = instrument_id
        self._timeframe = timeframe
        self._qty_units = qty_units
        self._step = 0
        self._watched: list[dict[str, Any]] = []
        self._eq_points: list[tuple[int, float]] = []

    def on_start(self) -> None:
        self.subscribe_bars(make_bar_type(self._inst_id, self._timeframe))

    def on_bar(self, bar: Bar) -> None:
        self._step += 1
        inst = self.cache.instrument(self._inst_id)
        assert inst is not None
        qty = inst.make_qty(self._qty_units)

        # Round-trip 1: buy bar 1, sell bar 3; Round-trip 2: buy bar 4, sell bar 6
        if self._step in (1, 4):
            self.submit_order(self.order_factory.market(self._inst_id, OrderSide.BUY, qty))
        elif self._step in (3, 6):
            self.submit_order(
                self.order_factory.market(
                    self._inst_id,
                    OrderSide.SELL,
                    qty,
                    reduce_only=True,
                )
            )

        venue = Venue(self._inst_id.venue.value)
        usdt = Currency.from_str("USDT")
        acc = self.portfolio.account(venue)
        cash = acc.balance_total(usdt).as_double() if acc is not None else 100_000.0
        unreal_map = self.portfolio.unrealized_pnls(venue)
        unreal = unreal_map[usdt].as_double() if unreal_map and usdt in unreal_map else 0.0
        self._eq_points.append((bar.ts_event, cash + unreal))
        self._watched.append(
            {
                "ts_event": bar.ts_event,
                "symbol": "BTCUSDT",
                "close_px": bar.close.as_double(),
                "step": float(self._step),
            }
        )

    def naughty_watched_records(self) -> list[dict[str, Any]]:
        return self._watched

    def naughty_diagnostics(self) -> dict[str, int]:
        return {
            "stop_hits": 1,
            "tp_hits": 1,
            "trail_hits": 0,
            "max_hold_exits": 0,
            "signal_exits": 0,
            "rebalances": 0,
            "dust_skips": 0,
            "conflict_skips": 0,
            "late_bars": 0,
        }

    def naughty_equity_points(self) -> list[tuple[int, float]]:
        return self._eq_points


def test_execute_nautilus_backtest_metrics_summary_diagnose_and_frames() -> None:
    # Trade 1: 100 -> 120 (win); Trade 2: 120 -> 110 (loss)
    prices = [100.0, 110.0, 120.0, 120.0, 115.0, 110.0, 112.0, 114.0]
    df = _make_1h_polars_df(len(prices), prices=prices)
    dataset = _prepare_dataset(
        {"BTCUSDT": df},
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    inst_id = InstrumentId.from_str(dataset.instrument_id_strs["BTCUSDT"])
    mock_strat = _MockTwoTradeNautilusStrategy(inst_id, timeframe="1h", qty_units=10.0)

    res = execute_nautilus_backtest(
        mock_strat,
        dataset=dataset,
        capital=10_000.0,
        strategy_name="mock_two_trades",
        params={"qty_units": 10.0},
    )
    assert isinstance(res, BacktestResult)

    # Both netting round-trips (snapshot + final position) are captured!
    trades_df = res.trades()
    assert trades_df.height == 2
    assert list(trades_df.get_column("is_closed")) == [True, True]

    diag = res.diagnose()
    assert diag["strategy_name"] == "mock_two_trades"
    assert diag["trade_count"] == 2
    assert diag["win_rate"] == pytest.approx(0.5)
    assert diag["profit_factor"] > 1.0
    assert diag["total_return"] > 0.0
    assert diag["turnover"] > 0.0
    assert diag["fee_drag_pct"] > 0.0
    assert diag["max_drawdown"] > 0.0
    assert diag["stop_hits"] == 1
    assert diag["stop_hit_rate"] == pytest.approx(0.5)

    watched_df = res.watched()
    assert watched_df.height == len(prices)
    assert watched_df.columns == ["ts_event", "symbol", "close_px", "step"]

    eq_df = res.equity_curve()
    assert eq_df.height == len(prices)
    assert "drawdown" in eq_df.columns

    summary_text = res.summary()
    assert "mock_two_trades" in summary_text
    assert "Sharpe" in summary_text
    assert "Profit Factor" in summary_text


def test_run_and_sweep_parent_filtered_pipeline_with_stubbed_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = [100.0, 108.0, 118.0, 115.0, 112.0, 108.0, 110.0, 112.0]
    df = _make_1h_polars_df(len(prices), prices=prices)

    @strategy
    def sized_template(
        qty_scale: Annotated[int, Range(5, 15, 5)] = 10,
        cap_limit: Annotated[int, Range(10, 20, 10)] = 20,
    ) -> Strategy:
        # Encode qty_scale into strategy name so stub compiler varies sizing deterministically
        return (
            Strategy(f"scaled_{qty_scale}_{cap_limit}")
            .long(enter=close > open_, exit=close < open_)
            .size(pct_equity=0.5)
        )

    def _fake_compile(strat: Strategy, *, instruments: Any, timeframe: str, **_: Any) -> Any:
        qty_val = float(strat.name.split("_")[1])
        iid = InstrumentId.from_str(next(iter(instruments.values())))
        return _MockTwoTradeNautilusStrategy(iid, timeframe=timeframe, qty_units=qty_val)

    monkeypatch.setattr(naughty.compiler, "compile_strategy", _fake_compile)

    single_res = run(sized_template(10, 20), data=df, timeframe="1h", capital=10_000.0)
    assert single_res.diagnose()["trade_count"] == 2

    # Passing unbuilt StrategyTemplate directly to run() gives clear guidance error
    with pytest.raises(InvalidExprError, match="StrategyTemplate"):
        run(cast("Any", sized_template), data=df, timeframe="1h")

    sweep_res = sweep(
        sized_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=lambda p: p.qty_scale < p.cap_limit,
        max_workers=1,
    )
    assert isinstance(sweep_res, SweepResult)
    # Valid combos with qty_scale < cap_limit: (5,10), (5,20), (10,20), (15,20) = 4
    assert len(sweep_res) == 4

    table = sweep_res.to_polars(sort_by="total_return", descending=True)
    assert table.height == 4
    assert int(table.row(0, named=True)["qty_scale"]) == 15

    best_ret = sweep_res.best(metric="total_return")
    assert best_ret.params["qty_scale"] == 15

    # max_drawdown defaults to minimization (`maximize=False`)
    best_dd = sweep_res.best(metric="max_drawdown")
    assert best_dd.params["qty_scale"] == 5

    # Empty grid (where filters out everything) returns empty SweepResult cleanly
    empty_sweep = sweep(
        sized_template,
        data=df,
        timeframe="1h",
        where=lambda _: False,
        max_workers=1,
    )
    assert len(empty_sweep) == 0
    assert empty_sweep.to_polars().height == 0
    with pytest.raises(InvalidExprError, match="zero results"):
        empty_sweep.best()


class _PlainPassiveNautilusStrategy(NautilusStrategy):
    """Minimal native Nautilus Strategy without custom naughty_* hooks to test fallback paths."""

    def __new__(cls, *args: object, **kwargs: object) -> _PlainPassiveNautilusStrategy:
        return NautilusStrategy.__new__(cls)

    def __init__(self, instrument_id: InstrumentId, timeframe: str = "1h") -> None:
        super().__init__()
        self._inst_id = instrument_id
        self._timeframe = timeframe
        self._done = False

    def on_start(self) -> None:
        self.subscribe_bars(make_bar_type(self._inst_id, self._timeframe))

    def on_bar(self, bar: Bar) -> None:
        del bar
        if not self._done:
            inst = self.cache.instrument(self._inst_id)
            assert inst is not None
            self.submit_order(
                self.order_factory.market(self._inst_id, OrderSide.BUY, inst.make_qty(1.0))
            )
            self._done = True


def test_fallback_equity_curve_and_custom_instrument_venue_registration() -> None:
    df = _make_1h_polars_df(6, prices=[100.0, 102.0, 105.0, 104.0, 108.0, 110.0])
    dataset = _prepare_dataset(
        {"BTCUSDT": df},
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        instruments={"BTCUSDT": "BTCUSDT.BYBIT"},
    )
    iid = InstrumentId.from_str("BTCUSDT.BYBIT")
    res = execute_nautilus_backtest(
        _PlainPassiveNautilusStrategy(iid, "1h"),
        dataset=dataset,
        capital=5_000.0,
    )
    assert res.final_equity > 5_000.0
    assert res.equity_curve().height == 6
    assert res.watched().height == 0


def test_data_validation_rejects_nan_duplicates_and_missing_columns(tmp_path: Path) -> None:
    df = _make_1h_polars_df(4)

    # Duplicate timestamps rejected
    dup_df = pl.concat([df, df.head(1)])
    with pytest.raises(CompilationError, match="Duplicate timestamps"):
        normalize_ohlcv_frame(dup_df, timeframe="1h")

    # NaN price rejected
    nan_df = df.with_columns(pl.lit(float("nan")).alias("close"))
    with pytest.raises(CompilationError, match="NaN"):
        normalize_ohlcv_frame(nan_df, timeframe="1h")

    # Missing required column rejected
    bad_cols = df.drop("volume")
    with pytest.raises(CompilationError, match="volume"):
        normalize_ohlcv_frame(bad_cols, timeframe="1h")

    # Single Parquet file ingestion resolves stem as symbol alias
    single_pq = tmp_path / "SOLUSDT.parquet"
    df.write_parquet(single_pq)
    ds_single = _prepare_dataset(
        single_pq,
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    assert ds_single.instrument_id_strs == {"SOLUSDT": "SOLUSDT-PERP.BINANCE"}


def test_binance_spot_multi_currency_cash_venue_and_mtm_equity() -> None:
    # 1. Exact cash + base-asset MTM check on AccountType.CASH (`BINANCE_SPOT` / `BINANCE`):
    # Buy 1.0 BTC at 50_000 (0.1% fee = 50 USDT -> 49_950 USDT cash) and hold to close 52_000
    spot_df = pl.DataFrame(
        {
            "timestamp": [
                datetime(2025, 1, 1, 1, 0, tzinfo=UTC),
                datetime(2025, 1, 1, 2, 0, tzinfo=UTC),
            ],
            "open": [50_000.0, 51_000.0],
            "high": [50_100.0, 52_100.0],
            "low": [49_900.0, 50_900.0],
            "close": [50_000.0, 52_000.0],
            "volume": [10.0, 10.0],
        }
    )
    ds_spot = _prepare_dataset(
        {"BTCUSDT": spot_df},
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_SPOT"],
    )
    iid = InstrumentId.from_str("BTCUSDT.BINANCE")
    hold_res = execute_nautilus_backtest(
        _PlainPassiveNautilusStrategy(iid, "1h"),
        dataset=ds_spot,
        capital=100_000.0,
    )
    assert hold_res.final_equity == pytest.approx(101_950.0)

    # 2. End-to-end `nt.run(..., venue="BINANCE_SPOT")` with compiled Strategy fills
    prices = [100.0, 98.0, 104.0, 108.0, 103.0, 99.0, 105.0, 112.0]
    bars = _make_1h_polars_df(len(prices), prices=prices)
    spot_strat = (
        Strategy("spot_breakout")
        .long(enter=close > close.lag(1), exit=close < close.lag(1))
        .size(pct_equity=0.5)
    )
    e2e_spot = run(
        spot_strat,
        data=bars,
        timeframe="1h",
        capital=10_000.0,
        venue="BINANCE_SPOT",
    )
    diag = e2e_spot.diagnose()
    assert diag["trade_count"] >= 1
    assert float(diag["final_equity"]) > 9_000.0


def test_weekly_1w_resampling_aligns_to_iso_monday_utc() -> None:
    # 16 daily bars with close timestamps from Tue 2025-01-07 00:00 UTC (close of Mon Jan 6)
    # through Wed 2025-01-22 00:00 UTC:
    # Week 1: (2025-01-06, 2025-01-13] -> 7 bars (idx 0..6), closes Mon Jan 13 00:00 UTC
    # Week 2: (2025-01-13, 2025-01-20] -> 7 bars (idx 7..13), closes Mon Jan 20 00:00 UTC
    # Trailing partial week (idx 14..15: Jan 21, Jan 22) must be dropped!
    first_close = datetime(2025, 1, 7, 0, 0, tzinfo=UTC)
    timestamps = [first_close + timedelta(days=i) for i in range(16)]
    closes = [200.0 + float(i) * 3.0 for i in range(16)]
    daily_df = pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": [c - 1.0 for c in closes],
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [100.0 + float(i) for i in range(16)],
        }
    )
    base_1d = normalize_ohlcv_frame(daily_df, timeframe="1d")
    weekly = resample_closed_bars(base_1d, base_timeframe="1d", target_timeframe="1w")

    assert len(weekly) == 2
    mon_1 = datetime(2025, 1, 13, 0, 0, tzinfo=UTC)
    mon_2 = datetime(2025, 1, 20, 0, 0, tzinfo=UTC)
    assert mon_1.weekday() == 0
    assert mon_2.weekday() == 0
    assert int(weekly.ts_event[0]) == int(mon_1.timestamp() * 1_000_000_000)
    assert int(weekly.ts_event[1]) == int(mon_2.timestamp() * 1_000_000_000)
    assert weekly.open[0] == pytest.approx(float(base_1d.open[0]))
    assert weekly.close[0] == pytest.approx(float(base_1d.close[6]))
    assert weekly.volume[0] == pytest.approx(float(np.sum(base_1d.volume[0:7])))
    assert weekly.open[1] == pytest.approx(float(base_1d.open[7]))
    assert weekly.close[1] == pytest.approx(float(base_1d.close[13]))


def test_pandas_is_optional_and_lazy_imported(tmp_path: Path) -> None:
    tearsheet_path = tmp_path / "blocked_tearsheet.html"
    script = f"""
import sys
from datetime import UTC, datetime, timedelta
from importlib.abc import MetaPathFinder

class BlockPandas(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            raise ModuleNotFoundError("No module named 'pandas'", name="pandas")
        return None

sys.meta_path.insert(0, BlockPandas())

import polars as pl
import naughty as nt
from naughty.ta import close

assert "pandas" not in sys.modules

start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
prices = [100.0, 99.0, 102.0, 105.0, 103.0, 101.0, 106.0]
df = pl.DataFrame({{
    "timestamp": [start + timedelta(hours=i) for i in range(len(prices))],
    "open": prices,
    "high": [p + 1.0 for p in prices],
    "low": [p - 1.0 for p in prices],
    "close": prices,
    "volume": [10.0] * len(prices),
}})
strat = (
    nt.Strategy("no_pandas_test")
    .long(enter=close > close.lag(1), exit=close < close.lag(1))
    .size(pct_equity=0.5)
)
res = nt.run(strat, data=df, timeframe="1h", capital=10_000.0)
assert res.summary()
assert res.monthly().height >= 1
assert "pandas" not in sys.modules

try:
    res.tearsheet({str(tearsheet_path)!r})
except ImportError as exc:
    assert "naughty[pandas]" in str(exc)
else:
    raise AssertionError("Expected ImportError when pandas is unavailable")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
