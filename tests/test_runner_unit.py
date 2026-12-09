"""Unit and engine-integration tests for naughty.runner."""

import math
import pickle
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    Equity,
    InstrumentId,
    LiquiditySide,
    OrderSide,
    OrderType,
    Venue,
)
from nautilus_trader.persistence import ParquetDataCatalog
from nautilus_trader.trading import Strategy as NautilusStrategy

import naughty.runner.results as results_mod
from naughty.expr import CompilationError, InvalidExprError, close
from naughty.runner import (
    PRESET_VENUES,
    AssetClass,
    BacktestResult,
    BarArraySeries,
    Fees,
    SweepResult,
    VenueSpec,
    _align_reference_series_asof,
    _prepare_dataset,
    _SpreadSlipFeeModel,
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
from naughty.runner.results import (
    _annualization_periods,
    _compute_return_metrics,
    _reconstruct_fallback_equity,
)
from naughty.runner.session import _ReusableBacktestSession
from naughty.strategy import Range, Strategy, strategy
from naughty.ta import sma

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
    # Maker permits rebates down to -5bps (-0.0005), rejects below -0.0005
    assert Fees(maker=-0.0005, taker=0.0001).maker == -0.0005
    with pytest.raises(InvalidExprError, match="maker"):
        Fees(maker=-0.0006)

    for bad in (-0.001, 1.0, 3.0, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError):
            Fees(maker=cast("Any", bad))
        with pytest.raises(InvalidExprError):
            Fees(taker=cast("Any", bad))

    with pytest.raises(InvalidExprError, match="include_spread"):
        Fees(include_spread=cast("Any", 1))
    for bad_slip in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError, match="stop_slip_offset"):
            Fees(stop_slip_offset=cast("Any", bad_slip))


def test_resolve_venue_presets_validation_and_pickle_roundtrip() -> None:
    perp = resolve_venue_spec("binance_perp")
    assert perp.name == "BINANCE"
    assert perp.asset_class is AssetClass.CRYPTO_PERP
    assert perp.account_type is AccountType.MARGIN
    assert perp.symbol_suffix == "-PERP"
    assert perp.fees == Fees(0.0002, 0.0004)
    assert pickle.loads(pickle.dumps(perp)) == perp

    spot = resolve_venue_spec("BINANCE_SPOT", fees=Fees(0.0, 0.0005))
    assert spot.asset_class is AssetClass.CRYPTO_SPOT
    assert spot.account_type is AccountType.CASH
    assert spot.fees == Fees(0.0, 0.0005)

    nasdaq = resolve_venue_spec("NASDAQ")
    assert nasdaq.asset_class is AssetClass.EQUITY
    assert nasdaq.base_currency == "USD"

    hl_perp = resolve_venue_spec("HYPERLIQUID_PERP")
    hl_hip3 = resolve_venue_spec("HYPERLIQUID_HIP3")
    assert hl_perp.base_currency == "USDC"
    assert hl_hip3.fees.maker < 0.0
    assert hl_hip3.symbol_suffix == "-USD-PERP"

    custom = VenueSpec(name="CUSTOM", asset_class=AssetClass.CRYPTO_PERP, fees=Fees(0.0001, 0.0003))
    assert resolve_venue_spec(custom) == custom

    with pytest.raises(CompilationError, match="Unknown venue preset"):
        resolve_venue_spec("UNKNOWN_EXCHANGE")
    with pytest.raises(CompilationError, match="str or VenueSpec"):
        resolve_venue_spec(cast("Any", 123))
    with pytest.raises(InvalidExprError, match="Fees instance"):
        resolve_venue_spec("BINANCE_PERP", fees=cast("Any", 0.001))

    with pytest.raises(InvalidExprError, match="name"):
        VenueSpec(name="  ", asset_class=AssetClass.CRYPTO_PERP)
    with pytest.raises(InvalidExprError, match="base_currency"):
        VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, base_currency="")
    with pytest.raises(InvalidExprError, match="margin"):
        VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, margin_init=0.0)
    with pytest.raises(InvalidExprError, match="margin"):
        VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, margin_maint=1.5)


def test_infer_price_precision_and_synthetic_instruments() -> None:
    assert infer_price_precision(np.array([50_000.0, 50_100.25])) == 2
    assert infer_price_precision(np.array([150.1234, 150.5])) == 4  # preserves finer ticks
    assert infer_price_precision(np.array([12.345, 12.500])) == 4
    assert infer_price_precision(np.array([0.054321, 0.06])) == 6
    assert infer_price_precision(np.array([0.00001234, 0.00001500])) == 8
    assert infer_price_precision(np.array([], dtype=np.float64)) == 4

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
        price_precision=0,
    )
    assert isinstance(spot_inst, CurrencyPair)
    assert spot_inst.price_precision == 0

    eq_inst = build_synthetic_instrument(
        alias="AAPL",
        instrument_id=InstrumentId.from_str("AAPL.NASDAQ"),
        venue_spec=PRESET_VENUES["NASDAQ"],
        price_precision=2,
    )
    assert isinstance(eq_inst, Equity)
    assert eq_inst.margin_init == Decimal("0.25")
    assert eq_inst.margin_maint == Decimal("0.125")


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

    # ISO string, Date, and numeric epoch (s / ms / us / ns) timestamps
    iso_df = pl_df.with_columns(
        pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("timestamp")
    )
    np.testing.assert_array_equal(
        s_pl.ts_event, normalize_ohlcv_frame(iso_df, timeframe="1h").ts_event
    )

    for unit in ("s", "ms", "us", "ns"):
        ep_df = pl_df.with_columns(pl.col("timestamp").dt.epoch(unit).alias("timestamp"))
        np.testing.assert_array_equal(
            s_pl.ts_event, normalize_ohlcv_frame(ep_df, timeframe="1h").ts_event
        )

    date_df = pl.DataFrame(
        {
            "date": [
                datetime(2025, 1, 1, tzinfo=UTC).date(),
                datetime(2025, 1, 2, tzinfo=UTC).date(),
            ],
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [10.0, 20.0],
        }
    )
    s_date = normalize_ohlcv_frame(date_df, timeframe="1d")
    assert int(s_date.ts_event[1] - s_date.ts_event[0]) == 24 * _HOUR_NS

    # Unsorted rows auto-sort monotonically, and numeric aux columns preserve nulls as NaN
    rev_aux_df = pl_df.with_columns(
        pl.Series("oi", [100.0, None, 300.0, 400.0], dtype=pl.Float64)
    ).reverse()
    s_sorted = normalize_ohlcv_frame(rev_aux_df, timeframe="1h")
    np.testing.assert_array_equal(s_sorted.ts_event, s_pl.ts_event)
    assert s_sorted.aux["oi"][0] == pytest.approx(100.0)
    assert math.isnan(float(s_sorted.aux["oi"][1]))
    assert s_sorted.aux["oi"][3] == pytest.approx(400.0)

    # Open-stamped alignment shifts timestamps +1h to bar close
    s_open = normalize_ohlcv_frame(pl_df, timeframe="1h", bar_timestamps="open")
    np.testing.assert_array_equal(s_open.ts_event, s_pl.ts_event + _HOUR_NS)


def test_closed_bar_htf_resampling_zero_lookahead_and_aux_aggs() -> None:
    # 10 x 1h bars with close timestamps 01:00 .. 10:00 UTC:
    # Bucket 1: (00:00, 04:00] -> bars 0..3 -> closes at 04:00
    # Bucket 2: (04:00, 08:00] -> bars 4..7 -> closes at 08:00
    # Bucket 3: (08:00, 12:00] -> bars 8..9 (09:00, 10:00) -> INCOMPLETE, must NOT be emitted!
    df_1h = _make_1h_polars_df(10, start_hour=1).with_columns(
        pl.Series("buy_vol", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        pl.Series("spread", [2.0, 4.0, 6.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        pl.Series(
            "oi",
            [10.0, 20.0, 30.0, 40.0, math.nan, math.nan, math.nan, math.nan, 90.0, 100.0],
        ),
    )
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

    # Aux resampling rules: buy_vol=sum, spread/oi=last (all-NaN bucket -> NaN)
    assert htf_4h.aux["buy_vol"][0] == pytest.approx(10.0)
    assert htf_4h.aux["spread"][0] == pytest.approx(8.0)
    assert htf_4h.aux["oi"][0] == pytest.approx(40.0)
    assert math.isnan(float(htf_4h.aux["oi"][1]))

    # Leading partial bucket (starts at 02:00 UTC -> bucket (00:00, 04:00] missing 01:00) dropped!
    lead_df = _make_1h_polars_df(7, start_hour=2)  # 02:00..08:00 -> only (04:00, 08:00] complete!
    lead_4h = resample_closed_bars(
        normalize_ohlcv_frame(lead_df, timeframe="1h"),
        base_timeframe="1h",
        target_timeframe="4h",
    )
    assert len(lead_4h) == 1
    assert int(lead_4h.ts_event[0]) == expected_t1

    # Same timeframe returns identity; finer target raises InvalidExprError
    assert resample_closed_bars(base, base_timeframe="1h", target_timeframe="1h") is base
    with pytest.raises(InvalidExprError, match="finer timeframe"):
        resample_closed_bars(base, base_timeframe="4h", target_timeframe="1h")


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

    # 4. Single Parquet file resolves stem as symbol alias
    single_pq = tmp_path / "SOLUSDT.parquet"
    df_btc.write_parquet(single_pq)
    ds_single = _prepare_dataset(
        single_pq,
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    assert ds_single.instrument_id_strs == {"SOLUSDT": "SOLUSDT-PERP.BINANCE"}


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


@strategy
def _sweep_ma_template(
    fast_n: Annotated[int, Range(2, 3, 1)] = 2,
    slow_n: Annotated[int, Range(4, 5, 1)] = 4,
    pct_sz: Annotated[float, Range(0.2, 0.4, 0.2)] = 0.2,
) -> Strategy:
    f, s = sma(fast_n), sma(slow_n)
    return (
        Strategy(f"ma_{fast_n}_{slow_n}")
        .long(enter=f > s, exit=f < s)
        .size(pct_equity=pct_sz)
        .watch(fast=f, slow=s)
    )


def test_run_and_sweep_real_compilation_multiprocessing_and_validation() -> None:
    prices = [
        100.0,
        101.0,
        102.0,
        104.0,
        107.0,
        110.0,
        109.0,
        105.0,
        101.0,
        98.0,
        103.0,
        108.0,
    ]
    df = _make_1h_polars_df(len(prices), prices=prices)

    single_res = run(_sweep_ma_template(2, 4, 0.2), data=df, timeframe="1h", capital=10_000.0)
    assert single_res.diagnose()["trade_count"] >= 1
    assert single_res.watched().height == len(prices)
    assert single_res.equity_curve().height == len(prices)

    # Input validation on run() and sweep()
    with pytest.raises(InvalidExprError, match="StrategyTemplate"):
        run(cast("Any", _sweep_ma_template), data=df, timeframe="1h")
    with pytest.raises(InvalidExprError, match="Strategy instance"):
        run(cast("Any", "bad"), data=df, timeframe="1h")
    with pytest.raises(InvalidExprError, match="capital"):
        run(_sweep_ma_template(), data=df, timeframe="1h", capital=0.0)
    with pytest.raises(InvalidExprError, match="capital"):
        run(_sweep_ma_template(), data=df, timeframe="1h", capital=cast("Any", True))
    with pytest.raises(InvalidExprError, match="StrategyTemplate"):
        sweep(cast("Any", _sweep_ma_template()), data=df, timeframe="1h")
    for bad_w in (0, -1, True):
        with pytest.raises(InvalidExprError, match="max_workers"):
            sweep(_sweep_ma_template, data=df, timeframe="1h", max_workers=cast("Any", bad_w))

    # Compare sequential (max_workers=1) vs ProcessPoolExecutor (max_workers=2) on filtered grid
    def _filter(p: Any) -> bool:
        return bool(p.fast_n == 2 and p.slow_n in (4, 5))

    seq_res = sweep(
        _sweep_ma_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_filter,
        max_workers=1,
    )
    par_res = sweep(
        _sweep_ma_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_filter,
        max_workers=2,
    )
    assert isinstance(seq_res, SweepResult)
    assert len(seq_res) == 4
    assert len(par_res) == 4

    seq_tbl = seq_res.to_polars(sort_by="total_return", descending=True)
    par_tbl = par_res.to_polars(sort_by="total_return", descending=True)
    assert seq_tbl.height == 4
    np.testing.assert_allclose(
        seq_tbl.get_column("final_equity").to_numpy(),
        par_tbl.get_column("final_equity").to_numpy(),
    )

    best_ret = seq_res.best(metric="total_return")
    assert best_ret.diagnose()["total_return"] == pytest.approx(
        float(seq_tbl.row(0, named=True)["total_return"])
    )
    # max_drawdown defaults to minimization (`maximize=False`)
    best_dd = seq_res.best(metric="max_drawdown")
    assert best_dd.diagnose()["max_drawdown"] == pytest.approx(
        min(r.diagnose()["max_drawdown"] for r in seq_res.results)
    )

    with pytest.raises(InvalidExprError, match="unknown column"):
        seq_res.to_polars(sort_by="nonexistent")
    with pytest.raises(InvalidExprError, match="Unknown sweep metric"):
        seq_res.best(metric="nonexistent")

    # Empty grid (where filters out everything) returns empty SweepResult cleanly
    empty_sweep = sweep(
        _sweep_ma_template,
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


def test_data_validation_rejects_invalid_frames_and_mappings() -> None:
    df = _make_1h_polars_df(4)

    with pytest.raises(CompilationError, match="Duplicate timestamps"):
        normalize_ohlcv_frame(pl.concat([df, df.head(1)]), timeframe="1h")

    with pytest.raises(CompilationError, match="NaN"):
        normalize_ohlcv_frame(df.with_columns(pl.lit(float("nan")).alias("close")), timeframe="1h")

    with pytest.raises(CompilationError, match="negative"):
        normalize_ohlcv_frame(df.with_columns(pl.lit(-1.0).alias("volume")), timeframe="1h")

    with pytest.raises(CompilationError, match="empty"):
        normalize_ohlcv_frame(df.head(0), timeframe="1h")

    with pytest.raises(CompilationError, match="volume"):
        normalize_ohlcv_frame(df.drop("volume"), timeframe="1h")

    with pytest.raises(CompilationError, match="timestamp column"):
        normalize_ohlcv_frame(df.drop("timestamp"), timeframe="1h")

    with pytest.raises(InvalidExprError, match="bar_timestamps"):
        normalize_ohlcv_frame(df, timeframe="1h", bar_timestamps=cast("Any", "mid"))

    with pytest.raises(CompilationError, match="empty"):
        _prepare_dataset(
            {},
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
        )

    with pytest.raises(CompilationError, match="Missing market data"):
        _prepare_dataset(
            {"BTCUSDT": df},
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
            instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE", "ETHUSDT": "ETHUSDT-PERP.BINANCE"},
        )

    with pytest.raises(CompilationError, match="missing base timeframe"):
        _prepare_dataset(
            {"BTCUSDT": {"4h": df}},
            timeframe="1h",
            required_timeframes=("1h", "4h"),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
        )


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


def test_monthly_multi_month_breakdown_and_empty_equity_edge_case() -> None:
    ts_jan = int(datetime(2025, 1, 15, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    ts_feb = int(datetime(2025, 2, 15, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    ts_mar = int(datetime(2025, 3, 15, 0, 0, tzinfo=UTC).timestamp() * 1e9)

    eq_df = pl.DataFrame(
        {
            "ts_event": [ts_jan, ts_feb, ts_mar],
            "timestamp": [
                datetime(2025, 1, 15, 0, 0, tzinfo=UTC),
                datetime(2025, 2, 15, 0, 0, tzinfo=UTC),
                datetime(2025, 3, 15, 0, 0, tzinfo=UTC),
            ],
            "equity": [11_000.0, 11_000.0, 9_900.0],
            "drawdown": [0.0, 0.0, 0.1],
        }
    )
    trades_df = pl.DataFrame(
        {
            "position_id": ["P1", "P2"],
            "instrument_id": ["BTCUSDT-PERP.BINANCE", "BTCUSDT-PERP.BINANCE"],
            "side": ["BUY", "BUY"],
            "qty": [1.0, 1.0],
            "avg_px_open": [100.0, 100.0],
            "avg_px_close": [110.0, 90.0],
            "realized_pnl": [1_000.0, -1_100.0],
            "commission": [0.0, 0.0],
            "ts_opened": [ts_jan - _HOUR_NS, ts_mar - _HOUR_NS],
            "ts_closed": [ts_jan, ts_mar],
            "duration_ns": [_HOUR_NS, _HOUR_NS],
            "is_closed": [True, True],
        }
    )
    res = BacktestResult(
        strategy_name="multi_month",
        params={},
        timeframe="1d",
        initial_capital=10_000.0,
        final_equity=9_900.0,
        metrics={"total_return": -0.01},
        compiler_diagnostics={},
        _equity_df=eq_df,
        _trades_df=trades_df,
        _watched_df=pl.DataFrame(schema={"ts_event": pl.Int64, "symbol": pl.String}),
    )
    m = res.monthly()
    assert m.get_column("month").to_list() == ["2025-01", "2025-02", "2025-03"]
    assert m.get_column("return_pct").to_list() == pytest.approx([0.10, 0.0, -0.10])
    assert m.get_column("net_pnl").to_list() == pytest.approx([1_000.0, 0.0, -1_100.0])
    assert m.get_column("trade_count").to_list() == [1, 0, 1]
    assert m.get_column("win_rate").to_list() == pytest.approx([1.0, 0.0, 0.0])

    # Empty equity curve returns empty monthly DataFrame with canonical schema
    empty_res = BacktestResult(
        strategy_name="empty",
        params={},
        timeframe="1d",
        initial_capital=10_000.0,
        final_equity=10_000.0,
        metrics={},
        compiler_diagnostics={},
        _equity_df=eq_df.head(0),
        _trades_df=trades_df.head(0),
        _watched_df=pl.DataFrame(schema={"ts_event": pl.Int64, "symbol": pl.String}),
    )
    m_empty = empty_res.monthly()
    assert m_empty.height == 0
    assert m_empty.columns == ["month", "return_pct", "net_pnl", "trade_count", "win_rate"]


def test_spread_slip_fee_model_maker_rebate_quote_tick_guard_and_stop_slip() -> None:
    inst = build_synthetic_instrument(
        alias="BTCUSDT",
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=2,
    )
    iid_str = str(inst.id)
    ts_arr = np.array([1_000, 2_000], dtype=np.int64)
    sp_arr = np.array([4.0, 6.0], dtype=np.float64)

    model = _SpreadSlipFeeModel(
        maker=-0.0001,
        taker=0.0005,
        include_spread=True,
        stop_slip_offset=1.5,
        spread_series_by_inst={iid_str: (ts_arr, sp_arr)},
        quote_tick_insts=frozenset(),
    )

    # 1. Maker order receives negative rebate credit and NO half-spread or stop-slip surcharge
    maker_ord = SimpleNamespace(
        liquidity_side=LiquiditySide.MAKER, order_type=OrderType.LIMIT, ts_last=2_500
    )
    maker_comm = model.get_commission(maker_ord, 10.0, 100.0, inst)
    assert float(maker_comm.as_double()) == pytest.approx(-0.10)

    # 2. Taker MARKET order at ts=2500 uses causal latest spread (6.0 -> half=3.0 * 10 = 30.0)
    #    plus taker fee (0.0005 * 1000 = 0.50), NO stop_slip_offset
    mkt_ord = SimpleNamespace(
        liquidity_side=LiquiditySide.TAKER, order_type=OrderType.MARKET, ts_last=2_500
    )
    assert float(model.get_commission(mkt_ord, 10.0, 100.0, inst).as_double()) == pytest.approx(
        30.50
    )

    # 3. Taker STOP_MARKET adds stop_slip_offset (1.5 * 10 = 15.0) on top of taker + half-spread
    sl_ord = SimpleNamespace(
        liquidity_side=LiquiditySide.TAKER, order_type=OrderType.STOP_MARKET, ts_last=1_500
    )
    # At ts=1500 causal spread is 4.0 (half=2.0 * 10 = 20.0) + 0.50 fee + 15.0 slip = 35.50
    assert float(model.get_commission(sl_ord, 10.0, 100.0, inst).as_double()) == pytest.approx(
        35.50
    )

    # 4. Quote-tick guard suppresses bar half-spread surcharge to prevent double-charging
    model_ticks = _SpreadSlipFeeModel(
        maker=0.0,
        taker=0.0005,
        include_spread=True,
        stop_slip_offset=0.0,
        spread_series_by_inst={iid_str: (ts_arr, sp_arr)},
        quote_tick_insts=frozenset({iid_str}),
    )
    assert float(
        model_ticks.get_commission(mkt_ord, 10.0, 100.0, inst).as_double()
    ) == pytest.approx(0.50)


def test_align_reference_series_asof_causal_boundary_and_empty() -> None:
    src = BarArraySeries(
        ts_event=np.array([100, 300], dtype=np.int64),
        open=np.array([10.0, 20.0]),
        high=np.array([11.0, 21.0]),
        low=np.array([9.0, 19.0]),
        close=np.array([10.5, 20.5]),
        volume=np.array([1.0, 2.0]),
        aux={"vix": np.array([15.0, 25.0])},
    )
    # Target ts=50 is strictly before first ref bar (100) -> omitted;
    # ts=100, 299 -> see 10.5 (never peeks at 300!); ts=300, 400 -> see 20.5!
    aligned = _align_reference_series_asof(src, np.array([50, 100, 299, 300, 400], dtype=np.int64))
    np.testing.assert_array_equal(aligned.ts_event, np.array([100, 299, 300, 400], dtype=np.int64))
    np.testing.assert_allclose(aligned.close, np.array([10.5, 10.5, 20.5, 20.5]))
    np.testing.assert_allclose(aligned.aux["vix"], np.array([15.0, 15.0, 25.0, 25.0]))

    # Targets strictly before any source bar return empty series with preserved aux keys
    before = _align_reference_series_asof(src, np.array([10, 50], dtype=np.int64))
    assert len(before) == 0
    assert "vix" in before.aux and before.aux["vix"].size == 0


def test_cash_tearsheet_all_nan_fallback_and_registered_margin_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Single MARGIN run registers MaxDrawdown, CAGR, CalmarRatio natively on engine.portfolio
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    daily_prices = [100.0, 102.0, 106.0, 103.0, 108.0, 112.0, 109.0, 115.0]
    daily_df = pl.DataFrame(
        {
            "timestamp": [base_dt + timedelta(days=i) for i in range(len(daily_prices))],
            "open": [p - 0.5 for p in daily_prices],
            "high": [p + 1.5 for p in daily_prices],
            "low": [p - 1.5 for p in daily_prices],
            "close": daily_prices,
            "volume": [100.0] * len(daily_prices),
        }
    )
    strat = (
        Strategy("stats_check")
        .long(enter=close > close.lag(1), exit=close < close.lag(1))
        .size(pct_equity=0.5)
    )
    margin_res = run(strat, data=daily_df, timeframe="1d", capital=10_000.0, venue="BINANCE_PERP")
    margin_ret_stats = margin_res.stats()["returns"]
    assert "Max Drawdown" in margin_ret_stats
    assert "CAGR (252 days)" in margin_ret_stats
    assert "Calmar Ratio (252 days)" in margin_ret_stats

    # 2. Open-position CASH venue produces empty returns_series and NaN NT Sharpe/Sortino
    #    (while registered MaxDrawdown/CAGR default to 0.0); tearsheet() must fall back to metrics.
    hold_strat = Strategy("cash_hold").long(enter=close > 0.0, exit=False).size(pct_equity=0.5)
    cash_res = run(
        hold_strat, data=daily_df, timeframe="1d", capital=10_000.0, venue="BINANCE_SPOT"
    )
    raw_cash_returns = cash_res.stats()["returns"]
    assert raw_cash_returns
    assert math.isnan(float(raw_cash_returns["Sharpe Ratio (252 days)"]))
    assert cash_res._nautilus_returns_ts.size == 0

    captured: dict[str, Any] = {}
    orig_create = results_mod.create_tearsheet_from_stats

    def _spy_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return orig_create(**kwargs)

    monkeypatch.setattr(results_mod, "create_tearsheet_from_stats", _spy_create)
    out_html = cash_res.tearsheet(tmp_path / "cash_tearsheet.html")
    assert out_html.exists() and out_html.stat().st_size > 0
    passed_ret_stats = captured["stats_returns"]
    assert all(math.isfinite(float(v)) for v in passed_ret_stats.values())
    assert passed_ret_stats["Sharpe Ratio (252 days)"] == pytest.approx(cash_res.metrics["sharpe"])
    assert passed_ret_stats["Max Drawdown"] == pytest.approx(
        -abs(float(cash_res.metrics["max_drawdown"]))
    )
    assert "CAGR (252 days)" in passed_ret_stats
    assert "Calmar Ratio (252 days)" in passed_ret_stats

    # Also verify non-empty returns_ts with all-NaN _nautilus_stats_returns falls back cleanly
    nan_res = BacktestResult(
        strategy_name="all_nan_stats",
        params={},
        timeframe="1d",
        initial_capital=10_000.0,
        final_equity=10_500.0,
        metrics={
            "total_return": 0.05,
            "sharpe": 1.25,
            "sortino": 2.0,
            "profit_factor": 1.8,
            "max_drawdown": 0.03,
            "cagr": 0.2,
            "calmar": 6.67,
            "win_rate": 0.6,
            "expectancy": 50.0,
        },
        compiler_diagnostics={},
        _nautilus_stats_returns={"Sharpe Ratio (252 days)": float("nan")},
        _nautilus_returns_ts=np.array([1_700_000_000_000_000_000], dtype=np.int64),
        _nautilus_returns_vals=np.array([0.05], dtype=np.float64),
    )
    captured.clear()
    nan_res.tearsheet(tmp_path / "nan_fallback.html")
    assert captured["stats_returns"]["Sharpe Ratio (252 days)"] == pytest.approx(1.25)


def test_sweep_disables_nt_analysis_and_handles_unpicklable_models() -> None:
    prices = [100.0, 101.0, 103.0, 106.0, 104.0, 102.0, 105.0, 109.0, 107.0, 111.0]
    df = _make_1h_polars_df(len(prices), prices=prices)
    nt_fill = DefaultFillModel(1.0, 0.0)
    nt_fee = MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0004"))

    def _filter(p: Any) -> bool:
        return bool(p.fast_n == 2 and p.slow_n == 4)

    seq_res = sweep(
        _sweep_ma_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_filter,
        max_workers=1,
        fill_model=nt_fill,
        fee_model=nt_fee,
    )
    # Passing unpicklable NT PyO3 fill_model/fee_model with max_workers=2 must NOT crash
    par_res = sweep(
        _sweep_ma_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_filter,
        max_workers=2,
        fill_model=nt_fill,
        fee_model=nt_fee,
    )
    assert len(seq_res) == len(par_res) == 2
    for r_seq, r_par in zip(seq_res.results, par_res.results, strict=True):
        assert r_seq.final_equity == pytest.approx(r_par.final_equity)
        assert r_seq.stats()["returns"] == {}
        assert r_seq.stats()["pnls"] == {}


def test_native_margin_strategy_uses_portfolio_snapshots_for_mtm_fallback_equity() -> None:
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    prices = [100.0, 110.0, 120.0, 130.0, 140.0]
    daily_df = pl.DataFrame(
        {
            "timestamp": [base_dt + timedelta(days=i) for i in range(len(prices))],
            "open": prices,
            "high": [p + 1.0 for p in prices],
            "low": [p - 1.0 for p in prices],
            "close": prices,
            "volume": [100.0] * len(prices),
        }
    )
    dataset = _prepare_dataset(
        {"BTCUSDT": daily_df},
        timeframe="1d",
        required_timeframes=("1d",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    iid = InstrumentId.from_str(dataset.instrument_id_strs["BTCUSDT"])
    res = execute_nautilus_backtest(
        _PlainPassiveNautilusStrategy(iid, "1d"),
        dataset=dataset,
        capital=10_000.0,
    )
    eq = res.equity_curve().get_column("equity").to_list()
    assert len(eq) == len(prices)
    # Position stays open across all 5 days: intermediate MTM snapshots rise (not flat 10_000!)
    assert eq[2] > 10_005.0
    assert eq[3] > eq[2]
    assert eq[-1] == pytest.approx(res.final_equity)


def test_reconstruct_fallback_equity_vectorized_edge_cases() -> None:
    class _FakePnl:
        def __init__(self, val: float) -> None:
            self._v = val

        def as_double(self) -> float:
            return self._v

    class _FakePos:
        def __init__(
            self,
            pos_id: str,
            inst_id: str,
            ts_opened: int,
            ts_closed: int | None,
            pnl: float | None,
        ) -> None:
            self.id = pos_id
            self.instrument_id = inst_id
            self.ts_opened = ts_opened
            self.ts_closed = ts_closed
            self.is_closed = ts_closed is not None
            self.realized_pnl = _FakePnl(pnl) if pnl is not None else None

    # 1. Empty merged_ts
    assert (
        _reconstruct_fallback_equity(
            merged_ts=np.empty(0, dtype=np.int64),
            initial_capital=1_000.0,
            final_equity=1_000.0,
            positions=[],
        )
        == []
    )

    # 2. Zero trades
    ts = np.array([10, 20, 30, 40], dtype=np.int64)
    assert _reconstruct_fallback_equity(
        merged_ts=ts, initial_capital=1_000.0, final_equity=1_050.0, positions=[]
    ) == [(10, 1_000.0), (20, 1_000.0), (30, 1_000.0), (40, 1_050.0)]

    # 3. Pre-first-trade, exact same-ts multi-close aggregation, and post-last-trade
    positions = [
        _FakePos("P1", "BTC.BINANCE", 10, 20, 50.0),
        _FakePos("P2", "ETH.BINANCE", 12, 20, -15.0),
        _FakePos("P3", "SOL.BINANCE", 25, 30, 100.0),
        _FakePos("P4", "BTC.BINANCE", 35, None, 999.0),  # open, ignored until final_equity
    ]
    pts = _reconstruct_fallback_equity(
        merged_ts=np.array([10, 15, 20, 25, 30, 40], dtype=np.int64),
        initial_capital=1_000.0,
        final_equity=1_200.0,
        positions=positions,
    )
    assert pts == [
        (10, 1_000.0),
        (15, 1_000.0),
        (20, 1_035.0),
        (25, 1_035.0),
        (30, 1_135.0),
        (40, 1_200.0),
    ]


def test_reusable_session_reset_preserves_registered_statistics_and_snapshot_order() -> None:
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    prices = [100.0, 110.0, 120.0, 130.0, 140.0]
    daily_df = pl.DataFrame(
        {
            "timestamp": [base_dt + timedelta(days=i) for i in range(len(prices))],
            "open": prices,
            "high": [p + 1.0 for p in prices],
            "low": [p - 1.0 for p in prices],
            "close": prices,
            "volume": [100.0] * len(prices),
        }
    )
    dataset = _prepare_dataset(
        {"BTCUSDT": daily_df},
        timeframe="1d",
        required_timeframes=("1d",),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    iid = InstrumentId.from_str(dataset.instrument_id_strs["BTCUSDT"])
    sess = _ReusableBacktestSession(dataset=dataset, capital=10_000.0, run_analysis=True)
    try:
        res1 = sess.run_strategy(_PlainPassiveNautilusStrategy(iid, "1d"), strategy_name="run1")
        res2 = sess.run_strategy(_PlainPassiveNautilusStrategy(iid, "1d"), strategy_name="run2")
        for res in (res1, res2):
            rets = res.stats()["returns"]
            assert "Max Drawdown" in rets
            assert "CAGR (252 days)" in rets
            assert "Calmar Ratio (252 days)" in rets
        assert res1.final_equity == pytest.approx(res2.final_equity)
    finally:
        sess.dispose()


def test_sweep_rejects_bool_capital_and_logs_specific_unpicklable_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    df = _make_1h_polars_df(10)
    with pytest.raises(InvalidExprError, match="capital"):
        sweep(_sweep_ma_template, data=df, timeframe="1h", capital=True)

    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        sweep(
            _sweep_ma_template,
            data=df,
            timeframe="1h",
            capital=10_000.0,
            where=lambda p: bool(p.fast_n == 2 and p.slow_n == 4),
            max_workers=2,
            fill_model=DefaultFillModel(1.0, 0.0),
        )
    assert any("fill_model (DefaultFillModel)" in rec.message for rec in caplog.records)


def test_collect_snapshot_equity_sorts_out_of_order_and_keeps_latest_same_ts() -> None:
    class _Money:
        def __init__(self, v: float) -> None:
            self._v = v

        def as_double(self) -> float:
            return self._v

    class _Snap:
        def __init__(self, ts_event: int, eq: float) -> None:
            self.ts_event = ts_event
            self.base_currency_equity = _Money(eq)

    class _FakeAcc:
        id = "ACC-1"

        def is_cash_account(self) -> bool:
            return False

    class _FakePortfolio:
        def account(self, _v: Any) -> _FakeAcc:
            return _FakeAcc()

        def snapshots(self, _acc_id: Any) -> list[_Snap]:
            # Unsorted + duplicate ts=20 (later entry 10_250 must win via stable mergesort)
            return [_Snap(30, 10_400.0), _Snap(20, 10_100.0), _Snap(20, 10_250.0)]

    fake_sess: Any = SimpleNamespace(
        _run_analysis=True,
        _traded_venues=["V1"],
        _per_venue_cap=10_000.0,
        _engine=SimpleNamespace(portfolio=_FakePortfolio()),
    )
    pts = _ReusableBacktestSession._collect_snapshot_equity(
        fake_sess,
        merged_ts=np.array([10, 20, 25, 30, 40], dtype=np.int64),
        final_equity=10_500.0,
    )
    assert pts == [
        (10, 10_000.0),
        (20, 10_250.0),
        (25, 10_250.0),
        (30, 10_400.0),
        (40, 10_500.0),
    ]


def test_equity_margin_forwarding_and_rth_annualization() -> None:
    custom_eq = VenueSpec(
        name="NYSE",
        asset_class=AssetClass.EQUITY,
        base_currency="USD",
        margin_init=0.5,
        margin_maint=0.25,
    )
    inst = build_synthetic_instrument(
        alias="SPY",
        instrument_id=InstrumentId.from_str("SPY.NYSE"),
        venue_spec=custom_eq,
        price_precision=2,
    )
    assert isinstance(inst, Equity)
    assert inst.margin_init == Decimal("0.5")
    assert inst.margin_maint == Decimal("0.25")

    min_ns = 60 * 1_000_000_000
    day_ns = 86_400 * 1_000_000_000
    assert math.isclose(_annualization_periods(min_ns, AssetClass.EQUITY), 252.0 * 390.0)
    assert _annualization_periods(day_ns, AssetClass.EQUITY) == 252.0
    assert math.isclose(_annualization_periods(min_ns, AssetClass.CRYPTO_PERP), 365.25 * 1_440.0)

    eq_ts = np.arange(1, 5, dtype=np.int64) * min_ns
    eq_vals = np.array([100_100.0, 99_950.0, 100_250.0, 100_400.0], dtype=np.float64)
    _, _, _, _, eq_sharpe, eq_sortino, _ = _compute_return_metrics(
        eq_ts,
        eq_vals,
        initial_capital=100_000.0,
        final_equity=100_400.0,
        tf_ns=min_ns,
        asset_class=AssetClass.EQUITY,
    )
    _, _, _, _, cr_sharpe, cr_sortino, _ = _compute_return_metrics(
        eq_ts,
        eq_vals,
        initial_capital=100_000.0,
        final_equity=100_400.0,
        tf_ns=min_ns,
        asset_class=AssetClass.CRYPTO_PERP,
    )
    expected_ratio = math.sqrt((252.0 * 390.0) / (365.25 * 1_440.0))
    assert math.isclose(eq_sharpe / cr_sharpe, expected_ratio, rel_tol=1e-12)
    assert math.isclose(eq_sortino / cr_sortino, expected_ratio, rel_tol=1e-12)
