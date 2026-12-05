"""End-to-end showcase tests exercising the full naughty DSL, compiler, and runner."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Annotated

import numpy as np
import polars as pl

import naughty as nt
from naughty.ta import atr, close, ema, rsi, sma, volume


def _make_wave_ohlcv(
    n_bars: int,
    *,
    base_price: float = 100.0,
    trend_per_bar: float = 0.08,
    amp: float = 12.0,
    period: float = 45.0,
    vol_level: float = 2_000.0,
    phase: float = 0.0,
) -> pl.DataFrame:
    start = datetime(2025, 1, 1, 1, 0, tzinfo=UTC)
    timestamps = [start + timedelta(hours=i) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    closes = base_price + trend_per_bar * idx + amp * np.sin(2.0 * np.pi * idx / period + phase)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    spread = np.maximum(np.abs(closes - opens) + 1.2, 1.5)
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    vols = np.full(n_bars, vol_level, dtype=np.float64)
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


def test_e2e_original_sma_crossover_momentum_with_brackets() -> None:
    bars = _make_wave_ohlcv(220, base_price=120.0, trend_per_bar=0.05, amp=18.0, period=55.0)
    fast = sma(20)
    slow = sma(50)
    strat = (
        nt.Strategy("sma_crossover_momentum")
        .long(enter=fast.crosses_above(slow), exit=fast.crosses_below(slow))
        .size(pct_equity=0.25)
        .stop_loss(pct=0.03)
        .take_profit(pct=0.08)
    )

    res = nt.run(
        strat,
        data=bars,
        timeframe="1h",
        capital=100_000.0,
        venue="BINANCE_PERP",
        fees=nt.Fees(maker=nt.bps(2), taker=nt.bps(4)),
    )
    diag = res.diagnose()
    assert diag["strategy_name"] == "sma_crossover_momentum"
    assert diag["trade_count"] >= 2
    assert math.isfinite(float(diag["sharpe"]))
    assert float(diag["final_equity"]) > 0.0
    assert "sma_crossover_momentum" in res.summary()
    assert res.trades().height == diag["trade_count"]
    assert res.equity_curve().height == 220


@nt.strategy
def _showcase_momentum_pullback(
    fast_n: Annotated[int, nt.Range(10, 20, 10)] = 10,
    slow_n: Annotated[int, nt.Range(20, 40, 20)] = 20,
) -> nt.Strategy:
    fast, slow = sma(fast_n), sma(slow_n)
    trend_4h = (close > ema(15)).tf("4h")
    return (
        nt.Strategy("momentum_pullback")
        .long(
            enter=nt.all_of(trend_4h, fast > slow, rsi(14) < 75),
            exit=fast.crosses_below(slow),
            order=nt.Order.limit(at=close - 0.3 * atr(14), post_only=True, expire="3b"),
            reenter="on_reset",
            on_opposite="ignore",
        )
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(offset=atr(14) * 2.0, sl_anchor="fill_price")
        .take_profit(offset=atr(14) * 5.0)
        .max_hold("48b")
        .watch(fast=fast, slow=slow)
    )


def test_e2e_mode_a_momentum_pullback_watch_sweep_and_live_compile() -> None:
    bars = _make_wave_ohlcv(260, base_price=150.0, trend_per_bar=0.20, amp=10.0, period=36.0)

    single = nt.run(
        _showcase_momentum_pullback(10, 20),
        data=bars,
        timeframe="1h",
        missing_bar="ffill",
        capital=100_000.0,
        venue="BINANCE_PERP",
    )
    diag = single.diagnose()
    assert diag["trade_count"] >= 1
    watched = single.watched()
    assert watched.height == 260
    assert {"ts_event", "symbol", "fast", "slow"}.issubset(set(watched.columns))

    # Parallel / parent-filtered parameter sweep (`fast_n < slow_n`: (10,20), (10,40), (20,40) = 3)
    grid = nt.sweep(
        _showcase_momentum_pullback,
        data=bars,
        timeframe="1h",
        capital=100_000.0,
        where=lambda p: p.fast_n < p.slow_n,
        max_workers=2,
    )
    assert len(grid) == 3
    df_grid = grid.to_polars()
    assert df_grid.height == 3
    best = grid.best(metric="sharpe")
    assert best.params["fast_n"] < best.params["slow_n"]

    # Direct live TradingNode compilation check
    live_strat = _showcase_momentum_pullback.build(fast_n=10, slow_n=40).compile(
        instruments={"BTCUSDT": "BTCUSDT-PERP.BINANCE"},
        timeframe="1h",
        missing_bar="ffill",
        sync_grace_ms=250,
    )
    assert isinstance(live_strat, nt.NaughtyStrategy)


def test_e2e_mode_b_cross_sectional_universe_masked_reversion() -> None:
    data = {
        "BTCUSDT": _make_wave_ohlcv(180, base_price=100.0, amp=10.0, period=28.0, phase=0.0),
        "ETHUSDT": _make_wave_ohlcv(180, base_price=80.0, amp=9.0, period=28.0, phase=1.2),
        "SOLUSDT": _make_wave_ohlcv(180, base_price=60.0, amp=8.0, period=28.0, phase=2.4),
        "AVAXUSDT": _make_wave_ohlcv(180, base_price=50.0, amp=7.0, period=28.0, phase=3.6),
        # Illiquid symbol (`close * volume` ~ 20 << 10_000) excluded by `.universe(where=...)`
        "ILLIQUSDT": _make_wave_ohlcv(
            180,
            base_price=20.0,
            amp=5.0,
            period=28.0,
            vol_level=1.0,
            phase=4.8,
        ),
    }

    liquid = ((close * volume).sma(10) > 10_000.0).tf("4h")
    alpha = -(close.ret(5) / close.ret_vol(10))

    cs_rev = (
        nt.Strategy("cs_reversion")
        .universe(where=liquid)
        .weights(
            alpha.cs.winsorize(0.05).cs.zscore().cs.demean().cs.scale(gross=1.0, max_abs=0.40),
            every="4h",
            drift=0.02,
        )
        .stop_loss(pct=0.06, ref="rebalance_px", cooldown="next_rebalance")
    )

    res = nt.run(cs_rev, data=data, timeframe="1h", capital=100_000.0, venue="BINANCE_PERP")
    diag = res.diagnose()
    assert diag["rebalances"] >= 1
    assert diag["trade_count"] >= 2

    # Illiquid instrument must never receive non-zero target weight or open a position
    traded_ids = set(res.trades().get_column("instrument_id").to_list())
    assert "ILLIQUSDT-PERP.BINANCE" not in traded_ids


def test_e2e_mode_b_eth_btc_dynamic_beta_stat_arb() -> None:
    n_bars = 200
    start = datetime(2025, 1, 1, 1, 0, tzinfo=UTC)
    timestamps = [start + timedelta(hours=i) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)

    btc_close = 1000.0 * np.exp(0.0005 * idx + 0.02 * np.sin(2.0 * np.pi * idx / 30.0))
    # Mean-reverting log-spread oscillating +/- 4% around 0.65 * ln(BTC)
    spread_osc = 0.045 * np.sin(2.0 * np.pi * idx / 24.0)
    eth_close = np.exp(0.65 * np.log(btc_close) + spread_osc)

    def _to_df(c_arr: np.ndarray) -> pl.DataFrame:
        o_arr = np.concatenate(([c_arr[0]], c_arr[:-1]))
        h_arr = np.maximum(o_arr, c_arr) * 1.003
        l_arr = np.minimum(o_arr, c_arr) * 0.997
        v_arr = np.full(n_bars, 500.0, dtype=np.float64)
        return pl.DataFrame(
            {
                "timestamp": timestamps,
                "open": o_arr,
                "high": h_arr,
                "low": l_arr,
                "close": c_arr,
                "volume": v_arr,
            }
        )

    eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
    beta = eth_ret.rolling_beta(btc_ret, 30)
    z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(30)

    long_spread = nt.hold(enter=z < -1.5, exit=z > -0.2, on_conflict="exit")
    short_spread = nt.hold(enter=z > 1.5, exit=z < 0.2, on_conflict="exit")
    side = nt.when(long_spread, 1.0).when(short_spread, -1.0).otherwise(0.0)

    pair_arb = (
        nt.Strategy("eth_btc_statarb")
        .weights(
            {"ETHUSDT": 0.4 * side, "BTCUSDT": -0.4 * beta * side},
            drift=0.03,
            drift_mode="basket_max",
        )
        .watch(beta=beta, z=z, side=side)
    )

    res = nt.run(
        pair_arb,
        data={"ETHUSDT": _to_df(eth_close), "BTCUSDT": _to_df(btc_close)},
        timeframe="1h",
        capital=100_000.0,
        venue="BINANCE_PERP",
    )
    diag = res.diagnose()
    assert diag["rebalances"] >= 2
    assert diag["trade_count"] >= 2
    traded_ids = set(res.trades().get_column("instrument_id").to_list())
    assert traded_ids == {"ETHUSDT-PERP.BINANCE", "BTCUSDT-PERP.BINANCE"}
    assert res.watched().height > 0
