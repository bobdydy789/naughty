"""End-to-end integration tests exercising the full naughty DSL, adapters, compiler, and runner."""

from __future__ import annotations

import gc
import math
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated

if TYPE_CHECKING:
    from pathlib import Path

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.adapters import Hyperliquid, OxArchive, ParquetTradFi
from naughty.streams import oi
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
        fees=nt.Fees(maker=nt.bps(2), taker=nt.bps(4)),
    )
    diag = single.diagnose()
    assert diag["strategy_name"] == "momentum_pullback"
    assert diag["trade_count"] >= 1
    assert math.isfinite(float(diag["sharpe"]))
    assert float(diag["final_equity"]) > 0.0
    assert "momentum_pullback" in single.summary()
    assert single.trades().height == diag["trade_count"]
    assert single.equity_curve().height == 260
    watched = single.watched()
    assert watched.height == 260
    assert {"ts_event", "symbol", "fast", "slow"}.issubset(set(watched.columns))

    # Collect main-thread PyO3 objects before spawning sweep worker threads
    gc.collect()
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
    assert grid.to_polars().height == 3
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


def test_e2e_cross_venue_adapters_bar_vs_tick_sweep_and_tearsheet(tmp_path: Path) -> None:
    """Self-contained E2E across real OxArchive, ParquetTradFi, and Hyperliquid adapters."""
    bars_dir = tmp_path / "bars_1m"
    deriv_dir = tmp_path / "deriv"
    tradfi_dir = tmp_path / "tradfi"
    bars_dir.mkdir()
    deriv_dir.mkdir()
    tradfi_dir.mkdir()

    # 90 minutes (30 x 3m bars) on 2026-06-02 starting 00:00 UTC (after 2026-06-01 16:00 EDT close)
    n_min = 90
    t0 = datetime(2026, 6, 2, 0, 0, tzinfo=UTC)
    ts_ms = [int((t0 + timedelta(minutes=i + 1)).timestamp() * 1000) for i in range(n_min)]
    idx = np.arange(n_min, dtype=np.float64)
    closes = 20_000.0 + 40.0 * np.sin(2.0 * np.pi * idx / 30.0) + 0.5 * idx
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + 5.0
    lows = np.minimum(opens, closes) - 5.0

    pl.DataFrame(
        {
            "ts_close_ms": ts_ms,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n_min, 25.0),
            "spread": np.full(n_min, 1.0),
            "bid_sz": np.full(n_min, 10.0),
            "ask_sz": np.full(n_min, 10.0),
            "buy_vol": np.full(n_min, 15.0),
            "sell_vol": np.full(n_min, 10.0),
        }
    ).write_parquet(bars_dir / "XYZ100_20260602.parquet")

    pl.DataFrame(
        {
            "close_ms": ts_ms,
            "in_session": [True] * n_min,
            "oi": [5_000.0 + 2.0 * i for i in range(n_min)],
            "premium": [0.0005] * n_min,
        }
    ).write_parquet(deriv_dir / "deriv_20260602.parquet")

    # Daily ^VIX/^VXN: 2026-06-01 ratio = 0.75; 2026-06-02 close is 16:00 EDT (AFTER session)
    pl.DataFrame({"date": ["2026-06-01", "2026-06-02"], "close": [18.0, 30.0]}).write_parquet(
        tradfi_dir / "vix_1d.parquet"
    )
    pl.DataFrame({"date": ["2026-06-01", "2026-06-02"], "close": [24.0, 30.0]}).write_parquet(
        tradfi_dir / "vxn_1d.parquet"
    )

    adapters = (
        Hyperliquid(hip3=True, fee_preset="retail_tt"),
        OxArchive(bars_dir=bars_dir, deriv_dir=deriv_dir),
        ParquetTradFi(tradfi_dir),
    )

    @nt.strategy
    def cme_lead_hl(
        fast_n: Annotated[int, nt.Choice(3, 5)] = 3,
        vix_cap: Annotated[float, nt.Choice(0.70, 0.80)] = 0.80,
    ) -> nt.Strategy:
        ratio = close["^VIX"] / close["^VXN"]
        return (
            nt.Strategy("cme_lead_hl")
            .use(*adapters)
            .long(
                enter=nt.all_of(close > sma(fast_n), ratio <= vix_cap, oi > oi.lag(1)),
                exit=close < sma(fast_n),
            )
            .size(qty=2.0)
            .stop_loss(offset=80.0)
            .watch(vix_ratio=ratio)
        )

    bar_strat = cme_lead_hl()
    plan_bar = bar_strat.inspect(timeframe="3m")
    assert plan_bar.min_resolution == "bar"
    assert "xyz:XYZ100" not in plan_bar.reference_symbols
    assert set(plan_bar.reference_symbols) == {"^VIX", "^VXN"}

    res_bar = nt.run(
        bar_strat, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-02", end="2026-06-02"
    )
    watched = res_bar.watched()
    # Causal backward alignment sees 2026-06-01 close (0.75), NEVER 2026-06-02 close (1.0)!
    assert float(watched["vix_ratio"][0]) == pytest.approx(0.75)
    assert float(watched["vix_ratio"][-1]) == pytest.approx(0.75)

    trades_df = res_bar.trades()
    assert trades_df.height >= 1
    assert set(trades_df["instrument_id"].to_list()) == {"xyz:XYZ100-USD-PERP.HYPERLIQUID"}
    assert {"metrics", "pnls", "returns", "general"} <= set(res_bar.stats())
    diag_bar = res_bar.diagnose()
    assert "expectancy" in diag_bar and "t_stat" in diag_bar
    assert diag_bar["net_pnl"] == pytest.approx(res_bar.final_equity - res_bar.initial_capital)
    monthly_df = res_bar.monthly()
    assert monthly_df.columns == ["month", "return_pct", "net_pnl", "trade_count", "win_rate"]
    assert monthly_df.height >= 1
    ts_path = res_bar.tearsheet(tmp_path / "adapter_e2e_tearsheet.html", theme="nautilus_dark")
    html_text = ts_path.read_text(encoding="utf-8")
    assert len(html_text) > 1_000 and "plotly" in html_text.lower()
    assert len(repr(res_bar)) < 1_500

    # Tick-resolution switching via post_only limit order synthesizes causal ticks via OxArchive
    tick_strat = (
        nt.Strategy("cme_lead_hl_tick")
        .use(*adapters)
        .long(
            enter=close > sma(3),
            exit=close < sma(3),
            order=nt.Order.limit(
                at=close - 0.1 * atr(5, method="sma"), post_only=True, expire="3b"
            ),
        )
        .size(qty=2.0)
        .stop_loss(offset=80.0)
    )
    assert tick_strat.inspect(timeframe="3m").min_resolution == "tick"
    res_tick = nt.run(
        tick_strat, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-02", end="2026-06-02"
    )
    assert res_tick.diagnose()["strategy_name"] == "cme_lead_hl_tick"

    # Parameter sweep auto-loads via real adapters: vix_cap=0.70 blocks trades, 0.80 trades
    grid = nt.sweep(
        cme_lead_hl,
        timeframe="3m",
        symbol="xyz:XYZ100",
        start="2026-06-02",
        end="2026-06-02",
        max_workers=1,
    )
    df_grid = grid.to_polars()
    assert len(df_grid) == 4
    by_cap = {float(r["vix_cap"]): int(r["trade_count"]) for r in df_grid.iter_rows(named=True)}
    assert by_cap[0.70] == 0
    assert by_cap[0.80] >= 1
