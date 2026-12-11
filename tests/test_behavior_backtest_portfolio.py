"""Black-box public API behavioral tests for backtests, windows, sweeps, and portfolios."""

from __future__ import annotations

import gc
import json
import math
import pickle
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest
from nautilus_trader.execution import DefaultFillModel, FeeModel, MakerTakerFeeModel
from nautilus_trader.model import CryptoPerpetual, CurrencyPair, Equity, InstrumentId
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from conftest import DAY_NS, HOUR_NS, MIN_NS, make_hl_instrument, make_ohlcv_df
from naughty.adapters import Hyperliquid, OxArchive, ParquetTradFi
from naughty.adapters.base import AdapterCapabilities, BaseAdapter, synthesize_ticks_from_bars
from naughty.expr import (
    CompilationError,
    InvalidExprError,
    parse_wall_duration_ns,
    resolve_ffill_limit,
)
from naughty.portfolio import (
    BarSnapshot,
    CausalBarRollup,
    CompositePortfolioModel,
    EwmaVolTargetAllocator,
    EwmaVolTargetConfig,
    PortfolioContext,
    PortfolioModel,
    SleeveAllocator,
    SleeveSpec,
)
from naughty.runner import (
    PRESET_VENUES,
    AssetClass,
    Fees,
    FeeTierMode,
    SweepResult,
    TieredFeeConfig,
    TieredFeeModel,
    VenueSpec,
    build_synthetic_instrument,
    infer_price_precision,
    normalize_ohlcv_frame,
    resample_closed_bars,
    resolve_venue_spec,
    series_to_nautilus_bars,
)
from naughty.streams import AdapterDataBundle, oi
from naughty.ta import atr, close, ema, rsi, sma, volume

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

_T0_DT = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
_T0_NS = int(_T0_DT.timestamp() * 1_000_000_000)
_START_3D = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
_DAY5_START = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
_DAY5_END = datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC)
_EDT = timezone(timedelta(hours=-4))


def _aux_cols(n_bars: int) -> dict[str, Any]:
    idx = np.arange(n_bars, dtype=np.float64)
    return {
        "oi": 1_000.0 + 10.0 * idx,
        "funding": 0.0001 * ((idx % 12) - 5.0),
        "liq_buy_usd": 500.0 + 5.0 * idx,
    }


def _make_wave_df(
    n_bars: int,
    *,
    start_dt: datetime = datetime(2025, 1, 1, 1, 0, tzinfo=UTC),
    step: timedelta = timedelta(hours=1),
    base_price: float = 100.0,
    trend: float = 0.08,
    amp: float = 12.0,
    period: float = 40.0,
    vol_level: float = 2_000.0,
    phase: float = 0.0,
    with_aux: bool = False,
) -> pl.DataFrame:
    idx = np.arange(n_bars, dtype=np.float64)
    closes = base_price + trend * idx + amp * np.sin(2.0 * np.pi * idx / period + phase)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    pad = np.maximum(np.abs(closes - opens) + 1.2, 1.5)
    cols: dict[str, Any] = {
        "timestamp": [start_dt + i * step for i in range(n_bars)],
        "open": opens,
        "high": np.maximum(opens, closes) + pad,
        "low": np.maximum(0.01, np.minimum(opens, closes) - pad),
        "close": closes,
        "volume": np.full(n_bars, vol_level, dtype=np.float64),
    }
    if with_aux:
        cols.update(_aux_cols(n_bars))
    return pl.DataFrame(cols)


def _make_5m_window_df(
    start_dt: datetime = _START_3D,
    n_bars: int = 3 * 288,
    *,
    base_price: float = 100.0,
    slope: float = 0.25,
    with_aux: bool = False,
    day_offsets: Mapping[date, float] | None = None,
) -> pl.DataFrame:
    timestamps = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]
    closes = [
        round(
            base_price
            + (day_offsets.get(ts.date(), 0.0) if day_offsets else 0.0)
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
    if with_aux:
        cols.update(_aux_cols(n_bars))
    return pl.DataFrame(cols)


def _filter_df_window(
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


class _StatefulTestSleeve:
    """Strictly-causal PortfolioModel recording bar/rebalance inputs for behavioral checks."""

    def __init__(
        self,
        weight_schedule: Sequence[Mapping[str, float]] = (),
        *,
        required_streams: frozenset[str] = frozenset(),
        exclude_symbols: frozenset[str] = frozenset(),
        warmup_bars: int = 0,
        history_window: int = 0,
    ) -> None:
        self.required_streams = required_streams
        self.exclude_symbols = exclude_symbols
        self.warmup_bars = warmup_bars
        self.history_window = history_window
        self._schedule = [dict(w) for w in weight_schedule]
        self.bar_events: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []
        self.contexts: list[PortfolioContext] = []
        self.bar_count = 0
        self.rebalance_count = 0

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        self.bar_count += 1
        self.bar_events.append((ts_event, dict(bars), {s: dict(v) for s, v in aux.items()}))

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        self.contexts.append(ctx)
        idx = self.rebalance_count
        self.rebalance_count += 1
        if idx < len(self._schedule):
            return dict(self._schedule[idx])
        return dict(self._schedule[-1]) if self._schedule else {}

    def save_state(self) -> dict[str, Any]:
        return {"bar_count": self.bar_count, "rebalance_count": self.rebalance_count}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.reset()
        self.bar_count = int(state.get("bar_count", 0))
        self.rebalance_count = int(state.get("rebalance_count", 0))

    def reset(self) -> None:
        self.bar_events.clear()
        self.contexts.clear()
        self.bar_count = 0
        self.rebalance_count = 0


class _RecordingAdapter(BaseAdapter):
    """Test adapter recording requested window bounds and returning a configured bundle."""

    _name = "recording_behavior_adapter"

    def __init__(
        self,
        bars: Mapping[str, Mapping[str, pl.DataFrame]],
        *,
        tradeable: bool = True,
        reference_symbols: frozenset[str] = frozenset(),
        provides_streams: frozenset[str] = frozenset(),
        label: str = "recording_behavior_adapter",
        seen_bounds: list[tuple[str | None, str | None]] | None = None,
    ) -> None:
        self._label = label
        self._bars = {sym: dict(tfs) for sym, tfs in bars.items()}
        self._tradeable = tradeable
        self._reference_symbols = reference_symbols
        self._provides_streams = provides_streams
        self.seen_bounds = seen_bounds if seen_bounds is not None else []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._label,
            tradeable=self._tradeable,
            symbols=frozenset(self._bars),
            provides_streams=self._provides_streams,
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
        tradeable_syms = (
            frozenset(self._bars) - self._reference_symbols if self._tradeable else frozenset()
        )
        return AdapterDataBundle(
            bars=self._bars,
            tradeable_symbols=tradeable_syms or None,
            reference_symbols=self._reference_symbols,
        )


@nt.strategy
def _sweep_momentum_template(
    fast_n: Annotated[int, nt.Range(5, 10, 5)] = 5,
    slow_n: Annotated[int, nt.Range(10, 20, 10)] = 10,
) -> nt.Strategy:
    fast, slow = sma(fast_n), sma(slow_n)
    return (
        nt.Strategy(f"mom_{fast_n}_{slow_n}")
        .long(enter=fast > slow, exit=fast < slow)
        .size(pct_equity=0.5)
        .watch(fast=fast, slow=slow)
    )


def test_single_asset_mode_a_backtest_outcomes_and_reports(tmp_path: Path) -> None:
    """Mode A MTF strategy with limit order, SL/TP, max_hold, watch, and tearsheet output."""
    bars = _make_wave_df(240, base_price=150.0, trend=0.20, amp=10.0, period=36.0)
    fast, slow = sma(10), sma(20)
    strat = (
        nt.Strategy("momentum_pullback")
        .long(
            enter=nt.all_of((close > ema(15)).tf("4h"), fast > slow, rsi(14) < 75),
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

    res = nt.run(
        strat,
        data=bars,
        timeframe="1h",
        missing_bar="ffill",
        capital=100_000.0,
        venue="BINANCE_PERP",
        fees=Fees(maker=nt.bps(2), taker=nt.bps(4)),
    )

    diag = res.diagnose()
    assert diag["strategy_name"] == "momentum_pullback"
    assert diag["trade_count"] >= 1
    assert diag["net_pnl"] == pytest.approx(res.final_equity - res.initial_capital)
    assert math.isfinite(float(diag["sharpe"]))
    assert float(diag["final_equity"]) > 0.0
    assert res.trades().height == diag["trade_count"]
    assert res.equity_curve().height == 240
    assert res.watched().height == 240
    assert {"ts_event", "symbol", "fast", "slow"} <= set(res.watched().columns)
    assert {"metrics", "pnls", "returns", "general"} <= set(res.stats())
    assert "Max Drawdown" in res.stats()["returns"]
    assert "momentum_pullback" in res.summary()
    assert len(repr(res)) < 1_500

    monthly = res.monthly()
    assert monthly.columns == ["month", "return_pct", "net_pnl", "trade_count", "win_rate"]
    assert monthly.height >= 1

    ts_path = res.tearsheet(tmp_path / "mode_a_tearsheet.html", theme="nautilus_dark")
    html_text = ts_path.read_text(encoding="utf-8")
    assert len(html_text) > 1_000
    assert "uplot" in html_text.lower()
    assert "IBM Plex Mono" in html_text
    assert 'data-theme="dark"' in html_text


@pytest.mark.parametrize(
    ("is_long", "ohlc", "exit_px", "exit_bar"),
    [
        # Armed at bar 2 (stop 103); bar 3 dips through it then rebounds -> fills at 103.
        (
            True,
            [
                (100, 100.5, 99.5, 100),
                (100, 101.5, 99.8, 101),
                (101, 105.5, 100.8, 105),
                (104.5, 106, 102, 108),
                (108, 109, 107, 108.5),
            ],
            103.0,
            3,
        ),
        # Bar 3 gaps below the resting stop -> fills at the 102.5 open.
        (
            True,
            [
                (100, 100.5, 99.5, 100),
                (100, 101.5, 99.8, 101),
                (101, 105.5, 100.8, 105),
                (102.5, 106, 102, 108),
                (108, 109, 107, 108.5),
            ],
            102.5,
            3,
        ),
        # Stop re-rests at close - 2 each armed bar: 103 -> 106, filled on bar 4.
        (
            True,
            [
                (100, 100.5, 99.5, 100),
                (100, 101.5, 99.8, 101),
                (101, 105.5, 100.8, 105),
                (105, 109, 104, 108),
                (108, 108.5, 105, 107),
            ],
            106.0,
            4,
        ),
        # Short mirror: armed at bar 2 (stop 97); bar 3 spikes through it -> fills at 97.
        (
            False,
            [
                (100, 100.5, 99.5, 100),
                (100, 100.2, 98.5, 99),
                (99, 99.2, 94.5, 95),
                (95.5, 98, 94, 92),
                (92, 93, 91, 91.5),
            ],
            97.0,
            3,
        ),
    ],
)
def test_mode_a_dynamic_stop_loss_rests_and_fills_intrabar(
    is_long: bool, ohlc: list[tuple[float, float, float, float]], exit_px: float, exit_bar: int
) -> None:
    """stop_loss(dynamic=True) rests a stop order that fills at its level (or a gap open)."""
    opens, highs, lows, closes = (list(col) for col in zip(*ohlc, strict=True))
    df = make_ohlcv_df(closes, opens=opens, highs=highs, lows=lows, start_dt=_T0_DT)
    move = close - 2.0 if exit_bar == 4 else 103.0
    if is_long:
        strat = (
            nt.Strategy("dyn_sl_long")
            .long(enter=close.crosses_above(100.5))
            .stop_loss(at=nt.when(close >= 104.0, move).otherwise(math.nan), dynamic=True)
        )
    else:
        strat = (
            nt.Strategy("dyn_sl_short")
            .short(enter=close.crosses_below(99.5))
            .stop_loss(at=nt.when(close <= 96.0, 97.0).otherwise(math.nan), dynamic=True)
        )
    res = nt.run(
        strat.size(pct_equity=0.5),
        data=df,
        timeframe="1h",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )

    trades = res.trades()
    assert trades.height == 1
    trade = trades.row(0, named=True)
    assert trade["is_closed"]
    assert trade["avg_px_close"] == pytest.approx(exit_px, abs=0.01)
    assert trade["ts_closed"] == _T0_NS + (exit_bar + 1) * HOUR_NS
    assert res.diagnose()["stop_hits"] == 1


def test_mode_a_dynamic_stop_loss_unset_level_enters_unprotected() -> None:
    """Dynamic SL: NaN enters unprotected; wrong-side skips; close-breach and offset= work."""
    df = make_ohlcv_df([100.0, 101.0, 99.0, 97.0, 98.0], start_dt=_T0_DT)
    # 1. Non-finite at entry enters without a stop
    res = nt.run(
        nt.Strategy("dyn_sl_unset")
        .long(enter=close.crosses_above(100.5))
        .size(pct_equity=0.5)
        .stop_loss(at=nt.when(close >= 104.0, 103.0).otherwise(math.nan), dynamic=True),
        data=df,
        timeframe="1h",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )
    trades = res.trades()
    assert trades.height == 1
    assert not trades.row(0, named=True)["is_closed"]
    assert res.diagnose()["stop_hits"] == 0

    # 2. Finite wrong-side level at entry skips the trade
    res_skip = nt.run(
        nt.Strategy("dyn_sl_wrong_side")
        .long(enter=close.crosses_above(100.5))
        .size(pct_equity=0.5)
        .stop_loss(at=105.0, dynamic=True),
        data=df,
        timeframe="1h",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )
    assert res_skip.trades().height == 0

    # 3. Close already through the dynamic stop -> immediate market close (stop_hits == 1)
    ohlc_breach = [
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 101.5, 99.8, 101.0),
        (101.0, 105.0, 100.8, 104.0),  # close=104 <= stop=105 -> market close on bar 2
        (104.0, 104.5, 103.5, 104.2),
    ]
    o_b, h_b, l_b, c_b = (list(col) for col in zip(*ohlc_breach, strict=True))
    res_breach = nt.run(
        nt.Strategy("dyn_sl_breach")
        .long(enter=close.crosses_above(100.5))
        .size(pct_equity=0.5)
        .stop_loss(at=nt.when(close >= 103.0, 105.0).otherwise(math.nan), dynamic=True),
        data=make_ohlcv_df(c_b, opens=o_b, highs=h_b, lows=l_b, start_dt=_T0_DT),
        timeframe="1h",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )
    trades_b = res_breach.trades()
    assert trades_b.height == 1
    assert trades_b.row(0, named=True)["is_closed"]
    assert trades_b.row(0, named=True)["avg_px_close"] == pytest.approx(104.0, abs=0.01)
    assert res_breach.diagnose()["stop_hits"] == 1

    # 4. Dynamic offset= tightens on adverse side of entry (101 - 5 = 96 -> 101 - 2 = 99)
    ohlc_off = [
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 101.5, 99.8, 101.0),  # enter @ 101, initial stop = 96
        (101.0, 104.5, 100.5, 104.0),  # tighten offset to 2 -> stop = 99
        (103.0, 103.5, 98.5, 102.0),  # dips through 99 & rebounds -> fills at 99
    ]
    o_o, h_o, l_o, c_o = (list(col) for col in zip(*ohlc_off, strict=True))
    res_off = nt.run(
        nt.Strategy("dyn_sl_offset")
        .long(enter=close.crosses_above(100.5))
        .size(pct_equity=0.5)
        .stop_loss(offset=nt.when(close >= 103.0, 2.0).otherwise(5.0), dynamic=True),
        data=make_ohlcv_df(c_o, opens=o_o, highs=h_o, lows=l_o, start_dt=_T0_DT),
        timeframe="1h",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )
    trades_o = res_off.trades()
    assert trades_o.height == 1
    assert trades_o.row(0, named=True)["is_closed"]
    assert trades_o.row(0, named=True)["avg_px_close"] == pytest.approx(99.0, abs=0.01)
    assert res_off.diagnose()["stop_hits"] == 1


def test_venues_cash_mtm_rth_annualization_and_presets(tmp_path: Path) -> None:
    """Verify CASH vs MARGIN venues, RTH equity annualization, presets, and instrument builders."""
    # 1. BINANCE_SPOT (CASH): buy 1 BTC @ 50_000 (0.1% fee = 50), mark @ 52_000 -> 101_950
    spot_df = make_ohlcv_df(
        [50_000.0, 52_000.0],
        opens=[50_000.0, 51_000.0],
        highs=[50_100.0, 52_100.0],
        lows=[49_900.0, 50_900.0],
        volume=10.0,
    )
    hold_strat = nt.Strategy("cash_hold").long(enter=close > 0.0, exit=False).size(qty=1.0)
    spot_res = nt.run(
        hold_strat,
        data=spot_df,
        timeframe="1h",
        symbol="BTCUSDT",
        venue="BINANCE_SPOT",
        capital=100_000.0,
    )
    assert spot_res.final_equity == pytest.approx(101_950.0, abs=1e-4)
    spot_html = spot_res.tearsheet(tmp_path / "spot_tearsheet.html")
    assert spot_html.is_file()
    assert spot_html.stat().st_size > 1_000

    # 2. EQUITY RTH annualization vs CRYPTO 24/7 annualization on identical 1m returns
    min_prices = [100.0 + float((i % 7) - 3) + 0.25 * float(i) for i in range(40)]
    min_df = make_ohlcv_df(
        min_prices,
        start_dt=datetime(2025, 1, 2, 14, 30, tzinfo=UTC),
        step=timedelta(minutes=1),
        include_start=True,
        open_offset=0.0,
        volume=500.0,
    )
    zero_fees = Fees(0.0, 0.0)
    eq_strat = nt.Strategy("rth_check").long(enter=close > 0.0, exit=False).size(qty=10.0)
    res_eq = nt.run(
        eq_strat, data=min_df, timeframe="1m", symbol="SPY", venue="NASDAQ", fees=zero_fees
    )
    res_cr = nt.run(
        eq_strat, data=min_df, timeframe="1m", symbol="BTC", venue="BINANCE_PERP", fees=zero_fees
    )
    expected_ratio = math.sqrt((252.0 * 390.0) / (365.25 * 1_440.0))
    assert float(res_eq.metrics["sharpe"]) / float(res_cr.metrics["sharpe"]) == pytest.approx(
        expected_ratio, rel=1e-11
    )

    # 3. Venue presets, synthetic instruments, precision inference, pickle & validation errors
    perp = resolve_venue_spec("binance_perp")
    assert pickle.loads(pickle.dumps(perp)) == perp
    assert resolve_venue_spec("HYPERLIQUID_HIP3").fees.maker < 0.0
    assert infer_price_precision(np.array([50_000.0, 50_100.25])) == 2
    assert infer_price_precision(np.array([0.00001234])) == 8
    for alias, iid_str, preset_key, expected_cls in (
        ("BTCUSDT", "BTCUSDT-PERP.BINANCE", "BINANCE_PERP", CryptoPerpetual),
        ("ETHUSDT", "ETHUSDT.BINANCE", "BINANCE_SPOT", CurrencyPair),
        ("AAPL", "AAPL.NASDAQ", "NASDAQ", Equity),
    ):
        inst = build_synthetic_instrument(
            alias=alias,
            instrument_id=InstrumentId.from_str(iid_str),
            venue_spec=PRESET_VENUES[preset_key],
            price_precision=2,
        )
        assert isinstance(inst, expected_cls)
    with pytest.raises(CompilationError, match="Unknown venue preset"):
        resolve_venue_spec("NO_SUCH_VENUE")
    with pytest.raises(InvalidExprError, match="maker"):
        Fees(maker=-0.001)
    with pytest.raises(InvalidExprError, match="margin"):
        VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, margin_init=0.0)


def test_tiered_fee_config_regimes_empirical_spread_and_slippage() -> None:
    """Verify TieredFeeConfig, flat/tiered/empirical_spread regimes, and Fees spread/slippage."""
    cfg = TieredFeeConfig()
    assert cfg.mode is FeeTierMode.TIERED
    assert cfg.majors == frozenset({"BTC", "ETH"})
    with pytest.raises(AttributeError):
        cast("Any", cfg).top_n = 10
    coerced = TieredFeeConfig(
        mode=cast("Any", "empirical_spread"),
        majors=cast("Any", [" BTC ", "ETH"]),
        major_rate=-0.0,
        max_spread_bps=-0.0,
    )
    assert coerced.mode is FeeTierMode.EMPIRICAL_SPREAD
    assert coerced.major_rate == 0.0
    assert pickle.loads(pickle.dumps(coerced)) == coerced
    for bad_kw in (
        {"mode": "unknown"},
        {"majors": "BTC"},
        {"top_n": -1},
        {"major_rate": 1.0},
        {"max_spread_bps": float("nan")},
    ):
        with pytest.raises(InvalidExprError):
            TieredFeeConfig(**cast("Any", bad_kw))

    # Flat + causal tiered mode (duplicate ts last-write, case-preserving provider)
    flat = TieredFeeModel.flat(0.0006)
    assert isinstance(flat, FeeModel)
    sol_inst = make_hl_instrument("SOL")
    comm = flat.get_commission(SimpleNamespace(ts_last=10), 5.0, 200.0, sol_inst)
    assert float(comm.as_double()) == pytest.approx(0.6)

    seen_provider: list[tuple[str, int]] = []

    def _rate_provider(coin: str, ts_ns: int) -> float | None:
        seen_provider.append((coin, ts_ns))
        return 0.00065 if coin == "kPEPE" and ts_ns >= 1_500 else None

    causal_tiered = TieredFeeModel.tiered(
        majors=frozenset({"BTC", "ETH"}),
        major_rate=0.0004,
        top_n_rate=0.0007,
        other_rate=0.0012,
        rate_provider=_rate_provider,
        schedule_by_sym={
            "SOL": (
                np.array([3_000, 1_000, 2_000, 2_000], dtype=np.int64),
                np.array([False, True, True, False], dtype=np.bool_),
            )
        },
    )
    for sym, ts_ns, expected_rate in (
        ("BTC-USD-PERP.HYPERLIQUID", 0, 0.0004),
        ("SOL", 999, 0.0012),
        ("SOL", 1_500, 0.0007),
        ("SOL", 2_000, 0.0012),
        ("kPEPE-USD-PERP.HYPERLIQUID", 1_500, 0.00065),
    ):
        assert causal_tiered.rate_for(sym, ts_ns=ts_ns) == pytest.approx(expected_rate)
    assert ("kPEPE", 1_500) in seen_provider

    # Backtest distinguishes major < top_n < other cost tiers (10 units @ 100 = 1000 notional)
    flat_prices = make_ohlcv_df([100.0] * 6, start_dt=_T0_DT, open_offset=0.0)
    t0_ns = int(flat_prices.get_column("timestamp").dt.epoch("ns")[0])
    buy_strat = nt.Strategy("fee_check").long(enter=close > 0.0, exit=False).size(qty=10.0)
    tiered = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}),
        major_rate=0.0005,
        top_n_rate=0.0010,
        other_rate=0.0020,
        schedule_by_sym={
            "SOL": (np.array([t0_ns], dtype=np.int64), np.array([True], dtype=np.bool_))
        },
    )
    for sym, expected_fee in (("BTC", 0.50), ("SOL", 1.00), ("ALT", 2.00)):
        eq = nt.run(
            buy_strat,
            data=flat_prices,
            timeframe="1h",
            symbol=sym,
            venue="HYPERLIQUID_PERP",
            capital=10_000.0,
            fee_model=tiered,
        ).final_equity
        assert 10_000.0 - eq == pytest.approx(expected_fee, abs=1e-4)

    # Empirical spread clipping + causal fallback to tier schedule + pickle round-trip
    emp_model = TieredFeeModel.empirical_spread(
        taker_rate=0.00045,
        max_spread_bps=100.0,
        majors=frozenset({"BTC", "ETH"}),
        major_rate=0.0005,
        top_n_rate=0.0007,
        other_rate=0.0010,
        schedule_by_sym={
            "BTC": (np.array([1_000, 2_000, 3_000], dtype=np.int64), np.array([4.0, -3.0, 500.0])),
            "SOL": (np.array([1_000, 2_000], dtype=np.int64), np.array([20.0, math.nan])),
        },
        tier_schedule_by_sym={
            "SOL": (np.array([1_500], dtype=np.int64), np.array([True], dtype=np.bool_)),
        },
    )
    emp_restored = pickle.loads(pickle.dumps(emp_model))
    for sym, ts_ns, expected_rate in (
        ("BTC", 999, 0.0005),
        ("BTC-USD-PERP.HYPERLIQUID", 1_500, 0.00045 + 0.5 * 4.0 * 1e-4),
        ("BTC", 2_500, 0.00045),
        ("BTC", 3_000, 0.00045 + 0.5 * 100.0 * 1e-4),
        ("SOL", 1_000, 0.00045 + 0.5 * 20.0 * 1e-4),
        ("SOL", 2_000, 0.0007),
        ("DOGE", 2_000, 0.0010),
    ):
        assert emp_restored.rate_for(sym, ts_ns=ts_ns) == pytest.approx(expected_rate)

    # Fees(include_spread=True, stop_slip_offset=..., max_spread_bps=...) end-to-end costs
    sl_prices = [100.0, 100.0, 100.0, 100.0, 99.0, 85.0, 85.0]
    sl_df = make_ohlcv_df(
        sl_prices,
        start_dt=_T0_DT,
        step=timedelta(minutes=3),
        open_offset=0.0,
        high_offset=0.5,
        low_offset=-0.5,
        spread=[2.0] * len(sl_prices),
    )
    sl_strat = (
        nt.Strategy("spread_slip").long(enter=close == 100.0).size(qty=10.0).stop_loss(offset=5.0)
    )
    eq_base, eq_sp, eq_sl, eq_cap = [
        nt.run(
            sl_strat,
            data=sl_df,
            timeframe="3m",
            symbol="XYZ100",
            venue="HYPERLIQUID_HIP3",
            fees=Fees(
                maker=0.0,
                taker=0.0,
                include_spread=inc_s,
                stop_slip_offset=slip,
                max_spread_bps=cap_bps,
            ),
        ).final_equity
        for inc_s, slip, cap_bps in (
            (False, 0.0, None),
            (True, 0.0, None),
            (True, 1.5, None),
            (True, 0.0, 20.0),
        )
    ]
    assert (eq_base - eq_sp) == pytest.approx(20.0, abs=1e-4)
    assert (eq_sp - eq_sl) == pytest.approx(15.0, abs=1e-4)
    assert eq_cap > eq_sp + 15.0


def test_data_containers_resampling_and_validation_errors(tmp_path: Path) -> None:
    """All public DataInput shapes yield identical backtest equity; resampling is zero-lookahead."""
    df_ohlcv = _make_wave_df(32, base_price=120.0, trend=0.3, amp=6.0, period=12.0).select(
        "timestamp",
        pl.col("open").round(4),
        pl.col("high").round(4),
        pl.col("low").round(4),
        pl.col("close").round(4),
        "volume",
    )
    strat = (
        nt.Strategy("container_parity")
        .long(enter=close > sma(4), exit=close < sma(4))
        .size(pct_equity=0.5)
    )
    ref = nt.run(strat, data=df_ohlcv, timeframe="1h", symbol="BTC", settle_funding=False)

    pd_df = pd.DataFrame(
        {c: df_ohlcv[c].to_list() for c in ("open", "high", "low", "close", "volume")},
        index=pd.DatetimeIndex(df_ohlcv["timestamp"].to_list()),
    )
    pq_dir, csv_dir, cat_dir, open_cat_dir = (
        tmp_path / name for name in ("pq_dir", "csv_dir", "catalog", "open_catalog")
    )
    for d in (pq_dir, csv_dir, cat_dir, open_cat_dir):
        d.mkdir()
    pq_file = pq_dir / "BTC.parquet"
    df_ohlcv.write_parquet(pq_file)
    df_ohlcv.write_csv(csv_dir / "BTC.csv")

    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    series = normalize_ohlcv_frame(df_ohlcv, timeframe="1h")
    naut_bars = series_to_nautilus_bars(series, instrument=inst, timeframe="1h")

    def _write_catalog(cat_path: Path, cat_bars: Sequence[Any]) -> ParquetDataCatalog:
        cat = ParquetDataCatalog(str(cat_path))
        cat.write_instruments([inst])
        cat.write_bars(list(cat_bars))
        return cat

    def _run_1h(data_src: Any, **extra: Any) -> Any:
        return nt.run(strat, data=data_src, timeframe="1h", settle_funding=False, **extra)

    catalog = _write_catalog(cat_dir, naut_bars)
    bundle = AdapterDataBundle(
        bars={"BTC": {"1h": df_ohlcv}}, venue_spec=PRESET_VENUES["BINANCE_PERP"]
    )
    open_df = df_ohlcv.with_columns((pl.col("timestamp") - pl.duration(hours=1)).alias("timestamp"))

    for data_src, sym_arg, bt_align in (
        (df_ohlcv.lazy(), "BTC", "close"),
        (pd_df, "BTC", "close"),
        (pq_file, None, "close"),
        (pq_dir, None, "close"),
        (csv_dir, None, "close"),
        (series, "BTC", "close"),
        (naut_bars, "BTC", "close"),
        (catalog, None, "close"),
        (bundle, None, "close"),
        (open_df, "BTC", "open"),
    ):
        assert (
            _run_1h(data_src, symbol=sym_arg, bar_timestamps=bt_align)
            .equity_curve()
            .equals(ref.equity_curve())
        )

    # ParquetDataCatalog window pushdown with bar_timestamps="open" and empty-window error
    open_cat = _write_catalog(
        open_cat_dir,
        series_to_nautilus_bars(
            normalize_ohlcv_frame(open_df, timeframe="1h", bar_timestamps="close"),
            instrument=inst,
            timeframe="1h",
        ),
    )
    res_open_cat = _run_1h(
        open_cat,
        symbol="BTC",
        bar_timestamps="open",
        start="2025-01-01T01:00:00Z",
        end="2025-01-02T08:00:00Z",
    )
    assert res_open_cat.equity_curve().equals(ref.equity_curve())
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        _run_1h(catalog, symbol="BTC", start="2026-09-01", end="2026-09-02")

    # ts_init causality: bar with ts_init > ts_event aligns to max(ts_event, ts_init)
    t_init_0 = int(_DAY5_START.timestamp() * 1e9)
    df_init = pl.DataFrame(
        {
            "ts_event": [t_init_0, t_init_0 + 5 * MIN_NS],
            "ts_init": [t_init_0 + 5 * MIN_NS, t_init_0 + 10 * MIN_NS],
            "open": [100.0, 200.0],
            "high": [101.0, 201.0],
            "low": [99.0, 199.0],
            "close": [100.5, 200.5],
            "volume": [10.0, 10.0],
        }
    )
    res_init = nt.run(
        nt.Strategy("ts_init_check").long(enter=close > 0.0, exit=False).size(qty=1.0),
        data=df_init,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05T00:00:00Z",
        end="2026-08-05T00:05:00Z",
    )
    assert res_init.equity_curve()["ts_event"].to_list() == [t_init_0 + 5 * MIN_NS]

    # Closed-bar zero-lookahead HTF resampling drops incomplete leading & trailing buckets
    base_1h = normalize_ohlcv_frame(
        _make_wave_df(10, start_dt=datetime(2025, 1, 1, 1, 0, tzinfo=UTC)).with_columns(
            pl.Series("buy_vol", [float(i + 1) for i in range(10)]),
            pl.Series(
                "oi", [10.0, 20.0, 30.0, 40.0, math.nan, math.nan, math.nan, math.nan, 90.0, 100.0]
            ),
        ),
        timeframe="1h",
    )
    htf_4h = resample_closed_bars(base_1h, base_timeframe="1h", target_timeframe="4h")
    assert len(htf_4h) == 2
    assert htf_4h.ts_event.tolist() == [int(base_1h.ts_event[3]), int(base_1h.ts_event[7])]
    assert htf_4h.aux["buy_vol"][0] == pytest.approx(10.0)
    assert htf_4h.aux["oi"][0] == pytest.approx(40.0)
    assert math.isnan(float(htf_4h.aux["oi"][1]))

    # Weekly 1w resampling aligns strictly to ISO Monday 00:00 UTC
    daily_df = _make_wave_df(
        16, start_dt=datetime(2025, 1, 7, 0, 0, tzinfo=UTC), step=timedelta(days=1)
    )
    weekly = resample_closed_bars(
        normalize_ohlcv_frame(daily_df, timeframe="1d"),
        base_timeframe="1d",
        target_timeframe="1w",
    )
    assert len(weekly) == 2
    assert weekly.ts_event.tolist() == [
        int(datetime(2025, 1, 13, 0, 0, tzinfo=UTC).timestamp() * 1e9),
        int(datetime(2025, 1, 20, 0, 0, tzinfo=UTC).timestamp() * 1e9),
    ]

    # Nullable Pandas aux columns convert cleanly to float64 NaN
    pdf_null = pd.DataFrame(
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
    s_null = normalize_ohlcv_frame(pdf_null, timeframe="5m")
    assert s_null.aux["force_cancels"][0] == pytest.approx(3.0)
    assert math.isnan(float(s_null.aux["oi"][1]))

    for bad_frame, match in (
        (pl.concat([df_ohlcv, df_ohlcv.head(1)]), "Duplicate timestamps"),
        (df_ohlcv.with_columns(pl.lit(math.nan).alias("close")), "NaN"),
        (df_ohlcv.with_columns(pl.lit(-1.0).alias("volume")), "negative"),
        (df_ohlcv.head(0), "empty"),
    ):
        with pytest.raises(CompilationError, match=match):
            normalize_ohlcv_frame(bad_frame, timeframe="1h")
    with pytest.raises(InvalidExprError, match="finer timeframe"):
        resample_closed_bars(base_1h, base_timeframe="4h", target_timeframe="1h")


@pytest.fixture(scope="module")
def five_min_window_df() -> pl.DataFrame:
    return _make_5m_window_df(
        with_aux=True,
        day_offsets={date(2026, 8, 4): 10_000.0, date(2026, 8, 5): 0.0, date(2026, 8, 6): 20_000.0},
    )


@pytest.mark.parametrize(
    ("start_arg", "end_arg", "ref_start", "ref_end", "expected_len"),
    [
        ("2026-08-05", "2026-08-05", _DAY5_START, _DAY5_END, 288),
        (date(2026, 8, 5), date(2026, 8, 5), _DAY5_START, _DAY5_END, 288),
        (
            datetime(2026, 8, 5, 0, 0, tzinfo=_EDT),
            "2026-08-05T12:00:00Z",
            datetime(2026, 8, 5, 4, 0, tzinfo=UTC),
            datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            97,
        ),
        ("2026-08-06", None, datetime(2026, 8, 6, 0, 0, tzinfo=UTC), None, 288),
        (None, "2026-08-04", None, datetime(2026, 8, 4, 23, 59, 59, 999999, tzinfo=UTC), 288),
    ],
)
def test_data_window_bounds_parity_and_mtf_causality(
    five_min_window_df: pl.DataFrame,
    start_arg: Any,
    end_arg: Any,
    ref_start: datetime | None,
    ref_end: datetime | None,
    expected_len: int,
) -> None:
    """Window slicing on nt.run matches pre-filtered data identically with zero HTF/aux leak."""
    htf_close = close.tf("15m")
    strat = (
        nt.Strategy("window_mtf")
        .long(enter=close > htf_close, exit=close < htf_close)
        .size(pct_equity=0.5)
        .watch(htf_c=htf_close, oi_v=oi)
    )
    res_win = nt.run(
        strat,
        data=five_min_window_df,
        timeframe="5m",
        symbol="BTC",
        start=start_arg,
        end=end_arg,
    )
    res_ref = nt.run(
        strat,
        data=_filter_df_window(five_min_window_df, ref_start, ref_end),
        timeframe="5m",
        symbol="BTC",
    )
    assert res_win.equity_curve().height == expected_len
    assert res_win.equity_curve().equals(res_ref.equity_curve())
    assert res_win.watched().equals(res_ref.watched())
    assert res_win.trades().drop("position_id").equals(res_ref.trades().drop("position_id"))
    if start_arg == "2026-08-05" and end_arg == "2026-08-05":
        valid_htf = res_win.watched()["htf_c"].drop_nulls().drop_nans()
        assert float(np.max(valid_htf.to_numpy())) < 500.0


def test_user_bundle_tick_window_slicing() -> None:
    """Window slicing on a user-supplied AdapterDataBundle(ticks=...) slices ticks causally."""
    full_df = _make_wave_df(48, start_dt=_START_3D, step=timedelta(hours=1)).with_columns(
        pl.lit(0.5).alias("spread"),
        pl.lit(10.0).alias("bid_sz"),
        pl.lit(10.0).alias("ask_sz"),
    )
    inst_id = InstrumentId.from_str("BTC-PERP.BINANCE")

    def _bundle(df: pl.DataFrame) -> AdapterDataBundle:
        ticks = synthesize_ticks_from_bars(
            df.with_columns(pl.col("timestamp").dt.epoch("ns").alias("ts_event")),
            inst_id,
            price_precision=2,
            size_precision=3,
        )
        return AdapterDataBundle(
            bars={"BTC": {"1h": df}}, ticks={"BTC": ticks}, venue_spec=PRESET_VENUES["BINANCE_PERP"]
        )

    day5_df = _filter_df_window(full_df, _DAY5_START, _DAY5_END)
    strat = (
        nt.Strategy("tick_window_slice")
        .long(
            enter=close > sma(3),
            exit=close < sma(3),
            order=nt.Order.limit(at=close - 0.5, post_only=True, expire="2b"),
        )
        .size(qty=1.0)
    )
    res_sliced = nt.run(
        strat,
        data=_bundle(full_df),
        timeframe="1h",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    res_ref = nt.run(strat, data=_bundle(day5_df), timeframe="1h", settle_funding=False)
    assert res_sliced.equity_curve().height == day5_df.height
    assert res_sliced.equity_curve().equals(res_ref.equity_curve())
    assert res_sliced.trades().drop("position_id").equals(res_ref.trades().drop("position_id"))


def test_data_window_errors_and_symbol_scoping() -> None:
    """Invalid/empty windows fail cleanly; symbol/symbols scoping preserves referenced symbols."""
    btc_df = _make_5m_window_df(base_price=200.0, slope=0.3)
    eth_df = _make_5m_window_df(base_price=50.0, slope=-0.1)
    sol_sep_df = _make_5m_window_df(
        datetime(2026, 9, 1, 0, 0, tzinfo=UTC), n_bars=48, base_price=15.0
    )
    strat = (
        nt.Strategy("scope_err")
        .long(enter=close > sma(4), exit=close < sma(4))
        .size(pct_equity=0.5)
    )

    for run_strat, run_data, extra_kw, exc_cls, match in (
        (
            strat,
            btc_df,
            {"symbol": "BTC", "start": "2026-08-06", "end": "2026-08-05"},
            InvalidExprError,
            "start",
        ),
        (
            strat,
            btc_df,
            {"symbol": "BTC", "start": "2026-09-01", "end": "2026-09-02"},
            CompilationError,
            "zero base-timeframe",
        ),
        (
            nt.Strategy("cs_empty").weights(close.cs.scale(1.0), every="1h"),
            {"BTC": btc_df, "SOL": sol_sep_df},
            {"start": "2026-08-05", "end": "2026-08-05"},
            CompilationError,
            "SOL",
        ),
        (strat, {"BTC": btc_df}, {"symbol": "DOGE"}, CompilationError, "DOGE"),
        (strat, btc_df, {"symbols": "BTC"}, InvalidExprError, "symbols"),
        (strat, btc_df, {"symbols": []}, InvalidExprError, "empty"),
    ):
        with pytest.raises(exc_cls, match=match):
            nt.run(run_strat, data=cast("Any", run_data), timeframe="5m", **cast("Any", extra_kw))

    # Scoping symbol="BTC" ignores out-of-window SOL and preserves referenced SPY
    ref_strat = (
        nt.Strategy("scoped_ref")
        .long(enter=close.on("SPY") > 40.0, exit=False)
        .size(pct_equity=0.5)
        .watch(spy_px=close.on("SPY"))
    )
    res_scoped = nt.run(
        ref_strat,
        data={"BTC": btc_df, "SOL": sol_sep_df, "SPY": eth_df},
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
    )
    assert res_scoped.equity_curve().height == 288
    assert float(res_scoped.watched()["spy_px"][0]) == pytest.approx(
        float(_filter_df_window(eth_df)["close"][0])
    )

    # symbols=["BTC", "ETH"] excludes unselected SOL in multi-asset run
    cs_strat = nt.Strategy("cs_scoped").weights(
        (close / sma(4) - 1.0).cs.demean().cs.scale(1.0), every="1h"
    )
    res_cs = nt.run(
        cs_strat,
        data={"BTC": btc_df, "ETH": eth_df, "SOL": sol_sep_df},
        timeframe="5m",
        symbols=["BTC", "ETH"],
        start="2026-08-05",
        end="2026-08-05",
    )
    assert all("SOL" not in iid for iid in res_cs.trades()["instrument_id"].to_list())


def test_duration_parsing_and_backtest_anchoring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wall-clock duration parsing and start+dur, end+dur, offline trailing, adapter anchoring."""
    assert parse_wall_duration_ns("1d12h") == 36 * HOUR_NS
    assert parse_wall_duration_ns("2w") == 14 * DAY_NS
    assert parse_wall_duration_ns(timedelta(hours=6, minutes=30)) == 6 * HOUR_NS + 30 * MIN_NS
    for bad in ("", "0s", "-1d", "10b", "1d2d", timedelta(0), True):
        with pytest.raises(InvalidExprError):
            parse_wall_duration_ns(cast("Any", bad))

    df = _make_wave_df(96, start_dt=datetime(2026, 8, 1, 0, 0, tzinfo=UTC), step=timedelta(hours=1))
    strat = (
        nt.Strategy("dur_test")
        .long(enter=(close > sma(4)) & (close.tf("4h") > 0.0), exit=close < sma(4))
        .size(pct_equity=0.5)
    )

    def _run_win(**kwargs: Any) -> pl.DataFrame:
        return nt.run(strat, data=df, timeframe="1h", symbol="BTC", **kwargs).equity_curve()

    with pytest.raises(InvalidExprError, match="Cannot specify all three"):
        _run_win(start="2026-08-01", end="2026-08-04", duration="1d")

    for dur_kw, ref_kw in (
        (
            {"start": "2026-08-02T00:00:00Z", "duration": "1d12h"},
            {"start": "2026-08-02T00:00:00Z", "end": "2026-08-03T12:00:00Z"},
        ),
        (
            {"end": "2026-08-04T00:00:00Z", "duration": "24h"},
            {"start": "2026-08-03T00:00:00Z", "end": "2026-08-04T00:00:00Z"},
        ),
        (
            {"duration": "24h"},
            {"start": "2026-08-03T23:00:00Z", "end": "2026-08-04T23:00:00Z"},
        ),
    ):
        assert _run_win(**dur_kw).equals(_run_win(**ref_kw))

    # Adapter-backed duration alone anchors end to now(UTC)
    fixed_now_ns = int(datetime(2026, 8, 4, 23, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    monkeypatch.setattr("naughty.runner.data._utc_now_ns", lambda: fixed_now_ns)
    adapter = _RecordingAdapter({"BTC": {"1h": df}})
    ad_strat = (
        nt.Strategy("dur_adapter")
        .use(adapter)
        .long(enter=close > sma(4), exit=close < sma(4))
        .size(pct_equity=0.5)
    )
    nt.run(ad_strat, timeframe="1h", symbol="BTC", duration="1d12h")
    assert adapter.seen_bounds == [("2026-08-03T11:00:00+00:00", "2026-08-04T23:00:00+00:00")]


def test_parameter_sweep_serial_vs_multiprocess_filtering_best_and_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """nt.sweep produces identical results across 1 vs 2 workers, windows, closures, and errors."""
    df = _make_wave_df(60, base_price=100.0, trend=0.1, amp=8.0, period=18.0)

    def _where(p: Any) -> bool:
        return bool(p.fast_n < p.slow_n)

    def _run_sweep(**kwargs: Any) -> SweepResult:
        params: dict[str, Any] = {
            "data": df,
            "timeframe": "1h",
            "capital": 10_000.0,
            "where": _where,
            **kwargs,
        }
        return nt.sweep(_sweep_momentum_template, **params)

    def _assert_eq_close(left: SweepResult, right: SweepResult, **to_polars_kw: Any) -> None:
        np.testing.assert_allclose(
            left.to_polars(**to_polars_kw)["final_equity"].to_numpy(),
            right.to_polars(**to_polars_kw)["final_equity"].to_numpy(),
        )

    gc.collect()
    seq = _run_sweep(max_workers=1)
    par = _run_sweep(max_workers=2)
    assert isinstance(seq, SweepResult)
    assert len(seq) == 3
    assert len(par) == 3
    _assert_eq_close(seq, par, sort_by="total_return", descending=True)

    seq_tbl = seq.to_polars(sort_by="total_return", descending=True)
    assert seq.best(metric="total_return").diagnose()["total_return"] == pytest.approx(
        float(seq_tbl.row(0, named=True)["total_return"])
    )
    assert seq.best(metric="max_drawdown").diagnose()["max_drawdown"] == pytest.approx(
        min(float(r.diagnose()["max_drawdown"]) for r in seq.results)
    )

    # Sweep with start/end matches pre-filtered data identically across every grid trial
    win_start, win_end = datetime(2025, 1, 2, tzinfo=UTC), datetime(2025, 1, 3, tzinfo=UTC)
    _assert_eq_close(
        _run_sweep(start=win_start, end=win_end, max_workers=1),
        _run_sweep(data=_filter_df_window(df, win_start, win_end), max_workers=1),
    )

    # Picklable TieredFeeModel runs in parallel; closure falls back with warning
    picklable_fee = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}), major_rate=0.0005, other_rate=0.0015
    )
    _assert_eq_close(
        _run_sweep(symbol="BTC", max_workers=2, fee_model=picklable_fee),
        _run_sweep(symbol="BTC", max_workers=1, fee_model=picklable_fee),
    )

    live_rate = 0.0030
    closure_model = TieredFeeModel.tiered(
        majors=frozenset(), rate_provider=lambda _c, _t: live_rate
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        closure_par = _run_sweep(symbol="BTC", max_workers=2, fee_model=closure_model)
    assert any("TieredFeeModel" in rec.message for rec in caplog.records)
    assert len(closure_par) == 3

    # Unpicklable Nautilus fill/fee models fall back cleanly to serial execution
    fallback = _run_sweep(
        max_workers=2,
        fill_model=DefaultFillModel(1.0, 0.0),
        fee_model=MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0004")),
    )
    assert len(fallback) == 3

    empty = _run_sweep(where=lambda _: False)
    assert len(empty) == 0
    assert empty.to_polars().height == 0
    with pytest.raises(InvalidExprError, match="zero results"):
        empty.best()

    for bad_call, match in (
        (
            lambda: nt.run(cast("Any", _sweep_momentum_template), data=df, timeframe="1h"),
            "StrategyTemplate",
        ),
        (
            lambda: nt.sweep(cast("Any", _sweep_momentum_template()), data=df, timeframe="1h"),
            "StrategyTemplate",
        ),
        (lambda: _run_sweep(capital=True), "capital"),
        (lambda: _run_sweep(max_workers=0), "max_workers"),
        (lambda: seq.to_polars(sort_by="no_such_col"), "unknown column"),
        (lambda: seq.best(metric="no_such_metric"), "Unknown sweep metric"),
        (lambda: _run_sweep(where=lambda _: False, start="2025-02-01", end="2025-01-01"), "start"),
    ):
        with pytest.raises(InvalidExprError, match=match):
            bad_call()


def test_cross_venue_adapters_causal_reference_tick_resolution_and_sweep_dedup(
    tmp_path: Path,
) -> None:
    """Self-contained E2E across Hyperliquid + OxArchive + ParquetTradFi + per-trial dedup."""
    bars_dir, deriv_dir, tradfi_dir = (tmp_path / d for d in ("bars_1m", "deriv", "tradfi"))
    for d in (bars_dir, deriv_dir, tradfi_dir):
        d.mkdir()

    n_min = 90
    t0 = datetime(2026, 6, 2, 0, 0, tzinfo=UTC)
    ts_ms = [int((t0 + timedelta(minutes=i + 1)).timestamp() * 1000) for i in range(n_min)]
    idx = np.arange(n_min, dtype=np.float64)
    closes = 20_000.0 + 40.0 * np.sin(2.0 * np.pi * idx / 30.0) + 0.5 * idx
    opens = np.concatenate(([closes[0]], closes[:-1]))

    pl.DataFrame(
        {
            "ts_close_ms": ts_ms,
            "open": opens,
            "high": np.maximum(opens, closes) + 5.0,
            "low": np.minimum(opens, closes) - 5.0,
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
    # 2026-06-01 close ratio = 18/24 = 0.75; 2026-06-02 close (16:00 EDT) = 30/30 = 1.00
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

    common_kw: dict[str, Any] = {
        "timeframe": "3m",
        "symbol": "xyz:XYZ100",
        "start": "2026-06-02",
        "end": "2026-06-02",
    }
    res = nt.run(cme_lead_hl(), **common_kw)
    assert float(res.watched()["vix_ratio"][0]) == pytest.approx(0.75)
    assert float(res.watched()["vix_ratio"][-1]) == pytest.approx(0.75)
    assert res.trades().height >= 1
    assert set(res.trades()["instrument_id"].to_list()) == {"xyz:XYZ100-USD-PERP.HYPERLIQUID"}

    tick_strat = (
        nt.Strategy("cme_tick")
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
    res_tick = nt.run(tick_strat, **common_kw)
    tick_diag = res_tick.diagnose()
    assert tick_diag["strategy_name"] == "cme_tick"
    assert tick_diag["trade_count"] >= 1
    assert res_tick.trades().height == tick_diag["trade_count"]
    assert math.isfinite(res_tick.final_equity)
    assert res_tick.final_equity > 0.0

    sw = nt.sweep(cme_lead_hl, max_workers=1, **common_kw)
    by_params = {
        (int(r["fast_n"]), float(r["vix_cap"])): int(r["trade_count"])
        for r in sw.to_polars().iter_rows(named=True)
    }
    assert len(by_params) == 4
    for fast_n in (3, 5):
        assert by_params[(fast_n, 0.70)] == 0
        assert by_params[(fast_n, 0.80)] >= 1

    # Per-trial fresh adapter instances with identical state are deduplicated to 1 load per sweep
    spy_df = make_ohlcv_df(
        [502.0],
        timestamps=[datetime(2026, 8, 4, 20, 0, tzinfo=UTC)],
        opens=[500.0],
        highs=[505.0],
        lows=[495.0],
        volume=1_000.0,
    )
    load_calls: list[tuple[str | None, str | None]] = []

    @nt.strategy
    def per_trial_tmpl(fast: Annotated[int, nt.Range(2, 6, 2)] = 2) -> nt.Strategy:
        return (
            nt.Strategy("per_trial")
            .use(
                _RecordingAdapter(
                    {"SPY": {"1d": spy_df.clone()}},
                    tradeable=False,
                    reference_symbols=frozenset({"SPY"}),
                    label="spy_ref",
                    seen_bounds=load_calls,
                )
            )
            .long(enter=(close > sma(fast)) & (close.on("SPY") > 500.0), exit=close < sma(fast))
            .size(pct_equity=0.5)
        )

    sw_dedup = nt.sweep(
        per_trial_tmpl,
        data=_make_5m_window_df(),
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    assert len(sw_dedup) == 3
    assert load_calls == [("2026-08-05", "2026-08-05")]


def test_mode_b_cross_sectional_universe_neutralize_and_stat_arb() -> None:
    """Mode B universe masking, factor neutralization, and multi-leg stat-arb rebalancing."""
    data = {
        sym: _make_wave_df(
            120, base_price=base, amp=amp, period=28.0, phase=phase, vol_level=vol, with_aux=True
        )
        for sym, base, amp, phase, vol in (
            ("BTCUSDT", 100.0, 10.0, 0.0, 2_000.0),
            ("ETHUSDT", 80.0, 9.0, 1.2, 2_000.0),
            ("SOLUSDT", 60.0, 8.0, 2.4, 2_000.0),
            ("AVAXUSDT", 50.0, 7.0, 3.6, 2_000.0),
            ("ILLIQUSDT", 20.0, 5.0, 4.8, 1.0),
        )
    }

    # 1. Cross-sectional reversion with liquid universe mask -> illiquid symbol never trades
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
    res_cs = nt.run(cs_rev, data=data, timeframe="1h", capital=100_000.0, venue="BINANCE_PERP")
    assert res_cs.diagnose()["rebalances"] >= 1
    assert res_cs.trades().height >= 2
    assert "ILLIQUSDT-PERP.BINANCE" not in set(res_cs.trades()["instrument_id"].to_list())

    # 2. Factor neutralization with sub-universe where= maintains exact dot(w, fac) == 0
    w_neu = close.ret(3).cs.neutralize(oi, gross=1.0, max_abs=0.35, where=volume > 100.0)
    neu_strat = nt.Strategy("cs_neu").weights(w_neu, drift=0.02).watch(w=w_neu, fac=oi)
    res_neu = nt.run(neu_strat, data=data, timeframe="1h", capital=100_000.0)
    watched = res_neu.watched()
    last_rows = watched.filter(pl.col("ts_event") == watched["ts_event"].max()).to_dicts()
    active_w = [r["w"] for r in last_rows if math.isfinite(r["w"])]
    active_f = [r["fac"] for r in last_rows if math.isfinite(r["w"])]
    assert len(active_w) == 4
    assert abs(sum(w * f for w, f in zip(active_w, active_f, strict=True))) < 1e-10
    assert max(abs(w) for w in active_w) <= 0.35 + 1e-12
    assert sum(abs(w) for w in active_w) == pytest.approx(1.0, abs=1e-10)

    # 3. Dynamic-beta pairs stat-arb with basket_max drift mode
    eth_ret, btc_ret = close["ETHUSDT"].ret(1), close["BTCUSDT"].ret(1)
    beta = eth_ret.rolling_beta(btc_ret, 20)
    z = (close["ETHUSDT"].log() - beta * close["BTCUSDT"].log()).zscore(20)
    long_sp = nt.hold(enter=z < -1.2, exit=z > -0.2, on_conflict="exit")
    short_sp = nt.hold(enter=z > 1.2, exit=z < 0.2, on_conflict="exit")
    side = nt.when(long_sp, 1.0).when(short_sp, -1.0).otherwise(0.0)
    pair_arb = nt.Strategy("pair_arb").weights(
        {"ETHUSDT": 0.4 * side, "BTCUSDT": -0.4 * beta * side},
        drift=0.03,
        drift_mode="basket_max",
    )
    res_pair = nt.run(
        pair_arb,
        data={"ETHUSDT": data["ETHUSDT"], "BTCUSDT": data["BTCUSDT"]},
        timeframe="1h",
        capital=100_000.0,
    )
    assert res_pair.diagnose()["rebalances"] >= 2
    assert set(res_pair.trades()["instrument_id"].to_list()) == {
        "ETHUSDT-PERP.BINANCE",
        "BTCUSDT-PERP.BINANCE",
    }


def test_mode_b_portfolio_model_hybrid_drift_always_close_zero_and_six_dec_no_dust() -> None:
    """Mode B PortfolioModel honors hybrid drift, always_close_zero, and closes 6-dec cleanly."""
    meta_model = _StatefulTestSleeve(
        required_streams=frozenset({"qv", "funding"}),
        exclude_symbols=frozenset({"STABLEUSDT"}),
        warmup_bars=48,
        history_window=3,
    )
    assert isinstance(meta_model, PortfolioModel)
    pm_strat = nt.Strategy("pm_meta").weights(model=meta_model, every="4h")
    plan = pm_strat.inspect(
        timeframe="1h", instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE", "STABLEUSDT.BINANCE"]
    )
    assert plan.uses_portfolio_model is True
    assert plan.required_streams == frozenset({"qv", "funding"})
    assert plan.tradable_symbols == ("BTCUSDT", "ETHUSDT")
    assert plan.warmup_by_tf["1h"] == 48

    missing_stream_adapter = _RecordingAdapter(
        {"BTCUSDT": {"1h": _make_wave_df(5)}}, provides_streams=frozenset({"funding"})
    )
    with pytest.raises(CompilationError, match="requires auxiliary stream"):
        pm_strat.use(missing_stream_adapter).inspect(timeframe="1h")

    # Hybrid drift + rel_drift and always_close_zero=True vs False
    flat_df = make_ohlcv_df(
        [100.0] * 5,
        start_dt=_T0_DT,
        include_start=True,
        open_offset=0.0,
        high_offset=0.0,
        low_offset=0.0,
    )
    sched = [{"BTC": 0.50}, {"BTC": 0.54}, {"BTC": 0.65}, {"BTC": 0.01}, {"BTC": 0.00}]
    res_close, res_keep = [
        nt.run(
            nt.Strategy(f"hybrid_{flag}").weights(
                model=_StatefulTestSleeve(sched),
                drift=0.02,
                rel_drift=0.20,
                always_close_zero=flag,
            ),
            data={"BTC": flat_df},
            timeframe="1h",
            fees=Fees(0.0, 0.0),
        )
        for flag in (True, False)
    ]
    assert res_close.diagnose()["rebalances"] == 4
    assert res_close.trades()["is_closed"].to_list() == [True]
    assert res_keep.diagnose()["rebalances"] == 3
    assert res_keep.trades()["is_closed"].to_list() == [False]

    # Regression: large 6-decimal position closes cleanly into 2 separate closed round-trips
    meme_prices = [0.014165, 0.014150, 0.014150, 0.014150, 0.014165, 0.014150]
    meme_df = make_ohlcv_df(
        meme_prices,
        start_dt=_T0_DT,
        include_start=True,
        open_offset=0.0,
        high_offset=0.0,
        low_offset=0.0,
        volume=1_000.0,
    )
    meme_strat = nt.Strategy("meme_no_dust").weights(
        nt.when(close > 0.014160, -0.1).otherwise(0.0),
        every="1h",
        drift=0.0,
        always_close_zero=True,
    )
    trades_meme = nt.run(
        meme_strat,
        data=meme_df,
        timeframe="1h",
        symbol="MEME",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    ).trades()
    assert trades_meme.height == 2
    assert trades_meme["is_closed"].to_list() == [True, True]


def test_mode_b_ffill_limit_duration_bar_state_and_stale_position_policy() -> None:
    """Duration ffill_limit matches int, stale_bars/active_age track gaps, hold prevents churn."""
    assert resolve_ffill_limit("1h", "5s") == 720
    assert resolve_ffill_limit("90s", "1m") == 2
    for bad in (-1, True, "0s", "10b"):
        with pytest.raises(InvalidExprError, match="ffill_limit"):
            resolve_ffill_limit(cast("Any", bad), "1h")

    ts_all = [_T0_DT + timedelta(hours=i + 1) for i in range(10)]
    ts_alt = [ts_all[i] for i in range(10) if i not in (3, 4, 5, 6)]
    df_btc = make_ohlcv_df([100.0] * 10, timestamps=ts_all, open_offset=0.0, volume=10.0)
    df_alt = make_ohlcv_df([50.0] * len(ts_alt), timestamps=ts_alt, open_offset=0.0, volume=10.0)
    strat = (
        nt.Strategy("ffill_check")
        .weights(close * 0.0 + 0.30, drift=0.01)
        .watch(sb=nt.stale_bars(), age=nt.active_age())
    )
    res_int = nt.run(strat, data={"BTC": df_btc, "ALT": df_alt}, timeframe="1h", ffill_limit=2)
    res_dur = nt.run(strat, data={"BTC": df_btc, "ALT": df_alt}, timeframe="1h", ffill_limit="2h")
    assert res_dur.equity_curve().equals(res_int.equity_curve())
    alt_w = res_int.watched().filter(pl.col("symbol") == "ALT")
    np.testing.assert_allclose(
        alt_w["sb"].to_list(),
        [0.0, 0.0, 0.0, 1.0, 2.0, math.nan, math.nan, 0.0, 0.0, 0.0],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        alt_w["age"].to_list(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 2.0, 3.0],
    )

    # stale_position="hold" prevents mid-hold churn across gaps while blocking stale entries
    ts_5s = [_T0_DT + timedelta(seconds=5 * i) for i in range(20)]

    def _df_at(indices: Sequence[int], px: float) -> pl.DataFrame:
        return make_ohlcv_df(
            [px] * len(indices),
            timestamps=[ts_5s[i] for i in indices],
            open_offset=0.0,
            high_offset=0.0,
            low_offset=0.0,
            volume=10.0,
        )

    schedule = [
        {
            "BTC": 0.40,
            **({"FOGO": -0.25} if s < 18 else {}),
            **({"QUIET": 0.25} if s >= 5 else {}),
        }
        for s in range(20)
    ]
    sparse_data = {
        "BTC": _df_at(range(20), 100.0),
        "FOGO": _df_at([0, 6, 12, 18, 19], 10.0),
        "QUIET": _df_at([0], 20.0),
    }

    model_hold = _StatefulTestSleeve(schedule)
    res_flat, res_hold = [
        nt.run(
            nt.Strategy(f"fogo_{policy}").weights(model=model, drift=0.01),
            data=sparse_data,
            timeframe="5s",
            ffill_limit="15s",
            stale_position=cast("Any", policy),
            fees=Fees(0.0, 0.0),
        )
        for policy, model in (("flatten", _StatefulTestSleeve(schedule)), ("hold", model_hold))
    ]
    fogo_trades_flat = res_flat.trades().filter(pl.col("instrument_id").str.contains("FOGO"))
    fogo_trades_hold = res_hold.trades().filter(pl.col("instrument_id").str.contains("FOGO"))
    quiet_trades_hold = res_hold.trades().filter(pl.col("instrument_id").str.contains("QUIET"))
    assert fogo_trades_flat.height >= 3
    assert fogo_trades_hold.height == 1
    assert fogo_trades_hold["is_closed"].to_list() == [True]
    assert quiet_trades_hold.height == 0
    for stale_step in (4, 5, 10, 11):
        assert model_hold.contexts[stale_step].active_mask["FOGO"] is False


def test_causal_bar_rollup_ohlcv_ffill_gap_flush_and_json_checkpoint() -> None:
    """CausalBarRollup aggregates OHLCV/aux, ignores ffill volume, gap-flushes, and checkpoints."""
    rollup = CausalBarRollup("1h", base_timeframe="1m", sum_streams=("custom_flow",))
    for m in range(1, 61):
        ts = _T0_NS + m * MIN_NS
        snap = (
            BarSnapshot(100.0 + m, 102.0 + m, 99.0 + m, 101.0 + m, 5.0, is_ffilled=False)
            if 11 <= m <= 20
            else BarSnapshot(90.0, 90.0, 90.0, 90.0, 999.0, is_ffilled=True)
        )
        stale_snap = BarSnapshot(50.0, 50.0, 50.0, 50.0, 777.0, is_ffilled=True)
        out = rollup.ingest(
            ts,
            {"MIXED": snap, "STALE": stale_snap},
            {"MIXED": {"custom_flow": 2.0, "oi": 1_000.0 + m if m != 60 else math.nan}},
        )
        if m < 60:
            assert out is None
        else:
            assert out is not None
            bars_1h, aux_1h = out
            assert bars_1h["MIXED"] == BarSnapshot(
                111.0, 122.0, 110.0, 121.0, 50.0, is_ffilled=False
            )
            assert bars_1h["STALE"] == BarSnapshot(50.0, 50.0, 50.0, 50.0, 0.0, is_ffilled=True)
            assert aux_1h["MIXED"]["custom_flow"] == pytest.approx(120.0)
            assert aux_1h["MIXED"]["oi"] == pytest.approx(1_059.0)

    # Gap-flush across skipped :00:00 boundary + checkpoint parity
    sec5 = 5 * 1_000_000_000
    h19, h20, h22 = _T0_NS + 19 * HOUR_NS, _T0_NS + 20 * HOUR_NS, _T0_NS + 22 * HOUR_NS
    ref_r, ckpt_r = (
        CausalBarRollup("1h", base_timeframe="5s"),
        CausalBarRollup("1h", base_timeframe="5s"),
    )
    for r in (ref_r, ckpt_r):
        assert r.ingest(h19 + sec5, {"BTC": BarSnapshot(100.0, 105.0, 99.0, 102.0, 10.0)}) is None
        assert r.ingest(h20 - sec5, {"BTC": BarSnapshot(102.0, 104.0, 101.0, 103.0, 5.0)}) is None

    saved = json.dumps(ckpt_r.save_state(), allow_nan=False)
    restored = CausalBarRollup("1h", base_timeframe="5s")
    restored.load_state(json.loads(saved))

    tick_gap = (h20 + sec5, {"BTC": BarSnapshot(200.0, 210.0, 195.0, 205.0, 50.0)})
    flushed_ref = ref_r.ingest(*tick_gap)
    assert flushed_ref is not None
    assert restored.ingest(*tick_gap) == flushed_ref
    assert ref_r.last_flushed_ts == h20
    assert flushed_ref[0]["BTC"] == BarSnapshot(100.0, 105.0, 99.0, 103.0, 15.0, is_ffilled=False)
    assert ref_r.ingest(h20, {"BTC": BarSnapshot(1.0, 1.0, 1.0, 1.0, 1.0)}) is None
    emitted_two = ref_r.ingest_all(h22, {"BTC": BarSnapshot(250.0, 255.0, 248.0, 252.0, 20.0)})
    assert [ts for ts, _, _ in emitted_two] == [h20 + HOUR_NS, h22]
    assert ref_r.ingest(h22 + sec5, {"BTC": BarSnapshot(260.0, 261.0, 259.0, 260.5, 4.0)}) is None
    assert ref_r.flush_pending(h22 + HOUR_NS - 1) is None
    pend = ref_r.flush_pending(h22 + HOUR_NS)
    assert pend is not None
    assert pend[0] == h22 + HOUR_NS


def test_composite_portfolio_mixed_tf_backtest_caps_and_pause() -> None:
    """Mixed-TF CompositePortfolioModel enforces caps, exclusions, and exit-only pause."""
    n_bars = 121  # 00:00..02:00 UTC -> 3 exact hourly boundaries
    ts_ms = [(_T0_NS + i * MIN_NS) // 1_000_000 for i in range(n_bars)]
    df_btc = make_ohlcv_df(
        [100.0 + 0.01 * i for i in range(n_bars)],
        timestamps=ts_ms,
        open_offset=0.0,
        high_offset=0.5,
        low_offset=-0.5,
        volume=10.0,
        aux_cols={"oi": [1_000.0 + i for i in range(n_bars)]},
    )
    df_alt = make_ohlcv_df(
        [20.0 + 0.01 * i for i in range(n_bars)],
        timestamps=ts_ms,
        open_offset=0.0,
        high_offset=0.2,
        low_offset=-0.2,
        volume=25.0,
        aux_cols={"liq_buy_usd": [100.0] * n_bars},
    )

    bounce = _StatefulTestSleeve([{"BTC": 0.10}], required_streams=frozenset({"oi"}))
    squeeze = _StatefulTestSleeve(
        [{"ALT": -0.15, "BTC": -0.05}],
        required_streams=frozenset({"liq_buy_usd"}),
        history_window=2,
    )
    listing = _StatefulTestSleeve([{"ALT": -0.15, "BTC": 0.15}])
    comp = CompositePortfolioModel(
        [
            SleeveSpec("bounce", bounce, timeframe="1m"),
            SleeveSpec("squeeze", squeeze, timeframe="1h"),
            SleeveSpec("listing", listing, timeframe="1h"),
        ],
        base_timeframe="1m",
        max_short_weight_per_symbol=0.20,
        cap_mode="sleeve_gross",
    )
    res_desk = nt.run(
        nt.Strategy("desk").weights(model=comp, every="1m", drift=0.0),
        data={"BTC": df_btc, "ALT": df_alt},
        timeframe="1m",
        capital=100_000.0,
        settle_funding=False,
    )
    assert math.isfinite(res_desk.final_equity)
    assert res_desk.final_equity > 0.0
    assert bounce.bar_count == 121
    assert squeeze.bar_count == 3
    assert listing.bar_count == 3
    assert squeeze.bar_events[1][1]["ALT"].volume == pytest.approx(60 * 25.0)
    assert len(squeeze.contexts[1].bar_history["ALT"]) == 2
    assert bounce.contexts[-1].actual_weights["BTC"] == pytest.approx(0.20, abs=0.02)
    assert bounce.contexts[-1].actual_weights["ALT"] == pytest.approx(-0.20, abs=0.02)

    # Exit-only pause gate blocks increases/opens, permits reductions, and persists state
    pause_sleeve = _StatefulTestSleeve(
        [
            {"BTC": 0.30, "ETH": 0.0},
            {"BTC": 0.50, "ETH": 0.25},
            {"BTC": 0.10, "ETH": -0.20},
            {"BTC": -0.10, "ETH": 0.0},
        ]
    )
    comp_pause = CompositePortfolioModel(
        [SleeveSpec("main", pause_sleeve, timeframe="1m")], base_timeframe="1m"
    )
    base_ctx = PortfolioContext(
        ts_event=_T0_NS,
        symbols=("BTC", "ETH"),
        close={"BTC": 100.0, "ETH": 50.0},
        volume={"BTC": 10.0, "ETH": 10.0},
        aux={"BTC": {}, "ETH": {}},
        positions={"BTC": 0.0, "ETH": 0.0},
        actual_weights={"BTC": 0.0, "ETH": 0.0},
        equity=100_000.0,
        active_mask={"BTC": True, "ETH": True},
        bars={
            "BTC": BarSnapshot(100.0, 100.0, 100.0, 100.0, 10.0),
            "ETH": BarSnapshot(50.0, 50.0, 50.0, 50.0, 10.0),
        },
    )
    assert comp_pause.target_weights(base_ctx) == pytest.approx({"BTC": 0.30})
    comp_pause.paused = True
    assert comp_pause.target_weights(base_ctx) == pytest.approx({"BTC": 0.30})
    assert comp_pause.target_weights(base_ctx) == pytest.approx({"BTC": 0.10})
    assert comp_pause.target_weights(base_ctx) == {}
    saved_pause = comp_pause.save_state()
    restored_pause = CompositePortfolioModel(
        [SleeveSpec("main", _StatefulTestSleeve(), timeframe="1m")], base_timeframe="1m"
    )
    restored_pause.load_state(saved_pause)
    assert restored_pause.paused is True

    # Per-sleeve exclude_symbols isolation
    excl_a = _StatefulTestSleeve([{"ETH": 0.25, "BTC": 0.50}], exclude_symbols=frozenset({"BTC"}))
    excl_b = _StatefulTestSleeve([{"BTC": 0.30, "ETH": 0.10}])
    comp_excl = CompositePortfolioModel(
        [SleeveSpec("no_btc", excl_a, timeframe="1m"), SleeveSpec("all", excl_b, timeframe="1m")],
        base_timeframe="1m",
    )
    w_excl = comp_excl.target_weights(base_ctx)
    assert excl_a.contexts[-1].symbols == ("ETH",)
    assert w_excl == pytest.approx({"BTC": 0.30, "ETH": 0.35})


def test_composite_portfolio_ewma_vol_allocator_3way_parity() -> None:
    """CompositePortfolioModel + EwmaVolTargetAllocator passes 3-way parity over 9 UTC days."""
    n_h = 9 * 24
    idx = np.arange(n_h, dtype=np.float64)
    btc_scale = np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx)
    eth_scale = np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx)
    alloc_data = {
        "BTC": make_ohlcv_df(
            (100.0 * btc_scale).tolist(),
            start_dt=_T0_DT,
            open_offset=0.0,
            highs=(101.0 * btc_scale).tolist(),
            lows=(99.0 * btc_scale).tolist(),
            volume=500.0,
        ),
        "ETH": make_ohlcv_df(
            (50.0 * eth_scale).tolist(),
            start_dt=_T0_DT,
            open_offset=0.0,
            highs=(50.5 * eth_scale).tolist(),
            lows=(49.5 * eth_scale).tolist(),
            volume=500.0,
        ),
    }
    allocator = EwmaVolTargetAllocator(
        EwmaVolTargetConfig(
            target_vol=0.20,
            sleeve_mix={"fast_1h": 0.6, "slow_4h": 0.4},
            fast_halflife_days=3.0,
            slow_halflife_days=10.0,
            min_days=3,
            max_scale=2.5,
            max_total_scale=3.0,
        )
    )
    assert isinstance(allocator, SleeveAllocator)
    alloc_comp = CompositePortfolioModel(
        [
            SleeveSpec(
                "fast_1h", _StatefulTestSleeve([{"BTC": 0.4, "ETH": -0.2}]), weight_scale=0.5
            ),
            SleeveSpec(
                "slow_4h", _StatefulTestSleeve([{"ETH": 0.35}]), timeframe="4h", weight_scale=0.5
            ),
        ],
        base_timeframe="1h",
        max_gross_leverage=1.5,
        allocator=allocator,
    )
    alloc_strat = nt.Strategy("vol_target_desk").weights(model=alloc_comp, drift=0.01)
    parity = nt.verify_parity(
        alloc_strat,
        data=alloc_data,
        timeframe="1h",
        warmup_bars=24,
        restart_bar=130,
        capital=100_000.0,
    )
    assert parity.passed is True, parity.summary()
    assert parity.max_abs_diff <= 1e-12

    res_alloc = nt.run(alloc_strat, data=alloc_data, timeframe="1h", capital=100_000.0)
    assert res_alloc.equity_curve().height == n_h
    assert allocator.completed_days >= 6


def test_subhourly_funding_live_guard_missing_boundary_and_spot_zero() -> None:
    """1m/5m continuous nt.funding stays live on :30 while settling 1x/h (incl. missing :00)."""
    start_aug = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    zero_fees = Fees(0.0, 0.0)

    def _run_funding(strat: nt.Strategy, data: pl.DataFrame, timeframe: str, **kw: Any) -> Any:
        return nt.run(
            strat,
            data=data,
            timeframe=timeframe,
            capital=1_000.0,
            fees=zero_fees,
            **kw,
        )

    # 1. 1m continuous funding over 3h: guard fires on 00:30, exits on 02:30 -> 2 settlements = -2.0
    df_1m = make_ohlcv_df(
        [100.0] * 180,
        start_dt=start_aug,
        step=timedelta(minutes=1),
        open_offset=0.0,
        aux_cols={
            "funding": [0.01] * 180,
            "enter_30": [1.0 if i == 29 else 0.0 for i in range(180)],
            "exit_30": [1.0 if i == 149 else 0.0 for i in range(180)],
        },
    )
    guarded = (
        nt.Strategy("subhourly_guard")
        .long(
            enter=nt.all_of(nt.stream("enter_30") > 0.5, nt.funding >= 0.005),
            exit=nt.stream("exit_30") > 0.5,
        )
        .size(qty=1.0)
        .watch(fr=nt.funding)
    )
    res_g = _run_funding(
        guarded, df_1m, "1m", symbol="BTC", venue="HYPERLIQUID_PERP", settle_funding=True
    )
    assert res_g.metrics["total_funding_pnl"] == pytest.approx(-2.0, abs=1e-6)
    assert res_g.final_equity == pytest.approx(998.0, abs=1e-6)
    assert float(res_g.watched()["fr"][29]) == pytest.approx(0.01)

    # 2. Missing 02:00 1m candle still settles all 3 hours via causal 02:01 fallback (-3.0)
    df_gap = df_1m.filter(pl.col("timestamp") != datetime(2026, 8, 1, 2, 0, tzinfo=UTC))
    hold_l = nt.Strategy("gap_hold").long(enter=close > 0.0).size(qty=1.0)
    res_gap = _run_funding(hold_l, df_gap, "1m", symbol="BTC", venue="HYPERLIQUID_PERP")
    assert res_gap.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)

    # 3. 5m with distinct mark_px at :00 boundaries overrides close: -(110+120+130)*0.01 = -3.60
    marks = [
        110.0 if i == 11 else (120.0 if i == 23 else (130.0 if i == 35 else 100.0))
        for i in range(36)
    ]
    df_5m = make_ohlcv_df(
        [100.0] * 36,
        start_dt=start_aug,
        step=timedelta(minutes=5),
        open_offset=0.0,
        aux_cols={"funding": [0.01] * 36, "mark_px": marks},
    )
    res_5m = _run_funding(hold_l, df_5m, "5m", symbol="BTC", venue="HYPERLIQUID_PERP")
    assert res_5m.metrics["total_funding_pnl"] == pytest.approx(-3.60, abs=1e-6)

    # 4. Spot venues never settle perpetual funding
    res_spot = _run_funding(
        hold_l, df_5m, "5m", symbol="BTCUSDT", venue="BINANCE_SPOT", settle_funding=True
    )
    assert res_spot.metrics["total_funding_pnl"] == pytest.approx(0.0, abs=1e-12)


def test_multi_month_and_zero_trade_reports(tmp_path: Path) -> None:
    """Verify multi-month breakdown and zero-trade tearsheet/summary rendering."""
    daily_df = _make_wave_df(
        75,
        start_dt=_T0_DT,
        step=timedelta(days=1),
        base_price=100.0,
        trend=0.5,
        amp=8.0,
        period=20.0,
    )
    strat = (
        nt.Strategy("multi_month")
        .long(enter=close > sma(5), exit=close < sma(5))
        .size(pct_equity=0.5)
    )
    monthly = nt.run(strat, data=daily_df, timeframe="1d", symbol="BTC", capital=10_000.0).monthly()
    assert monthly["month"].to_list() == ["2025-01", "2025-02", "2025-03"]
    assert monthly["trade_count"].sum() >= 1

    never_strat = nt.Strategy("zero_trade").long(enter=close < 0.0, exit=False).size(qty=1.0)
    res_zero = nt.run(never_strat, data=daily_df.head(10), timeframe="1d", symbol="BTC")
    assert res_zero.trades().height == 0
    assert res_zero.final_equity == pytest.approx(res_zero.initial_capital)
    assert "zero_trade" in res_zero.summary()
    zero_html = res_zero.tearsheet(tmp_path / "zero_tearsheet.html")
    assert zero_html.is_file()
    assert zero_html.stat().st_size > 1_000
