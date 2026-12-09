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
from nautilus_trader.model import (
    CryptoPerpetual,
    CurrencyPair,
    Equity,
    InstrumentId,
)
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from conftest import make_hl_instrument
from naughty.adapters import Hyperliquid, OxArchive, ParquetTradFi
from naughty.adapters.base import AdapterCapabilities, BaseAdapter, synthesize_ticks_from_bars
from naughty.expr import CompilationError, InvalidExprError, parse_wall_duration_ns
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

_MIN_NS = 60 * 1_000_000_000
_HOUR_NS = 3_600 * 1_000_000_000
_DAY_NS = 86_400 * 1_000_000_000
_T0_DT = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
_T0_NS = int(_T0_DT.timestamp() * 1_000_000_000)
_START_3D = datetime(2026, 8, 4, 0, 0, tzinfo=UTC)
_DAY5_START = datetime(2026, 8, 5, 0, 0, tzinfo=UTC)
_DAY5_END = datetime(2026, 8, 5, 23, 59, 59, 999999, tzinfo=UTC)
_EDT = timezone(timedelta(hours=-4))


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
    timestamps = [start_dt + i * step for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    closes = base_price + trend * idx + amp * np.sin(2.0 * np.pi * idx / period + phase)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    pad = np.maximum(np.abs(closes - opens) + 1.2, 1.5)
    cols: dict[str, Any] = {
        "timestamp": timestamps,
        "open": opens,
        "high": np.maximum(opens, closes) + pad,
        "low": np.maximum(0.01, np.minimum(opens, closes) - pad),
        "close": closes,
        "volume": np.full(n_bars, vol_level, dtype=np.float64),
    }
    if with_aux:
        cols["oi"] = 1_000.0 + 10.0 * idx
        cols["funding"] = 0.0001 * ((idx % 12) - 5.0)
        cols["liq_buy_usd"] = 500.0 + 5.0 * idx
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
        cols["oi"] = [1_000.0 + float(i) * 10.0 for i in range(n_bars)]
        cols["funding"] = [0.0001 * float((i % 12) - 5) for i in range(n_bars)]
        cols["liq_buy_usd"] = [500.0 + float(i) * 5.0 for i in range(n_bars)]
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
        dynamic_sym: str | None = None,
    ) -> None:
        self.required_streams = required_streams
        self.exclude_symbols = exclude_symbols
        self.warmup_bars = warmup_bars
        self.history_window = history_window
        self._schedule = [dict(w) for w in weight_schedule]
        self._dynamic_sym = dynamic_sym
        self.bar_events: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []
        self.contexts: list[PortfolioContext] = []
        self.bar_count = 0
        self.rebalance_count = 0
        self.cum_volume: dict[str, float] = {}
        self.last_close: dict[str, float] = {}

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        self.bar_count += 1
        self.bar_events.append((ts_event, dict(bars), {s: dict(v) for s, v in aux.items()}))
        for sym, snap in bars.items():
            if math.isfinite(snap.close):
                self.last_close[sym] = snap.close
            if math.isfinite(snap.volume):
                self.cum_volume[sym] = self.cum_volume.get(sym, 0.0) + snap.volume

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        self.contexts.append(ctx)
        idx = self.rebalance_count
        self.rebalance_count += 1
        if self._dynamic_sym is not None:
            sym = self._dynamic_sym
            vol = self.cum_volume.get(sym, 0.0)
            px = self.last_close.get(sym, 100.0)
            return {sym: round(min(0.45, 0.05 + vol / (px * 1000.0)), 6)}
        if idx < len(self._schedule):
            return dict(self._schedule[idx])
        return dict(self._schedule[-1]) if self._schedule else {}

    def save_state(self) -> dict[str, Any]:
        return {
            "bar_count": self.bar_count,
            "rebalance_count": self.rebalance_count,
            "cum_volume": dict(self.cum_volume),
            "last_close": dict(self.last_close),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.reset()
        self.bar_count = int(state.get("bar_count", 0))
        self.rebalance_count = int(state.get("rebalance_count", 0))
        self.cum_volume = {str(k): float(v) for k, v in state.get("cum_volume", {}).items()}
        self.last_close = {str(k): float(v) for k, v in state.get("last_close", {}).items()}

    def reset(self) -> None:
        self.bar_events.clear()
        self.contexts.clear()
        self.bar_count = 0
        self.rebalance_count = 0
        self.cum_volume.clear()
        self.last_close.clear()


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
    ) -> None:
        self._label = label
        self._bars = {sym: dict(tfs) for sym, tfs in bars.items()}
        self._tradeable = tradeable
        self._reference_symbols = reference_symbols
        self._provides_streams = provides_streams
        self.seen_bounds: list[tuple[str | None, str | None]] = []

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
            tradeable_symbols=tradeable_syms if tradeable_syms else None,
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


# ---------------------------------------------------------------------------
# 1. Single-Asset Mode A Backtests, Venues, Fees & Tearsheet/Report Outputs
# ---------------------------------------------------------------------------


def test_single_asset_mode_a_backtest_outcomes_and_reports(tmp_path: Path) -> None:
    """Mode A MTF strategy with limit order, SL/TP, max_hold, watch, and tearsheet output."""
    bars = _make_wave_df(240, base_price=150.0, trend=0.20, amp=10.0, period=36.0)
    fast, slow = sma(10), sma(20)
    trend_4h = (close > ema(15)).tf("4h")
    strat = (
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
    assert math.isfinite(float(diag["sharpe"])) and float(diag["final_equity"]) > 0.0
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
    assert len(html_text) > 1_000 and "plotly" in html_text.lower()


def test_venues_cash_mtm_rth_annualization_and_presets(tmp_path: Path) -> None:
    """Verify CASH vs MARGIN venues, RTH equity annualization, presets, and instrument builders."""
    # 1. BINANCE_SPOT (CASH): buy 1 BTC @ 50_000 (0.1% fee = 50), mark @ 52_000 -> 101_950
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
    # Cash-account tearsheet with open position renders cleanly without NaN stats
    spot_html = spot_res.tearsheet(tmp_path / "spot_tearsheet.html")
    assert spot_html.is_file() and spot_html.stat().st_size > 1_000

    # 2. EQUITY RTH annualization vs CRYPTO 24/7 annualization on identical 1m integer-cent returns
    min_ts = [datetime(2025, 1, 2, 14, 30, tzinfo=UTC) + timedelta(minutes=i) for i in range(40)]
    min_prices = [100.0 + float((i % 7) - 3) + 0.25 * float(i) for i in range(40)]
    min_df = pl.DataFrame(
        {
            "timestamp": min_ts,
            "open": min_prices,
            "high": [p + 1.0 for p in min_prices],
            "low": [p - 1.0 for p in min_prices],
            "close": min_prices,
            "volume": [500.0] * 40,
        }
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
    assert isinstance(
        build_synthetic_instrument(
            alias="BTCUSDT",
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            venue_spec=PRESET_VENUES["BINANCE_PERP"],
            price_precision=2,
        ),
        CryptoPerpetual,
    )
    assert isinstance(
        build_synthetic_instrument(
            alias="ETHUSDT",
            instrument_id=InstrumentId.from_str("ETHUSDT.BINANCE"),
            venue_spec=PRESET_VENUES["BINANCE_SPOT"],
            price_precision=2,
        ),
        CurrencyPair,
    )
    assert isinstance(
        build_synthetic_instrument(
            alias="AAPL",
            instrument_id=InstrumentId.from_str("AAPL.NASDAQ"),
            venue_spec=PRESET_VENUES["NASDAQ"],
            price_precision=2,
        ),
        Equity,
    )
    with pytest.raises(CompilationError, match="Unknown venue preset"):
        resolve_venue_spec("NO_SUCH_VENUE")
    with pytest.raises(InvalidExprError, match="maker"):
        Fees(maker=-0.001)
    with pytest.raises(InvalidExprError, match="margin"):
        VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, margin_init=0.0)


def test_tiered_fee_config_regimes_empirical_spread_and_slippage() -> None:
    """Verify TieredFeeConfig, flat/tiered/empirical_spread regimes, and Fees spread/slippage."""
    # 1. Config defaults, immutability, coercion, pickle & validation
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

    # 2. Flat mode + causal tiered mode (duplicate ts last-write, case-preserving provider)
    flat = TieredFeeModel.flat(0.0006)
    assert isinstance(flat, FeeModel)
    sol_inst = make_hl_instrument("SOL")
    assert float(
        flat.get_commission(SimpleNamespace(ts_last=10), 5.0, 200.0, sol_inst).as_double()
    ) == pytest.approx(0.6)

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
    assert causal_tiered.rate_for("BTC-USD-PERP.HYPERLIQUID", ts_ns=0) == pytest.approx(0.0004)
    assert causal_tiered.rate_for("SOL", ts_ns=999) == pytest.approx(0.0012)
    assert causal_tiered.rate_for("SOL", ts_ns=1_500) == pytest.approx(0.0007)
    assert causal_tiered.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0012)
    assert causal_tiered.rate_for("kPEPE-USD-PERP.HYPERLIQUID", ts_ns=1_500) == pytest.approx(
        0.00065
    )
    assert ("kPEPE", 1_500) in seen_provider

    # 3. Backtest distinguishes major < top_n < other cost tiers
    flat_prices = pl.DataFrame(
        {
            "timestamp": [_T0_DT + timedelta(hours=i + 1) for i in range(6)],
            "open": [100.0] * 6,
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.0] * 6,
            "volume": [100.0] * 6,
        }
    )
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
    eq_major = nt.run(
        buy_strat,
        data=flat_prices,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        fee_model=tiered,
    ).final_equity
    eq_top_n = nt.run(
        buy_strat,
        data=flat_prices,
        timeframe="1h",
        symbol="SOL",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        fee_model=tiered,
    ).final_equity
    eq_other = nt.run(
        buy_strat,
        data=flat_prices,
        timeframe="1h",
        symbol="ALT",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        fee_model=tiered,
    ).final_equity
    # 10 units @ 100 = 1000 notional: BTC pays 0.50, SOL pays 1.00, ALT pays 2.00
    assert 10_000.0 - eq_major == pytest.approx(0.50, abs=1e-4)
    assert 10_000.0 - eq_top_n == pytest.approx(1.00, abs=1e-4)
    assert 10_000.0 - eq_other == pytest.approx(2.00, abs=1e-4)

    # 4. Empirical spread clipping + causal fallback to tier schedule + pickle round-trip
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
    assert emp_restored.rate_for("BTC", ts_ns=999) == pytest.approx(0.0005)
    assert emp_restored.rate_for("BTC-USD-PERP.HYPERLIQUID", ts_ns=1_500) == pytest.approx(
        0.00045 + 0.5 * 4.0 * 1e-4
    )
    assert emp_restored.rate_for("BTC", ts_ns=2_500) == pytest.approx(0.00045)
    assert emp_restored.rate_for("BTC", ts_ns=3_000) == pytest.approx(0.00045 + 0.5 * 100.0 * 1e-4)
    assert emp_restored.rate_for("SOL", ts_ns=1_000) == pytest.approx(0.00045 + 0.5 * 20.0 * 1e-4)
    assert emp_restored.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0007)
    assert emp_restored.rate_for("DOGE", ts_ns=2_000) == pytest.approx(0.0010)

    # 5. Fees(include_spread=True, stop_slip_offset=..., max_spread_bps=...) end-to-end costs
    sl_prices = [100.0, 100.0, 100.0, 100.0, 99.0, 85.0, 85.0]
    sl_df = pl.DataFrame(
        {
            "timestamp": [_T0_DT + timedelta(minutes=3 * (i + 1)) for i in range(len(sl_prices))],
            "open": sl_prices,
            "high": [p + 0.5 for p in sl_prices],
            "low": [p - 0.5 for p in sl_prices],
            "close": sl_prices,
            "volume": [100.0] * len(sl_prices),
            "spread": [2.0] * len(sl_prices),
        }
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
    # 2 taker legs * 0.5 * spread(2.0) * qty(10) = 20.0; + 1 SL * 1.5 * 10 = 15.0; capped < uncapped
    assert (eq_base - eq_sp) == pytest.approx(20.0, abs=1e-4)
    assert (eq_sp - eq_sl) == pytest.approx(15.0, abs=1e-4)
    assert eq_cap > eq_sp + 15.0


# ---------------------------------------------------------------------------
# 2. Data Containers, Closed-Bar Resampling, Windows & Duration Handling
# ---------------------------------------------------------------------------


def test_data_containers_resampling_and_validation_errors(tmp_path: Path) -> None:
    """All public DataInput shapes yield identical backtest equity; resampling is zero-lookahead."""
    df = _make_wave_df(32, base_price=120.0, trend=0.3, amp=6.0, period=12.0, with_aux=True)
    df_ohlcv = df.select(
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

    # Pandas DataFrame with DatetimeIndex
    pd_df = pd.DataFrame(
        {c: df_ohlcv[c].to_list() for c in ("open", "high", "low", "close", "volume")},
        index=pd.DatetimeIndex(df_ohlcv["timestamp"].to_list()),
    )
    # Parquet file, Parquet dir, CSV dir, Nautilus Bar list, ParquetDataCatalog, AdapterDataBundle
    pq_dir = tmp_path / "pq_dir"
    pq_dir.mkdir()
    pq_file = pq_dir / "BTC.parquet"
    df_ohlcv.write_parquet(pq_file)

    csv_dir = tmp_path / "csv_dir"
    csv_dir.mkdir()
    df_ohlcv.write_csv(csv_dir / "BTC.csv")

    inst = build_synthetic_instrument(
        alias="BTC",
        instrument_id=InstrumentId.from_str("BTC-PERP.BINANCE"),
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
        price_precision=4,
    )
    series = normalize_ohlcv_frame(df_ohlcv, timeframe="1h")
    naut_bars = series_to_nautilus_bars(series, instrument=inst, timeframe="1h")

    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    catalog.write_instruments([inst])
    catalog.write_bars(naut_bars)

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
        res = nt.run(
            strat,
            data=cast("Any", data_src),
            timeframe="1h",
            symbol=sym_arg,
            bar_timestamps=cast("Any", bt_align),
            settle_funding=False,
        )
        assert res.equity_curve().equals(ref.equity_curve())

    # ParquetDataCatalog window pushdown with bar_timestamps="open" and empty-window error
    open_cat_dir = tmp_path / "open_catalog"
    open_cat_dir.mkdir()
    open_cat = ParquetDataCatalog(str(open_cat_dir))
    open_cat.write_instruments([inst])
    open_cat.write_bars(
        series_to_nautilus_bars(
            normalize_ohlcv_frame(open_df, timeframe="1h", bar_timestamps="close"),
            instrument=inst,
            timeframe="1h",
        )
    )
    res_open_cat = nt.run(
        strat,
        data=open_cat,
        timeframe="1h",
        symbol="BTC",
        bar_timestamps="open",
        start="2025-01-01T01:00:00Z",
        end="2025-01-02T08:00:00Z",
        settle_funding=False,
    )
    assert res_open_cat.equity_curve().equals(ref.equity_curve())
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        nt.run(
            strat,
            data=catalog,
            timeframe="1h",
            symbol="BTC",
            start="2026-09-01",
            end="2026-09-02",
        )

    # ts_init causality: bar with ts_init > ts_event is aligned to max(ts_event, ts_init)
    t_init_0 = int(datetime(2026, 8, 5, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    df_init = pl.DataFrame(
        {
            "ts_event": [t_init_0, t_init_0 + 5 * _MIN_NS],
            "ts_init": [t_init_0 + 5 * _MIN_NS, t_init_0 + 10 * _MIN_NS],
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
    assert res_init.equity_curve()["ts_event"].to_list() == [t_init_0 + 5 * _MIN_NS]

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

    # Malformed data validation errors
    with pytest.raises(CompilationError, match="Duplicate timestamps"):
        normalize_ohlcv_frame(pl.concat([df_ohlcv, df_ohlcv.head(1)]), timeframe="1h")
    with pytest.raises(CompilationError, match="NaN"):
        normalize_ohlcv_frame(
            df_ohlcv.with_columns(pl.lit(math.nan).alias("close")), timeframe="1h"
        )
    with pytest.raises(CompilationError, match="negative"):
        normalize_ohlcv_frame(df_ohlcv.with_columns(pl.lit(-1.0).alias("volume")), timeframe="1h")
    with pytest.raises(CompilationError, match="empty"):
        normalize_ohlcv_frame(df_ohlcv.head(0), timeframe="1h")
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
    full_df = five_min_window_df
    htf_close = close.tf("15m")
    strat = (
        nt.Strategy("window_mtf")
        .long(enter=close > htf_close, exit=close < htf_close)
        .size(pct_equity=0.5)
        .watch(htf_c=htf_close, oi_v=oi)
    )
    res_win = nt.run(
        strat, data=full_df, timeframe="5m", symbol="BTC", start=start_arg, end=end_arg
    )
    res_ref = nt.run(
        strat,
        data=_filter_df_window(full_df, ref_start, ref_end),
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
    full_df = _make_wave_df(
        48,
        start_dt=datetime(2026, 8, 4, 0, 0, tzinfo=UTC),
        step=timedelta(hours=1),
        base_price=100.0,
    ).with_columns(
        pl.lit(0.5).alias("spread"),
        pl.lit(10.0).alias("bid_sz"),
        pl.lit(10.0).alias("ask_sz"),
    )
    inst_id = InstrumentId.from_str("BTC-PERP.BINANCE")
    full_ticks = synthesize_ticks_from_bars(
        full_df.with_columns(pl.col("timestamp").dt.epoch("ns").alias("ts_event")),
        inst_id,
        price_precision=2,
        size_precision=3,
    )
    day5_df = _filter_df_window(full_df, _DAY5_START, _DAY5_END)
    day5_ticks = synthesize_ticks_from_bars(
        day5_df.with_columns(pl.col("timestamp").dt.epoch("ns").alias("ts_event")),
        inst_id,
        price_precision=2,
        size_precision=3,
    )

    strat = (
        nt.Strategy("tick_window_slice")
        .long(
            enter=close > sma(3),
            exit=close < sma(3),
            order=nt.Order.limit(at=close - 0.5, post_only=True, expire="2b"),
        )
        .size(qty=1.0)
    )
    bundle_full = AdapterDataBundle(
        bars={"BTC": {"1h": full_df}},
        ticks={"BTC": full_ticks},
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    bundle_day5 = AdapterDataBundle(
        bars={"BTC": {"1h": day5_df}},
        ticks={"BTC": day5_ticks},
        venue_spec=PRESET_VENUES["BINANCE_PERP"],
    )
    res_sliced = nt.run(
        strat,
        data=bundle_full,
        timeframe="1h",
        start="2026-08-05",
        end="2026-08-05",
        settle_funding=False,
    )
    res_ref = nt.run(strat, data=bundle_day5, timeframe="1h", settle_funding=False)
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

    with pytest.raises(InvalidExprError, match="start"):
        nt.run(
            strat, data=btc_df, timeframe="5m", symbol="BTC", start="2026-08-06", end="2026-08-05"
        )
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        nt.run(
            strat, data=btc_df, timeframe="5m", symbol="BTC", start="2026-09-01", end="2026-09-02"
        )
    with pytest.raises(CompilationError, match="SOL"):
        nt.run(
            nt.Strategy("cs_empty").weights(close.cs.scale(1.0), every="1h"),
            data={"BTC": btc_df, "SOL": sol_sep_df},
            timeframe="5m",
            start="2026-08-05",
            end="2026-08-05",
        )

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

    with pytest.raises(CompilationError, match="DOGE"):
        nt.run(strat, data={"BTC": btc_df}, timeframe="5m", symbol="DOGE")
    with pytest.raises(InvalidExprError, match="symbols"):
        nt.run(strat, data=btc_df, timeframe="5m", symbols=cast("Any", "BTC"))
    with pytest.raises(InvalidExprError, match="empty"):
        nt.run(strat, data=btc_df, timeframe="5m", symbols=[])


def test_duration_parsing_and_backtest_anchoring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wall-clock duration parsing and start+dur, end+dur, offline trailing, adapter anchoring."""
    assert parse_wall_duration_ns("1d12h") == 36 * _HOUR_NS
    assert parse_wall_duration_ns("2w") == 14 * _DAY_NS
    assert parse_wall_duration_ns(timedelta(hours=6, minutes=30)) == 6 * _HOUR_NS + 30 * _MIN_NS
    for bad in ("", "0s", "-1d", "10b", "1d2d", timedelta(0), True):
        with pytest.raises(InvalidExprError):
            parse_wall_duration_ns(cast("Any", bad))

    df = _make_wave_df(96, start_dt=datetime(2026, 8, 1, 0, 0, tzinfo=UTC), step=timedelta(hours=1))
    strat = (
        nt.Strategy("dur_test")
        .long(enter=(close > sma(4)) & (close.tf("4h") > 0.0), exit=close < sma(4))
        .size(pct_equity=0.5)
    )

    with pytest.raises(InvalidExprError, match="Cannot specify all three"):
        nt.run(
            strat,
            data=df,
            timeframe="1h",
            symbol="BTC",
            start="2026-08-01",
            end="2026-08-04",
            duration="1d",
        )

    # start + duration == [start, start + duration]
    r_sd = nt.run(
        strat, data=df, timeframe="1h", symbol="BTC", start="2026-08-02T00:00:00Z", duration="1d12h"
    )
    r_sd_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-02T00:00:00Z",
        end="2026-08-03T12:00:00Z",
    )
    assert r_sd.equity_curve().equals(r_sd_ref.equity_curve())

    # end + duration == [end - duration, end]
    r_ed = nt.run(
        strat, data=df, timeframe="1h", symbol="BTC", end="2026-08-04T00:00:00Z", duration="24h"
    )
    r_ed_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-03T00:00:00Z",
        end="2026-08-04T00:00:00Z",
    )
    assert r_ed.equity_curve().equals(r_ed_ref.equity_curve())

    # Offline duration alone anchors to dataset max_ts (Aug 4 23:00)
    r_local = nt.run(strat, data=df, timeframe="1h", symbol="BTC", duration="24h")
    r_local_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-03T23:00:00Z",
        end="2026-08-04T23:00:00Z",
    )
    assert r_local.equity_curve().equals(r_local_ref.equity_curve())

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


# ---------------------------------------------------------------------------
# 3. Parameter Sweeps & Cross-Venue Adapter Deduplication / Tick Resolution
# ---------------------------------------------------------------------------


def test_parameter_sweep_serial_vs_multiprocess_filtering_best_and_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """nt.sweep produces identical results across 1 vs 2 workers, windows, closures, and errors."""
    df = _make_wave_df(60, base_price=100.0, trend=0.1, amp=8.0, period=18.0)

    def _where(p: Any) -> bool:
        return bool(p.fast_n < p.slow_n)

    gc.collect()
    seq = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_where,
        max_workers=1,
    )
    par = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_where,
        max_workers=2,
    )
    assert isinstance(seq, SweepResult)
    assert len(seq) == len(par) == 3

    seq_tbl = seq.to_polars(sort_by="total_return", descending=True)
    par_tbl = par.to_polars(sort_by="total_return", descending=True)
    np.testing.assert_allclose(
        seq_tbl["final_equity"].to_numpy(), par_tbl["final_equity"].to_numpy()
    )

    best_ret = seq.best(metric="total_return")
    assert best_ret.diagnose()["total_return"] == pytest.approx(
        float(seq_tbl.row(0, named=True)["total_return"])
    )
    best_dd = seq.best(metric="max_drawdown")
    assert best_dd.diagnose()["max_drawdown"] == pytest.approx(
        min(float(r.diagnose()["max_drawdown"]) for r in seq.results)
    )

    # Sweep with start/end matches pre-filtered data identically across every grid trial
    win_start = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)
    win_end = datetime(2025, 1, 3, 0, 0, tzinfo=UTC)
    sw_win = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_where,
        start=win_start,
        end=win_end,
        max_workers=1,
    )
    sw_prefiltered = nt.sweep(
        _sweep_momentum_template,
        data=_filter_df_window(df, win_start, win_end),
        timeframe="1h",
        capital=10_000.0,
        where=_where,
        max_workers=1,
    )
    np.testing.assert_allclose(
        sw_win.to_polars()["final_equity"].to_numpy(),
        sw_prefiltered.to_polars()["final_equity"].to_numpy(),
    )

    # Picklable TieredFeeModel runs in parallel without warning; closure falls back with warning
    picklable_fee = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}), major_rate=0.0005, other_rate=0.0015
    )
    par_tiered = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        symbol="BTC",
        capital=10_000.0,
        where=_where,
        max_workers=2,
        fee_model=picklable_fee,
    )
    seq_tiered = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        symbol="BTC",
        capital=10_000.0,
        where=_where,
        max_workers=1,
        fee_model=picklable_fee,
    )
    np.testing.assert_allclose(
        par_tiered.to_polars()["final_equity"].to_numpy(),
        seq_tiered.to_polars()["final_equity"].to_numpy(),
    )

    live_rate = 0.0030
    closure_model = TieredFeeModel.tiered(
        majors=frozenset(), rate_provider=lambda _c, _t: live_rate
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        closure_par = nt.sweep(
            _sweep_momentum_template,
            data=df,
            timeframe="1h",
            symbol="BTC",
            capital=10_000.0,
            where=_where,
            max_workers=2,
            fee_model=closure_model,
        )
    assert any("TieredFeeModel" in rec.message for rec in caplog.records)
    assert len(closure_par) == 3

    # Unpicklable Nautilus fill/fee models fall back cleanly to serial execution when max_workers=2
    fallback = nt.sweep(
        _sweep_momentum_template,
        data=df,
        timeframe="1h",
        capital=10_000.0,
        where=_where,
        max_workers=2,
        fill_model=DefaultFillModel(1.0, 0.0),
        fee_model=MakerTakerFeeModel(Decimal("0.0002"), Decimal("0.0004")),
    )
    assert len(fallback) == 3

    # Empty grid returns empty SweepResult; best() raises cleanly
    empty = nt.sweep(_sweep_momentum_template, data=df, timeframe="1h", where=lambda _: False)
    assert len(empty) == 0 and empty.to_polars().height == 0
    with pytest.raises(InvalidExprError, match="zero results"):
        empty.best()

    # Input validation
    with pytest.raises(InvalidExprError, match="StrategyTemplate"):
        nt.run(cast("Any", _sweep_momentum_template), data=df, timeframe="1h")
    with pytest.raises(InvalidExprError, match="StrategyTemplate"):
        nt.sweep(cast("Any", _sweep_momentum_template()), data=df, timeframe="1h")
    with pytest.raises(InvalidExprError, match="capital"):
        nt.sweep(_sweep_momentum_template, data=df, timeframe="1h", capital=cast("Any", True))
    with pytest.raises(InvalidExprError, match="max_workers"):
        nt.sweep(_sweep_momentum_template, data=df, timeframe="1h", max_workers=0)
    with pytest.raises(InvalidExprError, match="unknown column"):
        seq.to_polars(sort_by="no_such_col")
    with pytest.raises(InvalidExprError, match="Unknown sweep metric"):
        seq.best(metric="no_such_metric")
    with pytest.raises(InvalidExprError, match="start"):
        nt.sweep(
            _sweep_momentum_template,
            data=df,
            timeframe="1h",
            where=lambda _: False,
            start="2025-02-01",
            end="2025-01-01",
        )


def test_cross_venue_adapters_causal_reference_tick_resolution_and_sweep_dedup(
    tmp_path: Path,
) -> None:
    """Self-contained E2E across Hyperliquid + OxArchive + ParquetTradFi + per-trial dedup."""
    bars_dir = tmp_path / "bars_1m"
    deriv_dir = tmp_path / "deriv"
    tradfi_dir = tmp_path / "tradfi"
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

    res = nt.run(
        cme_lead_hl(), timeframe="3m", symbol="xyz:XYZ100", start="2026-06-02", end="2026-06-02"
    )
    # Causal backward alignment sees 2026-06-01 ratio (0.75), never future 2026-06-02 (1.00)
    assert float(res.watched()["vix_ratio"][0]) == pytest.approx(0.75)
    assert float(res.watched()["vix_ratio"][-1]) == pytest.approx(0.75)
    assert res.trades().height >= 1
    assert set(res.trades()["instrument_id"].to_list()) == {"xyz:XYZ100-USD-PERP.HYPERLIQUID"}

    # Tick-resolution strategy via post_only limit order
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
    res_tick = nt.run(
        tick_strat, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-02", end="2026-06-02"
    )
    tick_diag = res_tick.diagnose()
    assert tick_diag["strategy_name"] == "cme_tick"
    assert tick_diag["trade_count"] >= 1
    assert res_tick.trades().height == tick_diag["trade_count"]
    assert math.isfinite(res_tick.final_equity) and res_tick.final_equity > 0.0

    # Sweep auto-loads via adapters: vix_cap=0.70 blocks trades, 0.80 executes trades for all fast_n
    sw = nt.sweep(
        cme_lead_hl,
        timeframe="3m",
        symbol="xyz:XYZ100",
        start="2026-06-02",
        end="2026-06-02",
        max_workers=1,
    )
    by_params = {
        (int(r["fast_n"]), float(r["vix_cap"])): int(r["trade_count"])
        for r in sw.to_polars().iter_rows(named=True)
    }
    assert len(by_params) == 4
    for fast_n in (3, 5):
        assert by_params[(fast_n, 0.70)] == 0
        assert by_params[(fast_n, 0.80)] >= 1

    # Per-trial fresh adapter instances with identical state are deduplicated to 1 load per sweep
    spy_df = pl.DataFrame(
        {
            "timestamp": [datetime(2026, 8, 4, 20, 0, tzinfo=UTC)],
            "open": [500.0],
            "high": [505.0],
            "low": [495.0],
            "close": [502.0],
            "volume": [1_000.0],
        }
    )
    load_calls: list[tuple[str | None, str | None]] = []

    class _CountingRefAdapter(_RecordingAdapter):
        def load_backtest(
            self,
            plan: object | None,
            *,
            timeframe: str,
            symbols: object = None,
            start: str | None = None,
            end: str | None = None,
        ) -> AdapterDataBundle:
            load_calls.append((start, end))
            return super().load_backtest(
                plan, timeframe=timeframe, symbols=symbols, start=start, end=end
            )

    @nt.strategy
    def per_trial_tmpl(fast: Annotated[int, nt.Range(2, 6, 2)] = 2) -> nt.Strategy:
        return (
            nt.Strategy("per_trial")
            .use(
                _CountingRefAdapter(
                    {"SPY": {"1d": spy_df.clone()}},
                    tradeable=False,
                    reference_symbols=frozenset({"SPY"}),
                    label="spy_ref",
                )
            )
            .long(enter=(close > sma(fast)) & (close.on("SPY") > 500.0), exit=close < sma(fast))
            .size(pct_equity=0.5)
        )

    btc_5m = _make_5m_window_df()
    sw_dedup = nt.sweep(
        per_trial_tmpl,
        data=btc_5m,
        timeframe="5m",
        symbol="BTC",
        start="2026-08-05",
        end="2026-08-05",
        max_workers=1,
    )
    assert len(sw_dedup) == 3
    assert load_calls == [("2026-08-05", "2026-08-05")]


# ---------------------------------------------------------------------------
# 4. Mode B Portfolio: Cross-Sectional, Neutralize, Drift, ffill_limit & Stale Policy
# ---------------------------------------------------------------------------


def test_mode_b_cross_sectional_universe_neutralize_and_stat_arb() -> None:
    """Mode B universe masking, factor neutralization, and multi-leg stat-arb rebalancing."""
    data = {
        "BTCUSDT": _make_wave_df(
            120, base_price=100.0, amp=10.0, period=28.0, phase=0.0, with_aux=True
        ),
        "ETHUSDT": _make_wave_df(
            120, base_price=80.0, amp=9.0, period=28.0, phase=1.2, with_aux=True
        ),
        "SOLUSDT": _make_wave_df(
            120, base_price=60.0, amp=8.0, period=28.0, phase=2.4, with_aux=True
        ),
        "AVAXUSDT": _make_wave_df(
            120, base_price=50.0, amp=7.0, period=28.0, phase=3.6, with_aux=True
        ),
        "ILLIQUSDT": _make_wave_df(
            120, base_price=20.0, amp=5.0, period=28.0, vol_level=1.0, phase=4.8, with_aux=True
        ),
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
    assert res_cs.diagnose()["rebalances"] >= 1 and res_cs.trades().height >= 2
    assert "ILLIQUSDT-PERP.BINANCE" not in set(res_cs.trades()["instrument_id"].to_list())

    # 2. Factor neutralization with sub-universe where= maintains exact dot(w, fac) == 0
    w_neu = close.ret(3).cs.neutralize(oi, gross=1.0, max_abs=0.35, where=volume > 100.0)
    neu_strat = nt.Strategy("cs_neu").weights(w_neu, drift=0.02).watch(w=w_neu, fac=oi)
    res_neu = nt.run(neu_strat, data=data, timeframe="1h", capital=100_000.0)
    watched = res_neu.watched()
    last_ts = watched["ts_event"].max()
    last_rows = watched.filter(pl.col("ts_event") == last_ts).to_dicts()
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
    # 1. Inspect metadata propagation + static missing required_streams check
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

    # 2. Hybrid drift + rel_drift and always_close_zero=True vs False
    flat_df = pl.DataFrame(
        {
            "timestamp": [_T0_DT + timedelta(hours=h) for h in range(5)],
            "open": [100.0] * 5,
            "high": [100.0] * 5,
            "low": [100.0] * 5,
            "close": [100.0] * 5,
            "volume": [100.0] * 5,
        }
    )
    # Step 0: 0.50; Step 1: 0.54 (suppressed by rel_drift=0.20); Step 2: 0.65;
    # Step 3: 0.01; Step 4: 0.00 (delta 0.01 < drift 0.02 -> closes iff always_close_zero=True)
    sched = [{"BTC": 0.50}, {"BTC": 0.54}, {"BTC": 0.65}, {"BTC": 0.01}, {"BTC": 0.00}]
    res_close = nt.run(
        nt.Strategy("hybrid_close").weights(
            model=_StatefulTestSleeve(sched), drift=0.02, rel_drift=0.20, always_close_zero=True
        ),
        data={"BTC": flat_df},
        timeframe="1h",
        fees=Fees(0.0, 0.0),
    )
    res_keep = nt.run(
        nt.Strategy("hybrid_keep").weights(
            model=_StatefulTestSleeve(sched), drift=0.02, rel_drift=0.20, always_close_zero=False
        ),
        data={"BTC": flat_df},
        timeframe="1h",
        fees=Fees(0.0, 0.0),
    )
    assert res_close.diagnose()["rebalances"] == 4
    assert res_close.trades()["is_closed"].to_list() == [True]
    assert res_keep.diagnose()["rebalances"] == 3
    assert res_keep.trades()["is_closed"].to_list() == [False]

    # 3. Regression: large 6-decimal position closes cleanly into 2 separate closed round-trips
    meme_prices = [0.014165, 0.014150, 0.014150, 0.014150, 0.014165, 0.014150]
    meme_df = pl.DataFrame(
        {
            "timestamp": [_T0_DT + timedelta(hours=i) for i in range(len(meme_prices))],
            "open": meme_prices,
            "high": meme_prices,
            "low": meme_prices,
            "close": meme_prices,
            "volume": [1_000.0] * len(meme_prices),
        }
    )
    meme_strat = nt.Strategy("meme_no_dust").weights(
        nt.when(close > 0.014160, -0.1).otherwise(0.0),
        every="1h",
        drift=0.0,
        always_close_zero=True,
    )
    res_meme = nt.run(
        meme_strat,
        data=meme_df,
        timeframe="1h",
        symbol="MEME",
        capital=100_000.0,
        fees=Fees(0.0, 0.0),
    )
    trades_meme = res_meme.trades()
    assert trades_meme.height == 2
    assert trades_meme["is_closed"].to_list() == [True, True]


def test_mode_b_ffill_limit_duration_bar_state_and_stale_position_policy() -> None:
    """Duration ffill_limit matches int, stale_bars/active_age track gaps, hold prevents churn."""
    assert nt.resolve_ffill_limit("1h", "5s") == 720
    assert nt.resolve_ffill_limit("90s", "1m") == 2
    for bad in (-1, True, "0s", "10b"):
        with pytest.raises(InvalidExprError, match="ffill_limit"):
            nt.resolve_ffill_limit(cast("Any", bad), "1h")

    # 1. stale_bars() & active_age() + duration ffill_limit parity
    ts_all = [_T0_DT + timedelta(hours=i + 1) for i in range(10)]
    ts_alt = [ts_all[i] for i in range(10) if i not in (3, 4, 5, 6)]
    df_btc = pl.DataFrame(
        {
            "timestamp": ts_all,
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.0] * 10,
            "volume": [10.0] * 10,
        }
    )
    df_alt = pl.DataFrame(
        {
            "timestamp": ts_alt,
            "open": [50.0] * len(ts_alt),
            "high": [51.0] * len(ts_alt),
            "low": [49.0] * len(ts_alt),
            "close": [50.0] * len(ts_alt),
            "volume": [10.0] * len(ts_alt),
        }
    )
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

    # 2. stale_position="hold" prevents mid-hold churn across gaps while blocking stale entries
    ts_5s = [_T0_DT + timedelta(seconds=5 * i) for i in range(20)]

    def _df_at(indices: Sequence[int], px: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": [ts_5s[i] for i in indices],
                "open": [px] * len(indices),
                "high": [px] * len(indices),
                "low": [px] * len(indices),
                "close": [px] * len(indices),
                "volume": [10.0] * len(indices),
            }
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

    res_flat = nt.run(
        nt.Strategy("fogo_flatten").weights(model=_StatefulTestSleeve(schedule), drift=0.01),
        data=sparse_data,
        timeframe="5s",
        ffill_limit="15s",
        stale_position="flatten",
        fees=Fees(0.0, 0.0),
    )
    model_hold = _StatefulTestSleeve(schedule)
    res_hold = nt.run(
        nt.Strategy("fogo_hold").weights(model=model_hold, drift=0.01),
        data=sparse_data,
        timeframe="5s",
        ffill_limit="15s",
        stale_position="hold",
        fees=Fees(0.0, 0.0),
    )
    fogo_trades_flat = res_flat.trades().filter(pl.col("instrument_id").str.contains("FOGO"))
    fogo_trades_hold = res_hold.trades().filter(pl.col("instrument_id").str.contains("FOGO"))
    quiet_trades_hold = res_hold.trades().filter(pl.col("instrument_id").str.contains("QUIET"))
    # Flatten churns FOGO into multiple round-trips; hold keeps a single clean round-trip
    assert fogo_trades_flat.height >= 3
    assert fogo_trades_hold.height == 1 and fogo_trades_hold["is_closed"].to_list() == [True]
    assert quiet_trades_hold.height == 0
    for stale_step in (4, 5, 10, 11):
        assert model_hold.contexts[stale_step].active_mask["FOGO"] is False


# ---------------------------------------------------------------------------
# 5. Portfolio Composition: CausalBarRollup, CompositePortfolioModel & Allocator
# ---------------------------------------------------------------------------


def test_causal_bar_rollup_ohlcv_ffill_gap_flush_and_json_checkpoint() -> None:
    """CausalBarRollup aggregates OHLCV/aux, ignores ffill volume, gap-flushes, and checkpoints."""
    rollup = CausalBarRollup("1h", base_timeframe="1m", sum_streams=("custom_flow",))
    for m in range(1, 61):
        ts = _T0_NS + m * _MIN_NS
        snap = (
            BarSnapshot(100.0 + m, 102.0 + m, 99.0 + m, 101.0 + m, 5.0, is_ffilled=False)
            if 11 <= m <= 20
            else BarSnapshot(90.0, 90.0, 90.0, 90.0, 999.0, is_ffilled=True)
        )
        stale_snap = BarSnapshot(50.0, 50.0, 50.0, 50.0, 777.0, is_ffilled=True)
        out = rollup.ingest(
            ts,
            {"MIXED": snap, "STALE": stale_snap},
            {
                "MIXED": {
                    "custom_flow": 2.0,
                    "oi": 1_000.0 + m if m != 60 else math.nan,
                }
            },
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

    # Gap-flush across skipped :00:00 boundary (19:59:55 -> 20:00:05) + checkpoint parity
    sec5 = 5 * 1_000_000_000
    h19, h20, h22 = _T0_NS + 19 * _HOUR_NS, _T0_NS + 20 * _HOUR_NS, _T0_NS + 22 * _HOUR_NS
    ref_r = CausalBarRollup("1h", base_timeframe="5s")
    ckpt_r = CausalBarRollup("1h", base_timeframe="5s")
    for r in (ref_r, ckpt_r):
        assert r.ingest(h19 + sec5, {"BTC": BarSnapshot(100.0, 105.0, 99.0, 102.0, 10.0)}) is None
        assert r.ingest(h20 - sec5, {"BTC": BarSnapshot(102.0, 104.0, 101.0, 103.0, 5.0)}) is None

    saved = json.dumps(ckpt_r.save_state(), allow_nan=False)
    restored = CausalBarRollup("1h", base_timeframe="5s")
    restored.load_state(json.loads(saved))

    tick_gap = (h20 + sec5, {"BTC": BarSnapshot(200.0, 210.0, 195.0, 205.0, 50.0)})
    flushed_ref = ref_r.ingest(*tick_gap)
    flushed_res = restored.ingest(*tick_gap)
    assert flushed_ref is not None and flushed_res == flushed_ref
    assert ref_r.last_flushed_ts == h20
    assert flushed_ref[0]["BTC"] == BarSnapshot(100.0, 105.0, 99.0, 103.0, 15.0, is_ffilled=False)
    # Late tick <= last_flushed_ts ignored; multi-bucket jump onto exact boundary emits 2 buckets
    assert ref_r.ingest(h20, {"BTC": BarSnapshot(1.0, 1.0, 1.0, 1.0, 1.0)}) is None
    emitted_two = ref_r.ingest_all(h22, {"BTC": BarSnapshot(250.0, 255.0, 248.0, 252.0, 20.0)})
    assert [ts for ts, _, _ in emitted_two] == [h20 + _HOUR_NS, h22]
    # flush_pending flushes once when before_ts >= bucket_end
    assert ref_r.ingest(h22 + sec5, {"BTC": BarSnapshot(260.0, 261.0, 259.0, 260.5, 4.0)}) is None
    assert ref_r.flush_pending(h22 + _HOUR_NS - 1) is None
    pend = ref_r.flush_pending(h22 + _HOUR_NS)
    assert pend is not None and pend[0] == h22 + _HOUR_NS


def test_composite_portfolio_mixed_tf_backtest_caps_and_pause() -> None:
    """Mixed-TF CompositePortfolioModel enforces caps, exclusions, and exit-only pause."""
    # 1. Mixed-TF (1m + 1h) desk end-to-end via nt.run()
    n_bars = 121  # 00:00..02:00 UTC -> 3 exact hourly boundaries
    ts_ms = [(_T0_NS + i * _MIN_NS) // 1_000_000 for i in range(n_bars)]
    df_btc = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [100.0 + 0.01 * i for i in range(n_bars)],
            "high": [100.5 + 0.01 * i for i in range(n_bars)],
            "low": [99.5 + 0.01 * i for i in range(n_bars)],
            "close": [100.0 + 0.01 * i for i in range(n_bars)],
            "volume": [10.0] * n_bars,
            "oi": [1_000.0 + i for i in range(n_bars)],
        }
    )
    df_alt = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [20.0 + 0.01 * i for i in range(n_bars)],
            "high": [20.2 + 0.01 * i for i in range(n_bars)],
            "low": [19.8 + 0.01 * i for i in range(n_bars)],
            "close": [20.0 + 0.01 * i for i in range(n_bars)],
            "volume": [25.0] * n_bars,
            "liq_buy_usd": [100.0] * n_bars,
        }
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
    assert math.isfinite(res_desk.final_equity) and res_desk.final_equity > 0.0
    assert bounce.bar_count == 121
    assert squeeze.bar_count == 3 and listing.bar_count == 3
    assert squeeze.bar_events[1][1]["ALT"].volume == pytest.approx(60 * 25.0)
    assert len(squeeze.contexts[1].bar_history["ALT"]) == 2
    # BTC nets to +0.10 + 0.15 - 0.05 = +0.20; ALT shorts (-0.30) cap to -0.20
    assert bounce.contexts[-1].actual_weights["BTC"] == pytest.approx(0.20, abs=0.02)
    assert bounce.contexts[-1].actual_weights["ALT"] == pytest.approx(-0.20, abs=0.02)

    # 2. Exit-only pause gate blocks increases/opens, permits reductions, and persists state
    pause_sleeve = _StatefulTestSleeve(
        [
            {"BTC": 0.30, "ETH": 0.0},
            {"BTC": 0.50, "ETH": 0.25},  # paused: BTC stays capped at 0.30, flat ETH stays 0.0
            {"BTC": 0.10, "ETH": -0.20},  # paused: BTC reduces to 0.10, flat ETH stays 0.0
            {"BTC": -0.10, "ETH": 0.0},  # paused: sign flip clamps to 0.0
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

    # 3. Per-sleeve exclude_symbols isolation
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
    n_days = 9
    n_h = n_days * 24
    ts_h = [_T0_DT + timedelta(hours=i + 1) for i in range(n_h)]
    idx = np.arange(n_h, dtype=np.float64)
    alloc_data = {
        "BTC": pl.DataFrame(
            {
                "timestamp": ts_h,
                "open": 100.0 * np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx),
                "high": 101.0 * np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx),
                "low": 99.0 * np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx),
                "close": 100.0 * np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx),
                "volume": np.full(n_h, 500.0),
            }
        ),
        "ETH": pl.DataFrame(
            {
                "timestamp": ts_h,
                "open": 50.0 * np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx),
                "high": 50.5 * np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx),
                "low": 49.5 * np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx),
                "close": 50.0 * np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx),
                "volume": np.full(n_h, 500.0),
            }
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
    zero_fees = Fees(0.0, 0.0)
    # 1. 1m continuous funding over 3h: guard fires on 00:30 (idx 29), exits on 02:30 (idx 149)
    # -> settles exactly 2 hours (01:00, 02:00) = -2.0 while watched nt.funding stays 0.01 on :30
    ts_1m = [datetime(2026, 8, 1, 0, 0, tzinfo=UTC) + timedelta(minutes=i + 1) for i in range(180)]
    df_1m = pl.DataFrame(
        {
            "timestamp": ts_1m,
            "open": [100.0] * 180,
            "high": [101.0] * 180,
            "low": [99.0] * 180,
            "close": [100.0] * 180,
            "volume": [100.0] * 180,
            "funding": [0.01] * 180,
            "enter_30": [1.0 if i == 29 else 0.0 for i in range(180)],
            "exit_30": [1.0 if i == 149 else 0.0 for i in range(180)],
        }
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
    res_g = nt.run(
        guarded,
        data=df_1m,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_g.metrics["total_funding_pnl"] == pytest.approx(-2.0, abs=1e-6)
    assert res_g.final_equity == pytest.approx(998.0, abs=1e-6)
    assert float(res_g.watched()["fr"][29]) == pytest.approx(0.01)

    # 2. Missing 02:00 1m candle still settles all 3 hours via causal 02:01 fallback (-3.0)
    df_gap = df_1m.filter(pl.col("timestamp") != datetime(2026, 8, 1, 2, 0, tzinfo=UTC))
    hold_l = nt.Strategy("gap_hold").long(enter=close > 0.0).size(qty=1.0)
    res_gap = nt.run(
        hold_l,
        data=df_gap,
        timeframe="1m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
    )
    assert res_gap.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)

    # 3. 5m with distinct mark_px at :00 boundaries overrides close: -(110+120+130)*0.01 = -3.60
    ts_5m = [
        datetime(2026, 8, 1, 0, 0, tzinfo=UTC) + timedelta(minutes=5 * (i + 1)) for i in range(36)
    ]
    marks = [
        110.0 if i == 11 else (120.0 if i == 23 else (130.0 if i == 35 else 100.0))
        for i in range(36)
    ]
    df_5m = pl.DataFrame(
        {
            "timestamp": ts_5m,
            "open": [100.0] * 36,
            "high": [101.0] * 36,
            "low": [99.0] * 36,
            "close": [100.0] * 36,
            "volume": [100.0] * 36,
            "funding": [0.01] * 36,
            "mark_px": marks,
        }
    )
    res_5m = nt.run(
        hold_l,
        data=df_5m,
        timeframe="5m",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
    )
    assert res_5m.metrics["total_funding_pnl"] == pytest.approx(-3.60, abs=1e-6)

    # 4. Spot venues never settle perpetual funding
    res_spot = nt.run(
        hold_l,
        data=df_5m,
        timeframe="5m",
        symbol="BTCUSDT",
        venue="BINANCE_SPOT",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_spot.metrics["total_funding_pnl"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Multi-Month Reports & Zero-Trade Fallback
# ---------------------------------------------------------------------------


def test_multi_month_and_zero_trade_reports(tmp_path: Path) -> None:
    """Verify multi-month breakdown and zero-trade tearsheet/summary rendering."""
    # 1. Multi-month backtest produces accurate monthly breakdown
    daily_df = _make_wave_df(
        75,
        start_dt=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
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
    res_mm = nt.run(strat, data=daily_df, timeframe="1d", symbol="BTC", capital=10_000.0)
    monthly = res_mm.monthly()
    assert monthly["month"].to_list() == ["2025-01", "2025-02", "2025-03"]
    assert monthly["trade_count"].sum() >= 1

    # 2. Zero-trade backtest still renders summary, monthly, and tearsheet cleanly
    never_strat = nt.Strategy("zero_trade").long(enter=close < 0.0, exit=False).size(qty=1.0)
    res_zero = nt.run(never_strat, data=daily_df.head(10), timeframe="1d", symbol="BTC")
    assert res_zero.trades().height == 0
    assert res_zero.final_equity == pytest.approx(res_zero.initial_capital)
    assert "zero_trade" in res_zero.summary()
    zero_html = res_zero.tearsheet(tmp_path / "zero_tearsheet.html")
    assert zero_html.is_file() and zero_html.stat().st_size > 1_000
