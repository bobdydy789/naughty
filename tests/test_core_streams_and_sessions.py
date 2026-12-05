"""Comprehensive unit & integration tests for naughty v2 Core upgrades.

Covers:
1. Pluggable auxiliary stream registry (nt.stream, standard leaves, CSE, NaN gating, HTF resample).
2. Complete Rust-backed & streaming TA suite (ddof, median, sum, ewma, rma/wma/dema/hma/kama/vwma,
   atr variants, bbands ma/ddof/middle/pct_b, keltner, donchian).
3. DST-aware SessionClockExpr (nt.in_session) & .session_flatten().
4. Mode A fixed qty, negative maker rebates, Hyperliquid presets, dynamic TP, 2-leg scale_out.
5. Static capability inspection (.use, .resolution, required_streams, reference_symbols, errors),
   cross-venue causal backward-asof alignment (TradFi -> HL), and adapter-driven nt.run / nt.sweep.
6. Nautilus native PortfolioAnalyzer stats(), monthly(), and Plotly tearsheet().
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.expr import BarField, CompilationError, InvalidExprError, StreamField
from naughty.runner import PRESET_VENUES, Fees, resolve_venue_spec
from naughty.strategy import StrategyPlan
from naughty.streams import (
    AdapterCapabilities,
    AdapterDataBundle,
    AuxStreamUpdate,
    ResolutionLiteral,
)
from naughty.ta import StreamingBBands, StreamingEwma, StreamingRollingStats

_NY = ZoneInfo("America/New_York")


def _make_bar_df(
    start_dt: datetime,
    n_bars: int,
    step_minutes: int = 3,
    *,
    base_price: float = 100.0,
    prices: Sequence[float] | None = None,
    aux_cols: dict[str, Sequence[float]] | None = None,
) -> pl.DataFrame:
    ts_list = [
        int((start_dt + timedelta(minutes=step_minutes * (i + 1))).timestamp() * 1_000_000_000)
        for i in range(n_bars)
    ]
    closes = (
        [float(p) for p in prices]
        if prices is not None
        else [base_price + 0.5 * math.sin(i * 0.4) + 0.1 * i for i in range(n_bars)]
    )
    opens = [closes[0], *closes[:-1]]
    highs = [max(o, c) + 0.5 for o, c in zip(opens, closes, strict=True)]
    lows = [min(o, c) - 0.5 for o, c in zip(opens, closes, strict=True)]
    vols = [10.0 + float(i % 5) for i in range(n_bars)]
    data: dict[str, Any] = {
        "ts_event": pl.Series("ts_event", ts_list, dtype=pl.Int64),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    }
    if aux_cols:
        for k, vals in aux_cols.items():
            data[k] = [float(v) for v in vals]
    return pl.DataFrame(data)


# --- 1. Pluggable Auxiliary Stream Registry & NaN Gating ---


def test_stream_registry_and_ast_scoping() -> None:
    assert nt.stream("close").structural_eq(nt.close)
    assert isinstance(nt.stream("close"), BarField)
    assert isinstance(nt.oi, StreamField)
    assert nt.stream("oi").structural_eq(nt.oi)

    custom = nt.stream("custom_gamma")
    assert custom.required_streams() == frozenset({"custom_gamma"})
    assert custom["xyz:XYZ100"].referenced_symbols() == frozenset({"xyz:XYZ100"})
    assert custom["xyz:XYZ100"].structural_eq(custom.on("xyz:XYZ100"))

    # Standard leaves all exist and carry exact stream names
    for name in (
        "oi",
        "premium",
        "funding",
        "oracle_px",
        "mark_px",
        "spread",
        "buy_vol",
        "sell_vol",
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        "liq_buy_usd",
        "liq_sell_usd",
    ):
        leaf = getattr(nt, name)
        assert isinstance(leaf, StreamField)
        assert leaf.name == name
        assert leaf.required_streams() == frozenset({name})

    # Supports .lag, .tf, .cs, scoped CSE
    expr_a = (nt.oi - nt.oi.lag(2)) / nt.l1_depth_usd.median(5)
    expr_b = (nt.stream("oi") - nt.stream("oi").lag(2)) / nt.stream("l1_depth_usd").median(5)
    assert expr_a.structural_eq(expr_b)
    assert expr_a.required_streams() == frozenset({"oi", "l1_depth_usd"})

    strat = (
        nt.Strategy("aux_cse")
        .long(enter=nt.all_of(expr_a > 0.0, nt.premium.tf("15m") > 0.0), exit=expr_b < 0.0)
        .size(pct_equity=0.1)
    )
    plan = strat.inspect(timeframe="3m")
    assert plan.required_streams == frozenset({"oi", "l1_depth_usd", "premium"})
    assert plan.timeframes == ("3m", "15m")


def test_aux_streams_nan_gating_and_htf_resampling() -> None:
    start = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    n = 30
    oi_vals = [math.nan, math.nan, *[1000.0 + 10.0 * i for i in range(n - 2)]]
    buy_vals = [float(i + 1) for i in range(n)]
    l1_vals = [120_000.0 + 1_000.0 * (i % 5) for i in range(n)]

    df = _make_bar_df(
        start,
        n,
        step_minutes=3,
        aux_cols={"oi": oi_vals, "buy_vol": buy_vals, "l1_depth_usd": l1_vals},
    )

    strat = (
        nt.Strategy("aux_backtest")
        .long(
            enter=nt.all_of(nt.oi > 1050.0, nt.l1_depth_usd.median(5) >= 100_000.0),
            exit=nt.oi < 0.0,
        )
        .size(pct_equity=0.1)
        .watch(
            oi_val=nt.oi,
            oi_diff=nt.oi - nt.oi.lag(1),
            med_l1=nt.l1_depth_usd.median(5),
            bv_15m=nt.buy_vol.tf("15m"),
            oi_15m=nt.oi.tf("15m"),
        )
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="BTCUSDT")
    w = res.watched()
    assert w.height == n
    # First 2 bars have NaN oi -> oi_val is NaN, then becomes finite cleanly without poisoning
    assert math.isnan(float(w["oi_val"][0]))
    assert math.isnan(float(w["oi_val"][1]))
    assert float(w["oi_val"][2]) == pytest.approx(1000.0)
    assert float(w["oi_diff"][3]) == pytest.approx(10.0)
    # 15m buy_vol is SUM of 5 consecutive 3m bars: bars 0..4 => 1+2+3+4+5 = 15.0
    assert float(w["bv_15m"][4]) == pytest.approx(15.0)
    # 15m oi is LAST valid value in bucket 0..4 => bar 4 oi_vals[4] = 1020.0
    assert float(w["oi_15m"][4]) == pytest.approx(1020.0)
    assert res.diagnose()["trade_count"] >= 1


def test_live_aux_push_and_on_data_hook() -> None:
    strat = (
        nt.Strategy("live_aux")
        .long(enter=nt.oi > 500.0, exit=nt.oi < 100.0)
        .size(pct_equity=0.1)
    )
    compiled = nt.compile_strategy(strat, instruments=["BTCUSDT.BINANCE"], timeframe="1m")
    compiled.naughty_set_aux("BTCUSDT", {"oi": 750.0}, timeframe="1m")
    compiled.on_data(AuxStreamUpdate(symbol="BTCUSDT", ts_event=123, values={"oi": 800.0}))
    assert compiled._live_aux_by_tf_sym[(None, 0)][5] == pytest.approx(800.0)


# --- 2. Complete Rust-Backed & Streaming TA Suite ---


def test_ta_ddof_median_sum_ewma_streaming_exactness() -> None:
    vals = [10.0, 12.0, 15.0, 11.0, 20.0, 18.0, 14.0, 22.0]

    # std ddof=0 vs ddof=1
    s0 = StreamingRollingStats("std", 4, ddof=0)
    s1 = StreamingRollingStats("std", 4, ddof=1)
    med_even = StreamingRollingStats("median", 4)
    med_odd = StreamingRollingStats("median", 5)
    rsum = StreamingRollingStats("sum", 4)
    bb0 = StreamingBBands(4, 2.0, ddof=0)
    bb1 = StreamingBBands(4, 2.0, ddof=1)
    ew = StreamingEwma(alpha=0.25, min_periods=2)

    ew_ref = math.nan
    for idx, v in enumerate(vals):
        o0 = s0.update(v)
        o1 = s1.update(v)
        me = med_even.update(v)
        mo = med_odd.update(v)
        rs = rsum.update(v)
        u0, m0, _l0, _ = bb0.update(v)
        _u1, _m1, l1, _ = bb1.update(v)
        ew_out = ew.update(v)
        ew_ref = v if idx == 0 else (0.25 * v + 0.75 * ew_ref)

        if idx >= 1:
            assert ew_out == pytest.approx(ew_ref)
        else:
            assert math.isnan(ew_out)

        if idx >= 3:
            win = np.array(vals[idx - 3 : idx + 1], dtype=np.float64)
            assert o0 == pytest.approx(float(np.std(win, ddof=0)))
            assert o1 == pytest.approx(float(np.std(win, ddof=1)))
            assert me == pytest.approx(float(np.median(win)))
            assert rs == pytest.approx(float(np.sum(win)))
            assert m0 == pytest.approx(float(np.mean(win)))
            assert u0 == pytest.approx(float(np.mean(win)) + 2.0 * float(np.std(win, ddof=0)))
            assert l1 == pytest.approx(float(np.mean(win)) - 2.0 * float(np.std(win, ddof=1)))
        if idx >= 4:
            win5 = np.array(vals[idx - 4 : idx + 1], dtype=np.float64)
            assert mo == pytest.approx(float(np.median(win5)))


def test_complete_ta_suite_in_backtest() -> None:
    start = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
    df = _make_bar_df(start, 60, step_minutes=5)

    bb0 = nt.ta.bbands(10, 2.0, ddof=0)
    bb1 = nt.close.bbands(10, 2.0, ddof=1, ma="ema")
    kc_rust = nt.ta.keltner(10, 1.5)
    kc_split = nt.ta.keltner(10, 1.5, atr_period=5)
    dc = nt.ta.donchian(10)

    strat = (
        nt.Strategy("full_ta_v2")
        .long(
            enter=nt.all_of(
                nt.close.rma(5) > 0.0,
                nt.close.wma(5) > 0.0,
                nt.close.dema(5) > 0.0,
                nt.close.hma(5) > 0.0,
                nt.close.kama(5, 2, 10) > 0.0,
                nt.close.vwma(5) > 0.0,
                nt.close.ewma(span=5) > 0.0,
                nt.ta.ewma(nt.close, halflife=3.0) > 0.0,
                nt.ta.ewma(nt.close, com=2.0) > 0.0,
                nt.ta.atr(5, method="wilder") > 0.0,
                nt.ta.sma_atr(5) > 0.0,
                nt.ta.atr(5, method="ema") > 0.0,
                bb0.upper > bb0.middle,
                bb1.pct_b > -10.0,
                kc_rust.upper > kc_rust.lower,
                kc_split.upper > kc_split.lower,
                dc.upper >= dc.middle,
                nt.close.median(5) > 0.0,
                nt.volume.sum(5) > 0.0,
                nt.close.std(5, ddof=0) >= 0.0,
            ),
            exit=nt.close < 0.0,
        )
        .size(pct_equity=0.1)
        .watch(
            bb0_u=bb0.upper,
            bb1_u=bb1.upper,
            sma_atr5=nt.ta.sma_atr(5),
            hma5=nt.ta.hma(5),
            vwma5=nt.ta.vwma(5),
            dc_mid=dc.middle,
            kc_mid=kc_rust.middle,
        )
    )
    res = nt.run(strat, data=df, timeframe="5m", symbol="ETHUSDT")
    w = res.watched()
    last = w.tail(1)
    assert math.isfinite(float(last["bb0_u"][0]))
    assert math.isfinite(float(last["bb1_u"][0]))
    assert float(last["bb0_u"][0]) != pytest.approx(float(last["bb1_u"][0]))
    assert math.isfinite(float(last["sma_atr5"][0]))
    assert math.isfinite(float(last["hma5"][0]))
    assert math.isfinite(float(last["vwma5"][0]))
    assert math.isfinite(float(last["dc_mid"][0]))
    assert math.isfinite(float(last["kc_mid"][0]))


# --- 3. DST-Aware Session Clock & Session Flatten ---


def test_in_session_dst_aware_clock() -> None:
    clk = nt.in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=("16:00-17:00", ("02:00", "05:00")),
        sunday_start="18:00",
        skip_half_hour=True,
    )
    tf_ns = 3 * 60 * 1_000_000_000

    def _ts_ny(y: int, mo: int, d: int, h: int, mi: int) -> int:
        return int(datetime(y, mo, d, h, mi, tzinfo=_NY).astimezone(UTC).timestamp() * 1e9)

    # Winter EST (Jan 2026, UTC-5):
    # Mon 17:03 close (opens 17:00 -> half-hour!) => False due to skip_half_hour
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 17, 3), tf_ns)
    # Mon 17:06 close (opens 17:03) => True
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 17, 6), tf_ns)
    # Mon 16:36 close => False (outside window & in exclude)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 16, 36), tf_ns)
    # Sun 17:36 close => False (sunday_start=18:00)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 4, 17, 36), tf_ns)
    # Sun 18:06 close => True
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 4, 18, 6), tf_ns)
    # Tue 02:36 close => False (exclude 02:00-05:00)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 2, 36), tf_ns)
    # Tue 05:06 close => True
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 5, 6), tf_ns)
    # Tue 09:24 close => True; 09:27 close => False
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 9, 24), tf_ns)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 9, 27), tf_ns)

    # Summer EDT (Jul 2026, UTC-4): verify DST shift automatically honored
    # 09:24 EDT == 13:24 UTC (whereas 09:24 EST == 14:24 UTC)
    jul_0924_edt = int(datetime(2026, 7, 7, 13, 24, tzinfo=UTC).timestamp() * 1e9)
    jul_0927_edt = int(datetime(2026, 7, 7, 13, 27, tzinfo=UTC).timestamp() * 1e9)
    assert clk.evaluate_ts_ns(jul_0924_edt, tf_ns)
    assert not clk.evaluate_ts_ns(jul_0927_edt, tf_ns)


def test_session_flatten_closes_position_at_bell() -> None:
    # 20 bars of 3m starting 08:45 ET -> closes from 08:48 ET through 09:45 ET
    start_ny = datetime(2026, 3, 10, 8, 45, tzinfo=_NY).astimezone(UTC)
    df = _make_bar_df(start_ny, 20, step_minutes=3, prices=[100.0] * 20)

    in_win = nt.in_session(tz="America/New_York", start="17:00", end="09:24")
    strat = (
        nt.Strategy("bell_flatten")
        .long(enter=in_win, exit=False)
        .size(qty=5.0)
        .session_flatten("09:30", tz="America/New_York")
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    diag = res.diagnose()
    assert diag["session_flattens"] == 1
    trades = res.trades()
    assert trades.height == 1
    assert bool(trades["is_closed"][0]) is True
    close_dt_ny = datetime.fromtimestamp(int(trades["ts_closed"][0]) / 1e9, tz=UTC).astimezone(_NY)
    assert close_dt_ny.hour == 9 and close_dt_ny.minute == 30


# --- 4. Negative Maker Rebates, Hyperliquid Presets, Scale-Out & Dynamic TP ---


def test_fees_rebates_and_hyperliquid_presets() -> None:
    rebate_fees = Fees(
        maker=-nt.bps(0.1),
        taker=nt.bps(0.9),
        include_spread=True,
        stop_slip_offset=1.0,
    )
    assert rebate_fees.maker == pytest.approx(-1e-5)
    assert rebate_fees.taker == pytest.approx(9e-5)
    assert rebate_fees.include_spread is True
    assert rebate_fees.stop_slip_offset == 1.0

    with pytest.raises(InvalidExprError):
        Fees(maker=-0.001)  # exceeds -5bps max rebate bound

    hl_perp = resolve_venue_spec("HYPERLIQUID_PERP")
    hl_hip3 = resolve_venue_spec("HYPERLIQUID_HIP3")
    assert "HYPERLIQUID_PERP" in PRESET_VENUES
    assert "HYPERLIQUID_HIP3" in PRESET_VENUES
    assert hl_perp.base_currency == "USDC"
    assert hl_hip3.fees.maker < 0.0
    assert hl_hip3.symbol_suffix == "-USD-PERP"


def test_mode_a_scale_out_and_dynamic_take_profit() -> None:
    start = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    # Dip at bar 3 (entry), rises to 106 at bar 6 (leg-1 scale-out), then 112 at bar 9 (runner TP)
    prices = [
        100.0, 100.0, 100.0, 95.0, 98.0, 102.0, 106.0, 107.0, 108.0, 112.0, 112.0, 112.0
    ]
    df = _make_bar_df(start, len(prices), step_minutes=3, prices=prices)

    strat = (
        nt.Strategy("scale_out_test")
        .long(enter=nt.close < 96.0, exit=False)
        .size(qty=20.0)
        .stop_loss(offset=10.0)
        .scale_out(
            fraction=0.5,
            target=105.0,
            be_trigger=105.0,
            be_offset=2.0,
            runner_target=110.0,
            runner_max_hold="30m",
        )
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    diag = res.diagnose()
    assert diag["scale_outs"] == 1
    assert diag["tp_hits"] == 1
    assert res.final_equity > res.initial_capital

    # Dynamic take_profit(..., dynamic=True)
    strat_dyn = (
        nt.Strategy("dyn_tp_test")
        .long(enter=nt.close < 96.0, exit=False)
        .size(qty=10.0)
        .stop_loss(offset=10.0)
        .take_profit(at=nt.close.sma(3) + 1.0, dynamic=True)
    )
    res_dyn = nt.run(strat_dyn, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    assert res_dyn.diagnose()["tp_hits"] >= 1


# --- 5. Adapter Protocol, Capability Validation, Cross-Venue Asof Alignment & Tearsheet ---


class _MockDerivsAdapter:
    def __init__(self, df: pl.DataFrame, *, provide_oi: bool = True, support_tick: bool = False):
        self._df = df
        self._provide_oi = provide_oi
        self._support_tick = support_tick

    @property
    def name(self) -> str:
        return "mock_oxarchive"

    def capabilities(self) -> AdapterCapabilities:
        streams = frozenset({"oi", "premium"}) if self._provide_oi else frozenset({"premium"})
        res: frozenset[ResolutionLiteral] = (
            frozenset({"bar", "tick"}) if self._support_tick else frozenset({"bar"})
        )
        return AdapterCapabilities(
            name=self.name,
            provides_ohlcv=True,
            provides_streams=streams,
            resolutions=res,
            tradeable=True,
            symbols=frozenset({"xyz:XYZ100"}),
            venue_spec=PRESET_VENUES["HYPERLIQUID_HIP3"],
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol == "xyz:XYZ100"

    def load_backtest(
        self,
        plan: StrategyPlan,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, symbols, start, end
        return AdapterDataBundle(
            bars={"xyz:XYZ100": {timeframe: self._df}},
            instruments={"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"},
            tradeable_symbols=frozenset({"xyz:XYZ100"}),
            venue_spec=PRESET_VENUES["HYPERLIQUID_HIP3"],
        )


class _MockTradFiAdapter:
    def __init__(self, vix_1d: pl.DataFrame, vxn_1d: pl.DataFrame):
        self._vix = vix_1d
        self._vxn = vxn_1d

    @property
    def name(self) -> str:
        return "mock_tradfi"

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self.name,
            provides_ohlcv=True,
            provides_streams=frozenset(),
            resolutions=frozenset({"bar"}),
            tradeable=False,
            symbols=frozenset({"^VIX", "^VXN"}),
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol in ("^VIX", "^VXN")

    def load_backtest(
        self,
        plan: StrategyPlan,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe, symbols, start, end
        return AdapterDataBundle(
            bars={"^VIX": {"1d": self._vix}, "^VXN": {"1d": self._vxn}},
            instruments={"^VIX": "^VIX.TRADFI", "^VXN": "^VXN.TRADFI"},
            reference_symbols=frozenset({"^VIX", "^VXN"}),
        )


def test_adapter_capability_validation_and_resolution_errors() -> None:
    start = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    df = _make_bar_df(
        start, 20, step_minutes=3, aux_cols={"oi": [100.0] * 20, "premium": [0.01] * 20}
    )
    no_oi_adapter = _MockDerivsAdapter(df, provide_oi=False, support_tick=False)

    # Referencing oi without an adapter that provides oi -> crystal-clear CompilationError
    bad_strat = (
        nt.Strategy("missing_oi")
        .use(no_oi_adapter)
        .long(enter=nt.oi > 0.0, exit=nt.oi < 0.0)
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="oi"):
        bad_strat.inspect(timeframe="3m")

    # post_only limit order requires tick resolution -> rejected when adapter only supports bar
    tick_strat = (
        nt.Strategy("needs_tick")
        .use(_MockDerivsAdapter(df, provide_oi=True, support_tick=False))
        .long(
            enter=nt.oi > 0.0,
            exit=nt.oi < 0.0,
            order=nt.Order.limit(offset=1.0, post_only=True),
        )
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="tick"):
        tick_strat.inspect(timeframe="3m")

    # With tick-capable adapter -> plan.min_resolution == "tick" passes cleanly
    ok_tick = tick_strat.use(_MockDerivsAdapter(df, provide_oi=True, support_tick=True))
    assert ok_tick.inspect(timeframe="3m").min_resolution == "tick"


def test_cross_venue_tradfi_to_hl_asof_alignment_sweep_and_tearsheet(tmp_path: Path) -> None:
    # Daily TradFi bars stamped at prior UTC close (Mar 1 and Mar 2)
    vix_1d = _make_bar_df(
        datetime(2026, 2, 28, 0, 0, tzinfo=UTC),
        3,
        step_minutes=1440,
        prices=[15.0, 16.0, 25.0],  # Mar 1=15, Mar 2=16, Mar 3=25
    )
    vxn_1d = _make_bar_df(
        datetime(2026, 2, 28, 0, 0, tzinfo=UTC),
        3,
        step_minutes=1440,
        prices=[20.0, 22.0, 25.0],  # ratio: Mar 1=0.75, Mar 2=0.727, Mar 3=1.00
    )

    # 3m HL bars on Mar 2 (after Mar 2 00:00 UTC, BEFORE Mar 3 00:00 UTC -> must see VIX=16/VXN=22!)
    hl_prices = [100.0 + (2.0 if i >= 15 else 0.0) for i in range(30)]
    hl_df = _make_bar_df(
        datetime(2026, 3, 2, 1, 0, tzinfo=UTC),
        30,
        step_minutes=3,
        prices=hl_prices,
        aux_cols={"oi": [500.0 + i * 5.0 for i in range(30)], "premium": [0.001] * 30},
    )

    ox = _MockDerivsAdapter(hl_df)
    tf = _MockTradFiAdapter(vix_1d, vxn_1d)

    @nt.strategy
    def cross_venue_strat(ratio_cap: Annotated[float, nt.Choice(0.70, 0.78)]) -> nt.Strategy:
        ratio = nt.close["^VIX"] / nt.close["^VXN"]
        return (
            nt.Strategy("tradfi_to_hl")
            .use(ox, tf)
            .long(
                enter=nt.all_of(ratio <= ratio_cap, nt.oi > 510.0),
                exit=nt.close >= 101.5,
            )
            .size(qty=10.0)
            .watch(vix_vxn=ratio)
        )

    s78 = cross_venue_strat(0.78)
    plan = s78.inspect(timeframe="3m")
    assert plan.traded_symbols == ("xyz:XYZ100",)
    assert plan.reference_symbols == ("^VIX", "^VXN")
    assert plan.required_streams == frozenset({"oi"})
    assert plan.min_resolution == "bar"

    # Run with data=None -> auto-resolved via .use(ox, tf)!
    res = nt.run(s78, timeframe="3m", symbol="xyz:XYZ100", capital=50_000.0)
    w = res.watched()
    # Causal backward-asof: all bars on Mar 2 must see 16/22 = 0.72727... (never Mar 3's 25/25=1.0!)
    assert float(w["vix_vxn"][0]) == pytest.approx(16.0 / 22.0)
    assert float(w["vix_vxn"][-1]) == pytest.approx(16.0 / 22.0)

    # Strictly trades ONLY xyz:XYZ100, never ^VIX or ^VXN
    trades = res.trades()
    assert trades.height >= 1
    assert set(trades["instrument_id"].to_list()) == {"xyz:XYZ100-USD-PERP.HYPERLIQUID"}
    assert res.final_equity > 50_000.0

    # Sweep with data=None works across parameter grid!
    sw = nt.sweep(cross_venue_strat, timeframe="3m", symbol="xyz:XYZ100", max_workers=1)
    assert len(sw) == 2
    df_sw = sw.to_polars()
    # ratio_cap=0.70 should have 0 trades (since ratio=0.727 > 0.70); ratio_cap=0.78 has >=1 trade
    by_cap = {float(r["ratio_cap"]): int(r["trade_count"]) for r in df_sw.iter_rows(named=True)}
    assert by_cap[0.70] == 0
    assert by_cap[0.78] >= 1

    # Native Nautilus stats(), monthly(), and Plotly tearsheet()
    st = res.stats()
    assert "metrics" in st and "pnls" in st and "returns" in st and "general" in st
    assert "expectancy" in res.diagnose()
    assert "t_stat" in res.diagnose()

    monthly_df = res.monthly()
    assert monthly_df.columns == ["month", "return_pct", "net_pnl", "trade_count", "win_rate"]
    assert monthly_df.height >= 1

    ts_path = res.tearsheet(tmp_path / "cross_venue_tearsheet.html", theme="nautilus_dark")
    assert ts_path.exists()
    html_text = ts_path.read_text(encoding="utf-8")
    assert len(html_text) > 1000
    assert "plotly" in html_text.lower()

    # Compact BacktestResult.__repr__ (private DataFrames/arrays hidden) & net_pnl in diagnose()
    assert len(repr(res)) < 1500
    assert res.diagnose()["net_pnl"] == pytest.approx(res.final_equity - res.initial_capital)


def test_zero_adapter_aux_warning_and_spread_stop_slip_fees() -> None:
    # Zero adapters + aux stream emits concise reminder warning in plan.warnings
    strat_no_adapter = nt.Strategy("raw_aux").long(enter=nt.oi > 0.0).size(qty=1.0)
    plan = strat_no_adapter.inspect(timeframe="3m")
    assert any("oi" in w for w in plan.warnings)

    # Spread + stop_slip_offset execution cost wiring
    start = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    # Bar 2 enters long @ 100, bar 5 drops to 85 hitting SL @ 95
    prices = [100.0, 100.0, 100.0, 100.0, 99.0, 85.0, 85.0]
    df = _make_bar_df(
        start, len(prices), step_minutes=3, prices=prices, aux_cols={"spread": [2.0] * len(prices)}
    )

    s = (
        nt.Strategy("spread_slip_check")
        .long(enter=nt.close == 100.0)
        .size(qty=10.0)
        .stop_loss(offset=5.0)
    )
    res_base = nt.run(
        s,
        data=df,
        timeframe="3m",
        symbol="XYZ100",
        venue="HYPERLIQUID_HIP3",
        fees=Fees(maker=0.0, taker=0.0, include_spread=False, stop_slip_offset=0.0),
    )
    res_spread = nt.run(
        s,
        data=df,
        timeframe="3m",
        symbol="XYZ100",
        venue="HYPERLIQUID_HIP3",
        fees=Fees(maker=0.0, taker=0.0, include_spread=True, stop_slip_offset=0.0),
    )
    res_both = nt.run(
        s,
        data=df,
        timeframe="3m",
        symbol="XYZ100",
        venue="HYPERLIQUID_HIP3",
        fees=Fees(maker=0.0, taker=0.0, include_spread=True, stop_slip_offset=1.5),
    )
    # 2 taker legs (entry + SL exit) * 0.5 * spread(2.0) * qty(10.0) = 20.0 extra cost
    assert (res_base.final_equity - res_spread.final_equity) == pytest.approx(20.0, abs=1e-6)
    # Plus 1 stop-loss fill * stop_slip_offset(1.5) * qty(10.0) = 15.0 extra cost
    assert (res_spread.final_equity - res_both.final_equity) == pytest.approx(15.0, abs=1e-6)
