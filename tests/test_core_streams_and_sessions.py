"""Unit & integration tests for naughty auxiliary streams, session clocks, and adapter capabilities.

Covers:
1. Pluggable auxiliary stream registry (STANDARD_AUX_STREAMS, AUX_RESAMPLE_AGG, CSE, NaN gating,
   HTF resampling, live AuxStreamUpdate / on_data push).
2. Complete v2 TA suite in backtest (rma/wma/dema/hma/kama/vwma, ewma, atr variants, bbands,
   keltner, donchian).
3. DST-aware SessionClockExpr (nt.in_session) & .session_flatten() (Mode A, DST rollover, Mode B).
4. Dynamic take-profit (`take_profit(..., dynamic=True)`) and spread/stop-slip execution costs.
5. AdapterProtocol capability validation (.use, .resolution, required_streams, zero-adapter
   warnings, mixed tradable/reference tick resolution guards).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

import naughty as nt
from naughty.expr import CompilationError, InvalidExprError, StreamField
from naughty.runner import Fees
from naughty.strategy import StrategyPlan
from naughty.streams import (
    AUX_RESAMPLE_AGG,
    STANDARD_AUX_STREAMS,
    AdapterCapabilities,
    AdapterDataBundle,
    AdapterProtocol,
    AuxStreamUpdate,
    ResolutionLiteral,
)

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


def _ts_ny(y: int, mo: int, d: int, h: int, mi: int, sec: int = 0) -> int:
    return int(datetime(y, mo, d, h, mi, sec, tzinfo=_NY).astimezone(UTC).timestamp() * 1e9)


# --- 1. Pluggable Auxiliary Stream Registry, NaN Gating & Live Push ---


def test_stream_registry_and_ast_scoping() -> None:
    # Standard auxiliary leaves match STANDARD_AUX_STREAMS and all have resample agg entries
    assert set(STANDARD_AUX_STREAMS) == set(AUX_RESAMPLE_AGG)
    assert set(AUX_RESAMPLE_AGG.values()) <= {"sum", "last", "mean"}
    for name in STANDARD_AUX_STREAMS:
        leaf = getattr(nt, name)
        assert isinstance(leaf, StreamField)
        assert leaf.name == name
        assert leaf.required_streams() == frozenset({name})
        assert nt.stream(name).structural_eq(leaf)

    # Custom stream scoping and already-bound rebind_symbol preservation
    custom = nt.stream("custom_gamma")
    assert isinstance(custom, StreamField)
    bound = custom["xyz:XYZ100"]
    assert bound.referenced_symbols() == frozenset({"xyz:XYZ100"})
    assert bound.structural_eq(custom.on("xyz:XYZ100"))
    assert bound.rebind_symbol("BTCUSDT").structural_eq(bound)

    # Scoped CSE equivalence and plan required_streams inspection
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
    # First 5 bars (first 15m bucket) are all-NaN; next bucket has finite values -> default "last"
    gamma_vals = [math.nan] * 5 + [float(10 + i) for i in range(n - 5)]

    df = _make_bar_df(
        start,
        n,
        step_minutes=3,
        aux_cols={
            "oi": oi_vals,
            "buy_vol": buy_vals,
            "l1_depth_usd": l1_vals,
            "custom_gamma": gamma_vals,
        },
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
            gamma_15m=nt.stream("custom_gamma").tf("15m"),
        )
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="BTCUSDT")
    w = res.watched()
    assert w.height == n
    # First 2 bars have NaN oi -> NaN without poisoning bar 2+
    assert math.isnan(float(w["oi_val"][0]))
    assert math.isnan(float(w["oi_val"][1]))
    assert float(w["oi_val"][2]) == pytest.approx(1000.0)
    assert float(w["oi_diff"][3]) == pytest.approx(10.0)
    # Causal HTF zero-lookahead: 15m streams remain NaN before bar 4 closes the first 15m bucket
    assert all(math.isnan(float(w["bv_15m"][i])) for i in range(4))
    assert all(math.isnan(float(w["oi_15m"][i])) for i in range(4))
    # 15m buy_vol is SUM of bars 0..4 => 1+2+3+4+5 = 15.0
    assert float(w["bv_15m"][4]) == pytest.approx(15.0)
    # 15m oi is LAST valid value in bucket 0..4 => bar 4 oi_vals[4] = 1020.0
    assert float(w["oi_15m"][4]) == pytest.approx(1020.0)
    # Custom aux stream: all-NaN first bucket emits NaN, second bucket (bars 5..9) uses LAST = 14.0
    assert math.isnan(float(w["gamma_15m"][4]))
    assert float(w["gamma_15m"][9]) == pytest.approx(14.0)
    assert res.diagnose()["trade_count"] >= 1


def test_live_aux_push_and_on_data_hook() -> None:
    strat = (
        nt.Strategy("live_aux").long(enter=nt.oi > 500.0, exit=nt.oi < 100.0).size(pct_equity=0.1)
    )
    compiled = nt.compile_strategy(strat, instruments=["BTCUSDT.BINANCE"], timeframe="1m")
    oi_col = compiled._tape.aux_name_to_col["oi"]

    # Timeframe-scoped push stores under (base_tf_idx, sym_idx)
    compiled.naughty_set_aux("BTCUSDT", {"oi": 750.0, "unknown_stream": 99.0}, timeframe="1m")
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(750.0)
    assert len(compiled._live_aux_by_tf_sym[(0, 0)]) == 1

    # Wildcard AuxStreamUpdate (timeframe=None) updates (None, 0); scoped update updates (0, 0)
    compiled.on_data(AuxStreamUpdate(symbol="BTCUSDT", ts_event=123, values={"oi": 800.0}))
    assert compiled._live_aux_by_tf_sym[(None, 0)][oi_col] == pytest.approx(800.0)
    compiled.on_data(
        AuxStreamUpdate(symbol="BTCUSDT", ts_event=124, values={"oi": 825.0}, timeframe="1m")
    )
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(825.0)

    # Unknown symbol, unknown timeframe, and non-AuxStreamUpdate payloads are ignored cleanly
    compiled.naughty_set_aux("UNKNOWN", {"oi": 1.0})
    compiled.naughty_set_aux("BTCUSDT", {"oi": 1.0}, timeframe="4h")
    compiled.on_data({"not": "an_aux_update"})
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(825.0)
    assert compiled._live_aux_by_tf_sym[(None, 0)][oi_col] == pytest.approx(800.0)


# --- 2. Complete v2 TA Suite in Backtest ---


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
            dc_u=dc.upper,
            dc_m=dc.middle,
            dc_l=dc.lower,
            kc_mid=kc_rust.middle,
        )
    )
    res = nt.run(strat, data=df, timeframe="5m", symbol="ETHUSDT")
    last = res.watched().tail(1)
    for col in ("bb0_u", "bb1_u", "sma_atr5", "hma5", "vwma5", "dc_u", "dc_m", "dc_l", "kc_mid"):
        assert math.isfinite(float(last[col][0]))
    assert float(last["bb0_u"][0]) != pytest.approx(float(last["bb1_u"][0]))
    assert float(last["dc_m"][0]) == pytest.approx(
        0.5 * (float(last["dc_u"][0]) + float(last["dc_l"][0]))
    )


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

    # Winter EST (Jan 2026, UTC-5):
    # Mon 17:03 close (opens 17:00 -> half-hour!) => False due to skip_half_hour
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 17, 3), tf_ns)
    # Mon 17:06 close (opens 17:03) => True
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 17, 6), tf_ns)
    # Mon 16:36 close => False (outside window & in exclude)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 5, 16, 36), tf_ns)
    # Sun 17:36 close => False (sunday_start=18:00); Sun 18:06 close => True
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 4, 17, 36), tf_ns)
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 4, 18, 6), tf_ns)
    # Exclude [02:00, 05:00): half-open -> 02:00 excluded, 02:36 excluded, 05:06 included
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 2, 0), tf_ns)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 2, 36), tf_ns)
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 5, 6), tf_ns)
    # End boundary inclusive: Tue 09:24 close => True; 09:27 close => False
    assert clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 9, 24), tf_ns)
    assert not clk.evaluate_ts_ns(_ts_ny(2026, 1, 6, 9, 27), tf_ns)

    # Summer EDT (Jul 2026, UTC-4): 09:24 EDT == 13:24 UTC (not 14:24 UTC)
    jul_0924_edt = int(datetime(2026, 7, 7, 13, 24, tzinfo=UTC).timestamp() * 1e9)
    jul_0927_edt = int(datetime(2026, 7, 7, 13, 27, tzinfo=UTC).timestamp() * 1e9)
    assert clk.evaluate_ts_ns(jul_0924_edt, tf_ns)
    assert not clk.evaluate_ts_ns(jul_0927_edt, tf_ns)

    # Actual US DST spring-forward weekend (2026-03-08: EST UTC-5 -> EDT UTC-4)
    # Sat 2026-03-07 09:24 EST == 14:24 UTC; Mon 2026-03-09 09:24 EDT == 13:24 UTC
    assert clk.evaluate_ts_ns(
        int(datetime(2026, 3, 7, 14, 24, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )
    assert not clk.evaluate_ts_ns(
        int(datetime(2026, 3, 7, 14, 27, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )
    assert clk.evaluate_ts_ns(
        int(datetime(2026, 3, 9, 13, 24, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )
    assert not clk.evaluate_ts_ns(
        int(datetime(2026, 3, 9, 13, 27, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )
    # Spring-forward transition itself (02:00 EST jumps to 03:00 EDT) without sunday_start
    no_sun_clk = nt.in_session(
        tz="America/New_York", start="17:00", end="09:24", exclude=("02:00-05:00",)
    )
    assert no_sun_clk.evaluate_ts_ns(
        int(datetime(2026, 3, 8, 6, 54, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )  # 01:54 EST -> included
    assert not no_sun_clk.evaluate_ts_ns(
        int(datetime(2026, 3, 8, 7, 6, tzinfo=UTC).timestamp() * 1e9), tf_ns
    )  # 03:06 EDT -> excluded by 02:00-05:00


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
    assert res.diagnose()["session_flattens"] == 1
    trades = res.trades()
    assert trades.height == 1
    assert bool(trades["is_closed"][0]) is True
    close_dt_ny = datetime.fromtimestamp(int(trades["ts_closed"][0]) / 1e9, tz=UTC).astimezone(_NY)
    assert (close_dt_ny.hour, close_dt_ny.minute) == (9, 30)


def test_session_flatten_dst_rollover_and_mode_b() -> None:
    # Mode A: enter AFTER Saturday 09:30 EST (at 2026-03-07 20:00 EST) -> must roll over to
    # Sunday 2026-03-08 09:30 EDT (13:30 UTC, NOT 14:30 UTC) across US DST spring-forward!
    start_utc = datetime(2026, 3, 8, 0, 30, tzinfo=UTC)  # 2026-03-07 19:30 EST
    # 30m bars: bar 0 closes 01:00 UTC (20:00 EST), bar 25 closes 13:30 UTC (09:30 EDT)
    df_dst = _make_bar_df(start_utc, 30, step_minutes=30, prices=[100.0] * 30)
    strat_dst = (
        nt.Strategy("dst_rollover_flatten")
        .long(enter=nt.in_session(tz="America/New_York", start="19:30", end="21:00"), exit=False)
        .size(qty=2.0)
        .session_flatten("09:30", tz="America/New_York")
    )
    res_dst = nt.run(strat_dst, data=df_dst, timeframe="30m", symbol="XYZ100")
    assert res_dst.diagnose()["session_flattens"] == 1
    trades_dst = res_dst.trades()
    assert trades_dst.height == 1
    closed_utc = datetime.fromtimestamp(int(trades_dst["ts_closed"][0]) / 1e9, tz=UTC)
    closed_ny = closed_utc.astimezone(_NY)
    assert (closed_ny.month, closed_ny.day, closed_ny.hour, closed_ny.minute) == (3, 8, 9, 30)
    assert (closed_utc.hour, closed_utc.minute) == (13, 30)  # EDT is UTC-4, not UTC-5!

    # Mode B: .session_flatten() flattens open portfolio position at the 09:30 ET bell
    start_b = datetime(2026, 3, 10, 9, 0, tzinfo=_NY).astimezone(UTC)
    df_b = _make_bar_df(start_b, 15, step_minutes=3, prices=[100.0] * 15)
    in_pre_bell = nt.in_session(tz="America/New_York", start="09:00", end="09:24")
    # 15m rebalance enters at 09:15 ET; session_flatten closes the position at 09:30 ET
    strat_b = (
        nt.Strategy("mode_b_bell_flatten")
        .weights(nt.when(in_pre_bell, 0.5).otherwise(0.0), every="15m")
        .session_flatten("09:30", tz="America/New_York")
    )
    res_b = nt.run(strat_b, data=df_b, timeframe="3m", symbol="XYZ100")
    assert res_b.diagnose()["session_flattens"] == 1


# --- 4. Dynamic Take-Profit & Spread/Stop-Slip Execution Costs ---


def test_mode_a_dynamic_take_profit() -> None:
    start = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    prices = [100.0, 100.0, 100.0, 95.0, 98.0, 102.0, 106.0, 107.0, 108.0, 112.0, 112.0, 112.0]
    df = _make_bar_df(start, len(prices), step_minutes=3, prices=prices)

    strat_dyn = (
        nt.Strategy("dyn_tp_test")
        .long(enter=nt.close < 96.0, exit=False)
        .size(qty=10.0)
        .stop_loss(offset=10.0)
        .take_profit(at=nt.close.sma(3) + 1.0, dynamic=True)
    )
    res_dyn = nt.run(strat_dyn, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    assert res_dyn.diagnose()["tp_hits"] >= 1
    assert res_dyn.final_equity > res_dyn.initial_capital


def test_spread_and_stop_slip_offset_execution_costs() -> None:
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


# --- 5. Adapter Protocol & Capability Validation ---


class _StubAdapter:
    def __init__(
        self,
        name: str,
        *,
        streams: frozenset[str] = frozenset(),
        support_tick: bool = False,
        tradeable: bool = True,
        symbols: frozenset[str] = frozenset({"xyz:XYZ100"}),
    ):
        self._name = name
        self._streams = streams
        self._support_tick = support_tick
        self._tradeable = tradeable
        self._symbols = symbols

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> AdapterCapabilities:
        res: frozenset[ResolutionLiteral] = (
            frozenset({"bar", "tick"}) if self._support_tick else frozenset({"bar"})
        )
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=True,
            provides_streams=self._streams,
            resolutions=res,
            tradeable=self._tradeable,
            symbols=self._symbols,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol in self._symbols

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
        return None


def test_adapter_capability_validation_and_resolution_errors() -> None:
    bar_adapter = _StubAdapter(
        "bar_derivs", streams=frozenset({"oi", "premium"}), support_tick=False
    )
    tick_adapter = _StubAdapter(
        "tick_derivs", streams=frozenset({"oi", "premium"}), support_tick=True
    )
    no_oi_adapter = _StubAdapter("no_oi", streams=frozenset({"premium"}), support_tick=False)
    tick_ref = _StubAdapter(
        "tick_ref",
        streams=frozenset(),
        support_tick=True,
        tradeable=False,
        symbols=frozenset({"^VIX", "^VXN"}),
    )
    assert isinstance(bar_adapter, AdapterProtocol)
    assert not isinstance(object(), AdapterProtocol)

    # .use() validation and deduplication
    with pytest.raises(InvalidExprError, match="at least one adapter"):
        nt.Strategy("empty_use").use()
    with pytest.raises(InvalidExprError, match="AdapterProtocol"):
        nt.Strategy("bad_use").use(object())
    deduped = nt.Strategy("dedup").use(bar_adapter, bar_adapter).use(bar_adapter)
    assert deduped.adapters == (bar_adapter,)

    # Zero adapters + aux stream emits reminder warning in plan.warnings
    strat_no_adapter = nt.Strategy("raw_aux").long(enter=nt.oi > 0.0).size(qty=1.0)
    assert any("oi" in w for w in strat_no_adapter.inspect(timeframe="3m").warnings)

    # Referencing oi without an adapter that provides oi -> CompilationError
    bad_strat = (
        nt.Strategy("missing_oi")
        .use(no_oi_adapter)
        .long(enter=nt.oi > 0.0, exit=nt.oi < 0.0)
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="oi"):
        bad_strat.inspect(timeframe="3m")

    # post_only limit order requires tick resolution -> rejected when tradable adapter is bar-only
    tick_strat = (
        nt.Strategy("needs_tick")
        .use(bar_adapter)
        .long(
            enter=nt.oi > 0.0,
            exit=nt.oi < 0.0,
            order=nt.Order.limit(offset=1.0, post_only=True),
        )
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="tick"):
        tick_strat.inspect(timeframe="3m")

    # Tick-capable reference-only adapter cannot satisfy tick resolution for a bar-only tradable one
    with pytest.raises(CompilationError, match="tick"):
        tick_strat.use(tick_ref).inspect(timeframe="3m")

    # Explicit .resolution("bar") overrides auto-tick inference; .resolution("tick") enforces tick
    assert tick_strat.resolution("bar").inspect(timeframe="3m").min_resolution == "bar"
    mkt_force_tick = (
        nt.Strategy("force_tick")
        .use(bar_adapter)
        .resolution("tick")
        .long(enter=nt.oi > 0.0)
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="tick"):
        mkt_force_tick.inspect(timeframe="3m")

    # With tick-capable tradable adapter -> plan.min_resolution == "tick" passes cleanly
    assert tick_strat.use(tick_adapter).inspect(timeframe="3m").min_resolution == "tick"
