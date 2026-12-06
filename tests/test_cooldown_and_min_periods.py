"""Comprehensive tests for CooldownExpr, @indicator(..., min_periods=...), and typed compile()."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    CryptoPerpetual,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    Price,
    PriceType,
    Quantity,
    Symbol,
)

import naughty as nt
from naughty.compiler import NaughtyStrategy
from naughty.expr import (
    CooldownExpr,
    ExprDType,
    InvalidExprError,
    ScopedExprKey,
    close,
    cooldown,
    high,
    low,
)
from naughty.strategy import Strategy
from naughty.ta import StreamingUdf, UdfExpr, indicator, sma

_T0_NS = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
_MIN_NS = 60_000_000_000
_HOUR_NS = 3_600_000_000_000


def _bar_type(
    inst_id: InstrumentId,
    step: int = 1,
    agg: BarAggregation = BarAggregation.HOUR,
) -> BarType:
    return BarType(
        inst_id,
        BarSpecification(step, agg, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )


def _make_linear_perp(symbol: str = "BTCUSDT", venue_name: str = "BINANCE") -> CryptoPerpetual:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    base_code = symbol[:-4] if symbol.endswith("USDT") else symbol
    usdt = Currency.from_str("USDT")
    return CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(base_code),
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=2,
        size_precision=3,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.001"),
        ts_event=0,
        ts_init=0,
        multiplier=Quantity.from_str("1.000"),
        min_quantity=Quantity.from_str("0.001"),
        min_notional=Money(5.0, usdt),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def _make_bars(
    inst: CryptoPerpetual,
    closes: Sequence[float],
    *,
    start_ns: int = _T0_NS,
    step_ns: int = _HOUR_NS,
    step: int = 1,
    agg: BarAggregation = BarAggregation.HOUR,
) -> list[Bar]:
    bt = _bar_type(inst.id, step=step, agg=agg)
    out: list[Bar] = []
    for idx, c_px in enumerate(closes):
        ts = start_ns + (idx + 1) * step_ns
        out.append(
            Bar(
                bt,
                inst.make_price(c_px),
                inst.make_price(c_px + 1.0),
                inst.make_price(max(0.01, c_px - 1.0)),
                inst.make_price(c_px),
                inst.make_qty(1_000.0),
                ts,
                ts,
            )
        )
    return out


def _run_engine(
    strategy: NaughtyStrategy,
    *,
    instruments: Sequence[CryptoPerpetual],
    bars: Sequence[Bar],
) -> dict[str, Any]:
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        venues = list(dict.fromkeys(inst.id.venue for inst in instruments))
        usdt = Currency.from_str("USDT")
        for v in venues:
            engine.add_venue(
                venue=v,
                oms_type=OmsType.NETTING,
                account_type=AccountType.MARGIN,
                starting_balances=[Money(100_000.0, usdt)],
                base_currency=usdt,
                fill_model=DefaultFillModel(1.0, 0.0),
                fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
                allow_cash_borrowing=False,
            )
        for inst in instruments:
            engine.add_instrument(inst)
        engine.add_data(list(bars))
        engine.add_strategy(strategy)
        engine.run()
        positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]
        return {
            "watched": strategy.naughty_watched_records(),
            "diagnostics": strategy.naughty_diagnostics(),
            "positions": positions,
        }
    finally:
        engine.dispose()


def _make_polars_bars(closes: Sequence[float], *, start: datetime | None = None) -> pl.DataFrame:
    t0 = start or datetime(2025, 1, 1, 1, 0, tzinfo=UTC)
    n = len(closes)
    c_arr = np.asarray(closes, dtype=np.float64)
    return pl.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": c_arr,
            "high": c_arr + 1.0,
            "low": np.maximum(0.01, c_arr - 1.0),
            "close": c_arr,
            "volume": np.full(n, 1_000.0, dtype=np.float64),
        }
    )


# ============================================================================
# 1. CooldownExpr AST, Validation, CSE, Scoping, and Causal Execution
# ============================================================================


def test_cooldown_ast_validation_scoping_and_cse() -> None:
    sig = close > 100.0
    cd_method = sig.cooldown(4)
    cd_helper = cooldown(sig, 4)

    assert isinstance(cd_method, CooldownExpr)
    assert isinstance(cd_helper, CooldownExpr)
    assert cd_method.dtype is ExprDType.BOOL
    assert cd_method.bars == 4
    assert cd_method.intrinsic_warmup() == 0
    assert cd_method.children() == (sig,)
    assert cd_method.structural_eq(cd_helper)
    assert hash(cd_method) == hash(cd_helper)
    assert ScopedExprKey.of(cd_method, "BTC", "1h") == ScopedExprKey.of(cd_helper, "BTC", "1h")
    assert ScopedExprKey.of(cd_method, "BTC", "1h") != ScopedExprKey.of(
        sig.cooldown(5), "BTC", "1h"
    )

    # Warmup inherits source warmup exactly
    sma_sig = (sma(close, 5) > 100.0).cooldown(10)
    plan = (
        Strategy("cd_cse")
        .long(enter=cd_method, exit=close < 90.0)
        .size(pct_equity=0.1)
        .watch(dup=cd_helper, other=sig.cooldown(5), delayed=sma_sig)
        .inspect(timeframe="1h")
    )
    assert plan.long_enter_slot == plan.watch_slots["dup"]
    assert plan.long_enter_slot != plan.watch_slots["other"]
    assert plan.slots[plan.watch_slots["delayed"]].warmup_bars == 5

    # .on("SYM"), .tf("1h"), .lag(1) composition
    bound_a = sig.cooldown(3).on("BTCUSDT")
    bound_b = sig.on("BTCUSDT").cooldown(3)
    assert bound_a.structural_eq(bound_b)
    assert not bound_a.has_unbound_leaves()
    assert bound_a.referenced_symbols() == frozenset({"BTCUSDT"})

    with pytest.raises(InvalidExprError):
        bound_a.on("ETHUSDT")

    tf_lag = sig.cooldown(3).tf("1h").lag(1)
    assert tf_lag.dtype is ExprDType.BOOL and tf_lag.has_tf_node()

    # Validation errors on non-bool source or invalid bars
    bad_calls = [
        lambda: close.cooldown(3),
        lambda: cooldown(cast("Any", close), 3),
        lambda: cooldown(cast("Any", True), 3),
        lambda: sig.cooldown(0),
        lambda: sig.cooldown(-2),
        lambda: sig.cooldown(cast("Any", True)),
        lambda: sig.cooldown(cast("Any", False)),
        lambda: sig.cooldown(cast("Any", 2.5)),
        lambda: sig.cooldown(cast("Any", "3")),
        lambda: cooldown(sig, 0),
        lambda: cooldown(sig, cast("Any", True)),
    ]
    for fn in bad_calls:
        with pytest.raises(InvalidExprError):
            fn()


def test_cooldown_greedy_lockout_chaining_identity_and_reset() -> None:
    inst = _make_linear_perp("BTCUSDT")
    # Raw trigger close > 100.0:
    # t:   0    1    2    3    4    5    6    7    8    9   10
    # px: 90  105  105  105  105  105   95  105  105  105  105
    # src: F    T    T    T    T    T    F    T    T    T    T
    # cd3: F    T    F    F    T    F    F    T    F    F    T
    # cd1: F    T    T    T    T    T    F    T    T    T    T
    # lag: F    F    T    F    F    T    F    F    T    F    F
    closes = [90.0, 105.0, 105.0, 105.0, 105.0, 105.0, 95.0, 105.0, 105.0, 105.0, 105.0]
    src = close > 100.0
    spec = (
        Strategy("cd_chain")
        .long(enter=close < 0.0, exit=close < 0.0)
        .size(pct_equity=0.1)
        .watch(
            src=src,
            cd3=src.cooldown(3),
            cd1=src.cooldown(1),
            cd3_lag1=src.cooldown(3).lag(1),
        )
    )
    strat = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    assert isinstance(strat, NaughtyStrategy)

    res = _run_engine(strat, instruments=[inst], bars=_make_bars(inst, closes))
    watched = res["watched"]
    assert [r["src"] for r in watched] == [
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert [r["cd3"] for r in watched] == [
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    assert [r["cd1"] for r in watched] == [r["src"] for r in watched]
    assert [r["cd3_lag1"] for r in watched] == [
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
    ]

    # Reset clears cooldown counters and re-runs identically on BacktestEngine.reset()
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        usdt = Currency.from_str("USDT")
        engine.add_venue(
            venue=inst.id.venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, usdt)],
            base_currency=usdt,
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            allow_cash_borrowing=False,
        )
        engine.add_instrument(inst)
        engine.add_data(_make_bars(inst, closes))
        strat2 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
        engine.add_strategy(strat2)
        engine.run()
        first_run = [r["cd3"] for r in strat2.naughty_watched_records()]
        engine.reset()
        engine.run()
        second_run = [r["cd3"] for r in strat2.naughty_watched_records()]
        assert first_run == [r["cd3"] for r in watched]
        assert second_run == first_run
    finally:
        engine.dispose()


def test_cooldown_tf_1h_and_on_sym_multi_asset() -> None:
    btc = _make_linear_perp("BTCUSDT")
    eth = _make_linear_perp("ETHUSDT")

    # 12 bars at 30m (= 6 hourly closes).
    # Hourly closes (every 2 bars): h0=105(T), h1=106(T), h2=107(T), h3=108(T), h4=95(F), h5=109(T)
    # On 1h with cooldown(2): h0=T, h1=F, h2=T, h3=F, h4=F, h5=T.
    # ETH stays below 100 on h0..h1, spikes on h2..h5 -> independent lane & BTC-bound scalar.
    btc_30m_closes = [
        102.0,
        105.0,
        104.0,
        106.0,
        104.0,
        107.0,
        104.0,
        108.0,
        96.0,
        95.0,
        104.0,
        109.0,
    ]
    eth_30m_closes = [
        90.0,
        92.0,
        93.0,
        94.0,
        102.0,
        105.0,
        103.0,
        106.0,
        104.0,
        107.0,
        105.0,
        108.0,
    ]
    btc_1h_closes = [105.0, 106.0, 107.0, 108.0, 95.0, 109.0]
    eth_1h_closes = [92.0, 94.0, 105.0, 106.0, 107.0, 108.0]

    bars_all: list[Bar] = [
        *_make_bars(
            btc,
            btc_30m_closes,
            step_ns=30 * _MIN_NS,
            step=30,
            agg=BarAggregation.MINUTE,
        ),
        *_make_bars(
            eth,
            eth_30m_closes,
            step_ns=30 * _MIN_NS,
            step=30,
            agg=BarAggregation.MINUTE,
        ),
        *_make_bars(btc, btc_1h_closes, step_ns=_HOUR_NS, step=1, agg=BarAggregation.HOUR),
        *_make_bars(eth, eth_1h_closes, step_ns=_HOUR_NS, step=1, agg=BarAggregation.HOUR),
    ]
    bars_all.sort(key=lambda b: int(b.ts_event))

    spec = (
        Strategy("cd_tf_sym")
        .long(enter=close < 0.0, exit=close < 0.0)
        .size(pct_equity=0.1)
        .watch(
            cd_1h=(close > 100.0).cooldown(2).tf("1h"),
            btc_cd_1h=(close > 100.0).on("BTCUSDT").cooldown(2).tf("1h"),
            btc_cd_30m=(close > 100.0).on("BTCUSDT").cooldown(3),
        )
    )
    strat = spec.compile(
        instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id},
        timeframe="30m",
    )
    res = _run_engine(strat, instruments=[btc, eth], bars=bars_all)
    btc_recs = [r for r in res["watched"] if r["symbol"] == "BTCUSDT"]
    eth_recs = [r for r in res["watched"] if r["symbol"] == "ETHUSDT"]

    # Hourly closes happen at 30m indices 1, 3, 5, 7, 9, 11 (held on subsequent odd/even bars)
    # Bar 0 (00:30): no 1h close yet -> False
    # Bar 1 (01:00): h0 closes -> BTC=T, ETH=F
    # Bar 2 (01:30): holds h0 -> BTC=T, ETH=F
    # Bar 3 (02:00): h1 closes -> BTC=F (locked out), ETH=F
    # Bar 5 (03:00): h2 closes -> BTC=T (re-armed), ETH=T (first fire!)
    # Bar 7 (04:00): h3 closes -> BTC=F, ETH=F (locked out)
    # Bar 9 (05:00): h4 closes -> BTC=F (src F), ETH=T (re-armed)
    # Bar 11 (06:00): h5 closes -> BTC=T, ETH=F (locked out)
    expected_btc_1h = [
        False,
        True,
        True,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    expected_eth_1h = [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
        False,
    ]
    assert [r["cd_1h"] for r in btc_recs] == expected_btc_1h
    assert [r["cd_1h"] for r in eth_recs] == expected_eth_1h
    # .on("BTCUSDT") scalar broadcast matches BTC on both BTC and ETH rows
    assert [r["btc_cd_1h"] for r in btc_recs] == expected_btc_1h
    assert [r["btc_cd_1h"] for r in eth_recs] == expected_btc_1h

    # BTC 30m closes: >100 at idx 0..7, <=100 at 8..9, >100 at 10..11
    # cooldown(3): fires at idx 0, 3, 6, 10
    expected_btc_30m = [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
    ]
    assert [r["btc_cd_30m"] for r in btc_recs] == expected_btc_30m
    assert [r["btc_cd_30m"] for r in eth_recs] == expected_btc_30m


def test_cooldown_save_load_mid_cooldown_checkpoint_parity() -> None:
    inst = _make_linear_perp("BTCUSDT")
    closes = [95.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 95.0, 111.0, 112.0, 113.0]
    spec = (
        Strategy("cd_persist")
        .long(enter=close < 0.0, exit=close < 0.0)
        .size(pct_equity=0.1)
        .watch(cd4=(close > 100.0).cooldown(4))
    )

    # Full uninterrupted reference run
    full_strat = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    full_bars = _make_bars(inst, closes)
    full_res = _run_engine(full_strat, instruments=[inst], bars=full_bars)
    expected = [r["cd4"] for r in full_res["watched"]]
    # Fires at t=1, suppressed at t=2,3,4, re-armed at t=5, suppressed at 6,7,8, re-armed at t=9
    assert expected == [
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
    ]

    # Split mid-cooldown after bar 2 (t=0,1,2 completed; next bar t=3 is still inside cooldown!)
    s1 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    res1 = _run_engine(s1, instruments=[inst], bars=full_bars[:3])
    blob = s1.save()

    s2 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    s2.load(blob)
    res2 = _run_engine(s2, instruments=[inst], bars=full_bars[3:])

    combined = [r["cd4"] for r in res1["watched"]] + [r["cd4"] for r in res2["watched"]]
    assert combined == expected

    # Also verify warmup replay after on_load does not clobber persisted cooldown state
    s3 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    s3.load(blob)
    warmup_df = _make_polars_bars(
        closes[:3],
        start=datetime.fromtimestamp((_T0_NS + _HOUR_NS) / 1e9, tz=UTC),
    )
    s3.naughty_hydrate_warmup_frame("BTCUSDT", warmup_df, base_timeframe="1h")
    res3 = _run_engine(s3, instruments=[inst], bars=full_bars[3:])
    assert [r["cd4"] for r in res3["watched"]] == expected[3:]


def test_cooldown_nt_run_mode_a_integration() -> None:
    # Signal close > 100 is True on every bar from bar 1..15.
    # With max_hold("1b") and reenter="immediate", without cooldown it would open ~7 positions.
    # With .cooldown(5), entry only triggers at bars 1, 6, 11 -> exactly 3 trades!
    closes = [95.0, *([105.0] * 15)]
    df = _make_polars_bars(closes)

    spec = (
        Strategy("cd_mode_a_run")
        .long(
            enter=(close > 100.0).cooldown(5),
            exit=close < 0.0,
            reenter="immediate",
        )
        .size(pct_equity=0.25)
        .max_hold("1b")
        .watch(enter_cd=(close > 100.0).cooldown(5))
    )
    result = nt.run(spec, data=df, timeframe="1h", capital=100_000.0)
    watched_cd = result.watched()["enter_cd"].to_list()
    fired_indices = [i for i, val in enumerate(watched_cd) if val]
    assert fired_indices == [1, 6, 11]
    assert result.trades().height == 3


# ============================================================================
# 2. Expanding-Window min_periods on @indicator, UdfExpr, StreamingUdf
# ============================================================================


def test_indicator_min_periods_validation_and_warmup_rules() -> None:
    @indicator(window=49, min_periods=1)
    def expand_49_1(x: np.ndarray) -> float:
        return float(x.shape[0])

    @indicator(window=96, min_periods=16)
    def expand_96_16(x: np.ndarray) -> float:
        return float(np.mean(x))

    @indicator(window=96, warmup=20, min_periods=16)
    def expand_96_w20_mp16(x: np.ndarray) -> float:
        return float(np.mean(x))

    @indicator(window=96, warmup=10, min_periods=16)
    def expand_96_w10_mp16(x: np.ndarray) -> float:
        return float(np.mean(x))

    @indicator(window="win", min_periods="mp")
    def dynamic_mp(x: np.ndarray, win: int = 20, mp: int = 4) -> float:
        return float(x.shape[0])

    @indicator(window=10)
    def legacy_fixed(x: np.ndarray) -> float:
        return float(np.mean(x))

    @indicator(window=10, warmup=5)
    def legacy_bad_warmup(x: np.ndarray) -> float:
        return float(np.mean(x))

    e1 = expand_49_1(close)
    assert isinstance(e1, UdfExpr)
    assert e1.window == 49 and e1.min_periods == 1 and e1.warmup == 1
    assert e1.intrinsic_warmup() == 1

    e2 = expand_96_16(close)
    assert e2.window == 96 and e2.min_periods == 16 and e2.warmup == 16

    e3 = expand_96_w20_mp16(close)
    assert e3.window == 96 and e3.min_periods == 16 and e3.warmup == 20

    e4 = expand_96_w10_mp16(close)
    assert e4.window == 96 and e4.min_periods == 16 and e4.warmup == 16

    e5 = dynamic_mp(close, win=30, mp=5)
    assert e5.window == 30 and e5.min_periods == 5 and e5.warmup == 5

    # .on("SYM") preserves min_periods
    e2_btc = e2.on("BTCUSDT")
    assert e2_btc.min_periods == 16 and e2_btc.warmup == 16 and e2_btc.window == 96

    # Legacy omitted min_periods keeps existing behavior
    e_leg = legacy_fixed(close)
    assert e_leg.window == 10 and e_leg.warmup == 10 and e_leg.min_periods is None

    # Strategy.inspect reports effective warmup < window
    plan = (
        Strategy("mp_inspect")
        .long(enter=expand_96_16(close) > 0.0)
        .size(pct_equity=0.1)
        .inspect(timeframe="1h")
    )
    assert plan.warmup_by_tf == {"1h": 16}

    # Validation errors
    bad_defs = [
        lambda: legacy_bad_warmup(close),
        lambda: indicator(window=10, min_periods=cast("Any", True)),
        lambda: indicator(window=10, min_periods=cast("Any", 1.5)),
        lambda: dynamic_mp(close, win=10, mp=0),
        lambda: dynamic_mp(close, win=10, mp=-3),
        lambda: dynamic_mp(close, win=10, mp=11),
        lambda: dynamic_mp(close, win=10, mp=cast("Any", True)),
        lambda: UdfExpr(fn=lambda x: float(x[-1]), inputs=(close,), params=(), window=10, warmup=5),
        lambda: UdfExpr(
            fn=lambda x: float(x[-1]),
            inputs=(close,),
            params=(),
            window=10,
            warmup=5,
            min_periods=11,
        ),
        lambda: UdfExpr(
            fn=lambda x: float(x[-1]),
            inputs=(close,),
            params=(),
            window=10,
            warmup=4,
            min_periods=5,
        ),
        lambda: StreamingUdf(lambda x: float(x[-1]), num_inputs=1, window=10, min_periods=0),
        lambda: StreamingUdf(lambda x: float(x[-1]), num_inputs=1, window=10, min_periods=11),
        lambda: StreamingUdf(lambda x: float(x[-1]), num_inputs=1, window=10, warmup=5),
    ]
    for fn in bad_defs:
        with pytest.raises(InvalidExprError):
            fn()


def test_indicator_min_periods_early_firing_and_transition_to_full_window() -> None:
    seen_lengths_49: list[int] = []
    seen_writeable_49: list[bool] = []

    @indicator(window=49, min_periods=1)
    def prefix_sum_49(x: np.ndarray) -> float:
        seen_lengths_49.append(int(x.shape[0]))
        seen_writeable_49.append(bool(x.flags.writeable))
        return float(np.sum(x))

    ev49 = StreamingUdf.from_expr(prefix_sum_49(close))
    vals = [float(i + 1) for i in range(60)]
    outs49 = [ev49.update(v) for v in vals]

    # Length grows 1, 2, ..., 49, then caps at 49
    assert seen_lengths_49 == [min(i + 1, 49) for i in range(60)]
    assert not any(seen_writeable_49)
    for i in range(60):
        lo_i = max(0, i - 48)
        assert outs49[i] == pytest.approx(sum(vals[lo_i : i + 1]))

    # Multi-input @indicator(window=96, min_periods=16) with NaN gating
    seen_lengths_96: list[int] = []

    @indicator(window=96, min_periods=16)
    def spread_mean_96(h: np.ndarray, l_: np.ndarray) -> float:
        assert h.shape == l_.shape
        seen_lengths_96.append(int(h.shape[0]))
        return float(np.mean(h - l_))

    ev96 = StreamingUdf.from_expr(spread_mean_96(high, low))
    assert math.isnan(ev96.update(math.nan, 1.0))
    assert ev96.valid_count == 0

    n_bars = 110
    h_vals = [100.0 + 2.0 * (i + 1) for i in range(n_bars)]
    l_vals = [100.0 + 1.0 * (i + 1) for i in range(n_bars)]
    outs96 = [ev96.update(h_vals[i], l_vals[i]) for i in range(n_bars)]

    # Bars 0..14 (valid_count 1..15) return NaN; bar 15 (valid_count 16) fires with len 16
    assert all(math.isnan(outs96[i]) for i in range(15))
    assert seen_lengths_96 == [min(c, 96) for c in range(16, n_bars + 1)]
    for i in range(15, n_bars):
        lo_i = max(0, i - 95)
        expected_mean = sum(h_vals[j] - l_vals[j] for j in range(lo_i, i + 1)) / (i - lo_i + 1)
        assert outs96[i] == pytest.approx(expected_mean)


def test_indicator_min_periods_save_load_checkpoint_parity() -> None:
    inst = _make_linear_perp("BTCUSDT")

    @indicator(window=96, min_periods=16)
    def weighted_tail(x: np.ndarray) -> float:
        w = np.arange(1, x.shape[0] + 1, dtype=np.float64)
        return float(np.dot(w, x) / np.sum(w))

    @indicator(window=49, min_periods=1)
    def expanding_len(x: np.ndarray) -> float:
        return float(x.shape[0])

    n_bars = 120
    closes = [100.0 + 0.5 * i + 3.0 * math.sin(i * 0.25) for i in range(n_bars)]
    full_bars = _make_bars(inst, closes)

    spec = (
        Strategy("mp_checkpoint")
        .long(enter=close < 0.0, exit=close < 0.0)
        .size(pct_equity=0.1)
        .watch(w96=weighted_tail(close), len49=expanding_len(close))
    )

    ref_strat = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    ref_res = _run_engine(ref_strat, instruments=[inst], bars=full_bars)
    ref_w96 = [float(r["w96"]) for r in ref_res["watched"]]
    ref_len49 = [float(r["len49"]) for r in ref_res["watched"]]

    # Sanity check ref values: NaN on bars 0..14, finite from bar 15 onward; len49 grows 1..49
    assert all(math.isnan(v) for v in ref_w96[:15])
    assert all(math.isfinite(v) for v in ref_w96[15:])
    assert ref_len49[:55] == [float(min(i + 1, 49)) for i in range(55)]

    # Verify exact checkpoint parity at 3 distinct phases:
    #   cut=10  (before min_periods=16 reached)
    #   cut=30  (mid-expanding: 16 <= 30 < 96)
    #   cut=105 (after full window=96 ring wrap)
    for cut in (10, 30, 105):
        s1 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
        res1 = _run_engine(s1, instruments=[inst], bars=full_bars[:cut])
        blob = s1.save()

        s2 = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
        s2.load(blob)
        res2 = _run_engine(s2, instruments=[inst], bars=full_bars[cut:])

        got_w96 = [float(r["w96"]) for r in res1["watched"]] + [
            float(r["w96"]) for r in res2["watched"]
        ]
        got_len49 = [float(r["len49"]) for r in res1["watched"]] + [
            float(r["len49"]) for r in res2["watched"]
        ]
        np.testing.assert_allclose(got_w96, ref_w96, rtol=1e-13, atol=1e-13, equal_nan=True)
        np.testing.assert_allclose(got_len49, ref_len49, rtol=1e-13, atol=1e-13, equal_nan=True)


# ============================================================================
# 3. Typed Strategy.compile(...) -> NaughtyStrategy
# ============================================================================


def test_strategy_compile_return_type_is_naughty_strategy() -> None:
    inst = _make_linear_perp("BTCUSDT")
    spec = Strategy("typed_compile").long(enter=close > 100.0).size(pct_equity=0.1)
    compiled: NaughtyStrategy = spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    assert isinstance(compiled, NaughtyStrategy)
    assert isinstance(compiled.naughty_diagnostics(), dict)
    assert compiled.naughty_watched_records() == []
