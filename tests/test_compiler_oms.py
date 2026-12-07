"""End-to-end compiler, flat-slot tape, sync barrier, and Nautilus v2 OMS tests."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, cast

import numpy as np
import pytest
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import Clock, Environment
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.live import LiveNode
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarAggregation,
    BarType,
    ClientOrderId,
    ContingencyType,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    InstrumentId,
    Money,
    OmsType,
    OrderDenied,
    OrderSide,
    OrderStatus,
    OrderType,
    Price,
    Quantity,
    Symbol,
    TimeInForce,
    TraderId,
    Venue,
)

import naughty.cs  # noqa: F401  # Registers Expr.cs CrossSection namespace
from conftest import (
    HOUR_NS as _HOUR_NS,
)
from conftest import (
    T0_NS as _T0_NS,
)
from conftest import (
    make_bars as _make_bars,
)
from conftest import (
    make_linear_perp as _make_linear_perp,
)
from conftest import (
    run_engine as _run_engine,
)
from naughty.compiler import (
    BarrierFSM,
    BarrierPhase,
    FrozenRiskSpec,
    LifecycleState,
    NaughtyStrategy,
    RebalancePhase,
    StopCooldownState,
    compile_strategy,
)
from naughty.compiler.oms_mode_a import _PreparedEntryLeg
from naughty.expr import (
    InvalidExprError,
    all_of,
    close,
    high,
    hold,
    low,
    not_,
    open_,
    volume,
    when,
)
from naughty.strategy import (
    Order,
    PriceRuleKind,
    StopAnchor,
    Strategy,
)
from naughty.ta import (
    adx,
    atr,
    bbands,
    ema,
    indicator,
    macd,
    ret,
    ret_vol,
    rolling_max,
    rolling_min,
    rsi,
    sma,
    std,
    stoch,
    zscore,
)

_FOUR_HOUR_NS = 4 * _HOUR_NS


def _make_inverse_perp(
    symbol: str = "BTCUSD",
    venue_name: str = "BITMEX",
    *,
    multiplier: float = 100.0,
) -> CryptoPerpetual:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    btc = Currency.from_str("BTC")
    usd = Currency.from_str("USD")
    return CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=btc,
        quote_currency=usd,
        settlement_currency=btc,
        is_inverse=True,
        price_precision=1,
        size_precision=0,
        price_increment=Price.from_str("0.5"),
        size_increment=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
        multiplier=Quantity.from_int(int(multiplier)),
        min_quantity=Quantity.from_int(1),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def _make_spot_pair(
    symbol: str = "BTCUSDT",
    venue_name: str = "BINANCE",
    *,
    min_notional: float = 10.0,
) -> CurrencyPair:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    base_code = symbol[:-4] if symbol.endswith("USDT") else symbol
    usdt = Currency.from_str("USDT")
    return CurrencyPair(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(base_code),
        quote_currency=usdt,
        price_precision=2,
        size_precision=4,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.0001"),
        ts_event=0,
        ts_init=0,
        min_quantity=Quantity.from_str("0.0001"),
        min_notional=Money(min_notional, usdt),
    )


# ============================================================================
# 1. Compiler Validation & Explicit BarrierFSM Unit Tests
# ============================================================================


def test_compile_strategy_input_validation() -> None:
    s = Strategy("valid").long(enter=close > 100.0, exit=close < 90.0).size(pct_equity=0.1)

    with pytest.raises(InvalidExprError, match="Strategy instance"):
        compile_strategy(
            cast("Any", "not_a_strategy"), instruments=["BTCUSDT.BINANCE"], timeframe="1h"
        )

    with pytest.raises(InvalidExprError, match="missing_bar"):
        compile_strategy(
            s,
            instruments=["BTCUSDT.BINANCE"],
            timeframe="1h",
            missing_bar=cast("Any", "bad"),
        )

    for bad_grace in (-1, True):
        with pytest.raises(InvalidExprError, match="sync_grace_ms"):
            compile_strategy(
                s,
                instruments=["BTCUSDT.BINANCE"],
                timeframe="1h",
                sync_grace_ms=cast("Any", bad_grace),
            )

    for bad_timeout in (-5, True):
        with pytest.raises(InvalidExprError, match="rebalance_timeout_ms"):
            compile_strategy(
                s,
                instruments=["BTCUSDT.BINANCE"],
                timeframe="1h",
                rebalance_timeout_ms=cast("Any", bad_timeout),
            )

    with pytest.raises(InvalidExprError, match="is_live"):
        compile_strategy(
            s,
            instruments=["BTCUSDT.BINANCE"],
            timeframe="1h",
            is_live=cast("Any", "yes"),
        )

    with pytest.raises(InvalidExprError, match="strategy_id"):
        compile_strategy(s, instruments=["BTCUSDT.BINANCE"], timeframe="1h", strategy_id="   ")

    # strategy_id normalization appends "-001" when no hyphen is present, preserves explicit tag
    s_auto = compile_strategy(s, instruments=["BTCUSDT.BINANCE"], timeframe="1h", strategy_id="MOM")
    s_explicit = compile_strategy(
        s, instruments=["BTCUSDT.BINANCE"], timeframe="1h", strategy_id="MOM-007"
    )
    assert str(s_auto.strategy_id) == "MOM-001"
    assert str(s_explicit.strategy_id) == "MOM-007"


def test_barrier_fsm_backtest_early_cancel_live_grace_and_ts_advance() -> None:
    clock = Clock.new_test()
    clock.set_time(_T0_NS)

    # 1. Backtest mode: 2 symbols; sym 0 sets ts_event + 1 alert, sym 1 cancels & flushes!
    bt_barrier = BarrierFSM(
        tf_ns=(_HOUR_NS,),
        base_tf_idx=0,
        num_symbols=2,
        sync_grace_ms=250,
        is_live=False,
    )
    assert bt_barrier.ctx.phase is BarrierPhase.IDLE

    batches_0 = bt_barrier.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=_T0_NS,
        ohlcv=(100.0, 101.0, 99.0, 100.0, 10.0),
        now_ns=_T0_NS,
        clock=clock,
        alert_cb=lambda _ev: None,
    )
    assert batches_0 == ()
    assert bt_barrier.ctx.phase is BarrierPhase.COLLECTING
    alert_name = f"naughty_flush_{_T0_NS}"
    assert alert_name in clock.timer_names()
    assert clock.next_time_ns(alert_name) == _T0_NS + 1

    # Stale alert name is ignored cleanly while COLLECTING
    assert bt_barrier.on_alert("naughty_flush_stale", clock) is None
    assert bt_barrier.ctx.phase is BarrierPhase.COLLECTING

    batches_1 = bt_barrier.on_bar(
        tf_idx=0,
        sym_idx=1,
        ts_event=_T0_NS,
        ohlcv=(50.0, 51.0, 49.0, 50.0, 20.0),
        now_ns=_T0_NS,
        clock=clock,
        alert_cb=lambda _ev: None,
    )
    assert len(batches_1) == 1
    assert batches_1[0].ts_event == _T0_NS
    assert bt_barrier.ctx.phase is BarrierPhase.FLUSHED
    # Early arrival of all expected feeds MUST cancel the one-shot alert!
    assert alert_name not in clock.timer_names()

    # Advancing ts_event while COLLECTING flushes the older batch and starts collecting the newer
    t1 = _T0_NS + _HOUR_NS
    t2 = _T0_NS + 2 * _HOUR_NS
    assert (
        bt_barrier.on_bar(
            tf_idx=0,
            sym_idx=0,
            ts_event=t1,
            ohlcv=(101.0, 102.0, 100.0, 101.0, 5.0),
            now_ns=t1,
            clock=clock,
            alert_cb=lambda _ev: None,
        )
        == ()
    )
    adv_batches = bt_barrier.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=t2,
        ohlcv=(102.0, 103.0, 101.0, 102.0, 6.0),
        now_ns=t2,
        clock=clock,
        alert_cb=lambda _ev: None,
    )
    assert len(adv_batches) == 1
    assert adv_batches[0].ts_event == t1
    assert set(adv_batches[0].bars.keys()) == {(0, 0)}
    assert bt_barrier.ctx.phase is BarrierPhase.COLLECTING
    assert bt_barrier.ctx.active_ts_event == t2

    # flush_pending drains remaining COLLECTING batch and cancels its timer; second call is None
    pending = bt_barrier.flush_pending(clock)
    assert pending is not None and pending.ts_event == t2
    assert f"naughty_flush_{t2}" not in clock.timer_names()
    assert bt_barrier.flush_pending(clock) is None

    # 2. Live mode: anchors grace alert to first_arrival_ns + sync_grace_ms * 1_000_000
    live_clock = Clock.new_test()
    first_arrival = _T0_NS + 80_000_000  # 80ms after bar close
    live_clock.set_time(first_arrival)
    live_barrier = BarrierFSM(
        tf_ns=(_HOUR_NS,),
        base_tf_idx=0,
        num_symbols=2,
        sync_grace_ms=250,
        is_live=True,
    )
    b_live = live_barrier.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=_T0_NS,
        ohlcv=(100.0, 101.0, 99.0, 100.0, 5.0),
        now_ns=first_arrival,
        clock=live_clock,
        alert_cb=lambda _ev: None,
    )
    assert b_live == ()
    assert live_barrier.ctx.phase is BarrierPhase.COLLECTING
    assert live_clock.next_time_ns(alert_name) == first_arrival + 250 * 1_000_000

    # Grace timer fires before sym 1 arrives -> flushes with only sym 0
    flushed = live_barrier.on_alert(alert_name, live_clock)
    assert flushed is not None
    assert flushed.ts_event == _T0_NS
    assert set(flushed.bars.keys()) == {(0, 0)}
    assert live_barrier.ctx.phase is BarrierPhase.FLUSHED

    # Late bar for sym 1 arrives after FLUSHED -> increments late_bars without re-evaluating!
    late_res = live_barrier.on_bar(
        tf_idx=0,
        sym_idx=1,
        ts_event=_T0_NS,
        ohlcv=(50.0, 51.0, 49.0, 50.0, 8.0),
        now_ns=first_arrival + 400_000_000,
        clock=live_clock,
        alert_cb=lambda _ev: None,
    )
    assert late_res == ()
    assert live_barrier.late_bars == 1
    assert live_barrier.ctx.phase is BarrierPhase.FLUSHED

    # 3. Live mode with sync_grace_ms=0 flushes immediately without scheduling a timer
    zero_grace = BarrierFSM(
        tf_ns=(_HOUR_NS,),
        base_tf_idx=0,
        num_symbols=2,
        sync_grace_ms=0,
        is_live=True,
    )
    imm = zero_grace.on_bar(
        tf_idx=0,
        sym_idx=0,
        ts_event=_T0_NS,
        ohlcv=(100.0, 101.0, 99.0, 100.0, 5.0),
        now_ns=first_arrival,
        clock=live_clock,
        alert_cb=lambda _ev: None,
    )
    assert len(imm) == 1
    assert imm[0].ts_event == _T0_NS
    assert alert_name not in live_clock.timer_names()


# ============================================================================
# 2. Mode A OMS Lifecycle Tests
# ============================================================================


def test_mode_a_market_risk_pct_oco_sl_tp_and_on_reset_lockout() -> None:
    """Verify risk_pct sizing, sl_anchor='fill_price' OCO [sl, tp], and reenter='on_reset'."""
    inst = _make_linear_perp("BTCUSDT", multiplier=2.0)
    strat_spec = (
        Strategy("risk_oco_lockout")
        .long(enter=close > 100.0, exit=close < 80.0, reenter="on_reset")
        .size(risk_pct=0.01, max_gross=2.0)
        .stop_loss(offset=10.0, sl_anchor="fill_price")
        .take_profit(offset=20.0)
    )
    compiled = strat_spec.compile(instruments={"BTCUSDT": inst.id}, timeframe="1h")
    assert isinstance(compiled, NaughtyStrategy)

    # Bar 1: close=105 (>100) -> enters BUY at 105.
    #   equity=100,000, risk_pct=0.01 => $1,000 risk.
    #   stop_distance=10, multiplier=2.0 => $20 loss per contract => qty = 1000 / 20 = 50.0!
    #   OCO spawned at SL=95, TP=125.
    # Bar 2: high=128 hits TP=125 -> position closes (+20 * 50 * 2 = +$2,000), OCO cancels SL!
    #   close=122 (>100 STILL True!) -> MUST stay in FLAT_LOCKOUT, zero new entry on Bar 2!
    # Bar 3: close=115 (>100 STILL True!) -> still locked out!
    # Bar 4: close=98 (<=100 False!) -> unlocks FLAT_LOCKOUT -> FLAT_READY!
    # Bar 5: close=104 (>100 True!) -> re-enters BUY! SL=94, TP=124.
    # Bar 6: low=90 hits SL=94 -> stop_hits == 1! close=92 (<=100 False) -> unlocks to FLAT_READY!
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 106.0, 99.0, 105.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 105.0, 128.0, 104.0, 122.0, 1_000.0),
        (_T0_NS + 3 * _HOUR_NS, 122.0, 123.0, 114.0, 115.0, 1_000.0),
        (_T0_NS + 4 * _HOUR_NS, 115.0, 116.0, 97.0, 98.0, 1_000.0),
        (_T0_NS + 5 * _HOUR_NS, 98.0, 105.0, 98.0, 104.0, 1_000.0),
        (_T0_NS + 6 * _HOUR_NS, 104.0, 105.0, 90.0, 92.0, 1_000.0),
    ]
    res = _run_engine(compiled, instruments=[inst], bars=_make_bars(inst, rows), capital=100_000.0)

    diag = res["diagnostics"]
    assert diag["tp_hits"] == 1
    assert diag["stop_hits"] == 1
    assert len(res["positions"]) == 2

    first_pos, second_pos = res["positions"]
    assert float(first_pos.peak_qty.as_double()) == pytest.approx(50.0)
    assert float(first_pos.realized_pnl.as_double()) == pytest.approx(2_000.0)
    # Second trade sized on updated equity = 102,000 -> risk = 1,020 -> qty = 1020 / 20 = 51.0!
    assert float(second_pos.peak_qty.as_double()) == pytest.approx(51.0)
    assert float(second_pos.realized_pnl.as_double()) == pytest.approx(-1_020.0)
    assert res["final_equity"] == pytest.approx(100_980.0)

    # Verify sibling OCO orders were canceled cleanly (zero lingering open orders)
    canceled_orders = [o for o in res["orders"] if o.status is OrderStatus.CANCELED]
    assert len(canceled_orders) == 2
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY


def test_mode_a_inverse_perp_risk_pct_sizing() -> None:
    """Verify inverse contract multiplier & inverse risk_pct sizing in settlement BTC."""
    inst = _make_inverse_perp("BTCUSD", multiplier=100.0)
    strat_spec = (
        Strategy("inverse_risk")
        .long(enter=close > 10_000.0, exit=close < 5_000.0)
        .size(risk_pct=0.02, max_gross=2.0)
        .stop_loss(pct=0.10)
    )
    compiled = compile_strategy(strat_spec, instruments={"BTCUSD": inst.id}, timeframe="1h")
    # Capital = 10 BTC. Entry at 10,000, SL = 9,000 (stop_dist = 1,000).
    # Inverse loss per contract = 100 * 1000 / (10000 * 9000) = 1 / 900 BTC.
    # Risk budget = 10 * 0.02 = 0.2 BTC => raw_qty = 0.2 / (1/900) = 180 contracts!
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 10_000.0, 10_200.0, 9_950.0, 10_100.0, 5_000.0),
        (_T0_NS + 2 * _HOUR_NS, 10_100.0, 10_150.0, 8_900.0, 9_000.0, 5_000.0),
    ]
    res = _run_engine(
        compiled,
        instruments=[inst],
        bars=_make_bars(inst, rows),
        capital=10.0,
        base_currency_code="BTC",
    )
    assert len(res["positions"]) == 1
    # At entry_px=10,100, sl_px=9,090: loss/unit = 100 * 1010 / (10100 * 9090) = 1/909 BTC
    # qty = floor(0.2 * 909) = 181 contracts!
    assert float(res["positions"][0].peak_qty.as_double()) == pytest.approx(181.0)
    assert res["diagnostics"]["stop_hits"] == 1


def test_mode_a_post_only_rejection_and_3b_expiry_never_lock_out() -> None:
    """Verify unfilled post_only rejections and unfilled '3b' expiries transition to FLAT_READY."""
    inst = _make_linear_perp("ETHUSDT")
    # Custom limit price rule: on bar 1 (open == 95), bid above close (105 -> crosses -> rejected!).
    # On bars 2+, bid 5 below close (passive -> rests for 3 bars, expires, re-quotes, then fills!).
    limit_level = when(open_ < 96.0, close + 5.0).otherwise(close - 5.0)
    strat_spec = (
        Strategy("post_only_expire")
        .long(
            enter=close > 90.0,  # Continuously True across ALL bars!
            exit=close > 200.0,
            order=Order.limit(at=limit_level, post_only=True, expire="3b"),
            reenter="on_reset",
        )
        .size(pct_equity=0.10)
    )
    compiled = compile_strategy(strat_spec, instruments={"ETHUSDT": inst.id}, timeframe="1h")

    # Bar 1: open=95, close=100 -> limit BUY @ 105 (post_only) -> REJECTED! Must stay FLAT_READY!
    # Bar 2: open=100, close=100 -> submits passive limit BUY @ 95 (bars_elapsed=0).
    # Bar 3: low=98 (no fill, bars_elapsed=1).
    # Bar 4: low=98 (no fill, bars_elapsed=2).
    # Bar 5: low=98 (no fill, bars_elapsed=3 -> CANCELED at 3b expiry! Must return to FLAT_READY!).
    # Bar 6: close=100 -> immediately re-submits limit BUY @ 95 because NOT locked out!
    # Bar 7: low=94 -> FILLS limit BUY @ 95!
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 95.0, 101.0, 95.0, 100.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1_000.0),
        (_T0_NS + 3 * _HOUR_NS, 100.0, 101.0, 98.0, 100.0, 1_000.0),
        (_T0_NS + 4 * _HOUR_NS, 100.0, 101.0, 98.0, 100.0, 1_000.0),
        (_T0_NS + 5 * _HOUR_NS, 100.0, 101.0, 98.0, 100.0, 1_000.0),
        (_T0_NS + 6 * _HOUR_NS, 100.0, 101.0, 98.0, 100.0, 1_000.0),
        (_T0_NS + 7 * _HOUR_NS, 100.0, 102.0, 94.0, 101.0, 1_000.0),
    ]
    res = _run_engine(compiled, instruments=[inst], bars=_make_bars(inst, rows))

    rejected = [o for o in res["orders"] if o.status is OrderStatus.REJECTED]
    canceled = [o for o in res["orders"] if o.status is OrderStatus.CANCELED]
    filled = [o for o in res["orders"] if o.status is OrderStatus.FILLED]

    assert len(rejected) == 1
    assert len(canceled) == 1
    assert len(filled) == 1
    assert float(filled[0].avg_px) == pytest.approx(95.0)
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED


def test_mode_a_partial_limit_fill_resizes_oco_and_expires_remainder() -> None:
    """Verify partial limit fills spawn/resize OCO bracket and expire unfilled entry remainder."""
    inst = _make_linear_perp("ETHUSDT")
    strat = compile_strategy(
        Strategy("partial_fill_oco")
        .long(
            enter=close > 90.0,
            exit=close < 50.0,
            order=Order.limit(at=95.0, post_only=True, expire="2b"),
            reenter="on_reset",
        )
        .size(pct_equity=0.10)
        .stop_loss(offset=10.0)
        .take_profit(offset=15.0),
        instruments={"ETHUSDT": inst.id},
        timeframe="1h",
    )

    # Bar 1: submits limit BUY ~105.263 ETH @ 95.0
    # Bar 2: low=94.0 with small volume=40.0 -> partially fills slice (~10.0 ETH), spawns OCO!
    # Bar 3: low=98.0 (no extra fill, expire='2b' reached -> cancels unfilled entry remainder,
    #        while keeping OPEN_PROTECTED & resting OCO on the filled slice!)
    # Bar 4: high=112.0 with volume=1000.0 -> hits TP=110.0 on the filled slice -> FLAT_LOCKOUT!
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 101.0, 94.0, 100.0, 40.0),
        (_T0_NS + 3 * _HOUR_NS, 100.0, 101.0, 98.0, 100.0, 1_000.0),
        (_T0_NS + 4 * _HOUR_NS, 100.0, 112.0, 100.0, 108.0, 1_000.0),
    ]
    res = _run_engine(strat, instruments=[inst], bars=_make_bars(inst, rows))
    assert res["diagnostics"]["tp_hits"] == 1
    assert res["net_positions"][str(inst.id)] == pytest.approx(0.0)
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT


def test_mode_a_trailing_stop_pct_and_offset_with_sibling_cleanup() -> None:
    """Verify bar-only trailing_stop (pct and price offset) and sibling SL/TP cancellation."""
    inst = _make_linear_perp("SOLUSDT")

    # 1. Percentage trailing stop (5% = 0.05) on bar-only BacktestEngine
    trail_pct = compile_strategy(
        Strategy("trail_pct")
        .long(enter=close > 100.0, exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .trailing_stop(pct=0.05),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    trail_rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 102.0, 99.0, 101.0, 5_000.0),
        (_T0_NS + 2 * _HOUR_NS, 101.0, 120.0, 101.0, 119.0, 5_000.0),
        (_T0_NS + 3 * _HOUR_NS, 119.0, 119.5, 112.0, 113.0, 5_000.0),
    ]
    res_pct = _run_engine(trail_pct, instruments=[inst], bars=_make_bars(inst, trail_rows))
    assert res_pct["diagnostics"]["trail_hits"] == 1
    assert float(res_pct["positions"][0].avg_px_close) == pytest.approx(114.0)

    # 2. Price-offset trailing stop combined with SL/TP cancels resting OCO siblings on fill
    trail_off = compile_strategy(
        Strategy("trail_offset_combo")
        .long(enter=close > 100.0, exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .stop_loss(offset=20.0)
        .take_profit(offset=50.0)
        .trailing_stop(offset=4.0),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    res_off = _run_engine(trail_off, instruments=[inst], bars=_make_bars(inst, trail_rows))
    assert res_off["diagnostics"]["trail_hits"] == 1
    assert res_off["diagnostics"]["stop_hits"] == 0
    assert float(res_off["positions"][0].avg_px_close) == pytest.approx(116.0)
    canceled = [o for o in res_off["orders"] if o.status is OrderStatus.CANCELED]
    assert len(canceled) == 2


def test_mode_a_max_hold_bars_and_wall_clock() -> None:
    """Verify both bar-count ('5b') and wall-clock ('3h') max_hold exits."""
    inst = _make_linear_perp("SOLUSDT")
    rows = [(_T0_NS + i * _HOUR_NS, 101.0, 103.0, 100.0, 102.0 + i, 50.0) for i in range(1, 9)]

    mh_bars = compile_strategy(
        Strategy("max_hold_5b")
        .long(enter=close > 100.0, exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.10)
        .max_hold("5b"),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    res_b = _run_engine(mh_bars, instruments=[inst], bars=_make_bars(inst, rows))
    assert res_b["diagnostics"]["max_hold_exits"] == 1
    assert len(res_b["positions"]) == 1
    assert int(res_b["positions"][0].duration_ns) == 5 * _HOUR_NS

    mh_wall = compile_strategy(
        Strategy("max_hold_3h")
        .long(enter=close > 100.0, exit=close > 999.0, reenter="on_reset")
        .size(pct_equity=0.10)
        .max_hold("3h"),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    res_w = _run_engine(mh_wall, instruments=[inst], bars=_make_bars(inst, rows))
    assert res_w["diagnostics"]["max_hold_exits"] == 1
    assert len(res_w["positions"]) == 1
    assert int(res_w["positions"][0].duration_ns) == 3 * _HOUR_NS


def test_mode_a_on_opposite_reverse_and_ignore() -> None:
    """Verify on_opposite='reverse' flips sides with OCO cleanup while 'ignore' stays long."""
    inst = _make_linear_perp("SOLUSDT")
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 108.0, 100.0, 107.0, 50.0),
        (_T0_NS + 2 * _HOUR_NS, 107.0, 107.0, 92.0, 93.0, 50.0),
        (_T0_NS + 3 * _HOUR_NS, 93.0, 109.0, 93.0, 108.0, 50.0),
    ]

    rev_strat = compile_strategy(
        Strategy("stop_and_reverse")
        .long(
            enter=close > 105.0,
            exit=close < 95.0,
            reenter="immediate",
            on_opposite="reverse",
        )
        .short(
            enter=close < 95.0,
            exit=close > 105.0,
            reenter="immediate",
            on_opposite="reverse",
        )
        .size(pct_equity=0.20)
        .stop_loss(pct=0.25)
        .take_profit(pct=0.50),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    rev_res = _run_engine(rev_strat, instruments=[inst], bars=_make_bars(inst, rows))
    assert rev_res["diagnostics"]["signal_exits"] == 2
    assert [str(p.entry.name) for p in rev_res["positions"]] == ["BUY", "SELL", "BUY"]
    assert rev_res["net_positions"][str(inst.id)] > 0.0

    # With on_opposite="ignore" and no long exit, short signal on Bar 2 is ignored
    ign_strat = compile_strategy(
        Strategy("ignore_opposite")
        .long(enter=close > 105.0, exit=close < 10.0, on_opposite="ignore")
        .short(enter=close < 95.0, exit=close > 200.0, on_opposite="ignore")
        .size(pct_equity=0.20),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    ign_res = _run_engine(ign_strat, instruments=[inst], bars=_make_bars(inst, rows))
    assert len(ign_res["positions"]) == 1
    assert str(ign_res["positions"][0].entry.name) == "BUY"
    assert ign_res["net_positions"][str(inst.id)] > 0.0


def test_mode_a_limit_price_atomic_bracket() -> None:
    """Verify sl_anchor='limit_price' atomic OrderFactory.bracket anchors SL/TP to limit price."""
    inst = _make_linear_perp("SOLUSDT")
    brk_strat = compile_strategy(
        Strategy("limit_bracket")
        .long(
            enter=close > 99.0,
            exit=close < 50.0,
            order=Order.limit(offset=2.0),
            reenter="on_reset",
        )
        .size(pct_equity=0.20)
        .stop_loss(offset=5.0, sl_anchor="limit_price")
        .take_profit(offset=10.0),
        instruments={"SOLUSDT": inst.id},
        timeframe="1h",
    )
    brk_rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.5, 100.0, 50.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 101.0, 97.0, 99.0, 50.0),
        (_T0_NS + 3 * _HOUR_NS, 99.0, 110.0, 99.0, 109.0, 50.0),
    ]
    brk_res = _run_engine(brk_strat, instruments=[inst], bars=_make_bars(inst, brk_rows))
    assert brk_res["diagnostics"]["tp_hits"] == 1
    assert float(brk_res["positions"][0].avg_px_open) == pytest.approx(98.0)
    assert float(brk_res["positions"][0].avg_px_close) == pytest.approx(108.0)


def test_mode_a_multi_asset_max_slots_rank_by_and_tiebreak() -> None:
    """Verify descending rank_by selection and deterministic InstrumentId tie-breaking."""
    insts = [
        _make_linear_perp("AAAUSDT"),
        _make_linear_perp("BBBUSDT"),
        _make_linear_perp("CCCUSDT"),
        _make_linear_perp("DDDUSDT"),
    ]
    imap = {inst.id.symbol.value: inst.id for inst in insts}

    # Rank by volume: CCC=500 (#1), AAA=300 & BBB=300 (tie -> AAAUSDT < BBBUSDT wins #2), DDD=100
    strat = compile_strategy(
        Strategy("ranked_slots")
        .long(enter=close > 50.0, exit=close < 10.0)
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=volume),
        instruments=imap,
        timeframe="1h",
    )

    bars: list[Bar] = []
    vols = {"AAAUSDT": 300.0, "BBBUSDT": 300.0, "CCCUSDT": 500.0, "DDDUSDT": 100.0}
    for inst in insts:
        sym = inst.id.symbol.value
        bars.extend(_make_bars(inst, [(_T0_NS + _HOUR_NS, 100.0, 102.0, 99.0, 100.0, vols[sym])]))

    res = _run_engine(strat, instruments=insts, bars=bars, capital=100_000.0)
    opened_syms = sorted(sym for sym, qty in res["net_positions"].items() if abs(qty) > 0.0)
    assert opened_syms == ["AAAUSDT.BINANCE", "CCCUSDT.BINANCE"]
    # Each slot gets max_gross / max_slots = 0.5 * 100,000 = $50,000 -> 500 units @ $100
    assert res["net_positions"]["CCCUSDT.BINANCE"] == pytest.approx(500.0)
    assert res["net_positions"]["AAAUSDT.BINANCE"] == pytest.approx(500.0)


# ============================================================================
# 3. Mode B Cross-Sectional, Two-Phase Rebalancer, Stop Cooldown & Pair Spread
# ============================================================================


def test_mode_b_two_phase_sell_before_buy_on_unlevered_cash_account() -> None:
    """Verify Phase 1 sells free cash BEFORE Phase 2 buys on a 1x CashAccount (zero borrow)."""
    inst_a = _make_spot_pair("BTCUSDT")
    inst_b = _make_spot_pair("ETHUSDT")
    imap = {"BTCUSDT": inst_a.id, "ETHUSDT": inst_b.id}

    # Allocate 95% long to whichever symbol has higher 1-bar return via .cs.top(1)
    top_winner = close.ret(1).cs.top(1).as_float() * 0.95
    strat = compile_strategy(
        Strategy("cash_rotation").universe(where=volume > 10.0).weights(top_winner, drift=0.05),
        instruments=imap,
        timeframe="1h",
    )

    # Bar 1: warmup for ret(1)
    # Bar 2: BTC +10%, ETH -5% -> buys 95% BTC ($95,000), only ~$5,000 cash left!
    # Bar 3: BTC flat, ETH +20% -> rotates 95% from BTC into ETH!
    #   Without Phase 1 sell-before-buy, buying $95k of ETH with $5k free cash on CashAccount
    #   would be DENIED! With two-phase FSM, BTC sells to 0 FIRST, then ETH buys cleanly!
    # Bar 4: ETH volume drops to 1.0 (excluded by universe(where=volume > 10)!) -> ETH weight=0.0!
    bars_a = _make_bars(
        inst_a,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 5_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 110.0, 100.0, 110.0, 5_000.0),
            (_T0_NS + 3 * _HOUR_NS, 110.0, 110.0, 110.0, 110.0, 5_000.0),
            (_T0_NS + 4 * _HOUR_NS, 110.0, 110.0, 110.0, 110.0, 5.0),
        ],
    )
    bars_b = _make_bars(
        inst_b,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 5_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 95.0, 95.0, 5_000.0),
            (_T0_NS + 3 * _HOUR_NS, 95.0, 114.0, 95.0, 114.0, 5_000.0),
            (_T0_NS + 4 * _HOUR_NS, 114.0, 115.0, 114.0, 115.0, 1.0),
        ],
    )

    res = _run_engine(
        strat,
        instruments=[inst_a, inst_b],
        bars=[*bars_a, *bars_b],
        capital=100_000.0,
        account_type=AccountType.CASH,
    )
    denied = [o for o in res["orders"] if o.status is OrderStatus.DENIED]
    rejected = [o for o in res["orders"] if o.status is OrderStatus.REJECTED]
    assert denied == []
    assert rejected == []
    assert res["diagnostics"]["rebalances"] == 3
    assert strat.rebalancer_fsm.ctx.phase is RebalancePhase.IDLE
    # On Bar 4 both BTC and ETH had volume <= 10 -> excluded -> closed to flat!
    assert res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    assert res["net_positions"]["ETHUSDT.BINANCE"] == pytest.approx(0.0)


def test_mode_b_cs_factor_portfolio_and_emergency_stop_cooldown() -> None:
    """Verify .cs pipeline + Mode B emergency .stop_loss(cooldown='next_rebalance')."""
    insts = [_make_linear_perp(s) for s in ("AUSDT", "BUSDT", "CUSDT", "DUSDT")]
    imap = {inst.id.symbol.value: inst.id for inst in insts}

    alpha = close.ret(1)
    weights_expr = (
        alpha.cs.winsorize(0.05).cs.zscore().cs.demean().cs.scale(gross=1.0, max_abs=0.40)
    )
    strat = compile_strategy(
        Strategy("cs_factor_stop")
        .weights(weights_expr, every="4h", drift=0.02)
        .stop_loss(pct=0.08, ref="rebalance_px", cooldown="next_rebalance"),
        instruments=imap,
        timeframe="1h",
    )

    # Build 6 hourly bars (t = 3h .. 8h; 4h rebalances at 4h and 8h):
    # At t=4h: A jumped +10%, B +2%, C -2%, D -10% -> A gets positive long weight!
    # At t=6h: A crashes -12% from its 4h rebalance_px -> breaches 8% emergency stop,
    #   closes immediately with reduce_only=True, and enters COOLDOWN_NEXT_REBALANCE!
    # At t=7h: A stays flat (0.0); at t=8h cooldown clears to ACTIVE and rebalances!
    price_paths = {
        "AUSDT": [100.0, 110.0, 109.0, 95.0, 96.0, 108.0],
        "BUSDT": [100.0, 102.0, 102.0, 102.0, 102.0, 103.0],
        "CUSDT": [100.0, 98.0, 98.0, 98.0, 98.0, 97.0],
        "DUSDT": [100.0, 90.0, 90.0, 90.0, 90.0, 89.0],
    }
    timestamps = [_T0_NS + h * _HOUR_NS for h in (3, 4, 5, 6, 7, 8)]
    all_bars: list[Bar] = []
    for inst in insts:
        sym = inst.id.symbol.value
        pxs = price_paths[sym]
        rows = [
            (ts, px, px + 0.5, px - 0.5, px, 100.0) for ts, px in zip(timestamps, pxs, strict=True)
        ]
        all_bars.extend(_make_bars(inst, rows))

    res = _run_engine(strat, instruments=insts, bars=all_bars)
    assert res["diagnostics"]["stop_hits"] == 1
    assert res["diagnostics"]["rebalances"] == 2
    # At t=8h cooldown cleared back to ACTIVE!
    assert strat.rebalancer_fsm.ctx.legs[0].state is StopCooldownState.ACTIVE
    assert res["net_positions"]["AUSDT.BINANCE"] > 0.0


def test_mode_b_dict_pair_spread_with_hold_and_basket_max_drift() -> None:
    """Verify Mode B dict multi-leg nt.hold spread, rolling_beta, and basket_max drift."""
    eth = _make_linear_perp("ETHUSDT")
    btc = _make_linear_perp("BTCUSDT")
    imap = {"ETHUSDT": eth.id, "BTCUSDT": btc.id}

    spread = close["ETHUSDT"] - close["BTCUSDT"]
    long_sp = hold(enter=spread < -5.0, exit=spread >= 0.0, on_conflict="exit")
    short_sp = hold(enter=spread > 5.0, exit=spread <= 0.0, on_conflict="exit")
    side = when(long_sp, 1.0).when(short_sp, -1.0).otherwise(0.0)
    beta_w = close["ETHUSDT"].ret(1).rolling_beta(close["BTCUSDT"].ret(1), 3)

    strat = compile_strategy(
        Strategy("eth_btc_pair")
        .weights(
            {"ETHUSDT": 0.30 * side, "BTCUSDT": -0.30 * side},
            drift=0.05,
            drift_mode="basket_max",
        )
        .watch(spread=spread, beta=beta_w),
        instruments=imap,
        timeframe="1h",
    )

    # Bar 1: ETH=94, BTC=100 (spread=-6 < -5 -> long_sp=True! Enters +30% ETH, -30% BTC)
    # Bar 2: ETH=95, BTC=100 (spread=-5, tiny price drift < 5% -> suppressed by basket_max drift!)
    # Bar 3: ETH=101, BTC=100 (spread=+1 >= 0 -> long_sp=False! Both legs close atomically to 0!)
    # Bar 4: ETH=102, BTC=100 (spread=+2, stays flat)
    eth_rows = [
        (_T0_NS + 1 * _HOUR_NS, 94.0, 95.0, 93.0, 94.0, 100.0),
        (_T0_NS + 2 * _HOUR_NS, 94.0, 96.0, 94.0, 95.0, 100.0),
        (_T0_NS + 3 * _HOUR_NS, 95.0, 102.0, 95.0, 101.0, 100.0),
        (_T0_NS + 4 * _HOUR_NS, 101.0, 103.0, 100.0, 102.0, 100.0),
    ]
    btc_rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 100.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 100.0),
        (_T0_NS + 3 * _HOUR_NS, 100.0, 101.0, 99.0, 101.0, 100.0),
        (_T0_NS + 4 * _HOUR_NS, 101.0, 102.0, 100.0, 100.0, 100.0),
    ]
    res = _run_engine(
        strat, instruments=[eth, btc], bars=[*_make_bars(eth, eth_rows), *_make_bars(btc, btc_rows)]
    )

    # Rebalanced ONLY on Bar 1 (open pair) and Bar 3 (close pair); Bar 2 drift < 0.05 skipped!
    assert res["diagnostics"]["rebalances"] == 2
    assert res["net_positions"]["ETHUSDT.BINANCE"] == pytest.approx(0.0)
    assert res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    assert res["final_equity"] > 100_000.0
    assert len(res["watched"]) == 8  # 4 timestamps * 2 tradable symbols


# ============================================================================
# 4. Multi-TF Zero-Lookahead, Subscription-Order Invariance, ffill/skip, UDF & Save/Load
# ============================================================================


def test_multi_timeframe_zero_lookahead_and_subscription_order_invariance() -> None:
    """Verify .tf('4h') holds strictly closed 4h values and is invariant to bar arrival order."""
    inst_a = _make_linear_perp("BTCUSDT")
    inst_b = _make_linear_perp("ETHUSDT")
    imap = {"BTCUSDT": inst_a.id, "ETHUSDT": inst_b.id}

    htf_close = close.tf("4h")
    htf_trend = (close > sma(2)).tf("4h")
    spec = (
        Strategy("mtf_invariance")
        .long(enter=all_of(htf_trend, close > close.lag(1)), exit=not_(htf_trend))
        .size(equal_weight=True, max_slots=2, max_gross=1.0, rank_by=close.ret(1))
        .watch(htf_c=htf_close, htf_ok=htf_trend)
    )

    # Create 12 hours of 1h bars (t = 1h .. 12h) and 3 closed 4h bars (at t = 4h, 8h, 12h)
    bars_1h_a: list[Bar] = []
    bars_1h_b: list[Bar] = []
    bars_4h_a: list[Bar] = []
    bars_4h_b: list[Bar] = []

    px_a = [100.0, 101.0, 102.0, 105.0, 106.0, 107.0, 108.0, 112.0, 111.0, 110.0, 109.0, 98.0]
    px_b = [50.0, 50.5, 51.0, 53.0, 54.0, 55.0, 56.0, 60.0, 59.0, 58.0, 57.0, 48.0]

    for i in range(12):
        ts = _T0_NS + (i + 1) * _HOUR_NS
        pa, pb = px_a[i], px_b[i]
        bars_1h_a.extend(
            _make_bars(inst_a, [(ts, pa - 0.5, pa + 1.0, pa - 1.0, pa, 100.0)], step=1)
        )
        bars_1h_b.extend(
            _make_bars(inst_b, [(ts, pb - 0.5, pb + 1.0, pb - 1.0, pb, 100.0)], step=1)
        )
        if (i + 1) % 4 == 0:
            s = i - 3
            bars_4h_a.extend(
                _make_bars(
                    inst_a,
                    [
                        (
                            ts,
                            px_a[s],
                            max(px_a[s : i + 1]) + 1.0,
                            min(px_a[s : i + 1]) - 1.0,
                            pa,
                            400.0,
                        )
                    ],
                    step=4,
                )
            )
            bars_4h_b.extend(
                _make_bars(
                    inst_b,
                    [
                        (
                            ts,
                            px_b[s],
                            max(px_b[s : i + 1]) + 1.0,
                            min(px_b[s : i + 1]) - 1.0,
                            pb,
                            400.0,
                        )
                    ],
                    step=4,
                )
            )

    # Order 1: 1h bars BEFORE 4h bars, BTC before ETH
    s1 = compile_strategy(spec, instruments=imap, timeframe="1h")
    stream_1 = sorted(
        [*bars_1h_a, *bars_1h_b, *bars_4h_a, *bars_4h_b],
        key=lambda b: (b.ts_event, 0 if b.bar_type.spec.step == 1 else 1, str(b.bar_type)),
    )
    res1 = _run_engine(s1, instruments=[inst_a, inst_b], bars=stream_1)

    # Order 2: 4h bars BEFORE 1h bars, ETH before BTC (reversed arrival at every timestamp!)
    s2 = compile_strategy(spec, instruments=imap, timeframe="1h")
    stream_2 = sorted(
        [*bars_4h_b, *bars_4h_a, *bars_1h_b, *bars_1h_a],
        key=lambda b: (
            b.ts_event,
            0 if b.bar_type.spec.step == 4 else 1,
            1 if "BTC" in str(b.bar_type) else 0,
        ),
    )
    res2 = _run_engine(s2, instruments=[inst_a, inst_b], bars=stream_2)

    # 100% subscription/arrival-order invariance!
    assert res1["final_equity"] == pytest.approx(res2["final_equity"])
    assert res1["net_positions"] == pytest.approx(res2["net_positions"])
    assert res1["diagnostics"] == res2["diagnostics"]

    btc_w1 = [r for r in res1["watched"] if r["symbol"] == "BTCUSDT"]
    btc_w2 = [r for r in res2["watched"] if r["symbol"] == "BTCUSDT"]
    for r1, r2 in zip(btc_w1, btc_w2, strict=True):
        assert r1["ts_event"] == r2["ts_event"]
        assert r1["htf_ok"] == r2["htf_ok"]
        if math.isnan(r1["htf_c"]):
            assert math.isnan(r2["htf_c"])
        else:
            assert r1["htf_c"] == pytest.approx(r2["htf_c"])

    # Verify zero lookahead on BTCUSDT:
    # Hours 1, 2, 3 (indices 0, 1, 2) BEFORE first 4h bar closes at hour 4 MUST be NaN!
    assert all(math.isnan(btc_w1[i]["htf_c"]) for i in (0, 1, 2))
    # Hour 4..7 (indices 3, 4, 5, 6) hold closed 4h value 105.0 (NOT peeking into 112.0!)
    assert [btc_w1[i]["htf_c"] for i in (3, 4, 5, 6)] == [105.0, 105.0, 105.0, 105.0]
    # Hour 8..11 hold closed 4h value 112.0, and Hour 12 updates to 98.0!
    assert [btc_w1[i]["htf_c"] for i in (7, 8, 9, 10, 11)] == [112.0, 112.0, 112.0, 112.0, 98.0]


def test_missing_bar_ffill_vs_skip_semantics() -> None:
    """Verify missing_bar='ffill' synthesizes flat bar while 'skip' emits NaN & freezes lag."""
    inst_a = _make_linear_perp("BTCUSDT")
    inst_b = _make_linear_perp("ETHUSDT")
    imap = {"BTCUSDT": inst_a.id, "ETHUSDT": inst_b.id}

    spec = (
        Strategy("missing_bar_policy")
        .weights(close.cs.rank(pct=True) - 0.5, drift=0.01)
        .watch(c=close, prev_c=close.lag(1), vol=volume, rk=close.cs.rank(pct=True))
    )

    # BTC has bars at t=1h, 2h, 3h; ETH is MISSING the bar at t=2h!
    bars_a = _make_bars(
        inst_a,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 50.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 103.0, 100.0, 102.0, 60.0),
            (_T0_NS + 3 * _HOUR_NS, 102.0, 105.0, 101.0, 104.0, 70.0),
        ],
    )
    bars_b = _make_bars(
        inst_b,
        [
            (_T0_NS + 1 * _HOUR_NS, 200.0, 202.0, 198.0, 200.0, 40.0),
            # t = 2h intentionally omitted!
            (_T0_NS + 3 * _HOUR_NS, 200.0, 210.0, 200.0, 208.0, 80.0),
        ],
    )

    # 1. missing_bar="ffill" -> synthesizes ETH at t=2h with close=200.0, volume=0.0!
    s_ffill = compile_strategy(spec, instruments=imap, timeframe="1h", missing_bar="ffill")
    res_ffill = _run_engine(s_ffill, instruments=[inst_a, inst_b], bars=[*bars_a, *bars_b])
    eth_ffill = [r for r in res_ffill["watched"] if r["symbol"] == "ETHUSDT"]
    assert eth_ffill[1]["c"] == pytest.approx(200.0)
    assert eth_ffill[1]["vol"] == pytest.approx(0.0)
    assert eth_ffill[1]["rk"] == pytest.approx(1.0)  # 200 > 102 in 2-asset rank

    # 2. missing_bar="skip" -> ETH at t=2h emits NaN, excluded from .cs, lag(1) at t=3h is 200!
    s_skip = compile_strategy(spec, instruments=imap, timeframe="1h", missing_bar="skip")
    res_skip = _run_engine(s_skip, instruments=[inst_a, inst_b], bars=[*bars_a, *bars_b])
    eth_skip = [r for r in res_skip["watched"] if r["symbol"] == "ETHUSDT"]
    btc_skip = [r for r in res_skip["watched"] if r["symbol"] == "BTCUSDT"]
    assert math.isnan(eth_skip[1]["c"])
    assert math.isnan(eth_skip[1]["rk"])
    # Because ETH was excluded from .cs at t=2h, singleton BTC gets rank 0.5!
    assert btc_skip[1]["rk"] == pytest.approx(0.5)
    # Because ETH's lag buffer did NOT step at t=2h, at t=3h ETH's prev_c is 200.0 (not NaN)!
    assert eth_skip[2]["prev_c"] == pytest.approx(200.0)


def test_all_ta_indicators_and_custom_udf_on_flat_tape() -> None:
    """Exercise all Rust indicators, multi-output nodes, streaming stats, and @indicator UDF."""

    @indicator(window="period", warmup=lambda period: period + 1)
    def hl_spread_ratio(h: np.ndarray, lo: np.ndarray, c: np.ndarray, period: int = 3) -> float:
        del period
        mean_c = float(np.mean(c))
        return float(np.mean(h - lo)) / mean_c if mean_c > 0.0 else 0.0

    inst = _make_linear_perp("BTCUSDT")
    bb = bbands(close, 3, 2.0)
    mc = macd(close, 2, 4, 2)
    st = stoch(3, 2)
    udf_val = hl_spread_ratio(high, low, close, period=3)

    strat = compile_strategy(
        Strategy("full_ta_udf")
        .long(
            enter=all_of(
                sma(3) > 0.0,
                ema(3) > 0.0,
                rsi(3) > 50.0,  # v2 RSI 0..100 scale!
                atr(3) > 0.0,
                adx(2) >= 0.0,
                bb.width > 0.0,
                mc.line > mc.signal - 100.0,
                st.k >= 0.0,
                udf_val > 0.0,
            ),
            exit=close < 10.0,
        )
        .size(pct_equity=0.10)
        .watch(
            rsi3=rsi(3),
            bb_u=bb.upper,
            bb_w=bb.width,
            macd_h=mc.hist,
            stoch_d=st.d,
            r1=ret(1, log=True),
            rvol=ret_vol(3),
            sd=std(3),
            zs=zscore(3),
            rmin=rolling_min(3),
            rmax=rolling_max(3),
            clipped=close.log().abs().clip(0.0, 20.0),
            udf=udf_val,
        ),
        instruments={"BTCUSDT": inst.id},
        timeframe="1h",
    )

    prices = [100.0, 102.0, 101.0, 105.0, 108.0, 107.0, 111.0, 115.0]
    rows = [
        (_T0_NS + (i + 1) * _HOUR_NS, px - 1.0, px + 2.0, px - 2.0, px, 100.0 + i * 10.0)
        for i, px in enumerate(prices)
    ]
    res = _run_engine(strat, instruments=[inst], bars=_make_bars(inst, rows))
    last_w = res["watched"][-1]

    # RSI must be in 0..100 scale (NOT 0..1)!
    assert 50.0 < last_w["rsi3"] <= 100.0
    assert math.isfinite(last_w["bb_u"]) and last_w["bb_w"] > 0.0
    assert math.isfinite(last_w["macd_h"])
    assert 0.0 <= last_w["stoch_d"] <= 100.0
    assert math.isfinite(last_w["r1"]) and math.isfinite(last_w["rvol"])
    assert math.isfinite(last_w["sd"]) and math.isfinite(last_w["zs"])
    assert last_w["rmin"] == pytest.approx(107.0)
    assert last_w["rmax"] == pytest.approx(115.0)
    assert last_w["udf"] > 0.0
    assert len(res["positions"]) == 1


def test_save_and_load_state_persistence_roundtrip() -> None:
    """Verify save/load persists HoldExpr latches, LifecycleFSM lockout, and Mode B cooldowns."""
    inst = _make_linear_perp("BTCUSDT")

    # 1. Mode A with HoldExpr watch + FLAT_LOCKOUT persistence across restart
    latch = hold(enter=close > 105.0, exit=close < 95.0)
    spec_a = (
        Strategy("persist_mode_a")
        .long(enter=close > 100.0, exit=close < 90.0, reenter="on_reset")
        .size(pct_equity=0.20)
        .take_profit(offset=5.0)
        .watch(reg=latch)
    )

    s1 = compile_strategy(spec_a, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    part1_rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 107.0, 100.0, 106.0, 5_000.0),
        (_T0_NS + 2 * _HOUR_NS, 106.0, 112.0, 106.0, 108.0, 5_000.0),
    ]
    res1 = _run_engine(s1, instruments=[inst], bars=_make_bars(inst, part1_rows))
    assert res1["diagnostics"]["tp_hits"] == 1
    assert s1.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT

    saved_blob = s1.save()
    assert isinstance(saved_blob, dict)
    assert all(isinstance(k, str) and isinstance(v, bytes) for k, v in saved_blob.items())

    # Load saved state into a fresh compiled strategy and run Part 2 where close=104 (>100):
    # s2 stays locked out at Bar 3, unlocks at Bar 4 (close=99 <= 100, latch stays True >= 95),
    # and re-enters cleanly at Bar 5 (close=103 > 100)!
    s2 = compile_strategy(spec_a, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    s2.load(saved_blob)
    assert s2.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT

    part2_rows = [
        (_T0_NS + 3 * _HOUR_NS, 108.0, 109.0, 103.0, 104.0, 5_000.0),
        (_T0_NS + 4 * _HOUR_NS, 104.0, 104.0, 98.0, 99.0, 5_000.0),
        (_T0_NS + 5 * _HOUR_NS, 99.0, 104.0, 99.0, 103.0, 5_000.0),
    ]
    res2 = _run_engine(s2, instruments=[inst], bars=_make_bars(inst, part2_rows))
    # Only 1 position opened in Part 2 (at Bar 5, NOT Bar 3!)
    assert len(res2["positions"]) == 1
    assert int(res2["positions"][0].ts_opened) == _T0_NS + 5 * _HOUR_NS
    # HoldExpr latch stayed True across Bars 3, 4, 5 because close never dropped below 95!
    assert [r["reg"] for r in res2["watched"]] == [True, True, True]
    # Persisted tp_hits counter from Part 1 was preserved!
    assert res2["diagnostics"]["tp_hits"] == 1

    # 2. Mode B StopCooldownState (ON_SIGN_FLIP) + rebalance_px persistence roundtrip
    spec_b = (
        Strategy("persist_mode_b")
        .weights(when(close > 100.0, 0.5).otherwise(-0.5), drift=0.02)
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="on_sign_flip")
    )
    sb1 = compile_strategy(spec_b, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    b_part1 = [
        (_T0_NS + 1 * _HOUR_NS, 105.0, 111.0, 105.0, 110.0, 5_000.0),
        (_T0_NS + 2 * _HOUR_NS, 110.0, 110.0, 102.0, 103.0, 5_000.0),
    ]
    _run_engine(sb1, instruments=[inst], bars=_make_bars(inst, b_part1))
    assert sb1.rebalancer_fsm.ctx.legs[0].state is StopCooldownState.COOLDOWN_SIGN_FLIP

    saved_b = sb1.save()
    sb2 = compile_strategy(spec_b, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    sb2.load(saved_b)
    assert sb2.rebalancer_fsm.ctx.legs[0].state is StopCooldownState.COOLDOWN_SIGN_FLIP
    assert sb2.rebalancer_fsm.ctx.legs[0].rebalance_px == pytest.approx(110.0)

    b_part2 = [
        (_T0_NS + 3 * _HOUR_NS, 103.0, 106.0, 103.0, 105.0, 5_000.0),
        (_T0_NS + 4 * _HOUR_NS, 105.0, 105.0, 97.0, 98.0, 5_000.0),
    ]
    res_b2 = _run_engine(sb2, instruments=[inst], bars=_make_bars(inst, b_part2))
    assert len(res_b2["positions"]) == 1
    assert int(res_b2["positions"][0].ts_opened) == _T0_NS + 4 * _HOUR_NS
    assert res_b2["net_positions"]["BTCUSDT.BINANCE"] < 0.0


# ============================================================================
# 5. Adversarial Audit Regression Tests (#36 / #37 / #38)
# ============================================================================


def test_sl_only_limit_price_oto_and_partial_fill_expiry_resize() -> None:
    """Verify SL-only sl_anchor='limit_price' submits 2-leg OTO and resizes partial fills."""
    inst = _make_linear_perp("BTCUSDT")

    # 1. Full fill SL-only with sl_anchor='limit_price' (must NOT call bracket(tp_price=None)!)
    spec_sl_only = (
        Strategy("sl_only_limit_px")
        .long(enter=close > 99.0, exit=close < 1.0, order=Order.limit(offset=2.0))
        .size(pct_equity=0.1)
        .stop_loss(pct=0.03, sl_anchor="limit_price")
    )
    strat1 = compile_strategy(spec_sl_only, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    rows1 = [
        # Bar 1: c=100 -> submits OTO [Limit BUY @ 98.00, StopMarket SELL @ 95.06]
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.5, 100.0, 1_000.0),
        # Bar 2: low dips to 97.5 -> Limit BUY fills @ 98.00; close=98.5 keeps SL resting
        (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 97.5, 98.5, 1_000.0),
        # Bar 3: low drops to 94.5 -> OTO child SL triggers @ 95.06!
        (_T0_NS + 3 * _HOUR_NS, 98.5, 98.5, 94.5, 94.8, 1_000.0),
    ]
    res1 = _run_engine(strat1, instruments=[inst], bars=_make_bars(inst, rows1))
    assert len(res1["positions"]) == 1
    assert bool(res1["positions"][0].is_closed)
    assert float(res1["positions"][0].avg_px_open) == pytest.approx(98.0)
    assert res1["diagnostics"]["stop_hits"] == 1
    assert res1["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    oto_parents = [o for o in res1["orders"] if o.contingency_type is ContingencyType.OTO]
    assert len(oto_parents) == 1

    # 2. Partial fill on SL-only sl_anchor='limit_price' + '2b' expiry resizes SL to filled_qty!
    spec_partial = (
        Strategy("sl_only_limit_partial")
        .long(enter=close > 99.0, exit=close < 1.0, order=Order.limit(at=99.0, expire="2b"))
        .size(pct_equity=0.099)
        .stop_loss(offset=4.0, sl_anchor="limit_price")
    )
    strat2 = compile_strategy(spec_partial, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    rows2 = [
        # Bar 1: equity=100k, pct=0.099 @ px=99 -> qty=100.0! Submits OTO [BUY 100, SL 100]
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.5, 100.0, 40.0),
        # Bar 2 (elapsed=1): low=98.5 with constrained vol=40 -> partial fill (< 100)!
        (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 98.5, 99.5, 40.0),
        # Bar 3 (elapsed=2 -> '2b' expires remainder): SL must remain open & sized to filled_qty!
        (_T0_NS + 3 * _HOUR_NS, 99.5, 100.0, 99.2, 99.6, 1_000.0),
        # Bar 4: price stays above 95 so we can inspect open resized SL order at end of run
        (_T0_NS + 4 * _HOUR_NS, 99.6, 100.2, 99.4, 99.8, 1_000.0),
    ]
    res2 = _run_engine(strat2, instruments=[inst], bars=_make_bars(inst, rows2), capital=100_000.0)
    filled_net = res2["net_positions"]["BTCUSDT.BINANCE"]
    assert 0.0 < filled_net < 100.0
    assert strat2.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    sl_cid = strat2.lifecycle_fsms[0].ctx.sl_order_id
    assert sl_cid is not None
    sl_ord = next(o for o in res2["orders"] if o.client_order_id == sl_cid)
    assert sl_ord.status is OrderStatus.ACCEPTED
    assert float(sl_ord.quantity.as_double()) == pytest.approx(filled_net)


class _DenyFirstCloseStrategy(NaughtyStrategy):
    """Test subclass simulating RiskEngine OrderDenied on the first market close attempt."""

    denied_once: bool

    def submit_order(self, order: Any, *args: Any, **kwargs: Any) -> None:
        if (
            not getattr(self, "denied_once", False)
            and order.order_type is OrderType.MARKET
            and bool(order.is_reduce_only)
        ):
            self.denied_once = True
            assert self.trader_id is not None
            now_ns = int(self.clock.timestamp_ns())
            self.on_order_denied(
                OrderDenied(
                    trader_id=self.trader_id,
                    strategy_id=self.strategy_id,
                    instrument_id=order.instrument_id,
                    client_order_id=order.client_order_id,
                    reason="SIMULATED_RISK_DENIAL",
                    event_id=UUID4(),
                    ts_event=now_ns,
                    ts_init=now_ns,
                )
            )
            return
        super().submit_order(order, *args, **kwargs)


def test_denied_exit_order_recovers_to_open_protected_and_retries() -> None:
    """Verify EXITING close OrderDenied recovers to OPEN_PROTECTED instead of wedging."""
    inst = _make_linear_perp("BTCUSDT")
    spec = (
        Strategy("recover_denied_exit")
        .long(enter=close > 100.0, exit=close < 99.0)
        .size(pct_equity=0.1)
        .stop_loss(offset=10.0)
    )
    base_strat = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    strat = _DenyFirstCloseStrategy(
        config=base_strat._cfg,
        strategy_spec=spec,
        plan=base_strat.naughty_plan,
    )
    strat.denied_once = False

    rows = [
        # Bar 1: c=101 > 100 -> submits market BUY
        (_T0_NS + 1 * _HOUR_NS, 100.0, 102.0, 100.0, 101.0, 1_000.0),
        # Bar 2: BUY fills @ 101; c=98.5 < 99 -> submits close #1 -> DENIED -> recovers!
        (_T0_NS + 2 * _HOUR_NS, 101.0, 101.0, 98.0, 98.5, 1_000.0),
        # Bar 3: c=98.2 < 99 -> retries close #2 from OPEN_PROTECTED -> accepted!
        (_T0_NS + 3 * _HOUR_NS, 98.5, 98.8, 98.0, 98.2, 1_000.0),
        # Bar 4: close #2 fills @ open 98.2 -> flat!
        (_T0_NS + 4 * _HOUR_NS, 98.2, 98.5, 98.0, 98.3, 1_000.0),
    ]
    res = _run_engine(strat, instruments=[inst], bars=_make_bars(inst, rows))
    assert strat.denied_once is True
    assert res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    assert len(res["positions"]) == 1
    assert bool(res["positions"][0].is_closed)


def test_dual_side_flat_lockout_allows_opposite_entry_and_same_bar_reset() -> None:
    """Verify FLAT_LOCKOUT on BUY allows SELL entry both before and on BUY signal reset."""
    inst = _make_linear_perp("BTCUSDT")
    spec = (
        Strategy("dual_lockout")
        .long(enter=close > 100.0, exit=close < 90.0, reenter="on_reset")
        .short(enter=open_ > 106.0, exit=close < 96.0, reenter="on_reset")
        .size(pct_equity=0.1)
        .stop_loss(offset=2.0)
    )

    # Case A: BUY stops out -> FLAT_LOCKOUT(BUY); while close > 100 stays True, open_ > 106 enters!
    s_a = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    rows_a = [
        # Bar 1: c=102 > 100 -> submits market BUY
        (_T0_NS + 1 * _HOUR_NS, 100.0, 103.0, 100.0, 102.0, 1_000.0),
        # Bar 2: BUY fills @ 102 -> spawns SL @ 100
        (_T0_NS + 2 * _HOUR_NS, 102.0, 103.0, 101.0, 102.0, 1_000.0),
        # Bar 3: low=99.5 hits SL @ 100 -> FLAT_LOCKOUT(BUY), c=101 > 100 keeps BUY locked out
        (_T0_NS + 3 * _HOUR_NS, 102.0, 102.5, 99.5, 101.0, 1_000.0),
        # Bar 4: c=102 > 100 STILL True (BUY locked out), o=107 > 106 -> submits SELL!
        (_T0_NS + 4 * _HOUR_NS, 107.0, 107.5, 101.5, 102.0, 1_000.0),
        # Bar 5: SELL fills @ 102 -> open SHORT position!
        (_T0_NS + 5 * _HOUR_NS, 102.0, 102.5, 101.0, 101.5, 1_000.0),
    ]
    res_a = _run_engine(s_a, instruments=[inst], bars=_make_bars(inst, rows_a))
    assert res_a["net_positions"]["BTCUSDT.BINANCE"] < 0.0
    assert s_a.lifecycle_fsms[0].ctx.side is OrderSide.SELL

    # Case B: On the exact bar BUY enter resets False (c=99 <= 100) and SELL fires (o=107 > 106)
    s_b = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    rows_b = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 103.0, 100.0, 102.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 102.0, 103.0, 101.0, 102.0, 1_000.0),
        (_T0_NS + 3 * _HOUR_NS, 102.0, 102.5, 99.5, 101.0, 1_000.0),
        # Bar 4: c=99.0 resets long_enter False AND o=107.0 triggers short_enter True on same bar!
        (_T0_NS + 4 * _HOUR_NS, 107.0, 107.5, 98.5, 99.0, 1_000.0),
        # Bar 5: SELL fills @ 99.0 -> open SHORT position!
        (_T0_NS + 5 * _HOUR_NS, 99.0, 99.5, 98.0, 98.5, 1_000.0),
    ]
    res_b = _run_engine(s_b, instruments=[inst], bars=_make_bars(inst, rows_b))
    assert res_b["net_positions"]["BTCUSDT.BINANCE"] < 0.0
    assert s_b.lifecycle_fsms[0].ctx.side is OrderSide.SELL


def test_weekly_1w_iso_monday_utc_boundary_alignment() -> None:
    """Verify '1w' HTF and Mode B every='1w' align to ISO Monday 00:00 UTC (not Thursday)."""
    inst = _make_linear_perp("BTCUSDT")
    day_ns = 86_400_000_000_000

    # _T0_NS is 2024-01-01T00:00:00Z (Monday!). Day +3 is Thursday 2024-01-04; Day +7 is Monday!
    spec_reb = Strategy("weekly_rebal").weights(when(close > 0.0, 0.5).otherwise(0.0), every="1w")
    strat_reb = compile_strategy(spec_reb, instruments={"BTCUSDT": inst.id}, timeframe="1d")

    # Start on Tuesday (d=1), cross Thursday (d=3, must NOT rebalance), hit Monday (d=7, MUST)!
    daily_rows = [
        (_T0_NS + d * day_ns, 100.0 + d, 102.0 + d, 99.0 + d, 101.0 + d, 1_000.0)
        for d in range(1, 9)
    ]
    res = _run_engine(
        strat_reb,
        instruments=[inst],
        bars=_make_bars(inst, daily_rows, step=1, agg=BarAggregation.DAY),
    )
    assert res["diagnostics"]["rebalances"] == 1
    assert len(res["orders"]) == 1
    # Order submitted strictly on Monday d=7 (_T0_NS + 7 * day_ns), NOT Thursday d=3!
    assert int(res["orders"][0].ts_init) == _T0_NS + 7 * day_ns

    # Also verify .tf('1w') watch updates on Monday (d=0, d=7) and does NOT ffill-step on Thursday!
    spec_htf = (
        Strategy("weekly_htf")
        .long(enter=close > 10_000.0, exit=close < 1.0)
        .size(pct_equity=0.1)
        .watch(w_sma=sma(close, 2).tf("1w"))
    )
    strat_htf = compile_strategy(spec_htf, instruments={"BTCUSDT": inst.id}, timeframe="1d")
    htf_daily = _make_bars(
        inst,
        [(_T0_NS + d * day_ns, 100.0, 101.0, 99.0, 100.0 + d, 1_000.0) for d in range(8)],
        step=1,
        agg=BarAggregation.DAY,
    )
    htf_weekly = _make_bars(
        inst,
        [
            (_T0_NS + 0 * day_ns, 100.0, 101.0, 99.0, 100.0, 5_000.0),
            (_T0_NS + 7 * day_ns, 100.0, 108.0, 99.0, 107.0, 5_000.0),
        ],
        step=1,
        agg=BarAggregation.WEEK,
    )
    res_htf = _run_engine(strat_htf, instruments=[inst], bars=[*htf_daily, *htf_weekly])
    watched = res_htf["watched"]
    # d=0..6 have only 1 weekly bar (warmup=2 -> NaN), even across Thursday d=3!
    for d in range(7):
        assert math.isnan(watched[d]["w_sma"])
    # On Monday d=7, 2nd weekly bar (100, 107) completes -> sma(2) == 103.5!
    assert watched[7]["w_sma"] == pytest.approx(103.5)


def test_selective_htf_subscriptions() -> None:
    """Verify .on(sym).tf('4h') subscribes 4h ONLY for sym without blocking other symbols."""
    btc = _make_linear_perp("BTCUSDT")
    eth = _make_linear_perp("ETHUSDT")
    sol = _make_linear_perp("SOLUSDT")
    inst_map = {"BTCUSDT": btc.id, "ETHUSDT": eth.id, "SOLUSDT": sol.id}

    spec = (
        Strategy("selective_htf")
        .long(enter=close > sma(close.on("BTCUSDT"), 2).tf("4h"), exit=close < 10.0)
        .size(pct_equity=0.1)
        .watch(btc_4h=sma(close.on("BTCUSDT"), 2).tf("4h"))
    )
    strat = compile_strategy(spec, instruments=inst_map, timeframe="1h")
    sub_strs = sorted(str(bt) for bt in strat._subscribe_bar_types)
    # 3 base '1h' subscriptions + ONLY 1 '4h' subscription (BTCUSDT), NOT 6!
    assert len(sub_strs) == 4
    htf_subs = [s for s in sub_strs if "4-HOUR" in s]
    assert htf_subs == ["BTCUSDT.BINANCE-4-HOUR-LAST-EXTERNAL"]

    # Feed 1h bars for all 3 symbols, and 4h bars ONLY for BTCUSDT -> flushes cleanly!
    bars_1h: list[Bar] = []
    for inst_obj, base_px in ((btc, 100.0), (eth, 50.0), (sol, 25.0)):
        bars_1h.extend(
            _make_bars(
                inst_obj,
                [
                    (
                        _T0_NS + h * _HOUR_NS,
                        base_px,
                        base_px + 2.0,
                        base_px - 1.0,
                        base_px + 1.0,
                        500.0,
                    )
                    for h in range(1, 9)
                ],
            )
        )
    bars_4h = _make_bars(
        btc,
        [
            (_T0_NS + 4 * _HOUR_NS, 100.0, 102.0, 99.0, 100.0, 2_000.0),
            (_T0_NS + 8 * _HOUR_NS, 100.0, 103.0, 99.0, 100.0, 2_000.0),
        ],
        step=4,
        agg=BarAggregation.HOUR,
    )
    res = _run_engine(strat, instruments=[btc, eth, sol], bars=[*bars_1h, *bars_4h])
    # At h=8, all 3 symbols see finite btc_4h == 100.0 without ETH/SOL 4h feeds!
    h8_recs = [r for r in res["watched"] if r["ts_event"] == _T0_NS + 8 * _HOUR_NS]
    assert len(h8_recs) == 3
    assert all(r["btc_4h"] == pytest.approx(100.0) for r in h8_recs)


def test_live_clock_detection_and_warmup_hydration() -> None:
    """Verify LiveNode clock auto-detection, request_bars on start, and historical hydration."""
    btc = _make_linear_perp("BTCUSDT")

    live_node = LiveNode.builder("TEST", TraderId("TESTER-001"), Environment.SANDBOX).build()
    strat_auto_live = compile_strategy(
        Strategy("live_probe")
        .long(enter=close > sma(3), exit=close < 10.0)
        .size(pct_equity=0.1)
        .watch(ma=sma(3)),
        instruments={"BTCUSDT": btc.id},
        timeframe="1h",
    )
    live_node.add_strategy(strat_auto_live)
    assert strat_auto_live._detect_live_clock() is True

    # Verify request_bars() is invoked on start when is_live=True and on_historical_bars hydrates!
    requested_bts: list[BarType] = []

    class _TrackLiveHydrationStrategy(NaughtyStrategy):
        def request_bars(self, bar_type: Any, *args: Any, **kwargs: Any) -> str:
            requested_bts.append(bar_type)
            return super().request_bars(bar_type, *args, **kwargs)

    live_spec = (
        Strategy("live_hydrate")
        .long(enter=close > sma(3), exit=close < 10.0)
        .size(pct_equity=0.1)
        .watch(ma=sma(3))
    )
    base_live = compile_strategy(
        live_spec, instruments={"BTCUSDT": btc.id}, timeframe="1h", is_live=True
    )
    strat_hyd = _TrackLiveHydrationStrategy(
        config=base_live._cfg,
        strategy_spec=live_spec,
        plan=base_live.naughty_plan,
    )
    warmup_bars = _make_bars(
        btc,
        [
            (_T0_NS - 2 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 500.0),
            (_T0_NS - 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 500.0),
        ],
    )
    # Hydrate 2 historical warmup bars BEFORE engine run -> 1st live bar completes sma(3)!
    strat_hyd.on_historical_bars(warmup_bars)
    live_rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 104.0, 100.0, 103.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 103.0, 105.0, 102.0, 104.0, 1_000.0),
    ]
    res_hyd = _run_engine(strat_hyd, instruments=[btc], bars=_make_bars(btc, live_rows))
    assert len(requested_bts) == 1
    # First live bar already had finite ma == (100 + 100 + 103) / 3 == 101.0 and entered LONG!
    assert res_hyd["watched"][0]["ma"] == pytest.approx(101.0)
    assert res_hyd["net_positions"]["BTCUSDT.BINANCE"] > 0.0


# ============================================================================
# 6. Additional OMS Edge Cases & Invariants
# ============================================================================


def test_mode_a_stop_entry_wall_expire_conflicts_and_dust_skips() -> None:
    """Verify Order.stop breakout entry, wall-clock GTD expiry, conflict_skips, and dust_skips."""
    inst = _make_linear_perp("BTCUSDT", min_qty="0.100", min_notional=50.0)

    # 1. Stop-market breakout entry BUY @ close + 5 with wall-clock expire="2h" (GTD)
    stop_strat = compile_strategy(
        Strategy("stop_entry_gtd")
        .long(
            enter=close > 99.0,
            exit=close < 50.0,
            order=Order.stop(offset=5.0, expire="2h"),
            reenter="on_reset",
        )
        .size(qty=1.0),
        instruments={"BTCUSDT": inst.id},
        timeframe="1h",
    )
    # Bar 1 (t=1h): c=100 -> submits STOP_MARKET BUY @ 105 (GTD expire at T0 + 3h)
    # Bar 2 (t=2h): h=103 (no fill)
    # Bar 3 (t=3h): GTD expires O-1 -> returns to FLAT_READY -> re-submits O-2 @ 105 (exp T0 + 5h)
    # Bar 4 (t=4h): h=107 -> triggers & fills O-2 @ 105!
    stop_rows = [
        (_T0_NS + 1 * _HOUR_NS, 99.5, 101.0, 99.0, 100.0, 100.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 103.0, 99.5, 101.0, 100.0),
        (_T0_NS + 3 * _HOUR_NS, 101.0, 103.0, 99.5, 100.0, 100.0),
        (_T0_NS + 4 * _HOUR_NS, 100.0, 107.0, 99.5, 106.0, 100.0),
    ]
    res_stop = _run_engine(stop_strat, instruments=[inst], bars=_make_bars(inst, stop_rows))
    assert any(o.order_type is OrderType.STOP_MARKET for o in res_stop["orders"])
    assert any(o.status is OrderStatus.EXPIRED for o in res_stop["orders"])
    assert res_stop["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(1.0)
    assert float(res_stop["positions"][0].avg_px_open) == pytest.approx(105.0)

    # 2. Simultaneous long.enter & short.enter -> conflict_skips incremented, zero positions opened
    conflict_strat = compile_strategy(
        Strategy("conflict_check")
        .long(enter=close > 90.0, exit=close < 10.0)
        .short(enter=close > 90.0, exit=close < 10.0)
        .size(qty=1.0),
        instruments={"BTCUSDT": inst.id},
        timeframe="1h",
    )
    res_conf = _run_engine(conflict_strat, instruments=[inst], bars=_make_bars(inst, stop_rows[:2]))
    assert res_conf["diagnostics"]["conflict_skips"] == 2
    assert res_conf["positions"] == []

    # 3. Order notional below min_notional ($50) -> dust_skips incremented, zero orders submitted
    dust_strat = compile_strategy(
        Strategy("dust_check").long(enter=close > 90.0, exit=close < 10.0).size(qty=0.2),
        instruments={"BTCUSDT": inst.id},
        timeframe="1h",
    )
    # 0.2 * $100 = $20 < $50 min_notional -> skipped as dust
    res_dust = _run_engine(dust_strat, instruments=[inst], bars=_make_bars(inst, stop_rows[:2]))
    assert res_dust["diagnostics"]["dust_skips"] == 2
    assert res_dust["orders"] == []


def test_mode_a_scale_out_runner_max_hold_and_dust_fallback() -> None:
    """Verify scale_out switches to runner_max_hold and falls back to full close if unsplittable."""
    inst = _make_linear_perp("BTCUSDT", min_qty="1.000", min_notional=1.0)

    # 1. After scale-out trim at Bar 2, runner_max_hold="3b" closes the remaining 50% at Bar 4!
    strat_runner_mh = compile_strategy(
        Strategy("scale_out_runner_mh")
        .long(enter=close < 96.0, exit=close < 10.0, reenter="on_reset")
        .size(qty=10.0)
        .stop_loss(offset=20.0)
        .max_hold("20b")
        .scale_out(
            fraction=0.5,
            target=105.0,
            runner_target=150.0,
            runner_max_hold="3b",
        ),
        instruments={"BTCUSDT": inst.id},
        timeframe="1h",
    )
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 95.0, 96.0, 94.0, 95.0, 1_000.0),  # Enters 10 @ 95
        (_T0_NS + 2 * _HOUR_NS, 95.0, 107.0, 95.0, 106.0, 1_000.0),  # Trim 5 @ 106, hold_bars=1
        (_T0_NS + 3 * _HOUR_NS, 106.0, 108.0, 105.0, 107.0, 1_000.0),  # hold_bars=2
        (_T0_NS + 4 * _HOUR_NS, 107.0, 109.0, 106.0, 108.0, 1_000.0),  # hold_bars=3 -> runner MH!
        (_T0_NS + 5 * _HOUR_NS, 108.0, 110.0, 107.0, 109.0, 1_000.0),
    ]
    res = _run_engine(strat_runner_mh, instruments=[inst], bars=_make_bars(inst, rows))
    assert res["diagnostics"]["scale_outs"] == 1
    assert res["diagnostics"]["max_hold_exits"] == 1
    assert res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    assert len(res["positions"]) == 1
    assert int(res["positions"][0].duration_ns) == 3 * _HOUR_NS

    # 2. Unsplittable qty (qty=0.001 == 1 size_increment) falls back to full TP close!
    inst_fine = _make_linear_perp("BTCUSDT", min_qty="0.001", min_notional=0.01)
    strat_fallback = compile_strategy(
        Strategy("scale_out_dust_fallback")
        .long(enter=close < 96.0, exit=close < 10.0, reenter="on_reset")
        .size(qty=0.001)
        .scale_out(fraction=0.5, target=105.0, runner_target=150.0),
        instruments={"BTCUSDT": inst_fine.id},
        timeframe="1h",
    )
    res_fb = _run_engine(
        strat_fallback, instruments=[inst_fine], bars=_make_bars(inst_fine, rows[:3])
    )
    assert res_fb["diagnostics"]["scale_outs"] == 0
    assert res_fb["diagnostics"]["tp_hits"] == 1
    assert res_fb["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)


def test_mode_b_sign_flip_basket_l1_and_avg_entry_offset_stop() -> None:
    """Verify Mode B sign flip, basket_l1 drift, and offset+avg_entry emergency stop."""
    inst_a = _make_linear_perp("AUSDT")
    inst_b = _make_linear_perp("BUSDT")
    imap = {"AUSDT": inst_a.id, "BUSDT": inst_b.id}

    # Sign flip (+0.4 -> -0.4) + basket_l1 drift (>= 0.08) + offset avg_entry emergency SL
    w_a = when(close["AUSDT"] >= 100.0, 0.40).otherwise(-0.40)
    w_b = when(close["BUSDT"] >= 100.0, 0.40).otherwise(-0.40)
    strat = compile_strategy(
        Strategy("mode_b_flip_l1_stop")
        .weights({"AUSDT": w_a, "BUSDT": w_b}, drift=0.08, drift_mode="basket_l1")
        .stop_loss(offset=15.0, ref="avg_entry", cooldown="next_rebalance"),
        instruments=imap,
        timeframe="1h",
    )
    # Bar 1: A=100, B=100 -> opens +0.40 A, +0.40 B (rebalance #1)
    # Bar 2: A=101, B=101 -> tiny drift (~0.008 L1 < 0.08) -> skipped!
    # Bar 3: A=95 (<100), B=101 -> sign flip on A (+0.40 -> -0.40): P1 closes A, P2 shorts A! (#2)
    # Bar 4: A=112 (moved +17 >= offset=15 against short avg_entry=95) -> emergency stop on A!
    rows_a = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 102.0, 100.0, 101.0, 1_000.0),
        (_T0_NS + 3 * _HOUR_NS, 101.0, 101.0, 94.0, 95.0, 1_000.0),
        (_T0_NS + 4 * _HOUR_NS, 95.0, 113.0, 95.0, 112.0, 1_000.0),
    ]
    rows_b = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 102.0, 100.0, 101.0, 1_000.0),
        (_T0_NS + 3 * _HOUR_NS, 101.0, 102.0, 100.0, 101.0, 1_000.0),
        (_T0_NS + 4 * _HOUR_NS, 101.0, 102.0, 100.0, 101.0, 1_000.0),
    ]
    res = _run_engine(
        strat,
        instruments=[inst_a, inst_b],
        bars=[*_make_bars(inst_a, rows_a), *_make_bars(inst_b, rows_b)],
    )
    assert res["diagnostics"]["rebalances"] == 2
    assert res["diagnostics"]["stop_hits"] == 1
    assert res["net_positions"]["AUSDT.BINANCE"] == pytest.approx(0.0)
    assert res["net_positions"]["BUSDT.BINANCE"] > 0.0


def test_mode_b_dict_missing_bar_skip_and_p1_timeout_recovery() -> None:
    """Verify Mode B dict skips rebalance on missing ref bar and recovers from P1 timeout."""
    eth = _make_linear_perp("ETHUSDT")
    btc = _make_linear_perp("BTCUSDT")
    imap = {"ETHUSDT": eth.id, "BTCUSDT": btc.id}

    strat = compile_strategy(
        Strategy("pair_skip_guard").weights(
            {
                "ETHUSDT": when(close["ETHUSDT"] > close["BTCUSDT"], 0.30).otherwise(0.0),
                "BTCUSDT": when(close["ETHUSDT"] > close["BTCUSDT"], -0.30).otherwise(0.0),
            },
            drift=0.01,
        ),
        instruments=imap,
        timeframe="1h",
        missing_bar="skip",
    )
    # At t=1h ETH=110 > BTC=100, BUT BTC bar is omitted -> dict basket MUST NOT open single leg!
    # At t=2h both bars present (ETH=110 > BTC=100) -> opens BOTH legs cleanly!
    eth_rows = [
        (_T0_NS + 1 * _HOUR_NS, 110.0, 111.0, 109.0, 110.0, 1_000.0),
        (_T0_NS + 2 * _HOUR_NS, 110.0, 111.0, 109.0, 110.0, 1_000.0),
    ]
    btc_rows = [
        (_T0_NS + 2 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1_000.0),
    ]
    res = _run_engine(
        strat,
        instruments=[eth, btc],
        bars=[*_make_bars(eth, eth_rows), *_make_bars(btc, btc_rows)],
    )
    assert res["diagnostics"]["rebalances"] == 1
    assert res["net_positions"]["ETHUSDT.BINANCE"] > 0.0
    assert res["net_positions"]["BTCUSDT.BINANCE"] < 0.0

    # RebalancerFSM unit check: start_phase1 -> on_order_terminal -> Phase 2 -> IDLE; reset_to_idle
    reb = strat.rebalancer_fsm
    reb.reset()
    c1, c2 = ClientOrderId("O-P1-1"), ClientOrderId("O-P1-2")
    reb.start_phase1(
        ts_event=_T0_NS,
        p1_ids={c1, c2},
        p2_targets=[(0, 0.3)],
        alert_name="naughty_rebal_timeout_1",
    )
    assert reb.ctx.phase is RebalancePhase.PHASE1_REDUCING
    assert reb.on_order_terminal(c1) is False
    assert reb.on_order_terminal(c2) is True  # Last P1 order terminal triggers Phase 2 handoff
    stale = reb.reset_to_idle()
    assert stale == []
    assert reb.ctx.phase is RebalancePhase.IDLE


def test_strategy_on_reset_reproducibility_and_on_stop_pending_flush() -> None:
    """Verify on_reset() yields bit-identical reruns and on_stop() flushes pending barrier."""
    inst_a = _make_linear_perp("BTCUSDT")
    inst_b = _make_linear_perp("ETHUSDT")
    spec = (
        Strategy("reset_repro")
        .long(enter=close > sma(2), exit=close < sma(2))
        .size(pct_equity=0.2)
        .watch(ma2=sma(2))
    )
    rows = [
        (_T0_NS + 1 * _HOUR_NS, 100.0, 101.0, 99.0, 100.0, 100.0),
        (_T0_NS + 2 * _HOUR_NS, 100.0, 105.0, 100.0, 104.0, 100.0),
        (_T0_NS + 3 * _HOUR_NS, 104.0, 105.0, 98.0, 99.0, 100.0),
        (_T0_NS + 4 * _HOUR_NS, 99.0, 107.0, 99.0, 106.0, 100.0),
    ]
    strat = compile_strategy(spec, instruments={"BTCUSDT": inst_a.id}, timeframe="1h")
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        usdt = Currency.from_str("USDT")
        engine.add_venue(
            venue=inst_a.id.venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, usdt)],
            base_currency=usdt,
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        )
        engine.add_instrument(inst_a)
        engine.add_data(_make_bars(inst_a, rows))
        engine.add_strategy(strat)

        engine.run()
        diag1 = strat.naughty_diagnostics()
        eq1 = strat.naughty_equity_points()
        w1 = strat.naughty_watched_records()
        assert len(w1) == 4 and len(eq1) == 4

        # engine.reset() triggers NaughtyStrategy.on_reset() cleanly for bit-identical replay
        engine.reset()
        assert strat.naughty_watched_records() == []
        assert strat.naughty_equity_points() == []
        assert all(v == 0 for v in strat.naughty_diagnostics().values())

        engine.run()
        assert strat.naughty_diagnostics() == diag1
        assert strat.naughty_equity_points() == eq1
        w2 = strat.naughty_watched_records()
        assert len(w2) == len(w1)
        for r1, r2 in zip(w1, w2, strict=True):
            assert r1["ts_event"] == r2["ts_event"]
            if math.isnan(r1["ma2"]):
                assert math.isnan(r2["ma2"])
            else:
                assert r1["ma2"] == pytest.approx(r2["ma2"])
    finally:
        engine.dispose()

    # Pending COLLECTING barrier (only 1 of 2 symbols delivered at last ts) flushes on_stop
    # with allow_orders=False -> watched/equity recorded, zero new orders submitted on stop!
    spec2 = (
        Strategy("stop_flush")
        .long(enter=close > 90.0, exit=close < 10.0)
        .size(pct_equity=0.2)
        .watch(c=close)
    )
    # Only BTC arrives at t=1h (ETH missing -> stays COLLECTING until engine stops);
    # use is_live=True + large sync_grace_ms so grace timer does not fire before stop.
    s_stop_live = compile_strategy(
        spec2,
        instruments={"BTCUSDT": inst_a.id, "ETHUSDT": inst_b.id},
        timeframe="1h",
        is_live=True,
        sync_grace_ms=60_000,
    )
    res_stop = _run_engine(
        s_stop_live,
        instruments=[inst_a, inst_b],
        bars=_make_bars(inst_a, rows[:1]),
    )
    assert len(res_stop["watched"]) == 2  # flushed on_stop for both tradable symbols
    assert res_stop["orders"] == []  # allow_orders=False on_stop!


def test_portfolio_valuation_rust_equity_mark_values_and_gross_exposures() -> None:
    """Verify _PortfolioValuation delegates to Rust equity, mark_values (CASH), & net_exposures."""
    # 1. Multi-currency CASH account (base_currency=None): equity = quote cash + mark_values
    btc_spot = CurrencyPair(
        instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        raw_symbol=Symbol("BTCUSDT"),
        base_currency=Currency.from_str("BTC"),
        quote_currency=Currency.from_str("USDT"),
        price_precision=2,
        size_precision=3,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.001"),
        ts_event=0,
        ts_init=0,
    )
    cash_strat = compile_strategy(
        Strategy("cash_mark_vals")
        .long(enter=close >= 100.0, exit=close < 50.0)
        .size(pct_equity=0.5),
        instruments={"BTCUSDT": btc_spot.id},
        timeframe="1h",
    )
    cash_bars = _make_bars(
        btc_spot,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 110.0, 100.0, 110.0, 10_000.0),
            (_T0_NS + 3 * _HOUR_NS, 110.0, 120.0, 110.0, 120.0, 10_000.0),
        ],
    )
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            base_currency=None,
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        )
        engine.add_instrument(btc_spot)
        engine.add_data(cash_bars)
        engine.add_strategy(cash_strat)
        engine.run()
        eq_pts = cash_strat.naughty_equity_points()
        # Bought 500 BTC @ 100 ($50k cash + 500 BTC). At 110 -> $105k; at 120 -> $110k!
        assert eq_pts[1][1] == pytest.approx(105_000.0)
        assert eq_pts[2][1] == pytest.approx(110_000.0)
    finally:
        engine.dispose()

    # 2. Hedged MARGIN account (+50k BTC long, -50k ETH short) -> net_exposures is 100k GROSS,
    #    so SOL signaling on bar 2 is blocked by max_gross=1.0!
    btc = _make_linear_perp("BTCUSDT")
    eth = _make_linear_perp("ETHUSDT")
    sol = _make_linear_perp("SOLUSDT")
    hedged_strat = compile_strategy(
        Strategy("hedged_gross_cap")
        .long(enter=close == 100.0, exit=close < 0.0)
        .short(enter=close == 200.0, exit=close < 0.0)
        .size(pct_equity=0.5, max_gross=1.0),
        instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id, "SOLUSDT": sol.id},
        timeframe="1h",
    )
    # Bar 1: BTC=100 (LONG 50k), ETH=200 (SHORT 50k), SOL=50 (no signal)
    # Bar 2: SOL=100 signals LONG -> blocked because net_exposures=100k == max_gross!
    bars_h = (
        _make_bars(
            btc,
            [
                (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
                (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            ],
        )
        + _make_bars(
            eth,
            [
                (_T0_NS + 1 * _HOUR_NS, 200.0, 200.0, 200.0, 200.0, 10_000.0),
                (_T0_NS + 2 * _HOUR_NS, 200.0, 200.0, 200.0, 200.0, 10_000.0),
            ],
        )
        + _make_bars(
            sol,
            [
                (_T0_NS + 1 * _HOUR_NS, 50.0, 50.0, 50.0, 50.0, 10_000.0),
                (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            ],
        )
    )
    res_h = _run_engine(hedged_strat, instruments=[btc, eth, sol], bars=bars_h)
    assert res_h["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(500.0)
    assert res_h["net_positions"]["ETHUSDT.BINANCE"] == pytest.approx(-250.0)
    assert res_h["net_positions"]["SOLUSDT.BINANCE"] == pytest.approx(0.0)


def test_mode_a_ouo_protection_native_gtd_and_trailing_tp_bracket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify manage_contingent_orders/manage_gtd_expiry, OUO SL/TP, and trailing+TP bracket."""
    btc = _make_linear_perp("BTCUSDT")

    # 1. Default config enables manage_contingent_orders & manage_gtd_expiry; [sl, tp] uses OUO
    strat_ouo = compile_strategy(
        Strategy("ouo_check")
        .long(enter=close == 100.0, exit=close < 10.0)
        .size(qty=2.0)
        .stop_loss(offset=5.0)
        .take_profit(offset=10.0),
        instruments={"BTCUSDT": btc.id},
        timeframe="1h",
    )
    assert strat_ouo.config is not None
    assert strat_ouo.config.manage_contingent_orders is True
    assert strat_ouo.config.manage_gtd_expiry is True

    # Run with venue support_contingent_orders=False -> NT OrderManager cancels TP when SL fills!
    bars_ouo = _make_bars(
        btc,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 1_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 94.0, 94.5, 1_000.0),
            (_T0_NS + 3 * _HOUR_NS, 94.5, 115.0, 94.5, 114.0, 1_000.0),
        ],
    )
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            base_currency=Currency.from_str("USDT"),
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            support_contingent_orders=False,
        )
        engine.add_instrument(btc)
        engine.add_data(bars_ouo)
        engine.add_strategy(strat_ouo)
        engine.run()
        prot_orders = [o for o in engine.cache.orders() if o.is_reduce_only]
        assert len(prot_orders) == 2
        assert all(o.contingency_type is ContingencyType.OUO for o in prot_orders)
        assert len(engine.cache.orders_open()) == 0
        assert float(engine.portfolio.net_position(btc.id)) == pytest.approx(0.0)
    finally:
        engine.dispose()

    # 2. Local GTD expiry works when venue has support_gtd_orders=False
    strat_gtd = compile_strategy(
        Strategy("local_gtd_check")
        .long(
            enter=close == 100.0,
            exit=close < 10.0,
            order=Order.limit(at=90.0, expire="90m"),
        )
        .size(qty=1.0),
        instruments={"BTCUSDT": btc.id},
        timeframe="1h",
    )
    bars_gtd = _make_bars(
        btc,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 1_000.0),
            (_T0_NS + 2 * _HOUR_NS, 101.0, 101.0, 101.0, 101.0, 1_000.0),
            (_T0_NS + 3 * _HOUR_NS, 101.0, 101.0, 85.0, 86.0, 1_000.0),
        ],
    )
    engine_gtd = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine_gtd.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            base_currency=Currency.from_str("USDT"),
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            support_gtd_orders=False,
        )
        engine_gtd.add_instrument(btc)
        engine_gtd.add_data(bars_gtd)
        engine_gtd.add_strategy(strat_gtd)
        engine_gtd.run()
        assert len(engine_gtd.cache.positions()) == 0
        assert engine_gtd.cache.orders()[0].status is OrderStatus.CANCELED
    finally:
        engine_gtd.dispose()

    # 3. Trailing-stop + TP atomic OrderFactory.bracket under StopAnchor.LIMIT_PRICE
    strat_tb = compile_strategy(
        Strategy("trail_tp_bracket")
        .long(enter=close > 1000.0, exit=close < 1.0, order=Order.limit(at=95.0))
        .size(qty=1.0)
        .take_profit(offset=25.0)
        .trailing_stop(offset=5.0),
        instruments={"BTCUSDT": btc.id},
        timeframe="1h",
    )
    submitted_lists: list[list[Any]] = []
    engine_tb = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine_tb.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            base_currency=Currency.from_str("USDT"),
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        )
        engine_tb.add_instrument(btc)
        engine_tb.add_data(
            _make_bars(
                btc,
                [
                    (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 1_000.0),
                ],
            )
        )
        engine_tb.add_strategy(strat_tb)
        engine_tb.run()

        monkeypatch.setattr(
            strat_tb, "submit_order_list", lambda ol, *_a, **_kw: submitted_lists.append(list(ol))
        )
        leg = _PreparedEntryLeg(
            side=OrderSide.BUY,
            order_spec=Order.limit(at=95.0),
            entry_ref_px=95.0,
            entry_px_obj=btc.make_price(95.0),
            qty_obj=btc.make_qty(1.0),
            tif=TimeInForce.GTC,
            deadline_ns=None,
            frozen=FrozenRiskSpec(
                sl_anchor=StopAnchor.LIMIT_PRICE,
                tp_kind=PriceRuleKind.OFFSET,
                tp_val=25.0,
                trail_kind=PriceRuleKind.OFFSET,
                trail_val=5.0,
            ),
            sl_f=math.nan,
            tp_f=120.0,
        )
        strat_tb._mode_a._submit_contingent_bracket_or_oto(
            idx=0,
            lfsm=strat_tb.lifecycle_fsms[0],
            iid=btc.id,
            inst=btc,
            leg=leg,
            ts_event=_T0_NS + 1 * _HOUR_NS,
        )
        assert len(submitted_lists) == 1
        ol = submitted_lists[0]
        assert [o.order_type for o in ol] == [
            OrderType.LIMIT,
            OrderType.TRAILING_STOP_MARKET,
            OrderType.LIMIT,
        ]
        assert [o.contingency_type for o in ol] == [
            ContingencyType.OTO,
            ContingencyType.OUO,
            ContingencyType.OUO,
        ]
        assert strat_tb.lifecycle_fsms[0].ctx.trail_order_id == ol[1].client_order_id
        assert strat_tb.lifecycle_fsms[0].ctx.tp_order_id == ol[2].client_order_id
    finally:
        engine_tb.dispose()


def test_mode_b_session_flatten_delegates_to_close_all_positions() -> None:
    """Mode B session_flatten flattens open legs via cancel_all_orders + close_all_positions."""
    btc = _make_linear_perp("BTCUSDT")
    strat_mb = compile_strategy(
        Strategy("mode_b_sf_close_all")
        .weights({"BTCUSDT": 0.5})
        .session_flatten("02:00", tz="UTC"),
        instruments={"BTCUSDT": btc.id},
        timeframe="1h",
    )
    # _T0_NS is 2025-01-01 00:00 UTC -> bar 1 opens at 01:00, bar 2 flattens at 02:00
    bars_mb = _make_bars(
        btc,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            (_T0_NS + 2 * _HOUR_NS, 102.0, 102.0, 102.0, 102.0, 10_000.0),
        ],
    )
    res_mb = _run_engine(strat_mb, instruments=[btc], bars=bars_mb)
    assert res_mb["diagnostics"]["session_flattens"] == 1
    assert res_mb["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(0.0)
    assert any(o.is_reduce_only and o.side is OrderSide.SELL for o in res_mb["orders"])


def test_inverse_perp_valuation_multi_currency_margin_uses_settlement_currency() -> None:
    """Inverse perp under base_currency=None resolves BTC settlement currency, not USD quote."""
    inv = CryptoPerpetual(
        instrument_id=InstrumentId.from_str("BTCUSD-PERP.BITMEX"),
        raw_symbol=Symbol("BTCUSD-PERP"),
        base_currency=Currency.from_str("BTC"),
        quote_currency=Currency.from_str("USD"),
        settlement_currency=Currency.from_str("BTC"),
        is_inverse=True,
        price_precision=1,
        size_precision=0,
        price_increment=Price.from_str("0.5"),
        size_increment=Quantity.from_str("1"),
        multiplier=Quantity.from_str("1"),
        ts_event=0,
        ts_init=0,
    )
    strat = compile_strategy(
        Strategy("inv_multi_ccy")
        .long(enter=close == 10_000.0, exit=close < 0.0)
        .size(pct_equity=0.5),
        instruments={"BTCUSD": inv.id},
        timeframe="1h",
    )
    bars = _make_bars(
        inv,
        [
            (_T0_NS + 1 * _HOUR_NS, 10_000.0, 10_000.0, 10_000.0, 10_000.0, 100_000.0),
            (_T0_NS + 2 * _HOUR_NS, 10_000.0, 20_000.0, 10_000.0, 20_000.0, 100_000.0),
        ],
    )
    engine = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        engine.add_venue(
            venue=Venue("BITMEX"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(10.0, Currency.from_str("BTC"))],
            base_currency=None,
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        )
        engine.add_instrument(inv)
        engine.add_data(bars)
        engine.add_strategy(strat)
        engine.run()
        eq_pts = strat.naughty_equity_points()
        assert eq_pts[0][1] == pytest.approx(10.0)
        assert eq_pts[1][1] == pytest.approx(12.5, abs=1e-3)
        assert float(engine.portfolio.net_position(inv.id)) == pytest.approx(50_000.0)
    finally:
        engine.dispose()


@pytest.mark.parametrize("support_co", [True, False])
def test_limit_price_bracket_fallback_partial_fill_race_and_ouo_scaleout(
    support_co: bool,
) -> None:
    """Verify LIMIT_PRICE fallback without native OTO, partial-fill race flattening, & OUO BE."""
    # 1. LIMIT_PRICE bracket on venue with/without native contingent orders -> TP closes cleanly
    btc1 = _make_linear_perp("BTCUSDT")
    strat1 = compile_strategy(
        Strategy("lp_bracket_fallback")
        .long(enter=close == 100.0, exit=close < 0.0, order=Order.limit(at=99.0))
        .size(pct_equity=0.5)
        .stop_loss(pct=0.05, sl_anchor=StopAnchor.LIMIT_PRICE)
        .take_profit(pct=0.10),
        instruments={"BTCUSDT": btc1.id},
        timeframe="1h",
    )
    bars1 = _make_bars(
        btc1,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 98.5, 99.5, 10_000.0),
            (_T0_NS + 3 * _HOUR_NS, 99.5, 110.0, 99.0, 109.5, 10_000.0),
        ],
    )
    eng1 = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        eng1.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            support_contingent_orders=support_co,
        )
        eng1.add_instrument(btc1)
        eng1.add_data(bars1)
        eng1.add_strategy(strat1)
        eng1.run()
        assert strat1.naughty_diagnostics()["tp_hits"] == 1
        assert float(eng1.portfolio.net_position(btc1.id)) == pytest.approx(0.0)
        assert strat1.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    finally:
        eng1.dispose()

    # 2. Partial entry fill whose TP closes before entry cancel settles -> late fill flattened
    btc2 = _make_linear_perp("BTCUSDT")
    strat2 = compile_strategy(
        Strategy("partial_entry_race")
        .long(enter=close == 100.0, exit=close < 0.0, order=Order.limit(at=99.0))
        .size(pct_equity=0.5)
        .stop_loss(pct=0.05, sl_anchor=StopAnchor.LIMIT_PRICE)
        .take_profit(pct=0.10),
        instruments={"BTCUSDT": btc2.id},
        timeframe="1h",
    )
    bars2 = _make_bars(
        btc2,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 1_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 100.0, 98.5, 99.5, 1_000.0),
            (_T0_NS + 3 * _HOUR_NS, 99.5, 110.0, 99.0, 109.5, 1_000.0),
        ],
    )
    eng2 = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        eng2.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            support_contingent_orders=support_co,
        )
        eng2.add_instrument(btc2)
        eng2.add_data(bars2)
        eng2.add_strategy(strat2)
        eng2.run()
        assert strat2.naughty_diagnostics()["tp_hits"] == 1
        assert float(eng2.portfolio.net_position(btc2.id)) == pytest.approx(0.0)
        assert strat2.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    finally:
        eng2.dispose()

    # 3. OUO SL+TP scale-out + same-bar BE issues single SL modify and delegates TP qty via OUO
    btc3 = _make_linear_perp("BTCUSDT")
    strat3 = compile_strategy(
        Strategy("ouo_scaleout_single_mod")
        .long(enter=close == 100.0, exit=close < 0.0)
        .size(pct_equity=0.5)
        .stop_loss(pct=0.05)
        .take_profit(pct=0.20)
        .scale_out(pct=0.10, fraction=0.5),
        instruments={"BTCUSDT": btc3.id},
        timeframe="1h",
    )
    bars3 = _make_bars(
        btc3,
        [
            (_T0_NS + 1 * _HOUR_NS, 100.0, 100.0, 100.0, 100.0, 10_000.0),
            (_T0_NS + 2 * _HOUR_NS, 100.0, 111.0, 100.0, 111.0, 10_000.0),
            (_T0_NS + 3 * _HOUR_NS, 111.0, 121.0, 110.0, 121.0, 10_000.0),
        ],
    )
    eng3 = BacktestEngine(BacktestEngineConfig(bypass_logging=True))
    try:
        eng3.add_venue(
            venue=Venue("BINANCE"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, Currency.from_str("USDT"))],
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            support_contingent_orders=support_co,
        )
        eng3.add_instrument(btc3)
        eng3.add_data(bars3)
        eng3.add_strategy(strat3)
        eng3.run()
        assert strat3.naughty_diagnostics()["scale_outs"] == 1
        assert strat3.naughty_diagnostics()["tp_hits"] == 1
        assert float(eng3.portfolio.net_position(btc3.id)) == pytest.approx(0.0)
        sl_ord = next(o for o in eng3.cache.orders() if o.order_type is OrderType.STOP_MARKET)
        tp_ord = next(o for o in eng3.cache.orders() if o.order_type is OrderType.LIMIT)
        assert sum(type(e).__name__ == "OrderPendingUpdate" for e in sl_ord.events()) == 1
        assert sum(type(e).__name__ == "OrderPendingUpdate" for e in tp_ord.events()) == 1
    finally:
        eng3.dispose()
