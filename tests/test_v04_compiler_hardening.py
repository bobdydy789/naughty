"""Regression tests for v0.4 compiler hardening: hydration, reconcile, OCO races, precompute."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from nautilus_trader.model import (
    BarAggregation,
    ClientOrderId,
    OrderSide,
    OrderType,
    Price,
    Quantity,
)

import naughty as nt
from conftest import HOUR_NS, T0_NS, make_bars, make_linear_perp
from naughty.compiler import FlushBatch, LifecycleState, compile_strategy
from naughty.compiler.lifecycle import FrozenRiskSpec
from naughty.compiler.persistence import reconcile_open_state
from naughty.expr import close, high, in_session
from naughty.expr.session import session_range
from naughty.live.parity import _snapshot_mode_a_lifecycles, verify_parity
from naughty.runner.data import normalize_ohlcv_frame
from naughty.strategy import Order, PriceRuleKind, Strategy, StrategyMode
from naughty.ta import rolling_max


def _ns(dt: datetime) -> int:
    return int(dt.timestamp()) * 1_000_000_000


def _make_df(
    ts: list[int],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    aux: dict[str, list[float]] | None = None,
) -> pl.DataFrame:
    cols: dict[str, pl.Series] = {
        "ts_event": pl.Series(ts, dtype=pl.Int64),
        "open": pl.Series(closes, dtype=pl.Float64),
        "high": pl.Series(highs, dtype=pl.Float64),
        "low": pl.Series(lows, dtype=pl.Float64),
        "close": pl.Series(closes, dtype=pl.Float64),
        "volume": pl.Series([100.0] * len(ts), dtype=pl.Float64),
        **({k: pl.Series(v, dtype=pl.Float64) for k, v in aux.items()} if aux else {}),
    }
    return pl.DataFrame(cols)


def _make_reconcile_strategy(*, size_kw: dict[str, Any] | None = None) -> tuple[Strategy, Any, Any]:
    sig = in_session("UTC", "01:00", "01:00")
    strat = (
        Strategy("oco_reconcile")
        .long(enter=sig, order=Order.stop(at=105.0, expire="3h"), reenter="on_reset")
        .short(enter=sig, order=Order.stop(at=95.0, expire="3h"), reenter="on_reset")
        .entry_conflict("oco")
        .size(**(size_kw or {"qty": 10.0}))
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.04, short_pct=0.05)
        .session_flatten("06:00", tz="UTC")
    )
    inst = make_linear_perp("BTCUSDT")
    return strat, inst, compile_strategy(strat, instruments={"BTCUSDT": inst.id}, timeframe="1h")


def _begin_oco_entry(
    compiled: Any,
    *,
    buy_cid: ClientOrderId | None = None,
    sell_cid: ClientOrderId | None = None,
    buy_risk: FrozenRiskSpec | None = None,
    sell_risk: FrozenRiskSpec | None = None,
    deadline_ns: int | None = None,
    register: bool = False,
) -> tuple[ClientOrderId, ClientOrderId]:
    b_cid = buy_cid or ClientOrderId("O-BUY-1")
    s_cid = sell_cid or ClientOrderId("O-SELL-2")
    if register:
        compiled._order_to_tradable_idx[b_cid] = 0
        compiled._order_to_tradable_idx[s_cid] = 0
    compiled.lifecycle_fsms[0].begin_entry(
        side=OrderSide.BUY,
        entry_order_id=b_cid,
        ts_event=T0_NS + HOUR_NS,
        deadline_ns=deadline_ns,
        frozen_risk=buy_risk or FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.02),
        oco_side=OrderSide.SELL,
        oco_entry_order_id=s_cid,
        oco_deadline_ns=deadline_ns,
        oco_frozen_risk=sell_risk or FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.03),
    )
    return b_cid, s_cid


def _reconcile(
    compiled: Any,
    *,
    open_orders: list[Any] | None = None,
    open_positions: list[Any] | None = None,
    net_pos: float = 0.0,
    ts: int = T0_NS + 2 * HOUR_NS,
    cancel_cb: Any = None,
    protect_cb: Any = None,
) -> None:
    reconcile_open_state(
        mode=StrategyMode.MODE_A,
        tradable_inst_ids=compiled._tradable_inst_ids,
        lifecycles=compiled.lifecycle_fsms,
        order_to_tradable_idx=compiled._order_to_tradable_idx,
        rebalancer=compiled.rebalancer_fsm,
        loaded_from_state=True,
        cache=SimpleNamespace(
            orders_open=lambda **_kw: open_orders or [],
            positions_open=lambda **_kw: open_positions or [],
        ),
        portfolio=SimpleNamespace(net_position=lambda _iid: net_pos),
        clock=SimpleNamespace(timestamp_ns=lambda: ts),
        strategy_id=compiled.strategy_id,
        cancel_order_cb=cancel_cb,
        protect_position_cb=protect_cb,
    )


def _mock_order(cid: ClientOrderId, inst: Any, leaves: float, qty: float | None = None) -> Any:
    return SimpleNamespace(
        client_order_id=cid,
        order_type=OrderType.STOP_MARKET,
        leaves_qty=Quantity(leaves, inst.size_precision),
        quantity=Quantity(leaves if qty is None else qty, inst.size_precision),
        is_reduce_only=False,
    )


def _fill(compiled: Any, cid: ClientOrderId, inst: Any, qty: float, px: float) -> None:
    compiled._mode_a.on_order_filled(
        cast(
            "Any",
            SimpleNamespace(
                client_order_id=cid,
                instrument_id=inst.id,
                last_qty=Quantity(qty, inst.size_precision),
                last_px=Price(px, inst.price_precision),
                ts_event=T0_NS + 2 * HOUR_NS,
            ),
        ),
        precomp=compiled._precomp,
        is_live=True,
    )


def _attach_mock_host(
    compiled: Any,
    inst: Any,
    *,
    open_orders: dict[ClientOrderId, Any],
    net_pos_box: list[float],
) -> tuple[list[Any], list[ClientOrderId], list[tuple[ClientOrderId, Any]]]:
    seq, submitted, canceled, modified = [0], [], [], []

    def _next_cid() -> ClientOrderId:
        seq[0] += 1
        return ClientOrderId(f"O-MOCK-{seq[0]}")

    def _submit(order: Any) -> None:
        submitted.append(order)
        open_orders[order.client_order_id] = order

    def _modify(cid: ClientOrderId, **kwargs: Any) -> None:
        modified.append((cid, kwargs))
        if cid in open_orders and "quantity" in kwargs:
            open_orders[cid].quantity = kwargs["quantity"]

    def _mk(order_type: OrderType, **kw: Any) -> Any:
        qty = kw["quantity"]
        return SimpleNamespace(
            client_order_id=_next_cid(),
            order_type=order_type,
            leaves_qty=qty,
            is_reduce_only=kw.pop("reduce_only", False),
            **kw,
        )

    compiled._mode_a._host = SimpleNamespace(
        trader_id=compiled.trader_id or SimpleNamespace(),
        strategy_id=compiled.strategy_id,
        clock=SimpleNamespace(timestamp_ns=lambda: T0_NS + 2 * HOUR_NS),
        cache=SimpleNamespace(
            instrument=lambda _iid: inst,
            order=open_orders.get,
            is_order_open=open_orders.__contains__,
            is_order_pending_cancel_local=lambda _cid: False,
        ),
        portfolio=SimpleNamespace(net_position=lambda _iid: net_pos_box[0]),
        order_factory=SimpleNamespace(
            generate_client_order_id=_next_cid,
            generate_order_list_id=SimpleNamespace,
            market=lambda **kw: _mk(OrderType.MARKET, **kw),
            stop_market=lambda **kw: _mk(OrderType.STOP_MARKET, **kw),
            limit=lambda **kw: _mk(OrderType.LIMIT, **kw),
        ),
        submit_order=_submit,
        submit_order_list=lambda orders: [_submit(o) for o in orders],
        cancel_order=canceled.append,
        modify_order=_modify,
    )
    return submitted, canceled, modified


# --- 1. Truncated warmup hydration after on_load preserves value_when & session_range ---


@pytest.mark.parametrize("via_bars", [False, True])
def test_truncated_hydration_and_historical_bars_preserve_value_when_and_session_range(
    via_bars: bool,
) -> None:
    """Hydrating a truncated window after on_load preserves value_when and session_range."""
    d1, d2 = datetime(2025, 1, 6, 14, 0, tzinfo=UTC), datetime(2025, 1, 7, 14, 0, tzinfo=UTC)
    rows = [
        (
            _ns(d0 + timedelta(minutes=m)),
            base + (50.0 if m == 31 else 5.0),
            base - (10.0 if m == 31 else 5.0),
            base + (12.0 if m == 31 else 0.0),
        )
        for base, d0 in ((100.0, d1), (200.0, d2))
        for m in range(1, 61)
    ]
    df = _make_df(
        [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]
    )
    orb = session_range("America/New_York", "09:31", "09:45")
    orb_5m = session_range("America/New_York", "09:35", "09:45").tf("5m")
    vw = close.value_when(
        in_session("America/New_York", "09:31", "09:31"),
        reset=in_session("America/New_York", "09:05", "09:05"),
    )
    strat = (
        Strategy("trunc_hydrate_state")
        .long(enter=close > close.sma(10))
        .size(qty=1.0)
        .watch(oh=orb.high, ol=orb.low, oh5=orb_5m.high, vw=vw)
    )
    inst = make_linear_perp("BTCUSDT")
    inst_map = {"ES": inst.id}

    c1 = strat.compile(instruments=inst_map, timeframe="1m")
    c1.naughty_hydrate_warmup_frames({"ES": df}, base_timeframe="1m")
    blob = c1.on_save()
    saved_sr, saved_vw = c1._tape.dump_session_range_state(), c1._tape.dump_value_when_state()

    df_trunc = df.slice(30, 60)  # Day 1 09:31..Day 2 09:30 (hits Day 1 latch + Day 2 reset)
    c2 = strat.compile(instruments=inst_map, timeframe="1m")
    c2.on_load(blob)
    if via_bars:
        rows_t = [
            (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
            for r in df_trunc.iter_rows()
        ]
        c2.on_historical_bars(make_bars(inst, rows_t, step=1, agg=BarAggregation.MINUTE))
    else:
        c2.naughty_hydrate_warmup_frames({"ES": df_trunc}, base_timeframe="1m")

    assert c2._tape.dump_session_range_state() == saved_sr
    assert c2._tape.dump_value_when_state() == saved_vw
    watch_sid = {name: sid for name, sid, _ in c2._watch_items}
    for k, expected in (("oh", 250.0), ("ol", 190.0), ("oh5", 250.0), ("vw", 212.0)):
        assert math.isclose(float(c2._tape.fbuf[watch_sid[k], 0]), expected)


# --- 2. reconcile_open_state for Mode-A ENTRY_WORKING (OCO offline fill / expiry / cancel) ---


def test_reconcile_open_state_offline_oco_fill_promotes_risk_cancels_sibling_and_protects() -> None:
    strat, inst, compiled = _make_reconcile_strategy()
    buy_cid, _ = _begin_oco_entry(
        compiled,
        buy_risk=FrozenRiskSpec(
            sl_kind=PriceRuleKind.PCT, sl_val=0.02, tp_kind=PriceRuleKind.PCT, tp_val=0.04
        ),
        sell_risk=FrozenRiskSpec(
            sl_kind=PriceRuleKind.PCT, sl_val=0.03, tp_kind=PriceRuleKind.PCT, tp_val=0.05
        ),
        deadline_ns=T0_NS + 4 * HOUR_NS,
    )
    reloaded = compile_strategy(strat, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    reloaded.on_load(compiled.on_save())

    canceled: list[ClientOrderId | None] = []
    protected: list[int] = []
    _reconcile(
        reloaded,
        open_orders=[_mock_order(buy_cid, inst, 10.0)],
        open_positions=[SimpleNamespace(avg_px_open=95.0, ts_opened=T0_NS + 2 * HOUR_NS)],
        net_pos=-10.0,
        cancel_cb=canceled.append,
        protect_cb=protected.append,
    )
    ctx = reloaded.lifecycle_fsms[0].ctx
    assert ctx.state is LifecycleState.OPEN_PROTECTED and ctx.side is OrderSide.SELL
    assert math.isclose(ctx.filled_qty, 10.0) and math.isclose(ctx.avg_entry_px, 95.0)
    assert (ctx.entry_order_id, ctx.oco_entry_order_id, ctx.oco_side, ctx.oco_frozen_risk) == (
        None,
        None,
        None,
        None,
    )
    assert math.isclose(ctx.frozen_risk.sl_val, 0.03) and math.isclose(ctx.frozen_risk.tp_val, 0.05)
    assert canceled == [buy_cid] and protected == [0]


@pytest.mark.parametrize("sell_still_open", [False, True])
def test_reconcile_open_state_offline_double_expiry_and_single_cancel(
    sell_still_open: bool,
) -> None:
    strat, inst, compiled = _make_reconcile_strategy()
    _, sell_cid = _begin_oco_entry(compiled, deadline_ns=T0_NS + 4 * HOUR_NS)
    reloaded = compile_strategy(strat, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    reloaded.on_load(compiled.on_save())

    canceled: list[ClientOrderId | None] = []
    _reconcile(
        reloaded,
        open_orders=[_mock_order(sell_cid, inst, 10.0)] if sell_still_open else [],
        ts=T0_NS + (2 if sell_still_open else 5) * HOUR_NS,
        cancel_cb=canceled.append,
    )
    ctx = reloaded.lifecycle_fsms[0].ctx
    assert ctx.oco_entry_order_id is None
    if sell_still_open:
        assert ctx.state is LifecycleState.ENTRY_WORKING
        assert ctx.entry_order_id == sell_cid and ctx.side is OrderSide.SELL
        assert canceled == [sell_cid]
    else:
        assert ctx.state is LifecycleState.FLAT_READY and ctx.entry_order_id is None


# --- 3. Live OCO cancel-in-flight double-fill race + non-OCO sibling cancel + partial fill ---


def test_live_oco_cancel_in_flight_double_fill_asymmetric_flip_flattens_safely() -> None:
    """Late fill of canceling OCO sibling with larger qty cancels wrong SL/TP and flattens."""
    _, inst, compiled = _make_reconcile_strategy(size_kw={"pct_equity": 0.5})
    buy_cid, sell_cid = _begin_oco_entry(
        compiled,
        buy_risk=FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.02),
        sell_risk=FrozenRiskSpec(sl_kind=PriceRuleKind.PCT, sl_val=0.02),
        register=True,
    )
    open_orders = {
        buy_cid: _mock_order(buy_cid, inst, 0.0, 9.0),
        sell_cid: _mock_order(sell_cid, inst, 11.0, 11.0),
    }
    net_pos_box = [9.0]
    submitted, canceled, _ = _attach_mock_host(
        compiled, inst, open_orders=open_orders, net_pos_box=net_pos_box
    )

    _fill(compiled, buy_cid, inst, 9.0, 105.0)
    assert sell_cid in canceled and sell_cid in compiled._mode_a._canceling_oco_siblings
    assert buy_cid not in compiled._order_to_tradable_idx
    sl_cid = compiled.lifecycle_fsms[0].ctx.sl_order_id
    assert sl_cid is not None

    open_orders[sell_cid].leaves_qty = Quantity(0.0, inst.size_precision)
    net_pos_box[0] = -2.0
    _fill(compiled, sell_cid, inst, 11.0, 95.0)

    ctx = compiled.lifecycle_fsms[0].ctx
    assert sl_cid in canceled and ctx.state is LifecycleState.EXITING and ctx.side is OrderSide.SELL
    flatten = submitted[-1]
    assert flatten.order_type is OrderType.MARKET and flatten.order_side is OrderSide.BUY
    assert math.isclose(float(flatten.quantity.as_double()), 2.0) and flatten.is_reduce_only is True
    assert sell_cid not in compiled._mode_a._canceling_oco_siblings
    assert sell_cid not in compiled._order_to_tradable_idx


def test_live_oco_single_leg_unfilled_termination_cancels_surviving_sibling() -> None:
    """On a non-OCO live venue, rejecting/expiring leg 1 cancels leg 2 via CANCEL_OCO_SIBLING."""
    _, inst, compiled = _make_reconcile_strategy()
    buy_cid, sell_cid = _begin_oco_entry(
        compiled, buy_risk=FrozenRiskSpec(), sell_risk=FrozenRiskSpec(), register=True
    )
    open_orders = {sell_cid: _mock_order(sell_cid, inst, 10.0)}
    _, canceled, _ = _attach_mock_host(compiled, inst, open_orders=open_orders, net_pos_box=[0.0])

    compiled._mode_a.handle_terminal_nonfill(
        buy_cid, inst.id, precomp=compiled._precomp, is_live=True
    )
    assert canceled == [sell_cid]
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.ENTRY_WORKING
    assert compiled.lifecycle_fsms[0].ctx.entry_order_id == sell_cid
    assert buy_cid not in compiled._order_to_tradable_idx

    open_orders.pop(sell_cid, None)
    compiled._mode_a.handle_terminal_nonfill(
        sell_cid, inst.id, precomp=compiled._precomp, is_live=True
    )
    assert compiled.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY
    assert compiled._order_to_tradable_idx == {}


def test_oco_partial_fill_promoted_leg_resizes_protection_cleanly() -> None:
    """Partial fill on promoted OCO leg cancels sibling, protects partial, then resizes on fill."""
    _, inst, compiled = _make_reconcile_strategy()
    buy_cid, sell_cid = _begin_oco_entry(compiled, register=True)
    open_orders = {
        buy_cid: _mock_order(buy_cid, inst, 10.0),
        sell_cid: _mock_order(sell_cid, inst, 6.0, 10.0),
    }
    _, canceled, modified = _attach_mock_host(
        compiled, inst, open_orders=open_orders, net_pos_box=[-4.0]
    )

    _fill(compiled, sell_cid, inst, 4.0, 95.0)
    ctx = compiled.lifecycle_fsms[0].ctx
    assert ctx.state is LifecycleState.OPEN_PROTECTED and ctx.side is OrderSide.SELL
    assert ctx.entry_order_id == sell_cid and ctx.oco_entry_order_id is None and buy_cid in canceled
    assert math.isclose(ctx.filled_qty, 4.0) and math.isclose(ctx.protected_qty, 4.0)
    assert math.isclose(ctx.frozen_risk.sl_val, 0.03)

    open_orders[sell_cid].leaves_qty = Quantity(0.0, inst.size_precision)
    _fill(compiled, sell_cid, inst, 6.0, 94.0)
    assert ctx.entry_order_id is None
    assert math.isclose(ctx.filled_qty, 10.0) and math.isclose(ctx.protected_qty, 10.0)
    assert any(
        cid == ctx.sl_order_id
        and "quantity" in kw
        and math.isclose(float(kw["quantity"].as_double()), 10.0)
        for cid, kw in modified
    )


# --- 4. Vectorized precompute vs streaming tape edge-case parity ---


def test_vectorized_session_range_and_value_when_skip_nan_inf_parity() -> None:
    """Vectorized precompute matches streaming tape bit-for-bit on gaps, NaN/inf, multi-sym."""
    ts_all = [
        _ns(d0 + timedelta(hours=h))
        for d0 in (datetime(2025, 1, 6, 8, 0, tzinfo=UTC), datetime(2025, 1, 7, 8, 0, tzinfo=UTC))
        for h in range(6)
    ]
    btc_hi = [
        100.0,
        math.nan,
        112.0,
        math.inf,
        115.0,
        200.0,
        99.0,
        108.0,
        111.0,
        109.0,
        150.0,
        155.0,
    ]
    btc_lo = [95.0, -math.inf, 91.0, math.nan, 90.0, 50.0, 88.0, 87.0, 89.0, 86.0, 40.0, 45.0]
    btc_c = [98.0, 101.0, 102.0, 103.0, 104.0, 105.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0]
    eth_keep = [0, 2, 3, 4, 5, 6, 10, 11]
    eth_c = [195.0 + i for i in eth_keep]

    df_btc = _make_df(
        ts_all,
        [c + 2.0 for c in btc_c],
        [c - 2.0 for c in btc_c],
        btc_c,
        aux={"sig_hi": btc_hi, "sig_lo": btc_lo},
    )
    df_eth = _make_df(
        [ts_all[i] for i in eth_keep],
        [c + 2.0 for c in eth_c],
        [c - 2.0 for c in eth_c],
        eth_c,
        aux={
            "sig_hi": [200.0 + i * 2.0 for i in eth_keep],
            "sig_lo": [190.0 - i * 1.5 for i in eth_keep],
        },
    )

    sr = session_range(
        "UTC", "09:00", "11:00", high_expr=nt.stream("sig_hi"), low_expr=nt.stream("sig_lo")
    )
    vw = nt.stream("sig_hi").value_when(close >= 102.0, reset=in_session("UTC", "08:00", "08:00"))
    strat = (
        Strategy("vec_sr_vw_edge")
        .long(enter=close < 0.0)
        .size(qty=1.0)
        .watch(h=sr.high, lo=sr.low, m=sr.mid, w=sr.width, vw=vw)
    )
    precomp_w = nt.run(
        strat, data={"BTC": df_btc, "ETH": df_eth}, timeframe="1h", missing_bar="skip"
    ).watched()

    compiled = strat.compile(
        instruments={"BTC": "BTCUSDT-PERP.BINANCE", "ETH": "ETHUSDT-PERP.BINANCE"},
        timeframe="1h",
        missing_bar="skip",
    )
    tape = compiled._tape
    by_ts: dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]] = {}
    aux_payload: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
    for sym, df in (("BTC", df_btc), ("ETH", df_eth)):
        sym_i = tape.sym_to_idx[sym]
        s = normalize_ohlcv_frame(df, timeframe="1h")
        aux_payload[(sym, "1h")] = (s.ts_event, s.aux)
        for r in range(len(s)):
            by_ts.setdefault(int(s.ts_event[r]), {})[(0, sym_i)] = (
                float(s.open[r]),
                float(s.high[r]),
                float(s.low[r]),
                float(s.close[r]),
                float(s.volume[r]),
            )
    compiled.naughty_ingest_aux_series(aux_payload)
    watch_sid = {name: sid for name, sid, _ in compiled._watch_items}
    cols = ("h", "lo", "m", "w", "vw")
    stream_out: dict[str, dict[str, list[float]]] = {
        sym: {k: [] for k in cols} for sym in ("BTC", "ETH")
    }
    for ts_ev in sorted(by_ts):
        compiled.naughty_step_timeframe(0, FlushBatch(ts_event=ts_ev, bars=by_ts[ts_ev]))
        for sym_i, sym in enumerate(compiled._tradable_symbols):
            for k in cols:
                stream_out[sym][k].append(float(tape.fbuf[watch_sid[k], sym_i]))

    for sym in ("BTC", "ETH"):
        sub = precomp_w.filter(pl.col("symbol") == sym)
        for col in cols:
            actual, expected = sub[col].to_list(), stream_out[sym][col]
            assert len(actual) == len(expected)
            for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
                if math.isnan(e):
                    assert math.isnan(a), f"{sym}.{col}[{i}]: expected NaN, got {a}"
                else:
                    assert math.isclose(a, e, abs_tol=1e-12), f"{sym}.{col}[{i}]: {a} != {e}"

    btc_h = precomp_w.filter(pl.col("symbol") == "BTC")["h"].to_list()
    assert math.isnan(btc_h[1]) and math.isclose(btc_h[2], 112.0)
    assert math.isclose(precomp_w.filter(pl.col("symbol") == "ETH")["h"].to_list()[-1], 206.0)


# --- 5. Parity snapshot includes OCO fields + truncated Path (c) checkpoint parity ---


def test_parity_lifecycle_snapshot_includes_oco_and_truncated_checkpoint_works() -> None:
    _, _, compiled = _make_reconcile_strategy()
    _begin_oco_entry(
        compiled,
        buy_cid=ClientOrderId("O-B"),
        sell_cid=ClientOrderId("O-S"),
        sell_risk=FrozenRiskSpec(
            sl_kind=PriceRuleKind.PCT, sl_val=0.03, tp_kind=PriceRuleKind.PCT, tp_val=0.05
        ),
    )
    snap = _snapshot_mode_a_lifecycles(compiled)["BTCUSDT"]
    assert (snap[0], snap[9], snap[10], snap[12], snap[13]) == (
        "entry_working",
        "SELL",
        True,
        "pct",
        "pct",
    )

    d0 = datetime(2025, 1, 6, 14, 0, tzinfo=UTC)
    hs = [100.0 + (m % 17) * 0.5 for m in range(1, 181)]
    ls = [99.0 - (m % 13) * 0.4 for m in range(1, 181)]
    df = _make_df(
        [_ns(d0 + timedelta(minutes=m)) for m in range(1, 181)],
        hs,
        ls,
        [0.5 * (h + lo) for h, lo in zip(hs, ls, strict=True)],
    )
    orb = session_range("America/New_York", "09:31", "09:45")
    vw = close.value_when(in_session("America/New_York", "09:45", "09:45"))
    strat = (
        Strategy("fir_trunc_parity")
        .long(enter=close > rolling_max(high, 4), order=Order.stop(at=orb.high + 1.0, expire="10m"))
        .short(enter=close > rolling_max(high, 4), order=Order.stop(at=orb.low - 1.0, expire="10m"))
        .entry_conflict("oco")
        .size(qty=1.0)
        .watch(oh=orb.high, ol=orb.low, vw=vw)
    )
    report = verify_parity(strat, data={"ES": df}, timeframe="1m", warmup_bars=40, restart_bar=120)
    assert report.passed, report.summary()
    assert report.max_abs_diff == 0.0


@pytest.mark.parametrize(
    ("saved_state", "reenter", "expected_state"),
    [
        (LifecycleState.OPEN_PROTECTED, "immediate", LifecycleState.FLAT_READY),
        (LifecycleState.OPEN_PROTECTED, "on_reset", LifecycleState.FLAT_LOCKOUT),
        (LifecycleState.EXITING, "immediate", LifecycleState.FLAT_READY),
        (LifecycleState.REVERSING, "on_reset", LifecycleState.FLAT_READY),
    ],
)
def test_reconcile_open_state_offline_position_closed_cancels_stale_and_resets(
    saved_state: LifecycleState,
    reenter: str,
    expected_state: LifecycleState,
) -> None:
    """Loaded OPEN/EXITING/REVERSING state reconciles cleanly when position closed offline."""
    inst = make_linear_perp("BTCUSDT")
    strat = (
        Strategy("reconcile_offline_close")
        .long(enter=close > 100.0, exit=close < 90.0, reenter=cast("Any", reenter))
        .size(qty=1.0)
        .stop_loss(pct=0.05)
    )
    compiled = compile_strategy(strat, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    sl_cid = ClientOrderId("O-STALE-SL")
    lctx = compiled.lifecycle_fsms[0].ctx
    lctx.state = saved_state
    lctx.side = OrderSide.BUY
    lctx.filled_qty = 1.0
    lctx.avg_entry_px = 100.0
    lctx.sl_order_id = sl_cid
    if saved_state is LifecycleState.REVERSING:
        lctx.pending_reverse_side = OrderSide.SELL

    reloaded = compile_strategy(strat, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    reloaded.on_load(compiled.on_save())

    canceled: list[ClientOrderId | None] = []
    _reconcile(
        reloaded,
        open_orders=[_mock_order(sl_cid, inst, 1.0)],
        net_pos=0.0,
        cancel_cb=canceled.append,
    )
    rctx = reloaded.lifecycle_fsms[0].ctx
    assert rctx.state is expected_state
    assert rctx.sl_order_id is None
    assert rctx.filled_qty == 0.0
    assert canceled == [sl_cid]
