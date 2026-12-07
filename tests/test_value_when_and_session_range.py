"""Tests for causal O(1) float latching (value_when) and intraday session_range."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.compiler import FlushBatch
from naughty.expr import ExprDType, InvalidExprError, close, high, in_session, low
from naughty.expr.ast import ValueWhenExpr, value_when
from naughty.expr.session import (
    _NO_SESSION,
    SessionRangeFieldExpr,
    SessionRangeNode,
    SessionRangeOutput,
    session_range,
)
from naughty.runner.data import normalize_ohlcv_frame, resample_closed_bars

if TYPE_CHECKING:
    from collections.abc import Callable


def _ns(dt: datetime) -> int:
    return int(dt.timestamp()) * 1_000_000_000


def _make_bar_df(
    timestamps_ns: list[int],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    opens: list[float] | None = None,
    volumes: list[float] | None = None,
    aux: dict[str, list[float]] | None = None,
) -> pl.DataFrame:
    n = len(timestamps_ns)
    cols: dict[str, pl.Series] = {
        "ts_event": pl.Series(timestamps_ns, dtype=pl.Int64),
        "open": pl.Series(opens if opens is not None else closes, dtype=pl.Float64),
        "high": pl.Series(highs, dtype=pl.Float64),
        "low": pl.Series(lows, dtype=pl.Float64),
        "close": pl.Series(closes, dtype=pl.Float64),
        "volume": pl.Series(volumes if volumes is not None else [100.0] * n, dtype=pl.Float64),
    }
    if aux:
        for k, vals in aux.items():
            cols[k] = pl.Series(vals, dtype=pl.Float64)
    return pl.DataFrame(cols)


def _watch_strat(name: str, **watches: Any) -> nt.Strategy:
    return nt.Strategy(name).long(enter=close < 0.0).size(qty=1.0).watch(**watches)


def _build_streaming_batches(
    compiled: Any,
    data: dict[str, pl.DataFrame],
    timeframe: str,
) -> list[FlushBatch]:
    tape = compiled._tape
    base_idx = tape.base_tf_idx
    by_ts: dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]] = {}
    aux_payload: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for sym, df in data.items():
        sym_i = tape.sym_to_idx[sym]
        base_s = normalize_ohlcv_frame(df, timeframe=timeframe)
        if base_s.aux:
            aux_payload[(sym, timeframe)] = (base_s.ts_event, base_s.aux)
        for sub in tape.sub_tapes:
            if sym_i not in sub.sym_indices:
                continue
            s_tf = (
                base_s
                if sub.tf_idx == base_idx
                else resample_closed_bars(
                    base_s, base_timeframe=timeframe, target_timeframe=sub.timeframe
                )
            )
            for i in range(len(s_tf)):
                by_ts.setdefault(int(s_tf.ts_event[i]), {})[(sub.tf_idx, sym_i)] = (
                    float(s_tf.open[i]),
                    float(s_tf.high[i]),
                    float(s_tf.low[i]),
                    float(s_tf.close[i]),
                    float(s_tf.volume[i]),
                )
    if aux_payload:
        compiled.naughty_ingest_aux_series(aux_payload)
    return [FlushBatch(ts_event=ts_ev, bars=by_ts[ts_ev]) for ts_ev in sorted(by_ts)]


def _step_batch(compiled: Any, batch: FlushBatch) -> bool:
    tape = compiled._tape
    for htf_idx in tape.htf_indices_desc:
        if compiled.naughty_is_tf_coincident(htf_idx, batch):
            compiled.naughty_step_timeframe(htf_idx, batch)
    if not compiled.naughty_is_tf_coincident(tape.base_tf_idx, batch):
        return False
    compiled.naughty_step_timeframe(tape.base_tf_idx, batch)
    return True


def _step_streaming_watch(
    strat: nt.Strategy,
    data: dict[str, pl.DataFrame],
    *,
    timeframe: str,
    watch_names: tuple[str, ...],
    missing_bar: str = "ffill",
) -> dict[str, dict[str, list[float]]]:
    """Run compiled tape strictly bar-by-bar in streaming mode and collect watched columns."""
    instruments = {sym: f"{sym}USDT-PERP.BINANCE" for sym in data}
    compiled = strat.compile(
        instruments=instruments, timeframe=timeframe, missing_bar=cast("Any", missing_bar)
    )
    watch_sid = {name: sid for name, sid, _ in compiled._watch_items}
    out: dict[str, dict[str, list[float]]] = {
        sym: {w: [] for w in watch_names} for sym in compiled._tradable_symbols
    }
    for batch in _build_streaming_batches(compiled, data, timeframe):
        if _step_batch(compiled, batch):
            for sym_i, sym in enumerate(compiled._tradable_symbols):
                for w in watch_names:
                    out[sym][w].append(float(compiled._tape.fbuf[watch_sid[w], sym_i]))
    return out


def _assert_float_series_close(actual: list[float], expected: list[float]) -> None:
    assert len(actual) == len(expected), f"len {len(actual)} != {len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if math.isnan(e):
            assert math.isnan(a), f"index {i}: expected NaN, got {a!r}"
        else:
            assert math.isclose(a, e, rel_tol=0.0, abs_tol=1e-12), (
                f"index {i}: expected {e!r}, got {a!r}"
            )


def _assert_batch_stream_parity(
    strat: nt.Strategy,
    data: dict[str, pl.DataFrame],
    *,
    timeframe: str,
    watch_names: tuple[str, ...],
    missing_bar: str = "ffill",
) -> tuple[pl.DataFrame, dict[str, dict[str, list[float]]]]:
    wdf = nt.run(
        strat, data=data, timeframe=timeframe, missing_bar=cast("Any", missing_bar)
    ).watched()
    stream_out = _step_streaming_watch(
        strat, data, timeframe=timeframe, watch_names=watch_names, missing_bar=missing_bar
    )
    multi = len(data) > 1
    for sym in data:
        sub = wdf.filter(pl.col("symbol") == sym) if multi else wdf
        for col in watch_names:
            _assert_float_series_close(sub[col].to_list(), stream_out[sym][col])
    return wdf, stream_out


def _assert_checkpoint_roundtrip(
    strat: nt.Strategy,
    data: dict[str, pl.DataFrame],
    *,
    timeframe: str,
    split: int,
    watch_names: tuple[str, ...],
    expected_stream: dict[str, dict[str, list[float]]],
    missing_bar: str = "ffill",
) -> None:
    instruments = {sym: f"{sym}USDT-PERP.BINANCE" for sym in data}
    c1 = strat.compile(
        instruments=instruments, timeframe=timeframe, missing_bar=cast("Any", missing_bar)
    )
    c2 = strat.compile(
        instruments=instruments, timeframe=timeframe, missing_bar=cast("Any", missing_bar)
    )
    batches = _build_streaming_batches(c1, data, timeframe)
    watch_sid = {name: sid for name, sid, _ in c1._watch_items}
    for batch in batches[:split]:
        _step_batch(c1, batch)
    c2.on_load(c1.on_save())
    for step_idx, batch in enumerate(batches[split:], start=split):
        _step_batch(c2, batch)
        for sym_i, sym in enumerate(c2._tradable_symbols):
            for col in watch_names:
                got = float(c2._tape.fbuf[watch_sid[col], sym_i])
                exp = expected_stream[sym][col][step_idx]
                if math.isnan(exp):
                    assert math.isnan(got), f"step {step_idx} {sym}.{col}: expected NaN, got {got}"
                else:
                    assert math.isclose(got, exp, abs_tol=1e-12), (
                        f"step {step_idx} {sym}.{col}: expected {exp}, got {got}"
                    )


# ---------------------------------------------------------------------------
# 1. ValueWhenExpr AST, validation, warmup, scoping, and CSE tests
# ---------------------------------------------------------------------------


def test_value_when_ast_validation_warmup_and_scoping() -> None:
    cond, rst = close > 100.0, close < 90.0
    vw1, vw2 = value_when(close, cond), close.value_when(cond)
    assert isinstance(vw1, ValueWhenExpr) and vw1.dtype is ExprDType.FLOAT
    assert vw1.structural_eq(vw2) and hash(vw1) == hash(vw2) and vw1.children() == (close, cond)

    vw_rst = value_when(close, cond, reset=rst)
    assert vw_rst.structural_eq(close.value_when(cond, reset=rst))
    assert vw_rst.children() == (close, cond, rst) and not vw1.structural_eq(vw_rst)

    bound = vw_rst.on("BTC")
    assert bound.referenced_symbols() == frozenset({"BTC"}) and not bound.has_unbound_leaves()
    assert vw_rst.tf("5m").has_tf_node()

    strat = (
        nt.Strategy("vw_warmup")
        .long(enter=close > value_when(close.sma(5), close.sma(12) > 0.0, reset=close.sma(20) < 0))
        .size(qty=1.0)
    )
    assert strat.inspect(timeframe="1m").warmup_by_tf["1m"] == 20


@pytest.mark.parametrize(
    "bad",
    [
        lambda: value_when(cast("Any", close > 0.0), close > 100.0),
        lambda: value_when(cast("Any", True), close > 100.0),
        lambda: value_when(close, cast("Any", close)),
        lambda: value_when(close, cast("Any", 1.0)),
        lambda: value_when(close, close > 100.0, reset=cast("Any", close)),
        lambda: value_when(close, close > 100.0, reset=cast("Any", 1)),
        lambda: (close > 0.0).value_when(close > 100.0),
        lambda: ValueWhenExpr(cast("Any", close > 0.0), close > 100.0),
        lambda: ValueWhenExpr(close, cast("Any", close)),
        lambda: ValueWhenExpr(close, close > 100.0, reset=cast("Any", close)),
    ],
)
def test_value_when_validation_rejections(bad: Callable[[], object]) -> None:
    with pytest.raises(InvalidExprError):
        bad()


def test_value_when_semantics_reset_conflict_nan_and_precompute_parity() -> None:
    """Verify initial NaN, latching, non-finite source guard, reset, and same-bar conflict rule."""
    t0 = datetime(2025, 1, 6, 10, 0, tzinfo=UTC)
    ts = [_ns(t0 + timedelta(minutes=i + 1)) for i in range(10)]
    closes = [100.0 + 2.0 * i for i in range(10)]
    # bar 0: W&~R NaN -> NaN; bar 1: W&R NaN -> NaN; bar 2: W 102 -> 102; bar 3: hold 102;
    # bar 4: W NaN -> retains 102; bar 5: R -> NaN; bar 6: hold NaN; bar 7: W&R 114 -> 114;
    # bar 8: W&R NaN -> resets to NaN (no-reset retains 114); bar 9: W 118 -> 118
    when_flags = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    reset_flags = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    src_vals = [math.nan, math.nan, 102.0, 106.0, math.nan, 110.0, 112.0, 114.0, math.nan, 118.0]
    df = _make_bar_df(
        ts,
        closes,
        closes,
        closes,
        volumes=when_flags,
        aux={"rst_sig": reset_flags, "src_sig": src_vals},
    )

    when_cond, rst_cond, src_expr = (
        nt.volume > 0.5,
        nt.stream("rst_sig") > 0.5,
        nt.stream("src_sig"),
    )
    strat = _watch_strat(
        "vw_semantics",
        vw_no_reset=src_expr.value_when(when_cond),
        vw_with_reset=value_when(src_expr, when_cond, reset=rst_cond),
    )
    expected_no_reset = [math.nan, math.nan, 102.0, 102.0, 102.0, 102.0, 102.0, 114.0, 114.0, 118.0]
    expected_with_reset = [
        math.nan,
        math.nan,
        102.0,
        102.0,
        102.0,
        math.nan,
        math.nan,
        114.0,
        math.nan,
        118.0,
    ]
    wdf, _ = _assert_batch_stream_parity(
        strat, {"BTC": df}, timeframe="1m", watch_names=("vw_no_reset", "vw_with_reset")
    )
    _assert_float_series_close(wdf["vw_no_reset"].to_list(), expected_no_reset)
    _assert_float_series_close(wdf["vw_with_reset"].to_list(), expected_with_reset)


def test_value_when_multisymbol_tf_missing_bar_skip_and_checkpoint() -> None:
    """Verify multi-symbol lanes, .tf('5m'), .on('BTC'), missing_bar='skip', and on_save/on_load."""
    t0 = datetime(2025, 1, 6, 10, 0, tzinfo=UTC)
    ts_all = [_ns(t0 + timedelta(minutes=i + 1)) for i in range(20)]
    btc_c = [100.0 + i for i in range(20)]
    eth_c = [200.0 + 2.0 * i for i in range(20)]
    keep_eth = [i for i in range(20) if i not in (7, 8)]
    data = {
        "BTC": _make_bar_df(ts_all, btc_c, btc_c, btc_c),
        "ETH": _make_bar_df(
            [ts_all[i] for i in keep_eth],
            [eth_c[i] for i in keep_eth],
            [eth_c[i] for i in keep_eth],
            [eth_c[i] for i in keep_eth],
        ),
    }

    strat = _watch_strat(
        "vw_multi",
        vw_base=close.value_when(close >= 105.0, reset=close >= 115.0),
        vw_tf5=value_when(close, close >= 104.0).tf("5m"),
        vw_ref=close.on("BTC").value_when(close.on("BTC") >= 103.0),
    )
    watch_names = ("vw_base", "vw_tf5", "vw_ref")
    _, stream_out = _assert_batch_stream_parity(
        strat, data, timeframe="1m", watch_names=watch_names, missing_bar="skip"
    )
    # Direct on_save() -> on_load() mid-5m bar (after minute 10, before minute 15)
    _assert_checkpoint_roundtrip(
        strat,
        data,
        timeframe="1m",
        split=11,
        watch_names=watch_names,
        expected_stream=stream_out,
        missing_bar="skip",
    )


# ---------------------------------------------------------------------------
# 2. SessionRangeOutput / session_range AST, validation, and CSE tests
# ---------------------------------------------------------------------------


def test_session_range_ast_cse_scoping_and_validation() -> None:
    rng = session_range("America/New_York", "09:31", "09:45")
    assert isinstance(rng, SessionRangeOutput) and rng._fields == ("high", "low", "mid", "width")
    assert all(isinstance(f, SessionRangeFieldExpr) and f.dtype is ExprDType.FLOAT for f in rng)
    roots = [cast("SessionRangeFieldExpr", f).root for f in rng]
    assert all(r is roots[0] for r in roots[1:])

    strat = (
        nt.Strategy("sr_cse")
        .long(enter=close > rng.high)
        .size(qty=1.0)
        .watch(h=rng.high, l=rng.low, m=rng.mid, w=rng.width)
    )
    assert sum(isinstance(s.expr, SessionRangeNode) for s in strat.inspect("1m").slots) == 1

    # .on(symbol) and .tf("5m").on("SPY") preserve shared CSE root & scoping
    rng_sym = rng.on("SPY")
    r_hi, r_lo = (
        cast("SessionRangeFieldExpr", rng_sym.high),
        cast("SessionRangeFieldExpr", rng_sym.low),
    )
    assert r_hi.root is r_lo.root and r_hi.referenced_symbols() == frozenset({"SPY"})
    assert not r_hi.has_unbound_leaves()
    rng_tf_sym = rng.tf("5m").on("SPY")
    assert all(f.has_tf_node() and f.referenced_symbols() == frozenset({"SPY"}) for f in rng_tf_sym)

    # Custom high_expr / low_expr warmup propagates
    rng_custom = session_range("UTC", "00:01", "06:00", high_expr=high.sma(7), low_expr=low.sma(11))
    plan_custom = (
        nt.Strategy("sr_warmup").long(enter=close > rng_custom.high).size(qty=1.0).inspect("1m")
    )
    assert plan_custom.warmup_by_tf["1m"] == 11


@pytest.mark.parametrize(
    "bad",
    [
        lambda: session_range("Invalid/Zone", "09:30", "09:45"),
        lambda: session_range("UTC", "25:00", "09:45"),
        lambda: session_range("UTC", "09:30", "09:99"),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=()),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=(7,)),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=(True,)),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=cast("Any", "01234")),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=cast("Any", 123)),
        lambda: session_range("UTC", "09:30", "09:45", weekdays=cast("Any", bytearray(b"01"))),
        lambda: SessionRangeNode("UTC", "09:30", "09:45", weekdays=cast("Any", 123)),
        lambda: session_range("UTC", "09:30", "09:45", high_expr=cast("Any", close > 0)),
        lambda: session_range("UTC", "09:30", "09:45", low_expr=cast("Any", 1.0)),
    ],
)
def test_session_range_validation_rejections(bad: Callable[[], object]) -> None:
    with pytest.raises(InvalidExprError):
        bad()


# ---------------------------------------------------------------------------
# 3. Session range runtime behavior: ORB, London, overnight, 24h, DST, gaps
# ---------------------------------------------------------------------------


def test_session_range_ny_orb_causal_running_latch_and_reset() -> None:
    """NY ORB 09:31..09:45 (1m close timestamps for [09:30, 09:45)) across 2 trading days."""
    ts, highs, lows, closes = [], [], [], []
    for day_idx, day in enumerate((6, 7)):
        d0 = datetime(2025, 1, day, 14, 0, tzinfo=UTC)  # 09:00 EST
        base = 100.0 if day_idx == 0 else 200.0
        for m in range(1, 91):  # 09:01..10:30 EST
            ts.append(_ns(d0 + timedelta(minutes=m)))
            if 31 <= m <= 45:
                offset = m - 30
                hi, lo = base + offset * 0.5, base - (16 - offset) * 0.25
            else:
                hi, lo = base + 50.0, base - 50.0
            highs.append(hi)
            lows.append(lo)
            closes.append(0.5 * (hi + lo))

    orb = session_range("America/New_York", "09:31", "09:45")
    strat = _watch_strat("ny_orb", h=orb.high, l=orb.low, m=orb.mid, w=orb.width)
    wdf, _ = _assert_batch_stream_parity(
        strat,
        {"ES": _make_bar_df(ts, highs, lows, closes)},
        timeframe="1m",
        watch_names=("h", "l", "m", "w"),
    )
    h_v, l_v, m_v, w_v = (wdf[c].to_list() for c in ("h", "l", "m", "w"))

    # Day 1 bars 0..29 (09:01..09:30 EST): before first session -> NaN
    for i in range(30):
        assert all(math.isnan(v[i]) for v in (h_v, l_v, m_v, w_v))
    # Day 1 bars 30..44 (09:31..09:45 EST): strictly causal running high/low
    for k in range(1, 16):
        idx, exp_h, exp_l = 29 + k, 100.0 + 0.5 * k, 96.25
        assert h_v[idx] == pytest.approx(exp_h) and l_v[idx] == pytest.approx(exp_l)
        assert m_v[idx] == pytest.approx(0.5 * (exp_h + exp_l))
        assert w_v[idx] == pytest.approx(exp_h - exp_l)
    # Day 1 bars 45..89 and Day 2 bars 90..119 hold Day 1 completed range despite +/-50 spikes
    for i in range(45, 120):
        assert h_v[i] == pytest.approx(107.5) and l_v[i] == pytest.approx(96.25)
        assert m_v[i] == pytest.approx(101.875) and w_v[i] == pytest.approx(11.25)
    # Day 2 bar 120 resets; bar 150 holds completed Day 2 range
    assert h_v[120] == pytest.approx(200.5) and l_v[120] == pytest.approx(196.25)
    assert h_v[150] == pytest.approx(207.5) and l_v[150] == pytest.approx(196.25)


def test_session_range_bar_timestamps_open_london_00_00_to_06_00() -> None:
    """With bar_timestamps='open', 1m bars [00:00, 06:00) close at 00:01..06:00 (exact 360 bars)."""
    start_open = datetime(2025, 1, 6, 0, 0, tzinfo=UTC) - timedelta(minutes=5)
    ts_open = [_ns(start_open + timedelta(minutes=i)) for i in range(420)]
    highs, lows = [100.0] * 420, [100.0] * 420
    # idx 4 closes 00:00 (OUT), idx 5 -> 00:01 (FIRST IN), idx 364 -> 06:00 (LAST IN), idx 365 OUT
    highs[4] = 999.0
    highs[5], lows[5] = 110.0, 95.0
    highs[364], lows[364] = 125.0, 92.0
    highs[365], lows[365] = 888.0, 10.0

    lon = session_range("UTC", "00:01", "06:00")
    wdf = nt.run(
        _watch_strat("london_open_ts", h=lon.high, l=lon.low),
        data={"XAU": _make_bar_df(ts_open, highs, lows, [100.0] * 420)},
        timeframe="1m",
        bar_timestamps="open",
    ).watched()
    h_vals, l_vals = wdf["h"].to_list(), wdf["l"].to_list()
    assert math.isnan(h_vals[4])
    assert h_vals[5] == pytest.approx(110.0) and l_vals[5] == pytest.approx(95.0)
    assert h_vals[364] == pytest.approx(125.0) and l_vals[364] == pytest.approx(92.0)
    assert h_vals[365] == pytest.approx(125.0) and l_vals[365] == pytest.approx(92.0)


def test_session_range_overnight_full_day_weekdays_and_missing_bars() -> None:
    """Test midnight wrap, continuous 00:00..23:59 day reset, weekdays filter, and gaps."""
    t0 = datetime(2025, 1, 6, 21, 0, tzinfo=UTC)
    ts = [_ns(t0 + timedelta(hours=h)) for h in range(32)]  # 21:00 D1 .. 04:00 D3
    highs = [100.0 + i for i in range(32)]
    lows = [90.0 - 0.5 * i for i in range(32)]
    df = _make_bar_df(ts, highs, lows, highs)

    # 1. Overnight session 22:00..02:00 UTC across 2 nights
    overnight = session_range("UTC", "22:00", "02:00")
    w_on = nt.run(
        _watch_strat("overnight", h=overnight.high, l=overnight.low),
        data={"BTC": df},
        timeframe="1h",
    ).watched()
    h_on, l_on = w_on["h"].to_list(), w_on["l"].to_list()
    assert math.isnan(h_on[0])
    assert h_on[1] == pytest.approx(101.0) and l_on[1] == pytest.approx(89.5)
    assert h_on[3] == pytest.approx(103.0) and l_on[3] == pytest.approx(88.5)
    assert h_on[5] == pytest.approx(105.0) and l_on[5] == pytest.approx(87.5)
    for i in range(6, 25):
        assert h_on[i] == pytest.approx(105.0) and l_on[i] == pytest.approx(87.5)
    assert h_on[25] == pytest.approx(125.0) and l_on[25] == pytest.approx(77.5)
    assert h_on[27] == pytest.approx(127.0) and l_on[27] == pytest.approx(76.5)

    # 2. Continuous 24h session 00:00..23:59 resets cleanly on calendar day change
    full_day = session_range("UTC", "00:00", "23:59")
    w_24 = nt.run(
        _watch_strat("full_day", h=full_day.high, l=full_day.low), data={"BTC": df}, timeframe="1h"
    ).watched()
    assert w_24["h"].to_list()[2] == pytest.approx(102.0)
    assert w_24["h"].to_list()[3] == pytest.approx(103.0)
    assert w_24["l"].to_list()[3] == pytest.approx(88.5)

    # 3. Weekdays filter (Mon-Fri): Fri -> Sat -> Sun -> Mon
    ts_wk = [_ns(datetime(2025, 1, d, 10, 0, tzinfo=UTC)) for d in (10, 11, 12, 13)]
    df_wk = _make_bar_df(
        ts_wk, [110.0, 999.0, 888.0, 120.0], [90.0, 1.0, 2.0, 105.0], [100.0, 100.0, 100.0, 112.0]
    )
    wk_rng = session_range("UTC", "09:00", "11:00", weekdays=(0, 1, 2, 3, 4))
    w_wk = nt.run(
        _watch_strat("wk", h=wk_rng.high, l=wk_rng.low), data={"BTC": df_wk}, timeframe="1h"
    ).watched()
    _assert_float_series_close(w_wk["h"].to_list(), [110.0, 110.0, 110.0, 120.0])
    _assert_float_series_close(w_wk["l"].to_list(), [90.0, 90.0, 90.0, 105.0])

    # 4. Missing-bar gap jumping directly from inside Day 1 session to inside Day 2 session
    g_ts = [
        _ns(datetime(2025, 1, 6, 14, 35, tzinfo=UTC)),
        _ns(datetime(2025, 1, 6, 14, 40, tzinfo=UTC)),
        _ns(datetime(2025, 1, 7, 14, 35, tzinfo=UTC)),
    ]
    df_gap = _make_bar_df(g_ts, [150.0, 140.0, 110.0], [100.0, 95.0, 105.0], [120.0, 120.0, 108.0])
    orb = session_range("America/New_York", "09:31", "09:45")
    w_gap = nt.run(
        _watch_strat("gap", h=orb.high, l=orb.low), data={"ES": df_gap}, timeframe="1m"
    ).watched()
    _assert_float_series_close(w_gap["h"].to_list(), [150.0, 150.0, 110.0])
    _assert_float_series_close(w_gap["l"].to_list(), [100.0, 95.0, 105.0])


def test_session_range_dst_spring_forward_and_fall_back() -> None:
    """Verify scalar vs vectorized session_id parity and continuous ranges across US DST changes."""
    spring_start = datetime(2024, 3, 10, 4, 30, tzinfo=UTC)  # 23:30 EST Mar 9
    fall_start = datetime(2024, 11, 3, 3, 30, tzinfo=UTC)  # 23:30 EDT Nov 2
    spring_ts = np.array(
        [_ns(spring_start + timedelta(minutes=m)) for m in range(480)], dtype=np.int64
    )
    fall_ts = np.array([_ns(fall_start + timedelta(minutes=m)) for m in range(540)], dtype=np.int64)

    sr_ny = session_range("America/New_York", "00:01", "06:00")
    root = cast("SessionRangeFieldExpr", sr_ny.high).root
    clk = in_session("America/New_York", "00:01", "06:00")

    for arr, expected_count in ((spring_ts, 300), (fall_ts, 420)):
        vec_ids = root.evaluate_session_id_ns_array(arr)
        scalar_ids = np.array([root.evaluate_session_id_ns(int(t)) for t in arr], dtype=np.int64)
        assert np.array_equal(vec_ids, scalar_ids)
        assert np.array_equal(vec_ids != _NO_SESSION, clk.evaluate_ts_ns_array(arr, 60_000_000_000))
        in_sess = vec_ids[vec_ids != _NO_SESSION]
        assert in_sess.size == expected_count and np.all(in_sess == in_sess[0])

    # End-to-end fall-back: spike in first 01:xx EDT (idx 105) survives into second 01:xx EST (165)
    n_f = int(fall_ts.size)
    highs_f, lows_f = [100.0] * n_f, [100.0] * n_f
    highs_f[105], lows_f[165] = 155.0, 85.0
    w_f = nt.run(
        _watch_strat("dst_fall", h=sr_ny.high, l=sr_ny.low),
        data={"ES": _make_bar_df(fall_ts.tolist(), highs_f, lows_f, [100.0] * n_f)},
        timeframe="1m",
    ).watched()
    for idx in (165, -1):
        assert w_f["h"].to_list()[idx] == pytest.approx(155.0)
        assert w_f["l"].to_list()[idx] == pytest.approx(85.0)


def test_session_range_tf_checkpoint_roundtrip() -> None:
    """Direct on_save/on_load round-trip for session_range().tf('5m') mid-5m bar."""
    t0 = datetime(2025, 1, 6, 14, 0, tzinfo=UTC)  # 09:00 EST
    ts = [_ns(t0 + timedelta(minutes=i + 1)) for i in range(60)]
    highs = [100.0 + (i % 17) for i in range(60)]
    lows = [95.0 - (i % 11) for i in range(60)]
    closes = [0.5 * (hi + lo) for hi, lo in zip(highs, lows, strict=True)]
    data = {"ES": _make_bar_df(ts, highs, lows, closes)}

    sr5 = session_range("America/New_York", "09:35", "09:45").tf("5m")
    strat = _watch_strat("sr_tf5_ckpt", h=sr5.high, l=sr5.low, m=sr5.mid, w=sr5.width)
    watch_names = ("h", "l", "m", "w")
    _, full_stream = _assert_batch_stream_parity(
        strat, data, timeframe="1m", watch_names=watch_names
    )
    # Checkpoint at bar index 46 (09:47 EST, right between 09:45 and 09:50 5m bars)
    _assert_checkpoint_roundtrip(
        strat, data, timeframe="1m", split=47, watch_names=watch_names, expected_stream=full_stream
    )


# ---------------------------------------------------------------------------
# 4. Full 3-way nt.verify_parity covering both value_when and session_range
# ---------------------------------------------------------------------------


def test_verify_parity_value_when_and_session_range() -> None:
    """3-way batch / hydrated / checkpoint parity for a strategy using both new features."""
    ts, highs, lows, closes = [], [], [], []
    for day in range(3):
        d0 = datetime(2025, 1, 6 + day, 14, 0, tzinfo=UTC)  # 09:00 EST
        base = 100.0 + day * 5.0
        for m in range(1, 121):  # 09:01..11:00 EST
            ts.append(_ns(d0 + timedelta(minutes=m)))
            if 31 <= m <= 45:
                c, half = base + math.sin(m) * 0.5, 0.4
            elif 46 <= m <= 80:
                drift = (m - 45) * 0.15 if m <= 65 else (80 - m) * 0.12 - 0.5
                c, half = base + drift, 0.3
            else:
                c, half = base - 0.2, 0.2
            highs.append(c + half)
            lows.append(c - half)
            closes.append(c)

    orb = session_range("America/New_York", "09:31", "09:45")
    breakout_trigger = in_session("America/New_York", "09:46", "10:55") & (close > orb.high)
    entry_ref_px = close.value_when(
        breakout_trigger, reset=in_session("America/New_York", "09:01", "09:05")
    )
    strat = (
        nt.Strategy("orb_vw_parity")
        .long(enter=breakout_trigger, exit=close < orb.mid)
        .size(qty=1.0)
        .stop_loss(at=orb.low)
        .take_profit(at=orb.high + orb.width)
        .watch(
            orb_high=orb.high,
            orb_low=orb.low,
            orb_mid=orb.mid,
            orb_width=orb.width,
            entry_ref=entry_ref_px,
            tf5_latch=value_when(close, close > close.sma(3)).tf("5m"),
        )
    )
    report = nt.verify_parity(
        strat,
        data={"ES": _make_bar_df(ts, highs, lows, closes)},
        timeframe="1m",
        warmup_bars=40,
        restart_bar=190,
    )
    assert report.passed, report.summary()
    assert report.compared_bars == len(ts) - 40 and report.max_abs_diff == 0.0
    assert report.batch_trades > 0 and report.batch_trades == report.hydrated_trades


def test_session_range_custom_expr_and_symbol_scoped_on() -> None:
    """Verify custom high_expr/low_expr and .on('BTC') scalar reference scope."""
    t0 = datetime(2025, 1, 6, 8, 0, tzinfo=UTC)
    ts = [_ns(t0 + timedelta(hours=i)) for i in range(6)]
    data = {
        "BTC": _make_bar_df(
            ts, [200.0] * 6, [50.0] * 6, [101.0, 105.0, 102.0, 108.0, 103.0, 104.0]
        ),
        "ETH": _make_bar_df(ts, [300.0] * 6, [10.0] * 6, [201.0 + i for i in range(6)]),
    }
    btc_rng = session_range("UTC", "09:00", "11:00", high_expr=close, low_expr=close).on("BTC")
    strat = _watch_strat("sr_custom_on", h=btc_rng.high, l=btc_rng.low, w=btc_rng.width)
    wdf, _ = _assert_batch_stream_parity(strat, data, timeframe="1h", watch_names=("h", "l", "w"))
    expected = {
        "h": [math.nan, 105.0, 105.0, 108.0, 108.0, 108.0],
        "l": [math.nan, 105.0, 102.0, 102.0, 102.0, 102.0],
        "w": [math.nan, 0.0, 3.0, 6.0, 6.0, 6.0],
    }
    for sym in ("BTC", "ETH"):
        sub = wdf.filter(pl.col("symbol") == sym)
        for col, exp in expected.items():
            _assert_float_series_close(sub[col].to_list(), exp)


def test_session_range_overnight_weekdays_uses_anchor_day() -> None:
    """Overnight 22:00..02:00 with Mon-Fri weekdays keeps Fri->Sat continuous and skips Sun->Mon."""
    t_start = datetime(2025, 1, 10, 21, 0, tzinfo=UTC)
    ts = np.array([_ns(t_start + timedelta(hours=h)) for h in range(79)], dtype=np.int64)
    root = cast(
        "SessionRangeFieldExpr",
        session_range("UTC", "22:00", "02:00", weekdays=(0, 1, 2, 3, 4)).high,
    ).root

    vec_ids = root.evaluate_session_id_ns_array(ts)
    scalar_ids = np.array([root.evaluate_session_id_ns(int(t)) for t in ts], dtype=np.int64)
    assert np.array_equal(vec_ids, scalar_ids)

    fri_anchor = root.evaluate_session_id_ns(_ns(datetime(2025, 1, 10, 22, 0, tzinfo=UTC)))
    assert fri_anchor != _NO_SESSION
    for h in (0, 1, 2):
        assert (
            root.evaluate_session_id_ns(_ns(datetime(2025, 1, 11, h, 0, tzinfo=UTC))) == fri_anchor
        )
    for d, h in ((11, 22), (12, 1), (12, 22), (13, 0), (13, 1), (13, 2)):
        assert (
            root.evaluate_session_id_ns(_ns(datetime(2025, 1, d, h, 0, tzinfo=UTC))) == _NO_SESSION
        )
    mon_anchor = root.evaluate_session_id_ns(_ns(datetime(2025, 1, 13, 22, 0, tzinfo=UTC)))
    assert mon_anchor == fri_anchor + 3
    assert root.evaluate_session_id_ns(_ns(datetime(2025, 1, 14, 2, 0, tzinfo=UTC))) == mon_anchor


def test_session_range_and_value_when_edge_cases_inf_nan_single_bar_and_safe_fallback() -> None:
    """Verify +/-inf, NaN on first session bar, single-bar/all-outside, and negative-ts fallback."""
    # 1. Single-bar outside session + all-False value_when
    df1 = _make_bar_df([_ns(datetime(2025, 1, 6, 8, 0, tzinfo=UTC))], [100.0], [90.0], [95.0])
    sr = session_range("UTC", "09:00", "11:00")
    w1 = nt.run(
        _watch_strat("edge_1bar", h=sr.high, vw=close.value_when(close < 0.0)),
        data={"BTC": df1},
        timeframe="1h",
    ).watched()
    assert math.isnan(float(w1["h"][0])) and math.isnan(float(w1["vw"][0]))

    # 2. NaN on Day-2 first session bar resets Day-1 high (no leak) and +/-inf are ignored
    ts_e = [
        _ns(datetime(2025, 1, d, h, 0, tzinfo=UTC)) for d, h in ((6, 9), (6, 10), (7, 9), (7, 10))
    ]
    df_edge = _make_bar_df(
        ts_e,
        [100.0] * 4,
        [100.0] * 4,
        [100.0] * 4,
        volumes=[1.0] * 4,
        aux={
            "sh": [110.0, float("inf"), math.nan, 120.0],
            "sl": [90.0, float("-inf"), 80.0, 85.0],
            "rst": [0.0, 0.0, 1.0, 0.0],
        },
    )
    sr_n = session_range(
        "UTC", "09:00", "11:00", high_expr=nt.stream("sh"), low_expr=nt.stream("sl")
    )
    vw_inf = nt.stream("sh").value_when(close > 0.0, reset=nt.stream("rst") > 0.5)
    w_e = nt.run(
        _watch_strat("edge_inf_nan", h=sr_n.high, l=sr_n.low, m=sr_n.mid, w=sr_n.width, vw=vw_inf),
        data={"BTC": df_edge},
        timeframe="1h",
    ).watched()
    _assert_float_series_close(w_e["h"].to_list(), [110.0, 110.0, math.nan, 120.0])
    _assert_float_series_close(w_e["l"].to_list(), [90.0, 90.0, 80.0, 80.0])
    _assert_float_series_close(w_e["m"].to_list(), [100.0, 100.0, math.nan, 100.0])
    _assert_float_series_close(w_e["w"].to_list(), [20.0, 20.0, math.nan, 40.0])
    _assert_float_series_close(w_e["vw"].to_list(), [110.0, 110.0, math.nan, 120.0])

    # 3. Out-of-range negative timestamp mixed with normal timestamps in vectorized path
    root = cast("SessionRangeFieldExpr", sr.high).root
    mixed_ts = np.array(
        [-86_400 * 1_000_000_000, _ns(datetime(2025, 1, 6, 9, 30, tzinfo=UTC))], dtype=np.int64
    )
    assert np.array_equal(
        root.evaluate_session_id_ns_array(mixed_ts),
        np.array([root.evaluate_session_id_ns(int(t)) for t in mixed_ts], dtype=np.int64),
    )
