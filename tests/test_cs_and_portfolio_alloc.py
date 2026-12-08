"""Tests for .cs.*(where=), .cs.neutralize(), stale_bars/active_age, and EwmaVolTargetAllocator."""

import json
import math
import warnings
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.compiler import FlushBatch
from naughty.cs import CsExpr, CsOp, eval_cs_op, eval_cs_op_2d
from naughty.expr import (
    BarStateExpr,
    BarStateKind,
    ExprDType,
    InvalidExprError,
    ScopedExprKey,
    active_age,
    as_expr,
    close,
    stale_bars,
    volume,
)
from naughty.live.parity import ParityReport, verify_parity
from naughty.portfolio import (
    BarSnapshot,
    CompositePortfolioModel,
    EwmaVolTargetAllocator,
    EwmaVolTargetConfig,
    PortfolioContext,
    SleeveAllocator,
    SleeveSpec,
)
from naughty.runner.data import normalize_ohlcv_frame, resample_closed_bars

_START = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
_T0_NS = int(_START.timestamp()) * 1_000_000_000
_HOUR_NS = 3_600_000_000_000
_DAY_NS = 86_400_000_000_000


def _make_df(
    timestamps: Sequence[datetime],
    closes: Sequence[float] | np.ndarray,
    volumes: Sequence[float] | np.ndarray | None = None,
    **aux: Sequence[float] | np.ndarray,
) -> pl.DataFrame:
    c = np.asarray(closes, dtype=np.float64)
    n = c.shape[0]
    o = np.concatenate(([c[0]], c[:-1])) if n > 0 else c.copy()
    v = np.full(n, 500.0) if volumes is None else np.asarray(volumes, dtype=np.float64)
    cols: dict[str, Any] = {
        "timestamp": list(timestamps),
        "open": o,
        "high": np.maximum(o, c) + 0.5,
        "low": np.maximum(0.01, np.minimum(o, c) - 0.5),
        "close": c,
        "volume": v,
        **{k: np.asarray(vals, dtype=np.float64) for k, vals in aux.items()},
    }
    return pl.DataFrame(cols)


def _step_streaming_watch(
    strat: nt.Strategy,
    data: Mapping[str, pl.DataFrame],
    *,
    timeframe: str,
    watch_names: tuple[str, ...],
    missing_bar: str = "ffill",
    ffill_limit: int | None = None,
) -> dict[str, dict[str, list[float | bool]]]:
    instruments = {sym: f"{sym}USDT-PERP.BINANCE" for sym in data}
    compiled = strat.compile(
        instruments=instruments,
        timeframe=timeframe,
        missing_bar=cast("Any", missing_bar),
        ffill_limit=ffill_limit,
    )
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
    watch_meta = {name: (sid, is_b) for name, sid, is_b in compiled._watch_items}
    out: dict[str, dict[str, list[float | bool]]] = {
        sym: {w: [] for w in watch_names} for sym in compiled._tradable_symbols
    }
    for ts_ev in sorted(by_ts):
        batch = FlushBatch(ts_event=ts_ev, bars=by_ts[ts_ev])
        for htf_idx in tape.htf_indices_desc:
            if compiled.naughty_is_tf_coincident(htf_idx, batch):
                compiled.naughty_step_timeframe(htf_idx, batch)
        if compiled.naughty_is_tf_coincident(base_idx, batch):
            compiled.naughty_step_timeframe(base_idx, batch)
            for sym_i, sym in enumerate(compiled._tradable_symbols):
                for w in watch_names:
                    sid, is_b = watch_meta[w]
                    out[sym][w].append(
                        bool(tape.bbuf[sid, sym_i]) if is_b else float(tape.fbuf[sid, sym_i])
                    )
    return out


# ---------------------------------------------------------------------------
# 1. Per-expression cross-sectional sub-universe mask (where=)
# ---------------------------------------------------------------------------


def test_cs_where_ast_validation_cse_and_scoping() -> None:
    cond_a = volume > 100.0
    cond_b = volume > 200.0
    for expr in (
        close.cs.rank(where=cond_a),
        close.cs.zscore(where=cond_a),
        close.cs.demean(where=cond_a),
        close.cs.winsorize(0.05, where=cond_a),
        close.cs.top(2, where=cond_a),
        close.cs.bottom(2, where=cond_a),
        close.cs.sum(where=cond_a),
        close.cs.mean(where=cond_a),
        close.cs.scale(gross=1.0, max_abs=0.5, where=cond_a),
    ):
        assert isinstance(expr, CsExpr)
        assert expr.where is not None and expr.where.structural_eq(cond_a)
        assert len(expr.children()) == 2
        assert expr.children()[1].structural_eq(cond_a)

    # CSE distinguishes where=None vs where=cond_a vs where=cond_b
    r0 = close.cs.rank()
    r1 = close.cs.rank(where=cond_a)
    r1_dup = close.cs.rank(where=volume > 100.0)
    r2 = close.cs.rank(where=cond_b)
    assert r1.structural_eq(r1_dup) and hash(r1) == hash(r1_dup)
    assert not r0.structural_eq(r1) and not r1.structural_eq(r2)
    assert (
        len(
            {
                ScopedExprKey.of(r0),
                ScopedExprKey.of(r1),
                ScopedExprKey.of(r1_dup),
                ScopedExprKey.of(r2),
            }
        )
        == 3
    )

    # Rebind propagates into where=
    rebound = close.cs.zscore(where=volume > 10.0).on("BTC")
    assert not rebound.has_unbound_leaves()
    assert rebound.referenced_symbols() == frozenset({"BTC"})

    # Reject non-Expr[bool] where arguments
    for bad_where in (close, 1, True, "volume > 0"):
        with pytest.raises(InvalidExprError):
            close.cs.rank(where=cast("Any", bad_where))
        with pytest.raises(InvalidExprError):
            close.cs.scale(gross=1.0, where=cast("Any", bad_where))


def test_cs_where_intersects_universe_batch_streaming_and_3way_parity() -> None:
    n_bars = 30
    ts = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    # AAA: always in universe & sub-universe
    # BBB: always in universe, excluded from sub-universe every 3rd bar (oi < 50)
    # CCC: excluded from strategy universe every 5th bar (volume <= 50), always oi >= 100
    # DDD: always in universe & sub-universe
    data = {
        "AAA": _make_df(ts, 100.0 + 1.5 * idx, [300.0] * n_bars, oi=[200.0] * n_bars),
        "BBB": _make_df(
            ts,
            [90.0 + 0.5 * ((i % 7) - 3) for i in range(n_bars)],
            [300.0] * n_bars,
            oi=[10.0 if (i % 3 == 0) else 200.0 for i in range(n_bars)],
        ),
        "CCC": _make_df(
            ts,
            [80.0 + 0.25 * ((i % 5) - 2) for i in range(n_bars)],
            [20.0 if (i % 5 == 0) else 300.0 for i in range(n_bars)],
            oi=[200.0] * n_bars,
        ),
        "DDD": _make_df(ts, 70.0 - 0.5 * idx, [300.0] * n_bars, oi=[200.0] * n_bars),
    }

    sub_mask = nt.oi >= 100.0
    w_expr = close.cs.zscore(where=sub_mask).cs.scale(gross=1.0, max_abs=0.5, where=sub_mask)
    watch_names = (
        "rk",
        "zs",
        "dm",
        "wn",
        "sm",
        "mn",
        "sc",
        "t1",
        "b1",
        "rk_scalar_w",
    )
    strat = (
        nt.Strategy("cs_where_all_ops")
        .universe(where=volume > 50.0)
        .weights(w_expr, drift=0.02)
        .watch(
            rk=close.cs.rank(where=sub_mask),
            zs=close.cs.zscore(where=sub_mask),
            dm=close.cs.demean(where=sub_mask),
            wn=close.cs.winsorize(0.1, where=sub_mask),
            sm=close.cs.sum(where=sub_mask),
            mn=close.cs.mean(where=sub_mask),
            sc=w_expr,
            t1=close.cs.top(1, where=sub_mask),
            b1=close.cs.bottom(1, where=sub_mask),
            rk_scalar_w=close.cs.rank(where=close["AAA"] > 105.0),
        )
    )

    batch_wdf = nt.run(strat, data=data, timeframe="1h", capital=100_000.0).watched()
    stream_out = _step_streaming_watch(strat, data, timeframe="1h", watch_names=watch_names)

    # Exact batch precompute vs streaming CompiledTape parity on every symbol & op
    for sym in ("AAA", "BBB", "CCC", "DDD"):
        sub = batch_wdf.filter(pl.col("symbol") == sym)
        for col in watch_names:
            b_vals = sub[col].to_list()
            s_vals = stream_out[sym][col]
            assert len(b_vals) == len(s_vals) == n_bars
            for i, (bv, sv) in enumerate(zip(b_vals, s_vals, strict=True)):
                if isinstance(sv, bool):
                    assert bv is sv, f"{sym}.{col}[{i}]: {bv!r} != {sv!r}"
                elif math.isnan(sv):
                    assert math.isnan(float(bv)), f"{sym}.{col}[{i}]: expected NaN, got {bv!r}"
                else:
                    assert math.isclose(float(bv), sv, abs_tol=1e-12), (
                        f"{sym}.{col}[{i}]: {bv!r} != {sv!r}"
                    )

    # Verify excluded-lane semantics explicitly on bar 0 (BBB fails sub_mask, CCC fails universe)
    bar0_ts = batch_wdf["ts_event"].min()
    row0 = {r["symbol"]: r for r in batch_wdf.filter(pl.col("ts_event") == bar0_ts).to_dicts()}
    for excl_sym in ("BBB", "CCC"):
        for fcol in ("rk", "zs", "dm", "wn", "sm", "mn"):
            assert math.isnan(row0[excl_sym][fcol])
        assert row0[excl_sym]["t1"] is False
        assert row0[excl_sym]["b1"] is False
        assert row0[excl_sym]["sc"] == 0.0
    # Only AAA (100.0) and DDD (70.0) are active on bar 0
    assert row0["AAA"]["sm"] == pytest.approx(170.0)
    assert row0["DDD"]["mn"] == pytest.approx(85.0)
    assert row0["AAA"]["t1"] is True and row0["DDD"]["b1"] is True
    assert row0["AAA"]["rk"] == pytest.approx(1.0) and row0["DDD"]["rk"] == pytest.approx(0.0)
    # Scalar where (close["AAA"] > 105.0): False on bar 0 (AAA=100), True on bar 5 (AAA=107.5)
    assert all(math.isnan(row0[s]["rk_scalar_w"]) for s in ("AAA", "BBB", "CCC", "DDD"))

    report = verify_parity(
        strat, data=data, timeframe="1h", warmup_bars=6, restart_bar=16, capital=100_000.0
    )
    assert isinstance(report, ParityReport) and report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12


# ---------------------------------------------------------------------------
# 2. Factor neutralization & constraint-preserving capping (.cs.neutralize)
# ---------------------------------------------------------------------------


def test_cs_neutralize_ast_validation_cse_and_1d_2d_kernels() -> None:
    beta = close / close["AAA"]
    n1 = close.cs.neutralize(beta, gross=1.0, max_abs=0.25, where=volume > 10.0)
    n2 = close.cs.neutralize(beta, gross=1.0, max_abs=0.25, where=volume > 10.0)
    n3 = close.cs.neutralize(beta, gross=None, max_abs=0.25, where=volume > 10.0)
    assert n1.op is CsOp.NEUTRALIZE and n1.dtype is ExprDType.FLOAT
    assert n1.structural_eq(n2) and hash(n1) == hash(n2)
    assert not n1.structural_eq(n3)
    assert len(n1.children()) == 3

    for bad in (
        lambda: close.cs.neutralize(cast("Any", close > 0)),
        lambda: close.cs.neutralize(cast("Any", 1.0)),
        lambda: close.cs.neutralize(close, gross=0.0),
        lambda: close.cs.neutralize(close, gross=-1.0),
        lambda: close.cs.neutralize(close, max_abs=0.0),
        lambda: close.cs.neutralize(close, where=cast("Any", close)),
    ):
        with pytest.raises(InvalidExprError):
            bad()

    # Neutralizing against constant 1.0 equals demean()
    vals = np.array([2.0, 4.0, 6.0, np.nan, 100.0], dtype=np.float64)
    ones = np.ones_like(vals)
    mask = np.array([True, True, True, True, False], dtype=np.bool_)
    w_neu = eval_cs_op(close.cs.neutralize(as_expr(1.0)), vals, mask, factor=ones)
    w_dm = eval_cs_op(close.cs.demean(), vals, mask)
    np.testing.assert_allclose(w_neu, w_dm, equal_nan=True, atol=1e-14)

    # Collinear signal produces exact zeros (no float noise amplification under gross=1.0!)
    fac = np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float64)
    w_col = eval_cs_op(close.cs.neutralize(volume, gross=1.0), 5.0 * fac, factor=fac)
    np.testing.assert_array_equal(w_col, np.zeros(4))

    # Zero factor leaves neutrality trivially satisfied and applies cap/waterfill
    w_zf = eval_cs_op(
        close.cs.neutralize(volume, gross=1.0, max_abs=0.4),
        np.array([10.0, 2.0, -1.0, -1.0]),
        factor=np.zeros(4),
    )
    w_sc = eval_cs_op(
        close.cs.scale(gross=1.0, max_abs=0.4),
        np.array([10.0, 2.0, -1.0, -1.0]),
    )
    np.testing.assert_allclose(w_zf, w_sc, atol=1e-13)

    # Infeasible gross + max_abs + neutrality: 3 assets, factor=[1,1,1], cap=0.4 -> max gross is 0.8
    w_inf = eval_cs_op(
        close.cs.neutralize(volume, gross=1.0, max_abs=0.4),
        np.array([10.0, 1.0, 1.0]),
        factor=np.array([1.0, 1.0, 1.0]),
    )
    assert abs(float(np.dot(w_inf, np.ones(3)))) < 1e-12
    assert float(np.max(np.abs(w_inf))) <= 0.4 + 1e-12
    assert float(np.sum(np.abs(w_inf))) == pytest.approx(0.8, abs=1e-10)

    # Randomized + adversarial 1D vs 2D parity across all 4 (gross, max_abs) combinations
    rng = np.random.default_rng(42)
    t_len, n_cols = 45, 8
    mat = rng.normal(0.0, 5.0, size=(t_len, n_cols))
    fmat = rng.normal(0.5, 2.0, size=(t_len, n_cols))
    m2d = rng.random((t_len, n_cols)) > 0.15
    mat[0, :] = np.nan
    fmat[1, :] = 0.0
    mat[2, :] = 3.0 * fmat[2, :]  # collinear
    fmat[3, :] *= 1e5  # large factor magnitude
    mat[4, [1, 3]] = np.nan
    fmat[4, [2, 5]] = np.inf
    m2d[5, :] = False

    configs: tuple[tuple[float | None, float | None], ...] = (
        (None, None),
        (None, 0.35),
        (1.0, None),
        (1.0, 0.25),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for gross, max_abs in configs:
            node = close.cs.neutralize(volume, gross=gross, max_abs=max_abs)
            out_2d = eval_cs_op_2d(node, mat, m2d, factor_2d=fmat)
            for r in range(t_len):
                out_1d = eval_cs_op(node, mat[r], m2d[r], factor=fmat[r])
                np.testing.assert_allclose(
                    out_2d[r], out_1d, equal_nan=True, rtol=1e-12, atol=1e-12
                )
                fin = np.isfinite(out_1d)
                if np.any(fin):
                    wf_scale = max(
                        1.0,
                        float(np.linalg.norm(out_1d[fin])) * float(np.linalg.norm(fmat[r, fin])),
                    )
                    assert abs(float(np.dot(out_1d[fin], fmat[r, fin]))) <= 1e-12 * wf_scale
                    if max_abs is not None:
                        assert float(np.max(np.abs(out_1d[fin]))) <= max_abs + 1e-12
                    if (
                        gross is not None
                        and max_abs is None
                        and float(np.sum(np.abs(out_1d[fin]))) > 0.0
                    ):
                        assert float(np.sum(np.abs(out_1d[fin]))) == pytest.approx(gross, abs=1e-10)

    # Error checks
    with pytest.raises(ValueError, match="factor"):
        eval_cs_op(close.cs.neutralize(volume), np.ones(3))
    with pytest.raises(ValueError, match="shape"):
        eval_cs_op(close.cs.neutralize(volume), np.ones(3), factor=np.ones(2))
    with pytest.raises(ValueError, match="factor_2d"):
        eval_cs_op_2d(close.cs.neutralize(volume), np.ones((2, 3)))


def test_cs_neutralize_e2e_and_3way_parity() -> None:
    n_bars = 32
    ts = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    data = {
        "AAA": _make_df(
            ts,
            100.0 + 2.0 * np.sin(idx / 3.0),
            [500.0] * n_bars,
            oi=[1.0 + 0.1 * i for i in range(n_bars)],
        ),
        "BBB": _make_df(
            ts,
            80.0 + 1.5 * np.cos(idx / 4.0),
            [500.0] * n_bars,
            oi=[2.0 + 0.05 * i for i in range(n_bars)],
        ),
        "CCC": _make_df(
            ts,
            60.0 + 1.0 * np.sin(idx / 2.0),
            [500.0] * n_bars,
            oi=[0.5 + 0.08 * i for i in range(n_bars)],
        ),
        "DDD": _make_df(
            ts,
            50.0 + 1.2 * np.cos(idx / 5.0),
            [20.0 if i % 6 == 0 else 500.0 for i in range(n_bars)],
            oi=[1.5] * n_bars,
        ),
        "EEE": _make_df(ts, 40.0 - 0.3 * idx, [500.0] * n_bars, oi=[3.0] * n_bars),
    }

    alpha = close.ret(3)
    w_neu = alpha.cs.neutralize(nt.oi, gross=1.0, max_abs=0.35, where=volume > 100.0)
    strat = nt.Strategy("cs_neutralize_mode_b").weights(w_neu, drift=0.02).watch(w=w_neu, fac=nt.oi)
    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0)
    watched = res.watched()
    for t_i, ts_val in enumerate(sorted(watched["ts_event"].unique().to_list())):
        if t_i < 3:
            continue
        rows = watched.filter(pl.col("ts_event") == ts_val).to_dicts()
        ws = [r["w"] for r in rows if math.isfinite(r["w"])]
        fs = [r["fac"] for r in rows if math.isfinite(r["w"])]
        assert len(ws) >= 4
        assert abs(sum(w * f for w, f in zip(ws, fs, strict=True))) < 1e-11
        assert max(abs(w) for w in ws) <= 0.35 + 1e-12
        assert sum(abs(w) for w in ws) == pytest.approx(1.0, abs=1e-10)

    report = verify_parity(
        strat, data=data, timeframe="1h", warmup_bars=8, restart_bar=18, capital=100_000.0
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12


# ---------------------------------------------------------------------------
# 3. Strictly causal stale_bars() and active_age() primitives
# ---------------------------------------------------------------------------


def test_stale_bars_and_active_age_ast_and_gap_semantics() -> None:
    sb = stale_bars()
    ag = active_age()
    assert isinstance(sb, BarStateExpr) and sb.kind is BarStateKind.STALE_BARS
    assert isinstance(ag, BarStateExpr) and ag.kind is BarStateKind.ACTIVE_AGE
    assert sb.dtype is ExprDType.FLOAT and ag.dtype is ExprDType.FLOAT
    assert sb.has_unbound_leaves() and ag.has_unbound_leaves()
    assert sb.on("AAA").structural_eq(stale_bars("AAA"))
    assert ag["BBB"].structural_eq(active_age("BBB"))
    assert sb.tf("4h").has_tf_node()

    # 12 hourly bars; BBB has a 4-bar gap at indices 3, 4, 5, 6 and starts at index 0;
    # CCC starts late at index 2 (uninitialized on indices 0, 1).
    n_bars = 12
    ts_all = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    ts_bbb = [ts_all[i] for i in range(n_bars) if i not in (3, 4, 5, 6)]
    ts_ccc = ts_all[2:]
    data = {
        "AAA": _make_df(ts_all, [100.0 + i for i in range(n_bars)]),
        "BBB": _make_df(ts_bbb, [50.0 + i for i in range(len(ts_bbb))]),
        "CCC": _make_df(ts_ccc, [25.0 + i for i in range(len(ts_ccc))]),
    }

    strat = (
        nt.Strategy("bar_state_gaps")
        .universe(where=(stale_bars() <= 1.0) & (active_age() >= 2.0))
        .weights(close.cs.rank().cs.scale(gross=1.0), drift=0.05)
        .watch(sb=stale_bars(), age=active_age(), sb_bbb=stale_bars("BBB"))
    )

    # ffill_limit=2: bars 3,4 ffilled (stale=1,2; age=4,5); bars 5,6 expire; bar 7 resumes (0; 1)
    batch_wdf = nt.run(
        strat, data=data, timeframe="1h", missing_bar="ffill", ffill_limit=2, capital=100_000.0
    ).watched()
    stream_out = _step_streaming_watch(
        strat,
        data,
        timeframe="1h",
        watch_names=("sb", "age", "sb_bbb"),
        missing_bar="ffill",
        ffill_limit=2,
    )

    exp_bbb_sb = [0.0, 0.0, 0.0, 1.0, 2.0, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    exp_bbb_age = [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    exp_ccc_sb = [math.nan, math.nan] + [0.0] * 10
    exp_ccc_age = [0.0, 0.0] + [float(i) for i in range(1, 11)]

    for sym, exp_sb, exp_age in (
        ("AAA", [0.0] * n_bars, [float(i) for i in range(1, n_bars + 1)]),
        ("BBB", exp_bbb_sb, exp_bbb_age),
        ("CCC", exp_ccc_sb, exp_ccc_age),
    ):
        sub = batch_wdf.filter(pl.col("symbol") == sym)
        np.testing.assert_allclose(sub["sb"].to_list(), exp_sb, equal_nan=True)
        np.testing.assert_allclose(sub["age"].to_list(), exp_age, equal_nan=True)
        np.testing.assert_allclose(stream_out[sym]["sb"], exp_sb, equal_nan=True)
        np.testing.assert_allclose(stream_out[sym]["age"], exp_age, equal_nan=True)
        np.testing.assert_allclose(sub["sb_bbb"].to_list(), exp_bbb_sb, equal_nan=True)
        np.testing.assert_allclose(stream_out[sym]["sb_bbb"], exp_bbb_sb, equal_nan=True)

    # Test missing_bar="skip": missing bars emit NaN stale_bars and reset active_age to 0.0
    skip_wdf = nt.run(
        strat, data=data, timeframe="1h", missing_bar="skip", capital=100_000.0
    ).watched()
    skip_bbb = skip_wdf.filter(pl.col("symbol") == "BBB")
    exp_skip_sb = [0.0, 0.0, 0.0, math.nan, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    exp_skip_age = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    np.testing.assert_allclose(skip_bbb["sb"].to_list(), exp_skip_sb, equal_nan=True)
    np.testing.assert_allclose(skip_bbb["age"].to_list(), exp_skip_age, equal_nan=True)


def test_stale_bars_and_active_age_checkpoint_and_3way_parity() -> None:
    n_bars = 28
    ts_all = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    # Gaps in BBB both before and right across restart_bar=16!
    ts_bbb = [ts_all[i] for i in range(n_bars) if i not in (7, 8, 15, 16)]
    data = {
        "AAA": _make_df(ts_all, [100.0 + 0.5 * i for i in range(n_bars)]),
        "BBB": _make_df(ts_bbb, [80.0 + 0.4 * i for i in range(len(ts_bbb))]),
        "CCC": _make_df(ts_all, [60.0 + 0.2 * math.sin(i) for i in range(n_bars)]),
    }
    strat = (
        nt.Strategy("bar_state_parity")
        .universe(where=(stale_bars() <= 2.0) & (active_age() >= 3.0))
        .weights(close.cs.demean(where=stale_bars() == 0.0).cs.scale(gross=1.0), drift=0.05)
        .watch(sb=stale_bars(), age=active_age())
    )
    report = verify_parity(
        strat, data=data, timeframe="1h", warmup_bars=6, restart_bar=16, capital=100_000.0
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12

    # Explicit checkpoint roundtrip across ffill_limit=1 expiry at bar 16
    instruments = {s: f"{s}USDT-PERP.BINANCE" for s in data}
    c1 = strat.compile(instruments=instruments, timeframe="1h", missing_bar="ffill", ffill_limit=1)
    c2 = strat.compile(instruments=instruments, timeframe="1h", missing_bar="ffill", ffill_limit=1)
    tape = c1._tape
    by_ts: dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]] = {}
    for sym, df in data.items():
        si = tape.sym_to_idx[sym]
        s = normalize_ohlcv_frame(df, timeframe="1h")
        for i in range(len(s)):
            by_ts.setdefault(int(s.ts_event[i]), {})[(0, si)] = (
                float(s.open[i]),
                float(s.high[i]),
                float(s.low[i]),
                float(s.close[i]),
                float(s.volume[i]),
            )
    batches = [FlushBatch(ts_event=t, bars=by_ts[t]) for t in sorted(by_ts)]
    for b in batches[:16]:
        c1.naughty_step_timeframe(0, b)
    blob = c1.on_save()
    c2.on_load(blob)
    sb_sid = c1._plan.watch_slots["sb"]
    age_sid = c1._plan.watch_slots["age"]
    for b in batches[16:]:
        c1.naughty_step_timeframe(0, b)
        c2.naughty_step_timeframe(0, b)
        np.testing.assert_allclose(c1._tape.fbuf[sb_sid], c2._tape.fbuf[sb_sid], equal_nan=True)
        np.testing.assert_allclose(c1._tape.fbuf[age_sid], c2._tape.fbuf[age_sid], equal_nan=True)


# ---------------------------------------------------------------------------
# 4. SleeveAllocator & EwmaVolTargetAllocator on CompositePortfolioModel
# ---------------------------------------------------------------------------


class _SimpleSleeve:
    """Minimal strictly-causal sleeve emitting constant target weights after optional warmup."""

    def __init__(self, weights: Mapping[str, float], *, warmup_steps: int = 0) -> None:
        self._weights = dict(weights)
        self._warmup = warmup_steps
        self._steps = 0

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, bars, aux
        self._steps += 1

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        del ctx
        return dict(self._weights) if self._steps > self._warmup else {}

    def save_state(self) -> dict[str, Any]:
        return {"steps": self._steps}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self._steps = int(state.get("steps", 0))

    def reset(self) -> None:
        self._steps = 0


def test_ewma_vol_target_config_validation_and_protocol() -> None:
    alloc = EwmaVolTargetAllocator(
        EwmaVolTargetConfig(target_vol=0.20, sleeve_mix={"s1": 0.6, "s2": 0.4}, min_days=3)
    )
    assert isinstance(alloc, SleeveAllocator)
    assert alloc.config.target_vol == pytest.approx(0.20)
    assert alloc.config.sleeve_mix == frozendict({"s1": 0.6, "s2": 0.4})

    for bad in (
        lambda: EwmaVolTargetConfig(target_vol=0.0),
        lambda: EwmaVolTargetConfig(fast_halflife_days=20.0, slow_halflife_days=10.0),
        lambda: EwmaVolTargetConfig(winsor_sigma=0.0),
        lambda: EwmaVolTargetConfig(min_days=0),
        lambda: EwmaVolTargetConfig(min_scale=2.0, max_scale=1.0),
        lambda: EwmaVolTargetConfig(sleeve_mix={"s1": 0.0, "s2": 0.0}),
        lambda: EwmaVolTargetConfig(sleeve_mix={"": 1.0}),
        lambda: EwmaVolTargetAllocator(cast("Any", "bad_config")),
        lambda: CompositePortfolioModel(
            [SleeveSpec("a", _SimpleSleeve({"BTC": 0.5}))],
            allocator=cast("Any", object()),
        ),
    ):
        with pytest.raises(InvalidExprError):
            bad()


def test_ewma_vol_target_causality_reactive_vol_winsor_and_correlation() -> None:
    # 1. Strict causal lag: intraday bars on day D never mutate scales until day D closes
    cfg = EwmaVolTargetConfig(
        target_vol=0.15,
        fast_halflife_days=5.0,
        slow_halflife_days=30.0,
        winsor_sigma=3.0,
        min_days=3,
        annualization_days=365.0,
        max_scale=10.0,
    )
    alloc = EwmaVolTargetAllocator(cfg)
    base = {"s1": 1.0}
    # Feed 4 completed days of ±1% daily returns
    for d in range(4):
        day_ret = 0.01 if d % 2 == 0 else -0.01
        ts_close = _T0_NS + (d + 1) * _DAY_NS
        alloc.update_step(ts_close, {"s1": day_ret})
    assert alloc.completed_days == 4
    s_day4 = alloc.sleeve_scales(_T0_NS + 4 * _DAY_NS, ("s1",), base)["s1"]
    expected_s1 = 0.15 / (0.01 * math.sqrt(365.0))
    assert s_day4 == pytest.approx(expected_s1, rel=1e-6)

    # Now feed intraday hours 1..23 of day 5 with a massive +5% hourly jump:
    # scales MUST remain identical to day 4 until hour 24 (UTC midnight)!
    for h in range(1, 24):
        ts_h = _T0_NS + 4 * _DAY_NS + h * _HOUR_NS
        alloc.update_step(ts_h, {"s1": 0.05 if h == 1 else 0.0})
        assert alloc.completed_days == 4
        assert alloc.sleeve_scales(ts_h, ("s1",), base)["s1"] == pytest.approx(
            s_day4, rel=0.0, abs=1e-15
        )

    # Hour 24 closes day 5 -> fast EWMA spikes -> scale drops immediately!
    ts_d5 = _T0_NS + 5 * _DAY_NS
    alloc.update_step(ts_d5, {"s1": 0.0})
    assert alloc.completed_days == 5
    s_day5 = alloc.sleeve_scales(ts_d5, ("s1",), base)["s1"]
    assert s_day5 < s_day4

    # 2. Winsorization bounds extreme 20-sigma outliers vs winsor_sigma=None
    alloc_win = EwmaVolTargetAllocator(
        target_vol=0.15,
        fast_halflife_days=5.0,
        slow_halflife_days=30.0,
        winsor_sigma=3.0,
        min_days=3,
        max_scale=10.0,
    )
    alloc_raw = EwmaVolTargetAllocator(
        target_vol=0.15,
        fast_halflife_days=5.0,
        slow_halflife_days=30.0,
        winsor_sigma=None,
        min_days=3,
        max_scale=10.0,
    )
    for d in range(6):
        r = 0.20 if d == 5 else (0.01 if d % 2 == 0 else -0.01)
        ts_c = _T0_NS + (d + 1) * _DAY_NS
        alloc_win.update_step(ts_c, {"s1": r})
        alloc_raw.update_step(ts_c, {"s1": r})
    assert alloc_win.annualized_vols()["s1"] < alloc_raw.annualized_vols()["s1"]
    assert (
        alloc_win.sleeve_scales(_T0_NS + 6 * _DAY_NS, ("s1",), base)["s1"]
        > (alloc_raw.sleeve_scales(_T0_NS + 6 * _DAY_NS, ("s1",), base)["s1"])
    )

    # 3. Inter-sleeve correlation: negative correlation gets higher diversification scale
    alloc_pos = EwmaVolTargetAllocator(
        target_vol=0.20,
        sleeve_mix={"a": 0.5, "b": 0.5},
        min_days=3,
        max_scale=10.0,
        winsor_sigma=None,
    )
    alloc_neg = EwmaVolTargetAllocator(
        target_vol=0.20,
        sleeve_mix={"a": 0.5, "b": 0.5},
        min_days=3,
        max_scale=10.0,
        winsor_sigma=None,
    )
    pattern = [0.01, -0.015, 0.012, -0.008, 0.011, -0.013, 0.009, -0.01]
    for d, r in enumerate(pattern):
        ts_c = _T0_NS + (d + 1) * _DAY_NS
        alloc_pos.update_step(ts_c, {"a": r, "b": r})
        alloc_neg.update_step(ts_c, {"a": r, "b": -0.5 * r + (0.004 if d % 3 == 0 else -0.002)})
    sc_pos = alloc_pos.sleeve_scales(_T0_NS + 8 * _DAY_NS, ("a", "b"), {"a": 1.0, "b": 1.0})
    sc_neg = alloc_neg.sleeve_scales(_T0_NS + 8 * _DAY_NS, ("a", "b"), {"a": 1.0, "b": 1.0})
    assert alloc_pos.correlation_matrix()["a"]["b"] == pytest.approx(1.0, abs=1e-12)
    assert alloc_neg.correlation_matrix()["a"]["b"] < 0.0
    assert sc_neg["a"] > sc_pos["a"]

    # Check exact ex-ante portfolio annualized volatility == target_vol (uncapped)
    vols_neg = alloc_neg.annualized_vols()
    corr_neg = alloc_neg.correlation_matrix()
    sa, sb_s = sc_neg["a"], sc_neg["b"]
    va, vb = vols_neg["a"], vols_neg["b"]
    rho = corr_neg["a"]["b"]
    port_vol = math.sqrt((sa * va) ** 2 + (sb_s * vb) ** 2 + 2.0 * rho * sa * va * sb_s * vb)
    assert port_vol == pytest.approx(0.20, rel=1e-10)

    # 4. Strict RFC 8259 JSON save_state / load_state roundtrip mid-day
    mid_ts = _T0_NS + 8 * _DAY_NS + 7 * _HOUR_NS
    alloc_neg.update_step(mid_ts, {"a": 0.003, "b": -0.002})
    raw_state = alloc_neg.save_state()
    encoded = json.dumps(raw_state, allow_nan=False)
    clone = EwmaVolTargetAllocator(alloc_neg.config)
    clone.load_state(json.loads(encoded))
    for h in range(8, 25):
        ts_h = _T0_NS + 8 * _DAY_NS + h * _HOUR_NS
        ret_vec = {"a": 0.001 * ((h % 3) - 1), "b": -0.0005 * ((h % 5) - 2)}
        alloc_neg.update_step(ts_h, ret_vec)
        clone.update_step(ts_h, ret_vec)
    assert alloc_neg.sleeve_scales(
        _T0_NS + 9 * _DAY_NS, ("a", "b"), {"a": 1.0, "b": 1.0}
    ) == pytest.approx(clone.sleeve_scales(_T0_NS + 9 * _DAY_NS, ("a", "b"), {"a": 1.0, "b": 1.0}))


def test_composite_portfolio_allocator_3way_parity_and_backward_compat() -> None:
    # Backward compatibility: allocator=None keeps exact save_state schema
    plain = CompositePortfolioModel(
        [SleeveSpec("s1", _SimpleSleeve({"BTC": 0.5}))],
        base_timeframe="1h",
    )
    assert set(plain.save_state()) == {"paused", "sleeves"}

    # Full 3-way parity with mixed-timeframe sleeves (1h + 4h) + allocator over 9 UTC days
    n_days = 9
    n_bars = n_days * 24
    ts = [_START + timedelta(hours=i + 1) for i in range(n_bars)]
    idx = np.arange(n_bars, dtype=np.float64)
    btc_px = 100.0 * np.exp(0.0015 * np.sin(idx / 6.0) + 0.0003 * idx)
    eth_px = 50.0 * np.exp(0.0022 * np.cos(idx / 5.0) - 0.0001 * idx)
    data = {
        "BTC": _make_df(ts, btc_px),
        "ETH": _make_df(ts, eth_px),
    }

    allocator = EwmaVolTargetAllocator(
        EwmaVolTargetConfig(
            target_vol=0.20,
            sleeve_mix={"fast_1h": 0.6, "slow_4h": 0.4},
            fast_halflife_days=3.0,
            slow_halflife_days=10.0,
            winsor_sigma=3.0,
            min_days=3,
            max_scale=2.5,
            max_total_scale=3.0,
        )
    )
    composite = CompositePortfolioModel(
        [
            SleeveSpec(
                "fast_1h",
                _SimpleSleeve({"BTC": 0.4, "ETH": -0.2}, warmup_steps=24),
                weight_scale=0.5,
            ),
            SleeveSpec(
                "slow_4h",
                _SimpleSleeve({"ETH": 0.35}, warmup_steps=6),
                timeframe="4h",
                weight_scale=0.5,
            ),
        ],
        base_timeframe="1h",
        max_gross_leverage=1.5,
        allocator=allocator,
    )
    strat = nt.Strategy("composite_vol_target_parity").weights(model=composite, drift=0.01)

    report = verify_parity(
        strat,
        data=data,
        timeframe="1h",
        warmup_bars=24,
        restart_bar=130,  # mid-day after min_days completed UTC days!
        capital=100_000.0,
    )
    assert report.passed is True, report.summary()
    assert report.max_abs_diff <= 1e-12

    # Verify allocator actually updated completed_days and adjusted scales on a full run
    res = nt.run(strat, data=data, timeframe="1h", capital=100_000.0)
    assert res.equity_curve().height == n_bars
    assert allocator.completed_days >= 6
    assert composite.latest_sleeve_scales["fast_1h"] != 0.5
    # Verify strict RFC 8259 JSON serialization of full composite state
    json.dumps(composite.save_state(), allow_nan=False)


# ---------------------------------------------------------------------------
# 5. Top-level naughty.__init__ exports
# ---------------------------------------------------------------------------


def test_top_level_exports_and_sorted_all() -> None:
    def _ruff_all_key(name: str) -> tuple[int, str]:
        if name.isupper():
            return (0, name)
        if name[0].isupper():
            return (1, name)
        return (2, name)

    assert nt.__all__ == sorted(nt.__all__, key=_ruff_all_key)
    for name in (
        "BarStateExpr",
        "BarStateKind",
        "EwmaVolTargetAllocator",
        "EwmaVolTargetConfig",
        "FeeTierMode",
        "SleeveAllocator",
        "TieredFeeConfig",
        "TieredFeeModel",
        "active_age",
        "stale_bars",
    ):
        assert name in nt.__all__
        assert getattr(nt, name) is not None
