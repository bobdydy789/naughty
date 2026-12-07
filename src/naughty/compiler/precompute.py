"""Causal vectorized Tier-1 backtest tape precomputation engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from naughty.compiler._primitives import (
    _BAR_FIELD_COL,
    _COOLDOWN_NEVER_FIRED,
    _MAX_VEC_WINDOW,
    _MONDAY_EPOCH_OFFSET_NS,
    _WEEK_NS,
    _extract_multi_output_values,
    _make_multi_output_spec,
    _make_nautilus_scalar_indicator,
    _make_streaming_evaluator,
)
from naughty.compiler.tape import CompiledTape, _write_slot
from naughty.cs import CsExpr, eval_cs_op_2d
from naughty.expr import (
    BarField,
    BinaryExpr,
    BinaryOp,
    ClipExpr,
    CompilationError,
    CooldownExpr,
    CrossExpr,
    ExprDType,
    HoldConflict,
    HoldExpr,
    LagExpr,
    LiteralExpr,
    SessionClockExpr,
    StreamField,
    TimeframeExpr,
    UnaryExpr,
    UnaryOp,
    WhenExpr,
)
from naughty.expr.ast import ValueWhenExpr
from naughty.expr.session import _NO_SESSION, SessionRangeFieldExpr, SessionRangeNode
from naughty.ta import (
    AdxExpr,
    AtrExpr,
    BBandsNode,
    DemaExpr,
    EmaExpr,
    EwmaExpr,
    HmaExpr,
    KamaExpr,
    MultiOutputRoot,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RmaExpr,
    RollingBetaExpr,
    RollingOp,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StreamingBBands,
    UdfExpr,
    WmaExpr,
)

if TYPE_CHECKING:
    from naughty.strategy import MissingBarPolicy, SlotSpec, StrategyPlan

type QuantizedOhlcvTuple = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Mapping[str, np.ndarray],
]


@dataclass(frozen=True, slots=True)
class ModelBaseCol:
    """Pre-materialized per-symbol base-timeframe column lists for PortfolioModel."""

    symbol: str
    open_col: list[float]
    high_col: list[float]
    low_col: list[float]
    close_col: list[float]
    vol_col: list[float]
    active_col: list[bool]
    ffilled_col: list[bool]
    aux_pairs: tuple[tuple[str, list[float]], ...]


@dataclass(slots=True)
class PrecompFinalSync:
    """Final stateful-slot values captured during precompute for ``on_save`` replay."""

    prev_close: np.ndarray
    has_init_bar: np.ndarray
    missing_streak: np.ndarray
    stale_expired: np.ndarray
    hold: dict[int, np.ndarray]
    cooldown: dict[int, tuple[np.ndarray, np.ndarray, list[bool]]]
    value_when: dict[int, np.ndarray]
    session_range: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
    udf: dict[int, list[dict[str, Any]]]


@dataclass(slots=True)
class PrecomputedTapeState:
    """Encapsulated Tier-1 precomputed backtest tape arrays, lookups, and barrier schedule."""

    active: bool = False
    base_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    base_ts_list: list[int] = field(default_factory=list)
    ts_to_row: dict[int, int] = field(default_factory=dict)
    cursor: int = 0
    row: int = -1
    ohlcv_base: np.ndarray | None = None
    prev_close_base: np.ndarray | None = None
    active_base: np.ndarray | None = None
    ffilled_base: np.ndarray | None = None
    stale_base: np.ndarray | None = None
    fslots: dict[int, np.ndarray] = field(default_factory=dict)
    bslots: dict[int, np.ndarray] = field(default_factory=dict)
    flists: dict[int, tuple[list[float], ...]] = field(default_factory=dict)
    blists: dict[int, tuple[list[bool], ...]] = field(default_factory=dict)
    close_lists: tuple[list[float], ...] = ()
    active_lists: tuple[list[bool], ...] = ()
    stale_lists: tuple[list[bool], ...] = ()
    watch_cols: list[tuple[list[Any], tuple[list[Any], ...]]] = field(default_factory=list)
    model_base_cols: list[ModelBaseCol] = field(default_factory=list)
    model_aux_has_any: list[bool] = field(default_factory=list)
    sa_active: list[bool] = field(default_factory=list)
    sa_uni: list[bool] | None = None
    sa_long_en: list[bool] | None = None
    sa_short_en: list[bool] | None = None
    sa_long_ex: list[bool] | None = None
    sa_short_ex: list[bool] | None = None
    fast_barrier_ready: bool = False
    all_ts: list[int] = field(default_factory=list)
    expected_counts: list[int] = field(default_factory=list)
    flush_cursor: int = 0
    cur_ts: int = -1
    cur_count: int = 0
    cur_expected: int = 0
    final_sync: PrecompFinalSync | None = None
    synced: bool = False

    def reset_cursors(self) -> None:
        self.cursor = 0
        self.row = -1
        self.flush_cursor = 0
        self.cur_ts = -1
        self.cur_count = 0
        self.cur_expected = 0
        self.synced = False

    def disable(self) -> None:
        self.active = False
        self.fast_barrier_ready = False

    def advance_row(self, ts_event: int) -> int | None:
        base_ts_list = self.base_ts_list
        cur = self.cursor
        if cur < len(base_ts_list) and base_ts_list[cur] == ts_event:
            row = cur
            self.cursor = cur + 1
        else:
            mapped = self.ts_to_row.get(ts_event)
            if mapped is None:
                return None
            row = mapped
            self.cursor = row + 1
        self.row = row
        return row


@dataclass(slots=True)
class _FlushSchedule:
    feed_data: dict[tuple[int, int], QuantizedOhlcvTuple]
    all_flush_ts: np.ndarray
    n_flush: int
    tf_bmasks: list[np.ndarray]
    expected_arr: np.ndarray
    feed_pos_in_flush: dict[tuple[int, int], np.ndarray]
    incomplete_ts: frozenset[int]
    all_strictly_mono: bool


@dataclass(slots=True)
class _TfFrameBundle:
    ts_grids: list[np.ndarray]
    ohlcv_3d: list[np.ndarray]
    active_2d: list[np.ndarray]
    ffilled_2d: list[np.ndarray]
    stale_2d: list[np.ndarray]
    base_prev_close_2d: np.ndarray | None
    final_prev_close: np.ndarray
    final_has_init: np.ndarray
    final_streak: np.ndarray
    final_stale: np.ndarray


def _build_flush_schedule(
    tape: CompiledTape,
    quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], QuantizedOhlcvTuple],
) -> _FlushSchedule | None:
    sub_tapes = tape.sub_tapes
    base_tf_idx = tape.base_tf_idx

    feed_data: dict[tuple[int, int], QuantizedOhlcvTuple] = {}
    ts_parts: list[np.ndarray] = []
    for sub in sub_tapes:
        tf_name = sub.timeframe
        tf_i = sub.tf_idx
        for sym_i in sub.sym_indices:
            sym = tape.all_symbols[sym_i]
            entry = quantized_ohlcv_by_sym_tf.get((sym, tf_name))
            if entry is not None and entry[0].size > 0:
                feed_data[(tf_i, sym_i)] = entry
                ts_parts.append(entry[0])
    if not ts_parts:
        return None

    first_ts = ts_parts[0]
    if len(ts_parts) == 1 or all(
        a.shape == first_ts.shape and bool(np.array_equal(a, first_ts)) for a in ts_parts[1:]
    ):
        all_flush_ts = np.ascontiguousarray(first_ts, dtype=np.int64)
    else:
        all_flush_ts = np.ascontiguousarray(np.unique(np.concatenate(ts_parts)), dtype=np.int64)
    n_flush = int(all_flush_ts.shape[0])
    if n_flush == 0:
        return None

    tf_bmasks: list[np.ndarray] = []
    expected_arr = np.zeros(n_flush, dtype=np.int64)
    for sub in sub_tapes:
        tf_ns = sub.tf_ns
        if tf_ns % _WEEK_NS == 0:
            bmask = ((all_flush_ts - _MONDAY_EPOCH_OFFSET_NS) % tf_ns) == 0
        else:
            bmask = (all_flush_ts % tf_ns) == 0
        tf_bmasks.append(bmask)
        if sub.tf_idx == base_tf_idx:
            expected_arr += len(sub.sym_indices)
        else:
            expected_arr += bmask.astype(np.int64) * len(sub.sym_indices)

    actual_arr = np.zeros(n_flush, dtype=np.int64)
    feed_pos_in_flush: dict[tuple[int, int], np.ndarray] = {}
    for (tf_i, sym_i), entry in feed_data.items():
        fts = entry[0]
        if fts.shape == all_flush_ts.shape and bool(np.array_equal(fts, all_flush_ts)):
            pos = np.arange(n_flush, dtype=np.intp)
        else:
            pos = np.searchsorted(all_flush_ts, fts)
        feed_pos_in_flush[(tf_i, sym_i)] = pos
        if tf_i == base_tf_idx:
            actual_arr[pos] += 1
        else:
            in_exp = tf_bmasks[tf_i][pos]
            actual_arr[pos[in_exp]] += 1

    inc_mask = actual_arr < expected_arr
    incomplete_ts: frozenset[int] = (
        frozenset(all_flush_ts[inc_mask].tolist()) if bool(np.any(inc_mask)) else frozenset()
    )
    all_strictly_mono = all(
        entry[0].shape[0] <= 1 or bool(np.all(entry[0][1:] > entry[0][:-1]))
        for entry in feed_data.values()
    )
    return _FlushSchedule(
        feed_data=feed_data,
        all_flush_ts=all_flush_ts,
        n_flush=n_flush,
        tf_bmasks=tf_bmasks,
        expected_arr=expected_arr,
        feed_pos_in_flush=feed_pos_in_flush,
        incomplete_ts=incomplete_ts,
        all_strictly_mono=all_strictly_mono,
    )


def _build_tf_ohlcv_frames(
    tape: CompiledTape,
    schedule: _FlushSchedule,
    *,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    cse_cache: dict[Any, Any] | None,
) -> _TfFrameBundle:
    sub_tapes = tape.sub_tapes
    base_tf_idx = tape.base_tf_idx
    num_tfs = len(sub_tapes)
    num_all_syms = len(tape.all_symbols)
    num_cols = tape.ohlcv.shape[2]
    aux_name_to_col = tape.aux_name_to_col

    tf_ts_grids: list[np.ndarray] = []
    tf_ohlcv_3d: list[np.ndarray] = []
    tf_active_2d: list[np.ndarray] = []
    tf_ffilled_2d: list[np.ndarray] = []
    tf_stale_2d: list[np.ndarray] = []
    base_prev_close_2d: np.ndarray | None = None

    final_prev_close = np.full((num_tfs, num_all_syms), _NAN, dtype=np.float64)
    final_has_init = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    final_streak = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    final_stale = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)

    is_skip = missing_bar == "skip"
    all_flush_ts = schedule.all_flush_ts
    n_flush = schedule.n_flush
    flush_sig = (n_flush, int(all_flush_ts[0]), int(all_flush_ts[-1]))

    for sub in sub_tapes:
        tf_i = sub.tf_idx
        frame_key = (
            "__frame__",
            sub.timeframe,
            sub.sym_indices,
            tape.all_symbols,
            tape.aux_names,
            missing_bar,
            ffill_limit,
            flush_sig,
            tf_i == base_tf_idx,
        )
        cached_frame = cse_cache.get(frame_key) if cse_cache is not None else None
        if cached_frame is not None:
            (
                tf_step_ts,
                ohlcv_3d,
                active_2d,
                ffilled_2d,
                stale_2d,
                prev_c_2d,
                f_pc,
                f_hi,
                f_st,
                f_se,
            ) = cached_frame
        else:
            has_any_bar = np.zeros(n_flush, dtype=np.bool_)
            first_init_pos = n_flush
            for sym_i in sub.sym_indices:
                pos = schedule.feed_pos_in_flush.get((tf_i, sym_i))
                if pos is None or pos.size == 0:
                    continue
                has_any_bar[pos] = True
                c_arr = schedule.feed_data[(tf_i, sym_i)][4]
                fin_idx = np.flatnonzero(np.isfinite(c_arr))
                if fin_idx.size > 0:
                    p0 = int(pos[int(fin_idx[0])])
                    if p0 < first_init_pos:
                        first_init_pos = p0

            if first_init_pos < n_flush:
                after_init = np.zeros(n_flush, dtype=np.bool_)
                after_init[first_init_pos:] = True
                step_mask = has_any_bar | (schedule.tf_bmasks[tf_i] & after_init)
            else:
                step_mask = has_any_bar

            tf_step_ts = (
                all_flush_ts
                if bool(np.all(step_mask))
                else np.ascontiguousarray(all_flush_ts[step_mask], dtype=np.int64)
            )
            t_tf = int(tf_step_ts.shape[0])
            ohlcv_3d = np.full((t_tf, num_all_syms, num_cols), _NAN, dtype=np.float64)
            active_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
            ffilled_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
            stale_2d = np.zeros((t_tf, num_all_syms), dtype=np.bool_)
            prev_c_2d: np.ndarray | None = None
            has_any_gap_in_base = False

            f_pc = np.full(num_all_syms, _NAN, dtype=np.float64)
            f_hi = np.zeros(num_all_syms, dtype=np.bool_)
            f_st = np.zeros(num_all_syms, dtype=np.int64)
            f_se = np.zeros(num_all_syms, dtype=np.bool_)

            for sym_i in sub.sym_indices:
                entry = schedule.feed_data.get((tf_i, sym_i))
                if entry is None:
                    continue
                fts, fo, fh, fl, fc, fv, faux = entry
                if fts.shape == tf_step_ts.shape and bool(np.array_equal(fts, tf_step_ts)):
                    ohlcv_3d[:, sym_i, 0] = fo
                    ohlcv_3d[:, sym_i, 1] = fh
                    ohlcv_3d[:, sym_i, 2] = fl
                    ohlcv_3d[:, sym_i, 3] = fc
                    ohlcv_3d[:, sym_i, 4] = fv
                    if aux_name_to_col and faux:
                        for sname, arr in faux.items():
                            col_i = aux_name_to_col.get(sname)
                            if col_i is not None:
                                ohlcv_3d[:, sym_i, col_i] = arr
                    active_2d[:, sym_i] = True
                    fin_c = np.flatnonzero(np.isfinite(fc))
                    if fin_c.size > 0:
                        f_pc[sym_i] = float(fc[int(fin_c[-1])])
                        f_hi[sym_i] = True
                else:
                    if tf_i == base_tf_idx and prev_c_2d is None:
                        prev_c_2d = np.full((t_tf, num_all_syms), _NAN, dtype=np.float64)
                        has_any_gap_in_base = True
                    pos_tf = np.searchsorted(tf_step_ts, fts)
                    present = np.full(t_tf, -1, dtype=np.int64)
                    present[pos_tf] = np.arange(fts.shape[0], dtype=np.int64)
                    mapped_aux = (
                        [
                            (col_i, faux[sname])
                            for sname, col_i in aux_name_to_col.items()
                            if sname in faux
                        ]
                        if (aux_name_to_col and faux)
                        else []
                    )
                    p_close = _NAN
                    has_init = False
                    streak = 0
                    for t in range(t_tf):
                        ri = int(present[t])
                        if ri >= 0:
                            streak = 0
                            cv = float(fc[ri])
                            ohlcv_3d[t, sym_i, 0] = float(fo[ri])
                            ohlcv_3d[t, sym_i, 1] = float(fh[ri])
                            ohlcv_3d[t, sym_i, 2] = float(fl[ri])
                            ohlcv_3d[t, sym_i, 3] = cv
                            ohlcv_3d[t, sym_i, 4] = float(fv[ri])
                            for col_i, arr in mapped_aux:
                                ohlcv_3d[t, sym_i, col_i] = float(arr[ri])
                            if _isfinite(cv):
                                p_close = cv
                                has_init = True
                            active_2d[t, sym_i] = True
                        elif has_init:
                            streak += 1
                            if not is_skip:
                                if ffill_limit is not None and streak > ffill_limit:
                                    stale_2d[t, sym_i] = True
                                else:
                                    ohlcv_3d[t, sym_i, 0] = p_close
                                    ohlcv_3d[t, sym_i, 1] = p_close
                                    ohlcv_3d[t, sym_i, 2] = p_close
                                    ohlcv_3d[t, sym_i, 3] = p_close
                                    ohlcv_3d[t, sym_i, 4] = 0.0
                                    active_2d[t, sym_i] = True
                                    ffilled_2d[t, sym_i] = True
                        if prev_c_2d is not None:
                            prev_c_2d[t, sym_i] = p_close
                    f_pc[sym_i] = p_close
                    f_hi[sym_i] = has_init
                    f_st[sym_i] = streak
                    if t_tf > 0:
                        f_se[sym_i] = bool(stale_2d[t_tf - 1, sym_i])

            if has_any_gap_in_base and prev_c_2d is not None:
                for sym_i in sub.sym_indices:
                    if bool(np.all(active_2d[:, sym_i])) and not bool(np.any(ffilled_2d[:, sym_i])):
                        prev_c_2d[:, sym_i] = ohlcv_3d[:, sym_i, 3]

            if cse_cache is not None:
                cse_cache[frame_key] = (
                    tf_step_ts,
                    ohlcv_3d,
                    active_2d,
                    ffilled_2d,
                    stale_2d,
                    prev_c_2d,
                    f_pc,
                    f_hi,
                    f_st,
                    f_se,
                )

        tf_ts_grids.append(tf_step_ts)
        tf_ohlcv_3d.append(ohlcv_3d)
        tf_active_2d.append(active_2d)
        tf_ffilled_2d.append(ffilled_2d)
        tf_stale_2d.append(stale_2d)
        if tf_i == base_tf_idx:
            base_prev_close_2d = prev_c_2d
        final_prev_close[tf_i] = f_pc
        final_has_init[tf_i] = f_hi
        final_streak[tf_i] = f_st
        final_stale[tf_i] = f_se

    return _TfFrameBundle(
        ts_grids=tf_ts_grids,
        ohlcv_3d=tf_ohlcv_3d,
        active_2d=tf_active_2d,
        ffilled_2d=tf_ffilled_2d,
        stale_2d=tf_stale_2d,
        base_prev_close_2d=base_prev_close_2d,
        final_prev_close=final_prev_close,
        final_has_init=final_has_init,
        final_streak=final_streak,
        final_stale=final_stale,
    )


def _lane_active_2d(
    active_tf: np.ndarray,
    t_len: int,
    lanes: int,
    sym_idx: int | None,
    ref_indices: tuple[int, ...],
    is_vec: bool,
) -> np.ndarray:
    mask = active_tf[:, :lanes].copy() if is_vec else np.ones((t_len, 1), dtype=np.bool_)
    if sym_idx is not None:
        mask &= active_tf[:, sym_idx : sym_idx + 1]
    for r in ref_indices:
        mask &= active_tf[:, r : r + 1]
    return mask


def _shifted_rolling_std(
    sw: np.ndarray, *, window: int, ddof: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared numerically stable shifted-variance kernel over ``sliding_window_view``."""
    a0 = sw[:, :, :1]
    shifted = sw - a0
    mean_sh = shifted.mean(axis=2)
    diff = shifted - mean_sh[:, :, None]
    m2 = np.einsum("ijk,ijk->ij", diff, diff)
    all_eq = np.all(shifted == 0.0, axis=2)
    m2 = np.where(all_eq, 0.0, m2)
    denom = window - ddof
    var = np.where(m2 > 0.0, m2 / denom, 0.0) if denom > 0 else np.zeros_like(m2)
    return np.sqrt(var), mean_sh, a0[:, :, 0]


def _eval_nautilus_scalar_batch(
    expr: Any,
    in_arrs: list[np.ndarray],
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> np.ndarray:
    n_in = len(in_arrs)
    res_arr = np.full((t_tf, lanes), _NAN, dtype=np.float64)
    for idx in range(lanes):
        ind: Any = _make_nautilus_scalar_indicator(expr)
        upd = ind.update_raw
        out_l = [_NAN] * t_tf
        act_l = None if all_act else l_act[:, idx].tolist()
        if n_in == 1:
            v0_l = in_arrs[0][:, idx].tolist()
            if act_l is None:
                for t in range(t_tf):
                    v0 = v0_l[t]
                    if _isfinite(v0):
                        upd(v0)
                        if ind.initialized:
                            out_l[t] = float(ind.value)
            else:
                for t in range(t_tf):
                    if act_l[t]:
                        v0 = v0_l[t]
                        if _isfinite(v0):
                            upd(v0)
                            if ind.initialized:
                                out_l[t] = float(ind.value)
        elif n_in == 3:
            v0_l = in_arrs[0][:, idx].tolist()
            v1_l = in_arrs[1][:, idx].tolist()
            v2_l = in_arrs[2][:, idx].tolist()
            if act_l is None:
                for t in range(t_tf):
                    v0, v1, v2 = v0_l[t], v1_l[t], v2_l[t]
                    if _isfinite(v0) and _isfinite(v1) and _isfinite(v2):
                        upd(v0, v1, v2)
                        if ind.initialized:
                            out_l[t] = float(ind.value)
            else:
                for t in range(t_tf):
                    if act_l[t]:
                        v0, v1, v2 = v0_l[t], v1_l[t], v2_l[t]
                        if _isfinite(v0) and _isfinite(v1) and _isfinite(v2):
                            upd(v0, v1, v2)
                            if ind.initialized:
                                out_l[t] = float(ind.value)
        else:
            v_lists = [a[:, idx].tolist() for a in in_arrs]
            for t in range(t_tf):
                if act_l is not None and not act_l[t]:
                    continue
                vals = tuple(vl[t] for vl in v_lists)
                if all(_isfinite(v) for v in vals):
                    upd(*vals)
                    if ind.initialized:
                        out_l[t] = float(ind.value)
        res_arr[:, idx] = out_l
    return res_arr


def _eval_multi_output_batch(
    expr: MultiOutputRoot,
    in_arrs: list[np.ndarray],
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> np.ndarray:
    if isinstance(expr, BBandsNode) and expr.ddof != 0:
        m_arr = np.full((4, t_tf, lanes), _NAN, dtype=np.float64)
        for idx in range(lanes):
            ev = StreamingBBands(expr.period, expr.k, ddof=expr.ddof, ma=expr.ma)
            ev_upd = ev.update
            v0_l = in_arrs[0][:, idx].tolist()
            act_l = None if all_act else l_act[:, idx].tolist()
            o0 = [_NAN] * t_tf
            o1 = [_NAN] * t_tf
            o2 = [_NAN] * t_tf
            o3 = [_NAN] * t_tf
            for t in range(t_tf):
                if act_l is not None and not act_l[t]:
                    continue
                u_v, m_v, l_v, w_v = ev_upd(v0_l[t])
                o0[t], o1[t], o2[t], o3[t] = u_v, m_v, l_v, w_v
            m_arr[0, :, idx] = o0
            m_arr[1, :, idx] = o1
            m_arr[2, :, idx] = o2
            m_arr[3, :, idx] = o3
        return m_arr

    mkind, n_f, min_v, factory = _make_multi_output_spec(expr)
    m_arr = np.full((n_f, t_tf, lanes), _NAN, dtype=np.float64)
    n_in = len(in_arrs)
    for idx in range(lanes):
        ind_m: Any = factory()
        upd = ind_m.update_raw
        v_lists = [a[:, idx].tolist() for a in in_arrs]
        act_l = None if all_act else l_act[:, idx].tolist()
        outs = [[_NAN] * t_tf for _ in range(n_f)]
        vc = 0
        for t in range(t_tf):
            if act_l is not None and not act_l[t]:
                continue
            if n_in == 1:
                v0 = v_lists[0][t]
                if not _isfinite(v0):
                    continue
                upd(v0)
            elif n_in == 2:
                v0, v1 = v_lists[0][t], v_lists[1][t]
                if not (_isfinite(v0) and _isfinite(v1)):
                    continue
                upd(v0, v1)
            elif n_in == 3:
                v0, v1, v2 = v_lists[0][t], v_lists[1][t], v_lists[2][t]
                if not (_isfinite(v0) and _isfinite(v1) and _isfinite(v2)):
                    continue
                upd(v0, v1, v2)
            else:
                vals = tuple(vl[t] for vl in v_lists)
                if not all(_isfinite(v) for v in vals):
                    continue
                upd(*vals)
            vc += 1
            if vc < min_v or not ind_m.initialized:
                continue
            extracted = _extract_multi_output_values(mkind, ind_m)
            for f_i, val in enumerate(extracted):
                outs[f_i][t] = val
        for f_i in range(n_f):
            m_arr[f_i, :, idx] = outs[f_i]
    return m_arr


def _try_eval_rolling_vectorized(
    expr: Any,
    v2d: np.ndarray,
    t_tf: int,
    res_arr: np.ndarray,
) -> bool:
    if not _isfinite(float(v2d.sum())):
        return False
    if isinstance(expr, RetExpr):
        n_step = expr.n
        if t_tf > n_step:
            prev = v2d[:-n_step]
            curr = v2d[n_step:]
            if expr.is_log:
                ok = (curr > 0.0) & (prev > 0.0)
                raw = np.where(ok, np.log(curr / prev), _NAN)
            else:
                raw = np.where(prev != 0.0, curr / prev - 1.0, _NAN)
            res_arr[n_step:] = np.where(np.isfinite(raw), raw, _NAN)
        return True
    if isinstance(expr, RetVolExpr):
        w_rv = expr.n
        if (
            w_rv <= _MAX_VEC_WINDOW
            and t_tf > w_rv
            and (bool(np.all(v2d > 0.0)) if expr.is_log else bool(np.all(v2d != 0.0)))
        ):
            r2d = np.log(v2d[1:] / v2d[:-1]) if expr.is_log else (v2d[1:] / v2d[:-1] - 1.0)
            if _isfinite(float(r2d.sum())):
                sw = sliding_window_view(r2d, w_rv, axis=0)
                std_rv, _, _ = _shifted_rolling_std(sw, window=w_rv, ddof=1)
                res_arr[w_rv:] = std_rv
                return True
        return False
    if isinstance(expr, RollingStatExpr):
        w_rs = expr.window
        if w_rs > _MAX_VEC_WINDOW or expr.op is RollingOp.MEDIAN:
            return False
        if t_tf < w_rs:
            return True
        sw = sliding_window_view(v2d, w_rs, axis=0)
        match expr.op:
            case RollingOp.SUM:
                res_arr[w_rs - 1 :] = sw.sum(axis=2)
                return True
            case RollingOp.MIN:
                res_arr[w_rs - 1 :] = sw.min(axis=2)
                return True
            case RollingOp.MAX:
                res_arr[w_rs - 1 :] = sw.max(axis=2)
                return True
            case RollingOp.STD | RollingOp.ZSCORE:
                std_rs, mean_sh, a0_2d = _shifted_rolling_std(sw, window=w_rs, ddof=expr.ddof)
                if expr.op is RollingOp.STD:
                    res_arr[w_rs - 1 :] = std_rs
                else:
                    res_arr[w_rs - 1 :] = np.where(
                        std_rs == 0.0,
                        _NAN,
                        ((v2d[w_rs - 1 :] - a0_2d) - mean_sh) / std_rs,
                    )
                return True
    return False


def _eval_streaming_batch(
    expr: Any,
    in_arrs: list[np.ndarray],
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    n_in = len(in_arrs)
    res_arr = np.full((t_tf, lanes), _NAN, dtype=np.float64)
    is_udf = isinstance(expr, UdfExpr)
    udf_lane_states: list[dict[str, Any]] = []

    if (
        all_act
        and n_in == 1
        and t_tf > 0
        and _try_eval_rolling_vectorized(expr, in_arrs[0], t_tf, res_arr)
    ):
        return res_arr, udf_lane_states

    for idx in range(lanes):
        ev: Any = _make_streaming_evaluator(expr)
        ev_upd = ev.update
        out_l = [_NAN] * t_tf
        act_l = None if all_act else l_act[:, idx].tolist()
        if n_in == 1:
            v0_l = in_arrs[0][:, idx].tolist()
            if act_l is None:
                for t in range(t_tf):
                    out_l[t] = ev_upd(v0_l[t])
            else:
                for t in range(t_tf):
                    if act_l[t]:
                        out_l[t] = ev_upd(v0_l[t])
        elif n_in == 2:
            v0_l = in_arrs[0][:, idx].tolist()
            v1_l = in_arrs[1][:, idx].tolist()
            if act_l is None:
                for t in range(t_tf):
                    out_l[t] = ev_upd(v0_l[t], v1_l[t])
            else:
                for t in range(t_tf):
                    if act_l[t]:
                        out_l[t] = ev_upd(v0_l[t], v1_l[t])
        elif n_in == 3:
            v0_l = in_arrs[0][:, idx].tolist()
            v1_l = in_arrs[1][:, idx].tolist()
            v2_l = in_arrs[2][:, idx].tolist()
            if act_l is None:
                for t in range(t_tf):
                    out_l[t] = ev_upd(v0_l[t], v1_l[t], v2_l[t])
            else:
                for t in range(t_tf):
                    if act_l[t]:
                        out_l[t] = ev_upd(v0_l[t], v1_l[t], v2_l[t])
        else:
            v_lists = [a[:, idx].tolist() for a in in_arrs]
            for t in range(t_tf):
                if act_l is not None and not act_l[t]:
                    continue
                out_l[t] = ev_upd(*(vl[t] for vl in v_lists))
        res_arr[:, idx] = out_l
        if is_udf:
            udf_lane_states.append(ev.save_state())
    return res_arr, udf_lane_states


def _eval_unary_batch(expr: UnaryExpr, src_arr: np.ndarray) -> np.ndarray:
    match expr.op:
        case UnaryOp.NEG:
            return -src_arr
        case UnaryOp.ABS:
            return np.abs(src_arr)
        case UnaryOp.LOG:
            return np.where(np.isfinite(src_arr) & (src_arr > 0.0), np.log(src_arr), np.nan)
        case UnaryOp.NOT:
            return ~src_arr
        case UnaryOp.AS_FLOAT:
            return np.where(src_arr, 1.0, 0.0)


def _eval_binary_batch(expr: BinaryExpr, la: np.ndarray, ra: np.ndarray) -> np.ndarray:
    if expr.left.dtype is ExprDType.BOOL:
        match expr.op:
            case BinaryOp.EQ:
                return la == ra
            case BinaryOp.NE:
                return la != ra
            case BinaryOp.AND:
                return la & ra
            case BinaryOp.OR:
                return la | ra
            case _:
                raise CompilationError(f"Unsupported bool BinaryOp {expr.op}")
    match expr.op:
        case BinaryOp.ADD:
            return la + ra
        case BinaryOp.SUB:
            return la - ra
        case BinaryOp.MUL:
            return la * ra
        case BinaryOp.DIV:
            raw = np.where(ra != 0.0, la / ra, np.nan)
            return np.where(np.isfinite(raw), raw, np.nan)
        case BinaryOp.POW:
            raw = np.power(la, ra)
            return np.where(np.isfinite(raw), raw, np.nan)
        case BinaryOp.LT:
            return la < ra
        case BinaryOp.LE:
            return la <= ra
        case BinaryOp.GT:
            return la > ra
        case BinaryOp.GE:
            return la >= ra
        case BinaryOp.EQ:
            return la == ra
        case BinaryOp.NE:
            return np.isfinite(la) & np.isfinite(ra) & (la != ra)
        case _:
            raise CompilationError(f"Unsupported float BinaryOp {expr.op}")


def _eval_hold_batch(
    expr: HoldExpr,
    en_arr: np.ndarray,
    ex_arr: np.ndarray,
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> tuple[np.ndarray, np.ndarray]:
    conflict_enter = expr.on_conflict is HoldConflict.ENTER
    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
    final_latches = np.zeros(lanes, dtype=np.bool_)
    for idx in range(lanes):
        en_l = en_arr[:, idx].tolist()
        ex_l = ex_arr[:, idx].tolist()
        out_l = [False] * t_tf
        latch = False
        if all_act:
            for t in range(t_tf):
                en = en_l[t]
                ex = ex_l[t]
                if en and ex:
                    latch = conflict_enter
                elif en:
                    latch = True
                elif ex:
                    latch = False
                out_l[t] = latch
        else:
            act_l = l_act[:, idx].tolist()
            for t in range(t_tf):
                if act_l[t]:
                    en = en_l[t]
                    ex = ex_l[t]
                    if en and ex:
                        latch = conflict_enter
                    elif en:
                        latch = True
                    elif ex:
                        latch = False
                out_l[t] = latch
        res_arr[:, idx] = out_l
        final_latches[idx] = latch
    return res_arr, final_latches


def _eval_cooldown_batch(
    expr: CooldownExpr,
    src_arr: np.ndarray,
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, list[bool]]]:
    cd_bars = expr.bars
    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
    final_sc = np.zeros(lanes, dtype=np.int64)
    final_lf = np.full(lanes, _COOLDOWN_NEVER_FIRED, dtype=np.int64)
    final_out: list[bool] = [False] * lanes
    for idx in range(lanes):
        src_l = src_arr[:, idx].tolist()
        out_l = [False] * t_tf
        sc = 0
        lf = _COOLDOWN_NEVER_FIRED
        if all_act:
            for t in range(t_tf):
                if src_l[t] and (lf < 0 or (sc - lf) >= cd_bars):
                    lf = sc
                    out_l[t] = True
                sc += 1
        else:
            act_l = l_act[:, idx].tolist()
            for t in range(t_tf):
                if act_l[t]:
                    if src_l[t] and (lf < 0 or (sc - lf) >= cd_bars):
                        lf = sc
                        out_l[t] = True
                    sc += 1
        res_arr[:, idx] = out_l
        final_sc[idx] = sc
        final_lf[idx] = lf
        final_out[idx] = out_l[-1] if t_tf > 0 else False
    return res_arr, (final_sc, final_lf, final_out)


def _eval_value_when_batch(
    src_arr: np.ndarray,
    when_arr: np.ndarray,
    reset_arr: np.ndarray | None,
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> tuple[np.ndarray, np.ndarray]:
    if t_tf == 0:
        return (
            np.empty((0, lanes), dtype=np.float64),
            np.full(lanes, _NAN, dtype=np.float64),
        )
    valid_upd = when_arr & np.isfinite(src_arr)
    if not all_act:
        valid_upd = valid_upd & l_act
    if reset_arr is not None:
        rst_eff = reset_arr if all_act else (reset_arr & l_act)
        event = valid_upd | rst_eff
    else:
        event = valid_upd

    row_idx = np.arange(t_tf, dtype=np.intp)[:, None]
    last_ev = np.maximum.accumulate(np.where(event, row_idx, -1), axis=0)
    has_ev = last_ev >= 0
    safe_idx = np.where(has_ev, last_ev, 0)
    lane_idx = np.arange(lanes, dtype=np.intp)[None, :]
    vals_src = np.where(valid_upd, src_arr, _NAN) if reset_arr is not None else src_arr
    res_arr = np.ascontiguousarray(
        np.where(has_ev, vals_src[safe_idx, lane_idx], _NAN), dtype=np.float64
    )
    return res_arr, res_arr[-1].copy()


def _segment_prefix_high_low(
    act_sids: np.ndarray,
    h_sub: np.ndarray,
    l_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-session causal running max/min over compacted in-session rows."""
    n_act = int(act_sids.shape[0])
    comp_hi = np.where(np.isfinite(h_sub), h_sub, -np.inf)
    comp_lo = np.where(np.isfinite(l_sub), l_sub, np.inf)
    if n_act > 1:
        splits = np.flatnonzero(act_sids[1:] != act_sids[:-1]) + 1
        bounds = (0, *splits.tolist(), n_act)
    else:
        bounds = (0, n_act)
    for b_i in range(len(bounds) - 1):
        s0 = bounds[b_i]
        s1 = bounds[b_i + 1]
        if s1 - s0 > 1:
            comp_hi[s0:s1] = np.maximum.accumulate(comp_hi[s0:s1], axis=0)
            comp_lo[s0:s1] = np.minimum.accumulate(comp_lo[s0:s1], axis=0)
    comp_hi = np.where(np.isfinite(comp_hi), comp_hi, _NAN)
    comp_lo = np.where(np.isfinite(comp_lo), comp_lo, _NAN)
    return comp_hi, comp_lo


def _eval_session_range_batch(
    sess_ids: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    l_act: np.ndarray,
    all_act: bool,
    t_tf: int,
    lanes: int,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    m_arr = np.full((4, t_tf, lanes), _NAN, dtype=np.float64)
    final_sids = np.full(lanes, _NO_SESSION, dtype=np.int64)
    final_high = np.full(lanes, _NAN, dtype=np.float64)
    final_low = np.full(lanes, _NAN, dtype=np.float64)
    if t_tf == 0:
        return m_arr, (final_sids, final_high, final_low)

    base_in = sess_ids != _NO_SESSION

    def _fill(mask: np.ndarray, h_in: np.ndarray, l_in: np.ndarray, col: int | slice) -> None:
        act_rows = np.flatnonzero(mask)
        if act_rows.size == 0:
            return
        act_sids = sess_ids[act_rows]
        comp_hi, comp_lo = _segment_prefix_high_low(act_sids, h_in[act_rows], l_in[act_rows])
        comp_idx = np.cumsum(mask, dtype=np.intp) - 1
        has_seen = comp_idx >= 0
        safe_c = np.where(has_seen, comp_idx, 0)
        seen_m = has_seen[:, None] if h_in.ndim == 2 else has_seen
        hi_out = np.where(seen_m, comp_hi[safe_c], _NAN)
        lo_out = np.where(seen_m, comp_lo[safe_c], _NAN)
        m_arr[0, :, col] = hi_out
        m_arr[1, :, col] = lo_out
        m_arr[2, :, col] = 0.5 * (hi_out + lo_out)
        m_arr[3, :, col] = hi_out - lo_out
        final_sids[col] = int(act_sids[-1])
        final_high[col] = comp_hi[-1]
        final_low[col] = comp_lo[-1]

    if all_act:
        _fill(base_in, high_arr, low_arr, slice(None))
    else:
        for idx in range(lanes):
            _fill(base_in & l_act[:, idx], high_arr[:, idx], low_arr[:, idx], idx)
    return m_arr, (final_sids, final_high, final_low)


def _eval_all_slots(
    plan: StrategyPlan,
    tape: CompiledTape,
    frames: _TfFrameBundle,
    *,
    flush_sig: tuple[int, int, int],
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    cse_cache: dict[Any, Any] | None,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, tuple[np.ndarray, np.ndarray, list[bool]]],
    dict[int, np.ndarray],
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dict[int, list[dict[str, Any]]],
]:
    sub_tapes = tape.sub_tapes
    width = tape.width
    num_tradable = tape.num_tradable
    aux_name_to_col = tape.aux_name_to_col
    tf_name_to_idx = {sub.timeframe: sub.tf_idx for sub in sub_tapes}
    sym_to_idx = tape.sym_to_idx

    slot_vals: dict[int, np.ndarray] = {}
    slot_tf: dict[int, int] = {}
    multi_slot_vals: dict[int, np.ndarray] = {}
    hold_final: dict[int, np.ndarray] = {}
    cooldown_final: dict[int, tuple[np.ndarray, np.ndarray, list[bool]]] = {}
    value_when_final: dict[int, np.ndarray] = {}
    session_range_final: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    udf_final: dict[int, list[dict[str, Any]]] = {}

    uni_where_slot = plan.universe_where_slot
    uni_where_cse = (
        plan.slots[uni_where_slot].expr.cse_key() if uni_where_slot is not None else None
    )
    cse_side_tables: tuple[tuple[type, dict[int, Any]], ...] = (
        (MultiOutputRoot, multi_slot_vals),
        (HoldExpr, hold_final),
        (CooldownExpr, cooldown_final),
        (ValueWhenExpr, value_when_final),
        (UdfExpr, udf_final),
    )

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for slot in plan.slots:
            sid = slot.slot_id
            expr = slot.expr
            tf_key = slot.tf_scope if slot.tf_scope is not None else plan.base_timeframe
            assert tf_key is not None
            tf_i = tf_name_to_idx[tf_key]
            slot_tf[sid] = tf_i
            ts_tf = frames.ts_grids[tf_i]
            t_tf = int(ts_tf.shape[0])
            ohlcv_tf = frames.ohlcv_3d[tf_i]
            active_tf = frames.active_2d[tf_i]
            is_vec = slot.is_per_symbol
            lanes = num_tradable if is_vec else 1
            sym_idx = sym_to_idx[slot.symbol_scope] if slot.symbol_scope is not None else None

            if isinstance(expr, LiteralExpr):
                is_b = expr.dtype is ExprDType.BOOL
                slot_vals[sid] = np.full(
                    (t_tf, 1),
                    bool(expr.value) if is_b else float(expr.value),
                    dtype=np.bool_ if is_b else np.float64,
                )
                continue
            if isinstance(expr, BarField | StreamField):
                col_i = (
                    _BAR_FIELD_COL[expr.field]
                    if isinstance(expr, BarField)
                    else (
                        _BAR_FIELD_COL[expr.name]
                        if expr.name in _BAR_FIELD_COL
                        else aux_name_to_col[expr.name]
                    )
                )
                if expr.symbol is not None:
                    si = sym_to_idx[expr.symbol]
                    slot_vals[sid] = ohlcv_tf[:, si : si + 1, col_i]
                else:
                    slot_vals[sid] = ohlcv_tf[:, :num_tradable, col_i]
                continue
            if isinstance(expr, OutputFieldExpr | SessionRangeFieldExpr):
                f_idx = expr.root.output_fields().index(expr.field_name)
                slot_vals[sid] = multi_slot_vals[slot.child_slots[0]][f_idx]
                continue

            s_cache_key: Any = None
            if cse_cache is not None:
                u_key = uni_where_cse if expr.has_cs_node() else None
                tf_sig = (t_tf, int(ts_tf[0]), int(ts_tf[-1])) if t_tf > 0 else (0, 0, 0)
                s_cache_key = (
                    "__slot__",
                    expr.cse_key(),
                    tf_key,
                    sub_tapes[tf_i].sym_indices,
                    num_tradable,
                    slot.symbol_scope,
                    is_vec,
                    tape.all_symbols,
                    missing_bar,
                    ffill_limit,
                    u_key,
                    flush_sig,
                    tf_sig,
                )
                hit = cse_cache.get(s_cache_key)
                if hit is not None:
                    if isinstance(expr, SessionRangeNode):
                        slot_vals[sid], multi_slot_vals[sid], session_range_final[sid] = hit
                    else:
                        for cls, tbl in cse_side_tables:
                            if isinstance(expr, cls):
                                slot_vals[sid], tbl[sid] = hit
                                break
                        else:
                            slot_vals[sid] = hit
                    continue

            res_arr = _eval_single_slot(
                slot,
                plan=plan,
                tf_key=tf_key,
                tf_ns=sub_tapes[tf_i].tf_ns,
                ts_tf=ts_tf,
                t_tf=t_tf,
                active_tf=active_tf,
                frames=frames,
                slot_vals=slot_vals,
                slot_tf=slot_tf,
                multi_slot_vals=multi_slot_vals,
                hold_final=hold_final,
                cooldown_final=cooldown_final,
                value_when_final=value_when_final,
                session_range_final=session_range_final,
                udf_final=udf_final,
                sym_to_idx=sym_to_idx,
                sym_idx=sym_idx,
                lanes=lanes,
                num_tradable=num_tradable,
                width=width,
                uni_where_slot=uni_where_slot,
            )
            slot_vals[sid] = res_arr
            if cse_cache is not None and s_cache_key is not None:
                if isinstance(expr, SessionRangeNode):
                    cse_cache[s_cache_key] = (
                        res_arr,
                        multi_slot_vals[sid],
                        session_range_final[sid],
                    )
                else:
                    for cls, tbl in cse_side_tables:
                        if isinstance(expr, cls):
                            cse_cache[s_cache_key] = (res_arr, tbl[sid])
                            break
                    else:
                        cse_cache[s_cache_key] = res_arr

    return (
        slot_vals,
        hold_final,
        cooldown_final,
        value_when_final,
        session_range_final,
        udf_final,
    )


def _eval_single_slot(
    slot: SlotSpec,
    *,
    plan: StrategyPlan,
    tf_key: str,
    tf_ns: int,
    ts_tf: np.ndarray,
    t_tf: int,
    active_tf: np.ndarray,
    frames: _TfFrameBundle,
    slot_vals: dict[int, np.ndarray],
    slot_tf: dict[int, int],
    multi_slot_vals: dict[int, np.ndarray],
    hold_final: dict[int, np.ndarray],
    cooldown_final: dict[int, tuple[np.ndarray, np.ndarray, list[bool]]],
    value_when_final: dict[int, np.ndarray],
    session_range_final: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    udf_final: dict[int, list[dict[str, Any]]],
    sym_to_idx: dict[str, int],
    sym_idx: int | None,
    lanes: int,
    num_tradable: int,
    width: int,
    uni_where_slot: int | None,
) -> np.ndarray:
    sid = slot.slot_id
    expr = slot.expr
    is_vec = slot.is_per_symbol

    if isinstance(expr, SessionClockExpr):
        b_1d = np.asarray(expr.evaluate_ts_ns_array(ts_tf, tf_ns), dtype=np.bool_)
        if t_tf > 0 and bool(np.any(ts_tf <= 0)):
            b_1d = b_1d & (ts_tf > 0)
        return b_1d.reshape(t_tf, 1)

    if isinstance(expr, TimeframeExpr):
        src_sid = slot.child_slots[0]
        src_arr = slot_vals[src_sid]
        src_ts = frames.ts_grids[slot_tf[src_sid]]
        is_b = slot.dtype is ExprDType.BOOL
        res_arr = np.full(
            (t_tf, src_arr.shape[1]),
            False if is_b else _NAN,
            dtype=np.bool_ if is_b else np.float64,
        )
        if src_ts.size > 0 and t_tf > 0:
            idx_map = np.searchsorted(src_ts, ts_tf, side="right") - 1
            valid = idx_map >= 0
            if bool(np.any(valid)):
                res_arr[valid] = src_arr[idx_map[valid]]
        return res_arr

    if isinstance(expr, UnaryExpr):
        return _eval_unary_batch(expr, slot_vals[slot.child_slots[0]])

    if isinstance(expr, BinaryExpr):
        return _eval_binary_batch(
            expr, slot_vals[slot.child_slots[0]], slot_vals[slot.child_slots[1]]
        )

    if isinstance(expr, ClipExpr):
        res_arr = slot_vals[slot.child_slots[0]].copy()
        if expr.lower is not None:
            res_arr = np.where(np.isnan(res_arr), np.nan, np.maximum(res_arr, expr.lower))
        if expr.upper is not None:
            res_arr = np.where(np.isnan(res_arr), np.nan, np.minimum(res_arr, expr.upper))
        return res_arr

    if isinstance(expr, WhenExpr):
        n_b = len(expr.branches)
        ow_arr = slot_vals[slot.child_slots[2 * n_b]]
        out_w = width if is_vec else 1
        res_arr = np.broadcast_to(ow_arr, (t_tf, out_w)).copy()
        for b_i in range(n_b - 1, -1, -1):
            c_arr = slot_vals[slot.child_slots[2 * b_i]]
            v_arr = slot_vals[slot.child_slots[2 * b_i + 1]]
            res_arr = np.where(c_arr, v_arr, res_arr)
        return res_arr

    if isinstance(expr, CsExpr):
        src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, num_tradable))
        mask_2d = active_tf[:, :num_tradable]
        if tf_key == plan.base_timeframe and uni_where_slot is not None:
            mask_2d = mask_2d & np.broadcast_to(slot_vals[uni_where_slot], (t_tf, num_tradable))
        return np.asarray(eval_cs_op_2d(expr, src_arr, mask_2d))

    ref_indices = tuple(sorted(sym_to_idx[s] for s in expr.referenced_symbols()))
    l_act = _lane_active_2d(active_tf, t_tf, lanes, sym_idx, ref_indices, is_vec)
    all_act = bool(np.all(l_act))

    if isinstance(expr, LagExpr):
        src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        steps = expr.steps
        is_b = slot.dtype is ExprDType.BOOL
        res_arr = np.full(
            (t_tf, lanes), False if is_b else _NAN, dtype=np.bool_ if is_b else np.float64
        )
        if t_tf > steps:
            if all_act:
                res_arr[steps:] = src_arr[:-steps]
            else:
                for idx in range(lanes):
                    act_rows = np.flatnonzero(l_act[:, idx])
                    if act_rows.size > steps:
                        res_arr[act_rows[steps:], idx] = src_arr[act_rows[:-steps], idx]
        return res_arr

    if isinstance(expr, CrossExpr):
        la = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        ra = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
        is_above = expr.direction == "above"
        res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
        if t_tf > 1:
            if all_act:
                pl, pr = la[:-1], ra[:-1]
                cl, cr = la[1:], ra[1:]
                ok = np.isfinite(pl) & np.isfinite(pr) & np.isfinite(cl) & np.isfinite(cr)
                res_arr[1:] = ok & (
                    ((pl <= pr) & (cl > cr)) if is_above else ((pl >= pr) & (cl < cr))
                )
            else:
                for idx in range(lanes):
                    act_rows = np.flatnonzero(l_act[:, idx])
                    if act_rows.size > 1:
                        al = la[act_rows, idx]
                        ar = ra[act_rows, idx]
                        pl, pr = al[:-1], ar[:-1]
                        cl, cr = al[1:], ar[1:]
                        ok = np.isfinite(pl) & np.isfinite(pr) & np.isfinite(cl) & np.isfinite(cr)
                        res_arr[act_rows[1:], idx] = ok & (
                            ((pl <= pr) & (cl > cr)) if is_above else ((pl >= pr) & (cl < cr))
                        )
        return res_arr

    if isinstance(expr, HoldExpr):
        en_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        ex_arr = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
        res_arr, final_latches = _eval_hold_batch(expr, en_arr, ex_arr, l_act, all_act, t_tf, lanes)
        hold_final[sid] = final_latches
        return res_arr

    if isinstance(expr, CooldownExpr):
        src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        res_arr, cd_st = _eval_cooldown_batch(expr, src_arr, l_act, all_act, t_tf, lanes)
        cooldown_final[sid] = cd_st
        return res_arr

    if isinstance(expr, ValueWhenExpr):
        src_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        when_arr = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
        reset_arr = (
            np.broadcast_to(slot_vals[slot.child_slots[2]], (t_tf, lanes))
            if expr.reset is not None
            else None
        )
        res_arr, vw_latches = _eval_value_when_batch(
            src_arr, when_arr, reset_arr, l_act, all_act, t_tf, lanes
        )
        value_when_final[sid] = vw_latches
        return res_arr

    if isinstance(expr, SessionRangeNode):
        sess_ids = expr.evaluate_session_id_ns_array(ts_tf)
        if t_tf > 0 and bool(np.any(ts_tf <= 0)):
            sess_ids = np.where(ts_tf > 0, sess_ids, _NO_SESSION)
        h_arr = np.broadcast_to(slot_vals[slot.child_slots[0]], (t_tf, lanes))
        l_arr = np.broadcast_to(slot_vals[slot.child_slots[1]], (t_tf, lanes))
        m_arr, sr_st = _eval_session_range_batch(
            sess_ids, h_arr, l_arr, l_act, all_act, t_tf, lanes
        )
        multi_slot_vals[sid] = m_arr
        session_range_final[sid] = sr_st
        return m_arr[0]

    in_arrs = [np.broadcast_to(slot_vals[cs], (t_tf, lanes)) for cs in slot.child_slots]

    if isinstance(
        expr,
        (SmaExpr, EmaExpr, RmaExpr, WmaExpr, DemaExpr, HmaExpr, RsiExpr, KamaExpr, AtrExpr),
    ):
        return _eval_nautilus_scalar_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)

    if isinstance(expr, MultiOutputRoot):
        m_arr = _eval_multi_output_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)
        multi_slot_vals[sid] = m_arr
        return m_arr[0]

    if isinstance(
        expr, (EwmaExpr, AdxExpr, RetExpr, RetVolExpr, RollingStatExpr, RollingBetaExpr, UdfExpr)
    ):
        res_arr, udf_states = _eval_streaming_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)
        if isinstance(expr, UdfExpr):
            udf_final[sid] = udf_states
        return res_arr

    raise CompilationError(f"Unsupported AST node in backtest precompute: {type(expr).__name__}.")


def precompute_backtest_tape(
    *,
    plan: StrategyPlan,
    tape: CompiledTape,
    quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], QuantizedOhlcvTuple],
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    is_live: bool,
    needed_f: set[int],
    needed_b: set[int],
    watch_items: tuple[tuple[str, int, bool], ...],
    watched_cols: dict[str, list[Any]],
    has_portfolio_model: bool,
    cse_cache: dict[Any, Any] | None = None,
) -> tuple[PrecomputedTapeState, frozenset[int]] | None:
    """Causally precompute pure ``CompiledTape`` signals over exact quantized backtest bars."""
    schedule = _build_flush_schedule(tape, quantized_ohlcv_by_sym_tf)
    if schedule is None:
        return None

    frames = _build_tf_ohlcv_frames(
        tape,
        schedule,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        cse_cache=cse_cache,
    )
    base_tf_idx = tape.base_tf_idx
    base_ts_grid = frames.ts_grids[base_tf_idx]
    if base_ts_grid.size == 0:
        return None

    flush_sig = (
        schedule.n_flush,
        int(schedule.all_flush_ts[0]),
        int(schedule.all_flush_ts[-1]),
    )
    (
        slot_vals,
        hold_final,
        cooldown_final,
        value_when_final,
        session_range_final,
        udf_final,
    ) = _eval_all_slots(
        plan,
        tape,
        frames,
        flush_sig=flush_sig,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        cse_cache=cse_cache,
    )

    num_tradable = tape.num_tradable
    fslots = {
        sid: np.ascontiguousarray(slot_vals[sid], dtype=np.float64)
        for sid in needed_f
        if sid in slot_vals
    }
    bslots = {
        sid: np.ascontiguousarray(slot_vals[sid], dtype=np.bool_)
        for sid in needed_b
        if sid in slot_vals
    }

    def _to_lane_lists(slots: dict[int, np.ndarray]) -> dict[int, tuple[list[Any], ...]]:
        return {
            sid: (
                (arr[:, 0].tolist(),) * num_tradable
                if arr.shape[1] == 1
                else tuple(arr[:, i].tolist() for i in range(num_tradable))
            )
            for sid, arr in slots.items()
        }

    flists: dict[int, tuple[list[float], ...]] = _to_lane_lists(fslots)
    blists: dict[int, tuple[list[bool], ...]] = _to_lane_lists(bslots)

    base_ohlcv_3d = frames.ohlcv_3d[base_tf_idx]
    base_active_2d = frames.active_2d[base_tf_idx]
    base_ffilled_2d = frames.ffilled_2d[base_tf_idx]
    base_stale_2d = frames.stale_2d[base_tf_idx]

    close_lists = tuple(base_ohlcv_3d[:, i, 3].tolist() for i in range(num_tradable))
    active_lists = tuple(base_active_2d[:, i].tolist() for i in range(num_tradable))
    stale_lists = tuple(base_stale_2d[:, i].tolist() for i in range(num_tradable))

    precomp_watch_cols: list[tuple[list[Any], tuple[list[Any], ...]]] = (
        [
            (watched_cols[w_name], blists[sid] if is_bool else flists[sid])
            for w_name, sid, is_bool in watch_items
        ]
        if watch_items
        else []
    )

    model_base_cols: list[ModelBaseCol] = []
    model_aux_has_any: list[bool] = []
    if has_portfolio_model:
        aux_items = tuple(tape.aux_name_to_col.items())
        sub_base = tape.sub_tapes[base_tf_idx]
        for sym_i in sub_base.sym_indices:
            sym = tape.all_symbols[sym_i]
            aux_pairs = tuple(
                (sname, base_ohlcv_3d[:, sym_i, col_i].tolist()) for sname, col_i in aux_items
            )
            model_base_cols.append(
                ModelBaseCol(
                    symbol=sym,
                    open_col=base_ohlcv_3d[:, sym_i, 0].tolist(),
                    high_col=base_ohlcv_3d[:, sym_i, 1].tolist(),
                    low_col=base_ohlcv_3d[:, sym_i, 2].tolist(),
                    close_col=base_ohlcv_3d[:, sym_i, 3].tolist(),
                    vol_col=base_ohlcv_3d[:, sym_i, 4].tolist(),
                    active_col=base_active_2d[:, sym_i].tolist(),
                    ffilled_col=base_ffilled_2d[:, sym_i].tolist(),
                    aux_pairs=aux_pairs,
                )
            )
        if aux_items:
            aux_col_indices = [col_i for _, col_i in aux_items]
            sub_syms = list(sub_base.sym_indices)
            aux_slice = base_ohlcv_3d[:, sub_syms, :][:, :, aux_col_indices]
            model_aux_has_any = np.any(np.isfinite(aux_slice), axis=(1, 2)).tolist()

    def _sa_col(slot_id: int | None) -> list[bool] | None:
        return blists[slot_id][0] if (num_tradable == 1 and slot_id is not None) else None

    sa_active = active_lists[0] if num_tradable == 1 else []
    sa_uni = _sa_col(plan.universe_where_slot)
    sa_long_en = _sa_col(plan.long_enter_slot)
    sa_short_en = _sa_col(plan.short_enter_slot)
    sa_long_ex = _sa_col(plan.long_exit_slot)
    sa_short_ex = _sa_col(plan.short_exit_slot)

    base_ts_list = base_ts_grid.tolist()
    state = PrecomputedTapeState(
        active=True,
        base_ts=base_ts_grid,
        base_ts_list=base_ts_list,
        ts_to_row={ts: i for i, ts in enumerate(base_ts_list)},
        ohlcv_base=base_ohlcv_3d,
        prev_close_base=frames.base_prev_close_2d,
        active_base=base_active_2d,
        ffilled_base=base_ffilled_2d,
        stale_base=base_stale_2d,
        fslots=fslots,
        bslots=bslots,
        flists=flists,
        blists=blists,
        close_lists=close_lists,
        active_lists=active_lists,
        stale_lists=stale_lists,
        watch_cols=precomp_watch_cols,
        model_base_cols=model_base_cols,
        model_aux_has_any=model_aux_has_any,
        sa_active=sa_active,
        sa_uni=sa_uni,
        sa_long_en=sa_long_en,
        sa_short_en=sa_short_en,
        sa_long_ex=sa_long_ex,
        sa_short_ex=sa_short_ex,
        fast_barrier_ready=(
            (not schedule.incomplete_ts) and schedule.all_strictly_mono and (not is_live)
        ),
        all_ts=schedule.all_flush_ts.tolist(),
        expected_counts=schedule.expected_arr.tolist(),
        final_sync=PrecompFinalSync(
            prev_close=frames.final_prev_close,
            has_init_bar=frames.final_has_init,
            missing_streak=frames.final_streak,
            stale_expired=frames.final_stale,
            hold=hold_final,
            cooldown=cooldown_final,
            value_when=value_when_final,
            session_range=session_range_final,
            udf=udf_final,
        ),
    )
    return state, schedule.incomplete_ts


def sync_precomp_final_state_to_tape(state: PrecomputedTapeState, tape: CompiledTape) -> None:
    """Copy precomputed final streaming tape state back into ``tape`` for ``on_save``."""
    if not state.active or state.synced or state.final_sync is None:
        return
    sync = state.final_sync
    tape.prev_close[...] = sync.prev_close
    tape.has_init_bar[...] = sync.has_init_bar
    tape.missing_streak[...] = sync.missing_streak
    tape.stale_expired[...] = sync.stale_expired
    for sid, latches in sync.hold.items():
        ex = tape.hold_execs.get(sid)
        if ex is not None:
            ex.latches[...] = latches
    for sid, (sc, lf, out_b) in sync.cooldown.items():
        ex = tape.cooldown_execs.get(sid)
        if ex is not None:
            ex.step_counts[...] = sc
            ex.last_fired[...] = lf
            for idx, b_val in enumerate(out_b):
                _write_slot(tape.bbuf, sid, idx, bool(b_val), ex.is_vec)
    for sid, latches in sync.value_when.items():
        ex = tape.value_when_execs.get(sid)
        if ex is not None:
            ex.latches[...] = latches
            for idx, f_val in enumerate(latches.tolist()):
                _write_slot(tape.fbuf, sid, idx, float(f_val), ex.is_vec)
    for sid, (sids_arr, hi_arr, lo_arr) in sync.session_range.items():
        ex = tape.session_range_execs.get(sid)
        if ex is not None:
            ex.last_session_ids[...] = sids_arr
            ex.running_high[...] = hi_arr
            ex.running_low[...] = lo_arr
            ex.sync_outputs(tape.fbuf)
    for sid, states in sync.udf.items():
        ex = tape.udf_execs.get(sid)
        if ex is not None:
            for idx, (ev, st) in enumerate(zip(ex.evaluators, states, strict=True)):
                ev.load_state(st)
                _write_slot(tape.fbuf, sid, idx, ev.value, ex.is_vec)
    state.synced = True
