"""Causal vectorized Tier-1 backtest tape precomputation engine."""

from dataclasses import dataclass, field
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any
lazy from collections.abc import Mapping, Sequence

lazy import numpy as np
lazy from numpy.lib.stride_tricks import sliding_window_view

lazy from naughty.compiler._primitives import (
    _COOLDOWN_NEVER_FIRED,
    _MAX_VEC_WINDOW,
    _MONDAY_EPOCH_OFFSET_NS,
    _NAUTILUS_SCALAR_EXPRS,
    _STREAMING_EXPRS,
    _WEEK_NS,
    _clip_arr,
    _eval_binary_arr,
    _eval_unary_arr,
    _extract_multi_output_values,
    _make_multi_output_spec,
    _make_nautilus_scalar_indicator,
    _make_streaming_evaluator,
    _resolve_field_col,
)
lazy from naughty.compiler.tape import (
    _DAY_NS_F,
    BarStateSnapshot,
    CompiledTape,
    UniverseCohortState,
    _compile_tape,
    _compute_universe_candidate_mask,
    _compute_universe_live_mask,
    _unpack_cs_child_slots,
    _write_slot,
)
lazy from naughty.cs import CsExpr, eval_cs_op_2d
lazy from naughty.expr import (
    BarField,
    BarStateExpr,
    BarStateKind,
    BinaryExpr,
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
    WhenExpr,
    resolve_ffill_limit,
)
lazy from naughty.expr.ast import ValueWhenExpr
lazy from naughty.expr.session import _NO_SESSION, SessionRangeFieldExpr, SessionRangeNode
lazy from naughty.strategy import (
    MissingBarPolicy,
    SlotSpec,
    StrategyMode,
    StrategyPlan,
    UniverseSelectExpr,
)
lazy from naughty.ta import (
    MultiOutputRoot,
    OutputFieldExpr,
    RetExpr,
    RetVolExpr,
    RollingOp,
    RollingStatExpr,
    UdfExpr,
)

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


@dataclass(frozen=True, slots=True)
class CooldownFinalState:
    """Final precomputed cooldown executor state for ``on_save`` replay."""

    step_counts: np.ndarray
    last_fired: np.ndarray
    outputs: list[bool]


@dataclass(frozen=True, slots=True)
class SessionRangeFinalState:
    """Final precomputed session-range executor state for ``on_save`` replay."""

    last_session_ids: np.ndarray
    running_high: np.ndarray
    running_low: np.ndarray


@dataclass(frozen=True, slots=True)
class UniverseSelectFinalState:
    """Final precomputed universe-select executor state for ``on_save`` replay."""

    cohort_state: UniverseCohortState
    outputs: np.ndarray


@dataclass(frozen=True, slots=True)
class Stage1UniverseMaskResult:
    """Causal Stage-1 universe membership mask over base-timeframe timestamps."""

    base_ts_ns: np.ndarray
    tradable_symbols: tuple[str, ...]
    mask_2d: np.ndarray


@dataclass(slots=True)
class PrecompFinalSync:
    """Final stateful-slot values captured during precompute for ``on_save`` replay."""

    bar_state: BarStateSnapshot
    hold: dict[int, np.ndarray]
    cooldown: dict[int, CooldownFinalState]
    value_when: dict[int, np.ndarray]
    session_range: dict[int, SessionRangeFinalState]
    udf: dict[int, list[dict[str, Any]]]
    universe_select: dict[int, UniverseSelectFinalState]


@dataclass(slots=True)
class PrecomputedTapeState:
    """Encapsulated Tier-1 precomputed backtest tape arrays, lookups, and barrier schedule."""

    active: bool = False
    base_ts_list: list[int] = field(default_factory=list)
    ts_to_row: dict[int, int] = field(default_factory=dict)
    cursor: int = 0
    row: int = -1
    ohlcv_base: np.ndarray | None = None
    prev_close_base: np.ndarray | None = None
    active_base: np.ndarray | None = None
    ffilled_base: np.ndarray | None = None
    stale_base: np.ndarray | None = None
    any_stale: np.ndarray | None = None
    missing_streak_base: np.ndarray | None = None
    fslots: dict[int, np.ndarray] = field(default_factory=dict)
    flists: dict[int, tuple[list[float], ...]] = field(default_factory=dict)
    blists: dict[int, tuple[list[bool], ...]] = field(default_factory=dict)
    close_lists: tuple[list[float], ...] = ()
    flat_entry_mask: tuple[bytes, ...] = ()
    any_flat_entry: bytes = b""
    watch_cols: list[tuple[list[Any], tuple[list[Any], ...]]] = field(default_factory=list)
    model_base_cols: list[ModelBaseCol] = field(default_factory=list)
    model_aux_has_any: list[bool] = field(default_factory=list)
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

    def read_bool(self, tape: CompiledTape, slot_id: int | None, sym_idx: int) -> bool:
        if slot_id is None:
            return False
        if self.active and self.row >= 0:
            return self.blists[slot_id][sym_idx][self.row]
        return bool(tape.bbuf[slot_id, sym_idx])

    def read_float(self, tape: CompiledTape, slot_id: int | None, sym_idx: int) -> float:
        if slot_id is None:
            return _NAN
        if self.active and self.row >= 0:
            return self.flists[slot_id][sym_idx][self.row]
        return float(tape.fbuf[slot_id, sym_idx])

    def base_step_arrays(
        self, tape: CompiledTape
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(ohlcv_base, active_base, ffilled_base, stale_base)`` for current base step."""
        if self.active and self.row >= 0:
            assert self.ohlcv_base is not None
            assert self.active_base is not None
            assert self.ffilled_base is not None
            assert self.stale_base is not None
            row = self.row
            return (
                self.ohlcv_base[row],
                self.active_base[row],
                self.ffilled_base[row],
                self.stale_base[row],
            )
        base_idx = tape.base_tf_idx
        return (
            tape.ohlcv[base_idx],
            tape.step_active[base_idx],
            tape.bar_is_ffilled[base_idx],
            tape.stale_expired[base_idx],
        )

    def base_missing_streak(self, tape: CompiledTape) -> np.ndarray:
        """Return 1D ``missing_streak`` array for the current base timeframe step."""
        if self.active and self.row >= 0 and self.missing_streak_base is not None:
            return self.missing_streak_base[self.row]
        return tape.missing_streak[tape.base_tf_idx]


@dataclass(slots=True)
class _FlushSchedule:
    feed_data: dict[tuple[int, int], QuantizedOhlcvTuple]
    all_flush_ts: np.ndarray
    n_flush: int
    tf_bmasks: list[np.ndarray]
    expected_arr: np.ndarray
    actual_arr: np.ndarray
    feed_pos_in_flush: dict[tuple[int, int], np.ndarray]
    incomplete_ts: frozenset[int]
    all_strictly_mono: bool
    htf_all_aligned: bool


@dataclass(frozen=True, slots=True)
class _CachedTfFrame:
    ts_grid: np.ndarray
    ohlcv_3d: np.ndarray
    active_2d: np.ndarray
    ffilled_2d: np.ndarray
    stale_2d: np.ndarray
    missing_streak_2d: np.ndarray
    stale_bars_2d: np.ndarray
    active_age_2d: np.ndarray
    listing_age_2d: np.ndarray
    valid_bars_2d: np.ndarray
    base_prev_close_2d: np.ndarray | None
    final_prev_close: np.ndarray
    final_has_init: np.ndarray
    final_active: np.ndarray
    final_streak: np.ndarray
    final_ffilled: np.ndarray
    final_stale: np.ndarray
    final_active_age: np.ndarray
    final_first_valid_ts: np.ndarray
    final_valid_bars: np.ndarray


@dataclass(frozen=True, slots=True)
class _CachedSessionRangeSlot:
    values: np.ndarray
    multi_vals: np.ndarray
    final_state: SessionRangeFinalState


@dataclass(frozen=True, slots=True)
class _CachedStatefulSlot:
    values: np.ndarray
    final_state: Any


@dataclass(frozen=True, slots=True)
class _SlotEvalResult:
    slot_vals: dict[int, np.ndarray]
    hold_final: dict[int, np.ndarray]
    cooldown_final: dict[int, CooldownFinalState]
    value_when_final: dict[int, np.ndarray]
    session_range_final: dict[int, SessionRangeFinalState]
    udf_final: dict[int, list[dict[str, Any]]]
    universe_select_final: dict[int, UniverseSelectFinalState]


@dataclass(slots=True)
class _TfFrameBundle:
    ts_grids: list[np.ndarray]
    ohlcv_3d: list[np.ndarray]
    active_2d: list[np.ndarray]
    ffilled_2d: list[np.ndarray]
    stale_2d: list[np.ndarray]
    missing_streak_2d: list[np.ndarray]
    stale_bars_2d: list[np.ndarray]
    active_age_2d: list[np.ndarray]
    listing_age_2d: list[np.ndarray]
    valid_bars_2d: list[np.ndarray]
    first_valid_ts_1d: list[np.ndarray]
    base_prev_close_2d: np.ndarray | None
    final_prev_close: np.ndarray
    final_has_init: np.ndarray
    final_active: np.ndarray
    final_streak: np.ndarray
    final_ffilled: np.ndarray
    final_stale: np.ndarray
    final_active_age: np.ndarray
    final_first_valid_ts: np.ndarray
    final_valid_bars: np.ndarray


def sorted_ts_union(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Compute sorted unique ``int64`` union, fast-pathing contiguous slices of the longest grid."""
    if not parts:
        return np.empty(0, dtype=np.int64)
    first = parts[0]
    if len(parts) == 1 or all(
        a.shape == first.shape and bool(np.array_equal(a, first)) for a in parts[1:]
    ):
        return np.ascontiguousarray(first, dtype=np.int64)

    longest_idx = 0
    longest_len = int(first.shape[0])
    for i in range(1, len(parts)):
        sz = int(parts[i].shape[0])
        if sz > longest_len:
            longest_len = sz
            longest_idx = i
    base = parts[longest_idx]
    if longest_len == 0:
        return np.empty(0, dtype=np.int64)
    if longest_len > 1 and not bool(np.all(base[1:] > base[:-1])):
        return np.ascontiguousarray(np.unique(np.concatenate(parts)), dtype=np.int64)

    extras: list[np.ndarray] = []
    for i, arr in enumerate(parts):
        if i == longest_idx or arr.size == 0:
            continue
        if arr.shape == base.shape and bool(np.array_equal(arr, base)):
            continue
        i0 = int(np.searchsorted(base, int(arr[0])))
        i1 = i0 + int(arr.shape[0])
        if (
            i1 <= longest_len
            and int(base[i1 - 1]) == int(arr[-1])
            and bool(np.array_equal(base[i0:i1], arr))
        ):
            continue
        extras.append(arr)

    if not extras:
        return np.ascontiguousarray(base, dtype=np.int64)
    return np.ascontiguousarray(np.unique(np.concatenate([base, *extras])), dtype=np.int64)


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

    all_flush_ts = sorted_ts_union(ts_parts)
    n_flush = int(all_flush_ts.shape[0])
    if n_flush == 0:
        return None

    tf_bmasks: list[np.ndarray] = []
    expected_arr = np.zeros(n_flush, dtype=np.int64)
    for sub in sub_tapes:
        tf_ns = sub.tf_ns
        offset = _MONDAY_EPOCH_OFFSET_NS if tf_ns % _WEEK_NS == 0 else 0
        bmask = ((all_flush_ts - offset) % tf_ns) == 0
        tf_bmasks.append(bmask)
        if sub.tf_idx == base_tf_idx:
            expected_arr += len(sub.sym_indices)
        else:
            expected_arr += bmask.astype(np.int64) * len(sub.sym_indices)

    actual_arr = np.zeros(n_flush, dtype=np.int64)
    total_arr = np.zeros(n_flush, dtype=np.int64)
    feed_pos_in_flush: dict[tuple[int, int], np.ndarray] = {}
    for (tf_i, sym_i), entry in feed_data.items():
        fts = entry[0]
        if fts.shape == all_flush_ts.shape and bool(np.array_equal(fts, all_flush_ts)):
            pos = np.arange(n_flush, dtype=np.intp)
        else:
            pos = np.searchsorted(all_flush_ts, fts)
        feed_pos_in_flush[(tf_i, sym_i)] = pos
        total_arr[pos] += 1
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
    htf_all_aligned = bool(np.array_equal(total_arr, actual_arr))
    return _FlushSchedule(
        feed_data=feed_data,
        all_flush_ts=all_flush_ts,
        n_flush=n_flush,
        tf_bmasks=tf_bmasks,
        expected_arr=expected_arr,
        actual_arr=actual_arr,
        feed_pos_in_flush=feed_pos_in_flush,
        incomplete_ts=incomplete_ts,
        all_strictly_mono=all_strictly_mono,
        htf_all_aligned=htf_all_aligned,
    )


def _build_tf_ohlcv_frames(
    tape: CompiledTape,
    schedule: _FlushSchedule,
    *,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    cse_cache: dict[Any, Any] | None,
    needed_bar_fields: frozenset[str] | None = None,
    needed_bar_states: frozenset[BarStateKind] | None = None,
    need_valid_bars: bool = True,
    compute_finals: bool = True,
) -> _TfFrameBundle:
    sub_tapes = tape.sub_tapes
    base_tf_idx = tape.base_tf_idx
    num_tfs = len(sub_tapes)
    num_all_syms = len(tape.all_symbols)
    num_cols = tape.ohlcv.shape[2]
    aux_name_to_col = tape.aux_name_to_col

    need_o = needed_bar_fields is None or "open" in needed_bar_fields
    need_h = needed_bar_fields is None or "high" in needed_bar_fields
    need_l = needed_bar_fields is None or "low" in needed_bar_fields
    need_v = needed_bar_fields is None or "volume" in needed_bar_fields
    need_stale_bars = needed_bar_states is None or BarStateKind.STALE_BARS in needed_bar_states
    need_active_age = needed_bar_states is None or BarStateKind.ACTIVE_AGE in needed_bar_states
    need_listing_age = needed_bar_states is None or BarStateKind.LISTING_AGE in needed_bar_states
    empty_f2d = np.empty((0, 0), dtype=np.float64)
    empty_i2d = np.empty((0, 0), dtype=np.int64)

    tf_ts_grids: list[np.ndarray] = []
    tf_ohlcv_3d: list[np.ndarray] = []
    tf_active_2d: list[np.ndarray] = []
    tf_ffilled_2d: list[np.ndarray] = []
    tf_stale_2d: list[np.ndarray] = []
    tf_missing_streak_2d: list[np.ndarray] = []
    tf_stale_bars_2d: list[np.ndarray] = []
    tf_active_age_2d: list[np.ndarray] = []
    tf_listing_age_2d: list[np.ndarray] = []
    tf_valid_bars_2d: list[np.ndarray] = []
    tf_first_valid_ts_1d: list[np.ndarray] = []
    base_prev_close_2d: np.ndarray | None = None

    final_prev_close = np.full((num_tfs, num_all_syms), _NAN, dtype=np.float64)
    final_has_init = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    final_active = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    final_streak = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    final_ffilled = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    final_stale = np.zeros((num_tfs, num_all_syms), dtype=np.bool_)
    final_active_age = np.zeros((num_tfs, num_all_syms), dtype=np.int64)
    final_first_valid_ts = np.full((num_tfs, num_all_syms), -1, dtype=np.int64)
    final_valid_bars = np.zeros((num_tfs, num_all_syms), dtype=np.int64)

    is_skip = missing_bar == "skip"
    all_flush_ts = schedule.all_flush_ts
    n_flush = schedule.n_flush
    flush_sig = (n_flush, int(all_flush_ts[0]), int(all_flush_ts[-1]))

    for sub in sub_tapes:
        tf_i = sub.tf_idx
        is_base = tf_i == base_tf_idx
        need_streak_2d = is_base or compute_finals
        need_vb_tf = (is_base and need_valid_bars) or compute_finals
        frame_flags = (
            need_o,
            need_h,
            need_l,
            need_v,
            need_stale_bars,
            need_active_age,
            need_listing_age,
            need_vb_tf,
            compute_finals,
        )
        frame_key = (
            "__frame__",
            sub.timeframe,
            sub.sym_indices,
            tape.all_symbols,
            tape.aux_names,
            missing_bar,
            ffill_limit,
            flush_sig,
            is_base,
            frame_flags,
        )
        cached_frame: _CachedTfFrame | None = (
            cse_cache.get(frame_key) if cse_cache is not None else None
        )
        if cached_frame is not None:
            frame = cached_frame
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

            all_steps = bool(np.all(step_mask))
            tf_step_ts = (
                all_flush_ts
                if all_steps
                else np.ascontiguousarray(all_flush_ts[step_mask], dtype=np.int64)
            )
            t_tf = int(tf_step_ts.shape[0])

            # Allocate in (col, sym, t) / (sym, t) order so per-symbol scatters are unit-stride
            ohlcv_cst = np.full((num_cols, num_all_syms, t_tf), _NAN, dtype=np.float64)
            active_st = np.zeros((num_all_syms, t_tf), dtype=np.bool_)
            ffilled_st = np.zeros((num_all_syms, t_tf), dtype=np.bool_)
            stale_st = np.zeros((num_all_syms, t_tf), dtype=np.bool_)
            streak_st = (
                np.zeros((num_all_syms, t_tf), dtype=np.int64) if need_streak_2d else empty_i2d
            )
            stale_bars_st = (
                np.full((num_all_syms, t_tf), _NAN, dtype=np.float64)
                if need_stale_bars
                else empty_f2d
            )
            active_age_st = (
                np.zeros((num_all_syms, t_tf), dtype=np.float64) if need_active_age else empty_f2d
            )
            listing_age_st = (
                np.full((num_all_syms, t_tf), _NAN, dtype=np.float64)
                if need_listing_age
                else empty_f2d
            )
            valid_bars_st = (
                np.zeros((num_all_syms, t_tf), dtype=np.int64) if need_vb_tf else empty_i2d
            )
            prev_c_st: np.ndarray | None = None

            f_pc = np.full(num_all_syms, _NAN, dtype=np.float64)
            f_hi = np.zeros(num_all_syms, dtype=np.bool_)
            f_st = np.zeros(num_all_syms, dtype=np.int64)
            f_se = np.zeros(num_all_syms, dtype=np.bool_)
            f_age = np.zeros(num_all_syms, dtype=np.int64)
            f_fv = np.full(num_all_syms, -1, dtype=np.int64)
            f_vb = np.zeros(num_all_syms, dtype=np.int64)

            row_idx_arr = np.arange(t_tf, dtype=np.int64)
            seq_1_arr = row_idx_arr + 1
            seq_1_f64 = seq_1_arr.astype(np.float64) if need_active_age else empty_f2d
            fin_step_buf = np.zeros(t_tf, dtype=np.bool_)
            has_bar_buf = np.zeros(t_tf, dtype=np.bool_)

            for sym_i in sub.sym_indices:
                entry = schedule.feed_data.get((tf_i, sym_i))
                if entry is None:
                    continue
                fts, fo, fh, fl, fc, fv_arr, faux = entry
                if fts.shape == tf_step_ts.shape and (
                    (all_steps and fts is all_flush_ts) or bool(np.array_equal(fts, tf_step_ts))
                ):
                    if need_o:
                        ohlcv_cst[0, sym_i] = fo
                    if need_h:
                        ohlcv_cst[1, sym_i] = fh
                    if need_l:
                        ohlcv_cst[2, sym_i] = fl
                    ohlcv_cst[3, sym_i] = fc
                    if need_v:
                        ohlcv_cst[4, sym_i] = fv_arr
                    if aux_name_to_col and faux:
                        for sname, arr in faux.items():
                            col_i = aux_name_to_col.get(sname)
                            if col_i is not None:
                                ohlcv_cst[col_i, sym_i] = arr
                    active_st[sym_i] = True
                    fin_mask = np.isfinite(fc)
                    if bool(np.all(fin_mask)):
                        if need_stale_bars:
                            stale_bars_st[sym_i] = 0.0
                        if need_active_age:
                            active_age_st[sym_i] = seq_1_f64
                        if need_vb_tf:
                            valid_bars_st[sym_i] = seq_1_arr
                        if t_tf > 0:
                            fv0 = int(tf_step_ts[0])
                            f_fv[sym_i] = fv0
                            if need_listing_age:
                                listing_age_st[sym_i] = (tf_step_ts - np.int64(fv0)).astype(
                                    np.float64
                                ) / _DAY_NS_F
                            if compute_finals:
                                f_vb[sym_i] = t_tf
                                f_pc[sym_i] = float(fc[-1])
                                f_hi[sym_i] = True
                                f_age[sym_i] = t_tf
                    else:
                        if need_stale_bars:
                            stale_bars_st[sym_i] = np.where(fin_mask, 0.0, _NAN)
                        if need_vb_tf:
                            valid_bars_st[sym_i] = np.cumsum(fin_mask, dtype=np.int64)
                        if need_active_age or compute_finals:
                            reset_idx = np.where(~fin_mask, row_idx_arr, -1)
                            np.maximum.accumulate(reset_idx, out=reset_idx)
                            age_i64 = row_idx_arr - reset_idx
                            if need_active_age:
                                active_age_st[sym_i] = age_i64.astype(np.float64)
                            if compute_finals and t_tf > 0:
                                f_age[sym_i] = int(age_i64[-1])
                        fin_c = np.flatnonzero(fin_mask)
                        if fin_c.size > 0:
                            t0 = int(fin_c[0])
                            fv0 = int(tf_step_ts[t0])
                            f_fv[sym_i] = fv0
                            if need_listing_age:
                                listing_age_st[sym_i, t0:] = (
                                    tf_step_ts[t0:] - np.int64(fv0)
                                ).astype(np.float64) / _DAY_NS_F
                            if compute_finals:
                                f_vb[sym_i] = int(fin_c.size)
                                f_pc[sym_i] = float(fc[int(fin_c[-1])])
                                f_hi[sym_i] = True
                    continue

                if is_base and compute_finals and prev_c_st is None:
                    prev_c_st = np.full((num_all_syms, t_tf), _NAN, dtype=np.float64)

                pos_tf = (
                    schedule.feed_pos_in_flush[(tf_i, sym_i)]
                    if all_steps
                    else np.searchsorted(tf_step_ts, fts)
                )
                if pos_tf.size > 1 and not bool(np.all(pos_tf[1:] > pos_tf[:-1])):
                    keep = np.empty(pos_tf.size, dtype=np.bool_)
                    keep[:-1] = pos_tf[:-1] != pos_tf[1:]
                    keep[-1] = True
                    pos_tf = pos_tf[keep]
                    fo = fo[keep]
                    fh = fh[keep]
                    fl = fl[keep]
                    fc = fc[keep]
                    fv_arr = fv_arr[keep]
                    faux = {k: v[keep] for k, v in faux.items()} if faux else faux

                if need_o:
                    ohlcv_cst[0, sym_i, pos_tf] = fo
                if need_h:
                    ohlcv_cst[1, sym_i, pos_tf] = fh
                if need_l:
                    ohlcv_cst[2, sym_i, pos_tf] = fl
                ohlcv_cst[3, sym_i, pos_tf] = fc
                if need_v:
                    ohlcv_cst[4, sym_i, pos_tf] = fv_arr
                if aux_name_to_col and faux:
                    for sname, col_i in aux_name_to_col.items():
                        if sname in faux:
                            ohlcv_cst[col_i, sym_i, pos_tf] = faux[sname]
                active_st[sym_i, pos_tf] = True

                fin_bar_idx = np.flatnonzero(np.isfinite(fc))
                if fin_bar_idx.size == 0:
                    continue

                valid_pos = pos_tf[fin_bar_idx]
                t0 = int(valid_pos[0])
                fv0 = int(tf_step_ts[t0])
                f_fv[sym_i] = fv0
                n_tail = t_tf - t0
                tail_idx = row_idx_arr[:n_tail]

                if need_stale_bars:
                    stale_bars_st[sym_i, valid_pos] = 0.0
                if need_vb_tf or need_active_age or compute_finals:
                    fin_step_buf[t0:] = False
                    fin_step_buf[valid_pos] = True
                    if need_vb_tf:
                        np.cumsum(fin_step_buf[t0:], dtype=np.int64, out=valid_bars_st[sym_i, t0:])
                if need_listing_age:
                    listing_age_st[sym_i, t0:] = (tf_step_ts[t0:] - np.int64(fv0)).astype(
                        np.float64
                    ) / _DAY_NS_F

                fin_src_tail = np.full(n_tail, -1, dtype=np.int64)
                fin_src_tail[valid_pos - t0] = fin_bar_idx
                np.maximum.accumulate(fin_src_tail, out=fin_src_tail)
                p_close_tail = fc[fin_src_tail]
                if prev_c_st is not None:
                    prev_c_st[sym_i, t0:] = p_close_tail

                has_bar_tail = has_bar_buf[:n_tail]
                has_bar_tail.fill(False)
                has_bar_tail[pos_tf[pos_tf >= t0] - t0] = True
                last_bar_tail = np.where(has_bar_tail, tail_idx, -1)
                np.maximum.accumulate(last_bar_tail, out=last_bar_tail)
                streak_tail = tail_idx - last_bar_tail
                if need_streak_2d:
                    streak_st[sym_i, t0:] = streak_tail

                miss_tail = ~has_bar_tail
                if is_skip:
                    ff_tail = np.zeros(n_tail, dtype=np.bool_)
                elif ffill_limit is not None:
                    stale_tail = miss_tail & (streak_tail > ffill_limit)
                    if bool(np.any(stale_tail)):
                        stale_st[sym_i, t0:][stale_tail] = True
                    ff_tail = miss_tail & (streak_tail <= ffill_limit)
                else:
                    ff_tail = miss_tail

                if not is_skip and bool(np.any(ff_tail)):
                    ff_rows = np.flatnonzero(ff_tail) + t0
                    ff_px = p_close_tail[ff_tail]
                    if need_o:
                        ohlcv_cst[0, sym_i, ff_rows] = ff_px
                    if need_h:
                        ohlcv_cst[1, sym_i, ff_rows] = ff_px
                    if need_l:
                        ohlcv_cst[2, sym_i, ff_rows] = ff_px
                    ohlcv_cst[3, sym_i, ff_rows] = ff_px
                    if need_v:
                        ohlcv_cst[4, sym_i, ff_rows] = 0.0
                    active_st[sym_i, ff_rows] = True
                    ffilled_st[sym_i, ff_rows] = True
                    if need_stale_bars:
                        stale_bars_st[sym_i, ff_rows] = streak_tail[ff_tail].astype(np.float64)

                if need_active_age or compute_finals:
                    age_inc_tail = fin_step_buf[t0:] | ff_tail
                    reset_tail = np.where(~age_inc_tail, tail_idx, -1)
                    np.maximum.accumulate(reset_tail, out=reset_tail)
                    age_tail_i64 = tail_idx - reset_tail
                    if need_active_age:
                        active_age_st[sym_i, t0:] = age_tail_i64.astype(np.float64)
                    if compute_finals:
                        f_age[sym_i] = int(age_tail_i64[-1])

                if compute_finals:
                    f_pc[sym_i] = float(p_close_tail[-1])
                    f_hi[sym_i] = True
                    f_st[sym_i] = int(streak_tail[-1])
                    f_vb[sym_i] = int(valid_pos.size)
                    f_se[sym_i] = bool(stale_st[sym_i, t_tf - 1])

            f_act = (
                active_st[:, -1].copy()
                if (compute_finals and t_tf > 0)
                else np.zeros(num_all_syms, dtype=np.bool_)
            )
            f_ff = (
                ffilled_st[:, -1].copy()
                if (compute_finals and t_tf > 0)
                else np.zeros(num_all_syms, dtype=np.bool_)
            )

            if prev_c_st is not None:
                for sym_i in sub.sym_indices:
                    if bool(np.all(active_st[sym_i])) and not bool(np.any(ffilled_st[sym_i])):
                        c_row = ohlcv_cst[3, sym_i]
                        fin_row = np.isfinite(c_row)
                        if bool(np.all(fin_row)):
                            prev_c_st[sym_i] = c_row
                        else:
                            fin_idx = np.flatnonzero(fin_row)
                            if fin_idx.size > 0:
                                t0_c = int(fin_idx[0])
                                n_t = t_tf - t0_c
                                src_idx = np.full(n_t, -1, dtype=np.int64)
                                src_idx[fin_idx - t0_c] = fin_idx
                                np.maximum.accumulate(src_idx, out=src_idx)
                                prev_c_st[sym_i, t0_c:] = c_row[src_idx]

            frame = _CachedTfFrame(
                ts_grid=tf_step_ts,
                ohlcv_3d=ohlcv_cst.transpose(2, 1, 0),
                active_2d=active_st.T,
                ffilled_2d=ffilled_st.T,
                stale_2d=stale_st.T,
                missing_streak_2d=streak_st.T if need_streak_2d else empty_i2d,
                stale_bars_2d=stale_bars_st.T if need_stale_bars else empty_f2d,
                active_age_2d=active_age_st.T if need_active_age else empty_f2d,
                listing_age_2d=listing_age_st.T if need_listing_age else empty_f2d,
                valid_bars_2d=valid_bars_st.T if need_vb_tf else empty_i2d,
                base_prev_close_2d=prev_c_st.T if prev_c_st is not None else None,
                final_prev_close=f_pc,
                final_has_init=f_hi,
                final_active=f_act,
                final_streak=f_st,
                final_ffilled=f_ff,
                final_stale=f_se,
                final_active_age=f_age,
                final_first_valid_ts=f_fv,
                final_valid_bars=f_vb,
            )
            if cse_cache is not None:
                cse_cache[frame_key] = frame

        tf_ts_grids.append(frame.ts_grid)
        tf_ohlcv_3d.append(frame.ohlcv_3d)
        tf_active_2d.append(frame.active_2d)
        tf_ffilled_2d.append(frame.ffilled_2d)
        tf_stale_2d.append(frame.stale_2d)
        tf_missing_streak_2d.append(frame.missing_streak_2d)
        tf_stale_bars_2d.append(frame.stale_bars_2d)
        tf_active_age_2d.append(frame.active_age_2d)
        tf_listing_age_2d.append(frame.listing_age_2d)
        tf_valid_bars_2d.append(frame.valid_bars_2d)
        tf_first_valid_ts_1d.append(frame.final_first_valid_ts)
        if is_base:
            base_prev_close_2d = frame.base_prev_close_2d
        if compute_finals:
            final_prev_close[tf_i] = frame.final_prev_close
            final_has_init[tf_i] = frame.final_has_init
            final_active[tf_i] = frame.final_active
            final_streak[tf_i] = frame.final_streak
            final_ffilled[tf_i] = frame.final_ffilled
            final_stale[tf_i] = frame.final_stale
            final_active_age[tf_i] = frame.final_active_age
            final_first_valid_ts[tf_i] = frame.final_first_valid_ts
            final_valid_bars[tf_i] = frame.final_valid_bars

    return _TfFrameBundle(
        ts_grids=tf_ts_grids,
        ohlcv_3d=tf_ohlcv_3d,
        active_2d=tf_active_2d,
        ffilled_2d=tf_ffilled_2d,
        stale_2d=tf_stale_2d,
        missing_streak_2d=tf_missing_streak_2d,
        stale_bars_2d=tf_stale_bars_2d,
        active_age_2d=tf_active_age_2d,
        listing_age_2d=tf_listing_age_2d,
        valid_bars_2d=tf_valid_bars_2d,
        first_valid_ts_1d=tf_first_valid_ts_1d,
        base_prev_close_2d=base_prev_close_2d,
        final_prev_close=final_prev_close,
        final_has_init=final_has_init,
        final_active=final_active,
        final_streak=final_streak,
        final_ffilled=final_ffilled,
        final_stale=final_stale,
        final_active_age=final_active_age,
        final_first_valid_ts=final_first_valid_ts,
        final_valid_bars=final_valid_bars,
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


def _lane_time_iter(
    in_arrs: list[np.ndarray], idx: int, l_act: np.ndarray, all_act: bool
) -> tuple[Any, list[list[float]]]:
    """Return ``(time_indices, per_input_lists)`` compacted to active steps for one lane."""
    if all_act:
        return range(in_arrs[0].shape[0]), [a[:, idx].tolist() for a in in_arrs]
    act_rows = np.flatnonzero(l_act[:, idx])
    return act_rows.tolist(), [a[act_rows, idx].tolist() for a in in_arrs]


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
        ts, cols = _lane_time_iter(in_arrs, idx, l_act, all_act)
        if n_in == 1:
            for t, v0 in zip(ts, cols[0], strict=True):
                if _isfinite(v0):
                    upd(v0)
                    if ind.initialized:
                        out_l[t] = float(ind.value)
        else:
            for t, vals in zip(ts, zip(*cols, strict=True), strict=True):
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
    mkind, n_f, min_v, factory = _make_multi_output_spec(expr)
    m_arr = np.full((n_f, t_tf, lanes), _NAN, dtype=np.float64)
    n_in = len(in_arrs)
    for idx in range(lanes):
        ind_m: Any = factory()
        upd = ind_m.update_raw
        outs = [[_NAN] * t_tf for _ in range(n_f)]
        ts, cols = _lane_time_iter(in_arrs, idx, l_act, all_act)
        vc = 0
        if n_in == 1:
            for t, v0 in zip(ts, cols[0], strict=True):
                if not _isfinite(v0):
                    continue
                upd(v0)
                vc += 1
                if vc >= min_v and ind_m.initialized:
                    for f_i, val in enumerate(_extract_multi_output_values(mkind, ind_m)):
                        outs[f_i][t] = val
        else:
            for t, vals in zip(ts, zip(*cols, strict=True), strict=True):
                if not all(_isfinite(v) for v in vals):
                    continue
                upd(*vals)
                vc += 1
                if vc >= min_v and ind_m.initialized:
                    for f_i, val in enumerate(_extract_multi_output_values(mkind, ind_m)):
                        outs[f_i][t] = val
        for f_i in range(n_f):
            m_arr[f_i, :, idx] = outs[f_i]
    return m_arr


def _partition_median_1d(arr_1d: np.ndarray, win: int) -> np.ndarray:
    """Compute exact rolling median over a compacted 1D finite array via ``np.partition``."""
    mid = win >> 1
    sw = sliding_window_view(arr_1d, win)
    if win & 1:
        return np.partition(sw, mid, axis=1)[:, mid]
    part = np.partition(sw, (mid - 1, mid), axis=1)
    return 0.5 * (part[:, mid - 1] + part[:, mid])


def _eval_rolling_median_vectorized(
    v2d: np.ndarray,
    l_act: np.ndarray,
    all_act: bool,
    win: int,
    res_arr: np.ndarray,
) -> None:
    """Vectorized ``RollingOp.MEDIAN`` over active finite rows (0-ULP parity with streaming)."""
    t_tf, lanes = v2d.shape
    if t_tf < win or lanes == 0:
        return
    if all_act and _isfinite(float(v2d.sum())):
        mid = win >> 1
        odd_win = bool(win & 1)
        n_win = t_tf - win + 1
        if n_win * lanes * win <= 4_000_000:
            sw = sliding_window_view(v2d, win, axis=0)
            if odd_win:
                res_arr[win - 1 :] = np.partition(sw, mid, axis=2)[:, :, mid]
            else:
                part = np.partition(sw, (mid - 1, mid), axis=2)
                res_arr[win - 1 :] = 0.5 * (part[:, :, mid - 1] + part[:, :, mid])
            return
        for lane_i in range(lanes):
            res_arr[win - 1 :, lane_i] = _partition_median_1d(v2d[:, lane_i], win)
        return

    for lane_i in range(lanes):
        col_1d = v2d[:, lane_i]
        mask = np.isfinite(col_1d) if all_act else (l_act[:, lane_i] & np.isfinite(col_1d))
        valid_rows = np.flatnonzero(mask)
        if valid_rows.size < win:
            continue
        res_arr[valid_rows[win - 1 :], lane_i] = _partition_median_1d(col_1d[valid_rows], win)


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
        if w_rs > _MAX_VEC_WINDOW:
            return False
        if t_tf < w_rs:
            return True
        if expr.op is RollingOp.MEDIAN:
            _eval_rolling_median_vectorized(
                v2d, np.empty((0, 0), dtype=np.bool_), True, w_rs, res_arr
            )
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

    if n_in == 1 and t_tf > 0:
        if all_act and _try_eval_rolling_vectorized(expr, in_arrs[0], t_tf, res_arr):
            return res_arr, udf_lane_states
        if (
            isinstance(expr, RollingStatExpr)
            and expr.op is RollingOp.MEDIAN
            and expr.window <= _MAX_VEC_WINDOW
        ):
            _eval_rolling_median_vectorized(in_arrs[0], l_act, all_act, expr.window, res_arr)
            return res_arr, udf_lane_states

    for idx in range(lanes):
        ev: Any = _make_streaming_evaluator(expr)
        ev_upd = ev.update
        out_l = [_NAN] * t_tf
        ts, cols = _lane_time_iter(in_arrs, idx, l_act, all_act)
        if n_in == 1:
            for t, v0 in zip(ts, cols[0], strict=True):
                out_l[t] = ev_upd(v0)
        else:
            for t, vals in zip(ts, zip(*cols, strict=True), strict=True):
                out_l[t] = ev_upd(*vals)
        res_arr[:, idx] = out_l
        if is_udf:
            udf_lane_states.append(ev.save_state())
    return res_arr, udf_lane_states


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
        act_l = None if all_act else l_act[:, idx].tolist()
        out_l = [False] * t_tf
        latch = False
        for t in range(t_tf):
            if act_l is None or act_l[t]:
                en, ex = en_l[t], ex_l[t]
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
) -> tuple[np.ndarray, CooldownFinalState]:
    cd_bars = expr.bars
    res_arr = np.zeros((t_tf, lanes), dtype=np.bool_)
    final_sc = np.zeros(lanes, dtype=np.int64)
    final_lf = np.full(lanes, _COOLDOWN_NEVER_FIRED, dtype=np.int64)
    final_out: list[bool] = [False] * lanes
    all_ts = range(t_tf)
    for idx in range(lanes):
        src_l = src_arr[:, idx].tolist()
        out_l = [False] * t_tf
        sc = 0
        lf = _COOLDOWN_NEVER_FIRED
        for t in all_ts if all_act else np.flatnonzero(l_act[:, idx]).tolist():
            if src_l[t] and (lf < 0 or (sc - lf) >= cd_bars):
                lf = sc
                out_l[t] = True
            sc += 1
        res_arr[:, idx] = out_l
        final_sc[idx] = sc
        final_lf[idx] = lf
        final_out[idx] = out_l[-1] if t_tf > 0 else False
    return res_arr, CooldownFinalState(step_counts=final_sc, last_fired=final_lf, outputs=final_out)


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
) -> tuple[np.ndarray, SessionRangeFinalState]:
    m_arr = np.full((4, t_tf, lanes), _NAN, dtype=np.float64)
    final_sids = np.full(lanes, _NO_SESSION, dtype=np.int64)
    final_high = np.full(lanes, _NAN, dtype=np.float64)
    final_low = np.full(lanes, _NAN, dtype=np.float64)
    if t_tf == 0:
        return m_arr, SessionRangeFinalState(
            last_session_ids=final_sids, running_high=final_high, running_low=final_low
        )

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
    return m_arr, SessionRangeFinalState(
        last_session_ids=final_sids, running_high=final_high, running_low=final_low
    )


def _eval_universe_select_batch(
    expr: UniverseSelectExpr,
    *,
    plan: StrategyPlan,
    tape: CompiledTape,
    frames: _TfFrameBundle,
    tf_name_to_idx: dict[str, int],
    ts_tf: np.ndarray,
    t_tf: int,
    num_tradable: int,
    where_arr: np.ndarray | None,
    by_arr: np.ndarray | None,
) -> tuple[np.ndarray, UniverseSelectFinalState]:
    """Evaluate ``UniverseSelectExpr`` across ``(t_tf, num_tradable)`` matching streaming 0-ULP."""
    res_arr = np.zeros((t_tf, num_tradable), dtype=np.bool_)
    empty_last = np.zeros(num_tradable, dtype=np.bool_)
    if t_tf == 0 or num_tradable <= 0:
        return res_arr, UniverseSelectFinalState(
            cohort_state=UniverseCohortState(),
            outputs=empty_last,
        )

    assert plan.base_timeframe is not None and plan.tradable_symbols is not None
    base_tf = plan.base_timeframe
    base_tf_idx = tape.base_tf_idx
    u_spec = expr.spec
    trad_syms = plan.tradable_symbols
    excl_set = frozenset(u_spec.exclude)
    excl_mask = np.asarray([s in excl_set for s in trad_syms], dtype=np.bool_)
    max_sb = resolve_ffill_limit(u_spec.max_stale, base_tf)

    active_base = frames.active_2d[base_tf_idx][:, :num_tradable]
    ffilled_base = frames.ffilled_2d[base_tf_idx][:, :num_tradable]
    stale_base = frames.stale_2d[base_tf_idx][:, :num_tradable]
    streak_base = frames.missing_streak_2d[base_tf_idx][:, :num_tradable]
    live_2d = _compute_universe_live_mask(active_base, stale_base, streak_base, max_sb)

    override = tape.stage1_override_box[0]
    if override is not None:
        if override.sorted_ts.size > 0:
            ov_idx = np.searchsorted(override.sorted_ts, ts_tf, side="right") - 1
            valid_ov = ov_idx >= 0
            if bool(np.any(valid_ov)):
                res_arr[valid_ov] = (
                    override.masks_2d[ov_idx[valid_ov], :num_tradable]
                    & live_2d[valid_ov]
                    & (~excl_mask[None, :])
                )
        return res_arr, UniverseSelectFinalState(
            cohort_state=UniverseCohortState(),
            outputs=res_arr[-1].copy(),
        )

    every_ns = (
        None if u_spec.every is None or u_spec.every == "base" else u_spec.resolve_every_ns(base_tf)
    )
    anchor_ns = u_spec.resolve_anchor_ns(every_ns) if every_ns is not None else 0
    by_htf_indices = tuple(tf_name_to_idx[tf] for tf in expr.by_timeframes if tf != base_tf)

    htf_fresh_masks: list[np.ndarray] = []
    for htf_i in by_htf_indices:
        htf_ts = frames.ts_grids[htf_i]
        htf_ok = np.zeros((t_tf, num_tradable), dtype=np.bool_)
        if htf_ts.size > 0:
            idx_map = np.searchsorted(htf_ts, ts_tf, side="right") - 1
            valid_h = idx_map >= 0
            if bool(np.any(valid_h)):
                rows_h = idx_map[valid_h]
                htf_ok[valid_h] = frames.active_2d[htf_i][rows_h, :num_tradable] & (
                    ~frames.ffilled_2d[htf_i][rows_h, :num_tradable]
                )
        htf_fresh_masks.append(htf_ok)

    age_spec = u_spec.min_age_spec
    vbs_base = (
        frames.valid_bars_2d[base_tf_idx][:, :num_tradable]
        if age_spec is not None
        else np.empty((0, 0), dtype=np.int64)
    )
    fv_1d = frames.first_valid_ts_1d[base_tf_idx][:num_tradable]
    cand_2d = _compute_universe_candidate_mask(
        active_base=active_base,
        ffilled_base=ffilled_base,
        stale_base=stale_base,
        live_base=live_2d,
        excluded_mask=excl_mask,
        htf_fresh_masks=htf_fresh_masks,
        min_age_spec=age_spec,
        valid_bars_base=vbs_base,
        first_valid_ts_base=fv_1d,
        ts_ns=ts_tf,
        where_vals=where_arr,
        by_vals=by_arr,
    )

    eff_min = u_spec.min_size if u_spec.min_size is not None else 1
    is_ranked = u_spec.is_ranked
    is_top = u_spec.top is not None
    k_val = u_spec.top if u_spec.top is not None else (u_spec.bottom or 0)
    buf_val = u_spec.buffer

    state = UniverseCohortState()
    latched_mask_1d = np.zeros(num_tradable, dtype=np.bool_)
    ts_list = ts_tf.tolist()

    for t in range(t_tf):
        ts_ev = ts_list[t]
        bucket_id = (ts_ev - anchor_ns) // every_ns if every_ns is not None else None
        if state.should_reconstitute(every_ns, bucket_id):
            prev_cohort = state.cohort
            eligible = np.flatnonzero(cand_2d[t]).tolist()
            state.apply_reconstitution(
                eligible,
                eff_min_size=eff_min,
                is_ranked=is_ranked,
                by_vals=by_arr[t] if by_arr is not None else None,
                tradable_symbols=trad_syms,
                is_top=is_top,
                k=k_val,
                buffer=buf_val,
                every_ns=every_ns,
                bucket_id=bucket_id,
            )
            if state.cohort is not prev_cohort and state.cohort != prev_cohort:
                latched_mask_1d.fill(False)
                for idx_i in state.cohort:
                    latched_mask_1d[idx_i] = True

        if state.is_active:
            res_arr[t] = latched_mask_1d & live_2d[t]

    return res_arr, UniverseSelectFinalState(
        cohort_state=state,
        outputs=res_arr[-1].copy(),
    )


def _eval_all_slots(
    plan: StrategyPlan,
    tape: CompiledTape,
    frames: _TfFrameBundle,
    *,
    flush_sig: tuple[int, int, int],
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    cse_cache: dict[Any, Any] | None,
) -> _SlotEvalResult:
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
    cooldown_final: dict[int, CooldownFinalState] = {}
    value_when_final: dict[int, np.ndarray] = {}
    session_range_final: dict[int, SessionRangeFinalState] = {}
    udf_final: dict[int, list[dict[str, Any]]] = {}
    universe_select_final: dict[int, UniverseSelectFinalState] = {}

    uni_where_slot = plan.universe_where_slot
    uni_spec_cse = plan.universe_spec.cse_key()
    override_sig = id(tape.raw_stage1_override) if tape.raw_stage1_override is not None else None
    stage2_u_key: Any = (uni_spec_cse, override_sig) if override_sig is not None else uni_spec_cse
    cse_side_tables: tuple[tuple[type, dict[int, Any]], ...] = (
        (MultiOutputRoot, multi_slot_vals),
        (HoldExpr, hold_final),
        (CooldownExpr, cooldown_final),
        (ValueWhenExpr, value_when_final),
        (UdfExpr, udf_final),
        (UniverseSelectExpr, universe_select_final),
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
            if isinstance(expr, BarField | StreamField | BarStateExpr):
                if isinstance(expr, BarStateExpr):
                    if expr.kind is BarStateKind.STALE_BARS:
                        src_2d = frames.stale_bars_2d[tf_i]
                    elif expr.kind is BarStateKind.LISTING_AGE:
                        src_2d = frames.listing_age_2d[tf_i]
                    else:
                        src_2d = frames.active_age_2d[tf_i]
                else:
                    src_2d = ohlcv_tf[:, :, _resolve_field_col(expr, aux_name_to_col)]
                if expr.symbol is not None:
                    si = sym_to_idx[expr.symbol]
                    slot_vals[sid] = src_2d[:, si : si + 1]
                else:
                    slot_vals[sid] = src_2d[:, :num_tradable]
                continue
            if isinstance(expr, OutputFieldExpr | SessionRangeFieldExpr):
                f_idx = expr.root.output_fields().index(expr.field_name)
                slot_vals[sid] = multi_slot_vals[slot.child_slots[0]][f_idx]
                continue

            s_cache_key: Any = None
            side_tbl = next((tbl for cls, tbl in cse_side_tables if isinstance(expr, cls)), None)
            if cse_cache is not None:
                if isinstance(expr, UniverseSelectExpr):
                    u_key: Any = stage2_u_key
                elif expr.has_cs_node():
                    if slot.uni_mask_slot == uni_where_slot and slot.uni_mask_slot is not None:
                        u_key = stage2_u_key
                    elif slot.uni_mask_slot is not None:
                        u_key = (
                            "__stage1_where__",
                            plan.slots[slot.uni_mask_slot].expr.cse_key(),
                        )
                    else:
                        u_key = None
                else:
                    u_key = None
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
                    if isinstance(hit, _CachedSessionRangeSlot):
                        slot_vals[sid] = hit.values
                        multi_slot_vals[sid] = hit.multi_vals
                        session_range_final[sid] = hit.final_state
                    elif isinstance(hit, _CachedStatefulSlot) and side_tbl is not None:
                        slot_vals[sid] = hit.values
                        side_tbl[sid] = hit.final_state
                    else:
                        slot_vals[sid] = hit
                    continue

            res_arr = _eval_single_slot(
                slot,
                plan=plan,
                tape=tape,
                tf_name_to_idx=tf_name_to_idx,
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
                universe_select_final=universe_select_final,
                sym_to_idx=sym_to_idx,
                sym_idx=sym_idx,
                lanes=lanes,
                num_tradable=num_tradable,
                width=width,
            )
            slot_vals[sid] = res_arr
            if cse_cache is not None and s_cache_key is not None:
                if isinstance(expr, SessionRangeNode):
                    cse_cache[s_cache_key] = _CachedSessionRangeSlot(
                        values=res_arr,
                        multi_vals=multi_slot_vals[sid],
                        final_state=session_range_final[sid],
                    )
                elif side_tbl is not None:
                    cse_cache[s_cache_key] = _CachedStatefulSlot(
                        values=res_arr,
                        final_state=side_tbl[sid],
                    )
                else:
                    cse_cache[s_cache_key] = res_arr

    return _SlotEvalResult(
        slot_vals=slot_vals,
        hold_final=hold_final,
        cooldown_final=cooldown_final,
        value_when_final=value_when_final,
        session_range_final=session_range_final,
        udf_final=udf_final,
        universe_select_final=universe_select_final,
    )


def _eval_single_slot(
    slot: SlotSpec,
    *,
    plan: StrategyPlan,
    tape: CompiledTape,
    tf_name_to_idx: dict[str, int],
    tf_ns: int,
    ts_tf: np.ndarray,
    t_tf: int,
    active_tf: np.ndarray,
    frames: _TfFrameBundle,
    slot_vals: dict[int, np.ndarray],
    slot_tf: dict[int, int],
    multi_slot_vals: dict[int, np.ndarray],
    hold_final: dict[int, np.ndarray],
    cooldown_final: dict[int, CooldownFinalState],
    value_when_final: dict[int, np.ndarray],
    session_range_final: dict[int, SessionRangeFinalState],
    udf_final: dict[int, list[dict[str, Any]]],
    universe_select_final: dict[int, UniverseSelectFinalState],
    sym_to_idx: dict[str, int],
    sym_idx: int | None,
    lanes: int,
    num_tradable: int,
    width: int,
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
        return _eval_unary_arr(expr.op, slot_vals[slot.child_slots[0]])

    if isinstance(expr, BinaryExpr):
        return _eval_binary_arr(
            expr.op,
            expr.left.dtype is ExprDType.BOOL,
            slot_vals[slot.child_slots[0]],
            slot_vals[slot.child_slots[1]],
        )

    if isinstance(expr, ClipExpr):
        return _clip_arr(slot_vals[slot.child_slots[0]], expr.lower, expr.upper)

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
        src_sid, fac_sid, wb_sid, where_sid = _unpack_cs_child_slots(expr, slot.child_slots)
        src_arr = np.broadcast_to(slot_vals[src_sid], (t_tf, num_tradable))
        mask_2d = active_tf[:, :num_tradable]
        if slot.uni_mask_slot is not None:
            mask_2d = mask_2d & np.broadcast_to(slot_vals[slot.uni_mask_slot], (t_tf, num_tradable))
        if where_sid is not None:
            mask_2d = mask_2d & np.broadcast_to(slot_vals[where_sid], (t_tf, num_tradable))
        fac_2d = (
            np.broadcast_to(slot_vals[fac_sid], (t_tf, num_tradable))
            if fac_sid is not None
            else None
        )
        wb_2d = (
            np.broadcast_to(slot_vals[wb_sid], (t_tf, num_tradable)) if wb_sid is not None else None
        )
        return np.asarray(
            eval_cs_op_2d(expr, src_arr, mask_2d, factor_2d=fac_2d, weight_by_2d=wb_2d)
        )

    if isinstance(expr, UniverseSelectExpr):
        where_sid, by_sid = expr.resolve_child_slots(slot.child_slots)
        where_2d = (
            np.broadcast_to(slot_vals[where_sid], (t_tf, num_tradable))
            if where_sid is not None
            else None
        )
        by_2d = (
            np.broadcast_to(slot_vals[by_sid], (t_tf, num_tradable)) if by_sid is not None else None
        )
        res_arr, us_st = _eval_universe_select_batch(
            expr,
            plan=plan,
            tape=tape,
            frames=frames,
            tf_name_to_idx=tf_name_to_idx,
            ts_tf=ts_tf,
            t_tf=t_tf,
            num_tradable=num_tradable,
            where_arr=where_2d,
            by_arr=by_2d,
        )
        universe_select_final[sid] = us_st
        return res_arr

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

        def _cross_vec(al: np.ndarray, ar: np.ndarray) -> np.ndarray:
            pl, pr, cl, cr = al[:-1], ar[:-1], al[1:], ar[1:]
            ok = np.isfinite(pl) & np.isfinite(pr) & np.isfinite(cl) & np.isfinite(cr)
            return ok & (((pl <= pr) & (cl > cr)) if is_above else ((pl >= pr) & (cl < cr)))

        if t_tf > 1:
            if all_act:
                res_arr[1:] = _cross_vec(la, ra)
            else:
                for idx in range(lanes):
                    act_rows = np.flatnonzero(l_act[:, idx])
                    if act_rows.size > 1:
                        res_arr[act_rows[1:], idx] = _cross_vec(
                            la[act_rows, idx], ra[act_rows, idx]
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

    if isinstance(expr, _NAUTILUS_SCALAR_EXPRS):
        return _eval_nautilus_scalar_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)

    if isinstance(expr, MultiOutputRoot):
        m_arr = _eval_multi_output_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)
        multi_slot_vals[sid] = m_arr
        return m_arr[0]

    if isinstance(expr, _STREAMING_EXPRS):
        res_arr, udf_states = _eval_streaming_batch(expr, in_arrs, l_act, all_act, t_tf, lanes)
        if isinstance(expr, UdfExpr):
            udf_final[sid] = udf_states
        return res_arr

    raise CompilationError(f"Unsupported AST node in backtest precompute: {type(expr).__name__}.")


def evaluate_stage1_universe_mask(
    *,
    plan: StrategyPlan,
    quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], QuantizedOhlcvTuple],
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    cse_cache: dict[Any, Any] | None = None,
) -> Stage1UniverseMaskResult | None:
    """Evaluate a Stage-1 universe probe ``StrategyPlan`` and return its causal membership mask."""
    u_slot = plan.universe_where_slot
    if u_slot is None:
        return None
    tape = _compile_tape(plan)
    schedule = _build_flush_schedule(tape, quantized_ohlcv_by_sym_tf)
    if schedule is None:
        return None

    needed_bar_fields: set[str] = {"close"}
    needed_bar_states: set[BarStateKind] = set()
    for slot in plan.slots:
        sexpr = slot.expr
        if isinstance(sexpr, BarField):
            needed_bar_fields.add(sexpr.field)
        elif isinstance(sexpr, BarStateExpr):
            needed_bar_states.add(sexpr.kind)

    frames = _build_tf_ohlcv_frames(
        tape,
        schedule,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        cse_cache=cse_cache,
        needed_bar_fields=frozenset(needed_bar_fields),
        needed_bar_states=frozenset(needed_bar_states),
        need_valid_bars=plan.universe_spec.min_age_spec is not None,
        compute_finals=False,
    )
    base_ts_grid = frames.ts_grids[tape.base_tf_idx]
    if base_ts_grid.size == 0:
        return None

    flush_sig = (
        schedule.n_flush,
        int(schedule.all_flush_ts[0]),
        int(schedule.all_flush_ts[-1]),
    )
    eval_res = _eval_all_slots(
        plan,
        tape,
        frames,
        flush_sig=flush_sig,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        cse_cache=cse_cache,
    )
    raw_u_arr = eval_res.slot_vals.get(u_slot)
    tradable_symbols = tape.all_symbols[: tape.num_tradable]
    n_u = len(tradable_symbols)
    if raw_u_arr is None or n_u == 0 or raw_u_arr.shape[0] == 0:
        return None
    mask_2d = (
        np.broadcast_to(raw_u_arr, (raw_u_arr.shape[0], n_u))
        if raw_u_arr.shape[1] == 1 and n_u > 1
        else raw_u_arr[:, :n_u]
    )
    return Stage1UniverseMaskResult(
        base_ts_ns=base_ts_grid,
        tradable_symbols=tradable_symbols,
        mask_2d=mask_2d,
    )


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
    eval_res = _eval_all_slots(
        plan,
        tape,
        frames,
        flush_sig=flush_sig,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        cse_cache=cse_cache,
    )
    slot_vals = eval_res.slot_vals

    num_tradable = tape.num_tradable
    fslots = {
        sid: np.ascontiguousarray(slot_vals[sid], dtype=np.float64)
        for sid in needed_f
        if sid in slot_vals
    }

    def _to_lane_lists(slots: Mapping[int, np.ndarray]) -> dict[int, tuple[list[Any], ...]]:
        return {
            sid: (
                (arr[:, 0].tolist(),) * num_tradable
                if arr.shape[1] == 1
                else tuple(arr[:, i].tolist() for i in range(num_tradable))
            )
            for sid, arr in slots.items()
        }

    flists: dict[int, tuple[list[float], ...]] = _to_lane_lists(fslots)
    bslots = {
        sid: np.ascontiguousarray(slot_vals[sid], dtype=np.bool_)
        for sid in needed_b
        if sid in slot_vals
    }
    blists: dict[int, tuple[list[bool], ...]] = _to_lane_lists(bslots)

    base_ohlcv_3d = frames.ohlcv_3d[base_tf_idx]
    base_active_2d = frames.active_2d[base_tf_idx]
    base_ffilled_2d = frames.ffilled_2d[base_tf_idx]
    base_stale_2d = frames.stale_2d[base_tf_idx]
    base_missing_streak_2d = frames.missing_streak_2d[base_tf_idx]

    close_lists = tuple(base_ohlcv_3d[:, i, 3].tolist() for i in range(num_tradable))
    flat_entry_mask: tuple[bytes, ...] = ()
    any_flat_entry = b""
    any_stale = None
    if plan.mode is StrategyMode.MODE_A:
        # One byte per symbol/bar. Broadcast scalar slots without modifying shared CSE arrays.
        entries = np.zeros((base_ts_grid.size, num_tradable), dtype=np.bool_, order="F")
        for sid in (plan.long_enter_slot, plan.short_enter_slot):
            if sid is not None:
                entries |= bslots[sid]
        entries &= base_active_2d[:, :num_tradable]
        if plan.universe_where_slot is not None:
            entries &= bslots[plan.universe_where_slot]
        flat_entry_mask = tuple(lane.tobytes() for lane in entries.T)
        any_flat_entry = (
            flat_entry_mask[0]
            if num_tradable == 1
            else np.ascontiguousarray(entries.any(axis=1), dtype=np.bool_).tobytes()
        )
    else:
        any_stale = base_stale_2d[:, :num_tradable].any(axis=1)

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

    pos_mask = schedule.actual_arr > 0
    all_pos = bool(np.all(pos_mask))
    fast_ts = schedule.all_flush_ts if all_pos else schedule.all_flush_ts[pos_mask]
    fast_cnts = schedule.actual_arr if all_pos else schedule.actual_arr[pos_mask]

    base_ts_list = base_ts_grid.tolist()
    state = PrecomputedTapeState(
        active=True,
        base_ts_list=base_ts_list,
        ts_to_row={ts: i for i, ts in enumerate(base_ts_list)},
        ohlcv_base=base_ohlcv_3d,
        prev_close_base=frames.base_prev_close_2d,
        active_base=base_active_2d,
        ffilled_base=base_ffilled_2d,
        stale_base=base_stale_2d,
        any_stale=any_stale,
        missing_streak_base=base_missing_streak_2d,
        fslots=fslots,
        flists=flists,
        blists=blists,
        close_lists=close_lists,
        flat_entry_mask=flat_entry_mask,
        any_flat_entry=any_flat_entry,
        watch_cols=precomp_watch_cols,
        model_base_cols=model_base_cols,
        model_aux_has_any=model_aux_has_any,
        fast_barrier_ready=(
            schedule.all_strictly_mono and (not is_live) and all_pos and schedule.htf_all_aligned
        ),
        all_ts=fast_ts.tolist(),
        expected_counts=fast_cnts.tolist(),
        final_sync=PrecompFinalSync(
            bar_state=BarStateSnapshot(
                prev_close=frames.final_prev_close,
                has_init_bar=frames.final_has_init,
                step_active=frames.final_active,
                missing_streak=frames.final_streak,
                bar_is_ffilled=frames.final_ffilled,
                stale_expired=frames.final_stale,
                active_age=frames.final_active_age,
                first_valid_ts_ns=frames.final_first_valid_ts,
                valid_bars_seen=frames.final_valid_bars,
            ),
            hold=eval_res.hold_final,
            cooldown=eval_res.cooldown_final,
            value_when=eval_res.value_when_final,
            session_range=eval_res.session_range_final,
            udf=eval_res.udf_final,
            universe_select=eval_res.universe_select_final,
        ),
    )
    return state, schedule.incomplete_ts


def sync_precomp_final_state_to_tape(state: PrecomputedTapeState, tape: CompiledTape) -> None:
    """Copy precomputed final streaming tape state back into ``tape`` for ``on_save``."""
    if not state.active or state.synced or state.final_sync is None:
        return
    sync = state.final_sync
    tape.restore_bar_state(sync.bar_state)
    for sid, latches in sync.hold.items():
        ex = tape.hold_execs.get(sid)
        if ex is not None:
            ex.latches[...] = latches
    for sid, cd_st in sync.cooldown.items():
        ex = tape.cooldown_execs.get(sid)
        if ex is not None:
            ex.step_counts[...] = cd_st.step_counts
            ex.last_fired[...] = cd_st.last_fired
            for idx, b_val in enumerate(cd_st.outputs):
                _write_slot(tape.bbuf, sid, idx, bool(b_val), ex.is_vec)
    for sid, latches in sync.value_when.items():
        ex = tape.value_when_execs.get(sid)
        if ex is not None:
            ex.latches[...] = latches
            for idx, f_val in enumerate(latches.tolist()):
                _write_slot(tape.fbuf, sid, idx, float(f_val), ex.is_vec)
    for sid, sr_st in sync.session_range.items():
        ex = tape.session_range_execs.get(sid)
        if ex is not None:
            ex.last_session_ids[...] = sr_st.last_session_ids
            ex.running_high[...] = sr_st.running_high
            ex.running_low[...] = sr_st.running_low
            ex.sync_outputs(tape.fbuf)
    for sid, states in sync.udf.items():
        ex = tape.udf_execs.get(sid)
        if ex is not None:
            for idx, (ev, st) in enumerate(zip(ex.evaluators, states, strict=True)):
                ev.load_state(st)
                _write_slot(tape.fbuf, sid, idx, ev.value, ex.is_vec)
    for sid, us_final in sync.universe_select.items():
        us_ex = tape.universe_select_execs.get(sid)
        if us_ex is not None:
            us_ex.state = us_final.cohort_state.copy()
            tape.bbuf[sid, :] = False
            tape.bbuf[sid, : tape.num_tradable] = us_final.outputs
    state.synced = True
