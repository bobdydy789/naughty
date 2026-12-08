"""Warmup frame hydration, historical bar ingestion, reference bars, and aux stepping."""

import math
from typing import Any
lazy from collections import deque
lazy from collections.abc import Callable, Mapping, Sequence

lazy import numpy as np
lazy import polars as pl
lazy from nautilus_trader.model import Bar, BarType

from naughty.compiler._primitives import _EMPTY_FLOAT_MAP, _bar_snapshot_from_row
from naughty.compiler.barrier import BarrierFSM, BarrierPhase
from naughty.compiler.tape import (
    BarFreshness,
    CompiledSubTape,
    CompiledTape,
    _TimeframeBridgeExec,
)
from naughty.expr import parse_timeframe_ns
from naughty.portfolio import BarHistoryEntry, BarSnapshot, PortfolioModel
from naughty.runner.data import normalize_ohlcv_frame, resample_closed_bars
lazy from naughty.strategy import MissingBarPolicy


def classify_bar_freshness(
    *,
    has_bar: bool,
    has_init: bool,
    prev_streak: int,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
) -> tuple[BarFreshness, int]:
    """Pure algebraic transition for per-(tf, sym) bar freshness and missing streak."""
    if has_bar:
        return BarFreshness.FRESH, 0
    if not has_init:
        return BarFreshness.UNINITIALIZED, 0
    next_streak = prev_streak + 1
    if missing_bar == "skip":
        return BarFreshness.SKIPPED, next_streak
    if ffill_limit is not None and next_streak > ffill_limit:
        return BarFreshness.STALE_EXPIRED, next_streak
    return BarFreshness.FFILLED, next_streak


def sync_timeframe_bridges(tape: CompiledTape) -> None:
    """Propagate higher-timeframe slot values into base ``_TimeframeBridgeExec`` slots."""
    base_sub = tape.sub_tapes[tape.base_tf_idx]
    ohlcv_base = tape.ohlcv[tape.base_tf_idx]
    active_base = tape.step_active[tape.base_tf_idx]
    for ex in base_sub.executors:
        if isinstance(ex, _TimeframeBridgeExec):
            ex.step(tape.fbuf, tape.bbuf, ohlcv_base, active_base)


def extract_sym_aux(tape: CompiledTape, ohlcv_tf: np.ndarray, sym_i: int) -> dict[str, float]:
    if not tape.aux_name_to_col:
        return {}
    return {
        sname: val
        for sname, col_i in tape.aux_name_to_col.items()
        if math.isfinite(val := float(ohlcv_tf[sym_i, col_i]))
    }


def populate_aux_for_step(
    *,
    tape: CompiledTape,
    aux_series: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray], int]],
    live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]],
    tf_idx: int,
    sym_i: int,
    ts_event: int,
    ohlcv_tf: np.ndarray,
) -> None:
    if not tape.aux_name_to_col:
        return
    entry = aux_series.get((tf_idx, sym_i))
    if entry is not None:
        ts_arr, col_map, cursor = entry
        n_ts = int(ts_arr.shape[0])
        while cursor < n_ts and int(ts_arr[cursor]) < ts_event:
            cursor += 1
        if cursor < n_ts and int(ts_arr[cursor]) == ts_event:
            for col_i, arr in col_map.items():
                ohlcv_tf[sym_i, col_i] = float(arr[cursor])
            cursor += 1
        aux_series[(tf_idx, sym_i)] = (ts_arr, col_map, cursor)
        return
    for key in ((None, sym_i), (tf_idx, sym_i)):
        vals = live_aux_by_tf_sym.get(key)
        if vals is not None:
            for col_i, val in vals.items():
                ohlcv_tf[sym_i, col_i] = val


def _write_ohlcv_row(
    tape: CompiledTape,
    tf_idx: int,
    sym_i: int,
    o_v: float,
    h_v: float,
    l_v: float,
    c_v: float,
    vol_v: float,
    *,
    clear_missing: bool = False,
) -> None:
    ohlcv_tf = tape.ohlcv[tf_idx]
    ohlcv_tf[sym_i, 0] = o_v
    ohlcv_tf[sym_i, 1] = h_v
    ohlcv_tf[sym_i, 2] = l_v
    ohlcv_tf[sym_i, 3] = c_v
    ohlcv_tf[sym_i, 4] = vol_v
    if math.isfinite(c_v):
        tape.prev_close[tf_idx, sym_i] = c_v
        tape.has_init_bar[tf_idx, sym_i] = True
        tape.active_age[tf_idx, sym_i] += 1
    else:
        tape.active_age[tf_idx, sym_i] = 0
    if clear_missing:
        tape.missing_streak[tf_idx, sym_i] = 0
        tape.bar_is_ffilled[tf_idx, sym_i] = False
        tape.stale_expired[tf_idx, sym_i] = False


def _prepare_checkpoint_restore(
    tape: CompiledTape,
    loaded_from_state: bool,
) -> Callable[[], None] | None:
    if not loaded_from_state:
        return None
    saved_state = tape.dump_stateful_slots()
    saved_bar_state = tape.snapshot_bar_state()
    tape.reset_bar_state()

    def _restore() -> None:
        tape.load_stateful_slots(saved_state)
        tape.restore_bar_state(saved_bar_state)

    return _restore


def hydrate_frames(
    *,
    tape: CompiledTape,
    barrier: BarrierFSM,
    frames: Mapping[str, pl.DataFrame],
    base_timeframe: str,
    cross_sectional: bool,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    loaded_from_state: bool,
    loaded_last_flushed_ts: int,
    live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]],
    last_ref_bar_ts: dict[tuple[int, int], int],
    feed_to_bar_type: dict[tuple[int, int], BarType],
    pre_hydrated_bar_types: set[BarType],
    has_portfolio_model: bool,
    notify_model_cb: Callable[[int], None],
) -> int:
    if not frames:
        return 0

    base_ns = parse_timeframe_ns(base_timeframe)
    tf_series_list: list[tuple[CompiledSubTape, int, Any, list[tuple[int, np.ndarray]]]] = []
    events: list[tuple[int, int, int, int, int, int]] = []
    total_base_bars = 0

    for symbol, df in frames.items():
        if df.is_empty():
            continue
        sym_idx = tape.sym_to_idx.get(symbol)
        if sym_idx is None:
            continue
        base_series = normalize_ohlcv_frame(df, timeframe=base_timeframe)
        if len(base_series) == 0:
            continue
        total_base_bars += len(base_series)

        for sub in tape.sub_tapes:
            if sym_idx not in sub.sym_indices:
                continue
            series_tf = (
                base_series
                if sub.tf_ns <= base_ns
                else resample_closed_bars(
                    base_series,
                    base_timeframe=base_timeframe,
                    target_timeframe=sub.timeframe,
                )
            )
            if len(series_tf) == 0:
                continue
            mapped_aux = [
                (col_i, arr)
                for sname, arr in series_tf.aux.items()
                if (col_i := tape.aux_name_to_col.get(sname)) is not None
            ]
            list_idx = len(tf_series_list)
            tf_series_list.append((sub, sym_idx, series_tf, mapped_aux))
            ts_arr = series_tf.ts_event
            neg_tf_ns = -sub.tf_ns
            tf_idx = sub.tf_idx
            events.extend(
                (int(ts_arr[row_i]), neg_tf_ns, tf_idx, sym_idx, list_idx, row_i)
                for row_i in range(len(series_tf))
            )

    if not events:
        return 0

    events.sort()
    restore_checkpoint = _prepare_checkpoint_restore(tape, loaded_from_state)

    max_ts_by_tf_sym: dict[tuple[int, int], int] = {}
    latest_finite_aux_by_sym: dict[int, dict[int, float]] = {}
    max_tradable_ts = -1

    def _write_fresh_row(
        tf_idx: int, sym_i: int, l_idx: int, row_i: int, ts_ev: int, *, clear_missing: bool = False
    ) -> None:
        nonlocal max_tradable_ts
        _, _, series_tf, mapped_aux = tf_series_list[l_idx]
        ohlcv_tf = tape.ohlcv[tf_idx]
        _write_ohlcv_row(
            tape,
            tf_idx,
            sym_i,
            float(series_tf.open[row_i]),
            float(series_tf.high[row_i]),
            float(series_tf.low[row_i]),
            float(series_tf.close[row_i]),
            float(series_tf.volume[row_i]),
            clear_missing=clear_missing,
        )
        sym_aux_latest = latest_finite_aux_by_sym.setdefault(sym_i, {})
        for col_i, arr in mapped_aux:
            a_v = float(arr[row_i])
            ohlcv_tf[sym_i, col_i] = a_v
            if math.isfinite(a_v) and (tf_idx == tape.base_tf_idx or col_i not in sym_aux_latest):
                sym_aux_latest[col_i] = a_v
        key = (tf_idx, sym_i)
        if ts_ev > max_ts_by_tf_sym.get(key, -1):
            max_ts_by_tf_sym[key] = ts_ev
        if sym_i < tape.num_tradable and ts_ev > max_tradable_ts:
            max_tradable_ts = ts_ev

    def _step_and_notify(tf_idx: int, ts_ev: int) -> None:
        tape.ts_box[0] = ts_ev
        tape.sub_tapes[tf_idx].step(
            tape.fbuf, tape.bbuf, tape.ohlcv[tf_idx], tape.step_active[tf_idx]
        )
        if (
            has_portfolio_model
            and tf_idx == tape.base_tf_idx
            and (not loaded_from_state or ts_ev > loaded_last_flushed_ts)
        ):
            notify_model_cb(ts_ev)

    if not cross_sectional:
        for ts_ev, _neg_tf_ns, tf_idx, sym_i, l_idx, row_i in events:
            if restore_checkpoint is not None and ts_ev > loaded_last_flushed_ts:
                restore_checkpoint()
                restore_checkpoint = None
            tape.ohlcv[tf_idx][sym_i, :] = math.nan
            _write_fresh_row(tf_idx, sym_i, l_idx, row_i, ts_ev, clear_missing=True)
            active_tf = tape.step_active[tf_idx]
            active_tf.fill(False)
            active_tf[sym_i] = True
            _step_and_notify(tf_idx, ts_ev)
    else:
        n_events = len(events)
        pos = 0
        while pos < n_events:
            ts_ev, _neg_tf_ns, tf_idx, _sym_i, _l_idx, _r_i = events[pos]
            if restore_checkpoint is not None and ts_ev > loaded_last_flushed_ts:
                restore_checkpoint()
                restore_checkpoint = None
            present_by_sym: dict[int, tuple[int, int]] = {}
            while pos < n_events and events[pos][0] == ts_ev and events[pos][2] == tf_idx:
                _, _, _, e_sym, e_list_idx, e_row_i = events[pos]
                present_by_sym[e_sym] = (e_list_idx, e_row_i)
                pos += 1

            sub = tape.sub_tapes[tf_idx]
            ohlcv_tf = tape.ohlcv[tf_idx]
            active_tf = tape.step_active[tf_idx]
            prev_c_tf = tape.prev_close[tf_idx]
            init_tf = tape.has_init_bar[tf_idx]
            streak_tf = tape.missing_streak[tf_idx]
            ffilled_tf = tape.bar_is_ffilled[tf_idx]
            stale_tf = tape.stale_expired[tf_idx]
            age_tf = tape.active_age[tf_idx]

            ohlcv_tf.fill(math.nan)
            active_tf.fill(False)
            ffilled_tf.fill(False)
            stale_tf.fill(False)

            for sym_i in sub.sym_indices:
                item = present_by_sym.get(sym_i)
                freshness, new_streak = classify_bar_freshness(
                    has_bar=item is not None,
                    has_init=bool(init_tf[sym_i]),
                    prev_streak=int(streak_tf[sym_i]),
                    missing_bar=missing_bar,
                    ffill_limit=ffill_limit,
                )
                streak_tf[sym_i] = new_streak
                match freshness:
                    case BarFreshness.FRESH:
                        assert item is not None
                        _write_fresh_row(tf_idx, sym_i, item[0], item[1], ts_ev)
                        active_tf[sym_i] = True
                    case BarFreshness.FFILLED:
                        ohlcv_tf[sym_i, :4] = float(prev_c_tf[sym_i])
                        ohlcv_tf[sym_i, 4] = 0.0
                        active_tf[sym_i] = True
                        ffilled_tf[sym_i] = True
                        age_tf[sym_i] += 1
                    case BarFreshness.STALE_EXPIRED:
                        stale_tf[sym_i] = True
                        age_tf[sym_i] = 0
                    case BarFreshness.UNINITIALIZED | BarFreshness.SKIPPED:
                        age_tf[sym_i] = 0

            _step_and_notify(tf_idx, ts_ev)

    if restore_checkpoint is not None:
        restore_checkpoint()

    for sym_i, aux_vals in latest_finite_aux_by_sym.items():
        if aux_vals:
            live_aux_by_tf_sym.setdefault((None, sym_i), {}).update(aux_vals)

    for key, max_tf_ts in max_ts_by_tf_sym.items():
        if max_tf_ts > last_ref_bar_ts.get(key, -1):
            last_ref_bar_ts[key] = max_tf_ts
        bt = feed_to_bar_type.get(key)
        if bt is not None:
            pre_hydrated_bar_types.add(bt)

    if max_tradable_ts > barrier.ctx.last_flushed_ts_event:
        barrier.ctx.last_flushed_ts_event = max_tradable_ts
        if barrier.ctx.phase is BarrierPhase.IDLE:
            barrier.ctx.phase = BarrierPhase.FLUSHED

    sync_timeframe_bridges(tape)
    return total_base_bars


def update_reference_bar(
    *,
    tape: CompiledTape,
    aux_series: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray], int]],
    live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]],
    last_ref_bar_ts: dict[tuple[int, int], int],
    symbol: str,
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
    volume: float = 0.0,
    ts_event: int | None = None,
    timeframe: str | None = None,
) -> bool:
    """Causally step one closed reference symbol OHLCV bar into matching sub-tape(s)."""
    sym_idx = tape.sym_to_idx.get(symbol)
    if sym_idx is None:
        return False

    o_v, h_v, l_v, c_v, vol_v = (
        float(open_px),
        float(high_px),
        float(low_px),
        float(close_px),
        float(volume),
    )
    if not all(math.isfinite(v) for v in (o_v, h_v, l_v, c_v, vol_v)):
        return False

    subs_for_sym = [sub for sub in tape.sub_tapes if sym_idx in sub.sym_indices]
    if timeframe is not None:
        matching_subs = [sub for sub in subs_for_sym if sub.timeframe == timeframe]
        if not matching_subs:
            req_ns = parse_timeframe_ns(timeframe)
            matching_subs = [sub for sub in subs_for_sym if sub.tf_ns <= req_ns]
    else:
        matching_subs = subs_for_sym

    if not matching_subs:
        return False

    matching_subs.sort(key=lambda s: -s.tf_ns)
    updated = False
    ts_int = int(ts_event) if ts_event is not None else int(tape.ts_box[0])

    for sub in matching_subs:
        tf_idx = sub.tf_idx
        key = (tf_idx, sym_idx)
        if ts_event is not None:
            last_ts = last_ref_bar_ts.get(key)
            if last_ts is not None and ts_int <= last_ts:
                continue

        ohlcv_tf = tape.ohlcv[tf_idx]
        active_tf = tape.step_active[tf_idx]
        _write_ohlcv_row(tape, tf_idx, sym_idx, o_v, h_v, l_v, c_v, vol_v, clear_missing=True)

        active_tf.fill(False)
        active_tf[sym_idx] = True
        if ts_event is not None:
            tape.ts_box[0] = ts_int
            last_ref_bar_ts[key] = ts_int
        populate_aux_for_step(
            tape=tape,
            aux_series=aux_series,
            live_aux_by_tf_sym=live_aux_by_tf_sym,
            tf_idx=tf_idx,
            sym_i=sym_idx,
            ts_event=ts_int,
            ohlcv_tf=ohlcv_tf,
        )
        sub.step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
        updated = True

    if updated:
        sync_timeframe_bridges(tape)
    return updated


def ingest_historical_warmup_bars(
    *,
    bars: Sequence[Bar],
    tape: CompiledTape,
    bar_type_to_feed: dict[BarType, tuple[int, int]],
    pre_hydrated_bar_types: set[BarType],
    last_ref_bar_ts: dict[tuple[int, int], int],
    aux_series: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray], int]],
    live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]],
    loaded_from_state: bool,
    loaded_last_flushed_ts: int,
    portfolio_model: PortfolioModel | None,
    bar_history: dict[str, deque[BarHistoryEntry]],
    model_history_window: int,
) -> None:
    if not bars:
        return
    restore_checkpoint = _prepare_checkpoint_restore(tape, loaded_from_state)

    sorted_bars = sorted(bars, key=lambda b: int(b.ts_event))
    pending_model_ts: int | None = None
    pending_model_bars: dict[str, BarSnapshot] = {}
    pending_model_aux: dict[str, Mapping[str, float]] = {}

    def _flush_pending_model() -> None:
        nonlocal pending_model_ts
        if portfolio_model is not None and pending_model_ts is not None:
            if not loaded_from_state or pending_model_ts > loaded_last_flushed_ts:
                if model_history_window > 0:
                    for m_sym, m_snap in pending_model_bars.items():
                        bar_history[m_sym].append(
                            BarHistoryEntry(
                                ts_event=pending_model_ts,
                                bar=m_snap,
                                aux=pending_model_aux[m_sym],
                            )
                        )
                portfolio_model.on_bar(
                    pending_model_ts,
                    frozendict(pending_model_bars),
                    frozendict(pending_model_aux),
                )
            pending_model_bars.clear()
            pending_model_aux.clear()
            pending_model_ts = None

    for bar in sorted_bars:
        if bar.bar_type in pre_hydrated_bar_types:
            continue
        feed = bar_type_to_feed.get(bar.bar_type)
        if feed is None:
            continue
        tf_idx, sym_idx = feed
        bar_ts = int(bar.ts_event)
        last_ts = last_ref_bar_ts.get((tf_idx, sym_idx))
        if last_ts is not None and bar_ts <= last_ts:
            continue
        if pending_model_ts is not None and bar_ts != pending_model_ts:
            _flush_pending_model()
        if restore_checkpoint is not None and bar_ts > loaded_last_flushed_ts:
            restore_checkpoint()
            restore_checkpoint = None
        ohlcv_tf = tape.ohlcv[tf_idx]
        active_tf = tape.step_active[tf_idx]
        _write_ohlcv_row(
            tape,
            tf_idx,
            sym_idx,
            float(bar.open.as_double()),
            float(bar.high.as_double()),
            float(bar.low.as_double()),
            float(bar.close.as_double()),
            float(bar.volume.as_double()),
            clear_missing=True,
        )
        active_tf.fill(False)
        active_tf[sym_idx] = True
        tape.ts_box[0] = bar_ts
        populate_aux_for_step(
            tape=tape,
            aux_series=aux_series,
            live_aux_by_tf_sym=live_aux_by_tf_sym,
            tf_idx=tf_idx,
            sym_i=sym_idx,
            ts_event=bar_ts,
            ohlcv_tf=ohlcv_tf,
        )
        tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
        last_ref_bar_ts[(tf_idx, sym_idx)] = bar_ts
        if portfolio_model is not None and tf_idx == tape.base_tf_idx:
            pending_model_ts = bar_ts
            sym = tape.all_symbols[sym_idx]
            pending_model_bars[sym] = _bar_snapshot_from_row(ohlcv_tf, sym_idx, is_ffilled=False)
            sym_aux = extract_sym_aux(tape, ohlcv_tf, sym_idx)
            pending_model_aux[sym] = frozendict(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
    _flush_pending_model()
    if restore_checkpoint is not None:
        restore_checkpoint()
    sync_timeframe_bridges(tape)
