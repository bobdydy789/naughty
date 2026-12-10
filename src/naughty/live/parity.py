"""3-way replay & checkpoint parity verification across batch, hydrated, and restarted runs."""

import logging
from dataclasses import dataclass
from typing import Any
lazy import copy
lazy import math
lazy from collections.abc import Mapping, Sequence
lazy from dataclasses import replace

lazy import numpy as np
lazy import polars as pl

lazy from naughty.adapters.hyperliquid import build_hl_fee_presets
lazy from naughty.compiler import BarrierPhase, FlushBatch, NaughtyStrategy, _is_timeframe_boundary
lazy from naughty.expr import (
    BarStateExpr,
    BarStateKind,
    CompilationError,
    FfillLimitInput,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.portfolio import model_history_window
lazy from naughty.runner.data import (
    BarArraySeries,
    BarTimestampAlignment,
    _prepare_dataset,
    _PreparedDataset,
    _validate_bar_timestamps,
)
lazy from naughty.runner.session import execute_nautilus_backtest
lazy from naughty.runner.venues import Fees, VenueSpec, resolve_venue_spec
lazy from naughty.strategy import (
    MissingBarPolicy,
    StalePositionPolicy,
    Strategy,
    StrategyMode,
    StrategyPlan,
)
lazy from naughty.ta import (
    AdxExpr,
    AtrExpr,
    BBandsNode,
    DemaExpr,
    EmaExpr,
    EwmaExpr,
    KamaExpr,
    KeltnerNode,
    MacdNode,
    RmaExpr,
    RsiExpr,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ParityReport:
    """3-way replay & checkpoint parity report across batch, hydrated, and restarted runs."""

    passed: bool
    mode: StrategyMode
    compared_bars: int
    max_abs_diff: float
    mismatches: tuple[str, ...]
    batch_trades: int
    hydrated_trades: int
    trade_parity_checked: bool = True
    warmup_trades_skipped: int = 0

    def summary(self) -> str:
        """Human-readable summary of the 3-way parity check."""
        verdict = "PASSED" if self.passed else "FAILED"
        lines = [
            f"ParityReport({verdict}, mode={self.mode.value}, "
            f"compared_bars={self.compared_bars}, max_abs_diff={self.max_abs_diff:.3e}, "
            f"batch_trades={self.batch_trades}, hydrated_trades={self.hydrated_trades}, "
            f"trade_parity_checked={self.trade_parity_checked}, "
            f"mismatches={len(self.mismatches)})"
        ]
        lines.extend(f"  - {item}" for item in self.mismatches[:20])
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _StepSnapshot:
    """Recorded per-step outputs used to compare batch, hydrated, and checkpointed paths."""

    ts_event: int
    watched: dict[str, dict[str, float | bool]]
    weights: dict[str, float]
    signals: dict[str, dict[str, float | bool]]
    hold_latches: dict[str, Any]
    value_when_latches: dict[str, list[float | None]]
    session_range_states: dict[str, dict[str, list[int] | list[float | None]]]
    universe_select_states: dict[str, dict[str, Any]]


def _clone_strategy_fresh(strategy: Strategy) -> Strategy:
    """Return a strategy with a freshly cloned and reset ``PortfolioModel`` when present.

    Raises ``CompilationError`` if the attached ``PortfolioModel`` cannot be deep-copied,
    preventing silent aliasing and in-place mutation of the caller's model across parity paths.
    """
    w_spec = strategy.weights_spec
    if w_spec is None or w_spec.model is None:
        return strategy
    try:
        model_copy = copy.deepcopy(w_spec.model)
    except Exception as exc:
        raise CompilationError(
            f"PortfolioModel {type(w_spec.model).__name__!r} on strategy {strategy.name!r} "
            f"could not be deep-copied for isolated replay parity: {exc}. "
            "Ensure the model is deepcopy-compatible (no open handles or unpicklable locks)."
        ) from exc
    model_copy.reset()
    return replace(strategy, weights_spec=replace(w_spec, model=model_copy))


def _slice_bar_series(
    series: BarArraySeries,
    *,
    ts_min: int | None = None,
    ts_max_exclusive: int | None = None,
) -> BarArraySeries:
    ts = series.ts_event
    lo = int(np.searchsorted(ts, int(ts_min), side="left")) if ts_min is not None else 0
    hi = (
        max(lo, int(np.searchsorted(ts, int(ts_max_exclusive), side="left")))
        if ts_max_exclusive is not None
        else int(ts.shape[0])
    )
    sl = slice(lo, hi)
    return BarArraySeries(
        ts_event=np.ascontiguousarray(ts[sl], dtype=np.int64),
        open=np.ascontiguousarray(series.open[sl], dtype=np.float64),
        high=np.ascontiguousarray(series.high[sl], dtype=np.float64),
        low=np.ascontiguousarray(series.low[sl], dtype=np.float64),
        close=np.ascontiguousarray(series.close[sl], dtype=np.float64),
        volume=np.ascontiguousarray(series.volume[sl], dtype=np.float64),
        aux={k: np.ascontiguousarray(arr[sl], dtype=np.float64) for k, arr in series.aux.items()},
    )


def _slice_prepared_dataset(
    dataset: _PreparedDataset,
    *,
    ts_min: int | None = None,
    ts_max_exclusive: int | None = None,
) -> _PreparedDataset:
    return replace(
        dataset,
        bars_by_symbol_tf={
            sym: {
                tf: _slice_bar_series(series, ts_min=ts_min, ts_max_exclusive=ts_max_exclusive)
                for tf, series in tf_map.items()
            }
            for sym, tf_map in dataset.bars_by_symbol_tf.items()
        },
        ticks_by_symbol={},
    )


def _index_dataset_bars_by_ts(
    compiled: NaughtyStrategy,
    dataset: _PreparedDataset,
) -> dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]]:
    tape = compiled._tape
    by_ts: dict[int, dict[tuple[int, int], tuple[float, float, float, float, float]]] = {}
    for sub in tape.sub_tapes:
        for sym_i in sub.sym_indices:
            series = dataset.bars_by_symbol_tf.get(tape.all_symbols[sym_i], {}).get(sub.timeframe)
            if series is None or len(series) == 0:
                continue
            key = (sub.tf_idx, sym_i)
            for t_val, ov, hv, lv, cv, vv in zip(
                series.ts_event.tolist(),
                series.open.tolist(),
                series.high.tolist(),
                series.low.tolist(),
                series.close.tolist(),
                series.volume.tolist(),
                strict=True,
            ):
                by_ts.setdefault(t_val, {})[key] = (ov, hv, lv, cv, vv)
    return by_ts


def _capture_step_snapshot(
    compiled: NaughtyStrategy,
    ts_event: int,
    *,
    capital: float,
) -> _StepSnapshot:
    tape, plan = compiled._tape, compiled._plan
    fbuf, bbuf = tape.fbuf, tape.bbuf
    tradable_syms: tuple[str, ...] = compiled._tradable_symbols

    watched = (
        {
            sym: {
                w_name: bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                for w_name, sid, is_bool in compiled._watch_items
            }
            for sym_i, sym in enumerate(tradable_syms)
        }
        if compiled._watch_items
        else {}
    )
    weights: dict[str, float] = {}
    signals: dict[str, dict[str, float | bool]] = {}

    if plan.mode is StrategyMode.MODE_B:
        w_spec = compiled._spec.weights_spec
        every_ns = compiled._every_ns
        if w_spec is not None and (every_ns is None or _is_timeframe_boundary(ts_event, every_ns)):
            if w_spec.is_model and compiled._portfolio_model is not None:
                ctx = compiled.naughty_build_portfolio_context(ts_event, equity=float(capital))
                raw_targets = compiled._portfolio_model.target_weights(ctx)
                weights = {
                    sym: val if math.isfinite(val := float(raw_targets.get(sym, 0.0))) else 0.0
                    for sym in tradable_syms
                }
            elif w_spec.is_dict:
                weights = {
                    sym: float(fbuf[plan.leg_weight_slots[sym], idx])
                    for idx, sym in enumerate(tradable_syms)
                }
            elif plan.weights_slot is not None:
                weights = {
                    sym: float(fbuf[plan.weights_slot, idx])
                    for idx, sym in enumerate(tradable_syms)
                }
    else:
        bool_slots, float_slots = plan._active_mode_a_slots()
        signals = {
            sym: {
                **{name: bool(bbuf[sid, idx]) for name, sid in bool_slots},
                **{name: float(fbuf[sid, idx]) for name, sid in float_slots},
            }
            for idx, sym in enumerate(tradable_syms)
        }

    return _StepSnapshot(
        ts_event=ts_event,
        watched=watched,
        weights=weights,
        signals=signals,
        hold_latches=tape.dump_hold_state(),
        value_when_latches=tape.dump_value_when_state(),
        session_range_states=tape.dump_session_range_state(),
        universe_select_states=tape.dump_universe_select_state(),
    )


def _step_compiled_range(
    compiled: NaughtyStrategy,
    dataset: _PreparedDataset,
    ts_list: Sequence[int],
    *,
    record_from_ts: int,
    capital: float,
) -> list[_StepSnapshot]:
    aux_payload = {
        (sym, tf_key): (series.ts_event, series.aux)
        for sym, tf_map in dataset.bars_by_symbol_tf.items()
        for tf_key, series in tf_map.items()
        if series.aux
    }
    if aux_payload:
        compiled.naughty_ingest_aux_series(aux_payload)

    bars_by_ts = _index_dataset_bars_by_ts(compiled, dataset)
    tape = compiled._tape
    base_idx = tape.base_tf_idx
    snaps: list[_StepSnapshot] = []

    for ts_ev in ts_list:
        coincident = bars_by_ts.get(int(ts_ev), {})
        if not coincident:
            continue
        batch = FlushBatch(ts_event=int(ts_ev), bars=coincident)
        for htf_idx in tape.htf_indices_desc:
            if compiled.naughty_is_tf_coincident(htf_idx, batch):
                compiled.naughty_step_timeframe(htf_idx, batch)
        if not compiled.naughty_is_tf_coincident(base_idx, batch):
            continue
        compiled.naughty_step_timeframe(base_idx, batch)
        if compiled._portfolio_model is not None:
            compiled.naughty_notify_portfolio_bar(int(ts_ev))
        compiled._barrier.ctx.last_flushed_ts_event = int(ts_ev)
        if compiled._barrier.ctx.phase is BarrierPhase.IDLE:
            compiled._barrier.ctx.phase = BarrierPhase.FLUSHED
        if int(ts_ev) >= int(record_from_ts):
            snaps.append(_capture_step_snapshot(compiled, int(ts_ev), capital=capital))
    return snaps


def _risk_kinds(fr: Any) -> tuple[str | None, str | None, str | None]:
    if fr is None:
        return (None, None, None)
    return (
        fr.sl_kind.value if fr.sl_kind is not None else None,
        fr.tp_kind.value if fr.tp_kind is not None else None,
        fr.trail_kind.value if fr.trail_kind is not None else None,
    )


def _snapshot_mode_a_lifecycles(compiled: NaughtyStrategy) -> dict[str, tuple[object, ...]]:
    out: dict[str, tuple[object, ...]] = {}
    for sym, lfsm in zip(compiled._tradable_symbols, compiled._lifecycles, strict=True):
        ctx = lfsm.ctx
        out[sym] = (
            ctx.state.value,
            ctx.side.name if ctx.side is not None else None,
            ctx.lockout_side.name if ctx.lockout_side is not None else None,
            ctx.hold_bars_elapsed,
            ctx.scale_out_done,
            ctx.be_moved,
            *_risk_kinds(ctx.frozen_risk),
            ctx.oco_side.name if ctx.oco_side is not None else None,
            ctx.oco_entry_order_id is not None,
            ctx.entry_bars_elapsed,
            *_risk_kinds(ctx.oco_frozen_risk),
        )
    return out


def _attach_lifecycle_recorder(
    compiled: Any,
    *,
    record_from_ts: int,
) -> dict[int, dict[str, tuple[object, ...]]]:
    """Wrap ``naughty_finalize_base_step`` on ``compiled`` to record Mode A lifecycles per step."""
    recorded: dict[int, dict[str, tuple[object, ...]]] = {}
    orig_finalize = compiled.naughty_finalize_base_step

    def _wrapped_finalize(ts_event: int, *, allow_orders: bool) -> None:
        orig_finalize(ts_event, allow_orders=allow_orders)
        ts_int = int(ts_event)
        if allow_orders and ts_int >= int(record_from_ts):
            recorded[ts_int] = _snapshot_mode_a_lifecycles(compiled)

    compiled.naughty_finalize_base_step = _wrapped_finalize
    return recorded


def _compare_numeric_or_bool(
    a_val: float | bool,
    b_val: float | bool,
    *,
    atol: float,
) -> tuple[bool, float]:
    if isinstance(a_val, bool) or isinstance(b_val, bool):
        return (bool(a_val) == bool(b_val)), 0.0
    fa = float(a_val)
    fb = float(b_val)
    if math.isnan(fa) and math.isnan(fb):
        return True, 0.0
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return fa == fb, math.inf
    diff = abs(fa - fb)
    return diff <= atol, diff


def _compare_step_traces(
    label: str,
    ref_trace: Sequence[_StepSnapshot],
    other_trace: Sequence[_StepSnapshot],
    *,
    atol: float,
    mismatches: list[str],
) -> float:
    max_diff = 0.0
    if len(ref_trace) != len(other_trace):
        mismatches.append(
            f"{label}: step count mismatch (ref={len(ref_trace)} vs {label}={len(other_trace)})"
        )

    def _check_val(ts: int, tag: str, rv: float | bool, ov: float | bool) -> None:
        nonlocal max_diff
        ok, diff = _compare_numeric_or_bool(rv, ov, atol=atol)
        if math.isfinite(diff):
            max_diff = max(max_diff, diff)
        if not ok:
            mismatches.append(f"{label} ts={ts} {tag} ref={rv} != {ov}")

    def _check_map(
        ts: int,
        kind: str,
        ref_map: Mapping[str, float | bool],
        oth_map: Mapping[str, float | bool],
        prefix: str = "",
    ) -> None:
        for key in sorted(set(ref_map) | set(oth_map)):
            tag = f"{kind}[{prefix}{key}]"
            if key not in ref_map or key not in oth_map:
                mismatches.append(f"{label} ts={ts} {tag} missing")
            else:
                _check_val(ts, tag, ref_map[key], oth_map[key])

    def _check_opt_float_list(
        ts: int, tag: str, r_vals: Sequence[float | None], o_vals: Sequence[float | None]
    ) -> None:
        if len(r_vals) != len(o_vals):
            mismatches.append(f"{label} ts={ts} {tag} len {len(r_vals)} != {len(o_vals)}")
            return
        for lane_i, (rv, ov) in enumerate(zip(r_vals, o_vals, strict=True)):
            _check_val(
                ts,
                f"{tag}[{lane_i}]",
                math.nan if rv is None else float(rv),
                math.nan if ov is None else float(ov),
            )

    def _check_eq(ts: int, tag: str, rv: object, ov: object) -> None:
        if rv != ov:
            mismatches.append(f"{label} ts={ts} {tag} ref={rv} != {ov}")

    for ref_s, oth_s in zip(ref_trace, other_trace, strict=False):
        if ref_s.ts_event != oth_s.ts_event:
            mismatches.append(
                f"{label}: timestamp mismatch (ref={ref_s.ts_event} vs {label}={oth_s.ts_event})"
            )
            continue
        ts = ref_s.ts_event
        for kind, r_nested, o_nested in (
            ("watch", ref_s.watched, oth_s.watched),
            ("signal", ref_s.signals, oth_s.signals),
        ):
            for sym in sorted(set(r_nested) | set(o_nested)):
                _check_map(ts, kind, r_nested.get(sym, {}), o_nested.get(sym, {}), f"{sym}.")
        _check_map(ts, "weight", ref_s.weights, oth_s.weights)
        _check_eq(ts, "hold_latches", ref_s.hold_latches, oth_s.hold_latches)
        _check_eq(
            ts, "universe_select_states", ref_s.universe_select_states, oth_s.universe_select_states
        )
        r_vw, o_vw = ref_s.value_when_latches, oth_s.value_when_latches
        if set(r_vw) != set(o_vw):
            _check_eq(ts, "value_when_latches keys", sorted(r_vw), sorted(o_vw))
        else:
            for sid_k in sorted(r_vw):
                _check_opt_float_list(ts, f"value_when[{sid_k}]", r_vw[sid_k], o_vw[sid_k])
        r_srs, o_srs = ref_s.session_range_states, oth_s.session_range_states
        if set(r_srs) != set(o_srs):
            _check_eq(ts, "session_range_states keys", sorted(r_srs), sorted(o_srs))
        else:
            for sid_k in sorted(r_srs):
                r_sr, o_sr = r_srs[sid_k], o_srs[sid_k]
                _check_eq(
                    ts,
                    f"session_range[{sid_k}].last_session_ids",
                    r_sr.get("last_session_ids"),
                    o_sr.get("last_session_ids"),
                )
                for field_k in ("running_high", "running_low"):
                    _check_opt_float_list(
                        ts,
                        f"session_range[{sid_k}].{field_k}",
                        r_sr.get(field_k, []),
                        o_sr.get(field_k, []),
                    )
    return max_diff


def _plan_has_iir_indicator(plan: StrategyPlan) -> bool:
    """Return True if ``plan`` contains any infinite-impulse-response or path-dependent slot."""
    if plan.universe_spec.needs_select_exec:
        return True
    iir_types = (
        EmaExpr,
        RmaExpr,
        DemaExpr,
        RsiExpr,
        KamaExpr,
        AtrExpr,
        EwmaExpr,
        AdxExpr,
        MacdNode,
        KeltnerNode,
    )
    return any(
        isinstance(slot.expr, iir_types)
        or (isinstance(slot.expr, BBandsNode) and slot.expr.ma == "ema")
        or (isinstance(slot.expr, BarStateExpr) and slot.expr.kind is BarStateKind.LISTING_AGE)
        for slot in plan.slots
    )


def _required_checkpoint_warmup_bars(
    plan: StrategyPlan,
    strategy: Strategy,
    *,
    base_timeframe: str,
) -> int:
    """Compute exact base-bar lookback needed to hydrate FIR indicators across all timeframes."""
    base_ns = parse_timeframe_ns(base_timeframe)
    req = 1
    for tf in plan.timeframes:
        tf_warmup = int(plan.warmup_by_tf.get(tf, 0))
        req = max(
            req,
            tf_warmup
            if tf == base_timeframe
            else (tf_warmup + 2) * max(1, parse_timeframe_ns(tf) // base_ns),
        )
    w_spec = strategy.weights_spec
    if w_spec is not None and w_spec.model is not None:
        req = max(req, model_history_window(w_spec.model))
    return req


def _resolve_parity_indices(
    n_bars: int,
    *,
    plan_warmup: int,
    warmup_bars: int | None,
    restart_bar: int | None,
) -> tuple[int, int]:
    if n_bars < 3:
        raise ValueError(f"verify_parity requires at least 3 base bars, got {n_bars}")

    if warmup_bars is None:
        w_idx = (
            plan_warmup if (0 < plan_warmup < n_bars - 1) else max(1, min(n_bars - 2, n_bars // 3))
        )
    else:
        if isinstance(warmup_bars, bool) or not (1 <= int(warmup_bars) < n_bars - 1):
            raise ValueError(
                f"warmup_bars must satisfy 1 <= warmup_bars < {n_bars - 1}, got {warmup_bars!r}"
            )
        w_idx = int(warmup_bars)

    if restart_bar is None:
        r_idx = w_idx + max(1, (n_bars - w_idx) // 2)
    else:
        if isinstance(restart_bar, bool) or not (w_idx < int(restart_bar) < n_bars):
            raise ValueError(
                f"restart_bar must satisfy {w_idx} < restart_bar < {n_bars}, got {restart_bar!r}"
            )
        r_idx = int(restart_bar)
    return w_idx, r_idx


def verify_parity(
    strategy: Strategy,
    *,
    data: Mapping[str, Any],
    timeframe: str,
    warmup_bars: int | None = None,
    restart_bar: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | str | None = None,
    bar_timestamps: BarTimestampAlignment = "close",
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    atol: float = 1e-9,
) -> ParityReport:
    """Verify 3-way replay & checkpoint parity across batch, hydrated, and restarted execution.

    Compares across the post-warmup evaluation window ``[W .. N)``:
      (a) Full batch compiled strategy fed bars ``[0 .. N)`` (plus ``BacktestEngine`` trade check),
      (b) Fresh compiled strategy hydrated via ``naughty_hydrate_warmup_frames([0 .. W))`` then
          fed ``[W .. N)`` incrementally,
      (c) Fresh compiled strategy hydrated via ``naughty_hydrate_warmup_frames([0 .. W))``, fed
          ``[W .. R)``, checkpointed via ``on_save()``, loaded into a brand-new compiled strategy
          via ``on_load()``, and fed ``[R .. N)``.

    ``bar_timestamps`` matches :func:`naughty.run` (``"close"`` default, or ``"open"`` to shift
    open-timestamped input frames forward by one bar duration once at ingestion).
    """
    if not isinstance(data, Mapping) or not data:
        raise ValueError("data must be a non-empty mapping of symbol -> DataFrame")
    _validate_bar_timestamps(bar_timestamps)
    if isinstance(atol, bool) or not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError(f"atol must be a finite non-negative float, got {atol!r}")
    eff_atol = float(atol)

    resolved_fees: Fees | None
    if isinstance(fees, str):
        presets = build_hl_fee_presets()
        key = fees.strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown fees preset {fees!r}; choose from {sorted(presets)}")
        resolved_fees = presets[key]
    else:
        resolved_fees = fees

    venue_spec = resolve_venue_spec(
        venue if venue is not None else "BINANCE_PERP",
        fees=resolved_fees,
    )
    pre_plan = strategy.inspect(timeframe=timeframe)
    full_dataset = _prepare_dataset(
        data,
        timeframe=timeframe,
        required_timeframes=pre_plan.timeframes,
        venue_spec=venue_spec,
        referenced_symbols=pre_plan.referenced_symbols,
        bar_timestamps=bar_timestamps,
        reference_symbols=frozenset(pre_plan.reference_symbols),
    )

    ref_set = full_dataset.reference_symbols
    ref_tuple = tuple(sorted(ref_set))
    tradable_ts_parts = [
        full_dataset.bars_by_symbol_tf[sym][timeframe].ts_event
        for sym in full_dataset.instrument_id_strs
        if sym not in ref_set and timeframe in full_dataset.bars_by_symbol_tf[sym]
    ]
    all_ts = (
        np.unique(np.concatenate(tradable_ts_parts))
        if tradable_ts_parts
        else np.empty(0, dtype=np.int64)
    )
    w_idx, r_idx = _resolve_parity_indices(
        int(all_ts.size),
        plan_warmup=int(pre_plan.warmup_by_tf.get(timeframe, 0)),
        warmup_bars=warmup_bars,
        restart_bar=restart_bar,
    )

    ts_list = [int(t) for t in all_ts]
    ts_w = ts_list[w_idx]
    ts_r = ts_list[r_idx]
    eval_ts = ts_list[w_idx:]

    def _frames_window(ts_min: int | None, ts_excl: int) -> dict[str, pl.DataFrame]:
        out: dict[str, pl.DataFrame] = {}
        for sym in full_dataset.instrument_id_strs:
            s = _slice_bar_series(
                full_dataset.bars_by_symbol_tf[sym][timeframe],
                ts_min=ts_min,
                ts_max_exclusive=ts_excl,
            )
            out[sym] = pl.DataFrame(
                {
                    "ts_event": s.ts_event,
                    "open": s.open,
                    "high": s.high,
                    "low": s.low,
                    "close": s.close,
                    "volume": s.volume,
                    **s.aux,
                }
            )
        return out

    frames_0_w = _frames_window(None, ts_w)
    c2_start_ts: int | None = None
    if not _plan_has_iir_indicator(pre_plan):
        req_bars = _required_checkpoint_warmup_bars(pre_plan, strategy, base_timeframe=timeframe)
        trunc_start_idx = max(0, r_idx - req_bars)
        if trunc_start_idx > 0:
            c2_start_ts = ts_list[trunc_start_idx]
    frames_c2_warmup = _frames_window(c2_start_ts, ts_r)
    post_warmup_dataset = _slice_prepared_dataset(full_dataset, ts_min=ts_w)
    inst_ids = full_dataset.instrument_id_strs

    resolved_ffill_limit = resolve_ffill_limit(ffill_limit, timeframe)

    def _compile_fresh() -> NaughtyStrategy:
        return _clone_strategy_fresh(strategy).compile(
            instruments=inst_ids,
            timeframe=timeframe,
            missing_bar=missing_bar,
            ffill_limit=resolved_ffill_limit,
            stale_position=stale_position,
            reference_only=ref_tuple,
        )

    def _run_bt(
        dataset: _PreparedDataset,
        *,
        warmup_frames: dict[str, pl.DataFrame] | None = None,
        record_lifecycles: bool = False,
    ) -> tuple[NaughtyStrategy, Any, dict[int, dict[str, tuple[object, ...]]]]:
        comp = _compile_fresh()
        if warmup_frames is not None:
            comp.naughty_hydrate_warmup_frames(warmup_frames, base_timeframe=timeframe)
        rec = (
            _attach_lifecycle_recorder(comp, record_from_ts=ts_w)
            if record_lifecycles and pre_plan.mode is StrategyMode.MODE_A
            else {}
        )
        res = execute_nautilus_backtest(
            comp, dataset=dataset, capital=capital, strategy_name=strategy.name
        )
        return comp, res, rec

    # Path (a): Full batch step-by-step on [0 .. N) + BacktestEngine sanity check
    trace_a = _step_compiled_range(
        _compile_fresh(), full_dataset, ts_list, record_from_ts=ts_w, capital=capital
    )
    _, batch_res, batch_lifecycles = _run_bt(full_dataset, record_lifecycles=True)
    batch_trades = int(batch_res.metrics["trade_count"])
    batch_trades_df = batch_res.trades()
    warmup_trades = (
        int(batch_trades_df.filter(pl.col("ts_opened") < ts_w).height)
        if batch_trades_df.height > 0 and "ts_opened" in batch_trades_df.columns
        else 0
    )

    # Path (b): Hydrated [0 .. W) -> incremental [W .. N) + BacktestEngine trade check
    comp_b = _compile_fresh()
    comp_b.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
    trace_b = _step_compiled_range(
        comp_b, full_dataset, eval_ts, record_from_ts=ts_w, capital=capital
    )
    _, hydrated_res, hydrated_lifecycles = _run_bt(
        post_warmup_dataset, warmup_frames=frames_0_w, record_lifecycles=True
    )
    hydrated_trades = int(hydrated_res.metrics["trade_count"])

    # Path (c): Hydrated [0 .. W) -> [W .. R) -> on_save() -> brand-new on_load() -> [R .. N)
    comp_c1 = _compile_fresh()
    comp_c1.naughty_hydrate_warmup_frames(frames_0_w, base_timeframe=timeframe)
    trace_c1 = _step_compiled_range(
        comp_c1, full_dataset, ts_list[w_idx:r_idx], record_from_ts=ts_w, capital=capital
    )
    saved_blob = comp_c1.on_save()

    comp_c2 = _compile_fresh()
    comp_c2.on_load(saved_blob)
    comp_c2.naughty_hydrate_warmup_frames(frames_c2_warmup, base_timeframe=timeframe)
    trace_c2 = _step_compiled_range(
        comp_c2, full_dataset, ts_list[r_idx:], record_from_ts=ts_r, capital=capital
    )
    trace_c = [*trace_c1, *trace_c2]

    mismatches: list[str] = []
    max_diff = max(
        _compare_step_traces("hydrated", trace_a, trace_b, atol=eff_atol, mismatches=mismatches),
        _compare_step_traces("checkpoint", trace_a, trace_c, atol=eff_atol, mismatches=mismatches),
    )

    trade_parity_checked = warmup_trades == 0
    if trade_parity_checked:
        if batch_trades != hydrated_trades:
            mismatches.append(
                f"trade_count mismatch: batch_trades={batch_trades} != "
                f"hydrated_trades={hydrated_trades}"
            )
        if pre_plan.mode is StrategyMode.MODE_A:
            for ts_ev in sorted(set(batch_lifecycles) | set(hydrated_lifecycles)):
                b_lc = batch_lifecycles.get(ts_ev)
                h_lc = hydrated_lifecycles.get(ts_ev)
                if b_lc != h_lc:
                    mismatches.append(
                        f"hydrated ts={ts_ev} lifecycle ref={b_lc} != hydrated={h_lc}"
                    )
    else:
        logger.debug(
            "Skipping trade/lifecycle parity for %r because %d trade(s) opened during warmup.",
            strategy.name,
            warmup_trades,
        )

    if pre_plan.mode is StrategyMode.MODE_A:
        pre_restart_post_w_dataset = _slice_prepared_dataset(
            full_dataset, ts_min=ts_w, ts_max_exclusive=ts_r
        )
        comp_c1_bt, _, _ = _run_bt(pre_restart_post_w_dataset, warmup_frames=frames_0_w)
        comp_c2_bt = _compile_fresh()
        comp_c2_bt.on_load(comp_c1_bt.on_save())
        for sym, l1, l2 in zip(
            comp_c1_bt._tradable_symbols,
            comp_c1_bt._lifecycles,
            comp_c2_bt._lifecycles,
            strict=True,
        ):
            d1 = l1.ctx.to_dict()
            d2 = l2.ctx.to_dict()
            if d1 != d2:
                mismatches.append(
                    f"checkpoint lifecycle[{sym}] on_save/on_load mismatch: {d1} != {d2}"
                )

    return ParityReport(
        passed=len(mismatches) == 0,
        mode=pre_plan.mode,
        compared_bars=len(eval_ts),
        max_abs_diff=max_diff,
        mismatches=tuple(mismatches),
        batch_trades=batch_trades,
        hydrated_trades=hydrated_trades,
        trade_parity_checked=trade_parity_checked,
        warmup_trades_skipped=warmup_trades,
    )


__all__ = [
    "ParityReport",
    "verify_parity",
]
