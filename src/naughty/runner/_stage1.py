"""Stage-1 PIT universe candidate pruning and coarse two-stage adapter pre-scanning."""

from dataclasses import replace
from typing import Any, NamedTuple
lazy from collections.abc import Iterable, Sequence

import numpy as np

lazy from naughty.adapters.oxarchive.client import _SUBHOURLY_ONLY_STREAMS
lazy from naughty.compiler.precompute import evaluate_stage1_universe_mask, sorted_ts_union
lazy from naughty.cs import CsExpr
lazy from naughty.expr import (
    BarField,
    BinaryExpr,
    ClipExpr,
    CompilationError,
    Expr,
    ExprDType,
    FfillLimitInput,
    LiteralExpr,
    SessionClockExpr,
    TimeframeExpr,
    UnaryExpr,
    WhenExpr,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.expr.ast import _SymbolLeafExpr
lazy from naughty.expr.session import SessionRangeNode
lazy from naughty.runner.data import (
    _DAY_NS,
    _HOUR_NS,
    _MONDAY_EPOCH_OFFSET_NS,
    QuantizedOhlcv,
    _load_adapter_bundles,
    _prepare_dataset,
    _PreparedDataset,
    _quantize_fixed_f64,
    _series_to_quantized_only,
)
lazy from naughty.runner.venues import (
    PRESET_VENUES,
    AssetClass,
    Fees,
    VenueSpec,
    resolve_venue_spec,
)
lazy from naughty.strategy import (
    DurationKind,
    InstrumentsInput,
    MissingBarPolicy,
    Strategy,
    StrategyPlan,
    Universe,
)
lazy from naughty.streams import AdapterDataBundle


def universe_with_common_excludes(plans: Sequence[StrategyPlan]) -> Universe:
    """Return representative ``Universe`` retaining only excludes shared across all ``plans``."""
    first_uni = plans[0].universe_spec
    common_exclude = tuple(
        s for s in first_uni.exclude if all(s in p.universe_spec.exclude for p in plans)
    )
    if common_exclude == first_uni.exclude:
        return first_uni
    return first_uni.with_exclude(common_exclude)


def _universe_needs_stage1_override(spec: Universe) -> bool:
    """Return ``True`` when Stage-1 selection depends on non-selected candidates."""
    return (
        (spec.where is not None and spec.where.has_cs_node())
        or (spec.by is not None and spec.by.has_cs_node())
        or (spec.min_size is not None and spec.min_size > 1)
        or spec.buffer > 0
    )


class _Stage1CoarseRequirements(NamedTuple):
    uni_tfs: frozenset[str]
    uni_streams: frozenset[str]
    uni_ref_syms: frozenset[str]
    every_ns: int | None


def _inspect_stage1_coarse_spec(
    spec: Universe,
    *,
    base_timeframe: str,
    base_tf_ns: int,
) -> _Stage1CoarseRequirements | None:
    """Verify ``spec`` can execute losslessly on a ``>= 1h`` Stage-1 coarse dataset."""
    resolved = spec.resolve_for_timeframe(base_timeframe)
    if _universe_needs_stage1_override(resolved) and not resolved.needs_select_exec:
        return None
    if base_tf_ns < _HOUR_NS:
        age_spec = resolved.min_age_spec
        if age_spec is not None and age_spec.kind is DurationKind.BARS:
            return None
        if isinstance(resolved.max_stale, int):
            return None

    initial_tf: str | None = base_timeframe if base_tf_ns >= _HOUR_NS else None
    uni_tfs: set[str] = set()
    uni_streams: set[str] = set()
    uni_refs: set[str] = set()

    stack: list[tuple[Expr[Any], str | None]] = [
        (expr, initial_tf) for expr in (resolved.where, resolved.by) if expr is not None
    ]
    seen: set[tuple[int, str | None]] = set()
    while stack:
        node, cur_tf = stack.pop()
        visit_key = (id(node), cur_tf)
        if visit_key in seen:
            continue
        seen.add(visit_key)

        if isinstance(node, TimeframeExpr):
            tf_ns = parse_timeframe_ns(node.timeframe)
            if tf_ns < _HOUR_NS:
                return None
            uni_tfs.add(node.timeframe)
            stack.append((node.operand, node.timeframe))
            continue

        if cur_tf is None:
            if not isinstance(
                node,
                LiteralExpr | UnaryExpr | BinaryExpr | ClipExpr | WhenExpr | CsExpr,
            ):
                return None
        else:
            if isinstance(node, _SymbolLeafExpr | SessionClockExpr | SessionRangeNode):
                uni_tfs.add(cur_tf)
            req_s = node.required_streams()
            if req_s:
                uni_streams.update(req_s)
            ref_s = node.referenced_symbols()
            if ref_s:
                uni_refs.update(ref_s)
        stack.extend((child, cur_tf) for child in node.children())

    if not uni_tfs or (uni_streams & _SUBHOURLY_ONLY_STREAMS):
        return None
    every_ns = resolved.resolve_every_ns(base_timeframe)
    if base_tf_ns < _HOUR_NS and every_ns is not None and every_ns < _HOUR_NS:
        return None
    return _Stage1CoarseRequirements(
        uni_tfs=frozenset(uni_tfs),
        uni_streams=frozenset(uni_streams),
        uni_ref_syms=frozenset(uni_refs),
        every_ns=every_ns,
    )


def _collect_stage1_scope(
    specs: Iterable[Universe],
    *,
    base_timeframe: str,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Collect Stage-1 timeframes, streams, bar fields, referenced symbols, and common excludes."""
    needed_tfs: set[str] = {base_timeframe}
    needed_streams: set[str] = set()
    needed_bar_fields: set[str] = {"close"}
    needed_refs: set[str] = set()
    common_excluded: set[str] | None = None
    seen_nodes: set[int] = set()

    for spec in specs:
        excl = set(spec.exclude)
        common_excluded = excl if common_excluded is None else (common_excluded & excl)
        for root in (spec.where, spec.by):
            if root is None:
                continue
            needed_streams.update(root.required_streams())
            needed_refs.update(root.referenced_symbols())
            stack: list[Expr[Any]] = [root]
            while stack:
                node = stack.pop()
                nid = id(node)
                if nid in seen_nodes:
                    continue
                seen_nodes.add(nid)
                if isinstance(node, TimeframeExpr):
                    needed_tfs.add(node.timeframe)
                elif isinstance(node, BarField):
                    needed_bar_fields.add(node.field)
                stack.extend(node.children())

    return (
        frozenset(needed_tfs),
        frozenset(needed_streams),
        frozenset(needed_bar_fields),
        frozenset(needed_refs),
        frozenset(common_excluded or ()),
    )


def _build_stage1_quantized_ohlcv(
    dataset: _PreparedDataset,
    *,
    needed_syms: frozenset[str] | None = None,
    needed_tfs: frozenset[str] | None = None,
    needed_streams: frozenset[str] | None = None,
    needed_bar_fields: frozenset[str] | None = None,
) -> dict[tuple[str, str], QuantizedOhlcv]:
    """Quantize Stage-1 OHLCV + required aux arrays directly in vectorized NumPy."""
    ref_set = dataset.reference_symbols
    venue_spec = dataset.venue_spec
    equity_vspec = PRESET_VENUES["EQUITY"]
    inst_specs = dataset.instrument_specs
    precisions = dataset.price_precisions
    bars_by_sym = dataset.bars_by_symbol_tf
    need_all_fields = needed_bar_fields is None
    need_o = need_all_fields or "open" in needed_bar_fields
    need_h = need_all_fields or "high" in needed_bar_fields
    need_l = need_all_fields or "low" in needed_bar_fields
    need_v = need_all_fields or "volume" in needed_bar_fields
    out: dict[tuple[str, str], QuantizedOhlcv] = {}

    for alias in dataset.instrument_id_strs:
        if needed_syms is not None and alias not in needed_syms:
            continue
        tf_map = bars_by_sym.get(alias)
        if not tf_map:
            continue
        spec_inst = inst_specs.get(alias)
        if spec_inst is not None:
            for tf_key, bar_series in tf_map.items():
                if needed_tfs is not None and tf_key not in needed_tfs:
                    continue
                q_ohlcv = _series_to_quantized_only(
                    bar_series, instrument=spec_inst, timeframe=tf_key
                )
                if q_ohlcv is None:
                    continue
                if needed_streams is not None:
                    slim_aux = (
                        {k: v for k, v in q_ohlcv.aux.items() if k in needed_streams}
                        if (needed_streams and q_ohlcv.aux)
                        else {}
                    )
                    q_ohlcv = QuantizedOhlcv(
                        q_ohlcv.ts_event,
                        q_ohlcv.open,
                        q_ohlcv.high,
                        q_ohlcv.low,
                        q_ohlcv.close,
                        q_ohlcv.volume,
                        slim_aux,
                    )
                out[(alias, tf_key)] = q_ohlcv
            continue

        synth_vspec = equity_vspec if alias in ref_set else venue_spec
        p_prec = min(max(int(precisions[alias]), 0), 8)
        s_prec = 0 if synth_vspec.asset_class is AssetClass.EQUITY else 6
        for tf_key, bar_series in tf_map.items():
            if needed_tfs is not None and tf_key not in needed_tfs:
                continue
            if len(bar_series) == 0:
                continue
            q_open = _quantize_fixed_f64(bar_series.open, p_prec) if need_o else bar_series.open
            if need_h:
                hi_arr = np.maximum(bar_series.high, bar_series.open)
                np.maximum(hi_arr, bar_series.close, out=hi_arr)
                q_high = _quantize_fixed_f64(hi_arr, p_prec)
            else:
                q_high = bar_series.high
            if need_l:
                lo_arr = np.minimum(bar_series.low, bar_series.open)
                np.minimum(lo_arr, bar_series.close, out=lo_arr)
                q_low = _quantize_fixed_f64(lo_arr, p_prec)
            else:
                q_low = bar_series.low
            q_close = _quantize_fixed_f64(bar_series.close, p_prec)
            q_vol = _quantize_fixed_f64(bar_series.volume, s_prec) if need_v else bar_series.volume
            slim_aux = (
                bar_series.aux
                if needed_streams is None
                else (
                    {k: v for k, v in bar_series.aux.items() if k in needed_streams}
                    if (needed_streams and bar_series.aux)
                    else {}
                )
            )
            out[(alias, tf_key)] = QuantizedOhlcv(
                bar_series.ts_event,
                q_open,
                q_high,
                q_low,
                q_close,
                q_vol,
                slim_aux,
            )
    return out


def _evaluate_stage1_universe_plans(
    dataset: _PreparedDataset,
    plans: Sequence[StrategyPlan],
    *,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
) -> tuple[set[str], dict[tuple[Any, ...], dict[int, frozenset[str]]]] | None:
    """Evaluate all unique Stage-1 ``Universe`` specs in ``plans`` over ``dataset``."""
    unique_specs: dict[tuple[Any, ...], Universe] = {}
    alias_keys: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
    for p in plans:
        resolved = p.universe_spec.resolve_for_timeframe(dataset.timeframe)
        if _universe_needs_stage1_override(resolved) and not resolved.needs_select_exec:
            return None
        res_key = resolved.cse_key()
        unique_specs.setdefault(res_key, resolved)
        raw_key = p.universe_spec.cse_key()
        alias_keys.setdefault(res_key, set()).update((res_key, raw_key))

    needed_tfs, needed_streams, needed_bar_fields, needed_refs, common_excluded = (
        _collect_stage1_scope(
            unique_specs.values(),
            base_timeframe=dataset.timeframe,
        )
    )
    needed_syms = frozenset(
        s
        for s in dataset.instrument_id_strs
        if s in needed_refs or (s not in dataset.reference_symbols and s not in common_excluded)
    )
    probe_insts = {k: v for k, v in dataset.instrument_id_strs.items() if k in needed_syms}
    probe_refs = dataset.reference_symbols & needed_syms
    if not any(s not in probe_refs for s in probe_insts):
        return None

    quantized_ohlcv = _build_stage1_quantized_ohlcv(
        dataset,
        needed_syms=needed_syms,
        needed_tfs=needed_tfs,
        needed_streams=needed_streams,
        needed_bar_fields=needed_bar_fields,
    )
    if not quantized_ohlcv:
        return None

    ref_tuple = tuple(sorted(probe_refs))
    eff_ffill = resolve_ffill_limit(ffill_limit, dataset.timeframe)
    zero_weight = LiteralExpr(0.0, ExprDType.FLOAT)
    cse_cache: dict[Any, Any] = {}
    ever_picked: set[str] = set()
    overrides: dict[tuple[Any, ...], dict[int, frozenset[str]]] = {}

    for spec_key, spec in unique_specs.items():
        probe = Strategy("__stage1_probe__").universe(spec).weights(zero_weight)
        probe_plan = probe.inspect(
            timeframe=dataset.timeframe,
            instruments=probe_insts,
            reference_only=ref_tuple,
        )
        if probe_plan.universe_where_slot is None:
            return None
        mask_res = evaluate_stage1_universe_mask(
            plan=probe_plan,
            quantized_ohlcv_by_sym_tf=quantized_ohlcv,
            missing_bar=missing_bar,
            ffill_limit=eff_ffill,
            cse_cache=cse_cache,
        )
        if mask_res is None:
            continue

        u_arr = mask_res.mask_2d
        probe_tradable = mask_res.tradable_symbols
        base_ts_grid = mask_res.base_ts_ns
        for idx_i in np.flatnonzero(np.any(u_arr, axis=0)):
            ever_picked.add(probe_tradable[int(idx_i)])
        if _universe_needs_stage1_override(spec):
            sched: dict[int, frozenset[str]] = {}
            change_rows = (
                np.concatenate(([0], np.flatnonzero(np.any(u_arr[1:] != u_arr[:-1], axis=1)) + 1))
                if u_arr.shape[0] > 1
                else np.zeros(1, dtype=np.intp)
            )
            for row_i in change_rows.tolist():
                sched[int(base_ts_grid[row_i])] = frozenset(
                    probe_tradable[int(i)] for i in np.flatnonzero(u_arr[row_i])
                )
            for k_alias in alias_keys[spec_key]:
                overrides[k_alias] = sched

    return ever_picked, overrides


def _tradable_base_ts_union(
    dataset: _PreparedDataset,
    symbols: Iterable[str],
) -> np.ndarray:
    base_tf = dataset.timeframe
    parts = [
        base_s.ts_event
        for sym in symbols
        if (base_s := dataset.bars_by_symbol_tf.get(sym, {}).get(base_tf)) is not None
        and len(base_s) > 0
    ]
    return sorted_ts_union(parts)


def _can_prune_with_kept_timestamps(
    dataset: _PreparedDataset,
    full_ts: np.ndarray,
    kept_ts: np.ndarray,
) -> bool:
    """Verify pruning never drops an active on-grid clock step for any initialized kept symbol."""
    if kept_ts.size == 0:
        return False
    if kept_ts.shape == full_ts.shape and bool(np.array_equal(kept_ts, full_ts)):
        return True

    pos = np.searchsorted(kept_ts, full_ts)
    in_kept = (pos < kept_ts.size) & (kept_ts[np.minimum(pos, kept_ts.size - 1)] == full_ts)
    extra_ts = full_ts[~in_kept]
    if extra_ts.size == 0:
        return True

    base_tf_ns = parse_timeframe_ns(dataset.timeframe)
    std_origin = _MONDAY_EPOCH_OFFSET_NS if (base_tf_ns % (7 * _DAY_NS) == 0) else 0
    if int(np.count_nonzero(((kept_ts - std_origin) % base_tf_ns) == 0)) * 2 >= int(kept_ts.size):
        grid_origin = std_origin
    else:
        phases, counts = np.unique(kept_ts % base_tf_ns, return_counts=True)
        grid_origin = int(phases[int(np.argmax(counts))])

    on_grid_extra = extra_ts[((extra_ts - grid_origin) % base_tf_ns) == 0]
    if on_grid_extra.size == 0:
        return True

    # On-grid timestamps present only on never-picked coins are harmless strictly before any
    # kept tradable coin lists (all kept tradable coins have has_init=False and 0 positions).
    if int(on_grid_extra[-1]) >= int(kept_ts[0]):
        return False

    base_tf = dataset.timeframe
    for ref_sym in dataset.reference_symbols:
        ref_s = dataset.bars_by_symbol_tf.get(ref_sym, {}).get(base_tf)
        if ref_s is None or len(ref_s) == 0:
            continue
        r_ts = ref_s.ts_event
        after_ref_init = on_grid_extra[on_grid_extra > int(r_ts[0])]
        if after_ref_init.size == 0:
            continue
        r_pos = np.searchsorted(r_ts, after_ref_init)
        r_has = (r_pos < r_ts.size) & (r_ts[np.minimum(r_pos, r_ts.size - 1)] == after_ref_init)
        if not bool(np.all(r_has)):
            return False

    return True


def _plans_eligible_for_stage1_pruning(
    plans: Sequence[StrategyPlan],
    *,
    symbol: str | None,
    symbols: Sequence[str] | None,
    instruments: InstrumentsInput | None,
) -> bool:
    return (
        bool(plans)
        and symbol is None
        and symbols is None
        and instruments is None
        and all(
            not p.uses_portfolio_model
            and (p.universe_spec.is_ranked or p.universe_where_slot is not None)
            for p in plans
        )
    )


def prune_never_picked_universe_symbols(
    dataset: _PreparedDataset,
    *,
    plans: Sequence[StrategyPlan],
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    instruments: InstrumentsInput | None = None,
    referenced_symbols: frozenset[str] = frozenset(),
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
) -> _PreparedDataset:
    """Prune tradable candidate symbols never selected by Stage-1 ``Universe`` across ``plans``."""
    if not _plans_eligible_for_stage1_pruning(
        plans, symbol=symbol, symbols=symbols, instruments=instruments
    ):
        return dataset

    tradable_syms = [s for s in dataset.instrument_id_strs if s not in dataset.reference_symbols]
    if len(tradable_syms) <= 1:
        return dataset

    eval_res = _evaluate_stage1_universe_plans(
        dataset,
        plans,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
    )
    if eval_res is None:
        return dataset
    ever_picked, overrides = eval_res
    if not ever_picked:
        return dataset

    keep_tradable = ever_picked | (referenced_symbols & set(tradable_syms))
    if not (0 < len(keep_tradable) < len(tradable_syms)):
        return dataset

    full_ts = _tradable_base_ts_union(dataset, tradable_syms)
    kept_ts = _tradable_base_ts_union(dataset, keep_tradable)
    if not _can_prune_with_kept_timestamps(dataset, full_ts, kept_ts):
        return dataset

    keep_all = keep_tradable | set(dataset.reference_symbols)
    return _PreparedDataset(
        timeframe=dataset.timeframe,
        venue_spec=dataset.venue_spec,
        instrument_id_strs={k: v for k, v in dataset.instrument_id_strs.items() if k in keep_all},
        price_precisions={k: v for k, v in dataset.price_precisions.items() if k in keep_all},
        bars_by_symbol_tf={k: v for k, v in dataset.bars_by_symbol_tf.items() if k in keep_all},
        reference_symbols=dataset.reference_symbols,
        instrument_specs={k: v for k, v in dataset.instrument_specs.items() if k in keep_all},
        ticks_by_symbol={k: v for k, v in dataset.ticks_by_symbol.items() if k in keep_all},
        stage1_universe_overrides=overrides,
    )


def _try_adapter_two_stage_pruning(
    adapters: Sequence[Any],
    *,
    plan: StrategyPlan,
    target_plans: Sequence[StrategyPlan],
    timeframe: str,
    referenced_symbols: frozenset[str],
    base_reference_symbols: frozenset[str],
    adapter_start: str | None,
    adapter_end: str | None,
    start_ns: int | None,
    end_ns: int | None,
    venue: str | VenueSpec | None,
    fees: Fees | None,
    missing_bar: MissingBarPolicy,
    ffill_limit: FfillLimitInput,
) -> tuple[tuple[str, ...], dict[tuple[Any, ...], dict[int, frozenset[str]]]] | None:
    """Run a lightweight ``>= 1h`` Stage-1 scan before fine-grained ``< 1h`` / tick data loads."""
    if missing_bar != "ffill" or not any(
        (cap := ad.capabilities()).tradeable and cap.provides_ohlcv for ad in adapters
    ):
        return None

    base_tf_ns = parse_timeframe_ns(timeframe)
    if base_tf_ns >= _HOUR_NS and plan.min_resolution != "tick":
        return None

    all_uni_tfs: set[str] = set()
    all_uni_streams: set[str] = set()
    all_uni_refs: set[str] = set()
    all_every_ns: set[int] = set()
    for p in target_plans:
        spec_req = _inspect_stage1_coarse_spec(
            p.universe_spec, base_timeframe=timeframe, base_tf_ns=base_tf_ns
        )
        if spec_req is None:
            return None
        all_uni_tfs.update(spec_req.uni_tfs)
        all_uni_streams.update(spec_req.uni_streams)
        all_uni_refs.update(spec_req.uni_ref_syms)
        if spec_req.every_ns is not None:
            all_every_ns.add(spec_req.every_ns)

    if base_tf_ns >= _HOUR_NS:
        coarse_tf = timeframe
    elif all(parse_timeframe_ns(t) % _HOUR_NS == 0 for t in all_uni_tfs) and all(
        ev % _HOUR_NS == 0 for ev in all_every_ns
    ):
        coarse_tf = "1h"
    else:
        finest_tf = min(all_uni_tfs, key=parse_timeframe_ns)
        finest_ns = parse_timeframe_ns(finest_tf)
        if not (
            all(parse_timeframe_ns(t) % finest_ns == 0 for t in all_uni_tfs)
            and all(ev % finest_ns == 0 for ev in all_every_ns)
        ):
            return None
        coarse_tf = finest_tf

    coarse_tf_ns = parse_timeframe_ns(coarse_tf)
    stage1_tfs = tuple(dict.fromkeys([coarse_tf, *sorted(all_uni_tfs, key=parse_timeframe_ns)]))
    stage1_uni = universe_with_common_excludes(target_plans)
    stage1_plan = replace(
        plan,
        base_timeframe=coarse_tf,
        timeframes=stage1_tfs,
        required_streams=frozenset(all_uni_streams),
        referenced_symbols=frozenset(all_uni_refs),
        min_resolution="bar",
        universe_spec=stage1_uni,
    )

    (
        s1_bars,
        s1_insts,
        s1_specs,
        s1_bundle_refs,
        _s1_ticks,
        s1_venue,
        s1_fees,
    ) = _load_adapter_bundles(
        adapters,
        plan=stage1_plan,
        timeframe=coarse_tf,
        symbol=None,
        symbols=None,
        instruments=None,
        start=adapter_start,
        end=adapter_end,
    )
    s1_refs = base_reference_symbols | s1_bundle_refs
    s1_tradable_candidates = [s for s in s1_bars if s not in s1_refs]
    if len(s1_tradable_candidates) <= 1:
        return None

    eff_venue: str | VenueSpec = venue if venue is not None else (s1_venue or "BINANCE_PERP")
    eff_fees = fees if fees is not None else s1_fees
    s1_venue_spec = resolve_venue_spec(eff_venue, fees=eff_fees)
    coarse_start_ns = (
        start_ns + coarse_tf_ns - base_tf_ns
        if (start_ns is not None and coarse_tf_ns > base_tf_ns)
        else start_ns
    )
    s1_bundle = AdapterDataBundle(
        bars=s1_bars,
        instruments=s1_insts,
        instrument_specs=s1_specs,
        reference_symbols=s1_bundle_refs,
        venue_spec=s1_venue,
        fees=s1_fees,
    )
    try:
        s1_dataset = _prepare_dataset(
            s1_bundle,
            timeframe=coarse_tf,
            required_timeframes=stage1_tfs,
            venue_spec=s1_venue_spec,
            referenced_symbols=frozenset(all_uni_refs),
            reference_symbols=s1_refs,
            _parsed_bounds_ns=(coarse_start_ns, end_ns),
        )
    except CompilationError:
        return None

    s1_active_tradable = [
        s for s in s1_dataset.instrument_id_strs if s not in s1_dataset.reference_symbols
    ]
    if len(s1_active_tradable) <= 1:
        return None

    eval_res = _evaluate_stage1_universe_plans(
        s1_dataset,
        target_plans,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
    )
    if eval_res is None:
        return None
    ever_picked, overrides = eval_res
    if not ever_picked:
        return None

    keep_tradable = ever_picked | (referenced_symbols & set(s1_active_tradable))
    if not (0 < len(keep_tradable) < len(s1_active_tradable)):
        return None

    pruned_symbols = tuple(sorted(ever_picked | referenced_symbols))
    return pruned_symbols, overrides


__all__ = [
    "_build_stage1_quantized_ohlcv",
    "_plans_eligible_for_stage1_pruning",
    "_try_adapter_two_stage_pruning",
    "prune_never_picked_universe_symbols",
    "universe_with_common_excludes",
]
