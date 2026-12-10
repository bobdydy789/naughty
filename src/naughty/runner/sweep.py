"""Top-level public backtest (``run``) and multiprocessing parameter-grid ``sweep`` APIs."""

import atexit
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Final
lazy import gc
lazy import os
lazy import pickle
lazy from collections.abc import Callable, Sequence
lazy from concurrent.futures import ProcessPoolExecutor
lazy from concurrent.futures.process import BrokenProcessPool
lazy from types import SimpleNamespace

lazy import numpy as np
lazy import polars as pl
lazy from nautilus_trader.execution import FeeModel

lazy from naughty.expr import (
    FfillLimitInput,
    InvalidExprError,
    WallDurationInput,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
lazy from naughty.runner._stage1 import universe_with_common_excludes
lazy from naughty.runner.data import (
    BarTimestampAlignment,
    DataInput,
    TimeBound,
    _prepare_execution_dataset,
    _PreparedDataset,
    _resolve_window_bounds_ns,
    _validate_bar_timestamps,
)
lazy from naughty.runner.results import BacktestResult, SweepResult
lazy from naughty.runner.session import (
    _ReusableBacktestSession,
    _validate_capital,
    execute_nautilus_backtest,
)
lazy from naughty.runner.venues import Fees, VenueSpec
lazy from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StalePositionPolicy,
    Strategy,
    StrategyPlan,
    StrategyTemplate,
)
lazy from naughty.validation.stats import _validate_max_workers

logger = logging.getLogger(__name__)

_PARALLEL_BAR_WORK_THRESHOLD: Final[int] = 25_000
_LOCK_TYPES: Final[tuple[type[Any], ...]] = (
    type(threading.Lock()),
    type(threading.RLock()),
)
_TRANSIENT_ADAPTER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "_client",
        "_lock",
        "_rate_limiter",
        "_rlock",
        "_session",
        "client",
        "lock",
    }
)


def _extract_object_state(obj: Any) -> dict[str, Any] | None:
    inst_dict = getattr(obj, "__dict__", None)
    has_dict = isinstance(inst_dict, dict)
    state: dict[str, Any] = (
        {
            k: v
            for k, v in inst_dict.items()
            if k not in _TRANSIENT_ADAPTER_ATTRS and not isinstance(v, _LOCK_TYPES)
        }
        if has_dict
        else {}
    )
    has_slots = False
    for cls in type(obj).__mro__:
        if "__slots__" not in cls.__dict__:
            continue
        has_slots = True
        slots = cls.__dict__["__slots__"]
        for slot_name in (slots,) if isinstance(slots, str) else slots:
            if (
                slot_name not in ("__dict__", "__weakref__")
                and slot_name not in state
                and slot_name not in _TRANSIENT_ADAPTER_ATTRS
                and hasattr(obj, slot_name)
                and not isinstance(val := getattr(obj, slot_name), _LOCK_TYPES)
            ):
                state[slot_name] = val
    return state if (has_dict or has_slots) else None


def _freeze_structural_value(val: Any, _depth: int = 0) -> Any:
    """Recursively freeze arbitrary adapter state into a deterministic hashable key."""
    if _depth > 6:
        return ("depth", type(val), id(val))
    if val is None or isinstance(val, bool | int | float | str | bytes):
        return (type(val), val)
    if isinstance(val, _LOCK_TYPES):
        return ("lock", type(val))
    if isinstance(val, pl.DataFrame):
        row_sig: Any = (
            tuple(int(h) for h in val.hash_rows().to_list()) if val.height <= 4096 else id(val)
        )
        return (
            "pl_df",
            tuple((k, str(dt)) for k, dt in val.schema.items()),
            val.height,
            row_sig,
        )
    if isinstance(val, np.ndarray):
        buf_sig: Any = val.tobytes() if val.nbytes <= 65_536 else id(val)
        return ("np_arr", val.dtype.str, val.shape, buf_sig)
    if isinstance(val, Mapping):
        return (
            "map",
            tuple(
                sorted((str(k), _freeze_structural_value(v, _depth + 1)) for k, v in val.items())
            ),
        )
    if isinstance(val, set | frozenset):
        return ("set", frozenset(_freeze_structural_value(v, _depth + 1) for v in val))
    if isinstance(val, list | tuple):
        return ("seq", tuple(_freeze_structural_value(v, _depth + 1) for v in val))
    try:
        hash(val)
    except TypeError:
        state = _extract_object_state(val)
        if state is not None:
            return ("obj", type(val), _freeze_structural_value(state, _depth + 1))
        return ("id", type(val), id(val))
    return ("val", type(val), val)


def _adapter_dedup_key(adapter: Any) -> Any:
    """Build a structural deduplication key so per-trial ``.use(A())`` loads only once."""
    cap = adapter.capabilities() if callable(getattr(adapter, "capabilities", None)) else None
    state = _extract_object_state(adapter) or {}
    return (type(adapter), _freeze_structural_value(cap), _freeze_structural_value(state))


class _SweepPoolHolder:
    """Thread-safe container holding the warm sweep ``ProcessPoolExecutor``."""

    __slots__ = ("entry", "lock")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entry: tuple[int, ProcessPoolExecutor] | None = None


_SWEEP_POOL_HOLDER = _SweepPoolHolder()


@dataclass(frozen=True, slots=True)
class _SweepSharedConfig:
    """Pickle-safe shared backtest configuration sent once per sweep worker chunk."""

    dataset: _PreparedDataset
    capital: float
    missing_bar: MissingBarPolicy
    ffill_limit: int | None
    stale_position: StalePositionPolicy
    sync_grace_ms: int
    rebalance_timeout_ms: int
    fill_model: Any | None
    fee_model: FeeModel | None
    settle_funding: bool
    ref_tuple: tuple[str, ...]

    def compile_item(
        self,
        item: _SweepIndexedItem,
        *,
        dataset: _PreparedDataset | None = None,
    ) -> Any:
        ds = self.dataset if dataset is None else dataset
        compiled = item.strategy.compile(
            instruments=ds.instrument_id_strs,
            timeframe=ds.timeframe,
            missing_bar=self.missing_bar,
            ffill_limit=self.ffill_limit,
            stale_position=self.stale_position,
            sync_grace_ms=self.sync_grace_ms,
            rebalance_timeout_ms=self.rebalance_timeout_ms,
            reference_only=self.ref_tuple,
            _plan=item.bound_plan,
        )
        if ds.stage1_universe_overrides:
            override = ds.stage1_universe_overrides.get(item.bound_plan.universe_spec.cse_key())
            if override is not None:
                compiled.naughty_set_stage1_universe_override(override)
        return compiled


@dataclass(frozen=True, slots=True)
class _SweepIndexedItem:
    """Single indexed parameter combo dispatched to a sweep worker."""

    orig_idx: int
    params: dict[str, Any]
    strategy: Strategy
    bound_plan: StrategyPlan


@dataclass(frozen=True, slots=True)
class _PreparedGrid:
    """Prepared execution dataset alongside bound indexed parameter combinations."""

    dataset: _PreparedDataset
    items: list[_SweepIndexedItem]
    ref_tuple: tuple[str, ...]


def shutdown_sweep_pool() -> None:
    """Cleanly shut down the cached sweep worker pool on demand or process exit."""
    with _SWEEP_POOL_HOLDER.lock:
        entry = _SWEEP_POOL_HOLDER.entry
        _SWEEP_POOL_HOLDER.entry = None
    if entry is not None:
        entry[1].shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown_sweep_pool)


def _init_sweep_worker() -> None:
    """Cap nested Polars/Rayon/BLAS thread pools inside multiprocess sweep workers."""
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _get_sweep_pool(min_workers: int) -> ProcessPoolExecutor:
    """Return a warm ``ProcessPoolExecutor`` with at least ``min_workers`` workers."""
    old_pool: ProcessPoolExecutor | None = None
    with _SWEEP_POOL_HOLDER.lock:
        if _SWEEP_POOL_HOLDER.entry is not None:
            size, pool = _SWEEP_POOL_HOLDER.entry
            if size >= min_workers and not getattr(pool, "_broken", False):
                return pool
            _SWEEP_POOL_HOLDER.entry = None
            old_pool = pool
        pool = ProcessPoolExecutor(max_workers=min_workers, initializer=_init_sweep_worker)
        _SWEEP_POOL_HOLDER.entry = (min_workers, pool)
    if old_pool is not None:
        old_pool.shutdown(wait=True, cancel_futures=True)
    return pool


def _run_items_on_session(
    session: _ReusableBacktestSession,
    cfg: _SweepSharedConfig,
    indexed_items: Sequence[_SweepIndexedItem],
) -> list[tuple[int, BacktestResult]]:
    return [
        (
            item.orig_idx,
            session.run_strategy(
                cfg.compile_item(item),
                strategy_name=item.strategy.name,
                params=item.params,
            ),
        )
        for item in indexed_items
    ]


def _run_sweep_worker_chunk(
    args: tuple[_SweepSharedConfig, list[_SweepIndexedItem]],
) -> list[tuple[int, BacktestResult]]:
    """Run a chunk of sweep combos on a single local ``_ReusableBacktestSession``.

    The session, ``BacktestEngine``, and sweep-scoped ``cse_cache`` live strictly inside this
    function and are disposed in ``finally`` before returning, guaranteeing zero state leakage
    across separate ``sweep()`` calls even when worker processes are pooled.
    """
    cfg, indexed_items = args
    cse_cache: dict[Any, Any] = {}
    session = _ReusableBacktestSession(
        dataset=cfg.dataset,
        capital=cfg.capital,
        fill_model=cfg.fill_model,
        fee_model=cfg.fee_model,
        settle_funding=cfg.settle_funding,
        cse_cache=cse_cache,
        run_analysis=False,
    )
    try:
        return _run_items_on_session(session, cfg, indexed_items)
    finally:
        cse_cache.clear()
        session.dispose()


def _is_picklable(obj: Any) -> bool:
    if obj is None:
        return True
    try:
        pickle.dumps(obj)
    except TypeError, AttributeError, pickle.PickleError:
        return False
    return True


def _validate_window_and_tf(
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    start: TimeBound | None,
    end: TimeBound | None,
    duration: WallDurationInput | None = None,
) -> None:
    _validate_bar_timestamps(bar_timestamps)
    parse_timeframe_ns(timeframe)
    _resolve_window_bounds_ns(start, end, duration)


def _validate_exec_args(
    capital: float,
    timeframe: str,
    bar_timestamps: BarTimestampAlignment,
    start: TimeBound | None,
    end: TimeBound | None,
    duration: WallDurationInput | None,
    max_workers: int | None = None,
    fee_model: FeeModel | None = None,
) -> tuple[float, int | None]:
    workers = _validate_max_workers(max_workers)
    validated_capital = _validate_capital(capital)
    if fee_model is not None and not isinstance(fee_model, FeeModel):
        raise InvalidExprError(f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}.")
    _validate_window_and_tf(timeframe, bar_timestamps, start, end, duration)
    return validated_capital, workers


def _prepare_grid_and_dataset[**P](
    strategy_or_template: Strategy | StrategyTemplate[P],
    *,
    data: DataInput | None,
    timeframe: str,
    where: Callable[[SimpleNamespace], bool] | None,
    instruments: InstrumentsInput | None,
    symbol: str | None,
    symbols: Sequence[str] | None,
    start: TimeBound | None,
    end: TimeBound | None,
    duration: WallDurationInput | None,
    venue: str | VenueSpec | None,
    fees: Fees | None,
    bar_timestamps: BarTimestampAlignment,
    allow_empty: bool = False,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    enable_stage1_pruning: bool = False,
) -> _PreparedGrid | None:
    if isinstance(strategy_or_template, Strategy):
        grid: list[tuple[dict[str, Any], Strategy]] = [({}, strategy_or_template)]
    elif isinstance(strategy_or_template, StrategyTemplate):
        grid = list(strategy_or_template.expand_grid(where=where))
        if not grid:
            if allow_empty:
                return None
            raise InvalidExprError(
                f"Template {strategy_or_template.name!r} expanded to an empty parameter grid."
            )
    else:
        raise InvalidExprError(
            "Expected a Strategy or @strategy StrategyTemplate, "
            f"got {type(strategy_or_template).__name__!r}."
        )

    union_tfs: dict[str, None] = {}
    union_syms: set[str] = set()
    union_streams: set[str] = set()
    union_refs: dict[str, None] = {}
    union_tradable: dict[str, None] = {}
    union_adapters: dict[Any, Any] = {}
    grid_plans: list[StrategyPlan] = []
    needs_tick = False
    any_portfolio_model = False
    first_plan: StrategyPlan | None = None
    for _, strat in grid:
        for ad in strat.adapters:
            union_adapters.setdefault(_adapter_dedup_key(ad), ad)
        plan = strat.inspect(timeframe=timeframe, symbol=symbol)
        grid_plans.append(plan)
        if first_plan is None:
            first_plan = plan
        union_tfs.update(dict.fromkeys(plan.timeframes))
        union_syms.update(plan.referenced_symbols)
        union_streams.update(plan.required_streams)
        union_refs.update(dict.fromkeys(plan.reference_symbols))
        if plan.tradable_symbols is not None:
            union_tradable.update(dict.fromkeys(plan.tradable_symbols))
        needs_tick = needs_tick or plan.min_resolution == "tick"
        any_portfolio_model = any_portfolio_model or plan.uses_portfolio_model

    assert first_plan is not None
    tfs_tuple = tuple(union_tfs)
    union_uni = universe_with_common_excludes(grid_plans)
    representative_uni_slot = next(
        (p.universe_where_slot for p in grid_plans if p.universe_where_slot is not None),
        first_plan.universe_where_slot,
    )
    union_plan = replace(
        first_plan,
        timeframes=tfs_tuple,
        referenced_symbols=frozenset(union_syms),
        required_streams=frozenset(union_streams),
        reference_only_symbols=tuple(union_refs),
        tradable_symbols=(tuple(union_tradable) if union_tradable else first_plan.tradable_symbols),
        min_resolution="tick" if needs_tick else "bar",
        uses_portfolio_model=any_portfolio_model,
        universe_spec=union_uni,
        universe_where_slot=representative_uni_slot,
    )
    dataset = _prepare_execution_dataset(
        data,
        adapters=tuple(union_adapters.values()),
        plan=union_plan,
        timeframe=timeframe,
        required_timeframes=tfs_tuple,
        referenced_symbols=frozenset(union_syms),
        base_reference_symbols=frozenset(union_refs),
        symbol=symbol,
        symbols=symbols,
        instruments=instruments,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        universe_plans=grid_plans,
        enable_stage1_pruning=enable_stage1_pruning,
    )
    ref_tuple = tuple(sorted(dataset.reference_symbols))
    indexed_items = [
        _SweepIndexedItem(
            orig_idx=orig_idx,
            params=params,
            strategy=strat,
            bound_plan=strat.inspect(
                timeframe=timeframe,
                instruments=dataset.instrument_id_strs,
                symbol=symbol,
                reference_only=ref_tuple,
            ),
        )
        for orig_idx, (params, strat) in enumerate(grid)
    ]
    return _PreparedGrid(dataset=dataset, items=indexed_items, ref_tuple=ref_tuple)


def _resolve_worker_count(
    *,
    n_tasks: int,
    work_units: int,
    max_workers: int | None,
    fill_model: Any | None = None,
    fee_model: FeeModel | None = None,
    context: str = "Sweep",
) -> int:
    if (
        max_workers == 1
        or n_tasks <= 1
        or (max_workers is None and work_units < _PARALLEL_BAR_WORK_THRESHOLD)
    ):
        return 1
    eff_workers = min(max_workers or os.process_cpu_count() or 1, n_tasks)
    if eff_workers > 1:
        unpicklable = [
            f"{label} ({type(obj).__name__})"
            for label, obj in (("fill_model", fill_model), ("fee_model", fee_model))
            if not _is_picklable(obj)
        ]
        if unpicklable:
            logger.warning(
                "%s %s is not picklable; falling back to serial execution.",
                context,
                " and ".join(unpicklable),
            )
            return 1
    return eff_workers


def _dispatch_pool_chunks[T, R](
    worker_fn: Callable[[T], list[R]],
    chunks: Sequence[T],
    *,
    eff_workers: int,
    context: str = "Sweep",
) -> list[list[R]]:
    gc.collect()
    try:
        return list(_get_sweep_pool(eff_workers).map(worker_fn, chunks))
    except BrokenProcessPool:
        logger.warning("%s worker pool broken; restarting pool and retrying.", context)
        shutdown_sweep_pool()
        return list(_get_sweep_pool(eff_workers).map(worker_fn, chunks))


def _run_prepared_items(
    cfg: _SweepSharedConfig,
    items: list[_SweepIndexedItem],
    *,
    max_workers: int | None,
    context: str = "Sweep",
    _session_box: list[_ReusableBacktestSession | None] | None = None,
) -> list[BacktestResult]:
    dataset = cfg.dataset
    n_tasks = len(items)
    total_bars = sum(
        len(bar_s) for tf_map in dataset.bars_by_symbol_tf.values() for bar_s in tf_map.values()
    )
    eff_workers = _resolve_worker_count(
        n_tasks=n_tasks,
        work_units=total_bars * n_tasks,
        max_workers=max_workers,
        fill_model=cfg.fill_model,
        fee_model=cfg.fee_model,
        context=context,
    )

    if eff_workers <= 1:
        if _session_box is not None:
            cse_cache: dict[Any, Any] = {}
            session = _session_box[0]
            if session is None:
                session = _ReusableBacktestSession(
                    dataset=dataset,
                    capital=cfg.capital,
                    fill_model=cfg.fill_model,
                    fee_model=cfg.fee_model,
                    settle_funding=cfg.settle_funding,
                    cse_cache=cse_cache,
                    run_analysis=False,
                )
                _session_box[0] = session
            else:
                session.reload_dataset(dataset, cse_cache=cse_cache)
            try:
                paired = _run_items_on_session(session, cfg, items)
            finally:
                cse_cache.clear()
        else:
            paired = _run_sweep_worker_chunk((cfg, items))
        return [res for _, res in paired]

    chunks = [(cfg, items[w::eff_workers]) for w in range(eff_workers)]
    chunk_outputs = _dispatch_pool_chunks(
        _run_sweep_worker_chunk, chunks, eff_workers=eff_workers, context=context
    )
    by_idx = dict(*chunk_res for chunk_res in chunk_outputs)
    return [by_idx[i] for i in range(n_tasks)]


def run(
    strategy: Strategy,
    *,
    data: DataInput | None = None,
    timeframe: str,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    duration: WallDurationInput | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: Any | None = None,
) -> BacktestResult:
    """Validate, compile, and backtest an immutable ``Strategy`` on ``BacktestEngine``."""
    if not isinstance(strategy, Strategy):
        if isinstance(strategy, StrategyTemplate):
            raise InvalidExprError(
                f"run() expects a concrete Strategy instance, got StrategyTemplate "
                f"{strategy.name!r}; call {strategy.name}() or use nt.sweep({strategy.name}, ...)."
            )
        raise InvalidExprError(
            f"run() expects a Strategy instance, got {type(strategy).__name__!r}."
        )

    _validate_window_and_tf(timeframe, bar_timestamps, start, end, duration)
    pre_plan = strategy.inspect(timeframe=timeframe, symbol=symbol)
    dataset = _prepare_execution_dataset(
        data,
        adapters=strategy.adapters,
        plan=pre_plan,
        timeframe=timeframe,
        required_timeframes=pre_plan.timeframes,
        referenced_symbols=pre_plan.referenced_symbols,
        base_reference_symbols=frozenset(pre_plan.reference_symbols),
        symbol=symbol,
        symbols=symbols,
        instruments=instruments,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        enable_stage1_pruning=True,
    )
    ref_only = tuple(sorted(dataset.reference_symbols))
    bound_plan = strategy.inspect(
        timeframe=timeframe,
        instruments=dataset.instrument_id_strs,
        symbol=symbol,
        reference_only=ref_only,
    )
    compiled = strategy.compile(
        instruments=dataset.instrument_id_strs,
        timeframe=dataset.timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        reference_only=ref_only,
        _plan=bound_plan,
    )
    if dataset.stage1_universe_overrides:
        override = dataset.stage1_universe_overrides.get(bound_plan.universe_spec.cse_key())
        if override is not None:
            compiled.naughty_set_stage1_universe_override(override)
    return execute_nautilus_backtest(
        compiled,
        dataset=dataset,
        capital=capital,
        strategy_name=strategy.name,
        params={},
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
    )


def sweep[**P](
    template: StrategyTemplate[P],
    *,
    data: DataInput | None = None,
    timeframe: str,
    where: Callable[[SimpleNamespace], bool] | None = None,
    max_workers: int | None = None,
    instruments: InstrumentsInput | None = None,
    symbol: str | None = None,
    symbols: Sequence[str] | None = None,
    start: TimeBound | None = None,
    end: TimeBound | None = None,
    duration: WallDurationInput | None = None,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: FfillLimitInput = None,
    stale_position: StalePositionPolicy = "flatten",
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: Any | None = None,
) -> SweepResult:
    """Expand parameter grid + ``where`` in parent process and execute backtests."""
    if not isinstance(template, StrategyTemplate):
        raise InvalidExprError(
            f"sweep() requires a @strategy StrategyTemplate, got {type(template).__name__!r}."
        )
    validated_capital, workers = _validate_exec_args(
        capital, timeframe, bar_timestamps, start, end, duration, max_workers, fee_model
    )

    prepared = _prepare_grid_and_dataset(
        template,
        data=data,
        timeframe=timeframe,
        where=where,
        instruments=instruments,
        symbol=symbol,
        symbols=symbols,
        start=start,
        end=end,
        duration=duration,
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
        allow_empty=True,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        enable_stage1_pruning=True,
    )
    if prepared is None:
        return SweepResult(template_name=template.name, results=())

    cfg = _SweepSharedConfig(
        dataset=prepared.dataset,
        capital=validated_capital,
        missing_bar=missing_bar,
        ffill_limit=resolve_ffill_limit(ffill_limit, prepared.dataset.timeframe),
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ref_tuple=prepared.ref_tuple,
    )
    results = _run_prepared_items(cfg, prepared.items, max_workers=workers, context="Sweep")
    return SweepResult(template_name=template.name, results=tuple(results))


__all__ = [
    "run",
    "shutdown_sweep_pool",
    "sweep",
]
