"""Top-level public backtest (``run``) and multiprocessing parameter-grid ``sweep`` APIs."""

import atexit
import logging
import os
import pickle
import threading
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from typing import Any, Final
lazy from collections.abc import Callable, Sequence
lazy from types import SimpleNamespace

import numpy as np
import polars as pl
lazy from nautilus_trader.execution import FeeModel

from naughty.expr import (
    FfillLimitInput,
    InvalidExprError,
    WallDurationInput,
    parse_timeframe_ns,
    resolve_ffill_limit,
)
from naughty.runner.data import (
    BarTimestampAlignment,
    DataInput,
    TimeBound,
    _prepare_execution_dataset,
    _PreparedDataset,
    _resolve_window_bounds_ns,
    _validate_bar_timestamps,
)
from naughty.runner.results import BacktestResult, SweepResult
from naughty.runner.session import (
    _ReusableBacktestSession,
    _validate_capital,
    execute_nautilus_backtest,
)
from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StalePositionPolicy,
    Strategy,
    StrategyPlan,
    StrategyTemplate,
)
lazy from naughty.runner.venues import Fees, VenueSpec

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
    has_slots = any("__slots__" in cls.__dict__ for cls in type(obj).__mro__)
    if not isinstance(inst_dict, dict) and not has_slots:
        return None
    state: dict[str, Any] = (
        {
            k: v
            for k, v in inst_dict.items()
            if k not in _TRANSIENT_ADAPTER_ATTRS and not isinstance(v, _LOCK_TYPES)
        }
        if isinstance(inst_dict, dict)
        else {}
    )
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for slot_name in (slots,) if isinstance(slots, str) else slots:
            if (
                slot_name not in ("__dict__", "__weakref__")
                and slot_name not in state
                and slot_name not in _TRANSIENT_ADAPTER_ATTRS
                and hasattr(obj, slot_name)
                and not isinstance(val := getattr(obj, slot_name), _LOCK_TYPES)
            ):
                state[slot_name] = val
    return state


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


@dataclass(frozen=True, slots=True)
class _SweepIndexedItem:
    """Single indexed parameter combo dispatched to a sweep worker."""

    orig_idx: int
    params: dict[str, Any]
    strategy: Strategy
    bound_plan: StrategyPlan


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
    out: list[tuple[int, BacktestResult]] = []
    try:
        for item in indexed_items:
            compiled = item.strategy.compile(
                instruments=cfg.dataset.instrument_id_strs,
                timeframe=cfg.dataset.timeframe,
                missing_bar=cfg.missing_bar,
                ffill_limit=cfg.ffill_limit,
                stale_position=cfg.stale_position,
                sync_grace_ms=cfg.sync_grace_ms,
                rebalance_timeout_ms=cfg.rebalance_timeout_ms,
                reference_only=cfg.ref_tuple,
                _plan=item.bound_plan,
            )
            res = session.run_strategy(
                compiled,
                strategy_name=item.strategy.name,
                params=item.params,
            )
            out.append((item.orig_idx, res))
        return out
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
    if max_workers is not None and (
        isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1
    ):
        raise InvalidExprError(f"max_workers must be an integer >= 1 or None, got {max_workers!r}.")
    validated_capital = _validate_capital(capital)
    if fee_model is not None and not isinstance(fee_model, FeeModel):
        raise InvalidExprError(f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}.")
    _validate_window_and_tf(timeframe, bar_timestamps, start, end, duration)

    grid = template.expand_grid(where=where)
    if not grid:
        return SweepResult(template_name=template.name, results=())

    union_tfs: dict[str, None] = {}
    union_syms: set[str] = set()
    union_streams: set[str] = set()
    union_refs: dict[str, None] = {}
    union_tradable: dict[str, None] = {}
    union_adapters: dict[Any, Any] = {}
    needs_tick = False
    first_plan: StrategyPlan | None = None
    for _, strat in grid:
        for ad in strat.adapters:
            union_adapters.setdefault(_adapter_dedup_key(ad), ad)
        plan = strat.inspect(timeframe=timeframe, symbol=symbol)
        if first_plan is None:
            first_plan = plan
        union_tfs.update(dict.fromkeys(plan.timeframes))
        union_syms.update(plan.referenced_symbols)
        union_streams.update(plan.required_streams)
        union_refs.update(dict.fromkeys(plan.reference_symbols))
        if plan.tradable_symbols is not None:
            union_tradable.update(dict.fromkeys(plan.tradable_symbols))
        needs_tick = needs_tick or plan.min_resolution == "tick"

    assert first_plan is not None
    tfs_tuple = tuple(union_tfs)
    union_plan = replace(
        first_plan,
        timeframes=tfs_tuple,
        referenced_symbols=frozenset(union_syms),
        required_streams=frozenset(union_streams),
        reference_only_symbols=tuple(union_refs),
        tradable_symbols=(tuple(union_tradable) if union_tradable else first_plan.tradable_symbols),
        min_resolution="tick" if needs_tick else "bar",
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
    )

    ref_tuple = tuple(sorted(dataset.reference_symbols))
    indexed_items: list[_SweepIndexedItem] = []
    for orig_idx, (params, strat) in enumerate(grid):
        bound_plan = strat.inspect(
            timeframe=timeframe,
            instruments=dataset.instrument_id_strs,
            symbol=symbol,
            reference_only=ref_tuple,
        )
        indexed_items.append(
            _SweepIndexedItem(
                orig_idx=orig_idx,
                params=params,
                strategy=strat,
                bound_plan=bound_plan,
            )
        )

    shared_cfg = _SweepSharedConfig(
        dataset=dataset,
        capital=validated_capital,
        missing_bar=missing_bar,
        ffill_limit=resolve_ffill_limit(ffill_limit, dataset.timeframe),
        stale_position=stale_position,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        ref_tuple=ref_tuple,
    )

    n_tasks = len(indexed_items)
    total_bars = sum(
        len(bar_s) for tf_map in dataset.bars_by_symbol_tf.values() for bar_s in tf_map.values()
    )
    if (
        max_workers == 1
        or n_tasks == 1
        or (max_workers is None and total_bars * n_tasks < _PARALLEL_BAR_WORK_THRESHOLD)
    ):
        eff_workers = 1
    else:
        cpu_cnt = os.process_cpu_count() or 1
        eff_workers = min(max_workers if max_workers is not None else cpu_cnt, n_tasks)

    if eff_workers > 1:
        unpicklable = [
            f"{label} ({type(obj).__name__})"
            for label, obj in (("fill_model", fill_model), ("fee_model", fee_model))
            if not _is_picklable(obj)
        ]
        if unpicklable:
            logger.warning(
                "Sweep %s is not picklable; falling back to serial execution.",
                " and ".join(unpicklable),
            )
            eff_workers = 1

    if eff_workers <= 1:
        paired = _run_sweep_worker_chunk((shared_cfg, indexed_items))
        results = tuple(res for _, res in paired)
    else:
        chunks = [(shared_cfg, indexed_items[w::eff_workers]) for w in range(eff_workers)]
        try:
            chunk_outputs = list(_get_sweep_pool(eff_workers).map(_run_sweep_worker_chunk, chunks))
        except BrokenProcessPool:
            logger.warning("Sweep worker pool broken; restarting pool and retrying sweep.")
            shutdown_sweep_pool()
            chunk_outputs = list(_get_sweep_pool(eff_workers).map(_run_sweep_worker_chunk, chunks))

        by_idx = dict(*chunk_res for chunk_res in chunk_outputs)
        results = tuple(by_idx[i] for i in range(n_tasks))

    return SweepResult(template_name=template.name, results=results)


__all__ = [
    "run",
    "shutdown_sweep_pool",
    "sweep",
]
