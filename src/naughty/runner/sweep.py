"""Top-level public backtest (``run``) and multiprocessing parameter-grid ``sweep`` APIs."""

from __future__ import annotations

import atexit
import logging
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from naughty.expr import InvalidExprError
from naughty.runner.data import (
    BarTimestampAlignment,
    DataInput,
    TimeBound,
    _prepare_execution_dataset,
    _PreparedDataset,
)
from naughty.runner.results import BacktestResult, SweepResult
from naughty.runner.session import (
    _compile_and_execute_prepared,
    _compile_strategy_prepared,
    _ReusableBacktestSession,
)
from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    Strategy,
    StrategyPlan,
    StrategyTemplate,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import SimpleNamespace

    from nautilus_trader.execution import FeeModel, FillModel

    from naughty.runner.venues import Fees, VenueSpec

logger = logging.getLogger(__name__)

_PARALLEL_BAR_WORK_THRESHOLD: Final[int] = 25_000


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
    sync_grace_ms: int
    rebalance_timeout_ms: int
    fill_model: FillModel | None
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


_shutdown_sweep_pool = shutdown_sweep_pool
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
    )
    out: list[tuple[int, BacktestResult]] = []
    try:
        for item in indexed_items:
            compiled = _compile_strategy_prepared(
                item.strategy,
                instruments=cfg.dataset.instrument_id_strs,
                timeframe=cfg.dataset.timeframe,
                missing_bar=cfg.missing_bar,
                ffill_limit=cfg.ffill_limit,
                sync_grace_ms=cfg.sync_grace_ms,
                rebalance_timeout_ms=cfg.rebalance_timeout_ms,
                reference_only=cfg.ref_tuple,
                plan=item.bound_plan,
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
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: FillModel | None = None,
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
        venue=venue,
        fees=fees,
        bar_timestamps=bar_timestamps,
    )
    bound_plan = strategy.inspect(
        timeframe=timeframe,
        instruments=dataset.instrument_id_strs,
        symbol=symbol,
        reference_only=tuple(sorted(dataset.reference_symbols)),
    )
    return _compile_and_execute_prepared(
        strategy,
        params={},
        dataset=dataset,
        capital=capital,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        plan=bound_plan,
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
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    capital: float = 100_000.0,
    venue: str | VenueSpec | None = None,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    bar_timestamps: BarTimestampAlignment = "close",
    fill_model: FillModel | None = None,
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

    grid = template.expand_grid(where=where)
    if not grid:
        return SweepResult(template_name=template.name, results=())

    union_tfs: list[str] = []
    union_syms: set[str] = set()
    union_streams: set[str] = set()
    union_refs: set[str] = set()
    first_plan: StrategyPlan | None = None
    first_adapters = grid[0][1].adapters
    for _, strat in grid:
        plan = strat.inspect(timeframe=timeframe, symbol=symbol)
        if first_plan is None:
            first_plan = plan
        for tf in plan.timeframes:
            if tf not in union_tfs:
                union_tfs.append(tf)
        union_syms.update(plan.referenced_symbols)
        union_streams.update(plan.required_streams)
        union_refs.update(plan.reference_symbols)

    assert first_plan is not None
    union_plan = replace(
        first_plan,
        timeframes=tuple(union_tfs),
        referenced_symbols=frozenset(union_syms),
        required_streams=frozenset(union_streams),
    )
    dataset = _prepare_execution_dataset(
        data,
        adapters=first_adapters,
        plan=union_plan,
        timeframe=timeframe,
        required_timeframes=union_tfs,
        referenced_symbols=frozenset(union_syms),
        base_reference_symbols=frozenset(union_refs),
        symbol=symbol,
        symbols=symbols,
        instruments=instruments,
        start=start,
        end=end,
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
        capital=float(capital),
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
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
        cpu_cnt = os.cpu_count() or 1
        eff_workers = min(max_workers if max_workers is not None else cpu_cnt, n_tasks)

    if eff_workers <= 1:
        paired = _run_sweep_worker_chunk((shared_cfg, indexed_items))
        results = tuple(res for _, res in paired)
    else:
        chunks: list[tuple[_SweepSharedConfig, list[_SweepIndexedItem]]] = [
            (shared_cfg, indexed_items[w::eff_workers]) for w in range(eff_workers)
        ]
        try:
            pool = _get_sweep_pool(eff_workers)
            chunk_outputs = list(pool.map(_run_sweep_worker_chunk, chunks))
        except BrokenProcessPool:
            logger.warning("Sweep worker pool broken; restarting pool and retrying sweep.")
            shutdown_sweep_pool()
            pool = _get_sweep_pool(eff_workers)
            chunk_outputs = list(pool.map(_run_sweep_worker_chunk, chunks))

        ordered: list[BacktestResult | None] = [None] * n_tasks
        for chunk_res in chunk_outputs:
            for orig_idx, res in chunk_res:
                ordered[orig_idx] = res
        results = tuple(r for r in ordered if r is not None)

    return SweepResult(template_name=template.name, results=results)


__all__ = [
    "run",
    "shutdown_sweep_pool",
    "sweep",
]
