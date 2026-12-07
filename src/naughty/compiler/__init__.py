"""Strategy compiler mapping declarative Strategy ASTs to NautilusTrader v2."""

from __future__ import annotations

from naughty.compiler._primitives import _is_timeframe_boundary
from naughty.compiler.barrier import BarrierContext, BarrierFSM, BarrierPhase, FlushBatch
from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleActionKind,
    LifecycleContext,
    LifecycleFSM,
    LifecycleState,
    LifecycleStepDecision,
    UnfilledTerminationOutcome,
)
from naughty.compiler.rebalancer import (
    LegStopContext,
    RebalancePhase,
    RebalancerContext,
    RebalancerFSM,
    StopCooldownState,
)
from naughty.compiler.strategy import (
    NaughtyStrategy,
    NaughtyStrategyConfig,
    StrategyLifecycleObserver,
    compile_strategy,
)
from naughty.compiler.tape import BarFreshness, CompiledSubTape, CompiledTape

__all__ = [
    "BarFreshness",
    "BarrierContext",
    "BarrierFSM",
    "BarrierPhase",
    "CompiledSubTape",
    "CompiledTape",
    "FlushBatch",
    "FrozenRiskSpec",
    "LegStopContext",
    "LifecycleActionKind",
    "LifecycleContext",
    "LifecycleFSM",
    "LifecycleState",
    "LifecycleStepDecision",
    "NaughtyStrategy",
    "NaughtyStrategyConfig",
    "RebalancePhase",
    "RebalancerContext",
    "RebalancerFSM",
    "StopCooldownState",
    "StrategyLifecycleObserver",
    "UnfilledTerminationOutcome",
    "compile_strategy",
]

# Backward-compatible private export for live.py until Wave 2 migration
_ = _is_timeframe_boundary
