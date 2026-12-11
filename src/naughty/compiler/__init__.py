"""Strategy compiler mapping declarative Strategy ASTs to NautilusTrader v2."""

lazy from naughty.compiler._primitives import (
    _is_timeframe_boundary as _is_timeframe_boundary,
)
lazy from naughty.compiler.barrier import BarrierContext, BarrierFSM, BarrierPhase, FlushBatch
lazy from naughty.compiler.lifecycle import (
    FrozenRiskSpec,
    LifecycleActionKind,
    LifecycleContext,
    LifecycleFSM,
    LifecycleState,
    LifecycleStepDecision,
    UnfilledTerminationOutcome,
)
lazy from naughty.compiler.persistence import (
    STRATEGY_STATE_VERSION,
    CheckpointCompatibilityError,
    compute_plan_fingerprint,
)
lazy from naughty.compiler.rebalancer import (
    LegStopContext,
    RebalancePhase,
    RebalancerContext,
    RebalancerFSM,
    StopCooldownState,
)
lazy from naughty.compiler.risk import (
    RiskBreakerState,
    RiskGuard,
    RiskLimits,
    RiskOnTrip,
    RiskOnTripLiteral,
    RiskTripRecord,
)
lazy from naughty.compiler.strategy import (
    NaughtyStrategy,
    NaughtyStrategyConfig,
    StrategyLifecycleObserver,
    compile_strategy,
)
lazy from naughty.compiler.tape import BarFreshness, CompiledSubTape, CompiledTape

__all__ = [
    "STRATEGY_STATE_VERSION",
    "BarFreshness",
    "BarrierContext",
    "BarrierFSM",
    "BarrierPhase",
    "CheckpointCompatibilityError",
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
    "RiskBreakerState",
    "RiskGuard",
    "RiskLimits",
    "RiskOnTrip",
    "RiskOnTripLiteral",
    "RiskTripRecord",
    "StopCooldownState",
    "StrategyLifecycleObserver",
    "UnfilledTerminationOutcome",
    "compile_strategy",
    "compute_plan_fingerprint",
]
