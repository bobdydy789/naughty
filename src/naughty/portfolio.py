"""Strictly-causal multi-asset ``PortfolioModel`` protocol and immutable value objects."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from naughty.expr import InvalidExprError, validate_symbol

_EMPTY_FLOAT_MAP: Mapping[str, float] = MappingProxyType({})
_EMPTY_BAR_MAP: Mapping[str, BarSnapshot] = MappingProxyType({})
_EMPTY_HISTORY_MAP: Mapping[str, tuple[BarHistoryEntry, ...]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class BarSnapshot:
    """Immutable causal OHLCV snapshot for a single symbol at one closed bar."""

    open: float
    high: float
    low: float
    close: float
    volume: float
    is_ffilled: bool = False


@dataclass(frozen=True, slots=True)
class BarHistoryEntry:
    """Timestamped causal bar and auxiliary snapshot stored when ``history_window > 0``."""

    ts_event: int
    bar: BarSnapshot
    aux: Mapping[str, float] = field(default_factory=lambda: _EMPTY_FLOAT_MAP)


@dataclass(frozen=True, slots=True)
class PortfolioContext:
    """Immutable, strictly-causal portfolio state passed to ``PortfolioModel.target_weights``."""

    ts_event: int
    symbols: tuple[str, ...]
    close: Mapping[str, float]
    volume: Mapping[str, float]
    aux: Mapping[str, Mapping[str, float]]
    positions: Mapping[str, float]
    actual_weights: Mapping[str, float]
    equity: float
    active_mask: Mapping[str, bool]
    bars: Mapping[str, BarSnapshot] = field(default_factory=lambda: _EMPTY_BAR_MAP)
    bar_history: Mapping[str, tuple[BarHistoryEntry, ...]] = field(
        default_factory=lambda: _EMPTY_HISTORY_MAP
    )


@runtime_checkable
class PortfolioModel(Protocol):
    """Stateful, strictly-causal multi-asset portfolio model protocol for Mode B.

    Implementations receive every flushed base-timeframe bar via ``on_bar(...)``
    (including historical warmup bars in strict chronological order) and emit
    target portfolio weights on scheduled rebalance steps via ``target_weights(ctx)``.

    Optional metadata attributes inspected statically by ``Strategy.inspect()``:
    - ``required_streams: frozenset[str]`` (default ``frozenset()``): auxiliary streams
      needed by the model (merged into ``StrategyPlan.required_streams``).
    - ``exclude_symbols: frozenset[str]`` (default ``frozenset()``): static symbol
      exclusions merged with ``Strategy.universe(exclude=...)``.
    - ``warmup_bars: int`` (default ``0``): base-timeframe warmup bar requirement
      merged into ``StrategyPlan.warmup_by_tf``.
    - ``history_window: int`` (default ``0``): bounded per-symbol rolling history
      exposed through ``PortfolioContext.bar_history`` when ``> 0``.
    """

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None: ...

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]: ...

    def save_state(self) -> dict[str, Any]: ...

    def load_state(self, state: Mapping[str, Any]) -> None: ...

    def reset(self) -> None: ...


def model_required_streams(model: PortfolioModel) -> frozenset[str]:
    """Validate and extract optional ``required_streams`` metadata from ``model``."""
    raw = getattr(model, "required_streams", frozenset())
    if raw is None:
        return frozenset()
    if isinstance(raw, str | bytes) or not isinstance(raw, Collection):
        raise InvalidExprError(
            "PortfolioModel.required_streams must be a collection of stream name strings, "
            f"got {type(raw).__name__!r}."
        )
    out: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item or item != item.strip():
            raise InvalidExprError(
                f"PortfolioModel.required_streams entry must be a non-empty string, got {item!r}."
            )
        out.add(item)
    return frozenset(out)


def model_exclude_symbols(model: PortfolioModel) -> frozenset[str]:
    """Validate and extract optional ``exclude_symbols`` metadata from ``model``."""
    raw = getattr(model, "exclude_symbols", frozenset())
    if raw is None:
        return frozenset()
    if isinstance(raw, str | bytes) or not isinstance(raw, Collection):
        raise InvalidExprError(
            "PortfolioModel.exclude_symbols must be a collection of symbol strings, "
            f"got {type(raw).__name__!r}."
        )
    return frozenset(validate_symbol(sym) for sym in raw)


def model_warmup_bars(model: PortfolioModel) -> int:
    """Validate and extract optional ``warmup_bars`` metadata from ``model``."""
    raw = getattr(model, "warmup_bars", 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise InvalidExprError(
            f"PortfolioModel.warmup_bars must be a non-negative integer, got {raw!r}."
        )
    return raw


def model_history_window(model: PortfolioModel) -> int:
    """Validate and extract optional ``history_window`` metadata from ``model``."""
    raw = getattr(model, "history_window", 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise InvalidExprError(
            f"PortfolioModel.history_window must be a non-negative integer, got {raw!r}."
        )
    return raw


__all__ = [
    "BarHistoryEntry",
    "BarSnapshot",
    "PortfolioContext",
    "PortfolioModel",
    "model_exclude_symbols",
    "model_history_window",
    "model_required_streams",
    "model_warmup_bars",
]
