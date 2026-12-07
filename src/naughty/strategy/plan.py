"""Instrument alias resolution and flat-slot CSE IR (``SlotSpec``, ``StrategyPlan``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from nautilus_trader.model import InstrumentId

from naughty.expr import (
    CompilationError,
    Expr,
    ExprDType,
    ExprKey,
    InvalidExprError,
    TimeframeExpr,
    parse_timeframe_ns,
    validate_symbol,
)

if TYPE_CHECKING:
    from naughty.strategy.specs import InstrumentsInput, PriceRule, StrategyMode
    from naughty.streams import ResolutionLiteral


@lru_cache(maxsize=4096)
def _parse_instrument_id_str(raw: str) -> InstrumentId:
    try:
        return InstrumentId.from_str(raw)
    except ValueError as exc:
        raise CompilationError(
            f"Invalid Nautilus InstrumentId {raw!r}; expected '<SYMBOL>.<VENUE>' "
            "(e.g. 'BTCUSDT.BINANCE' or 'BTCUSDT-PERP.BINANCE')."
        ) from exc


def _parse_instrument_id(raw: str | InstrumentId) -> InstrumentId:
    if isinstance(raw, InstrumentId):
        return raw
    if isinstance(raw, str):
        return _parse_instrument_id_str(raw)
    raise CompilationError(
        f"Instrument entry must be str or InstrumentId, got {type(raw).__name__!r}."
    )


def resolve_instrument_map(instruments: InstrumentsInput) -> dict[str, InstrumentId]:
    """Resolve ``instruments`` into an unambiguous ``{alias: InstrumentId}`` mapping."""
    if isinstance(instruments, str | bytes):
        raise CompilationError(
            "instruments must be a Mapping[str, str | InstrumentId] or "
            f"Sequence[str | InstrumentId], not a bare {type(instruments).__name__}."
        )

    resolved: dict[str, InstrumentId] = {}
    seen_ids: dict[InstrumentId, str] = {}

    if isinstance(instruments, Mapping):
        if not instruments:
            raise CompilationError("instruments mapping cannot be empty.")
        for raw_alias, raw_inst in instruments.items():
            try:
                alias = validate_symbol(raw_alias)
            except InvalidExprError as exc:
                raise CompilationError(str(exc)) from exc
            inst_id = _parse_instrument_id(raw_inst)
            if inst_id in seen_ids:
                prev_alias = seen_ids[inst_id]
                raise CompilationError(
                    f"Duplicate InstrumentId {inst_id!s} mapped by both "
                    f"{prev_alias!r} and {alias!r}."
                )
            seen_ids[inst_id] = alias
            resolved[alias] = inst_id
        return resolved

    if isinstance(instruments, Sequence):
        if not instruments:
            raise CompilationError("instruments sequence cannot be empty.")
        for raw_inst in instruments:
            inst_id = _parse_instrument_id(raw_inst)
            alias = inst_id.symbol.value
            if alias in resolved:
                existing = resolved[alias]
                raise CompilationError(
                    f"Ambiguous symbol alias {alias!r} shared by {existing!s} and {inst_id!s}; "
                    "pass an explicit dict mapping aliases to InstrumentIds."
                )
            resolved[alias] = inst_id
        return resolved

    raise CompilationError(
        f"Unsupported instruments container {type(instruments).__name__!r}; "
        "expected Mapping or Sequence."
    )


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Single deduplicated node in the topologically sorted flat-slot CSE tape."""

    slot_id: int
    expr: Expr[Any]
    child_slots: tuple[int, ...]
    symbol_scope: str | None
    tf_scope: str | None
    dtype: ExprDType
    warmup_bars: int
    is_per_symbol: bool = False
    is_cs: bool = False


@dataclass(frozen=True, slots=True)
class StrategyPlan:
    """Validated static execution plan and flat-slot CSE IR returned by ``Strategy.inspect``."""

    strategy_name: str
    mode: StrategyMode
    base_timeframe: str | None
    slots: tuple[SlotSpec, ...]
    timeframes: tuple[str, ...]
    warmup_by_tf: dict[str, int]
    referenced_symbols: frozenset[str]
    warnings: tuple[str, ...] = ()
    instrument_map: dict[str, InstrumentId] | None = None
    tradable_symbols: tuple[str, ...] | None = None
    reference_only_symbols: tuple[str, ...] = ()
    required_streams: frozenset[str] = frozenset()
    min_resolution: ResolutionLiteral = "bar"
    adapter_names: tuple[str, ...] = ()
    uses_portfolio_model: bool = False
    # Root slot indices into `slots`
    universe_where_slot: int | None = None
    long_enter_slot: int | None = None
    long_exit_slot: int | None = None
    long_order_price_slot: int | None = None
    short_enter_slot: int | None = None
    short_exit_slot: int | None = None
    short_order_price_slot: int | None = None
    size_slot: int | None = None
    rank_by_slot: int | None = None
    weights_slot: int | None = None
    leg_weight_slots: dict[str, int] = field(default_factory=dict)
    stop_loss_slot: int | None = None
    stop_loss_long_slot: int | None = None
    stop_loss_short_slot: int | None = None
    take_profit_slot: int | None = None
    take_profit_long_slot: int | None = None
    take_profit_short_slot: int | None = None
    trailing_stop_slot: int | None = None
    scale_out_target_slot: int | None = None
    scale_out_long_target_slot: int | None = None
    scale_out_short_target_slot: int | None = None
    scale_out_be_trigger_slot: int | None = None
    scale_out_long_be_trigger_slot: int | None = None
    scale_out_short_be_trigger_slot: int | None = None
    scale_out_runner_target_slot: int | None = None
    scale_out_long_runner_target_slot: int | None = None
    scale_out_short_runner_target_slot: int | None = None
    watch_slots: dict[str, int] = field(default_factory=dict)

    @property
    def traded_symbols(self) -> tuple[str, ...]:
        """Tuple of actively traded symbol aliases (empty when instruments are unresolved)."""
        return self.tradable_symbols if self.tradable_symbols is not None else ()

    @property
    def reference_symbols(self) -> tuple[str, ...]:
        """Tuple of data-only reference symbol aliases (``tradeable=False``)."""
        return self.reference_only_symbols

    def __str__(self) -> str:
        tf_str = ", ".join(self.timeframes) if self.timeframes else "<unspecified>"
        warmup_str = ", ".join(f"{tf}: {bars}" for tf, bars in self.warmup_by_tf.items()) or "none"
        syms_str = ", ".join(sorted(self.referenced_symbols)) or "<universe>"
        streams_str = ", ".join(sorted(self.required_streams)) or "ohlcv_only"
        lines: list[str] = [
            f"StrategyPlan({self.strategy_name!r}, mode={self.mode.value})",
            f"  base_timeframe: {self.base_timeframe or '<unspecified>'}",
            f"  timeframes: [{tf_str}]",
            f"  warmup_by_tf: {{{warmup_str}}}",
            f"  referenced_symbols: [{syms_str}]",
            f"  required_streams: [{streams_str}]",
            f"  min_resolution: {self.min_resolution}",
        ]
        if self.adapter_names:
            lines.append(f"  adapters: [{', '.join(self.adapter_names)}]")
        if self.uses_portfolio_model:
            lines.append("  uses_portfolio_model: True")
        if self.tradable_symbols is not None:
            lines.append(f"  tradable_symbols: [{', '.join(self.tradable_symbols)}]")
        if self.reference_only_symbols:
            lines.append(f"  reference_only_symbols: [{', '.join(self.reference_only_symbols)}]")
        lines.append(f"  slots ({len(self.slots)}):")
        for slot in self.slots:
            scope_parts: list[str] = [slot.dtype.value]
            if slot.symbol_scope is not None:
                scope_parts.append(f"sym={slot.symbol_scope}")
            elif slot.is_cs:
                scope_parts.append("cs")
            elif slot.is_per_symbol:
                scope_parts.append("per_sym")
            else:
                scope_parts.append("scalar")
            if slot.tf_scope is not None:
                scope_parts.append(f"tf={slot.tf_scope}")
            kids = ",".join(f"#{c}" for c in slot.child_slots)
            lines.append(
                f"    [{slot.slot_id}] {type(slot.expr).__name__}({kids}) "
                f"[{' '.join(scope_parts)} warmup={slot.warmup_bars}]"
            )
        roots: list[str] = []
        root_pairs: tuple[tuple[str, int | None], ...] = (
            ("universe.where", self.universe_where_slot),
            ("long.enter", self.long_enter_slot),
            ("long.exit", self.long_exit_slot),
            ("long.order.price", self.long_order_price_slot),
            ("short.enter", self.short_enter_slot),
            ("short.exit", self.short_exit_slot),
            ("short.order.price", self.short_order_price_slot),
            ("size", self.size_slot),
            ("size.rank_by", self.rank_by_slot),
            ("weights", self.weights_slot),
            ("stop_loss", self.stop_loss_slot),
            ("stop_loss.long", self.stop_loss_long_slot),
            ("stop_loss.short", self.stop_loss_short_slot),
            ("take_profit", self.take_profit_slot),
            ("take_profit.long", self.take_profit_long_slot),
            ("take_profit.short", self.take_profit_short_slot),
            ("trailing_stop", self.trailing_stop_slot),
            ("scale_out.target", self.scale_out_target_slot),
            ("scale_out.long_target", self.scale_out_long_target_slot),
            ("scale_out.short_target", self.scale_out_short_target_slot),
            ("scale_out.be_trigger", self.scale_out_be_trigger_slot),
            ("scale_out.long_be_trigger", self.scale_out_long_be_trigger_slot),
            ("scale_out.short_be_trigger", self.scale_out_short_be_trigger_slot),
            ("scale_out.runner_target", self.scale_out_runner_target_slot),
            ("scale_out.long_runner_target", self.scale_out_long_runner_target_slot),
            ("scale_out.short_runner_target", self.scale_out_short_runner_target_slot),
        )
        for label, sid in root_pairs:
            if sid is not None:
                roots.append(f"{label}=#{sid}")
        for sym, sid in self.leg_weight_slots.items():
            roots.append(f"weights[{sym!r}]=#{sid}")
        for watch_name, sid in self.watch_slots.items():
            roots.append(f"watch.{watch_name}=#{sid}")
        if roots:
            lines.append(f"  roots: {', '.join(roots)}")
        if self.warnings:
            lines.append("  warnings:")
            lines.extend(f"    - {w}" for w in self.warnings)
        return "\n".join(lines)


class _SlotBuilder:
    """Topological DAG walker deduplicating AST nodes by ``(ExprKey, symbol_scope, tf_scope)``."""

    __slots__ = (
        "_base_ns",
        "_base_tf",
        "_has_any_cs",
        "_key_to_id",
        "_referenced_symbols",
        "_required_streams",
        "_slots",
        "_tf_set",
    )

    def __init__(self, base_tf: str | None) -> None:
        self._base_tf = base_tf
        self._base_ns = parse_timeframe_ns(base_tf) if base_tf is not None else None
        self._key_to_id: dict[tuple[ExprKey, str | None, str | None], int] = {}
        self._slots: list[SlotSpec] = []
        self._tf_set: set[str] = set()
        if base_tf is not None:
            self._tf_set.add(base_tf)
        self._has_any_cs = False
        self._referenced_symbols: set[str] = set()
        self._required_streams: set[str] = set()

    @property
    def slots(self) -> tuple[SlotSpec, ...]:
        return tuple(self._slots)

    @property
    def has_any_cs(self) -> bool:
        return self._has_any_cs

    @property
    def referenced_symbols(self) -> frozenset[str]:
        return frozenset(self._referenced_symbols)

    @property
    def required_streams(self) -> frozenset[str]:
        return frozenset(self._required_streams)

    def add_explicit_symbol(self, symbol: str) -> None:
        self._referenced_symbols.add(symbol)

    def intern_root(self, expr: Expr[Any]) -> int:
        return self._intern(expr, tf_scope=self._base_tf)

    def intern_opt(self, expr: Expr[Any] | None) -> int | None:
        return self.intern_root(expr) if expr is not None else None

    def intern_rule(self, rule: PriceRule | None) -> int | None:
        return self.intern_root(rule.expr) if rule is not None else None

    def _intern(self, expr: Expr[Any], tf_scope: str | None) -> int:
        is_per_sym = expr.has_unbound_leaves() or expr.has_cs_node()
        ref_syms = expr.referenced_symbols()
        sym_scope = next(iter(ref_syms)) if (not is_per_sym and len(ref_syms) == 1) else None
        key = (ExprKey(expr), sym_scope, tf_scope)
        existing = self._key_to_id.get(key)
        if existing is not None:
            return existing

        if isinstance(expr, TimeframeExpr):
            tf_ns = parse_timeframe_ns(expr.timeframe)
            if self._base_ns is not None and tf_ns < self._base_ns:
                raise InvalidExprError(
                    f"Sub-base .tf({expr.timeframe!r}) is finer than execution timeframe "
                    f"{self._base_tf!r}."
                )
            self._tf_set.add(expr.timeframe)
            operand_slot = self._intern(expr.operand, tf_scope=expr.timeframe)
            child_slots: tuple[int, ...] = (operand_slot,)
            warmup_bars = expr.intrinsic_warmup()
        else:
            child_slots = tuple(self._intern(child, tf_scope=tf_scope) for child in expr.children())
            slots = self._slots
            child_max = 0
            for cid in child_slots:
                w = slots[cid].warmup_bars
                if w > child_max:
                    child_max = w
            warmup_bars = child_max + expr.intrinsic_warmup()

        is_cs = expr.is_cs_node()
        if is_cs:
            self._has_any_cs = True
        if ref_syms:
            self._referenced_symbols.update(ref_syms)
        req_streams = expr.required_streams()
        if req_streams:
            self._required_streams.update(req_streams)

        slot_id = len(self._slots)
        slot = SlotSpec(
            slot_id=slot_id,
            expr=expr,
            child_slots=child_slots,
            symbol_scope=sym_scope,
            tf_scope=tf_scope,
            dtype=expr.dtype,
            warmup_bars=warmup_bars,
            is_per_symbol=is_per_sym,
            is_cs=is_cs,
        )
        self._slots.append(slot)
        self._key_to_id[key] = slot_id
        return slot_id

    def build_timeframes_and_warmup(self) -> tuple[tuple[str, ...], dict[str, int]]:
        sorted_tfs = tuple(sorted(self._tf_set, key=parse_timeframe_ns))
        warmup: dict[str, int] = {}
        if self._base_tf is None and any(s.tf_scope is None for s in self._slots):
            warmup["base"] = max(
                (s.warmup_bars for s in self._slots if s.tf_scope is None),
                default=0,
            )
        for tf in sorted_tfs:
            warmup[tf] = max(
                (s.warmup_bars for s in self._slots if s.tf_scope == tf),
                default=0,
            )
        return sorted_tfs, warmup


__all__ = [
    "SlotSpec",
    "StrategyPlan",
    "resolve_instrument_map",
]
