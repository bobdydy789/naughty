"""Instrument alias resolution and flat-slot CSE IR (``SlotSpec``, ``StrategyPlan``)."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final
lazy from collections.abc import Mapping, Sequence

lazy from nautilus_trader.model import InstrumentId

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
from naughty.strategy.specs import EntryConflictPolicy
lazy from naughty.strategy.specs import InstrumentsInput, PriceRule, StrategyMode
lazy from naughty.streams import ResolutionLiteral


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
                raise CompilationError(
                    f"Duplicate InstrumentId {inst_id!s} mapped by both "
                    f"{seen_ids[inst_id]!r} and {alias!r}."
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
                raise CompilationError(
                    f"Ambiguous symbol alias {alias!r} shared by {resolved[alias]!s} and "
                    f"{inst_id!s}; pass an explicit dict mapping aliases to InstrumentIds."
                )
            resolved[alias] = inst_id
        return resolved

    raise CompilationError(
        f"Unsupported instruments container {type(instruments).__name__!r}; "
        "expected Mapping or Sequence."
    )


_MODE_A_BOOL_KEYS: Final[frozenset[str]] = frozenset(
    {"universe_where", "long_enter", "long_exit", "short_enter", "short_exit"}
)
_ROOT_SLOT_SPECS: Final[tuple[tuple[str, str], ...]] = (
    ("universe.where", "universe_where"),
    ("long.enter", "long_enter"),
    ("long.exit", "long_exit"),
    ("long.order.price", "long_order_price"),
    ("short.enter", "short_enter"),
    ("short.exit", "short_exit"),
    ("short.order.price", "short_order_price"),
    ("size", "size"),
    ("size.rank_by", "rank_by"),
    ("weights", "weights"),
    ("stop_loss", "stop_loss"),
    ("stop_loss.long", "stop_loss_long"),
    ("stop_loss.short", "stop_loss_short"),
    ("take_profit", "take_profit"),
    ("take_profit.long", "take_profit_long"),
    ("take_profit.short", "take_profit_short"),
    ("trailing_stop", "trailing_stop"),
    ("scale_out.target", "scale_out_target"),
    ("scale_out.long_target", "scale_out_long_target"),
    ("scale_out.short_target", "scale_out_short_target"),
    ("scale_out.be_trigger", "scale_out_be_trigger"),
    ("scale_out.long_be_trigger", "scale_out_long_be_trigger"),
    ("scale_out.short_be_trigger", "scale_out_short_be_trigger"),
    ("scale_out.runner_target", "scale_out_runner_target"),
    ("scale_out.long_runner_target", "scale_out_long_runner_target"),
    ("scale_out.short_runner_target", "scale_out_short_runner_target"),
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
    entry_conflict_policy: EntryConflictPolicy = EntryConflictPolicy.SKIP
    # Root slot indices into `slots`
    universe_where_slot: int | None = None
    long_enter_slot: int | None = None
    long_exit_slot: int | None = None
    long_order_price_slot: int | None = None
    long_limit_slots: tuple[int, ...] = ()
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

    def _active_mode_a_slots(self) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
        """Return active ``(bool_slots, float_slots)`` ``(name, slot_id)`` pairs for Mode A."""
        bool_slots: list[tuple[str, int]] = []
        float_slots: list[tuple[str, int]] = []
        for _, key in _ROOT_SLOT_SPECS:
            sid: int | None = getattr(self, f"{key}_slot")
            if sid is not None and key != "weights":
                (bool_slots if key in _MODE_A_BOOL_KEYS else float_slots).append((key, sid))
        float_slots.extend(
            (f"long.limit_level_{i + 1}", sid) for i, sid in enumerate(self.long_limit_slots)
        )
        return bool_slots, float_slots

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
        if self.entry_conflict_policy is not EntryConflictPolicy.SKIP:
            lines.append(f"  entry_conflict: {self.entry_conflict_policy.value}")
        if self.tradable_symbols is not None:
            lines.append(f"  tradable_symbols: [{', '.join(self.tradable_symbols)}]")
        if self.reference_only_symbols:
            lines.append(f"  reference_only_symbols: [{', '.join(self.reference_only_symbols)}]")
        lines.append(f"  slots ({len(self.slots)}):")
        for slot in self.slots:
            scope = (
                f"sym={slot.symbol_scope}"
                if slot.symbol_scope is not None
                else ("cs" if slot.is_cs else ("per_sym" if slot.is_per_symbol else "scalar"))
            )
            tf_part = f" tf={slot.tf_scope}" if slot.tf_scope is not None else ""
            kids = ",".join(f"#{c}" for c in slot.child_slots)
            lines.append(
                f"    [{slot.slot_id}] {type(slot.expr).__name__}({kids}) "
                f"[{slot.dtype.value} {scope}{tf_part} warmup={slot.warmup_bars}]"
            )
        roots = [
            *(
                f"{label}=#{sid}"
                for label, key in _ROOT_SLOT_SPECS
                if (sid := getattr(self, f"{key}_slot")) is not None
            ),
            *(f"weights[{sym!r}]=#{sid}" for sym, sid in self.leg_weight_slots.items()),
            *(f"watch.{watch_name}=#{sid}" for watch_name, sid in self.watch_slots.items()),
        ]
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
        "_key_to_id",
        "_referenced_symbols",
        "_required_streams",
        "_slots",
        "_tf_set",
        "has_any_cs",
    )

    def __init__(self, base_tf: str | None) -> None:
        self._base_tf = base_tf
        self._base_ns = parse_timeframe_ns(base_tf) if base_tf is not None else None
        self._key_to_id: dict[tuple[ExprKey, str | None, str | None], int] = {}
        self._slots: list[SlotSpec] = []
        self._tf_set: set[str] = {base_tf} if base_tf is not None else set()
        self.has_any_cs = False
        self._referenced_symbols: set[str] = set()
        self._required_streams: set[str] = set()

    @property
    def slots(self) -> tuple[SlotSpec, ...]:
        return tuple(self._slots)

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
            child_max = max((self._slots[cid].warmup_bars for cid in child_slots), default=0)
            warmup_bars = child_max + expr.intrinsic_warmup()

        is_cs = expr.is_cs_node()
        if is_cs:
            self.has_any_cs = True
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
        tf_pairs: list[tuple[str, str | None]] = [(tf, tf) for tf in sorted_tfs]
        if self._base_tf is None and any(s.tf_scope is None for s in self._slots):
            tf_pairs.insert(0, ("base", None))
        warmup = {
            k: max((s.warmup_bars for s in self._slots if s.tf_scope == scope), default=0)
            for k, scope in tf_pairs
        }
        return sorted_tfs, warmup


__all__ = [
    "SlotSpec",
    "StrategyPlan",
    "resolve_instrument_map",
]
