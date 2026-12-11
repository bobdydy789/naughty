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
    require_bool_expr,
    require_float_expr,
    validate_symbol,
)
from naughty.strategy.specs import EntryConflictPolicy, Universe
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


def _collect_by_timeframes(expr: Expr[Any] | None) -> tuple[str, ...]:
    """Return sorted unique candidate ``TimeframeExpr`` timeframes inside ``Universe.by``."""
    if expr is None or not expr.has_tf_node():
        return ()
    found: set[str] = set()
    seen: set[int] = set()
    stack: list[Expr[Any]] = [expr]
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        if isinstance(node, TimeframeExpr):
            if node.has_unbound_leaves():
                found.add(node.timeframe)
        elif node.has_tf_node():
            stack.extend(node.children())
    return tuple(sorted(found, key=parse_timeframe_ns))


@dataclass(frozen=True, slots=True, eq=False)
class UniverseSelectExpr(Expr[bool]):
    """Stage-1 point-in-time universe mask selector AST node (``Expr[bool]``).

    Child expression order returned by ``children()`` is strictly deterministic:
    ``(where, by)`` omitting any ``None`` entries:
    - ``where`` and ``by`` both non-None -> ``child_slots == (where_slot, by_slot)``
    - only ``where`` non-None -> ``child_slots == (where_slot,)``
    - only ``by`` non-None -> ``child_slots == (by_slot,)``
    - neither non-None -> ``child_slots == ()``
    """

    spec: Universe
    where: Expr[bool] | None = None
    by: Expr[float] | None = None
    by_timeframes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.spec, Universe):
            raise InvalidExprError(
                f"UniverseSelectExpr.spec must be a Universe, got {self.spec!r}."
            )
        if self.where is not None:
            require_bool_expr(self.where, "UniverseSelectExpr.where")
        if self.by is not None:
            require_float_expr(self.by, "UniverseSelectExpr.by")
        if not isinstance(self.by_timeframes, tuple):
            raise InvalidExprError(
                f"UniverseSelectExpr.by_timeframes must be a tuple[str, ...], "
                f"got {self.by_timeframes!r}."
            )
        canon_tfs = tuple(sorted(set(self.by_timeframes), key=parse_timeframe_ns))
        if canon_tfs != self.by_timeframes:
            object.__setattr__(self, "by_timeframes", canon_tfs)

    @property
    def dtype(self) -> ExprDType:
        return ExprDType.BOOL

    def has_unbound_leaves(self) -> bool:
        return True

    def children(self) -> tuple[Expr[Any], ...]:
        """Return non-None Stage-1 child operands in deterministic order ``(where, by)``."""
        return tuple(e for e in (self.where, self.by) if e is not None)

    def resolve_child_slots(self, child_slots: tuple[int, ...]) -> tuple[int | None, int | None]:
        """Unpack ``SlotSpec.child_slots`` into ``(where_slot_id, by_slot_id)``."""
        idx = 0
        where_sid: int | None = None
        by_sid: int | None = None
        if self.where is not None:
            where_sid = child_slots[idx]
            idx += 1
        if self.by is not None:
            by_sid = child_slots[idx]
        return where_sid, by_sid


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
    uni_mask_slot: int | None = None


@dataclass(frozen=True, slots=True)
class StrategyPlan:
    """Validated static execution plan and flat-slot CSE IR returned by ``Strategy.inspect``."""

    strategy_name: str
    mode: StrategyMode
    base_timeframe: str | None
    slots: tuple[SlotSpec, ...]
    timeframes: tuple[str, ...]
    warmup_by_tf: frozendict[str, int]
    referenced_symbols: frozenset[str]
    warnings: tuple[str, ...] = ()
    instrument_map: frozendict[str, InstrumentId] | None = None
    tradable_symbols: tuple[str, ...] | None = None
    reference_only_symbols: tuple[str, ...] = ()
    required_streams: frozenset[str] = frozenset()
    min_resolution: ResolutionLiteral = "bar"
    adapter_names: tuple[str, ...] = ()
    uses_portfolio_model: bool = False
    entry_conflict_policy: EntryConflictPolicy = EntryConflictPolicy.SKIP
    universe_spec: Universe = field(default_factory=Universe)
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
    leg_weight_slots: frozendict[str, int] = frozendict()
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
    watch_slots: frozendict[str, int] = frozendict()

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
            mask_part = f" uni_mask=#{slot.uni_mask_slot}" if slot.uni_mask_slot is not None else ""
            kids = ",".join(f"#{c}" for c in slot.child_slots)
            lines.append(
                f"    [{slot.slot_id}] {type(slot.expr).__name__}({kids}) "
                f"[{slot.dtype.value} {scope}{tf_part}{mask_part} warmup={slot.warmup_bars}]"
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
    """Purely monotonic DAG walker deduplicating AST nodes by scoped CSE & universe mask."""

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
        self._key_to_id: dict[tuple[ExprKey, str | None, str | None, int | None], int] = {}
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

    def for_mask(self, uni_mask_slot: int | None) -> _StageInterner:
        """Return an immutable interning view bound to ``uni_mask_slot``."""
        return _StageInterner(self, uni_mask_slot)

    def intern_root(self, expr: Expr[Any], *, uni_mask_slot: int | None = None) -> int:
        return self._intern(expr, tf_scope=self._base_tf, uni_mask_slot=uni_mask_slot)

    def intern_opt(self, expr: Expr[Any] | None, *, uni_mask_slot: int | None = None) -> int | None:
        return self.intern_root(expr, uni_mask_slot=uni_mask_slot) if expr is not None else None

    def intern_rule(
        self, rule: PriceRule | None, *, uni_mask_slot: int | None = None
    ) -> int | None:
        return (
            self.intern_root(rule.expr, uni_mask_slot=uni_mask_slot) if rule is not None else None
        )

    def _intern(
        self,
        expr: Expr[Any],
        tf_scope: str | None,
        uni_mask_slot: int | None,
    ) -> int:
        if expr.is_cs_node() and uni_mask_slot is not None and tf_scope != self._base_tf:
            raise InvalidExprError(
                f"Cross-sectional (.cs) operator cannot be nested inside .tf({tf_scope!r}) "
                "when a universe mask is active because higher-timeframe sub-tapes step "
                f"before the base-timeframe ({self._base_tf!r}) universe mask; "
                f"write expr.tf({tf_scope!r}).cs.<op>(...) instead of "
                f"(expr.cs.<op>(...)).tf({tf_scope!r})."
            )

        is_per_sym = expr.has_unbound_leaves() or expr.has_cs_node()
        ref_syms = expr.referenced_symbols()
        sym_scope = next(iter(ref_syms)) if (not is_per_sym and len(ref_syms) == 1) else None
        effective_uni_mask = uni_mask_slot if expr.has_cs_node() else None
        key = (ExprKey(expr), sym_scope, tf_scope, effective_uni_mask)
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
            child_slots: tuple[int, ...] = (
                self._intern(expr.operand, tf_scope=expr.timeframe, uni_mask_slot=uni_mask_slot),
            )
            warmup_bars = expr.intrinsic_warmup()
        else:
            if isinstance(expr, UniverseSelectExpr):
                where_sid = (
                    self._intern(expr.where, tf_scope=tf_scope, uni_mask_slot=None)
                    if expr.where is not None
                    else None
                )
                by_sid = (
                    self._intern(expr.by, tf_scope=tf_scope, uni_mask_slot=where_sid)
                    if expr.by is not None
                    else None
                )
                child_slots = tuple(sid for sid in (where_sid, by_sid) if sid is not None)
            else:
                child_slots = tuple(
                    self._intern(child, tf_scope=tf_scope, uni_mask_slot=uni_mask_slot)
                    for child in expr.children()
                )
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
            uni_mask_slot=effective_uni_mask,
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


@dataclass(frozen=True, slots=True)
class _StageInterner:
    """Lightweight immutable interning view binding an explicit ``uni_mask_slot``."""

    builder: _SlotBuilder
    uni_mask_slot: int | None = None

    def root(self, expr: Expr[Any]) -> int:
        return self.builder.intern_root(expr, uni_mask_slot=self.uni_mask_slot)

    def opt(self, expr: Expr[Any] | None) -> int | None:
        return self.builder.intern_opt(expr, uni_mask_slot=self.uni_mask_slot)

    def rule(self, rule: PriceRule | None) -> int | None:
        return self.builder.intern_rule(rule, uni_mask_slot=self.uni_mask_slot)


__all__ = [
    "SlotSpec",
    "StrategyPlan",
    "UniverseSelectExpr",
    "resolve_instrument_map",
]
