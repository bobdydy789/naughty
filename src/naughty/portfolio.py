"""Strictly-causal multi-asset ``PortfolioModel`` protocol, rollups, and sleeve composition."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from naughty.expr import InvalidExprError, parse_timeframe_ns, validate_symbol
from naughty.streams import AUX_RESAMPLE_AGG

type CapModeLiteral = Literal["sleeve_gross", "net"]

_EMPTY_FLOAT_MAP: Mapping[str, float] = MappingProxyType({})
_EMPTY_AUX_MAP: Mapping[str, Mapping[str, float]] = MappingProxyType({})
_EMPTY_BAR_MAP: Mapping[str, BarSnapshot] = MappingProxyType({})
_EMPTY_HISTORY_MAP: Mapping[str, tuple[BarHistoryEntry, ...]] = MappingProxyType({})
_VALID_CAP_MODES: frozenset[str] = frozenset({"sleeve_gross", "net"})


def _encode_opt_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _decode_opt_float(raw: Any, default: float) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int | float):
        val = float(raw)
        return val if math.isfinite(val) else default
    return default


def _validate_non_neg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidExprError(f"{name} must be a non-negative finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise InvalidExprError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def _validate_stream_names(raw: Collection[str], label: str) -> frozenset[str]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Collection):
        raise InvalidExprError(
            f"{label} must be a collection of stream name strings, got {type(raw).__name__!r}."
        )
    out: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item or item != item.strip():
            raise InvalidExprError(f"{label} entry must be a non-empty string, got {item!r}.")
        out.add(item)
    return frozenset(out)


def _apply_pause_clamp(prev_w: float, raw_w: float) -> float:
    """Exit-only clamp: allows reductions toward 0.0, blocks new entries, increases, and flips."""
    if prev_w > 0.0:
        if raw_w <= 0.0:
            return 0.0
        return min(prev_w, raw_w)
    if prev_w < 0.0:
        if raw_w >= 0.0:
            return 0.0
        return max(prev_w, raw_w)
    return 0.0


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
    return _validate_stream_names(raw, "PortfolioModel.required_streams")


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


def _serialize_bar_snapshot(snap: BarSnapshot) -> dict[str, Any]:
    return {
        "open": _encode_opt_float(snap.open),
        "high": _encode_opt_float(snap.high),
        "low": _encode_opt_float(snap.low),
        "close": _encode_opt_float(snap.close),
        "volume": _encode_opt_float(snap.volume),
        "is_ffilled": bool(snap.is_ffilled),
    }


def _deserialize_bar_snapshot(raw: Mapping[str, Any]) -> BarSnapshot:
    return BarSnapshot(
        open=_decode_opt_float(raw.get("open"), math.nan),
        high=_decode_opt_float(raw.get("high"), math.nan),
        low=_decode_opt_float(raw.get("low"), math.nan),
        close=_decode_opt_float(raw.get("close"), math.nan),
        volume=_decode_opt_float(raw.get("volume"), 0.0),
        is_ffilled=bool(raw.get("is_ffilled", False)),
    )


@dataclass(slots=True)
class _BucketAccumulator:
    """Mutable per-symbol OHLCV + auxiliary accumulator for one coarser UTC bucket."""

    bucket_id: int
    open: float = math.nan
    high: float = -math.inf
    low: float = math.inf
    close: float = math.nan
    volume: float = 0.0
    has_fresh: bool = False
    sum_aux: dict[str, float] = field(default_factory=dict)
    last_aux: dict[str, float] = field(default_factory=dict)

    def reset_for_bucket(self, bucket_id: int) -> None:
        self.bucket_id = bucket_id
        self.open = math.nan
        self.high = -math.inf
        self.low = math.inf
        self.close = math.nan
        self.volume = 0.0
        self.has_fresh = False
        self.sum_aux.clear()
        self.last_aux.clear()

    def update_bar(self, snap: BarSnapshot) -> None:
        if not snap.is_ffilled and math.isfinite(snap.close) and snap.close > 0.0:
            if not self.has_fresh:
                self.open = snap.open if math.isfinite(snap.open) else snap.close
                self.high = snap.high if math.isfinite(snap.high) else snap.close
                self.low = snap.low if math.isfinite(snap.low) else snap.close
                self.has_fresh = True
            else:
                if math.isfinite(snap.high):
                    self.high = max(self.high, snap.high)
                if math.isfinite(snap.low):
                    self.low = min(self.low, snap.low)
            self.close = snap.close
            if math.isfinite(snap.volume) and snap.volume > 0.0:
                self.volume += snap.volume
        elif not self.has_fresh and math.isfinite(snap.close) and snap.close > 0.0:
            self.open = snap.close
            self.high = snap.close
            self.low = snap.close
            self.close = snap.close

    def update_aux(self, sym_aux: Mapping[str, float], sum_streams: frozenset[str]) -> None:
        for name, raw_val in sym_aux.items():
            val = float(raw_val)
            if not math.isfinite(val):
                continue
            if name in sum_streams:
                self.sum_aux[name] = self.sum_aux.get(name, 0.0) + val
            else:
                self.last_aux[name] = val

    def to_snapshot_and_aux(self) -> tuple[BarSnapshot | None, dict[str, float]]:
        if not (math.isfinite(self.close) and self.close > 0.0):
            return None, {}
        snap = BarSnapshot(
            open=self.open if math.isfinite(self.open) else self.close,
            high=self.high if math.isfinite(self.high) else self.close,
            low=self.low if math.isfinite(self.low) else self.close,
            close=self.close,
            volume=self.volume,
            is_ffilled=not self.has_fresh,
        )
        aux_out: dict[str, float] = dict(self.last_aux)
        aux_out.update(self.sum_aux)
        return snap, aux_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_id": self.bucket_id,
            "open": _encode_opt_float(self.open),
            "high": _encode_opt_float(self.high),
            "low": _encode_opt_float(self.low),
            "close": _encode_opt_float(self.close),
            "volume": float(self.volume),
            "has_fresh": self.has_fresh,
            "sum_aux": {k: float(v) for k, v in self.sum_aux.items() if math.isfinite(v)},
            "last_aux": {k: float(v) for k, v in self.last_aux.items() if math.isfinite(v)},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> _BucketAccumulator:
        acc = cls(
            bucket_id=int(raw.get("bucket_id", -1)),
            open=_decode_opt_float(raw.get("open"), math.nan),
            high=_decode_opt_float(raw.get("high"), -math.inf),
            low=_decode_opt_float(raw.get("low"), math.inf),
            close=_decode_opt_float(raw.get("close"), math.nan),
            volume=_decode_opt_float(raw.get("volume"), 0.0),
            has_fresh=bool(raw.get("has_fresh", False)),
        )
        raw_sum = raw.get("sum_aux")
        if isinstance(raw_sum, Mapping):
            for k, v in raw_sum.items():
                if isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool):
                    fv = float(v)
                    if math.isfinite(fv):
                        acc.sum_aux[k] = fv
        raw_last = raw.get("last_aux")
        if isinstance(raw_last, Mapping):
            for k, v in raw_last.items():
                if isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool):
                    fv = float(v)
                    if math.isfinite(fv):
                        acc.last_aux[k] = fv
        return acc


class CausalBarRollup:
    """Strictly causal online sub-timeframe to coarser-timeframe bar & aux stream aggregator.

    Accumulates closed sub-bars in UTC buckets ``(bucket_end_ns - target_tf_ns, bucket_end_ns]``
    and emits ``(closed_bars, closed_aux)`` strictly when ``ts_event % target_tf_ns == 0``.
    """

    def __init__(
        self,
        target_timeframe: str,
        *,
        base_timeframe: str | None = None,
        sum_streams: Collection[str] = (),
        sum_funding: bool = True,
    ) -> None:
        self._target_timeframe: str = target_timeframe
        self._target_tf_ns: int = parse_timeframe_ns(target_timeframe)
        self._base_timeframe: str | None = base_timeframe
        self._base_tf_ns: int | None = None
        if base_timeframe is not None:
            base_ns = parse_timeframe_ns(base_timeframe)
            if base_ns > self._target_tf_ns or (self._target_tf_ns % base_ns) != 0:
                raise InvalidExprError(
                    f"CausalBarRollup target_timeframe={target_timeframe!r} must be an integer "
                    f"multiple of base_timeframe={base_timeframe!r}."
                )
            self._base_tf_ns = base_ns

        if not isinstance(sum_funding, bool):
            raise InvalidExprError(f"sum_funding must be a bool, got {sum_funding!r}.")
        self._sum_funding: bool = sum_funding

        custom_sum = _validate_stream_names(sum_streams, "CausalBarRollup.sum_streams")
        effective_sum: set[str] = {name for name, agg in AUX_RESAMPLE_AGG.items() if agg == "sum"}
        if sum_funding:
            effective_sum.add("funding")
        effective_sum.update(custom_sum)
        self._sum_streams: frozenset[str] = frozenset(effective_sum)

        self._accumulators: dict[str, _BucketAccumulator] = {}
        self._last_flushed_ts: int | None = None

    @property
    def target_timeframe(self) -> str:
        return self._target_timeframe

    @property
    def target_tf_ns(self) -> int:
        return self._target_tf_ns

    @property
    def base_timeframe(self) -> str | None:
        return self._base_timeframe

    @property
    def base_tf_ns(self) -> int | None:
        return self._base_tf_ns

    @property
    def sum_funding(self) -> bool:
        return self._sum_funding

    @property
    def sum_streams(self) -> frozenset[str]:
        return self._sum_streams

    def ingest(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]] = _EMPTY_AUX_MAP,
    ) -> tuple[dict[str, BarSnapshot], dict[str, dict[str, float]]] | None:
        """Ingest one sub-bar close; emit ``(closed_bars, closed_aux)`` strictly on target close."""
        ts = int(ts_event)
        if self._last_flushed_ts is not None and ts <= self._last_flushed_ts:
            return None

        tf_ns = self._target_tf_ns
        bucket_id = (ts - 1) // tf_ns

        for sym, snap in bars.items():
            acc = self._accumulators.get(sym)
            if acc is None:
                acc = _BucketAccumulator(bucket_id=bucket_id)
                self._accumulators[sym] = acc
            elif acc.bucket_id != bucket_id:
                acc.reset_for_bucket(bucket_id)
            acc.update_bar(snap)
            sym_aux = aux.get(sym)
            if sym_aux:
                acc.update_aux(sym_aux, self._sum_streams)

        for sym, sym_aux in aux.items():
            if sym in bars or not sym_aux:
                continue
            acc = self._accumulators.get(sym)
            if acc is not None and acc.bucket_id == bucket_id:
                acc.update_aux(sym_aux, self._sum_streams)

        if (ts % tf_ns) != 0:
            return None

        self._last_flushed_ts = ts
        closed_bars: dict[str, BarSnapshot] = {}
        closed_aux: dict[str, dict[str, float]] = {}
        for sym, acc in self._accumulators.items():
            if acc.bucket_id != bucket_id:
                continue
            rolled_snap, rolled_aux = acc.to_snapshot_and_aux()
            if rolled_snap is not None:
                closed_bars[sym] = rolled_snap
                if rolled_aux:
                    closed_aux[sym] = rolled_aux
        self._accumulators.clear()

        if not closed_bars:
            return None
        return closed_bars, closed_aux

    def save_state(self) -> dict[str, Any]:
        """Serialize partial bucket accumulators and last flushed timestamp (strict JSON-safe)."""
        return {
            "target_timeframe": self._target_timeframe,
            "last_flushed_ts": self._last_flushed_ts,
            "accumulators": {sym: acc.to_dict() for sym, acc in self._accumulators.items()},
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore partial bucket accumulators from ``save_state()``."""
        self.reset()
        raw_last = state.get("last_flushed_ts")
        if raw_last is not None and not isinstance(raw_last, bool) and isinstance(raw_last, int):
            self._last_flushed_ts = raw_last
        raw_accs = state.get("accumulators")
        if isinstance(raw_accs, Mapping):
            for sym, raw_acc in raw_accs.items():
                if isinstance(sym, str) and isinstance(raw_acc, Mapping):
                    self._accumulators[sym] = _BucketAccumulator.from_dict(raw_acc)

    def reset(self) -> None:
        """Clear all partial bucket accumulators and flush history."""
        self._accumulators.clear()
        self._last_flushed_ts = None


@dataclass(frozen=True, slots=True)
class SleeveSpec:
    """Immutable specification of one portfolio sleeve inside ``CompositePortfolioModel``."""

    name: str
    model: PortfolioModel
    timeframe: str | None = field(default=None, kw_only=True)
    weight_scale: float = field(default=1.0, kw_only=True)
    enabled: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name != self.name.strip():
            raise InvalidExprError(
                f"SleeveSpec.name must be a non-empty trimmed string, got {self.name!r}."
            )
        if not isinstance(self.model, PortfolioModel):
            raise InvalidExprError(
                "SleeveSpec.model must implement PortfolioModel, "
                f"got {type(self.model).__name__!r}."
            )
        if self.timeframe is not None:
            parse_timeframe_ns(self.timeframe)
        scale = _validate_non_neg_float(self.weight_scale, "SleeveSpec.weight_scale")
        object.__setattr__(self, "weight_scale", scale)
        if not isinstance(self.enabled, bool):
            raise InvalidExprError(f"SleeveSpec.enabled must be a bool, got {self.enabled!r}.")


@dataclass(slots=True)
class _SleeveRuntime:
    """Mutable per-sleeve runtime state owned by ``CompositePortfolioModel``."""

    spec: SleeveSpec
    tf_ns: int
    exclude_symbols: frozenset[str]
    history_window: int
    rollup: CausalBarRollup | None
    latest_weights: dict[str, float] = field(default_factory=dict)
    pending_boundary_ts: int | None = None
    needs_rebalance: bool = False
    pending_bars: dict[str, BarSnapshot] = field(default_factory=dict)
    pending_aux: dict[str, dict[str, float]] = field(default_factory=dict)
    bar_history: dict[str, deque[BarHistoryEntry]] = field(default_factory=dict)

    def reset(self) -> None:
        self.spec.model.reset()
        self.latest_weights.clear()
        if self.rollup is not None:
            self.rollup.reset()
        self.pending_boundary_ts = None
        self.needs_rebalance = False
        self.pending_bars.clear()
        self.pending_aux.clear()
        self.bar_history.clear()

    def save_state(self) -> dict[str, Any]:
        hist_out: dict[str, list[dict[str, Any]]] = {}
        if self.history_window > 0 and self.rollup is not None:
            for sym, entries in self.bar_history.items():
                hist_out[sym] = [
                    {
                        "ts_event": entry.ts_event,
                        "bar": _serialize_bar_snapshot(entry.bar),
                        "aux": {k: float(v) for k, v in entry.aux.items() if math.isfinite(v)},
                    }
                    for entry in entries
                ]
        return {
            "model": self.spec.model.save_state(),
            "latest_weights": {
                sym: float(w) for sym, w in self.latest_weights.items() if math.isfinite(w)
            },
            "rollup": self.rollup.save_state() if self.rollup is not None else None,
            "pending_boundary_ts": self.pending_boundary_ts,
            "needs_rebalance": self.needs_rebalance,
            "pending_bars": {
                sym: _serialize_bar_snapshot(snap) for sym, snap in self.pending_bars.items()
            },
            "pending_aux": {
                sym: {k: float(v) for k, v in vals.items() if math.isfinite(v)}
                for sym, vals in self.pending_aux.items()
            },
            "bar_history": hist_out,
        }

    def load_state(self, raw: Mapping[str, Any]) -> None:
        self.reset()
        model_state = raw.get("model")
        if isinstance(model_state, Mapping):
            self.spec.model.load_state(model_state)
        raw_weights = raw.get("latest_weights")
        if isinstance(raw_weights, Mapping):
            for sym, val in raw_weights.items():
                if (
                    isinstance(sym, str)
                    and isinstance(val, int | float)
                    and not isinstance(val, bool)
                ):
                    fv = float(val)
                    if math.isfinite(fv) and fv != 0.0:
                        self.latest_weights[sym] = fv
        if self.rollup is not None:
            raw_rollup = raw.get("rollup")
            if isinstance(raw_rollup, Mapping):
                self.rollup.load_state(raw_rollup)
        raw_pts = raw.get("pending_boundary_ts")
        if raw_pts is not None and not isinstance(raw_pts, bool) and isinstance(raw_pts, int):
            self.pending_boundary_ts = raw_pts
        self.needs_rebalance = bool(raw.get("needs_rebalance", False))
        raw_pbars = raw.get("pending_bars")
        if isinstance(raw_pbars, Mapping):
            for sym, bdict in raw_pbars.items():
                if isinstance(sym, str) and isinstance(bdict, Mapping):
                    self.pending_bars[sym] = _deserialize_bar_snapshot(bdict)
        raw_paux = raw.get("pending_aux")
        if isinstance(raw_paux, Mapping):
            for sym, adict in raw_paux.items():
                if isinstance(sym, str) and isinstance(adict, Mapping):
                    cleaned: dict[str, float] = {}
                    for k, v in adict.items():
                        if (
                            isinstance(k, str)
                            and isinstance(v, int | float)
                            and not isinstance(v, bool)
                        ):
                            fv = float(v)
                            if math.isfinite(fv):
                                cleaned[k] = fv
                    if cleaned:
                        self.pending_aux[sym] = cleaned
        if self.history_window > 0 and self.rollup is not None:
            raw_hist = raw.get("bar_history")
            if isinstance(raw_hist, Mapping):
                for sym, entries in raw_hist.items():
                    if not isinstance(sym, str) or not isinstance(entries, list):
                        continue
                    dq: deque[BarHistoryEntry] = deque(maxlen=self.history_window)
                    for item in entries:
                        if not isinstance(item, Mapping):
                            continue
                        ts_val = item.get("ts_event")
                        b_raw = item.get("bar")
                        if (
                            isinstance(ts_val, bool)
                            or not isinstance(ts_val, int)
                            or not isinstance(b_raw, Mapping)
                        ):
                            continue
                        snap = _deserialize_bar_snapshot(b_raw)
                        a_raw = item.get("aux")
                        a_clean: dict[str, float] = {}
                        if isinstance(a_raw, Mapping):
                            for k, v in a_raw.items():
                                if (
                                    isinstance(k, str)
                                    and isinstance(v, int | float)
                                    and not isinstance(v, bool)
                                ):
                                    fv = float(v)
                                    if math.isfinite(fv):
                                        a_clean[k] = fv
                        aux_proxy = MappingProxyType(a_clean) if a_clean else _EMPTY_FLOAT_MAP
                        dq.append(BarHistoryEntry(ts_event=ts_val, bar=snap, aux=aux_proxy))
                    self.bar_history[sym] = dq


class CompositePortfolioModel:
    """Strictly-causal multi-sleeve Mode B ``PortfolioModel`` with mixed-timeframe rollups.

    Orchestrates heterogeneous ``SleeveSpec`` models running on the base timeframe or coarser
    UTC integer-multiple timeframes, applying per-sleeve exit-only pause gating, weight scaling,
    per-symbol long/short caps (``sleeve_gross`` or ``net``), cross-sleeve algebraic netting,
    and portfolio-wide gross leverage scaling.
    """

    def __init__(
        self,
        sleeves: Sequence[SleeveSpec],
        *,
        base_timeframe: str = "1m",
        max_long_weight_per_symbol: float | None = None,
        max_short_weight_per_symbol: float | None = None,
        max_gross_leverage: float | None = None,
        cap_mode: CapModeLiteral = "sleeve_gross",
        exclude_symbols: Collection[str] = (),
    ) -> None:
        if isinstance(sleeves, str | bytes) or not isinstance(sleeves, Sequence) or not sleeves:
            raise InvalidExprError(
                "CompositePortfolioModel requires a non-empty sequence of SleeveSpec."
            )
        self._base_timeframe: str = base_timeframe
        self._base_tf_ns: int = parse_timeframe_ns(base_timeframe)

        self._max_long_weight_per_symbol: float | None = (
            _validate_non_neg_float(max_long_weight_per_symbol, "max_long_weight_per_symbol")
            if max_long_weight_per_symbol is not None
            else None
        )
        self._max_short_weight_per_symbol: float | None = (
            _validate_non_neg_float(max_short_weight_per_symbol, "max_short_weight_per_symbol")
            if max_short_weight_per_symbol is not None
            else None
        )
        self._max_gross_leverage: float | None = (
            _validate_non_neg_float(max_gross_leverage, "max_gross_leverage")
            if max_gross_leverage is not None
            else None
        )
        if cap_mode not in _VALID_CAP_MODES:
            raise InvalidExprError(f"cap_mode must be 'sleeve_gross' or 'net', got {cap_mode!r}.")
        self._cap_mode: CapModeLiteral = cap_mode

        if isinstance(exclude_symbols, str | bytes) or not isinstance(exclude_symbols, Collection):
            raise InvalidExprError(
                "exclude_symbols must be a collection of symbol strings, "
                f"got {type(exclude_symbols).__name__!r}."
            )
        explicit_exclude = frozenset(validate_symbol(sym) for sym in exclude_symbols)

        seen_names: set[str] = set()
        runtimes: list[_SleeveRuntime] = []
        req_streams: set[str] = set()
        enabled_excludes: list[frozenset[str]] = []
        max_warmup = 0
        max_base_history = 0

        for spec in sleeves:
            if not isinstance(spec, SleeveSpec):
                raise InvalidExprError(
                    f"CompositePortfolioModel sleeves entries must be SleeveSpec, "
                    f"got {type(spec).__name__!r}."
                )
            if spec.name in seen_names:
                raise InvalidExprError(f"Duplicate sleeve name {spec.name!r}.")
            seen_names.add(spec.name)

            s_streams = model_required_streams(spec.model)
            s_excl = model_exclude_symbols(spec.model)
            s_warmup = model_warmup_bars(spec.model)
            s_hw = model_history_window(spec.model)

            s_tf_ns = (
                parse_timeframe_ns(spec.timeframe)
                if spec.timeframe is not None
                else self._base_tf_ns
            )
            rollup: CausalBarRollup | None = None
            if spec.enabled:
                if s_tf_ns < self._base_tf_ns or (s_tf_ns % self._base_tf_ns) != 0:
                    raise InvalidExprError(
                        f"Enabled sleeve {spec.name!r} timeframe={spec.timeframe!r} must be an "
                        f"integer multiple >= base_timeframe={base_timeframe!r}."
                    )
                if s_tf_ns > self._base_tf_ns:
                    assert spec.timeframe is not None
                    rollup = CausalBarRollup(spec.timeframe, base_timeframe=base_timeframe)
                else:
                    max_base_history = max(max_base_history, s_hw)

                req_streams.update(s_streams)
                enabled_excludes.append(s_excl)
                ratio = max(1, s_tf_ns // self._base_tf_ns)
                max_warmup = max(max_warmup, s_warmup * ratio)
            elif s_tf_ns > self._base_tf_ns and (s_tf_ns % self._base_tf_ns) == 0:
                assert spec.timeframe is not None
                rollup = CausalBarRollup(spec.timeframe, base_timeframe=base_timeframe)

            runtimes.append(
                _SleeveRuntime(
                    spec=spec,
                    tf_ns=s_tf_ns,
                    exclude_symbols=s_excl,
                    history_window=s_hw,
                    rollup=rollup,
                )
            )

        common_sleeve_exclude: frozenset[str] = (
            frozenset.intersection(*enabled_excludes) if enabled_excludes else frozenset()
        )

        self._sleeves: tuple[_SleeveRuntime, ...] = tuple(runtimes)
        self._paused: bool = False

        self.required_streams: frozenset[str] = frozenset(req_streams)
        self.exclude_symbols: frozenset[str] = explicit_exclude | common_sleeve_exclude
        self.warmup_bars: int = max_warmup
        self.history_window: int = max_base_history

    @property
    def sleeves(self) -> tuple[SleeveSpec, ...]:
        return tuple(rt.spec for rt in self._sleeves)

    @property
    def base_timeframe(self) -> str:
        return self._base_timeframe

    @property
    def cap_mode(self) -> CapModeLiteral:
        return self._cap_mode

    @property
    def max_long_weight_per_symbol(self) -> float | None:
        return self._max_long_weight_per_symbol

    @property
    def max_short_weight_per_symbol(self) -> float | None:
        return self._max_short_weight_per_symbol

    @property
    def max_gross_leverage(self) -> float | None:
        return self._max_gross_leverage

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise InvalidExprError(f"paused must be a bool, got {value!r}.")
        self._paused = value

    @property
    def sleeve_weights(self) -> Mapping[str, Mapping[str, float]]:
        """Read-only telemetry view of each sleeve's latest unscaled target weights."""
        return MappingProxyType(
            {
                rt.spec.name: (
                    MappingProxyType(dict(rt.latest_weights))
                    if rt.latest_weights
                    else _EMPTY_FLOAT_MAP
                )
                for rt in self._sleeves
            }
        )

    def _filter_bar_inputs(
        self,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
        excl: frozenset[str],
    ) -> tuple[Mapping[str, BarSnapshot], Mapping[str, Mapping[str, float]]]:
        if not excl:
            return bars, aux
        f_bars = MappingProxyType({s: b for s, b in bars.items() if s not in excl})
        f_aux = MappingProxyType({s: a for s, a in aux.items() if s not in excl})
        return f_bars, f_aux

    def _build_base_sleeve_context(
        self,
        rt: _SleeveRuntime,
        ctx: PortfolioContext,
    ) -> PortfolioContext:
        excl = rt.exclude_symbols
        hw = rt.history_window
        if not excl and hw == self.history_window:
            return ctx
        syms = tuple(s for s in ctx.symbols if s not in excl) if excl else ctx.symbols
        if hw <= 0:
            hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = _EMPTY_HISTORY_MAP
        else:
            hist_proxy = MappingProxyType({s: ctx.bar_history.get(s, ())[-hw:] for s in syms})
        if not excl:
            return PortfolioContext(
                ts_event=ctx.ts_event,
                symbols=syms,
                close=ctx.close,
                volume=ctx.volume,
                aux=ctx.aux,
                positions=ctx.positions,
                actual_weights=ctx.actual_weights,
                equity=ctx.equity,
                active_mask=ctx.active_mask,
                bars=ctx.bars,
                bar_history=hist_proxy,
            )
        return PortfolioContext(
            ts_event=ctx.ts_event,
            symbols=syms,
            close=MappingProxyType({s: ctx.close[s] for s in syms if s in ctx.close}),
            volume=MappingProxyType({s: ctx.volume[s] for s in syms if s in ctx.volume}),
            aux=MappingProxyType({s: ctx.aux.get(s, _EMPTY_FLOAT_MAP) for s in syms}),
            positions=MappingProxyType({s: ctx.positions.get(s, 0.0) for s in syms}),
            actual_weights=MappingProxyType({s: ctx.actual_weights.get(s, 0.0) for s in syms}),
            equity=ctx.equity,
            active_mask=MappingProxyType({s: ctx.active_mask.get(s, False) for s in syms}),
            bars=MappingProxyType({s: ctx.bars[s] for s in syms if s in ctx.bars}),
            bar_history=hist_proxy,
        )

    def _build_coarser_sleeve_context(
        self,
        rt: _SleeveRuntime,
        ctx: PortfolioContext,
    ) -> PortfolioContext:
        excl = rt.exclude_symbols
        syms = tuple(s for s in ctx.symbols if s not in excl) if excl else ctx.symbols
        closed_bars = rt.pending_bars
        closed_aux = rt.pending_aux

        close_map: dict[str, float] = {}
        vol_map: dict[str, float] = {}
        aux_map: dict[str, Mapping[str, float]] = {}
        pos_map: dict[str, float] = {}
        act_w_map: dict[str, float] = {}
        active_map: dict[str, bool] = {}
        bars_map: dict[str, BarSnapshot] = {}

        for sym in syms:
            pos_map[sym] = float(ctx.positions.get(sym, 0.0))
            act_w_map[sym] = float(ctx.actual_weights.get(sym, 0.0))
            snap = closed_bars.get(sym)
            is_act = bool(ctx.active_mask.get(sym, True)) and snap is not None
            active_map[sym] = is_act
            if snap is not None and is_act:
                close_map[sym] = snap.close
                vol_map[sym] = snap.volume
                bars_map[sym] = snap
                c_aux = closed_aux.get(sym)
                aux_map[sym] = MappingProxyType(dict(c_aux)) if c_aux else _EMPTY_FLOAT_MAP
            else:
                close_map[sym] = math.nan
                vol_map[sym] = 0.0
                aux_map[sym] = _EMPTY_FLOAT_MAP

        if rt.history_window > 0:
            hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = MappingProxyType(
                {sym: tuple(rt.bar_history.get(sym, ())) for sym in syms}
            )
        else:
            hist_proxy = _EMPTY_HISTORY_MAP

        return PortfolioContext(
            ts_event=ctx.ts_event,
            symbols=syms,
            close=MappingProxyType(close_map),
            volume=MappingProxyType(vol_map),
            aux=MappingProxyType(aux_map),
            positions=MappingProxyType(pos_map),
            actual_weights=MappingProxyType(act_w_map),
            equity=ctx.equity,
            active_mask=MappingProxyType(active_map),
            bars=MappingProxyType(bars_map),
            bar_history=hist_proxy,
        )

    def _update_sleeve_weights(
        self,
        rt: _SleeveRuntime,
        raw_targets: Mapping[str, float],
    ) -> None:
        excl = rt.exclude_symbols
        sanitized: dict[str, float] = {}
        for sym, raw_val in raw_targets.items():
            if sym in excl:
                continue
            val = float(raw_val)
            if math.isfinite(val) and val != 0.0:
                sanitized[sym] = val

        if not self._paused:
            rt.latest_weights = sanitized
            return

        gated: dict[str, float] = {}
        all_syms = set(rt.latest_weights) | set(sanitized)
        for sym in all_syms:
            prev_w = rt.latest_weights.get(sym, 0.0)
            new_w = sanitized.get(sym, 0.0)
            clamped = _apply_pause_clamp(prev_w, new_w)
            if clamped != 0.0:
                gated[sym] = clamped
        rt.latest_weights = gated

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        """Advance all enabled sleeves causally; roll up coarser sleeves onto UTC boundaries."""
        ts = int(ts_event)
        for rt in self._sleeves:
            if not rt.spec.enabled:
                continue
            s_bars, s_aux = self._filter_bar_inputs(bars, aux, rt.exclude_symbols)
            if rt.rollup is None:
                rt.spec.model.on_bar(ts, s_bars, s_aux)
                continue

            rolled = rt.rollup.ingest(ts, s_bars, s_aux)
            if rolled is None:
                continue
            closed_bars, closed_aux = rolled
            bars_proxy = MappingProxyType(closed_bars)
            aux_proxy = MappingProxyType(
                {sym: MappingProxyType(vals) for sym, vals in closed_aux.items()}
            )
            if rt.history_window > 0:
                for sym, snap in closed_bars.items():
                    dq = rt.bar_history.get(sym)
                    if dq is None:
                        dq = deque(maxlen=rt.history_window)
                        rt.bar_history[sym] = dq
                    dq.append(
                        BarHistoryEntry(
                            ts_event=ts,
                            bar=snap,
                            aux=aux_proxy.get(sym, _EMPTY_FLOAT_MAP),
                        )
                    )
            rt.spec.model.on_bar(ts, bars_proxy, aux_proxy)
            rt.pending_boundary_ts = ts
            rt.pending_bars = closed_bars
            rt.pending_aux = closed_aux
            rt.needs_rebalance = True

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        """Evaluate due sleeves, apply pause/caps/netting/leverage, and return target weights."""
        ts = int(ctx.ts_event)
        for rt in self._sleeves:
            if not rt.spec.enabled:
                continue
            if rt.rollup is None:
                base_ctx = self._build_base_sleeve_context(rt, ctx)
                raw_w = rt.spec.model.target_weights(base_ctx)
                self._update_sleeve_weights(rt, raw_w)
            elif rt.needs_rebalance and rt.pending_boundary_ts == ts:
                coarser_ctx = self._build_coarser_sleeve_context(rt, ctx)
                raw_w = rt.spec.model.target_weights(coarser_ctx)
                self._update_sleeve_weights(rt, raw_w)
                rt.needs_rebalance = False

        long_by_sym: dict[str, float] = {}
        short_by_sym: dict[str, float] = {}
        active_syms: set[str] = set()

        for rt in self._sleeves:
            if not rt.spec.enabled or rt.spec.weight_scale == 0.0:
                continue
            scale = rt.spec.weight_scale
            for sym, raw_w in rt.latest_weights.items():
                if not ctx.active_mask.get(sym, True):
                    continue
                scaled = raw_w * scale
                if not math.isfinite(scaled) or scaled == 0.0:
                    continue
                active_syms.add(sym)
                if scaled > 0.0:
                    long_by_sym[sym] = long_by_sym.get(sym, 0.0) + scaled
                else:
                    short_by_sym[sym] = short_by_sym.get(sym, 0.0) + scaled

        net_weights: dict[str, float] = {}
        max_long = self._max_long_weight_per_symbol
        max_short = self._max_short_weight_per_symbol

        for sym in active_syms:
            l_w = long_by_sym.get(sym, 0.0)
            s_w = short_by_sym.get(sym, 0.0)
            if self._cap_mode == "sleeve_gross":
                if max_long is not None and l_w > max_long:
                    l_w = max_long
                if max_short is not None and -s_w > max_short:
                    s_w = -max_short
                net_w = l_w + s_w
            else:
                net_w = l_w + s_w
                if max_long is not None and net_w > max_long:
                    net_w = max_long
                if max_short is not None and net_w < -max_short:
                    net_w = -max_short
            if net_w != 0.0:
                net_weights[sym] = net_w

        if self._max_gross_leverage is not None and net_weights:
            gross = sum(abs(w) for w in net_weights.values())
            if gross > self._max_gross_leverage:
                if self._max_gross_leverage == 0.0:
                    net_weights.clear()
                else:
                    lev_scale = self._max_gross_leverage / gross
                    net_weights = {sym: w * lev_scale for sym, w in net_weights.items()}

        return net_weights

    def save_state(self) -> dict[str, Any]:
        """Serialize composite pause state, all sleeves, rollups, and cached sleeve weights."""
        return {
            "paused": self._paused,
            "sleeves": {rt.spec.name: rt.save_state() for rt in self._sleeves},
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore composite state, sleeve models, rollups, and cached sleeve weights."""
        self.reset()
        self._paused = bool(state.get("paused", False))
        raw_sleeves = state.get("sleeves")
        if isinstance(raw_sleeves, Mapping):
            for rt in self._sleeves:
                raw_rt = raw_sleeves.get(rt.spec.name)
                if isinstance(raw_rt, Mapping):
                    rt.load_state(raw_rt)

    def reset(self) -> None:
        """Reset pause gate, all sleeve models, rollups, rolling histories, and cached weights."""
        self._paused = False
        for rt in self._sleeves:
            rt.reset()


__all__ = [
    "BarHistoryEntry",
    "BarSnapshot",
    "CapModeLiteral",
    "CausalBarRollup",
    "CompositePortfolioModel",
    "PortfolioContext",
    "PortfolioModel",
    "SleeveSpec",
    "model_exclude_symbols",
    "model_history_window",
    "model_required_streams",
    "model_warmup_bars",
]
