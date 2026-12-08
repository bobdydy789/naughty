"""Strictly-causal multi-asset ``PortfolioModel`` protocol, rollups, and sleeve composition."""

import logging
import math
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite as _isfinite
from typing import Any, Final, Literal, Protocol, runtime_checkable

from naughty.expr import InvalidExprError, parse_timeframe_ns, validate_symbol
from naughty.expr.validation import (
    require_bool_flag,
    require_finite_number,
    require_int_ge,
    require_positive_finite_float,
)
from naughty.streams import AUX_RESAMPLE_AGG

logger = logging.getLogger(__name__)

type CapModeLiteral = Literal["sleeve_gross", "net"]

_EMPTY_FLOAT_MAP: Final[frozendict[str, float]] = frozendict()
_EMPTY_AUX_MAP: Final[frozendict[str, frozendict[str, float]]] = frozendict()
_EMPTY_BAR_MAP: Final[frozendict[str, BarSnapshot]] = frozendict()
_EMPTY_HISTORY_MAP: Final[frozendict[str, tuple[BarHistoryEntry, ...]]] = frozendict()
_VALID_CAP_MODES: Final[frozenset[str]] = frozenset({"sleeve_gross", "net"})
_DAY_NS: Final[int] = 86_400_000_000_000


def _encode_opt_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _decode_opt_float(raw: Any, default: float) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, int | float):
        val = float(raw)
        return val if math.isfinite(val) else default
    return default


def _encode_finite_float_map(mapping: Mapping[str, float]) -> dict[str, float]:
    return {k: float(v) for k, v in mapping.items() if math.isfinite(v)}


def _decode_finite_float_map(raw: Any, *, drop_zero: bool = False) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool):
            fv = float(v)
            if math.isfinite(fv) and (not drop_zero or fv != 0.0):
                out[k] = fv
    return out


def _decode_opt_int(raw: Any) -> int | None:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def _validate_non_neg_float(value: Any, name: str) -> float:
    fval = float(require_finite_number(value, name))
    if fval < 0.0:
        raise InvalidExprError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def _validate_opt_non_neg_float(value: Any, name: str) -> float | None:
    return None if value is None else _validate_non_neg_float(value, name)


def _freeze_aux(
    aux: Mapping[str, Mapping[str, float]],
) -> frozendict[str, frozendict[str, float]]:
    if not aux:
        return _EMPTY_AUX_MAP
    return frozendict({sym: frozendict(vals) for sym, vals in aux.items()})


def _validate_symbol_collection(raw: Any, label: str) -> frozenset[str]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Collection):
        raise InvalidExprError(
            f"{label} must be a collection of symbol strings, got {type(raw).__name__!r}."
        )
    return frozenset(validate_symbol(sym) for sym in raw)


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
        return 0.0 if raw_w <= 0.0 else min(prev_w, raw_w)
    if prev_w < 0.0:
        return 0.0 if raw_w >= 0.0 else max(prev_w, raw_w)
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


def _model_non_neg_int(model: PortfolioModel, attr: str) -> int:
    raw = getattr(model, attr, 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise InvalidExprError(
            f"PortfolioModel.{attr} must be a non-negative integer, got {raw!r}."
        )
    return raw


def model_exclude_symbols(model: PortfolioModel) -> frozenset[str]:
    """Validate and extract optional ``exclude_symbols`` metadata from ``model``."""
    raw = getattr(model, "exclude_symbols", frozenset())
    return (
        frozenset()
        if raw is None
        else _validate_symbol_collection(raw, "PortfolioModel.exclude_symbols")
    )


def model_warmup_bars(model: PortfolioModel) -> int:
    """Validate and extract optional ``warmup_bars`` metadata from ``model``."""
    return _model_non_neg_int(model, "warmup_bars")


def model_history_window(model: PortfolioModel) -> int:
    """Validate and extract optional ``history_window`` metadata from ``model``."""
    return _model_non_neg_int(model, "history_window")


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
        c = snap.close
        if not (_isfinite(c) and c > 0.0):
            return
        if not snap.is_ffilled:
            if not self.has_fresh:
                o = snap.open
                h = snap.high
                lo = snap.low
                self.open = o if _isfinite(o) else c
                self.high = h if _isfinite(h) else c
                self.low = lo if _isfinite(lo) else c
                self.has_fresh = True
            else:
                h = snap.high
                lo = snap.low
                if _isfinite(h) and h > self.high:
                    self.high = h
                if _isfinite(lo) and lo < self.low:
                    self.low = lo
            self.close = c
            v = snap.volume
            if _isfinite(v) and v > 0.0:
                self.volume += v
        elif not self.has_fresh:
            self.open = c
            self.high = c
            self.low = c
            self.close = c

    def update_aux(self, sym_aux: Mapping[str, float], sum_streams: frozenset[str]) -> None:
        sum_aux = self.sum_aux
        last_aux = self.last_aux
        for name, raw_val in sym_aux.items():
            val = raw_val if type(raw_val) is float else float(raw_val)
            if not _isfinite(val):
                continue
            if name in sum_streams:
                sum_aux[name] = sum_aux.get(name, 0.0) + val
            else:
                last_aux[name] = val

    def to_snapshot_and_aux(self) -> tuple[BarSnapshot | None, dict[str, float]]:
        c = self.close
        if not (_isfinite(c) and c > 0.0):
            return None, {}
        o = self.open
        h = self.high
        lo = self.low
        snap = BarSnapshot(
            open=o if _isfinite(o) else c,
            high=h if _isfinite(h) else c,
            low=lo if _isfinite(lo) else c,
            close=c,
            volume=self.volume,
            is_ffilled=not self.has_fresh,
        )
        if not self.last_aux and not self.sum_aux:
            return snap, {}
        aux_out: dict[str, float] = dict(self.last_aux)
        if self.sum_aux:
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
            "sum_aux": _encode_finite_float_map(self.sum_aux),
            "last_aux": _encode_finite_float_map(self.last_aux),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> _BucketAccumulator:
        return cls(
            bucket_id=int(raw.get("bucket_id", -1)),
            open=_decode_opt_float(raw.get("open"), math.nan),
            high=_decode_opt_float(raw.get("high"), -math.inf),
            low=_decode_opt_float(raw.get("low"), math.inf),
            close=_decode_opt_float(raw.get("close"), math.nan),
            volume=_decode_opt_float(raw.get("volume"), 0.0),
            has_fresh=bool(raw.get("has_fresh", False)),
            sum_aux=_decode_finite_float_map(raw.get("sum_aux")),
            last_aux=_decode_finite_float_map(raw.get("last_aux")),
        )


class CausalBarRollup:
    """Strictly causal online sub-timeframe to coarser-timeframe bar & aux stream aggregator.

    Accumulates closed sub-bars in UTC half-open/right-closed buckets
    ``(bucket_end_ns - target_tf_ns, bucket_end_ns]`` where ``bucket_id = (ts - 1) // tf_ns``
    and ``bucket_end_ns = (bucket_id + 1) * tf_ns``.

    Causal flush & timestamp semantics:
    - **Normal boundary close**: When a sub-bar arrives at ``ts_event % target_tf_ns == 0``,
      it is folded into its bucket and that bucket closes immediately with
      ``last_flushed_ts = ts_event``.
    - **Gap-flush across skipped boundaries**: When a sparse sub-bar stream skips an exact
      boundary tick (e.g. ``19:59:55 -> 20:00:05``), the incoming ``bucket_id`` strictly
      exceeds the active unflushed bucket. The prior bucket is causally flushed *before* the
      new sub-bar is folded into the newer bucket, preserving all symbols from the prior
      bucket with zero lookahead and setting ``last_flushed_ts = (prev_bucket_id + 1) * tf_ns``
      (the true UTC close timestamp of the flushed bucket, e.g. ``20:00:00``).
    - **Multi-bucket boundary jumps**: Use :meth:`ingest_all` to receive every closed
      ``(bucket_end_ts, closed_bars, closed_aux)`` tuple in chronological order (e.g. when a
      gap jumps directly from an unflushed bucket onto a later exact boundary such as
      ``19:59:55 -> 21:00:00``), or :meth:`flush_pending` to flush any bucket whose UTC close
      is ``<= before_ts`` without ingesting a new sub-bar.
    - **Duplicate / late protection**: Any sub-bar with ``ts_event <= last_flushed_ts`` (or
      belonging to a bucket strictly older than the active bucket) is ignored.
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

        require_bool_flag(sum_funding, "sum_funding")
        self._sum_funding: bool = sum_funding

        custom_sum = _validate_stream_names(sum_streams, "CausalBarRollup.sum_streams")
        effective_sum: set[str] = {name for name, agg in AUX_RESAMPLE_AGG.items() if agg == "sum"}
        if sum_funding:
            effective_sum.add("funding")
        effective_sum.update(custom_sum)
        self._sum_streams: frozenset[str] = frozenset(effective_sum)

        self._accumulators: dict[str, _BucketAccumulator] = {}
        self._active_bucket_id: int | None = None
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

    @property
    def last_flushed_ts(self) -> int | None:
        """Exact UTC close timestamp (ns) of the most recently flushed target bucket."""
        return self._last_flushed_ts

    def _flush_bucket(
        self,
        bucket_id: int,
    ) -> tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]] | None:
        bucket_end_ts = (bucket_id + 1) * self._target_tf_ns
        self._last_flushed_ts = bucket_end_ts
        self._active_bucket_id = None
        closed_bars: dict[str, BarSnapshot] = {}
        closed_aux: dict[str, dict[str, float]] = {}
        for sym, acc in self._accumulators.items():
            if acc.bucket_id != bucket_id:
                if 0 <= acc.bucket_id < bucket_id:
                    acc.bucket_id = -1
                continue
            rolled_snap, rolled_aux = acc.to_snapshot_and_aux()
            acc.bucket_id = -1
            if rolled_snap is not None:
                closed_bars[sym] = rolled_snap
                if rolled_aux:
                    closed_aux[sym] = rolled_aux
        if not closed_bars:
            return None
        return bucket_end_ts, closed_bars, closed_aux

    def flush_pending(
        self,
        before_ts: int,
    ) -> tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]] | None:
        """Causally flush an accumulated target bucket if its UTC close is ``<= before_ts``."""
        active_bid = self._active_bucket_id
        if active_bid is None:
            return None
        ts = before_ts if type(before_ts) is int else int(before_ts)
        pending_end_ts = (active_bid + 1) * self._target_tf_ns
        if ts < pending_end_ts:
            return None
        return self._flush_bucket(active_bid)

    def ingest_all(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]] = _EMPTY_AUX_MAP,
    ) -> list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]]:
        """Ingest one sub-bar close and return all closed ``(bucket_end_ts, bars, aux)`` tuples.

        Returns 0 items mid-bucket, 1 item on a normal boundary close or a gap-flush past a
        skipped boundary, or 2 items in chronological order when a gap jumps directly from an
        unflushed earlier bucket onto a later exact boundary tick.
        """
        ts = ts_event if type(ts_event) is int else int(ts_event)
        last_flushed = self._last_flushed_ts
        if last_flushed is not None and ts <= last_flushed:
            return []

        tf_ns = self._target_tf_ns
        bucket_id = (ts - 1) // tf_ns
        emitted: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []

        active_bid = self._active_bucket_id
        if active_bid is not None:
            if bucket_id < active_bid:
                return []
            if bucket_id > active_bid:
                flushed_prev = self._flush_bucket(active_bid)
                if flushed_prev is not None:
                    emitted.append(flushed_prev)

        accs = self._accumulators
        sum_streams = self._sum_streams
        has_aux = bool(aux)
        matched_aux = 0

        for sym, snap in bars.items():
            acc = accs.get(sym)
            if acc is None:
                acc = _BucketAccumulator(bucket_id=bucket_id)
                accs[sym] = acc
            elif acc.bucket_id != bucket_id:
                acc.reset_for_bucket(bucket_id)

            acc.update_bar(snap)

            if has_aux:
                sym_aux = aux.get(sym)
                if sym_aux is not None:
                    matched_aux += 1
                    if sym_aux:
                        acc.update_aux(sym_aux, sum_streams)

        if has_aux and matched_aux < len(aux):
            for sym, sym_aux in aux.items():
                if sym in bars or not sym_aux:
                    continue
                acc = accs.get(sym)
                if acc is not None and acc.bucket_id == bucket_id:
                    acc.update_aux(sym_aux, sum_streams)

        if bars:
            self._active_bucket_id = bucket_id

        if (ts % tf_ns) == 0:
            flushed_cur = self._flush_bucket(bucket_id)
            if flushed_cur is not None:
                emitted.append(flushed_cur)

        return emitted

    def ingest(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]] = _EMPTY_AUX_MAP,
    ) -> tuple[dict[str, BarSnapshot], dict[str, dict[str, float]]] | None:
        """Ingest one sub-bar close; emit ``(closed_bars, closed_aux)`` on boundary or gap-flush.

        Backwards-compatible single-bucket wrapper around :meth:`ingest_all`. When a gap skips
        a boundary (e.g. ``19:59:55 -> 20:00:05``), the completed prior bucket is emitted
        causally while the new sub-bar initializes the next bucket (use :attr:`last_flushed_ts`
        to inspect the exact UTC close timestamp of the emitted bucket).
        """
        emitted = self.ingest_all(ts_event, bars, aux)
        if not emitted:
            return None
        _, closed_bars, closed_aux = emitted[-1]
        return closed_bars, closed_aux

    def save_state(self) -> dict[str, Any]:
        """Serialize partial bucket accumulators and last flushed timestamp (strict JSON-safe)."""
        return {
            "target_timeframe": self._target_timeframe,
            "last_flushed_ts": self._last_flushed_ts,
            "accumulators": {
                sym: acc.to_dict() for sym, acc in self._accumulators.items() if acc.bucket_id >= 0
            },
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore partial bucket accumulators from ``save_state()``."""
        self.reset()
        self._last_flushed_ts = _decode_opt_int(state.get("last_flushed_ts"))
        raw_accs = state.get("accumulators")
        if isinstance(raw_accs, Mapping):
            self.merge_accumulators(raw_accs)

    def merge_accumulators(self, raw_accs: Mapping[Any, Any]) -> None:
        """Merge serialized partial bucket accumulators for symbols not already present."""
        max_bid = self._active_bucket_id
        for sym, raw_acc in raw_accs.items():
            if (
                isinstance(sym, str)
                and sym not in self._accumulators
                and isinstance(raw_acc, Mapping)
            ):
                acc = _BucketAccumulator.from_dict(raw_acc)
                self._accumulators[sym] = acc
                if acc.bucket_id >= 0 and (max_bid is None or acc.bucket_id > max_bid):
                    max_bid = acc.bucket_id
        self._active_bucket_id = max_bid

    def reset(self) -> None:
        """Clear all partial bucket accumulators and flush history."""
        self._accumulators.clear()
        self._active_bucket_id = None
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
        require_bool_flag(self.enabled, "SleeveSpec.enabled")


@runtime_checkable
class SleeveAllocator(Protocol):
    """Strictly-causal dynamic sleeve scale allocator for ``CompositePortfolioModel``."""

    def update_step(
        self,
        ts_event: int,
        sleeve_returns: Mapping[str, float],
        *,
        sleeve_weights: Mapping[str, Mapping[str, float]] = ...,
    ) -> None: ...

    def sleeve_scales(
        self,
        ts_event: int,
        sleeve_names: Sequence[str],
        base_scales: Mapping[str, float],
    ) -> Mapping[str, float]: ...

    def save_state(self) -> dict[str, Any]: ...

    def load_state(self, state: Mapping[str, Any]) -> None: ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class EwmaVolTargetConfig:
    """Immutable configuration for reactive EWMA covariance vol-targeting sleeve allocation."""

    target_vol: float = 0.15
    sleeve_mix: Mapping[str, float] = field(default_factory=lambda: _EMPTY_FLOAT_MAP)
    fast_halflife_days: float = 10.0
    slow_halflife_days: float = 40.0
    winsor_sigma: float | None = 3.0
    min_days: int = 5
    annualization_days: float = 365.0
    min_scale: float = 0.0
    max_scale: float = 3.0
    max_total_scale: float | None = None
    min_vol_floor: float = 1e-4

    def __post_init__(self) -> None:
        tv = require_positive_finite_float(self.target_vol, "EwmaVolTargetConfig.target_vol")
        f_hl = require_positive_finite_float(
            self.fast_halflife_days, "EwmaVolTargetConfig.fast_halflife_days"
        )
        s_hl = require_positive_finite_float(
            self.slow_halflife_days, "EwmaVolTargetConfig.slow_halflife_days"
        )
        if s_hl < f_hl:
            raise InvalidExprError(
                f"EwmaVolTargetConfig.slow_halflife_days ({s_hl}) must be >= "
                f"fast_halflife_days ({f_hl})."
            )
        ws = (
            None
            if self.winsor_sigma is None
            else require_positive_finite_float(
                self.winsor_sigma, "EwmaVolTargetConfig.winsor_sigma"
            )
        )
        md = require_int_ge(self.min_days, "EwmaVolTargetConfig.min_days", 1)
        ann = require_positive_finite_float(
            self.annualization_days, "EwmaVolTargetConfig.annualization_days"
        )
        min_s = _validate_non_neg_float(self.min_scale, "EwmaVolTargetConfig.min_scale")
        max_s = require_positive_finite_float(self.max_scale, "EwmaVolTargetConfig.max_scale")
        if max_s < min_s:
            raise InvalidExprError(
                f"EwmaVolTargetConfig.max_scale ({max_s}) must be >= min_scale ({min_s})."
            )
        max_tot = (
            None
            if self.max_total_scale is None
            else require_positive_finite_float(
                self.max_total_scale, "EwmaVolTargetConfig.max_total_scale"
            )
        )
        v_floor = require_positive_finite_float(
            self.min_vol_floor, "EwmaVolTargetConfig.min_vol_floor"
        )

        if not isinstance(self.sleeve_mix, Mapping):
            raise InvalidExprError(
                "EwmaVolTargetConfig.sleeve_mix must be a Mapping[str, float], "
                f"got {type(self.sleeve_mix).__name__!r}."
            )
        cleaned_mix: dict[str, float] = {}
        for name, raw_w in self.sleeve_mix.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise InvalidExprError(
                    f"EwmaVolTargetConfig.sleeve_mix key must be a non-empty trimmed string, "
                    f"got {name!r}."
                )
            cleaned_mix[name] = _validate_non_neg_float(
                raw_w, f"EwmaVolTargetConfig.sleeve_mix[{name!r}]"
            )
        if cleaned_mix and sum(cleaned_mix.values()) <= 0.0:
            raise InvalidExprError(
                "EwmaVolTargetConfig.sleeve_mix must have at least one positive weight."
            )

        object.__setattr__(self, "target_vol", tv)
        object.__setattr__(
            self, "sleeve_mix", frozendict(cleaned_mix) if cleaned_mix else _EMPTY_FLOAT_MAP
        )
        object.__setattr__(self, "fast_halflife_days", f_hl)
        object.__setattr__(self, "slow_halflife_days", s_hl)
        object.__setattr__(self, "winsor_sigma", ws)
        object.__setattr__(self, "min_days", md)
        object.__setattr__(self, "annualization_days", ann)
        object.__setattr__(self, "min_scale", min_s)
        object.__setattr__(self, "max_scale", max_s)
        object.__setattr__(self, "max_total_scale", max_tot)
        object.__setattr__(self, "min_vol_floor", v_floor)


class EwmaVolTargetAllocator:
    """Strictly-causal reactive EWMA covariance vol-targeting sleeve allocator.

    Aggregates intraday sleeve returns into completed UTC days ``(day_end - 1d, day_end]``,
    winsorizes each completed daily return at ``±winsor_sigma`` times the prior reactive
    daily volatility, updates bias-corrected fast and slow EWMA second moments, and combines
    ``max(ewma_fast, ewma_slow)`` per-sleeve volatility with ``ewma_slow`` inter-sleeve
    correlations to target ``target_vol`` under the ``sleeve_mix`` risk budget.
    """

    def __init__(
        self,
        config: EwmaVolTargetConfig | None = None,
        *,
        target_vol: float = 0.15,
        sleeve_mix: Mapping[str, float] = _EMPTY_FLOAT_MAP,
        fast_halflife_days: float = 10.0,
        slow_halflife_days: float = 40.0,
        winsor_sigma: float | None = 3.0,
        min_days: int = 5,
        annualization_days: float = 365.0,
        min_scale: float = 0.0,
        max_scale: float = 3.0,
        max_total_scale: float | None = None,
        min_vol_floor: float = 1e-4,
    ) -> None:
        if config is not None:
            if not isinstance(config, EwmaVolTargetConfig):
                raise InvalidExprError(
                    "EwmaVolTargetAllocator config must be an EwmaVolTargetConfig, "
                    f"got {type(config).__name__!r}."
                )
            cfg = config
        else:
            cfg = EwmaVolTargetConfig(
                target_vol=target_vol,
                sleeve_mix=sleeve_mix,
                fast_halflife_days=fast_halflife_days,
                slow_halflife_days=slow_halflife_days,
                winsor_sigma=winsor_sigma,
                min_days=min_days,
                annualization_days=annualization_days,
                min_scale=min_scale,
                max_scale=max_scale,
                max_total_scale=max_total_scale,
                min_vol_floor=min_vol_floor,
            )
        self._config: EwmaVolTargetConfig = cfg
        self._alpha_fast: float = 1.0 - math.pow(2.0, -1.0 / cfg.fast_halflife_days)
        self._alpha_slow: float = 1.0 - math.pow(2.0, -1.0 / cfg.slow_halflife_days)
        self._ann_sqrt: float = math.sqrt(cfg.annualization_days)
        self._daily_vol_floor: float = cfg.min_vol_floor / self._ann_sqrt

        self._completed_days: int = 0
        self._last_ts: int | None = None
        self._cur_day_id: int | None = None
        self._cur_day_gross: dict[str, float] = {}
        self._w_fast: float = 0.0
        self._w_slow: float = 0.0
        self._s_fast: dict[str, float] = {}
        self._s_slow: dict[str, dict[str, float]] = {}
        self._tracked_sleeves: list[str] = []

    @property
    def config(self) -> EwmaVolTargetConfig:
        return self._config

    @property
    def completed_days(self) -> int:
        return self._completed_days

    def _ensure_sleeves(self, names: Collection[str]) -> None:
        added = False
        for name in names:
            if name not in self._s_fast:
                self._s_fast[name] = 0.0
                row = self._s_slow.setdefault(name, {})
                for existing in self._tracked_sleeves:
                    row.setdefault(existing, 0.0)
                    self._s_slow.setdefault(existing, {}).setdefault(name, 0.0)
                row.setdefault(name, 0.0)
                self._tracked_sleeves.append(name)
                added = True
        if added:
            self._tracked_sleeves.sort()

    def _prior_daily_vol(self, name: str) -> float:
        vf = (self._s_fast.get(name, 0.0) / self._w_fast) if self._w_fast > 0.0 else 0.0
        vs = (
            (self._s_slow.get(name, {}).get(name, 0.0) / self._w_slow)
            if self._w_slow > 0.0
            else 0.0
        )
        return math.sqrt(max(vf, vs, 0.0))

    def _finalize_day(self) -> None:
        if self._cur_day_id is None:
            return
        sleeves = self._tracked_sleeves
        ws = self._config.winsor_sigma
        can_winsor = self._completed_days >= 1 and ws is not None

        r_win: dict[str, float] = {}
        for s in sleeves:
            raw_r = self._cur_day_gross.get(s, 1.0) - 1.0
            if not _isfinite(raw_r):
                raw_r = 0.0
            if can_winsor:
                assert ws is not None
                p_vol = self._prior_daily_vol(s)
                if p_vol > 1e-12:
                    lim = ws * p_vol
                    raw_r = max(-lim, min(lim, raw_r))
            r_win[s] = raw_r

        af = self._alpha_fast
        bf = 1.0 - af
        as_ = self._alpha_slow
        bs = 1.0 - as_
        self._w_fast = bf * self._w_fast + af
        self._w_slow = bs * self._w_slow + as_

        for s in sleeves:
            rs = r_win[s]
            self._s_fast[s] = bf * self._s_fast.get(s, 0.0) + af * (rs * rs)
            row_s = self._s_slow.setdefault(s, {})
            for t in sleeves:
                rt = r_win[t]
                row_s[t] = bs * row_s.get(t, 0.0) + as_ * (rs * rt)

        self._completed_days += 1
        self._cur_day_id = None
        self._cur_day_gross.clear()

    def update_step(
        self,
        ts_event: int,
        sleeve_returns: Mapping[str, float],
        *,
        sleeve_weights: Mapping[str, Mapping[str, float]] = _EMPTY_AUX_MAP,
    ) -> None:
        """Ingest one strictly-causal bar return vector; update EWMA on completed UTC days."""
        del sleeve_weights
        ts = ts_event if type(ts_event) is int else int(ts_event)
        if self._last_ts is not None and ts <= self._last_ts:
            return

        day_id = (ts - 1) // _DAY_NS
        if self._cur_day_id is not None and day_id > self._cur_day_id:
            self._finalize_day()

        if sleeve_returns:
            self._ensure_sleeves(sleeve_returns.keys())

        self._cur_day_id = day_id
        for s, raw_r in sleeve_returns.items():
            r = raw_r if type(raw_r) is float else float(raw_r)
            if _isfinite(r):
                prev_g = self._cur_day_gross.get(s, 1.0)
                self._cur_day_gross[s] = prev_g * max(1e-9, 1.0 + r)

        self._last_ts = ts
        if (ts % _DAY_NS) == 0:
            self._finalize_day()

    def annualized_vols(self) -> dict[str, float]:
        """Return reactive annualized per-sleeve volatilities ``max(fast, slow, floor)``."""
        if self._completed_days == 0 or self._w_fast <= 0.0 or self._w_slow <= 0.0:
            return {}
        out: dict[str, float] = {}
        for s in self._tracked_sleeves:
            d_vol = max(self._prior_daily_vol(s), self._daily_vol_floor)
            out[s] = d_vol * self._ann_sqrt
        return out

    def correlation_matrix(self) -> dict[str, dict[str, float]]:
        """Return slow EWMA inter-sleeve correlation matrix from completed UTC days."""
        if self._completed_days == 0 or self._w_slow <= 0.0:
            return {}
        sleeves = self._tracked_sleeves
        stds = {
            s: math.sqrt(max(0.0, self._s_slow.get(s, {}).get(s, 0.0) / self._w_slow))
            for s in sleeves
        }
        out: dict[str, dict[str, float]] = {}
        for s in sleeves:
            row_out: dict[str, float] = {}
            s_std = stds[s]
            row_s = self._s_slow.get(s, {})
            for t in sleeves:
                if s == t:
                    row_out[t] = 1.0
                else:
                    denom = s_std * stds[t]
                    if denom > 0.0:
                        cov = row_s.get(t, 0.0) / self._w_slow
                        row_out[t] = max(-1.0, min(1.0, cov / denom))
                    else:
                        row_out[t] = 0.0
            out[s] = row_out
        return out

    def sleeve_scales(
        self,
        ts_event: int,
        sleeve_names: Sequence[str],
        base_scales: Mapping[str, float],
    ) -> Mapping[str, float]:
        """Return vol-targeted sleeve multipliers using prior completed UTC days only."""
        del ts_event
        cfg = self._config
        if self._completed_days < cfg.min_days or self._w_fast <= 0.0 or self._w_slow <= 0.0:
            return {name: float(base_scales.get(name, 1.0)) for name in sleeve_names}

        eligible = [name for name in sleeve_names if float(base_scales.get(name, 1.0)) > 0.0]
        if not eligible:
            return dict.fromkeys(sleeve_names, 0.0)

        mix = cfg.sleeve_mix
        raw_budgets = (
            {name: float(mix.get(name, 0.0)) for name in eligible}
            if mix
            else dict.fromkeys(eligible, 1.0)
        )
        budget_sum = sum(raw_budgets.values())
        if budget_sum <= 0.0:
            return dict.fromkeys(sleeve_names, 0.0)

        active_names = [name for name in eligible if raw_budgets[name] > 0.0]
        budgets = [raw_budgets[name] / budget_sum for name in active_names]
        n_act = len(active_names)

        ann_vols: list[float] = []
        slow_stds: list[float] = []
        for name in active_names:
            d_vol = max(self._prior_daily_vol(name), self._daily_vol_floor)
            ann_vols.append(d_vol * self._ann_sqrt)
            vs = max(0.0, self._s_slow.get(name, {}).get(name, 0.0) / self._w_slow)
            slow_stds.append(math.sqrt(vs))

        port_var = 0.0
        for i in range(n_act):
            mi = budgets[i]
            port_var += mi * mi
            row_i = self._s_slow.get(active_names[i], {})
            std_i = slow_stds[i]
            for j in range(i + 1, n_act):
                denom = std_i * slow_stds[j]
                if denom > 0.0:
                    cov_ij = row_i.get(active_names[j], 0.0) / self._w_slow
                    rho = max(-1.0, min(1.0, cov_ij / denom))
                else:
                    rho = 0.0
                port_var += 2.0 * mi * budgets[j] * rho

        port_unit_vol = max(math.sqrt(max(0.0, port_var)), 1e-6)
        div_mult = cfg.target_vol / port_unit_vol

        out: dict[str, float] = dict.fromkeys(sleeve_names, 0.0)
        for i, name in enumerate(active_names):
            raw_scale = div_mult * (budgets[i] / ann_vols[i])
            if not _isfinite(raw_scale):
                raw_scale = cfg.min_scale
            out[name] = max(cfg.min_scale, min(cfg.max_scale, raw_scale))

        if cfg.max_total_scale is not None:
            tot = sum(out.values())
            if tot > cfg.max_total_scale and tot > 0.0:
                shrink = cfg.max_total_scale / tot
                out = {name: val * shrink for name, val in out.items()}
        return out

    def save_state(self) -> dict[str, Any]:
        """Serialize allocator EWMA covariance and partial UTC-day state (strict JSON-safe)."""
        return {
            "version": 1,
            "completed_days": self._completed_days,
            "last_ts": self._last_ts,
            "cur_day_id": self._cur_day_id,
            "cur_day_gross": _encode_finite_float_map(self._cur_day_gross),
            "w_fast": float(self._w_fast) if _isfinite(self._w_fast) else 0.0,
            "w_slow": float(self._w_slow) if _isfinite(self._w_slow) else 0.0,
            "s_fast": _encode_finite_float_map(self._s_fast),
            "s_slow": {
                s: _encode_finite_float_map(self._s_slow.get(s, {})) for s in self._tracked_sleeves
            },
            "sleeves": list(self._tracked_sleeves),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore allocator EWMA covariance and partial UTC-day state from ``save_state()``."""
        self.reset()
        cd = _decode_opt_int(state.get("completed_days"))
        self._completed_days = max(0, cd) if cd is not None else 0
        self._last_ts = _decode_opt_int(state.get("last_ts"))
        self._cur_day_id = _decode_opt_int(state.get("cur_day_id"))
        self._cur_day_gross.update(_decode_finite_float_map(state.get("cur_day_gross")))
        self._w_fast = max(0.0, _decode_opt_float(state.get("w_fast"), 0.0))
        self._w_slow = max(0.0, _decode_opt_float(state.get("w_slow"), 0.0))

        raw_sleeves = state.get("sleeves")
        names: set[str] = set()
        if isinstance(raw_sleeves, list):
            names.update(s for s in raw_sleeves if isinstance(s, str) and s)
        raw_sf = _decode_finite_float_map(state.get("s_fast"))
        names.update(raw_sf.keys())
        raw_ss = state.get("s_slow")
        if isinstance(raw_ss, Mapping):
            names.update(k for k in raw_ss if isinstance(k, str) and k)

        if names:
            self._ensure_sleeves(names)
            for s, v in raw_sf.items():
                self._s_fast[s] = max(0.0, v)
            if isinstance(raw_ss, Mapping):
                for s, row_raw in raw_ss.items():
                    if isinstance(s, str) and s in self._s_slow and isinstance(row_raw, Mapping):
                        decoded_row = _decode_finite_float_map(row_raw)
                        for t, v in decoded_row.items():
                            if t in self._s_fast:
                                self._s_slow[s][t] = v

    def reset(self) -> None:
        """Reset all EWMA covariance statistics and intraday accumulators."""
        self._completed_days = 0
        self._last_ts = None
        self._cur_day_id = None
        self._cur_day_gross.clear()
        self._w_fast = 0.0
        self._w_slow = 0.0
        self._s_fast.clear()
        self._s_slow.clear()
        self._tracked_sleeves.clear()


@dataclass(slots=True)
class _SleeveRuntime:
    """Mutable per-sleeve runtime state owned by ``CompositePortfolioModel``."""

    spec: SleeveSpec
    exclude_symbols: frozenset[str]
    history_window: int
    rollup: CausalBarRollup | None
    latest_weights: dict[str, float] = field(default_factory=dict)
    pending_boundary_ts: int | None = None
    needs_rebalance: bool = False
    pending_bars: dict[str, BarSnapshot] = field(default_factory=dict)
    pending_aux: dict[str, dict[str, float]] = field(default_factory=dict)
    bar_history: dict[str, deque[BarHistoryEntry]] = field(default_factory=dict)

    def reset(self, *, reset_rollup: bool = True) -> None:
        self.spec.model.reset()
        self.latest_weights.clear()
        if reset_rollup and self.rollup is not None:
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
                        "aux": _encode_finite_float_map(entry.aux),
                    }
                    for entry in entries
                ]
        rollup_state = self.rollup.save_state() if self.rollup is not None else None
        if rollup_state is not None and self.exclude_symbols:
            rollup_state["accumulators"] = {
                sym: acc_d
                for sym, acc_d in rollup_state["accumulators"].items()
                if sym not in self.exclude_symbols
            }
        return {
            "model": self.spec.model.save_state(),
            "latest_weights": _encode_finite_float_map(self.latest_weights),
            "rollup": rollup_state,
            "pending_boundary_ts": self.pending_boundary_ts,
            "needs_rebalance": self.needs_rebalance,
            "pending_bars": {
                sym: _serialize_bar_snapshot(snap) for sym, snap in self.pending_bars.items()
            },
            "pending_aux": {
                sym: _encode_finite_float_map(vals) for sym, vals in self.pending_aux.items()
            },
            "bar_history": hist_out,
        }

    def load_state(self, raw: Mapping[str, Any], *, load_rollup: bool = True) -> None:
        self.reset(reset_rollup=load_rollup)
        model_state = raw.get("model")
        if isinstance(model_state, Mapping):
            self.spec.model.load_state(model_state)
        self.latest_weights.update(
            _decode_finite_float_map(raw.get("latest_weights"), drop_zero=True)
        )
        if load_rollup and self.rollup is not None:
            raw_rollup = raw.get("rollup")
            if isinstance(raw_rollup, Mapping):
                self.rollup.load_state(raw_rollup)
        self.pending_boundary_ts = _decode_opt_int(raw.get("pending_boundary_ts"))
        self.needs_rebalance = bool(raw.get("needs_rebalance", False))
        raw_pbars = raw.get("pending_bars")
        if isinstance(raw_pbars, Mapping):
            for sym, bdict in raw_pbars.items():
                if isinstance(sym, str) and isinstance(bdict, Mapping):
                    self.pending_bars[sym] = _deserialize_bar_snapshot(bdict)
        raw_paux = raw.get("pending_aux")
        if isinstance(raw_paux, Mapping):
            for sym, adict in raw_paux.items():
                if isinstance(sym, str):
                    cleaned = _decode_finite_float_map(adict)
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
                        ts_val = _decode_opt_int(item.get("ts_event"))
                        b_raw = item.get("bar")
                        if ts_val is None or not isinstance(b_raw, Mapping):
                            continue
                        a_clean = _decode_finite_float_map(item.get("aux"))
                        dq.append(
                            BarHistoryEntry(
                                ts_event=ts_val,
                                bar=_deserialize_bar_snapshot(b_raw),
                                aux=frozendict(a_clean) if a_clean else _EMPTY_FLOAT_MAP,
                            )
                        )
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
        allocator: SleeveAllocator | None = None,
    ) -> None:
        if isinstance(sleeves, str | bytes) or not isinstance(sleeves, Sequence) or not sleeves:
            raise InvalidExprError(
                "CompositePortfolioModel requires a non-empty sequence of SleeveSpec."
            )
        if allocator is not None and not isinstance(allocator, SleeveAllocator):
            raise InvalidExprError(
                "CompositePortfolioModel allocator must implement SleeveAllocator, "
                f"got {type(allocator).__name__!r}."
            )
        self._allocator: SleeveAllocator | None = allocator
        self._base_timeframe: str = base_timeframe
        self._base_tf_ns: int = parse_timeframe_ns(base_timeframe)

        self._max_long_weight_per_symbol = _validate_opt_non_neg_float(
            max_long_weight_per_symbol, "max_long_weight_per_symbol"
        )
        self._max_short_weight_per_symbol = _validate_opt_non_neg_float(
            max_short_weight_per_symbol, "max_short_weight_per_symbol"
        )
        self._max_gross_leverage = _validate_opt_non_neg_float(
            max_gross_leverage, "max_gross_leverage"
        )
        if cap_mode not in _VALID_CAP_MODES:
            raise InvalidExprError(f"cap_mode must be 'sleeve_gross' or 'net', got {cap_mode!r}.")
        self._cap_mode: CapModeLiteral = cap_mode

        explicit_exclude = _validate_symbol_collection(exclude_symbols, "exclude_symbols")

        (
            runtimes,
            req_streams,
            enabled_excludes,
            max_warmup,
            max_base_history,
        ) = self._build_sleeve_runtimes(sleeves, base_timeframe=base_timeframe)

        common_sleeve_exclude: frozenset[str] = (
            frozenset.intersection(*enabled_excludes) if enabled_excludes else frozenset()
        )

        self._sleeves: tuple[_SleeveRuntime, ...] = tuple(runtimes)
        self._enabled_sleeves: tuple[_SleeveRuntime, ...] = tuple(
            rt for rt in runtimes if rt.spec.enabled
        )
        self._base_enabled_sleeves: tuple[_SleeveRuntime, ...] = tuple(
            rt for rt in self._enabled_sleeves if rt.rollup is None
        )
        self._rollup_groups = self._build_rollup_groups(self._enabled_sleeves)
        self._active_weight_sleeves: tuple[_SleeveRuntime, ...] = tuple(
            rt for rt in runtimes if rt.spec.enabled and rt.spec.weight_scale != 0.0
        )
        self._enabled_sleeve_names: tuple[str, ...] = tuple(
            rt.spec.name for rt in self._enabled_sleeves
        )
        self._base_sleeve_scales: frozendict[str, float] = frozendict(
            {rt.spec.name: rt.spec.weight_scale for rt in self._enabled_sleeves}
        )
        self._alloc_started: bool = False
        self._alloc_prev_closes: dict[str, float] = {}
        self._alloc_last_ts: int | None = None
        self._latest_effective_scales: dict[str, float] = dict(self._base_sleeve_scales)
        self._cached_effective_scales: dict[str, float] | None = None
        self._paused: bool = False
        self._weights_version: int = 0
        self._cached_weights_version: int = -1
        self._cached_active_mask: frozendict[str, bool] | None = None
        self._cached_net_weights: dict[str, float] | None = None

        self.required_streams: frozenset[str] = frozenset(req_streams)
        self.exclude_symbols: frozenset[str] = explicit_exclude | common_sleeve_exclude
        self.warmup_bars: int = max_warmup
        self.history_window: int = max_base_history

    def _build_sleeve_runtimes(
        self,
        sleeves: Sequence[SleeveSpec],
        *,
        base_timeframe: str,
    ) -> tuple[
        list[_SleeveRuntime],
        set[str],
        list[frozenset[str]],
        int,
        int,
    ]:
        seen_names: set[str] = set()
        runtimes: list[_SleeveRuntime] = []
        req_streams: set[str] = set()
        enabled_excludes: list[frozenset[str]] = []
        max_warmup = 0
        max_base_history = 0
        shared_rollups: dict[str, CausalBarRollup] = {}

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
            valid_multiple = s_tf_ns >= self._base_tf_ns and (s_tf_ns % self._base_tf_ns) == 0
            if spec.enabled and not valid_multiple:
                raise InvalidExprError(
                    f"Enabled sleeve {spec.name!r} timeframe={spec.timeframe!r} must be an "
                    f"integer multiple >= base_timeframe={base_timeframe!r}."
                )
            if valid_multiple and s_tf_ns > self._base_tf_ns and spec.timeframe is not None:
                if spec.enabled:
                    rollup = shared_rollups.get(spec.timeframe)
                    if rollup is None:
                        rollup = CausalBarRollup(spec.timeframe, base_timeframe=base_timeframe)
                        shared_rollups[spec.timeframe] = rollup
                else:
                    rollup = CausalBarRollup(spec.timeframe, base_timeframe=base_timeframe)
            else:
                rollup = None
            if spec.enabled:
                if rollup is None:
                    max_base_history = max(max_base_history, s_hw)
                req_streams.update(s_streams)
                enabled_excludes.append(s_excl)
                max_warmup = max(max_warmup, s_warmup * max(1, s_tf_ns // self._base_tf_ns))

            runtimes.append(
                _SleeveRuntime(
                    spec=spec, exclude_symbols=s_excl, history_window=s_hw, rollup=rollup
                )
            )
        return runtimes, req_streams, enabled_excludes, max_warmup, max_base_history

    @staticmethod
    def _build_rollup_groups(
        enabled_sleeves: tuple[_SleeveRuntime, ...],
    ) -> tuple[tuple[frozenset[str], CausalBarRollup, tuple[_SleeveRuntime, ...]], ...]:
        rollup_group_map: dict[int, tuple[CausalBarRollup, list[_SleeveRuntime]]] = {}
        for rt in enabled_sleeves:
            if rt.rollup is not None:
                rollup_group_map.setdefault(id(rt.rollup), (rt.rollup, []))[1].append(rt)
        return tuple(
            (frozenset.intersection(*(rt.exclude_symbols for rt in rts)), r, tuple(rts))
            for r, rts in rollup_group_map.values()
        )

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
    def allocator(self) -> SleeveAllocator | None:
        return self._allocator

    @property
    def latest_sleeve_scales(self) -> Mapping[str, float]:
        """Read-only telemetry view of each enabled sleeve's latest effective weight scale."""
        return frozendict(self._latest_effective_scales)

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        require_bool_flag(value, "paused")
        self._paused = value

    @property
    def sleeve_weights(self) -> Mapping[str, Mapping[str, float]]:
        """Read-only telemetry view of each sleeve's latest unscaled target weights."""
        return frozendict(
            {
                rt.spec.name: (
                    frozendict(rt.latest_weights) if rt.latest_weights else _EMPTY_FLOAT_MAP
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
        f_bars = frozendict({s: b for s, b in bars.items() if s not in excl})
        f_aux = frozendict({s: a for s, a in aux.items() if s not in excl})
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
            hist_proxy = frozendict({s: ctx.bar_history.get(s, ())[-hw:] for s in syms})
        if not excl:
            return replace(ctx, bar_history=hist_proxy)
        return PortfolioContext(
            ts_event=ctx.ts_event,
            symbols=syms,
            close=frozendict({s: ctx.close[s] for s in syms if s in ctx.close}),
            volume=frozendict({s: ctx.volume[s] for s in syms if s in ctx.volume}),
            aux=frozendict({s: ctx.aux.get(s, _EMPTY_FLOAT_MAP) for s in syms}),
            positions=frozendict({s: ctx.positions.get(s, 0.0) for s in syms}),
            actual_weights=frozendict({s: ctx.actual_weights.get(s, 0.0) for s in syms}),
            equity=ctx.equity,
            active_mask=frozendict({s: ctx.active_mask.get(s, False) for s in syms}),
            bars=frozendict({s: ctx.bars[s] for s in syms if s in ctx.bars}),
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
                aux_map[sym] = frozendict(c_aux) if c_aux else _EMPTY_FLOAT_MAP
            else:
                close_map[sym] = math.nan
                vol_map[sym] = 0.0
                aux_map[sym] = _EMPTY_FLOAT_MAP

        if rt.history_window > 0:
            hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = frozendict(
                {sym: tuple(rt.bar_history.get(sym, ())) for sym in syms}
            )
        else:
            hist_proxy = _EMPTY_HISTORY_MAP

        return PortfolioContext(
            ts_event=ctx.ts_event,
            symbols=syms,
            close=frozendict(close_map),
            volume=frozendict(vol_map),
            aux=frozendict(aux_map),
            positions=frozendict(pos_map),
            actual_weights=frozendict(act_w_map),
            equity=ctx.equity,
            active_mask=frozendict(active_map),
            bars=frozendict(bars_map),
            bar_history=hist_proxy,
        )

    def _update_sleeve_weights(
        self,
        rt: _SleeveRuntime,
        raw_targets: Mapping[str, float],
    ) -> None:
        excl = rt.exclude_symbols
        sanitized = {
            sym: val
            for sym, raw_val in raw_targets.items()
            if (not excl or sym not in excl)
            and _isfinite(val := (raw_val if type(raw_val) is float else float(raw_val)))
            and val != 0.0
        }
        if self._paused:
            sanitized = {
                sym: clamped
                for sym in rt.latest_weights.keys() | sanitized.keys()
                if (
                    clamped := _apply_pause_clamp(
                        rt.latest_weights.get(sym, 0.0), sanitized.get(sym, 0.0)
                    )
                )
                != 0.0
            }
        if sanitized != rt.latest_weights:
            rt.latest_weights = sanitized
            self._weights_version += 1

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        """Advance all enabled sleeves causally; roll up coarser sleeves onto UTC boundaries."""
        ts = ts_event if type(ts_event) is int else int(ts_event)
        if self._allocator is not None:
            if self._alloc_started and (self._alloc_last_ts is None or ts > self._alloc_last_ts):
                prev_c = self._alloc_prev_closes
                sleeve_rets: dict[str, float] = {}
                sleeve_w: dict[str, Mapping[str, float]] = {}
                for rt in self._enabled_sleeves:
                    lw = rt.latest_weights
                    ret = 0.0
                    if lw and prev_c:
                        for sym, w_val in lw.items():
                            p0 = prev_c.get(sym)
                            snap = bars.get(sym)
                            if (
                                p0 is not None
                                and p0 > 0.0
                                and snap is not None
                                and _isfinite(snap.close)
                                and snap.close > 0.0
                            ):
                                ret += w_val * ((snap.close - p0) / p0)
                    sleeve_rets[rt.spec.name] = ret
                    sleeve_w[rt.spec.name] = frozendict(lw) if lw else _EMPTY_FLOAT_MAP
                self._allocator.update_step(ts, sleeve_rets, sleeve_weights=sleeve_w)
                self._alloc_last_ts = ts
            for sym, snap in bars.items():
                if _isfinite(snap.close) and snap.close > 0.0:
                    self._alloc_prev_closes[sym] = snap.close

        for rt in self._base_enabled_sleeves:
            s_bars, s_aux = self._filter_bar_inputs(bars, aux, rt.exclude_symbols)
            rt.spec.model.on_bar(ts, s_bars, s_aux)

        for common_excl, rollup, group_sleeves in self._rollup_groups:
            s_bars, s_aux = self._filter_bar_inputs(bars, aux, common_excl)
            emitted = rollup.ingest_all(ts, s_bars, s_aux)
            if not emitted:
                continue
            for bucket_end_ts, closed_bars, closed_aux in emitted:
                shared_bars_proxy: Mapping[str, BarSnapshot] | None = None
                shared_aux_proxy: Mapping[str, Mapping[str, float]] | None = None
                for rt in group_sleeves:
                    rt_excl = rt.exclude_symbols
                    if rt_excl and rt_excl != common_excl:
                        rt_bars = {s: b for s, b in closed_bars.items() if s not in rt_excl}
                        if not rt_bars:
                            continue
                        rt_aux = (
                            {s: a for s, a in closed_aux.items() if s not in rt_excl}
                            if closed_aux
                            else {}
                        )
                        bars_proxy: Mapping[str, BarSnapshot] = frozendict(rt_bars)
                        aux_proxy = _freeze_aux(rt_aux)
                    else:
                        rt_bars, rt_aux = closed_bars, closed_aux
                        if shared_bars_proxy is None:
                            shared_bars_proxy = frozendict(closed_bars)
                            shared_aux_proxy = _freeze_aux(closed_aux)
                        bars_proxy = shared_bars_proxy
                        assert shared_aux_proxy is not None
                        aux_proxy = shared_aux_proxy

                    if rt.history_window > 0:
                        bh = rt.bar_history
                        hw = rt.history_window
                        for sym, snap in rt_bars.items():
                            dq = bh.get(sym)
                            if dq is None:
                                dq = deque(maxlen=hw)
                                bh[sym] = dq
                            dq.append(
                                BarHistoryEntry(
                                    ts_event=bucket_end_ts,
                                    bar=snap,
                                    aux=aux_proxy.get(sym, _EMPTY_FLOAT_MAP),
                                )
                            )
                    rt.spec.model.on_bar(bucket_end_ts, bars_proxy, aux_proxy)
                    rt.pending_boundary_ts = ts
                    rt.pending_bars = rt_bars
                    rt.pending_aux = rt_aux
                    rt.needs_rebalance = True

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        """Evaluate due sleeves, apply pause/caps/netting/leverage, and return target weights."""
        ts = ctx.ts_event if type(ctx.ts_event) is int else int(ctx.ts_event)
        for rt in self._enabled_sleeves:
            if rt.rollup is None:
                base_ctx = self._build_base_sleeve_context(rt, ctx)
                raw_w = rt.spec.model.target_weights(base_ctx)
                self._update_sleeve_weights(rt, raw_w)
            elif rt.needs_rebalance and rt.pending_boundary_ts == ts:
                coarser_ctx = self._build_coarser_sleeve_context(rt, ctx)
                raw_w = rt.spec.model.target_weights(coarser_ctx)
                self._update_sleeve_weights(rt, raw_w)
                rt.needs_rebalance = False

        if self._allocator is not None:
            if not self._alloc_started and any(rt.latest_weights for rt in self._enabled_sleeves):
                self._alloc_started = True
            raw_scales = self._allocator.sleeve_scales(
                ts, self._enabled_sleeve_names, self._base_sleeve_scales
            )
            eff_scales: dict[str, float] | None = {}
            for name in self._enabled_sleeve_names:
                raw_s = raw_scales.get(name, 0.0)
                f_s = raw_s if type(raw_s) is float else float(raw_s)
                eff_scales[name] = f_s if (_isfinite(f_s) and f_s > 0.0) else 0.0
            self._latest_effective_scales = eff_scales
        else:
            eff_scales = None

        active_mask = ctx.active_mask
        if (
            self._cached_weights_version == self._weights_version
            and self._cached_net_weights is not None
            and self._cached_active_mask is not None
            and active_mask == self._cached_active_mask
            and (eff_scales is None or eff_scales == self._cached_effective_scales)
        ):
            return dict(self._cached_net_weights)

        net_weights = self._aggregate_and_cap_weights(active_mask, effective_scales=eff_scales)

        self._cached_weights_version = self._weights_version
        self._cached_active_mask = frozendict(active_mask)
        self._cached_effective_scales = dict(eff_scales) if eff_scales is not None else None
        self._cached_net_weights = net_weights
        return dict(net_weights)

    def _aggregate_and_cap_weights(
        self,
        active_mask: Mapping[str, bool],
        *,
        effective_scales: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        long_by_sym: dict[str, float] = {}
        short_by_sym: dict[str, float] = {}
        active_mask_get = active_mask.get

        for rt in self._active_weight_sleeves:
            lw = rt.latest_weights
            if not lw:
                continue
            scale = (
                effective_scales.get(rt.spec.name, 0.0)
                if effective_scales is not None
                else rt.spec.weight_scale
            )
            if scale == 0.0:
                continue
            for sym, raw_w in lw.items():
                if not active_mask_get(sym, True):
                    continue
                scaled = raw_w * scale
                if not _isfinite(scaled) or scaled == 0.0:
                    continue
                if scaled > 0.0:
                    long_by_sym[sym] = long_by_sym.get(sym, 0.0) + scaled
                else:
                    short_by_sym[sym] = short_by_sym.get(sym, 0.0) + scaled

        net_weights: dict[str, float] = {}
        max_long = self._max_long_weight_per_symbol
        max_short = self._max_short_weight_per_symbol
        is_sleeve_gross = self._cap_mode == "sleeve_gross"

        for sym in long_by_sym.keys() | short_by_sym.keys():
            l_w = long_by_sym.get(sym, 0.0)
            s_w = short_by_sym.get(sym, 0.0)
            if is_sleeve_gross:
                if max_long is not None:
                    l_w = min(l_w, max_long)
                if max_short is not None:
                    s_w = max(s_w, -max_short)
                net_w = l_w + s_w
            else:
                net_w = l_w + s_w
                if max_long is not None:
                    net_w = min(net_w, max_long)
                if max_short is not None:
                    net_w = max(net_w, -max_short)
            if net_w != 0.0:
                net_weights[sym] = net_w

        max_lev = self._max_gross_leverage
        if max_lev is not None and net_weights:
            gross = sum(abs(w) for w in net_weights.values())
            if gross > max_lev:
                if max_lev == 0.0:
                    net_weights.clear()
                else:
                    lev_scale = max_lev / gross
                    net_weights = {sym: w * lev_scale for sym, w in net_weights.items()}
        return net_weights

    def save_state(self) -> dict[str, Any]:
        """Serialize composite pause state, all sleeves, rollups, allocator, and cached weights."""
        out: dict[str, Any] = {
            "paused": self._paused,
            "sleeves": {rt.spec.name: rt.save_state() for rt in self._sleeves},
        }
        if self._allocator is not None:
            out["allocator"] = self._allocator.save_state()
            out["alloc_started"] = self._alloc_started
            out["alloc_prev_closes"] = _encode_finite_float_map(self._alloc_prev_closes)
            out["alloc_last_ts"] = self._alloc_last_ts
        return out

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore composite state, sleeve models, rollups, allocator, and cached weights."""
        self.reset()
        self._paused = bool(state.get("paused", False))
        raw_sleeves = state.get("sleeves")
        if isinstance(raw_sleeves, Mapping):
            loaded_rollups: dict[int, CausalBarRollup] = {}
            for rt in self._sleeves:
                raw_rt = raw_sleeves.get(rt.spec.name)
                if not isinstance(raw_rt, Mapping):
                    continue
                if rt.rollup is None:
                    rt.load_state(raw_rt, load_rollup=False)
                    continue
                rid = id(rt.rollup)
                if rid not in loaded_rollups:
                    rt.load_state(raw_rt, load_rollup=True)
                    loaded_rollups[rid] = rt.rollup
                else:
                    rt.load_state(raw_rt, load_rollup=False)
                    # Merge any symbol accumulators excluded by earlier sleeves in the shared group
                    raw_rollup = raw_rt.get("rollup")
                    if isinstance(raw_rollup, Mapping):
                        raw_accs = raw_rollup.get("accumulators")
                        if isinstance(raw_accs, Mapping):
                            rt.rollup.merge_accumulators(raw_accs)
        if self._allocator is not None:
            raw_alloc = state.get("allocator")
            if isinstance(raw_alloc, Mapping):
                self._allocator.load_state(raw_alloc)
            self._alloc_started = bool(state.get("alloc_started", False))
            self._alloc_prev_closes.update(_decode_finite_float_map(state.get("alloc_prev_closes")))
            self._alloc_last_ts = _decode_opt_int(state.get("alloc_last_ts"))
        self._weights_version += 1
        self._cached_net_weights = None
        self._cached_effective_scales = None

    def reset(self) -> None:
        """Reset pause gate, all sleeve models, rollups, allocator, histories, and caches."""
        self._paused = False
        for rt in self._sleeves:
            rt.reset()
        if self._allocator is not None:
            self._allocator.reset()
        self._alloc_started = False
        self._alloc_prev_closes.clear()
        self._alloc_last_ts = None
        self._latest_effective_scales = dict(self._base_sleeve_scales)
        self._weights_version += 1
        self._cached_weights_version = -1
        self._cached_active_mask = None
        self._cached_effective_scales = None
        self._cached_net_weights = None


__all__ = [
    "BarHistoryEntry",
    "BarSnapshot",
    "CapModeLiteral",
    "CausalBarRollup",
    "CompositePortfolioModel",
    "EwmaVolTargetAllocator",
    "EwmaVolTargetConfig",
    "PortfolioContext",
    "PortfolioModel",
    "SleeveAllocator",
    "SleeveSpec",
    "model_exclude_symbols",
    "model_history_window",
    "model_required_streams",
    "model_warmup_bars",
]
