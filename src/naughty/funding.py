"""Perpetual swap funding settlement for NautilusTrader backtests and paper/live runtimes.

Provides two complementary components:
- ``PerpFundingModule(SimulationModule)``: Native NautilusTrader v2 ``BacktestEngine``
  simulation module settling perpetual funding cashflows ``-signed_qty * mark_px * rate``
  directly into the simulated venue margin account at each funding timestamp.
- ``FundingLedgerFSM``: Pure, explicit algebraic finite-state machine (frozen dataclasses +
  ``Enum`` phase + ``match/case`` transitions, zero implicit state) tracking hourly ``:00``
  funding settlements in ``nt.paper``/live runtimes, including pre-rebalance position
  snapshot attribution when delayed ``:00`` funding arrives after a rebalance.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Final

import numpy as np
from nautilus_trader.backtest import SimulationModule, SimulationModuleContext
from nautilus_trader.model import Bar, Currency, InstrumentId, Money

_HOUR_NS: Final[int] = 3_600 * 1_000_000_000


def floor_hour_ns(ts_ns: int) -> int:
    """Floor a UTC nanosecond timestamp down to the start of its UTC hour."""
    return (int(ts_ns) // _HOUR_NS) * _HOUR_NS


# ---------------------------------------------------------------------------
# 1. BacktestEngine SimulationModule: PerpFundingModule
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InstrumentFundingSeries:
    """Pre-indexed, monotonically sorted funding & mark-price arrays for one instrument."""

    instrument_id: InstrumentId
    ts_event: np.ndarray
    funding_rate: np.ndarray
    mark_price: np.ndarray

    def __post_init__(self) -> None:
        ts = np.asarray(self.ts_event, dtype=np.int64)
        rates = np.asarray(self.funding_rate, dtype=np.float64)
        marks = np.asarray(self.mark_price, dtype=np.float64)
        if not (ts.ndim == 1 and rates.ndim == 1 and marks.ndim == 1):
            raise ValueError("InstrumentFundingSeries arrays must be 1-dimensional.")
        if not (ts.shape[0] == rates.shape[0] == marks.shape[0]):
            raise ValueError(
                "InstrumentFundingSeries arrays must share length: "
                f"ts={ts.shape[0]}, funding_rate={rates.shape[0]}, mark_price={marks.shape[0]}."
            )
        if ts.size > 1 and not bool(np.all(ts[1:] >= ts[:-1])):
            order = np.argsort(ts, kind="mergesort")
            ts = np.ascontiguousarray(ts[order], dtype=np.int64)
            rates = np.ascontiguousarray(rates[order], dtype=np.float64)
            marks = np.ascontiguousarray(marks[order], dtype=np.float64)
        object.__setattr__(self, "ts_event", np.ascontiguousarray(ts, dtype=np.int64))
        object.__setattr__(self, "funding_rate", np.ascontiguousarray(rates, dtype=np.float64))
        object.__setattr__(self, "mark_price", np.ascontiguousarray(marks, dtype=np.float64))


type FundingSeriesInput = InstrumentFundingSeries | tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True)
class _PendingVenueAdjustment:
    """Pending balance adjustment awaiting ``SimulationModule.acknowledge`` confirmation."""

    ts_ns: int
    currency: Currency
    amount: float
    inst_deltas: tuple[tuple[str, float], ...]
    event_count: int


class PerpFundingModule(SimulationModule):
    """NautilusTrader v2 ``SimulationModule`` settling perpetual swap funding cashflows.

    For each open perpetual position at a funding settlement timestamp, computes:
    ``cashflow = -signed_qty * unit_notional(mark_px) * funding_rate``
    so longs pay positive funding (negative cashflow) and shorts receive positive funding
    (positive cashflow).

    By default (``settle_on_carried_position=True``), funding timestamps up to ``ts_now``
    are settled against the open positions carried *into* ``ts_now`` (captured at the end
    of the previous engine timestamp). Because Nautilus invokes ``SimulationModule.process``
    after strategy callbacks and fills at ``ts_now``, settling on carried positions prevents
    a brand-new trade opened at ``06:00`` from paying ``06:00`` funding and ensures a
    position closed at ``12:00`` properly settles its final ``12:00`` funding payment.
    """

    def __init__(
        self,
        series_by_instrument: (
            Mapping[InstrumentId, FundingSeriesInput]
            | Mapping[str, FundingSeriesInput]
            | Mapping[InstrumentId | str, FundingSeriesInput]
        ),
        *,
        settlement_currency: Currency | str = "USDC",
        settle_on_carried_position: bool = True,
    ) -> None:
        super().__init__()
        self._settlement_ccy: Currency = (
            settlement_currency
            if isinstance(settlement_currency, Currency)
            else Currency.from_str(settlement_currency)
        )
        self._settle_on_carried = bool(settle_on_carried_position)

        # Build a compact, timestamp-grouped funding schedule filtering out NaN/zero rates.
        buckets: dict[int, dict[InstrumentId, tuple[float, float]]] = {}
        needs_bar_fallback = False
        for raw_key, raw_series in series_by_instrument.items():
            iid = (
                raw_key
                if isinstance(raw_key, InstrumentId)
                else InstrumentId.from_str(str(raw_key))
            )
            if isinstance(raw_series, InstrumentFundingSeries):
                series = raw_series
            else:
                ts_a, rate_a, mark_a = raw_series
                series = InstrumentFundingSeries(
                    instrument_id=iid,
                    ts_event=ts_a,
                    funding_rate=rate_a,
                    mark_price=mark_a,
                )
            nz_mask = np.isfinite(series.funding_rate) & (series.funding_rate != 0.0)
            if not bool(np.any(nz_mask)):
                continue
            nz_ts = series.ts_event[nz_mask].tolist()
            nz_rates = series.funding_rate[nz_mask].tolist()
            nz_marks = series.mark_price[nz_mask].tolist()
            for ts_i, rate_f, mark_f in zip(nz_ts, nz_rates, nz_marks, strict=True):
                mark_ok = math.isfinite(mark_f) and mark_f > 0.0
                if not mark_ok:
                    needs_bar_fallback = True
                slot = buckets.setdefault(int(ts_i), {})
                prev = slot.get(iid)
                if prev is None:
                    slot[iid] = (float(rate_f), float(mark_f) if mark_ok else math.nan)
                else:
                    # Sum coincident duplicate rates for the same instrument/timestamp.
                    merged_mark = float(mark_f) if mark_ok else prev[1]
                    slot[iid] = (prev[0] + float(rate_f), merged_mark)

        self._schedule: tuple[tuple[int, dict[InstrumentId, tuple[float, float]]], ...] = tuple(
            sorted(buckets.items(), key=lambda item: item[0])
        )
        self._needs_bar_fallback: bool = needs_bar_fallback

        # Mutable simulation state (fully reset by ``reset()``).
        self._schedule_idx: int = 0
        self._carried_qty: dict[InstrumentId, float] = {}
        self._last_bar_close: dict[InstrumentId, float] = {}
        self._inst_meta: dict[InstrumentId, tuple[float, bool, Currency]] = {}
        self._pending: list[_PendingVenueAdjustment] = []
        self._total_funding_pnl: float = 0.0
        self._funding_by_instrument: dict[str, float] = {}
        self._settlement_count: int = 0
        self._failed_adjustments: int = 0
        self._last_settled_ts_ns: int = -1
        self._last_batch_funding_pnl: float = 0.0

    @property
    def settlement_currency(self) -> Currency:
        return self._settlement_ccy

    @property
    def total_funding_pnl(self) -> float:
        return self._total_funding_pnl

    @property
    def funding_by_instrument(self) -> dict[str, float]:
        return dict(self._funding_by_instrument)

    @property
    def settlement_count(self) -> int:
        return self._settlement_count

    @property
    def failed_adjustments(self) -> int:
        return self._failed_adjustments

    @property
    def last_settled_ts_ns(self) -> int:
        return self._last_settled_ts_ns

    @property
    def last_batch_funding_pnl(self) -> float:
        return self._last_batch_funding_pnl

    def reset(self) -> None:
        self._schedule_idx = 0
        self._carried_qty.clear()
        self._last_bar_close.clear()
        self._inst_meta.clear()
        self._pending.clear()
        self._total_funding_pnl = 0.0
        self._funding_by_instrument.clear()
        self._settlement_count = 0
        self._failed_adjustments = 0
        self._last_settled_ts_ns = -1
        self._last_batch_funding_pnl = 0.0

    def pre_process(self, _data: Any) -> None:
        if not self._needs_bar_fallback:
            return
        if isinstance(_data, Bar):
            c_val = float(_data.close.as_double())
            if math.isfinite(c_val) and c_val > 0.0:
                self._last_bar_close[_data.bar_type.instrument_id] = c_val

    def _resolve_inst_meta(
        self,
        iid: InstrumentId,
        context: SimulationModuleContext,
    ) -> tuple[float, bool, Currency]:
        meta = self._inst_meta.get(iid)
        if meta is not None:
            return meta
        default_ccy = context.base_currency or self._settlement_ccy
        for inst in context.instruments:
            inst_id = getattr(inst, "id", None)
            if inst_id is None:
                continue
            mult_obj = getattr(inst, "multiplier", None)
            mult = float(mult_obj.as_double()) if mult_obj is not None else 1.0
            if not math.isfinite(mult) or mult <= 0.0:
                mult = 1.0
            is_inv = bool(getattr(inst, "is_inverse", False))
            raw_ccy = getattr(inst, "settlement_currency", None) or getattr(
                inst, "quote_currency", None
            )
            ccy = raw_ccy if isinstance(raw_ccy, Currency) else default_ccy
            self._inst_meta[inst_id] = (mult, is_inv, ccy)
        return self._inst_meta.get(iid, (1.0, False, default_ccy))

    @staticmethod
    def _snapshot_open_positions(context: SimulationModuleContext) -> dict[InstrumentId, float]:
        out: dict[InstrumentId, float] = {}
        for pos in context.positions:
            if pos.is_open:
                sq = float(pos.signed_qty)
                if math.isfinite(sq) and sq != 0.0:
                    out[pos.instrument_id] = sq
        return out

    def process(
        self,
        _ts_now: int,
        _context: SimulationModuleContext,
    ) -> list[Money] | None:
        ts_now = int(_ts_now)
        schedule = self._schedule
        n_sched = len(schedule)

        if self._settle_on_carried:
            active_qty = self._carried_qty
        else:
            active_qty = self._snapshot_open_positions(_context)

        ccy_totals: dict[Currency, float] = {}
        ccy_inst_deltas: dict[Currency, dict[str, float]] = {}
        ccy_counts: dict[Currency, int] = {}

        while self._schedule_idx < n_sched and schedule[self._schedule_idx][0] <= ts_now:
            _bucket_ts, bucket = schedule[self._schedule_idx]
            self._schedule_idx += 1
            if not active_qty:
                continue
            for iid, sq in active_qty.items():
                entry = bucket.get(iid)
                if entry is None:
                    continue
                rate, mark_px = entry
                if not (math.isfinite(mark_px) and mark_px > 0.0):
                    mark_px = self._last_bar_close.get(iid, math.nan)
                if not (math.isfinite(mark_px) and mark_px > 0.0):
                    continue
                mult, is_inv, ccy = self._resolve_inst_meta(iid, _context)
                unit_notional = (mult / mark_px) if is_inv else (mark_px * mult)
                cashflow = -sq * unit_notional * rate
                if not math.isfinite(cashflow) or cashflow == 0.0:
                    continue
                ccy_totals[ccy] = ccy_totals.get(ccy, 0.0) + cashflow
                inst_map = ccy_inst_deltas.setdefault(ccy, {})
                iid_str = str(iid)
                inst_map[iid_str] = inst_map.get(iid_str, 0.0) + cashflow
                ccy_counts[ccy] = ccy_counts.get(ccy, 0) + 1

        if self._settle_on_carried:
            self._carried_qty = self._snapshot_open_positions(_context)

        if not ccy_totals:
            return None

        adjustments: list[Money] = []
        pending: list[_PendingVenueAdjustment] = []
        for ccy, raw_amount in ccy_totals.items():
            money = Money(raw_amount, ccy)
            quantized = float(money.as_double())
            if quantized == 0.0:
                continue
            adjustments.append(money)
            pending.append(
                _PendingVenueAdjustment(
                    ts_ns=ts_now,
                    currency=ccy,
                    amount=quantized,
                    inst_deltas=tuple(ccy_inst_deltas.get(ccy, {}).items()),
                    event_count=ccy_counts.get(ccy, 0),
                )
            )

        if not adjustments:
            return None
        self._pending = pending
        return adjustments

    def acknowledge(self, _outcomes: Any) -> None:
        if not self._pending:
            return
        batch_pnl = 0.0
        batch_ts = -1
        for pending_adj, outcome in zip(self._pending, _outcomes, strict=False):
            if bool(getattr(outcome, "applied", False)):
                self._total_funding_pnl += pending_adj.amount
                batch_pnl += pending_adj.amount
                batch_ts = pending_adj.ts_ns
                self._settlement_count += pending_adj.event_count
                for iid_str, delta in pending_adj.inst_deltas:
                    self._funding_by_instrument[iid_str] = (
                        self._funding_by_instrument.get(iid_str, 0.0) + delta
                    )
            else:
                self._failed_adjustments += 1
        if batch_ts >= 0:
            self._last_settled_ts_ns = batch_ts
            self._last_batch_funding_pnl = batch_pnl
        self._pending.clear()

    def log_diagnostics(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 2. Pure Algebraic FundingLedgerFSM (for nt.paper / live funding tracking)
# ---------------------------------------------------------------------------


class FundingLedgerPhase(Enum):
    """Explicit algebraic phase of the live/paper perpetual funding ledger."""

    IDLE = "idle"
    AWAITING_DELAYED_SETTLEMENT = "awaiting_delayed_settlement"


@dataclass(frozen=True, slots=True)
class PendingPositionSnapshot:
    """Immutable pre-rebalance signed position snapshot for delayed ``:00`` attribution."""

    cutoff_ns: int
    quantities: tuple[tuple[str, float], ...]

    def qty_for(self, symbol: str) -> float:
        for sym, qty in self.quantities:
            if sym == symbol:
                return qty
        return 0.0

    def symbols(self) -> tuple[str, ...]:
        return tuple(sym for sym, _ in self.quantities)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cutoff_ns": int(self.cutoff_ns),
            "quantities": {sym: float(qty) for sym, qty in self.quantities},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PendingPositionSnapshot:
        cutoff_ns = int(data["cutoff_ns"])
        raw_qty = data.get("quantities", {})
        items: list[tuple[str, float]] = []
        if isinstance(raw_qty, Mapping):
            for sym, val in sorted(raw_qty.items()):
                q_f = float(val)
                if math.isfinite(q_f) and q_f != 0.0:
                    items.append((str(sym), q_f))
        return cls(cutoff_ns=cutoff_ns, quantities=tuple(items))


@dataclass(frozen=True, slots=True)
class FundingSettlementRecord:
    """Immutable audit record emitted whenever a funding payment settles."""

    seq: int
    ts_event: int
    symbol: str
    rate: float
    signed_qty: float
    mark_price: float
    cashflow: float
    attributed_via_snapshot: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "ts_event": int(self.ts_event),
            "symbol": self.symbol,
            "rate": float(self.rate),
            "signed_qty": float(self.signed_qty),
            "mark_price": float(self.mark_price),
            "cashflow": float(self.cashflow),
            "attributed_via_snapshot": bool(self.attributed_via_snapshot),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FundingSettlementRecord:
        return cls(
            seq=int(data["seq"]),
            ts_event=int(data["ts_event"]),
            symbol=str(data["symbol"]),
            rate=float(data["rate"]),
            signed_qty=float(data["signed_qty"]),
            mark_price=float(data["mark_price"]),
            cashflow=float(data["cashflow"]),
            attributed_via_snapshot=bool(data["attributed_via_snapshot"]),
        )


@dataclass(frozen=True, slots=True)
class RebalanceCutoffEvent:
    """Recorded immediately before a rebalance mutates positions at ``cutoff_ns``."""

    cutoff_ns: int
    pre_rebalance_qty: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class FundingSettlementEvent:
    """Incoming hourly ``:00`` funding settlement tick for one symbol."""

    ts_event: int
    symbol: str
    rate: float
    mark_price: float
    current_qty: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class AdvanceClockEvent:
    """Clock heartbeat advancing the safe watermark without crossing unsettled boundaries."""

    now_ns: int
    current_qty: Mapping[str, float]


type FundingEvent = RebalanceCutoffEvent | FundingSettlementEvent | AdvanceClockEvent


@dataclass(frozen=True, slots=True)
class FundingLedgerSnapshot:
    """Complete, immutable, JSON-serializable state of ``FundingLedgerFSM``."""

    phase: FundingLedgerPhase = FundingLedgerPhase.IDLE
    watermark_ns: int = -1
    settlement_seq: int = 0
    cumulative_funding: float = 0.0
    pending_snapshots: tuple[PendingPositionSnapshot, ...] = ()
    settled_ts_by_symbol: tuple[tuple[str, int], ...] = ()

    def settled_ts_for(self, symbol: str) -> int:
        for sym, ts in self.settled_ts_by_symbol:
            if sym == symbol:
                return ts
        return -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "phase": self.phase.value,
            "watermark_ns": int(self.watermark_ns),
            "settlement_seq": int(self.settlement_seq),
            "cumulative_funding": float(self.cumulative_funding),
            "pending_snapshots": [snap.to_dict() for snap in self.pending_snapshots],
            "settled_ts_by_symbol": {sym: int(ts) for sym, ts in self.settled_ts_by_symbol},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FundingLedgerSnapshot:
        raw_snaps = data.get("pending_snapshots", [])
        snaps = tuple(
            sorted(
                (
                    PendingPositionSnapshot.from_dict(item)
                    for item in raw_snaps
                    if isinstance(item, Mapping)
                ),
                key=lambda s: s.cutoff_ns,
            )
        )
        raw_settled = data.get("settled_ts_by_symbol", {})
        settled_pairs: list[tuple[str, int]] = []
        if isinstance(raw_settled, Mapping):
            settled_pairs = sorted((str(sym), int(ts)) for sym, ts in raw_settled.items())
        derived_phase = (
            FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
            if snaps
            else FundingLedgerPhase.IDLE
        )
        raw_phase = data.get("phase")
        valid_phases = (
            FundingLedgerPhase.IDLE.value,
            FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT.value,
        )
        phase = FundingLedgerPhase(str(raw_phase)) if raw_phase in valid_phases else derived_phase
        # Enforce phase invariant: AWAITING_DELAYED_SETTLEMENT iff pending_snapshots non-empty.
        if bool(snaps) != (phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT):
            phase = derived_phase
        cum_f = float(data.get("cumulative_funding", 0.0))
        if not math.isfinite(cum_f):
            raise ValueError(f"Non-finite cumulative_funding in ledger state: {cum_f!r}.")
        return cls(
            phase=phase,
            watermark_ns=int(data.get("watermark_ns", -1)),
            settlement_seq=int(data.get("settlement_seq", 0)),
            cumulative_funding=cum_f,
            pending_snapshots=snaps,
            settled_ts_by_symbol=tuple(settled_pairs),
        )


def _clean_nonzero_qty_pairs(qty_map: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    items: list[tuple[str, float]] = []
    for sym, raw_q in sorted(qty_map.items()):
        q_f = float(raw_q)
        if math.isfinite(q_f) and q_f != 0.0:
            items.append((str(sym), q_f))
    return tuple(items)


def _upsert_settled_ts(
    settled: tuple[tuple[str, int], ...],
    symbol: str,
    ts_event: int,
) -> tuple[tuple[str, int], ...]:
    mapping = dict(settled)
    prev = mapping.get(symbol, -1)
    if ts_event > prev:
        mapping[symbol] = ts_event
    return tuple(sorted(mapping.items()))


def _prune_settled_snapshots(
    snapshots: tuple[PendingPositionSnapshot, ...],
    settled_map: Mapping[str, int],
    watermark_ns: int,
) -> tuple[PendingPositionSnapshot, ...]:
    kept: list[PendingPositionSnapshot] = []
    for snap in snapshots:
        if not snap.quantities:
            continue
        if snap.cutoff_ns <= watermark_ns:
            continue
        all_done = all(settled_map.get(sym, -1) >= snap.cutoff_ns for sym, _ in snap.quantities)
        if not all_done:
            kept.append(snap)
    return tuple(kept)


def _phase_for(snapshots: tuple[PendingPositionSnapshot, ...]) -> FundingLedgerPhase:
    return (
        FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
        if snapshots
        else FundingLedgerPhase.IDLE
    )


def _handle_rebalance_cutoff(
    state: FundingLedgerSnapshot,
    event: RebalanceCutoffEvent,
) -> tuple[FundingLedgerSnapshot, None]:
    cutoff_ns = int(event.cutoff_ns)
    clean_pairs = _clean_nonzero_qty_pairs(event.pre_rebalance_qty)
    settled_map = dict(state.settled_ts_by_symbol)

    # Keep only symbols that have not yet settled through cutoff_ns.
    unsettled_pairs = tuple(
        (sym, qty) for sym, qty in clean_pairs if settled_map.get(sym, -1) < cutoff_ns
    )
    filtered_existing = [s for s in state.pending_snapshots if s.cutoff_ns != cutoff_ns]
    if unsettled_pairs and cutoff_ns > state.watermark_ns:
        filtered_existing.append(
            PendingPositionSnapshot(cutoff_ns=cutoff_ns, quantities=unsettled_pairs)
        )
    filtered_existing.sort(key=lambda s: s.cutoff_ns)
    new_snaps = tuple(filtered_existing)
    return (
        replace(
            state,
            phase=_phase_for(new_snaps),
            pending_snapshots=new_snaps,
        ),
        None,
    )


def _handle_funding_settlement(
    state: FundingLedgerSnapshot,
    event: FundingSettlementEvent,
    *,
    allow_snapshot_attribution: bool,
) -> tuple[FundingLedgerSnapshot, FundingSettlementRecord | None]:
    ts_event = int(event.ts_event)
    sym = str(event.symbol)
    rate = float(event.rate)
    mark_px = float(event.mark_price)

    if not (math.isfinite(rate) and math.isfinite(mark_px) and mark_px > 0.0):
        return state, None

    # Per-symbol idempotency: never double-settle the same or older funding timestamp.
    if ts_event <= state.settled_ts_for(sym):
        return state, None

    attributed_via_snapshot = False
    matched_snap: PendingPositionSnapshot | None = None
    if allow_snapshot_attribution:
        for snap in state.pending_snapshots:
            if ts_event <= snap.cutoff_ns:
                matched_snap = snap
                break

    # Reject historical events at/before startup watermark unless covered by a pending snapshot.
    if matched_snap is None and ts_event <= state.watermark_ns:
        return state, None

    if matched_snap is not None:
        signed_qty = matched_snap.qty_for(sym)
        attributed_via_snapshot = True
    else:
        raw_q = float(event.current_qty.get(sym, 0.0))
        signed_qty = raw_q if math.isfinite(raw_q) else 0.0

    new_settled = _upsert_settled_ts(state.settled_ts_by_symbol, sym, ts_event)
    settled_map = dict(new_settled)
    new_snaps = _prune_settled_snapshots(state.pending_snapshots, settled_map, state.watermark_ns)
    new_phase = _phase_for(new_snaps)

    if signed_qty == 0.0:
        return (
            replace(
                state,
                phase=new_phase,
                pending_snapshots=new_snaps,
                settled_ts_by_symbol=new_settled,
            ),
            None,
        )

    cashflow = -signed_qty * mark_px * rate
    if not math.isfinite(cashflow):
        return state, None

    next_seq = state.settlement_seq + 1
    record = FundingSettlementRecord(
        seq=next_seq,
        ts_event=ts_event,
        symbol=sym,
        rate=rate,
        signed_qty=signed_qty,
        mark_price=mark_px,
        cashflow=cashflow,
        attributed_via_snapshot=attributed_via_snapshot,
    )
    next_state = replace(
        state,
        phase=new_phase,
        settlement_seq=next_seq,
        cumulative_funding=state.cumulative_funding + cashflow,
        pending_snapshots=new_snaps,
        settled_ts_by_symbol=new_settled,
    )
    return next_state, record


def _handle_advance_clock(
    state: FundingLedgerSnapshot,
    event: AdvanceClockEvent,
) -> tuple[FundingLedgerSnapshot, None]:
    now_ns = int(event.now_ns)
    has_live_positions = bool(_clean_nonzero_qty_pairs(event.current_qty))

    if not has_live_positions and not state.pending_snapshots:
        new_wm = max(state.watermark_ns, now_ns)
        return replace(state, phase=FundingLedgerPhase.IDLE, watermark_ns=new_wm), None

    # Never advance across the current hour boundary or any unsettled pending rebalance cutoff.
    safe_ns = floor_hour_ns(now_ns) - 1
    if state.pending_snapshots:
        safe_ns = min(safe_ns, state.pending_snapshots[0].cutoff_ns - 1)
    new_wm = max(state.watermark_ns, safe_ns)
    settled_map = dict(state.settled_ts_by_symbol)
    new_snaps = _prune_settled_snapshots(state.pending_snapshots, settled_map, new_wm)
    return (
        replace(
            state,
            phase=_phase_for(new_snaps),
            watermark_ns=new_wm,
            pending_snapshots=new_snaps,
        ),
        None,
    )


def step_funding_ledger(
    state: FundingLedgerSnapshot,
    event: FundingEvent,
) -> tuple[FundingLedgerSnapshot, FundingSettlementRecord | None]:
    """Pure algebraic state transition ``(state, event) -> (next_state, optional_record)``."""
    match (state.phase, event):
        case (FundingLedgerPhase.IDLE, RebalanceCutoffEvent()):
            return _handle_rebalance_cutoff(state, event)
        case (FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT, RebalanceCutoffEvent()):
            return _handle_rebalance_cutoff(state, event)
        case (FundingLedgerPhase.IDLE, FundingSettlementEvent()):
            return _handle_funding_settlement(state, event, allow_snapshot_attribution=False)
        case (FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT, FundingSettlementEvent()):
            return _handle_funding_settlement(state, event, allow_snapshot_attribution=True)
        case (FundingLedgerPhase.IDLE, AdvanceClockEvent()):
            return _handle_advance_clock(state, event)
        case (FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT, AdvanceClockEvent()):
            return _handle_advance_clock(state, event)


class FundingLedgerFSM:
    """Thin stateful shell over pure ``step_funding_ledger`` for live/paper runtimes."""

    def __init__(
        self,
        initial_state: FundingLedgerSnapshot | None = None,
        *,
        initial_watermark_ns: int = -1,
    ) -> None:
        if initial_state is not None:
            self._state = initial_state
        else:
            self._state = FundingLedgerSnapshot(
                phase=FundingLedgerPhase.IDLE,
                watermark_ns=int(initial_watermark_ns),
            )
        self._records: list[FundingSettlementRecord] = []

    @property
    def state(self) -> FundingLedgerSnapshot:
        return self._state

    @property
    def phase(self) -> FundingLedgerPhase:
        return self._state.phase

    @property
    def cumulative_funding(self) -> float:
        return self._state.cumulative_funding

    @property
    def settlement_seq(self) -> int:
        return self._state.settlement_seq

    @property
    def pending_snapshots(self) -> tuple[PendingPositionSnapshot, ...]:
        return self._state.pending_snapshots

    @property
    def records(self) -> tuple[FundingSettlementRecord, ...]:
        return tuple(self._records)

    def transition(self, event: FundingEvent) -> FundingSettlementRecord | None:
        next_state, record = step_funding_ledger(self._state, event)
        self._state = next_state
        if record is not None:
            self._records.append(record)
        return record

    def record_rebalance_cutoff(
        self,
        cutoff_ns: int,
        pre_rebalance_qty: Mapping[str, float],
    ) -> None:
        self.transition(
            RebalanceCutoffEvent(cutoff_ns=cutoff_ns, pre_rebalance_qty=pre_rebalance_qty)
        )

    def settle(
        self,
        *,
        ts_event: int,
        symbol: str,
        rate: float,
        mark_price: float,
        current_qty: Mapping[str, float],
    ) -> FundingSettlementRecord | None:
        return self.transition(
            FundingSettlementEvent(
                ts_event=ts_event,
                symbol=symbol,
                rate=rate,
                mark_price=mark_price,
                current_qty=current_qty,
            )
        )

    def advance_clock(
        self,
        now_ns: int,
        current_qty: Mapping[str, float],
    ) -> None:
        self.transition(AdvanceClockEvent(now_ns=now_ns, current_qty=current_qty))

    def to_dict(self) -> dict[str, Any]:
        return self._state.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FundingLedgerFSM:
        return cls(initial_state=FundingLedgerSnapshot.from_dict(data))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> FundingLedgerFSM:
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected JSON object for FundingLedgerFSM, got {type(parsed).__name__}."
            )
        return cls.from_dict(parsed)


__all__ = [
    "AdvanceClockEvent",
    "FundingEvent",
    "FundingLedgerFSM",
    "FundingLedgerPhase",
    "FundingLedgerSnapshot",
    "FundingSettlementEvent",
    "FundingSettlementRecord",
    "InstrumentFundingSeries",
    "PendingPositionSnapshot",
    "PerpFundingModule",
    "RebalanceCutoffEvent",
    "floor_hour_ns",
    "step_funding_ledger",
]
