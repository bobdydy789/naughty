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
import logging
import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, TypedDict

import numpy as np
from nautilus_trader.backtest import SimulationModule, SimulationModuleContext
from nautilus_trader.model import Bar, Currency, InstrumentId, Money

logger = logging.getLogger(__name__)

_HOUR_NS: Final[int] = 3_600 * 1_000_000_000
_MIN_TS_NS: Final[int] = -(1 << 62)
_MAX_TS_NS: Final[int] = 1 << 62
_DEFAULT_MAX_RECORDS: Final[int] = 10_000


class PendingPositionSnapshotDict(TypedDict):
    cutoff_ns: int
    quantities: dict[str, float]


class FundingSettlementRecordDict(TypedDict):
    seq: int
    ts_event: int
    symbol: str
    rate: float
    signed_qty: float
    mark_price: float
    cashflow: float
    attributed_via_snapshot: bool


class FundingLedgerSnapshotDict(TypedDict):
    version: int
    phase: str
    watermark_ns: int
    settlement_seq: int
    cumulative_funding: float
    pending_snapshots: list[PendingPositionSnapshotDict]
    settled_ts_by_symbol: dict[str, int]


def _compute_funding_cashflow(
    signed_qty: float,
    mark_price: float,
    rate: float,
    *,
    multiplier: float = 1.0,
    is_inverse: bool = False,
) -> float:
    """Compute perpetual funding cashflow ``-signed_qty * unit_notional(mark_px) * rate``."""
    unit_notional = (multiplier / mark_price) if is_inverse else (mark_price * multiplier)
    return -signed_qty * unit_notional * rate


def floor_hour_ns(ts_ns: int) -> int:
    """Floor a UTC nanosecond timestamp down to the start of its UTC hour."""
    return (int(ts_ns) // _HOUR_NS) * _HOUR_NS


def resolve_funding_settlement_rates(
    ts_event: np.ndarray,
    funding_rates: np.ndarray | None,
    *,
    timeframe_ns: int,
    explicit_settlement: np.ndarray | None = None,
) -> np.ndarray | None:
    """Resolve causal funding settlement rates for ``PerpFundingModule``.

    - Validates ``timeframe_ns > 0`` and 1D array shape parity against ``ts_event``.
    - If ``explicit_settlement`` (e.g. ``aux["funding_settlement"]``) is provided, uses a copy
      directly so continuous ``aux["funding"]`` remains untouched for DSL guards.
    - When ``timeframe_ns >= _HOUR_NS`` (hourly or multi-hour bars), preserves per-bar rates.
    - When ``timeframe_ns < _HOUR_NS`` (sub-hourly bars such as ``1m``, ``5m``, ``15m``, ``45m``):
      * Preserves pre-masked sparse event schedules (either all non-zero rates on exact ``:00``
        UTC boundaries, or ``<= 1`` non-zero bar per closed UTC hour alongside explicit finite
        ``0.0`` bars in each active hour).
      * Masks continuous forward-filled rates to causal UTC hour-boundary crossings (exact ``:00``
        bars, or the first bar within ``<= 1h`` after a missing ``:00`` bar / non-divisor step
        such as ``45m``), preventing 60x/12x over-settlement while never firing spuriously on
        1-bar off-``:00`` slices or ``> 1h`` session breaks.
    """
    if (
        isinstance(timeframe_ns, bool)
        or not isinstance(timeframe_ns, int | np.integer)
        or int(timeframe_ns) <= 0
    ):
        raise ValueError(f"timeframe_ns must be a positive integer, got {timeframe_ns!r}.")
    tf_ns = int(timeframe_ns)

    ts = np.asarray(ts_event, dtype=np.int64)
    if ts.ndim != 1:
        raise ValueError(f"ts_event must be a 1D array, got shape {ts.shape}.")

    if explicit_settlement is not None:
        exp = np.asarray(explicit_settlement, dtype=np.float64)
        if exp.ndim != 1 or exp.shape[0] != ts.shape[0]:
            raise ValueError(
                "explicit_settlement must be a 1D array matching ts_event length: "
                f"ts={ts.shape}, explicit_settlement={exp.shape}."
            )
        return exp.copy()

    if funding_rates is None:
        return None

    rates = np.asarray(funding_rates, dtype=np.float64)
    if rates.ndim != 1 or rates.shape[0] != ts.shape[0]:
        raise ValueError(
            "funding_rates must be a 1D array matching ts_event length: "
            f"ts={ts.shape}, funding_rates={rates.shape}."
        )
    if tf_ns >= _HOUR_NS or rates.size == 0:
        return rates.copy()

    nz_mask = np.isfinite(rates) & (rates != 0.0)
    if not bool(nz_mask.any()):
        return np.zeros_like(rates)

    order: np.ndarray | None = None
    if ts.size > 1 and not bool(np.all(ts[1:] >= ts[:-1])):
        order = np.argsort(ts, kind="mergesort")
        ts_s = ts[order]
        rates_s = rates[order]
        nz_s = nz_mask[order]
    else:
        ts_s = ts
        rates_s = rates
        nz_s = nz_mask

    def _unsort(arr: np.ndarray) -> np.ndarray:
        if order is None:
            return arr
        out = np.empty_like(arr)
        out[order] = arr
        return out

    hour_mask = (ts_s % _HOUR_NS) == 0
    if not bool((nz_s & ~hour_mask).any()):
        settle_exact = nz_s.copy()
        if ts_s.size > 1:
            settle_exact[1:] &= ts_s[1:] > ts_s[:-1]
        return _unsort(np.where(settle_exact, rates_s, 0.0))

    # Preserve genuine pre-masked sparse off-:00 settlement schedules (<= 1 non-zero event per
    # closed UTC hour AND explicit finite 0.0 non-settlement bars present in every active hour).
    zero_mask = np.isfinite(rates_s) & (rates_s == 0.0)
    if bool(zero_mask.any()):
        closed_hours = (ts_s - 1) // _HOUR_NS
        nz_hours = closed_hours[nz_s]
        if np.unique(nz_hours).size == int(nz_hours.size) and bool(
            np.all(np.isin(nz_hours, closed_hours[zero_mask]))
        ):
            return _unsort(np.where(nz_s, rates_s, 0.0))

    # Continuous sub-hourly rates: settle causally 1x per crossed UTC hour boundary.
    prev_ts = np.empty_like(ts_s)
    prev_ts[0] = ts_s[0] - tf_ns
    if ts_s.size > 1:
        gaps = ts_s[1:] - ts_s[:-1]
        prev_ts[1:] = np.where((gaps >= 0) & (gaps <= _HOUR_NS), ts_s[:-1], ts_s[1:] - tf_ns)
    settle_mask = ((ts_s // _HOUR_NS) > (prev_ts // _HOUR_NS)) & nz_s
    return _unsort(np.where(settle_mask, rates_s, 0.0))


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
            ts, rates, marks = ts[order], rates[order], marks[order]
        object.__setattr__(self, "ts_event", np.ascontiguousarray(ts, dtype=np.int64))
        object.__setattr__(self, "funding_rate", np.ascontiguousarray(rates, dtype=np.float64))
        object.__setattr__(self, "mark_price", np.ascontiguousarray(marks, dtype=np.float64))


type FundingSeriesInput = InstrumentFundingSeries | tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True)
class _PendingVenueAdjustment:
    """Pending balance adjustment awaiting ``SimulationModule.acknowledge`` confirmation."""

    ts_ns: int
    amount: float
    inst_deltas: tuple[tuple[str, float], ...]
    event_count: int


type _FundingSchedule = tuple[tuple[int, dict[InstrumentId, tuple[float, float]]], ...]


def _build_funding_schedule(
    series_by_instrument: (
        Mapping[InstrumentId, FundingSeriesInput]
        | Mapping[str, FundingSeriesInput]
        | Mapping[InstrumentId | str, FundingSeriesInput]
    ),
) -> tuple[_FundingSchedule, bool]:
    """Build a compact, timestamp-grouped funding schedule filtering out NaN/zero rates."""
    needs_bar_fallback = False
    parsed_entries: list[tuple[InstrumentId, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for raw_key, raw_series in series_by_instrument.items():
        iid = raw_key if isinstance(raw_key, InstrumentId) else InstrumentId.from_str(str(raw_key))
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
        if not bool(nz_mask.any()):
            continue
        nz_ts = series.ts_event[nz_mask]
        nz_rates = series.funding_rate[nz_mask]
        nz_marks_raw = series.mark_price[nz_mask]
        marks_ok = np.isfinite(nz_marks_raw) & (nz_marks_raw > 0.0)
        if not bool(marks_ok.all()):
            needs_bar_fallback = True
            nz_marks = np.where(marks_ok, nz_marks_raw, np.nan)
        else:
            nz_marks = nz_marks_raw
        has_dups = nz_ts.size > 1 and bool(np.any(nz_ts[1:] == nz_ts[:-1]))
        parsed_entries.append((iid, nz_ts, nz_rates, nz_marks, has_dups))

    if len(parsed_entries) == 1 and not parsed_entries[0][4]:
        iid, nz_ts, nz_rates, nz_marks, _ = parsed_entries[0]
        schedule: _FundingSchedule = tuple(
            (ts_i, {iid: (rate_f, mark_f)})
            for ts_i, rate_f, mark_f in zip(
                nz_ts.tolist(), nz_rates.tolist(), nz_marks.tolist(), strict=True
            )
        )
        return schedule, needs_bar_fallback

    buckets: dict[int, dict[InstrumentId, tuple[float, float]]] = {}
    isfinite = math.isfinite
    for iid, nz_ts, nz_rates, nz_marks, has_dups in parsed_entries:
        for ts_i, rate_f, mark_f in zip(
            nz_ts.tolist(), nz_rates.tolist(), nz_marks.tolist(), strict=True
        ):
            slot = buckets.get(ts_i)
            if slot is None:
                buckets[ts_i] = {iid: (rate_f, mark_f)}
            elif not has_dups:
                slot[iid] = (rate_f, mark_f)
            else:
                prev = slot.get(iid)
                if prev is None:
                    slot[iid] = (rate_f, mark_f)
                else:
                    # Sum coincident duplicate rates for the same instrument/timestamp.
                    merged_mark = mark_f if isfinite(mark_f) else prev[1]
                    slot[iid] = (prev[0] + rate_f, merged_mark)
    return tuple(sorted(buckets.items(), key=lambda item: item[0])), needs_bar_fallback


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
        self._schedule, self._needs_bar_fallback = _build_funding_schedule(series_by_instrument)
        self._snap_ts: tuple[int, ...] | None = None
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        """Initialize all mutable simulation fields (shared by ``__init__`` and ``clone``)."""
        self._schedule_idx: int = 0
        self._next_funding_ts: int = _MAX_TS_NS
        self._next_snap_ts: int = _MAX_TS_NS
        self._sync_next_thresholds()
        self._carried_qty: dict[InstrumentId, float] = {}
        self._last_bar_close: dict[InstrumentId, float] = {}
        self._inst_meta: dict[InstrumentId, tuple[float, bool, Currency, str]] = {}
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

    def _sync_next_thresholds(self) -> None:
        idx = self._schedule_idx
        if idx >= len(self._schedule):
            self._next_funding_ts = _MAX_TS_NS
            self._next_snap_ts = _MAX_TS_NS
            return
        next_f = self._schedule[idx][0]
        self._next_funding_ts = next_f
        if not self._settle_on_carried:
            self._next_snap_ts = next_f
        elif self._snap_ts is not None:
            self._next_snap_ts = self._snap_ts[idx]
        else:
            self._next_snap_ts = _MIN_TS_NS

    def set_bar_timestamps(self, sorted_bar_ts_ns: np.ndarray | None) -> None:
        """Optionally register sorted backtest bar timestamps to skip irrelevant position snapshots.

        When provided (for bar-driven backtests without unscheduled intrabar ticks), precomputes
        for each funding bucket ``k`` the latest bar timestamp strictly preceding
        ``funding_ts[k]``. Inside ``process(ts_now)``, timestamps strictly before that snapshot
        boundary return ``None`` in O(1) without querying ``context.positions``. Passing ``None``
        disables the optimization and restores per-event position snapshotting.
        """
        if sorted_bar_ts_ns is None or not self._schedule:
            self._snap_ts = None
            self._sync_next_thresholds()
            return
        bar_ts = np.asarray(sorted_bar_ts_ns, dtype=np.int64)
        if bar_ts.ndim != 1:
            raise ValueError(f"sorted_bar_ts_ns must be a 1D array, got shape {bar_ts.shape}.")
        if bar_ts.size == 0:
            self._snap_ts = None
            self._sync_next_thresholds()
            return
        if bar_ts.size > 1 and not bool(np.all(bar_ts[1:] >= bar_ts[:-1])):
            bar_ts = np.sort(bar_ts)
        f_ts = np.fromiter(
            (item[0] for item in self._schedule),
            dtype=np.int64,
            count=len(self._schedule),
        )
        pos = np.searchsorted(bar_ts, f_ts, side="left")
        snap_arr = np.where(pos > 0, bar_ts[np.maximum(pos - 1, 0)], f_ts)
        self._snap_ts = tuple(snap_arr.tolist())
        self._sync_next_thresholds()

    def reset(self) -> None:
        self._schedule_idx = 0
        self._sync_next_thresholds()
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

    def clone(self) -> PerpFundingModule:
        """Create a fresh ``PerpFundingModule`` sharing this instance's immutable schedule."""
        inst = PerpFundingModule.__new__(PerpFundingModule)
        SimulationModule.__init__(inst)
        inst._settlement_ccy = self._settlement_ccy
        inst._settle_on_carried = self._settle_on_carried
        inst._schedule = self._schedule
        inst._needs_bar_fallback = self._needs_bar_fallback
        inst._snap_ts = self._snap_ts
        inst._init_runtime_state()
        return inst

    def pre_process(self, _data: object) -> None:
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
    ) -> tuple[float, bool, Currency, str]:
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
            self._inst_meta[inst_id] = (mult, is_inv, ccy, str(inst_id))
        return self._inst_meta.get(iid, (1.0, False, default_ccy, str(iid)))

    @staticmethod
    def _snapshot_open_positions(context: SimulationModuleContext) -> dict[InstrumentId, float]:
        out: dict[InstrumentId, float] = {}
        for pos in context.positions:
            if pos.is_open:
                sq = float(pos.signed_qty)
                if math.isfinite(sq) and sq != 0.0:
                    out[pos.instrument_id] = sq
        return out

    def _refresh_carried_qty(self, context: SimulationModuleContext) -> None:
        carried = self._carried_qty
        positions = context.positions
        if not positions:
            if carried:
                carried.clear()
            return
        carried.clear()
        isfinite = math.isfinite
        for pos in positions:
            if pos.is_open:
                sq = float(pos.signed_qty)
                if isfinite(sq) and sq != 0.0:
                    carried[pos.instrument_id] = sq

    def process(
        self,
        _ts_now: int,
        _context: SimulationModuleContext,
    ) -> list[Money] | None:
        if _ts_now < self._next_snap_ts:
            return None

        if _ts_now < self._next_funding_ts:
            if self._settle_on_carried:
                self._refresh_carried_qty(_context)
            return None

        ts_now = int(_ts_now)
        schedule = self._schedule
        n_sched = len(schedule)
        idx = self._schedule_idx

        active_qty = (
            self._carried_qty
            if self._settle_on_carried
            else self._snapshot_open_positions(_context)
        )

        ccy_totals: dict[Currency, float] | None = None
        ccy_inst_deltas: dict[Currency, dict[str, float]] | None = None
        ccy_counts: dict[Currency, int] | None = None
        isfinite = math.isfinite

        while idx < n_sched and schedule[idx][0] <= ts_now:
            _bucket_ts, bucket = schedule[idx]
            idx += 1
            if not active_qty:
                continue
            for iid, sq in active_qty.items():
                entry = bucket.get(iid)
                if entry is None:
                    continue
                rate, mark_px = entry
                if not (isfinite(mark_px) and mark_px > 0.0):
                    mark_px = self._last_bar_close.get(iid, math.nan)
                if not (isfinite(mark_px) and mark_px > 0.0):
                    continue
                mult, is_inv, ccy, iid_str = self._resolve_inst_meta(iid, _context)
                cashflow = _compute_funding_cashflow(
                    sq, mark_px, rate, multiplier=mult, is_inverse=is_inv
                )
                if not isfinite(cashflow) or cashflow == 0.0:
                    continue
                if ccy_totals is None:
                    ccy_totals = {}
                    ccy_inst_deltas = {}
                    ccy_counts = {}
                assert ccy_inst_deltas is not None and ccy_counts is not None
                ccy_totals[ccy] = ccy_totals.get(ccy, 0.0) + cashflow
                inst_map = ccy_inst_deltas.get(ccy)
                if inst_map is None:
                    ccy_inst_deltas[ccy] = {iid_str: cashflow}
                else:
                    inst_map[iid_str] = inst_map.get(iid_str, 0.0) + cashflow
                ccy_counts[ccy] = ccy_counts.get(ccy, 0) + 1

        self._schedule_idx = idx
        self._sync_next_thresholds()
        if self._settle_on_carried and ts_now >= self._next_snap_ts:
            self._refresh_carried_qty(_context)

        if not ccy_totals:
            return None

        assert ccy_inst_deltas is not None and ccy_counts is not None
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
                    amount=quantized,
                    inst_deltas=tuple(ccy_inst_deltas.get(ccy, {}).items()),
                    event_count=ccy_counts.get(ccy, 0),
                )
            )

        if not adjustments:
            return None
        self._pending = pending
        return adjustments

    def acknowledge(self, _outcomes: object) -> None:
        if not self._pending:
            return
        if not isinstance(_outcomes, Iterable):
            logger.warning("Unexpected funding acknowledge outcomes payload: %r", _outcomes)
            self._pending.clear()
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
                logger.warning(
                    "Funding adjustment failed at ts_ns=%d amount=%.6f",
                    pending_adj.ts_ns,
                    pending_adj.amount,
                )
        if batch_ts >= 0:
            self._last_settled_ts_ns = batch_ts
            self._last_batch_funding_pnl = batch_pnl
        self._pending.clear()

    def log_diagnostics(self) -> None:
        logger.debug(
            "PerpFundingModule diagnostics: settlements=%d failed=%d total_pnl=%.6f",
            self._settlement_count,
            self._failed_adjustments,
            self._total_funding_pnl,
        )


# ---------------------------------------------------------------------------
# 2. Pure Algebraic FundingLedgerFSM (for nt.paper / live funding tracking)
# ---------------------------------------------------------------------------


class FundingLedgerPhase(StrEnum):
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

    def to_dict(self) -> PendingPositionSnapshotDict:
        return {
            "cutoff_ns": int(self.cutoff_ns),
            "quantities": {sym: float(qty) for sym, qty in self.quantities},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PendingPositionSnapshot:
        raw_qty = data.get("quantities", {})
        pairs = _clean_nonzero_qty_pairs(raw_qty) if isinstance(raw_qty, Mapping) else ()
        return cls(cutoff_ns=_coerce_int(data["cutoff_ns"], "cutoff_ns"), quantities=pairs)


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

    def to_dict(self) -> FundingSettlementRecordDict:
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
    def from_dict(cls, data: Mapping[str, object]) -> FundingSettlementRecord:
        return cls(
            seq=_coerce_int(data["seq"], "seq"),
            ts_event=_coerce_int(data["ts_event"], "ts_event"),
            symbol=str(data["symbol"]),
            rate=_coerce_float(data["rate"], "rate"),
            signed_qty=_coerce_float(data["signed_qty"], "signed_qty"),
            mark_price=_coerce_float(data["mark_price"], "mark_price"),
            cashflow=_coerce_float(data["cashflow"], "cashflow"),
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
    multiplier: float = 1.0
    is_inverse: bool = False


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

    def to_dict(self) -> FundingLedgerSnapshotDict:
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
    def from_dict(cls, data: Mapping[str, object]) -> FundingLedgerSnapshot:
        raw_snaps = data.get("pending_snapshots", [])
        snaps = (
            tuple(
                sorted(
                    (
                        PendingPositionSnapshot.from_dict(item)
                        for item in raw_snaps
                        if isinstance(item, Mapping)
                    ),
                    key=lambda s: s.cutoff_ns,
                )
            )
            if isinstance(raw_snaps, list | tuple)
            else ()
        )
        raw_settled = data.get("settled_ts_by_symbol", {})
        settled_pairs: list[tuple[str, int]] = []
        if isinstance(raw_settled, Mapping):
            settled_pairs = sorted(
                (str(sym), _coerce_int(ts, "settled_ts")) for sym, ts in raw_settled.items()
            )
        cum_f = _coerce_float(data.get("cumulative_funding", 0.0), "cumulative_funding")
        if not math.isfinite(cum_f):
            raise ValueError(f"Non-finite cumulative_funding in ledger state: {cum_f!r}.")
        return cls(
            phase=_phase_for(snaps),
            watermark_ns=_coerce_int(data.get("watermark_ns", -1), "watermark_ns"),
            settlement_seq=_coerce_int(data.get("settlement_seq", 0), "settlement_seq"),
            cumulative_funding=cum_f,
            pending_snapshots=snaps,
            settled_ts_by_symbol=tuple(settled_pairs),
        )


def _coerce_int(raw: object, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        raise TypeError(f"Expected integer for {field_name}, got {raw!r}.")
    return int(raw)


def _coerce_float(raw: object, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        raise TypeError(f"Expected float for {field_name}, got {raw!r}.")
    return float(raw)


def _has_nonzero_qty(qty_map: Mapping[str, float]) -> bool:
    for raw_q in qty_map.values():
        q_f = float(raw_q)
        if math.isfinite(q_f) and q_f != 0.0:
            return True
    return False


def _clean_nonzero_qty_pairs[K](qty_map: Mapping[K, object]) -> tuple[tuple[str, float], ...]:
    items: list[tuple[str, float]] = []
    for sym, raw_q in sorted(qty_map.items(), key=lambda kv: str(kv[0])):
        if isinstance(raw_q, bool) or not isinstance(raw_q, int | float | str):
            continue
        q_f = float(raw_q)
        if math.isfinite(q_f) and q_f != 0.0:
            items.append((str(sym), q_f))
    return tuple(items)


def _upsert_settled_ts(
    settled: tuple[tuple[str, int], ...],
    symbol: str,
    ts_event: int,
) -> tuple[tuple[tuple[str, int], ...], dict[str, int]]:
    mapping = dict(settled)
    prev = mapping.get(symbol, -1)
    if ts_event > prev:
        mapping[symbol] = ts_event
        return tuple(sorted(mapping.items())), mapping
    return settled, mapping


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
    return FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT if snapshots else FundingLedgerPhase.IDLE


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

    new_settled, settled_map = _upsert_settled_ts(state.settled_ts_by_symbol, sym, ts_event)
    new_snaps = (
        _prune_settled_snapshots(state.pending_snapshots, settled_map, state.watermark_ns)
        if state.pending_snapshots
        else ()
    )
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

    mult = float(event.multiplier)
    if not math.isfinite(mult) or mult <= 0.0:
        mult = 1.0
    cashflow = _compute_funding_cashflow(
        signed_qty,
        mark_px,
        rate,
        multiplier=mult,
        is_inverse=bool(event.is_inverse),
    )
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
    has_live_positions = _has_nonzero_qty(event.current_qty)

    if not has_live_positions and not state.pending_snapshots:
        new_wm = max(state.watermark_ns, now_ns)
        return replace(state, phase=FundingLedgerPhase.IDLE, watermark_ns=new_wm), None

    # Never advance across the current hour boundary or any unsettled pending rebalance cutoff.
    safe_ns = floor_hour_ns(now_ns) - 1
    if state.pending_snapshots:
        safe_ns = min(safe_ns, state.pending_snapshots[0].cutoff_ns - 1)
    new_wm = max(state.watermark_ns, safe_ns)
    if not state.pending_snapshots:
        return replace(state, phase=FundingLedgerPhase.IDLE, watermark_ns=new_wm), None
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
    match event:
        case RebalanceCutoffEvent():
            return _handle_rebalance_cutoff(state, event)
        case FundingSettlementEvent():
            return _handle_funding_settlement(
                state,
                event,
                allow_snapshot_attribution=state.phase
                is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT,
            )
        case AdvanceClockEvent():
            return _handle_advance_clock(state, event)


class FundingLedgerFSM:
    """Thin stateful shell over pure ``step_funding_ledger`` for live/paper runtimes."""

    def __init__(
        self,
        initial_state: FundingLedgerSnapshot | None = None,
        *,
        initial_watermark_ns: int = -1,
        max_records: int | None = _DEFAULT_MAX_RECORDS,
    ) -> None:
        if max_records is not None and (
            isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1
        ):
            raise ValueError(
                f"max_records must be a positive integer or None, got {max_records!r}."
            )
        if initial_state is not None:
            self._state = initial_state
        else:
            self._state = FundingLedgerSnapshot(
                phase=FundingLedgerPhase.IDLE,
                watermark_ns=int(initial_watermark_ns),
            )
        self._records: deque[FundingSettlementRecord] = deque(maxlen=max_records)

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
        multiplier: float = 1.0,
        is_inverse: bool = False,
    ) -> FundingSettlementRecord | None:
        return self.transition(
            FundingSettlementEvent(
                ts_event=ts_event,
                symbol=symbol,
                rate=rate,
                mark_price=mark_price,
                current_qty=current_qty,
                multiplier=multiplier,
                is_inverse=is_inverse,
            )
        )

    def advance_clock(
        self,
        now_ns: int,
        current_qty: Mapping[str, float],
    ) -> None:
        self.transition(AdvanceClockEvent(now_ns=now_ns, current_qty=current_qty))

    def to_dict(self) -> FundingLedgerSnapshotDict:
        return self._state.to_dict()

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, object],
        *,
        max_records: int | None = _DEFAULT_MAX_RECORDS,
    ) -> FundingLedgerFSM:
        return cls(initial_state=FundingLedgerSnapshot.from_dict(data), max_records=max_records)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(
        cls,
        raw: str,
        *,
        max_records: int | None = _DEFAULT_MAX_RECORDS,
    ) -> FundingLedgerFSM:
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise TypeError(
                f"Expected JSON object for FundingLedgerFSM, got {type(parsed).__name__}."
            )
        return cls.from_dict(parsed, max_records=max_records)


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
    "resolve_funding_settlement_rates",
    "step_funding_ledger",
]
