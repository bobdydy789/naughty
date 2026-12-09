"""Hypothesis property tests for funding accrual, accounting conservation, and portfolio caps."""

from __future__ import annotations

import json
import math
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

import naughty as nt
from naughty.funding import (
    AdvanceClockEvent,
    FundingLedgerFSM,
    FundingLedgerPhase,
    FundingSettlementEvent,
    FundingSettlementRecord,
    RebalanceCutoffEvent,
    floor_hour_ns,
    resolve_funding_settlement_rates,
    step_funding_ledger,
)
from naughty.live import LEDGER_FILENAME, LiveLedger, LiveLedgerReader
from naughty.portfolio import (
    BarSnapshot,
    CompositePortfolioModel,
    EwmaVolTargetAllocator,
    EwmaVolTargetConfig,
    PortfolioContext,
    SleeveSpec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_MIN_NS = 60 * 1_000_000_000
_HOUR_NS = 3_600 * 1_000_000_000
_DAY_NS = 86_400 * 1_000_000_000
_T0_DT = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
_T0_NS = int(_T0_DT.timestamp() * 1_000_000_000)


class _ConstSleeve:
    """Minimal PortfolioModel emitting predetermined weight maps step by step."""

    def __init__(self, schedule: Sequence[Mapping[str, float]]) -> None:
        self._schedule = [dict(w) for w in schedule]
        self._idx = 0

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, bars, aux

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        del ctx
        if not self._schedule:
            return {}
        idx = min(self._idx, len(self._schedule) - 1)
        self._idx += 1
        return dict(self._schedule[idx])

    def save_state(self) -> dict[str, Any]:
        return {"idx": self._idx}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self._idx = int(state.get("idx", 0))

    def reset(self) -> None:
        self._idx = 0


def _make_ctx(
    ts_event: int,
    symbols: tuple[str, ...],
    active_mask: Mapping[str, bool],
) -> PortfolioContext:
    closes = dict.fromkeys(symbols, 100.0)
    bars = {s: BarSnapshot(100.0, 101.0, 99.0, 100.0, 10.0) for s in symbols}
    return PortfolioContext(
        ts_event=ts_event,
        symbols=symbols,
        close=closes,
        volume=dict.fromkeys(symbols, 10.0),
        aux={s: {} for s in symbols},
        positions=dict.fromkeys(symbols, 0.0),
        actual_weights=dict.fromkeys(symbols, 0.0),
        equity=100_000.0,
        active_mask=dict(active_mask),
        bars=bars,
        bar_history={},
    )


# ---------------------------------------------------------------------------
# 1. Hourly & Sub-Hourly Funding Settlement Resolution Properties
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    tf_hours=st.sampled_from([1, 2, 4, 8, 24]),
    rates=st.lists(
        st.one_of(
            st.floats(min_value=-0.05, max_value=0.05, allow_nan=False, allow_infinity=False),
            st.just(0.0),
            st.just(float("nan")),
        ),
        min_size=1,
        max_size=24,
    ),
)
def test_prop_hourly_and_multihour_funding_rates_preserved_without_mutation(
    tf_hours: int,
    rates: list[float],
) -> None:
    """Hourly and multi-hour timeframes preserve per-bar funding rates as a fresh copy."""
    tf_ns = tf_hours * _HOUR_NS
    ts = np.array([_T0_NS + (i + 1) * tf_ns for i in range(len(rates))], dtype=np.int64)
    rate_arr = np.array(rates, dtype=np.float64)
    rate_snapshot = rate_arr.copy()

    resolved = resolve_funding_settlement_rates(ts, rate_arr, timeframe_ns=tf_ns)
    assert resolved is not None
    assert resolved is not rate_arr
    np.testing.assert_array_equal(resolved, rate_snapshot)
    np.testing.assert_array_equal(rate_arr, rate_snapshot)


@settings(max_examples=80, deadline=None)
@given(
    step_min=st.sampled_from([1, 5, 15, 30, 45]),
    start_offset_min=st.integers(min_value=1, max_value=59),
    n_bars=st.integers(min_value=1, max_value=90),
    drop_every=st.sampled_from([0, 60, 12]),
    rate=st.floats(min_value=-0.02, max_value=0.02, allow_nan=False, allow_infinity=False).filter(
        lambda r: abs(r) >= 1e-6
    ),
    data=st.data(),
)
def test_prop_subhourly_continuous_funding_settles_at_most_once_per_crossed_hour(
    step_min: int,
    start_offset_min: int,
    n_bars: int,
    drop_every: int,
    rate: float,
    data: st.DataObject,
) -> None:
    """Sub-hourly continuous funding never over-settles within a UTC hour and is perm-invariant."""
    tf_ns = step_min * _MIN_NS
    minutes = [start_offset_min + i * step_min for i in range(n_bars)]
    if drop_every > 0 and len(minutes) > 2:
        # Optionally drop exact :00 bars to verify causal gap-crossing fallback
        filtered = [m for m in minutes if (m % drop_every) != 0]
        if filtered:
            minutes = filtered
    ts = np.array([_T0_NS + m * _MIN_NS for m in minutes], dtype=np.int64)
    rates = np.full(ts.shape[0], rate, dtype=np.float64)

    resolved = resolve_funding_settlement_rates(ts, rates, timeframe_ns=tf_ns)
    assert resolved is not None
    nz_idx = np.flatnonzero(resolved != 0.0)

    # Invariant 1: Every settled bar has its exact rate; non-settled bars are 0.0.
    if nz_idx.size > 0:
        np.testing.assert_allclose(resolved[nz_idx], rate, rtol=0.0, atol=0.0)
    # Invariant 2: At most one settlement per UTC hour bucket (no 60x/12x over-settlement).
    settled_hours = ts[nz_idx] // _HOUR_NS
    assert np.unique(settled_hours).size == settled_hours.size

    # Invariant 3: Single-bar slice settles iff (ts - tf_ns, ts] crosses a :00 UTC boundary.
    if ts.size == 1:
        crosses_hour = (int(ts[0]) // _HOUR_NS) > ((int(ts[0]) - tf_ns) // _HOUR_NS)
        if crosses_hour:
            assert nz_idx.tolist() == [0]
        else:
            assert nz_idx.size == 0

    # Invariant 4: Permutation invariance on unsorted inputs.
    perm = np.asarray(data.draw(st.permutations(range(ts.size))), dtype=np.intp)
    resolved_perm = resolve_funding_settlement_rates(ts[perm], rates[perm], timeframe_ns=tf_ns)
    assert resolved_perm is not None
    np.testing.assert_array_equal(resolved_perm, resolved[perm])

    # Invariant 5: Explicit settlement array always takes precedence verbatim.
    explicit = np.zeros(ts.size, dtype=np.float64)
    explicit[0] = -rate
    resolved_exp = resolve_funding_settlement_rates(
        ts, rates, timeframe_ns=tf_ns, explicit_settlement=explicit
    )
    assert resolved_exp is not None
    np.testing.assert_array_equal(resolved_exp, explicit)


@settings(max_examples=50, deadline=None)
@given(
    n_hours=st.integers(min_value=1, max_value=4),
    offsets=st.lists(st.integers(min_value=1, max_value=11), min_size=4, max_size=4),
    event_rates=st.lists(
        st.floats(min_value=-0.02, max_value=0.02, allow_nan=False, allow_infinity=False).filter(
            lambda r: abs(r) >= 1e-6
        ),
        min_size=4,
        max_size=4,
    ),
)
def test_prop_subhourly_sparse_off_hour_schedule_preserved(
    n_hours: int,
    offsets: list[int],
    event_rates: list[float],
) -> None:
    """Pre-masked sparse schedules (<=1 event/closed hour with explicit 0.0 peers) are preserved."""
    step_ns = 5 * _MIN_NS
    n_bars = n_hours * 12
    ts = np.array([_T0_NS + (i + 1) * step_ns for i in range(n_bars)], dtype=np.int64)
    rates = np.zeros(n_bars, dtype=np.float64)
    expected_idx: list[int] = []
    for h in range(n_hours):
        idx = h * 12 + (offsets[h] - 1)
        rates[idx] = event_rates[h]
        expected_idx.append(idx)

    resolved = resolve_funding_settlement_rates(ts, rates, timeframe_ns=step_ns)
    assert resolved is not None
    np.testing.assert_array_equal(resolved, rates)
    assert np.flatnonzero(resolved != 0.0).tolist() == expected_idx


# ---------------------------------------------------------------------------
# 2. Funding Cashflow Sign Conventions & FundingLedgerFSM Properties
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    signed_qty=st.floats(
        min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False
    ).filter(lambda q: abs(q) >= 1e-4),
    mark_price=st.floats(min_value=0.5, max_value=100_000.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False, allow_infinity=False).filter(
        lambda r: abs(r) >= 1e-6
    ),
    multiplier=st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
    is_inverse=st.booleans(),
)
def test_prop_funding_cashflow_sign_conventions_and_antisymmetry(
    signed_qty: float,
    mark_price: float,
    rate: float,
    multiplier: float,
    is_inverse: bool,
) -> None:
    """Long pays positive funding, short receives positive funding; flipping sign negates flow."""
    ts = _T0_NS + _HOUR_NS
    fsm = FundingLedgerFSM(initial_watermark_ns=_T0_NS)
    rec = fsm.settle(
        ts_event=ts,
        symbol="BTC",
        rate=rate,
        mark_price=mark_price,
        current_qty={"BTC": signed_qty},
        multiplier=multiplier,
        is_inverse=is_inverse,
    )
    assert rec is not None

    unit_notional = (multiplier / mark_price) if is_inverse else (mark_price * multiplier)
    expected = -signed_qty * unit_notional * rate
    assert math.isclose(rec.cashflow, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Strict sign convention: sign(cashflow) == -sign(signed_qty * rate)
    if signed_qty * rate > 0.0:
        assert rec.cashflow < 0.0
    else:
        assert rec.cashflow > 0.0

    # Antisymmetry under flipping position side or funding rate sign
    rec_flip_qty = FundingLedgerFSM(initial_watermark_ns=_T0_NS).settle(
        ts_event=ts,
        symbol="BTC",
        rate=rate,
        mark_price=mark_price,
        current_qty={"BTC": -signed_qty},
        multiplier=multiplier,
        is_inverse=is_inverse,
    )
    rec_flip_rate = FundingLedgerFSM(initial_watermark_ns=_T0_NS).settle(
        ts_event=ts,
        symbol="BTC",
        rate=-rate,
        mark_price=mark_price,
        current_qty={"BTC": signed_qty},
        multiplier=multiplier,
        is_inverse=is_inverse,
    )
    assert rec_flip_qty is not None and rec_flip_rate is not None
    assert math.isclose(rec_flip_qty.cashflow, -rec.cashflow, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rec_flip_rate.cashflow, -rec.cashflow, rel_tol=1e-12, abs_tol=1e-12)


_SYM_ST = st.sampled_from(["BTC", "ETH", "SOL"])
_QTY_MAP_ST = st.dictionaries(
    keys=_SYM_ST,
    values=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    max_size=3,
)
_FSM_OP_ST = st.one_of(
    st.tuples(
        st.just("cutoff"),
        st.integers(min_value=1, max_value=8),
        _QTY_MAP_ST,
    ),
    st.tuples(
        st.just("settle"),
        st.integers(min_value=0, max_value=8),
        _SYM_ST,
        st.floats(min_value=-0.01, max_value=0.01, allow_nan=False, allow_infinity=False),
        st.floats(min_value=10.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        _QTY_MAP_ST,
    ),
    st.tuples(
        st.just("clock"),
        st.integers(min_value=1, max_value=9),
        st.integers(min_value=0, max_value=3599),
        _QTY_MAP_ST,
    ),
)


@settings(max_examples=70, deadline=None)
@given(ops=st.lists(_FSM_OP_ST, min_size=1, max_size=25))
def test_prop_funding_ledger_fsm_conservation_idempotency_and_json_roundtrip(
    ops: list[tuple[Any, ...]],
) -> None:
    """FundingLedgerFSM satisfies algebraic phase, watermark, idempotency, and JSON invariants."""
    fsm = FundingLedgerFSM(initial_watermark_ns=_T0_NS)
    emitted: list[FundingSettlementRecord] = []
    prev_watermark = fsm.state.watermark_ns

    for op in ops:
        kind = op[0]
        if kind == "cutoff":
            _, hour_idx, pre_qty = op
            fsm.record_rebalance_cutoff(_T0_NS + hour_idx * _HOUR_NS, pre_qty)
        elif kind == "settle":
            _, hour_idx, sym, rate, mark_px, cur_qty = op
            ts_ev = _T0_NS + hour_idx * _HOUR_NS
            before_state = fsm.state
            matched_snap = (
                next(
                    (snap for snap in before_state.pending_snapshots if ts_ev <= snap.cutoff_ns),
                    None,
                )
                if before_state.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
                else None
            )
            rec = fsm.settle(
                ts_event=ts_ev,
                symbol=sym,
                rate=rate,
                mark_price=mark_px,
                current_qty=cur_qty,
            )
            stale_sym = ts_ev <= before_state.settled_ts_for(sym)
            stale_wm = matched_snap is None and ts_ev <= before_state.watermark_ns
            if stale_sym or stale_wm:
                assert rec is None
                assert fsm.state == before_state
            else:
                expected_qty = (
                    matched_snap.qty_for(sym)
                    if matched_snap is not None
                    else float(cur_qty.get(sym, 0.0))
                )
                if expected_qty == 0.0:
                    assert rec is None
                else:
                    assert rec is not None
                    assert rec.attributed_via_snapshot is (matched_snap is not None)
                    assert rec.signed_qty == expected_qty
                    expected_cf = -expected_qty * mark_px * rate
                    assert math.isclose(rec.cashflow, expected_cf, rel_tol=1e-11, abs_tol=1e-11)
                    emitted.append(rec)
                    # Duplicate settlement of same (symbol, ts_event) must be strictly idempotent
                    dup_state, dup_rec = step_funding_ledger(
                        fsm.state,
                        FundingSettlementEvent(ts_ev, sym, rate, mark_px, cur_qty),
                    )
                    assert dup_rec is None
                    assert dup_state == fsm.state
        else:
            _, hour_idx, sec_off, cur_qty = op
            now_ns = _T0_NS + hour_idx * _HOUR_NS + sec_off * 1_000_000_000
            fsm.advance_clock(now_ns, cur_qty)
            assert floor_hour_ns(now_ns) == _T0_NS + hour_idx * _HOUR_NS

        # Invariant 1: Phase matches presence of pending snapshots
        expected_phase = (
            FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
            if fsm.pending_snapshots
            else FundingLedgerPhase.IDLE
        )
        assert fsm.phase is expected_phase

        # Invariant 2: Watermark is monotonically non-decreasing and never crosses pending cutoff
        assert fsm.state.watermark_ns >= prev_watermark
        prev_watermark = fsm.state.watermark_ns
        if fsm.pending_snapshots:
            assert fsm.state.watermark_ns < fsm.pending_snapshots[0].cutoff_ns

        # Invariant 3: Exact cumulative conservation across all emitted records
        assert fsm.settlement_seq == len(emitted)
        assert math.isclose(
            fsm.cumulative_funding,
            sum(r.cashflow for r in emitted),
            rel_tol=1e-11,
            abs_tol=1e-11,
        )

    # Invariant 4: Strict RFC 8259 JSON round-trip preserves exact state
    encoded = fsm.to_json()
    json.loads(encoded)
    restored = FundingLedgerFSM.from_json(encoded)
    assert restored.state == fsm.state
    # Also verify pure step_funding_ledger agrees on a follow-up event
    next_a, rec_a = step_funding_ledger(
        fsm.state, RebalanceCutoffEvent(_T0_NS + 12 * _HOUR_NS, {"BTC": 1.0})
    )
    next_b, rec_b = step_funding_ledger(
        restored.state, RebalanceCutoffEvent(_T0_NS + 12 * _HOUR_NS, {"BTC": 1.0})
    )
    assert rec_a is None and rec_b is None
    assert next_a == next_b
    adv_a, _ = step_funding_ledger(next_a, AdvanceClockEvent(_T0_NS + 13 * _HOUR_NS, {}))
    adv_b, _ = step_funding_ledger(next_b, AdvanceClockEvent(_T0_NS + 13 * _HOUR_NS, {}))
    assert adv_a == adv_b


# ---------------------------------------------------------------------------
# 3. End-to-End Backtest & LiveLedger Accounting Conservation Properties
# ---------------------------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(
    side=st.sampled_from(["long", "short"]),
    qty=st.sampled_from([0.5, 1.0, 2.0]),
    entry_bar=st.integers(min_value=0, max_value=2),
    exit_offset=st.integers(min_value=1, max_value=4),
    close_if_end=st.booleans(),
    price_deltas=st.lists(
        st.integers(min_value=-5, max_value=5),
        min_size=8,
        max_size=8,
    ),
    funding_bps=st.lists(
        st.integers(min_value=-40, max_value=40),
        min_size=8,
        max_size=8,
    ),
    taker_bps=st.sampled_from([0, 4, 10]),
)
def test_prop_backtest_perp_accounting_conservation(
    side: Literal["long", "short"],
    qty: float,
    entry_bar: int,
    exit_offset: int,
    close_if_end: bool,
    price_deltas: list[int],
    funding_bps: list[int],
    taker_bps: int,
) -> None:
    """In perp backtests: initial + gross_pnl - fees + funding == final_equity (open or closed)."""
    n_bars = len(price_deltas)
    exit_bar = entry_bar + exit_offset if close_if_end else n_bars + 5
    prices: list[float] = []
    px = 100.0
    for d in price_deltas:
        px = max(20.0, px + float(d))
        prices.append(px)
    rates = [bps_val * 1e-4 for bps_val in funding_bps]

    enter_sig = [1.0 if i == entry_bar else 0.0 for i in range(n_bars)]
    exit_sig = [1.0 if i == exit_bar else 0.0 for i in range(n_bars)]
    ts_list = [_T0_DT + timedelta(hours=i + 1) for i in range(n_bars)]
    df = pl.DataFrame(
        {
            "timestamp": ts_list,
            "open": prices,
            "high": [p + 1.0 for p in prices],
            "low": [max(1.0, p - 1.0) for p in prices],
            "close": prices,
            "volume": [100.0] * n_bars,
            "funding": rates,
            "enter_sig": enter_sig,
            "exit_sig": exit_sig,
        }
    )

    base_strat = nt.Strategy(f"prop_acct_{side}")
    strat = (
        base_strat.long(enter=nt.stream("enter_sig") > 0.5, exit=nt.stream("exit_sig") > 0.5)
        if side == "long"
        else base_strat.short(enter=nt.stream("enter_sig") > 0.5, exit=nt.stream("exit_sig") > 0.5)
    ).size(qty=qty)

    capital = 10_000.0
    fee_rate = taker_bps * 1e-4
    fees = nt.Fees(maker=fee_rate, taker=fee_rate)

    res_funded = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=capital,
        fees=fees,
        settle_funding=True,
    )
    res_unfunded = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=capital,
        fees=fees,
        settle_funding=False,
    )

    signed_qty = qty if side == "long" else -qty
    # Carried-position funding settles on bars after entry_bar up to min(exit_bar, n_bars - 1)
    last_carried = min(exit_bar, n_bars - 1)
    expected_funding = sum(
        -signed_qty * prices[i] * rates[i] for i in range(entry_bar + 1, last_carried + 1)
    )
    assert math.isclose(
        float(res_funded.metrics["total_funding_pnl"]),
        expected_funding,
        rel_tol=1e-5,
        abs_tol=1e-4,
    )

    # Gross price PnL (realized if closed, unrealized if open) and taker commissions
    entry_px = prices[entry_bar]
    if close_if_end and exit_bar < n_bars:
        exit_px = prices[exit_bar]
        gross_pnl = signed_qty * (exit_px - entry_px)
        total_fees = fee_rate * qty * (entry_px + exit_px)
        realized_net = gross_pnl - total_fees
        unrealized = 0.0
    else:
        gross_pnl = 0.0
        total_fees = fee_rate * qty * entry_px
        realized_net = -total_fees
        unrealized = signed_qty * (prices[-1] - entry_px)

    # Conservation identity: capital + realized_pnl + unrealized_pnl + funding == final_equity
    # Equivalently: capital + gross_price_pnl + unrealized_pnl - fees + funding == final_equity
    expected_equity = capital + realized_net + unrealized + expected_funding
    assert math.isclose(res_funded.final_equity, expected_equity, rel_tol=1e-6, abs_tol=1e-3)
    assert math.isclose(
        res_funded.final_equity - res_unfunded.final_equity,
        float(res_funded.metrics["total_funding_pnl"]),
        rel_tol=1e-5,
        abs_tol=1e-3,
    )
    # Equity curve endpoint matches final_equity
    assert math.isclose(
        float(res_funded.equity_curve()["equity"][-1]),
        res_funded.final_equity,
        rel_tol=1e-6,
        abs_tol=1e-3,
    )


_CLOSED_TRADE_ST = st.tuples(
    st.sampled_from(["LONG", "SHORT"]),
    st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=10.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=10.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
)
_OPEN_POS_ST = st.tuples(
    st.sampled_from(["LONG", "SHORT"]),
    st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=10.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=10.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
)


@settings(max_examples=30, deadline=None)
@given(
    capital=st.floats(
        min_value=1_000.0, max_value=100_000.0, allow_nan=False, allow_infinity=False
    ),
    closed_trades=st.lists(_CLOSED_TRADE_ST, min_size=0, max_size=5),
    open_positions=st.lists(_OPEN_POS_ST, min_size=0, max_size=3),
    funding_flows=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=0,
        max_size=5,
    ),
)
def test_prop_live_ledger_accounting_conservation(
    capital: float,
    closed_trades: list[tuple[str, float, float, float, float]],
    open_positions: list[tuple[str, float, float, float, float]],
    funding_flows: list[float],
) -> None:
    """LiveLedger conserves capital + gross_realized + unrealized - fees + funding == equity."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / LEDGER_FILENAME
        expected_gross_closed = 0.0
        expected_unrealized = 0.0
        expected_fees = 0.0
        expected_funding = 0.0

        with LiveLedger(db_path) as ledger:
            ledger.record_session_start(
                run_name="prop-acct",
                mode="paper",
                strategy_name="prop",
                trader_id="NAUGHTY-PROP",
                timeframe="1h",
                environment="mainnet",
                symbols=("BTC", "ETH", "SOL"),
                initial_capital=capital,
                started_at_ns=_T0_NS,
            )
            for idx, (side, qty, open_px, close_px, comm) in enumerate(closed_trades):
                signed = qty if side == "LONG" else -qty
                gross = signed * (close_px - open_px)
                realized = gross - comm
                expected_gross_closed += gross
                expected_fees += comm
                t_open = _T0_NS + (idx * 2 + 1) * _HOUR_NS
                t_close = _T0_NS + (idx * 2 + 2) * _HOUR_NS
                ledger.record_fill(
                    event_id=f"ev-c-{idx}",
                    trade_id=f"tr-c-{idx}",
                    client_order_id=f"o-c-{idx}",
                    venue_order_id=f"v-c-{idx}",
                    position_id=f"P-C-{idx}",
                    instrument_id="BTC-USD-PERP.HYPERLIQUID",
                    symbol="BTC",
                    side="BUY" if side == "LONG" else "SELL",
                    order_type="MARKET",
                    liquidity_side="TAKER",
                    qty=qty,
                    price=open_px,
                    commission=comm,
                    commission_currency="USDC",
                    ts_event=t_open,
                )
                ledger.close_position(
                    position_id=f"P-C-{idx}",
                    instrument_id="BTC-USD-PERP.HYPERLIQUID",
                    symbol="BTC",
                    side=side,
                    qty=qty,
                    avg_px_open=open_px,
                    avg_px_close=close_px,
                    realized_pnl=realized,
                    commission=comm,
                    ts_opened=t_open,
                    ts_closed=t_close,
                )

            syms = ("BTC", "ETH", "SOL")
            for idx, (side, qty, open_px, mark_px, comm) in enumerate(open_positions):
                sym = syms[idx]
                signed = qty if side == "LONG" else -qty
                expected_unrealized += signed * (mark_px - open_px)
                expected_fees += comm
                ts_o = _T0_NS + (20 + idx) * _HOUR_NS
                ledger.record_fill(
                    event_id=f"ev-o-{idx}",
                    trade_id=f"tr-o-{idx}",
                    client_order_id=f"o-o-{idx}",
                    venue_order_id=f"v-o-{idx}",
                    position_id=f"P-O-{idx}",
                    instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
                    symbol=sym,
                    side="BUY" if side == "LONG" else "SELL",
                    order_type="MARKET",
                    liquidity_side="TAKER",
                    qty=qty,
                    price=open_px,
                    commission=comm,
                    commission_currency="USDC",
                    ts_event=ts_o,
                )
                ledger.upsert_position(
                    position_id=f"P-O-{idx}",
                    instrument_id=f"{sym}-USD-PERP.HYPERLIQUID",
                    symbol=sym,
                    side=side,
                    qty=qty,
                    signed_qty=signed,
                    avg_px_open=open_px,
                    mark_px=mark_px,
                    realized_pnl=-comm,
                    commission=comm,
                    ts_opened=ts_o,
                    ts_updated=ts_o,
                )

            for idx, cf in enumerate(funding_flows):
                expected_funding += cf
                ledger.record_funding(
                    FundingSettlementRecord(
                        seq=idx + 1,
                        ts_event=_T0_NS + (30 + idx) * _HOUR_NS,
                        symbol="BTC",
                        rate=0.0001,
                        signed_qty=1.0,
                        mark_price=100.0,
                        cashflow=cf,
                        attributed_via_snapshot=False,
                    )
                )

            expected_net = (
                expected_gross_closed - expected_fees + expected_unrealized + expected_funding
            )
            cur_r, cur_u, cur_f, cur_open = ledger.current_pnl_totals()
            assert cur_open == len(open_positions)
            assert math.isclose(cur_u, expected_unrealized, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(cur_f, expected_funding, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(cur_r + cur_u + cur_f, expected_net, rel_tol=1e-9, abs_tol=1e-9)

            # Query report BEFORE recording any equity snapshot so equity is derived from SQL tables
            with LiveLedgerReader(db_path) as rdr_live:
                rep_derived = rdr_live.query_report()
                for tr in rep_derived.trades:
                    assert math.isclose(
                        tr.gross_pnl - tr.commission, tr.net_pnl, rel_tol=1e-9, abs_tol=1e-9
                    )
                assert math.isclose(
                    rep_derived.summary.fees, expected_fees, rel_tol=1e-9, abs_tol=1e-9
                )
                assert math.isclose(
                    rep_derived.summary.unrealized_pnl,
                    expected_unrealized,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )
                assert math.isclose(
                    rep_derived.summary.funding_pnl, expected_funding, rel_tol=1e-9, abs_tol=1e-9
                )
                assert math.isclose(
                    rep_derived.summary.net_pnl, expected_net, rel_tol=1e-9, abs_tol=1e-9
                )
                assert math.isclose(
                    rep_derived.summary.capital + rep_derived.summary.net_pnl,
                    capital + expected_net,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )
                # Before any equity snapshot, report equity reflects session_meta.last_equity
                assert math.isclose(rep_derived.summary.equity, capital, rel_tol=1e-9, abs_tol=1e-9)

            # Mark-to-market price shift updates SQL unrealized PnL & derived equity consistently
            if open_positions:
                shifted_marks = {
                    syms[idx]: open_positions[idx][3] * 1.05 for idx in range(len(open_positions))
                }
                updated = ledger.update_mark_prices(
                    shifted_marks, ts_updated=_T0_NS + 39 * _HOUR_NS
                )
                assert updated == len(open_positions)
                expected_unrealized = sum(
                    (qty if side == "LONG" else -qty) * (mark_px * 1.05 - open_px)
                    for side, qty, open_px, mark_px, _ in open_positions
                )
                expected_net = (
                    expected_gross_closed - expected_fees + expected_unrealized + expected_funding
                )
                cur_r, cur_u, cur_f, _ = ledger.current_pnl_totals()
                assert math.isclose(cur_u, expected_unrealized, rel_tol=1e-9, abs_tol=1e-9)
                assert math.isclose(cur_r + cur_u + cur_f, expected_net, rel_tol=1e-9, abs_tol=1e-9)

            ledger.record_equity_snapshot(
                ts_event=_T0_NS + 40 * _HOUR_NS,
                equity=capital + cur_r + cur_u + cur_f,
            )

        with LiveLedgerReader(db_path) as rdr:
            rep = rdr.query_report()
            assert math.isclose(
                rep.summary.unrealized_pnl, expected_unrealized, rel_tol=1e-9, abs_tol=1e-9
            )
            assert math.isclose(rep.summary.net_pnl, expected_net, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(
                rep.summary.capital + rep.summary.net_pnl,
                rep.summary.equity,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )


# ---------------------------------------------------------------------------
# 4. Portfolio Allocation Weight, Cap, Pause & Vol-Target Conservation
# ---------------------------------------------------------------------------


_WEIGHT_ST = st.one_of(
    st.just(0.0),
    st.floats(
        min_value=-1.5,
        max_value=1.5,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ).filter(lambda x: abs(x) >= 1e-6),
)
_SCALE_ST = st.one_of(
    st.just(0.0),
    st.floats(
        min_value=1e-6,
        max_value=2.0,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
)
_OPT_CAP_ST = st.one_of(
    st.none(),
    st.just(0.0),
    st.floats(
        min_value=1e-6,
        max_value=1.5,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
)


@settings(max_examples=100, deadline=None)
@given(
    sleeve_tables=st.lists(
        st.tuples(
            _SCALE_ST,
            st.dictionaries(
                keys=st.sampled_from(["BTC", "ETH", "SOL", "AVAX"]),
                values=_WEIGHT_ST,
                max_size=4,
            ),
            st.dictionaries(
                keys=st.sampled_from(["BTC", "ETH", "SOL", "AVAX"]),
                values=_WEIGHT_ST,
                max_size=4,
            ),
        ),
        min_size=1,
        max_size=4,
    ),
    active_flags=st.lists(st.booleans(), min_size=4, max_size=4),
    max_long=_OPT_CAP_ST,
    max_short=_OPT_CAP_ST,
    max_gross=_OPT_CAP_ST,
    cap_mode=st.sampled_from(["sleeve_gross", "net"]),
)
def test_prop_composite_weight_caps_leverage_and_pause_conservation(
    sleeve_tables: list[tuple[float, dict[str, float], dict[str, float]]],
    active_flags: list[bool],
    max_long: float | None,
    max_short: float | None,
    max_gross: float | None,
    cap_mode: Literal["sleeve_gross", "net"],
) -> None:
    """CompositePortfolioModel enforces active mask, per-symbol caps, gross cap, and pause."""
    syms = ("BTC", "ETH", "SOL", "AVAX")
    active_mask = dict(zip(syms, active_flags, strict=True))
    specs = [
        SleeveSpec(f"s{i}", _ConstSleeve([w0, w1]), weight_scale=scale)
        for i, (scale, w0, w1) in enumerate(sleeve_tables)
    ]
    comp = CompositePortfolioModel(
        specs,
        base_timeframe="1m",
        max_long_weight_per_symbol=max_long,
        max_short_weight_per_symbol=max_short,
        max_gross_leverage=max_gross,
        cap_mode=cap_mode,
    )

    out0 = comp.target_weights(_make_ctx(_T0_NS, syms, active_mask))

    # Invariant 1: Finite, non-zero, respects active_mask
    for sym, w in out0.items():
        assert math.isfinite(w) and w != 0.0
        assert active_mask.get(sym, False) is True

    # Invariant 2: Per-symbol long/short caps hold (tightened only if gross leverage shrinks)
    for w in out0.values():
        if max_long is not None:
            assert w <= max_long + 1e-11
        if max_short is not None:
            assert w >= -max_short - 1e-11

    # Invariant 3: Gross leverage cap conservation
    gross0 = sum(abs(w) for w in out0.values())
    if max_gross is not None:
        if max_gross == 0.0:
            assert dict(out0) == {}
        else:
            assert gross0 <= max_gross + 1e-11

    # Invariant 4: Algebraic cap_mode reference verification
    expected_pre_lev: dict[str, float] = {}
    for sym in syms:
        if not active_mask[sym]:
            continue
        long_sum = 0.0
        short_sum = 0.0
        for scale, w0, _ in sleeve_tables:
            scaled = w0.get(sym, 0.0) * scale
            if scaled > 0.0:
                long_sum += scaled
            elif scaled < 0.0:
                short_sum += scaled
        if cap_mode == "sleeve_gross":
            if max_long is not None:
                long_sum = min(long_sum, max_long)
            if max_short is not None:
                short_sum = max(short_sum, -max_short)
            net = long_sum + short_sum
        else:
            net = long_sum + short_sum
            if max_long is not None:
                net = min(net, max_long)
            if max_short is not None:
                net = max(net, -max_short)
        if net != 0.0:
            expected_pre_lev[sym] = net

    pre_gross = sum(abs(w) for w in expected_pre_lev.values())
    if max_gross is not None and pre_gross > max_gross:
        if max_gross == 0.0:
            expected = {}
        else:
            factor = max_gross / pre_gross
            expected = {k: v * factor for k, v in expected_pre_lev.items()}
    else:
        expected = expected_pre_lev

    assert set(out0) == set(expected)
    for sym, exp_w in expected.items():
        assert math.isclose(out0[sym], exp_w, rel_tol=1e-11, abs_tol=1e-11)

    # Invariant 5: Exit-only pause gate never increases |sleeve_w|, flips sign, or opens flat symbol
    prev_sleeves = {name: dict(wmap) for name, wmap in comp.sleeve_weights.items()}
    comp.paused = True
    comp.target_weights(_make_ctx(_T0_NS + _MIN_NS, syms, active_mask))
    for name, cur_wmap in comp.sleeve_weights.items():
        prev_wmap = prev_sleeves[name]
        for sym in prev_wmap.keys() | cur_wmap.keys():
            pw = prev_wmap.get(sym, 0.0)
            cw = cur_wmap.get(sym, 0.0)
            assert abs(cw) <= abs(pw) + 1e-12
            assert pw * cw >= -1e-15
            if pw == 0.0:
                assert cw == 0.0


@settings(max_examples=70, deadline=None)
@given(
    target_vol=st.floats(min_value=0.05, max_value=0.50, allow_nan=False, allow_infinity=False),
    mix_a=st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False),
    mix_b=st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_scale=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    max_scale=st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
    max_total_scale=st.one_of(
        st.none(),
        st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    ),
    daily_rets=st.lists(
        st.tuples(
            st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
        ),
        min_size=5,
        max_size=12,
    ),
)
def test_prop_ewma_vol_target_allocator_bounds_causality_and_vol_target(
    target_vol: float,
    mix_a: float,
    mix_b: float,
    min_scale: float,
    max_scale: float,
    max_total_scale: float | None,
    daily_rets: list[tuple[float, float]],
) -> None:
    """EwmaVolTargetAllocator obeys warmup, causality, scale bounds, and ex-ante vol target."""
    cfg = EwmaVolTargetConfig(
        target_vol=target_vol,
        sleeve_mix={"a": mix_a, "b": mix_b},
        fast_halflife_days=3.0,
        slow_halflife_days=10.0,
        winsor_sigma=None,
        min_days=3,
        min_scale=min_scale,
        max_scale=max_scale,
        max_total_scale=max_total_scale,
    )
    alloc = EwmaVolTargetAllocator(cfg)
    base = {"a": 0.6, "b": 0.4}

    for day_i, (ra, rb) in enumerate(daily_rets):
        day_close = _T0_NS + (day_i + 1) * _DAY_NS
        if day_i < cfg.min_days:
            # Before min_days completed, scales equal base_scales verbatim
            pre_scales = alloc.sleeve_scales(day_close - _HOUR_NS, ("a", "b"), base)
            assert pre_scales == base
        alloc.update_step(day_close, {"a": ra, "b": rb})

    final_ts = _T0_NS + len(daily_rets) * _DAY_NS
    scales = alloc.sleeve_scales(final_ts, ("a", "b"), base)

    # Strict causality: intraday shock before next midnight cannot change scales
    alloc.update_step(final_ts + _HOUR_NS, {"a": 0.15, "b": -0.15})
    assert alloc.sleeve_scales(final_ts + _HOUR_NS, ("a", "b"), base) == scales

    # Bound invariants
    for s_val in scales.values():
        assert math.isfinite(s_val) and s_val >= 0.0
        assert s_val <= max_scale + 1e-12
    total_scale = sum(scales.values())
    if max_total_scale is not None:
        assert total_scale <= max_total_scale + 1e-11
    else:
        for s_val in scales.values():
            assert s_val >= min_scale - 1e-12

    # When no clamp binds, ex-ante annualized portfolio volatility equals target_vol
    sa, sb = scales["a"], scales["b"]
    unclamped = (
        (min_scale + 1e-9 < sa < max_scale - 1e-9)
        and (min_scale + 1e-9 < sb < max_scale - 1e-9)
        and (max_total_scale is None or total_scale < max_total_scale - 1e-9)
    )
    if unclamped:
        vols = alloc.annualized_vols()
        corr = alloc.correlation_matrix()
        va, vb = vols["a"], vols["b"]
        rho = corr["a"]["b"]
        port_vol = math.sqrt(
            max(0.0, (sa * va) ** 2 + (sb * vb) ** 2 + 2.0 * rho * sa * va * sb * vb)
        )
        assert math.isclose(port_vol, target_vol, rel_tol=1e-7, abs_tol=1e-9)
