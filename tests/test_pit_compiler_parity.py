"""Behavioral, OMS, portfolio, and 3-way parity tests for PIT Universe & Compiler."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

import naughty as nt
from conftest import DAY_NS, HOUR_NS, T0_NS, make_bars, make_linear_perp, run_engine
from naughty.compiler import LifecycleState
from naughty.compiler.precompute import _eval_rolling_median_vectorized
from naughty.compiler.tape import BarStateSnapshot, UniverseCohortPhase, UniverseCohortState
from naughty.expr import close, volume
from naughty.portfolio import (
    BarSnapshot,
    CompositePortfolioModel,
    EwmaVolTargetAllocator,
    PortfolioContext,
    SleeveSpec,
)
from naughty.runner import Fees
from naughty.ta import RollingOp, StreamingRollingStats

if TYPE_CHECKING:
    from collections.abc import Sequence

    from naughty.strategy import MissingBarPolicy, UniverseDropPolicy


_T0_DT = datetime(2024, 1, 1, tzinfo=UTC)  # Monday 2024-01-01T00:00:00Z


def _df_from_schedule(
    ts_ns_list: Sequence[int],
    closes: Sequence[float],
    *,
    volumes: Sequence[float] | float = 100.0,
    high_pad: float = 0.5,
    low_pad: float = 0.5,
) -> pl.DataFrame:
    n = len(ts_ns_list)
    assert len(closes) == n
    vols = [float(volumes)] * n if isinstance(volumes, int | float) else [float(v) for v in volumes]
    c_list = [float(c) for c in closes]
    o_list = [c_list[0], *c_list[:-1]] if n > 0 else []
    return pl.DataFrame(
        {
            "ts_event": pl.Series("ts_event", [int(t) for t in ts_ns_list], dtype=pl.Int64),
            "open": pl.Series("open", o_list, dtype=pl.Float64),
            "high": pl.Series(
                "high",
                [max(o, c) + high_pad for o, c in zip(o_list, c_list, strict=True)],
                dtype=pl.Float64,
            ),
            "low": pl.Series(
                "low",
                [max(0.01, min(o, c) - low_pad) for o, c in zip(o_list, c_list, strict=True)],
                dtype=pl.Float64,
            ),
            "close": pl.Series("close", c_list, dtype=pl.Float64),
            "volume": pl.Series("volume", vols, dtype=pl.Float64),
        }
    )


class _NaiveAllSymbolSleeve:
    """Test PortfolioModel returning unmasked positive weights for all ctx.symbols."""

    def __init__(self, base_weight: float = 0.25) -> None:
        self.base_weight = base_weight
        self.observed_active_masks: list[dict[str, bool]] = []
        self.bar_counts: dict[str, int] = {}

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del ts_event, aux
        for sym in bars:
            self.bar_counts[sym] = self.bar_counts.get(sym, 0) + 1

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        self.observed_active_masks.append(dict(ctx.active_mask))
        # Deliberately ignore ctx.active_mask to verify CompositePortfolioModel masks it.
        return dict.fromkeys(ctx.symbols, self.base_weight)

    def save_state(self) -> dict[str, Any]:
        return {"bar_counts": dict(self.bar_counts)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw = state.get("bar_counts")
        self.bar_counts = (
            {str(k): int(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}
        )

    def reset(self) -> None:
        self.observed_active_masks.clear()
        self.bar_counts.clear()


# ---------------------------------------------------------------------------
# 1. listing_age() Monotonic Gap Resilience vs active_age() + 3-Way Parity
# ---------------------------------------------------------------------------


def test_listing_age_monotonic_across_gaps_vs_active_age() -> None:
    """listing_age() is NaN pre-listing and monotonic across skip/stale gaps unlike active_age()."""
    # 8 six-hour bars = 2 days (4 bars/day -> 0.25d step)
    step_ns = 6 * HOUR_NS
    all_ts = [T0_NS + (i + 1) * step_ns for i in range(8)]
    # Coin A present on all 8 bars; Coin B lists at idx 2 and misses idx 4 & 5
    b_indices = [2, 3, 6, 7]
    data = {
        "A": _df_from_schedule(all_ts, [100.0 + i for i in range(8)]),
        "B": _df_from_schedule([all_ts[i] for i in b_indices], [50.0, 51.0, 52.0, 53.0]),
    }

    strat = (
        nt.Strategy("listing_vs_active_age")
        .weights(nt.when(nt.listing_age() >= 0.5, 0.2).otherwise(0.0))
        .watch(
            la=nt.listing_age(),
            la_b=nt.listing_age("B"),
            aa=nt.active_age(),
        )
    )

    res_skip = nt.run(strat, data=data, timeframe="6h", missing_bar="skip", fees=Fees(0.0, 0.0))
    w_skip = res_skip.watched()
    b_skip = w_skip.filter(pl.col("symbol") == "B")
    a_skip = w_skip.filter(pl.col("symbol") == "A")

    expected_b_la = [math.nan, math.nan, 0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
    expected_b_aa_skip = [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0]
    np.testing.assert_allclose(b_skip["la"].to_list(), expected_b_la, equal_nan=True)
    np.testing.assert_allclose(a_skip["la_b"].to_list(), expected_b_la, equal_nan=True)
    np.testing.assert_allclose(b_skip["aa"].to_list(), expected_b_aa_skip)

    # Under ffill_limit=1 (idx 4 ffilled, idx 5 stale_expired -> active_age resets to 0)
    res_ffill = nt.run(
        strat,
        data=data,
        timeframe="6h",
        missing_bar="ffill",
        ffill_limit=1,
        fees=Fees(0.0, 0.0),
    )
    b_ffill = res_ffill.watched().filter(pl.col("symbol") == "B")
    np.testing.assert_allclose(b_ffill["la"].to_list(), expected_b_la, equal_nan=True)
    np.testing.assert_allclose(b_ffill["aa"].to_list(), [0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0])

    parity = nt.verify_parity(strat, data=data, timeframe="6h", missing_bar="skip", warmup_bars=3)
    assert parity.passed, parity.summary()
    assert parity.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 2. Universe Selection: top/bottom, every, buffer, min_age, min_size, HTF fresh, override
# ---------------------------------------------------------------------------


def test_universe_hysteresis_buffer_bottom_ties_and_every_latching() -> None:
    """Universe top/bottom latches between every= boundaries and applies buffer hysteresis."""
    # 6 hourly bars starting at 2024-01-01T00:00:00Z with every="2h":
    # Pick steps at t=00:00 (idx 0), t=02:00 (idx 2), t=04:00 (idx 4)
    ts_list = [T0_NS + i * HOUR_NS for i in range(6)]
    data = {
        # idx 0: A=100, B=90, C=80, D=70 -> top 2 latches {A, B}
        # idx 1 (01:00): C spikes to 500 -> still latched {A, B}
        # idx 2 (02:00): C=95, B=92, A=88, D=70 -> A is rank 3 <= k+buffer -> keeps {A, B}
        # idx 4 (04:00): C=98, D=95, B=92, A=50 -> B rank 3 (kept), A rank 4 -> {B, C}
        "A": _df_from_schedule(ts_list, [100.0, 100.0, 88.0, 88.0, 50.0, 50.0]),
        "B": _df_from_schedule(ts_list, [90.0, 90.0, 92.0, 92.0, 92.0, 92.0]),
        "C": _df_from_schedule(ts_list, [80.0, 500.0, 95.0, 95.0, 98.0, 98.0]),
        "D": _df_from_schedule(ts_list, [70.0, 70.0, 70.0, 70.0, 95.0, 95.0]),
    }

    strat_buf = (
        nt.Strategy("uni_top_buffer")
        .universe(nt.Universe.top_k(2, by=close, every="2h", buffer=1))
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0), every="1h")
        .watch(rk=close.cs.rank())
    )
    res = nt.run(strat_buf, data=data, timeframe="1h", fees=Fees(0.0, 0.0))
    w_df = res.watched()

    def _active_set_at(bar_i: int) -> set[str]:
        sub = w_df.filter(pl.col("ts_event") == ts_list[bar_i])
        return {
            str(row["symbol"])
            for row in sub.iter_rows(named=True)
            if math.isfinite(float(row["rk"]))
        }

    assert _active_set_at(0) == {"A", "B"}
    assert _active_set_at(1) == {"A", "B"}  # Mid-bucket spike on C ignored until next pick
    assert _active_set_at(2) == {"A", "B"}  # Buffer=1 keeps incumbent A at rank 3
    assert _active_set_at(3) == {"A", "B"}
    assert _active_set_at(4) == {"B", "C"}  # A fell to rank 4 (> 2+1), top non-incumbent C enters
    assert _active_set_at(5) == {"B", "C"}

    # Verify bottom=2 with exact score ties breaks alphabetically by symbol name
    tie_data = {
        sym: _df_from_schedule(ts_list[:2], [100.0, 100.0])
        for sym in ("ZETA", "BETA", "ALPHA", "GAMMA")
    }
    strat_bot = (
        nt.Strategy("uni_bottom_tie")
        .universe(nt.Universe.bottom_k(2, by=close, every="1h"))
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    w_bot = nt.run(strat_bot, data=tie_data, timeframe="1h", fees=Fees(0.0, 0.0)).watched()
    picked_bot = {
        str(r["symbol"])
        for r in w_bot.filter(pl.col("ts_event") == ts_list[0]).iter_rows(named=True)
        if math.isfinite(float(r["rk"]))
    }
    assert picked_bot == {"ALPHA", "BETA"}


def test_universe_min_age_bars_and_wall_plus_min_size_retry_and_htf_freshness() -> None:
    """min_age is monotonic (ignoring ffills); min_size retries next bar; HTF must be fresh."""
    ts_1h = [T0_NS + i * HOUR_NS for i in range(6)]
    # 1) min_size=3 retry-on-underfill inside an every="4h" bucket:
    # idx 0 (00:00): only A & B exist (2 < 3) -> underfills, all-False, bucket not latched.
    # idx 1 (01:00): C lists (3 >= 3) -> retries immediately and latches {A, B, C}.
    retry_data = {
        "A": _df_from_schedule(ts_1h, [100.0] * 6),
        "B": _df_from_schedule(ts_1h, [90.0] * 6),
        "C": _df_from_schedule(ts_1h[1:], [80.0] * 5),
    }
    strat_retry = (
        nt.Strategy("uni_min_size_retry")
        .universe(by=close, top=3, every="4h", min_size=3)
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    w_retry = nt.run(strat_retry, data=retry_data, timeframe="1h", fees=Fees(0.0, 0.0)).watched()
    for bar_i, expected_syms in (
        (0, set()),
        (1, {"A", "B", "C"}),
        (2, {"A", "B", "C"}),
        (4, {"A", "B", "C"}),
    ):
        got = {
            str(r["symbol"])
            for r in w_retry.filter(pl.col("ts_event") == ts_1h[bar_i]).iter_rows(named=True)
            if math.isfinite(float(r["rk"]))
        }
        assert got == expected_syms

    # 2) min_age=3 (valid non-ffilled bars): ffilled bars do NOT increment valid_bars_seen,
    #    and missing_bar="skip" gaps do NOT reset valid_bars_seen back to 0.
    gap_data = {
        "STEADY": _df_from_schedule(ts_1h, [50.0] * 6),
        # GAPPY has bars at idx 0, 1, misses 2 & 3, returns at 4 -> 3rd valid bar is idx 4.
        "GAPPY": _df_from_schedule([ts_1h[0], ts_1h[1], ts_1h[4], ts_1h[5]], [200.0] * 4),
    }
    strat_age = (
        nt.Strategy("uni_min_age_bars")
        .universe(by=close, top=2, every="base", min_age=3, max_stale="4h")
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    for pol in ("ffill", "skip"):
        pol_typed: MissingBarPolicy = pol
        w_age = nt.run(
            strat_age,
            data=gap_data,
            timeframe="1h",
            missing_bar=pol_typed,
            fees=Fees(0.0, 0.0),
        ).watched()
        gappy_fin = [
            math.isfinite(float(r["rk"]))
            for r in w_age.filter(pl.col("symbol") == "GAPPY").iter_rows(named=True)
        ]
        assert gappy_fin == [False, False, False, False, True, True]

    # 3) HTF freshness in Universe.by: coin missing day 2 has ffilled 1d bar and is skipped.
    ts_2d_4h = [T0_NS + (i + 1) * 4 * HOUR_NS for i in range(12)]  # 2 full days of 4h bars
    htf_data = {
        "LIVE1": _df_from_schedule(ts_2d_4h, [100.0] * 12),
        "LIVE2": _df_from_schedule(ts_2d_4h, [80.0] * 12),
        # HALFDAY only trades day 1 (first 6 bars, price=999), missing all of day 2.
        "HALFDAY": _df_from_schedule(ts_2d_4h[:6], [999.0] * 6),
    }
    strat_htf = (
        nt.Strategy("uni_htf_fresh")
        .universe(by=close.tf("1d"), top=2, every="1d", max_stale="2d")
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    w_htf = nt.run(strat_htf, data=htf_data, timeframe="4h", fees=Fees(0.0, 0.0)).watched()
    day1_close_ts = ts_2d_4h[5]  # 2024-01-02T00:00:00Z (HALFDAY had fresh day 1)
    day2_close_ts = ts_2d_4h[11]  # 2024-01-03T00:00:00Z (HALFDAY 1d bar is ffilled!)
    day1_set = {
        str(r["symbol"])
        for r in w_htf.filter(pl.col("ts_event") == day1_close_ts).iter_rows(named=True)
        if math.isfinite(float(r["rk"]))
    }
    day2_set = {
        str(r["symbol"])
        for r in w_htf.filter(pl.col("ts_event") == day2_close_ts).iter_rows(named=True)
        if math.isfinite(float(r["rk"]))
    }
    assert day1_set == {"HALFDAY", "LIVE1"}
    assert day2_set == {"LIVE1", "LIVE2"}


def test_stage1_universe_override_preserves_exact_cohort_on_pruned_subset() -> None:
    """naughty_set_stage1_universe_override reproduces Stage-1 masks on pruned subsets."""
    ts_1h = [T0_NS + (i + 1) * HOUR_NS for i in range(4)]
    # Pruned 2-coin subset {"A", "B"} with min_size=4 would underfill without override;
    # WITH override, {"A", "B"} reproduces the exact 4-coin Stage-1 cohort schedule.
    inst_a = make_linear_perp("A", "BINANCE")
    inst_b = make_linear_perp("B", "BINANCE")
    bars = [
        *make_bars(inst_a, [(t, 100.0, 101.0, 99.0, 100.0, 50.0) for t in ts_1h]),
        *make_bars(inst_b, [(t, 80.0, 81.0, 79.0, 80.0, 50.0) for t in ts_1h]),
    ]
    bars.sort(key=lambda b: int(b.ts_event))

    strat = (
        nt.Strategy("stage1_override_test")
        .universe(by=close.cs.rank(), top=2, every="2h", min_size=4)
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    compiled = strat.compile(
        instruments={"A": str(inst_a.id), "B": str(inst_b.id)},
        timeframe="1h",
    )
    compiled.naughty_set_stage1_universe_override(
        {
            ts_1h[0]: frozenset(),
            ts_1h[1]: frozenset({"A", "B"}),
        }
    )
    snap = run_engine(compiled, instruments=[inst_a, inst_b], bars=bars)
    by_ts: dict[int, set[str]] = {t: set() for t in ts_1h}
    for rec in snap["watched"]:
        if math.isfinite(float(rec["rk"])):
            by_ts[int(rec["ts_event"])].add(str(rec["symbol"]))
    assert by_ts[ts_1h[0]] == set()
    assert by_ts[ts_1h[1]] == {"A", "B"}
    assert by_ts[ts_1h[2]] == {"A", "B"}
    assert by_ts[ts_1h[3]] == {"A", "B"}


# ---------------------------------------------------------------------------
# 3. Two-Stage .cs Masking (Stage-1 where -> Stage-1 by -> Stage-2 long_short) & cse_cache
# ---------------------------------------------------------------------------


def test_two_stage_cs_rank_in_universe_by_and_stage2_long_short_plus_cse_cache() -> None:
    """Stage-1 where masks Stage-1 by; top=k masks Stage-2 long_short; cse_cache is isolated."""
    ts_list = [T0_NS + (i + 1) * HOUR_NS for i in range(6)]
    # MICRO has extreme close (10_000) & tiny volume (1) -> rejected by where=(volume >= 10).
    data = {
        "MICRO": _df_from_schedule(ts_list, [10_000.0 + 500.0 * i for i in range(6)], volumes=1.0),
        "A": _df_from_schedule(ts_list, [100.0, 102.0, 105.0, 109.0, 114.0, 120.0], volumes=500.0),
        "B": _df_from_schedule(ts_list, [100.0, 101.0, 102.0, 103.0, 104.0, 105.0], volumes=400.0),
        "C": _df_from_schedule(ts_list, [100.0, 99.0, 97.0, 95.0, 92.0, 88.0], volumes=350.0),
        "D": _df_from_schedule(ts_list, [100.0, 98.0, 96.0, 94.0, 91.0, 85.0], volumes=300.0),
        "LOWLIQ": _df_from_schedule(
            ts_list, [100.0, 106.0, 115.0, 125.0, 136.0, 148.0], volumes=15.0
        ),
    }

    stage1_score = 0.5 * close.cs.rank() + 0.5 * volume.cs.rank()
    inv_px = 1.0 / close
    stage2_w = close.ret(1).cs.long_short(top=1, bottom=1, gross=1.0, weight_by=inv_px)

    def _make_strat(k: int) -> nt.Strategy:
        return (
            nt.Strategy(f"two_stage_k{k}")
            .universe(where=volume >= 10.0, by=stage1_score, top=k, every="1h")
            .weights(stage2_w, every="1h")
            .watch(s1=stage1_score, w=stage2_w, r2=close.cs.rank())
        )

    strat_k4 = _make_strat(4)
    # Explicit symbols=... keeps all 6 symbols on tape to inspect MICRO/D watched NaNs;
    # symbols=None exercises dead-symbol pruning and matches equity 0-ULP.
    res_k4 = nt.run(
        strat_k4, data=data, symbols=tuple(data.keys()), timeframe="1h", fees=Fees(0.0, 0.0)
    )
    res_k4_pruned = nt.run(strat_k4, data=data, timeframe="1h", fees=Fees(0.0, 0.0))
    np.testing.assert_array_equal(
        res_k4_pruned.equity_curve()["equity"].to_numpy(),
        res_k4.equity_curve()["equity"].to_numpy(),
    )
    w_k4 = res_k4.watched()

    # At idx 2 (ts_list[2]): where keeps {A, B, C, D, LOWLIQ}, top=4 picks {A, B, LOWLIQ, C}.
    # In .watch(s1=stage1_score), s1 is Stage-2 masked to {A, B, LOWLIQ, C} (never colliding with
    # Stage-1's 5-coin mask): A close rank = 2/3, A vol rank = 3/3 -> s1 = 0.5*(2/3 + 1) = 5/6.
    row_t2 = {
        str(r["symbol"]): r
        for r in w_k4.filter(pl.col("ts_event") == ts_list[2]).iter_rows(named=True)
    }
    assert math.isnan(float(row_t2["MICRO"]["s1"]))
    assert math.isclose(float(row_t2["A"]["s1"]), 5.0 / 6.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isnan(float(row_t2["MICRO"]["r2"]))
    assert math.isnan(float(row_t2["D"]["r2"]))
    assert float(row_t2["MICRO"]["w"]) == 0.0
    assert float(row_t2["D"]["w"]) == 0.0
    assert math.isclose(float(row_t2["LOWLIQ"]["w"]), 0.5, abs_tol=1e-12)
    assert math.isclose(float(row_t2["C"]["w"]), -0.5, abs_tol=1e-12)
    assert math.isclose(
        sum(float(row_t2[s]["w"]) for s in data),
        0.0,
        abs_tol=1e-12,
    )

    # Shared cse_cache across top=4 vs top=2 shares Stage-1 by without poisoning Stage-2 .cs.
    inst_ids = [f"{s}.BINANCE" for s in data]
    q_ohlcv = {
        (sym, "1h"): (
            df["ts_event"].to_numpy(),
            df["open"].to_numpy(),
            df["high"].to_numpy(),
            df["low"].to_numpy(),
            df["close"].to_numpy(),
            df["volume"].to_numpy(),
            {},
        )
        for sym, df in data.items()
    }
    shared_cache: dict[Any, Any] = {}
    comp_k4 = _make_strat(4).compile(instruments=inst_ids, timeframe="1h")
    assert comp_k4.naughty_precompute_backtest_tape(q_ohlcv, cse_cache=shared_cache)
    assert len(shared_cache) > 0

    comp_k2_cached = _make_strat(2).compile(instruments=inst_ids, timeframe="1h")
    assert comp_k2_cached.naughty_precompute_backtest_tape(q_ohlcv, cse_cache=shared_cache)
    comp_k2_fresh = _make_strat(2).compile(instruments=inst_ids, timeframe="1h")
    assert comp_k2_fresh.naughty_precompute_backtest_tape(q_ohlcv, cse_cache=None)

    w_sid = comp_k2_fresh.naughty_plan.weights_slot
    assert w_sid is not None
    np.testing.assert_array_equal(
        comp_k2_cached._precomp.fslots[w_sid],
        comp_k2_fresh._precomp.fslots[w_sid],
    )
    assert not np.array_equal(
        comp_k2_cached._precomp.fslots[w_sid],
        comp_k4._precomp.fslots[w_sid],
    )

    # Prove Stage-1 where masks Stage-1 by's internal .cs.rank():
    # 5 rejected coins with close=1..5 and volume=120 (between X=100 and Z=149) would invert
    # X vs Z under unmasked 8-coin ranks, but under where=(volume != 120.0) {X, Y, Z} picks {X, Y}.
    ts_2 = ts_list[:2]
    distort_data: dict[str, pl.DataFrame] = {
        "X": _df_from_schedule(ts_2, [100.0, 100.0], volumes=100.0),
        "Y": _df_from_schedule(ts_2, [99.0, 99.0], volumes=150.0),
        "Z": _df_from_schedule(ts_2, [10.0, 10.0], volumes=149.0),
        **{
            f"NOISE{j}": _df_from_schedule(ts_2, [float(j + 1)] * 2, volumes=120.0)
            for j in range(5)
        },
    }
    by_weighted = 0.6 * close.cs.rank() + 0.4 * volume.cs.rank()
    strat_masked_by = (
        nt.Strategy("stage1_where_masks_by")
        .universe(where=volume != 120.0, by=by_weighted, top=2, every="1h")
        .weights((close * 0.0 + 1.0).cs.scale(gross=1.0))
        .watch(rk=close.cs.rank())
    )
    w_dist = nt.run(
        strat_masked_by, data=distort_data, timeframe="1h", fees=Fees(0.0, 0.0)
    ).watched()
    picked_dist = {
        str(r["symbol"])
        for r in w_dist.filter(pl.col("ts_event") == ts_2[0]).iter_rows(named=True)
        if math.isfinite(float(r["rk"]))
    }
    assert picked_dist == {"X", "Y"}


# ---------------------------------------------------------------------------
# 4. Mode B Mid-Week Delisting Immediate Flatten & Staggered Fast Barrier
# ---------------------------------------------------------------------------


def test_mode_b_midweek_delisting_immediate_flatten_and_fast_barrier() -> None:
    """Coin delisting Tuesday under every='7d' flattens mid-week once max_stale expires."""
    # Start Monday 2024-01-01T00:00:00Z; run 8 days of 1h bars (193 bars: t=0 .. t=192h)
    ts_8d = [T0_NS + i * HOUR_NS for i in range(193)]
    # DEAD trades through Tuesday 12:00 UTC (i=0..36), dropping 100 -> 80, then delists.
    dead_closes = [100.0] * 24 + [80.0] * 13
    # LATE lists mid-week on Thursday 00:00 UTC (i=72..192) -> staggered listing + delisting.
    data = {
        "BTC": _df_from_schedule(ts_8d, [100.0] * 193, volumes=1_000.0),
        "ETH": _df_from_schedule(ts_8d, [50.0] * 193, volumes=800.0),
        "DEAD": _df_from_schedule(ts_8d[:37], dead_closes, volumes=2_000.0),
        "LATE": _df_from_schedule(ts_8d[72:], [25.0] * (193 - 72), volumes=1_500.0),
    }

    strat = (
        nt.Strategy("weekly_delist_guard")
        .universe(nt.Universe.top_k(2, by=volume, every="7d", max_stale="1d"))
        .weights((close * 0.0 + 1.0).cs.scale(gross=0.8), every="7d")
    )
    res = nt.run(strat, data=data, timeframe="1h", fees=Fees(0.0, 0.0))
    diag = res.diagnose()
    assert diag["late_bars"] == 0
    assert diag["universe_drop_exits"] >= 1

    dead_trades = res.trades().filter(pl.col("instrument_id").str.contains("DEAD"))
    assert dead_trades.height == 1
    assert dead_trades["is_closed"].to_list() == [True]
    ts_closed = int(dead_trades["ts_closed"][0])
    # Last DEAD bar is i=36 (Tue 12:00); max_stale="1d" (24 bars) breaches at i=61 (Wed 13:00),
    # well before next Monday rebalance at i=168.
    wed_13_ns = ts_8d[61]
    next_mon_ns = ts_8d[168]
    assert ts_closed == wed_13_ns
    assert ts_closed < next_mon_ns


# ---------------------------------------------------------------------------
# 5. Mode A ENTRY_WORKING Drop-Cancel & on_drop="hold" vs "exit" + Reverse Guard
# ---------------------------------------------------------------------------


def test_mode_a_entry_working_cancel_on_drop_and_on_drop_policies() -> None:
    """Dropping out cancels ENTRY_WORKING orders and enforces on_drop='hold' vs 'exit'."""
    inst_a = make_linear_perp("AAA", "BINANCE")
    inst_b = make_linear_perp("BBB", "BINANCE")
    ts = [T0_NS + (i + 1) * HOUR_NS for i in range(4)]

    # Part A: Resting limit order on AAA placed at t0 (AAA vol=500 > BBB vol=100).
    # At t1, BBB surges to vol=900 (AAA drops out of top=1 while limit at 95 is unfilled).
    # At t2, AAA dips to low=89 (would fill 95 limit if not canceled at t1); BBB places limit.
    # At t3, BBB dips to low=46 (< 47.50 limit) and fills.
    bars_limit = [
        *make_bars(
            inst_a,
            [
                (ts[0], 100.0, 101.0, 99.0, 100.0, 500.0),
                (ts[1], 100.0, 101.0, 99.0, 100.0, 100.0),
                (ts[2], 100.0, 101.0, 89.0, 94.0, 100.0),
                (ts[3], 94.0, 96.0, 93.0, 95.0, 100.0),
            ],
        ),
        *make_bars(
            inst_b,
            [
                (ts[0], 50.0, 51.0, 49.0, 50.0, 100.0),
                (ts[1], 50.0, 51.0, 49.0, 50.0, 900.0),
                (ts[2], 50.0, 51.0, 49.0, 50.0, 900.0),
                (ts[3], 50.0, 52.0, 46.0, 51.0, 900.0),
            ],
        ),
    ]
    bars_limit.sort(key=lambda b: int(b.ts_event))

    for policy in ("hold", "exit"):
        pol_drop: UniverseDropPolicy = policy
        strat_lim = (
            nt.Strategy(f"drop_cancel_working_{pol_drop}")
            .universe(by=volume, top=1, every="1h", on_drop=pol_drop)
            .long(
                enter=close > 0.0,
                exit=False,
                order=nt.Order.limit(pct=0.05),
            )
            .size(pct_equity=0.4, max_slots=1, rank_by=volume)
        )
        comp = strat_lim.compile(
            instruments={"AAA": str(inst_a.id), "BBB": str(inst_b.id)},
            timeframe="1h",
        )
        snap = run_engine(comp, instruments=[inst_a, inst_b], bars=bars_limit)
        aaa_positions = [p for p in snap["positions"] if "AAA" in str(p.instrument_id)]
        bbb_positions = [p for p in snap["positions"] if "BBB" in str(p.instrument_id)]
        assert len(aaa_positions) == 0
        assert len(bbb_positions) == 1

    # Part B: Open market position on AAA at t0, then AAA drops out of top=1 at t1.
    # - on_drop="exit": closes immediately at t1 with universe_drop_exits == 1.
    # - on_drop="hold": holds through t1; at t2 opposite short signal downgrades
    #   REVERSE_POSITION -> CLOSE_SIGNAL (closes to flat without opening a dropped short).
    df_map = {
        "AAA": _df_from_schedule(
            ts,
            [100.0, 102.0, 90.0, 88.0],
            volumes=[500.0, 100.0, 100.0, 100.0],
        ),
        "BBB": _df_from_schedule(
            ts,
            [50.0, 50.0, 50.0, 50.0],
            volumes=[100.0, 900.0, 900.0, 900.0],
        ),
    }

    def _mode_a_drop_strat(policy: UniverseDropPolicy) -> nt.Strategy:
        return (
            nt.Strategy(f"mode_a_on_drop_{policy}")
            .universe(by=volume, top=1, every="1h", on_drop=policy)
            .long(enter=close >= 100.0, exit=close < 0.0, on_opposite="reverse")
            .short(enter=close < 95.0, exit=close < 0.0)
            .size(pct_equity=0.4, max_slots=2, rank_by=volume)
        )

    res_exit = nt.run(_mode_a_drop_strat("exit"), data=df_map, timeframe="1h", fees=Fees(0.0, 0.0))
    res_hold = nt.run(_mode_a_drop_strat("hold"), data=df_map, timeframe="1h", fees=Fees(0.0, 0.0))

    assert res_exit.diagnose()["universe_drop_exits"] == 1
    assert res_hold.diagnose()["universe_drop_exits"] == 0

    t_exit = res_exit.trades().filter(pl.col("instrument_id").str.contains("AAA"))
    t_hold = res_hold.trades().filter(pl.col("instrument_id").str.contains("AAA"))
    assert t_exit.height == 1
    assert int(t_exit["ts_closed"][0]) == ts[1]
    assert t_hold.height == 1
    assert int(t_hold["ts_closed"][0]) == ts[2]
    assert t_hold["side"].to_list() == ["BUY"]


# ---------------------------------------------------------------------------
# 6. CompositePortfolioModel Universe Masking
# ---------------------------------------------------------------------------


def test_composite_portfolio_model_intersects_universe_mask_before_leverage_and_caching() -> None:
    """CompositePortfolioModel masks out-of-universe weights in sleeves and ctx.active_mask."""
    ts_list = [T0_NS + (i + 1) * DAY_NS for i in range(8)]
    data = {
        "BTC": _df_from_schedule(ts_list, [100.0 + i for i in range(8)], volumes=1_000.0),
        "ETH": _df_from_schedule(ts_list, [50.0 + 0.5 * i for i in range(8)], volumes=800.0),
        "MICRO1": _df_from_schedule(ts_list, [10.0 + 0.1 * i for i in range(8)], volumes=10.0),
        "MICRO2": _df_from_schedule(ts_list, [5.0 + 0.05 * i for i in range(8)], volumes=5.0),
    }

    sleeve_fast = _NaiveAllSymbolSleeve(base_weight=0.40)
    sleeve_slow = _NaiveAllSymbolSleeve(base_weight=0.40)
    composite = CompositePortfolioModel(
        [
            SleeveSpec("fast", sleeve_fast),
            SleeveSpec("slow", sleeve_slow, timeframe="2d"),
        ],
        base_timeframe="1d",
        max_gross_leverage=1.0,
        allocator=EwmaVolTargetAllocator(target_vol=0.20, min_days=3),
    )

    strat = (
        nt.Strategy("composite_pit_masked")
        .universe(nt.Universe.top_k(2, by=volume, every="1d"))
        .weights(model=composite, every="1d")
    )
    res = nt.run(strat, data=data, timeframe="1d", fees=Fees(0.0, 0.0))

    # All 4 symbols receive causal on_bar updates (zero cold-start NaN if promoted later)...
    assert set(sleeve_fast.bar_counts) == {"BTC", "ETH", "MICRO1", "MICRO2"}
    # ...while PortfolioContext.active_mask and sleeve_weights strictly exclude MICRO1/MICRO2.
    for mask_snap in sleeve_fast.observed_active_masks:
        assert mask_snap == {"BTC": True, "ETH": True, "MICRO1": False, "MICRO2": False}
    assert set(composite.sleeve_weights["fast"]) == {"BTC", "ETH"}
    assert set(composite.sleeve_weights["slow"]) == {"BTC", "ETH"}

    traded_insts = set(res.trades()["instrument_id"].to_list())
    assert all("MICRO" not in iid for iid in traded_insts)
    assert any("BTC" in iid for iid in traded_insts)
    assert any("ETH" in iid for iid in traded_insts)


# ---------------------------------------------------------------------------
# 7. 3-Way Replay & Checkpoint Parity (nt.verify_parity)
# ---------------------------------------------------------------------------


def test_three_way_verify_parity_mode_b_and_mode_a_pit_universe() -> None:
    """3-way verify_parity (batch vs hydrated vs checkpoint) passes 0-ULP on Mode A & B."""
    # 36 hourly bars (1.5 days) across 5 coins with staggered listing + transient gaps
    n_bars = 36
    ts_all = [T0_NS + (i + 1) * HOUR_NS for i in range(n_bars)]
    data = {
        "BTC": _df_from_schedule(
            ts_all,
            [100.0 + 1.2 * math.sin(i * 0.35) + 0.15 * i for i in range(n_bars)],
            volumes=[900.0 + 50.0 * (i % 5) for i in range(n_bars)],
        ),
        "ETH": _df_from_schedule(
            ts_all,
            [60.0 + 0.9 * math.cos(i * 0.4) + 0.10 * i for i in range(n_bars)],
            volumes=[850.0 + 60.0 * ((i + 2) % 5) for i in range(n_bars)],
        ),
        "SOL": _df_from_schedule(
            ts_all,
            [40.0 + 1.5 * math.sin(i * 0.5 + 0.7) + 0.05 * i for i in range(n_bars)],
            volumes=[820.0 + 80.0 * ((i + 1) % 4) for i in range(n_bars)],
        ),
        "ARB": _df_from_schedule(
            [ts_all[i] for i in range(n_bars) if i != 14],
            [20.0 + 0.6 * math.cos(i * 0.3) - 0.04 * i for i in range(n_bars) if i != 14],
            volumes=780.0,
        ),
        # Late listing at bar 4
        "NEW": _df_from_schedule(
            ts_all[4:],
            [15.0 + 0.8 * math.sin(i * 0.45) + 0.12 * i for i in range(n_bars - 4)],
            volumes=950.0,
        ),
    }

    s1_by = 0.5 * close.sma(3).cs.rank() + 0.5 * volume.sma(3).cs.rank()
    s2_sig = close.ret(2).cs.zscore()
    strat_b = (
        nt.Strategy("parity_pit_mode_b")
        .universe(
            where=nt.listing_age() >= 0.1,
            by=s1_by,
            top=3,
            every="4h",
            buffer=1,
            min_age=3,
            min_size=2,
            max_stale="6h",
        )
        .weights(
            s2_sig.cs.long_short(top=1, bottom=1, weight_by=1.0 / close, gross=0.8),
            every="4h",
        )
        .watch(
            la=nt.listing_age(),
            s1=s1_by,
            z2=s2_sig,
            ema_z=s2_sig.ema(4),
        )
    )
    rep_b = nt.verify_parity(
        strat_b,
        data=data,
        timeframe="1h",
        warmup_bars=12,
        restart_bar=24,
        fees=Fees(0.0, 0.0),
    )
    assert rep_b.passed, rep_b.summary()
    assert rep_b.max_abs_diff <= 1e-12

    # Mode A PIT universe with HTF .tf("4h") ranking, buffer=1, on_drop="exit", and max_slots
    strat_a = (
        nt.Strategy("parity_pit_mode_a")
        .universe(
            by=(close * volume).sma(2).tf("4h"),
            top=3,
            every="4h",
            buffer=1,
            min_age="3h",
            on_drop="exit",
        )
        .long(
            enter=close.ret(2).cs.rank() >= 0.5,
            exit=close.ret(2).cs.rank() < 0.25,
        )
        .size(pct_equity=0.25, max_slots=2, rank_by=close.ret(2))
        .watch(la=nt.listing_age(), rk=close.ret(2).cs.rank())
    )
    rep_a = nt.verify_parity(
        strat_a,
        data=data,
        timeframe="1h",
        warmup_bars=12,
        restart_bar=24,
        fees=Fees(0.0, 0.0),
    )
    assert rep_a.passed, rep_a.summary()
    assert rep_a.max_abs_diff <= 1e-12

    # Also verify on_load gracefully ignores unknown delisted symbols in latched_symbols
    comp_full = strat_b.compile(
        instruments=[f"{s}.BINANCE" for s in data],
        timeframe="1h",
    )
    us_full = next(iter(comp_full._tape.universe_select_execs.values()))
    us_full.state = UniverseCohortState(
        phase=UniverseCohortPhase.LATCHED,
        bucket_id=12,
        cohort=frozenset({0, 4}),  # BTC + NEW
    )
    blob = comp_full.on_save()

    comp_shrunk = strat_b.compile(
        instruments=["BTC.BINANCE", "ETH.BINANCE", "SOL.BINANCE"],
        timeframe="1h",
    )
    comp_shrunk.on_load(blob)
    us_shrunk = next(iter(comp_shrunk._tape.universe_select_execs.values()))
    assert us_shrunk.state.phase is UniverseCohortPhase.LATCHED
    assert us_shrunk.state.bucket_id == 12
    assert [us_shrunk.tradable_symbols[i] for i in sorted(us_shrunk.state.cohort)] == ["BTC"]
    assert all(lf.ctx.state is LifecycleState.FLAT_READY for lf in comp_shrunk.lifecycle_fsms)

    # Verify BarStateSnapshot round-trip on CompiledTape
    snap = comp_shrunk._tape.snapshot_bar_state()
    assert isinstance(snap, BarStateSnapshot)
    comp_shrunk._tape.reset_bar_state()
    comp_shrunk._tape.restore_bar_state(snap)
    assert np.array_equal(comp_shrunk._tape.prev_close, snap.prev_close, equal_nan=True)
    assert np.array_equal(comp_shrunk._tape.valid_bars_seen, snap.valid_bars_seen)


def test_universe_cohort_state_legacy_payload_compat() -> None:
    """UniverseCohortState.from_payload decodes both canonical phase and legacy boolean keys."""
    sym_to_idx = {"BTC": 0, "ETH": 1, "SOL": 2}
    excl = np.asarray([False, True, False], dtype=np.bool_)

    # Legacy LATCHED payload (filters excluded ETH and unknown NEW)
    st_latched = UniverseCohortState.from_payload(
        {
            "has_initial_pick": True,
            "underfilled_this_step": False,
            "latched_bucket_id": 7,
            "latched_symbols": ["BTC", "ETH", "SOL", "NEW"],
        },
        tradable_sym_to_idx=sym_to_idx,
        excluded_mask=excl,
    )
    assert st_latched.phase is UniverseCohortPhase.LATCHED
    assert st_latched.is_active is True
    assert st_latched.bucket_id == 7
    assert st_latched.cohort == frozenset({0, 2})
    assert not st_latched.should_reconstitute(every_ns=HOUR_NS, bucket_id=7)
    assert st_latched.should_reconstitute(every_ns=HOUR_NS, bucket_id=8)

    # Legacy UNDERFILLED payload preserves prior cohort & bucket for hysteresis + retry
    st_under = UniverseCohortState.from_payload(
        {
            "has_initial_pick": True,
            "underfilled_this_step": True,
            "latched_bucket_id": 7,
            "latched_symbols": ["BTC", "SOL"],
        },
        tradable_sym_to_idx=sym_to_idx,
        excluded_mask=excl,
    )
    assert st_under.phase is UniverseCohortPhase.UNDERFILLED
    assert st_under.is_active is False
    assert st_under.bucket_id == 7
    assert st_under.cohort == frozenset({0, 2})
    assert st_under.should_reconstitute(every_ns=HOUR_NS, bucket_id=7)

    # Canonical payload round-trip
    dumped = st_latched.to_payload(("BTC", "ETH", "SOL"), [True, False, True])
    assert dumped["phase"] == "latched"
    reloaded = UniverseCohortState.from_payload(
        dumped,
        tradable_sym_to_idx=sym_to_idx,
        excluded_mask=excl,
    )
    assert reloaded == st_latched


def test_vectorized_rolling_median_0ulp_parity_with_nans_and_gaps() -> None:
    """Vectorized RollingOp.MEDIAN matches StreamingRollingStats 0-ULP across NaNs and gaps."""
    rng = np.random.default_rng(42)
    t_len, lanes = 64, 5
    vals = rng.normal(loc=100.0, scale=15.0, size=(t_len, lanes))
    vals[0:5, 1] = np.nan
    vals[12, 2] = np.nan
    vals[25, 2] = np.inf
    vals[30:35, 3] = np.nan
    vals[:, 4] = np.nan  # all-NaN lane

    l_act = np.ones((t_len, lanes), dtype=np.bool_)
    l_act[:10, 0] = False
    l_act[15:20, 2] = False
    l_act[40:44, 3] = False

    for win in (1, 2, 5, 6):
        for all_act in (True, False):
            act_mask = np.ones((t_len, lanes), dtype=np.bool_) if all_act else l_act
            got = np.full((t_len, lanes), np.nan, dtype=np.float64)
            _eval_rolling_median_vectorized(vals, act_mask, all_act, win, got)

            expected = np.full((t_len, lanes), np.nan, dtype=np.float64)
            for lane_i in range(lanes):
                ev = StreamingRollingStats.for_stat(RollingOp.MEDIAN, win)
                for t in range(t_len):
                    if act_mask[t, lane_i]:
                        expected[t, lane_i] = ev.update(float(vals[t, lane_i]))
            assert np.array_equal(got, expected, equal_nan=True)

    # Verify full 3-way backtest/precompute/streaming parity with .median() in Stage-1 + Stage-2
    ts_full = [T0_NS + i * HOUR_NS for i in range(48)]
    data = {
        "BTC": _df_from_schedule(
            ts_full, [100.0 + i * 0.5 + math.sin(i) for i in range(48)], volumes=500.0
        ),
        "ETH": _df_from_schedule(
            ts_full, [50.0 + i * 0.2 + math.cos(i) for i in range(48)], volumes=300.0
        ),
        "SOL": _df_from_schedule(
            ts_full[8:], [20.0 + i * 0.4 + math.sin(i * 0.7) for i in range(40)], volumes=200.0
        ),
    }
    strat_med = (
        nt.Strategy("parity_rolling_median")
        .universe(
            by=(close * volume).median(4),
            top=2,
            every="4h",
            min_age=2,
        )
        .weights(close.median(5).cs.zscore().cs.long_short(top=1, bottom=1, gross=0.8), every="4h")
        .watch(med_odd=close.median(5), med_even=close.median(6))
    )
    rep = nt.verify_parity(
        strat_med,
        data=data,
        timeframe="1h",
        warmup_bars=12,
        restart_bar=24,
        fees=Fees(0.0, 0.0),
    )
    assert rep.passed, rep.summary()
    assert rep.max_abs_diff == 0.0
