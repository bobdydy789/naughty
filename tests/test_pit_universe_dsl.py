"""Unit and Hypothesis property tests for PIT Universe DSL, 2-stage CSE plan, and cs.long_short."""

import math
import pickle
from datetime import UTC, date, datetime
from typing import Any, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import naughty as nt
from naughty.cs import CsExpr, CsOp, LongShortSides, eval_cs_op, eval_cs_op_2d
from naughty.expr import (
    BarStateExpr,
    BarStateKind,
    ExprDType,
    ExprKey,
    InvalidExprError,
    close,
    listing_age,
    open_,
    parse_timeframe_ns,
    volume,
)
from naughty.strategy import (
    DurationKind,
    ScheduleOrigin,
    Universe,
    UniverseSelectExpr,
    UniverseSpec,
)
from naughty.strategy.plan import _SlotBuilder
from naughty.streams import oi
from naughty.ta import sma

_DAY_NS = 86_400 * 1_000_000_000


# --- 1. nt.listing_age() AST & Scoping ---


def test_listing_age_ast_binding_cse_and_plan_lowering() -> None:
    """nt.listing_age exposes BarStateKind.LISTING_AGE with full scoping and CSE support."""
    assert nt.listing_age is listing_age
    assert BarStateKind.LISTING_AGE.value == "listing_age"

    unbound = nt.listing_age()
    assert isinstance(unbound, BarStateExpr)
    assert unbound.kind is BarStateKind.LISTING_AGE
    assert unbound.symbol is None
    assert unbound.dtype is ExprDType.FLOAT
    assert unbound.has_unbound_leaves()
    assert unbound.referenced_symbols() == frozenset()
    assert unbound.required_streams() == frozenset()

    b1 = nt.listing_age("BTCUSDT")
    b2 = unbound["BTCUSDT"]
    b3 = unbound.on("BTCUSDT")
    assert b1.symbol == "BTCUSDT"
    assert not b1.has_unbound_leaves()
    assert b1.referenced_symbols() == frozenset({"BTCUSDT"})
    assert ExprKey(b1) == ExprKey(b2) == ExprKey(b3)
    assert ExprKey(unbound) != ExprKey(b1)
    assert ExprKey(unbound) != ExprKey(nt.active_age())

    with pytest.raises(InvalidExprError):
        b1.on("ETHUSDT")
    for bad_sym in ("", "  ", " BTCUSDT "):
        with pytest.raises(InvalidExprError):
            nt.listing_age(bad_sym)

    strat = (
        nt.Strategy("seasoned_breakout")
        .long(enter=(nt.listing_age() >= 30.0) & (nt.listing_age("BTCUSDT").tf("1d") >= 365.0))
        .size(qty=1.0)
    )
    plan = strat.inspect(timeframe="1h")
    assert plan.referenced_symbols == frozenset({"BTCUSDT"})
    assert plan.timeframes == ("1h", "1d")
    la_slots = [s for s in plan.slots if isinstance(s.expr, BarStateExpr)]
    assert len(la_slots) == 2
    assert any(s.is_per_symbol and s.symbol_scope is None for s in la_slots)
    assert any((not s.is_per_symbol) and s.symbol_scope == "BTCUSDT" for s in la_slots)


# --- 2. nt.Universe Validation, Defaults, _UNSET max_stale, Anchor & CSE Key ---


def test_universe_defaults_unset_max_stale_and_classmethods() -> None:
    """Universe and top_k/bottom_k distinguish omitted max_stale from explicit None."""
    assert nt.Universe is Universe
    assert nt.UniverseSpec is UniverseSpec
    assert UniverseSpec is Universe

    empty = nt.Universe()
    assert not empty.is_ranked
    assert not empty.needs_select_exec
    assert empty.where is None
    assert empty.by is None
    assert empty.top is None
    assert empty.bottom is None
    assert empty.every is None
    assert empty.anchor is None
    assert empty.buffer == 0
    assert empty.min_age is None
    assert empty.min_size is None
    assert empty.max_stale is None
    assert empty.on_drop == "hold"
    assert empty.exclude == ()

    where_only = nt.Universe(where=close > 1.0, on_drop="exit", exclude=["BTC", "ETH", "BTC"])
    assert not where_only.is_ranked
    assert not where_only.needs_select_exec
    assert where_only.every is None
    assert where_only.max_stale is None
    assert where_only.on_drop == "exit"
    assert where_only.exclude == ("BTC", "ETH")

    dvol = (close * volume).sma(14).tf("1d")
    ranked_default = nt.Universe(by=dvol, top=25)
    assert ranked_default.is_ranked
    assert ranked_default.needs_select_exec
    assert ranked_default.every == "1d"
    assert ranked_default.max_stale == "1d"

    ranked_opt_out = nt.Universe(by=dvol, top=25, max_stale=None)
    assert ranked_opt_out.is_ranked
    assert ranked_opt_out.needs_select_exec
    assert ranked_opt_out.max_stale is None
    assert ranked_default != ranked_opt_out

    top_cls = nt.Universe.top_k(25, by=dvol, buffer=5, min_age="30d", min_size=10)
    assert top_cls.top == 25
    assert top_cls.bottom is None
    assert top_cls.every == "1d"
    assert top_cls.max_stale == "1d"
    assert top_cls.buffer == 5

    top_cls_no_stale = nt.Universe.top_k(25, by=dvol, max_stale=None)
    assert top_cls_no_stale.max_stale is None

    bot_cls = nt.Universe.bottom_k(15, by=dvol, every="7d", on_drop="exit")
    assert bot_cls.bottom == 15
    assert bot_cls.top is None
    assert bot_cls.every == "7d"
    assert bot_cls.max_stale == "1d"
    assert bot_cls.on_drop == "exit"

    # Unranked specs that still require _UniverseSelectExec
    for sel_spec in (
        nt.Universe(min_age="30d"),
        nt.Universe(min_age=48),
        nt.Universe(min_size=5),
        nt.Universe(max_stale="4h"),
        nt.Universe(max_stale=0),
        nt.Universe(where=close > 1.0, every="1d"),
    ):
        assert not sel_spec.is_ranked
        assert sel_spec.needs_select_exec


def test_universe_validation_errors() -> None:
    """Universe rejects invalid parameter combinations, bool counts, and malformed literals."""
    dvol = close * volume

    invalid_kwargs: list[dict[str, Any]] = [
        {"top": 10, "bottom": 10, "by": dvol},
        {"top": 10},
        {"bottom": 5},
        {"by": dvol},
        {"top": 0, "by": dvol},
        {"top": -3, "by": dvol},
        {"top": True, "by": dvol},
        {"bottom": False, "by": dvol},
        {"top": 10, "by": close > 1.0},
        {"where": close},
        {"buffer": 2},
        {"top": 10, "by": dvol, "buffer": -1},
        {"top": 10, "by": dvol, "buffer": True},
        {"min_age": 0},
        {"min_age": -10},
        {"min_age": True},
        {"min_age": ""},
        {"min_age": "0d"},
        {"min_age": "0b"},
        {"min_age": "bad"},
        {"min_size": 0},
        {"min_size": -1},
        {"min_size": True},
        {"max_stale": -1},
        {"max_stale": True},
        {"max_stale": "0h"},
        {"max_stale": "10b"},
        {"every": ""},
        {"every": "10b"},
        {"every": 60},
        {"anchor": "2025-02-30"},
        {"anchor": "01-05-2025"},
        {"anchor": datetime(2025, 1, 6, 0, 0, tzinfo=UTC)},
        {"on_drop": "cancel"},
        {"on_drop": None},
        {"exclude": "BTCUSDT"},
        {"exclude": ["  "]},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(InvalidExprError):
            nt.Universe(**kwargs)

    with pytest.raises(InvalidExprError):
        nt.Universe.top_k(0, by=dvol)
    with pytest.raises(InvalidExprError):
        nt.Universe.bottom_k(cast("Any", True), by=dvol)


def test_universe_min_age_anchor_every_resolution_cse_key_and_pickle() -> None:
    """Universe canonicalizes durations, anchors, and cse_key() without Expr.__bool__ errors."""
    dvol = (close * volume).sma(10)

    u_bars_int = nt.Universe(by=dvol, top=10, min_age=60, every="7d", anchor=date(2025, 1, 6))
    u_bars_str = nt.Universe(
        by=(close * volume).sma(10),
        top=10,
        min_age="60b",
        every="1w",
        anchor="2025-01-06",
        max_stale="24h",
        exclude=["ETH", "BTC"],
    )
    u_bars_int_excl = nt.Universe(
        by=dvol,
        top=10,
        min_age=60,
        every="7d",
        anchor=date(2025, 1, 6),
        exclude=("BTC", "ETH"),
    )

    assert u_bars_int.min_age_spec is not None
    assert u_bars_int.min_age_spec is u_bars_int.min_age_spec
    assert u_bars_int.min_age_spec.kind is DurationKind.BARS
    assert u_bars_int.min_age_spec.bars == 60
    assert u_bars_int.schedule_origin is ScheduleOrigin.EXPLICIT

    u_wall = nt.Universe(min_age="60d")
    assert u_wall.min_age_spec is not None
    assert u_wall.min_age_spec.kind is DurationKind.WALL
    assert u_wall.min_age_spec.nanoseconds == 60 * _DAY_NS

    u_compound = nt.Universe(min_age="1d12h")
    assert u_compound.min_age_spec is not None
    assert u_compound.min_age_spec.nanoseconds == 36 * 3_600 * 1_000_000_000

    assert u_bars_str == u_bars_int_excl
    assert hash(u_bars_str) == hash(u_bars_int_excl)
    assert u_bars_str.cse_key() == u_bars_int_excl.cse_key()
    assert len({u_bars_str, u_bars_int_excl}) == 1
    assert u_bars_str != nt.Universe(by=dvol, top=12, min_age=60, every="7d", anchor="2025-01-06")

    # Anchor resolution: 1970-01-05 Monday UTC for multiples of 7d/1w, else 0
    u_default_anchor = nt.Universe(by=dvol, top=10)
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("1d")) == 0
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("3d")) == 0
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("4h")) == 0
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("7d")) == 4 * _DAY_NS
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("1w")) == 4 * _DAY_NS
    assert u_default_anchor.resolve_anchor_ns(parse_timeframe_ns("14d")) == 4 * _DAY_NS

    u_custom_anchor = nt.Universe(by=dvol, top=10, anchor="1970-01-03")
    assert u_custom_anchor.resolve_anchor_ns(parse_timeframe_ns("7d")) == 2 * _DAY_NS

    # Implicit every="1d" lifts to coarser base_timeframe ("1w"); explicit every="1d" rejects "1w"
    assert u_default_anchor.schedule_origin is ScheduleOrigin.DEFAULT
    lifted = u_default_anchor.resolve_for_timeframe("1w")
    assert lifted.every == "1w"
    assert lifted.schedule_origin is ScheduleOrigin.DEFAULT
    assert u_default_anchor.resolve_every_ns("1w") == 7 * _DAY_NS

    u_explicit_1d = nt.Universe(by=dvol, top=10, every="1d")
    assert u_explicit_1d.schedule_origin is ScheduleOrigin.EXPLICIT
    with pytest.raises(InvalidExprError, match="finer"):
        u_explicit_1d.resolve_for_timeframe("1w")

    # with_exclude preserves ScheduleOrigin and returns self when unchanged
    assert u_default_anchor.with_exclude(()) is u_default_anchor
    u_def_ex = u_default_anchor.with_exclude(["ETH", "BTC", "ETH"])
    assert u_def_ex.exclude == ("ETH", "BTC")
    assert u_def_ex.schedule_origin is ScheduleOrigin.DEFAULT
    assert u_def_ex.resolve_for_timeframe("1w").every == "1w"
    u_exp_ex = u_explicit_1d.with_exclude(["BTC"])
    assert u_exp_ex.schedule_origin is ScheduleOrigin.EXPLICIT
    with pytest.raises(InvalidExprError, match="finer"):
        u_exp_ex.resolve_for_timeframe("1w")

    # Explicit _schedule_origin=ScheduleOrigin.DEFAULT overrides explicit every="1d"
    u_origin_def = nt.Universe(by=dvol, top=10, every="1d", _schedule_origin=ScheduleOrigin.DEFAULT)
    assert u_origin_def.schedule_origin is ScheduleOrigin.DEFAULT
    assert u_origin_def.resolve_for_timeframe("1w").every == "1w"
    assert not hasattr(u_origin_def, "_every_explicit")

    u_every_base = nt.Universe(by=dvol, top=10, every="base")
    assert u_every_base.resolve_every_ns("4h") == parse_timeframe_ns("4h")

    # Pickle round-trip preserves ScheduleOrigin and pre-parsed min_age_spec
    unpickled_imp = pickle.loads(pickle.dumps(u_default_anchor))
    assert unpickled_imp == u_default_anchor
    assert unpickled_imp.schedule_origin is ScheduleOrigin.DEFAULT
    assert unpickled_imp.resolve_for_timeframe("1w").every == "1w"

    unpickled_exp = pickle.loads(pickle.dumps(u_explicit_1d))
    assert unpickled_exp.schedule_origin is ScheduleOrigin.EXPLICIT
    with pytest.raises(InvalidExprError, match="finer"):
        unpickled_exp.resolve_for_timeframe("1w")

    unpickled_age = pickle.loads(pickle.dumps(u_wall))
    assert unpickled_age.min_age_spec == u_wall.min_age_spec
    assert unpickled_age.min_age_spec is unpickled_age.min_age_spec


# --- 3. Strategy.universe Overloads, Two-Stage CSE DAG & HTF .cs Guard ---


def test_strategy_universe_overloads_and_mode_a_rank_by_validation() -> None:
    """Strategy.universe supports positional Universe or kwargs and enforces Mode A rank_by."""
    dvol = (close * volume).sma(14).tf("1d")
    spec = nt.Universe.top_k(
        20,
        by=dvol,
        where=close > 0.5,
        every="7d",
        buffer=5,
        min_age="30d",
        min_size=8,
        max_stale="2d",
        on_drop="exit",
        exclude=("USDCUSDT",),
    )

    s_pos = nt.Strategy("pos").universe(spec).weights(close.ret(5).cs.zscore())
    s_kw = (
        nt.Strategy("pos")
        .universe(
            where=close > 0.5,
            by=dvol,
            top=20,
            every="7d",
            buffer=5,
            min_age="30d",
            min_size=8,
            max_stale="2d",
            on_drop="exit",
            exclude=["USDCUSDT"],
        )
        .weights(close.ret(5).cs.zscore())
    )
    assert s_pos.universe_spec == s_kw.universe_spec

    # Explicit max_stale=None opt-out via Strategy.universe kwargs vs omitted default "1d"
    s_default_stale = nt.Strategy("ds").universe(by=dvol, top=10).weights(close.cs.demean())
    s_none_stale = (
        nt.Strategy("ns").universe(by=dvol, top=10, max_stale=None).weights(close.cs.demean())
    )
    assert s_default_stale.universe_spec.max_stale == "1d"
    assert s_none_stale.universe_spec.max_stale is None

    # Positional spec cannot combine with any keyword arguments
    with pytest.raises(InvalidExprError, match="cannot combine"):
        cast("Any", nt.Strategy("bad_mix").universe)(spec, buffer=0)
    with pytest.raises(InvalidExprError, match="Universe"):
        nt.Strategy("bad_type").universe(cast("Any", "not_a_universe"))

    # Weekly base_timeframe lifts implicit every="1d" to "1w", rejects explicit every="1d"
    dvol_base = (close * volume).sma(14)
    s_weekly_imp = nt.Strategy("wk_imp").universe(by=dvol_base, top=10).weights(close.cs.demean())
    plan_1w = s_weekly_imp.inspect(timeframe="1w")
    assert plan_1w.universe_spec.every == "1w"
    with pytest.raises(InvalidExprError, match="finer"):
        nt.Strategy("exp_1d").universe(by=dvol_base, top=10, every="1d").weights(
            close.cs.demean()
        ).inspect(timeframe="1w")

    # Mode A max_slots requires rank_by whenever universe_spec.is_ranked is True
    mode_a_ranked = (
        nt.Strategy("coins_in_play")
        .universe(top=8, by=dvol)
        .long(enter=close > sma(close, 20))
        .size(pct_equity=0.10, max_slots=4)
    )
    with pytest.raises(InvalidExprError, match="rank_by"):
        mode_a_ranked.inspect(timeframe="5m")

    mode_a_ok = mode_a_ranked.size(pct_equity=0.10, max_slots=4, rank_by=dvol)
    plan_a = mode_a_ok.inspect(timeframe="5m")
    assert plan_a.rank_by_slot is not None
    assert plan_a.universe_where_slot is not None


def test_two_stage_cs_dag_slot_isolation_and_by_timeframes() -> None:
    """_SlotBuilder shares per-symbol nodes while isolating Stage-1 and Stage-2 .cs slots."""
    dvol_1d = (close * volume).sma(14).tf("1d")
    oi_4h = (oi * close).sma(6).tf("4h")
    vix_guard = (close["^VIX"].tf("1w") < 35.0).as_float()

    # Identical .cs expression used in Stage-1 `by` AND Stage-2 `weights`!
    shared_cs_expr = dvol_1d.cs.rank() + oi_4h.cs.rank()
    where_expr = (close > 1.0) & (volume > 0.0)

    strat = (
        nt.Strategy("two_stage_isolation")
        .universe(where=where_expr, by=shared_cs_expr * vix_guard, top=20, buffer=5)
        .weights(shared_cs_expr - 1.0)
    )
    plan = strat.inspect(timeframe="1h")

    assert plan.universe_where_slot is not None
    select_slot = plan.slots[plan.universe_where_slot]
    assert isinstance(select_slot.expr, UniverseSelectExpr)
    assert select_slot.dtype is ExprDType.BOOL
    assert select_slot.is_per_symbol
    assert select_slot.uni_mask_slot is None

    # Bound reference-only ^VIX .tf("1w") must NOT pollute candidate freshness `by_timeframes`!
    assert select_slot.expr.by_timeframes == ("4h", "1d")
    assert "1w" in plan.timeframes
    assert "^VIX" in plan.referenced_symbols
    assert "oi" in plan.required_streams

    where_sid, by_sid = select_slot.expr.resolve_child_slots(select_slot.child_slots)
    assert where_sid is not None and by_sid is not None
    assert select_slot.child_slots == (where_sid, by_sid)
    assert where_sid < by_sid < plan.universe_where_slot
    assert plan.weights_slot is not None
    assert plan.universe_where_slot < plan.weights_slot

    # 1. Pure per-symbol dvol_1d and oi_4h are CSE-shared ONCE with uni_mask_slot=None
    dvol_slots = [s for s in plan.slots if ExprKey(s.expr) == ExprKey(dvol_1d)]
    oi_slots = [s for s in plan.slots if ExprKey(s.expr) == ExprKey(oi_4h)]
    assert len(dvol_slots) == 1 and dvol_slots[0].uni_mask_slot is None
    assert len(oi_slots) == 1 and oi_slots[0].uni_mask_slot is None

    # 2. dvol_1d.cs.rank() appears TWICE: Stage 1 (uni_mask_slot=where_sid) and
    #    Stage 2 (uni_mask_slot=plan.universe_where_slot)
    rank_slots = [s for s in plan.slots if ExprKey(s.expr) == ExprKey(dvol_1d.cs.rank())]
    assert len(rank_slots) == 2
    assert rank_slots[0].uni_mask_slot == where_sid
    assert rank_slots[1].uni_mask_slot == plan.universe_where_slot
    assert f"uni_mask=#{where_sid}" in str(plan)
    assert f"uni_mask=#{plan.universe_where_slot}" in str(plan)

    # 3. Also verify Stage-1 `where=None` + `.cs` in `by` vs Stage-2 `.cs` isolation
    strat_no_where = (
        nt.Strategy("no_where_two_stage")
        .universe(by=dvol_1d.cs.rank(), bottom=15)
        .weights(dvol_1d.cs.rank() - 0.5)
    )
    plan_nw = strat_no_where.inspect(timeframe="1h")
    assert plan_nw.universe_where_slot is not None
    sel_nw = plan_nw.slots[plan_nw.universe_where_slot]
    assert isinstance(sel_nw.expr, UniverseSelectExpr)
    assert sel_nw.expr.resolve_child_slots(sel_nw.child_slots)[0] is None
    nw_ranks = [s for s in plan_nw.slots if ExprKey(s.expr) == ExprKey(dvol_1d.cs.rank())]
    assert len(nw_ranks) == 2
    assert nw_ranks[0].uni_mask_slot is None
    assert nw_ranks[1].uni_mask_slot == plan_nw.universe_where_slot

    # 4. Lifting .cs ban in legacy fast-path universe(where=...) + Stage-2 isolation
    cs_where = close.cs.top(10)
    strat_legacy_cs = (
        nt.Strategy("legacy_cs_where").universe(where=cs_where).weights(close.cs.zscore())
    )
    plan_leg = strat_legacy_cs.inspect(timeframe="1h")
    assert plan_leg.universe_where_slot is not None
    leg_uni_slot = plan_leg.slots[plan_leg.universe_where_slot]
    assert not isinstance(leg_uni_slot.expr, UniverseSelectExpr)
    assert leg_uni_slot.uni_mask_slot is None
    assert plan_leg.weights_slot is not None
    assert plan_leg.slots[plan_leg.weights_slot].uni_mask_slot == plan_leg.universe_where_slot

    # 5. Parameter-only Universe(min_age="30d") produces 0-child per-symbol UniverseSelectExpr
    plan_age = (
        nt.Strategy("age_only").universe(min_age="30d").weights(close.cs.demean()).inspect("1h")
    )
    assert plan_age.universe_where_slot is not None
    age_slot = plan_age.slots[plan_age.universe_where_slot]
    assert isinstance(age_slot.expr, UniverseSelectExpr)
    assert age_slot.child_slots == ()
    assert age_slot.is_per_symbol

    # 6. _SlotBuilder is purely monotonic with zero ambient mutable stage state
    sb = _SlotBuilder(base_tf="1h")
    assert not hasattr(sb, "_uni_mask_slot")
    assert not hasattr(sb, "set_uni_mask_slot")
    w_sid = sb.intern_root(close > 1.0)
    cs_unmasked = sb.intern_root(close.cs.rank())
    cs_masked = sb.for_mask(w_sid).root(close.cs.rank())
    assert cs_unmasked != cs_masked
    assert sb.slots[cs_unmasked].uni_mask_slot is None
    assert sb.slots[cs_masked].uni_mask_slot == w_sid
    # Re-interning unmasked after masked still yields the original unmasked slot
    assert sb.intern_root(close.cs.rank()) == cs_unmasked


def test_stage2_htf_cs_static_guard() -> None:
    """Stage-2 (or masked Stage-1) CsExpr inside .tf(...) raises explicit InvalidExprError."""
    dvol = (close * volume).sma(14).tf("1d")

    # Bad: .cs wrapped inside .tf("1d") when a base-TF universe mask is active
    bad_stage2 = (
        nt.Strategy("bad_htf_cs")
        .universe(top=15, by=dvol)
        .weights((close.ret(5).cs.rank()).tf("1d"))
    )
    with pytest.raises(InvalidExprError, match=r"expr\.tf\('1d'\)\.cs"):
        bad_stage2.inspect(timeframe="1h")

    # Also bad when legacy universe(where=...) mask is active
    bad_where_htf = (
        nt.Strategy("bad_where_htf")
        .universe(where=close > 1.0)
        .weights((close.cs.zscore()).tf("4h"))
    )
    with pytest.raises(InvalidExprError, match=r"expr\.tf\('4h'\)\.cs"):
        bad_where_htf.inspect(timeframe="1h")

    # Also bad in Stage-1 `by` when Stage-1 `where` mask is active on base_tf
    bad_stage1_masked = (
        nt.Strategy("bad_stage1_masked")
        .universe(where=close > 1.0, top=15, by=((close * volume).cs.rank()).tf("1d"))
        .weights(close.cs.demean())
    )
    with pytest.raises(InvalidExprError, match=r"expr\.tf\('1d'\)\.cs"):
        bad_stage1_masked.inspect(timeframe="1h")

    # Good: .tf("1d") applied BEFORE .cs in Stage 2
    good_stage2 = (
        nt.Strategy("good_htf_cs")
        .universe(top=15, by=dvol)
        .weights(close.tf("1d").ret(5).cs.rank() - 0.5)
    )
    plan_good = good_stage2.inspect(timeframe="1h")
    assert plan_good.weights_slot is not None

    # Good: unmasked Stage-1 `by` (where=None) allows .cs inside .tf("1d")
    good_stage1 = (
        nt.Strategy("good_stage1_htf")
        .universe(top=15, by=((close * volume).sma(7).cs.rank()).tf("1d"))
        .weights(close.cs.demean())
    )
    assert good_stage1.inspect(timeframe="1h").universe_where_slot is not None

    # Good: matching base_timeframe == "1d" is not an HTF mismatch
    assert bad_stage2.inspect(timeframe="1d").weights_slot is not None


# --- 4. Expr[float].cs.long_short AST, CSE, Children & 1D/2D Kernels ---


def test_cs_long_short_ast_validation_canonicalization_and_children_order() -> None:
    """CsExpr(LONG_SHORT) validates specs, canonicalizes defaults, and orders children."""
    inv_vol = 1.0 / close.ret_vol(20)
    gate = volume > 0.0

    # Canonical default equivalence
    assert ExprKey(close.cs.long_short()) == ExprKey(
        close.cs.long_short(top=0.2, bottom=0.2, sides="both", gross=1.0)
    )
    assert ExprKey(close.cs.long_short(top=4)) == ExprKey(
        close.cs.long_short(top=4, bottom=4, sides="both")
    )
    assert ExprKey(close.cs.long_short(sides="long")) == ExprKey(
        close.cs.long_short(top=0.2, sides="long")
    )
    assert ExprKey(close.cs.long_short(sides="short")) == ExprKey(
        close.cs.long_short(bottom=0.2, sides="short")
    )
    # int count 1 vs quantile float 1.0 are structurally distinct
    assert ExprKey(close.cs.long_short(top=1, sides="long")) != ExprKey(
        close.cs.long_short(top=1.0, sides="long")
    )

    # Exact deterministic children() order: (operand, factor, weight_by, where) omitting None
    n_plain = close.cs.long_short(top=3)
    assert n_plain.op is CsOp.LONG_SHORT
    assert n_plain.dtype is ExprDType.FLOAT
    assert n_plain.children() == (close,)

    n_wb = close.cs.long_short(top=3, weight_by=inv_vol)
    assert n_wb.children() == (close, inv_vol)

    n_where = close.cs.long_short(top=3, where=gate)
    assert n_where.children() == (close, gate)

    n_both = close.cs.long_short(top=3, bottom=2, weight_by=inv_vol, where=gate, max_abs=0.2)
    assert n_both.children() == (close, inv_vol, gate)

    # Symbol rebinding works across all long_short variants
    rebound = n_both.rebind_symbol("BTCUSDT")
    assert rebound.referenced_symbols() == frozenset({"BTCUSDT"})
    assert not rebound.has_unbound_leaves()
    assert not close.cs.long_short(sides="long").rebind_symbol("BTCUSDT").has_unbound_leaves()
    assert not close.cs.long_short(sides="short").rebind_symbol("BTCUSDT").has_unbound_leaves()

    # Invalid arguments
    invalid_calls = [
        lambda: close.cs.long_short(top=True),
        lambda: close.cs.long_short(bottom=False),
        lambda: close.cs.long_short(top=0),
        lambda: close.cs.long_short(bottom=-2),
        lambda: close.cs.long_short(top=0.0),
        lambda: close.cs.long_short(top=0.51, sides="both"),
        lambda: close.cs.long_short(top=0.2, bottom=0.6, sides="both"),
        lambda: close.cs.long_short(top=1.01, sides="long"),
        lambda: close.cs.long_short(bottom=1.01, sides="short"),
        lambda: close.cs.long_short(top=math.nan),
        lambda: close.cs.long_short(sides="long", bottom=2),
        lambda: close.cs.long_short(sides="short", top=2),
        lambda: close.cs.long_short(sides=cast("Any", "neutral")),
        lambda: close.cs.long_short(gross=0.0),
        lambda: close.cs.long_short(gross=-1.0),
        lambda: close.cs.long_short(max_abs=0.0),
        lambda: close.cs.long_short(weight_by=cast("Any", gate)),
        lambda: close.cs.long_short(where=cast("Any", close)),
    ]
    for fn in invalid_calls:
        with pytest.raises(InvalidExprError):
            fn()
    with pytest.raises(InvalidExprError):
        _ = (open_ > 0.0).cs


def _eval_1d_and_2d(
    node: CsExpr[float],
    vals_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
    wb_2d: np.ndarray | None = None,
) -> np.ndarray:
    out_2d = eval_cs_op_2d(node, vals_2d, mask_2d, weight_by_2d=wb_2d)
    assert out_2d.shape == vals_2d.shape
    assert out_2d.dtype == np.float64
    for r in range(vals_2d.shape[0]):
        m_row = None if mask_2d is None else mask_2d[r]
        w_row = None if wb_2d is None else wb_2d[r]
        out_1d = eval_cs_op(node, vals_2d[r], m_row, weight_by=w_row)
        np.testing.assert_allclose(out_2d[r], out_1d, rtol=1e-12, atol=1e-12, equal_nan=False)
    return out_2d


def test_cs_long_short_ties_weight_by_filtering_waterfill_and_sides() -> None:
    """cs.long_short handles ties, zero dispersion, weight_by filtering, and symmetric caps."""
    # 1. All-zero / constant rows emit 0.0 on sides="both", but allocate cleanly on one-sided
    mat_ties = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # zero dispersion -> all 0.0
            [5.0, 5.0, 5.0, 5.0],  # constant dispersion -> all 0.0
            [0.0, 0.0, 0.0, 1.0],  # boundary tie across 0.0: short=[0, 1], long=[2, 3]!
            [1.0, 2.0, 2.0, 3.0],  # interior tie: short=[0, 1], long=[2, 3]!
        ],
        dtype=np.float64,
    )
    node_both_2 = close.cs.long_short(top=2, bottom=2, sides="both", gross=2.0)
    res_ties = _eval_1d_and_2d(node_both_2, mat_ties)
    np.testing.assert_allclose(res_ties[0], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(res_ties[1], [0.0, 0.0, 0.0, 0.0])
    # Single ascending mergesort: order=[0, 1, 2, 3] -> short=[0, 1] (-0.5), long=[2, 3] (+0.5)
    np.testing.assert_allclose(res_ties[2], [-0.5, -0.5, 0.5, 0.5])
    np.testing.assert_allclose(res_ties[3], [-0.5, -0.5, 0.5, 0.5])
    np.testing.assert_allclose(res_ties.sum(axis=1), [0.0, 0.0, 0.0, 0.0], atol=1e-12)

    # One-sided on constant row allocates +gross / -gross
    res_long_const = _eval_1d_and_2d(
        close.cs.long_short(top=1.0, sides="long", gross=1.0), mat_ties[:1]
    )
    np.testing.assert_allclose(res_long_const[0], [0.25, 0.25, 0.25, 0.25])
    res_short_const = _eval_1d_and_2d(
        close.cs.long_short(bottom=2, sides="short", gross=1.0), mat_ties[:1]
    )
    np.testing.assert_allclose(res_short_const[0], [-0.5, -0.5, 0.0, 0.0])

    # 2. Underfill when k_long + k_short > N_valid or floor(q * N_valid) == 0
    node_q20 = close.cs.long_short(top=0.2, bottom=0.2, gross=1.0)
    res_small = _eval_1d_and_2d(node_q20, np.array([[1.0, 2.0, 3.0, 4.0]]))  # floor(0.8) == 0
    np.testing.assert_allclose(res_small[0], [0.0, 0.0, 0.0, 0.0])

    node_k3 = close.cs.long_short(top=3, bottom=3, gross=1.0)
    res_overlap = _eval_1d_and_2d(node_k3, np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]))  # 3 + 3 > 5
    np.testing.assert_allclose(res_overlap[0], [0.0, 0.0, 0.0, 0.0, 0.0])

    # 3. weight_by pre-filters NaN, inf, 0.0, and negatives BEFORE N_valid & leg counts!
    vals_wb = np.array([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]], dtype=np.float64)
    wb_arr = np.array([[1.0, 0.0, -5.0, math.nan, math.inf, 3.0, 1.0, 3.0]], dtype=np.float64)
    # Valid lanes: [0 (val=10, wb=1), 5 (val=60, wb=3), 6 (val=70, wb=1), 7 (val=80, wb=3)]
    # N_valid = 4 -> q=0.5 gives k_short=2 (indices 0, 5) and k_long=2 (indices 6, 7)!
    node_wb = close.cs.long_short(top=0.5, bottom=0.5, gross=2.0, weight_by=volume)
    res_wb = _eval_1d_and_2d(node_wb, vals_wb, wb_2d=wb_arr)
    expected_wb = np.array([-0.25, 0.0, 0.0, 0.0, 0.0, -0.75, 0.25, 0.75], dtype=np.float64)
    np.testing.assert_allclose(res_wb[0], expected_wb, rtol=1e-12, atol=1e-12)
    assert abs(float(res_wb[0].sum())) <= 1e-12

    # Missing required weight_by raises ValueError
    with pytest.raises(ValueError, match="weight_by"):
        eval_cs_op(node_wb, vals_wb[0])
    with pytest.raises(ValueError, match="weight_by_2d"):
        eval_cs_op_2d(node_wb, vals_wb)

    # 4. Symmetric max_abs waterfill preserves exact dollar-neutrality on asymmetric legs!
    # top=4, bottom=1, gross=1.0, max_abs=0.15 -> leg_gross = min(0.5, 0.60, 0.15) = 0.15!
    vals_asym = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=np.float64)
    wb_asym = np.array([[10.0, 1.0, 100.0, 1.0, 1.0, 100.0]], dtype=np.float64)
    # Long leg (top 4): indices 2, 3, 4, 5 with wb=[100, 1, 1, 100], leg_gross=0.15, max_abs=0.15
    # Short leg (bottom 1): index 0 with wb=[10], leg_gross=0.15, max_abs=0.15 -> -0.15
    node_asym = close.cs.long_short(
        top=4, bottom=1, sides="both", gross=1.0, max_abs=0.15, weight_by=volume
    )
    res_asym = _eval_1d_and_2d(node_asym, vals_asym, wb_2d=wb_asym)
    assert abs(float(res_asym[0].sum())) <= 1e-12
    assert float(np.abs(res_asym[0]).max()) <= 0.15 + 1e-12
    np.testing.assert_allclose(res_asym[0, 0], -0.15, atol=1e-12)
    np.testing.assert_allclose(res_asym[0, 2:].sum(), 0.15, atol=1e-12)

    # Active intra-leg waterfill pinning: 3 long legs wb=[100, 1, 1], leg_gross=0.5, max_abs=0.2
    vals_pin = np.array([[-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    wb_pin = np.array([[1.0, 1.0, 100.0, 1.0, 1.0, 100.0]], dtype=np.float64)
    node_pin = close.cs.long_short(top=3, bottom=3, gross=1.0, max_abs=0.20, weight_by=volume)
    res_pin = _eval_1d_and_2d(node_pin, vals_pin, wb_2d=wb_pin)
    np.testing.assert_allclose(
        res_pin[0], [-0.15, -0.15, -0.20, 0.15, 0.15, 0.20], rtol=1e-12, atol=1e-12
    )

    # Empty 2D shapes return empty float64 matrices
    assert eval_cs_op_2d(node_q20, np.empty((0, 4))).shape == (0, 4)
    assert eval_cs_op_2d(node_q20, np.empty((3, 0))).shape == (3, 0)


# --- 5. Hypothesis Fuzzing for cs.long_short 1D/2D Parity & Portfolio Invariants ---

_ELEM_ST = st.one_of(
    st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.0, -1.0, 1.0, 2.0, 5e-324, 1e-300, math.nan, math.inf, -math.inf]),
)


@st.composite
def _long_short_inputs(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    t_len = draw(st.integers(min_value=1, max_value=8))
    n_cols = draw(st.integers(min_value=1, max_value=10))
    rows: list[list[float]] = []
    for _ in range(t_len):
        mode = draw(st.sampled_from(["mixed", "ties", "const", "nan"]))
        if mode == "const":
            v = draw(st.sampled_from([0.0, 3.5, -2.0]))
            rows.append([v] * n_cols)
        elif mode == "ties":
            rows.append(
                draw(
                    st.lists(
                        st.sampled_from([-1.0, 0.0, 1.0, math.nan]),
                        min_size=n_cols,
                        max_size=n_cols,
                    )
                )
            )
        elif mode == "nan":
            rows.append([math.nan] * n_cols)
        else:
            rows.append(draw(st.lists(_ELEM_ST, min_size=n_cols, max_size=n_cols)))
    vals = np.asarray(rows, dtype=np.float64)

    mask: np.ndarray | None = None
    if draw(st.booleans()):
        mask = np.asarray(
            [draw(st.lists(st.booleans(), min_size=n_cols, max_size=n_cols)) for _ in range(t_len)],
            dtype=np.bool_,
        )

    wb: np.ndarray | None = None
    if draw(st.booleans()):
        wb = np.asarray(
            [draw(st.lists(_ELEM_ST, min_size=n_cols, max_size=n_cols)) for _ in range(t_len)],
            dtype=np.float64,
        )
    return vals, mask, wb


@settings(max_examples=80, deadline=None)
@given(
    inputs=_long_short_inputs(),
    sides=st.sampled_from(["both", "long", "short"]),
    use_int_top=st.booleans(),
    top_int=st.integers(min_value=1, max_value=6),
    top_q=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
    use_int_bot=st.booleans(),
    bot_int=st.integers(min_value=1, max_value=6),
    bot_q=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
    gross=st.floats(min_value=0.1, max_value=3.0, allow_nan=False, allow_infinity=False),
    max_abs=st.one_of(
        st.none(),
        st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_prop_cs_long_short_1d_2d_parity_and_invariants(
    inputs: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
    sides: LongShortSides,
    use_int_top: bool,
    top_int: int,
    top_q: float,
    use_int_bot: bool,
    bot_int: int,
    bot_q: float,
    gross: float,
    max_abs: float | None,
) -> None:
    """1D and 2D cs.long_short match to 1e-12 and uphold neutrality, cap, and mask invariants."""
    vals, mask, wb = inputs
    top_arg: int | float | None = None if sides == "short" else (top_int if use_int_top else top_q)
    bot_arg: int | float | None = None if sides == "long" else (bot_int if use_int_bot else bot_q)
    node = close.cs.long_short(
        top=top_arg,
        bottom=bot_arg,
        sides=sides,
        gross=gross,
        max_abs=max_abs,
        weight_by=volume if wb is not None else None,
    )

    out_2d = _eval_1d_and_2d(node, vals, mask_2d=mask, wb_2d=wb)

    # Never emits NaN or inf anywhere
    assert bool(np.all(np.isfinite(out_2d)))

    # Invalid / masked / non-positive weight_by lanes MUST be strictly 0.0
    valid = np.isfinite(vals)
    if mask is not None:
        valid &= mask
    if wb is not None:
        valid &= np.isfinite(wb) & (wb > 0.0)
    assert bool(np.all(out_2d[~valid] == 0.0))

    # Max-abs cap holds everywhere
    if max_abs is not None:
        assert float(np.abs(out_2d).max(initial=0.0)) <= max_abs + 1e-11

    # Side signs & exact dollar neutrality
    if sides == "both":
        np.testing.assert_allclose(
            out_2d.sum(axis=1), np.zeros(vals.shape[0]), atol=1e-11, rtol=0.0
        )
        assert float(np.abs(out_2d).sum(axis=1).max(initial=0.0)) <= gross + 1e-11
    elif sides == "long":
        assert bool(np.all(out_2d >= 0.0))
        assert float(out_2d.sum(axis=1).max(initial=0.0)) <= gross + 1e-11
    else:
        assert bool(np.all(out_2d <= 0.0))
        assert float(np.abs(out_2d).sum(axis=1).max(initial=0.0)) <= gross + 1e-11
