"""Unit and BacktestEngine tests for CausalBarRollup, SleeveSpec, and CompositePortfolioModel."""

import json
import math
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

import polars as pl
import pytest

import naughty as nt
from naughty.expr import InvalidExprError
from naughty.portfolio import (
    BarHistoryEntry,
    BarSnapshot,
    CausalBarRollup,
    CompositePortfolioModel,
    PortfolioContext,
    PortfolioModel,
    SleeveSpec,
)

_T0_NS = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
_MIN_NS = 60_000_000_000
_HOUR_NS = 3_600_000_000_000


class _StatefulSleeveModel:
    """Strictly-causal stateful PortfolioModel helper for composition and parity tests."""

    def __init__(
        self,
        weight_schedule: Sequence[Mapping[str, float]] = (),
        *,
        required_streams: frozenset[str] = frozenset(),
        exclude_symbols: frozenset[str] = frozenset(),
        warmup_bars: int = 0,
        history_window: int = 0,
        dynamic_close_weight_sym: str | None = None,
    ) -> None:
        self.required_streams = required_streams
        self.exclude_symbols = exclude_symbols
        self.warmup_bars = warmup_bars
        self.history_window = history_window
        self._schedule = [dict(w) for w in weight_schedule]
        self._dynamic_sym = dynamic_close_weight_sym

        self.bar_events: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []
        self.contexts: list[PortfolioContext] = []
        self.bar_count: int = 0
        self.rebalance_count: int = 0
        self.cum_volume: dict[str, float] = {}
        self.cum_liq_buy: dict[str, float] = {}
        self.last_close: dict[str, float] = {}
        self.reset_count: int = 0

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        self.bar_count += 1
        self.bar_events.append(
            (ts_event, dict(bars), {sym: dict(vals) for sym, vals in aux.items()})
        )
        for sym, snap in bars.items():
            if math.isfinite(snap.close):
                self.last_close[sym] = snap.close
            if math.isfinite(snap.volume):
                self.cum_volume[sym] = self.cum_volume.get(sym, 0.0) + snap.volume
            lb = aux.get(sym, {}).get("liq_buy_usd")
            if lb is not None and math.isfinite(lb):
                self.cum_liq_buy[sym] = self.cum_liq_buy.get(sym, 0.0) + float(lb)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        self.contexts.append(ctx)
        idx = self.rebalance_count
        self.rebalance_count += 1
        if self._dynamic_sym is not None:
            sym = self._dynamic_sym
            vol = self.cum_volume.get(sym, 0.0)
            liq = self.cum_liq_buy.get(sym, 0.0)
            close_px = self.last_close.get(sym, 100.0)
            w = round(min(0.45, 0.05 + (vol + liq) / (close_px * 1000.0)), 6)
            return {sym: w}
        if idx < len(self._schedule):
            return dict(self._schedule[idx])
        if self._schedule:
            return dict(self._schedule[-1])
        return {}

    def save_state(self) -> dict[str, Any]:
        return {
            "bar_count": self.bar_count,
            "rebalance_count": self.rebalance_count,
            "cum_volume": dict(self.cum_volume),
            "cum_liq_buy": dict(self.cum_liq_buy),
            "last_close": dict(self.last_close),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.reset()
        self.bar_count = int(state.get("bar_count", 0))
        self.rebalance_count = int(state.get("rebalance_count", 0))
        self.cum_volume = {str(k): float(v) for k, v in state.get("cum_volume", {}).items()}
        self.cum_liq_buy = {str(k): float(v) for k, v in state.get("cum_liq_buy", {}).items()}
        self.last_close = {str(k): float(v) for k, v in state.get("last_close", {}).items()}

    def reset(self) -> None:
        self.bar_events.clear()
        self.contexts.clear()
        self.bar_count = 0
        self.rebalance_count = 0
        self.cum_volume.clear()
        self.cum_liq_buy.clear()
        self.last_close.clear()
        self.reset_count += 1


def _make_ctx(
    ts_event: int,
    symbols: tuple[str, ...],
    closes: Mapping[str, float],
    *,
    equity: float = 100_000.0,
    positions: Mapping[str, float] | None = None,
    actual_weights: Mapping[str, float] | None = None,
    active_mask: Mapping[str, bool] | None = None,
    bar_history: Mapping[str, tuple[BarHistoryEntry, ...]] | None = None,
) -> PortfolioContext:
    pos = dict(positions) if positions is not None else dict.fromkeys(symbols, 0.0)
    act_w = dict(actual_weights) if actual_weights is not None else dict.fromkeys(symbols, 0.0)
    mask = dict(active_mask) if active_mask is not None else dict.fromkeys(symbols, True)
    bars = {
        s: BarSnapshot(open=closes[s], high=closes[s], low=closes[s], close=closes[s], volume=10.0)
        for s in symbols
        if s in closes
    }
    return PortfolioContext(
        ts_event=ts_event,
        symbols=symbols,
        close=dict(closes),
        volume=dict.fromkeys(symbols, 10.0),
        aux={s: {} for s in symbols},
        positions=pos,
        actual_weights=act_w,
        equity=equity,
        active_mask=mask,
        bars=bars,
        bar_history=dict(bar_history) if bar_history is not None else {},
    )


# --- 1. CausalBarRollup ---


def test_causal_bar_rollup_1m_to_1h_ohlcv_and_aux_streams() -> None:
    rollup = CausalBarRollup(
        "1h",
        base_timeframe="1m",
        sum_streams=("custom_flow",),
        sum_funding=True,
    )
    assert rollup.target_timeframe == "1h"
    assert rollup.target_tf_ns == _HOUR_NS
    assert rollup.base_timeframe == "1m"
    assert rollup.base_tf_ns == _MIN_NS
    assert rollup.sum_funding is True
    assert {"buy_vol", "sell_vol", "liq_buy_usd", "liq_sell_usd", "funding", "custom_flow"} <= (
        rollup.sum_streams
    )

    emitted: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []
    # Feed 2 complete UTC hours: 00:01..01:00 and 01:01..02:00
    for m in range(1, 121):
        ts = _T0_NS + m * _MIN_NS
        base = 100.0 + m
        snap = BarSnapshot(
            open=base,
            high=base + (5.0 if m == 15 else 1.0),
            low=base - (4.0 if m == 30 else 0.5),
            close=base + 0.25,
            volume=2.0,
            is_ffilled=False,
        )
        aux_btc: dict[str, float] = {
            "buy_vol": 1.5,
            "sell_vol": 0.5,
            "liq_buy_usd": 100.0,
            "liq_sell_usd": 50.0,
            "funding": 0.0001,
            "custom_flow": 3.0,
            "oi": 1_000.0 + m if m != 60 else math.nan,  # NaN on final bar must NOT clobber!
            "mark_px": base + 0.1,
            "premium": 0.0005 * m,
            "spread": 0.02,
            "custom_gauge": 10.0 + m,
        }
        res = rollup.ingest(ts, {"BTC": snap}, {"BTC": aux_btc})
        if m % 60 != 0:
            assert res is None
        else:
            assert res is not None
            emitted.append((ts, res[0], res[1]))

    assert len(emitted) == 2

    # Hour 1: m=1..60, closes at T0 + 1h
    ts1, bars1, aux1 = emitted[0]
    assert ts1 == _T0_NS + _HOUR_NS
    b1 = bars1["BTC"]
    assert b1.open == pytest.approx(101.0)  # open of m=1
    assert b1.high == pytest.approx(161.0)  # m=60 has base+1 = 161.0 > m=15 (120.0)
    assert b1.low == pytest.approx(100.5)  # m=1 has base-0.5 = 100.5 < m=30 (126.0)
    assert b1.close == pytest.approx(160.25)  # close of m=60
    assert b1.volume == pytest.approx(120.0)  # 60 * 2.0
    assert b1.is_ffilled is False

    a1 = aux1["BTC"]
    assert a1["buy_vol"] == pytest.approx(90.0)
    assert a1["sell_vol"] == pytest.approx(30.0)
    assert a1["liq_buy_usd"] == pytest.approx(6_000.0)
    assert a1["liq_sell_usd"] == pytest.approx(3_000.0)
    assert a1["funding"] == pytest.approx(0.006)
    assert a1["custom_flow"] == pytest.approx(180.0)
    # oi was NaN at m=60, so latest finite reading from m=59 (1059.0) is preserved!
    assert a1["oi"] == pytest.approx(1_059.0)
    assert a1["mark_px"] == pytest.approx(160.1)
    assert a1["premium"] == pytest.approx(0.0005 * 60)
    assert a1["spread"] == pytest.approx(0.02)
    assert a1["custom_gauge"] == pytest.approx(70.0)

    # Hour 2: m=61..120, closes at T0 + 2h
    ts2, bars2, aux2 = emitted[1]
    assert ts2 == _T0_NS + 2 * _HOUR_NS
    assert bars2["BTC"].open == pytest.approx(161.0)
    assert bars2["BTC"].close == pytest.approx(220.25)
    assert bars2["BTC"].volume == pytest.approx(120.0)
    assert aux2["BTC"]["oi"] == pytest.approx(1_120.0)


def test_causal_bar_rollup_sum_funding_false_and_same_timeframe() -> None:
    # sum_funding=False -> funding uses latest valid reading instead of sum
    rollup_last_f = CausalBarRollup("1h", sum_funding=False)
    assert "funding" not in rollup_last_f.sum_streams
    for m in range(1, 61):
        ts = _T0_NS + m * _MIN_NS
        snap = BarSnapshot(open=10.0, high=11.0, low=9.0, close=10.5, volume=1.0)
        res = rollup_last_f.ingest(ts, {"ETH": snap}, {"ETH": {"funding": 0.0001 * m}})
        if m == 60:
            assert res is not None
            _, aux_out = res
            assert aux_out["ETH"]["funding"] == pytest.approx(0.006)

    # base_timeframe == target_timeframe -> flushes cleanly on every boundary
    same_tf = CausalBarRollup("1h", base_timeframe="1h")
    r0 = same_tf.ingest(
        _T0_NS,
        {"BTC": BarSnapshot(100.0, 102.0, 99.0, 101.0, 50.0)},
        {"BTC": {"oi": 500.0}},
    )
    assert r0 is not None
    assert r0[0]["BTC"].close == pytest.approx(101.0)
    assert r0[1]["BTC"]["oi"] == pytest.approx(500.0)

    # Duplicate timestamp <= last_flushed_ts is ignored
    assert (
        same_tf.ingest(
            _T0_NS,
            {"BTC": BarSnapshot(999.0, 999.0, 999.0, 999.0, 999.0)},
        )
        is None
    )

    r1 = same_tf.ingest(
        _T0_NS + _HOUR_NS,
        {"BTC": BarSnapshot(101.0, 105.0, 100.0, 104.0, 75.0)},
        {"BTC": {"oi": 600.0}},
    )
    assert r1 is not None
    assert r1[0]["BTC"].close == pytest.approx(104.0)
    assert r1[0]["BTC"].volume == pytest.approx(75.0)
    assert r1[1]["BTC"]["oi"] == pytest.approx(600.0)


def test_causal_bar_rollup_is_ffilled_handling() -> None:
    rollup = CausalBarRollup("1h", base_timeframe="1m")
    # Lead-ffill (m=1..10), fresh (m=11..20), trail-ffill (m=21..60) for MIXED;
    # All-ffill (m=1..60) for STALE (with bogus non-zero synthetic volume to prove no double-count!)
    out: tuple[dict[str, BarSnapshot], dict[str, dict[str, float]]] | None = None
    for m in range(1, 61):
        ts = _T0_NS + m * _MIN_NS
        if 11 <= m <= 20:
            mixed_snap = BarSnapshot(
                open=100.0 + m,
                high=102.0 + m,
                low=99.0 + m,
                close=101.0 + m,
                volume=5.0,
                is_ffilled=False,
            )
        else:
            mixed_snap = BarSnapshot(
                open=90.0,
                high=90.0,
                low=90.0,
                close=90.0,
                volume=999.0,  # synthetic ffill volume must NEVER be counted!
                is_ffilled=True,
            )
        stale_snap = BarSnapshot(
            open=50.0,
            high=50.0,
            low=50.0,
            close=50.0,
            volume=777.0,
            is_ffilled=True,
        )
        out = rollup.ingest(
            ts,
            {"MIXED": mixed_snap, "STALE": stale_snap},
            {"MIXED": {"liq_buy_usd": 10.0}, "STALE": {"oi": 250.0}},
        )

    assert out is not None
    closed_bars, closed_aux = out

    # MIXED: open from first fresh bar (m=11 -> 111.0), close from last fresh (m=20 -> 121.0),
    # volume = 10 fresh bars * 5.0 = 50.0, is_ffilled=False
    mb = closed_bars["MIXED"]
    assert mb.open == pytest.approx(111.0)
    assert mb.high == pytest.approx(122.0)
    assert mb.low == pytest.approx(110.0)
    assert mb.close == pytest.approx(121.0)
    assert mb.volume == pytest.approx(50.0)
    assert mb.is_ffilled is False
    assert closed_aux["MIXED"]["liq_buy_usd"] == pytest.approx(600.0)

    # STALE: all 60 bars ffilled -> O=H=L=C=50.0, volume=0.0, is_ffilled=True
    sb = closed_bars["STALE"]
    assert sb == BarSnapshot(
        open=50.0, high=50.0, low=50.0, close=50.0, volume=0.0, is_ffilled=True
    )
    assert closed_aux["STALE"]["oi"] == pytest.approx(250.0)


def test_causal_bar_rollup_mid_hour_save_load_parity() -> None:
    full = CausalBarRollup("1h", base_timeframe="1m")
    part_a = CausalBarRollup("1h", base_timeframe="1m")

    # Ingest minutes 1..30 into both
    for m in range(1, 31):
        ts = _T0_NS + m * _MIN_NS
        bars = {
            "BTC": BarSnapshot(100.0 + m, 101.0 + m, 99.0 + m, 100.5 + m, 3.0),
            "ETH": BarSnapshot(50.0, 50.0, 50.0, 50.0, 0.0, is_ffilled=True),
        }
        aux = {
            "BTC": {"liq_buy_usd": 25.0 * m, "oi": 1000.0 + m, "funding": 1e-5},
            "ETH": {"oi": 500.0 + m},
        }
        assert full.ingest(ts, bars, aux) is None
        assert part_a.ingest(ts, bars, aux) is None

    # Serialize mid-hour state strictly as JSON (allow_nan=False!) and restore into fresh rollup
    raw_state = part_a.save_state()
    json_blob = json.dumps(raw_state, allow_nan=False)
    part_b = CausalBarRollup("1h", base_timeframe="1m")
    part_b.load_state(json.loads(json_blob))

    full_res: tuple[dict[str, BarSnapshot], dict[str, dict[str, float]]] | None = None
    restored_res: tuple[dict[str, BarSnapshot], dict[str, dict[str, float]]] | None = None
    for m in range(31, 61):
        ts = _T0_NS + m * _MIN_NS
        bars = {
            "BTC": BarSnapshot(100.0 + m, 102.0 + m, 98.0 + m, 100.5 + m, 4.0),
            "ETH": BarSnapshot(50.0 + m, 51.0 + m, 49.0 + m, 50.2 + m, 2.0, is_ffilled=False),
        }
        aux = {
            "BTC": {"liq_buy_usd": 10.0 * m, "oi": 2000.0 + m, "funding": 2e-5},
            "ETH": {"oi": 800.0 + m},
        }
        full_res = full.ingest(ts, bars, aux)
        restored_res = part_b.ingest(ts, bars, aux)

    assert full_res is not None
    assert restored_res == full_res


def test_causal_bar_rollup_validation_errors() -> None:
    with pytest.raises(InvalidExprError):
        CausalBarRollup("invalid")
    with pytest.raises(InvalidExprError, match="integer multiple"):
        CausalBarRollup("1h", base_timeframe="7m")
    with pytest.raises(InvalidExprError, match="integer multiple"):
        CausalBarRollup("5m", base_timeframe="15m")
    with pytest.raises(InvalidExprError, match="sum_streams"):
        CausalBarRollup("1h", sum_streams=cast("Any", "liq_buy_usd"))
    with pytest.raises(InvalidExprError, match="sum_funding"):
        CausalBarRollup("1h", sum_funding=cast("Any", 1))


# --- 2. SleeveSpec & CompositePortfolioModel Validation & Strategy.inspect() ---


def test_sleeve_spec_and_composite_validation_and_inspect_metadata() -> None:
    m_1m = _StatefulSleeveModel(
        required_streams=frozenset({"liq_sell_usd"}),
        exclude_symbols=frozenset({"STABLEUSDT", "BTCUSDT"}),
        warmup_bars=15,
        history_window=4,
    )
    m_1h = _StatefulSleeveModel(
        required_streams=frozenset({"liq_buy_usd", "oi", "funding"}),
        exclude_symbols=frozenset({"STABLEUSDT"}),
        warmup_bars=26,
        history_window=3,
    )
    m_disabled = _StatefulSleeveModel(
        required_streams=frozenset({"unused_stream"}),
        exclude_symbols=frozenset({"ETHUSDT"}),
        warmup_bars=500,
        history_window=100,
    )

    comp = CompositePortfolioModel(
        [
            SleeveSpec("bounce", m_1m, timeframe="1m", weight_scale=1.0),
            SleeveSpec("squeeze", m_1h, timeframe="1h", weight_scale=1.0),
            SleeveSpec("disabled_sleeve", m_disabled, timeframe="15s", enabled=False),
        ],
        base_timeframe="1m",
        exclude_symbols=("EXPLICITUSDT",),
    )
    assert isinstance(comp, PortfolioModel)
    assert comp.required_streams == frozenset({"liq_sell_usd", "liq_buy_usd", "oi", "funding"})
    # Common exclude across enabled sleeves is {"STABLEUSDT"}, unioned with {"EXPLICITUSDT"}.
    # BTCUSDT is only excluded by bounce (not squeeze), so it stays in the composite universe!
    assert comp.exclude_symbols == frozenset({"STABLEUSDT", "EXPLICITUSDT"})
    assert comp.warmup_bars == 26 * 60
    assert comp.history_window == 4

    strat = nt.Strategy("desk").weights(model=comp, every="1m")
    plan = strat.inspect(
        timeframe="1m",
        instruments=[
            "BTCUSDT.BINANCE",
            "ETHUSDT.BINANCE",
            "STABLEUSDT.BINANCE",
            "EXPLICITUSDT.BINANCE",
        ],
    )
    assert plan.uses_portfolio_model is True
    assert plan.required_streams == frozenset({"liq_sell_usd", "liq_buy_usd", "oi", "funding"})
    assert plan.tradable_symbols == ("BTCUSDT", "ETHUSDT")
    assert plan.warmup_by_tf["1m"] == 1560

    # SleeveSpec & CompositePortfolioModel validation errors
    with pytest.raises(InvalidExprError, match="name"):
        SleeveSpec(" ", m_1m)
    with pytest.raises(InvalidExprError, match="PortfolioModel"):
        SleeveSpec("bad", cast("Any", object()))
    with pytest.raises(InvalidExprError, match="weight_scale"):
        SleeveSpec("bad", m_1m, weight_scale=-0.5)
    with pytest.raises(InvalidExprError, match="weight_scale"):
        SleeveSpec("bad", m_1m, weight_scale=math.nan)
    with pytest.raises(InvalidExprError, match="enabled"):
        SleeveSpec("bad", m_1m, enabled=cast("Any", 1))
    with pytest.raises(InvalidExprError, match="non-empty"):
        CompositePortfolioModel([])
    with pytest.raises(InvalidExprError, match="Duplicate sleeve name"):
        CompositePortfolioModel([SleeveSpec("dup", m_1m), SleeveSpec("dup", m_1h)])
    with pytest.raises(InvalidExprError, match="integer multiple"):
        CompositePortfolioModel([SleeveSpec("bad_tf", m_1h, timeframe="7m")], base_timeframe="5m")
    with pytest.raises(InvalidExprError, match="integer multiple"):
        CompositePortfolioModel([SleeveSpec("finer", m_1m, timeframe="1m")], base_timeframe="5m")
    with pytest.raises(InvalidExprError, match="cap_mode"):
        CompositePortfolioModel([SleeveSpec("ok", m_1m)], cap_mode=cast("Any", "gross"))
    with pytest.raises(InvalidExprError, match="max_short_weight_per_symbol"):
        CompositePortfolioModel([SleeveSpec("ok", m_1m)], max_short_weight_per_symbol=-0.1)


# --- 3. Caps (sleeve_gross vs net), Netting, Scaling, Leverage, Pause Gate ---


def test_caps_sleeve_gross_vs_net_netting_scaling_and_leverage() -> None:
    # Squeeze wants ALT -0.10, BTC -0.15
    # Listing wants ALT -0.10, BTC +0.25 (hedge)
    # Bounce wants ALT +0.05, BTC +0.20, ETH +0.50 (with weight_scale=0.5 -> +0.025, +0.10, +0.25)
    syms = ("BTC", "ETH", "ALT")
    closes = {"BTC": 100.0, "ETH": 50.0, "ALT": 10.0}

    def _run_mode(
        cap_mode: Any,
        *,
        max_long: float | None = None,
        max_short: float | None = None,
        max_gross: float | None = None,
    ) -> tuple[Mapping[str, float], CompositePortfolioModel]:
        sq = _StatefulSleeveModel([{"ALT": -0.10, "BTC": -0.15}])
        li = _StatefulSleeveModel([{"ALT": -0.10, "BTC": 0.25}])
        bo = _StatefulSleeveModel([{"ALT": 0.05, "BTC": 0.20, "ETH": 0.50}])
        comp = CompositePortfolioModel(
            [
                SleeveSpec("squeeze", sq, weight_scale=1.0),
                SleeveSpec("listing", li, weight_scale=1.0),
                SleeveSpec("bounce", bo, weight_scale=0.5),
            ],
            base_timeframe="1m",
            max_long_weight_per_symbol=max_long,
            max_short_weight_per_symbol=max_short,
            max_gross_leverage=max_gross,
            cap_mode=cap_mode,
        )
        ctx = _make_ctx(_T0_NS, syms, closes)
        return comp.target_weights(ctx), comp

    # A1. sleeve_gross mode with max_short=0.10:
    #     ALT shorting sleeves sum to -0.20 -> capped to -0.10 BEFORE netting against Bounce +0.025
    #     -> net ALT = -0.075.
    #     BTC short sleeve (-0.15) capped to -0.10 BEFORE netting against longs (+0.35)
    #     -> net BTC = +0.25.
    w_gross_s, comp_gross = _run_mode("sleeve_gross", max_short=0.10)
    assert w_gross_s["ALT"] == pytest.approx(-0.075)
    assert w_gross_s["BTC"] == pytest.approx(0.25)
    assert w_gross_s["ETH"] == pytest.approx(0.25)

    # A2. sleeve_gross mode with BOTH max_long=0.30 and max_short=0.10:
    #     BTC longs (0.35 -> 0.30) + BTC short (-0.15 -> -0.10) -> net BTC = +0.20!
    w_gross_both, _ = _run_mode("sleeve_gross", max_long=0.30, max_short=0.10)
    assert w_gross_both["ALT"] == pytest.approx(-0.075)
    assert w_gross_both["BTC"] == pytest.approx(0.20)
    assert w_gross_both["ETH"] == pytest.approx(0.25)

    # A3. sleeve_gross mode with max_long=0.30 only:
    #     BTC longs (0.35 -> 0.30) + BTC short (-0.15 uncapped) -> net BTC = +0.15!
    w_gross_l, _ = _run_mode("sleeve_gross", max_long=0.30)
    assert w_gross_l["BTC"] == pytest.approx(0.15)
    # sleeve_weights exposes UNSCALED weights as read-only telemetry
    assert comp_gross.sleeve_weights["bounce"]["ETH"] == pytest.approx(0.50)
    assert comp_gross.sleeve_weights["squeeze"]["ALT"] == pytest.approx(-0.10)
    with pytest.raises(TypeError):
        cast("Any", comp_gross.sleeve_weights)["bounce"] = {}
    with pytest.raises(TypeError):
        cast("Any", comp_gross.sleeve_weights["bounce"])["ETH"] = 0.0

    # B. net mode: ALT nets first to -0.20 + 0.025 = -0.175 -> capped to -0.10!
    #    BTC nets first to +0.35 - 0.15 = +0.20 <= 0.30 -> stays +0.20!
    w_net, _ = _run_mode("net", max_long=0.30, max_short=0.10)
    assert w_net["ALT"] == pytest.approx(-0.10)
    assert w_net["BTC"] == pytest.approx(0.20)
    assert w_net["ETH"] == pytest.approx(0.25)

    # C. max_gross_leverage scales proportionally when sum(|w|) exceeds cap
    #    Uncapped net: ALT=-0.175, BTC=+0.20, ETH=+0.25 -> gross=0.625; cap=0.50 -> factor=0.8
    w_lev, _ = _run_mode("sleeve_gross", max_gross=0.50)
    assert sum(abs(v) for v in w_lev.values()) == pytest.approx(0.50)
    assert w_lev["ALT"] == pytest.approx(-0.175 * 0.8)
    assert w_lev["BTC"] == pytest.approx(0.20 * 0.8)
    assert w_lev["ETH"] == pytest.approx(0.25 * 0.8)

    # D. max_gross_leverage = 0.0 flattens cleanly
    w_zero, _ = _run_mode("sleeve_gross", max_gross=0.0)
    assert dict(w_zero) == {}


def test_paused_exit_only_gate_on_base_and_coarser_sleeves() -> None:
    fast = _StatefulSleeveModel(
        [
            {"BTC": 0.20, "ETH": -0.30},  # step 0 (unpaused): open BTC long, ETH short
            {"BTC": 0.35, "ETH": -0.45, "SOL": 0.15},  # step 1 (paused): block increases & new SOL
            {"BTC": 0.10, "ETH": -0.10},  # step 2 (paused): allow reductions toward 0
            {"BTC": 0.15, "ETH": 0.20},  # step 3 (paused): block re-increase & block flip to long!
            {},  # step 4 (paused): allow full exit to 0
            {"SOL": 0.25},  # step 5 (unpaused): new entries allowed again
        ]
    )
    comp = CompositePortfolioModel([SleeveSpec("fast", fast)], base_timeframe="1m")
    syms = ("BTC", "ETH", "SOL")
    closes = {"BTC": 100.0, "ETH": 50.0, "SOL": 20.0}

    # Step 0: unpaused
    w0 = comp.target_weights(_make_ctx(_T0_NS, syms, closes))
    assert w0 == pytest.approx({"BTC": 0.20, "ETH": -0.30})

    # Pause!
    comp.paused = True
    assert comp.paused is True

    # Step 1: increases and new symbol SOL blocked
    w1 = comp.target_weights(_make_ctx(_T0_NS + _MIN_NS, syms, closes))
    assert w1 == pytest.approx({"BTC": 0.20, "ETH": -0.30})
    assert "SOL" not in w1

    # Step 2: reductions toward 0 allowed
    w2 = comp.target_weights(_make_ctx(_T0_NS + 2 * _MIN_NS, syms, closes))
    assert w2 == pytest.approx({"BTC": 0.10, "ETH": -0.10})

    # Step 3: BTC cannot re-increase above 0.10; ETH cannot flip from -0.10 to +0.20 (clamps to 0!)
    w3 = comp.target_weights(_make_ctx(_T0_NS + 3 * _MIN_NS, syms, closes))
    assert w3 == pytest.approx({"BTC": 0.10})
    assert "ETH" not in w3

    # Step 4: full exit allowed
    w4 = comp.target_weights(_make_ctx(_T0_NS + 4 * _MIN_NS, syms, closes))
    assert dict(w4) == {}

    # Step 5: unpause -> new entries resume
    comp.paused = False
    w5 = comp.target_weights(_make_ctx(_T0_NS + 5 * _MIN_NS, syms, closes))
    assert w5 == pytest.approx({"SOL": 0.25})


# --- 4. End-to-End nt.run() Mixed-Timeframe Desk + Coarser History ---


def test_composite_mixed_timeframes_end_to_end_nt_run() -> None:
    # Build 120 1m bars covering 00:01..02:00 UTC (2 exact hourly closes at 01:00 and 02:00)
    # Wait: start at 00:00..02:00 (121 bars) so 00:00, 01:00, 02:00 are exact hourly closes!
    n_bars = 121
    ts_ms = [(_T0_NS + i * _MIN_NS) // 1_000_000 for i in range(n_bars)]

    df_btc = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [100.0 + 0.01 * i for i in range(n_bars)],
            "high": [100.5 + 0.01 * i for i in range(n_bars)],
            "low": [99.5 + 0.01 * i for i in range(n_bars)],
            "close": [100.0 + 0.01 * i for i in range(n_bars)],
            "volume": [10.0] * n_bars,
            "liq_buy_usd": [50.0] * n_bars,
            "oi": [1_000.0 + i for i in range(n_bars)],
            "funding": [0.0001] * n_bars,
        }
    )
    df_alt = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [20.0 + 0.01 * i for i in range(n_bars)],
            "high": [20.2 + 0.01 * i for i in range(n_bars)],
            "low": [19.8 + 0.01 * i for i in range(n_bars)],
            "close": [20.0 + 0.01 * i for i in range(n_bars)],
            "volume": [25.0] * n_bars,
            "liq_buy_usd": [100.0] * n_bars,
            "oi": [500.0 + i for i in range(n_bars)],
            "funding": [0.0002] * n_bars,
        }
    )

    # 1m sleeve: always wants BTC +0.10 (tests cross-sleeve netting with 1h sleeves!)
    bounce = _StatefulSleeveModel(
        [{"BTCUSDT": 0.10}],
        required_streams=frozenset({"oi"}),
        warmup_bars=5,
    )
    # 1h sleeve 1 (squeeze): shorts ALTUSDT -0.15 and shorts BTCUSDT -0.05 at 00:00,
    # then at 01:00 shorts ALTUSDT -0.15 and BTCUSDT -0.05
    squeeze = _StatefulSleeveModel(
        [
            {"ALTUSDT": -0.15, "BTCUSDT": -0.05},  # 00:00
            {"ALTUSDT": -0.15, "BTCUSDT": -0.05},  # 01:00
            {"ALTUSDT": -0.15, "BTCUSDT": -0.05},  # 02:00
        ],
        required_streams=frozenset({"liq_buy_usd", "funding"}),
        warmup_bars=2,
        history_window=2,
    )
    # 1h sleeve 2 (listing): shorts ALTUSDT -0.15 + hedges BTCUSDT +0.15
    listing = _StatefulSleeveModel(
        [
            {"ALTUSDT": -0.15, "BTCUSDT": 0.15},  # 00:00
            {"ALTUSDT": -0.15, "BTCUSDT": 0.15},  # 01:00
            {"ALTUSDT": -0.15, "BTCUSDT": 0.15},  # 02:00
        ],
        required_streams=frozenset({"oi"}),
        warmup_bars=1,
    )

    comp = CompositePortfolioModel(
        [
            SleeveSpec("bounce", bounce, timeframe="1m"),
            SleeveSpec("squeeze", squeeze, timeframe="1h"),
            SleeveSpec("listing", listing, timeframe="1h"),
        ],
        base_timeframe="1m",
        # Caps Squeeze(-0.15) + Listing(-0.15) = -0.30 on ALT to -0.20
        max_short_weight_per_symbol=0.20,
        cap_mode="sleeve_gross",
    )

    strat = nt.Strategy("desk").weights(model=comp, every="1m", drift=0.0)
    plan = strat.inspect(timeframe="1m", instruments=["BTCUSDT.BINANCE", "ALTUSDT.BINANCE"])
    assert plan.required_streams == frozenset({"oi", "liq_buy_usd", "funding"})
    assert plan.warmup_by_tf["1m"] == 120  # 2 * 60

    res = nt.run(
        strat,
        data={"BTCUSDT": df_btc, "ALTUSDT": df_alt},
        timeframe="1m",
        capital=100_000.0,
        settle_funding=False,
    )
    assert math.isfinite(res.final_equity) and res.final_equity > 0.0

    # Bounce received all 121 1m bars; Squeeze & Listing received ONLY the 3 UTC hourly closes!
    assert bounce.bar_count == 121
    assert squeeze.bar_count == 3
    assert listing.bar_count == 3
    assert [ts for ts, _, _ in squeeze.bar_events] == [
        _T0_NS,
        _T0_NS + _HOUR_NS,
        _T0_NS + 2 * _HOUR_NS,
    ]
    # Check rolled 1h volume & summed aux on hour 2 close (01:00, 60 sub-bars 00:01..01:00)
    _, h1_bars, h1_aux = squeeze.bar_events[1]
    assert h1_bars["ALTUSDT"].volume == pytest.approx(60 * 25.0)
    assert h1_aux["ALTUSDT"]["liq_buy_usd"] == pytest.approx(60 * 100.0)
    assert h1_aux["ALTUSDT"]["funding"] == pytest.approx(60 * 0.0002)
    assert h1_aux["ALTUSDT"]["oi"] == pytest.approx(560.0)

    # Check coarser bar_history (history_window=2) passed into squeeze's PortfolioContext at 01:00
    assert len(squeeze.contexts) >= 2
    assert len(squeeze.contexts[0].bar_history["ALTUSDT"]) == 1
    assert len(squeeze.contexts[1].bar_history["ALTUSDT"]) == 2
    assert [e.ts_event for e in squeeze.contexts[1].bar_history["ALTUSDT"]] == [
        _T0_NS,
        _T0_NS + _HOUR_NS,
    ]

    # Verify BTC netting & ALT shared short cap on final sleeve weights:
    # BTC: bounce(+0.10) + listing(+0.15) + squeeze(-0.05) = +0.20
    # ALT: squeeze(-0.15) + listing(-0.15) = -0.30 -> capped to -0.20
    last_ctx = bounce.contexts[-1]
    assert last_ctx.actual_weights["BTCUSDT"] == pytest.approx(0.20, abs=0.02)
    assert last_ctx.actual_weights["ALTUSDT"] == pytest.approx(-0.20, abs=0.02)


# --- 5. Mid-Run save_state / load_state Roundtrip Parity ---


def test_composite_mid_hour_save_load_roundtrip_parity() -> None:
    def _build_composite() -> CompositePortfolioModel:
        s_fast = _StatefulSleeveModel(
            dynamic_close_weight_sym="BTC",
            required_streams=frozenset({"liq_buy_usd"}),
        )
        s_slow = _StatefulSleeveModel(
            dynamic_close_weight_sym="ALT",
            required_streams=frozenset({"liq_buy_usd", "oi"}),
            history_window=2,
        )
        return CompositePortfolioModel(
            [
                SleeveSpec("fast_1m", s_fast, timeframe="1m", weight_scale=0.5),
                SleeveSpec("slow_1h", s_slow, timeframe="1h", weight_scale=1.0),
            ],
            base_timeframe="1m",
            max_gross_leverage=0.80,
        )

    full = _build_composite()
    split_a = _build_composite()
    syms = ("BTC", "ALT")

    def _step(comp: CompositePortfolioModel, m: int) -> dict[str, float]:
        ts = _T0_NS + m * _MIN_NS
        btc_px = 100.0 + 0.2 * m
        alt_px = 20.0 + 0.05 * m
        bars = {
            "BTC": BarSnapshot(btc_px, btc_px + 0.5, btc_px - 0.5, btc_px, 12.0),
            "ALT": BarSnapshot(alt_px, alt_px + 0.2, alt_px - 0.2, alt_px, 30.0),
        }
        aux = {
            "BTC": {"liq_buy_usd": 50.0 + m, "oi": 1000.0 + m},
            "ALT": {"liq_buy_usd": 80.0 + 2.0 * m, "oi": 500.0 + m},
        }
        comp.on_bar(ts, bars, aux)
        ctx = _make_ctx(ts, syms, {"BTC": btc_px, "ALT": alt_px})
        return dict(comp.target_weights(ctx))

    # Run minutes 1..90 (splits strictly MID-HOUR inside hour 2!)
    for m in range(1, 91):
        w_full = _step(full, m)
        w_a = _step(split_a, m)
        assert w_a == pytest.approx(w_full)

    # Serialize via strict JSON (allow_nan=False) and restore into fresh CompositePortfolioModel
    saved_json = json.dumps(split_a.save_state(), allow_nan=False)
    split_b = _build_composite()
    split_b.load_state(json.loads(saved_json))

    # Continue minutes 91..150 (crosses 02:00 hourly boundary + mid-hour 3)
    for m in range(91, 151):
        w_full = _step(full, m)
        w_b = _step(split_b, m)
        assert w_b == pytest.approx(w_full)
        assert dict(split_b.sleeve_weights["fast_1m"]) == pytest.approx(
            dict(full.sleeve_weights["fast_1m"])
        )
        assert dict(split_b.sleeve_weights["slow_1h"]) == pytest.approx(
            dict(full.sleeve_weights["slow_1h"])
        )

    # Verify reset clears everything cleanly
    split_b.paused = True
    split_b.reset()
    assert split_b.paused is False
    assert dict(split_b.sleeve_weights["fast_1m"]) == {}
    assert dict(split_b.sleeve_weights["slow_1h"]) == {}


def test_per_sleeve_exclude_symbols_and_compiled_strategy_on_save_on_load() -> None:
    # Sleeve A excludes BTC; Sleeve B excludes nothing -> BTC stays in composite universe
    # but Sleeve A never sees BTC in on_bar or target_weights!
    s_a = _StatefulSleeveModel(
        [{"ETHUSDT": 0.25, "BTCUSDT": 0.50}],  # BTCUSDT should be stripped even if returned
        exclude_symbols=frozenset({"BTCUSDT"}),
    )
    s_b = _StatefulSleeveModel(
        [{"BTCUSDT": 0.30, "ETHUSDT": 0.10}],
        required_streams=frozenset({"oi"}),
    )
    comp = CompositePortfolioModel(
        [
            SleeveSpec("no_btc", s_a, timeframe="1m"),
            SleeveSpec("all_syms", s_b, timeframe="1h"),
        ],
        base_timeframe="1m",
    )
    assert comp.exclude_symbols == frozenset()

    ts_list = [_T0_NS + m * _MIN_NS for m in range(1, 31)]  # 30 minutes (mid-hour!)
    for m, ts in enumerate(ts_list, start=1):
        bars = {
            "BTCUSDT": BarSnapshot(100.0 + m, 101.0 + m, 99.0 + m, 100.5 + m, 10.0),
            "ETHUSDT": BarSnapshot(50.0 + m, 51.0 + m, 49.0 + m, 50.5 + m, 5.0),
        }
        aux = {"BTCUSDT": {"oi": 100.0 + m}, "ETHUSDT": {"oi": 50.0 + m}}
        comp.on_bar(ts, bars, aux)

    ctx = _make_ctx(ts_list[-1], ("BTCUSDT", "ETHUSDT"), {"BTCUSDT": 130.5, "ETHUSDT": 80.5})
    w = comp.target_weights(ctx)
    # Only ETHUSDT from no_btc (all_syms hasn't hit 01:00 boundary yet)
    assert w == pytest.approx({"ETHUSDT": 0.25})
    assert all("BTCUSDT" not in b for _, b, _ in s_a.bar_events)
    assert s_a.contexts[-1].symbols == ("ETHUSDT",)

    # Verify compiled NaughtyStrategy.on_save() / on_load() round-trip mid-hour
    strat_a = nt.compile_strategy(
        nt.Strategy("comp_ckpt").weights(model=comp, every="1m"),
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        timeframe="1m",
    )
    blob = strat_a.on_save()

    s_a2 = _StatefulSleeveModel(exclude_symbols=frozenset({"BTCUSDT"}))
    s_b2 = _StatefulSleeveModel(
        [{"BTCUSDT": 0.30, "ETHUSDT": 0.10}],
        required_streams=frozenset({"oi"}),
    )
    comp2 = CompositePortfolioModel(
        [
            SleeveSpec("no_btc", s_a2, timeframe="1m"),
            SleeveSpec("all_syms", s_b2, timeframe="1h"),
        ],
        base_timeframe="1m",
    )
    strat_b = nt.compile_strategy(
        nt.Strategy("comp_ckpt").weights(model=comp2, every="1m"),
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE"],
        timeframe="1m",
    )
    strat_b.on_load(blob)
    assert dict(comp2.sleeve_weights["no_btc"]) == pytest.approx({"ETHUSDT": 0.25})
    assert s_a2.bar_count == 30

    # Feed remaining 30 minutes (31..60) into both comp and comp2 -> hourly flush must match!
    for m in range(31, 61):
        ts = _T0_NS + m * _MIN_NS
        bars = {
            "BTCUSDT": BarSnapshot(100.0 + m, 101.0 + m, 99.0 + m, 100.5 + m, 10.0),
            "ETHUSDT": BarSnapshot(50.0 + m, 51.0 + m, 49.0 + m, 50.5 + m, 5.0),
        }
        aux = {"BTCUSDT": {"oi": 100.0 + m}, "ETHUSDT": {"oi": 50.0 + m}}
        comp.on_bar(ts, bars, aux)
        comp2.on_bar(ts, bars, aux)

    assert s_b.bar_count == 1
    assert s_b2.bar_count == 1
    assert s_b2.bar_events[0] == s_b.bar_events[0]


# --- 6. CausalBarRollup Gap-Flush Across Skipped Boundaries ---


def test_causal_bar_rollup_gap_flush_skipped_boundary() -> None:
    """Sparse 5s stream skipping exact :00:00 boundary (19:59:55 -> 20:00:05) flushes causally."""
    sec5 = 5 * 1_000_000_000
    h19 = _T0_NS + 19 * _HOUR_NS
    h20 = _T0_NS + 20 * _HOUR_NS
    h21 = _T0_NS + 21 * _HOUR_NS

    rollup = CausalBarRollup("1h", base_timeframe="5s")
    # Ingest 3 sub-bars inside hour 19: 19:00:05, 19:30:00, 19:59:55 (NO bar at 20:00:00!)
    assert (
        rollup.ingest(
            h19 + sec5,
            {"BTC": BarSnapshot(100.0, 102.0, 99.0, 101.0, 10.0)},
            {"BTC": {"quote_vol": 1000.0, "oi": 500.0}},
        )
        is None
    )
    assert (
        rollup.ingest(
            h19 + 30 * _MIN_NS,
            {"BTC": BarSnapshot(101.0, 108.0, 97.0, 104.0, 20.0)},
            {"BTC": {"quote_vol": 2000.0, "oi": 520.0}},
        )
        is None
    )
    assert (
        rollup.ingest(
            h20 - sec5,
            {"BTC": BarSnapshot(104.0, 105.0, 103.0, 104.5, 5.0)},
            {"BTC": {"quote_vol": 500.0, "oi": 530.0}},
        )
        is None
    )
    assert rollup.last_flushed_ts is None

    # Next tick skips 20:00:00 and arrives at 20:00:05 with a wildly different price (200.0)
    flushed = rollup.ingest(
        h20 + sec5,
        {"BTC": BarSnapshot(200.0, 210.0, 195.0, 205.0, 50.0)},
        {"BTC": {"quote_vol": 9999.0, "oi": 999.0}},
    )
    assert flushed is not None
    bars_h19, aux_h19 = flushed
    # Strictly causal: 20:00:05 bar MUST NOT leak into hour-19 rolled bar!
    assert rollup.last_flushed_ts == h20
    assert bars_h19["BTC"] == BarSnapshot(
        open=100.0,
        high=108.0,
        low=97.0,
        close=104.5,
        volume=35.0,
        is_ffilled=False,
    )
    assert aux_h19["BTC"]["quote_vol"] == pytest.approx(3500.0)
    assert aux_h19["BTC"]["oi"] == pytest.approx(530.0)

    # Late / duplicate ticks at or before 20:00:00 are safely ignored
    assert rollup.ingest(h20, {"BTC": BarSnapshot(1.0, 1.0, 1.0, 1.0, 1.0)}) is None
    assert rollup.ingest(h20 - sec5, {"BTC": BarSnapshot(1.0, 1.0, 1.0, 1.0, 1.0)}) is None

    # 20:00:10 accumulates into hour 20 together with 20:00:05, then closes cleanly at 21:00:00
    assert (
        rollup.ingest(
            h20 + 2 * sec5,
            {"BTC": BarSnapshot(205.0, 215.0, 200.0, 212.0, 10.0)},
            {"BTC": {"quote_vol": 2100.0, "oi": 1010.0}},
        )
        is None
    )
    flushed_h20 = rollup.ingest(
        h21,
        {"BTC": BarSnapshot(212.0, 213.0, 190.0, 208.0, 15.0)},
        {"BTC": {"quote_vol": 3100.0, "oi": 1020.0}},
    )
    assert flushed_h20 is not None
    assert rollup.last_flushed_ts == h21
    bars_h20, aux_h20 = flushed_h20
    assert bars_h20["BTC"] == BarSnapshot(
        open=200.0,
        high=215.0,
        low=190.0,
        close=208.0,
        volume=75.0,
        is_ffilled=False,
    )
    assert aux_h20["BTC"]["quote_vol"] == pytest.approx(9999.0 + 2100.0 + 3100.0)
    assert aux_h20["BTC"]["oi"] == pytest.approx(1020.0)


def test_causal_bar_rollup_multi_hour_gap_boundary_jump_and_flush_pending() -> None:
    """Multi-hour gaps, boundary-to-boundary jumps via ingest_all, and flush_pending()."""
    sec5 = 5 * 1_000_000_000
    h19 = _T0_NS + 19 * _HOUR_NS
    h20 = _T0_NS + 20 * _HOUR_NS
    h22 = _T0_NS + 22 * _HOUR_NS
    h23 = _T0_NS + 23 * _HOUR_NS
    h24 = _T0_NS + 24 * _HOUR_NS

    rollup = CausalBarRollup("1h", base_timeframe="5s")
    assert rollup.ingest(h19 + sec5, {"BTC": BarSnapshot(10.0, 11.0, 9.0, 10.5, 2.0)}) is None

    # Multi-hour gap (19:00:05 -> 22:00:05): flushes hour 19 with last_flushed_ts == 20:00:00
    emitted_gap = rollup.ingest_all(h22 + sec5, {"BTC": BarSnapshot(20.0, 22.0, 19.0, 21.0, 3.0)})
    assert len(emitted_gap) == 1
    assert emitted_gap[0][0] == h20
    assert emitted_gap[0][1]["BTC"].close == pytest.approx(10.5)
    assert rollup.last_flushed_ts == h20

    # Jump from unflushed hour 22 straight onto exact boundary 24:00:00 -> emits BOTH h23 & h24!
    emitted_two = rollup.ingest_all(h24, {"BTC": BarSnapshot(30.0, 33.0, 29.0, 32.0, 4.0)})
    assert len(emitted_two) == 2
    assert emitted_two[0][0] == h23
    assert emitted_two[0][1]["BTC"].close == pytest.approx(21.0)
    assert emitted_two[1][0] == h24
    assert emitted_two[1][1]["BTC"].close == pytest.approx(32.0)
    assert rollup.last_flushed_ts == h24

    # flush_pending(before_ts): no-op before bucket close, flushes once at/after close
    assert rollup.ingest(h24 + sec5, {"BTC": BarSnapshot(40.0, 41.0, 39.0, 40.5, 5.0)}) is None
    assert rollup.flush_pending(h24 + _HOUR_NS - 1) is None
    pend = rollup.flush_pending(h24 + _HOUR_NS)
    assert pend is not None
    assert pend[0] == h24 + _HOUR_NS
    assert pend[1]["BTC"].close == pytest.approx(40.5)
    assert rollup.flush_pending(h24 + _HOUR_NS + sec5) is None


def test_causal_bar_rollup_gap_flush_partial_symbols_and_save_load_parity() -> None:
    """Partial symbol presence on gap tick flushes ALL prior-bucket symbols & preserves parity."""
    sec5 = 5 * 1_000_000_000
    h19 = _T0_NS + 19 * _HOUR_NS
    h20 = _T0_NS + 20 * _HOUR_NS
    h21 = _T0_NS + 21 * _HOUR_NS

    ref = CausalBarRollup("1h", base_timeframe="5s")
    pre_gap = CausalBarRollup("1h", base_timeframe="5s")

    # Hour 19 has BOTH BTC and ETH
    for r in (ref, pre_gap):
        assert (
            r.ingest(
                h19 + sec5,
                {
                    "BTC": BarSnapshot(100.0, 102.0, 99.0, 101.0, 4.0),
                    "ETH": BarSnapshot(50.0, 52.0, 49.0, 51.0, 8.0),
                },
                {"BTC": {"quote_vol": 400.0}, "ETH": {"quote_vol": 400.0}},
            )
            is None
        )

    # Checkpoint BEFORE the gap -> restore into fresh rollup
    blob_before = json.dumps(pre_gap.save_state(), allow_nan=False)
    restored_before = CausalBarRollup("1h", base_timeframe="5s")
    restored_before.load_state(json.loads(blob_before))

    # At 20:00:05 ONLY ETH arrives (BTC absent!) -> BOTH BTC and ETH from hour 19 must flush!
    tick_2005 = (
        h20 + sec5,
        {"ETH": BarSnapshot(60.0, 62.0, 59.0, 61.0, 2.0)},
        {"ETH": {"quote_vol": 120.0}},
    )
    out_ref = ref.ingest(*tick_2005)
    out_pre = restored_before.ingest(*tick_2005)
    assert out_ref is not None
    assert out_pre == out_ref
    assert set(out_ref[0]) == {"BTC", "ETH"}
    assert out_ref[0]["BTC"].close == pytest.approx(101.0)
    assert out_ref[0]["ETH"].close == pytest.approx(51.0)
    assert ref.last_flushed_ts == h20

    # Checkpoint RIGHT AFTER the gap -> restore into fresh rollup -> close hour 20 at 21:00:00
    blob_after = json.dumps(restored_before.save_state(), allow_nan=False)
    restored_after = CausalBarRollup("1h", base_timeframe="5s")
    restored_after.load_state(json.loads(blob_after))

    tick_2100 = (
        h21,
        {"ETH": BarSnapshot(61.0, 65.0, 60.0, 64.0, 3.0)},
        {"ETH": {"quote_vol": 190.0}},
    )
    end_ref = ref.ingest(*tick_2100)
    end_after = restored_after.ingest(*tick_2100)
    assert end_ref is not None
    assert end_after == end_ref
    assert set(end_ref[0]) == {"ETH"}  # BTC never traded in hour 20
    assert end_ref[0]["ETH"].open == pytest.approx(60.0)
    assert end_ref[0]["ETH"].close == pytest.approx(64.0)
    assert end_ref[0]["ETH"].volume == pytest.approx(5.0)
    assert end_ref[1]["ETH"]["quote_vol"] == pytest.approx(310.0)


def test_composite_portfolio_model_gap_flush_across_skipped_hour_boundary() -> None:
    """CompositePortfolioModel delivers gap-flushed 1h bars and rebalances coarser sleeve."""
    sec5 = 5 * 1_000_000_000
    h19 = _T0_NS + 19 * _HOUR_NS
    h20 = _T0_NS + 20 * _HOUR_NS

    sleeve_1h = _StatefulSleeveModel([{"BTCUSDT": 0.40}], history_window=4)
    comp = CompositePortfolioModel(
        [SleeveSpec("hourly", sleeve_1h, timeframe="1h")],
        base_timeframe="5s",
    )

    # Feed 5s bars in hour 19 up to 19:59:55, skipping 20:00:00
    comp.on_bar(h19 + sec5, {"BTCUSDT": BarSnapshot(100.0, 102.0, 99.0, 101.0, 5.0)}, {})
    comp.on_bar(h20 - sec5, {"BTCUSDT": BarSnapshot(101.0, 103.0, 100.0, 102.5, 7.0)}, {})
    assert sleeve_1h.bar_count == 0

    # Jump to 20:00:05 -> triggers gap-flush of hour 19 with true UTC ts_event == 20:00:00
    ts_after_gap = h20 + sec5
    snap_after = BarSnapshot(150.0, 155.0, 149.0, 152.0, 9.0)
    comp.on_bar(ts_after_gap, {"BTCUSDT": snap_after}, {})
    assert sleeve_1h.bar_count == 1
    assert sleeve_1h.bar_events[0][0] == h20
    assert sleeve_1h.bar_events[0][1]["BTCUSDT"].close == pytest.approx(102.5)
    assert sleeve_1h.bar_events[0][1]["BTCUSDT"].volume == pytest.approx(12.0)

    ctx = PortfolioContext(
        ts_event=ts_after_gap,
        symbols=("BTCUSDT",),
        close={"BTCUSDT": 152.0},
        volume={"BTCUSDT": 9.0},
        aux={"BTCUSDT": {}},
        positions={"BTCUSDT": 0.0},
        actual_weights={"BTCUSDT": 0.0},
        equity=100_000.0,
        active_mask={"BTCUSDT": True},
        bars={"BTCUSDT": snap_after},
        bar_history={},
    )
    weights = comp.target_weights(ctx)
    assert weights == pytest.approx({"BTCUSDT": 0.40})
    assert len(sleeve_1h.contexts) == 1
    assert sleeve_1h.contexts[0].bar_history["BTCUSDT"][-1].ts_event == h20
