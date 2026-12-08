"""Unit and BacktestEngine tests for PortfolioModel, hybrid drift, and ffill_limit."""

import math
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
import pytest
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    CryptoPerpetual,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    Price,
    PriceType,
    Quantity,
    Symbol,
    Venue,
)

import naughty as nt
from conftest import HOUR_NS as _HOUR_NS
from conftest import T0_NS as _T0_NS
from conftest import make_bar_type as _bar_type
from conftest import make_linear_perp
from naughty import (
    BarFreshness,
    BarSnapshot,
    PortfolioContext,
    PortfolioModel,
    Strategy,
    WeightsSpec,
    close,
    compile_strategy,
    when,
)
from naughty.compiler import RebalancePhase
from naughty.expr import CompilationError, InvalidExprError
from naughty.strategy import DriftMode, StrategyMode
from naughty.streams import AdapterCapabilities, AdapterDataBundle


def _make_perp(
    symbol: str,
    venue_name: str = "BINANCE",
    *,
    min_qty: str = "0.001",
    min_notional: float = 5.0,
) -> CryptoPerpetual:
    return make_linear_perp(
        symbol,
        venue_name,
        min_qty=min_qty,
        min_notional=min_notional,
        margin_init="0.1",
        margin_maint="0.05",
        lot_size="0.001",
    )


def _make_bar(
    bar_type: BarType,
    ts_event: int,
    close_px: float,
    *,
    volume: float = 100.0,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close_px:.2f}"),
        high=Price.from_str(f"{close_px:.2f}"),
        low=Price.from_str(f"{close_px:.2f}"),
        close=Price.from_str(f"{close_px:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts_event,
        ts_init=ts_event,
    )


def _run_engine(
    strat: Any,
    instruments: Sequence[CryptoPerpetual],
    bars: Sequence[Bar],
    *,
    capital: float = 100_000.0,
) -> BacktestEngine:
    engine = BacktestEngine(
        BacktestEngineConfig(
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    venue = instruments[0].id.venue
    usdt = Currency.from_str("USDT")
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(capital, usdt)],
        base_currency=usdt,
        default_leverage=Decimal("10"),
        fill_model=DefaultFillModel(prob_fill_on_limit=1.0, prob_slippage=0.0),
        fee_model=MakerTakerFeeModel(Decimal("0.0"), Decimal("0.0")),
    )
    for inst in instruments:
        engine.add_instrument(inst)
    engine.add_data(sorted(bars, key=lambda b: int(b.ts_event)))
    engine.add_strategy(strat)
    engine.run()
    return engine


class _RecordingModel:
    """Minimal strictly-causal PortfolioModel recording bar & rebalance calls."""

    def __init__(
        self,
        weight_schedule: Sequence[Mapping[str, float]] | None = None,
        *,
        required_streams: frozenset[str] = frozenset(),
        exclude_symbols: frozenset[str] = frozenset(),
        warmup_bars: int = 0,
        history_window: int = 0,
    ) -> None:
        self.required_streams = required_streams
        self.exclude_symbols = exclude_symbols
        self.warmup_bars = warmup_bars
        self.history_window = history_window
        self._schedule = list(weight_schedule or [])
        self.bar_events: list[tuple[int, dict[str, BarSnapshot], dict[str, dict[str, float]]]] = []
        self.contexts: list[PortfolioContext] = []
        self.rebalance_count: int = 0
        self.reset_count: int = 0
        self.sum_close: dict[str, float] = {}

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        self.bar_events.append(
            (
                ts_event,
                dict(bars),
                {sym: dict(vals) for sym, vals in aux.items()},
            )
        )
        for sym, snap in bars.items():
            if math.isfinite(snap.close):
                self.sum_close[sym] = self.sum_close.get(sym, 0.0) + snap.close

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        self.contexts.append(ctx)
        idx = self.rebalance_count
        self.rebalance_count += 1
        if idx < len(self._schedule):
            return dict(self._schedule[idx])
        if self._schedule:
            return dict(self._schedule[-1])
        return {}

    def save_state(self) -> dict[str, Any]:
        return {
            "rebalance_count": self.rebalance_count,
            "sum_close": dict(self.sum_close),
            "seen_timestamps": [ts for ts, _, _ in self.bar_events],
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.rebalance_count = int(state.get("rebalance_count", 0))
        raw_sums = state.get("sum_close", {})
        self.sum_close = {str(k): float(v) for k, v in raw_sums.items()}

    def reset(self) -> None:
        self.bar_events.clear()
        self.contexts.clear()
        self.rebalance_count = 0
        self.sum_close.clear()
        self.reset_count += 1


class _StubAdapter:
    """Minimal AdapterProtocol stub to verify static required_streams validation."""

    def __init__(self, name: str, provides_streams: frozenset[str]) -> None:
        self._name = name
        self._provides_streams = provides_streams

    @property
    def name(self) -> str:
        return self._name

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_streams=self._provides_streams,
            symbols=frozenset({"BTCUSDT", "ETHUSDT", "STABLEUSDT"}),
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol in {"BTCUSDT", "ETHUSDT", "STABLEUSDT"}

    def load_backtest(
        self,
        plan: Any,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe, symbols, start, end
        return None


# --- 1. DSL, Protocol & Strategy.inspect() Validation ---


def test_portfolio_model_protocol_and_weights_validation() -> None:
    model = _RecordingModel(
        required_streams=frozenset({"qv", "funding"}),
        exclude_symbols=frozenset({"STABLEUSDT"}),
        warmup_bars=48,
        history_window=5,
    )
    assert isinstance(model, PortfolioModel)
    assert not isinstance(object(), PortfolioModel)

    strat = Strategy("pm_test").weights(
        model=model,
        every="6h",
        drift=0.0015,
        rel_drift=0.20,
        always_close_zero=True,
    )
    assert strat.weights_spec is not None
    assert isinstance(strat.weights_spec, WeightsSpec)
    assert strat.weights_spec.is_model is True
    assert strat.weights_spec.is_dict is False
    assert strat.weights_spec.drift == pytest.approx(0.0015)
    assert strat.weights_spec.rel_drift == pytest.approx(0.20)
    assert strat.weights_spec.always_close_zero is True
    assert strat.weights_spec.drift_mode is DriftMode.PER_LEG

    plan = strat.inspect(
        timeframe="1h",
        instruments=["BTCUSDT.BINANCE", "ETHUSDT.BINANCE", "STABLEUSDT.BINANCE"],
    )
    assert plan.mode is StrategyMode.MODE_B
    assert plan.uses_portfolio_model is True
    assert plan.required_streams == frozenset({"qv", "funding"})
    assert plan.tradable_symbols == ("BTCUSDT", "ETHUSDT")
    assert plan.warmup_by_tf["1h"] == 48
    assert "uses_portfolio_model: True" in str(plan)

    # Adapter missing required_streams -> static CompilationError
    with pytest.raises(CompilationError, match="requires auxiliary stream"):
        strat.use(_StubAdapter("no_qv", frozenset({"funding"}))).inspect(timeframe="1h")

    # Adapter supplying all required_streams -> succeeds and honors exclude_symbols
    ok_plan = strat.use(_StubAdapter("full", frozenset({"qv", "funding"}))).inspect(timeframe="1h")
    assert ok_plan.tradable_symbols == ("BTCUSDT", "ETHUSDT")

    # Mutually exclusive target vs model, invalid rel_drift/always_close_zero/ffill_limit
    with pytest.raises(InvalidExprError, match="cannot combine"):
        Strategy("bad").weights(close, model=cast("Any", model))
    with pytest.raises(InvalidExprError, match="requires either"):
        cast("Any", Strategy("bad")).weights()
    with pytest.raises(InvalidExprError, match="weights\\(model="):
        Strategy("bad").weights(cast("Any", model))
    with pytest.raises(InvalidExprError, match="rel_drift"):
        Strategy("bad").weights(model=model, rel_drift=-0.1)
    with pytest.raises(InvalidExprError, match="always_close_zero"):
        Strategy("bad").weights(model=model, always_close_zero=cast("Any", 1))
    with pytest.raises(InvalidExprError, match="ffill_limit"):
        strat.compile(
            instruments=["BTCUSDT.BINANCE"],
            timeframe="1h",
            ffill_limit=-1,
        )
    with pytest.raises(InvalidExprError, match="ffill_limit"):
        strat.compile(
            instruments=["BTCUSDT.BINANCE"],
            timeframe="1h",
            ffill_limit=cast("Any", True),
        )


def test_portfolio_model_invalid_optional_metadata_rejected() -> None:
    bad_streams = _RecordingModel()
    bad_streams.required_streams = cast("Any", "qv")
    with pytest.raises(InvalidExprError, match="required_streams"):
        Strategy("bad").weights(model=bad_streams)

    bad_excl = _RecordingModel()
    bad_excl.exclude_symbols = cast("Any", "BTC")
    with pytest.raises(InvalidExprError, match="exclude_symbols"):
        Strategy("bad").weights(model=bad_excl)

    bad_warmup = _RecordingModel()
    bad_warmup.warmup_bars = -5
    with pytest.raises(InvalidExprError, match="warmup_bars"):
        Strategy("bad").weights(model=bad_warmup)

    bad_hist = _RecordingModel()
    bad_hist.history_window = cast("Any", True)
    with pytest.raises(InvalidExprError, match="history_window"):
        Strategy("bad").weights(model=bad_hist)


# --- 2. PortfolioModel Backtest Execution, Aux Streams, Schedule & History ---


def test_portfolio_model_bar_accumulation_aux_schedule_and_history() -> None:
    btc = _make_perp("BTCUSDT")
    eth = _make_perp("ETHUSDT")
    bt_btc = _bar_type(btc.id)
    bt_eth = _bar_type(eth.id)

    model = _RecordingModel(
        weight_schedule=[
            {"BTCUSDT": 0.40, "ETHUSDT": -0.20},  # t=0h (boundary)
            {"BTCUSDT": -0.30, "ETHUSDT": 0.30},  # t=4h (boundary)
        ],
        required_streams=frozenset({"qv", "funding"}),
        history_window=3,
    )
    strat = compile_strategy(
        Strategy("pm_sched").weights(model=model, every="4h"),
        instruments=[btc.id, eth.id],
        timeframe="1h",
    )

    ts_list = [_T0_NS + h * _HOUR_NS for h in range(5)]
    strat.naughty_ingest_aux_series(
        {
            ("BTCUSDT", "1h"): (
                np.array(ts_list, dtype=np.int64),
                {
                    "qv": np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
                    "funding": np.array([1e-4, 2e-4, 3e-4, 4e-4, 5e-4]),
                },
            ),
            ("ETHUSDT", "1h"): (
                np.array(ts_list, dtype=np.int64),
                {"qv": np.array([5.0, 6.0, 7.0, 8.0, 9.0])},
            ),
        }
    )

    bars: list[Bar] = []
    for h, ts in enumerate(ts_list):
        bars.append(_make_bar(bt_btc, ts, 100.0 + h))
        bars.append(_make_bar(bt_eth, ts, 50.0 + h))

    engine = _run_engine(strat, [btc, eth], bars)

    # on_bar called on EVERY 1h flushed bar (5 bars)
    assert len(model.bar_events) == 5
    assert [ts for ts, _, _ in model.bar_events] == ts_list
    assert model.bar_events[2][1]["BTCUSDT"].close == pytest.approx(102.0)
    assert model.bar_events[2][1]["BTCUSDT"].is_ffilled is False
    assert model.bar_events[2][2]["BTCUSDT"] == {"qv": 30.0, "funding": 3e-4}
    assert model.bar_events[2][2]["ETHUSDT"] == {"qv": 7.0}

    # target_weights called ONLY on 4h boundaries (t=0h and t=4h)
    assert len(model.contexts) == 2
    ctx0, ctx1 = model.contexts
    assert ctx0.ts_event == ts_list[0]
    assert ctx0.symbols == ("BTCUSDT", "ETHUSDT")
    assert ctx0.positions == {"BTCUSDT": 0.0, "ETHUSDT": 0.0}
    assert len(ctx0.bar_history["BTCUSDT"]) == 1
    assert ctx0.bar_history["BTCUSDT"][0].ts_event == ts_list[0]

    # At t=4h: positions reflect the t=0h rebalance, and history is bounded to maxlen=3
    assert ctx1.ts_event == ts_list[4]
    assert ctx1.positions["BTCUSDT"] > 0.0
    assert ctx1.positions["ETHUSDT"] < 0.0
    assert ctx1.actual_weights["BTCUSDT"] == pytest.approx(0.40, abs=0.03)
    assert ctx1.actual_weights["ETHUSDT"] == pytest.approx(-0.20, abs=0.03)
    assert len(ctx1.bar_history["BTCUSDT"]) == 3
    assert [e.ts_event for e in ctx1.bar_history["BTCUSDT"]] == ts_list[2:5]
    assert ctx1.aux["BTCUSDT"] == {"qv": 50.0, "funding": 5e-4}

    # Final positions flipped at t=4h to short BTC (-0.30) and long ETH (+0.30)
    assert float(engine.portfolio.net_position(btc.id)) < 0.0
    assert float(engine.portfolio.net_position(eth.id)) > 0.0

    # on_reset invokes model.reset()
    strat.on_reset()
    assert model.reset_count == 1
    assert model.bar_events == []
    assert model.rebalance_count == 0


# --- 3. Hybrid Drift Buffer & always_close_zero ---


def test_hybrid_drift_and_always_close_zero_true_vs_false() -> None:
    btc = _make_perp("BTCUSDT")
    bt_btc = _bar_type(btc.id)

    # Step 0: open +0.50
    # Step 1: target +0.54 (|0.54 - 0.50| = 0.04 < max(0.02, 0.20 * 0.54 = 0.108)) -> SUPPRESSED!
    # Step 2: target +0.65 (|0.65 - 0.50| = 0.15 >= max(0.02, 0.20 * 0.65 = 0.13)) -> EXECUTES!
    # Step 3: target +0.01 (big trim to small position) -> EXECUTES!
    # Step 4: target  0.00 (|0.0 - 0.01| = 0.01 < drift=0.02):
    #   - always_close_zero=True  -> EXECUTES (flattens to 0.0!)
    #   - always_close_zero=False -> SUPPRESSED (stays open at ~0.01!)
    schedule = [
        {"BTCUSDT": 0.50},
        {"BTCUSDT": 0.54},
        {"BTCUSDT": 0.65},
        {"BTCUSDT": 0.01},
        {"BTCUSDT": 0.00},
    ]
    bars = [_make_bar(bt_btc, _T0_NS + h * _HOUR_NS, 100.0) for h in range(5)]

    model_close = _RecordingModel(weight_schedule=schedule)
    strat_close = compile_strategy(
        Strategy("hybrid_close").weights(
            model=model_close,
            drift=0.02,
            rel_drift=0.20,
            always_close_zero=True,
        ),
        instruments=[btc.id],
        timeframe="1h",
    )
    eng_close = _run_engine(strat_close, [btc], bars)
    # Rebalances on steps 0, 2, 3, 4 (step 1 suppressed by rel_drift=0.20!)
    assert strat_close.naughty_diagnostics()["rebalances"] == 4
    assert abs(float(eng_close.portfolio.net_position(btc.id))) <= 1e-12

    model_keep = _RecordingModel(weight_schedule=schedule)
    strat_keep = compile_strategy(
        Strategy("hybrid_keep").weights(
            model=model_keep,
            drift=0.02,
            rel_drift=0.20,
            always_close_zero=False,
        ),
        instruments=[btc.id],
        timeframe="1h",
    )
    eng_keep = _run_engine(strat_keep, [btc], bars)
    # Rebalances on steps 0, 2, 3 only (step 1 suppressed by rel_drift, step 4 suppressed by drift!)
    assert strat_keep.naughty_diagnostics()["rebalances"] == 3
    assert float(eng_keep.portfolio.net_position(btc.id)) == pytest.approx(10.0, abs=0.1)


# --- 4. ffill_limit Delisting Flatten & Recovery ---


def test_ffill_limit_delisting_flatten_and_resume() -> None:
    btc = _make_perp("BTCUSDT")
    delist = _make_perp("DELISTUSDT")
    bt_btc = _bar_type(btc.id)
    bt_delist = _bar_type(delist.id)

    # Model always asks for +0.40 in both symbols (even when DELIST is stale!)
    model = _RecordingModel(
        weight_schedule=[{"BTCUSDT": 0.40, "DELISTUSDT": 0.40}],
    )
    strat = compile_strategy(
        Strategy("delist_test").weights(
            model=model,
            drift=0.05,
            always_close_zero=False,  # Stale delist flatten must STILL execute!
        ),
        instruments=[btc.id, delist.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=2,
    )

    bars: list[Bar] = []
    # 6 hourly bars for BTC; DELIST present on h=0 and h=5, missing on h=1,2,3,4
    for h in range(6):
        ts = _T0_NS + h * _HOUR_NS
        bars.append(_make_bar(bt_btc, ts, 100.0))
        if h in (0, 5):
            bars.append(_make_bar(bt_delist, ts, 50.0))

    engine = _run_engine(strat, [btc, delist], bars)

    # h=0: FRESH both -> active_mask both True
    assert model.contexts[0].active_mask == {"BTCUSDT": True, "DELISTUSDT": True}
    assert model.bar_events[0][1]["DELISTUSDT"].is_ffilled is False

    # h=1 (streak=1 <= 2) & h=2 (streak=2 <= 2): FFILLED -> active True, position held!
    for h in (1, 2):
        assert model.contexts[h].active_mask["DELISTUSDT"] is True
        assert model.bar_events[h][1]["DELISTUSDT"].is_ffilled is True
        assert model.contexts[h].positions["DELISTUSDT"] > 0.0

    # h=3 (streak=3 > 2): STALE_EXPIRED -> NOT in on_bar, active_mask False, flattened!
    assert "DELISTUSDT" not in model.bar_events[3][1]
    assert model.contexts[3].active_mask["DELISTUSDT"] is False
    assert model.contexts[3].positions["DELISTUSDT"] > 0.0  # pre-flatten on h=3

    # h=4 (streak=4 > 2): already flat after h=3 flatten, stays flat!
    assert "DELISTUSDT" not in model.bar_events[4][1]
    assert model.contexts[4].active_mask["DELISTUSDT"] is False
    assert abs(model.contexts[4].positions["DELISTUSDT"]) <= 1e-12

    # h=5: DELIST resumes fresh bar -> active_mask True, streak resets to 0, re-opens!
    assert model.bar_events[5][1]["DELISTUSDT"].is_ffilled is False
    assert model.contexts[5].active_mask["DELISTUSDT"] is True
    assert float(engine.portfolio.net_position(delist.id)) > 0.0
    assert int(strat._tape.missing_streak[0, 1]) == 0
    assert bool(strat._tape.stale_expired[0, 1]) is False


def test_ffill_limit_none_preserves_indefinite_ffill_and_expr_mode_b_flatten() -> None:
    btc = _make_perp("BTCUSDT")
    alt = _make_perp("ALTUSDT")
    bt_btc = _bar_type(btc.id)
    bt_alt = _bar_type(alt.id)

    bars: list[Bar] = []
    for h in range(5):
        ts = _T0_NS + h * _HOUR_NS
        bars.append(_make_bar(bt_btc, ts, 100.0))
        if h == 0:
            bars.append(_make_bar(bt_alt, ts, 50.0))

    # Default ffill_limit=None -> ALT stays ffilled and position stays open
    strat_default = compile_strategy(
        Strategy("expr_default").weights(close * 0.0 + 0.30),
        instruments=[btc.id, alt.id],
        timeframe="1h",
        missing_bar="ffill",
    )
    eng_default = _run_engine(strat_default, [btc, alt], bars)
    assert float(eng_default.portfolio.net_position(alt.id)) > 0.0

    # ffill_limit=1 -> ALT expires on h=2 and Mode B expr flattens it cleanly
    strat_limited = compile_strategy(
        Strategy("expr_limited").weights(close * 0.0 + 0.30),
        instruments=[btc.id, alt.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=1,
    )
    eng_limited = _run_engine(strat_limited, [btc, alt], bars)
    assert abs(float(eng_limited.portfolio.net_position(alt.id))) <= 1e-12
    assert float(eng_limited.portfolio.net_position(btc.id)) > 0.0


# --- 5. on_save / on_load Round-Trip & Bulk Cross-Sectional Warmup ---


def test_portfolio_model_save_load_round_trip_and_bulk_warmup() -> None:
    btc = _make_perp("BTCUSDT")
    eth = _make_perp("ETHUSDT")
    bt_btc = _bar_type(btc.id)
    bt_eth = _bar_type(eth.id)

    # Part A: Run 3 bars, save state (including missing_streak + PortfolioModel state)
    model_a = _RecordingModel(
        weight_schedule=[{"BTCUSDT": 0.25, "ETHUSDT": 0.25}],
        required_streams=frozenset({"qv"}),
    )
    strat_a = compile_strategy(
        Strategy("save_load").weights(model=model_a),
        instruments=[btc.id, eth.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=2,
    )
    bars_a = [
        _make_bar(bt_btc, _T0_NS, 100.0),
        _make_bar(bt_eth, _T0_NS, 50.0),
        _make_bar(bt_btc, _T0_NS + _HOUR_NS, 101.0),
        # ETH misses h=1 -> missing_streak = 1
        _make_bar(bt_btc, _T0_NS + 2 * _HOUR_NS, 102.0),
        # ETH misses h=2 -> missing_streak = 2
    ]
    _run_engine(strat_a, [btc, eth], bars_a)
    blob = strat_a.on_save()

    # Part B: Restore into fresh strategy + fresh model
    model_b = _RecordingModel(required_streams=frozenset({"qv"}))
    strat_b = compile_strategy(
        Strategy("save_load").weights(model=model_b),
        instruments=[btc.id, eth.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=2,
    )
    strat_b.on_load(blob)
    # h=0 and h=1 flushed during run; h=2 flushed in on_stop (allow_orders=False)
    assert len(model_a.bar_events) == 3
    assert model_b.rebalance_count == model_a.rebalance_count == 2
    assert model_b.sum_close == pytest.approx(model_a.sum_close)
    assert int(strat_b._tape.missing_streak[0, 1]) == 2
    assert bool(strat_b._tape.stale_expired[0, 1]) is False

    # Part C: Bulk warmup hydration after on_load must SKIP ts <= last_flushed_ts
    # for model.on_bar, and ONLY feed strictly newer bars (h=3)!
    ts_ms = [(_T0_NS + h * _HOUR_NS) // 1_000_000 for h in range(4)]
    df_btc = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [100.0, 101.0, 102.0, 103.0],
            "low": [100.0, 101.0, 102.0, 103.0],
            "close": [100.0, 101.0, 102.0, 103.0],
            "volume": [10.0, 10.0, 10.0, 10.0],
            "qv": [1000.0, 1010.0, 1020.0, 1030.0],
        }
    )
    df_eth = pl.DataFrame(
        {
            "timestamp": [ts_ms[0], ts_ms[3]],
            "open": [50.0, 53.0],
            "high": [50.0, 53.0],
            "low": [50.0, 53.0],
            "close": [50.0, 53.0],
            "volume": [10.0, 10.0],
            "qv": [500.0, 530.0],
        }
    )
    hydrated = strat_b.naughty_hydrate_warmup_frames(
        {"BTCUSDT": df_btc, "ETHUSDT": df_eth},
        base_timeframe="1h",
    )
    assert hydrated == 6
    # Model only received the single strictly-newer timestamp h=3 (no double-feeding!)
    assert [ts for ts, _, _ in model_b.bar_events] == [_T0_NS + 3 * _HOUR_NS]
    assert set(model_b.bar_events[0][1]) == {"BTCUSDT", "ETHUSDT"}
    assert model_b.bar_events[0][2]["BTCUSDT"] == {"qv": 1030.0}
    assert model_b.bar_events[0][2]["ETHUSDT"] == {"qv": 530.0}

    # Part D: Fresh (non-loaded) bulk warmup feeds ALL 4 timestamps cross-sectionally
    model_c = _RecordingModel(required_streams=frozenset({"qv"}))
    strat_c = compile_strategy(
        Strategy("bulk_fresh").weights(model=model_c),
        instruments=[btc.id, eth.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=1,
    )
    strat_c.naughty_hydrate_warmup_frames(
        {"BTCUSDT": df_btc, "ETHUSDT": df_eth},
        base_timeframe="1h",
    )
    assert [ts for ts, _, _ in model_c.bar_events] == [_T0_NS + h * _HOUR_NS for h in range(4)]
    # h=0 fresh, h=1 ffilled (within ffill_limit=1), h=2 stale-expired (omitted!), h=3 fresh
    assert model_c.bar_events[0][1]["ETHUSDT"].is_ffilled is False
    assert model_c.bar_events[1][1]["ETHUSDT"].is_ffilled is True
    assert "ETHUSDT" not in model_c.bar_events[2][1]
    assert model_c.bar_events[3][1]["ETHUSDT"].is_ffilled is False


def test_bar_freshness_enum_classification() -> None:
    btc = _make_perp("BTCUSDT")
    strat = compile_strategy(
        Strategy("fresh_check").weights(close * 0.0),
        instruments=[btc.id],
        timeframe="1h",
        missing_bar="ffill",
        ffill_limit=2,
    )
    assert strat._classify_bar_freshness(has_bar=True, has_init=False, prev_streak=0) == (
        BarFreshness.FRESH,
        0,
    )
    assert strat._classify_bar_freshness(has_bar=False, has_init=False, prev_streak=0) == (
        BarFreshness.UNINITIALIZED,
        0,
    )
    assert strat._classify_bar_freshness(has_bar=False, has_init=True, prev_streak=0) == (
        BarFreshness.FFILLED,
        1,
    )
    assert strat._classify_bar_freshness(has_bar=False, has_init=True, prev_streak=1) == (
        BarFreshness.FFILLED,
        2,
    )
    assert strat._classify_bar_freshness(has_bar=False, has_init=True, prev_streak=2) == (
        BarFreshness.STALE_EXPIRED,
        3,
    )


def test_basket_drift_modes_rel_drift_and_always_close_zero() -> None:
    btc = _make_perp("BTCUSDT")
    eth = _make_perp("ETHUSDT")
    bt_btc = _bar_type(btc.id)
    bt_eth = _bar_type(eth.id)

    # h=0: open +0.40 BTC, -0.40 ETH
    # h=1: target +0.43 BTC, -0.43 ETH -> delta=0.03 each, L1=0.06 < max(0.02, 0.20*0.86=0.172)
    #      suppressed under both BASKET_MAX and BASKET_L1!
    # h=2: target 0.0 BTC, 0.0 ETH -> always_close_zero closes both cleanly!
    schedule = [
        {"BTCUSDT": 0.40, "ETHUSDT": -0.40},
        {"BTCUSDT": 0.43, "ETHUSDT": -0.43},
        {"BTCUSDT": 0.0, "ETHUSDT": 0.0},
    ]
    bars: list[Bar] = []
    for h in range(3):
        ts = _T0_NS + h * _HOUR_NS
        bars.append(_make_bar(bt_btc, ts, 100.0))
        bars.append(_make_bar(bt_eth, ts, 50.0))

    for dmode in (DriftMode.BASKET_MAX, DriftMode.BASKET_L1):
        model = _RecordingModel(weight_schedule=schedule)
        strat = compile_strategy(
            Strategy(f"basket_{dmode.value}").weights(
                model=model,
                drift=0.02,
                rel_drift=0.20,
                always_close_zero=True,
                drift_mode=dmode,
            ),
            instruments=[btc.id, eth.id],
            timeframe="1h",
        )
        eng = _run_engine(strat, [btc, eth], bars)
        assert strat.naughty_diagnostics()["rebalances"] == 2
        assert abs(float(eng.portfolio.net_position(btc.id))) <= 1e-12
        assert abs(float(eng.portfolio.net_position(eth.id))) <= 1e-12


def test_mode_b_session_flatten_resets_inflight_phase1_without_triggering_phase2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session flatten cancels in-flight Phase 1 cleanly without firing Phase 2 increases."""
    btc = _make_perp("BTCUSDT")
    eth = _make_perp("ETHUSDT")
    strat = compile_strategy(
        Strategy("mb_sf_phase1_guard")
        .weights({"BTCUSDT": 0.5, "ETHUSDT": 0.5})
        .session_flatten("02:00", tz="UTC"),
        instruments=[btc.id, eth.id],
        timeframe="1h",
    )
    # Prime next_flatten_ns at 01:00 UTC -> deadline is 02:00 UTC
    t1 = _T0_NS + 1 * _HOUR_NS
    t2 = _T0_NS + 2 * _HOUR_NS
    strat._mode_b.next_flatten_ns = t2

    p1_cid = ClientOrderId("O-P1-INFLIGHT")
    strat.rebalancer_fsm.start_phase1(
        ts_event=t1,
        p1_ids={p1_cid},
        p2_targets=[(1, 0.5)],
        alert_name="naughty_rebal_timeout_1",
    )

    canceled_orders: list[ClientOrderId] = []
    canceled_all: list[InstrumentId] = []
    closed_positions: list[tuple[InstrumentId, bool | None]] = []
    phase2_called: list[bool] = []

    class _MockCache:
        def is_order_open(self, cid: ClientOrderId) -> bool:
            return cid == p1_cid

        def is_order_pending_cancel_local(self, _cid: ClientOrderId) -> bool:
            return False

    class _MockClock:
        def timer_names(self) -> list[str]:
            return ["naughty_rebal_timeout_1"]

        def cancel_timer(self, _name: str) -> None:
            pass

    class _MockPortfolio:
        def net_position(self, iid: InstrumentId) -> float:
            return 1.0 if iid == btc.id else 0.0

    # Simulate synchronous cancel -> on_order_terminal callback firing during cancel_order!
    def _mock_cancel_order(cid: ClientOrderId) -> None:
        canceled_orders.append(cid)
        strat._mode_b.on_order_terminal(cid, precomp=strat._precomp, is_live=False)

    mock_host: Any = SimpleNamespace(
        strategy_id=strat.strategy_id,
        clock=_MockClock(),
        cache=_MockCache(),
        portfolio=_MockPortfolio(),
        order_factory=None,
        submit_order=lambda _o: None,
        cancel_order=_mock_cancel_order,
        cancel_all_orders=canceled_all.append,
        close_all_positions=lambda iid, *, reduce_only=None: closed_positions.append(
            (iid, reduce_only)
        ),
    )
    strat._mode_b._host = mock_host
    monkeypatch.setattr(
        type(strat._mode_b),
        "execute_phase2_increases",
        lambda _self, **_kw: phase2_called.append(True) or False,
    )

    strat._mode_b.evaluate(t2, precomp=strat._precomp, is_live=False)

    assert strat.rebalancer_fsm.ctx.phase is RebalancePhase.IDLE
    assert strat.rebalancer_fsm.ctx.pending_p2_targets == []
    assert canceled_orders == [p1_cid]
    assert phase2_called == []
    assert canceled_all == [btc.id]
    assert closed_positions == [(btc.id, True)]
    assert strat.naughty_diagnostics()["session_flattens"] == 1


def _make_six_dec_meme_perp(symbol: str = "MEMEUSDT") -> CryptoPerpetual:
    inst_id = InstrumentId.from_str(f"{symbol}.BINANCE")
    usdt = Currency.from_str("USDT")
    return CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(symbol[:-4]),
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=6,
        size_precision=6,
        price_increment=Price.from_str("0.000001"),
        size_increment=Quantity.from_str("0.000001"),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def test_mode_b_large_six_dec_position_closes_without_1e6_dust() -> None:
    """Mode B full closes & emergency stops must not leave 1e-6 dust or merge separate trades."""
    inst = _make_six_dec_meme_perp()
    bt = _bar_type(inst.id)

    # 1. Two distinct short trades of ~705965.407695 coins
    # (where f"{x:.12f}" previously floored to .407694)
    spec = Strategy("mode_b_no_close_dust").weights(
        when(close > 0.014160, -0.1).otherwise(0.0),
        every="1h",
        drift=0.0,
        always_close_zero=True,
    )
    compiled = compile_strategy(spec, instruments=[str(inst.id)], timeframe="1h")
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(100_000, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_instrument(inst)
    prices = [0.014165, 0.014150, 0.014150, 0.014150, 0.014165, 0.014150]
    bars = [
        Bar(
            bt,
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Quantity(1000.0, 6),
            _T0_NS + i * _HOUR_NS,
            _T0_NS + i * _HOUR_NS,
        )
        for i, px in enumerate(prices)
    ]
    engine.add_data(bars)
    engine.add_strategy(compiled)
    engine.run()

    orders = engine.cache.orders()
    positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]
    assert len(orders) == 4
    assert orders[0].quantity.as_decimal() == Decimal("705965.407695")
    assert orders[1].quantity.as_decimal() == Decimal("705965.407695")
    assert len(positions) == 2
    assert all(p.is_closed for p in positions)
    assert engine.portfolio.net_position(inst.id) == Decimal("0")

    # 2. Emergency stop-loss on the same 705965.407695 position must also close to exact 0
    stop_spec = (
        Strategy("mode_b_stop_no_dust")
        .weights(when(close > 0.014160, -1.0).otherwise(0.0), every="1h", drift=0.0)
        .stop_loss(pct=0.02)
    )
    stop_compiled = compile_strategy(stop_spec, instruments=[str(inst.id)], timeframe="1h")
    stop_engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    stop_engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(10_000, Currency.from_str("USDT"))],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    stop_engine.add_instrument(inst)
    stop_bars = [
        Bar(
            bt,
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Price(px, 6),
            Quantity(1000.0, 6),
            _T0_NS + i * _HOUR_NS,
            _T0_NS + i * _HOUR_NS,
        )
        for i, px in enumerate([0.014165, 0.014600, 0.014150])
    ]
    stop_engine.add_data(stop_bars)
    stop_engine.add_strategy(stop_compiled)
    stop_engine.run()

    stop_positions = stop_engine.cache.positions()
    assert stop_compiled.naughty_diagnostics()["stop_hits"] == 1
    assert len(stop_positions) == 1
    assert stop_positions[0].is_closed is True
    assert stop_engine.portfolio.net_position(inst.id) == Decimal("0")


def test_mode_b_always_close_zero_detects_tiny_qty_below_weight_eps() -> None:
    """always_close_zero must check signed_qtys > _QTY_EPS even when actual_weight <= 1e-12."""
    inst = _make_six_dec_meme_perp()
    spec = Strategy("mode_b_zero_close_tiny_weight").weights(
        when(close > 1.0, -0.1).otherwise(0.0),
        every="1h",
        drift=0.05,
        always_close_zero=True,
    )
    compiled = compile_strategy(spec, instruments=[str(inst.id)], timeframe="1h")
    compiled._tape.step_active[0][0] = True
    compiled._tape.stale_expired[0][0] = False
    compiled._tape.ohlcv[0, 0, :] = [0.01415, 0.01415, 0.01415, 0.01415, 1000.0]
    assert compiled._plan.weights_slot is not None
    compiled._tape.fbuf[compiled._plan.weights_slot, 0] = 0.0

    submitted: list[Any] = []

    class _MockCache:
        def instrument(self, q_iid: InstrumentId) -> Any:
            return inst if q_iid == inst.id else None

    class _MockPortfolio:
        def net_position(self, _iid: InstrumentId) -> Decimal:
            # weight = 1e-6 * 0.01415 / 100_000 = 1.415e-13 <= _QTY_EPS (1e-12)
            return Decimal("-0.000001")

        def account(self, _venue: Venue) -> Any:
            return SimpleNamespace(
                base_currency=Currency.from_str("USDT"),
                is_cash_account=lambda: False,
                balance_total=lambda _ccy: Money(100_000, Currency.from_str("USDT")),
                currencies=lambda: [Currency.from_str("USDT")],
            )

        def equity(self, _venue: Venue) -> dict[Currency, Money]:
            return {Currency.from_str("USDT"): Money(100_000, Currency.from_str("USDT"))}

    class _MockFactory:
        def market(self, **kwargs: Any) -> Any:
            return SimpleNamespace(client_order_id=ClientOrderId("O-DUST-CLOSE-1"), **kwargs)

    mock_host: Any = SimpleNamespace(
        strategy_id=compiled.strategy_id,
        clock=SimpleNamespace(
            timestamp_ns=lambda: _T0_NS,
            timer_names=list,
            set_time_alert_ns=lambda *_args: None,
        ),
        cache=_MockCache(),
        portfolio=_MockPortfolio(),
        order_factory=_MockFactory(),
        submit_order=submitted.append,
        cancel_order=lambda _cid: None,
        cancel_all_orders=lambda _iid: None,
        close_all_positions=lambda _iid, *, reduce_only=None: None,
    )
    compiled._mode_b._host = mock_host
    compiled._mode_b.evaluate(_T0_NS, precomp=compiled._precomp, is_live=False)

    assert len(submitted) == 1
    assert submitted[0].reduce_only is True
    assert submitted[0].quantity.as_decimal() == Decimal("0.000001")


# --- 7. Duration-Based ffill_limit & Stale Open-Position Policy ---


def test_resolve_ffill_limit_duration_and_validation() -> None:
    assert nt.resolve_ffill_limit(None, "1h") is None
    assert nt.resolve_ffill_limit(0, "1h") == 0
    assert nt.resolve_ffill_limit(6, "1h") == 6
    assert nt.resolve_ffill_limit(720, "5s") == 720

    # Duration strings scale cleanly by bar width using exact ceiling division
    assert nt.resolve_ffill_limit("1h", "5s") == 720
    assert nt.resolve_ffill_limit("1h", "1m") == 60
    assert nt.resolve_ffill_limit("1h", "5m") == 12
    assert nt.resolve_ffill_limit("1h", "1h") == 1
    assert nt.resolve_ffill_limit("6h", "1h") == 6
    assert nt.resolve_ffill_limit("30m", "5s") == 360
    assert nt.resolve_ffill_limit("90s", "1m") == 2  # ceil(90/60) == 2
    assert nt.resolve_ffill_limit("5s", "1m") == 1  # ceil(5/60) == 1
    assert nt.resolve_ffill_limit("1h30m", "1h") == 2

    for bad in (-1, True, False, 1.5, "", "0s", "-5m", "10b", "not_a_duration"):
        with pytest.raises(InvalidExprError, match="ffill_limit"):
            nt.resolve_ffill_limit(cast("Any", bad), "1h")


def test_ffill_limit_duration_string_in_compile_run_sweep_and_parity() -> None:
    btc = _make_perp("BTCUSDT")
    alt = _make_perp("ALTUSDT")
    strat_spec = Strategy("dur_ffill").weights(close * 0.0 + 0.30)

    # compile_strategy resolves duration string identically to int bar count
    compiled_dur = compile_strategy(
        strat_spec,
        instruments=[btc.id, alt.id],
        timeframe="1h",
        ffill_limit="2h",
    )
    assert compiled_dur._ffill_limit == 2

    with pytest.raises(InvalidExprError, match="stale_position"):
        compile_strategy(
            strat_spec,
            instruments=[btc.id],
            timeframe="1h",
            stale_position=cast("Any", "drop"),
        )

    # nt.run & nt.sweep accept duration ffill_limit="1h" -> ALT expires after streak > 1
    ts_ms = [(_T0_NS + h * _HOUR_NS) // 1_000_000 for h in range(8)]
    df_btc = pl.DataFrame(
        {
            "timestamp": ts_ms,
            "open": [100.0] * 8,
            "high": [101.0] * 8,
            "low": [99.0] * 8,
            "close": [100.0] * 8,
            "volume": [10.0] * 8,
        }
    )
    # ALT present on h=0,1,6,7 (missing h=2,3,4,5)
    df_alt = pl.DataFrame(
        {
            "timestamp": [ts_ms[0], ts_ms[1], ts_ms[6], ts_ms[7]],
            "open": [50.0] * 4,
            "high": [51.0] * 4,
            "low": [49.0] * 4,
            "close": [50.0] * 4,
            "volume": [10.0] * 4,
        }
    )
    data = {"BTCUSDT": df_btc, "ALTUSDT": df_alt}

    res_int = nt.run(strat_spec, data=data, timeframe="1h", ffill_limit=1, capital=100_000.0)
    res_str = nt.run(strat_spec, data=data, timeframe="1h", ffill_limit="1h", capital=100_000.0)
    assert res_str.final_equity == pytest.approx(res_int.final_equity)
    assert res_str.metrics["trade_count"] == res_int.metrics["trade_count"]

    @nt.strategy
    def _tmpl(w: Annotated[float, nt.Choice(0.2, 0.3)] = 0.2) -> Strategy:
        return Strategy("dur_sweep").weights(close * 0.0 + w)

    sw = nt.sweep(_tmpl, data=data, timeframe="1h", ffill_limit="1h", max_workers=1)
    assert len(sw.results) == 2

    # verify_parity supports duration ffill_limit and stale_position="hold"
    report = nt.verify_parity(
        strat_spec,
        data=data,
        timeframe="1h",
        warmup_bars=2,
        restart_bar=5,
        ffill_limit="1h",
        stale_position="hold",
    )
    assert report.passed, report.summary()


def test_stale_position_hold_prevents_sparse_alt_mid_hold_churn() -> None:
    """Sparse-alt quiet gaps hold open positions without churn while blocking stale entries."""
    btc = _make_perp("BTCUSDT")
    fogo = _make_perp("FOGOUSDT")
    quiet_flat = _make_perp("QUIETUSDT")
    bar_spec_5s = BarSpecification(5, BarAggregation.SECOND, PriceType.LAST)
    bt_btc = BarType(btc.id, bar_spec_5s, AggregationSource.EXTERNAL)
    bt_fogo = BarType(fogo.id, bar_spec_5s, AggregationSource.EXTERNAL)
    bt_quiet = BarType(quiet_flat.id, bar_spec_5s, AggregationSource.EXTERNAL)
    sec5 = 5 * 1_000_000_000

    # Schedule:
    # - Steps 0..17: hold short -0.25 FOGO, long +0.40 BTC; QUIET wants +0.25 starting at step 5
    #   (when QUIET is already stale-expired!).
    # - Steps 18..19: model closes FOGO to 0.0 (normal hold exit on fresh bar).
    schedule: list[dict[str, float]] = []
    for step in range(20):
        tgt: dict[str, float] = {"BTCUSDT": 0.40}
        if step < 18:
            tgt["FOGOUSDT"] = -0.25
        if step >= 5:
            tgt["QUIETUSDT"] = 0.25
        schedule.append(tgt)

    # Bar presence:
    # - BTC: every 5s bar 0..19
    # - FOGO: trades at 0, then quiet 1..5 (exceeds 15s=3 bars on step 4,5), trades at 6,
    #         quiet 7..11 (exceeds again on step 10,11), trades at 12, quiet 13..17, trades at 18,19
    # - QUIET: trades ONLY at step 0 (flat during 0..4, becomes stale at step 4, stays stale 5..19)
    bars: list[Bar] = []
    for step in range(20):
        ts = _T0_NS + step * sec5
        bars.append(_make_bar(bt_btc, ts, 100.0))
        if step in (0, 6, 12, 18, 19):
            bars.append(_make_bar(bt_fogo, ts, 10.0))
        if step == 0:
            bars.append(_make_bar(bt_quiet, ts, 20.0))

    # 1. Default stale_position="flatten" churns FOGO: closes on every quiet gap & reopens on return
    model_flat = _RecordingModel(weight_schedule=schedule)
    strat_flat = compile_strategy(
        Strategy("fogo_flatten").weights(model=model_flat, drift=0.01),
        instruments=[btc.id, fogo.id, quiet_flat.id],
        timeframe="5s",
        missing_bar="ffill",
        ffill_limit="15s",  # 3 bars on 5s
        stale_position="flatten",
    )
    eng_flat = _run_engine(strat_flat, [btc, fogo, quiet_flat], bars)
    fogo_orders_flat = [o for o in eng_flat.cache.orders() if o.instrument_id == fogo.id]
    assert len(fogo_orders_flat) >= 6  # opened + force-closed + reopened + force-closed + ...

    # 2. stale_position="hold": FOGO opens once at step 0, holds through gaps, closes at step 18
    model_hold = _RecordingModel(weight_schedule=schedule)
    strat_hold = compile_strategy(
        Strategy("fogo_hold").weights(model=model_hold, drift=0.01),
        instruments=[btc.id, fogo.id, quiet_flat.id],
        timeframe="5s",
        missing_bar="ffill",
        ffill_limit="15s",  # 3 bars on 5s
        stale_position="hold",
    )
    eng_hold = _run_engine(strat_hold, [btc, fogo, quiet_flat], bars)
    fogo_orders_hold = [o for o in eng_hold.cache.orders() if o.instrument_id == fogo.id]
    quiet_orders_hold = [o for o in eng_hold.cache.orders() if o.instrument_id == quiet_flat.id]

    # Exact 2 orders for FOGO: 1 entry at step 0 + 1 clean exit at step 18 (zero mid-hold churn!)
    assert len(fogo_orders_hold) == 2
    assert abs(float(eng_hold.portfolio.net_position(fogo.id))) <= 1e-12
    # QUIET was flat when its signal fired at step 5 while stale -> entry MUST be blocked!
    assert len(quiet_orders_hold) == 0
    # During stale steps (4, 5, 10, 11), FOGO is STILL marked inactive for model/indicator safety
    for stale_step in (4, 5, 10, 11):
        assert model_hold.contexts[stale_step].active_mask["FOGOUSDT"] is False
        assert model_hold.contexts[stale_step].positions["FOGOUSDT"] < 0.0
