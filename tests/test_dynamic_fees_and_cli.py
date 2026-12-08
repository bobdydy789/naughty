"""Tests for TieredFeeModel, Fees.max_spread_bps, sweep pickling, and CLI fee discovery."""

import json
import pickle
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import polars as pl
import pytest
from nautilus_trader.execution import FeeModel
from nautilus_trader.model import InstrumentId, LiquiditySide, OrderType

import naughty as nt
from naughty import cli
from naughty.expr import InvalidExprError, close
from naughty.live import LiveResult
from naughty.runner import (
    PRESET_VENUES,
    Fees,
    FeeTierMode,
    TieredFeeConfig,
    TieredFeeModel,
    _SpreadSlipFeeModel,
    build_synthetic_instrument,
    run,
    sweep,
)
from naughty.strategy import Range, Strategy, strategy
from naughty.ta import sma

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch

_HOUR_NS = 3_600 * 1_000_000_000


@strategy
def _sweep_fee_template(
    fast_n: Annotated[int, Range(2, 4, 1)] = 2,
    slow_n: Annotated[int, Range(4, 6, 2)] = 4,
) -> Strategy:
    return (
        Strategy(f"ma_{fast_n}_{slow_n}")
        .long(
            enter=sma(close, fast_n) > sma(close, slow_n),
            exit=sma(close, fast_n) < sma(close, slow_n),
        )
        .size(pct_equity=0.5)
    )


def _make_ohlcv_df(
    prices: list[float],
    *,
    spread: list[float] | None = None,
) -> pl.DataFrame:
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    data: dict[str, Any] = {
        "timestamp": [base_dt + timedelta(hours=i + 1) for i in range(len(prices))],
        "open": [p - 0.25 for p in prices],
        "high": [p + 1.0 for p in prices],
        "low": [p - 1.0 for p in prices],
        "close": prices,
        "volume": [100.0] * len(prices),
    }
    if spread is not None:
        data["spread"] = spread
    return pl.DataFrame(data)


def _make_hl_instrument(coin: str) -> Any:
    return build_synthetic_instrument(
        alias=coin,
        instrument_id=InstrumentId.from_str(f"{coin}-USD-PERP.HYPERLIQUID"),
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        price_precision=2,
    )


# ---------------------------------------------------------------------------
# 1. FeeTierMode & TieredFeeConfig validation and immutability
# ---------------------------------------------------------------------------


def test_tiered_fee_config_defaults_immutability_and_validation() -> None:
    cfg = TieredFeeConfig()
    assert cfg.mode is FeeTierMode.TIERED
    assert cfg.mode == "tiered"
    assert FeeTierMode.EMPIRICAL_SPREAD == "empirical_spread"
    assert FeeTierMode.FLAT == "flat"
    assert cfg.majors == frozenset({"BTC", "ETH"})
    assert cfg.top_n == 15
    assert cfg.max_spread_bps == 100.0
    assert not hasattr(cfg, "__dict__")
    with pytest.raises(AttributeError):
        cast("Any", cfg).top_n = 10

    # String mode coercion + negative-zero normalization + pickle roundtrip
    coerced = TieredFeeConfig(
        mode=cast("Any", "empirical_spread"),
        majors=cast("Any", [" BTC ", "ETH"]),
        major_rate=-0.0,
        max_spread_bps=-0.0,
    )
    assert coerced.mode is FeeTierMode.EMPIRICAL_SPREAD
    assert coerced.majors == frozenset({"BTC", "ETH"})
    assert coerced.major_rate == 0.0
    assert coerced.max_spread_bps == 0.0
    assert pickle.loads(pickle.dumps(coerced)) == coerced

    # Validation errors
    for bad_mode in ("unknown", "", 123, None):
        with pytest.raises(InvalidExprError, match="mode"):
            TieredFeeConfig(mode=cast("Any", bad_mode))

    for bad_majors in ("BTC", b"BTC", 123, frozenset({""}), frozenset({"  "}), frozenset({1})):
        with pytest.raises(InvalidExprError, match="majors"):
            TieredFeeConfig(majors=cast("Any", bad_majors))

    for bad_top_n in (-1, True, 1.5, "15"):
        with pytest.raises(InvalidExprError, match="top_n"):
            TieredFeeConfig(top_n=cast("Any", bad_top_n))

    for field_name in ("major_rate", "top_n_rate", "other_rate", "flat_rate", "taker_rate"):
        for bad_rate in (-0.0001, 1.0, 2.0, float("nan"), float("inf"), True):
            with pytest.raises(InvalidExprError, match=field_name):
                TieredFeeConfig(**{field_name: cast("Any", bad_rate)})

    for bad_sp in (-0.5, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError, match="max_spread_bps"):
            TieredFeeConfig(max_spread_bps=cast("Any", bad_sp))


# ---------------------------------------------------------------------------
# 2. TieredFeeModel regimes, strict causality, and get_commission
# ---------------------------------------------------------------------------


def test_tiered_fee_model_flat_mode() -> None:
    model = TieredFeeModel.flat(0.0006)
    assert isinstance(model, FeeModel)
    assert model.config.mode is FeeTierMode.FLAT
    for sym in ("BTC", "BTC-USD-PERP.HYPERLIQUID", "SOL", "xyz:XYZ100-USD-PERP.HYPERLIQUID"):
        assert model.rate_for(sym) == pytest.approx(0.0006)
        assert model.rate_for(sym, ts_ns=123_456) == pytest.approx(0.0006)

    inst = _make_hl_instrument("SOL")
    order = SimpleNamespace(ts_last=10_000)
    comm = model.get_commission(order, 5.0, 200.0, inst)
    assert float(comm.as_double()) == pytest.approx(5.0 * 200.0 * 0.0006)


def test_tiered_fee_model_tiered_mode_strict_causality() -> None:
    # Unsorted + duplicate timestamp schedule for SOL (bool is_top_n) and AVAX (direct float rate)
    sol_ts = np.array([3_000, 1_000, 2_000, 2_000], dtype=np.int64)
    sol_top_n = np.array([False, True, True, False], dtype=np.bool_)  # ts=2000 last write is False
    avax_ts = np.array([1_000, 2_000], dtype=np.int64)
    avax_rates = np.array([0.00075, float("nan")], dtype=np.float64)

    seen_coins: list[tuple[str, int]] = []

    def _provider(coin: str, ts_ns: int) -> float | None:
        seen_coins.append((coin, ts_ns))
        if coin == "kPEPE" and ts_ns >= 1_500:
            return 0.00065
        return None

    model = TieredFeeModel.tiered(
        majors=frozenset({"BTC", "ETH"}),
        major_rate=0.0004,
        top_n=15,
        top_n_rate=0.0007,
        other_rate=0.0012,
        rate_provider=_provider,
        schedule_by_sym={
            "SOL": (sol_ts, sol_top_n),
            "AVAX": (avax_ts, avax_rates),
            "EMPTY": (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)),
        },
    )

    # Majors always get major_rate regardless of timestamp or instrument suffix
    assert model.rate_for("BTC", ts_ns=0) == pytest.approx(0.0004)
    assert model.rate_for("BTC-USD-PERP.HYPERLIQUID", ts_ns=5_000) == pytest.approx(0.0004)
    assert model.rate_for("eth-usd-perp.hyperliquid", ts_ns=5_000) == pytest.approx(0.0004)

    # Strict causality on SOL schedule (no lookahead before ts=1000; exact transitions)
    assert model.rate_for("SOL-USD-PERP.HYPERLIQUID", ts_ns=999) == pytest.approx(0.0012)
    assert model.rate_for("SOL-USD-PERP.HYPERLIQUID", ts_ns=1_000) == pytest.approx(0.0007)
    assert model.rate_for("SOL-USD-PERP.HYPERLIQUID", ts_ns=1_999) == pytest.approx(0.0007)
    # Duplicate ts=2000 picks latest write (False -> other_rate)
    assert model.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0012)
    assert model.rate_for("SOL", ts_ns=5_000) == pytest.approx(0.0012)

    # Direct float rate schedule + NaN fallback to other_rate
    assert model.rate_for("AVAX", ts_ns=500) == pytest.approx(0.0012)
    assert model.rate_for("AVAX", ts_ns=1_500) == pytest.approx(0.00075)
    assert model.rate_for("AVAX", ts_ns=2_000) == pytest.approx(0.0012)

    # Empty schedule and unknown symbol fall back to other_rate
    assert model.rate_for("EMPTY", ts_ns=2_000) == pytest.approx(0.0012)
    assert model.rate_for("DOGE", ts_ns=2_000) == pytest.approx(0.0012)

    # Case-preserving canonical coin passed to rate_provider (kPEPE stays kPEPE!)
    assert model.rate_for("kPEPE-USD-PERP.HYPERLIQUID", ts_ns=1_000) == pytest.approx(0.0012)
    assert model.rate_for("kPEPE-USD-PERP.HYPERLIQUID", ts_ns=1_500) == pytest.approx(0.00065)
    assert ("kPEPE", 1_500) in seen_coins

    # get_commission uses order.ts_last causally
    sol_inst = _make_hl_instrument("SOL")
    ord_before = SimpleNamespace(ts_last=999)
    ord_top_n = SimpleNamespace(ts_last=1_500)
    comm_before = float(model.get_commission(ord_before, 2.0, 100.0, sol_inst).as_double())
    comm_top_n = float(model.get_commission(ord_top_n, 2.0, 100.0, sol_inst).as_double())
    assert comm_before == pytest.approx(200.0 * 0.0012)
    assert comm_top_n == pytest.approx(200.0 * 0.0007)


def test_tiered_fee_model_empirical_spread_clipping_and_causal_tiered_fallback() -> None:
    spread_sched = {
        "BTC": (np.array([1_000, 2_000, 3_000], dtype=np.int64), np.array([4.0, -3.0, 500.0])),
        "SOL": (
            np.array([1_000, 2_000], dtype=np.int64),
            np.array([20.0, float("nan")], dtype=np.float64),
        ),
    }
    tier_sched = {
        "SOL": (np.array([1_500], dtype=np.int64), np.array([True], dtype=np.bool_)),
    }
    model = TieredFeeModel.empirical_spread(
        taker_rate=0.00045,
        max_spread_bps=100.0,
        majors=frozenset({"BTC", "ETH"}),
        major_rate=0.0005,
        top_n_rate=0.0007,
        other_rate=0.0010,
        schedule_by_sym=spread_sched,
        tier_schedule_by_sym=tier_sched,
    )

    # Before first spread timestamp -> causal fallback to tiered rates
    assert model.rate_for("BTC", ts_ns=999) == pytest.approx(0.0005)
    assert model.rate_for("SOL", ts_ns=999) == pytest.approx(0.0010)

    # Normal empirical spread: 4.5 bps + 0.5 * 4 bps = 6.5 bps
    assert model.rate_for("BTC-USD-PERP.HYPERLIQUID", ts_ns=1_500) == pytest.approx(
        0.00045 + 0.5 * 4.0 * 1e-4
    )
    # Negative spread clipped to 0 bps -> taker_rate only
    assert model.rate_for("BTC", ts_ns=2_500) == pytest.approx(0.00045)
    # Extreme spread spike 500 bps clipped to max_spread_bps=100 bps
    assert model.rate_for("BTC", ts_ns=3_000) == pytest.approx(0.00045 + 0.5 * 100.0 * 1e-4)

    # SOL at ts=1000 uses 20 bps empirical spread; at ts=2000 spread is NaN -> falls back
    # causally to tier_schedule_by_sym (SOL became top-N at ts=1500 -> top_n_rate=0.0007!)
    assert model.rate_for("SOL", ts_ns=1_000) == pytest.approx(0.00045 + 0.5 * 20.0 * 1e-4)
    assert model.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0007)
    # Unknown symbol with no spread and no tier entry -> other_rate
    assert model.rate_for("DOGE", ts_ns=2_000) == pytest.approx(0.0010)

    # spread_provider + direct rate_provider modes
    via_spread_provider = TieredFeeModel.empirical_spread(
        taker_rate=0.0004,
        max_spread_bps=50.0,
        spread_provider=lambda coin, _ts: 120.0 if coin == "SOL" else None,
    )
    assert via_spread_provider.rate_for("SOL", ts_ns=10) == pytest.approx(
        0.0004 + 0.5 * 50.0 * 1e-4
    )
    assert via_spread_provider.rate_for("BTC", ts_ns=10) == pytest.approx(0.0005)

    via_direct_rate_provider = TieredFeeModel.empirical_spread(
        rate_provider=lambda coin, _ts: 0.00088 if coin == "BTC" else None,
    )
    assert via_direct_rate_provider.rate_for("BTC", ts_ns=10) == pytest.approx(0.00088)
    assert via_direct_rate_provider.rate_for("DOGE", ts_ns=10) == pytest.approx(0.0010)

    # Bool schedule rejected in empirical_spread mode
    with pytest.raises(InvalidExprError, match="numeric values, not bool"):
        TieredFeeModel.empirical_spread(
            schedule_by_sym={"BTC": (np.array([1], dtype=np.int64), np.array([True]))}
        )


def test_tiered_fee_model_validation_errors() -> None:
    with pytest.raises(InvalidExprError, match="TieredFeeConfig"):
        TieredFeeModel(cast("Any", "bad"))
    with pytest.raises(InvalidExprError, match="rate_provider"):
        TieredFeeModel(rate_provider=cast("Any", 123))
    with pytest.raises(InvalidExprError, match="spread_provider"):
        TieredFeeModel(spread_provider=cast("Any", "nope"))
    with pytest.raises(InvalidExprError, match="integer nanoseconds"):
        TieredFeeModel.tiered(
            schedule_by_sym={"SOL": (np.array([1.5, 2.5]), np.array([True, False]))}
        )
    with pytest.raises(InvalidExprError, match="length"):
        TieredFeeModel.tiered(
            schedule_by_sym={"SOL": (np.array([1, 2], dtype=np.int64), np.array([True]))}
        )


def test_tiered_fee_model_pickle_roundtrip_and_sweep_parallel_and_closure_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sched_model = TieredFeeModel.empirical_spread(
        taker_rate=0.00045,
        max_spread_bps=80.0,
        schedule_by_sym={
            "BTC": (np.array([1_000, 2_000], dtype=np.int64), np.array([10.0, 20.0])),
        },
        tier_schedule_by_sym={
            "SOL": (np.array([1_000], dtype=np.int64), np.array([True], dtype=np.bool_)),
        },
    )
    restored = pickle.loads(pickle.dumps(sched_model))
    assert isinstance(restored, TieredFeeModel)
    assert isinstance(restored, FeeModel)
    assert restored.config == sched_model.config
    assert restored.rate_for("BTC", ts_ns=1_500) == pytest.approx(
        sched_model.rate_for("BTC", ts_ns=1_500)
    )
    assert restored.rate_for("SOL", ts_ns=1_500) == pytest.approx(
        sched_model.rate_for("SOL", ts_ns=1_500)
    )

    prices = [100.0, 101.0, 103.0, 106.0, 104.0, 102.0, 105.0, 109.0, 107.0, 111.0]
    df = _make_ohlcv_df(prices)

    # 1. Picklable TieredFeeModel runs cleanly in parallel workers and matches serial bit-for-bit
    picklable_model = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}),
        major_rate=0.0005,
        other_rate=0.0020,
    )
    seq_res = sweep(
        _sweep_fee_template,
        data={"BTC": df},
        timeframe="1h",
        capital=10_000.0,
        where=lambda p: bool(p.fast_n == 2),
        max_workers=1,
        venue="HYPERLIQUID_PERP",
        fee_model=picklable_model,
    )
    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        par_res = sweep(
            _sweep_fee_template,
            data={"BTC": df},
            timeframe="1h",
            capital=10_000.0,
            where=lambda p: bool(p.fast_n == 2),
            max_workers=2,
            venue="HYPERLIQUID_PERP",
            fee_model=picklable_model,
        )
    assert not any("not picklable" in rec.message for rec in caplog.records)
    assert len(seq_res) == len(par_res) == 2
    for r_seq, r_par in zip(seq_res.results, par_res.results, strict=True):
        assert r_seq.final_equity == pytest.approx(r_par.final_equity)

    # 2. Live unpicklable closure falls back gracefully to serial execution with warning
    live_rate = 0.0030
    closure_model = TieredFeeModel.tiered(
        majors=frozenset(),
        rate_provider=lambda _coin, _ts: live_rate,
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        closure_par = sweep(
            _sweep_fee_template,
            data={"BTC": df},
            timeframe="1h",
            capital=10_000.0,
            where=lambda p: bool(p.fast_n == 2),
            max_workers=2,
            venue="HYPERLIQUID_PERP",
            fee_model=closure_model,
        )
    assert any("fee_model (TieredFeeModel)" in rec.message for rec in caplog.records)
    closure_seq = sweep(
        _sweep_fee_template,
        data={"BTC": df},
        timeframe="1h",
        capital=10_000.0,
        where=lambda p: bool(p.fast_n == 2),
        max_workers=1,
        venue="HYPERLIQUID_PERP",
        fee_model=closure_model,
    )
    for r_seq, r_par, r_low in zip(
        closure_seq.results, closure_par.results, seq_res.results, strict=True
    ):
        assert r_seq.final_equity == pytest.approx(r_par.final_equity)
        # Higher live_rate (30 bps) produces lower final equity than 5 bps major_rate
        assert r_par.final_equity < r_low.final_equity

    # 3. Invalid fee_model fails fast before spawning workers
    with pytest.raises(InvalidExprError, match="FeeModel"):
        sweep(
            _sweep_fee_template,
            data={"BTC": df},
            timeframe="1h",
            max_workers=2,
            fee_model=cast("Any", "not_a_fee_model"),
        )


def test_tiered_fee_model_multisymbol_backtest_distinguishes_major_top_n_and_other() -> None:
    prices = [100.0, 102.0, 105.0, 103.0, 101.0, 106.0, 110.0, 108.0]
    df = _make_ohlcv_df(prices)
    t0_ns = int(df.get_column("timestamp").dt.epoch("ns")[0])
    strat = (
        Strategy("tier_e2e")
        .long(enter=close > close.lag(1), exit=close < close.lag(1))
        .size(pct_equity=0.5)
    )
    model = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}),
        major_rate=0.0005,
        top_n_rate=0.0050,
        other_rate=0.0200,
        schedule_by_sym={
            "SOL": (np.array([t0_ns], dtype=np.int64), np.array([True], dtype=np.bool_)),
        },
    )
    res_btc = run(
        strat, data={"BTC": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=model
    )
    res_sol = run(
        strat, data={"SOL": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=model
    )
    res_doge = run(
        strat, data={"DOGE": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=model
    )
    # Identical prices, strictly ordered by tier cost: BTC (5bps) > SOL (50bps) > DOGE (200bps)
    assert res_btc.final_equity > res_sol.final_equity > res_doge.final_equity


# ---------------------------------------------------------------------------
# 3. Fees.max_spread_bps & _SpreadSlipFeeModel backward compatibility
# ---------------------------------------------------------------------------


def test_fees_max_spread_bps_validation_capping_and_backtest_wiring() -> None:
    assert Fees() == Fees(0.0, 0.0)
    assert Fees().max_spread_bps is None

    capped_fees = Fees(maker=0.0, taker=0.0005, include_spread=True, max_spread_bps=100.0)
    assert capped_fees.max_spread_bps == 100.0
    assert Fees(max_spread_bps=-0.0).max_spread_bps == 0.0

    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(InvalidExprError, match="max_spread_bps"):
            Fees(max_spread_bps=cast("Any", bad))

    inst = _make_hl_instrument("BTC")
    iid_str = str(inst.id)
    ts_arr = np.array([1_000, 2_000], dtype=np.int64)
    # At px=100: spread=0.50 (50 bps, under cap) vs spread=6.00 (600 bps, capped to 100 bps = 1.00)
    sp_arr = np.array([0.50, 6.00], dtype=np.float64)

    capped_model = _SpreadSlipFeeModel(
        maker=0.0,
        taker=0.0005,
        include_spread=True,
        stop_slip_offset=0.0,
        spread_series_by_inst={iid_str: (ts_arr, sp_arr)},
        quote_tick_insts=frozenset(),
        max_spread_bps=100.0,
    )
    # Pickle roundtrip works for _SpreadSlipFeeModel as well
    restored = pickle.loads(pickle.dumps(capped_model))

    ord_small = SimpleNamespace(
        liquidity_side=LiquiditySide.TAKER, order_type=OrderType.MARKET, ts_last=1_500
    )
    ord_spike = SimpleNamespace(
        liquidity_side=LiquiditySide.TAKER, order_type=OrderType.MARKET, ts_last=2_500
    )
    # Below cap: 0.0005 * 1000 + 0.5 * 0.50 * 10 = 0.50 + 2.50 = 3.00
    comm_small = float(restored.get_commission(ord_small, 10.0, 100.0, inst).as_double())
    assert comm_small == pytest.approx(3.00)
    # Above cap (600 bps -> capped at 100 bps = $1.00): 0.50 + 0.5 * 1.00 * 10 = 5.50
    comm_spike = float(restored.get_commission(ord_spike, 10.0, 100.0, inst).as_double())
    assert comm_spike == pytest.approx(5.50)

    # End-to-end backtest: extreme spread spike capped by Fees.max_spread_bps preserves equity
    prices = [100.0, 102.0, 105.0, 103.0, 101.0, 104.0, 108.0]
    df_spike = _make_ohlcv_df(prices, spread=[10.0] * len(prices))  # huge 1000 bps spread spike
    strat = (
        Strategy("spread_cap")
        .long(enter=close > close.lag(1), exit=close < close.lag(1))
        .size(pct_equity=0.5)
    )
    res_uncapped = run(
        strat,
        data={"BTC": df_spike},
        timeframe="1h",
        capital=10_000.0,
        venue="HYPERLIQUID_PERP",
        fees=Fees(taker=0.00045, include_spread=True),
    )
    res_capped = run(
        strat,
        data={"BTC": df_spike},
        timeframe="1h",
        capital=10_000.0,
        venue="HYPERLIQUID_PERP",
        fees=Fees(taker=0.00045, include_spread=True, max_spread_bps=20.0),
    )
    assert res_capped.final_equity > res_uncapped.final_equity + 50.0


# ---------------------------------------------------------------------------
# 4. CLI FEE_MODEL & build_fee_model discovery and wiring
# ---------------------------------------------------------------------------


def _write_strategy_file(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / f"{name}.py"
    path.write_text(body, encoding="utf-8")
    return path


def _fake_live_result(mode: Any, strategy_name: str, timeframe: str) -> LiveResult:
    return LiveResult(
        mode=mode,
        strategy_name=strategy_name,
        trader_id="NAUGHTY-TEST",
        timeframe=timeframe,
        environment="mainnet",
        traded_symbols=("BTC",),
        reference_symbols=(),
        elapsed_seconds=0.1,
        quotes_received=0,
        trades_received=0,
        bars_received=0,
        mark_updates=0,
        index_updates=0,
        funding_updates=0,
        aux_updates=0,
        warmup_bars_loaded=0,
    )


def test_cli_discovers_fee_model_and_wires_backtest_paper_signal_feed_not_live(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    common_header = """
from datetime import UTC, datetime, timedelta
import polars as pl
import naughty as nt
from naughty.runner import TieredFeeModel

TIMEFRAME = "1h"
SYMBOL = "BTC"

def load_data():
    base = datetime(2025, 1, 1, tzinfo=UTC)
    prices = [100.0, 102.0, 105.0, 103.0, 101.0, 106.0, 110.0, 108.0]
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i + 1) for i in range(len(prices))],
        "open": [p - 0.2 for p in prices],
        "high": [p + 1.0 for p in prices],
        "low": [p - 1.0 for p in prices],
        "close": prices,
        "volume": [100.0] * len(prices),
    })

strategy = (
    nt.Strategy("cli_fee_strat")
    .long(enter=nt.close > nt.close.lag(1), exit=nt.close < nt.close.lag(1))
    .size(pct_equity=0.5)
)
"""
    low_file = _write_strategy_file(
        tmp_path,
        "low_fee_strat",
        common_header + "\nFEE_MODEL = TieredFeeModel.flat(0.0001)\n",
    )
    high_file = _write_strategy_file(
        tmp_path,
        "high_fee_strat",
        common_header + "\nFEE_MODEL = TieredFeeModel.flat(0.01)\n",
    )
    no_fee_file = _write_strategy_file(tmp_path, "no_fee_strat", common_header)

    # Zero overhead / None when not defined
    loaded_none = cli._load_strategy_target(str(no_fee_file), {})
    assert loaded_none.fee_model is None

    # End-to-end backtest picks up FEE_MODEL and impacts final_equity materially
    assert cli.main(["backtest", str(low_file), "--json"]) == 0
    low_payload = json.loads(capsys.readouterr().out)
    assert cli.main(["backtest", str(high_file), "--json"]) == 0
    high_payload = json.loads(capsys.readouterr().out)
    assert low_payload["final_equity"] > high_payload["final_equity"] + 500.0

    # Verify wiring into paper, signal_feed, and exclusion from live
    recorded: list[tuple[str, dict[str, Any]]] = []

    def _make_stub(name: str) -> Any:
        def _stub(strat: Strategy, **kwargs: Any) -> LiveResult:
            recorded.append((name, kwargs))
            mode = "live" if name == "live" else "paper"
            return _fake_live_result(mode, strat.name, kwargs["timeframe"])

        return _stub

    monkeypatch.setattr(nt, "paper", _make_stub("paper"))
    monkeypatch.setattr(nt, "signal_feed", _make_stub("signal_feed"))
    monkeypatch.setattr(nt, "live", _make_stub("live"))

    assert cli.main(["run", "paper", str(high_file), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)
    assert recorded[-1][1]["fee_model"].config.flat_rate == pytest.approx(0.01)

    assert cli.main(["run", "signal-feed", str(high_file), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)
    assert recorded[-1][1]["fee_model"].config.flat_rate == pytest.approx(0.01)

    assert cli.main(["run", "live", str(high_file), "--confirm-live", "--quiet"]) == 0
    assert "fee_model" not in recorded[-1][1]


@pytest.mark.parametrize(
    ("factory_code", "params", "expected_rate"),
    [
        ("def build_fee_model():\n    return TieredFeeModel.flat(0.0011)\n", {}, 0.0011),
        (
            "def build_fee_model(strategy):\n"
            "    assert strategy.name == 'tpl_strat'\n"
            "    return TieredFeeModel.flat(0.0012)\n",
            {},
            0.0012,
        ),
        (
            "def build_fee_model(strategy, /):\n"
            "    assert strategy.name == 'tpl_strat'\n"
            "    return TieredFeeModel.flat(0.0013)\n",
            {},
            0.0013,
        ),
        (
            "def build_fee_model(*, strategy):\n"
            "    assert strategy.name == 'tpl_strat'\n"
            "    return TieredFeeModel.flat(0.0014)\n",
            {},
            0.0014,
        ),
        (
            "def build_fee_model(**params):\n"
            "    return TieredFeeModel.flat(0.0015 if params.get('fast') == 7 else 0.0001)\n",
            {"fast": 7},
            0.0015,
        ),
        (
            "def build_fee_model(strategy, **params):\n"
            "    assert strategy.name == 'tpl_strat'\n"
            "    return TieredFeeModel.flat(0.0016 if params.get('fast') == 8 else 0.0001)\n",
            {"fast": 8},
            0.0016,
        ),
        (
            "def build_fee_model(strategy, fast=3):\n"
            "    assert strategy.name == 'tpl_strat'\n"
            "    return TieredFeeModel.flat(0.0017 if fast == 9 else 0.0001)\n",
            {"fast": 9, "slow": 21},
            0.0017,
        ),
        ("def build_fee_model():\n    return None\n", {}, None),
    ],
)
def test_cli_build_fee_model_signatures_and_precedence(
    tmp_path: Path,
    factory_code: str,
    params: dict[str, Any],
    expected_rate: float | None,
) -> None:
    body = (
        "import naughty as nt\n"
        "from naughty.runner import TieredFeeModel\n\n"
        "@nt.strategy\n"
        "def tpl_strat(fast: int = 3, slow: int = 10) -> nt.Strategy:\n"
        "    return nt.Strategy('tpl_strat').weights(nt.close * 0.0)\n\n"
        "FEE_MODEL = TieredFeeModel.flat(0.0099)\n\n" + factory_code
    )
    strat_file = _write_strategy_file(tmp_path, f"factory_{abs(hash(factory_code))}", body)
    loaded = cli._load_strategy_target(str(strat_file), params)
    if expected_rate is None:
        assert loaded.fee_model is None
    else:
        assert isinstance(loaded.fee_model, TieredFeeModel)
        assert loaded.fee_model.config.flat_rate == pytest.approx(expected_rate)


@pytest.mark.parametrize(
    ("bad_snippet", "expected_err"),
    [
        ("FEE_MODEL = 0.001\n", "FEE_MODEL"),
        ("build_fee_model = 'not_callable'\n", "callable"),
        ("def build_fee_model():\n    return 0.001\n", "expected Nautilus FeeModel"),
        ("def build_fee_model(missing_required_arg):\n    return None\n", "build_fee_model"),
    ],
)
def test_cli_fee_model_validation_errors(
    tmp_path: Path,
    capsys: CaptureFixture[str],
    bad_snippet: str,
    expected_err: str,
) -> None:
    body = (
        "import naughty as nt\n"
        "strategy = nt.Strategy('bad_fee').weights(nt.close * 0.0)\n" + bad_snippet
    )
    strat_file = _write_strategy_file(tmp_path, f"bad_{abs(hash(bad_snippet))}", body)
    rc = cli.main(["run", "dry", str(strat_file), "--symbol", "BTC"])
    assert rc == 2
    assert expected_err in capsys.readouterr().err
