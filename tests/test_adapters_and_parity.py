"""Comprehensive tests for pluggable adapters, live paper runner, and 188-night HL-XYZ100 parity."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.adapters import (
    Hyperliquid,
    OxArchive,
    ParquetTradFi,
    TradFi,
    YahooTradFi,
)
from naughty.adapters.base import (
    align_l1_orderbook_causal,
    align_series_backward,
    filter_and_dedup_trades,
    resample_enriched_bars,
)
from naughty.adapters.hyperliquid import (
    build_hl_fee_presets,
    parse_asset_ctx_entry,
    resolve_hl_instrument_id,
)
from naughty.expr import CompilationError
from naughty.live import load_live_state
from naughty.streams import ask_sz, bid_sz, buy_vol, oi, premium, sell_vol
from naughty.ta import atr, bbands, close, ema, high, low, sma

LEGACY_DATA_DIR = Path("/home/this_pc/nq-absorption-fade/data")
TRADFI_2026_DIR = LEGACY_DATA_DIR / "tradfi_2026"
HAS_LEGACY_DATA = (
    LEGACY_DATA_DIR / "bars_hl_weeknight_full2026"
).is_dir() and TRADFI_2026_DIR.is_dir()


# ---------------------------------------------------------------------------
# 1. Causal Alignment, Trade Dedup, Resampling, & Secret Hygiene
# ---------------------------------------------------------------------------


def test_causal_backward_alignment_blocks_plus_1ms_lookahead() -> None:
    bounds = np.array([1_000_000, 1_060_000, 1_120_000], dtype=np.int64)
    # Snapshot at 1_000_001 (+1ms after first boundary) MUST NOT leak into index 0!
    snap_ts = np.array([1_000_001, 1_060_000, 1_120_001], dtype=np.int64)
    vals = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    aligned = align_series_backward(snap_ts, vals, bounds)
    assert np.isnan(aligned[0])
    assert aligned[1] == pytest.approx(20.0)
    assert aligned[2] == pytest.approx(20.0)


def test_l1_orderbook_causal_alignment_and_trade_dedup() -> None:
    bounds = np.array([60_000, 120_000], dtype=np.int64)
    raw_ob = [
        {
            "timestamp": 59_500,
            "bids": [{"px": 100.0, "sz": 2.0}],
            "asks": [{"px": 101.0, "sz": 3.0}],
        },
        {
            "timestamp": 60_001,
            "bids": [{"px": 105.0, "sz": 9.0}],
            "asks": [{"px": 106.0, "sz": 9.0}],
        },
    ]
    bp, ap, bs, ask_s, cov = align_l1_orderbook_causal(raw_ob, bounds)
    assert bp[0] == pytest.approx(100.0)
    assert ap[0] == pytest.approx(101.0)
    assert bs[0] == pytest.approx(2.0)
    assert ask_s[0] == pytest.approx(3.0)
    assert bp[1] == pytest.approx(105.0)
    assert cov == pytest.approx(1.0)

    raw_trades = [
        # Valid crossed trade
        {
            "timestamp": 10_000,
            "crossed": True,
            "trade_id": 1,
            "order_id": 10,
            "side": "B",
            "price": 101.0,
            "size": 2.5,
        },
        # Exact duplicate (trade_id, order_id) -> dropped
        {
            "timestamp": 10_000,
            "crossed": True,
            "trade_id": 1,
            "order_id": 10,
            "side": "B",
            "price": 101.0,
            "size": 2.5,
        },
        # Non-crossed passive leg -> dropped
        {
            "timestamp": 10_000,
            "crossed": False,
            "trade_id": 1,
            "order_id": 11,
            "side": "A",
            "price": 101.0,
            "size": 2.5,
        },
        # Out-of-range at exact end_ms (half-open [start, end)) -> dropped
        {
            "timestamp": 60_000,
            "crossed": True,
            "trade_id": 2,
            "order_id": 12,
            "side": "A",
            "price": 100.0,
            "size": 1.0,
        },
    ]
    df = filter_and_dedup_trades(raw_trades, 0, 60_000, require_crossed=True)
    assert len(df) == 1
    assert df["size"][0] == pytest.approx(2.5)


def test_oxarchive_secret_redaction_and_resampling() -> None:
    secret = "0xa_super_secret_token_999"
    ox = OxArchive(api_key=secret, legacy_nq_dir=LEGACY_DATA_DIR if HAS_LEGACY_DATA else None)
    assert secret not in repr(ox)
    assert "configured" in repr(ox)

    # 1_700_000_100s is exact multiple of 180s (3m); first 1m bar closes at +60s.
    base_ns = 1_700_000_160_000_000_000
    df_1m = pl.DataFrame(
        {
            "ts_event": [base_ns + i * 60_000_000_000 for i in range(6)],
            "open": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "high": [101.0, 103.0, 102.5, 105.0, 106.0, 105.5],
            "low": [99.0, 100.0, 101.0, 102.0, 103.5, 104.0],
            "close": [101.0, 102.0, 102.5, 104.0, 105.0, 104.5],
            "volume": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "buy_vol": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "sell_vol": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "oi": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "spread": [1.0, 1.0, 2.0, 1.0, 1.0, 1.5],
        }
    )
    df_3m = resample_enriched_bars(df_1m, "3m")
    assert len(df_3m) == 2
    assert df_3m["open"][0] == pytest.approx(100.0)
    assert df_3m["high"][0] == pytest.approx(103.0)
    assert df_3m["low"][0] == pytest.approx(99.0)
    assert df_3m["close"][0] == pytest.approx(102.5)
    assert df_3m["volume"][0] == pytest.approx(6.0)
    assert df_3m["buy_vol"][0] == pytest.approx(3.0)
    assert df_3m["oi"][0] == pytest.approx(12.0)  # state stream -> last!
    assert df_3m["spread"][0] == pytest.approx(2.0)  # state stream -> last!


# ---------------------------------------------------------------------------
# 2. Hyperliquid & TradFi Adapter Unit Tests
# ---------------------------------------------------------------------------


def test_hyperliquid_presets_and_asset_ctx_parsing() -> None:
    presets = build_hl_fee_presets()
    assert presets["conserv_tm"].maker < 0.0  # negative maker rebate supported!
    assert presets["retail_tt"].include_spread is True
    assert presets["retail_tt"].stop_slip_offset == pytest.approx(1.0)

    hl = Hyperliquid(
        hip3=True, environment="mainnet", fee_preset="conserv_tm", private_key="0xdeadbeef"
    )
    assert "0xdeadbeef" not in repr(hl)
    assert hl.resolve_instrument_id("xyz:XYZ100") == "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    assert resolve_hl_instrument_id("BTC", hip3=False) == "BTC-USD-PERP.HYPERLIQUID"

    parsed = parse_asset_ctx_entry(
        {"openInterest": "5400.5", "markPx": "25010.0", "oraclePx": "25000.0", "funding": "0.00001"}
    )
    assert parsed["oi"] == pytest.approx(5400.5)
    assert parsed["premium"] == pytest.approx(10.0 / 25000.0)
    assert parsed["funding"] == pytest.approx(0.00001)


def test_yahoo_tradfi_mock_and_smart_factory(tmp_path: Path) -> None:
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1770040800, 1770127200],
                    "indicators": {
                        "quote": [
                            {
                                "open": [18.0, 19.0],
                                "high": [19.5, 20.0],
                                "low": [17.5, 18.5],
                                "close": [18.5, 19.2],
                                "volume": [0, 0],
                            }
                        ]
                    },
                }
            ]
        }
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    yt = YahooTradFi(
        ["^VIX"],
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_handler),
    )
    assert yt.capabilities().tradeable is False
    df = yt.fetch_symbol("^VIX", date(2026, 2, 1), date(2026, 2, 10))
    assert len(df) == 2
    assert (tmp_path / "vix_1d.parquet").is_file()

    # Smart factory TradFi(...) routes path -> ParquetTradFi, symbols -> YahooTradFi
    assert isinstance(TradFi(tmp_path), ParquetTradFi)
    assert isinstance(TradFi(symbols=["^VIX"]), YahooTradFi)


def test_live_requires_explicit_confirm_live() -> None:
    strat = (
        nt.Strategy("safety_check").long(enter=close > sma(5), exit=close < sma(5)).size(qty=1.0)
    )
    with pytest.raises(RuntimeError, match="confirm_live=True"):
        nt.live(strat, timeframe="1m", symbol="xyz:XYZ100")


# ---------------------------------------------------------------------------
# 3. Capability Inspection Errors, Resolution Switching & TradFi -> HL
# ---------------------------------------------------------------------------


def test_inspect_raises_clear_error_when_aux_stream_uncovered() -> None:
    tradfi = ParquetTradFi(TRADFI_2026_DIR) if HAS_LEGACY_DATA else YahooTradFi(["^VIX"])
    assert tradfi.capabilities().resolutions == frozenset({"bar"})

    strat_missing = (
        nt.Strategy("missing_oi_adapter")
        .use(tradfi)
        .long(enter=oi > oi.lag(1), exit=oi < oi.lag(1))
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="oi"):
        strat_missing.inspect(timeframe="3m")

    # Requesting tick resolution when only a bar-only TradFi adapter is attached must raise
    strat_tick_missing = (
        nt.Strategy("missing_tick_adapter")
        .use(tradfi)
        .resolution("tick")
        .long(enter=close > sma(5), exit=close < sma(5))
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="tick"):
        strat_tick_missing.inspect(timeframe="3m")


@pytest.mark.skipif(not HAS_LEGACY_DATA, reason="Local nq-absorption-fade/data cache not present")
def test_resolution_bar_vs_tick_switching() -> None:
    adapters = (
        Hyperliquid(hip3=True, fee_preset="conserv_tm"),
        OxArchive(legacy_nq_dir=LEGACY_DATA_DIR),
    )
    strat_bar = (
        nt.Strategy("res_bar")
        .use(*adapters)
        .long(enter=close > sma(10), exit=close < sma(10))
        .size(qty=1.0)
        .stop_loss(offset=50.0)
    )
    plan_bar = strat_bar.inspect(timeframe="3m")
    assert plan_bar.min_resolution == "bar"

    strat_tick = (
        nt.Strategy("res_tick")
        .use(*adapters)
        .long(
            enter=close > sma(10),
            exit=close < sma(10),
            order=nt.Order.limit(
                at=close - 0.25 * atr(14, method="sma"), post_only=True, expire="3b"
            ),
        )
        .size(qty=1.0)
        .stop_loss(offset=50.0)
    )
    plan_tick = strat_tick.inspect(timeframe="3m")
    assert plan_tick.min_resolution == "tick"

    res_bar = nt.run(
        strat_bar, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-05"
    )
    res_tick = nt.run(
        strat_tick, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-05"
    )
    assert res_bar.diagnose()["strategy_name"] == "res_bar"
    assert res_tick.diagnose()["strategy_name"] == "res_tick"


@pytest.mark.skipif(not HAS_LEGACY_DATA, reason="Local nq-absorption-fade/data cache not present")
def test_tradfi_to_hl_reference_isolation_and_sweep() -> None:
    @nt.strategy
    def cme_lead_hl(
        ema_n: Annotated[int, nt.Range(5, 10, 5)] = 5,
        vix_cap: Annotated[float, nt.Choice(0.78, 0.90)] = 0.90,
    ) -> nt.Strategy:
        nq_trend = close["NQ=F"] > ema(close["NQ=F"], ema_n)
        calm = (close["^VIX"] / close["^VXN"]) <= vix_cap
        return (
            nt.Strategy("cme_lead_hl")
            .use(
                Hyperliquid(hip3=True, fee_preset="retail_tt"),
                OxArchive(legacy_nq_dir=LEGACY_DATA_DIR),
                ParquetTradFi(TRADFI_2026_DIR),
            )
            .long(enter=nt.all_of(nq_trend, calm, oi > oi.lag(1)), exit=nt.not_(nq_trend))
            .size(qty=2.0)
            .stop_loss(pct=0.01)
            .max_hold("15b")
        )

    concrete = cme_lead_hl()
    plan = concrete.inspect(timeframe="3m")
    assert "xyz:XYZ100" not in plan.reference_symbols
    assert set(plan.reference_symbols) >= {"NQ=F", "^VIX", "^VXN"}

    res = nt.run(
        concrete, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-12"
    )
    trades_df = res.trades()
    if not trades_df.is_empty() and "symbol" in trades_df.columns:
        assert set(trades_df["symbol"].to_list()) <= {"xyz:XYZ100"}

    grid = nt.sweep(
        cme_lead_hl, timeframe="3m", symbol="xyz:XYZ100", start="2026-06-01", end="2026-06-10"
    )
    assert len(grid.to_polars()) == 4


# ---------------------------------------------------------------------------
# 4. 188-Night HL-XYZ100-Fade-v1 Parity (v1A & v1B)
# ---------------------------------------------------------------------------


def _build_hl_xyz100_fade(*, exit_mode: str = "v1a") -> nt.Strategy:
    bb = bbands(close, 20, 3.0, ddof=0)
    mean, upper, lower = bb.middle, bb.upper, bb.lower
    sd = (upper - mean) / 3.0

    # Outside-bar precedence matching hl-xyz100-sniper: upper poke takes precedence over lower
    st_up = high > upper
    st_dn = nt.all_of(low < lower, nt.not_(st_up))
    poke_up = nt.all_of(st_up.lag(1), nt.not_(st_up.lag(2)), nt.not_(st_up))
    poke_dn = nt.all_of(st_dn.lag(1), nt.not_(st_dn.lag(2)), nt.not_(st_dn))

    span_prev = (high.lag(1) - low.lag(1)).clip(lower=1e-9)
    vol_prev = (buy_vol.lag(1) + sell_vol.lag(1)).clip(lower=1e-9)
    tot_book = (bid_sz + ask_sz).clip(lower=1e-9)

    wick_short = (high.lag(1) - close.lag(1)) / span_prev > 0.40
    wick_long = (close.lag(1) - low.lag(1)) / span_prev > 0.40
    push_short = (buy_vol.lag(1) - sell_vol.lag(1)) / vol_prev > 0.0
    push_long = (sell_vol.lag(1) - buy_vol.lag(1)) / vol_prev > 0.0
    book_short = (ask_sz - bid_sz) / tot_book >= -0.35
    book_long = (bid_sz - ask_sz) / tot_book >= -0.35

    sess_ok = nt.in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=["02:00-05:00"],
        sunday_start="18:00",
        skip_half_hour=True,
    )

    # Exact 1m + .tf("3m") parity: 3m BBands gated to 3m bar close + exact 61m L1 & 6m dOI
    core_short_3m = nt.all_of(poke_up, wick_short, push_short, book_short, sess_ok).tf("3m")
    core_long_3m = nt.all_of(poke_dn, wick_long, push_long, book_long, sess_ok).tf("3m")
    short_3m_close = nt.all_of(core_short_3m, nt.not_(core_short_3m.lag(1)))
    long_3m_close = nt.all_of(core_long_3m, nt.not_(core_long_3m.lag(1)))

    doi_6m_ok = (oi - oi.lag(6)) / oi.lag(6).clip(lower=1e-9) >= 0.0
    l1_60m_ok = ((bid_sz + ask_sz).median(61) * close) >= 100_000.0
    vix_ok = (close["^VIX"] / close["^VXN"]) <= 0.78

    enter_short = nt.all_of(short_3m_close, doi_6m_ok, premium > 0.0, l1_60m_ok, vix_ok)
    enter_long = nt.all_of(long_3m_close, doi_6m_ok, premium < 0.0, l1_60m_ok, vix_ok)

    adapters = (
        Hyperliquid(hip3=True, fee_preset="retail_tt"),
        OxArchive(legacy_nq_dir=LEGACY_DATA_DIR),
        ParquetTradFi(TRADFI_2026_DIR),
    )

    if exit_mode == "v1a":
        return (
            nt.Strategy("hl_xyz100_fade_v1a")
            .use(*adapters)
            .short(enter=enter_short, exit=(close <= mean - 0.25 * sd).tf("3m"))
            .long(enter=enter_long, exit=(close >= mean + 0.25 * sd).tf("3m"))
            .size(qty=20.0)
            .stop_loss(offset=60.0)
            .max_hold("90b")
            .session_flatten("09:30", tz="America/New_York")
        )

    is_long_side = nt.hold(enter=enter_long, exit=enter_short)
    mean_3m = mean.tf("3m")
    sd_3m = sd.tf("3m")
    return (
        nt.Strategy("hl_xyz100_fade_v1b")
        .use(*adapters)
        .short(enter=enter_short)
        .long(enter=enter_long)
        .size(qty=20.0)
        .stop_loss(offset=60.0)
        .scale_out(
            fraction=0.5,
            target=nt.when(is_long_side, mean_3m + 0.25 * sd_3m).otherwise(mean_3m - 0.25 * sd_3m),
            be_trigger=mean_3m,
            be_offset=2.0,
            runner_target=nt.when(is_long_side, mean_3m + 1.0 * sd_3m).otherwise(
                mean_3m - 1.0 * sd_3m
            ),
            runner_max_hold="150b",
        )
        .max_hold("90b")
        .session_flatten("09:30", tz="America/New_York")
    )


@pytest.mark.skipif(not HAS_LEGACY_DATA, reason="Local nq-absorption-fade/data cache not present")
def test_188_night_hl_xyz100_fade_v1a_and_v1b(tmp_path: Path) -> None:
    strat_a = _build_hl_xyz100_fade(exit_mode="v1a")
    plan_a = strat_a.inspect(timeframe="1m")
    assert {"oi", "premium", "buy_vol", "sell_vol", "bid_sz", "ask_sz"} <= plan_a.required_streams
    assert set(plan_a.reference_symbols) == {"^VIX", "^VXN"}

    res_a = nt.run(strat_a, timeframe="1m", symbol="xyz:XYZ100")
    diag_a = res_a.diagnose()
    assert diag_a["trade_count"] == 20
    assert diag_a["win_rate"] == pytest.approx(0.95, abs=1e-6)
    assert diag_a["net_pnl"] == pytest.approx(13_927.80, abs=200.0)
    stats_a = res_a.stats()
    assert isinstance(stats_a, dict)
    monthly_a = res_a.monthly()
    assert isinstance(monthly_a, pl.DataFrame)

    # Verify Nautilus Plotly tearsheet generation works cleanly
    ts_path = res_a.tearsheet(tmp_path / "v1a_tearsheet.html")
    assert ts_path.is_file()
    assert ts_path.stat().st_size > 1_000

    strat_b = _build_hl_xyz100_fade(exit_mode="v1b")
    res_b = nt.run(strat_b, timeframe="1m", symbol="xyz:XYZ100")
    diag_b = res_b.diagnose()
    assert diag_b["trade_count"] == 20
    assert diag_b["win_rate"] == pytest.approx(0.85, abs=1e-6)
    assert diag_b["net_pnl"] > 12_500.0


# ---------------------------------------------------------------------------
# 5. Live Paper Smoke Test Against Real Hyperliquid Mainnet
# ---------------------------------------------------------------------------


def test_live_paper_hyperliquid_mainnet_smoke(tmp_path: Path) -> None:
    strat = (
        nt.Strategy("hl_paper_smoke")
        .use(Hyperliquid(hip3=True, environment="mainnet", fee_preset="retail_tt"))
        .long(enter=nt.all_of(close > sma(5), oi > 0.0), exit=close < sma(5))
        .size(qty=1.0)
        .stop_loss(offset=50.0)
    )
    state_dir = tmp_path / "paper_smoke"
    live_res = nt.paper(
        strat,
        timeframe="1m",
        symbol="xyz:XYZ100",
        state_dir=state_dir,
        max_seconds=6.0,
    )
    assert live_res.mode == "paper"
    assert live_res.environment == "mainnet"
    assert live_res.traded_symbols == ("xyz:XYZ100",)
    assert live_res.elapsed_seconds >= 4.0
    # Must receive real live Hyperliquid mainnet telemetry (mark/index/funding/quote/trade/oi)
    total_events = (
        live_res.quotes_received
        + live_res.trades_received
        + live_res.mark_updates
        + live_res.index_updates
        + live_res.funding_updates
        + live_res.aux_updates
    )
    assert total_events > 0
    assert "xyz:XYZ100" in live_res.last_aux
    assert "oi" in live_res.last_aux["xyz:XYZ100"]

    # Verify atomic state.json + events.jsonl persistence
    saved = load_live_state(state_dir)
    assert saved is not None
    assert saved["strategy_name"] == "hl_paper_smoke"
    events_file = state_dir / "events.jsonl"
    assert events_file.is_file()
    lines = [
        json.loads(line)
        for line in events_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(row["event"] == "session_start" for row in lines)
    assert any(row["event"] == "session_stop" for row in lines)
