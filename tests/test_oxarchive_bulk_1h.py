"""Tests for OxArchive >=1h fast path, consolidated/atomic cache, UTC bounds, and HL bulk ctxs."""

import json
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import polars as pl
import pytest

import naughty as nt
from naughty.adapters.base import NY_TZ
from naughty.adapters.hyperliquid import (
    HYPERLIQUID_LIVE_POLL_STREAMS,
    HYPERLIQUID_LIVE_STREAMS,
    Hyperliquid,
    parse_all_dex_asset_ctx_entry,
    parse_asset_ctx_entry,
)
from naughty.adapters.oxarchive import (
    CONSOLIDATED_1H_BARS_FILE,
    CONSOLIDATED_FUNDING_FILE,
    CONSOLIDATED_OI_IMPACT_FILE,
    OxArchive,
    OxArchiveClient,
    atomic_write_parquet,
    can_use_1h_fast_path,
    compute_impact_spread_bps,
    discover_consolidated_1h_symbols,
    load_consolidated_1h_cache,
)
from naughty.adapters.oxarchive.cache import (
    merge_cached_bars,
    read_symbol_bar_cache,
    symbol_bar_cache_path,
)
from naughty.streams import AUX_RESAMPLE_AGG, LiveAuxPollerProtocol

if TYPE_CHECKING:
    from pathlib import Path

HOUR_MS = 3_600_000
HOUR_NS = 3_600_000_000_000
T0 = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
T0_MS = int(T0.timestamp() * 1000)


# ---------------------------------------------------------------------------
# 1. Native >=1h Server-Side REST & Warmup Fast Path
# ---------------------------------------------------------------------------


def test_can_use_1h_fast_path_gating() -> None:
    assert AUX_RESAMPLE_AGG["impact_spread_bps"] == "last"
    ok_streams = frozenset(
        {
            "oi",
            "oi_one_side_usd",
            "funding",
            "premium",
            "mark_px",
            "oracle_px",
            "mid_px",
            "impact_bid",
            "impact_ask",
            "impact_spread_bps",
            "spread",
            "quote_vol",
            "venue_is_hip3",
            "liq_buy_usd",
            "liq_sell_usd",
            "liq_long_24h_usd",
            "liq_short_24h_usd",
            "pos_long_entry",
            "vwap_breadth_pct",
        }
    )
    for tf in ("1h", "4h", "6h", "1d"):
        assert can_use_1h_fast_path(tf, min_resolution="bar", required_streams=ok_streams) is True
    for tf in ("1m", "5m", "15m", "30m"):
        assert can_use_1h_fast_path(tf, min_resolution="bar", required_streams=frozenset()) is False
    assert can_use_1h_fast_path("1h", min_resolution="tick", required_streams=frozenset()) is False

    subhourly_only = (
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        "buy_vol",
        "sell_vol",
        "force_cancels",
        "of_limit_placed",
        "of_canceled",
        "of_filled",
        "of_force_canceled",
        "of_triggered",
        "maj_liq_long_15m_usd",
        "maj_liq_short_15m_usd",
        "s2_fuel_up_usd",
        "s2_fuel_dn_usd",
        "s3_trigger_skew_2pct",
    )
    for stream_name in subhourly_only:
        assert (
            can_use_1h_fast_path(
                "1h", min_resolution="bar", required_streams=frozenset({stream_name})
            )
            is False
        )


def test_client_fetch_enriched_window_1h_strict_causality_and_impact_spread() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        assert "/orderbook/" not in path and "/trades/" not in path
        if "/candles/" in path:
            assert params["interval"] == "1h"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + i * HOUR_MS,
                            "open": 100.0 + i,
                            "high": 102.0 + i,
                            "low": 99.0 + i,
                            "close": 101.0 + i,
                            "volume": 10.0 + i,
                            "quote_volume": 1000.0 * (i + 1),
                        }
                        for i in range(4)
                    ]
                },
            )
        if "/openinterest/" in path:
            assert params["interval"] == "1h"
            return httpx.Response(
                200,
                json={
                    "data": [
                        # Bar 0 [00:00, 01:00) -> mid_px used as ref
                        {
                            "timestamp": T0_MS,
                            "open_interest": 500.0,
                            "mark_price": 100.5,
                            "oracle_price": 100.0,
                            "mid_price": 100.0,
                            "impact_bid_price": 99.9,
                            "impact_ask_price": 100.1,
                        },
                        # Bar 1 [01:00, 02:00) -> MUST NOT leak into bar 0; mark_px fallback
                        {
                            "timestamp": T0_MS + HOUR_MS,
                            "open_interest": 600.0,
                            "mark_price": 200.0,
                            "oracle_price": 199.0,
                            "impact_bid_price": 199.8,
                            "impact_ask_price": 200.2,
                        },
                        # Bar 2 [02:00, 03:00) -> 0.5*(bid+ask) fallback when mid/mark absent
                        {
                            "timestamp": T0_MS + 2 * HOUR_MS,
                            "open_interest": 700.0,
                            "impact_bid_price": 99.0,
                            "impact_ask_price": 101.0,
                        },
                        # Bar 3 [03:00, 04:00) -> crossed impact quote -> NaN spread_bps
                        {
                            "timestamp": T0_MS + 3 * HOUR_MS,
                            "open_interest": 800.0,
                            "impact_bid_price": 105.0,
                            "impact_ask_price": 104.0,
                        },
                    ]
                },
            )
        if "/funding/" in path:
            assert params["interval"] == "1h"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": T0_MS, "funding_rate": 0.0001, "premium": 0.0002},
                        # Bar 1 funding MUST NOT leak into bar 0!
                        {"timestamp": T0_MS + HOUR_MS, "funding_rate": 0.0005, "premium": 0.0006},
                    ]
                },
            )
        if "/liquidations/" in path and path.endswith("/volume"):
            assert params["interval"] == "1h"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": T0_MS, "short_usd": 12_000.0, "long_usd": 34_000.0},
                        {"timestamp": T0_MS + 2 * HOUR_MS, "short_usd": 5_000.0, "long_usd": 0.0},
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    req = frozenset(
        {
            "quote_vol",
            "oi",
            "mark_px",
            "oracle_px",
            "mid_px",
            "impact_bid",
            "impact_ask",
            "impact_spread_bps",
            "spread",
            "funding",
            "premium",
            "liq_buy_usd",
            "liq_sell_usd",
        }
    )
    with OxArchiveClient(
        api_key="test-key", transport=httpx.MockTransport(_handler), retries=1
    ) as client:
        df = client.fetch_enriched_window_1h(
            "BTC", T0_MS, T0_MS + 4 * HOUR_MS, required_streams=req
        )
        assert len(df) == 4
        assert df["ts_event"].to_list() == [
            (T0_MS + (i + 1) * HOUR_MS) * 1_000_000 for i in range(4)
        ]
        assert df["close"].to_list() == pytest.approx([101.0, 102.0, 103.0, 104.0])
        assert df["quote_vol"].to_list() == pytest.approx([1000.0, 2000.0, 3000.0, 4000.0])

        # Strict causal OI/funding alignment: bar 0 sees ONLY [00:00, 01:00) bucket!
        assert df["oi"].to_list() == pytest.approx([500.0, 600.0, 700.0, 800.0])
        assert df["funding"].to_list() == pytest.approx([0.0001, 0.0005, 0.0005, 0.0005])
        assert df["impact_spread_bps"][0] == pytest.approx(0.2 / 100.0 * 1e4)
        assert df["impact_spread_bps"][1] == pytest.approx(0.4 / 200.0 * 1e4)
        assert df["impact_spread_bps"][2] == pytest.approx(2.0 / 100.0 * 1e4)
        assert math.isnan(df["impact_spread_bps"][3])
        assert df["liq_buy_usd"].to_list() == pytest.approx([12_000.0, 0.0, 5_000.0, 0.0])
        assert df["liq_sell_usd"].to_list() == pytest.approx([34_000.0, 0.0, 0.0, 0.0])

        # Rejects sub-hourly/L1 streams on interval='1h'
        with pytest.raises(ValueError, match="sub-hourly/L1"):
            client.fetch_enriched_window_1h(
                "BTC", T0_MS, T0_MS + HOUR_MS, required_streams=frozenset({"force_cancels"})
            )

        # Short window < 1h returns empty frame with zero HTTP requests
        before_n = len(seen)
        empty = client.fetch_enriched_window_1h("BTC", T0_MS, T0_MS + 1_800_000)
        assert empty.is_empty() and len(seen) == before_n

    assert math.isnan(compute_impact_spread_bps(101.0, 100.0))
    assert math.isnan(compute_impact_spread_bps(0.0, 100.0))
    assert compute_impact_spread_bps(99.5, 100.5, mid_px=100.0) == pytest.approx(100.0)


def test_oxarchive_load_backtest_4h_resamples_from_1h_fast_path_and_tick_falls_back() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        if "/candles/" in path and params.get("interval") == "1h":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + i * HOUR_MS,
                            "open": 100.0 + i,
                            "high": 102.0 + i,
                            "low": 99.0 + i,
                            "close": 101.0 + i,
                            "volume": 5.0,
                            "quote_volume": 500.0,
                        }
                        for i in range(8)
                    ]
                },
            )
        if "/openinterest/" in path and params.get("interval") == "1h":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + i * HOUR_MS,
                            "open_interest": 100.0 + i,
                            "mid_price": 100.0,
                            "impact_bid_price": 99.9,
                            "impact_ask_price": 100.1 + 0.01 * i,
                        }
                        for i in range(8)
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(api_key="test-key", transport=httpx.MockTransport(_handler), retries=1)
    plan_4h = SimpleNamespace(
        traded_symbols=("BTC",),
        required_streams=frozenset({"quote_vol", "oi", "impact_spread_bps"}),
        min_resolution="bar",
    )
    bundle = ox.load_backtest(plan_4h, timeframe="4h", start="2026-08-01", end="2026-08-01")
    assert bundle is not None
    df_4h = bundle.bars["BTC"]["4h"]
    assert len(df_4h) == 2
    assert df_4h["open"].to_list() == pytest.approx([100.0, 104.0])
    assert df_4h["close"].to_list() == pytest.approx([104.0, 108.0])
    assert df_4h["quote_vol"].to_list() == pytest.approx([2000.0, 2000.0])
    assert df_4h["oi"].to_list() == pytest.approx([103.0, 107.0])
    assert df_4h["impact_spread_bps"][0] == pytest.approx((100.13 - 99.9) / 100.0 * 1e4)
    assert all(prm.get("interval") == "1h" for _, prm in seen)

    # Tick resolution MUST NOT use the 1h fast path (requires L1/orderbook)
    seen.clear()
    plan_tick = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset(), min_resolution="tick"
    )
    ox.load_backtest(plan_tick, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert any("/orderbook/" in p for p, _ in seen)
    assert not any(prm.get("interval") == "1h" for p, prm in seen if "/candles/" in p)


def test_oxarchive_warmup_1h_fast_path_and_cache_reuse(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
    end_hr_ms = (now_ms // HOUR_MS) * HOUR_MS
    calls: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        calls.append((path, params))
        if "/candles/" in path:
            assert params["interval"] == "1h"
            # Include 4 completed hours + 1 unclosed current hour (must be excluded!)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": end_hr_ms - (4 - i) * HOUR_MS,
                            "open": 100.0 + i,
                            "high": 101.0 + i,
                            "low": 99.0 + i,
                            "close": 100.5 + i,
                            "volume": 10.0,
                            "quote_volume": 1000.0,
                        }
                        for i in range(5)
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(
        api_key="test-key",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_handler),
        retries=1,
    )
    req = frozenset({"quote_vol"})
    w1 = ox.hydrate_warmup("BTC", lookback_minutes=240, timeframe="1h", required_streams=req)
    assert len(w1) == 4
    assert w1["ts_event"][-1] == end_hr_ms * 1_000_000
    assert len(calls) == 1
    assert symbol_bar_cache_path(tmp_path, "BTC", interval="1h").is_file()
    assert not list((tmp_path / "bars_1h_cache").glob("*.tmp.*"))

    # Repeat warmup in same hour -> 100% cache hit, ZERO HTTP calls (even with no API key!)
    ox_offline = OxArchive(
        api_key=None,
        cache_dir=tmp_path,
        transport=httpx.MockTransport(lambda _r: pytest.fail("unexpected HTTP on warmup hit")),
    )
    w2 = ox_offline.hydrate_warmup(
        "BTC", lookback_minutes=240, timeframe="1h", required_streams=req
    )
    assert w2.equals(w1)

    # Bulk warmup on 4h uses 1h fast path (BTC cache hit, ETH fetched via 1h REST)
    calls.clear()
    bulk = ox.hydrate_warmup_bulk(
        ["BTC", "ETH"], timeframe="4h", lookback_bars=1, required_streams=req
    )
    assert set(bulk) == {"BTC", "ETH"}
    assert bulk["BTC"].equals(bulk["ETH"])
    assert 1 <= len(bulk["ETH"]) <= 2
    assert bulk["ETH"]["quote_vol"].sum() == pytest.approx(4000.0)
    assert len(calls) == 1 and calls[0][0].endswith("/candles/ETH")


# ---------------------------------------------------------------------------
# 2. Multi-Symbol Consolidated 1h Parquet Cache + Incremental Persistence
# ---------------------------------------------------------------------------


def _write_consolidated_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 2026-08-01 23:00Z (open) -> close 2026-08-02 00:00Z (belongs to Aug 1)
    # 2026-08-02 00:00Z (open) -> close 2026-08-02 01:00Z (belongs to Aug 2)
    # 2026-08-02 01:00Z (open) -> close 2026-08-02 02:00Z (belongs to Aug 2)
    t_aug1_23 = datetime(2026, 8, 1, 23, 0, tzinfo=UTC)
    t_aug2_00 = datetime(2026, 8, 2, 0, 0, tzinfo=UTC)
    t_aug2_01 = datetime(2026, 8, 2, 1, 0, tzinfo=UTC)
    t_aug2_02 = datetime(2026, 8, 2, 2, 0, tzinfo=UTC)

    pl.DataFrame(
        {
            "sym": ["BTC", "BTC", "BTC", "ETH", "ETH", "DELISTED"],
            "t": [t_aug1_23, t_aug2_00, t_aug2_01, t_aug2_00, t_aug2_01, t_aug1_23],
            "close": [50_000.0, 50_500.0, 51_000.0, 3_000.0, 3_060.0, 1.5],
            "qv": [100_000.0, 202_000.0, 255_000.0, 60_000.0, 91_800.0, 5_000.0],
        }
    ).write_parquet(cache_dir / CONSOLIDATED_1H_BARS_FILE)

    # Funding t is settlement time (NO +1h shift) with duplicate (sym, t) last-write-wins!
    pl.DataFrame(
        {
            "sym": ["BTC", "BTC", "BTC", "ETH"],
            "t": [t_aug2_01, t_aug2_01, t_aug2_02, t_aug2_01],
            "rate": [0.0001, 0.00025, -0.0001, 0.0003],
        }
    ).write_parquet(cache_dir / CONSOLIDATED_FUNDING_FILE)

    # OI/impact t is bar open time (+1h shift to bar close)
    pl.DataFrame(
        {
            "sym": ["BTC", "BTC", "ETH"],
            "t": [t_aug2_00, t_aug2_01, t_aug2_00],
            "oi": pl.Series([1000.0, 1100.0, 5000.0], dtype=pl.Float32),
            "mark_px": pl.Series([50_510.0, 51_000.0, 3_000.0], dtype=pl.Float32),
            "oracle_px": pl.Series([50_500.0, 50_990.0, 2_998.0], dtype=pl.Float32),
            "mid_px": pl.Series([50_500.0, float("nan"), 0.0], dtype=pl.Float32),
            "impact_bid": pl.Series([50_490.0, 50_980.0, 2_997.0], dtype=pl.Float32),
            "impact_ask": pl.Series([50_510.0, 51_020.0, 3_003.0], dtype=pl.Float32),
        }
    ).write_parquet(cache_dir / CONSOLIDATED_OI_IMPACT_FILE)


def test_consolidated_1h_parquet_cache_alignment_dedup_and_autodiscovery(tmp_path: Path) -> None:
    _write_consolidated_cache(tmp_path)
    assert discover_consolidated_1h_symbols(tmp_path) == ["BTC", "DELISTED", "ETH"]

    # Auto-discovers BTC + ETH (and skips out-of-range DELISTED with ZERO REST calls!)
    ox = OxArchive(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(lambda _r: pytest.fail("cache must avoid REST")),
    )
    plan = SimpleNamespace(
        traded_symbols=(),
        required_streams=frozenset(
            {"quote_vol", "funding", "mid_px", "impact_bid", "impact_ask", "impact_spread_bps"}
        ),
        min_resolution="bar",
    )
    bundle = ox.load_backtest(plan, timeframe="1h", start="2026-08-02", end="2026-08-02")
    assert bundle is not None
    assert set(bundle.bars) == {"BTC", "ETH"}

    btc = bundle.bars["BTC"]["1h"]
    t_aug2_01_ns = int(datetime(2026, 8, 2, 1, 0, tzinfo=UTC).timestamp() * 1e9)
    t_aug2_02_ns = int(datetime(2026, 8, 2, 2, 0, tzinfo=UTC).timestamp() * 1e9)
    # Aug 1 23:00Z open -> Aug 2 00:00Z close excluded from start="2026-08-02"
    assert btc["ts_event"].to_list() == [t_aug2_01_ns, t_aug2_02_ns]
    assert btc["open"].to_list() == pytest.approx([50_500.0, 51_000.0])
    assert btc["close"].to_list() == pytest.approx([50_500.0, 51_000.0])
    assert btc["quote_vol"].to_list() == pytest.approx([202_000.0, 255_000.0])
    assert btc["volume"].to_list() == pytest.approx([202_000.0 / 50_500.0, 255_000.0 / 51_000.0])
    # Settlement-aligned funding last-write-wins dedup (0.00025 over 0.0001 at 01:00Z)
    assert btc["funding"].to_list() == pytest.approx([0.00025, -0.0001])
    # Impact spread bps: bar 0 uses mid_px=50500, bar 1 falls back to mark_px=51000
    assert btc["mid_px"][0] == pytest.approx(50_500.0)
    assert math.isnan(btc["mid_px"][1])
    assert btc["impact_bid"].to_list() == pytest.approx([50_490.0, 50_980.0], rel=1e-5)
    assert btc["impact_ask"].to_list() == pytest.approx([50_510.0, 51_020.0], rel=1e-5)
    assert btc["impact_spread_bps"][0] == pytest.approx(20.0 / 50_500.0 * 1e4, rel=1e-4)
    assert btc["impact_spread_bps"][1] == pytest.approx(40.0 / 51_000.0 * 1e4, rel=1e-4)

    # ETH missing funding at 02:00Z fills cleanly to 0.0; missing OI at 02:00Z fills to NaN
    eth = bundle.bars["ETH"]["1h"]
    assert eth["funding"].to_list() == pytest.approx([0.0003, 0.0])
    assert eth["impact_spread_bps"][0] == pytest.approx(6.0 / 3_000.0 * 1e4, rel=1e-4)
    assert math.isnan(eth["impact_spread_bps"][1])

    # Trailing hours helper works cleanly
    tail = load_consolidated_1h_cache(tmp_path, trailing_hours=1)
    assert len(tail["BTC"]) == 1 and tail["BTC"]["ts_event"][0] == t_aug2_02_ns

    # Without a consolidated cache, fallback remains ["xyz:XYZ100"]
    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    seen_fallback: list[str] = []

    def _fb_handler(req: httpx.Request) -> httpx.Response:
        seen_fallback.append(req.url.path)
        return httpx.Response(200, json={"data": []})

    OxArchive(
        api_key="k", cache_dir=empty_dir, transport=httpx.MockTransport(_fb_handler), retries=1
    ).load_backtest(
        SimpleNamespace(traded_symbols=(), required_streams=frozenset(), min_resolution="bar"),
        timeframe="1h",
        start="2026-08-02",
        end="2026-08-02",
    )
    assert seen_fallback and (
        "xyz%3AXYZ100" in seen_fallback[0] or "xyz:XYZ100" in seen_fallback[0]
    )


def test_persistent_atomic_cache_hit_incremental_tail_and_column_merge(tmp_path: Path) -> None:
    req_ranges: list[tuple[int, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        s_ms, e_ms = int(params["start"]), int(params["end"])
        if "/candles/" in path:
            req_ranges.append((s_ms, e_ms))
            rows = []
            cur = (s_ms // HOUR_MS) * HOUR_MS
            while cur <= e_ms:
                idx = (cur - T0_MS) // HOUR_MS
                rows.append(
                    {
                        "timestamp": cur,
                        "open": 100.0 + idx,
                        "high": 102.0 + idx,
                        "low": 99.0 + idx,
                        "close": 101.0 + idx,
                        "volume": 10.0,
                        "quote_volume": 1000.0,
                    }
                )
                cur += HOUR_MS
            return httpx.Response(200, json={"data": rows})
        if "/openinterest/" in path:
            rows = []
            cur = (s_ms // HOUR_MS) * HOUR_MS
            while cur <= e_ms:
                rows.append({"timestamp": cur, "open_interest": 777.0})
                cur += HOUR_MS
            return httpx.Response(200, json={"data": rows})
        if "/funding/" in path:
            rows = []
            cur = (s_ms // HOUR_MS) * HOUR_MS
            while cur <= e_ms:
                rows.append({"timestamp": cur, "funding_rate": 0.0002})
                cur += HOUR_MS
            return httpx.Response(200, json={"data": rows})
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(
        api_key="test-key",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_handler),
        retries=1,
    )
    plan_f = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset({"funding"}), min_resolution="bar"
    )
    # 1. Cold fetch day 1 (24h) -> persisted atomically
    b1 = ox.load_backtest(plan_f, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert b1 is not None and len(b1.bars["BTC"]["1h"]) == 24
    assert len(req_ranges) == 1

    # 2. Repeat backtest -> 100% cache hit, ZERO HTTP calls (works even without API key!)
    ox_hit = OxArchive(
        api_key=None,
        cache_dir=tmp_path,
        transport=httpx.MockTransport(lambda _r: pytest.fail("should be 100% cache hit")),
    )
    b2 = ox_hit.load_backtest(plan_f, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert b2 is not None and b2.bars["BTC"]["1h"].equals(b1.bars["BTC"]["1h"])

    # 3. Extend end date by 1 day -> incremental tail fetch ONLY day 2!
    b3 = ox.load_backtest(plan_f, timeframe="1h", start="2026-08-01", end="2026-08-02")
    assert b3 is not None and len(b3.bars["BTC"]["1h"]) == 48
    assert len(req_ranges) == 2
    assert req_ranges[1][0] == T0_MS + 24 * HOUR_MS  # strictly day 2 start!

    # 4. Request new stream ('oi') on day 1 -> merges without wiping cached 'funding' column!
    plan_oi = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset({"oi"}), min_resolution="bar"
    )
    b4 = ox.load_backtest(plan_oi, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert b4 is not None and b4.bars["BTC"]["1h"]["oi"][0] == pytest.approx(777.0)
    cached_full = read_symbol_bar_cache(tmp_path, "BTC", interval="1h")
    assert cached_full is not None
    assert {"funding", "oi"} <= set(cached_full.columns)
    assert cached_full["funding"][0] == pytest.approx(0.0002)
    assert cached_full["oi"][0] == pytest.approx(777.0)
    assert len(cached_full) == 48

    # 5. Atomic parquet helper & merge_cached_bars sanity
    p = tmp_path / "atomic_test.parquet"
    atomic_write_parquet(p, cached_full.head(2))
    assert pl.read_parquet(p).height == 2
    assert not list(tmp_path.glob("*.tmp.*"))
    merged = merge_cached_bars(cached_full.head(2), cached_full.head(3))
    assert merged.height == 3


def test_persistent_cache_regression_empty_tail_disjoint_windows_and_per_stream_coverage(
    tmp_path: Path,
) -> None:
    """Regression tests for empty REST tail, disjoint cached windows, and per-stream coverage."""
    day1_ms = T0_MS
    day2_ms = T0_MS + 24 * HOUR_MS
    day3_ms = T0_MS + 48 * HOUR_MS
    seen: list[tuple[str, int, int]] = []

    def _make_rows(start_ms: int, end_ms: int, *, field: str, val: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cur = (start_ms // HOUR_MS) * HOUR_MS
        while cur <= end_ms:
            if field == "candle":
                rows.append(
                    {
                        "timestamp": cur,
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 10.0,
                    }
                )
            else:
                rows.append({"timestamp": cur, field: val})
            cur += HOUR_MS
        return rows

    # 1. Partial tail fetch returning empty REST (delisted after Day 1) preserves cached Day 1 bars!
    def _delisted_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        s_ms, e_ms = int(request.url.params["start"]), int(request.url.params["end"])
        seen.append((path, s_ms, e_ms))
        if "/candles/" in path:
            capped_end = min(e_ms, day2_ms - 1)
            if s_ms > capped_end:
                return httpx.Response(200, json={"data": []})
            return httpx.Response(
                200, json={"data": _make_rows(s_ms, capped_end, field="candle", val=0.0)}
            )
        return httpx.Response(200, json={"data": []})

    ox_delisted = OxArchive(
        api_key="k",
        cache_dir=tmp_path / "c1",
        transport=httpx.MockTransport(_delisted_handler),
        retries=1,
    )
    plan_ohlcv = SimpleNamespace(
        traded_symbols=("OLD",), required_streams=frozenset(), min_resolution="bar"
    )
    b_d1 = ox_delisted.load_backtest(
        plan_ohlcv, timeframe="1h", start="2026-08-01", end="2026-08-01"
    )
    assert b_d1 is not None and len(b_d1.bars["OLD"]["1h"]) == 24
    # Extend to Day 2 where REST returns empty -> must STILL return cached Day 1 bars!
    b_d12 = ox_delisted.load_backtest(
        plan_ohlcv, timeframe="1h", start="2026-08-01", end="2026-08-02"
    )
    assert b_d12 is not None and len(b_d12.bars["OLD"]["1h"]) == 24

    # 2. Disjoint cached windows (Day 1 + Day 3) MUST fetch interior gap Day 2 & full Day 1..Day 3!
    seen.clear()

    def _full_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        s_ms, e_ms = int(request.url.params["start"]), int(request.url.params["end"])
        seen.append((path, s_ms, e_ms))
        if "/candles/" in path:
            return httpx.Response(
                200, json={"data": _make_rows(s_ms, e_ms, field="candle", val=0.0)}
            )
        if "/funding/" in path:
            return httpx.Response(
                200, json={"data": _make_rows(s_ms, e_ms, field="funding_rate", val=0.0001)}
            )
        if "/openinterest/" in path:
            return httpx.Response(
                200, json={"data": _make_rows(s_ms, e_ms, field="open_interest", val=555.0)}
            )
        return httpx.Response(200, json={"data": []})

    ox_gap = OxArchive(
        api_key="k",
        cache_dir=tmp_path / "c2",
        transport=httpx.MockTransport(_full_handler),
        retries=1,
    )
    plan_btc = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset(), min_resolution="bar"
    )
    assert ox_gap.load_backtest(plan_btc, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert ox_gap.load_backtest(plan_btc, timeframe="1h", start="2026-08-03", end="2026-08-03")
    seen.clear()
    # Day 2 is strictly between cached Day 1 and Day 3 -> MUST fetch Day 2, not return empty!
    b_d2 = ox_gap.load_backtest(plan_btc, timeframe="1h", start="2026-08-02", end="2026-08-02")
    assert b_d2 is not None and len(b_d2.bars["BTC"]["1h"]) == 24
    assert len(seen) == 1 and seen[0][1] == day2_ms and seen[0][2] == day3_ms - 1
    # Now Day 1..Day 3 are contiguous -> 100% cache hit with ZERO HTTP calls!
    seen.clear()
    b_all = ox_gap.load_backtest(plan_btc, timeframe="1h", start="2026-08-01", end="2026-08-03")
    assert b_all is not None and len(b_all.bars["BTC"]["1h"]) == 72 and seen == []

    # 3. Per-stream coverage: Day 1 caches {funding, oi}, Day 2 tail-fetches {funding},
    #    then Day 2 requesting {oi} MUST fetch OI instead of serving NaN-padded tail!
    seen.clear()
    ox_stream = OxArchive(
        api_key="k",
        cache_dir=tmp_path / "c3",
        transport=httpx.MockTransport(_full_handler),
        retries=1,
    )
    plan_fo = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"funding", "oi"}), min_resolution="bar"
    )
    plan_f = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"funding"}), min_resolution="bar"
    )
    plan_o = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"oi"}), min_resolution="bar"
    )
    b1 = ox_stream.load_backtest(plan_fo, timeframe="1h", start="2026-08-01", end="2026-08-01")
    assert b1 is not None and b1.bars["ETH"]["1h"]["oi"][0] == pytest.approx(555.0)
    # Tail-fetch Day 2 with funding only (Day 2 oi is NaN in merged Parquet)
    b2 = ox_stream.load_backtest(plan_f, timeframe="1h", start="2026-08-01", end="2026-08-02")
    assert b2 is not None and len(b2.bars["ETH"]["1h"]) == 48
    # Request Day 2 with oi -> MUST miss cache and fetch real finite OI for Day 2!
    seen.clear()
    b3 = ox_stream.load_backtest(plan_o, timeframe="1h", start="2026-08-02", end="2026-08-02")
    assert b3 is not None and len(b3.bars["ETH"]["1h"]) == 24
    assert all(v == pytest.approx(555.0) for v in b3.bars["ETH"]["1h"]["oi"].to_list())
    assert any("/openinterest/" in p for p, _, _ in seen)
    # Repeat Day 1..Day 2 with {funding, oi} -> 100% cache hit, ZERO HTTP calls!
    seen.clear()
    b4 = ox_stream.load_backtest(plan_fo, timeframe="1h", start="2026-08-01", end="2026-08-02")
    assert b4 is not None and len(b4.bars["ETH"]["1h"]) == 48 and seen == []
    assert day1_ms < day2_ms < day3_ms


# ---------------------------------------------------------------------------
# 3. UTC vs NY_TZ Day Bounds in OxArchive.load_backtest()
# ---------------------------------------------------------------------------


def test_load_backtest_utc_for_crypto_vs_ny_tz_for_hip3_and_legacy_nq(tmp_path: Path) -> None:
    seen_bounds: list[tuple[str, int, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if "/candles/" in request.url.path:
            seen_bounds.append(
                (request.url.path, int(request.url.params["start"]), int(request.url.params["end"]))
            )
        return httpx.Response(200, json={"data": []})

    plan = SimpleNamespace(traded_symbols=(), required_streams=frozenset(), min_resolution="bar")
    ox = OxArchive(api_key="test-key", transport=httpx.MockTransport(_handler), retries=1)

    # 24/7 crypto perp -> UTC [2026-08-01 00:00:00Z, 2026-08-01 23:59:59.999Z]
    ox.load_backtest(plan, timeframe="1h", symbols=["BTC"], start="2026-08-01", end="2026-08-01")
    assert len(seen_bounds) == 1
    assert seen_bounds[0][1] == int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    assert seen_bounds[0][2] == int(datetime(2026, 8, 2, 0, 0, tzinfo=UTC).timestamp() * 1000) - 1

    # HIP-3 (":" in sym) -> NY_TZ [2026-08-01 00:00 EDT = 04:00Z, next 00:00 EDT - 1ms]
    seen_bounds.clear()
    ox.load_backtest(
        plan, timeframe="1h", symbols=["xyz:XYZ100"], start="2026-08-01", end="2026-08-01"
    )
    ny_start_ms = int(datetime(2026, 8, 1, tzinfo=NY_TZ).astimezone(UTC).timestamp() * 1000)
    ny_end_ms = int(
        (datetime(2026, 8, 1, tzinfo=NY_TZ) + timedelta(days=1)).astimezone(UTC).timestamp() * 1000
    )
    assert len(seen_bounds) == 1
    assert seen_bounds[0][1] == ny_start_ms
    assert seen_bounds[0][2] == ny_end_ms - 1

    # legacy_nq_dir is not None -> preserves NY_TZ bounds even without ":" in symbol
    seen_bounds.clear()
    ox_legacy = OxArchive(
        api_key="test-key",
        legacy_nq_dir=tmp_path,
        symbols=["XYZ100"],
        transport=httpx.MockTransport(_handler),
        retries=1,
    )
    ox_legacy.load_backtest(
        plan, timeframe="1h", symbols=["XYZ100"], start="2026-08-01", end="2026-08-01"
    )
    assert len(seen_bounds) == 1
    assert seen_bounds[0][1] == ny_start_ms
    assert seen_bounds[0][2] == ny_end_ms - 1


# ---------------------------------------------------------------------------
# 4. Hyperliquid Bulk impactPxs / midPx / impact_spread_bps & LiveAuxPollerProtocol
# ---------------------------------------------------------------------------


def test_hyperliquid_impact_pxs_mid_px_and_spread_bps_parsing() -> None:
    # REST: prefers midPx > markPx > 0.5*(bid+ask)
    c_mid = parse_asset_ctx_entry(
        {
            "openInterest": "1000",
            "markPx": "100.5",
            "oraclePx": "100.0",
            "midPx": "100.0",
            "impactPxs": ["99.9", "100.1"],
        }
    )
    assert c_mid["mid_px"] == pytest.approx(100.0)
    assert c_mid["impact_bid"] == pytest.approx(99.9)
    assert c_mid["impact_ask"] == pytest.approx(100.1)
    assert c_mid["impact_spread_bps"] == pytest.approx(0.2 / 100.0 * 1e4)

    # Mark fallback when midPx absent
    c_mark = parse_asset_ctx_entry({"markPx": "200.0", "impactPxs": ["199.8", "200.2"]})
    assert "mid_px" not in c_mark
    assert c_mark["impact_spread_bps"] == pytest.approx(0.4 / 200.0 * 1e4)

    # 0.5*(bid+ask) fallback when both midPx and markPx absent
    c_half = parse_asset_ctx_entry({"impactPxs": ["99.0", "101.0"]})
    assert c_half["impact_spread_bps"] == pytest.approx(2.0 / 100.0 * 1e4)

    # WS entry supports snake_case + impact_pxs
    ws = parse_all_dex_asset_ctx_entry(
        {"mark_price": "50.5", "mid_price": "50.0", "impact_pxs": ["49.95", "50.05"]}
    )
    assert ws["mid_px"] == pytest.approx(50.0)
    assert ws["impact_bid"] == pytest.approx(49.95)
    assert ws["impact_ask"] == pytest.approx(50.05)
    assert ws["impact_spread_bps"] == pytest.approx(0.1 / 50.0 * 1e4)

    # Malformed / crossed / bool / zero guards
    assert "impact_spread_bps" not in parse_asset_ctx_entry({"impactPxs": ["101.0", "100.0"]})
    assert "impact_spread_bps" not in parse_asset_ctx_entry({"impactPxs": ["0", "100.0"]})
    assert "impact_spread_bps" not in parse_asset_ctx_entry({"impactPxs": "99.0,101.0"})
    assert "impact_spread_bps" not in parse_asset_ctx_entry({"impactPxs": ["100.0"]})
    assert parse_asset_ctx_entry({"midPx": True, "impactPxs": [True, False]}) == {}


def test_hyperliquid_fetch_all_asset_ctxs_and_live_aux_poller_210_coins_in_one_post() -> None:
    coins = [f"COIN{i}" for i in range(210)]
    posts: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posts.append(body)
        if body.get("dex") == "xyz":
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "xyz:XYZ100"}]},
                    [{"midPx": "20000.0", "impactPxs": ["19998.0", "20002.0"]}],
                ],
            )
        universe = [{"name": c} for c in coins] + [{"name": "DELISTED", "isDelisted": True}]
        ctxs = [
            {
                "openInterest": str(1000.0 + i),
                "markPx": "100.5",
                "oraclePx": "100.0",
                "midPx": "100.0",
                "impactPxs": ["99.95", "100.05"],
            }
            for i in range(len(coins))
        ] + [{"midPx": "1.0", "impactPxs": ["0.9", "1.1"]}]
        return httpx.Response(200, json=[{"universe": universe}, ctxs])

    with Hyperliquid(
        hip3=False,
        poll_asset_ctx_secs=15.0,
        transport=httpx.MockTransport(_handler),
        retries=1,
    ) as hl:
        assert isinstance(hl, LiveAuxPollerProtocol)
        assert hl.live_poll_streams() == HYPERLIQUID_LIVE_POLL_STREAMS
        assert HYPERLIQUID_LIVE_POLL_STREAMS <= HYPERLIQUID_LIVE_STREAMS
        assert hl.live_poll_interval_secs(frozenset({"impact_spread_bps"})) == pytest.approx(15.0)

        # 1. fetch_all_asset_ctxs returns all 210 active coins in 1 POST (skips delisted)
        all_ctxs = hl.fetch_all_asset_ctxs()
        assert len(posts) == 1
        assert posts[0] == {"type": "metaAndAssetCtxs"}
        assert len(all_ctxs) == 210
        assert "DELISTED" not in all_ctxs
        assert all_ctxs["COIN0"]["impact_spread_bps"] == pytest.approx(10.0)

        # 2. poll_live_aux polls 210 coins in EXACTLY 1 POST (skipping ^VIX & unrequested fields)
        posts.clear()
        polled = hl.poll_live_aux(
            [*coins, "^VIX"],
            frozenset({"mid_px", "impact_bid", "impact_ask", "impact_spread_bps"}),
            now_ms=T0_MS,
        )
        assert len(posts) == 1
        assert len(polled) == 210
        assert "^VIX" not in polled
        assert set(polled["COIN42"]) == {"mid_px", "impact_bid", "impact_ask", "impact_spread_bps"}
        assert polled["COIN42"]["mid_px"] == pytest.approx(100.0)
        assert polled["COIN42"]["impact_spread_bps"] == pytest.approx(10.0)

        # 3. Disjoint required_streams -> zero HTTP requests
        posts.clear()
        assert hl.poll_live_aux(coins, frozenset({"oi", "funding"})) == {}
        assert posts == []

        # 4. include_hip3=True queries core + xyz dex
        posts.clear()
        both = hl.fetch_all_asset_ctxs(include_hip3=True)
        assert len(posts) == 2
        assert "COIN0" in both and "xyz:XYZ100" in both
        assert both["xyz:XYZ100"]["impact_spread_bps"] == pytest.approx(2.0)

        # 5. Strategy.inspect() accepts impact_spread_bps & mid_px on both Hyperliquid & OxArchive
        strat = (
            nt.Strategy("hl_impact_inspect")
            .use(hl)
            .weights((nt.stream("impact_spread_bps") + nt.stream("mid_px")) * 0.0)
        )
        plan = strat.inspect(timeframe="1h", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
        assert {"impact_spread_bps", "mid_px"} <= plan.required_streams
