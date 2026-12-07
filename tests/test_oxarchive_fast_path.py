"""Tests for OxArchive server-side 1m fast-path endpoints, causal OI spread, and force_cancels."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.adapters.base import resample_enriched_bars
from naughty.adapters.oxarchive import OXARCHIVE_STREAMS, OxArchive, OxArchiveClient
from naughty.expr import StreamField
from naughty.streams import AUX_RESAMPLE_AGG, STANDARD_AUX_STREAMS, force_cancels

if TYPE_CHECKING:
    from pathlib import Path


def test_force_cancels_stream_export_registry_and_resampling() -> None:
    assert "force_cancels" in AUX_RESAMPLE_AGG
    assert AUX_RESAMPLE_AGG["force_cancels"] == "sum"
    assert "force_cancels" in STANDARD_AUX_STREAMS
    assert "force_cancels" in OXARCHIVE_STREAMS
    assert isinstance(nt.force_cancels, StreamField)
    assert nt.force_cancels is force_cancels
    assert nt.force_cancels.name == "force_cancels"
    assert nt.force_cancels.required_streams() == frozenset({"force_cancels"})
    assert nt.stream("force_cancels").structural_eq(nt.force_cancels)

    # Resampling 1m -> 5m sums additive force_cancels counts
    base_ns = int(datetime(2026, 8, 1, 0, 1, tzinfo=UTC).timestamp() * 1_000_000_000)
    df_1m = pl.DataFrame(
        {
            "ts_event": [base_ns + i * 60_000_000_000 for i in range(5)],
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [10.0] * 5,
            "force_cancels": [0.0, 2.0, 5.0, 0.0, 3.0],
        }
    )
    df_5m = resample_enriched_bars(df_1m, "5m")
    assert len(df_5m) == 1
    assert df_5m["force_cancels"][0] == pytest.approx(10.0)


def test_oxarchive_fast_1m_rest_methods_paths_params_and_pagination() -> None:
    seen: list[tuple[str, dict[str, str]]] = []
    t0_ms = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    calls: dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        seen.append((path, params))
        calls[path] = calls.get(path, 0) + 1
        if path.endswith("/candles/BTC") and calls[path] == 1:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms,
                            "open": "100",
                            "high": "102",
                            "low": "99",
                            "close": "101",
                            "volume": "50",
                        }
                    ],
                    "meta": {"next_cursor": "p2", "has_more": True},
                },
            )
        if path.endswith("/candles/BTC") and calls[path] == 2:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 60_000,
                            "open": "101",
                            "high": "103",
                            "low": "100",
                            "close": "102",
                            "volume": "60",
                        }
                    ],
                    "meta": {"has_more": False},
                },
            )
        return httpx.Response(200, json={"data": [{"timestamp": t0_ms}]})

    with OxArchiveClient(api_key="k", transport=httpx.MockTransport(_handler)) as client:
        candles = client.fetch_candles_1m("BTC", t0_ms, t0_ms + 120_000)
        assert len(candles) == 2

        liq = client.fetch_liquidation_volume_1m("BTC", t0_ms, t0_ms + 120_000)
        assert len(liq) == 1

        flow = client.fetch_order_flow_1m("xyz:XYZ100", t0_ms, t0_ms + 120_000)
        assert len(flow) == 1

        f1h = client.fetch_funding_1h("BTC", t0_ms, t0_ms + 3_600_000)
        assert len(f1h) == 1

    paths_params = {(p, prm.get("interval"), prm.get("limit")) for p, prm in seen}
    assert ("/v1/hyperliquid/candles/BTC", "1m", "1000") in paths_params
    assert ("/v1/hyperliquid/liquidations/BTC/volume", "1m", "1000") in paths_params
    assert ("/v1/hyperliquid/hip3/orders/xyz:XYZ100/flow", "1m", "1000") in paths_params
    assert ("/v1/hyperliquid/funding/BTC", "1h", "1000") in paths_params


def test_oxarchive_fetch_enriched_window_fast_1m_path_skips_orderbook_and_trades() -> None:
    t0_ms = int(datetime(2026, 8, 1, 1, 0, tzinfo=UTC).timestamp() * 1000)
    requested_paths: list[tuple[str, dict[str, str]]] = []

    def _fast_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        requested_paths.append((path, params))

        # Fast-path must NEVER touch raw orderbook, raw trades, or raw tick liquidations!
        assert "/orderbook/" not in path
        assert "/trades/" not in path

        if "/candles/" in path:
            assert params.get("interval") == "1m"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms,
                            "open": 100.0,
                            "high": 102.0,
                            "low": 99.5,
                            "close": 101.0,
                            "volume": 25.0,
                        },
                        {
                            "timestamp": t0_ms + 60_000,
                            "open": 101.0,
                            "high": 104.0,
                            "low": 100.5,
                            "close": 103.0,
                            "volume": 40.0,
                        },
                        {
                            "timestamp": t0_ms + 120_000,
                            "open": 103.0,
                            "high": 105.0,
                            "low": 102.0,
                            "close": 104.0,
                            "volume": 15.0,
                        },
                    ]
                },
            )
        if "/liquidations/" in path:
            assert path.endswith("/volume")
            assert params.get("interval") == "1m"
            return httpx.Response(
                200,
                json={
                    "data": [
                        # Bar 0 uses live 0xArchive field names: short_usd / long_usd
                        {"timestamp": t0_ms, "short_usd": 12_500.0, "long_usd": 45_000.0},
                        # Bar 2 uses alternate field names: short_liq_usd / long_liq_usd
                        {
                            "timestamp": t0_ms + 120_000,
                            "short_liq_usd": 0.0,
                            "long_liq_usd": 8_000.0,
                        },
                        # Bar 1 intentionally omitted (inactive minute -> must be 0.0, not NaN!)
                    ]
                },
            )
        if "/orders/" in path:
            assert path.endswith("/flow")
            assert params.get("interval") == "1m"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": t0_ms, "orders_force_canceled": 7},
                        {"timestamp": t0_ms + 60_000, "orders_force_canceled": 0},
                        {"timestamp": t0_ms + 120_000, "orders_force_canceled": 14},
                    ]
                },
            )
        if "/openinterest/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 59_000,
                            "open_interest": "1000.0",
                            "mark_price": "101.2",
                            "oracle_price": "101.0",
                            "impact_bid_price": "100.8",
                            "impact_ask_price": "101.3",
                        },
                        # +1ms past bar 0 close -> must NOT leak into bar 0!
                        {
                            "timestamp": t0_ms + 60_001,
                            "open_interest": "1050.0",
                            "mark_price": "103.2",
                            "oracle_price": "103.0",
                            "impact_bid_price": "102.5",
                            "impact_ask_price": "103.5",
                        },
                        # Invalid / zero impact bid on bar 2 -> NaN spread on bar 2
                        {
                            "timestamp": t0_ms + 179_000,
                            "open_interest": "1100.0",
                            "mark_price": "104.2",
                            "oracle_price": "104.0",
                            "impact_bid_price": "0.0",
                            "impact_ask_price": "104.5",
                        },
                    ]
                },
            )
        if "/funding/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms,
                            "funding_rate": "0.00015",
                            "premium": "0.0002",
                        }
                    ]
                },
            )
        return httpx.Response(404, text=f"unexpected path {path}")

    streams_fast = frozenset(
        {
            "oi",
            "mark_px",
            "oracle_px",
            "spread",
            "funding",
            "premium",
            "liq_buy_usd",
            "liq_sell_usd",
            "force_cancels",
        }
    )
    with OxArchiveClient(
        api_key="test-key", transport=httpx.MockTransport(_fast_handler)
    ) as client:
        df = client.fetch_enriched_window(
            "BTC",
            t0_ms,
            t0_ms + 180_000,
            required_streams=streams_fast,
        )

    assert len(df) == 3
    assert df["ts_event"].to_list() == [
        (t0_ms + 60_000) * 1_000_000,
        (t0_ms + 120_000) * 1_000_000,
        (t0_ms + 180_000) * 1_000_000,
    ]
    assert df["open"].to_list() == pytest.approx([100.0, 101.0, 103.0])
    assert df["high"].to_list() == pytest.approx([102.0, 104.0, 105.0])
    assert df["low"].to_list() == pytest.approx([99.5, 100.5, 102.0])
    assert df["close"].to_list() == pytest.approx([101.0, 103.0, 104.0])
    assert df["volume"].to_list() == pytest.approx([25.0, 40.0, 15.0])

    # Causal impact BBO spread (bar 0 = 0.5, bar 1 = 1.0, bar 2 = NaN due to 0 impact bid)
    assert df["spread"][0] == pytest.approx(0.5)
    assert df["spread"][1] == pytest.approx(1.0)
    assert np.isnan(df["spread"][2])

    # Causality check: bar 0 OI must be 1000.0 (not 1050.0 from +1ms after close)
    assert df["oi"].to_list() == pytest.approx([1000.0, 1050.0, 1100.0])
    assert df["funding"].to_list() == pytest.approx([0.00015, 0.00015, 0.00015])
    assert df["liq_buy_usd"].to_list() == pytest.approx([12_500.0, 0.0, 0.0])
    assert df["liq_sell_usd"].to_list() == pytest.approx([45_000.0, 0.0, 8_000.0])
    assert df["force_cancels"].to_list() == pytest.approx([7.0, 0.0, 14.0])

    # L1/tick-only columns are not fabricated on the fast path
    for col in ("bid_sz", "ask_sz", "l1_depth_usd", "buy_vol", "sell_vol"):
        assert col not in df.columns


def test_oxarchive_fast_1m_ohlcv_only_and_buy_sell_usd_aliases() -> None:
    t0_ms = int(datetime(2026, 8, 1, 2, 0, tzinfo=UTC).timestamp() * 1000)
    seen_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if "/candles/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms,
                            "open": 50.0,
                            "high": 51.0,
                            "low": 49.0,
                            "close": 50.5,
                            "volume": 10.0,
                        }
                    ]
                },
            )
        if "/liquidations/" in request.url.path and request.url.path.endswith("/volume"):
            return httpx.Response(
                200,
                json={"data": [{"timestamp": t0_ms, "buy_usd": 3_000.0, "sell_usd": 9_000.0}]},
            )
        return httpx.Response(404)

    with OxArchiveClient(api_key="k", transport=httpx.MockTransport(_handler)) as client:
        # OHLCV only -> hits ONLY /candles/!
        df_ohlcv = client.fetch_enriched_window(
            "ETH", t0_ms, t0_ms + 60_000, required_streams=frozenset()
        )
        assert len(df_ohlcv) == 1
        assert seen_paths == ["/v1/hyperliquid/candles/ETH"]

        seen_paths.clear()
        df_liq = client.fetch_enriched_window(
            "ETH", t0_ms, t0_ms + 60_000, required_streams=frozenset({"liq_buy_usd"})
        )
        assert df_liq["liq_buy_usd"].to_list() == pytest.approx([3_000.0])
        assert df_liq["liq_sell_usd"].to_list() == pytest.approx([9_000.0])
        assert seen_paths == [
            "/v1/hyperliquid/candles/ETH",
            "/v1/hyperliquid/liquidations/ETH/volume",
        ]


def test_oxarchive_raw_path_preserved_when_l1_or_taker_split_requested_with_force_cancels() -> None:
    t0_ms = int(datetime(2026, 8, 1, 3, 0, tzinfo=UTC).timestamp() * 1000)
    seen_paths: list[str] = []

    def _raw_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen_paths.append(path)
        assert "/candles/" not in path
        if "/orderbook/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 59_000,
                            "bids": [{"px": 100.0, "sz": 5.0}],
                            "asks": [{"px": 101.0, "sz": 7.0}],
                        }
                    ]
                },
            )
        if "/trades/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 15_000,
                            "crossed": True,
                            "trade_id": 1,
                            "order_id": 10,
                            "side": "B",
                            "price": 100.5,
                            "size": 3.0,
                        }
                    ]
                },
            )
        if "/orders/" in path and path.endswith("/flow"):
            return httpx.Response(
                200,
                json={"data": [{"timestamp": t0_ms, "orders_force_canceled": 11}]},
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(api_key="k", transport=httpx.MockTransport(_raw_handler)) as client:
        df = client.fetch_enriched_window(
            "BTC",
            t0_ms,
            t0_ms + 60_000,
            required_streams=frozenset({"bid_sz", "buy_vol", "force_cancels"}),
        )
    assert len(df) == 1
    assert df["bid_sz"][0] == pytest.approx(5.0)
    assert df["buy_vol"][0] == pytest.approx(3.0)
    assert df["force_cancels"][0] == pytest.approx(11.0)
    assert any("/orderbook/" in p for p in seen_paths)
    assert any("/trades/" in p for p in seen_paths)
    assert any(p.endswith("/orders/BTC/flow") for p in seen_paths)


def test_oxarchive_local_cache_loads_orders_force_canceled_and_resamples(tmp_path: Path) -> None:
    base_ms = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    bars_dir = tmp_path / "bars_1m"
    deriv_dir = tmp_path / "deriv"
    bars_dir.mkdir()
    deriv_dir.mkdir()

    ts_ms = [base_ms + (i + 1) * 60_000 for i in range(6)]
    pl.DataFrame(
        {
            "ts_close_ms": ts_ms,
            "open": [100.0] * 6,
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.5] * 6,
            "volume": [10.0] * 6,
        }
    ).write_parquet(bars_dir / "BTC_20260801.parquet")
    pl.DataFrame(
        {
            "close_ms": ts_ms,
            "orders_force_canceled": [1, 2, 3, 4, 5, 6],
        }
    ).write_parquet(deriv_dir / "deriv_BTC_20260801.parquet")

    ox = OxArchive(cache_dir=tmp_path)
    plan = SimpleNamespace(
        traded_symbols=("BTC",),
        required_streams=frozenset({"force_cancels"}),
        min_resolution="bar",
    )
    bundle = ox.load_backtest(plan, timeframe="3m", symbols=["BTC"])
    assert bundle is not None
    df_3m = bundle.bars["BTC"]["3m"]
    assert len(df_3m) == 2
    assert df_3m["force_cancels"].to_list() == pytest.approx([6.0, 15.0])


def test_oxarchive_fast_path_e2e_backtest_with_force_cancels_and_hourly_funding() -> None:
    """End-to-end nt.run with OxArchive fast-path on 1m bars: force_cancels + 1x/h funding."""
    # 2026-08-01 in America/New_York starts at 04:00 UTC -> return 3h (180 1m bars)
    # starting at 04:00 UTC so bar closes are 04:01 .. 07:00 UTC (3 exact :00 boundaries).
    t0_ms = int(datetime(2026, 8, 1, 4, 0, tzinfo=UTC).timestamp() * 1000)
    n_bars = 180

    def _e2e_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert "/orderbook/" not in path
        assert "/trades/" not in path
        if "/candles/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + i * 60_000,
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": 100.0,
                            "volume": 10.0,
                        }
                        for i in range(n_bars)
                    ]
                },
            )
        if "/orders/" in path and path.endswith("/flow"):
            # Spike of force cancels on bar 29 (ts_event = 04:30:00 UTC -> off-hour!)
            return httpx.Response(
                200,
                json={"data": [{"timestamp": t0_ms + 29 * 60_000, "orders_force_canceled": 25}]},
            )
        if "/funding/" in path:
            return httpx.Response(
                200,
                json={"data": [{"timestamp": t0_ms, "funding_rate": 0.01, "premium": 0.001}]},
            )
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(
        api_key="test-key",
        transport=httpx.MockTransport(_e2e_handler),
        sleeper=lambda _: None,
    )
    # Enter long at 04:30 UTC using BOTH nt.force_cancels AND continuous nt.funding guard!
    strat = (
        nt.Strategy("cascade_fast_1m")
        .use(ox)
        .long(enter=nt.all_of(nt.force_cancels >= 20.0, nt.funding >= 0.005))
        .size(qty=1.0)
        .watch(fr=nt.funding, fc=nt.force_cancels)
    )
    res = nt.run(
        strat,
        timeframe="1m",
        symbol="BTC",
        start="2026-08-01",
        end="2026-08-01",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=nt.Fees(0.0, 0.0),
        settle_funding=True,
    )
    # Entered at 04:30 UTC (bar 29), held across 05:00, 06:00, 07:00 UTC -> 3 hourly settlements!
    # Cashflow = 3 * (-1.0 * 100.0 * 0.01) = -3.0 (NOT -150.0!)
    assert res.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)
    assert res.final_equity == pytest.approx(997.0, abs=1e-6)
    # Continuous nt.funding remained visible on :30 bar in watched telemetry
    watched = res.watched()
    assert watched["fr"][29] == pytest.approx(0.01)
    assert watched["fc"][29] == pytest.approx(25.0)
