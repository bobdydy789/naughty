"""Tests for OxArchive server-side 1m fast-path endpoints, causal OI spread, and force_cancels."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.adapters import AdapterRequestError
from naughty.adapters.base import resample_enriched_bars
from naughty.adapters.oxarchive import OXARCHIVE_STREAMS, OxArchive, OxArchiveClient
from naughty.expr import StreamField
from naughty.streams import AUX_RESAMPLE_AGG, STANDARD_AUX_STREAMS, force_cancels

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

T0_MS = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)


def _candle(
    ts: Any,
    o: Any = 100.0,
    h: Any = 101.0,
    low: Any = 99.0,
    c: Any = 100.0,
    v: Any = 10.0,
    **extra: Any,
) -> dict[str, Any]:
    return {"timestamp": ts, "open": o, "high": h, "low": low, "close": c, "volume": v, **extra}


def _client(
    handler: Callable[[httpx.Request], httpx.Response], *, retries: int = 5
) -> OxArchiveClient:
    return OxArchiveClient(api_key="k", retries=retries, transport=httpx.MockTransport(handler))


def _route_handler(
    routes: Mapping[str, list[dict[str, Any]]],
    *,
    forbid_raw: bool = False,
    forbid_candles: bool = False,
    check_1m: bool = False,
    default_status: int = 200,
    seen: list[tuple[str, dict[str, str]]] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        if seen is not None:
            seen.append((path, params))
        if forbid_raw:
            assert "/orderbook/" not in path and "/trades/" not in path
        if forbid_candles:
            assert "/candles/" not in path
        if check_1m and ("/candles/" in path or "/liquidations/" in path or "/orders/" in path):
            assert params.get("interval") == "1m"
            if "/liquidations/" in path:
                assert path.endswith("/volume")
            if "/orders/" in path:
                assert path.endswith("/flow")
        for token, rows in routes.items():
            if token in path:
                return httpx.Response(200, json={"data": rows})
        if default_status != 200:
            return httpx.Response(default_status, text=f"unexpected path {path}")
        return httpx.Response(200, json={"data": []})

    return _handler


def _write_bars(path: Path, ts_ms: list[int], closes: list[float], **extra: Any) -> None:
    pl.DataFrame(
        {
            "ts_close_ms": ts_ms,
            "open": [c - 0.5 for c in closes],
            "high": [c + 0.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [10.0] * len(ts_ms),
            **extra,
        }
    ).write_parquet(path)


def test_force_cancels_stream_export_registry_and_resampling() -> None:
    assert AUX_RESAMPLE_AGG.get("force_cancels") == "sum"
    assert "force_cancels" in STANDARD_AUX_STREAMS and "force_cancels" in OXARCHIVE_STREAMS
    assert isinstance(nt.force_cancels, StreamField) and nt.force_cancels is force_cancels
    assert nt.force_cancels.name == "force_cancels"
    assert nt.force_cancels.required_streams() == frozenset({"force_cancels"})
    assert nt.stream("force_cancels").structural_eq(nt.force_cancels)

    base_ns = (T0_MS + 60_000) * 1_000_000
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
    assert len(df_5m) == 1 and df_5m["force_cancels"][0] == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("method_name", "symbol", "span_ms", "expected_path", "expected_interval", "expected_len"),
    [
        ("fetch_candles_1m", "BTC", 120_000, "/v1/hyperliquid/candles/BTC", "1m", 2),
        (
            "fetch_liquidation_volume_1m",
            "BTC",
            120_000,
            "/v1/hyperliquid/liquidations/BTC/volume",
            "1m",
            1,
        ),
        (
            "fetch_order_flow_1m",
            "xyz:XYZ100",
            120_000,
            "/v1/hyperliquid/hip3/orders/xyz:XYZ100/flow",
            "1m",
            1,
        ),
        ("fetch_funding_1h", "BTC", 3_600_000, "/v1/hyperliquid/funding/BTC", "1h", 1),
    ],
)
def test_oxarchive_fast_1m_rest_methods_paths_params_and_pagination(
    method_name: str,
    symbol: str,
    span_ms: int,
    expected_path: str,
    expected_interval: str,
    expected_len: int,
) -> None:
    seen: list[tuple[str, dict[str, str]]] = []
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        calls += 1
        if path.endswith("/candles/BTC"):
            ts = T0_MS if calls == 1 else T0_MS + 60_000
            meta = {"next_cursor": "p2", "has_more": True} if calls == 1 else {"has_more": False}
            return httpx.Response(
                200, json={"data": [_candle(ts, "100", "102", "99", "101", "50")], "meta": meta}
            )
        return httpx.Response(200, json={"data": [{"timestamp": T0_MS}]})

    with _client(_handler) as client:
        rows = getattr(client, method_name)(symbol, T0_MS, T0_MS + span_ms)
    assert len(rows) == expected_len
    assert (expected_path, expected_interval, "1000") in {
        (p, prm.get("interval"), prm.get("limit")) for p, prm in seen
    }


def test_oxarchive_fetch_enriched_window_fast_1m_path_skips_orderbook_and_trades() -> None:
    t0 = T0_MS + 3_600_000
    routes = {
        "/candles/": [
            _candle(t0, 100.0, 102.0, 99.5, 101.0, 25.0),
            _candle(t0 + 60_000, 101.0, 104.0, 100.5, 103.0, 40.0),
            _candle(t0 + 120_000, 103.0, 105.0, 102.0, 104.0, 15.0),
        ],
        "/volume": [
            {"timestamp": t0, "short_usd": 12_500.0, "long_usd": 45_000.0},
            {"timestamp": t0 + 120_000, "short_liq_usd": 0.0, "long_liq_usd": 8_000.0},
        ],
        "/flow": [
            {"timestamp": t0 + i * 60_000, "orders_force_canceled": fc}
            for i, fc in enumerate((7, 0, 14))
        ],
        "/openinterest/": [
            {
                "timestamp": t0 + 59_000,
                "open_interest": "1000.0",
                "mark_price": "101.2",
                "oracle_price": "101.0",
                "impact_bid_price": "100.8",
                "impact_ask_price": "101.3",
            },
            # +1ms past bar 0 close -> must NOT leak into bar 0
            {
                "timestamp": t0 + 60_001,
                "open_interest": "1050.0",
                "mark_price": "103.2",
                "oracle_price": "103.0",
                "impact_bid_price": "102.5",
                "impact_ask_price": "103.5",
            },
            # Zero impact bid on bar 2 -> NaN spread on bar 2
            {
                "timestamp": t0 + 179_000,
                "open_interest": "1100.0",
                "mark_price": "104.2",
                "oracle_price": "104.0",
                "impact_bid_price": "0.0",
                "impact_ask_price": "104.5",
            },
        ],
        "/funding/": [{"timestamp": t0, "funding_rate": "0.00015", "premium": "0.0002"}],
    }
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
    handler = _route_handler(routes, forbid_raw=True, check_1m=True, default_status=404)
    with _client(handler) as client:
        df = client.fetch_enriched_window("BTC", t0, t0 + 180_000, required_streams=streams_fast)

    assert len(df) == 3
    assert df["ts_event"].to_list() == [(t0 + (i + 1) * 60_000) * 1_000_000 for i in range(3)]
    assert df["open"].to_list() == pytest.approx([100.0, 101.0, 103.0])
    assert df["high"].to_list() == pytest.approx([102.0, 104.0, 105.0])
    assert df["low"].to_list() == pytest.approx([99.5, 100.5, 102.0])
    assert df["close"].to_list() == pytest.approx([101.0, 103.0, 104.0])
    assert df["volume"].to_list() == pytest.approx([25.0, 40.0, 15.0])
    assert df["spread"][0] == pytest.approx(0.5) and df["spread"][1] == pytest.approx(1.0)
    assert np.isnan(df["spread"][2])
    assert df["oi"].to_list() == pytest.approx([1000.0, 1050.0, 1100.0])
    assert df["funding"].to_list() == pytest.approx([0.00015, 0.00015, 0.00015])
    assert df["liq_buy_usd"].to_list() == pytest.approx([12_500.0, 0.0, 0.0])
    assert df["liq_sell_usd"].to_list() == pytest.approx([45_000.0, 0.0, 8_000.0])
    assert df["force_cancels"].to_list() == pytest.approx([7.0, 0.0, 14.0])
    assert not ({"bid_sz", "ask_sz", "l1_depth_usd", "buy_vol", "sell_vol"} & set(df.columns))


@pytest.mark.parametrize(
    ("symbol", "req_streams", "expect_candles", "expected_cols", "expected_paths"),
    [
        ("ETH", frozenset(), True, {"close": 50.5}, ["/v1/hyperliquid/candles/ETH"]),
        (
            "ETH",
            frozenset({"liq_buy_usd"}),
            True,
            {"liq_buy_usd": 3_000.0, "liq_sell_usd": 9_000.0},
            ["/v1/hyperliquid/candles/ETH", "/v1/hyperliquid/liquidations/ETH/volume"],
        ),
        (
            "BTC",
            frozenset({"bid_sz", "buy_vol", "force_cancels"}),
            False,
            {"bid_sz": 5.0, "buy_vol": 3.0, "force_cancels": 11.0},
            [
                "/v1/hyperliquid/orderbook/BTC/history",
                "/v1/hyperliquid/trades/BTC",
                "/v1/hyperliquid/orders/BTC/flow",
            ],
        ),
    ],
)
def test_oxarchive_enriched_window_selective_routing_and_raw_path(
    symbol: str,
    req_streams: frozenset[str],
    expect_candles: bool,
    expected_cols: dict[str, float],
    expected_paths: list[str],
) -> None:
    t0 = T0_MS + 7_200_000
    seen: list[tuple[str, dict[str, str]]] = []
    routes = {
        "/candles/": [_candle(t0, 50.0, 51.0, 49.0, 50.5, 10.0)],
        "/volume": [{"timestamp": t0, "buy_usd": 3_000.0, "sell_usd": 9_000.0}],
        "/orderbook/": [
            {
                "timestamp": t0 + 59_000,
                "bids": [{"px": 100.0, "sz": 5.0}],
                "asks": [{"px": 101.0, "sz": 7.0}],
            }
        ],
        "/trades/": [
            {
                "timestamp": t0 + 15_000,
                "crossed": True,
                "trade_id": 1,
                "order_id": 10,
                "side": "B",
                "price": 100.5,
                "size": 3.0,
            }
        ],
        "/flow": [{"timestamp": t0, "orders_force_canceled": 11}],
    }
    with _client(_route_handler(routes, forbid_candles=not expect_candles, seen=seen)) as client:
        df = client.fetch_enriched_window(symbol, t0, t0 + 60_000, required_streams=req_streams)
    assert len(df) == 1
    for col, val in expected_cols.items():
        assert df[col][0] == pytest.approx(val)
    seen_paths = [p for p, _ in seen]
    assert (
        seen_paths == expected_paths if expect_candles else set(expected_paths) <= set(seen_paths)
    )


def test_oxarchive_local_cache_loads_orders_force_canceled_and_resamples(tmp_path: Path) -> None:
    bars_dir, deriv_dir = tmp_path / "bars_1m", tmp_path / "deriv"
    bars_dir.mkdir()
    deriv_dir.mkdir()
    ts_ms = [T0_MS + (i + 1) * 60_000 for i in range(6)]
    _write_bars(bars_dir / "BTC_20260801.parquet", ts_ms, [100.5] * 6)
    pl.DataFrame({"close_ms": ts_ms, "orders_force_canceled": [1, 2, 3, 4, 5, 6]}).write_parquet(
        deriv_dir / "deriv_BTC_20260801.parquet"
    )

    plan = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset({"force_cancels"}), min_resolution="bar"
    )
    bundle = OxArchive(cache_dir=tmp_path).load_backtest(plan, timeframe="3m", symbols=["BTC"])
    assert bundle is not None
    assert bundle.bars["BTC"]["3m"]["force_cancels"].to_list() == pytest.approx([6.0, 15.0])


def test_oxarchive_single_file_enriched_cache_collision_safety_and_dedup(tmp_path: Path) -> None:
    flat_cache = tmp_path / "flat_cache"
    flat_cache.mkdir()
    ts_day1 = [T0_MS + (i + 1) * 60_000 for i in range(3)]
    ts_day2 = [T0_MS + (i + 3) * 60_000 for i in range(3)]  # overlaps minute 3 with day 1
    _write_bars(
        flat_cache / "BTC_20260801.parquet",
        ts_day1,
        [100.0, 101.0, 102.0],
        orders_force_canceled=[2, 4, 6],
        open_interest=[500.0, 510.0, 520.0],
    )
    _write_bars(
        flat_cache / "BTC_20260802.parquet",
        ts_day2,
        [102.5, 103.5, 104.5],
        force_cancels=[8.0, 10.0, 12.0],
        oi=[525.0, 530.0, 540.0],
    )
    _write_bars(
        flat_cache / "BTC_USDT_20260801.parquet", ts_day1, [9999.0] * 3, force_cancels=[999.0] * 3
    )
    (flat_cache / "BTC_99999999.parquet").write_bytes(b"corrupt-non-date")
    (flat_cache / ".BTC_20260801.parquet.tmp.1").write_bytes(b"atomic-tmp")

    ox = OxArchive(cache_dir=flat_cache)
    plan = SimpleNamespace(
        traded_symbols=("BTC",),
        required_streams=frozenset({"force_cancels", "oi"}),
        min_resolution="bar",
    )
    bundle = ox.load_backtest(plan, timeframe="1m", symbols=["BTC"])
    assert bundle is not None
    df_btc = bundle.bars["BTC"]["1m"]
    assert df_btc["close"].to_list() == pytest.approx([100.0, 101.0, 102.5, 103.5, 104.5])
    assert df_btc["force_cancels"].to_list() == pytest.approx([2.0, 4.0, 8.0, 10.0, 12.0])
    assert df_btc["oi"].to_list() == pytest.approx([500.0, 510.0, 525.0, 530.0, 540.0])

    (flat_cache / "BTC_USDT_20260801.parquet").rename(flat_cache / "XYZ_XYZ100_20260801.parquet")
    assert ox._load_local_1m(symbol="XYZ", required_streams=frozenset({"force_cancels"})) is None


def test_oxarchive_fast_path_e2e_backtest_with_force_cancels_and_hourly_funding() -> None:
    """End-to-end nt.run with OxArchive fast-path on 1m bars: force_cancels + 1x/h funding."""
    t0 = int(datetime(2026, 8, 1, 4, 0, tzinfo=UTC).timestamp() * 1000)
    routes = {
        "/candles/": [_candle(t0 + i * 60_000) for i in range(180)],
        "/flow": [{"timestamp": t0 + 29 * 60_000, "orders_force_canceled": 25}],
        "/funding/": [{"timestamp": t0, "funding_rate": 0.01, "premium": 0.001}],
    }
    ox = OxArchive(
        api_key="test-key",
        transport=httpx.MockTransport(_route_handler(routes, forbid_raw=True)),
        sleeper=lambda _: None,
    )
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
    assert res.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)
    assert res.final_equity == pytest.approx(997.0, abs=1e-6)
    watched = res.watched()
    assert watched["fr"][29] == pytest.approx(0.01) and watched["fc"][29] == pytest.approx(25.0)


def test_oxarchive_fast_1m_short_keys_positivity_filtering_and_dedup() -> None:
    t0 = T0_MS + 18_000_000
    dup1 = {"t": t0 + 60_000, "o": "101.0", "h": "104.0", "l": "100.0", "c": "103.0", "v": "20.0"}
    routes = {
        "/candles/": [
            {"t": t0, "o": 100.0, "h": 101.0, "l": 99.0, "c": 0.0, "v": 10.0},
            {"t": t0, "o": 100.0, "h": 101.0, "l": 99.0, "c": -5.0, "v": 10.0},
            {"t": t0 + 120_000, "o": 0.0, "h": -1.0, "l": 0.0, "c": 105.0, "v": -9.0},
            dup1,
            dup1,
        ],
        "/volume": [
            {"t": t0 + 60_000, "short_usd": 500.0, "long_usd": -25.0},
            {"t": t0 + 60_000, "short_usd": 500.0, "long_usd": -25.0},
            {"t": t0 + 120_000, "short_usd": -10.0, "long_usd": 800.0},
        ],
        "/flow": [
            {"t": t0 + 60_000, "orders_force_canceled": 9},
            {"t": t0 + 60_000, "orders_force_canceled": 9},
            {"t": t0 + 120_000, "orders_force_canceled": -4},
        ],
        "/openinterest/": [
            {"t": t0 + 60_000, "oi": 200.0, "spread": -1.5},
            {"t": t0 + 150_000, "oi": 210.0, "spread": 0.25},
        ],
    }
    req = frozenset({"oi", "spread", "liq_buy_usd", "liq_sell_usd", "force_cancels"})
    with _client(_route_handler(routes)) as client:
        df = client.fetch_enriched_window("BTC", t0, t0 + 180_000, required_streams=req)

    assert df["ts_event"].to_list() == [(t0 + 120_000) * 1_000_000, (t0 + 180_000) * 1_000_000]
    assert df["close"].to_list() == pytest.approx([103.0, 105.0])
    assert df["open"].to_list() == pytest.approx([101.0, 105.0])
    assert df["high"].to_list() == pytest.approx([104.0, 105.0])
    assert df["low"].to_list() == pytest.approx([100.0, 105.0])
    assert df["volume"].to_list() == pytest.approx([20.0, 0.0])
    assert df["liq_buy_usd"].to_list() == pytest.approx([500.0, 0.0])
    assert df["liq_sell_usd"].to_list() == pytest.approx([0.0, 800.0])
    assert df["force_cancels"].to_list() == pytest.approx([9.0, 0.0])
    assert np.isnan(df["spread"][0]) and df["spread"][1] == pytest.approx(0.25)


def test_oxarchive_half_open_1m_bounds_pagination_termination_and_schema_parity() -> None:
    t0 = T0_MS + 21_600_000
    n_minutes = 1000
    end_ms = t0 + n_minutes * 60_000
    call_counts: dict[str, int] = {}
    seen_ends: dict[str, int] = {}

    def _bound_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        call_counts[path] = call_counts.get(path, 0) + 1
        seen_ends[path] = int(request.url.params["end"])
        rows = (
            [_candle(t0 + i * 60_000, v=1.0) for i in range(n_minutes)]
            if "/candles/" in path
            else []
        )
        return httpx.Response(200, json={"data": rows, "meta": {"has_more": False}})

    streams = frozenset({"oi", "spread", "funding", "liq_buy_usd", "force_cancels"})
    with _client(_bound_handler) as client:
        df_fast = client.fetch_enriched_window("BTC", t0, end_ms, required_streams=streams)

    assert len(df_fast) == n_minutes and call_counts["/v1/hyperliquid/candles/BTC"] == 1
    for p in ("/candles/BTC", "/liquidations/BTC/volume", "/orders/BTC/flow"):
        assert seen_ends[f"/v1/hyperliquid{p}"] == end_ms - 1

    fb_routes = {
        "/orderbook/": [
            {
                "timestamp": t0 + 59_000,
                "bids": [{"px": 100.0, "sz": 2.0}],
                "asks": [{"px": 101.0, "sz": 2.0}],
            }
        ]
    }
    with _client(_route_handler(fb_routes)) as client:
        df_fallback = client.fetch_enriched_window("BTC", t0, t0 + 60_000, required_streams=streams)
        df_empty = client.fetch_enriched_window("BTC", t0, t0, required_streams=streams)

    assert df_fast.schema == df_fallback.schema == df_empty.schema and df_empty.is_empty()

    for bad_resp, match in (
        (httpx.Response(200, json=["not", "a", "dict"]), "JSON object"),
        (httpx.Response(200, text="{not-json"), "malformed JSON"),
    ):
        with (
            _client(lambda _r, r=bad_resp: r, retries=1) as bad_client,
            pytest.raises(AdapterRequestError, match=match),
        ):
            bad_client.get_json("/v1/test")


def test_oxarchive_heterogeneous_extra_json_fields_and_bool_corrupt_cells() -> None:
    """Heterogeneous nested metadata fields must never raise SchemaError or coerce bool to 0/1."""
    t0 = T0_MS + 28_800_000
    routes = {
        "/candles/": [
            {
                "timestamp": True,
                "t": t0,
                "open": {"nested": 1},
                "o": 100.0,
                "high": [1, 2],
                "h": 102.0,
                "low": False,
                "l": 99.0,
                "close": True,
                "c": 101.0,
                "volume": True,
                "x": {"a": 1},
            },
            {
                "t": t0 + 60_000,
                "open": 101.0,
                "high": 104.0,
                "low": 100.5,
                "close": 103.0,
                "volume": 25.0,
                "x": [1, 2],
            },
            {"t": t0 + 120_000, "close": True, "x": "string_meta"},
        ],
        "/volume": [
            {"t": t0, "short_usd": True, "long_usd": {"bad": 1}, "x": {"a": 1}},
            {"t": t0 + 60_000, "short_usd": 400.0, "long_usd": False, "x": [1, 2]},
        ],
        "/flow": [
            {"t": t0, "orders_force_canceled": True, "x": {"k": "v"}},
            {"t": t0 + 60_000, "orders_force_canceled": 12.0, "x": [9, 8]},
        ],
        "/openinterest/": [
            {
                "timestamp": False,
                "t": t0,
                "open_interest": True,
                "impact_bid_price": True,
                "impact_ask_price": 105.0,
                "spread": True,
                "x": {"nested": [1, 2]},
            },
            {
                "timestamp": t0 + 90_000,
                "open_interest": 750.0,
                "impact_bid_price": 102.5,
                "impact_ask_price": 103.0,
                "spread": 0.5,
                "x": [3, 4],
            },
        ],
        "/funding/": [
            {"t": t0, "funding_rate": True, "premium": False, "x": {"m": 1}},
            {"t": t0 + 90_000, "funding_rate": 0.0002, "premium": -0.0001, "x": []},
        ],
    }
    req = frozenset(
        {"oi", "spread", "funding", "premium", "liq_buy_usd", "liq_sell_usd", "force_cancels"}
    )
    with _client(_route_handler(routes)) as client:
        df = client.fetch_enriched_window("BTC", t0, t0 + 180_000, required_streams=req)

    assert len(df) == 2
    assert df["open"].to_list() == pytest.approx([100.0, 101.0])
    assert df["high"].to_list() == pytest.approx([102.0, 104.0])
    assert df["low"].to_list() == pytest.approx([99.0, 100.5])
    assert df["close"].to_list() == pytest.approx([101.0, 103.0])
    assert df["volume"].to_list() == pytest.approx([0.0, 25.0])
    assert df["liq_buy_usd"].to_list() == pytest.approx([0.0, 400.0])
    assert df["liq_sell_usd"].to_list() == pytest.approx([0.0, 0.0])
    assert df["force_cancels"].to_list() == pytest.approx([0.0, 12.0])
    assert np.isnan(df["oi"][0]) and df["oi"][1] == pytest.approx(750.0)
    assert np.isnan(df["spread"][0]) and df["spread"][1] == pytest.approx(0.5)
    assert np.isnan(df["funding"][0]) and df["funding"][1] == pytest.approx(0.0002)
    assert np.isnan(df["premium"][0]) and df["premium"][1] == pytest.approx(-0.0001)
