"""Tests for 0xArchive v2 barbell extensions, book reductions, and LiveAuxPollerProtocol."""

import logging
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty.adapters.base import resample_enriched_bars
from naughty.adapters.oxarchive import (
    BOOK_MAX_STALE_MS,
    OXARCHIVE_ALL_STREAMS,
    OXARCHIVE_EXTENDED_STREAMS,
    OXARCHIVE_LIVE_POLL_STREAMS,
    OXARCHIVE_LIVE_STREAMS,
    OXARCHIVE_STREAMS,
    LiqBookLevel,
    LiqBookSnapshot,
    OxArchive,
    OxArchiveClient,
    TriggerBookLevel,
    TriggerBookSnapshot,
    align_books_causal,
    compute_downstream_fuel,
    compute_trigger_skew,
    parse_liq_book_snapshot,
    parse_trigger_book_snapshot,
)
from naughty.adapters.oxarchive.client import (
    _DEFAULT_RAW_WINDOW_STREAMS,
    parse_oi_current_scalars,
    parse_position_summary_scalars,
    parse_vwap_breadth_scalar,
)
from naughty.streams import (
    AUX_RESAMPLE_AGG,
    AdapterProtocol,
    LiveAuxPollerProtocol,
    WarmupAdapterProtocol,
)

if TYPE_CHECKING:
    from collections.abc import Callable

T0_MS = int(datetime(2026, 9, 15, 12, 0, tzinfo=UTC).timestamp() * 1000)
BAR_15M_MS = 900_000
HOUR_MS = 3_600_000

BARBELL_LAST_STREAMS = frozenset(
    {
        "venue_is_hip3",
        "pos_long_entry",
        "pos_short_entry",
        "pos_long_t10",
        "pos_short_t10",
        "pos_degraded",
        "oi_one_side_usd",
        "mid_px",
        "impact_bid",
        "impact_ask",
        "impact_spread_bps",
        "liq_long_24h_usd",
        "liq_short_24h_usd",
        "vwap_breadth_pct",
        "s2_fuel_up_usd",
        "s2_fuel_dn_usd",
        "s3_trigger_skew_2pct",
    }
)
BARBELL_SUM_STREAMS = frozenset(
    {
        "quote_vol",
        "of_limit_placed",
        "of_canceled",
        "of_filled",
        "of_force_canceled",
        "of_triggered",
        "maj_liq_long_15m_usd",
        "maj_liq_short_15m_usd",
    }
)
ALL_BARBELL_NEW_STREAMS = BARBELL_LAST_STREAMS | BARBELL_SUM_STREAMS


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    api_key: str = "test-0xa-key",
    retries: int = 1,
) -> OxArchiveClient:
    return OxArchiveClient(
        api_key=api_key,
        retries=retries,
        transport=httpx.MockTransport(handler),
        sleeper=lambda _: None,
    )


def _ox(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    api_key: str | None = "test-0xa-key",
    poll_interval_secs: float = 30.0,
    retries: int = 1,
) -> OxArchive:
    return OxArchive(
        api_key=api_key,
        transport=httpx.MockTransport(handler),
        retries=retries,
        sleeper=lambda _: None,
        poll_interval_secs=poll_interval_secs,
    )


def test_barbell_aux_resample_registry_and_protocol_conformance() -> None:
    for name in BARBELL_LAST_STREAMS:
        assert AUX_RESAMPLE_AGG.get(name) == "last", f"expected 'last' for {name}"
    for name in BARBELL_SUM_STREAMS:
        assert AUX_RESAMPLE_AGG.get(name) == "sum", f"expected 'sum' for {name}"

    assert ALL_BARBELL_NEW_STREAMS == OXARCHIVE_EXTENDED_STREAMS
    # Backwards compatibility: legacy constants stay untouched.
    assert not (OXARCHIVE_STREAMS & OXARCHIVE_EXTENDED_STREAMS)
    assert frozenset({"liq_buy_usd", "liq_sell_usd"}) == OXARCHIVE_LIVE_STREAMS
    assert OXARCHIVE_ALL_STREAMS == (OXARCHIVE_STREAMS | OXARCHIVE_EXTENDED_STREAMS)

    ox = OxArchive(api_key="k", poll_interval_secs=45.0)
    assert isinstance(ox, AdapterProtocol)
    assert isinstance(ox, LiveAuxPollerProtocol)
    assert isinstance(ox, WarmupAdapterProtocol)
    assert ox.capabilities().provides_streams == OXARCHIVE_ALL_STREAMS
    assert ox.live_streams() == OXARCHIVE_LIVE_STREAMS
    assert ox.live_poll_streams() == OXARCHIVE_LIVE_POLL_STREAMS
    assert ox.live_poll_interval_secs(frozenset({"pos_long_entry"})) == pytest.approx(45.0)

    for bad_interval in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="poll_interval_secs"):
            OxArchive(api_key="k", poll_interval_secs=bad_interval)  # type: ignore[arg-type]

    # Strategy.inspect() validates a strategy requiring all barbell aux streams cleanly.
    expr = nt.stream("pos_long_entry") + nt.stream("s2_fuel_up_usd") + nt.stream("vwap_breadth_pct")
    strat = nt.Strategy("barbell_inspect").use(ox).weights(expr * 0.0, every="15m")
    plan = strat.inspect(timeframe="15m", instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"})
    assert {"pos_long_entry", "s2_fuel_up_usd", "vwap_breadth_pct"} <= plan.required_streams


def test_barbell_aux_resampling_1m_to_15m() -> None:
    base_ns = (T0_MS + 60_000) * 1_000_000
    df_1m = pl.DataFrame(
        {
            "ts_event": [base_ns + i * 60_000_000_000 for i in range(15)],
            "open": [100.0] * 15,
            "high": [101.0] * 15,
            "low": [99.0] * 15,
            "close": [100.5] * 15,
            "volume": [2.0] * 15,
            "quote_vol": [200.0] * 15,
            "venue_is_hip3": [0.0] * 15,
            "pos_long_entry": [90.0 + i for i in range(15)],
            "of_limit_placed": [10.0] * 15,
            "of_force_canceled": [1.0] * 15,
            "maj_liq_long_15m_usd": [0.0] * 14 + [250_000.0],
            "s2_fuel_up_usd": [1_000.0 * (i + 1) for i in range(15)],
            "s3_trigger_skew_2pct": [-0.5] * 14 + [0.4],
        }
    )
    df_15m = resample_enriched_bars(df_1m, "15m")
    assert len(df_15m) == 1
    assert df_15m["quote_vol"][0] == pytest.approx(3_000.0)
    assert df_15m["of_limit_placed"][0] == pytest.approx(150.0)
    assert df_15m["of_force_canceled"][0] == pytest.approx(15.0)
    assert df_15m["maj_liq_long_15m_usd"][0] == pytest.approx(250_000.0)
    assert df_15m["pos_long_entry"][0] == pytest.approx(104.0)
    assert df_15m["s2_fuel_up_usd"][0] == pytest.approx(15_000.0)
    assert df_15m["s3_trigger_skew_2pct"][0] == pytest.approx(0.4)


def test_book_reduction_parity_with_perp_barbell_math() -> None:
    """Verify exact numerical parity against oxa-sleeves compute_downstream_fuel & trigger skew."""
    liq_book = LiqBookSnapshot(
        snapshot_ts_ms=T0_MS,
        levels=(
            LiqBookLevel(price=98.4, long_notional=999_999.0, short_notional=100.0),  # below -1.5%
            LiqBookLevel(price=98.5, long_notional=10_000.0, short_notional=500.0),  # exact -1.5%
            LiqBookLevel(price=99.5, long_notional=25_000.0, short_notional=300.0),  # inside dn
            LiqBookLevel(price=100.0, long_notional=77_777.0, short_notional=88_888.0),  # == ref
            LiqBookLevel(price=100.8, long_notional=400.0, short_notional=40_000.0),  # inside up
            LiqBookLevel(price=101.49, long_notional=200.0, short_notional=15_000.0),  # in +1.5%
            LiqBookLevel(price=101.6, long_notional=100.0, short_notional=888_888.0),  # above +1.5%
        ),
    )
    trig_book = TriggerBookSnapshot(
        snapshot_ts_ms=T0_MS,
        mid_price=100.2,
        levels=(
            # Below mid: dn stops = max(0, ask - bid) * price_bucket
            TriggerBookLevel(price_bucket=97.9, bid_size=0.0, ask_size=100.0),  # outside -2%
            TriggerBookLevel(price_bucket=98.2, bid_size=1.0, ask_size=6.0),  # in -2%, out -1.5%
            TriggerBookLevel(price_bucket=99.0, bid_size=2.0, ask_size=12.0),  # in -1.5% & -2%
            TriggerBookLevel(price_bucket=99.8, bid_size=10.0, ask_size=5.0),  # net <= 0 -> 0
            # Between ref (100.0) and mid (100.2): excluded from up fuel since lo_trig=max(mid,ref)
            TriggerBookLevel(price_bucket=100.1, bid_size=50.0, ask_size=0.0),
            # Above mid: up stops = max(0, bid - ask) * price_bucket
            TriggerBookLevel(price_bucket=101.0, bid_size=20.0, ask_size=5.0),  # in +1.5% & +2%
            TriggerBookLevel(price_bucket=102.0, bid_size=10.0, ask_size=2.0),  # in +2%, out +1.5%
            TriggerBookLevel(price_bucket=102.5, bid_size=100.0, ask_size=0.0),  # outside +2%
        ),
    )

    # Upward fuel (direction=+1, ref=100.0, upper=101.5, lo_trig=max(100.2, 100.0)=100.2):
    # liq shorts in (100.0, 101.5]: 40_000 + 15_000 = 55_000
    # trigger buy stops in (100.2, 101.5]: (20 - 5) * 101.0 = 1_515
    assert compute_downstream_fuel(liq_book, trig_book, 1, 100.0, 0.015) == pytest.approx(56_515.0)

    # Downward fuel (direction=-1, ref=100.0, lower=98.5, hi_trig=min(100.2, 100.0)=100.0):
    # liq longs in [98.5, 100.0): 10_000 + 25_000 = 35_000
    # trigger sell stops in [98.5, 100.0): (12 - 2) * 99.0 = 990
    assert compute_downstream_fuel(liq_book, trig_book, -1, 100.0, 0.015) == pytest.approx(35_990.0)

    # Invalid ref price -> 0.0
    assert compute_downstream_fuel(liq_book, trig_book, 1, 0.0) == 0.0
    assert compute_downstream_fuel(liq_book, trig_book, -1, float("nan")) == 0.0

    # Trigger skew (+-2% around mid=100.2 -> [98.196, 102.204]):
    # up_stops: (20 - 5) * 101.0 + (10 - 2) * 102.0 = 1515.0 + 816.0 = 2331.0
    # dn_stops: (6 - 1) * 98.2 + (12 - 2) * 99.0 = 491.0 + 990.0 = 1481.0
    expected_skew = (2331.0 - 1481.0) / (2331.0 + 1481.0)
    assert compute_trigger_skew(trig_book, 0.02) == pytest.approx(expected_skew)
    assert compute_trigger_skew(None) == 0.0
    assert compute_trigger_skew(TriggerBookSnapshot(snapshot_ts_ms=T0_MS, mid_price=0.0)) == 0.0


def test_book_snapshot_parsers_and_causal_alignment_staleness() -> None:
    stale_liq = parse_liq_book_snapshot(
        {
            "snapshot_ts_ms": T0_MS - BOOK_MAX_STALE_MS - 1,
            "levels": [{"price": 100.0, "long_notional": 10.0, "short_notional": 20.0}],
        },
        now_ms=T0_MS,
        max_stale_ms=BOOK_MAX_STALE_MS,
    )
    assert stale_liq is None

    fresh_liq = parse_liq_book_snapshot(
        {
            "snapshot_ts_ms": T0_MS - BOOK_MAX_STALE_MS,
            "mid_price": "100.0",
            "levels": [
                {"price": "101.0", "long_notional": -5.0, "short_notional": "12000"},
                {"price": True, "long_notional": 999, "short_notional": 999},
                {"price": 0.0, "long_notional": 999, "short_notional": 999},
            ],
        },
        now_ms=T0_MS,
        max_stale_ms=BOOK_MAX_STALE_MS,
    )
    assert fresh_liq is not None
    assert fresh_liq.mid_price == pytest.approx(100.0)
    assert len(fresh_liq.levels) == 1
    assert fresh_liq.levels[0] == LiqBookLevel(
        price=101.0, long_notional=0.0, short_notional=12_000.0
    )

    # Strict causality: snapshot at bar_close + 1ms must NOT leak into bar 0; stale > 30m dropped.
    bounds = np.array([T0_MS, T0_MS + 60_000, T0_MS + BOOK_MAX_STALE_MS + 120_000], dtype=np.int64)
    prices = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    snaps = [
        LiqBookSnapshot(
            snapshot_ts_ms=T0_MS + 1,
            levels=(LiqBookLevel(price=101.0, long_notional=0.0, short_notional=50_000.0),),
        )
    ]
    trig_snaps = [
        parse_trigger_book_snapshot(
            {
                "snapshot_ts_ms": T0_MS + 1,
                "mid_price": 100.0,
                "levels": [{"price_bucket": 101.0, "bid_size": 10.0, "ask_size": 0.0}],
            }
        )
    ]
    clean_trigs = [s for s in trig_snaps if s is not None]
    f_up, f_dn, skew = align_books_causal(bounds, prices, snaps, clean_trigs)
    assert f_up[0] == 0.0 and skew[0] == 0.0  # +1ms future must not leak into bar 0
    assert f_up[1] == pytest.approx(51_010.0)  # 50_000 + 10 * 101.0
    assert f_dn[1] == 0.0
    assert skew[1] == pytest.approx(1.0)
    assert f_up[2] == 0.0 and skew[2] == 0.0  # stale (> 30m) ignored


def test_client_new_endpoints_core_and_hip3_prefixes_and_parsers() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        if path.endswith("/positions/BTC/summary"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "snapshot_ts_ms": T0_MS,
                        "long_avg_entry_price": "95000.5",
                        "short_avg_entry_price": "94000.0",
                        "long_top10_value_share": 0.35,
                        "short_top10_value_share": 0.28,
                        "quality": "ok",
                    }
                },
            )
        if path.endswith("/positions/xyz:XYZ100/summary"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "snapshot_ts_ms": T0_MS - 3_600_000,
                            "long_avg_entry_price": 20000.0,
                            "short_avg_entry_price": 19900.0,
                            "long_top10_value_share": 0.5,
                            "short_top10_value_share": 0.4,
                            "quality": "ok",
                        },
                        {
                            "snapshot_ts_ms": T0_MS,
                            "long_avg_entry_price": 21000.0,
                            "short_avg_entry_price": 20900.0,
                            "long_top10_value_share": 0.45,
                            "short_top10_value_share": 0.35,
                            "quality": "degraded",
                        },
                    ]
                },
            )
        if path.endswith("/openinterest/BTC/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "open_interest": "200.0",
                        "mark_price": "100.0",
                        "oracle_price": "99.8",
                        "impact_bid_price": "99.9",
                        "impact_ask_price": "100.1",
                    }
                },
            )
        if path.endswith("/breadth/above-vwap/current"):
            return httpx.Response(
                200, json={"data": {"calculated_at_ms": T0_MS, "value_pct": 62.5}}
            )
        if path.endswith("/levels"):
            return httpx.Response(200, json={"data": {"snapshot_ts_ms": T0_MS, "levels": []}})
        if path.endswith("/trigger-levels"):
            return httpx.Response(
                200, json={"data": {"snapshot_ts_ms": T0_MS, "mid_price": 100.0, "levels": []}}
            )
        return httpx.Response(200, json={"data": []})

    with _client(_handler) as client:
        pos_btc = parse_position_summary_scalars(
            client.fetch_positions_summary("BTC"), now_ms=T0_MS
        )
        assert pos_btc == {
            "pos_long_entry": 95000.5,
            "pos_short_entry": 94000.0,
            "pos_long_t10": 0.35,
            "pos_short_t10": 0.28,
            "pos_degraded": 0.0,
        }
        pos_hip3 = parse_position_summary_scalars(
            client.fetch_positions_summary("xyz:XYZ100"), now_ms=T0_MS
        )
        assert pos_hip3 is not None
        assert pos_hip3["pos_long_entry"] == pytest.approx(21000.0)
        assert pos_hip3["pos_degraded"] == pytest.approx(1.0)

        # Fallback oi_one_side_usd = open_interest * 0.5 * mark_price = 200 * 0.5 * 100 = 10_000
        oi_cur = parse_oi_current_scalars(client.fetch_open_interest_current("BTC"))
        assert oi_cur == {
            "mark_px": 100.0,
            "oracle_px": 99.8,
            "mid_px": 100.0,
            "oi_one_side_usd": 10_000.0,
            "impact_bid": 99.9,
            "impact_ask": 100.1,
        }

        breadth_raw = client.fetch_vwap_breadth_current()
        assert parse_vwap_breadth_scalar(breadth_raw, now_ms=T0_MS) == pytest.approx(62.5)
        assert parse_vwap_breadth_scalar(breadth_raw, now_ms=T0_MS + HOUR_MS + 1) is None

        client.fetch_liquidation_levels("BTC", range_pct=6, buckets=24)
        client.fetch_trigger_levels("xyz:XYZ100", range_pct=2, buckets=20)

    paths = [p for p, _ in seen]
    assert "/v1/hyperliquid/positions/BTC/summary" in paths
    assert "/v1/hyperliquid/hip3/positions/xyz:XYZ100/summary" in paths
    assert "/v1/hyperliquid/openinterest/BTC/current" in paths
    assert "/v1/hyperliquid/breadth/above-vwap/current" in paths
    assert "/v1/hyperliquid/liquidations/BTC/levels" in paths
    assert "/v1/hyperliquid/hip3/orders/xyz:XYZ100/trigger-levels" in paths


def test_fetch_enriched_window_barbell_causality_and_no_duplicate_http_calls() -> None:
    t0 = T0_MS
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        if path.endswith("/candles/BTC"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0 + i * 60_000,
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": 100.0,
                            "volume": 10.0,
                            "quote_volume": 1050.0,
                        }
                        for i in range(15)
                    ]
                },
            )
        if path.endswith("/positions/BTC/summary"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "snapshot_ts_ms": t0,
                            "long_avg_entry_price": 95.0,
                            "short_avg_entry_price": 105.0,
                            "long_top10_value_share": 0.4,
                            "short_top10_value_share": 0.3,
                            "quality": "ok",
                        },
                        # +1ms after bar 0 close -> must NOT leak into bar 0 (t0 + 60_000)
                        {
                            "snapshot_ts_ms": t0 + 60_001,
                            "long_avg_entry_price": 99.0,
                            "short_avg_entry_price": 101.0,
                            "long_top10_value_share": 0.5,
                            "short_top10_value_share": 0.2,
                            "quality": "degraded",
                        },
                    ]
                },
            )
        if path.endswith("/openinterest/BTC"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0,
                            "open_interest": 1000.0,
                            "open_interest_one_side_usd": 55_000.0,
                            "mark_price": 100.2,
                            "oracle_price": 100.1,
                            "mid_price": 100.0,
                            "impact_bid_price": 99.9,
                            "impact_ask_price": 100.3,
                        }
                    ]
                },
            )
        if path.endswith("/orders/BTC/flow"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0,
                            "limit_orders_placed": 100,
                            "orders_canceled": 40,
                            "orders_filled": 30,
                            "orders_force_canceled": 5,
                            "orders_triggered": 12,
                        }
                    ]
                },
            )
        if path.endswith("/liquidations/BTC/volume"):
            iv = params.get("interval")
            if iv == "1h":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            # Closed hour [t0 - 2h, t0 - 1h): included
                            {
                                "timestamp": t0 - 2 * HOUR_MS,
                                "long_usd": 10_000.0,
                                "short_usd": 20_000.0,
                            },
                            # Closed hour [t0 - 1h, t0): included
                            {"timestamp": t0 - HOUR_MS, "long_usd": 5_000.0, "short_usd": 7_000.0},
                            # In-progress hour [t0, t0 + 1h): MUST NOT be included before t0 + 1h!
                            {"timestamp": t0, "long_usd": 999_999.0, "short_usd": 999_999.0},
                        ]
                    },
                )
            if iv == "15m":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"timestamp": t0, "long_usd": 111_000.0, "short_usd": 222_000.0},
                        ]
                    },
                )
        if path == "/v1/hyperliquid/breadth/above-vwap":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"calculated_at_ms": t0, "value_pct": 58.0},
                        # +1ms after bar 0 close -> must NOT leak into bar 0
                        {"calculated_at_ms": t0 + 60_001, "value_pct": 72.0},
                    ]
                },
            )
        if path.endswith("/liquidations/BTC/levels/history"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "snapshot_ts_ms": t0,
                            "levels": [
                                {"price": 101.0, "long_notional": 0.0, "short_notional": 80_000.0},
                                {"price": 99.0, "long_notional": 30_000.0, "short_notional": 0.0},
                            ],
                        },
                    ]
                },
            )
        if path.endswith("/orders/BTC/trigger-levels/history"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "snapshot_ts_ms": t0,
                            "mid_price": 100.0,
                            "levels": [
                                {"price_bucket": 101.0, "bid_size": 10.0, "ask_size": 0.0},
                                {"price_bucket": 99.0, "bid_size": 0.0, "ask_size": 5.0},
                            ],
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    req = ALL_BARBELL_NEW_STREAMS | frozenset(
        {"oi", "mark_px", "oracle_px", "spread", "force_cancels"}
    )
    with _client(_handler) as client:
        df = client.fetch_enriched_window("BTC", t0, t0 + BAR_15M_MS, required_streams=req)

    assert len(df) == 15
    # Zero duplicate HTTP requests for shared endpoints!
    flow_calls = [p for p, _ in seen if p.endswith("/orders/BTC/flow")]
    oi_calls = [p for p, _ in seen if p.endswith("/openinterest/BTC")]
    trig_calls = [p for p, _ in seen if p.endswith("/orders/BTC/trigger-levels/history")]
    assert len(flow_calls) == 1
    assert len(oi_calls) == 1
    assert len(trig_calls) == 1

    # Strict causality: bar 0 (t0 + 60_000) sees t0 snapshot, NOT t0 + 60_001!
    assert df["pos_long_entry"][0] == pytest.approx(95.0)
    assert df["pos_degraded"][0] == pytest.approx(0.0)
    assert df["pos_long_entry"][1] == pytest.approx(99.0)
    assert df["pos_degraded"][1] == pytest.approx(1.0)
    assert df["vwap_breadth_pct"][0] == pytest.approx(58.0)
    assert df["vwap_breadth_pct"][1] == pytest.approx(72.0)

    # OI + derived scalars
    assert df["oi_one_side_usd"][0] == pytest.approx(55_000.0)
    assert df["mid_px"][0] == pytest.approx(100.0)
    assert df["impact_bid"][0] == pytest.approx(99.9)
    assert df["impact_ask"][0] == pytest.approx(100.3)
    assert df["spread"][0] == pytest.approx(0.4)
    assert df["quote_vol"][0] == pytest.approx(1050.0)
    assert df["venue_is_hip3"][0] == pytest.approx(0.0)

    # Order flow (single fetch populated both force_cancels and all 5 of_* fields)
    assert df["of_limit_placed"][0] == pytest.approx(100.0)
    assert df["of_canceled"][0] == pytest.approx(40.0)
    assert df["of_filled"][0] == pytest.approx(30.0)
    assert df["of_force_canceled"][0] == pytest.approx(5.0)
    assert df["of_triggered"][0] == pytest.approx(12.0)
    assert df["force_cancels"][0] == pytest.approx(5.0)

    # 24h liquidations exclude in-progress hour!
    assert df["liq_long_24h_usd"][0] == pytest.approx(15_000.0)
    assert df["liq_short_24h_usd"][0] == pytest.approx(27_000.0)

    # 15m liquidations appear ONLY on bar 14 (closing minute of the 15m bar), zero lookahead!
    assert all(df["maj_liq_long_15m_usd"][i] == 0.0 for i in range(14))
    assert df["maj_liq_long_15m_usd"][14] == pytest.approx(111_000.0)
    assert df["maj_liq_short_15m_usd"][14] == pytest.approx(222_000.0)
    df_15m = resample_enriched_bars(df, "15m")
    assert df_15m["maj_liq_long_15m_usd"][0] == pytest.approx(111_000.0)
    assert df_15m["maj_liq_short_15m_usd"][0] == pytest.approx(222_000.0)

    # Book reductions
    # fuel_up = 80_000 + 10 * 101.0 = 81_010; fuel_dn = 30_000 + 5 * 99.0 = 30_495
    assert df["s2_fuel_up_usd"][0] == pytest.approx(81_010.0)
    assert df["s2_fuel_dn_usd"][0] == pytest.approx(30_495.0)
    assert df["s3_trigger_skew_2pct"][0] == pytest.approx((1010.0 - 495.0) / (1010.0 + 495.0))


def test_capability_gating_no_extra_requests_when_barbell_streams_unrequested() -> None:
    t0 = T0_MS
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.url.params)))
        if "/candles/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0,
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": 100.5,
                            "volume": 5.0,
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    # Legacy default streams must NEVER touch any new barbell endpoints.
    with _client(_handler) as client:
        client.fetch_enriched_window(
            "BTC", t0, t0 + 60_000, required_streams=_DEFAULT_RAW_WINDOW_STREAMS
        )

    for path, params in seen:
        assert "/positions/" not in path
        assert "/breadth/" not in path
        assert "/levels" not in path
        assert "/trigger-levels" not in path
        if "/volume" in path:
            assert params.get("interval") == "1m"

    # Skew-only request must fetch trigger-levels (range_pct=2, buckets=20) and NOT liq levels.
    seen.clear()
    with _client(_handler) as client:
        client.fetch_enriched_window(
            "BTC", t0, t0 + 60_000, required_streams=frozenset({"s3_trigger_skew_2pct"})
        )
    paths = [p for p, _ in seen]
    assert "/v1/hyperliquid/orders/BTC/trigger-levels/history" in paths
    assert not any("/liquidations/" in p for p in paths)
    trig_params = next(prm for p, prm in seen if p.endswith("/trigger-levels/history"))
    assert trig_params["range_pct"] == "2" and trig_params["buckets"] == "20"


def test_poll_live_aux_full_barbell_gating_error_isolation_and_secret_redaction(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ms = T0_MS + 120_000  # 2m past 12:00 -> last closed 15m open is 11:45, closed 1h is 11:00
    last_15m_open = T0_MS - BAR_15M_MS
    last_hr_open = T0_MS - HOUR_MS
    secret = "oxa-super-secret-token-999"
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        seen.append((path, params))
        if path == "/v1/hyperliquid/breadth/above-vwap/current":
            return httpx.Response(
                200, json={"data": {"calculated_at_ms": now_ms - 5_000, "value_pct": 64.0}}
            )
        if "BROKEN" in path:
            raise httpx.ConnectError(f"boom with {secret}")
        if path.endswith("/positions/BTC/summary"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "snapshot_ts_ms": now_ms - 10_000,
                        "long_avg_entry_price": 90_000.0,
                        "short_avg_entry_price": 91_000.0,
                        "long_top10_value_share": 0.31,
                        "short_top10_value_share": 0.29,
                        "quality": "ok",
                    }
                },
            )
        if path.endswith("/openinterest/BTC/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "open_interest_one_side_usd": 1_250_000.0,
                        "mark_price": 100.0,
                        "oracle_price": 99.9,
                        "mid_price": 100.0,
                        "impact_bid_price": 99.95,
                        "impact_ask_price": 100.05,
                    }
                },
            )
        if path.endswith("/liquidations/BTC/volume"):
            if params.get("interval") == "1h":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "timestamp": last_hr_open,
                                "long_usd": 40_000.0,
                                "short_usd": 60_000.0,
                            },
                            # Unclosed current hour must be ignored!
                            {"timestamp": T0_MS, "long_usd": 999_999.0, "short_usd": 999_999.0},
                        ]
                    },
                )
            if params.get("interval") == "15m":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "timestamp": last_15m_open,
                                "long_usd": 12_000.0,
                                "short_usd": 34_000.0,
                            },
                            # Unclosed current 15m bar must be ignored!
                            {"timestamp": T0_MS, "long_usd": 888_888.0, "short_usd": 888_888.0},
                        ]
                    },
                )
        if path.endswith("/orders/BTC/flow"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": last_15m_open,
                            "limit_orders_placed": 200,
                            "orders_canceled": 80,
                            "orders_filled": 50,
                            "orders_force_canceled": 9,
                            "orders_triggered": 15,
                        },
                        # Unclosed current bar must be ignored!
                        {
                            "timestamp": T0_MS,
                            "limit_orders_placed": 9999,
                            "orders_force_canceled": 9999,
                        },
                    ]
                },
            )
        if path.endswith("/liquidations/BTC/levels"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "snapshot_ts_ms": now_ms - 5_000,
                        "levels": [
                            {"price": 101.0, "long_notional": 0.0, "short_notional": 50_000.0},
                            {"price": 99.0, "long_notional": 20_000.0, "short_notional": 0.0},
                        ],
                    }
                },
            )
        if path.endswith("/orders/BTC/trigger-levels"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "snapshot_ts_ms": now_ms - 5_000,
                        "mid_price": 100.0,
                        "levels": [
                            {"price_bucket": 101.0, "bid_size": 10.0, "ask_size": 0.0},
                        ],
                    }
                },
            )
        return httpx.Response(200, json={"data": []})

    # 1. Zero-HTTP local-only streams work even with no API key!
    monkeypatch.delenv("0XA_API_KEY", raising=False)
    monkeypatch.delenv("OXA_API_KEY", raising=False)
    monkeypatch.delenv("OXARCHIVE_API_KEY", raising=False)
    ox_nokey = _ox(_handler, api_key=None)
    assert ox_nokey.poll_live_aux(
        ["BTC", "xyz:XYZ100"], frozenset({"venue_is_hip3"}), now_ms=now_ms
    ) == {"BTC": {"venue_is_hip3": 0.0}, "xyz:XYZ100": {"venue_is_hip3": 1.0}}
    assert ox_nokey.poll_live_aux(["BTC"], frozenset({"quote_vol", "close"}), now_ms=now_ms) == {}
    assert seen == []

    # 2. Venue-wide breadth makes exactly 1 HTTP request for N symbols!
    ox = _ox(_handler, api_key=secret)
    assert secret not in repr(ox)
    b_res = ox.poll_live_aux(["BTC", "ETH", "SOL"], frozenset({"vwap_breadth_pct"}), now_ms=now_ms)
    assert len(seen) == 1
    assert b_res == {
        "BTC": {"vwap_breadth_pct": 64.0},
        "ETH": {"vwap_breadth_pct": 64.0},
        "SOL": {"vwap_breadth_pct": 64.0},
    }

    # 3. Full barbell poll with one failing symbol ("BROKEN") must NOT crash and MUST redact secret!
    seen.clear()
    req_all = OXARCHIVE_LIVE_POLL_STREAMS | frozenset({"mark_px", "oracle_px"})
    with caplog.at_level(logging.WARNING, logger="naughty.adapters.oxarchive"):
        polled = ox.poll_live_aux(["BTC", "BROKEN", "^VIX"], req_all, now_ms=now_ms)

    # TradFi reference symbol ^VIX is skipped cleanly.
    assert "^VIX" not in polled
    # BROKEN still got venue_is_hip3 and breadth; BTC got everything!
    assert polled["BROKEN"]["vwap_breadth_pct"] == pytest.approx(64.0)
    btc = polled["BTC"]
    assert all(math.isfinite(v) for v in btc.values())
    assert btc["pos_long_entry"] == pytest.approx(90_000.0)
    assert btc["oi_one_side_usd"] == pytest.approx(1_250_000.0)
    assert btc["mark_px"] == pytest.approx(100.0)
    assert btc["oracle_px"] == pytest.approx(99.9)
    assert btc["liq_long_24h_usd"] == pytest.approx(40_000.0)
    assert btc["liq_short_24h_usd"] == pytest.approx(60_000.0)
    assert btc["maj_liq_long_15m_usd"] == pytest.approx(12_000.0)
    assert btc["maj_liq_short_15m_usd"] == pytest.approx(34_000.0)
    assert btc["of_limit_placed"] == pytest.approx(200.0)
    assert btc["of_force_canceled"] == pytest.approx(9.0)
    assert btc["force_cancels"] == pytest.approx(9.0)
    assert btc["s2_fuel_up_usd"] == pytest.approx(51_010.0)
    assert btc["s2_fuel_dn_usd"] == pytest.approx(20_000.0)
    assert btc["s3_trigger_skew_2pct"] == pytest.approx(1.0)
    assert btc["vwap_breadth_pct"] == pytest.approx(64.0)

    # Secret must NEVER leak into warning logs!
    assert caplog.records
    for rec in caplog.records:
        assert secret not in rec.getMessage()


def test_hydrate_warmup_bulk_shares_breadth_and_isolates_failures() -> None:
    now_ms = int(datetime.now(tz=UTC).timestamp() * 1000)
    t_base = ((now_ms // 60_000) - 30) * 60_000
    seen_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen_paths.append(path)
        if path == "/v1/hyperliquid/breadth/above-vwap":
            return httpx.Response(
                200, json={"data": [{"calculated_at_ms": t_base, "value_pct": 61.0}]}
            )
        if "BAD" in path:
            return httpx.Response(500, text="server error")
        if "/candles/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t_base + i * 60_000,
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": 100.5,
                            "volume": 5.0,
                        }
                        for i in range(15)
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    ox = _ox(_handler)
    frames = ox.hydrate_warmup_bulk(
        ["BTC", "ETH", "BAD"],
        timeframe="15m",
        lookback_bars=2,
        required_streams=frozenset({"vwap_breadth_pct", "quote_vol", "venue_is_hip3"}),
    )
    assert set(frames) == {"BTC", "ETH"}
    # Breadth fetched ONCE across all 3 symbols!
    assert seen_paths.count("/v1/hyperliquid/breadth/above-vwap") == 1
    for sym in ("BTC", "ETH"):
        df = frames[sym]
        assert not df.is_empty()
        assert df["vwap_breadth_pct"][-1] == pytest.approx(61.0)
        assert df["venue_is_hip3"][-1] == pytest.approx(0.0)
        assert df["quote_vol"][-1] > 0.0
