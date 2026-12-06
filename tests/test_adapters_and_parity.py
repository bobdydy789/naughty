"""Tests for pluggable adapters (base, Hyperliquid, 0xArchive, TradFi) and 188-night parity."""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import AggressorSide, InstrumentId, QuoteTick, TradeTick

import naughty as nt
from naughty.adapters import (
    Hyperliquid,
    OxArchive,
    ParquetTradFi,
    TradFi,
    YahooTradFi,
)
from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    align_series_backward,
    filter_and_dedup_trades,
    load_env_secret,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
    weeknight_session_close_ms,
)
from naughty.adapters.hyperliquid import (
    build_hl_fee_presets,
    canonical_hl_coin,
    parse_asset_ctx_entry,
    resolve_hl_instrument_id,
)
from naughty.adapters.oxarchive import LEGACY_BOOK_SCALE, OxArchiveClient
from naughty.live import load_live_state
from naughty.streams import ask_sz, bid_sz, buy_vol, oi, premium, sell_vol
from naughty.ta import bbands, close, high, low, sma

_LEGACY_DATA_ENV = os.environ.get("NAUGHTY_LEGACY_DATA_DIR")
LEGACY_DATA_DIR: Path | None = Path(_LEGACY_DATA_ENV) if _LEGACY_DATA_ENV else None
TRADFI_2026_DIR: Path | None = (
    (LEGACY_DATA_DIR / "tradfi_2026") if LEGACY_DATA_DIR is not None else None
)
HAS_LEGACY_DATA = (
    LEGACY_DATA_DIR is not None
    and TRADFI_2026_DIR is not None
    and (LEGACY_DATA_DIR / "bars_hl_weeknight_full2026").is_dir()
    and TRADFI_2026_DIR.is_dir()
)


# ---------------------------------------------------------------------------
# 1. Base Adapter Utilities: Causal Alignment, Dedup, Resampling, Ticks, Secrets
# ---------------------------------------------------------------------------


def test_causal_backward_alignment_blocks_plus_1ms_lookahead() -> None:
    bounds = np.array([1_000_000, 1_060_000, 1_120_000], dtype=np.int64)
    # Out-of-order snapshots; +1ms after first boundary MUST NOT leak into index 0.
    snap_ts = np.array([1_120_001, 1_000_001, 1_060_000], dtype=np.int64)
    vals = np.array([30.0, 10.0, 20.0], dtype=np.float64)

    aligned = align_series_backward(snap_ts, vals, bounds)
    assert np.isnan(aligned[0])
    assert aligned[1] == pytest.approx(20.0)
    assert aligned[2] == pytest.approx(20.0)

    # Empty inputs return NaNs / empty array without crashing
    empty_out = align_series_backward(np.array([], dtype=np.int64), np.array([]), bounds)
    assert np.all(np.isnan(empty_out))
    assert len(align_series_backward(snap_ts, vals, np.array([], dtype=np.int64))) == 0

    with pytest.raises(ValueError, match="identical lengths"):
        align_series_backward(snap_ts[:2], vals, bounds)


def test_l1_orderbook_causal_alignment_filters_malformed_and_tracks_freshness() -> None:
    bounds = np.array([60_000, 120_000, 240_000], dtype=np.int64)
    raw_ob = [
        # Malformed entries that must be silently ignored:
        {"timestamp": 50_000, "bids": [], "asks": [{"px": 101.0, "sz": 1.0}]},
        {"timestamp": 51_000, "bids": [{"px": 0.0, "sz": 1.0}], "asks": [{"px": 101.0, "sz": 1.0}]},
        {
            "timestamp": 52_000,
            "bids": [{"px": 102.0, "sz": 1.0}],
            "asks": [{"px": 101.0, "sz": 1.0}],
        },  # crossed
        {
            "timestamp": 53_000,
            "bids": [{"px": 100.0, "sz": -1.0}],
            "asks": [{"px": 101.0, "sz": 1.0}],
        },  # negative size
        # Valid snapshot within 60s of first boundary
        {
            "timestamp": 59_500,
            "bids": [{"px": 100.0, "sz": 2.0}],
            "asks": [{"px": 101.0, "sz": 3.0}],
        },
        # +1ms after boundary 0 -> visible only at boundary 1 (fresh) and boundary 2 (stale > 60s)
        {
            "timestamp": "1970-01-01T00:01:00.001Z",
            "bids": [{"px": 105.0, "sz": 9.0}],
            "asks": [{"px": 106.0, "sz": 4.0}],
        },
    ]
    bp, ap, bs, ask_s, cov = align_l1_orderbook_causal(raw_ob, bounds)
    assert bp[0] == pytest.approx(100.0)
    assert ap[0] == pytest.approx(101.0)
    assert bs[0] == pytest.approx(2.0)
    assert ask_s[0] == pytest.approx(3.0)
    assert bp[1] == pytest.approx(105.0)
    assert bp[2] == pytest.approx(105.0)
    # Boundaries 0 and 1 are fresh (<= 60s); boundary 2 (240_000 vs 60_001) is stale -> 2/3
    assert cov == pytest.approx(2.0 / 3.0)

    # All-invalid rows return NaNs and 0.0 coverage
    bp_bad, _, _, _, cov_bad = align_l1_orderbook_causal(raw_ob[:4], bounds)
    assert np.all(np.isnan(bp_bad))
    assert cov_bad == 0.0


def test_trade_dedup_and_1m_trade_liquidation_aggregations() -> None:
    raw_trades = [
        # Out-of-order timestamps to verify stable sorting
        {
            "timestamp": 70_000,
            "crossed": True,
            "trade_id": 3,
            "order_id": 30,
            "side": "A",
            "price": 99.0,
            "size": 1.5,
        },
        {
            "timestamp": 10_000,
            "crossed": True,
            "trade_id": 1,
            "order_id": 10,
            "side": "B",
            "price": 102.0,
            "size": 2.5,
        },
        # Exact duplicate (trade_id, order_id) -> dropped
        {
            "timestamp": 10_000,
            "crossed": True,
            "trade_id": 1,
            "order_id": 10,
            "side": "B",
            "price": 102.0,
            "size": 2.5,
        },
        # Non-crossed passive leg -> dropped when require_crossed=True
        {
            "timestamp": 10_000,
            "crossed": False,
            "trade_id": 1,
            "order_id": 11,
            "side": "A",
            "price": 102.0,
            "size": 2.5,
        },
        # Out-of-range at exact end_ms (half-open [start, end)) -> dropped
        {
            "timestamp": 120_000,
            "crossed": True,
            "trade_id": 4,
            "order_id": 40,
            "side": "A",
            "price": 95.0,
            "size": 5.0,
        },
    ]
    df_crossed = filter_and_dedup_trades(raw_trades, 0, 120_000, require_crossed=True)
    assert df_crossed["ts_ms"].to_list() == [10_000, 70_000]
    assert df_crossed["size"].to_list() == pytest.approx([2.5, 1.5])

    df_all = filter_and_dedup_trades(raw_trades, 0, 120_000, require_crossed=False)
    assert len(df_all) == 3

    # Empty window returns canonical typed schema
    df_empty = filter_and_dedup_trades(raw_trades, 500_000, 560_000)
    assert df_empty.is_empty()
    assert df_empty.columns == ["ts_ms", "side", "price", "size", "trade_id"]

    # 1m trade aggregation clamps high/low with bar close
    closes = np.array([100.0, 100.5], dtype=np.float64)
    hi, lo, buy, sell, vol = aggregate_trades_to_1m(df_crossed, 0, 2, closes)
    assert hi.tolist() == pytest.approx([102.0, 100.5])
    assert lo.tolist() == pytest.approx([100.0, 99.0])
    assert buy.tolist() == pytest.approx([2.5, 0.0])
    assert sell.tolist() == pytest.approx([0.0, 1.5])
    assert vol.tolist() == pytest.approx([2.5, 1.5])

    # Empty trades fall back to close for high/low and zeros for volume
    hi0, lo0, buy0, sell0, vol0 = aggregate_trades_to_1m(df_empty, 0, 2, closes)
    assert hi0.tolist() == pytest.approx([100.0, 100.5])
    assert lo0.tolist() == pytest.approx([100.0, 100.5])
    assert np.all(buy0 == 0.0) and np.all(sell0 == 0.0) and np.all(vol0 == 0.0)

    # 1m liquidation notional USD bucketing
    liq_rows = [
        {"timestamp": 5_000, "side": "B", "price": 100.0, "size": 3.0},
        {"timestamp": 65_000, "side": "A", "price": 200.0, "size": 2.0},
        {"timestamp": 120_000, "side": "B", "price": 999.0, "size": 9.0},  # at end_ms -> ignored
    ]
    liq_b, liq_s = aggregate_liquidations_1m(liq_rows, 0, 2)
    assert liq_b.tolist() == pytest.approx([300.0, 0.0])
    assert liq_s.tolist() == pytest.approx([0.0, 400.0])


def test_resampling_tick_synthesis_dst_clock_secret_loading_and_rate_limiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Enriched bar resampling (additive vs state streams + invalid finer TF)
    base_ns = 1_700_000_160_000_000_000  # 1_700_000_100s is exact 3m boundary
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
    assert df_3m["oi"][0] == pytest.approx(12.0)  # state stream -> last
    assert df_3m["spread"][0] == pytest.approx(2.0)  # state stream -> last
    assert resample_enriched_bars(df_1m, "1m").height == 6
    with pytest.raises(ValueError, match="finer timeframe"):
        resample_enriched_bars(df_1m, "30s")

    # 2. Causal intrabar tick synthesis: bullish (O->L->H->C) vs bearish (O->H->L->C)
    iid = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    tick_bars = pl.DataFrame(
        {
            "ts_event": [base_ns, base_ns + 60_000_000_000, base_ns + 120_000_000_000],
            "open": [100.0, 104.0, 100.0],
            "high": [105.0, 106.0, 101.0],
            "low": [98.0, 99.0, 99.0],
            "close": [104.0, 100.0, float("nan")],  # bar 2 non-finite -> skipped
            "volume": [40.0, 20.0, 10.0],
            "spread": [1.0, 0.5, 0.5],
        }
    )
    ticks = synthesize_ticks_from_bars(tick_bars, iid, price_precision=2, size_precision=4)
    trades = [t for t in ticks if isinstance(t, TradeTick)]
    quotes = [t for t in ticks if isinstance(t, QuoteTick)]
    assert len(trades) == 8  # 4 per valid bar
    assert [float(t.price.as_double()) for t in trades[:4]] == pytest.approx(
        [100.0, 98.0, 105.0, 104.0]
    )
    assert [float(t.price.as_double()) for t in trades[4:]] == pytest.approx(
        [104.0, 106.0, 99.0, 100.0]
    )
    assert trades[1].aggressor_side == AggressorSide.SELL
    assert all(q.ts_event <= base_ns + 60_000_000_000 for q in quotes)
    assert all(float(q.ask_price.as_double()) > float(q.bid_price.as_double()) for q in quotes)

    # 3. DST-aware weeknight session close clock (EST 16:00 = 21:00 UTC vs EDT 16:00 = 20:00 UTC)
    winter_first = datetime.fromtimestamp(
        weeknight_session_close_ms(date(2026, 1, 15), n_minutes=1)[0] / 1000.0, tz=UTC
    )
    summer_first = datetime.fromtimestamp(
        weeknight_session_close_ms(date(2026, 7, 15), n_minutes=1)[0] / 1000.0, tz=UTC
    )
    assert (winter_first.hour, winter_first.minute) == (21, 1)
    assert (summer_first.hour, summer_first.minute) == (20, 1)

    # 4. Secret loading from .env vs env precedence (without leaking secret on failure)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nexport TEST_SECRET_KEY='from_dotenv_val'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_SECRET_KEY", raising=False)
    assert load_env_secret(("TEST_SECRET_KEY",), env_file=env_file) == "from_dotenv_val"

    monkeypatch.setenv("TEST_SECRET_KEY", "from_env_val")
    assert load_env_secret(("TEST_SECRET_KEY",), env_file=env_file) == "from_env_val"

    monkeypatch.delenv("TEST_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TEST_MISSING_KEY"):
        load_env_secret(("TEST_MISSING_KEY",), env_file=env_file, label="test secret")

    # 5. TokenBucket clamps max_rps and rejects non-positive params
    tb = TokenBucket(rate_per_sec=999.0, capacity=2.0)
    assert tb.rate == MAX_ALLOWED_RPS
    assert tb.acquire(1.0) == 0.0
    assert tb.acquire(0.0) == 0.0
    with pytest.raises(ValueError, match="rate_per_sec"):
        TokenBucket(rate_per_sec=0.0)
    with pytest.raises(ValueError, match="capacity"):
        TokenBucket(capacity=0.0)


# ---------------------------------------------------------------------------
# 2. Hyperliquid Adapter: Normalization, AssetCtx, Exec Configs, Malformed Payloads
# ---------------------------------------------------------------------------


def test_hyperliquid_presets_normalization_and_asset_ctx_parsing() -> None:
    presets = build_hl_fee_presets()
    assert presets["conserv_tm"].maker < 0.0
    assert presets["retail_tt"].include_spread is True
    assert presets["retail_tt"].stop_slip_offset == pytest.approx(1.0)

    hl = Hyperliquid(
        hip3=True,
        environment="mainnet",
        fee_preset="conserv_tm",
        private_key="0xdeadbeef",
        poll_asset_ctx_secs=0.1,  # clamped to >= 0.5
    )
    assert "0xdeadbeef" not in repr(hl)
    assert hl.poll_asset_ctx_secs == pytest.approx(0.5)
    assert hl.resolve_instrument_id("xyz:XYZ100") == "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    assert hl.resolve_instrument_id("XYZ100") == "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    assert hl.resolve_instrument_id("BTC-USD-PERP") == "BTC-USD-PERP.HYPERLIQUID"
    assert hl.resolve_instrument_id("BTC-USD-PERP.HYPERLIQUID") == "BTC-USD-PERP.HYPERLIQUID"
    assert resolve_hl_instrument_id("BTC", hip3=False) == "BTC-USD-PERP.HYPERLIQUID"
    assert canonical_hl_coin("xyz:XYZ100-USD-PERP.HYPERLIQUID") == "xyz:XYZ100"
    assert canonical_hl_coin("BTC-USD-PERP") == "BTC"

    # Rejects TradFi tickers; enforces optional symbol allowlist
    assert hl.can_provide_symbol("^VIX") is False
    assert hl.can_provide_symbol("NQ=F") is False
    assert hl.can_provide_symbol("xyz:XYZ100") is True
    hl_allow = Hyperliquid(symbols=["BTC"])
    assert hl_allow.can_provide_symbol("BTC") is True
    assert hl_allow.can_provide_symbol("ETH") is False

    # Validation guards & custom Fees
    custom = Hyperliquid(fee_preset=nt.Fees(maker=0.0, taker=nt.bps(1)), environment="testnet")
    assert custom.fee_preset_name == "custom"
    assert "testnet" in custom.info_url
    with pytest.raises(ValueError, match="environment"):
        Hyperliquid(environment=cast("Any", "staging"))
    with pytest.raises(ValueError, match="fee_preset"):
        Hyperliquid(fee_preset=cast("Any", "invalid_tier"))

    # AssetCtx parsing: fallback premium, explicit premium preservation, zero-oracle guard
    parsed = parse_asset_ctx_entry(
        {"openInterest": "5400.5", "markPx": "25010.0", "oraclePx": "25000.0", "funding": "0.00001"}
    )
    assert parsed["oi"] == pytest.approx(5400.5)
    assert parsed["premium"] == pytest.approx(10.0 / 25000.0)
    assert parsed["funding"] == pytest.approx(0.00001)

    explicit = parse_asset_ctx_entry({"premium": "-0.0005", "markPx": "101.0", "oraclePx": "100.0"})
    assert explicit["premium"] == pytest.approx(-0.0005)

    zero_oracle = parse_asset_ctx_entry({"markPx": "100.0", "oraclePx": "0.0"})
    assert "premium" not in zero_oracle
    assert parse_asset_ctx_entry({}) == {}


def test_hyperliquid_fetch_asset_ctxs_and_exec_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted_payloads.append(body)
        if body.get("dex") == "xyz":
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "xyz:XYZ100"}, "not_a_dict"]},
                    [{"openInterest": "123.4", "markPx": "20010.0", "oraclePx": "20000.0"}, {}],
                ],
            )
        if body.get("dex") == "bad":
            return httpx.Response(200, json={"unexpected": "dict_instead_of_list"})
        return httpx.Response(200, json=[{"universe": []}, []])

    real_client = httpx.Client

    def _mock_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_client)

    hl = Hyperliquid(hip3=True, fee_preset="conserv_tm")
    res = hl.fetch_asset_ctxs(["xyz:XYZ100", "bad:MALFORMED"])
    assert set(res.keys()) == {"xyz:XYZ100"}
    assert res["xyz:XYZ100"]["oi"] == pytest.approx(123.4)
    assert res["xyz:XYZ100"]["premium"] == pytest.approx(10.0 / 20000.0)
    assert {p.get("dex") for p in posted_payloads} == {"xyz", "bad"}

    # Sandbox config wires negative maker rebate; live config resolves private key safely
    sb_cfg = hl.build_sandbox_exec_config(capital=50_000.0)
    assert sb_cfg.venue.value == "HYPERLIQUID"

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.delenv("HL_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HYPERLIQUID_PRIVATE_KEY", raising=False)
    hl_no_key = Hyperliquid(hip3=False, env_file=empty_env)
    with pytest.raises(RuntimeError, match="Hyperliquid private key"):
        hl_no_key.build_live_exec_config()

    live_cfg = hl_no_key.build_live_exec_config(private_key="0x" + "11" * 32)
    assert live_cfg.product_types is not None


# ---------------------------------------------------------------------------
# 3. 0xArchive Adapter: Retries, Pagination, Enriched Window, Local Cache Scaling
# ---------------------------------------------------------------------------


def test_oxarchive_client_retries_pagination_and_enriched_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Patch sleep so retry tests execute instantaneously
    sleep_calls: list[float] = []
    monkeypatch.setattr("naughty.adapters.oxarchive.time.sleep", sleep_calls.append)

    # 1. Retry on 429 (with Retry-After) + TransportError, immediate fail on 401
    attempts = {"count": 0}

    def _retry_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if request.url.path == "/unauthorized":
            return httpx.Response(401, text="invalid key")
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.2"}, text="rate limited")
        if attempts["count"] == 2:
            raise httpx.ConnectError("transient network drop", request=request)
        return httpx.Response(200, json={"data": [{"ok": True}]})

    secret = "0xa_super_secret_token_999"
    with OxArchiveClient(
        api_key=secret,
        retries=4,
        transport=httpx.MockTransport(_retry_handler),
    ) as client:
        assert secret not in repr(client)
        out = client.get_json("/v1/test")
        assert out == {"data": [{"ok": True}]}
        assert attempts["count"] == 3
        assert 0.2 in sleep_calls
        assert 1.6 in sleep_calls

        with pytest.raises(RuntimeError, match="HTTP 401"):
            client.get_json("/unauthorized")

    # 2. Cursor pagination + cycle protection + no ?interval= param + HIP-3 vs perp prefix
    seen_reqs: list[tuple[str, dict[str, str]]] = []
    page_calls = {"n": 0}

    def _page_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen_reqs.append((request.url.path, params))
        assert "interval" not in params
        page_calls["n"] += 1
        if page_calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "data": [{"timestamp": 1000, "v": 1}],
                    "meta": {"next_cursor": "c1", "has_more": True},
                },
            )
        # Returning the same cursor again MUST stop instead of looping infinitely
        return httpx.Response(
            200,
            json={
                "data": [{"timestamp": 2000, "v": 2}],
                "meta": {"next_cursor": "c1", "has_more": True},
            },
        )

    with OxArchiveClient(
        api_key="test-key",
        transport=httpx.MockTransport(_page_handler),
    ) as client:
        rows = client.fetch_paginated(
            "/v1/hyperliquid/hip3/openinterest/xyz%3AXYZ100", 0, 5000, limit=10
        )
        assert len(rows) == 2
        assert page_calls["n"] == 2
        assert client._endpoint_prefix("xyz:XYZ100") == "/v1/hyperliquid/hip3"
        assert client._endpoint_prefix("BTC") == "/v1/hyperliquid"

    # 3. Full fetch_enriched_window with L1 book, crossed trades, OI, funding/premium, liquidations
    t0_ms = 1_700_000_100_000  # exact minute boundary

    def _window_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert "interval" not in request.url.params
        if "/orderbook/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 59_000,
                            "bids": [{"px": 100.0, "sz": 4.0}],
                            "asks": [{"px": 101.0, "sz": 6.0}],
                        },
                        {
                            "timestamp": t0_ms + 119_000,
                            "bids": [{"px": 102.0, "sz": 5.0}],
                            "asks": [{"px": 103.0, "sz": 5.0}],
                        },
                    ]
                },
            )
        if "/trades/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 10_000,
                            "crossed": True,
                            "trade_id": 1,
                            "order_id": 1,
                            "side": "B",
                            "price": 101.5,
                            "size": 2.0,
                        },
                        {
                            "timestamp": t0_ms + 10_000,
                            "crossed": False,
                            "trade_id": 1,
                            "order_id": 2,
                            "side": "A",
                            "price": 101.5,
                            "size": 2.0,
                        },
                    ]
                },
            )
        if "/openinterest/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 30_000,
                            "open_interest": "500.0",
                            "oracle_price": "100.0",
                            "mark_price": "100.5",
                        }
                    ]
                },
            )
        if "/funding/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 30_000,
                            "premium": 0.0,  # zero premium must be preserved, not NaN!
                            "funding_rate": "0.0001",
                        }
                    ]
                },
            )
        if "/liquidations/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": t0_ms + 70_000, "side": "A", "price": 102.0, "size": 3.0}
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="test-key",
        transport=httpx.MockTransport(_window_handler),
    ) as client:
        df = client.fetch_enriched_window("xyz:XYZ100", t0_ms, t0_ms + 120_000)
        assert len(df) == 2
        assert df["close"].to_list() == pytest.approx([100.5, 102.5])
        assert df["spread"].to_list() == pytest.approx([1.0, 1.0])
        assert df["buy_vol"].to_list() == pytest.approx([2.0, 0.0])
        assert df["oi"].to_list() == pytest.approx([500.0, 500.0])
        assert df["premium"].to_list() == pytest.approx([0.0, 0.0])
        assert df["funding"].to_list() == pytest.approx([0.0001, 0.0001])
        assert df["liq_sell_usd"].to_list() == pytest.approx([0.0, 306.0])


def test_oxarchive_local_cache_legacy_scaling_and_warmup_fallback(tmp_path: Path) -> None:
    secret = "0xa_hidden_secret_123"
    bars_dir = tmp_path / "bars_hl_weeknight_full2026"
    deriv_dir = tmp_path / "hl_xyz100_deriv_full2026"
    bars_dir.mkdir()
    deriv_dir.mkdir()

    base_ms = 1_780_000_000_000
    for day_str, offset_ms in (("20260601", 0), ("20260602", 86_400_000)):
        ts_ms = [base_ms + offset_ms + (i + 1) * 60_000 for i in range(6)]
        pl.DataFrame(
            {
                "ts_close_ms": ts_ms,
                "open": [100.0] * 6,
                "high": [101.0] * 6,
                "low": [99.0] * 6,
                "close": [100.0 + i for i in range(6)],
                "volume": [10.0] * 6,
                "spread": [0.5] * 6,
                "bid_sz": [2.0 * LEGACY_BOOK_SCALE] * 6,
                "ask_sz": [3.0 * LEGACY_BOOK_SCALE] * 6,
                "buy": [6.0] * 6,
                "sell": [4.0] * 6,
            }
        ).write_parquet(bars_dir / f"NQ_{day_str}.parquet")
        pl.DataFrame(
            {
                "close_ms": ts_ms,
                "in_session": [True] * 6,
                "oi": [1000.0 + i for i in range(6)],
                "premium": [0.001] * 6,
            }
        ).write_parquet(deriv_dir / f"deriv_{day_str}.parquet")

    ox = OxArchive(
        api_key=secret,
        legacy_nq_dir=tmp_path,
        transport=httpx.MockTransport(lambda req: httpx.Response(503, text="offline")),
        sleeper=lambda _: None,
    )
    assert secret not in repr(ox)
    assert "configured" in repr(ox)
    assert ox.can_provide_symbol("^VIX") is False
    assert ox.can_provide_symbol("NQ=F") is False
    assert ox.can_provide_symbol("xyz:XYZ100") is True

    # Date filtering loads only 2026-06-01, and rescales legacy bid_sz/ask_sz by 1/1000
    df_day1 = ox._load_local_1m(
        required_streams=frozenset({"oi", "bid_sz", "ask_sz", "l1_depth_usd", "buy_vol"}),
        start="2026-06-01",
        end="2026-06-01",
    )
    assert df_day1 is not None
    assert len(df_day1) == 6
    assert df_day1["bid_sz"][0] == pytest.approx(2.0)
    assert df_day1["ask_sz"][0] == pytest.approx(3.0)
    assert df_day1["l1_depth_usd"][0] == pytest.approx(5.0 * 100.0)
    assert df_day1["buy_vol"][0] == pytest.approx(6.0)
    assert df_day1["oi"][0] == pytest.approx(1000.0)

    # hydrate_warmup falls back cleanly to local cache tail when REST fails
    warm = ox.hydrate_warmup("xyz:XYZ100", lookback_minutes=6, timeframe="3m")
    assert len(warm) >= 1
    assert "oi" in warm.columns


def test_adapters_load_backtest_handles_empty_traded_and_none_tradable_plan(
    tmp_path: Path,
) -> None:
    """Regression: traded_symbols=() with tradable_symbols=None must not raise TypeError."""
    plan = SimpleNamespace(
        traded_symbols=(),
        tradable_symbols=None,
        required_streams=frozenset(),
        min_resolution="bar",
    )

    hl_bundle = Hyperliquid(hip3=True).load_backtest(plan, timeframe="1m")
    assert hl_bundle is not None
    assert hl_bundle.instruments == {}
    assert hl_bundle.tradeable_symbols is None

    bars_dir = tmp_path / "bars_1m"
    bars_dir.mkdir()
    base_ms = 1_780_000_000_000
    pl.DataFrame(
        {
            "ts_close_ms": [base_ms + (i + 1) * 60_000 for i in range(3)],
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [10.0, 10.0, 10.0],
        }
    ).write_parquet(bars_dir / "XYZ100_20260601.parquet")

    ox_bundle = OxArchive(cache_dir=tmp_path).load_backtest(plan, timeframe="1m")
    assert ox_bundle is not None
    assert ox_bundle.instruments == {"xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID"}
    assert "xyz:XYZ100" in ox_bundle.bars
    assert len(ox_bundle.bars["xyz:XYZ100"]["1m"]) == 3


def test_oxarchive_preserves_zero_numeric_values_and_empty_oi_rows() -> None:
    """Regression: 0.0 deriv values stay 0.0 (not NaN); empty oi_rows keeps requested cols."""
    t0_ms = 1_700_000_100_000

    def _ob_resp() -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "timestamp": t0_ms + 59_000,
                        "bids": [{"px": 100.0, "sz": 4.0}],
                        "asks": [{"px": 101.0, "sz": 6.0}],
                    },
                    {
                        "timestamp": t0_ms + 119_000,
                        "bids": [{"px": 102.0, "sz": 5.0}],
                        "asks": [{"px": 103.0, "sz": 5.0}],
                    },
                ]
            },
        )

    # 1. Valid numeric 0.0 (and None->fallback 0.0) across all deriv fields must NOT become NaN
    def _zero_values_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/orderbook/" in path:
            return _ob_resp()
        if "/openinterest/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0_ms + 30_000,
                            "open_interest": 0.0,
                            "oracle_price": 0.0,
                            "mark_price": 0.0,
                        },
                        {
                            "timestamp": t0_ms + 90_000,
                            "open_interest": None,
                            "oi": 0.0,
                            "oracle_price": "",
                            "oracle": 0.0,
                            "mark_price": None,
                            "mark": 0.0,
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
                            "timestamp": t0_ms + 30_000,
                            "premium": 0.0,
                            "funding_rate": 0.0,
                        },
                        {
                            "timestamp": t0_ms + 90_000,
                            "premium": 0.0,
                            "funding_rate": None,
                            "funding": 0.0,
                        },
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="test-key",
        transport=httpx.MockTransport(_zero_values_handler),
    ) as client:
        df_zero = client.fetch_enriched_window(
            "xyz:XYZ100",
            t0_ms,
            t0_ms + 120_000,
            required_streams=frozenset({"oi", "oracle_px", "mark_px", "premium", "funding"}),
        )
        assert len(df_zero) == 2
        for col in ("oi", "oracle_px", "mark_px", "premium", "funding"):
            vals = df_zero[col].to_list()
            assert all(np.isfinite(v) for v in vals), f"{col} unexpectedly non-finite: {vals}"
            assert vals == pytest.approx([0.0, 0.0])

    # 2. Empty oi_rows when oracle_px & mark_px are requested must keep those columns (NaN-filled)
    def _empty_deriv_handler(request: httpx.Request) -> httpx.Response:
        if "/orderbook/" in request.url.path:
            return _ob_resp()
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="test-key",
        transport=httpx.MockTransport(_empty_deriv_handler),
    ) as client:
        df_px_only = client.fetch_enriched_window(
            "xyz:XYZ100",
            t0_ms,
            t0_ms + 120_000,
            required_streams=frozenset({"oracle_px", "mark_px"}),
        )
        assert len(df_px_only) == 2
        assert "oracle_px" in df_px_only.columns
        assert "mark_px" in df_px_only.columns
        assert "oi" not in df_px_only.columns
        assert all(np.isnan(v) for v in df_px_only["oracle_px"].to_list())
        assert all(np.isnan(v) for v in df_px_only["mark_px"].to_list())

        df_all_deriv = client.fetch_enriched_window(
            "xyz:XYZ100",
            t0_ms,
            t0_ms + 120_000,
            required_streams=frozenset({"oi", "oracle_px", "mark_px", "premium", "funding"}),
        )
        assert len(df_all_deriv) == 2
        for col in ("oi", "oracle_px", "mark_px", "premium", "funding"):
            assert col in df_all_deriv.columns
            assert all(np.isnan(v) for v in df_all_deriv[col].to_list())


# ---------------------------------------------------------------------------
# 4. TradFi Adapters: ParquetTradFi Causal Alignment, YahooTradFi & Capability Errors
# ---------------------------------------------------------------------------


def test_parquet_tradfi_causal_timestamps_aliases_and_errors(tmp_path: Path) -> None:
    # Daily VIX parquet using "date" across EST (winter) and EDT (summer) + NaN/duplicate rows
    pl.DataFrame(
        {
            "date": ["2026-01-15", "2026-01-15", "2026-07-15", "2026-07-16"],
            "open": [18.0, 18.1, 15.0, 16.0],
            "high": [19.0, 19.1, 16.0, 17.0],
            "low": [17.0, 17.1, 14.0, 15.0],
            "close": [18.2, 18.5, 15.5, float("nan")],
        }
    ).write_parquet(tmp_path / "vix_1d.parquet")

    # Intraday NQ=F parquet using "ts_ny" (bar OPEN in America/New_York -> shifted +1h to close)
    ny_open = datetime(2026, 6, 1, 9, 30, tzinfo=UTC)
    pl.DataFrame(
        {
            "ts_ny": pl.Series([ny_open, ny_open + timedelta(hours=1)]).dt.convert_time_zone(
                "America/New_York"
            ),
            "close": [20_000.0, 20_050.0],
        }
    ).write_parquet(tmp_path / "nqf_1h.parquet")

    ptf = ParquetTradFi(tmp_path)
    assert ptf.capabilities().tradeable is False
    assert ptf.can_provide_symbol("^VIX") is True
    assert ptf.can_provide_symbol("NQ=F") is True
    assert ptf.can_provide_symbol("UNKNOWN_TICKER") is False

    bundle = ptf.load_backtest(plan=None, timeframe="1h", symbols=["^VIX", "NQ=F"])
    assert bundle is not None
    assert bundle.tradeable_symbols == frozenset()
    assert bundle.reference_symbols == frozenset({"^VIX", "NQ=F"})

    vix_df = bundle.bars["^VIX"]["1d"]
    assert len(vix_df) == 2  # duplicate date deduped keeping last (18.5), NaN dropped
    assert vix_df["close"][0] == pytest.approx(18.5)
    t_winter = datetime.fromtimestamp(int(vix_df["ts_event"][0]) / 1e9, tz=UTC)
    t_summer = datetime.fromtimestamp(int(vix_df["ts_event"][1]) / 1e9, tz=UTC)
    assert (t_winter.hour, t_winter.minute) == (21, 0)  # 16:00 EST
    assert (t_summer.hour, t_summer.minute) == (20, 0)  # 16:00 EDT

    nq_df = bundle.bars["NQ=F"]["1h"]
    expected_close_ns = int((ny_open + timedelta(hours=1)).timestamp() * 1_000_000_000)
    assert int(nq_df["ts_event"][0]) == expected_close_ns
    assert nq_df["open"][0] == pytest.approx(20_000.0)  # backfilled from close

    # Explicit invalid DataFrame missing timestamp column raises ValueError
    bad_ptf = ParquetTradFi({"^VIX": pl.DataFrame({"close": [18.0]})})
    with pytest.raises(ValueError, match="timestamp column"):
        bad_ptf.load_backtest(plan=None, timeframe="1d", symbols=["^VIX"])

    with pytest.raises(TypeError, match="directory path or symbol mapping"):
        ParquetTradFi(cast("Any", 123))


def test_yahoo_tradfi_mock_cache_malformed_and_smart_factory(tmp_path: Path) -> None:
    calls = {"n": 0}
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
        calls["n"] += 1
        if "BROKEN" in request.url.path:
            return httpx.Response(500, text="upstream error")
        if "EMPTY" in request.url.path:
            return httpx.Response(200, json={"chart": {"result": []}})
        return httpx.Response(200, json=payload)

    yt = YahooTradFi(
        ["^VIX", "BROKEN", "EMPTY"],
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_handler),
    )
    assert yt.capabilities().tradeable is False
    df = yt.fetch_symbol("^VIX", date(2026, 2, 1), date(2026, 2, 10))
    assert len(df) == 2
    assert (tmp_path / "vix_1d.parquet").is_file()
    assert calls["n"] == 1

    # Second fetch hits local parquet cache without firing HTTP
    df_cached = yt.fetch_symbol("^VIX", date(2026, 2, 1), date(2026, 2, 10))
    assert len(df_cached) == 2
    assert calls["n"] == 1

    # Intraday fetch shifts bar open timestamp by +1h to causal close
    df_1h = yt.fetch_symbol("^VIX", date(2026, 2, 1), date(2026, 2, 10), interval="1h")
    assert int(df_1h["ts_event"][0]) == (1770040800 + 3600) * 1_000_000_000

    # Malformed/empty chart payload returns empty frame cleanly
    assert yt.fetch_symbol("EMPTY", date(2026, 2, 1), date(2026, 2, 10)).is_empty()

    # fetch_latest isolates failing symbols and still returns healthy ones
    latest = yt.fetch_latest()
    assert "^VIX" in latest
    assert latest["^VIX"]["close"] == pytest.approx(19.2)
    assert "BROKEN" not in latest

    # Smart factory TradFi(...) routing & validation
    assert isinstance(TradFi(tmp_path), ParquetTradFi)
    assert isinstance(TradFi(symbols=["^VIX"]), YahooTradFi)
    with pytest.raises(ValueError, match="dir_or_map"):
        TradFi()
    with pytest.raises(ValueError, match="at least one symbol"):
        YahooTradFi([])


# ---------------------------------------------------------------------------
# 5. 188-Night HL-XYZ100-Fade-v1 Parity (v1A & v1B)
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

    core_short_3m = nt.all_of(poke_up, wick_short, push_short, book_short, sess_ok).tf("3m")
    core_long_3m = nt.all_of(poke_dn, wick_long, push_long, book_long, sess_ok).tf("3m")
    short_3m_close = nt.all_of(core_short_3m, nt.not_(core_short_3m.lag(1)))
    long_3m_close = nt.all_of(core_long_3m, nt.not_(core_long_3m.lag(1)))

    doi_6m_ok = (oi - oi.lag(6)) / oi.lag(6).clip(lower=1e-9) >= 0.0
    l1_60m_ok = ((bid_sz + ask_sz).median(61) * close) >= 100_000.0
    vix_ok = (close["^VIX"] / close["^VXN"]) <= 0.78

    enter_short = nt.all_of(short_3m_close, doi_6m_ok, premium > 0.0, l1_60m_ok, vix_ok)
    enter_long = nt.all_of(long_3m_close, doi_6m_ok, premium < 0.0, l1_60m_ok, vix_ok)

    assert LEGACY_DATA_DIR is not None and TRADFI_2026_DIR is not None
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


@pytest.mark.slow
@pytest.mark.skipif(
    not HAS_LEGACY_DATA,
    reason="Set NAUGHTY_LEGACY_DATA_DIR to local nq-absorption-fade/data cache",
)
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
    assert isinstance(res_a.stats(), dict)
    assert isinstance(res_a.monthly(), pl.DataFrame)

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
# 6. Live Paper Smoke Test Against Real Hyperliquid Mainnet
# ---------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("NAUGHTY_RUN_LIVE_TESTS"),
    reason="live mainnet smoke test (set NAUGHTY_RUN_LIVE_TESTS=1 to run)",
)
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
