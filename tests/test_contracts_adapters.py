"""Fixture-driven external boundary contract tests for exchange and reference adapters.

Covers:
1. Shared base helpers, HTTP retry/backoff, error hierarchy, causal alignment, resampling,
   tick synthesis, DST weeknight clock, secrets, and token-bucket pacing.
2. Hyperliquid adapter (presets, symbol resolution, REST/WS assetCtx parsing, universe
   discovery, listing cache, bulk live aux poller, Nautilus configs) and sub-minute
   trade-to-bar synthesizer (pure aggregator + Hypothesis invariants + chunked WS stream).
3. Binance Vision adapter (S3 XML listing, kline/funding CSV parsing, causal funding
   alignment, resampling, Parquet cache hit/miss/recovery/concurrency, Nautilus configs).
4. 0xArchive adapter (HTTP client, pagination, 1m fast-path vs raw tick/L1 path, 1h
   fast-path, barbell books & extended streams, local/persistent/consolidated caches,
   live REST aux poller, bulk warmup, and chunked liquidation WS stream).
5. TradFi data-only adapters (ParquetTradFi, YahooTradFi, TradFi smart factory).
"""

import asyncio
import io
import json
import logging
import math
import threading
import time
import zipfile
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nautilus_trader.adapters.binance import (
    BinanceEnvironment,
    BinanceMarginType,
    BinanceProductType,
    BinanceSpotMarketDataMode,
)
from nautilus_trader.adapters.hyperliquid import HyperliquidEnvironment
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import AggressorSide, InstrumentId, QuoteTick, TradeTick

import naughty.adapters.binance.adapter as binance_adapter_mod
import naughty.adapters.hyperliquid as hl_mod
import naughty.adapters.oxarchive as ox_mod
from naughty.adapters._http import (
    RetryPolicy,
    atomic_write_json,
    compute_retry_delay,
    parse_retry_after,
    request_with_retry,
)
from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    NY_TZ,
    AdapterAuthError,
    AdapterError,
    AdapterRequestError,
    BaseAdapter,
    LiquidationSide,
    LiquidationTick,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    align_series_backward,
    compute_impact_spread_bps,
    filter_and_dedup_trades,
    is_tradfi_reference_symbol,
    load_env_secret,
    parse_liquidation_row,
    parse_ts_ms,
    resample_enriched_bars,
    synthesize_ticks_from_bars,
    weeknight_session_close_ms,
)
from naughty.adapters.binance import (
    BINANCE_FEE_PRESETS,
    Binance,
    BinanceMarket,
    BinanceVision,
    align_binance_funding,
    build_binance_fee_presets,
    build_nautilus_binance_configs,
    canonical_binance_symbol,
    parse_binance_funding_csv,
    parse_binance_klines_csv,
    parse_s3_listing_xml,
    resample_binance_bars,
    resolve_binance_instrument_id,
    snap_funding_ts_ms,
)
from naughty.adapters.binance.cache import range_covered
from naughty.adapters.hyperliquid import (
    HYPERLIQUID_MAINNET_WS_URL,
    HYPERLIQUID_TESTNET_WS_URL,
    HLEnvironment,
    HLFeePreset,
    Hyperliquid,
    HyperliquidTradeBarAggregator,
    SynthesizedBar,
    build_hl_fee_presets,
    canonical_hl_coin,
    discover_hl_universe,
    fetch_hl_listing_timestamps_ms,
    is_sub_minute_timeframe,
    parse_all_dex_asset_ctx_entry,
    parse_asset_ctx_entry,
    resolve_hl_instrument_id,
)
from naughty.adapters.oxarchive import (
    BOOK_MAX_STALE_MS,
    CONSOLIDATED_1H_BARS_FILE,
    CONSOLIDATED_FUNDING_FILE,
    CONSOLIDATED_OI_IMPACT_FILE,
    OXARCHIVE_ALL_STREAMS,
    OXARCHIVE_LIVE_POLL_STREAMS,
    OXARCHIVE_VERSION,
    LiqBookLevel,
    LiqBookSnapshot,
    OxArchive,
    OxArchiveClient,
    OxArchiveLiveLiquidationStream,
    TriggerBookLevel,
    TriggerBookSnapshot,
    align_books_causal,
    can_use_1h_fast_path,
    compute_downstream_fuel,
    compute_trigger_skew,
    discover_consolidated_1h_symbols,
    has_consolidated_1h_cache,
    load_consolidated_1h_cache,
    parse_liq_book_snapshot,
    parse_trigger_book_snapshot,
)
from naughty.adapters.tradfi import ParquetTradFi, TradFi, YahooTradFi
from naughty.expr import bps
from naughty.runner.venues import Fees
from naughty.streams import AUX_RESAMPLE_AGG

MIN_MS = 60_000
HOUR_MS = 3_600_000
NS_PER_MS = 1_000_000
T0_MS = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)


# ---------------------------------------------------------------------------
# Shared lightweight recorded-fixture helpers (no live network)
# ---------------------------------------------------------------------------


def _utc_ms(y: int, m: int, d: int, hh: int = 0, mm: int = 0, ss: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=UTC).timestamp() * 1000)


def _noop_sleep(_secs: float) -> None:
    return


class _FakeWsConnection:
    """Scripted async WebSocket connection for deterministic WS contract tests."""

    def __init__(
        self,
        incoming: Sequence[str | Exception],
        sent_log: list[dict[str, Any]],
        *,
        hold_open: bool = True,
    ) -> None:
        self._incoming = list(incoming)
        self._sent_log = sent_log
        self._hold_open = hold_open

    async def __aenter__(self) -> _FakeWsConnection:
        return self

    async def __aexit__(self, *_: object) -> None:
        return

    async def send(self, payload: str) -> None:
        self._sent_log.append(json.loads(payload))

    async def recv(self) -> str:
        if self._incoming:
            nxt = self._incoming.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        if self._hold_open:
            await asyncio.sleep(5.0)
        raise TimeoutError


def _wait_until(pred: Callable[[], bool], *, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def _zip_bytes(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text.encode("utf-8"))
    return buf.getvalue()


def _s3_xml(
    keys: Sequence[str],
    *,
    truncated: bool = False,
    next_token: str | None = None,
    with_ns: bool = True,
) -> str:
    ns = ' xmlns="http://s3.amazonaws.com/doc/2006-03-01/"' if with_ns else ""
    body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    tok = f"<NextContinuationToken>{next_token}</NextContinuationToken>" if next_token else ""
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<ListBucketResult{ns}>"
        f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"
        f"{tok}{body}</ListBucketResult>"
    )


def _kline_csv(
    start_ms: int,
    n_bars: int,
    *,
    step_ms: int = MIN_MS,
    base_price: float = 100.0,
    with_header: bool = True,
    microseconds: bool = False,
    bom: bool = False,
) -> str:
    rows: list[str] = []
    if with_header:
        rows.append(
            "open_time,open,high,low,close,volume,close_time,quote_volume,"
            "count,taker_buy_volume,taker_buy_quote_volume,ignore"
        )
    mult = 1_000 if microseconds else 1
    for i in range(n_bars):
        open_t = (start_ms + i * step_ms) * mult
        close_t = (start_ms + (i + 1) * step_ms - 1) * mult
        px = base_price + float(i)
        rows.append(
            f"{open_t},{px:.2f},{px + 1.0:.2f},{px - 0.5:.2f},{px + 0.5:.2f},"
            f"10.0,{close_t},1000.0,5,5.0,500.0,0"
        )
    prefix = "\ufeff" if bom else ""
    return prefix + "\n".join(rows) + "\n"


def _funding_csv(
    rows: Sequence[tuple[int, float]],
    *,
    interval_hours: int | None = 8,
    with_header: bool = True,
) -> str:
    lines: list[str] = []
    if with_header:
        if interval_hours is None:
            lines.append("calc_time,last_funding_rate")
        else:
            lines.append("calc_time,funding_interval_hours,last_funding_rate")
    for ts_ms, rate in rows:
        if interval_hours is None:
            lines.append(f"{ts_ms},{rate:.8f}")
        else:
            lines.append(f"{ts_ms},{interval_hours},{rate:.8f}")
    return "\n".join(lines) + "\n"


# ===========================================================================
# 1. Shared Adapter Base, HTTP Retry/Backoff, Causal Alignment & Synthesis
# ===========================================================================


def test_adapter_error_hierarchy_abstract_base_and_secret_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert issubclass(AdapterAuthError, AdapterError)
    assert issubclass(AdapterAuthError, RuntimeError)
    assert issubclass(AdapterRequestError, AdapterError)
    assert issubclass(AdapterRequestError, RuntimeError)

    req_err = AdapterRequestError("boom", status_code=503, url="/v1/test")
    assert req_err.status_code == 503
    assert req_err.url == "/v1/test"

    with pytest.raises(TypeError, match="abstract"):
        cast("Any", BaseAdapter)()

    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n\nexport MY_TEST_SECRET="s3cr3t-value"\nOTHER=123\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("MY_TEST_SECRET", raising=False)
    monkeypatch.delenv("MY_TEST_PRIMARY", raising=False)
    assert load_env_secret(("MY_TEST_PRIMARY", "MY_TEST_SECRET"), env_file=env_file) == (
        "s3cr3t-value"
    )

    monkeypatch.setenv("MY_TEST_PRIMARY", "env-wins")
    assert load_env_secret(("MY_TEST_PRIMARY", "MY_TEST_SECRET"), env_file=env_file) == "env-wins"

    with pytest.raises(AdapterAuthError, match="Missing custom token") as exc_info:
        load_env_secret(
            ("ABSENT_KEY_A", "ABSENT_KEY_B"), env_file=tmp_path / "missing", label="custom token"
        )
    assert "s3cr3t-value" not in str(exc_info.value)


def test_http_retry_policy_retry_after_and_transport_handling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 1_750_000_000.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("   ") is None
    assert parse_retry_after("nan") is None
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("-2.5") == 0.0
    assert parse_retry_after("3.5") == pytest.approx(3.5)
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=now) == 0.0
    future_http_date = "Thu, 15 Jun 2034 12:00:00 GMT"
    parsed_future = parse_retry_after(future_http_date, now=now)
    assert parsed_future is not None and parsed_future > 0.0

    with pytest.raises(ValueError, match="retries"):
        RetryPolicy(retries=0)
    with pytest.raises(ValueError, match="retries"):
        RetryPolicy(retries=True)
    with pytest.raises(ValueError, match="delay bounds"):
        RetryPolicy(min_delay=5.0, max_delay=1.0)
    with pytest.raises(ValueError, match="jitter"):
        RetryPolicy(jitter=-0.1)

    policy = RetryPolicy(
        retries=3,
        status_backoff_factor=0.5,
        transport_backoff_factor=0.25,
        exponential=True,
        min_delay=0.1,
        max_delay=2.0,
    )
    assert compute_retry_delay(policy, 0, retry_after="99") == pytest.approx(2.0)
    assert compute_retry_delay(policy, 0, retry_after="0.01") == pytest.approx(0.1)
    assert compute_retry_delay(policy, 1, is_transport=True) == pytest.approx(0.5)

    sleeps: list[float] = []
    calls = {"n": 0}

    def _flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"}, text="slow down")
        if calls["n"] == 2:
            raise httpx.ConnectError("transient drop", request=request)
        return httpx.Response(200, json={"ok": True})

    with (
        caplog.at_level(logging.WARNING, logger="naughty.adapters.http"),
        httpx.Client(transport=httpx.MockTransport(_flaky)) as client,
    ):
        resp = request_with_retry(
            client,
            "GET",
            "https://example.test/data",
            policy=policy,
            sleeper=sleeps.append,
            service_label="TestSvc",
        )
    assert resp.json() == {"ok": True}
    assert calls["n"] == 3
    assert sleeps[0] == pytest.approx(1.25)
    assert sleeps[1] == pytest.approx(0.5)
    assert any("HTTP 429" in rec.message for rec in caplog.records)

    # Non-retryable 404 fails immediately without sleeping
    sleeps.clear()
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(404, text="not found"))
        ) as client,
        pytest.raises(AdapterRequestError) as exc_404,
    ):
        request_with_retry(
            client,
            "GET",
            "https://example.test/missing",
            policy=policy,
            sleeper=sleeps.append,
        )
    assert exc_404.value.status_code == 404
    assert sleeps == []

    # Exhausted transport errors raise structured AdapterRequestError
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("timeout", request=r))
            )
        ) as client,
        pytest.raises(AdapterRequestError, match="transport failure"),
    ):
        request_with_retry(
            client,
            "GET",
            "https://example.test/slow",
            policy=RetryPolicy(retries=2, min_delay=0.0, max_delay=0.1),
            sleeper=_noop_sleep,
        )


def test_causal_alignment_trade_dedup_liquidation_and_timestamp_parsing() -> None:
    # parse_ts_ms rejects bool, accepts int/float/numeric str/ISO-8601 (naive + Z)
    with pytest.raises(TypeError, match="bool"):
        parse_ts_ms(True)
    assert parse_ts_ms(1_700_000_000_000) == 1_700_000_000_000
    assert parse_ts_ms("1700000000000") == 1_700_000_000_000
    assert parse_ts_ms("2026-08-01T00:00:00Z") == T0_MS
    assert parse_ts_ms("2026-08-01T00:00:00") == T0_MS

    # Backward alignment blocks +1ms lookahead and handles unsorted snapshots
    boundaries = np.array([1000, 2000, 3000], dtype=np.int64)
    aligned = align_series_backward(
        np.array([2001, 1000, 2000], dtype=np.int64),
        np.array([999.0, 10.0, 20.0], dtype=np.float64),
        boundaries,
    )
    assert aligned.tolist() == pytest.approx([10.0, 20.0, 999.0])
    assert math.isnan(
        align_series_backward(
            np.array([1001], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            np.array([1000], dtype=np.int64),
        )[0]
    )
    with pytest.raises(ValueError, match="identical lengths"):
        align_series_backward(np.array([1000]), np.array([1.0, 2.0]), boundaries)

    # L1 orderbook causal alignment filters invalid rows and computes fresh coverage
    bounds = np.array([T0_MS + MIN_MS, T0_MS + 2 * MIN_MS], dtype=np.int64)
    ob_rows = [
        {
            "timestamp": T0_MS + 59_000,
            "bids": [{"px": 100.0, "sz": 5.0}],
            "asks": [{"px": 101.0, "sz": 4.0}],
        },
        {
            "timestamp": T0_MS + 60_001,
            "bids": [{"px": 200.0, "sz": 1.0}],
            "asks": [{"px": 201.0, "sz": 1.0}],
        },
        # Crossed book & negative size must be dropped
        {
            "timestamp": T0_MS + 119_000,
            "bids": [{"px": 105.0, "sz": 1.0}],
            "asks": [{"px": 104.0, "sz": 1.0}],
        },
        {
            "timestamp": T0_MS + 119_500,
            "bids": [{"px": 100.0, "sz": -1.0}],
            "asks": [{"px": 101.0, "sz": 1.0}],
        },
    ]
    b_px, a_px, b_sz, a_sz, cov = align_l1_orderbook_causal(ob_rows, bounds)
    assert b_px.tolist() == pytest.approx([100.0, 200.0])
    assert a_px.tolist() == pytest.approx([101.0, 201.0])
    assert b_sz.tolist() == pytest.approx([5.0, 1.0])
    assert a_sz.tolist() == pytest.approx([4.0, 1.0])
    assert cov == pytest.approx(1.0)

    # Trade dedup enforces crossed=True, [start, end), and (trade_id, order_id)
    trades = filter_and_dedup_trades(
        [
            {
                "timestamp": T0_MS + 5_000,
                "side": "B",
                "price": 101.0,
                "size": 2.0,
                "trade_id": 1,
                "order_id": 10,
                "crossed": True,
            },
            {
                "timestamp": T0_MS + 5_000,
                "side": "B",
                "price": 101.0,
                "size": 2.0,
                "trade_id": 1,
                "order_id": 10,
                "crossed": True,
            },  # dup
            {
                "timestamp": T0_MS + 6_000,
                "side": "A",
                "price": 99.0,
                "size": 3.0,
                "trade_id": 1,
                "order_id": 11,
                "crossed": True,
            },  # diff oid
            {
                "timestamp": T0_MS + 7_000,
                "side": "B",
                "price": 150.0,
                "size": 9.0,
                "trade_id": 2,
                "order_id": 12,
                "crossed": False,
            },  # maker
            {
                "timestamp": T0_MS + 2 * MIN_MS,
                "side": "B",
                "price": 200.0,
                "size": 5.0,
                "trade_id": 3,
                "order_id": 13,
                "crossed": True,
            },  # == end
        ],
        T0_MS,
        T0_MS + 2 * MIN_MS,
        require_crossed=True,
    )
    assert trades.height == 2
    hi, lo, buy_v, sell_v, vol = aggregate_trades_to_1m(trades, T0_MS, 2, np.array([100.0, 102.0]))
    assert hi.tolist() == pytest.approx([101.0, 102.0])
    assert lo.tolist() == pytest.approx([99.0, 102.0])
    assert buy_v.tolist() == pytest.approx([2.0, 0.0])
    assert sell_v.tolist() == pytest.approx([3.0, 0.0])
    assert vol.tolist() == pytest.approx([5.0, 0.0])

    # Liquidation side convention: short liq -> liq_buy_usd; long liq -> liq_sell_usd
    liq_buy, liq_sell = aggregate_liquidations_1m(
        [
            {
                "timestamp": T0_MS + 10_000,
                "symbol": "BTC",
                "side": "short",
                "price": 100.0,
                "size": 5.0,
            },
            {"timestamp": T0_MS + 20_000, "symbol": "BTC", "direction": "Close Long", "usd": 300.0},
            {
                "timestamp": T0_MS + 2 * MIN_MS,
                "symbol": "BTC",
                "side": "short",
                "usd": 999.0,
            },  # == end
            {"timestamp": T0_MS + 30_000, "symbol": "BTC", "side": "invalid", "usd": 100.0},
        ],
        T0_MS,
        2,
    )
    assert liq_buy.tolist() == pytest.approx([500.0, 0.0])
    assert liq_sell.tolist() == pytest.approx([300.0, 0.0])
    assert parse_liquidation_row(
        {"timestamp": T0_MS, "coin": "BTC", "side": "B", "notional_usd": 40.0}
    ) == (LiquidationTick(ts_ms=T0_MS, coin="BTC", side=LiquidationSide.SHORT, usd=40.0))


def test_resampling_tick_synthesis_dst_clock_and_token_bucket() -> None:
    # Resampling preserves OHLC, sums additive aux streams, takes last for state streams
    df_1m = pl.DataFrame(
        {
            "ts_event": [
                (T0_MS + MIN_MS) * NS_PER_MS,
                (T0_MS + 2 * MIN_MS) * NS_PER_MS,
                (T0_MS + 3 * MIN_MS) * NS_PER_MS,
            ],
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 105.0, 103.0],
            "low": [99.0, 100.0, 98.0],
            "close": [101.0, 102.0, 100.5],
            "volume": [10.0, 20.0, 30.0],
            "liq_buy_usd": [100.0, 200.0, 50.0],
            "force_cancels": [1.0, 2.0, 3.0],
            "oi": [500.0, 510.0, 520.0],
            "s3_trigger_skew_2pct": [0.1, 0.2, -0.3],
        }
    )
    df_3m = resample_enriched_bars(df_1m, "3m")
    assert df_3m.height == 1
    row = df_3m.row(0, named=True)
    assert row["ts_event"] == (T0_MS + 3 * MIN_MS) * NS_PER_MS
    assert (row["open"], row["high"], row["low"], row["close"]) == (100.0, 105.0, 98.0, 100.5)
    assert row["volume"] == pytest.approx(60.0)
    assert row["liq_buy_usd"] == pytest.approx(350.0)
    assert row["force_cancels"] == pytest.approx(6.0)
    assert row["oi"] == pytest.approx(520.0)
    assert row["s3_trigger_skew_2pct"] == pytest.approx(-0.3)

    with pytest.raises(ValueError, match="finer timeframe"):
        resample_enriched_bars(df_3m, "1m", source_timeframe="3m")

    # Tick synthesis: causal ts <= bar close, bullish vs bearish path, precision validation
    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    bar_df = pl.DataFrame(
        {
            "ts_event": [(T0_MS + MIN_MS) * NS_PER_MS, (T0_MS + 2 * MIN_MS) * NS_PER_MS],
            "open": [100.0, 105.0],
            "high": [106.0, 106.0],
            "low": [99.0, 101.0],
            "close": [105.0, 102.0],
            "volume": [40.0, 20.0],
            "spread": [0.2, 0.4],
            "bid_sz": [10.0, 8.0],
            "ask_sz": [12.0, 9.0],
        }
    )
    ticks = synthesize_ticks_from_bars(bar_df, inst_id, price_precision=2, size_precision=4)
    assert len(ticks) == 16  # 2 bars * 4 steps * (QuoteTick + TradeTick)
    quotes = [t for t in ticks if isinstance(t, QuoteTick)]
    trades = [t for t in ticks if isinstance(t, TradeTick)]
    assert all(float(q.ask_price) > float(q.bid_price) for q in quotes)
    assert all(t.ts_event <= bar_df["ts_event"][1] for t in ticks)
    # Bullish bar 0 visits O -> L -> H -> C; bearish bar 1 visits O -> H -> L -> C
    assert [float(t.price) for t in trades[:4]] == pytest.approx([100.0, 99.0, 106.0, 105.0])
    assert [float(t.price) for t in trades[4:]] == pytest.approx([105.0, 106.0, 101.0, 102.0])
    assert trades[1].aggressor_side == AggressorSide.SELL
    assert trades[5].aggressor_side == AggressorSide.BUY

    with pytest.raises(ValueError, match="price_precision"):
        synthesize_ticks_from_bars(bar_df, inst_id, price_precision=True)
    with pytest.raises(ValueError, match="price_precision"):
        synthesize_ticks_from_bars(bar_df, inst_id, price_precision=-1)

    # DST-aware weeknight session clock: EST (UTC-5) vs EDT (UTC-4)
    est_ms = weeknight_session_close_ms(date(2026, 1, 15), n_minutes=2)
    edt_ms = weeknight_session_close_ms(date(2026, 7, 15), n_minutes=2)
    assert int(est_ms[0]) == _utc_ms(2026, 1, 14, 21, 1)  # 16:00 EST = 21:00 UTC
    assert int(edt_ms[0]) == _utc_ms(2026, 7, 14, 20, 1)  # 16:00 EDT = 20:00 UTC

    # TokenBucket caps at max_rps and validates inputs
    bucket = TokenBucket(rate_per_sec=1000.0, capacity=2.0)
    assert bucket.rate == pytest.approx(MAX_ALLOWED_RPS)
    assert bucket.acquire(1.0) == 0.0
    with pytest.raises(ValueError, match="rate_per_sec"):
        TokenBucket(rate_per_sec=0.0)
    with pytest.raises(ValueError, match="capacity"):
        TokenBucket(rate_per_sec=1.0, capacity=-1.0)


# ===========================================================================
# 2. Hyperliquid Adapter & Sub-Minute Trade-to-Bar Synthesizer
# ===========================================================================


def test_hyperliquid_presets_symbol_resolution_asset_ctx_and_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    presets = build_hl_fee_presets()
    assert presets["conserv_tm"].maker < 0.0  # negative maker rebate
    assert presets["retail_tt"].taker == pytest.approx(bps(0.90))

    assert resolve_hl_instrument_id("BTC") == "BTC-USD-PERP.HYPERLIQUID"
    assert resolve_hl_instrument_id("XYZ100", hip3=True) == "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    assert resolve_hl_instrument_id("XYZ100", hip3=False) == "XYZ100-USD-PERP.HYPERLIQUID"
    assert resolve_hl_instrument_id("xyz:XYZ100-USD-PERP.HYPERLIQUID") == (
        "xyz:XYZ100-USD-PERP.HYPERLIQUID"
    )
    assert canonical_hl_coin("xyz:XYZ100-USD-PERP.HYPERLIQUID") == "xyz:XYZ100"
    assert canonical_hl_coin("ETH-USD-PERP") == "ETH"

    # REST and WS assetCtx parsing + impact spread bps ref precedence
    rest_parsed = parse_asset_ctx_entry(
        {
            "openInterest": "1250.5",
            "markPx": "101.0",
            "oraclePx": "100.0",
            "midPx": "100.5",
            "funding": "0.0001",
            "impactPxs": ["100.2", "100.8"],
        }
    )
    assert rest_parsed["oi"] == pytest.approx(1250.5)
    assert rest_parsed["premium"] == pytest.approx(0.01)  # derived (mark - oracle)/oracle
    assert rest_parsed["impact_bid"] == pytest.approx(100.2)
    assert rest_parsed["impact_ask"] == pytest.approx(100.8)
    assert rest_parsed["impact_spread_bps"] == pytest.approx((0.6 / 100.5) * 1e4)

    ws_parsed = parse_all_dex_asset_ctx_entry(
        {
            "open_interest": 500.0,
            "mark_price": 200.0,
            "oracle_price": 200.0,
            "funding_rate": -0.0002,
            "impact_pxs": [199.5, 200.5],
        }
    )
    assert ws_parsed["oi"] == pytest.approx(500.0)
    assert ws_parsed["impact_spread_bps"] == pytest.approx((1.0 / 200.0) * 1e4)

    # Corrupt/zero/bool values are safely excluded; crossed impactPxs skips impact_spread_bps
    bad_parsed = parse_asset_ctx_entry(
        {"openInterest": True, "midPx": "0", "impactPxs": ["105", "100"]}
    )
    assert "oi" not in bad_parsed
    assert "mid_px" not in bad_parsed
    assert "impact_spread_bps" not in bad_parsed
    assert math.isnan(compute_impact_spread_bps(105.0, 100.0))

    # Adapter init validation, repr redaction, and Nautilus config builders
    with pytest.raises(ValueError, match="Unknown Hyperliquid fee_preset"):
        Hyperliquid(fee_preset=cast("Any", "nope"))
    with pytest.raises(ValueError, match="environment"):
        Hyperliquid(environment=cast("Any", "staging"))

    hl = Hyperliquid(
        hip3=True,
        environment=HLEnvironment.TESTNET,
        fee_preset=HLFeePreset.CONSERV_TM,
        private_key="0xdeadbeefsecret",
    )
    assert "0xdeadbeefsecret" not in repr(hl)
    assert hl.ws_url == HYPERLIQUID_TESTNET_WS_URL
    assert hl.nautilus_environment == HyperliquidEnvironment.TESTNET
    assert hl.can_provide_symbol("BTC") is True
    assert hl.can_provide_symbol("^VIX") is False

    data_cfg = hl.build_data_client_config(http_timeout_secs=15)
    assert data_cfg.environment == HyperliquidEnvironment.TESTNET
    sbx_cfg = hl.build_sandbox_exec_config(capital=50_000.0)
    assert isinstance(sbx_cfg.fee_model, MakerTakerFeeModel)
    with pytest.raises(TypeError, match="Nautilus FeeModel"):
        hl.build_sandbox_exec_config(fee_model=cast("Any", "bad"))

    live_cfg = hl.build_live_exec_config()
    assert live_cfg.environment == HyperliquidEnvironment.TESTNET

    monkeypatch.delenv("HL_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HYPERLIQUID_PRIVATE_KEY", raising=False)
    hl_no_key = Hyperliquid(env_file=tmp_path / "missing.env")
    with pytest.raises(AdapterAuthError):
        hl_no_key.build_live_exec_config()

    # Regression: empty traded_symbols with tradable_symbols=None must not raise TypeError
    plan_empty = SimpleNamespace(traded_symbols=(), tradable_symbols=None)
    bundle = hl.load_backtest(plan_empty, timeframe="1h")
    assert bundle is not None and bundle.instruments == {}


def test_hyperliquid_universe_listing_cache_bulk_aux_and_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[dict[str, Any]] = []
    # Build 210 core coins + 2 HIP-3 coins
    core_meta = [{"name": f"COIN{i:03d}"} for i in range(210)] + [
        {"name": "DEAD", "isDelisted": True}
    ]
    core_ctxs = [
        {
            "dayNtlVlm": str(1_000_000.0 + i * 100.0),
            "midPx": str(10.0 + i * 0.1),
            "markPx": str(10.0 + i * 0.1),
            "oraclePx": str(10.0 + i * 0.1),
            "openInterest": str(500.0 + i),
            "impactPxs": [str(9.99 + i * 0.1), str(10.01 + i * 0.1)],
        }
        for i in range(210)
    ] + [{"dayNtlVlm": "999999999"}]

    hip3_meta = [{"name": "xyz:XYZ100"}]
    hip3_ctxs = [
        {
            "dayNtlVlm": "50000000",
            "midPx": "20000.0",
            "markPx": "20000.0",
            "oraclePx": "19990.0",
            "openInterest": "1200.0",
            "impactPxs": ["19995.0", "20005.0"],
        }
    ]

    flaky_once = {"done": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posts.append(body)
        req_type = body.get("type")
        if req_type == "metaAndAssetCtxs":
            if not flaky_once["done"]:
                flaky_once["done"] = True
                return httpx.Response(503, text="busy")
            if body.get("dex") == "xyz":
                return httpx.Response(200, json=[{"universe": hip3_meta}, hip3_ctxs])
            return httpx.Response(200, json=[{"universe": core_meta}, core_ctxs])
        if req_type == "meta":
            return httpx.Response(
                200, json={"universe": [*core_meta[:3], {"name": "DEAD", "isDelisted": True}]}
            )
        if req_type == "candleSnapshot":
            coin = body["req"]["coin"]
            ts = 1_700_000_000_000 if coin == "BTC" else 1_710_000_000_000
            return httpx.Response(200, json=[{"t": ts + 86_400_000}, {"t": ts}])
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)

    # Universe discovery with retry, delisted filtering, HIP-3 inclusion, and top_n
    top3 = discover_hl_universe(
        top_n=3,
        min_day_ntl_vlm=1_000_000.0,
        include_hip3=True,
        exclude=("COIN209",),
        transport=transport,
        sleeper=_noop_sleep,
    )
    assert top3 == ["xyz:XYZ100", "COIN208", "COIN207"]

    # 210 core coins polled in ONE single POST via poll_live_aux
    posts.clear()
    with Hyperliquid(hip3=False, transport=transport, sleeper=_noop_sleep) as hl:
        polled = hl.poll_live_aux(
            [f"COIN{i:03d}" for i in range(210)],
            frozenset({"mid_px", "impact_bid", "impact_ask", "impact_spread_bps"}),
        )
        assert len(polled) == 210
        assert len(posts) == 1
        assert polled["COIN000"]["impact_spread_bps"] == pytest.approx((0.02 / 10.0) * 1e4)

        # fetch_perp_universe via DI transport skips delisted
        assert hl.fetch_perp_universe(exclude=("COIN001",)) == ["COIN000", "COIN002"]

    # Listing timestamps cache: first call fetches BTC+ETH, second call hits cache (0 HTTP)
    posts.clear()
    cache_file = tmp_path / "listings.json"
    res1 = fetch_hl_listing_timestamps_ms(
        ["BTC", "ETH-USD-PERP.HYPERLIQUID"],
        cache_path=cache_file,
        transport=transport,
        sleeper=_noop_sleep,
    )
    assert res1 == {"BTC": 1_700_000_000_000, "ETH": 1_710_000_000_000}
    assert len(posts) == 2

    posts.clear()
    res2 = fetch_hl_listing_timestamps_ms(
        ["BTC", "ETH"], cache_path=cache_file, transport=transport, sleeper=_noop_sleep
    )
    assert res2 == res1 and posts == []

    # Corrupt cache file recovers cleanly
    cache_file.write_text("{corrupt", encoding="utf-8")
    res3 = fetch_hl_listing_timestamps_ms(
        ["BTC"], cache_path=cache_file, transport=transport, sleeper=_noop_sleep
    )
    assert res3 == {"BTC": 1_700_000_000_000}

    # Nautilus HTTP client fallback works even inside a running asyncio event loop
    class _FakeNtHttpClient:
        def __init__(self, *, environment: Any, timeout_secs: int) -> None:
            del environment, timeout_secs

        async def load_instrument_definitions(self, **_kwargs: Any) -> list[Any]:
            await asyncio.sleep(0)
            return [
                SimpleNamespace(id=InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")),
                SimpleNamespace(id=InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")),
            ]

    monkeypatch.setattr(hl_mod, "HyperliquidHttpClient", _FakeNtHttpClient)

    async def _inside_loop() -> list[str]:
        return Hyperliquid(hip3=False).fetch_perp_universe()

    assert asyncio.run(_inside_loop()) == ["BTC"]


def test_hl_trade_bar_aggregator_exact_buckets_late_dedup_and_flush() -> None:
    assert is_sub_minute_timeframe("5s") is True
    assert is_sub_minute_timeframe("30s") is True
    assert is_sub_minute_timeframe("1m") is False
    assert HYPERLIQUID_MAINNET_WS_URL.startswith("wss://")

    agg = HyperliquidTradeBarAggregator("5s")
    t0 = 1_750_000_000_000  # divisible by 5_000 ms

    # Ingest 3 trades in bucket [t0, t0+5s), plus duplicate tid and malformed rows
    emitted = agg.ingest_ws_message(
        {
            "channel": "trades",
            "data": [
                {
                    "coin": "BTC",
                    "px": "100.0",
                    "sz": "2.0",
                    "side": "B",
                    "time": t0 + 100,
                    "tid": 1,
                },
                {
                    "coin": "BTC",
                    "px": "105.0",
                    "sz": "1.0",
                    "side": "A",
                    "time": t0 + 500,
                    "tid": 2,
                },
                {
                    "coin": "BTC",
                    "px": "105.0",
                    "sz": "1.0",
                    "side": "A",
                    "time": t0 + 500,
                    "tid": 2,
                },  # dup
                {
                    "coin": "BTC",
                    "px": "98.0",
                    "sz": "3.0",
                    "side": "B",
                    "time": t0 + 4999,
                    "tid": 3,
                },
                {
                    "coin": "BTC",
                    "px": "-1",
                    "sz": "1.0",
                    "side": "B",
                    "time": t0 + 1000,
                },  # invalid px
                {
                    "coin": "BTC",
                    "px": "100",
                    "sz": "1.0",
                    "side": "X",
                    "time": t0 + 1000,
                },  # invalid side
            ],
        }
    )
    assert emitted == []
    assert agg.duplicate_trades_dropped == 1
    assert agg.next_flush_deadline_ns() == (t0 + 5_000) * NS_PER_MS

    # Trade in next bucket rolls over and emits exact causal bar
    closed = agg.ingest_trade(
        coin="BTC", price=101.0, size=1.0, side="B", ts_ns=(t0 + 5_000) * NS_PER_MS, tid=4
    )
    assert len(closed) == 1
    bar = closed[0]
    assert bar == SynthesizedBar(
        coin="BTC",
        ts_event=(t0 + 5_000) * NS_PER_MS,
        open=100.0,
        high=105.0,
        low=98.0,
        close=98.0,
        volume=6.0,
        quote_vol=200.0 + 105.0 + 294.0,
        buy_vol=200.0 + 294.0,
        sell_vol=105.0,
        trade_count=3,
    )
    assert bar.aux_dict() == {
        "quote_vol": pytest.approx(599.0),
        "buy_vol": pytest.approx(494.0),
        "sell_vol": pytest.approx(105.0),
    }

    # Late trade belonging to already-closed bucket is dropped without corrupting state
    assert (
        agg.ingest_trade(
            coin="BTC", price=50.0, size=10.0, side="A", ts_ns=(t0 + 2_000) * NS_PER_MS, tid=99
        )
        == []
    )
    assert agg.late_trades_dropped == 1

    # Wall-clock flush emits quiet open bucket exactly once
    flushed = agg.flush_closed((t0 + 10_000) * NS_PER_MS)
    assert len(flushed) == 1 and flushed[0].ts_event == (t0 + 10_000) * NS_PER_MS
    assert agg.flush_closed((t0 + 15_000) * NS_PER_MS) == []
    assert agg.bars_emitted == 2

    agg.reset()
    assert agg.bars_emitted == 0 and agg.trades_processed == 0


@settings(max_examples=25, deadline=None)
@given(
    trades=st.lists(
        st.tuples(
            st.sampled_from(["BTC", "ETH"]),
            st.integers(min_value=0, max_value=24_999),
            st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.001, max_value=100.0, allow_nan=False, allow_infinity=False),
            st.sampled_from(["B", "A"]),
        ),
        min_size=1,
        max_size=40,
    )
)
def test_hl_trade_bar_aggregator_ohlcv_and_volume_conservation_property(
    trades: list[tuple[str, int, float, float, str]],
) -> None:
    agg = HyperliquidTradeBarAggregator("5s")
    base_ms = 1_750_000_000_000
    # Feed sorted by timestamp (simulating ordered trade feed)
    ordered = sorted(trades, key=lambda r: r[1])
    emitted: list[SynthesizedBar] = []
    for idx, (coin, offset_ms, px, sz, side) in enumerate(ordered):
        emitted.extend(
            agg.ingest_trade(
                coin=coin,
                price=px,
                size=sz,
                side=side,
                ts_ns=(base_ms + offset_ms) * NS_PER_MS,
                tid=idx + 1,
            )
        )
    emitted.extend(agg.flush_closed((base_ms + 30_000) * NS_PER_MS))

    last_ts: dict[str, int] = {}
    for bar in emitted:
        assert bar.low <= bar.open <= bar.high
        assert bar.low <= bar.close <= bar.high
        assert bar.volume > 0.0
        assert bar.quote_vol == pytest.approx(bar.buy_vol + bar.sell_vol, rel=1e-9)
        assert bar.ts_event % (5_000 * NS_PER_MS) == 0
        if bar.coin in last_ts:
            assert bar.ts_event > last_ts[bar.coin]
        last_ts[bar.coin] = bar.ts_event

    assert sum(b.volume for b in emitted) == pytest.approx(
        sum(sz for _, _, _, sz, _ in ordered), rel=1e-9
    )
    assert sum(b.trade_count for b in emitted) == len(ordered)


def test_hl_live_trade_bar_stream_chunking_timer_flush_and_reconnect() -> None:
    sent_subs: list[dict[str, Any]] = []
    statuses: list[tuple[str, dict[str, Any]]] = []
    t0_ms = 1_750_000_000_000
    clock_state = {"now_ns": (t0_ms + 2_000) * NS_PER_MS}
    conn_attempt = {"n": 0}

    def _ws_connect(_url: str, **_kwargs: Any) -> _FakeWsConnection:
        conn_attempt["n"] += 1
        if conn_attempt["n"] == 1:
            return _FakeWsConnection(
                [
                    json.dumps(
                        {
                            "channel": "trades",
                            "data": [
                                {
                                    "coin": "BTC",
                                    "px": "50000",
                                    "sz": "0.5",
                                    "side": "B",
                                    "time": t0_ms + 1000,
                                    "tid": 1,
                                }
                            ],
                        }
                    ),
                    ConnectionResetError("simulated drop"),
                ],
                sent_subs,
            )
        return _FakeWsConnection(
            [
                json.dumps(
                    {
                        "channel": "trades",
                        "data": [
                            {
                                "coin": "ETH",
                                "px": "3000",
                                "sz": "2.0",
                                "side": "A",
                                "time": t0_ms + 1200,
                                "tid": 2,
                            }
                        ],
                    }
                )
            ],
            sent_subs,
        )

    hl = Hyperliquid(hip3=False)
    stream = hl.build_trade_bar_stream(
        ["BTC-USD-PERP.HYPERLIQUID", "ETH", "SOL"],
        timeframe="5s",
        max_symbols_per_ws=2,
        flush_grace_secs=0.0,
        flush_poll_secs=0.02,
        reconnect_initial_secs=0.02,
        reconnect_max_secs=0.05,
        on_status=lambda conn, ev: statuses.append((conn, ev)),
        ws_connect=_ws_connect,
        clock_ns=lambda: clock_state["now_ns"],
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",))

    with stream:
        assert _wait_until(lambda: stream.trades_processed >= 2 and stream.reconnect_count >= 1)
        clock_state["now_ns"] = (t0_ms + 6_000) * NS_PER_MS
        assert _wait_until(lambda: stream.bars_emitted >= 2)
        bars = stream.drain()

    assert [b.coin for b in bars] == ["BTC", "ETH"]
    assert all(b.ts_event == (t0_ms + 5_000) * NS_PER_MS for b in bars)
    sub_coins = [
        m["subscription"]["coin"]
        for m in sent_subs
        if m.get("method") == "subscribe" and m.get("subscription", {}).get("type") == "trades"
    ]
    assert {"BTC", "ETH", "SOL"}.issubset(set(sub_coins))
    assert any(ev.get("type") == "disconnected" for _, ev in statuses)


# ===========================================================================
# 3. Binance Vision Adapter (Parsers, Funding Alignment, Cache, Configs)
# ===========================================================================


def test_binance_parsers_funding_alignment_resampling_and_configs() -> None:
    # S3 XML listing: namespaces, skips .CHECKSUM, pagination token, malformed XML error
    xml_page = _s3_xml(
        [
            "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip.CHECKSUM",
            "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip",
            "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip",
        ],
        truncated=True,
        next_token="tok-2",
    )
    keys, nxt = parse_s3_listing_xml(xml_page)
    assert keys == [
        "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip",
        "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip",
    ]
    assert nxt == "tok-2"
    with pytest.raises(AdapterError, match="Malformed"):
        parse_s3_listing_xml("<broken")

    # Kline CSV: header/headerless, BOM, ms & us timestamps, integer-prefix schema override
    t0 = _utc_ms(2026, 1, 1, 0, 0)
    df_ms = parse_binance_klines_csv(_kline_csv(t0, 3, bom=True).encode("utf-8"), timeframe="1m")
    df_us = parse_binance_klines_csv(
        _kline_csv(t0, 3, with_header=False, microseconds=True).encode("utf-8"), timeframe="1m"
    )
    assert df_ms["ts_event"].to_list() == df_us["ts_event"].to_list()
    assert df_ms["ts_event"][0] == (t0 + MIN_MS) * NS_PER_MS  # shifted to causal bar close

    # 105 integer-looking zeros followed by 0.5 float & one zero-close row filtered out
    int_prefix_rows = [
        f"{t0 + i * MIN_MS},100,101,99,{'0' if i == 109 else '100'},"
        f"{'0' if i < 105 else '0.5'},{t0 + (i + 1) * MIN_MS - 1},0,0,0,0,0"
        for i in range(110)
    ]
    df_pref = parse_binance_klines_csv("\n".join(int_prefix_rows).encode("utf-8"), timeframe="1m")
    assert df_pref.height == 109 and df_pref["volume"][-1] == pytest.approx(0.5)
    assert parse_binance_klines_csv(b"", timeframe="1m").is_empty()
    with pytest.raises(AdapterError, match="at least 6 columns"):
        parse_binance_klines_csv(b"1,2,3\n", timeframe="1m")

    # Funding CSV: 2-col & 3-col, minute snapping, 1st-of-month 00:00 no spillover, 1d parity
    assert snap_funding_ts_ms(t0 + 12) == t0
    assert snap_funding_ts_ms(t0 + 59_990) == t0 + MIN_MS

    df_1m_day = parse_binance_klines_csv(_kline_csv(t0, 1440).encode("utf-8"), timeframe="1m")
    df_1d_day = parse_binance_klines_csv(
        _kline_csv(t0, 1, step_ms=24 * HOUR_MS).encode("utf-8"), timeframe="1d"
    )
    f_df = parse_binance_funding_csv(
        _funding_csv(
            [
                (t0 + 3, 0.0005),  # exact 00:00Z prior boundary -> ffill only, no settle on bar 0
                (t0 + 8 * HOUR_MS + 1, 0.0001),
                (t0 + 16 * HOUR_MS + 2, 0.0002),
                (t0 + 24 * HOUR_MS + 1, 0.0003),
            ],
            interval_hours=None,
        ).encode("utf-8")
    )
    aligned_1m = align_binance_funding(df_1m_day, f_df, timeframe="1m")
    assert aligned_1m["funding"][0] == pytest.approx(0.0005)
    assert aligned_1m["funding_settlement"][0] == pytest.approx(0.0)
    assert aligned_1m["funding_settlement"].sum() == pytest.approx(0.0006)

    # 1m->1d resample matches native 1d alignment
    res_1d = resample_binance_bars(aligned_1m, source_timeframe="1m", target_timeframe="1d")
    aligned_1d = align_binance_funding(df_1d_day, f_df, timeframe="1d")
    assert res_1d["ts_event"].to_list() == aligned_1d["ts_event"].to_list()
    assert res_1d["funding_settlement"][0] == pytest.approx(aligned_1d["funding_settlement"][0])
    assert res_1d["funding"][0] == pytest.approx(aligned_1d["funding"][0])

    # Interior sub-5m gap recovery <= 5m vs 5m bar open no-spillover
    t_04 = _utc_ms(2026, 1, 1, 4, 0)
    f_04 = pl.DataFrame({"ts_event": [t_04 * NS_PER_MS], "funding_rate": [0.0004]})
    bars_5m = pl.DataFrame(
        {
            "ts_event": [(t_04 - 5 * MIN_MS) * NS_PER_MS, (t_04 + 5 * MIN_MS) * NS_PER_MS],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, 100.0],
            "volume": [1.0, 1.0],
        }
    )
    a_5m = align_binance_funding(bars_5m, f_04, timeframe="5m")
    assert a_5m["funding_settlement"].to_list() == pytest.approx([0.0, 0.0])
    assert a_5m["funding"][1] == pytest.approx(0.0004)

    # Monday-anchored weekly resampling drops trailing partial week
    mon = _utc_ms(2026, 1, 5, 0, 0)  # 2026-01-05 is Monday
    df_10d = parse_binance_klines_csv(
        _kline_csv(mon, 10, step_ms=24 * HOUR_MS).encode("utf-8"), timeframe="1d"
    )
    df_1w = resample_binance_bars(df_10d, source_timeframe="1d", target_timeframe="1w")
    assert df_1w.height == 1
    assert df_1w["ts_event"][0] == (mon + 7 * 24 * HOUR_MS) * NS_PER_MS

    # Symbol normalization, fee presets, and Nautilus config helpers
    assert BinanceVision is Binance
    assert canonical_binance_symbol("btcusdt-perp.binance") == "BTCUSDT"
    assert resolve_binance_instrument_id("BTCUSDT", market="usdm") == "BTCUSDT-PERP.BINANCE"
    assert resolve_binance_instrument_id("BTCUSDT", market="spot") == "BTCUSDT.BINANCE"
    assert resolve_binance_instrument_id("BTCUSD_PERP", market="coinm") == "BTCUSD_PERP.BINANCE"
    assert build_binance_fee_presets()["tradfi_perp"].maker == 0.0
    assert "usdm" in BINANCE_FEE_PRESETS

    cfgs = build_nautilus_binance_configs(
        market=BinanceMarket.USDM,
        environment="testnet",
        max_retries=4,
        use_usdm_raw_trades=True,
        futures_leverages={"BTCUSDT": 5},
        futures_margin_types={"BTCUSDT": BinanceMarginType.ISOLATED},
    )
    assert cfgs.data.product_type == BinanceProductType.USD_M
    assert cfgs.data.environment == BinanceEnvironment.TESTNET
    assert cfgs.data.max_retries == 4
    assert cfgs.data.use_usdm_raw_trades is True
    assert cfgs.execution.futures_leverages == {"BTCUSDT": 5}

    spot_cfgs = build_nautilus_binance_configs(market=BinanceMarket.SPOT, environment="live")
    assert spot_cfgs.data.product_type == BinanceProductType.SPOT
    assert spot_cfgs.data.environment == BinanceEnvironment.LIVE

    us_spot = build_nautilus_binance_configs(market=BinanceMarket.SPOT, us=True)
    assert us_spot.data.product_type == BinanceProductType.SPOT
    assert us_spot.data.us is True
    assert us_spot.data.spot_market_data_mode == BinanceSpotMarketDataMode.Json
    assert us_spot.execution.us is True

    us_spot_adapter = Binance(market="spot").build_nautilus_configs(us=True)
    assert us_spot_adapter.data.us is True
    assert us_spot_adapter.data.spot_market_data_mode == BinanceSpotMarketDataMode.Json

    with pytest.raises(ValueError, match="Spot"):
        build_nautilus_binance_configs(market=BinanceMarket.USDM, us=True)

    coinm_cfgs = build_nautilus_binance_configs(market=BinanceMarket.COINM, environment="demo")
    assert coinm_cfgs.data.product_type == BinanceProductType.COIN_M
    assert coinm_cfgs.data.environment == BinanceEnvironment.DEMO


def test_binance_cache_hit_miss_recovery_concurrency_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jan_ms = _utc_ms(2026, 1, 1, 0, 0)
    feb_ms = _utc_ms(2026, 2, 1, 0, 0)
    um = "data/futures/um"
    k_jan = f"{um}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"
    k_feb = f"{um}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip"
    k_mar_d1 = f"{um}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-03-01.zip"
    f_jan = f"{um}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-01.zip"
    f_feb = f"{um}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-02.zip"

    zips = {
        k_jan: _zip_bytes("jan.csv", _kline_csv(jan_ms, 15, base_price=90_000.0)),
        k_feb: _zip_bytes("feb.csv", _kline_csv(feb_ms, 15, base_price=95_000.0)),
        k_mar_d1: _zip_bytes(
            "mar1.csv", _kline_csv(_utc_ms(2026, 3, 1, 0, 0), 5, base_price=96_000.0)
        ),
        f_jan: _zip_bytes("fjan.csv", _funding_csv([(jan_ms + 8 * HOUR_MS, 0.0001)])),
        f_feb: _zip_bytes("ffeb.csv", _funding_csv([(feb_ms + 8 * HOUR_MS, 0.0002)])),
    }
    published = {"feb_f": False}
    http_log: list[str] = []

    def _transport_fn(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        http_log.append(url)
        if request.url.params.get("list-type") == "2":
            prefix = request.url.params["prefix"]
            token = request.url.params.get("continuation-token")
            if prefix == f"{um}/monthly/klines/BTCUSDT/1m/":
                # Multi-page S3 continuation pagination across Jan and Feb keys
                if token is None:
                    return httpx.Response(
                        200, text=_s3_xml([k_jan], truncated=True, next_token="page-2")
                    )
                return httpx.Response(200, text=_s3_xml([k_feb], truncated=False))
            if prefix == f"{um}/daily/klines/BTCUSDT/1m/":
                # Daily file inside Jan (covered by monthly) must be skipped; Mar 1 included
                return httpx.Response(
                    200,
                    text=_s3_xml(
                        [f"{um}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01-15.zip", k_mar_d1]
                    ),
                )
            if prefix == f"{um}/monthly/fundingRate/BTCUSDT/":
                f_keys = [f_jan, f_feb] if published["feb_f"] else [f_jan]
                return httpx.Response(200, text=_s3_xml(f_keys))
            return httpx.Response(404)
        key = request.url.path.lstrip("/")
        if key in zips:
            return httpx.Response(200, content=zips[key])
        return httpx.Response(404)

    cache_dir = tmp_path / "binance_cache"
    with Binance(
        market="usdm",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(_transport_fn),
        sleeper=_noop_sleep,
    ) as bn:
        # Cold load Jan, then Feb -> incremental cache
        b_jan = bn.load_bars("BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-01-31")
        assert b_jan.bars["BTCUSDT"]["1m"].height == 15
        b_feb = bn.load_bars("BTCUSDT", timeframe="1m", start="2026-02-01", end="2026-02-28")
        assert b_feb.bars["BTCUSDT"]["1m"].height == 15

        # Newly published Feb funding triggers funding fetch while Jan..Feb klines stay cached
        published["feb_f"] = True
        http_log.clear()
        b_all = bn.load_bars("BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-02-28")
        assert b_all.bars["BTCUSDT"]["1m"].height == 30
        assert any("fundingRate" in u for u in http_log)
        assert not any("klines" in u for u in http_log)

        # Warm sub-range & coarser 5m resample reuse 1m cache with ZERO HTTP calls
        http_log.clear()
        b_5m = bn.load_bars("BTCUSDT", timeframe="5m", start="2026-01-01", end="2026-02-15")
        assert b_5m.bars["BTCUSDT"]["5m"].height == 6 and http_log == []

        # Daily archives fetch only months missing from monthly (Mar 1), skipping Jan 15 daily
        http_log.clear()
        b_daily = bn.load_bars(
            "BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-03-01", include_daily=True
        )
        assert b_daily.bars["BTCUSDT"]["1m"].height == 35
        assert any("2026-03-01.zip" in u for u in http_log)
        assert not any("2026-01-15.zip" in u for u in http_log)

        # Recovery: unlinked parquet or corrupt meta forces clean re-fetch
        pq_path = cache_dir / "klines" / "BTCUSDT_1m.parquet"
        meta_path = cache_dir / "klines" / "BTCUSDT_1m.meta.json"
        pq_path.unlink()
        http_log.clear()
        assert (
            bn.load_bars("BTCUSDT", start="2026-01-01", end="2026-01-31")
            .bars["BTCUSDT"]["1m"]
            .height
            == 15
        )
        assert http_log

        meta_path.write_text("{corrupt", encoding="utf-8")
        http_log.clear()
        assert bn.load_bars("BTCUSDT").bars["BTCUSDT"]["1m"].height == 30 and http_log

        # Concurrent reads against same cache key stay consistent
        errs: list[Exception] = []

        def _worker() -> None:
            try:
                assert (
                    bn.load_bars("BTCUSDT", start="2026-01-01", end="2026-02-28")
                    .bars["BTCUSDT"]["1m"]
                    .height
                    == 30
                )
            except Exception as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errs == []

        # Input validation guards
        with pytest.raises(ValueError, match="at least one symbol"):
            bn.load_bars([])
        with pytest.raises(ValueError, match="minimum supported timeframe"):
            bn.load_bars("BTCUSDT", timeframe="5s")
        with pytest.raises(ValueError, match="must be <="):
            bn.load_bars("BTCUSDT", start="2026-02-01", end="2026-01-01")
        with pytest.raises(ValueError, match="Invalid Binance symbol"):
            bn.load_bars("../etc/passwd")

    # Unbounded cache coverage expires on next UTC day
    entries = [
        {"start": None, "end": "2026-01-31", "daily": False, "unbounded_as_of": "2026-02-15"}
    ]
    assert (
        range_covered(
            entries, req_start=None, req_end=None, require_daily=False, today=date(2026, 2, 15)
        )
        is True
    )
    assert (
        range_covered(
            entries, req_start=None, req_end=None, require_daily=False, today=date(2026, 2, 16)
        )
        is False
    )

    # Spot disables funding; corrupt zip raises AdapterError; init guards
    with pytest.raises(ValueError, match="not both"):
        Binance(fees=Fees(maker=0.0, taker=0.0), fee_preset="usdm")
    with pytest.raises(ValueError, match="market"):
        Binance(market=cast("Any", "invalid"))
    with pytest.raises(ValueError, match="timeout_s"):
        Binance(timeout_s=0.0)
    with pytest.raises(TypeError, match="Fees instance"):
        Binance(fees=cast("Any", 0.001))

    spot = Binance(
        market="spot",
        cache_dir=tmp_path / "spot_cache",
        transport=httpx.MockTransport(
            lambda r: (
                httpx.Response(
                    200,
                    text=_s3_xml(["data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2026-01.zip"]),
                )
                if r.url.params.get("list-type") == "2"
                else httpx.Response(200, content=b"not-a-zip")
            )
        ),
        sleeper=_noop_sleep,
    )
    assert spot.include_funding is False
    with pytest.raises(AdapterError, match="Corrupt Binance Vision zip"):
        spot.load_bars("BTCUSDT", timeframe="1d", start="2026-01-01", end="2026-01-31")
    spot.close()

    # COIN-M uses data/futures/cm prefix and keeps funding enabled
    cm_key = "data/futures/cm/monthly/klines/BTCUSD_PERP/1d/BTCUSD_PERP-1d-2026-01.zip"
    cm_zip = _zip_bytes("cm.csv", _kline_csv(jan_ms, 2, step_ms=24 * HOUR_MS))
    with Binance(
        market="coinm",
        cache_dir=tmp_path / "coinm_cache",
        transport=httpx.MockTransport(
            lambda r: (
                httpx.Response(200, text=_s3_xml([cm_key]))
                if r.url.params.get("list-type") == "2" and "klines" in r.url.params["prefix"]
                else (
                    httpx.Response(200, content=cm_zip)
                    if r.url.path.lstrip("/") == cm_key
                    else httpx.Response(404)
                )
            )
        ),
        sleeper=_noop_sleep,
    ) as cm:
        assert cm.include_funding is True
        b_cm = cm.load_bars("BTCUSD_PERP", timeframe="1d", start="2026-01-01", end="2026-01-31")
        assert b_cm.bars["BTCUSD_PERP"]["1d"].height == 2
        assert b_cm.instruments["BTCUSD_PERP"] == "BTCUSD_PERP.BINANCE"

    # Async load_nautilus_instruments delegates with single string load_id normalized to list
    captured_cfg: dict[str, Any] = {}

    async def _fake_load(cfg: Any) -> list[object]:
        captured_cfg["cfg"] = cfg
        return ["INST"]

    monkeypatch.setattr(binance_adapter_mod, "load_binance_instruments", _fake_load)
    res = asyncio.run(
        Binance(market="usdm").load_nautilus_instruments(load_ids="BTCUSDT-PERP.BINANCE")
    )
    assert res == ["INST"]
    assert captured_cfg["cfg"].instrument_provider.load_ids == ["BTCUSDT-PERP.BINANCE"]


# ===========================================================================
# 4. 0xArchive Client, Fast-Path 1m/1h, Barbell Books, Caches & Live WS
# ===========================================================================


def test_oxarchive_client_pagination_fast_vs_raw_zero_preservation_and_corrupt_json() -> None:
    t0 = T0_MS
    calls: list[tuple[str, bytes, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_path = request.url.raw_path
        params = dict(request.url.params)
        calls.append((path, raw_path, params))
        assert request.headers["X-API-Key"] == "secret-oxa-key"
        assert request.headers["0xArchive-Version"] == OXARCHIVE_VERSION

        # Cursor pagination test endpoint
        if path == "/v1/test/pages":
            cur = params.get("cursor")
            if cur is None:
                return httpx.Response(
                    200,
                    json={
                        "data": [{"timestamp": t0, "v": 1}],
                        "meta": {"next_cursor": "c2", "has_more": True},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [{"timestamp": t0 + 1000, "v": 2}],
                    "meta": {"next_cursor": "c2", "has_more": True},
                },
            )

        # Fast 1m candles with heterogeneous extra JSON metadata & bool corrupt cells
        if "/candles/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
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
                            "t": t0 + MIN_MS,
                            "open": 101.0,
                            "high": 104.0,
                            "low": 100.5,
                            "close": 103.0,
                            "volume": 25.0,
                            "x": [1, 2],
                        },
                        {"t": t0 + 2 * MIN_MS, "close": True, "x": "meta"},
                    ],
                    "meta": {"has_more": False},
                },
            )
        if "/openinterest/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0 + 30_000,
                            "open_interest": 0.0,
                            "oracle_price": 0.0,
                            "mark_price": 0.0,
                            "spread": True,
                            "x": {"k": 1},
                        },
                        {
                            "timestamp": t0 + 90_000,
                            "open_interest": 750.0,
                            "impact_bid_price": 102.5,
                            "impact_ask_price": 103.0,
                            "x": [3, 4],
                        },
                    ]
                },
            )
        if "/funding/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": t0 + 30_000, "premium": 0.0, "funding_rate": 0.0},
                        {"timestamp": t0 + 90_000, "premium": -0.0001, "funding_rate": 0.0002},
                    ]
                },
            )
        if path.endswith("/volume"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"t": t0, "short_usd": True, "long_usd": {"bad": 1}},
                        {"t": t0 + MIN_MS, "short_usd": 400.0, "long_usd": False},
                    ]
                },
            )
        if path.endswith("/flow"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"t": t0, "orders_force_canceled": True},
                        {"t": t0 + MIN_MS, "orders_force_canceled": 12.0},
                    ]
                },
            )
        if "/orderbook/" in path:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": t0 + 59_000,
                            "bids": [{"px": 100.0, "sz": 4.0}],
                            "asks": [{"px": 101.0, "sz": 6.0}],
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
                            "timestamp": t0 + 10_000,
                            "side": "B",
                            "price": 100.8,
                            "size": 3.0,
                            "trade_id": 1,
                            "order_id": 10,
                            "crossed": True,
                        }
                    ]
                },
            )
        if "/liquidations/" in path and not path.endswith("/volume"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": t0 + 15_000, "side": "short", "price": 100.0, "size": 2.0},
                        {"timestamp": t0 + 25_000, "side": "long", "usd": 150.0},
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="secret-oxa-key",
        transport=httpx.MockTransport(_handler),
        retries=1,
        sleeper=_noop_sleep,
    ) as client:
        assert "secret-oxa-key" not in repr(client)
        assert hasattr(ox_mod, "time") and callable(ox_mod.time.sleep)

        # Duplicate cursor guard terminates pagination cleanly
        paged = client.fetch_paginated("/v1/test/pages", t0, t0 + 10_000, limit=1)
        assert [r["v"] for r in paged] == [1, 2]

        # Fast 1m path skips /orderbook/ & /trades/, routes HIP-3, keeps 0.0, rejects bools
        calls.clear()
        req = frozenset(
            {
                "oi",
                "oracle_px",
                "mark_px",
                "spread",
                "funding",
                "premium",
                "liq_buy_usd",
                "liq_sell_usd",
                "force_cancels",
            }
        )
        df = client.fetch_enriched_window("xyz:XYZ100", t0, t0 + 3 * MIN_MS, required_streams=req)
        paths_hit = [p for p, _, _ in calls]
        raw_paths_hit = [rp for _, rp, _ in calls]
        assert any(b"/v1/hyperliquid/hip3/candles/xyz%3AXYZ100" in rp for rp in raw_paths_hit)
        assert not any("/orderbook/" in p or "/trades/" in p for p in paths_hit)
        # Half-open end bound sends end_ms - 1 for candle/volume/flow
        candle_ends = [int(pr["end"]) for p, _, pr in calls if "/candles/" in p]
        assert candle_ends == [t0 + 3 * MIN_MS - 1]

        assert df.height == 2
        assert df["open"].to_list() == pytest.approx([100.0, 101.0])
        assert df["close"].to_list() == pytest.approx([101.0, 103.0])
        assert df["volume"].to_list() == pytest.approx([0.0, 25.0])
        assert df["oi"][0] == pytest.approx(0.0) and df["oi"][1] == pytest.approx(750.0)
        assert df["funding"][0] == pytest.approx(0.0) and df["funding"][1] == pytest.approx(0.0002)
        assert math.isnan(df["spread"][0]) and df["spread"][1] == pytest.approx(0.5)
        assert df["liq_buy_usd"].to_list() == pytest.approx([0.0, 400.0])
        assert df["force_cancels"].to_list() == pytest.approx([0.0, 12.0])

        # Schema parity with empty window
        df_empty = client.fetch_enriched_window("xyz:XYZ100", t0, t0, required_streams=req)
        assert df_empty.is_empty() and df_empty.schema == df.schema

        # Raw tick/L1 path triggers when bid_sz / buy_vol are requested
        calls.clear()
        df_raw = client.fetch_enriched_window(
            "BTC",
            t0,
            t0 + MIN_MS,
            required_streams=frozenset({"bid_sz", "ask_sz", "buy_vol", "liq_buy_usd"}),
        )
        assert df_raw.height == 1
        assert df_raw["bid_sz"][0] == pytest.approx(4.0)
        assert df_raw["buy_vol"][0] == pytest.approx(3.0)
        assert df_raw["liq_buy_usd"][0] == pytest.approx(200.0)
        assert any("/orderbook/" in p for p, _, _ in calls)
        assert any("/trades/" in p for p, _, _ in calls)

        # fetch_liquidations_window normalizes & sorts ticks in [start, end]
        liq_ticks = client.fetch_liquidations_window("BTC", t0, t0 + MIN_MS)
        assert len(liq_ticks) == 2
        assert liq_ticks[0].side == LiquidationSide.SHORT and liq_ticks[0].usd == pytest.approx(
            200.0
        )
        assert liq_ticks[1].side == LiquidationSide.LONG and liq_ticks[1].usd == pytest.approx(
            150.0
        )

    # Empty OI rows still preserve all requested columns (filled with NaN)
    def _empty_oi_handler(request: httpx.Request) -> httpx.Response:
        if "/candles/" in request.url.path:
            return httpx.Response(
                200,
                json={"data": [{"t": t0, "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "v": 1.0}]},
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="k", transport=httpx.MockTransport(_empty_oi_handler), retries=1
    ) as c_empty_oi:
        df_no_oi = c_empty_oi.fetch_enriched_window(
            "BTC", t0, t0 + MIN_MS, required_streams=frozenset({"oi", "mark_px", "funding"})
        )
        assert df_no_oi.height == 1
        for col in ("oi", "mark_px", "funding"):
            assert col in df_no_oi.columns and math.isnan(df_no_oi[col][0])

    # Malformed / non-object JSON raises AdapterRequestError
    for bad_resp, match in (
        (httpx.Response(200, json=["not", "an", "object"]), "JSON object"),
        (httpx.Response(200, text="{broken"), "malformed JSON"),
    ):
        with (
            OxArchiveClient(
                api_key="k", transport=httpx.MockTransport(lambda _r, r=bad_resp: r), retries=1
            ) as bad_client,
            pytest.raises(AdapterRequestError, match=match),
        ):
            bad_client.get_json("/v1/bad")


def test_oxarchive_barbell_books_causality_and_live_poller() -> None:
    # Exact downstream fuel (+-1.5%) & trigger skew (+-2.0%) numerical parity
    liq_book = LiqBookSnapshot(
        snapshot_ts_ms=T0_MS,
        levels=(
            LiqBookLevel(price=98.4, long_notional=999_999.0, short_notional=100.0),
            LiqBookLevel(price=98.5, long_notional=10_000.0, short_notional=500.0),
            LiqBookLevel(price=99.5, long_notional=25_000.0, short_notional=300.0),
            LiqBookLevel(price=100.0, long_notional=77_777.0, short_notional=88_888.0),
            LiqBookLevel(price=100.8, long_notional=400.0, short_notional=40_000.0),
            LiqBookLevel(price=101.49, long_notional=200.0, short_notional=15_000.0),
            LiqBookLevel(price=101.6, long_notional=100.0, short_notional=888_888.0),
        ),
    )
    trig_book = TriggerBookSnapshot(
        snapshot_ts_ms=T0_MS,
        mid_price=100.2,
        levels=(
            TriggerBookLevel(price_bucket=97.9, bid_size=0.0, ask_size=100.0),
            TriggerBookLevel(price_bucket=98.2, bid_size=1.0, ask_size=6.0),
            TriggerBookLevel(price_bucket=99.0, bid_size=2.0, ask_size=12.0),
            TriggerBookLevel(price_bucket=99.8, bid_size=10.0, ask_size=5.0),
            TriggerBookLevel(price_bucket=100.1, bid_size=50.0, ask_size=0.0),
            TriggerBookLevel(price_bucket=101.0, bid_size=20.0, ask_size=5.0),
            TriggerBookLevel(price_bucket=102.0, bid_size=10.0, ask_size=2.0),
            TriggerBookLevel(price_bucket=102.5, bid_size=100.0, ask_size=0.0),
        ),
    )
    assert compute_downstream_fuel(liq_book, trig_book, 1, 100.0, 0.015) == pytest.approx(56_515.0)
    assert compute_downstream_fuel(liq_book, trig_book, -1, 100.0, 0.015) == pytest.approx(35_990.0)
    assert compute_downstream_fuel(liq_book, trig_book, 1, 0.0) == 0.0
    assert compute_trigger_skew(trig_book, 0.02) == pytest.approx(
        (2331.0 - 1481.0) / (2331.0 + 1481.0)
    )
    assert compute_trigger_skew(None) == 0.0

    # Snapshot parser staleness rejection & causal book alignment
    assert (
        parse_liq_book_snapshot(
            {
                "timestamp": T0_MS,
                "levels": [{"price": 100.0, "long_notional": 10.0, "short_notional": 0.0}],
            },
            now_ms=T0_MS + BOOK_MAX_STALE_MS + 1,
            max_stale_ms=BOOK_MAX_STALE_MS,
        )
        is None
    )
    parsed_tb = parse_trigger_book_snapshot(
        {
            "timestamp": T0_MS,
            "mid_price": 100.2,
            "levels": [{"price_bucket": 101.0, "bid_size": 20.0, "ask_size": 5.0}],
        }
    )
    assert parsed_tb is not None and len(parsed_tb.levels) == 1

    f_up, f_dn, skew = align_books_causal(
        np.array([T0_MS - 1, T0_MS, T0_MS + BOOK_MAX_STALE_MS + 1], dtype=np.int64),
        np.array([100.0, 100.0, 100.0], dtype=np.float64),
        [liq_book],
        [trig_book],
    )
    # Bar 0 before snapshot -> 0; Bar 1 matches; Bar 2 stale -> 0
    assert f_up.tolist() == pytest.approx([0.0, 56_515.0, 0.0])
    assert f_dn.tolist() == pytest.approx([0.0, 35_990.0, 0.0])
    assert skew[0] == 0.0 and skew[1] != 0.0 and skew[2] == 0.0

    # Capability gating + error isolation + secret redaction in poll_live_aux
    assert {
        "pos_long_entry",
        "vwap_breadth_pct",
        "s2_fuel_up_usd",
        "s3_trigger_skew_2pct",
    }.issubset(OXARCHIVE_ALL_STREAMS & OXARCHIVE_LIVE_POLL_STREAMS)
    assert AUX_RESAMPLE_AGG["s2_fuel_up_usd"] == "last"
    assert AUX_RESAMPLE_AGG["of_limit_placed"] == "sum"

    now_ms = T0_MS + 3 * HOUR_MS
    hit_paths: list[str] = []

    def _poller_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        hit_paths.append(p)
        if "/breadth/above-vwap/current" in p:
            return httpx.Response(
                200, json={"data": {"timestamp": now_ms - 60_000, "value_pct": 62.5}}
            )
        if "/positions/BAD/summary" in p:
            return httpx.Response(500, text="leaked super-secret-key")
        if "/positions/BTC/summary" in p:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "timestamp": now_ms - 60_000,
                        "long_avg_entry_price": 90_000.0,
                        "short_avg_entry_price": 91_000.0,
                        "long_top10_value_share": 0.45,
                        "short_top10_value_share": 0.35,
                        "quality": "ok",
                    }
                },
            )
        if "/openinterest/" in p and p.endswith("/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "mark_price": 100.0,
                        "mid_price": 100.0,
                        "open_interest": 200.0,
                        "impact_bid_price": 99.9,
                        "impact_ask_price": 100.1,
                    }
                },
            )
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(
        api_key="super-secret-key",
        transport=httpx.MockTransport(_poller_handler),
        retries=1,
        sleeper=_noop_sleep,
    )
    assert "super-secret-key" not in repr(ox)
    polled = ox.poll_live_aux(
        ["BTC", "BAD", "^VIX"],
        frozenset(
            {
                "vwap_breadth_pct",
                "pos_long_entry",
                "oi_one_side_usd",
                "impact_spread_bps",
                "venue_is_hip3",
            }
        ),
        now_ms=now_ms,
    )
    assert "^VIX" not in polled
    assert polled["BTC"]["vwap_breadth_pct"] == pytest.approx(62.5)
    assert polled["BTC"]["pos_long_entry"] == pytest.approx(90_000.0)
    assert polled["BTC"]["oi_one_side_usd"] == pytest.approx(10_000.0)
    assert polled["BTC"]["impact_spread_bps"] == pytest.approx(20.0)
    assert polled["BTC"]["venue_is_hip3"] == 0.0
    # BAD failed /positions/summary but still got breadth & OI cleanly
    assert polled["BAD"]["vwap_breadth_pct"] == pytest.approx(62.5)
    assert "pos_long_entry" not in polled["BAD"]
    # Breadth fetched once across all symbols; unrequested book endpoints never called
    assert sum(1 for p in hit_paths if "/breadth/" in p) == 1
    assert not any("/levels" in p or "/trigger-levels" in p for p in hit_paths)

    # fetch_enriched_window barbell causality: future snapshots (> bar_close) never leak
    barbell_hits: list[str] = []

    def _barbell_win_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        barbell_hits.append(p)
        if "/candles/" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "t": T0_MS + i * MIN_MS,
                            "o": 100.0,
                            "h": 101.0,
                            "l": 99.0,
                            "c": 100.0,
                            "v": 5.0,
                        }
                        for i in range(15)
                    ]
                },
            )
        if "/positions/" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + MIN_MS,
                            "long_avg_entry_price": 99.0,
                            "short_avg_entry_price": 101.0,
                            "long_top10_value_share": 0.4,
                            "short_top10_value_share": 0.3,
                        },
                        {
                            "timestamp": T0_MS
                            + MIN_MS
                            + 1,  # +1ms after bar 0 -> invisible on bar 0
                            "long_avg_entry_price": 888.0,
                            "short_avg_entry_price": 888.0,
                            "long_top10_value_share": 0.9,
                            "short_top10_value_share": 0.9,
                        },
                    ]
                },
            )
        if "/liquidations/" in p and p.endswith("/volume"):
            iv = request.url.params.get("interval")
            if iv == "15m":
                return httpx.Response(
                    200, json={"data": [{"t": T0_MS, "long_usd": 777.0, "short_usd": 333.0}]}
                )
            return httpx.Response(
                200, json={"data": [{"t": T0_MS - HOUR_MS, "long_usd": 1200.0, "short_usd": 800.0}]}
            )
        if "/orders/" in p and p.endswith("/flow"):
            return httpx.Response(200, json={"data": [{"t": T0_MS, "limit_orders_placed": 11.0}]})
        if "/levels/history" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + MIN_MS,
                            "levels": [
                                {"price": 100.8, "long_notional": 0.0, "short_notional": 5000.0}
                            ],
                        }
                    ]
                },
            )
        if "/trigger-levels/history" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS + MIN_MS,
                            "mid_price": 100.0,
                            "levels": [{"price_bucket": 101.0, "bid_size": 10.0, "ask_size": 0.0}],
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="k", transport=httpx.MockTransport(_barbell_win_handler), retries=1
    ) as c_bb:
        df_bb = c_bb.fetch_enriched_window(
            "BTC",
            T0_MS,
            T0_MS + 15 * MIN_MS,
            required_streams=frozenset(
                {
                    "pos_long_entry",
                    "liq_long_24h_usd",
                    "maj_liq_long_15m_usd",
                    "of_limit_placed",
                    "s2_fuel_up_usd",
                    "s3_trigger_skew_2pct",
                }
            ),
        )
        assert df_bb.height == 15
        assert df_bb["pos_long_entry"][0] == pytest.approx(99.0)
        assert df_bb["pos_long_entry"][1] == pytest.approx(888.0)
        assert df_bb["liq_long_24h_usd"][0] == pytest.approx(1200.0)
        # 15m liquidation lands ONLY on closing bar (index 14), never earlier
        assert all(v == 0.0 for v in df_bb["maj_liq_long_15m_usd"][:14].to_list())
        assert df_bb["maj_liq_long_15m_usd"][14] == pytest.approx(777.0)
        assert df_bb["of_limit_placed"][0] == pytest.approx(11.0)
        assert df_bb["s2_fuel_up_usd"][0] == pytest.approx(5000.0 + 10.0 * 101.0)
        assert df_bb["s3_trigger_skew_2pct"][0] == pytest.approx(1.0)


def test_oxarchive_1h_fast_path_persistent_cache_consolidated_and_tz_bounds(
    tmp_path: Path,
) -> None:
    # 1h fast-path gating
    assert can_use_1h_fast_path("1h") is True
    assert (
        can_use_1h_fast_path(
            "4h", required_streams=frozenset({"oi", "funding", "impact_spread_bps"})
        )
        is True
    )
    assert can_use_1h_fast_path("15m") is False
    assert can_use_1h_fast_path("1h", min_resolution="tick") is False
    assert can_use_1h_fast_path("1h", required_streams=frozenset({"bid_sz"})) is False
    assert can_use_1h_fast_path("1h", required_streams=frozenset({"force_cancels"})) is False

    # 1h client strict causality: open t0 shifts to close t0+1h; t0+1h OI does not leak into bar 0
    def _causality_1h_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if "/candles/" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS,
                            "open": 100.0,
                            "high": 102.0,
                            "low": 99.0,
                            "close": 101.0,
                            "volume": 10.0,
                        },
                        {
                            "timestamp": T0_MS + HOUR_MS,
                            "open": 101.0,
                            "high": 104.0,
                            "low": 100.0,
                            "close": 103.0,
                            "volume": 12.0,
                        },
                    ]
                },
            )
        if "/openinterest/" in p:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": T0_MS,
                            "open_interest": 100.0,
                            "mark_price": 100.0,
                            "impact_bid_price": 99.9,
                            "impact_ask_price": 100.1,
                        },
                        {
                            "timestamp": T0_MS + HOUR_MS,
                            "open_interest": 999.0,
                            "mark_price": 100.0,
                            "impact_bid_price": 99.8,
                            "impact_ask_price": 100.2,
                        },
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    with OxArchiveClient(
        api_key="k", transport=httpx.MockTransport(_causality_1h_handler), retries=1
    ) as c_1h:
        df_1h = c_1h.fetch_enriched_window_1h(
            "BTC",
            T0_MS,
            T0_MS + 2 * HOUR_MS,
            required_streams=frozenset({"oi", "oi_one_side_usd", "impact_spread_bps"}),
        )
        assert df_1h["ts_event"].to_list() == [
            (T0_MS + HOUR_MS) * NS_PER_MS,
            (T0_MS + 2 * HOUR_MS) * NS_PER_MS,
        ]
        assert df_1h["oi"].to_list() == pytest.approx([100.0, 999.0])
        assert df_1h["oi_one_side_usd"].to_list() == pytest.approx([5000.0, 49_950.0])
        assert df_1h["impact_spread_bps"].to_list() == pytest.approx([20.0, 40.0])

    # 1h client rejects sub-hourly streams explicitly
    with (
        OxArchiveClient(
            api_key="k",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []})),
        ) as c,
        pytest.raises(ValueError, match="sub-hourly"),
    ):
        c.fetch_enriched_window_1h(
            "BTC", T0_MS, T0_MS + HOUR_MS, required_streams=frozenset({"bid_sz"})
        )

    # Persistent cache regressions: empty tail, disjoint Day1+Day3->Day2, per-stream coverage
    seen: list[tuple[str, int, int]] = []
    day2_ms = T0_MS + 24 * HOUR_MS

    def _rows_for(start_ms: int, end_ms: int, kind: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cur = (start_ms // HOUR_MS) * HOUR_MS
        while cur <= end_ms:
            if kind == "candle":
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
            elif kind == "funding":
                rows.append({"timestamp": cur, "funding_rate": 0.0001})
            elif kind == "oi":
                rows.append(
                    {
                        "timestamp": cur,
                        "open_interest": 555.0,
                        "mark_price": 100.0,
                        "impact_bid_price": 99.9,
                        "impact_ask_price": 100.1,
                    }
                )
            cur += HOUR_MS
        return rows

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        s_ms, e_ms = int(request.url.params["start"]), int(request.url.params["end"])
        seen.append((path, s_ms, e_ms))
        if "/OLD" in path and "/candles/" in path:
            cap = min(e_ms, day2_ms - 1)
            return httpx.Response(
                200, json={"data": [] if s_ms > cap else _rows_for(s_ms, cap, "candle")}
            )
        if "/candles/" in path:
            return httpx.Response(200, json={"data": _rows_for(s_ms, e_ms, "candle")})
        if "/funding/" in path:
            return httpx.Response(200, json={"data": _rows_for(s_ms, e_ms, "funding")})
        if "/openinterest/" in path:
            return httpx.Response(200, json={"data": _rows_for(s_ms, e_ms, "oi")})
        return httpx.Response(200, json={"data": []})

    ox = OxArchive(
        api_key="k",
        cache_dir=tmp_path / "p_cache",
        transport=httpx.MockTransport(_handler),
        retries=1,
        sleeper=_noop_sleep,
    )
    # Delisted tail returns empty REST -> cached Day 1 bars preserved
    p_old = SimpleNamespace(
        traded_symbols=("OLD",), required_streams=frozenset(), min_resolution="bar"
    )
    assert ox.load_backtest(p_old, timeframe="1h", start="2026-08-01", end="2026-08-01") is not None
    b_old = ox.load_backtest(p_old, timeframe="1h", start="2026-08-01", end="2026-08-02")
    assert b_old is not None and b_old.bars["OLD"]["1h"].height == 24

    # Disjoint cached Day 1 + Day 3 -> Day 2 fetches interior gap, then Day 1..3 is 100% cache hit
    p_btc = SimpleNamespace(
        traded_symbols=("BTC",), required_streams=frozenset(), min_resolution="bar"
    )
    assert ox.load_backtest(p_btc, timeframe="1h", start="2026-08-01", end="2026-08-01") is not None
    assert ox.load_backtest(p_btc, timeframe="1h", start="2026-08-03", end="2026-08-03") is not None
    seen.clear()
    b_d2 = ox.load_backtest(p_btc, timeframe="1h", start="2026-08-02", end="2026-08-02")
    assert b_d2 is not None and b_d2.bars["BTC"]["1h"].height == 24 and len(seen) == 1
    seen.clear()
    b_all = ox.load_backtest(p_btc, timeframe="1h", start="2026-08-01", end="2026-08-03")
    assert b_all is not None and b_all.bars["BTC"]["1h"].height == 72 and seen == []

    # Per-stream coverage: Day 1 caches {funding, oi}, Day 2 caches {funding}, Day 2 {oi} must fetch
    p_fo = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"funding", "oi"}), min_resolution="bar"
    )
    p_f = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"funding"}), min_resolution="bar"
    )
    p_o = SimpleNamespace(
        traded_symbols=("ETH",), required_streams=frozenset({"oi"}), min_resolution="bar"
    )
    assert ox.load_backtest(p_fo, timeframe="1h", start="2026-08-01", end="2026-08-01") is not None
    assert ox.load_backtest(p_f, timeframe="1h", start="2026-08-01", end="2026-08-02") is not None
    seen.clear()
    b_eth_oi = ox.load_backtest(p_o, timeframe="1h", start="2026-08-02", end="2026-08-02")
    assert b_eth_oi is not None and all(
        v == pytest.approx(555.0) for v in b_eth_oi.bars["ETH"]["1h"]["oi"].to_list()
    )
    assert any("/openinterest/" in p for p, _, _ in seen)
    seen.clear()
    assert ox.load_backtest(p_fo, timeframe="1h", start="2026-08-01", end="2026-08-02") is not None
    assert seen == []

    # UTC bounds for 24/7 crypto vs America/New_York bounds for HIP-3
    seen.clear()
    p_hip3 = SimpleNamespace(
        traded_symbols=("xyz:XYZ100",), required_streams=frozenset(), min_resolution="bar"
    )
    ox.load_backtest(p_hip3, timeframe="1h", start="2026-08-01", end="2026-08-01")
    ny_start_ms = int(datetime(2026, 8, 1, 0, 0, tzinfo=NY_TZ).astimezone(UTC).timestamp() * 1000)
    assert seen[0][1] == ny_start_ms and ny_start_ms != T0_MS

    # Consolidated 1h Parquet cache: +1h causal bar/OI shift, funding dedup, autodiscovery
    cons_dir = tmp_path / "cons_1h"
    cons_dir.mkdir()
    pl.DataFrame(
        {
            "sym": ["BTC", "BTC", "ETH"],
            "t": [T0_MS, T0_MS + HOUR_MS, T0_MS],
            "open": [100.0, 102.0, 50.0],
            "high": [103.0, 104.0, 51.0],
            "low": [99.0, 101.0, 49.0],
            "close": [102.0, 103.0, 50.5],
            "volume": [10.0, 20.0, 5.0],
        }
    ).write_parquet(cons_dir / CONSOLIDATED_1H_BARS_FILE)
    pl.DataFrame(
        {
            "sym": ["BTC", "BTC"],
            "t": [T0_MS + HOUR_MS, T0_MS + HOUR_MS],
            "rate": [0.0001, 0.0003],  # duplicate -> keep last
        }
    ).write_parquet(cons_dir / CONSOLIDATED_FUNDING_FILE)
    pl.DataFrame(
        {
            "sym": ["BTC"],
            "t": [T0_MS],  # open timestamp -> shifts +1h to match bar close T0_MS + HOUR_MS
            "open_interest": [1000.0],
            "mark_price": [102.0],
            "oracle_price": [100.0],
            "impact_bid_price": [101.5],
            "impact_ask_price": [102.5],
        }
    ).write_parquet(cons_dir / CONSOLIDATED_OI_IMPACT_FILE)

    assert has_consolidated_1h_cache(cons_dir) is True
    assert discover_consolidated_1h_symbols(cons_dir) == ["BTC", "ETH"]
    loaded = load_consolidated_1h_cache(
        cons_dir,
        symbols=["BTC"],
        required_streams=frozenset({"funding", "oi", "impact_spread_bps", "premium"}),
    )
    btc_df = loaded["BTC"]
    assert btc_df["ts_event"].to_list() == [
        (T0_MS + HOUR_MS) * NS_PER_MS,
        (T0_MS + 2 * HOUR_MS) * NS_PER_MS,
    ]
    assert btc_df["funding"].to_list() == pytest.approx([0.0003, 0.0])
    assert btc_df["oi"][0] == pytest.approx(1000.0)
    assert btc_df["premium"][0] == pytest.approx(0.02)

    # Consolidated cache symbol with no bars in requested range returns None without REST call
    ox_cons = OxArchive(cache_dir=cons_dir)
    assert (
        ox_cons.load_backtest(p_btc, timeframe="1h", start="2020-01-01", end="2020-01-02") is None
    )


def test_oxarchive_local_cache_isolation_legacy_scaling_and_bulk_warmup(tmp_path: Path) -> None:
    # Multi-symbol local cache isolation + legacy NQ 1/1000 rescaling strictly for xyz:XYZ100
    cache = tmp_path / "local"
    (cache / "bars_1m").mkdir(parents=True)
    (cache / "deriv").mkdir(parents=True)
    ts_close = [T0_MS + MIN_MS, T0_MS + 2 * MIN_MS]

    pl.DataFrame(
        {
            "ts_close_ms": ts_close,
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [10.0, 12.0],
            "bid_sz": [5.0, 6.0],
            "ask_sz": [7.0, 8.0],
            "orders_force_canceled": [2.0, 3.0],
        }
    ).write_parquet(cache / "bars_1m" / "BTC_20260801.parquet")
    pl.DataFrame(
        {
            "ts_close_ms": ts_close,
            "open": [50.0, 51.0],
            "high": [52.0, 53.0],
            "low": [49.0, 50.0],
            "close": [51.0, 52.0],
            "volume": [3.0, 4.0],
        }
    ).write_parquet(cache / "bars_1m" / "ETH_20260801.parquet")

    ox = OxArchive(cache_dir=cache)
    plan_multi = SimpleNamespace(
        traded_symbols=("BTC", "ETH"),
        required_streams=frozenset({"force_cancels"}),
        min_resolution="tick",
    )
    bundle = ox.load_backtest(plan_multi, timeframe="1m")
    assert bundle is not None
    assert bundle.bars["BTC"]["1m"]["close"].to_list() == pytest.approx([101.0, 102.0])
    assert bundle.bars["BTC"]["1m"]["force_cancels"].to_list() == pytest.approx([2.0, 3.0])
    assert bundle.bars["ETH"]["1m"]["close"].to_list() == pytest.approx([51.0, 52.0])
    assert "BTC" in bundle.ticks and len(bundle.ticks["BTC"]) > 0

    # Legacy NQ directory rescales bid_sz/ask_sz by 1/1000 and NEVER leaks to BTC
    nq_dir = tmp_path / "legacy_nq"
    nq_dir.mkdir()
    pl.DataFrame(
        {
            "ts_close_ms": ts_close,
            "open": [20000.0, 20010.0],
            "high": [20020.0, 20030.0],
            "low": [19990.0, 20000.0],
            "close": [20010.0, 20020.0],
            "volume": [5.0, 6.0],
            "bid_sz": [2000.0, 3000.0],
            "ask_sz": [4000.0, 5000.0],
        }
    ).write_parquet(nq_dir / "NQ_20260801.parquet")

    ox_nq = OxArchive(legacy_nq_dir=nq_dir)
    b_xyz = ox_nq.load_backtest(
        SimpleNamespace(
            traded_symbols=("xyz:XYZ100",),
            required_streams=frozenset({"bid_sz", "ask_sz"}),
            min_resolution="bar",
        ),
        timeframe="1m",
    )
    assert b_xyz is not None
    assert b_xyz.bars["xyz:XYZ100"]["1m"]["bid_sz"].to_list() == pytest.approx([2.0, 3.0])
    assert ox_nq.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None

    # Per-symbol subdir layout (cache_dir/SOL/bars_1m/) loads cleanly and stays isolated
    sub_cache = tmp_path / "subdir_cache"
    (sub_cache / "SOL" / "bars_1m").mkdir(parents=True)
    pl.DataFrame(
        {
            "ts_close_ms": ts_close,
            "open": [150.0, 151.0],
            "high": [152.0, 153.0],
            "low": [149.0, 150.0],
            "close": [151.0, 152.0],
            "volume": [8.0, 9.0],
        }
    ).write_parquet(sub_cache / "SOL" / "bars_1m" / "20260801.parquet")
    ox_sub = OxArchive(cache_dir=sub_cache)
    b_sol = ox_sub.load_backtest(None, timeframe="1m", symbols=["SOL"])
    assert b_sol is not None and b_sol.bars["SOL"]["1m"]["close"].to_list() == pytest.approx(
        [151.0, 152.0]
    )
    assert ox_sub.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None

    # Flat cache collision safety & overlap dedup: merges BTC_YYYYMMDD across days (keep last)
    # and normalizes alias cols while ignoring prefix collisions, hidden dotfiles, and bad dates
    flat_cache = tmp_path / "flat_cache"
    flat_cache.mkdir()
    pl.DataFrame(
        {
            "ts_close_ms": [T0_MS + MIN_MS, T0_MS + 2 * MIN_MS],
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [10.0, 11.0],
            "open_interest": [500.0, 510.0],
            "orders_force_canceled": [1.0, 2.0],
        }
    ).write_parquet(flat_cache / "BTC_20260801.parquet")
    pl.DataFrame(
        {
            "ts_close_ms": [T0_MS + 2 * MIN_MS, T0_MS + 3 * MIN_MS],  # overlaps minute 2
            "open": [101.5, 103.0],
            "high": [104.0, 105.0],
            "low": [100.5, 102.0],
            "close": [103.5, 104.0],
            "volume": [12.0, 13.0],
            "open_interest": [520.0, 530.0],
            "orders_force_canceled": [5.0, 6.0],
        }
    ).write_parquet(flat_cache / "BTC_20260802.parquet")
    # Prefix collision, dotfile, and invalid calendar date must all be ignored
    decoy = pl.DataFrame(
        {
            "ts_close_ms": [T0_MS + 4 * MIN_MS],
            "open": [999.0],
            "high": [999.0],
            "low": [999.0],
            "close": [999.0],
            "volume": [999.0],
        }
    )
    decoy.write_parquet(flat_cache / "BTC_USDT_20260801.parquet")
    decoy.write_parquet(flat_cache / ".BTC_20260801.parquet")
    decoy.write_parquet(flat_cache / "BTC_99999999.parquet")

    b_flat = OxArchive(cache_dir=flat_cache).load_backtest(
        SimpleNamespace(
            traded_symbols=("BTC",),
            required_streams=frozenset({"oi", "force_cancels"}),
            min_resolution="bar",
        ),
        timeframe="1m",
    )
    assert b_flat is not None
    flat_df = b_flat.bars["BTC"]["1m"]
    assert flat_df.height == 3
    assert flat_df["close"].to_list() == pytest.approx([101.0, 103.5, 104.0])
    assert flat_df["oi"].to_list() == pytest.approx([500.0, 520.0, 530.0])
    assert flat_df["force_cancels"].to_list() == pytest.approx([1.0, 5.0, 6.0])

    # hydrate_warmup_bulk: shares 1 breadth fetch & isolates per-symbol failure with cache fallback
    breadth_calls = {"n": 0}

    def _warmup_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if "/breadth/above-vwap" in p:
            breadth_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"timestamp": int(request.url.params["start"]) + 60_000, "value_pct": 55.0}
                    ]
                },
            )
        if "/ETH" in p:
            return httpx.Response(500, text="eth down")
        if "/candles/" in p:
            s_ms = int(request.url.params["start"])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": s_ms,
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

    ox_bulk = OxArchive(
        api_key="k",
        cache_dir=cache,
        transport=httpx.MockTransport(_warmup_handler),
        retries=1,
        sleeper=_noop_sleep,
    )
    warmed = ox_bulk.hydrate_warmup_bulk(
        ["BTC", "ETH"],
        timeframe="1h",
        lookback_bars=2,
        required_streams=frozenset({"vwap_breadth_pct"}),
    )
    assert breadth_calls["n"] == 1
    assert "BTC" in warmed and "ETH" in warmed  # ETH fell back to local 1m cache!


def test_oxarchive_live_liquidation_ws_chunking_redaction_and_stop_semantics() -> None:
    sent_msgs: list[dict[str, Any]] = []
    statuses: list[tuple[str, dict[str, Any]]] = []
    seen_headers: list[dict[str, str]] = []
    attempt = {"n": 0}

    def _ws_connect(_url: str, **kwargs: Any) -> _FakeWsConnection:
        seen_headers.append(dict(kwargs.get("additional_headers") or {}))
        attempt["n"] += 1
        if attempt["n"] == 1:
            return _FakeWsConnection(
                [
                    json.dumps(
                        {
                            "type": "data",
                            "channel": "liquidations",
                            "symbol": "BTC",
                            "data": {
                                "timestamp": T0_MS,
                                "side": "short",
                                "price": 100.0,
                                "size": 5.0,
                            },
                        }
                    ),
                    RuntimeError("ws boom oxa-secret-token"),
                ],
                sent_msgs,
            )
        return _FakeWsConnection(
            [json.dumps({"type": "subscribed", "channel": "liquidations"})],
            sent_msgs,
        )

    ox = OxArchive(api_key="oxa-secret-token", max_symbols_per_ws=2, ws_connect=_ws_connect)
    stream = ox.build_liquidation_stream(
        ["BTC", "ETH", "SOL"],
        on_status=lambda conn, ev: statuses.append((conn, ev)),
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",))
    assert "oxa-secret-token" not in repr(stream)

    with stream:
        assert _wait_until(
            lambda: (
                any(ev.get("type") == "disconnected" for _, ev in statuses)
                and any(ev.get("type") == "subscribed" for _, ev in statuses)
            )
        )
        ticks = stream.drain()

    assert ticks == [
        LiquidationTick(ts_ms=T0_MS, coin="BTC", side=LiquidationSide.SHORT, usd=500.0)
    ]
    assert all(h.get("Authorization") == "Bearer oxa-secret-token" for h in seen_headers)
    # Secret must be redacted from disconnect status error text
    disc = [ev["error"] for _, ev in statuses if ev.get("type") == "disconnected"]
    assert disc and all("oxa-secret-token" not in err and "<redacted>" in err for err in disc)

    # stop(timeout=...) does not mask an unresponsive worker thread
    gate = threading.Event()
    started = threading.Event()

    def _blocking_connect(_url: str, **_kwargs: Any) -> Any:
        started.set()
        gate.wait(timeout=5.0)
        raise TimeoutError

    stuck = OxArchiveLiveLiquidationStream(
        ["BTC"], api_key="k", ws_connect=_blocking_connect, reconnect_initial_secs=0.05
    )
    stuck.start()
    assert started.wait(timeout=1.0)
    stuck.stop(timeout=0.02)
    assert stuck.is_running is True
    gate.set()
    stuck.stop(timeout=1.0)
    assert stuck.is_running is False


# ===========================================================================
# 5. TradFi Data-Only Reference Adapters (ParquetTradFi, YahooTradFi, TradFi)
# ===========================================================================


def test_parquet_tradfi_causal_timestamps_aliases_and_errors(tmp_path: Path) -> None:
    assert is_tradfi_reference_symbol("^VIX") is True
    assert is_tradfi_reference_symbol("NQ=F") is True
    assert is_tradfi_reference_symbol("BTC") is False

    # Daily file (date col -> 16:00 ET DST-aware UTC ns) + intraday file (ts_ny open -> +1h close)
    pl.DataFrame(
        {
            "date": ["2026-01-15", "2026-07-15"],
            "open": [18.0, 14.0],
            "high": [19.0, 15.0],
            "low": [17.0, 13.5],
            "close": [18.5, 14.5],
            "volume": [0.0, 0.0],
        }
    ).write_parquet(tmp_path / "vix_1d.parquet")

    ny_open = datetime(2026, 7, 15, 9, 30, tzinfo=NY_TZ)
    pl.DataFrame(
        {
            "ts_ny": [ny_open],
            "open": [20_000.0],
            "high": [20_100.0],
            "low": [19_950.0],
            "close": [20_050.0],
        }
    ).write_parquet(tmp_path / "nqf_1h.parquet")

    adapter = TradFi(tmp_path)
    assert isinstance(adapter, ParquetTradFi)
    assert adapter.capabilities().tradeable is False
    assert adapter.can_provide_symbol("^VIX") is True
    assert adapter.can_provide_symbol("NQ=F") is True
    assert adapter.can_provide_symbol("UNKNOWN") is False

    plan = SimpleNamespace(reference_symbols=("^VIX", "NQ=F"), timeframes=("1h",))
    bundle = adapter.load_backtest(plan, timeframe="1h")
    assert bundle is not None
    assert bundle.tradeable_symbols == frozenset()
    assert bundle.reference_symbols == frozenset({"^VIX", "NQ=F"})

    # ^VIX daily: Jan 15 16:00 EST (21:00 UTC), Jul 15 16:00 EDT (20:00 UTC)
    vix_ts = bundle.bars["^VIX"]["1d"]["ts_event"].to_list()
    assert vix_ts == [
        _utc_ms(2026, 1, 15, 21, 0) * NS_PER_MS,
        _utc_ms(2026, 7, 15, 20, 0) * NS_PER_MS,
    ]
    # NQ=F 1h: 09:30 EDT open shifted +1h to 10:30 EDT = 14:30 UTC close
    nq_ts = bundle.bars["NQ=F"]["1h"]["ts_event"].to_list()
    assert nq_ts == [_utc_ms(2026, 7, 15, 14, 30) * NS_PER_MS]

    # Explicit DataFrame mapping & error guards
    with pytest.raises(TypeError, match="directory path or symbol mapping"):
        ParquetTradFi(cast("Any", 123))
    bad_df = pl.DataFrame({"close": [10.0]})
    with pytest.raises(ValueError, match="missing timestamp column"):
        ParquetTradFi({"^VIX": bad_df}).load_backtest(None, timeframe="1d", symbols=["^VIX"])


def test_yahoo_tradfi_retries_atomic_cache_malformed_and_factory(tmp_path: Path) -> None:
    calls = {"n": 0}
    vix_failed_once = {"done": False}
    day_ts = int(datetime(2026, 7, 15, 14, 0, tzinfo=UTC).timestamp())

    def _yahoo_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        sym_part = request.url.path.rsplit("/", 1)[-1]
        if sym_part in ("^BAD", "%5EBAD"):
            return httpx.Response(500, text="yahoo error")
        if sym_part in ("^EMPTY", "%5EEMPTY"):
            return httpx.Response(200, json={"chart": {"result": []}})
        if not vix_failed_once["done"]:
            vix_failed_once["done"] = True
            return httpx.Response(503, text="retry me")
        return httpx.Response(
            200,
            json={
                "chart": {
                    "result": [
                        {
                            "timestamp": [day_ts],
                            "indicators": {
                                "quote": [
                                    {
                                        "open": [15.0],
                                        "high": [16.0],
                                        "low": [14.5],
                                        "close": [15.5],
                                        "volume": [1000.0],
                                    }
                                ]
                            },
                        }
                    ]
                }
            },
        )

    cache_dir = tmp_path / "yahoo_cache"
    with YahooTradFi(
        ["^VIX", "^BAD", "^EMPTY"],
        cache_dir=cache_dir,
        interval="1d",
        transport=httpx.MockTransport(_yahoo_handler),
        retries=2,
        sleeper=_noop_sleep,
    ) as yh:
        assert yh.capabilities().tradeable is False
        assert yh.capabilities().supports_live is True

        # Cold fetch retries transient 503 once and writes atomic parquet cache
        df1 = yh.fetch_symbol("^VIX", "2026-07-10", "2026-07-20")
        assert df1.height == 1 and df1["close"][0] == pytest.approx(15.5)
        assert df1["ts_event"][0] == _utc_ms(2026, 7, 15, 20, 0) * NS_PER_MS
        assert calls["n"] == 2

        # Warm fetch hits local cache with ZERO HTTP requests
        calls["n"] = 0
        df2 = yh.fetch_symbol("^VIX", "2026-07-10", "2026-07-20")
        assert df2.height == 1 and calls["n"] == 0

        # Empty chart payload returns empty frame cleanly
        assert yh.fetch_symbol("^EMPTY", "2026-07-10", "2026-07-20").is_empty()

        # fetch_latest isolates ^BAD 500 error and still returns ^VIX
        latest = yh.fetch_latest()
        assert "^VIX" in latest and latest["^VIX"]["close"] == pytest.approx(15.5)
        assert "^BAD" not in latest

    # Smart factory routing and validation
    assert isinstance(TradFi(symbols=["^VIX"]), YahooTradFi)
    with pytest.raises(ValueError, match="requires either"):
        TradFi()
    with pytest.raises(ValueError, match="at least one symbol"):
        YahooTradFi([])

    # atomic_write_json sanity check
    meta_file = tmp_path / "sub" / "meta.json"
    atomic_write_json(meta_file, {"b": 2, "a": 1})
    assert json.loads(meta_file.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
