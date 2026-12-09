"""External boundary contract tests for exchange and reference adapters.

Covers Base/HTTP/Clock, Hyperliquid (+ sub-minute trade bar synthesizer), Binance Vision,
0xArchive (1m/1h/4h fast paths, tick fallback, barbell books, caches, warmup, live WS),
and TradFi reference adapters. Zero live network calls.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import threading
import zipfile
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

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

import naughty as nt
import naughty.adapters.binance.adapter as binance_adapter_mod
from conftest import wait_until
from naughty.adapters import _http as http_mod
from naughty.adapters import base
from naughty.adapters import binance as bn
from naughty.adapters import hyperliquid as hl
from naughty.adapters import oxarchive as ox
from naughty.adapters import tradfi as tf
from naughty.adapters.binance.cache import range_covered
from naughty.expr import bps, close
from naughty.runner.venues import Fees
from naughty.streams import AUX_RESAMPLE_AGG

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

MIN_MS = 60_000
HOUR_MS = 3_600_000
NS_PER_MS = 1_000_000
T0_MS = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
type _RequestHandler = Callable[[httpx.Request], httpx.Response]


# ---------------------------------------------------------------------------
# Shared Recorded-Fixture Builders (Zero Live Network)
# ---------------------------------------------------------------------------


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


def _ms_to_ns(*timestamps_ms: int) -> list[int]:
    return [ts * NS_PER_MS for ts in timestamps_ms]


def _noop_sleep(_seconds: float) -> None:
    return


def _stream_set(names: str) -> frozenset[str]:
    return frozenset(names.split())


def _json_ok(data: Any = (), *, meta: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {"data": list(data) if isinstance(data, tuple) else data}
    if meta is not None:
        body["meta"] = meta
    return httpx.Response(200, json=body)


def _mock_plan(
    *traded_symbols: str,
    streams: str = "",
    min_resolution: str = "bar",
    **extra: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        traded_symbols=traded_symbols,
        required_streams=_stream_set(streams),
        min_resolution=min_resolution,
        **extra,
    )


def _bars_df(
    ts_col: str, timestamps: Sequence[Any], closes: Sequence[float], **extra_cols: Any
) -> pl.DataFrame:
    opens = [px - 1.0 for px in closes]
    highs = [px + 1.0 for px in closes]
    lows = [px - 2.0 for px in closes]
    volumes = (
        list(extra_cols.pop("volume"))
        if "volume" in extra_cols
        else [10.0 + idx for idx in range(len(closes))]
    )
    return pl.DataFrame(
        {
            ts_col: list(timestamps),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": list(closes),
            "volume": volumes,
            **extra_cols,
        }
    )


def _write_bars_parquet(
    path: Path, timestamps_ms: Sequence[int], closes: Sequence[float], **extra_cols: Any
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _bars_df("ts_close_ms", timestamps_ms, closes, **extra_cols).write_parquet(path)


def _assert_columns_approx(df: pl.DataFrame, **expected: Sequence[float]) -> None:
    for col, vals in expected.items():
        assert df[col].to_list() == pytest.approx(list(vals))


def _candle_row(
    ts_ms: int,
    ohlcv: Sequence[float] = (100.0, 101.0, 99.0, 100.5, 10.0),
    *,
    short_keys: bool = False,
) -> dict[str, Any]:
    keys = (
        ("t", "o", "h", "l", "c", "v")
        if short_keys
        else ("timestamp", "open", "high", "low", "close", "volume")
    )
    return dict(zip(keys, (ts_ms, *ohlcv), strict=True))


def _oi_row(
    ts_ms: int,
    open_interest: float,
    mark_price: float = 100.0,
    impact_bid: float = 99.9,
    impact_ask: float = 100.1,
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "open_interest": open_interest,
        "mark_price": mark_price,
        "impact_bid_price": impact_bid,
        "impact_ask_price": impact_ask,
        **extra,
    }
    if ts_ms >= 0:
        row["timestamp"] = ts_ms
    return row


def _position_summary_row(
    ts_ms: int,
    long_avg: float,
    short_avg: float,
    long_top10: float,
    short_top10: float,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "timestamp": ts_ms,
        "long_avg_entry_price": long_avg,
        "short_avg_entry_price": short_avg,
        "long_top10_value_share": long_top10,
        "short_top10_value_share": short_top10,
        **extra,
    }


def _orderbook_row(
    ts_ms: int, bid_px: float, bid_sz: float, ask_px: float, ask_sz: float
) -> dict[str, Any]:
    return {
        "timestamp": ts_ms,
        "bids": [{"px": bid_px, "sz": bid_sz}],
        "asks": [{"px": ask_px, "sz": ask_sz}],
    }


def _trade_row(
    ts_ms: int,
    side: str,
    price: float,
    size: float,
    trade_id: int,
    order_id: int,
    crossed: bool,
) -> dict[str, Any]:
    return {
        "timestamp": ts_ms,
        "side": side,
        "price": price,
        "size": size,
        "trade_id": trade_id,
        "order_id": order_id,
        "crossed": crossed,
    }


def _book_snapshot(
    ts_ms: int, levels: Sequence[tuple[float, float, float]], *, mid_price: float | None = None
) -> dict[str, Any]:
    if mid_price is None:
        rows = [
            {"price": price, "long_notional": long_notional, "short_notional": short_notional}
            for price, long_notional, short_notional in levels
        ]
        return {"timestamp": ts_ms, "levels": rows}
    rows = [
        {"price_bucket": price, "bid_size": bid_size, "ask_size": ask_size}
        for price, bid_size, ask_size in levels
    ]
    return {"timestamp": ts_ms, "mid_price": mid_price, "levels": rows}


def _hl_asset_ctx(
    day_ntl_vlm: float,
    px: float,
    open_interest: float,
    impact_bid: float,
    impact_ask: float,
    **extra: Any,
) -> dict[str, Any]:
    oracle_px = extra.pop("oracle", px)
    return {
        "dayNtlVlm": str(day_ntl_vlm),
        "midPx": str(px),
        "markPx": str(px),
        "oraclePx": str(oracle_px),
        "openInterest": str(open_interest),
        "impactPxs": [str(impact_bid), str(impact_ask)],
        **extra,
    }


def _make_ox_client(handler: _RequestHandler, *, api_key: str = "test-key") -> ox.OxArchiveClient:
    return ox.OxArchiveClient(
        api_key=api_key,
        transport=httpx.MockTransport(handler),
        retries=1,
        sleeper=_noop_sleep,
    )


def _make_ox_adapter(
    handler: _RequestHandler, *, api_key: str = "test-key", **kwargs: Any
) -> ox.OxArchive:
    return ox.OxArchive(
        api_key=api_key,
        transport=httpx.MockTransport(handler),
        retries=1,
        sleeper=_noop_sleep,
        **kwargs,
    )


def _make_binance_adapter(handler: _RequestHandler, **kwargs: Any) -> bn.Binance:
    return bn.Binance(transport=httpx.MockTransport(handler), sleeper=_noop_sleep, **kwargs)


class _RoutedFakeWs:
    """Scripted async WebSocket connection that selects its script from subscribe payloads."""

    def __init__(
        self,
        sent: list[dict[str, Any]],
        script_for_subscription: Callable[[dict[str, Any]], list[str | Exception]],
    ) -> None:
        self._sent = sent
        self._script_for_sub = script_for_subscription
        self._incoming: list[str | Exception] = []
        self._has_script = False

    async def __aenter__(self) -> _RoutedFakeWs:
        return self

    async def __aexit__(self, *_: object) -> None:
        return

    async def send(self, payload: str) -> None:
        msg = json.loads(payload)
        self._sent.append(msg)
        if not self._has_script:
            script = self._script_for_sub(msg)
            if script:
                self._incoming.extend(script)
                self._has_script = True

    async def recv(self) -> str:
        if self._incoming:
            nxt = self._incoming.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        await asyncio.sleep(5.0)
        raise TimeoutError


def _zip_bytes(filename: str, content: str | bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, content.encode("utf-8") if isinstance(content, str) else content)
    return buf.getvalue()


def _s3_listing_xml(
    keys: Sequence[str], *, truncated: bool = False, next_token: str | None = None
) -> str:
    xmlns = ' xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    body = "".join(f"<Contents><Key>{key}</Key></Contents>" for key in keys)
    token_xml = f"<NextContinuationToken>{next_token}</NextContinuationToken>" if next_token else ""
    trunc_flag = "true" if truncated else "false"
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<ListBucketResult{xmlns}>"
        f"<IsTruncated>{trunc_flag}</IsTruncated>{token_xml}{body}"
        f"</ListBucketResult>"
    )


def _s3_mock_handler(listings: Mapping[str, str], blobs: Mapping[str, bytes]) -> _RequestHandler:
    def _handle(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("list-type") == "2":
            prefix = req.url.params["prefix"]
            return (
                httpx.Response(200, text=listings[prefix])
                if prefix in listings
                else httpx.Response(404)
            )
        key = req.url.path.lstrip("/")
        return httpx.Response(200, content=blobs[key]) if key in blobs else httpx.Response(404)

    return _handle


def _kline_csv(
    start_ms: int,
    count: int,
    *,
    step_ms: int = MIN_MS,
    start_price: float = 100.0,
    include_header: bool = True,
    microseconds: bool = False,
    with_bom: bool = False,
) -> bytes:
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,"
        "count,taker_buy_volume,taker_buy_quote_volume,ignore"
    )
    rows = [header] if include_header else []
    scale = 1_000 if microseconds else 1
    for idx in range(count):
        open_ts = (start_ms + idx * step_ms) * scale
        close_ts = (start_ms + (idx + 1) * step_ms - 1) * scale
        px = start_price + idx
        rows.append(
            f"{open_ts},{px:.2f},{px + 1:.2f},{px - 0.5:.2f},{px + 0.5:.2f},"
            f"10,{close_ts},1000,5,5,500,0"
        )
    prefix = "\ufeff" if with_bom else ""
    return (prefix + "\n".join(rows) + "\n").encode("utf-8")


def _funding_csv(rows: Sequence[tuple[int, float]], *, interval_hours: int | None = 8) -> bytes:
    if interval_hours is None:
        header = "calc_time,last_funding_rate"
        body = [f"{ts},{rate:.8f}" for ts, rate in rows]
    else:
        header = "calc_time,funding_interval_hours,last_funding_rate"
        body = [f"{ts},{interval_hours},{rate:.8f}" for ts, rate in rows]
    return "\n".join([header, *body, ""]).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Base, HTTP Retry/Backoff, Causal Alignment, Synthesis & Clock
# ---------------------------------------------------------------------------


def test_base_errors_secrets_and_atomic_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for err_cls in (base.AdapterAuthError, base.AdapterRequestError):
        assert issubclass(err_cls, base.AdapterError)
        assert issubclass(err_cls, RuntimeError)

    req_err = base.AdapterRequestError("boom", status_code=503, url="/v1/test")
    assert req_err.status_code == 503
    assert req_err.url == "/v1/test"
    with pytest.raises(TypeError, match="abstract"):
        cast("Any", base.BaseAdapter)()

    env_file = tmp_path / ".env"
    env_file.write_text('# comment\n\nexport MY_SEC="s3cr3t-value"\nOTHER=123\n', "utf-8")
    monkeypatch.delenv("MY_SEC", raising=False)
    monkeypatch.delenv("MY_PRI", raising=False)
    assert base.load_env_secret(("MY_PRI", "MY_SEC"), env_file=env_file) == "s3cr3t-value"

    monkeypatch.setenv("MY_PRI", "env-wins")
    assert base.load_env_secret(("MY_PRI", "MY_SEC"), env_file=env_file) == "env-wins"

    with pytest.raises(base.AdapterAuthError, match="Missing custom token") as exc_info:
        base.load_env_secret(("ABS_A", "ABS_B"), env_file=tmp_path / "nope", label="custom token")
    assert "s3cr3t-value" not in str(exc_info.value)

    meta_file = tmp_path / "sub" / "meta.json"
    http_mod.atomic_write_json(meta_file, {"b": 2, "a": 1})
    assert json.loads(meta_file.read_text("utf-8")) == {"a": 1, "b": 2}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("   ", None),
        ("nan", None),
        ("not-a-date", None),
        ("-2.5", 0.0),
        ("3.5", 3.5),
        ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0),
        ("Thu, 15 Jun 2034 12:00:00 GMT", "positive"),
    ],
)
def test_parse_retry_after_matrix(raw: str | None, expected: float | str | None) -> None:
    parsed = http_mod.parse_retry_after(raw, now=1_750_000_000.0)
    if expected == "positive":
        assert parsed is not None and parsed > 0.0
    elif expected is None:
        assert parsed is None
    else:
        assert parsed == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"retries": 0}, "retries"),
        ({"retries": True}, "retries"),
        ({"min_delay": 5.0, "max_delay": 1.0}, "delay bounds"),
        ({"jitter": -0.1}, "jitter"),
    ],
)
def test_retry_policy_validation_matrix(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        http_mod.RetryPolicy(**kwargs)


def test_http_retry_and_transport_handling(caplog: pytest.LogCaptureFixture) -> None:
    policy = http_mod.RetryPolicy(
        retries=3,
        status_backoff_factor=0.5,
        transport_backoff_factor=0.25,
        exponential=True,
        min_delay=0.1,
        max_delay=2.0,
    )
    assert http_mod.compute_retry_delay(policy, 0, retry_after="99") == pytest.approx(2.0)
    assert http_mod.compute_retry_delay(policy, 0, retry_after="0.01") == pytest.approx(0.1)
    assert http_mod.compute_retry_delay(policy, 1, is_transport=True) == pytest.approx(0.5)

    sleeps: list[float] = []
    attempts = 0

    def _flaky_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"}, text="slow")
        if attempts == 2:
            raise httpx.ConnectError("drop", request=req)
        return httpx.Response(200, json={"ok": True})

    with (
        caplog.at_level(logging.WARNING, logger="naughty.adapters.http"),
        httpx.Client(transport=httpx.MockTransport(_flaky_handler)) as client,
    ):
        resp = http_mod.request_with_retry(
            client,
            "GET",
            "https://ex.test/data",
            policy=policy,
            sleeper=sleeps.append,
            service_label="Svc",
        )
    assert resp.json() == {"ok": True}
    assert attempts == 3
    assert sleeps == pytest.approx([1.25, 0.5])
    assert any("HTTP 429" in rec.message for rec in caplog.records)

    sleeps.clear()
    with (
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client,
        pytest.raises(base.AdapterRequestError) as err_404,
    ):
        http_mod.request_with_retry(
            client, "GET", "https://ex.test/missing", policy=policy, sleeper=sleeps.append
        )
    assert err_404.value.status_code == 404
    assert sleeps == []

    def _timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    fast_policy = http_mod.RetryPolicy(retries=2, min_delay=0.0, max_delay=0.1)
    with (
        httpx.Client(transport=httpx.MockTransport(_timeout_handler)) as client,
        pytest.raises(base.AdapterRequestError, match="transport failure"),
    ):
        http_mod.request_with_retry(
            client, "GET", "https://ex.test/slow", policy=fast_policy, sleeper=_noop_sleep
        )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1_700_000_000_000, 1_700_000_000_000),
        ("1700000000000", 1_700_000_000_000),
        ("2026-08-01T00:00:00Z", T0_MS),
        ("2026-08-01T00:00:00", T0_MS),
    ],
)
def test_parse_ts_ms_matrix(raw: Any, expected: int) -> None:
    assert base.parse_ts_ms(raw) == expected
    with pytest.raises(TypeError, match="bool"):
        base.parse_ts_ms(True)


def test_causal_alignment_l1_trades_and_liquidations() -> None:
    def _i64(*vals: int) -> np.ndarray:
        return np.array(vals, dtype=np.int64)

    def _f64(*vals: float) -> np.ndarray:
        return np.array(vals, dtype=np.float64)

    bounds = _i64(1000, 2000, 3000)
    aligned = base.align_series_backward(_i64(2001, 1000, 2000), _f64(999.0, 10.0, 20.0), bounds)
    assert aligned.tolist() == pytest.approx([10.0, 20.0, 999.0])
    assert math.isnan(base.align_series_backward(_i64(1001), _f64(1.0), _i64(1000))[0])
    with pytest.raises(ValueError, match="identical lengths"):
        base.align_series_backward(_i64(1000), _f64(1.0, 2.0), bounds)

    orderbook_rows = [
        _orderbook_row(T0_MS + 59_000, 100.0, 5.0, 101.0, 4.0),
        _orderbook_row(T0_MS + 60_001, 200.0, 1.0, 201.0, 1.0),
        _orderbook_row(T0_MS + 119_000, 105.0, 1.0, 104.0, 1.0),  # crossed book -> rejected
        _orderbook_row(T0_MS + 119_500, 100.0, -1.0, 101.0, 1.0),  # negative size -> rejected
    ]
    bid_px, ask_px, bid_sz, ask_sz, coverage = base.align_l1_orderbook_causal(
        orderbook_rows, _i64(T0_MS + MIN_MS, T0_MS + 2 * MIN_MS)
    )
    assert bid_px.tolist() == pytest.approx([100.0, 200.0])
    assert ask_px.tolist() == pytest.approx([101.0, 201.0])
    assert bid_sz.tolist() == pytest.approx([5.0, 1.0])
    assert ask_sz.tolist() == pytest.approx([4.0, 1.0])
    assert coverage == pytest.approx(1.0)

    raw_trades = [
        _trade_row(T0_MS + 5_000, "B", 101.0, 2.0, 1, 10, True),
        _trade_row(T0_MS + 5_000, "B", 101.0, 2.0, 1, 10, True),  # duplicate
        _trade_row(T0_MS + 6_000, "A", 99.0, 3.0, 1, 11, True),  # distinct order_id
        _trade_row(T0_MS + 7_000, "B", 150.0, 9.0, 2, 12, False),  # maker leg
        _trade_row(T0_MS + 2 * MIN_MS, "B", 200.0, 5.0, 3, 13, True),  # == end (excluded)
    ]
    trades = base.filter_and_dedup_trades(
        raw_trades, T0_MS, T0_MS + 2 * MIN_MS, require_crossed=True
    )
    assert trades.height == 2
    highs, lows, buy_vol, sell_vol, volume = base.aggregate_trades_to_1m(
        trades, T0_MS, 2, _f64(100.0, 102.0)
    )
    assert highs.tolist() == pytest.approx([101.0, 102.0])
    assert lows.tolist() == pytest.approx([99.0, 102.0])
    assert buy_vol.tolist() == pytest.approx([2.0, 0.0])
    assert sell_vol.tolist() == pytest.approx([3.0, 0.0])
    assert volume.tolist() == pytest.approx([5.0, 0.0])

    liq_rows = [
        {"timestamp": T0_MS + 10_000, "symbol": "BTC", "side": "short", "price": 100, "size": 5},
        {"timestamp": T0_MS + 20_000, "symbol": "BTC", "direction": "Close Long", "usd": 300.0},
        {"timestamp": T0_MS + 2 * MIN_MS, "symbol": "BTC", "side": "short", "usd": 999.0},
        {"timestamp": T0_MS + 30_000, "symbol": "BTC", "side": "invalid", "usd": 100.0},
    ]
    liq_buy, liq_sell = base.aggregate_liquidations_1m(liq_rows, T0_MS, 2)
    assert liq_buy.tolist() == pytest.approx([500.0, 0.0])
    assert liq_sell.tolist() == pytest.approx([300.0, 0.0])

    parsed_liq = base.parse_liquidation_row(
        {"timestamp": T0_MS, "coin": "BTC", "side": "B", "notional_usd": 40.0}
    )
    assert parsed_liq == base.LiquidationTick(T0_MS, "BTC", base.LiquidationSide.SHORT, 40.0)


def test_resample_tick_synthesis_dst_clock_and_token_bucket() -> None:
    ts_3m = _ms_to_ns(T0_MS + MIN_MS, T0_MS + 2 * MIN_MS, T0_MS + 3 * MIN_MS)
    schema = [
        "ts_event",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "liq_buy_usd",
        "force_cancels",
        "oi",
        "s3_trigger_skew_2pct",
    ]
    rows_1m = [
        (ts_3m[0], 100.0, 102.0, 99.0, 101.0, 10.0, 100.0, 1.0, 500.0, 0.1),
        (ts_3m[1], 101.0, 105.0, 100.0, 102.0, 20.0, 200.0, 2.0, 510.0, 0.2),
        (ts_3m[2], 102.0, 103.0, 98.0, 100.5, 30.0, 50.0, 3.0, 520.0, -0.3),
    ]
    df_3m = base.resample_enriched_bars(pl.DataFrame(rows_1m, schema=schema, orient="row"), "3m")
    row = df_3m.row(0, named=True)
    assert df_3m.height == 1
    assert row["ts_event"] == ts_3m[2]
    assert (row["open"], row["high"], row["low"], row["close"]) == (100.0, 105.0, 98.0, 100.5)
    assert (row["volume"], row["liq_buy_usd"], row["force_cancels"]) == pytest.approx(
        (60.0, 350.0, 6.0)
    )
    assert (row["oi"], row["s3_trigger_skew_2pct"]) == pytest.approx((520.0, -0.3))
    with pytest.raises(ValueError, match="finer timeframe"):
        base.resample_enriched_bars(df_3m, "1m", source_timeframe="3m")

    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    tick_schema = [
        "ts_event",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "spread",
        "bid_sz",
        "ask_sz",
    ]
    tick_bars = pl.DataFrame(
        [
            (ts_3m[0], 100.0, 106.0, 99.0, 105.0, 40.0, 0.2, 10.0, 12.0),
            (ts_3m[1], 105.0, 106.0, 101.0, 102.0, 20.0, 0.4, 8.0, 9.0),
        ],
        schema=tick_schema,
        orient="row",
    )
    ticks = base.synthesize_ticks_from_bars(tick_bars, inst_id, price_precision=2, size_precision=4)
    quotes = [tick for tick in ticks if isinstance(tick, QuoteTick)]
    trades = [tick for tick in ticks if isinstance(tick, TradeTick)]
    assert len(ticks) == 16
    assert all(float(q.ask_price) > float(q.bid_price) for q in quotes)
    assert all(tick.ts_event <= ts_3m[1] for tick in ticks)
    assert [float(t.price) for t in trades[:4]] == pytest.approx([100.0, 99.0, 106.0, 105.0])
    assert [float(t.price) for t in trades[4:]] == pytest.approx([105.0, 106.0, 101.0, 102.0])
    assert trades[1].aggressor_side == AggressorSide.SELL
    assert trades[5].aggressor_side == AggressorSide.BUY
    for bad_precision in (True, -1):
        with pytest.raises(ValueError, match="price_precision"):
            base.synthesize_ticks_from_bars(tick_bars, inst_id, price_precision=bad_precision)

    est_close_ms = int(base.weeknight_session_close_ms(date(2026, 1, 15), 2)[0])
    edt_close_ms = int(base.weeknight_session_close_ms(date(2026, 7, 15), 2)[0])
    assert est_close_ms == _utc_ms(2026, 1, 14, 21, 1)
    assert edt_close_ms == _utc_ms(2026, 7, 14, 20, 1)

    bucket = base.TokenBucket(rate_per_sec=1000.0, capacity=2.0)
    assert bucket.rate == pytest.approx(base.MAX_ALLOWED_RPS)
    assert bucket.acquire(1.0) == 0.0
    with pytest.raises(ValueError, match="rate_per_sec"):
        base.TokenBucket(rate_per_sec=0.0)
    with pytest.raises(ValueError, match="capacity"):
        base.TokenBucket(rate_per_sec=1.0, capacity=-1.0)


# ---------------------------------------------------------------------------
# 2. Hyperliquid Adapter & Sub-Minute Trade-to-Bar Synthesizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn", "symbol", "kwargs", "expected"),
    [
        (hl.resolve_hl_instrument_id, "BTC", {}, "BTC-USD-PERP.HYPERLIQUID"),
        (hl.resolve_hl_instrument_id, "XYZ100", {"hip3": True}, "xyz:XYZ100-USD-PERP.HYPERLIQUID"),
        (hl.resolve_hl_instrument_id, "XYZ100", {"hip3": False}, "XYZ100-USD-PERP.HYPERLIQUID"),
        (
            hl.resolve_hl_instrument_id,
            "xyz:XYZ100-USD-PERP.HYPERLIQUID",
            {},
            "xyz:XYZ100-USD-PERP.HYPERLIQUID",
        ),
        (hl.canonical_hl_coin, "xyz:XYZ100-USD-PERP.HYPERLIQUID", {}, "xyz:XYZ100"),
        (hl.canonical_hl_coin, "ETH-USD-PERP", {}, "ETH"),
    ],
)
def test_hl_symbol_resolution_matrix(
    fn: Callable[..., str], symbol: str, kwargs: dict[str, Any], expected: str
) -> None:
    assert fn(symbol, **kwargs) == expected


def test_hl_presets_asset_ctx_and_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    presets = hl.build_hl_fee_presets()
    assert presets["conserv_tm"].maker < 0.0
    assert presets["retail_tt"].taker == pytest.approx(bps(0.90))

    raw_rest = _hl_asset_ctx(
        0, 100.5, 1250.5, 100.2, 100.8, oracle=100.0, markPx="101.0", funding="0.0001"
    )
    parsed_rest = hl.parse_asset_ctx_entry(raw_rest)
    assert parsed_rest["oi"] == pytest.approx(1250.5)
    assert parsed_rest["premium"] == pytest.approx(0.01)
    assert (parsed_rest["impact_bid"], parsed_rest["impact_ask"]) == pytest.approx((100.2, 100.8))
    assert parsed_rest["impact_spread_bps"] == pytest.approx((0.6 / 100.5) * 1e4)

    ws_entry = {
        "open_interest": 500.0,
        "mark_price": 200.0,
        "oracle_price": 200.0,
        "funding_rate": -0.0002,
        "impact_pxs": [199.5, 200.5],
    }
    parsed_ws = hl.parse_all_dex_asset_ctx_entry(ws_entry)
    assert parsed_ws["oi"] == pytest.approx(500.0)
    assert parsed_ws["impact_spread_bps"] == pytest.approx((1.0 / 200.0) * 1e4)

    bad_ctx = {"openInterest": True, "midPx": "0", "impactPxs": ["105", "100"]}
    assert _stream_set("oi mid_px impact_spread_bps").isdisjoint(hl.parse_asset_ctx_entry(bad_ctx))
    assert math.isnan(base.compute_impact_spread_bps(105.0, 100.0))

    with pytest.raises(ValueError, match="Unknown Hyperliquid fee_preset"):
        hl.Hyperliquid(fee_preset=cast("Any", "nope"))
    with pytest.raises(ValueError, match="environment"):
        hl.Hyperliquid(environment=cast("Any", "staging"))

    adapter = hl.Hyperliquid(
        hip3=True,
        environment=hl.HLEnvironment.TESTNET,
        fee_preset=hl.HLFeePreset.CONSERV_TM,
        private_key="0xdeadbeefsecret",
    )
    assert "0xdeadbeefsecret" not in repr(adapter)
    assert adapter.ws_url == hl.HYPERLIQUID_TESTNET_WS_URL
    assert adapter.nautilus_environment == HyperliquidEnvironment.TESTNET
    assert adapter.can_provide_symbol("BTC")
    assert not adapter.can_provide_symbol("^VIX")
    assert adapter.build_data_client_config(http_timeout_secs=15).environment == (
        HyperliquidEnvironment.TESTNET
    )
    assert isinstance(
        adapter.build_sandbox_exec_config(capital=50_000.0).fee_model, MakerTakerFeeModel
    )
    assert adapter.build_live_exec_config().environment == HyperliquidEnvironment.TESTNET
    with pytest.raises(TypeError, match="Nautilus FeeModel"):
        adapter.build_sandbox_exec_config(fee_model=cast("Any", "bad"))

    monkeypatch.delenv("HL_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HYPERLIQUID_PRIVATE_KEY", raising=False)
    with pytest.raises(base.AdapterAuthError):
        hl.Hyperliquid(env_file=tmp_path / "missing.env").build_live_exec_config()

    empty_bundle = adapter.load_backtest(
        SimpleNamespace(traded_symbols=(), tradable_symbols=None), timeframe="1h"
    )
    assert empty_bundle is not None and empty_bundle.instruments == {}


def test_hl_universe_listing_cache_bulk_aux_and_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[dict[str, Any]] = []
    delisted = {"name": "DEAD", "isDelisted": True}
    core_meta = [*({"name": f"COIN{idx:03d}"} for idx in range(210)), delisted]
    core_ctxs = [
        _hl_asset_ctx(
            1_000_000 + idx * 100,
            10.0 + idx * 0.1,
            500 + idx,
            9.99 + idx * 0.1,
            10.01 + idx * 0.1,
        )
        for idx in range(210)
    ]
    core_ctxs.append({"dayNtlVlm": "999999999"})
    hip3_ctx = _hl_asset_ctx(50_000_000, 20000.0, 1200.0, 19995.0, 20005.0, oracle=19990.0)
    injected_503 = False

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal injected_503
        body = json.loads(req.content.decode("utf-8"))
        posts.append(body)
        req_type = body.get("type")
        if req_type == "metaAndAssetCtxs":
            if not injected_503:
                injected_503 = True
                return httpx.Response(503, text="busy")
            if body.get("dex") == "xyz":
                return httpx.Response(
                    200, json=[{"universe": [{"name": "xyz:XYZ100"}]}, [hip3_ctx]]
                )
            return httpx.Response(200, json=[{"universe": core_meta}, core_ctxs])
        if req_type == "meta":
            return httpx.Response(200, json={"universe": [*core_meta[:3], delisted]})
        if req_type == "candleSnapshot":
            ts = 1_700_000_000_000 if body["req"]["coin"] == "BTC" else 1_710_000_000_000
            return httpx.Response(200, json=[{"t": ts + 86_400_000}, {"t": ts}])
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    top3 = hl.discover_hl_universe(
        top_n=3,
        min_day_ntl_vlm=1e6,
        include_hip3=True,
        exclude=("COIN209",),
        transport=transport,
        sleeper=_noop_sleep,
    )
    assert top3 == ["xyz:XYZ100", "COIN208", "COIN207"]

    # Exercise Hyperliquid adapter wrapper methods: poll_live_aux, fetch_asset_ctxs,
    # discover_universe, fetch_listing_timestamps_ms, and fetch_perp_universe
    posts.clear()
    with hl.Hyperliquid(hip3=False, transport=transport, sleeper=_noop_sleep) as adapter:
        polled = adapter.poll_live_aux(
            [f"COIN{idx:03d}" for idx in range(210)],
            _stream_set("mid_px impact_bid impact_ask impact_spread_bps"),
        )
        assert len(polled) == 210
        assert len(posts) == 1
        assert polled["COIN000"]["impact_spread_bps"] == pytest.approx((0.02 / 10.0) * 1e4)

        asset_ctxs = adapter.fetch_asset_ctxs(["COIN000", "COIN001"])
        assert asset_ctxs["COIN000"]["oi"] == pytest.approx(500.0)
        assert asset_ctxs["COIN001"]["oi"] == pytest.approx(501.0)

        assert adapter.discover_universe(top_n=2, min_day_ntl_vlm=1e6, include_hip3=True) == [
            "xyz:XYZ100",
            "COIN209",
        ]
        assert adapter.fetch_perp_universe(exclude=("COIN001",)) == ["COIN000", "COIN002"]

        cache_file = tmp_path / "listings.json"
        posts.clear()
        listings = adapter.fetch_listing_timestamps_ms(
            ["BTC", "ETH-USD-PERP.HYPERLIQUID"], cache_path=cache_file
        )
        assert listings == {"BTC": 1_700_000_000_000, "ETH": 1_710_000_000_000}
        assert len(posts) == 2

        posts.clear()
        assert (
            adapter.fetch_listing_timestamps_ms(["BTC", "ETH"], cache_path=cache_file) == listings
        )
        assert posts == []

        cache_file.write_text("{corrupt", encoding="utf-8")
        assert adapter.fetch_listing_timestamps_ms(["BTC"], cache_path=cache_file) == {
            "BTC": 1_700_000_000_000
        }

    # fetch_perp_universe also works cleanly inside an active asyncio event loop
    class _FakeNautilusHttp:
        def __init__(self, *, environment: Any, timeout_secs: int) -> None:
            del environment, timeout_secs

        async def load_instrument_definitions(self, **_kw: Any) -> list[Any]:
            await asyncio.sleep(0)
            ids = ("BTC-USD-PERP.HYPERLIQUID", "xyz:XYZ100-USD-PERP.HYPERLIQUID")
            return [SimpleNamespace(id=InstrumentId.from_str(raw_id)) for raw_id in ids]

    monkeypatch.setattr(hl, "HyperliquidHttpClient", _FakeNautilusHttp)

    async def _inside_running_loop() -> list[str]:
        return hl.Hyperliquid(hip3=False).fetch_perp_universe()

    assert asyncio.run(_inside_running_loop()) == ["BTC"]


def test_hl_trade_bar_aggregator_buckets_late_dup_and_flush() -> None:
    assert hl.is_sub_minute_timeframe("5s")
    assert hl.is_sub_minute_timeframe("30s")
    assert not hl.is_sub_minute_timeframe("1m")
    assert hl.HYPERLIQUID_MAINNET_WS_URL.startswith("wss://")

    aggregator = hl.HyperliquidTradeBarAggregator("5s")
    base_ms = 1_750_000_000_000

    def _ws_msg(
        px: str, sz: str, side: str, offset_ms: int, tid: int | None = None
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "coin": "BTC",
            "px": px,
            "sz": sz,
            "side": side,
            "time": base_ms + offset_ms,
        }
        if tid is not None:
            row["tid"] = tid
        return row

    rows = [
        _ws_msg("100.0", "2.0", "B", 100, 1),
        _ws_msg("105.0", "1.0", "A", 500, 2),
        _ws_msg("105.0", "1.0", "A", 500, 2),  # duplicate tid
        _ws_msg("98.0", "3.0", "B", 4999, 3),
        _ws_msg("-1", "1.0", "B", 1000),  # invalid negative price
        _ws_msg("100", "1.0", "X", 1000),  # invalid side
    ]
    assert aggregator.ingest_ws_message({"channel": "trades", "data": rows}) == []
    assert aggregator.duplicate_trades_dropped == 1
    assert aggregator.next_flush_deadline_ns() == (base_ms + 5_000) * NS_PER_MS

    close_t1_ns = (base_ms + 5_000) * NS_PER_MS
    closed = aggregator.ingest_trade(
        coin="BTC", price=101.0, size=1.0, side="B", ts_ns=close_t1_ns, tid=4
    )
    expected_bar = hl.SynthesizedBar(
        "BTC", close_t1_ns, 100.0, 105.0, 98.0, 98.0, 6.0, 599.0, 494.0, 105.0, 3
    )
    assert closed == [expected_bar]
    assert closed[0].aux_dict() == pytest.approx(
        {"quote_vol": 599.0, "buy_vol": 494.0, "sell_vol": 105.0}
    )

    late_ns = (base_ms + 2_000) * NS_PER_MS
    assert (
        aggregator.ingest_trade(coin="BTC", price=50.0, size=10.0, side="A", ts_ns=late_ns, tid=99)
        == []
    )
    assert aggregator.late_trades_dropped == 1

    flushed = aggregator.flush_closed((base_ms + 10_000) * NS_PER_MS)
    assert len(flushed) == 1
    assert flushed[0].ts_event == (base_ms + 10_000) * NS_PER_MS
    assert aggregator.flush_closed((base_ms + 15_000) * NS_PER_MS) == []
    assert aggregator.bars_emitted == 2

    aggregator.reset()
    assert (aggregator.bars_emitted, aggregator.trades_processed) == (0, 0)


_TRADE_EVENT_STRATEGY = st.tuples(
    st.sampled_from(["BTC", "ETH"]),
    st.integers(0, 24_999),
    st.floats(1.0, 10_000.0, allow_nan=False, allow_infinity=False),
    st.floats(0.001, 100.0, allow_nan=False, allow_infinity=False),
    st.sampled_from(["B", "A"]),
)


@settings(max_examples=25, deadline=None)
@given(trades=st.lists(_TRADE_EVENT_STRATEGY, min_size=1, max_size=40))
def test_hl_trade_bar_ohlcv_property(trades: list[tuple[str, int, float, float, str]]) -> None:
    aggregator = hl.HyperliquidTradeBarAggregator("5s")
    base_ms = 1_750_000_000_000
    ordered = sorted(trades, key=lambda row: row[1])
    emitted: list[hl.SynthesizedBar] = []
    for idx, (coin, offset_ms, px, sz, side) in enumerate(ordered):
        ts_ns = (base_ms + offset_ms) * NS_PER_MS
        emitted.extend(
            aggregator.ingest_trade(
                coin=coin, price=px, size=sz, side=side, ts_ns=ts_ns, tid=idx + 1
            )
        )
    emitted.extend(aggregator.flush_closed((base_ms + 30_000) * NS_PER_MS))

    last_ts_by_coin: dict[str, int] = {}
    for bar in emitted:
        assert bar.low <= bar.open <= bar.high
        assert bar.low <= bar.close <= bar.high
        assert bar.volume > 0.0
        assert bar.quote_vol == pytest.approx(bar.buy_vol + bar.sell_vol, rel=1e-9)
        assert bar.ts_event % (5_000 * NS_PER_MS) == 0
        assert bar.coin not in last_ts_by_coin or bar.ts_event > last_ts_by_coin[bar.coin]
        last_ts_by_coin[bar.coin] = bar.ts_event
    assert sum(bar.volume for bar in emitted) == pytest.approx(
        sum(row[3] for row in ordered), rel=1e-9
    )
    assert sum(bar.trade_count for bar in emitted) == len(ordered)


def test_hl_live_trade_bar_stream_chunking_flush_and_reconnect() -> None:
    sent: list[dict[str, Any]] = []
    statuses: list[tuple[str, dict[str, Any]]] = []
    base_ms = 1_750_000_000_000
    clock_ns = (base_ms + 2_000) * NS_PER_MS
    btc_chunk_attempts = 0

    def _ws_trade_frame(coin: str, px: str, sz: str, side: str, dt_ms: int, tid: int) -> str:
        row = {"coin": coin, "px": px, "sz": sz, "side": side, "time": base_ms + dt_ms, "tid": tid}
        return json.dumps({"channel": "trades", "data": [row]})

    def _script_for_sub(msg: dict[str, Any]) -> list[str | Exception]:
        nonlocal btc_chunk_attempts
        coin = msg.get("subscription", {}).get("coin")
        if coin == "BTC":
            btc_chunk_attempts += 1
            if btc_chunk_attempts == 1:
                return [
                    _ws_trade_frame("BTC", "50000", "0.5", "B", 1000, 1),
                    ConnectionResetError("drop"),
                ]
            return [_ws_trade_frame("ETH", "3000", "2.0", "A", 1200, 2)]
        if coin == "SOL":
            return [_ws_trade_frame("SOL", "150", "4.0", "B", 1500, 3)]
        return []

    def _ws_connect(_url: str, **_kw: Any) -> _RoutedFakeWs:
        return _RoutedFakeWs(sent, _script_for_sub)

    adapter = hl.Hyperliquid(hip3=False)
    stream = adapter.build_trade_bar_stream(
        ["BTC-USD-PERP.HYPERLIQUID", "ETH", "SOL"],
        timeframe="5s",
        max_symbols_per_ws=2,
        flush_grace_secs=0.0,
        flush_poll_secs=0.02,
        reconnect_initial_secs=0.02,
        reconnect_max_secs=0.05,
        on_status=lambda conn_name, event: statuses.append((conn_name, event)),
        ws_connect=_ws_connect,
        clock_ns=lambda: clock_ns,
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",))
    with stream:
        assert wait_until(lambda: stream.trades_processed >= 3 and stream.reconnect_count >= 1)
        clock_ns = (base_ms + 6_000) * NS_PER_MS
        assert wait_until(lambda: stream.bars_emitted >= 3)
        bars = stream.drain()

    assert [bar.coin for bar in bars] == ["BTC", "ETH", "SOL"]
    assert all(bar.ts_event == (base_ms + 5_000) * NS_PER_MS for bar in bars)
    subscribed = {msg["subscription"]["coin"] for msg in sent if msg.get("method") == "subscribe"}
    assert {"BTC", "ETH", "SOL"}.issubset(subscribed)
    assert any(ev.get("type") == "disconnected" for _, ev in statuses)


# ---------------------------------------------------------------------------
# 3. Binance Vision Adapter (Parsers, Funding, Cache, Backtest & Configs)
# ---------------------------------------------------------------------------


def test_binance_s3_kline_funding_parsers_and_resampling() -> None:
    prefix = "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m"
    xml_keys = [f"{prefix}-2026-01.zip.CHECKSUM", f"{prefix}-2026-02.zip", f"{prefix}-2026-01.zip"]
    keys, next_token = bn.parse_s3_listing_xml(
        _s3_listing_xml(xml_keys, truncated=True, next_token="tok-2")
    )
    assert keys == [f"{prefix}-2026-01.zip", f"{prefix}-2026-02.zip"]
    assert next_token == "tok-2"
    with pytest.raises(base.AdapterError, match="Malformed"):
        bn.parse_s3_listing_xml("<broken")

    jan_start_ms = _utc_ms(2026, 1, 1)
    df_ms = bn.parse_binance_klines_csv(_kline_csv(jan_start_ms, 3, with_bom=True), timeframe="1m")
    df_us = bn.parse_binance_klines_csv(
        _kline_csv(jan_start_ms, 3, include_header=False, microseconds=True), timeframe="1m"
    )
    assert df_ms["ts_event"].to_list() == df_us["ts_event"].to_list()
    assert df_ms["ts_event"][0] == (jan_start_ms + MIN_MS) * NS_PER_MS

    rows_110 = [
        f"{jan_start_ms + idx * MIN_MS},100,101,99,{'0' if idx == 109 else '100'},"
        f"{'0' if idx < 105 else '0.5'},{jan_start_ms + (idx + 1) * MIN_MS - 1},0,0,0,0,0"
        for idx in range(110)
    ]
    df_prefix = bn.parse_binance_klines_csv("\n".join(rows_110).encode(), timeframe="1m")
    assert df_prefix.height == 109
    assert df_prefix["volume"][-1] == pytest.approx(0.5)
    assert bn.parse_binance_klines_csv(b"", timeframe="1m").is_empty()
    with pytest.raises(base.AdapterError, match="at least 6 columns"):
        bn.parse_binance_klines_csv(b"1,2,3\n", timeframe="1m")

    assert bn.snap_funding_ts_ms(jan_start_ms + 12) == jan_start_ms
    assert bn.snap_funding_ts_ms(jan_start_ms + 59_990) == jan_start_ms + MIN_MS

    df_1m = bn.parse_binance_klines_csv(_kline_csv(jan_start_ms, 1440), timeframe="1m")
    df_1d = bn.parse_binance_klines_csv(
        _kline_csv(jan_start_ms, 1, step_ms=24 * HOUR_MS), timeframe="1d"
    )
    funding_rows = [
        (jan_start_ms + 3, 5e-4),
        (jan_start_ms + 8 * HOUR_MS + 1, 1e-4),
        (jan_start_ms + 16 * HOUR_MS + 2, 2e-4),
        (jan_start_ms + 24 * HOUR_MS + 1, 3e-4),
    ]
    funding_df = bn.parse_binance_funding_csv(_funding_csv(funding_rows, interval_hours=None))
    aligned_1m = bn.align_binance_funding(df_1m, funding_df, timeframe="1m")
    assert aligned_1m["funding"][0] == pytest.approx(0.0005)
    assert aligned_1m["funding_settlement"][0] == pytest.approx(0.0)
    assert aligned_1m["funding_settlement"].sum() == pytest.approx(0.0006)

    resampled_1d = bn.resample_binance_bars(
        aligned_1m, source_timeframe="1m", target_timeframe="1d"
    )
    aligned_1d = bn.align_binance_funding(df_1d, funding_df, timeframe="1d")
    assert resampled_1d["ts_event"].to_list() == aligned_1d["ts_event"].to_list()
    assert resampled_1d["funding_settlement"][0] == pytest.approx(
        aligned_1d["funding_settlement"][0]
    )
    assert resampled_1d["funding"][0] == pytest.approx(aligned_1d["funding"][0])

    t4_ms = _utc_ms(2026, 1, 1, 4, 0)
    bars_5m = _bars_df(
        "ts_event", _ms_to_ns(t4_ms - 5 * MIN_MS, t4_ms + 5 * MIN_MS), [100.0, 100.0]
    )
    aligned_5m = bn.align_binance_funding(
        bars_5m,
        pl.DataFrame({"ts_event": _ms_to_ns(t4_ms), "funding_rate": [0.0004]}),
        timeframe="5m",
    )
    assert aligned_5m["funding_settlement"].to_list() == pytest.approx([0.0, 0.0])
    assert aligned_5m["funding"][1] == pytest.approx(0.0004)

    monday_ms = _utc_ms(2026, 1, 5)
    daily_10 = bn.parse_binance_klines_csv(
        _kline_csv(monday_ms, 10, step_ms=24 * HOUR_MS), timeframe="1d"
    )
    df_1w = bn.resample_binance_bars(daily_10, source_timeframe="1d", target_timeframe="1w")
    assert df_1w.height == 1
    assert df_1w["ts_event"][0] == (monday_ms + 7 * 24 * HOUR_MS) * NS_PER_MS


_USDM_CONFIG_KWARGS: dict[str, Any] = {
    "market": bn.BinanceMarket.USDM,
    "environment": "testnet",
    "max_retries": 4,
    "use_usdm_raw_trades": True,
    "futures_leverages": {"BTCUSDT": 5},
    "futures_margin_types": {"BTCUSDT": BinanceMarginType.ISOLATED},
}


@pytest.mark.parametrize(
    ("kwargs", "product_type", "environment", "us", "spot_mode"),
    [
        (_USDM_CONFIG_KWARGS, BinanceProductType.USD_M, BinanceEnvironment.TESTNET, False, None),
        (
            {"market": bn.BinanceMarket.SPOT, "environment": "live"},
            BinanceProductType.SPOT,
            BinanceEnvironment.LIVE,
            False,
            None,
        ),
        (
            {"market": bn.BinanceMarket.SPOT, "us": True},
            BinanceProductType.SPOT,
            BinanceEnvironment.LIVE,
            True,
            BinanceSpotMarketDataMode.Json,
        ),
        (
            {"market": bn.BinanceMarket.COINM, "environment": "demo"},
            BinanceProductType.COIN_M,
            BinanceEnvironment.DEMO,
            False,
            None,
        ),
    ],
)
def test_binance_config_matrix(
    kwargs: dict[str, Any],
    product_type: BinanceProductType,
    environment: BinanceEnvironment,
    us: bool,
    spot_mode: BinanceSpotMarketDataMode | None,
) -> None:
    configs = bn.build_nautilus_binance_configs(**kwargs)
    assert configs.data.product_type == product_type
    assert configs.data.environment == environment
    assert configs.data.us is us
    assert configs.execution.us is us
    if spot_mode is not None:
        assert configs.data.spot_market_data_mode == spot_mode
    if "max_retries" in kwargs:
        assert configs.data.max_retries == 4
        assert configs.data.use_usdm_raw_trades is True
        assert configs.execution.futures_leverages == {"BTCUSDT": 5}


def test_binance_symbols_presets_and_us_spot_regression() -> None:
    assert bn.BinanceVision is bn.Binance
    assert "usdm" in bn.BINANCE_FEE_PRESETS
    assert bn.canonical_binance_symbol("btcusdt-perp.binance") == "BTCUSDT"
    assert bn.resolve_binance_instrument_id("BTCUSDT", market="usdm") == "BTCUSDT-PERP.BINANCE"
    assert bn.resolve_binance_instrument_id("BTCUSDT", market="spot") == "BTCUSDT.BINANCE"
    assert bn.resolve_binance_instrument_id("BTCUSD_PERP", market="coinm") == "BTCUSD_PERP.BINANCE"
    assert bn.build_binance_fee_presets()["tradfi_perp"].maker == 0.0

    us_spot = bn.Binance(market="spot").build_nautilus_configs(us=True)
    assert us_spot.data.us is True
    assert us_spot.data.spot_market_data_mode == BinanceSpotMarketDataMode.Json
    with pytest.raises(ValueError, match="Spot"):
        bn.build_nautilus_binance_configs(market=bn.BinanceMarket.USDM, us=True)


@pytest.mark.parametrize(
    ("kwargs", "exc_cls", "match"),
    [
        ({"fees": Fees(maker=0.0, taker=0.0), "fee_preset": "usdm"}, ValueError, "not both"),
        ({"market": "invalid"}, ValueError, "market"),
        ({"timeout_s": 0.0}, ValueError, "timeout_s"),
        ({"fees": 0.001}, TypeError, "Fees instance"),
    ],
)
def test_binance_init_validation_matrix(
    kwargs: dict[str, Any], exc_cls: type[Exception], match: str
) -> None:
    with pytest.raises(exc_cls, match=match):
        bn.Binance(**cast("Any", kwargs))


def test_binance_cache_markets_and_instruments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jan_ms = _utc_ms(2026, 1, 1)
    feb_ms = _utc_ms(2026, 2, 1)
    um_root = "data/futures/um"
    kline_jan = f"{um_root}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"
    kline_feb = f"{um_root}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip"
    kline_mar1 = f"{um_root}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-03-01.zip"
    fund_jan = f"{um_root}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-01.zip"
    fund_feb = f"{um_root}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-02.zip"
    zips = {
        kline_jan: _zip_bytes("jan.csv", _kline_csv(jan_ms, 15, start_price=90_000.0)),
        kline_feb: _zip_bytes("feb.csv", _kline_csv(feb_ms, 15, start_price=95_000.0)),
        kline_mar1: _zip_bytes("m1.csv", _kline_csv(_utc_ms(2026, 3, 1), 5, start_price=96_000.0)),
        fund_jan: _zip_bytes("fj.csv", _funding_csv([(jan_ms + 8 * HOUR_MS, 0.0001)])),
        fund_feb: _zip_bytes("ff.csv", _funding_csv([(feb_ms + 8 * HOUR_MS, 0.0002)])),
    }
    feb_funding_published = False
    request_urls: list[str] = []

    def _s3_handler(req: httpx.Request) -> httpx.Response:
        request_urls.append(str(req.url))
        if req.url.params.get("list-type") == "2":
            prefix = req.url.params["prefix"]
            token = req.url.params.get("continuation-token")
            if prefix == f"{um_root}/monthly/klines/BTCUSDT/1m/":
                xml = (
                    _s3_listing_xml([kline_jan], truncated=True, next_token="p2")
                    if token is None
                    else _s3_listing_xml([kline_feb])
                )
                return httpx.Response(200, text=xml)
            if prefix == f"{um_root}/daily/klines/BTCUSDT/1m/":
                return httpx.Response(
                    200, text=_s3_listing_xml([f"{prefix}BTCUSDT-1m-2026-01-15.zip", kline_mar1])
                )
            if prefix == f"{um_root}/monthly/fundingRate/BTCUSDT/":
                fkeys = [fund_jan, fund_feb] if feb_funding_published else [fund_jan]
                return httpx.Response(200, text=_s3_listing_xml(fkeys))
            return httpx.Response(404)
        key = req.url.path.lstrip("/")
        return httpx.Response(200, content=zips[key]) if key in zips else httpx.Response(404)

    cache_dir = tmp_path / "bn_cache"
    with _make_binance_adapter(_s3_handler, market="usdm", cache_dir=cache_dir) as adapter:

        def _bar_height(
            start: str | None = None, end: str | None = None, tf_str: str = "1m", **kw: Any
        ) -> int:
            bundle = adapter.load_bars("BTCUSDT", timeframe=tf_str, start=start, end=end, **kw)
            return bundle.bars["BTCUSDT"][tf_str].height

        assert _bar_height("2026-01-01", "2026-01-31") == 15
        assert _bar_height("2026-02-01", "2026-02-28") == 15

        feb_funding_published = True
        request_urls.clear()
        assert _bar_height("2026-01-01", "2026-02-28") == 30
        assert any("fundingRate" in url for url in request_urls)
        assert not any("klines" in url for url in request_urls)

        request_urls.clear()
        assert _bar_height("2026-01-01", "2026-02-15", "5m") == 6
        assert request_urls == []

        assert _bar_height("2026-01-01", "2026-03-01", include_daily=True) == 35
        assert any("2026-03-01.zip" in url for url in request_urls)
        assert not any("2026-01-15.zip" in url for url in request_urls)

        # Self-healing on missing parquet or corrupt meta JSON
        (cache_dir / "klines" / "BTCUSDT_1m.parquet").unlink()
        request_urls.clear()
        assert _bar_height("2026-01-01", "2026-01-31") == 15
        assert request_urls

        (cache_dir / "klines" / "BTCUSDT_1m.meta.json").write_text("{corrupt", "utf-8")
        request_urls.clear()
        assert _bar_height() == 30
        assert request_urls

        # Concurrent readers on cached parquet
        worker_errors: list[Exception] = []

        def _worker() -> None:
            try:
                assert _bar_height("2026-01-01", "2026-02-28") == 30
            except Exception as exc:
                worker_errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert worker_errors == []

        bad_calls: Sequence[tuple[tuple[Any, ...], dict[str, Any], str]] = (
            (([],), {}, "at least one symbol"),
            (("BTCUSDT",), {"timeframe": "5s"}, "minimum supported timeframe"),
            (("BTCUSDT",), {"start": "2026-02-01", "end": "2026-01-01"}, "must be <="),
            (("../etc/passwd",), {}, "Invalid Binance symbol"),
        )
        for args, kwargs, match in bad_calls:
            with pytest.raises(ValueError, match=match):
                cast("Any", adapter).load_bars(*args, **kwargs)

    entries = [
        {"start": None, "end": "2026-01-31", "daily": False, "unbounded_as_of": "2026-02-15"}
    ]
    assert range_covered(
        entries, req_start=None, req_end=None, require_daily=False, today=date(2026, 2, 15)
    )
    assert not range_covered(
        entries, req_start=None, req_end=None, require_daily=False, today=date(2026, 2, 16)
    )

    spot_key = "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2026-01.zip"
    spot_handler = _s3_mock_handler(
        {"data/spot/monthly/klines/BTCUSDT/1d/": _s3_listing_xml([spot_key])},
        {spot_key: b"corrupt-zip"},
    )
    with _make_binance_adapter(
        spot_handler, market="spot", cache_dir=tmp_path / "spot_cache"
    ) as spot:
        assert not spot.include_funding
        with pytest.raises(base.AdapterError, match="Corrupt Binance Vision zip"):
            spot.load_bars("BTCUSDT", timeframe="1d", start="2026-01-01", end="2026-01-31")

    coinm_key = "data/futures/cm/monthly/klines/BTCUSD_PERP/1d/BTCUSD_PERP-1d-2026-01.zip"
    coinm_zip = _zip_bytes("cm.csv", _kline_csv(jan_ms, 2, step_ms=24 * HOUR_MS))
    coinm_handler = _s3_mock_handler(
        {"data/futures/cm/monthly/klines/BTCUSD_PERP/1d/": _s3_listing_xml([coinm_key])},
        {coinm_key: coinm_zip},
    )
    with _make_binance_adapter(
        coinm_handler, market="coinm", cache_dir=tmp_path / "coinm_cache"
    ) as coinm:
        assert coinm.include_funding
        coinm_bundle = coinm.load_bars(
            "BTCUSD_PERP", timeframe="1d", start="2026-01-01", end="2026-01-31"
        )
        assert coinm_bundle.bars["BTCUSD_PERP"]["1d"].height == 2
        assert coinm_bundle.instruments["BTCUSD_PERP"] == "BTCUSD_PERP.BINANCE"

    captured: dict[str, Any] = {}

    async def _fake_load_instruments(cfg: Any) -> list[object]:
        captured["cfg"] = cfg
        return ["INST"]

    monkeypatch.setattr(binance_adapter_mod, "load_binance_instruments", _fake_load_instruments)
    loaded = asyncio.run(
        bn.Binance(market="usdm").load_nautilus_instruments(load_ids="BTCUSDT-PERP.BINANCE")
    )
    assert loaded == ["INST"]
    assert captured["cfg"].instrument_provider.load_ids == ["BTCUSDT-PERP.BINANCE"]


def test_binance_capabilities_and_load_backtest_e2e_perp_funding(tmp_path: Path) -> None:
    """Binance capabilities & load_backtest wire into Strategy().use() and settle exact funding."""
    jan_ms = _utc_ms(2026, 1, 1)
    um_root = "data/futures/um"
    kline_key = f"{um_root}/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
    fund_key = f"{um_root}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-01.zip"

    # Flat 100.0 prices over 24 hourly bars, 8h funding settlements at 08:00 (0.001) & 16:00 (0.002)
    flat_rows = [
        "open_time,open,high,low,close,volume,close_time,quote_volume,"
        "count,taker_buy_volume,taker_buy_quote_volume,ignore",
        *[
            f"{jan_ms + i * HOUR_MS},100.00,101.00,99.00,100.00,50,"
            f"{jan_ms + (i + 1) * HOUR_MS - 1},5000,10,25,2500,0"
            for i in range(24)
        ],
    ]
    kline_zip = _zip_bytes("btc_1h.csv", "\n".join(flat_rows) + "\n")
    fund_zip = _zip_bytes(
        "btc_fund.csv",
        _funding_csv([(jan_ms + 8 * HOUR_MS, 0.001), (jan_ms + 16 * HOUR_MS, 0.002)]),
    )
    handler = _s3_mock_handler(
        {
            f"{um_root}/monthly/klines/BTCUSDT/1h/": _s3_listing_xml([kline_key]),
            f"{um_root}/monthly/fundingRate/BTCUSDT/": _s3_listing_xml([fund_key]),
        },
        {kline_key: kline_zip, fund_key: fund_zip},
    )

    with _make_binance_adapter(
        handler, market="usdm", fees=Fees(0.0, 0.0), cache_dir=tmp_path / "e2e_bn"
    ) as adapter:
        caps = adapter.capabilities()
        assert caps.tradeable is True
        assert "funding" in caps.provides_streams
        assert "funding_settlement" in caps.provides_streams

        strat = (
            nt.Strategy("binance_funding_e2e")
            .use(adapter)
            .long(enter=close > 0.0, exit=False)
            .size(qty=10.0)
        )
        plan = strat.inspect(timeframe="1h", instruments=["BTCUSDT-PERP.BINANCE"])
        assert plan.adapter_names == ("binance_usdm",)

        res = nt.run(
            strat,
            timeframe="1h",
            symbol="BTCUSDT",
            start="2026-01-01",
            end="2026-01-01",
            capital=10_000.0,
            settle_funding=True,
        )
        # Long 10 units @ 100 = 1000 notional; settles 0.001 + 0.002 = 0.003 -> -3.00 funding PnL
        assert res.metrics["total_funding_pnl"] == pytest.approx(-3.0, abs=1e-6)
        assert res.final_equity == pytest.approx(9_997.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. 0xArchive Client, 1m/1h/4h Fast Paths, Barbell Books, Caches & WS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "match"),
    [
        (httpx.Response(200, json=["not", "an", "object"]), "JSON object"),
        (httpx.Response(200, text="{broken"), "malformed JSON"),
    ],
)
def test_ox_malformed_json_errors(response: httpx.Response, match: str) -> None:
    with (
        _make_ox_client(lambda _r: response) as client,
        pytest.raises(base.AdapterRequestError, match=match),
    ):
        client.get_json("/v1/bad")


def test_ox_client_pagination_fast_vs_raw_and_liquidations() -> None:
    calls: list[tuple[str, bytes, dict[str, str]]] = []
    dirty_candle = {
        "timestamp": True,
        "t": T0_MS,
        "open": {"a": 1},
        "o": 100.0,
        "high": [1],
        "h": 102.0,
        "low": False,
        "l": 99.0,
        "close": True,
        "c": 101.0,
        "volume": True,
        "x": {"a": 1},
    }
    clean_candle = {
        **_candle_row(T0_MS + MIN_MS, (101.0, 104.0, 100.5, 103.0, 25.0)),
        "t": T0_MS + MIN_MS,
        "x": [1],
    }
    candle_rows = [dirty_candle, clean_candle, {"t": T0_MS + 2 * MIN_MS, "close": True, "x": "m"}]
    oi_rows = [
        _oi_row(T0_MS + 30_000, 0.0, 0.0, 0.0, 0.0, oracle_price=0.0, spread=True, x={"k": 1}),
        _oi_row(T0_MS + 90_000, 750.0, 100.0, 102.5, 103.0, x=[3]),
    ]
    funding_rows = [
        {"timestamp": T0_MS + 30_000, "premium": 0.0, "funding_rate": 0.0},
        {"timestamp": T0_MS + 90_000, "premium": -0.0001, "funding_rate": 0.0002},
    ]
    vol_rows = [
        {"t": T0_MS, "short_usd": True, "long_usd": {"b": 1}},
        {"t": T0_MS + MIN_MS, "short_usd": 400.0, "long_usd": False},
    ]
    flow_rows = [
        {"t": T0_MS, "orders_force_canceled": True},
        {"t": T0_MS + MIN_MS, "orders_force_canceled": 12.0},
    ]
    liq_rows = [
        {"timestamp": T0_MS + 15_000, "side": "short", "price": 100.0, "size": 2.0},
        {"timestamp": T0_MS + 25_000, "side": "long", "usd": 150.0},
    ]
    routes = {
        "/candles/": _json_ok(candle_rows, meta={"has_more": False}),
        "/openinterest/": _json_ok(oi_rows),
        "/funding/": _json_ok(funding_rows),
        "/volume": _json_ok(vol_rows),
        "/flow": _json_ok(flow_rows),
        "/orderbook/": _json_ok([_orderbook_row(T0_MS + 59_000, 100.0, 4.0, 101.0, 6.0)]),
        "/trades/": _json_ok([_trade_row(T0_MS + 10_000, "B", 100.8, 3.0, 1, 10, True)]),
        "/liquidations/": _json_ok(liq_rows),
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        path, raw_path, params = req.url.path, req.url.raw_path, dict(req.url.params)
        calls.append((path, raw_path, params))
        assert req.headers["X-API-Key"] == "secret-oxa-key"
        assert req.headers["0xArchive-Version"] == ox.OXARCHIVE_VERSION
        if path == "/v1/test/pages":
            row = (
                {"timestamp": T0_MS, "v": 1}
                if params.get("cursor") is None
                else {"timestamp": T0_MS + 1000, "v": 2}
            )
            return _json_ok([row], meta={"next_cursor": "c2", "has_more": True})
        for key, resp in routes.items():
            matched = path.endswith(key) if key in ("/volume", "/flow") else key in path
            if matched:
                return resp
        return _json_ok()

    with _make_ox_client(_handler, api_key="secret-oxa-key") as client:
        assert "secret-oxa-key" not in repr(client)
        paged = client.fetch_paginated("/v1/test/pages", T0_MS, T0_MS + 10_000, limit=1)
        assert [row["v"] for row in paged] == [1, 2]

        calls.clear()
        fast_streams = _stream_set(
            "oi oracle_px mark_px spread funding premium liq_buy_usd liq_sell_usd force_cancels"
        )
        df_fast = client.fetch_enriched_window(
            "xyz:XYZ100", T0_MS, T0_MS + 3 * MIN_MS, required_streams=fast_streams
        )
        assert any(b"/v1/hyperliquid/hip3/candles/xyz%3AXYZ100" in rp for _, rp, _ in calls)
        assert not any("/orderbook/" in p or "/trades/" in p for p, _, _ in calls)
        assert [int(pr["end"]) for p, _, pr in calls if "/candles/" in p] == [
            T0_MS + 3 * MIN_MS - 1
        ]
        assert df_fast.height == 2
        assert math.isnan(df_fast["spread"][0])
        assert df_fast["spread"][1] == pytest.approx(0.5)
        _assert_columns_approx(
            df_fast,
            open=[100.0, 101.0],
            close=[101.0, 103.0],
            volume=[0.0, 25.0],
            oi=[0.0, 750.0],
            funding=[0.0, 0.0002],
            liq_buy_usd=[0.0, 400.0],
            force_cancels=[0.0, 12.0],
        )

        df_empty = client.fetch_enriched_window(
            "xyz:XYZ100", T0_MS, T0_MS, required_streams=fast_streams
        )
        assert df_empty.is_empty()
        assert df_empty.schema == df_fast.schema

        calls.clear()
        raw_streams = _stream_set("bid_sz ask_sz buy_vol liq_buy_usd")
        df_raw = client.fetch_enriched_window(
            "BTC", T0_MS, T0_MS + MIN_MS, required_streams=raw_streams
        )
        assert df_raw.height == 1
        _assert_columns_approx(df_raw, bid_sz=[4.0], buy_vol=[3.0], liq_buy_usd=[200.0])
        assert any("/orderbook/" in p for p, _, _ in calls)
        assert any("/trades/" in p for p, _, _ in calls)
        assert client.fetch_liquidations_window("BTC", T0_MS, T0_MS + MIN_MS) == [
            base.LiquidationTick(T0_MS + 15_000, "BTC", base.LiquidationSide.SHORT, 200.0),
            base.LiquidationTick(T0_MS + 25_000, "BTC", base.LiquidationSide.LONG, 150.0),
        ]

    single_candle = _candle_row(T0_MS, (100.0, 101.0, 99.0, 100.5, 1.0), short_keys=True)
    with _make_ox_client(
        lambda req: _json_ok([single_candle]) if "/candles/" in req.url.path else _json_ok()
    ) as client:
        df_missing_aux = client.fetch_enriched_window(
            "BTC", T0_MS, T0_MS + MIN_MS, required_streams=_stream_set("oi mark_px funding")
        )
        assert df_missing_aux.height == 1
        for col in ("oi", "mark_px", "funding"):
            assert col in df_missing_aux.columns
            assert math.isnan(df_missing_aux[col][0])


def test_ox_barbell_books_causality_and_live_poller() -> None:
    liq_levels = [
        (98.4, 999_999, 100),
        (98.5, 10_000, 500),
        (99.5, 25_000, 300),
        (100.0, 77_777, 88_888),
        (100.8, 400, 40_000),
        (101.49, 200, 15_000),
        (101.6, 100, 888_888),
    ]
    trig_levels = [
        (97.9, 0, 100),
        (98.2, 1, 6),
        (99.0, 2, 12),
        (99.8, 10, 5),
        (100.1, 50, 0),
        (101.0, 20, 5),
        (102.0, 10, 2),
        (102.5, 100, 0),
    ]
    liq_book = ox.LiqBookSnapshot(
        T0_MS, tuple(ox.LiqBookLevel(p, float(a), float(b)) for p, a, b in liq_levels)
    )
    trig_book = ox.TriggerBookSnapshot(
        T0_MS,
        100.2,
        tuple(ox.TriggerBookLevel(p, float(a), float(b)) for p, a, b in trig_levels),
    )

    assert ox.compute_downstream_fuel(liq_book, trig_book, 1, 100.0, 0.015) == pytest.approx(
        56_515.0
    )
    assert ox.compute_downstream_fuel(liq_book, trig_book, -1, 100.0, 0.015) == pytest.approx(
        35_990.0
    )
    assert ox.compute_downstream_fuel(liq_book, trig_book, 1, 0.0) == 0.0
    assert ox.compute_trigger_skew(trig_book, 0.02) == pytest.approx(
        (2331.0 - 1481.0) / (2331.0 + 1481.0)
    )
    assert ox.compute_trigger_skew(None) == 0.0

    stale_ms = ox.BOOK_MAX_STALE_MS
    raw_liq_snap = _book_snapshot(T0_MS, [(100.0, 10.0, 0.0)])
    assert (
        ox.parse_liq_book_snapshot(raw_liq_snap, now_ms=T0_MS + stale_ms + 1, max_stale_ms=stale_ms)
        is None
    )
    parsed_trig = ox.parse_trigger_book_snapshot(
        _book_snapshot(T0_MS, [(101.0, 20.0, 5.0)], mid_price=100.2)
    )
    assert parsed_trig is not None and len(parsed_trig.levels) == 1

    bar_ts = np.array([T0_MS - 1, T0_MS, T0_MS + stale_ms + 1], dtype=np.int64)
    fuel_up, fuel_dn, skew = ox.align_books_causal(
        bar_ts, np.array([100.0, 100.0, 100.0]), [liq_book], [trig_book]
    )
    assert fuel_up.tolist() == pytest.approx([0.0, 56_515.0, 0.0])
    assert fuel_dn.tolist() == pytest.approx([0.0, 35_990.0, 0.0])
    assert skew[0] == 0.0
    assert skew[1] != 0.0
    assert skew[2] == 0.0

    req_live = _stream_set("pos_long_entry vwap_breadth_pct s2_fuel_up_usd s3_trigger_skew_2pct")
    assert req_live.issubset(ox.OXARCHIVE_ALL_STREAMS & ox.OXARCHIVE_LIVE_POLL_STREAMS)
    assert AUX_RESAMPLE_AGG["s2_fuel_up_usd"] == "last"
    assert AUX_RESAMPLE_AGG["of_limit_placed"] == "sum"

    now_ms = T0_MS + 3 * HOUR_MS
    poller_hits: list[str] = []

    def _poller_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        poller_hits.append(path)
        if "/breadth/above-vwap/current" in path:
            return _json_ok({"timestamp": now_ms - 60_000, "value_pct": 62.5})
        if "/positions/BAD/summary" in path:
            return httpx.Response(500, text="leaked super-secret-key")
        if "/positions/BTC/summary" in path:
            return _json_ok(
                _position_summary_row(now_ms - 60_000, 90_000.0, 91_000.0, 0.45, 0.35, quality="ok")
            )
        if path.endswith("/current"):
            return _json_ok(_oi_row(-1, 200.0, mid_price=100.0))
        return _json_ok()

    adapter = _make_ox_adapter(_poller_handler, api_key="super-secret-key")
    assert "super-secret-key" not in repr(adapter)
    poll_streams = _stream_set(
        "vwap_breadth_pct pos_long_entry oi_one_side_usd impact_spread_bps venue_is_hip3"
    )
    polled = adapter.poll_live_aux(["BTC", "BAD", "^VIX"], poll_streams, now_ms=now_ms)
    assert "^VIX" not in polled
    btc_poll = polled["BTC"]
    assert btc_poll["vwap_breadth_pct"] == pytest.approx(62.5)
    assert btc_poll["pos_long_entry"] == pytest.approx(90_000.0)
    assert btc_poll["oi_one_side_usd"] == pytest.approx(10_000.0)
    assert btc_poll["impact_spread_bps"] == pytest.approx(20.0)
    assert btc_poll["venue_is_hip3"] == 0.0
    assert polled["BAD"]["vwap_breadth_pct"] == pytest.approx(62.5)
    assert "pos_long_entry" not in polled["BAD"]
    assert sum(1 for p in poller_hits if "/breadth/" in p) == 1
    assert not any("/levels" in p or "/trigger-levels" in p for p in poller_hits)

    # Full barbell enriched window causality check
    bb_candles = [
        _candle_row(T0_MS + idx * MIN_MS, (100.0, 101.0, 99.0, 100.0, 5.0), short_keys=True)
        for idx in range(15)
    ]
    bb_positions = [
        _position_summary_row(T0_MS + MIN_MS, 99.0, 101.0, 0.4, 0.3),
        _position_summary_row(T0_MS + MIN_MS + 1, 888.0, 888.0, 0.9, 0.9),
    ]
    bb_liq = [_book_snapshot(T0_MS + MIN_MS, [(100.8, 0.0, 5000.0)])]
    bb_trig = [_book_snapshot(T0_MS + MIN_MS, [(101.0, 10.0, 0.0)], mid_price=100.0)]
    vol_15m = {"t": T0_MS, "long_usd": 777.0, "short_usd": 333.0}
    vol_24h = {"t": T0_MS - HOUR_MS, "long_usd": 1200.0, "short_usd": 800.0}

    def _barbell_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if "/candles/" in path:
            return _json_ok(bb_candles)
        if "/positions/" in path:
            return _json_ok(bb_positions)
        if path.endswith("/volume"):
            return _json_ok([vol_15m if req.url.params.get("interval") == "15m" else vol_24h])
        if path.endswith("/flow"):
            return _json_ok([{"t": T0_MS, "limit_orders_placed": 11.0}])
        if "/levels/history" in path:
            return _json_ok(bb_liq)
        if "/trigger-levels/history" in path:
            return _json_ok(bb_trig)
        return _json_ok()

    barbell_streams = _stream_set(
        "pos_long_entry liq_long_24h_usd maj_liq_long_15m_usd of_limit_placed "
        "s2_fuel_up_usd s3_trigger_skew_2pct"
    )
    with _make_ox_client(_barbell_handler) as client:
        df_bb = client.fetch_enriched_window(
            "BTC", T0_MS, T0_MS + 15 * MIN_MS, required_streams=barbell_streams
        )
    assert df_bb.height == 15
    assert df_bb["pos_long_entry"][:2].to_list() == pytest.approx([99.0, 888.0])
    assert df_bb["liq_long_24h_usd"][0] == pytest.approx(1200.0)
    assert all(val == 0.0 for val in df_bb["maj_liq_long_15m_usd"][:14].to_list())
    assert df_bb["maj_liq_long_15m_usd"][14] == pytest.approx(777.0)
    assert df_bb["of_limit_placed"][0] == pytest.approx(11.0)
    assert df_bb["s2_fuel_up_usd"][0] == pytest.approx(6010.0)
    assert df_bb["s3_trigger_skew_2pct"][0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("timeframe", "kwargs", "expected"),
    [
        ("1h", {}, True),
        ("4h", {"required_streams": _stream_set("oi funding impact_spread_bps")}, True),
        ("15m", {}, False),
        ("1h", {"min_resolution": "tick"}, False),
        ("1h", {"required_streams": _stream_set("bid_sz")}, False),
        ("1h", {"required_streams": _stream_set("force_cancels")}, False),
    ],
)
def test_ox_1h_fast_path_gating_matrix(
    timeframe: str, kwargs: dict[str, Any], expected: bool
) -> None:
    assert ox.can_use_1h_fast_path(timeframe, **kwargs) is expected


def test_ox_1h_causality_persistent_and_consolidated_cache(tmp_path: Path) -> None:
    t1_ms = T0_MS + HOUR_MS
    candles_1h = [
        _candle_row(T0_MS, (100.0, 102.0, 99.0, 101.0, 10.0)),
        _candle_row(t1_ms, (101.0, 104.0, 100.0, 103.0, 12.0)),
    ]
    oi_1h = [_oi_row(T0_MS, 100.0, 100.0, 99.9, 100.1), _oi_row(t1_ms, 999.0, 100.0, 99.8, 100.2)]

    def _causal_1h_handler(req: httpx.Request) -> httpx.Response:
        if "/candles/" in req.url.path:
            return _json_ok(candles_1h)
        if "/openinterest/" in req.url.path:
            return _json_ok(oi_1h)
        return _json_ok()

    with _make_ox_client(_causal_1h_handler) as client:
        df_1h = client.fetch_enriched_window_1h(
            "BTC",
            T0_MS,
            T0_MS + 2 * HOUR_MS,
            required_streams=_stream_set("oi oi_one_side_usd impact_spread_bps"),
        )
        assert df_1h["ts_event"].to_list() == _ms_to_ns(T0_MS + HOUR_MS, T0_MS + 2 * HOUR_MS)
        _assert_columns_approx(
            df_1h,
            oi=[100.0, 999.0],
            oi_one_side_usd=[5000.0, 49_950.0],
            impact_spread_bps=[20.0, 40.0],
        )
        with pytest.raises(ValueError, match="sub-hourly"):
            client.fetch_enriched_window_1h(
                "BTC", T0_MS, T0_MS + HOUR_MS, required_streams=_stream_set("bid_sz")
            )

    seen_requests: list[tuple[str, int, int]] = []
    day2_ms = T0_MS + 24 * HOUR_MS

    def _generate_rows(start_ms: int, end_ms: int, kind: str) -> list[dict[str, Any]]:
        timestamps = range((start_ms // HOUR_MS) * HOUR_MS, end_ms + 1, HOUR_MS)
        if kind == "candle":
            return [_candle_row(ts) for ts in timestamps]
        if kind == "funding":
            return [{"timestamp": ts, "funding_rate": 0.0001} for ts in timestamps]
        return [_oi_row(ts, 555.0) for ts in timestamps]

    def _cache_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        start_ms = int(req.url.params["start"])
        end_ms = int(req.url.params["end"])
        seen_requests.append((path, start_ms, end_ms))
        if "/OLD" in path and "/candles/" in path:
            cap = min(end_ms, day2_ms - 1)
            return _json_ok([] if start_ms > cap else _generate_rows(start_ms, cap, "candle"))
        for marker, kind in (
            ("/candles/", "candle"),
            ("/funding/", "funding"),
            ("/openinterest/", "oi"),
        ):
            if marker in path:
                return _json_ok(_generate_rows(start_ms, end_ms, kind))
        return _json_ok()

    adapter = _make_ox_adapter(_cache_handler, cache_dir=tmp_path / "persistent_cache")

    def _load_1h(symbol: str, start: str, end: str, streams: str = "") -> pl.DataFrame:
        bundle = adapter.load_backtest(
            _mock_plan(symbol, streams=streams), timeframe="1h", start=start, end=end
        )
        assert bundle is not None
        return bundle.bars[symbol]["1h"]

    _load_1h("OLD", "2026-08-01", "2026-08-01")
    assert _load_1h("OLD", "2026-08-01", "2026-08-02").height == 24

    _load_1h("BTC", "2026-08-01", "2026-08-01")
    _load_1h("BTC", "2026-08-03", "2026-08-03")
    seen_requests.clear()
    assert _load_1h("BTC", "2026-08-02", "2026-08-02").height == 24
    assert len(seen_requests) == 1

    seen_requests.clear()
    assert _load_1h("BTC", "2026-08-01", "2026-08-03").height == 72
    assert seen_requests == []

    # Per-stream incremental column merge
    _load_1h("ETH", "2026-08-01", "2026-08-01", "funding oi")
    _load_1h("ETH", "2026-08-01", "2026-08-02", "funding")
    seen_requests.clear()
    eth_oi = _load_1h("ETH", "2026-08-02", "2026-08-02", "oi")
    assert all(val == pytest.approx(555.0) for val in eth_oi["oi"].to_list())
    assert any("/openinterest/" in p for p, _, _ in seen_requests)

    seen_requests.clear()
    assert _load_1h("ETH", "2026-08-01", "2026-08-02", "funding oi").height == 48
    assert seen_requests == []

    # HIP-3 uses NY timezone bounds while core crypto uses UTC
    seen_requests.clear()
    _load_1h("xyz:XYZ100", "2026-08-01", "2026-08-01")
    ny_midnight_ms = int(
        datetime(2026, 8, 1, 0, 0, tzinfo=base.NY_TZ).astimezone(UTC).timestamp() * 1000
    )
    assert seen_requests[0][1] == ny_midnight_ms
    assert ny_midnight_ms != T0_MS

    # Consolidated 1h Parquet cache autodiscovery & dedup
    cons_dir = tmp_path / "consolidated_1h"
    cons_dir.mkdir()
    _bars_df(
        "t", [T0_MS, t1_ms, T0_MS], [102.0, 103.0, 50.5], sym=["BTC", "BTC", "ETH"]
    ).write_parquet(cons_dir / ox.CONSOLIDATED_1H_BARS_FILE)
    pl.DataFrame({"sym": ["BTC", "BTC"], "t": [t1_ms, t1_ms], "rate": [1e-4, 3e-4]}).write_parquet(
        cons_dir / ox.CONSOLIDATED_FUNDING_FILE
    )
    pl.DataFrame(
        [
            {
                "sym": "BTC",
                "t": T0_MS,
                "oracle_price": 100.0,
                **_oi_row(-1, 1000.0, 102.0, 101.5, 102.5),
            }
        ]
    ).write_parquet(cons_dir / ox.CONSOLIDATED_OI_IMPACT_FILE)

    assert ox.has_consolidated_1h_cache(cons_dir)
    assert ox.discover_consolidated_1h_symbols(cons_dir) == ["BTC", "ETH"]
    loaded = ox.load_consolidated_1h_cache(
        cons_dir,
        symbols=["BTC"],
        required_streams=_stream_set("funding oi impact_spread_bps premium"),
    )
    btc_df = loaded["BTC"]
    assert btc_df["ts_event"].to_list() == _ms_to_ns(t1_ms, T0_MS + 2 * HOUR_MS)
    assert btc_df["funding"].to_list() == pytest.approx([0.0003, 0.0])
    assert (btc_df["oi"][0], btc_df["premium"][0]) == pytest.approx((1000.0, 0.02))

    cons_adapter = ox.OxArchive(cache_dir=cons_dir)
    assert (
        cons_adapter.load_backtest(
            _mock_plan("BTC"), timeframe="1h", start="2020-01-01", end="2020-01-02"
        )
        is None
    )


def test_ox_4h_fast_path_tick_fallback_hydrate_warmup_and_force_cancels_e2e(tmp_path: Path) -> None:
    """Covers 4h 1h-fast-path resample, tick fallback, hydrate_warmup, and E2E funding."""
    seen_intervals: list[tuple[str, str | None]] = []

    def _routing_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        interval = req.url.params.get("interval")
        seen_intervals.append((path, interval))
        start_ms = int(req.url.params["start"])
        end_ms = int(req.url.params["end"])
        if "/candles/" in path:
            step = HOUR_MS if interval == "1h" else MIN_MS
            timestamps = range((start_ms // step) * step, end_ms + 1, step)
            rows = [_candle_row(ts, (100.0, 101.0, 99.0, 100.0, 10.0)) for ts in timestamps]
            return _json_ok(rows)
        if "/funding/" in path:
            timestamps = range((start_ms // HOUR_MS) * HOUR_MS, end_ms + 1, HOUR_MS)
            return _json_ok([{"timestamp": ts, "funding_rate": 0.001} for ts in timestamps])
        if path.endswith("/flow"):
            timestamps = range((start_ms // MIN_MS) * MIN_MS, end_ms + 1, MIN_MS)
            return _json_ok([{"t": ts, "orders_force_canceled": 5.0} for ts in timestamps])
        if "/orderbook/" in path:
            return _json_ok([_orderbook_row(start_ms + 30_000, 99.5, 5.0, 100.5, 5.0)])
        if "/trades/" in path:
            return _json_ok([_trade_row(start_ms + 15_000, "B", 100.0, 2.0, 1, 10, True)])
        return _json_ok()

    # 1. 4h bar load uses 1h fast-path and resamples to 6 bars/day; tick falls back to 1m
    adapter_4h = _make_ox_adapter(_routing_handler, cache_dir=tmp_path / "ox_4h")
    bundle_4h = adapter_4h.load_backtest(
        _mock_plan("BTC", streams="funding"), timeframe="4h", start="2026-08-01", end="2026-08-01"
    )
    assert bundle_4h is not None
    assert bundle_4h.bars["BTC"]["4h"].height == 6
    assert any(iv == "1h" for p, iv in seen_intervals if "/candles/" in p)
    assert not any(iv == "1m" for p, iv in seen_intervals if "/candles/" in p)

    seen_intervals.clear()
    adapter_tick = _make_ox_adapter(_routing_handler, cache_dir=tmp_path / "ox_tick")
    bundle_tick = adapter_tick.load_backtest(
        _mock_plan("BTC", streams="funding", min_resolution="tick"),
        timeframe="1h",
        start="2026-08-01T00:00:00Z",
        end="2026-08-01T01:00:00Z",
    )
    assert bundle_tick is not None
    assert len(bundle_tick.ticks["BTC"]) > 0
    assert any("/orderbook/" in p for p, _ in seen_intervals)
    assert any("/trades/" in p for p, _ in seen_intervals)
    assert not any(iv == "1h" for p, iv in seen_intervals if "/candles/" in p)

    # 2. Single-symbol hydrate_warmup() exercises 1h fast-path + local cache fallback on REST error
    seen_intervals.clear()
    warmed_1h = adapter_4h.hydrate_warmup(
        "BTC", timeframe="1h", lookback_minutes=240, required_streams=_stream_set("funding")
    )
    assert warmed_1h.height >= 4
    assert "funding" in warmed_1h.columns

    # REST failure falls back to local bars_1m cache cleanly
    fallback_cache = tmp_path / "warmup_fallback"
    _write_bars_parquet(
        fallback_cache / "bars_1m" / "BTC_20260801.parquet",
        [T0_MS + idx * MIN_MS for idx in range(1, 13)],
        [100.0 + idx for idx in range(12)],
    )
    failing_ox = _make_ox_adapter(
        lambda _r: httpx.Response(500, text="upstream down secret-key-123"),
        api_key="secret-key-123",
        cache_dir=fallback_cache,
    )
    fallback_df = failing_ox.hydrate_warmup("BTC", timeframe="1m", lookback_minutes=5)
    assert fallback_df.height == 5

    # 3. E2E nt.run() on 1m OxArchive fast-path with force_cancels and 1x/h perpetual funding
    seen_intervals.clear()
    e2e_adapter = _make_ox_adapter(_routing_handler, cache_dir=tmp_path / "ox_e2e_1m")
    strat = (
        nt.Strategy("ox_fast_1m_e2e")
        .use(e2e_adapter)
        .long(enter=(nt.stream("force_cancels") >= 5.0) & (nt.funding >= 0.0), exit=False)
        .size(qty=10.0)
        .watch(fc=nt.stream("force_cancels"), fr=nt.funding)
    )
    res = nt.run(
        strat,
        timeframe="1m",
        symbol="BTC",
        start="2026-08-01",
        end="2026-08-01",
        capital=10_000.0,
        fees=Fees(0.0, 0.0),
        settle_funding=True,
    )
    # Full UTC day (1,440 1m bars) settles 1x/h (24x), NOT per-bar: -24 * (10 * 100 * 0.001) = -24.0
    assert res.equity_curve().height == 1_440
    assert res.metrics["total_funding_pnl"] == pytest.approx(-24.0, abs=1e-6)
    assert res.final_equity == pytest.approx(9_976.0, abs=1e-2)
    assert not any("/orderbook/" in p or "/trades/" in p for p, _ in seen_intervals)


def test_ox_local_flat_collision_safety_and_bulk_warmup(tmp_path: Path) -> None:
    ts_two = [T0_MS + MIN_MS, T0_MS + 2 * MIN_MS]
    local_cache = tmp_path / "local"
    (local_cache / "deriv").mkdir(parents=True)
    _write_bars_parquet(
        local_cache / "bars_1m" / "BTC_20260801.parquet",
        ts_two,
        [101.0, 102.0],
        bid_sz=[5.0, 6.0],
        ask_sz=[7.0, 8.0],
        orders_force_canceled=[2.0, 3.0],
    )
    _write_bars_parquet(local_cache / "bars_1m" / "ETH_20260801.parquet", ts_two, [51.0, 52.0])

    bundle_local = ox.OxArchive(cache_dir=local_cache).load_backtest(
        _mock_plan("BTC", "ETH", streams="force_cancels", min_resolution="tick"), timeframe="1m"
    )
    assert bundle_local is not None
    assert len(bundle_local.ticks["BTC"]) > 0
    _assert_columns_approx(
        bundle_local.bars["BTC"]["1m"], close=[101.0, 102.0], force_cancels=[2.0, 3.0]
    )
    _assert_columns_approx(bundle_local.bars["ETH"]["1m"], close=[51.0, 52.0])

    nq_dir = tmp_path / "legacy_nq"
    _write_bars_parquet(
        nq_dir / "NQ_20260801.parquet",
        ts_two,
        [20010.0, 20020.0],
        bid_sz=[2000.0, 3000.0],
        ask_sz=[4000.0, 5000.0],
    )
    ox_nq = ox.OxArchive(legacy_nq_dir=nq_dir)
    bundle_xyz = ox_nq.load_backtest(
        _mock_plan("xyz:XYZ100", streams="bid_sz ask_sz"), timeframe="1m"
    )
    assert bundle_xyz is not None
    assert ox_nq.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None
    _assert_columns_approx(bundle_xyz.bars["xyz:XYZ100"]["1m"], bid_sz=[2.0, 3.0])

    subdir_cache = tmp_path / "subdir_cache"
    _write_bars_parquet(
        subdir_cache / "SOL" / "bars_1m" / "20260801.parquet", ts_two, [151.0, 152.0]
    )
    ox_sub = ox.OxArchive(cache_dir=subdir_cache)
    bundle_sol = ox_sub.load_backtest(None, timeframe="1m", symbols=["SOL"])
    assert bundle_sol is not None
    assert ox_sub.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None
    _assert_columns_approx(bundle_sol.bars["SOL"]["1m"], close=[151.0, 152.0])

    flat_cache = tmp_path / "flat_cache"
    ts_overlap = [T0_MS + 2 * MIN_MS, T0_MS + 3 * MIN_MS]
    _write_bars_parquet(
        flat_cache / "BTC_20260801.parquet",
        ts_two,
        [101.0, 102.0],
        open_interest=[500.0, 510.0],
        orders_force_canceled=[1.0, 2.0],
    )
    _write_bars_parquet(
        flat_cache / "BTC_20260802.parquet",
        ts_overlap,
        [103.5, 104.0],
        open_interest=[520.0, 530.0],
        orders_force_canceled=[5.0, 6.0],
    )
    decoy_df = _bars_df("ts_close_ms", [T0_MS + 4 * MIN_MS], [999.0])
    for decoy_name in (
        "BTC_USDT_20260801.parquet",
        ".BTC_20260801.parquet",
        "BTC_99999999.parquet",
        "BTC_20260801.parquet.tmp",
        ".BTC_20260801.parquet.tmp",
    ):
        decoy_df.write_parquet(flat_cache / decoy_name)

    bundle_flat = ox.OxArchive(cache_dir=flat_cache).load_backtest(
        _mock_plan("BTC", streams="oi force_cancels"), timeframe="1m"
    )
    assert bundle_flat is not None
    flat_df = bundle_flat.bars["BTC"]["1m"]
    assert flat_df.height == 3
    _assert_columns_approx(
        flat_df,
        close=[101.0, 103.5, 104.0],
        oi=[500.0, 520.0, 530.0],
        force_cancels=[1.0, 5.0, 6.0],
    )

    breadth_calls = 0

    def _bulk_warmup_handler(req: httpx.Request) -> httpx.Response:
        nonlocal breadth_calls
        path = req.url.path
        if "/breadth/above-vwap" in path:
            breadth_calls += 1
            return _json_ok(
                [{"timestamp": int(req.url.params["start"]) + 60_000, "value_pct": 55.0}]
            )
        if "/ETH" in path:
            return httpx.Response(500, text="eth down")
        if "/candles/" in path:
            return _json_ok(
                [_candle_row(int(req.url.params["start"]), (100.0, 101.0, 99.0, 100.5, 5.0))]
            )
        return _json_ok()

    ox_warmup = _make_ox_adapter(_bulk_warmup_handler, cache_dir=local_cache)
    warmed = ox_warmup.hydrate_warmup_bulk(
        ["BTC", "ETH"],
        timeframe="1h",
        lookback_bars=2,
        required_streams=_stream_set("vwap_breadth_pct"),
    )
    assert breadth_calls == 1
    assert {"BTC", "ETH"}.issubset(warmed)


def test_ox_live_liq_ws_chunking_redaction_and_stop() -> None:
    sent: list[dict[str, Any]] = []
    statuses: list[tuple[str, dict[str, Any]]] = []
    headers_seen: list[dict[str, Any]] = []
    btc_chunk_attempts = 0
    liq_event = json.dumps(
        {
            "type": "data",
            "channel": "liquidations",
            "symbol": "BTC",
            "data": {"timestamp": T0_MS, "side": "short", "price": 100.0, "size": 5.0},
        }
    )

    def _script_for_sub(msg: dict[str, Any]) -> list[str | Exception]:
        nonlocal btc_chunk_attempts
        if msg.get("symbol") == "BTC":
            btc_chunk_attempts += 1
            if btc_chunk_attempts == 1:
                return [liq_event, RuntimeError("ws boom oxa-secret-token")]
            return [json.dumps({"type": "subscribed", "channel": "liquidations"})]
        if msg.get("symbol") == "SOL":
            return [json.dumps({"type": "subscribed", "channel": "liquidations"})]
        return []

    def _ws_connect(_url: str, **kw: Any) -> _RoutedFakeWs:
        headers_seen.append(dict(kw.get("additional_headers") or {}))
        return _RoutedFakeWs(sent, _script_for_sub)

    adapter = ox.OxArchive(api_key="oxa-secret-token", max_symbols_per_ws=2, ws_connect=_ws_connect)
    stream = adapter.build_liquidation_stream(
        ["BTC", "ETH", "SOL"], on_status=lambda conn_name, ev: statuses.append((conn_name, ev))
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",))
    assert "oxa-secret-token" not in repr(stream)

    with stream:
        assert wait_until(
            lambda: {"disconnected", "subscribed"} <= {ev.get("type") for _, ev in statuses}
        )
        ticks = stream.drain()

    assert ticks == [base.LiquidationTick(T0_MS, "BTC", base.LiquidationSide.SHORT, 500.0)]
    assert all(hdr.get("Authorization") == "Bearer oxa-secret-token" for hdr in headers_seen)
    disconnect_errors = [ev["error"] for _, ev in statuses if ev.get("type") == "disconnected"]
    assert disconnect_errors
    assert all("oxa-secret-token" not in err and "<redacted>" in err for err in disconnect_errors)

    # stop() on a blocked WS connect does not mask that the worker thread is still running
    gate, started = threading.Event(), threading.Event()

    def _blocking_connect(_url: str, **_kw: Any) -> Any:
        started.set()
        gate.wait(timeout=5.0)
        raise TimeoutError

    stuck_stream = ox.OxArchiveLiveLiquidationStream(
        ["BTC"], api_key="k", ws_connect=_blocking_connect, reconnect_initial_secs=0.05
    )
    stuck_stream.start()
    assert started.wait(timeout=1.0)
    stuck_stream.stop(timeout=0.02)
    assert stuck_stream.is_running
    gate.set()
    stuck_stream.stop(timeout=1.0)
    assert not stuck_stream.is_running


# ---------------------------------------------------------------------------
# 5. TradFi Data-Only Reference Adapters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("symbol", "expected"), [("^VIX", True), ("NQ=F", True), ("BTC", False)])
def test_tradfi_reference_symbol_classification(symbol: str, expected: bool) -> None:
    assert base.is_tradfi_reference_symbol(symbol) is expected


def test_parquet_tradfi_dst_aliases_and_errors(tmp_path: Path) -> None:
    vix_df = _bars_df("date", ["2026-01-15", "2026-07-15"], [18.5, 14.5], volume=[0.0, 0.0])
    vix_df.write_parquet(tmp_path / "vix_1d.parquet")

    nq_open_ny = datetime(2026, 7, 15, 9, 30, tzinfo=base.NY_TZ)
    nq_df = pl.DataFrame(
        [(nq_open_ny, 20_000.0, 20_100.0, 19_950.0, 20_050.0)],
        schema=["ts_ny", "open", "high", "low", "close"],
        orient="row",
    )
    nq_df.write_parquet(tmp_path / "nqf_1h.parquet")

    adapter = tf.TradFi(tmp_path)
    assert isinstance(adapter, tf.ParquetTradFi)
    assert not adapter.capabilities().tradeable
    assert adapter.can_provide_symbol("^VIX")
    assert adapter.can_provide_symbol("NQ=F")
    assert not adapter.can_provide_symbol("UNKNOWN")

    ref_plan = _mock_plan(reference_symbols=("^VIX", "NQ=F"), timeframes=("1h",))
    bundle = adapter.load_backtest(ref_plan, timeframe="1h")
    assert bundle is not None
    assert bundle.tradeable_symbols == frozenset()
    assert bundle.reference_symbols == _stream_set("^VIX NQ=F")
    assert bundle.bars["^VIX"]["1d"]["ts_event"].to_list() == _ms_to_ns(
        _utc_ms(2026, 1, 15, 21, 0), _utc_ms(2026, 7, 15, 20, 0)
    )
    assert bundle.bars["NQ=F"]["1h"]["ts_event"].to_list() == _ms_to_ns(
        _utc_ms(2026, 7, 15, 14, 30)
    )

    with pytest.raises(TypeError, match="directory path or symbol mapping"):
        tf.ParquetTradFi(cast("Any", 123))

    bad_adapter = tf.ParquetTradFi({"^VIX": pl.DataFrame({"close": [10.0]})})
    with pytest.raises(ValueError, match="missing timestamp column"):
        bad_adapter.load_backtest(None, timeframe="1d", symbols=["^VIX"])


def test_yahoo_tradfi_retry_cache_isolation_and_factory(tmp_path: Path) -> None:
    call_count = 0
    injected_503 = False
    day_ts = int(datetime(2026, 7, 15, 14, 0, tzinfo=UTC).timestamp())
    quote = {"open": [15.0], "high": [16.0], "low": [14.5], "close": [15.5], "volume": [1000.0]}
    ok_chart = {"chart": {"result": [{"timestamp": [day_ts], "indicators": {"quote": [quote]}}]}}

    def _yahoo_handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_count, injected_503
        call_count += 1
        sym = req.url.path.rsplit("/", 1)[-1]
        if sym in ("^BAD", "%5EBAD"):
            return httpx.Response(500, text="yahoo error")
        if sym in ("^EMPTY", "%5EEMPTY"):
            return httpx.Response(200, json={"chart": {"result": []}})
        if not injected_503:
            injected_503 = True
            return httpx.Response(503, text="retry")
        return httpx.Response(200, json=ok_chart)

    with tf.YahooTradFi(
        ["^VIX", "^BAD", "^EMPTY"],
        cache_dir=tmp_path / "yh_cache",
        interval="1d",
        retries=2,
        transport=httpx.MockTransport(_yahoo_handler),
        sleeper=_noop_sleep,
    ) as yahoo:
        assert not yahoo.capabilities().tradeable
        assert yahoo.capabilities().supports_live

        df_vix = yahoo.fetch_symbol("^VIX", "2026-07-10", "2026-07-20")
        assert df_vix.height == 1
        assert df_vix["close"][0] == pytest.approx(15.5)
        assert call_count == 2
        assert df_vix["ts_event"][0] == _utc_ms(2026, 7, 15, 20, 0) * NS_PER_MS

        call_count = 0
        assert yahoo.fetch_symbol("^VIX", "2026-07-10", "2026-07-20").height == 1
        assert call_count == 0
        assert yahoo.fetch_symbol("^EMPTY", "2026-07-10", "2026-07-20").is_empty()

        latest = yahoo.fetch_latest()
        assert "^VIX" in latest
        assert latest["^VIX"]["close"] == pytest.approx(15.5)
        assert "^BAD" not in latest

    assert isinstance(tf.TradFi(symbols=["^VIX"]), tf.YahooTradFi)
    with pytest.raises(ValueError, match="requires either"):
        tf.TradFi()
    with pytest.raises(ValueError, match="at least one symbol"):
        tf.YahooTradFi([])
