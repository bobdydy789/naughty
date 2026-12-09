"""Table-driven external boundary contract tests for exchange and reference adapters.

Covers Base/HTTP/Clock, Hyperliquid (+ sub-minute trade bar synthesizer), Binance Vision,
0xArchive (1m/1h fast paths, barbell books, caches, live WS), and TradFi reference adapters.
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
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nautilus_trader.adapters.binance import (
    BinanceEnvironment as BnEnv,
)
from nautilus_trader.adapters.binance import (
    BinanceMarginType,
    BinanceProductType,
    BinanceSpotMarketDataMode,
)
from nautilus_trader.adapters.hyperliquid import HyperliquidEnvironment as HlEnv
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import AggressorSide, InstrumentId, QuoteTick, TradeTick

import naughty.adapters.binance.adapter as bn_adapter_mod
from naughty.adapters import _http as ht
from naughty.adapters import base
from naughty.adapters import binance as bn
from naughty.adapters import hyperliquid as hl
from naughty.adapters import oxarchive as ox
from naughty.adapters import tradfi as tf
from naughty.adapters.binance.cache import range_covered
from naughty.expr import bps
from naughty.runner.venues import Fees
from naughty.streams import AUX_RESAMPLE_AGG

approx = pytest.approx
MIN_MS, HOUR_MS, NS_PER_MS = 60_000, 3_600_000, 1_000_000
T0_MS = int(datetime(2026, 8, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
_MT = httpx.MockTransport
type _ReqFn = Callable[[httpx.Request], httpx.Response]


# --- Shared recorded-fixture builders (zero live network) ---


def _utc_ms(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, tzinfo=UTC).timestamp() * 1000)


def _ns(*ms: int) -> list[int]:
    return [t * NS_PER_MS for t in ms]


def _noop(_s: float) -> None:
    return


def _fs(s: str) -> frozenset[str]:
    return frozenset(s.split())


def _jok(data: Any = (), *, meta: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {"data": list(data) if isinstance(data, tuple) else data}
    return httpx.Response(200, json=body if meta is None else {**body, "meta": meta})


def _plan(*traded: str, streams: str = "", min_res: str = "bar", **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(
        traded_symbols=traded, required_streams=_fs(streams), min_resolution=min_res, **kw
    )


def _bars(ts_col: str, ts: Sequence[Any], c: Sequence[float], **kw: Any) -> pl.DataFrame:
    o, h, lo = [x - 1.0 for x in c], [x + 1.0 for x in c], [x - 2.0 for x in c]
    v = list(kw.pop("v")) if "v" in kw else [10.0 + i for i in range(len(c))]
    d = {ts_col: list(ts), "open": o, "high": h, "low": lo, "close": list(c), "volume": v, **kw}
    return pl.DataFrame(d)


def _wb(path: Path, ts: Sequence[Any], closes: Sequence[float], **kw: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _bars("ts_close_ms", ts, closes, **kw).write_parquet(path)


def _cols(df: pl.DataFrame, **expected: Sequence[float]) -> None:
    for col, vals in expected.items():
        assert df[col].to_list() == approx(list(vals))


def _candle(t: int, ohlcv: Sequence[float] = (100, 101, 99, 100.5, 10), *, s: bool = False) -> dict:
    ks = "t o h l c v" if s else "timestamp open high low close volume"
    return dict(zip(ks.split(), (t, *ohlcv), strict=True))


def _oi(
    ts: int, oi: float, mk: float = 100, ib: float = 99.9, ia: float = 100.1, **kw: Any
) -> dict:
    ks = ["open_interest", "mark_price", "impact_bid_price", "impact_ask_price"]
    d: dict[str, Any] = {**dict(zip(ks, (oi, mk, ib, ia), strict=True)), **kw}
    return d if ts < 0 else {"timestamp": ts, **d}


def _pos(ts: int, *vals: float, **kw: Any) -> dict[str, Any]:
    k = "timestamp long_avg_entry_price short_avg_entry_price"
    k2 = " long_top10_value_share short_top10_value_share"
    return {**dict(zip((k + k2).split(), (ts, *vals), strict=True)), **kw}


def _ob(ts: int, bp: float, bs: float, ap: float, asz: float) -> dict[str, Any]:
    return {"timestamp": ts, "bids": [{"px": bp, "sz": bs}], "asks": [{"px": ap, "sz": asz}]}


def _tr(ts: int, *vals: Any) -> dict[str, Any]:
    ks = ("timestamp", "side", "price", "size", "trade_id", "order_id", "crossed")
    return dict(zip(ks, (ts, *vals), strict=True))


def _snap(ts: int, lvls: Sequence[tuple[float, float, float]], mid: float | None = None) -> dict:
    if mid is None:
        rs = [{"price": p, "long_notional": a, "short_notional": b} for p, a, b in lvls]
        return {"timestamp": ts, "levels": rs}
    rs = [{"price_bucket": p, "bid_size": a, "ask_size": b} for p, a, b in lvls]
    return {"timestamp": ts, "mid_price": mid, "levels": rs}


def _hl_ctx(vlm: float, px: float, oi: float, ib: float, ia: float, **kw: Any) -> dict[str, Any]:
    ora = kw.pop("oracle", px)
    ks = ("dayNtlVlm", "midPx", "markPx", "oraclePx", "openInterest", "impactPxs")
    vs = (str(vlm), str(px), str(px), str(ora), str(oi), [str(ib), str(ia)])
    return {**dict(zip(ks, vs, strict=True)), **kw}


def _ox_c(fn: _ReqFn, key: str = "k") -> Any:
    return ox.OxArchiveClient(api_key=key, transport=_MT(fn), retries=1, sleeper=_noop)


def _ox(fn: _ReqFn, key: str = "k", **kw: Any) -> Any:
    return ox.OxArchive(api_key=key, transport=_MT(fn), retries=1, sleeper=_noop, **kw)


def _bn(fn: _ReqFn, **kw: Any) -> Any:
    return bn.Binance(transport=_MT(fn), sleeper=_noop, **kw)


class _FakeWs:
    """Scripted async WebSocket connection for deterministic WS contract tests."""

    def __init__(self, incoming: Sequence[str | Exception], sent: list[dict[str, Any]]) -> None:
        self._incoming, self._sent = list(incoming), sent

    async def __aenter__(self) -> _FakeWs:
        return self

    async def __aexit__(self, *_: object) -> None:
        return

    async def send(self, payload: str) -> None:
        self._sent.append(json.loads(payload))

    async def recv(self) -> str:
        if self._incoming:
            nxt = self._incoming.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        await asyncio.sleep(5.0)
        raise TimeoutError


def _wait_until(pred: Callable[[], bool], *, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def _zip_bytes(name: str, data: str | bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
    return buf.getvalue()


def _s3_xml(keys: Sequence[str], *, trunc: bool = False, tok: str | None = None) -> str:
    ns = ' xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    t = f"<NextContinuationToken>{tok}</NextContinuationToken>" if tok else ""
    f = "true" if trunc else "false"
    h = f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult{ns}>'
    return f"{h}<IsTruncated>{f}</IsTruncated>{t}{body}</ListBucketResult>"


def _s3_mock(listings: Mapping[str, str], blobs: Mapping[str, bytes]) -> _ReqFn:
    def _fn(r: httpx.Request) -> httpx.Response:
        if r.url.params.get("list-type") == "2":
            pfx = r.url.params["prefix"]
            return (
                httpx.Response(200, text=listings[pfx]) if pfx in listings else httpx.Response(404)
            )
        k = r.url.path.lstrip("/")
        return httpx.Response(200, content=blobs[k]) if k in blobs else httpx.Response(404)

    return _fn


def _kline_csv(
    t0: int,
    n: int,
    *,
    step: int = MIN_MS,
    px0: float = 100.0,
    hdr: bool = True,
    us: bool = False,
    bom: bool = False,
) -> bytes:
    h0 = "open_time,open,high,low,close,volume,close_time,quote_volume,"
    h1 = "count,taker_buy_volume,taker_buy_quote_volume,ignore"
    rows, m = ([h0 + h1] if hdr else []), (1_000 if us else 1)
    for i in range(n):
        ot, ct, p = (t0 + i * step) * m, (t0 + (i + 1) * step - 1) * m, px0 + i
        rows.append(f"{ot},{p:.2f},{p + 1:.2f},{p - 0.5:.2f},{p + 0.5:.2f},10,{ct},1000,5,5,500,0")
    return (("\ufeff" if bom else "") + "\n".join(rows) + "\n").encode("utf-8")


def _funding_csv(rows: Sequence[tuple[int, float]], *, iv_h: int | None = 8) -> bytes:
    h = "calc_time," + ("" if iv_h is None else "funding_interval_hours,") + "last_funding_rate"
    body = [f"{t},{r:.8f}" if iv_h is None else f"{t},{iv_h},{r:.8f}" for t, r in rows]
    return "\n".join([h, *body, ""]).encode("utf-8")


# --- 1. Base, HTTP Retry/Backoff, Causal Alignment, Synthesis & Clock ---


def test_base_errors_secrets_and_atomic_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for cls in (base.AdapterAuthError, base.AdapterRequestError):
        assert issubclass(cls, base.AdapterError) and issubclass(cls, RuntimeError)
    err = base.AdapterRequestError("boom", status_code=503, url="/v1/test")
    assert (err.status_code, err.url) == (503, "/v1/test")
    with pytest.raises(TypeError, match="abstract"):
        cast("Any", base.BaseAdapter)()

    env_file = tmp_path / ".env"
    env_file.write_text('# comment\n\nexport MY_SEC="s3cr3t-value"\nOTHER=123\n', "utf-8")
    monkeypatch.delenv("MY_SEC", raising=False)
    monkeypatch.delenv("MY_PRI", raising=False)
    assert base.load_env_secret(("MY_PRI", "MY_SEC"), env_file=env_file) == "s3cr3t-value"
    monkeypatch.setenv("MY_PRI", "env-wins")
    assert base.load_env_secret(("MY_PRI", "MY_SEC"), env_file=env_file) == "env-wins"
    with pytest.raises(base.AdapterAuthError, match="Missing custom token") as ei:
        base.load_env_secret(("ABS_A", "ABS_B"), env_file=tmp_path / "nope", label="custom token")
    assert "s3cr3t-value" not in str(ei.value)

    mf = tmp_path / "sub" / "meta.json"
    ht.atomic_write_json(mf, {"b": 2, "a": 1})
    assert json.loads(mf.read_text("utf-8")) == {"a": 1, "b": 2}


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
        ("Thu, 15 Jun 2034 12:00:00 GMT", "pos"),
    ],
)
def test_parse_retry_after_matrix(raw: str | None, expected: float | str | None) -> None:
    got = ht.parse_retry_after(raw, now=1_750_000_000.0)
    if expected == "pos":
        assert got is not None and got > 0.0
    else:
        assert got is None if expected is None else got == approx(expected)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"retries": 0}, "retries"),
        ({"retries": True}, "retries"),
        ({"min_delay": 5.0, "max_delay": 1.0}, "delay bounds"),
        ({"jitter": -0.1}, "jitter"),
    ],
)
def test_retry_policy_validation_matrix(kw: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ht.RetryPolicy(**kw)


def test_http_retry_and_transport_handling(caplog: pytest.LogCaptureFixture) -> None:
    p_kw: dict[str, Any] = {
        "retries": 3,
        "status_backoff_factor": 0.5,
        "transport_backoff_factor": 0.25,
    }
    pol = ht.RetryPolicy(**p_kw, exponential=True, min_delay=0.1, max_delay=2.0)
    assert ht.compute_retry_delay(pol, 0, retry_after="99") == approx(2.0)
    assert ht.compute_retry_delay(pol, 0, retry_after="0.01") == approx(0.1)
    assert ht.compute_retry_delay(pol, 1, is_transport=True) == approx(0.5)

    sleeps, calls = [], {"n": 0}

    def _flaky(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"}, text="slow")
        if calls["n"] == 2:
            raise httpx.ConnectError("drop", request=req)
        return httpx.Response(200, json={"ok": True})

    tr = _MT(_flaky)
    with (
        caplog.at_level(logging.WARNING, logger="naughty.adapters.http"),
        httpx.Client(transport=tr) as c,
    ):
        resp = ht.request_with_retry(
            c, "GET", "https://ex.test/d", policy=pol, sleeper=sleeps.append, service_label="Svc"
        )
    assert resp.json() == {"ok": True} and calls["n"] == 3 and sleeps == approx([1.25, 0.5])
    assert any("HTTP 429" in r.message for r in caplog.records)

    sleeps.clear()
    t404 = _MT(lambda _r: httpx.Response(404))
    with httpx.Client(transport=t404) as c, pytest.raises(base.AdapterRequestError) as e404:
        ht.request_with_retry(c, "GET", "https://ex.test/x", policy=pol, sleeper=sleeps.append)
    assert e404.value.status_code == 404 and sleeps == []

    def _timeout(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=r)

    fast, tt = ht.RetryPolicy(retries=2, min_delay=0.0, max_delay=0.1), _MT(_timeout)
    with (
        httpx.Client(transport=tt) as c,
        pytest.raises(base.AdapterRequestError, match="transport failure"),
    ):
        ht.request_with_retry(c, "GET", "https://ex.test/s", policy=fast, sleeper=_noop)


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
    def _i(*xs: int) -> np.ndarray:
        return np.array(xs, dtype=np.int64)

    def _f(*xs: float) -> np.ndarray:
        return np.array(xs, dtype=np.float64)

    bounds = _i(1000, 2000, 3000)
    got = base.align_series_backward(_i(2001, 1000, 2000), _f(999.0, 10.0, 20.0), bounds)
    assert got.tolist() == approx([10.0, 20.0, 999.0])
    assert math.isnan(base.align_series_backward(_i(1001), _f(1.0), _i(1000))[0])
    with pytest.raises(ValueError, match="identical lengths"):
        base.align_series_backward(_i(1000), _f(1.0, 2.0), bounds)

    ob = [
        _ob(T0_MS + 59_000, 100.0, 5.0, 101.0, 4.0),
        _ob(T0_MS + 60_001, 200.0, 1.0, 201.0, 1.0),
        _ob(T0_MS + 119_000, 105.0, 1.0, 104.0, 1.0),
        _ob(T0_MS + 119_500, 100.0, -1.0, 101.0, 1.0),
    ]
    bp, ap, bs, asz, cov = base.align_l1_orderbook_causal(
        ob, _i(T0_MS + MIN_MS, T0_MS + 2 * MIN_MS)
    )
    assert bp.tolist() == approx([100.0, 200.0]) and ap.tolist() == approx([101.0, 201.0])
    assert bs.tolist() == approx([5.0, 1.0]) and asz.tolist() == approx([4.0, 1.0])
    assert cov == approx(1.0)

    raw_tr = [
        _tr(T0_MS + 5_000, "B", 101.0, 2.0, 1, 10, True),
        _tr(T0_MS + 5_000, "B", 101.0, 2.0, 1, 10, True),  # dup
        _tr(T0_MS + 6_000, "A", 99.0, 3.0, 1, 11, True),  # diff oid
        _tr(T0_MS + 7_000, "B", 150.0, 9.0, 2, 12, False),  # maker
        _tr(T0_MS + 2 * MIN_MS, "B", 200.0, 5.0, 3, 13, True),  # == end
    ]
    trades = base.filter_and_dedup_trades(raw_tr, T0_MS, T0_MS + 2 * MIN_MS, require_crossed=True)
    assert trades.height == 2
    hi, lo, bv, sv, vol = base.aggregate_trades_to_1m(trades, T0_MS, 2, _f(100.0, 102.0))
    assert hi.tolist() == approx([101.0, 102.0]) and lo.tolist() == approx([99.0, 102.0])
    assert bv.tolist() == approx([2.0, 0.0]) and sv.tolist() == approx([3.0, 0.0])
    assert vol.tolist() == approx([5.0, 0.0])

    l0 = {"timestamp": T0_MS + 10_000, "symbol": "BTC", "side": "short", "price": 100, "size": 5}
    l1 = {"timestamp": T0_MS + 20_000, "symbol": "BTC", "direction": "Close Long", "usd": 300.0}
    l2 = {"timestamp": T0_MS + 2 * MIN_MS, "symbol": "BTC", "side": "short", "usd": 999.0}
    l3 = {"timestamp": T0_MS + 30_000, "symbol": "BTC", "side": "invalid", "usd": 100.0}
    lb, ls = base.aggregate_liquidations_1m([l0, l1, l2, l3], T0_MS, 2)
    assert lb.tolist() == approx([500.0, 0.0]) and ls.tolist() == approx([300.0, 0.0])
    lrow = {"timestamp": T0_MS, "coin": "BTC", "side": "B", "notional_usd": 40.0}
    exp_l = base.LiquidationTick(T0_MS, "BTC", base.LiquidationSide.SHORT, 40.0)
    assert base.parse_liquidation_row(lrow) == exp_l


def test_resample_tick_synthesis_dst_clock_and_token_bucket() -> None:
    ts3 = _ns(T0_MS + MIN_MS, T0_MS + 2 * MIN_MS, T0_MS + 3 * MIN_MS)
    s1 = "ts_event open high low close volume liq_buy_usd force_cancels oi s3_trigger_skew_2pct"
    rows1 = [
        (ts3[0], 100.0, 102.0, 99.0, 101.0, 10.0, 100.0, 1.0, 500.0, 0.1),
        (ts3[1], 101.0, 105.0, 100.0, 102.0, 20.0, 200.0, 2.0, 510.0, 0.2),
        (ts3[2], 102.0, 103.0, 98.0, 100.5, 30.0, 50.0, 3.0, 520.0, -0.3),
    ]
    df_3m = base.resample_enriched_bars(pl.DataFrame(rows1, schema=s1.split(), orient="row"), "3m")
    r = df_3m.row(0, named=True)
    assert df_3m.height == 1 and r["ts_event"] == ts3[2]
    assert (r["open"], r["high"], r["low"], r["close"]) == (100.0, 105.0, 98.0, 100.5)
    assert (r["volume"], r["liq_buy_usd"], r["force_cancels"]) == approx((60.0, 350.0, 6.0))
    assert (r["oi"], r["s3_trigger_skew_2pct"]) == approx((520.0, -0.3))
    with pytest.raises(ValueError, match="finer timeframe"):
        base.resample_enriched_bars(df_3m, "1m", source_timeframe="3m")

    inst = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    s2 = "ts_event open high low close volume spread bid_sz ask_sz"
    rows2 = [
        (ts3[0], 100.0, 106.0, 99.0, 105.0, 40.0, 0.2, 10.0, 12.0),
        (ts3[1], 105.0, 106.0, 101.0, 102.0, 20.0, 0.4, 8.0, 9.0),
    ]
    bars = pl.DataFrame(rows2, schema=s2.split(), orient="row")
    ticks = base.synthesize_ticks_from_bars(bars, inst, price_precision=2, size_precision=4)
    quotes = [t for t in ticks if isinstance(t, QuoteTick)]
    trades = [t for t in ticks if isinstance(t, TradeTick)]
    assert len(ticks) == 16 and all(float(q.ask_price) > float(q.bid_price) for q in quotes)
    assert all(t.ts_event <= ts3[1] for t in ticks)
    assert [float(t.price) for t in trades[:4]] == approx([100.0, 99.0, 106.0, 105.0])
    assert [float(t.price) for t in trades[4:]] == approx([105.0, 106.0, 101.0, 102.0])
    assert trades[1].aggressor_side == AggressorSide.SELL
    assert trades[5].aggressor_side == AggressorSide.BUY
    for bad_prec in (True, -1):
        with pytest.raises(ValueError, match="price_precision"):
            base.synthesize_ticks_from_bars(bars, inst, price_precision=bad_prec)

    est = int(base.weeknight_session_close_ms(date(2026, 1, 15), 2)[0])
    edt = int(base.weeknight_session_close_ms(date(2026, 7, 15), 2)[0])
    assert est == _utc_ms(2026, 1, 14, 21, 1) and edt == _utc_ms(2026, 7, 14, 20, 1)

    bucket = base.TokenBucket(rate_per_sec=1000.0, capacity=2.0)
    assert bucket.rate == approx(base.MAX_ALLOWED_RPS) and bucket.acquire(1.0) == 0.0
    with pytest.raises(ValueError, match="rate_per_sec"):
        base.TokenBucket(rate_per_sec=0.0)
    with pytest.raises(ValueError, match="capacity"):
        base.TokenBucket(rate_per_sec=1.0, capacity=-1.0)


# --- 2. Hyperliquid Adapter & Sub-Minute Trade-to-Bar Synthesizer ---

_HL_RES, _HL_CAN = hl.resolve_hl_instrument_id, hl.canonical_hl_coin


@pytest.mark.parametrize(
    ("fn", "sym", "kw", "expected"),
    [
        (_HL_RES, "BTC", {}, "BTC-USD-PERP.HYPERLIQUID"),
        (_HL_RES, "XYZ100", {"hip3": True}, "xyz:XYZ100-USD-PERP.HYPERLIQUID"),
        (_HL_RES, "XYZ100", {"hip3": False}, "XYZ100-USD-PERP.HYPERLIQUID"),
        (_HL_RES, "xyz:XYZ100-USD-PERP.HYPERLIQUID", {}, "xyz:XYZ100-USD-PERP.HYPERLIQUID"),
        (_HL_CAN, "xyz:XYZ100-USD-PERP.HYPERLIQUID", {}, "xyz:XYZ100"),
        (_HL_CAN, "ETH-USD-PERP", {}, "ETH"),
    ],
)
def test_hl_symbol_resolution_matrix(
    fn: Callable[..., str], sym: str, kw: dict[str, Any], expected: str
) -> None:
    assert fn(sym, **kw) == expected


def test_hl_presets_asset_ctx_and_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    presets = hl.build_hl_fee_presets()
    assert presets["conserv_tm"].maker < 0.0 and presets["retail_tt"].taker == approx(bps(0.90))

    raw = _hl_ctx(0, 100.5, 1250.5, 100.2, 100.8, oracle=100.0, markPx="101.0", funding="0.0001")
    rest = hl.parse_asset_ctx_entry(raw)
    assert rest["oi"] == approx(1250.5) and rest["premium"] == approx(0.01)
    assert (rest["impact_bid"], rest["impact_ask"]) == approx((100.2, 100.8))
    assert rest["impact_spread_bps"] == approx((0.6 / 100.5) * 1e4)

    ws_k = ("open_interest", "mark_price", "oracle_price", "funding_rate", "impact_pxs")
    ws_v = (500.0, 200.0, 200.0, -0.0002, [199.5, 200.5])
    ws = hl.parse_all_dex_asset_ctx_entry(dict(zip(ws_k, ws_v, strict=True)))
    assert ws["oi"] == approx(500.0) and ws["impact_spread_bps"] == approx((1.0 / 200.0) * 1e4)

    bad_in = {"openInterest": True, "midPx": "0", "impactPxs": ["105", "100"]}
    assert _fs("oi mid_px impact_spread_bps").isdisjoint(hl.parse_asset_ctx_entry(bad_in))
    assert math.isnan(base.compute_impact_spread_bps(105.0, 100.0))

    with pytest.raises(ValueError, match="Unknown Hyperliquid fee_preset"):
        hl.Hyperliquid(fee_preset=cast("Any", "nope"))
    with pytest.raises(ValueError, match="environment"):
        hl.Hyperliquid(environment=cast("Any", "staging"))

    env_t, fp_t = hl.HLEnvironment.TESTNET, hl.HLFeePreset.CONSERV_TM
    ad = hl.Hyperliquid(
        hip3=True, environment=env_t, fee_preset=fp_t, private_key="0xdeadbeefsecret"
    )
    assert "0xdeadbeefsecret" not in repr(ad) and ad.ws_url == hl.HYPERLIQUID_TESTNET_WS_URL
    assert ad.nautilus_environment == HlEnv.TESTNET
    assert ad.can_provide_symbol("BTC") and not ad.can_provide_symbol("^VIX")
    assert ad.build_data_client_config(http_timeout_secs=15).environment == HlEnv.TESTNET
    assert isinstance(ad.build_sandbox_exec_config(capital=50_000.0).fee_model, MakerTakerFeeModel)
    assert ad.build_live_exec_config().environment == HlEnv.TESTNET
    with pytest.raises(TypeError, match="Nautilus FeeModel"):
        ad.build_sandbox_exec_config(fee_model=cast("Any", "bad"))

    monkeypatch.delenv("HL_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HYPERLIQUID_PRIVATE_KEY", raising=False)
    with pytest.raises(base.AdapterAuthError):
        hl.Hyperliquid(env_file=tmp_path / "missing.env").build_live_exec_config()

    b = ad.load_backtest(SimpleNamespace(traded_symbols=(), tradable_symbols=None), timeframe="1h")
    assert b is not None and b.instruments == {}


def test_hl_universe_listing_cache_bulk_aux_and_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts: list[dict[str, Any]] = []
    dead = {"name": "DEAD", "isDelisted": True}
    core_meta = [*({"name": f"COIN{i:03d}"} for i in range(210)), dead]
    core_ctxs = [
        _hl_ctx(1_000_000 + i * 100, 10 + i * 0.1, 500 + i, 9.99 + i * 0.1, 10.01 + i * 0.1)
        for i in range(210)
    ]
    core_ctxs.append({"dayNtlVlm": "999999999"})
    hip3_c = _hl_ctx(50_000_000, 20000.0, 1200.0, 19995.0, 20005.0, oracle=19990.0)
    flaky = {"done": False}

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        posts.append(body)
        t = body.get("type")
        if t == "metaAndAssetCtxs":
            if not flaky["done"]:
                flaky["done"] = True
                return httpx.Response(503, text="busy")
            if body.get("dex") == "xyz":
                return httpx.Response(200, json=[{"universe": [{"name": "xyz:XYZ100"}]}, [hip3_c]])
            return httpx.Response(200, json=[{"universe": core_meta}, core_ctxs])
        if t == "meta":
            return httpx.Response(200, json={"universe": [*core_meta[:3], dead]})
        if t == "candleSnapshot":
            ts = 1_700_000_000_000 if body["req"]["coin"] == "BTC" else 1_710_000_000_000
            return httpx.Response(200, json=[{"t": ts + 86_400_000}, {"t": ts}])
        return httpx.Response(404)

    tr = _MT(_handler)
    u_kw: dict[str, Any] = {"top_n": 3, "min_day_ntl_vlm": 1e6, "include_hip3": True}
    top3 = hl.discover_hl_universe(**u_kw, exclude=("COIN209",), transport=tr, sleeper=_noop)
    assert top3 == ["xyz:XYZ100", "COIN208", "COIN207"]

    posts.clear()
    with hl.Hyperliquid(hip3=False, transport=tr, sleeper=_noop) as ad:
        s_aux = _fs("mid_px impact_bid impact_ask impact_spread_bps")
        polled = ad.poll_live_aux([f"COIN{i:03d}" for i in range(210)], s_aux)
        assert len(polled) == 210 and len(posts) == 1
        assert polled["COIN000"]["impact_spread_bps"] == approx((0.02 / 10.0) * 1e4)
        assert ad.fetch_perp_universe(exclude=("COIN001",)) == ["COIN000", "COIN002"]

    posts.clear()
    cf = tmp_path / "listings.json"
    kw: dict[str, Any] = {"cache_path": cf, "transport": tr, "sleeper": _noop}
    r1 = hl.fetch_hl_listing_timestamps_ms(["BTC", "ETH-USD-PERP.HYPERLIQUID"], **kw)
    assert r1 == {"BTC": 1_700_000_000_000, "ETH": 1_710_000_000_000} and len(posts) == 2
    posts.clear()
    assert hl.fetch_hl_listing_timestamps_ms(["BTC", "ETH"], **kw) == r1 and posts == []
    cf.write_text("{corrupt", encoding="utf-8")
    assert hl.fetch_hl_listing_timestamps_ms(["BTC"], **kw) == {"BTC": 1_700_000_000_000}

    class _FakeNtHttp:
        def __init__(self, *, environment: Any, timeout_secs: int) -> None:
            del environment, timeout_secs

        async def load_instrument_definitions(self, **_kw: Any) -> list[Any]:
            await asyncio.sleep(0)
            ids = ("BTC-USD-PERP.HYPERLIQUID", "xyz:XYZ100-USD-PERP.HYPERLIQUID")
            return [SimpleNamespace(id=InstrumentId.from_str(s)) for s in ids]

    monkeypatch.setattr(hl, "HyperliquidHttpClient", _FakeNtHttp)

    async def _inside_loop() -> list[str]:
        return hl.Hyperliquid(hip3=False).fetch_perp_universe()

    assert asyncio.run(_inside_loop()) == ["BTC"]


def test_hl_trade_bar_aggregator_buckets_late_dup_and_flush() -> None:
    assert hl.is_sub_minute_timeframe("5s") and hl.is_sub_minute_timeframe("30s")
    assert not hl.is_sub_minute_timeframe("1m")
    assert hl.HYPERLIQUID_MAINNET_WS_URL.startswith("wss://")

    agg, t0 = hl.HyperliquidTradeBarAggregator("5s"), 1_750_000_000_000

    def _m(px: str, sz: str, side: str, dt: int, tid: int | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {"coin": "BTC", "px": px, "sz": sz, "side": side, "time": t0 + dt}
        return d if tid is None else {**d, "tid": tid}

    rows = [
        _m("100.0", "2.0", "B", 100, 1),
        _m("105.0", "1.0", "A", 500, 2),
        _m("105.0", "1.0", "A", 500, 2),
        _m("98.0", "3.0", "B", 4999, 3),
        _m("-1", "1.0", "B", 1000),
        _m("100", "1.0", "X", 1000),
    ]
    assert agg.ingest_ws_message({"channel": "trades", "data": rows}) == []
    assert agg.duplicate_trades_dropped == 1
    assert agg.next_flush_deadline_ns() == (t0 + 5_000) * NS_PER_MS

    t1_ns = (t0 + 5_000) * NS_PER_MS
    closed = agg.ingest_trade(coin="BTC", price=101.0, size=1.0, side="B", ts_ns=t1_ns, tid=4)
    exp = hl.SynthesizedBar("BTC", t1_ns, 100.0, 105.0, 98.0, 98.0, 6.0, 599.0, 494.0, 105.0, 3)
    assert closed == [exp]
    assert closed[0].aux_dict() == approx({"quote_vol": 599.0, "buy_vol": 494.0, "sell_vol": 105.0})

    late_ns = (t0 + 2_000) * NS_PER_MS
    assert (
        agg.ingest_trade(coin="BTC", price=50.0, size=10.0, side="A", ts_ns=late_ns, tid=99) == []
    )
    assert agg.late_trades_dropped == 1
    flushed = agg.flush_closed((t0 + 10_000) * NS_PER_MS)
    assert len(flushed) == 1 and flushed[0].ts_event == (t0 + 10_000) * NS_PER_MS
    assert agg.flush_closed((t0 + 15_000) * NS_PER_MS) == [] and agg.bars_emitted == 2
    agg.reset()
    assert (agg.bars_emitted, agg.trades_processed) == (0, 0)


_TR_ST = st.tuples(
    st.sampled_from(["BTC", "ETH"]),
    st.integers(0, 24_999),
    st.floats(1.0, 10_000.0, allow_nan=False, allow_infinity=False),
    st.floats(0.001, 100.0, allow_nan=False, allow_infinity=False),
    st.sampled_from(["B", "A"]),
)


@settings(max_examples=25, deadline=None)
@given(trades=st.lists(_TR_ST, min_size=1, max_size=40))
def test_hl_trade_bar_ohlcv_property(trades: list[tuple[str, int, float, float, str]]) -> None:
    agg, base_ms = hl.HyperliquidTradeBarAggregator("5s"), 1_750_000_000_000
    ordered = sorted(trades, key=lambda r: r[1])
    emitted: list[hl.SynthesizedBar] = []
    for idx, (coin, off, px, sz, side) in enumerate(ordered):
        ts = (base_ms + off) * NS_PER_MS
        emitted.extend(
            agg.ingest_trade(coin=coin, price=px, size=sz, side=side, ts_ns=ts, tid=idx + 1)
        )
    emitted.extend(agg.flush_closed((base_ms + 30_000) * NS_PER_MS))

    last_ts: dict[str, int] = {}
    for b in emitted:
        assert b.low <= b.open <= b.high and b.low <= b.close <= b.high and b.volume > 0.0
        assert b.quote_vol == approx(b.buy_vol + b.sell_vol, rel=1e-9)
        assert b.ts_event % (5_000 * NS_PER_MS) == 0
        assert b.coin not in last_ts or b.ts_event > last_ts[b.coin]
        last_ts[b.coin] = b.ts_event
    assert sum(b.volume for b in emitted) == approx(sum(r[3] for r in ordered), rel=1e-9)
    assert sum(b.trade_count for b in emitted) == len(ordered)


def test_hl_live_trade_bar_stream_chunking_flush_and_reconnect() -> None:
    sent, statuses = [], []
    t0 = 1_750_000_000_000
    clock, attempt = {"ns": (t0 + 2_000) * NS_PER_MS}, {"n": 0}

    def _ws_tr(coin: str, px: str, sz: str, side: str, dt: int, tid: int) -> str:
        row = {"coin": coin, "px": px, "sz": sz, "side": side, "time": t0 + dt, "tid": tid}
        return json.dumps({"channel": "trades", "data": [row]})

    def _ws_connect(_url: str, **_kw: Any) -> _FakeWs:
        attempt["n"] += 1
        if attempt["n"] == 1:
            return _FakeWs(
                [_ws_tr("BTC", "50000", "0.5", "B", 1000, 1), ConnectionResetError("drop")], sent
            )
        return _FakeWs([_ws_tr("ETH", "3000", "2.0", "A", 1200, 2)], sent)

    ad = hl.Hyperliquid(hip3=False)
    stream = ad.build_trade_bar_stream(
        ["BTC-USD-PERP.HYPERLIQUID", "ETH", "SOL"],
        timeframe="5s",
        max_symbols_per_ws=2,
        flush_grace_secs=0.0,
        flush_poll_secs=0.02,
        reconnect_initial_secs=0.02,
        reconnect_max_secs=0.05,
        on_status=lambda c, e: statuses.append((c, e)),
        ws_connect=_ws_connect,
        clock_ns=lambda: clock["ns"],
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",))
    with stream:
        assert _wait_until(lambda: stream.trades_processed >= 2 and stream.reconnect_count >= 1)
        clock["ns"] = (t0 + 6_000) * NS_PER_MS
        assert _wait_until(lambda: stream.bars_emitted >= 2)
        bars = stream.drain()

    assert [b.coin for b in bars] == ["BTC", "ETH"]
    assert all(b.ts_event == (t0 + 5_000) * NS_PER_MS for b in bars)
    subs = {m["subscription"]["coin"] for m in sent if m.get("method") == "subscribe"}
    assert {"BTC", "ETH", "SOL"}.issubset(subs)
    assert any(ev.get("type") == "disconnected" for _, ev in statuses)


# --- 3. Binance Vision Adapter (Parsers, Funding, Cache, Configs) ---


def test_binance_s3_kline_funding_parsers_and_resampling() -> None:
    pk, af, rb = bn.parse_binance_klines_csv, bn.align_binance_funding, bn.resample_binance_bars
    pfx = "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m"
    xml_ks = [f"{pfx}-2026-01.zip.CHECKSUM", f"{pfx}-2026-02.zip", f"{pfx}-2026-01.zip"]
    keys, nxt = bn.parse_s3_listing_xml(_s3_xml(xml_ks, trunc=True, tok="tok-2"))
    assert keys == [f"{pfx}-2026-01.zip", f"{pfx}-2026-02.zip"] and nxt == "tok-2"
    with pytest.raises(base.AdapterError, match="Malformed"):
        bn.parse_s3_listing_xml("<broken")

    t0 = _utc_ms(2026, 1, 1)
    df_ms = pk(_kline_csv(t0, 3, bom=True), timeframe="1m")
    df_us = pk(_kline_csv(t0, 3, hdr=False, us=True), timeframe="1m")
    assert df_ms["ts_event"].to_list() == df_us["ts_event"].to_list()
    assert df_ms["ts_event"][0] == (t0 + MIN_MS) * NS_PER_MS

    rows_110 = [
        f"{t0 + i * MIN_MS},100,101,99,{'0' if i == 109 else '100'},"
        f"{'0' if i < 105 else '0.5'},{t0 + (i + 1) * MIN_MS - 1},0,0,0,0,0"
        for i in range(110)
    ]
    df_pref = pk("\n".join(rows_110).encode(), timeframe="1m")
    assert df_pref.height == 109 and df_pref["volume"][-1] == approx(0.5)
    assert pk(b"", timeframe="1m").is_empty()
    with pytest.raises(base.AdapterError, match="at least 6 columns"):
        pk(b"1,2,3\n", timeframe="1m")

    assert bn.snap_funding_ts_ms(t0 + 12) == t0
    assert bn.snap_funding_ts_ms(t0 + 59_990) == t0 + MIN_MS
    df_1m = pk(_kline_csv(t0, 1440), timeframe="1m")
    df_1d = pk(_kline_csv(t0, 1, step=24 * HOUR_MS), timeframe="1d")
    h8, h16, h24 = 8 * HOUR_MS + 1, 16 * HOUR_MS + 2, 24 * HOUR_MS + 1
    f_rows = [(t0 + 3, 5e-4), (t0 + h8, 1e-4), (t0 + h16, 2e-4), (t0 + h24, 3e-4)]
    f_df = bn.parse_binance_funding_csv(_funding_csv(f_rows, iv_h=None))
    a_1m = af(df_1m, f_df, timeframe="1m")
    assert a_1m["funding"][0] == approx(0.0005) and a_1m["funding_settlement"][0] == approx(0.0)
    assert a_1m["funding_settlement"].sum() == approx(0.0006)

    res_1d = rb(a_1m, source_timeframe="1m", target_timeframe="1d")
    a_1d = af(df_1d, f_df, timeframe="1d")
    assert res_1d["ts_event"].to_list() == a_1d["ts_event"].to_list()
    assert res_1d["funding_settlement"][0] == approx(a_1d["funding_settlement"][0])
    assert res_1d["funding"][0] == approx(a_1d["funding"][0])

    t4 = _utc_ms(2026, 1, 1, 4, 0)
    b5 = _bars("ts_event", _ns(t4 - 5 * MIN_MS, t4 + 5 * MIN_MS), [100.0, 100.0])
    a_5m = af(b5, pl.DataFrame({"ts_event": _ns(t4), "funding_rate": [0.0004]}), timeframe="5m")
    assert a_5m["funding_settlement"].to_list() == approx([0.0, 0.0])
    assert a_5m["funding"][1] == approx(0.0004)

    mon = _utc_ms(2026, 1, 5)
    d10 = pk(_kline_csv(mon, 10, step=24 * HOUR_MS), timeframe="1d")
    df_1w = rb(d10, source_timeframe="1d", target_timeframe="1w")
    assert df_1w.height == 1 and df_1w["ts_event"][0] == (mon + 7 * 24 * HOUR_MS) * NS_PER_MS


_BM, _BP, _JSON_MODE = bn.BinanceMarket, BinanceProductType, BinanceSpotMarketDataMode.Json
type _SpotMode = BinanceSpotMarketDataMode | None
_USDM_OPTS: dict[str, Any] = {
    "market": _BM.USDM,
    "environment": "testnet",
    "max_retries": 4,
    "use_usdm_raw_trades": True,
    "futures_leverages": {"BTCUSDT": 5},
    "futures_margin_types": {"BTCUSDT": BinanceMarginType.ISOLATED},
}


@pytest.mark.parametrize(
    ("kw", "prod", "env", "us", "mode"),
    [
        (_USDM_OPTS, _BP.USD_M, BnEnv.TESTNET, False, None),
        ({"market": _BM.SPOT, "environment": "live"}, _BP.SPOT, BnEnv.LIVE, False, None),
        ({"market": _BM.SPOT, "us": True}, _BP.SPOT, BnEnv.LIVE, True, _JSON_MODE),
        ({"market": _BM.COINM, "environment": "demo"}, _BP.COIN_M, BnEnv.DEMO, False, None),
    ],
)
def test_binance_config_matrix(
    kw: dict[str, Any], prod: BinanceProductType, env: BnEnv, us: bool, mode: _SpotMode
) -> None:
    cfgs = bn.build_nautilus_binance_configs(**kw)
    assert (cfgs.data.product_type, cfgs.data.environment, cfgs.data.us) == (prod, env, us)
    assert cfgs.execution.us is us
    if mode is not None:
        assert cfgs.data.spot_market_data_mode == mode
    if "max_retries" in kw:
        assert cfgs.data.max_retries == 4 and cfgs.data.use_usdm_raw_trades is True
        assert cfgs.execution.futures_leverages == {"BTCUSDT": 5}


def test_binance_symbols_presets_and_us_spot_regression() -> None:
    assert bn.BinanceVision is bn.Binance and "usdm" in bn.BINANCE_FEE_PRESETS
    assert bn.canonical_binance_symbol("btcusdt-perp.binance") == "BTCUSDT"
    assert bn.resolve_binance_instrument_id("BTCUSDT", market="usdm") == "BTCUSDT-PERP.BINANCE"
    assert bn.resolve_binance_instrument_id("BTCUSDT", market="spot") == "BTCUSDT.BINANCE"
    assert bn.resolve_binance_instrument_id("BTCUSD_PERP", market="coinm") == "BTCUSD_PERP.BINANCE"
    assert bn.build_binance_fee_presets()["tradfi_perp"].maker == 0.0

    us_spot = bn.Binance(market="spot").build_nautilus_configs(us=True)
    assert us_spot.data.us is True and us_spot.data.spot_market_data_mode == _JSON_MODE
    with pytest.raises(ValueError, match="Spot"):
        bn.build_nautilus_binance_configs(market=_BM.USDM, us=True)


@pytest.mark.parametrize(
    ("kw", "exc_cls", "match"),
    [
        ({"fees": Fees(maker=0.0, taker=0.0), "fee_preset": "usdm"}, ValueError, "not both"),
        ({"market": "invalid"}, ValueError, "market"),
        ({"timeout_s": 0.0}, ValueError, "timeout_s"),
        ({"fees": 0.001}, TypeError, "Fees instance"),
    ],
)
def test_binance_init_validation_matrix(
    kw: dict[str, Any], exc_cls: type[Exception], match: str
) -> None:
    with pytest.raises(exc_cls, match=match):
        bn.Binance(**cast("Any", kw))


def test_binance_cache_markets_and_instruments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jan_ms, feb_ms, um = _utc_ms(2026, 1, 1), _utc_ms(2026, 2, 1), "data/futures/um"
    k_jan = f"{um}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"
    k_feb = f"{um}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip"
    k_d1 = f"{um}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-03-01.zip"
    f_jan = f"{um}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-01.zip"
    f_feb = f"{um}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-02.zip"
    zips = {
        k_jan: _zip_bytes("jan.csv", _kline_csv(jan_ms, 15, px0=90_000.0)),
        k_feb: _zip_bytes("feb.csv", _kline_csv(feb_ms, 15, px0=95_000.0)),
        k_d1: _zip_bytes("m1.csv", _kline_csv(_utc_ms(2026, 3, 1), 5, px0=96_000.0)),
        f_jan: _zip_bytes("fj.csv", _funding_csv([(jan_ms + 8 * HOUR_MS, 0.0001)])),
        f_feb: _zip_bytes("ff.csv", _funding_csv([(feb_ms + 8 * HOUR_MS, 0.0002)])),
    }
    pub, log = {"feb_f": False}, []

    def _tr(req: httpx.Request) -> httpx.Response:
        log.append(str(req.url))
        if req.url.params.get("list-type") == "2":
            pfx, tok = req.url.params["prefix"], req.url.params.get("continuation-token")
            if pfx == f"{um}/monthly/klines/BTCUSDT/1m/":
                xml = _s3_xml([k_jan], trunc=True, tok="p2") if tok is None else _s3_xml([k_feb])
                return httpx.Response(200, text=xml)
            if pfx == f"{um}/daily/klines/BTCUSDT/1m/":
                return httpx.Response(200, text=_s3_xml([f"{pfx}BTCUSDT-1m-2026-01-15.zip", k_d1]))
            if pfx == f"{um}/monthly/fundingRate/BTCUSDT/":
                fks = [f_jan, f_feb] if pub["feb_f"] else [f_jan]
                return httpx.Response(200, text=_s3_xml(fks))
            return httpx.Response(404)
        key = req.url.path.lstrip("/")
        return httpx.Response(200, content=zips[key]) if key in zips else httpx.Response(404)

    cdir = tmp_path / "bn_cache"
    with _bn(_tr, market="usdm", cache_dir=cdir) as ad:

        def _h(s: str | None = None, e: str | None = None, t: str = "1m", **kw: Any) -> int:
            b = ad.load_bars("BTCUSDT", timeframe=t, start=s, end=e, **kw)
            return b.bars["BTCUSDT"][t].height

        assert _h("2026-01-01", "2026-01-31") == 15 and _h("2026-02-01", "2026-02-28") == 15
        pub["feb_f"] = True
        log.clear()
        assert _h("2026-01-01", "2026-02-28") == 30
        assert any("fundingRate" in u for u in log) and not any("klines" in u for u in log)

        log.clear()
        assert _h("2026-01-01", "2026-02-15", "5m") == 6 and log == []
        assert _h("2026-01-01", "2026-03-01", include_daily=True) == 35
        assert any("2026-03-01.zip" in u for u in log)
        assert not any("2026-01-15.zip" in u for u in log)

        (cdir / "klines" / "BTCUSDT_1m.parquet").unlink()
        log.clear()
        assert _h("2026-01-01", "2026-01-31") == 15 and log
        (cdir / "klines" / "BTCUSDT_1m.meta.json").write_text("{corrupt", "utf-8")
        log.clear()
        assert _h() == 30 and log

        errs: list[Exception] = []

        def _worker() -> None:
            try:
                assert _h("2026-01-01", "2026-02-28") == 30
            except Exception as exc:
                errs.append(exc)

        ts = [threading.Thread(target=_worker) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert errs == []

        bad = (
            (([],), {}, "at least one symbol"),
            (("BTCUSDT",), {"timeframe": "5s"}, "minimum supported timeframe"),
            (("BTCUSDT",), {"start": "2026-02-01", "end": "2026-01-01"}, "must be <="),
            (("../etc/passwd",), {}, "Invalid Binance symbol"),
        )
        for args, kw, match in bad:
            with pytest.raises(ValueError, match=match):
                ad.load_bars(*args, **kw)

    ents = [{"start": None, "end": "2026-01-31", "daily": False, "unbounded_as_of": "2026-02-15"}]
    rc: dict[str, Any] = {"req_start": None, "req_end": None, "require_daily": False}
    assert range_covered(ents, **rc, today=date(2026, 2, 15))
    assert not range_covered(ents, **rc, today=date(2026, 2, 16))

    s_k = "data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2026-01.zip"
    s_fn = _s3_mock({"data/spot/monthly/klines/BTCUSDT/1d/": _s3_xml([s_k])}, {s_k: b"bad"})
    with _bn(s_fn, market="spot", cache_dir=tmp_path / "spot_cache") as spot:
        assert not spot.include_funding
        with pytest.raises(base.AdapterError, match="Corrupt Binance Vision zip"):
            spot.load_bars("BTCUSDT", timeframe="1d", start="2026-01-01", end="2026-01-31")

    cm_k = "data/futures/cm/monthly/klines/BTCUSD_PERP/1d/BTCUSD_PERP-1d-2026-01.zip"
    cm_zip = _zip_bytes("cm.csv", _kline_csv(jan_ms, 2, step=24 * HOUR_MS))
    cm_fn = _s3_mock(
        {"data/futures/cm/monthly/klines/BTCUSD_PERP/1d/": _s3_xml([cm_k])}, {cm_k: cm_zip}
    )
    with _bn(cm_fn, market="coinm", cache_dir=tmp_path / "coinm_cache") as cm:
        assert cm.include_funding
        b_cm = cm.load_bars("BTCUSD_PERP", timeframe="1d", start="2026-01-01", end="2026-01-31")
        assert b_cm.bars["BTCUSD_PERP"]["1d"].height == 2
        assert b_cm.instruments["BTCUSD_PERP"] == "BTCUSD_PERP.BINANCE"

    captured: dict[str, Any] = {}

    async def _fake_load(cfg: Any) -> list[object]:
        captured["cfg"] = cfg
        return ["INST"]

    monkeypatch.setattr(bn_adapter_mod, "load_binance_instruments", _fake_load)
    res = asyncio.run(
        bn.Binance(market="usdm").load_nautilus_instruments(load_ids="BTCUSDT-PERP.BINANCE")
    )
    assert res == ["INST"]
    assert captured["cfg"].instrument_provider.load_ids == ["BTCUSDT-PERP.BINANCE"]


# --- 4. 0xArchive Client, 1m/1h Fast Paths, Barbell Books, Caches & WS ---


@pytest.mark.parametrize(
    ("resp", "match"),
    [
        (httpx.Response(200, json=["not", "an", "object"]), "JSON object"),
        (httpx.Response(200, text="{broken"), "malformed JSON"),
    ],
)
def test_ox_malformed_json_errors(resp: httpx.Response, match: str) -> None:
    with _ox_c(lambda _r: resp) as client, pytest.raises(base.AdapterRequestError, match=match):
        client.get_json("/v1/bad")


def test_ox_client_pagination_fast_vs_raw_and_liquidations() -> None:
    t0, calls = T0_MS, []
    dk = ["timestamp", "t", "open", "o", "high", "h", "low", "l", "close", "c", "volume", "x"]
    dv = (True, t0, {"a": 1}, 100.0, [1], 102.0, False, 99.0, True, 101.0, True, {"a": 1})
    clean = {**_candle(t0 + MIN_MS, (101, 104, 100.5, 103, 25)), "t": t0 + MIN_MS, "x": [1]}
    oi_0 = _oi(t0 + 30_000, 0.0, 0.0, 0.0, 0.0, oracle_price=0.0, spread=True, x={"k": 1})
    oi_1 = _oi(t0 + 90_000, 750.0, 100.0, 102.5, 103.0, x=[3])
    c_rows = [
        dict(zip(dk, dv, strict=True)),
        clean,
        {"t": t0 + 2 * MIN_MS, "close": True, "x": "m"},
    ]
    f0 = {"timestamp": t0 + 30_000, "premium": 0.0, "funding_rate": 0.0}
    f1 = {"timestamp": t0 + 90_000, "premium": -0.0001, "funding_rate": 0.0002}
    v0, v1 = (
        {"t": t0, "short_usd": True, "long_usd": {"b": 1}},
        {"t": t0 + MIN_MS, "short_usd": 400.0, "long_usd": False},
    )
    fl = [
        {"t": t0, "orders_force_canceled": True},
        {"t": t0 + MIN_MS, "orders_force_canceled": 12.0},
    ]
    lq = [
        {"timestamp": t0 + 15_000, "side": "short", "price": 100.0, "size": 2.0},
        {"timestamp": t0 + 25_000, "side": "long", "usd": 150.0},
    ]
    routes = {
        "/candles/": _jok(c_rows, meta={"has_more": False}),
        "/openinterest/": _jok([oi_0, oi_1]),
        "/funding/": _jok([f0, f1]),
        "/volume": _jok([v0, v1]),
        "/flow": _jok(fl),
        "/orderbook/": _jok([_ob(t0 + 59_000, 100, 4, 101, 6)]),
        "/trades/": _jok([_tr(t0 + 10_000, "B", 100.8, 3.0, 1, 10, True)]),
        "/liquidations/": _jok(lq),
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        p, rp, pr = req.url.path, req.url.raw_path, dict(req.url.params)
        calls.append((p, rp, pr))
        assert req.headers["X-API-Key"] == "secret-oxa-key"
        assert req.headers["0xArchive-Version"] == ox.OXARCHIVE_VERSION
        if p == "/v1/test/pages":
            r = (
                {"timestamp": t0, "v": 1}
                if pr.get("cursor") is None
                else {"timestamp": t0 + 1000, "v": 2}
            )
            return _jok([r], meta={"next_cursor": "c2", "has_more": True})
        for key, resp in routes.items():
            if p.endswith(key) if key in ("/volume", "/flow") else key in p:
                return resp
        return _jok()

    with _ox_c(_handler, key="secret-oxa-key") as client:
        assert "secret-oxa-key" not in repr(client)
        paged = client.fetch_paginated("/v1/test/pages", t0, t0 + 10_000, limit=1)
        assert [r["v"] for r in paged] == [1, 2]

        calls.clear()
        w = client.fetch_enriched_window
        req = _fs(
            "oi oracle_px mark_px spread funding premium liq_buy_usd liq_sell_usd force_cancels"
        )
        df = w("xyz:XYZ100", t0, t0 + 3 * MIN_MS, required_streams=req)
        assert any(b"/v1/hyperliquid/hip3/candles/xyz%3AXYZ100" in rp for _, rp, _ in calls)
        assert not any("/orderbook/" in p or "/trades/" in p for p, _, _ in calls)
        assert [int(pr["end"]) for p, _, pr in calls if "/candles/" in p] == [t0 + 3 * MIN_MS - 1]
        assert df.height == 2 and math.isnan(df["spread"][0]) and df["spread"][1] == approx(0.5)
        _cols(df, open=[100, 101], close=[101, 103], volume=[0, 25], oi=[0, 750])
        _cols(df, funding=[0, 0.0002], liq_buy_usd=[0, 400], force_cancels=[0, 12])
        df_e = w("xyz:XYZ100", t0, t0, required_streams=req)
        assert df_e.is_empty() and df_e.schema == df.schema

        calls.clear()
        rs = _fs("bid_sz ask_sz buy_vol liq_buy_usd")
        df_raw = w("BTC", t0, t0 + MIN_MS, required_streams=rs)
        assert df_raw.height == 1
        _cols(df_raw, bid_sz=[4.0], buy_vol=[3.0], liq_buy_usd=[200.0])
        assert any("/orderbook/" in p for p, _, _ in calls)
        assert any("/trades/" in p for p, _, _ in calls)
        assert client.fetch_liquidations_window("BTC", t0, t0 + MIN_MS) == [
            base.LiquidationTick(t0 + 15_000, "BTC", base.LiquidationSide.SHORT, 200.0),
            base.LiquidationTick(t0 + 25_000, "BTC", base.LiquidationSide.LONG, 150.0),
        ]

    c0 = _candle(t0, (100, 101, 99, 100.5, 1), s=True)
    with _ox_c(lambda r: _jok([c0]) if "/candles/" in r.url.path else _jok()) as c:
        s0 = _fs("oi mark_px funding")
        df0 = c.fetch_enriched_window("BTC", t0, t0 + MIN_MS, required_streams=s0)
        assert df0.height == 1
        assert all(
            col in df0.columns and math.isnan(df0[col][0]) for col in ("oi", "mark_px", "funding")
        )


def test_ox_barbell_books_causality_and_live_poller() -> None:
    lb_a = [(98.4, 999_999, 100), (98.5, 10_000, 500), (99.5, 25_000, 300), (100.0, 77_777, 88_888)]
    lb_b = [(100.8, 400, 40_000), (101.49, 200, 15_000), (101.6, 100, 888_888)]
    tb_a = [(97.9, 0, 100), (98.2, 1, 6), (99.0, 2, 12), (99.8, 10, 5)]
    tb_b = [(100.1, 50, 0), (101.0, 20, 5), (102.0, 10, 2), (102.5, 100, 0)]
    lb = ox.LiqBookSnapshot(
        T0_MS, tuple(ox.LiqBookLevel(p, float(a), float(b)) for p, a, b in (*lb_a, *lb_b))
    )
    tb = ox.TriggerBookSnapshot(
        T0_MS,
        100.2,
        tuple(ox.TriggerBookLevel(p, float(a), float(b)) for p, a, b in (*tb_a, *tb_b)),
    )

    assert ox.compute_downstream_fuel(lb, tb, 1, 100.0, 0.015) == approx(56_515.0)
    assert ox.compute_downstream_fuel(lb, tb, -1, 100.0, 0.015) == approx(35_990.0)
    assert ox.compute_downstream_fuel(lb, tb, 1, 0.0) == 0.0
    assert ox.compute_trigger_skew(tb, 0.02) == approx((2331.0 - 1481.0) / (2331.0 + 1481.0))
    assert ox.compute_trigger_skew(None) == 0.0

    stale = ox.BOOK_MAX_STALE_MS
    ls = _snap(T0_MS, [(100.0, 10.0, 0.0)])
    assert ox.parse_liq_book_snapshot(ls, now_ms=T0_MS + stale + 1, max_stale_ms=stale) is None
    ptb = ox.parse_trigger_book_snapshot(_snap(T0_MS, [(101.0, 20.0, 5.0)], mid=100.2))
    assert ptb is not None and len(ptb.levels) == 1

    ts_b = np.array([T0_MS - 1, T0_MS, T0_MS + stale + 1], dtype=np.int64)
    f_up, f_dn, skew = ox.align_books_causal(ts_b, np.array([100.0, 100.0, 100.0]), [lb], [tb])
    assert f_up.tolist() == approx([0.0, 56_515.0, 0.0])
    assert f_dn.tolist() == approx([0.0, 35_990.0, 0.0])
    assert skew[0] == 0.0 and skew[1] != 0.0 and skew[2] == 0.0

    req_live = _fs("pos_long_entry vwap_breadth_pct s2_fuel_up_usd s3_trigger_skew_2pct")
    assert req_live.issubset(ox.OXARCHIVE_ALL_STREAMS & ox.OXARCHIVE_LIVE_POLL_STREAMS)
    assert AUX_RESAMPLE_AGG["s2_fuel_up_usd"] == "last"
    assert AUX_RESAMPLE_AGG["of_limit_placed"] == "sum"

    now_ms, hits = T0_MS + 3 * HOUR_MS, []

    def _poller(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        hits.append(p)
        if "/breadth/above-vwap/current" in p:
            return _jok({"timestamp": now_ms - 60_000, "value_pct": 62.5})
        if "/positions/BAD/summary" in p:
            return httpx.Response(500, text="leaked super-secret-key")
        if "/positions/BTC/summary" in p:
            return _jok(_pos(now_ms - 60_000, 90_000.0, 91_000.0, 0.45, 0.35, quality="ok"))
        return _jok(_oi(-1, 200.0, mid_price=100.0)) if p.endswith("/current") else _jok()

    ad = _ox(_poller, key="super-secret-key")
    assert "super-secret-key" not in repr(ad)
    poll_s = _fs("vwap_breadth_pct pos_long_entry oi_one_side_usd impact_spread_bps venue_is_hip3")
    polled = ad.poll_live_aux(["BTC", "BAD", "^VIX"], poll_s, now_ms=now_ms)
    pb = polled["BTC"]
    assert "^VIX" not in polled and pb["vwap_breadth_pct"] == approx(62.5)
    assert pb["pos_long_entry"] == approx(90_000.0) and pb["oi_one_side_usd"] == approx(10_000.0)
    assert pb["impact_spread_bps"] == approx(20.0) and pb["venue_is_hip3"] == 0.0
    assert polled["BAD"]["vwap_breadth_pct"] == approx(62.5)
    assert "pos_long_entry" not in polled["BAD"]
    assert sum(1 for p in hits if "/breadth/" in p) == 1
    assert not any("/levels" in p or "/trigger-levels" in p for p in hits)

    bb_c = [_candle(T0_MS + i * MIN_MS, (100, 101, 99, 100, 5), s=True) for i in range(15)]
    bb_p = [_pos(T0_MS + MIN_MS, 99, 101, 0.4, 0.3), _pos(T0_MS + MIN_MS + 1, 888, 888, 0.9, 0.9)]
    bb_l = [_snap(T0_MS + MIN_MS, [(100.8, 0.0, 5000.0)])]
    bb_t = [_snap(T0_MS + MIN_MS, [(101.0, 10.0, 0.0)], mid=100.0)]
    v15 = {"t": T0_MS, "long_usd": 777.0, "short_usd": 333.0}
    v24 = {"t": T0_MS - HOUR_MS, "long_usd": 1200.0, "short_usd": 800.0}

    def _bb_win(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if "/candles/" in p:
            return _jok(bb_c)
        if "/positions/" in p:
            return _jok(bb_p)
        if p.endswith("/volume"):
            return _jok([v15 if req.url.params.get("interval") == "15m" else v24])
        if p.endswith("/flow"):
            return _jok([{"t": T0_MS, "limit_orders_placed": 11.0}])
        if "/levels/history" in p:
            return _jok(bb_l)
        return _jok(bb_t) if "/trigger-levels/history" in p else _jok()

    s_a = _fs("pos_long_entry liq_long_24h_usd maj_liq_long_15m_usd of_limit_placed")
    s_bb = s_a | _fs("s2_fuel_up_usd s3_trigger_skew_2pct")
    with _ox_c(_bb_win) as c_bb:
        df_bb = c_bb.fetch_enriched_window("BTC", T0_MS, T0_MS + 15 * MIN_MS, required_streams=s_bb)
    assert df_bb.height == 15 and df_bb["pos_long_entry"][:2].to_list() == approx([99.0, 888.0])
    assert df_bb["liq_long_24h_usd"][0] == approx(1200.0)
    assert all(v == 0.0 for v in df_bb["maj_liq_long_15m_usd"][:14].to_list())
    assert df_bb["maj_liq_long_15m_usd"][14] == approx(777.0)
    assert df_bb["of_limit_placed"][0] == approx(11.0)
    assert df_bb["s2_fuel_up_usd"][0] == approx(6010.0)
    assert df_bb["s3_trigger_skew_2pct"][0] == approx(1.0)


@pytest.mark.parametrize(
    ("tf_str", "kw", "expected"),
    [
        ("1h", {}, True),
        ("4h", {"required_streams": _fs("oi funding impact_spread_bps")}, True),
        ("15m", {}, False),
        ("1h", {"min_resolution": "tick"}, False),
        ("1h", {"required_streams": _fs("bid_sz")}, False),
        ("1h", {"required_streams": _fs("force_cancels")}, False),
    ],
)
def test_ox_1h_fast_path_gating_matrix(tf_str: str, kw: dict[str, Any], expected: bool) -> None:
    assert ox.can_use_1h_fast_path(tf_str, **kw) is expected


def test_ox_1h_causality_persistent_and_consolidated_cache(tmp_path: Path) -> None:
    t1 = T0_MS + HOUR_MS
    c1h_b = [_candle(T0_MS, (100, 102, 99, 101, 10)), _candle(t1, (101, 104, 100, 103, 12))]
    c1h_oi = [_oi(T0_MS, 100.0, 100.0, 99.9, 100.1), _oi(t1, 999.0, 100.0, 99.8, 100.2)]

    def _c1h(req: httpx.Request) -> httpx.Response:
        if "/candles/" in req.url.path:
            return _jok(c1h_b)
        return _jok(c1h_oi) if "/openinterest/" in req.url.path else _jok()

    with _ox_c(_c1h) as c:
        s1h = _fs("oi oi_one_side_usd impact_spread_bps")
        df = c.fetch_enriched_window_1h("BTC", T0_MS, T0_MS + 2 * HOUR_MS, required_streams=s1h)
        assert df["ts_event"].to_list() == _ns(T0_MS + HOUR_MS, T0_MS + 2 * HOUR_MS)
        _cols(df, oi=[100, 999], oi_one_side_usd=[5000, 49_950], impact_spread_bps=[20, 40])
        with pytest.raises(ValueError, match="sub-hourly"):
            c.fetch_enriched_window_1h(
                "BTC", T0_MS, T0_MS + HOUR_MS, required_streams=_fs("bid_sz")
            )

    seen: list[tuple[str, int, int]] = []
    day2_ms = T0_MS + 24 * HOUR_MS

    def _rows(s: int, e: int, kind: str) -> list[dict[str, Any]]:
        ts = range((s // HOUR_MS) * HOUR_MS, e + 1, HOUR_MS)
        if kind == "candle":
            return [_candle(t) for t in ts]
        if kind == "funding":
            return [{"timestamp": t, "funding_rate": 0.0001} for t in ts]
        return [_oi(t, 555.0) for t in ts]

    def _cache_tr(req: httpx.Request) -> httpx.Response:
        p, s, e = req.url.path, int(req.url.params["start"]), int(req.url.params["end"])
        seen.append((p, s, e))
        if "/OLD" in p and "/candles/" in p:
            cap = min(e, day2_ms - 1)
            return _jok([] if s > cap else _rows(s, cap, "candle"))
        for m, k in (("/candles/", "candle"), ("/funding/", "funding"), ("/openinterest/", "oi")):
            if m in p:
                return _jok(_rows(s, e, k))
        return _jok()

    ad = _ox(_cache_tr, cache_dir=tmp_path / "p_cache")

    def _ld(sym: str, s: str, e: str, streams: str = "") -> pl.DataFrame:
        b = ad.load_backtest(_plan(sym, streams=streams), timeframe="1h", start=s, end=e)
        assert b is not None
        return b.bars[sym]["1h"]

    _ld("OLD", "2026-08-01", "2026-08-01")
    assert _ld("OLD", "2026-08-01", "2026-08-02").height == 24
    _ld("BTC", "2026-08-01", "2026-08-01")
    _ld("BTC", "2026-08-03", "2026-08-03")
    seen.clear()
    assert _ld("BTC", "2026-08-02", "2026-08-02").height == 24 and len(seen) == 1
    seen.clear()
    assert _ld("BTC", "2026-08-01", "2026-08-03").height == 72 and seen == []

    _ld("ETH", "2026-08-01", "2026-08-01", "funding oi")
    _ld("ETH", "2026-08-01", "2026-08-02", "funding")
    seen.clear()
    eth_oi = _ld("ETH", "2026-08-02", "2026-08-02", "oi")
    assert all(v == approx(555.0) for v in eth_oi["oi"].to_list())
    assert any("/openinterest/" in p for p, _, _ in seen)
    seen.clear()
    assert _ld("ETH", "2026-08-01", "2026-08-02", "funding oi").height == 48 and seen == []

    seen.clear()
    _ld("xyz:XYZ100", "2026-08-01", "2026-08-01")
    ny_ms = int(datetime(2026, 8, 1, 0, 0, tzinfo=base.NY_TZ).astimezone(UTC).timestamp() * 1000)
    assert seen[0][1] == ny_ms and ny_ms != T0_MS

    cdir = tmp_path / "cons_1h"
    cdir.mkdir()
    _bars("t", [T0_MS, t1, T0_MS], [102.0, 103.0, 50.5], sym=["BTC", "BTC", "ETH"]).write_parquet(
        cdir / ox.CONSOLIDATED_1H_BARS_FILE
    )
    pl.DataFrame({"sym": ["BTC", "BTC"], "t": [t1, t1], "rate": [1e-4, 3e-4]}).write_parquet(
        cdir / ox.CONSOLIDATED_FUNDING_FILE
    )
    oi_r = {"sym": "BTC", "t": T0_MS, "oracle_price": 100.0, **_oi(-1, 1000, 102, 101.5, 102.5)}
    pl.DataFrame([oi_r]).write_parquet(cdir / ox.CONSOLIDATED_OI_IMPACT_FILE)

    assert ox.has_consolidated_1h_cache(cdir)
    assert ox.discover_consolidated_1h_symbols(cdir) == ["BTC", "ETH"]
    cs = _fs("funding oi impact_spread_bps premium")
    btc = ox.load_consolidated_1h_cache(cdir, symbols=["BTC"], required_streams=cs)["BTC"]
    assert btc["ts_event"].to_list() == _ns(t1, T0_MS + 2 * HOUR_MS)
    assert btc["funding"].to_list() == approx([0.0003, 0.0])
    assert (btc["oi"][0], btc["premium"][0]) == approx((1000.0, 0.02))
    ox_c = ox.OxArchive(cache_dir=cdir)
    assert (
        ox_c.load_backtest(_plan("BTC"), timeframe="1h", start="2020-01-01", end="2020-01-02")
        is None
    )


def test_ox_local_flat_collision_safety_and_bulk_warmup(tmp_path: Path) -> None:
    ts2, cache = [T0_MS + MIN_MS, T0_MS + 2 * MIN_MS], tmp_path / "local"
    (cache / "deriv").mkdir(parents=True)
    x_btc = {"bid_sz": [5.0, 6.0], "ask_sz": [7.0, 8.0], "orders_force_canceled": [2.0, 3.0]}
    _wb(cache / "bars_1m" / "BTC_20260801.parquet", ts2, [101.0, 102.0], **x_btc)
    _wb(cache / "bars_1m" / "ETH_20260801.parquet", ts2, [51.0, 52.0])

    b = ox.OxArchive(cache_dir=cache).load_backtest(
        _plan("BTC", "ETH", streams="force_cancels", min_res="tick"), timeframe="1m"
    )
    assert b is not None and len(b.ticks["BTC"]) > 0
    _cols(b.bars["BTC"]["1m"], close=[101.0, 102.0], force_cancels=[2.0, 3.0])
    _cols(b.bars["ETH"]["1m"], close=[51.0, 52.0])

    nq_dir = tmp_path / "legacy_nq"
    nq_x = {"bid_sz": [2000.0, 3000.0], "ask_sz": [4000.0, 5000.0]}
    _wb(nq_dir / "NQ_20260801.parquet", ts2, [20010.0, 20020.0], **nq_x)
    ox_nq = ox.OxArchive(legacy_nq_dir=nq_dir)
    b_xyz = ox_nq.load_backtest(_plan("xyz:XYZ100", streams="bid_sz ask_sz"), timeframe="1m")
    assert b_xyz is not None and ox_nq.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None
    _cols(b_xyz.bars["xyz:XYZ100"]["1m"], bid_sz=[2.0, 3.0])

    sub = tmp_path / "subdir_cache"
    _wb(sub / "SOL" / "bars_1m" / "20260801.parquet", ts2, [151.0, 152.0])
    ox_sub = ox.OxArchive(cache_dir=sub)
    b_sol = ox_sub.load_backtest(None, timeframe="1m", symbols=["SOL"])
    assert b_sol is not None and ox_sub.load_backtest(None, timeframe="1m", symbols=["BTC"]) is None
    _cols(b_sol.bars["SOL"]["1m"], close=[151.0, 152.0])

    flat = tmp_path / "flat_cache"
    x1 = {"open_interest": [500.0, 510.0], "orders_force_canceled": [1.0, 2.0]}
    x2 = {"open_interest": [520.0, 530.0], "orders_force_canceled": [5.0, 6.0]}
    ts_ov = [T0_MS + 2 * MIN_MS, T0_MS + 3 * MIN_MS]
    _wb(flat / "BTC_20260801.parquet", ts2, [101.0, 102.0], **x1)
    _wb(flat / "BTC_20260802.parquet", ts_ov, [103.5, 104.0], **x2)
    decoy = _bars("ts_close_ms", [T0_MS + 4 * MIN_MS], [999.0])
    d_names = "BTC_USDT_20260801.parquet .BTC_20260801.parquet BTC_99999999.parquet"
    for name in [*d_names.split(), "BTC_20260801.parquet.tmp", ".BTC_20260801.parquet.tmp"]:
        decoy.write_parquet(flat / name)

    ox_f = ox.OxArchive(cache_dir=flat)
    b_flat = ox_f.load_backtest(_plan("BTC", streams="oi force_cancels"), timeframe="1m")
    assert b_flat is not None and b_flat.bars["BTC"]["1m"].height == 3
    fdf = b_flat.bars["BTC"]["1m"]
    _cols(fdf, close=[101, 103.5, 104], oi=[500, 520, 530], force_cancels=[1, 5, 6])

    breadth_n = {"n": 0}

    def _warmup_tr(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if "/breadth/above-vwap" in p:
            breadth_n["n"] += 1
            return _jok([{"timestamp": int(req.url.params["start"]) + 60_000, "value_pct": 55.0}])
        if "/ETH" in p:
            return httpx.Response(500, text="eth down")
        if "/candles/" in p:
            return _jok([_candle(int(req.url.params["start"]), (100, 101, 99, 100.5, 5))])
        return _jok()

    ox_w = _ox(_warmup_tr, cache_dir=cache)
    s_w = _fs("vwap_breadth_pct")
    warmed = ox_w.hydrate_warmup_bulk(
        ["BTC", "ETH"], timeframe="1h", lookback_bars=2, required_streams=s_w
    )
    assert breadth_n["n"] == 1 and {"BTC", "ETH"}.issubset(warmed)


def test_ox_live_liq_ws_chunking_redaction_and_stop() -> None:
    sent, statuses, hdrs, attempt = [], [], [], {"n": 0}
    lrow = {"timestamp": T0_MS, "side": "short", "price": 100.0, "size": 5.0}
    liq_evt = json.dumps({"type": "data", "channel": "liquidations", "symbol": "BTC", "data": lrow})

    def _ws_connect(_url: str, **kw: Any) -> _FakeWs:
        hdrs.append(dict(kw.get("additional_headers") or {}))
        attempt["n"] += 1
        if attempt["n"] == 1:
            return _FakeWs([liq_evt, RuntimeError("ws boom oxa-secret-token")], sent)
        return _FakeWs([json.dumps({"type": "subscribed", "channel": "liquidations"})], sent)

    ad = ox.OxArchive(api_key="oxa-secret-token", max_symbols_per_ws=2, ws_connect=_ws_connect)
    stream = ad.build_liquidation_stream(
        ["BTC", "ETH", "SOL"], on_status=lambda c, e: statuses.append((c, e))
    )
    assert stream.chunks == (("BTC", "ETH"), ("SOL",)) and "oxa-secret-token" not in repr(stream)

    with stream:
        assert _wait_until(
            lambda: {"disconnected", "subscribed"} <= {e.get("type") for _, e in statuses}
        )
        ticks = stream.drain()

    assert ticks == [base.LiquidationTick(T0_MS, "BTC", base.LiquidationSide.SHORT, 500.0)]
    assert all(h.get("Authorization") == "Bearer oxa-secret-token" for h in hdrs)
    disc = [e["error"] for _, e in statuses if e.get("type") == "disconnected"]
    assert disc and all("oxa-secret-token" not in err and "<redacted>" in err for err in disc)

    gate, started = threading.Event(), threading.Event()

    def _blocking(_url: str, **_kw: Any) -> Any:
        started.set()
        gate.wait(timeout=5.0)
        raise TimeoutError

    stuck = ox.OxArchiveLiveLiquidationStream(
        ["BTC"], api_key="k", ws_connect=_blocking, reconnect_initial_secs=0.05
    )
    stuck.start()
    assert started.wait(timeout=1.0)
    stuck.stop(timeout=0.02)
    assert stuck.is_running
    gate.set()
    stuck.stop(timeout=1.0)
    assert not stuck.is_running


# --- 5. TradFi Data-Only Reference Adapters ---


@pytest.mark.parametrize(("symbol", "expected"), [("^VIX", True), ("NQ=F", True), ("BTC", False)])
def test_tradfi_reference_symbol_classification(symbol: str, expected: bool) -> None:
    assert base.is_tradfi_reference_symbol(symbol) is expected


def test_parquet_tradfi_dst_aliases_and_errors(tmp_path: Path) -> None:
    vix = _bars("date", ["2026-01-15", "2026-07-15"], [18.5, 14.5], v=[0.0, 0.0])
    vix.write_parquet(tmp_path / "vix_1d.parquet")
    nq_t = datetime(2026, 7, 15, 9, 30, tzinfo=base.NY_TZ)
    nq = pl.DataFrame(
        [(nq_t, 20_000.0, 20_100.0, 19_950.0, 20_050.0)],
        schema=["ts_ny", "open", "high", "low", "close"],
        orient="row",
    )
    nq.write_parquet(tmp_path / "nqf_1h.parquet")

    ad = tf.TradFi(tmp_path)
    assert isinstance(ad, tf.ParquetTradFi) and not ad.capabilities().tradeable
    assert ad.can_provide_symbol("^VIX") and ad.can_provide_symbol("NQ=F")
    assert not ad.can_provide_symbol("UNKNOWN")

    p_ref = _plan(reference_symbols=("^VIX", "NQ=F"), timeframes=("1h",))
    b = ad.load_backtest(p_ref, timeframe="1h")
    assert b is not None and b.tradeable_symbols == frozenset()
    assert b.reference_symbols == _fs("^VIX NQ=F")
    vix_exp = _ns(_utc_ms(2026, 1, 15, 21, 0), _utc_ms(2026, 7, 15, 20, 0))
    assert b.bars["^VIX"]["1d"]["ts_event"].to_list() == vix_exp
    assert b.bars["NQ=F"]["1h"]["ts_event"].to_list() == _ns(_utc_ms(2026, 7, 15, 14, 30))

    with pytest.raises(TypeError, match="directory path or symbol mapping"):
        tf.ParquetTradFi(cast("Any", 123))
    bad_pt = tf.ParquetTradFi({"^VIX": pl.DataFrame({"close": [10.0]})})
    with pytest.raises(ValueError, match="missing timestamp column"):
        bad_pt.load_backtest(None, timeframe="1d", symbols=["^VIX"])


def test_yahoo_tradfi_retry_cache_isolation_and_factory(tmp_path: Path) -> None:
    calls, flaky = {"n": 0}, {"done": False}
    day_ts = int(datetime(2026, 7, 15, 14, 0, tzinfo=UTC).timestamp())
    quote = {"open": [15.0], "high": [16.0], "low": [14.5], "close": [15.5], "volume": [1000.0]}
    ok_chart = {"chart": {"result": [{"timestamp": [day_ts], "indicators": {"quote": [quote]}}]}}

    def _yh_tr(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        sym = req.url.path.rsplit("/", 1)[-1]
        if sym in ("^BAD", "%5EBAD"):
            return httpx.Response(500, text="yahoo error")
        if sym in ("^EMPTY", "%5EEMPTY"):
            return httpx.Response(200, json={"chart": {"result": []}})
        if not flaky["done"]:
            flaky["done"] = True
            return httpx.Response(503, text="retry")
        return httpx.Response(200, json=ok_chart)

    y_kw: dict[str, Any] = {"cache_dir": tmp_path / "yh_cache", "interval": "1d", "retries": 2}
    with tf.YahooTradFi(
        ["^VIX", "^BAD", "^EMPTY"], **y_kw, transport=_MT(_yh_tr), sleeper=_noop
    ) as yh:
        assert not yh.capabilities().tradeable and yh.capabilities().supports_live
        df1 = yh.fetch_symbol("^VIX", "2026-07-10", "2026-07-20")
        assert df1.height == 1 and df1["close"][0] == approx(15.5) and calls["n"] == 2
        assert df1["ts_event"][0] == _utc_ms(2026, 7, 15, 20, 0) * NS_PER_MS

        calls["n"] = 0
        assert yh.fetch_symbol("^VIX", "2026-07-10", "2026-07-20").height == 1 and calls["n"] == 0
        assert yh.fetch_symbol("^EMPTY", "2026-07-10", "2026-07-20").is_empty()

        latest = yh.fetch_latest()
        assert "^VIX" in latest and latest["^VIX"]["close"] == approx(15.5) and "^BAD" not in latest

    assert isinstance(tf.TradFi(symbols=["^VIX"]), tf.YahooTradFi)
    with pytest.raises(ValueError, match="requires either"):
        tf.TradFi()
    with pytest.raises(ValueError, match="at least one symbol"):
        tf.YahooTradFi([])
