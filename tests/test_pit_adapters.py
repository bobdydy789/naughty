"""Deterministic unit tests for Wave 1 Slice B historical PIT symbol discovery & adapters.

Covers:
- Paginated S3 ``CommonPrefixes`` XML discovery (delisted-inclusive), local ``catalog_symbols.json``
  cache hit/TTL/refresh, offline kline directory fallback, and non-overlapping ``[start, end]``
  symbol skipping in ``Binance.load_backtest``.
- ``Binance`` ``quote_vol`` capabilities, CSV parsing, causal resampling, and backward compatibility
  with legacy 6-column cached Parquet files.
- ``OxArchive.discover_symbols()`` and ``OxArchive.load_backtest()`` over consolidated
  ``hl_1h_all.parquet`` + per-symbol cached Parquets (including delisted coins with 0 bars in later
  windows and legacy ``xyz:XYZ100`` fallback preservation).
- ``discover_hl_universe(include_delisted=True)`` and ``Hyperliquid.discover_universe(...)`` vs
  default ``include_delisted=False``.
"""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import polars as pl
import pytest

import naughty as nt
from naughty.adapters import _http as http_mod
from naughty.adapters import base
from naughty.adapters import binance as bn
from naughty.adapters import hyperliquid as hl
from naughty.adapters import oxarchive as ox
from naughty.adapters.binance.adapter import CATALOG_SYMBOLS_FILE, CATALOG_SYMBOLS_TTL_SECS
from naughty.adapters.binance.parsers import parse_s3_common_prefixes_xml
from naughty.adapters.oxarchive import adapter as ox_adapter_mod
from naughty.adapters.oxarchive.cache import write_symbol_bar_cache

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

MIN_MS = 60_000
HOUR_MS = 3_600_000
NS_PER_MS = 1_000_000


def _noop_sleep(_seconds: float) -> None:
    return


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


def _zip_bytes(filename: str, content: str | bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, content.encode("utf-8") if isinstance(content, str) else content)
    return buf.getvalue()


def _s3_common_prefixes_xml(
    prefixes: Sequence[str],
    *,
    truncated: bool = False,
    next_marker: str | None = None,
) -> str:
    marker_xml = f"<NextMarker>{next_marker}</NextMarker>" if next_marker is not None else ""
    body = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"
        f"{marker_xml}{body}"
        "</ListBucketResult>"
    )


def _s3_contents_xml(keys: Sequence[str]) -> str:
    body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{body}"
        "</ListBucketResult>"
    )


def _kline_csv(
    start_ms: int,
    count: int,
    *,
    step_ms: int = MIN_MS,
    start_price: float = 100.0,
    quote_vol_base: float = 1_500.0,
    header_quote_col: str = "quote_asset_volume",
    include_header: bool = True,
    microseconds: bool = False,
) -> bytes:
    header = (
        f"open_time,open,high,low,close,volume,close_time,{header_quote_col},"
        "count,taker_buy_volume,taker_buy_quote_volume,ignore"
    )
    rows = [header] if include_header else []
    scale = 1_000 if microseconds else 1
    for idx in range(count):
        open_ts = (start_ms + idx * step_ms) * scale
        close_ts = (start_ms + (idx + 1) * step_ms - 1) * scale
        px = start_price + idx
        qv = quote_vol_base + 100.0 * idx
        rows.append(
            f"{open_ts},{px:.2f},{px + 1.0:.2f},{px - 0.5:.2f},{px + 0.5:.2f},"
            f"10.0,{close_ts},{qv:.2f},5,5.0,{qv * 0.5:.2f},0"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Binance S3 CommonPrefixes Discovery, JSON Cache, Offline Fallback & PIT Backtest
# ---------------------------------------------------------------------------


def test_parse_s3_common_prefixes_xml_delisted_and_validation() -> None:
    prefix = "data/futures/um/monthly/klines/"
    xml = _s3_common_prefixes_xml(
        [
            f"{prefix}LUNAUSDT/",
            f"{prefix}BTCUSDT/",
            f"{prefix}1000SHIBUSDT/",
            f"{prefix}FTTUSDT/",
            f"{prefix}BTCUSD_PERP/",
            f"{prefix}.hidden/",
            f"{prefix}bad..sym/",
            f"{prefix}NESTED/SUB/",
            "data/spot/monthly/klines/XRPUSDT/",
        ]
    )
    assert parse_s3_common_prefixes_xml(xml, prefix) == [
        "1000SHIBUSDT",
        "BTCUSDT",
        "BTCUSD_PERP",
        "FTTUSDT",
        "LUNAUSDT",
    ]
    with pytest.raises(base.AdapterError, match="Malformed"):
        parse_s3_common_prefixes_xml("<ListBucketResult><broken", prefix)


def test_binance_discover_symbols_paginated_cache_ttl_and_offline_fallback(
    tmp_path: Path,
) -> None:
    um_monthly = "data/futures/um/monthly/klines/"
    um_daily = "data/futures/um/daily/klines/"
    seen_params: list[dict[str, str]] = []
    fail_http = False

    def _s3_handler(req: httpx.Request) -> httpx.Response:
        params = dict(req.url.params)
        seen_params.append(params)
        if fail_http:
            return httpx.Response(503, text="s3 unavailable")
        prefix = params.get("prefix", "")
        assert params.get("delimiter") == "/"
        if prefix == um_monthly:
            marker = params.get("marker")
            if marker is None:
                return httpx.Response(
                    200,
                    text=_s3_common_prefixes_xml(
                        [f"{um_monthly}BTCUSDT/", f"{um_monthly}FTTUSDT/"],
                        truncated=True,
                        next_marker=f"{um_monthly}FTTUSDT/",
                    ),
                )
            assert marker == f"{um_monthly}FTTUSDT/"
            return httpx.Response(
                200,
                text=_s3_common_prefixes_xml(
                    [f"{um_monthly}ETHUSDT/", f"{um_monthly}LUNAUSDT/"],
                    truncated=False,
                ),
            )
        if prefix == um_daily:
            return httpx.Response(
                200,
                text=_s3_common_prefixes_xml([f"{um_daily}BTCUSDT/", f"{um_daily}NEWUSDT/"]),
            )
        return httpx.Response(404)

    cache_dir = tmp_path / "bn_catalog_cache"
    transport = httpx.MockTransport(_s3_handler)

    # Explicit allowlist bypasses HTTP completely
    with bn.Binance(
        symbols=["ETHUSDT", "BTCUSDT"],
        cache_dir=cache_dir,
        transport=transport,
        sleeper=_noop_sleep,
    ) as explicit_bn:
        assert explicit_bn.discover_symbols() == ("BTCUSDT", "ETHUSDT")
        assert seen_params == []

    # Paginated S3 discovery writes atomic catalog_symbols.json; second call is a 0-HTTP cache hit
    with bn.Binance(
        market="usdm",
        cache_dir=cache_dir,
        transport=transport,
        retries=1,
        sleeper=_noop_sleep,
    ) as adapter:
        syms = adapter.discover_symbols()
        assert syms == ("BTCUSDT", "ETHUSDT", "FTTUSDT", "LUNAUSDT")
        assert len(seen_params) == 2
        catalog_path = cache_dir / CATALOG_SYMBOLS_FILE
        assert catalog_path.is_file()

        seen_params.clear()
        assert adapter.discover_symbols() == ("BTCUSDT", "ETHUSDT", "FTTUSDT", "LUNAUSDT")
        assert seen_params == []

        # refresh=True bypasses local JSON cache
        assert adapter.discover_symbols(refresh=True) == (
            "BTCUSDT",
            "ETHUSDT",
            "FTTUSDT",
            "LUNAUSDT",
        )
        assert len(seen_params) == 2

        # Expired TTL re-fetches when online; falls back to stale JSON when offline
        stale_payload = json.loads(catalog_path.read_text("utf-8"))
        stale_payload["updated_at"] = time.time() - CATALOG_SYMBOLS_TTL_SECS - 10.0
        http_mod.atomic_write_json(catalog_path, stale_payload)
        fail_http = True
        seen_params.clear()
        assert adapter.discover_symbols() == ("BTCUSDT", "ETHUSDT", "FTTUSDT", "LUNAUSDT")
        assert len(seen_params) == 1

    # include_daily=True invalidates monthly-only catalog_symbols.json and unions daily symbols
    fail_http = False
    seen_params.clear()
    with bn.Binance(
        market="usdm",
        include_daily=True,
        cache_dir=cache_dir,
        transport=transport,
        retries=1,
        sleeper=_noop_sleep,
    ) as daily_adapter:
        assert daily_adapter.discover_symbols() == (
            "BTCUSDT",
            "ETHUSDT",
            "FTTUSDT",
            "LUNAUSDT",
            "NEWUSDT",
        )
        assert len(seen_params) == 3

    # Pure offline fallback with NO catalog_symbols.json discovers local cached kline dirs/files
    offline_dir = tmp_path / "bn_offline"
    (offline_dir / "klines" / "LUNAUSDT").mkdir(parents=True)
    (offline_dir / "monthly" / "klines" / "FTTUSDT").mkdir(parents=True)
    pl.DataFrame({"ts_event": [1]}).write_parquet(offline_dir / "klines" / "BTCUSDT_1h.parquet")
    pl.DataFrame({"ts_event": [1]}).write_parquet(offline_dir / "klines" / "BTCUSD_PERP_1d.parquet")
    (offline_dir / "funding").mkdir(parents=True)
    pl.DataFrame({"ts_event": [1]}).write_parquet(
        offline_dir / "funding" / "IGNORED_funding.parquet"
    )

    fail_http = True
    with bn.Binance(
        market="usdm",
        cache_dir=offline_dir,
        transport=transport,
        retries=1,
        sleeper=_noop_sleep,
    ) as offline_adapter:
        assert offline_adapter.discover_symbols() == (
            "BTCUSDT",
            "BTCUSD_PERP",
            "FTTUSDT",
            "LUNAUSDT",
        )


def test_binance_load_backtest_pit_discovery_exclusions_and_non_overlapping_skip(
    tmp_path: Path,
) -> None:
    um_root = "data/futures/um"
    monthly_klines = f"{um_root}/monthly/klines/"
    may_2022_ms = _utc_ms(2022, 5, 1)
    jan_2026_ms = _utc_ms(2026, 1, 1)

    btc_2026_key = f"{um_root}/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-01.zip"
    eth_2026_key = f"{um_root}/monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2026-01.zip"
    luna_2022_key = f"{um_root}/monthly/klines/LUNAUSDT/1h/LUNAUSDT-1h-2022-05.zip"
    ftt_2026_key = f"{um_root}/monthly/klines/FTTUSDT/1h/FTTUSDT-1h-2026-01.zip"

    blobs: dict[str, bytes] = {
        btc_2026_key: _zip_bytes("btc.csv", _kline_csv(jan_2026_ms, 4, step_ms=HOUR_MS)),
        eth_2026_key: _zip_bytes("eth.csv", _kline_csv(jan_2026_ms, 4, step_ms=HOUR_MS)),
        luna_2022_key: _zip_bytes("luna.csv", _kline_csv(may_2022_ms, 4, step_ms=HOUR_MS)),
        ftt_2026_key: _zip_bytes("ftt.csv", _kline_csv(jan_2026_ms, 4, step_ms=HOUR_MS)),
    }
    by_prefix: dict[str, list[str]] = {}
    for key in blobs:
        by_prefix.setdefault(f"{key.rsplit('/', 1)[0]}/", []).append(key)

    downloaded_keys: list[str] = []
    listed_prefixes: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        params = dict(req.url.params)
        if params.get("delimiter") == "/" and params.get("prefix") == monthly_klines:
            return httpx.Response(
                200,
                text=_s3_common_prefixes_xml(
                    [
                        f"{monthly_klines}BTCUSDT/",
                        f"{monthly_klines}ETHUSDT/",
                        f"{monthly_klines}FTTUSDT/",
                        f"{monthly_klines}LUNAUSDT/",
                    ]
                ),
            )
        if params.get("list-type") == "2":
            p = params["prefix"]
            listed_prefixes.append(p)
            keys = by_prefix.get(p)
            return httpx.Response(200, text=_s3_contents_xml(keys)) if keys else httpx.Response(404)
        key = req.url.path.lstrip("/")
        downloaded_keys.append(key)
        return httpx.Response(200, content=blobs[key]) if key in blobs else httpx.Response(404)

    with bn.Binance(
        market="usdm",
        cache_dir=tmp_path / "pit_bn",
        transport=httpx.MockTransport(_handler),
        sleeper=_noop_sleep,
    ) as adapter:
        # Non-CS single-symbol unresolved plan still returns None without triggering S3 scan
        single_plan = SimpleNamespace(traded_symbols=(), universe_where_slot=None, slots=())
        assert adapter.load_backtest(single_plan, timeframe="1h") is None
        assert listed_prefixes == []
        assert downloaded_keys == []

        # CS / universe plan discovers all 4 symbols, excludes FTTUSDT, and skips LUNAUSDT in 2026
        cs_plan = SimpleNamespace(
            traded_symbols=(),
            universe_where_slot=0,
            universe_spec=SimpleNamespace(where=True, exclude=("FTTUSDT",)),
            slots=(SimpleNamespace(is_cs=True),),
        )
        bundle_2026 = adapter.load_backtest(
            cs_plan, timeframe="1h", start="2026-01-01", end="2026-01-02"
        )
        assert bundle_2026 is not None
        assert set(bundle_2026.bars) == {"BTCUSDT", "ETHUSDT"}
        assert bundle_2026.tradeable_symbols == frozenset({"BTCUSDT", "ETHUSDT"})
        # LUNAUSDT 2022 zip and LUNAUSDT fundingRate listing were never downloaded/fetched
        assert luna_2022_key not in downloaded_keys
        assert ftt_2026_key not in downloaded_keys
        assert not any("fundingRate/LUNAUSDT" in p for p in listed_prefixes)

        # Querying May 2022 includes delisted LUNAUSDT and skips 2026-only BTCUSDT/ETHUSDT
        bundle_2022 = adapter.load_backtest(
            cs_plan, timeframe="1h", start="2022-05-01", end="2022-05-02"
        )
        assert bundle_2022 is not None
        assert set(bundle_2022.bars) == {"LUNAUSDT"}
        assert bundle_2022.bars["LUNAUSDT"]["1h"].height == 4


# ---------------------------------------------------------------------------
# 2. Binance quote_vol Parsing, Resampling & Legacy Parquet Cache Compatibility
# ---------------------------------------------------------------------------


def test_binance_quote_vol_capabilities_parsing_resampling_and_legacy_cache(
    tmp_path: Path,
) -> None:
    for mkt in ("usdm", "coinm", "spot"):
        caps = bn.Binance(market=mkt, cache_dir=tmp_path / mkt).capabilities()
        assert "quote_vol" in caps.provides_streams
        if mkt == "spot":
            assert "funding" not in caps.provides_streams
        else:
            assert {"funding", "funding_settlement"}.issubset(caps.provides_streams)

    t0_ms = _utc_ms(2026, 1, 1)
    # Headered (quote_asset_volume), headered (quote_volume), and headerless microseconds
    df_qav = bn.parse_binance_klines_csv(
        _kline_csv(t0_ms, 5, header_quote_col="quote_asset_volume", quote_vol_base=1_000.0),
        timeframe="1m",
    )
    df_qv = bn.parse_binance_klines_csv(
        _kline_csv(t0_ms, 5, header_quote_col="quote_volume", quote_vol_base=1_000.0),
        timeframe="1m",
    )
    df_headless = bn.parse_binance_klines_csv(
        _kline_csv(t0_ms, 5, include_header=False, microseconds=True, quote_vol_base=1_000.0),
        timeframe="1m",
    )
    expected_qv = [1_000.0, 1_100.0, 1_200.0, 1_300.0, 1_400.0]
    assert df_qav["quote_vol"].to_list() == pytest.approx(expected_qv)
    assert df_qv["quote_vol"].to_list() == pytest.approx(expected_qv)
    assert df_headless["quote_vol"].to_list() == pytest.approx(expected_qv)

    # Minimal 6-column CSV without quote_vol column degrades gracefully to NaN
    csv_6col = f"{t0_ms},100.0,101.0,99.0,100.5,12.0\n".encode()
    df_6col = bn.parse_binance_klines_csv(csv_6col, timeframe="1m")
    assert df_6col.height == 1
    assert "quote_vol" in df_6col.columns
    assert math.isnan(df_6col["quote_vol"][0])

    # Resampling 1m -> 5m sums quote_vol causally
    df_5m = bn.resample_binance_bars(df_qav, source_timeframe="1m", target_timeframe="5m")
    assert df_5m.height == 1
    assert df_5m["quote_vol"][0] == pytest.approx(sum(expected_qv))
    assert df_5m["volume"][0] == pytest.approx(50.0)

    # Backward compatibility with pre-existing 6-column cached Parquet lacking quote_vol
    cache_dir = tmp_path / "legacy_pq_cache"
    klines_dir = cache_dir / "klines"
    klines_dir.mkdir(parents=True)

    legacy_jan_df = df_qav.drop("quote_vol")
    assert "quote_vol" not in legacy_jan_df.columns
    pq_path = klines_dir / "BTCUSDT_1m.parquet"
    meta_path = klines_dir / "BTCUSDT_1m.meta.json"
    legacy_jan_df.write_parquet(pq_path)
    http_mod.atomic_write_json(
        meta_path,
        {
            "version": 1,
            "symbol": "BTCUSDT",
            "market": "spot",
            "timeframe": "1m",
            "archives": ["data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"],
            "covered_ranges": [{"start": "2026-01-01", "end": "2026-01-31", "daily": False}],
        },
    )

    feb_ms = _utc_ms(2026, 2, 1)
    spot_jan_key = "data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"
    spot_feb_key = "data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip"
    spot_blobs = {
        spot_jan_key: _zip_bytes("jan.csv", _kline_csv(t0_ms, 5, quote_vol_base=1_000.0)),
        spot_feb_key: _zip_bytes("feb.csv", _kline_csv(feb_ms, 5, quote_vol_base=2_000.0)),
    }
    requests_seen: list[str] = []

    def _spot_handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append(str(req.url))
        if req.url.params.get("list-type") == "2":
            return httpx.Response(200, text=_s3_contents_xml([spot_jan_key, spot_feb_key]))
        key = req.url.path.lstrip("/")
        return (
            httpx.Response(200, content=spot_blobs[key])
            if key in spot_blobs
            else httpx.Response(404)
        )

    with bn.Binance(
        market="spot",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(_spot_handler),
        sleeper=_noop_sleep,
    ) as spot_adapter:
        # 1. Pure cache hit on legacy 6-col Parquet (1m and resampled 5m) -> 0 HTTP requests
        jan_1m = spot_adapter.load_bars(
            "BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-01-31"
        ).bars["BTCUSDT"]["1m"]
        assert requests_seen == []
        assert "quote_vol" in jan_1m.columns
        assert all(math.isnan(v) for v in jan_1m["quote_vol"].to_list())

        jan_5m = spot_adapter.load_bars(
            "BTCUSDT", timeframe="5m", start="2026-01-01", end="2026-01-31"
        ).bars["BTCUSDT"]["5m"]
        assert requests_seen == []
        assert jan_5m.height == 1
        assert math.isnan(jan_5m["quote_vol"][0])

        # 2. Incremental cache append (legacy 6-col Jan + fresh 7-col Feb) concatenates cleanly
        merged_1m = spot_adapter.load_bars(
            "BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-02-28"
        ).bars["BTCUSDT"]["1m"]
        assert merged_1m.height == 10
        assert all(math.isnan(v) for v in merged_1m["quote_vol"][:5].to_list())
        assert merged_1m["quote_vol"][5:].to_list() == pytest.approx(
            [2_000.0, 2_100.0, 2_200.0, 2_300.0, 2_400.0]
        )

        # 3. refresh=True upgrades all cached rows to finite quote_vol
        refreshed_1m = spot_adapter.load_bars(
            "BTCUSDT", timeframe="1m", start="2026-01-01", end="2026-02-28", refresh=True
        ).bars["BTCUSDT"]["1m"]
        assert refreshed_1m.height == 10
        assert refreshed_1m["quote_vol"][:5].to_list() == pytest.approx(expected_qv)


# ---------------------------------------------------------------------------
# 3. OxArchive Historical Delisted-Inclusive Discovery & Load Backtest
# ---------------------------------------------------------------------------


def _make_1h_frame(start_ms: int, count: int, base_px: float) -> pl.DataFrame:
    ts_ns = [(start_ms + (i + 1) * HOUR_MS) * NS_PER_MS for i in range(count)]
    closes = [base_px + i for i in range(count)]
    return pl.DataFrame(
        {
            "ts_event": ts_ns,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [100.0] * count,
        }
    )


def test_oxarchive_discover_symbols_consolidated_per_symbol_delisted_and_fallback(
    tmp_path: Path,
) -> None:
    # 1. Explicit allowlist filters TradFi refs and returns sorted tuple
    explicit = ox.OxArchive(symbols=["SOL", "BTC", "^VIX"])
    assert explicit.discover_symbols() == ("BTC", "SOL")

    # 2. Consolidated hl_1h_all.parquet + per-symbol caches (including delisted LUNA & FTT)
    cache_dir = tmp_path / "ox_pit_cache"
    cache_dir.mkdir(parents=True)

    may_2022_ms = _utc_ms(2022, 5, 1)
    nov_2022_ms = _utc_ms(2022, 11, 1)
    aug_2026_ms = _utc_ms(2026, 8, 1)

    # Consolidated 1h archive: BTC & ETH in 2026-08, delisted LUNA only in 2022-05
    cons_rows: list[dict[str, Any]] = [
        {
            "sym": sym,
            "t": t0 + hr * HOUR_MS,
            "open": px,
            "high": px + 10.0,
            "low": px - 10.0,
            "close": px + 5.0,
            "volume": 50.0,
        }
        for sym, t0, px in (
            ("BTC", aug_2026_ms, 90_000.0),
            ("ETH", aug_2026_ms, 3_000.0),
            ("LUNA", may_2022_ms, 80.0),
        )
        for hr in range(4)
    ]
    pl.DataFrame(cons_rows).write_parquet(cache_dir / ox.CONSOLIDATED_1H_BARS_FILE)

    # Per-symbol persistent 1h cache: delisted FTT in 2022-11 + active SOL in 2026-08
    write_symbol_bar_cache(cache_dir, "FTT", _make_1h_frame(nov_2022_ms, 24, 22.0), interval="1h")
    write_symbol_bar_cache(cache_dir, "SOL", _make_1h_frame(aug_2026_ms, 24, 150.0), interval="1h")

    # Per-symbol subdir layout: AVAX
    avax_dir = cache_dir / "AVAX" / "bars_1m"
    avax_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "ts_close_ms": [aug_2026_ms + MIN_MS, aug_2026_ms + 2 * MIN_MS],
            "open": [30.0, 30.1],
            "high": [30.5, 30.6],
            "low": [29.8, 29.9],
            "close": [30.2, 30.3],
            "volume": [10.0, 12.0],
        }
    ).write_parquet(avax_dir / "20260801.parquet")

    adapter = ox.OxArchive(cache_dir=cache_dir)
    assert adapter.discover_symbols() == ("AVAX", "BTC", "ETH", "FTT", "LUNA", "SOL")

    # Offline load_backtest in 2026-08 skips delisted LUNA/FTT (0 bars in window) + excluded AVAX
    plan_2026 = SimpleNamespace(
        traded_symbols=(),
        required_streams=frozenset(),
        min_resolution="bar",
        universe_spec=SimpleNamespace(exclude=("AVAX",)),
    )
    bundle_2026 = adapter.load_backtest(
        plan_2026, timeframe="1h", start="2026-08-01", end="2026-08-01"
    )
    assert bundle_2026 is not None
    assert set(bundle_2026.bars) == {"BTC", "ETH", "SOL"}
    assert "LUNA" not in bundle_2026.bars
    assert "FTT" not in bundle_2026.bars
    assert "AVAX" not in bundle_2026.bars

    # Offline load_backtest in 2022-05 loads delisted LUNA and skips not-yet-listed 2026 coins
    bundle_2022 = adapter.load_backtest(
        plan_2026, timeframe="1h", start="2022-05-01", end="2022-05-01"
    )
    assert bundle_2022 is not None
    assert set(bundle_2022.bars) == {"LUNA"}
    assert bundle_2022.bars["LUNA"]["1h"].height == 4

    # Legacy xyz:XYZ100 fallback preserved ONLY when neither explicit symbols nor cache exists
    requested_paths: list[str] = []

    def _legacy_handler(req: httpx.Request) -> httpx.Response:
        requested_paths.append(req.url.path)
        if "/candles/" in req.url.path:
            start_ms = int(req.url.params["start"])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "timestamp": start_ms,
                            "open": 20_000.0,
                            "high": 20_010.0,
                            "low": 19_990.0,
                            "close": 20_005.0,
                            "volume": 5.0,
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"data": []})

    empty_ox = ox.OxArchive(
        api_key="test-key",
        cache_dir=tmp_path / "empty_ox_cache",
        transport=httpx.MockTransport(_legacy_handler),
        retries=1,
        sleeper=_noop_sleep,
    )
    assert empty_ox.discover_symbols() == ()
    legacy_bundle = empty_ox.load_backtest(
        SimpleNamespace(traded_symbols=(), required_streams=frozenset(), min_resolution="bar"),
        timeframe="1h",
        start="2026-08-01",
        end="2026-08-01",
    )
    assert legacy_bundle is not None
    assert set(legacy_bundle.bars) == {"xyz:XYZ100"}
    assert any("XYZ100" in p for p in requested_paths)


# ---------------------------------------------------------------------------
# 4. Hyperliquid discover_hl_universe & Hyperliquid.discover_universe(include_delisted=...)
# ---------------------------------------------------------------------------


def _hl_mock_transport() -> Callable[[httpx.Request], httpx.Response]:
    core_meta = [
        {"name": "BTC"},
        {"name": "ETH", "isDelisted": False},
        {"name": "LUNA", "isDelisted": True},
        {"name": "FTT", "isDelisted": True},
    ]
    core_ctxs = [
        {"dayNtlVlm": "500000000"},
        {"dayNtlVlm": "250000000"},
        {"dayNtlVlm": "0"},
        {"dayNtlVlm": "100000"},
    ]
    hip3_meta = [
        {"name": "xyz:XYZ100"},
        {"name": "xyz:DEAD100", "isDelisted": True},
    ]
    hip3_ctxs = [
        {"dayNtlVlm": "50000000"},
        {"dayNtlVlm": "0"},
    ]

    def _handler(req: httpx.Request) -> httpx.Response:
        body: Mapping[str, Any] = json.loads(req.content)
        assert body.get("type") == "metaAndAssetCtxs"
        if body.get("dex") == "xyz":
            return httpx.Response(200, json=[{"universe": hip3_meta}, hip3_ctxs])
        return httpx.Response(200, json=[{"universe": core_meta}, core_ctxs])

    return _handler


def test_discover_hl_universe_include_delisted_true_vs_false() -> None:
    transport = httpx.MockTransport(_hl_mock_transport())

    # Default include_delisted=False preserves exact live behavior
    assert hl.discover_hl_universe(transport=transport, sleeper=_noop_sleep) == ["BTC", "ETH"]
    assert hl.discover_hl_universe(include_hip3=True, transport=transport, sleeper=_noop_sleep) == [
        "BTC",
        "ETH",
        "xyz:XYZ100",
    ]

    # include_delisted=True retains delisted coins sorted by (-dayNtlVlm, coin)
    assert hl.discover_hl_universe(
        include_delisted=True, transport=transport, sleeper=_noop_sleep
    ) == ["BTC", "ETH", "FTT", "LUNA"]
    assert hl.discover_hl_universe(
        include_hip3=True,
        include_delisted=True,
        exclude=("FTT",),
        transport=transport,
        sleeper=_noop_sleep,
    ) == ["BTC", "ETH", "xyz:XYZ100", "LUNA", "xyz:DEAD100"]

    # Hyperliquid.discover_universe forwards include_delisted and respects symbols allowlist
    with hl.Hyperliquid(hip3=True, transport=transport, sleeper=_noop_sleep) as adapter:
        assert adapter.discover_universe() == ["BTC", "ETH", "xyz:XYZ100"]
        assert adapter.discover_universe(include_delisted=True) == [
            "BTC",
            "ETH",
            "xyz:XYZ100",
            "FTT",
            "LUNA",
            "xyz:DEAD100",
        ]
        assert adapter.discover_universe(include_delisted=True, top_n=4) == [
            "BTC",
            "ETH",
            "xyz:XYZ100",
            "FTT",
        ]

    with hl.Hyperliquid(
        hip3=False, symbols=["BTC", "LUNA"], transport=transport, sleeper=_noop_sleep
    ) as filtered_adapter:
        assert filtered_adapter.discover_universe(include_delisted=False) == ["BTC"]
        assert filtered_adapter.discover_universe(include_delisted=True) == ["BTC", "LUNA"]


def test_oxarchive_excluded_reference_symbol_single_pass_and_explicit_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "ox_ref_single_pass"
    cache_dir.mkdir(parents=True)
    aug_2026_ms = _utc_ms(2026, 8, 1)

    cons_rows: list[dict[str, Any]] = [
        {
            "sym": sym,
            "t": datetime.fromtimestamp((aug_2026_ms + hr * HOUR_MS) / 1000.0, tz=UTC),
            "close": base_px + hr * slope,
            "qv": 250_000.0 + hr * 1_000.0,
        }
        for sym, base_px, slope in (
            ("AVAX", 30.0, 0.2),
            ("BTC", 90_000.0, 50.0),
            ("ETH", 3_000.0, 15.0),
            ("SOL", 150.0, -1.0),
        )
        for hr in range(48)
    ]
    pl.DataFrame(cons_rows).write_parquet(cache_dir / ox.CONSOLIDATED_1H_BARS_FILE)

    cons_calls = 0
    orig_load_cons = ox_adapter_mod.load_consolidated_1h_cache

    def _spy_load_cons(*args: Any, **kwargs: Any) -> dict[str, pl.DataFrame]:
        nonlocal cons_calls
        cons_calls += 1
        return orig_load_cons(*args, **kwargs)

    monkeypatch.setattr(ox_adapter_mod, "load_consolidated_1h_cache", _spy_load_cons)

    adapter = ox.OxArchive(cache_dir=cache_dir)
    load_bt_calls = 0
    orig_load_bt = adapter.load_backtest

    def _spy_load_bt(*args: Any, **kwargs: Any) -> Any:
        nonlocal load_bt_calls
        load_bt_calls += 1
        return orig_load_bt(*args, **kwargs)

    monkeypatch.setattr(adapter, "load_backtest", _spy_load_bt)

    btc_ret = nt.close["BTC"] / nt.close["BTC"].lag(1) - 1.0
    rel_ret = (nt.close / nt.close.lag(1) - 1.0) - btc_ret
    strat = (
        nt.Strategy("pit_excl_btc_ref")
        .use(adapter)
        .universe(nt.Universe(where=nt.stream("quote_vol") > 0.0, exclude=("BTC", "AVAX")))
        .weights(rel_ret.cs.long_short(top=1, bottom=1, gross=1.0), every="4h")
    )
    plan = strat.inspect(timeframe="4h")
    assert "BTC" in plan.referenced_symbols

    # 1. Direct OxArchive.load_backtest(symbols=None) retains BTC as reference_symbols only
    bundle = adapter.load_backtest(plan, timeframe="4h", start="2026-08-01", end="2026-08-02")
    assert bundle is not None
    assert cons_calls == 1
    assert load_bt_calls == 1
    assert set(bundle.bars) == {"BTC", "ETH", "SOL"}
    assert "AVAX" not in bundle.bars
    assert bundle.reference_symbols == frozenset({"BTC"})
    assert bundle.tradeable_symbols == frozenset({"ETH", "SOL"})

    # 2. Full nt.run() executes ONE load_backtest & ONE consolidated scan (zero duplicate scan)
    cons_calls = 0
    load_bt_calls = 0
    result = nt.run(strat, timeframe="4h", start="2026-08-01", end="2026-08-02")
    assert load_bt_calls == 1
    assert cons_calls == 1
    traded_insts = (
        set(result.trades()["instrument_id"].to_list()) if result.trades().height else set()
    )
    assert not any(inst.startswith("BTC-") for inst in traded_insts)

    # 3. Explicit symbols=(...) caller request preserves tradeable_symbols semantics
    explicit_bundle = adapter.load_backtest(
        plan,
        timeframe="4h",
        symbols=("BTC", "ETH"),
        start="2026-08-01",
        end="2026-08-02",
    )
    assert explicit_bundle is not None
    assert explicit_bundle.tradeable_symbols == frozenset({"BTC", "ETH"})
    assert explicit_bundle.reference_symbols == frozenset()


def test_oxarchive_consolidated_vectorized_resample_mid_bucket_delist_on_grid_parity(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "ox_mid_bucket_delist"
    cache_dir.mkdir(parents=True)
    t0_ms = _utc_ms(2026, 8, 3)  # Monday 2026-08-03 00:00 UTC
    four_h_ns = 4 * 3_600 * 1_000_000_000

    # ETH: full 24h (opens 00:00..23:00 -> closes 01:00..24:00, 6 completed 4h buckets)
    # CYBER: delists mid-4h-bucket at 13:00 UTC close (00:00..12:00 opens -> 3 completed + 1h tail)
    # NEWCOIN: lists mid-4h-bucket at 10:00 UTC open (opens 10:00..23:00 -> 2h head + 3 completed)
    # FLASH: short-lived 2h coin (opens 00:00..01:00 -> 0 completed 4h buckets)
    bar_rows: list[dict[str, Any]] = []
    fund_rows: list[dict[str, Any]] = []
    oi_rows: list[dict[str, Any]] = []
    specs = (
        ("ETH", range(24), 3_000.0),
        ("CYBER", range(13), 5.0),
        ("NEWCOIN", range(10, 24), 12.0),
        ("FLASH", range(2), 1.5),
    )
    for sym, hr_range, px0 in specs:
        for hr in hr_range:
            open_dt = datetime.fromtimestamp((t0_ms + hr * HOUR_MS) / 1000.0, tz=UTC)
            close_dt = datetime.fromtimestamp((t0_ms + (hr + 1) * HOUR_MS) / 1000.0, tz=UTC)
            px = px0 + 0.5 * hr
            bar_rows.append(
                {
                    "sym": sym,
                    "t": open_dt,
                    "open": px - 0.1,
                    "high": px + 0.4,
                    "low": px - 0.3,
                    "close": px,
                    "qv": 100_000.0 + 1_000.0 * hr,
                }
            )
            fund_rows.append({"sym": sym, "t": close_dt, "rate": 0.0001 * (hr + 1)})
            oi_rows.append(
                {
                    "sym": sym,
                    "t": open_dt,
                    "oi": 50_000.0 + 100.0 * hr,
                    "mark_px": px,
                    "mid_px": px,
                    "impact_bid": px * 0.9995,
                    "impact_ask": px * 1.0005,
                }
            )
    # Duplicate funding row to verify last-write-wins dedup in packed-key join path
    fund_rows.insert(
        0,
        {
            "sym": "CYBER",
            "t": datetime.fromtimestamp((t0_ms + HOUR_MS) / 1000.0, tz=UTC),
            "rate": -0.999,
        },
    )

    pl.DataFrame(bar_rows).write_parquet(cache_dir / ox.CONSOLIDATED_1H_BARS_FILE)
    pl.DataFrame(fund_rows).write_parquet(cache_dir / ox.CONSOLIDATED_FUNDING_FILE)
    pl.DataFrame(oi_rows).write_parquet(cache_dir / ox.CONSOLIDATED_OI_IMPACT_FILE)

    req_streams = frozenset({"funding", "oi", "impact_spread_bps", "quote_vol"})
    frames_1h = ox.load_consolidated_1h_cache(
        cache_dir,
        required_streams=req_streams,
        start="2026-08-03",
        end="2026-08-03",
        target_timeframe="1h",
    )
    assert frames_1h["CYBER"].height == 13
    assert frames_1h["CYBER"]["ts_event"][-1] % four_h_ns != 0  # 13:00 UTC is off 4h grid

    frames_4h = ox.load_consolidated_1h_cache(
        cache_dir,
        required_streams=req_streams,
        start="2026-08-03",
        end="2026-08-03",
        target_timeframe="4h",
    )
    assert set(frames_4h) == {"CYBER", "ETH", "NEWCOIN"}
    assert "FLASH" not in frames_4h

    for sym, expected_len in (("ETH", 6), ("CYBER", 3), ("NEWCOIN", 3)):
        df_vec = frames_4h[sym]
        df_ref = base.resample_enriched_bars(
            frames_1h[sym],
            "4h",
            source_timeframe="1h",
            drop_incomplete=True,
        )
        assert df_vec.height == expected_len
        assert bool(((df_vec["ts_event"] % four_h_ns) == 0).all())
        assert df_vec.columns == df_ref.columns
        assert df_vec["ts_event"].to_list() == df_ref["ts_event"].to_list()
        for col in df_ref.columns:
            if col != "ts_event":
                assert df_vec[col].to_list() == pytest.approx(df_ref[col].to_list(), nan_ok=True)

    # OxArchive.load_backtest(symbols=None) uses vectorized 4h pass & emits 0 off-grid timestamps
    adapter = ox.OxArchive(cache_dir=cache_dir)
    plan = SimpleNamespace(
        traded_symbols=(),
        required_streams=req_streams,
        min_resolution="bar",
        universe_spec=SimpleNamespace(exclude=()),
    )
    bundle = adapter.load_backtest(plan, timeframe="4h", start="2026-08-03", end="2026-08-03")
    assert bundle is not None
    assert set(bundle.bars) == {"CYBER", "ETH", "NEWCOIN"}
    for sym, tf_map in bundle.bars.items():
        ts_col = tf_map["4h"]["ts_event"]
        assert bool(((ts_col % four_h_ns) == 0).all()), f"{sym} emitted off-grid 4h timestamp"

    # Explicit symbol request on tiny <4h synthetic fixture falls back to drop_incomplete=False
    flash_bundle = adapter.load_backtest(
        plan,
        timeframe="4h",
        symbols=("FLASH",),
        start="2026-08-03",
        end="2026-08-03",
    )
    assert flash_bundle is not None
    assert flash_bundle.bars["FLASH"]["4h"].height == 1

    with pytest.raises(ValueError, match="finer timeframe"):
        ox.load_consolidated_1h_cache(cache_dir, target_timeframe="15m")
