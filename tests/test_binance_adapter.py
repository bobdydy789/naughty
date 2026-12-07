"""Offline unit & integration tests for the Binance Vision adapter and Nautilus config helpers."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import zipfile
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import httpx
import numpy as np
import polars as pl
import pytest
from nautilus_trader.adapters.binance import (
    BinanceDataClientConfig,
    BinanceEnvironment,
    BinanceExecutionClientConfig,
    BinanceInstrumentProviderConfig,
    BinanceMarginType,
    BinanceProductType,
)
from nautilus_trader.model import AccountId

import naughty as nt
import naughty.adapters as nt_adapters
import naughty.adapters.binance.adapter as binance_adapter_mod
from naughty.adapters.base import (
    AdapterError,
    AdapterRequestError,
    parse_liquidation_row,
    parse_ts_ms,
)
from naughty.adapters.binance import (
    BINANCE_FEE_PRESETS,
    BINANCE_PERP_STREAMS,
    Binance,
    BinanceClientConfigs,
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
from naughty.adapters.binance.parsers import parse_bound_utc_ns
from naughty.adapters.oxarchive.client import _pl_ts_ms_col
from naughty.expr import CompilationError
from naughty.streams import AdapterProtocol, funding, stream

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

_NS_PER_MS = 1_000_000
_MIN_MS = 60_000
_HOUR_MS = 3_600_000
_UM = "data/futures/um"
_CM = "data/futures/cm"
_SPOT = "data/spot"
_KLINE_HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,"
    "count,taker_buy_volume,taker_buy_quote_volume,ignore"
)


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


def _make_zip(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text.encode("utf-8"))
    return buf.getvalue()


def _s3_xml(keys: Sequence[str], *, namespaced: bool = True, next_token: str | None = None) -> str:
    ns = ' xmlns="http://s3.amazonaws.com/doc/2006-03-01/"' if namespaced else ""
    trunc = "true" if next_token is not None else "false"
    tok = f"<NextContinuationToken>{next_token}</NextContinuationToken>" if next_token else ""
    items = "".join(f"<Contents><Key>{k}</Key><Size>123</Size></Contents>" for k in keys)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<ListBucketResult{ns}><IsTruncated>{trunc}</IsTruncated>{tok}{items}</ListBucketResult>"
    )


def _kline_csv(
    start_open_ms: int,
    n_bars: int,
    *,
    step_ms: int = _MIN_MS,
    base_price: float = 3000.0,
    price_step: float = 0.0,
    with_header: bool = True,
    microseconds: bool = False,
) -> str:
    lines = [_KLINE_HEADER] if with_header else []
    mult = 1_000 if microseconds else 1
    for i in range(n_bars):
        o_t = (start_open_ms + i * step_ms) * mult
        c_t = (start_open_ms + (i + 1) * step_ms - 1) * mult
        px = base_price + i * price_step
        lines.append(
            f"{o_t},{px:.2f},{px + 0.5:.2f},{px - 0.5:.2f},{px:.2f},1000.0,"
            f"{c_t},{px * 1000.0:.2f},50,600.0,{px * 600.0:.2f},0"
        )
    return "\n".join(lines) + "\n"


def _funding_csv(
    events: Sequence[tuple[int, float]],
    *,
    interval_hours: int = 4,
    with_header: bool = True,
    three_col: bool = True,
) -> str:
    hdr = (
        "calc_time,funding_interval_hours,last_funding_rate"
        if three_col
        else "calc_time,last_funding_rate"
    )
    lines = [hdr] if with_header else []
    for calc_ms, rate in events:
        lines.append(
            f"{calc_ms},{interval_hours},{rate:.8f}" if three_col else f"{calc_ms},{rate:.8f}"
        )
    return "\n".join(lines) + "\n"


def _kline_zip(name: str, start_ms: int, n_bars: int, **kw: Any) -> bytes:
    return _make_zip(name, _kline_csv(start_ms, n_bars, **kw))


def _funding_zip(name: str, events: Sequence[tuple[int, float]], **kw: Any) -> bytes:
    return _make_zip(name, _funding_csv(events, **kw))


def _bars_df(ts_vals: Sequence[int], *, is_ns: bool = False, **extra: Any) -> pl.DataFrame:
    n = len(ts_vals)
    return pl.DataFrame(
        {
            "ts_event": list(ts_vals) if is_ns else [t * _NS_PER_MS for t in ts_vals],
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [1.0] * n,
            **extra,
        }
    )


def _vision_transport(
    zips: Mapping[str, bytes | Callable[[], httpx.Response]] | None = None,
    listings: Mapping[str, list[str] | Callable[[str | None], httpx.Response]] | None = None,
    *,
    log: list[str] | None = None,
    prefixes: list[str] | None = None,
) -> httpx.MockTransport:
    eff_zips = zips or {}
    auto_listings: dict[str, list[str]] = {}
    for key in eff_zips:
        auto_listings.setdefault(f"{key.rsplit('/', 1)[0]}/", []).append(key)
    eff_listings: dict[str, list[str] | Callable[[str | None], httpx.Response]] = {
        **auto_listings,
        **(listings or {}),
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if log is not None:
            log.append(url)
        if request.url.path.endswith("/data.binance.vision"):
            prefix = request.url.params.get("prefix", "")
            if prefixes is not None:
                prefixes.append(prefix)
            entry = eff_listings.get(prefix)
            if entry is None:
                return httpx.Response(200, text=_s3_xml(()))
            if isinstance(entry, list):
                return httpx.Response(200, text=_s3_xml(entry))
            return entry(request.url.params.get("continuation-token"))
        for key, payload in eff_zips.items():
            if url.endswith(key):
                return (
                    httpx.Response(200, content=payload)
                    if isinstance(payload, bytes)
                    else payload()
                )
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


def _adapter(
    cache_dir: Path,
    transport: httpx.BaseTransport,
    *,
    market: Any = "usdm",
    sleeper: Callable[[float], None] | None = None,
    **kw: Any,
) -> Binance:
    return Binance(
        market=market,
        cache_dir=cache_dir,
        transport=transport,
        sleeper=(lambda _: None) if sleeper is None else sleeper,
        **kw,
    )


def test_parse_s3_listing_xml_namespaces_checksums_pagination_and_errors() -> None:
    keys, token = parse_s3_listing_xml(
        _s3_xml(
            [
                "data/futures/um/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-02.zip",
                "data/futures/um/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-02.zip.CHECKSUM",
                "data/futures/um/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-01.zip",
            ],
            namespaced=True,
            next_token="tok-page-2",
        )
    )
    assert keys == [
        "data/futures/um/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-01.zip",
        "data/futures/um/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-02.zip",
    ]
    assert token == "tok-page-2"

    keys_plain, token_plain = parse_s3_listing_xml(
        _s3_xml(["data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2025-01.zip"], namespaced=False)
    )
    assert keys_plain == ["data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2025-01.zip"]
    assert token_plain is None

    with pytest.raises(AdapterError, match="Malformed Binance Vision S3 XML"):
        parse_s3_listing_xml("<ListBucketResult><unclosed>")


@pytest.mark.parametrize(
    ("tf", "step_ms", "n_bars", "with_header", "microseconds", "bom"),
    [
        ("1m", _MIN_MS, 3, True, False, False),
        ("1m", _MIN_MS, 3, False, True, True),
        ("1h", _HOUR_MS, 2, False, False, False),
    ],
)
def test_parse_binance_klines_csv_shifts_open_to_close(
    tf: str, step_ms: int, n_bars: int, with_header: bool, microseconds: bool, bom: bool
) -> None:
    open_ms = _utc_ms(2026, 1, 1, 0, 0)
    csv_txt = ("\ufeff" if bom else "") + _kline_csv(
        open_ms, n_bars, step_ms=step_ms, with_header=with_header, microseconds=microseconds
    )
    df = parse_binance_klines_csv(csv_txt.encode("utf-8"), timeframe=tf)
    assert df["ts_event"].to_list() == [
        (open_ms + (i + 1) * step_ms) * _NS_PER_MS for i in range(n_bars)
    ]
    assert df["close"].to_list() == pytest.approx([3000.0] * n_bars)


def test_parse_binance_klines_csv_empty_and_malformed() -> None:
    assert parse_binance_klines_csv(b"", timeframe="1m").is_empty()
    with pytest.raises(AdapterError, match="at least 6 columns"):
        parse_binance_klines_csv(b"1704067200000,100.0,101.0\n", timeframe="1m")


@pytest.mark.parametrize("jitter_ms", [2, 1, -2])
def test_snap_funding_ts_ms_jitter(jitter_ms: int) -> None:
    t_04 = _utc_ms(2026, 1, 1, 4, 0)
    assert snap_funding_ts_ms(t_04 + jitter_ms) == t_04


@pytest.mark.parametrize(
    ("with_header", "three_col", "j2"),
    [(True, True, 1), (False, False, -1)],
)
def test_parse_funding_csv_formats_and_causal_alignment(
    with_header: bool, three_col: bool, j2: int
) -> None:
    t_00, t_04, t_08 = (
        _utc_ms(2026, 1, 1, 0, 0),
        _utc_ms(2026, 1, 1, 4, 0),
        _utc_ms(2026, 1, 1, 8, 0),
    )
    f_df = parse_binance_funding_csv(
        _funding_csv(
            [(t_04 + 2, 0.0003), (t_08 + j2, -0.0001)],
            with_header=with_header,
            three_col=three_col,
        ).encode("utf-8")
    )
    assert f_df["ts_event"].to_list() == [t_04 * _NS_PER_MS, t_08 * _NS_PER_MS]
    assert f_df["funding_rate"].to_list() == pytest.approx([0.0003, -0.0001])

    if not three_col:
        return

    # 03:59 (pre-settlement), 04:00 (exact), 04:01, 07:59, 08:02 (+2m gap <= 5m), 08:03
    bars = _bars_df(
        [
            t_04 - _MIN_MS,
            t_04,
            t_04 + _MIN_MS,
            t_08 - _MIN_MS,
            t_08 + 2 * _MIN_MS,
            t_08 + 3 * _MIN_MS,
        ]
    )
    aligned = align_binance_funding(bars, f_df, timeframe="1m")
    f_vals = aligned["funding"].to_numpy()
    assert np.isnan(f_vals[0])
    assert f_vals[1:].tolist() == pytest.approx([0.0003, 0.0003, 0.0003, -0.0001, -0.0001])
    assert aligned["funding_settlement"].to_list() == pytest.approx(
        [0.0, 0.0003, 0.0, 0.0, -0.0001, 0.0]
    )

    # Gap > 5m on 1m bars must NOT push settlement late onto +10m bar, while funding still ffills
    f_at_00 = pl.DataFrame({"ts_event": [t_00 * _NS_PER_MS], "funding_rate": [0.0005]})
    aligned_gap = align_binance_funding(_bars_df([t_00 + 10 * _MIN_MS]), f_at_00, timeframe="1m")
    assert aligned_gap["funding"][0] == pytest.approx(0.0005)
    assert aligned_gap["funding_settlement"][0] == pytest.approx(0.0)


def test_resample_binance_bars_sums_funding_settlement_and_takes_last_funding() -> None:
    open_ms = _utc_ms(2026, 1, 1, 0, 0)
    funding_col = np.full(1440, np.nan, dtype=np.float64)
    settle_col = np.zeros(1440, dtype=np.float64)
    settle_col[479], funding_col[479:959] = 0.0001, 0.0001
    settle_col[959], funding_col[959:1439] = 0.0002, 0.0002
    settle_col[1439], funding_col[1439] = -0.00005, -0.00005

    df_1m = pl.DataFrame(
        {
            "ts_event": [(open_ms + (i + 1) * _MIN_MS) * _NS_PER_MS for i in range(1440)],
            "open": [100.0 + i * 0.01 for i in range(1440)],
            "high": [101.0 + i * 0.01 for i in range(1440)],
            "low": [99.0 + i * 0.01 for i in range(1440)],
            "close": [100.5 + i * 0.01 for i in range(1440)],
            "volume": [1.0] * 1440,
            "funding": funding_col,
            "funding_settlement": settle_col,
        }
    )
    df_1d = resample_binance_bars(df_1m, source_timeframe="1m", target_timeframe="1d")
    assert df_1d.height == 1
    assert df_1d["ts_event"][0] == _utc_ms(2026, 1, 2, 0, 0) * _NS_PER_MS
    assert df_1d["open"][0] == pytest.approx(100.0)
    assert df_1d["close"][0] == pytest.approx(100.5 + 1439 * 0.01)
    assert df_1d["volume"][0] == pytest.approx(1440.0)
    assert df_1d["funding_settlement"][0] == pytest.approx(0.0001 + 0.0002 - 0.00005)
    assert df_1d["funding"][0] == pytest.approx(-0.00005)

    with pytest.raises(ValueError, match="finer timeframe"):
        resample_binance_bars(df_1d, source_timeframe="1d", target_timeframe="1h")


@pytest.mark.parametrize(
    ("sym", "market", "expected"),
    [
        ("XAUUSDT", "usdm", "XAUUSDT-PERP.BINANCE"),
        ("xauusdt", "usdm", "XAUUSDT-PERP.BINANCE"),
        ("xauusdt-perp.binance", "usdm", "XAUUSDT-PERP.BINANCE"),
        ("BTCUSDT-PERP", "usdm", "BTCUSDT-PERP.BINANCE"),
        ("BTCUSD_PERP", "coinm", "BTCUSD_PERP.BINANCE"),
        ("btcusd_perp", "coinm", "BTCUSD_PERP.BINANCE"),
        ("BTCUSDT", "spot", "BTCUSDT.BINANCE"),
        ("BTCUSDT.BINANCE", "spot", "BTCUSDT.BINANCE"),
    ],
)
def test_resolve_binance_instrument_id(sym: str, market: Any, expected: str) -> None:
    assert resolve_binance_instrument_id(sym, market=market) == expected


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"market": cast("Any", "options")}, "market"),
        ({"fees": BINANCE_FEE_PRESETS["default"], "fee_preset": "tradfi_perp"}, "not both"),
        ({"fee_preset": "nonexistent"}, "Unknown Binance fee_preset"),
        ({"timeout_s": 0.0}, "timeout_s"),
    ],
)
def test_binance_init_validation_guards(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Binance(**kwargs)


def test_presets_capabilities_exports_and_nautilus_config_helper(tmp_path: Path) -> None:
    assert BinanceVision is Binance
    presets = build_binance_fee_presets()
    assert (presets["default"].maker, presets["default"].taker) == pytest.approx((0.0002, 0.0004))
    assert (presets["tradfi_perp"].maker, presets["tradfi_perp"].taker) == pytest.approx(
        (0.0, 0.0004)
    )
    assert Binance.fee_preset("tradfi_perp") == BINANCE_FEE_PRESETS["tradfi_perp"]

    usdm = Binance(market="usdm", cache_dir=tmp_path / "usdm", fee_preset="tradfi_perp")
    assert isinstance(usdm, AdapterProtocol)
    assert usdm.name == "binance_usdm"
    assert usdm.default_fees == usdm.venue_spec.fees == BINANCE_FEE_PRESETS["tradfi_perp"]
    assert usdm.venue_spec.name == "BINANCE"
    caps = usdm.capabilities()
    assert caps.provides_ohlcv and caps.tradeable
    assert caps.resolutions == frozenset({"bar"})
    assert caps.provides_streams == BINANCE_PERP_STREAMS
    assert usdm.can_provide_symbol("XAUUSDT")
    assert not usdm.can_provide_symbol("^VIX") and not usdm.can_provide_symbol("NQ=F")

    spot = Binance(market="spot", cache_dir=tmp_path / "spot", include_funding=True)
    assert spot.name == "binance_spot" and not spot.include_funding
    assert spot.capabilities().provides_streams == frozenset()
    assert spot.default_fees.maker == pytest.approx(0.001)

    coinm = Binance(market=BinanceMarket.COINM, cache_dir=tmp_path / "coinm", include_funding=False)
    assert coinm.name == "binance_coinm" and coinm.capabilities().provides_streams == frozenset()

    assert canonical_binance_symbol("xauusdt-perp.binance") == "XAUUSDT"
    assert canonical_binance_symbol("BTCUSD_PERP") == "BTCUSD_PERP"
    assert "parse_s3_listing_xml" not in nt_adapters.__all__
    assert "parse_binance_klines_csv" not in nt_adapters.__all__
    assert {"Binance", "BinanceVision"}.issubset(nt_adapters.__all__)

    cfgs = build_nautilus_binance_configs(
        market="usdm",
        environment="testnet",
        account_id="BINANCE-TEST-001",
        default_taker_fee=0.0004,
    )
    assert isinstance(cfgs, BinanceClientConfigs)
    data_cfg, exec_cfg = cfgs
    assert isinstance(data_cfg, BinanceDataClientConfig)
    assert isinstance(exec_cfg, BinanceExecutionClientConfig)
    assert data_cfg.product_type == exec_cfg.product_type == BinanceProductType.USD_M
    assert data_cfg.environment == BinanceEnvironment.TESTNET
    assert exec_cfg.account_id == AccountId("BINANCE-TEST-001")
    assert float(exec_cfg.default_taker_fee) == pytest.approx(0.0004)

    for inst, env, exp_pt, exp_env in (
        (spot, "live", BinanceProductType.SPOT, BinanceEnvironment.LIVE),
        (coinm, "demo", BinanceProductType.COIN_M, BinanceEnvironment.DEMO),
    ):
        c = inst.build_nautilus_configs(environment=cast("Any", env))
        assert c.data.product_type == c.execution.product_type == exp_pt
        assert c.data.environment == exp_env


def test_binance_download_parquet_cache_hit_resampling_and_daily_archives(tmp_path: Path) -> None:
    jan_open, feb_open = _utc_ms(2026, 1, 1, 0, 0), _utc_ms(2026, 2, 1, 0, 0)
    jan_k = f"{_UM}/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-01.zip"
    jan_daily = f"{_UM}/daily/klines/XAUUSDT/1m/XAUUSDT-1m-2026-01-15.zip"
    feb_daily = f"{_UM}/daily/klines/XAUUSDT/1m/XAUUSDT-1m-2026-02-01.zip"
    jan_f = f"{_UM}/monthly/fundingRate/XAUUSDT/XAUUSDT-fundingRate-2026-01.zip"

    requests_log: list[str] = []
    transport = _vision_transport(
        zips={
            jan_k: _kline_zip("XAUUSDT-1m-2026-01.csv", jan_open, 480, price_step=0.01),
            feb_daily: _kline_zip(
                "XAUUSDT-1m-2026-02-01.csv", feb_open, 10, base_price=3100.0, price_step=0.05
            ),
            jan_f: _funding_zip(
                "XAUUSDT-fundingRate-2026-01.csv",
                [(jan_open + 4 * _HOUR_MS + 2, 0.0004), (jan_open + 8 * _HOUR_MS + 1, -0.0001)],
            ),
        },
        listings={
            f"{_UM}/monthly/klines/XAUUSDT/1m/": lambda tok: httpx.Response(
                200, text=_s3_xml([jan_k], next_token="p2") if tok is None else _s3_xml([])
            ),
            f"{_UM}/daily/klines/XAUUSDT/1m/": [jan_daily, feb_daily],
        },
        log=requests_log,
    )

    with _adapter(
        tmp_path / "binance_cache", transport, include_funding=True, include_daily=False
    ) as adapter:
        b1 = adapter.load_bars("XAUUSDT", timeframe="1m", start="2026-01-01", end="2026-01-31")
        assert requests_log and b1.instruments == {"XAUUSDT": "XAUUSDT-PERP.BINANCE"}
        df1 = b1.bars["XAUUSDT"]["1m"]
        assert df1.height == 480
        assert df1["ts_event"][0] == (jan_open + _MIN_MS) * _NS_PER_MS
        assert df1["ts_event"][-1] == (jan_open + 480 * _MIN_MS) * _NS_PER_MS
        assert df1["funding_settlement"].sum() == pytest.approx(0.0003)

        # Cache hit on narrower window: ZERO HTTP calls; causal funding aligned before slicing
        requests_log.clear()
        df2 = adapter.load_bars(
            "XAUUSDT", timeframe="1m", start="2026-01-01T04:01:00Z", end="2026-01-01T08:00:00Z"
        ).bars["XAUUSDT"]["1m"]
        assert requests_log == []
        assert df2["ts_event"][0] == (jan_open + 241 * _MIN_MS) * _NS_PER_MS
        assert df2["funding"][0] == pytest.approx(0.0004)
        assert df2["funding_settlement"][0] == pytest.approx(0.0)
        assert df2["funding_settlement"][-1] == pytest.approx(-0.0001)
        assert df2["funding"][-1] == pytest.approx(-0.0001)

        # Coarser 1h & non-native 10m resample from cached 1m -> ZERO HTTP calls
        df_1h = adapter.load_bars(
            "XAUUSDT", timeframe="1h", start="2026-01-01", end="2026-01-31"
        ).bars["XAUUSDT"]["1h"]
        assert requests_log == [] and df_1h.height == 8
        assert df_1h["funding_settlement"].sum() == pytest.approx(0.0003)
        b_10m = adapter.load_bars("XAUUSDT", timeframe="10m", start="2026-01-01", end="2026-01-31")
        assert requests_log == [] and b_10m.bars["XAUUSDT"]["10m"].height == 48

        # include_daily=True fetches ONLY feb_daily (NOT redundant jan_daily)
        b_daily = adapter.load_bars(
            "XAUUSDT", timeframe="1m", start="2026-01-01", end="2026-02-02", include_daily=True
        )
        assert any(u.endswith(feb_daily) for u in requests_log)
        assert not any(u.endswith(jan_daily) for u in requests_log)
        assert b_daily.bars["XAUUSDT"]["1m"].height == 490


def test_binance_inspect_and_e2e_backtest_settles_exact_perp_funding(tmp_path: Path) -> None:
    strat_f = (
        nt.Strategy("binance_funding_guard")
        .long(enter=(funding > -1.0) & (stream("funding_settlement") >= -1.0))
        .size(pct_equity=0.5)
    )
    plan_ok = strat_f.use(Binance(market="usdm", include_funding=True)).inspect(timeframe="1m")
    assert "binance_usdm" in plan_ok.adapter_names
    assert {"funding", "funding_settlement"}.issubset(plan_ok.required_streams)

    for bad in (Binance(market="usdm", include_funding=False), Binance(market="spot")):
        with pytest.raises(CompilationError, match="funding"):
            strat_f.use(bad).inspect(timeframe="1m")

    strat_tick = (
        nt.Strategy("binance_tick_only")
        .long(enter=nt.close > 0.0, order=nt.Order.limit(at=nt.close, post_only=True))
        .size(pct_equity=0.5)
    )
    with pytest.raises(CompilationError, match="min_resolution='tick'"):
        strat_tick.use(Binance(market="usdm")).inspect(timeframe="1m")

    t0_ms = _utc_ms(2026, 1, 1, 0, 0)
    http_calls: list[str] = []
    transport = _vision_transport(
        zips={
            f"{_UM}/monthly/klines/XAUUSDT/1m/XAUUSDT-1m-2026-01.zip": _kline_zip(
                "XAUUSDT-1m-2026-01.csv", t0_ms, 600
            ),
            f"{_UM}/monthly/fundingRate/XAUUSDT/XAUUSDT-fundingRate-2026-01.zip": _funding_zip(
                "XAUUSDT-fundingRate-2026-01.csv",
                [(t0_ms + 4 * _HOUR_MS + 2, 0.0005), (t0_ms + 8 * _HOUR_MS + 1, -0.0002)],
            ),
        },
        log=http_calls,
    )

    strat_hold = (
        nt.Strategy("xau_funding_hold")
        .long(enter=nt.close > 0.0)
        .size(qty=10.0)
        .watch(f_rate=funding, f_settle=stream("funding_settlement"))
    )
    cache_dir = tmp_path / "e2e_cache"
    zero_fees = nt.Fees(maker=0.0, taker=0.0)
    with _adapter(cache_dir, transport, fees=zero_fees, include_funding=True) as adapter:
        res1 = nt.run(strat_hold.use(adapter), timeframe="1m", symbol="XAUUSDT", capital=100_000.0)
    assert http_calls

    expected_funding = -30_000.0 * 0.0005 - 30_000.0 * (-0.0002)
    assert expected_funding == pytest.approx(-9.0)
    assert res1.metrics["total_funding_pnl"] == pytest.approx(expected_funding, abs=1e-4)
    assert res1.final_equity == pytest.approx(100_000.0 + expected_funding, abs=1e-4)

    watched = res1.watched()
    assert not watched.is_empty()
    for hm, exp_rate, exp_settle in (
        ((3, 59), None, 0.0),
        ((4, 0), 0.0005, 0.0005),
        ((8, 0), -0.0002, -0.0002),
    ):
        row = watched.filter(pl.col("ts_event") == _utc_ms(2026, 1, 1, *hm) * _NS_PER_MS)
        if exp_rate is None:
            assert np.isnan(float(row["f_rate"][0]))
        else:
            assert float(row["f_rate"][0]) == pytest.approx(exp_rate)
        assert float(row["f_settle"][0]) == pytest.approx(exp_settle)

    # Cached rerun makes ZERO HTTP calls and matches bit-for-bit
    no_http = httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(AssertionError(f"Unexpected HTTP call: {req.url}"))
    )
    with _adapter(cache_dir, no_http, fees=zero_fees, include_funding=True) as cached:
        res2 = nt.run(strat_hold.use(cached), timeframe="1m", symbol="XAUUSDT", capital=100_000.0)
    assert res2.metrics["total_funding_pnl"] == res1.metrics["total_funding_pnl"]
    assert res2.final_equity == res1.final_equity


@pytest.mark.parametrize(
    ("syms", "kw", "match"),
    [
        ([], {}, "at least one symbol"),
        (["   "], {}, "at least one symbol"),
        ("BTC/USDT", {}, "Invalid Binance symbol"),
        ("../etc/passwd", {}, "Invalid Binance symbol"),
        ("BTCUSDT", {"timeframe": "30s"}, "minimum supported timeframe"),
        ("BTCUSDT", {"start": "2026-02-01", "end": "2026-01-01"}, "must be <="),
    ],
)
def test_binance_load_bars_validation(
    tmp_path: Path, syms: Any, kw: dict[str, Any], match: str
) -> None:
    with (
        _adapter(tmp_path, _vision_transport(), market="spot") as adapter,
        pytest.raises(ValueError, match=match),
    ):
        adapter.load_bars(syms, **kw)


def test_binance_empty_listing_and_date_bounds(tmp_path: Path) -> None:
    with _adapter(tmp_path, _vision_transport(), market="spot") as adapter:
        assert adapter.load_bars("BTCUSDT", start=datetime(2026, 1, 1, tzinfo=UTC)).bars == {}
        assert adapter.load_backtest(None, timeframe="1m", symbols=["BTCUSDT"]) is None
        assert adapter.load_backtest(None, timeframe="1m", symbols=["^VIX"]) is None
        d0 = date(2026, 1, 1)
        assert adapter.load_bars("BTCUSDT", start=d0, end=d0 + timedelta(days=5)).bars == {}


def test_binance_spot_us_coinm_native_1d_and_error_recovery(tmp_path: Path) -> None:
    t0_ms = _utc_ms(2026, 1, 1, 0, 0)
    spot_zip = _kline_zip(
        "BTCUSDT-1m-2026-01.csv",
        t0_ms,
        5,
        with_header=False,
        microseconds=True,
        base_price=90_000.0,
    )
    attempts = {"spot": 0}
    seen_prefixes: list[str] = []

    def _flaky_spot() -> httpx.Response:
        attempts["spot"] += 1
        return (
            httpx.Response(503, text="transient")
            if attempts["spot"] == 1
            else httpx.Response(200, content=spot_zip)
        )

    transport = _vision_transport(
        zips={
            f"{_SPOT}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip": _flaky_spot,
            f"{_SPOT}/monthly/klines/BADUSDT/1m/BADUSDT-1m-2026-01.zip": b"not-a-valid-zip-file",
            f"{_CM}/monthly/klines/BTCUSD_PERP/1d/BTCUSD_PERP-1d-2026-01.zip": _kline_zip(
                "BTCUSD_PERP-1d-2026-01.csv", t0_ms, 2, step_ms=24 * _HOUR_MS, base_price=90_000.0
            ),
            f"{_CM}/monthly/fundingRate/BTCUSD_PERP/BTCUSD_PERP-fundingRate-2026-01.zip": (
                _funding_zip(
                    "BTCUSD_PERP-fundingRate-2026-01.csv",
                    [
                        (t0_ms + 8 * _HOUR_MS + 1, 0.0001),
                        (t0_ms + 16 * _HOUR_MS + 2, 0.0002),
                        (t0_ms + 24 * _HOUR_MS + 1, 0.0003),
                    ],
                    interval_hours=8,
                )
            ),
        },
        prefixes=seen_prefixes,
    )

    with _adapter(tmp_path / "spot", transport, market="spot") as spot:
        b_spot = spot.load_bars("BTCUSDT", timeframe="1m")
        assert attempts["spot"] == 2 and b_spot.instruments == {"BTCUSDT": "BTCUSDT.BINANCE"}
        df_spot = b_spot.bars["BTCUSDT"]["1m"]
        assert df_spot.height == 5 and "funding" not in df_spot.columns
        assert not any("fundingRate" in p for p in seen_prefixes)
        with pytest.raises(AdapterError, match="Corrupt Binance Vision zip"):
            spot.load_bars("BADUSDT", timeframe="1m")

    with _adapter(tmp_path / "coinm", transport, market="coinm", include_funding=True) as coinm:
        b_cm = coinm.load_bars("BTCUSD_PERP", timeframe="1d")
        assert b_cm.instruments == {"BTCUSD_PERP": "BTCUSD_PERP.BINANCE"}
        df_cm = b_cm.bars["BTCUSD_PERP"]["1d"]
        assert df_cm.height == 2
        assert df_cm["ts_event"][0] == (t0_ms + 24 * _HOUR_MS) * _NS_PER_MS
        assert df_cm["funding_settlement"].to_list() == pytest.approx([0.0006, 0.0])
        assert df_cm["funding"].to_list() == pytest.approx([0.0003, 0.0003])


def test_first_of_month_0000_funding_no_spillover_and_native_1d_parity() -> None:
    t0_ms = _utc_ms(2026, 1, 1, 0, 0)
    df_1m = parse_binance_klines_csv(_kline_csv(t0_ms, 1440).encode("utf-8"), timeframe="1m")
    df_1d = parse_binance_klines_csv(
        _kline_csv(t0_ms, 1, step_ms=24 * _HOUR_MS).encode("utf-8"), timeframe="1d"
    )
    f_df = parse_binance_funding_csv(
        _funding_csv(
            [
                (t0_ms + 2, 0.0005),  # 00:00Z prior-day boundary -> ffill only, no settle on bar 0
                (t0_ms + 8 * _HOUR_MS + 1, 0.0001),
                (t0_ms + 16 * _HOUR_MS + 2, 0.0002),
                (t0_ms + 24 * _HOUR_MS + 1, 0.0003),
            ],
            interval_hours=8,
        ).encode("utf-8")
    )

    aligned_1m = align_binance_funding(df_1m, f_df, timeframe="1m")
    assert aligned_1m["funding"][0] == pytest.approx(0.0005)
    assert aligned_1m["funding_settlement"][0] == pytest.approx(0.0)
    assert aligned_1m["funding_settlement"].sum() == pytest.approx(0.0006)

    resampled_1d = resample_binance_bars(aligned_1m, source_timeframe="1m", target_timeframe="1d")
    aligned_1d = align_binance_funding(df_1d, f_df, timeframe="1d")
    assert resampled_1d["ts_event"].to_list() == aligned_1d["ts_event"].to_list()
    assert resampled_1d["funding_settlement"][0] == pytest.approx(
        aligned_1d["funding_settlement"][0]
    )
    assert resampled_1d["funding"][0] == pytest.approx(aligned_1d["funding"][0])

    # Unsorted bars_df handled safely
    aligned_rev = align_binance_funding(df_1m.reverse(), f_df, timeframe="1m")
    assert aligned_rev["ts_event"].to_list() == aligned_1m["ts_event"].to_list()
    assert aligned_rev["funding_settlement"].to_list() == pytest.approx(
        aligned_1m["funding_settlement"].to_list()
    )

    # 5m bars: event at exact bar open (04:00) must NOT spill onto 04:05
    t_04 = _utc_ms(2026, 1, 1, 4, 0)
    f_04 = pl.DataFrame({"ts_event": [t_04 * _NS_PER_MS], "funding_rate": [0.0004]})
    aligned_5m = align_binance_funding(
        _bars_df([t_04 - 5 * _MIN_MS, t_04 + 5 * _MIN_MS]), f_04, timeframe="5m"
    )
    assert aligned_5m["funding_settlement"].to_list() == pytest.approx([0.0, 0.0])
    assert aligned_5m["funding"][1] == pytest.approx(0.0004)


def test_csv_schema_override_integer_prefix_and_bad_rows() -> None:
    t0_ms = _utc_ms(2026, 1, 1, 0, 0)
    k_rows = [_KLINE_HEADER] + [
        f"{t0_ms + i * _MIN_MS},100,101,99,{'0' if i == 109 else '100'},"
        f"{'0' if i < 105 else '0.5'},{t0_ms + (i + 1) * _MIN_MS - 1},"
        f"{'0' if i < 105 else '0.5'},0,0,0,0"
        for i in range(110)
    ]
    for raw in ("\n".join(k_rows), "\n".join(k_rows[1:])):
        df = parse_binance_klines_csv(raw.encode("utf-8"), timeframe="1m")
        assert df.height == 109 and df["volume"][-1] == pytest.approx(0.5)
    assert parse_binance_klines_csv(
        (_KLINE_HEADER + "\n").encode("utf-8"), timeframe="1m"
    ).is_empty()

    f_rows = ["calc_time,funding_interval_hours,last_funding_rate"] + [
        f"{t0_ms + i * 4 * _HOUR_MS},4,{'0' if i < 105 else '0.0001'}" for i in range(110)
    ]
    for raw in ("\n".join(f_rows), "\n".join(f_rows[1:])):
        fdf = parse_binance_funding_csv(raw.encode("utf-8"))
        assert fdf.height == 110 and fdf["funding_rate"][-1] == pytest.approx(0.0001)


def test_cache_recovery_interval_merging_unpublished_funding_refresh_and_concurrency(
    tmp_path: Path,
) -> None:
    jan_open, feb_open = _utc_ms(2026, 1, 1, 0, 0), _utc_ms(2026, 2, 1, 0, 0)
    jan_f = f"{_UM}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-01.zip"
    feb_f = f"{_UM}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-02.zip"

    published = {"feb_f": False}
    log: list[str] = []
    transport = _vision_transport(
        zips={
            f"{_UM}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip": _kline_zip(
                "jan.csv", jan_open, 10, base_price=90_000.0
            ),
            f"{_UM}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-02.zip": _kline_zip(
                "feb.csv", feb_open, 10, base_price=95_000.0
            ),
            jan_f: _funding_zip("jan_f.csv", [(jan_open + 4 * _HOUR_MS, 0.0001)]),
            feb_f: _funding_zip("feb_f.csv", [(feb_open + 4 * _HOUR_MS, 0.0002)]),
        },
        listings={
            f"{_UM}/monthly/fundingRate/BTCUSDT/": lambda _: httpx.Response(
                200, text=_s3_xml([jan_f, feb_f] if published["feb_f"] else [jan_f])
            )
        },
        log=log,
    )

    cache_dir = tmp_path / "cache"
    with _adapter(cache_dir, transport, include_funding=True) as adapter:

        def _h(start: str | None = None, end: str | None = None, *, refresh: bool = False) -> int:
            return (
                adapter.load_bars("BTCUSDT", start=start, end=end, refresh=refresh)
                .bars["BTCUSDT"]["1m"]
                .height
            )

        assert _h("2026-01-01", "2026-01-31") == 10
        assert _h("2026-02-01", "2026-02-28") == 10

        # Newly published Feb funding IS fetched while merged Jan..Feb klines stay cached
        published["feb_f"] = True
        log.clear()
        assert _h("2026-01-01", "2026-02-28") == 20 and log

        # Both covered -> ZERO HTTP calls on sub-range
        log.clear()
        assert _h("2026-01-01", "2026-02-15") == 20 and log == []

        # Missing .parquet with leftover .meta.json re-fetches
        pq_path = cache_dir / "klines" / "BTCUSDT_1m.parquet"
        meta_path = cache_dir / "klines" / "BTCUSDT_1m.meta.json"
        assert pq_path.is_file() and meta_path.is_file()
        pq_path.unlink()
        log.clear()
        assert _h("2026-01-01", "2026-01-31") == 10 and log

        # Corrupt .meta.json + orphan .parquet does NOT blindly hit on unbounded query
        meta_path.write_text("{corrupt json", encoding="utf-8")
        log.clear()
        assert _h() == 20 and log

        # refresh=True forces re-download
        log.clear()
        assert _h("2026-01-01", "2026-01-31", refresh=True) == 10 and log

        # Concurrent threads accessing same cache key stay consistent
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                assert _h("2026-01-01", "2026-02-28") == 20
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []


@pytest.mark.parametrize(
    ("req_start", "req_end", "today", "expected"),
    [
        (None, None, date(2026, 2, 15), True),
        (None, None, date(2026, 2, 16), False),
        (date(2026, 1, 1), date(2026, 3, 1), date(2026, 2, 15), False),
    ],
)
def test_range_covered_unbounded_expiry(
    req_start: date | None, req_end: date | None, today: date, expected: bool
) -> None:
    entries = [
        {"start": None, "end": "2026-01-31", "daily": False, "unbounded_as_of": "2026-02-15"}
    ]
    assert (
        range_covered(
            entries, req_start=req_start, req_end=req_end, require_daily=False, today=today
        )
        is expected
    )


def test_weekly_resampling_incomplete_drop_bounds_and_http_resilience(tmp_path: Path) -> None:
    # Monday-anchored 1w resampling drops trailing partial bucket
    df_1d = parse_binance_klines_csv(
        _kline_csv(_utc_ms(2026, 1, 5, 0, 0), 8, step_ms=24 * _HOUR_MS, base_price=100.0).encode(
            "utf-8"
        ),
        timeframe="1d",
    )
    df_1w = resample_binance_bars(df_1d, source_timeframe="1d", target_timeframe="1w")
    assert df_1w.height == 1
    assert df_1w["ts_event"][0] == _utc_ms(2026, 1, 12, 0, 0) * _NS_PER_MS

    # Completed bucket with missing final minute stamps exact bucket_close (01:00Z)
    t0_ms = _utc_ms(2026, 1, 1, 0, 0)
    df_gap = _bars_df(
        [
            *(t0_ms + i * _MIN_MS for i in range(1, 60)),
            *(t0_ms + i * _MIN_MS for i in range(61, 121)),
        ]
    )
    assert resample_binance_bars(df_gap, source_timeframe="1m", target_timeframe="1h")[
        "ts_event"
    ].to_list() == [(t0_ms + _HOUR_MS) * _NS_PER_MS, (t0_ms + 2 * _HOUR_MS) * _NS_PER_MS]

    # Compact YYYYMMDD end bound + environment error message
    end_ns, end_d = parse_bound_utc_ns("20260101", bound="end")
    assert end_d == date(2026, 1, 1) and end_ns == _utc_ms(2026, 1, 2, 0, 0) * _NS_PER_MS - 1
    with pytest.raises(ValueError, match="mainnet"):
        build_nautilus_binance_configs(environment=cast("Any", "staging"))

    # HTTP 429 Retry-After, S3 token-loop guard, 404 listing, exhausted 503 retries, multi-symbol
    sleeps: list[float] = []
    counts = {"429": 0, "loop": 0, "fail": 0}
    btc_k = f"{_SPOT}/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-01.zip"
    btc_zip = _kline_zip("btc.csv", t0_ms, 3, base_price=90_000.0)

    def _btc_list(_: str | None) -> httpx.Response:
        counts["loop"] += 1
        return httpx.Response(200, text=_s3_xml([btc_k], next_token="same-tok"))

    def _fail_list(_: str | None) -> httpx.Response:
        counts["fail"] += 1
        return httpx.Response(503, text="down")

    def _btc_dl() -> httpx.Response:
        counts["429"] += 1
        if counts["429"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.2"}, text="rate limited")
        return httpx.Response(200, content=btc_zip)

    transport = _vision_transport(
        zips={
            btc_k: _btc_dl,
            f"{_SPOT}/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-2026-01.zip": _kline_zip(
                "eth.csv", t0_ms, 3, base_price=3_000.0
            ),
        },
        listings={
            f"{_SPOT}/monthly/klines/BTCUSDT/1m/": _btc_list,
            f"{_SPOT}/monthly/klines/MISSING/1m/": lambda _: httpx.Response(404, text="not found"),
            f"{_SPOT}/monthly/klines/FAIL/1m/": _fail_list,
        },
    )
    with _adapter(
        tmp_path / "spot_resilience", transport, market="spot", retries=2, sleeper=sleeps.append
    ) as spot:
        bundle = spot.load_bars(["BTCUSDT", "ETHUSDT", "BTCUSDT"], timeframe="1m")
        assert set(bundle.bars) == {"BTCUSDT", "ETHUSDT"}
        assert counts["429"] == 2 and counts["loop"] == 2
        assert sleeps and sleeps[0] == pytest.approx(0.2)
        assert spot.load_bars("MISSING", timeframe="1m").bars == {}
        with pytest.raises(AdapterRequestError):
            spot.load_bars("FAIL", timeframe="1m")
        assert counts["fail"] == 2

    meta = json.loads(
        (tmp_path / "spot_resilience" / "klines" / "BTCUSDT_1m.meta.json").read_text("utf-8")
    )
    assert meta["covered_ranges"][0]["end"] == "2026-01-31"


def test_adapter_base_and_oxarchive_timestamp_hardening() -> None:
    for val in (True, False):
        with pytest.raises(TypeError, match="bool"):
            parse_ts_ms(val)
    assert (
        parse_liquidation_row({"coin": "BTC", "timestamp": True, "usd": 1000.0, "side": "long"})
        is None
    )

    df = pl.DataFrame(
        {
            "ts": [
                "1969-12-31T23:59:59.999900Z",  # -100us -> 0ms
                "1969-12-31T23:59:59.999400Z",  # -600us -> -1ms
                "1970-01-01T00:00:00.000600Z",  # +600us -> +1ms
            ]
        }
    )
    expr = _pl_ts_ms_col(df, "ts")
    assert expr is not None
    assert df.select(expr.alias("ms"))["ms"].to_list() == [0, -1, 1]


def test_binance_nautilus_v2_config_knobs() -> None:
    prov = BinanceInstrumentProviderConfig(
        load_all=False,
        load_ids=["BTCUSDT-PERP.BINANCE"],
        query_commission_rates=True,
    )
    cfgs = Binance(market="usdm").build_nautilus_configs(
        environment="testnet",
        instrument_provider=prov,
        max_retries=4,
        use_usdm_raw_trades=True,
        futures_leverages={"BTCUSDT": 5},
        futures_margin_types={"BTCUSDT": BinanceMarginType.ISOLATED},
    )
    assert cfgs.data.instrument_provider.load_all is False
    assert cfgs.data.instrument_provider.query_commission_rates is True
    assert cfgs.data.max_retries == 4
    assert cfgs.data.use_usdm_raw_trades is True
    assert cfgs.execution.max_retries == 4
    assert cfgs.execution.futures_leverages == {"BTCUSDT": 5}
    assert cfgs.execution.futures_margin_types == {"BTCUSDT": BinanceMarginType.ISOLATED}


def test_binance_load_nautilus_instruments_async_and_single_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_cfgs: list[BinanceDataClientConfig] = []

    async def _fake_load(cfg: BinanceDataClientConfig) -> list[object]:
        await asyncio.sleep(0)
        seen_cfgs.append(cfg)
        return ["INST-1"]

    monkeypatch.setattr(binance_adapter_mod, "load_binance_instruments", _fake_load)
    adapter = Binance(market="usdm")

    async def _run() -> None:
        r_all = await adapter.load_nautilus_instruments(environment="testnet")
        assert r_all == ["INST-1"]
        r_one = await adapter.load_nautilus_instruments(
            load_ids="BTCUSDT-PERP.BINANCE", query_commission_rates=True
        )
        assert r_one == ["INST-1"]

    asyncio.run(_run())
    assert seen_cfgs[0].instrument_provider.load_all is True
    assert seen_cfgs[0].instrument_provider.load_ids is None
    assert seen_cfgs[1].instrument_provider.load_all is False
    assert seen_cfgs[1].instrument_provider.load_ids == ["BTCUSDT-PERP.BINANCE"]
    assert seen_cfgs[1].instrument_provider.query_commission_rates is True
