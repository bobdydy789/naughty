"""Hardening & regression tests for adapters architecture, HTTP retries, caching, and lifecycle."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

import httpx
import polars as pl
import pytest
from nautilus_trader.adapters.hyperliquid import HyperliquidEnvironment
from nautilus_trader.model import FIXED_PRECISION, InstrumentId

import naughty.adapters.hyperliquid as hl_mod
import naughty.adapters.oxarchive as ox_mod
from naughty.adapters import (
    AdapterAuthError,
    AdapterError,
    AdapterRequestError,
    BaseAdapter,
    HLEnvironment,
    HLFeePreset,
    Hyperliquid,
    LiquidationSide,
    LiquidationTick,
    OxArchive,
    OxArchiveClient,
    OxArchiveLiveLiquidationStream,
    YahooTradFi,
    is_tradfi_reference_symbol,
    load_env_secret,
)
from naughty.adapters._http import (
    RetryPolicy,
    atomic_write_file,
    atomic_write_json,
    compute_retry_delay,
    parse_retry_after,
    request_with_retry,
)
from naughty.adapters.base import (
    aggregate_liquidations_1m,
    package_version,
    synthesize_ticks_from_bars,
)
from naughty.adapters.hyperliquid import (
    parse_all_dex_asset_ctx_entry,
    parse_asset_ctx_entry,
)
from naughty.expr import NaughtyError


def _write_1m_parquet(path: Path, close_vals: list[float], *, base_ms: int) -> None:
    n = len(close_vals)
    ts_ms = [base_ms + (i + 1) * 60_000 for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "ts_close_ms": ts_ms,
            "open": close_vals,
            "high": [v + 1.0 for v in close_vals],
            "low": [v - 1.0 for v in close_vals],
            "close": close_vals,
            "volume": [10.0] * n,
        }
    ).write_parquet(path)


# ---------------------------------------------------------------------------
# 1. Multi-Symbol Local Cache Isolation (P0)
# ---------------------------------------------------------------------------


def test_oxarchive_multi_symbol_local_cache_isolation(tmp_path: Path) -> None:
    """load_backtest must isolate per-symbol parquet files and never cross-contaminate."""
    base_ms = 1_780_000_000_000
    bars_dir = tmp_path / "bars_1m"
    deriv_dir = tmp_path / "deriv"
    deriv_dir.mkdir(parents=True)

    _write_1m_parquet(bars_dir / "BTC_20260601.parquet", [60_000.0, 60_100.0], base_ms=base_ms)
    _write_1m_parquet(bars_dir / "ETH_20260601.parquet", [3_000.0, 3_050.0], base_ms=base_ms)

    ts_ms = [base_ms + 60_000, base_ms + 120_000]
    pl.DataFrame({"close_ms": ts_ms, "oi": [111.0, 112.0]}).write_parquet(
        deriv_dir / "deriv_BTC_20260601.parquet"
    )
    pl.DataFrame({"close_ms": ts_ms, "oi": [222.0, 223.0]}).write_parquet(
        deriv_dir / "deriv_ETH_20260601.parquet"
    )

    plan = SimpleNamespace(
        traded_symbols=("BTC", "ETH"),
        required_streams=frozenset({"oi"}),
        min_resolution="bar",
    )
    ox = OxArchive(cache_dir=tmp_path)
    bundle = ox.load_backtest(plan, timeframe="1m", symbols=["BTC", "ETH", "SOL"])
    assert bundle is not None
    assert set(bundle.bars.keys()) == {"BTC", "ETH"}
    assert "SOL" not in bundle.bars
    assert bundle.bars["BTC"]["1m"]["close"].to_list() == pytest.approx([60_000.0, 60_100.0])
    assert bundle.bars["ETH"]["1m"]["close"].to_list() == pytest.approx([3_000.0, 3_050.0])
    assert bundle.bars["BTC"]["1m"]["oi"].to_list() == pytest.approx([111.0, 112.0])
    assert bundle.bars["ETH"]["1m"]["oi"].to_list() == pytest.approx([222.0, 223.0])
    assert bundle.instruments == {
        "BTC": "BTC-USD-PERP.HYPERLIQUID",
        "ETH": "ETH-USD-PERP.HYPERLIQUID",
    }


def test_oxarchive_subdir_layout_and_legacy_nq_isolation(tmp_path: Path) -> None:
    """Per-symbol subdir cache works, and legacy_nq_dir never leaks NQ files to other coins."""
    base_ms = 1_780_000_000_000
    sub_cache = tmp_path / "subdir_cache"
    _write_1m_parquet(
        sub_cache / "BTC" / "bars_1m" / "20260601.parquet",
        [50_000.0, 50_200.0],
        base_ms=base_ms,
    )
    _write_1m_parquet(
        sub_cache / "ETH" / "bars_1m" / "20260601.parquet",
        [2_500.0, 2_510.0],
        base_ms=base_ms,
    )

    ox_sub = OxArchive(cache_dir=sub_cache)
    df_btc = ox_sub._load_local_1m(symbol="BTC", required_streams=frozenset())
    df_eth = ox_sub._load_local_1m(symbol="ETH", required_streams=frozenset())
    df_sol = ox_sub._load_local_1m(symbol="SOL", required_streams=frozenset())
    assert df_btc is not None and df_btc["close"].to_list() == pytest.approx([50_000.0, 50_200.0])
    assert df_eth is not None and df_eth["close"].to_list() == pytest.approx([2_500.0, 2_510.0])
    assert df_sol is None

    # Legacy NQ dir serves xyz:XYZ100 and refuses non-XYZ100 coins
    legacy_dir = tmp_path / "legacy"
    _write_1m_parquet(
        legacy_dir / "bars_hl_weeknight_full2026" / "NQ_20260601.parquet",
        [20_000.0, 20_010.0],
        base_ms=base_ms,
    )
    ox_legacy = OxArchive(legacy_nq_dir=legacy_dir, symbols=["xyz:XYZ100", "BTC"])
    assert ox_legacy._load_local_1m(symbol="xyz:XYZ100", required_streams=frozenset()) is not None
    assert ox_legacy._load_local_1m(symbol="BTC", required_streams=frozenset()) is None


# ---------------------------------------------------------------------------
# 2. HTTP Retry/Backoff, Retry-After Parsing & Error Hierarchy (P0)
# ---------------------------------------------------------------------------


def test_parse_retry_after_numeric_http_date_and_malformed() -> None:
    now = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    now_ts = now.timestamp()

    assert parse_retry_after("0.25", now=now_ts) == pytest.approx(0.25)
    assert parse_retry_after("-3.0", now=now_ts) == pytest.approx(0.0)

    future_hdr = format_datetime(now + timedelta(seconds=7), usegmt=True)
    assert parse_retry_after(future_hdr, now=now_ts) == pytest.approx(7.0, abs=0.01)

    past_hdr = format_datetime(now - timedelta(seconds=10), usegmt=True)
    assert parse_retry_after(past_hdr, now=now_ts) == pytest.approx(0.0)

    assert parse_retry_after("not-a-date-or-number", now=now_ts) is None
    assert parse_retry_after("", now=now_ts) is None
    assert parse_retry_after(None, now=now_ts) is None

    policy = RetryPolicy(retries=3, min_delay=0.1, max_delay=5.0, status_backoff_factor=1.0)
    assert compute_retry_delay(policy, 0, retry_after=future_hdr, now=now_ts) == pytest.approx(5.0)
    assert compute_retry_delay(policy, 0, retry_after="garbage", now=now_ts) == pytest.approx(1.0)


def test_request_with_retry_handles_http_date_retry_after_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []
    calls = {"n": 0}
    future_hdr = format_datetime(datetime.now(tz=UTC) + timedelta(seconds=2), usegmt=True)

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": future_hdr}, text="slow down")
        if calls["n"] == 2:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, json={"ok": True})

    policy = RetryPolicy(retries=4, status_backoff_factor=0.5, transport_backoff_factor=0.3)
    with (
        caplog.at_level(logging.WARNING, logger="naughty.adapters.http"),
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
    ):
        resp = request_with_retry(
            client,
            "GET",
            "https://example.test/v1/ping",
            policy=policy,
            sleeper=sleeps.append,
            service_label="TestSvc",
        )

    assert resp.json() == {"ok": True}
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert 0.1 <= sleeps[0] <= 3.0
    assert sleeps[1] == pytest.approx(0.6)
    assert any("HTTP 429" in rec.message for rec in caplog.records)
    assert any("transport error" in rec.message for rec in caplog.records)


def test_adapter_error_hierarchy_and_backward_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.delenv("MISSING_ADAPTER_TOKEN", raising=False)

    with pytest.raises(AdapterAuthError) as auth_info:
        load_env_secret(("MISSING_ADAPTER_TOKEN",), env_file=empty_env, label="test token")
    assert isinstance(auth_info.value, AdapterError)
    assert isinstance(auth_info.value, NaughtyError)
    assert isinstance(auth_info.value, RuntimeError)

    with (
        OxArchiveClient(
            api_key="k",
            retries=1,
            transport=httpx.MockTransport(lambda _r: httpx.Response(403, text="forbidden")),
        ) as client,
        pytest.raises(AdapterRequestError) as req_info,
    ):
        client.get_json("/v1/secret")
    assert isinstance(req_info.value, AdapterError)
    assert isinstance(req_info.value, NaughtyError)
    assert isinstance(req_info.value, RuntimeError)
    assert req_info.value.status_code == 403


# ---------------------------------------------------------------------------
# 3. YahooTradFi Pooling, Retries, Atomic Parquet Cache & Logging (P0)
# ---------------------------------------------------------------------------


def test_yahoo_tradfi_pooling_retries_atomic_cache_and_logged_errors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []
    attempts: dict[str, int] = {}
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
        key = request.url.path
        attempts[key] = attempts.get(key, 0) + 1
        if "FLAKY" in key and attempts[key] == 1:
            return httpx.Response(503, text="temporary")
        if "DEAD" in key:
            return httpx.Response(500, text="broken")
        return httpx.Response(200, json=payload)

    with YahooTradFi(
        ["FLAKY", "DEAD"],
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_handler),
        retries=3,
        sleeper=sleeps.append,
    ) as yt:
        df1 = yt.fetch_symbol("FLAKY", date(2026, 2, 1), date(2026, 2, 10))
        pooled_client = yt._http_client
        assert pooled_client is not None and not pooled_client.is_closed
        assert len(df1) == 2
        assert len(sleeps) == 1
        # Atomic parquet cache: target exists and zero leftover .tmp files
        assert (tmp_path / "flaky_1d.parquet").is_file()
        assert not list(tmp_path.glob("*.tmp.*"))

        with caplog.at_level(logging.WARNING, logger="naughty.adapters.tradfi"):
            latest = yt.fetch_latest()
        assert yt._http_client is pooled_client
        assert "FLAKY" in latest
        assert "DEAD" not in latest
        assert any("YahooTradFi.fetch_latest failed for DEAD" in r.message for r in caplog.records)

    assert pooled_client is not None and pooled_client.is_closed

    # Atomic write helper preserves existing file if writer fails midway
    target = tmp_path / "protected.parquet"
    target.write_bytes(b"original-content")

    def _failing_writer(tmp_file: Path) -> None:
        tmp_file.write_bytes(b"partial-corrupt")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atomic_write_file(target, _failing_writer)
    assert target.read_bytes() == b"original-content"
    assert not list(tmp_path.glob("*.tmp.*"))


# ---------------------------------------------------------------------------
# 4. Hyperliquid DI, Retries, Context Manager & StrEnums (P0/P2)
# ---------------------------------------------------------------------------


def test_hyperliquid_di_retries_context_manager_and_strenums() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls["n"] == 1:
            return httpx.Response(503, text="retry me")
        if body.get("type") == "meta":
            return httpx.Response(
                200,
                json={"universe": [{"name": "BTC"}, {"name": "OLD", "isDelisted": True}]},
            )
        return httpx.Response(
            200,
            json=[
                {"universe": [{"name": "BTC"}]},
                [{"openInterest": "999.0", "markPx": "60100.0", "oraclePx": "60000.0"}],
            ],
        )

    transport = httpx.MockTransport(_handler)
    with Hyperliquid(
        hip3=False,
        environment=HLEnvironment.TESTNET,
        fee_preset=HLFeePreset.CONSERV_TM,
        transport=transport,
        retries=3,
        sleeper=sleeps.append,
    ) as hl:
        assert hl.environment is HLEnvironment.TESTNET
        assert hl.environment == "testnet"
        assert hl.fee_preset_name == "conserv_tm"
        ctxs = hl.fetch_asset_ctxs(["BTC"])
        pooled = hl._http_client
        assert pooled is not None and not pooled.is_closed
        assert ctxs["BTC"]["oi"] == pytest.approx(999.0)
        assert len(sleeps) == 1

        # fetch_perp_universe reuses the pooled client instead of spawning throwaway clients
        universe = hl.fetch_perp_universe()
        assert hl._http_client is pooled
        assert universe == ["BTC"]

    assert pooled is not None and pooled.is_closed

    # Hyperliquid accepts native NT HyperliquidEnvironment and forwards v2 data/exec knobs
    hl_nt_env = Hyperliquid(hip3=False, environment=HyperliquidEnvironment.TESTNET)
    assert hl_nt_env.environment is HLEnvironment.TESTNET
    assert hl_nt_env.nautilus_environment == HyperliquidEnvironment.TESTNET
    dc = hl_nt_env.build_data_client_config(
        stale_stream_recovery_enabled=True,
        stale_stream_receive_timeout_secs=15,
        http_timeout_secs=30,
    )
    assert dc.stale_stream_recovery_enabled is True
    assert dc.stale_stream_receive_timeout_secs == 15
    assert dc.http_timeout_secs == 30
    ec = hl_nt_env.build_live_exec_config(
        private_key="0x" + "33" * 32,
        max_retries=5,
        market_order_slippage_bps=25,
        scheduled_cancel_timeout_secs=60,
    )
    assert ec.max_retries == 5
    assert ec.market_order_slippage_bps == 25
    assert ec.scheduled_cancel_timeout_secs == 60


# ---------------------------------------------------------------------------
# 5. OxArchive Warmup Fast-Fail, Liquidation Unification, WS Stop Guard & ABC
# ---------------------------------------------------------------------------


def test_oxarchive_warmup_logging_user_agent_and_liquidation_unification(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen_ua: list[str] = []

    def _fail_handler(request: httpx.Request) -> httpx.Response:
        seen_ua.append(request.headers.get("User-Agent", ""))
        return httpx.Response(503, text="offline")

    ox = OxArchive(
        api_key="test-key",
        cache_dir=tmp_path,
        transport=httpx.MockTransport(_fail_handler),
        retries=1,
        sleeper=lambda _: None,
    )
    with caplog.at_level(logging.WARNING, logger="naughty.adapters.oxarchive"):
        df = ox.hydrate_warmup("xyz:XYZ100", lookback_minutes=5, timeframe="1m")
    assert df.is_empty()
    assert seen_ua == [f"naughty/{package_version()}"]
    assert any("OxArchive.hydrate_warmup REST failed" in r.message for r in caplog.records)

    # Unified aggregate_liquidations_1m parses rich 0xArchive direction/notional fields
    liq_b, liq_s = aggregate_liquidations_1m(
        [
            {"timestamp": 10_000, "direction": "Close Short", "notional_usd": 4_000.0},
            {"timestamp": 70_000, "position_side": "long", "usd": 2_500.0},
        ],
        start_ms=0,
        n_minutes=2,
    )
    assert liq_b.tolist() == pytest.approx([4_000.0, 0.0])
    assert liq_s.tolist() == pytest.approx([0.0, 2_500.0])

    tick = LiquidationTick(ts_ms=10_000, coin="BTC", side=LiquidationSide.SHORT, usd=4_000.0)
    assert tick.side == "short"
    assert is_tradfi_reference_symbol("^VIX") is True
    assert is_tradfi_reference_symbol("NQ=F") is True
    assert is_tradfi_reference_symbol("xyz:XYZ100") is False


def test_oxarchive_ws_stop_does_not_mask_stuck_thread() -> None:
    """stop(timeout=...) must keep is_running=True while worker thread is still alive."""
    gate = threading.Event()
    started = threading.Event()

    def _stuck_worker() -> None:
        started.set()
        gate.wait(timeout=5.0)

    stream = OxArchiveLiveLiquidationStream(["BTC"], api_key="k")
    worker = threading.Thread(target=_stuck_worker, name="test-stuck-ws", daemon=True)
    stream._thread = worker
    worker.start()
    assert started.wait(timeout=1.0)

    stream.stop(timeout=0.02)
    assert stream.is_running is True
    assert stream._thread is worker

    gate.set()
    stream.stop(timeout=1.0)
    assert stream.is_running is False
    assert stream._thread is None


def test_base_adapter_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        cast("Any", BaseAdapter)()


def test_oxarchive_module_exposes_compat_exports() -> None:
    assert hasattr(ox_mod, "time")
    assert callable(ox_mod.time.sleep)
    assert ox_mod.OxArchive is OxArchive
    assert ox_mod.OxArchiveClient is OxArchiveClient
    assert ox_mod.OxArchiveLiveLiquidationStream is OxArchiveLiveLiquidationStream


def test_hyperliquid_fetch_perp_universe_inside_running_event_loop_and_ctx_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeNtHttpClient:
        def __init__(self, *, environment: Any, timeout_secs: int) -> None:
            del environment, timeout_secs

        async def load_instrument_definitions(self, **_kwargs: Any) -> list[Any]:
            await asyncio.sleep(0)
            return [
                SimpleNamespace(id=InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")),
                SimpleNamespace(id=InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")),
            ]

    monkeypatch.setattr(hl_mod, "HyperliquidHttpClient", _FakeNtHttpClient)
    hl = Hyperliquid(hip3=False)

    async def _call_inside_loop() -> list[str]:
        return hl.fetch_perp_universe()

    assert asyncio.run(_call_inside_loop()) == ["BTC", "ETH"]

    # _parse_ctx_fields tolerates Decimal, str, float, None, empty/malformed strings, bool, NaN/inf
    rest_parsed = parse_asset_ctx_entry(
        {
            "openInterest": Decimal("123.5"),
            "markPx": "50100.0",
            "oraclePx": 50000.0,
            "funding": "",
            "premium": "N/A",
        }
    )
    assert rest_parsed["oi"] == pytest.approx(123.5)
    assert rest_parsed["mark_px"] == pytest.approx(50100.0)
    assert rest_parsed["oracle_px"] == pytest.approx(50000.0)
    assert "funding" not in rest_parsed
    assert rest_parsed["premium"] == pytest.approx((50100.0 - 50000.0) / 50000.0)

    ws_parsed = parse_all_dex_asset_ctx_entry(
        {
            "open_interest": True,
            "mark_price": float("nan"),
            "oracle_price": float("inf"),
            "funding_rate": Decimal("-0.0002"),
            "premium": None,
        }
    )
    assert ws_parsed == {"funding": pytest.approx(-0.0002)}


def test_http_retry_and_precision_validation_edge_cases(tmp_path: Path) -> None:
    # RetryPolicy rejects bool retries and non-finite / negative backoff fields
    for bad_kwargs, err_match in (
        ({"retries": True}, "retries"),
        ({"min_delay": math.nan}, "delay bounds"),
        ({"max_delay": math.inf}, "delay bounds"),
        ({"jitter": math.nan}, "jitter"),
        ({"status_backoff_factor": -0.5}, "status_backoff_factor"),
        ({"transport_backoff_factor": math.inf}, "transport_backoff_factor"),
    ):
        with pytest.raises(ValueError, match=err_match):
            RetryPolicy(**cast("Any", bad_kwargs))

    # Final attempt with Retry-After must NOT sleep
    sleeps: list[float] = []
    policy = RetryPolicy(retries=2, min_delay=0.05, max_delay=5.0)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(429, headers={"Retry-After": "1.5"}, text="slow down")
        )
    ) as client:
        with pytest.raises(AdapterRequestError) as exc_info:
            request_with_retry(
                client, "GET", "https://example.test/x", policy=policy, sleeper=sleeps.append
            )
        assert exc_info.value.status_code == 429
    assert sleeps == [1.5]

    # Timeout & NetworkError subclasses of TransportError are retried cleanly
    attempts = 0
    net_sleeps: list[float] = []

    def _flaky_net(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=req)
        if attempts == 2:
            raise httpx.ConnectError("reset", request=req)
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(_flaky_net)) as client:
        resp = request_with_retry(
            client,
            "GET",
            "https://example.test/net",
            policy=RetryPolicy(retries=3, min_delay=0.01, max_delay=1.0),
            sleeper=net_sleeps.append,
        )
    assert resp.status_code == 200
    assert attempts == 3 and len(net_sleeps) == 2

    # atomic_write_json preserves default=str for non-JSON-native values (Path, Decimal)
    out_json = tmp_path / "meta.json"
    atomic_write_json(out_json, {"path": tmp_path / "a", "qty": Decimal("1.25")})
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["qty"] == "1.25"

    # synthesize_ticks_from_bars validates precisions eagerly even on empty DataFrame
    empty_df = pl.DataFrame(
        schema={
            "ts_event": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        }
    )
    iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    for p_prec, s_prec in ((-1, 2), (2, -1), (FIXED_PRECISION + 1, 2), (True, 2), (2, False)):
        with pytest.raises(ValueError, match="price_precision"):
            synthesize_ticks_from_bars(
                empty_df,
                iid,
                price_precision=cast("Any", p_prec),
                size_precision=cast("Any", s_prec),
            )
