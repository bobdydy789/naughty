"""Tests for auxiliary streams, v2 TA suite, session clocks, and adapter capabilities."""

import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pytest
from nautilus_trader.model import CustomData, NautilusDataType, register_custom_data_class
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from conftest import make_bar_df as _make_bar_df
from naughty.adapters.oxarchive import OXARCHIVE_EXTENDED_STREAMS
from naughty.expr import CompilationError, InvalidExprError, StreamField
from naughty.runner import Fees
from naughty.streams import (
    AUX_RESAMPLE_AGG,
    AUX_STREAM_DATA_TYPE,
    STANDARD_AUX_STREAMS,
    AdapterCapabilities,
    AdapterDataBundle,
    AdapterProtocol,
    AuxStreamUpdate,
    ResolutionLiteral,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from naughty.strategy import StrategyPlan

_NY = ZoneInfo("America/New_York")


def _ts_ny(y: int, mo: int, d: int, h: int, mi: int, sec: int = 0) -> int:
    return int(datetime(y, mo, d, h, mi, sec, tzinfo=_NY).astimezone(UTC).timestamp() * 1e9)


def _ts_utc(y: int, mo: int, d: int, h: int, mi: int, sec: int = 0) -> int:
    return int(datetime(y, mo, d, h, mi, sec, tzinfo=UTC).timestamp() * 1e9)


# --- 1. Pluggable Auxiliary Stream Registry, NaN Gating & Live Push ---


def test_stream_registry_and_ast_scoping() -> None:
    assert set(STANDARD_AUX_STREAMS) <= set(AUX_RESAMPLE_AGG)
    assert set(AUX_RESAMPLE_AGG) - set(STANDARD_AUX_STREAMS) == (
        {"funding_settlement"} | set(OXARCHIVE_EXTENDED_STREAMS)
    )
    assert AUX_RESAMPLE_AGG["funding_settlement"] == "sum"
    assert set(AUX_RESAMPLE_AGG.values()) <= {"sum", "last", "mean"}
    for name in STANDARD_AUX_STREAMS:
        leaf = getattr(nt, name)
        assert isinstance(leaf, StreamField) and leaf.name == name
        assert leaf.required_streams() == frozenset({name}) and nt.stream(name).structural_eq(leaf)

    custom = nt.stream("custom_gamma")
    assert isinstance(custom, StreamField)
    bound = custom["xyz:XYZ100"]
    assert bound.referenced_symbols() == frozenset({"xyz:XYZ100"})
    assert bound.structural_eq(custom.on("xyz:XYZ100"))
    assert bound.rebind_symbol("BTCUSDT").structural_eq(bound)

    expr_a = (nt.oi - nt.oi.lag(2)) / nt.l1_depth_usd.median(5)
    expr_b = (nt.stream("oi") - nt.stream("oi").lag(2)) / nt.stream("l1_depth_usd").median(5)
    assert expr_a.structural_eq(expr_b)
    assert expr_a.required_streams() == frozenset({"oi", "l1_depth_usd"})

    strat = (
        nt.Strategy("aux_cse")
        .long(enter=nt.all_of(expr_a > 0.0, nt.premium.tf("15m") > 0.0), exit=expr_b < 0.0)
        .size(pct_equity=0.1)
    )
    plan = strat.inspect(timeframe="3m")
    assert plan.required_streams == frozenset({"oi", "l1_depth_usd", "premium"})
    assert plan.timeframes == ("3m", "15m")


def test_aux_streams_nan_gating_and_htf_resampling() -> None:
    n = 30
    df = _make_bar_df(
        datetime(2026, 3, 2, 0, 0, tzinfo=UTC),
        n,
        step_minutes=3,
        aux_cols={
            "oi": [math.nan, math.nan, *[1000.0 + 10.0 * i for i in range(n - 2)]],
            "buy_vol": [float(i + 1) for i in range(n)],
            "l1_depth_usd": [120_000.0 + 1_000.0 * (i % 5) for i in range(n)],
            "custom_gamma": [math.nan] * 5 + [float(10 + i) for i in range(n - 5)],
            "funding_settlement": [0.0001 if (i % 5 in (1, 3)) else 0.0 for i in range(n)],
        },
    )
    strat = (
        nt.Strategy("aux_backtest")
        .long(
            enter=nt.all_of(nt.oi > 1050.0, nt.l1_depth_usd.median(5) >= 100_000.0),
            exit=nt.oi < 0.0,
        )
        .size(pct_equity=0.1)
        .watch(
            oi_val=nt.oi,
            oi_diff=nt.oi - nt.oi.lag(1),
            med_l1=nt.l1_depth_usd.median(5),
            bv_15m=nt.buy_vol.tf("15m"),
            oi_15m=nt.oi.tf("15m"),
            fsettle_15m=nt.stream("funding_settlement").tf("15m"),
            gamma_15m=nt.stream("custom_gamma").tf("15m"),
        )
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="BTCUSDT")
    w = res.watched()
    assert w.height == n
    assert math.isnan(float(w["oi_val"][0])) and math.isnan(float(w["oi_val"][1]))
    assert float(w["oi_val"][2]) == pytest.approx(1000.0)
    assert float(w["oi_diff"][3]) == pytest.approx(10.0)
    assert all(math.isnan(float(w["bv_15m"][i])) for i in range(4))
    assert all(math.isnan(float(w["oi_15m"][i])) for i in range(4))
    assert float(w["bv_15m"][4]) == pytest.approx(15.0)
    assert float(w["oi_15m"][4]) == pytest.approx(1020.0)
    assert math.isnan(float(w["gamma_15m"][4])) and float(w["gamma_15m"][9]) == pytest.approx(14.0)
    assert float(w["fsettle_15m"][4]) == pytest.approx(0.0002)
    assert res.diagnose()["trade_count"] >= 1


def test_live_aux_push_and_on_data_hook() -> None:
    strat = (
        nt.Strategy("live_aux").long(enter=nt.oi > 500.0, exit=nt.oi < 100.0).size(pct_equity=0.1)
    )
    compiled = nt.compile_strategy(strat, instruments=["BTCUSDT.BINANCE"], timeframe="1m")
    oi_col = compiled._tape.aux_name_to_col["oi"]

    compiled.naughty_set_aux("BTCUSDT", {"oi": 750.0, "unknown_stream": 99.0}, timeframe="1m")
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(750.0)
    assert len(compiled._live_aux_by_tf_sym[(0, 0)]) == 1

    compiled.on_data(AuxStreamUpdate(symbol="BTCUSDT", ts_event=123, values={"oi": 800.0}))
    assert compiled._live_aux_by_tf_sym[(None, 0)][oi_col] == pytest.approx(800.0)
    compiled.on_data(
        AuxStreamUpdate(symbol="BTCUSDT", ts_event=124, values={"oi": 825.0}, timeframe="1m")
    )
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(825.0)

    compiled.naughty_set_aux("UNKNOWN", {"oi": 1.0})
    compiled.naughty_set_aux("BTCUSDT", {"oi": 1.0}, timeframe="4h")
    compiled.on_data({"not": "an_aux_update"})
    assert compiled._live_aux_by_tf_sym[(0, 0)][oi_col] == pytest.approx(825.0)
    assert compiled._live_aux_by_tf_sym[(None, 0)][oi_col] == pytest.approx(800.0)

    # AuxStreamUpdate NT v2 CustomData registration, ts_init default, JSON & Arrow roundtrip
    upd = AuxStreamUpdate(symbol="BTCUSDT", ts_event=555, values={"oi": 900.0}, timeframe="1m")
    assert upd.ts_init == 555
    cd = CustomData(AUX_STREAM_DATA_TYPE, upd)
    assert cd.ts_event == 555 and cd.ts_init == 555
    assert cd.data == upd
    assert AuxStreamUpdate.from_json(upd.to_json()) == upd
    batch = upd.encode_record_batch_py([upd])
    assert AuxStreamUpdate.decode_record_batch_py({}, batch) == [upd]

    upd_explicit = AuxStreamUpdate("BTCUSDT", 555, {"oi": 1.0}, ts_init=600)
    assert upd_explicit.ts_init == 600


def test_aux_stream_update_edge_cases_catalog_and_registration_idempotency(
    tmp_path: Path,
) -> None:
    # register_custom_data_class is idempotent on repeated calls
    register_custom_data_class(AuxStreamUpdate)
    register_custom_data_class(AuxStreamUpdate)

    u_nan = AuxStreamUpdate(
        symbol="BTC",
        ts_event=1_700_000_000_000_000_000,
        values={"nan_v": math.nan, "pos_inf": math.inf, "neg_inf": -math.inf, "ok": 42.5},
        timeframe=None,
        ts_init=None,
    )
    assert u_nan.ts_init == u_nan.ts_event

    u_empty = AuxStreamUpdate(
        symbol="ETH",
        ts_event=1_700_000_060_000_000_000,
        values={},
        timeframe="1m",
        ts_init=1_700_000_060_000_000_001,
    )

    # JSON & CustomData JSON bytes roundtrip with NaN / inf / -inf / empty values
    u_nan_json = AuxStreamUpdate.from_json(u_nan.to_json().encode("utf-8"))
    assert math.isnan(u_nan_json.values["nan_v"])
    assert math.isinf(u_nan_json.values["pos_inf"]) and u_nan_json.values["pos_inf"] > 0
    assert math.isinf(u_nan_json.values["neg_inf"]) and u_nan_json.values["neg_inf"] < 0
    assert u_nan_json.values["ok"] == pytest.approx(42.5)
    assert AuxStreamUpdate.from_json(u_empty.to_json()) == u_empty

    cd_rt = CustomData.from_json_bytes(CustomData(AUX_STREAM_DATA_TYPE, u_nan).to_json_bytes())
    assert math.isnan(cd_rt.data.values["nan_v"])
    assert cd_rt.ts_event == u_nan.ts_event and cd_rt.ts_init == u_nan.ts_init

    # from_dict handles None / null values safely
    u_null = AuxStreamUpdate.from_dict({"symbol": "SOL", "ts_event": 100, "values": None})
    assert u_null == AuxStreamUpdate(symbol="SOL", ts_event=100, values={}, ts_init=100)

    # Empty & populated Arrow RecordBatch roundtrips via classmethod
    empty_batch = AuxStreamUpdate.encode_record_batch_py([])
    assert AuxStreamUpdate.decode_record_batch_py({}, empty_batch) == []

    # Full Nautilus ParquetDataCatalog write + query roundtrip
    cat_dir = tmp_path / "aux_cat"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    catalog.write_custom_data(
        [CustomData(AUX_STREAM_DATA_TYPE, u_nan), CustomData(AUX_STREAM_DATA_TYPE, u_empty)]
    )
    loaded = catalog.query_custom_data(NautilusDataType.Custom("AuxStreamUpdate"))
    assert len(loaded) == 2
    assert math.isnan(loaded[0].data.values["nan_v"])
    assert math.isinf(loaded[0].data.values["pos_inf"])
    assert loaded[1].data == u_empty


def test_streams_pyarrow_is_optional_and_lazy_imported(tmp_path: Path) -> None:
    cat_dir = tmp_path / "lazy_aux_cat"
    cat_dir.mkdir()

    # 1. With pyarrow installed: importing naughty.streams & compiling strategies must not load
    #    pyarrow eagerly, and catalog persistence still works lazily on first AuxStreamUpdate use.
    lazy_script = f"""
import sys
from nautilus_trader.model import CustomData, NautilusDataType
from nautilus_trader.persistence import ParquetDataCatalog
import naughty as nt
from naughty import streams
from naughty.streams import AUX_STREAM_DATA_TYPE, AuxStreamUpdate

assert "pyarrow" not in sys.modules
_ = nt.oi
strat = nt.Strategy("lazy_pa").long(enter=nt.oi > 500.0, exit=nt.oi < 100.0).size(pct_equity=0.5)
compiled = nt.compile_strategy(strat, instruments=["BTCUSDT.BINANCE"], timeframe="1h")
assert compiled is not None
assert "pyarrow" not in sys.modules

upd = AuxStreamUpdate(symbol="BTC", ts_event=1_700_000_000_000_000_000, values={{"oi": 900.0}})
catalog = ParquetDataCatalog({str(cat_dir)!r})
catalog.write_custom_data([CustomData(AUX_STREAM_DATA_TYPE, upd)])
loaded = catalog.query_custom_data(NautilusDataType.Custom("AuxStreamUpdate"))
assert len(loaded) == 1 and loaded[0].data == upd
assert "pyarrow" in sys.modules
"""
    proc_lazy = subprocess.run(
        [sys.executable, "-c", lazy_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lazy.returncode == 0, f"stdout:\n{proc_lazy.stdout}\nstderr:\n{proc_lazy.stderr}"

    # 2. Without pyarrow installed: streams import, full backtest, AuxStreamUpdate, and CustomData
    #    JSON roundtrip all work cleanly; Arrow batch encoding raises an actionable ImportError.
    blocked_script = """
import sys
from datetime import UTC, datetime, timedelta
from importlib.abc import MetaPathFinder

class BlockPyarrow(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pyarrow" or fullname.startswith("pyarrow."):
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        return None

sys.meta_path.insert(0, BlockPyarrow())

import polars as pl
from nautilus_trader.model import CustomData
import naughty as nt
from naughty.streams import AUX_STREAM_DATA_TYPE, AuxStreamUpdate

assert "pyarrow" not in sys.modules
_ = nt.oi

start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
df = pl.DataFrame({
    "timestamp": [start + timedelta(hours=i) for i in range(6)],
    "open": [100.0, 101.0, 102.0, 103.0, 102.0, 104.0],
    "high": [101.0, 102.0, 103.0, 104.0, 103.0, 105.0],
    "low": [99.0, 100.0, 101.0, 102.0, 101.0, 103.0],
    "close": [100.5, 101.5, 102.5, 103.5, 102.5, 104.5],
    "volume": [10.0] * 6,
    "oi": [100.0, 200.0, 600.0, 700.0, 50.0, 800.0],
})
strat = nt.Strategy("no_pa").long(enter=nt.oi > 500.0, exit=nt.oi < 100.0).size(pct_equity=0.5)
res = nt.run(strat, data=df, timeframe="1h", capital=10_000.0)
assert res.summary()
assert "pyarrow" not in sys.modules

upd = AuxStreamUpdate(symbol="BTC", ts_event=555, values={"oi": 900.0}, timeframe="1m")
assert AuxStreamUpdate.arrow_schema_py() is None
cd = CustomData(AUX_STREAM_DATA_TYPE, upd)
rt = CustomData.from_json_bytes(cd.to_json_bytes())
assert rt.data == upd

try:
    AuxStreamUpdate.encode_record_batch_py([upd])
except ImportError as exc:
    assert "pyarrow" in str(exc) and "naughty[pandas]" in str(exc)
else:
    raise AssertionError("Expected ImportError when pyarrow is unavailable")
assert "pyarrow" not in sys.modules
"""
    proc_blocked = subprocess.run(
        [sys.executable, "-c", blocked_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_blocked.returncode == 0, (
        f"stdout:\n{proc_blocked.stdout}\nstderr:\n{proc_blocked.stderr}"
    )


# --- 2. Complete v2 TA Suite in Backtest ---


def test_complete_ta_suite_in_backtest() -> None:
    df = _make_bar_df(datetime(2026, 4, 1, 0, 0, tzinfo=UTC), 60, step_minutes=5)
    bb0, bb1 = nt.ta.bbands(10, 2.0, ddof=0), nt.close.bbands(10, 2.0, ddof=1, ma="ema")
    kc_rust, kc_split, dc = (
        nt.ta.keltner(10, 1.5),
        nt.ta.keltner(10, 1.5, atr_period=5),
        nt.ta.donchian(10),
    )

    strat = (
        nt.Strategy("full_ta_v2")
        .long(
            enter=nt.all_of(
                nt.close.rma(5) > 0.0,
                nt.close.wma(5) > 0.0,
                nt.close.dema(5) > 0.0,
                nt.close.hma(5) > 0.0,
                nt.close.kama(5, 2, 10) > 0.0,
                nt.close.vwma(5) > 0.0,
                nt.close.ewma(span=5) > 0.0,
                nt.ta.ewma(nt.close, halflife=3.0) > 0.0,
                nt.ta.ewma(nt.close, com=2.0) > 0.0,
                nt.ta.atr(5, method="wilder") > 0.0,
                nt.ta.sma_atr(5) > 0.0,
                nt.ta.atr(5, method="ema") > 0.0,
                bb0.upper > bb0.middle,
                bb1.pct_b > -10.0,
                kc_rust.upper > kc_rust.lower,
                kc_split.upper > kc_split.lower,
                dc.upper >= dc.middle,
                nt.close.median(5) > 0.0,
                nt.volume.sum(5) > 0.0,
                nt.close.std(5, ddof=0) >= 0.0,
            ),
            exit=nt.close < 0.0,
        )
        .size(pct_equity=0.1)
        .watch(
            bb0_u=bb0.upper,
            bb1_u=bb1.upper,
            sma_atr5=nt.ta.sma_atr(5),
            hma5=nt.ta.hma(5),
            vwma5=nt.ta.vwma(5),
            dc_u=dc.upper,
            dc_m=dc.middle,
            dc_l=dc.lower,
            kc_mid=kc_rust.middle,
        )
    )
    last = nt.run(strat, data=df, timeframe="5m", symbol="ETHUSDT").watched().tail(1)
    for col in ("bb0_u", "bb1_u", "sma_atr5", "hma5", "vwma5", "dc_u", "dc_m", "dc_l", "kc_mid"):
        assert math.isfinite(float(last[col][0]))
    assert float(last["bb0_u"][0]) != pytest.approx(float(last["bb1_u"][0]))
    assert float(last["dc_m"][0]) == pytest.approx(
        0.5 * (float(last["dc_u"][0]) + float(last["dc_l"][0]))
    )


# --- 3. DST-Aware Session Clock & Session Flatten ---


def test_in_session_dst_aware_clock() -> None:
    clk = nt.in_session(
        tz="America/New_York",
        start="17:00",
        end="09:24",
        exclude=("16:00-17:00", ("02:00", "05:00")),
        sunday_start="18:00",
        skip_half_hour=True,
    )
    tf_ns = 3 * 60 * 1_000_000_000
    cases = [
        # Winter EST: skip_half_hour, window, Sunday open, half-open exclude, inclusive end
        (_ts_ny(2026, 1, 5, 17, 3), False),
        (_ts_ny(2026, 1, 5, 17, 6), True),
        (_ts_ny(2026, 1, 5, 16, 36), False),
        (_ts_ny(2026, 1, 4, 17, 36), False),
        (_ts_ny(2026, 1, 4, 18, 6), True),
        (_ts_ny(2026, 1, 6, 2, 0), False),
        (_ts_ny(2026, 1, 6, 2, 36), False),
        (_ts_ny(2026, 1, 6, 5, 6), True),
        (_ts_ny(2026, 1, 6, 9, 24), True),
        (_ts_ny(2026, 1, 6, 9, 27), False),
        # Summer EDT (UTC-4) & US DST spring-forward weekend (2026-03-08)
        (_ts_utc(2026, 7, 7, 13, 24), True),
        (_ts_utc(2026, 7, 7, 13, 27), False),
        (_ts_utc(2026, 3, 7, 14, 24), True),
        (_ts_utc(2026, 3, 7, 14, 27), False),
        (_ts_utc(2026, 3, 9, 13, 24), True),
        (_ts_utc(2026, 3, 9, 13, 27), False),
    ]
    for ts_ns, expected in cases:
        assert clk.evaluate_ts_ns(ts_ns, tf_ns) is expected

    # Spring-forward transition itself (02:00 EST -> 03:00 EDT) without sunday_start
    no_sun_clk = nt.in_session(
        tz="America/New_York", start="17:00", end="09:24", exclude=("02:00-05:00",)
    )
    assert no_sun_clk.evaluate_ts_ns(_ts_utc(2026, 3, 8, 6, 54), tf_ns) is True  # 01:54 EST
    assert no_sun_clk.evaluate_ts_ns(_ts_utc(2026, 3, 8, 7, 6), tf_ns) is False  # 03:06 EDT


def test_session_flatten_closes_position_at_bell() -> None:
    start_ny = datetime(2026, 3, 10, 8, 45, tzinfo=_NY).astimezone(UTC)
    df = _make_bar_df(start_ny, 20, step_minutes=3, prices=[100.0] * 20)
    strat = (
        nt.Strategy("bell_flatten")
        .long(enter=nt.in_session(tz="America/New_York", start="17:00", end="09:24"), exit=False)
        .size(qty=5.0)
        .session_flatten("09:30", tz="America/New_York")
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    trades = res.trades()
    assert res.diagnose()["session_flattens"] == 1 and trades.height == 1
    assert bool(trades["is_closed"][0]) is True
    close_dt_ny = datetime.fromtimestamp(int(trades["ts_closed"][0]) / 1e9, tz=UTC).astimezone(_NY)
    assert (close_dt_ny.hour, close_dt_ny.minute) == (9, 30)


def test_session_flatten_dst_rollover_and_mode_b() -> None:
    # Mode A: enter Sat 20:00 EST -> flatten Sun 2026-03-08 09:30 EDT (13:30 UTC, not 14:30 UTC)
    df_dst = _make_bar_df(
        datetime(2026, 3, 8, 0, 30, tzinfo=UTC), 30, step_minutes=30, prices=[100.0] * 30
    )
    strat_dst = (
        nt.Strategy("dst_rollover_flatten")
        .long(enter=nt.in_session(tz="America/New_York", start="19:30", end="21:00"), exit=False)
        .size(qty=2.0)
        .session_flatten("09:30", tz="America/New_York")
    )
    res_dst = nt.run(strat_dst, data=df_dst, timeframe="30m", symbol="XYZ100")
    trades_dst = res_dst.trades()
    assert res_dst.diagnose()["session_flattens"] == 1 and trades_dst.height == 1
    closed_utc = datetime.fromtimestamp(int(trades_dst["ts_closed"][0]) / 1e9, tz=UTC)
    closed_ny = closed_utc.astimezone(_NY)
    assert (closed_ny.month, closed_ny.day, closed_ny.hour, closed_ny.minute) == (3, 8, 9, 30)
    assert (closed_utc.hour, closed_utc.minute) == (13, 30)

    # Mode B: .session_flatten() flattens open portfolio position at the 09:30 ET bell
    df_b = _make_bar_df(
        datetime(2026, 3, 10, 9, 0, tzinfo=_NY).astimezone(UTC),
        15,
        step_minutes=3,
        prices=[100.0] * 15,
    )
    in_pre_bell = nt.in_session(tz="America/New_York", start="09:00", end="09:24")
    strat_b = (
        nt.Strategy("mode_b_bell_flatten")
        .weights(nt.when(in_pre_bell, 0.5).otherwise(0.0), every="15m")
        .session_flatten("09:30", tz="America/New_York")
    )
    assert (
        nt.run(strat_b, data=df_b, timeframe="3m", symbol="XYZ100").diagnose()["session_flattens"]
        == 1
    )


# --- 4. Dynamic Take-Profit & Spread/Stop-Slip Execution Costs ---


def test_mode_a_dynamic_take_profit() -> None:
    prices = [100.0, 100.0, 100.0, 95.0, 98.0, 102.0, 106.0, 107.0, 108.0, 112.0, 112.0, 112.0]
    df = _make_bar_df(
        datetime(2026, 3, 2, 0, 0, tzinfo=UTC), len(prices), step_minutes=3, prices=prices
    )
    strat = (
        nt.Strategy("dyn_tp_test")
        .long(enter=nt.close < 96.0, exit=False)
        .size(qty=10.0)
        .stop_loss(offset=10.0)
        .take_profit(at=nt.close.sma(3) + 1.0, dynamic=True)
    )
    res = nt.run(strat, data=df, timeframe="3m", symbol="XYZ100", venue="HYPERLIQUID_HIP3")
    assert res.diagnose()["tp_hits"] >= 1 and res.final_equity > res.initial_capital


def test_spread_and_stop_slip_offset_execution_costs() -> None:
    prices = [100.0, 100.0, 100.0, 100.0, 99.0, 85.0, 85.0]
    df = _make_bar_df(
        datetime(2026, 3, 2, 0, 0, tzinfo=UTC),
        len(prices),
        step_minutes=3,
        prices=prices,
        aux_cols={"spread": [2.0] * len(prices)},
    )
    s = (
        nt.Strategy("spread_slip_check")
        .long(enter=nt.close == 100.0)
        .size(qty=10.0)
        .stop_loss(offset=5.0)
    )
    eqs = [
        nt.run(
            s,
            data=df,
            timeframe="3m",
            symbol="XYZ100",
            venue="HYPERLIQUID_HIP3",
            fees=Fees(maker=0.0, taker=0.0, include_spread=inc_s, stop_slip_offset=slip),
        ).final_equity
        for inc_s, slip in ((False, 0.0), (True, 0.0), (True, 1.5))
    ]
    # 2 taker legs * 0.5 * spread(2.0) * qty(10.0) = 20.0; + 1 SL * 1.5 * 10.0 = 15.0
    assert (eqs[0] - eqs[1]) == pytest.approx(20.0, abs=1e-6)
    assert (eqs[1] - eqs[2]) == pytest.approx(15.0, abs=1e-6)


# --- 5. Adapter Protocol & Capability Validation ---


@dataclass(frozen=True)
class _StubAdapter:
    name: str
    streams: frozenset[str] = frozenset()
    support_tick: bool = False
    tradeable: bool = True
    symbols: frozenset[str] = frozenset({"xyz:XYZ100"})

    def capabilities(self) -> AdapterCapabilities:
        res: frozenset[ResolutionLiteral] = (
            frozenset({"bar", "tick"}) if self.support_tick else frozenset({"bar"})
        )
        return AdapterCapabilities(
            name=self.name,
            provides_ohlcv=True,
            provides_streams=self.streams,
            resolutions=res,
            tradeable=self.tradeable,
            symbols=self.symbols,
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol in self.symbols

    def load_backtest(
        self,
        plan: StrategyPlan,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe, symbols, start, end
        return None


def test_adapter_capability_validation_and_resolution_errors() -> None:
    bar_adapter = _StubAdapter("bar_derivs", streams=frozenset({"oi", "premium"}))
    tick_adapter = _StubAdapter(
        "tick_derivs", streams=frozenset({"oi", "premium"}), support_tick=True
    )
    no_oi_adapter = _StubAdapter("no_oi", streams=frozenset({"premium"}))
    tick_ref = _StubAdapter(
        "tick_ref", support_tick=True, tradeable=False, symbols=frozenset({"^VIX", "^VXN"})
    )
    assert isinstance(bar_adapter, AdapterProtocol) and not isinstance(object(), AdapterProtocol)

    with pytest.raises(InvalidExprError, match="at least one adapter"):
        nt.Strategy("empty_use").use()
    with pytest.raises(InvalidExprError, match="AdapterProtocol"):
        nt.Strategy("bad_use").use(object())
    assert nt.Strategy("dedup").use(bar_adapter, bar_adapter).use(bar_adapter).adapters == (
        bar_adapter,
    )

    strat_no_adapter = nt.Strategy("raw_aux").long(enter=nt.oi > 0.0).size(qty=1.0)
    assert any("oi" in w for w in strat_no_adapter.inspect(timeframe="3m").warnings)

    bad_strat = (
        nt.Strategy("missing_oi")
        .use(no_oi_adapter)
        .long(enter=nt.oi > 0.0, exit=nt.oi < 0.0)
        .size(qty=1.0)
    )
    with pytest.raises(CompilationError, match="oi"):
        bad_strat.inspect(timeframe="3m")

    tick_strat = (
        nt.Strategy("needs_tick")
        .use(bar_adapter)
        .long(
            enter=nt.oi > 0.0,
            exit=nt.oi < 0.0,
            order=nt.Order.limit(offset=1.0, post_only=True),
        )
        .size(qty=1.0)
    )
    # Bar-only tradable adapter or tick-capable ref-only adapter both fail tick requirement
    for bad in (
        tick_strat,
        tick_strat.use(tick_ref),
        nt.Strategy("force_tick")
        .use(bar_adapter)
        .resolution("tick")
        .long(enter=nt.oi > 0.0)
        .size(qty=1.0),
    ):
        with pytest.raises(CompilationError, match="tick"):
            bad.inspect(timeframe="3m")

    assert tick_strat.resolution("bar").inspect(timeframe="3m").min_resolution == "bar"
    assert tick_strat.use(tick_adapter).inspect(timeframe="3m").min_resolution == "tick"
