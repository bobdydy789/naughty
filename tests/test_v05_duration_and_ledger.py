"""Tests for v0.5.0 wall-clock duration parser, backtest anchoring, and SQLite WAL ledger."""

from __future__ import annotations

import csv
import importlib
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from nautilus_trader.common import DataActorConfig
from nautilus_trader.model import InstrumentId

import naughty as nt
from naughty import cli
from naughty.adapters.base import AdapterCapabilities, BaseAdapter
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.expr import InvalidExprError, parse_wall_duration_ns
from naughty.funding import FundingSettlementRecord
from naughty.live import (
    LEDGER_FILENAME,
    LiveLedger,
    LiveLedgerObserver,
    LiveLedgerReader,
    StateDirLock,
    StateDirLockError,
    _JsonlEventLogger,
    _LiveAuxBridgeActor,
    load_run_manifest,
    mark_manifest_started,
)
from naughty.runner.data import _prepare_dataset
from naughty.runner.session import execute_nautilus_backtest
from naughty.runner.venues import Fees, resolve_venue_spec
from naughty.streams import AdapterDataBundle
from naughty.ta import sma

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch

_NS_PER_SEC = 1_000_000_000
_NS_PER_HOUR = 3_600 * _NS_PER_SEC
_NS_PER_DAY = 86_400 * _NS_PER_SEC


def _make_hourly_df(
    start_dt: datetime,
    n_bars: int,
    *,
    prices: list[float] | None = None,
) -> pl.DataFrame:
    ts = [start_dt + timedelta(hours=i) for i in range(n_bars)]
    closes = (
        prices
        if prices is not None
        else [100.0 + float(i % 12) + (0.5 if i % 3 == 0 else -0.25) for i in range(n_bars)]
    )
    return pl.DataFrame(
        {
            "timestamp": ts,
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [100.0] * n_bars,
        }
    )


class _RecordingAdapter(BaseAdapter):
    _name = "recording_dur_adapter"

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df
        self.seen_bounds: list[tuple[str | None, str | None]] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            tradeable=True,
            symbols=frozenset({"BTC"}),
        )

    def load_backtest(
        self,
        plan: object | None,
        *,
        timeframe: str,
        symbols: object = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle:
        del plan, timeframe, symbols
        self.seen_bounds.append((start, end))
        return AdapterDataBundle(
            bars={"BTC": {"1h": self._df}},
            tradeable_symbols=frozenset({"BTC"}),
        )


# ---------------------------------------------------------------------------
# 1. Shared Wall-Clock Duration Parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected_ns"),
    [
        ("1s", _NS_PER_SEC),
        ("45s", 45 * _NS_PER_SEC),
        ("30m", 30 * 60 * _NS_PER_SEC),
        ("24h", 24 * _NS_PER_HOUR),
        ("7d", 7 * _NS_PER_DAY),
        ("2w", 14 * _NS_PER_DAY),
        ("1d12h", _NS_PER_DAY + 12 * _NS_PER_HOUR),
        ("2h30m", 2 * _NS_PER_HOUR + 30 * 60 * _NS_PER_SEC),
        (" 1w2d3h4m5s ", (9 * 86_400 + 3 * 3_600 + 4 * 60 + 5) * _NS_PER_SEC),
        (timedelta(days=1, hours=6), _NS_PER_DAY + 6 * _NS_PER_HOUR),
    ],
)
def test_parse_wall_duration_ns_valid(spec: str | timedelta, expected_ns: int) -> None:
    assert parse_wall_duration_ns(spec) == expected_ns


@pytest.mark.parametrize(
    "bad_spec",
    [
        "",
        "   ",
        "0s",
        "0d",
        "1d0h",
        "-1d",
        "-30m",
        "10b",
        "100ms",
        "1.5h",
        "1d2d",
        "1d 12h",
        "abc",
        timedelta(0),
        timedelta(seconds=-10),
        123,
        True,
    ],
)
def test_parse_wall_duration_ns_rejects_invalid(bad_spec: Any) -> None:
    with pytest.raises(InvalidExprError):
        parse_wall_duration_ns(bad_spec)


# ---------------------------------------------------------------------------
# 2. Backtest & Sweep Duration Anchoring + HTF Slicing Order
# ---------------------------------------------------------------------------


def test_run_duration_modes_and_htf_slicing_order(monkeypatch: MonkeyPatch) -> None:
    t0 = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)
    df = _make_hourly_df(t0, n_bars=96)  # 4 full days: Aug 1 00:00 .. Aug 4 23:00

    strat = (
        nt.Strategy("dur_htf")
        .long(
            enter=(nt.close > sma(nt.close, 4)) & (nt.close.tf("4h") > 0.0),
            exit=nt.close < sma(nt.close, 4),
        )
        .size(pct_equity=0.5)
    )

    # All three of start, end, duration rejected
    with pytest.raises(InvalidExprError, match="Cannot specify all three"):
        nt.run(
            strat,
            data=df,
            timeframe="1h",
            symbol="BTC",
            start="2026-08-01",
            end="2026-08-04",
            duration="1d",
        )

    # start + duration == [start, start + duration]
    res_sd = nt.run(
        strat, data=df, timeframe="1h", symbol="BTC", start="2026-08-02T00:00:00Z", duration="1d12h"
    )
    res_sd_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-02T00:00:00Z",
        end="2026-08-03T12:00:00Z",
    )
    assert res_sd.equity_curve().equals(res_sd_ref.equity_curve())

    # end + duration == [end - duration, end]
    res_ed = nt.run(
        strat, data=df, timeframe="1h", symbol="BTC", end="2026-08-04T00:00:00Z", duration="24h"
    )
    res_ed_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-03T00:00:00Z",
        end="2026-08-04T00:00:00Z",
    )
    assert res_ed.equity_curve().equals(res_ed_ref.equity_curve())

    # duration alone on offline local dataset anchors to dataset max_ts (Aug 4 23:00)
    res_local = nt.run(strat, data=df, timeframe="1h", symbol="BTC", duration="24h")
    res_local_ref = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        start="2026-08-03T23:00:00Z",
        end="2026-08-04T23:00:00Z",
    )
    assert res_local.equity_curve().equals(res_local_ref.equity_curve())

    # Verify HTF resampling occurred strictly AFTER trailing duration slice
    ds = _prepare_dataset(
        df,
        timeframe="1h",
        required_timeframes=("1h", "4h"),
        venue_spec=resolve_venue_spec("HYPERLIQUID_PERP"),
        symbol="BTC",
        duration="24h",
    )
    base_ts = ds.bars_by_symbol_tf["BTC"]["1h"].ts_event
    htf_ts = ds.bars_by_symbol_tf["BTC"]["4h"].ts_event
    assert int(htf_ts[0]) >= int(base_ts[0])
    assert int(htf_ts[-1]) <= int(base_ts[-1])

    # duration alone on adapter-backed backtest (data=None) anchors end to now(UTC)
    fixed_now = datetime(2026, 8, 4, 23, 0, tzinfo=UTC)
    fixed_now_ns = int(fixed_now.timestamp()) * _NS_PER_SEC
    monkeypatch.setattr("naughty.runner.data._utc_now_ns", lambda: fixed_now_ns)

    adapter = _RecordingAdapter(df)
    ad_strat = (
        nt.Strategy("dur_adapter")
        .use(adapter)
        .long(enter=nt.close > sma(nt.close, 4), exit=nt.close < sma(nt.close, 4))
        .size(pct_equity=0.5)
    )
    nt.run(ad_strat, timeframe="1h", symbol="BTC", duration="1d12h")
    assert adapter.seen_bounds == [("2026-08-03T11:00:00+00:00", "2026-08-04T23:00:00+00:00")]


def test_cli_flag_contracts_no_days_no_run_duration(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--quiet"]) == 0
    strat_file = proj / "strategies" / "ema_cross.py"

    # --days does not exist anywhere
    for argv in (
        ["backtest", str(strat_file), "--days", "7"],
        ["run", "paper", str(strat_file), "--days", "7"],
        ["report", str(tmp_path), "--days", "7"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
        capsys.readouterr()

    # --duration does NOT exist on run paper / run live
    for mode in ("paper", "live"):
        with pytest.raises(SystemExit) as exc:
            cli.main(["run", mode, str(strat_file), "--duration", "1h"])
        assert exc.value.code == 2
        capsys.readouterr()

    # backtest --duration works on offline starter dataset
    assert cli.main(["backtest", str(strat_file), "--duration", "5d", "--quiet"]) == 0
    # backtest rejects all 3 of start + end + duration with exit code 2
    assert (
        cli.main(
            [
                "backtest",
                str(strat_file),
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-10",
                "--duration",
                "5d",
            ]
        )
        == 2
    )
    capsys.readouterr()
    # backtest rejects invalid / bar-based duration with exit code 2
    assert cli.main(["backtest", str(strat_file), "--duration", "10b"]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 3. SQLite WAL Ledger: PRAGMAs, Concurrency, PnL/Commission/Funding Math, CSV
# ---------------------------------------------------------------------------


def test_ledger_wal_pragmas_and_concurrent_readers(tmp_path: Path) -> None:
    db_path = tmp_path / LEDGER_FILENAME
    with LiveLedger(db_path) as writer:
        conn = sqlite3.connect(str(db_path))
        try:
            assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 1
        finally:
            conn.close()

        writer.record_session_start(
            run_name="wal-test",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=1_000 * _NS_PER_SEC,
        )

        errors: list[Exception] = []
        stop = threading.Event()

        def _writer_loop() -> None:
            try:
                for i in range(1, 51):
                    ts = (1_000 + i) * _NS_PER_SEC
                    writer.record_equity_snapshot(ts_event=ts, equity=10_000.0 + float(i))
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        def _reader_loop() -> None:
            try:
                while not stop.is_set():
                    with LiveLedgerReader(db_path) as rdr:
                        rep = rdr.query_report()
                        assert rep.meta is not None
                        assert rep.summary.capital == pytest.approx(10_000.0)
            except Exception as exc:
                errors.append(exc)

        t_w = threading.Thread(target=_writer_loop)
        t_r = threading.Thread(target=_reader_loop)
        t_w.start()
        t_r.start()
        t_w.join()
        t_r.join()
        assert not errors


def test_ledger_observer_nautilus_pnl_and_commission_zero_double_count(tmp_path: Path) -> None:
    """Attach LiveLedgerObserver on a real Nautilus engine run with fees and scale-out."""
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    prices = (
        [100.0] * 5
        + [110.0] * 3
        + [120.0] * 3
        + [130.0] * 3
        + [100.0] * 4
        + [115.0] * 3
        + [95.0] * 3
    )
    df = _make_hourly_df(t0, n_bars=len(prices), prices=prices)

    strat = (
        nt.Strategy("ledger_parity")
        .long(enter=nt.close >= 110.0, exit=nt.close <= 105.0)
        .size(qty=2.0)
        .scale_out(fraction=0.5, target=nt.PriceRule.from_kwargs(at=120.0))
    )
    vspec = resolve_venue_spec("HYPERLIQUID_PERP", fees=Fees(maker=-0.0001, taker=0.001))
    ds = _prepare_dataset(
        df, timeframe="1h", required_timeframes=("1h",), venue_spec=vspec, symbol="BTC"
    )
    compiled = strat.compile(instruments=ds.instrument_id_strs, timeframe="1h")

    db_path = tmp_path / LEDGER_FILENAME
    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="parity",
            mode="paper",
            strategy_name=strat.name,
            trader_id="NAUGHTY-PAPER",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=int(t0.timestamp()) * _NS_PER_SEC,
        )
        obs = LiveLedgerObserver(
            ledger,
            symbol_by_inst_id={InstrumentId.from_str(ds.instrument_id_strs["BTC"]): "BTC"},
        )
        compiled.naughty_set_observer(obs)
        res = execute_nautilus_backtest(
            compiled, dataset=ds, capital=10_000.0, settle_funding=False
        )
        ledger.record_session_stop(
            stopped_at_ns=int((t0 + timedelta(hours=len(prices))).timestamp()) * _NS_PER_SEC
        )

    bt_trades = res.trades()
    assert bt_trades.height == 2

    with LiveLedgerReader(db_path) as rdr:
        rep = rdr.query_report()
        assert len(rep.positions) == 0
        assert len(rep.trades) == 2
        assert (
            len(rep.fills) == 5
        )  # RT1: open + scale_out + close (3 fills), RT2: open + close (2 fills)

        # Verify exact PnL & commission parity with Nautilus BacktestResult (zero double-counting!)
        trades_chron = list(reversed(rep.trades))
        for tr, bt_row in zip(trades_chron, bt_trades.iter_rows(named=True), strict=True):
            assert tr.realized_pnl == pytest.approx(float(bt_row["realized_pnl"]), abs=1e-6)
            assert tr.net_pnl == pytest.approx(tr.realized_pnl, abs=1e-12)
            assert tr.commission == pytest.approx(float(bt_row["commission"]), abs=1e-6)
            assert tr.gross_pnl - tr.commission == pytest.approx(tr.net_pnl, abs=1e-9)

        assert rep.summary.fees == pytest.approx(sum(t.commission for t in rep.trades), abs=1e-6)
        assert rep.summary.realized_pnl == pytest.approx(res.final_equity - 10_000.0, abs=1e-4)
        assert rep.summary.net_pnl == pytest.approx(res.final_equity - 10_000.0, abs=1e-4)
        assert rep.summary.equity == pytest.approx(res.final_equity, abs=1e-4)


def test_ledger_mtm_funding_window_slicing_and_csv_export(tmp_path: Path) -> None:
    db_path = tmp_path / LEDGER_FILENAME
    t0 = 1_700_000_000 * _NS_PER_SEC

    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="window-demo",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC", "ETH"),
            initial_capital=50_000.0,
            started_at_ns=t0,
        )
        # Trade 1 at t0 + 1h (outside last 24h window when anchored at t0 + 48h)
        ledger.record_fill(
            event_id="ev-1",
            trade_id="tr-1",
            client_order_id="o-1",
            venue_order_id="v-1",
            position_id="BTC-POS",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="BUY",
            order_type="MARKET",
            liquidity_side="TAKER",
            qty=1.0,
            price=100.0,
            commission=1.0,
            commission_currency="USDC",
            ts_event=t0 + 1 * _NS_PER_HOUR,
        )
        ledger.close_position(
            position_id="BTC-POS",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="LONG",
            qty=1.0,
            avg_px_open=100.0,
            avg_px_close=150.0,
            realized_pnl=49.0,  # gross 50 - 1 comm
            commission=1.0,
            ts_opened=t0 + 1 * _NS_PER_HOUR,
            ts_closed=t0 + 2 * _NS_PER_HOUR,
        )
        ledger.record_funding(
            FundingSettlementRecord(
                seq=1,
                ts_event=t0 + 2 * _NS_PER_HOUR,
                symbol="BTC",
                rate=0.0001,
                signed_qty=1.0,
                mark_price=150.0,
                cashflow=-10.0,
                attributed_via_snapshot=False,
            )
        )
        ledger.record_equity_snapshot(ts_event=t0 + 2 * _NS_PER_HOUR, equity=50_039.0)

        # Trade 2 at t0 + 40h (inside last 24h window)
        ledger.record_fill(
            event_id="ev-2",
            trade_id="tr-2",
            client_order_id="o-2",
            venue_order_id="v-2",
            position_id="BTC-POS",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="SELL",
            order_type="MARKET",
            liquidity_side="TAKER",
            qty=2.0,
            price=200.0,
            commission=2.0,
            commission_currency="USDC",
            ts_event=t0 + 38 * _NS_PER_HOUR,
        )
        ledger.close_position(
            position_id="BTC-POS",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="SHORT",
            qty=2.0,
            avg_px_open=200.0,
            avg_px_close=210.0,
            realized_pnl=-22.0,  # gross -20 - 2 comm
            commission=2.0,
            ts_opened=t0 + 38 * _NS_PER_HOUR,
            ts_closed=t0 + 40 * _NS_PER_HOUR,
        )
        ledger.record_funding(
            FundingSettlementRecord(
                seq=2,
                ts_event=t0 + 40 * _NS_PER_HOUR,
                symbol="ETH",
                rate=0.0002,
                signed_qty=-1.0,
                mark_price=3000.0,
                cashflow=5.0,
                attributed_via_snapshot=False,
            )
        )

        # Open SHORT ETH position marked to market
        ledger.upsert_position(
            position_id="ETH-POS",
            instrument_id="ETH-USD-PERP.HYPERLIQUID",
            symbol="ETH",
            side="SHORT",
            qty=1.0,
            signed_qty=-1.0,
            avg_px_open=3000.0,
            mark_px=3000.0,
            realized_pnl=-1.5,
            commission=1.5,
            ts_opened=t0 + 42 * _NS_PER_HOUR,
            ts_updated=t0 + 42 * _NS_PER_HOUR,
        )
        updated = ledger.update_mark_prices({"ETH": 2900.0}, ts_updated=t0 + 46 * _NS_PER_HOUR)
        assert updated == 1
        ledger.record_equity_snapshot(ts_event=t0 + 46 * _NS_PER_HOUR, equity=50_120.5)
        ledger.record_equity_snapshot(ts_event=t0 + 48 * _NS_PER_HOUR, equity=50_020.5)
        ledger.record_session_stop(stopped_at_ns=t0 + 48 * _NS_PER_HOUR)

    with LiveLedgerReader(db_path) as rdr:
        full = rdr.query_report()
        assert full.summary.closed_trades == 2
        assert full.summary.winning_trades == 1
        assert full.summary.losing_trades == 1
        assert full.summary.win_rate == pytest.approx(0.5)
        assert full.summary.profit_factor == pytest.approx(49.0 / 22.0)
        assert full.summary.unrealized_pnl == pytest.approx(100.0)  # SHORT 1 from 3000 -> 2900
        assert full.summary.funding_pnl == pytest.approx(-5.0)
        assert full.positions[0].notional == pytest.approx(2900.0)
        assert full.positions[0].unrealized_pnl_pct == pytest.approx(100.0 / 3000.0)

        # Trailing 24h window anchored at stopped_at (t0 + 48h) -> [t0 + 24h, t0 + 48h]
        # Includes closed Trade 2 (-22.0) AND open ETH position opened at t0+42h (-1.5)
        win = rdr.query_report(duration_ns=24 * _NS_PER_HOUR)
        assert win.summary.closed_trades == 1
        assert win.summary.realized_pnl == pytest.approx(-23.5)
        assert win.summary.funding_pnl == pytest.approx(5.0)
        assert win.summary.fees == pytest.approx(2.0)
        assert win.summary.max_drawdown == pytest.approx(100.0 / 50_120.5, rel=1e-6)

        csv_dir = tmp_path / "csv_out"
        exported = rdr.export_csv(csv_dir, duration_ns=24 * _NS_PER_HOUR)
        assert set(exported.keys()) == {"summary", "positions", "trades", "fills", "equity"}
        for path in exported.values():
            assert path.is_file()
        with exported["trades"].open(encoding="utf-8") as fh:
            trade_rows = list(csv.DictReader(fh))
        assert len(trade_rows) == 1
        assert float(trade_rows[0]["net_pnl"]) == pytest.approx(-22.0)


def test_ledger_window_pre_window_drawdown_baseline_and_empty_snapshots(tmp_path: Path) -> None:
    db_path = tmp_path / LEDGER_FILENAME
    t0 = 1_700_000_000 * _NS_PER_SEC

    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="dd-window",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC", "ETH"),
            initial_capital=80_000.0,
            started_at_ns=t0,
        )
        # Pre-window equity rises to $100,000 at t0 + 10h
        ledger.record_equity_snapshot(ts_event=t0 + 10 * _NS_PER_HOUR, equity=100_000.0)
        # In-window first snapshot drops to $90,000 at t0 + 26h (10% drawdown from pre-window $100k)
        ledger.record_equity_snapshot(ts_event=t0 + 26 * _NS_PER_HOUR, equity=90_000.0)
        # Open position opened BEFORE window (t0 + 5h): realized_pnl excluded from 24h window
        ledger.upsert_position(
            position_id="OLD-POS",
            instrument_id="BTC-USD-PERP.HYPERLIQUID",
            symbol="BTC",
            side="LONG",
            qty=1.0,
            signed_qty=1.0,
            avg_px_open=50_000.0,
            mark_px=50_000.0,
            realized_pnl=-50.0,
            commission=50.0,
            ts_opened=t0 + 5 * _NS_PER_HOUR,
            ts_updated=t0 + 26 * _NS_PER_HOUR,
        )
        # Open position opened INSIDE window (t0 + 25h): its realized_pnl MUST count in 24h window
        ledger.upsert_position(
            position_id="NEW-POS",
            instrument_id="ETH-USD-PERP.HYPERLIQUID",
            symbol="ETH",
            side="LONG",
            qty=1.0,
            signed_qty=1.0,
            avg_px_open=3_000.0,
            mark_px=3_000.0,
            realized_pnl=-10.0,
            commission=10.0,
            ts_opened=t0 + 25 * _NS_PER_HOUR,
            ts_updated=t0 + 26 * _NS_PER_HOUR,
        )
        ledger.record_session_stop(stopped_at_ns=t0 + 36 * _NS_PER_HOUR)

    with LiveLedgerReader(db_path) as rdr:
        # 24h window: [t0 + 12h, t0 + 36h] -> pre-window baseline is $100,000 at t0 + 10h
        win = rdr.query_report(duration_ns=24 * _NS_PER_HOUR)
        assert win.summary.max_drawdown == pytest.approx(0.10)
        assert win.summary.realized_pnl == pytest.approx(-10.0)
        assert win.summary.realized_pnl_pct == pytest.approx(-10.0 / 100_000.0)

        # Narrow 2h window [t0 + 34h, t0 + 36h] with no snapshots -> equity uses prior $90k
        empty_win = rdr.query_report(duration_ns=2 * _NS_PER_HOUR)
        assert len(empty_win.equity_snapshots) == 0
        assert empty_win.summary.equity == pytest.approx(90_000.0)


def test_bridge_multi_symbol_mark_mtm_no_starvation(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    eth_iid = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    t0 = 1_700_000_000 * _NS_PER_SEC

    with LiveLedger.for_state_dir(tmp_path) as ledger:
        ledger.record_session_start(
            run_name="multi-mtm",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC", "ETH"),
            initial_capital=10_000.0,
            started_at_ns=t0,
        )
        for pid, iid, sym, px in (
            ("P-BTC", btc_iid, "BTC", 50_000.0),
            ("P-ETH", eth_iid, "ETH", 3_000.0),
        ):
            ledger.upsert_position(
                position_id=pid,
                instrument_id=str(iid),
                symbol=sym,
                side="LONG",
                qty=1.0,
                signed_qty=1.0,
                avg_px_open=px,
                mark_px=px,
                realized_pnl=0.0,
                commission=0.0,
                ts_opened=t0,
                ts_updated=t0,
            )

        bridge = _LiveAuxBridgeActor(DataActorConfig())
        bridge.configure(
            compiled_strategy=SimpleNamespace(),
            symbol_by_inst_id={btc_iid: "BTC", eth_iid: "ETH"},
            hl_adapter=Hyperliquid(hip3=False),
            tradfi_adapters=(),
            event_logger=_JsonlEventLogger(None),
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-PAPER",
            timeframe="1m",
            traded_symbols=("BTC", "ETH"),
            reference_symbols=(),
            ledger=ledger,
        )
        # Seed stale last_prices as warmup would (without quotes/trades)
        bridge.last_prices.update({"BTC": 50_000.0, "ETH": 3_000.0})

        clock = [100.0]
        bridge_mod = importlib.import_module("naughty.live.bridge")
        monkeypatch.setattr(bridge_mod.time, "monotonic", lambda: clock[0])

        def _mk(iid: InstrumentId, val: float, ts: int) -> Any:
            return SimpleNamespace(
                instrument_id=iid,
                value=SimpleNamespace(as_double=lambda v=val: v),
                ts_event=ts,
            )

        # BTC fires at t=100.0 (flushes immediately since _last_mark_sync_mono == 0)
        bridge.on_mark_price(_mk(btc_iid, 51_000.0, t0 + _NS_PER_SEC))
        # ETH fires at t=100.2 (throttled, buffered in _dirty_marks)
        clock[0] = 100.2
        bridge.on_mark_price(_mk(eth_iid, 3_200.0, t0 + 2 * _NS_PER_SEC))
        # Busy BTC fires again at t=101.1 -> MUST flush BOTH BTC and buffered ETH!
        clock[0] = 101.1
        bridge.on_mark_price(_mk(btc_iid, 51_500.0, t0 + 3 * _NS_PER_SEC))

        with LiveLedgerReader(ledger.path) as rdr:
            by_sym = {p.symbol: p for p in rdr.positions()}
            assert by_sym["BTC"].mark_px == pytest.approx(51_500.0)
            assert by_sym["ETH"].mark_px == pytest.approx(3_200.0)

        # Further mark update flushed by _sync_ledger_mtm even without quotes/trades
        clock[0] = 101.2
        bridge.on_mark_price(_mk(eth_iid, 3_300.0, t0 + 4 * _NS_PER_SEC))
        bridge._sync_ledger_mtm(t0 + 4 * _NS_PER_SEC, record_snapshot=False)
        with LiveLedgerReader(ledger.path) as rdr:
            by_sym = {p.symbol: p for p in rdr.positions()}
            assert by_sym["ETH"].mark_px == pytest.approx(3_300.0)


def test_paper_auto_creates_ledger_and_hooks_observer(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeHandle:
        def stop(self) -> None:
            pass

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            captured["bridge"] = actor

        def add_strategy(self, strat: Any) -> None:
            captured["strategy"] = strat

        def handle(self) -> _FakeHandle:
            return _FakeHandle()

        def run(self) -> None:
            pass

        def dispose(self) -> None:
            pass

    class _FakeBuilder:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_a, **_kw: self

        def build(self) -> _FakeNode:
            return _FakeNode()

    class _FakeLiveNode:
        @staticmethod
        def builder(*_args: Any, **_kwargs: Any) -> _FakeBuilder:
            return _FakeBuilder()

    monkeypatch.setattr(importlib.import_module("naughty.live"), "LiveNode", _FakeLiveNode)
    strat = nt.Strategy("auto_ledger").long(enter=nt.close > 0.0).size(qty=1.0)
    state_dir = tmp_path / "paper_run"

    live_res = nt.paper(
        strat,
        timeframe="1m",
        symbol="BTC",
        capital=25_000.0,
        state_dir=state_dir,
        run_name="custom-run-slug",
        _manifest_target="strategies/auto.py",
    )
    assert live_res.ledger_path == state_dir / LEDGER_FILENAME
    assert live_res.ledger_path is not None and live_res.ledger_path.is_file()
    assert isinstance(captured["strategy"]._observer, LiveLedgerObserver)
    assert captured["bridge"]._ledger is not None

    with LiveLedgerReader(state_dir / LEDGER_FILENAME) as rdr:
        meta = rdr.meta()
        assert meta is not None
        assert meta.run_name == "custom-run-slug"
        assert meta.mode == "paper"
        assert meta.strategy_name == "auto_ledger"
        assert meta.initial_capital == pytest.approx(25_000.0)
        assert meta.stopped_at_ns is not None

    # Conflicting process targeting an actively locked state_dir MUST NOT clobber run.json!
    locked_dir = tmp_path / "locked_run"
    with StateDirLock(locked_dir):
        mark_manifest_started(
            state_dir=locked_dir,
            name="active-owner",
            mode="paper",
            strategy_name="auto_ledger",
            target="owner.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=424242,
        )
        with pytest.raises(StateDirLockError):
            nt.paper(
                strat,
                timeframe="1m",
                symbol="BTC",
                state_dir=locked_dir,
                run_name="intruder",
                _manifest_target="intruder.py",
            )
        preserved = load_run_manifest(locked_dir)
        assert preserved is not None
        assert preserved.name == "active-owner"
        assert preserved.pid == 424242
        assert preserved.stopped_at_utc is None
