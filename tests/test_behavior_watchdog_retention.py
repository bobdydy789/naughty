"""Behavioral tests for systemd watchdogs, stale-feed tripwire, and log/ledger retention."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.config import DataActorConfig
from nautilus_trader.model import InstrumentId

import naughty as nt
from naughty import cli as naughty_cli
from naughty.live.bridge import _LiveAuxBridgeActor
from naughty.live.ledger import (
    DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
    LiveLedger,
    LiveLedgerReader,
)
from naughty.live.service import (
    CommandResult,
    ServiceError,
    _read_new_complete_lines,
    build_service_exec_start,
    follow_events_log,
    install_and_start_service,
    read_events_log,
    render_systemd_unit,
    stop_run,
)
from naughty.live.state import _JsonlEventLogger
from naughty.live.watchdog import (
    DEFAULT_STALE_FEED_MIN_SECS,
    DEFAULT_WATCHDOG_SECS,
    StaleFeedError,
    SystemdNotifier,
    resolve_equity_snapshot_interval_secs,
    resolve_stale_feed_timeout_secs,
)

_SEC_NS = 1_000_000_000
_MIN_NS = 60 * _SEC_NS
_HOUR_NS = 3_600 * _SEC_NS
_DAY_NS = 86_400 * _SEC_NS
_BTC_IID = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")


class _LivenessBridgeHarness(_LiveAuxBridgeActor):
    """Minimal harness exposing clock/cache stubs for liveness & snapshot unit tests."""

    def __init__(self) -> None:
        super().__init__(DataActorConfig())
        self.timers: list[tuple[str, int, Any]] = []
        self.canceled_timers: list[str] = []
        self.clock_ts_ns: int = 1_700_000_000 * _SEC_NS
        self.subscribed_bars: list[Any] = []

    @property
    def cache(self) -> Any:
        return SimpleNamespace(
            instrument=lambda _iid: True,
            positions_open=list,
        )

    @property
    def clock(self) -> Any:
        return SimpleNamespace(
            timestamp_ns=lambda: self.clock_ts_ns,
            set_time_alert_ns=lambda *, name, alert_time_ns, callback: None,
            set_timer_ns=lambda *, name, interval_ns, callback: self.timers.append(
                (name, interval_ns, callback)
            ),
            cancel_timer=self.canceled_timers.append,
        )

    def subscribe_bars(self, bar_type: Any, *args: Any, **kwargs: Any) -> None:
        self.subscribed_bars.append(bar_type)

    def subscribe_quotes(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subscribe_trades(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subscribe_mark_prices(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subscribe_index_prices(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subscribe_funding_rates(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subscribe_data(self, *args: Any, **kwargs: Any) -> None:
        pass


def _bind_unix_dgram(tmp_path: Path, name: str = "notify.sock") -> tuple[socket.socket, Path]:
    # Keep Unix socket path short (<108 bytes) by using /tmp if tmp_path is long.
    sock_path = tmp_path / name
    if len(str(sock_path)) > 95:
        sock_path = Path(f"/tmp/nt-wd-{os.getpid()}-{time.monotonic_ns()}.sock")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(str(sock_path))
    sock.settimeout(1.0)
    return sock, sock_path


def _recv_all_dgrams(sock: socket.socket) -> list[str]:
    received: list[str] = []
    sock.setblocking(False)
    while True:
        try:
            data = sock.recv(4096)
        except BlockingIOError:
            break
        received.append(data.decode("utf-8"))
    sock.settimeout(1.0)
    return received


# ---------------------------------------------------------------------------
# SystemdNotifier & Duration Resolution
# ---------------------------------------------------------------------------


def test_systemd_notifier_unix_dgram_and_env_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock, sock_path = _bind_unix_dgram(tmp_path)
    try:
        monkeypatch.setenv("NOTIFY_SOCKET", str(sock_path))
        monkeypatch.setenv("WATCHDOG_USEC", "30000000")
        monkeypatch.setenv("WATCHDOG_PID", str(os.getpid()))

        notifier = SystemdNotifier()
        assert notifier.enabled is True
        assert notifier.watchdog_usec == 30_000_000
        assert notifier.watchdog_secs == pytest.approx(30.0)
        assert notifier.watchdog_ping_interval_secs == pytest.approx(10.0)

        assert notifier.notify_ready(status="Running\nbot\r1") is True
        assert notifier.notify_watchdog(status="Healthy bars=10") is True
        assert notifier.notify_status("Warmup done") is True
        assert notifier.notify_stopping(status="Stopping (stale_feed)") is True

        msgs = _recv_all_dgrams(sock)
        assert msgs == [
            "READY=1\nSTATUS=Running bot 1",
            "WATCHDOG=1\nSTATUS=Healthy bars=10",
            "STATUS=Warmup done",
            "STOPPING=1\nSTATUS=Stopping (stale_feed)",
        ]

        # Mismatched WATCHDOG_PID disables watchdog interval while keeping socket active.
        monkeypatch.setenv("WATCHDOG_PID", str(os.getpid() + 99_999))
        other_pid = SystemdNotifier()
        assert other_pid.enabled is True
        assert other_pid.watchdog_usec is None
        assert other_pid.watchdog_ping_interval_secs is None

        # Unset NOTIFY_SOCKET is a clean no-op.
        monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
        noop = SystemdNotifier()
        assert noop.enabled is False
        assert noop.watchdog_usec is None
        assert noop.notify_ready(status="ignored") is False
        assert noop.notify_watchdog() is False
    finally:
        sock.close()
        sock_path.unlink(missing_ok=True)


def test_resolve_stale_feed_and_equity_snapshot_durations() -> None:
    assert (
        resolve_stale_feed_timeout_secs("auto", timeframe="4h", has_continuous_feed=False)
        == pytest.approx(2.5 * 14_400.0)
    )
    assert (
        resolve_stale_feed_timeout_secs("auto", timeframe="1m", has_continuous_feed=False)
        == pytest.approx(DEFAULT_STALE_FEED_MIN_SECS)
    )
    assert (
        resolve_stale_feed_timeout_secs("auto", timeframe="4h", has_continuous_feed=True)
        == pytest.approx(DEFAULT_STALE_FEED_MIN_SECS)
    )
    assert (
        resolve_stale_feed_timeout_secs("90s", timeframe="1m", has_continuous_feed=False)
        == pytest.approx(90.0)
    )
    assert (
        resolve_stale_feed_timeout_secs("3m", timeframe="1m", has_continuous_feed=False)
        == pytest.approx(180.0)
    )
    assert (
        resolve_stale_feed_timeout_secs(45, timeframe="1m", has_continuous_feed=False)
        == pytest.approx(45.0)
    )
    for disabled in (None, 0, 0.0, "0", "off", "none", "disabled", "false"):
        assert (
            resolve_stale_feed_timeout_secs(disabled, timeframe="1m", has_continuous_feed=False)
            is None
        )
        assert resolve_equity_snapshot_interval_secs(disabled) is None

    assert resolve_equity_snapshot_interval_secs("60s") == pytest.approx(60.0)
    assert resolve_equity_snapshot_interval_secs("5m") == pytest.approx(300.0)
    assert resolve_equity_snapshot_interval_secs(15) == pytest.approx(15.0)

    with pytest.raises(ValueError, match="stale_feed_timeout"):
        resolve_stale_feed_timeout_secs(-5, timeframe="1m", has_continuous_feed=False)
    with pytest.raises(ValueError, match="stale_feed_timeout"):
        resolve_stale_feed_timeout_secs("bogus", timeframe="1m", has_continuous_feed=False)
    with pytest.raises(TypeError, match="equity_snapshot_interval_secs"):
        resolve_equity_snapshot_interval_secs(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Systemd Unit Rendering
# ---------------------------------------------------------------------------


def test_render_systemd_unit_watchdog_and_fallback(tmp_path: Path) -> None:
    exec_start = build_service_exec_start(
        mode="paper",
        target="strategies/demo.py",
        state_dir=tmp_path / "run",
        name="demo-paper",
        stale_feed_timeout="2m",
        equity_snapshot_interval="30s",
        events_max_mb=5.0,
        events_backups=3,
        python_executable="/usr/bin/python3",
    )
    assert "--stale-feed-timeout 2m" in exec_start
    assert "--equity-snapshot-interval 30s" in exec_start
    assert "--events-max-mb 5.0" in exec_start
    assert "--events-backups 3" in exec_start

    unit_default = render_systemd_unit(
        name="demo-paper",
        mode="paper",
        strategy_name="demo",
        exec_start=exec_start,
        working_dir=tmp_path,
    )
    assert "Type=notify" in unit_default
    assert "TimeoutStartSec=180" in unit_default
    assert f"WatchdogSec={DEFAULT_WATCHDOG_SECS}s" in unit_default
    assert "Restart=on-failure" in unit_default

    unit_custom = render_systemd_unit(
        name="demo-paper",
        mode="paper",
        strategy_name="demo",
        exec_start=exec_start,
        working_dir=tmp_path,
        watchdog_sec=45,
    )
    assert "Type=notify" in unit_custom
    assert "WatchdogSec=45s" in unit_custom

    unit_simple = render_systemd_unit(
        name="demo-paper",
        mode="paper",
        strategy_name="demo",
        exec_start=exec_start,
        working_dir=tmp_path,
        watchdog_sec=None,
    )
    assert "Type=simple" in unit_simple
    assert "WatchdogSec=" not in unit_simple
    assert "TimeoutStartSec=" not in unit_simple

    for bad in (0, -10, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="watchdog_sec"):
            render_systemd_unit(
                name="demo-paper",
                mode="paper",
                strategy_name="demo",
                exec_start=exec_start,
                working_dir=tmp_path,
                watchdog_sec=bad,
            )


def test_failed_notify_startup_keeps_unit_linked_for_stop_clean(tmp_path: Path) -> None:
    """Regression: failed `enable --now` still links unit in run.json so stop --clean removes it."""
    state_dir = tmp_path / "run"
    sd_dir = tmp_path / "systemd"
    seen: list[list[str]] = []

    def _runner(cmd: Any) -> CommandResult:
        c = [str(x) for x in cmd]
        seen.append(c)
        if c[2:4] == ["enable", "--now"]:
            return CommandResult(1, stderr="Job for naughty-fail-bot.service failed.")
        if c[2:3] == ["is-active"]:
            return CommandResult(3, stdout="failed\n")
        return CommandResult(0)

    with pytest.raises(ServiceError, match="enable --now"):
        install_and_start_service(
            name="fail-bot",
            mode="paper",
            strategy_name="demo",
            target="strategies/demo.py",
            timeframe="1m",
            symbols=("BTC",),
            state_dir=state_dir,
            exec_start="/usr/bin/python3 -m naughty.cli run paper strategies/demo.py",
            working_dir=tmp_path,
            systemd_dir=sd_dir,
            command_runner=_runner,
        )

    unit_path = sd_dir / "naughty-fail-bot.service"
    assert unit_path.is_file()
    stop_res = stop_run(state_dir, clean=True, systemd_dir=sd_dir, command_runner=_runner)
    assert stop_res.cleaned is True
    assert stop_res.removed_unit_path == unit_path
    assert not unit_path.exists()
    assert any(c[2:3] == ["disable"] for c in seen)


# ---------------------------------------------------------------------------
# JSONL Event Logger Rotation & Log Readers
# ---------------------------------------------------------------------------


def test_jsonl_event_logger_rotation_restart_and_log_readers(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    with _JsonlEventLogger(events_path, max_bytes=220, backup_count=2) as ev_log:
        for i in range(12):
            ev_log.log("tick", seq=i, pad="x" * 32)
        assert ev_log.rotations >= 2

    assert events_path.is_file()
    assert (tmp_path / "events.jsonl.1").is_file()
    assert (tmp_path / "events.jsonl.2").is_file()
    assert not (tmp_path / "events.jsonl.3").exists()

    # read_events_log merges rotated files oldest -> newest.
    all_recs, total = read_events_log(events_path, lines=0, include_rotated=True)
    active_recs, active_total = read_events_log(events_path, lines=0, include_rotated=False)
    assert total == len(all_recs) > active_total == len(active_recs) >= 1
    seqs = [int(rec["seq"]) for _, rec in all_recs if rec is not None]
    assert seqs == sorted(seqs)
    assert seqs[-1] == 11

    # Restart continuity: a new logger picks up existing file size and rotates cleanly.
    existing_size = events_path.stat().st_size
    with _JsonlEventLogger(events_path, max_bytes=existing_size + 5, backup_count=2) as ev_log2:
        ev_log2.log("tick", seq=12, pad="y" * 32)
        assert ev_log2.rotations == 1

    # follow_events_log seeds initial window from rotated files and follows across live rotation.
    seen_seqs: list[int] = []
    stop_ev = threading.Event()

    def _on_record(_raw: str, parsed: dict[str, Any] | None) -> None:
        if parsed is not None and "seq" in parsed:
            seen_seqs.append(int(parsed["seq"]))
            if int(parsed["seq"]) >= 16:
                stop_ev.set()

    follower = threading.Thread(
        target=follow_events_log,
        args=(events_path,),
        kwargs={
            "on_record": _on_record,
            "lines": 50,
            "poll_interval": 0.02,
            "stop_event": stop_ev,
            "include_rotated": True,
        },
        daemon=True,
    )
    follower.start()
    try:
        time.sleep(0.08)
        with _JsonlEventLogger(events_path, max_bytes=220, backup_count=2) as ev_log3:
            for seq in range(13, 17):
                ev_log3.log("tick", seq=seq, pad="z" * 32)
                time.sleep(0.03)
        follower.join(timeout=3.0)
        assert not follower.is_alive()
    finally:
        stop_ev.set()
        follower.join(timeout=1.0)

    # Initial window included rotated records (<12) AND followed rotated live writes up to 16.
    assert any(s < 12 for s in seen_seqs)
    assert 16 in seen_seqs
    assert seen_seqs == sorted(seen_seqs)

    # backup_count=0 unlinks active file without creating .1; max_bytes=0 disables rotation.
    no_bak = tmp_path / "no_bak.jsonl"
    with _JsonlEventLogger(no_bak, max_bytes=120, backup_count=0) as log_nb:
        for i in range(5):
            log_nb.log("tick", seq=i, pad="a" * 32)
        assert log_nb.rotations >= 1
    assert not (tmp_path / "no_bak.jsonl.1").exists()

    no_rot = tmp_path / "no_rot.jsonl"
    with _JsonlEventLogger(no_rot, max_bytes=0, backup_count=2) as log_nr:
        for i in range(10):
            log_nr.log("tick", seq=i, pad="b" * 32)
        assert log_nr.rotations == 0
    assert not (tmp_path / "no_rot.jsonl.1").exists()


def test_follow_events_log_drains_unread_tail_across_rotation(tmp_path: Path) -> None:
    """Regression: unread events moved into rotated backup between polls are not skipped."""
    events_path = tmp_path / "events.jsonl"
    with _JsonlEventLogger(events_path, max_bytes=260, backup_count=3) as ev_log:
        ev_log.log("tick", seq=0, pad="a" * 32)
        initial, offset, file_id = _read_new_complete_lines(events_path, 0, None)
        assert [json.loads(line)["seq"] for line in initial] == [0]

        # Append unread record(s) to old inode, then force rotation(s) before next poll.
        for seq in range(1, 6):
            ev_log.log("tick", seq=seq, pad="a" * 32)
        assert ev_log.rotations >= 1

        new_lines, _offset2, _file_id2 = _read_new_complete_lines(events_path, offset, file_id)
        assert [json.loads(line)["seq"] for line in new_lines] == [1, 2, 3, 4, 5]


def test_jsonl_event_logger_prunes_stale_backups_after_retention_reduction(tmp_path: Path) -> None:
    """Regression: lowering backup_count prunes higher-numbered backups on next rotation."""
    events_path = tmp_path / "events.jsonl"
    with _JsonlEventLogger(events_path, max_bytes=160, backup_count=4) as log1:
        for i in range(12):
            log1.log("tick", seq=i, pad="a" * 32)
    assert (tmp_path / "events.jsonl.3").is_file()
    assert (tmp_path / "events.jsonl.4").is_file()

    # Restart with lower backup_count=1 -> .2, .3, .4 must be pruned on rotation.
    with _JsonlEventLogger(events_path, max_bytes=160, backup_count=1) as log2:
        for i in range(12, 16):
            log2.log("tick", seq=i, pad="b" * 32)
    assert (tmp_path / "events.jsonl.1").is_file()
    for stale in (2, 3, 4):
        assert not (tmp_path / f"events.jsonl.{stale}").exists()

    # Restart with backup_count=0 -> .1 is also pruned on rotation.
    with _JsonlEventLogger(events_path, max_bytes=160, backup_count=0) as log3:
        for i in range(16, 20):
            log3.log("tick", seq=i, pad="c" * 32)
    assert not (tmp_path / "events.jsonl.1").exists()


# ---------------------------------------------------------------------------
# SQLite Ledger Equity Snapshot Compaction
# ---------------------------------------------------------------------------


def test_ledger_compact_equity_snapshots_preserves_drawdown_and_idempotency(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ledger.db"
    t0 = 1_700_000_000 * _SEC_NS
    now_ns = t0 + 10 * _DAY_NS

    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="compact-test",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-COMPACT",
            timeframe="5s",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=t0,
        )
        # Bucket A (day 0, hour 0 — >7d old): flat equity across 20 snapshots -> collapses to 1 row.
        for i in range(20):
            ledger.record_equity_snapshot(ts_event=t0 + i * 60 * _SEC_NS, equity=10_000.0)

        # Bucket B (day 1, hour 0 — >7d old): volatile peak->trough->close keeps min/max/last.
        b_start = t0 + _DAY_NS
        volatile_series = [
            10_000.0,
            10_500.0,
            12_000.0,  # peak
            11_200.0,
            9_000.0,   # trough (25% drawdown from 12,000)
            9_500.0,
            10_800.0,  # closing snapshot
        ]
        for i, eq in enumerate(volatile_series):
            ledger.record_equity_snapshot(ts_event=b_start + i * 60 * _SEC_NS, equity=eq)

        # Recent region (within 7d of now_ns): 15 raw 5s snapshots -> all preserved untouched.
        recent_start = now_ns - 2 * _HOUR_NS
        for i in range(15):
            ledger.record_equity_snapshot(
                ts_event=recent_start + i * 5 * _SEC_NS,
                equity=10_800.0 + i * 10.0,
            )

        with LiveLedgerReader(db_path) as rdr:
            pre_report = rdr.query_report()

        deleted = ledger.compact_equity_snapshots(
            now_ns=now_ns,
            raw_retention_ns=7 * _DAY_NS,
            bucket_ns=_HOUR_NS,
        )
        # Bucket A: 20->1 (19 del); Bucket B: 7->3 (4 del); Recent: 15->15 (0 del).
        assert deleted == 23

        # Idempotent on second call.
        assert (
            ledger.compact_equity_snapshots(
                now_ns=now_ns,
                raw_retention_ns=7 * _DAY_NS,
                bucket_ns=_HOUR_NS,
            )
            == 0
        )

        with LiveLedgerReader(db_path) as rdr:
            post_report = rdr.query_report()
            snaps = post_report.equity_snapshots

        assert len(snaps) == 1 + 3 + 15
        # Peak-to-trough drawdown is preserved identically after compaction.
        assert post_report.summary.max_drawdown == pytest.approx(pre_report.summary.max_drawdown)
        assert post_report.summary.max_drawdown == pytest.approx((12_000.0 - 9_000.0) / 12_000.0)
        # Recent raw snapshots are all untouched.
        recent_snaps = [s for s in snaps if s.ts_event >= recent_start]
        assert len(recent_snaps) == 15

        # max_age_ns permanently prunes snapshots older than anchor_ns - max_age_ns.
        pruned = ledger.compact_equity_snapshots(
            now_ns=now_ns,
            raw_retention_ns=7 * _DAY_NS,
            bucket_ns=_HOUR_NS,
            max_age_ns=9 * _DAY_NS + 12 * _HOUR_NS,
        )
        assert pruned == 1  # Bucket A at day 0 pruned; Bucket B at day 1 retained.


def test_ledger_compact_preserves_drawdown_when_low_precedes_high(tmp_path: Path) -> None:
    """Regression: intra-bucket peak before trough is kept even when a later higher peak occurs."""
    db_path = tmp_path / "ledger_dd.db"
    t0 = 1_700_000_000 * _SEC_NS
    now_ns = t0 + 10 * _DAY_NS

    with LiveLedger(db_path) as ledger:
        ledger.record_session_start(
            run_name="dd-order",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-DD",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=100.0,
            started_at_ns=t0,
        )
        # Peak 120 -> trough 80 (33.33% DD), followed by later bucket high 150 -> close 140.
        for i, eq in enumerate([100.0, 120.0, 80.0, 150.0, 140.0]):
            ledger.record_equity_snapshot(ts_event=t0 + i * 60 * _SEC_NS, equity=eq)

        with LiveLedgerReader(db_path) as rdr:
            pre_dd = rdr.query_report().summary.max_drawdown

        deleted = ledger.compact_equity_snapshots(
            now_ns=now_ns,
            raw_retention_ns=7 * _DAY_NS,
            bucket_ns=_HOUR_NS,
        )
        # 100.0 dropped; 120 (dd peak), 80 (trough), 150 (max), 140 (last) kept.
        assert deleted == 1
        assert (
            ledger.compact_equity_snapshots(
                now_ns=now_ns,
                raw_retention_ns=7 * _DAY_NS,
                bucket_ns=_HOUR_NS,
            )
            == 0
        )

    with LiveLedgerReader(db_path) as rdr:
        post_dd = rdr.query_report().summary.max_drawdown
    assert pre_dd == pytest.approx((120.0 - 80.0) / 120.0)
    assert post_dd == pytest.approx(pre_dd)


# ---------------------------------------------------------------------------
# Bridge Liveness Watchdog, Stale-Feed Tripwire, & Equity Snapshot Throttling
# ---------------------------------------------------------------------------


def test_bridge_liveness_watchdog_and_stale_feed_tripwire(tmp_path: Path) -> None:
    sock, sock_path = _bind_unix_dgram(tmp_path, name="bridge.sock")
    events_path = tmp_path / "events.jsonl"
    stopped_calls: list[bool] = []
    try:
        notifier = SystemdNotifier(
            notify_socket=str(sock_path),
            watchdog_usec=30_000_000,  # 30s -> 10s ping interval
            from_env=False,
        )
        with _JsonlEventLogger(events_path) as ev_log:
            bridge = _LivenessBridgeHarness()
            bridge.configure(
                compiled_strategy=None,
                symbol_by_inst_id={_BTC_IID: "BTC"},
                hl_adapter=nt.Hyperliquid(hip3=False),
                tradfi_adapters=(),
                event_logger=ev_log,
                mode="paper",
                strategy_name="demo",
                trader_id="NAUGHTY-WD",
                timeframe="1m",
                traded_symbols=("BTC",),
                reference_symbols=(),
                stop_callback=lambda: stopped_calls.append(True),
                stale_feed_timeout_secs=30.0,
                systemd_notifier=notifier,
            )
            bridge.on_start()

            assert any(name.startswith("naughty-liveness-") for name, _, _ in bridge.timers)
            msgs = _recv_all_dgrams(sock)
            assert any(m.startswith("READY=1") for m in msgs)

            # Healthy feed activity keeps check_liveness() True and sends WATCHDOG=1 pings.
            t_base = bridge._liveness.last_activity_mono
            bridge._mark_feed_active(t_base + 5.0)
            assert bridge.check_liveness(now_mono=t_base + 11.0) is True
            assert bridge.watchdog_pings_sent == 1
            msgs = _recv_all_dgrams(sock)
            assert any(m.startswith("WATCHDOG=1") for m in msgs)
            assert stopped_calls == []

            # Silence past stale_feed_timeout_secs trips the liveness tripwire.
            assert bridge.check_liveness(now_mono=t_base + 36.0) is False
            assert bridge.stale_feed_tripped is True
            assert bridge.stale_feed_elapsed_secs == pytest.approx(31.0)
            assert stopped_calls == [True]

            # Subsequent liveness checks do NOT emit WATCHDOG=1 after tripwire fired.
            assert bridge.check_liveness(now_mono=t_base + 60.0) is False
            assert bridge.watchdog_pings_sent == 1

            # on_stop() emits STOPPING=1 with stale_feed reason.
            bridge.on_stop()
            stop_msgs = _recv_all_dgrams(sock)
            assert any("STOPPING=1" in m and "stale_feed" in m for m in stop_msgs)

        records = [
            json.loads(line) for line in events_path.read_text().splitlines() if line.strip()
        ]
        trip = [r for r in records if r["event"] == "stale_feed_tripwire"]
        assert len(trip) == 1
        assert trip[0]["timeout_secs"] == pytest.approx(30.0)
        assert trip[0]["elapsed_secs"] == pytest.approx(31.0)
    finally:
        sock.close()
        sock_path.unlink(missing_ok=True)


def test_bridge_equity_snapshot_throttling_and_periodic_compaction(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    events_path = tmp_path / "events.jsonl"
    t0 = 1_700_000_000 * _SEC_NS

    # Minimal compiled strategy stub exposing _valuation.compute_portfolio_equity.
    equity_box = [10_000.0]
    compiled_stub = SimpleNamespace(
        portfolio=SimpleNamespace(),
        cache=SimpleNamespace(),
        _valuation=SimpleNamespace(
            compute_portfolio_equity=lambda **_kw: equity_box[0],
        ),
    )

    with (
        LiveLedger(db_path) as ledger,
        _JsonlEventLogger(events_path) as ev_log,
    ):
        ledger.record_session_start(
            run_name="throttle-test",
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-SNAP",
            timeframe="5s",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=t0,
        )
        # Seed old raw snapshots (2 hours before t0) so periodic compaction has work to do.
        old_base = t0 - 2 * _HOUR_NS
        for i in range(10):
            ledger.record_equity_snapshot(ts_event=old_base + i * 5 * _SEC_NS, equity=10_000.0)

        bridge = _LivenessBridgeHarness()
        bridge.configure(
            compiled_strategy=compiled_stub,
            symbol_by_inst_id={_BTC_IID: "BTC"},
            hl_adapter=nt.Hyperliquid(hip3=False),
            tradfi_adapters=(),
            event_logger=ev_log,
            mode="paper",
            strategy_name="demo",
            trader_id="NAUGHTY-SNAP",
            timeframe="5s",
            traded_symbols=("BTC",),
            reference_symbols=(),
            ledger=ledger,
            equity_snapshot_interval_secs=DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS,
            equity_raw_retention_secs=3_600.0,
            equity_downsample_bucket_secs=300.0,
            equity_compaction_interval_secs=600.0,
        )

        # Simulate 25 five-second bar flushes (125s) -> 3 throttled snapshots (t=0, 60, 120).
        for step in range(25):
            equity_box[0] = 10_000.0 + step
            bridge._sync_ledger_mtm(t0 + step * 5 * _SEC_NS, record_snapshot=True)

        # Forced snapshot (e.g. funding settlement) bypasses the 60s throttle.
        equity_box[0] = 10_500.0
        bridge._sync_ledger_mtm(
            t0 + 125 * _SEC_NS,
            record_snapshot=True,
            force_snapshot=True,
        )

        assert bridge.equity_snapshots_compacted == 9  # 10 old flat rows -> 1 row

    with LiveLedgerReader(db_path) as rdr:
        snaps = rdr.query_report().equity_snapshots
    # 1 compacted old row + 3 throttled rows (0s, 60s, 120s) + 1 forced row (125s) = 5 total.
    assert len(snaps) == 5
    assert [s.ts_event for s in snaps[1:]] == [
        t0,
        t0 + 60 * _SEC_NS,
        t0 + 120 * _SEC_NS,
        t0 + 125 * _SEC_NS,
    ]
    records = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
    assert any(r["event"] == "ledger_compacted" and r["deleted_rows"] == 9 for r in records)


# ---------------------------------------------------------------------------
# CLI Integration (--watchdog-secs, --stale-feed-timeout, retention flags)
# ---------------------------------------------------------------------------


def test_cli_watchdog_and_retention_flags_service_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strat_file = tmp_path / "demo_strat.py"
    strat_file.write_text(
        "import naughty as nt\n"
        "STRATEGY = nt.Strategy('demo_wd').weights(nt.close * 0.0)\n",
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    systemd_dir = tmp_path / "systemd"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(systemd_dir))
    monkeypatch.setattr(
        naughty_cli,
        "_SERVICE_COMMAND_RUNNER",
        lambda _cmd: CommandResult(0),
    )

    rc = naughty_cli.main(
        [
            "run",
            "paper",
            str(strat_file),
            "--symbol",
            "BTC",
            "--timeframe",
            "5s",
            "--name",
            "wd-bot",
            "--service",
            "--watchdog-secs",
            "45",
            "--stale-feed-timeout",
            "2m",
            "--equity-snapshot-interval",
            "30s",
            "--events-max-mb",
            "5",
            "--events-backups",
            "3",
        ]
    )
    assert rc == 0
    unit_text = (systemd_dir / "naughty-wd-bot.service").read_text(encoding="utf-8")
    assert "Type=notify" in unit_text
    assert "WatchdogSec=45s" in unit_text
    assert "--stale-feed-timeout 2m" in unit_text
    assert "--equity-snapshot-interval 30s" in unit_text
    assert "--events-max-mb 5.0" in unit_text
    assert "--events-backups 3" in unit_text

    # --watchdog-secs 0 falls back to Type=simple.
    rc2 = naughty_cli.main(
        [
            "run",
            "paper",
            str(strat_file),
            "--symbol",
            "BTC",
            "--name",
            "simple-bot",
            "--service",
            "--watchdog-secs",
            "0",
        ]
    )
    assert rc2 == 0
    simple_unit = (systemd_dir / "naughty-simple-bot.service").read_text(encoding="utf-8")
    assert "Type=simple" in simple_unit
    assert "WatchdogSec=" not in simple_unit

    # Invalid flag values return exit code 2 cleanly.
    for bad_args in (
        ["--watchdog-secs", "-1"],
        ["--events-max-mb", "-5"],
        ["--equity-snapshot-interval", "not-a-duration"],
        ["--stale-feed-timeout", "not-a-duration"],
    ):
        assert (
            naughty_cli.main(
                ["run", "paper", str(strat_file), "--symbol", "BTC", *bad_args]
            )
            == 2
        )


def test_stale_feed_error_cli_nonzero_exit() -> None:
    err = StaleFeedError("stalled", elapsed_secs=190.0, timeout_secs=180.0)
    assert isinstance(err, nt.NaughtyError)
    assert isinstance(err, RuntimeError)
    assert err.elapsed_secs == pytest.approx(190.0)
    assert err.timeout_secs == pytest.approx(180.0)
