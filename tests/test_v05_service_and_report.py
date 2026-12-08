"""Tests for v0.5.0 systemd --user service, stop, report tables, ANSI widths, and CSV/JSON."""

import fcntl
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from naughty import cli
from naughty.live.ledger import LEDGER_FILENAME, LiveLedger
from naughty.live.report import (
    build_run_report,
    display_width,
    format_run_report,
    render_table,
    strip_ansi,
    supports_unicode,
    use_color,
)
from naughty.live.service import (
    RUN_MANIFEST_FILENAME,
    CommandResult,
    RunStatus,
    ServiceError,
    build_service_exec_start,
    default_runs_root,
    default_systemd_user_dir,
    inspect_run_status,
    load_run_manifest,
    mark_manifest_started,
    mark_manifest_stopped,
    render_systemd_unit,
    sanitize_run_name,
    stop_run,
)

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch


class _EncodingStream(io.TextIOWrapper):
    def __init__(self, *, encoding: str, tty: bool = False) -> None:
        super().__init__(io.BytesIO(), encoding=encoding)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _seed_demo_run(
    state_dir: Path,
    *,
    name: str = "demo-paper",
    stopped: bool = True,
    n_trades: int = 3,
    with_open_pos: bool = True,
) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_750_000_000 * 1_000_000_000
    hour = 3_600 * 1_000_000_000
    with LiveLedger.for_state_dir(state_dir) as ledger:
        ledger.record_session_start(
            run_name=name,
            mode="paper",
            strategy_name="ema_cross",
            trader_id="NAUGHTY-PAPER",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=10_000.0,
            started_at_ns=t0,
        )
        for i in range(n_trades):
            ts_o = t0 + (i * 2 + 1) * hour
            ts_c = ts_o + hour
            pnl = 25.0 if i % 2 == 0 else -10.0
            ledger.record_fill(
                event_id=f"ev-{i}",
                trade_id=f"tr-{i}",
                client_order_id=f"ord-{i}",
                venue_order_id=f"v-{i}",
                position_id="BTC-POS",
                instrument_id="BTC-USD-PERP.HYPERLIQUID",
                symbol="BTC",
                side="BUY",
                order_type="MARKET",
                liquidity_side="TAKER",
                qty=0.5,
                price=50_000.0,
                commission=1.25,
                commission_currency="USDC",
                ts_event=ts_c,
            )
            ledger.close_position(
                position_id="BTC-POS",
                instrument_id="BTC-USD-PERP.HYPERLIQUID",
                symbol="BTC",
                side="LONG",
                qty=0.5,
                avg_px_open=50_000.0,
                avg_px_close=50_000.0 + (pnl + 1.25) / 0.5,
                realized_pnl=pnl,
                commission=1.25,
                ts_opened=ts_o,
                ts_closed=ts_c,
            )
            ledger.record_equity_snapshot(ts_event=ts_c, equity=10_000.0 + (i + 1) * 10.0)
        if with_open_pos:
            ledger.upsert_position(
                position_id="ETH-POS",
                instrument_id="ETH-USD-PERP.HYPERLIQUID",
                symbol="ETH",
                side="LONG",
                qty=2.0,
                signed_qty=2.0,
                avg_px_open=2_500.0,
                mark_px=2_600.0,
                realized_pnl=-2.5,
                commission=2.5,
                ts_opened=t0 + 10 * hour,
                ts_updated=t0 + 11 * hour,
            )
        if stopped:
            ledger.record_session_stop(stopped_at_ns=t0 + 12 * hour)

    mark_manifest_started(
        state_dir=state_dir,
        name=name,
        mode="paper",
        strategy_name="ema_cross",
        target="strategies/ema_cross.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=None,
    )
    if stopped:
        mark_manifest_stopped(state_dir)
    return state_dir


# ---------------------------------------------------------------------------
# 1. XDG/Env Path Resolution, Slug Sanitization & Explicit RunStatus
# ---------------------------------------------------------------------------


def test_default_paths_and_slug_sanitization(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    for var in ("NAUGHTY_RUNS_DIR", "XDG_DATA_HOME", "NAUGHTY_SYSTEMD_USER_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(var, raising=False)

    xdg_data = tmp_path / "xdg_data"
    xdg_cfg = tmp_path / "xdg_cfg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
    assert default_runs_root() == (xdg_data / "naughty" / "runs").resolve()
    assert default_systemd_user_dir() == (xdg_cfg / "systemd" / "user").resolve()

    custom_runs = tmp_path / "my_runs"
    custom_sd = tmp_path / "my_sd"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(custom_runs))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(custom_sd))
    assert default_runs_root() == custom_runs.resolve()
    assert default_systemd_user_dir() == custom_sd.resolve()

    assert sanitize_run_name("My Strategy! 01") == "my-strategy-01"
    for bad in ("", "   ", "../evil", "a/b", "a\\b", "---"):
        with pytest.raises(ValueError, match="Invalid run name"):
            sanitize_run_name(bad)


def test_run_status_explicit_states(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert inspect_run_status(empty_dir).status is RunStatus.UNKNOWN

    stopped_dir = _seed_demo_run(tmp_path / "stopped_run", stopped=True)
    assert inspect_run_status(stopped_dir).status is RunStatus.STOPPED

    # Stale run: started_at set, no stopped_at_utc, no lock — even if PID is reused by a live
    # unrelated process (os.getpid()), inspect_run_status MUST report STALE and stop_run MUST NOT
    # signal the unrelated process!
    stale_dir = tmp_path / "stale_run"
    stale_dir.mkdir()
    mark_manifest_started(
        state_dir=stale_dir,
        name="stale",
        mode="paper",
        strategy_name="ema_cross",
        target="ema_cross.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=os.getpid(),
    )
    assert inspect_run_status(stale_dir).status is RunStatus.STALE
    stale_stop = stop_run(stale_dir)
    assert stale_stop.stopped_via == "already_stopped"
    assert stale_stop.status is RunStatus.STOPPED


def test_systemd_unit_escaping_and_injection_hardening(tmp_path: Path) -> None:
    exec_start = build_service_exec_start(
        mode="paper",
        target="/tmp/dir$with$var/strat%1.py",
        state_dir=tmp_path / "run$1",
        name="bot-1",
        params=["tag=$HOME"],
        python_executable="/usr/bin/python3",
    )
    assert "$$with$$var" in exec_start
    assert "%%1.py" in exec_start
    assert "tag=$$HOME" in exec_start

    work_dir = tmp_path / "work$dir"
    work_dir.mkdir()
    env_file = tmp_path / "env$file.env"
    env_file.write_text("FOO=bar\n", encoding="utf-8")

    unit = render_systemd_unit(
        name="bot-1",
        mode="paper",
        strategy_name="bad\nExecStart=/bin/evil\r%u",
        exec_start=exec_start,
        working_dir=work_dir,
        env_file=env_file,
    )
    # Injected newline cannot start a new directive; %u is escaped to %%u
    assert "\nExecStart=/bin/evil" not in unit
    assert "%%u" in unit
    # WorkingDirectory and EnvironmentFile keep literal $ (not doubled)
    assert f'WorkingDirectory="{work_dir.resolve()}"' in unit
    assert f'EnvironmentFile="{env_file.resolve()}"' in unit


def test_stop_run_inactive_unit_and_corrupt_lock_pid_safety(tmp_path: Path) -> None:
    sd_dir = tmp_path / "sd"
    sd_dir.mkdir()

    # 1. Inactive unit file on disk + not locked -> must NOT call systemctl stop
    inactive_dir = _seed_demo_run(tmp_path / "inactive_svc", name="inactive-svc", stopped=True)
    unit_file = sd_dir / "naughty-inactive-svc.service"
    unit_file.write_text("[Unit]\nDescription=test\n", encoding="utf-8")
    mark_manifest_started(
        state_dir=inactive_dir,
        name="inactive-svc",
        mode="paper",
        strategy_name="ema_cross",
        target="ema_cross.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=None,
        unit_name="naughty-inactive-svc.service",
    )
    mark_manifest_stopped(inactive_dir)

    seen_cmds: list[list[str]] = []

    def _inactive_runner(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        seen_cmds.append(cmd_list)
        if len(cmd_list) >= 3 and cmd_list[2] == "is-active":
            return CommandResult(3, stdout="inactive\n")
        return CommandResult(0)

    res = stop_run(inactive_dir, systemd_dir=sd_dir, command_runner=_inactive_runner)
    assert res.stopped_via == "already_stopped"
    assert not any(len(c) >= 3 and c[2] == "stop" for c in seen_cmds)

    # 2. Held .lock with empty/corrupt PID + live manifest.pid -> must NEVER signal manifest.pid
    corrupt_dir = tmp_path / "corrupt_lock"
    corrupt_dir.mkdir()
    mark_manifest_started(
        state_dir=corrupt_dir,
        name="corrupt-lock",
        mode="paper",
        strategy_name="demo",
        target="demo.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=os.getpid(),
    )
    lock_path = corrupt_dir / ".lock"
    lock_path.write_text("not-a-pid\n", encoding="ascii")
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        insp = inspect_run_status(corrupt_dir)
        assert insp.lock_held is True
        assert insp.pid is None
        with pytest.raises(ServiceError, match="no valid PID"):
            stop_run(corrupt_dir)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # 3. Inactive unit file on disk + foreground process holding .lock -> signals locked PID!
    fg_dir = tmp_path / "fg_with_unit"
    fg_dir.mkdir()
    unit_fg = sd_dir / "naughty-fg-unit.service"
    unit_fg.write_text("[Unit]\nDescription=test\n", encoding="utf-8")
    child_code = (
        "import signal, sys, time; "
        "from naughty.live.state import StateDirLock; "
        "stop = False\n"
        "def h(s, f): global stop; stop = True\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "with StateDirLock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    while not stop: time.sleep(0.02)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(fg_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "LOCKED"
        mark_manifest_started(
            state_dir=fg_dir,
            name="fg-unit",
            mode="paper",
            strategy_name="demo",
            target="demo.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=proc.pid,
            unit_name="naughty-fg-unit.service",
        )
        fg_res = stop_run(fg_dir, timeout=5.0, systemd_dir=sd_dir, command_runner=_inactive_runner)
        assert fg_res.stopped_via == "sigterm"
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. Systemd --user Service Generation, Security, Stop & Clean
# ---------------------------------------------------------------------------


def test_service_install_security_and_stop_clean_preserves_state(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    proj = tmp_path / "proj"
    assert cli.main(["init", str(proj), "--quiet"]) == 0
    strat_file = proj / "strategies" / "ema_cross.py"

    runs_root = tmp_path / "runs"
    sd_dir = tmp_path / "systemd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))
    # Set secrets in env to ensure they are NEVER written inline into the unit file!
    monkeypatch.setenv("HL_PRIVATE_KEY", "0xSUPER_SECRET_NEVER_WRITE_ME")
    monkeypatch.setenv("HYPERLIQUID_PRIVATE_KEY", "0xANOTHER_SECRET_NEVER_WRITE")

    active_units: set[str] = set()
    recorded_cmds: list[list[str]] = []

    def _fake_systemctl(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        recorded_cmds.append(cmd_list)
        if len(cmd_list) >= 4 and cmd_list[2] == "enable" and cmd_list[3] == "--now":
            active_units.add(cmd_list[4])
        elif len(cmd_list) >= 4 and cmd_list[2] == "stop":
            active_units.discard(cmd_list[3])
        elif len(cmd_list) >= 4 and cmd_list[2] == "is-active":
            is_act = cmd_list[3] in active_units
            return CommandResult(0 if is_act else 3, stdout="active\n" if is_act else "inactive\n")
        return CommandResult(0)

    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", _fake_systemctl)

    # 1. live --service WITHOUT --confirm-live fails fast (exit 2) and writes NO unit
    assert cli.main(["run", "live", str(strat_file), "--service"]) == 2
    capsys.readouterr()
    assert not sd_dir.exists()

    # 2. Missing --env-file fails with exit 2
    assert (
        cli.main(
            [
                "run",
                "live",
                str(strat_file),
                "--service",
                "--confirm-live",
                "--env-file",
                str(tmp_path / "missing.env"),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # 3. Valid live --service --confirm-live --env-file installs unit securely
    env_file = tmp_path / "live.env"
    env_file.write_text("HL_PRIVATE_KEY=0xfrom_env_file\n", encoding="utf-8")

    rc = cli.main(
        [
            "run",
            "live",
            str(strat_file),
            "--symbol",
            "BTC",
            "--timeframe",
            "1m",
            "--name",
            "btc-live-bot",
            "--service",
            "--env-file",
            str(env_file),
            "--confirm-live",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["unit_name"] == "naughty-btc-live-bot.service"
    unit_path = Path(payload["unit_path"])
    state_dir = Path(payload["state_dir"])
    assert unit_path == (sd_dir / "naughty-btc-live-bot.service").resolve()
    assert state_dir == (runs_root / "btc-live-bot").resolve()
    assert unit_path.is_file()

    unit_text = unit_path.read_text(encoding="utf-8")
    assert "0xSUPER_SECRET_NEVER_WRITE_ME" not in unit_text
    assert "0xANOTHER_SECRET_NEVER_WRITE" not in unit_text
    assert "HL_PRIVATE_KEY" not in unit_text
    assert "HYPERLIQUID_PRIVATE_KEY" not in unit_text
    assert f"EnvironmentFile={env_file.resolve()}" in unit_text
    assert "-m naughty run live" in unit_text
    assert "--service" not in unit_text
    assert "--env-file" not in unit_text
    assert f"--state-dir {state_dir}" in unit_text
    assert str(strat_file.resolve()) in unit_text

    assert ["systemctl", "--user", "daemon-reload"] in recorded_cmds
    assert [
        "systemctl",
        "--user",
        "enable",
        "--now",
        "naughty-btc-live-bot.service",
    ] in recorded_cmds

    # Seed ledger.db inside state_dir to verify --clean preserves ledger.db & run.json
    with LiveLedger.for_state_dir(state_dir) as led:
        led.record_session_start(
            run_name="btc-live-bot",
            mode="live",
            strategy_name="ema_cross",
            trader_id="NAUGHTY-LIVE",
            timeframe="1m",
            environment="mainnet",
            symbols=("BTC",),
            initial_capital=25_000.0,
        )
    events_file = state_dir / "events.jsonl"
    events_file.write_text('{"event":"test"}\n', encoding="utf-8")

    # 4. Stop with --clean disables & deletes unit while preserving state_dir!
    rc_stop = cli.main(["stop", "btc-live-bot", "--clean", "--json"])
    assert rc_stop == 0
    stop_payload = json.loads(capsys.readouterr().out)
    assert stop_payload["stopped_via"] == "systemd"
    assert stop_payload["cleaned"] is True
    assert stop_payload["unit_name"] is None
    assert not unit_path.exists()
    assert (state_dir / LEDGER_FILENAME).is_file()
    assert events_file.is_file()
    manifest = load_run_manifest(state_dir)
    assert (
        manifest is not None and manifest.unit_name is None and manifest.stopped_at_utc is not None
    )

    # 5. Report still works on cleaned run!
    assert cli.main(["report", "btc-live-bot", "--json"]) == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["run"]["name"] == "btc-live-bot"
    assert rep_json["run"]["status"] == "stopped"


def test_stop_real_subprocess_sigterm_and_force_sigkill(tmp_path: Path) -> None:
    # 1. Graceful SIGTERM stop of real subprocess holding StateDirLock
    state_a = tmp_path / "proc_graceful"
    state_a.mkdir()
    child_code = (
        "import signal, sys, time; "
        "from naughty.live.state import StateDirLock; "
        "stop = False\n"
        "def h(s, f): global stop; stop = True\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "with StateDirLock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    while not stop: time.sleep(0.02)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(state_a)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "LOCKED"
        mark_manifest_started(
            state_dir=state_a,
            name="proc-graceful",
            mode="paper",
            strategy_name="demo",
            target="demo.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=proc.pid,
        )
        assert inspect_run_status(state_a).status is RunStatus.RUNNING
        res = stop_run(state_a, timeout=5.0)
        assert res.stopped_via == "sigterm"
        assert res.status is RunStatus.STOPPED
        proc.wait(timeout=5.0)
        assert inspect_run_status(state_a).status is RunStatus.STOPPED
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)

    # 2. Stubborn subprocess ignoring SIGTERM -> --force escalates to SIGKILL
    state_b = tmp_path / "proc_force"
    state_b.mkdir()
    stubborn_code = (
        "import signal, sys, time; "
        "from naughty.live.state import StateDirLock; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "with StateDirLock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    time.sleep(30)\n"
    )
    proc2 = subprocess.Popen(
        [sys.executable, "-c", stubborn_code, str(state_b)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc2.stdout is not None
        assert proc2.stdout.readline().strip() == "LOCKED"
        mark_manifest_started(
            state_dir=state_b,
            name="proc-force",
            mode="paper",
            strategy_name="demo",
            target="demo.py",
            timeframe="1m",
            symbols=("BTC",),
            pid=proc2.pid,
        )
        res2 = stop_run(state_b, timeout=0.3, force=True)
        assert res2.stopped_via == "sigkill"
        proc2.wait(timeout=5.0)
        # Wait briefly for OS lock cleanup
        time.sleep(0.05)
        assert inspect_run_status(state_b).status is RunStatus.STOPPED
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. Table Renderer (Unicode/ASCII, ANSI Widths, NO_COLOR) & CLI Report
# ---------------------------------------------------------------------------


def test_table_renderer_unicode_ascii_and_ansi_alignment() -> None:
    green_val = "\033[32m+$1,234.56\033[0m"
    red_val = "\033[31m-$98.76\033[0m"

    tbl_unicode = render_table(
        ("Symbol", "Net PnL"),
        [("BTC", green_val), ("ETH", red_val)],
        alignments=("left", "right"),
        unicode=True,
        color=True,
    )
    assert "┌" in tbl_unicode and "│" in tbl_unicode and "└" in tbl_unicode
    # Every line MUST have identical visible display width despite ANSI escape codes!
    widths = {display_width(line) for line in tbl_unicode.splitlines()}
    assert len(widths) == 1
    assert strip_ansi(green_val) == "+$1,234.56"

    tbl_ascii = render_table(
        ("Symbol", "Net PnL"),
        [("BTC", "+$10.00")],
        alignments=("left", "right"),
        unicode=False,
        color=False,
    )
    assert "┌" not in tbl_ascii
    assert "+" in tbl_ascii and "|" in tbl_ascii and "-" in tbl_ascii

    assert supports_unicode(_EncodingStream(encoding="utf-8")) is True
    assert supports_unicode(_EncodingStream(encoding="ascii")) is False
    assert supports_unicode(_EncodingStream(encoding="cp1252")) is False


def test_cli_report_sections_limit_duration_color_json_and_csv(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    runs_root = tmp_path / "runs"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    state_dir = _seed_demo_run(
        runs_root / "alpha-paper", name="alpha-paper", stopped=True, n_trades=5
    )

    # Full report by run name with NO_COLOR
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli.main(["report", "alpha-paper"]) == 0
    out_plain = capsys.readouterr().out
    assert "\033[" not in out_plain
    assert "Run & PnL Summary" in out_plain
    assert "Open Positions (1)" in out_plain
    assert "Closed Trades (5)" in out_plain
    assert "ETH" in out_plain and "BTC" in out_plain

    # FORCE_COLOR emits ANSI codes and keeps every table aligned
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli.main(["report", str(state_dir), "--section", "positions"]) == 0
    out_colored = capsys.readouterr().out
    assert "\033[" in out_colored
    assert "Open Positions (1)" in out_colored
    assert "Run & PnL Summary" not in out_colored
    table_lines = [
        ln for ln in out_colored.splitlines() if ln.startswith(("┌", "├", "└", "│", "+", "|"))
    ]
    assert len({display_width(ln) for ln in table_lines}) == 1

    # --limit and --limit 0
    assert cli.main(["report", "alpha-paper", "--section", "trades", "--limit", "2", "--json"]) == 0
    j_lim = json.loads(capsys.readouterr().out)
    assert len(j_lim["trades"]) == 2
    assert j_lim["total_trades"] == 5

    assert cli.main(["report", "alpha-paper", "--section", "trades", "--limit", "0", "--json"]) == 0
    j_all = json.loads(capsys.readouterr().out)
    assert len(j_all["trades"]) == 5

    # --duration trailing window + --export-csv + --json strict RFC 8259
    csv_dir = tmp_path / "report_csv"
    assert (
        cli.main(
            [
                "report",
                "alpha-paper",
                "--duration",
                "4h",
                "--export-csv",
                str(csv_dir),
                "--json",
            ]
        )
        == 0
    )
    j_win = json.loads(capsys.readouterr().out)
    assert j_win["run"]["duration"] == "4h"
    assert j_win["summary"]["closed_trades"] == 2  # trades at +8h and +10h within [8h, 12h]
    for fname in ("summary.csv", "positions.csv", "trades.csv", "fills.csv", "equity.csv"):
        assert (csv_dir / fname).is_file()

    # Quiet mode suppresses stdout while still writing CSV
    csv_q = tmp_path / "report_csv_q"
    assert cli.main(["report", "alpha-paper", "--export-csv", str(csv_q), "-q"]) == 0
    assert capsys.readouterr().out == ""
    assert (csv_q / "summary.csv").is_file()

    # Negative --limit or bad --duration returns exit code 2
    assert cli.main(["report", "alpha-paper", "--limit", "-1"]) == 2
    capsys.readouterr()
    assert cli.main(["report", "alpha-paper", "--duration", "0h"]) == 2
    capsys.readouterr()

    # Format check with explicit unicode=False fallback
    rep_data = build_run_report(state_dir)
    ascii_out = format_run_report(rep_data, unicode=False, color=False)
    assert (
        "┌" not in ascii_out and "+" in ascii_out and (state_dir / RUN_MANIFEST_FILENAME).is_file()
    )

    # PYTHON_COLORS overrides NO_COLOR / FORCE_COLOR in report.use_color
    stream = _EncodingStream(encoding="utf-8", tty=True)
    for var in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "0")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert use_color(stream) is False
    monkeypatch.setenv("PYTHON_COLORS", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert use_color(_EncodingStream(encoding="utf-8", tty=False)) is True
