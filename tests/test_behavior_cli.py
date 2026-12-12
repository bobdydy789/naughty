"""Black-box CLI behavioral tests for ``naughty.cli.main([...])``."""

import importlib
import io
import json
import runpy
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

import naughty as nt
from conftest import HOUR_NS, make_fill_kwargs, start_ledger_session, upsert_open_position
from naughty import cli
from naughty.live import (
    EVENTS_FILENAME,
    LEDGER_FILENAME,
    CommandResult,
    LiveLedger,
    LiveResult,
    ServiceError,
    StateDirLock,
    build_service_exec_start,
    display_width,
    load_run_manifest,
    mark_manifest_started,
    mark_manifest_stopped,
    render_systemd_unit,
)
from naughty.runner import TieredFeeModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from _pytest.tmpdir import TempPathFactory

    from naughty.strategy import Strategy

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeStream(io.StringIO):
    def __init__(self, initial_value: str = "", *, tty: bool = False) -> None:
        super().__init__(initial_value)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _run_json(capsys: CaptureFixture[str], argv: list[str], **loads_kw: Any) -> Any:
    assert cli.main(argv) == 0
    return json.loads(capsys.readouterr().out, **loads_kw)


def _patch_live_runners(monkeypatch: MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _stub(kind: str) -> Callable[..., LiveResult]:
        def _fn(strat: Strategy, **kwargs: Any) -> LiveResult:
            calls.append((kind, {"strategy": strat.name, **kwargs}))
            mode: Literal["paper", "live"] = "live" if kind == "live" else "paper"
            return LiveResult(
                mode=mode,
                strategy_name=strat.name,
                trader_id="NAUGHTY-TEST",
                timeframe=kwargs["timeframe"],
                environment="mainnet",
                traded_symbols=("BTC",),
                reference_symbols=(),
                elapsed_seconds=0.25,
                quotes_received=5,
                trades_received=3,
                bars_received=2,
                mark_updates=2,
                index_updates=2,
                funding_updates=1,
                aux_updates=0,
                warmup_bars_loaded=0,
                signal_feed_url="ws://127.0.0.1:9123" if kind == "signal_feed" else None,
            )

        return _fn

    for name in ("paper", "signal_feed", "live"):
        monkeypatch.setattr(nt, name, _stub(name))
    return calls


def _seed_demo_run(
    state_dir: Path,
    *,
    name: str = "demo-paper",
    stopped: bool = True,
    n_trades: int = 5,
    with_open_pos: bool = True,
) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_750_000_000 * 1_000_000_000
    with LiveLedger.for_state_dir(state_dir) as ledger:
        start_ledger_session(ledger, name, 10_000.0, t0, timeframe="1m", strategy_name="ema_cross")
        for i in range(n_trades):
            ts_open, ts_close = t0 + (i * 2 + 1) * HOUR_NS, t0 + (i * 2 + 2) * HOUR_NS
            pnl = 25.0 if i % 2 == 0 else -10.0
            ledger.record_fill(
                **make_fill_kwargs(i, "BTC", 0.5, 50_000.0, 1.25, ts_close, position_id="BTC-POS")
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
                ts_opened=ts_open,
                ts_closed=ts_close,
            )
            ledger.record_equity_snapshot(ts_event=ts_close, equity=10_000.0 + (i + 1) * 10.0)
        if with_open_pos:
            upsert_open_position(
                ledger,
                "ETH-POS",
                "ETH",
                2.0,
                2_500.0,
                -2.5,
                2.5,
                t0 + 10 * HOUR_NS,
                t0 + 11 * HOUR_NS,
                mark_px=2_600.0,
            )
        if stopped:
            ledger.record_session_stop(stopped_at_ns=t0 + 12 * HOUR_NS)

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


@pytest.fixture(scope="module")
def starter_project(tmp_path_factory: TempPathFactory) -> tuple[Path, Path]:
    project_dir = tmp_path_factory.mktemp("starter") / "proj"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    return project_dir, project_dir / "strategies" / "ema_cross.py"


def test_bundled_skill_matches_repo_agents_skill() -> None:
    """Bundled skill files shipped in wheel templates stay byte-identical to .agents/skills."""
    repo_dir = _REPO_ROOT / ".agents" / "skills" / "naughty"
    bundled_dir = _REPO_ROOT / "src" / "naughty" / "_templates" / "skill" / "naughty"
    repo_files = sorted(p.relative_to(repo_dir) for p in repo_dir.rglob("*") if p.is_file())
    bundled_files = sorted(
        p.relative_to(bundled_dir) for p in bundled_dir.rglob("*") if p.is_file()
    )
    assert repo_files == bundled_files
    assert repo_files
    for rel in repo_files:
        assert (bundled_dir / rel).read_bytes() == (repo_dir / rel).read_bytes()


def test_cli_version_and_help_examples(capsys: CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert f"naughty {nt.__version__}" in capsys.readouterr().out

    for cmd in (
        "",
        "init --help",
        "backtest --help",
        "sweep --help",
        "validate --help",
        "run",
        "run --help",
        "run dry --help",
        "run paper --help",
        "run signal-feed --help",
        "run live --help",
        "ps --help",
        "list --help",
        "logs --help",
        "stop --help",
        "report --help",
    ):
        argv = cmd.split()
        if "--help" in argv:
            with pytest.raises(SystemExit) as help_exc:
                cli.main(argv)
            assert help_exc.value.code == 0
        else:
            assert cli.main(argv) == 0
        assert "Examples:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("code", "forbidden"),
    [
        ("import naughty", ("importlib.metadata", "nautilus_trader", "polars", "numpy")),
        (
            "import naughty.cli; naughty.cli._build_parser()",
            (
                "importlib.metadata",
                "http.server",
                "naughty.live.ops",
                "naughty.live.ledger",
                "naughty.live.state",
                "naughty.live.watchdog",
                "nautilus_trader",
            ),
        ),
    ],
)
def test_startup_lazy_import_hygiene(code: str, forbidden: tuple[str, ...]) -> None:
    """Neither ``import naughty`` nor ``_build_parser()`` eagerly triggers heavy lazy imports."""
    script = (
        f"{code}; import sys; "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        f"assert not bad, f'Eagerly imported: {{bad}}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"{code} failed: {proc.stderr}"


def test_cli_init_scaffolds_project_force_skill_only_and_tty_guards(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    target = tmp_path / "My Quant Bot"
    payload = _run_json(capsys, ["init", str(target), "--json"])
    assert payload["action"] == "init"
    assert payload["project_name"] == "my-quant-bot"
    assert payload["naughty_version"] == nt.__version__

    for rel in (
        "pyproject.toml",
        ".python-version",
        ".gitignore",
        "AGENTS.md",
        "README.md",
        "strategies/ema_cross.py",
        ".agents/skills/naughty/SKILL.md",
    ):
        assert (target / rel).is_file(), f"Missing scaffolded file: {rel}"

    pyproject = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "my-quant-bot"
    assert pyproject["project"]["requires-python"] == ">=3.15"
    assert f"naughty>={nt.__version__}" in pyproject["project"]["dependencies"]

    # Non-empty directory rejected without --force; succeeds with --force --quiet
    assert cli.main(["init", str(target)]) == 1
    err = capsys.readouterr().err
    assert "not empty" in err
    assert "--force" in err
    assert cli.main(["init", str(target), "--force", "--quiet"]) == 0
    assert capsys.readouterr().out == ""

    # Interactive TTY prompt creates requested folder; non-TTY fails with exit 2
    work = tmp_path / "interactive"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr("sys.stdin", _FakeStream("alpha-desk\n", tty=True))
    assert cli.main(["init"]) == 0
    assert "Project folder" in capsys.readouterr().err
    assert (work / "alpha-desk" / "strategies" / "ema_cross.py").is_file()

    monkeypatch.setattr("sys.stdin", _FakeStream("", tty=False))
    assert cli.main(["init"]) == 2
    assert "Missing target folder" in capsys.readouterr().err

    # --skill-only updates .agents/skills/naughty in place without clobbering existing files
    skill_dir = tmp_path / "existing_repo"
    skill_dir.mkdir()
    monkeypatch.chdir(skill_dir)
    custom_readme = skill_dir / "README.md"
    custom_readme.write_text("# Keep me intact\n", encoding="utf-8")
    assert cli.main(["init", "--skill-only"]) == 0
    assert "Updated" in capsys.readouterr().out
    assert (skill_dir / ".agents" / "skills" / "naughty" / "SKILL.md").is_file()
    assert custom_readme.read_text(encoding="utf-8") == "# Keep me intact\n"
    assert not (skill_dir / "pyproject.toml").exists()


def test_cli_backtest_data_formats_params_duration_and_direct_script(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project
    strat_arg = str(strat_file)

    def _reject_nonstandard(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    payload = _run_json(
        capsys, ["backtest", strat_arg, "--json"], parse_constant=_reject_nonstandard
    )
    assert payload["strategy"] == "ema_cross"
    assert payload["timeframe"] == "1h"
    assert payload["metrics"]["trade_count"] > 0

    argv = [
        "backtest",
        strat_arg,
        "--param",
        "fast=8",
        "--param",
        "slow=24",
        "--capital",
        "50000",
        "--diagnose",
    ]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "ema_cross" in out
    assert "Diagnostics:" in out

    # Parquet file, CSV file, and directory of CSVs produce identical backtest equity
    df_starter = runpy.run_path(strat_arg)["load_data"](300)
    pq_path, csv_path, csv_dir = (
        tmp_path / "btc_1h.parquet",
        tmp_path / "btc_1h.csv",
        tmp_path / "csv_dir",
    )
    csv_dir.mkdir()
    df_starter.write_parquet(pq_path)
    df_starter.write_csv(csv_path)
    df_starter.write_csv(csv_dir / "BTC.csv")

    equities = [
        float(
            _run_json(
                capsys,
                [
                    "backtest",
                    strat_arg,
                    "--data",
                    str(src),
                    "--timeframe",
                    "1h",
                    "--symbol",
                    "BTC",
                    "--json",
                ],
            )["final_equity"]
        )
        for src in (pq_path, csv_path, csv_dir)
    ]
    assert equities[1] == pytest.approx(equities[0])
    assert equities[2] == pytest.approx(equities[0])

    # --duration 5d slices the 300-hour starter dataset to the trailing 5 days
    dur_payload = _run_json(
        capsys,
        ["backtest", strat_arg, "--duration", "5d", "--json"],
        parse_constant=_reject_nonstandard,
    )
    assert dur_payload["metrics"]["trade_count"] < payload["metrics"]["trade_count"]
    assert dur_payload["final_equity"] != pytest.approx(payload["final_equity"])

    # Starter strategy script runs directly via __main__
    runpy.run_path(strat_arg, run_name="__main__")
    assert "Plan: ema_cross" in capsys.readouterr().out


def test_cli_dynamic_fee_discovery_precedence_wiring_and_validation(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """CLI discovers FEE_MODEL / build_fee_model and wires backtest/paper/signal-feed (not live)."""
    header = (
        "from datetime import UTC, datetime, timedelta\n"
        "import polars as pl\nimport naughty as nt\n"
        "from naughty.runner import TieredFeeModel\n"
        "TIMEFRAME, SYMBOL = '1h', 'BTC'\n"
        "def load_data():\n"
        "    base = datetime(2025, 1, 1, tzinfo=UTC)\n"
        "    px = [100.0, 102.0, 105.0, 103.0, 101.0, 106.0, 110.0, 108.0]\n"
        "    return pl.DataFrame({\n"
        "        'timestamp': [base + timedelta(hours=i + 1) for i in range(len(px))],\n"
        "        'open': [p - 0.2 for p in px], 'high': [p + 1.0 for p in px],\n"
        "        'low': [p - 1.0 for p in px], 'close': px, 'volume': [100.0] * len(px),\n"
        "    })\n"
        "@nt.strategy\n"
        "def cli_fee_strat(fast: int = 2) -> nt.Strategy:\n"
        "    return nt.Strategy('cli_fee_strat').long(\n"
        "        enter=nt.close > nt.close.lag(1), exit=nt.close < nt.close.lag(1)\n"
        "    ).size(pct_equity=0.5)\n"
    )
    scripts: dict[str, Path] = {}
    for name, snippet in {
        "low": "FEE_MODEL = TieredFeeModel.flat(0.0001)\n",
        "high": "FEE_MODEL = TieredFeeModel.flat(0.01)\n",
        "factory": (
            "FEE_MODEL = TieredFeeModel.flat(0.0099)\n"
            "def build_fee_model(strategy, **params):\n"
            "    assert strategy.name == 'cli_fee_strat'\n"
            "    return TieredFeeModel.flat(0.0002 if params.get('fast') == 7 else 0.02)\n"
        ),
        "none_factory": (
            "FEE_MODEL = TieredFeeModel.flat(0.05)\ndef build_fee_model(): return None\n"
        ),
    }.items():
        path = tmp_path / f"{name}_fee.py"
        path.write_text(f"{header}\n{snippet}", encoding="utf-8")
        scripts[name] = path

    low_eq = _run_json(capsys, ["backtest", str(scripts["low"]), "--json"])["final_equity"]
    high_eq = _run_json(capsys, ["backtest", str(scripts["high"]), "--json"])["final_equity"]
    assert low_eq > high_eq + 500.0

    fac_low = _run_json(
        capsys, ["backtest", str(scripts["factory"]), "--param", "fast=7", "--json"]
    )
    fac_high = _run_json(
        capsys, ["backtest", str(scripts["factory"]), "--param", "fast=3", "--json"]
    )
    assert fac_low["final_equity"] > fac_high["final_equity"] + 500.0

    recorded = _patch_live_runners(monkeypatch)
    assert cli.main(["run", "paper", str(scripts["high"]), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)
    assert recorded[-1][1]["fee_model"].config.flat_rate == pytest.approx(0.01)

    assert cli.main(["run", "paper", str(scripts["none_factory"]), "--quiet"]) == 0
    assert recorded[-1][1]["fee_model"] is None

    assert cli.main(["run", "signal-feed", str(scripts["high"]), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)

    assert cli.main(["run", "live", str(scripts["high"]), "--confirm-live", "--quiet"]) == 0
    assert "fee_model" not in recorded[-1][1]

    for idx, (bad_snippet, expected_err) in enumerate(
        (
            ("FEE_MODEL = 0.001\n", "FEE_MODEL"),
            ("build_fee_model = 'not_callable'\n", "callable"),
            ("def build_fee_model(): return 0.001\n", "expected Nautilus FeeModel"),
            ("def build_fee_model(missing_required_arg): return None\n", "build_fee_model"),
        )
    ):
        bad_file = tmp_path / f"bad_fee_{idx}.py"
        bad_file.write_text(
            "import naughty as nt\n"
            f"strategy = nt.Strategy('bad').weights(nt.close * 0.0)\n{bad_snippet}",
            encoding="utf-8",
        )
        assert cli.main(["run", "dry", str(bad_file), "--symbol", "BTC"]) == 2
        assert expected_err in capsys.readouterr().err


def test_cli_run_dry_paper_signal_feed_and_live_dispatch(
    starter_project: tuple[Path, Path],
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project
    strat_arg = str(strat_file)

    dry = _run_json(capsys, ["run", "dry", strat_arg, "--symbol", "BTC", "--json"])
    assert (dry["mode"], dry["status"], dry["compile"]) == ("dry", "ok", "ok")
    assert dry["traded_symbols"] == ["BTC"]

    parity = _run_json(
        capsys, ["run", "dry", strat_arg, "--symbol", "BTC", "--verify-parity", "--json"]
    )
    assert parity["status"] == "ok"
    assert parity["parity"]["passed"] is True

    for argv in (
        ["run", "dry", strat_arg, "--symbol", "BTC", "--debug", "--quiet"],
        ["--debug", "run", "dry", strat_arg, "--symbol", "BTC", "--quiet"],
    ):
        assert cli.main(argv) == 0

    calls = _patch_live_runners(monkeypatch)
    monkeypatch.setenv("NAUGHTY_SIGNAL_AUTH_TOKEN", "env-secret-tok")

    paper_flags = "--symbol BTC -t 1m --capital 25000 --max-seconds 15 --hydrate-warmup --json"
    assert _run_json(capsys, ["run", "paper", strat_arg, *paper_flags.split()])["mode"] == "paper"
    assert calls[-1][1]["capital"] == 25_000.0
    assert calls[-1][1]["hydrate_warmup"] is True
    assert isinstance(calls[-1][1]["stop_event"], threading.Event)

    sf_flags = (
        "-s BTC -t 5m --host 0.0.0.0 --port 9123 --account hl-acct "
        "--advertise-url ws://host.docker.internal:9123 --exec-style chase_limit "
        "--disconnect-flatten-after-ms 12000 --max-notional-usd 25000 "
        "--symbol-map BTC=BTCUSDT --json"
    )
    assert (
        _run_json(capsys, ["run", "signal-feed", strat_arg, *sf_flags.split()])["signal_feed_url"]
        == "ws://127.0.0.1:9123"
    )
    sf_kw = calls[-1][1]
    assert sf_kw["auth_token"] == "env-secret-tok"
    assert sf_kw["symbol_map"] == {"BTC": "BTCUSDT"}
    assert sf_kw["announce"] is False

    # live without --confirm-live fails fast (exit 2) without calling nt.live
    before_live = len(calls)
    assert cli.main(["run", "live", strat_arg, "--symbol", "BTC"]) == 2
    assert "--confirm-live" in capsys.readouterr().err
    assert len(calls) == before_live

    assert (
        cli.main(["run", "live", strat_arg, "--symbol", "BTC", "-t", "1m", "--confirm-live"]) == 0
    )
    assert "LiveResult(mode=live" in capsys.readouterr().out
    assert calls[-1][0] == "live"
    assert calls[-1][1]["confirm_live"] is True


def test_cli_service_install_stop_clean_and_report_e2e(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """Service install never writes secrets; stop --clean deletes unit but keeps ledger."""
    _, strat_file = starter_project
    strat_arg = str(strat_file)
    runs_root, sd_dir = tmp_path / "runs", tmp_path / "systemd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))
    monkeypatch.setenv("HL_PRIVATE_KEY", "0xSUPER_SECRET_NEVER_WRITE")
    monkeypatch.setenv("NAUGHTY_SIGNAL_AUTH_TOKEN", "SIG_SECRET_NEVER_WRITE")

    active_units: set[str] = set()
    recorded_cmds: list[list[str]] = []

    def _fake_systemctl(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        recorded_cmds.append(cmd_list)
        if cmd_list[2:4] == ["enable", "--now"] and len(cmd_list) >= 5:
            active_units.add(cmd_list[4])
        elif cmd_list[2:3] == ["stop"] and len(cmd_list) >= 4:
            active_units.discard(cmd_list[3])
        elif cmd_list[2:3] == ["is-active"] and len(cmd_list) >= 4:
            is_act = cmd_list[3] in active_units
            return CommandResult(0 if is_act else 3, stdout="active\n" if is_act else "inactive\n")
        return CommandResult(0)

    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", _fake_systemctl)

    assert cli.main(["run", "live", strat_arg, "--service"]) == 2
    capsys.readouterr()
    assert not sd_dir.exists()

    env_file = tmp_path / "live.env"
    env_file.write_text("HL_PRIVATE_KEY=0xfrom_file\n", encoding="utf-8")
    missing_env = str(tmp_path / "missing.env")
    for bad_argv in (
        ["run", "paper", strat_arg, "--env-file", str(env_file)],
        ["run", "live", strat_arg, "--service", "--confirm-live", "--env-file", missing_env],
    ):
        assert cli.main(bad_argv) == 2
        capsys.readouterr()

    live_svc_flags = "--symbol BTC -t 1m --name btc-live-bot --service --confirm-live --json"
    live_svc_argv = ["run", "live", strat_arg, *live_svc_flags.split(), "--env-file", str(env_file)]
    inst_payload = _run_json(capsys, live_svc_argv)
    unit_path, state_dir = Path(inst_payload["unit_path"]), Path(inst_payload["state_dir"])
    assert unit_path.is_file()
    unit_text = unit_path.read_text(encoding="utf-8")
    assert "0xSUPER_SECRET_NEVER_WRITE" not in unit_text
    assert "HL_PRIVATE_KEY" not in unit_text
    assert f"EnvironmentFile={env_file.resolve()}" in unit_text
    assert "--service" not in unit_text
    assert "--env-file" not in unit_text
    assert ["systemctl", "--user", "daemon-reload"] in recorded_cmds
    assert [
        "systemctl",
        "--user",
        "enable",
        "--now",
        "naughty-btc-live-bot.service",
    ] in recorded_cmds

    sig_flags = (
        "-s BTC --name sig-svc --port 9123 --exec-style passive_join "
        "--symbol-map BTC=BTCUSDT --service --quiet"
    )
    assert cli.main(["run", "signal-feed", strat_arg, *sig_flags.split()]) == 0
    sig_unit = (sd_dir / "naughty-sig-svc.service").read_text(encoding="utf-8")
    assert "run signal-feed" in sig_unit
    assert "--port 9123" in sig_unit
    assert "SIG_SECRET_NEVER_WRITE" not in sig_unit
    assert "NAUGHTY_SIGNAL_AUTH_TOKEN" not in sig_unit

    with LiveLedger.for_state_dir(state_dir) as led:
        start_ledger_session(
            led, "btc-live-bot", 25_000.0, timeframe="1m", strategy_name="ema_cross", mode="live"
        )
    events_file = state_dir / "events.jsonl"
    events_file.write_text('{"event":"test"}\n', encoding="utf-8")

    stop_payload = _run_json(capsys, ["stop", "btc-live-bot", "--clean", "--json"])
    assert stop_payload["stopped_via"] == "systemd"
    assert stop_payload["cleaned"] is True
    assert not unit_path.exists()
    assert (state_dir / LEDGER_FILENAME).is_file()
    assert events_file.is_file()
    manifest = load_run_manifest(state_dir)
    assert manifest is not None
    assert manifest.unit_name is None
    assert manifest.stopped_at_utc is not None

    rep = _run_json(capsys, ["report", "btc-live-bot", "--json"])
    assert rep["run"]["name"] == "btc-live-bot"
    assert rep["run"]["status"] == "stopped"


def test_cli_report_sections_limits_duration_color_json_and_csv(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    runs_root = tmp_path / "runs"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    state_dir = _seed_demo_run(
        runs_root / "alpha-paper", name="alpha-paper", stopped=True, n_trades=5
    )

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("PYTHON_COLORS", raising=False)
    assert cli.main(["report", "alpha-paper"]) == 0
    out_plain = capsys.readouterr().out
    assert "\033[" not in out_plain
    for heading in ("Run & PnL Summary", "Open Positions (1)", "Closed Trades (5)"):
        assert heading in out_plain

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli.main(["report", str(state_dir), "--section", "positions"]) == 0
    out_colored = capsys.readouterr().out
    assert "\033[" in out_colored
    assert "Run & PnL Summary" not in out_colored
    tbl_lines = [
        ln for ln in out_colored.splitlines() if ln.startswith(("┌", "├", "└", "│", "+", "|"))
    ]
    assert len({display_width(ln) for ln in tbl_lines}) == 1

    j_lim = _run_json(
        capsys, ["report", "alpha-paper", "--section", "trades", "--limit", "2", "--json"]
    )
    assert len(j_lim["trades"]) == 2
    assert j_lim["total_trades"] == 5

    j_all = _run_json(
        capsys, ["report", "alpha-paper", "--section", "trades", "--limit", "0", "--json"]
    )
    assert len(j_all["trades"]) == 5

    csv_dir = tmp_path / "report_csv"
    j_win = _run_json(
        capsys,
        ["report", "alpha-paper", "--duration", "4h", "--export-csv", str(csv_dir), "--json"],
    )
    assert j_win["run"]["duration"] == "4h"
    assert j_win["summary"]["closed_trades"] == 2
    for fname in ("summary.csv", "positions.csv", "trades.csv", "fills.csv", "equity.csv"):
        assert (csv_dir / fname).is_file()

    csv_q = tmp_path / "report_csv_q"
    assert cli.main(["report", "alpha-paper", "--export-csv", str(csv_q), "-q"]) == 0
    assert capsys.readouterr().out == ""
    assert (csv_q / "summary.csv").is_file()


def test_cli_clean_failure_diagnostics_on_bad_args_and_configs(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    project_dir, strat_file = starter_project
    strat_arg = str(strat_file)

    bad_exit_2_cases: list[tuple[list[str], str]] = [
        (["backtest", str(project_dir)], "directory"),
        (["backtest", str(tmp_path / "missing_strat.py")], "not found"),
        (["backtest", f"{strat_arg}:nonexistent_attr"], "not found"),
        (["backtest", strat_arg, "--param", "badformat"], "KEY=VALUE"),
        (["backtest", strat_arg, "--param", "123invalid=5"], "identifier"),
        (["backtest", strat_arg, "--capital", "nan"], "positive finite"),
        (["backtest", strat_arg, "--capital", "inf"], "positive finite"),
        (["backtest", strat_arg, "--capital", "0"], "positive finite"),
        (
            [
                "backtest",
                strat_arg,
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-10",
                "--duration",
                "5d",
            ],
            "Cannot combine",
        ),
        (["backtest", strat_arg, "--duration", "10b"], "Invalid --duration"),
        (["run", "paper", strat_arg, "--max-seconds", "nan"], "positive finite"),
        (["run", "signal-feed", strat_arg, "--port", "70000"], "--port"),
        (["run", "signal-feed", strat_arg, "--disconnect-flatten-after-ms", "-1"], "non-negative"),
        (["run", "signal-feed", strat_arg, "--max-notional-usd", "0"], "positive finite"),
        (["run", "signal-feed", strat_arg, "--symbol-map", "BTCUSDT"], "--symbol-map"),
        (["run", "signal-feed", strat_arg, "--symbol-map", "BTC="], "--symbol-map"),
        (["stop", str(tmp_path / "no_such_run")], "not found"),
        (["stop", str(tmp_path), "--timeout", "0"], "positive finite"),
        (["report", str(tmp_path / "no_such_run")], "not found"),
        (["report", str(tmp_path), "--limit", "-1"], "non-negative"),
        (["report", str(tmp_path), "--duration", "0h"], "Invalid --duration"),
    ]
    for argv, expected_substr in bad_exit_2_cases:
        assert cli.main(argv) == 2, f"Expected exit 2 for {argv}"
        err = capsys.readouterr().err
        assert "error:" in err
        assert expected_substr in err, f"Unexpected stderr for {argv}: {err!r}"

    bad_csv = tmp_path / "empty.csv"
    bad_csv.write_text("", encoding="utf-8")
    assert cli.main(["backtest", strat_arg, "--data", str(bad_csv), "--symbol", "BTC"]) == 1
    assert "Failed to read CSV" in capsys.readouterr().err

    no_ledger_dir = tmp_path / "no_ledger"
    no_ledger_dir.mkdir()
    assert cli.main(["report", str(no_ledger_dir)]) == 1
    assert "No ledger database found" in capsys.readouterr().err

    for bad_flag_argv in (
        ["run", "dry", strat_arg, "--confirm-live"],
        ["backtest", strat_arg, "--days", "7"],
        ["run", "paper", strat_arg, "--days", "7"],
        ["run", "paper", strat_arg, "--duration", "1h"],
        ["run", "live", strat_arg, "--duration", "1h"],
        ["report", str(tmp_path), "--days", "7"],
    ):
        with pytest.raises(SystemExit) as sys_exc:
            cli.main(bad_flag_argv)
        assert sys_exc.value.code == 2
        capsys.readouterr()


def test_top_level_all_trimmed_to_user_facing_surface() -> None:
    """Top-level nt.__all__ excludes internal AST/FSM/compiler/funding plumbing."""
    compiler_mod = importlib.import_module("naughty.compiler")
    expr_mod = importlib.import_module("naughty.expr")
    funding_mod = importlib.import_module("naughty.funding")
    live_mod = importlib.import_module("naughty.live")
    strategy_mod = importlib.import_module("naughty.strategy")
    streams_mod = importlib.import_module("naughty.streams")
    validation_mod = importlib.import_module("naughty.validation")

    top_all = set(nt.__all__)
    assert len(nt.__all__) == len(top_all)
    assert len(top_all) <= 100

    # Every exported name resolves cleanly on naughty
    for name in nt.__all__:
        assert hasattr(nt, name), f"Missing exported attribute nt.{name}"

    # Low-level internal AST/FSM/compiler/funding/protocol plumbing lives in submodules only
    internals: list[tuple[str, Any]] = [
        ("AdvanceClockEvent", funding_mod),
        ("RebalanceCutoffEvent", funding_mod),
        ("PendingPositionSnapshot", funding_mod),
        ("FundingLedgerFSM", funding_mod),
        ("PerpFundingModule", funding_mod),
        ("UniverseSelectExpr", strategy_mod),
        ("SlotSpec", strategy_mod),
        ("SessionRangeFieldExpr", expr_mod),
        ("BarStateExpr", expr_mod),
        ("NaughtyStrategy", compiler_mod),
        ("compile_strategy", compiler_mod),
        ("AdapterCapabilities", streams_mod),
        ("LiveLedger", live_mod),
        ("StateDirLock", live_mod),
        ("probabilistic_sharpe_ratio", validation_mod),
        ("cscv_pbo", validation_mod),
    ]
    for name, submod in internals:
        assert name not in top_all, f"Internal symbol {name!r} leaked into nt.__all__"
        assert not hasattr(nt, name), f"Internal symbol {name!r} leaked onto naughty module"
        assert hasattr(submod, name), f"Symbol {name!r} missing from {submod.__name__}"

    # Importing shadowed submodules must not clobber top-level nt.funding / nt.live / nt.strategy
    for sub in ("naughty.funding", "naughty.live", "naughty.strategy"):
        importlib.import_module(sub)
    assert isinstance(nt.funding, expr_mod.StreamField)
    assert callable(nt.live)
    assert callable(nt.strategy)


def test_cli_backtest_validate_and_sweep_parity(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    """CLI supports backtest --validate and naughty sweep with --where, --validate, --export."""
    _, strat_file = starter_project
    strat_arg = str(strat_file)

    def _reject_nonstandard(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    # 1. naughty backtest --validate (JSON + human)
    bt_val = _run_json(
        capsys,
        ["backtest", strat_arg, "--validate", "--n-trials", "5", "--seed", "7", "--json"],
        parse_constant=_reject_nonstandard,
    )
    assert set(bt_val["validation"]) == {"psr", "dsr", "bootstrap", "trade_mc", "stability"}
    assert bt_val["validation"]["dsr"]["n_trials"] == 5

    assert cli.main(["backtest", strat_arg, "--validate"]) == 0
    bt_out = capsys.readouterr().out
    assert "Probabilistic Sharpe Ratio (PSR)" in bt_out
    assert "Stability & Outlier Report" in bt_out

    # 2. naughty sweep with --where (bare & p.attr), --validate, --export, --tearsheet
    csv_out = tmp_path / "sweep.csv"
    pq_out = tmp_path / "sweep.parquet"
    ts_out = tmp_path / "best_sweep.html"
    sweep_json = _run_json(
        capsys,
        [
            "sweep",
            strat_arg,
            "--where",
            "fast <= 12 and slow == 24",
            "--max-workers",
            "1",
            "--sort-by",
            "sharpe",
            "--validate",
            "--pbo-partitions",
            "8",
            "--export",
            str(csv_out),
            "--tearsheet",
            str(ts_out),
            "--json",
        ],
        parse_constant=_reject_nonstandard,
    )
    assert sweep_json["template"] == "ema_cross"
    assert sweep_json["count"] == 4  # fast in {8, 12} x slow in {24} x stop_pct in {0.02, 0.03}
    assert len(sweep_json["results"]) == 4
    assert sweep_json["best"]["params"]["slow"] == 24
    assert set(sweep_json["validation"]) == {"dsr", "rademacher", "pbo", "plateau"}
    assert sweep_json["validation"]["pbo"] is not None
    assert sweep_json["validation"]["rademacher"]["n_variants"] == 4
    assert csv_out.is_file()
    assert ts_out.is_file()

    # --export-returns + --include-ledger chains multi-sweep candidate ledgers cleanly
    rets_pq = tmp_path / "sweep_returns.parquet"
    chained_pq = tmp_path / "chained_returns.parquet"
    assert (
        cli.main(
            [
                "sweep",
                strat_arg,
                "--where",
                "fast == 8 and slow == 24",
                "--max-workers",
                "1",
                "--export-returns",
                str(rets_pq),
                "--quiet",
            ]
        )
        == 0
    )
    assert rets_pq.is_file()

    chained_json = _run_json(
        capsys,
        [
            "sweep",
            strat_arg,
            "--where",
            "fast == 12 and slow == 24",
            "--max-workers",
            "1",
            "--include-ledger",
            str(rets_pq),
            "--export-returns",
            str(chained_pq),
            "--validate",
            "--rademacher-draws",
            "400",
            "--pbo-partitions",
            "8",
            "--json",
        ],
        parse_constant=_reject_nonstandard,
    )
    assert chained_json["count"] == 2
    assert chained_json["ledger_count"] == 4
    assert chained_json["validation"]["rademacher"]["n_variants"] == 4
    assert chained_json["validation"]["dsr"]["n_trials"] == 4
    assert chained_pq.is_file()

    for bad_argv in (
        ["sweep", strat_arg, "--export-returns", str(tmp_path / "bad.json")],
        ["sweep", strat_arg, "--include-ledger", str(tmp_path / "missing.parquet")],
    ):
        assert cli.main(bad_argv) == 2
        capsys.readouterr()

    # p.<name> syntax matches bare <name> syntax and exports .parquet + renders human table
    assert (
        cli.main(
            [
                "sweep",
                f"{strat_arg}:ema_cross",
                "--where",
                "p.fast == 8 and p.slow == 24",
                "--max-workers",
                "1",
                "--sort-by",
                "max_drawdown",
                "--top",
                "2",
                "--validate",
                "--pbo-partitions",
                "8",
                "--export",
                str(pq_out),
            ]
        )
        == 0
    )
    sweep_txt = capsys.readouterr().out
    assert "Sweep: ema_cross (2 combinations" in sweep_txt
    assert "Best params:" in sweep_txt
    assert "Rademacher Complexity" in sweep_txt
    assert "CSCV / PBO" in sweep_txt
    assert "Parameter Plateau Check" in sweep_txt
    assert pq_out.is_file()

    # Empty filtered sweep succeeds cleanly without crashing
    empty_sweep = _run_json(
        capsys,
        ["sweep", strat_arg, "--where", "fast > 9999", "--validate", "--json"],
    )
    assert empty_sweep["count"] == 0
    assert empty_sweep["best"] is None
    assert empty_sweep["validation"] is None


def test_cli_validate_layer1_mcpt_walk_forward_stress_and_errors(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    """naughty validate covers Layer-1 report, MCPT, Walk-Forward, Cost Stress, and error paths."""
    _, strat_file = starter_project
    strat_arg = str(strat_file)

    def _reject_nonstandard(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    # 1. Default Layer-1 report
    l1 = _run_json(
        capsys,
        [
            "validate",
            strat_arg,
            "--n-trials",
            "10",
            "--n-boot",
            "50",
            "--n-sims",
            "50",
            "--n-blocks",
            "4",
            "--json",
        ],
        parse_constant=_reject_nonstandard,
    )
    assert l1["checks"] == ["report"]
    assert l1["report"]["dsr"]["n_trials"] == 10
    assert l1["report"]["bootstrap"]["n_boot"] == 50

    # 2. Fixed-strategy MCPT + Cost Stress in one call
    mcpt_stress = _run_json(
        capsys,
        [
            "validate",
            strat_arg,
            "--mcpt",
            "--n-perms",
            "4",
            "--stress",
            "--multipliers",
            "1.0,2.0",
            "--max-workers",
            "1",
            "--json",
        ],
        parse_constant=_reject_nonstandard,
    )
    assert mcpt_stress["checks"] == ["mcpt", "stress"]
    assert mcpt_stress["mcpt"]["mode"] == "fixed"
    assert mcpt_stress["mcpt"]["n_perms"] == 4
    assert len(mcpt_stress["stress"]["points"]) == 2

    # 3. Template Walk-Forward with --where + --anchored + --embargo-bars + --warmup-bars
    wfa_tmpl = _run_json(
        capsys,
        [
            "validate",
            f"{strat_arg}:ema_cross",
            "--walk-forward",
            "--where",
            "fast == 8 and slow == 24",
            "--n-splits",
            "2",
            "--train-ratio",
            "0.6",
            "--anchored",
            "--embargo-bars",
            "2",
            "--warmup-bars",
            "10",
            "--max-workers",
            "1",
            "--json",
        ],
        parse_constant=_reject_nonstandard,
    )
    assert wfa_tmpl["checks"] == ["walk_forward"]
    assert wfa_tmpl["walk_forward"]["anchored"] is True
    assert len(wfa_tmpl["walk_forward"]["folds"]) == 2

    # 4. --all human-readable output covers all 4 validation sections
    assert (
        cli.main(
            [
                "validate",
                strat_arg,
                "--all",
                "--n-boot",
                "30",
                "--n-sims",
                "30",
                "--n-perms",
                "3",
                "--n-splits",
                "2",
                "--multipliers",
                "1.0,2.0",
                "--max-workers",
                "1",
            ]
        )
        == 0
    )
    all_out = capsys.readouterr().out
    for heading in (
        "Probabilistic Sharpe Ratio (PSR)",
        "MCPT (fixed",
        "Walk-Forward Analysis",
        "Cost Stress Test",
    ):
        assert heading in all_out

    # 5. Clean exit-2 diagnostics for invalid sweep & validate arguments
    bad_cases: list[tuple[list[str], str]] = [
        (["backtest", strat_arg, "--validate", "--n-trials", "0"], "--n-trials"),
        (["sweep", f"{strat_arg}:strategy"], "StrategyTemplate"),
        (["sweep", strat_arg, "--where", "__import__('os')"], "Unsupported syntax"),
        (["sweep", strat_arg, "--where", "fast <"], "Invalid --where"),
        (["sweep", strat_arg, "--where", "nonexistent > 1"], "Unknown parameter"),
        (["sweep", strat_arg, "--export", str(tmp_path / "bad.txt")], "Unsupported --export"),
        (["sweep", strat_arg, "--validate", "--pbo-partitions", "5"], "even integer"),
        (["sweep", strat_arg, "--validate", "--confidence", "1.0"], "strictly between 0 and 1"),
        (["validate", strat_arg, "--param", "fast=8", "--template"], "Cannot combine"),
        (["validate", strat_arg, "--param", "fast=8", "--where", "fast < slow"], "Cannot combine"),
        (
            ["validate", strat_arg, "--mcpt", "--oos-start", "2026-01-15", "--start-index", "5"],
            "Cannot combine",
        ),
        (["validate", strat_arg, "--mcpt", "--n-perms", "0"], "--n-perms"),
        (["validate", strat_arg, "--walk-forward", "--train-ratio", "1.2"], "strictly between"),
        (["validate", strat_arg, "--stress", "--multipliers", "1.0,-0.5"], "finite numbers >= 0"),
        (["validate", strat_arg, "--stress", "--multipliers", "bad"], "Invalid number"),
    ]
    for argv, expected_substr in bad_cases:
        assert cli.main(argv) == 2, f"Expected exit 2 for {argv}"
        err = capsys.readouterr().err
        assert "error:" in err
        assert expected_substr in err, f"Unexpected stderr for {argv}: {err!r}"


def test_cli_ps_and_list_fleet_inspection(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """`naughty ps` / `naughty list` inspects runs_root, surfacing RUNNING & STALE runs first."""
    runs_root = tmp_path / "runs"
    sd_dir = tmp_path / "systemd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))

    active_units = {"naughty-svc-live.service"}

    def _fake_systemctl(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        if cmd_list[2:3] == ["is-active"] and len(cmd_list) >= 4:
            is_act = cmd_list[3] in active_units
            return CommandResult(0 if is_act else 3, stdout="active\n" if is_act else "inactive\n")
        return CommandResult(0)

    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", _fake_systemctl)

    # 1. Missing/empty runs root returns cleanly with exit 0
    empty_payload = _run_json(capsys, ["ps", "--json"])
    assert empty_payload["counts"]["total"] == 0
    assert empty_payload["runs"] == []
    assert cli.main(["list"]) == 0
    assert "No runs found" in capsys.readouterr().out

    # 2. Seed diverse fleet: RUNNING (lock), RUNNING (systemd), STALE (crashed manifest),
    #    STALE (ledger-only), STOPPED, UNKNOWN, plus a hidden dot-directory (ignored)
    runs_root.mkdir(parents=True)
    (runs_root / ".ignored-hidden").mkdir()

    lock_run = runs_root / "alpha-lock"
    lock_run.mkdir()
    mark_manifest_started(
        state_dir=lock_run,
        name="alpha-lock",
        mode="paper",
        strategy_name="ema_cross",
        target="strategies/ema_cross.py",
        timeframe="1m",
        symbols=("BTC", "ETH"),
        pid=4242,
    )

    svc_run = runs_root / "svc-live"
    svc_run.mkdir()
    mark_manifest_started(
        state_dir=svc_run,
        name="svc-live",
        mode="live",
        strategy_name="trend_live",
        target="strategies/trend.py",
        timeframe="5m",
        symbols=("BTC", "ETH", "SOL", "DOGE"),
        pid=None,
        unit_name="naughty-svc-live.service",
        _default_current_pid=False,
    )

    crashed_run = runs_root / "crashed-bot"
    crashed_run.mkdir()
    mark_manifest_started(
        state_dir=crashed_run,
        name="crashed-bot",
        mode="paper",
        strategy_name="fade_bot",
        target="strategies/fade.py",
        timeframe="3m",
        symbols=("SOL",),
        pid=99999,
    )

    ledger_only = runs_root / "ledger-stale"
    ledger_only.mkdir()
    with LiveLedger.for_state_dir(ledger_only) as led:
        start_ledger_session(
            led,
            "ledger-stale",
            10_000.0,
            timeframe="15m",
            strategy_name="ledger_strat",
            mode="paper",
        )

    _seed_demo_run(runs_root / "clean-stopped", name="clean-stopped", stopped=True, n_trades=1)
    (runs_root / "mystery-dir").mkdir()

    with StateDirLock(lock_run):
        ps_json = _run_json(capsys, ["ps", "--json"])
        list_json = _run_json(capsys, ["list", "--json"])
        assert ps_json["counts"] == list_json["counts"]
        assert [r["name"] for r in ps_json["runs"]] == [r["name"] for r in list_json["runs"]]
        assert ps_json["counts"] == {
            "total": 6,
            "running": 2,
            "stale": 2,
            "stopped": 1,
            "unknown": 1,
        }
        # Ordering: RUNNING -> STALE -> STOPPED -> UNKNOWN, alphabetical within status
        assert [(r["name"], r["status"]) for r in ps_json["runs"]] == [
            ("alpha-lock", "running"),
            ("svc-live", "running"),
            ("crashed-bot", "stale"),
            ("ledger-stale", "stale"),
            ("clean-stopped", "stopped"),
            ("mystery-dir", "unknown"),
        ]
        # Ledger-only fallback surfaces strategy metadata even without run.json
        ledger_entry = next(r for r in ps_json["runs"] if r["name"] == "ledger-stale")
        assert ledger_entry["strategy_name"] == "ledger_strat"
        assert ledger_entry["timeframe"] == "15m"
        assert ledger_entry["has_ledger"] is True

        # Human output: colored aligned table + stale warning footer
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        assert cli.main(["ps"]) == 0
        out = capsys.readouterr().out
        assert "\033[" in out
        assert "RUNNING" in out
        assert "STALE" in out
        assert "BTC,ETH,SOL (+1)" in out
        assert "2 stale runs detected" in out
        assert "naughty logs <name>" in out
        tbl_lines = [ln for ln in out.splitlines() if ln.startswith(("┌", "├", "└", "│", "+", "|"))]
        assert len({display_width(ln) for ln in tbl_lines}) == 1

        # Status filters (comma-separated, repeatable, and --runs-dir override)
        urgent = _run_json(capsys, ["ps", "--status", "running,stale", "--json"])
        assert [r["name"] for r in urgent["runs"]] == [
            "alpha-lock",
            "svc-live",
            "crashed-bot",
            "ledger-stale",
        ]
        only_stale = _run_json(
            capsys, ["list", "--status", "stale", "--runs-dir", str(runs_root), "--json"]
        )
        assert [r["name"] for r in only_stale["runs"]] == ["crashed-bot", "ledger-stale"]
        assert cli.main(["ps", "--status", "all", "-q"]) == 0
        assert capsys.readouterr().out == ""

    # Clean exit-2 diagnostics on bad arguments
    not_a_dir = tmp_path / "plain_file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    for bad_argv, expected in (
        (["ps", "--status", "bogus"], "Invalid --status"),
        (["ps", "--runs-dir", str(not_a_dir)], "not a directory"),
    ):
        assert cli.main(bad_argv) == 2
        assert expected in capsys.readouterr().err


def test_cli_logs_events_and_journalctl(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """`naughty logs` reads/follows events.jsonl and falls back to / queries journalctl --user."""
    runs_root = tmp_path / "runs"
    sd_dir = tmp_path / "systemd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))

    journal_cmds: list[list[str]] = []
    journal_reply = [CommandResult(0, stdout="Dec 10 17:00:00 host naughty[1]: boot ok\n")]

    def _fake_runner(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        if cmd_list[0] == "journalctl":
            journal_cmds.append(cmd_list)
            return journal_reply[0]
        if cmd_list[2:3] == ["is-active"]:
            return CommandResult(3, stdout="inactive\n")
        return CommandResult(0)

    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", _fake_runner)

    # 1. Run with events.jsonl: pretty, --raw, --lines, --event, --since, --json, -q
    ev_run = runs_root / "ev-bot"
    ev_run.mkdir(parents=True)
    mark_manifest_started(
        state_dir=ev_run,
        name="ev-bot",
        mode="paper",
        strategy_name="ema_cross",
        target="strategies/ema_cross.py",
        timeframe="1m",
        symbols=("BTC",),
        unit_name="naughty-ev-bot.service",
    )
    events_file = ev_run / EVENTS_FILENAME
    sample_records = [
        {"ts_utc": "2026-01-01T00:00:00+00:00", "event": "state_restored", "path": "/tmp/s.json"},
        {"ts_utc": "2026-01-02T01:00:00+00:00", "event": "state_checkpoint", "seq": 1},
        {"ts_utc": "2026-01-02T02:00:00+00:00", "event": "poll_warning", "error": "timeout"},
        {"ts_utc": "2026-01-02T03:00:00+00:00", "event": "funding_settlement", "usd": 1.25},
    ]
    events_file.write_text(
        "\n".join(json.dumps(rec) for rec in sample_records) + "\nnot-valid-json\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli.main(["logs", "ev-bot", "-n", "3"]) == 0
    pretty_out = capsys.readouterr().out
    assert "poll_warning" in pretty_out
    assert "funding_settlement" in pretty_out
    assert "not-valid-json" in pretty_out
    assert "state_restored" not in pretty_out

    assert cli.main(["logs", "ev-bot", "--raw", "--lines", "1"]) == 0
    assert capsys.readouterr().out.strip() == "not-valid-json"

    filtered = _run_json(
        capsys,
        ["logs", "ev-bot", "--event", "poll_warning,state_restored", "--lines", "0", "--json"],
    )
    assert filtered["source"] == "events"
    assert filtered["total_matched"] == 2
    assert [e["event"] for e in filtered["events"]] == ["state_restored", "poll_warning"]

    since_res = _run_json(
        capsys,
        ["logs", str(ev_run), "--since", "2026-01-02T01:30:00+00:00", "--json"],
    )
    assert [e["event"] for e in since_res["events"]] == ["poll_warning", "funding_settlement"]

    assert cli.main(["logs", "ev-bot", "-q"]) == 0
    assert capsys.readouterr().out == ""

    # 2. Follow mode (-f) tails newly appended lines & handles truncation cleanly
    stop_ev = threading.Event()
    monkeypatch.setattr(cli, "_LOGS_FOLLOW_STOP_EVENT", stop_ev)

    def _append_then_stop() -> None:
        time.sleep(0.05)
        with events_file.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"ts_utc": "2026-01-02T04:00:00+00:00", "event": "live_tick", "seq": 9})
                + "\n"
            )
            fh.flush()
        time.sleep(0.25)
        events_file.write_text(
            json.dumps({"ts_utc": "2026-01-02T05:00:00+00:00", "event": "rotated_tick", "seq": 1})
            + "\n",
            encoding="utf-8",
        )
        time.sleep(0.25)
        stop_ev.set()

    writer = threading.Thread(target=_append_then_stop, daemon=True)
    writer.start()
    try:
        assert cli.main(["logs", "ev-bot", "-f", "-n", "1", "--json"]) == 0
    finally:
        stop_ev.set()
        writer.join(timeout=2.0)
        monkeypatch.setattr(cli, "_LOGS_FOLLOW_STOP_EVENT", None)
    ndjson_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert any(obj.get("event") == "live_tick" and obj.get("seq") == 9 for obj in ndjson_lines)
    assert any(obj.get("event") == "rotated_tick" and obj.get("seq") == 1 for obj in ndjson_lines)

    # 3. Explicit --source journal invokes journalctl --user (human, --json, -f, --since)
    assert cli.main(["logs", "ev-bot", "--source", "journal", "-n", "25", "--since", "1h"]) == 0
    assert "boot ok" in capsys.readouterr().out
    assert journal_cmds[-1][:6] == [
        "journalctl",
        "--user",
        "-u",
        "naughty-ev-bot.service",
        "--no-pager",
        "-n",
    ]
    assert "25" in journal_cmds[-1]
    assert "--since" in journal_cmds[-1]

    journal_reply[0] = CommandResult(0, stdout='{"MESSAGE":"started","PRIORITY":"6"}\n')
    j_json = _run_json(capsys, ["logs", "ev-bot", "--source", "journal", "--json"])
    assert j_json["source"] == "journal"
    assert j_json["unit_name"] == "naughty-ev-bot.service"
    assert j_json["entries"] == [{"MESSAGE": "started", "PRIORITY": "6"}]
    assert "-o" in journal_cmds[-1] and "json" in journal_cmds[-1]

    assert cli.main(["logs", "ev-bot", "--source", "journal", "-f", "-n", "0"]) == 0
    assert "started" in capsys.readouterr().out
    assert "-f" in journal_cmds[-1]
    assert "all" in journal_cmds[-1]

    # 4. Service-backed run without events.jsonl (startup crash) auto-falls back to journalctl
    crash_svc = runs_root / "crash-svc"
    crash_svc.mkdir()
    mark_manifest_started(
        state_dir=crash_svc,
        name="crash-svc",
        mode="live",
        strategy_name="boom",
        target="strategies/boom.py",
        timeframe="1m",
        symbols=("BTC",),
        pid=None,
        unit_name="naughty-crash-svc.service",
        _default_current_pid=False,
    )
    journal_reply[0] = CommandResult(0, stdout="Traceback: KeyError('HL_PRIVATE_KEY')\n")
    assert cli.main(["logs", "crash-svc"]) == 0
    assert "HL_PRIVATE_KEY" in capsys.readouterr().out
    assert "naughty-crash-svc.service" in journal_cmds[-1]

    # 5. journalctl non-zero exit raises clean ServiceError (exit 1)
    journal_reply[0] = CommandResult(1, stderr="No journal files were found.")
    assert cli.main(["logs", "crash-svc"]) == 1
    assert "journalctl --user failed" in capsys.readouterr().err

    # 6. Clean error diagnostics on invalid flags / missing logs
    no_logs_run = runs_root / "empty-run"
    no_logs_run.mkdir()
    assert cli.main(["logs", "empty-run"]) == 1
    assert "No logs found" in capsys.readouterr().err

    for bad_argv, expected in (
        (["logs", str(tmp_path / "missing-run")], "not found"),
        (["logs", "ev-bot", "--lines", "-1"], "non-negative"),
        (["logs", "ev-bot", "--source", "journal", "--event", "fill"], "--event"),
        (["logs", "ev-bot", "--source", "journal", "--raw"], "--raw"),
        (["logs", "ev-bot", "--since", "not-a-date"], "Invalid --since"),
    ):
        assert cli.main(bad_argv) == 2, f"Expected exit 2 for {bad_argv}"
        assert expected in capsys.readouterr().err


def test_license_and_financial_disclaimer_present() -> None:
    """Repository ships a canonical MIT LICENSE, PEP 639 metadata, and financial-loss disclaimer."""
    license_text = (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 voladelta" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license"] == "MIT"
    assert pyproject["project"]["license-files"] == ["LICENSE"]

    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Disclaimer" in readme_text
    assert "financial loss" in readme_text.lower()
    assert "## License" in readme_text


def test_cli_venue_universe_refresh_and_multivenue_secret_guards(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """Verify --venue/--universe-refresh-secs CLI+systemd parity & multi-venue secret guards."""
    _, strat_file = starter_project
    strat_arg = str(strat_file)
    calls = _patch_live_runners(monkeypatch)

    assert (
        cli.main(
            [
                "run",
                "paper",
                strat_arg,
                "--venue",
                "binance",
                "--universe-refresh-secs",
                "120",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert calls[-1][0] == "paper"
    assert calls[-1][1]["venue"] == "binance"
    assert calls[-1][1]["universe_refresh_secs"] == pytest.approx(120.0)

    assert (
        cli.main(
            [
                "run",
                "live",
                strat_arg,
                "--venue",
                "binance",
                "--universe-refresh-secs",
                "0",
                "--confirm-live",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert calls[-1][0] == "live"
    assert calls[-1][1]["venue"] == "binance"
    assert calls[-1][1]["universe_refresh_secs"] == pytest.approx(0.0)

    for bad_argv in (
        ["run", "paper", strat_arg, "--venue", "bogus_venue_xyz"],
        ["run", "paper", strat_arg, "--venue", "   "],
        ["run", "paper", strat_arg, "--universe-refresh-secs", "-1"],
    ):
        assert cli.main(bad_argv) == 2
        capsys.readouterr()

    exec_start = build_service_exec_start(
        mode="paper",
        target=strat_arg,
        state_dir=tmp_path / "svc_state",
        name="binance-svc",
        venue="binance",
        universe_refresh_secs=0.0,
    )
    assert "--venue binance" in exec_start
    assert "--universe-refresh-secs 0.0" in exec_start

    runs_root, sd_dir = tmp_path / "runs", tmp_path / "sd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))
    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", lambda _cmd: CommandResult(0))

    svc_payload = _run_json(
        capsys,
        [
            "run",
            "paper",
            strat_arg,
            "--name",
            "binance-paper-svc",
            "--venue",
            "binance",
            "--universe-refresh-secs",
            "120",
            "--service",
            "--json",
        ],
    )
    unit_text = Path(svc_payload["unit_path"]).read_text(encoding="utf-8")
    assert "--venue binance" in unit_text
    assert "--universe-refresh-secs 120.0" in unit_text

    for secret_key in (
        "BINANCE_API_SECRET",
        "OKX_API_PASSPHRASE",
        "FOO_PRIVATE_KEY",
        "BAR_API_SECRET",
        "CUSTOM_SECRET_KEY",
    ):
        with pytest.raises(ServiceError, match=secret_key):
            render_systemd_unit(
                name="bad-secret",
                mode="live",
                strategy_name="demo",
                exec_start=f"env {secret_key}=xyz naughty",
                working_dir=tmp_path,
            )
