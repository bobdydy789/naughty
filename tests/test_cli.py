"""Tests for the naughty CLI (`init`, `backtest`, `run [dry|paper|live]`) and bundled templates."""

from __future__ import annotations

import io
import json
import runpy
import threading
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import naughty as nt
from naughty import cli
from naughty.live import LiveResult

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTtyStdin(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeNonTtyStdin(io.StringIO):
    def isatty(self) -> bool:
        return False


def test_bundled_skill_matches_repo_agents_skill() -> None:
    repo_skill = _REPO_ROOT / ".agents" / "skills" / "naughty"
    bundled_skill = _REPO_ROOT / "src" / "naughty" / "_templates" / "skill" / "naughty"

    for rel in ("SKILL.md", "references/spec.md"):
        repo_file = repo_skill / rel
        bundled_file = bundled_skill / rel
        assert repo_file.is_file(), f"Missing repo skill file: {repo_file}"
        assert bundled_file.is_file(), f"Missing bundled skill file: {bundled_file}"
        assert bundled_file.read_bytes() == repo_file.read_bytes(), (
            f"Bundled skill file {bundled_file} drifted from {repo_file}"
        )


def test_cli_version_and_help_examples(capsys: CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert f"naughty {nt.__version__}" in capsys.readouterr().out

    for argv in (
        [],
        ["init", "--help"],
        ["backtest", "--help"],
        ["run"],
        ["run", "--help"],
        ["run", "dry", "--help"],
        ["run", "paper", "--help"],
        ["run", "live", "--help"],
    ):
        if "--help" in argv:
            with pytest.raises(SystemExit) as help_exc:
                cli.main(argv)
            assert help_exc.value.code == 0
        else:
            assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert "Examples:" in out


def test_color_env_handling(monkeypatch: MonkeyPatch) -> None:
    tty_stream = _FakeTtyStdin()
    non_tty_stream = _FakeNonTtyStdin()

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert cli._use_color(tty_stream) is True
    assert cli._use_color(non_tty_stream) is False

    monkeypatch.setenv("NO_COLOR", "1")
    assert cli._use_color(tty_stream) is False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert cli._use_color(tty_stream) is False

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli._use_color(non_tty_stream) is True


def test_init_scaffolds_project_and_respects_force(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    target = tmp_path / "My Quant Bot"
    rc = cli.main(["init", str(target), "--json"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "init"
    assert payload["project_name"] == "my-quant-bot"
    assert payload["naughty_version"] == nt.__version__

    expected_files = (
        "pyproject.toml",
        ".python-version",
        ".gitignore",
        "AGENTS.md",
        "README.md",
        "strategies/ema_cross.py",
        ".agents/skills/naughty/SKILL.md",
        ".agents/skills/naughty/references/spec.md",
    )
    for rel in expected_files:
        assert (target / rel).is_file(), f"Missing scaffolded file: {rel}"

    pyproject = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "my-quant-bot"
    assert pyproject["project"]["requires-python"] == ">=3.15"
    assert f"naughty>={nt.__version__}" in pyproject["project"]["dependencies"]
    assert pyproject["tool"]["uv"]["prerelease"] == "allow"

    # Re-running without --force must fail with actionable error + hint.
    rc_fail = cli.main(["init", str(target)])
    assert rc_fail == 1
    err = capsys.readouterr().err
    assert "not empty" in err
    assert "--force" in err

    # Re-running with --force succeeds quietly with -q.
    rc_force = cli.main(["init", str(target), "--force", "--quiet"])
    assert rc_force == 0
    assert capsys.readouterr().out == ""


def test_init_prompts_when_folder_omitted_on_tty(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", _FakeTtyStdin("alpha-desk\n"))

    rc = cli.main(["init"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Project folder" in captured.err
    assert (tmp_path / "alpha-desk" / "strategies" / "ema_cross.py").is_file()
    assert (tmp_path / "alpha-desk" / "AGENTS.md").is_file()


def test_init_empty_non_tty_fails_fast(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", _FakeNonTtyStdin(""))

    rc = cli.main(["init"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Missing target folder" in err


def test_init_skill_only_updates_in_place_without_clobbering(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_readme = tmp_path / "README.md"
    custom_readme.write_text("# Keep me intact\n", encoding="utf-8")

    # --skill-only defaults to '.' even when stdin is non-interactive.
    monkeypatch.setattr("sys.stdin", _FakeNonTtyStdin(""))
    rc = cli.main(["init", "--skill-only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Updated" in out
    assert (tmp_path / ".agents" / "skills" / "naughty" / "SKILL.md").is_file()
    assert (tmp_path / ".agents" / "skills" / "naughty" / "references" / "spec.md").is_file()
    assert custom_readme.read_text(encoding="utf-8") == "# Keep me intact\n"
    assert not (tmp_path / "pyproject.toml").exists()


def test_backtest_and_direct_execution_of_starter_ema_cross(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "starter"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    strat_file = project_dir / "strategies" / "ema_cross.py"

    # 1. Default backtest via CLI with --json (must be strict RFC 8259 JSON, no NaN/Infinity)
    rc = cli.main(["backtest", str(strat_file), "--json"])
    assert rc == 0
    raw_json = capsys.readouterr().out

    def _reject_nonstandard(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    payload = json.loads(raw_json, parse_constant=_reject_nonstandard)
    assert payload["strategy"] == "ema_cross"
    assert payload["timeframe"] == "1h"
    assert payload["metrics"]["trade_count"] > 0

    # 2. Override @nt.strategy parameters via --param
    rc_param = cli.main(
        [
            "backtest",
            str(strat_file),
            "--param",
            "fast=8",
            "--param",
            "slow=24",
            "--capital",
            "50000",
            "--diagnose",
        ]
    )
    assert rc_param == 0
    out = capsys.readouterr().out
    assert "ema_cross" in out
    assert "Diagnostics:" in out

    # 3. Load from a real Parquet file via --data
    parquet_path = tmp_path / "btc_1h.parquet"
    mod_ns = runpy.run_path(str(strat_file))
    df = mod_ns["load_data"](300)
    df.write_parquet(parquet_path)

    rc_pq = cli.main(
        [
            "backtest",
            str(strat_file),
            "--data",
            str(parquet_path),
            "--timeframe",
            "1h",
            "--symbol",
            "BTC",
            "--json",
        ]
    )
    assert rc_pq == 0
    pq_payload = json.loads(capsys.readouterr().out)
    assert pq_payload["strategy"] == "ema_cross"

    # 4. Running the starter file directly as `python strategies/ema_cross.py` works cleanly.
    runpy.run_path(str(strat_file), run_name="__main__")
    direct_out = capsys.readouterr().out
    assert "Plan: ema_cross" in direct_out


def test_run_dry_and_verify_parity_on_starter_strategy(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "dry-check"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    strat_file = project_dir / "strategies" / "ema_cross.py"

    rc = cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry"
    assert payload["status"] == "ok"
    assert payload["compile"] == "ok"
    assert payload["traded_symbols"] == ["BTC"]

    rc_parity = cli.main(
        ["run", "dry", str(strat_file), "--symbol", "BTC", "--verify-parity", "--json"]
    )
    assert rc_parity == 0
    parity_payload = json.loads(capsys.readouterr().out)
    assert parity_payload["status"] == "ok"
    assert parity_payload["parity"]["passed"] is True
    assert parity_payload["parity"]["compared_bars"] > 0


def test_run_paper_and_live_dispatch_and_safety_gate(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "live-check"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    strat_file = project_dir / "strategies" / "ema_cross.py"

    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_result(mode: str, timeframe: str) -> LiveResult:
        return LiveResult(
            mode="paper" if mode == "paper" else "live",
            strategy_name="ema_cross",
            trader_id="NAUGHTY-TEST",
            timeframe=timeframe,
            environment="mainnet",
            traded_symbols=("BTC",),
            reference_symbols=(),
            elapsed_seconds=1.25,
            quotes_received=10,
            trades_received=5,
            bars_received=2,
            mark_updates=2,
            index_updates=2,
            funding_updates=1,
            aux_updates=0,
            warmup_bars_loaded=0,
        )

    def _fake_paper(strategy: nt.Strategy, **kwargs: Any) -> LiveResult:
        calls.append(("paper", {"strategy": strategy.name, **kwargs}))
        return _fake_result("paper", kwargs["timeframe"])

    def _fake_live(strategy: nt.Strategy, **kwargs: Any) -> LiveResult:
        calls.append(("live", {"strategy": strategy.name, **kwargs}))
        return _fake_result("live", kwargs["timeframe"])

    monkeypatch.setattr(nt, "paper", _fake_paper)
    monkeypatch.setattr(nt, "live", _fake_live)

    # Paper mode forwards flags + stop_event cleanly.
    rc_paper = cli.main(
        [
            "run",
            "paper",
            str(strat_file),
            "--symbol",
            "BTC",
            "--timeframe",
            "1m",
            "--capital",
            "25000",
            "--max-seconds",
            "15",
            "--hydrate-warmup",
            "--json",
        ]
    )
    assert rc_paper == 0
    paper_payload = json.loads(capsys.readouterr().out)
    assert paper_payload["mode"] == "paper"
    assert calls[-1][0] == "paper"
    assert calls[-1][1]["capital"] == 25_000.0
    assert calls[-1][1]["max_seconds"] == 15.0
    assert calls[-1][1]["hydrate_warmup"] is True
    assert isinstance(calls[-1][1]["stop_event"], threading.Event)

    # Live mode without --confirm-live refuses immediately (exit code 2).
    rc_live_blocked = cli.main(["run", "live", str(strat_file), "--symbol", "BTC"])
    assert rc_live_blocked == 2
    assert "--confirm-live" in capsys.readouterr().err
    assert len(calls) == 1

    # Live mode with --confirm-live delegates cleanly.
    rc_live_ok = cli.main(
        [
            "run",
            "live",
            str(strat_file),
            "--symbol",
            "BTC",
            "--timeframe",
            "1m",
            "--max-seconds",
            "10",
            "--confirm-live",
        ]
    )
    assert rc_live_ok == 0
    assert "LiveResult(mode=live" in capsys.readouterr().out
    assert calls[-1][0] == "live"
    assert calls[-1][1]["confirm_live"] is True


def test_cli_strict_flag_validation_and_edge_cases(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "edge-check"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    strat_file = project_dir / "strategies" / "ema_cross.py"

    # Cross-mode flags are rejected by nested run subparsers (exit code 2).
    with pytest.raises(SystemExit) as bad_flag_exc:
        cli.main(["run", "dry", str(strat_file), "--confirm-live"])
    assert bad_flag_exc.value.code == 2
    capsys.readouterr()

    # NaN / inf / non-positive numeric guards fail fast with exit code 2.
    assert cli.main(["backtest", str(strat_file), "--capital", "nan"]) == 2
    assert cli.main(["backtest", str(strat_file), "--capital", "inf"]) == 2
    assert cli.main(["run", "paper", str(strat_file), "--max-seconds", "nan"]) == 2
    capsys.readouterr()

    # Passing a directory instead of a .py file fails cleanly with exit code 2.
    assert cli.main(["backtest", str(project_dir)]) == 2
    assert "directory" in capsys.readouterr().err

    # --debug works after the subcommand as well as before it.
    assert cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--debug", "--quiet"]) == 0
    assert cli.main(["--debug", "run", "dry", str(strat_file), "--symbol", "BTC", "--quiet"]) == 0

    # Dry-run instrument resolution handles perps, HIP-3, and already-qualified IDs.
    resolved = cli._dry_run_instruments(
        ("BTC", "xyz:XYZ100", "BTCUSDT-PERP.BINANCE"),
        ("^VIX", "NQ=F.TRADFI"),
    )
    assert resolved == {
        "BTC": "BTC-USD-PERP.HYPERLIQUID",
        "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
        "BTCUSDT-PERP.BINANCE": "BTCUSDT-PERP.BINANCE",
        "^VIX": "^VIX.TRADFI",
        "NQ=F.TRADFI": "NQ=F.TRADFI",
    }

    # Strict JSON sanitizer converts NaN / Inf to None.
    assert cli._sanitize_json_value({"a": float("inf"), "b": float("nan"), "c": 1.5}) == {
        "a": None,
        "b": None,
        "c": 1.5,
    }
