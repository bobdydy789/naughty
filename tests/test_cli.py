"""Tests for the naughty CLI (`init`, `backtest`, `run [dry|paper|live]`) and bundled templates."""

import io
import json
import runpy
import threading
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

import naughty as nt
from naughty import cli
from naughty.live import LiveResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from _pytest.tmpdir import TempPathFactory

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeStream(io.StringIO):
    def __init__(self, initial_value: str = "", *, tty: bool = False) -> None:
        super().__init__(initial_value)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.fixture(scope="module")
def starter_project(tmp_path_factory: TempPathFactory) -> tuple[Path, Path]:
    project_dir = tmp_path_factory.mktemp("starter") / "proj"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    return project_dir, project_dir / "strategies" / "ema_cross.py"


@pytest.mark.parametrize("rel", ["SKILL.md", "references/spec.md"])
def test_bundled_skill_matches_repo_agents_skill(rel: str) -> None:
    repo_file = _REPO_ROOT / ".agents" / "skills" / "naughty" / rel
    bundled_file = _REPO_ROOT / "src" / "naughty" / "_templates" / "skill" / "naughty" / rel
    assert repo_file.is_file(), f"Missing repo skill file: {repo_file}"
    assert bundled_file.is_file(), f"Missing bundled skill file: {bundled_file}"
    assert bundled_file.read_bytes() == repo_file.read_bytes()


def test_cli_version(capsys: CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert f"naughty {nt.__version__}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["init", "--help"],
        ["backtest", "--help"],
        ["run"],
        ["run", "--help"],
        ["run", "dry", "--help"],
        ["run", "paper", "--help"],
        ["run", "live", "--help"],
        ["stop", "--help"],
        ["report", "--help"],
    ],
)
def test_cli_help_examples(argv: list[str], capsys: CaptureFixture[str]) -> None:
    if "--help" in argv:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 0
    else:
        assert cli.main(argv) == 0
    assert "Examples:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("env", "is_tty", "expected"),
    [
        ({"TERM": "xterm-256color"}, True, True),
        ({"TERM": "xterm-256color"}, False, False),
        ({"TERM": "xterm-256color", "NO_COLOR": "1"}, True, False),
        ({"TERM": "dumb"}, True, False),
        ({"TERM": "dumb", "FORCE_COLOR": "1"}, False, True),
        ({"TERM": "xterm-256color", "PYTHON_COLORS": "0"}, True, False),
        ({"TERM": "xterm-256color", "FORCE_COLOR": "1", "PYTHON_COLORS": "0"}, True, False),
        ({"TERM": "dumb", "NO_COLOR": "1", "PYTHON_COLORS": "1"}, False, True),
    ],
)
def test_color_env_handling(
    env: dict[str, str],
    is_tty: bool,
    expected: bool,
    monkeypatch: MonkeyPatch,
) -> None:
    for var in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR", "TERM"):
        monkeypatch.delenv(var, raising=False)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    assert cli._use_color(_FakeStream(tty=is_tty)) is expected


def test_argparse_backtick_color_markup(monkeypatch: MonkeyPatch) -> None:
    for var in ("PYTHON_COLORS", "NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    plain_help = cli._build_parser().format_help()
    assert "\x1b[" not in plain_help
    assert "`naughty init my-quant-project`" in plain_help

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    colored_help = cli._build_parser().format_help()
    assert "\x1b[" in colored_help
    assert "naughty init my-quant-project" in colored_help
    assert "`naughty init my-quant-project`" not in colored_help


def test_init_scaffolds_project_and_respects_force(
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    target = tmp_path / "My Quant Bot"
    assert cli.main(["init", str(target), "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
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
        ".agents/skills/naughty/references/spec.md",
    ):
        assert (target / rel).is_file(), f"Missing scaffolded file: {rel}"

    pyproject = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "my-quant-bot"
    assert pyproject["project"]["requires-python"] == ">=3.15"
    assert f"naughty>={nt.__version__}" in pyproject["project"]["dependencies"]
    assert pyproject["tool"]["uv"]["prerelease"] == "allow"

    assert cli.main(["init", str(target)]) == 1
    err = capsys.readouterr().err
    assert "not empty" in err and "--force" in err

    assert cli.main(["init", str(target), "--force", "--quiet"]) == 0
    assert capsys.readouterr().out == ""


def test_init_tty_prompt_and_non_tty_guard(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", _FakeStream("alpha-desk\n", tty=True))
    assert cli.main(["init"]) == 0
    assert "Project folder" in capsys.readouterr().err
    assert (tmp_path / "alpha-desk" / "strategies" / "ema_cross.py").is_file()
    assert (tmp_path / "alpha-desk" / "AGENTS.md").is_file()

    monkeypatch.setattr("sys.stdin", _FakeStream("", tty=False))
    assert cli.main(["init"]) == 2
    assert "Missing target folder" in capsys.readouterr().err


def test_init_skill_only_updates_in_place_without_clobbering(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_readme = tmp_path / "README.md"
    custom_readme.write_text("# Keep me intact\n", encoding="utf-8")
    monkeypatch.setattr("sys.stdin", _FakeStream("", tty=False))

    assert cli.main(["init", "--skill-only"]) == 0
    assert "Updated" in capsys.readouterr().out
    assert (tmp_path / ".agents" / "skills" / "naughty" / "SKILL.md").is_file()
    assert (tmp_path / ".agents" / "skills" / "naughty" / "references" / "spec.md").is_file()
    assert custom_readme.read_text(encoding="utf-8") == "# Keep me intact\n"
    assert not (tmp_path / "pyproject.toml").exists()


def test_backtest_and_direct_execution_of_starter_ema_cross(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project

    def _reject_nonstandard(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    assert cli.main(["backtest", str(strat_file), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_nonstandard)
    assert payload["strategy"] == "ema_cross"
    assert payload["timeframe"] == "1h"
    assert payload["metrics"]["trade_count"] > 0

    rc = cli.main(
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
    assert rc == 0
    out = capsys.readouterr().out
    assert "ema_cross" in out and "Diagnostics:" in out

    df_starter = runpy.run_path(str(strat_file))["load_data"](300)
    pq_path, csv_path, csv_dir = (
        tmp_path / "btc_1h.parquet",
        tmp_path / "btc_1h.csv",
        tmp_path / "csv_dir",
    )
    csv_dir.mkdir()
    df_starter.write_parquet(pq_path)
    df_starter.write_csv(csv_path)
    df_starter.write_csv(csv_dir / "BTC.csv")

    payloads = []
    for src in (pq_path, csv_path, csv_dir):
        rc_src = cli.main(
            [
                "backtest",
                str(strat_file),
                "--data",
                str(src),
                "--timeframe",
                "1h",
                "--symbol",
                "BTC",
                "--json",
            ]
        )
        assert rc_src == 0
        payloads.append(json.loads(capsys.readouterr().out))
    assert payloads[0]["strategy"] == "ema_cross"
    for p in payloads[1:]:
        assert p["final_equity"] == pytest.approx(payloads[0]["final_equity"])

    bad_csv = tmp_path / "empty.csv"
    bad_csv.write_text("", encoding="utf-8")
    assert cli.main(["backtest", str(strat_file), "--data", str(bad_csv), "--symbol", "BTC"]) == 1
    assert "Failed to read CSV" in capsys.readouterr().err

    runpy.run_path(str(strat_file), run_name="__main__")
    assert "Plan: ema_cross" in capsys.readouterr().out


def test_run_dry_and_verify_parity_on_starter_strategy(
    starter_project: tuple[Path, Path],
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project

    assert cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["mode"], payload["status"], payload["compile"]) == ("dry", "ok", "ok")
    assert payload["traded_symbols"] == ["BTC"]

    rc = cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--verify-parity", "--json"])
    assert rc == 0
    parity_payload = json.loads(capsys.readouterr().out)
    assert parity_payload["status"] == "ok"
    assert parity_payload["parity"]["passed"] is True
    assert parity_payload["parity"]["compared_bars"] > 0


def test_run_paper_and_live_dispatch_and_safety_gate(
    starter_project: tuple[Path, Path],
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project
    calls: list[tuple[str, dict[str, Any]]] = []

    def _recorder(mode: Literal["paper", "live"]) -> Callable[..., LiveResult]:
        def _fake(strategy: nt.Strategy, **kwargs: Any) -> LiveResult:
            calls.append((mode, {"strategy": strategy.name, **kwargs}))
            return LiveResult(
                mode=mode,
                strategy_name="ema_cross",
                trader_id="NAUGHTY-TEST",
                timeframe=kwargs["timeframe"],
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

        return _fake

    monkeypatch.setattr(nt, "paper", _recorder("paper"))
    monkeypatch.setattr(nt, "live", _recorder("live"))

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
    assert json.loads(capsys.readouterr().out)["mode"] == "paper"
    assert calls[-1][0] == "paper"
    assert calls[-1][1]["capital"] == 25_000.0
    assert calls[-1][1]["max_seconds"] == 15.0
    assert calls[-1][1]["hydrate_warmup"] is True
    assert isinstance(calls[-1][1]["stop_event"], threading.Event)

    assert cli.main(["run", "live", str(strat_file), "--symbol", "BTC"]) == 2
    assert "--confirm-live" in capsys.readouterr().err
    assert len(calls) == 1

    rc_live = cli.main(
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
    assert rc_live == 0
    assert "LiveResult(mode=live" in capsys.readouterr().out
    assert calls[-1][0] == "live" and calls[-1][1]["confirm_live"] is True


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["backtest", "{strat}", "--capital", "nan"],
        ["backtest", "{strat}", "--capital", "inf"],
        ["run", "paper", "{strat}", "--max-seconds", "nan"],
    ],
)
def test_cli_non_finite_numeric_guards(
    starter_project: tuple[Path, Path],
    bad_argv: list[str],
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project
    argv = [str(strat_file) if tok == "{strat}" else tok for tok in bad_argv]
    assert cli.main(argv) == 2
    capsys.readouterr()


def test_cli_strict_flag_validation_and_edge_cases(
    starter_project: tuple[Path, Path],
    capsys: CaptureFixture[str],
) -> None:
    project_dir, strat_file = starter_project

    with pytest.raises(SystemExit) as bad_flag_exc:
        cli.main(["run", "dry", str(strat_file), "--confirm-live"])
    assert bad_flag_exc.value.code == 2
    capsys.readouterr()

    assert cli.main(["backtest", str(project_dir)]) == 2
    assert "directory" in capsys.readouterr().err

    for argv in (
        ["run", "dry", str(strat_file), "--symbol", "BTC", "--debug", "--quiet"],
        ["--debug", "run", "dry", str(strat_file), "--symbol", "BTC", "--quiet"],
    ):
        assert cli.main(argv) == 0

    assert cli._dry_run_instruments(
        ("BTC", "xyz:XYZ100", "BTCUSDT-PERP.BINANCE"),
        ("^VIX", "NQ=F.TRADFI"),
    ) == {
        "BTC": "BTC-USD-PERP.HYPERLIQUID",
        "xyz:XYZ100": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
        "BTCUSDT-PERP.BINANCE": "BTCUSDT-PERP.BINANCE",
        "^VIX": "^VIX.TRADFI",
        "NQ=F.TRADFI": "NQ=F.TRADFI",
    }
    assert cli._sanitize_json_value({"a": float("inf"), "b": float("nan"), "c": 1.5}) == {
        "a": None,
        "b": None,
        "c": 1.5,
    }
