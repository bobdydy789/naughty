"""Black-box CLI behavioral tests and dynamic fee configuration coverage.

Exercises ``naughty.cli.main([...])`` end-to-end across:
- Version, help examples, color/formatting env handling, and bundled agent skill parity.
- ``init`` project scaffolding, ``--force``, ``--skill-only``, and interactive TTY/non-TTY guards.
- ``backtest`` execution, parameter overrides, CSV/Parquet/directory data inputs, ``--duration``
  anchoring/conflicts, and strict RFC 8259 JSON output.
- Dynamic fee configuration: ``TieredFeeConfig``, ``TieredFeeModel`` (flat, causal tiered,
  empirical spread with clipping & causal fallback, pickle/sweep parity), ``Fees.max_spread_bps``,
  and CLI ``FEE_MODEL`` / ``build_fee_model`` discovery across backtest/paper/signal-feed/live.
- ``run`` subcommands (``dry``, ``paper``, ``signal-feed``, ``live``) including safety gates,
  ``--service`` systemd unit installation with secret guards, ``stop --clean`` state preservation,
  and ``report`` (sections, limits, duration windows, ANSI alignment, JSON, CSV).
- Clean failure diagnostics and exit codes on bad arguments, configs, and files.
"""

from __future__ import annotations

import io
import json
import pickle
import runpy
import threading
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import numpy as np
import polars as pl
import pytest
from nautilus_trader.execution import FeeModel
from nautilus_trader.model import InstrumentId

import naughty as nt
from naughty import cli
from naughty.expr import InvalidExprError, close
from naughty.live import (
    LEDGER_FILENAME,
    CommandResult,
    LiveLedger,
    LiveResult,
    display_width,
    load_run_manifest,
    mark_manifest_started,
    mark_manifest_stopped,
)
from naughty.runner import (
    PRESET_VENUES,
    Fees,
    FeeTierMode,
    TieredFeeConfig,
    TieredFeeModel,
    build_synthetic_instrument,
    run,
    sweep,
)
from naughty.strategy import Range, Strategy, strategy
from naughty.ta import sma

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


@strategy
def _sweep_fee_template(
    fast_n: Annotated[int, Range(2, 4, 1)] = 2,
    slow_n: Annotated[int, Range(4, 6, 2)] = 4,
) -> Strategy:
    return (
        Strategy(f"ma_{fast_n}_{slow_n}")
        .long(
            enter=sma(close, fast_n) > sma(close, slow_n),
            exit=sma(close, fast_n) < sma(close, slow_n),
        )
        .size(pct_equity=0.5)
    )


def _make_ohlcv_df(prices: list[float], *, spread: list[float] | None = None) -> pl.DataFrame:
    base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    data: dict[str, Any] = {
        "timestamp": [base_dt + timedelta(hours=i + 1) for i in range(len(prices))],
        "open": [p - 0.25 for p in prices],
        "high": [p + 1.0 for p in prices],
        "low": [p - 1.0 for p in prices],
        "close": prices,
        "volume": [100.0] * len(prices),
    }
    if spread is not None:
        data["spread"] = spread
    return pl.DataFrame(data)


def _make_hl_instrument(coin: str) -> Any:
    return build_synthetic_instrument(
        alias=coin,
        instrument_id=InstrumentId.from_str(f"{coin}-USD-PERP.HYPERLIQUID"),
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        price_precision=2,
    )


def _fake_live_result(
    mode: Literal["paper", "live"],
    strategy_name: str,
    timeframe: str,
    *,
    trader_id: str = "NAUGHTY-TEST",
    signal_feed_url: str | None = None,
) -> LiveResult:
    return LiveResult(
        mode=mode,
        strategy_name=strategy_name,
        trader_id=trader_id,
        timeframe=timeframe,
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
        signal_feed_url=signal_feed_url,
    )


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


@pytest.fixture(scope="module")
def starter_project(tmp_path_factory: TempPathFactory) -> tuple[Path, Path]:
    project_dir = tmp_path_factory.mktemp("starter") / "proj"
    assert cli.main(["init", str(project_dir), "--quiet"]) == 0
    return project_dir, project_dir / "strategies" / "ema_cross.py"


# ---------------------------------------------------------------------------
# 1. Version, Help, Color Env, and Bundled Agent Skill Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel", ["SKILL.md", "references/spec.md"])
def test_bundled_skill_matches_repo_agents_skill(rel: str) -> None:
    """Bundled skill files shipped in wheel templates stay byte-identical to .agents/skills."""
    repo_file = _REPO_ROOT / ".agents" / "skills" / "naughty" / rel
    bundled_file = _REPO_ROOT / "src" / "naughty" / "_templates" / "skill" / "naughty" / rel
    assert repo_file.is_file(), f"Missing repo skill file: {repo_file}"
    assert bundled_file.is_file(), f"Missing bundled skill file: {bundled_file}"
    assert bundled_file.read_bytes() == repo_file.read_bytes()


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
        ["run", "signal-feed", "--help"],
        ["run", "live", "--help"],
        ["stop", "--help"],
        ["report", "--help"],
    ):
        if "--help" in argv:
            with pytest.raises(SystemExit) as help_exc:
                cli.main(argv)
            assert help_exc.value.code == 0
        else:
            assert cli.main(argv) == 0
        assert "Examples:" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 2. `naughty init` Scaffolding, --force, --skill-only & TTY Guards
# ---------------------------------------------------------------------------


def test_cli_init_scaffolds_project_force_skill_only_and_tty_guards(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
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

    # Non-empty directory rejected without --force; succeeds with --force --quiet
    assert cli.main(["init", str(target)]) == 1
    err = capsys.readouterr().err
    assert "not empty" in err and "--force" in err
    assert cli.main(["init", str(target), "--force", "--quiet"]) == 0
    assert capsys.readouterr().out == ""

    # Interactive TTY prompt creates requested folder; non-TTY / --no-input fails with exit 2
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


# ---------------------------------------------------------------------------
# 3. `naughty backtest` & Duration / Data Input Behavior
# ---------------------------------------------------------------------------


def test_cli_backtest_data_formats_params_duration_and_direct_script(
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

    # Parameter overrides + capital + diagnose output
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

    # Parquet file, CSV file, and directory of CSVs produce identical backtest equity
    df_starter = runpy.run_path(str(strat_file))["load_data"](300)
    pq_path = tmp_path / "btc_1h.parquet"
    csv_path = tmp_path / "btc_1h.csv"
    csv_dir = tmp_path / "csv_dir"
    csv_dir.mkdir()
    df_starter.write_parquet(pq_path)
    df_starter.write_csv(csv_path)
    df_starter.write_csv(csv_dir / "BTC.csv")

    equities: list[float] = []
    for src in (pq_path, csv_path, csv_dir):
        assert (
            cli.main(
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
            == 0
        )
        equities.append(float(json.loads(capsys.readouterr().out)["final_equity"]))
    assert equities[1] == pytest.approx(equities[0])
    assert equities[2] == pytest.approx(equities[0])

    # --duration works on offline dataset
    assert cli.main(["backtest", str(strat_file), "--duration", "5d", "--quiet"]) == 0

    # Starter strategy script runs directly via __main__
    runpy.run_path(str(strat_file), run_name="__main__")
    assert "Plan: ema_cross" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 4. Dynamic Fee Configuration (TieredFeeModel, Fees.max_spread_bps & CLI Discovery)
# ---------------------------------------------------------------------------


def test_dynamic_fee_models_causality_spread_clipping_and_sweep_pickling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TieredFeeConfig/TieredFeeModel enforce strict causality, spread caps, and sweep pickling."""
    # Config defaults, immutability, coercion & validation
    cfg = TieredFeeConfig()
    assert cfg.mode is FeeTierMode.TIERED and cfg.majors == frozenset({"BTC", "ETH"})
    with pytest.raises(AttributeError):
        cast("Any", cfg).top_n = 10
    coerced = TieredFeeConfig(
        mode=cast("Any", "empirical_spread"),
        majors=cast("Any", [" BTC ", "ETH"]),
        major_rate=-0.0,
        max_spread_bps=-0.0,
    )
    assert coerced.mode is FeeTierMode.EMPIRICAL_SPREAD and coerced.major_rate == 0.0
    assert pickle.loads(pickle.dumps(coerced)) == coerced
    for bad_kw in (
        {"mode": "unknown"},
        {"majors": "BTC"},
        {"top_n": -1},
        {"major_rate": 1.0},
        {"max_spread_bps": float("nan")},
    ):
        with pytest.raises(InvalidExprError):
            TieredFeeConfig(**cast("Any", bad_kw))

    # Flat mode
    flat = TieredFeeModel.flat(0.0006)
    assert isinstance(flat, FeeModel)
    sol_inst = _make_hl_instrument("SOL")
    assert float(
        flat.get_commission(SimpleNamespace(ts_last=10), 5.0, 200.0, sol_inst).as_double()
    ) == pytest.approx(0.6)

    # Tiered mode: strict causality, duplicate timestamp last-write, case-preserving provider
    sol_ts = np.array([3_000, 1_000, 2_000, 2_000], dtype=np.int64)
    sol_top = np.array([False, True, True, False], dtype=np.bool_)
    seen: list[tuple[str, int]] = []

    def _prov(coin: str, ts_ns: int) -> float | None:
        seen.append((coin, ts_ns))
        return 0.00065 if coin == "kPEPE" and ts_ns >= 1_500 else None

    tiered = TieredFeeModel.tiered(
        majors=frozenset({"BTC", "ETH"}),
        major_rate=0.0004,
        top_n_rate=0.0007,
        other_rate=0.0012,
        rate_provider=_prov,
        schedule_by_sym={"SOL": (sol_ts, sol_top)},
    )
    assert tiered.rate_for("BTC-USD-PERP.HYPERLIQUID", ts_ns=0) == pytest.approx(0.0004)
    assert tiered.rate_for("SOL", ts_ns=999) == pytest.approx(0.0012)
    assert tiered.rate_for("SOL", ts_ns=1_500) == pytest.approx(0.0007)
    assert tiered.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0012)
    assert tiered.rate_for("kPEPE-USD-PERP.HYPERLIQUID", ts_ns=1_500) == pytest.approx(0.00065)
    assert ("kPEPE", 1_500) in seen

    # Empirical spread mode: clipping (negative -> 0, spike -> cap) + causal tiered fallback
    emp = TieredFeeModel.empirical_spread(
        taker_rate=0.00045,
        max_spread_bps=100.0,
        major_rate=0.0005,
        top_n_rate=0.0007,
        other_rate=0.0010,
        schedule_by_sym={
            "BTC": (np.array([1_000, 2_000, 3_000], dtype=np.int64), np.array([4.0, -3.0, 500.0])),
            "SOL": (np.array([1_000, 2_000], dtype=np.int64), np.array([20.0, float("nan")])),
        },
        tier_schedule_by_sym={
            "SOL": (np.array([1_500], dtype=np.int64), np.array([True], dtype=np.bool_)),
        },
    )
    assert emp.rate_for("BTC", ts_ns=999) == pytest.approx(0.0005)
    assert emp.rate_for("BTC", ts_ns=1_500) == pytest.approx(0.00045 + 0.5 * 4.0 * 1e-4)
    assert emp.rate_for("BTC", ts_ns=2_500) == pytest.approx(0.00045)
    assert emp.rate_for("BTC", ts_ns=3_000) == pytest.approx(0.00045 + 0.5 * 100.0 * 1e-4)
    assert emp.rate_for("SOL", ts_ns=2_000) == pytest.approx(0.0007)
    assert pickle.loads(pickle.dumps(emp)).rate_for("BTC", ts_ns=1_500) == pytest.approx(
        emp.rate_for("BTC", ts_ns=1_500)
    )

    # Multisymbol backtest distinguishes major < top_n < other cost tiers
    prices = [100.0, 102.0, 105.0, 103.0, 101.0, 106.0, 110.0, 108.0]
    df = _make_ohlcv_df(prices)
    t0_ns = int(df.get_column("timestamp").dt.epoch("ns")[0])
    strat = (
        Strategy("tier_e2e")
        .long(enter=close > close.lag(1), exit=close < close.lag(1))
        .size(pct_equity=0.5)
    )
    tier_bt_model = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}),
        major_rate=0.0005,
        top_n_rate=0.0050,
        other_rate=0.0200,
        schedule_by_sym={
            "SOL": (np.array([t0_ns], dtype=np.int64), np.array([True], dtype=np.bool_))
        },
    )
    eq_btc = run(
        strat, data={"BTC": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=tier_bt_model
    ).final_equity
    eq_sol = run(
        strat, data={"SOL": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=tier_bt_model
    ).final_equity
    eq_doge = run(
        strat, data={"DOGE": df}, timeframe="1h", venue="HYPERLIQUID_PERP", fee_model=tier_bt_model
    ).final_equity
    assert eq_btc > eq_sol > eq_doge

    # Fees.max_spread_bps caps extreme spread spikes in backtest
    df_spike = _make_ohlcv_df(prices, spread=[10.0] * len(prices))
    eq_uncapped = run(
        strat,
        data={"BTC": df_spike},
        timeframe="1h",
        capital=10_000.0,
        venue="HYPERLIQUID_PERP",
        fees=Fees(taker=0.00045, include_spread=True),
    ).final_equity
    eq_capped = run(
        strat,
        data={"BTC": df_spike},
        timeframe="1h",
        capital=10_000.0,
        venue="HYPERLIQUID_PERP",
        fees=Fees(taker=0.00045, include_spread=True, max_spread_bps=20.0),
    ).final_equity
    assert eq_capped > eq_uncapped + 50.0

    # Parallel sweep parity for picklable TieredFeeModel + graceful serial fallback for closures
    seq_res = sweep(
        _sweep_fee_template,
        data={"BTC": df},
        timeframe="1h",
        capital=10_000.0,
        where=lambda p: bool(p.fast_n == 2),
        max_workers=1,
        venue="HYPERLIQUID_PERP",
        fee_model=tier_bt_model,
    )
    par_res = sweep(
        _sweep_fee_template,
        data={"BTC": df},
        timeframe="1h",
        capital=10_000.0,
        where=lambda p: bool(p.fast_n == 2),
        max_workers=2,
        venue="HYPERLIQUID_PERP",
        fee_model=tier_bt_model,
    )
    for r_s, r_p in zip(seq_res.results, par_res.results, strict=True):
        assert r_s.final_equity == pytest.approx(r_p.final_equity)

    live_rate = 0.0030
    closure_model = TieredFeeModel.tiered(
        majors=frozenset(), rate_provider=lambda _c, _t: live_rate
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="naughty.runner.sweep"):
        closure_par = sweep(
            _sweep_fee_template,
            data={"BTC": df},
            timeframe="1h",
            capital=10_000.0,
            where=lambda p: bool(p.fast_n == 2),
            max_workers=2,
            venue="HYPERLIQUID_PERP",
            fee_model=closure_model,
        )
    assert any("TieredFeeModel" in rec.message for rec in caplog.records)
    assert len(closure_par) == 2


def test_cli_dynamic_fee_discovery_precedence_wiring_and_validation(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """CLI discovers FEE_MODEL / build_fee_model and wires backtest/paper/signal-feed (not live)."""
    header = """
from datetime import UTC, datetime, timedelta
import polars as pl
import naughty as nt
from naughty.runner import TieredFeeModel

TIMEFRAME = "1h"
SYMBOL = "BTC"

def load_data():
    base = datetime(2025, 1, 1, tzinfo=UTC)
    prices = [100.0, 102.0, 105.0, 103.0, 101.0, 106.0, 110.0, 108.0]
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i + 1) for i in range(len(prices))],
        "open": [p - 0.2 for p in prices],
        "high": [p + 1.0 for p in prices],
        "low": [p - 1.0 for p in prices],
        "close": prices,
        "volume": [100.0] * len(prices),
    })

@nt.strategy
def cli_fee_strat(fast: int = 2) -> nt.Strategy:
    return (
        nt.Strategy("cli_fee_strat")
        .long(enter=nt.close > nt.close.lag(1), exit=nt.close < nt.close.lag(1))
        .size(pct_equity=0.5)
    )
"""
    low_file = tmp_path / "low_fee.py"
    low_file.write_text(header + "\nFEE_MODEL = TieredFeeModel.flat(0.0001)\n", encoding="utf-8")
    high_file = tmp_path / "high_fee.py"
    high_file.write_text(header + "\nFEE_MODEL = TieredFeeModel.flat(0.01)\n", encoding="utf-8")
    factory_file = tmp_path / "factory_fee.py"
    factory_file.write_text(
        header
        + "\nFEE_MODEL = TieredFeeModel.flat(0.0099)\n"
        + "def build_fee_model(strategy, **params):\n"
        + "    assert strategy.name == 'cli_fee_strat'\n"
        + "    return TieredFeeModel.flat(0.0002 if params.get('fast') == 7 else 0.02)\n",
        encoding="utf-8",
    )
    none_factory_file = tmp_path / "none_fee.py"
    none_factory_file.write_text(
        header
        + "\nFEE_MODEL = TieredFeeModel.flat(0.05)\n"
        + "def build_fee_model():\n"
        + "    return None\n",
        encoding="utf-8",
    )

    # Backtest picks up FEE_MODEL and build_fee_model (which takes precedence over FEE_MODEL)
    assert cli.main(["backtest", str(low_file), "--json"]) == 0
    low_eq = json.loads(capsys.readouterr().out)["final_equity"]
    assert cli.main(["backtest", str(high_file), "--json"]) == 0
    high_eq = json.loads(capsys.readouterr().out)["final_equity"]
    assert low_eq > high_eq + 500.0

    assert cli.main(["backtest", str(factory_file), "--param", "fast=7", "--json"]) == 0
    fac_low_eq = json.loads(capsys.readouterr().out)["final_equity"]
    assert cli.main(["backtest", str(factory_file), "--param", "fast=3", "--json"]) == 0
    fac_high_eq = json.loads(capsys.readouterr().out)["final_equity"]
    assert fac_low_eq > fac_high_eq + 500.0

    # Wiring into paper, signal-feed, and exclusion from live
    recorded: list[tuple[str, dict[str, Any]]] = []

    def _stub(name: str) -> Callable[..., LiveResult]:
        def _fn(strat: Strategy, **kwargs: Any) -> LiveResult:
            recorded.append((name, kwargs))
            mode: Literal["paper", "live"] = "live" if name == "live" else "paper"
            return _fake_live_result(mode, strat.name, kwargs["timeframe"])

        return _fn

    monkeypatch.setattr(nt, "paper", _stub("paper"))
    monkeypatch.setattr(nt, "signal_feed", _stub("signal_feed"))
    monkeypatch.setattr(nt, "live", _stub("live"))

    assert cli.main(["run", "paper", str(high_file), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)
    assert recorded[-1][1]["fee_model"].config.flat_rate == pytest.approx(0.01)

    assert cli.main(["run", "paper", str(none_factory_file), "--quiet"]) == 0
    assert recorded[-1][1]["fee_model"] is None

    assert cli.main(["run", "signal-feed", str(high_file), "--quiet"]) == 0
    assert isinstance(recorded[-1][1]["fee_model"], TieredFeeModel)

    assert cli.main(["run", "live", str(high_file), "--confirm-live", "--quiet"]) == 0
    assert "fee_model" not in recorded[-1][1]

    # Validation errors on bad FEE_MODEL / build_fee_model return exit code 2
    for idx, (bad_snippet, expected_err) in enumerate(
        (
            ("FEE_MODEL = 0.001\n", "FEE_MODEL"),
            ("build_fee_model = 'not_callable'\n", "callable"),
            ("def build_fee_model():\n    return 0.001\n", "expected Nautilus FeeModel"),
            ("def build_fee_model(missing_required_arg):\n    return None\n", "build_fee_model"),
        )
    ):
        bad_file = tmp_path / f"bad_fee_{idx}.py"
        bad_file.write_text(
            "import naughty as nt\nstrategy = nt.Strategy('bad').weights(nt.close * 0.0)\n"
            + bad_snippet,
            encoding="utf-8",
        )
        assert cli.main(["run", "dry", str(bad_file), "--symbol", "BTC"]) == 2
        assert expected_err in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 5. `naughty run` (dry, paper, signal-feed, live), Service & Report Commands
# ---------------------------------------------------------------------------


def test_cli_run_dry_paper_signal_feed_and_live_dispatch(
    starter_project: tuple[Path, Path],
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    _, strat_file = starter_project

    # run dry + --verify-parity
    assert cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert (dry["mode"], dry["status"], dry["compile"]) == ("dry", "ok", "ok")
    assert dry["traded_symbols"] == ["BTC"]

    assert (
        cli.main(["run", "dry", str(strat_file), "--symbol", "BTC", "--verify-parity", "--json"])
        == 0
    )
    parity = json.loads(capsys.readouterr().out)
    assert parity["status"] == "ok" and parity["parity"]["passed"] is True

    # --debug accepted both before and after subcommand
    for argv in (
        ["run", "dry", str(strat_file), "--symbol", "BTC", "--debug", "--quiet"],
        ["--debug", "run", "dry", str(strat_file), "--symbol", "BTC", "--quiet"],
    ):
        assert cli.main(argv) == 0

    # paper / signal-feed / live dispatch + --confirm-live safety gate
    calls: list[tuple[str, dict[str, Any]]] = []

    def _rec(kind: str) -> Callable[..., LiveResult]:
        def _fn(strat: Strategy, **kwargs: Any) -> LiveResult:
            calls.append((kind, {"strategy": strat.name, **kwargs}))
            mode: Literal["paper", "live"] = "live" if kind == "live" else "paper"
            return _fake_live_result(
                mode,
                strat.name,
                kwargs["timeframe"],
                signal_feed_url="ws://127.0.0.1:9123" if kind == "signal_feed" else None,
            )

        return _fn

    monkeypatch.setattr(nt, "paper", _rec("paper"))
    monkeypatch.setattr(nt, "signal_feed", _rec("signal_feed"))
    monkeypatch.setattr(nt, "live", _rec("live"))
    monkeypatch.setenv("NAUGHTY_SIGNAL_AUTH_TOKEN", "env-secret-tok")

    assert (
        cli.main(
            [
                "run",
                "paper",
                str(strat_file),
                "--symbol",
                "BTC",
                "-t",
                "1m",
                "--capital",
                "25000",
                "--max-seconds",
                "15",
                "--hydrate-warmup",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["mode"] == "paper"
    assert calls[-1][1]["capital"] == 25_000.0
    assert calls[-1][1]["hydrate_warmup"] is True
    assert isinstance(calls[-1][1]["stop_event"], threading.Event)

    assert (
        cli.main(
            [
                "run",
                "signal-feed",
                str(strat_file),
                "-s",
                "BTC",
                "-t",
                "5m",
                "--host",
                "0.0.0.0",
                "--port",
                "9123",
                "--account",
                "hl-acct",
                "--advertise-url",
                "ws://host.docker.internal:9123",
                "--exec-style",
                "chase_limit",
                "--disconnect-flatten-after-ms",
                "12000",
                "--max-notional-usd",
                "25000",
                "--symbol-map",
                "BTC=BTCUSDT",
                "--json",
            ]
        )
        == 0
    )
    sf_out = json.loads(capsys.readouterr().out)
    assert sf_out["signal_feed_url"] == "ws://127.0.0.1:9123"
    sf_kw = calls[-1][1]
    assert sf_kw["auth_token"] == "env-secret-tok"
    assert sf_kw["symbol_map"] == {"BTC": "BTCUSDT"}
    assert sf_kw["announce"] is False  # suppressed in --json mode

    # live without --confirm-live fails fast (exit 2) without calling nt.live
    before_live = len(calls)
    assert cli.main(["run", "live", str(strat_file), "--symbol", "BTC"]) == 2
    assert "--confirm-live" in capsys.readouterr().err
    assert len(calls) == before_live

    assert (
        cli.main(["run", "live", str(strat_file), "--symbol", "BTC", "-t", "1m", "--confirm-live"])
        == 0
    )
    assert "LiveResult(mode=live" in capsys.readouterr().out
    assert calls[-1][0] == "live" and calls[-1][1]["confirm_live"] is True


def test_cli_service_install_stop_clean_and_report_e2e(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    """Service install never writes secrets; stop --clean deletes unit but keeps ledger."""
    _, strat_file = starter_project
    runs_root = tmp_path / "runs"
    sd_dir = tmp_path / "systemd_user"
    monkeypatch.setenv("NAUGHTY_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("NAUGHTY_SYSTEMD_USER_DIR", str(sd_dir))
    monkeypatch.setenv("HL_PRIVATE_KEY", "0xSUPER_SECRET_NEVER_WRITE")
    monkeypatch.setenv("NAUGHTY_SIGNAL_AUTH_TOKEN", "SIG_SECRET_NEVER_WRITE")

    active_units: set[str] = set()
    recorded_cmds: list[list[str]] = []

    def _fake_systemctl(cmd: Any) -> CommandResult:
        cmd_list = [str(c) for c in cmd]
        recorded_cmds.append(cmd_list)
        if len(cmd_list) >= 5 and cmd_list[2] == "enable" and cmd_list[3] == "--now":
            active_units.add(cmd_list[4])
        elif len(cmd_list) >= 4 and cmd_list[2] == "stop":
            active_units.discard(cmd_list[3])
        elif len(cmd_list) >= 4 and cmd_list[2] == "is-active":
            is_act = cmd_list[3] in active_units
            return CommandResult(0 if is_act else 3, stdout="active\n" if is_act else "inactive\n")
        return CommandResult(0)

    monkeypatch.setattr(cli, "_SERVICE_COMMAND_RUNNER", _fake_systemctl)

    # live --service without --confirm-live fails fast and writes no unit
    assert cli.main(["run", "live", str(strat_file), "--service"]) == 2
    capsys.readouterr()
    assert not sd_dir.exists()

    # --env-file without --service or missing file fails with exit 2
    env_file = tmp_path / "live.env"
    env_file.write_text("HL_PRIVATE_KEY=0xfrom_file\n", encoding="utf-8")
    assert cli.main(["run", "paper", str(strat_file), "--env-file", str(env_file)]) == 2
    capsys.readouterr()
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

    # Valid live --service installs unit cleanly without inline secrets
    assert (
        cli.main(
            [
                "run",
                "live",
                str(strat_file),
                "--symbol",
                "BTC",
                "-t",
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
        == 0
    )
    inst_payload = json.loads(capsys.readouterr().out)
    unit_path = Path(inst_payload["unit_path"])
    state_dir = Path(inst_payload["state_dir"])
    assert unit_path.is_file()
    unit_text = unit_path.read_text(encoding="utf-8")
    assert "0xSUPER_SECRET_NEVER_WRITE" not in unit_text
    assert "HL_PRIVATE_KEY" not in unit_text
    assert f"EnvironmentFile={env_file.resolve()}" in unit_text
    assert "--service" not in unit_text and "--env-file" not in unit_text
    assert ["systemctl", "--user", "daemon-reload"] in recorded_cmds
    assert [
        "systemctl",
        "--user",
        "enable",
        "--now",
        "naughty-btc-live-bot.service",
    ] in recorded_cmds

    # Signal-feed --service includes feed flags without leaking NAUGHTY_SIGNAL_AUTH_TOKEN
    assert (
        cli.main(
            [
                "run",
                "signal-feed",
                str(strat_file),
                "-s",
                "BTC",
                "--name",
                "sig-svc",
                "--port",
                "9123",
                "--exec-style",
                "passive_join",
                "--symbol-map",
                "BTC=BTCUSDT",
                "--service",
                "--quiet",
            ]
        )
        == 0
    )
    sig_unit = (sd_dir / "naughty-sig-svc.service").read_text(encoding="utf-8")
    assert "run signal-feed" in sig_unit and "--port 9123" in sig_unit
    assert "SIG_SECRET_NEVER_WRITE" not in sig_unit and "NAUGHTY_SIGNAL_AUTH_TOKEN" not in sig_unit

    # Seed ledger in state_dir, then verify stop --clean preserves ledger & events for report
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

    assert cli.main(["stop", "btc-live-bot", "--clean", "--json"]) == 0
    stop_payload = json.loads(capsys.readouterr().out)
    assert stop_payload["stopped_via"] == "systemd" and stop_payload["cleaned"] is True
    assert not unit_path.exists()
    assert (state_dir / LEDGER_FILENAME).is_file() and events_file.is_file()
    manifest = load_run_manifest(state_dir)
    assert (
        manifest is not None and manifest.unit_name is None and manifest.stopped_at_utc is not None
    )

    # Report still works on cleaned run
    assert cli.main(["report", "btc-live-bot", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["run"]["name"] == "btc-live-bot" and rep["run"]["status"] == "stopped"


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

    # Plain report with NO_COLOR
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("PYTHON_COLORS", raising=False)
    assert cli.main(["report", "alpha-paper"]) == 0
    out_plain = capsys.readouterr().out
    assert "\033[" not in out_plain
    assert (
        "Run & PnL Summary" in out_plain
        and "Open Positions (1)" in out_plain
        and "Closed Trades (5)" in out_plain
    )

    # FORCE_COLOR keeps all table lines identical visible width
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli.main(["report", str(state_dir), "--section", "positions"]) == 0
    out_colored = capsys.readouterr().out
    assert "\033[" in out_colored and "Run & PnL Summary" not in out_colored
    tbl_lines = [
        ln for ln in out_colored.splitlines() if ln.startswith(("┌", "├", "└", "│", "+", "|"))
    ]
    assert len({display_width(ln) for ln in tbl_lines}) == 1

    # --limit and --limit 0
    assert cli.main(["report", "alpha-paper", "--section", "trades", "--limit", "2", "--json"]) == 0
    j_lim = json.loads(capsys.readouterr().out)
    assert len(j_lim["trades"]) == 2 and j_lim["total_trades"] == 5

    assert cli.main(["report", "alpha-paper", "--section", "trades", "--limit", "0", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["trades"]) == 5

    # --duration window + --export-csv + --json + --quiet
    csv_dir = tmp_path / "report_csv"
    assert (
        cli.main(
            ["report", "alpha-paper", "--duration", "4h", "--export-csv", str(csv_dir), "--json"]
        )
        == 0
    )
    j_win = json.loads(capsys.readouterr().out)
    assert j_win["run"]["duration"] == "4h" and j_win["summary"]["closed_trades"] == 2
    for fname in ("summary.csv", "positions.csv", "trades.csv", "fills.csv", "equity.csv"):
        assert (csv_dir / fname).is_file()

    csv_q = tmp_path / "report_csv_q"
    assert cli.main(["report", "alpha-paper", "--export-csv", str(csv_q), "-q"]) == 0
    assert capsys.readouterr().out == "" and (csv_q / "summary.csv").is_file()


# ---------------------------------------------------------------------------
# 6. Clean Failure Diagnostics on Bad Args, Configs, and Missing Files
# ---------------------------------------------------------------------------


def test_cli_clean_failure_diagnostics_on_bad_args_and_configs(
    starter_project: tuple[Path, Path],
    tmp_path: Path,
    capsys: CaptureFixture[str],
) -> None:
    project_dir, strat_file = starter_project

    # Exit code 2 validation failures with clear error: message on stderr
    bad_exit_2_cases: list[tuple[list[str], str]] = [
        (["backtest", str(project_dir)], "directory"),
        (["backtest", str(tmp_path / "missing_strat.py")], "not found"),
        (["backtest", f"{strat_file}:nonexistent_attr"], "not found"),
        (["backtest", str(strat_file), "--param", "badformat"], "KEY=VALUE"),
        (["backtest", str(strat_file), "--param", "123invalid=5"], "identifier"),
        (["backtest", str(strat_file), "--capital", "nan"], "positive finite"),
        (["backtest", str(strat_file), "--capital", "inf"], "positive finite"),
        (["backtest", str(strat_file), "--capital", "0"], "positive finite"),
        (
            [
                "backtest",
                str(strat_file),
                "--start",
                "2026-01-01",
                "--end",
                "2026-01-10",
                "--duration",
                "5d",
            ],
            "Cannot combine",
        ),
        (["backtest", str(strat_file), "--duration", "10b"], "Invalid --duration"),
        (["run", "paper", str(strat_file), "--max-seconds", "nan"], "positive finite"),
        (["run", "signal-feed", str(strat_file), "--port", "70000"], "--port"),
        (
            ["run", "signal-feed", str(strat_file), "--disconnect-flatten-after-ms", "-1"],
            "non-negative",
        ),
        (["run", "signal-feed", str(strat_file), "--max-notional-usd", "0"], "positive finite"),
        (["run", "signal-feed", str(strat_file), "--symbol-map", "BTCUSDT"], "--symbol-map"),
        (["run", "signal-feed", str(strat_file), "--symbol-map", "BTC="], "--symbol-map"),
        (["stop", str(tmp_path / "no_such_run")], "not found"),
        (["stop", str(tmp_path), "--timeout", "0"], "positive finite"),
        (["report", str(tmp_path / "no_such_run")], "not found"),
        (["report", str(tmp_path), "--limit", "-1"], "non-negative"),
        (["report", str(tmp_path), "--duration", "0h"], "Invalid --duration"),
    ]
    for argv, expected_substr in bad_exit_2_cases:
        assert cli.main(argv) == 2, f"Expected exit 2 for {argv}"
        err = capsys.readouterr().err
        assert "error:" in err and expected_substr in err, f"Unexpected stderr for {argv}: {err!r}"

    # Empty CSV fails cleanly with exit 1
    bad_csv = tmp_path / "empty.csv"
    bad_csv.write_text("", encoding="utf-8")
    assert cli.main(["backtest", str(strat_file), "--data", str(bad_csv), "--symbol", "BTC"]) == 1
    assert "Failed to read CSV" in capsys.readouterr().err

    # Report on existing dir without ledger.db fails cleanly with exit 1
    no_ledger_dir = tmp_path / "no_ledger"
    no_ledger_dir.mkdir()
    assert cli.main(["report", str(no_ledger_dir)]) == 1
    assert "No ledger database found" in capsys.readouterr().err

    # Unsupported CLI flags fail via argparse with SystemExit(2)
    for bad_flag_argv in (
        ["run", "dry", str(strat_file), "--confirm-live"],
        ["backtest", str(strat_file), "--days", "7"],
        ["run", "paper", str(strat_file), "--days", "7"],
        ["run", "paper", str(strat_file), "--duration", "1h"],
        ["run", "live", str(strat_file), "--duration", "1h"],
        ["report", str(tmp_path), "--days", "7"],
    ):
        with pytest.raises(SystemExit) as sys_exc:
            cli.main(bad_flag_argv)
        assert sys_exc.value.code == 2
        capsys.readouterr()
