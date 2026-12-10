"""Tests for quant metrics, drawdown episodes, and multi-format tearsheets (terminal/md/uPlot)."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import naughty as nt
from naughty import cli
from naughty.runner import results as _results
from naughty.runner import tearsheet as _tearsheet
from naughty.ta import close, sma


def _make_wave_df(n: int = 90, *, step: timedelta = timedelta(days=1)) -> pl.DataFrame:
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    idx = np.arange(n, dtype=np.float64)
    c = 100.0 + 0.35 * idx + 9.0 * np.sin(2.0 * math.pi * idx / 18.0)
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + 1.5
    lo = np.minimum(o, c) - 1.5
    ts = [t0 + step * i for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": np.full(n, 1_000.0),
        }
    )


def _run_sample_backtest(n: int = 90, *, step: timedelta = timedelta(days=1)) -> nt.BacktestResult:
    tf = "1d" if step == timedelta(days=1) else "1h"
    df = _make_wave_df(n, step=step)
    strat = (
        nt.Strategy("wave_trend")
        .long(enter=close > sma(5), exit=close < sma(5))
        .short(enter=close < sma(12), exit=close > sma(12))
        .size(pct_equity=0.5)
        .stop_loss(pct=0.06)
    )
    return nt.run(strat, data=df, timeframe=tf, symbol="BTC", capital=10_000.0)


def test_quant_metrics_math_and_drawdown_episodes() -> None:
    """Verify hand-computed quant metrics (VaR/CVaR, Ulcer, Omega, Martin, DD episodes, streaks)."""
    # Constructed equity path with two distinct drawdowns:
    # Peak 100 -> 90 (-10%, dur 2b) -> 110 (recov) -> 88 (-20%, dur 2b, unrecovered)
    day_ns = 86_400 * 1_000_000_000
    eq_ts = np.array([1_700_000_000_000_000_000 + i * day_ns for i in range(6)], dtype=np.int64)
    eq_vals = np.array([100.0, 90.0, 110.0, 110.0, 99.0, 88.0], dtype=np.float64)

    res = _results._compute_metrics_and_frames(
        strategy_name="synthetic_dd",
        params={"k": 1},
        timeframe="1d",
        initial_capital=100.0,
        final_equity=88.0,
        equity_points=[],
        positions=[],
        orders=[],
        watched_records=[],
        raw_diagnostics={},
        equity_arrays=(eq_ts, eq_vals),
    )

    m = res.metrics
    assert m["max_drawdown"] == pytest.approx(0.20, abs=1e-12)
    assert m["avg_drawdown"] == pytest.approx(0.15, abs=1e-12)
    assert m["time_underwater_pct"] == pytest.approx(3.0 / 6.0, abs=1e-12)
    assert m["max_drawdown_duration_bars"] == 2
    assert m["max_drawdown_duration_days"] >= 2.0

    # Ulcer Index = sqrt(mean(dd^2)), dd = [0, 0.1, 0, 0, 0.1, 0.2]
    expected_ulcer = math.sqrt((0.1**2 + 0.1**2 + 0.2**2) / 6.0)
    assert m["ulcer_index"] == pytest.approx(expected_ulcer, abs=1e-12)
    assert m["martin_ratio"] == pytest.approx(float(m["cagr"]) / expected_ulcer, abs=1e-12)
    assert m["recovery_factor"] == pytest.approx(float(m["total_return"]) / 0.20, abs=1e-12)

    # Step returns from initial_capital=100: [0, -0.10, +20/90, 0, -0.10, -11/99]
    rets = np.array([0.0, -0.10, 20.0 / 90.0, 0.0, -0.10, -11.0 / 99.0])
    expected_vol = float(np.std(rets, ddof=1)) * math.sqrt(365.25)
    assert m["volatility"] == pytest.approx(expected_vol, abs=1e-12)
    pos_sum = float(np.sum(np.maximum(rets, 0.0)))
    neg_sum = abs(float(np.sum(np.minimum(rets, 0.0))))
    assert m["omega"] == pytest.approx(pos_sum / neg_sum, abs=1e-12)
    assert m["gain_to_pain"] == pytest.approx(float(np.sum(rets)) / neg_sum, abs=1e-12)
    assert float(m["cvar_95"]) <= float(m["var_95"])
    assert float(m["var_99"]) <= float(m["var_95"])

    dd_df = res.drawdowns(top=5)
    assert dd_df.height == 2
    assert dd_df["rank"].to_list() == [1, 2]
    assert dd_df["depth"].to_list() == pytest.approx([0.20, 0.10], abs=1e-12)
    assert dd_df["recovered"].to_list() == [False, True]
    assert dd_df["recovery_ts"][0] is None
    assert dd_df["recovery_ts"][1] == int(eq_ts[2])

    # Streak helper sanity
    assert _results._compute_trade_streaks([10.0, 5.0, -2.0, -3.0, -1.0, 4.0]) == (2, 3)


def test_tearsheet_works_without_pandas_or_plotly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify terminal, markdown, and uPlot HTML tearsheets require zero pandas or plotly."""
    res = _run_sample_backtest(90)

    # Block pandas and plotly completely to prove zero runtime dependency.
    monkeypatch.setitem(sys.modules, "pandas", None)
    monkeypatch.setitem(sys.modules, "plotly", None)

    # 1. Terminal string (default when path=None)
    term_text = res.tearsheet()
    assert isinstance(term_text, str)
    assert "wave_trend" in term_text
    assert "Equity Curve" in term_text
    assert "Underwater Drawdown" in term_text
    assert "Returns & Ratios" in term_text
    assert "Monthly Returns" in term_text
    # Contains Unicode Braille characters (U+2800..U+28FF)
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in term_text)

    # 2. Markdown string & file auto-detection (.md)
    md_path = res.tearsheet(tmp_path / "report.md")
    assert isinstance(md_path, Path)
    md_text = md_path.read_text(encoding="utf-8")
    assert md_text.startswith("# Tearsheet: wave_trend")
    assert "## Performance Summary" in md_text
    assert "## Equity & Drawdown" in md_text
    assert "```text" in md_text
    assert "## Monthly Returns" in md_text
    assert "## Top Drawdown Episodes" in md_text

    # 3. HTML / uPlot via CDN + IBM Plex Mono + tabular-nums + auto light/dark theme
    html_path = res.tearsheet(tmp_path / "report.html")
    assert isinstance(html_path, Path)
    html_text = html_path.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net/npm/uplot@" in html_text
    assert "function renderFallback(" in html_text
    assert "uPlot CDN unavailable" not in html_text
    assert "fonts.googleapis.com/css2?family=IBM+Plex+Mono" in html_text
    assert "font-variant-numeric: tabular-nums" in html_text
    assert 'font-feature-settings: "tnum" 1' in html_text
    assert "@media (prefers-color-scheme: dark)" in html_text
    assert 'id="btn-theme"' in html_text
    assert "plotly" not in html_text.lower()
    # Auto theme does not pin data-theme on <html>
    assert '<html lang="en">' in html_text

    # Explicit light & dark themes pin data-theme
    light_html = res.tearsheet(None, format="html", theme="light")
    assert '<html lang="en" data-theme="light">' in light_html
    dark_html = res.tearsheet(None, format="html", theme="nautilus_dark")
    assert '<html lang="en" data-theme="dark">' in dark_html

    # 4. Structured JSON-safe tearsheet_stats() for coding agents
    stats = res.tearsheet_stats()
    encoded = json.dumps(stats, allow_nan=False)
    decoded: dict[str, Any] = json.loads(encoded)
    assert {"returns", "risk", "trades", "validation", "drawdowns", "monthly"} <= set(decoded)
    assert decoded["trades"]["trade_count"] == res.metrics["trade_count"]
    assert 0.0 <= float(res.metrics["exposure_pct"]) <= 1.0


def test_tearsheet_benchmark_and_xss_and_lttb() -> None:
    """Verify benchmark alpha/beta/correlation, HTML title escaping, and LTTB extrema retention."""
    res = _run_sample_backtest(60)
    eq_df = res.equity_curve()

    # Comparing a strategy against its own equity curve yields beta=1, corr=1, alpha=0, excess=0.
    stats = res.tearsheet_stats(benchmark=eq_df)
    b = stats["benchmark"]
    assert b is not None
    assert b["beta"] == pytest.approx(1.0, abs=1e-9)
    assert b["correlation"] == pytest.approx(1.0, abs=1e-9)
    assert b["alpha"] == pytest.approx(0.0, abs=1e-9)
    assert b["excess_return"] == pytest.approx(0.0, abs=1e-9)

    # Sequence/array benchmark also works and renders in terminal, markdown, and HTML.
    bench_arr = eq_df["equity"].to_numpy() * 0.5
    md = res.tearsheet(None, format="markdown", benchmark=bench_arr)
    assert "## Benchmark Comparison" in md
    term = res.tearsheet(None, format="terminal", benchmark=bench_arr)
    assert "Benchmark" in term

    # XSS / script-breakout escaping in title
    evil_title = 'Test </script><img src=x onerror="alert(1)">'
    html_out = res.tearsheet(None, format="html", title=evil_title)
    assert "<img src=x" not in html_out
    assert "&lt;img src=x" in html_out

    # LTTB downsampling preserves endpoints + global peak & trough
    n = 25_000
    x = np.arange(n, dtype=np.int64)
    y = np.sin(np.linspace(0.0, 40.0, n))
    y[7_321] = 99.0
    y[18_412] = -77.0
    kept = _tearsheet._lttb_downsample_indices(x, y, max_points=500)
    assert kept[0] == 0
    assert kept[-1] == n - 1
    assert 7_321 in kept
    assert 18_412 in kept
    assert kept.size <= 505

    # Invalid format/theme raise InvalidExprError
    bad_fmt: Any = "pdf"
    bad_theme: Any = "neon"
    with pytest.raises(nt.InvalidExprError, match="Unknown tearsheet format"):
        res.tearsheet(None, format=bad_fmt)
    with pytest.raises(nt.InvalidExprError, match="Unknown tearsheet theme"):
        res.tearsheet(None, format="html", theme=bad_theme)


def test_cli_backtest_tearsheet_formats_and_chart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI --chart, --tearsheet PATH (.html/.md), and --tearsheet - stdout modes."""
    df = _make_wave_df(40)
    data_path = tmp_path / "btc.parquet"
    df.write_parquet(data_path)
    strat_path = tmp_path / "strat.py"
    strat_path.write_text(
        "import naughty as nt\n"
        "from naughty.ta import close, sma\n"
        "STRATEGY = (\n"
        "    nt.Strategy('cli_ts')\n"
        "    .long(enter=close > sma(4), exit=close < sma(4))\n"
        "    .size(pct_equity=0.5)\n"
        ")\n",
        encoding="utf-8",
    )

    # 1. --chart prints terminal Braille tearsheet
    rc = cli.main(
        ["backtest", str(strat_path), "--data", str(data_path), "-t", "1d", "-s", "BTC", "--chart"]
    )
    assert rc == 0
    out_chart = capsys.readouterr().out
    assert "Equity Curve" in out_chart
    assert "Underwater Drawdown" in out_chart

    # 2. --tearsheet report.md writes Markdown
    md_out = tmp_path / "out.md"
    rc = cli.main(
        [
            "backtest",
            str(strat_path),
            "--data",
            str(data_path),
            "-t",
            "1d",
            "-s",
            "BTC",
            "--tearsheet",
            str(md_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file()
    assert "# Tearsheet: cli_ts" in md_out.read_text(encoding="utf-8")
    capsys.readouterr()

    # 3. --tearsheet - --tearsheet-format markdown prints Markdown to stdout
    rc = cli.main(
        [
            "backtest",
            str(strat_path),
            "--data",
            str(data_path),
            "-t",
            "1d",
            "-s",
            "BTC",
            "--tearsheet",
            "-",
            "--tearsheet-format",
            "markdown",
        ]
    )
    assert rc == 0
    out_md = capsys.readouterr().out
    assert "# Tearsheet: cli_ts" in out_md
    assert not Path("-").exists()

    # 4. --tearsheet report.html --theme light writes pinned light HTML
    html_out = tmp_path / "out.html"
    rc = cli.main(
        [
            "backtest",
            str(strat_path),
            "--data",
            str(data_path),
            "-t",
            "1d",
            "-s",
            "BTC",
            "--tearsheet",
            str(html_out),
            "--theme",
            "light",
        ]
    )
    assert rc == 0
    assert 'data-theme="light"' in html_out.read_text(encoding="utf-8")
