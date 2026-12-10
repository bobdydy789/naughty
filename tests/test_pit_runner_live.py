"""Deterministic unit tests for Wave 2 Slice B runner PIT pruning, sweep union, & LiveNode.

Covers:
- ``_prepare_dataset`` out-of-window 0-bar delisted/unlisted symbol pruning across
  ``ParquetDataCatalog``, multi-symbol ``dict``, and ``duration=`` windows, while still raising
  ``CompilationError`` when an explicit ``symbol=`` / ``symbols=`` / ``instruments=`` /
  ``referenced_symbols`` entry or **all** tradable symbols have 0 bars in ``[start, end]``.
- ``prune_never_picked_universe_symbols`` & Adapter Two-Stage Coarse Fast Path (``>= 1h`` Stage-1
  scan -> ``< 1h`` / ``"tick"`` Stage-2 load only for ``ever_picked | referenced_symbols``) with
  exact 0-ULP ``BacktestResult`` parity against unpruned execution (both pure per-symbol Stage 1
  and Stage-1 ``.cs.rank()`` / ``min_size`` / ``buffer`` cohort override schedules).
- ``nt.sweep`` grid union across ``top=2`` and ``top=4`` (and mixed Stage-1 specs), preserving
  100% of each variant's ``ever_picked`` symbols with 0-ULP parity to standalone unpruned runs.
- ``_build_live_instrument_map`` dynamic AST ``.universe(top=...)`` / ``.universe(where=...)`` /
  ``.cs`` active Hyperliquid perpetual discovery (no ``["BTC"]`` collapse) + cross-venue TradFi
  reference coexistence.
- ``_hydrate_live_warmup`` multi-timeframe (``"1m"`` + ``"1d"``) warmup hydration via both
  ``WarmupAdapterProtocol`` (``hydrate_warmup_bulk``) and ``OxArchive`` (``hydrate_warmup``),
  verifying immediate startup latching of ``.tf("1d")`` universe masks.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any

import httpx
import numpy as np
import polars as pl
import pytest
from nautilus_trader.model import InstrumentId
from nautilus_trader.persistence import ParquetDataCatalog

import naughty as nt
from naughty.adapters.base import BaseAdapter, synthesize_ticks_from_bars
from naughty.expr import CompilationError
from naughty.live.node import _build_live_instrument_map, _hydrate_live_warmup
from naughty.live.state import _JsonlEventLogger
from naughty.runner.data import (
    _build_stage1_quantized_ohlcv,
    _prepare_dataset,
    _series_to_quantized_only,
    normalize_ohlcv_frame,
    prune_never_picked_universe_symbols,
    resample_closed_bars,
    series_to_nautilus_bars,
)
from naughty.runner.venues import PRESET_VENUES, build_synthetic_instrument
from naughty.streams import AdapterCapabilities, AdapterDataBundle

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

MIN_NS = 60 * 1_000_000_000
FIVE_MIN_NS = 5 * MIN_NS
HOUR_NS = 3_600 * 1_000_000_000
DAY_NS = 86_400 * 1_000_000_000


def _utc_ns(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1_000_000_000)


def _make_ohlcv_aux_df(
    start_open_ns: int,
    n_bars: int,
    step_ns: int,
    *,
    base_px: float,
    drift: float,
    amp: float,
    phase: float,
    volume: float,
    oi_base: float | None = None,
) -> pl.DataFrame:
    idx = np.arange(n_bars, dtype=np.float64)
    ts_close = start_open_ns + (np.arange(1, n_bars + 1, dtype=np.int64) * step_ns)
    closes = base_px + drift * idx + amp * np.sin(0.35 * idx + phase)
    opens = np.concatenate(([base_px], closes[:-1]))
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    vols = np.full(n_bars, volume, dtype=np.float64) * (1.0 + 0.1 * np.cos(0.2 * idx + phase))
    cols: dict[str, Any] = {
        "ts_event": ts_close,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    }
    if oi_base is not None:
        cols["oi"] = np.full(n_bars, oi_base, dtype=np.float64) * (
            1.0 + 0.05 * np.sin(0.15 * idx + phase)
        )
    return pl.DataFrame(cols)


def _series_to_polars_df(series: Any) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_event": series.ts_event,
            "open": series.open,
            "high": series.high,
            "low": series.low,
            "close": series.close,
            "volume": series.volume,
            **series.aux,
        }
    )


class _RecordingMultiResAdapter(BaseAdapter):
    """Deterministic multi-symbol adapter serving exact 5m, resampled >=1h, and optional ticks."""

    _name = "recording_pit_archive"

    def __init__(self, frames_5m: Mapping[str, pl.DataFrame]) -> None:
        self._frames_5m = {str(k): v for k, v in frames_5m.items()}
        self._universe = tuple(sorted(self._frames_5m))
        self.calls: list[tuple[str, tuple[str, ...] | None, str, frozenset[str]]] = []

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=True,
            provides_streams=frozenset({"oi", "spread"}),
            resolutions=frozenset({"bar", "tick"}),
            tradeable=True,
            symbols=None,
            venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        )

    def can_provide_symbol(self, symbol: str) -> bool:
        return symbol in self._frames_5m

    def load_backtest(
        self,
        plan: nt.StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        min_res = str(getattr(plan, "min_resolution", "bar") or "bar")
        req_streams: frozenset[str] = frozenset(
            getattr(plan, "required_streams", frozenset()) or frozenset()
        )
        req_tuple = tuple(symbols) if symbols is not None else None
        self.calls.append((timeframe, req_tuple, min_res, req_streams))

        uni_spec = getattr(plan, "universe_spec", None)
        excluded = frozenset(getattr(uni_spec, "exclude", ()) or ())
        if symbols is not None:
            candidates = [s for s in symbols if s in self._frames_5m]
        else:
            candidates = [s for s in self._universe if s not in excluded]

        start_ns = (
            int(datetime.fromisoformat(start).astimezone(UTC).timestamp() * 1_000_000_000)
            if start is not None
            else None
        )
        end_ns = (
            int(datetime.fromisoformat(end).astimezone(UTC).timestamp() * 1_000_000_000)
            if end is not None
            else None
        )

        bars: dict[str, dict[str, pl.DataFrame]] = {}
        instruments: dict[str, str] = {}
        ticks: dict[str, list[Any]] = {}
        for sym in candidates:
            raw_5m = self._frames_5m[sym]
            if timeframe == "5m":
                df = raw_5m
            else:
                s_5m = normalize_ohlcv_frame(raw_5m, timeframe="5m")
                s_tf = resample_closed_bars(s_5m, base_timeframe="5m", target_timeframe=timeframe)
                df = _series_to_polars_df(s_tf)

            if start_ns is not None:
                df = df.filter(pl.col("ts_event") >= start_ns)
            if end_ns is not None:
                df = df.filter(pl.col("ts_event") <= end_ns)
            if df.is_empty():
                continue

            iid_str = f"{sym}-USD-PERP.HYPERLIQUID"
            bars[sym] = {timeframe: df}
            instruments[sym] = iid_str
            if min_res == "tick":
                ticks[sym] = synthesize_ticks_from_bars(
                    df,
                    InstrumentId.from_str(iid_str),
                    price_precision=2,
                    size_precision=3,
                )

        if not bars:
            return None
        return AdapterDataBundle(
            bars=bars,
            instruments=instruments,
            tradeable_symbols=frozenset(bars),
            ticks=ticks,
            venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        )


def _build_eight_symbol_5m_universe() -> dict[str, pl.DataFrame]:
    """Create 8 coins + BTC over 5 days of 5m bars with time-varying daily dollar-volume leaders."""
    t0 = _utc_ns(2025, 6, 1, 0, 0)
    bars_per_day = 288
    n_days = 5
    n_total = bars_per_day * n_days

    specs: list[tuple[str, float, float, float, list[float], float]] = [
        # (sym, base_px, drift, phase, daily_volume_by_day, oi_base)
        ("BTC", 500.0, 0.04, 0.1, [40.0, 40.0, 40.0, 40.0, 40.0], 8_000.0),
        ("ALPHA", 100.0, 0.08, 0.3, [950.0, 900.0, 140.0, 880.0, 860.0], 9_500.0),
        ("BRAVO", 100.0, -0.05, 0.9, [850.0, 820.0, 800.0, 150.0, 140.0], 8_800.0),
        ("CHARLIE", 100.0, 0.07, 1.5, [150.0, 160.0, 920.0, 910.0, 900.0], 9_100.0),
        ("DELTA", 100.0, -0.04, 2.1, [420.0, 430.0, 440.0, 450.0, 460.0], 6_500.0),
        ("ECHO", 95.0, 0.03, 1.3, [350.0, 360.0, 370.0, 380.0, 390.0], 5_800.0),
        ("DEAD1", 50.0, 0.01, 0.4, [8.0, 8.0, 8.0, 8.0, 8.0], 150.0),
        ("DEAD2", 40.0, -0.01, 1.1, [6.0, 6.0, 6.0, 6.0, 6.0], 120.0),
        ("DEAD3", 30.0, 0.02, 1.8, [5.0, 5.0, 5.0, 5.0, 5.0], 100.0),
    ]

    frames: dict[str, pl.DataFrame] = {}
    for sym, base_px, drift, phase, day_vols, oi_base in specs:
        base_df = _make_ohlcv_aux_df(
            t0,
            n_total,
            FIVE_MIN_NS,
            base_px=base_px,
            drift=drift,
            amp=2.5,
            phase=phase,
            volume=1.0,
            oi_base=oi_base,
        )
        vol_mult = np.concatenate([np.full(bars_per_day, dv, dtype=np.float64) for dv in day_vols])
        frames[sym] = base_df.with_columns((pl.col("volume") * pl.Series(vol_mult)).alias("volume"))
    return frames


def _assert_zero_ulp_backtest_parity(
    pruned: nt.BacktestResult,
    unpruned: nt.BacktestResult,
) -> None:
    assert pruned.final_equity == unpruned.final_equity
    eq_p = pruned.equity_curve()
    eq_u = unpruned.equity_curve()
    assert np.array_equal(eq_p["ts_event"].to_numpy(), eq_u["ts_event"].to_numpy())
    assert np.array_equal(eq_p["equity"].to_numpy(), eq_u["equity"].to_numpy())
    tr_p = pruned.trades().drop("position_id")
    tr_u = unpruned.trades().drop("position_id")
    assert tr_p.equals(tr_u)


# ---------------------------------------------------------------------------
# 1. Out-of-Window 0-Bar Symbol Pruning in _prepare_dataset
# ---------------------------------------------------------------------------


def test_prepare_dataset_out_of_window_zero_bar_pruning(tmp_path: Path) -> None:
    """Silently prunes unpinned delisted/unlisted 0-bar symbols; raises when pinned or all empty."""
    venue = PRESET_VENUES["BINANCE_PERP"]
    btc_2025 = _make_ohlcv_aux_df(
        _utc_ns(2025, 6, 1), 48, HOUR_NS, base_px=100.0, drift=0.4, amp=1.0, phase=0.0, volume=50.0
    )
    eth_2025 = _make_ohlcv_aux_df(
        _utc_ns(2025, 6, 1), 48, HOUR_NS, base_px=80.0, drift=-0.2, amp=1.0, phase=0.8, volume=60.0
    )
    luna_2022 = _make_ohlcv_aux_df(
        _utc_ns(2022, 5, 1), 24, HOUR_NS, base_px=85.0, drift=-2.0, amp=0.5, phase=0.2, volume=90.0
    )
    newcoin_2026 = _make_ohlcv_aux_df(
        _utc_ns(2026, 2, 1), 24, HOUR_NS, base_px=15.0, drift=0.3, amp=0.4, phase=1.2, volume=40.0
    )
    raw_map = {
        "BTC": btc_2025,
        "ETH": eth_2025,
        "LUNA": luna_2022,
        "NEWCOIN": newcoin_2026,
    }

    # Write all 4 coins (spanning 2022..2026) into a ParquetDataCatalog
    cat_dir = tmp_path / "pit_catalog"
    cat_dir.mkdir()
    catalog = ParquetDataCatalog(str(cat_dir))
    cat_insts = []
    cat_bars = []
    for sym, df in raw_map.items():
        inst = build_synthetic_instrument(
            alias=sym,
            instrument_id=InstrumentId.from_str(f"{sym}-PERP.BINANCE"),
            venue_spec=venue,
            price_precision=2,
        )
        cat_insts.append(inst)
        series = normalize_ohlcv_frame(df, timeframe="1h")
        cat_bars.append(series_to_nautilus_bars(series, instrument=inst, timeframe="1h"))
    catalog.write_instruments(cat_insts)
    for sym_bars in cat_bars:
        catalog.write_bars(sym_bars)

    bundle = AdapterDataBundle(
        bars={sym: {"1h": df} for sym, df in raw_map.items()},
        venue_spec=venue,
    )
    for src in (catalog, bundle):
        ds = _prepare_dataset(
            src,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            start="2025-06-01",
            end="2025-06-03",
        )
        assert set(ds.instrument_id_strs) == {"BTC", "ETH"}
        assert set(ds.bars_by_symbol_tf) == {"BTC", "ETH"}

    # Plain in-memory dict prunes unpinned 0-bar coins when .universe(...) / prune_empty_unpinned
    # is active, while raising CompilationError when no .universe(...) is configured
    ds_map_pruned = _prepare_dataset(
        raw_map,
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=venue,
        start="2025-06-01",
        end="2025-06-03",
        prune_empty_unpinned=True,
    )
    assert set(ds_map_pruned.instrument_id_strs) == {"BTC", "ETH"}

    with pytest.raises(CompilationError, match="LUNA"):
        _prepare_dataset(
            raw_map,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            start="2025-06-01",
            end="2025-06-03",
        )

    uni_dict_strat = (
        nt.Strategy("pit_dict_uni")
        .universe(by=(nt.close * nt.volume).sma(4), top=2, every="4h")
        .weights((nt.close / nt.close.sma(4) - 1.0).cs.demean().cs.scale(1.0), every="4h")
    )
    res_uni_dict = nt.run(
        uni_dict_strat,
        data=raw_map,
        timeframe="1h",
        start="2025-06-01",
        end="2025-06-03",
        settle_funding=False,
    )
    assert res_uni_dict.equity_curve().height == 48

    # Trailing duration="12h" anchored to max_ts (2026-02-02) prunes 2022 & 2025 coins
    ds_dur = _prepare_dataset(
        catalog,
        timeframe="1h",
        required_timeframes=("1h",),
        venue_spec=venue,
        duration="12h",
    )
    assert set(ds_dur.instrument_id_strs) == {"NEWCOIN"}

    # Full nt.run on catalog over [2025-06-01, 2025-06-03] succeeds without LUNA/NEWCOIN failure
    cs_strat = nt.Strategy("pit_cat_cs").weights(
        (nt.close / nt.close.sma(4) - 1.0).cs.demean().cs.scale(1.0),
        every="4h",
    )
    res = nt.run(
        cs_strat,
        data=catalog,
        timeframe="1h",
        start="2025-06-01",
        end="2025-06-03",
        settle_funding=False,
    )
    assert res.equity_curve().height == 48
    assert math.isfinite(res.final_equity)

    # Explicitly pinned 0-bar symbol (symbol=, symbols=, instruments=, referenced_symbols) MUST fail
    with pytest.raises(CompilationError, match="LUNA"):
        _prepare_dataset(
            catalog,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            symbol="LUNA",
            start="2025-06-01",
            end="2025-06-03",
        )
    with pytest.raises(CompilationError, match="LUNA"):
        _prepare_dataset(
            catalog,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            symbols=["BTC", "LUNA"],
            start="2025-06-01",
            end="2025-06-03",
        )
    with pytest.raises(CompilationError, match="LUNA"):
        _prepare_dataset(
            catalog,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            instruments={"BTC": "BTC-PERP.BINANCE", "LUNA": "LUNA-PERP.BINANCE"},
            start="2025-06-01",
            end="2025-06-03",
        )
    with pytest.raises(CompilationError, match="LUNA"):
        _prepare_dataset(
            raw_map,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            referenced_symbols=frozenset({"LUNA"}),
            start="2025-06-01",
            end="2025-06-03",
            prune_empty_unpinned=True,
        )

    # Window where ALL tradable symbols have 0 bars MUST still raise CompilationError
    with pytest.raises(CompilationError, match="zero base-timeframe"):
        _prepare_dataset(
            catalog,
            timeframe="1h",
            required_timeframes=("1h",),
            venue_spec=venue,
            start="2024-01-01",
            end="2024-01-05",
        )


# ---------------------------------------------------------------------------
# 2. Stage-1 Coarse Pruning (Two-Stage Adapter + Dataset + Sweep Grid Union)
# ---------------------------------------------------------------------------


def test_stage1_two_stage_coarse_pruning_zero_ulp_parity() -> None:
    """Two-stage coarse 1h scan prunes dead coins before 5m/tick loads with 0-ULP parity."""
    frames_5m = _build_eight_symbol_5m_universe()
    all_syms = tuple(sorted(frames_5m))
    window_kw: dict[str, Any] = {
        "timeframe": "5m",
        "start": "2025-06-01T00:00:00Z",
        "end": "2025-06-06T00:00:00Z",
        "settle_funding": False,
    }

    # Case A: Per-symbol 1d Stage-1 ranking + Stage-2 5m execution referencing close.on("BTC")
    adapter_a_pruned = _RecordingMultiResAdapter(frames_5m)
    btc_trend = nt.close.on("BTC") > nt.close.on("BTC").sma(12)
    strat_a = (
        nt.Strategy("stage1_1d_pruned")
        .use(adapter_a_pruned)
        .universe(
            by=((nt.close * nt.volume).sma(2)).tf("1d"),
            top=2,
            every="1d",
            exclude=("BTC",),
        )
        .weights(
            nt.when(
                btc_trend, (nt.close / nt.close.sma(8) - 1.0).cs.demean().cs.scale(1.0)
            ).otherwise(0.0),
            every="1h",
        )
    )
    res_a_pruned = nt.run(strat_a, **window_kw)

    # Verify call 0 was lightweight 1h bar scan (symbols=None) and call 1 was 5m ONLY on
    # ever_picked | {"BTC"} (ALPHA, BRAVO, CHARLIE + referenced BTC -> 4 of 9 symbols!)
    assert len(adapter_a_pruned.calls) == 2
    s1_tf, s1_syms, s1_res, _ = adapter_a_pruned.calls[0]
    s2_tf, s2_syms, s2_res, _ = adapter_a_pruned.calls[1]
    assert (s1_tf, s1_syms, s1_res) == ("1h", None, "bar")
    assert s2_tf == "5m"
    assert s2_res == "bar"
    assert s2_syms == ("ALPHA", "BRAVO", "BTC", "CHARLIE")

    adapter_a_full = _RecordingMultiResAdapter(frames_5m)
    strat_a_full = (
        nt.Strategy("stage1_1d_pruned")
        .use(adapter_a_full)
        .universe(
            by=((nt.close * nt.volume).sma(2)).tf("1d"),
            top=2,
            every="1d",
            exclude=("BTC",),
        )
        .weights(
            nt.when(
                btc_trend, (nt.close / nt.close.sma(8) - 1.0).cs.demean().cs.scale(1.0)
            ).otherwise(0.0),
            every="1h",
        )
    )
    res_a_unpruned = nt.run(strat_a_full, symbols=all_syms, **window_kw)
    assert len(adapter_a_full.calls) == 1
    _assert_zero_ulp_backtest_parity(res_a_pruned, res_a_unpruned)

    # Case B: Composite Stage-1 .cs.rank() + min_size=5 + buffer=1 + Mode A limit-order tick path
    # Without naughty_set_stage1_universe_override, min_size=5 (> 3 ever_picked) would underfill
    # to all-False and .cs.rank()/buffer=1 would shift ranks on the pruned subset!
    comp_by = ((nt.close * nt.volume).sma(4)).tf("1h").cs.rank() + ((nt.oi * nt.close).sma(4)).tf(
        "1h"
    ).cs.rank()
    adapter_b_pruned = _RecordingMultiResAdapter(frames_5m)
    strat_b = (
        nt.Strategy("stage1_cs_tick_override")
        .use(adapter_b_pruned)
        .universe(
            by=comp_by,
            top=2,
            every="4h",
            buffer=1,
            min_size=5,
            on_drop="exit",
            exclude=("BTC",),
        )
        .long(
            enter=nt.close > nt.close.sma(6),
            exit=nt.close < nt.close.sma(6),
            order=nt.Order.limit(pct=0.0, expire="3b"),
        )
        .resolution("tick")
        .size(pct_equity=0.25, max_slots=2, rank_by=nt.close.ret(3))
    )
    res_b_pruned = nt.run(strat_b, **window_kw)

    assert len(adapter_b_pruned.calls) == 2
    b1_tf, b1_syms, b1_res, _ = adapter_b_pruned.calls[0]
    b2_tf, b2_syms, b2_res, _ = adapter_b_pruned.calls[1]
    assert (b1_tf, b1_syms, b1_res) == ("1h", None, "bar")
    assert b2_tf == "5m"
    assert b2_res == "tick"
    assert b2_syms is not None
    assert 0 < len(b2_syms) < len(all_syms)
    assert all(not s.startswith("DEAD") for s in b2_syms)

    adapter_b_full = _RecordingMultiResAdapter(frames_5m)
    strat_b_full = (
        nt.Strategy("stage1_cs_tick_override")
        .use(adapter_b_full)
        .universe(
            by=comp_by,
            top=2,
            every="4h",
            buffer=1,
            min_size=5,
            on_drop="exit",
            exclude=("BTC",),
        )
        .long(
            enter=nt.close > nt.close.sma(6),
            exit=nt.close < nt.close.sma(6),
            order=nt.Order.limit(pct=0.0, expire="3b"),
        )
        .resolution("tick")
        .size(pct_equity=0.25, max_slots=2, rank_by=nt.close.ret(3))
    )
    res_b_unpruned = nt.run(strat_b_full, symbols=all_syms, **window_kw)
    assert len(res_b_unpruned.trades()) > 0
    _assert_zero_ulp_backtest_parity(res_b_pruned, res_b_unpruned)


def test_stage1_sweep_grid_union_and_dataset_helper_zero_ulp() -> None:
    """nt.sweep unions ever_picked across top=2 and top=4 while preserving per-variant 0-ULP."""
    frames_5m = _build_eight_symbol_5m_universe()
    all_syms = tuple(sorted(frames_5m))
    sweep_adapter = _RecordingMultiResAdapter(frames_5m)

    @nt.strategy
    def pit_top_k_sweep(k: Annotated[int, nt.Choice(2, 4)] = 2) -> nt.Strategy:
        score_1h = ((nt.close * nt.volume).sma(4)).tf("1h").cs.rank() + (
            (nt.oi * nt.close).sma(4)
        ).tf("1h").cs.rank()
        return (
            nt.Strategy("pit_top_k_sweep")
            .use(sweep_adapter)
            .universe(
                by=score_1h,
                top=k,
                every="4h",
                min_size=5,
                exclude=("BTC",),
            )
            .weights((nt.close / nt.close.sma(6) - 1.0).cs.demean().cs.scale(1.0), every="1h")
        )

    window_kw: dict[str, Any] = {
        "timeframe": "5m",
        "start": "2025-06-01T00:00:00Z",
        "end": "2025-06-06T00:00:00Z",
        "settle_funding": False,
    }
    sweep_res = nt.sweep(pit_top_k_sweep, max_workers=1, **window_kw)
    assert len(sweep_res.results) == 2

    # 1 Stage-1 coarse 1h discovery call + 1 Stage-2 fine 5m union call across the entire sweep!
    assert len(sweep_adapter.calls) == 2
    assert sweep_adapter.calls[0][:3] == ("1h", None, "bar")
    s2_tf, s2_syms, s2_res, _ = sweep_adapter.calls[1]
    assert (s2_tf, s2_res) == ("5m", "bar")
    assert s2_syms == ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO")

    for variant_res, k_val in zip(sweep_res.results, (2, 4), strict=True):
        assert variant_res.params == {"k": k_val}
        ref_adapter = _RecordingMultiResAdapter(frames_5m)
        ref_strat = (
            nt.Strategy("pit_top_k_sweep")
            .use(ref_adapter)
            .universe(
                by=(
                    ((nt.close * nt.volume).sma(4)).tf("1h").cs.rank()
                    + ((nt.oi * nt.close).sma(4)).tf("1h").cs.rank()
                ),
                top=k_val,
                every="4h",
                min_size=5,
                exclude=("BTC",),
            )
            .weights((nt.close / nt.close.sma(6) - 1.0).cs.demean().cs.scale(1.0), every="1h")
        )
        ref_res = nt.run(ref_strat, symbols=all_syms, **window_kw)
        assert variant_res.final_equity == ref_res.final_equity
        assert variant_res.trades().drop("position_id").equals(ref_res.trades().drop("position_id"))

    # Direct prune_never_picked_universe_symbols check on in-memory multi-symbol _PreparedDataset
    raw_ds = _prepare_dataset(
        frames_5m,
        timeframe="5m",
        required_timeframes=("5m", "1d"),
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
    )
    direct_strat = (
        nt.Strategy("direct_prune")
        .universe(by=((nt.close * nt.volume).sma(2)).tf("1d"), top=2, every="1d", exclude=("BTC",))
        .weights((nt.close / nt.close.sma(6) - 1.0).cs.demean().cs.scale(1.0), every="1h")
    )
    direct_plan = direct_strat.inspect(timeframe="5m")
    pruned_ds = prune_never_picked_universe_symbols(raw_ds, plans=(direct_plan,))
    assert set(pruned_ds.instrument_id_strs) == {"ALPHA", "BRAVO", "CHARLIE"}

    # Explicit symbols= guard leaves dataset unpruned
    unpruned_explicit = prune_never_picked_universe_symbols(
        raw_ds,
        plans=(direct_plan,),
        symbols=all_syms,
    )
    assert set(unpruned_explicit.instrument_id_strs) == set(all_syms)


# ---------------------------------------------------------------------------
# 3. LiveNode Dynamic AST Universe Discovery & Multi-TF ("1m" + "1d") Warmup
# ---------------------------------------------------------------------------


def test_build_live_instrument_map_dynamic_ast_universe_discovery() -> None:
    """Pure-AST .universe(top=...) / where= / .cs auto-discovers HL perps (no ['BTC'] collapse)."""
    meta_calls: list[dict[str, Any]] = []

    def _hl_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        meta_calls.append(payload)
        return httpx.Response(
            200,
            json={
                "universe": [
                    {"name": "BTC", "isDelisted": False},
                    {"name": "ETH", "isDelisted": False},
                    {"name": "SOL", "isDelisted": False},
                    {"name": "AVAX", "isDelisted": False},
                    {"name": "MEME", "isDelisted": False},
                    {"name": "OLDCOIN", "isDelisted": True},
                ]
            },
        )

    hl_adapter = nt.Hyperliquid(
        hip3=False,
        transport=httpx.MockTransport(_hl_handler),
    )

    ranked_strat = (
        nt.Strategy("live_pit_top3")
        .use(hl_adapter)
        .universe(
            by=((nt.close * nt.volume).sma(7)).tf("1d"),
            top=3,
            exclude=("MEME",),
        )
        .weights((nt.close / nt.close.sma(10) - 1.0).cs.long_short(top=1, bottom=1), every="1h")
    )
    resolved, traded_syms, ref_syms = _build_live_instrument_map(
        ranked_strat,
        hl_adapter,
        instruments=None,
        symbol=None,
        symbols=None,
        raw_adapters=ranked_strat.adapters,
        timeframe="1m",
    )
    assert traded_syms == ("BTC", "ETH", "SOL", "AVAX")
    assert ref_syms == ()
    assert resolved["SOL"] == "SOL-USD-PERP.HYPERLIQUID"
    assert len(meta_calls) == 1

    # Cross-venue TradFi reference (^VIX) + dynamic AST universe discovers HL perps AND keeps ^VIX
    vix_strat = (
        nt.Strategy("live_pit_with_vix")
        .use(hl_adapter)
        .universe(
            where=nt.close.on("^VIX") < 30.0,
            by=((nt.close * nt.volume).sma(5)).tf("1d"),
            top=2,
            exclude=("MEME",),
        )
        .weights(nt.close.ret(5).cs.demean().cs.scale(1.0), every="1h")
    )
    resolved_vix, traded_vix, refs_vix = _build_live_instrument_map(
        vix_strat,
        hl_adapter,
        instruments=None,
        symbol=None,
        symbols=None,
        raw_adapters=vix_strat.adapters,
        timeframe="1m",
    )
    assert traded_vix == ("BTC", "ETH", "SOL", "AVAX")
    assert refs_vix == ("^VIX",)
    assert resolved_vix["^VIX"] == "VIX.TRADFI"

    # Non-CS single-asset strategy without .universe() still falls back to ("BTC",)
    single_strat = (
        nt.Strategy("single_fallback")
        .use(hl_adapter)
        .long(enter=nt.close > nt.close.sma(5), exit=nt.close < nt.close.sma(5))
        .size(pct_equity=0.5)
    )
    _, single_traded, single_refs = _build_live_instrument_map(
        single_strat,
        hl_adapter,
        instruments=None,
        symbol=None,
        symbols=None,
        raw_adapters=single_strat.adapters,
        timeframe="1m",
    )
    assert single_traded == ("BTC",)
    assert single_refs == ()


def test_hydrate_live_warmup_multi_timeframe_1m_and_1d() -> None:
    """_hydrate_live_warmup hydrates coarser '1d' HTFs + base '1m' and latches Universe."""
    syms = ("BTC", "ETH", "SOL", "DOGE")
    inst_map = {s: f"{s}-USD-PERP.HYPERLIQUID" for s in syms}

    t_day0 = _utc_ns(2025, 6, 1, 0, 0)
    t_1m_0 = _utc_ns(2025, 6, 6, 12, 0)
    # Daily dollar volume rank: SOL (100*900) > ETH (100*700) > BTC (100*300) > DOGE (10*50)
    frames_1d: dict[str, pl.DataFrame] = {}
    frames_1m: dict[str, pl.DataFrame] = {}
    expected_1m_closes: dict[str, float] = {}
    for idx, (sym, d_vol, px_1m) in enumerate(
        (
            ("BTC", 300.0, 61_250.0),
            ("ETH", 700.0, 3_420.0),
            ("SOL", 900.0, 185.5),
            ("DOGE", 50.0, 0.25),
        )
    ):
        df_1d = _make_ohlcv_aux_df(
            t_day0,
            5,
            DAY_NS,
            base_px=100.0,
            drift=0.0,
            amp=0.0,
            phase=0.0,
            volume=d_vol,
        )
        frames_1d[sym] = df_1d
        df_1m = _make_ohlcv_aux_df(
            t_1m_0,
            10,
            MIN_NS,
            base_px=px_1m - 1.0,
            drift=0.2 + 0.05 * idx,
            amp=0.0,
            phase=0.0,
            volume=25.0,
        )
        frames_1m[sym] = df_1m
        expected_1m_closes[sym] = float(df_1m["close"][-1])

    class _BulkMultiTfWarmupAdapter:
        name = "bulk_multi_tf"

        def __init__(self) -> None:
            self.calls: list[tuple[tuple[str, ...], str, int]] = []

        def hydrate_warmup_bulk(
            self,
            symbols: Sequence[str],
            *,
            timeframe: str,
            lookback_bars: int,
            required_streams: frozenset[str] = frozenset(),
        ) -> Mapping[str, pl.DataFrame]:
            del required_streams
            self.calls.append((tuple(symbols), timeframe, lookback_bars))
            src = frames_1d if timeframe == "1d" else frames_1m
            return {s: src[s].tail(lookback_bars) for s in symbols if s in src}

    strat = (
        nt.Strategy("live_htf_warmup")
        .universe(by=((nt.close * nt.volume).sma(4)).tf("1d"), top=2, every="1d")
        .weights((nt.close / nt.close.sma(5) - 1.0).cs.demean().cs.scale(1.0))
    )
    plan = strat.inspect(timeframe="1m", instruments=inst_map)
    assert plan.timeframes == ("1m", "1d")
    assert plan.warmup_by_tf["1d"] == 4
    assert plan.universe_where_slot is not None

    # 1. WarmupAdapterProtocol (hydrate_warmup_bulk) path
    compiled_bulk = strat.compile(instruments=inst_map, timeframe="1m")
    bulk_adapter = _BulkMultiTfWarmupAdapter()
    with _JsonlEventLogger(None) as ev_logger:
        loaded_bulk, _aux_bulk, prices_bulk = _hydrate_live_warmup(
            compiled_bulk,
            plan=plan,
            timeframe="1m",
            traded_syms=syms,
            ref_syms=(),
            hydrate_warmup=True,
            warmup_minutes=8,
            warmup_bars=8,
            warmup_adapters=(bulk_adapter,),
            ox_adapter=None,
            tradfi_adapters=(),
            event_logger=ev_logger,
        )

    assert [tf for _, tf, _ in bulk_adapter.calls] == ["1d", "1m"]
    assert bulk_adapter.calls[0] == (syms, "1d", 4)
    assert bulk_adapter.calls[1] == (syms, "1m", 8)
    assert loaded_bulk == 4 * 4 + 4 * 8

    # Universe mask slot immediately latches top-2 daily dollar volume coins (ETH & SOL)!
    uni_mask_bulk = compiled_bulk._tape.bbuf[plan.universe_where_slot, : len(syms)].tolist()
    assert dict(zip(syms, uni_mask_bulk, strict=True)) == {
        "BTC": False,
        "ETH": True,
        "SOL": True,
        "DOGE": False,
    }
    # Base '1m' runs last so seeded_prices reflects latest 1m close, not stale 1d close
    assert prices_bulk == pytest.approx(expected_1m_closes)

    # 2. Single-symbol OxArchive.hydrate_warmup fallback path (warmup_adapters=())
    class _FakeOxSingleWarmup:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int]] = []

        def hydrate_warmup(
            self,
            symbol: str,
            *,
            lookback_minutes: int,
            timeframe: str,
            required_streams: frozenset[str] = frozenset(),
        ) -> pl.DataFrame:
            del required_streams
            self.calls.append((symbol, timeframe, lookback_minutes))
            return frames_1d[symbol].tail(4) if timeframe == "1d" else frames_1m[symbol].tail(8)

    compiled_ox = strat.compile(instruments=inst_map, timeframe="1m")
    fake_ox: Any = _FakeOxSingleWarmup()
    with _JsonlEventLogger(None) as ev_logger:
        loaded_ox, _aux_ox, prices_ox = _hydrate_live_warmup(
            compiled_ox,
            plan=plan,
            timeframe="1m",
            traded_syms=syms,
            ref_syms=(),
            hydrate_warmup=True,
            warmup_minutes=8,
            warmup_bars=8,
            warmup_adapters=(),
            ox_adapter=fake_ox,
            tradfi_adapters=(),
            event_logger=ev_logger,
        )

    assert {tf for _, tf, _ in fake_ox.calls} == {"1d", "1m"}
    assert loaded_ox == 4 * 4 + 4 * 8
    uni_mask_ox = compiled_ox._tape.bbuf[plan.universe_where_slot, : len(syms)].tolist()
    assert dict(zip(syms, uni_mask_ox, strict=True)) == {
        "BTC": False,
        "ETH": True,
        "SOL": True,
        "DOGE": False,
    }
    assert prices_ox == pytest.approx(expected_1m_closes)


# ---------------------------------------------------------------------------
# 4. Fast Stage-1 Probe & Off-Grid / Pre-Listing Dead-Symbol Pruning
# ---------------------------------------------------------------------------


def test_prune_never_picked_offgrid_delistings_and_prelisting_zero_ulp() -> None:
    """Off-grid delisting and pre-listing bars on dead coins prune cleanly with 0-ULP parity."""
    four_h_ns = 4 * HOUR_NS
    # Picked & candidate coins list on 2025-06-02 00:00 UTC (first 4h close: 04:00 UTC)
    t_main_open = _utc_ns(2025, 6, 2, 0, 0)
    n_days = 8
    bars_per_day = 6
    n_main = n_days * bars_per_day

    # Rotating leaders across ALPHA, BRAVO, CHARLIE; DELTA & ECHO provide min_size=4 depth
    specs: list[tuple[str, float, float, float, list[float], float, float]] = [
        # (sym, base_px, drift, phase, daily_qv_by_day, oi_base, spread_bps)
        ("BTC", 500.0, 0.35, 0.1, [5e6] * n_days, 15_000.0, 2.0),
        ("ALPHA", 100.0, 0.45, 0.3, [9e6, 9e6, 9e6, 2e6, 2e6, 8.5e6, 8.5e6, 8.5e6], 35_000.0, 4.0),
        ("BRAVO", 100.0, -0.30, 0.9, [8e6, 8e6, 8e6, 8e6, 8e6, 1.8e6, 1.8e6, 1.8e6], 32_000.0, 5.0),
        (
            "CHARLIE",
            100.0,
            0.40,
            1.5,
            [1.9e6, 1.9e6, 1.9e6, 9.2e6, 9.2e6, 9.0e6, 9.0e6, 9.0e6],
            34_000.0,
            4.5,
        ),
        ("DELTA", 95.0, -0.20, 2.1, [4.2e6] * n_days, 22_000.0, 6.0),
        ("ECHO", 90.0, 0.18, 1.2, [3.6e6] * n_days, 19_000.0, 7.0),
    ]

    frames_4h: dict[str, pl.DataFrame] = {}
    for sym, base_px, drift, phase, day_qvs, oi_base, spread_bps in specs:
        df = _make_ohlcv_aux_df(
            t_main_open,
            n_main,
            four_h_ns,
            base_px=base_px,
            drift=drift,
            amp=2.2,
            phase=phase,
            volume=1_000.0,
            oi_base=oi_base,
        )
        qv_arr = np.concatenate([np.full(bars_per_day, qv, dtype=np.float64) for qv in day_qvs])
        idx = np.arange(n_main, dtype=np.float64)
        frames_4h[sym] = df.with_columns(
            pl.Series("quote_vol", qv_arr),
            pl.Series("impact_spread_bps", spread_bps + 0.4 * np.sin(0.3 * idx + phase)),
            pl.Series("funding", np.full(n_main, 0.0001, dtype=np.float64)),
        )

    def _with_dead_aux(df: pl.DataFrame, *, qv: float, spread: float) -> pl.DataFrame:
        m = df.height
        return df.with_columns(
            pl.Series("quote_vol", np.full(m, qv, dtype=np.float64)),
            pl.Series("impact_spread_bps", np.full(m, spread, dtype=np.float64)),
            pl.Series("funding", np.full(m, 0.0002, dtype=np.float64)),
        )

    # 1) Never-picked coin with pre-listing 4h bars 24h BEFORE any picked coin listed
    dead_pre = _with_dead_aux(
        _make_ohlcv_aux_df(
            _utc_ns(2025, 6, 1, 0, 0),
            18,
            four_h_ns,
            base_px=40.0,
            drift=-0.1,
            amp=0.5,
            phase=0.4,
            volume=20.0,
            oi_base=100.0,
        ),
        qv=25_000.0,
        spread=35.0,
    )
    frames_4h["DEAD_PRELIST"] = dead_pre

    # 2) Never-picked coin delisting mid-4h-bucket (last bar stamped off-grid at 13:00 UTC)
    dead_mid_base = _make_ohlcv_aux_df(
        t_main_open,
        15,
        four_h_ns,
        base_px=30.0,
        drift=-0.2,
        amp=0.4,
        phase=0.8,
        volume=15.0,
        oi_base=80.0,
    )
    mid_ts = dead_mid_base["ts_event"].to_numpy().copy()
    mid_ts[-1] = mid_ts[-2] + HOUR_NS  # 12:00 UTC -> 13:00 UTC off-4h-grid trailing bar!
    assert int(mid_ts[-1]) % four_h_ns != 0
    frames_4h["DEAD_MID_OFFGRID"] = _with_dead_aux(
        dead_mid_base.with_columns(pl.Series("ts_event", mid_ts)),
        qv=18_000.0,
        spread=42.0,
    )

    # 3) Never-picked coin with an off-grid trailing partial bar after the final 4h grid close
    dead_tail_base = _make_ohlcv_aux_df(
        t_main_open,
        n_main,
        four_h_ns,
        base_px=25.0,
        drift=-0.05,
        amp=0.3,
        phase=1.4,
        volume=12.0,
        oi_base=60.0,
    )
    tail_extra = dead_tail_base.tail(1).with_columns(
        (pl.col("ts_event") + HOUR_NS).alias("ts_event")
    )
    frames_4h["DEAD_TAIL_OFFGRID"] = _with_dead_aux(
        pl.concat([dead_tail_base, tail_extra]),
        qv=15_000.0,
        spread=48.0,
    )

    quote_vol = nt.stream("quote_vol")
    impact_spread_bps = nt.stream("impact_spread_bps")
    dollar_vol_2d = quote_vol.sma(2).tf("1d")
    oi_usd_2d = (nt.oi * nt.close).sma(2).tf("1d")
    spread_med = impact_spread_bps.median(6)
    quality_gate = nt.all_of(
        dollar_vol_2d >= 1_000_000.0,
        oi_usd_2d >= 500_000.0,
        spread_med <= 15.0,
    )
    comp_rank = dollar_vol_2d.cs.rank() + oi_usd_2d.cs.rank()
    pit_uni = nt.Universe(
        where=quality_gate,
        by=comp_rank,
        top=2,
        every="1d",
        buffer=1,
        min_age="1d",
        min_size=4,
        max_stale="1d",
        exclude=("BTC",),
    )
    btc_regime = nt.close.on("BTC").tf("1d") > nt.close.on("BTC").sma(2).tf("1d")
    alpha_1d = (nt.close.tf("1d") / nt.close.sma(2).tf("1d") - 1.0).cs.demean().cs.scale(1.0)
    strat = (
        nt.Strategy("pit_offgrid_dead_prune")
        .universe(pit_uni)
        .weights(nt.when(btc_regime, alpha_1d).otherwise(-alpha_1d), every="4h")
    )

    plan = strat.inspect(timeframe="4h")
    raw_ds = _prepare_dataset(
        frames_4h,
        timeframe="4h",
        required_timeframes=plan.timeframes,
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        referenced_symbols=plan.referenced_symbols,
        reference_symbols=frozenset({"BTC"}),
        prune_empty_unpinned=True,
    )
    assert set(raw_ds.instrument_id_strs) == set(frames_4h)

    pruned_ds = prune_never_picked_universe_symbols(
        raw_ds,
        plans=(plan,),
        referenced_symbols=plan.referenced_symbols,
    )
    # All 3 dead coins (pre-listing + mid-window off-grid + trailing off-grid) + DELTA/ECHO pruned!
    assert set(pruned_ds.instrument_id_strs) == {"ALPHA", "BRAVO", "CHARLIE", "BTC"}
    assert plan.universe_spec.cse_key() in pruned_ds.stage1_universe_overrides
    assert len(pruned_ds.stage1_universe_overrides[plan.universe_spec.cse_key()]) > 0

    # End-to-end nt.run (pruned, symbols=None) vs explicit symbols=all_syms (unpruned): 0-ULP!
    all_syms = tuple(sorted(frames_4h))
    res_pruned = nt.run(strat, data=frames_4h, timeframe="4h", settle_funding=False)
    res_unpruned = nt.run(
        strat,
        data=frames_4h,
        symbols=all_syms,
        timeframe="4h",
        settle_funding=False,
    )
    assert len(res_unpruned.trades()) > 0
    assert res_pruned.final_equity == res_unpruned.final_equity
    assert res_pruned.trades().drop("position_id").equals(res_unpruned.trades().drop("position_id"))

    # Safety check: if ALL kept coins miss an active ON-GRID step >= kept_ts[0] where a dead coin
    # has an on-grid bar, pruning bails out so active ffill / max_stale clock steps stay intact.
    gapped_frames = dict(frames_4h)
    drop_grid_ts = int(frames_4h["ALPHA"]["ts_event"][10])
    assert drop_grid_ts % four_h_ns == 0
    for picked_sym in ("ALPHA", "BRAVO", "CHARLIE"):
        gapped_frames[picked_sym] = gapped_frames[picked_sym].filter(
            pl.col("ts_event") != drop_grid_ts
        )
    gapped_ds = _prepare_dataset(
        gapped_frames,
        timeframe="4h",
        required_timeframes=plan.timeframes,
        venue_spec=PRESET_VENUES["HYPERLIQUID_PERP"],
        referenced_symbols=plan.referenced_symbols,
        reference_symbols=frozenset({"BTC"}),
        prune_empty_unpinned=True,
    )
    unpruned_on_gap = prune_never_picked_universe_symbols(
        gapped_ds,
        plans=(plan,),
        referenced_symbols=plan.referenced_symbols,
    )
    assert set(unpruned_on_gap.instrument_id_strs) == set(gapped_frames)


def test_stage1_fast_quantized_ohlcv_zero_ulp_equivalence() -> None:
    """Direct NumPy Stage-1 quantizer matches build_synthetic_instrument 0-ULP across precisions."""
    venue = PRESET_VENUES["HYPERLIQUID_PERP"]
    eq_venue = PRESET_VENUES["EQUITY"]
    t0 = _utc_ns(2025, 6, 1, 0, 0)
    raw = {
        "MICRO": _make_ohlcv_aux_df(
            t0,
            24,
            HOUR_NS,
            base_px=0.00456789,
            drift=0.0000123,
            amp=0.0001,
            phase=0.2,
            volume=1234.5678901,
            oi_base=500.0,
        ).with_columns(pl.Series("unused_aux", np.linspace(1.0, 24.0, 24))),
        "MAJOR": _make_ohlcv_aux_df(
            t0,
            24,
            HOUR_NS,
            base_px=62_345.678,
            drift=12.34,
            amp=45.6,
            phase=0.7,
            volume=98.7654321,
            oi_base=900.0,
        ).with_columns(pl.Series("unused_aux", np.linspace(2.0, 25.0, 24))),
        "SPY": _make_ohlcv_aux_df(
            t0,
            24,
            HOUR_NS,
            base_px=525.125,
            drift=0.15,
            amp=1.1,
            phase=0.1,
            volume=50_000.9,
            oi_base=0.0,
        ),
    }
    ds = _prepare_dataset(
        raw,
        timeframe="1h",
        required_timeframes=("1h", "4h"),
        venue_spec=venue,
        referenced_symbols=frozenset({"SPY"}),
        reference_symbols=frozenset({"SPY"}),
    )

    q_full = _build_stage1_quantized_ohlcv(ds)
    for alias, iid_str in ds.instrument_id_strs.items():
        vspec = eq_venue if alias == "SPY" else venue
        inst = build_synthetic_instrument(
            alias=alias,
            instrument_id=InstrumentId.from_str(iid_str),
            venue_spec=vspec,
            price_precision=ds.price_precisions[alias],
        )
        for tf_key, series in ds.bars_by_symbol_tf[alias].items():
            q_ref = _series_to_quantized_only(series, instrument=inst, timeframe=tf_key)
            assert q_ref is not None
            q_got = q_full[(alias, tf_key)]
            assert np.array_equal(q_got.ts_event, q_ref.ts_event)
            assert np.array_equal(q_got.open, q_ref.open, equal_nan=True)
            assert np.array_equal(q_got.high, q_ref.high, equal_nan=True)
            assert np.array_equal(q_got.low, q_ref.low, equal_nan=True)
            assert np.array_equal(q_got.close, q_ref.close, equal_nan=True)
            assert np.array_equal(q_got.volume, q_ref.volume, equal_nan=True)

    # Slimmed Stage-1 scope filters symbols, timeframes, and auxiliary streams
    q_slim = _build_stage1_quantized_ohlcv(
        ds,
        needed_syms=frozenset({"MICRO", "MAJOR"}),
        needed_tfs=frozenset({"4h"}),
        needed_streams=frozenset({"oi"}),
        needed_bar_fields=frozenset({"close"}),
    )
    assert set(q_slim) == {("MICRO", "4h"), ("MAJOR", "4h")}
    assert set(q_slim[("MICRO", "4h")].aux) == {"oi"}
    assert np.array_equal(q_slim[("MICRO", "4h")].close, q_full[("MICRO", "4h")].close)
