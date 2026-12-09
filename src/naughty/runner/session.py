"""Reusable BacktestEngine session management and compiled strategy execution."""

import logging
import math
from typing import Any
lazy from collections.abc import Mapping, Sequence
lazy from decimal import Decimal
lazy from operator import attrgetter

lazy import numpy as np
lazy from nautilus_trader.analysis import CAGR, CalmarRatio, MaxDrawdown
lazy from nautilus_trader.backtest import BacktestEngine
lazy from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, PortfolioConfig
lazy from nautilus_trader.execution import DefaultFillModel, FeeModel, MakerTakerFeeModel
lazy from nautilus_trader.model import (
    AccountType,
    Bar,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    Venue,
)
lazy from nautilus_trader.trading import Strategy as NautilusStrategy

lazy from naughty.expr import InvalidExprError, parse_timeframe_ns
lazy from naughty.funding import (
    InstrumentFundingSeries,
    PerpFundingModule,
    _build_funding_schedule,
    resolve_funding_settlement_rates,
)
lazy from naughty.runner.data import (
    QuantizedOhlcv,
    _PreparedDataset,
    _series_to_bars_and_quantized,
)
lazy from naughty.runner.results import (
    BacktestResult,
    _compute_metrics_and_frames,
    _reconstruct_fallback_equity,
)
lazy from naughty.runner.venues import (
    PRESET_VENUES,
    AssetClass,
    _SpreadSlipFeeModel,
    build_synthetic_instrument,
)

logger = logging.getLogger(__name__)


def _call_hook(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    fn = getattr(obj, name, None)
    return fn(*args, **kwargs) if callable(fn) else None


def _validate_capital(capital: object) -> float:
    if (
        isinstance(capital, bool)
        or not isinstance(capital, int | float)
        or not math.isfinite(float(capital))
        or capital <= 0.0
    ):
        raise InvalidExprError(f"capital must be a positive number > 0, got {capital!r}.")
    return float(capital)


def _collect_spread_context(
    dataset: _PreparedDataset,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], frozenset[str]]:
    spread_series_by_inst: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    quote_tick_insts: set[str] = set()
    if dataset.venue_spec.fees.include_spread:
        for alias, iid_str in dataset.instrument_id_strs.items():
            base_s = dataset.bars_by_symbol_tf.get(alias, {}).get(dataset.timeframe)
            if base_s is not None and "spread" in base_s.aux:
                spread_series_by_inst[iid_str] = (base_s.ts_event, base_s.aux["spread"])
            if dataset.ticks_by_symbol.get(alias):
                quote_tick_insts.add(iid_str)
    return spread_series_by_inst, frozenset(quote_tick_insts)


def _resolve_fee_model(dataset: _PreparedDataset, fee_model: FeeModel | None) -> FeeModel:
    if fee_model is not None:
        return fee_model
    venue_spec = dataset.venue_spec
    spread_series_by_inst, quote_tick_insts = _collect_spread_context(dataset)

    if venue_spec.fees.include_spread or venue_spec.fees.stop_slip_offset > 0.0:
        return _SpreadSlipFeeModel(
            maker=venue_spec.fees.maker,
            taker=venue_spec.fees.taker,
            include_spread=venue_spec.fees.include_spread,
            stop_slip_offset=venue_spec.fees.stop_slip_offset,
            spread_series_by_inst=spread_series_by_inst,
            quote_tick_insts=quote_tick_insts,
            max_spread_bps=venue_spec.fees.max_spread_bps,
        )
    return MakerTakerFeeModel(
        Decimal(str(venue_spec.fees.maker)),
        Decimal(str(venue_spec.fees.taker)),
    )


def _build_funding_series_by_venue(
    dataset: _PreparedDataset,
    *,
    settle_funding: bool,
) -> dict[Venue, dict[InstrumentId, InstrumentFundingSeries]]:
    funding_series_by_venue: dict[Venue, dict[InstrumentId, InstrumentFundingSeries]] = {}
    if not (settle_funding and dataset.venue_spec.asset_class is AssetClass.CRYPTO_PERP):
        return funding_series_by_venue
    tf_ns = parse_timeframe_ns(dataset.timeframe)
    ref_set = dataset.reference_symbols
    for alias, iid_str in dataset.instrument_id_strs.items():
        if alias in ref_set:
            continue
        base_s = dataset.bars_by_symbol_tf.get(alias, {}).get(dataset.timeframe)
        if base_s is None:
            continue
        rates = resolve_funding_settlement_rates(
            base_s.ts_event,
            base_s.aux.get("funding"),
            timeframe_ns=tf_ns,
            explicit_settlement=base_s.aux.get("funding_settlement"),
        )
        if rates is None or not bool(np.any(np.isfinite(rates) & (rates != 0.0))):
            continue
        raw_mark = base_s.aux.get("mark_px")
        marks = (
            np.where(np.isfinite(raw_mark) & (raw_mark > 0.0), raw_mark, base_s.close)
            if raw_mark is not None
            else base_s.close
        )
        iid = InstrumentId.from_str(iid_str)
        funding_series_by_venue.setdefault(iid.venue, {})[iid] = InstrumentFundingSeries(
            instrument_id=iid,
            ts_event=base_s.ts_event,
            funding_rate=rates,
            mark_price=marks,
        )
    return funding_series_by_venue


class _ReusableBacktestSession:
    """Reusable ``BacktestEngine`` + pre-built ``Bar``/funding session for single runs & sweeps.

    Constructs venues, ``PerpFundingModule``s, instruments, Nautilus ``Bar`` objects, and
    quantized OHLCV arrays once, then resets cleanly (``engine.reset()``,
    ``engine.clear_strategies()``, ``mod.reset()``) between sweep combinations and supports
    ``reload_dataset()`` via ``engine.clear_data()`` so zero state ever leaks across runs.
    """

    __slots__ = (
        "_active_strategy",
        "_aux_payload",
        "_base_ccy",
        "_base_ts_union",
        "_cse_cache",
        "_custom_fee_model",
        "_dataset",
        "_engine",
        "_fee_model_arg",
        "_fill_model_arg",
        "_funding_modules",
        "_funding_modules_by_venue",
        "_has_run",
        "_has_ticks",
        "_init_cap",
        "_instruments",
        "_per_venue_cap",
        "_quantized_ohlcv",
        "_ref_set",
        "_resolved_fee_model",
        "_run_analysis",
        "_settle_funding",
        "_traded_venues",
    )

    def __init__(
        self,
        *,
        dataset: _PreparedDataset,
        capital: float = 100_000.0,
        fill_model: Any | None = None,
        fee_model: FeeModel | None = None,
        settle_funding: bool = True,
        cse_cache: dict[Any, Any] | None = None,
        run_analysis: bool = True,
    ) -> None:
        self._init_cap = _validate_capital(capital)
        if fee_model is not None and not isinstance(fee_model, FeeModel):
            raise InvalidExprError(
                f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}."
            )

        self._cse_cache = cse_cache
        self._fill_model_arg = fill_model
        self._fee_model_arg = fee_model
        self._custom_fee_model = fee_model is not None
        self._settle_funding = bool(settle_funding)
        self._run_analysis = bool(run_analysis)
        self._active_strategy: NautilusStrategy | None = None
        self._has_run = False
        self._init_engine_for_dataset(dataset)

    def _init_engine_for_dataset(self, dataset: _PreparedDataset) -> None:
        self._dataset = dataset
        self._ref_set = dataset.reference_symbols
        self._active_strategy = None
        self._has_run = False

        venue_spec = dataset.venue_spec
        iids = {a: InstrumentId.from_str(s) for a, s in dataset.instrument_id_strs.items()}
        traded_venues = list(
            dict.fromkeys(iid.venue for a, iid in iids.items() if a not in self._ref_set)
        ) or [Venue(venue_spec.name)]
        self._traded_venues = traded_venues
        ref_only_venues = list(
            dict.fromkeys(iid.venue for iid in iids.values() if iid.venue not in traded_venues)
        )

        self._base_ccy = Currency.from_str(venue_spec.base_currency)
        resolved_fee_model = _resolve_fee_model(dataset, self._fee_model_arg)
        self._resolved_fee_model = resolved_fee_model
        resolved_fill_model = (
            self._fill_model_arg if self._fill_model_arg is not None else DefaultFillModel(1.0, 0.0)
        )
        funding_series_by_venue = _build_funding_series_by_venue(
            dataset, settle_funding=self._settle_funding
        )

        engine_cfg = (
            BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True))
            if self._run_analysis
            else BacktestEngineConfig(
                logging=LoggerConfig(bypass_logging=True),
                run_analysis=False,
                portfolio=PortfolioConfig(equity_curve=False),
            )
        )
        self._engine = BacktestEngine(engine_cfg)
        if self._run_analysis:
            self._engine.portfolio.register_statistic(MaxDrawdown())
            self._engine.portfolio.register_statistic(CAGR())
            self._engine.portfolio.register_statistic(CalmarRatio())
        self._funding_modules: list[PerpFundingModule] = []
        self._funding_modules_by_venue: dict[Venue, PerpFundingModule] = {}
        self._instruments: dict[str, Any] = {}
        self._per_venue_cap = self._init_cap / float(len(traded_venues))

        try:
            self._register_venues(
                ref_only_venues=ref_only_venues,
                fill_model=resolved_fill_model,
                fee_model=resolved_fee_model,
                funding_series_by_venue=funding_series_by_venue,
            )
            self._register_instruments(iids)
            self._load_data()
        except BaseException:
            self._engine.dispose()
            raise

    def _register_venues(
        self,
        *,
        ref_only_venues: Sequence[Venue],
        fill_model: Any,
        fee_model: FeeModel,
        funding_series_by_venue: Mapping[Venue, Mapping[InstrumentId, InstrumentFundingSeries]],
    ) -> None:
        venue_spec = self._dataset.venue_spec
        base_ccy = self._base_ccy
        venue_base_ccy: Currency | None = (
            None if venue_spec.account_type is AccountType.CASH else base_ccy
        )
        for v in self._traded_venues:
            v_modules: list[Any] | None = None
            v_funding = funding_series_by_venue.get(v)
            if v_funding:
                f_mod = PerpFundingModule(v_funding, settlement_currency=base_ccy)
                self._funding_modules.append(f_mod)
                self._funding_modules_by_venue[v] = f_mod
                v_modules = [f_mod]
            self._engine.add_venue(
                venue=v,
                oms_type=venue_spec.oms_type,
                account_type=venue_spec.account_type,
                starting_balances=[Money(self._per_venue_cap, base_ccy)],
                base_currency=venue_base_ccy,
                fill_model=fill_model,
                fee_model=fee_model,
                modules=v_modules,
                allow_cash_borrowing=venue_spec.allow_cash_borrowing,
            )
        usd_ccy = Currency.from_str("USD")
        for rv in ref_only_venues:
            self._engine.add_venue(
                venue=rv,
                oms_type=OmsType.NETTING,
                account_type=AccountType.MARGIN,
                starting_balances=[Money(1.0, usd_ccy)],
                base_currency=usd_ccy,
                fill_model=fill_model,
                fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            )

    def _register_instruments(self, iids: Mapping[str, InstrumentId]) -> None:
        dataset = self._dataset
        engine = self._engine
        ref_set = self._ref_set
        venue_spec = dataset.venue_spec

        for alias, iid in iids.items():
            if alias in dataset.instrument_specs:
                inst = dataset.instrument_specs[alias]
            else:
                synth_vspec = PRESET_VENUES["EQUITY"] if alias in ref_set else venue_spec
                inst = build_synthetic_instrument(
                    alias=alias,
                    instrument_id=iid,
                    venue_spec=synth_vspec,
                    price_precision=dataset.price_precisions[alias],
                )
            self._instruments[alias] = inst
            engine.add_instrument(inst)

    def _load_data(self) -> None:
        dataset = self._dataset
        engine = self._engine
        ref_set = self._ref_set

        bar_groups: list[tuple[str, list[Bar]]] = []
        base_ts_union: list[np.ndarray] = []
        aux_payload: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
        quantized_ohlcv: dict[tuple[str, str], QuantizedOhlcv] = {}

        for alias, inst in self._instruments.items():
            for tf_key, bar_series in dataset.bars_by_symbol_tf[alias].items():
                if tf_key == dataset.timeframe and alias not in ref_set:
                    base_ts_union.append(bar_series.ts_event)
                if bar_series.aux:
                    aux_payload[(alias, tf_key)] = (bar_series.ts_event, bar_series.aux)
                bars_chunk, q_ohlcv = _series_to_bars_and_quantized(
                    bar_series, instrument=inst, timeframe=tf_key
                )
                if bars_chunk:
                    bar_groups.append((str(bars_chunk[0].bar_type), bars_chunk))
                    quantized_ohlcv[(alias, tf_key)] = q_ohlcv

        self._base_ts_union = base_ts_union
        self._aux_payload = aux_payload
        self._quantized_ohlcv = quantized_ohlcv

        if len(bar_groups) == 1:
            all_bars = bar_groups[0][1]
        elif bar_groups:
            bar_groups.sort(key=lambda item: item[0])
            all_bars = [*chunk for _, chunk in bar_groups]
            all_bars.sort(key=attrgetter("ts_event"))
        else:
            all_bars = []

        all_ticks = [*ticks for ticks in dataset.ticks_by_symbol.values()]
        if all_ticks:
            all_ticks.sort(key=attrgetter("ts_event"))

        self._has_ticks = bool(all_ticks)
        if all_ticks:
            if all_bars:
                engine.add_data(all_bars, validate=False, sort=False)
            engine.add_data(all_ticks, validate=False, sort=True)
            for f_mod in self._funding_modules:
                f_mod.set_bar_timestamps(None)
            return

        if all_bars:
            engine.add_data(all_bars, validate=False, sort=True)
        if self._funding_modules:
            all_bar_ts_parts = [
                bar_s.ts_event
                for tf_map in dataset.bars_by_symbol_tf.values()
                for bar_s in tf_map.values()
                if len(bar_s) > 0
            ]
            if all_bar_ts_parts:
                sorted_bar_ts = (
                    all_bar_ts_parts[0]
                    if len(all_bar_ts_parts) == 1
                    else np.unique(np.concatenate(all_bar_ts_parts))
                )
                for f_mod in self._funding_modules:
                    f_mod.set_bar_timestamps(sorted_bar_ts)
            else:
                for f_mod in self._funding_modules:
                    f_mod.set_bar_timestamps(None)

    def _can_reload_in_place(
        self,
        dataset: _PreparedDataset,
        new_funding_by_venue: Mapping[Venue, Mapping[InstrumentId, InstrumentFundingSeries]],
    ) -> bool:
        prev = self._dataset
        return (
            dataset.venue_spec == prev.venue_spec
            and dataset.timeframe == prev.timeframe
            and dataset.instrument_id_strs == prev.instrument_id_strs
            and dataset.price_precisions == prev.price_precisions
            and dataset.reference_symbols == prev.reference_symbols
            and dataset.instrument_specs == prev.instrument_specs
            and set(new_funding_by_venue).issubset(self._funding_modules_by_venue)
        )

    def reload_dataset(
        self,
        dataset: _PreparedDataset,
        *,
        keep_strategies: bool = False,
        cse_cache: dict[Any, Any] | None = None,
    ) -> None:
        """Reload bars/ticks/funding while reusing the ``BacktestEngine``, venues, and instruments.

        Falls back transparently to rebuilding the engine only if venue specs, instruments, or
        active funding venues changed.
        """
        new_funding = _build_funding_series_by_venue(dataset, settle_funding=self._settle_funding)
        if not self._can_reload_in_place(dataset, new_funding):
            self._engine.dispose()
            if cse_cache is not None:
                self._cse_cache = cse_cache
            elif isinstance(self._cse_cache, dict):
                self._cse_cache.clear()
            self._init_engine_for_dataset(dataset)
            return

        engine = self._engine
        engine.reset()
        if not keep_strategies:
            engine.clear_strategies()
            self._active_strategy = None
        engine.clear_data()
        self._has_run = False
        self._dataset = dataset

        if cse_cache is not None:
            self._cse_cache = cse_cache
        elif isinstance(self._cse_cache, dict):
            self._cse_cache.clear()

        if not self._custom_fee_model and isinstance(self._resolved_fee_model, _SpreadSlipFeeModel):
            spread_series, quote_tick_insts = _collect_spread_context(dataset)
            self._resolved_fee_model._spread_series = spread_series
            self._resolved_fee_model._quote_tick_insts = quote_tick_insts

        if self._funding_modules_by_venue:
            for venue, f_mod in self._funding_modules_by_venue.items():
                schedule, needs_fallback = _build_funding_schedule(new_funding.get(venue, {}))
                f_mod._schedule = schedule
                f_mod._needs_bar_fallback = needs_fallback
                f_mod.reset()

        self._load_data()
        if keep_strategies and self._active_strategy is not None and not self._quantized_ohlcv:
            engine.clear_strategies()
            self._active_strategy = None

    def _compute_final_equity(self) -> float:
        portfolio = self._engine.portfolio
        base_ccy = self._base_ccy

        def _ccy_val(mapping: Mapping[Currency, Money] | None) -> float | None:
            money = mapping.get(base_ccy) if mapping else None
            return float(money.as_double()) if money is not None else None

        final_equity = 0.0
        for v in self._traded_venues:
            account = portfolio.account(v)
            if account is None:
                final_equity += self._per_venue_cap
                continue
            if (
                not bool(account.is_cash_account())
                and (eq_val := _ccy_val(portfolio.equity(v))) is not None
            ):
                final_equity += eq_val
                continue
            bal_money = account.balance_total(base_ccy)
            cash_bal = float(bal_money.as_double()) if bal_money is not None else 0.0
            extra_map = (
                portfolio.mark_values(v)
                if bool(account.is_cash_account())
                else portfolio.unrealized_pnls(v)
            )
            final_equity += cash_bal + (_ccy_val(extra_map) or 0.0)
        return final_equity

    def _collect_snapshot_equity(
        self,
        *,
        merged_ts: np.ndarray,
        final_equity: float,
    ) -> list[tuple[int, float]] | None:
        if not self._run_analysis or merged_ts.size == 0:
            return None
        engine = self._engine
        total_eq = np.zeros(merged_ts.shape[0], dtype=np.float64)
        for v in self._traded_venues:
            account = engine.portfolio.account(v)
            if account is None or bool(account.is_cash_account()):
                return None
            snap_pairs = [
                (int(snap.ts_event), float(base_eq.as_double()))
                for snap in engine.portfolio.snapshots(account.id)
                if (base_eq := snap.base_currency_equity) is not None
            ]
            if not snap_pairs:
                return None
            snap_ts_seq, snap_eq_seq = zip(*snap_pairs, strict=True)
            snap_ts = np.asarray(snap_ts_seq, dtype=np.int64)
            snap_eq = np.asarray(snap_eq_seq, dtype=np.float64)
            if snap_ts.size > 1 and bool(np.any(snap_ts[1:] < snap_ts[:-1])):
                order = np.argsort(snap_ts, kind="mergesort")
                snap_ts = snap_ts[order]
                snap_eq = snap_eq[order]
            idx = np.searchsorted(snap_ts, merged_ts, side="right") - 1
            total_eq += np.where(idx >= 0, snap_eq[np.maximum(idx, 0)], self._per_venue_cap)
        total_eq[-1] = final_equity
        return list(zip(merged_ts.tolist(), total_eq.tolist(), strict=True))

    def _extract_nautilus_stats(
        self,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
        n_stats_pnls: dict[str, Any] = {}
        n_stats_returns: dict[str, Any] = {}
        n_stats_general: dict[str, Any] = {}
        n_ret_ts = np.empty(0, dtype=np.int64)
        n_ret_vals = np.empty(0, dtype=np.float64)
        if not self._run_analysis:
            return n_stats_pnls, n_stats_returns, n_stats_general, n_ret_ts, n_ret_vals
        try:
            nt_res = self._engine.get_result()
            if isinstance(raw_pnls := getattr(nt_res, "stats_pnls", None), Mapping):
                n_stats_pnls = {
                    str(k): dict(v) for k, v in raw_pnls.items() if isinstance(v, Mapping)
                }
            if isinstance(raw_rets := getattr(nt_res, "stats_returns", None), Mapping):
                n_stats_returns = dict(raw_rets)
            if isinstance(raw_gen := getattr(nt_res, "stats_general", None), Mapping):
                n_stats_general = dict(raw_gen)
            if (
                isinstance(raw_ret_map := getattr(nt_res, "returns_series", None), Mapping)
                and raw_ret_map
            ):
                sorted_rets = sorted(raw_ret_map.items(), key=lambda kv: int(kv[0]))
                n_ret_ts = np.asarray([int(k) for k, _ in sorted_rets], dtype=np.int64)
                n_ret_vals = np.asarray([float(v) for _, v in sorted_rets], dtype=np.float64)
        except Exception as exc:
            logger.warning("Failed to extract native Nautilus PortfolioAnalyzer stats: %s", exc)
        return n_stats_pnls, n_stats_returns, n_stats_general, n_ret_ts, n_ret_vals

    def _extract_strategy_telemetry(
        self,
        nautilus_strategy: NautilusStrategy,
        *,
        final_equity: float,
        positions: Sequence[Any],
    ) -> tuple[
        tuple[np.ndarray, np.ndarray] | None,
        list[tuple[int, float]],
        dict[str, list[Any]] | None,
        list[dict[str, Any]],
        dict[str, int],
    ]:
        settled_ts = {mod.last_settled_ts_ns for mod in self._funding_modules}
        equity_arrays: tuple[np.ndarray, np.ndarray] | None = None
        equity_points: list[tuple[int, float]] = []

        raw_arrs = _call_hook(nautilus_strategy, "naughty_equity_arrays")
        if isinstance(raw_arrs, tuple) and len(raw_arrs) == 2 and raw_arrs[0].size > 0:
            ts_a = np.ascontiguousarray(raw_arrs[0], dtype=np.int64)
            val_a = np.ascontiguousarray(raw_arrs[1], dtype=np.float64)
            if int(ts_a[-1]) in settled_ts:
                val_a = val_a.copy()
                val_a[-1] = final_equity
            equity_arrays = (ts_a, val_a)
        else:
            raw_pts = _call_hook(nautilus_strategy, "naughty_equity_points")
            equity_points = list(raw_pts) if raw_pts is not None else []
            if equity_points and equity_points[-1][0] in settled_ts:
                equity_points[-1] = (equity_points[-1][0], final_equity)
            if not equity_points and self._base_ts_union:
                merged_ts = np.unique(np.concatenate(self._base_ts_union))
                if merged_ts.size == 1:
                    equity_points = [(int(merged_ts[0]), final_equity)]
                elif merged_ts.size >= 2:
                    snap_eq = self._collect_snapshot_equity(
                        merged_ts=merged_ts,
                        final_equity=final_equity,
                    )
                    equity_points = (
                        snap_eq
                        if snap_eq is not None
                        else _reconstruct_fallback_equity(
                            merged_ts=merged_ts,
                            initial_capital=self._init_cap,
                            final_equity=final_equity,
                            positions=positions,
                        )
                    )

        raw_cols = _call_hook(nautilus_strategy, "naughty_watched_columns")
        watched_columns: dict[str, list[Any]] | None = (
            dict(raw_cols) if isinstance(raw_cols, Mapping) else None
        )
        watched_records: list[dict[str, Any]] = []
        if watched_columns is None:
            raw_recs = _call_hook(nautilus_strategy, "naughty_watched_records")
            watched_records = list(raw_recs) if raw_recs is not None else []

        raw_diag = _call_hook(nautilus_strategy, "naughty_diagnostics")
        raw_diagnostics: dict[str, int] = dict(raw_diag) if raw_diag is not None else {}
        return equity_arrays, equity_points, watched_columns, watched_records, raw_diagnostics

    def run_strategy(
        self,
        nautilus_strategy: NautilusStrategy,
        *,
        strategy_name: str = "strategy",
        params: Mapping[str, Any] | None = None,
    ) -> BacktestResult:
        """Execute ``nautilus_strategy`` on this session, resetting cleanly if previously run."""
        engine = self._engine
        same_strategy = nautilus_strategy is self._active_strategy
        if self._has_run:
            engine.reset()
            if not same_strategy:
                engine.clear_strategies()
                self._active_strategy = None
            for mod in self._funding_modules:
                mod.reset()
        self._has_run = True

        if self._aux_payload:
            _call_hook(nautilus_strategy, "naughty_ingest_aux_series", self._aux_payload)
        _call_hook(
            nautilus_strategy,
            "naughty_precompute_backtest_tape",
            self._quantized_ohlcv,
            cse_cache=self._cse_cache,
        )
        if self._has_ticks:
            _call_hook(nautilus_strategy, "naughty_set_has_ticks", True)

        if not same_strategy:
            engine.add_strategy(nautilus_strategy)
            self._active_strategy = nautilus_strategy
        engine.run()

        final_equity = self._compute_final_equity()
        (
            n_stats_pnls,
            n_stats_returns,
            n_stats_general,
            n_ret_ts,
            n_ret_vals,
        ) = self._extract_nautilus_stats()
        total_funding_pnl = sum(mod.total_funding_pnl for mod in self._funding_modules)
        positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]
        (
            equity_arrays,
            equity_points,
            watched_columns,
            watched_records,
            raw_diagnostics,
        ) = self._extract_strategy_telemetry(
            nautilus_strategy, final_equity=final_equity, positions=positions
        )
        orders = list(engine.cache.orders())

        return _compute_metrics_and_frames(
            strategy_name=strategy_name,
            params=dict(params) if params is not None else {},
            timeframe=self._dataset.timeframe,
            initial_capital=self._init_cap,
            final_equity=final_equity,
            equity_points=equity_points,
            positions=positions,
            orders=orders,
            watched_records=watched_records,
            raw_diagnostics=raw_diagnostics,
            nautilus_stats_pnls=n_stats_pnls,
            nautilus_stats_returns=n_stats_returns,
            nautilus_stats_general=n_stats_general,
            nautilus_returns_ts=n_ret_ts,
            nautilus_returns_vals=n_ret_vals,
            total_funding_pnl=total_funding_pnl,
            equity_arrays=equity_arrays,
            watched_columns=watched_columns,
            asset_class=self._dataset.venue_spec.asset_class,
        )

    def dispose(self) -> None:
        self._active_strategy = None
        self._engine.dispose()


def execute_nautilus_backtest(
    nautilus_strategy: NautilusStrategy,
    *,
    dataset: _PreparedDataset,
    capital: float = 100_000.0,
    strategy_name: str = "strategy",
    params: Mapping[str, Any] | None = None,
    fill_model: Any | None = None,
    fee_model: FeeModel | None = None,
    settle_funding: bool = True,
    cse_cache: dict[Any, Any] | None = None,
) -> BacktestResult:
    """Execute a compiled or native ``NautilusStrategy`` inside ``BacktestEngine`` safely."""
    session = _ReusableBacktestSession(
        dataset=dataset,
        capital=capital,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        cse_cache=cse_cache,
    )
    try:
        return session.run_strategy(
            nautilus_strategy,
            strategy_name=strategy_name,
            params=params,
        )
    finally:
        session.dispose()


__all__ = [
    "_ReusableBacktestSession",
    "_validate_capital",
    "execute_nautilus_backtest",
]
