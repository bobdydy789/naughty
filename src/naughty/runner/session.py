"""Reusable BacktestEngine session management and compiled strategy execution."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from nautilus_trader.analysis import CAGR, CalmarRatio, MaxDrawdown
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, PortfolioConfig
from nautilus_trader.execution import DefaultFillModel, FeeModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    Venue,
)

from naughty.expr import InvalidExprError, parse_timeframe_ns
from naughty.funding import (
    InstrumentFundingSeries,
    PerpFundingModule,
    resolve_funding_settlement_rates,
)
from naughty.runner.data import QuantizedOhlcv, _PreparedDataset, _series_to_bars_and_quantized
from naughty.runner.results import (
    BacktestResult,
    _compute_metrics_and_frames,
    _reconstruct_fallback_equity,
)
from naughty.runner.venues import (
    PRESET_VENUES,
    AssetClass,
    _SpreadSlipFeeModel,
    build_synthetic_instrument,
)

if TYPE_CHECKING:
    from nautilus_trader.trading import Strategy as NautilusStrategy

    from naughty.strategy import InstrumentsInput, MissingBarPolicy, Strategy, StrategyPlan

logger = logging.getLogger(__name__)


@runtime_checkable
class CompiledStrategyProtocol(Protocol):
    """Optional telemetry and acceleration hooks exposed by compiled ``NaughtyStrategy``."""

    def naughty_ingest_aux_series(
        self,
        payload: Mapping[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]],
    ) -> None: ...

    def naughty_precompute_backtest_tape(
        self,
        quantized_ohlcv: Mapping[tuple[str, str], QuantizedOhlcv],
        *,
        cse_cache: dict[Any, Any] | None = None,
    ) -> None: ...

    def naughty_set_has_ticks(self, has_ticks: bool) -> None: ...

    def naughty_equity_arrays(self) -> tuple[np.ndarray, np.ndarray]: ...

    def naughty_equity_points(self) -> Sequence[tuple[int, float]]: ...

    def naughty_watched_columns(self) -> dict[str, list[Any]]: ...

    def naughty_watched_records(self) -> Sequence[dict[str, Any]]: ...

    def naughty_diagnostics(self) -> Mapping[str, int]: ...


def _compile_strategy_prepared(
    strat: Strategy,
    *,
    instruments: InstrumentsInput,
    timeframe: str,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    sync_grace_ms: int,
    rebalance_timeout_ms: int,
    reference_only: Sequence[str],
    plan: StrategyPlan | None = None,
) -> NautilusStrategy:
    """Compile ``strat``, skipping redundant ``inspect()`` when ``plan`` is already bound."""
    if plan is not None:
        from naughty.compiler import (  # noqa: PLC0415 - breaks runner <-> compiler cycle
            compile_strategy,
        )

        return compile_strategy(
            strat,
            instruments=instruments,
            timeframe=timeframe,
            missing_bar=missing_bar,
            ffill_limit=ffill_limit,
            sync_grace_ms=sync_grace_ms,
            rebalance_timeout_ms=rebalance_timeout_ms,
            reference_only=reference_only,
            _plan=plan,
        )
    return strat.compile(
        instruments=instruments,
        timeframe=timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        reference_only=reference_only,
    )


def _resolve_fee_model(dataset: _PreparedDataset, fee_model: FeeModel | None) -> FeeModel:
    if fee_model is not None:
        return fee_model
    venue_spec = dataset.venue_spec
    spread_series_by_inst: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    quote_tick_insts: set[str] = set()
    if venue_spec.fees.include_spread:
        for alias, iid_str in dataset.instrument_id_strs.items():
            base_s = dataset.bars_by_symbol_tf.get(alias, {}).get(dataset.timeframe)
            if base_s is not None and "spread" in base_s.aux:
                spread_series_by_inst[iid_str] = (base_s.ts_event, base_s.aux["spread"])
            if dataset.ticks_by_symbol.get(alias):
                quote_tick_insts.add(iid_str)

    if venue_spec.fees.include_spread or venue_spec.fees.stop_slip_offset > 0.0:
        return _SpreadSlipFeeModel(
            maker=venue_spec.fees.maker,
            taker=venue_spec.fees.taker,
            include_spread=venue_spec.fees.include_spread,
            stop_slip_offset=venue_spec.fees.stop_slip_offset,
            spread_series_by_inst=spread_series_by_inst,
            quote_tick_insts=frozenset(quote_tick_insts),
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
    ``engine.clear_strategies()``, ``mod.reset()``) between sweep combinations so zero state
    ever leaks across runs.
    """

    __slots__ = (
        "_aux_payload",
        "_base_ccy",
        "_base_ts_union",
        "_cse_cache",
        "_dataset",
        "_engine",
        "_funding_modules",
        "_has_run",
        "_has_ticks",
        "_init_cap",
        "_per_venue_cap",
        "_quantized_ohlcv",
        "_ref_set",
        "_run_analysis",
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
        if (
            isinstance(capital, bool)
            or not isinstance(capital, int | float)
            or not math.isfinite(float(capital))
            or capital <= 0.0
        ):
            raise InvalidExprError(f"capital must be a positive number > 0, got {capital!r}.")
        if fee_model is not None and not isinstance(fee_model, FeeModel):
            raise InvalidExprError(
                f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}."
            )

        self._dataset = dataset
        self._init_cap = float(capital)
        self._cse_cache = cse_cache
        self._has_run = False
        self._ref_set = dataset.reference_symbols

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
        resolved_fee_model = _resolve_fee_model(dataset, fee_model)
        resolved_fill_model = fill_model if fill_model is not None else DefaultFillModel(1.0, 0.0)
        funding_series_by_venue = _build_funding_series_by_venue(
            dataset, settle_funding=settle_funding
        )

        self._run_analysis = bool(run_analysis)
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
        self._per_venue_cap = self._init_cap / float(len(traded_venues))

        try:
            self._register_venues(
                ref_only_venues=ref_only_venues,
                fill_model=resolved_fill_model,
                fee_model=resolved_fee_model,
                funding_series_by_venue=funding_series_by_venue,
            )
            self._load_instruments_and_data(iids)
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

    def _load_instruments_and_data(self, iids: Mapping[str, InstrumentId]) -> None:
        dataset = self._dataset
        engine = self._engine
        ref_set = self._ref_set
        venue_spec = dataset.venue_spec

        bar_groups: list[tuple[str, list[Bar]]] = []
        base_ts_union: list[np.ndarray] = []
        aux_payload: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
        quantized_ohlcv: dict[tuple[str, str], QuantizedOhlcv] = {}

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
            engine.add_instrument(inst)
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
            all_bars = [b for _, chunk in bar_groups for b in chunk]
            all_bars.sort(key=attrgetter("ts_event"))
        else:
            all_bars = []

        all_ticks = [t for ticks in dataset.ticks_by_symbol.values() for t in ticks]
        if all_ticks:
            all_ticks.sort(key=attrgetter("ts_event"))

        self._has_ticks = bool(all_ticks)
        if all_ticks:
            if all_bars:
                engine.add_data(all_bars, validate=False, sort=False)
            engine.add_data(all_ticks, validate=False, sort=True)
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

    def _compute_final_equity(self) -> float:
        engine = self._engine
        base_ccy = self._base_ccy
        final_equity = 0.0
        for v in self._traded_venues:
            account = engine.portfolio.account(v)
            if account is None:
                final_equity += self._per_venue_cap
                continue
            if bool(account.is_cash_account()):
                bal_money = account.balance_total(base_ccy)
                cash_bal = float(bal_money.as_double()) if bal_money is not None else 0.0
                mark_map = engine.portfolio.mark_values(v)
                mark_money = mark_map.get(base_ccy) if mark_map else None
                mark_val = float(mark_money.as_double()) if mark_money is not None else 0.0
                final_equity += cash_bal + mark_val
            else:
                eq_map = engine.portfolio.equity(v)
                eq_money = eq_map.get(base_ccy) if eq_map else None
                if eq_money is not None:
                    final_equity += float(eq_money.as_double())
                else:
                    bal_money = account.balance_total(base_ccy)
                    cash_bal = float(bal_money.as_double()) if bal_money is not None else 0.0
                    unreal_map = engine.portfolio.unrealized_pnls(v)
                    unreal_money = unreal_map.get(base_ccy) if unreal_map else None
                    unreal_val = (
                        float(unreal_money.as_double()) if unreal_money is not None else 0.0
                    )
                    final_equity += cash_bal + unreal_val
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
            snaps = engine.portfolio.snapshots(account.id)
            snap_ts_list: list[int] = []
            snap_eq_list: list[float] = []
            for snap in snaps:
                base_eq = snap.base_currency_equity
                if base_eq is not None:
                    snap_ts_list.append(int(snap.ts_event))
                    snap_eq_list.append(float(base_eq.as_double()))
            if not snap_ts_list:
                return None
            snap_ts = np.asarray(snap_ts_list, dtype=np.int64)
            snap_eq = np.asarray(snap_eq_list, dtype=np.float64)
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
        try:
            nt_res = self._engine.get_result()
            raw_pnls = getattr(nt_res, "stats_pnls", None)
            if isinstance(raw_pnls, Mapping):
                n_stats_pnls = {
                    str(k): dict(v) for k, v in raw_pnls.items() if isinstance(v, Mapping)
                }
            raw_rets = getattr(nt_res, "stats_returns", None)
            if isinstance(raw_rets, Mapping):
                n_stats_returns = dict(raw_rets)
            raw_gen = getattr(nt_res, "stats_general", None)
            if isinstance(raw_gen, Mapping):
                n_stats_general = dict(raw_gen)
            raw_ret_map = getattr(nt_res, "returns_series", None)
            if isinstance(raw_ret_map, Mapping) and raw_ret_map:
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
        funding_modules = self._funding_modules
        equity_arrays: tuple[np.ndarray, np.ndarray] | None = None
        equity_points: list[tuple[int, float]] = []

        eq_arr_fn = getattr(nautilus_strategy, "naughty_equity_arrays", None)
        if callable(eq_arr_fn):
            raw_arrs = eq_arr_fn()
            if isinstance(raw_arrs, tuple) and len(raw_arrs) == 2 and raw_arrs[0].size > 0:
                ts_a = np.ascontiguousarray(raw_arrs[0], dtype=np.int64)
                val_a = np.ascontiguousarray(raw_arrs[1], dtype=np.float64)
                last_ts = int(ts_a[-1])
                if any(mod.last_settled_ts_ns == last_ts for mod in funding_modules):
                    val_a = val_a.copy()
                    val_a[-1] = final_equity
                equity_arrays = (ts_a, val_a)
        if equity_arrays is None:
            eq_fn = getattr(nautilus_strategy, "naughty_equity_points", None)
            equity_points = list(eq_fn()) if callable(eq_fn) else []
            if equity_points and any(
                mod.last_settled_ts_ns == equity_points[-1][0] for mod in funding_modules
            ):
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

        watched_columns: dict[str, list[Any]] | None = None
        watched_records: list[dict[str, Any]] = []
        watched_col_fn = getattr(nautilus_strategy, "naughty_watched_columns", None)
        if callable(watched_col_fn):
            raw_cols = watched_col_fn()
            if isinstance(raw_cols, dict):
                watched_columns = raw_cols
        if watched_columns is None:
            watched_fn = getattr(nautilus_strategy, "naughty_watched_records", None)
            watched_records = list(watched_fn()) if callable(watched_fn) else []

        diag_fn = getattr(nautilus_strategy, "naughty_diagnostics", None)
        raw_diagnostics: dict[str, int] = dict(diag_fn()) if callable(diag_fn) else {}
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
        if self._has_run:
            engine.reset()
            engine.clear_strategies()
            for mod in self._funding_modules:
                mod.reset()
        self._has_run = True

        if self._aux_payload:
            ingest_aux = getattr(nautilus_strategy, "naughty_ingest_aux_series", None)
            if callable(ingest_aux):
                ingest_aux(self._aux_payload)

        precompute_fn = getattr(nautilus_strategy, "naughty_precompute_backtest_tape", None)
        if callable(precompute_fn):
            precompute_fn(self._quantized_ohlcv, cse_cache=self._cse_cache)

        if self._has_ticks:
            set_has_ticks = getattr(nautilus_strategy, "naughty_set_has_ticks", None)
            if callable(set_has_ticks):
                set_has_ticks(True)

        engine.add_strategy(nautilus_strategy)
        engine.run()

        final_equity = self._compute_final_equity()
        if self._run_analysis:
            (
                n_stats_pnls,
                n_stats_returns,
                n_stats_general,
                n_ret_ts,
                n_ret_vals,
            ) = self._extract_nautilus_stats()
        else:
            n_stats_pnls, n_stats_returns, n_stats_general = {}, {}, {}
            n_ret_ts = np.empty(0, dtype=np.int64)
            n_ret_vals = np.empty(0, dtype=np.float64)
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
        )

    def dispose(self) -> None:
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
) -> BacktestResult:
    """Execute a compiled or native ``NautilusStrategy`` inside ``BacktestEngine`` safely."""
    session = _ReusableBacktestSession(
        dataset=dataset,
        capital=capital,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
        cse_cache=None,
    )
    try:
        return session.run_strategy(
            nautilus_strategy,
            strategy_name=strategy_name,
            params=params,
        )
    finally:
        session.dispose()


def _compile_and_execute_prepared(
    strat: Strategy,
    *,
    params: dict[str, Any],
    dataset: _PreparedDataset,
    capital: float,
    missing_bar: MissingBarPolicy,
    ffill_limit: int | None,
    sync_grace_ms: int,
    rebalance_timeout_ms: int,
    fill_model: Any | None,
    fee_model: FeeModel | None,
    settle_funding: bool,
    plan: StrategyPlan | None = None,
) -> BacktestResult:
    compiled = _compile_strategy_prepared(
        strat,
        instruments=dataset.instrument_id_strs,
        timeframe=dataset.timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        reference_only=tuple(sorted(dataset.reference_symbols)),
        plan=plan,
    )
    return execute_nautilus_backtest(
        compiled,
        dataset=dataset,
        capital=capital,
        strategy_name=strat.name,
        params=params,
        fill_model=fill_model,
        fee_model=fee_model,
        settle_funding=settle_funding,
    )


__all__ = [
    "CompiledStrategyProtocol",
    "_ReusableBacktestSession",
    "_compile_and_execute_prepared",
    "_compile_strategy_prepared",
    "execute_nautilus_backtest",
]
