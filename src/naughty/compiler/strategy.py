"""PyO3 ``NaughtyStrategyConfig``, thin ``NaughtyStrategy`` facade, and ``compile_strategy``."""

from __future__ import annotations

from array import array
from collections import deque
from math import isfinite as _isfinite
from math import nan as _NAN
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from nautilus_trader.model import (
    Bar,
    BarType,
    ClientOrderId,
    InstrumentId,
    OmsType,
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    StrategyId,
    Venue,
)
from nautilus_trader.trading import Strategy as NautilusStrategy
from nautilus_trader.trading import StrategyConfig

from naughty.compiler._primitives import (
    _DIAGNOSTIC_KEYS,
    _EMPTY_FLOAT_MAP,
    _bar_snapshot_from_row,
    _is_timeframe_boundary,
    _make_external_bar_type,
    _require_nonneg_int,
)
from naughty.compiler.barrier import BarrierFSM, BarrierPhase, FlushBatch
from naughty.compiler.hydration import (
    classify_bar_freshness,
    extract_sym_aux,
    hydrate_frames,
    ingest_historical_warmup_bars,
    populate_aux_for_step,
    update_reference_bar,
)
from naughty.compiler.lifecycle import LifecycleContext, LifecycleFSM, LifecycleState
from naughty.compiler.oms_mode_a import _ModeAExecutor
from naughty.compiler.oms_mode_b import _ModeBExecutor
from naughty.compiler.persistence import (
    load_strategy_state,
    reconcile_open_state,
    save_strategy_state,
)
from naughty.compiler.precompute import (
    PrecomputedTapeState,
    QuantizedOhlcvTuple,
    precompute_backtest_tape,
    sync_precomp_final_state_to_tape,
)
from naughty.compiler.rebalancer import RebalancerFSM
from naughty.compiler.tape import BarFreshness, _compile_tape
from naughty.compiler.valuation import _PortfolioValuation
from naughty.expr import CompilationError, ExprDType, InvalidExprError, parse_timeframe_ns
from naughty.portfolio import (
    BarHistoryEntry,
    BarSnapshot,
    PortfolioContext,
    PortfolioModel,
    model_history_window,
)
from naughty.strategy import (
    InstrumentsInput,
    MissingBarPolicy,
    StopCooldown,
    Strategy,
    StrategyMode,
    StrategyPlan,
)
from naughty.streams import AuxStreamUpdate

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import polars as pl
    from nautilus_trader.common import TimeEvent


class NaughtyStrategyConfig(StrategyConfig):
    """PyO3-compatible configuration for compiled ``NaughtyStrategy`` instances."""

    timeframe: str
    missing_bar: MissingBarPolicy
    ffill_limit: int | None
    sync_grace_ms: int
    rebalance_timeout_ms: int
    is_live: bool | None

    def __new__(
        cls,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = False,
        manage_gtd_expiry: bool = False,
    ) -> Self:
        del timeframe, missing_bar, ffill_limit, sync_grace_ms, rebalance_timeout_ms, is_live
        # Upstream NautilusTrader PyO3 stub omits kwargs on StrategyConfig.__new__
        return StrategyConfig.__new__(
            cls,
            strategy_id=strategy_id,  # ty: ignore[unknown-argument]
            order_id_tag=order_id_tag,  # ty: ignore[unknown-argument]
            oms_type=oms_type,  # ty: ignore[unknown-argument]
            manage_contingent_orders=manage_contingent_orders,  # ty: ignore[unknown-argument]
            manage_gtd_expiry=manage_gtd_expiry,  # ty: ignore[unknown-argument]
        )

    def __init__(
        self,
        timeframe: str = "1h",
        missing_bar: MissingBarPolicy = "ffill",
        ffill_limit: int | None = None,
        sync_grace_ms: int = 250,
        rebalance_timeout_ms: int = 5_000,
        is_live: bool | None = None,
        strategy_id: StrategyId | None = None,
        order_id_tag: str | None = None,
        oms_type: OmsType | None = None,
        manage_contingent_orders: bool = False,
        manage_gtd_expiry: bool = False,
    ) -> None:
        del strategy_id, order_id_tag, oms_type, manage_contingent_orders, manage_gtd_expiry
        self.timeframe = timeframe
        self.missing_bar = missing_bar
        self.ffill_limit = ffill_limit
        self.sync_grace_ms = sync_grace_ms
        self.rebalance_timeout_ms = rebalance_timeout_ms
        self.is_live = is_live


class NaughtyStrategy(NautilusStrategy):
    """Native ``nautilus_trader.trading.Strategy`` executing a compiled ``StrategyPlan``."""

    def __new__(
        cls,
        config: NaughtyStrategyConfig | None = None,
        *args: object,
        **kwargs: object,
    ) -> Self:
        del args, kwargs
        # Upstream NautilusTrader PyO3 stub signature omits config argument on __new__
        return NautilusStrategy.__new__(cls, config)  # ty: ignore[too-many-positional-arguments]

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: StrategyPlan,
    ) -> None:
        super().__init__(config)
        if (
            plan.base_timeframe is None
            or plan.instrument_map is None
            or plan.tradable_symbols is None
        ):
            raise CompilationError("NaughtyStrategy requires a fully bound StrategyPlan.")

        self._cfg = config
        self._spec = strategy_spec
        self._plan = plan
        self._missing_bar: MissingBarPolicy = config.missing_bar
        self._ffill_limit: int | None = config.ffill_limit
        self._rebalance_timeout_ns = config.rebalance_timeout_ms * 1_000_000
        self._portfolio_model: PortfolioModel | None = (
            strategy_spec.weights_spec.model if strategy_spec.weights_spec is not None else None
        )
        self._model_history_window: int = (
            model_history_window(self._portfolio_model) if self._portfolio_model is not None else 0
        )

        self._inst_map: dict[str, InstrumentId] = dict(plan.instrument_map)
        self._tradable_symbols: tuple[str, ...] = plan.tradable_symbols
        self._tradable_inst_ids: tuple[InstrumentId, ...] = tuple(
            self._inst_map[s] for s in self._tradable_symbols
        )
        self._tradable_inst_id_strs: tuple[str, ...] = tuple(
            str(iid) for iid in self._tradable_inst_ids
        )
        self._inst_id_to_tradable_idx: dict[InstrumentId, int] = {
            iid: idx for idx, iid in enumerate(self._tradable_inst_ids)
        }
        self._venues: tuple[Venue, ...] = tuple(
            dict.fromkeys(iid.venue for iid in self._tradable_inst_ids)
        )

        self._tape = _compile_tape(plan)
        self._precomp = PrecomputedTapeState()
        self._aux_series: dict[tuple[int, int], tuple[np.ndarray, dict[int, np.ndarray], int]] = {}
        self._live_aux_by_tf_sym: dict[tuple[int | None, int], dict[int, float]] = {}
        self._bar_type_to_feed: dict[BarType, tuple[int, int]] = {}
        self._feed_to_bar_type: dict[tuple[int, int], BarType] = {}
        self._subscribe_bar_types: list[BarType] = []
        self._pre_hydrated_bar_types: set[BarType] = set()
        self._last_ref_bar_ts: dict[tuple[int, int], int] = {}
        for tf_i, sub in enumerate(self._tape.sub_tapes):
            for sym_i in sub.sym_indices:
                sym = self._tape.all_symbols[sym_i]
                bt = _make_external_bar_type(self._inst_map[sym], sub.timeframe)
                self._bar_type_to_feed[bt] = (tf_i, sym_i)
                self._feed_to_bar_type[(tf_i, sym_i)] = bt
                self._subscribe_bar_types.append(bt)

        tf_ns_tuple = tuple(sub.tf_ns for sub in self._tape.sub_tapes)
        tf_sym_indices = tuple(sub.sym_indices for sub in self._tape.sub_tapes)
        self._barrier = BarrierFSM(
            tf_ns=tf_ns_tuple,
            base_tf_idx=self._tape.base_tf_idx,
            num_symbols=len(self._tape.all_symbols),
            sync_grace_ms=config.sync_grace_ms,
            is_live=bool(config.is_live) if config.is_live is not None else False,
            tf_sym_indices=tf_sym_indices,
        )

        runner_mh = (
            strategy_spec.scale_out_spec.runner_max_hold
            if strategy_spec.scale_out_spec is not None
            else None
        )
        self._lifecycles: tuple[LifecycleFSM, ...] = tuple(
            LifecycleFSM(
                symbol=sym,
                long_rule=strategy_spec.long_rule,
                short_rule=strategy_spec.short_rule,
                max_hold=strategy_spec.max_hold_spec,
                long_max_hold=strategy_spec.long_max_hold_spec,
                short_max_hold=strategy_spec.short_max_hold_spec,
                runner_max_hold=runner_mh,
                session_flatten=strategy_spec.session_flatten_spec,
            )
            for sym in self._tradable_symbols
        )
        self._order_to_tradable_idx: dict[ClientOrderId, int] = {}

        cooldown_pol = (
            strategy_spec.stop_loss_spec.cooldown
            if strategy_spec.stop_loss_spec is not None
            else StopCooldown.NEXT_REBALANCE
        )
        self._rebalancer = RebalancerFSM(
            num_legs=len(self._tradable_symbols),
            cooldown_policy=cooldown_pol,
        )
        self._every_ns: int | None = (
            parse_timeframe_ns(strategy_spec.weights_spec.every)
            if (
                strategy_spec.weights_spec is not None
                and strategy_spec.weights_spec.every is not None
                and strategy_spec.weights_spec.every != plan.base_timeframe
            )
            else None
        )

        self._diagnostics: dict[str, int] = dict.fromkeys(_DIAGNOSTIC_KEYS, 0)
        self._watch_items: tuple[tuple[str, int, bool], ...] = tuple(
            (name, sid, plan.slots[sid].dtype is ExprDType.BOOL)
            for name, sid in plan.watch_slots.items()
        )
        self._watched_cols: dict[str, list[Any]] = (
            {"ts_event": [], "symbol": [], **{name: [] for name, _, _ in self._watch_items}}
            if self._watch_items
            else {}
        )
        self._equity_ts: array[int] = array("q")
        self._equity_vals: array[float] = array("d")
        self._bar_history: dict[str, deque[BarHistoryEntry]] = (
            {sym: deque(maxlen=self._model_history_window) for sym in self._tape.all_symbols}
            if self._model_history_window > 0
            else {}
        )
        self._loaded_from_state = False
        self._loaded_last_flushed_ts = -1
        self._single_feed: bool = (
            len(self._tape.sub_tapes) == 1
            and len(self._tape.sub_tapes[0].sym_indices) == 1
            and self._tape.base_tf_idx == 0
        )
        self._last_model_bar_ts: int = -1
        self._last_model_bars: dict[str, BarSnapshot] = {}
        self._last_model_aux: dict[str, Mapping[str, float]] = {}

        self._valuation = _PortfolioValuation(
            inst_map=self._inst_map,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            venues=self._venues,
        )
        self._mode_a = _ModeAExecutor(
            host=self,
            spec=self._spec,
            plan=self._plan,
            tape=self._tape,
            valuation=self._valuation,
            lifecycles=self._lifecycles,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            tradable_inst_id_strs=self._tradable_inst_id_strs,
            inst_id_to_tradable_idx=self._inst_id_to_tradable_idx,
            order_to_tradable_idx=self._order_to_tradable_idx,
            diagnostics=self._diagnostics,
        )
        self._mode_b = _ModeBExecutor(
            host=self,
            spec=self._spec,
            plan=self._plan,
            tape=self._tape,
            valuation=self._valuation,
            rebalancer=self._rebalancer,
            portfolio_model=self._portfolio_model,
            every_ns=self._every_ns,
            rebalance_timeout_ns=self._rebalance_timeout_ns,
            tradable_symbols=self._tradable_symbols,
            tradable_inst_ids=self._tradable_inst_ids,
            diagnostics=self._diagnostics,
            build_ctx_cb=self.naughty_build_portfolio_context,
            timeout_cb=self._on_rebalance_timeout_alert,
        )

    # --- Public Introspection & Telemetry Hooks ---

    @property
    def naughty_plan(self) -> StrategyPlan:
        """Return the validated ``StrategyPlan`` compiled into this strategy."""
        return self._plan

    @property
    def barrier_fsm(self) -> BarrierFSM:
        """Expose ``BarrierFSM`` for state inspection."""
        return self._barrier

    @property
    def lifecycle_fsms(self) -> tuple[LifecycleFSM, ...]:
        """Expose per-symbol Mode A ``LifecycleFSM`` instances."""
        return self._lifecycles

    @property
    def rebalancer_fsm(self) -> RebalancerFSM:
        """Expose Mode B ``RebalancerFSM`` instance."""
        return self._rebalancer

    @property
    def portfolio_model(self) -> PortfolioModel | None:
        """Expose optional Mode B stateful ``PortfolioModel`` instance."""
        return self._portfolio_model

    @property
    def _has_ticks(self) -> bool:
        return self._valuation.has_ticks

    @_has_ticks.setter
    def _has_ticks(self, value: bool) -> None:
        self._valuation.has_ticks = bool(value)

    @property
    def _mode_b_next_flatten_ns(self) -> int | None:
        return self._mode_b.next_flatten_ns

    @_mode_b_next_flatten_ns.setter
    def _mode_b_next_flatten_ns(self, value: int | None) -> None:
        self._mode_b.next_flatten_ns = value

    def naughty_watched_records(self) -> list[dict[str, Any]]:
        """Return aligned ``.watch(...)`` records collected across base-timeframe flushes."""
        if not self._watched_cols:
            return []
        ts_col = self._watched_cols["ts_event"]
        if not ts_col:
            return []
        sym_col = self._watched_cols["symbol"]
        w_names = [name for name, _, _ in self._watch_items]
        w_cols = [self._watched_cols[name] for name in w_names]
        n = len(ts_col)
        return [
            {
                "ts_event": ts_col[i],
                "symbol": sym_col[i],
                **{w_names[j]: w_cols[j][i] for j in range(len(w_names))},
            }
            for i in range(n)
        ]

    def naughty_watched_columns(self) -> dict[str, list[Any]]:
        """Return columnar ``.watch(...)`` telemetry lists (empty dict if no watched records)."""
        if not self._watched_cols or not self._watched_cols["ts_event"]:
            return {}
        return {k: list(v) for k, v in self._watched_cols.items()}

    def naughty_diagnostics(self) -> dict[str, int]:
        """Return execution diagnostic counters."""
        out = dict(self._diagnostics)
        out["late_bars"] = self._barrier.late_bars
        return out

    def naughty_equity_points(self) -> list[tuple[int, float]]:
        """Return mark-to-market ``(ts_event, equity)`` series recorded on base flushes."""
        return list(zip(self._equity_ts, self._equity_vals, strict=True))

    def naughty_equity_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return mark-to-market ``(ts_event_i64, equity_f64)`` NumPy arrays."""
        if not self._equity_ts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        return (
            np.frombuffer(self._equity_ts, dtype=np.int64).copy(),
            np.frombuffer(self._equity_vals, dtype=np.float64).copy(),
        )

    def naughty_set_expected_bar_counts(self, counts_by_ts: Mapping[int, int] | None) -> None:
        """Hint expected bar counts per timestamp for backtest ``BarrierFSM`` timer elision."""
        self._barrier.set_expected_counts(counts_by_ts)

    def _collect_needed_output_slots(self) -> tuple[set[int], set[int]]:
        """Return ``(float_slots, bool_slots)`` read directly during Mode A/B/watch execution."""
        plan = self._plan
        fslots: set[int] = set()
        bslots: set[int] = set()
        for b_sid in (
            plan.universe_where_slot,
            plan.long_enter_slot,
            plan.long_exit_slot,
            plan.short_enter_slot,
            plan.short_exit_slot,
        ):
            if b_sid is not None:
                bslots.add(b_sid)
        for f_sid in (
            plan.size_slot,
            plan.rank_by_slot,
            plan.stop_loss_slot,
            plan.stop_loss_long_slot,
            plan.stop_loss_short_slot,
            plan.take_profit_slot,
            plan.take_profit_long_slot,
            plan.take_profit_short_slot,
            plan.trailing_stop_slot,
            plan.long_order_price_slot,
            plan.short_order_price_slot,
            plan.weights_slot,
            plan.scale_out_target_slot,
            plan.scale_out_long_target_slot,
            plan.scale_out_short_target_slot,
            plan.scale_out_be_trigger_slot,
            plan.scale_out_long_be_trigger_slot,
            plan.scale_out_short_be_trigger_slot,
            plan.scale_out_runner_target_slot,
            plan.scale_out_long_runner_target_slot,
            plan.scale_out_short_runner_target_slot,
        ):
            if f_sid is not None:
                fslots.add(f_sid)
        for sid in plan.leg_weight_slots.values():
            fslots.add(sid)
        for _, sid, is_bool in self._watch_items:
            if is_bool:
                bslots.add(sid)
            else:
                fslots.add(sid)
        return fslots, bslots

    def naughty_precompute_backtest_tape(
        self,
        quantized_ohlcv_by_sym_tf: Mapping[tuple[str, str], QuantizedOhlcvTuple],
        *,
        cse_cache: dict[Any, Any] | None = None,
    ) -> bool:
        """Causally precompute pure ``CompiledTape`` signals over exact quantized backtest bars."""
        if (
            self._loaded_from_state
            or self._pre_hydrated_bar_types
            or self._cfg.is_live is True
            or not quantized_ohlcv_by_sym_tf
        ):
            return False

        needed_f, needed_b = self._collect_needed_output_slots()
        res = precompute_backtest_tape(
            plan=self._plan,
            tape=self._tape,
            quantized_ohlcv_by_sym_tf=quantized_ohlcv_by_sym_tf,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            is_live=self._barrier.is_live,
            needed_f=needed_f,
            needed_b=needed_b,
            watch_items=self._watch_items,
            watched_cols=self._watched_cols,
            has_portfolio_model=self._portfolio_model is not None,
            cse_cache=cse_cache,
        )
        if res is None:
            return False
        state, incomplete_ts = res
        self._barrier.set_incomplete_ts(incomplete_ts)
        self._precomp = state
        return True

    def naughty_set_has_ticks(self, has_ticks: bool) -> None:
        """Disable bar-close linear unrealized PnL shortcut when intrabar ticks exist."""
        self._valuation.has_ticks = bool(has_ticks)

    def naughty_set_subscribed_bar_types(self, bar_types: Sequence[BarType]) -> None:
        """Restrict live bar subscriptions and ``BarrierFSM`` expected feeds to ``bar_types``."""
        filtered = list(bar_types)
        self._subscribe_bar_types = filtered
        by_tf: list[set[int]] = [set() for _ in self._tape.sub_tapes]
        for bt in filtered:
            feed = self._bar_type_to_feed.get(bt)
            if feed is not None:
                by_tf[feed[0]].add(feed[1])
        self._barrier.set_tf_sym_indices(tuple(tuple(sorted(s)) for s in by_tf))
        self._precomp.fast_barrier_ready = False
        self._single_feed = (
            len(self._tape.sub_tapes) == 1 and len(by_tf[0]) == 1 and self._tape.base_tf_idx == 0
        )

    def naughty_ingest_aux_series(
        self,
        aux_by_sym_tf: Mapping[tuple[str, str], tuple[np.ndarray, Mapping[str, np.ndarray]]],
    ) -> None:
        """Attach pre-indexed backtest auxiliary float64 streams aligned to bar ``ts_event``."""
        if not self._tape.aux_name_to_col:
            return
        tf_to_idx = {sub.timeframe: sub.tf_idx for sub in self._tape.sub_tapes}
        for (sym, tf), (ts_arr, col_map) in aux_by_sym_tf.items():
            sym_i = self._tape.sym_to_idx.get(sym)
            tf_i = tf_to_idx.get(tf)
            if sym_i is None or tf_i is None:
                continue
            mapped: dict[int, np.ndarray] = {}
            for sname, vals in col_map.items():
                col_i = self._tape.aux_name_to_col.get(sname)
                if col_i is not None:
                    mapped[col_i] = np.ascontiguousarray(vals, dtype=np.float64)
            if mapped:
                self._aux_series[(tf_i, sym_i)] = (
                    np.ascontiguousarray(ts_arr, dtype=np.int64),
                    mapped,
                    0,
                )

    def naughty_set_aux(
        self,
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        """Push causal auxiliary stream snapshot for live/paper evaluation."""
        del ts_event
        if not self._tape.aux_name_to_col:
            return
        sym_i = self._tape.sym_to_idx.get(symbol)
        if sym_i is None:
            return
        tf_i: int | None = None
        if timeframe is not None:
            for sub in self._tape.sub_tapes:
                if sub.timeframe == timeframe:
                    tf_i = sub.tf_idx
                    break
            if tf_i is None:
                return
        slot_map = self._live_aux_by_tf_sym.setdefault((tf_i, sym_i), {})
        for sname, raw_v in values.items():
            col_i = self._tape.aux_name_to_col.get(sname)
            if col_i is not None:
                slot_map[col_i] = float(raw_v)

    def naughty_hydrate_warmup_frame(
        self,
        symbol: str,
        df: pl.DataFrame,
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically step historical OHLCV + aux warmup bars through ``CompiledTape``."""
        return hydrate_frames(
            tape=self._tape,
            barrier=self._barrier,
            frames={symbol: df},
            base_timeframe=base_timeframe,
            cross_sectional=False,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            loaded_from_state=self._loaded_from_state,
            loaded_last_flushed_ts=self._loaded_last_flushed_ts,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            last_ref_bar_ts=self._last_ref_bar_ts,
            feed_to_bar_type=self._feed_to_bar_type,
            pre_hydrated_bar_types=self._pre_hydrated_bar_types,
            has_portfolio_model=self._portfolio_model is not None,
            notify_model_cb=self.naughty_notify_portfolio_bar,
        )

    def naughty_hydrate_warmup_frames(
        self,
        frames: Mapping[str, pl.DataFrame],
        *,
        base_timeframe: str,
    ) -> int:
        """Chronologically hydrate multi-symbol OHLCV + aux warmup bars in cross-sectional order."""
        return hydrate_frames(
            tape=self._tape,
            barrier=self._barrier,
            frames=frames,
            base_timeframe=base_timeframe,
            cross_sectional=True,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
            loaded_from_state=self._loaded_from_state,
            loaded_last_flushed_ts=self._loaded_last_flushed_ts,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            last_ref_bar_ts=self._last_ref_bar_ts,
            feed_to_bar_type=self._feed_to_bar_type,
            pre_hydrated_bar_types=self._pre_hydrated_bar_types,
            has_portfolio_model=self._portfolio_model is not None,
            notify_model_cb=self.naughty_notify_portfolio_bar,
        )

    def naughty_update_reference_bar(
        self,
        symbol: str,
        *,
        open: float,  # noqa: A002 - public OHLCV keyword argument
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
        ts_event: int | None = None,
        timeframe: str | None = None,
    ) -> bool:
        """Causally step one closed reference symbol OHLCV bar into matching sub-tape(s)."""
        return update_reference_bar(
            tape=self._tape,
            aux_series=self._aux_series,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            last_ref_bar_ts=self._last_ref_bar_ts,
            symbol=symbol,
            open_px=open,
            high_px=high,
            low_px=low,
            close_px=close,
            volume=volume,
            ts_event=ts_event,
            timeframe=timeframe,
        )

    # --- Narrow Public Runtime Step API (for live/parity consumers) ---

    def naughty_is_tf_coincident(self, tf_idx: int, batch: FlushBatch) -> bool:
        if batch.present_tf_mask >= 0:
            if (batch.present_tf_mask >> tf_idx) & 1:
                return True
        elif any(k[0] == tf_idx for k in batch.bars):
            return True
        tf_ns = self._tape.sub_tapes[tf_idx].tf_ns
        return _is_timeframe_boundary(batch.ts_event, tf_ns) and bool(
            np.any(self._tape.has_init_bar[tf_idx])
        )

    def naughty_step_timeframe(self, tf_idx: int, batch: FlushBatch) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[tf_idx]
        active_tf = tape.step_active[tf_idx]
        prev_c_tf = tape.prev_close[tf_idx]
        init_tf = tape.has_init_bar[tf_idx]
        streak_tf = tape.missing_streak[tf_idx]
        ffilled_tf = tape.bar_is_ffilled[tf_idx]
        stale_tf = tape.stale_expired[tf_idx]
        ohlcv_tf.fill(_NAN)
        active_tf.fill(False)
        ffilled_tf.fill(False)
        stale_tf.fill(False)
        ts_ev = batch.ts_event
        tape.ts_box[0] = ts_ev

        bars = batch.bars
        is_skip = self._missing_bar == "skip"
        ffill_lim = self._ffill_limit
        has_aux = bool(tape.aux_name_to_col)

        for sym_i in tape.sub_tapes[tf_idx].sym_indices:
            bar_vals = bars.get((tf_idx, sym_i))
            if bar_vals is not None:
                streak_tf[sym_i] = 0
                o_v, h_v, l_v, c_v, vol_v = bar_vals
                ohlcv_tf[sym_i, 0] = o_v
                ohlcv_tf[sym_i, 1] = h_v
                ohlcv_tf[sym_i, 2] = l_v
                ohlcv_tf[sym_i, 3] = c_v
                ohlcv_tf[sym_i, 4] = vol_v
                if _isfinite(c_v):
                    prev_c_tf[sym_i] = c_v
                    init_tf[sym_i] = True
                active_tf[sym_i] = True
                if has_aux:
                    populate_aux_for_step(
                        tape=tape,
                        aux_series=self._aux_series,
                        live_aux_by_tf_sym=self._live_aux_by_tf_sym,
                        tf_idx=tf_idx,
                        sym_i=sym_i,
                        ts_event=ts_ev,
                        ohlcv_tf=ohlcv_tf,
                    )
            elif init_tf[sym_i]:
                next_streak = int(streak_tf[sym_i]) + 1
                streak_tf[sym_i] = next_streak
                if is_skip:
                    continue
                if ffill_lim is not None and next_streak > ffill_lim:
                    stale_tf[sym_i] = True
                    continue
                c_prev = float(prev_c_tf[sym_i])
                ohlcv_tf[sym_i, 0] = c_prev
                ohlcv_tf[sym_i, 1] = c_prev
                ohlcv_tf[sym_i, 2] = c_prev
                ohlcv_tf[sym_i, 3] = c_prev
                ohlcv_tf[sym_i, 4] = 0.0
                active_tf[sym_i] = True
                ffilled_tf[sym_i] = True
                if has_aux:
                    populate_aux_for_step(
                        tape=tape,
                        aux_series=self._aux_series,
                        live_aux_by_tf_sym=self._live_aux_by_tf_sym,
                        tf_idx=tf_idx,
                        sym_i=sym_i,
                        ts_event=ts_ev,
                        ohlcv_tf=ohlcv_tf,
                    )
            else:
                streak_tf[sym_i] = 0

        tape.sub_tapes[tf_idx].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)

    def naughty_notify_portfolio_bar(self, ts_event: int) -> None:
        model = self._portfolio_model
        if model is None:
            return
        has_hist = self._model_history_window > 0
        bar_history = self._bar_history
        bars_snap: dict[str, BarSnapshot] = {}
        aux_snap: dict[str, Mapping[str, float]] = {}

        precomp = self._precomp
        if precomp.active and precomp.row >= 0 and precomp.model_base_cols:
            row = precomp.row
            aux_has_any = precomp.model_aux_has_any
            row_has_aux = bool(aux_has_any[row]) if aux_has_any else False
            for col in precomp.model_base_cols:
                if not col.active_col[row]:
                    continue
                snap = BarSnapshot(
                    open=col.open_col[row],
                    high=col.high_col[row],
                    low=col.low_col[row],
                    close=col.close_col[row],
                    volume=col.vol_col[row],
                    is_ffilled=col.ffilled_col[row],
                )
                if row_has_aux:
                    sym_aux: dict[str, float] = {}
                    for sname, col_l in col.aux_pairs:
                        val = col_l[row]
                        if _isfinite(val):
                            sym_aux[sname] = val
                    aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                else:
                    aux_proxy = _EMPTY_FLOAT_MAP
                bars_snap[col.symbol] = snap
                aux_snap[col.symbol] = aux_proxy
                if has_hist:
                    bar_history[col.symbol].append(
                        BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy)
                    )
            self._last_model_bar_ts = ts_event
            self._last_model_bars = bars_snap
            self._last_model_aux = aux_snap
            model.on_bar(ts_event, MappingProxyType(bars_snap), MappingProxyType(aux_snap))
            return

        tape = self._tape
        base_idx = tape.base_tf_idx
        if precomp.active and precomp.row >= 0:
            assert precomp.ohlcv_base is not None
            assert precomp.active_base is not None
            assert precomp.ffilled_base is not None
            row = precomp.row
            ohlcv_base = precomp.ohlcv_base[row]
            active_base = precomp.active_base[row]
            ffilled_base = precomp.ffilled_base[row]
        else:
            ohlcv_base = tape.ohlcv[base_idx]
            active_base = tape.step_active[base_idx]
            ffilled_base = tape.bar_is_ffilled[base_idx]

        has_aux = bool(tape.aux_name_to_col)
        all_syms = tape.all_symbols
        for sym_i in tape.sub_tapes[base_idx].sym_indices:
            if not active_base[sym_i]:
                continue
            sym = all_syms[sym_i]
            snap = _bar_snapshot_from_row(ohlcv_base, sym_i, is_ffilled=bool(ffilled_base[sym_i]))
            if has_aux:
                sym_aux = extract_sym_aux(tape, ohlcv_base, sym_i)
                aux_proxy = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
            else:
                aux_proxy = _EMPTY_FLOAT_MAP
            bars_snap[sym] = snap
            aux_snap[sym] = aux_proxy
            if has_hist:
                bar_history[sym].append(BarHistoryEntry(ts_event=ts_event, bar=snap, aux=aux_proxy))
        self._last_model_bar_ts = ts_event
        self._last_model_bars = bars_snap
        self._last_model_aux = aux_snap
        model.on_bar(ts_event, MappingProxyType(bars_snap), MappingProxyType(aux_snap))

    def naughty_build_portfolio_context(
        self,
        ts_event: int,
        *,
        equity: float,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        return self._valuation.build_portfolio_context(
            ts_event,
            tape=self._tape,
            precomp=self._precomp,
            equity=equity,
            last_model_bar_ts=self._last_model_bar_ts,
            last_model_bars=self._last_model_bars,
            last_model_aux=self._last_model_aux,
            bar_history=self._bar_history,
            model_history_window=self._model_history_window,
            signed_qtys=signed_qtys,
            actual_weights=actual_weights,
        )

    def naughty_finalize_base_step(self, ts_event: int, *, allow_orders: bool) -> None:
        precomp = self._precomp
        val = self._valuation
        # Ultra-fast flat no-signal path for precomputed single-asset Mode A
        if (
            allow_orders
            and precomp.active
            and self._plan.mode is StrategyMode.MODE_A
            and len(self._lifecycles) == 1
            and val.flat_cash_valid
            and not val.open_inst_ids
            and self._lifecycles[0].ctx.state is LifecycleState.FLAT_READY
        ):
            row = precomp.row
            if row >= 0:
                if self._watch_items:
                    cols = self._watched_cols
                    cols["ts_event"].append(ts_event)
                    cols["symbol"].append(self._tradable_symbols[0])
                    for dst_col, src_cols in precomp.watch_cols:
                        dst_col.append(src_cols[0][row])
                sa_long_en = precomp.sa_long_en
                sa_short_en = precomp.sa_short_en
                sa_uni = precomp.sa_uni
                if (
                    not precomp.sa_active[row]
                    or (sa_uni is not None and not sa_uni[row])
                    or (
                        (sa_long_en is None or not sa_long_en[row])
                        and (sa_short_en is None or not sa_short_en[row])
                    )
                ):
                    self._equity_ts.append(ts_event)
                    self._equity_vals.append(val.flat_cash_total)
                    return
                self._mode_a.evaluate(ts_event, precomp=precomp, is_live=self._barrier.is_live)
                eq = (
                    val.step_equity_val
                    if val.step_equity_ts == ts_event
                    else val.compute_portfolio_equity(
                        portfolio=self.portfolio,
                        cache=self.cache,
                        tape=self._tape,
                        precomp=precomp,
                        is_live=self._barrier.is_live,
                        cache_ts_event=ts_event,
                        exact_unrealized=False,
                    )
                )
                self._equity_ts.append(ts_event)
                self._equity_vals.append(eq)
                return

        if self._portfolio_model is not None:
            self.naughty_notify_portfolio_bar(ts_event)

        if self._watch_items:
            self._record_watched(ts_event)

        if allow_orders:
            if self._plan.mode is StrategyMode.MODE_A:
                self._mode_a.evaluate(ts_event, precomp=precomp, is_live=self._barrier.is_live)
            else:
                self._mode_b.evaluate(ts_event, precomp=precomp, is_live=self._barrier.is_live)

        eq = (
            val.step_equity_val
            if val.step_equity_ts == ts_event
            else val.compute_portfolio_equity(
                portfolio=self.portfolio,
                cache=self.cache,
                tape=self._tape,
                precomp=precomp,
                is_live=self._barrier.is_live,
                cache_ts_event=ts_event,
                exact_unrealized=False,
            )
        )
        self._equity_ts.append(ts_event)
        self._equity_vals.append(eq)

    def naughty_process_flush_batch(self, batch: FlushBatch, *, allow_orders: bool) -> None:
        for htf_idx in self._tape.htf_indices_desc:
            if self.naughty_is_tf_coincident(htf_idx, batch):
                self.naughty_step_timeframe(htf_idx, batch)

        base_idx = self._tape.base_tf_idx
        if not self.naughty_is_tf_coincident(base_idx, batch):
            return
        self.naughty_step_timeframe(base_idx, batch)
        self.naughty_finalize_base_step(batch.ts_event, allow_orders=allow_orders)

    # --- Backward-Compatible Private Delegators (for existing live.py & tests) ---

    def _is_tf_coincident(self, tf_idx: int, batch: FlushBatch) -> bool:
        return self.naughty_is_tf_coincident(tf_idx, batch)

    def _step_timeframe_sub_tape(self, tf_idx: int, batch: FlushBatch) -> None:
        self.naughty_step_timeframe(tf_idx, batch)

    def _notify_portfolio_model_bar(self, ts_event: int) -> None:
        self.naughty_notify_portfolio_bar(ts_event)

    def _build_portfolio_context(
        self,
        ts_event: int,
        *,
        equity: float,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        return self.naughty_build_portfolio_context(
            ts_event, equity=equity, signed_qtys=signed_qtys, actual_weights=actual_weights
        )

    def _finalize_base_step(self, ts_event: int, *, allow_orders: bool) -> None:
        self.naughty_finalize_base_step(ts_event, allow_orders=allow_orders)

    def _process_flush_batch(self, batch: FlushBatch, *, allow_orders: bool) -> None:
        self.naughty_process_flush_batch(batch, allow_orders=allow_orders)

    def _classify_bar_freshness(
        self, *, has_bar: bool, has_init: bool, prev_streak: int
    ) -> tuple[BarFreshness, int]:
        return classify_bar_freshness(
            has_bar=has_bar,
            has_init=has_init,
            prev_streak=prev_streak,
            missing_bar=self._missing_bar,
            ffill_limit=self._ffill_limit,
        )

    def _check_mode_a_dynamic_targets_and_scale_out(self, idx: int, ts_event: int) -> None:
        self._mode_a.check_dynamic_targets_and_scale_out(
            idx, ts_event, precomp=self._precomp, is_live=self._barrier.is_live
        )

    # --- Nautilus Lifecycle & Data Hooks ---

    def on_data(self, data: Any) -> None:
        """Consume causal ``AuxStreamUpdate`` messages published over Nautilus MessageBus."""
        if isinstance(data, AuxStreamUpdate):
            self.naughty_set_aux(
                data.symbol,
                data.values,
                timeframe=data.timeframe,
                ts_event=data.ts_event,
            )

    def _detect_live_clock(self) -> bool:
        if self._cfg.is_live is not None:
            return self._cfg.is_live
        clock_cls_name = type(self.clock).__name__
        if clock_cls_name == "LiveClock":
            return True
        if clock_cls_name == "TestClock":
            return False
        try:
            self.clock.set_time(int(self.clock.timestamp_ns()))
        except ValueError:
            return True
        return False

    def _reconcile_open_state(self) -> None:
        reconcile_open_state(
            mode=self._plan.mode,
            tradable_inst_ids=self._tradable_inst_ids,
            lifecycles=self._lifecycles,
            order_to_tradable_idx=self._order_to_tradable_idx,
            rebalancer=self._rebalancer,
            loaded_from_state=self._loaded_from_state,
            cache=self.cache,
            portfolio=self.portfolio,
            clock=self.clock,
            strategy_id=self.strategy_id,
        )

    def on_start(self) -> None:
        is_live = self._detect_live_clock()
        self._barrier.set_live_mode(is_live)
        if is_live:
            self._precomp.disable()
        try:
            self._valuation.init_runtime_caches(
                cache=self.cache,
                portfolio=self.portfolio,
                strategy_id=self.strategy_id,
                is_live=is_live,
            )
        except RuntimeError:
            # Strategy invoked outside a registered Trader (e.g. direct on_start unit tests)
            self._valuation.venue_meta_list = None
        self._reconcile_open_state()
        for bt in self._subscribe_bar_types:
            if is_live and bt not in self._pre_hydrated_bar_types:
                self.request_bars(bt)
            self.subscribe_bars(bt)

    def on_historical_bars(self, bars: Sequence[Bar]) -> None:
        ingest_historical_warmup_bars(
            bars=bars,
            tape=self._tape,
            bar_type_to_feed=self._bar_type_to_feed,
            pre_hydrated_bar_types=self._pre_hydrated_bar_types,
            last_ref_bar_ts=self._last_ref_bar_ts,
            aux_series=self._aux_series,
            live_aux_by_tf_sym=self._live_aux_by_tf_sym,
            loaded_from_state=self._loaded_from_state,
            loaded_last_flushed_ts=self._loaded_last_flushed_ts,
            portfolio_model=self._portfolio_model,
            bar_history=self._bar_history,
            model_history_window=self._model_history_window,
        )

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar):
            self.on_historical_bars((data,))

    def on_stop(self) -> None:
        precomp = self._precomp
        if precomp.fast_barrier_ready and precomp.cur_count > 0:
            cur_ts = precomp.cur_ts
            precomp.cur_count = 0
            precomp.cur_ts = -1
            self._barrier.ctx.last_flushed_ts_event = cur_ts
            self._barrier.ctx.phase = BarrierPhase.FLUSHED
            self._process_precomputed_step(cur_ts, allow_orders=False)
        pending = self._barrier.flush_pending(self.clock)
        if pending is not None:
            if precomp.active:
                self._process_precomputed_step(pending.ts_event, allow_orders=False)
            else:
                self.naughty_process_flush_batch(pending, allow_orders=False)
        sync_precomp_final_state_to_tape(precomp, self._tape)
        self._mode_b.cancel_rebalance_timeout_timer()

    def on_reset(self) -> None:
        self._tape.reset()
        self._barrier.reset()
        for lfsm in self._lifecycles:
            lfsm.ctx = LifecycleContext()
        self._order_to_tradable_idx.clear()
        self._rebalancer.reset()
        for k in _DIAGNOSTIC_KEYS:
            self._diagnostics[k] = 0
        for col in self._watched_cols.values():
            col.clear()
        self._equity_ts = array("q")
        self._equity_vals = array("d")
        self._live_aux_by_tf_sym.clear()
        self._pre_hydrated_bar_types.clear()
        self._last_ref_bar_ts.clear()
        for key, (ts_arr, col_map, _) in list(self._aux_series.items()):
            self._aux_series[key] = (ts_arr, col_map, 0)
        for hist in self._bar_history.values():
            hist.clear()
        if self._portfolio_model is not None:
            self._portfolio_model.reset()
        self._mode_b.next_flatten_ns = None
        self._loaded_from_state = False
        self._loaded_last_flushed_ts = -1
        self._valuation.reset()
        self._last_model_bar_ts = -1
        self._last_model_bars = {}
        self._last_model_aux = {}
        self._precomp.reset_cursors()

    def on_save(self) -> dict[str, bytes]:
        return save_strategy_state(
            strategy_name=self._plan.strategy_name,
            tape=self._tape,
            precomp=self._precomp,
            barrier=self._barrier,
            tradable_symbols=self._tradable_symbols,
            lifecycles=self._lifecycles,
            rebalancer=self._rebalancer,
            mode_b_next_flatten_ns=self._mode_b.next_flatten_ns,
            diagnostics=self.naughty_diagnostics(),
            portfolio_model=self._portfolio_model,
        )

    def on_load(self, state: dict[str, bytes]) -> None:
        loaded_ok, last_ts, mb_flat_ns = load_strategy_state(
            state,
            tape=self._tape,
            barrier=self._barrier,
            tradable_symbols=self._tradable_symbols,
            lifecycles=self._lifecycles,
            order_to_tradable_idx=self._order_to_tradable_idx,
            rebalancer=self._rebalancer,
            diagnostics=self._diagnostics,
            portfolio_model=self._portfolio_model,
        )
        if not loaded_ok:
            return
        self._loaded_last_flushed_ts = last_ts
        self._mode_b.next_flatten_ns = mb_flat_ns
        self._precomp.disable()
        self._valuation.invalidate_flat_cash()
        self._loaded_from_state = True

    # --- Bar Ingestion & Barrier Dispatch ---

    def _process_precomputed_step(self, ts_event: int, *, allow_orders: bool) -> None:
        if self._precomp.advance_row(ts_event) is None:
            return
        self.naughty_finalize_base_step(ts_event, allow_orders=allow_orders)

    def on_bar(self, bar: Bar) -> None:
        precomp = self._precomp
        if precomp.fast_barrier_ready:
            if bar.bar_type not in self._bar_type_to_feed:
                return
            ts_event = int(bar.ts_event)
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                if ts_event == precomp.cur_ts:
                    cnt = precomp.cur_count + 1
                    if cnt < precomp.cur_expected:
                        precomp.cur_count = cnt
                        return
                    precomp.cur_count = 0
                    precomp.cur_ts = -1
                    bctx.last_flushed_ts_event = ts_event
                    bctx.phase = BarrierPhase.FLUSHED
                    self._process_precomputed_step(ts_event, allow_orders=True)
                    return

                # Flush any partially collected earlier timestamp before advancing or falling back
                if precomp.cur_count > 0:
                    if ts_event < precomp.cur_ts:
                        self._barrier.late_bars += 1
                        return
                    prev_ts = precomp.cur_ts
                    precomp.cur_count = 0
                    precomp.cur_ts = -1
                    bctx.last_flushed_ts_event = prev_ts
                    bctx.phase = BarrierPhase.FLUSHED
                    self._process_precomputed_step(prev_ts, allow_orders=True)

                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                fc = precomp.flush_cursor
                all_ts = precomp.all_ts
                if fc < len(all_ts) and all_ts[fc] == ts_event:
                    exp = precomp.expected_counts[fc]
                    precomp.flush_cursor = fc + 1
                    if exp == 1:
                        bctx.last_flushed_ts_event = ts_event
                        bctx.phase = BarrierPhase.FLUSHED
                        self._process_precomputed_step(ts_event, allow_orders=True)
                        return
                    precomp.cur_ts = ts_event
                    precomp.cur_expected = exp
                    precomp.cur_count = 1
                    return
                precomp.fast_barrier_ready = False

        feed = self._bar_type_to_feed.get(bar.bar_type)
        if feed is None:
            return
        ts_event = int(bar.ts_event)

        if self._single_feed:
            bctx = self._barrier.ctx
            if bctx.phase is not BarrierPhase.COLLECTING:
                if ts_event <= bctx.last_flushed_ts_event:
                    self._barrier.late_bars += 1
                    return
                bctx.last_flushed_ts_event = ts_event
                bctx.phase = BarrierPhase.FLUSHED
                if precomp.active:
                    self._process_precomputed_step(ts_event, allow_orders=True)
                    return
                self._step_single_feed_streaming(
                    ts_event,
                    float(bar.open.as_double()),
                    float(bar.high.as_double()),
                    float(bar.low.as_double()),
                    float(bar.close.as_double()),
                    float(bar.volume.as_double()),
                    allow_orders=True,
                )
                return

        tf_idx, sym_idx = feed
        ohlcv = (
            (_NAN, _NAN, _NAN, _NAN, _NAN)
            if precomp.active
            else (
                float(bar.open.as_double()),
                float(bar.high.as_double()),
                float(bar.low.as_double()),
                float(bar.close.as_double()),
                float(bar.volume.as_double()),
            )
        )
        batches = self._barrier.on_bar(
            tf_idx=tf_idx,
            sym_idx=sym_idx,
            ts_event=ts_event,
            ohlcv=ohlcv,
            now_ns=int(self.clock.timestamp_ns()),
            clock=self.clock,
            alert_cb=self._on_flush_alert,
        )
        if precomp.active:
            for batch in batches:
                self._process_precomputed_step(batch.ts_event, allow_orders=True)
        else:
            for batch in batches:
                self.naughty_process_flush_batch(batch, allow_orders=True)

    def _step_single_feed_streaming(
        self,
        ts_event: int,
        o_v: float,
        h_v: float,
        l_v: float,
        c_v: float,
        vol_v: float,
        *,
        allow_orders: bool,
    ) -> None:
        tape = self._tape
        ohlcv_tf = tape.ohlcv[0]
        active_tf = tape.step_active[0]
        ohlcv_tf[0, 0] = o_v
        ohlcv_tf[0, 1] = h_v
        ohlcv_tf[0, 2] = l_v
        ohlcv_tf[0, 3] = c_v
        ohlcv_tf[0, 4] = vol_v
        if ohlcv_tf.shape[1] > 5:
            ohlcv_tf[0, 5:] = _NAN
            populate_aux_for_step(
                tape=tape,
                aux_series=self._aux_series,
                live_aux_by_tf_sym=self._live_aux_by_tf_sym,
                tf_idx=0,
                sym_i=0,
                ts_event=ts_event,
                ohlcv_tf=ohlcv_tf,
            )
        if _isfinite(c_v):
            tape.prev_close[0, 0] = c_v
            tape.has_init_bar[0, 0] = True
        tape.missing_streak[0, 0] = 0
        tape.bar_is_ffilled[0, 0] = False
        tape.stale_expired[0, 0] = False
        active_tf[0] = True
        tape.ts_box[0] = ts_event
        tape.sub_tapes[0].step(tape.fbuf, tape.bbuf, ohlcv_tf, active_tf)
        self.naughty_finalize_base_step(ts_event, allow_orders=allow_orders)

    def _on_flush_alert(self, event: TimeEvent) -> None:
        batch = self._barrier.on_alert(str(event.name), self.clock)
        if batch is not None:
            if self._precomp.active:
                self._process_precomputed_step(batch.ts_event, allow_orders=True)
            else:
                self.naughty_process_flush_batch(batch, allow_orders=True)

    def _on_rebalance_timeout_alert(self, event: TimeEvent) -> None:
        self._mode_b.on_rebalance_timeout_alert(
            event, precomp=self._precomp, is_live=self._barrier.is_live
        )

    def _record_watched(self, ts_event: int) -> None:
        watch_items = self._watch_items
        if not watch_items:
            return
        cols = self._watched_cols
        ts_col = cols["ts_event"]
        sym_col = cols["symbol"]
        precomp = self._precomp
        if precomp.active and precomp.row >= 0:
            row = precomp.row
            w_cols = precomp.watch_cols
            for sym_i, sym in enumerate(self._tradable_symbols):
                ts_col.append(ts_event)
                sym_col.append(sym)
                for dst_col, src_cols in w_cols:
                    dst_col.append(src_cols[sym_i][row])
            return

        is_live_pub = self._barrier.is_live and self.is_running()
        fbuf = self._tape.fbuf
        bbuf = self._tape.bbuf
        for sym_i, sym in enumerate(self._tradable_symbols):
            ts_col.append(ts_event)
            sym_col.append(sym)
            if is_live_pub:
                rec: dict[str, Any] = {"ts_event": ts_event, "symbol": sym}
                for w_name, sid, is_bool in watch_items:
                    val = bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                    cols[w_name].append(val)
                    rec[w_name] = val
                self.publish_message(f"naughty.watch.{self._plan.strategy_name}", rec)
            else:
                for w_name, sid, is_bool in watch_items:
                    cols[w_name].append(
                        bool(bbuf[sid, sym_i]) if is_bool else float(fbuf[sid, sym_i])
                    )

    # --- Nautilus Order & Position Event Callbacks ---

    def on_order_filled(self, event: OrderFilled) -> None:
        self._valuation.mark_order_filled()
        match self._plan.mode:
            case StrategyMode.MODE_A:
                self._mode_a.on_order_filled(event, precomp=self._precomp)
            case StrategyMode.MODE_B:
                cid = event.client_order_id
                if self._mode_a.is_order_fully_filled(cid) and self._rebalancer.on_order_terminal(
                    cid
                ):
                    self._mode_b.cancel_rebalance_timeout_timer()
                    self._mode_b.execute_phase2_increases(
                        precomp=self._precomp, is_live=self._barrier.is_live
                    )

    def _handle_terminal_nonfill_order(self, cid: ClientOrderId, inst_id: InstrumentId) -> None:
        match self._plan.mode:
            case StrategyMode.MODE_A:
                self._mode_a.handle_terminal_nonfill(
                    cid, inst_id, precomp=self._precomp, is_live=self._barrier.is_live
                )
            case StrategyMode.MODE_B:
                if self._rebalancer.on_order_terminal(cid):
                    self._mode_b.cancel_rebalance_timeout_timer()
                    self._mode_b.execute_phase2_increases(
                        precomp=self._precomp, is_live=self._barrier.is_live
                    )

    def on_order_accepted(self, event: OrderAccepted) -> None:
        if self._plan.mode is StrategyMode.MODE_A:
            self._mode_a.on_order_accepted(event, precomp=self._precomp)

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_denied(self, event: OrderDenied) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_order_expired(self, event: OrderExpired) -> None:
        self._handle_terminal_nonfill_order(event.client_order_id, event.instrument_id)

    def on_position_opened(self, event: PositionOpened) -> None:
        idx = self._valuation.on_position_opened(event, self._inst_id_to_tradable_idx)
        if (
            idx is not None
            and self._plan.mode is StrategyMode.MODE_B
            and not _isfinite(self._rebalancer.ctx.legs[idx].rebalance_px)
        ):
            self._rebalancer.ctx.legs[idx].rebalance_px = float(event.avg_px_open)

    def on_position_changed(self, event: PositionChanged) -> None:
        idx = self._valuation.on_position_changed(event, self._inst_id_to_tradable_idx)
        if self._plan.mode is StrategyMode.MODE_A and idx is not None:
            self._lifecycles[idx].ctx.avg_entry_px = float(event.avg_px_open)

    def on_position_closed(self, event: PositionClosed) -> None:
        idx, is_flat = self._valuation.on_position_closed(
            event, portfolio=self.portfolio, inst_id_to_idx=self._inst_id_to_tradable_idx
        )
        if self._plan.mode is not StrategyMode.MODE_A or idx is None or not is_flat:
            return
        self._mode_a.cancel_lifecycle_orders(self._lifecycles[idx].ctx)
        self._mode_a.handle_position_flat(
            idx, int(event.ts_event), self._precomp, self._barrier.is_live
        )


def compile_strategy(
    strategy: Strategy,
    *,
    instruments: InstrumentsInput,
    timeframe: str,
    missing_bar: MissingBarPolicy = "ffill",
    ffill_limit: int | None = None,
    sync_grace_ms: int = 250,
    rebalance_timeout_ms: int = 5_000,
    strategy_id: str | None = None,
    is_live: bool | None = None,
    reference_only: Sequence[str] = (),
    _plan: StrategyPlan | None = None,
) -> NaughtyStrategy:
    """Compile an immutable ``Strategy`` into a native ``NaughtyStrategy``."""
    if not isinstance(strategy, Strategy):
        raise InvalidExprError(
            f"compile_strategy() expects a Strategy instance, got {type(strategy).__name__!r}."
        )
    if missing_bar not in ("ffill", "skip"):
        raise InvalidExprError(f"missing_bar must be 'ffill' or 'skip', got {missing_bar!r}.")
    _require_nonneg_int(ffill_limit, "ffill_limit", allow_none=True)
    _require_nonneg_int(sync_grace_ms, "sync_grace_ms")
    _require_nonneg_int(rebalance_timeout_ms, "rebalance_timeout_ms")
    if is_live is not None and not isinstance(is_live, bool):
        raise InvalidExprError(f"is_live must be bool | None, got {is_live!r}.")

    plan = (
        _plan
        if _plan is not None
        else strategy.inspect(
            timeframe=timeframe,
            instruments=instruments,
            reference_only=reference_only,
        )
    )
    oms_type = OmsType.NETTING
    resolved_sid: StrategyId | None = None
    if strategy_id is not None:
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise InvalidExprError(f"strategy_id must be a non-empty string, got {strategy_id!r}.")
        sid_str = strategy_id if "-" in strategy_id else f"{strategy_id}-001"
        resolved_sid = StrategyId(sid_str)

    cfg = NaughtyStrategyConfig(
        timeframe=timeframe,
        missing_bar=missing_bar,
        ffill_limit=ffill_limit,
        sync_grace_ms=sync_grace_ms,
        rebalance_timeout_ms=rebalance_timeout_ms,
        is_live=is_live,
        strategy_id=resolved_sid,
        oms_type=oms_type,
        manage_contingent_orders=False,
        manage_gtd_expiry=False,
    )
    return NaughtyStrategy(config=cfg, strategy_spec=strategy, plan=plan)
