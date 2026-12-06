"""Portfolio mark-to-market valuation, runtime instrument/venue caches, and context building."""

from __future__ import annotations

from math import isfinite as _isfinite
from math import nan as _NAN
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from nautilus_trader.model import (
    Currency,
    InstrumentId,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    PriceType,
    StrategyId,
    Venue,
)

from naughty.compiler._primitives import (
    _EMPTY_FLOAT_MAP,
    _EMPTY_HISTORY_MAP,
    _QTY_EPS,
    _bar_snapshot_from_row,
    _build_inst_meta,
    _InstMeta,
    _unit_notional,
    _VenueEquityMeta,
)
from naughty.portfolio import BarHistoryEntry, BarSnapshot, PortfolioContext

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Mapping

    import numpy as np

    from naughty.compiler.precompute import PrecomputedTapeState
    from naughty.compiler.tape import CompiledTape


class _PortfolioValuation:
    """Manages cached instrument/venue metadata, open-position tracking, and MTM equity."""

    __slots__ = (
        "_inst_map",
        "_tradable_inst_ids",
        "_tradable_symbols",
        "_venues",
        "flat_bar_streak",
        "flat_cash_total",
        "flat_cash_valid",
        "has_ticks",
        "inst_meta_by_idx",
        "open_inst_ids",
        "open_pos_state",
        "open_pos_state_dirty",
        "open_pos_state_valid",
        "step_equity_ts",
        "step_equity_val",
        "venue_meta_list",
    )

    def __init__(
        self,
        *,
        inst_map: dict[str, InstrumentId],
        tradable_symbols: tuple[str, ...],
        tradable_inst_ids: tuple[InstrumentId, ...],
        venues: tuple[Venue, ...],
    ) -> None:
        self._inst_map = inst_map
        self._tradable_symbols = tradable_symbols
        self._tradable_inst_ids = tradable_inst_ids
        self._venues = venues
        self.inst_meta_by_idx: list[_InstMeta | None] = [None] * len(tradable_symbols)
        self.venue_meta_list: list[_VenueEquityMeta] | None = None
        self.open_inst_ids: set[InstrumentId] = set()
        self.open_pos_state: dict[int, tuple[float, float]] = {}
        self.open_pos_state_valid: bool = True
        self.open_pos_state_dirty: bool = False
        self.has_ticks: bool = False
        self.flat_bar_streak: int = 0
        self.flat_cash_valid: bool = False
        self.flat_cash_total: float = 0.0
        self.step_equity_ts: int = -1
        self.step_equity_val: float = _NAN

    def reset(self) -> None:
        for i in range(len(self.inst_meta_by_idx)):
            self.inst_meta_by_idx[i] = None
        self.venue_meta_list = None
        self.open_inst_ids.clear()
        self.open_pos_state.clear()
        self.open_pos_state_valid = True
        self.open_pos_state_dirty = False
        self.flat_bar_streak = 0
        self.flat_cash_valid = False
        self.flat_cash_total = 0.0
        self.step_equity_ts = -1
        self.step_equity_val = _NAN

    def invalidate_step_equity(self) -> None:
        self.step_equity_ts = -1

    def invalidate_flat_cash(self) -> None:
        self.flat_bar_streak = 0
        self.flat_cash_valid = False

    def mark_order_filled(self) -> None:
        self.step_equity_ts = -1
        self.flat_bar_streak = 0
        self.flat_cash_valid = False
        self.open_pos_state_dirty = True

    def can_use_pos_state(self) -> bool:
        return (
            self.venue_meta_list is not None
            and self.open_pos_state_valid
            and not self.open_pos_state_dirty
            and len(self.open_pos_state) == len(self.open_inst_ids)
        )

    def init_runtime_caches(
        self,
        *,
        cache: Any,
        portfolio: Any,
        strategy_id: StrategyId,
        is_live: bool,
    ) -> None:
        """Populate cached immutable instrument & venue equity metadata."""
        try:
            for idx, iid in enumerate(self._tradable_inst_ids):
                inst = cache.instrument(iid)
                self.inst_meta_by_idx[idx] = _build_inst_meta(inst) if inst is not None else None
            venue_metas: list[_VenueEquityMeta] = []
            for venue in self._venues:
                account = portfolio.account(venue)
                if account is None:
                    continue
                quote_ccy = self.quote_currency_for_venue(venue, account, cache)
                is_cash = bool(account.is_cash_account())
                fast_lin = (not is_cash) and (not is_live) and (not self.has_ticks)
                if fast_lin:
                    for idx, iid in enumerate(self._tradable_inst_ids):
                        if iid.venue != venue:
                            continue
                        meta = self.inst_meta_by_idx[idx]
                        if meta is None or meta.is_inverse:
                            fast_lin = False
                            break
                        settle_ccy = getattr(meta.inst, "settlement_currency", quote_ccy)
                        if settle_ccy is not None and settle_ccy != quote_ccy:
                            fast_lin = False
                            break
                venue_metas.append(
                    _VenueEquityMeta(
                        venue=venue,
                        quote_ccy=quote_ccy,
                        quote_prec=int(quote_ccy.precision),
                        is_cash_account=is_cash,
                        fast_linear_unreal=fast_lin,
                    )
                )
            self.venue_meta_list = venue_metas if len(venue_metas) == len(self._venues) else None
            self.open_inst_ids.clear()
            self.open_pos_state.clear()
            self.open_pos_state_valid = True
            self.open_pos_state_dirty = False
            self.flat_bar_streak = 0
            self.flat_cash_valid = False
            for idx, iid in enumerate(self._tradable_inst_ids):
                net_q = float(portfolio.net_position(iid))
                if abs(net_q) > _QTY_EPS:
                    self.open_inst_ids.add(iid)
                    open_pos = cache.positions_open(instrument_id=iid, strategy_id=strategy_id)
                    if len(open_pos) == 1:
                        self.open_pos_state[idx] = (
                            float(open_pos[0].signed_qty),
                            float(open_pos[0].avg_px_open),
                        )
                    else:
                        self.open_pos_state_valid = False
        except RuntimeError:
            # Strategy invoked outside a registered Trader (e.g. direct on_start unit tests)
            self.venue_meta_list = None
            return

    def get_inst_meta(self, idx: int, cache: Any) -> _InstMeta | None:
        meta = self.inst_meta_by_idx[idx]
        if meta is not None:
            return meta
        inst = cache.instrument(self._tradable_inst_ids[idx])
        if inst is None:
            return None
        meta = _build_inst_meta(inst)
        self.inst_meta_by_idx[idx] = meta
        return meta

    def latest_mark_price(
        self,
        sym_idx: int,
        *,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
        cache: Any,
    ) -> float:
        if precomp.active and precomp.row >= 0:
            row = precomp.row
            px = precomp.close_lists[sym_idx][row]
            if _isfinite(px) and px > 0.0:
                return px
            if precomp.prev_close_base is not None:
                prev = float(precomp.prev_close_base[row, sym_idx])
                if _isfinite(prev) and prev > 0.0:
                    return prev
        else:
            base_idx = tape.base_tf_idx
            px = float(tape.ohlcv[base_idx, sym_idx, 3])
            if _isfinite(px) and px > 0.0:
                return px
            prev = float(tape.prev_close[base_idx, sym_idx])
            if _isfinite(prev) and prev > 0.0:
                return prev
        iid = self._tradable_inst_ids[sym_idx]
        cached = cache.price(iid, PriceType.LAST)
        return float(cached.as_double()) if cached is not None else _NAN

    def quote_currency_for_venue(self, venue: Venue, account: Any, cache: Any) -> Currency:
        if account.base_currency is not None:
            return account.base_currency
        for iid in self._inst_map.values():
            if iid.venue == venue:
                inst = cache.instrument(iid)
                if inst is not None:
                    q_ccy = getattr(inst, "quote_currency", None) or getattr(inst, "currency", None)
                    if q_ccy is not None:
                        return q_ccy
        currencies = account.currencies()
        return currencies[0] if currencies else Currency.from_str("USDT")

    def _mark_price_fast(
        self,
        idx: int,
        *,
        precomp_close: tuple[list[float], ...] | None,
        prow: int,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
        cache: Any,
    ) -> float:
        if precomp_close is not None:
            px = precomp_close[idx][prow]
            if _isfinite(px) and px > 0.0:
                return px
        return self.latest_mark_price(idx, tape=tape, precomp=precomp, cache=cache)

    def _cash_holdings_for_venue(
        self,
        venue: Venue,
        *,
        use_pos_state: bool,
        filter_open_ids: bool,
        precomp_close: tuple[list[float], ...] | None,
        prow: int,
        portfolio: Any,
        cache: Any,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
    ) -> float:
        holdings_val = 0.0
        inst_ids = self._tradable_inst_ids
        if use_pos_state:
            for idx, (sqty, _) in self.open_pos_state.items():
                if inst_ids[idx].venue != venue or abs(sqty) <= _QTY_EPS:
                    continue
                meta = self.inst_meta_by_idx[idx] or self.get_inst_meta(idx, cache)
                px = self._mark_price_fast(
                    idx,
                    precomp_close=precomp_close,
                    prow=prow,
                    tape=tape,
                    precomp=precomp,
                    cache=cache,
                )
                if meta is not None and _isfinite(px) and px > 0.0:
                    holdings_val += sqty * _unit_notional(meta, px)
            return holdings_val

        for idx, iid in enumerate(inst_ids):
            if iid.venue != venue:
                continue
            if filter_open_ids and iid not in self.open_inst_ids:
                continue
            sqty = float(portfolio.net_position(iid))
            if abs(sqty) <= _QTY_EPS:
                continue
            meta = self.get_inst_meta(idx, cache)
            px = self.latest_mark_price(idx, tape=tape, precomp=precomp, cache=cache)
            if meta is not None and _isfinite(px) and px > 0.0:
                holdings_val += sqty * _unit_notional(meta, px)
        return holdings_val

    @staticmethod
    def _venue_unrealized_pnl(portfolio: Any, venue: Venue, quote_ccy: Currency) -> float:
        unreal_map = portfolio.unrealized_pnls(venue)
        unreal_money = unreal_map.get(quote_ccy) if unreal_map else None
        return float(unreal_money.as_double()) if unreal_money is not None else 0.0

    def compute_portfolio_equity(
        self,
        *,
        portfolio: Any,
        cache: Any,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
        is_live: bool,
        cache_ts_event: int = -1,
        exact_unrealized: bool = True,
    ) -> float:
        vmetas = self.venue_meta_list
        if vmetas is not None:
            has_open = bool(self.open_inst_ids)
            if not has_open and not exact_unrealized and self.flat_cash_valid and not is_live:
                total_eq = self.flat_cash_total
                if cache_ts_event >= 0:
                    self.step_equity_ts = cache_ts_event
                    self.step_equity_val = total_eq
                return total_eq

            total_eq = 0.0
            use_pos_state = (
                self.open_pos_state_valid
                and not self.open_pos_state_dirty
                and len(self.open_pos_state) == len(self.open_inst_ids)
            )
            precomp_close = precomp.close_lists if (precomp.active and precomp.row >= 0) else None
            prow = precomp.row
            inst_metas = self.inst_meta_by_idx
            inst_ids = self._tradable_inst_ids

            for vm in vmetas:
                account = portfolio.account(vm.venue)
                if account is None:
                    continue
                bal = account.balance_total(vm.quote_ccy)
                cash = float(bal.as_double()) if bal is not None else 0.0
                if not has_open:
                    total_eq += cash
                    continue
                if vm.is_cash_account:
                    holdings_val = self._cash_holdings_for_venue(
                        vm.venue,
                        use_pos_state=use_pos_state,
                        filter_open_ids=True,
                        precomp_close=precomp_close,
                        prow=prow,
                        portfolio=portfolio,
                        cache=cache,
                        tape=tape,
                        precomp=precomp,
                    )
                    total_eq += cash + holdings_val
                elif (
                    not exact_unrealized
                    and not self.has_ticks
                    and vm.fast_linear_unreal
                    and use_pos_state
                ):
                    unreal = 0.0
                    prec = vm.quote_prec
                    fast_ok = True
                    for idx, (sqty, avg_px) in self.open_pos_state.items():
                        if inst_ids[idx].venue != vm.venue:
                            continue
                        meta = inst_metas[idx]
                        if meta is None:
                            fast_ok = False
                            break
                        px = self._mark_price_fast(
                            idx,
                            precomp_close=precomp_close,
                            prow=prow,
                            tape=tape,
                            precomp=precomp,
                            cache=cache,
                        )
                        if not (_isfinite(px) and px > 0.0):
                            fast_ok = False
                            break
                        unreal += round((px - avg_px) * sqty * meta.multiplier, prec)
                    if fast_ok:
                        total_eq += cash + round(unreal, prec)
                    else:
                        total_eq += cash + self._venue_unrealized_pnl(
                            portfolio, vm.venue, vm.quote_ccy
                        )
                else:
                    total_eq += cash + self._venue_unrealized_pnl(portfolio, vm.venue, vm.quote_ccy)

            if not has_open and not exact_unrealized and not is_live:
                self.flat_bar_streak += 1
                self.flat_cash_total = total_eq
                if self.flat_bar_streak >= 2:
                    self.flat_cash_valid = True
        else:
            total_eq = 0.0
            for venue in self._venues:
                account = portfolio.account(venue)
                if account is None:
                    continue
                quote_ccy = self.quote_currency_for_venue(venue, account, cache)
                bal = account.balance_total(quote_ccy)
                cash = float(bal.as_double()) if bal is not None else 0.0
                if bool(account.is_cash_account()):
                    holdings_val = self._cash_holdings_for_venue(
                        venue,
                        use_pos_state=False,
                        filter_open_ids=False,
                        precomp_close=None,
                        prow=-1,
                        portfolio=portfolio,
                        cache=cache,
                        tape=tape,
                        precomp=precomp,
                    )
                    total_eq += cash + holdings_val
                else:
                    total_eq += cash + self._venue_unrealized_pnl(portfolio, venue, quote_ccy)

        if cache_ts_event >= 0:
            self.step_equity_ts = cache_ts_event
            self.step_equity_val = total_eq
        return total_eq

    def current_gross_notional(
        self,
        *,
        portfolio: Any,
        cache: Any,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
    ) -> float:
        if self.venue_meta_list is not None and not self.open_inst_ids:
            return 0.0
        gross = 0.0
        for idx, iid in enumerate(self._tradable_inst_ids):
            if self.venue_meta_list is not None and iid not in self.open_inst_ids:
                continue
            net_qty = abs(float(portfolio.net_position(iid)))
            if net_qty <= _QTY_EPS:
                continue
            meta = self.get_inst_meta(idx, cache)
            px = self.latest_mark_price(idx, tape=tape, precomp=precomp, cache=cache)
            if meta is not None and _isfinite(px) and px > 0.0:
                gross += net_qty * _unit_notional(meta, px)
        return gross

    def build_portfolio_context(
        self,
        ts_event: int,
        *,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
        equity: float,
        last_model_bar_ts: int,
        last_model_bars: dict[str, BarSnapshot],
        last_model_aux: dict[str, Mapping[str, float]],
        bar_history: dict[str, deque[BarHistoryEntry]],
        model_history_window: int,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        if precomp.active and precomp.row >= 0:
            assert precomp.ohlcv_base is not None
            assert precomp.active_base is not None
            assert precomp.ffilled_base is not None
            row = precomp.row
            ohlcv_base = precomp.ohlcv_base[row]
            base_active = precomp.active_base[row]
            base_ffilled = precomp.ffilled_base[row]
        else:
            base_idx = tape.base_tf_idx
            ohlcv_base = tape.ohlcv[base_idx]
            base_active = tape.step_active[base_idx]
            base_ffilled = tape.bar_is_ffilled[base_idx]

        reuse_snaps = last_model_bar_ts == ts_event
        cached_bars = last_model_bars if reuse_snaps else None
        cached_aux = last_model_aux if reuse_snaps else None
        has_aux = bool(tape.aux_name_to_col)

        close_map: dict[str, float] = {}
        vol_map: dict[str, float] = {}
        aux_map: dict[str, Mapping[str, float]] = {}
        pos_map: dict[str, float] = {}
        act_w_map: dict[str, float] = {}
        active_map: dict[str, bool] = {}
        bars_map: dict[str, BarSnapshot] = {}

        for idx, sym in enumerate(self._tradable_symbols):
            is_act = bool(base_active[idx])
            active_map[sym] = is_act
            pos_map[sym] = float(signed_qtys[idx]) if signed_qtys is not None else 0.0
            act_w_map[sym] = float(actual_weights[idx]) if actual_weights is not None else 0.0
            if is_act:
                snap = cached_bars.get(sym) if cached_bars is not None else None
                if snap is None:
                    snap = _bar_snapshot_from_row(
                        ohlcv_base, idx, is_ffilled=bool(base_ffilled[idx])
                    )
                close_map[sym] = snap.close
                vol_map[sym] = snap.volume
                bars_map[sym] = snap
                if cached_aux is not None:
                    aux_map[sym] = cached_aux.get(sym, _EMPTY_FLOAT_MAP)
                elif has_aux:
                    sym_aux: dict[str, float] = {}
                    for sname, col_i in tape.aux_name_to_col.items():
                        val = float(ohlcv_base[idx, col_i])
                        if _isfinite(val):
                            sym_aux[sname] = val
                    aux_map[sym] = MappingProxyType(sym_aux) if sym_aux else _EMPTY_FLOAT_MAP
                else:
                    aux_map[sym] = _EMPTY_FLOAT_MAP
            else:
                close_map[sym] = _NAN
                vol_map[sym] = 0.0
                aux_map[sym] = _EMPTY_FLOAT_MAP

        hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = (
            MappingProxyType({sym: tuple(bar_history[sym]) for sym in self._tradable_symbols})
            if model_history_window > 0
            else _EMPTY_HISTORY_MAP
        )
        return PortfolioContext(
            ts_event=ts_event,
            symbols=self._tradable_symbols,
            close=MappingProxyType(close_map),
            volume=MappingProxyType(vol_map),
            aux=MappingProxyType(aux_map),
            positions=MappingProxyType(pos_map),
            actual_weights=MappingProxyType(act_w_map),
            equity=equity,
            active_mask=MappingProxyType(active_map),
            bars=MappingProxyType(bars_map),
            bar_history=hist_proxy,
        )

    def on_position_opened(
        self, event: PositionOpened, inst_id_to_idx: dict[InstrumentId, int]
    ) -> int | None:
        self.step_equity_ts = -1
        self.flat_bar_streak = 0
        self.flat_cash_valid = False
        self.open_pos_state_dirty = False
        self.open_inst_ids.add(event.instrument_id)
        idx = inst_id_to_idx.get(event.instrument_id)
        if idx is not None:
            avg_px = float(event.avg_px_open)
            if idx in self.open_pos_state:
                self.open_pos_state_valid = False
            else:
                self.open_pos_state[idx] = (float(event.signed_qty), avg_px)
        return idx

    def on_position_changed(
        self, event: PositionChanged, inst_id_to_idx: dict[InstrumentId, int]
    ) -> int | None:
        self.step_equity_ts = -1
        self.flat_bar_streak = 0
        self.flat_cash_valid = False
        self.open_pos_state_dirty = False
        sqty = float(event.signed_qty)
        idx = inst_id_to_idx.get(event.instrument_id)
        if abs(sqty) > _QTY_EPS:
            self.open_inst_ids.add(event.instrument_id)
            if idx is not None:
                self.open_pos_state[idx] = (sqty, float(event.avg_px_open))
        else:
            self.open_inst_ids.discard(event.instrument_id)
            if idx is not None:
                self.open_pos_state.pop(idx, None)
            if not self.open_inst_ids:
                self.open_pos_state_valid = True
        return idx

    def on_position_closed(
        self,
        event: PositionClosed,
        *,
        portfolio: Any,
        inst_id_to_idx: dict[InstrumentId, int],
    ) -> tuple[int | None, bool]:
        self.step_equity_ts = -1
        self.flat_bar_streak = 0
        self.flat_cash_valid = False
        self.open_pos_state_dirty = False
        is_flat = abs(float(portfolio.net_position(event.instrument_id))) <= _QTY_EPS
        idx = inst_id_to_idx.get(event.instrument_id)
        if is_flat:
            self.open_inst_ids.discard(event.instrument_id)
            if idx is not None:
                self.open_pos_state.pop(idx, None)
            if not self.open_inst_ids:
                self.open_pos_state_valid = True
        return idx, is_flat
