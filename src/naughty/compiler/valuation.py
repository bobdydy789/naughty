"""Portfolio mark-to-market valuation, runtime instrument/venue caches, and context building."""

from dataclasses import dataclass
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any
lazy from collections import deque
lazy from collections.abc import Mapping

lazy import numpy as np
lazy from nautilus_trader.model import (
    Currency,
    InstrumentId,
    PositionChanged,
    PositionClosed,
    PositionOpened,
    PriceType,
    Venue,
)

lazy from naughty.compiler._primitives import (
    _EMPTY_FLOAT_MAP,
    _EMPTY_HISTORY_MAP,
    _QTY_EPS,
    _bar_snapshot_from_row,
    _build_inst_meta,
    _extract_sym_aux_frozen,
    _InstMeta,
)
lazy from naughty.compiler.precompute import PrecomputedTapeState
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.portfolio import BarHistoryEntry, BarSnapshot, PortfolioContext


@dataclass(frozen=True, slots=True)
class _VenueEquityMeta:
    """Cached immutable per-venue settlement currency & account-type metadata."""

    venue: Venue
    quote_ccy: Currency
    is_cash_account: bool


class _PortfolioValuation:
    """Manages cached instrument/venue metadata, open-position tracking, and MTM equity."""

    __slots__ = (
        "_allocated_capital",
        "_inst_map",
        "_isolate_positions",
        "_strategy_id",
        "_tradable_inst_id_set",
        "_tradable_inst_ids",
        "_tradable_symbols",
        "_universe_where_slot",
        "_venues",
        "flat_bar_streak",
        "flat_cash_total",
        "flat_cash_valid",
        "inst_meta_by_idx",
        "net_capital_flows",
        "open_inst_ids",
        "step_equity_ts",
        "step_equity_val",
        "strategy_funding_pnl",
        "strategy_realized_pnl",
        "venue_meta_list",
    )

    def __init__(
        self,
        *,
        inst_map: dict[str, InstrumentId],
        tradable_symbols: tuple[str, ...],
        tradable_inst_ids: tuple[InstrumentId, ...],
        venues: tuple[Venue, ...],
        universe_where_slot: int | None = None,
        allocated_capital: float | None = None,
        isolate_positions: bool = False,
        strategy_id: Any = None,
    ) -> None:
        self._inst_map = inst_map
        self._tradable_symbols = tradable_symbols
        self._tradable_inst_ids = tradable_inst_ids
        self._tradable_inst_id_set: frozenset[InstrumentId] = frozenset(tradable_inst_ids)
        self._venues = venues
        self._universe_where_slot = universe_where_slot
        self._allocated_capital: float | None = (
            float(allocated_capital) if allocated_capital is not None else None
        )
        self._isolate_positions: bool = bool(isolate_positions or allocated_capital is not None)
        self._strategy_id: Any = strategy_id
        self.inst_meta_by_idx: list[_InstMeta | None] = [None] * len(tradable_symbols)
        self.venue_meta_list: list[_VenueEquityMeta] | None = None
        self.open_inst_ids: set[InstrumentId] = set()
        self.flat_bar_streak: int = 0
        self.flat_cash_valid: bool = False
        self.flat_cash_total: float = 0.0
        self.step_equity_ts: int = -1
        self.step_equity_val: float = _NAN
        self.strategy_realized_pnl: float = 0.0
        self.strategy_funding_pnl: float = 0.0
        self.net_capital_flows: float = 0.0

    @property
    def allocated_capital(self) -> float | None:
        return self._allocated_capital

    @property
    def isolate_positions(self) -> bool:
        return self._isolate_positions

    def reset(self) -> None:
        self.inst_meta_by_idx[:] = [None] * len(self.inst_meta_by_idx)
        self.venue_meta_list = None
        self.open_inst_ids.clear()
        self.invalidate_equity()
        self.flat_cash_total = 0.0
        self.step_equity_val = _NAN
        self.strategy_realized_pnl = 0.0
        self.strategy_funding_pnl = 0.0
        self.net_capital_flows = 0.0

    def record_strategy_realized_pnl(self, delta: float) -> None:
        if _isfinite(delta) and delta != 0.0:
            self.strategy_realized_pnl += float(delta)
            self.invalidate_equity()

    def set_strategy_funding_pnl(self, cumulative_funding: float) -> None:
        if _isfinite(cumulative_funding):
            self.strategy_funding_pnl = float(cumulative_funding)
            self.invalidate_equity()

    def record_capital_flow(self, amount: float) -> None:
        if _isfinite(amount) and amount != 0.0:
            self.net_capital_flows += float(amount)
            self.invalidate_equity()

    def save_state(self) -> dict[str, Any]:
        return {
            "allocated_capital": self._allocated_capital,
            "strategy_realized_pnl": self.strategy_realized_pnl,
            "strategy_funding_pnl": self.strategy_funding_pnl,
            "net_capital_flows": self.net_capital_flows,
        }

    def load_state(self, data: Mapping[str, Any]) -> None:
        for attr in ("strategy_realized_pnl", "strategy_funding_pnl", "net_capital_flows"):
            raw = data.get(attr)
            if isinstance(raw, int | float) and not isinstance(raw, bool) and _isfinite(float(raw)):
                setattr(self, attr, float(raw))
        self.invalidate_equity()

    def invalidate_step_equity(self) -> None:
        self.step_equity_ts = -1

    def invalidate_equity(self) -> None:
        self.step_equity_ts = -1
        self.flat_bar_streak = 0
        self.flat_cash_valid = False

    def init_runtime_caches(self, *, cache: Any, portfolio: Any) -> None:
        """Populate cached immutable instrument & venue equity metadata."""
        for idx, iid in enumerate(self._tradable_inst_ids):
            inst = cache.instrument(iid)
            self.inst_meta_by_idx[idx] = _build_inst_meta(inst) if inst is not None else None
        venue_metas: list[_VenueEquityMeta] = []
        for venue in self._venues:
            account = portfolio.account(venue)
            if account is None:
                continue
            quote_ccy = self.quote_currency_for_venue(venue, account, cache)
            venue_metas.append(
                _VenueEquityMeta(
                    venue=venue,
                    quote_ccy=quote_ccy,
                    is_cash_account=bool(account.is_cash_account()),
                )
            )
        self.venue_meta_list = venue_metas if len(venue_metas) == len(self._venues) else None
        self.open_inst_ids = {
            iid
            for iid in self._tradable_inst_ids
            if abs(float(portfolio.net_position(iid))) > _QTY_EPS
        }
        self.invalidate_equity()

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
        cached = cache.price(self._tradable_inst_ids[sym_idx], PriceType.LAST)
        return float(cached.as_double()) if cached is not None else _NAN

    def quote_currency_for_venue(self, venue: Venue, account: Any, cache: Any) -> Currency:
        if account.base_currency is not None:
            return account.base_currency
        for iid in (*self._tradable_inst_ids, *self._inst_map.values()):
            if iid.venue == venue:
                inst = cache.instrument(iid)
                if inst is not None:
                    q_ccy = (
                        getattr(inst, "settlement_currency", None)
                        or getattr(inst, "quote_currency", None)
                        or getattr(inst, "currency", None)
                    )
                    if q_ccy is not None:
                        return q_ccy
        currencies = account.currencies()
        return currencies[0] if currencies else Currency.from_str("USDT")

    @staticmethod
    def _venue_equity(
        portfolio: Any,
        venue: Venue,
        quote_ccy: Currency,
        account: Any | None,
        *,
        is_cash: bool,
    ) -> float:
        if not is_cash:
            eq_map = portfolio.equity(venue)
            eq_money = eq_map.get(quote_ccy) if eq_map else None
            if eq_money is not None:
                return float(eq_money.as_double())
        # Multi-currency CASH accounts return raw per-currency balances from
        # portfolio.equity(); use quote cash + Rust mark_values(venue)[quote_ccy].
        acct = account if account is not None else portfolio.account(venue)
        if acct is None:
            return 0.0
        bal = acct.balance_total(quote_ccy)
        cash = float(bal.as_double()) if bal is not None else 0.0
        adj_map = portfolio.mark_values(venue) if is_cash else portfolio.unrealized_pnls(venue)
        adj_money = adj_map.get(quote_ccy) if adj_map else None
        return cash + (float(adj_money.as_double()) if adj_money is not None else 0.0)

    def compute_account_cash_balance(self, *, portfolio: Any, cache: Any) -> float:
        """Sum total settled quote cash balance across all configured strategy venues."""
        vmetas = self.venue_meta_list
        total_cash = 0.0
        if vmetas is not None:
            for vm in vmetas:
                account = portfolio.account(vm.venue)
                if account is None:
                    continue
                bal = account.balance_total(vm.quote_ccy)
                if bal is not None:
                    val = float(bal.as_double())
                    if _isfinite(val):
                        total_cash += val
            return total_cash
        for venue in self._venues:
            account = portfolio.account(venue)
            if account is None:
                continue
            quote_ccy = self.quote_currency_for_venue(venue, account, cache)
            bal = account.balance_total(quote_ccy)
            if bal is not None:
                val = float(bal.as_double())
                if _isfinite(val):
                    total_cash += val
        return total_cash

    def detect_foreign_positions(
        self,
        *,
        cache: Any,
        strategy_id: Any = None,
    ) -> list[dict[str, Any]]:
        """Return open positions on the account that do not belong to this strategy."""
        eff_sid = strategy_id if strategy_id is not None else self._strategy_id
        try:
            open_positions = cache.positions_open()
        except Exception:
            return []
        foreign: list[dict[str, Any]] = []
        for pos in open_positions:
            iid = getattr(pos, "instrument_id", None)
            pos_sid = getattr(pos, "strategy_id", None)
            sq = float(getattr(pos, "signed_qty", 0.0))
            if not _isfinite(sq) or abs(sq) <= _QTY_EPS:
                continue
            not_tradable = iid not in self._tradable_inst_id_set
            other_strategy = eff_sid is not None and pos_sid is not None and pos_sid != eff_sid
            if not_tradable or other_strategy:
                foreign.append(
                    {
                        "position_id": str(getattr(pos, "id", "")),
                        "instrument_id": str(iid),
                        "strategy_id": str(pos_sid) if pos_sid is not None else None,
                        "signed_qty": sq,
                    }
                )
        return foreign

    def compute_strategy_unrealized_pnl(
        self,
        *,
        portfolio: Any,
        cache: Any,
        tape: CompiledTape | None = None,
        precomp: PrecomputedTapeState | None = None,
    ) -> float:
        """Compute unrealized PnL strictly over this strategy's tradable instruments."""
        upnl_fn = getattr(portfolio, "unrealized_pnl", None)
        total_upnl = 0.0
        for idx, iid in enumerate(self._tradable_inst_ids):
            sq = float(portfolio.net_position(iid))
            if not _isfinite(sq) or abs(sq) <= _QTY_EPS:
                continue
            if callable(upnl_fn):
                try:
                    money = upnl_fn(iid)
                    if money is not None:
                        val = float(money.as_double())
                        if _isfinite(val):
                            total_upnl += val
                            continue
                except Exception:
                    pass
            try:
                open_pos = (
                    cache.positions_open(instrument_id=iid, strategy_id=self._strategy_id)
                    if self._strategy_id is not None
                    else cache.positions_open(instrument_id=iid)
                )
            except Exception:
                open_pos = ()
            if not open_pos:
                continue
            avg_open = float(getattr(open_pos[0], "avg_px_open", _NAN))
            px = (
                self.latest_mark_price(idx, tape=tape, precomp=precomp, cache=cache)
                if tape is not None and precomp is not None
                else _NAN
            )
            if not (_isfinite(px) and px > 0.0):
                cached = cache.price(iid, PriceType.LAST)
                px = float(cached.as_double()) if cached is not None else _NAN
            if _isfinite(avg_open) and _isfinite(px) and px > 0.0:
                meta = self.get_inst_meta(idx, cache)
                mult = meta.multiplier if meta is not None else 1.0
                total_upnl += sq * mult * (px - avg_open)
        return total_upnl

    def compute_portfolio_equity(
        self,
        *,
        portfolio: Any,
        cache: Any,
        is_live: bool,
        cache_ts_event: int = -1,
        allow_flat_cache: bool = False,
        tape: CompiledTape | None = None,
        precomp: PrecomputedTapeState | None = None,
    ) -> float:
        if self._allocated_capital is not None:
            strat_upnl = self.compute_strategy_unrealized_pnl(
                portfolio=portfolio, cache=cache, tape=tape, precomp=precomp
            )
            total_eq = (
                self._allocated_capital
                + self.strategy_realized_pnl
                + strat_upnl
                + self.strategy_funding_pnl
                + self.net_capital_flows
            )
            if cache_ts_event >= 0:
                self.step_equity_ts = cache_ts_event
                self.step_equity_val = total_eq
            return total_eq

        if self._isolate_positions and is_live:
            cash = self.compute_account_cash_balance(portfolio=portfolio, cache=cache)
            strat_upnl = self.compute_strategy_unrealized_pnl(
                portfolio=portfolio, cache=cache, tape=tape, precomp=precomp
            )
            total_eq = cash + strat_upnl
            if cache_ts_event >= 0:
                self.step_equity_ts = cache_ts_event
                self.step_equity_val = total_eq
            return total_eq

        vmetas = self.venue_meta_list
        if vmetas is not None:
            has_open = bool(self.open_inst_ids)
            if not has_open and allow_flat_cache and self.flat_cash_valid and not is_live:
                total_eq = self.flat_cash_total
            else:
                total_eq = 0.0
                for vm in vmetas:
                    if not has_open:
                        account = portfolio.account(vm.venue)
                        if account is None:
                            continue
                        bal = account.balance_total(vm.quote_ccy)
                        total_eq += float(bal.as_double()) if bal is not None else 0.0
                    else:
                        total_eq += self._venue_equity(
                            portfolio, vm.venue, vm.quote_ccy, None, is_cash=vm.is_cash_account
                        )
                if not has_open and allow_flat_cache and not is_live:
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
                total_eq += self._venue_equity(
                    portfolio,
                    venue,
                    quote_ccy,
                    account,
                    is_cash=bool(account.is_cash_account()),
                )

        if cache_ts_event >= 0:
            self.step_equity_ts = cache_ts_event
            self.step_equity_val = total_eq
        return total_eq

    def current_gross_notional(
        self,
        *,
        portfolio: Any,
        cache: Any = None,
        tape: CompiledTape | None = None,
        precomp: PrecomputedTapeState | None = None,
    ) -> float:
        if self.venue_meta_list is not None and not self.open_inst_ids:
            return 0.0
        if self._isolate_positions and cache is not None:
            gross = 0.0
            for idx, iid in enumerate(self._tradable_inst_ids):
                sq = abs(float(portfolio.net_position(iid)))
                if not _isfinite(sq) or sq <= _QTY_EPS:
                    continue
                px = (
                    self.latest_mark_price(idx, tape=tape, precomp=precomp, cache=cache)
                    if tape is not None and precomp is not None
                    else _NAN
                )
                if not (_isfinite(px) and px > 0.0):
                    cached = cache.price(iid, PriceType.LAST)
                    px = float(cached.as_double()) if cached is not None else _NAN
                if not (_isfinite(px) and px > 0.0):
                    try:
                        open_pos = cache.positions_open(instrument_id=iid)
                        if open_pos:
                            px = float(getattr(open_pos[0], "avg_px_open", _NAN))
                    except Exception:
                        px = _NAN
                if _isfinite(px) and px > 0.0:
                    meta = self.get_inst_meta(idx, cache)
                    unit_not = (
                        (meta.multiplier / px if meta.is_inverse else px * meta.multiplier)
                        if meta is not None
                        else px
                    )
                    gross += sq * unit_not
            return gross
        gross = 0.0
        for venue in self._venues:
            exp_map = portfolio.net_exposures(venue)
            if exp_map:
                for exp_money in exp_map.values():
                    val = abs(float(exp_money.as_double()))
                    if _isfinite(val):
                        gross += val
        return gross

    def build_portfolio_context(
        self,
        ts_event: int,
        *,
        tape: CompiledTape,
        precomp: PrecomputedTapeState,
        equity: float,
        last_model_bar_ts: int,
        last_model_bars: Mapping[str, BarSnapshot],
        last_model_aux: Mapping[str, Mapping[str, float]],
        bar_history: dict[str, deque[BarHistoryEntry]],
        model_history_window: int,
        signed_qtys: np.ndarray | None = None,
        actual_weights: np.ndarray | None = None,
    ) -> PortfolioContext:
        ohlcv_base, base_active, base_ffilled, _ = precomp.base_step_arrays(tape)

        reuse_snaps = last_model_bar_ts == ts_event
        cached_bars = last_model_bars if reuse_snaps else None
        cached_aux = last_model_aux if reuse_snaps else None
        aux_cols = tape.aux_name_to_col

        close_map: dict[str, float] = {}
        vol_map: dict[str, float] = {}
        aux_map: dict[str, Mapping[str, float]] = {}
        pos_map: dict[str, float] = {}
        act_w_map: dict[str, float] = {}
        active_map: dict[str, bool] = {}
        bars_map: dict[str, BarSnapshot] = {}

        uni_slot = self._universe_where_slot
        for idx, sym in enumerate(self._tradable_symbols):
            is_act = bool(base_active[idx])
            in_uni = (
                precomp.read_bool(tape, uni_slot, idx)
                if (is_act and uni_slot is not None)
                else True
            )
            active_map[sym] = is_act and bool(in_uni)
            pos_map[sym] = float(signed_qtys[idx]) if signed_qtys is not None else 0.0
            act_w_map[sym] = float(actual_weights[idx]) if actual_weights is not None else 0.0
            if not is_act:
                close_map[sym] = _NAN
                vol_map[sym] = 0.0
                aux_map[sym] = _EMPTY_FLOAT_MAP
                continue
            snap = cached_bars.get(sym) if cached_bars is not None else None
            if snap is None:
                snap = _bar_snapshot_from_row(ohlcv_base, idx, is_ffilled=bool(base_ffilled[idx]))
            close_map[sym] = snap.close
            vol_map[sym] = snap.volume
            bars_map[sym] = snap
            if cached_aux is not None:
                aux_map[sym] = cached_aux.get(sym, _EMPTY_FLOAT_MAP)
            else:
                aux_map[sym] = _extract_sym_aux_frozen(aux_cols, ohlcv_base, idx)

        hist_proxy: Mapping[str, tuple[BarHistoryEntry, ...]] = (
            frozendict({sym: tuple(bar_history[sym]) for sym in self._tradable_symbols})
            if model_history_window > 0
            else _EMPTY_HISTORY_MAP
        )
        return PortfolioContext(
            ts_event=ts_event,
            symbols=self._tradable_symbols,
            close=frozendict(close_map),
            volume=frozendict(vol_map),
            aux=frozendict(aux_map),
            positions=frozendict(pos_map),
            actual_weights=frozendict(act_w_map),
            equity=equity,
            active_mask=frozendict(active_map),
            bars=frozendict(bars_map),
            bar_history=hist_proxy,
        )

    def on_position_opened(
        self, event: PositionOpened, inst_id_to_idx: dict[InstrumentId, int]
    ) -> int | None:
        self.invalidate_equity()
        self.open_inst_ids.add(event.instrument_id)
        return inst_id_to_idx.get(event.instrument_id)

    def on_position_changed(
        self, event: PositionChanged, inst_id_to_idx: dict[InstrumentId, int]
    ) -> int | None:
        self.invalidate_equity()
        if abs(float(event.signed_qty)) > _QTY_EPS:
            self.open_inst_ids.add(event.instrument_id)
        else:
            self.open_inst_ids.discard(event.instrument_id)
        return inst_id_to_idx.get(event.instrument_id)

    def on_position_closed(
        self,
        event: PositionClosed,
        *,
        portfolio: Any,
        inst_id_to_idx: dict[InstrumentId, int],
    ) -> tuple[int | None, bool]:
        self.invalidate_equity()
        is_flat = abs(float(portfolio.net_position(event.instrument_id))) <= _QTY_EPS
        if is_flat:
            self.open_inst_ids.discard(event.instrument_id)
        return inst_id_to_idx.get(event.instrument_id), is_flat
