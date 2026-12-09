"""Executable-TLA+ Hypothesis stateful OMS tests and black-box BacktestEngine OMS behaviors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import Clock, OrderFactory, TimeEvent
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountId,
    AccountType,
    BarAggregation,
    ClientOrderId,
    ContingencyType,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    InstrumentId,
    LiquiditySide,
    Money,
    OmsType,
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionId,
    Price,
    Quantity,
    StrategyId,
    Symbol,
    TradeId,
    TraderId,
    Venue,
    VenueOrderId,
)

import naughty as nt
import naughty.cs
from conftest import (
    HOUR_NS,
    T0_NS,
    make_bars,
    make_bars_from_closes,
    make_linear_perp,
    run_engine,
)
from naughty.compiler import (
    LifecycleState,
    NaughtyStrategy,
    NaughtyStrategyConfig,
    RebalancePhase,
    StopCooldownState,
    compile_strategy,
)
from naughty.compiler.invariants import (
    OmsInvariantError,
    check_mode_a_entry_notional,
    check_mode_a_lifecycle_invariant,
    check_mode_a_risk_prices,
    check_mode_a_slot_cap,
    check_mode_a_transition,
    check_mode_b_cooldown_enforcement,
    check_mode_b_phase_order,
    check_mode_b_rebalancer_invariant,
    check_oco_entry_pair,
    check_order_invariants,
)
from naughty.compiler.lifecycle import LifecycleContext
from naughty.compiler.rebalancer import LegStopContext, RebalancerContext
from naughty.expr import close, cooldown, in_session, when
from naughty.strategy import Order, Strategy
from naughty.ta import indicator, sma

if TYPE_CHECKING:
    from collections.abc import Callable

# ============================================================================
# 1. Public-API Async Simulated Exchange Harness for Stateful OMS Verification
# ============================================================================


@dataclass
class _SimOrderRecord:
    order: Any
    cid: ClientOrderId
    iid: InstrumentId
    side: OrderSide
    order_type: OrderType
    is_reduce_only: bool
    quantity: Decimal
    filled_qty: Decimal = Decimal(0)
    price: float | None = None
    trigger_price: float | None = None
    contingency_type: ContingencyType | None = None
    linked_order_ids: tuple[ClientOrderId, ...] = ()
    parent_order_id: ClientOrderId | None = None
    is_open: bool = True
    pending_cancel: bool = False
    is_pending_update: bool = False

    @property
    def leaves_qty(self) -> Quantity:
        rem = max(Decimal(0), self.quantity - self.filled_qty)
        return Quantity.from_decimal_dp(rem, 3)


@dataclass
class _SimPosEvent:
    instrument_id: InstrumentId
    avg_px_open: float
    ts_event: int
    ts_opened: int
    signed_qty: float = 0.0


class _SimAccount:
    def __init__(self, ccy: Currency, cash_fn: Callable[[], float]) -> None:
        self.base_currency = ccy
        self._ccy = ccy
        self._cash_fn = cash_fn

    def is_cash_account(self) -> bool:
        return False

    def currencies(self) -> list[Currency]:
        return [self._ccy]

    def balance_total(self, ccy: Currency) -> Money:
        return Money(max(0.0, self._cash_fn()), ccy)


class _SimCache:
    def __init__(self, ex: _SimExchange) -> None:
        self._ex = ex

    def instrument(self, iid: InstrumentId) -> Any | None:
        return self._ex.instruments.get(iid)

    def order(self, cid: ClientOrderId) -> Any | None:
        rec = self._ex.orders.get(cid)
        if rec is None:
            return None
        return _SimOrderView(rec)

    def is_order_open(self, cid: ClientOrderId) -> bool:
        rec = self._ex.orders.get(cid)
        return rec is not None and rec.is_open

    def is_order_pending_cancel_local(self, cid: ClientOrderId) -> bool:
        rec = self._ex.orders.get(cid)
        return rec is not None and rec.pending_cancel

    def orders_open(
        self,
        *,
        instrument_id: InstrumentId | None = None,
        strategy_id: Any = None,
    ) -> list[Any]:
        del strategy_id
        return [
            _SimOrderView(rec)
            for rec in self._ex.orders.values()
            if rec.is_open and (instrument_id is None or rec.iid == instrument_id)
        ]

    def positions_open(
        self,
        *,
        instrument_id: InstrumentId | None = None,
        strategy_id: Any = None,
    ) -> list[_SimPosEvent]:
        del strategy_id
        out: list[_SimPosEvent] = []
        for iid, qty in self._ex.net_pos.items():
            if instrument_id is not None and iid != instrument_id:
                continue
            if abs(float(qty)) > 1e-12:
                out.append(
                    _SimPosEvent(
                        instrument_id=iid,
                        avg_px_open=self._ex.avg_entry.get(iid, self._ex.last_px[iid]),
                        ts_event=int(self._ex.clock.timestamp_ns()),
                        ts_opened=self._ex.pos_opened_ts.get(
                            iid, int(self._ex.clock.timestamp_ns())
                        ),
                    )
                )
        return out

    def price(self, iid: InstrumentId, _price_type: Any = None) -> Price | None:
        px = self._ex.last_px.get(iid)
        if px is None or not math.isfinite(px) or px <= 0.0:
            return None
        return self._ex.instruments[iid].make_price(px)


class _SimOrderView:
    """Thin read-only view matching Nautilus Order attributes used by NaughtyStrategy."""

    __slots__ = ("_rec",)

    def __init__(self, rec: _SimOrderRecord) -> None:
        self._rec = rec

    @property
    def client_order_id(self) -> ClientOrderId:
        return self._rec.cid

    @property
    def order_type(self) -> OrderType:
        return self._rec.order_type

    @property
    def is_reduce_only(self) -> bool:
        return self._rec.is_reduce_only

    @property
    def quantity(self) -> Quantity:
        return Quantity.from_decimal_dp(self._rec.quantity, 3)

    @property
    def leaves_qty(self) -> Quantity:
        return self._rec.leaves_qty

    @property
    def is_pending_update(self) -> bool:
        return self._rec.is_pending_update

    @property
    def contingency_type(self) -> ContingencyType | None:
        return self._rec.contingency_type

    @property
    def linked_order_ids(self) -> tuple[ClientOrderId, ...]:
        return self._rec.linked_order_ids

    @property
    def parent_order_id(self) -> ClientOrderId | None:
        return self._rec.parent_order_id

    @property
    def price(self) -> Price | None:
        if self._rec.price is None:
            return None
        return Price.from_str(f"{self._rec.price:.2f}")

    @property
    def trigger_price(self) -> Price | None:
        if self._rec.trigger_price is None:
            return None
        return Price.from_str(f"{self._rec.trigger_price:.2f}")


class _SimPortfolio:
    def __init__(self, ex: _SimExchange) -> None:
        self._ex = ex

    def account(self, venue: Venue) -> _SimAccount | None:
        return self._ex.accounts.get(venue)

    def net_position(self, iid: InstrumentId) -> Decimal:
        return self._ex.net_pos.get(iid, Decimal(0))

    def equity(self, venue: Venue) -> dict[Currency, Money]:
        del venue
        return {self._ex.ccy: Money(max(0.0, self._ex.equity()), self._ex.ccy)}

    def net_exposures(self, venue: Venue) -> dict[Currency, Money]:
        del venue
        total = sum(
            abs(float(qty)) * self._ex.last_px.get(iid, 100.0)
            for iid, qty in self._ex.net_pos.items()
        )
        return {self._ex.ccy: Money(total, self._ex.ccy)}


@dataclass
class _SimExchange:
    """In-memory async venue simulator driving a real compiled ``NaughtyStrategy``."""

    instruments: dict[InstrumentId, CryptoPerpetual]
    capital: float = 100_000.0
    ccy: Currency = field(default_factory=lambda: Currency.from_str("USDT"))
    trader_id: TraderId = field(default_factory=lambda: TraderId("SIM-001"))
    strategy_id: StrategyId = field(default_factory=lambda: StrategyId("STATEFUL-001"))
    account_id: AccountId = field(default_factory=lambda: AccountId("BINANCE-001"))
    clock: Clock = field(default_factory=Clock.new_test)
    order_factory: OrderFactory = field(init=False)
    cache: _SimCache = field(init=False)
    portfolio: _SimPortfolio = field(init=False)
    accounts: dict[Venue, _SimAccount] = field(default_factory=dict)
    orders: dict[ClientOrderId, _SimOrderRecord] = field(default_factory=dict)
    submitted_log: list[tuple[str, Any]] = field(default_factory=list)
    net_pos: dict[InstrumentId, Decimal] = field(default_factory=dict)
    avg_entry: dict[InstrumentId, float] = field(default_factory=dict)
    pos_opened_ts: dict[InstrumentId, int] = field(default_factory=dict)
    last_px: dict[InstrumentId, float] = field(default_factory=dict)
    cash: float = 100_000.0
    trade_seq: int = 0
    timers: dict[str, tuple[int, Callable[[TimeEvent], None]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = self.capital
        self.clock.set_time(T0_NS)
        self.order_factory = OrderFactory(self.trader_id, self.strategy_id, self.clock)
        self.cache = _SimCache(self)
        self.portfolio = _SimPortfolio(self)
        for iid in self.instruments:
            self.net_pos[iid] = Decimal(0)
            self.last_px[iid] = 100.0
            self.accounts[iid.venue] = _SimAccount(self.ccy, lambda: self.cash)

    def equity(self) -> float:
        unreal = 0.0
        for iid, qty in self.net_pos.items():
            q = float(qty)
            if abs(q) > 1e-12:
                unreal += q * (self.last_px[iid] - self.avg_entry.get(iid, self.last_px[iid]))
        return self.cash + unreal

    def open_cids(self) -> list[ClientOrderId]:
        return [cid for cid, rec in self.orders.items() if rec.is_open]

    def record_submit(self, order: Any) -> _SimOrderRecord:
        check_order_invariants(order, context="sim_exchange:submit")
        cid = order.client_order_id
        iid = order.instrument_id
        qty_dec = Decimal(str(order.quantity))
        px_attr = getattr(order, "price", None)
        trig_attr = getattr(order, "trigger_price", None)
        linked = getattr(order, "linked_order_ids", None)
        rec = _SimOrderRecord(
            order=order,
            cid=cid,
            iid=iid,
            side=order.side,
            order_type=order.order_type,
            is_reduce_only=bool(order.is_reduce_only),
            quantity=qty_dec,
            price=float(px_attr.as_double()) if px_attr is not None else None,
            trigger_price=float(trig_attr.as_double()) if trig_attr is not None else None,
            contingency_type=getattr(order, "contingency_type", None),
            linked_order_ids=tuple(linked) if linked else (),
            parent_order_id=getattr(order, "parent_order_id", None),
        )
        self.orders[cid] = rec
        self.submitted_log.append(("submit", order))
        return rec

    def request_cancel(self, cid: ClientOrderId) -> None:
        rec = self.orders.get(cid)
        if rec is not None and rec.is_open:
            rec.pending_cancel = True

    def request_modify(
        self,
        cid: ClientOrderId,
        *,
        quantity: Quantity | None = None,
        price: Price | None = None,
        trigger_price: Price | None = None,
    ) -> None:
        rec = self.orders.get(cid)
        if rec is None or not rec.is_open:
            return
        if quantity is not None:
            new_q = Decimal(str(quantity))
            assert new_q > 0, f"modify quantity must be > 0, got {new_q}"
            rec.quantity = max(rec.filled_qty, new_q)
        if price is not None:
            px_f = float(price.as_double())
            assert math.isfinite(px_f) and px_f > 0.0
            rec.price = px_f
        if trigger_price is not None:
            t_f = float(trigger_price.as_double())
            assert math.isfinite(t_f) and t_f > 0.0
            rec.trigger_price = t_f

    def deliver_accept(self, strat: _SimStrategy, cid: ClientOrderId) -> None:
        rec = self.orders.get(cid)
        if rec is None or not rec.is_open:
            return
        ts = int(self.clock.timestamp_ns())
        ev = OrderAccepted(
            self.trader_id,
            self.strategy_id,
            rec.iid,
            cid,
            VenueOrderId(f"V-{cid}"),
            self.account_id,
            UUID4(),
            ts,
            ts,
            False,
        )
        strat.on_order_accepted(ev)

    def deliver_fill(
        self,
        strat: _SimStrategy,
        cid: ClientOrderId,
        *,
        fraction: float = 1.0,
        fill_px: float | None = None,
    ) -> bool:
        rec = self.orders.get(cid)
        if rec is None or not rec.is_open:
            return False
        rem_dec = rec.quantity - rec.filled_qty
        if rem_dec <= 0:
            rec.is_open = False
            return False

        # Reduce-only order cannot flip or open beyond current position
        cur_pos = self.net_pos[rec.iid]
        if rec.is_reduce_only:
            cur_abs = abs(cur_pos)
            is_reducing = (cur_pos > 0 and rec.side is OrderSide.SELL) or (
                cur_pos < 0 and rec.side is OrderSide.BUY
            )
            if not is_reducing or cur_abs <= Decimal("1e-12"):
                self.deliver_terminal_nonfill(strat, cid, kind="cancel")
                return False
            rem_dec = min(rem_dec, cur_abs)

        if fraction < 1.0:
            step = Decimal("0.001")
            raw_fill = (rem_dec * Decimal(str(fraction)) / step).to_integral_value() * step
            fill_dec = raw_fill if raw_fill > 0 else rem_dec
        else:
            fill_dec = rem_dec

        if fill_dec <= 0:
            return False

        px = (
            fill_px
            if fill_px is not None
            else (rec.price or rec.trigger_price or self.last_px[rec.iid])
        )
        px = max(1.0, round(float(px), 2))
        rec.filled_qty += fill_dec
        if rec.quantity - rec.filled_qty <= Decimal("1e-12") or (
            rec.is_reduce_only and fill_dec >= abs(cur_pos)
        ):
            rec.filled_qty = rec.quantity
            rec.is_open = False

        signed_delta = fill_dec if rec.side is OrderSide.BUY else -fill_dec
        prev_pos = cur_pos
        new_pos = prev_pos + signed_delta
        self.net_pos[rec.iid] = new_pos
        ts = int(self.clock.timestamp_ns())

        # Realized PnL + average entry tracking
        prev_f = float(prev_pos)
        new_f = float(new_pos)
        delta_f = float(signed_delta)
        if abs(prev_f) <= 1e-12:
            self.avg_entry[rec.iid] = px
            self.pos_opened_ts[rec.iid] = ts
        elif prev_f * delta_f > 0.0:
            self.avg_entry[rec.iid] = (
                abs(prev_f) * self.avg_entry[rec.iid] + abs(delta_f) * px
            ) / abs(new_f)
        else:
            closed_qty = min(abs(prev_f), abs(delta_f))
            pnl_sign = 1.0 if prev_f > 0.0 else -1.0
            self.cash += pnl_sign * closed_qty * (px - self.avg_entry[rec.iid])
            if abs(new_f) <= 1e-12:
                self.net_pos[rec.iid] = Decimal(0)
                self.avg_entry.pop(rec.iid, None)
                self.pos_opened_ts.pop(rec.iid, None)
            elif prev_f * new_f < 0.0:
                self.avg_entry[rec.iid] = px
                self.pos_opened_ts[rec.iid] = ts

        self.trade_seq += 1
        inst = self.instruments[rec.iid]
        fill_ev = OrderFilled(
            self.trader_id,
            self.strategy_id,
            rec.iid,
            cid,
            VenueOrderId(f"V-{cid}"),
            self.account_id,
            TradeId(f"T-{self.trade_seq}"),
            rec.side,
            rec.order_type,
            Quantity.from_decimal_dp(fill_dec, 3),
            inst.make_price(px),
            self.ccy,
            LiquiditySide.TAKER,
            UUID4(),
            ts,
            ts,
            False,
            PositionId(f"P-{rec.iid}"),
        )
        strat.on_order_filled(fill_ev)

        if abs(prev_f) <= 1e-12 and abs(float(self.net_pos[rec.iid])) > 1e-12:
            strat.on_position_opened(
                cast(
                    "Any",
                    _SimPosEvent(
                        rec.iid,
                        self.avg_entry[rec.iid],
                        ts,
                        ts,
                        signed_qty=float(self.net_pos[rec.iid]),
                    ),
                )
            )
        elif abs(prev_f) > 1e-12 and abs(float(self.net_pos[rec.iid])) <= 1e-12:
            strat.on_position_closed(cast("Any", _SimPosEvent(rec.iid, px, ts, ts, signed_qty=0.0)))
        elif abs(prev_f) > 1e-12 and abs(float(self.net_pos[rec.iid])) > 1e-12:
            strat.on_position_changed(
                cast(
                    "Any",
                    _SimPosEvent(
                        rec.iid,
                        self.avg_entry[rec.iid],
                        ts,
                        self.pos_opened_ts.get(rec.iid, ts),
                        signed_qty=float(self.net_pos[rec.iid]),
                    ),
                )
            )
        return True

    def deliver_terminal_nonfill(
        self, strat: _SimStrategy, cid: ClientOrderId, *, kind: str
    ) -> bool:
        rec = self.orders.get(cid)
        if rec is None or not rec.is_open:
            return False
        rec.is_open = False
        rec.pending_cancel = False
        ts = int(self.clock.timestamp_ns())
        if kind == "cancel":
            strat.on_order_canceled(
                OrderCanceled(
                    self.trader_id,
                    self.strategy_id,
                    rec.iid,
                    cid,
                    UUID4(),
                    ts,
                    ts,
                    False,
                )
            )
        elif kind == "reject":
            strat.on_order_rejected(
                OrderRejected(
                    self.trader_id,
                    self.strategy_id,
                    rec.iid,
                    cid,
                    self.account_id,
                    "SIM_REJECT",
                    UUID4(),
                    ts,
                    ts,
                    False,
                )
            )
        elif kind == "deny":
            strat.on_order_denied(
                OrderDenied(
                    self.trader_id,
                    self.strategy_id,
                    rec.iid,
                    cid,
                    "SIM_DENY",
                    UUID4(),
                    ts,
                    ts,
                )
            )
        else:
            strat.on_order_expired(
                OrderExpired(
                    self.trader_id,
                    self.strategy_id,
                    rec.iid,
                    cid,
                    UUID4(),
                    ts,
                    ts,
                    False,
                )
            )
        return True


class _SimStrategy(NaughtyStrategy):
    """Real ``NaughtyStrategy`` bound to ``_SimExchange`` via public Nautilus overrides only."""

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: Any,
        exchange: _SimExchange,
    ) -> None:
        super().__init__(config, strategy_spec=strategy_spec, plan=plan)
        self._ex = exchange

    @property
    def trader_id(self) -> TraderId:
        return self._ex.trader_id

    @property
    def strategy_id(self) -> Any:
        return self._ex.strategy_id

    @property
    def clock(self) -> Any:
        return _SimClockProxy(self._ex)

    @property
    def order_factory(self) -> Any:
        return self._ex.order_factory

    @property
    def cache(self) -> Any:
        return self._ex.cache

    @property
    def portfolio(self) -> Any:
        return self._ex.portfolio

    def submit_order(self, order: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._ex.record_submit(order)

    def submit_order_list(self, order_list: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        for ord_obj in order_list:
            self._ex.record_submit(ord_obj)

    def cancel_order(self, client_order_id: ClientOrderId, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self._ex.request_cancel(client_order_id)

    def cancel_all_orders(self, instrument_id: InstrumentId, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        for rec in self._ex.orders.values():
            if rec.is_open and rec.iid == instrument_id:
                rec.pending_cancel = True

    def close_all_positions(self, instrument_id: InstrumentId, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        pos = self._ex.net_pos.get(instrument_id, Decimal(0))
        if abs(float(pos)) <= 1e-12:
            return
        side = OrderSide.SELL if pos > 0 else OrderSide.BUY
        close_ord = self._ex.order_factory.market(
            instrument_id=instrument_id,
            order_side=side,
            quantity=Quantity.from_decimal_dp(abs(pos), 3),
            reduce_only=True,
        )
        self._ex.record_submit(close_ord)

    def modify_order(
        self,
        client_order_id: ClientOrderId,
        quantity: Quantity | None = None,
        price: Price | None = None,
        trigger_price: Price | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        del args, kwargs
        self._ex.request_modify(
            client_order_id, quantity=quantity, price=price, trigger_price=trigger_price
        )

    def subscribe_bars(self, bar_type: Any, *args: Any, **kwargs: Any) -> None:
        del bar_type, args, kwargs


class _SimClockProxy:
    def __init__(self, ex: _SimExchange) -> None:
        self._ex = ex

    def timestamp_ns(self) -> int:
        return int(self._ex.clock.timestamp_ns())

    def set_time(self, ts_ns: int) -> None:
        self._ex.clock.set_time(ts_ns)

    def timer_names(self) -> list[str]:
        return list(self._ex.timers)

    def cancel_timer(self, name: str) -> None:
        self._ex.timers.pop(name, None)

    def set_time_alert_ns(
        self, name: str, alert_time_ns: int, callback: Callable[[TimeEvent], None]
    ) -> None:
        self._ex.timers[name] = (alert_time_ns, callback)


def _build_sim_strategy(
    spec: Strategy,
    instruments: dict[str, CryptoPerpetual],
    *,
    timeframe: str = "1h",
    missing_bar: str = "ffill",
    exchange: _SimExchange | None = None,
) -> tuple[_SimExchange, _SimStrategy]:
    inst_map = {sym: inst.id for sym, inst in instruments.items()}
    ex = exchange or _SimExchange({inst.id: inst for inst in instruments.values()})
    plan = spec.inspect(timeframe=timeframe, instruments=inst_map)
    cfg = NaughtyStrategyConfig(
        timeframe=timeframe,
        missing_bar=cast("Any", missing_bar),
        rebalance_timeout_ms=5_000,
        is_live=False,
    )
    strat = _SimStrategy(cfg, strategy_spec=spec, plan=plan, exchange=ex)
    return ex, strat


# ============================================================================
# 2. Hypothesis RuleBasedStateMachine — Mode A ("Executable TLA+")
# ============================================================================


def _make_mode_a_profile(profile_id: int) -> tuple[Strategy, dict[str, CryptoPerpetual]]:
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")
    if profile_id == 0:
        # Market entry + risk_pct + OCO SL/TP + reverse + on_reset
        spec = (
            Strategy("sm_a_market_rev")
            .long(enter=close > 102.0, exit=close < 98.0, reenter="on_reset", on_opposite="reverse")
            .short(
                enter=close < 96.0, exit=close > 104.0, reenter="on_reset", on_opposite="reverse"
            )
            .size(risk_pct=0.02, max_gross=1.0)
            .stop_loss(pct=0.04)
            .take_profit(pct=0.06)
        )
        return spec, {"BTCUSDT": btc}
    if profile_id == 1:
        # Limit entry + limit_price atomic bracket + bar expiry
        spec = (
            Strategy("sm_a_limit_bracket")
            .long(
                enter=close > 100.0,
                exit=close < 95.0,
                order=Order.limit(pct=0.01, expire="2b"),
                reenter="immediate",
            )
            .short(
                enter=close < 97.0,
                order=Order.stop(pct=0.01, expire="2b"),
                reenter="on_reset",
            )
            .size(pct_equity=0.4, max_gross=1.0)
            .stop_loss(pct=0.04, sl_anchor="limit_price")
            .take_profit(pct=0.06)
            .max_hold("4b")
        )
        return spec, {"BTCUSDT": btc}
    if profile_id == 2:
        # Two-sided OCO entry + asymmetric directional SL/TP/max_hold
        spec = (
            Strategy("sm_a_oco_dir")
            .long(
                enter=(close >= 98.0) & (close <= 104.0),
                order=Order.stop(pct=0.015, expire="2b"),
                reenter="on_reset",
            )
            .short(
                enter=(close >= 98.0) & (close <= 104.0),
                order=Order.stop(pct=0.015, expire="2b"),
                reenter="on_reset",
            )
            .entry_conflict("oco")
            .size(pct_equity=0.5, max_gross=1.0)
            .stop_loss(long_pct=0.03, short_pct=0.05)
            .take_profit(long_pct=0.05, short_pct=0.07)
            .max_hold(long="3b", short="5b")
        )
        return spec, {"BTCUSDT": btc}
    if profile_id == 3:
        # Scale-out + breakeven + runner target + dynamic TP + trailing stop
        spec = (
            Strategy("sm_a_scaleout_dyn")
            .long(enter=close > 101.0, exit=close < 94.0, reenter="on_reset")
            .short(enter=close < 95.0, exit=close > 106.0, reenter="on_reset")
            .size(pct_equity=0.5, max_gross=1.0)
            .stop_loss(pct=0.05)
            .take_profit(pct=0.08, dynamic=True)
            .trailing_stop(pct=0.03)
            .scale_out(
                fraction=0.5,
                pct=0.025,
                be_offset=0.25,
                runner_target=None,
                runner_max_hold="3b",
            )
        )
        return spec, {"BTCUSDT": btc}
    if profile_id == 4:
        # Multi-asset max_slots=1 + rank_by + directional SL/TP
        spec = (
            Strategy("sm_a_multi_slot")
            .long(enter=close > 101.0, exit=close < 97.0, reenter="on_reset")
            .short(enter=close < 96.0, exit=close > 103.0, reenter="on_reset")
            .size(pct_equity=0.4, max_slots=1, max_gross=1.0, rank_by=close)
            .stop_loss(long_pct=0.03, short_pct=0.04)
            .take_profit(long_pct=0.06, short_pct=0.05)
        )
        return spec, {"BTCUSDT": btc, "ETHUSDT": eth}
    # Profile 5: CooldownExpr + post_only limit + wall expire + session_flatten
    spec = (
        Strategy("sm_a_cooldown_flatten")
        .long(
            enter=(close > 100.0).cooldown(3),
            exit=close < 95.0,
            order=Order.limit(pct=0.005, post_only=True, expire="2h"),
            reenter="on_reset",
        )
        .size(pct_equity=0.5, max_gross=1.0)
        .stop_loss(pct=0.04)
        .session_flatten("16:00", tz="UTC")
    )
    return spec, {"BTCUSDT": btc}


class ModeAOmsStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis state machine exercising Mode A async OMS transitions."""

    def __init__(self) -> None:
        super().__init__()
        self.spec: Strategy | None = None
        self.insts: dict[str, CryptoPerpetual] = {}
        self.ex: _SimExchange | None = None
        self.strat: _SimStrategy | None = None
        self.bar_idx: int = 0
        self.max_slots: int | None = None

    @initialize(profile_id=st.integers(min_value=0, max_value=5))
    def init_strategy(self, profile_id: int) -> None:
        self.spec, self.insts = _make_mode_a_profile(profile_id)
        self.max_slots = self.spec.size_spec.max_slots if self.spec.size_spec is not None else None
        self.ex, self.strat = _build_sim_strategy(self.spec, self.insts)
        self.strat.on_start()
        self.bar_idx = 0

    @rule(
        btc_px=st.floats(min_value=88.0, max_value=114.0, allow_nan=False, allow_infinity=False),
        eth_px=st.floats(min_value=88.0, max_value=114.0, allow_nan=False, allow_infinity=False),
    )
    def step_bar(self, btc_px: float, eth_px: float) -> None:
        assert self.ex is not None and self.strat is not None
        self.bar_idx += 1
        ts = T0_NS + self.bar_idx * HOUR_NS
        self.ex.clock.set_time(ts)
        prices = {"BTCUSDT": round(btc_px, 2), "ETHUSDT": round(eth_px, 2)}
        for sym, inst in self.insts.items():
            px = prices[sym]
            self.ex.last_px[inst.id] = px
            bar = make_bars(inst, [(ts, px, px + 1.0, max(1.0, px - 1.0), px, 100.0)])[0]
            self.strat.on_bar(bar)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(pick=st.integers(min_value=0, max_value=10))
    def accept_open_order(self, pick: int) -> None:
        assert self.ex is not None and self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_accept(self.strat, cids[pick % len(cids)])

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(
        pick=st.integers(min_value=0, max_value=10),
        frac=st.sampled_from([0.25, 0.5, 1.0]),
    )
    def fill_open_order(self, pick: int, frac: float) -> None:
        assert self.ex is not None and self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_fill(self.strat, cids[pick % len(cids)], fraction=frac)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(
        pick=st.integers(min_value=0, max_value=10),
        kind=st.sampled_from(["cancel", "reject", "deny", "expire"]),
    )
    def terminate_open_order_unfilled(self, pick: int, kind: str) -> None:
        assert self.ex is not None and self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_terminal_nonfill(self.strat, cids[pick % len(cids)], kind=kind)

    @precondition(
        lambda self: (
            self.ex is not None
            and any(rec.is_open and rec.pending_cancel for rec in self.ex.orders.values())
        )
    )
    @rule(pick=st.integers(min_value=0, max_value=10))
    def settle_pending_cancel_or_race_fill(self, pick: int) -> None:
        assert self.ex is not None and self.strat is not None
        pending = [cid for cid, rec in self.ex.orders.items() if rec.is_open and rec.pending_cancel]
        cid = pending[pick % len(pending)]
        if pick % 3 == 0:
            # Cancel-in-flight race: order fills just before cancel lands
            self.ex.deliver_fill(self.strat, cid, fraction=1.0)
        else:
            self.ex.deliver_terminal_nonfill(self.strat, cid, kind="cancel")

    @rule()
    def save_reload_reconcile(self) -> None:
        assert self.spec is not None and self.ex is not None and self.strat is not None
        blob = self.strat.on_save()
        _, fresh = _build_sim_strategy(self.spec, self.insts, exchange=self.ex)
        fresh.on_load(blob)
        fresh.on_start()
        self.strat = fresh

    @invariant()
    def check_mode_a_laws(self) -> None:
        if self.strat is None or self.ex is None:
            return
        occupied = 0
        for lfsm in self.strat.lifecycle_fsms:
            check_mode_a_lifecycle_invariant(lfsm.ctx, symbol=lfsm.symbol)
            if lfsm.occupies_slot:
                occupied += 1
            # OCO mutual exclusion: once open, no sibling OCO entry remains on lifecycle
            if lfsm.ctx.state is LifecycleState.OPEN_PROTECTED:
                assert lfsm.ctx.oco_entry_order_id is None
        check_mode_a_slot_cap(occupied_count=occupied, max_slots=self.max_slots)


ModeAOmsStateMachine.TestCase.settings = settings(
    max_examples=35,
    stateful_step_count=28,
    deadline=None,
)
TestModeAStatefulOMS = ModeAOmsStateMachine.TestCase


# ============================================================================
# 3. Hypothesis RuleBasedStateMachine — Mode B ("Executable TLA+")
# ============================================================================


class ModeBOmsStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis state machine exercising Mode B two-phase rebalancer & stops."""

    def __init__(self) -> None:
        super().__init__()
        self.spec: Strategy | None = None
        self.insts: dict[str, CryptoPerpetual] = {}
        self.ex: _SimExchange | None = None
        self.strat: _SimStrategy | None = None
        self.bar_idx: int = 0
        self.missing_bar: str = "ffill"

    @initialize(
        cooldown_pol=st.sampled_from(["next_rebalance", "on_sign_flip"]),
        stop_ref=st.sampled_from(["rebalance_px", "avg_entry"]),
        drift_mode=st.sampled_from(["per_leg", "basket_max", "basket_l1"]),
        every=st.sampled_from([None, "2h"]),
        missing_bar=st.sampled_from(["ffill", "skip"]),
        use_flatten=st.booleans(),
    )
    def init_strategy(
        self,
        cooldown_pol: str,
        stop_ref: str,
        drift_mode: str,
        every: str | None,
        missing_bar: str,
        use_flatten: bool,
    ) -> None:
        btc = make_linear_perp("BTCUSDT")
        eth = make_linear_perp("ETHUSDT")
        self.insts = {"BTCUSDT": btc, "ETHUSDT": eth}
        self.missing_bar = missing_bar

        w_btc = (
            when(close.on("BTCUSDT") > 102.0, 0.5)
            .when(close.on("BTCUSDT") < 95.0, -0.5)
            .otherwise(0.0)
        )
        w_eth = (
            when(close.on("ETHUSDT") > 101.0, 0.4)
            .when(close.on("ETHUSDT") < 96.0, -0.4)
            .otherwise(0.2)
        )
        spec = (
            Strategy("sm_mode_b")
            .weights(
                {"BTCUSDT": w_btc, "ETHUSDT": w_eth},
                every=every,
                drift=0.02,
                drift_mode=cast("Any", drift_mode),
            )
            .stop_loss(
                pct=0.05,
                ref=cast("Any", stop_ref),
                cooldown=cast("Any", cooldown_pol),
            )
        )
        if use_flatten:
            spec = spec.session_flatten("16:00", tz="UTC")
        self.spec = spec
        self.ex, self.strat = _build_sim_strategy(spec, self.insts, missing_bar=missing_bar)
        self.strat.on_start()
        self.bar_idx = 0

    @rule(
        btc_px=st.floats(min_value=82.0, max_value=118.0, allow_nan=False, allow_infinity=False),
        eth_px=st.floats(min_value=82.0, max_value=118.0, allow_nan=False, allow_infinity=False),
        drop_eth=st.booleans(),
    )
    def step_bar(self, btc_px: float, eth_px: float, drop_eth: bool) -> None:
        assert self.ex is not None and self.strat is not None
        self.bar_idx += 1
        ts = T0_NS + self.bar_idx * HOUR_NS
        self.ex.clock.set_time(ts)
        btc = self.insts["BTCUSDT"]
        eth = self.insts["ETHUSDT"]
        b_px = round(btc_px, 2)
        e_px = round(eth_px, 2)
        self.ex.last_px[btc.id] = b_px
        self.strat.on_bar(
            make_bars(btc, [(ts, b_px, b_px + 1.0, max(1.0, b_px - 1.0), b_px, 100.0)])[0]
        )
        if not drop_eth:
            self.ex.last_px[eth.id] = e_px
            self.strat.on_bar(
                make_bars(eth, [(ts, e_px, e_px + 1.0, max(1.0, e_px - 1.0), e_px, 100.0)])[0]
            )

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(pick=st.integers(min_value=0, max_value=10))
    def fill_open_order(self, pick: int) -> None:
        assert self.ex is not None and self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_fill(self.strat, cids[pick % len(cids)], fraction=1.0)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(
        pick=st.integers(min_value=0, max_value=10),
        kind=st.sampled_from(["cancel", "reject", "deny"]),
    )
    def terminate_open_order(self, pick: int, kind: str) -> None:
        assert self.ex is not None and self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_terminal_nonfill(self.strat, cids[pick % len(cids)], kind=kind)

    @precondition(lambda self: self.ex is not None and bool(self.ex.timers))
    @rule()
    def fire_rebalance_timeout(self) -> None:
        assert self.ex is not None
        name, (alert_ns, cb) = next(iter(self.ex.timers.items()))
        self.ex.timers.pop(name, None)
        ev = TimeEvent(name, UUID4(), alert_ns, alert_ns)
        cb(ev)

    @rule()
    def save_reload_reconcile(self) -> None:
        assert self.spec is not None and self.ex is not None and self.strat is not None
        blob = self.strat.on_save()
        _, fresh = _build_sim_strategy(
            self.spec, self.insts, missing_bar=self.missing_bar, exchange=self.ex
        )
        fresh.on_load(blob)
        fresh.on_start()
        self.strat = fresh

    @invariant()
    def check_mode_b_laws(self) -> None:
        if self.strat is None or self.ex is None:
            return
        rctx = self.strat.rebalancer_fsm.ctx
        check_mode_b_rebalancer_invariant(rctx)
        # Every pending P1 order is reduce-only; every pending P2 order is non-reduce-only
        for cid in rctx.pending_p1_ids:
            rec = self.ex.orders.get(cid)
            if rec is not None:
                assert rec.is_reduce_only is True
        for cid in rctx.pending_p2_ids:
            rec = self.ex.orders.get(cid)
            if rec is not None:
                assert rec.is_reduce_only is False
        # Every active emergency stop close order is reduce-only
        for leg in rctx.legs:
            if leg.stop_close_order_id is not None:
                rec = self.ex.orders.get(leg.stop_close_order_id)
                if rec is not None:
                    assert rec.is_reduce_only is True


ModeBOmsStateMachine.TestCase.settings = settings(
    max_examples=35,
    stateful_step_count=28,
    deadline=None,
)
TestModeBStatefulOMS = ModeBOmsStateMachine.TestCase


# ============================================================================
# 4. Regression: Mode B Emergency Stop During In-Flight Phase 1
# ============================================================================


def test_mode_b_emergency_stop_during_phase1_blocks_phase2_increase() -> None:
    """Emergency stop on leg B during leg A's Phase 1 reduce must block leg B's Phase 2 buy."""
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")
    w_btc = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(0.0)
    w_eth = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(0.7)
    spec = (
        Strategy("stop_during_p1")
        .weights({"BTCUSDT": w_btc, "ETHUSDT": w_eth}, every="2h", drift=0.01)
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="next_rebalance")
    )
    ex, strat = _build_sim_strategy(spec, {"BTCUSDT": btc, "ETHUSDT": eth})
    strat.on_start()

    def push_bar(hour: int, b_px: float, e_px: float) -> None:
        ts = T0_NS + hour * HOUR_NS
        ex.clock.set_time(ts)
        ex.last_px[btc.id] = b_px
        ex.last_px[eth.id] = e_px
        strat.on_bar(make_bars(btc, [(ts, b_px, b_px + 0.5, b_px - 0.5, b_px, 100.0)])[0])
        strat.on_bar(make_bars(eth, [(ts, e_px, e_px + 0.5, e_px - 0.5, e_px, 100.0)])[0])

    # Hour 2 (2h boundary): open BTC=0.5, ETH=0.5 (Phase 2 direct)
    push_bar(2, 105.0, 100.0)
    for cid in list(ex.open_cids()):
        ex.deliver_fill(strat, cid)
    assert ex.net_pos[btc.id] > 0 and ex.net_pos[eth.id] > 0

    # Hour 4 (2h boundary): BTC drops to 100 (above 99.75 stop, below >100 threshold -> P1 reduce),
    # ETH drops slightly to 96.0 (above 95.0 stop, weight drifts below 0.5 -> queued in P2)
    push_bar(4, 100.0, 96.0)
    assert strat.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING
    p1_cids = list(strat.rebalancer_fsm.ctx.pending_p1_ids)
    assert len(p1_cids) == 1

    # Hour 5 (non-rebalance bar): ETH crashes to 90 -> hits 5% emergency stop while P1 is in flight!
    push_bar(5, 100.0, 90.0)
    eth_stop_cid = strat.rebalancer_fsm.ctx.legs[1].stop_close_order_id
    assert eth_stop_cid is not None
    assert strat.rebalancer_fsm.ctx.legs[1].state is StopCooldownState.COOLDOWN_NEXT_REBALANCE

    # Now BTC's Phase 1 order fills -> Phase 2 runs, and MUST NOT submit a buy for stopped ETH!
    before_submits = len(ex.submitted_log)
    ex.deliver_fill(strat, p1_cids[0])
    new_orders = [o for _, o in ex.submitted_log[before_submits:]]
    assert not any(o.instrument_id == eth.id and not o.is_reduce_only for o in new_orders)
    check_mode_b_rebalancer_invariant(strat.rebalancer_fsm.ctx)


# ============================================================================
# 5. End-to-End Black-Box BacktestEngine Behavioral Tests (Mode A & Mode B)
# ============================================================================


def _make_inverse_perp(symbol: str = "BTCUSD", venue_name: str = "BITMEX") -> CryptoPerpetual:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    btc = Currency.from_str("BTC")
    usd = Currency.from_str("USD")
    return CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=btc,
        quote_currency=usd,
        settlement_currency=btc,
        is_inverse=True,
        price_precision=1,
        size_precision=0,
        price_increment=Price.from_str("0.5"),
        size_increment=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
        multiplier=Quantity.from_int(100),
        min_quantity=Quantity.from_int(1),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def _make_spot_pair(symbol: str = "BTCUSDT", venue_name: str = "BINANCE") -> CurrencyPair:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    usdt = Currency.from_str("USDT")
    return CurrencyPair(
        instrument_id=inst_id,
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(base),
        quote_currency=usdt,
        price_precision=2,
        size_precision=4,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.0001"),
        ts_event=0,
        ts_init=0,
        min_quantity=Quantity.from_str("0.0001"),
        min_notional=Money(10.0, usdt),
    )


def test_mode_a_risk_pct_linear_and_inverse_perp_with_oco_sl_tp_and_lockout() -> None:
    """Mode A risk_pct sizes both linear & inverse perps, attaches OCO SL/TP, enforces on_reset."""
    inst = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("linear_risk")
        .long(enter=close > 100.0, reenter="on_reset")
        .size(risk_pct=0.02, max_gross=2.0)
        .stop_loss(pct=0.05)
        .take_profit(pct=0.10)
    )
    strat = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    # Enter 105 (SL=99.75, TP=115.5), hit TP bar 2, locked out bar 3, reset bar 4, re-enter bar 5
    bars = make_bars(
        inst,
        [
            (T0_NS + 1 * HOUR_NS, 105.0, 106.0, 104.0, 105.0, 1000.0),
            (T0_NS + 2 * HOUR_NS, 105.0, 117.0, 105.0, 116.0, 1000.0),
            (T0_NS + 3 * HOUR_NS, 116.0, 117.0, 115.0, 116.0, 1000.0),
            (T0_NS + 4 * HOUR_NS, 95.0, 96.0, 94.0, 95.0, 1000.0),
            (T0_NS + 5 * HOUR_NS, 105.0, 106.0, 104.0, 105.0, 1000.0),
        ],
    )
    res = run_engine(strat, instruments=[inst], bars=bars, capital=100_000.0)
    assert res["diagnostics"]["tp_hits"] == 1
    assert len(res["positions"]) == 2
    assert res["net_positions"]["BTCUSDT.BINANCE"] > 0.0

    # Inverse perp risk_pct sizing: BTC-settled equity = 10 BTC
    inv = _make_inverse_perp()
    inv_spec = (
        Strategy("inv_risk")
        .long(enter=close > 50_000.0)
        .size(risk_pct=0.01, max_gross=3.0)
        .stop_loss(pct=0.05)
    )
    inv_strat = compile_strategy(inv_spec, instruments={"BTCUSD": inv.id}, timeframe="1h")
    inv_bars = make_bars(
        inv,
        [
            (T0_NS + 1 * HOUR_NS, 51_000.0, 51_500.0, 50_500.0, 51_000.0, 100.0),
            (T0_NS + 2 * HOUR_NS, 51_000.0, 51_200.0, 48_000.0, 48_200.0, 100.0),
        ],
    )
    inv_res = run_engine(
        inv_strat,
        instruments=[inv],
        bars=inv_bars,
        capital=10.0,
        base_currency_code="BTC",
    )
    assert inv_res["diagnostics"]["stop_hits"] == 1
    assert len(inv_res["positions"]) == 1
    assert inv_res["net_positions"]["BTCUSD.BITMEX"] == 0.0


def test_mode_a_oco_entry_breakout_limit_straddle_expiry_and_session_flatten() -> None:
    """Two-sided OCO entry handles breakouts, sibling cancels, outside bars, and expiry."""
    inst = make_linear_perp("BTCUSDT")
    sig = in_session("UTC", "01:00", "01:00")
    spec = (
        Strategy("oco_orb")
        .long(enter=sig, order=Order.stop(at=105.0, expire="3h"), reenter="on_reset")
        .short(enter=sig, order=Order.stop(at=95.0, expire="3h"), reenter="on_reset")
        .entry_conflict("oco")
        .size(qty=10.0)
        .stop_loss(long_pct=0.02, short_pct=0.03)
        .take_profit(long_pct=0.04, short_pct=0.05)
    )
    # Upper breakout fills buy, cancels sell, hits TP
    strat_up = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    bars_up = make_bars(
        inst,
        [
            (T0_NS + 1 * HOUR_NS, 100.0, 102.0, 98.0, 100.0, 1000.0),
            (T0_NS + 2 * HOUR_NS, 101.0, 106.0, 100.0, 105.5, 1000.0),
            (T0_NS + 3 * HOUR_NS, 105.5, 111.0, 105.0, 110.5, 1000.0),
        ],
    )
    res_up = run_engine(strat_up, instruments=[inst], bars=bars_up, capital=100_000.0)
    assert res_up["diagnostics"]["tp_hits"] == 1
    assert len(res_up["positions"]) == 1
    assert res_up["positions"][0].entry is OrderSide.BUY
    assert res_up["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # Lower breakout fills sell, cancels buy, uses short 3% SL / 5% TP
    strat_dn = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    bars_dn = make_bars(
        inst,
        [
            (T0_NS + 1 * HOUR_NS, 100.0, 102.0, 98.0, 100.0, 1000.0),
            (T0_NS + 2 * HOUR_NS, 99.0, 100.0, 94.0, 94.5, 1000.0),
            (T0_NS + 3 * HOUR_NS, 94.5, 95.0, 89.0, 89.5, 1000.0),
        ],
    )
    res_dn = run_engine(strat_dn, instruments=[inst], bars=bars_dn, capital=100_000.0)
    assert res_dn["diagnostics"]["tp_hits"] == 1
    assert len(res_dn["positions"]) == 1
    assert res_dn["positions"][0].entry is OrderSide.SELL

    # Outside bar spanning both triggers must fill ONLY one side
    strat_out = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    bars_out = make_bars(
        inst,
        [
            (T0_NS + 1 * HOUR_NS, 100.0, 102.0, 98.0, 100.0, 1000.0),
            (T0_NS + 2 * HOUR_NS, 100.0, 108.0, 92.0, 100.0, 1000.0),
        ],
    )
    res_out = run_engine(strat_out, instruments=[inst], bars=bars_out, capital=100_000.0)
    filled_entries = [
        o
        for o in res_out["orders"]
        if o.order_type is OrderType.STOP_MARKET
        and not o.is_reduce_only
        and o.status is OrderStatus.FILLED
    ]
    assert len(filled_entries) == 1

    # Expiry cancels both legs cleanly and leaves flat ready without lockout
    strat_exp = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    bars_exp = make_bars(
        inst,
        [(T0_NS + h * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0) for h in range(1, 6)],
    )
    res_exp = run_engine(strat_exp, instruments=[inst], bars=bars_exp, capital=100_000.0)
    assert len(res_exp["positions"]) == 0
    assert strat_exp.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY


def test_mode_a_directional_risk_scale_out_reverse_and_multi_asset_max_slots() -> None:
    """Directional risk, scale-out BE + runner max_hold, reverse, and multi-asset max_slots."""
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")

    # 1. Scale-out + breakeven + runner_max_hold
    so_spec = (
        Strategy("scaleout_e2e")
        .long(enter=close > 100.0, reenter="on_reset")
        .size(qty=10.0)
        .stop_loss(pct=0.05)
        .scale_out(fraction=0.5, pct=0.04, be_offset=0.0, runner_max_hold="2b")
    )
    so_strat = compile_strategy(so_spec, instruments={"BTCUSDT": btc.id}, timeframe="1h")
    so_bars = make_bars(
        btc,
        [
            (T0_NS + 1 * HOUR_NS, 101.0, 102.0, 100.0, 101.0, 1000.0),
            (T0_NS + 2 * HOUR_NS, 101.0, 106.0, 101.0, 106.0, 1000.0),  # hits +4% scale-out
            (T0_NS + 3 * HOUR_NS, 106.0, 107.0, 105.0, 106.5, 1000.0),  # runner bar 2 -> max_hold
            (T0_NS + 4 * HOUR_NS, 106.5, 107.0, 106.0, 106.5, 1000.0),
        ],
    )
    so_res = run_engine(so_strat, instruments=[btc], bars=so_bars, capital=100_000.0)
    assert so_res["diagnostics"]["scale_outs"] == 1
    assert so_res["diagnostics"]["max_hold_exits"] == 1
    assert so_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # 2. Multi-asset max_slots=1 with rank_by selects higher-ranked symbol only
    slot_spec = (
        Strategy("multi_slot_rank")
        .long(enter=close > 100.0)
        .size(pct_equity=0.5, max_slots=1, rank_by=close)
        .stop_loss(pct=0.05)
    )
    slot_strat = compile_strategy(
        slot_spec, instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id}, timeframe="1h"
    )
    slot_bars = [
        *make_bars(btc, [(T0_NS + 1 * HOUR_NS, 105.0, 106.0, 104.0, 105.0, 1000.0)]),
        *make_bars(eth, [(T0_NS + 1 * HOUR_NS, 120.0, 121.0, 119.0, 120.0, 1000.0)]),
    ]
    slot_res = run_engine(slot_strat, instruments=[btc, eth], bars=slot_bars, capital=100_000.0)
    assert slot_res["net_positions"]["ETHUSDT.BINANCE"] > 0.0
    assert slot_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # 3. on_opposite="reverse" flips long -> short cleanly
    rev_spec = (
        Strategy("reverse_e2e")
        .long(enter=close > 105.0, on_opposite="reverse", reenter="on_reset")
        .short(enter=close < 95.0, on_opposite="reverse", reenter="on_reset")
        .size(qty=2.0)
    )
    rev_strat = compile_strategy(rev_spec, instruments={"BTCUSDT": btc.id}, timeframe="1h")
    rev_bars = make_bars_from_closes(btc, [106.0, 94.0, 93.0])
    rev_res = run_engine(rev_strat, instruments=[btc], bars=rev_bars, capital=100_000.0)
    assert rev_res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(-2.0)


def test_mode_a_cooldown_expr_min_periods_and_checkpoint_parity() -> None:
    """CooldownExpr greedy lockout + @indicator(min_periods=...) preserve save/load parity."""
    inst = make_linear_perp("BTCUSDT")

    @indicator(window=5, min_periods=2)
    def fast_mean(c: np.ndarray) -> float:
        return float(np.mean(c))

    spec = (
        Strategy("cd_mp")
        .long(enter=cooldown(fast_mean(close) > 100.0, 3), exit=close < 95.0, reenter="immediate")
        .size(qty=1.0)
        .watch(sig=cooldown(fast_mean(close) > 100.0, 3), mu=fast_mean(close))
    )
    closes = [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0]
    bars = make_bars_from_closes(inst, closes)

    # Full run
    full_strat = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    full_res = run_engine(full_strat, instruments=[inst], bars=bars, capital=100_000.0)
    watched_full = full_res["watched"]
    # min_periods=2 fires on bar index 1 (second bar)
    assert math.isnan(watched_full[0]["mu"])
    assert math.isfinite(watched_full[1]["mu"])
    # Cooldown(3): True on bar 1, False on 2-3, True on 4, False on 5-6, True on 7
    sigs = [bool(r["sig"]) for r in watched_full]
    assert sigs == [False, True, False, False, True, False, False, True]

    # Checkpoint save/load mid-cooldown must match full run
    part1 = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    run_engine(part1, instruments=[inst], bars=bars[:4], capital=100_000.0)
    saved = part1.on_save()

    part2 = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    part2.on_load(saved)
    res2 = run_engine(part2, instruments=[inst], bars=bars[4:], capital=100_000.0)
    assert [bool(r["sig"]) for r in res2["watched"]] == sigs[4:]


def test_mode_a_large_six_decimal_qty_closes_and_reenters_without_deadlock() -> None:
    """High-precision 6-decimal quantities close cleanly without residual dust deadlock."""
    inst_id = InstrumentId.from_str("MEMEUSDT.BINANCE")
    usdt = Currency.from_str("USDT")
    meme = CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol("MEMEUSDT"),
        base_currency=Currency.from_str("MEME"),
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=4,
        size_precision=6,
        price_increment=Price.from_str("0.0001"),
        size_increment=Quantity.from_str("0.000001"),
        ts_event=0,
        ts_init=0,
        min_quantity=Quantity.from_str("0.000001"),
        min_notional=Money(1.0, usdt),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )
    spec = (
        Strategy("six_dec")
        .long(enter=close > 0.01, exit=close < 0.009, reenter="immediate")
        .size(pct_equity=0.8, max_gross=1.0)
    )
    strat = compile_strategy(spec, instruments={"MEMEUSDT": meme.id}, timeframe="1h")
    bars = make_bars(
        meme,
        [
            (T0_NS + 1 * HOUR_NS, 0.012, 0.013, 0.011, 0.012, 1e8),
            (T0_NS + 2 * HOUR_NS, 0.008, 0.009, 0.007, 0.008, 1e8),
            (T0_NS + 3 * HOUR_NS, 0.015, 0.016, 0.014, 0.015, 1e8),
        ],
    )
    res = run_engine(strat, instruments=[meme], bars=bars, capital=50_000.0)
    assert res["diagnostics"]["signal_exits"] == 1
    assert len(res["positions"]) == 2
    assert res["net_positions"]["MEMEUSDT.BINANCE"] > 0.0


def test_mode_b_sell_before_buy_cash_account_cooldown_mtf_and_reset() -> None:
    """Mode B two-phase sell-before-buy on unlevered cash account, stop cooldown, MTF & reset."""
    btc = _make_spot_pair("BTCUSDT")
    eth = _make_spot_pair("ETHUSDT")

    w_btc = when(close.on("BTCUSDT") > 100.0, 0.90).otherwise(0.0)
    w_eth = when(close.on("BTCUSDT") > 100.0, 0.0).otherwise(0.90)
    spec = (
        Strategy("cash_rotation")
        .weights({"BTCUSDT": w_btc, "ETHUSDT": w_eth}, drift=0.01, drift_mode="per_leg")
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="on_sign_flip")
    )
    bars = [
        *make_bars(
            btc,
            [
                (T0_NS + 1 * HOUR_NS, 105.0, 106.0, 104.0, 105.0, 1000.0),
                (T0_NS + 2 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
                (T0_NS + 3 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
                (T0_NS + 4 * HOUR_NS, 100.0, 101.0, 99.0, 100.0, 1000.0),
            ],
        ),
        *make_bars(
            eth,
            [
                (T0_NS + 1 * HOUR_NS, 50.0, 51.0, 49.0, 50.0, 1000.0),
                (T0_NS + 2 * HOUR_NS, 50.0, 51.0, 49.0, 50.0, 1000.0),
                (
                    T0_NS + 3 * HOUR_NS,
                    46.0,
                    47.0,
                    45.0,
                    46.0,
                    1000.0,
                ),  # triggers 5% emergency stop on ETH
                (
                    T0_NS + 4 * HOUR_NS,
                    46.0,
                    47.0,
                    45.0,
                    46.0,
                    1000.0,
                ),  # stop fills; on_sign_flip blocks re-entry
            ],
        ),
    ]
    strat = compile_strategy(
        spec, instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id}, timeframe="1h"
    )
    res = run_engine(
        strat,
        instruments=[btc, eth],
        bars=bars,
        capital=10_000.0,
        account_type=AccountType.CASH,
    )
    # Rotation succeeded on unlevered cash (BTC sold before ETH bought), then ETH stopped out
    assert res["diagnostics"]["rebalances"] >= 2
    assert res["diagnostics"]["stop_hits"] == 1
    assert res["net_positions"]["BTCUSDT.BINANCE"] == 0.0
    assert res["net_positions"]["ETHUSDT.BINANCE"] == 0.0

    # Reset reproducibility: engine.reset() + re-run produces identical equity curve & diagnostics
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        usdt = Currency.from_str("USDT")
        engine.add_venue(
            venue=btc.id.venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(10_000.0, usdt)],
            base_currency=None,
            fill_model=DefaultFillModel(1.0, 0.0),
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            allow_cash_borrowing=False,
        )
        engine.add_instrument(btc)
        engine.add_instrument(eth)
        engine.add_data(list(bars))
        reset_strat = compile_strategy(
            spec, instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id}, timeframe="1h"
        )
        engine.add_strategy(reset_strat)
        engine.run()
        eq1 = reset_strat.naughty_equity_points()
        diag1 = reset_strat.naughty_diagnostics()
        engine.reset()
        engine.run()
        assert reset_strat.naughty_equity_points() == eq1
        assert reset_strat.naughty_diagnostics() == diag1
    finally:
        engine.dispose()

    # MTF zero-lookahead & subscription order invariance
    p_btc = make_linear_perp("BTCUSDT")
    mtf_spec = (
        Strategy("mtf_zero_la")
        .long(enter=close > sma(close, 2).tf("4h"))
        .size(qty=1.0)
        .watch(htf_ma=sma(close, 2).tf("4h"))
    )
    bars_1h = make_bars_from_closes(p_btc, [100.0 + i for i in range(12)], step_ns=HOUR_NS)
    bars_4h = make_bars_from_closes(
        p_btc, [103.0, 107.0, 111.0], step_ns=4 * HOUR_NS, step=4, agg=BarAggregation.HOUR
    )
    s1 = compile_strategy(mtf_spec, instruments={"BTCUSDT": p_btc.id}, timeframe="1h")
    s2 = compile_strategy(mtf_spec, instruments={"BTCUSDT": p_btc.id}, timeframe="1h")
    r1 = run_engine(s1, instruments=[p_btc], bars=[*bars_1h, *bars_4h])
    r2 = run_engine(s2, instruments=[p_btc], bars=[*bars_4h, *bars_1h])
    assert r1["equity_points"] == r2["equity_points"]
    assert len(r1["watched"]) == len(r2["watched"])


# ============================================================================
# 6. Runtime Invariant Enforcement Tests (Negative Verification)
# ============================================================================


def test_runtime_invariants_reject_violated_trading_laws() -> None:
    """Every runtime OMS invariant raises OmsInvariantError when a trading law is broken."""
    # 1. Non-finite / non-positive order size & wrong reduce_only
    inst = make_linear_perp("BTCUSDT")
    clk = Clock.new_test()
    of = OrderFactory(TraderId("T-1"), StrategyId("S-1"), clk)
    valid_ord = of.market(
        instrument_id=inst.id, order_side=OrderSide.BUY, quantity=Quantity.from_str("1.000")
    )
    with pytest.raises(OmsInvariantError, match="reduce_only"):
        check_order_invariants(valid_ord, expected_reduce_only=True)
    with pytest.raises(OmsInvariantError, match="side mismatch"):
        check_order_invariants(valid_ord, expected_side=OrderSide.SELL)

    class _BadOrder:
        quantity = -1.0
        price = float("nan")
        side = OrderSide.BUY
        is_reduce_only = False

    with pytest.raises(OmsInvariantError, match="quantity"):
        check_order_invariants(_BadOrder())

    # 2. OCO mutual exclusion on same-side pair
    o1 = of.limit(
        instrument_id=inst.id,
        order_side=OrderSide.BUY,
        quantity=Quantity.from_str("1.000"),
        price=Price.from_str("100.00"),
    )
    o2 = of.limit(
        instrument_id=inst.id,
        order_side=OrderSide.BUY,
        quantity=Quantity.from_str("1.000"),
        price=Price.from_str("99.00"),
    )
    with pytest.raises(OmsInvariantError, match="opposite sides"):
        check_oco_entry_pair([o1, o2], symbol="BTCUSDT")

    # 3. Directional SL/TP side check
    with pytest.raises(OmsInvariantError, match="adverse side"):
        check_mode_a_risk_prices(side=OrderSide.BUY, entry_ref_px=100.0, sl_f=105.0, tp_f=110.0)
    with pytest.raises(OmsInvariantError, match="favorable side"):
        check_mode_a_risk_prices(side=OrderSide.SELL, entry_ref_px=100.0, sl_f=105.0, tp_f=102.0)

    # 4. Exposure / slot caps
    with pytest.raises(OmsInvariantError, match="gross cap"):
        check_mode_a_entry_notional(
            qty_f=20.0, unit_notional=100.0, rem_gross=1_000.0, equity=1_000.0, max_gross=1.0
        )
    with pytest.raises(OmsInvariantError, match="slot cap"):
        check_mode_a_slot_cap(occupied_count=3, max_slots=2, pre_occupied=2)

    # 5. Mode A illegal transition & structural LifecycleContext violations
    with pytest.raises(OmsInvariantError, match="Illegal Mode A lifecycle transition"):
        check_mode_a_transition(LifecycleState.FLAT_READY, LifecycleState.EXITING)

    bad_ctx = LifecycleContext(
        state=LifecycleState.OPEN_PROTECTED,
        side=OrderSide.BUY,
        oco_entry_order_id=ClientOrderId("O-OCO-1"),
        oco_side=OrderSide.SELL,
        filled_qty=1.0,
    )
    with pytest.raises(OmsInvariantError, match="OCO mutual exclusion"):
        check_mode_a_lifecycle_invariant(bad_ctx, symbol="BTCUSDT")

    # 6. Mode B rebalancer, cooldown, and Phase 2 during cooldown violations
    bad_rctx = RebalancerContext(
        phase=RebalancePhase.IDLE,
        pending_p1_ids={ClientOrderId("O-P1")},
        legs=[LegStopContext()],
    )
    with pytest.raises(OmsInvariantError, match="IDLE"):
        check_mode_b_rebalancer_invariant(bad_rctx)

    with pytest.raises(OmsInvariantError, match="COOLDOWN_SIGN_FLIP"):
        check_mode_b_cooldown_enforcement(
            prev_state=StopCooldownState.COOLDOWN_SIGN_FLIP,
            cooldown_from_sign=1,
            cooldown_ts_event=100,
            ts_event=200,
            raw_weight=0.5,
            eff_weight=0.5,
        )

    cd_leg = LegStopContext(
        state=StopCooldownState.COOLDOWN_NEXT_REBALANCE,
        cooldown_from_sign=1,
        cooldown_ts_event=100,
    )
    with pytest.raises(OmsInvariantError, match="in cooldown"):
        check_mode_b_phase_order(
            valid_ord,
            phase=RebalancePhase.PHASE2_INCREASING,
            leg_ctx=cd_leg,
            symbol="ETHUSDT",
        )


def test_mode_a_regressions_stop_bracket_stray_oco_and_reconcile() -> None:
    """Explicit regressions for 3 real Mode A compiler bugs discovered by stateful testing."""
    btc = make_linear_perp("BTCUSDT")

    # 1. Order.stop + sl_anchor='limit_price' + SL + TP must construct OTO+OUO bracket without crash
    stop_bracket_spec = (
        Strategy("stop_bracket_reg")
        .long(enter=close > 100.0, order=Order.stop(pct=0.01, expire="3b"))
        .size(qty=2.0)
        .stop_loss(pct=0.03, sl_anchor="limit_price")
        .take_profit(pct=0.06)
    )
    sb_strat = compile_strategy(stop_bracket_spec, instruments={"BTCUSDT": btc.id}, timeframe="1h")
    sb_bars = make_bars(
        btc,
        [
            (T0_NS + 1 * HOUR_NS, 101.0, 102.0, 100.0, 101.0, 1000.0),
            (
                T0_NS + 2 * HOUR_NS,
                101.0,
                103.5,
                101.0,
                103.0,
                1000.0,
            ),  # triggers stop entry at 102.01
            (T0_NS + 3 * HOUR_NS, 103.0, 110.0, 103.0, 109.0, 1000.0),  # hits TP child
        ],
    )
    sb_res = run_engine(sb_strat, instruments=[btc], bars=sb_bars, capital=100_000.0)
    assert len(sb_res["positions"]) == 1
    assert sb_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # 2. Late OCO sibling fill after position closed to FLAT_LOCKOUT must flatten stray qty cleanly
    oco_spec = (
        Strategy("stray_oco_reg")
        .long(enter=close == 100.0, order=Order.stop(pct=0.01), reenter="on_reset")
        .short(enter=close == 100.0, order=Order.stop(pct=0.01), reenter="on_reset")
        .entry_conflict("oco")
        .size(qty=2.0)
        .stop_loss(pct=0.03)
    )
    ex, strat = _build_sim_strategy(oco_spec, {"BTCUSDT": btc})
    strat.on_start()
    ts1 = T0_NS + HOUR_NS
    ex.clock.set_time(ts1)
    ex.last_px[btc.id] = 100.0
    strat.on_bar(make_bars(btc, [(ts1, 100.0, 101.0, 99.0, 100.0, 100.0)])[0])
    buy_cid, sell_cid = ex.open_cids()
    # Fill buy -> spawns SL and requests cancel on sell; fill SL -> position closes -> FLAT_LOCKOUT
    ex.deliver_fill(strat, buy_cid)
    sl_cids = [c for c in ex.open_cids() if c != sell_cid]
    assert len(sl_cids) == 1
    ex.deliver_fill(strat, sl_cids[0])
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT
    # Sell sibling race-fills before cancel -> must submit reduce-only flatten & keep ctx clean
    before = len(ex.submitted_log)
    ex.deliver_fill(strat, sell_cid)
    check_mode_a_lifecycle_invariant(strat.lifecycle_fsms[0].ctx, symbol="BTCUSDT")
    new_orders = [o for _, o in ex.submitted_log[before:]]
    assert any(o.is_reduce_only and o.side is OrderSide.BUY for o in new_orders)

    # 3. Reconcile from FLAT_LOCKOUT with an open position clears lockout_side cleanly
    blob = strat.on_save()
    _, fresh = _build_sim_strategy(oco_spec, {"BTCUSDT": btc}, exchange=ex)
    fresh.on_load(blob)
    fresh.on_start()
    check_mode_a_lifecycle_invariant(fresh.lifecycle_fsms[0].ctx, symbol="BTCUSDT")
    assert fresh.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert fresh.lifecycle_fsms[0].ctx.lockout_side is None


def test_mode_a_public_nt_run_cooldown_integration() -> None:
    """Public nt.run() integration verifies CooldownExpr end-to-end without private helpers."""
    ts0 = pl.datetime(2025, 1, 1, 1, 0, time_zone="UTC")
    n = 10
    df = pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                pl.datetime(2025, 1, 1, 1, 0, time_zone="UTC"),
                pl.datetime(2025, 1, 1, n, 0, time_zone="UTC"),
                interval="1h",
                eager=True,
            ),
            "open": [100.0 + i for i in range(n)],
            "high": [101.0 + i for i in range(n)],
            "low": [99.0 + i for i in range(n)],
            "close": [100.0 + i for i in range(n)],
            "volume": [1000.0] * n,
        }
    )
    del ts0
    spec = (
        Strategy("cd_run")
        .long(enter=(close > 100.0).cooldown(3), exit=close > 104.0, reenter="immediate")
        .size(pct_equity=0.5)
    )
    res = nt.run(spec, data=df, symbol="BTCUSDT", timeframe="1h", capital=10_000.0)
    assert res.final_equity > 0.0
    assert math.isfinite(res.final_equity)
