"""Executable-TLA+ Hypothesis stateful OMS tests and black-box BacktestEngine OMS behaviors."""

import math
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, Decimal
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
    OrderListId,
    OrderRejected,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionId,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TimeInForce,
    TradeId,
    TraderId,
    Venue,
    VenueOrderId,
)

import naughty as nt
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
from naughty.compiler._primitives import _build_inst_meta, _quantize_qty_down
from naughty.compiler.invariants import (
    OmsInvariantError,
    check_mode_a_entry_notional,
    check_mode_a_lifecycle_invariant,
    check_mode_a_risk_prices,
    check_mode_a_slot_cap,
    check_mode_a_transition,
    check_mode_b_cooldown_enforcement,
    check_mode_b_leg_invariant,
    check_mode_b_phase_invariant,
    check_mode_b_phase_order,
    check_mode_b_rebalancer_invariant,
    check_oco_entry_pair,
    check_order_invariants,
)
from naughty.compiler.lifecycle import LifecycleContext
from naughty.compiler.rebalancer import LegStopContext, RebalancerContext
from naughty.expr import close, cooldown, in_session, when
from naughty.runner.venues import resolve_venue_spec
from naughty.strategy import Order, Strategy
from naughty.streams import AdapterDataBundle
from naughty.ta import indicator, sma

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# 1. Public-API Async Simulated Exchange Harness for Stateful OMS Verification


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
        return Quantity.from_decimal_dp(max(Decimal(0), self.quantity - self.filled_qty), 3)


@dataclass
class _SimPosEvent:
    instrument_id: InstrumentId
    avg_px_open: float
    ts_event: int
    ts_opened: int
    signed_qty: float = 0.0


class _SimAccount:
    def __init__(self, ccy: Currency, cash_fn: Callable[[], float]) -> None:
        self.base_currency = self._ccy = ccy
        self._cash_fn = cash_fn

    def is_cash_account(self) -> bool:
        return False

    def currencies(self) -> list[Currency]:
        return [self._ccy]

    def balance_total(self, ccy: Currency) -> Money:
        return Money(max(0.0, self._cash_fn()), ccy)


class _SimOrderView:
    """Thin read-only view matching Nautilus Order attributes used by NaughtyStrategy."""

    __slots__ = ("_rec",)

    def __init__(self, rec: _SimOrderRecord) -> None:
        self._rec = rec

    @property
    def client_order_id(self) -> ClientOrderId:
        return self._rec.cid

    @property
    def quantity(self) -> Quantity:
        return Quantity.from_decimal_dp(self._rec.quantity, 3)

    @property
    def price(self) -> Price | None:
        return None if self._rec.price is None else Price.from_str(f"{self._rec.price:.2f}")

    @property
    def trigger_price(self) -> Price | None:
        return (
            None
            if self._rec.trigger_price is None
            else Price.from_str(f"{self._rec.trigger_price:.2f}")
        )

    @property
    def is_closed(self) -> bool:
        return not self._rec.is_open

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rec, name)


class _SimCache:
    def __init__(self, ex: _SimExchange) -> None:
        self._ex = ex

    def instrument(self, iid: InstrumentId) -> Any | None:
        return self._ex.instruments.get(iid)

    def order(self, cid: ClientOrderId) -> Any | None:
        rec = self._ex.orders.get(cid)
        return None if rec is None else _SimOrderView(rec)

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
        now_ns = int(self._ex.clock.timestamp_ns())
        return [
            _SimPosEvent(
                instrument_id=iid,
                avg_px_open=self._ex.avg_entry.get(iid, self._ex.last_px[iid]),
                ts_event=now_ns,
                ts_opened=self._ex.pos_opened_ts.get(iid, now_ns),
            )
            for iid, qty in self._ex.net_pos.items()
            if (instrument_id is None or iid == instrument_id) and abs(float(qty)) > 1e-12
        ]

    def price(self, iid: InstrumentId, _price_type: Any = None) -> Price | None:
        px = self._ex.last_px.get(iid)
        if px is None or not math.isfinite(px) or px <= 0.0:
            return None
        return self._ex.instruments[iid].make_price(px)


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
        unreal = sum(
            float(qty) * (self.last_px[iid] - self.avg_entry.get(iid, self.last_px[iid]))
            for iid, qty in self.net_pos.items()
            if abs(float(qty)) > 1e-12
        )
        return self.cash + unreal

    def open_cids(self) -> list[ClientOrderId]:
        return [cid for cid, rec in self.orders.items() if rec.is_open]

    def orders_since(self, mark: int) -> list[Any]:
        return [order for _, order in self.submitted_log[mark:]]

    def push_bar(
        self,
        strat: _SimStrategy,
        hour: int,
        bars: Sequence[tuple[CryptoPerpetual, float | tuple[float, float, float, float]]],
        *,
        spread: float = 1.0,
    ) -> int:
        ts = T0_NS + hour * HOUR_NS
        self.clock.set_time(ts)
        for inst, price_or_ohlc in bars:
            if isinstance(price_or_ohlc, tuple):
                o_px, h_px, l_px, c_px = price_or_ohlc
            else:
                o_px = c_px = price_or_ohlc
                h_px, l_px = price_or_ohlc + spread, max(1.0, price_or_ohlc - spread)
            self.last_px[inst.id] = c_px
            strat.on_bar(make_bars(inst, [(ts, o_px, h_px, l_px, c_px, 100.0)])[0])
        return ts

    def fill_all(self, strat: _SimStrategy) -> None:
        for cid in list(self.open_cids()):
            self.deliver_fill(strat, cid)

    def fire_next_timer(self) -> None:
        name, (alert_ns, cb) = next(iter(self.timers.items()))
        self.timers.pop(name, None)
        cb(TimeEvent(name, UUID4(), alert_ns, alert_ns))

    def reload(
        self,
        spec: Strategy,
        instruments: dict[str, CryptoPerpetual],
        strat: _SimStrategy | None = None,
        *,
        blob: dict[str, bytes] | None = None,
        missing_bar: str = "ffill",
    ) -> _SimStrategy:
        saved = blob if blob is not None else (strat.on_save() if strat is not None else {})
        _, fresh = _build_sim_strategy(
            spec, instruments, missing_bar=missing_bar, exchange=self, start=False
        )
        fresh.on_load(saved)
        fresh.on_start()
        return fresh

    def record_submit(self, order: Any) -> _SimOrderRecord:
        check_order_invariants(order, context="sim_exchange:submit")
        px_attr = getattr(order, "price", None)
        trig_attr = getattr(order, "trigger_price", None)
        linked = getattr(order, "linked_order_ids", None)
        rec = _SimOrderRecord(
            order=order,
            cid=order.client_order_id,
            iid=order.instrument_id,
            side=order.side,
            order_type=order.order_type,
            is_reduce_only=bool(order.is_reduce_only),
            quantity=Decimal(str(order.quantity)),
            price=float(px_attr.as_double()) if px_attr is not None else None,
            trigger_price=float(trig_attr.as_double()) if trig_attr is not None else None,
            contingency_type=getattr(order, "contingency_type", None),
            linked_order_ids=tuple(linked) if linked else (),
            parent_order_id=getattr(order, "parent_order_id", None),
        )
        self.orders[rec.cid] = rec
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
            assert math.isfinite(px_f)
            assert px_f > 0.0
            rec.price = px_f
        if trigger_price is not None:
            t_f = float(trigger_price.as_double())
            assert math.isfinite(t_f)
            assert t_f > 0.0
            rec.trigger_price = t_f

    def deliver_accept(self, strat: _SimStrategy, cid: ClientOrderId) -> None:
        rec = self.orders.get(cid)
        if rec is None or not rec.is_open:
            return
        ts = int(self.clock.timestamp_ns())
        strat.on_order_accepted(
            OrderAccepted(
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
        )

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

        px = max(
            1.0,
            round(
                float(
                    fill_px
                    if fill_px is not None
                    else (rec.price or rec.trigger_price or self.last_px[rec.iid])
                ),
                2,
            ),
        )
        rec.filled_qty += fill_dec
        if rec.quantity - rec.filled_qty <= Decimal("1e-12") or (
            rec.is_reduce_only and fill_dec >= abs(cur_pos)
        ):
            rec.filled_qty = rec.quantity
            rec.is_open = False

        signed_delta = fill_dec if rec.side is OrderSide.BUY else -fill_dec
        new_pos = cur_pos + signed_delta
        self.net_pos[rec.iid] = new_pos
        ts = int(self.clock.timestamp_ns())

        prev_f, new_f, delta_f = float(cur_pos), float(new_pos), float(signed_delta)
        if abs(prev_f) <= 1e-12:
            self.avg_entry[rec.iid] = px
            self.pos_opened_ts[rec.iid] = ts
        elif prev_f * delta_f > 0.0:
            self.avg_entry[rec.iid] = (
                abs(prev_f) * self.avg_entry[rec.iid] + abs(delta_f) * px
            ) / abs(new_f)
        else:
            closed_qty = min(abs(prev_f), abs(delta_f))
            self.cash += (
                (1.0 if prev_f > 0.0 else -1.0) * closed_qty * (px - self.avg_entry[rec.iid])
            )
            if abs(new_f) <= 1e-12:
                self.net_pos[rec.iid] = Decimal(0)
                self.avg_entry.pop(rec.iid, None)
                self.pos_opened_ts.pop(rec.iid, None)
            elif prev_f * new_f < 0.0:
                self.avg_entry[rec.iid] = px
                self.pos_opened_ts[rec.iid] = ts

        self.trade_seq += 1
        inst = self.instruments[rec.iid]
        strat.on_order_filled(
            OrderFilled(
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
        )

        cur_f = float(self.net_pos[rec.iid])
        if abs(prev_f) <= 1e-12 and abs(cur_f) > 1e-12:
            strat.on_position_opened(
                cast(
                    "Any", _SimPosEvent(rec.iid, self.avg_entry[rec.iid], ts, ts, signed_qty=cur_f)
                )
            )
        elif abs(prev_f) > 1e-12 and abs(cur_f) <= 1e-12:
            strat.on_position_closed(cast("Any", _SimPosEvent(rec.iid, px, ts, ts, signed_qty=0.0)))
        elif abs(prev_f) > 1e-12 and abs(cur_f) > 1e-12:
            strat.on_position_changed(
                cast(
                    "Any",
                    _SimPosEvent(
                        rec.iid,
                        self.avg_entry[rec.iid],
                        ts,
                        self.pos_opened_ts.get(rec.iid, ts),
                        signed_qty=cur_f,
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
        base = (self.trader_id, self.strategy_id, rec.iid, cid)
        if kind == "cancel":
            strat.on_order_canceled(OrderCanceled(*base, UUID4(), ts, ts, False))
        elif kind == "reject":
            strat.on_order_rejected(
                OrderRejected(*base, self.account_id, "SIM_REJECT", UUID4(), ts, ts, False)
            )
        elif kind == "deny":
            strat.on_order_denied(OrderDenied(*base, "SIM_DENY", UUID4(), ts, ts))
        else:
            strat.on_order_expired(OrderExpired(*base, UUID4(), ts, ts, False))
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
        close_ord = self._ex.order_factory.market(
            instrument_id=instrument_id,
            order_side=OrderSide.SELL if pos > 0 else OrderSide.BUY,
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
    start: bool = True,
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
    if start:
        strat.on_start()
    return ex, strat


@pytest.mark.parametrize("dynamic", [False, True])
def test_working_limit_amends_only_while_armed(dynamic: bool) -> None:
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("working_limit_price")
        .long(enter=close > 100.0, order=Order.limit(at=close - 10.0, dynamic=dynamic))
        .size(qty=close / 5.0)
        .take_profit(at=close + 10.0, dynamic=True)
    )
    exchange, strategy = _build_sim_strategy(spec, {"BTCUSDT": btc})
    exchange.push_bar(strategy, 1, [(btc, 105.0)])
    cid = exchange.open_cids()[0]
    exchange.deliver_accept(strategy, cid)
    exchange.push_bar(strategy, 2, [(btc, 110.0)])
    assert exchange.open_cids() == [cid]
    assert exchange.orders[cid].price == (100.0 if dynamic else 95.0)
    assert exchange.orders[cid].quantity == Decimal("22" if dynamic else "21")
    assert strategy.lifecycle_fsms[0].ctx.frozen_risk.tp_val == (120.0 if dynamic else 115.0)

    exchange.push_bar(strategy, 3, [(btc, 99.0)])
    assert exchange.open_cids() == [cid]
    assert exchange.orders[cid].price == (100.0 if dynamic else 95.0)


def test_long_limit_ladder_keeps_all_bids_working_and_exits_total() -> None:
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("three_bids")
        .long(enter=close > 100.0)
        .long_limit_ladder(close - 3.0, close - 9.0, close - 10.0)
        .size(pct_equity=1 / 3)
        .take_profit(at=close, dynamic=True)
    )
    exchange, strategy = _build_sim_strategy(spec, {"BTCUSDT": btc})
    exchange.push_bar(strategy, 1, [(btc, 105.0)])
    bids = exchange.open_cids()
    assert [exchange.orders[cid].price for cid in bids] == [102.0, 96.0, 95.0]
    exchange.push_bar(strategy, 2, [(btc, 106.0)])
    assert exchange.open_cids() == bids
    assert [exchange.orders[cid].price for cid in bids] == [103.0, 97.0, 96.0]

    for cid in bids:
        exchange.deliver_fill(strategy, cid)
    (exit_cid,) = exchange.open_cids()
    exit_order = exchange.orders[exit_cid]
    assert exit_order.price == 106.0
    assert exit_order.quantity == exchange.net_pos[btc.id]
    exchange.deliver_fill(strategy, exit_cid)
    assert not exchange.open_cids()
    assert exchange.net_pos[btc.id] == 0


def test_long_limit_ladder_fills_three_levels_on_one_wick() -> None:
    btc = make_linear_perp("BTCUSDT")
    strategy = (
        Strategy("wick_ladder")
        .long(enter=close > 100.0)
        .long_limit_ladder(102.0, 96.0, 95.0)
        .size(pct_equity=1 / 3)
        .take_profit(at=close, dynamic=True)
    ).compile(timeframe="1h", instruments={"BTCUSDT": btc.id})
    bars = make_bars(
        btc,
        [
            (T0_NS + HOUR_NS, 105, 105, 105, 105, 200_000),
            (T0_NS + 2 * HOUR_NS, 105, 106, 94, 103, 200_000),
            (T0_NS + 3 * HOUR_NS, 103, 109, 103, 109, 200_000),
        ],
    )
    run = run_engine(strategy, instruments=[btc], bars=bars, capital=10_000.0)
    buys = [order for order in run["orders"] if order.side is OrderSide.BUY]
    sells = [order for order in run["orders"] if order.side is OrderSide.SELL]
    assert [float(order.price) for order in buys[:3]] == [102.0, 96.0, 95.0]
    assert all(order.status is OrderStatus.FILLED for order in buys[:3])
    assert {order.ts_last for order in buys[:3]} == {bars[1].ts_event}
    assert len(sells) == 1
    assert sells[0].status is OrderStatus.FILLED
    assert run["net_positions"][str(btc.id)] == 0.0


def test_long_limit_ladder_respects_default_venue_bar_path() -> None:
    spec = (
        Strategy("ladder_bar_path")
        .long(enter=close == 103.0)
        .long_limit_ladder(99.0, 98.0, 97.0)
        .size(pct_equity=1 / 3)
        .take_profit(at=110.0, dynamic=True)
    )
    data = pl.DataFrame(
        {
            "ts_event": [T0_NS + HOUR_NS, T0_NS + 2 * HOUR_NS, T0_NS + 3 * HOUR_NS],
            "open": [103.0, 103.0, 100.0],
            "high": [103.0, 103.0, 118.0],
            "low": [103.0, 99.0, 95.0],
            "close": [103.0, 101.0, 100.0],
            "volume": [200_000.0] * 3,
        }
    )
    result = nt.run(
        spec,
        data=data,
        timeframe="1h",
        symbol="BTCUSDT",
        venue=resolve_venue_spec("BINANCE_PERP"),
    )
    assert result.trades()["is_closed"].to_list() == [True, False]


def test_tick_path_can_open_and_exit_ladder_inside_one_bar() -> None:
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("ladder_tick_path")
        .long(enter=close == 103.0)
        .long_limit_ladder(99.0, 98.0, 97.0)
        .size(pct_equity=1 / 3)
        .take_profit(at=110.0, dynamic=True)
    )
    data = pl.DataFrame(
        {
            "ts_event": [T0_NS, T0_NS + HOUR_NS],
            "open": [103.0, 100.0],
            "high": [103.0, 118.0],
            "low": [103.0, 95.0],
            "close": [103.0, 100.0],
            "volume": [200_000.0] * 2,
        }
    )
    qty = btc.make_qty(200_000)
    ticks = []
    for offset, level in ((1, 100.0), (2, 95.0), (3, 118.0), (HOUR_NS - 1, 100.0)):
        price = btc.make_price(level)
        stamp = T0_NS + offset
        ticks.append(QuoteTick(btc.id, price, price, qty, qty, stamp, stamp))
    bundle = AdapterDataBundle(
        bars={"BTCUSDT": {"1h": data}},
        instruments={"BTCUSDT": str(btc.id)},
        instrument_specs={"BTCUSDT": btc},
        venue_spec=resolve_venue_spec("BINANCE_PERP"),
        ticks={"BTCUSDT": ticks},
    )
    trades = nt.run(spec, data=bundle, timeframe="1h", symbol="BTCUSDT").trades()
    assert trades.select("ts_opened", "ts_closed", "avg_px_close").rows() == [
        (T0_NS + 2, T0_NS + 3, 110.0)
    ]


def test_working_limit_reprices_at_full_max_gross_and_refreshes_dynamic_sl() -> None:
    """Dynamic limit orders exclude their own resting notional from max_gross and refresh dyn SL."""
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("dyn_limit_full_gross")
        .long(enter=close > 100.0, order=Order.limit(at=close - 10.0, dynamic=True))
        .size(pct_equity=1.0)
        .stop_loss(at=close - 20.0, dynamic=True)
    )
    exchange, strategy = _build_sim_strategy(spec, {"BTCUSDT": btc})
    exchange.push_bar(strategy, 1, [(btc, 105.0)])
    (cid,) = exchange.open_cids()
    exchange.deliver_accept(strategy, cid)
    assert exchange.orders[cid].price == 95.0
    assert strategy.lifecycle_fsms[0].ctx.frozen_risk.sl_val == 85.0

    exchange.push_bar(strategy, 2, [(btc, 110.0)])
    assert exchange.open_cids() == [cid]
    assert exchange.orders[cid].price == 100.0
    assert strategy.lifecycle_fsms[0].ctx.frozen_risk.sl_val == 90.0


def test_long_limit_ladder_updates_target_across_unarmed_bars() -> None:
    """Unarmed flat bars still refresh ladder TP so later fills do not exit at a stale target."""
    spec = (
        Strategy("ladder_unarmed_tp")
        .long(enter=close == 105.0)
        .long_limit_ladder(99.0, 98.0)
        .size(pct_equity=0.4)
        .take_profit(at=when(close == 105.0, 105.0).otherwise(120.0), dynamic=True)
    )
    data = pl.DataFrame(
        {
            "ts_event": [T0_NS, T0_NS + HOUR_NS, T0_NS + 2 * HOUR_NS],
            "open": [105.0, 120.0, 110.0],
            "high": [105.0, 120.0, 110.0],
            "low": [105.0, 120.0, 95.0],
            "close": [105.0, 120.0, 110.0],
            "volume": [200_000.0] * 3,
        }
    )
    trades = nt.run(spec, data=data, timeframe="1h", symbol="BTCUSDT").trades()
    assert trades["is_closed"].to_list() == [False]


def test_dynamic_limit_and_ladder_validation_guards() -> None:
    """Validate DSL, compile-time, and runtime gross-exposure guards for dynamic limits/ladders."""
    with pytest.raises(nt.InvalidExprError, match=r"Order\.limit"):
        Order.limit(pct=0.01, dynamic=True)

    with pytest.raises(nt.InvalidExprError, match="fill-price stop anchor"):
        (
            Strategy("bad_anchor")
            .long(enter=close > 0.0, order=Order.limit(at=close - 1.0, dynamic=True))
            .size(pct_equity=0.5)
            .stop_loss(pct=0.02, sl_anchor="limit_price")
            .inspect(timeframe="1h")
        )

    for bad_levels in ((99.0,), (99.0, 98.0, 97.0, 96.0, 95.0, 94.0)):
        with pytest.raises(nt.InvalidExprError, match="two to five"):
            Strategy("bad_count").long_limit_ladder(*bad_levels)

    with pytest.raises(nt.InvalidExprError, match=r"\.long"):
        Strategy("no_long").long_limit_ladder(99.0, 98.0).inspect(timeframe="1h")

    with pytest.raises(nt.InvalidExprError, match="shared dynamic absolute take-profit"):
        (
            Strategy("bad_combo")
            .long(enter=close > 0.0)
            .long_limit_ladder(99.0, 98.0)
            .size(pct_equity=0.4)
            .take_profit(at=110.0, dynamic=False)
            .inspect(timeframe="1h")
        )

    valid_ladder = (
        Strategy("valid_ladder")
        .long(enter=close > 0.0)
        .long_limit_ladder(99.0, 98.0)
        .size(pct_equity=0.4)
        .take_profit(at=110.0, dynamic=True)
    )
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")
    with pytest.raises(nt.CompilationError, match="single-symbol backtest"):
        valid_ladder.compile(timeframe="1h", instruments={"BTCUSDT": btc.id, "ETHUSDT": eth.id})
    with pytest.raises(nt.CompilationError, match="single-symbol backtest"):
        compile_strategy(
            valid_ladder, timeframe="1h", instruments={"BTCUSDT": btc.id}, is_live=True
        )

    over_gross = (
        Strategy("over_gross_ladder")
        .long(enter=close > 0.0)
        .long_limit_ladder(99.0, 98.0, 97.0)
        .size(pct_equity=0.4, max_gross=1.0)
        .take_profit(at=110.0, dynamic=True)
    )
    exchange, strategy = _build_sim_strategy(over_gross, {"BTCUSDT": btc})
    with pytest.raises(ValueError, match="gross exposure limit"):
        exchange.push_bar(strategy, 1, [(btc, 105.0)])


class _BaseOmsStateMachine(RuleBasedStateMachine):
    """Shared async-exchange state & rules for Mode A and Mode B stateful OMS machines."""

    def __init__(self) -> None:
        super().__init__()
        self.spec: Strategy | None = None
        self.insts: dict[str, CryptoPerpetual] = {}
        self.ex: _SimExchange | None = None
        self.strat: _SimStrategy | None = None
        self.bar_idx: int = 0
        self.missing_bar: str = "ffill"

    @precondition(
        lambda self: (
            self.ex is not None
            and any(rec.is_open and rec.pending_cancel for rec in self.ex.orders.values())
        )
    )
    @rule(pick=st.integers(min_value=0, max_value=10))
    def settle_pending_cancel_or_race_fill(self, pick: int) -> None:
        assert self.ex is not None
        assert self.strat is not None
        pending = [cid for cid, rec in self.ex.orders.items() if rec.is_open and rec.pending_cancel]
        cid = pending[pick % len(pending)]
        if pick % 3 == 0:
            self.ex.deliver_fill(self.strat, cid, fraction=1.0)
        else:
            self.ex.deliver_terminal_nonfill(self.strat, cid, kind="cancel")

    @rule()
    def save_reload_reconcile(self) -> None:
        assert self.spec is not None
        assert self.ex is not None
        assert self.strat is not None
        self.strat = self.ex.reload(self.spec, self.insts, self.strat, missing_bar=self.missing_bar)


# 2. Hypothesis RuleBasedStateMachine — Mode A ("Executable TLA+")


def _make_mode_a_profile(profile_id: int) -> tuple[Strategy, dict[str, CryptoPerpetual]]:
    btc = make_linear_perp("BTCUSDT")
    eth = make_linear_perp("ETHUSDT")
    profiles: dict[int, tuple[Strategy, dict[str, CryptoPerpetual]]] = {
        0: (
            Strategy("sm_a_market_rev")
            .long(enter=close > 102.0, exit=close < 98.0, reenter="on_reset", on_opposite="reverse")
            .short(
                enter=close < 96.0, exit=close > 104.0, reenter="on_reset", on_opposite="reverse"
            )
            .size(risk_pct=0.02, max_gross=1.0)
            .stop_loss(pct=0.04)
            .take_profit(pct=0.06),
            {"BTCUSDT": btc},
        ),
        1: (
            Strategy("sm_a_limit_bracket")
            .long(
                enter=close > 100.0,
                exit=close < 95.0,
                order=Order.limit(pct=0.01, expire="2b"),
                reenter="immediate",
            )
            .short(enter=close < 97.0, order=Order.stop(pct=0.01, expire="2b"), reenter="on_reset")
            .size(pct_equity=0.4, max_gross=1.0)
            .stop_loss(pct=0.04, sl_anchor="limit_price")
            .take_profit(pct=0.06)
            .max_hold("4b"),
            {"BTCUSDT": btc},
        ),
        2: (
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
            .max_hold(long="3b", short="5b"),
            {"BTCUSDT": btc},
        ),
        3: (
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
            ),
            {"BTCUSDT": btc},
        ),
        4: (
            Strategy("sm_a_multi_slot")
            .long(enter=close > 101.0, exit=close < 97.0, reenter="on_reset")
            .short(enter=close < 96.0, exit=close > 103.0, reenter="on_reset")
            .size(pct_equity=0.4, max_slots=1, max_gross=1.0, rank_by=close)
            .stop_loss(long_pct=0.03, short_pct=0.04)
            .take_profit(long_pct=0.06, short_pct=0.05),
            {"BTCUSDT": btc, "ETHUSDT": eth},
        ),
        5: (
            Strategy("sm_a_cooldown_flatten")
            .long(
                enter=(close > 100.0).cooldown(3),
                exit=close < 95.0,
                order=Order.limit(pct=0.005, post_only=True, expire="2h"),
                reenter="on_reset",
            )
            .size(pct_equity=0.5, max_gross=1.0)
            .stop_loss(pct=0.04)
            .session_flatten("16:00", tz="UTC"),
            {"BTCUSDT": btc},
        ),
        6: (
            Strategy("sm_a_dynamic_sl")
            .long(enter=close > 102.0, exit=close < 92.0, reenter="on_reset")
            .short(enter=close < 96.0, exit=close > 110.0, reenter="on_reset")
            .size(pct_equity=0.5, max_gross=1.0)
            .stop_loss(
                long_at=nt.when(close > 104.0, close - 3.0).otherwise(math.nan),
                short_at=nt.when(close < 94.0, close + 3.0).otherwise(math.nan),
                dynamic=True,
            )
            .take_profit(pct=0.06),
            {"BTCUSDT": btc},
        ),
    }
    return profiles[profile_id]


class ModeAOmsStateMachine(_BaseOmsStateMachine):
    """Stateful Hypothesis state machine exercising Mode A async OMS transitions."""

    def __init__(self) -> None:
        super().__init__()
        self.max_slots: int | None = None

    @initialize(profile_id=st.integers(min_value=0, max_value=6))
    def init_strategy(self, profile_id: int) -> None:
        self.spec, self.insts = _make_mode_a_profile(profile_id)
        self.max_slots = self.spec.size_spec.max_slots if self.spec.size_spec is not None else None
        self.ex, self.strat = _build_sim_strategy(self.spec, self.insts)
        self.bar_idx = 0

    @rule(
        btc_px=st.floats(min_value=88.0, max_value=114.0, allow_nan=False, allow_infinity=False),
        eth_px=st.floats(min_value=88.0, max_value=114.0, allow_nan=False, allow_infinity=False),
    )
    def step_bar(self, btc_px: float, eth_px: float) -> None:
        assert self.ex is not None
        assert self.strat is not None
        self.bar_idx += 1
        prices = {"BTCUSDT": round(btc_px, 2), "ETHUSDT": round(eth_px, 2)}
        self.ex.push_bar(
            self.strat, self.bar_idx, [(inst, prices[sym]) for sym, inst in self.insts.items()]
        )

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(pick=st.integers(min_value=0, max_value=10))
    def accept_open_order(self, pick: int) -> None:
        assert self.ex is not None
        assert self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_accept(self.strat, cids[pick % len(cids)])

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(pick=st.integers(min_value=0, max_value=10), frac=st.sampled_from([0.25, 0.5, 1.0]))
    def fill_open_order(self, pick: int, frac: float) -> None:
        assert self.ex is not None
        assert self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_fill(self.strat, cids[pick % len(cids)], fraction=frac)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(
        pick=st.integers(min_value=0, max_value=10),
        kind=st.sampled_from(["cancel", "reject", "deny", "expire"]),
    )
    def terminate_open_order_unfilled(self, pick: int, kind: str) -> None:
        assert self.ex is not None
        assert self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_terminal_nonfill(self.strat, cids[pick % len(cids)], kind=kind)

    @invariant()
    def check_mode_a_laws(self) -> None:
        if self.strat is None or self.ex is None:
            return
        occupied = 0
        for lfsm in self.strat.lifecycle_fsms:
            ctx = lfsm.ctx
            check_mode_a_lifecycle_invariant(ctx, symbol=lfsm.symbol)
            if lfsm.occupies_slot:
                occupied += 1
            net_qty = float(self.ex.net_pos[self.insts[lfsm.symbol].id])
            if ctx.state is LifecycleState.OPEN_PROTECTED:
                assert abs(net_qty) > 1e-12
                assert (net_qty > 0.0) == (ctx.side is OrderSide.BUY)
            for cid in (
                ctx.sl_order_id,
                ctx.tp_order_id,
                ctx.trail_order_id,
                ctx.exit_order_id,
                ctx.scale_out_order_id,
            ):
                if cid is not None and (rec := self.ex.orders.get(cid)) is not None:
                    assert rec.is_reduce_only is True
            for cid in (ctx.entry_order_id, ctx.oco_entry_order_id):
                if cid is not None and (rec := self.ex.orders.get(cid)) is not None:
                    assert rec.is_reduce_only is False
        check_mode_a_slot_cap(occupied_count=occupied, max_slots=self.max_slots)


ModeAOmsStateMachine.TestCase.settings = settings(
    max_examples=35, stateful_step_count=28, deadline=None
)
TestModeAStatefulOMS = ModeAOmsStateMachine.TestCase


# 3. Hypothesis RuleBasedStateMachine — Mode B ("Executable TLA+")


class ModeBOmsStateMachine(_BaseOmsStateMachine):
    """Stateful Hypothesis state machine exercising Mode B two-phase rebalancer & stops."""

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
        self.insts = {
            "BTCUSDT": make_linear_perp("BTCUSDT"),
            "ETHUSDT": make_linear_perp("ETHUSDT"),
        }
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
            .stop_loss(pct=0.05, ref=cast("Any", stop_ref), cooldown=cast("Any", cooldown_pol))
        )
        if use_flatten:
            spec = spec.session_flatten("16:00", tz="UTC")
        self.spec = spec
        self.ex, self.strat = _build_sim_strategy(spec, self.insts, missing_bar=missing_bar)
        self.bar_idx = 0

    @rule(
        btc_px=st.floats(min_value=82.0, max_value=118.0, allow_nan=False, allow_infinity=False),
        eth_px=st.floats(min_value=82.0, max_value=118.0, allow_nan=False, allow_infinity=False),
        drop_eth=st.booleans(),
    )
    def step_bar(self, btc_px: float, eth_px: float, drop_eth: bool) -> None:
        assert self.ex is not None
        assert self.strat is not None
        self.bar_idx += 1
        bars: list[tuple[CryptoPerpetual, float]] = [(self.insts["BTCUSDT"], round(btc_px, 2))]
        if not drop_eth:
            bars.append((self.insts["ETHUSDT"], round(eth_px, 2)))
        self.ex.push_bar(self.strat, self.bar_idx, bars)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(pick=st.integers(min_value=0, max_value=10), frac=st.sampled_from([0.5, 1.0]))
    def fill_open_order(self, pick: int, frac: float) -> None:
        assert self.ex is not None
        assert self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_fill(self.strat, cids[pick % len(cids)], fraction=frac)

    @precondition(lambda self: self.ex is not None and bool(self.ex.open_cids()))
    @rule(
        pick=st.integers(min_value=0, max_value=10),
        kind=st.sampled_from(["cancel", "reject", "deny"]),
    )
    def terminate_open_order(self, pick: int, kind: str) -> None:
        assert self.ex is not None
        assert self.strat is not None
        cids = self.ex.open_cids()
        self.ex.deliver_terminal_nonfill(self.strat, cids[pick % len(cids)], kind=kind)

    @precondition(lambda self: self.ex is not None and bool(self.ex.timers))
    @rule()
    def fire_rebalance_timeout(self) -> None:
        assert self.ex is not None
        self.ex.fire_next_timer()

    @invariant()
    def check_mode_b_laws(self) -> None:
        if self.strat is None or self.ex is None:
            return
        rctx = self.strat.rebalancer_fsm.ctx
        check_mode_b_rebalancer_invariant(rctx)
        for cid in rctx.pending_p1_ids:
            if (rec := self.ex.orders.get(cid)) is not None:
                assert rec.is_reduce_only is True
        for cid in rctx.pending_p2_ids:
            if (rec := self.ex.orders.get(cid)) is not None:
                assert rec.is_reduce_only is False
        for leg in rctx.legs:
            if (
                leg.stop_close_order_id is not None
                and (rec := self.ex.orders.get(leg.stop_close_order_id)) is not None
            ):
                assert rec.is_reduce_only is True


ModeBOmsStateMachine.TestCase.settings = settings(
    max_examples=35, stateful_step_count=28, deadline=None
)
TestModeBStatefulOMS = ModeBOmsStateMachine.TestCase


# 4. Regression: Mode B Emergency Stop During In-Flight Phase 1


def test_mode_b_emergency_stop_during_phase1_blocks_phase2_increase() -> None:
    """Emergency stop on leg B during leg A's Phase 1 reduce must block leg B's Phase 2 buy."""
    btc, eth = make_linear_perp("BTCUSDT"), make_linear_perp("ETHUSDT")
    w_btc = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(0.0)
    w_eth = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(0.7)
    spec = (
        Strategy("stop_during_p1")
        .weights({"BTCUSDT": w_btc, "ETHUSDT": w_eth}, every="2h", drift=0.01)
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="next_rebalance")
    )
    ex, strat = _build_sim_strategy(spec, {"BTCUSDT": btc, "ETHUSDT": eth})

    # Hour 2: open BTC=0.5, ETH=0.5 (Phase 2 direct)
    ex.push_bar(strat, 2, [(btc, 105.0), (eth, 100.0)], spread=0.5)
    ex.fill_all(strat)
    assert ex.net_pos[btc.id] > 0
    assert ex.net_pos[eth.id] > 0

    # Hour 4: BTC -> P1 reduce, ETH -> queued in P2
    ex.push_bar(strat, 4, [(btc, 100.0), (eth, 96.0)], spread=0.5)
    assert strat.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING
    p1_cids = list(strat.rebalancer_fsm.ctx.pending_p1_ids)
    assert len(p1_cids) == 1

    # Hour 5: ETH crashes to 90 -> hits 5% emergency stop while P1 is in flight
    ex.push_bar(strat, 5, [(btc, 100.0), (eth, 90.0)], spread=0.5)
    assert strat.rebalancer_fsm.ctx.legs[1].stop_close_order_id is not None
    assert strat.rebalancer_fsm.ctx.legs[1].state is StopCooldownState.COOLDOWN_NEXT_REBALANCE

    # BTC P1 fills -> Phase 2 runs, and MUST NOT submit a buy for stopped ETH
    before = len(ex.submitted_log)
    ex.deliver_fill(strat, p1_cids[0])
    assert not any(
        o.instrument_id == eth.id and not o.is_reduce_only for o in ex.orders_since(before)
    )
    check_mode_b_rebalancer_invariant(strat.rebalancer_fsm.ctx)


# 5. End-to-End Black-Box BacktestEngine Behavioral Tests (Mode A & Mode B)


def _hourly_bars(
    inst: CryptoPerpetual | CurrencyPair,
    ohlc_rows: Sequence[tuple[float, float, float, float]],
    *,
    volume: float = 1000.0,
) -> list[Any]:
    return make_bars(
        inst,
        [
            (T0_NS + (idx + 1) * HOUR_NS, o, hi, lo, c, volume)
            for idx, (o, hi, lo, c) in enumerate(ohlc_rows)
        ],
    )


def _run_compiled(
    spec: Strategy,
    insts: dict[str, CryptoPerpetual | CurrencyPair],
    bars: Sequence[Any],
    *,
    capital: float = 100_000.0,
    **kwargs: Any,
) -> tuple[NaughtyStrategy, dict[str, Any]]:
    strat = compile_strategy(
        spec, instruments={sym: inst.id for sym, inst in insts.items()}, timeframe="1h"
    )
    res = run_engine(strat, instruments=list(insts.values()), bars=bars, capital=capital, **kwargs)
    return strat, res


def _make_inverse_perp(symbol: str = "BTCUSD", venue_name: str = "BITMEX") -> CryptoPerpetual:
    btc, usd = Currency.from_str("BTC"), Currency.from_str("USD")
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(f"{symbol}.{venue_name}"),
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
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    usdt = Currency.from_str("USDT")
    return CurrencyPair(
        instrument_id=InstrumentId.from_str(f"{symbol}.{venue_name}"),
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
    bars = _hourly_bars(
        inst,
        [
            (105.0, 106.0, 104.0, 105.0),
            (105.0, 117.0, 105.0, 116.0),
            (116.0, 117.0, 115.0, 116.0),
            (95.0, 96.0, 94.0, 95.0),
            (105.0, 106.0, 104.0, 105.0),
        ],
    )
    _, res = _run_compiled(spec, {"BTCUSDT": inst}, bars)
    assert res["diagnostics"]["tp_hits"] == 1
    assert len(res["positions"]) == 2
    assert res["net_positions"]["BTCUSDT.BINANCE"] > 0.0

    inv = _make_inverse_perp()
    inv_spec = (
        Strategy("inv_risk")
        .long(enter=close > 50_000.0)
        .size(risk_pct=0.01, max_gross=3.0)
        .stop_loss(pct=0.05)
    )
    inv_bars = _hourly_bars(
        inv,
        [(51_000.0, 51_500.0, 50_500.0, 51_000.0), (51_000.0, 51_200.0, 48_000.0, 48_200.0)],
        volume=100.0,
    )
    _, inv_res = _run_compiled(
        inv_spec, {"BTCUSD": inv}, inv_bars, capital=10.0, base_currency_code="BTC"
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

    # Upper & lower breakouts fill one leg, cancel sibling, hit directional TP
    for ohlc, expected_side in (
        (
            [
                (100.0, 102.0, 98.0, 100.0),
                (101.0, 106.0, 100.0, 105.5),
                (105.5, 111.0, 105.0, 110.5),
            ],
            OrderSide.BUY,
        ),
        (
            [(100.0, 102.0, 98.0, 100.0), (99.0, 100.0, 94.0, 94.5), (94.5, 95.0, 89.0, 89.5)],
            OrderSide.SELL,
        ),
    ):
        _, res = _run_compiled(spec, {"BTCUSDT": inst}, _hourly_bars(inst, ohlc))
        assert res["diagnostics"]["tp_hits"] == 1
        assert len(res["positions"]) == 1
        assert res["positions"][0].entry is expected_side
        assert res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # Outside bar spanning both triggers must fill ONLY one side
    _, res_out = _run_compiled(
        spec,
        {"BTCUSDT": inst},
        _hourly_bars(inst, [(100.0, 102.0, 98.0, 100.0), (100.0, 108.0, 92.0, 100.0)]),
    )
    filled_entries = [
        o
        for o in res_out["orders"]
        if o.order_type is OrderType.STOP_MARKET
        and not o.is_reduce_only
        and o.status is OrderStatus.FILLED
    ]
    assert len(filled_entries) == 1

    # Expiry cancels both legs cleanly and leaves flat ready without lockout
    strat_exp, res_exp = _run_compiled(
        spec, {"BTCUSDT": inst}, _hourly_bars(inst, [(100.0, 101.0, 99.0, 100.0)] * 5)
    )
    assert len(res_exp["positions"]) == 0
    assert strat_exp.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_READY


def test_mode_a_directional_risk_scale_out_reverse_and_multi_asset_max_slots() -> None:
    """Directional risk, scale-out BE + runner max_hold, reverse, and multi-asset max_slots."""
    btc, eth = make_linear_perp("BTCUSDT"), make_linear_perp("ETHUSDT")

    so_spec = (
        Strategy("scaleout_e2e")
        .long(enter=close > 100.0, reenter="on_reset")
        .size(qty=10.0)
        .stop_loss(pct=0.05)
        .scale_out(fraction=0.5, pct=0.04, be_offset=0.0, runner_max_hold="2b")
    )
    so_bars = _hourly_bars(
        btc,
        [
            (101.0, 102.0, 100.0, 101.0),
            (101.0, 106.0, 101.0, 106.0),
            (106.0, 107.0, 105.0, 106.5),
            (106.5, 107.0, 106.0, 106.5),
        ],
    )
    _, so_res = _run_compiled(so_spec, {"BTCUSDT": btc}, so_bars)
    assert so_res["diagnostics"]["scale_outs"] == 1
    assert so_res["diagnostics"]["max_hold_exits"] == 1
    assert so_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    slot_spec = (
        Strategy("multi_slot_rank")
        .long(enter=close > 100.0)
        .size(pct_equity=0.5, max_slots=1, rank_by=close)
        .stop_loss(pct=0.05)
    )
    slot_bars = [
        *_hourly_bars(btc, [(105.0, 106.0, 104.0, 105.0)]),
        *_hourly_bars(eth, [(120.0, 121.0, 119.0, 120.0)]),
    ]
    _, slot_res = _run_compiled(slot_spec, {"BTCUSDT": btc, "ETHUSDT": eth}, slot_bars)
    assert slot_res["net_positions"]["ETHUSDT.BINANCE"] > 0.0
    assert slot_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    rev_spec = (
        Strategy("reverse_e2e")
        .long(enter=close > 105.0, on_opposite="reverse", reenter="on_reset")
        .short(enter=close < 95.0, on_opposite="reverse", reenter="on_reset")
        .size(qty=2.0)
    )
    _, rev_res = _run_compiled(
        rev_spec, {"BTCUSDT": btc}, make_bars_from_closes(btc, [106.0, 94.0, 93.0])
    )
    assert rev_res["net_positions"]["BTCUSDT.BINANCE"] == pytest.approx(-2.0)


def test_mode_a_cooldown_expr_min_periods_and_checkpoint_parity() -> None:
    """CooldownExpr greedy lockout + @indicator(min_periods=...) preserve save/load parity."""
    inst = make_linear_perp("BTCUSDT")

    @indicator(window=5, min_periods=2)
    def fast_mean(c: np.ndarray) -> float:
        return float(np.mean(c))

    sig_expr = cooldown(fast_mean(close) > 100.0, 3)
    spec = (
        Strategy("cd_mp")
        .long(enter=sig_expr, exit=close < 95.0, reenter="immediate")
        .size(qty=1.0)
        .watch(sig=sig_expr, mu=fast_mean(close))
    )
    bars = make_bars_from_closes(inst, [101.0 + i for i in range(8)])

    _, full_res = _run_compiled(spec, {"BTCUSDT": inst}, bars)
    watched_full = full_res["watched"]
    assert math.isnan(watched_full[0]["mu"])
    assert math.isfinite(watched_full[1]["mu"])
    sigs = [bool(r["sig"]) for r in watched_full]
    assert sigs == [False, True, False, False, True, False, False, True]

    part1, _ = _run_compiled(spec, {"BTCUSDT": inst}, bars[:4])
    part2 = compile_strategy(spec, instruments={"BTCUSDT": inst.id}, timeframe="1h")
    part2.on_load(part1.on_save())
    res2 = run_engine(part2, instruments=[inst], bars=bars[4:], capital=100_000.0)
    assert [bool(r["sig"]) for r in res2["watched"]] == sigs[4:]


def test_mode_a_large_six_decimal_qty_closes_and_reenters_without_deadlock() -> None:
    """High-precision 6-decimal quantities close cleanly without residual dust deadlock."""
    usdt = Currency.from_str("USDT")
    meme = CryptoPerpetual(
        instrument_id=InstrumentId.from_str("MEMEUSDT.BINANCE"),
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
    bars = _hourly_bars(
        meme,
        [(0.012, 0.013, 0.011, 0.012), (0.008, 0.009, 0.007, 0.008), (0.015, 0.016, 0.014, 0.015)],
        volume=1e8,
    )
    _, res = _run_compiled(spec, {"MEMEUSDT": meme}, bars, capital=50_000.0)
    assert res["diagnostics"]["signal_exits"] == 1
    assert len(res["positions"]) == 2
    assert res["net_positions"]["MEMEUSDT.BINANCE"] > 0.0


def test_mode_b_sell_before_buy_cash_account_cooldown_mtf_and_reset() -> None:
    """Mode B two-phase sell-before-buy on unlevered cash account, stop cooldown, MTF & reset."""
    btc, eth = _make_spot_pair("BTCUSDT"), _make_spot_pair("ETHUSDT")
    w_btc = when(close.on("BTCUSDT") > 100.0, 0.90).otherwise(0.0)
    w_eth = when(close.on("BTCUSDT") > 100.0, 0.0).otherwise(0.90)
    spec = (
        Strategy("cash_rotation")
        .weights({"BTCUSDT": w_btc, "ETHUSDT": w_eth}, drift=0.01, drift_mode="per_leg")
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="on_sign_flip")
    )
    bars = [
        *_hourly_bars(
            btc,
            [(105.0, 106.0, 104.0, 105.0), *[(100.0, 101.0, 99.0, 100.0)] * 3],
        ),
        *_hourly_bars(
            eth,
            [*[(50.0, 51.0, 49.0, 50.0)] * 2, *[(46.0, 47.0, 45.0, 46.0)] * 2],
        ),
    ]
    _, res = _run_compiled(
        spec,
        {"BTCUSDT": btc, "ETHUSDT": eth},
        bars,
        capital=10_000.0,
        account_type=AccountType.CASH,
    )
    assert res["diagnostics"]["rebalances"] >= 2
    assert res["diagnostics"]["stop_hits"] == 1
    assert res["net_positions"]["BTCUSDT.BINANCE"] == 0.0
    assert res["net_positions"]["ETHUSDT.BINANCE"] == 0.0

    # Reset reproducibility: engine.reset() + re-run produces identical equity curve & diagnostics
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        engine.add_venue(
            venue=btc.id.venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(10_000.0, Currency.from_str("USDT"))],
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
        eq1, diag1 = reset_strat.naughty_equity_points(), reset_strat.naughty_diagnostics()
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
    _, r1 = _run_compiled(mtf_spec, {"BTCUSDT": p_btc}, [*bars_1h, *bars_4h])
    _, r2 = _run_compiled(mtf_spec, {"BTCUSDT": p_btc}, [*bars_4h, *bars_1h])
    assert r1["equity_points"] == r2["equity_points"]
    assert len(r1["watched"]) == len(r2["watched"])


# 6. Runtime Invariant Enforcement Tests (Negative Verification)


def test_runtime_invariants_reject_violated_trading_laws() -> None:
    """Every runtime OMS invariant raises OmsInvariantError on each independent failure mode."""
    inst = make_linear_perp("BTCUSDT")
    of = OrderFactory(TraderId("T-1"), StrategyId("S-1"), Clock.new_test())
    valid_ord = of.market(
        instrument_id=inst.id, order_side=OrderSide.BUY, quantity=Quantity.from_str("1.000")
    )

    class _StubOrder:
        def __init__(self, **attrs: Any) -> None:
            for k, v in attrs.items():
                setattr(self, k, v)

    def make_lim(side: OrderSide, px: str) -> Any:
        return of.limit(
            instrument_id=inst.id,
            order_side=side,
            quantity=Quantity.from_str("1.000"),
            price=Price.from_str(px),
        )

    def expect_err(pattern: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        with pytest.raises(OmsInvariantError, match=pattern):
            fn(*args, **kwargs)

    o_buy, o_buy2, o_sell = (
        make_lim(OrderSide.BUY, "100.00"),
        make_lim(OrderSide.BUY, "99.00"),
        make_lim(OrderSide.SELL, "101.00"),
    )
    dup_cid, cid_a, cid_b = ClientOrderId("O-DUP"), ClientOrderId("O-A"), ClientOrderId("O-B")

    # 1. check_order_invariants
    for pat, ord_obj, kw in (
        ("reduce_only", valid_ord, {"expected_reduce_only": True}),
        ("side mismatch", valid_ord, {"expected_side": OrderSide.SELL}),
        ("missing", _StubOrder(side=OrderSide.BUY, is_reduce_only=False), {}),
        ("quantity", _StubOrder(quantity=-1.0, side=OrderSide.BUY, is_reduce_only=False), {}),
        ("price", _StubOrder(quantity=1.0, price=float("nan")), {}),
        ("trigger_price", _StubOrder(quantity=1.0, trigger_price=0.0), {}),
        ("trailing_offset", _StubOrder(quantity=1.0, trailing_offset=float("inf")), {}),
        ("side mismatch", _StubOrder(quantity=1.0), {"expected_side": OrderSide.BUY}),
        ("reduce_only", _StubOrder(quantity=1.0), {"expected_reduce_only": True}),
    ):
        expect_err(pat, check_order_invariants, ord_obj, **kw)

    # 2. check_oco_entry_pair
    def stub_oco(side: OrderSide, cid: ClientOrderId, linked: Any, **extra: Any) -> _StubOrder:
        return _StubOrder(
            quantity=1.0,
            side=side,
            is_reduce_only=False,
            client_order_id=cid,
            contingency_type=ContingencyType.OCO,
            linked_order_ids=linked,
            **extra,
        )

    for pat, pair in (
        ("exactly 2 legs", [o_buy]),
        ("opposite sides", [o_buy, o_buy2]),
        (
            "distinct non-None client_order_ids",
            [
                stub_oco(OrderSide.BUY, dup_cid, [dup_cid]),
                stub_oco(OrderSide.SELL, dup_cid, [dup_cid]),
            ],
        ),
        ("OCO contingency_type", [o_buy, o_sell]),
        (
            "missing link",
            [stub_oco(OrderSide.BUY, cid_a, None), stub_oco(OrderSide.SELL, cid_b, [cid_a])],
        ),
    ):
        expect_err(pat, check_oco_entry_pair, pair, symbol="BTCUSDT")

    # 3. Directional SL/TP side check & 4. Exposure / slot caps
    for pat, side, ref_px, sl_f, tp_f in (
        ("Entry reference price", OrderSide.BUY, 0.0, 95.0, 110.0),
        ("adverse side", OrderSide.BUY, 100.0, 105.0, 110.0),
        ("favorable side", OrderSide.SELL, 100.0, 105.0, 102.0),
    ):
        expect_err(
            pat, check_mode_a_risk_prices, side=side, entry_ref_px=ref_px, sl_f=sl_f, tp_f=tp_f
        )
    expect_err(
        "gross cap",
        check_mode_a_entry_notional,
        qty_f=20.0,
        unit_notional=100.0,
        rem_gross=1_000.0,
        equity=1_000.0,
        max_gross=1.0,
    )
    expect_err("slot cap", check_mode_a_slot_cap, occupied_count=3, max_slots=2, pre_occupied=2)

    # 5. Mode A transition & structural LifecycleContext violations
    expect_err(
        "Illegal Mode A lifecycle transition",
        check_mode_a_transition,
        LifecycleState.FLAT_READY,
        LifecycleState.EXITING,
    )
    for pat, lctx in (
        (
            "lockout_side",
            LifecycleContext(state=LifecycleState.FLAT_READY, lockout_side=OrderSide.BUY),
        ),
        (
            "must not hold tracked orders",
            LifecycleContext(state=LifecycleState.FLAT_READY, sl_order_id=ClientOrderId("O-SL")),
        ),
        (
            "pre-submitted bracket children",
            LifecycleContext(
                state=LifecycleState.ENTRY_WORKING,
                side=OrderSide.BUY,
                entry_order_id=ClientOrderId("O-E1"),
                oco_side=OrderSide.SELL,
                oco_entry_order_id=ClientOrderId("O-E2"),
                sl_order_id=ClientOrderId("O-SL"),
            ),
        ),
        (
            "OCO mutual exclusion",
            LifecycleContext(
                state=LifecycleState.OPEN_PROTECTED,
                side=OrderSide.BUY,
                oco_entry_order_id=ClientOrderId("O-OCO-1"),
                oco_side=OrderSide.SELL,
                filled_qty=1.0,
            ),
        ),
        (
            "be_price",
            LifecycleContext(
                state=LifecycleState.OPEN_PROTECTED,
                side=OrderSide.BUY,
                filled_qty=1.0,
                be_moved=True,
                be_price=float("nan"),
            ),
        ),
        (
            "Duplicate ClientOrderId",
            LifecycleContext(
                state=LifecycleState.OPEN_PROTECTED,
                side=OrderSide.BUY,
                filled_qty=1.0,
                sl_order_id=dup_cid,
                tp_order_id=dup_cid,
            ),
        ),
        (
            "Duplicate ClientOrderId",
            LifecycleContext(
                state=LifecycleState.OPEN_PROTECTED,
                side=OrderSide.BUY,
                filled_qty=1.0,
                sl_order_id=ClientOrderId("O-1"),
                tp_order_id=dup_cid,
                trail_order_id=dup_cid,
            ),
        ),
        ("non-None exit_order_id", LifecycleContext(state=LifecycleState.EXITING)),
        (
            "pending_reverse_side",
            LifecycleContext(state=LifecycleState.REVERSING, exit_order_id=ClientOrderId("O-EX")),
        ),
    ):
        expect_err(pat, check_mode_a_lifecycle_invariant, lctx, symbol="BTCUSDT")

    # 6. Mode B phase, leg, rebalancer, cooldown, and phase order violations
    for pat, fn, rctx in (
        (
            "IDLE",
            check_mode_b_rebalancer_invariant,
            RebalancerContext(
                phase=RebalancePhase.IDLE,
                pending_p1_ids={ClientOrderId("O-P1")},
                legs=[LegStopContext()],
            ),
        ),
        (
            "overlap",
            check_mode_b_phase_invariant,
            RebalancerContext(
                phase=RebalancePhase.PHASE1_REDUCING,
                pending_p1_ids={dup_cid},
                pending_p2_ids={dup_cid},
            ),
        ),
        (
            "PHASE1_REDUCING requires non-empty",
            check_mode_b_phase_invariant,
            RebalancerContext(phase=RebalancePhase.PHASE1_REDUCING),
        ),
        (
            "out of range",
            check_mode_b_rebalancer_invariant,
            RebalancerContext(
                phase=RebalancePhase.PHASE1_REDUCING,
                pending_p1_ids={ClientOrderId("O-P1")},
                pending_p2_targets=[(5, 0.25)],
                legs=[LegStopContext()],
            ),
        ),
    ):
        expect_err(pat, fn, rctx)

    expect_err("rebalance_px", check_mode_b_leg_invariant, LegStopContext(rebalance_px=-1.0), idx=0)
    expect_err(
        "cooldown_from_sign=0",
        check_mode_b_leg_invariant,
        LegStopContext(state=StopCooldownState.ACTIVE, cooldown_from_sign=1),
        idx=0,
    )
    expect_err(
        "COOLDOWN_SIGN_FLIP",
        check_mode_b_cooldown_enforcement,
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
    for pat, phase, leg in (
        ("in cooldown", RebalancePhase.PHASE2_INCREASING, cd_leg),
        ("unexpected phase", RebalancePhase.IDLE, LegStopContext()),
    ):
        expect_err(
            pat, check_mode_b_phase_order, valid_ord, phase=phase, leg_ctx=leg, symbol="ETHUSDT"
        )

    # Valid OCO pair passes check_oco_entry_pair cleanly
    ol_id = OrderListId("OL-1")
    check_oco_entry_pair(
        [
            stub_oco(
                OrderSide.BUY,
                cid_a,
                [cid_b],
                price=100.0,
                order_list_id=ol_id,
                time_in_force=TimeInForce.GTC,
            ),
            stub_oco(
                OrderSide.SELL,
                cid_b,
                [cid_a],
                price=101.0,
                order_list_id=ol_id,
                time_in_force=TimeInForce.GTC,
            ),
        ],
        symbol="BTCUSDT",
    )


def test_mode_a_regressions_stop_bracket_stray_oco_and_reconcile() -> None:
    """Explicit regressions for 3 real Mode A compiler bugs discovered by stateful testing."""
    btc = make_linear_perp("BTCUSDT")

    # 1. Order.stop + sl_anchor='limit_price' + SL + TP constructs OTO+OUO bracket without crash
    stop_bracket_spec = (
        Strategy("stop_bracket_reg")
        .long(enter=close > 100.0, order=Order.stop(pct=0.01, expire="3b"))
        .size(qty=2.0)
        .stop_loss(pct=0.03, sl_anchor="limit_price")
        .take_profit(pct=0.06)
    )
    sb_bars = _hourly_bars(
        btc,
        [(101.0, 102.0, 100.0, 101.0), (101.0, 103.5, 101.0, 103.0), (103.0, 110.0, 103.0, 109.0)],
    )
    _, sb_res = _run_compiled(stop_bracket_spec, {"BTCUSDT": btc}, sb_bars)
    assert len(sb_res["positions"]) == 1
    assert sb_res["net_positions"]["BTCUSDT.BINANCE"] == 0.0

    # 2. Late OCO sibling fill after position closed to FLAT_LOCKOUT flattens stray qty cleanly
    oco_spec = (
        Strategy("stray_oco_reg")
        .long(enter=close == 100.0, order=Order.stop(pct=0.01), reenter="on_reset")
        .short(enter=close == 100.0, order=Order.stop(pct=0.01), reenter="on_reset")
        .entry_conflict("oco")
        .size(qty=2.0)
        .stop_loss(pct=0.03)
    )
    ex, strat = _build_sim_strategy(oco_spec, {"BTCUSDT": btc})
    ex.push_bar(strat, 1, [(btc, 100.0)])
    buy_cid, sell_cid = ex.open_cids()
    ex.deliver_fill(strat, buy_cid)
    sl_cids = [c for c in ex.open_cids() if c != sell_cid]
    assert len(sl_cids) == 1
    ex.deliver_fill(strat, sl_cids[0])
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT

    before = len(ex.submitted_log)
    ex.deliver_fill(strat, sell_cid)
    check_mode_a_lifecycle_invariant(strat.lifecycle_fsms[0].ctx, symbol="BTCUSDT")
    assert any(o.is_reduce_only and o.side is OrderSide.BUY for o in ex.orders_since(before))

    # 3. Reconcile from FLAT_LOCKOUT with an open position clears lockout_side cleanly
    fresh = ex.reload(oco_spec, {"BTCUSDT": btc}, strat)
    check_mode_a_lifecycle_invariant(fresh.lifecycle_fsms[0].ctx, symbol="BTCUSDT")
    assert fresh.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert fresh.lifecycle_fsms[0].ctx.lockout_side is None


def test_mode_a_public_nt_run_cooldown_integration() -> None:
    """Public nt.run() integration verifies CooldownExpr end-to-end without private helpers."""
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
    spec = (
        Strategy("cd_run")
        .long(enter=(close > 100.0).cooldown(3), exit=close > 104.0, reenter="immediate")
        .size(pct_equity=0.5)
    )
    res = nt.run(spec, data=df, symbol="BTCUSDT", timeframe="1h", capital=10_000.0)
    assert res.final_equity > 0.0
    assert math.isfinite(res.final_equity)


# 7. Hardening Regressions: Delayed PositionClosed, Reconciliation, Sync Cancels & Trailing Stop


def test_mode_a_recover_flat_position_on_unfilled_exit_and_reverse() -> None:
    """Unfilled exit termination when already flat recovers cleanly without OmsInvariantError."""
    btc = make_linear_perp("BTCUSDT")

    # 1. EXITING + rejected exit order while exchange position is already flat
    exit_spec = (
        Strategy("recover_flat_exit")
        .long(enter=close > 100.0, exit=close < 98.0, reenter="on_reset")
        .size(qty=2.0)
        .stop_loss(pct=0.05)
    )
    ex, strat = _build_sim_strategy(exit_spec, {"BTCUSDT": btc})
    ex.push_bar(strat, 1, [(btc, 105.0)])
    ex.deliver_fill(strat, ex.open_cids()[0])
    ex.push_bar(strat, 2, [(btc, 97.0)])
    exit_cid = strat.lifecycle_fsms[0].ctx.exit_order_id
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    assert exit_cid is not None

    ex.net_pos[btc.id] = Decimal(0)
    ex.deliver_terminal_nonfill(strat, exit_cid, kind="reject")
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT
    assert strat.lifecycle_fsms[0].ctx.lockout_side is OrderSide.BUY
    check_mode_a_lifecycle_invariant(strat.lifecycle_fsms[0].ctx, symbol="BTCUSDT")

    # 2. REVERSING + canceled exit order while exchange is already flat launches reverse entry
    rev_spec = (
        Strategy("recover_flat_rev")
        .long(enter=close > 100.0, on_opposite="reverse")
        .short(enter=close < 98.0, on_opposite="reverse")
        .size(qty=2.0)
    )
    ex_r, strat_r = _build_sim_strategy(rev_spec, {"BTCUSDT": btc})
    ex_r.push_bar(strat_r, 1, [(btc, 105.0)])
    ex_r.deliver_fill(strat_r, ex_r.open_cids()[0])
    ex_r.push_bar(strat_r, 2, [(btc, 97.0)])
    rev_exit_cid = strat_r.lifecycle_fsms[0].ctx.exit_order_id
    assert strat_r.lifecycle_fsms[0].ctx.state is LifecycleState.REVERSING
    assert rev_exit_cid is not None

    ex_r.net_pos[btc.id] = Decimal(0)
    ex_r.deliver_terminal_nonfill(strat_r, rev_exit_cid, kind="cancel")
    assert strat_r.lifecycle_fsms[0].ctx.state is LifecycleState.ENTRY_WORKING
    assert strat_r.lifecycle_fsms[0].ctx.side is OrderSide.SELL
    check_mode_a_lifecycle_invariant(strat_r.lifecycle_fsms[0].ctx, symbol="BTCUSDT")


def test_mode_a_reconcile_exit_protection_stale_entry_and_oco_sibling_race() -> None:
    """Reconciliation re-attaches protection after lost exit, clears stale entry, tracks OCO."""
    btc = make_linear_perp("BTCUSDT")
    insts = {"BTCUSDT": btc}

    # 1. Exit order vanished offline while position stays open -> re-attach SL protection
    spec1 = (
        Strategy("rec_exit_prot")
        .long(enter=close > 100.0, exit=close < 98.0)
        .size(qty=2.0)
        .stop_loss(pct=0.05)
    )
    ex1, strat1 = _build_sim_strategy(spec1, insts)
    ex1.push_bar(strat1, 1, [(btc, 105.0)])
    ex1.deliver_fill(strat1, ex1.open_cids()[0])
    ex1.push_bar(strat1, 2, [(btc, 97.0)])
    assert strat1.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    blob1 = strat1.on_save()
    for rec in ex1.orders.values():
        rec.is_open = False
    fresh1 = ex1.reload(spec1, insts, blob=blob1)
    ctx1 = fresh1.lifecycle_fsms[0].ctx
    assert ctx1.state is LifecycleState.OPEN_PROTECTED
    assert ctx1.sl_order_id is not None
    assert ex1.cache.is_order_open(ctx1.sl_order_id)

    # 2. Partial entry_order_id in OPEN_PROTECTED vanished offline -> cleared on restart
    spec2 = (
        Strategy("rec_stale_partial")
        .long(enter=close > 100.0, order=Order.limit(pct=0.01, expire="1b"))
        .size(qty=4.0)
        .stop_loss(pct=0.05)
        .take_profit(pct=0.04, dynamic=True)
    )
    ex2, strat2 = _build_sim_strategy(spec2, insts)
    ex2.push_bar(strat2, 1, [(btc, 105.0)])
    entry_cid = ex2.open_cids()[0]
    ex2.deliver_fill(strat2, entry_cid, fraction=0.5)
    assert strat2.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert strat2.lifecycle_fsms[0].ctx.entry_order_id == entry_cid
    blob2 = strat2.on_save()
    ex2.orders[entry_cid].is_open = False
    fresh2 = ex2.reload(spec2, insts, blob=blob2)
    assert fresh2.lifecycle_fsms[0].ctx.entry_order_id is None
    ex2.push_bar(fresh2, 2, [(btc, (110.0, 113.0, 109.0, 112.0))])
    assert fresh2.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING

    # 3. Post-restart OCO sibling cancel-in-flight race fill from ENTRY_WORKING
    oco_spec = (
        Strategy("rec_oco_sib")
        .long(enter=close == 100.0, order=Order.stop(pct=0.01))
        .short(enter=close == 100.0, order=Order.stop(pct=0.01))
        .entry_conflict("oco")
        .size(qty=2.0)
        .stop_loss(pct=0.04)
    )
    ex3, strat3 = _build_sim_strategy(oco_spec, insts)
    ts1 = ex3.push_bar(strat3, 1, [(btc, 100.0)])
    buy_cid, sell_cid = ex3.open_cids()
    blob3 = strat3.on_save()
    ex3.orders[buy_cid].is_open = False
    ex3.net_pos[btc.id] = Decimal("2.000")
    ex3.avg_entry[btc.id] = 101.0
    ex3.pos_opened_ts[btc.id] = ts1
    fresh3 = ex3.reload(oco_spec, insts, blob=blob3)
    assert fresh3.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert ex3.orders[sell_cid].pending_cancel is True
    ex3.deliver_fill(fresh3, sell_cid, fraction=0.5)
    assert fresh3.lifecycle_fsms[0].ctx.filled_qty == pytest.approx(1.0)
    sl_cid3 = fresh3.lifecycle_fsms[0].ctx.sl_order_id
    assert sl_cid3 is not None
    assert float(ex3.orders[sl_cid3].quantity) == pytest.approx(1.0)

    # 4. OPEN_PROTECTED partial BUY -> reload -> SELL OCO sibling full race fill flips short
    ex4, strat4 = _build_sim_strategy(oco_spec, insts)
    ex4.push_bar(strat4, 1, [(btc, 100.0)])
    buy_cid4, sell_cid4 = ex4.open_cids()
    ex4.deliver_fill(strat4, buy_cid4, fraction=0.25)
    assert strat4.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    fresh4 = ex4.reload(oco_spec, insts, strat4)
    ex4.deliver_fill(fresh4, sell_cid4, fraction=1.0)
    ctx4 = fresh4.lifecycle_fsms[0].ctx
    assert ctx4.state is LifecycleState.EXITING
    assert ctx4.side is OrderSide.SELL
    assert ctx4.exit_order_id is not None
    assert ex4.orders[ctx4.exit_order_id].is_reduce_only is True
    assert ex4.orders[ctx4.exit_order_id].side is OrderSide.BUY
    check_mode_a_lifecycle_invariant(ctx4, symbol="BTCUSDT")


def test_mode_a_stray_flatten_blocks_concurrent_entry_and_retries_after_reject() -> None:
    """In-flight stray flatten blocks concurrent entries and retries on next bar if rejected."""
    btc = make_linear_perp("BTCUSDT")
    spec = (
        Strategy("stray_retry")
        .long(enter=close == 100.0, order=Order.stop(pct=0.01), reenter="on_reset")
        .short(enter=(close == 100.0) | (close < 99.0), order=Order.stop(pct=0.01))
        .entry_conflict("oco")
        .size(qty=2.0)
        .stop_loss(pct=0.03)
    )
    ex, strat = _build_sim_strategy(spec, {"BTCUSDT": btc})
    ex.push_bar(strat, 1, [(btc, 100.0)])
    buy_cid, sell_cid = ex.open_cids()
    ex.deliver_fill(strat, buy_cid)
    ex.deliver_fill(strat, next(c for c in ex.open_cids() if c != sell_cid))
    assert strat.lifecycle_fsms[0].ctx.state is LifecycleState.FLAT_LOCKOUT

    before = len(ex.submitted_log)
    ex.deliver_fill(strat, sell_cid)
    stray_ords = ex.orders_since(before)
    assert len(stray_ords) == 1
    stray_cid = stray_ords[0].client_order_id

    # Next bar signals short entry, but MUST NOT enter while stray flatten is open
    before2 = len(ex.submitted_log)
    ex.push_bar(strat, 2, [(btc, 98.0)])
    assert len(ex.submitted_log) == before2

    # Reject stray flatten -> next bar automatically retries flattening without opening new entry
    ex.deliver_terminal_nonfill(strat, stray_cid, kind="reject")
    before3 = len(ex.submitted_log)
    ex.push_bar(strat, 3, [(btc, 98.0)])
    retry_ords = ex.orders_since(before3)
    assert len(retry_ords) == 1
    assert retry_ords[0].is_reduce_only is True
    assert retry_ords[0].side is OrderSide.BUY
    ex.deliver_fill(strat, retry_ords[0].client_order_id)
    assert ex.net_pos[btc.id] == Decimal(0)


def test_mode_b_sync_cancel_races_in_timeout_and_emergency_stop() -> None:
    """Synchronous cancel callbacks in Mode B timeout & emergency stop never corrupt Phase 2."""
    btc, eth = make_linear_perp("BTCUSDT"), make_linear_perp("ETHUSDT")

    # 1. Timeout alert with synchronous cancel_order launches Phase 2 exactly once
    w_btc = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(0.0)
    w_eth = when(close.on("BTCUSDT") > 100.0, 0.0).otherwise(0.5)
    spec_to = Strategy("mb_sync_to").weights({"BTCUSDT": w_btc, "ETHUSDT": w_eth}, drift=0.01)
    ex_to, strat_to = _build_sim_strategy(spec_to, {"BTCUSDT": btc, "ETHUSDT": eth}, start=False)
    orig_cancel = strat_to.cancel_order

    def sync_cancel(client_order_id: ClientOrderId, *args: Any, **kwargs: Any) -> None:
        orig_cancel(client_order_id, *args, **kwargs)
        ex_to.deliver_terminal_nonfill(strat_to, client_order_id, kind="cancel")

    strat_to.cancel_order = sync_cancel
    strat_to.on_start()
    ex_to.push_bar(strat_to, 1, [(btc, 105.0), (eth, 100.0)])
    ex_to.fill_all(strat_to)
    ex_to.push_bar(strat_to, 2, [(btc, 95.0), (eth, 100.0)])
    assert strat_to.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING
    ex_to.fire_next_timer()
    assert strat_to.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE2_INCREASING
    assert len(strat_to.rebalancer_fsm.ctx.pending_p2_ids) == 1
    check_mode_b_rebalancer_invariant(strat_to.rebalancer_fsm.ctx)

    # 2. Emergency stop with synchronous cancel_all_orders during P1 sign-flip blocks P2 increase
    w_flip = when(close.on("BTCUSDT") > 100.0, 0.5).otherwise(-0.5)
    spec_es = (
        Strategy("mb_sync_es")
        .weights({"BTCUSDT": w_flip}, every="2h", drift=0.01)
        .stop_loss(pct=0.05, ref="rebalance_px", cooldown="next_rebalance")
    )
    ex_es, strat_es = _build_sim_strategy(spec_es, {"BTCUSDT": btc}, start=False)
    orig_cancel_all = strat_es.cancel_all_orders

    def sync_cancel_all(instrument_id: InstrumentId, *args: Any, **kwargs: Any) -> None:
        orig_cancel_all(instrument_id, *args, **kwargs)
        for cid in [
            c for c, r in list(ex_es.orders.items()) if r.is_open and r.iid == instrument_id
        ]:
            ex_es.deliver_terminal_nonfill(strat_es, cid, kind="cancel")

    strat_es.cancel_all_orders = sync_cancel_all
    strat_es.on_start()
    ex_es.push_bar(strat_es, 2, [(btc, 105.0)])
    ex_es.fill_all(strat_es)
    ex_es.push_bar(strat_es, 4, [(btc, 100.0)])
    assert strat_es.rebalancer_fsm.ctx.phase is RebalancePhase.PHASE1_REDUCING

    before_es = len(ex_es.submitted_log)
    ex_es.push_bar(strat_es, 5, [(btc, 90.0)])
    new_es = ex_es.orders_since(before_es)
    assert len(new_es) == 1
    assert new_es[0].is_reduce_only is True
    assert strat_es.rebalancer_fsm.ctx.legs[0].state is StopCooldownState.COOLDOWN_NEXT_REBALANCE
    check_mode_b_rebalancer_invariant(strat_es.rebalancer_fsm.ctx)


@pytest.mark.parametrize(
    ("name", "side", "enter_expr", "trail_kwargs", "ohlc_rows"),
    [
        (
            "trail_pct_e2e",
            "long",
            close > 100.0,
            {"pct": 0.05},
            [
                (101.0, 102.0, 100.0, 101.0),
                (101.0, 120.0, 101.0, 118.0),
                (118.0, 119.0, 108.0, 109.0),
            ],
        ),
        (
            "trail_off_e2e",
            "short",
            close < 100.0,
            {"offset": 4.0},
            [(99.0, 100.0, 98.0, 99.0), (99.0, 99.0, 85.0, 86.0), (86.0, 95.0, 86.0, 94.0)],
        ),
    ],
)
def test_mode_a_trailing_stop_pct_and_offset_runtime_e2e(
    name: str,
    side: str,
    enter_expr: Any,
    trail_kwargs: dict[str, float],
    ohlc_rows: list[tuple[float, float, float, float]],
) -> None:
    """Mode A trailing_stop(pct=...) and trailing_stop(offset=...) spawn, trail, and trigger."""
    btc = make_linear_perp("BTCUSDT")
    base = Strategy(name)
    spec = (
        (
            base.long(enter=enter_expr, reenter="on_reset")
            if side == "long"
            else base.short(enter=enter_expr, reenter="on_reset")
        )
        .size(qty=2.0)
        .trailing_stop(**trail_kwargs)
    )
    _, res = _run_compiled(spec, {"BTCUSDT": btc}, _hourly_bars(btc, ohlc_rows))
    assert res["diagnostics"]["trail_hits"] == 1
    assert res["net_positions"]["BTCUSDT.BINANCE"] == 0.0


def test_mode_a_dynamic_stop_loss_restart_partial_expiry_and_edge_cases() -> None:
    """Dynamic SL: immediate restart recovery, partial expiry + TP, co-occurring TP, and ticks."""
    btc = make_linear_perp("BTCUSDT")
    insts = {"BTCUSDT": btc}
    lock = nt.when(close >= 104.0, 103.0).otherwise(math.nan)

    def _open_stops(ex: _SimExchange) -> list[float | None]:
        return [
            ex.orders[c].trigger_price
            for c in ex.open_cids()
            if ex.orders[c].order_type is OrderType.STOP_MARKET
        ]

    # 1. Armed stop vanished offline -> immediately re-rested on restart (zero unprotected bar);
    #    and if that order is later rejected, the next bar still re-rests it even when lock is NaN.
    spec = (
        Strategy("dyn_sl_restart")
        .long(enter=close.crosses_above(100.5))
        .size(qty=1.0)
        .stop_loss(at=lock, dynamic=True)
    )
    ex, strat = _build_sim_strategy(spec, insts)
    ex.push_bar(strat, 1, [(btc, 100.0)])
    ex.push_bar(strat, 2, [(btc, 101.0)])
    ex.fill_all(strat)
    assert _open_stops(ex) == []
    ex.push_bar(strat, 3, [(btc, 105.0)])
    assert _open_stops(ex) == [pytest.approx(103.0)]
    blob = strat.on_save()
    for rec in ex.orders.values():
        rec.is_open = False
    fresh = ex.reload(spec, insts, blob=blob)
    restored_sl_cid = fresh.lifecycle_fsms[0].ctx.sl_order_id
    assert restored_sl_cid is not None
    assert _open_stops(ex) == [pytest.approx(103.0)]
    # If that restored stop is rejected, bar 4 (lock=NaN) re-rests from the stored level
    ex.deliver_terminal_nonfill(fresh, restored_sl_cid, kind="reject")
    assert _open_stops(ex) == []
    ex.push_bar(fresh, 4, [(btc, 103.5)])
    assert _open_stops(ex) == [pytest.approx(103.0)]

    # 2. Partial-entry expiry WITH open TP: SL spawns immediately on the expiry bar and stays open
    spec2 = (
        Strategy("dyn_sl_partial_with_tp")
        .long(enter=close.crosses_above(100.5), order=Order.limit(pct=0.001, expire="1b"))
        .size(qty=4.0)
        .stop_loss(at=lock, dynamic=True)
        .take_profit(pct=0.10)
    )
    ex2, strat2 = _build_sim_strategy(spec2, insts)
    ex2.push_bar(strat2, 1, [(btc, 100.0)])
    ex2.push_bar(strat2, 2, [(btc, 101.0)])
    entry_cid = ex2.open_cids()[0]
    ex2.deliver_fill(strat2, entry_cid, fraction=0.5)
    assert _open_stops(ex2) == []
    assert strat2.lifecycle_fsms[0].ctx.tp_order_id is not None
    ex2.push_bar(strat2, 3, [(btc, 105.0)])
    assert ex2.orders[entry_cid].pending_cancel
    assert _open_stops(ex2) == [pytest.approx(103.0)]
    ex2.deliver_terminal_nonfill(strat2, entry_cid, kind="cancel")
    assert _open_stops(ex2) == [pytest.approx(103.0)]
    assert strat2.lifecycle_fsms[0].ctx.tp_order_id is not None

    # 3. Partial-entry expiry when dynamic SL is already breached -> closes immediately at market
    spec3 = (
        Strategy("dyn_sl_partial_breach")
        .long(enter=close.crosses_above(100.5), order=Order.limit(pct=0.001, expire="1b"))
        .size(qty=4.0)
        .stop_loss(at=nt.when(close >= 102.0, 103.0).otherwise(math.nan), dynamic=True)
    )
    ex3, strat3 = _build_sim_strategy(spec3, insts)
    ex3.push_bar(strat3, 1, [(btc, 100.0)])
    ex3.push_bar(strat3, 2, [(btc, 101.0)])
    entry_cid3 = ex3.open_cids()[0]
    ex3.deliver_fill(strat3, entry_cid3, fraction=0.5)
    ex3.push_bar(strat3, 3, [(btc, 102.0)])
    assert strat3.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    assert strat3.naughty_diagnostics()["stop_hits"] == 1
    assert _open_stops(ex3) == []

    # 4. Dynamic SL + dynamic TP on the same bar: TP hit closes without submitting a throwaway SL
    spec4 = (
        Strategy("dyn_sl_and_dyn_tp")
        .long(enter=close.crosses_above(100.5))
        .size(qty=1.0)
        .stop_loss(at=nt.when(close >= 104.0, 103.0).otherwise(math.nan), dynamic=True)
        .take_profit(at=105.0, dynamic=True)
    )
    ex4, strat4 = _build_sim_strategy(spec4, insts)
    ex4.push_bar(strat4, 1, [(btc, 100.0)])
    ex4.push_bar(strat4, 2, [(btc, 101.0)])
    ex4.fill_all(strat4)
    ex4.push_bar(strat4, 3, [(btc, 106.0)])
    assert strat4.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    assert strat4.naughty_diagnostics()["tp_hits"] == 1
    assert strat4.naughty_diagnostics()["stop_hits"] == 0
    assert not any(o.order_type is OrderType.STOP_MARKET for o in ex4.orders.values())

    # 5. Breached SL close rejected -> recovery restores the prior restable stop (103), not 106
    spec5 = (
        Strategy("dyn_sl_breach_reject")
        .long(enter=close.crosses_above(100.5))
        .size(qty=1.0)
        .stop_loss(
            at=nt.when(close >= 105.0, 106.0).when(close >= 104.0, 103.0).otherwise(math.nan),
            dynamic=True,
        )
    )
    ex5, strat5 = _build_sim_strategy(spec5, insts)
    ex5.push_bar(strat5, 1, [(btc, 100.0)])
    ex5.push_bar(strat5, 2, [(btc, 101.0)])
    ex5.fill_all(strat5)
    ex5.push_bar(strat5, 3, [(btc, 104.5)])
    old_sl_cid5 = strat5.lifecycle_fsms[0].ctx.sl_order_id
    assert old_sl_cid5 is not None
    assert _open_stops(ex5) == [pytest.approx(103.0)]
    ex5.push_bar(strat5, 4, [(btc, 105.0)])
    assert strat5.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    assert ex5.orders[old_sl_cid5].pending_cancel
    ex5.deliver_terminal_nonfill(strat5, old_sl_cid5, kind="cancel")
    exit_cid5 = strat5.lifecycle_fsms[0].ctx.exit_order_id
    assert exit_cid5 is not None
    ex5.deliver_terminal_nonfill(strat5, exit_cid5, kind="reject")
    assert strat5.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert _open_stops(ex5) == [pytest.approx(103.0)]

    # 6. Tick quantization: tiny stop rounding to 0.0 is ignored; rounding to close triggers breach
    spec6 = (
        Strategy("dyn_sl_tick_quant")
        .long(enter=close.crosses_above(100.5))
        .size(qty=1.0)
        .stop_loss(
            at=nt.when(close >= 104.0, 103.996).when(close >= 102.0, 0.001).otherwise(math.nan),
            dynamic=True,
        )
    )
    ex6, strat6 = _build_sim_strategy(spec6, insts)
    ex6.push_bar(strat6, 1, [(btc, 100.0)])
    ex6.push_bar(strat6, 2, [(btc, 101.0)])
    ex6.fill_all(strat6)
    ex6.push_bar(strat6, 3, [(btc, 102.0)])  # 0.001 rounds to 0.00 -> safely ignored
    assert strat6.lifecycle_fsms[0].ctx.state is LifecycleState.OPEN_PROTECTED
    assert _open_stops(ex6) == []
    ex6.push_bar(strat6, 4, [(btc, 104.0)])  # 103.996 rounds to 104.00 == close -> breach close
    assert strat6.lifecycle_fsms[0].ctx.state is LifecycleState.EXITING
    assert strat6.naughty_diagnostics()["stop_hits"] == 1
    assert _open_stops(ex6) == []


def test_quantize_qty_down_float_fast_path_matches_decimal() -> None:
    """Float fast path in ``_quantize_qty_down`` matches exact Decimal rounding on boundaries."""
    for lot in ("1", "0.01", "0.001", "0.0001", "0.000001", "0.05"):
        inst = make_linear_perp("BTCUSDT", size_increment=lot)
        meta = _build_inst_meta(inst)
        inc_dec = meta.size_inc_dec
        cases = [
            0.0,
            -1.0,
            math.nan,
            math.inf,
            1e-10,
            0.06999999999999998,
            0.06999999999999999,
            0.07,
            0.29,
            0.299999999999,
            1.23456789,
            math.nextafter(16.000002, 0.0),
            16.000002,
            math.nextafter(16.000002, math.inf),
            99.9999999999,
            12345.6789,
            1e12,
        ]
        for raw in cases:
            got_f, got_q = _quantize_qty_down(meta, raw)
            if not math.isfinite(raw) or raw <= 0.0:
                assert got_f == 0.0 and got_q is None
                continue
            ref_dec = (Decimal(str(raw)) / inc_dec).to_integral_value(rounding=ROUND_DOWN) * inc_dec
            if ref_dec <= 0:
                assert got_f == 0.0 and got_q is None
            else:
                assert got_q is not None
                assert got_q.as_decimal() == ref_dec
                assert got_f == float(ref_dec)


def test_mode_a_multi_asset_flat_fast_path_preserves_watch() -> None:
    """Multi-asset Mode A flat no-signal fast path records every symbol's watched columns."""
    n = 12
    ts = pl.datetime_range(
        pl.datetime(2025, 1, 1, 0, 0, time_zone="UTC"),
        pl.datetime(2025, 1, 1, n - 1, 0, time_zone="UTC"),
        interval="1h",
        eager=True,
    )
    data = {
        sym: pl.DataFrame(
            {
                "timestamp": ts,
                "open": [100.0 + i for i in range(n)],
                "high": [101.0 + i for i in range(n)],
                "low": [99.0 + i for i in range(n)],
                "close": [100.0 + i + k for i in range(n)],
                "volume": [1000.0] * n,
            }
        )
        for k, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT"))
    }
    spec = (
        Strategy("ma_flat_watch")
        .long(enter=close < 0.0, exit=close > 0.0)
        .size(pct_equity=0.2)
        .watch(c2=close * 2.0)
    )
    res = nt.run(spec, data=data, timeframe="1h", capital=10_000.0)
    watched = res.watched()
    assert len(watched) == n * 3
    assert set(watched["symbol"].to_list()) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
    assert len(res.equity_curve()) == n
    assert res.final_equity == pytest.approx(10_000.0)
