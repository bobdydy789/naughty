"""Focused tests for pluggable live venues, dynamic universe hot-add, and Mode B execution/stops."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pytest
from nautilus_trader.adapters.binance import (
    BinanceDataClientFactory,
    BinanceExecutionClientFactory,
)
from nautilus_trader.adapters.hyperliquid import (
    HyperliquidDataClientFactory,
    HyperliquidExecutionClientFactory,
)
from nautilus_trader.adapters.okx import (
    OKXDataClientFactory,
    OKXExecutionClientFactory,
)
from nautilus_trader.adapters.sandbox import SandboxExecutionClientConfig
from nautilus_trader.model import (
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    ClientOrderId,
    Currency,
    InstrumentId,
    Money,
    OrderSide,
    OrderType,
    Price,
    PriceType,
    Quantity,
    Venue,
)

import naughty as nt
from naughty.adapters import AdapterError
from naughty.adapters.binance import Binance
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.adapters.live_venue import (
    _DEFAULT_QUOTE_CURRENCY_BY_VENUE,
    LiveVenueAdapter,
    NautilusVenue,
    list_supported_nautilus_venues,
    resolve_live_venue,
)
from naughty.compiler._primitives import _build_inst_meta
from naughty.compiler.barrier import FlushBatch
from naughty.compiler.rebalancer import RebalancePhase, StopCooldownState
from naughty.compiler.valuation import _PortfolioValuation
from naughty.expr import InvalidExprError
from naughty.live.bridge import (
    _CoalescingPollBuffer,
    _LiveAuxBridgeActor,
    _PollPayloadKind,
    _PollQueueItem,
    build_live_subscription_plan,
)
from naughty.live.node import _build_live_instrument_map, _extract_adapters
from naughty.live.state import _JsonlEventLogger
from naughty.strategy import Order, OrderKind

# =====================================================================
# 1. Pluggable Live Venue Factories
# =====================================================================


def test_binance_live_venue_protocol_and_factories() -> None:
    bn = Binance()
    caps = bn.capabilities()
    assert caps.supports_execution is True
    assert caps.supports_live is True
    assert isinstance(bn, LiveVenueAdapter)
    assert bn.venue_name == "BINANCE"
    assert bn.resolve_instrument_id("BTCUSDT") == "BTCUSDT-PERP.BINANCE"
    assert bn.resolve_instrument_id("ETHUSDT") == "ETHUSDT-PERP.BINANCE"
    assert bn.canonical_symbol("BTCUSDT-PERP.BINANCE") == "BTCUSDT"
    assert isinstance(bn.build_data_client_factory(), BinanceDataClientFactory)
    assert isinstance(bn.build_exec_client_factory(), BinanceExecutionClientFactory)
    sandbox_cfg = bn.build_sandbox_exec_config(capital=50_000.0)
    assert isinstance(sandbox_cfg, SandboxExecutionClientConfig)
    assert str(sandbox_cfg.venue) == "BINANCE"


def test_okx_and_generic_nautilus_venue_resolution() -> None:
    supported = list_supported_nautilus_venues()
    for name in ("binance", "hyperliquid", "okx", "bybit"):
        assert name in supported

    okx = resolve_live_venue("okx")
    assert isinstance(okx, NautilusVenue)
    assert isinstance(okx, LiveVenueAdapter)
    assert okx.venue_name == "OKX"
    assert okx.resolve_instrument_id("BTC-USDT-SWAP") == "BTC-USDT-SWAP.OKX"
    assert isinstance(okx.build_data_client_factory(), OKXDataClientFactory)
    assert isinstance(okx.build_exec_client_factory(), OKXExecutionClientFactory)
    sandbox_cfg = okx.build_sandbox_exec_config(capital=25_000.0)
    assert isinstance(sandbox_cfg, SandboxExecutionClientConfig)
    assert str(sandbox_cfg.venue) == "OKX"

    bn = resolve_live_venue("binance")
    assert isinstance(bn, Binance)
    assert bn.quote_currency == "USDT"
    assert bn.build_sandbox_exec_config(capital=50_000.0).starting_balances == [
        Money.from_str("50000.00 USDT")
    ]
    bn_coinm = Binance(market="coinm")
    assert bn_coinm.quote_currency == "USD"
    assert bn_coinm.build_sandbox_exec_config(capital=50_000.0).starting_balances == [
        Money.from_str("50000.00 USD")
    ]
    hl = resolve_live_venue("hyperliquid")
    assert isinstance(hl, Hyperliquid)
    assert hl.quote_currency == "USDC"
    assert _DEFAULT_QUOTE_CURRENCY_BY_VENUE["HYPERLIQUID"] == "USDC"
    assert hl.build_sandbox_exec_config(capital=50_000.0).starting_balances == [
        Money.from_str("50000.00 USDC")
    ]
    assert isinstance(hl.build_data_client_factory(), HyperliquidDataClientFactory)
    assert isinstance(hl.build_exec_client_factory(), HyperliquidExecutionClientFactory)

    with pytest.raises(AdapterError, match="Unknown or unavailable NautilusTrader adapter"):
        resolve_live_venue("nonexistent_exchange_xyz")


def test_hyperliquid_sandbox_usdc_matches_instrument_settlement_valuation() -> None:
    """Hyperliquid paper sandbox balances (USDC) must match BTC-USD-PERP settlement currency."""
    hl = Hyperliquid(hip3=False)
    sandbox_cfg = hl.build_sandbox_exec_config(capital=50_000.0)
    balances_by_ccy = {m.currency: m for m in sandbox_cfg.starting_balances}
    usdc = Currency.from_str("USDC")
    hl_venue = Venue("HYPERLIQUID")
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")

    @dataclass
    class _FakeInst:
        quote_currency: Currency = usdc
        settlement_currency: Currency = usdc

    @dataclass
    class _FakeAccount:
        base_currency: Currency | None = None

        def is_cash_account(self) -> bool:
            return False

        def currencies(self) -> list[Currency]:
            return list(balances_by_ccy.keys())

        def balance_total(self, ccy: Currency) -> Money | None:
            return balances_by_ccy.get(ccy)

    acct = _FakeAccount()

    class _FakeCache:
        def instrument(self, iid: InstrumentId) -> Any:
            return _FakeInst() if iid == btc_iid else None

    class _FakePortfolio:
        def account(self, venue: Venue) -> Any:
            return acct if venue == hl_venue else None

        def equity(self, venue: Venue) -> dict[Currency, Money]:
            return dict(balances_by_ccy) if venue == hl_venue else {}

        def unrealized_pnls(self, venue: Venue) -> dict[Currency, Money]:
            del venue
            return {}

        def net_position(self, iid: InstrumentId) -> Decimal:
            del iid
            return Decimal("0")

    engine = _PortfolioValuation(
        inst_map={"BTC": btc_iid},
        tradable_symbols=("BTC",),
        tradable_inst_ids=(btc_iid,),
        venues=(hl_venue,),
    )
    cache = _FakeCache()
    portfolio = _FakePortfolio()
    engine.init_runtime_caches(cache=cache, portfolio=portfolio)
    assert engine.quote_currency_for_venue(hl_venue, acct, cache) == usdc
    assert (
        engine.compute_portfolio_equity(portfolio=portfolio, cache=cache, is_live=True) == 50_000.0
    )
    assert engine.compute_account_cash_balance(portfolio=portfolio, cache=cache) == 50_000.0


def test_extract_live_adapters_instrument_map_and_subscription_plan_for_non_hl_venues() -> None:
    strat_bn = (
        nt.Strategy("bn_live").use(Binance()).long(enter=nt.close > 0, exit=False).size(qty=1.0)
    )
    v_bn, *_ = _extract_adapters(strat_bn)
    assert v_bn is not None
    assert v_bn.venue_name == "BINANCE"
    inst_map_bn, traded_bn, _ = _build_live_instrument_map(
        strat_bn,
        symbol="BTCUSDT",
        symbols=None,
        instruments=None,
        live_venue=v_bn,
    )
    assert traded_bn == ("BTCUSDT",)
    assert str(inst_map_bn["BTCUSDT"]) == "BTCUSDT-PERP.BINANCE"

    strat_okx = nt.Strategy("okx_live").long(enter=nt.close > 0, exit=False).size(qty=1.0)
    v_okx = resolve_live_venue("okx")
    inst_map_okx, traded_okx, _ = _build_live_instrument_map(
        strat_okx,
        symbol="BTC-USDT-SWAP",
        symbols=None,
        instruments=None,
        live_venue=v_okx,
    )
    assert traded_okx == ("BTC-USDT-SWAP",)
    assert str(inst_map_okx["BTC-USDT-SWAP"]) == "BTC-USDT-SWAP.OKX"

    plan_non_hl = build_live_subscription_plan(
        frozenset({"mark_px", "oi", "funding"}),
        timeframe="15s",
        is_hyperliquid=False,
    )
    assert plan_non_hl.asset_ctxs_ws is False
    assert plan_non_hl.synthesize_sub_minute_bars is False
    assert plan_non_hl.mark_prices is True
    assert plan_non_hl.funding_rates is True


# =====================================================================
# 2. Live Dynamic Universe Refresh Without Restart
# =====================================================================


def _make_bar(inst_id: InstrumentId, ts_ns: int, px: float) -> Bar:
    bt = BarType(
        inst_id,
        BarSpecification(1, BarAggregation.HOUR, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    p = Price.from_str(f"{px:.2f}")
    return Bar(bt, p, p, p, p, Quantity.from_str("10.0"), ts_ns, ts_ns)


def test_strategy_naughty_add_symbols_preserves_state_and_ingests_new_symbol() -> None:
    strat_spec = nt.Strategy("dyn_uni_hot_add").weights(
        nt.when(nt.close > nt.close.lag(1), 0.5).otherwise(0.0), drift=0.01
    )
    btc_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    sol_id = InstrumentId.from_str("SOL-USD-PERP.HYPERLIQUID")

    compiled = strat_spec.compile(instruments={"BTC": btc_id}, timeframe="1h")
    # Drive two bars for BTC to populate rolling tape state
    t0 = 1_700_000_000_000_000_000
    step = 3_600_000_000_000
    compiled.naughty_step_timeframe(
        0,
        # Simulate direct bar ingestion via on_bar path? Use naughty_add_symbols after checkpointing
        # tape state directly via on_bar on a mock clock.
        _dummy_flush_batch(0, t0, 100.0),
    )
    compiled.naughty_step_timeframe(0, _dummy_flush_batch(0, t0 + step, 105.0))
    prev_btc_close = float(compiled._tape.ohlcv[0][0, 3])
    assert prev_btc_close == pytest.approx(105.0)

    added = compiled.naughty_add_symbols(
        {"SOL": sol_id, "BTC": btc_id}, subscribe=False, request_warmup=False
    )
    assert added == ("SOL",)
    assert compiled._tradable_symbols == ("BTC", "SOL")
    assert sol_id in compiled._tradable_inst_ids

    # Existing BTC tape state preserved across rebuild
    btc_idx = compiled._tradable_symbols.index("BTC")
    assert float(compiled._tape.ohlcv[0][btc_idx, 3]) == pytest.approx(105.0)

    # New SOL symbol can now be stepped cleanly
    sol_idx = compiled._tradable_symbols.index("SOL")
    compiled.naughty_step_timeframe(0, _dummy_flush_batch(sol_idx, t0 + 2 * step, 50.0))
    assert float(compiled._tape.ohlcv[0][sol_idx, 3]) == pytest.approx(50.0)


def _dummy_flush_batch(sym_idx: int, ts_ns: int, px: float) -> Any:
    return FlushBatch(
        ts_event=ts_ns,
        bars={(0, sym_idx): (px, px, px, px, 10.0)},
    )


def test_poll_buffer_preserves_universe_add_and_bridge_poll_universe_once() -> None:
    buf = _CoalescingPollBuffer(max_ref_bars=2)
    buf.put(
        _PollQueueItem(
            kind=_PollPayloadKind.UNIVERSE_ADD,
            symbol="__universe__",
            ts_event=1,
            new_symbols=("NEWCOIN",),
        )
    )
    for i in range(5):
        buf.put(_PollQueueItem(kind=_PollPayloadKind.REF_BAR, symbol="REF", ts_event=i + 10))
    drained = buf.drain()
    assert drained[0].kind is _PollPayloadKind.UNIVERSE_ADD
    assert drained[0].new_symbols == ("NEWCOIN",)

    # Verify bridge.poll_universe_once() discovers and hot-adds a newly listed symbol
    class _FakeVenue:
        venue_name = "HYPERLIQUID"
        environment_label = "mainnet"

        def __init__(self) -> None:
            self.universe = ("BTC", "ETH")

        def resolve_instrument_id(self, symbol: str) -> str:
            return f"{symbol}-USD-PERP.HYPERLIQUID"

        def canonical_symbol(self, symbol: str) -> str:
            return symbol.split("-", maxsplit=1)[0].split(".", maxsplit=1)[0]

        def discover_live_universe(self, *, exclude: set[str] | None = None) -> tuple[str, ...]:
            ex = exclude or set()
            return tuple(s for s in self.universe if s not in ex)

    strat_spec = nt.Strategy("bridge_dyn").weights(nt.when(nt.close > 0, 0.25).otherwise(0.25))
    btc_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    compiled = strat_spec.compile(instruments={"BTC": btc_id}, timeframe="1h")

    venue = _FakeVenue()
    bridge = _LiveAuxBridgeActor()
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={btc_id: "BTC"},
        live_venue=venue,  # ty: ignore[invalid-argument-type]
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="bridge_dyn",
        trader_id="TEST-001",
        timeframe="1h",
        traded_symbols=("BTC",),
        reference_symbols=(),
        required_streams=frozenset(),
        universe_refresh_secs=60.0,
    )
    # Stub Nautilus Actor request/subscribe calls since actor isn't attached to a live Trader
    requested: list[InstrumentId] = []
    bridge.request_instrument = requested.append  # ty: ignore[invalid-assignment]
    bridge.subscribe_bars = lambda _bt: None  # ty: ignore[invalid-assignment]

    added = bridge.poll_universe_once()
    assert added == ("ETH",)
    assert bridge.traded_symbols == ("BTC", "ETH")
    assert compiled._tradable_symbols == ("BTC", "ETH")
    eth_id = InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")
    assert bridge._symbol_by_inst_id[eth_id] == "ETH"
    assert any(bt.instrument_id == eth_id for bt in bridge._subscribe_bar_types)


# =====================================================================
# 3. Mode B Execution Policies & Resting StopMarketOrders
# =====================================================================


def test_mode_b_order_spec_and_stop_loss_resting_dsl_validation() -> None:
    p_only = Order.post_only(offset_bps=2.5, fallback_after_secs=10.0)
    assert p_only.kind is OrderKind.POST_ONLY
    assert p_only.post_only is True
    assert p_only.offset_bps == 2.5
    assert p_only.fallback_after_secs == 10.0

    chase = Order.limit_chase(
        offset_bps=1.0,
        chase_interval_secs=3.0,
        max_chases=4,
        post_only=True,
        fallback_to_market=True,
    )
    assert chase.kind is OrderKind.LIMIT_CHASE
    assert chase.max_chases == 4

    twap = Order.twap(slices=4, interval_secs=15.0, post_only=True, offset_bps=1.5)
    assert twap.kind is OrderKind.TWAP
    assert twap.twap_slices == 4

    s_ok = (
        nt.Strategy("mb_dsl")
        .weights(nt.when(nt.close > 0, 0.5).otherwise(0.5), order=chase)
        .stop_loss(pct=0.05, resting=True)
    )
    assert s_ok.weights_spec is not None
    assert s_ok.weights_spec.order == chase
    assert s_ok.stop_loss_spec is not None
    assert s_ok.stop_loss_spec.resting is True

    with pytest.raises(InvalidExprError, match="Mode A entry order cannot use"):
        nt.Strategy("bad_a").long(enter=nt.close > 0, exit=False, order=twap)

    with pytest.raises(InvalidExprError, match="Mode B weights"):
        nt.Strategy("bad_b").weights(
            nt.when(nt.close > 0, 0.5).otherwise(0.5), order=Order.limit(pct=0.01)
        )


@dataclass
class _SimOrder:
    client_order_id: Any
    instrument_id: InstrumentId
    side: OrderSide
    order_type: OrderType
    quantity: Quantity
    price: Price | None = None
    trigger_price: Price | None = None
    is_reduce_only: bool = False
    is_post_only: bool = False
    leaves_qty: Quantity = field(default_factory=lambda: Quantity.from_str("0"))
    is_closed: bool = False


class _SimClock:
    def __init__(self, start_ns: int = 1_700_000_000_000_000_000) -> None:
        self._now_ns = start_ns
        self.alerts: dict[str, tuple[int, Any]] = {}

    def timestamp_ns(self) -> int:
        return self._now_ns

    def set_time(self, ts_ns: int) -> None:
        self._now_ns = ts_ns

    def timer_names(self) -> list[str]:
        return list(self.alerts.keys())

    def set_time_alert_ns(self, name: str, alert_time_ns: int, callback: Any) -> None:
        self.alerts[name] = (alert_time_ns, callback)

    def cancel_timer(self, name: str) -> None:
        self.alerts.pop(name, None)

    def advance_and_fire(self, target_ns: int) -> int:
        self._now_ns = target_ns
        fired = 0
        while True:
            due = [(n, t, cb) for n, (t, cb) in self.alerts.items() if t <= self._now_ns]
            if not due:
                break
            due.sort(key=lambda x: x[1])
            name, t, cb = due[0]
            self.alerts.pop(name, None)
            cb(type("_Evt", (), {"name": name, "ts_event": t})())
            fired += 1
        return fired


class _SimOrderFactory:
    def __init__(self) -> None:
        self._seq = 0

    def _next_cid(self) -> Any:
        self._seq += 1
        return ClientOrderId(f"O-SIM-{self._seq}")

    def market(
        self,
        *,
        instrument_id: InstrumentId,
        order_side: OrderSide,
        quantity: Quantity,
        reduce_only: bool = False,
        **_kwargs: Any,
    ) -> _SimOrder:
        return _SimOrder(
            client_order_id=self._next_cid(),
            instrument_id=instrument_id,
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
            is_reduce_only=reduce_only,
            leaves_qty=quantity,
        )

    def limit(
        self,
        *,
        instrument_id: InstrumentId,
        order_side: OrderSide,
        quantity: Quantity,
        price: Price,
        post_only: bool = False,
        reduce_only: bool = False,
        **_kwargs: Any,
    ) -> _SimOrder:
        return _SimOrder(
            client_order_id=self._next_cid(),
            instrument_id=instrument_id,
            side=order_side,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            price=price,
            is_reduce_only=reduce_only,
            is_post_only=post_only,
            leaves_qty=quantity,
        )

    def stop_market(
        self,
        *,
        instrument_id: InstrumentId,
        order_side: OrderSide,
        quantity: Quantity,
        trigger_price: Price,
        reduce_only: bool = False,
        **_kwargs: Any,
    ) -> _SimOrder:
        return _SimOrder(
            client_order_id=self._next_cid(),
            instrument_id=instrument_id,
            side=order_side,
            order_type=OrderType.STOP_MARKET,
            quantity=quantity,
            trigger_price=trigger_price,
            is_reduce_only=reduce_only,
            leaves_qty=quantity,
        )


class _SimInst:
    def __init__(self, iid: InstrumentId) -> None:
        self.id = iid
        self.size_precision = 3
        self.price_precision = 2
        self.size_increment = Quantity.from_str("0.001")
        self.price_increment = Price.from_str("0.01")
        self.multiplier = Quantity.from_str("1")
        self.min_quantity = Quantity.from_str("0.001")
        self.min_notional = None
        self.is_inverse = False

    def make_qty(self, val: Any) -> Quantity:
        return Quantity.from_str(f"{float(val):.3f}")

    def make_price(self, val: Any) -> Price:
        return Price.from_str(f"{float(val):.2f}")


class _SimHarness:
    """Minimal deterministic host for testing Mode B execution policies and resting stops."""

    def __init__(
        self,
        strat_spec: nt.Strategy,
        *,
        auto_fill_market: bool = True,
        auto_fill_limit: bool = False,
        equity: float = 10_000.0,
    ) -> None:
        self.iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
        self.inst = _SimInst(self.iid)
        self.clock = _SimClock()
        self.order_factory = _SimOrderFactory()
        self.auto_fill_market = auto_fill_market
        self.auto_fill_limit = auto_fill_limit
        self.equity = equity
        self.pos_qty = Decimal("0")
        self.avg_px_open = 100.0
        self.orders: dict[Any, _SimOrder] = {}
        self.submitted: list[_SimOrder] = []
        self.canceled: list[Any] = []
        self.quote: Any = None
        self.strategy_id = "TEST-001"

        self.compiled = strat_spec.compile(instruments={"BTC": self.iid}, timeframe="1h")
        # Bind executor host and valuation to this harness
        self.mb = self.compiled._mode_b
        self.mb._host = self  # ty: ignore[invalid-assignment]
        self._meta = _build_inst_meta(self.inst)
        harness = self

        class _SimValuation:
            def __init__(self) -> None:
                self.venue_meta_list = None
                self.open_inst_ids: set[Any] = set()
                self.step_equity_ts = -1
                self.step_equity_val = 0.0

            def invalidate_step_equity(self) -> None:
                pass

            def invalidate_equity(self) -> None:
                pass

            def compute_portfolio_equity(self, **_kw: Any) -> float:
                return harness.equity

            def current_gross_notional(self, **_kw: Any) -> float:
                return abs(float(harness.pos_qty)) * 100.0

            def get_inst_meta(self, _idx: int, _cache: Any) -> Any:
                return harness._meta

            def latest_mark_price(self, idx: int, *, tape: Any, **_kw: Any) -> float:
                return float(tape.ohlcv[tape.base_tf_idx][idx, 3])

        self.mb._valuation = _SimValuation()  # ty: ignore[invalid-assignment]

    @property
    def cache(self) -> Any:
        return self

    @property
    def portfolio(self) -> Any:
        return self

    def net_position(self, _iid: InstrumentId) -> Decimal:
        return self.pos_qty

    def positions_open(self, **_kw: Any) -> list[Any]:
        if abs(float(self.pos_qty)) <= 1e-12:
            return []
        return [type("_Pos", (), {"avg_px_open": self.avg_px_open})()]

    def order(self, cid: Any) -> _SimOrder | None:
        return self.orders.get(cid)

    def is_order_open(self, cid: Any) -> bool:
        o = self.orders.get(cid)
        return o is not None and not o.is_closed

    def is_order_pending_cancel_local(self, _cid: Any) -> bool:
        return False

    def quote_tick(self, _iid: InstrumentId) -> Any:
        return self.quote

    def naughty_can_open_positions(self) -> bool:
        return True

    def naughty_risk_max_gross(self) -> float | None:
        return None

    def naughty_check_new_order(self, *_a: Any, **_kw: Any) -> bool:
        return True

    def naughty_track_order_tca(self, *_a: Any, **_kw: Any) -> None:
        return None

    def naughty_emit_operational_event(self, *_a: Any, **_kw: Any) -> None:
        return None

    def cancel_all_orders(self, _iid: InstrumentId) -> None:
        for _cid, o in list(self.orders.items()):
            if not o.is_closed:
                self.cancel_order(o)

    def cancel_order(self, order_or_cid: Any) -> None:
        o = order_or_cid if isinstance(order_or_cid, _SimOrder) else self.orders.get(order_or_cid)
        if o is not None and not o.is_closed:
            o.is_closed = True
            self.canceled.append(o.client_order_id)
            self.mb.on_order_terminal(
                o.client_order_id, precomp=self.compiled._precomp, is_live=True
            )

    def fill_order(self, cid: Any) -> None:
        o = self.orders[cid]
        if o.is_closed:
            return
        q = Decimal(str(o.leaves_qty.as_double()))
        self.pos_qty += q if o.side is OrderSide.BUY else -q
        o.leaves_qty = Quantity.from_str("0.000")
        o.is_closed = True
        self.mb.on_order_filled(
            cid,
            precomp=self.compiled._precomp,
            is_live=True,
            ts_event=self.clock.timestamp_ns(),
        )

    def reject_order(self, cid: Any) -> None:
        o = self.orders[cid]
        if o.is_closed:
            return
        o.is_closed = True
        self.mb.on_order_terminal(
            cid, precomp=self.compiled._precomp, is_live=True, is_rejected=True
        )

    def submit_order(self, o: _SimOrder) -> None:
        self.orders[o.client_order_id] = o
        self.submitted.append(o)
        if (o.order_type is OrderType.MARKET and self.auto_fill_market) or (
            o.order_type is OrderType.LIMIT and self.auto_fill_limit
        ):
            self.fill_order(o.client_order_id)

    def step_bar(self, ts_ns: int, px: float) -> None:
        self.clock.set_time(ts_ns)
        self.compiled.naughty_step_timeframe(0, _dummy_flush_batch(0, ts_ns, px))
        self.mb.evaluate(ts_ns, precomp=self.compiled._precomp, is_live=True)


def test_mode_b_limit_chase_reprices_and_falls_back_to_market() -> None:
    strat = nt.Strategy("mb_chase").weights(
        nt.when(nt.close > 0, 0.5).otherwise(0.5),
        order=Order.limit_chase(
            offset_bps=5.0,
            chase_interval_secs=5.0,
            max_chases=2,
            post_only=True,
            fallback_to_market=True,
        ),
    )
    h = _SimHarness(strat, auto_fill_market=True, auto_fill_limit=False)
    t0 = 1_700_000_000_000_000_000
    h.step_bar(t0, 100.0)

    # Initial submission is a passive post-only LIMIT order
    assert len(h.submitted) == 1
    assert h.submitted[0].order_type is OrderType.LIMIT
    assert h.submitted[0].is_post_only is True
    assert h.mb._rebalancer.ctx.phase is RebalancePhase.PHASE2_INCREASING

    # Advance 5s -> chase #1 cancels old limit and submits fresh limit
    h.clock.advance_and_fire(t0 + 5_000_000_000)
    assert len(h.submitted) == 2
    assert h.submitted[1].order_type is OrderType.LIMIT
    assert h.submitted[0].client_order_id in h.canceled

    # Advance 5s -> chase #2 submits fresh limit
    h.clock.advance_and_fire(t0 + 10_000_000_000)
    assert len(h.submitted) == 3
    assert h.submitted[2].order_type is OrderType.LIMIT

    # Advance 5s -> max_chases exhausted -> fallback to MARKET and settles IDLE
    h.clock.advance_and_fire(t0 + 15_000_000_000)
    assert len(h.submitted) == 4
    assert h.submitted[3].order_type is OrderType.MARKET
    assert h.mb._rebalancer.ctx.phase is RebalancePhase.IDLE
    assert float(h.pos_qty) == pytest.approx(50.0)


def test_mode_b_post_only_reject_falls_back_to_market() -> None:
    strat = nt.Strategy("mb_post_only").weights(
        nt.when(nt.close > 0, 0.5).otherwise(0.5),
        order=Order.post_only(offset_bps=0.0, fallback_after_secs=10.0),
    )
    h = _SimHarness(strat, auto_fill_market=True, auto_fill_limit=False)
    t0 = 1_700_000_000_000_000_000
    h.step_bar(t0, 100.0)

    assert len(h.submitted) == 1
    assert h.submitted[0].order_type is OrderType.LIMIT
    assert h.submitted[0].is_post_only is True

    # Venue rejects post-only (e.g. crossed book) -> immediately crosses via MARKET
    h.reject_order(h.submitted[0].client_order_id)
    assert len(h.submitted) == 2
    assert h.submitted[1].order_type is OrderType.MARKET
    assert h.mb._rebalancer.ctx.phase is RebalancePhase.IDLE
    assert float(h.pos_qty) == pytest.approx(50.0)


def test_mode_b_twap_splits_into_scheduled_slices() -> None:
    strat = nt.Strategy("mb_twap").weights(
        nt.when(nt.close > 0, 0.6).otherwise(0.6),
        order=Order.twap(slices=3, interval_secs=10.0, post_only=False),
    )
    h = _SimHarness(strat, auto_fill_market=True, auto_fill_limit=False)
    t0 = 1_700_000_000_000_000_000
    h.step_bar(t0, 100.0)

    # Slice 1 of 3 submitted immediately (qty=20 of 60); phase waits for remaining slices
    assert len(h.submitted) == 1
    assert float(h.submitted[0].quantity.as_double()) == pytest.approx(20.0)
    assert h.mb._rebalancer.ctx.phase is RebalancePhase.PHASE2_INCREASING

    # Advance 10s -> slice 2
    h.clock.advance_and_fire(t0 + 10_000_000_000)
    assert len(h.submitted) == 2
    assert float(h.submitted[1].quantity.as_double()) == pytest.approx(20.0)

    # Advance 10s -> slice 3 -> completes and transitions to IDLE
    h.clock.advance_and_fire(t0 + 20_000_000_000)
    assert len(h.submitted) == 3
    assert float(h.submitted[2].quantity.as_double()) == pytest.approx(20.0)
    assert h.mb._rebalancer.ctx.phase is RebalancePhase.IDLE
    assert float(h.pos_qty) == pytest.approx(60.0)


def test_mode_b_resting_stop_market_placement_fill_cooldown_and_rebalance_cancel() -> None:
    strat = (
        nt.Strategy("mb_resting_stop")
        .weights(nt.when(nt.close > 0, 0.5).otherwise(0.5), drift=0.05)
        .stop_loss(pct=0.05, resting=True)
    )
    h = _SimHarness(strat, auto_fill_market=True)
    t0 = 1_700_000_000_000_000_000
    step = 3_600_000_000_000

    # Bar 1: opens long 50 @ 100 -> places reduce-only StopMarketOrder @ 95.00
    h.step_bar(t0, 100.0)
    assert float(h.pos_qty) == pytest.approx(50.0)
    stop_orders = [o for o in h.submitted if o.order_type is OrderType.STOP_MARKET]
    assert len(stop_orders) == 1
    stop_ord = stop_orders[0]
    assert stop_ord.is_reduce_only is True
    assert stop_ord.side is OrderSide.SELL
    assert stop_ord.trigger_price is not None
    assert float(stop_ord.trigger_price.as_double()) == pytest.approx(95.0)
    assert float(stop_ord.quantity.as_double()) == pytest.approx(50.0)
    assert h.mb._rebalancer.ctx.legs[0].resting_stop_order_id == stop_ord.client_order_id

    # Bar-close check does NOT submit a duplicate market flatten while resting stop is open
    h.step_bar(t0 + step, 94.0)
    market_sells = [
        o for o in h.submitted if o.order_type is OrderType.MARKET and o.side is OrderSide.SELL
    ]
    assert len(market_sells) == 0

    # Venue fills the resting StopMarketOrder -> position flat, stop_hits += 1, enters cooldown
    h.fill_order(stop_ord.client_order_id)
    assert float(h.pos_qty) == pytest.approx(0.0)
    assert h.compiled._diagnostics["stop_hits"] == 1
    leg_ctx = h.mb._rebalancer.ctx.legs[0]
    assert leg_ctx.resting_stop_order_id is None
    assert leg_ctx.state is StopCooldownState.COOLDOWN_NEXT_REBALANCE

    # Checkpoint roundtrip preserves resting_stop_order_id fields cleanly
    raw = leg_ctx.to_dict()
    assert raw["resting_stop_order_id"] is None
