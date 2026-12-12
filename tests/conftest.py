"""Shared pytest configuration, teardown hooks, and reusable test builders."""

import asyncio
import gc
import math
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig
from nautilus_trader.execution import DefaultFillModel, MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    AggregationSource,
    Bar,
    BarAggregation,
    BarSpecification,
    BarType,
    CryptoPerpetual,
    Currency,
    CurrencyPair,
    InstrumentId,
    Money,
    OmsType,
    Price,
    PriceType,
    Quantity,
    Symbol,
)

from naughty.runner import Fees, build_synthetic_instrument, resolve_venue_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from naughty.compiler import NaughtyStrategy

T0_NS = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z (divisible by 1h, 4h, 1d)
MIN_NS = 60_000_000_000
HOUR_NS = 3_600_000_000_000
DAY_NS = 86_400_000_000_000


@pytest.fixture(scope="module", autouse=True)
def _collect_unsendable_pyo3_on_main_thread() -> Generator[None]:
    """Finalize cyclic Nautilus PyO3 objects on the main thread between test modules."""
    yield
    gc.collect()


def make_bar_type(
    inst_id: InstrumentId, step: int = 1, agg: BarAggregation = BarAggregation.HOUR
) -> BarType:
    """Build an external ``LAST`` Nautilus ``BarType`` for ``inst_id``."""
    return BarType(inst_id, BarSpecification(step, agg, PriceType.LAST), AggregationSource.EXTERNAL)


def make_linear_perp(
    symbol: str = "BTCUSDT",
    venue_name: str = "BINANCE",
    *,
    multiplier: float = 1.0,
    min_qty: str = "0.001",
    min_notional: float = 5.0,
    margin_init: str = "0.05",
    margin_maint: str = "0.025",
    lot_size: str | None = None,
    size_increment: str = "0.001",
) -> CryptoPerpetual:
    """Build a standard linear USDT-settled ``CryptoPerpetual`` test instrument."""
    usdt = Currency.from_str("USDT")
    increment = Quantity.from_str(size_increment)
    kwargs: dict[str, Any] = {
        "instrument_id": InstrumentId.from_str(f"{symbol}.{venue_name}"),
        "raw_symbol": Symbol(symbol),
        "base_currency": Currency.from_str(symbol.removesuffix("USDT") or symbol),
        "quote_currency": usdt,
        "settlement_currency": usdt,
        "is_inverse": False,
        "price_precision": 2,
        "size_precision": increment.precision,
        "price_increment": Price.from_str("0.01"),
        "size_increment": increment,
        "ts_event": 0,
        "ts_init": 0,
        "multiplier": Quantity.from_str(f"{multiplier:.3f}"),
        "min_quantity": Quantity.from_str(min_qty),
        "min_notional": Money(min_notional, usdt),
        "margin_init": Decimal(margin_init),
        "margin_maint": Decimal(margin_maint),
    }
    if lot_size is not None:
        kwargs["lot_size"] = Quantity.from_str(lot_size)
    return CryptoPerpetual(**kwargs)


def make_bars(
    inst: CryptoPerpetual | CurrencyPair,
    ohlcv_rows: Sequence[tuple[int, float, float, float, float, float]],
    *,
    step: int = 1,
    agg: BarAggregation = BarAggregation.HOUR,
) -> list[Bar]:
    """Build Nautilus ``Bar`` objects from ``(ts_ns, open, high, low, close, vol)`` tuples."""
    bt = make_bar_type(inst.id, step=step, agg=agg)
    return [
        Bar(
            bt,
            inst.make_price(o_px),
            inst.make_price(max(h_px, o_px, c_px)),
            inst.make_price(min(l_px, o_px, c_px)),
            inst.make_price(c_px),
            inst.make_qty(vol),
            ts,
            ts,
        )
        for ts, o_px, h_px, l_px, c_px, vol in ohlcv_rows
    ]


def make_bars_from_closes(
    inst: CryptoPerpetual | CurrencyPair,
    closes: Sequence[float],
    *,
    start_ns: int = T0_NS,
    step_ns: int = HOUR_NS,
    step: int = 1,
    agg: BarAggregation = BarAggregation.HOUR,
    volume: float = 1_000.0,
) -> list[Bar]:
    """Build synthetic Nautilus ``Bar`` objects from a sequence of close prices."""
    rows = [
        (start_ns + (i + 1) * step_ns, px, px + 1.0, max(0.01, px - 1.0), px, volume)
        for i, px in enumerate(closes)
    ]
    return make_bars(inst, rows, step=step, agg=agg)


def make_bar_df(
    start_dt: datetime,
    n_bars: int,
    step_minutes: int = 3,
    *,
    base_price: float = 100.0,
    prices: Sequence[float] | None = None,
    highs: Sequence[float] | None = None,
    lows: Sequence[float] | None = None,
    aux_cols: Mapping[str, Sequence[float]] | None = None,
    flat_volume: float | None = None,
) -> pl.DataFrame:
    """Build a causal Polars OHLCV (+ optional aux streams) DataFrame for tests."""
    ts_list = [
        int((start_dt + timedelta(minutes=step_minutes * (i + 1))).timestamp() * 1_000_000_000)
        for i in range(n_bars)
    ]
    closes = (
        [float(p) for p in prices]
        if prices is not None
        else [base_price + 0.5 * math.sin(i * 0.4) + 0.1 * i for i in range(n_bars)]
    )
    opens = [closes[0], *closes[:-1]]
    data: dict[str, Any] = {
        "ts_event": pl.Series("ts_event", ts_list, dtype=pl.Int64),
        "open": opens,
        "high": [float(v) for v in highs]
        if highs is not None
        else [max(o, c) + 0.5 for o, c in zip(opens, closes, strict=True)],
        "low": [float(v) for v in lows]
        if lows is not None
        else [min(o, c) - 0.5 for o, c in zip(opens, closes, strict=True)],
        "close": closes,
        "volume": [float(flat_volume)] * n_bars
        if flat_volume is not None
        else [10.0 + float(i % 5) for i in range(n_bars)],
    }
    if aux_cols is not None:
        data.update({col: [float(v) for v in vals] for col, vals in aux_cols.items()})
    return pl.DataFrame(data)


def run_engine(
    strategy: NaughtyStrategy,
    *,
    instruments: Sequence[CryptoPerpetual | CurrencyPair],
    bars: Sequence[Bar],
    capital: float = 100_000.0,
    base_currency_code: str = "USDT",
    account_type: AccountType = AccountType.MARGIN,
    oms_type: OmsType = OmsType.NETTING,
    maker_fee: str = "0",
    taker_fee: str = "0",
    after_run: Callable[[BacktestEngine], None] | None = None,
) -> dict[str, Any]:
    """Run a compiled ``NaughtyStrategy`` on a Nautilus ``BacktestEngine`` and return snapshots."""
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        venues = list(dict.fromkeys(inst.id.venue for inst in instruments))
        ccy = Currency.from_str(base_currency_code)
        for venue in venues:
            engine.add_venue(
                venue=venue,
                oms_type=oms_type,
                account_type=account_type,
                starting_balances=[Money(capital, ccy)],
                base_currency=None if account_type is AccountType.CASH else ccy,
                fill_model=DefaultFillModel(1.0, 0.0),
                fee_model=MakerTakerFeeModel(Decimal(maker_fee), Decimal(taker_fee)),
                allow_cash_borrowing=False,
            )
        for inst in instruments:
            engine.add_instrument(inst)
        engine.add_data(list(bars))
        engine.add_strategy(strategy)
        engine.run()
        if after_run is not None:
            after_run(engine)

        dedup_pos: dict[tuple[str, int], Any] = {}
        for pos in sorted(
            [*engine.cache.position_snapshots(), *engine.cache.positions()],
            key=lambda p: (int(p.ts_opened), str(p.id)),
        ):
            dedup_pos.setdefault((str(pos.instrument_id), int(pos.ts_opened)), pos)

        eq_pts = strategy.naughty_equity_points()
        account = engine.portfolio.account(venues[0])
        if account is not None and bool(account.is_cash_account()):
            final_eq = eq_pts[-1][1] if eq_pts else capital
        else:
            bal = account.balance_total(ccy) if account is not None else None
            unreal = engine.portfolio.unrealized_pnls(venues[0]).get(ccy)
            final_eq = (float(bal.as_double()) if bal is not None else 0.0) + (
                float(unreal.as_double()) if unreal is not None else 0.0
            )
        return {
            "orders": list(engine.cache.orders()),
            "positions": list(dedup_pos.values()),
            "net_positions": {
                str(inst.id): float(engine.portfolio.net_position(inst.id)) for inst in instruments
            },
            "final_equity": final_eq,
            "watched": strategy.naughty_watched_records(),
            "diagnostics": strategy.naughty_diagnostics(),
            "equity_points": eq_pts,
        }
    finally:
        engine.dispose()


def make_hl_instrument(
    coin: str = "BTC", *, fees: Fees | None = None, price_precision: int = 2
) -> CryptoPerpetual:
    """Build a synthetic Hyperliquid perpetual test instrument."""
    inst = build_synthetic_instrument(
        alias=coin,
        instrument_id=InstrumentId.from_str(f"{coin}-USD-PERP.HYPERLIQUID"),
        venue_spec=resolve_venue_spec("HYPERLIQUID_PERP", fees=fees),
        price_precision=price_precision,
    )
    assert isinstance(inst, CryptoPerpetual)
    return inst


def make_ohlcv_df(
    prices: Sequence[float],
    *,
    start_dt: datetime = datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
    step: timedelta = timedelta(hours=1),
    include_start: bool = False,
    timestamps: Sequence[Any] | None = None,
    opens: Sequence[float] | None = None,
    highs: Sequence[float] | None = None,
    lows: Sequence[float] | None = None,
    open_offset: float = -0.25,
    high_offset: float = 1.0,
    low_offset: float = -1.0,
    volume: float = 100.0,
    spread: Sequence[float] | None = None,
    aux_cols: Mapping[str, Sequence[float]] | None = None,
) -> pl.DataFrame:
    """Build a timestamped Polars OHLCV DataFrame from a close-price sequence."""
    offset = 0 if include_start else 1
    closes = [float(p) for p in prices]
    data: dict[str, Any] = {
        "timestamp": list(timestamps)
        if timestamps is not None
        else [start_dt + step * (i + offset) for i in range(len(closes))],
        "open": [float(v) for v in opens]
        if opens is not None
        else [c + open_offset for c in closes],
        "high": [float(v) for v in highs]
        if highs is not None
        else [c + high_offset for c in closes],
        "low": [float(v) for v in lows] if lows is not None else [c + low_offset for c in closes],
        "close": closes,
        "volume": [float(volume)] * len(closes),
    }
    if spread is not None:
        data["spread"] = [float(s) for s in spread]
    if aux_cols is not None:
        data.update({col: [float(v) for v in vals] for col, vals in aux_cols.items()})
    return pl.DataFrame(data)


def start_ledger_session(
    ledger: Any,
    run_name: str,
    capital: float,
    started_at_ns: int | None = None,
    *,
    symbols: tuple[str, ...] = ("BTC",),
    timeframe: str = "1h",
    strategy_name: str = "demo",
    mode: str = "paper",
) -> None:
    """Record a standard session_start row on a ``LiveLedger``."""
    extra = {"started_at_ns": started_at_ns} if started_at_ns is not None else {}
    ledger.record_session_start(
        run_name=run_name,
        mode=mode,
        strategy_name=strategy_name,
        trader_id=f"NAUGHTY-{mode.upper()}",
        timeframe=timeframe,
        environment="mainnet",
        symbols=symbols,
        initial_capital=capital,
        **extra,
    )


def upsert_open_position(
    ledger: Any,
    position_id: str,
    symbol: str,
    signed_qty: float,
    avg_px_open: float,
    realized_pnl: float,
    commission: float,
    ts_opened: int,
    ts_updated: int,
    *,
    mark_px: float | None = None,
) -> None:
    """Upsert an open Hyperliquid perpetual position on a ``LiveLedger``."""
    ledger.upsert_position(
        position_id=position_id,
        instrument_id=f"{symbol}-USD-PERP.HYPERLIQUID",
        symbol=symbol,
        side="LONG" if signed_qty >= 0 else "SHORT",
        qty=abs(signed_qty),
        signed_qty=signed_qty,
        avg_px_open=avg_px_open,
        mark_px=avg_px_open if mark_px is None else mark_px,
        realized_pnl=realized_pnl,
        commission=commission,
        ts_opened=ts_opened,
        ts_updated=ts_updated,
    )


def make_fill_kwargs(
    idx: int | str,
    symbol: str,
    qty: float,
    price: float,
    commission: float,
    ts_event: int,
    *,
    position_id: str | None = None,
) -> dict[str, Any]:
    """Build standard Hyperliquid taker-buy kwargs for ``LiveLedger.record_fill``."""
    return {
        "event_id": f"fill-{idx}",
        "trade_id": f"tr-{idx}",
        "client_order_id": f"c-{idx}",
        "venue_order_id": f"v-{idx}",
        "position_id": position_id or f"P-{idx}",
        "instrument_id": f"{symbol}-USD-PERP.HYPERLIQUID",
        "symbol": symbol,
        "side": "BUY",
        "order_type": "MARKET",
        "liquidity_side": "TAKER",
        "qty": qty,
        "price": price,
        "commission": commission,
        "commission_currency": "USDC",
        "ts_event": ts_event,
    }


def wait_until(
    predicate: Callable[[], bool], *, timeout: float = 3.0, interval: float = 0.01
) -> bool:
    """Poll ``predicate`` until it returns ``True`` or ``timeout`` seconds elapse."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


async def async_wait_until(
    predicate: Callable[[], bool], *, max_wait: float = 3.0, interval: float = 0.01
) -> None:
    """Async-poll ``predicate`` until ``True`` or raise ``TimeoutError``."""
    for _ in range(max(1, int(max_wait / interval))):
        if predicate():
            return
        await asyncio.sleep(interval)
    if not predicate():
        raise TimeoutError("Timed out waiting for condition.")
