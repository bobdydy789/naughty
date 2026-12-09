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
    """Finalize cyclic Nautilus PyO3 objects on the main thread between test modules.

    Prevents ``PytestUnraisableExceptionWarning`` when GC later runs on a background
    worker thread (e.g. WebSocket or poller threads) and drops main-thread-bound
    NautilusTrader Rust objects.
    """
    yield
    gc.collect()


def make_bar_type(
    inst_id: InstrumentId,
    step: int = 1,
    agg: BarAggregation = BarAggregation.HOUR,
) -> BarType:
    """Build an external ``LAST`` Nautilus ``BarType`` for ``inst_id``."""
    return BarType(
        inst_id,
        BarSpecification(step, agg, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )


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
) -> CryptoPerpetual:
    """Build a standard linear USDT-settled ``CryptoPerpetual`` test instrument."""
    inst_id = InstrumentId.from_str(f"{symbol}.{venue_name}")
    base_code = symbol[:-4] if symbol.endswith("USDT") else symbol
    usdt = Currency.from_str("USDT")
    kwargs: dict[str, Any] = {
        "instrument_id": inst_id,
        "raw_symbol": Symbol(symbol),
        "base_currency": Currency.from_str(base_code),
        "quote_currency": usdt,
        "settlement_currency": usdt,
        "is_inverse": False,
        "price_precision": 2,
        "size_precision": 3,
        "price_increment": Price.from_str("0.01"),
        "size_increment": Quantity.from_str("0.001"),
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
    out: list[Bar] = []
    for ts, o_px, h_px, l_px, c_px, vol in ohlcv_rows:
        hi = max(h_px, o_px, c_px)
        lo = min(l_px, o_px, c_px)
        out.append(
            Bar(
                bt,
                inst.make_price(o_px),
                inst.make_price(hi),
                inst.make_price(lo),
                inst.make_price(c_px),
                inst.make_qty(vol),
                ts,
                ts,
            )
        )
    return out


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
    bt = make_bar_type(inst.id, step=step, agg=agg)
    out: list[Bar] = []
    for idx, c_px in enumerate(closes):
        ts = start_ns + (idx + 1) * step_ns
        out.append(
            Bar(
                bt,
                inst.make_price(c_px),
                inst.make_price(c_px + 1.0),
                inst.make_price(max(0.01, c_px - 1.0)),
                inst.make_price(c_px),
                inst.make_qty(volume),
                ts,
                ts,
            )
        )
    return out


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
    hi_vals = (
        [float(v) for v in highs]
        if highs is not None
        else [max(o, c) + 0.5 for o, c in zip(opens, closes, strict=True)]
    )
    lo_vals = (
        [float(v) for v in lows]
        if lows is not None
        else [min(o, c) - 0.5 for o, c in zip(opens, closes, strict=True)]
    )
    vols = (
        [float(flat_volume)] * n_bars
        if flat_volume is not None
        else [10.0 + float(i % 5) for i in range(n_bars)]
    )
    data: dict[str, Any] = {
        "ts_event": pl.Series("ts_event", ts_list, dtype=pl.Int64),
        "open": opens,
        "high": hi_vals,
        "low": lo_vals,
        "close": closes,
        "volume": vols,
    }
    if aux_cols is not None:
        for k, vals in aux_cols.items():
            data[k] = [float(v) for v in vals]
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
) -> dict[str, Any]:
    """Run a compiled ``NaughtyStrategy`` on a Nautilus ``BacktestEngine`` and return snapshots."""
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggerConfig(bypass_logging=True)))
    try:
        venues = list(dict.fromkeys(inst.id.venue for inst in instruments))
        ccy = Currency.from_str(base_currency_code)
        for v in venues:
            engine.add_venue(
                venue=v,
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
        positions = [*engine.cache.position_snapshots(), *engine.cache.positions()]
        dedup_pos: list[Any] = []
        seen: set[tuple[str, int]] = set()
        for p in sorted(positions, key=lambda x: (int(x.ts_opened), str(x.id))):
            k = (str(p.instrument_id), int(p.ts_opened))
            if k not in seen:
                seen.add(k)
                dedup_pos.append(p)

        orders = list(engine.cache.orders())
        net_positions = {
            str(inst.id): float(engine.portfolio.net_position(inst.id)) for inst in instruments
        }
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
            "orders": orders,
            "positions": dedup_pos,
            "net_positions": net_positions,
            "final_equity": final_eq,
            "watched": strategy.naughty_watched_records(),
            "diagnostics": strategy.naughty_diagnostics(),
            "equity_points": eq_pts,
        }
    finally:
        engine.dispose()


def make_hl_instrument(
    coin: str = "BTC",
    *,
    fees: Fees | None = None,
    price_precision: int = 2,
) -> CryptoPerpetual:
    """Build a synthetic Hyperliquid USDT/USDC perpetual test instrument."""
    venue_spec = resolve_venue_spec("HYPERLIQUID_PERP", fees=fees)
    inst = build_synthetic_instrument(
        alias=coin,
        instrument_id=InstrumentId.from_str(f"{coin}-USD-PERP.HYPERLIQUID"),
        venue_spec=venue_spec,
        price_precision=price_precision,
    )
    assert isinstance(inst, CryptoPerpetual)
    return inst


def make_ohlcv_df(
    prices: Sequence[float],
    *,
    start_dt: datetime = datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
    step: timedelta = timedelta(hours=1),
    volume: float = 100.0,
    spread: Sequence[float] | None = None,
    aux_cols: Mapping[str, Sequence[float]] | None = None,
) -> pl.DataFrame:
    """Build a timestamped Polars OHLCV DataFrame from a close-price sequence."""
    data: dict[str, Any] = {
        "timestamp": [start_dt + step * (i + 1) for i in range(len(prices))],
        "open": [float(p) - 0.25 for p in prices],
        "high": [float(p) + 1.0 for p in prices],
        "low": [float(p) - 1.0 for p in prices],
        "close": [float(p) for p in prices],
        "volume": [float(volume)] * len(prices),
    }
    if spread is not None:
        data["spread"] = [float(s) for s in spread]
    if aux_cols is not None:
        for col, vals in aux_cols.items():
            data[col] = [float(v) for v in vals]
    return pl.DataFrame(data)


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 3.0,
    interval: float = 0.01,
) -> bool:
    """Poll ``predicate`` until it returns ``True`` or ``timeout`` seconds elapse."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


async def async_wait_until(
    predicate: Callable[[], bool],
    *,
    max_wait: float = 3.0,
    interval: float = 0.01,
) -> None:
    """Async-poll ``predicate`` until ``True`` or raise ``TimeoutError``."""
    steps = max(1, int(max_wait / interval))
    for _ in range(steps):
        if predicate():
            return
        await asyncio.sleep(interval)
    if not predicate():
        raise TimeoutError("Timed out waiting for condition.")
