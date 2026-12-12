"""Backpack perpetual post-only market maker. Run with python -m naughty.backpack_mm."""

import argparse
import asyncio
import contextlib
import gzip
import itertools
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any
lazy from collections.abc import AsyncIterator

import httpx
from rich.console import Console
from rich.progress import Progress, TaskID
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from naughty.live.feed import TradeGwSignalFeed

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Market:
    base: str
    tick: float
    lot: float
    default_qty: float

    @property
    def symbol(self) -> str:
        return f"{self.base}_USDC_PERP"

    def price(self, value: float, *, ask: bool) -> float:
        ticks = (
            math.ceil(value / self.tick - 1e-10) if ask else math.floor(value / self.tick + 1e-10)
        )
        return round(ticks * self.tick, 8)


MARKETS = {
    m.base: m
    for m in (
        Market("BTC", 0.1, 0.00001, 0.0002),
        Market("ETH", 0.01, 0.0001, 0.007),
        Market("SOL", 0.01, 0.01, 0.25),
        Market("HYPE", 0.001, 0.01, 0.25),
        Market("PAXG", 0.01, 0.0001, 0.004),
    )
}
# Requote just after the 15s life expires: the gateway places the new cycle
# while previous cancels are still in flight, so the book is only empty
# for propagation time (~1s), not half of every cycle.
CYCLE_MS = 16_000
# Rest 15s of each 30s cycle (gridsearch-validated lifetime). The gateway
# overlaps placement with previous-cycle cancels; refresh quotes fill gaps.
LIFE_MS = 15_000
MINUTE_MS = 60_000


@dataclass(frozen=True)
class Trade:
    id: int
    ms: int
    price: float
    qty: float
    buyer_maker: bool
    touch: tuple[float, float] | None = None
    index: float | None = None
    prior_index: float | None = None

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.price)
            and math.isfinite(self.qty)
            and self.price > 0
            and self.qty > 0
            and isinstance(self.buyer_maker, bool)
        ):
            raise ValueError("Invalid Backpack trade")


@dataclass(frozen=True)
class IndexTick:
    ms: int
    index: float
    close: float | None = None
    prior_close: float | None = None


@dataclass(frozen=True)
class Level:
    bid: float
    ask: float
    qty: float


@dataclass(frozen=True)
class Quotes:
    issued_at_ms: int
    expires_at_ms: int
    bid: float
    ask: float
    qty: float
    max_position_qty: float
    inventory_skew: float
    bid_reduce_only: bool
    ask_reduce_only: bool
    outer: tuple[Level, ...] = ()


class MarketMaker:
    """Quote around the index plus the recent median perpetual basis."""

    def __init__(self, market: Market, maker_bps: float, qty: float, max_position: float):
        self.market = market
        if not all(map(math.isfinite, (maker_bps, qty, max_position))) or not (
            0 <= maker_bps <= 100
            and market.lot <= qty <= max_position
            and abs(qty / market.lot - round(qty / market.lot)) < 1e-8
        ):
            raise ValueError(
                "Expected a fee in [0, 100] bps and a whole-lot quote size within the cap"
            )
        self.maker_bps = maker_bps
        self.qty = qty
        self.cap = max_position
        self.window: list[Trade] = []
        self.last_id = -1
        self.last_ms = 0
        self.next_quote_ms = 0
        self.last_basis: float | None = None
        self.last_dispersion: float | None = None

    def observe(self, trade: Trade) -> Quotes | None:
        if trade.id <= self.last_id or trade.ms < self.last_ms:
            return None
        if trade.id != self.last_id + 1 or trade.ms - self.last_ms > 120_000:
            self.window.clear()
        self.last_id, self.last_ms = trade.id, trade.ms
        self.window.append(trade)
        if len(self.window) > 9:
            self.window.pop(0)
        if len(self.window) < 9 or trade.ms < self.next_quote_ms:
            return None
        # Require two-way flow before exposing both sides to a sweep.
        buyers = sum(not t.buyer_maker for t in self.window)
        if not 3 <= buyers <= 6:
            return None
        if trade.index is None or trade.prior_index is None:
            return None
        basis = [t.price - t.index for t in self.window if t.index is not None]
        if len(basis) != len(self.window):
            return None
        center = trade.index + median(basis)
        dispersion = median(abs(t.price - center) for t in self.window)
        width = max(center * (self.maker_bps + 12) / 10_000, 2 * dispersion, self.market.tick)
        if center - width < self.market.tick or abs(trade.price - center) > width:
            return None
        self.last_basis = median(basis)
        self.last_dispersion = dispersion
        self.next_quote_ms = trade.ms + CYCLE_MS
        bid = self.market.price(center - width, ask=False)
        ask = self.market.price(center + width, ask=True)
        move = trade.index / trade.prior_index - 1
        threshold = width / center
        return Quotes(
            trade.ms,
            trade.ms + LIFE_MS,
            bid,
            ask,
            self.qty,
            self.cap,
            0.5 * width,
            move < -threshold,
            move > threshold,
        )

    def refresh_quote(
        self,
        ms: int,
        index_price: float,
        index_close: float | None,
        prior_close: float | None,
    ) -> Quotes | None:
        # Keep quoting between sparse prints: re-center on the live index
        # mark plus the last observed basis, at the last observed width.
        # Requires one real quote first (basis/dispersion provenance) and
        # shares the CYCLE_MS throttle with observe().
        if (
            self.last_basis is None
            or self.last_dispersion is None
            or ms < self.next_quote_ms
            or not (math.isfinite(index_price) and index_price > 0)
        ):
            return None
        center = index_price + self.last_basis
        width = max(
            center * (self.maker_bps + 12) / 10_000, 2 * self.last_dispersion, self.market.tick
        )
        if center - width < self.market.tick:
            return None
        self.next_quote_ms = ms + CYCLE_MS
        move = index_close / prior_close - 1 if index_close and prior_close else 0.0
        threshold = width / center
        return Quotes(
            ms,
            ms + LIFE_MS,
            self.market.price(center - width, ask=False),
            self.market.price(center + width, ask=True),
            self.qty,
            self.cap,
            0.5 * width,
            move < -threshold,
            move > threshold,
        )


class LadderMaker(MarketMaker):
    """Three passive prices per side, sharing the same worst-case position cap."""

    def __init__(
        self,
        market: Market,
        maker_bps: float,
        qty: float,
        max_position: float,
        bid_bps: float,
        ask_bps: float,
    ):
        super().__init__(market, maker_bps, qty, max_position)
        if not (0 < bid_bps <= 500 and 0 < ask_bps <= 500):
            raise ValueError("Expected positive bid and ask distances up to 500 bp")
        self.bid_bps = bid_bps
        self.ask_bps = ask_bps
        # The old two-clip budget is now divided between three resting levels.
        lots = math.floor(min(2 * qty, max_position) / market.lot + 1e-9)
        if lots < 3:
            raise ValueError("A three-level ladder needs at least three lots per side")
        inner = max(1, lots // 6)
        middle = max(1, lots // 3)
        self.sizes = tuple(
            round(n * market.lot, 10) for n in (inner, middle, lots - inner - middle)
        )

    def _ladder(self, pair: Quotes, dispersion: float) -> Quotes | None:
        center = (pair.ask + pair.bid) / 2

        def distance(bps: float) -> float:
            return max(self.market.tick, dispersion, center * (bps + self.maker_bps) / 10000)

        down, up = distance(self.bid_bps), distance(self.ask_bps)
        if center - 4 * down < self.market.tick:
            return None
        levels = [
            Level(
                self.market.price(center - multiple * down, ask=False),
                self.market.price(center + multiple * up, ask=True),
                size,
            )
            for multiple, size in zip((1, 2, 4), self.sizes, strict=True)
        ]
        first = levels[0]
        return replace(
            pair,
            bid=first.bid,
            ask=first.ask,
            qty=first.qty,
            inventory_skew=0.8 * min(down, up),
            outer=tuple(levels[1:]),
        )

    def observe(self, trade: Trade) -> Quotes | None:
        pair = super().observe(trade)
        if pair is None:
            return None
        center = (pair.ask + pair.bid) / 2
        # Retain the dispersion guard for volatile markets.
        dispersion = 2 * median(abs(t.price - center) for t in self.window)
        return self._ladder(pair, dispersion)

    def refresh_quote(
        self,
        ms: int,
        index_price: float,
        index_close: float | None,
        prior_close: float | None,
    ) -> Quotes | None:
        pair = super().refresh_quote(ms, index_price, index_close, prior_close)
        if pair is None:
            return None
        center = (pair.ask + pair.bid) / 2
        if self.window:
            dispersion = 2 * median(abs(t.price - center) for t in self.window)
        else:
            dispersion = 2 * (self.last_dispersion or 0.0)
        return self._ladder(pair, dispersion)


class WideMaker(MarketMaker):
    """Keep the original entry filter and skew, but widen the spread by 50%."""

    def observe(self, trade: Trade) -> Quotes | None:
        pair = super().observe(trade)
        if pair is None:
            return None
        pad = (pair.ask - pair.bid) / 4
        if pair.bid - pad < self.market.tick:
            return None
        return replace(
            pair,
            bid=self.market.price(pair.bid - pad, ask=False),
            ask=self.market.price(pair.ask + pad, ask=True),
        )

    def refresh_quote(
        self,
        ms: int,
        index_price: float,
        index_close: float | None,
        prior_close: float | None,
    ) -> Quotes | None:
        pair = super().refresh_quote(ms, index_price, index_close, prior_close)
        if pair is None:
            return None
        pad = (pair.ask - pair.bid) / 4
        if pair.bid - pad < self.market.tick:
            return None
        return replace(
            pair,
            bid=self.market.price(pair.bid - pad, ask=False),
            ask=self.market.price(pair.ask + pad, ask=True),
        )


class FlowMaker(MarketMaker):
    def observe(self, trade: Trade) -> Quotes | None:
        pair = super().observe(trade)
        if pair is None:
            return None
        # Fade a short burst of market buying or selling after two-way flow.
        imbalance = sum(-1 if t.buyer_maker else 1 for t in self.window[-3:]) / 3
        shift = -imbalance * (pair.ask - pair.bid) / 4
        return replace(
            pair,
            bid=self.market.price(pair.bid + shift, ask=False),
            ask=self.market.price(pair.ask + shift, ask=True),
        )

    def refresh_quote(
        self,
        ms: int,
        index_price: float,
        index_close: float | None,
        prior_close: float | None,
    ) -> Quotes | None:
        pair = super().refresh_quote(ms, index_price, index_close, prior_close)
        if pair is None or len(self.window) < 3:
            return pair
        imbalance = sum(-1 if t.buyer_maker else 1 for t in self.window[-3:]) / 3
        shift = -imbalance * (pair.ask - pair.bid) / 4
        return replace(
            pair,
            bid=self.market.price(pair.bid + shift, ask=False),
            ask=self.market.price(pair.ask + shift, ask=True),
        )


class QuoteFeed(TradeGwSignalFeed):
    def _import_mapping(self) -> dict[str, Any]:
        return {"intent_type": "maker_quotes", "symbol_pointer": "/symbol"}

    def publish_quote(self, market: Market, quote: Quotes) -> None:
        symbol = f"PERP:{market.base}"
        self._publish_frame(
            symbol,
            {
                "type": "maker_quotes",
                "symbol": symbol,
                **asdict(quote),
            },
        )


def reference_at(closes: dict[int, float], ms: int) -> tuple[float | None, float | None]:
    # Allow one second for index publication. Keys are minute END timestamps.
    end = (ms - 1000) // MINUTE_MS * MINUTE_MS
    return closes.get(end), closes.get(end - 5 * MINUTE_MS)


async def index_closes(
    client: httpx.AsyncClient, market: Market, start: int, end: int
) -> dict[int, float]:
    """Fetch completed one-minute index candles, using seconds in the REST query."""
    result = {}
    for since in range(start, end, 500 * 60):
        response = await client.get(
            "https://api.backpack.exchange/api/v1/klines",
            params={
                "symbol": market.symbol,
                "interval": "1m",
                "priceType": "Index",
                "startTime": since,
                "endTime": min(end, since + 500 * 60),
            },
        )
        response.raise_for_status()
        for row in response.json():
            close = row["close"]
            stamp = datetime.fromisoformat(row["end"])
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=UTC)
            ms = int(stamp.timestamp() * 1000)
            if close is not None and ms <= end * 1000:
                x = float(close)
                if math.isfinite(x) and x > 0:
                    result[ms] = x
    return result


def bootstrap_milestone(
    trades_seen: int, window_size: int, *, window_full_logged: bool
) -> str | None:
    # Phase lines only: first trade, first full 9-trade window, then every 50th.
    if trades_seen == 1:
        return "first trade received"
    if window_size >= 9 and not window_full_logged:
        return "window full (9 trades)"
    if trades_seen >= 50 and trades_seen % 50 == 0:
        return f"trade #{trades_seen} received"
    return None


def fresh_trade(exchange_ms: int, received_ms: int) -> bool:
    # Match the gateway's issue-time tolerance. Backpack's clock can run a
    # few milliseconds ahead of the host even on a healthy connection.
    return -250 <= received_ms - exchange_ms < 2000


async def market_trades(
    market: Market, *, include_book: bool
) -> AsyncIterator[Trade | IndexTick]:
    streams = [f"trade.{market.symbol}", f"markPrice.{market.symbol}"]
    if include_book:
        streams.append(f"bookTicker.{market.symbol}")
    async for ws in connect("wss://ws.backpack.exchange", open_timeout=10):
        book = None
        closes: dict[int, float] = {}
        last_index_ms = 0
        try:
            log.info(
                "Backpack WS subscribing to %s streams=%s", market.symbol, ",".join(streams)
            )
            await ws.send(json.dumps({"method": "SUBSCRIBE", "params": streams}))
            end = int(time.time()) // 60 * 60
            warmup_started = time.monotonic()
            log.info("Index warmup for %s: fetching minute closes", market.symbol)
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    closes.update(await index_closes(client, market, end - 10 * 60, end))
                log.info(
                    "Index warmup fetched %d closes for %s in %.1fs",
                    len(closes),
                    market.symbol,
                    time.monotonic() - warmup_started,
                )
            except httpx.HTTPError as exc:
                log.warning(
                    "Index warmup unavailable for %s (%s); falling back to WS closes",
                    market.symbol,
                    exc,
                )
            async for raw in ws:
                message = json.loads(raw)
                if "error" in message:
                    raise ValueError(f"Backpack subscription failed: {message['error']}")
                row = message.get("data") or {}
                if row.get("s") != market.symbol:
                    continue
                ms = row["T"] // 1000
                if row.get("e") == "markPrice" and row.get("i") and ms > last_index_ms:
                    last_index_ms = ms
                    index = float(row["i"])
                    if math.isfinite(index) and index > 0:
                        end = (ms // MINUTE_MS + 1) * MINUTE_MS
                        if end - ms <= 5_000:
                            closes[end] = index
                            if len(closes) > 10:
                                del closes[min(closes)]
                        yield IndexTick(ms, index, *reference_at(closes, ms))
                elif row.get("e") == "bookTicker":
                    bid, ask = float(row.get("b") or 0), float(row.get("a") or 0)
                    book = (ms, bid, ask) if 0 < bid < ask else None
                elif row.get("e") == "trade" and fresh_trade(ms, time.time_ns() // 1_000_000):
                    touch = (book[1], book[2]) if book and 0 <= ms - book[0] <= 5000 else None
                    yield Trade(
                        row["t"],
                        ms,
                        float(row["p"]),
                        float(row["q"]),
                        row["m"],
                        touch,
                        *reference_at(closes, ms),
                    )
        except ConnectionClosed:
            log.warning("Backpack WS disconnected, reconnecting")
            continue


def save_quote_state(path: Path, model: MarketMaker) -> None:
    if model.last_basis is None or model.last_dispersion is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "base": model.market.base,
                "basis": model.last_basis,
                "dispersion": model.last_dispersion,
                "saved_at_ms": time.time_ns() // 1_000_000,
            }
        )
    )
    log.debug(
        "Saved quote state to %s basis=%s dispersion=%s",
        path,
        model.last_basis,
        model.last_dispersion,
    )


def load_quote_state(path: Path, model: MarketMaker, *, now_ms: int | None = None) -> bool:
    # Seed refresh quoting across feed restarts (basis older than 1h is dropped).
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("base") != model.market.base:
        return False
    basis, dispersion = data.get("basis"), data.get("dispersion")
    saved_at = data.get("saved_at_ms", 0)
    now = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    if not (
        isinstance(basis, (int, float))
        and isinstance(dispersion, (int, float))
        and math.isfinite(basis)
        and math.isfinite(dispersion)
        and dispersion >= 0
        and isinstance(saved_at, (int, float))
        and 0 <= now - saved_at <= 3_600_000
    ):
        return False
    model.last_basis = float(basis)
    model.last_dispersion = float(dispersion)
    return True


async def broadcast(
    model: MarketMaker, host: str, port: int, advertise_url: str | None, state_path: Path
) -> None:
    with QuoteFeed(
        strategy=f"backpack_{model.market.base.lower()}_mm",
        host=host,
        port=port,
        advertise_url=advertise_url,
        auth_token=os.environ.get("NAUGHTY_SIGNAL_AUTH_TOKEN"),
    ) as feed:
        if load_quote_state(state_path, model):
            log.info(
                "Seeded quote state from %s: basis=%s dispersion=%s",
                state_path,
                model.last_basis,
                model.last_dispersion,
            )
        else:
            log.info(
                "No usable quote state at %s; will bootstrap from trades", state_path
            )
        # Progress starts after QuoteFeed has printed its banner. It is purely
        # cosmetic: any failure disables it and publishing continues.
        progress: Progress | None = None
        task_id: TaskID | None = None
        try:
            progress = Progress(
                console=Console(file=sys.stderr),
                transient=False,
                disable=not sys.stderr.isatty(),
                redirect_stdout=False,
                redirect_stderr=False,
            )
            progress.start()
            task_id = progress.add_task("index/bootstrap", total=9)
        except Exception:
            log.debug("Progress display unavailable; continuing without it", exc_info=True)
            progress = None
            task_id = None
        trades_seen = 0
        window_full_logged = False
        bootstrap_armed = model.last_basis is not None
        logged_trade_quote = False
        logged_refresh_quote = False
        try:
            async for tick in market_trades(model.market, include_book=False):
                is_index = isinstance(tick, IndexTick)
                kind = "refresh" if is_index else "trade"
                quote = (
                    model.refresh_quote(tick.ms, tick.index, tick.close, tick.prior_close)
                    if is_index
                    else model.observe(tick)
                )
                if not is_index:
                    trades_seen += 1
                    milestone = bootstrap_milestone(
                        trades_seen, len(model.window), window_full_logged=window_full_logged
                    )
                    if milestone is not None:
                        log.info(
                            "Bootstrap: %s (trade #%d, window %d/9)",
                            milestone,
                            trades_seen,
                            len(model.window),
                        )
                    if len(model.window) >= 9:
                        window_full_logged = True
                if not bootstrap_armed and model.last_basis is not None:
                    bootstrap_armed = True
                    log.info(
                        "Bootstrap armed: basis=%s dispersion=%s",
                        model.last_basis,
                        model.last_dispersion,
                    )
                if progress is not None and task_id is not None:
                    try:
                        progress.update(task_id, completed=min(len(model.window), 9))
                    except Exception:
                        progress = None
                if quote:
                    feed.publish_quote(model.market, quote)
                    save_quote_state(state_path, model)
                    first_trade = kind == "trade" and not logged_trade_quote
                    first_refresh = (
                        kind == "refresh" and not logged_refresh_quote and not logged_trade_quote
                    )
                    if first_trade or first_refresh:
                        log.info(
                            "First %s quote published: bid=%s ask=%s qty=%s",
                            kind,
                            quote.bid,
                            quote.ask,
                            quote.qty,
                        )
                        if progress is not None and task_id is not None:
                            try:
                                progress.update(
                                    task_id,
                                    description=(
                                        f"live: quoting bid={quote.bid} "
                                        f"ask={quote.ask} qty={quote.qty}"
                                    ),
                                    completed=9,
                                )
                            except Exception:
                                progress = None
                    else:
                        log.debug(
                            "%s quote published: bid=%s ask=%s qty=%s",
                            kind,
                            quote.bid,
                            quote.ask,
                            quote.qty,
                        )
                    if kind == "trade":
                        logged_trade_quote = True
                    else:
                        logged_refresh_quote = True
        finally:
            if progress is not None:
                with contextlib.suppress(Exception):
                    progress.stop()


async def paper(model: MarketMaker, seconds: float, taker_bps: float, latency_ms: int) -> dict:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Paper duration must be positive")
    trades = []
    try:
        async with asyncio.timeout(seconds):
            async for trade in market_trades(model.market, include_book=True):
                if isinstance(trade, IndexTick):
                    continue
                if not trades or (trade.id > trades[-1].id and trade.ms >= trades[-1].ms):
                    trades.append(trade)
    except TimeoutError:
        pass
    if not trades:
        return {
            "market": model.market.base,
            "trades": 0,
            "maker_fills": 0,
            "net_usdc_before_funding": 0,
        }
    return replay(model, trades, taker_bps, latency_ms, require_book=True)


def load_index(path: Path, market: Market) -> dict[int, float]:
    data = json.loads(path.read_text())
    if data["symbol"] != market.symbol or data["price_type"] != "Index":
        raise ValueError(f"Expected minute index closes for {market.symbol}")
    result = {}
    for end, price in data["closes"]:
        if end % MINUTE_MS or not math.isfinite(price) or price <= 0:
            raise ValueError("Invalid minute index close")
        result[end] = price
    if not result:
        raise ValueError("Index history is empty")
    return result


def history(paths: list[Path], closes: dict[int, float]) -> list[Trade]:
    by_id = {}
    for path in paths:
        if path.suffix == ".gz":
            with gzip.open(path, "rt") as f:
                rows = json.load(f)
        else:
            rows = json.loads(path.read_text())
        for row in rows:
            trade = Trade(
                row["id"],
                row["timestamp"],
                float(row["price"]),
                float(row["quantity"]),
                row["isBuyerMaker"],
                None,
                *reference_at(closes, row["timestamp"]),
            )
            if by_id.setdefault(trade.id, trade) != trade:
                raise ValueError(f"Conflicting print for trade {trade.id}")
    trades = sorted(by_id.values(), key=lambda t: t.id)
    if len(trades) < 9 or any(
        b.id != a.id + 1 or b.ms < a.ms for a, b in itertools.pairwise(trades)
    ):
        raise ValueError("Replay requires consecutive trade IDs in timestamp order")
    return trades


def funding_rates(path: Path, market: Market, trades: list[Trade]) -> dict[int, float]:
    rates = {}
    for row in json.loads(path.read_text()):
        if row["symbol"] != market.symbol:
            raise ValueError(f"Unexpected funding market {row['symbol']}")
        dt = datetime.fromisoformat(row["intervalEndTimestamp"])
        ts = int((dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp() * 1000)
        rate = float(row["fundingRate"])
        if not math.isfinite(rate):
            raise ValueError("Non-finite funding rate")
        rates[ts] = rate
    hour = 3_600_000
    expected = range((trades[0].ms // hour + 1) * hour, trades[-1].ms + 1, hour)
    if any(t not in rates for t in expected):
        raise ValueError("Missing hourly funding rates in replay period")
    return {t: rates[t] for t in expected}


@dataclass
class RestingOrder:
    price: float
    remaining: float


def resting_orders(
    model: MarketMaker, quote: Quotes, inventory: float, touch: tuple[float, float], *, buy: bool
) -> list[RestingOrder]:
    sign = 1 if buy else -1
    room = model.cap - sign * inventory
    reduce_only = quote.bid_reduce_only if buy else quote.ask_reduce_only
    if reduce_only:
        room = min(room, -sign * inventory)
    shift = quote.inventory_skew * inventory / model.cap
    orders = []
    for level in (Level(quote.bid, quote.ask, quote.qty), *quote.outer):
        px = model.market.price((level.bid if buy else level.ask) - shift, ask=not buy)
        if (buy and px >= touch[1]) or (not buy and px <= touch[0]) or px <= 0:
            continue
        size = level.qty
        if quote.outer:
            size = min(
                size, round(math.floor(room / model.market.lot + 1e-9) * model.market.lot, 10)
            )
        if size > 0 and size <= room + 1e-10:
            orders.append(RestingOrder(px, size))
            room -= size
    return orders


def sweep(orders: list[RestingOrder], trade: Trade):
    # A print has one volume budget shared across all price levels.
    available = trade.qty
    for order in orders:
        if available <= 0:
            break
        if (trade.buyer_maker and trade.price >= order.price) or (
            not trade.buyer_maker and trade.price <= order.price
        ):
            break
        size = min(available, order.remaining)
        if size > 1e-12:
            order.remaining -= size
            available -= size
            yield size if trade.buyer_maker else -size, order.price


def replay(
    model: MarketMaker,
    trades: list[Trade],
    taker_bps: float,
    latency_ms: int,
    rates: dict[int, float] | None = None,
    *,
    require_book: bool = False,
) -> dict:
    if not math.isfinite(taker_bps) or taker_bps < 0 or latency_ms < 0:
        raise ValueError("Invalid taker fee or latency")
    cash = inventory = fees = peak = max_dd = peak_inventory = 0.0
    average_entry = realized = 0.0
    quotes = fills = 0
    active = None
    bids: list[RestingOrder] = []
    asks: list[RestingOrder] = []
    additions = reductions = 0
    funding = 0.0
    settlements = iter(
        sorted(
            (ts, rate) for ts, rate in (rates or {}).items() if trades[0].ms < ts <= trades[-1].ms
        )
    )
    upcoming = next(settlements, None)
    last_price = trades[0].price
    for t in trades:
        while upcoming and upcoming[0] <= t.ms:
            payment = -inventory * last_price * upcoming[1]
            cash += payment
            funding += payment
            upcoming = next(settlements, None)
        last_price = t.price
        if active and active.issued_at_ms + latency_ms < t.ms < active.expires_at_ms + latency_ms:
            for signed, price in sweep(bids if t.buyer_maker else asks, t):
                if abs(inventory) > 1e-10:
                    if inventory * signed > 0:
                        additions += 1
                    else:
                        reductions += 1
                if inventory * signed >= 0:
                    average_entry = (inventory * average_entry + signed * price) / (
                        inventory + signed
                    )
                else:
                    closing = min(abs(signed), abs(inventory))
                    realized += math.copysign(closing, inventory) * (price - average_entry)
                    if abs(signed) > abs(inventory):
                        average_entry = price
                fee = abs(signed) * price * model.maker_bps / 10_000
                cash -= signed * price + fee
                fees += fee
                inventory += signed
                peak_inventory = max(peak_inventory, abs(inventory))
                fills += 1
        value = cash + inventory * t.price
        peak = max(peak, value)
        max_dd = max(max_dd, peak - value)
        quote = model.observe(t)
        if quote and (t.touch is not None or not require_book):
            touch = t.touch or (t.price, t.price)
            active = quote
            bids = resting_orders(model, quote, inventory, touch, buy=True)
            asks = resting_orders(model, quote, inventory, touch, buy=False)
            quotes += 1
    # Charge a one-tick cross and taker fees to close residual inventory.
    exit_price = trades[-1].price - math.copysign(model.market.tick, inventory)
    exit_fee = abs(inventory) * exit_price * taker_bps / 10_000
    net = cash + inventory * exit_price - exit_fee
    return {
        "from_utc": datetime.fromtimestamp(trades[0].ms / 1000, UTC).isoformat(),
        "to_utc": datetime.fromtimestamp(trades[-1].ms / 1000, UTC).isoformat(),
        "trades": len(trades),
        "quote_pairs": quotes,
        "maker_fills": fills,
        "adding_fills": additions,
        "reducing_fills": reductions,
        "max_abs_inventory": round(peak_inventory, 6),
        "final_inventory": round(inventory, 6),
        "matched_gross_usdc": round(realized, 6),
        "residual_gross_usdc": round(inventory * (exit_price - average_entry), 6),
        "fees_usdc": round(fees + exit_fee, 6),
        "net_usdc_before_funding": round(net - funding, 6),
        "estimated_funding_usdc": round(funding, 6) if rates is not None else None,
        "net_usdc": round(net, 6) if rates is not None else None,
        "max_drawdown_usdc": round(max(max_dd, peak - net), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=MARKETS, default="HYPE")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--ladder", type=Path, help="Per-market distances from calibrate.py")
    variants.add_argument("--wide", action="store_true", help="Widen eligible pairs by 50 percent")
    variants.add_argument(
        "--fade-flow", action="store_true", help="Shift quotes against the last three aggressors"
    )
    parser.add_argument("--maker-bps", type=float, default=2)
    parser.add_argument("--qty", type=float)
    parser.add_argument("--max-position", type=float)
    modes = parser.add_subparsers(dest="mode", required=True)
    test = modes.add_parser("replay")
    test.add_argument("files", nargs="+", type=Path, help="Backpack trades/history JSON pages")
    test.add_argument(
        "--index", required=True, type=Path, help="Minute index closes with UTC end timestamps"
    )
    test.add_argument("--funding", type=Path, help="Backpack hourly fundingRates JSON")
    test.add_argument("--taker-bps", type=float, default=5)
    test.add_argument("--latency-ms", type=int, default=500)
    shadow = modes.add_parser(
        "paper", help="Forward paper replay with live Backpack quotes and trades"
    )
    shadow.add_argument("--seconds", type=float, default=900)
    shadow.add_argument("--taker-bps", type=float, default=5)
    shadow.add_argument("--latency-ms", type=int, default=500)
    live = modes.add_parser("feed")
    live.add_argument("--host", default="127.0.0.1")
    live.add_argument("--port", type=int, default=8766)
    live.add_argument("--advertise-url")
    live.add_argument(
        "--state-path", type=Path, default=Path("/tmp/naughty_backpack_mm_state.json")
    )
    args = parser.parse_args()

    def model() -> MarketMaker:
        market = MARKETS[args.market]
        qty = market.default_qty if args.qty is None else args.qty
        cap = 2 * qty if args.max_position is None else args.max_position
        if args.ladder:
            config = json.loads(args.ladder.read_text())
            if args.mode == "replay":
                cutoff = datetime.fromisoformat(config["end_exclusive"])
                if cutoff.tzinfo is None or cutoff.timestamp() * 1000 > tape[0].ms:
                    raise ValueError("Calibration must end before the first replay trade")
            distances = config["markets"][market.base]
            return LadderMaker(
                market, args.maker_bps, qty, cap, distances["bid_bps"], distances["ask_bps"]
            )
        maker = MarketMaker
        if args.wide:
            maker = WideMaker
        elif args.fade_flow:
            maker = FlowMaker
        return maker(market, args.maker_bps, qty, cap)

    if args.mode == "feed":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            datefmt="%H:%M:%S",
        )
        asyncio.run(broadcast(model(), args.host, args.port, args.advertise_url, args.state_path))
    elif args.mode == "paper":
        print(
            json.dumps(asyncio.run(paper(model(), args.seconds, args.taker_bps, args.latency_ms)))
        )
    else:
        tape = history(args.files, load_index(args.index, MARKETS[args.market]))
        if not any(t.index is not None and t.prior_index is not None for t in tape):
            raise ValueError("Index history does not cover the trade window")
        rates = funding_rates(args.funding, MARKETS[args.market], tape) if args.funding else None
        split = len(tape) * 2 // 3
        for label, rows in (
            ("full", tape),
            ("first_two_thirds", tape[:split]),
            ("final_third", tape[split:]),
        ):
            print(
                json.dumps(
                    {
                        "market": args.market,
                        "period": label,
                        **replay(model(), rows, args.taker_bps, args.latency_ms, rates),
                    }
                )
            )


if __name__ == "__main__":
    main()
