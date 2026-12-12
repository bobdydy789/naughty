"""Reproduce the two short-listed pricing changes on original and unseen markets."""

import csv
from collections import defaultdict
from pathlib import Path

from naughty.backpack_mm import (
    MARKETS,
    FlowMaker,
    Market,
    MarketMaker,
    Trade,
    WideMaker,
    funding_rates,
    history,
    load_index,
    replay,
)

ROOT = Path(__file__).parent
TRANSFER = (
    Market("ZEC", 0.01, 0.01, 0.02),
    Market("NEAR", 0.0001, 1, 6),
    Market("XRP", 0.0001, 0.0001, 20),
    Market("WLFI", 0.00001, 1, 2250),
    Market("STRK", 0.00001, 10, 370),
)


def audit_minutes(tape: list[Trade], market: Market, width: int):
    groups = defaultdict(list)
    for t in tape:
        groups[t.ms // 60000].append(t)
    apparent = short = full = 0
    first, last = min(groups), max(groups)
    for minute, prev in groups.items():
        if len(prev) < 10 or minute == first or minute + 1 >= last:
            continue
        bid = market.price(prev[-1].price * (1 - width / 1e4), ask=False)
        ask = market.price(prev[-1].price * (1 + width / 1e4), ask=True)
        following = groups.get(minute + 1, [])
        if sum(t.qty for t in following) < market.default_qty:
            continue
        if not any(t.price < bid or t.price > ask for t in following):
            continue
        apparent += 1
        for lifetime in (30000, 60000):
            buys = sells = 0
            for t in following:
                if not 1500 < t.ms % 60000 < lifetime:
                    continue
                if t.buyer_maker and t.price < bid:
                    buys += t.qty
                elif not t.buyer_maker and t.price > ask:
                    sells += t.qty
            if max(buys, sells) >= market.default_qty - 1e-10:
                if lifetime == 30000:
                    short += 1
                else:
                    full += 1
    print(market.base, width, "bp: apparent, supported through 30s and 60s", apparent, short, full)


def main():
    output = Path("data/backpack_mm/research/reports")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for group, markets in (
        ("sample", MARKETS.values()),
        ("transfer", TRANSFER),
        ("fresh", MARKETS.values()),
        ("overnight", MARKETS.values()),
    ):
        for market in markets:
            prefix = ROOT / group / market.base
            index = load_index(prefix.with_name(market.base + "-index.json"), market)
            tape = history([prefix.with_suffix(".json.gz")], index)
            rates = funding_rates(prefix.with_name(market.base + "-funding.json"), market, tape)
            if sum(t.index is None or t.prior_index is None for t in tape) > len(tape) * 0.01:
                raise ValueError(f"Missing index history for {market.base}")
            for width in (12, 75):
                audit_minutes(tape, market, width)
            qty = market.default_qty
            for cls in (MarketMaker, WideMaker, FlowMaker):
                for latency in (500, 1500, 3000):
                    result = replay(cls(market, 0, qty, 2 * qty), tape, 0, latency, rates)
                    records.append(
                        {
                            "group": group,
                            "base": market.base,
                            "model": cls.__name__,
                            "latency_ms": latency,
                            **result,
                        }
                    )
    with (output / "ticks.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
