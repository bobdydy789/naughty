"""Zero-fee, one-minute dislocation study. This script cannot send orders."""

import argparse
import csv
import gzip
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from fetch_history import END, MARKETS, ROOT, START, STEP

from naughty.backpack_mm import MARKETS as SPECS
from naughty.backpack_mm import Market

DAY = 1440


@dataclass(frozen=True)
class Bars:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    trades: np.ndarray
    funding: np.ndarray


def seconds(stamp: str) -> int:
    dt = datetime.fromisoformat(stamp)
    return int((dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp())


def read(path: Path) -> list:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def load(base: str, end: int) -> Bars:
    count = (end - START) // 60
    values = np.full((count, 6), np.nan)
    for since in range(START, end, STEP):
        rows = read(ROOT / f"{base}-{since}.json.gz")
        for r in rows:
            stamp = seconds(r["start"])
            if stamp >= end:
                continue
            if stamp % 60 or not since <= stamp < since + STEP or seconds(r["end"]) != stamp + 60:
                raise ValueError(f"Bad candle timestamp for {base} at {stamp}")
            idx = (stamp - START) // 60
            if np.isfinite(values[idx, 0]):
                raise ValueError(f"Duplicate candle for {base} at {stamp}")
            values[idx] = [
                float(r[key]) for key in ("open", "high", "low", "close", "volume", "trades")
            ]
    # The API omits empty minutes at the beginning of some pages. Carry the
    # last mark for valuation only. Never count an absent row as a fill.
    missing = np.flatnonzero(np.isnan(values[:, 0]))
    for idx in missing:
        if idx == 0:
            raise ValueError("Missing initial price")
        values[idx] = [values[idx - 1, 3]] * 4 + [0, 0]
    o, h, low, c, volume, trades = values.T
    if (
        not np.isfinite(values).all()
        or np.any(low <= 0)
        or np.any(low > np.minimum(o, c))
        or np.any(h < np.maximum(o, c))
        or np.any(volume < 0)
        or np.any(trades < 0)
    ):
        raise ValueError(f"Invalid candle in {base}")
    rates = np.zeros(count)
    expected = set(range(59, count, 60))
    for r in read(ROOT / f"{base}-funding.json.gz"):
        ts = seconds(r["intervalEndTimestamp"])
        if START < ts <= end:
            idx = (ts - START) // 60 - 1
            if ts % 3600 or idx not in expected or r["symbol"] != SPECS[base].symbol:
                raise ValueError("Invalid funding history")
            rates[idx] = float(r["fundingRate"])
            expected.remove(idx)
    if expected or not np.isfinite(rates).all():
        raise ValueError(f"Incomplete funding for {base}: {len(expected)} missing")
    print(f"{base}: {int(trades.sum()):,} prints, {len(missing)} missing minutes")
    return Bars(o, h, low, c, volume, trades, rates)


@dataclass(frozen=True)
class Policy:
    width: int = 75
    activity: int = 10
    exit_cost: float = 5
    delay: int = 2
    penetration: float = 0
    drop_winners: bool = False


def candidates(bars: Bars, market: Market, policy: Policy, start: int, stop: int):
    # The last completed candle fixes both resting prices. The following
    # minute is used exclusively to approximate whether either quote filled.
    prev = bars.close[start : stop - 1]
    tick = market.tick
    distance = policy.width / 10000
    asks = np.ceil(prev * (1 + distance) / tick - 1e-9) * tick
    bids = np.floor(prev * (1 - distance) / tick + 1e-9) * tick
    window = slice(start + 1, stop)
    through = np.maximum(tick * 0.5, prev * policy.penetration / 10000)
    buy = bars.low[window] <= bids - through
    sell = bars.high[window] >= asks + through
    active = bars.trades[start : stop - 1] >= policy.activity
    volume = bars.volume[window] >= market.default_qty
    for j in np.flatnonzero(active & volume & (buy | sell)):
        idx = int(j) + start + 1
        # Both extremes can trade in either order. Charge the worse leg
        # at the minute close, giving no credit for a two-sided round trip.
        if buy[j] and sell[j]:
            long = bars.close[idx] - bids[j] <= asks[j] - bars.close[idx]
        else:
            long = buy[j]
        yield idx, 1 if long else -1, float(bids[j] if long else asks[j])


def simulate(bars: Bars, market: Market, policy: Policy, start: int, stop: int):
    changes = np.zeros(stop - start)
    adverse = np.zeros(stop - start)
    journal = []
    next_free = start
    for i, side, price in candidates(bars, market, policy, start, stop):
        if i < next_free:
            continue
        # At the scheduled boundary, use the next available print as the
        # exit reference, then charge adverse execution and round outward.
        j = i + policy.delay
        while j < stop and bars.trades[j] == 0:
            j += 1
        terminal = j >= stop
        ref = bars.close[stop - 1] if terminal else bars.open[j]
        exit_price = market.price(ref * (1 - side * policy.exit_cost / 10000), ask=side < 0)
        qty = side * market.default_qty
        end = min(j, stop)
        marks = bars.close[i:end]
        payments = -qty * marks * bars.funding[i:end]
        net = (exit_price - price) * qty + payments.sum()
        # Ex-post stress only. Keep the original reservation interval so
        # omitted winners cannot create extra opportunities in the replay.
        next_free = j + 1
        if policy.drop_winners and net > 0 and i % 2 == 0:
            continue
        span = slice(i - start, end - start)
        changes[span] = qty * np.diff(marks, prepend=price) + payments
        worst = bars.low[i:end] if side == 1 else bars.high[i:end]
        adverse[span] = qty * (worst - marks)
        changes[min(j, stop - 1) - start] += qty * (exit_price - marks[-1])
        journal.append(
            (market.base, i, min(j, stop - 1), qty, price, exit_price, payments.sum(), net)
        )
    return changes, adverse, journal


def evaluate(basket, policy, first_day, last_day):
    net = np.zeros((last_day - first_day) * DAY)
    adverse = np.zeros_like(net)
    journal = []
    for base, bars in basket.items():
        changes, stress, trades = simulate(
            bars, SPECS[base], policy, first_day * DAY, last_day * DAY
        )
        net += changes
        adverse += stress
        journal.extend(trades)
    equity = net.cumsum()
    assert math.isclose(sum(row[-1] for row in journal), equity[-1], abs_tol=1e-8)
    peak = np.maximum.accumulate(np.maximum(0, equity))
    daily = net.reshape(-1, DAY).sum(axis=1)
    summary = {
        "pnl": equity[-1],
        "drawdown": (peak - equity).max(),
        "worst_marks": (peak - equity - adverse).max(),
        "trades": len(journal),
        "active_days": np.count_nonzero(daily),
        "best_day": daily.max(),
        "wins": sum(r[-1] > 0 for r in journal),
        "funding": sum(r[-2] for r in journal),
    }
    print(first_day, last_day, policy, {k: round(float(v), 5) for k, v in summary.items()})
    return equity, journal


def timestamp(i):
    return datetime.fromtimestamp(START + i * 60, UTC).isoformat()


def report(days: int, output: Path):
    basket = {k: load(k, START + days * 86400) for k in MARKETS}
    output.mkdir(exist_ok=True, parents=True)
    windows = [(0, 45), (45, 60), (60, 90), (0, 90)]
    for start, stop in windows:
        if stop > days:
            continue
        equity, rows = evaluate(basket, Policy(), start, stop)
        for k in MARKETS:
            sample = [r for r in rows if r[0] == k]
            print(k, len(sample), round(sum(r[-1] for r in sample), 5))
        with (output / f"trades-{start}-{stop}.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "base",
                    "entry_minute_utc",
                    "exit_minute_utc",
                    "signed_qty",
                    "entry",
                    "exit",
                    "funding",
                    "net_usdc",
                ]
            )
            for base, i, j, *values in sorted(rows, key=lambda x: x[1]):
                writer.writerow([base, timestamp(i), timestamp(j), *values])
        with (output / f"curve-{start}-{stop}.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["minute_end_utc", "pnl_usdc"])
            for i, value in enumerate(equity, start=start * DAY + 1):
                writer.writerow([timestamp(i), value])
        for policy in [
            Policy(width=12),
            Policy(width=60),
            Policy(width=90),
            Policy(activity=1),
            Policy(exit_cost=10),
            Policy(delay=1),
            Policy(delay=3),
            Policy(penetration=5),
            Policy(drop_winners=True),
        ]:
            evaluate(basket, policy, start, stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, choices=[45, 60, 90], default=(END - START) // 86400)
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    report(args.days, args.output)
