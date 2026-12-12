"""Calibrate passive quote distances on closed minutes and evaluate later prints."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from fetch_history import END, MARKETS, ROOT
from study import DAY, load

from naughty.backpack_mm import MARKETS as SPECS
from naughty.backpack_mm import LadderMaker, MarketMaker, funding_rates, history, load_index, replay

HERE = Path(__file__).parent


def fit():
    markets = {}
    for base in MARKETS:
        bars = load(base, END)
        # Only quote following an active minute. Keep quiet subsequent
        # minutes in the distribution, including minutes without trades.
        close = bars.close[-14 * DAY : -1]
        mask = bars.trades[-14 * DAY : -1] > 0
        down = 1 - bars.low[-14 * DAY + 1 :][mask] / close[mask]
        up = bars.high[-14 * DAY + 1 :][mask] / close[mask] - 1
        markets[base] = {
            "bid_bps": round(max(3, float(np.quantile(down, 0.90)) * 10000), 2),
            "ask_bps": round(max(3, float(np.quantile(up, 0.90)) * 10000), 2),
        }
    return {"end_exclusive": datetime.fromtimestamp(END, UTC).isoformat(), "markets": markets}


def compare(config):
    output = ROOT / "reports"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for group in ("sample", "fresh", "overnight"):
        for base in MARKETS:
            market = SPECS[base]
            root = HERE / group
            tape = history(
                [root / f"{base}.json.gz"], load_index(root / f"{base}-index.json", market)
            )
            if tape[0].ms < END * 1000:
                raise ValueError("Calibration overlaps evaluation")
            rates = funding_rates(root / f"{base}-funding.json", market, tape)
            for latency in (500, 1500, 3000):
                for name in ("single", "fixed", "calibrated"):
                    args = (market, 0, market.default_qty, 2 * market.default_qty)
                    if name == "single":
                        model = MarketMaker(*args)
                    elif name == "fixed":
                        model = LadderMaker(*args, 12, 12)
                    else:
                        model = LadderMaker(*args, **config["markets"][base])
                    result = replay(model, tape, 0, latency, rates)
                    if result["max_abs_inventory"] > model.cap + 1e-9:
                        raise ValueError("Inventory cap exceeded")
                    records.append(
                        {
                            "group": group,
                            "base": base,
                            "model": name,
                            "latency_ms": latency,
                            **result,
                        }
                    )
    with (output / "ladder.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    params = fit()
    (HERE / "ladder.json").write_text(json.dumps(params, indent=2) + "\n")
    compare(params)
