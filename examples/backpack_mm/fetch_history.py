"""Download and cache UTC minute candles and realized funding from Backpack."""

import gzip
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path("data/backpack_mm/research")
END = int(datetime(2026, 12, 10, tzinfo=UTC).timestamp())
START = END - 90 * 86400
MARKETS = ("BTC", "ETH", "SOL", "HYPE", "PAXG")
STEP = 2000 * 60


def page(response: httpx.Response) -> list:
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise ValueError(f"No data for {response.url}")
    return rows


def fetch() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    next_request = 0.0
    with httpx.Client(base_url="https://api.backpack.exchange/api/v1/", timeout=25) as client:
        for start in [None, *range(START, END, STEP)]:
            for base in MARKETS:
                path = ROOT / f"{base}-{start or 'funding'}.json.gz"
                if path.exists():
                    continue
                params: dict[str, str | int] = {"symbol": f"{base}_USDC_PERP"}
                if start is None:
                    endpoint = "fundingRates"
                    offset = max(0, (int(time.time()) - END) // 3600 - 24)
                    params.update(limit=3000, offset=offset)
                else:
                    endpoint = "klines"
                    params.update(interval="1m", startTime=start, endTime=min(END, start + STEP))
                attempt = 0
                while True:
                    time.sleep(max(0, next_request - time.monotonic()))
                    next_request = time.monotonic() + 2.05
                    try:
                        rows = page(client.get(endpoint, params=params))
                        break
                    except httpx.HTTPError, ValueError:
                        if attempt == 4:
                            raise
                        time.sleep(5 * 2**attempt)
                        attempt += 1
                temp = path.with_suffix(".tmp")
                temp.write_bytes(gzip.compress(json.dumps(rows).encode(), compresslevel=3))
                temp.replace(path)
            print(start, flush=True)


if __name__ == "__main__":
    fetch()
