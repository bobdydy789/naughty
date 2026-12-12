# Backpack perpetual market maker

## Three levels per side

Run the calibrated ladder on public data from the Naughty checkout with the zero-fee assumption.

```bash
uv run python -m naughty.backpack_mm --market SOL --maker-bps 0 --ladder examples/backpack_mm/ladder.json paper --seconds 900 --taker-bps 0
```

For a WebSocket test, rebuild trade-gw with ladder support and use a mock account. Replace `paper --seconds 900 --taker-bps 0` with `feed --port 8766`. The top pair and two additional pairs in `outer` travel together. Older gateways can ignore the outer levels. The original single pair remains the default.

The [Hyperliquid snapshot](https://github.com/0xLoris/wintermute-hyperliquid-analysis) inspired the increasing spacing and sizes. The snapshot records open orders. Repricing, hedging and fill behavior are unknown. This implementation uses distances of 1×, 2× and 4× the inner distance per side. It splits the smaller of two standard clips and the position cap into approximately 1:2:3 lots, assigning the remainder to the deepest level. For SOL the defaults give 0.08, 0.16 and 0.26 SOL per side under a 0.50 SOL cap.

Several levels may fill within one 15-second cycle. Each trade consumes available volume from the nearest crossed level first. The gateway independently reserves buy and sell capacity, clips sizes to remaining room and limits reduce-only orders to current exposure. Each new cycle shifts both prices down for positive inventory and up for negative inventory by up to 80% of the smaller inner distance. Existing orders can fill in pieces until expiry. Inventory affects the next eligible cycle, with no mid-cycle replacement. A new cycle waits for earlier orders to clear.

### Fit and compare

```bash
uv run python examples/backpack_mm/fetch_history.py
uv run python examples/backpack_mm/calibrate.py
```

The second command regenerates `ladder.json` and writes `data/backpack_mm/research/reports/ladder.csv`. The included snapshot uses the last 14 days of the archive ending December 10, 2026 at 00:00 UTC. For each symbol, after active minutes, it measures the 90th percentile of the next minute's downside and upside excursions from the prior close separately, with a 3 bp floor. The imbalance in these distances sets the initial price bias. Recent dispersion can widen the quotes. Parameters stay fixed until regenerated. The lookback and percentile are design choices. All evaluation prints follow the cutoff, although the recordings were previously inspected.

At 500 ms with zero fees, summed net USDC across the three independently restarted recordings was +0.6375 for the original pair, +0.5108 for the 12 bp ladder and +0.3935 for calibrated ladders. The calibrated ladder earned +0.3917 on the original sample, +0.0835 on the later sample and −0.0817 overnight. It added to exposure 27 times and traded against inventory 68 times in 137 fills. The results include funding and an adverse tick on residual inventory. Exchange queues, latency variation and shared margin remain unobserved.

## Zero-fee follow-up, December 12, 2026

The original strategy and two experimental variants were replayed on 116,054 public Backpack trades. All runs here assume zero maker and taker fees, estimated hourly funding, and an adverse tick to close remaining inventory. The original CLI defaults below model a different fee tier. For zero fees use both fee switches.

```bash
uv run python -m naughty.backpack_mm --market HYPE --maker-bps 0 --fade-flow paper --seconds 900 --taker-bps 0
uv run python examples/backpack_mm/tick_study.py
```

Omit `--fade-flow` for the original model or replace it with `--wide`. These switches also apply to replay and the WebSocket feed. Wider quotes add 25% of the original spread on each side. The flow rule shifts both quotes against the last three aggressors by up to 25% of the spread. Neither variant passed the cross-market check. Use paper mode for further testing.

| Net USDC at 500 ms | Original | Wider | Fade flow |
|---|---:|---:|---:|
| Development, 49,999 trades | +0.365 | +1.115 | +1.164 |
| Later sample, 2,483 trades | +0.253 | +0.385 | −0.237 |
| Overnight, 13,574 trades | +0.020 | −0.183 | +0.295 |
| Other markets, 49,998 trades | −5.761 | −0.848 | −2.068 |

Each row starts flat. The first three use BTC, ETH, SOL, HYPE and PAXG at the original clip sizes. The overnight interval runs from December 11 at 22:31 UTC to December 12 at 09:10 UTC. The other markets are ZEC, NEAR, XRP, WLFI and STRK, selected by reported volume among additional crypto perpetuals with roughly 15 USDC per clip. Histories have unequal lengths. The sums represent independent accounts without a shared margin limit. The two variants were selected after exploring quote lifetimes, widths, skew, inventory limits, flow, trend and recent price movement on the development sample.

The tick report in `data/backpack_mm/research/reports/ticks.csv` shows individual markets at 500, 1,500 and 3,000 ms. Matched gross P&L uses average entry cost. Residual gross P&L values inventory left at the end. Add both and funding, then subtract fees to reconcile net P&L. Historical queue position, the executable book at arrival and the true cost of flattening remain unknown.

### Separate 90-day candle experiment

```bash
uv run python examples/backpack_mm/fetch_history.py
uv run python examples/backpack_mm/study.py
```

The downloader caches public Backpack minute candles and hourly funding for September 11 through December 9 UTC. It skips cached pages. The original study used funding downloaded December 11. The script requires a complete funding history for the interval. The study writes minute curves and simulated trades under `data/backpack_mm/research/reports`.

Minute bars cannot resolve the 15-second strategy. This experiment placed hypothetical quotes 75 bp either side of the previous close after at least ten trades. It required a trade-through and sufficient total minute volume, counted the worse side if both crossed, and exited at the first available open two minute boundaries after the entry minute began, charging 5 bp plus outward tick rounding. Missing minutes carry the prior mark and cannot fill orders. Of 1,720 missing market-minutes, 1,644 were PAXG. Volume at the actual price is unknown. Only 148 of 312 apparent 12 bp crossings on the development tape had enough correctly sided volume through the price between 1.5 and 30 seconds.

The 75 bp experiment earned 0.756 USDC in development (45 days), lost 2.315 in validation (15 days) and lost 7.750 in the final 30 days. It lost 9.309 across the full period with 10.178 USDC maximum minute-close drawdown. Every market lost in the final period. Both 60 and 90 bp alternatives also lost. The candle rule is research only.

Sources include [Backpack market data](https://docs.backpack.exchange/), [Guéant, Lehalle and Fernandez-Tapia on inventory risk](https://arxiv.org/abs/1105.3115) and [state-dependent fill probabilities](https://arxiv.org/abs/2403.02572).

## Gateway strategy

Naughty prices a bid and an ask and publishes them together on its signal WebSocket. Trade-gw subscribes, checks the account's inventory and risk limits, and sends eligible legs as post-only orders. The default instrument is `HYPE_USDC_PERP`, with 0.25 HYPE per order and a 0.50 HYPE inventory cap.

## Run on public data

From the Naughty checkout, run a 15-minute paper session using Backpack's public trades, index prices and best bid and ask. It prints a JSON report at the end. Sparse trading can produce zero fills.

```bash
uv run python -m naughty.backpack_mm --market HYPE paper --seconds 900
```

Reproduce the historical result from the included public data. Use `--latency-ms 1500` to reproduce the slower execution case. Set `--maker-bps` before the subcommand and `--taker-bps` after it to use your fee tier.

```bash
sample=examples/backpack_mm/sample
uv run python -m naughty.backpack_mm --market HYPE replay "$sample/HYPE.json.gz" \
  --index "$sample/HYPE-index.json" --funding "$sample/HYPE-funding.json" \
  --latency-ms 500
```

## Connect trade-gw

1. Build and run the trade-gw checkout that includes the `maker_quotes` signal mapper. From the trade-gw directory, `go build -o /tmp/trade-gw-mm ./cmd/trade-gw` produces the native binary. To test the connection, use a separate gateway instance with a mock account. SOL is available on the built-in mock book.
2. From Naughty, start the broadcaster. The local default binds to loopback.

   ```bash
   uv run python -m naughty.backpack_mm --market HYPE --qty 0.25 --max-position 0.50 feed --port 8766
   ```

3. In trade-gw, open **Signals & Replicator → Import from naughty**, paste the printed import token, choose the account under **Trade on**, and click **Import**. The account selection enables execution. Backpack credentials belong to the gateway. For Docker on macOS, supply `feed --host 0.0.0.0 --port 8766 --advertise-url ws://host.docker.internal:8766` and set `NAUGHTY_SIGNAL_AUTH_TOKEN` on Naughty. Enter that secret separately in the import form.
4. Inspect the source connection, signal audit and open orders in the gateway. It can skip a cycle while the subscription warms up, if an existing order or position target owns the market, or when account or venue limits reject a leg. A feed interruption lets resting quotes age out. Expiry is enforced by the running gateway, so an unavailable gateway or exchange can leave orders resting. Stopping the feed leaves filled inventory on the account.

Naughty receives trades and index updates over Backpack's public WebSocket. It initializes its minute index history over public REST. On the execution side, the Backpack adapter submits and cancels via signed REST and receives market and account updates via WebSocket. [Backpack API](https://docs.backpack.exchange/)

## Quote and fill rules

The strategy needs nine consecutive trades, including at least three aggressive buys and three aggressive sells. It anchors fair value to the latest completed minute's index close plus the median of the nine trades' premiums to their contemporaneous index. A one-second publication lag applies to each index close. The half-spread covers the assumed maker fee plus 12 basis points, widens to twice the median absolute print deviation when needed, and has a one-tick minimum. It skips opportunities when the last trade has already moved outside that band.

Naughty can publish once every 30 seconds. Each pair expires after 15 seconds. The gateway moves both prices against its inventory, by up to half the quoted half-spread at the position cap. When the five-minute index move exceeds the half-spread, the countertrend leg can only reduce an existing position by a full clip. The gateway rounds to the venue grid, checks the live book and account, and journals quote cycles to suppress duplicate placements after reconnects.

## Replay results

The sample contains 49,999 public Backpack trades across five perpetuals, the corresponding minute index closes and hourly funding rates. The table shows simulated net USDC at each market's default clip and 500 ms placement and cancellation latency. Each segment starts flat with a fresh signal window. The final third was used during development, so it cannot establish out-of-sample profitability.

| Perpetual | Full sample net | First two-thirds net | Final third net | Full sample fills | Full sample max drawdown |
|---|---:|---:|---:|---:|---:|
| BTC | +0.001274 | +0.059241 | −0.219161 | 22 | 0.157202 |
| ETH | −0.230837 | −0.224012 | −0.006825 | 49 | 0.444246 |
| SOL | +0.074577 | +0.007937 | −0.139896 | 39 | 0.618297 |
| HYPE | +0.062377 | +0.049760 | +0.014003 | 24 | 0.667677 |
| PAXG | +0.003100 | 0.000000 | +0.003100 | 1 | 0.033135 |

HYPE was selected after examining these markets. Its 9,999 trades span December 10, 2026 at 07:55 UTC through December 11 at 19:59 UTC. The final third had six fills. Increasing latency to 1.5 seconds turned full-period net P&L to **−0.168975 USDC**. At 3 seconds it was **−0.240649 USDC**. An earlier price-only HYPE variant lost 0.635 USDC in the final third. The results support further paper testing.

A separate 150-second forward paper session on the public HYPE feed received five trades and produced zero fills. An end-to-end execution test used a real Naughty WebSocket and a separate trade-gw process with the mock SOL account. The gateway accepted both post-only legs and cancelled both on expiry after the broadcaster disconnected.

The replay charges 2 bps maker and 5 bps taker by default, estimates hourly funding on inventory using the last trade before settlement, and closes residual inventory at the last print plus one adverse tick and the taker fee. A fill requires a correctly sided aggressive trade strictly through the quote, and the reported trade quantity caps each fill. The archive has trades and index prices only. Historical post-only eligibility uses the last trade as a proxy for the touch. Queue priority, book depth, actual acknowledgment times and market impact are unobserved. Forward paper mode uses the observed touch and reports P&L before funding. [Backpack fee schedule](https://support.backpack.exchange/exchange/trading/trading-fees) · [Backpack market data](https://docs.backpack.exchange/)
