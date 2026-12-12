import base64
import json
from dataclasses import replace

import pytest

from naughty.backpack_mm import (
    CYCLE_MS,
    LIFE_MS,
    MARKETS,
    LadderMaker,
    MarketMaker,
    QuoteFeed,
    Trade,
    WideMaker,
    bootstrap_milestone,
    fresh_trade,
    load_quote_state,
    reference_at,
    replay,
    resting_orders,
    save_quote_state,
)


def test_bootstrap_milestone_logs_phases_only():
    assert bootstrap_milestone(1, 1, window_full_logged=False) == "first trade received"
    assert bootstrap_milestone(2, 2, window_full_logged=False) is None
    assert bootstrap_milestone(9, 9, window_full_logged=False) == "window full (9 trades)"
    # Window fills late (after a gap cleared it): still logged once.
    assert bootstrap_milestone(12, 9, window_full_logged=False) == "window full (9 trades)"
    assert bootstrap_milestone(10, 9, window_full_logged=True) is None
    assert bootstrap_milestone(49, 9, window_full_logged=True) is None
    assert bootstrap_milestone(50, 9, window_full_logged=True) == "trade #50 received"
    assert bootstrap_milestone(100, 9, window_full_logged=True) == "trade #100 received"
    # Trade #9 itself only logs when the window actually filled.
    assert bootstrap_milestone(9, 3, window_full_logged=False) is None


def test_feed_clock_skew_matches_gateway():
    assert fresh_trade(10008, 10000)
    assert fresh_trade(10250, 10000)
    assert not fresh_trade(10251, 10000)
    assert fresh_trade(8001, 10000)
    assert not fresh_trade(8000, 10000)


def model():
    return MarketMaker(MARKETS["SOL"], 2, 0.25, 0.5)


def tape():
    return [
        Trade(i, 1000 * i, 100.0, 0.25, bool(i % 2), index=100, prior_index=100) for i in range(9)
    ]


def test_causal_warmup_and_gap():
    m = model()
    trades = tape()
    assert all(m.observe(t) is None for t in trades[:-1])
    q = m.observe(trades[-1])
    assert q is not None and q.bid < 100 < q.ask
    assert q.expires_at_ms == q.issued_at_ms + LIFE_MS
    assert m.observe(trades[-1]) is None
    assert m.observe(Trade(20, 50_000, 100, 1, True)) is None


def test_partial_trade_through_fees_and_funding():
    trades = tape()
    probe = model()
    quotes = [q for t in trades if (q := probe.observe(t))]
    q = quotes[0]
    trades.extend(
        [
            Trade(9, 8200, q.bid - 0.01, 2, True),  # still in transit
            Trade(10, 9000, q.bid, 2, True),  # touch only
            Trade(11, 9500, q.bid - 0.01, 2, False),  # wrong aggressor
            Trade(12, 10000, q.bid - 0.01, 0.10, True),  # partial
            Trade(13, 11000, q.bid - 0.02, 1, True),  # remaining 0.15
            Trade(14, 15000, q.ask + 0.01, 1, False),  # exit
            Trade(15, 24000, 100, 1, True),
        ]
    )
    report = replay(model(), trades, 5, 500, {12000: 0.0001})
    fees = (q.ask + q.bid) * 0.25 * 2 / 10000
    funding = -0.25 * trades[-3].price * 0.0001
    assert report["maker_fills"] == 3
    assert report["final_inventory"] == 0
    assert report["matched_gross_usdc"] == pytest.approx((q.ask - q.bid) * 0.25)
    assert report["residual_gross_usdc"] == 0
    assert report["fees_usdc"] == pytest.approx(fees, abs=1e-6)
    assert report["net_usdc"] == pytest.approx((q.ask - q.bid) * 0.25 - fees + funding, abs=1e-6)


def test_wide_quotes_and_unmatched_inventory():
    trades = tape()
    wide = WideMaker(MARKETS["SOL"], 0, 0.25, 0.5)
    q = next(q for t in trades if (q := wide.observe(t)))
    assert (q.bid, q.ask) == (99.82, 100.18)
    trades.append(Trade(9, 9000, 99.80, 0.25, True))
    result = replay(WideMaker(MARKETS["SOL"], 0, 0.25, 0.5), trades, 0, 500, {})
    assert result["matched_gross_usdc"] == 0
    assert result["residual_gross_usdc"] == result["net_usdc"] == -0.0075


def test_ladder_shares_volume_and_unloads_partial_inventory():
    trades = tape()
    maker = LadderMaker(MARKETS["SOL"], 0, 0.30, 0.60, 10, 15)
    pair = next(q for t in trades if (q := maker.observe(t)))
    assert [pair.qty, *(level.qty for level in pair.outer)] == [0.1, 0.2, 0.3]
    trades.extend(
        [
            Trade(9, 9000, 99.50, 0.18, True),
            Trade(10, 10000, 99.75, 0.12, True),
            Trade(11, 11000, 100.20, 0.06, False),
            Trade(12, 12000, 100.40, 0.08, False),
        ]
    )
    result = replay(LadderMaker(MARKETS["SOL"], 0, 0.30, 0.60, 10, 15), trades, 0, 500, {})
    assert result["max_abs_inventory"] == 0.30
    assert result["final_inventory"] == 0.16
    assert result["adding_fills"] == 2
    assert result["reducing_fills"] == 3
    bids = resting_orders(maker, pair, 0.56, (100, 100), buy=True)
    assert len(bids) == 1 and bids[0].remaining == 0.04
    asks = resting_orders(maker, replace(pair, ask_reduce_only=True), 0.16, (100, 100), buy=False)
    assert [o.remaining for o in asks] == [0.10, 0.06]
    assert asks[0].price < pair.ask


def test_quote_feed_import_and_retained_frame():
    feed = QuoteFeed(strategy="backpack_sol_mm", port=8766, announce=False)
    token = feed.import_token().split(":")[-1]
    bundle = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    assert bundle["mapping"] == {"intent_type": "maker_quotes", "symbol_pointer": "/symbol"}
    m = model()
    for trade in tape():
        q = m.observe(trade)
        if q:
            feed.publish_quote(m.market, q)
    msg = feed.latest()["PERP:SOL"]
    assert msg["type"] == "maker_quotes" and msg["issued_at_ms"] == 8000


def test_reference_publication_lag_and_missing_close():
    closes = {60000: 99.0, 300000: 100.0, 360000: 101.0}
    assert reference_at(closes, 360999) == (100.0, None)
    assert reference_at(closes, 361000) == (101.0, 99.0)
    assert reference_at(closes, 421000) == (None, None)


def test_reduce_only_direction_and_missing_index():
    for prior, reduce_bid, reduce_ask in ((102, True, False), (98, False, True)):
        m = model()
        q = None
        for t in tape():
            q = m.observe(replace(t, prior_index=prior))
        assert q and (q.bid_reduce_only, q.ask_reduce_only) == (reduce_bid, reduce_ask)
    m = model()
    assert all(m.observe(replace(t, index=None)) is None for t in tape())


def test_refresh_quote_needs_real_quote_then_requotes_on_index():
    m = model()
    assert m.refresh_quote(8000, 100.0, 100.0, 100.0) is None
    trades = [
        Trade(i, 1000 * i, 101.0, 0.25, bool(i % 2), index=100, prior_index=100) for i in range(9)
    ]
    q = next(q for t in trades if (q := m.observe(t)))
    assert m.refresh_quote(q.issued_at_ms + 1000, 100.0, 100.0, 100.0) is None
    refreshed = m.refresh_quote(q.issued_at_ms + CYCLE_MS, 100.0, 100.0, 100.0)
    assert refreshed is not None
    assert (refreshed.bid, refreshed.ask) == (100.85, 101.15)
    assert refreshed.expires_at_ms == refreshed.issued_at_ms + LIFE_MS
    assert m.refresh_quote(refreshed.issued_at_ms + 1000, 100.0, None, None) is None


def test_ladder_refresh_keeps_outer_levels():
    maker = LadderMaker(MARKETS["SOL"], 0, 0.30, 0.60, 10, 15)
    q = next(q for t in tape() if (q := maker.observe(t)))
    assert len(q.outer) == 2
    refreshed = maker.refresh_quote(q.issued_at_ms + CYCLE_MS, 100.0, 100.0, 100.0)
    assert refreshed is not None and len(refreshed.outer) == 2
    assert [refreshed.qty, *(level.qty for level in refreshed.outer)] == [
        q.qty,
        *(level.qty for level in q.outer),
    ]


def test_quote_state_roundtrip_seeds_refresh(tmp_path):
    path = tmp_path / "state.json"
    m = model()
    assert not load_quote_state(path, m)
    next(q for t in tape() if (q := m.observe(t)))
    save_quote_state(path, m)
    saved_at = json.loads(path.read_text())["saved_at_ms"]
    seeded = model()
    assert load_quote_state(path, seeded, now_ms=saved_at)
    assert seeded.last_basis == m.last_basis
    assert seeded.last_dispersion == m.last_dispersion
    assert seeded.refresh_quote(saved_at, 100.0, 100.0, 100.0) is not None
    stale = model()
    assert not load_quote_state(path, stale, now_ms=saved_at + 3_600_001)
    assert stale.last_basis is None
