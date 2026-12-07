"""Tests for PerpFundingModule, FundingLedgerFSM, custom FeeModel, and live/paper runtime."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import numpy as np
import polars as pl
import pytest
from nautilus_trader.adapters.hyperliquid import (
    HYPERLIQUID_CLIENT_ID,
    HyperliquidAllDexsAssetCtxs,
    HyperliquidEnvironment,
    HyperliquidOpenInterest,
    HyperliquidProductType,
)
from nautilus_trader.common import DataActor, DataActorConfig
from nautilus_trader.execution import FeeModel
from nautilus_trader.infrastructure import RedisCacheConfig
from nautilus_trader.live import LiveExecutionEngineConfig
from nautilus_trader.model import (
    Currency,
    CustomData,
    DataType,
    InstrumentId,
    Money,
)
from nautilus_trader.trading import StrategyConfig as NautilusStrategyConfig

import naughty as nt
import naughty.adapters.hyperliquid as hl_mod
from naughty.adapters.hyperliquid import Hyperliquid
from naughty.expr import InvalidExprError, close
from naughty.funding import (
    AdvanceClockEvent,
    FundingLedgerFSM,
    FundingLedgerPhase,
    FundingSettlementEvent,
    InstrumentFundingSeries,
    PerpFundingModule,
    RebalanceCutoffEvent,
    floor_hour_ns,
    step_funding_ledger,
)
from naughty.live import (
    LiveSubscriptionPlan,
    StateDirLock,
    StateDirLockError,
    _build_live_instrument_map,
    _JsonlEventLogger,
    _LiveAuxBridgeStrategy,
    build_live_subscription_plan,
    load_strategy_state,
    save_strategy_state,
)
from naughty.streams import (
    AdapterCapabilities,
    AdapterDataBundle,
    WarmupAdapterProtocol,
    buy_vol,
    funding,
    l1_depth_usd,
    mark_px,
    oi,
    oracle_px,
    premium,
)

if TYPE_CHECKING:
    from pathlib import Path

    from naughty.portfolio import BarSnapshot, PortfolioContext

_HOUR_NS = 3_600 * 1_000_000_000


def _make_hourly_df(
    n_bars: int,
    *,
    prices: list[float] | None = None,
    funding_rates: list[float] | None = None,
    mark_prices: list[float] | None = None,
    start_dt: datetime | None = None,
) -> pl.DataFrame:
    base = start_dt or datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    ts_list = [base + timedelta(hours=i + 1) for i in range(n_bars)]
    closes = prices if prices is not None else [100.0] * n_bars
    data: dict[str, Any] = {
        "timestamp": ts_list,
        "open": list(closes),
        "high": [c + 1.0 for c in closes],
        "low": [max(0.01, c - 1.0) for c in closes],
        "close": list(closes),
        "volume": [100.0] * n_bars,
    }
    if funding_rates is not None:
        data["funding"] = list(funding_rates)
    if mark_prices is not None:
        data["mark_px"] = list(mark_prices)
    return pl.DataFrame(data)


class _TieredTestFeeModel(FeeModel):
    """Custom Nautilus FeeModel charging distinct bps per symbol."""

    def __init__(self, rate_by_prefix: Mapping[str, float], default_rate: float = 0.0012) -> None:
        super().__init__()
        self._rates = dict(rate_by_prefix)
        self._default = float(default_rate)
        self.calls: list[tuple[str, float, float]] = []

    def get_commission(
        self,
        _order: Any,
        _fill_quantity: Any,
        _fill_px: Any,
        _instrument: Any,
    ) -> Money:
        qty = float(_fill_quantity.as_double())
        px = float(_fill_px.as_double())
        sym_str = str(_instrument.id.symbol)
        rate = self._default
        for prefix, r in self._rates.items():
            if sym_str.startswith(prefix):
                rate = r
                break
        self.calls.append((sym_str, qty, px))
        ccy = getattr(_instrument, "quote_currency", None) or Currency.from_str("USDC")
        return Money(qty * px * rate, ccy)


class _CountingPortfolioModel:
    """Minimal stateful PortfolioModel for persistence & live runtime tests."""

    required_streams: frozenset[str] = frozenset({"funding"})
    warmup_bars: int = 4

    def __init__(self, target: Mapping[str, float] | None = None) -> None:
        self._target = dict(target) if target is not None else {"BTC": 0.5}
        self.bars_seen: int = 0
        self.last_ts: int = -1

    def on_bar(
        self,
        ts_event: int,
        bars: Mapping[str, BarSnapshot],
        aux: Mapping[str, Mapping[str, float]],
    ) -> None:
        del bars, aux
        self.bars_seen += 1
        self.last_ts = int(ts_event)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        return {s: self._target.get(s, 0.0) for s in ctx.symbols if ctx.active_mask.get(s, False)}

    def save_state(self) -> dict[str, Any]:
        return {"bars_seen": self.bars_seen, "last_ts": self.last_ts, "target": self._target}

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.bars_seen = int(state.get("bars_seen", 0))
        self.last_ts = int(state.get("last_ts", -1))
        raw_t = state.get("target")
        if isinstance(raw_t, Mapping):
            self._target = {str(k): float(v) for k, v in raw_t.items()}

    def reset(self) -> None:
        self.bars_seen = 0
        self.last_ts = -1


# ---------------------------------------------------------------------------
# 1. PerpFundingModule in real BacktestEngine & nt.run()
# ---------------------------------------------------------------------------


def test_perp_funding_long_pays_and_short_receives_in_backtest_engine() -> None:
    # 6 hourly bars (01:00..06:00), constant price 100.0, positive funding +1% per hour.
    # Position opens on bar 1 (01:00) -> does NOT pay 01:00 funding; settles 5 hours (02:00..06:00).
    df = _make_hourly_df(6, prices=[100.0] * 6, funding_rates=[0.01] * 6)
    zero_fees = nt.Fees(maker=0.0, taker=0.0)

    long_strat = nt.Strategy("long_hold").long(enter=close > 0.0).size(qty=1.0)
    res_long = nt.run(
        long_strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_long.final_equity == pytest.approx(995.0, abs=1e-6)
    assert res_long.metrics["total_funding_pnl"] == pytest.approx(-5.0, abs=1e-6)
    assert res_long.diagnose()["total_funding_pnl"] == pytest.approx(-5.0, abs=1e-6)
    assert res_long.equity_curve()["equity"][-1] == pytest.approx(995.0, abs=1e-6)
    assert res_long.stats()["pnls"]["USDC"]["PnL (total)"] == pytest.approx(-5.0, abs=1e-6)

    short_strat = nt.Strategy("short_hold").short(enter=close > 0.0).size(qty=1.0)
    res_short = nt.run(
        short_strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_short.final_equity == pytest.approx(1_005.0, abs=1e-6)
    assert res_short.metrics["total_funding_pnl"] == pytest.approx(5.0, abs=1e-6)
    assert res_short.stats()["pnls"]["USDC"]["PnL (total)"] == pytest.approx(5.0, abs=1e-6)

    # Negative funding reverses cashflow sign: long receives, short pays.
    df_neg = _make_hourly_df(6, prices=[100.0] * 6, funding_rates=[-0.01] * 6)
    res_long_neg = nt.run(
        long_strat,
        data=df_neg,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
    )
    assert res_long_neg.final_equity == pytest.approx(1_005.0, abs=1e-6)
    assert res_long_neg.metrics["total_funding_pnl"] == pytest.approx(5.0, abs=1e-6)

    # settle_funding=False disables funding module completely.
    res_disabled = nt.run(
        long_strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=False,
    )
    assert res_disabled.final_equity == pytest.approx(1_000.0, abs=1e-6)
    assert res_disabled.metrics["total_funding_pnl"] == pytest.approx(0.0, abs=1e-12)

    # Spot venues never settle perpetual funding.
    res_spot = nt.run(
        long_strat,
        data=df,
        timeframe="1h",
        symbol="BTCUSDT",
        venue="BINANCE_SPOT",
        capital=1_000.0,
        fees=zero_fees,
        settle_funding=True,
    )
    assert res_spot.metrics["total_funding_pnl"] == pytest.approx(0.0, abs=1e-12)


def test_perp_funding_exit_causality_mark_px_and_multi_symbol() -> None:
    # Enter long at bar 2 (02:00), exit at bar 4 (04:00):
    # Should pay funding ONLY at 03:00 and 04:00 (2 intervals), NOT at 02:00 and NOT at 05:00/06:00.
    # Also verify mark_px overrides close when finite & positive.
    df = _make_hourly_df(
        6,
        prices=[100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        funding_rates=[0.01, 0.01, 0.01, 0.02, 0.05, 0.05],
        mark_prices=[100.0, 100.0, 110.0, 120.0, 100.0, 100.0],
    ).with_columns(
        pl.Series("enter_sig", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        pl.Series("exit_sig", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
    )
    strat = (
        nt.Strategy("windowed_long")
        .long(enter=nt.stream("enter_sig") > 0.5, exit=nt.stream("exit_sig") > 0.5)
        .size(qty=2.0)
    )
    res = nt.run(
        strat,
        data=df,
        timeframe="1h",
        symbol="BTC",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        fees=nt.Fees(0.0, 0.0),
    )
    # 03:00: -2 * 110 * 0.01 = -2.20; 04:00: -2 * 120 * 0.02 = -4.80 => total -7.00
    assert res.metrics["total_funding_pnl"] == pytest.approx(-7.0, abs=1e-6)
    assert res.final_equity == pytest.approx(9_993.0, abs=1e-6)

    # Multi-symbol portfolio: long BTC (+0.5 weight), short ETH (-0.5 weight), flat prices.
    btc_df = _make_hourly_df(5, prices=[100.0] * 5, funding_rates=[0.01] * 5)
    eth_df = _make_hourly_df(5, prices=[50.0] * 5, funding_rates=[0.02] * 5)
    model = _CountingPortfolioModel({"BTC": 0.5, "ETH": -0.5})
    port_strat = nt.Strategy("ls_funding").weights(model=model, every="1h")
    res_multi = nt.run(
        port_strat,
        data={"BTC": btc_df, "ETH": eth_df},
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=1_000.0,
        fees=nt.Fees(0.0, 0.0),
    )
    # Entered at bar 1: BTC notional ~500 pays 1%/h (-5/h), ETH short ~500 receives 2%/h (+10/h).
    # Net funding over 4 carried hours (bars 2..5) is positive (~+20 USD).
    assert float(res_multi.metrics["total_funding_pnl"]) > 15.0
    assert res_multi.final_equity == pytest.approx(
        1_000.0 + float(res_multi.metrics["total_funding_pnl"]), abs=0.5
    )


def test_perp_funding_module_validation_and_reset() -> None:
    iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    with pytest.raises(ValueError, match="length"):
        InstrumentFundingSeries(
            instrument_id=iid,
            ts_event=np.array([1, 2], dtype=np.int64),
            funding_rate=np.array([0.01], dtype=np.float64),
            mark_price=np.array([100.0, 100.0], dtype=np.float64),
        )
    # Unsorted input is automatically sorted monotonically.
    s = InstrumentFundingSeries(
        instrument_id=iid,
        ts_event=np.array([2 * _HOUR_NS, _HOUR_NS], dtype=np.int64),
        funding_rate=np.array([0.02, 0.01], dtype=np.float64),
        mark_price=np.array([200.0, 100.0], dtype=np.float64),
    )
    assert s.ts_event.tolist() == [_HOUR_NS, 2 * _HOUR_NS]
    assert s.funding_rate.tolist() == [0.01, 0.02]

    mod = PerpFundingModule({iid: s}, settlement_currency="USDC")
    mod.reset()
    assert mod.total_funding_pnl == 0.0
    assert mod.settlement_count == 0
    assert mod.funding_by_instrument == {}


# ---------------------------------------------------------------------------
# 2. Pure Algebraic FundingLedgerFSM (Delayed :00 Attribution & Serialization)
# ---------------------------------------------------------------------------


def test_funding_ledger_fsm_delayed_settlement_and_json_roundtrip() -> None:
    t05 = 1_735_689_600_000_000_000  # exact UTC hour boundary
    t06 = t05 + _HOUR_NS
    t07 = t06 + _HOUR_NS

    fsm = FundingLedgerFSM(initial_watermark_ns=t05)
    assert fsm.phase is FundingLedgerPhase.IDLE

    # Pre-rebalance cutoff at 06:00 with open BTC long (+2.0) and ETH short (-3.0).
    fsm.record_rebalance_cutoff(t06, {"BTC": 2.0, "ETH": -3.0})
    assert fsm.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
    assert len(fsm.pending_snapshots) == 1

    # Rebalance now closes BTC to 0.0 and shrinks ETH to -1.0.
    post_rebal_qty = {"BTC": 0.0, "ETH": -1.0}

    # Delayed 06:00 funding arrives for BTC AFTER rebalance -> must attribute to pre-rebalance +2.0!
    rec_btc = fsm.settle(
        ts_event=t06,
        symbol="BTC",
        rate=0.0001,
        mark_price=50_000.0,
        current_qty=post_rebal_qty,
    )
    assert rec_btc is not None
    assert rec_btc.attributed_via_snapshot is True
    assert rec_btc.signed_qty == pytest.approx(2.0)
    assert rec_btc.cashflow == pytest.approx(-10.0)
    # Still waiting for ETH's 06:00 settlement!
    assert fsm.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    # Duplicate BTC 06:00 settlement is idempotently ignored.
    assert (
        fsm.settle(
            ts_event=t06,
            symbol="BTC",
            rate=0.0001,
            mark_price=50_000.0,
            current_qty=post_rebal_qty,
        )
        is None
    )

    # JSON round-trip while mid-flight in AWAITING_DELAYED_SETTLEMENT!
    raw_json = fsm.to_json()
    restored = FundingLedgerFSM.from_json(raw_json)
    assert restored.state == fsm.state
    assert restored.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    # Delayed 06:00 ETH funding -> attributes to pre-rebalance -3.0 and transitions to IDLE.
    rec_eth = restored.settle(
        ts_event=t06,
        symbol="ETH",
        rate=0.0002,
        mark_price=3_000.0,
        current_qty=post_rebal_qty,
    )
    assert rec_eth is not None
    assert rec_eth.attributed_via_snapshot is True
    assert rec_eth.signed_qty == pytest.approx(-3.0)
    assert rec_eth.cashflow == pytest.approx(1.8)
    assert restored.phase is FundingLedgerPhase.IDLE
    assert restored.pending_snapshots == ()
    assert restored.cumulative_funding == pytest.approx(-8.2)
    assert restored.settlement_seq == 2

    # Next hour (07:00) in IDLE uses live post-rebalance ETH qty (-1.0).
    rec_eth_07 = restored.settle(
        ts_event=t07,
        symbol="ETH",
        rate=0.0002,
        mark_price=3_000.0,
        current_qty=post_rebal_qty,
    )
    assert rec_eth_07 is not None
    assert rec_eth_07.attributed_via_snapshot is False
    assert rec_eth_07.signed_qty == pytest.approx(-1.0)
    assert rec_eth_07.cashflow == pytest.approx(0.6)


def test_funding_ledger_fsm_staggered_cutoffs_and_clock_watermark() -> None:
    t06 = 1_735_689_600_000_000_000
    t07 = t06 + _HOUR_NS
    t12 = t06 + 6 * _HOUR_NS

    s0 = FundingLedgerFSM(initial_watermark_ns=t06 - _HOUR_NS).state
    s1, _ = step_funding_ledger(s0, RebalanceCutoffEvent(t06, {"BTC": 1.0}))
    s2, _ = step_funding_ledger(s1, RebalanceCutoffEvent(t12, {"BTC": 4.0}))
    assert len(s2.pending_snapshots) == 2

    # AdvanceClockEvent must never cross earliest unsettled cutoff (t06 - 1).
    s3, _ = step_funding_ledger(s2, AdvanceClockEvent(t12 + 120_000_000_000, {"BTC": 0.0}))
    assert s3.watermark_ns < t06

    # 06:00 uses first snapshot (1.0), 07:00 uses second snapshot (4.0).
    s4, r06 = step_funding_ledger(
        s3, FundingSettlementEvent(t06, "BTC", 0.001, 100.0, {"BTC": 0.0})
    )
    assert r06 is not None and r06.signed_qty == pytest.approx(1.0)
    s5, r07 = step_funding_ledger(
        s4, FundingSettlementEvent(t07, "BTC", 0.001, 100.0, {"BTC": 0.0})
    )
    assert r07 is not None and r07.signed_qty == pytest.approx(4.0)

    # Non-finite rate / non-positive mark price ignored cleanly.
    s6, bad = step_funding_ledger(
        s5, FundingSettlementEvent(t12, "BTC", float("nan"), 100.0, {"BTC": 0.0})
    )
    assert bad is None and s6 == s5

    # Flat & IDLE advances watermark all the way to now_ns.
    idle_s = FundingLedgerFSM(initial_watermark_ns=t06).state
    adv_s, _ = step_funding_ledger(idle_s, AdvanceClockEvent(t12 + 5_000_000_000, {}))
    assert adv_s.watermark_ns == t12 + 5_000_000_000
    assert floor_hour_ns(t12 + 5_000_000_000) == t12


# ---------------------------------------------------------------------------
# 3. Custom FeeModel Passthrough, ffill_limit & Hyperliquid Standard Perps
# ---------------------------------------------------------------------------


def test_custom_fee_model_passthrough_and_ffill_limit_in_runner() -> None:
    btc_df = _make_hourly_df(5, prices=[100.0] * 5)
    alt_df = _make_hourly_df(5, prices=[100.0] * 5)
    model = _CountingPortfolioModel({"BTC": 0.5, "ALT": 0.5})
    strat = nt.Strategy("tiered_fee_test").weights(model=model, every="1h")

    custom_fee = _TieredTestFeeModel({"BTC": 0.0005, "ALT": 0.0012})
    res = nt.run(
        strat,
        data={"BTC": btc_df, "ALT": alt_df},
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        fee_model=custom_fee,
        settle_funding=False,
    )
    assert len(custom_fee.calls) >= 2
    # BTC fill ~5000 * 5bps = 2.50, ALT fill ~5000 * 12bps = 6.00 -> total fee ~8.50
    assert 10_000.0 - res.final_equity == pytest.approx(8.50, abs=0.25)

    with pytest.raises(InvalidExprError, match="FeeModel"):
        nt.run(
            strat,
            data={"BTC": btc_df, "ALT": alt_df},
            timeframe="1h",
            fee_model=cast("Any", "not_a_fee_model"),
        )

    # ffill_limit passthrough: ALT disappears after bar 2 -> flattened after streak > 1.
    alt_delist = _make_hourly_df(2, prices=[100.0, 100.0])
    res_delist = nt.run(
        nt.Strategy("delist_test").weights(
            model=_CountingPortfolioModel({"BTC": 0.5, "ALT": 0.5}),
            every="1h",
        ),
        data={"BTC": btc_df, "ALT": alt_delist},
        timeframe="1h",
        venue="HYPERLIQUID_PERP",
        capital=10_000.0,
        ffill_limit=1,
        fees=nt.Fees(0.0, 0.0),
    )
    alt_trades = res_delist.trades().filter(pl.col("instrument_id").str.starts_with("ALT"))
    assert alt_trades.height == 1
    assert bool(alt_trades["is_closed"][0]) is True


def test_hyperliquid_standard_perps_custom_fee_model_and_universe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hl_std = Hyperliquid(hip3=False)
    assert hl_std.dex == ""
    assert hl_std.resolve_instrument_id("BTC") == "BTC-USD-PERP.HYPERLIQUID"

    custom_fee = _TieredTestFeeModel({"BTC": 0.0005})
    sb_cfg = hl_std.build_sandbox_exec_config(capital=50_000.0, fee_model=custom_fee)
    assert sb_cfg.fee_model is custom_fee

    with pytest.raises(TypeError, match="FeeModel"):
        hl_std.build_sandbox_exec_config(fee_model=cast("Any", "bad"))

    live_cfg = hl_std.build_live_exec_config(private_key="0x" + "22" * 32)
    assert live_cfg.product_types == [HyperliquidProductType.PERP]

    posted: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted.append(body)
        if body.get("type") == "meta":
            return httpx.Response(
                200,
                json={
                    "universe": [
                        {"name": "BTC", "szDecimals": 5},
                        {"name": "ETH", "szDecimals": 4},
                        {"name": "DEAD", "isDelisted": True},
                        {"name": "USDC", "szDecimals": 2},
                    ]
                },
            )
        return httpx.Response(
            200,
            json=[
                {"universe": [{"name": "BTC"}]},
                [{"openInterest": "99.0", "markPx": "50000.0"}],
            ],
        )

    real_client = httpx.Client

    def _mock_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_client)

    transport = httpx.MockTransport(_handler)
    universe = hl_std.fetch_perp_universe(exclude={"USDC"}, transport=transport)
    assert universe == ["BTC", "ETH"]
    assert posted[0] == {"type": "meta"}  # no "dex": "xyz" for hip3=False

    ctxs = hl_std.fetch_asset_ctxs(["BTC"], transport=transport)
    assert ctxs["BTC"]["oi"] == pytest.approx(99.0)
    assert "dex" not in posted[1]

    # Default (no transport/client DI) delegates to native Rust HyperliquidHttpClient
    nt_calls: list[dict[str, Any]] = []

    class _FakeNtHttpClient:
        def __init__(self, *, environment: Any, timeout_secs: int) -> None:
            nt_calls.append({"env": environment, "timeout_secs": timeout_secs})

        async def load_instrument_definitions(
            self,
            *,
            include_spot: bool = True,
            include_perps: bool = True,
            include_perps_hip3: bool = False,
            include_outcomes: bool = False,
        ) -> list[Any]:
            nt_calls.append(
                {
                    "include_spot": include_spot,
                    "include_perps": include_perps,
                    "include_perps_hip3": include_perps_hip3,
                    "include_outcomes": include_outcomes,
                }
            )
            return [
                SimpleNamespace(id=InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")),
                SimpleNamespace(id=InstrumentId.from_str("ETH-USD-PERP.HYPERLIQUID")),
                SimpleNamespace(id=InstrumentId.from_str("USDC-USD-PERP.HYPERLIQUID")),
                SimpleNamespace(id=InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")),
            ]

    monkeypatch.setattr(hl_mod, "HyperliquidHttpClient", _FakeNtHttpClient)
    nt_universe = hl_std.fetch_perp_universe(exclude={"USDC"})
    assert nt_universe == ["BTC", "ETH"]
    assert nt_calls[0]["env"] == HyperliquidEnvironment.MAINNET
    assert nt_calls[1] == {
        "include_spot": False,
        "include_perps": True,
        "include_perps_hip3": False,
        "include_outcomes": False,
    }

    # load_backtest handles plan with tradable_symbols=None and symbols=None gracefully
    bundle = hl_std.load_backtest(
        SimpleNamespace(tradable_symbols=None), timeframe="1h", symbols=None
    )
    assert bundle is not None and bundle.instruments == {}


# ---------------------------------------------------------------------------
# 4. Capability-Gated Live Subscriptions
# ---------------------------------------------------------------------------


def test_capability_gated_subscription_plan_and_bridge_on_start() -> None:
    # Bar-only strategy with funding only -> ONLY funding_rates, no quotes/trades/mark/index/poller
    bar_plan = build_live_subscription_plan(
        frozenset({"funding"}), min_resolution="bar", settle_funding=True
    )
    assert bar_plan == LiveSubscriptionPlan(
        quotes=False,
        trades=False,
        mark_prices=False,
        index_prices=False,
        funding_rates=True,
        poll_asset_ctxs=False,
        poll_tradfi=False,
    )
    assert bar_plan.needs_poller_thread is False

    # Pure bar OHLCV strategy with settle_funding=False -> zero aux subscriptions
    minimal_plan = build_live_subscription_plan(
        frozenset(), min_resolution="bar", settle_funding=False
    )
    assert not any(
        [
            minimal_plan.quotes,
            minimal_plan.trades,
            minimal_plan.mark_prices,
            minimal_plan.index_prices,
            minimal_plan.funding_rates,
            minimal_plan.poll_asset_ctxs,
            minimal_plan.poll_tradfi,
        ]
    )

    # Quotes / trades / oi / mark / index / tick gating
    q_plan = build_live_subscription_plan(frozenset({"l1_depth_usd"}), settle_funding=False)
    assert q_plan.quotes is True and q_plan.trades is False and q_plan.asset_ctxs_ws is False
    assert q_plan.poll_asset_ctxs is False

    t_plan = build_live_subscription_plan(frozenset({"buy_vol"}), settle_funding=False)
    assert t_plan.trades is True and t_plan.quotes is False and t_plan.asset_ctxs_ws is False
    assert t_plan.poll_asset_ctxs is False

    oi_plan = build_live_subscription_plan(frozenset({"oi"}), settle_funding=False)
    assert oi_plan.asset_ctxs_ws is True and oi_plan.poll_asset_ctxs is False
    assert oi_plan.needs_poller_thread is False
    assert oi_plan.quotes is False and oi_plan.trades is False

    prem_plan = build_live_subscription_plan(frozenset({"premium"}), settle_funding=False)
    assert prem_plan.asset_ctxs_ws is True and prem_plan.poll_asset_ctxs is False
    assert prem_plan.mark_prices is True
    assert prem_plan.index_prices is True

    tick_plan = build_live_subscription_plan(
        frozenset(), min_resolution="tick", settle_funding=False
    )
    assert tick_plan.quotes is True and tick_plan.trades is True

    # Verify via actual _LiveAuxBridgeStrategy (DataActor) on_start() and on_data() calls!
    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    calls: list[tuple[str, Any]] = []

    class _SpyBridge(_LiveAuxBridgeStrategy):
        @property
        def cache(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(instrument=lambda _iid: object())

        def subscribe_quotes(
            self,
            instrument_id: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("quotes", instrument_id))

        def subscribe_trades(
            self,
            instrument_id: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("trades", instrument_id))

        def subscribe_mark_prices(
            self,
            instrument_id: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("mark_prices", instrument_id))

        def subscribe_index_prices(
            self,
            instrument_id: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("index_prices", instrument_id))

        def subscribe_funding_rates(
            self,
            instrument_id: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("funding_rates", instrument_id))

        def subscribe_bars(
            self,
            bar_type: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del client_id, params
            calls.append(("bars", bar_type))

        def subscribe_data(
            self,
            data_type: Any,
            client_id: Any = None,
            params: Any = None,
        ) -> None:
            del params
            calls.append(("data", (data_type, client_id)))

    # Case 1: Lightweight bar+funding strategy -> only funding_rates + bars, no poller thread
    bar_strat = nt.Strategy("light").weights(model=_CountingPortfolioModel(), every="6h")
    compiled_light = bar_strat.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
    )
    bridge1 = _SpyBridge(DataActorConfig())
    assert isinstance(bridge1, DataActor)
    bridge1.configure(
        compiled_strategy=compiled_light,
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        state_path=None,
        mode="paper",
        strategy_name="light",
        trader_id="SPY-1",
        timeframe="1h",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=bar_plan,
    )
    bridge1.on_start()
    called_kinds = {kind for kind, _ in calls}
    assert called_kinds == {"funding_rates", "bars"}
    assert bridge1._poller_thread is None

    # Case 2: Rich aux strategy uses native WS HyperliquidAllDexsAssetCtxs (zero REST poller!)
    calls.clear()
    rich_strat = (
        nt.Strategy("rich")
        .long(
            enter=nt.all_of(
                l1_depth_usd > 10.0,
                buy_vol > 1.0,
                oi > 0.0,
                premium > 0.0,
                mark_px > 0.0,
                oracle_px > 0.0,
                funding > -1.0,
            )
        )
        .size(qty=1.0)
    )
    rich_plan_static = rich_strat.inspect(timeframe="1m")
    rich_sub = build_live_subscription_plan(
        rich_plan_static.required_streams,
        min_resolution=rich_plan_static.min_resolution,
        settle_funding=True,
    )
    assert rich_sub.quotes and rich_sub.trades and rich_sub.mark_prices
    assert rich_sub.index_prices and rich_sub.funding_rates
    assert rich_sub.asset_ctxs_ws is True and rich_sub.poll_asset_ctxs is False
    assert rich_sub.needs_poller_thread is False

    compiled_rich = rich_strat.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1m",
    )
    bridge2 = _SpyBridge(DataActorConfig())
    bridge2.configure(
        compiled_strategy=compiled_rich,
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="rich",
        trader_id="SPY-2",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=rich_sub,
    )
    bridge2.on_start()
    assert bridge2._poller_thread is None
    data_subs = [payload for kind, payload in calls if kind == "data"]
    assert len(data_subs) == 1
    assert data_subs[0][0] == DataType(HyperliquidAllDexsAssetCtxs.__name__)
    assert data_subs[0][1] == HYPERLIQUID_CLIENT_ID

    # Native WS HyperliquidAllDexsAssetCtxs & HyperliquidOpenInterest update bridge + compiled
    ws_all = HyperliquidAllDexsAssetCtxs.from_json(
        {
            "entries": [
                {
                    "dex": "",
                    "instrument_id": "BTC-USD-PERP.HYPERLIQUID",
                    "mark_price": "60120.0",
                    "oracle_price": "60000.0",
                    "prev_day_price": "59000.0",
                    "funding_rate": "0.00015",
                    "open_interest": "4321.5",
                    "premium": "0.002",
                    "day_ntl_volume": "100000000",
                    "day_base_volume": "1666",
                },
                {
                    "dex": "",
                    "instrument_id": "ETH-USD-PERP.HYPERLIQUID",
                    "mark_price": "3000.0",
                    "oracle_price": "3000.0",
                    "prev_day_price": "2950.0",
                    "funding_rate": "0.0001",
                    "open_interest": "9999.0",
                    "day_ntl_volume": "50000000",
                    "day_base_volume": "16666",
                },
            ],
            "ts_event": 1_780_000_000_000_000_000,
            "ts_init": 1_780_000_000_000_000_000,
        }
    )
    bridge2.on_data(CustomData(DataType(HyperliquidAllDexsAssetCtxs.__name__), ws_all))
    assert bridge2.last_aux["BTC"]["oi"] == pytest.approx(4321.5)
    assert bridge2.last_aux["BTC"]["premium"] == pytest.approx(0.002)
    assert bridge2.last_aux["BTC"]["mark_px"] == pytest.approx(60120.0)
    assert "ETH" not in bridge2.last_aux

    ws_oi = HyperliquidOpenInterest(
        inst_id,
        Decimal("5555.25"),
        1_780_000_001_000_000_000,
        1_780_000_001_000_000_000,
    )
    bridge2.on_data(ws_oi)
    assert bridge2.last_aux["BTC"]["oi"] == pytest.approx(5555.25)


# ---------------------------------------------------------------------------
# 5. Exclusive .lock Guard, State Save/Reload & Bulk Warmup Hydration
# ---------------------------------------------------------------------------


def test_state_dir_lock_exclusive_and_subprocess_rejection(tmp_path: Path) -> None:
    state_dir = tmp_path / "locked_state"
    with StateDirLock(state_dir) as lock1:
        assert (state_dir / ".lock").is_file()
        # Re-entering same instance fails fast
        with pytest.raises(StateDirLockError, match="already held"):
            lock1.acquire()
        # Separate lock handle in same process fails fast
        with pytest.raises(StateDirLockError, match="locked by another process"):
            StateDirLock(state_dir).acquire()
        # Separate OS process also fails fast!
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "from naughty.live import StateDirLock, StateDirLockError\n"
                    f"lock = StateDirLock({str(state_dir)!r})\n"
                    "try:\n"
                    "    lock.acquire()\n"
                    "    sys.exit(2)\n"
                    "except StateDirLockError:\n"
                    "    sys.exit(0)\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode == 0, f"stderr={probe.stderr!r}"

    # After exiting context, a fresh lock acquires cleanly
    with StateDirLock(state_dir):
        assert (state_dir / ".lock").is_file()


def test_strategy_state_and_funding_ledger_atomic_save_reload_roundtrip(tmp_path: Path) -> None:
    model_a = _CountingPortfolioModel({"BTC": 0.4})
    strat_a = nt.Strategy("persist_test").weights(model=model_a, every="1h")
    compiled_a: Any = strat_a.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
    )
    wdf = _make_hourly_df(5, prices=[100.0, 101.0, 102.0, 103.0, 104.0], funding_rates=[0.0001] * 5)
    compiled_a.naughty_hydrate_warmup_frames({"BTC": wdf}, base_timeframe="1h")
    assert model_a.bars_seen == 5

    t06 = 1_735_689_600_000_000_000
    ledger_a = FundingLedgerFSM(initial_watermark_ns=t06 - _HOUR_NS)
    ledger_a.record_rebalance_cutoff(t06, {"BTC": 1.5})

    state_file = tmp_path / "strategy_state.json"
    save_strategy_state(state_file, compiled_a, ledger_a)
    assert state_file.is_file()
    assert list(tmp_path.glob("*.tmp.*")) == []

    loaded_bytes, loaded_ledger = load_strategy_state(state_file)
    assert loaded_bytes is not None
    assert loaded_ledger is not None
    assert loaded_ledger.state == ledger_a.state
    assert loaded_ledger.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT

    model_b = _CountingPortfolioModel({"BTC": 0.0})
    strat_b = nt.Strategy("persist_test").weights(model=model_b, every="1h")
    compiled_b: Any = strat_b.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
    )
    compiled_b.on_load(loaded_bytes)
    assert model_b.bars_seen == 5
    assert model_b.last_ts == model_a.last_ts


def test_live_paper_bulk_warmup_lock_and_state_reload_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise nt.paper() end-to-end with mocked LiveNode: bulk warmup, lock, save & reload."""

    class _FakeBulkWarmupAdapter:
        def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
            self._frames = frames
            self.bulk_calls: list[tuple[tuple[str, ...], str, int]] = []

        @property
        def name(self) -> str:
            return "fake_archive"

        def capabilities(self) -> AdapterCapabilities:
            return AdapterCapabilities(
                name="fake_archive",
                provides_ohlcv=True,
                provides_streams=frozenset({"funding"}),
                tradeable=True,
                symbols=frozenset(self._frames.keys()),
            )

        def can_provide_symbol(self, symbol: str) -> bool:
            return symbol in self._frames

        def load_backtest(
            self,
            plan: Any,
            *,
            timeframe: str,
            symbols: Sequence[str] | None = None,
            start: str | None = None,
            end: str | None = None,
        ) -> AdapterDataBundle | None:
            del plan, timeframe, symbols, start, end
            return None

        def hydrate_warmup_bulk(
            self,
            symbols: Sequence[str],
            *,
            timeframe: str,
            lookback_bars: int,
            required_streams: frozenset[str] = frozenset(),
        ) -> Mapping[str, pl.DataFrame]:
            del required_streams
            self.bulk_calls.append((tuple(symbols), timeframe, int(lookback_bars)))
            return {s: self._frames[s].tail(lookback_bars) for s in symbols if s in self._frames}

    frames = {
        "BTC": _make_hourly_df(6, prices=[100.0 + i for i in range(6)], funding_rates=[0.0001] * 6),
        "ETH": _make_hourly_df(6, prices=[50.0 + i for i in range(6)], funding_rates=[0.0002] * 6),
    }
    archive = _FakeBulkWarmupAdapter(frames)
    assert isinstance(archive, WarmupAdapterProtocol)

    captured_exec_cfgs: list[Any] = []
    captured_actors: list[Any] = []
    captured_strategies: list[Any] = []

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            captured_actors.append(actor)

        def add_strategy(self, strat: Any) -> None:
            captured_strategies.append(strat)

        def handle(self) -> Any:
            return SimpleNamespace(stop=lambda: None)

        def run(self) -> None:
            return None

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def add_data_client(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def add_simulated_exec_client(self, _name: Any, _factory: Any, cfg: Any) -> None:
            captured_exec_cfgs.append(cfg)

        def with_timeout_connection_secs(self, _v: int) -> None:
            return None

        def with_timeout_disconnection_secs(self, _v: int) -> None:
            return None

        def with_delay_post_stop_secs(self, _v: int) -> None:
            return None

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )

    state_dir = tmp_path / "paper_runtime"
    custom_fee = _TieredTestFeeModel({"BTC": 0.0005, "ETH": 0.0008})

    # Run 1: fresh start with bulk warmup + custom fee_model -> writes strategy_state.json
    model1 = _CountingPortfolioModel({"BTC": 0.5, "ETH": -0.5})
    strat1 = (
        nt.Strategy("paper_smoke")
        .use(Hyperliquid(hip3=False), archive)
        .weights(model=model1, every="6h")
    )
    res1 = nt.paper(
        strat1,
        timeframe="1h",
        fee_model=custom_fee,
        settle_funding=True,
        ffill_limit=24,
        state_dir=state_dir,
        hydrate_warmup=True,
        warmup_bars=6,
        max_seconds=2.0,
    )
    assert res1.traded_symbols == ("BTC", "ETH")
    assert res1.warmup_bars_loaded == 12  # 2 symbols x 6 bars
    assert archive.bulk_calls == [(("BTC", "ETH"), "1h", 6)]
    assert model1.bars_seen == 6
    assert captured_exec_cfgs[0].fee_model is custom_fee
    assert res1.strategy_state_path == state_dir / "strategy_state.json"
    assert (state_dir / "strategy_state.json").is_file()
    assert (state_dir / "state.json").is_file()
    # Bridge DataActor subscription plan must be lightweight (funding_rates only, no poller)
    bridge1 = captured_actors[0]
    assert isinstance(bridge1, DataActor)
    assert bridge1.subscription_plan.funding_rates is True
    assert bridge1.subscription_plan.quotes is False
    assert bridge1.subscription_plan.trades is False
    assert bridge1.subscription_plan.asset_ctxs_ws is False
    assert bridge1.subscription_plan.poll_asset_ctxs is False

    # Run 2 (restart): restores strategy_state.json BEFORE warmup so model does NOT double-step!
    model2 = _CountingPortfolioModel({"BTC": 0.0, "ETH": 0.0})
    strat2 = (
        nt.Strategy("paper_smoke")
        .use(Hyperliquid(hip3=False), archive)
        .weights(model=model2, every="6h")
    )
    res2 = nt.paper(
        strat2,
        timeframe="1h",
        fee_model=custom_fee,
        settle_funding=True,
        state_dir=state_dir,
        hydrate_warmup=True,
        warmup_bars=6,
        max_seconds=2.0,
    )
    assert res2.traded_symbols == ("BTC", "ETH")
    assert model2.bars_seen == 6  # restored from state, not double-counted to 12!

    # Concurrent lock held -> nt.paper() fails fast with StateDirLockError
    with StateDirLock(state_dir), pytest.raises(StateDirLockError):
        nt.paper(
            strat2,
            timeframe="1h",
            state_dir=state_dir,
            max_seconds=1.0,
        )


def test_bridge_pre_rebalance_funding_capture_and_periodic_checkpointing(tmp_path: Path) -> None:
    """Verify _LiveAuxBridgeStrategy snapshots pre-rebalance qty at :00 & checkpoints atomically."""
    inst_id = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    t06 = 1_735_689_600_000_000_000  # exact :00 UTC hour boundary
    t07 = t06 + _HOUR_NS

    model = _CountingPortfolioModel({"BTC": 0.5})
    strat = nt.Strategy("bridge_funding").weights(model=model, every="1h")
    compiled: Any = strat.compile(
        instruments={"BTC": "BTC-USD-PERP.HYPERLIQUID"},
        timeframe="1h",
    )
    ledger = FundingLedgerFSM(initial_watermark_ns=t06 - _HOUR_NS)
    state_file = tmp_path / "strategy_state.json"

    live_positions: list[Any] = [SimpleNamespace(instrument_id=inst_id, signed_qty=2.0)]

    class _MockCacheBridge(_LiveAuxBridgeStrategy):
        @property
        def cache(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(positions_open=lambda: list(live_positions))

    bridge = _MockCacheBridge(NautilusStrategyConfig())
    bridge.configure(
        compiled_strategy=compiled,
        symbol_by_inst_id={inst_id: "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(tmp_path / "events.jsonl"),
        state_path=tmp_path / "state.json",
        strategy_state_path=state_file,
        mode="paper",
        strategy_name="bridge_funding",
        trader_id="BRIDGE-FND",
        timeframe="1h",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=build_live_subscription_plan(
            frozenset({"funding"}), min_resolution="bar", settle_funding=True
        ),
        funding_ledger=ledger,
    )

    bt = compiled._subscribe_bar_types[0]
    bar_06 = SimpleNamespace(
        bar_type=bt,
        ts_event=t06,
        close=SimpleNamespace(as_double=lambda: 50_000.0),
    )
    # 1. Bridge sees 06:00 bar BEFORE compiled rebalances -> captures pre-rebalance qty=2.0!
    bridge.on_bar(bar_06)
    assert ledger.phase is FundingLedgerPhase.AWAITING_DELAYED_SETTLEMENT
    assert bridge.last_prices["BTC"] == pytest.approx(50_000.0)

    # 2. Rebalance now closes BTC position in cache to flat!
    live_positions.clear()

    # 3. Delayed 06:00 funding arrives 15s late -> attributes to pre-rebalance qty=2.0 & saves.
    fr_06 = SimpleNamespace(
        instrument_id=inst_id,
        rate=0.0001,
        ts_event=t06 + 15_000_000_000,
    )
    bridge.on_funding_rate(fr_06)
    assert ledger.phase is FundingLedgerPhase.IDLE
    assert ledger.cumulative_funding == pytest.approx(-10.0)
    assert bridge.checkpoints_written == 1
    assert state_file.is_file()

    # 4. Next bar at 07:00 triggers periodic bar_flush checkpoint once per timestamp!
    bar_07 = SimpleNamespace(
        bar_type=bt,
        ts_event=t07,
        close=SimpleNamespace(as_double=lambda: 50_500.0),
    )
    bridge.on_bar(bar_07)
    assert bridge.checkpoints_written == 2
    _, restored_ledger = load_strategy_state(state_file)
    assert restored_ledger is not None
    assert restored_ledger.cumulative_funding == pytest.approx(-10.0)


def test_build_live_instrument_map_respects_universe_and_model_exclude_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live universe discovery passes and filters universe_spec + model exclude_symbols."""

    class _ExcludedModel(_CountingPortfolioModel):
        exclude_symbols: frozenset[str] = frozenset({"PAXG", "USDC"})

    hl_std = Hyperliquid(hip3=False)
    seen_exclude: list[frozenset[str]] = []

    def _fake_fetch_perp_universe(*, exclude: Any = (), timeout: float = 6.0) -> list[str]:
        del timeout
        ex = frozenset(str(s) for s in exclude)
        seen_exclude.append(ex)
        raw = ["BTC", "ETH", "PAXG", "PURR", "USDC", "SOL"]
        return [s for s in raw if s not in ex]

    monkeypatch.setattr(hl_std, "fetch_perp_universe", _fake_fetch_perp_universe)

    strat = (
        nt.Strategy("excl_live")
        .use(hl_std)
        .universe(exclude=("PURR",))
        .weights(model=_ExcludedModel(), every="6h")
    )
    resolved, traded, refs = _build_live_instrument_map(strat, hl_std, None, None)
    assert seen_exclude == [frozenset({"PAXG", "PURR", "USDC"})]
    assert traded == ("BTC", "ETH", "SOL")
    assert refs == ()
    assert set(resolved) == {"BTC", "ETH", "SOL"}

    # Adapter-advertised universe symbols are also filtered against exclude_set.
    fake_adapter = SimpleNamespace(
        capabilities=lambda: AdapterCapabilities(
            name="fake_uni",
            tradeable=True,
            symbols=frozenset({"BTC", "PAXG", "PURR", "ETH"}),
        )
    )
    _, traded_ad, _ = _build_live_instrument_map(
        strat, hl_std, None, None, raw_adapters=(fake_adapter,)
    )
    assert traded_ad == ("BTC", "ETH")


def test_live_node_clock_max_seconds_pure_hl_warmup_and_builder_knobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Clock.set_time_alert_ns for max_seconds, pure-HL warmup, and LiveNodeBuilder knobs."""
    builder_calls: list[tuple[str, Any]] = []
    captured_actors: list[Any] = []
    alerts: list[tuple[str, int, Any]] = []
    stopped = {"called": False}

    class _FakeClock:
        def timestamp_ns(self) -> int:
            return 1_780_000_000_000_000_000

        def set_time_alert_ns(
            self,
            *,
            name: str,
            alert_time_ns: int,
            callback: Any = None,
            allow_past: Any = None,
        ) -> None:
            del allow_past
            alerts.append((name, alert_time_ns, callback))

        def cancel_timer(self, name: str) -> None:
            builder_calls.append(("cancel_timer", name))

    class _FakeHandle:
        def stop(self) -> None:
            stopped["called"] = True

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            captured_actors.append(actor)

        def add_strategy(self, _strat: Any) -> None:
            return None

        def handle(self) -> _FakeHandle:
            return _FakeHandle()

        def run(self) -> None:
            return None

        def dispose(self) -> None:
            return None

    class _FakeBuilder:
        def add_data_client(self, _name: Any, _factory: Any, cfg: Any) -> None:
            builder_calls.append(("data_cfg", cfg))

        def add_exec_client(self, _name: Any, _factory: Any, cfg: Any) -> None:
            builder_calls.append(("exec_cfg", cfg))

        def with_exec_engine_config(self, cfg: Any) -> None:
            builder_calls.append(("exec_engine_config", cfg))

        def with_reconciliation(self, v: bool) -> None:
            builder_calls.append(("reconciliation", v))

        def with_reconciliation_lookback_mins(self, v: int) -> None:
            builder_calls.append(("reconciliation_lookback_mins", v))

        def with_cache_database_factory(self, cfg: Any) -> None:
            builder_calls.append(("cache_db", cfg))

        def with_load_state(self, v: bool) -> None:
            builder_calls.append(("load_state", v))

        def with_save_state(self, v: bool) -> None:
            builder_calls.append(("save_state", v))

        def with_timeout_connection_secs(self, _v: int) -> None:
            return None

        def with_timeout_disconnection_secs(self, _v: int) -> None:
            return None

        def with_delay_post_stop_secs(self, _v: int) -> None:
            return None

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        sys.modules["naughty.live"],
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )

    state_dir = tmp_path / "pure_hl_live"
    cache_db = RedisCacheConfig()
    exec_cfg = LiveExecutionEngineConfig(reconciliation=False)
    strat = nt.Strategy("pure_hl").use(Hyperliquid(hip3=False)).weights(nt.close * 0.0)
    res = nt.live(
        strat,
        timeframe="1m",
        symbol="BTC",
        private_key="0x" + "44" * 32,
        confirm_live=True,
        hydrate_warmup=True,
        warmup_bars=10,
        max_seconds=3.5,
        state_dir=state_dir,
        stale_stream_recovery=True,
        max_retries=7,
        reconciliation=True,
        reconciliation_lookback_mins=15,
        cache_database_config=cache_db,
        exec_engine_config=exec_cfg,
    )
    assert res.warmup_bars_loaded == 0
    events = [
        json.loads(line)["event"]
        for line in (state_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "warmup_native_request_bars" in events

    by_key = dict(builder_calls)
    call_names = [k for k, _ in builder_calls]
    assert by_key["data_cfg"].stale_stream_recovery_enabled is True
    assert by_key["exec_cfg"].max_retries == 7
    assert by_key["reconciliation"] is True
    assert by_key["reconciliation_lookback_mins"] == 15
    assert by_key["cache_db"] is cache_db
    assert by_key["exec_engine_config"] is exec_cfg
    assert by_key["load_state"] is True
    assert by_key["save_state"] is True
    # Explicit reconciliation overrides must apply AFTER exec_engine_config
    assert call_names.index("exec_engine_config") < call_names.index("reconciliation")
    assert call_names.index("exec_engine_config") < call_names.index("reconciliation_lookback_mins")

    # Input validation for max_seconds, reconciliation_lookback_mins, and timeout_connection_secs
    for bad_secs in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="max_seconds"):
            nt.paper(strat, timeframe="1m", symbol="BTC", max_seconds=cast("Any", bad_secs))
    for bad_lb in (-1, True):
        with pytest.raises(ValueError, match="reconciliation_lookback_mins"):
            nt.live(
                strat,
                timeframe="1m",
                symbol="BTC",
                confirm_live=True,
                reconciliation_lookback_mins=cast("Any", bad_lb),
            )
    for bad_to in (0, -5, True):
        with pytest.raises(ValueError, match="timeout_connection_secs"):
            nt.paper(
                strat, timeframe="1m", symbol="BTC", timeout_connection_secs=cast("Any", bad_to)
            )

    # Verify Clock.set_time_alert_ns triggers stop_callback cleanly on _LiveAuxBridgeActor
    class _ClockBridge(_LiveAuxBridgeStrategy):
        @property
        def cache(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(instrument=lambda _iid: object())

        @property
        def clock(self) -> Any:  # type: ignore[override]
            return _FakeClock()

        def subscribe_funding_rates(self, *_a: Any, **_kw: Any) -> None:
            return None

    cb = _ClockBridge(DataActorConfig())
    cb.configure(
        compiled_strategy=SimpleNamespace(),
        symbol_by_inst_id={InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID"): "BTC"},
        hl_adapter=Hyperliquid(hip3=False),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="clock_stop",
        trader_id="CLK-1",
        timeframe="1m",
        traded_symbols=("BTC",),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(funding_rates=True),
        max_seconds=2.5,
        stop_callback=lambda: stopped.__setitem__("called", True),
    )
    cb.on_start()
    assert len(alerts) == 1
    assert alerts[0][0] == "naughty-max-seconds-CLK-1"
    assert alerts[0][1] == 1_780_000_000_000_000_000 + 2_500_000_000
    alerts[0][2](None)
    assert stopped["called"] is True


def test_bridge_premium_preservation_dex_filtering_dispatch_order_and_timer_cleanup() -> None:
    btc_iid = InstrumentId.from_str("BTC-USD-PERP.HYPERLIQUID")
    xyz_iid = InstrumentId.from_str("xyz:XYZ100-USD-PERP.HYPERLIQUID")
    order_log: list[str] = []
    canceled_timers: list[str] = []
    stop_calls = 0

    class _OrderClock:
        def timestamp_ns(self) -> int:
            return 1_780_000_000_000_000_000

        def set_time_alert_ns(self, *, name: str, alert_time_ns: int, callback: Any) -> None:
            del name, alert_time_ns, callback

        def cancel_timer(self, name: str) -> None:
            canceled_timers.append(name)

    class _DispatchSpyBridge(_LiveAuxBridgeStrategy):
        def is_running(self) -> bool:
            return True

        @property
        def cache(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(instrument=lambda _iid: object())

        @property
        def clock(self) -> Any:  # type: ignore[override]
            return _OrderClock()

        def subscribe_funding_rates(self, *_a: Any, **_kw: Any) -> None:
            return None

        def publish_data(self, data_type: Any, data: Any) -> None:
            del data_type, data
            order_log.append("publish_data")

    def _spy_set_aux(
        symbol: str,
        values: Mapping[str, float],
        *,
        timeframe: str | None = None,
        ts_event: int | None = None,
    ) -> None:
        del symbol, values, timeframe, ts_event
        order_log.append("naughty_set_aux")

    def _on_stop() -> None:
        nonlocal stop_calls
        stop_calls += 1

    bridge = _DispatchSpyBridge(DataActorConfig())

    # configure() rejects non-positive / non-finite / bool max_seconds directly
    for bad in (0.0, -2.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="max_seconds"):
            bridge.configure(
                compiled_strategy=SimpleNamespace(naughty_set_aux=_spy_set_aux),
                symbol_by_inst_id={btc_iid: "BTC"},
                hl_adapter=Hyperliquid(hip3=False),
                tradfi_adapters=(),
                event_logger=_JsonlEventLogger(None),
                mode="paper",
                strategy_name="bad_max_secs",
                trader_id="ORD-1",
                timeframe="1m",
                traded_symbols=("BTC",),
                reference_symbols=(),
                max_seconds=cast("Any", bad),
                stop_callback=_on_stop,
            )

    bridge.configure(
        compiled_strategy=SimpleNamespace(naughty_set_aux=_spy_set_aux),
        symbol_by_inst_id={btc_iid: "BTC", xyz_iid: "xyz:XYZ100"},
        hl_adapter=Hyperliquid(hip3=True),
        tradfi_adapters=(),
        event_logger=_JsonlEventLogger(None),
        mode="paper",
        strategy_name="aux_order",
        trader_id="ORD-1",
        timeframe="1m",
        traded_symbols=("BTC", "xyz:XYZ100"),
        reference_symbols=(),
        subscription_plan=LiveSubscriptionPlan(funding_rates=True),
        max_seconds=5.0,
        stop_callback=_on_stop,
    )
    bridge.on_start()

    # 1. Authoritative exchange premium (0.0025) must NOT be clobbered by unrelated OI/quote ticks
    ws_all = HyperliquidAllDexsAssetCtxs.from_json(
        {
            "entries": [
                {
                    "dex": "",
                    "instrument_id": "BTC-USD-PERP.HYPERLIQUID",
                    "mark_price": "60120.0",
                    "oracle_price": "60000.0",
                    "prev_day_price": "59000.0",
                    "funding_rate": "0.00015",
                    "open_interest": "1000.0",
                    "premium": "0.0025",
                    "day_ntl_volume": "1000000",
                    "day_base_volume": "16",
                },
                {
                    "dex": "xyz",
                    "instrument_id": "xyz:XYZ100-USD-PERP.HYPERLIQUID",
                    "mark_price": "20100.0",
                    "oracle_price": "20000.0",
                    "prev_day_price": "19900.0",
                    "funding_rate": "0.0001",
                    "open_interest": "500.0",
                    "premium": "0.005",
                    "day_ntl_volume": "500000",
                    "day_base_volume": "25",
                },
                # Mismatched DEX ("xyz" claiming non-prefixed BTC) must be ignored!
                {
                    "dex": "xyz",
                    "instrument_id": "BTC-USD-PERP.HYPERLIQUID",
                    "mark_price": "1.0",
                    "oracle_price": "1.0",
                    "prev_day_price": "1.0",
                    "funding_rate": "0.99",
                    "open_interest": "999999.0",
                    "premium": "0.99",
                    "day_ntl_volume": "1",
                    "day_base_volume": "1",
                },
            ],
            "ts_event": 1_780_000_000_000_000_000,
            "ts_init": 1_780_000_000_000_000_000,
        }
    )
    bridge.on_data(CustomData(DataType(HyperliquidAllDexsAssetCtxs.__name__), ws_all))
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0025)
    assert bridge.last_aux["BTC"]["oi"] == pytest.approx(1000.0)
    assert bridge.last_aux["xyz:XYZ100"]["oi"] == pytest.approx(500.0)

    # Dispatch ordering: compiled.naughty_set_aux runs BEFORE MessageBus publish_data
    assert order_log[:2] == ["naughty_set_aux", "publish_data"]

    # Subsequent unrelated OI update (via CustomData) must preserve authoritative premium=0.0025
    ws_oi = HyperliquidOpenInterest(
        btc_iid,
        Decimal("2222.5"),
        1_780_000_001_000_000_000,
        1_780_000_001_000_000_000,
    )
    bridge.on_data(CustomData(DataType(HyperliquidOpenInterest.__name__), ws_oi))
    assert bridge.last_aux["BTC"]["oi"] == pytest.approx(2222.5)
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx(0.0025)

    # Updating mark_px explicitly DOES recompute synthesized premium from mark & oracle
    bridge._emit_aux("BTC", {"mark_px": 60300.0}, ts_event=1_780_000_002_000_000_000)
    assert bridge.last_aux["BTC"]["premium"] == pytest.approx((60300.0 - 60000.0) / 60000.0)

    # shutdown() cancels the max_seconds timer, and a late alert firing afterwards is a no-op
    bridge.shutdown(reason="normal")
    assert canceled_timers == ["naughty-max-seconds-ORD-1"]
    bridge._on_max_seconds_alert(None)
    assert stop_calls == 0
