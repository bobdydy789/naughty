import pickle
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

import naughty as nt
from naughty.expr import InvalidExprError
from naughty.runner.venues import PRESET_VENUES, AssetClass, Fees, VenueSpec


def _spec(**kwargs: Any) -> VenueSpec:
    return VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, **kwargs)


def test_bar_execution_defaults_preserve_existing_venues() -> None:
    spec = _spec()
    assert spec.bar_adaptive_high_low_ordering is False
    assert spec.bar_execution is True


@pytest.mark.parametrize(
    "field", ["allow_cash_borrowing", "bar_adaptive_high_low_ordering", "bar_execution"]
)
@pytest.mark.parametrize("bad", [0, 1, "yes", None])
def test_venue_spec_bool_fields_require_bool(field: str, bad: object) -> None:
    with pytest.raises(InvalidExprError, match=field):
        _spec(**{field: bad})


def test_bar_execution_fields_round_trip_through_pickle() -> None:
    spec = _spec(bar_adaptive_high_low_ordering=True, bar_execution=False)
    restored = pickle.loads(pickle.dumps(spec))
    assert restored == spec


def _make_ohlcv_df(rows: list[tuple[float, float, float, float]]) -> pl.DataFrame:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(len(rows))],
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [100.0] * len(rows),
        }
    )


def test_session_plumbs_bar_execution_and_adaptive_ordering() -> None:
    """Verify VenueSpec bar execution flags reach BacktestEngine.add_venue."""
    base_venue = replace(PRESET_VENUES["BINANCE_PERP"], fees=Fees(maker=0.0, taker=0.0))

    # Bar 0 enters long at close=100 with SL=95 and TP=105.
    # Bar 1 opens at 96 (closer to low=94 than high=106):
    #   adaptive=False -> O->H->L->C hits TP (105) first (positive return)
    #   adaptive=True  -> O->L->H->C hits SL (95) first (negative return)
    bars = _make_ohlcv_df(
        [
            (100.0, 100.0, 100.0, 100.0),
            (96.0, 106.0, 94.0, 101.0),
            (101.0, 101.0, 101.0, 101.0),
        ]
    )
    strat = (
        nt.Strategy("bar_exec_probe")
        .long(enter=nt.close == 100.0)
        .size(qty=10.0)
        .stop_loss(offset=5.0)
        .take_profit(offset=5.0)
    )

    res_default = nt.run(strat, data=bars, timeframe="1h", venue=base_venue)
    res_adaptive = nt.run(
        strat,
        data=bars,
        timeframe="1h",
        venue=replace(base_venue, bar_adaptive_high_low_ordering=True),
    )
    res_no_bar_exec = nt.run(
        strat,
        data=bars,
        timeframe="1h",
        venue=replace(base_venue, bar_execution=False),
    )

    assert res_default.trades().height == 1
    assert res_adaptive.trades().height == 1
    assert float(res_default.metrics["total_return"]) > 0.0
    assert float(res_adaptive.metrics["total_return"]) < 0.0
    assert res_no_bar_exec.trades().height == 0
