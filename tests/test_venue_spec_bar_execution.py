import pickle

import pytest

from naughty.expr import InvalidExprError
from naughty.runner.venues import AssetClass, VenueSpec


def _spec(**kwargs) -> VenueSpec:
    return VenueSpec(name="X", asset_class=AssetClass.CRYPTO_PERP, **kwargs)


def test_bar_execution_defaults_preserve_existing_venues() -> None:
    spec = _spec()
    assert spec.bar_adaptive_high_low_ordering is False
    assert spec.bar_execution is True


@pytest.mark.parametrize("field", ["bar_adaptive_high_low_ordering", "bar_execution"])
@pytest.mark.parametrize("bad", [0, 1, "yes", None])
def test_bar_execution_fields_require_bool(field: str, bad: object) -> None:
    with pytest.raises(InvalidExprError, match=field):
        _spec(**{field: bad})


def test_bar_execution_fields_round_trip_through_pickle() -> None:
    spec = _spec(bar_adaptive_high_low_ordering=True, bar_execution=False)
    restored = pickle.loads(pickle.dumps(spec))
    assert restored == spec
