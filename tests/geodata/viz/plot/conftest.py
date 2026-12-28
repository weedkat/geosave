"""Static figures render headless, and dated captions name a fixed place."""

import holoviews as hv
import matplotlib
import pytest

from geosave.geodata.region.geocode import Address
from geosave.geodata.region.region import GeoRegion

matplotlib.use("agg")
hv.extension("matplotlib")


@pytest.fixture(autouse=True)
def matplotlib_backend():
    """Make matplotlib current again: an explorer test run earlier leaves bokeh."""
    hv.Store.set_current_backend("matplotlib")


@pytest.fixture(autouse=True)
def resolved_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        GeoRegion, "reverse_geocode", lambda _: Address("Test City", city="Test City")
    )
