"""Calendar boundaries shared by the map, source list and analysis."""

import numpy as np
import pandas as pd

from geosave.geodata.viz.explore.layers.group import RasterGroup
from geosave.geodata.viz.explore.layers.observations import plan_observations
from tests.conftest import build_dataset
from tests.geodata.viz.conftest import create_grid


def test_weeks_cross_new_year_and_keep_empty_intervals(fields):
    sources = pd.DataFrame(
        {
            "id": ["Sunday", "Monday", "New year", "Later"],
            "datetime": [
                "2024-12-29T23:59:59Z",
                "2024-12-30T00:00:00Z",
                "2025-01-01T00:00:00Z",
                "2025-01-13T00:00:00Z",
            ],
        }
    )
    tiles = {}
    for row, density in enumerate([10.0, 20.0, 30.0, 40.0]):
        tiles[row] = build_dataset(
            {"agbd": (("y", "x"), np.full((2, 2), density))}, create_grid(2)
        )
        tiles[row].agbd.attrs["units"] = "Mg/ha"

    group = RasterGroup(
        "Biomass",
        catalog="Items",
        by=None,
        observations=plan_observations(sources, None),
        sources=sources,
        open_tiles=lambda shrink: tiles,
        excluded=[],
    )
    group.clip_to(fields.iloc[[0]], name="Field")
    group.param.update(freq="W-MON", method="mean")
    group.show_source(2)
    assert group.time == np.datetime64("2024-12-30")
    assert group.date_labels[1] == "Week of 30 Dec 2024"
    weekly = group.biomass_series()
    assert weekly.sources.tolist() == ["Sunday", "Monday, New year", "", "Later"]
    np.testing.assert_allclose(weekly["mean"], [10, 25, np.nan, 40])

    group.freq = "YS"
    assert group.date_labels == ["2024", "2025"]
    yearly = group.biomass_series()
    assert yearly.sources.tolist() == ["Sunday, Monday", "New year, Later"]
    np.testing.assert_allclose(yearly["mean"], [15, 35])
