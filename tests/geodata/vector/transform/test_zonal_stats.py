"""Summarise raster values within polygons."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from odc.geo.geobox import GeoBox
from shapely.geometry import box

from tests.conftest import build_dataset


def test_zonal_stats_totals_a_density_on_a_geographic_grid():
    grid = GeoBox.from_bbox((107.60, -6.89, 107.63, -6.86), crs=4326, resolution=0.001)
    biomass = build_dataset({"agb": (("y", "x"), np.full(grid.shape, 100.0))}, grid)
    field = gpd.GeoDataFrame(
        geometry=[box(107.605, -6.885, 107.6155, -6.8705)], crs=4326
    )

    stats = field.gs.zonal_stats(biomass, per_area="ha")

    unnamed = field.gs.zonal_stats(biomass.agb.rename(None), per_area="ha")
    pd.testing.assert_frame_equal(
        unnamed, stats.rename(columns=lambda name: name.removeprefix("agb_"))
    )

    hectares = field.to_crs(field.estimate_utm_crs()).area.iloc[0] / 1e4
    assert stats.loc[0, "agb_count"] == pytest.approx(hectares, rel=0.01)
    assert stats.loc[0, "agb_sum"] == pytest.approx(100 * hectares, rel=0.01)
    assert stats.loc[0, "agb_mean"] == pytest.approx(100.0)


def test_zonal_stats_joins_totals_and_density_quantiles_to_each_field():
    grid = GeoBox.from_bbox((0, 0, 200, 200), crs=32748, resolution=100)
    biomass = build_dataset({"agb": (("y", "x"), [[10.0, 20.0], [10.0, 20.0]])}, grid)
    densities = biomass.assign(carbon=biomass.agb / 2)
    fields = gpd.GeoDataFrame(
        geometry=[box(0, 0, 100, 200), box(100, 0, 200, 200)],
        index=pd.Index([7, 2], name="field"),
        crs=32748,
    )

    stats = fields.gs.zonal_stats(densities, ["sum", "quantile(q=0.9)"], per_area="ha")
    stacked = fields.gs.zonal_stats(
        densities.to_dataarray("band"), ["sum", "quantile(q=0.9)"], per_area="ha"
    )
    pd.testing.assert_frame_equal(stacked, stats)
    summary = fields.join(stats)

    assert summary["agb_sum"].tolist() == [20.0, 40.0]
    assert summary["carbon_sum"].tolist() == [10.0, 20.0]
    assert summary["agb_quantile_90"].tolist() == [10.0, 20.0]
    assert summary["carbon_quantile_90"].tolist() == [5.0, 10.0]


def test_zonal_stats_tracks_valid_pixel_coverage_and_mean_by_date():
    grid = GeoBox.from_bbox((0, 0, 2, 2), crs=32748, resolution=1)
    times = pd.to_datetime(["2020-01-01", "2021-01-01"])
    pixels = [[[-9999, 2], [6, 2]], [[3, 9], [3, 9]]]
    biomass = build_dataset(
        {"agb": (("time", "y", "x"), pixels)}, grid, time=times, nodata=-9999
    )
    biomass["sensor"] = ("time", ["A", "B"])
    # The field covers the left column and half of the right column.
    field = gpd.GeoDataFrame(geometry=[box(0, 0, 1.5, 2)], crs=32748)

    stats = field.gs.zonal_stats(biomass, ["mean", "count"])

    pd.testing.assert_frame_equal(
        stats, field.gs.zonal_stats(biomass.agb, ["mean", "count"])
    )
    assert stats.loc[0].index.equals(times)
    assert stats.loc[0, "agb_count"].tolist() == [2.0, 3.0]
    assert stats.loc[0, "agb_mean"].tolist() == [4.0, 5.0]
