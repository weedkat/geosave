"""Place feature properties on a grid by observation."""

import geopandas as gpd
import numpy as np
import pandas as pd
from odc.geo.geobox import GeoBox


def test_rasterize_keeps_properties_of_the_same_feature_together():
    grid = GeoBox.from_bbox((0, 0, 20, 20), crs="EPSG:3857", resolution=10)
    shots = gpd.GeoDataFrame(
        {"agbd": [10.0, 30.0, 0.0], "agbd_se": [1.0, np.nan, 2.0]},
        geometry=gpd.points_from_xy([2, 7, 14], [18, 14, 7]),
        crs=3857,
    )

    estimates = shots.gs.rasterize(grid, columns=["agbd", "agbd_se"])

    assert estimates.gs.geobox == grid
    np.testing.assert_equal(estimates.agbd.values, [[30, np.nan], [np.nan, 0]])
    np.testing.assert_equal(estimates.agbd_se.values, [[np.nan, np.nan], [np.nan, 2]])


def test_rasterize_keeps_observation_times_for_pixel_statistics():
    grid = GeoBox.from_bbox((0, 0, 20, 20), crs="EPSG:3857", resolution=10)
    shots = gpd.GeoDataFrame(
        {
            "datetime": [
                "2025-01-02",
                "2025-01-01",
                "2025-01-01T07:00:00+07:00",
                "2025-01-01",
                "2025-01-02",
                "2025-01-02",
            ],
            "agbd": [30.0, 50.0, 10.0, 0.0, np.nan, 90.0],
        },
        geometry=gpd.points_from_xy([2, 4, 7, 14, 6, 25], [18, 16, 14, 7, 5, 8]),
        index=pd.Index([1, 1, 0, 2, 3, 4]),
        crs=3857,
    ).to_crs(4326)

    cube = shots.gs.rasterize(grid, columns=["agbd"], time="datetime")

    assert cube.gs.geobox == grid
    assert cube.indexes["time"].equals(pd.to_datetime(["2025-01-01", "2025-01-02"]))
    assert np.isnan(cube.agbd.gs.nodata)
    # The two January 1 shots in the upper left pixel share one instant.
    assert cube.agbd.sel(time="2025-01-01").values[0, 0] == 10
    np.testing.assert_equal(cube.agbd.mean("time").values, [[20, np.nan], [np.nan, 0]])
    np.testing.assert_array_equal(cube.agbd.count("time").values, [[2, 0], [0, 1]])
