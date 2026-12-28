"""Grid, footprint and dates, read the same way on a scene and on one band."""

from datetime import datetime as dt

import dask.array as da
import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

from geosave.errors import RasterValidationError
from geosave.utils.timespan import Timespan
from tests.geodata.conftest import _refuse, assign_cells, build_raster


def test_the_grid_follows_an_xarray_selection(raster: xr.Dataset) -> None:
    selected = raster.isel(x=slice(0, 1))

    assert selected.gs.spatial_vars == ("red", "nir")
    assert selected.gs.geobox == raster.gs.geobox[:, :1]


@pytest.mark.parametrize(
    "dims", [("y", "x"), ("latitude", "longitude"), ("lat", "lon")]
)
def test_spatial_dims_and_grid_are_read_without_computing_pixels(dims):
    grid = GeoBox((2, 3), Affine(1, 0, 10, 0, -1, 20), "EPSG:4326")
    raster = xr.Dataset(
        {"red": (dims, da.ones(tuple(grid.shape), chunks=(1, 3)))},
        coords=xr_coords(grid, dims=dims),
    )

    with dask.config.set(scheduler=_refuse):
        for value in (raster, raster.red):
            assert value.gs.spatial_dims == dims
            assert value.gs.geobox == grid


def test_pixels_without_coordinates_have_no_grid():
    image = xr.DataArray(da.zeros((3, 4)), dims=("y", "x"), name="image")

    for raster in (image, image.to_dataset()):
        with pytest.raises(RasterValidationError, match="wrap_raster"):
            _ = raster.gs.geobox


def test_a_footprint_requires_a_crs():
    unlocated = xr.Dataset(
        {"red": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    )

    for raster in (unlocated, unlocated.red):
        assert raster.gs.crs is None
        with pytest.raises(ValueError, match="CRS"):
            _ = raster.gs.region

        placed = raster.odc.assign_crs("EPSG:4326")
        assert placed.gs.region.crs == "EPSG:4326"


@pytest.mark.parametrize(
    ("labels", "span"),
    [
        (["2018-12-26"], ("2018-12-26T00:00:00", "2018-12-26T00:00:00")),
        (
            ["2018-12-27", "2018-12-26"],
            ("2018-12-26T00:00:00", "2018-12-27T00:00:00"),
        ),
    ],
    ids=["an instant", "oldest to newest"],
)
def test_instants_span_from_the_oldest_to_the_newest_label(
    labels: list[str], span: tuple[str, str]
) -> None:
    raster = build_raster(times=len(labels)).assign_coords(
        time=np.array(labels, dtype="datetime64[ns]")
    )

    assert raster.gs.timespan == Timespan(*(dt.fromisoformat(edge) for edge in span))


def test_a_timeless_raster_has_no_timespan() -> None:
    scene = build_raster(times=2)

    assert build_raster().gs.timespan is None
    assert scene.isel(time=slice(0, 0)).gs.timespan is None


DAYS = [("2025-05-31", "2025-06-01"), ("2025-06-01", "2025-06-02")]


def test_bands_and_selections_keep_the_period_of_their_dates():
    raster = assign_cells(build_raster(times=2), DAYS)

    for selected in (raster, raster.red, raster[["red"]]):
        for position in range(2):
            start = pd.Timestamp(raster.start_datetime.values[position])
            end = pd.Timestamp(raster.end_datetime.values[position])
            timespan = selected.isel(time=position).gs.timespan
            assert timespan is not None
            assert tuple(timespan) == (start, end)
