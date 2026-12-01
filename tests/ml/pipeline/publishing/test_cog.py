from datetime import datetime

import numpy as np
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

from geosave.geodata.io.openers import open_raster
from geosave.geodata.utils.datetime import DateRange
from geosave.ml.pipeline.prediction.base import stack_samples
from geosave.ml.pipeline.publishing.cog import CogPublisher

GRID = GeoBox.from_bbox(
    (500_000.0, 9_000_000.0, 500_060.0, 9_000_060.0), crs="EPSG:32749", shape=(6, 6)
)
MONTHS: list[DateRange | None] = [
    (datetime(2024, 1, 1), datetime(2024, 1, 31)),
    (datetime(2024, 2, 1), datetime(2024, 2, 29)),
]


def build_classes(value: int) -> xr.Dataset:
    """One sample's int32 class map on GRID, nodata -1 in its first row."""
    coords = dict(xr_coords(GRID, always_yx=True))
    pixels = np.full(GRID.shape, value, dtype="int32")
    pixels[0] = -1
    classes = xr.DataArray(pixels, dims=("y", "x"), coords=coords).gs.write_nodata(-1)
    return classes.to_dataset(name="class_id")


def test_each_sample_is_one_cog_that_reads_back(tmp_path):
    prediction = stack_samples([build_classes(1), build_classes(2)], MONTHS)

    written = CogPublisher()(prediction, tmp_path)

    assert [path.name for path in written] == [
        "class_id_20240101.tif",
        "class_id_20240201.tif",
    ]
    cog = open_raster(written[1]).compute()
    np.testing.assert_array_equal(
        cog.class_id.values, prediction.class_id.isel(time=1).values
    )
    assert cog.class_id.gs.nodata == -1
    assert cog.gs.geobox == GRID


def test_a_timeless_prediction_is_one_cog_per_variable(tmp_path):
    written = CogPublisher()(build_classes(1), tmp_path)

    assert [path.name for path in written] == ["class_id.tif"]


def test_an_existing_file_is_not_overwritten(tmp_path):
    CogPublisher()(build_classes(1), tmp_path)

    with pytest.raises(FileExistsError):
        CogPublisher()(build_classes(2), tmp_path)
