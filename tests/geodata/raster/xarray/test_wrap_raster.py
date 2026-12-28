"""Place values on a grid."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox

import geosave as gs

GRID = GeoBox.from_bbox((10, 40, 16, 44), "EPSG:4326", shape=(4, 6))


@pytest.mark.parametrize(
    ("shape", "time", "leading"),
    [
        ((4, 6), xr.DataArray(np.datetime64("2025-06-01")), ("time",)),
        ((3, 4, 6), None, ("band",)),
        ((2, 4, 6), ["2025-06-01", "2025-07-01"], ("time",)),
    ],
)
def test_wrap_names_every_axis_and_stays_lazy(shape, time, leading):
    values = da.zeros(shape, dtype="float32")

    wrapped = gs.wrap_raster(values, GRID, time=time)
    renamed = gs.wrap_raster(values, GRID, time=time, always_yx=True)

    assert wrapped.dims == (*leading, "latitude", "longitude")
    assert renamed.dims == (*leading, "y", "x")
    assert wrapped.gs.geobox == renamed.gs.geobox == GRID
    assert isinstance(wrapped.data, da.Array)


def test_a_wrapped_prediction_takes_a_legend_and_saves(tmp_path):
    class_ids = np.arange(24, dtype="uint8").reshape(4, 6)
    legend = {0: "water", 1: "trees"}

    predicted = gs.wrap_raster(class_ids, GRID, name="class_id")
    assert predicted.attrs == {}

    predicted = predicted.gs.write_legend(legend, {0: "#0000FF"})
    predicted.gs.nodata = 255
    predicted.to_netcdf(tmp_path / "classes.nc")

    assert predicted.gs.class_map == legend
    np.testing.assert_array_equal(predicted, class_ids)
