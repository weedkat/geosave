import dask.array as da
import numpy as np
import xarray as xr

import geosave as gs
from tests.geodata.conftest import geobox


def test_wrapped_classes_keep_their_grid_values_and_legend():
    grid = geobox(shape=(4, 6))
    class_ids = np.arange(24, dtype="uint8").reshape(4, 6)

    predicted = gs.wrap_raster(
        values=class_ids,
        grid=grid,
        name="class_id",
        nodata=255,
        class_map={0: "water", 1: "trees"},
        color_map={0: "#0000FF", 1: "#00FF00"},
    )

    assert predicted.name == "class_id"
    assert predicted.gs.geobox == grid
    assert predicted.gs.nodata == 255
    assert predicted.gs.class_map == {0: "water", 1: "trees"}
    assert predicted.gs.color_map == {0: "#0000FF", 1: "#00FF00"}
    np.testing.assert_array_equal(predicted, class_ids)


def test_wrap_stacks_a_leading_axis_on_band_and_stays_lazy():
    grid = geobox(shape=(4, 6))
    logits = da.zeros((3, 4, 6), dtype="float32")

    wrapped = gs.wrap_raster(logits, grid)

    assert wrapped.dims == ("band", *grid.dimensions)
    assert isinstance(wrapped.data, da.Array)


def test_wrap_gives_one_time_label_a_time_dimension():
    grid = geobox(shape=(4, 6))
    instant = xr.DataArray(np.datetime64("2019-07-01T10:23:29"))

    wrapped = gs.wrap_raster(np.zeros((4, 6)), grid, time=instant)

    assert wrapped.dims == ("time", *grid.dimensions)
    assert wrapped.time.values[0] == np.datetime64("2019-07-01T10:23:29")
