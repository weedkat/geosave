"""GeoTensor conversion, batch selection and metadata."""

import numpy as np
import pandas as pd
import pytest

import geosave as gs
from tests.conftest import build_dataarray
from tests.geodata.conftest import geobox
from tests.geodata.raster.conftest import optical


def test_to_tensor_keeps_the_pixels_grid_and_dates(torch):
    band = optical().B04

    for raster in (
        optical().to_dataarray("band"),
        band.chunk(),
        # Rows from south to north are a reversed view.
        band.isel(y=slice(None, None, -1)),
    ):
        image = raster.gs.to_tensor()

        assert isinstance(image, gs.GeoTensor)
        assert image.tensor.dtype == torch.uint16
        np.testing.assert_array_equal(image.tensor, raster.transpose("time", ...))
        assert image.geobox == raster.gs.geobox
        assert image.time.dtype == torch.int64
        assert image.time.tolist() == [date.value for date in raster.indexes["time"]]


def test_a_tensor_never_shares_memory_with_its_raster(torch):
    raster = optical().B04.astype("float32")
    image = raster.gs.to_tensor()
    image.tensor.zero_()
    assert (raster == 4).all()


def test_axes_are_time_band_y_x_with_bands_in_the_callers_order(torch):
    source = optical(shape=(4, 5))[["B08", "B04"]].to_dataarray("band")

    image = source.transpose("x", "band", "y", "time").gs.to_tensor()

    assert image.tensor.shape == (2, 2, 4, 5)
    assert image.tensor[0, :, 0, 0].tolist() == [8, 4]
    assert image.geobox == source.gs.geobox


def test_crop_translates_each_grid_and_preserves_the_batch(torch):
    from tests.geodata.raster.scene import GRID, build_scene

    grids = (GRID, GRID.rotate(20))
    scenes = [build_scene(grid).to_dataarray("band") for grid in grids]
    batch = torch.stack([scene.gs.to_tensor() for scene in scenes])
    cropped = batch.crop(top=1, left=3, height=4, width=5)

    assert cropped.batch_size == batch.batch_size
    assert cropped.transform.dtype == torch.float64
    torch.testing.assert_close(cropped.time, batch.time)
    torch.testing.assert_close(cropped.tensor, batch.tensor[..., 1:5, 3:8])
    for item, grid in zip(cropped, grids, strict=True):
        assert item.geobox == grid[1:5, 3:8]


def test_crop_rejects_windows_outside_the_image(torch):
    image = optical().B04.gs.to_tensor()
    with pytest.raises(ValueError, match="window"):
        image.crop(top=-1, left=0, height=1, width=1)
    with pytest.raises(ValueError, match="window"):
        image.crop(top=0, left=1, height=1, width=image.tensor.shape[-1])


def test_a_dated_band_keeps_a_scalar_date_or_a_timeline(torch):
    band = optical().B04
    for selection in (0, [0]):
        raster = band.isel(time=selection)
        image = raster.gs.to_tensor()
        assert image.tensor.shape == raster.shape
        assert image.time.shape == raster.time.shape
        assert image.time.item() == pd.Timestamp("2024-01-01").value


def test_an_undated_rotated_grid_puts_values_back_on_the_map(torch):
    grid = geobox(shape=(4, 5)).rotate(20)
    raster = build_dataarray(
        np.arange(20, dtype="uint16").reshape(4, 5), grid, dims=("y", "x")
    )
    image = raster.gs.to_tensor()

    assert image.time is None
    for feature in ("year", "day_of_year", "week", "hour"):
        with pytest.raises(ValueError, match="acquisition dates"):
            getattr(image, feature)

    mapped = gs.wrap_raster(image.tensor, image.geobox)
    assert mapped.gs.geobox == grid
    np.testing.assert_array_equal(mapped, raster)


def test_batch_cast_preserves_transform_and_nanosecond_dates(torch):
    dates = np.array(
        ["2024-01-01T00:00:00.123456789", "2024-02-01"], dtype="datetime64[ns]"
    )
    image = optical().B04.assign_coords(time=dates).gs.to_tensor()
    batch = torch.stack([image, image])
    cast = batch.half()
    assert cast.tensor.dtype == torch.float16
    torch.testing.assert_close(cast.transform, batch.transform, rtol=0, atol=0)
    assert cast[0].time.tolist() == dates.astype("int64").tolist()


def test_scalar_dates_stack_in_nanoseconds(torch):
    dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[s]")
    band = optical().B04.assign_coords(time=dates)
    images = torch.stack([band.isel(time=i).gs.to_tensor() for i in range(2)])
    assert images.time.tolist() == [pd.Timestamp(date).value for date in dates]


def test_reordering_keeps_grids_and_dates_with_pixels(torch):
    from tensordict import TensorDict

    first = optical().B04
    second = optical().B08.assign_coords(time=first.time + np.timedelta64(10, "D"))
    second = second.assign_coords(x=second.x * 2, y=second.y * 2).odc.assign_crs(
        "EPSG:32632"
    )
    images = torch.stack([first.gs.to_tensor(), second.gs.to_tensor()])
    batch = TensorDict(optical=images, batch_size=[2])

    reordered = batch[torch.tensor([1, 0])]["optical"]
    with pytest.raises(ValueError, match="one batch item"):
        _ = reordered.geobox

    for image, source in zip(reordered, (second, first), strict=True):
        assert image.geobox == source.gs.geobox
        assert image.time.tolist() == [date.value for date in source.indexes["time"]]
        np.testing.assert_array_equal(image.tensor, source)


def test_context_follows_each_grid_and_frame_after_reordering(torch):
    dates = np.array(["2024-12-31T23:00", "2025-01-01T01:00"], dtype="datetime64[ns]")
    first = optical().B04.assign_coords(time=dates)
    second = first.assign_coords(time=dates - np.timedelta64(7, "D")).odc.assign_crs(
        "EPSG:32632"
    )
    batch = torch.stack([first.gs.to_tensor(), second.gs.to_tensor()])
    images = batch[torch.tensor([1, 0])]

    torch.testing.assert_close(images.year, torch.tensor([[2024, 2024], [2024, 2025]]))
    torch.testing.assert_close(images.day_of_year, torch.tensor([[359, 360], [366, 1]]))
    torch.testing.assert_close(images.week, torch.tensor([[52, 52], [1, 1]]))
    torch.testing.assert_close(images.hour, torch.tensor([[23, 1], [23, 1]]))

    for i, raster in enumerate((second, first)):
        centre = raster.gs.geobox.extent.centroid.to_crs("EPSG:4326")
        longitude, latitude = centre.coords[0]
        expected = torch.tensor([latitude, longitude], dtype=torch.float32)
        torch.testing.assert_close(images.centroid[i], expected)
        torch.testing.assert_close(images[i].centroid, expected)


def test_scalar_date_context_has_one_frame(torch):
    image = optical().B04.isel(time=0).gs.to_tensor()
    torch.testing.assert_close(image.day_of_year, torch.tensor([1]))
    batch = torch.stack([image, image])
    torch.testing.assert_close(batch.day_of_year, torch.tensor([[1], [1]]))
