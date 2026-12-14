"""Converting between geolocated rasters and vector features."""

from __future__ import annotations

import numpy as np
import pytest

from odc.geo.geobox import GeoBox
from tests.conftest import build_dataarray


def _flags(values, dtype):
    pixels = np.asarray(values, dtype=dtype)
    side = pixels.shape[0] * 10
    grid = GeoBox.from_bbox((0, 0, side, side), crs="EPSG:32633", resolution=10)
    return build_dataarray(pixels, grid, dims=("y", "x"))


def test_vectorize_joins_regions_touching_at_a_corner_into_valid_geometry() -> None:
    diagonal = _flags([[1, 0], [0, 1]], "uint8")

    regions = diagonal.gs.vectorize(connectivity=8)

    assert regions.geometry.is_valid.all()
    ones = regions[regions["value"] == 1]
    assert ones.geometry.area.sum() == 200


def test_vectorize_takes_the_integer_dtypes_a_model_emits() -> None:
    regions = _flags([[1, 0], [0, 1]], "int64").gs.vectorize()

    assert sorted(regions["value"].tolist()) == [0, 0, 1, 1]


def test_connected_class_regions_round_trip_on_the_original_grid() -> None:
    labels = _flags([[1, 1, 255], [0, 0, 1], [0, 0, 0]], "uint8")
    labels = labels.gs.write_nodata(255).gs.write_flags({0: "water", 1: "trees"})

    regions = labels.gs.vectorize(value_name="class_id")
    restored = regions.gs.rasterize(labels.gs.geobox, columns=["class_id"], nodata=255)

    assert sorted(regions.class_name) == ["trees", "trees", "water"]
    assert regions.gs.crs == labels.gs.crs
    assert regions.geometry.is_valid.all()
    assert restored.gs.geobox == labels.gs.geobox
    assert restored.class_id.gs.nodata == 255
    np.testing.assert_array_equal(restored.class_id.values, labels.values, strict=True)


def test_selected_observation_round_trips_through_regions_with_its_timestamp():
    instant = np.datetime64("2025-01-01T12:34:56.123456789")
    labels = _flags([[1, 1], [2, 255]], "uint8").gs.write_nodata(255)
    observation = labels.expand_dims(time=[instant]).isel(time=0)

    regions = observation.gs.vectorize(value_name="class_id")
    cube = regions.gs.rasterize(labels.gs.geobox, columns=["class_id"], time="datetime")

    assert cube.class_id.dims == ("time", "y", "x")
    np.testing.assert_array_equal(cube.time.values, [instant])
    np.testing.assert_equal(cube.class_id.values, [[[1, 1], [2, np.nan]]])

    restored = cube.class_id.isel(time=0).gs.vectorize()
    assert sorted(restored.value) == [1, 2]
    assert restored.geometry.area.sum() == 300


@pytest.mark.parametrize(
    "dtype, first, nodata",
    [("uint32", 1, 2**32 - 1), ("int64", 2**54, -1), ("float32", 2_000_000, np.nan)],
)
def test_vectorize_preserves_distinct_codes_and_excludes_nodata(dtype, first, nodata):
    labels = _flags([[first, first + 1], [first, nodata]], dtype).gs.write_nodata(
        nodata
    )

    regions = labels.gs.vectorize()

    assert regions.value.dtype == labels.dtype
    assert sorted(regions.value) == [first, first + 1]


def test_vectorize_excludes_missing_and_out_of_range_codes_without_scaling_ids():
    class_id = 2**24 + 1
    flags = _flags([[0, class_id], [3, class_id + 1]], "int32").assign_attrs(
        missing_value=[0, 3], valid_max=class_id, scale_factor=0.5
    )

    regions = flags.gs.vectorize()

    assert list(regions.value) == [class_id]
    np.testing.assert_array_equal(regions.total_bounds, [10, 10, 20, 20])


def test_vectorize_reads_a_named_mask_in_grid_order():
    flags = _flags([[1, 1], [1, 1]], "uint8")
    left = flags.copy(data=np.array([[True, False], [True, False]]))

    regions = flags.gs.vectorize(mask=left.T.chunk())

    np.testing.assert_array_equal(regions.total_bounds, [0, 0, 10, 20])

    with pytest.raises(ValueError, match="exact flags grid"):
        flags.gs.vectorize(mask=left.assign_coords(x=flags.x + 10))


def test_vectorize_rejects_an_irregular_mask_with_the_same_inferred_grid():
    flags = _flags(np.ones((3, 3)), "uint8")
    mask = (flags == 1).assign_coords(x=[5, 15, 85])

    with pytest.raises(ValueError, match="regular grid"):
        flags.gs.vectorize(mask=mask)


def test_vectorize_requires_one_spatial_plane(raster) -> None:
    flags = raster.red.expand_dims(time=["2025-01-01"])
    with pytest.raises(ValueError, match="two-dimensional"):
        flags.gs.vectorize()


def test_vectorize_cannot_assign_scanline_times_to_regions():
    flags = _flags([[1, 2], [1, 2]], "uint8")
    times = np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[ns]")
    flags = flags.assign_coords(time=("y", times))

    with pytest.raises(ValueError, match="single time"):
        flags.gs.vectorize()
