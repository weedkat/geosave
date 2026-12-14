from datetime import datetime as dt

import dask.array as da
import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata.raster.dataset import GeoDataset
from geosave.geodata.raster.rules.common import georeferenced
from geosave.geodata.raster.rules.datatree import aligned_grids, same_geobox
from tests.conftest import write_cogs
from tests.geodata.conftest import _refuse, build_raster, flat


def test_raster_accessor_survives_xarray_selection(raster: xr.Dataset) -> None:
    selected = raster.isel(x=slice(0, 1))

    assert isinstance(selected.gs, GeoDataset)
    assert selected.gs.variable_names == ("red", "nir")
    geobox = selected.gs.geobox
    assert geobox is not None
    assert geobox.width == 1


def test_only_a_time_dimension_has_a_timeline() -> None:
    raster = build_raster(times=2)

    assert isinstance(raster.gs.times, pd.DatetimeIndex)
    assert raster.gs.times.strftime("%Y%m%d").tolist() == ["20250601", "20250602"]
    assert raster.red.gs.times.equals(raster.gs.times)
    assert raster.isel(time=0).gs.times is None
    assert raster.rename_dims(time="observation").gs.times is None


def test_numeric_labels_cannot_become_dates_in_1970() -> None:
    raster = build_raster(times=2).assign_coords(time=[0, 1])

    with pytest.raises(TypeError, match="not datetimes"):
        raster.gs.times

    with pytest.raises(TypeError, match="not datetimes"):
        raster.isel(time=0).gs.region

    with pytest.raises(TypeError, match="not datetimes"):
        raster.gs.write_time_bounds("D")

    encoded = build_raster().assign_coords(start_datetime=0, end_datetime=1)
    with pytest.raises(TypeError, match="start_datetime"):
        encoded.gs.timespan


def test_region_requires_exact_microsecond_endpoints() -> None:
    instant = np.datetime64("2025-01-31T11:15:03.123456000", "ns")
    raster = build_raster().assign_coords(time=instant)
    expected = dt(2025, 1, 31, 11, 15, 3, 123456)

    assert raster.gs.region.timespan == (expected, expected)

    precise = raster.assign_coords(time=instant + np.timedelta64(789, "ns"))
    with pytest.raises(ValueError, match="microsecond"):
        precise.gs.region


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

    assert raster.gs.timespan == tuple(dt.fromisoformat(edge) for edge in span)


@pytest.mark.parametrize(
    "dims", [("y", "x"), ("latitude", "longitude"), ("lat", "lon")]
)
def test_spatial_dims_and_grid_are_read_without_computing_pixels(dims):
    from affine import Affine
    from odc.geo.geobox import GeoBox
    from odc.geo.xr import xr_coords

    grid = GeoBox((2, 3), Affine(1, 0, 10, 0, -1, 20), "EPSG:4326")
    raster = xr.Dataset(
        {"red": (dims, da.ones(tuple(grid.shape), chunks=(1, 3)))},
        coords=xr_coords(grid, dims=dims),
    )
    raster.red.encoding["grid_mapping"] = "spatial_ref"
    tree = xr.DataTree.from_dict({"optical": raster})

    with dask.config.set(scheduler=_refuse):
        for value in (raster, raster.red, tree):
            value.gs.validate()

            assert value.gs.spatial_dims == dims
            assert value.gs.geobox == grid


def test_a_band_read_from_disk_uses_native_cf_precision(tmp_path) -> None:
    from geosave.geodata.io.openers import open_raster

    (written,) = flat(
        write_cogs(build_raster(packed=True), tmp_path, format_paths="scene.tif")
    )

    with open_raster(written) as raw:
        decoded = raw.gs.mask_and_scale()
        expected = xr.decode_cf(raw)
        assert decoded.red.dtype == expected.red.dtype
        assert decoded.red.encoding["dtype"] == raw.red.dtype
        xr.testing.assert_allclose(decoded.red, expected.red)


def _dated(labels, *, dims=("time",), as_dataset=False):
    """Lazy raster whose time labels sit on the given dimension."""
    times = np.array(labels, dtype="datetime64[ns]")
    raster = xr.DataArray(
        da.ones((times.size, 2), chunks=(1, 2)),
        dims=(*dims, "x"),
        coords={"time": (dims, times)},
    )
    return raster.to_dataset(name="image") if as_dataset else raster


@pytest.mark.parametrize("as_dataset", [False, True])
def test_monthly_labels_state_month_cells_without_reading_pixels(as_dataset):
    raster = _dated(["2025-01-01", "2025-02-01"], as_dataset=as_dataset)

    dated = raster.gs.write_time_bounds("MS")

    np.testing.assert_array_equal(
        dated.start_datetime.values,
        np.array(["2025-01-01", "2025-02-01"], dtype="datetime64[ns]"),
    )
    np.testing.assert_array_equal(
        dated.end_datetime.values,
        np.array(["2025-02-01", "2025-03-01"], dtype="datetime64[ns]"),
    )
    original = raster.image if as_dataset else raster
    result = dated.image if as_dataset else dated
    assert result.data is original.data
    assert "start_datetime" not in raster.coords


def test_right_labels_state_the_cell_before_them():
    dated = _dated(["2025-01-05", "2025-01-12"]).gs.write_time_bounds(
        "W", label="right"
    )

    np.testing.assert_array_equal(
        dated.start_datetime.values,
        np.array(["2024-12-29", "2025-01-05"], dtype="datetime64[ns]"),
    )
    np.testing.assert_array_equal(dated.end_datetime.values, dated.time.values)


def test_scalar_time_states_scalar_cells():
    dated = _dated(["2025-01-01"]).isel(time=0).gs.write_time_bounds("MS")

    assert dated.start_datetime.ndim == 0
    assert dated.end_datetime.values == np.datetime64("2025-02-01", "ns")


def test_labels_off_the_frequency_are_refused():
    with pytest.raises(ValueError, match="not on a MS edge"):
        _dated(["2025-01-10"]).gs.write_time_bounds("MS")


@pytest.mark.parametrize("as_dataset", [False, True])
def test_timespan_follows_selected_cells_and_empty_time(as_dataset):
    raster = _dated(["2025-01-01", "2025-02-01"], as_dataset=as_dataset)
    dated = raster.gs.write_time_bounds("MS")

    selected = dated.isel(time=1)
    expected = (dt(2025, 2, 1), dt(2025, 3, 1))

    assert selected.gs.timespan == expected
    assert selected.drop_vars("time").gs.timespan == expected
    assert dated.isel(time=slice(0, 0)).gs.timespan is None
    assert raster.isel(time=slice(0, 0)).gs.timespan is None

    shared = raster.assign_coords(
        start_datetime=dt(2025, 1, 1), end_datetime=expected[1]
    )
    assert shared.isel(time=slice(0, 0)).gs.timespan is None


def test_validation_requires_a_grid_and_a_place_only_where_asked():
    image = xr.DataArray(da.zeros((3, 4)), dims=("y", "x"), name="image")
    with pytest.raises(ValueError, match="grid"):
        image.gs.validate()

    gridded = image.assign_coords(y=[2.0, 1.0, 0.0], x=[0.0, 1.0, 2.0, 3.0])
    gridded.gs.validate()
    with pytest.raises(ValueError, match="CRS"):
        gridded.gs.validate(georeferenced)

    gridded.odc.assign_crs("EPSG:4326").gs.validate(georeferenced)


def test_operations_that_locate_pixels_require_a_crs():
    unlocated = xr.Dataset(
        {"red": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    )

    for raster in (unlocated, unlocated.red):
        with pytest.raises(RasterValidationError, match="assign_crs"):
            raster.gs.region

        with pytest.raises(RasterValidationError, match="assign_crs"):
            raster.gs.map_bounds()

        with pytest.raises(RasterValidationError, match="assign_crs"):
            raster.gs.reproject("EPSG:3857")

        placed = raster.odc.assign_crs("EPSG:4326")
        assert placed.gs.map_bounds() == placed.odc.map_bounds()


def test_tree_validation_allows_different_extents_unless_requested():
    source = build_raster()
    tree = xr.DataTree.from_dict(
        {"native": source, "crop": source.isel(x=slice(1, None))}
    )

    # Cropping preserves pixel alignment while changing the extent.
    tree.gs.validate(aligned_grids)

    with pytest.raises(ValueError, match="2 GeoBoxes"):
        tree.gs.validate(same_geobox)


def test_aligned_grids_rejects_a_half_pixel_offset():
    source = build_raster()
    shifted = source.assign_coords(x=source.x + 5)
    tree = xr.DataTree.from_dict({"native": source, "shifted": shifted})

    with pytest.raises(RasterValidationError, match="not aligned"):
        tree.gs.validate(aligned_grids)


def test_cells_follow_a_named_label_coordinate():
    raster = _dated(["2025-01-01", "2025-02-01"]).rename(time="acquired")

    dated = raster.gs.write_time_bounds("MS", dim="acquired")

    assert dated.start_datetime.dims == ("acquired",)


@pytest.fixture
def scene() -> xr.Dataset:
    return build_raster(times=3)


def marked(scene: xr.Dataset) -> xr.Dataset:
    return scene.assign_coords(
        platform=((), "Sentinel-2B", {"stac_property": "platform"}),
        cloud=("time", [0.4, 12.1, 3.0], {"stac_property": "eo:cloud_cover"}),
    )


def test_property_reads_follow_the_marker_when_a_band_takes_the_key(
    scene: xr.Dataset,
) -> None:
    renamed = marked(scene).rename({"red": "eo:cloud_cover"})

    assert renamed.gs.stac_coords == {"platform": "platform", "eo:cloud_cover": "cloud"}
    assert renamed.isel(time=1).gs.read_stac_properties() == {
        "platform": "Sentinel-2B",
        "eo:cloud_cover": 12.1,
    }


def test_band_properties_follow_a_custom_item_dim(scene: xr.Dataset) -> None:
    band = scene.red.rename(time="scene").assign_coords(month=("scene", [2, 2, 3]))

    ids = np.array(["a", np.nan, "nan"], dtype=object)
    marked_band = band.assign_coords(id=("scene", ids, {"stac_property": "dw:id"}))

    assert marked_band.gs.stac_coords == {"dw:id": "id"}
    assert marked_band.isel(scene=0).gs.read_stac_properties() == {"dw:id": "a"}
    assert marked_band.isel(scene=1).gs.read_stac_properties() == {}
    assert marked_band.isel(scene=2).gs.read_stac_properties() == {"dw:id": "nan"}


def test_two_coordinates_cannot_claim_one_stac_key(scene: xr.Dataset) -> None:
    observation = marked(scene).isel(time=0)
    ambiguous = observation.assign_coords(cover=observation.cloud)

    with pytest.raises(ValueError, match="eo:cloud_cover"):
        ambiguous.gs.read_stac_properties()


def test_per_item_properties_require_a_scalar_selection(scene: xr.Dataset) -> None:
    single = marked(scene).chunk(time=1).isel(time=[1])

    with dask.config.set(scheduler=_refuse):
        with pytest.raises(ValueError, match="select"):
            single.gs.read_stac_properties()


@pytest.mark.parametrize("fmt", ["netcdf", "zarr"])
def test_publishing_reads_updated_properties_from_a_lazy_file(
    scene: xr.Dataset, tmp_path, fmt: str
) -> None:
    renamed = marked(scene).rename(cloud="cover")
    renamed.cover.attrs["units"] = "1"

    raster = renamed.assign_coords(cover=renamed.cover.copy(data=[0.4, 8.5, 3.0]))

    assert "eo:cloud_cover" not in raster.coords
    assert raster.gs.stac_coords["eo:cloud_cover"] == "cover"
    assert raster.isel(time=1).gs.read_stac_properties()["eo:cloud_cover"] == 8.5
    assert raster.cover.attrs["units"] == "1"

    if fmt == "netcdf":
        path = tmp_path / "scene.nc"
        raster.gs.to_netcdf(path)
    else:
        path = tmp_path / "scene.zarr"
        raster.gs.to_zarr(path)

    with gs.open_raster(path) as restored:
        observation = restored.isel(time=1)
        assert isinstance(observation.cover.data, da.Array)

        (item,) = observation.gs.publish_items(tmp_path, id_template="observation")

    assert item.properties["eo:cloud_cover"] == 8.5
    assert item.properties["platform"] == "Sentinel-2B"


def test_a_tree_reads_the_timeline_its_dated_leaves_share():
    scene = build_raster(times=2)
    tree = xr.DataTree.from_dict({"image": scene, "label": build_raster()})

    assert tree.gs.times.equals(scene.indexes["time"])
    assert xr.DataTree.from_dict({"label": build_raster()}).gs.times is None
    with pytest.raises(ValueError, match="one timeline"):
        xr.DataTree.from_dict({"a": scene, "b": scene.isel(time=[1, 0])}).gs.times


def test_chunk_heights_follow_dask_and_are_none_in_memory():
    raster = build_raster(times=2)

    assert raster.gs.chunk_heights is None
    assert raster.red.gs.chunk_heights is None

    chunked = raster.chunk(time=1, y=1, x=2)
    assert chunked.gs.chunk_heights == (1, 1)
    assert chunked.red.gs.chunk_heights == (1, 1)
