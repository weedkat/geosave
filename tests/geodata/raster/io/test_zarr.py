from __future__ import annotations

from pathlib import Path

import dask.config
import numpy as np
import orjson
import pytest
import xarray as xr
from upath import UPath

from geosave.geodata.io.openers import open_raster, open_raster_tree
from geosave.geodata.raster.io import zarr
from tests.geodata.conftest import _refuse, build_dated_raster, build_raster


@pytest.mark.parametrize("crs", ["EPSG:32749", "EPSG:4326"])
def test_zarr_round_trip_preserves_the_profile(tmp_path: Path, crs: str) -> None:
    written = build_raster(crs=crs, times=2, packed=True)
    destination = tmp_path / "scene.zarr"

    zarr.write_zarr(written, destination)

    assert "axis" not in written.y.attrs
    y_name = "latitude" if crs == "EPSG:4326" else "projection_y_coordinate"
    x_name = "longitude" if crs == "EPSG:4326" else "projection_x_coordinate"
    with xr.open_zarr(destination, consolidated=False) as stored:
        assert stored.y.attrs["axis"] == "Y"
        assert stored.x.attrs["axis"] == "X"
        assert stored.y.attrs["standard_name"] == y_name
        assert stored.x.attrs["standard_name"] == x_name

    with zarr.open_zarr(destination) as restored:
        assert restored.gs.geobox == written.gs.geobox
        assert restored.red.dtype == np.dtype("uint16")
        assert int(restored.red.values.ravel()[0]) == 1000
        assert restored.red.dims == ("time", "y", "x")
        assert restored.sizes["time"] == 2
        assert restored.y.attrs == written.y.attrs
        assert restored.x.attrs == written.x.attrs


def build_shuffled(names: list[str]) -> xr.Dataset:
    """Build a raster whose variable order is neither sorted nor reversed.

    Args:
        names: Variable names, in the order the raster should carry them.

    Returns:
        Raster Dataset holding one `uint16` variable per name.
    """
    base = build_raster()
    return xr.Dataset({name: base.red for name in names}, coords=base.coords)


def test_zarr_reads_its_variables_in_the_order_they_were_written(
    tmp_path: Path,
) -> None:
    # Six names scramble on every read; two happen to come back written order.
    names = ["zulu", "alpha", "mike", "bravo", "yankee", "charlie"]

    destination = tmp_path / "ordered.zarr"
    zarr.write_zarr(build_shuffled(names), destination)

    # A Zarr group lists its members in no order, so every read must agree.
    for _ in range(3):
        assert list(zarr.open_zarr(destination).data_vars) == names


def test_digital_numbers_stay_stored_and_decode_on_request(tmp_path: Path) -> None:
    destination = tmp_path / "packed.zarr"
    zarr.write_zarr(build_raster(packed=True), destination)

    stored = zarr.open_zarr(destination)
    decoded = zarr.open_zarr(destination, mask_and_scale=True)

    assert stored.red.dtype == np.dtype("uint16")
    assert stored.red.attrs["scale_factor"] == pytest.approx(1e-4)
    assert stored.red.attrs["_FillValue"] == 0
    assert "scale_factor" not in decoded.red.attrs
    assert "_FillValue" not in decoded.red.attrs
    assert decoded.red.encoding["scale_factor"] == pytest.approx(1e-4)
    assert float(decoded.red.values.ravel()[0]) == pytest.approx(0.1)
    assert bool(np.isnan(decoded.red.values.ravel()[-1]))


def test_overwrite_guards_an_existing_store(tmp_path: Path) -> None:
    raster = build_raster()
    destination = tmp_path / "scene.zarr"
    zarr.write_zarr(raster, destination)

    with pytest.raises(FileExistsError, match="overwrite=True"):
        zarr.write_zarr(raster, destination)

    assert zarr.write_zarr(raster, destination, overwrite=True) == destination


def test_a_zarr_array_holds_the_fill_value_a_gdal_reader_masks_on(
    tmp_path: Path,
) -> None:
    written = build_raster().gs.write_nodata(255)

    destination = tmp_path / "scene.zarr"
    zarr.write_zarr(written, destination)

    # A CF attr is not the array's own fill value, and GDAL masks on the latter.
    stored = orjson.loads((destination / "red" / "zarr.json").read_bytes())
    assert stored["fill_value"] == 255
    assert zarr.open_zarr(destination).red.attrs["_FillValue"] == 255


def test_repacking_preserves_valid_zero_and_sets_the_array_fill(tmp_path):
    raster = build_raster().gs.write_nodata(3000).gs.mask_and_scale()
    encoding = {"red": {"dtype": "uint16", "_FillValue": 65535}}

    store = tmp_path / "repacked.zarr"
    zarr.write_zarr(raster, store, encoding=encoding)

    stored = orjson.loads((store / "red" / "zarr.json").read_bytes())
    assert stored["fill_value"] == 65535
    with zarr.open_zarr(store) as opened:
        assert opened.red.gs.nodata == 65535
        np.testing.assert_array_equal(opened.red, [[1000, 2000], [65535, 0]])


def test_chunk_settings_keep_each_groups_own_fill_value(tmp_path):
    tree = xr.DataTree.from_dict(
        {
            "/first": build_raster().gs.write_nodata(3000),
            "/second": build_raster().gs.write_nodata(65535),
        }
    )
    encoding = {"red": {"chunks": (1, 1)}, "nir": {"fill_value": 42}}

    store = tmp_path / "groups.zarr"
    zarr.write_zarr_tree(tree, store, encoding=encoding)

    for group, fill in [("first", 3000), ("second", 65535)]:
        red = orjson.loads((store / group / "red" / "zarr.json").read_bytes())
        assert red["fill_value"] == fill
        nir = orjson.loads((store / group / "nir" / "zarr.json").read_bytes())
        assert nir["fill_value"] == 42
    assert encoding["red"] == {"chunks": (1, 1)}


def test_a_raster_round_trips_through_a_remote_store(
    bucket: str, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    written = build_raster(times=2)
    destination = f"{bucket}/scene.zarr"

    # zarr maps `memory://` to its own store and refuses unused storage_options.
    saved = written.gs.to_zarr(destination)

    assert saved == UPath(destination)
    assert list(tmp_path.iterdir()) == []
    local = written.gs.to_zarr(tmp_path / "local.zarr")
    with open_raster(saved) as restored, open_raster(local) as expected:
        xr.testing.assert_identical(restored, expected)


@pytest.mark.integration
def test_a_zarr_store_round_trips_lazily(remote) -> None:
    prefix, options = remote
    source = build_raster(times=2)

    store = source.gs.to_zarr(f"{prefix}/forest.zarr", storage_options=options)

    with dask.config.set(scheduler=_refuse):
        restored = open_raster(store, chunks={}, storage_options=options)
    np.testing.assert_array_equal(restored.red.values, source.red.values)
    restored.close()


def test_a_tree_round_trips_through_one_zarr_store(tmp_path):
    from tests.geodata.raster.test_datatree import build_stac_catalog

    tree = build_stac_catalog().children["s2"].copy()
    tree.attrs["title"] = "Sentinel-2"

    store = tree.gs.to_zarr(tmp_path / "scene.zarr")

    assert store == tmp_path / "scene.zarr"
    with open_raster_tree(store) as restored:
        assert restored.isomorphic(tree)
        assert restored.attrs["title"] == "Sentinel-2"
        for leaf in tree.leaves:
            raster = leaf.to_dataset(inherit="all_coords")
            node = restored[leaf.relative_to(tree)]
            assert isinstance(node, xr.DataTree)
            loaded = node.to_dataset(inherit="all_coords")
            assert loaded.gs.geobox == raster.gs.geobox
            np.testing.assert_array_equal(loaded.time.values, raster.time.values)
            xr.testing.assert_equal(
                loaded[list(raster.data_vars)], raster[list(raster.data_vars)]
            )


def test_zarr_stores_cells_as_start_and_end_coordinates(tmp_path):
    raster = build_dated_raster()
    path = tmp_path / "a.zarr"
    zarr.write_zarr(raster, path)

    assert (path / "start_datetime").exists()
    assert not (path / "time_bounds").exists()
    back = zarr.open_zarr(path)
    for name in ("time", "start_datetime", "end_datetime"):
        np.testing.assert_array_equal(back[name].values, raster[name].values)
    assert "time_bounds" not in back.variables


def test_a_store_filled_by_regions_equals_the_raster_written_whole(tmp_path):
    whole = build_raster(packed=True)
    height, width = whole.gs.geobox.shape
    middle = height // 2

    store = zarr.create_zarr(
        whole.isel(y=slice(0, middle)),
        whole.gs.geobox,
        tmp_path / "pieces.zarr",
        chunks=middle,
    )
    zarr.write_zarr_region(whole.isel(y=slice(0, middle)), store)
    zarr.write_zarr_region(whole.isel(y=slice(middle, height)), store)

    zarr.write_zarr(whole, tmp_path / "whole.zarr")
    expected = zarr.open_zarr(tmp_path / "whole.zarr")
    restored = zarr.open_zarr(store)
    xr.testing.assert_identical(restored.compute(), expected.compute())
    assert restored.gs.geobox == whole.gs.geobox
    assert restored.red.encoding["chunks"] == (middle, middle)


def test_a_region_never_written_reads_as_nodata(tmp_path):
    whole = build_raster().gs.write_nodata(65535)
    top = whole.isel(y=slice(0, 1))

    store = zarr.create_zarr(top, whole.gs.geobox, tmp_path / "pieces.zarr", chunks=2)
    zarr.write_zarr_region(top, store)

    with zarr.open_zarr(store) as restored:
        np.testing.assert_array_equal(restored.red, [[1000, 2000], [65535, 65535]])


def test_region_writes_preserve_time_coordinates(tmp_path):
    whole = build_dated_raster()
    top = whole.isel(y=slice(0, 1))

    store = zarr.create_zarr(top, whole.gs.geobox, tmp_path / "series.zarr", chunks=1)
    zarr.write_zarr_region(top, store)

    with zarr.open_zarr(store) as restored:
        for name in ("time", "start_datetime", "end_datetime"):
            xr.testing.assert_identical(restored[name], whole[name])
        xr.testing.assert_equal(restored.isel(y=slice(0, 1)), top)


def test_region_accepts_the_same_dates_in_different_time_units(tmp_path):
    whole = build_raster(times=2).gs.composite("MS", "first")
    whole = whole.assign_coords(time=whole.time.astype("datetime64[us]"))
    store = zarr.create_zarr(
        whole, whole.gs.geobox, tmp_path / "monthly.zarr", chunks=1
    )

    zarr.write_zarr_region(whole, store)

    with zarr.open_zarr(store) as restored:
        np.testing.assert_array_equal(restored.time, whole.time)
        np.testing.assert_array_equal(restored.red, whole.red)


@pytest.mark.parametrize("dates", [slice(0, 1), slice(None, None, -1)])
def test_region_cannot_repeat_or_reorder_dates(tmp_path, dates):
    whole = build_raster(times=2, packed=True)
    store = zarr.create_zarr(whole, whole.gs.geobox, tmp_path / "series.zarr", chunks=1)

    with pytest.raises(ValueError, match="time"):
        zarr.write_zarr_region(whole.isel(time=dates), store)


def test_region_rejects_decoded_pixels_before_writing_any_band(tmp_path):
    whole = build_raster(packed=True)
    store = zarr.create_zarr(whole, whole.gs.geobox, tmp_path / "packed.zarr", chunks=1)
    piece = whole.assign(nir=whole.gs.mask_and_scale().nir)

    with pytest.raises(ValueError, match="nir.*uint16"):
        zarr.write_zarr_region(piece, store)

    with zarr.open_zarr(store) as restored:
        np.testing.assert_array_equal(restored.red, 0)


def test_a_region_off_the_stores_grid_is_refused(tmp_path):
    whole = build_raster(packed=True)
    store = zarr.create_zarr(whole, whole.gs.geobox, tmp_path / "pieces.zarr", chunks=4)
    shifted = whole.assign_coords(y=whole.y + 1.0)

    with pytest.raises(KeyError):
        zarr.write_zarr_region(shifted, store)


def test_creating_a_store_guards_an_existing_one(tmp_path):
    whole = build_raster(packed=True)
    zarr.create_zarr(whole, whole.gs.geobox, tmp_path / "pieces.zarr", chunks=4)

    with pytest.raises(FileExistsError):
        zarr.create_zarr(whole, whole.gs.geobox, tmp_path / "pieces.zarr", chunks=4)
