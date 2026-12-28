import dask.array as da
import numpy as np
import pytest
from dask.callbacks import Callback

from geosave.geodata.io.raster.rasterio import write_cog
from geosave.geodata.viz.explore.layers.raster import RasterLayer


@pytest.fixture(autouse=True)
def restore_plot_backend():
    import holoviews as hv

    backend = hv.Store.current_backend
    hv.extension("bokeh")
    yield
    hv.Store.set_current_backend(backend)


def create_view(x_range, y_range, shape=(600, 900)):
    from geosave.geodata.viz.explore.mercator import create_view as create_map_view

    return create_map_view(x_range, y_range, shape)


def create_layer_view(layer):
    box = layer.bbox
    return create_view((box.left, box.right), (box.bottom, box.top))


def create_mercator_data():
    import xarray as xr
    from odc.geo.geobox import GeoBox
    from odc.geo.xr import xr_coords

    grid = GeoBox.from_bbox((0, 0, 40960, 40960), crs=3857, shape=(4096, 4096))
    indices = da.indices((4096, 4096), chunks=(256, 256))
    values = xr.DataArray(
        (indices[1] + indices[0]).astype("float32"),
        dims=("y", "x"),
        coords=xr_coords(grid),
    )
    return xr.Dataset({"value": values})


def test_panning_and_returning_to_a_zoom_reuse_visible_pixels():
    import xarray as xr

    layer = RasterLayer(create_mercator_data())
    whole = create_view((10240, 20480), (10240, 17067), (100, 150))
    nearby = create_view((12288, 22528), (10240, 17067), (100, 150))
    detail = create_view((12800, 17920), (12800, 16213), (100, 150))

    first = layer.read_view_raster(whole)
    with Callback(pretask=lambda *_: pytest.fail("pan read more pixels")):
        moved = layer.draw(nearby).values()[0]
    values = moved.dimension_values(2, flat=False)
    assert np.nanmax(values) > np.nanmin(values)

    zoomed = layer.read_view_raster(detail)
    assert zoomed.gs.geobox.resolution.x < first.gs.geobox.resolution.x

    with Callback(pretask=lambda *_: pytest.fail("zoom back read more pixels")):
        returned = layer.read_view_raster(whole)
    xr.testing.assert_identical(returned, first)


def test_changing_the_date_loads_only_the_selected_observation(monthly):
    dates_read = set()

    def record(block, block_id):
        dates_read.add(block_id[0])
        return block

    data = monthly.chunk(time=1)
    data.B04.data = data.B04.data.map_blocks(record, meta=np.empty(0, dtype="float32"))
    layer = RasterLayer(data, "B04")

    first = _render_pixels(layer)
    assert dates_read == {0}

    dates_read.clear()
    layer.time = monthly.time.values[1]
    second = _render_pixels(layer)
    assert dates_read == {1}
    np.testing.assert_allclose(second, 2 * first)


def test_layer_offers_only_spatial_bands_and_keeps_observation_coords(monthly):
    scene = monthly[["B04"]].assign(sensor=("time", ["A", "B", "A"]))
    scene = scene.assign_coords(cloud=("time", [0.1, 0.2, 0.3]))
    layer = RasterLayer(scene)

    assert layer.param.band.objects == ["B04"]
    layer.time = layer.times[1]
    assert layer.select_shown_bands().cloud.item() == 0.2
    with pytest.raises(KeyError, match="sensor"):
        RasterLayer(scene, "sensor")


def test_static_bands_do_not_offer_dates_from_observation_variables(monthly):
    scene = monthly[["B04"]].isel(time=0, drop=True)
    scene = scene.assign_coords(time=monthly.time).assign(
        sensor=("time", ["A", "B", "A"])
    )

    assert RasterLayer(scene).times == []


def test_rgb_playback_reuses_recent_dates_within_the_pixel_budget(monthly):
    layer = RasterLayer(monthly.chunk(time=1), rgb=("B04", "B03", "B02"))
    first = layer.draw(None).values()[0]
    layer.time = layer.times[1]
    layer.draw(None)

    with Callback(pretask=lambda *_: pytest.fail("revisited date read pixels")):
        layer.time = layer.times[0]
        returned = layer.draw(None).values()[0]
    np.testing.assert_array_equal(
        returned.dimension_values("R"), first.dimension_values("R")
    )

    layer.cache_bytes = 0
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        layer.time = layer.times[1]
        layer.draw(None)
    assert tasks


def test_row_layer_displays_the_selected_band(catalog):
    viewer = catalog.stac.explore(basemap="None")
    try:
        viewer.tables["Items"].selection = [1]
        (layer,) = viewer.visible_rasters()
        image = layer.draw(create_layer_view(layer)).values()[0]
    finally:
        viewer.close()

    assert image.vdims[0].name == "B04"
    assert np.isfinite(image.dimension_values(2)).any()


def _render_pixels(layer):
    image = layer.draw(create_layer_view(layer)).values()[0]
    return np.asarray(image.dimension_values(2, flat=False))


def test_geographic_file_renders_through_its_windows(tmp_path):
    from odc.geo.geobox import GeoBox

    from geosave.geodata.io.openers import open_raster
    from tests.conftest import build_dataset as build_raster

    grid = GeoBox.from_bbox((100, 0, 101, 1), "EPSG:4326", shape=(64, 64))
    values = np.random.default_rng(0).random((64, 64)).astype("float32")
    path = tmp_path / "geographic.tif"
    write_cog(build_raster({"value": (("y", "x"), values)}, grid), path)

    with open_raster(path) as raster:
        pixels = _render_pixels(RasterLayer(raster))

    assert np.isfinite(pixels).any()


def test_utm_tile_across_the_antimeridian_renders_both_sides():
    from odc.geo.geobox import GeoBox

    from tests.conftest import build_dataset as build_raster

    grid = GeoBox.from_bbox(
        (120000, 8000000, 220000, 8100000), "EPSG:32701", shape=(100, 100)
    )
    values = np.ones((100, 100), "float32")
    layer = RasterLayer(build_raster({"value": (("y", "x"), values)}, grid))

    pixels = _render_pixels(layer)

    drawn_columns = np.any(np.isfinite(pixels), axis=0)
    middle = drawn_columns.size // 2
    assert drawn_columns[:middle].any()
    assert drawn_columns[middle:].any()


def test_rgb_balances_channels_without_changing_source(scene):
    original = scene.copy(deep=True)
    image = RasterLayer(scene).draw(None).values()[0]
    red = image.dimension_values("R", flat=False)
    np.testing.assert_allclose(red, image.dimension_values("G", flat=False), atol=1e-6)
    np.testing.assert_allclose(red, image.dimension_values("B", flat=False), atol=1e-6)
    assert np.nanmin(red) == 0
    assert np.nanmax(red) == 1
    assert scene.identical(original)


def test_a_dark_viewport_uses_the_contrast_of_the_whole_file(tmp_path):
    from odc.geo.geobox import GeoBox

    from geosave import open_raster
    from tests.conftest import build_dataset

    grid = GeoBox.from_bbox((0, 0, 10240, 10240), crs=3857, resolution=10)
    ramp = np.linspace(0, 1, grid.width, dtype="float32")
    red = np.broadcast_to(ramp, grid.shape)
    data = build_dataset({"red": (("y", "x"), red)}, grid)
    data = data.assign(green=data.red * 2, blue=data.red * 3)
    path = tmp_path / "rgb.tif"
    data.gs.rgb = ("red", "green", "blue")
    write_cog(data, path)

    with open_raster(path) as loaded:
        layer = RasterLayer(loaded)
        dark = layer.draw(create_view((1000, 2000), (4000, 5000))).values()[0]
        whole = layer.draw(None).values()[0]

        assert 0 < np.nanmax(dark.dimension_values("R")) < 0.5
        assert np.nanmax(whole.dimension_values("R")) == 1
        assert isinstance(loaded.red.data, da.Array)


def test_rgb_contrast_tracks_the_selected_date_and_level(scene):
    import xarray as xr

    data = xr.concat([scene, scene + 10], dim="time").assign_coords(
        time=np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    )
    data = xr.concat([data, data + 20], dim="level").chunk({"x": 16, "y": 16})
    layer = RasterLayer(data)
    first = layer.draw(None).values()[0]
    layer.time = data.time.values[1]
    layer.axis_positions = {"level": 1}
    second = layer.draw(None).values()[0]
    for dim in ("R", "G", "B"):
        np.testing.assert_allclose(
            first.dimension_values(dim), second.dimension_values(dim), atol=1e-5
        )


def test_rgb_manual_range_overrides_balancing(scene):
    layer = RasterLayer(scene)
    layer.clim = (0, 3)
    image = layer.draw(None).values()[0]
    assert layer.rgb is not None
    for dim, name in zip(("R", "G", "B"), layer.rgb, strict=True):
        # The projected viewport includes transparent pixels around the image.
        values = image.dimension_values(dim)
        np.testing.assert_allclose(
            np.sort(values[np.isfinite(values)]),
            np.sort(scene[name].values.ravel() / 3),
        )


def test_rgb_band_change_updates_the_live_plot(scene):
    import holoviews as hv

    hv.extension("bokeh")
    layer = RasterLayer(scene)
    layer.clim = (0, 3)
    first = layer.draw(None).values()[0]
    blue = first.dimension_values("B").copy()
    layer.rgb = ("B02", "B03", "B04")
    second = layer.draw(None).values()[0]
    np.testing.assert_allclose(second.dimension_values("R"), blue)


def test_multiband_item_viewport_uses_the_loaded_band_names(tmp_path):
    from datetime import UTC, datetime

    from geosave.geodata.io.raster.rasterio import write_cog
    from geosave.geodata.vector.catalog import create_catalog
    from tests.geodata.conftest import build_raster, create_file_items

    source = build_raster()
    source.red.data = np.full_like(source.red.data, 2)
    source.nir.data = np.full_like(source.nir.data, 4)
    path = write_cog(source, tmp_path / "image.tif")
    entry = next(
        create_file_items(
            {"image": path},
            id_format="scene",
            datetime=datetime(2025, 1, 1, tzinfo=UTC),
        )
    )
    entry.assets["image"].extra_fields["bands"] = [{"name": "red"}, {"name": "nir"}]
    catalog = create_catalog([entry])
    viewer = catalog.stac.explore(basemap="None")
    try:
        viewer.tables["Items"].selection = [0]
        (layer,) = viewer.visible_rasters()
        name = layer.bands[1]
        layer.band = name
        pixels = layer.read_view_raster(create_layer_view(layer))
    finally:
        viewer.close()

    assert list(pixels.data_vars) == [name]
    assert pixels[name].dims == ("y", "x")
    values = pixels[name].values
    assert np.isfinite(values).any()
    np.testing.assert_allclose(values[np.isfinite(values)], 4)


def test_dataset_viewport_keeps_calculations_on_file_pixels(tmp_path):
    from geosave.geodata.io.openers import open_raster
    from geosave.geodata.io.raster.rasterio import write_cog
    from tests.geodata.conftest import build_raster

    source = build_raster()[["red"]]
    source.red.data = np.full_like(source.red.data, 2)
    path = tmp_path / "red.tif"
    write_cog(source, path)
    with open_raster(path) as loaded:
        changed = loaded.assign(red=loaded.red * 3)
        layer = RasterLayer(changed)

        pixels = _render_pixels(layer)

    assert np.isfinite(pixels).any()
    np.testing.assert_array_equal(pixels[np.isfinite(pixels)], 6)


def test_looking_beyond_a_layer_extent_leaves_the_map_transparent():
    layer = RasterLayer(create_mercator_data())
    outside = create_view((60000, 61000), (60000, 61000), (128, 128))
    with Callback(pretask=lambda *_: pytest.fail("read an off-screen raster")):
        pixels = layer.read_view_raster(outside)
    assert np.isnan(pixels["value"]).all()
