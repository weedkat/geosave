from __future__ import annotations

import gc
import weakref

import holoviews as hv
import numpy as np
import pytest
import xarray as xr
from bokeh.models import (
    ColumnDataSource,
    ContinuousColorMapper,
    GlyphRenderer,
    Image,
    Plot,
    PolyDrawTool,
    Range1d,
)
from dask.callbacks import Callback

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.layers.vector import VectorLayer


@pytest.fixture
def checked_catalog(catalog):
    """A catalog with a raster already opened through the table."""
    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    viewer.tables["Scenes"].selection = [0]
    yield viewer
    viewer.close()


def test_copied_catalog_keeps_independent_open_rasters(checked_catalog):
    copied = checked_catalog.copy()
    try:
        table = copied.tables["Scenes"]
        assert table.selection == [0]
        assert len(copied.layers) == 1
        copied.remove(copied.layers[0])
        assert table.selection == []
        assert copied.layers == []
        assert checked_catalog.tables["Scenes"].selection == [0]
        assert len(checked_catalog.layers) == 1
    finally:
        copied.close()


def test_inspect_unchecked_item_without_moving_or_loading_the_map(checked_catalog):
    viewer = checked_catalog
    table = viewer.tables["Scenes"]
    group = viewer.active_layer
    assert isinstance(group, RasterLayer)
    original_time = group.time
    inspections = []
    viewer.param.watch(lambda event: inspections.append(event.new), "inspected_row")

    with Callback(pretask=lambda *_: pytest.fail("inspection read raster pixels")):
        table.sorters = [{"field": "id", "dir": "desc"}]
        viewer.inspect_row("Scenes", 2)
        viewer.inspect_row("Scenes", 2)
        assert inspections == [("Scenes", 2), ("Scenes", 2)]
        assert table.selection == [0]
        assert viewer.active_layer is group
        assert group.time == original_time
        session = viewer.copy()
        try:
            assert session.inspected_row is None
        finally:
            session.close()
        viewer.select_layer(group)
        assert viewer.inspected_row is None


def test_inspection_uses_the_original_row_for_features_and_items(catalog, fields):
    viewer = Explorer(catalogs={"Scenes": catalog}, tables={"Fields": fields})
    try:
        with pytest.raises(ValueError, match="table"):
            viewer.inspect_row("Unknown", 0)
        with pytest.raises(IndexError):
            viewer.inspect_row("Scenes", -1)
        assert viewer.inspected_row is None
        viewer.inspect_row("Fields", 0)
        assert viewer.inspected_row == ("Fields", 0)
        assert viewer.layers == []
    finally:
        viewer.close()


def test_catalog_filter_sort_pagination_keep_row_identity(catalog):
    import odc.stac

    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    table = viewer.tables["Scenes"]
    table.page_size = 1
    table.sorters = [{"field": "id", "dir": "desc"}]
    table.page = 2
    table.filters = [{"field": "id", "type": "=", "value": catalog.iloc[2]["id"]}]
    table.selection = [2]
    (parsed,) = odc.stac.parse_items([catalog.iloc[2].stac.to_item()])
    expected = catalog.iloc[[2]].stac.to_dataset(geobox=parsed.geoboxes()[0])
    raster = viewer.layers[-1]
    assert isinstance(raster, RasterLayer)
    xr.testing.assert_equal(raster.data.B04, expected.B04)
    table.filters = []
    assert table.selection == [2]
    table.selection = []
    assert len(viewer.layers) == 0
    viewer.close()


def test_opacity_and_vector_style_do_not_compute_other_rasters(scene, fields):
    raster = RasterLayer(scene.chunk({"y": 16, "x": 16}) * 2)
    vector = VectorLayer(fields)
    viewer = Explorer(layers=[raster, vector], basemap="None")
    viewer.map.pane.get_root()
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        vector.color = "#ff0000"
        raster.visible = False
        raster.alpha = 0.2
    assert tasks == []
    viewer.close()


def test_hidden_raster_does_not_execute_dask_on_pan(scene, fields):
    raster = RasterLayer(scene.chunk({"x": 16, "y": 16}) * 2)
    raster.visible = False
    viewer = Explorer(layers=[VectorLayer(fields), raster], basemap="None")
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        viewer.map.pane.get_root()
        box = raster.bbox
        viewer.zoom(box)
    assert tasks == []
    viewer.close()


def test_removing_the_last_layer_before_display_keeps_the_initial_view(scene):
    viewer = scene.gs.explore(basemap="None")
    try:
        (layer,) = viewer.layers
        extent = layer.bbox
        viewer.remove(layer)
        viewer.__panel__().get_root()
        left, right = viewer.map.ranges.x_range
        assert left <= extent.left < extent.right <= right
        assert extent.left - left == pytest.approx(right - extent.right)
        assert not viewer.visible_rasters()
    finally:
        viewer.close()


def test_removed_raster_stops_updating_the_explorer_until_added_again(scene):
    march = date_scene(scene, "2024-03-05")
    april = date_scene(scene, "2024-04-05")
    viewer = Explorer(layers=[march, april], basemap="None")
    try:
        viewer.active_layer = april
        viewer.remove(april)

        april.name = "New name"
        april.visible = False
        assert viewer.active_layer is march
        assert viewer.visible_rasters() == [march]
        assert viewer.active_raster is march

        viewer.add(april)
        assert viewer.visible_rasters() == [march]

        april.visible = True
        assert viewer.layers_by_label["New name"] is april
        assert viewer.visible_rasters() == [march, april]
    finally:
        viewer.close()


@pytest.mark.parametrize("display", [False, True])
def test_close_releases_layer_selections(monthly, display):
    first = RasterLayer(monthly, "B04")
    second = RasterLayer(monthly, "B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    if display:
        viewer.__panel__()

    viewer.close()
    viewer.close()

    first.name = "Detached"
    second.visible = False
    assert viewer.layers == []
    assert viewer.active_layer is None


def test_closing_a_mounted_map_releases_data_without_reading_hidden_pixels(
    monthly, fields
):
    data = monthly.chunk({"x": 32}) * 2
    viewer = Explorer(
        layers=[
            RasterLayer(data, name=band, band=band) for band in ("B04", "B03", "B02")
        ],
        tables={"Fields": fields},
        basemap="None",
    )
    viewer.layers[2].visible = False
    viewer.__panel__().get_root()

    first, second, hidden = map(weakref.ref, viewer.layers)
    table = weakref.ref(viewer.tables["Fields"])
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        viewer.close()

    assert not tasks
    gc.collect()

    assert first() is None
    assert second() is None
    assert hidden() is None
    assert table() is None


def test_zoom_updates_the_rendered_map_ranges(scene, fields):
    viewer = Explorer(layers=[RasterLayer(scene), VectorLayer(fields)], basemap="None")
    root = viewer.map.pane.get_root()
    figure = root.select_one({"type": Plot})
    assert isinstance(figure, Plot)
    assert isinstance(figure.x_range, Range1d)
    assert isinstance(figure.y_range, Range1d)
    extent = viewer.layers[1].bbox

    viewer.zoom(extent)

    for axis, lower, upper in (
        (figure.x_range, extent.left, extent.right),
        (figure.y_range, extent.bottom, extent.top),
    ):
        assert isinstance(axis.start, float) and isinstance(axis.end, float)
        assert axis.start <= lower < upper <= axis.end
        assert lower - axis.start == pytest.approx(axis.end - upper)
    viewer.close()


@pytest.mark.parametrize("display", ["RGB", "B04"])
def test_contrast_changes_reuse_visible_pixels(scene, display):

    layer = RasterLayer(scene.chunk({"x": 16, "y": 16}) * 2)
    layer.band = display
    viewer = Explorer(layers=[layer], basemap="None")
    root = viewer.map.pane.get_root()
    renderer = next(
        value
        for value in root.select({"type": GlyphRenderer})
        if isinstance(value, GlyphRenderer)
        and isinstance(value.data_source, ColumnDataSource)
        and "image" in value.data_source.data
    )
    assert isinstance(renderer.data_source, ColumnDataSource)
    pixels = renderer.data_source.data["image"][0].copy()
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        layer.stretch_percentiles = (10, 90)
        layer.clim = (0.2, 0.8)
    assert tasks == []
    if display == "RGB":
        assert not np.array_equal(pixels, renderer.data_source.data["image"][0])
    else:
        assert isinstance(renderer.glyph, Image)
        assert isinstance(renderer.glyph.color_mapper, ContinuousColorMapper)
        assert renderer.glyph.color_mapper.low == 0.2
        assert renderer.glyph.color_mapper.high == 0.8
    viewer.close()


def test_a_drawn_polygon_can_crop_the_raster_in_its_own_crs(scene):
    from odc.geo.geom import box

    viewer = Explorer(layers=[RasterLayer(scene)], basemap="None")
    assert viewer.drawn_geometry is None

    figure = viewer.map.pane.get_root().select_one({"type": Plot})
    assert isinstance(figure, Plot)
    assert figure.select({"type": PolyDrawTool})
    area = box(500_000, 9_000_000, 500_640, 9_000_640, "EPSG:32749")
    left, bottom, right, top = area.to_crs("EPSG:3857").boundingbox
    viewer.map.drawing.event(
        data={"xs": [[left, right, right, left]], "ys": [[bottom, bottom, top, top]]}
    )

    geometry = viewer.drawn_geometry

    assert geometry is not None
    assert geometry.crs == "EPSG:4326"
    assert geometry.to_crs("EPSG:32749").area == pytest.approx(area.area, rel=1e-3)
    assert scene.gs.crop(geometry, mask=False).sizes == scene.sizes

    viewer.close()


def date_scene(scene, *dates):
    """The scene on each date, as one layer."""

    times = np.array(dates, dtype="datetime64[ns]")
    return RasterLayer(scene.expand_dims(time=times), "B04")


def test_rasters_with_disjoint_dates_keep_independent_visibility(scene):
    march = date_scene(scene, "2024-03-05")
    april = date_scene(scene, "2024-04-05")
    timeless = RasterLayer(scene, "B04")
    viewer = Explorer(layers=[march, april, timeless], basemap="None")
    try:
        assert viewer.visible_rasters() == [march, april, timeless]

        assert march.time == np.datetime64("2024-03-05")
        assert april.time == np.datetime64("2024-04-05")

        april.visible = False
        assert viewer.visible_rasters() == [march, timeless]
    finally:
        viewer.close()


def test_snapshot_uses_visible_rasters(scene):
    first = RasterLayer(scene, band="B04")
    second = RasterLayer(scene * 2, band="B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    try:
        snapshot = viewer.snapshot()
        images = snapshot.traverse(lambda element: element, [hv.Image])
        assert [image.vdims[0].name for image in images] == ["B04", "B03"]

        first.visible = False
        second.visible = False
        assert viewer.visible_rasters() == []
        assert not viewer.snapshot().traverse(lambda element: element, [hv.Image])
    finally:
        viewer.close()
    with pytest.raises(RuntimeError, match="closed"):
        viewer.snapshot()


def test_only_a_catalog_table_opens_rasters(catalog):
    footprints = catalog.gs.explore(basemap="None")
    items = catalog.stac.explore(basemap="None")

    assert footprints.tables["Features"].is_catalog is False
    assert items.tables["Items"].is_catalog is True
    footprints.close()
    items.close()


def test_layer_added_to_a_live_map_keeps_its_own_date(monthly):
    viewer = monthly.gs.explore("B04", basemap="None")
    try:
        root = viewer.__panel__().get_root()
        first = viewer.layers[0]
        first.time = first.times[1]
        second = RasterLayer(monthly, "B03")
        viewer.add(second)

        assert first.time == np.datetime64("2024-04-05")
        assert second.time == np.datetime64("2024-03-05")
        assert len(list(root.select({"type": PolyDrawTool}))) == 1

        images = viewer.snapshot().traverse(lambda element: element, [hv.Image])
        assert [image.vdims[0].name for image in images] == ["B04", "B03"]

        for image, layer in zip(images, (first, second), strict=True):
            expected = monthly[layer.band].sel(time=layer.time).mean().item()
            assert np.nanmean(image.dimension_values(layer.band)) == pytest.approx(
                expected, rel=0.05
            )
    finally:
        viewer.close()


def test_a_copied_explorer_keeps_independent_presentation_state(monthly):
    viewer = monthly.gs.explore("B04", basemap="None") * monthly.gs.explore("B03")
    copied = None
    try:
        first, second = viewer.layers
        viewer.active_layer = second
        second.time = second.times[1]

        copied = viewer.copy()
        assert copied.active_layer is copied.layers[1]
        assert copied.active_layer is not second
        assert copied.active_layer.time == second.time
        copied.active_layer.time = second.times[-1]
        assert viewer.visible_rasters() == [first, second]
        assert second.time == np.datetime64("2024-04-05")
    finally:
        if copied is not None:
            copied.close()
        viewer.close()


def test_dated_rasters_use_the_player_without_a_data_panel(monthly):
    viewer = monthly.gs.explore("B04", basemap="None")
    try:
        viewer.__panel__().get_root()
        assert viewer.page.timeline.player.visible
        assert not viewer.page.footer.toggle.visible
        assert not viewer.page.footer.tables
    finally:
        viewer.close()


def test_copy_keeps_active_table_when_rasters_change(fields, monthly):
    viewer = Explorer(
        layers=[RasterLayer(monthly)],
        tables={"Fields": fields, "Samples": fields.iloc[[2]]},
    )
    viewer.page.footer.active = 1
    copied = viewer.copy()
    try:
        copied.remove(copied.layers[0])
        assert copied.page.footer.active == 1
        assert len(copied.page.footer.tables) == 2
        copied.page.footer.active = 0
        assert viewer.page.footer.active == 1
    finally:
        viewer.close()
        copied.close()
