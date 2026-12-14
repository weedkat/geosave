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
def checked_catalog(scene, fields):
    """A catalog with an already opened raster, independent of file I/O."""
    frame = fields.copy()
    frame["id"] = ["first", "second", "third"]
    frame["links"] = [[], [], []]
    frame["assets"] = [{}, {}, {}]
    frame["stac_extensions"] = [[], [], []]
    viewer = Explorer(catalogs={"Scenes": frame}, basemap="None")
    viewer.tables["Scenes"].rasters = {0: RasterLayer(scene)}
    viewer.tables["Scenes"].raster_rows = [0]
    yield viewer
    viewer.close()


def test_copied_catalog_ticks_open_rasters_independently_of_footprints(checked_catalog):
    viewer = checked_catalog
    copied = viewer.copy()
    try:
        assert copied.tables["Scenes"].value["raster"].tolist() == [
            True,
            False,
            False,
        ]
        copied.tables["Scenes"].selection = []
        assert copied.tables["Scenes"].selection == []
        assert copied.tables["Scenes"].raster_rows == [0]
        assert len(copied.layers) == 1
    finally:
        copied.close()
        viewer.close()


def test_catalog_filter_sort_pagination_keep_row_identity(catalog):
    import odc.stac

    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    table = viewer.tables["Scenes"]
    table.page_size = 1
    table.sorters = [{"field": "id", "dir": "desc"}]
    table.page = 2
    table.filters = [{"field": "id", "type": "=", "value": catalog.iloc[2]["id"]}]
    table.raster_rows = [2]
    (parsed,) = odc.stac.parse_items([catalog.iloc[2].stac.to_item()])
    expected = catalog.iloc[[2]].stac.to_dataset(geobox=parsed.geoboxes()[0])
    raster = viewer.layers[-1]
    assert isinstance(raster, RasterLayer)
    xr.testing.assert_equal(raster.data.B04, expected.B04)
    table.filters = []
    assert table.value["raster"].tolist() == [False, False, True]
    table.raster_rows = []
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
        assert list(viewer.comparison.rasters.values()) == [march]
        assert viewer.active_raster is march

        viewer.add(april)
        assert "New name" not in viewer.comparison.rasters

        april.visible = True
        assert viewer.comparison.rasters["New name"] is april
        assert viewer.visible_rasters() == [march, april]
    finally:
        viewer.close()


@pytest.mark.parametrize("display", [False, True])
def test_close_releases_comparison_and_layer_selections(monthly, display):
    first = RasterLayer(monthly, "B04")
    second = RasterLayer(monthly, "B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    viewer.compare_with(second)
    if display:
        viewer.__panel__()

    viewer.close()
    viewer.close()

    first.name = "Detached"
    second.visible = False
    assert viewer.layers == []
    assert viewer.active_layer is None
    assert viewer.comparison.rasters == {}
    assert viewer.comparison.pair is None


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
    partner = viewer.layers[1]
    assert isinstance(partner, RasterLayer)
    viewer.compare_with(partner)
    del partner
    viewer.__panel__().get_root()
    viewer.page.footer.tabs.active = 1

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


def test_comparison_pins_the_active_raster_until_a_side_is_removed(scene, monthly):
    first = RasterLayer(scene)
    second = RasterLayer(monthly)
    other = RasterLayer(scene, "B02")
    viewer = Explorer(layers=[first, second, other], basemap="None")

    try:
        assert list(viewer.comparison.rasters) == ["RGB", "RGB (2)", "B02"]
        viewer.active_layer = second
        viewer.compare_with(first)
        assert viewer.comparison.pair == (second, first)

        second.name = "Monthly"
        viewer.active_layer = other
        assert viewer.visible_rasters() == [second, first]
        assert viewer.active_raster is None

        viewer.remove(second)
        assert viewer.comparison.pair is None
        assert viewer.visible_rasters() == [first, other]
        assert viewer.active_raster is other
    finally:
        viewer.close()


def test_comparison_requires_two_distinct_visible_rasters(scene, fields):
    first = RasterLayer(scene)
    second = RasterLayer(scene)
    vector = VectorLayer(fields)
    viewer = Explorer(layers=[first, second, vector], basemap="None")

    try:
        with pytest.raises(ValueError, match="distinct visible rasters"):
            viewer.compare_with(first)

        second.visible = False
        with pytest.raises(ValueError, match="distinct visible rasters"):
            viewer.compare_with(second)

        viewer.active_layer = vector
        with pytest.raises(ValueError, match="distinct visible rasters"):
            viewer.compare_with(first)

        assert viewer.comparison.pair is None
    finally:
        viewer.close()


def date_scene(scene, *dates):
    """The scene on each date, as one layer."""

    times = np.array(dates, dtype="datetime64[ns]")
    return RasterLayer(scene.expand_dims(time=times), "B04")


def test_rasters_with_disjoint_dates_can_be_compared(scene):
    march = date_scene(scene, "2024-03-05")
    april = date_scene(scene, "2024-04-05")
    timeless = RasterLayer(scene, "B04")
    viewer = Explorer(layers=[march, april, timeless], basemap="None")
    try:
        assert viewer.visible_rasters() == [march, april, timeless]

        viewer.compare_with(april)
        assert viewer.visible_rasters() == [march, april]
        assert march.time == np.datetime64("2024-03-05")
        assert april.time == np.datetime64("2024-04-05")

        april.visible = False
        assert viewer.visible_rasters() == [march, timeless]
    finally:
        viewer.close()


def test_snapshot_uses_visibility_and_comparison(scene):
    first = RasterLayer(scene, band="B04")
    second = RasterLayer(scene * 2, band="B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    try:
        viewer.compare_with(second)
        assert viewer.visible_rasters() == [first, second]
        viewer.comparison.position = 35

        snapshot = viewer.snapshot()
        left, right = snapshot.traverse(lambda element: element, [hv.Image])
        assert left.vdims[0].name == "B04"
        assert right.vdims[0].name == "B03"
        west, _, split, _ = left.bounds.lbrt()
        start, _, east, _ = right.bounds.lbrt()
        assert split == pytest.approx(start, abs=1e-6)
        assert split - west < east - split

        first.visible = False
        second.visible = False
        assert viewer.visible_rasters() == []
        assert not viewer.snapshot().traverse(lambda element: element, [hv.Image])
    finally:
        viewer.close()
    with pytest.raises(RuntimeError, match="closed"):
        viewer.snapshot()


def test_dragging_the_divider_keeps_the_same_map_and_reads_no_pixels(monthly, fields):
    first = RasterLayer(monthly.chunk({"x": 32}) * 2, "B04")
    last = first.copy()
    last.time = last.times[-1]
    viewer = Explorer(layers=[first, last, VectorLayer(fields)], basemap="None")
    try:
        viewer.compare_with(last)
        root = viewer.__panel__().get_root()
        swipe = viewer.map.swipe
        drawing = root.select_one({"type": PolyDrawTool})
        assert isinstance(drawing, PolyDrawTool)

        tasks = []
        with Callback(pretask=lambda key, *args: tasks.append(key)):
            for position in (25, 60, 90):
                swipe.value = position
                assert viewer.comparison.position == position
            viewer.comparison.position = 45

        assert not tasks
        assert swipe.value == 45
        assert root.select_one({"type": PolyDrawTool}) is drawing
        assert first.time == first.times[0]
        assert last.time == first.times[-1]
    finally:
        viewer.close()


def test_only_a_catalog_table_opens_rasters(catalog):
    footprints = catalog.gs.explore(basemap="None")
    items = catalog.stac.explore(basemap="None")

    assert footprints.tables["Features"].is_catalog is False
    assert items.tables["Items"].is_catalog is True
    footprints.close()
    items.close()


def test_a_map_click_charts_each_dated_band_over_time(monthly, scene):
    viewer = Explorer(layers=[RasterLayer(monthly), RasterLayer(scene)], basemap="None")
    box = viewer.layers[0].bbox
    try:
        viewer.__panel__()
        viewer.map.tap.event(x=(box.left + box.right) / 2, y=(box.bottom + box.top) / 2)

        assert viewer.page.footer.chart is not None
        chart = viewer.page.footer.chart.pane.object
        labels = [curve.label for curve in chart if isinstance(curve, hv.Curve)]
        assert labels == ["", "RGB · B04", "RGB · B03", "RGB · B02"]
        assert any(isinstance(element, hv.VLine) for element in chart)
    finally:
        viewer.close()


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

        viewer.compare_with(second)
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
        viewer.compare_with(first)
        viewer.comparison.position = 40

        copied = viewer.copy()
        assert copied.active_layer is copied.layers[1]
        assert copied.active_layer is not second
        assert copied.active_layer.time == second.time
        assert copied.comparison.position == 40
        assert copied.comparison.pair == (copied.layers[1], copied.layers[0])

        copied.active_layer.time = second.times[-1]
        copied.comparison.position = 80
        copied.comparison.clear()
        assert viewer.comparison.position == 40
        assert viewer.visible_rasters() == [second, first]
        assert second.time == np.datetime64("2024-04-05")
    finally:
        if copied is not None:
            copied.close()
        viewer.close()


def test_footer_tracks_the_first_and_last_dated_raster(scene, monthly):
    viewer = scene.gs.explore(basemap="None")
    try:
        viewer.__panel__().get_root()
        assert not viewer.page.footer.tabs.objects

        dated = RasterLayer(monthly, "B03")
        viewer.add(dated)
        assert len(viewer.page.footer.tabs) == 1
        assert viewer.page.footer.chart is not None

        viewer.remove(dated)
        assert not viewer.page.footer.tabs.objects
        assert viewer.page.footer.chart is None
    finally:
        viewer.close()


def test_copy_restores_a_footer_tab_only_while_it_exists(fields, monthly):
    viewer = Explorer(layers=[RasterLayer(monthly)], tables={"Fields": fields})
    viewer.page.footer.tabs.active = 1
    copied = viewer.copy()
    try:
        copied.remove(copied.layers[0])
        copied.__panel__()

        assert copied.page.footer.tabs.active == 0
        assert len(copied.page.footer.tabs) == 1
        assert viewer.page.footer.tabs.active == 1
    finally:
        viewer.close()
        copied.close()
