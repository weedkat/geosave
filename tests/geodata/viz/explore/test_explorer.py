from __future__ import annotations

from geosave.geodata.viz.explore.layers import create_layer


import pytest
import xarray as xr
from dask.callbacks import Callback

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers import RasterLayer

import holoviews as hv
import numpy as np
from bokeh.models import GlyphRenderer


@pytest.fixture
def checked_catalog(scene, fields):
    """A catalog with an already opened raster, independent of file I/O."""
    frame = fields.copy()
    frame["id"] = ["first", "second", "third"]
    frame["links"] = [[], [], []]
    frame["assets"] = [{}, {}, {}]
    frame["stac_extensions"] = [[], [], []]
    viewer = Explorer(catalogs={"Scenes": frame}, basemap="None")
    viewer.rasters.table.rasters = {0: RasterLayer(scene)}
    viewer.rasters.table.raster_rows = [0]
    yield viewer
    viewer.close()


def test_copied_catalog_ticks_open_rasters_independently_of_footprints(checked_catalog):
    viewer = checked_catalog
    copied = viewer.copy()
    try:
        assert copied.rasters.table.value["raster"].tolist() == [True, False, False]
        copied.rasters.table.selection = []
        assert copied.rasters.table.selection == []
        assert copied.rasters.table.raster_rows == [0]
        assert len(copied.layers) == 1
    finally:
        copied.close()
        viewer.close()


def test_closed_table_no_longer_changes_its_layer(fields):
    viewer = Explorer(tables={"Fields": fields}, basemap="None")
    table = viewer.vectors.table
    table.selection = [0]
    layer = viewer.layers[0]
    viewer.close()

    table.selection = []
    assert layer.footprint_rows == [0]
    assert viewer.vectors.table is None


def test_identify_uses_comparison_visibility_and_unique_labels(scene):
    first = RasterLayer(scene, name="scene")
    second = RasterLayer(scene * 2, name="scene")
    viewer = Explorer(
        layers=[create_layer(first), create_layer(second)], basemap="None"
    )
    x = (first.bbox.left + first.bbox.right) / 2
    y = (first.bbox.bottom + first.bbox.top) / 2
    try:
        viewer.map._identify(x=x, y=y)
        assert set(viewer.map.clicked_values) == {"scene", "scene (2)"}
        viewer.comparison.enabled = True
        viewer.map._identify(x=x, y=y)
        assert list(viewer.map.clicked_values) == ["scene"]
    finally:
        viewer.close()


def test_identify_does_not_read_rasters_outside_the_date_period(monthly):
    import pandas as pd
    from dask.callbacks import Callback

    viewer = Explorer(
        layers=[
            create_layer(monthly.isel(time=[0]).chunk()),
            create_layer(monthly.isel(time=[1])),
        ],
        basemap="None",
    )
    first = viewer.layers[0]
    viewer.period = pd.Period("2024-04", freq="M")
    tasks = []
    try:
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            viewer.map._identify(
                x=(first.bbox.left + first.bbox.right) / 2,
                y=(first.bbox.bottom + first.bbox.top) / 2,
            )
        assert tasks == []
        assert len(viewer.map.clicked_values) == 1
    finally:
        viewer.close()


@pytest.mark.parametrize("action", ["supersede", "close"])
@pytest.mark.parametrize("fails", [True, False])
def test_obsolete_catalog_result_does_not_change_selection(
    checked_catalog, monkeypatch, action, fails
):
    import asyncio
    import panel as pn

    viewer = checked_catalog
    layer = viewer.rasters.table
    queued = []
    started = asyncio.Event()
    finish = asyncio.Event()
    raster_data = layer.rasters[0].data

    async def fail(*_):
        started.set()
        await finish.wait()
        if fails:
            raise OSError("obsolete failure")
        return {1: RasterLayer(raster_data)}

    monkeypatch.setattr(asyncio, "to_thread", fail)
    monkeypatch.setattr(pn.state, "execute", queued.append)

    async def exercise():
        layer.raster_rows = [0, 1]
        task = asyncio.create_task(queued.pop()())
        await asyncio.wait_for(started.wait(), 5)
        updates = []
        viewer.rasters.table.param.watch(lambda event: updates.append(event), "value")
        if action == "supersede":
            layer.raster_rows = [0, 2]
        elif action == "remove":
            viewer.remove(layer)
        else:
            viewer.close()
            assert updates == []
        expected = list(layer.raster_rows)
        finish.set()
        await task
        assert layer.raster_rows == expected
        assert layer.error == ""
        assert list(layer.rasters) == [0]
        if action == "remove":
            viewer.add(layer)
            assert layer.raster_rows == [0]

    try:
        asyncio.run(exercise())
    finally:
        finish.set()
        viewer.close()


@pytest.mark.skip(reason="catalog raster loading is being rebuilt")
def test_catalog_filter_sort_pagination_keep_row_identity(catalog):
    import odc.stac

    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    table = viewer.rasters.table
    table.page_size = 1
    table.sorters = [{"field": "id", "dir": "desc"}]
    table.page = 2
    table.filters = [{"field": "id", "type": "=", "value": catalog.iloc[2]["id"]}]
    viewer.rasters.table.raster_rows = [2]
    (parsed,) = odc.stac.parse_items([catalog.iloc[2].stac.to_item()])
    expected = catalog.iloc[[2]].gs.to_dataset(parsed.geoboxes()[0])
    xr.testing.assert_equal(viewer.layers[-1].data.B04, expected.B04)
    table.filters = []
    assert table.value["raster"].tolist() == [False, False, True]
    viewer.rasters.table.raster_rows = []
    assert len(viewer.layers) == 0
    viewer.close()


def test_opacity_and_vector_style_do_not_compute_other_rasters(scene, fields):
    viewer = Explorer(
        layers=[
            create_layer(scene.chunk({"y": 16, "x": 16}) * 2),
            create_layer(fields),
        ],
        basemap="None",
    )
    viewer.map.pane.get_root()
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        viewer.layers[1].column = "area"
        viewer.layers[0].visible = False
        viewer.layers[0].alpha = 0.2
    assert tasks == []
    viewer.close()


def test_static_and_explorer_backends_in_both_orders(scene):
    import holoviews as hv

    for static_first in [True, False]:
        if static_first:
            figure = scene.gs.plot("B04")
            assert hv.render(figure, backend="matplotlib") is not None
        viewer = scene.gs.explore(basemap="None")
        viewer.map.pane.get_root()
        figure = scene.gs.plot("B04")
        assert hv.render(figure, backend="matplotlib") is not None
        viewer.layers[0].band = "B04"
        viewer.map.pane.get_root()
        viewer.close()


@pytest.mark.skip(reason="catalog raster loading is being rebuilt")
def test_composed_catalog_retains_ownership_and_independent_settings(scene, catalog):
    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    viewer.rasters.table.raster_rows = [0]
    opened = viewer.layers[-1]
    opened.alpha = 0.4
    composed = viewer * RasterLayer(scene)
    copied = composed.layers[1]
    assert copied is not opened and copied.alpha == 0.4
    composed.rasters.table.raster_rows = []
    assert copied not in composed.layers
    assert opened in viewer.layers
    assert viewer.rasters.table.raster_rows == [0]
    composed.close()
    viewer.close()


def test_removed_raster_does_not_execute_on_later_controls_or_view(scene, fields):
    layer = RasterLayer(scene.chunk({"y": 16, "x": 16}) * 2)
    viewer = Explorer(
        layers=[create_layer(layer), create_layer(fields)], basemap="None"
    )
    viewer.map.pane.get_root()
    viewer.remove(layer)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        layer.band = "B03"
        viewer.map.ranges.event(x_range=(0, 1000), y_range=(0, 1000))
    assert tasks == []
    viewer.close()


def test_catalog_open_failure_preserves_selection_and_existing_layers(
    catalog, fields, monkeypatch
):
    viewer = Explorer(
        tables={"Fields": fields}, catalogs={"Scenes": catalog}, basemap="None"
    )
    scenes = viewer.rasters.tables["Scenes"]

    def fail(*args, **kwargs):
        raise OSError("unavailable file")

    # The native row reader owns the error; the explorer keeps its last successful selection.
    monkeypatch.setattr(type(catalog.iloc[0].stac), "to_item", fail)
    scenes.raster_rows = [0]
    assert len(viewer.layers) == 0
    assert scenes.raster_rows == []
    assert "unavailable file" in viewer.status.object
    viewer.close()


def test_class_legend_without_colors_is_visible(scene):
    data = scene[["cover"]].copy()
    data["cover"] = data.cover.gs.write_flags({0: "water", 1: "trees"})
    layer = RasterLayer(data)
    assert set(layer.swatches) == {"water", "trees"}
    assert data.cover.gs.flags.color_hints is None
    plot = layer.draw(None).values()[0]
    assert plot.dimension_values(plot.vdims[-1]).max() == 1


@pytest.mark.skip(reason="catalog raster loading is being rebuilt")
def test_date_filters_keep_checked_row_identity_and_raster_time(monthly, catalog):
    from datetime import date

    viewer = Explorer(
        layers=[RasterLayer(monthly)], catalogs={"Scenes": catalog}, basemap="None"
    )
    raster = viewer.layers[0]
    vector = viewer.rasters.table.footprints
    table = viewer.rasters.table
    table.raster_rows = [1]
    opened = viewer.layers[-1]
    vector.period = (date(2024, 4, 1), date(2024, 4, 30))
    assert vector.shown_rows == [1]
    assert table.raster_rows == [1]
    raster.time = monthly.time.values[-1]
    assert raster.select_shown_bands().B04.equals(monthly.B04.isel(time=-1))
    vector.period = (date(2024, 5, 1), date(2024, 5, 5))
    assert vector.shown_rows == [2]
    assert opened in viewer.layers
    table.raster_rows = []
    assert opened not in viewer.layers
    viewer.close()


def test_map_identification_reads_values_and_selects_vector(scene, fields):
    viewer = Explorer(
        layers=[create_layer(scene), create_layer(fields)], basemap="None"
    )
    vector = viewer.layers[-1]
    point = vector.frame.geometry.iloc[0].centroid
    viewer.map._identify(x=point.x, y=point.y)
    assert vector.picked_rows == [0]
    assert "rice" in str(viewer.map.clicked_values)
    assert "B04" in str(viewer.map.clicked_values)
    viewer.close()


def test_hidden_raster_does_not_execute_dask_on_pan(scene, fields):
    raster = RasterLayer(scene.chunk({"x": 16, "y": 16}) * 2)
    raster.visible = False
    viewer = Explorer(
        layers=[create_layer(fields), create_layer(raster)], basemap="None"
    )
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        viewer.map.pane.get_root()
        box = raster.bbox
        viewer.zoom(box)
    assert tasks == []
    viewer.close()


def test_zoom_updates_the_rendered_map_ranges(scene, fields):
    from bokeh.models import Plot

    from geosave.geodata.viz.explore.mercator import frame_bbox

    viewer = Explorer(
        layers=[create_layer(scene), create_layer(fields)], basemap="None"
    )
    root = viewer.map.pane.get_root()
    figure = root.select_one({"type": Plot})
    extent = frame_bbox(viewer.layers[1].bbox)
    viewer.zoom(viewer.layers[1].bbox)
    assert (figure.x_range.start, figure.x_range.end) == pytest.approx(
        (extent.left, extent.right), rel=0, abs=1e-6
    )
    assert (figure.y_range.start, figure.y_range.end) == pytest.approx(
        (extent.bottom, extent.top), rel=0, abs=1e-6
    )
    assert root.select_one({"type": Plot}) is figure
    viewer.close()


@pytest.mark.parametrize("display", ["RGB", "B04"])
def test_contrast_changes_reuse_visible_pixels(scene, display):
    import numpy as np

    viewer = Explorer(
        layers=[create_layer(scene.chunk({"x": 16, "y": 16}) * 2)], basemap="None"
    )
    layer = viewer.layers[0]
    layer.band = display
    root = viewer.map.pane.get_root()
    renderer = next(
        value
        for value in root.select({"type": GlyphRenderer})
        if "image" in value.data_source.data
    )
    pixels = renderer.data_source.data["image"][0].copy()
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        layer.stretch_percentiles = (10, 90)
        layer.clim = (0.2, 0.8)
    assert tasks == []
    if display == "RGB":
        assert not np.array_equal(pixels, renderer.data_source.data["image"][0])
    else:
        assert renderer.glyph.color_mapper.low == 0.2
        assert renderer.glyph.color_mapper.high == 0.8
    viewer.close()


def test_region_joins_drawn_boxes_and_polygons_in_wgs84(scene):
    from odc.geo.geom import box

    viewer = Explorer(layers=[create_layer(scene)], basemap="None")
    session = viewer._create_session()
    assert viewer.region is None

    session.map.pane.get_root()
    boxes, polygons = session.map.region.sources_per_figure[0]
    area = box(500_000, 9_000_000, 500_640, 9_000_640, "EPSG:32749")
    left, bottom, right, top = area.to_crs("EPSG:3857").boundingbox
    boxes.data = {"left": [left], "bottom": [bottom], "right": [right], "top": [top]}
    polygons.data = {"xs": [[left, right, right]], "ys": [[bottom, bottom, top]]}

    region = viewer.region
    assert region is not None
    assert region.crs == "EPSG:4326"
    assert region.to_crs("EPSG:32749").area == pytest.approx(area.area, rel=1e-3)
    assert scene.gs.crop(region, mask=False).sizes == scene.sizes
    viewer.close()


def test_comparison_shows_one_chosen_raster(scene, monthly):
    viewer = Explorer(
        layers=[create_layer(scene), create_layer(monthly)], basemap="None"
    )
    first, second = viewer.layers
    comparison = viewer.comparison

    assert list(comparison.rasters.values()) == [first, second]
    assert (comparison.left, comparison.right) == (first, second)

    comparison.enabled = True
    comparison.side = "right"
    assert comparison.shown_raster is second

    viewer.remove(second)
    assert comparison.enabled is False
    assert comparison.left is first
    viewer.close()


def date_scene(scene, *dates):
    """The scene on each date, as one layer."""
    import numpy as np

    times = np.array(dates, dtype="datetime64[ns]")
    return RasterLayer(scene.expand_dims(time=times), "B04")


def test_periods_are_the_months_of_switched_on_layers(scene):
    import pandas as pd

    viewer = Explorer(
        layers=[
            create_layer(date_scene(scene, "2024-03-05")),
            create_layer(date_scene(scene, "2024-04-05")),
            create_layer(date_scene(scene, "2024-05-05")),
        ],
        basemap="None",
    )

    assert viewer.param.period.objects == [
        pd.Period("2024-03", "M"),
        pd.Period("2024-04", "M"),
        pd.Period("2024-05", "M"),
    ]
    viewer.close()


def test_each_period_draws_only_layers_with_a_date_in_it(scene):
    import pandas as pd

    march = date_scene(scene, "2024-03-05")
    april = date_scene(scene, "2024-04-05")
    timeless = RasterLayer(scene, "B04")
    viewer = Explorer(
        layers=[create_layer(march), create_layer(april), create_layer(timeless)],
        basemap="None",
    )

    viewer.period = pd.Period("2024-04", "M")

    assert viewer.select_drawn_rasters() == [april, timeless]
    viewer.close()


def test_hiding_a_layer_drops_its_periods(scene):
    march = date_scene(scene, "2024-03-05")
    viewer = Explorer(
        layers=[create_layer(march), create_layer(date_scene(scene, "2024-04-05"))],
        basemap="None",
    )

    march.visible = False

    assert len(viewer.param.period.objects) == 1
    viewer.close()


def test_select_time_takes_the_last_date_in_the_period(scene):
    import numpy as np
    import pandas as pd

    layer = date_scene(scene, "2024-01-05", "2024-01-20", "2024-02-03")

    assert layer.select_time(pd.Period("2024-01", "M")) == np.datetime64("2024-01-20")
    assert layer.select_time(pd.Period("2024-03", "M")) is None


def test_date_slider_survives_its_last_dated_raster_leaving(scene):
    import panel as pn

    march = date_scene(scene, "2024-03-05")
    viewer = Explorer(
        layers=[create_layer(march), create_layer(RasterLayer(scene, "B04"))],
        basemap="None",
    )
    slider = pn.ui.DiscreteSlider.from_param(viewer.param.period)
    slider.get_root()

    march.visible = False

    assert viewer.period_count == 0
    assert viewer.select_drawn_rasters() == [viewer.layers[1]]
    viewer.close()


def test_initial_period_synchronizes_a_preconfigured_raster(monthly):
    layer = RasterLayer(monthly)
    layer.time = layer.times[-1]
    viewer = Explorer(layers=[create_layer(layer)], basemap="None")
    try:
        assert layer.time == layer.select_time(viewer.period)
    finally:
        viewer.close()


def test_tables_start_unselected_and_keep_selection_when_switching(fields):
    viewer = Explorer(tables={"First": fields, "Second": fields}, basemap="None")
    try:
        assert viewer.layers == []
        first = viewer.vectors.table
        first.selection = [1]
        assert viewer.layers[0].footprint_rows == [1]

        viewer.vectors._tabs.active = 1
        second = viewer.vectors.table
        assert second.selection == []
        second.selection = [0]
        assert len(viewer.layers) == 2

        viewer.vectors._tabs.active = 0
        assert viewer.vectors.table is first
        assert first.selection == [1]
        first.footprints.column = "crop"
        first.footprints.alpha = 0.2
        copied = viewer.copy()
        try:
            assert copied.vectors.table.selection == [1]
            assert copied.vectors.table.footprints.column == "crop"
            assert copied.vectors.table.footprints.alpha == 0.2
            copied.vectors.table.selection = []
            assert first.selection == [1]
        finally:
            copied.close()

        viewer.remove(viewer.layers[0])
        assert first.selection == []
        assert second.selection == [0]
    finally:
        viewer.close()


def test_snapshot_uses_visibility_and_comparison(scene):
    first = RasterLayer(scene, band="B04")
    second = RasterLayer(scene * 2, band="B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    try:
        viewer.comparison.enabled = True
        snapshot = viewer.snapshot()
        images = snapshot.traverse(lambda element: element, [hv.Image])
        assert len(images) == 1
        assert images[0].vdims[0].name == "B04"
        first.visible = False
        second.visible = False
        assert not viewer.snapshot().traverse(lambda element: element, [hv.Image])
    finally:
        viewer.close()
    with pytest.raises(RuntimeError, match="closed"):
        viewer.snapshot()


def test_snapshot_keeps_selected_date(monthly):
    import pandas as pd

    viewer = Explorer(layers=[RasterLayer(monthly, band="B04")], basemap="None")
    try:
        viewer.period = pd.Period("2024-04", freq="M")
        snapshot = viewer.snapshot()
        image = snapshot.traverse(lambda element: element, [hv.Image])[0]
        april = image.dimension_values("B04", flat=False).copy()
        viewer.period = pd.Period("2024-05", freq="M")
        may = viewer.snapshot().traverse(lambda element: element, [hv.Image])[0]
        np.testing.assert_allclose(
            may.dimension_values("B04", flat=False), april * 1.5, rtol=1e-6
        )
        np.testing.assert_array_equal(image.dimension_values("B04", flat=False), april)
    finally:
        viewer.close()


def test_only_a_catalog_table_opens_rasters(catalog):
    footprints = catalog.gs.explore(basemap="None")
    items = catalog.stac.explore(basemap="None")

    assert footprints.vectors.table.has_rasters is False
    assert items.rasters.table.has_rasters is True
    footprints.close()
    items.close()


def test_a_plain_table_cannot_be_explored_as_a_catalog(fields):
    from geosave.geodata.errors import VectorValidationError

    with pytest.raises(VectorValidationError, match="which STAC Items need"):
        fields.stac.explore(basemap="None")


def test_tables_and_catalogs_share_one_namespace(catalog, fields):
    with pytest.raises(ValueError, match="unique"):
        Explorer(tables={"Scenes": fields}, catalogs={"Scenes": catalog})
