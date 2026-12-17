"""Layer navigation and style controls in the Explorer sidebar."""

import panel as pn

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.layers.vector import VectorLayer
from geosave.geodata.viz.explore.page.inspector import Inspector
from geosave.geodata.viz.explore.page.sidebar import LayerList


def test_footprint_controls_survive_clearing_the_selection(fields):
    viewer = fields.gs.explore(basemap="None")
    workspace = LayerList(viewer)
    try:
        table = viewer.tables["Features"]
        table.selection = [0]
        (color,) = workspace.settings(viewer.active_layer).select(pn.ui.ColorPicker)
        assert isinstance(color, pn.ui.ColorPicker)
        color.value = "#112233"

        table.selection = []
        assert not workspace.settings(viewer.active_layer).select(pn.ui.ColorPicker)

        table.selection = [1]
        (current,) = workspace.settings(viewer.active_layer).select(pn.ui.ColorPicker)
        assert isinstance(current, pn.ui.ColorPicker)
        assert current.value == "#112233"
        assert table.footprints is not None
        assert table.footprints.color == "#112233"
    finally:
        workspace.release()
        viewer.close()


def test_legend_updates_when_stretch_changes_but_limits_stay_the_same(scene):
    scene.B04.values[:] = 50
    layer = RasterLayer(scene, band="B04")
    viewer = Explorer(layers=[layer], basemap="None")
    inspector = Inspector(viewer)
    try:
        viewer.map.pane.get_root()
        inspector.tabs.active = 1
        legend = inspector.detail
        assert isinstance(legend, pn.ui.HTML)
        assert "2–98% stretch" in legend.object

        limits = layer.fitted_clim
        layer.stretch_percentiles = (10, 90)
        assert layer.fitted_clim == limits
        assert "10–90% stretch" in legend.object
    finally:
        inspector.release()
        viewer.close()


def test_contrast_controls_follow_the_band_kind(scene):
    layer = RasterLayer(scene)
    viewer = Explorer(layers=[layer], basemap="None")
    workspace = LayerList(viewer)
    try:
        style = workspace.settings(viewer.active_layer)
        (colormap,) = [
            widget
            for widget in style.select()
            if isinstance(widget, pn.ui.Select) and widget.label == "Colormap"
        ]
        (stretch,) = style.select(pn.ui.RangeSlider)
        (advanced,) = style.select(pn.ui.TupleInput)

        assert layer.is_rgb
        assert not colormap.visible and stretch.visible and advanced.visible

        layer.band = "B04"
        assert colormap.visible and stretch.visible and advanced.visible

        layer.band = "cover"
        assert not colormap.visible and not stretch.visible and not advanced.visible
    finally:
        workspace.release()
        viewer.close()


def test_menu_tracks_the_selected_layer_across_renames_and_removals(scene, fields):
    first = RasterLayer(scene, name="Scene")
    second = RasterLayer(scene, name="Scene")
    vector = VectorLayer(fields, name="Fields")
    viewer = Explorer(layers=[first, vector, second], basemap="None")
    layers = LayerList(viewer)
    try:
        tree = layers.tree
        assert [entry["label"] for entry in tree.layers] == [
            "Fields",
            "Scene (2)",
            "Scene",
        ]
        assert tree.current == tree.layers[2]["id"]

        key = tree.layers[1]["id"]
        tree._handle_msg({"action": "select", "id": key})
        assert viewer.active_layer is second

        second.name = "Clouds"
        assert tree.layers[1]["label"] == "Clouds"
        viewer.remove(vector)
        assert tree.current == tree.layers[0]["id"] == key
        assert viewer.active_layer is second

        viewer.active_layer = first
        assert tree.current == tree.layers[1]["id"]
    finally:
        layers.release()
        viewer.close()


def test_workspace_reads_collection_titles_after_geoparquet_round_trip(
    tmp_path, catalog
):
    import geosave as gs
    from tests.geodata.conftest import create_test_collection

    first = create_test_collection("a", description="Forested ridges", title="Ridges")
    second = create_test_collection("b", description="Other districts")
    items = catalog.stac.to_items()
    for index, item in enumerate(items):
        item.collection_id = "a" if index % 2 == 0 else "b"
    rows = gs.stac.create_catalog(items, collections=[first, second])
    path = rows.stac.to_geoparquet(tmp_path / "regions.parquet")
    viewer = Explorer(catalogs={"Survey": gs.open_vector(path)}, basemap="None")
    try:
        tree = viewer.page.layer_list.tree
        assert tree.layers == []
        table = viewer.tables["Survey"]
        table.selection = [0, 2, 1]
        groups = {entry["label"]: entry["members"] for entry in tree.layers}
        assert [item["row"] for item in groups["Ridges"]] == [0, 2]
        assert [item["row"] for item in groups["b"]] == [1]
        table.selection = []
        assert tree.layers == []
    finally:
        viewer.close()
