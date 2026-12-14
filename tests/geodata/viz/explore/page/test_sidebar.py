"""Layer navigation and style controls in the Explorer sidebar."""

import panel as pn

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.layers.vector import VectorLayer
from geosave.geodata.viz.explore.page.comparison import create_comparison
from geosave.geodata.viz.explore.page.sidebar import LayerDetails, LayerList


def test_footprint_controls_survive_clearing_the_selection(fields):
    viewer = fields.gs.explore(basemap="None")
    details = LayerDetails(viewer)
    try:
        table = viewer.tables["Features"]
        table.selection = [0]
        (color,) = details.view_style().select(pn.ui.ColorPicker)
        assert isinstance(color, pn.ui.ColorPicker)
        color.value = "#112233"

        table.selection = []
        assert not details.view_style().select(pn.ui.ColorPicker)

        table.selection = [1]
        (current,) = details.view_style().select(pn.ui.ColorPicker)
        assert isinstance(current, pn.ui.ColorPicker)
        assert current.value == "#112233"
        assert table.footprints.color == "#112233"
    finally:
        details.release()
        viewer.close()


def test_legend_updates_when_stretch_changes_but_limits_stay_the_same(scene):
    scene.B04.values[:] = 50
    layer = RasterLayer(scene, band="B04")
    viewer = Explorer(layers=[layer], basemap="None")
    details = LayerDetails(viewer)
    try:
        viewer.map.pane.get_root()
        (legend,) = details.view_style().select(pn.ui.HTML)
        assert isinstance(legend, pn.ui.HTML)
        assert "2–98% stretch" in legend.object

        limits = layer.fitted_clim
        layer.stretch_percentiles = (10, 90)
        assert layer.fitted_clim == limits
        assert "10–90% stretch" in legend.object
    finally:
        details.release()
        viewer.close()


def test_contrast_controls_follow_the_band_kind(scene):
    layer = RasterLayer(scene)
    viewer = Explorer(layers=[layer], basemap="None")
    details = LayerDetails(viewer)
    try:
        style = details.view_style()
        (colormap,) = [
            widget
            for widget in style.select()
            if isinstance(widget, pn.ui.Select) and widget.label == "Colormap"
        ]
        (stretch,) = style.select(pn.ui.RangeSlider)
        (advanced,) = style.select(pn.ui.Card)

        assert layer.is_rgb
        assert not colormap.visible and stretch.visible and advanced.visible

        layer.band = "B04"
        assert colormap.visible and stretch.visible and advanced.visible

        layer.band = "cover"
        assert not colormap.visible and not stretch.visible and not advanced.visible
    finally:
        details.release()
        viewer.close()


def test_menu_tracks_the_selected_layer_across_renames_and_removals(scene, fields):
    first = RasterLayer(scene, name="Scene")
    second = RasterLayer(scene, name="Scene")
    vector = VectorLayer(fields, name="Fields")
    viewer = Explorer(layers=[first, vector, second], basemap="None")
    layers = LayerList(viewer)
    try:
        (menu,) = layers.__panel__().select(pn.ui.MenuList)
        assert isinstance(menu, pn.ui.MenuList)
        assert [entry["label"] for entry in menu.items] == [
            "Fields",
            "Scene (2)",
            "Scene",
        ]
        assert menu.active == (2,)

        menu.value = dict(menu.items[1])
        assert viewer.active_layer is second

        second.name = "Clouds"
        assert menu.value["label"] == "Clouds"
        viewer.remove(vector)
        assert menu.active == (0,)
        assert viewer.active_layer is second

        viewer.active_layer = first
        assert menu.active == (1,)
    finally:
        layers.release()
        viewer.close()


def test_compare_with_offers_only_other_visible_rasters(scene, fields):
    first = RasterLayer(scene, "B04")
    second = RasterLayer(scene, "B03")
    vector = VectorLayer(fields)
    viewer = Explorer(layers=[first, second, vector], basemap="None")
    try:
        controls = create_comparison(viewer)
        (selector,) = controls.select(pn.ui.AutocompleteInput)
        assert isinstance(selector, pn.ui.AutocompleteInput)
        assert selector.label == "Compare with"
        assert selector.options == {"B03": second}
        assert selector.value is None

        viewer.active_layer = vector
        assert not controls.visible
        viewer.active_layer = first
        second.visible = False
        assert not controls.visible

        second.visible = True
        assert controls.visible
        assert viewer.comparison.pair is None
        selector.value = second
        assert viewer.comparison.pair == (first, second)

        viewer.remove(second)
        assert not controls.visible
        assert not selector.options
        assert selector.value is None
    finally:
        viewer.close()


def test_pinned_sides_follow_renames_until_exit(scene):
    first = RasterLayer(scene, "B04", name="Scene")
    second = RasterLayer(scene, "B03", name="Scene")
    third = RasterLayer(scene, "B02", name="Blue")
    viewer = Explorer(layers=[first, second, third], basemap="None")
    layers = LayerList(viewer)
    try:
        controls = create_comparison(viewer)
        controls.get_root()
        (menu,) = layers.__panel__().select(pn.ui.MenuList)
        assert isinstance(menu, pn.ui.MenuList)
        (selector,) = controls.select(pn.ui.AutocompleteInput)
        assert isinstance(selector, pn.ui.AutocompleteInput)
        assert selector.options == {"Scene (2)": second, "Blue": third}

        selector.value = second
        assert not controls.select(pn.ui.AutocompleteInput)
        assert menu.active == (2,)
        assert menu.items[2]["secondary"].startswith("Left · ")
        assert menu.items[1]["secondary"].startswith("Right · ")

        menu.value = dict(menu.items[0])
        second.name = "Green"
        assert viewer.active_layer is third
        assert viewer.comparison.pair == (first, second)
        assert menu.active == (0,)
        assert menu.items[1]["label"] == "Green"
        assert menu.items[1]["secondary"].startswith("Right · ")

        (button,) = controls.select(pn.ui.Button)
        assert isinstance(button, pn.ui.Button)
        assert button.label == "Exit comparison"
        button.clicks += 1
        assert viewer.comparison.pair is None
        assert viewer.active_layer is third
        assert selector.options == {"Scene": first, "Green": second}
        assert selector.value is None
        assert menu.items[2]["secondary"] == first.summary
        assert menu.items[1]["secondary"] == second.summary
    finally:
        layers.release()
        viewer.close()
