import panel as pn

from geosave.geodata.viz.explore.layers.raster import RasterLayer


def test_catalog_checks_only_open_rasters_and_vector_checks_draw_features(
    fields, catalog
):
    features = fields.gs.explore(basemap="None")
    items = catalog.stac.explore(basemap="None")
    features.tables["Features"].selection = [1]
    items.tables["Items"].selection = [0, 2]

    viewer = items * features
    try:
        assert list(viewer.tables) == ["Features", "Items"]
        fields_table = viewer.tables["Features"]
        items_table = viewer.tables["Items"]
        assert items_table.footprints is None
        assert items_table.selection == [0, 2]
        (layer,) = viewer.visible_rasters()
        assert isinstance(layer, RasterLayer)
        assert viewer.layers == [fields_table.footprints, layer]

        viewer.remove(layer)
        assert items_table.selection == []
        assert fields_table.selection == [1]
        assert items.tables["Items"].selection == [0, 2]
    finally:
        viewer.close()
        items.close()
        features.close()


def test_copied_table_keeps_independent_filters_and_presentation(fields):
    viewer = fields.gs.explore(color="#123456", basemap="None")
    table = viewer.tables["Features"]
    assert table.footprints is not None
    table.footprints.name = "Crops"
    table.filters = [{"field": "crop", "type": "=", "value": "rice"}]
    table.sorters = [{"field": "area", "dir": "desc"}]
    table.page_size = 1
    table.page = 2
    table.selection = [2]

    copied = viewer.copy()
    try:
        other = copied.tables["Features"]
        assert other.footprints is not None
        assert other.footprints.name == "Crops"
        assert other.footprints.color == "#123456"
        assert other.current_view.index.tolist() == [2, 0]
        assert other.page_size == 1
        assert other.page == 2
        assert other.footprints.footprint_rows == [2]

        other.filters[0]["value"] = "palm"
        other.sorters[0]["dir"] = "asc"

        assert table.filters[0]["value"] == "rice"
        assert table.sorters[0]["dir"] == "desc"
    finally:
        copied.close()
        viewer.close()


def test_empty_footprints_preserve_arrow_table_columns(rgb_catalog):
    import geosave as gs

    catalog = gs.open_vector(rgb_catalog)
    viewer = catalog.gs.explore(basemap="None")
    try:
        table = viewer.tables["Features"]
        assert table.footprints is not None
        viewer.__panel__().get_root()
        assert table.footprints.footprint_rows == []

        table.selection = [0]
        assert table.footprints.footprint_rows == [0]
        table.selection = []
        assert table.footprints.footprint_rows == []
        assert table.value["id"].dtype == catalog["id"].dtype
    finally:
        viewer.close()


def test_reopening_a_table_keeps_its_own_filters_and_metadata(fields, catalog):
    import geosave as gs

    viewer = gs.Explorer(
        tables={"Fields": fields}, catalogs={"Items": catalog}, basemap="None"
    )
    try:
        items = viewer.tables["Items"]
        items.hidden_columns = [*items.hidden_columns, "id"]
        footer = viewer.page.footer
        footer.toggle.value = False
        footer.show_table("Items")
        assert footer.toggle.value

        def controls():
            return {
                widget.label: widget
                for widget in footer.__panel__().select()
                if isinstance(widget, pn.ui.Checkbox) and widget.visible
            }

        controls()["Filters"].value = True
        controls()["STAC metadata"].value = True
        assert items.hidden_columns == ["id"]

        footer.show_table("Fields")
        assert not controls()["Filters"].value
        footer.show_table("Items")
        assert controls()["Filters"].value
        controls()["STAC metadata"].value = False
        assert set(items.hidden_columns) == {"id", "type", "stac_version"}
    finally:
        viewer.close()


def test_column_filters_intersect_and_keep_hidden_checks(fields):
    viewer = fields.gs.explore(basemap="None")
    try:
        table = viewer.tables["Features"]
        table.selection = [0, 1, 2]
        table.sorters = [{"field": "area", "dir": "desc"}]
        crop = {"field": "crop", "type": "like", "value": "RI"}
        table.filters = [crop]
        assert table.current_view.index.tolist() == [2, 0]
        assert table.footprints.shown_rows == [2, 0]
        assert table.selection == [0, 1, 2]
        # Editing the visible checks preserves row 1, hidden by the filter.
        table.selection = [0]
        assert set(table.selection) == {0, 1}
        assert set(table.footprints.footprint_rows) == {0, 1}
        table.filters = [crop, {"field": "area", "type": "=", "value": 3}]
        assert table.footprints.shown_rows == [2]
        # Tabulator reports a global clear on a header click when rows
        # outside this view are checked. The visible row should be added.
        table.selection = []
        assert set(table.selection) == {0, 1, 2}
        table.selection = []
        assert set(table.selection) == {0, 1}
        table.filters = [{"field": "crop", "type": "like", "value": "."}]
        assert table.current_view.empty
        assert table.footprints.shown_rows == []
        table.filters = []
        assert set(table.footprints.shown_rows) == {0, 1, 2}
        assert set(table.selection) == {0, 1}
    finally:
        viewer.close()
