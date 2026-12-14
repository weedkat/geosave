def test_composed_tables_keep_their_own_footprint_selections(fields, catalog):
    features = fields.gs.explore(basemap="None")
    items = catalog.stac.explore(basemap="None")
    features.tables["Features"].selection = [1]
    items.tables["Items"].selection = [0, 2]

    viewer = items * features
    try:
        assert list(viewer.tables) == ["Features", "Items"]
        fields_table = viewer.tables["Features"]
        items_table = viewer.tables["Items"]
        assert viewer.layers == [fields_table.footprints, items_table.footprints]
        assert fields_table.footprints.footprint_rows == [1]
        assert items_table.footprints.footprint_rows == [0, 2]

        viewer.remove(items_table.footprints)

        assert items_table.selection == []
        assert items_table.footprints.footprint_rows == []
        assert viewer.layers == [fields_table.footprints]
        assert items.tables["Items"].selection == [0, 2]
    finally:
        viewer.close()
        items.close()
        features.close()


def test_copied_table_keeps_independent_filters_and_presentation(fields):
    viewer = fields.gs.explore(color="#123456", basemap="None")
    table = viewer.tables["Features"]
    table.footprints.name = "Crops"
    table.filters = [{"field": "crop", "type": "=", "value": "rice"}]
    table.sorters = [{"field": "area", "dir": "desc"}]
    table.page_size = 1
    table.page = 2
    table.selection = [2]

    copied = viewer.copy()
    try:
        other = copied.tables["Features"]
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
    viewer = catalog.stac.explore(basemap="None")
    try:
        table = viewer.tables["Items"]
        viewer.__panel__().get_root()
        assert table.footprints.footprint_rows == []

        table.selection = [0]
        assert table.footprints.footprint_rows == [0]
        table.selection = []
        assert table.footprints.footprint_rows == []
        assert table.value["id"].dtype == catalog["id"].dtype
    finally:
        viewer.close()
