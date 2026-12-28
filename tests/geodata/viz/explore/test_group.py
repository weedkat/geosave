"""The same catalog controls drive the notebook and the served map."""

import numpy as np
import pytest
from bokeh.models import GlyphRenderer, Image, MultiPolygons, Plot
from dask.callbacks import Callback

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.group import RasterGroup


def test_unnamed_collection_uses_classification_metadata_instead_of_asset_key(
    scene, tmp_path
):
    import geosave as gs

    labels = scene.cover.rename("class_id").assign_coords(
        time=np.datetime64("2025-08-21")
    )
    item = gs.stac.StacItem.from_da(labels, save_to=tmp_path)
    catalog = gs.stac.create_catalog([item])
    viewer = Explorer(catalogs={"Items": catalog, "Survey": catalog})
    try:
        for table in viewer.tables.values():
            table.selection = [0]
        assert [layer.name for layer in viewer.layers] == ["Classification", "Survey"]
    finally:
        viewer.close()


def test_opening_a_group_keeps_polygon_outlines_above_the_raster(catalog, fields):
    viewer = Explorer(
        tables={"Fields": fields}, catalogs={"Items": catalog}, basemap="None"
    )
    try:
        viewer.tables["Fields"].selection = [0]
        plot = viewer.map.pane.get_root().select_one({"type": Plot})
        assert isinstance(plot, Plot)
        viewer.tables["Items"].selection = [0, 1]
        group = viewer.active_layer
        assert isinstance(group, RasterGroup)

        def check_order():
            visible = [
                r for r in plot.renderers if isinstance(r, GlyphRenderer) and r.visible
            ]
            image = next(r for r in visible if isinstance(r.glyph, Image))
            polygons = [r for r in visible if isinstance(r.glyph, MultiPolygons)]
            assert polygons
            for area in polygons:
                assert area.level == "annotation" or visible.index(
                    area
                ) > visible.index(image)

        check_order()
        group.clip_to(fields.iloc[[0]], name="Field")
        check_order()
        group.clear_clip()
        check_order()
    finally:
        viewer.close()


@pytest.fixture
def biomass_items(tmp_path):
    import geosave as gs
    from tests.conftest import build_dataarray
    from tests.geodata.viz.conftest import create_grid

    # The west Item wins one overlap and yields the other to its neighbour.
    # Two days later the eastern tile has twice its original density.
    tiles = [
        ("2025-08-21T02:12:00", "morning", 0, [[0, -9999], [8, 10]]),
        ("2025-08-21T02:12:12", "morning", 1, [[20, 20], [20, 20]]),
        ("2025-08-21T04:12:00", "afternoon", 2, [[20, 20], [20, 20]]),
        ("2025-08-23T02:12:00", "morning", 2, [[40, 40], [40, 40]]),
    ]
    items = []
    for index, (time, pass_id, column, values) in enumerate(tiles):
        pixels = np.array(values, dtype="int16")
        grid = create_grid(4)[:2, column : column + 2]
        band = build_dataarray(
            pixels, grid, dims=("y", "x"), nodata=-9999, time=np.datetime64(time)
        ).rename("agbd")
        band.attrs.update(units="Mg/ha", scale_factor=0.5)
        item = gs.stac.StacItem.from_da(
            band, format_id=f"tile-{index}", save_to=tmp_path
        )
        item.properties["pass_id"] = pass_id
        items.append(item)

    return gs.stac.create_catalog(items)


def test_daily_composite_fills_same_day_gaps_and_keeps_empty_days(
    biomass_items, fields
):
    viewer = Explorer(catalogs={"Items": biomass_items}, basemap="None")
    try:
        with Callback(pretask=lambda *_: pytest.fail("calendar setup read pixels")):
            viewer.tables["Items"].selection = [0, 1, 2, 3]
            group = viewer.active_layer
            assert isinstance(group, RasterGroup)
            group.clip_to(fields.iloc[[0]], name="Farm")
            assert group.name == "Raster"
            assert group.freq == "D"
            assert group.frames.chunks
            np.testing.assert_array_equal(
                group.times,
                np.arange("2025-08-21", "2025-08-24", dtype="datetime64[D]"),
            )
        np.testing.assert_allclose(
            group.frames.agbd.isel(time=0), [[0, 10, 10, 10], [4, 5, 10, 10]]
        )
        assert np.isnan(group.frames.agbd.isel(time=1)).all()

        series = group.biomass_series()
        np.testing.assert_array_equal(series.start, group.times)
        assert series.sources.tolist() == ["tile-0, tile-1, tile-2", "", "tile-3"]
        np.testing.assert_allclose(series["mean"], [59 / 8, np.nan, 20])
        np.testing.assert_allclose(series.coverage, [0.08, 0, 0.04])
        np.testing.assert_allclose(series.polygon_ha, [1, 1, 1])
    finally:
        viewer.close()


def test_monthly_mean_uses_pass_pixels_and_keeps_copies_independent(
    biomass_items, fields
):
    viewer = Explorer(catalogs={"Items": biomass_items}, basemap="None")
    try:
        with Callback(pretask=lambda *_: pytest.fail("navigating dates read pixels")):
            viewer.tables["Items"].selection = [0, 1, 2, 3]
            group = viewer.active_layer
            assert isinstance(group, RasterGroup)
            group.clip_to(fields.iloc[[0]], name="Farm")
            group.show_source(3)
            assert group.time == np.datetime64("2025-08-23")
            other = group.copy()
            assert other.time == group.time
            other.param.update(freq="MS", method="mean")
            assert other.frames.chunks
            assert other.time == np.datetime64("2025-08-01")
            assert group.time == np.datetime64("2025-08-23")
            assert group.freq == "D"
            assert group.method == "first"

        # Three passes cover column 2, while only two cover column 3.
        monthly = np.array([[0, 10, 40 / 3, 15], [4, 5, 40 / 3, 15]])
        np.testing.assert_allclose(other.frames.agbd.isel(time=0), monthly)
        series = other.biomass_series()
        np.testing.assert_array_equal(series.start, other.times)
        assert series.sources.tolist() == ["tile-0, tile-1, tile-2, tile-3"]
        np.testing.assert_allclose(series["mean"], [monthly.mean()])
        np.testing.assert_allclose(series.coverage, [0.08])
    finally:
        viewer.close()


def test_group_decodes_tiles_before_mosaicking_and_keeps_native_gaps(
    biomass_items, fields
):
    viewer = Explorer(catalogs={"Items": biomass_items}, basemap="None")
    try:
        with Callback(pretask=lambda *_: pytest.fail("grouping read pixels")):
            viewer.tables["Items"].selection = [2, 1, 0]
            group = viewer.active_layer
            assert isinstance(group, RasterGroup)
            group.freq = None
            group.clip_to(fields.iloc[[0]], name="Farm")
            group.name = "AGBD"
        assert viewer.layers == [group]
        assert group.data.chunks
        assert len(group.times) == 2
        np.testing.assert_allclose(
            group.data.agbd.isel(time=0),
            [[0, 10, 10, np.nan], [4, 5, 10, np.nan]],
        )

        group.clim = (1.0, 2.0)
        group.alpha = 0.1
        group.time = group.times[-1]
        series = group.biomass_series()
        assert series.sources.tolist() == ["tile-0, tile-1", "tile-2"]
        assert series.unit.tolist() == ["Mg/ha", "Mg/ha"]
        np.testing.assert_allclose(series["mean"], [39 / 6, 10])
        np.testing.assert_allclose(series.coverage, [0.06, 0.04])
    finally:
        viewer.close()


def test_group_retains_source_visibility_and_isolates_browser_edits(
    biomass_items, fields
):
    viewer = Explorer(catalogs={"Items": biomass_items}, tables={"Fields": fields})
    table = viewer.tables["Items"]
    table.selection = [2, 0]
    group = viewer.active_layer
    assert isinstance(group, RasterGroup)
    group.include_source(2, False)
    group.freq = None
    group.clip_to(fields.iloc[[0]], name="Farm")
    viewer.tables["Fields"].selection = [1]
    assert table.selection == [2, 0]
    assert viewer.active_layer is group
    assert group.excluded == [2]
    group.time = group.times[1]
    group.time = group.times[0]
    assert group.excluded == [2]

    copy = viewer.copy()
    try:
        other = copy.active_layer
        assert isinstance(other, RasterGroup)
        other.excluded = []
        other.time = other.times[1]
        assert other.biomass_series()["mean"].iloc[1] == 10
        other.clear_clip()
        assert group.clip is not None
        assert group.time == group.times[0]
        assert group.biomass_series().coverage.iloc[1] == 0
        assert np.isnan(group.biomass_series()["mean"].iloc[1])
    finally:
        copy.close()
        viewer.close()


def test_editing_checked_rows_keeps_settings_and_other_catalogs(biomass_items, fields):
    viewer = Explorer(
        catalogs={"Reference": biomass_items, "Density": biomass_items}, basemap="None"
    )
    try:
        viewer.tables["Reference"].selection = [2]
        other = viewer.active_layer
        table = viewer.tables["Density"]
        table.selection = [1, 2, 3]
        original = viewer.active_layer
        assert isinstance(original, RasterGroup)
        original.param.update(freq=None, method="mean", clim=(0, 25))
        original.clip_to(fields.iloc[[0]], name="Farm")
        original.show_source(3)
        original.excluded = [1, 2]

        with Callback(pretask=lambda *_: pytest.fail("editing read pixels")):
            table.selection = [0, 1, 3]
        edited = viewer.active_layer
        assert isinstance(edited, RasterGroup)
        assert viewer.layers == [other, edited]
        assert edited.excluded == [1]
        assert edited.time == original.time
        assert edited.freq is None and edited.method == "mean"
        assert edited.clim == (0, 25)
        series = edited.biomass_series()
        assert series.sources.tolist() == ["tile-0", "tile-3"]
        np.testing.assert_allclose(series["mean"], [3, 20])
    finally:
        viewer.close()


def test_incompatible_items_leave_the_open_map_intact(biomass_items):
    import geosave as gs

    items = biomass_items.stac.to_items()
    items[1].assets["agbd"].extra_fields["raster:bands"][0]["unit"] = "kg/m²"
    viewer = gs.stac.create_catalog(items).stac.explore(basemap="None")
    try:
        table = viewer.tables["Items"]
        table.selection = [0]
        original = viewer.active_layer
        table.selection = [0, 1]
        assert table.catalog is not None and "Units" in table.catalog.error
        assert viewer.layers == [original]
        assert table.selection == [0]
    finally:
        viewer.close()


def test_checked_collections_keep_their_own_groups_across_edits_and_copies(
    biomass_items, fields
):
    import geosave as gs
    from tests.geodata.conftest import create_test_collection

    forest = create_test_collection("forest", title="Canopy", description="Biomass")
    items = biomass_items.stac.to_items()
    for item in items[:3]:
        item.collection_id = "forest"
    items[3].collection_id = "survey"
    catalog = gs.stac.create_catalog(items, collections=[forest])
    viewer = Explorer(catalogs={"Items": catalog}, basemap="None")
    table = viewer.tables["Items"]
    try:
        table.selection = [1, 3, 0]
        canopy, survey = viewer.visible_rasters()
        assert isinstance(canopy, RasterGroup) and canopy.name == "Canopy"
        assert table.catalog is not None
        assert set(table.catalog.groups) == {"forest", "survey"}
        assert table.catalog.groups["forest"].rows == {0, 1}
        assert table.catalog.groups["forest"].layer is canopy
        assert survey.name == "survey"
        assert canopy.observations[0].rows == (0, 1)
        canopy.name = "Stand A"
        canopy.clip_to(fields.iloc[[0]], name="Farm")
        canopy.freq = None
        canopy.include_source(1, False)

        table.selection = [1, 3, 0, 2]
        expanded = viewer.active_layer
        assert isinstance(expanded, RasterGroup)
        assert expanded.name == "Stand A" and expanded.freq is None
        assert expanded.excluded == [1]
        assert table.catalog.groups["survey"].layer is survey
        assert expanded.biomass_series().sources.tolist() == ["tile-0", "tile-2"]

        copy = viewer.copy()
        try:
            copied = copy.tables["Items"]
            assert copied.selection == table.selection
            assert copied.catalog is not None
            assert copied.catalog.groups["forest"].rows == {0, 1, 2}
            assert copied.catalog.groups["forest"].layer is not expanded

            copied.selection = [3, 0, 2]
            shrunk = copy.active_layer
            assert isinstance(shrunk, RasterGroup) and shrunk.excluded == []
            copy.remove(shrunk)
            assert copied.selection == [3]
            assert copy.layers == [copied.catalog.groups["survey"].layer]
        finally:
            copy.close()
        assert table.selection == [1, 3, 0, 2]
        assert expanded.excluded == [1]
    finally:
        viewer.close()
