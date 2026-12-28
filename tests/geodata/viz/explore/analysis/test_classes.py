"""Class areas use decoded source pixels and the map's interval membership."""

import geopandas as gpd
import numpy as np
import pytest
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox
from shapely.geometry import Polygon, box

import geosave as gs
from geosave.geodata.viz.explore.analysis.classes import class_areas
from geosave.geodata.viz.explore.layers.catalog_groups import open_collection
from geosave.geodata.viz.explore.layers.group import RasterGroup
from tests.conftest import build_dataarray


@pytest.fixture
def cover_items(tmp_path):
    grid = GeoBox.from_bbox(
        (500000, 9260000, 500200, 9260200), crs=32748, resolution=100
    )
    items = []
    observations = [
        ("2025-08-21", [[0, 5], [5, 255]]),
        ("2025-08-23", [[5, 0], [0, 0]]),
    ]
    for day, pixels in observations:
        ids = build_dataarray(
            np.array(pixels, dtype="uint8"),
            grid,
            dims=("y", "x"),
            nodata=255,
            time=np.datetime64(day, "ns"),
        ).rename("cover")
        ids.gs.class_map = {0: "water", 1: "trees", 5: "scrub"}
        item = gs.stac.StacItem.from_da(ids, format_id=day, save_to=tmp_path)
        items.append(item)
    return gs.stac.create_catalog(items)


def test_class_selection_reuses_measured_pixels_and_keeps_zeros(cover_items):
    viewer = cover_items.stac.explore(basemap="None")
    try:
        with Callback(pretask=lambda *_: pytest.fail("loading Items read pixels")):
            viewer.tables["Items"].selection = [0, 1]
            group = viewer.active_layer
            assert isinstance(group, RasterGroup)

        dialog = viewer.page.analysis
        dialog.show(group)
        series = dialog.series
        assert series.class_picker.value == 0
        assert "1.00 ha" in series.view[0].object
        with Callback(pretask=lambda *_: pytest.fail("changing class read pixels")):
            series.class_picker.value = 1
            assert "0.00 ha" in series.view[0].object
            group.time = group.times[1]
            assert "No rasters" in series.view[0].object
            group.time = group.times[2]
            series.class_picker.value = 0
            assert "3.00 ha" in series.view[0].object
    finally:
        viewer.close()


def test_class_series_follows_sources_and_distinguishes_no_coverage(cover_items):
    group = open_collection(cover_items, "Maps")

    assert isinstance(group, RasterGroup)
    assert group.analysis_kind == "classes"
    assert group.frames.chunks
    daily = group.class_area_series()
    assert daily.class_ha.tolist() == [{0: 1, 5: 2}, {}, {0: 3, 5: 1}]
    assert daily.sources.tolist() == ["2025-08-21", "", "2025-08-23"]
    np.testing.assert_allclose(daily.observed_ha, [3, 0, 4])
    np.testing.assert_allclose(daily.coverage, [0.75, 0, 1])

    # The first pass supplies three pixels. The next fills its missing cell.
    group.freq = "MS"
    assert group.class_area_series().class_ha.tolist() == [{0: 2, 5: 2}]
    group.method = "last"
    assert group.class_area_series().class_ha.tolist() == [{0: 3, 5: 1}]
    group.include_source(1, False)

    # Half a column beyond the grid, half of the eastern column inside.
    field = gpd.GeoDataFrame(
        geometry=[box(499950, 9260000, 500150, 9260200)], crs=32748
    )
    group.clip_to(field.to_crs(4326), name="Field")
    clipped = group.class_area_series().iloc[0]
    assert clipped.class_ha == pytest.approx({0: 1, 5: 1.5})
    assert clipped.coverage == pytest.approx(2.5 / 4)
    assert clipped.sources == "2025-08-21"


def test_class_areas_weight_geographic_rows_and_exclude_unknown_codes():
    grid = GeoBox.from_bbox((0, 40, 20, 60), crs=4326, resolution=10)
    ids = build_dataarray([[1, 1], [5, 9]], grid, dims=("y", "x"))
    areas = class_areas(ids, grid.extent, {1: "trees", 5: "scrub"})
    south, north = np.diff(np.sin(np.deg2rad([40, 50, 60])))
    scale = 6378137**2 * np.deg2rad(10) / 1e4
    assert areas == pytest.approx({1: 2 * north * scale, 5: south * scale})


def test_class_areas_clip_a_diagonal_through_cell_corners():
    grid = GeoBox.from_bbox((15, 52, 16, 53), crs=4326, shape=(10, 10), tight=True)
    ids = build_dataarray(np.ones((10, 10)), grid, dims=("y", "x"))
    triangle = Polygon([(15, 52), (16, 53), (15, 53)])
    region = gpd.GeoDataFrame(geometry=[triangle], crs=4326).gs.footprint
    areas = class_areas(ids, region, {1: "trees"})
    # Moving north, each row gains one full cell after a half-covered cell.
    heights = np.diff(np.sin(np.deg2rad(np.linspace(52, 53, 11))))
    cell_hectares = 6378137**2 * np.deg2rad(0.1) * heights / 1e4
    assert areas[1] == pytest.approx(np.dot(np.arange(10) + 0.5, cell_hectares))
