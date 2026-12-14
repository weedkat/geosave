import pytest

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.vector import VectorLayer
from geosave.geodata.viz.explore.mercator import WEB_MERCATOR_EDGE, create_view
from tests.conftest import place
from tests.geodata.conftest import create_test_collection


def test_points_on_one_meridian_are_framed_within_web_mercator():
    import geopandas as gpd

    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy([0, 0], [-89, 89]), crs=4326)

    bounds = VectorLayer(points).bbox

    assert bounds.left == bounds.right == 0
    assert bounds.bottom == pytest.approx(-WEB_MERCATOR_EDGE)
    assert bounds.top == pytest.approx(WEB_MERCATOR_EDGE)


@pytest.mark.parametrize("kind,count", [("point", 50_001), ("polygon", 5_001)])
def test_dense_vectors_use_bounded_datashader_images(kind, count):
    import geopandas as gpd
    import geoviews as gv
    import numpy as np
    from shapely import box

    x = np.arange(count) % 100
    y = np.arange(count) // 100
    geometry = (
        gpd.points_from_xy(x, y) if kind == "point" else box(x, y, x + 0.8, y + 0.8)
    )
    frame = gpd.GeoDataFrame(
        {"value": np.full(count, 3.0)}, geometry=geometry, crs=3857
    )
    layer = VectorLayer(frame)
    image = layer.render().values()[0]
    assert isinstance(image, gv.RGB)
    assert image.dimension_values(image.kdims[0], expanded=False).size <= 900
    assert image.dimension_values(image.kdims[1], expanded=False).size <= 600


def test_unchecked_footprint_is_not_drawn(fields):
    layer = VectorLayer(fields[fields.geom_type == "Polygon"])
    layer.footprint_rows = [0]

    (drawn,) = layer.draw(None).values()
    assert drawn.data["crop"].tolist() == ["rice"]


def test_checking_a_raster_row_adds_its_layer(catalog, monthly):
    from geosave.geodata.viz.explore.layers.raster import RasterLayer

    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    table = viewer.tables["Scenes"]
    assert table.is_catalog is True

    table.raster_rows = [0]
    assert list(table.rasters) == [0]
    raster = table.rasters[0]
    assert isinstance(raster, RasterLayer)
    assert raster.time == monthly.time.values[0]
    viewer.close()


def test_panning_and_status_changes_reuse_glyphs_until_the_style_changes(fields):
    viewer = Explorer(tables={"Fields": fields}, basemap="None")
    try:
        table = viewer.tables["Fields"]
        table.selection = [0]
        layer = table.footprints
        original = layer.draw(None)

        table.error = "Unable to open raster"
        panned = create_view((0, 1000), (0, 1000), shape=(500, 500))
        assert layer.draw(panned) is original

        layer.color = "#ff0000"
        (polygon, *_) = layer.draw(panned).values()
        assert polygon.opts.get("style", backend="bokeh").kwargs["color"] == "#ff0000"
    finally:
        viewer.close()


@pytest.mark.parametrize("shifted", [False, True])
def test_catalog_display_aligns_every_grid_onto_the_finest_node(tmp_path, shifted):
    from datetime import datetime, UTC

    import numpy as np
    import xarray as xr
    from affine import Affine
    from odc.geo.geobox import GeoBox

    from tests.geodata.conftest import build_raster

    reference = build_raster().gs.geobox
    fine_grid = GeoBox((4, 4), reference.transform * Affine.scale(0.5), reference.crs)
    fine = xr.Dataset({"red": (("y", "x"), np.ones((4, 4), dtype="uint16"))})
    fine = fine.pipe(place, fine_grid).gs.write_nodata(0)
    grid = fine_grid.zoom_out(2)
    if shifted:
        grid = GeoBox(grid.shape, Affine.translation(5, 0) * grid.transform, grid.crs)
    coarse = xr.Dataset(
        {"height": (("y", "x"), np.full(grid.shape, 7, dtype="uint16"))}
    )
    coarse = coarse.pipe(place, grid).gs.write_nodata(0)
    from geosave.geodata.raster.io.geotiff import write_cog
    from geosave.geodata.stac.catalog.table import create_catalog
    from tests.geodata.conftest import create_file_items

    paths = {
        "red": write_cog(fine, tmp_path / "red.tif"),
        "height": write_cog(coarse, tmp_path / "height.tif"),
    }
    item = next(
        create_file_items(
            paths,
            id_format="scene",
            collection="optical",
            datetime=datetime(2025, 1, 1, tzinfo=UTC),
        )
    )
    catalog = create_catalog(
        [item], collections=[create_test_collection("optical", description="Optical")]
    )
    viewer = Explorer(catalogs={"Scenes": catalog}, basemap="None")
    table = viewer.tables["Scenes"]
    # Nested or shifted, the display resamples onto the finest node grid.
    opened = table.open_row_raster(0)
    assert opened.data.gs.geobox == fine.gs.geobox
    assert opened.data.height.chunks is not None
    expected = np.full((4, 4), 7)
    if shifted:
        # The shifted coarse grid starts one fine pixel east; that column is nodata.
        expected[:, 0] = 0
    # One Item loads as one time step, as stac.load_dataset loads it.
    np.testing.assert_array_equal(opened.data.height.isel(time=0).values, expected)
    opened.data.close()
    viewer.close()
