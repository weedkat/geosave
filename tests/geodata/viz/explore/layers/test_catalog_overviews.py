"""A zoomed-out catalog reads COG overviews, and analysis keeps native pixels."""

from datetime import UTC, datetime

import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.enums import Resampling

import geosave as gs
from geosave.geodata.viz.explore.layers.catalog_groups import open_collection
from geosave.geodata.viz.explore.mercator import create_view

SIZE = 2048

# Every pixel of an overview holds this, so a read shows where it came from.
OVERVIEW_VALUE = 200


def write_item(path, column: int, *, classes=None) -> pystac.Item:
    """Write one tile whose overviews differ from its pixels, without nodata."""
    # The tile starts at an odd pixel, as neighbouring Sentinel-2 tiles do.
    left = 500_000 + column * 10
    grid = GeoBox.from_bbox(
        (left, 9_000_000 - SIZE * 10, left + SIZE * 10, 9_000_000),
        crs="EPSG:32749",
        shape=(SIZE, SIZE),
        tight=True,
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=SIZE,
        height=SIZE,
        count=1,
        dtype="uint8",
        crs="EPSG:32749",
        transform=grid.affine,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as file:
        file.write(np.full((SIZE, SIZE), 100, dtype="uint8"), 1)
        file.build_overviews([2, 4, 8, 16], Resampling.nearest)
    for level in range(4):
        with rasterio.open(path, "r+", overview_level=level) as file:
            shape = file.shape
            file.write(np.full(shape, OVERVIEW_VALUE, dtype="uint8"), 1)

    asset = pystac.Asset(str(path), roles=["data"])
    asset.extra_fields = {
        "proj:code": "EPSG:32749",
        "proj:shape": [SIZE, SIZE],
        "proj:transform": list(grid.affine)[:6],
    }
    if classes:
        asset.extra_fields["classification:classes"] = classes
    extent = grid.extent.to_crs("EPSG:4326")
    item = pystac.Item(
        path.stem,
        extent.json,
        list(extent.boundingbox.bbox),
        datetime(2025, 8, 21, 2, 12, tzinfo=UTC),
        {},
        stac_extensions=[
            "https://stac-extensions.github.io/projection/v2.0.0/schema.json",
            "https://stac-extensions.github.io/classification/v2.0.0/schema.json",
        ],
    )
    item.add_asset("value", asset)
    return item


def view_layer(layer, shape=(100, 150)):
    box = layer.bbox
    return create_view((box.left, box.right), (box.bottom, box.top), shape)


@pytest.fixture
def pair(tmp_path):
    """Two touching tiles, offset by a width that no overview factor divides."""
    items = [
        write_item(tmp_path / "west.tif", 0),
        write_item(tmp_path / "east.tif", SIZE - 3),
    ]
    return open_collection(gs.stac.create_catalog(items), "Items")


def test_a_zoomed_out_group_reads_overviews_without_a_seam(pair):
    # A mosaic of same-day tiles, 13 native pixels to one on the map.
    values = pair._read_raster(view_layer(pair)).value.values

    assert set(np.unique(values[np.isfinite(values)])) == {OVERVIEW_VALUE}
    # Both tiles meet in the middle, so no column there may be blank or 0.
    assert np.isfinite(values[50]).mean() > 0.95


def test_zooming_in_and_analysis_read_native_pixels(pair):
    box = pair.bbox
    detail = create_view(
        (box.left + 5000, box.left + 6500), (box.top - 6000, box.top - 5000), (100, 150)
    )
    assert np.unique(pair._read_raster(detail).value) == [100]
    assert np.unique(pair.frames.value[0, 500:510, 500:510]) == [100]


def test_changing_the_interval_or_tiles_refreshes_the_overview(pair):
    view = view_layer(pair)
    whole = np.isfinite(pair._read_raster(view).value.values).mean()

    pair.include_source(1, False)
    half = np.isfinite(pair._read_raster(view).value.values).mean()
    assert half == pytest.approx(whole / 2, rel=0.05)

    pair.param.update(excluded=[], freq="MS", method="mean")
    month = pair._read_raster(view).value.values
    assert np.isfinite(month).mean() == pytest.approx(whole)


def test_classes_never_come_from_overviews(tmp_path):
    classes = [{"value": 100, "name": "forest"}, {"value": 1, "name": "water"}]
    item = write_item(tmp_path / "classes.tif", 0, classes=classes)
    layer = open_collection(gs.stac.create_catalog([item]), "Items")

    assert layer.class_map
    values = layer._read_raster(view_layer(layer)).value.values
    assert set(np.unique(values[np.isfinite(values)])) == {100}
