"""One STAC Item row converts to a native Item; a plain row refuses with its columns named."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from geosave.geodata.errors import VectorValidationError
from geosave.geodata.stac.catalog.items import create_catalog
from tests.geodata.stac.conftest import entry


def test_an_item_row_converts_to_its_item():
    catalog = create_catalog([entry()])

    item = catalog.iloc[0].stac.to_item()

    assert item.id == catalog.loc[0, "id"]
    assert item.assets["red"].href == "/tmp/red.tif"


def test_a_plain_row_names_the_item_columns_it_lacks():
    rows = gpd.GeoDataFrame({"crop": ["maize"]}, geometry=[Point(0, 0)], crs=4326)

    with pytest.raises(VectorValidationError, match=r"Missing columns \['id'"):
        rows.iloc[0].stac.to_item()


# A 1024² raster in Web Mercator, 10 m pixels, its COGs holding overviews 2 and 4.
PIXEL_SIZE = 10.0


def create_view(left, bottom, right, top, pixel_size):
    from odc.geo.geobox import GeoBox

    return GeoBox.from_bbox(
        (left, bottom, right, top), crs="EPSG:3857", resolution=pixel_size
    )
