"""One row retains Item properties but loses the table's CRS."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from geosave.errors import VectorValidationError
from geosave.geodata.stac.catalog.table import create_catalog
from tests.geodata.stac.conftest import entry


def test_a_projected_catalog_needs_reprojection_before_selecting_an_item_row():
    source = entry()
    projected = create_catalog([source]).to_crs(3857)

    item = projected.iloc[[0]].stac.to_items()[0]
    assert item.bbox == pytest.approx(source.bbox)

    row = projected.iloc[0]
    with pytest.raises(VectorValidationError, match="Reproject"):
        row.stac.to_item()

    with pytest.raises(VectorValidationError, match="Reproject"):
        row.gs.region

    geographic = projected.to_crs(4326).iloc[0]
    restored = geographic.stac.to_item()

    assert restored.id == source.id
    assert restored.assets["red"].href == source.assets["red"].href
    assert restored.bbox == pytest.approx(source.bbox)
    assert geographic.gs.region.extent.geom.bounds == pytest.approx(source.bbox)


def test_an_item_without_geometry_has_no_bounding_box():
    row = create_catalog([entry()]).iloc[0].copy()
    row["geometry"] = None

    item = row.stac.to_item()

    assert item.geometry is None
    assert item.bbox is None


def test_a_plain_row_names_the_item_columns_it_lacks():
    rows = gpd.GeoDataFrame({"crop": ["maize"]}, geometry=[Point(0, 0)], crs=4326)

    with pytest.raises(VectorValidationError, match="assets"):
        rows.iloc[0].stac.to_item()
