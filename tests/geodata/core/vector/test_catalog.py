"""`rows.stac` converts and writes Item tables, and names what a plain table lacks."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from geosave import open_vector
from geosave.geodata.core.vector.catalog import GeoCatalog
from geosave.geodata.core.vector.vector import GeoVector
from geosave.geodata.errors import VectorValidationError
from geosave.geodata.stac.catalog.items import create_catalog
from tests.geodata.conftest import create_test_collection
from tests.geodata.stac.conftest import entry


def test_an_item_table_is_a_vector_with_items():
    catalog = create_catalog([entry()])

    assert type(catalog.gs) is GeoVector
    assert type(catalog.stac) is GeoCatalog


def test_a_plain_table_names_the_item_columns_it_lacks():
    plots = gpd.GeoDataFrame({"crop": ["maize"]}, geometry=[box(0, 0, 1, 1)], crs=4326)

    with pytest.raises(VectorValidationError) as raised:
        plots.stac.to_items()

    assert str(raised.value).startswith(
        "Missing columns ['id', 'links', 'assets', 'stac_extensions'], which STAC Items need."
    )


def test_item_rows_stay_items_through_a_merge_that_drops_attrs():
    catalog = create_catalog([entry()])
    scores = pd.DataFrame({"id": [catalog.loc[0, "id"]], "score": [0.9]})

    merged = catalog.merge(scores, on="id")

    assert not merged.attrs
    assert merged.stac.to_items()[0].id == catalog.loc[0, "id"]


def test_collections_survive_a_stac_geoparquet_round_trip(tmp_path):
    collection = create_test_collection("optical", description="Reflectance")
    catalog = create_catalog([entry()], collections=[collection])

    path = catalog.stac.to_geoparquet(tmp_path / "items.parquet")

    assert open_vector(path).stac.collections["optical"].description == "Reflectance"


def test_item_rows_do_not_write_as_plain_features(tmp_path):
    catalog = create_catalog([entry()])

    with pytest.raises(VectorValidationError, match="rows.stac.to_geoparquet"):
        catalog.gs.to_geoparquet(tmp_path / "features.parquet")
    assert not list(tmp_path.iterdir())
