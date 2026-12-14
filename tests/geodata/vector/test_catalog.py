"""`rows.stac` converts and writes Item tables, and names what a plain table lacks."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from geosave import open_vector
from geosave.errors import VectorValidationError
from geosave.geodata.stac.catalog.table import create_catalog
from tests.geodata.conftest import create_test_collection
from tests.geodata.stac.conftest import entry


def test_a_plain_table_names_the_item_columns_it_lacks():
    plots = gpd.GeoDataFrame({"crop": ["maize"]}, geometry=[box(0, 0, 1, 1)], crs=4326)

    with pytest.raises(VectorValidationError, match="assets"):
        plots.stac.to_items()


def test_merged_rows_can_be_published_with_their_collection(tmp_path):
    optical = create_test_collection("optical", description="Reflectance")
    catalog = create_catalog([entry()])
    scores = pd.DataFrame({"id": [catalog.loc[0, "id"]], "score": [0.9]})

    merged = catalog.merge(scores, on="id")

    (item,) = merged.stac.to_items()
    assert item.id == catalog.loc[0, "id"]
    assert item.assets["red"].href == "/tmp/red.tif"

    path = tmp_path / "scored.parquet"
    with pytest.raises(VectorValidationError, match="optical"):
        merged.stac.to_geoparquet(path)

    merged.stac.to_geoparquet(path, collections=[optical])
    (restored,) = open_vector(path).stac.to_items()
    assert restored.properties["score"] == 0.9
    collection = restored.get_collection()
    assert collection is not None and collection.description == "Reflectance"


def test_repeated_rows_can_be_inspected_but_not_published(tmp_path):
    optical = create_test_collection("optical", description="Reflectance")
    catalog = create_catalog([entry()], collections=[optical])
    repeated = catalog.iloc[[0, 0]]

    assert repeated.stac.collections["optical"].description == "Reflectance"
    assert [item.id for item in repeated.stac.to_items()] == ["one", "one"]

    with pytest.raises(VectorValidationError, match="share an id"):
        repeated.stac.to_geoparquet(tmp_path / "repeated.parquet")


def test_metadata_is_readable_before_asset_hrefs_are_resolved(tmp_path):
    collection = create_test_collection("optical", description="Reflectance")
    catalog = create_catalog([entry()], collections=[collection])
    catalog["assets"] = [{"red": {"href": "relative.tif"}}]

    assert catalog.stac.collections["optical"].description == "Reflectance"

    with pytest.raises(VectorValidationError, match="absolute href"):
        catalog.stac.to_items()
    with pytest.raises(VectorValidationError, match="absolute href"):
        catalog.stac.to_geoparquet(tmp_path / "items.parquet")


def test_item_rows_do_not_write_as_plain_features(tmp_path):
    catalog = create_catalog([entry()])

    with pytest.raises(VectorValidationError, match="rows.stac.to_geoparquet"):
        catalog.gs.to_geoparquet(tmp_path / "features.parquet")
    assert not list(tmp_path.iterdir())
