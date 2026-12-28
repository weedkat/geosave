"""`rows.stac` converts and writes Item tables, and names what a plain table lacks."""

from __future__ import annotations

import json
from copy import deepcopy

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Point, box

from geosave import open_vector
from geosave.errors import VectorValidationError
from geosave.geodata import stac
from geosave.geodata.vector.catalog import concat_catalogs, create_catalog
from tests.geodata.conftest import create_test_collection
from tests.geodata.stac.conftest import entry


def test_plain_features_and_rows_report_missing_item_columns():
    plots = gpd.GeoDataFrame({"crop": ["maize"]}, geometry=[box(0, 0, 1, 1)], crs=4326)

    with pytest.raises(VectorValidationError, match="assets"):
        plots.stac.to_items()
    with pytest.raises(VectorValidationError, match="assets"):
        plots.iloc[0].stac.to_item()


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


def test_catalog_preserves_item_order_and_copies_collection_definitions():
    collection = create_test_collection("optical", description="Optical imagery")
    first = entry("optical")
    second = entry("optical")
    first.id = "first"
    second.id = "second"

    catalog = create_catalog([second, first], collections=[collection])
    collection.description = "Changed"

    assert isinstance(catalog, gpd.GeoDataFrame)
    assert catalog.id.tolist() == ["second", "first"]
    assert catalog.crs == "EPSG:4326"
    assert catalog.stac.collections["optical"].description == "Optical imagery"


def test_empty_catalog_has_the_item_columns():
    catalog = create_catalog([])

    assert catalog.empty
    assert {"id", "links", "assets", "stac_extensions", "geometry"} <= set(catalog)
    assert catalog.stac.to_items() == []


def test_catalog_rejects_conflicting_collection_definitions():
    collection = create_test_collection("optical", description="Optical imagery")
    conflicting = collection.clone()
    conflicting.license = "CC-BY-4.0"

    with pytest.raises(ValueError, match="optical.*license"):
        create_catalog([], collections=[collection, conflicting])


def test_concatenated_catalogs_keep_every_collection():
    optical = create_test_collection("optical", description="Optical imagery")
    radar = create_test_collection("radar", description="Radar imagery")
    optical_rows = create_catalog([entry("optical")], collections=[optical])
    radar_rows = create_catalog([entry("radar")], collections=[radar])

    rows = concat_catalogs([optical_rows, radar_rows])

    assert rows["collection"].tolist() == ["optical", "radar"]
    assert list(rows.stac.collections) == ["optical", "radar"]
    with pytest.raises(ValueError, match="at least one"):
        concat_catalogs([])


def test_a_concatenated_footer_is_a_copy_and_conflicts_are_refused():
    optical = create_test_collection("optical", description="Optical imagery")
    catalog = create_catalog([entry("optical")], collections=[optical])

    combined = concat_catalogs([catalog, catalog])
    combined.attrs["stac-geoparquet"]["collections"]["optical"]["description"] = (
        "changed"
    )

    assert len(combined) == 2
    assert catalog.stac.collections["optical"].description == "Optical imagery"
    with pytest.raises(ValueError, match="description"):
        concat_catalogs([catalog, combined])


def test_concat_refuses_tables_on_different_crs() -> None:
    geographic = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
    projected = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:3857")

    with pytest.raises(ValueError, match="CRS"):
        concat_catalogs([geographic, projected])


def test_items_round_trip_through_their_catalog(two_grid_items):
    items, _, _ = two_grid_items
    properties = [deepcopy(item.properties) for item in items]

    catalog = create_catalog(items)

    assert catalog.id.tolist() == [item.id for item in items]
    assert catalog["collection"].tolist() == ["optical", "optical"]
    assert catalog["eo:cloud_cover"].tolist() == [24.001125, 40.0]
    assert list(catalog.stac.collections) == ["optical"]

    restored = catalog.stac.to_items()

    assert [item.properties for item in items] == properties
    assert [item.id for item in restored] == [item.id for item in items]
    for original, item in zip(items, restored, strict=True):
        assert item.datetime == original.datetime
        # stac-geoparquet restates the datetime with microseconds.
        item.properties.pop("datetime", None)
        assert item.properties == original.properties
        assert set(item.stac_extensions) == set(original.stac_extensions)
        collection = item.get_collection()
        assert collection is not None and collection.id == "optical"
        for key, asset in original.assets.items():
            assert item.assets[key].to_dict() == asset.to_dict()


def test_catalog_round_trips_through_geoparquet(tmp_path, two_grid_items):
    items, fine, coarse = two_grid_items
    path = create_catalog(items).stac.to_geoparquet(tmp_path / "catalog.parquet")

    opened = open_vector(path)
    restored = opened.stac.to_items()

    # Hrefs are stored absolute, so any stac-geoparquet reader locates the assets.
    stored = pq.read_table(path).column("assets")[0].as_py()["image"]["href"]
    assert stored == str(tmp_path / items[0].id / "image.tif")
    assert restored[0].assets["image"].href == stored
    assert list(opened.stac.collections) == ["optical"]
    tree = stac.load_native(
        restored,
        chunks={},
        with_properties=[{"key": "eo:cloud_cover", "dtype": "float64"}],
    )
    sources = [fine, coarse]
    for leaf, source in zip(tree.leaves, sources, strict=True):
        native = leaf.to_dataset()
        assert native.gs.spatial_vars == source.gs.spatial_vars
        assert native.gs.geobox == source.gs.geobox
        assert native["eo_cloud_cover"].values.tolist() == [24.001125, 40.0]
        for name in native.gs.spatial_vars:
            assert (native[name].values == source[name].values).all()


def test_a_row_converts_to_the_item_its_table_gives(two_grid_items):
    items, _, _ = two_grid_items
    catalog = create_catalog(items)

    item = catalog.iloc[1].stac.to_item()

    # Compared as JSON: the row's geometry holds tuples, the table's lists.
    table_item = catalog.stac.to_items()[1]
    assert json.loads(json.dumps(item.to_dict())) == json.loads(
        json.dumps(table_item.to_dict())
    )
    assert item.get_collection().id == "optical"
    assert catalog.iloc[1].gs.region.timespan == catalog.iloc[[1]].gs.timespan


def test_catalog_rows_load_as_one_dataset(two_grid_items):
    items, fine, _ = two_grid_items
    catalog = create_catalog(items)

    scene = catalog.stac.to_dataset(chunks={}, like=fine, bands=["red", "nir"])

    for name in ("red", "nir"):
        assert scene[name].chunks is not None
        assert (scene[name].values == fine[name].values).all()

    mixed = concat_catalogs([catalog, create_catalog([entry("radar")])])

    with pytest.raises(VectorValidationError, match="collections"):
        mixed.stac.to_dataset(chunks={})


def test_relative_item_hrefs_become_absolute_in_the_table():
    item = entry()
    item.assets["red"].href = "./red.tif"
    with pytest.raises(ValueError, match="relative href"):
        create_catalog([item])

    item.set_self_href("s3://bucket/scenes/one.json")
    catalog = create_catalog([item])

    assert catalog["assets"][0]["red"]["href"] == "s3://bucket/scenes/red.tif"
    assert item.assets["red"].href == "./red.tif"
