"""Items lay out as a stac-geoparquet table and convert back without reading assets."""

import json
from copy import deepcopy

import pyarrow.parquet as pq
import pytest

from geosave.errors import VectorValidationError
from geosave.geodata import stac
from geosave.geodata.io.openers import open_vector
from geosave.geodata.products.stac.stamps import stamp_properties
from geosave.geodata.stac.catalog.table import concat_catalogs, create_catalog
from tests.geodata.stac.conftest import entry
from tests.geodata.stac.raster.test_publish import publish_two_grids


def test_published_items_round_trip_through_their_catalog(tmp_path):
    items, _, _ = publish_two_grids(tmp_path)
    properties = [deepcopy(item.properties) for item in items]

    catalog = create_catalog(items)

    assert catalog.id.tolist() == ["20250601", "20250602"]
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


def test_published_catalog_round_trips_through_geoparquet(tmp_path):
    items, fine, coarse = publish_two_grids(tmp_path / "published")
    path = create_catalog(items).stac.to_geoparquet(
        tmp_path / "published" / "catalog.parquet"
    )

    opened = open_vector(path)
    restored = opened.stac.to_items()

    # Hrefs are stored absolute, so any stac-geoparquet reader locates the assets.
    stored = pq.read_table(path).column("assets")[0].as_py()["image"]["href"]
    assert stored == str(tmp_path / "published" / "20250601" / "image.tif")
    assert restored[0].assets["image"].href == stored
    assert list(opened.stac.collections) == ["optical"]
    tree = stac.load_native(
        restored,
        chunks={},
        with_properties=[{"key": "eo:cloud_cover", "dtype": "float64"}],
        stamps=["collection", stamp_properties],
    )
    sources = [fine, coarse]
    for leaf, source in zip(tree.leaves, sources, strict=True):
        native = leaf.to_dataset()
        assert set(native.data_vars) == set(source.data_vars)
        assert native.gs.geobox == source.gs.geobox
        assert native.gs.stac_collection.id == "optical"
        assert native["eo_cloud_cover"].values.tolist() == [24.001125, 40.0]
        for name in native.data_vars:
            assert (native[name].values == source[name].values).all()


def test_a_row_converts_to_the_item_its_table_gives(tmp_path):
    items, _, _ = publish_two_grids(tmp_path)
    catalog = create_catalog(items)

    item = catalog.iloc[1].stac.to_item()

    # Compared as JSON: the row's geometry holds tuples, the table's lists.
    table_item = catalog.stac.to_items()[1]
    assert json.loads(json.dumps(item.to_dict())) == json.loads(
        json.dumps(table_item.to_dict())
    )
    assert item.get_collection().id == "optical"
    assert catalog.iloc[1].gs.region.timespan == catalog.iloc[[1]].gs.timespan


def test_catalog_rows_load_as_one_dataset(tmp_path):
    items, fine, _ = publish_two_grids(tmp_path)
    catalog = create_catalog(items)

    scene = catalog.stac.to_dataset(
        chunks={}, like=fine, bands=["red", "nir"], stamps=["collection"]
    )

    collection = scene.gs.stac_collection
    assert collection is not None and collection.id == "optical"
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
