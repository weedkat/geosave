from __future__ import annotations

import geopandas as gpd
import pyarrow.parquet as pq
import pystac
import pytest
from shapely.geometry import box
from stac_geoparquet.arrow import stac_table_to_items
from upath import UPath

from geosave.geodata import stac
from geosave.geodata.io.openers import open_vector
from geosave.geodata.vector.catalog import create_catalog
from tests.geodata.conftest import create_test_collection
from tests.geodata.stac.conftest import create_native_item, entry


def make_catalog():
    collection = create_test_collection(
        "optical", description="Reflectance", license="CC-BY-4.0"
    )
    return create_catalog([entry()], collections=[collection])


def test_stac_geoparquet_preserves_collection_and_codec(tmp_path):
    rows = make_catalog()
    saved = rows.stac.to_geoparquet(tmp_path / "items.parquet", compression="zstd")
    metadata = pq.read_metadata(saved)
    assert b"stac-geoparquet" in metadata.metadata
    assert metadata.row_group(0).column(0).compression == "ZSTD"
    restored = open_vector(saved)
    assert restored.stac.collections["optical"].license == "CC-BY-4.0"
    assert restored.iloc[0]["id"] == rows.iloc[0]["id"]


def test_item_rows_with_lost_metadata_are_not_written_as_features(tmp_path):
    from geosave import io

    rows = make_catalog()
    rows.attrs.clear()
    with pytest.raises(ValueError, match="rows.stac.to_geoparquet"):
        io.write_geoparquet(rows, tmp_path / "unmarked.parquet")
    assert not list(tmp_path.iterdir())


def test_selecting_catalog_columns_keeps_metadata_and_prevents_lossy_writes(tmp_path):
    path = make_catalog().stac.to_geoparquet(tmp_path / "original.parquet")
    selected = open_vector(path, columns=["id"])

    assert (
        selected.attrs["stac-geoparquet"] == open_vector(path).attrs["stac-geoparquet"]
    )
    with pytest.raises(ValueError, match="assets"):
        selected.gs.to_geoparquet(tmp_path / "partial.parquet")
    assert not (tmp_path / "partial.parquet").exists()


@pytest.mark.integration
def test_geoparquet_reads_back_with_a_bbox(remote) -> None:
    prefix, options = remote
    plots = gpd.GeoDataFrame(
        {"name": ["near", "far"]},
        geometry=[box(0, 0, 1, 1), box(10, 10, 11, 11)],
        crs="EPSG:4326",
    )
    written = plots.gs.to_geoparquet(
        f"{prefix}/plots.parquet", write_covering_bbox=True, storage_options=options
    )

    selected = open_vector(written, bbox=(-1, -1, 2, 2), storage_options=options)

    assert selected["name"].tolist() == ["near"]


def test_plain_vectors_with_asset_references_round_trip_as_features(tmp_path):
    from shapely.geometry import Point

    plain = gpd.GeoDataFrame(
        [{"id": "a", "assets": {"label": {"href": "a.tif"}}, "quality": 0.97}],
        geometry=[Point(0, 0)],
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="STAC Items"):
        plain.stac.to_geoparquet(tmp_path / "items.parquet")

    path = plain.gs.to_geoparquet(tmp_path / "labels.parquet")
    rows = open_vector(path)

    assert b"stac-geoparquet" not in pq.read_metadata(path).metadata
    assert rows.crs == plain.crs
    assert rows.loc[0, "quality"] == 0.97
    assert rows.loc[0, "assets"]["label"]["href"] == "a.tif"


@pytest.mark.parametrize("remote", [False, True])
def test_failed_parquet_encoding_preserves_the_published_catalog(
    tmp_path, bucket, remote
):
    path = f"{bucket}/catalog.parquet" if remote else tmp_path / "catalog.parquet"
    item = entry()
    item.collection_id = None
    saved = create_catalog([item]).stac.to_geoparquet(path)
    original = saved.read_bytes()

    # An empty JSON object is valid on an Item but Parquet needs a struct field.
    item.properties["custom:metadata"] = {}
    rows = create_catalog([item])
    rows.stac.validate()

    with pytest.raises(NotImplementedError, match="custom:metadata"):
        rows.stac.to_geoparquet(saved, overwrite=True)

    assert saved.read_bytes() == original


def test_collection_metadata_and_links_survive_a_catalog_rewrite(tmp_path):
    collection = create_test_collection(
        "optical", description="Reflectance", keywords=["optical"]
    )
    collection.extra_fields["custom:version"] = "v1"
    collection.add_link(pystac.Link("license", "https://example.com/license"))
    rows = create_catalog([entry()], collections=[collection])
    assert collection.keywords is not None
    collection.keywords.append("changed")

    first = rows.stac.to_geoparquet(tmp_path / "first.parquet")
    selected = open_vector(first).iloc[:1]
    second = selected.stac.to_geoparquet(tmp_path / "second.parquet")
    restored = open_vector(second).stac.collections["optical"]

    assert restored.description == "Reflectance"
    assert restored.keywords == ["optical"]
    assert restored.extra_fields["custom:version"] == "v1"
    license_link = restored.get_single_link("license")
    assert license_link is not None
    assert license_link.target == "https://example.com/license"


def test_a_written_table_retains_item_and_asset_properties(tmp_path):
    first, source = create_native_item(tmp_path, "first")
    second, _ = create_native_item(tmp_path, "second")
    bands = [
        {"name": name, "data_type": band.dtype.name}
        for name, band in source.data_vars.items()
    ]
    first.assets["reflectance"].extra_fields["bands"] = bands
    second.properties["new:property"] = 7
    second.assets["other"] = second.assets.pop("reflectance")

    saved = create_catalog([second, first]).stac.to_geoparquet(
        tmp_path / "items.parquet"
    )

    restored = list(stac_table_to_items(pq.read_table(saved)))
    assert [entry["id"] for entry in restored] == ["second", "first"]
    assert restored[0]["properties"]["new:property"] == 7
    assert restored[1]["assets"]["reflectance"]["bands"] == bands


def test_a_table_keeps_its_bbox_through_read_and_rewrite(tmp_path):
    entry, _ = create_native_item(tmp_path)
    first = create_catalog([entry]).stac.to_geoparquet(tmp_path / "catalog.parquet")
    second = open_vector(first).stac.to_geoparquet(
        tmp_path / "again.parquet", schema_version=None
    )

    for path in (first, second):
        (restored,) = stac_table_to_items(pq.read_table(path))
        assert restored["bbox"] == pytest.approx(entry.bbox)


def test_an_edited_geometry_changes_the_bbox_written(tmp_path):
    entry, _ = create_native_item(tmp_path)
    rows = create_catalog([entry])
    rows = rows.set_geometry(rows.geometry.translate(xoff=1.0))

    (restored,) = stac_table_to_items(
        pq.read_table(rows.stac.to_geoparquet(tmp_path / "catalog.parquet"))
    )

    assert entry.bbox is not None
    assert restored["bbox"][0] == pytest.approx(entry.bbox[0] + 1.0)


def test_a_file_stored_with_relative_hrefs_opens_with_absolute_ones(tmp_path):
    from stac_geoparquet.arrow import parse_stac_items_to_arrow, to_parquet

    item = entry().to_dict()
    item["assets"]["red"]["href"] = "./scenes/red.tif"
    path = tmp_path / "foreign.parquet"
    to_parquet(parse_stac_items_to_arrow([item]).read_all(), path)

    opened = open_vector(path)

    assert opened["assets"][0]["red"]["href"] == str(tmp_path / "scenes" / "red.tif")
    (found,) = stac.StacTable(path).search_items({})
    assert found.assets["red"].href == opened["assets"][0]["red"]["href"]
    assert found.get_self_href() is None


def test_a_relative_href_does_not_change_other_rows_on_remote_storage(bucket):
    from stac_geoparquet.arrow import parse_stac_items_to_arrow, to_parquet

    path = UPath(bucket) / "index" / "items.parquet"
    records = []
    for key, href in [
        ("local", "/imagery/red.tif"),
        ("remote", "https://example.org/red.tif?key=a%2Bb"),
        ("relative", "../scenes/red.tif"),
    ]:
        record = entry().to_dict()
        record["id"] = key
        record["assets"]["red"]["href"] = href
        records.append(record)

    other = entry().to_dict()
    other["id"] = "other"
    other["assets"]["blue"] = other["assets"].pop("red")
    records.append(other)
    table = parse_stac_items_to_arrow(records).read_all()
    to_parquet(table, path.path, filesystem=path.fs)

    opened = open_vector(path)
    *red_items, blue_item = opened.stac.to_items()
    assert [item.assets["red"].href for item in red_items] == [
        "/imagery/red.tif",
        "https://example.org/red.tif?key=a%2Bb",
        f"{bucket}/scenes/red.tif",
    ]
    assert set(blue_item.assets) == {"blue"}
