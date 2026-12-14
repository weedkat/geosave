from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import box

from geosave.geodata.io.openers import open_vector
from tests.geodata.conftest import create_test_collection


def make_catalog():
    from geosave.geodata.stac.catalog.table import create_catalog
    from tests.geodata.stac.conftest import entry

    collection = create_test_collection(
        "optical", description="Reflectance", license="CC-BY-4.0"
    )
    return create_catalog([entry()], collections=[collection])


def test_stac_geoparquet_preserves_collection_and_codec(tmp_path):
    import pyarrow.parquet as pq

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
