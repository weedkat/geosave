"""Resolve asset references on read and write Item tables with their Collections."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Unpack

import geopandas as gpd
import pandas as pd
from stac_geoparquet.arrow import to_parquet

from geosave.geodata.stac.catalog.collections import merge_collections, read_collections
from geosave.geodata.stac.catalog.layout import (
    ABSOLUTE_HREF,
    read_assets,
    to_arrow,
)
from geosave.geodata.utils import storage
from geosave.geodata.vector.io.geoparquet import SUFFIXES, StacGeoParquetWriteOptions
from geosave.geodata.vector.rules import catalog as catalog_rules

if TYPE_CHECKING:
    import pystac
    from upath import UPath

    from geosave.typing import GeoDataFrame, StorageOptions, URLPath


def resolve_hrefs(rows: GeoDataFrame, source: UPath) -> GeoDataFrame:
    """Resolve relative asset hrefs when opening a STAC GeoParquet file.

    Only columns with relative references need rebuilding. Keep the original
    Arrow types and null masks for missing assets and other fields.
    """
    import pyarrow as pa

    assets = read_assets(rows)
    if assets is None:
        return rows

    columns = assets.flatten()
    changed = False
    for index, asset in enumerate(columns):
        position = asset.type.get_field_index("href")
        if position == -1:
            continue

        fields = asset.flatten()
        hrefs = pd.Series(fields[position], dtype="string[pyarrow]")
        relative = ~hrefs.str.match(ABSOLUTE_HREF.pattern, na=True)
        if not relative.any():
            continue

        hrefs.loc[relative] = hrefs.loc[relative].map(
            lambda href: str(source.joinuri(href))
        )
        fields[position] = pa.array(hrefs, type=fields[position].type)
        columns[index] = pa.StructArray.from_arrays(
            fields, fields=list(asset.type), mask=asset.is_null()
        )
        changed = True

    if not changed:
        return rows

    resolved_assets = pa.StructArray.from_arrays(
        columns, fields=list(assets.type), mask=assets.is_null()
    )
    rows = rows.copy()
    rows["assets"] = pd.array(resolved_assets, dtype=pd.ArrowDtype(assets.type))
    return rows


def write_stac_geoparquet(
    rows: gpd.GeoDataFrame,
    path: URLPath,
    *,
    collections: Iterable[pystac.Collection] | None = None,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[StacGeoParquetWriteOptions],
) -> UPath:
    """Write STAC Items and their Collection definitions to one GeoParquet file.

    Each Item keeps its absolute asset hrefs. Referenced Collections go in
    the footer with their original extents. Encoding finishes before an
    existing catalog is replaced.

    Args:
        rows: Item table, as `create_catalog` or `open_vector` returns it.
        path: Output path or URL ending in `.parquet` or `.geoparquet`.
        collections: Additional Collection definitions. Definitions for the
            same ID must agree. Unreferenced Collections are omitted.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Compression, GeoParquet schema version and Parquet options.

    Returns:
        The written file, carrying its storage options.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        VectorValidationError: The rows fail STAC Item validation.
        TypeError: A Parquet option overrides a writer setting.
        ValueError: The suffix, Collection definitions or encoding are invalid.

    Examples:
        >>> write_stac_geoparquet(catalog, "data/forest.parquet")
        PosixUPath('data/forest.parquet')
    """
    with stage_catalog(
        rows,
        path,
        collections=collections,
        overwrite=overwrite,
        storage_options=storage_options,
        **write_options,
    ) as destination:
        return destination


@contextmanager
def stage_catalog(
    rows: gpd.GeoDataFrame,
    path: URLPath,
    *,
    collections: Iterable[pystac.Collection] | None = None,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[StacGeoParquetWriteOptions],
) -> Generator[UPath]:
    """Encode the catalog before its assets are written and publish it last.

    Yields:
        Final catalog path. The caller may write the assets named by the
        rows here. An exception discards the prepared catalog.
    """
    supplied = list(read_collections(rows.attrs).values())
    supplied.extend(collections or ())
    definitions = merge_collections(supplied)

    rows.stac.validate(
        catalog_rules.absolute_hrefs,
        catalog_rules.unique_ids,
        catalog_rules.defined_collections(definitions.keys()),
    )

    # Filtering the rows can leave unreferenced Collections in the frame's attrs.
    collection_ids = set(rows["collection"].dropna()) if "collection" in rows else set()
    stored = {key: value for key, value in definitions.items() if key in collection_ids}

    parquet_options = _stac_writer_options(**write_options)
    destination = storage.create_upath(path, storage_options)
    storage.check_destination(destination, SUFFIXES, overwrite=overwrite)

    # stac-geoparquet writes each Arrow batch as a separate row group.
    table = to_arrow(rows)
    row_group_size = parquet_options.pop("row_group_size", None)
    batches = table
    if row_group_size is not None:
        batches = table.to_reader(max_chunksize=row_group_size)

    with storage.stage_replacement(destination, overwrite=overwrite) as local:
        to_parquet(
            batches,
            local,
            collections=stored or None,
            filesystem=None,
            **parquet_options,
        )

        yield destination


def _stac_writer_options(**options: Any) -> dict[str, Any]:
    """Merge Parquet keywords without overriding the STAC representation."""
    # Callers can explicitly request the values the STAC encoder always writes.
    fixed = {"index": False, "geometry_encoding": "WKB", "write_covering_bbox": True}
    for key, required in fixed.items():
        given = options.pop(key, None)
        if given is not None and given != required:
            raise ValueError(f"STAC GeoParquet requires {key}={required!r}")

    version = options.get("schema_version")
    if version is None:
        options.pop("schema_version", None)
    elif version not in ("1.0.0", "1.1.0"):
        raise ValueError("STAC GeoParquet schema_version must be 1.0.0 or 1.1.0")

    parquet_options = options.pop("parquet_options", {})
    managed = {"collections", "collection_metadata", "filesystem", "schema_version"}
    conflicts = parquet_options.keys() & (options.keys() | fixed.keys() | managed)
    if conflicts:
        raise TypeError(
            f"Parquet options repeat or override managed settings: {sorted(conflicts)}"
        )

    options.update(parquet_options)
    if not options.get("store_schema", True):
        raise ValueError(
            "STAC GeoParquet requires store_schema=True to retain metadata"
        )

    return options
