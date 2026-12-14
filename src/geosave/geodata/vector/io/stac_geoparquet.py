"""Resolve asset references on read and write Item tables with their Collections."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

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
from geosave.geodata.vector.io import geoparquet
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
    **write_options: Any,
) -> UPath:
    """Write an item table as one stac-geoparquet file.

    Called by `rows.stac.to_geoparquet`. Rows are
    written as they are, with their absolute asset hrefs, so any
    stac-geoparquet reader locates the assets. The table's Collections,
    reconciled with any supplied definitions, go in the file's footer
    metadata with their extents as given. Encoding finishes before an
    existing catalog is replaced.

    Args:
        rows: Item table, as `create_catalog` or `open_vector` returns it.
        path: Output path or URL ending in `.parquet` or `.geoparquet`.
        collections: Additional definitions; conflicting definitions of the same ID fail.
            Ones no row names are ignored; supplied definitions are preserved.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Shared GeoParquet options, with STAC representation
            constraints checked before passing codec and Parquet options on.

    Returns:
        The written file, carrying its storage options.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        ValueError: `rows` is not an item table, or the suffix is wrong.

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
    **write_options: Any,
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

    parquet_options = resolve_parquet_options(**write_options)
    row_group_size = parquet_options.pop("row_group_size", None)
    destination = storage.create_upath(path, storage_options)
    storage.check_destination(destination, geoparquet.SUFFIXES, overwrite=overwrite)

    table = to_arrow(rows)
    # The dependency writes each Arrow batch as a row group; keep its footer encoder.
    batches = table
    if row_group_size is not None:
        batches = table.to_reader(max_chunksize=row_group_size)

    # Filtering rows can leave unreferenced Collections in the table's attrs.
    named = set(rows["collection"].dropna()) if "collection" in rows else set()
    stored = {key: value for key, value in definitions.items() if key in named}

    with storage.stage_replacement(destination, overwrite=overwrite) as local:
        to_parquet(
            batches,
            local,
            collections=stored or None,
            filesystem=None,
            **parquet_options,
        )

        yield destination


# Settings the STAC encoding fixes, and the only value each may be given as.
_FIXED_OPTIONS = {
    "index": False,
    "geometry_encoding": "WKB",
    "write_covering_bbox": True,
}
# Keywords this writer supplies to the dependency itself.
_MANAGED_OPTIONS = {
    "collections",
    "collection_metadata",
    "filesystem",
    "schema_version",
}


def resolve_parquet_options(**write_options: Any) -> dict[str, Any]:
    """Check GeoParquet options against the STAC encoding and flatten them.

    Args:
        **write_options: Shared GeoParquet write options.

    Returns:
        Keywords for `stac_geoparquet.arrow.to_parquet`, a dependency API
        taking open-ended Parquet keywords, plus `row_group_size` when given.

    Raises:
        ValueError: An option contradicts the STAC encoding.
        TypeError: `parquet_options` repeats or overrides a managed setting.

    Examples:
        >>> resolve_parquet_options(compression="zstd", index=False)
        {'compression': 'zstd'}
    """
    options = dict(write_options)
    for key, required in _FIXED_OPTIONS.items():
        given = options.pop(key, None)
        if given is not None and given != required:
            raise ValueError(f"STAC GeoParquet requires {key}={required!r}")

    version = options.get("schema_version")
    if version is None:
        options.pop("schema_version", None)
    elif version not in ("1.0.0", "1.1.0"):
        raise ValueError("STAC GeoParquet schema_version must be 1.0.0 or 1.1.0")

    parquet_options = dict(options.pop("parquet_options", {}))
    conflicts = set(parquet_options) & (
        set(options) | set(_FIXED_OPTIONS) | _MANAGED_OPTIONS
    )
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
