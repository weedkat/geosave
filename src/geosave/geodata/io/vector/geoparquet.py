"""Open and write GeoParquet vector files.

GeoPandas reads both features and STAC Items through PyArrow. The STAC
writer supplies extra footer metadata that this reader restores.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, cast

import geopandas as gpd
import orjson
import pandas as pd
import pyarrow.parquet as pq
import typing_extensions
from upath import UPath

from geosave.geodata.io import storage
from geosave.geodata.io.vector import GEOPARQUET_SUFFIXES
from geosave.geodata.vector.rules import catalog as catalog_rules
from geosave.geodata.vector.utils.arrow import read_assets, to_arrow
from geosave.geodata.vector.utils.collections import (
    FOOTER_KEY,
    merge_collections,
)
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    import pystac

    from geosave.typing import GeoDataFrame


@dataclass(frozen=True)
class _ParquetFooter:
    """What a GeoParquet file's footer states, read without its rows.

    Attributes:
        has_item_columns: Whether the file holds all required STAC Item columns.
        geometry_column: The primary geometry column, or None for a table
            without GeoParquet metadata.
        stac: The `stac-geoparquet` metadata of an Item table, or None.
    """

    has_item_columns: bool
    geometry_column: str | None
    stac: dict[str, Any] | None


def _open_footer(path: UPath) -> _ParquetFooter:
    """Read a GeoParquet file's footer through its filesystem.

    Args:
        path: The Parquet file.

    Returns:
        The primary geometry column and STAC catalog information.

    Examples:
        >>> _open_footer(storage.create_upath("plots.parquet")).geometry_column
        'geometry'
    """
    with path.open("rb") as handle:
        footer = pq.read_metadata(handle)

    columns = footer.schema.to_arrow_schema().names
    metadata = footer.metadata or {}
    geometry_column = None
    if b"geo" in metadata:
        geometry_column = orjson.loads(metadata[b"geo"])["primary_column"]

    stac_metadata = metadata.get(FOOTER_KEY.encode())

    return _ParquetFooter(
        has_item_columns=all(name in columns for name in catalog_rules.ITEM_COLUMNS),
        geometry_column=geometry_column,
        stac=orjson.loads(stac_metadata) if stac_metadata is not None else None,
    )


def _resolve_hrefs(rows: GeoDataFrame, source: UPath) -> GeoDataFrame:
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
        relative = ~hrefs.str.match(catalog_rules.ABSOLUTE_HREF.pattern, na=True)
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


class GeoParquetOpenOptions(TypedDict, total=False):
    """Optional GeoPandas behavior when opening GeoParquet.

    Omitted keys use GeoPandas or PyArrow defaults. GeoSave supplies the
    UPath's filesystem explicitly instead of asking PyArrow to choose one.

    Attributes:
        columns: Attribute columns to read; the primary geometry column is
            retained. None reads all columns; [] reads only geometry.
        bbox: Feature filter `(minx, miny, maxx, maxy)` in the stored CRS;
            requires covering-bbox metadata written with `write_covering_bbox`.
        to_pandas_kwargs: Options for converting non-geometry Arrow columns to
            pandas, such as dtype-conversion settings.
        parquet_options: Extra `pyarrow.parquet.read_table` keywords. Do not
            repeat direct options or the filesystem GeoSave supplies.
    """

    columns: Sequence[str] | None
    bbox: tuple[float, float, float, float] | None
    to_pandas_kwargs: Mapping[str, object] | None
    parquet_options: dict[str, object]


def open_geoparquet(
    source: URLPath,
    *,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[GeoParquetOpenOptions],
) -> GeoDataFrame:
    """Open one local or fsspec-backed GeoParquet file.

    Args:
        source: Local path, fsspec URL, or UPath to GeoParquet.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported GeoPandas and Parquet read options.

    Returns:
        A GeoDataFrame with its primary geometry. For STAC Items, the
        reader restores the `stac-geoparquet` footer in `attrs` and
        resolves relative asset hrefs against the file path.

    Raises:
        TypeError: An option is unsupported, or repeated in `parquet_options`.

    Examples:
        >>> open_geoparquet("plots.parquet", columns=["name"]).columns
        Index(['name', 'geometry'], dtype='object')
    """
    path = storage.create_upath(source, storage_options)
    footer = _open_footer(path)

    columns = open_options.get("columns")
    if columns is not None:
        selected = list(columns)
        geometry = footer.geometry_column
        if geometry is not None and geometry not in selected:
            selected.append(geometry)
        open_options["columns"] = selected

    if footer.has_item_columns:
        # Preserve nested Arrow types when the catalog is written again.
        caller_kwargs = open_options.get("to_pandas_kwargs") or {}
        open_options["to_pandas_kwargs"] = {
            "types_mapper": pd.ArrowDtype,
            **caller_kwargs,
        }

    parquet_options = cast("dict[str, Any]", open_options.pop("parquet_options", {}))
    frame = gpd.read_parquet(
        path.path, filesystem=path.fs, **open_options, **parquet_options
    )
    frame = cast("GeoDataFrame", frame)

    if footer.stac is not None:
        frame.attrs[FOOTER_KEY] = footer.stac

    if footer.has_item_columns and "assets" in frame:
        frame = _resolve_hrefs(frame, path.absolute())

    return frame


class GeoParquetWriteOptions(typing_extensions.TypedDict, total=False, closed=True):
    """Optional GeoPandas behavior when writing GeoParquet.

    Omitted keys use GeoPandas or PyArrow defaults. For a STAC catalog,
    see `StacGeoParquetWriteOptions`.

    Attributes:
        index: Serialize the pandas index when True; False omits it. None
            follows GeoPandas' policy, keeping a RangeIndex in metadata only.
        compression: Named Parquet compression codec, or None for no compression.
        geometry_encoding: `"WKB"` for binary geometry or `"geoarrow"` for
            native single-geometry-type encoding in GeoParquet 1.1.
        write_covering_bbox: Write each feature's bounding box and covering
            metadata, enabling filtered reads with `bbox=`.
        schema_version: GeoParquet specification version. None leaves the
            choice to GeoPandas.
        parquet_options: Extra `pyarrow.parquet.write_table` keywords. Do not
            repeat options already supplied directly. Disabling store_schema
            is refused because GeoParquet requires its geometry metadata.
    """

    index: bool | None
    compression: Literal["snappy", "gzip", "brotli", "lz4", "zstd"] | None
    geometry_encoding: Literal["WKB", "geoarrow"]
    write_covering_bbox: bool
    schema_version: Literal["0.1.0", "0.4.0", "1.0.0-beta.1", "1.0.0", "1.1.0"] | None
    parquet_options: dict[str, object]


def write_geoparquet(
    gdf: gpd.GeoDataFrame,
    path: URLPath,
    *,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[GeoParquetWriteOptions],
) -> UPath:
    """Write one feature table to local or fsspec-backed GeoParquet.

    Use `rows.stac.to_geoparquet` or `write_stac_geoparquet` for STAC Items.

    Args:
        gdf: Feature table to write.
        path: Output path or URL ending in `.parquet` or `.geoparquet`.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Supported GeoPandas and Parquet write options.

    Returns:
        The written file, carrying its storage options.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        TypeError: An option is unsupported, or repeated in `parquet_options`.
        VectorValidationError: The rows contain STAC Items or catalog metadata.
        ValueError: `store_schema` is disabled or the suffix is wrong.

    Examples:
        >>> write_geoparquet(plots, "plots.parquet", compression="zstd")
        PosixUPath('plots.parquet')
    """
    gdf.gs.validate(catalog_rules.writable_as_plain_geoparquet)

    parquet_options = cast("dict[str, Any]", write_options.pop("parquet_options", {}))
    if not parquet_options.get("store_schema", True):
        raise ValueError(
            "GeoParquet requires store_schema=True to retain geometry metadata"
        )

    destination = storage.resolve_destination(
        path, GEOPARQUET_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )
    storage.create_parent(destination)

    gdf.to_parquet(
        destination.path,
        filesystem=destination.fs,
        **write_options,
        **parquet_options,
    )

    return destination


class StacGeoParquetWriteOptions(typing_extensions.TypedDict, total=False, closed=True):
    """Options for writing STAC Items with stac-geoparquet.

    Each Item has WKB geometry and a bounding box. The pandas index is omitted.

    Attributes:
        compression: Parquet compression codec, or None for no compression.
        schema_version: GeoParquet specification version. None leaves the
            choice to stac-geoparquet.
        parquet_options: Extra `pyarrow.parquet.ParquetWriter` keywords.
            Use `row_group_size` to limit rows per batch. The writer
            requires schema metadata to preserve Collections and geometry.
    """

    compression: Literal["snappy", "gzip", "brotli", "lz4", "zstd"] | None
    schema_version: Literal["1.0.0", "1.1.0"] | None
    parquet_options: dict[str, object]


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
    from stac_geoparquet.arrow import to_parquet

    definitions = merge_collections([rows], collections=collections or ())

    rows.stac.validate(
        catalog_rules.absolute_asset_hrefs,
        catalog_rules.unique_ids_per_collection,
        catalog_rules.defined_collections(definitions.keys()),
    )

    # Filtering the rows can leave unreferenced Collections in the frame's attrs.
    collection_ids = set(rows["collection"].dropna()) if "collection" in rows else set()
    stored = {key: value for key, value in definitions.items() if key in collection_ids}

    parquet_options = _stac_writer_options(**write_options)
    destination = storage.resolve_destination(
        path, GEOPARQUET_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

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

    return destination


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
