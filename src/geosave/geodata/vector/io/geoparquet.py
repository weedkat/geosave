"""Open and write GeoParquet vector files.

GeoPandas reads both features and STAC Items through PyArrow. The STAC
writer supplies extra footer metadata that this reader restores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, cast

import geopandas as gpd
import orjson
import pandas as pd
import pyarrow.parquet as pq
import typing_extensions
from upath import UPath

from geosave.geodata.utils import storage
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    from geosave.typing import GeoDataFrame

SUFFIXES = (".parquet", ".geoparquet")


@dataclass(frozen=True)
class ParquetFooter:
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


def open_footer(path: UPath) -> ParquetFooter:
    """Read a GeoParquet file's footer through its filesystem.

    Args:
        path: The Parquet file.

    Returns:
        The primary geometry column and STAC catalog information.

    Examples:
        >>> open_footer(storage.create_upath("plots.parquet")).geometry_column
        'geometry'
    """
    from geosave.geodata.stac.catalog.layout import ITEM_COLUMNS

    with path.open("rb") as handle:
        footer = pq.read_metadata(handle)

    columns = footer.schema.to_arrow_schema().names
    metadata = footer.metadata or {}
    geometry_column = None
    if b"geo" in metadata:
        geometry_column = orjson.loads(metadata[b"geo"])["primary_column"]

    stac = None
    if b"stac-geoparquet" in metadata:
        stac = orjson.loads(metadata[b"stac-geoparquet"])

    return ParquetFooter(
        has_item_columns=all(name in columns for name in ITEM_COLUMNS),
        geometry_column=geometry_column,
        stac=stac,
    )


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
    from geosave.geodata.stac.catalog.layout import FOOTER_KEY

    path = storage.create_upath(source, storage_options)
    footer = open_footer(path)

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
        from .stac_geoparquet import resolve_hrefs

        frame = resolve_hrefs(frame, path.absolute())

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
    from geosave.geodata.vector.rules import catalog as catalog_rules

    gdf.gs.validate(catalog_rules.plain_features)

    parquet_options = cast("dict[str, Any]", write_options.pop("parquet_options", {}))
    if not parquet_options.get("store_schema", True):
        raise ValueError(
            "GeoParquet requires store_schema=True to retain geometry metadata"
        )

    destination = storage.create_upath(path, storage_options)
    storage.check_destination(destination, SUFFIXES, overwrite=overwrite)
    storage.create_parent(destination)

    gdf.to_parquet(
        destination.path,
        filesystem=destination.fs,
        **write_options,
        **parquet_options,
    )

    return destination
