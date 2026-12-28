"""Open and write GeoJSON and GeoPackage through GeoPandas' OGR engine.

A GeoPackage keeps the frame's CRS and stores its `attrs` as layer metadata.
GeoJSON writes WGS84 coordinates and omits frame metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, TypedDict, Unpack, cast

import geopandas as gpd
import orjson
import pyogrio
from upath import UPath

from geosave.geodata.io import storage
from geosave.geodata.io.vector import GEOJSON_SUFFIXES, GEOPACKAGE_SUFFIXES
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    from geosave.typing import GeoDataFrame


# The layer metadata item holding the frame's attrs, as JSON.
_ATTRS_ITEM = "geosave_attrs"


class OGROpenOptions(TypedDict, total=False):
    """Optional GeoPandas behavior when opening GeoJSON or a GeoPackage layer.

    Omitted keys use GeoPandas and pyogrio defaults. Spatial filters select
    features; they do not clip their geometries.

    Attributes:
        columns: Property columns to read; an empty list keeps only geometry.
            None reads all properties.
        bbox: Feature filter `(minx, miny, maxx, maxy)` in the file's CRS.
            Mutually exclusive with `mask`.
        mask: Geometry, GeoSeries, GeoDataFrame, or GeoJSON geometry selecting
            intersecting features. GeoPandas reprojects objects carrying a CRS;
            bare geometries must use the file's CRS. Cannot combine with `bbox`.
        rows: Read the first N features with an integer, or a feature-position
            slice. None reads all matching features.
        engine_options: Extra pyogrio read keywords, such as `use_arrow`. Do
            not repeat direct options or set `engine` or `ignore_geometry` here.
    """

    columns: list[str] | None
    bbox: tuple[float, float, float, float] | None
    mask: Any
    rows: int | slice | None
    engine_options: dict[str, Any]


class OGRWriteOptions(TypedDict, total=False):
    """Optional GeoPandas behavior when writing GeoJSON or a GeoPackage layer.

    Omitted keys use GeoPandas and pyogrio defaults.

    Attributes:
        index: Write the pandas index as property columns when True; False
            omits it. None lets GeoPandas choose based on the index type.
        promote_to_multi: Convert single geometries to their multi
            equivalents. None lets pyogrio choose for the format.
        nan_as_null: Write floating-property NaNs as missing values; exact
            handling depends on the format's driver.
        metadata: Layer metadata with string keys and values. A GeoPackage
            stores it; GeoJSON has no slot for it.
        engine_options: Extra pyogrio write keywords or GDAL driver options.
            Do not set `engine` or repeat direct options here.
    """

    index: bool | None
    promote_to_multi: bool | None
    nan_as_null: bool
    metadata: dict[str, str] | None
    engine_options: dict[str, Any]


def open_geojson(
    source: URLPath,
    *,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[OGROpenOptions],
) -> GeoDataFrame:
    """Open the features of one GeoJSON file.

    Args:
        source: Local path, URL, or UPath, read through its filesystem.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported GeoPandas and pyogrio read options.

    Returns:
        GeoDataFrame on the CRS the file names.

    Raises:
        TypeError: An option is unsupported or supplied twice.
        ValueError: The result lacks geometry or an engine option sets the engine.

    Examples:
        >>> open_geojson("plots.geojson", bbox=(110.0, -8.0, 111.0, -7.0))
    """
    options = _merge_engine_options(**open_options)
    path = storage.create_upath(source, storage_options)

    with path.open("rb") as handle:
        return _open_features(handle, **options)


def write_geojson(
    gdf: gpd.GeoDataFrame,
    path: URLPath,
    *,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[OGRWriteOptions],
) -> UPath:
    """Write one GeoDataFrame as a GeoJSON file.

    The writer reprojects the geometry to WGS84 and omits frame `attrs`.
    Use GeoPackage to preserve both the CRS and the frame's `attrs`.

    Args:
        gdf: Frame to write.
        path: Output path or fsspec URL ending in `.geojson` or `.json`.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Supported GeoPandas and pyogrio write options.

    Returns:
        The written file, carrying its storage options.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        TypeError: An option is unsupported or supplied twice.
        ValueError: The suffix is wrong, or `engine_options` names an engine.

    Examples:
        >>> write_geojson(plots, "plots.geojson")
        PosixUPath('plots.geojson')
    """
    options = _merge_engine_options(**write_options)
    destination = storage.resolve_destination(
        path, GEOJSON_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    features = gdf.to_crs("EPSG:4326")
    with storage.stage_replacement(destination, overwrite=overwrite) as local:
        features.to_file(local, driver="GeoJSON", engine="pyogrio", **options)

    return destination


def open_geopackage(
    source: URLPath,
    *,
    layer: str | None = None,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[OGROpenOptions],
) -> GeoDataFrame:
    """Open one GeoPackage layer as a GeoDataFrame.

    GDAL reads local files directly. A remote file is downloaded once for
    layer selection, feature filtering and metadata access.

    Args:
        source: Local path, URL, or UPath, read through its filesystem.
        layer: Layer name. None selects the layer only when exactly one exists.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported GeoPandas and pyogrio read options.

    Returns:
        GeoDataFrame on the CRS the selected layer names, with the `attrs`
        `write_geopackage` stored.

    Raises:
        TypeError: An option is unsupported or supplied twice.
        ValueError: `layer` is ambiguous, the result lacks geometry or an
            engine option sets the engine.

    Examples:
        >>> open_geopackage("survey.gpkg", layer="plots").attrs
        {'title': 'Plots'}
    """
    options = _merge_engine_options(**open_options)
    path = storage.create_upath(source, storage_options)

    with storage.local_read_path(path) as local:
        if layer is None:
            layer = _select_only_layer(local)

        frame = _open_features(local, layer=layer, **options)
        frame.attrs.update(_open_layer_attrs(local, layer))

    return frame


def write_geopackage(
    gdf: gpd.GeoDataFrame,
    path: URLPath,
    *,
    layer: str | None = None,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[OGRWriteOptions],
) -> UPath:
    """Write a GeoPackage containing one layer.

    A GeoPackage holds the frame in its own CRS, so nothing is reprojected.
    The frame's `attrs` are stored as layer metadata and read back by
    `open_geopackage`.

    Args:
        gdf: Frame to write.
        path: Output path or fsspec URL ending in `.gpkg`.
        layer: Layer name. None names the layer after the file stem.
        overwrite: Replace the entire file, including all existing layers.
        storage_options: Options for the filesystem a URL names.
        **write_options: Supported GeoPandas and pyogrio write options.

    Returns:
        The written file, carrying its storage options.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        TypeError: An option is unsupported or supplied twice, or a frame
            attribute cannot be serialized as JSON.
        ValueError: The suffix is wrong, or `engine_options` names an engine.

    Examples:
        >>> write_geopackage(plots, "survey.gpkg", layer="plots")
        PosixUPath('survey.gpkg')
    """
    options = _merge_engine_options(**write_options)
    destination = storage.resolve_destination(
        path, GEOPACKAGE_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    options["metadata"] = _format_layer_metadata(gdf, options.get("metadata"))
    options["layer"] = layer if layer is not None else destination.stem

    # Writing directly into an existing GeoPackage would retain unrelated layers.
    with storage.stage_replacement(destination, overwrite=overwrite) as local:
        gdf.to_file(local, driver="GPKG", engine="pyogrio", **options)

    return destination


def _open_features(source: Path | IO[bytes], **options: Any) -> GeoDataFrame:
    """Open spatial features and reject nonspatial layers or disabled geometry."""
    frame = gpd.read_file(source, engine="pyogrio", **options)
    if not isinstance(frame, gpd.GeoDataFrame):
        raise ValueError("A vector read requires a layer with geometry enabled")

    return cast("GeoDataFrame", frame)


def _select_only_layer(path: Path) -> str:
    """Get a GeoPackage layer name when it is unambiguous.

    Args:
        path: Local GeoPackage file.

    Returns:
        The layer's name.

    Raises:
        ValueError: The file holds no layer, or several.
    """
    names = [str(name) for name in gpd.list_layers(path)["name"]]
    if len(names) != 1:
        raise ValueError(
            f"GeoPackage {path.name!r} contains layers {names}; select one with layer="
        )

    return names[0]


def _format_layer_metadata(
    gdf: gpd.GeoDataFrame, metadata: dict[str, str] | None
) -> dict[str, str] | None:
    """Add the frame's attrs, as one JSON item, to the layer metadata.

    Args:
        gdf: Frame about to be written.
        metadata: Layer metadata the caller supplies.

    Returns:
        The caller's metadata with the attrs under `geosave_attrs`, or the
        metadata unchanged for a frame without attrs.

    Raises:
        TypeError: A frame attribute cannot be serialized as JSON.
    """
    if not gdf.attrs:
        return metadata

    text = orjson.dumps(gdf.attrs, option=orjson.OPT_SERIALIZE_NUMPY).decode()
    return {**(metadata or {}), _ATTRS_ITEM: text}


def _open_layer_attrs(path: Path, layer: str) -> dict[str, Any]:
    """Read the frame attrs `_format_layer_metadata` stored on a layer.

    Args:
        path: Local GeoPackage file.
        layer: The layer read.

    Returns:
        The stored attrs, empty for a layer that states none.
    """
    metadata = pyogrio.read_info(path, layer=layer)["layer_metadata"] or {}
    if _ATTRS_ITEM not in metadata:
        return {}

    return orjson.loads(metadata[_ATTRS_ITEM])


def _merge_engine_options(**options: Any) -> dict[str, Any]:
    """Join typed options with `engine_options`, refusing any given twice.

    Args:
        **options: Read or write options, possibly holding `engine_options`.

    Returns:
        Keywords for `gpd.read_file` or `GeoDataFrame.to_file`; a dependency
        API taking open-ended keywords.

    Raises:
        TypeError: A key is both a typed option and an engine option.
        ValueError: An engine option selects an engine or disables geometry.

    Examples:
        >>> _merge_engine_options(rows=5, engine_options={"use_arrow": True})
        {'rows': 5, 'use_arrow': True}
    """
    engine_options = dict(options.pop("engine_options", {}))
    for managed in ("engine", "ignore_geometry"):
        if managed in engine_options:
            raise ValueError(f"engine_options must not contain {managed}")

    if repeated := sorted(options.keys() & engine_options.keys()):
        raise TypeError(
            f"{repeated} given both directly and in engine_options; pass each once"
        )

    return {**options, **engine_options}
