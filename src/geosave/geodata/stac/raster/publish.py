"""Publish named raster assets on their native grids, one STAC Item per observation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import shapely
import xarray as xr
from odc.geo.geom import Geometry

from geosave.geodata.conventions import (
    DEFAULT_ITEM_ID_TEMPLATE,
    END_DATETIME,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.raster.io import geotiff
from geosave.geodata.raster.io.geotiff import COGWriteOptions
from geosave.geodata.raster.rules import common
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac.item import StacItem
from geosave.geodata.utils import storage

from .assets import asset_bands, attach_raster

if TYPE_CHECKING:
    import geopandas as gpd
    import numpy as np
    from odc.geo.geobox import GeoBox
    from upath import UPath

    from geosave.typing import StorageOptions, URLPath


def publish_items(
    assets: Mapping[str, xr.DataArray],
    root: URLPath,
    *,
    id_template: str = DEFAULT_ITEM_ID_TEMPLATE,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    cog_options: COGWriteOptions | Mapping[str, Any] | None = None,
) -> list[StacItem]:
    """Write one COG per named array and observation, then return the Items.

    The keys name files under `<root>/<item id>/<key>.tif`. A `band` axis
    gives the ordered bands within that file. Each array keeps its own grid.
    The Item covers their combined footprint and carries their marked STAC
    properties. Catalog creation and storage are separate operations.

    Args:
        assets: Named georeferenced arrays with the same observation dates.
            Use `ds[["red", "nir"]].gs.to_array()` for a multiband file.
        root: Destination directory or URL prefix.
        id_template: `GeoRegion.format` template for unique Item IDs.
            The default uses the start date. A literal ID suits a single date.
        overwrite: Replace existing files at the same paths.
        storage_options: Filesystem options for the destination.
        cog_options: GDAL creation options as `gs.io.COGWriteOptions` or a mapping.

    Returns:
        One Item per position along `time` in input order. A scalar date
        or observation period yields a list of one Item.

    Raises:
        ValueError: An asset lacks a date, observations disagree, IDs repeat,
            or a file cannot represent its bands.
        FileExistsError: A COG exists and overwrite is false.

    Examples:
        >>> items = gs.stac.raster.publish_items(
        ...     {"image": reflectance.gs.to_array(), "scl": scl}, "assets",
        ...     cog_options={"compress": "DEFLATE"},
        ... )
        >>> catalog = gs.stac.create_catalog(items)
    """
    rasters = {}
    for key, array in assets.items():
        name = array.name if array.name is not None else key
        rasters[key] = array.to_dataset(name=name)

    return publish_datasets(
        rasters,
        root,
        id_template=id_template,
        overwrite=overwrite,
        storage_options=storage_options,
        cog_options=cog_options,
    )


def publish_datasets(
    rasters: Mapping[str, xr.Dataset],
    root: URLPath,
    *,
    id_template: str,
    overwrite: bool,
    storage_options: StorageOptions | None,
    cog_options: COGWriteOptions | Mapping[str, Any] | None,
) -> list[StacItem]:
    """Publish one Dataset per file, including the native leaves of a DataTree."""
    items, files = prepare_items(
        rasters, storage.create_upath(root, storage_options), id_template=id_template
    )
    write_assets(files, overwrite=overwrite, cog_options=cog_options)
    return items


def _check_file_component(name: str) -> None:
    """Keep Item IDs and asset keys as single destination path components."""
    if not name or name in {".", ".."} or any(char in name for char in "/\\"):
        raise ValueError(f"Expected a single file-name component, got {name!r}")


def _observation_region(
    assets: Mapping[str, xr.Dataset], footprint: Geometry
) -> GeoRegion:
    """Require a single shared instant or period across the assets of one Item."""
    period = None
    for key, raster in assets.items():
        coords = raster.coords
        if (START_DATETIME in coords) != (END_DATETIME in coords):
            raise ValueError(
                "Observation periods need both start_datetime and end_datetime"
            )
        for name in (TIME_COORDINATE, START_DATETIME, END_DATETIME):
            if name in coords and coords[name].ndim:
                raise ValueError(f"Observation coordinate {name!r} must be scalar")

        dates = raster.gs.timespan
        if dates is None:
            raise ValueError(f"Asset {key!r} needs a date or observation period")
        if period is not None and dates != period:
            raise ValueError(f"Asset {key!r} disagrees on the observation period")
        if TIME_COORDINATE in coords and START_DATETIME in coords:
            label = cast("np.datetime64", coords[TIME_COORDINATE].to_numpy()[()])
            time = pd.Timestamp(label)
            if not dates[0] <= time <= dates[1]:
                raise ValueError(f"Asset {key!r} time falls outside its period")
        period = dates

    return GeoRegion(footprint, timespan=period)


def prepare_items(
    rasters: Mapping[str, xr.Dataset],
    root: UPath,
    *,
    id_template: str,
) -> tuple[list[StacItem], list[dict[UPath, xr.Dataset]]]:
    """Describe all observations before a caller writes pixels or stages a catalog."""
    if not rasters:
        raise ValueError("Publication needs at least one raster asset")

    rasters = {key: asset_bands(raster) for key, raster in rasters.items()}
    times = next(iter(rasters.values())).gs.times
    if times is not None and times.empty:
        raise ValueError("The time dimension has no observations")

    grids = set()
    for key, raster in rasters.items():
        _check_file_component(key)
        if not raster.data_vars:
            raise ValueError(f"Asset {key!r} needs at least one band")
        raster.gs.validate(common.georeferenced)
        grids.add(cast("GeoBox", raster.gs.geobox))

        timeline = raster.gs.times
        if (times is None and timeline is not None) or (
            times is not None and not times.equals(timeline)
        ):
            raise ValueError(f"Asset {key!r} does not share the observation timeline")

        dims: set[str] = set(raster.gs.spatial_dims or ())
        if times is not None:
            dims.add(TIME_COORDINATE)
        for variable in raster.data_vars.values():
            if set(variable.dims) != dims:
                raise ValueError(
                    f"Asset {key!r} needs two spatial dimensions per observation"
                )

    grid = next(iter(grids)) if len(grids) == 1 else None
    if grid is not None:
        footprint = grid.extent
    else:
        polygons = [box.extent.to_crs("EPSG:4326").geom for box in grids]
        footprint = Geometry(shapely.union_all(polygons), "EPSG:4326")

    items = []
    files_by_id: dict[str, dict[UPath, xr.Dataset]] = {}
    for index in range(len(times) if times is not None else 1):
        assets = rasters
        if times is not None:
            assets = {
                key: raster.isel({TIME_COORDINATE: index})
                for key, raster in rasters.items()
            }

        region = _observation_region(assets, footprint)
        item_id = region.format(id_template, geobox=grid)
        _check_file_component(item_id)
        if item_id in files_by_id:
            raise ValueError(
                f"Repeated Item id {item_id!r}. Choose an id_template that "
                "distinguishes observations."
            )

        properties = {}
        for key, raster in assets.items():
            for name, value in raster.gs.read_stac_properties().items():
                if name in properties and properties[name] != value:
                    raise ValueError(
                        f"Asset {key!r} disagrees on Item property {name!r} for {item_id!r}"
                    )
                properties[name] = value

        item = StacItem.from_region(region, id=item_id, properties=properties)
        files = {}
        for key, raster in assets.items():
            path = root / item_id / f"{key}.tif"
            attach_raster(item, key, raster, str(path.absolute()), with_eo=True)
            files[path] = raster
        items.append(item)
        files_by_id[item_id] = files

    return items, list(files_by_id.values())


def write_assets(
    observations: Sequence[dict[UPath, xr.Dataset]],
    *,
    overwrite: bool = False,
    cog_options: COGWriteOptions | Mapping[str, Any] | None = None,
) -> None:
    """Check all destinations before encoding and writing one observation at a time."""
    options: dict[str, Any] = dict(cog_options or {})
    unknown = options.keys() - COGWriteOptions.__optional_keys__
    if unknown:
        raise ValueError(f"Unknown COG creation options: {sorted(unknown)}")

    if not overwrite:
        for files in observations:
            for path in files:
                storage.refuse_existing(path, overwrite=False)

    # Stacking eager bands can copy pixels. Keep only one date's stacks.
    for files in observations:
        geotiff.write_files(
            files, driver="COG", compute=True, overwrite=overwrite, **options
        )


def publish_catalog(
    assets: Mapping[str, xr.Dataset],
    destination: URLPath,
    *,
    id_template: str,
    overwrite: bool,
) -> gpd.GeoDataFrame:
    """Write dated COGs under a fresh prefix and commit the catalog last."""
    from uuid import uuid4
    from geosave.geodata.stac.catalog.table import create_catalog
    from geosave.geodata.vector.io.stac_geoparquet import stage_catalog

    root = storage.create_upath(destination)
    items, files = prepare_items(
        assets, root / "assets" / uuid4().hex, id_template=id_template
    )
    catalog = create_catalog(items)
    with stage_catalog(catalog, root / "catalog.parquet", overwrite=overwrite):
        write_assets(files)

    return catalog
