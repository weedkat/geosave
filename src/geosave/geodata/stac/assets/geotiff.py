"""Attach existing GeoTIFFs or save the COG assets of one STAC Item."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import pystac
import xarray as xr
from upath import UPath

from geosave.errors import RasterValidationError
from geosave.geodata.io import storage
from geosave.geodata.io.raster.geotiff import GeoTIFFMetadata
from geosave.geodata.io.raster.rasterio import open_geotiff_metadata
from geosave.geodata.stac.extensions import classification, eo, projection, raster

if TYPE_CHECKING:
    from collections.abc import Mapping

    from geosave.geodata.io.raster.rasterio import COGWriteOptions
    from geosave.typing import Raster, URLPath


def add_asset(
    item: pystac.Item,
    key: str,
    path: UPath,
    metadata: GeoTIFFMetadata,
    *,
    media_type: str | None = None,
    roles: list[str] | None = None,
    title: str | None = None,
    with_proj: bool = True,
    with_raster: bool = True,
    with_eo: bool = True,
) -> pystac.Asset:
    """Attach one file with the grid and bands in their stored order."""
    if with_proj and metadata.grid.crs is None:
        raise RasterValidationError(
            f"GeoTIFF {path} has no CRS for the Projection extension"
        )
    if title is None and len(metadata.bands) == 1:
        band = metadata.bands[0]
        title = band.tags.get("long_name") or band.description
    if media_type is None:
        media_type = (
            pystac.MediaType.COG if metadata.is_cog else pystac.MediaType.GEOTIFF
        )

    bands = []
    spectral = []
    for band in metadata.bands:
        if with_raster:
            stored = raster.build_band(
                band.dtype.name,
                nodata=metadata.nodata,
                scale=band.scale,
                offset=band.offset,
                unit=band.unit,
            )
            legend = xr.DataArray(attrs=metadata.band_flags(band)).gs
            classes = classification.build_classes(
                legend.class_map or {}, legend.color_map or {}
            )
            bands.append((stored, classes))
        if with_eo:
            spectral.append(
                eo.build_band(
                    band.name,
                    description=band.tags.get("long_name"),
                    common_name=band.tags.get("common_name"),
                    center_wavelength=band.center_wavelength,
                    full_width_half_max=band.full_width_half_max,
                )
            )

    asset = pystac.Asset(
        str(path.absolute()),
        title=title,
        media_type=media_type,
        roles=["data"] if roles is None else roles,
    )
    # PySTAC declares each extension on the Item that owns the Asset.
    item.add_asset(key, asset)
    if with_proj:
        projection.write_asset(asset, metadata.grid)
    if with_raster:
        for stored, classes in bands:
            classification.write_band(asset, stored, classes)
        raster.write_asset(asset, [stored for stored, _ in bands])
    if with_eo:
        eo.write_asset(asset, spectral)
    return asset


def write_cog_assets(
    item: pystac.Item,
    rasters: Mapping[str, Raster],
    save_to: URLPath,
    *,
    overwrite: bool = False,
    cog_options: COGWriteOptions | None = None,
) -> None:
    """Prepare all COGs and their STAC metadata before publishing any file."""
    for name in (item.id, *rasters):
        if name in {"", ".", ".."} or "/" in name or "\\" in name:
            raise ValueError(f"Expected a single file-name component, got {name!r}")

    folder = storage.create_upath(save_to) / item.id
    with ExitStack() as pending:
        for key, source in rasters.items():
            path = folder / f"{key}.tif"
            # For remote paths the staging context checks again only at upload.
            storage.refuse_existing(path, overwrite=overwrite)
            local = pending.enter_context(
                storage.stage_replacement(path, overwrite=overwrite)
            )
            saved = source.gs.to_cog(local, **(cog_options or {}))
            # Inspect the actual stored bands locally, but link their final location.
            add_asset(item, key, path, open_geotiff_metadata(saved))


def write_dataset_cogs(
    item: pystac.Item,
    ds: xr.Dataset,
    save_to: URLPath,
    *,
    overwrite: bool = False,
    cog_options: COGWriteOptions | None = None,
) -> None:
    """Keep Dataset-level metadata on each spatial band's COG."""
    bands = ds.gs.spatial_vars
    # Keep nonspatial variables so each file records the time bounds.
    rasters = {
        str(name): ds.drop_vars([other for other in bands if other != name])
        for name in bands
    }
    if len(rasters) != len(bands):
        raise ValueError("Dataset variable names must produce distinct asset keys")
    write_cog_assets(
        item, rasters, save_to, overwrite=overwrite, cog_options=cog_options
    )
