"""Describe a raster file on a PySTAC Item from its stored band metadata."""

import pystac
import xarray as xr

from geosave.geodata.conventions import BAND_DIMENSION
from geosave.geodata.raster.transform.packing import storage_flags
from geosave.geodata.stac.extensions import classification, eo, projection
from geosave.geodata.stac.extensions import raster as raster_extension


def asset_bands(raster: xr.Dataset) -> xr.Dataset:
    """Give the COG writer one variable per band without stacking eager pixels."""
    if BAND_DIMENSION not in raster.dims:
        return raster

    if len(raster.data_vars) != 1:
        raise ValueError("One asset must hold a band stack or separate band variables")

    (stack,) = raster.data_vars.values()
    bands = stack.gs.to_dataset()
    bands.attrs = {**raster.attrs, **bands.attrs}
    return bands


def attach_raster(
    item: pystac.Item,
    key: str,
    raster: xr.Dataset,
    href: str,
    *,
    roles: list[str] | None = None,
    media_type: str = pystac.MediaType.COG,
    title: str | None = None,
    with_proj: bool = True,
    with_raster: bool = True,
    with_eo: bool = False,
) -> pystac.Asset:
    """Attach raster metadata to an asset of a native Item."""
    if title is None and len(raster.data_vars) == 1:
        title = next(iter(raster.data_vars.values())).attrs.get("long_name")

    # Validate stored values before attaching the asset to the caller's Item.
    bands = []
    if with_raster:
        for variable in raster.data_vars.values():
            bands.append(
                (raster_extension.build_band(variable), storage_flags(variable))
            )

    asset = pystac.Asset(
        href,
        title=title,
        media_type=media_type,
        roles=roles or ["data"],
    )
    # An extension declares its schema on the Item an asset belongs to.
    item.add_asset(key, asset)

    if with_proj:
        projection.write_asset(asset, raster.gs.geobox)
    if with_raster:
        raster_bands = []
        for band, flags in bands:
            classification.write_band(asset, band, flags)
            raster_bands.append(band)
        raster_extension.write_asset(asset, raster_bands)
    if with_eo:
        eo_bands = []
        for variable in raster.data_vars.values():
            eo_bands.append(eo.build_band(variable))
        eo.write_asset(asset, eo_bands)
    return asset
