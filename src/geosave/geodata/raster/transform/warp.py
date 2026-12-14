"""Destination grids and resampling inputs for raster accessors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.overlap import compute_output_geobox
from odc.geo.xr import xr_crs_coord

from geosave.geodata.raster import attrs
from geosave.geodata.raster.rules.common import georeferenced
from .packing import prepare_for_warp, storage_encoding


if TYPE_CHECKING:
    from odc.geo import SomeCRS, SomeResolution

# Kernel names odc forwards to rasterio.warp.Resampling.
type Resampling = Literal[
    "nearest",
    "bilinear",
    "cubic",
    "cubic_spline",
    "lanczos",
    "average",
    "mode",
    "max",
    "min",
    "med",
    "q1",
    "q3",
    "sum",
    "rms",
]


def reproject(
    variable: xr.DataArray,
    how: GeoBox | SomeCRS,
    *,
    resolution: SomeResolution | None = None,
    resampling: Resampling = "nearest",
) -> xr.DataArray:
    """Reproject one array through ODC, returning spatial axes last."""
    source = cast("GeoBox", variable.gs.geobox)
    if isinstance(how, GeoBox):
        geobox = how
    else:
        georeferenced(variable)
        geobox = compute_output_geobox(
            source, how, resolution="auto" if resolution is None else resolution
        )

    spatial_last = variable.transpose(
        ..., *cast("tuple[str, str]", variable.gs.spatial_dims)
    )
    if geobox == source:
        return spatial_last

    packing = variable.gs.packing
    fill = None
    if packing is not None:
        spatial_last = prepare_for_warp(spatial_last, packing)
        fill = packing.nodata

    if fill is None and variable.dtype.kind == "f":
        fill = np.nan

    if fill is None and variable.dtype.kind in "iu":
        # Zero can be a valid measurement or class. Check the destination
        # footprint before GDAL can fill uncovered integer cells with zero.
        footprint = geobox.extent
        if source.crs is not None and source.crs != geobox.crs:
            footprint = geobox.footprint(source.crs)
        if not source.extent.covers(footprint):
            raise ValueError(
                f"The destination extends beyond {variable.name!r}. "
                "Declare an unused integer code with .gs.write_nodata() "
                "before reprojecting."
            )

    # ODC infers the source again when warping. Supply the exact affine for
    # a rotated strip whose singleton axis has no second center for spacing.
    if source != spatial_last.odc.geobox:
        odc = spatial_last.odc
        name = odc.crs_coord.name
        crs_coord = xr_crs_coord(
            cast("SomeCRS", source.crs), name=name, transform=source.transform
        )
        spatial_last = spatial_last.drop_vars(odc.spatial_dims).assign_coords(
            {name: crs_coord}
        )

    pixels = spatial_last.odc.reproject(
        geobox, resampling=resampling, src_nodata=fill, dst_nodata=fill
    )
    pixels = pixels.rename(variable.name)

    # ODC rewrites nodata and drops the storage recipe along with the old grid.
    if packing is not None:
        pixels = attrs.stamp_attrs(pixels, packing)

    pixels.encoding.update(storage_encoding(variable))

    return pixels
