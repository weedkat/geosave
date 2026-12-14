"""Crop native rasters and pad them onto exact aligned grids."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import xarray as xr
from odc.geo import SomeCRS
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox, Geometry
from odc.geo.roi import roi_is_empty
from odc.geo.xr import xr_coords

from geosave.geodata.raster.rules import common as common_rules

if TYPE_CHECKING:
    from odc.geo.types import NormalizedSlice

type Padding = Literal["constant", "edge", "reflect", "wrap"]
type CropGeometry = Geometry | BoundingBox | gpd.GeoSeries | gpd.GeoDataFrame


def _read_geometry(region: CropGeometry) -> Geometry:
    """Read the crop geometry without guessing its CRS."""
    if isinstance(region, gpd.GeoDataFrame):
        geometry = region.gs.footprint
    elif isinstance(region, gpd.GeoSeries):
        geometry = gpd.GeoDataFrame(geometry=region).gs.footprint
    elif isinstance(region, BoundingBox):
        geometry = region.polygon
    elif isinstance(region, Geometry):
        geometry = region
    else:
        raise TypeError(
            "crop expects a Geometry, BoundingBox, GeoSeries or GeoDataFrame, "
            f"got {type(region).__name__}. For a GeoRegion, pass region.extent."
        )

    if geometry.crs is None:
        raise TypeError(f"{type(region).__name__} carries no CRS")

    return geometry


def _pad_pixels[T: (xr.DataArray, xr.Dataset)](
    data: T,
    widths: Mapping[str, tuple[int, int]],
    mode: Padding,
    constant_value: int | float,
) -> T:
    """Pad pixels; the accessor writes the requested grid afterward."""
    if not any(before or after for before, after in widths.values()):
        return data
    if mode == "constant":
        return data.pad(dict(widths), mode=mode, constant_values=constant_value)

    # Dask truncates repeated reflection/wrapping; select padded indexes instead.
    positions = {}
    for dim, width in widths.items():
        positions[dim] = np.pad(np.arange(data.sizes[dim]), width, mode=mode)
    return data.isel(positions)


def _widen_for_padding(
    overlap: NormalizedSlice, width: tuple[int, int], length: int, mode: Padding
) -> NormalizedSlice | slice:
    """Widen the pixels read along one axis to those a fill mode draws from.

    Args:
        overlap: The raster pixels the requested grid covers.
        width: Pixels to fill before and after them.
        length: Pixels of the raster along the axis.
        mode: The fill mode.

    Returns:
        `overlap`, widened so padding it gives what padding the whole axis
        would. Constant and edge fills need nothing more.
    """
    before, after = width
    if mode == "wrap" and (before or after):
        return slice(0, length)
    if mode != "reflect":
        return overlap

    start = overlap.start
    stop = overlap.stop
    # Mirroring `n` pixels past an edge reads the `n` pixels inside it, and the edge.
    if after:
        start = min(start, max(0, length - 1 - after))
    if before:
        stop = max(stop, min(length, before + 1))
    return slice(start, stop)


def crop[T: (xr.DataArray, xr.Dataset)](
    raster: T, region: CropGeometry, *, mask: bool = True
) -> T:
    """Crop one raster to a CRS-bearing region."""
    from odc.geo.xr import rasterize

    raster.gs.validate(common_rules.georeferenced)
    grid = cast("GeoBox", raster.gs.geobox)
    footprint = _read_geometry(region).to_crs(cast("SomeCRS", grid.crs))

    # Use the validated grid for both the window and the mask.
    roi = grid.overlap_roi(grid.enclosing(footprint))
    if roi_is_empty(roi):
        raise ValueError("The region must overlap the raster.")

    y, x = cast("tuple[str, str]", raster.gs.spatial_dims)
    cut = cast("T", raster.isel({y: roi[0], x: roi[1]}))
    cut.encoding.pop("source", None)

    if mask:
        # Rasterization follows the grid by position, avoiding coordinate drift.
        inside = rasterize(footprint, cast("GeoBox", cut.gs.geobox)).values
        cut = cut.gs.mask(inside)
    return cut


def crop_to_grid[T: (xr.DataArray, xr.Dataset)](
    raster: T,
    geobox: GeoBox,
    *,
    mode: Padding = "constant",
    constant_value: int | float = 0,
) -> T:
    """Return pixels on an exact aligned grid."""
    raster.gs.validate()
    source = cast("GeoBox", raster.gs.geobox)
    try:
        rows, cols = source.overlap_roi(geobox)
        inner_rows, inner_cols = geobox.overlap_roi(source)
    except ValueError as error:
        raise ValueError(
            "geobox is not pixel-aligned with the raster: it needs the same CRS "
            "and pixel size and a whole-pixel offset; reproject otherwise"
        ) from error
    if roi_is_empty((rows, cols)):
        raise ValueError("geobox does not overlap the raster")

    y, x = cast("tuple[str, str]", raster.gs.spatial_dims)
    height, width = geobox.shape
    widths = {
        y: (inner_rows.start, height - inner_rows.stop),
        x: (inner_cols.start, width - inner_cols.stop),
    }

    # Filling reads the raster beyond the overlap: a reflection mirrors the
    # pixels inside the edge, and a wrap takes them from the far side.
    read_rows = _widen_for_padding(rows, widths[y], source.shape.y, mode)
    read_cols = _widen_for_padding(cols, widths[x], source.shape.x, mode)
    window = raster.isel({y: read_rows, x: read_cols})
    window = window.drop_vars([y, x])
    padded = _pad_pixels(window, widths, mode, constant_value)

    first_row = rows.start - read_rows.start
    first_col = cols.start - read_cols.start
    padded = padded.isel(
        {
            y: slice(first_row, first_row + height),
            x: slice(first_col, first_col + width),
        }
    )
    selected = padded.assign_coords(xr_coords(geobox, dims=(y, x)))

    # GDAL can supply 2-D world coordinates for a rotated image. Padding
    # repeats or fills pixel values, but every new center has its own location.
    if (
        not geobox.axis_aligned
        and any(before or after for before, after in widths.values())
        and {"xc", "yc"} <= selected.coords.keys()
        and selected.xc.dims == selected.yc.dims == (y, x)
    ):
        cols = selected[x].astype("float64")
        rows = selected[y].astype("float64")
        if selected.xc.chunks:
            rows = rows.chunk({y: selected.xc.chunksizes[y]})
            cols = cols.chunk({x: selected.xc.chunksizes[x]})

        xc, yc = cast(tuple, geobox.pix2wld(cols.data[None, :], rows.data[:, None]))
        selected = selected.assign_coords(
            xc=selected.xc.variable.copy(data=xc),
            yc=selected.yc.variable.copy(data=yc),
        )

    selected.encoding.pop("source", None)

    return selected
