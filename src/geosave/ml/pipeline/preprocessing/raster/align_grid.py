"""Match selected rasters to another raster's grid."""

import xarray as xr

from geosave.geodata.raster.transform.warp import Resampling
from geosave.typing import NamedRasters, Raster

from .base import RasterStep


def align_mask(mask: xr.DataArray, reference: Raster) -> xr.DataArray:
    """Sample a boolean flag on the measurement grid using nearest neighbors."""
    grid = reference.gs.geobox
    if mask.gs.geobox != grid:
        # Both 0 and 1 are valid flag values. Uncovered pixels stay unflagged.
        flags = mask.astype("uint8").gs.write_nodata(255)
        mask = flags.gs.reproject(grid, resampling="nearest") == 1
    if mask.gs.spatial_dims != reference.gs.spatial_dims:
        mask = mask.rename(
            dict(zip(mask.gs.spatial_dims, reference.gs.spatial_dims, strict=True))
        )
    return mask


class AlignGrid(RasterStep):
    """Match the spatial grid of one named raster, preserving observation dates.

    Supplied files and ingested products can cover the same region at
    different resolutions. The step skips reprojection for matching grids
    and renames spatial dimensions to match the reference where needed.

    A Dataset keeps separate variable dtypes. One resampling method applies
    to all its variables. To interpolate imagery alongside a classification,
    separate the class band first or derive a boolean mask and select only
    the measurements. A boolean DataArray always uses nearest neighbors.
    Its pixels outside the original footprint are False.

    Args:
        reference: Key supplying the destination CRS, transform, shape and
            spatial dimension names.
        targets: Existing raster keys to update, including any masks that
            need to follow the measurements onto the new grid.
        resampling: Spatial resampling method. Defaults to nearest.
            Declared class IDs permit nearest or mode.

    Examples:
        Resample continuous radar values onto the optical grid.

        >>> align = AlignGrid(reference="s2", targets=["s1"], resampling="bilinear")
    """

    def __init__(
        self,
        reference: str,
        *,
        targets: list[str],
        resampling: Resampling = "nearest",
    ) -> None:
        if len(targets) != len(set(targets)):
            raise ValueError(f"duplicate raster names: {targets}")
        self.targets = targets
        self.reference = reference
        self.resampling: Resampling = resampling
        self.in_keys = [reference, *targets]
        self.out_keys = targets

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Return the mapping with each target on the reference grid."""
        reference = rasters[self.reference]
        grid = reference.gs.geobox
        reference_dims = reference.gs.spatial_dims
        if grid is None or reference_dims is None:
            raise ValueError(f"AlignGrid reference {self.reference!r} has no grid")

        result = dict(rasters)
        for name in self.targets:
            raster = rasters[name]
            if isinstance(raster, xr.DataArray) and raster.dtype == bool:
                result[name] = align_mask(raster, reference)
                continue
            if raster.gs.geobox != grid:
                raster = raster.gs.reproject(grid, resampling=self.resampling)

            dims = raster.gs.spatial_dims
            if dims is not None and dims != reference_dims:
                raster = raster.rename(dict(zip(dims, reference_dims, strict=True)))
            result[name] = raster
        return result
