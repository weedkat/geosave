"""Let xarray open GeoSave rasters and trees by the engine name `geosave`."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import xarray as xr
from xarray.backends import BackendEntrypoint


class GeoSaveBackendEntrypoint(BackendEntrypoint):
    """Expose stored rasters and groups through native xarray opening functions.

    The engine runs only when named. It claims no file on its own, so
    `xr.open_dataset("scene.tif")` keeps choosing among xarray's own engines.

    Examples:
        >>> xr.open_dataset("scene.zarr", engine="geosave").gs.spatial_vars
        ('red', 'nir')
        >>> tuple(xr.open_datatree("prepared/s1.zarr", engine="geosave").children)
        ('label', 'sentinel_2_l2a')
    """

    description = "GeoSave rasters and raster trees (COG, Zarr, NetCDF)"
    url = "https://github.com/weedkat/geosave"
    open_dataset_parameters = ("filename_or_obj", "drop_variables")

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        **options: Any,
    ) -> xr.Dataset:
        """Open what `open_raster` reads.

        Args:
            filename_or_obj: One raster file or store. Open split files through
                their Item catalog with `gs.stac.load_dataset(rows.stac.to_items(), ...)`.
            drop_variables: Variable name or names to leave out.
            **options: Read options the format's reader accepts, as
                `mask_and_scale=True`.

        Returns:
            Raster Dataset, lazily indexed; xarray applies `chunks` itself.
        """
        from geosave.geodata.io.openers import open_raster

        options.setdefault("chunks", None)
        return open_raster(filename_or_obj, drop_variables=drop_variables, **options)

    def open_datatree(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        **options: Any,
    ) -> xr.DataTree:
        """Open a stored hierarchy, or a banded raster as a root-only tree.

        Args:
            filename_or_obj: One raster file or store, preserving stored groups.
            drop_variables: Variable names to omit from the opened groups.
            **options: Read options passed to every group's reader.

        Returns:
            DataTree holding one group per raster.
        """
        from geosave.geodata.io.openers import raster_readers

        options.setdefault("chunks", None)
        open_dataset, open_tree = raster_readers(
            filename_or_obj, group=options.get("group")
        )
        if open_tree is not None:
            return open_tree(filename_or_obj, drop_variables=drop_variables, **options)

        raster = open_dataset(filename_or_obj, drop_variables=drop_variables, **options)
        tree = xr.DataTree(raster)
        tree.set_close(raster.close)
        return tree
