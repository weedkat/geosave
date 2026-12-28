"""General geospatial helpers for native xarray DataTrees."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack, overload

import xarray as xr
import odc.geo.xr  # noqa: F401  — registers the .odc accessor


if TYPE_CHECKING:
    from typing import Literal

    from dask.delayed import Delayed
    from upath import UPath

    from geosave.geodata.io.raster.netcdf import NetCDFTreeWriteOptions
    from geosave.geodata.io.raster.zarr import ZarrWriteOptions
    from geosave.typing import (
        DataTree,
        StorageOptions,
        URLPath,
    )


@xr.register_datatree_accessor("gs")
class GSDataTreeAccessor:
    """Organize georeferenced Dataset leaves on independently described grids."""

    def __init__(self, data: DataTree) -> None:
        """Bind the native tree without imposing a shared grid or timeline."""
        self._data = data

    @overload
    def to_zarr(
        self,
        path: URLPath,
        *,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> UPath: ...

    @overload
    def to_zarr(
        self,
        path: URLPath,
        *,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> Delayed: ...

    def to_zarr(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> UPath | Delayed:
        """Write the tree as one Zarr store with a group per node.

        Args:
            path: The store, ending in .zarr.
            compute: False returns one native `dask.Delayed`; computing it
                writes the store and returns its path.
            overwrite: Replace an existing store.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: Zarr storage options. Each entry in `encoding`
                applies to every group containing that variable.

        Returns:
            Path of the store written, or one delayed result.

        Raises:
            ValueError: The destination does not end in .zarr.
            KeyError: An encoding key does not match a variable in any group.
            FileExistsError: The store exists and overwrite is false.

        Examples:
            >>> open_raster_tree(tree.gs.to_zarr("scene.zarr")).children.keys()
        """
        from geosave.geodata.io.raster import zarr

        return zarr.write_zarr_tree(
            self._data,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )

    @overload
    def to_netcdf(
        self,
        path: URLPath,
        *,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFTreeWriteOptions],
    ) -> UPath: ...

    @overload
    def to_netcdf(
        self,
        path: URLPath,
        *,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFTreeWriteOptions],
    ) -> Delayed: ...

    def to_netcdf(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFTreeWriteOptions],
    ) -> UPath | Delayed:
        """Write the tree as one netCDF file with a group per node.

        Args:
            path: The file, ending in .nc, .nc4 or .cdf.
            compute: False returns one native `dask.Delayed`; computing it
                writes the file and returns its path.
            overwrite: Replace an existing file.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: Apply `encoding` by stored variable name across
                groups. Set `unlimited_dims` by absolute group path, such as
                `{"/s2": ["time"]}`.

        Returns:
            Path of the file written, or one delayed result.

        Raises:
            ValueError: The destination does not end in a netCDF suffix.
            KeyError: An encoding key does not match a variable in any group.
            TypeError: `unlimited_dims` does not map group paths to dimensions.
            FileExistsError: The file exists and overwrite is false.

        Examples:
            >>> open_raster_tree(tree.gs.to_netcdf("scene.nc")).children.keys()
        """
        from geosave.geodata.io.raster import netcdf

        return netcdf.write_netcdf_tree(
            self._data,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )
