"""Types for hints: native objects with GeoSave's accessors, and URL paths.

`DataArray`, `Dataset`, `DataTree` and `GeoDataFrame` describe the registered
accessors to type checkers. They are the native classes at runtime.
`Raster`, `NamedRasters` and `RasterLike` accept plain xarray inputs, so
type checkers may infer `Any` for their values' `.gs` accessors.

Examples:
    >>> from geosave.typing import Dataset, URLPath

    >>> def ndvi(scene: Dataset) -> Dataset: ...

    >>> def save_ndvi(scene: Dataset, destination: URLPath) -> None: ...
"""

from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING

import geopandas as gpd
import xarray as xr
from upath import UPath
from upath.types.storage_options import (
    AzureStorageOptions,
    FileStorageOptions,
    GCSStorageOptions,
    HfStorageOptions,
    HTTPStorageOptions,
    MemoryStorageOptions,
    S3StorageOptions,
)

__all__ = [
    "DataArray",
    "DataTree",
    "Dataset",
    "GeoDataFrame",
    "NamedRasters",
    "Raster",
    "RasterLike",
    "StorageOptions",
    "URLPath",
]

type StorageOptions = (
    S3StorageOptions
    | GCSStorageOptions
    | AzureStorageOptions
    | HTTPStorageOptions
    | HfStorageOptions
    | FileStorageOptions
    | MemoryStorageOptions
)
"""Filesystem options accepted by UPath for local files and supported remote stores."""

type URLPath = str | PathLike[str] | UPath
"""A local path, remote URL or UPath carrying its filesystem options."""

Raster = xr.DataArray | xr.Dataset
"""One raster: a DataArray, or a Dataset with one variable per band."""

type NamedRasters = Mapping[str, Raster]
"""Rasters keyed by name, as pipeline stages pass them, such as `{"s2": ..., "s1": ...}`."""

type RasterLike = Raster | xr.DataTree | NamedRasters
"""What sampling takes as one input: a raster, a raster tree, or named rasters."""

if TYPE_CHECKING:
    from geosave.geodata.raster.dataarray import GeoDataArray
    from geosave.geodata.raster.dataset import GeoDataset
    from geosave.geodata.raster.datatree import GeoDataTree
    from geosave.geodata.vector.catalog import GeoCatalog
    from geosave.geodata.vector.vector import GeoVector

    class DataArray(xr.DataArray):
        """Xarray DataArray carrying GeoSave's `gs` accessor."""

        gs: GeoDataArray

    class Dataset(xr.Dataset):
        """Xarray Dataset carrying GeoSave's `gs` accessor."""

        gs: GeoDataset

    class DataTree(xr.DataTree):
        """Xarray DataTree carrying GeoSave's `gs` accessor."""

        gs: GeoDataTree

    class GeoDataFrame(gpd.GeoDataFrame):
        """GeoPandas GeoDataFrame carrying GeoSave's `gs` and `stac` accessors."""

        gs: GeoVector
        stac: GeoCatalog

else:
    DataArray = xr.DataArray
    Dataset = xr.Dataset
    DataTree = xr.DataTree
    GeoDataFrame = gpd.GeoDataFrame
