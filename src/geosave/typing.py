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

from collections.abc import Hashable, Iterable, Mapping
from os import PathLike
from typing import TYPE_CHECKING, Literal, NotRequired, Self, TypedDict, overload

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

from geosave.utils.timespan import SomeTimespan

__all__ = [
    "ChippingOptions",
    "DataArray",
    "DataTree",
    "Dataset",
    "Freq",
    "GeoDataFrame",
    "NamedRasters",
    "Raster",
    "RasterLike",
    "SomeTimespan",
    "StorageOptions",
    "TemporalOptions",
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
"""A raster, a raster tree or a mapping of named rasters."""

type RGB = tuple[int, int, int]
type ColorMap = dict[int, RGB] | dict[int, str]
"""Class IDs mapped to RGB triples or hex colours."""

type Freq = Literal["D", "W", "MS", "ME", "QS", "QE", "YS", "YE"] | str
"""A pandas offset alias for grouping raster observations."""


class TemporalOptions(TypedDict, total=False):
    freq: Freq
    size: int
    stride: int
    keep: Literal["first", "last"]
    missing: Literal["skip", "raise"]


type Reducer = Literal[
    "mean", "median", "sum", "min", "max", "std", "var", "first", "last"
]
"""How a composite reduces the observations of one interval."""

type Interpolation = Literal["linear", "nearest"]
"""How a composite fills gaps between intervals."""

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
"""GDAL resampling methods accepted when reprojecting."""


class WarpOptions(TypedDict, total=False):
    """Extra keyword arguments for `gs.reproject`, passed on to GDAL's warp.

    These are the useful ones. GDAL's documentation of `GDALWarpOptions` lists more.

    Attributes:
        src_nodata: Stored value to treat as missing when the band declares none.
            Without it, bilinear blends an undeclared 0 into its neighbours.
        tolerance: Largest error in source pixels when GDAL approximates where a
            pixel lands. The default is 0.125. Use 0 for exact positions, which
            also makes lazy and in-memory results agree.
        num_threads: Threads per warp. Dask already warps chunks in parallel.
        warp_mem_limit: Memory for one warp in megabytes.
    """

    src_nodata: float
    tolerance: float
    num_threads: int
    warp_mem_limit: int


type Padding = Literal["constant", "edge", "reflect", "wrap"]

type MergeWindow = Literal[
    "boxcar",
    "triang",
    "blackman",
    "hamming",
    "hann",
    "bartlett",
    "parzen",
    "bohman",
    "blackmanharris",
    "nuttall",
    "barthann",
]


class ChippingOptions(TypedDict):
    size: int
    overlap: NotRequired[int | float]
    mode: NotRequired[Padding]
    constant_value: NotRequired[int | float]


if TYPE_CHECKING:
    from geosave.geodata.raster.xarray.dataarray import GSDataArrayAccessor
    from geosave.geodata.raster.xarray.dataset import GSDatasetAccessor
    from geosave.geodata.raster.xarray.datatree import GSDataTreeAccessor
    from geosave.geodata.vector.catalog import GeoCatalog
    from geosave.geodata.vector.vector import GeoVector

    class DataArray(xr.DataArray):
        """Xarray DataArray carrying GeoSave's `gs` accessor."""

        gs: GSDataArrayAccessor

        def to_dataset(
            self,
            dim: Hashable = None,
            *,
            name: Hashable = None,
            promote_attrs: bool = False,
        ) -> "Dataset": ...

    class Dataset(xr.Dataset):
        """Xarray Dataset carrying GeoSave's `gs` accessor."""

        gs: GSDatasetAccessor

        # xarray's DataVariables is a Mapping of plain DataArrays.
        @property
        def data_vars(self) -> Mapping[Hashable, DataArray]: ...  # pyright: ignore[reportIncompatibleMethodOverride]

        @overload
        def __getitem__(self, key: Hashable) -> DataArray: ...

        # Match xarray's order. A string is both hashable and iterable.
        @overload
        def __getitem__(self, key: Iterable[Hashable]) -> Self: ...  # pyright: ignore[reportOverlappingOverload]

        def __getitem__(
            self, key: Hashable | Iterable[Hashable]
        ) -> Self | DataArray: ...

        def to_dataarray(
            self, dim: Hashable = "variable", name: Hashable | None = None
        ) -> DataArray: ...

    class DataTree(xr.DataTree):
        """Xarray DataTree carrying GeoSave's `gs` accessor."""

        gs: GSDataTreeAccessor

        def __getitem__(self, key: str) -> Self | DataArray: ...

        def to_dataset(
            self, inherit: bool | Literal["all_coords", "indexes"] = True
        ) -> Dataset: ...

    class GeoDataFrame(gpd.GeoDataFrame):
        """GeoPandas GeoDataFrame carrying GeoSave's `gs` and `stac` accessors."""

        gs: GeoVector
        stac: GeoCatalog

else:
    DataArray = xr.DataArray
    Dataset = xr.Dataset
    DataTree = xr.DataTree
    GeoDataFrame = gpd.GeoDataFrame


@overload
def typed(obj: xr.DataArray) -> DataArray: ...


@overload
def typed(obj: xr.Dataset) -> Dataset: ...


@overload
def typed(obj: xr.DataTree) -> DataTree: ...


@overload
def typed(obj: gpd.GeoDataFrame) -> GeoDataFrame: ...


def typed(
    obj: xr.DataArray | xr.Dataset | xr.DataTree | gpd.GeoDataFrame,
) -> xr.DataArray | xr.Dataset | xr.DataTree | gpd.GeoDataFrame:
    """Expose GeoSave accessor hints on an existing xarray or GeoPandas object.

    Args:
        obj: A DataArray, Dataset, DataTree or GeoDataFrame.

    Returns:
        The same object with static hints for `.gs` and, on GeoDataFrames,
        `.stac`. No data is read, copied or validated.

    Examples:
        >>> import geosave as gs
        >>> import xarray as xr
        >>> scene = gs.typed(xr.Dataset({"red": (("y", "x"), [[1]])}))
        >>> scene["red"].gs.nodata is None
        True
    """
    return obj
