"""Native xarray and GeoPandas types as type checkers see them with the `gs` accessor.

At runtime each name is the native class itself; the declarations exist only
so type checkers resolve `.gs` and `.stac`.

Examples:
    >>> from geosave.typing import Dataset
    >>> def ndvi(scene: Dataset) -> Dataset: ...
"""

from typing import TYPE_CHECKING

import geopandas as gpd
import xarray as xr

if TYPE_CHECKING:
    from geosave.geodata.core.vector.catalog import GeoCatalog
    from geosave.geodata.core.raster.dataarray import GeoDataArray
    from geosave.geodata.core.raster.dataset import GeoDataset
    from geosave.geodata.core.raster.datatree import GeoDataTree
    from geosave.geodata.core.vector.vector import GeoVector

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
