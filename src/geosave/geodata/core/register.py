"""Register GeoSave accessors on native xarray and pandas containers.

`gs` reads any raster, vector or vector row; `stac` converts the STAC Items
of a vector or row.
"""

from __future__ import annotations

import pandas as pd
import xarray as xr

from .raster.dataarray import GeoDataArray
from .raster.dataset import GeoDataset
from .raster.datatree import GeoDataTree
from .vector.catalog import GeoCatalog
from .vector.item import GeoItem
from .vector.record import GeoRecord
from .vector.vector import GeoVector

xr.register_dataarray_accessor("gs")(GeoDataArray)
xr.register_dataset_accessor("gs")(GeoDataset)
xr.register_datatree_accessor("gs")(GeoDataTree)
pd.api.extensions.register_dataframe_accessor("gs")(GeoVector)
pd.api.extensions.register_series_accessor("gs")(GeoRecord)
pd.api.extensions.register_dataframe_accessor("stac")(GeoCatalog)
pd.api.extensions.register_series_accessor("stac")(GeoItem)
