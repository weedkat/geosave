"""Geospatial data, raster products, STAC catalogs, I/O and maps.

Products acquire observations for a region. STAC handles catalog and raster
interchange. Raster and vector accessors operate on the resulting native objects.

The public names are declared in `geosave`. Importing this package registers
the `gs` and `stac` accessors on the native classes.
"""

# Importing these modules registers their accessors.
from .raster.xarray import dataarray, dataset, datatree  # noqa: F401
from .vector import catalog, item, record, vector  # noqa: F401
