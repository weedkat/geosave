"""Geospatial data, raster products, STAC catalogs, I/O and maps.

Products acquire observations for a region. STAC handles catalog and raster
interchange. Raster and vector accessors operate on the resulting native objects.

The public names are declared in `geosave`. Importing this package registers
the `gs` and `stac` accessors on the native classes.
"""

from . import register as _register  # noqa: F401 registers native .gs accessors
