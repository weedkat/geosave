"""The `gs` and `stac` accessors of rasters and vectors, and GeoRegion.

Importing this package registers the accessors on the native classes.
"""

from . import register as _register  # noqa: F401 registers native .gs accessors
