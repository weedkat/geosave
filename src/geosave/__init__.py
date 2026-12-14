"""GeoSave's data management namespace, imported as `gs` like `np` and `pd`.

Importing the package registers `.gs` on xarray rasters, GeoDataFrames and
their rows, and `.stac` on catalog tables and rows. Products, PySTAC, features
and the Explorer load on first use. The root import leaves PyTorch unloaded.
Import model code from `geosave.ml`.

Examples:
    Open the Sentinel-2 image from the First map guide.

    >>> import geosave as gs
    >>> scene = gs.open_raster("sample-scene.tif")
    >>> scene.gs.variable_names
    ('red', 'green', 'blue', 'nir')
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from geosave.geodata import io
from geosave.geodata.io.gdal_env import configure_gdal
from geosave.geodata.io.openers import (
    open_raster,
    open_raster_tree,
    open_table,
    open_vector,
)
from geosave.geodata.raster import attrs
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.crop import random_crop
from geosave.geodata.raster.sampling.merger import RasterMerger
from geosave.geodata.raster.sampling.temporal import iter_samples, stack_samples
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.raster.statistics import class_percent, summary
from geosave.geodata.raster.utils.wrap import wrap_xr
from geosave.geodata.region.geocode import search_places
from geosave.geodata.region.region import GeoRegion

if TYPE_CHECKING:
    from geosave.geodata import products, stac
    from geosave.geodata.raster import features
    from geosave.geodata.stac import StacClient, StacQuery, StacTable
    from geosave.geodata.viz.explore.explorer import Explorer

# Names whose dependencies are heavy, by the module that defines them.
_LAZY = {
    "features": "geosave.geodata.raster.features",
    "products": "geosave.geodata.products",
    "stac": "geosave.geodata.stac",
    "StacClient": "geosave.geodata.stac",
    "StacQuery": "geosave.geodata.stac",
    "StacTable": "geosave.geodata.stac",
    "Explorer": "geosave.geodata.viz.explore.explorer",
}

__all__ = [
    "Chipping",
    "Explorer",
    "GeoRegion",
    "RasterChipper",
    "RasterMerger",
    "Sampling",
    "StacClient",
    "StacQuery",
    "StacTable",
    "attrs",
    "class_percent",
    "configure_gdal",
    "features",
    "io",
    "iter_samples",
    "open_raster",
    "open_raster_tree",
    "open_table",
    "open_vector",
    "products",
    "random_crop",
    "search_places",
    "stack_samples",
    "stac",
    "summary",
    "wrap_xr",
]


def __getattr__(name: str) -> Any:
    """Import a heavy public name on first use.

    Raises:
        AttributeError: `name` is not part of the public namespace.
    """
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(_LAZY[name])
    if module.__name__.endswith(f".{name}"):
        return module
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})
