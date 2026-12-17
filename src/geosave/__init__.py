"""GeoSave's data management namespace, imported as `gs` like `np` and `pd`.

Importing the package registers `.gs` on xarray rasters, GeoDataFrames and
their rows, and `.stac` on catalog tables and rows. Products, PySTAC, features
and the Explorer load on first use. The root import leaves PyTorch unloaded.
Use `create_torch_model` to build a network on demand.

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
from geosave.geodata.io.openers import (
    open_raster,
    open_raster_tree,
    open_table,
    open_vector,
)
from geosave.geodata.raster import attrs, context
from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.crop import random_crop
from geosave.geodata.raster.sampling.merger import RasterMerger
from geosave.geodata.raster.sampling.temporal import iter_temporal, stack_temporal
from geosave.geodata.raster.statistics import class_percent, raster_stats
from geosave.geodata.raster.utils.wrap import wrap_raster
from geosave.geodata.region.geocode import search_places
from geosave.geodata.region.region import GeoRegion
from geosave.typing import typed

if TYPE_CHECKING:
    from geosave.geodata import products, stac
    from geosave.geodata.raster import features
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.ml.torch.models.factory import create_torch_model

# Names whose dependencies are heavy, by the module that defines them.
_LAZY = {
    "create_torch_model": "geosave.ml.torch.models.factory",
    "features": "geosave.geodata.raster.features",
    "products": "geosave.geodata.products",
    "stac": "geosave.geodata.stac",
    "Explorer": "geosave.geodata.viz.explore.explorer",
}

__all__ = [
    "Explorer",
    "GeoRegion",
    "RasterChipper",
    "RasterMerger",
    "attrs",
    "class_percent",
    "context",
    "create_torch_model",
    "features",
    "io",
    "iter_temporal",
    "open_raster",
    "open_raster_tree",
    "open_table",
    "open_vector",
    "products",
    "random_crop",
    "raster_stats",
    "read_context",
    "search_places",
    "stack_temporal",
    "stac",
    "typed",
    "wrap_raster",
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
    return sorted(__all__)
