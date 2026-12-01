"""GeoSave's data management namespace, imported as `gs` like `np` and `pd`.

Importing the package registers the `gs` accessor on xarray objects and
GeoDataFrames and the `stac` accessor on catalogs, so `.gs` works right after
`import geosave as gs`. STAC, features and the Explorer load on first use;
torch never loads. Model code is imported from `geosave.ml`.

Examples:
    >>> import geosave as gs
    >>> scene = gs.open_raster("scene.tif")
    >>> scene.gs.variables
    ('B04', 'B08')
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from geosave.geodata import attrs, io
from geosave.geodata.core.region import GeoRegion
from geosave.geodata.core.raster.utils.statistics import class_percent, summary
from geosave.geodata.io.openers import open_raster, open_raster_tree, open_vector
from geosave.geodata.io.gdal_env import configure_gdal
from geosave.geodata.sampling.batching import collate
from geosave.geodata.sampling.chipper import RasterChipper
from geosave.geodata.sampling.merger import RasterMerger
from geosave.geodata.sampling.temporal import iter_samples
from geosave.geodata.sampling.crop import random_crop

if TYPE_CHECKING:
    from geosave.geodata import features, stac
    from geosave.geodata.stac import StacClient, StacQuery
    from geosave.geodata.viz.explore.explorer import Explorer

# Names whose dependencies are heavy, by the module that defines them.
_LAZY = {
    "features": "geosave.geodata.features",
    "stac": "geosave.geodata.stac",
    "StacClient": "geosave.geodata.stac",
    "StacQuery": "geosave.geodata.stac",
    "Explorer": "geosave.geodata.viz.explore.explorer",
}

__all__ = [
    "Explorer",
    "GeoRegion",
    "RasterChipper",
    "RasterMerger",
    "StacClient",
    "StacQuery",
    "attrs",
    "class_percent",
    "collate",
    "configure_gdal",
    "features",
    "io",
    "iter_samples",
    "open_raster",
    "open_raster_tree",
    "open_vector",
    "random_crop",
    "stac",
    "summary",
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
