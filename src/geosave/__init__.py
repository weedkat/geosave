"""GeoSave's data management namespace, imported as `gs` like `np` and `pd`.

Importing the package registers `.gs` on xarray rasters, GeoDataFrames and
their rows, and `.stac` on catalog tables and rows. File readers, products,
PySTAC, features and the Explorer load on first use. The root import leaves
PyTorch unloaded. Use `create_torch_model` to build a network on demand.

Examples:
    Open the Sentinel-2 image from the First map guide.

    >>> import geosave as gs
    >>> scene = gs.open_raster("sample-scene.tif")
    >>> scene.gs.spatial_vars
    ('red', 'green', 'blue', 'nir')
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from geosave.geodata import io
from geosave.geodata.raster.xarray.transforms.chips import RasterChipper
from geosave.geodata.raster.xarray.transforms.merge import RasterMerger
from geosave.geodata.raster.xarray.utils.statistics import (
    class_percent,
    raster_stats,
)
from geosave.geodata.raster.xarray.transforms.temporal_windows import (
    concat_temporal_windows,
    iter_temporal_windows,
)
from geosave.geodata.raster.xarray.dataarray import wrap_raster
from geosave.geodata.region.geocode import search_places
from geosave.geodata.region.region import GeoRegion
from geosave.typing import typed

if TYPE_CHECKING:
    from geosave.geodata import stac
    from geosave.geodata.raster import products
    from geosave.geodata.io.openers import (
        open_raster,
        open_raster_tree,
        open_table,
        open_vector,
    )
    from geosave.geodata.raster.torch.geotensor import GeoTensor
    from geosave.geodata.raster.torch.transforms.chips import TensorChipper
    from geosave.geodata.raster.torch.transforms.crop import random_crop
    from geosave.geodata.raster.torch.transforms.merge import TensorMerger
    from geosave.geodata.raster.xarray import features
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.ml.torch.models.factory import create_torch_model

# Names whose dependencies are heavy, by the module that defines them.
_LAZY = {
    "open_raster": "geosave.geodata.io.openers",
    "open_raster_tree": "geosave.geodata.io.openers",
    "open_table": "geosave.geodata.io.openers",
    "open_vector": "geosave.geodata.io.openers",
    "random_crop": "geosave.geodata.raster.torch.transforms.crop",
    "TensorChipper": "geosave.geodata.raster.torch.transforms.chips",
    "TensorMerger": "geosave.geodata.raster.torch.transforms.merge",
    "GeoTensor": "geosave.geodata.raster.torch.geotensor",
    "create_torch_model": "geosave.ml.torch.models.factory",
    "features": "geosave.geodata.raster.xarray.features",
    "products": "geosave.geodata.raster.products",
    "stac": "geosave.geodata.stac",
    "Explorer": "geosave.geodata.viz.explore.explorer",
}

__all__ = [
    "Explorer",
    "GeoRegion",
    "GeoTensor",
    "RasterChipper",
    "RasterMerger",
    "TensorChipper",
    "TensorMerger",
    "class_percent",
    "concat_temporal_windows",
    "create_torch_model",
    "features",
    "io",
    "iter_temporal_windows",
    "open_raster",
    "open_raster_tree",
    "open_table",
    "open_vector",
    "products",
    "random_crop",
    "raster_stats",
    "search_places",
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
    if name in {"features", "products", "stac"}:
        return module
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(__all__)
