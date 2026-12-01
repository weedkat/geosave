"""The values pipeline stages hand each other.

Each stage's `__call__` is its contract: it reads the previous stage's values
under these type hints and returns the next one's. A custom stage subclasses
the stage's base class and keeps its signature.

Examples:
    >>> from geosave.ml.pipeline.typing import PredictedRaster, RasterTree
    >>> class Landslides(Predictor[PredictedRaster]): ...
"""

from typing import TYPE_CHECKING, Annotated

import xarray as xr


if TYPE_CHECKING:
    import geopandas as gpd

RasterTree = Annotated[
    xr.DataTree, "one-level raster tree (one leaf per collection, each (time,) y, x)"
]
"""A root without rasters and one raster leaf per collection, named by its ingestor."""

TemporalSamples = Annotated[
    tuple[xr.DataTree, ...],
    "model inputs (one prepared one-level raster tree per temporal sample)",
]
"""The prepared trees, still lazy; their leaf names name the model's inputs."""

PredictedRaster = Annotated[
    xr.Dataset,
    "prediction on the region's grid ((time,) y, x), one variable per output",
]
"""A dense prediction, such as a class map, quantities or change classes."""

PredictedGeometries = Annotated[
    "gpd.GeoDataFrame", "prediction, one row per predicted geometry"
]
"""A sparse prediction, such as detected objects as boxes or polygons."""
