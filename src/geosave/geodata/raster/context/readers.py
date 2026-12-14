"""Each context type's reader, and reading the context a model needs from a raster."""

from collections.abc import Mapping
from typing import TypeAliasType

import numpy as np


from geosave.typing import RasterLike
from .spatial import read_centroid, read_epsg_code, read_transform
from .temporal import read_day_of_year, read_hour, read_time, read_week, read_year
from .typing import (
    Centroid,
    ContextReader,
    DayOfYear,
    EPSGCode,
    Hour,
    Time,
    Transform,
    Week,
    Year,
)

CONTEXT_READERS: dict[
    TypeAliasType,
    ContextReader[RasterLike],
] = {
    Transform: read_transform,
    EPSGCode: read_epsg_code,
    Centroid: read_centroid,
    Time: read_time,
    Year: read_year,
    DayOfYear: read_day_of_year,
    Week: read_week,
    Hour: read_hour,
}
"""The reader of each context type, as a model's forward hint `Centroid[torch.Tensor]` selects it by `Centroid`."""


def read_context[T: RasterLike](
    raster: T, readers: Mapping[str, ContextReader[T]]
) -> dict[str, np.ndarray]:
    """Read each context array from `raster`, keyed as `readers`.

    Examples:
        >>> read_context(tree, {"centroid": read_centroid, "doy": read_day_of_year})
        {'centroid': array([51., 11.], dtype=float32), 'doy': array([366, 1])}
    """
    context_arrays = {}
    for name, read in readers.items():
        context_arrays[name] = read(raster)

    return context_arrays
