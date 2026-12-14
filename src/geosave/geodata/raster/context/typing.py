"""The context types: what a reader returns and a model's forward takes.

Each type is generic over its array: a reader returns `Centroid[np.ndarray]`
for one raster; a model reads `Centroid[torch.Tensor]` with a batch axis.
The type, not the parameter name, selects the reader in `CONTEXT_READERS`.

Examples:
    >>> from geosave.geodata.raster.context.typing import Centroid
    >>> def forward(self, image: Image, centroid: Centroid[torch.Tensor]) -> ...: ...
"""

from __future__ import annotations

from geosave.typing import RasterLike
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

import numpy as np


if TYPE_CHECKING:
    import torch

type Transform[A] = Annotated[A, "transform (batch, coefficient)"]
"""Six float64 affine coefficients `(a, b, c, d, e, f)` of the grid."""

type EPSGCode[A] = Annotated[A, "EPSG code (batch)"]
"""int64 EPSG code of the grid."""

type Centroid[A] = Annotated[A, "centroid (batch, coordinate)"]
"""float32 latitude and longitude of the grid's centre, in degrees."""

type Time[A] = Annotated[A, "time (batch, time)"]
"""int64 nanoseconds since 1970 of each frame."""

type Year[A] = Annotated[A, "year (batch, time)"]
"""int64 year of each frame."""

type DayOfYear[A] = Annotated[A, "day of year (batch, time)"]
"""int64 day of year of each frame, from 1."""

type Week[A] = Annotated[A, "ISO week (batch, time)"]
"""int64 ISO week of each frame."""

type Hour[A] = Annotated[A, "hour (batch, time)"]
"""int64 hour of each frame."""

type ContextReader[T: RasterLike] = Callable[[T], np.ndarray]
"""Reads one context array from a raster."""

type ContextTensors = dict[str, torch.Tensor]
"""Context tensors read beside the pixels, keyed by the model input they feed."""
