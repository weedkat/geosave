"""Read named context features from raster samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, overload

import numpy as np

from geosave.geodata.raster.utils.tensor import as_tensors
from geosave.typing import RasterLike

from .typing import ContextReader, ContextTensors


@overload
def read_context[T: RasterLike](
    raster: T,
    readers: Mapping[str, ContextReader[T]],
    *,
    output: Literal["numpy"] = "numpy",
) -> dict[str, np.ndarray]: ...


@overload
def read_context[T: RasterLike](
    raster: T, readers: Mapping[str, ContextReader[T]], *, output: Literal["tensor"]
) -> ContextTensors: ...


def read_context[T: RasterLike](
    raster: T,
    readers: Mapping[str, ContextReader[T]],
    *,
    output: Literal["numpy", "tensor"] = "numpy",
) -> dict[str, np.ndarray] | ContextTensors:
    """Read named model inputs from the same sample as the pixels.

    Args:
        raster: A raster, raster tree or mapping of named rasters.
        readers: Functions that read one NumPy array per input name.
        output: Return NumPy arrays by default or CPU PyTorch tensors.

    Returns:
        Context values keyed by input name, without a batch dimension.

    Raises:
        ValueError: The requested output is neither "numpy" nor "tensor".

    Examples:
        >>> readers = {"centroid": gs.context.read_centroid}
        >>> context = gs.read_context(chip, readers, output="tensor")
    """
    if output not in ("numpy", "tensor"):
        raise ValueError("output must be 'numpy' or 'tensor'")

    arrays = {name: read(raster) for name, read in readers.items()}
    return as_tensors(arrays) if output == "tensor" else arrays
