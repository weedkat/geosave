"""Crop the same spatial window across aligned model inputs."""

from collections.abc import Callable
from typing import cast

import torch
from tensordict import TensorDict

from geosave.errors import RasterValidationError
from geosave.geodata.raster.torch.geotensor import GeoTensor


def same_geobox(inputs: TensorDict) -> None:
    """Require named GeoTensors to share a grid within each batch item.

    Batch items may have different grids. Bands and dates may differ across
    inputs. Compare the spatial shape, affine and CRS as GeoBox does.

    Raises:
        TypeError: A named input is not a GeoTensor.
        ValueError: The collection is empty or batch dimensions differ.
        RasterValidationError: A named input uses a different grid.
    """
    reference = None
    for name, raster in inputs.items():
        if not isinstance(raster, GeoTensor):
            raise TypeError(f"Input {name!r} must be a GeoTensor.")
        if raster.batch_size != inputs.batch_size:
            raise ValueError(f"Raster {name!r} must share the input batch size.")

        if reference is None:
            reference = raster
            continue

        if (
            raster.tensor.shape[-2:] != reference.tensor.shape[-2:]
            or raster.crs != reference.crs
            or not torch.equal(raster.transform, reference.transform)
        ):
            raise RasterValidationError(f"Raster {name!r} is on a different grid.")

    if reference is None:
        raise ValueError("Expected at least one GeoTensor.")


def spatial_shape(inputs: GeoTensor | TensorDict) -> tuple[int, int]:
    """Check the grids of the spatial inputs and return their shared shape."""
    if isinstance(inputs, GeoTensor):
        image = inputs
    else:
        names = [key for key, value in inputs.items() if isinstance(value, GeoTensor)]
        rasters = inputs.select(*names)
        same_geobox(rasters)
        image = rasters[names[0]]
    height, width = image.tensor.shape[-2:]
    return height, width


def map_rasters[T: GeoTensor | TensorDict](
    inputs: T, transform: Callable[[GeoTensor], GeoTensor]
) -> T:
    """Transform the GeoTensors and pass other model inputs through unchanged."""
    if isinstance(inputs, GeoTensor):
        return cast("T", transform(inputs))

    result = inputs.copy()
    for name, value in inputs.items():
        if isinstance(value, GeoTensor):
            result[name] = transform(value)
    return result


def random_crop[T: GeoTensor | TensorDict](
    inputs: T, size: int | tuple[int, int], seed: int | None = None
) -> T:
    """Draw one in-bounds window shared by all images and labels.

    Args:
        inputs: A GeoTensor or a TensorDict of aligned rasters and context.
        size: Side length or (height, width) in pixels.
        seed: Local random seed. By default use the PyTorch worker's generator.

    Returns:
        Cropped inputs with the original batch axes and translated grids.
    """
    rows, cols = spatial_shape(inputs)
    height, width = (size, size) if isinstance(size, int) else size
    if not (0 < height <= rows and 0 < width <= cols):
        raise ValueError("The crop must fit inside the raster.")

    generator = None if seed is None else torch.Generator().manual_seed(seed)
    top = int(torch.randint(rows - height + 1, (), generator=generator))
    left = int(torch.randint(cols - width + 1, (), generator=generator))

    def crop(image: GeoTensor) -> GeoTensor:
        return image.crop(top=top, left=left, height=height, width=width)

    return map_rasters(inputs, crop)
