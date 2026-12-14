"""Sample spatial windows from georeferenced xarray objects."""

import xarray as xr
import random
from operator import index
from typing import cast

from odc.geo.geobox import GeoBox

from geosave.typing import Raster, RasterLike
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.raster.utils.rasters import get_shared_grid


def random_crop[T: RasterLike](
    obj: T, size: int | tuple[int, int], seed: int | None = None
) -> T:
    """Draw an in-bounds pixel window uniformly and return the cropped raster.

    Args:
        obj: A native raster or named mapping on one grid.
        size: Side length in pixels, or a (height, width) pair.
        seed: An integer to reproduce one draw. When omitted, draws advance
            Python's shared random generator.

    Returns:
        The same type of raster or mapping on the selected grid, retaining its
        acquisition coordinates and lazy pixel arrays.

    Raises:
        RasterValidationError: The input lacks a suitable grid.
        ValueError: The requested window is empty or does not fit.

    Examples:
        >>> chip = gs.random_crop(image, size=128, seed=42)
        >>> target = label.gs.crop_to_grid(chip.gs.geobox)
    """
    grid = get_shared_grid(obj)

    rows, cols = size if isinstance(size, tuple) else (size, size)
    height, width = index(rows), index(cols)
    if not (0 < height <= grid.height and 0 < width <= grid.width):
        raise ValueError(
            f"Crop {(height, width)} must fit inside grid {tuple(grid.shape)}."
        )

    rng = random if seed is None else random.Random(seed)
    top = rng.randint(0, grid.height - height)
    left = rng.randint(0, grid.width - width)

    return crop_rasters_to_grid(obj, grid[top : top + height, left : left + width])


def crop_rasters_to_grid[T: RasterLike](
    rasters: T,
    grid: GeoBox,
    *,
    mode: Padding = "constant",
    constant_value: int | float = 0,
) -> T:
    """Crop or pad all raster inputs to the same grid, preserving names and lazy pixels."""
    if isinstance(rasters, Raster | xr.DataTree):
        return cast(
            "T", rasters.gs.crop_to_grid(grid, mode=mode, constant_value=constant_value)
        )

    return cast(
        "T",
        {
            name: raster.gs.crop_to_grid(grid, mode=mode, constant_value=constant_value)
            for name, raster in rasters.items()
        },
    )
