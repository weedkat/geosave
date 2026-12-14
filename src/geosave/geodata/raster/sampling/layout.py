"""Where chips sit on their rasters, and how chips are laid along an axis."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

from affine import Affine
from odc.geo.geobox import GeoBox

from geosave.geodata.utils.datetime import DateRange


@dataclass(frozen=True, slots=True)
class ChipSource:
    """The raster chips are cut from: its position in the input, grid and dates.

    One instance is shared by all of a raster's chips. It compares by index,
    grid and dates, so a copy made by pickling, such as through a DataLoader
    worker, still names the same raster.

    Attributes:
        index: Position of the raster or temporal sample in the chipper's
            input, from 0.
        geobox: The raster's grid.
        timespan: The time the raster covers, or None for a timeless raster.
    """

    index: int
    geobox: GeoBox
    timespan: DateRange | None


@dataclass(frozen=True, slots=True)
class ChipLocation:
    """Where one chip sits: its raster, and the pixel of its top-left corner.

    Attributes:
        source: The raster the chip was cut from.
        top: Row of the chip's first pixel in that raster.
        left: Column of the chip's first pixel in that raster.
    """

    source: ChipSource
    top: int
    left: int

    def geobox(self, size: int) -> GeoBox:
        """Return the chip's own grid, padded part included."""
        grid = self.source.geobox
        transform = grid.transform * Affine.translation(self.left, self.top)
        return GeoBox((size, size), transform, grid.crs)


def resolve_overlap(size: int, overlap: int | float) -> int:
    """Resolve a pixel count or a fraction of the chip width to whole pixels."""
    if size < 1:
        raise ValueError("chip size must be at least 1")
    if isinstance(overlap, bool) or not isinstance(overlap, Real):
        raise TypeError("overlap must be an integer pixel count or a float fraction")
    if isinstance(overlap, Integral):
        if not 0 <= overlap < size:
            raise ValueError(f"pixel overlap must be between 0 and {size - 1}")
        return int(overlap)
    if not 0 <= overlap < 1:
        raise ValueError("fractional overlap must be in [0, 1)")
    return int(size * overlap)


def lay_chip_offsets(length: int, *, size: int, overlap: int | float = 0) -> list[int]:
    """Lay chips along one axis and return each one's first pixel.

    Chips step until the axis is covered, so the last chip may reach past
    the end, where padding fills it.

    Args:
        length: Pixels along the axis.
        size: Pixels of one chip.
        overlap: Shared pixels per axis, or a fraction of `size` rounded down.

    Returns:
        First pixel of each chip, ascending.

    Examples:
        >>> lay_chip_offsets(10, size=4)
        [0, 4, 8]
    """
    step = size - resolve_overlap(size, overlap)

    # Include the first chip that reaches or passes the far edge.
    return list(range(0, max(0, length - size) + step, step))
