"""Fixed squares of the web map's pixel grid, read once and reused by every view."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox

from .mercator import WEB_MERCATOR_EDGE, ZOOM_0_PIXEL_SIZE

# Width and height of a block, in pixels, as a web map's tiles.
BLOCK_SIZE = 256

# Blocks per side of a background read. The map can change its mind, and shows
# new pixels, after each one.
GROUP_SIZE = 3


class Block(NamedTuple):
    """One square, by zoom level and position from the map's top-left corner."""

    zoom: int
    row: int
    col: int


@dataclass(frozen=True)
class BlockRange:
    """A rectangle of blocks at one zoom level. `bottom` and `right` are excluded."""

    zoom: int
    top: int
    bottom: int
    left: int
    right: int

    def __iter__(self) -> Iterator[Block]:
        """Yield the blocks row by row."""
        for row in range(self.top, self.bottom):
            for col in range(self.left, self.right):
                yield Block(self.zoom, row, col)

    @property
    def grid(self) -> GeoBox:
        """Return the pixels of these blocks in Web Mercator."""
        pixel = ZOOM_0_PIXEL_SIZE / 2**self.zoom
        size = pixel * BLOCK_SIZE
        shape = (
            (self.bottom - self.top) * BLOCK_SIZE,
            (self.right - self.left) * BLOCK_SIZE,
        )
        corner = Affine.translation(
            self.left * size - WEB_MERCATOR_EDGE, WEB_MERCATOR_EDGE - self.top * size
        )
        return GeoBox(shape, corner * Affine.scale(pixel, -pixel), "EPSG:3857")

    def covers(self, other: BlockRange) -> bool:
        """Whether every block of another range is in this one."""
        return (
            self.zoom == other.zoom
            and self.top <= other.top
            and self.bottom >= other.bottom
            and self.left <= other.left
            and self.right >= other.right
        )

    def window(self, part: Block | BlockRange) -> tuple[slice, slice]:
        """Return the rows and columns a part takes up in this range's pixels."""
        if isinstance(part, Block):
            part = BlockRange(part.zoom, part.row, part.row + 1, part.col, part.col + 1)
        return (
            slice(
                (part.top - self.top) * BLOCK_SIZE,
                (part.bottom - self.top) * BLOCK_SIZE,
            ),
            slice(
                (part.left - self.left) * BLOCK_SIZE,
                (part.right - self.left) * BLOCK_SIZE,
            ),
        )


def find_blocks(bounds: BoundingBox, zoom: int) -> BlockRange:
    """Return the blocks that cover Web Mercator bounds at a zoom level."""
    size = ZOOM_0_PIXEL_SIZE / 2**zoom * BLOCK_SIZE
    return BlockRange(
        zoom,
        top=math.floor((WEB_MERCATOR_EDGE - bounds.top) / size),
        bottom=math.ceil((WEB_MERCATOR_EDGE - bounds.bottom) / size),
        left=math.floor((bounds.left + WEB_MERCATOR_EDGE) / size),
        right=math.ceil((bounds.right + WEB_MERCATOR_EDGE) / size),
    )


def merge_blocks(blocks: Iterable[Block]) -> list[BlockRange]:
    """Join blocks into few rectangles, so neighbours are read together.

    The edge a diagonal pan uncovers is an L, which becomes two rectangles.
    """
    runs: list[BlockRange] = []
    for zoom, row, col in sorted(blocks):
        if runs and runs[-1].top == row and runs[-1].right == col:
            runs[-1] = replace(runs[-1], right=col + 1)
        else:
            runs.append(BlockRange(zoom, row, row + 1, col, col + 1))

    merged: list[BlockRange] = []
    for run in runs:
        for index, above in enumerate(merged):
            if (above.bottom, above.left, above.right) == (
                run.top,
                run.left,
                run.right,
            ):
                merged[index] = replace(above, bottom=run.bottom)
                break
        else:
            merged.append(run)
    return merged


def next_group(missing: Iterable[Block], view: BlockRange) -> list[Block]:
    """Return the missing blocks to read next: neighbours nearest the view's centre.

    Groups follow a fixed lattice. Those under the view come before its margin.
    """
    groups: dict[tuple[int, int], list[Block]] = {}
    for block in missing:
        cell = block.row // GROUP_SIZE, block.col // GROUP_SIZE
        groups.setdefault(cell, []).append(block)

    in_view = set(view)
    middle_row = (view.top + view.bottom) / 2
    middle_col = (view.left + view.right) / 2

    def rank(cell: tuple[int, int]) -> tuple[bool, float]:
        row = (cell[0] + 0.5) * GROUP_SIZE - middle_row
        col = (cell[1] + 0.5) * GROUP_SIZE - middle_col
        return in_view.isdisjoint(groups[cell]), math.hypot(row, col)

    return groups[min(groups, key=rank)] if groups else []


def sample_window(values: np.ndarray, source: GeoBox, target: GeoBox) -> np.ndarray:
    """Return the nearest pixels of one map image on another map grid.

    Both grids are north-up in Web Mercator. Pixels outside the source are NaN.
    """
    start, end = source.boundingbox, target.boundingbox
    scale = target.resolution.x / source.resolution.x
    rows = (start.top - end.top) / source.resolution.x
    cols = (end.left - start.left) / source.resolution.x
    rows = np.floor(rows + (np.arange(target.height) + 0.5) * scale).astype(int)
    cols = np.floor(cols + (np.arange(target.width) + 0.5) * scale).astype(int)
    has_row = (rows >= 0) & (rows < source.height)
    has_col = (cols >= 0) & (cols < source.width)

    sampled = np.full((len(values), *target.shape), np.nan, dtype="float32")
    bands = np.arange(len(values))
    sampled[np.ix_(bands, has_row, has_col)] = values[
        np.ix_(bands, rows[has_row], cols[has_col])
    ]
    return sampled
