"""Lay chips over prepared rasters and cut each one lazily, by chip index."""

from __future__ import annotations

from collections.abc import Iterable

import xarray as xr

from geosave.geodata.raster.transform.extent import Padding
from geosave.typing import Raster, RasterLike
from geosave.geodata.raster.utils.rasters import as_rasters, get_shared_grid

from .crop import crop_rasters_to_grid
from .layout import ChipLocation, ChipSource, lay_chip_offsets, resolve_overlap


class RasterChipper[T: RasterLike]:
    """Lay chips over rasters and cut each one lazily, by chip index.

    ```text
    chip index      position in `locations`: raster by raster, row by row
    source index    position in `sources`; a chip's is `locations[chip_index].source.index`
    chipper[i]      the lazy chip at chip index i
    chip(location)  the lazy chip at a location, such as a training window
    ```

    A chip keeps its raster's xarray type and its own grid. It stays lazy:
    computing it reads only the chunks under it, and those its padding
    mirrors or wraps.

    Args:
        rasters: A raster, raster tree or mapping of named rasters, or an
            iterable of these. Each input must have a single shared grid.
        size: Chip height and width in pixels.
        overlap: An integer number of shared pixels per axis, or a float
            fraction of the chip size in [0, 1), rounded down to whole pixels.
            For size 256, both 64 and 0.25 advance by 192 pixels.
        mode: How the part of a chip reaching past its raster is filled,
            as in `numpy.pad`.
        constant_value: Fill for `"constant"` padding.

    Attributes:
        overlap_px: Number of pixels shared by neighbouring chips per axis.
        rasters: The input rasters, in input order.
        sources: Each raster's grid and timespan, by source index.
        locations: Each chip's source and top-left pixel, by chip index.

    Raises:
        RasterValidationError: An input lacks a georeferenced grid.

    Examples:
        >>> chipper = gs.RasterChipper(rasters, size=256, overlap=0.25)
        >>> chipper.overlap_px
        64
        >>> chip = chipper[0]
        >>> chipper.locations[0].source.index
        0
    """

    def __init__(
        self,
        rasters: T | Iterable[T],
        *,
        size: int,
        overlap: int | float = 0,
        mode: Padding = "reflect",
        constant_value: int | float = 0,
    ) -> None:
        self.size = size
        self.overlap_px = resolve_overlap(size, overlap)
        self.mode: Padding = mode
        self.constant_value = constant_value
        self.rasters = tuple(as_rasters(rasters))

        sources = []
        for index, raster in enumerate(self.rasters):
            # A named mapping spans its dated members, from the earliest start to the latest end.
            starts = []
            ends = []
            for member in (
                (raster,)
                if isinstance(raster, Raster | xr.DataTree)
                else raster.values()
            ):
                member.gs.validate()

                timespan = member.gs.timespan
                if timespan is not None:
                    starts.append(timespan[0])
                    ends.append(timespan[1])

            timespan = (min(starts), max(ends)) if starts else None
            sources.append(ChipSource(index, get_shared_grid(raster), timespan))
        self.sources = tuple(sources)

        self.locations: list[ChipLocation] = []
        for source in self.sources:
            for row in self._lay_rows(source):
                self.locations.extend(row)

    def __len__(self) -> int:
        """Return the number of chips across every raster."""
        return len(self.locations)

    def __getitem__(self, chip_index: int) -> T:
        """Return the lazy chip at a chip index.

        Raises:
            IndexError: The chip index is outside the chips.
        """
        return self.chip(self.locations[chip_index])

    def chip(self, location: ChipLocation) -> T:
        """Cut the lazy chip at a location, padded by the edge policy.

        The location may be any placement on its raster's grid, not only one
        the chipper lays, such as a random window for training.

        Examples:
            >>> chipper.chip(ChipLocation(chipper.sources[0], top=40, left=96))
        """
        raster = self.rasters[location.source.index]

        return crop_rasters_to_grid(
            raster,
            location.geobox(self.size),
            mode=self.mode,
            constant_value=self.constant_value,
        )

    def _lay_rows(self, source: ChipSource) -> list[list[ChipLocation]]:
        """Lay one raster's chips, row by row, naming the raster as their source."""
        grid = source.geobox
        tops = lay_chip_offsets(grid.height, size=self.size, overlap=self.overlap_px)
        lefts = lay_chip_offsets(grid.width, size=self.size, overlap=self.overlap_px)

        rows = []
        for top in tops:
            row = []
            for left in lefts:
                row.append(ChipLocation(source, top, left))
            rows.append(row)
        return rows
