"""Lay chips over prepared rasters and cut each one lazily, by chip index."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, groupby

import xarray as xr
from dask.base import compute

from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.raster.utils.rasters import as_rasters, get_shared_grid
from geosave.typing import NamedRasters

from .crop import crop_rasters_to_grid
from .layout import ChipLocation, ChipSource, lay_chip_offsets, resolve_overlap


class RasterChipper[T: xr.DataArray | xr.Dataset | NamedRasters]:
    """Lay chips over rasters and cut each one lazily, by chip index.

    ```text
    chip index      position in `locations`: raster by raster, row by row
    source index    position in `sources`; a chip's is `locations[chip_index].source.index`
    chipper[i]      the lazy chip at chip index i
    chip(location)  the lazy chip at a location, such as a training window
    iter_loaded()   (chip index, loaded chip) in spatial chunk order
    ```

    A chip keeps its raster's xarray type and its own grid. It stays lazy:
    computing it reads only the chunks under it, and those its padding
    mirrors or wraps.

    Args:
        rasters: A DataArray, Dataset or mapping of named rasters, or an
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
        sources: Each raster's grid by source index.
        locations: Each chip's source and top-left pixel, by chip index.

    Raises:
        TypeError: A DataTree was supplied instead of named rasters.
        RasterValidationError: An input lacks a valid shared grid.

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
        if any(isinstance(raster, xr.DataTree) for raster in self.rasters):
            raise TypeError("Pass a mapping of named rasters instead of a DataTree")

        self.sources = tuple(
            ChipSource(index, get_shared_grid(raster, validate=True))
            for index, raster in enumerate(self.rasters)
        )
        self.locations: list[ChipLocation] = []
        for source in self.sources:
            grid = source.geobox
            tops = lay_chip_offsets(grid.height, size=size, overlap=self.overlap_px)
            lefts = lay_chip_offsets(grid.width, size=size, overlap=self.overlap_px)
            for top in tops:
                for left in lefts:
                    self.locations.append(ChipLocation(source, top, left))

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

    def iter_loaded(self) -> Iterator[tuple[int, T]]:
        """Yield (chip index, loaded chip), prefetching one chunk at a time.

        Chips starting in the same spatial chunk are computed together.
        The first chunked band sets the layout. Unchunked sources advance
        one chip at a time. Sources stay in order, but chips within a source
        can arrive out of row order. Use the chip index for merging.
        """
        batches = self._loaded_batches()

        def next_batch() -> list[tuple[int, T]] | None:
            return next(batches, None)

        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(next_batch)
            while (batch := pending.result()) is not None:
                pending = worker.submit(next_batch)
                yield from batch

    def _loaded_batches(self) -> Iterator[list[tuple[int, T]]]:
        """Compute each chunk's chips together so Dask shares their source reads."""
        by_source = groupby(
            enumerate(self.locations), key=lambda item: item[1].source.index
        )
        for source_index, locations in by_source:
            for indices in _group_by_chunk(self.rasters[source_index], locations):
                chips = compute(*(self[index] for index in indices))
                # Dask leaves non-Dask file-backed arrays lazy.
                for chip in chips:
                    if isinstance(chip, xr.DataArray | xr.Dataset):
                        chip.load()
                    else:
                        for raster in chip.values():
                            raster.load()
                yield list(zip(indices, chips, strict=True))


def _bands(raster: xr.DataArray | xr.Dataset | NamedRasters) -> Iterator[xr.DataArray]:
    if isinstance(raster, xr.DataArray):
        yield raster
    else:
        for member in raster.values():
            yield from _bands(member)


def _group_by_chunk(
    raster: xr.DataArray | xr.Dataset | NamedRasters,
    locations: Iterable[tuple[int, ChipLocation]],
) -> Iterator[list[int]]:
    """Group chip indices by top-left pixel using the first chunked band's grid."""
    for band in _bands(raster):
        heights, widths = band.gs.chunk_heights, band.gs.chunk_widths
        if heights and widths:
            rows = list(accumulate(heights))
            cols = list(accumulate(widths))
            break
    else:
        for index, _ in locations:
            yield [index]
        return

    groups: dict[tuple[int, int], list[int]] = {}
    for index, location in locations:
        key = bisect_right(rows, location.top), bisect_right(cols, location.left)
        groups.setdefault(key, []).append(index)
    yield from groups.values()
