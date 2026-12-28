"""Cut lazy spatial chips and load neighbouring chips together for prediction."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate, groupby
from numbers import Integral, Real
from typing import TYPE_CHECKING, cast

import numpy as np
import xarray as xr
from affine import Affine
from dask.base import compute
from odc.geo.geobox import GeoBox
from odc.geo.roi import roi_is_empty
from odc.geo.xr import xr_coords

from geosave.geodata.raster.xarray.utils.grid import common_geobox
from geosave.typing import NamedRasters, Padding, Raster

if TYPE_CHECKING:
    from odc.geo.types import NormalizedSlice


@dataclass(frozen=True, slots=True)
class ChipSource:
    """One raster or group of named rasters sharing a grid."""

    index: int
    geobox: GeoBox
    dims: tuple[str, str]


@dataclass(frozen=True, slots=True)
class ChipLocation:
    """A chip's top-left pixel on its source grid."""

    source: ChipSource
    top: int
    left: int

    def geobox(self, size: int) -> GeoBox:
        """Return the square chip grid, including any padding past the edge."""
        grid = self.source.geobox
        transform = grid.transform * Affine.translation(self.left, self.top)
        return GeoBox((size, size), transform, grid.crs)


class RasterChipper[T: xr.DataArray | xr.Dataset | NamedRasters]:
    """Lay out square chips in source order, row by row.

    Indexing cuts a lazy chip. For prediction, `iter_loaded()` loads chips
    together by spatial chunk and keeps each chip's index for merging.

    Args:
        rasters: A DataArray, Dataset or mapping of named rasters on one
            grid, or an iterable of such sources. Each source has its own grid.
        size: Chip height and width in pixels.
        overlap: Shared pixels per axis or a fraction of the chip size.
        mode: Padding method for chips extending beyond the source.
        constant_value: Fill value for constant padding.

    Attributes:
        sources: Source grids in input order.
        locations: Source and top-left pixel for each chip index.
        overlap_px: Overlap in whole pixels, rounded down.

    Examples:
        >>> chipper = gs.RasterChipper({"image": scene}, size=256, overlap=0.25)
        >>> chipper.overlap_px
        64
        >>> image = chipper[0]["image"]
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

        self.rasters: tuple[T, ...]
        if isinstance(rasters, xr.DataArray | Mapping):
            self.rasters = (cast("T", rasters),)
        else:
            self.rasters = tuple(rasters)
        if any(isinstance(raster, xr.DataTree) for raster in self.rasters):
            raise TypeError("Pass a mapping of named rasters instead of a DataTree")

        self.sources: list[ChipSource] = []
        for index, raster in enumerate(self.rasters):
            if isinstance(raster, Raster):
                grid, first = raster.gs.geobox, raster
            else:
                grid, first = common_geobox(raster), next(iter(raster.values()))
            self.sources.append(ChipSource(index, grid, first.gs.spatial_dims))

        self.locations: list[ChipLocation] = []
        for source in self.sources:
            grid = source.geobox
            tops = chip_offsets(grid.height, size, self.overlap_px)
            lefts = chip_offsets(grid.width, size, self.overlap_px)
            for top in tops:
                for left in lefts:
                    self.locations.append(ChipLocation(source, top, left))

    def __len__(self) -> int:
        """Return the total chip count across all sources."""
        return len(self.locations)

    def __getitem__(self, chip_index: int) -> T:
        """Return one lazy chip in the same form as its source."""
        return self.chip(self.locations[chip_index])

    def chip(self, location: ChipLocation) -> T:
        """Cut every input at the same location, padding beyond the source grid."""
        raster = self.rasters[location.source.index]
        source = self.sources[location.source.index].geobox
        grid = location.geobox(self.size)
        if isinstance(raster, Raster):
            return _crop_to_grid(
                raster,
                grid,
                source=source,
                mode=self.mode,
                constant_value=self.constant_value,
            )

        chips = {
            name: _crop_to_grid(
                member,
                grid,
                source=source,
                mode=self.mode,
                constant_value=self.constant_value,
            )
            for name, member in raster.items()
        }
        return cast("T", chips)

    def iter_loaded(self) -> Iterator[tuple[int, T]]:
        """Load chips in source order, prefetching one spatial chunk ahead.

        Yields:
            Pairs of chip index and loaded chip. Chips within a source may
            arrive out of row order when they share spatial chunks.
        """
        batches = self._loaded_batches()
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(next, batches, None)
            while (batch := pending.result()) is not None:
                pending = worker.submit(next, batches, None)
                yield from batch

    def _loaded_batches(self) -> Iterator[list[tuple[int, T]]]:
        """Compute chips together so Dask shares reads of the same source chunks."""
        by_source = groupby(
            enumerate(self.locations), key=lambda item: item[1].source.index
        )
        for source_index, locations in by_source:
            for indices in _group_by_chunk(self.rasters[source_index], locations):
                chips = compute(*(self[index] for index in indices))
                # Dask leaves non-Dask file-backed arrays lazy.
                for chip in chips:
                    if isinstance(chip, Raster):
                        chip.load()
                    else:
                        for raster in chip.values():
                            raster.load()
                yield list(zip(indices, chips, strict=True))


def _axis_indexer(
    length: int, overlap: NormalizedSlice, padding: tuple[int, int], mode: Padding
) -> NormalizedSlice | np.ndarray:
    """Index the original axis so reflection and wrapping use the full source."""
    before, after = padding
    if mode == "constant" or not (before or after):
        return overlap
    positions = np.pad(np.arange(length), padding, mode=mode)
    return positions[overlap.start : overlap.stop + before + after]


def _crop_to_grid[T: xr.DataArray | xr.Dataset](
    raster: T,
    geobox: GeoBox,
    *,
    source: GeoBox,
    mode: Padding,
    constant_value: int | float,
) -> T:
    """Cut an aligned window from a raster with a previously checked source grid."""
    try:
        rows, cols = source.overlap_roi(geobox)
        inner_rows, inner_cols = geobox.overlap_roi(source)
    except ValueError as error:
        raise ValueError(
            "geobox is not pixel-aligned with the raster. Reproject to change "
            "CRS, pixel size or alignment."
        ) from error
    if roi_is_empty((rows, cols)):
        raise ValueError("geobox does not overlap the raster")

    y, x = raster.odc.spatial_dims
    vertical = (inner_rows.start, geobox.height - inner_rows.stop)
    horizontal = (inner_cols.start, geobox.width - inner_cols.stop)
    selected = raster.isel(
        {
            y: _axis_indexer(source.height, rows, vertical, mode),
            x: _axis_indexer(source.width, cols, horizontal, mode),
        }
    )
    selected.encoding.pop("source", None)

    padded = any(vertical) or any(horizontal)
    if padded and mode == "constant":
        selected = selected.pad(
            {y: vertical, x: horizontal}, mode=mode, constant_values=constant_value
        )

    # Native slices can keep the original coordinate metadata and CRS text.
    if padded or selected.odc.geobox != geobox:
        selected = selected.assign_coords(xr_coords(geobox, dims=(y, x)))
    if padded and not geobox.axis_aligned and {"xc", "yc"} <= selected.coords.keys():
        # Padded world coordinates must describe the new cell centres.
        cols = selected[x]
        rows = selected[y]
        if selected.xc.chunks:
            cols = cols.chunk({x: selected.xc.chunksizes[x]})
            rows = rows.chunk({y: selected.xc.chunksizes[y]})
        xc, yc = cast(tuple, geobox.pix2wld(cols.data[None, :], rows.data[:, None]))
        selected = selected.assign_coords(
            xc=selected.xc.variable.copy(data=xc),
            yc=selected.yc.variable.copy(data=yc),
        )

    return selected


def _bands(raster: Raster | NamedRasters) -> Iterator[xr.DataArray]:
    """Visit each band of a single or named input in input order."""
    if isinstance(raster, xr.DataArray):
        yield raster
    else:
        for member in raster.values():
            yield from _bands(member)


def _group_by_chunk(
    raster: Raster | NamedRasters,
    locations: Iterable[tuple[int, ChipLocation]],
) -> Iterator[list[int]]:
    """Group chips by their top-left pixel on the first chunked band's grid."""
    for band in _bands(raster):
        y, x = band.odc.spatial_dims
        heights, widths = band.chunksizes.get(y), band.chunksizes.get(x)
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


def resolve_overlap(size: int, overlap: int | float) -> int:
    """Convert a pixel count or a fraction of the chip size to whole pixels."""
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


def chip_offsets(length: int, size: int, overlap_px: int) -> range:
    """Step along one axis until the final chip covers the far edge."""
    step = size - overlap_px
    return range(0, max(0, length - size) + step, step)
