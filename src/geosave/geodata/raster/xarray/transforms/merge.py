"""Reassemble dense predictions on each source grid, in memory or in Zarr."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np

from geosave.geodata.conventions import BAND_DIMENSION
from geosave.geodata.io import storage
from geosave.geodata.raster.xarray.wrap import wrap_raster
from geosave.typing import MergeWindow

if TYPE_CHECKING:
    import xarray as xr
    import zarr

    from geosave.typing import NamedRasters, URLPath

    from .chips import ChipLocation, ChipSource, RasterChipper

type _Buffers = (
    tuple[np.ndarray, np.ndarray | None] | tuple[zarr.Array, zarr.Array | None]
)


class RasterMerger:
    """Merge predictions by chip index and discard padding outside each grid.

    Chips can arrive in any order. Each source completes when its final
    chip arrives. Overlapping predictions are averaged with a spatial window.
    Without overlap each chip is copied directly into the output.

    Args:
        chipper: Locations and source grids used to cut the model inputs.
        window: Weights for overlapping chips. Boxcar weights them equally.
        store: Folder for one Zarr store per source. If omitted, hold the
            predictions in memory until the source is merged.

    Examples:
        >>> merger = gs.RasterMerger(chipper, window="hann")
        >>> for index, chip in chipper.iter_loaded():
        ...     source_index = merger.add(index, predict(chip))
        ...     if source_index is not None:
        ...         estimates = merger.merge(source_index)
    """

    def __init__[T: xr.DataArray | xr.Dataset | NamedRasters](
        self,
        chipper: RasterChipper[T],
        *,
        window: MergeWindow = "boxcar",
        store: URLPath | None = None,
    ) -> None:
        self.window = window
        self.store = None if store is None else storage.create_upath(store)
        self._size = chipper.size
        self._locations = chipper.locations
        self._taper = chip_weights(window, chipper.size) if chipper.overlap_px else None

        self._buffers: dict[int, _Buffers] = {}
        self._pending: list[set[int]] = [set() for _ in chipper.sources]
        for index, location in enumerate(self._locations):
            self._pending[location.source.index].add(index)

    def add(self, chip_index: int, chip_values: np.ndarray) -> int | None:
        """Place one prediction on its source grid.

        Args:
            chip_index: Index from the chipper.
            chip_values: Predictions shaped `(band, size, size)`.

        Returns:
            The source index if this chip completes its raster, otherwise None.

        Raises:
            ValueError: A chip was repeated or the predictions have the wrong shape.
            IndexError: The chip index is outside the chipper's locations.
            FileExistsError: The source's staging store already exists.
        """
        size = self._size
        if chip_values.ndim != 3 or chip_values.shape[1:] != (size, size):
            raise ValueError(
                f"RasterMerger needs chip values shaped "
                f"(band, {size}, {size}), got {chip_values.shape}"
            )
        if not 0 <= chip_index < len(self._locations):
            raise IndexError(f"unknown chip index {chip_index}")

        location = self._locations[chip_index]
        source_index = location.source.index
        pending = self._pending[source_index]
        if chip_index not in pending:
            raise ValueError(f"cannot add chip {chip_index} twice")

        # The first model output determines the number of bands for this source.
        bands = chip_values.shape[0]
        if source_index not in self._buffers:
            self._buffers[source_index] = self._create_buffers(location.source, bands)
        sums, weights = self._buffers[source_index]
        if bands != sums.shape[0]:
            raise ValueError(
                f"chip {chip_index} has the wrong band count for source {source_index}: "
                f"expected {sums.shape[0]}, got {bands}"
            )

        self._accumulate(location, chip_values, sums, weights)
        pending.remove(chip_index)
        return None if pending else source_index

    def merge_batch(
        self, indices: Sequence[int], values: np.ndarray
    ) -> list[xr.DataArray]:
        """Merge a batch and return completed rasters in completion order.

        Args:
            indices: Original chip indices in batch order.
            values: Predictions shaped `(batch, band, y, x)`.

        Returns:
            Each completed DataArray on its source grid, with the source's
            names for the spatial dimensions. Batches from
            `chipper.iter_loaded()` complete in source order.
        """
        completed: list[xr.DataArray] = []
        for index, chip_values in zip(indices, values, strict=True):
            source_index = self.add(index, chip_values)
            if source_index is not None:
                source = self._locations[index].source
                merged = wrap_raster(
                    self.merge(source_index),
                    source.geobox,
                    dims=(BAND_DIMENSION, *source.dims),
                    axis=1,
                )
                completed.append(merged)
        return completed

    def check_complete(self) -> None:
        """Raise `ValueError` if any source is missing chips."""
        missing = sum(len(chips) for chips in self._pending)
        if missing:
            raise ValueError(f"missing {missing} of {len(self._locations)} chips")

    def merge(self, source_index: int) -> np.ndarray | da.Array:
        """Return a completed source's predictions and release its buffers.

        Args:
            source_index: Index returned by `add` for the source's last chip.

        Returns:
            Float32 values shaped `(band, y, x)`, lazy when using a store.

        Raises:
            ValueError: The source is missing chips.
        """
        if self._pending[source_index]:
            raise ValueError(f"cannot merge incomplete source {source_index}")

        sums, weights = self._buffers.pop(source_index)
        if isinstance(sums, np.ndarray):
            if weights is not None:
                sums /= weights
            return sums

        values = da.from_zarr(sums)
        return values if weights is None else values / da.from_zarr(weights)

    def _accumulate(
        self,
        location: ChipLocation,
        values: np.ndarray,
        sums: np.ndarray | zarr.Array,
        weights: np.ndarray | zarr.Array | None,
    ) -> None:
        """Write the part of the chip inside its source grid, dropping padding."""
        grid = location.source.geobox
        height = min(self._size, grid.height - location.top)
        width = min(self._size, grid.width - location.left)
        rows = slice(location.top, location.top + height)
        cols = slice(location.left, location.left + width)
        values = values[:, :height, :width]

        if weights is None:
            sums[:, rows, cols] = values
            return

        assert self._taper is not None
        taper = self._taper[:height, :width]
        sums[:, rows, cols] += values * taper
        weights[rows, cols] += taper

    def _create_buffers(self, source: ChipSource, bands: int) -> _Buffers:
        """Allocate predictions and, only for overlap, one weight per pixel."""
        shape = tuple(source.geobox.shape)
        if self.store is None:
            if self._taper is None:
                return np.empty((bands, *shape), dtype="float32"), None
            sums = np.zeros((bands, *shape), dtype="float32")
            weights = np.zeros(shape, dtype="float32")
            return sums, weights

        import zarr

        path = self.store / f"{source.index}.zarr"
        storage.refuse_existing(path, overwrite=False)
        group = zarr.open_group(
            str(path),
            mode="w-",
            zarr_format=3,
            storage_options=dict(path.storage_options) or None,
        )
        # Overlapping predictions rewrite chunks. Keep staging uncompressed.
        size = self._size
        staged_sums = group.create_array(
            "sums",
            shape=(bands, *shape),
            chunks=(bands, size, size),
            dtype="float32",
            fill_value=0,
            compressors=None,
        )
        if self._taper is None:
            return staged_sums, None
        staged_weights = group.create_array(
            "weights",
            shape=shape,
            chunks=(size, size),
            dtype="float32",
            fill_value=0,
            compressors=None,
        )
        return staged_sums, staged_weights


@cache
def chip_weights(window: MergeWindow, size: int) -> np.ndarray:
    """Return a shared, read-only float32 blending window for overlapping chips."""
    from scipy.signal import get_window

    # A pixel covered only by chip edges still needs a positive weight. Raising
    # each axis before the product keeps the fade along the other axis.
    taper = np.maximum(get_window(window, size, fftbins=False), 1e-3)
    weights = np.outer(taper, taper).astype("float32")
    weights.flags.writeable = False
    return weights
