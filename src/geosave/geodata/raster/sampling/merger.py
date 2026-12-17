"""Merge chip values back onto the rasters the chips were cut from."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Literal

import dask.array as da
import numpy as np

from geosave.geodata.raster.utils.wrap import wrap_raster
from geosave.geodata.utils import storage

from .layout import ChipLocation, ChipSource

if TYPE_CHECKING:
    import xarray as xr
    import zarr

    from geosave.typing import NamedRasters, URLPath

    from .chipper import RasterChipper

# One band-first sum and one spatial weight per source.
type _Buffers = tuple[np.ndarray, np.ndarray] | tuple[zarr.Array, zarr.Array]

# Tapers that weight a chip's centre over its rim, as scipy names them.
type MergeWindow = Literal[
    "boxcar",
    "triang",
    "blackman",
    "hamming",
    "hann",
    "bartlett",
    "parzen",
    "bohman",
    "blackmanharris",
    "nuttall",
    "barthann",
]

# A taper reaches zero at a chip's rim; a pixel only rims cover must keep its
# value, so no weight falls below this.
_WEIGHT_FLOOR = 1e-3


@cache
def create_chip_weights(window: MergeWindow, size: int) -> np.ndarray:
    """Weight each pixel of a chip by a 2D taper, never down to zero.

    Args:
        window: Window name, as `scipy.signal.get_window` takes it.
            `"boxcar"` weights every pixel alike.
        size: Chip height and width in pixels.

    Returns:
        float32 weights shaped `(size, size)`, largest at the centre.

    Raises:
        ValueError: scipy does not know the window.

    Examples:
        >>> create_chip_weights("hann", 4).round(3)[1]
        array([0.001, 0.562, 0.562, 0.001])
    """
    # Imported here so that importing geodata does not load scipy.signal.
    from scipy.signal import get_window

    taper = get_window(window, size, fftbins=False)
    weights = np.maximum(np.outer(taper, taper), _WEIGHT_FLOOR).astype("float32")
    # Cached and shared between calls, so no caller may change it.
    weights.flags.writeable = False
    return weights


class RasterMerger:
    """Average overlapping chip values back onto the chipper's rasters.

    The chipper supplies each chip's location and each raster's grid.
    Add one `(band, size, size)` array per chip, such as model logits, by
    chip index in any order. A raster merges once all its chips are added.
    The padded part of a chip reaching past its raster is dropped.

    Without a store, each raster's weighted sums are held in memory as
    float32. With a store, a folder, raster `i` accumulates in
    `<store>/<i>.zarr`, so rasters larger than memory merge: each chip adds
    into the chunks it covers.

    ```text
    add       merger.add(chip_index, chip_values) -> the source index it completes, else None
    merge     merger.merge(source_index)          -> that raster's mean (band, y, x), its sums freed
    ```

    Args:
        chipper: The chipper the chips come from.
        window: Taper weighting each chip; `"boxcar"` averages overlaps evenly.
        store: Folder to accumulate in; None holds the sums in memory.

    Examples:
        >>> chipper = gs.RasterChipper(rasters, size=256, overlap=0.25)
        >>> merger = gs.RasterMerger(chipper, window="hann")
        >>> for chip_index in range(len(chipper)):
        ...     chip_outputs = predict_chip(chipper[chip_index])
        ...     source_index = merger.add(chip_index, chip_outputs)
        ...     if source_index is not None:
        ...         grid = chipper.sources[source_index].geobox
        ...         raw_outputs = gs.wrap_raster(merger.merge(source_index), grid)
    """

    def __init__[T: xr.DataArray | xr.Dataset | NamedRasters](
        self,
        chipper: RasterChipper[T],
        *,
        window: MergeWindow = "boxcar",
        store: URLPath | None = None,
    ) -> None:
        self.window: MergeWindow = window
        self.store = None if store is None else storage.create_upath(store)

        self._size = chipper.size
        self._locations = chipper.locations
        self._taper = create_chip_weights(self.window, self._size)
        # Preserve values exactly when there is nothing to blend.
        if chipper.overlap_px == 0:
            self._taper = create_chip_weights("boxcar", self._size)

        self._buffers: dict[int, _Buffers] = {}
        self._pending: list[set[int]] = [set() for _ in chipper.sources]
        for index, location in enumerate(self._locations):
            self._pending[location.source.index].add(index)

    def add(self, chip_index: int, chip_values: np.ndarray) -> int | None:
        """Add one chip's values, weighted by the merge window.

        Args:
            chip_index: The chip's index in the chipper.
            chip_values: Array shaped `(band, size, size)`. All chips of one
                source must have the same number of bands.

        Returns:
            The chip's source index when it was the raster's last chip, else None.

        Raises:
            ValueError: The chip has already been added or its values have an
                incompatible shape.
            IndexError: The chip index is outside the chipper's chips.
            FileExistsError: The raster's store already exists.
        """
        size = self._size
        if chip_values.ndim != 3 or chip_values.shape[1:] != (size, size):
            raise ValueError(
                f"RasterMerger needs chip values shaped "
                f"(band, {size}, {size}); got {chip_values.shape}"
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
        """Accumulate chip values and return the rasters completed by this batch.

        Args:
            indices: Original chip indices in batch order.
            values: Array shaped `(batch, band, y, x)` in the same order.

        Returns:
            Rasters in completion order, each on its original grid. Chips
            from `RasterChipper.iter_loaded()` complete in source order.
            Incomplete sources keep their sums until a later batch.
            With a staging store the returned rasters stay lazy.
        """
        completed = []
        for index, chip_values in zip(indices, values, strict=True):
            source_index = self.add(index, chip_values)
            if source_index is not None:
                grid = self._locations[index].source.geobox
                completed.append(wrap_raster(self.merge(source_index), grid))
        return completed

    def _accumulate(
        self,
        location: ChipLocation,
        values: np.ndarray,
        sums: np.ndarray | zarr.Array,
        weights: np.ndarray | zarr.Array,
    ) -> None:
        """Add the part of the chip inside its source grid, dropping padding."""
        grid = location.source.geobox
        height = min(self._size, grid.height - location.top)
        width = min(self._size, grid.width - location.left)
        rows = slice(location.top, location.top + height)
        cols = slice(location.left, location.left + width)
        taper = self._taper[:height, :width]

        sums[:, rows, cols] += values[:, :height, :width] * taper
        weights[rows, cols] += taper

    def check_complete(self) -> None:
        """Raise `ValueError` if any chip is missing across the source rasters."""
        missing = sum(len(chips) for chips in self._pending)
        if missing:
            raise ValueError(f"missing {missing} of {len(self._locations)} chips")

    def merge(self, source_index: int) -> np.ndarray | da.Array:
        """Return the weighted mean of one complete raster and release its sums.

        Call once for the source index returned by `add`.

        Args:
            source_index: The raster's index in the chipper's sources.

        Returns:
            float32 `(band, y, x)` on the raster's grid, lazy over the store
            when one is given.

        Raises:
            ValueError: The source is missing chips. Add them and retry.
        """
        if self._pending[source_index]:
            raise ValueError(f"cannot merge incomplete source {source_index}")

        sums, weights = self._buffers.pop(source_index)
        if isinstance(sums, np.ndarray) and isinstance(weights, np.ndarray):
            sums /= weights
            return sums

        return da.from_zarr(sums) / da.from_zarr(weights)

    def _create_buffers(self, source: ChipSource, bands: int) -> _Buffers:
        """Allocate one source's zeroed sums and weights on the same backend."""
        shape = tuple(source.geobox.shape)
        if self.store is None:
            sums = np.zeros((bands, *shape), dtype="float32")
            weights = np.zeros(shape, dtype="float32")
            return sums, weights

        import zarr

        size = self._size
        path = self.store / f"{source.index}.zarr"
        storage.refuse_existing(path, overwrite=False)
        group = zarr.open_group(
            str(path),
            mode="w-",
            zarr_format=3,
            # zarr refuses empty storage_options for a local path.
            storage_options=dict(path.storage_options) or None,
        )
        # Each chip rewrites the chunks it covers; compressing them costs more
        # time than the staging store saves.
        sums = group.create_array(
            "sums",
            shape=(bands, *shape),
            chunks=(bands, size, size),
            dtype="float32",
            fill_value=0,
            compressors=None,
        )
        weights = group.create_array(
            "weights",
            shape=shape,
            chunks=(size, size),
            dtype="float32",
            fill_value=0,
            compressors=None,
        )
        return sums, weights
