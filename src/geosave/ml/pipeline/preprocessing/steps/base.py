"""Contracts for whole-scene and per-raster preprocessing operations."""

from abc import ABC, abstractmethod
from typing import ClassVar, cast

import xarray as xr

from geosave.typing import NamedRasters, Raster


class Step(ABC):
    """Transform a flat raster mapping, preserving unrelated entries.

    Use RasterStep when an operation transforms one raster at a time.
    Implement `__call__` for operations that need the full mapping.
    For example, AlignGrid reads the reference grid and Stack combines
    several inputs into one named output.
    """

    @abstractmethod
    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Build the complete mapping for the next step.

        Args:
            rasters: All named Datasets and DataArrays at this point in
                the recipe. Read them without modifying the caller's objects.

        Returns:
            The updated mapping, including unchanged entries. Preserve
            lazy arrays so the caller controls when to read pixels.
        """


class RasterStep[T: Raster](Step):
    """Transform each target independently or save one result under a new key.

    Implement `apply` to process one complete Dataset or DataArray.
    The inherited `__call__` copies the mapping and applies the operation
    once per target. A Dataset can have a different dtype for each variable.

    Args:
        targets: Existing raster keys to read. By default each result
            replaces its target in the returned mapping.
        output: New key for the result of a single target. Keeps the
            original raster available to later steps. The name applies
            to the mapping only and leaves band names intact.

    Attributes:
        accepted_types: Runtime input types. Defaults to Dataset and
            DataArray. Set this to `(xr.Dataset,)` for a step that reads
            Dataset variables, and use `RasterStep[xr.Dataset]` for typing.
    """

    accepted_types: ClassVar[tuple[type, ...]] = (xr.Dataset, xr.DataArray)

    def __init__(self, *, targets: list[str], output: str | None = None) -> None:
        if output is not None and len(targets) != 1:
            raise ValueError("a named output requires exactly one target")
        if len(targets) != len(set(targets)):
            raise ValueError(f"duplicate targets: {targets}")
        self.targets = targets
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Update the selected entries or add the named output."""
        if self.output is not None and self.output in rasters:
            raise ValueError(
                f"{type(self).__name__} output {self.output!r} already exists"
            )

        result = dict(rasters)
        for name in self.targets:
            value = rasters[name]
            if not isinstance(value, self.accepted_types):
                expected = " or ".join(kind.__name__ for kind in self.accepted_types)
                raise TypeError(
                    f"{type(self).__name__} on {name!r} requires {expected}, got {type(value).__name__}"
                )
            key = name if self.output is None else self.output
            result[key] = self.apply(cast("T", value))
        return result

    @abstractmethod
    def apply(self, raster: T) -> Raster:
        """Return the result for one selected Dataset or DataArray."""
