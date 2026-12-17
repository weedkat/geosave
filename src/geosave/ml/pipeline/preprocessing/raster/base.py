"""Contracts for whole-scene and per-raster preprocessing operations."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import ClassVar, cast

import xarray as xr

from geosave.typing import NamedRasters, Raster


class RasterStep(ABC):
    """Read named rasters and return an updated mapping.

    Declare the keys read and written in execution order. A key in both
    lists is updated. Leave unrelated rasters and the caller's mapping intact.
    """

    in_keys: list[str]
    out_keys: list[str]

    def source_bands(self, name: str) -> dict[str, str | None]:
        """Describe bands and alternatives for a key read by this step.

        Args:
            name: One of the source keys in `in_keys`.

        Returns:
            Band names mapped to optional fallback raster keys. Return an empty
            mapping for a band-agnostic step.
        """
        return {}

    @abstractmethod
    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Return updated rasters without mutating the caller's input."""


class SingleRasterStep[T: Raster](RasterStep):
    """Transform each target independently or save one result under a new key.

    Implement `apply` to process one complete Dataset or DataArray.
    The inherited `__call__` copies the mapping and applies the operation
    once per target. A Dataset can have a different dtype for each variable.

    Args:
        targets: Existing raster keys to read. Defaults to `["image"]`.
        output: New key for the result of a single target. Keeps the
            original raster available to later steps. The name applies
            to the mapping only and leaves band names intact.

    Attributes:
        accepted_types: Runtime input types. Defaults to Dataset and
            DataArray. Set this to `(xr.Dataset,)` for a step that reads
            Dataset variables, and use `SingleRasterStep[xr.Dataset]` for typing.
    """

    accepted_types: ClassVar[tuple[type, ...]] = (xr.Dataset, xr.DataArray)

    def __init__(
        self, *, targets: list[str] | None = None, output: str | None = None
    ) -> None:
        if targets is None:
            targets = ["image"]
        if output is not None and len(targets) != 1:
            raise ValueError("a named output requires exactly one target")
        if len(targets) != len(set(targets)):
            raise ValueError(f"duplicate targets: {targets}")
        self.targets = targets
        self.output = output
        self.in_keys = targets
        self.out_keys = targets if output is None else [output]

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


class RasterPreprocessor:
    """Apply steps to named rasters in order.

    The training DataModule builds this stage from `preprocessing`
    and passes it to the released pipeline. Each step sees the complete
    raster mapping returned by the preceding step. Temporal grouping and chipping
    happen after preprocessing.

    Args:
        steps: Operations in execution order. Omit to select or rename keys only.
        outputs: Raster names in prediction order, or a mapping from prepared
            keys to model keys, such as `{"s2": "image"}`. Renaming only changes
            the mapping key. Omit to pass every raster through. Use `return_all=True` to inspect the
            complete mapping before selection and renaming.

    Examples:
        Build a model input named `image` from a Dataset named `optical`.

        >>> from geosave.ml import MaskAndScale, RasterPreprocessor, SelectBands
        >>> recipe = RasterPreprocessor([
        ...     SelectBands(targets=["optical"], bands=["red", "nir"]),
        ...     MaskAndScale(targets=["optical"]),
        ... ], outputs={"optical": "image"})
    """

    def __init__(
        self,
        steps: Sequence[RasterStep] = (),
        *,
        outputs: Sequence[str] | Mapping[str, str] | None = None,
    ) -> None:
        self.steps = steps
        self.outputs: dict[str, str] | None = None
        if outputs is not None:
            if isinstance(outputs, str) or not outputs:
                raise ValueError(
                    "outputs must be a non-empty list or mapping of raster names"
                )
            names = (
                dict(outputs)
                if isinstance(outputs, Mapping)
                else {key: key for key in outputs}
            )
            if len(set(names.values())) != len(outputs):
                raise ValueError("Each preprocessing output must have a unique name")
            self.outputs = names

    def raster_sources(self) -> dict[str, dict[str, str | None]]:
        """Find source rasters read before they are produced by a step.

        Returns:
            Source keys and known band requirements in first-use order.
        """
        sources: dict[str, dict[str, str | None]] = {}
        produced: set[str] = set()
        for step in self.steps:
            for name in step.in_keys:
                if name in produced:
                    continue
                bands = sources.setdefault(name, {})
                for band, fallback in step.source_bands(name).items():
                    if fallback is not None or band not in bands:
                        bands[band] = fallback

            produced.update(set(step.out_keys) - set(step.in_keys))

        for name in self.outputs or ():
            if name not in produced:
                sources.setdefault(name, {})
        return sources

    @property
    def in_keys(self) -> list[str]:
        """External keys in first-use order, excluding intermediate results."""
        return list(self.raster_sources())

    @property
    def out_keys(self) -> list[str]:
        """Selected model keys, or all statically known keys for pass-through."""
        if self.outputs is not None:
            return list(self.outputs.values())

        keys = dict.fromkeys(self.in_keys)
        for step in self.steps:
            keys.update(dict.fromkeys(step.out_keys))
        return list(keys)

    def __call__(
        self, rasters: NamedRasters, *, return_all: bool = False
    ) -> NamedRasters:
        """Apply the recipe without changing the supplied mapping.

        Args:
            rasters: Named observations.
            return_all: Return all intermediate keys before final selection
                and renaming, including masks and other auxiliary rasters.
        """
        for step in self.steps:
            rasters = step(rasters)

        if return_all or self.outputs is None:
            return rasters

        return {target: rasters[source] for source, target in self.outputs.items()}
