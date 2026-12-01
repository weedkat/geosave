"""Turn a one-level raster tree into model inputs, one per temporal sample."""

from typing import Literal

import xarray as xr

from geosave.geodata.core.conventions import TIME_COORDINATE
from geosave.geodata.core.raster.rules import datatree as tree_rules
from geosave.geodata.sampling.temporal import iter_samples
from geosave.geodata.utils.datetime import Freq
from geosave.ml.pipeline.typing import RasterTree, TemporalSamples

from geosave.ml.pipeline.preprocessing.steps.base import Step


class Preprocessor:
    """Run steps in order on a one-level raster tree, then split it into temporal samples.

    Each leaf of the tree is one raster, and each step turns a one-level tree
    into a one-level tree, so their order is the recipe: decode before
    compositing, mask clouds before reducing over time. Temporal sampling
    applies to each dated leaf on its own dates: the leaves share the calendar
    buckets, and each keeps its own observation in a bucket. Each sample is one
    model input on its own grid, still lazy.

    Args:
        steps: Operations in the order they run.
        time_freq: Time bucket length, such as "MS" for monthly buckets.
            None yields the prepared tree as the one input.
        time_window: Number of consecutive buckets in a window.
        time_stride: Number of buckets between window starts.
        time_keep: Which observation a bucket keeps when several occupy it.
        time_missing: `"skip"` omits windows with empty buckets. `"raise"`
            rejects the prepared tree before yielding any window.
        time_axis: Whether a window keeps `time`. False gives each dated node
            its one observation without `time`, for a model that reads single
            images; it needs `time_freq` and a `time_window` of 1.

    Raises:
        ValueError: `time_axis` is False without `time_freq` or with a
            `time_window` above 1.

    Examples:
        >>> preprocessor = Preprocessor(
        ...     [MaskAndScale(), Composite("MS", "median")], time_freq="MS"
        ... )
        >>> temporal_samples = preprocessor(raster_tree)
    """

    def __init__(
        self,
        steps: list[Step],
        *,
        time_freq: Freq | None = None,
        time_window: int = 1,
        time_stride: int = 1,
        time_keep: Literal["first", "last"] = "last",
        time_missing: Literal["skip", "raise"] = "skip",
        time_axis: bool = True,
    ) -> None:
        if not time_axis and (time_freq is None or time_window != 1):
            raise ValueError(
                "time_axis=False needs time_freq and time_window=1, so each "
                "window holds one observation"
            )
        self.steps = steps
        self.time_freq = time_freq
        self.time_window = time_window
        self.time_stride = time_stride
        self.time_keep: Literal["first", "last"] = time_keep
        self.time_missing: Literal["skip", "raise"] = time_missing
        self.time_axis = time_axis

    def __call__(self, raster_tree: RasterTree) -> TemporalSamples:
        """Return the prepared tree as one model input per temporal window.

        Args:
            raster_tree: One raster leaf per collection under the root.

        Returns:
            The prepared tree with each dated node on each window's
            observations, or the whole prepared tree when `time_freq` is None.

        Raises:
            RasterValidationError: The tree is not one level: the root holds
                rasters, or a child is a group.
            ValueError: A step refuses the tree, no window is complete, or a
                window has an empty bucket under `time_missing="raise"`.
        """
        raster_tree.gs.validate(tree_rules.one_level)
        prepared = raster_tree
        for step in self.steps:
            prepared = step(prepared)

        if self.time_freq is None:
            return (prepared,)

        temporal_samples = tuple(
            iter_samples(
                prepared,
                self.time_freq,
                size=self.time_window,
                stride=self.time_stride,
                keep=self.time_keep,
                missing=self.time_missing,
            )
        )
        if not temporal_samples:
            raise ValueError("the preprocessor produced no complete temporal window")
        if self.time_axis:
            return temporal_samples

        def squeeze_time(raster: xr.Dataset) -> xr.Dataset:
            # Static nodes have no `time`; `time` stays as a scalar coordinate.
            if TIME_COORDINATE not in raster.dims:
                return raster
            return raster.squeeze(TIME_COORDINATE)

        single_images = []
        for sample in temporal_samples:
            single_images.append(sample.map_over_datasets(squeeze_time))
        return tuple(single_images)
