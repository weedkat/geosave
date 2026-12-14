"""The ordered raster recipe shared by training and prediction."""

from dataclasses import replace

from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.typing import PipelineData


class Preprocessor:
    """Apply steps to named rasters in order, carrying the run metadata onward.

    The training DataModule builds this stage from `preprocessing_steps`
    and passes it to the released pipeline. Each step sees the complete
    raster mapping returned by the preceding step. Sampling and chipping
    happen after preprocessing.

    Args:
        steps: Operations in execution order. An empty list passes the
            input mapping through unchanged.

    Examples:
        Build a model input named `image` from a Dataset named `optical`.

        >>> from geosave.ml import MaskAndScale, Preprocessor, SelectBands, Stack
        >>> recipe = Preprocessor([
        ...     SelectBands(targets=["optical"], bands=["red", "nir"]),
        ...     MaskAndScale(targets=["optical"]),
        ...     Stack(inputs=["optical"], output="image", dtype="float32"),
        ... ])
    """

    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps

    def __call__(self, data: PipelineData) -> PipelineData:
        """Apply the recipe to the stage’s named inputs.

        Args:
            data: PipelineData containing a mapping of Datasets or DataArrays.

        Returns:
            A new PipelineData with the final raster mapping, the same
            metadata and any existing prediction.
        """
        rasters = data.rasters
        for step in self.steps:
            rasters = step(rasters)

        return replace(data, rasters=rasters)
