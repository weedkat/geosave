"""Use a released model through its Pipeline or reuse the model independently.

`Pipeline` runs prediction on named rasters. A release with a configured
product can fetch imagery for a region. Its stages exchange `PipelineData`.
Call the configured publisher separately. The PyTorch models, training
components and predictors are available from `geosave.ml.torch`.

Examples:
    Load the local release from the Train guide’s sample pair.

    >>> from geosave.ml import Pipeline
    >>> pipeline = Pipeline.from_pretrained("sample-pipeline")
    >>> model = pipeline.model
"""

from typing import TYPE_CHECKING, Any

from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.align_grid import AlignGrid
from geosave.ml.pipeline.preprocessing.steps.base import RasterStep, Step
from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.fill_missing import FillMissing
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from geosave.ml.pipeline.preprocessing.steps.masks import (
    ClassMask,
    S2CloudlessMask,
    SCLCloudMask,
)
from geosave.ml.pipeline.preprocessing.steps.normalize import Normalize
from geosave.ml.pipeline.preprocessing.steps.select_bands import SelectBands
from geosave.ml.pipeline.preprocessing.steps.stack import Stack
from geosave.ml.pipeline.publishing.base import Publisher

from .pipeline.pipeline import Pipeline
from .pipeline.typing import PipelineData

if TYPE_CHECKING:
    from geosave.ml.pipeline.publishing.cog import CogPublisher


def __getattr__(name: str) -> Any:
    """Import STAC publishing only when requested."""
    if name == "CogPublisher":
        from geosave.ml.pipeline.publishing.cog import CogPublisher

        return CogPublisher
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "AlignGrid",
    "CogPublisher",
    "Composite",
    "FillMissing",
    "Ingestor",
    "Normalize",
    "Pipeline",
    "PipelineData",
    "Predictor",
    "Preprocessor",
    "Publisher",
    "MaskAndScale",
    "SCLCloudMask",
    "ClassMask",
    "S2CloudlessMask",
    "RasterStep",
    "SelectBands",
    "Stack",
    "Step",
]
