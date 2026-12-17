"""Define a workflow with BasePipeline or build one with AutoPipeline.

A `BasePipeline` subclass defines its own inputs and outputs. A release with a configured
product can fetch imagery for a region. The pipeline returns the task output.
Call `output.publish(...)` to save a result. The PyTorch models, training
components and task pipelines are available from `geosave.ml.torch`.

Examples:
    Load the local release from the Train guide’s sample pair.

    >>> from geosave.ml import AutoPipeline
    >>> pipeline = AutoPipeline.from_pretrained("sample-pipeline")
    >>> model = pipeline.model
"""

from geosave.ml.pipeline.base import AutoPipeline, BasePipeline
from geosave.ml.pipeline.ingestion.raster.base import (
    RasterIngestor,
    RasterIngestorOutput,
)
from geosave.ml.pipeline.prediction.classification import ClassificationOutput
from geosave.ml.pipeline.prediction.regression import RegressionOutput
from geosave.ml.pipeline.prediction.segmentation import (
    SegmentationOutput,
    ThresholdCalibrator,
)
from geosave.ml.pipeline.preprocessing.raster.align_grid import AlignGrid
from geosave.ml.pipeline.preprocessing.raster.base import (
    RasterPreprocessor,
    RasterStep,
    SingleRasterStep,
)
from geosave.ml.pipeline.preprocessing.raster.composite import Composite
from geosave.ml.pipeline.preprocessing.raster.fill_missing import FillMissing
from geosave.ml.pipeline.preprocessing.raster.mask_and_scale import MaskAndScale
from geosave.ml.pipeline.preprocessing.raster.masks import (
    ClassMask,
    S2CloudlessMask,
    SCLCloudMask,
)
from geosave.ml.pipeline.preprocessing.raster.normalize import Normalize
from geosave.ml.pipeline.preprocessing.raster.select_bands import SelectBands
from geosave.ml.pipeline.preprocessing.raster.stack import Stack
from geosave.ml.pipeline.typing import PipelineInput, PipelineOutput
from geosave.ml.pipeline.utils import dispatch

__all__ = [
    "AutoPipeline",
    "BasePipeline",
    "PipelineInput",
    "PipelineOutput",
    "dispatch",
    "RasterIngestor",
    "RasterIngestorOutput",
    "RasterPreprocessor",
    "RasterStep",
    "SingleRasterStep",
    "AlignGrid",
    "ClassMask",
    "Composite",
    "FillMissing",
    "MaskAndScale",
    "Normalize",
    "S2CloudlessMask",
    "SCLCloudMask",
    "SelectBands",
    "Stack",
    "ClassificationOutput",
    "RegressionOutput",
    "SegmentationOutput",
    "ThresholdCalibrator",
]
