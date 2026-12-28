"""Define a workflow with BasePipeline or build one with AutoPipeline.

A `BasePipeline` subclass defines its own inputs and outputs. A release with a configured
product can fetch imagery for a region. The pipeline returns the task output.
Save a segmentation map with `output.class_ids.gs.to_cog(...)` and classified
footprints with `output.to_geoparquet(...)`. The PyTorch models, training
components and task pipelines are available from `geosave.ml.torch`.

Examples:
    Load the local release from the Train guide’s sample pair.

    >>> from geosave.ml.torch import SegmentationPipeline
    >>> pipeline = SegmentationPipeline.from_pretrained("sample-pipeline")
    >>> model = pipeline.model
"""

from geosave.ml.pipeline.base import AutoPipeline, BasePipeline
from geosave.ml.pipeline.typing import PipelineInput, PipelineOutput
from geosave.ml.pipeline.preprocessing.raster.align_grid import AlignGrid
from geosave.ml.pipeline.preprocessing.raster.base import (
    RasterStep,
    preprocess_rasters,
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
from geosave.ml.pipeline.preprocessing.raster.rename import Rename
from geosave.ml.pipeline.preprocessing.raster.select_bands import (
    SelectBand,
    SelectBands,
)

__all__ = [
    "AutoPipeline",
    "BasePipeline",
    "PipelineInput",
    "PipelineOutput",
    "preprocess_rasters",
    "RasterStep",
    "AlignGrid",
    "ClassMask",
    "Composite",
    "FillMissing",
    "MaskAndScale",
    "Normalize",
    "Rename",
    "S2CloudlessMask",
    "SCLCloudMask",
    "SelectBand",
    "SelectBands",
]
