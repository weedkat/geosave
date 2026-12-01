"""The pipeline that runs a model from a region to a published prediction, and its stages.

`Pipeline` is the interface for using a model, as a Hugging Face pipeline is,
with one stage per geospatial concern. Each ML framework has its own
subpackage; `geosave.ml.torch` holds PyTorch model chains, modules, training
and the predictors that run a model chain.

Examples:
    >>> from geosave.ml import Pipeline
    >>> pipeline = Pipeline.from_pretrained("org/landcover-s2")
    >>> classes = pipeline(pipeline.ingest(region))
"""

from geosave.ml.pipeline.ingestion.base import RasterIngestor
from geosave.ml.pipeline.ingestion.sentinel1_rtc import Sentinel1RTCIngestor
from geosave.ml.pipeline.ingestion.sentinel2_l2a import Sentinel2L2AIngestor
from .pipeline.pipeline import Pipeline
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.base import LeafStep, Step
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.stack import Stack
from geosave.ml.pipeline.publishing.cog import CogPublisher
from geosave.ml.pipeline.publishing.base import Publisher

__all__ = [
    "CogPublisher",
    "Composite",
    "LeafStep",
    "MaskAndScale",
    "Pipeline",
    "Predictor",
    "Preprocessor",
    "Publisher",
    "RasterIngestor",
    "Sentinel1RTCIngestor",
    "Sentinel2L2AIngestor",
    "Stack",
    "Step",
]
