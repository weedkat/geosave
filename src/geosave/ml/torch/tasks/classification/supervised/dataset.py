"""One temporal group and its scalar class ID per table row."""

from collections.abc import Mapping

from torch.utils.data import Dataset

from geosave.geodata.raster.context.typing import ContextReader
from geosave.ml.pipeline.ingestion.raster.base import RasterIngestor
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.typing import NamedRasters


class ClassificationDataset(Dataset):
    """Reserved for classification training. Construction raises NotImplementedError."""

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        targets: list[int],
        preprocessor: RasterPreprocessor,
        context_readers: Mapping[str, ContextReader[NamedRasters]],
        ingestor: RasterIngestor | None = None,
    ) -> None:
        raise NotImplementedError(
            "ClassificationDataset is unavailable. Built-in training datasets support segmentation and regression."
        )
