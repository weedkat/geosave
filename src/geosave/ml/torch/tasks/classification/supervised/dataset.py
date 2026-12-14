"""One whole spatial sample and its scalar class ID per table row."""

import torch
from dask.base import compute
from torch.utils.data import Dataset

from geosave.geodata.raster.context.typing import ContextReader, ContextTensors
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.prediction.torch.classification import ClassificationPredictor
from geosave.ml.pipeline.prediction.torch.dataset import read_inputs
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.torch.tasks.dataset import open_raster_inputs
from geosave.typing import NamedRasters

type ClassificationSample = tuple[dict[str, torch.Tensor], ContextTensors, torch.Tensor]


class ClassificationDataset(Dataset[ClassificationSample]):
    """Read a whole image or image series and one class ID for its full extent.

    Each item is `(pixels, context, target)`. The target is a scalar int64
    tensor. All images in a batch must already have compatible shapes.

    Args:
        raster_paths: Named input raster paths for each table row.
        targets: One class ID per row, as an integer in the class map.
        preprocessor: Input preparation shared with prediction.
        predictor: Class map and temporal sampling shared with prediction.
        pixel_inputs: Names of the model's raster inputs.
        context_inputs: Readers for model context such as location or date.
        ingestor: Fetches missing rasters by name during regional prediction.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        targets: list[int],
        preprocessor: Preprocessor,
        predictor: ClassificationPredictor,
        pixel_inputs: tuple[str, ...],
        context_inputs: dict[str, ContextReader[NamedRasters]],
        ingestor: Ingestor | None = None,
    ) -> None:
        self.samples: list[NamedRasters] = []
        for paths, target in zip(raster_paths, targets, strict=True):
            if not isinstance(target, int) or target not in predictor.class_map:
                raise ValueError(
                    f"expected an integer class ID in class_map, got {target!r} for {paths}"
                )

            rasters = open_raster_inputs(paths, pixel_inputs, ingestor, preprocessor)
            samples = predictor.sample(rasters)
            if len(samples) != 1:
                raise ValueError(
                    f"expected exactly one temporal sample per class ID, "
                    f"got {len(samples)} for {paths}. Check the dates and sampling settings."
                )
            self.samples.append(samples[0])

        self.targets = torch.tensor(targets, dtype=torch.long)
        self.pixel_inputs = pixel_inputs
        self.context_inputs = context_inputs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> ClassificationSample:
        (sample,) = compute(self.samples[index])
        pixels, context = read_inputs(sample, self.pixel_inputs, self.context_inputs)
        return pixels, context, self.targets[index]
