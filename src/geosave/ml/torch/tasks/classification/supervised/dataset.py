"""One temporal group and its scalar class ID per table row."""

from collections.abc import Sequence

from torch.utils.data import Dataset

from geosave.ml.pipeline.preprocessing.raster.base import RasterStep


class ClassificationDataset(Dataset):
    """Reserved for classification training. Construction raises NotImplementedError."""

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        targets: list[int],
        preprocessing: Sequence[RasterStep],
    ) -> None:
        raise NotImplementedError(
            "ClassificationDataset is unavailable. Built-in training datasets support segmentation and regression."
        )
