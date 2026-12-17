"""Unsupported training datasets fail before reading files."""

import pytest

from geosave.ml import RasterPreprocessor
from geosave.ml.torch.tasks.classification.supervised import ClassificationDataset


def test_classification_dataset_is_unavailable():
    with pytest.raises(NotImplementedError, match="ClassificationDataset"):
        ClassificationDataset(
            [{"image": "image.tif"}],
            [1],
            preprocessor=RasterPreprocessor(),
            context_readers={},
        )
