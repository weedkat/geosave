"""Prepare reconstruction samples and stable indices for patch masking."""

from collections.abc import Sequence
from typing import Literal

from torch.utils.data import Dataset

from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.typing import Freq, Padding


class MIMDataset(Dataset):
    """Reserved for masked image modelling training. Construction raises NotImplementedError."""

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        preprocessing: Sequence[RasterStep],
        *,
        temporal_freq: Freq,
        temporal_size: int,
        temporal_stride: int,
        temporal_keep: Literal["first", "last"],
        temporal_missing: Literal["skip", "raise"],
        chip_size: int,
        chip_overlap: int | float,
        chip_padding: Padding,
        chip_constant_value: int | float,
    ) -> None:
        raise NotImplementedError(
            "MIMDataset is unavailable. Built-in training datasets support segmentation and regression."
        )
