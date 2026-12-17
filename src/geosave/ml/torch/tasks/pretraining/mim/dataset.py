"""Prepare reconstruction samples and stable indices for patch masking."""

from collections.abc import Mapping
from typing import Literal

from torch.utils.data import Dataset

from geosave.geodata.raster.context.typing import ContextReader
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.utils.datetime import Freq
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.typing import NamedRasters


class MIMDataset(Dataset):
    """Reserved for masked image modelling training. Construction raises NotImplementedError."""

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        preprocessor: RasterPreprocessor,
        context_readers: Mapping[str, ContextReader[NamedRasters]],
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
