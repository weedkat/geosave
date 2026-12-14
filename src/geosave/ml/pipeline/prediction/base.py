"""Contract for turning named model inputs into one task's prediction."""

from abc import ABC, abstractmethod
from typing import Any

from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import URLPath


class Predictor(ABC):
    """Turn named model inputs into one task's prediction with the model it is given.

    ```text
    in    mapping of prepared model inputs
    out   prediction Dataset for rasters or GeoDataFrame for vector features
    ```

    One subclass per task and ML framework. The predictor holds what
    defines the prediction, which a release records; the `Pipeline` holds
    the model and passes how this run executes.
    """

    @abstractmethod
    def __call__(
        self,
        data: PipelineData,
        model: Any,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        staging_folder: URLPath | None,
    ) -> PipelineData:
        """Return the data with the prediction Dataset or GeoDataFrame.

        Args:
            data: The preprocessor's data, one array per pixel input.
            model: The model the predictor runs.
            device: Device to run the model on; "auto" picks CUDA when present.
            dtype: Floating-point type the model computes in, such as "bfloat16".
            batch_size: Model inputs per model call.
            staging_folder: Folder to write intermediate results to; None holds them in memory.
        """
