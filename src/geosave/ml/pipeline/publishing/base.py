"""Contract for writing a prediction in one product format and cataloguing it."""

from abc import ABC, abstractmethod

from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import URLPath


class Publisher(ABC):
    """Write the prediction in one product format, catalogued as STAC Items.

    ```text
    in    prediction Dataset or GeoDataFrame and a destination folder or URL prefix
    out   metadata["catalog"]: the written Items, one row each, read through `.stac`
    ```
    """

    @abstractmethod
    def __call__(self, data: PipelineData, *, destination: URLPath) -> PipelineData:
        """Write the prediction under `destination`.

        Args:
            data: The prediction and its run metadata.
            destination: Folder or URL prefix the files are written under.

        Returns:
            The data with `metadata["catalog"]`: the written Items, one row
            per Item, read through `.stac`.
        """
