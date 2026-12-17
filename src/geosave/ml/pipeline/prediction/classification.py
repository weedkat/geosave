"""Classification results and publication."""

import geopandas as gpd
from upath import UPath

from geosave.ml.pipeline.typing import PipelineOutput
from geosave.typing import URLPath


class ClassificationOutput(PipelineOutput):
    """Classified footprints for the observed temporal groups."""

    classifications: gpd.GeoDataFrame

    def publish(self, destination: URLPath, *, overwrite: bool = False) -> UPath:
        """Write classified footprints to GeoParquet and return the file path.

        Args:
            destination: File ending in `.parquet` or `.geoparquet`.
            overwrite: Replace an existing file.
        """
        return self.classifications.gs.to_geoparquet(destination, overwrite=overwrite)
