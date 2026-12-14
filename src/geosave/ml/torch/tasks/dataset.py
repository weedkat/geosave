"""Open the named raster inputs used by training tasks."""

import geosave as gs
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import NamedRasters

# Name of the target among a sample's named rasters, so the chipper cuts it with the inputs.
TARGET = "target"


def open_raster_inputs(
    paths: dict[str, str],
    pixel_inputs: tuple[str, ...],
    ingestor: Ingestor | None,
    preprocessor: Preprocessor,
) -> NamedRasters:
    """Open one row and prepare its named pixel inputs as the release does."""
    rasters = {name: gs.open_raster(path) for name, path in paths.items()}
    data = PipelineData(rasters)
    if ingestor is not None:
        data = ingestor(data)

    prepared = preprocessor(data).rasters
    return {name: prepared[name] for name in pixel_inputs}
