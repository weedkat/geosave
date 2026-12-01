"""Contract for turning temporal samples into one task's prediction, and stacking samples on `time`."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
import xarray as xr

from geosave.geodata.core.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.utils.datetime import DateRange
from geosave.ml.pipeline.typing import TemporalSamples


class Predictor[Prediction](ABC):
    """A maker of one task's prediction from the temporal samples, with the model it runs.

    A predictor holds its model and is specific to the model's framework and
    its task. `Prediction` is the representation it returns: `PredictedRaster`
    for dense tasks such as segmentation or regression, `PredictedGeometries`
    for detections. A pipeline release saves the model with its own
    `save_pretrained` and loads it back with its class's `from_pretrained`.

    Attributes:
        model: The model this predictor runs.
    """

    model: Any

    @abstractmethod
    def __call__(self, temporal_samples: TemporalSamples) -> Prediction:
        """Return the prediction over every temporal sample.

        Args:
            temporal_samples: Prepared raster trees, one per temporal sample.
        """


def stack_samples(
    predictions: list[xr.Dataset], timespans: list[DateRange | None]
) -> xr.Dataset:
    """Stack each temporal sample's prediction along `time`, dated by the sample.

    A sample's label is the start of its timespan; `start_datetime` and
    `end_datetime` hold the whole timespan. A single timeless sample's
    prediction is returned without `time`.

    Args:
        predictions: One prediction per temporal sample, in sample order.
        timespans: Each sample's timespan, None for a timeless sample.

    Returns:
        The predictions along `time`, or the one timeless prediction.

    Raises:
        ValueError: No sample was predicted, or a timeless sample is among several.
    """
    if not predictions:
        raise ValueError("no temporal sample was predicted")

    if timespans == [None]:
        return predictions[0]

    dated: list[xr.Dataset] = []
    for prediction, timespan in zip(predictions, timespans, strict=True):
        if timespan is None:
            raise ValueError("a timeless sample cannot be stacked with others")

        start, end = pd.Timestamp(timespan[0]), pd.Timestamp(timespan[1])
        prediction = prediction.expand_dims(time=[start])
        prediction = prediction.assign_coords(
            {START_DATETIME: ("time", [start]), END_DATETIME: ("time", [end])}
        )
        dated.append(prediction)

    return xr.concat(dated, dim="time")
