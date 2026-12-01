"""Contract for writing a prediction in one product format."""

from abc import ABC, abstractmethod

from upath import UPath

from geosave.geodata.io.storage import Location


class Publisher[Prediction](ABC):
    """A writer of a prediction in one product format.

    `Prediction` is the representation it writes and must be the one the
    pipeline's predictor makes: `PredictedRaster` or `PredictedGeometries`.
    """

    @abstractmethod
    def __call__(self, prediction: Prediction, destination: Location) -> list[UPath]:
        """Write a prediction under a destination.

        Args:
            prediction: The predictor's prediction.
            destination: Folder or URL prefix the files are written under.

        Returns:
            The written files.
        """
