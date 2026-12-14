"""Continuous regression targets and the input chips that cover them."""

import xarray as xr
from dask.base import compute
from torch import Tensor
from torch.utils.data import Dataset

import geosave as gs
from geosave.geodata.raster.context.typing import ContextReader, ContextTensors
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.prediction.torch.dataset import read_inputs
from geosave.ml.pipeline.prediction.torch.regression import RegressionPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.torch.tasks.dataset import TARGET, open_raster_inputs
from geosave.typing import NamedRasters

type RegressionSample = tuple[dict[str, Tensor], ContextTensors, Tensor, int]


def open_target(path: str, variables: list[str]) -> xr.Dataset:
    """Open named measurements in model order, decoding nodata, scale and offset.

    Args:
        path: Target file with one spatial band per quantity.
        variables: Band names in the order the model predicts them.

    Returns:
        A lazy float32 Dataset of physical values with NaN for missing measurements.
    """
    target = gs.open_raster(path, mask_and_scale=True)[variables]
    for name, band in target.data_vars.items():
        if band.ndim != 2 or band.gs.spatial_dims is None:
            raise ValueError(
                f"target {path!r} needs a two-dimensional band for {name!r}"
            )

    return target.astype("float32")


class RegressionDataset(Dataset[RegressionSample]):
    """Pair each temporal sample with its measured quantities on the same grid.

    Each chip gives `(pixels, context, target, index)`. The target has shape
    `(variable, y, x)`, including the variable axis for one quantity.

    Args:
        raster_paths: Named input paths for each row of the split.
        target_paths: One target raster path per row.
        preprocessor: The release's preprocessing steps.
        predictor: The variable order, temporal sampling and chipping for release.
        pixel_inputs: Model input names on the target grid.
        context_inputs: Readers for additional inputs such as date and location.
        ingestor: Fetches missing rasters by name during regional prediction.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        preprocessor: Preprocessor,
        predictor: RegressionPredictor,
        pixel_inputs: tuple[str, ...],
        context_inputs: dict[str, ContextReader[NamedRasters]],
        ingestor: Ingestor | None = None,
    ) -> None:
        if TARGET in pixel_inputs:
            raise ValueError(f"pixel input {TARGET!r} is reserved for supervision")
        if predictor.chipping.mode == "constant":
            raise ValueError(
                "constant padding invents target measurements. Use reflect, edge or wrap."
            )

        samples: list[NamedRasters] = []
        for paths, target_path in zip(raster_paths, target_paths, strict=True):
            inputs = open_raster_inputs(paths, pixel_inputs, ingestor, preprocessor)
            row_samples = predictor.sample(inputs)
            if len(row_samples) != 1:
                raise ValueError(
                    f"expected exactly one temporal sample for target {target_path!r}, "
                    f"got {len(row_samples)}. Check the row's dates and sampling settings."
                )

            target = open_target(target_path, predictor.variables)
            samples.append({**row_samples[0], TARGET: target})

        self.chipper = predictor.create_chipper(samples)
        self.pixel_inputs = pixel_inputs
        self.context_inputs = context_inputs

    def __len__(self) -> int:
        return len(self.chipper)

    def __getitem__(self, index: int) -> RegressionSample:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[RegressionSample]:
        """Read a batch of input chips and measurements in one computation."""
        chips = compute(*[self.chipper[index] for index in indices])

        samples = []
        for index, chip in zip(indices, chips, strict=True):
            pixels, context = read_inputs(chip, self.pixel_inputs, self.context_inputs)
            target = chip[TARGET].gs.to_tensor()
            samples.append((pixels, context, target, index))
        return samples

    def read_target(self, source_index: int) -> Tensor:
        """Read all measurements on the original grid for whole-source evaluation."""
        return self.chipper.rasters[source_index][TARGET].gs.to_tensor()
