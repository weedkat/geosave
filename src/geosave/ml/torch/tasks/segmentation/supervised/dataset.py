"""Segmentation data: rasters and their target, chipped as the release chips them."""

import xarray as xr
from dask.base import compute
from torch import Tensor
from torch.utils.data import Dataset

import geosave as gs
from geosave.geodata.raster.context.typing import ContextReader, ContextTensors
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.prediction.torch.dataset import read_inputs
from geosave.ml.pipeline.prediction.torch.segmentation import SegmentationPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.torch.tasks.dataset import TARGET, open_raster_inputs
from geosave.typing import NamedRasters


def open_target(path: str, remap: dict[int, int] | None, nodata: int) -> xr.DataArray:
    """Open a one-band target file as lazy int64 class IDs `(y, x)`.

    Args:
        path: One spatial band of integer flag values or class IDs and `nodata`.
            The target may carry a scalar date.
        remap: Every flag value mapped to its class ID, or to `nodata`;
            None keeps the values, already class IDs.
        nodata: Class ID of pixels without a class.

    Raises:
        ValueError: The file does not contain a single two-dimensional integer band.
    """
    bands = gs.open_raster(path).data_vars
    if len(bands) != 1:
        raise ValueError(f"target {path!r} must have one band, got {len(bands)}")

    (flags,) = bands.values()
    if flags.ndim != 2 or flags.gs.spatial_dims is None:
        raise ValueError(
            f"target {path!r} must have only two spatial dimensions, got {flags.dims}"
        )
    if flags.dtype.kind not in "iu":
        raise ValueError(
            f"target {path!r} must contain integer codes, got {flags.dtype}"
        )

    target = flags.astype("int64")
    if remap is not None:
        target = target.gs.remap_flags(remap, nodata=nodata)
    return target


type SupervisedSample = tuple[dict[str, Tensor], ContextTensors, Tensor, int]


class SemSegDataset(Dataset[SupervisedSample]):
    """Chips of rasters and their target, as the release prepares and chips them, by chip index.

    ```text
    in    index, a position in chipper.locations
    out   (pixels, context, target, index)
          pixels   float32 per input, (band, size, size) or (time, band, size, size)
          context  one tensor per context input
          target   int64 class IDs, (size, size)
    ```

    Each row pairs one temporal sample with one target. The release's
    ingestor, preprocessor and sampling prepare the sample, which may
    contain several sensors and frames. The chipper cuts the sample and
    target together. Pixels and context are read as in prediction.

    Args:
        raster_paths: Each named raster's file, one dict per target.
        target_paths: Target files, as `open_target` opens them.
        preprocessor: The release's preprocessor.
        remap: Every flag value mapped to its class ID, or to `nodata`;
            None when targets already hold class IDs.
        predictor: The release's class IDs, nodata, temporal sampling and chipping.
        pixel_inputs: Model input names sharing the target grid. The name
            `target` is reserved for supervision.
        context_inputs: Model input names mapped to functions that derive
            values from the chip's grid and dates.
        ingestor: Fetches missing rasters by name during regional prediction.
            None passes them through.

    Attributes:
        chipper: One source per row, with its target among its rasters.

    Raises:
        ValueError: A row yields zero or multiple temporal samples, its target
            is invalid, a pixel input is named `target`, or padding is constant.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        preprocessor: Preprocessor,
        remap: dict[int, int] | None,
        predictor: SegmentationPredictor,
        pixel_inputs: tuple[str, ...],
        context_inputs: dict[str, ContextReader[NamedRasters]],
        ingestor: Ingestor | None = None,
    ) -> None:
        if TARGET in pixel_inputs:
            raise ValueError(f"pixel input {TARGET!r} is reserved for supervision")

        if predictor.chipping.mode == "constant":
            raise ValueError(
                "constant padding gives padded target pixels a class; "
                "chip with reflect, edge or wrap"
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

            target = open_target(target_path, remap, predictor.nodata)
            samples.append({**row_samples[0], TARGET: target})

        self.chipper = predictor.create_chipper(samples)
        self.pixel_inputs = pixel_inputs
        self.context_inputs = context_inputs

    def __len__(self) -> int:
        return len(self.chipper)

    def __getitem__(self, index: int) -> SupervisedSample:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[SupervisedSample]:
        """Read the images and targets for a batch in one computation."""
        chips = compute(*[self.chipper[index] for index in indices])

        samples = []
        for index, chip in zip(indices, chips, strict=True):
            pixels, context = read_inputs(chip, self.pixel_inputs, self.context_inputs)
            target = chip[TARGET].gs.to_tensor()
            samples.append((pixels, context, target, index))
        return samples

    def read_target(self, source_index: int) -> Tensor:
        """Read a complete, unpadded target for a source whose chips have been evaluated."""
        return self.chipper.rasters[source_index][TARGET].gs.to_tensor()
