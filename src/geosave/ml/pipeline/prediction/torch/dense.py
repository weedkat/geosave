"""The predictor of dense tasks: run a PyTorch model chain over chips and merge its logits."""

from abc import abstractmethod

import torch
import xarray as xr

from geosave.geodata.io.storage import Location
from geosave.geodata.sampling.chipper import RasterChipper
from geosave.geodata.sampling.layout import ChipMode
from geosave.geodata.sampling.merger import MergeWindow, RasterMerger
from geosave.ml.pipeline.prediction.base import Predictor, stack_samples
from geosave.ml.pipeline.typing import PredictedRaster, TemporalSamples
from geosave.ml.torch.model.chain.chain import ModelChain


class DensePredictor(Predictor[PredictedRaster]):
    """Predict every pixel of every temporal sample by merging the model's logits over chips.

    ```text
    temporal_samples    tuple[DataTree], one per sample; leaf <name>: (band, y, x) or (time, band, y, x)
      chips             per leaf, float32: (batch, band, size, size) or (batch, time, band, size, size)
      model             model(<leaf name>=pixels, <context name>=context) -> logits (batch, band, size, size)
      merge             per sample, float32: (band, y, x) on the sample's grid; NaN where no chip reached
      postprocess       per sample: Dataset (y, x), one variable per output
    prediction          Dataset ((time,) y, x): samples stacked on time, a timeless sample without it
    ```

    Leaf names are the model's input names; `context` names the other inputs,
    read from each chip.

    Args:
        model: The PyTorch model chain, on the device it runs on.
        size: Chip height and width in pixels.
        overlap: Pixels neighbouring chips share, or a fraction of `size` in [0, 1).
        mode: Edge policy: "reflect", "edge", "wrap" or "constant" pad the
            border, "shift" moves the last chip inward, "drop" skips
            incomplete chips.
        constant_value: Fill of "constant" padding.
        window: Taper weighting overlapping logits, such as "boxcar" or "hann".
        batch_size: Chips per model call.
        context: Model input names mapped to the context readers of each chip,
            names in `CONTEXT_READERS` such as `{"centroid": "centroid"}`;
            None reads no context.
        staging_folder: Folder to merge logits in as Zarr; None merges in memory.
    """

    def __init__(
        self,
        model: ModelChain,
        *,
        size: int,
        overlap: int | float = 0,
        mode: ChipMode = "reflect",
        constant_value: int | float = 0,
        window: MergeWindow = "boxcar",
        batch_size: int = 8,
        context: dict[str, str] | None = None,
        staging_folder: Location | None = None,
    ) -> None:
        self.model = model
        self.size = size
        self.overlap = overlap
        self.mode: ChipMode = mode
        self.constant_value = constant_value
        self.window: MergeWindow = window
        self.batch_size = batch_size
        self.context = {} if context is None else context
        self.staging_folder = staging_folder

    def __call__(self, temporal_samples: TemporalSamples) -> PredictedRaster:
        """Return the prediction of every temporal sample, stacked along `time`.

        Args:
            temporal_samples: Prepared raster trees, one per temporal sample.

        Returns:
            One prediction per sample along `time`; a timeless sample's alone.
        """
        chipper = RasterChipper(
            temporal_samples,
            size=self.size,
            overlap=self.overlap,
            mode=self.mode,
            constant_value=self.constant_value,
        )
        merger = RasterMerger(chipper, window=self.window, store=self.staging_folder)
        device = next(self.model.parameters()).device
        self.model.eval()

        with torch.inference_mode():
            for batch in chipper.iter_batches(self.batch_size):
                pixels, context_tensors = batch.to_tensor(context=self.context)

                inputs = {}
                for name, tensor in pixels.items():
                    inputs[name] = tensor.to(device, torch.float32)
                for name, tensor in context_tensors.items():
                    inputs[name] = tensor.to(device)

                logits = self.model(**inputs).float().cpu().numpy()

                for location, chip_logits in zip(batch.locations, logits, strict=True):
                    merger.add(location, chip_logits)

        predictions = []
        for merged_logits in merger.merge():
            predictions.append(self.postprocess(merged_logits))

        timespans = []
        for source in chipper.sources:
            timespans.append(source.timespan)

        return stack_samples(predictions, timespans)

    @abstractmethod
    def postprocess(self, logits: xr.DataArray) -> xr.Dataset:
        """Return one sample's prediction from its merged `(band, y, x)` logits."""
