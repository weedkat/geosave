"""Run a PyTorch model on chips and merge its outputs for each temporal sample."""

from abc import abstractmethod
from dataclasses import asdict, replace

import torch
import xarray as xr
from torch.utils.data import DataLoader

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.merger import RasterMerger
from geosave.geodata.raster.sampling.temporal import iter_samples, stack_samples
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.raster.utils.rasters import get_shared_grid, time_coordinates
from geosave.geodata.raster.utils.tensor import resolve_torch_dtype
from geosave.geodata.raster.utils.wrap import wrap_xr
from geosave.geodata.utils.datetime import DateRange
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.prediction.torch.dataset import ChipDataset
from geosave.ml.pipeline.typing import PipelineData
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.typing import NamedRasters, Raster, URLPath


def _validate_mask(mask: Raster, inputs: NamedRasters) -> None:
    """Require one boolean per pixel on a model input's grid and timeline."""
    if not isinstance(mask, xr.DataArray) or mask.dtype != bool:
        raise ValueError("The invalidity mask must be a boolean DataArray.")

    mask.gs.validate()
    if mask.gs.geobox != get_shared_grid(inputs):
        raise ValueError("The invalidity mask and model inputs must share a grid.")

    spatial = mask.gs.spatial_dims
    if mask.dims not in (spatial, (TIME_COORDINATE, *spatial)):
        raise ValueError(
            f"The invalidity mask needs spatial dimensions {spatial} in that order, "
            "optionally preceded by time."
        )

    timeline = time_coordinates(mask)
    if not any(time_coordinates(raster).equals(timeline) for raster in inputs.values()):
        raise ValueError(
            "The invalidity mask must match the time labels and bounds of one model input."
        )


class DensePredictor(Predictor):
    """Predict every pixel by merging chip outputs on each temporal sample's grid.

    ```text
    input     data.rasters: arrays keyed by model input name (time, band, y, x)
    sample    gs.iter_samples(**sampling)            one mapping per temporal sample
    chip      gs.RasterChipper(size, overlap, mode)  from chipping
    model     chain(**pixels, **context)             raw outputs (batch, band, chip, chip)
    merge     gs.RasterMerger(window)                raw outputs (band, y, x) per sample
    output    data.prediction: postprocess per sample, stacked on time, as a Dataset
    ```

    The predictor holds no model and no run settings: it runs the model it
    is given, as the call says. Training chips and merges with the same
    `sample`, `create_chipper` and `create_merger`.

    Args:
        chipping: Chip size, overlap, edge policy and merge window.
        sampling: Temporal buckets and samples of dated inputs; None keeps
            `Sampling`'s defaults, as timeless inputs need.
        invalid_mask: Name of a boolean DataArray on the model grid with the
            dates and bounds of one input. The mask stays outside the model.
            Predictions are missing where every selected observation is
            flagged. None masks nothing.
    """

    _merge_folder = "raw_outputs"

    def __init__(
        self,
        chipping: Chipping,
        sampling: Sampling | None = None,
        *,
        invalid_mask: str | None = None,
    ) -> None:
        self.chipping = chipping
        self.sampling = sampling or Sampling()
        self.invalid_mask = invalid_mask

    def __call__(
        self,
        data: PipelineData,
        model: ModelChain,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        staging_folder: URLPath | None,
    ) -> PipelineData:
        """Predict named model inputs with `model` on `device`, autocast to `dtype`.

        Args:
            data: `rasters`: named model inputs.
            model: The model chain.
            device: Device to run the model on; "auto" picks CUDA when present.
            dtype: Floating-point type autocast computes in; "float32" leaves it off.
            batch_size: Chips per model call.
            staging_folder: Folder for the Zarr merge store. None merges in memory.

        Returns:
            The data with `prediction`: the prediction `((time,) y, x)` as a Dataset.
        """
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()

        store = None
        if staging_folder is not None:
            store = create_upath(staging_folder) / self._merge_folder

        # Weights stay float32; autocast lowers precision where it is safe, as mixed-precision training does.
        autocast_dtype = resolve_torch_dtype(dtype)
        with torch.autocast(
            torch.device(device).type,
            dtype=autocast_dtype,
            enabled=autocast_dtype != torch.float32,
        ):
            outputs_per_sample = self.predict_samples(
                data.rasters, model, batch_size, store
            )

        predictions = []
        timespans = []
        for timespan, raw_outputs in outputs_per_sample:
            predictions.append(self.postprocess(raw_outputs))
            timespans.append(timespan)

        prediction = stack_samples(predictions, timespans)

        return replace(data, prediction=prediction)

    def sample(self, rasters: NamedRasters) -> list[NamedRasters]:
        """Return the temporal samples of the named rasters, as `sampling` selects them."""
        return list(iter_samples(rasters, **asdict(self.sampling)))

    def create_chipper(
        self, samples: list[NamedRasters]
    ) -> RasterChipper[NamedRasters]:
        """Return the chipper over the samples, as `chipping` cuts them."""
        return RasterChipper(
            samples,
            size=self.chipping.size,
            overlap=self.chipping.overlap,
            mode=self.chipping.mode,
            constant_value=self.chipping.constant_value,
        )

    def create_merger(
        self, chipper: RasterChipper[NamedRasters], store: URLPath | None
    ) -> RasterMerger:
        """Create a merger for chip outputs using the configured overlap window.

        Args:
            chipper: The chipper the chips come from.
            store: Folder to accumulate in; None holds the sums in memory.
        """
        return RasterMerger(chipper, window=self.chipping.window, store=store)

    @torch.inference_mode()
    def predict_samples(
        self,
        rasters: NamedRasters,
        model: ModelChain,
        batch_size: int,
        store: URLPath | None,
    ) -> list[tuple[DateRange | None, xr.DataArray]]:
        """Run the model on chips and merge its raw outputs for each temporal sample.

        Args:
            rasters: Named inputs; each model pixel input as `Stack` writes it.
            model: The model chain.
            batch_size: Chips per model call.
            store: Folder to merge in; None merges in memory.

        Returns:
            Each sample's timespan (None when timeless) and float32 outputs
            `(band, y, x)` on its grid. Segmentation yields class logits and
            regression yields estimates, before task-specific postprocessing.
        """
        weights = next(model.parameters())

        pixel_rasters = {name: rasters[name] for name in model.pixel_inputs}

        mask_name = self.invalid_mask
        if mask_name is None:
            samples = self.sample(pixel_rasters)
            invalid_masks = [None] * len(samples)
        else:
            if mask_name in pixel_rasters:
                raise ValueError(
                    f"The invalidity mask {mask_name!r} is also a model input."
                )

            # Matching an input's entire timeline keeps the mask from changing
            # the available samples or the observation selected in a bucket.
            mask = rasters[mask_name]
            _validate_mask(mask, pixel_rasters)
            samples_with_masks = self.sample({**pixel_rasters, mask_name: mask})

            samples = []
            invalid_masks = []
            for sample in samples_with_masks:
                samples.append({name: sample[name] for name in model.pixel_inputs})
                invalid_masks.append(sample[mask_name])

        chipper = self.create_chipper(samples)
        merger = self.create_merger(chipper, store)
        dataset = ChipDataset(chipper, model.pixel_inputs, model.context_inputs)
        loader = DataLoader(dataset, batch_size=batch_size)

        outputs_per_sample = []
        for pixels, context, chip_indexes in loader:
            # Pixels take the weights' dtype; context keeps its reader's.
            inputs = {}
            for name, tensor in pixels.items():
                inputs[name] = tensor.to(weights.device, weights.dtype)
            for name, tensor in context.items():
                inputs[name] = tensor.to(weights.device)

            batch_outputs = model(**inputs).float().cpu().numpy()

            for chip_index, chip_outputs in zip(
                chip_indexes.tolist(), batch_outputs, strict=True
            ):
                source_index = merger.add(chip_index, chip_outputs)
                if source_index is None:
                    continue

                source = chipper.sources[source_index]
                raw_outputs = wrap_xr(merger.merge(source_index), source.geobox)

                # A pixel flagged in every observation of the sample gets no prediction.
                invalid_mask = invalid_masks[source_index]
                if invalid_mask is not None:
                    if TIME_COORDINATE in invalid_mask.dims:
                        invalid_mask = invalid_mask.all(TIME_COORDINATE)
                    raw_outputs = raw_outputs.where(~invalid_mask.data)

                outputs_per_sample.append((source.timespan, raw_outputs))

        return outputs_per_sample

    @abstractmethod
    def postprocess(self, raw_outputs: xr.DataArray, /) -> xr.Dataset:
        """Turn one sample's merged outputs `(band, y, x)` into a prediction Dataset."""
