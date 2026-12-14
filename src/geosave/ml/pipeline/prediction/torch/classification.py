"""Classify each complete temporal sample at its original spatial extent."""

from dataclasses import asdict, replace
from itertools import batched

import geopandas as gpd
import torch
from dask.base import compute
from torch.utils.data import default_collate

from geosave.geodata.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.raster.sampling.temporal import iter_samples
from geosave.geodata.raster.sampling.typing import Sampling
from geosave.geodata.raster.utils.rasters import get_shared_grid
from geosave.geodata.raster.utils.tensor import resolve_torch_dtype
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.prediction.torch.dataset import read_inputs
from geosave.ml.pipeline.typing import PipelineData
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.typing import NamedRasters, URLPath


class ClassificationPredictor(Predictor):
    """Predict one class and its probability for each whole image or time series.

    The prediction GeoDataFrame has one polygon per temporal sample in the
    input CRS. Each row holds `class_id`, `class_name` and `confidence`.
    Dated inputs also supply `start_datetime` and `end_datetime`.

    Args:
        class_map: Consecutive class IDs from zero mapped to class names.
        sampling: How to group dated inputs into temporal samples.

    Examples:
        >>> predictor = ClassificationPredictor({0: "forest", 1: "cropland"})
        >>> pipeline = Pipeline(model, predictor)
    """

    def __init__(
        self, class_map: dict[int, str], sampling: Sampling | None = None
    ) -> None:
        if len(class_map) < 2 or set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map needs at least two consecutive class IDs from 0"
            )

        self.class_map = class_map
        self.sampling = sampling or Sampling()

    def sample(self, rasters: NamedRasters) -> list[NamedRasters]:
        """Group aligned inputs by date while keeping their full spatial extent."""
        get_shared_grid(rasters)
        return list(iter_samples(rasters, **asdict(self.sampling)))

    @torch.inference_mode()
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
        """Classify complete samples in batches and keep the input metadata.

        Args:
            data: Prepared rasters keyed by model input name.
            model: Model returning logits shaped `(batch, class)`.
            device: Model device, or "auto" to use CUDA when available.
            dtype: Autocast precision. "float32" disables autocast.
            batch_size: Number of complete temporal samples per model call.
            staging_folder: Unused because classification has no merge store.
        """
        rasters = {name: data.rasters[name] for name in model.pixel_inputs}
        samples = self.sample(rasters)
        if not samples:
            raise ValueError("no temporal sample to classify")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        autocast_dtype = resolve_torch_dtype(dtype)

        outputs = []
        for batch in batched(samples, batch_size):
            inputs = []
            for sample in compute(*batch):
                pixels, context = read_inputs(
                    sample, model.pixel_inputs, model.context_inputs
                )
                inputs.append({**pixels, **context})

            tensors = default_collate(inputs)
            model_inputs = {name: tensor.to(device) for name, tensor in tensors.items()}
            with torch.autocast(
                torch.device(device).type,
                dtype=autocast_dtype,
                enabled=autocast_dtype != torch.float32,
            ):
                logits = model(**model_inputs)

            if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
                raise TypeError("classification requires one floating tensor of logits")
            expected = (len(batch), len(self.class_map))
            if logits.shape != expected:
                raise ValueError(
                    f"expected logits shaped {expected}, got {tuple(logits.shape)}"
                )
            outputs.append(logits.float().cpu())

        prediction = self.postprocess(torch.cat(outputs), samples)
        return replace(data, prediction=prediction)

    def postprocess(
        self, logits: torch.Tensor, samples: list[NamedRasters]
    ) -> gpd.GeoDataFrame:
        """Attach each predicted class to its full grid footprint and dates.

        Args:
            logits: CPU class scores shaped `(sample, class)`.
            samples: The corresponding model inputs in prediction order.
        """
        if not logits.isfinite().all():
            raise ValueError(
                "classification requires finite logits. Check the input pixels."
            )

        confidence, class_ids = logits.softmax(dim=1).max(dim=1)
        # Temporal sampling keeps the prepared input grid across dates.
        grid = get_shared_grid(samples[0])
        footprint = grid.extent.geom
        rows = []
        for sample, class_id, probability in zip(
            samples, class_ids.tolist(), confidence.tolist(), strict=True
        ):
            row = {
                "geometry": footprint,
                "class_id": class_id,
                "class_name": self.class_map[class_id],
                "confidence": probability,
            }

            spans = []
            for raster in sample.values():
                span = raster.gs.timespan
                if span is not None:
                    spans.append(span)
            if spans:
                row[START_DATETIME] = min(start for start, _ in spans)
                row[END_DATETIME] = max(end for _, end in spans)
            rows.append(row)

        return gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)
