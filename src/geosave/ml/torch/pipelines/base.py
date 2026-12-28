"""Release a task pipeline with one GeoSave model."""

from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import Any, Self

import torch
import xarray as xr
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model, save_model
from tensordict import TensorDict
from torch.nn.functional import pad
from upath import UPath

from geosave.geodata.raster.torch.transforms.chips import TensorChipper
from geosave.geodata.raster.torch.transforms.merge import TensorMerger
from geosave.geodata.raster.xarray.transforms.chips import (
    RasterChipper,
    chip_offsets,
    resolve_overlap,
)
from geosave.geodata.raster.xarray.transforms.merge import RasterMerger
from geosave.ml.pipeline.base import BasePipeline
from geosave.ml.pipeline.config import parse_pipeline_arguments
from geosave.ml.pipeline.typing import PipelineInput, PipelineOutput
from geosave.ml.torch.models.module import Module
from geosave.typing import MergeWindow, NamedRasters, Padding
from geosave.utils.timespan import Timespan


class TorchPipeline[Input: PipelineInput, Output: PipelineOutput](
    BasePipeline[Input, Output]
):
    """Release one GeoSave model together with the pipeline's inference settings.

    Expose the trained network as `self.model`. By default the constructor
    takes `model` and typed settings. For a model inside another pipeline,
    override `_from_init_args` to rebuild that pipeline from its recipe.
    Both layouts save one ordered configuration and one Safetensors file.
    """

    model: Module

    @property
    def init_args(self) -> dict[str, Any]:
        """Keep the model's resolved recipe directly in its pipeline."""
        settings = super().init_args
        if "model" in settings:
            settings["model"] = self.model.to_config()
        return settings

    @classmethod
    def _from_init_args(cls, arguments: dict[str, Any]) -> Self:
        settings = arguments.copy()
        model_config = settings.pop("model")
        settings = parse_pipeline_arguments(cls, settings, skip={"model"})
        model = Module.from_config(model_config)
        return cls(model=model, **settings)

    def _save_pretrained(self, save_directory: Path) -> None:
        super()._save_pretrained(save_directory)
        save_model(self.model, str(save_directory / "model.safetensors"))

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str | None,
        cache_dir: str | Path | None,
        force_download: bool,
        local_files_only: bool,
        token: str | bool | None,
        config: dict[str, Any] | None = None,
        **overrides: Any,
    ) -> Self:
        if config is None:
            raise FileNotFoundError(f"Missing config.json for {model_id}")

        pipeline = cls.from_config(
            config | {"init_args": config["init_args"] | overrides}
        )
        folder = Path(model_id)
        if folder.is_dir():
            weights = folder / "model.safetensors"
        else:
            weights = hf_hub_download(
                model_id,
                "model.safetensors",
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )

        load_model(pipeline.model, str(weights), strict=True)
        return pipeline


def predict_rasters(
    model: Module,
    rasters: Sequence[NamedRasters],
    *,
    chip_size: int,
    chip_overlap: int | float,
    chip_padding: Padding,
    chip_constant_value: int | float,
    merge_window: MergeWindow,
    raster_chip_size: int | None,
    device: str,
    dtype: str,
    batch_size: int,
    store: UPath | None,
) -> list[xr.DataArray]:
    """Run a dense model over large rasters and merge its outputs on their grid.

    `RasterChipper` reads each raster piece by piece. Within each piece,
    `TensorChipper` slides the model's window of `chip_size` pixels.

    Args:
        model: Model called with one keyword per named raster.
        rasters: Model inputs per temporal group, all on one grid.
        chip_size: Side length of the model's window in pixels.
        chip_overlap: Pixels or fraction of the side that neighbors share.
        chip_padding: How to fill pixels beyond the raster boundary.
        chip_constant_value: Fill for constant padding.
        merge_window: Weights for overlapping outputs.
        raster_chip_size: Side length of the pieces in pixels, extended to hold
            whole model chips. None uses the Dask chunk size, or 1024 for a
            raster in memory.
        device: Inference device or `"auto"` for automatic selection.
        dtype: Floating-point precision for inference.
        batch_size: Maximum number of model chips per call.
        store: Zarr location for the merged outputs. None keeps them in memory.

    Returns:
        One `(band, y, x)` raster per temporal group.
    """
    overlap = resolve_overlap(chip_size, chip_overlap)

    image = next(iter(rasters[0].values()))
    if raster_chip_size is None:
        band = image[image.gs.spatial_vars[0]]
        chunks = [band.chunksizes.get(dim, (1024,)) for dim in band.gs.spatial_dims]
        raster_chip_size = max(max(sizes) for sizes in chunks)

    # A piece that ends with a whole model chip and shares the chip overlap
    # keeps the model chips on one regular grid across the raster.
    side = min(raster_chip_size, max(image.gs.geobox.shape))
    piece_size = chip_offsets(side, chip_size, overlap)[-1] + chip_size
    raster_chipper = RasterChipper(
        rasters,
        size=piece_size,
        overlap=overlap,
        mode=chip_padding,
        constant_value=chip_constant_value,
    )
    raster_merger = RasterMerger(raster_chipper, window=merge_window, store=store)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target_device = torch.device(device)
    precision = resolve_torch_dtype(dtype)
    model.to(target_device).eval()

    tensor_mergers: dict[int, TensorMerger] = {}

    def iter_model_chips() -> Iterator[tuple[int, int, TensorDict]]:
        """Slide over every piece in turn, so one batch can span several."""
        for piece_index, piece in raster_chipper.iter_loaded():
            # Leave out model chips that would only see padding.
            location = raster_chipper.locations[piece_index]
            grid = location.source.geobox
            rows = min(piece_size, grid.height - location.top)
            cols = min(piece_size, grid.width - location.left)
            height = chip_offsets(rows, chip_size, overlap)[-1] + chip_size
            width = chip_offsets(cols, chip_size, overlap)[-1] + chip_size

            images = {}
            for name, scene in piece.items():
                y, x = scene.gs.spatial_dims
                scene = scene.isel({y: slice(height), x: slice(width)})
                images[name] = scene.to_dataarray("band").gs.to_tensor().float()

            tensor_chipper = TensorChipper(
                TensorDict(images), size=chip_size, overlap=overlap
            )
            tensor_mergers[piece_index] = TensorMerger(
                tensor_chipper, window=merge_window
            )
            for chip_index, chip in enumerate(tensor_chipper):
                yield piece_index, chip_index, chip

    merged = []
    for batch in batched(iter_model_chips(), batch_size):
        inputs = TensorDict.stack([chip for _, _, chip in batch]).to(target_device)

        with torch.autocast(
            target_device.type, dtype=precision, enabled=precision != torch.float32
        ):
            outputs = model(**inputs)

        for (piece_index, chip_index, _), output in zip(
            batch, outputs.float(), strict=True
        ):
            if not tensor_mergers[piece_index].add(chip_index, output):
                continue

            # RasterMerger drops the part outside the raster again.
            piece_output = tensor_mergers.pop(piece_index).merge()
            height, width = piece_output.shape[-2:]
            piece_output = pad(
                piece_output, (0, piece_size - width, 0, piece_size - height)
            )
            merged.extend(
                raster_merger.merge_batch(
                    [piece_index], piece_output[None].cpu().numpy()
                )
            )
    return merged


def group_timespan(group: NamedRasters) -> Timespan | None:
    """Span the earliest start and latest end across dated inputs in a group."""
    spans = []
    for raster in group.values():
        span = raster.gs.timespan
        if span is not None:
            spans.append(span)

    if not spans:
        return None

    return Timespan(min(span.start for span in spans), max(span.end for span in spans))


def resolve_torch_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    """Return the torch dtype given, or the one named.

    Raises:
        ValueError: A dtype name is unknown.
        TypeError: `dtype` is neither a torch dtype nor a name.
    """
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if not isinstance(dtype, str):
        raise TypeError(f"{dtype!r} is not a torch dtype or the name of one")

    target = getattr(torch, dtype, None)
    if not isinstance(target, torch.dtype):
        raise ValueError(f"Unknown torch dtype {dtype!r}")
    return target
