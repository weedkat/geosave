"""Device selection and model input collation for PyTorch pipelines."""

from collections.abc import Mapping, Sequence

import torch
from torch.utils.data import default_collate

from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.context.typing import ContextReader
from geosave.typing import NamedRasters


def resolve_device(device: str) -> torch.device:
    """Use the requested device, choosing CUDA if available for `auto`."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def collate_inputs(
    samples: Sequence[NamedRasters],
    context_readers: Mapping[str, ContextReader[NamedRasters]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Batch loaded model inputs and move each tensor to the prediction device."""
    inputs = []
    for sample in samples:
        pixels = {name: raster.gs.to_tensor() for name, raster in sample.items()}
        context = read_context(sample, context_readers)
        inputs.append({**pixels, **context})

    batch = default_collate(inputs)
    return {name: tensor.to(device) for name, tensor in batch.items()}
