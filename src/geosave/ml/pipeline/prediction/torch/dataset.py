"""Read named pixel and context tensors from whole samples or chips."""

from dask.base import compute
from torch import Tensor
from torch.utils.data import Dataset

from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.context.typing import ContextReader, ContextTensors
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.utils.tensor import as_tensors
from geosave.typing import NamedRasters

type PredictionSample = tuple[dict[str, Tensor], ContextTensors, int]


def read_inputs(
    sample: NamedRasters,
    pixel_inputs: tuple[str, ...],
    context_inputs: dict[str, ContextReader[NamedRasters]],
) -> tuple[dict[str, Tensor], ContextTensors]:
    """Read model inputs, deriving context from the input rasters alone."""
    rasters = {name: sample[name] for name in pixel_inputs}
    pixels = {
        name: raster.gs.to_tensor(dtype="float32") for name, raster in rasters.items()
    }
    context = as_tensors(read_context(rasters, context_inputs))
    return pixels, context


class ChipDataset(Dataset[PredictionSample]):
    """Read prediction chips as `(pixels, context, index)`.

    Args:
        chipper: The prepared rasters and their chip locations.
        pixel_inputs: Names of the rasters supplied to the model.
        context_inputs: Readers for additional inputs such as date and location.

    Examples:
        >>> dataset = ChipDataset(chipper, model.pixel_inputs, model.context_inputs)
        >>> pixels, context, index = dataset[0]
        >>> pixels, context, indices = next(iter(DataLoader(dataset, batch_size=8)))
        >>> raw_outputs = model(**pixels, **context)
    """

    def __init__(
        self,
        chipper: RasterChipper[NamedRasters],
        pixel_inputs: tuple[str, ...],
        context_inputs: dict[str, ContextReader[NamedRasters]],
    ) -> None:
        self.chipper = chipper
        self.pixel_inputs = pixel_inputs
        self.context_inputs = context_inputs

    def __len__(self) -> int:
        return len(self.chipper)

    def __getitem__(self, index: int) -> PredictionSample:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[PredictionSample]:
        """Compute a batch together so overlapping chips share raster reads."""
        chips = compute(*[self.chipper[index] for index in indices])

        samples = []
        for index, chip in zip(indices, chips, strict=True):
            pixels, context = read_inputs(chip, self.pixel_inputs, self.context_inputs)
            samples.append((pixels, context, index))
        return samples
