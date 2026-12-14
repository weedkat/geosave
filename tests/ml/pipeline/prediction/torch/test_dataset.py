"""A chipper's chips become model input by chip index, a DataLoader batch in one computation."""

import dask.array as da
import dask.config
import numpy as np
import torch
from torch.utils.data import DataLoader

from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.ml.pipeline.prediction.torch.dataset import ChipDataset
from geosave.typing import NamedRasters
from tests.geodata.raster.sampling.conftest import build_scene


def test_an_item_is_its_chip_read_alone_with_its_index():
    image = build_scene(times=None).gs.to_array()
    chipper = RasterChipper[NamedRasters]({"image": image}, size=4, overlap=1)
    dataset = ChipDataset(
        chipper, ("image",), context_inputs={"centroid": read_centroid}
    )

    pixels, context, chip_index = dataset[5]

    chip = chipper[5]
    expected_pixels, expected_context = chip["image"].gs.to_tensor(
        context={"centroid": read_centroid}
    )
    assert chip_index == 5
    torch.testing.assert_close(pixels["image"], expected_pixels)
    torch.testing.assert_close(context["centroid"], expected_context["centroid"])


def test_a_batch_is_loaded_in_one_computation_reading_each_chunk_once():
    reads = []

    def record(block, block_id=None):
        reads.append(block_id)
        return block

    image = build_scene(times=None).red
    blocks = da.zeros(image.shape, chunks=(4, 4), dtype=image.dtype)
    pixels = blocks.map_blocks(record, meta=np.empty((0, 0), dtype=image.dtype))
    # Two-pixel chips: four of them share each 4 x 4 chunk.
    chipper = RasterChipper[NamedRasters](
        {"image": image.copy(data=pixels)}, size=2, mode="constant"
    )
    dataset = ChipDataset(chipper, ("image",), {})
    loader = DataLoader(dataset, batch_size=len(chipper))

    with dask.config.set(scheduler="synchronous"):
        batch_pixels, _, chip_indexes = next(iter(loader))

    assert batch_pixels["image"].shape == (25, 2, 2)
    assert chip_indexes.tolist() == list(range(25))
    assert sorted(reads) == sorted(set(reads))
    assert len(reads) == 9
