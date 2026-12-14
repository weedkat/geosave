"""Temporal samples, chips, tensors and merged predictions fit together."""

import numpy as np
import pytest

import geosave as gs
from geosave.geodata.raster.context.temporal import read_time
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.merger import RasterMerger
from tests.geodata.raster.sampling.conftest import build_tree


def test_temporal_samples_chip_to_batches_and_merge_back_per_sample():
    torch = pytest.importorskip("torch")
    tree = build_tree()
    temporal_samples = list(gs.iter_samples([tree], "MS", size=2, keep="last"))
    chipper = RasterChipper(temporal_samples, size=4, overlap=0.25)
    context_inputs = {"time": read_time}

    chips = []
    for chip_index in range(len(chipper)):
        pixels, context = chipper[chip_index].gs.to_tensor(context=context_inputs)
        chips.append({**pixels, **context, "chip_index": chip_index})

    # Shuffled batches mix temporal samples. The chip index locates each prediction.
    loader = torch.utils.data.DataLoader(chips, batch_size=5, shuffle=True)
    merger = RasterMerger(chipper, window="hann")
    merged = {}

    for batch in loader:
        assert batch["image"].shape[1:] == (2, 2, 4, 4)
        assert batch["label"].shape[1:] == (1, 4, 4)
        assert batch["time"].shape[1:] == (2,)

        # Each chip predicts the per-band change between the sample's two dates.
        change = batch["image"][:, 1] - batch["image"][:, 0]
        for chip_index, chip_change in zip(
            batch["chip_index"].tolist(), change.numpy(), strict=True
        ):
            source_index = merger.add(chip_index, chip_change)
            if source_index is not None:
                merged[source_index] = merger.merge(source_index)

    assert sorted(merged) == list(range(len(temporal_samples)))
    for source_index, sample in enumerate(temporal_samples):
        image = sample["image"].to_dataset()
        after = image.isel(time=1).gs.to_numpy()
        before = image.isel(time=0).gs.to_numpy()
        expected = after - before
        np.testing.assert_allclose(merged[source_index], expected, rtol=1e-5)
