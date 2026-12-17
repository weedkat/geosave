"""Temporal groups, chips, tensors and merged predictions fit together."""

from itertools import batched
from random import Random

import numpy as np
import pytest

import geosave as gs
from geosave.geodata.raster.context.temporal import read_time
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.merger import RasterMerger
from tests.geodata.raster.sampling.conftest import build_pair


def test_temporal_groups_chip_to_batches_and_merge_back_per_group():
    torch = pytest.importorskip("torch")
    pair = build_pair()
    temporal_groups = list(gs.iter_temporal([pair], "MS", size=2, keep="last"))
    chipper = RasterChipper(temporal_groups, size=4, overlap=0.25)

    chips = []
    for chip_index in range(len(chipper)):
        chip = chipper[chip_index]
        image = chip["image"].gs.to_tensor()
        time = read_time(chip["image"])
        label = chip["label"].gs.to_tensor()
        chips.append(
            {"image": image, "label": label, "time": time, "chip_index": chip_index}
        )

    # Shuffled batches mix temporal groups. The chip index locates each prediction.
    Random(0).shuffle(chips)
    merger = RasterMerger(chipper, window="hann")
    merged = {}

    for samples in batched(chips, 5):
        batch = torch.utils.data.default_collate(list(samples))
        assert batch["image"].shape[1:] == (2, 2, 4, 4)
        assert batch["label"].shape[1:] == (1, 4, 4)
        assert batch["time"].shape[1:] == (2,)

        # Each chip predicts the per-band change between the group's two dates.
        change = batch["image"][:, 1] - batch["image"][:, 0]
        for chip_index, chip_change in zip(
            batch["chip_index"].tolist(), change.numpy(), strict=True
        ):
            source_index = merger.add(chip_index, chip_change)
            if source_index is not None:
                merged[source_index] = merger.merge(source_index)

    assert sorted(merged) == list(range(len(temporal_groups)))
    for source_index, group in enumerate(temporal_groups):
        image = group["image"]
        after = image.isel(time=1).gs.to_numpy()
        before = image.isel(time=0).gs.to_numpy()
        expected = after - before
        result = merged[source_index]
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, expected, rtol=1e-5)
