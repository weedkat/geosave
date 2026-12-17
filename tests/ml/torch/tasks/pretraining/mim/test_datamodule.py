"""The model sees masked pixels while its target retains the prepared values."""

from types import SimpleNamespace

import kornia.augmentation as K
import pytest
import torch
from tensordict import TensorDictBase
from tensordict.nn import dispatch

from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.ml.torch import Model, Module
from geosave.ml.torch.tasks.pretraining.mim import MIMDataModule


class TwoSensors(Module):
    in_keys = ["s1", "s2", "day_of_year"]
    out_keys = ["estimates"]
    context = {
        "day_of_year": read_day_of_year,
    }

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        s2 = tensordict[self.in_keys[1]]
        tensordict[self.out_keys[0]] = s2
        return tensordict


def test_masked_image_dataset_is_unavailable():
    data = MIMDataModule(
        "images.csv",
        raster_columns=["s1", "s2"],
        variables=["red", "nir"],
        reconstruct="s2",
        chip_size=10,
        patch_size=2,
        batch_size=2,
    )
    with pytest.raises(NotImplementedError, match="MIMDataset"):
        data.open_dataset(
            [{"s1": "s1.nc", "s2": "s2.nc"}], Model({"model": TwoSensors()})
        )


def test_mask_follows_augmentation_and_covers_all_dates_of_one_sensor():
    data = MIMDataModule(
        "images.csv",
        raster_columns=["s1", "s2"],
        variables=["red_1", "nir_1", "red_2", "nir_2"],
        reconstruct="s2",
        chip_size=8,
        patch_size=2,
        mask_ratio=0.5,
        batch_size=2,
        augmentations=[K.RandomHorizontalFlip(p=1.0)],
    )
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    optical = torch.arange(1, 513, dtype=torch.float32).reshape(2, 2, 2, 8, 8)
    radar = optical[:, 0]
    context = {"centroid": torch.tensor([[32.0, 1.0], [33.0, 2.0]])}
    batch = ({"s1": radar, "s2": optical}, context, torch.tensor([0, 1]))

    pixels, metadata, target, hidden = data.on_after_batch_transfer(batch, 0)

    torch.testing.assert_close(pixels["s1"], radar.flip(-1))
    torch.testing.assert_close(metadata["centroid"], context["centroid"])
    torch.testing.assert_close(target, optical.flip(-1).flatten(1, 2))
    assert pixels["s2"].shape == optical.shape
    assert torch.equal(hidden, hidden[:, :1].expand_as(target))
    patches = hidden[:, 0].reshape(2, 4, 2, 4, 2)
    selected = patches.all(dim=(2, 4))
    assert torch.equal(selected, patches.any(dim=(2, 4)))
    assert selected.sum(dim=(1, 2)).tolist() == [8, 8]
    assert not torch.equal(hidden, data.on_after_batch_transfer(batch, 0)[3])
    torch.testing.assert_close(
        pixels["s2"].flatten(1, 2), target.masked_fill(hidden, 0)
    )


def test_evaluation_masks_follow_chip_indices_across_batches():
    data = MIMDataModule(
        "images.csv",
        raster_columns=["image"],
        variables=["red"],
        chip_size=9,
        patch_size=2,
        mask_ratio=0.5,
        batch_size=2,
    )
    images = torch.ones(2, 1, 9, 9)
    batch = ({"image": images}, {}, torch.tensor([5, 8]))
    single = ({"image": images[1:]}, {}, torch.tensor([8]))

    _, _, _, together = data.on_after_batch_transfer(batch, 0)
    _, _, _, alone = data.on_after_batch_transfer(single, 0)

    assert together.shape == images.shape
    assert torch.equal(alone[0], together[1])
    assert not torch.equal(together[0], together[1])


@pytest.mark.parametrize("ratio", [0.01, 0.99])
def test_reconstruction_requires_hidden_and_visible_patches(ratio):
    data = MIMDataModule(
        "images.csv",
        raster_columns=["image"],
        variables=["red"],
        chip_size=4,
        patch_size=2,
        mask_ratio=ratio,
        batch_size=1,
    )
    batch = ({"image": torch.ones(1, 1, 4, 4)}, {}, torch.tensor([0]))

    with pytest.raises(ValueError, match="mask_ratio"):
        data.on_after_batch_transfer(batch, 0)


def test_reconstruction_requires_one_variable_per_prepared_channel():
    data = MIMDataModule(
        "images.csv",
        raster_columns=["image"],
        variables=["red"],
        chip_size=8,
        patch_size=2,
        batch_size=1,
    )
    batch = ({"image": torch.ones(1, 2, 8, 8)}, {}, torch.tensor([0]))
    with pytest.raises(ValueError, match="one variable per band and date"):
        data.on_after_batch_transfer(batch, 0)


def test_missing_pixels_need_preprocessing_before_masking():
    data = MIMDataModule(
        "images.csv",
        raster_columns=["image"],
        variables=["red"],
        chip_size=8,
        patch_size=2,
        batch_size=1,
    )
    image = torch.ones(1, 1, 8, 8)
    image[0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="Fill missing pixels"):
        data.on_after_batch_transfer(({"image": image}, {}, torch.tensor([0])), 0)
