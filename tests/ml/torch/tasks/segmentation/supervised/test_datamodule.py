from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_zeros
from torch.utils.data import Dataset

import geosave.ml.torch.tasks.segmentation.supervised as supervised

FLIP = [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}]


# A 1 m grid that places every test sample.
TRANSFORM = torch.tensor(
    [1.0, 0.0, 500_000.0, 0.0, -1.0, 9_000_000.0], dtype=torch.float64
)
CRS = torch.tensor(32749)


class Chips(Dataset[supervised.Sample]):
    """A dataset returning the segmentation `Sample` contract."""

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int) -> supervised.Sample:
        return {"image": torch.full((2, 8, 8), float(index))}, torch.full(
            (8, 8), index % 2
        )


class Tiles(Dataset[supervised.Tile]):
    """A dataset returning the segmentation `Tile` contract: tiles of different sizes."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> supervised.Tile:
        grid = GeoBox.from_bbox(
            (0, 0, 80 + 40 * index, 80), crs="EPSG:32633", resolution=10
        )
        red = xr_zeros(grid, dtype="float32")
        image = xr.Dataset({"red": red, "nir": red + 1})
        labels = (xr_zeros(grid, dtype="int64") + 1).rename("class_id")

        return xr.DataTree.from_dict({"image": image}), labels


def build_data(**changes: object) -> supervised.DataModule:
    """Return a DataModule with every argument stated, as the YAML config states it."""
    arguments = {
        "train": Chips(),
        "val": Tiles(),
        "test": None,
        "layers": ["image"],
        "augmentations": [],
        "cutmix": 0.0,
        "ignore_index": 255,
        "batch_size": 8,
        "eval_batch_size": 1,
        "num_workers": 0,
    }
    arguments.update(changes)
    return supervised.DataModule(**arguments)


def _batch(times: int = 0) -> supervised.Sample:
    shape = (2, times, 2, 8, 8) if times else (2, 2, 8, 8)
    image = torch.arange(float(np.prod(shape))).reshape(shape)
    inputs = {
        "image": image,
        "transform": TRANSFORM.expand(2, 6),
        "crs": CRS.expand(2),
        "centroid": torch.tensor([[51.0, 11.0], [51.0, 11.0]]),
    }

    return inputs, torch.arange(2 * 8 * 8).reshape(2, 8, 8) % 3


def _training(data: supervised.DataModule, training: bool) -> supervised.DataModule:
    data.trainer = SimpleNamespace(training=training)  # type: ignore[assignment]
    return data


def test_augmentations_move_image_and_target_together_while_training(
    tmp_path: Path,
) -> None:
    data = _training(build_data(augmentations=FLIP), True)
    original = _batch()

    inputs, target = data.on_after_batch_transfer(_batch(), 0)

    original_inputs, original_target = original
    torch.testing.assert_close(inputs["image"], original_inputs["image"].flip(-1))
    assert torch.equal(target, original_target.flip(-1))
    assert target.dtype == torch.int64


def test_cutmix_pastes_the_same_box_into_pixels_and_labels(tmp_path: Path) -> None:
    data = _training(build_data(cutmix=1.0), True)
    original = _batch(times=3)

    inputs, target = data.on_after_batch_transfer(_batch(times=3), 0)

    # Every pixel value is unique, so the box is wherever pixels changed.
    original_inputs, original_target = original
    changed = inputs["image"] != original_inputs["image"]
    box = changed.flatten(1, 2).all(dim=1)
    assert box.any()
    expected = torch.where(box, original_target.roll(1, 0), original_target)
    assert torch.equal(target, expected)


def test_augmentations_do_not_run_outside_training(tmp_path: Path) -> None:
    data = _training(build_data(augmentations=FLIP), False)
    original = _batch()

    inputs, target = data.on_after_batch_transfer(_batch(), 0)

    torch.testing.assert_close(inputs["image"], original[0]["image"])
    assert torch.equal(target, original[1])


def test_a_time_axis_survives_augmentation(tmp_path: Path) -> None:
    data = _training(build_data(augmentations=FLIP), True)
    image = _batch(times=3)[0]["image"]

    inputs, _ = data.on_after_batch_transfer(_batch(times=3), 0)

    torch.testing.assert_close(inputs["image"], image.flip(-1))


def test_a_pixel_an_augmentation_invents_is_ignored(tmp_path: Path) -> None:
    shift = [
        {
            "name": "RandomAffine",
            "init_args": {"degrees": 0.0, "translate": [0.5, 0.5], "p": 1.0},
        }
    ]
    data = _training(build_data(augmentations=shift, ignore_index=9), True)
    inputs, _ = _batch()

    _, moved = data.on_after_batch_transfer(
        (inputs, torch.zeros(2, 8, 8, dtype=torch.int64)), 0
    )

    assert set(moved.unique().tolist()) == {0, 9}


def test_every_input_shares_the_geometry_and_the_grid_passes_through(
    tmp_path: Path,
) -> None:
    crop = [{"name": "CenterCrop", "init_args": {"size": (4, 4)}}]
    data = _training(build_data(augmentations=crop, layers=["image", "dem"]), True)
    inputs, target = _batch(times=2)
    inputs["dem"] = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)

    result_inputs, result_target = data.on_after_batch_transfer((inputs, target), 0)

    for name in ("image", "dem"):
        torch.testing.assert_close(result_inputs[name], inputs[name][..., 2:6, 2:6])
    torch.testing.assert_close(result_target, target[..., 2:6, 2:6])
    for name in ("transform", "crs", "centroid"):
        assert result_inputs[name] is inputs[name]


def test_lightning_cli_builds_each_split_dataset(tmp_path: Path) -> None:
    from geosave.ml.torch.cli import GeosaveCLI

    chips = {"class_path": f"{__name__}.Chips"}
    tiles = {"class_path": f"{__name__}.Tiles"}
    cli = GeosaveCLI(
        supervised.Module,
        supervised.DataModule,
        run=False,
        save_config_callback=None,
        seed_everything_default=False,
        auto_configure_optimizers=False,
        args={
            "model": {
                "model_chain": {"model": {"class_path": "torch.nn.Identity"}},
                "ignore_index": 255,
                "criterion": {
                    "class_path": "torch.nn.CrossEntropyLoss",
                    "init_args": {"ignore_index": 255},
                },
                "optimizer": {
                    "class_path": "torch.optim.AdamW",
                    "init_args": {"lr": 0.001},
                },
                "param_groups": None,
                "lr_scheduler": None,
                "lr_scheduler_config": None,
                "metrics": ["iou_macro"],
                "chip_size": 8,
                "overlap": 0,
                "mode": "reflect",
                "window": "boxcar",
                "chip_batch_size": 4,
                "context": None,
            },
            "data": {
                "train": chips,
                "val": tiles,
                "test": None,
                "layers": ["image"],
                "augmentations": [],
                "cutmix": 0.0,
                "ignore_index": 255,
                "batch_size": 8,
                "eval_batch_size": 1,
                "num_workers": 0,
            },
            "trainer": {"logger": False, "default_root_dir": str(tmp_path)},
        },
    )

    assert isinstance(cli.datamodule.train_dataset, Chips)
    assert cli.datamodule.test_dataset is None


def test_validation_batches_tiles_of_any_size_as_xarray_lists(tmp_path: Path) -> None:
    data = build_data(batch_size=4, eval_batch_size=2)

    tiles, labels = next(iter(data.val_dataloader()))

    assert data.train_dataloader().batch_size == 4
    assert [tile["image"].to_dataset().sizes["x"] for tile in tiles] == [8, 12]
    assert all(isinstance(label, xr.DataArray) for label in labels)
