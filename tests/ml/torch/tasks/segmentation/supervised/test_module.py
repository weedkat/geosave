"""The segmentation module trains on shuffled chips and evaluates merged tiles as its pipeline does."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import segmentation_models_pytorch as smp
import torch
import xarray as xr
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox

import geosave as gs
import geosave.ml.torch.tasks.segmentation.supervised as supervised
from geosave.ml import AutoPipeline, MaskAndScale, SelectBands, Stack
from geosave.ml.torch import Model, Module
from geosave.ml.torch.pipelines.segmentation import SegmentationPipeline
from tests.conftest import build_dataset


def write_tiles(folder) -> str:
    """Write tiles of different sizes and a table naming them beside it; return the table's path."""
    rows = []
    for index, (size, split) in enumerate(
        [(48, "train"), (40, "train"), (36, "val"), (44, "test")]
    ):
        grid = GeoBox.from_bbox(
            (0, 0, size * 10, size * 10), crs="EPSG:32633", resolution=10
        )
        rng = np.random.default_rng(index)
        bands = {}
        for band in ("B04", "B08"):
            bands[band] = (
                ("y", "x"),
                rng.integers(0, 3000, (size, size), dtype="uint16"),
            )
        codes = (bands["B08"][1] > 1500).astype("uint8")

        image = build_dataset(bands, grid)
        for variable in image.data_vars.values():
            variable.attrs.update(
                scale_factor=np.float32(0.0001), add_offset=np.float32(0)
            )
        image.gs.to_cog(folder / f"image{index}.tif")
        build_dataset({"code": (("y", "x"), codes)}, grid).gs.to_cog(
            folder / f"target{index}.tif",
        )
        # Paths relative to the table, as a dataset's index lists them.
        rows.append(
            {
                "image": f"image{index}.tif",
                "target": f"target{index}.tif",
                "split": split,
            }
        )

    table = folder / "tiles.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    return str(table)


CHAIN_ARGS = {
    "model": {
        "class_path": "geosave.create_torch_model",
        "init_args": {
            "task": "segmentation",
            "encoder": "small_cnn",
            "decoder": "unet",
            "in_channels": 2,
            "input_size": 32,
            "num_classes": 2,
        },
    }
}


def build_cli(
    tmp_path,
    *,
    model_args=CHAIN_ARGS,
    data_args=None,
) -> LightningCLI:
    return LightningCLI(
        supervised.SemSegModule,
        supervised.SemSegDataModule,
        run=False,
        save_config_callback=None,
        seed_everything_default=0,
        auto_configure_optimizers=False,
        args={
            "model": {
                "num_classes": 2,
                "nodata": 255,
                "optimizer": {
                    "class_path": "torch.optim.SGD",
                    "init_args": {"lr": 0.1},
                },
                **model_args,
            },
            "data": {
                "table": write_tiles(tmp_path),
                "ingestor": {
                    "image": {
                        "class_path": "geosave.geodata.products.Sentinel2L2A",
                        "init_args": {"bands": ["B04", "B08"]},
                    }
                },
                "preprocessing_outputs": {"stacked": "image"},
                "preprocessing": [
                    {
                        "class_path": "SelectBands",
                        "init_args": {"bands": ["B04", "B08"], "targets": ["image"]},
                    },
                    {"class_path": "MaskAndScale", "init_args": {"targets": ["image"]}},
                    {
                        "class_path": "Stack",
                        "init_args": {
                            "output": "stacked",
                            "inputs": ["image"],
                            "dtype": "float32",
                        },
                    },
                ],
                "raster_columns": ["image"],
                "target_column": "target",
                "split_column": "split",
                "remap": {0: 0, 1: 1},
                "nodata": 255,
                "class_map": {0: "low", 1: "high"},
                "chip_size": 32,
                "chip_overlap": 8,
                "merge_window": "hann",
                "temporal_freq": "MS",
                "batch_size": 2,
                "num_workers": 0,
                "augmentations": [
                    {
                        "class_path": "kornia.augmentation.RandomHorizontalFlip",
                        "init_args": {"p": 0.5},
                    }
                ],
                **(data_args or {}),
            },
            "trainer": {
                "max_epochs": 1,
                "num_sanity_val_steps": 1,
                "logger": False,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "default_root_dir": str(tmp_path),
            },
        },
    )


def test_a_trained_model_releases_with_its_stages_and_predicts_as_in_training(
    tmp_path,
):
    cli = build_cli(tmp_path)

    cli.trainer.fit(cli.model, cli.datamodule)

    metrics = cli.trainer.callback_metrics
    assert torch.isfinite(metrics["train_loss_step"])
    assert torch.isfinite(metrics["train_loss_epoch"])
    assert torch.isfinite(metrics["val_loss"])
    assert torch.isfinite(metrics["val_iou_macro"])

    # Release also runs on machines without the training table.
    checkpoint_callback = cli.trainer.checkpoint_callback
    assert isinstance(checkpoint_callback, ModelCheckpoint)
    checkpoint = checkpoint_callback.best_model_path
    (tmp_path / "tiles.csv").rename(tmp_path / "archived-tiles.csv")
    module = supervised.SemSegModule.load_from_checkpoint(
        checkpoint, weights_only=False
    )
    data = supervised.SemSegDataModule.load_from_checkpoint(
        checkpoint, weights_only=False
    )

    release = tmp_path / "release"
    AutoPipeline.from_training(module, data).save_pretrained(release)
    assert {path.name for path in release.iterdir()} == {
        "config.json",
        "model.safetensors",
        "README.md",
    }
    config = json.loads((release / "config.json").read_text())
    assert config["class_path"] == "geosave.ml.torch.SegmentationPipeline"
    args = config["init_args"]
    assert args["preprocessor"]["init_args"]["outputs"] == {"stacked": "image"}
    assert args["model"]["class_path"] == "geosave.ml.torch.Model"
    assert isinstance(module.model, Model)
    assert list(args["model"]["init_args"]["modules"]) == list(
        module.model.config["modules"]
    )
    assert args["model"]["init_args"]["selected_out_keys"] == ["logits"]

    released = AutoPipeline.from_pretrained(release, local_files_only=True)
    assert isinstance(released, SegmentationPipeline)

    rasters = {"image": gs.open_raster(tmp_path / "image2.tif")}
    trained = AutoPipeline.from_training(cli.model, cli.datamodule)
    assert isinstance(trained, SegmentationPipeline)
    assert trained.ingestor is not None
    ingested = trained.ingestor(rasters=rasters)
    prepared = trained.preprocessor(ingested.rasters)
    expected = trained.predict(
        prepared,
        device="cpu",
    )
    xr.testing.assert_identical(
        released(rasters=rasters, device="cpu").logits, expected.logits
    )
    assert isinstance(released.model, Model)
    torch.testing.assert_close(
        released.model.state_dict(), cli.model.model.state_dict()
    )
    assert released.temporal_freq == "MS"
    assert released.chip_size == 32
    assert released.chip_overlap == 8
    assert released.merge_window == "hann"
    assert released.ingestor is not None
    image = released.ingestor.products["image"]
    assert isinstance(image, gs.products.Sentinel2L2A)
    assert image.bands == ["B04", "B08"]
    assert isinstance(released.preprocessor.steps[1], MaskAndScale)


def test_testing_scores_merged_logits(tmp_path):
    cli = build_cli(tmp_path)

    (results,) = cli.trainer.test(cli.model, cli.datamodule)

    assert 0.0 <= results["test_iou_macro"] <= 1.0


def build_pixel_module(classes=2):
    model = Model.from_config(
        {
            "modules": {
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"feature_channels": 1, "out_channels": classes},
                }
            },
        }
    )
    return supervised.SemSegModule(model, num_classes=2, nodata=255)


def test_remapping_every_class_to_nodata_stops_training_before_an_update(tmp_path):
    cli = build_cli(
        tmp_path,
        model_args={**CHAIN_ARGS, "optimizer": {"class_path": "torch.optim.AdamW"}},
        data_args={"remap": {0: 255, 1: 255}},
    )
    before = deepcopy(cli.model.model.state_dict())

    with pytest.raises(ValueError, match="Training batch has no labelled pixels"):
        cli.trainer.fit(cli.model, cli.datamodule)

    assert cli.trainer.global_step == 0
    torch.testing.assert_close(cli.model.model.state_dict(), before, rtol=0, atol=0)


def test_the_actual_logit_shape_must_match_the_segmentation_task():
    module = build_pixel_module(classes=3)
    with pytest.raises(ValueError, match="logits.*2.*3"):
        module(feature_map=torch.ones(1, 1, 4, 4))


def test_distributed_evaluation_cannot_score_incomplete_local_sources():
    module = build_pixel_module()
    module.trainer = SimpleNamespace(world_size=2)  # type: ignore[assignment]
    with pytest.raises(ValueError, match="one process"):
        module.on_test_epoch_start()


def test_a_custom_model_needs_named_inputs_before_training():
    with pytest.raises(TypeError, match="Model"):
        supervised.SemSegModule(torch.nn.Identity(), num_classes=2, nodata=255)  # type: ignore[arg-type]


def test_optimizer_and_scheduler_receive_their_runtime_arguments(tmp_path):
    cli = build_cli(
        tmp_path,
        model_args={
            **CHAIN_ARGS,
            "param_groups": [{"params": "module.encoder.*", "lr": 0.01}],
            "lr_scheduler": {
                "class_path": "torch.optim.lr_scheduler.StepLR",
                "init_args": {"step_size": 1, "gamma": 0.5},
            },
        },
    )
    plan = cli.model.configure_optimizers()
    optimizer = plan["optimizer"]
    scheduler = plan["lr_scheduler"]
    assert scheduler.optimizer is optimizer
    assert scheduler.get_last_lr() == [0.1, 0.01]
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == [0.05, 0.005]


def test_a_third_party_model_trains_and_releases_with_explicit_names(tmp_path):
    network = smp.Unet(
        encoder_name="resnet18", encoder_weights=None, in_channels=2, classes=2
    )
    segmenter = Module.wrap(network, in_keys=["optical"], out_keys=["logits"])
    model = Model({"net": segmenter})
    module = supervised.SemSegModule(model, num_classes=2, nodata=255)

    data = supervised.SemSegDataModule(
        write_tiles(tmp_path),
        raster_columns=["image"],
        target_column="target",
        split_column="split",
        remap={0: 0, 1: 1},
        nodata=255,
        class_map={0: "low", 1: "high"},
        ingestor={"image": gs.products.Sentinel2L2A(bands=["B04", "B08"])},
        preprocessing_outputs={"image": "optical"},
        preprocessing=[
            SelectBands(["B04", "B08"], targets=["image"]),
            MaskAndScale(targets=["image"]),
            Stack(output="image", inputs=["image"], dtype="float32"),
        ],
        chip_size=32,
        chip_overlap=8,
        merge_window="hann",
        batch_size=2,
        num_workers=0,
        augmentations=[],
    )
    trainer = Trainer(
        max_epochs=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        default_root_dir=tmp_path,
    )

    trainer.fit(module, data)

    assert torch.isfinite(trainer.callback_metrics["train_loss_epoch"])
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert torch.isfinite(trainer.callback_metrics["val_iou_macro"])

    checkpoint = tmp_path / "segmenter.ckpt"
    trainer.save_checkpoint(checkpoint, weights_only=True)
    restored = supervised.SemSegModule.load_from_checkpoint(
        checkpoint,
        model=Model.from_config(model.config),
        weights_only=False,
    )
    torch.testing.assert_close(restored.model.state_dict(), module.model.state_dict())

    rasters = {"image": gs.open_raster(tmp_path / "image2.tif")}
    pipeline = AutoPipeline.from_training(restored, data)
    release = tmp_path / "release"
    pipeline.save_pretrained(release)
    loaded = AutoPipeline.from_pretrained(release, local_files_only=True)
    assert isinstance(loaded, SegmentationPipeline)
    assert isinstance(loaded.model, Model)
    assert isinstance(loaded.model["net"], Module)
    assert loaded.preprocessor.outputs == {"image": "optical"}
    assert list(loaded.raster_sources) == ["image"]
    assert loaded.ingestor is not None
    assert loaded.ingestor.products["image"].bands == ["B04", "B08"]
    xr.testing.assert_identical(
        loaded(rasters=rasters, device="cpu").class_ids,
        pipeline(rasters=rasters, device="cpu").class_ids,
    )


def test_prediction_mask_stays_out_of_training_and_survives_release(tmp_path):
    from geosave.ml import ClassMask

    table = write_tiles(tmp_path)
    data = supervised.SemSegDataModule(
        table,
        raster_columns=["image"],
        class_map={0: "low", 1: "high"},
        nodata=255,
        chip_size=32,
        batch_size=2,
        preprocessing=[
            ClassMask(source="image", band="B04", values=[0], output="invalid"),
            MaskAndScale(targets=["image"]),
            Stack(inputs=["image"], output="stacked", dtype="float32"),
        ],
        preprocessing_outputs={"stacked": "image", "invalid": "clouds"},
        mask="clouds",
    )
    model = gs.create_torch_model(
        "segmentation", encoder="small_cnn", in_channels=2, input_size=32, num_classes=2
    )
    module = supervised.SemSegModule(model, num_classes=2, nodata=255)
    data.trainer = SimpleNamespace(lightning_module=module)  # type: ignore[assignment]
    data.setup("fit")
    assert set(data.train_dataset[0][0]) == {"image"}
    assert set(data.val_dataset[0][0]) == {"image"}

    release = tmp_path / "release"
    data.create_pipeline(model).save_pretrained(release)
    pipeline = SegmentationPipeline.from_pretrained(release)
    scene = gs.open_raster(tmp_path / "image0.tif")
    scene["B04"] = xr.zeros_like(scene.B04)
    result = pipeline(rasters=scene, device="cpu")
    assert result.logits.isnull().all().compute().item()
    assert (result.class_ids == 255).all().compute().item()
