"""The segmentation module trains on shuffled chips and evaluates merged tiles as its predictor does."""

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
from geosave.geodata.io import write_cog
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.ml import CogPublisher, MaskAndScale, Pipeline, SelectBands, Stack
from geosave.ml.pipeline.typing import PipelineData
from geosave.ml.torch import ModelChain, ModuleSpec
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
        write_cog(image, folder / f"image{index}.tif")
        write_cog(
            build_dataset({"code": (("y", "x"), codes)}, grid),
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
        "encoder": "small_cnn",
        "decoder": "unet",
        "in_channels": 2,
        "input_size": 32,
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
                    "products": {
                        "image": {
                            "class_path": "geosave.geodata.products.Sentinel2L2A",
                            "init_args": {"bands": ["B04", "B08"]},
                        }
                    }
                },
                "preprocessing_steps": [
                    {
                        "class_path": "SelectBands",
                        "init_args": {"bands": ["B04", "B08"], "targets": ["image"]},
                    },
                    {"class_path": "MaskAndScale", "init_args": {"targets": ["image"]}},
                    {
                        "class_path": "Stack",
                        "init_args": {
                            "output": "image",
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
                "chipping": {"size": 32, "overlap": 8, "window": "hann"},
                "sampling": {},
                "batch_size": 2,
                "num_workers": 0,
                "augmentations": [
                    {"name": "RandomHorizontalFlip", "init_args": {"p": 0.5}}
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
    cli = build_cli(
        tmp_path,
        data_args={
            "publisher": {
                "class_path": "geosave.ml.CogPublisher",
                "init_args": {"id_template": "tile-{start:%Y%m%dT%H%M%S}"},
            },
        },
    )

    cli.trainer.fit(cli.model, cli.datamodule)

    metrics = cli.trainer.callback_metrics
    assert torch.isfinite(metrics["train_loss"])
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
    data.create_pipeline(module.model).save_pretrained(release)
    released = Pipeline.from_pretrained(release, local_files_only=True)

    rasters = {"image": gs.open_raster(tmp_path / "image2.tif")}
    trained = cli.datamodule.create_pipeline(cli.model.model)
    assert trained.ingestor is not None
    ingested = trained.ingestor(PipelineData(rasters))
    prepared = trained.preprocessor(ingested)
    expected = trained.predictor(
        prepared,
        trained.model,
        device="cpu",
        dtype="float32",
        batch_size=8,
        staging_folder=None,
    )
    xr.testing.assert_identical(
        released(PipelineData(rasters), device="cpu").prediction, expected.prediction
    )
    assert isinstance(released.model, ModelChain)
    torch.testing.assert_close(
        released.model.state_dict(), cli.model.model.state_dict()
    )
    assert released.ingestor is not None
    image = released.ingestor.products["image"]
    assert isinstance(image, gs.products.Sentinel2L2A)
    assert image.bands == ["B04", "B08"]
    assert isinstance(released.preprocessor.steps[1], MaskAndScale)
    assert isinstance(released.publisher, CogPublisher)
    assert released.publisher.id_template == "tile-{start:%Y%m%dT%H%M%S}"


def test_testing_scores_merged_logits(tmp_path):
    cli = build_cli(tmp_path)

    (results,) = cli.trainer.test(cli.model, cli.datamodule)

    assert 0.0 <= results["test_iou_macro"] <= 1.0


def build_pixel_module(classes=2):
    model = ModelChain.from_config(
        {
            "head": {
                "name": "segmentation",
                "init_args": {"feature_channels": 1, "num_classes": classes},
            }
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

    with pytest.raises(
        ValueError, match="Training batch for chips .*no labelled pixels"
    ):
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


def test_a_third_party_model_built_in_python_trains_and_evaluates(tmp_path):
    unet = smp.Unet("resnet18", encoder_weights=None, in_channels=2, classes=2)
    chain = ModelChain(model=ModuleSpec(unet, inputs=("image",), outputs=("logits",)))
    module = supervised.SemSegModule(chain, num_classes=2, nodata=255)
    data = supervised.SemSegDataModule(
        write_tiles(tmp_path),
        raster_columns=["image"],
        target_column="target",
        split_column="split",
        remap={0: 0, 1: 1},
        nodata=255,
        class_map={0: "low", 1: "high"},
        preprocessing_steps=[
            SelectBands(["B04", "B08"], targets=["image"]),
            MaskAndScale(targets=["image"]),
            Stack(output="image", inputs=["image"], dtype="float32"),
        ],
        chipping=Chipping(32, overlap=8, window="hann"),
        sampling=Sampling(),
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

    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert torch.isfinite(trainer.callback_metrics["val_iou_macro"])
