"""Score continuous estimates on the original grid after merging overlapping chips."""

import math

import numpy as np
import pytest
from lightning import Trainer
from odc.geo.geobox import GeoBox
from tensordict import TensorDictBase
from tensordict.nn import dispatch

from geosave.ml.torch import Model, Module
from geosave.ml.torch.tasks.regression.supervised import (
    RegressionDataModule,
    RegressionModule,
)
from tests.conftest import build_dataset


class ChipHeight(Module):
    """Predict the top-left value across each chip."""

    in_keys = ["image"]
    out_keys = ["estimates"]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        tensordict[self.out_keys[0]] = image[:, :, :1, :1].expand_as(image)
        return tensordict


def test_validation_and_test_score_each_finite_target_once_after_merging(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 30, 20), crs="EPSG:32633", resolution=10)
    image = np.array([[1, 5, 9], [1, 5, 9]], dtype="float32")
    target = np.array([[0, 1, 4], [2, 3, np.nan]], dtype="float32")
    for name, pixels in [("image", image), ("height", target)]:
        raster = build_dataset({name: (("y", "x"), pixels)}, grid)
        raster.gs.to_cog(tmp_path / f"{name}.tif")

    table = tmp_path / "tiles.csv"
    table.write_text(
        "image,target,split\nimage.tif,height.tif,val\nimage.tif,height.tif,test\n"
    )
    data = RegressionDataModule(
        str(table),
        raster_columns=["image"],
        variables=["height"],
        chip_size=2,
        chip_overlap=1,
        batch_size=1,
    )
    model = Model({"model": ChipHeight()})
    module = RegressionModule(model, variables=["height"])
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    (val,) = trainer.validate(module, datamodule=data, verbose=False)
    (test,) = trainer.test(module, datamodule=data, verbose=False)

    # Each merged row is [1, 3, 5]. The five residuals are 1, 2, 1, -1, 0.
    assert val["val_loss"] == pytest.approx(7 / 5)
    for split, scores in [("val", val), ("test", test)]:
        assert scores[f"{split}_mae"] == pytest.approx(1)
        assert scores[f"{split}_rmse"] == pytest.approx(math.sqrt(7 / 5))
        assert scores[f"{split}_r2"] == pytest.approx(1 - 7 / 10)
