"""Regression estimates, model inputs and multi-sensor grouping."""

from typing import Annotated

import dask.config
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from torch import nn

from geosave.geodata.raster.context.spatial import read_centroid
from geosave.ml import (
    Composite,
    RasterPreprocessor,
    Stack,
)
from geosave.ml.torch import Model, Module, RegressionPipeline
from tests.geodata.raster.sampling.conftest import build_scene
from tests.ml.torch.pipelines.conftest import RUN, open_prepared


def test_regression_names_each_band_with_its_unit():
    estimates = xr.DataArray(np.ones((2, 1, 1), "float32"), dims=("band", "y", "x"))
    pipeline = RegressionPipeline(
        Model({"model": Located()}),
        variables=["biomass", "height"],
        chip_size=64,
        units=["t/ha", "m"],
    )

    quantities = pipeline.postprocess(estimates=estimates).estimates

    assert list(quantities.data_vars) == ["biomass", "height"]
    assert quantities.biomass.attrs["units"] == "t/ha"
    assert quantities.height.attrs["units"] == "m"


def test_regression_rejects_a_unit_string_that_would_split_across_variables():
    with pytest.raises(TypeError, match="units must be a list"):
        RegressionPipeline(
            Model({"model": Located()}),
            variables=["root_mass", "shoot_mass"],
            chip_size=64,
            units="kg",  # type: ignore[arg-type]
        )


def test_regression_requires_distinct_output_names_and_a_unit_for_each_if_given():
    with pytest.raises(ValueError, match="distinct name"):
        RegressionPipeline(
            Model({"model": Located()}), variables=["height", "height"], chip_size=64
        )

    with pytest.raises(ValueError, match="one entry per variable"):
        RegressionPipeline(
            Model({"model": Located()}),
            variables=["height", "biomass"],
            chip_size=64,
            units=["m"],
        )


class Located(Module):
    """Use the chip's latitude as the estimate for each variable."""

    in_keys = ["image", "centroid"]
    out_keys = ["estimates"]
    context = {
        "centroid": read_centroid,
    }

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        centroid = tensordict[self.in_keys[1]]
        latitude = centroid[:, 0].reshape(-1, 1, 1, 1)
        tensordict[self.out_keys[0]] = (
            (latitude * self.scale).expand(-1, 2, *image.shape[-2:]).clone()
        )
        return tensordict


def test_regression_uses_the_chip_centroid():
    pipeline = RegressionPipeline(
        Model({"model": Located()}), variables=["a", "b"], chip_size=128
    )

    quantities = pipeline.predict(
        open_prepared(),
        **RUN,
    ).estimates

    latitude = float(quantities.a.mean())
    assert 19 < latitude < 21


type Elevation[A] = Annotated[A, "elevation (batch)"]


class Elevated(Module):
    """Use the chip's elevation as the estimate for each variable."""

    in_keys = ["image", "elevation"]
    out_keys = ["estimates"]

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        elevation = tensordict[self.in_keys[1]]
        height = elevation.reshape(-1, 1, 1, 1)
        tensordict[self.out_keys[0]] = (
            (height * self.scale).expand(-1, 2, *image.shape[-2:]).clone()
        )
        return tensordict


def test_missing_declared_pixel_input_fails_before_prediction():
    model = Model({"model": Elevated()})
    pipeline = RegressionPipeline(model, variables=["a", "b"], chip_size=128)

    recipe = RasterPreprocessor([], outputs=["image", "elevation"])
    with pytest.raises(KeyError, match="'elevation'"):
        pipeline.predict(
            recipe(open_prepared()),
            **RUN,
        )


def test_staged_regression_preserves_estimates_and_units(tmp_path):
    model = Model({"model": Located()})
    pipeline = RegressionPipeline(
        model,
        variables=["latitude", "copy"],
        chip_size=64,
        chip_overlap=16,
        units=["degrees", "degrees"],
    )
    data = open_prepared()

    expected = pipeline.predict(data, **RUN).estimates
    staged = pipeline.predict(data, staging_folder=tmp_path, **RUN).estimates

    xr.testing.assert_identical(staged.compute(), expected)
    assert (tmp_path / "estimates" / "0.zarr").is_dir()


def test_auxiliary_rasters_do_not_choose_the_model_grid_or_date():
    prepared = open_prepared()
    aux = (
        prepared["image"]
        .isel(x=slice(0, 2), y=slice(0, 2))
        .assign_coords(time=np.datetime64("2011-06-13"))
    )
    model = Model({"model": Located()})
    pipeline = RegressionPipeline(model, variables=["a", "b"], chip_size=128)

    expected = pipeline.predict(prepared, **RUN)
    result = pipeline.predict(
        RasterPreprocessor([], outputs=["image"])({**prepared, "quality": aux}),
        **RUN,
    )

    xr.testing.assert_identical(result.estimates, expected.estimates)


class SensorDifference(Module):
    in_keys = ["optical", "radar"]
    out_keys = ["estimates"]

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1))

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        optical = tensordict[self.in_keys[0]]
        radar = tensordict[self.in_keys[1]]
        tensordict[self.out_keys[0]] = self.gain * (optical[:, :1] - radar[:, :1])
        return tensordict


def test_auxiliary_clouds_do_not_change_two_sensor_estimates():
    optical = build_scene(times=pd.to_datetime(["2025-02-04"]))
    radar = build_scene(times=pd.to_datetime(["2025-02-08"]))
    data = RasterPreprocessor([], outputs=["optical", "radar"])(
        {
            "radar": radar.gs.to_array(),
            "optical": optical.gs.to_array(),
            "clouds": radar.red == 0,
        }
    )
    pipeline = RegressionPipeline(
        Model({"model": SensorDifference()}),
        variables=["difference"],
        chip_size=10,
        temporal_freq="MS",
    )

    prediction = pipeline.predict(
        data,
        **RUN,
    ).estimates

    assert isinstance(prediction, xr.Dataset)
    np.testing.assert_array_equal(prediction.start_datetime, optical.time)
    np.testing.assert_array_equal(prediction.end_datetime, radar.time)
    np.testing.assert_allclose(prediction.difference, 0)


def test_two_encoder_inputs_are_grouped_together_after_separate_stacks():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-02-04"]))
    s1 = build_scene(times=pd.to_datetime(["2025-02-08", "2025-03-09"]))
    recipe = RasterPreprocessor(
        [
            Composite("MS", "mean", targets=["s2", "s1"]),
            Stack(output="optical", inputs=["s2"]),
            Stack(output="radar", inputs=["s1"]),
        ],
        outputs=["optical", "radar"],
    )
    pipeline = RegressionPipeline(
        Model({"model": SensorDifference()}),
        variables=["difference"],
        chip_size=8,
        temporal_freq="MS",
    )

    result = pipeline.predict(
        recipe({"s2": s2, "s1": s1}),
        **RUN,
    ).estimates

    assert isinstance(result, xr.Dataset)
    assert result.time.dt.month.values.tolist() == [2]
    np.testing.assert_allclose(
        result.difference.isel(time=0), s2.red.isel(time=1) - s1.red.isel(time=0)
    )


class Height(Module):
    in_keys = ["image"]
    out_keys = ["estimates"]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        tensordict["estimates"] = tensordict["image"]
        return tensordict


def test_several_model_batches_share_each_aligned_chunk():
    reads = []

    def record(block, block_id=None):
        reads.append(block_id)
        return block

    image = build_scene(times=None).red
    blocks = image.chunk(y=4, x=4).data
    pixels = blocks.map_blocks(record, meta=np.empty((0, 0), dtype=image.dtype))
    # Two-pixel chips: four of them share each 4 x 4 chunk.
    rasters = {"image": image.copy(data=pixels).expand_dims(band=["red"])}
    model = Model({"model": Height()})
    pipeline = RegressionPipeline(
        model, variables=["height"], chip_size=2, chip_padding="constant"
    )
    with dask.config.set(scheduler="synchronous"):
        output = pipeline.predict(
            rasters,
            device="cpu",
            batch_size=2,
        )

    np.testing.assert_array_equal(output.estimates.height.values, image.values)
    assert sorted(reads) == sorted(set(reads))
    assert len(reads) == 9
