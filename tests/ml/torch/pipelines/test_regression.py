"""Regression estimates, model inputs and multi-sensor grouping."""

from typing import Annotated

import dask.config
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from torch import nn

from geosave.ml import (
    Composite,
    Rename,
)
from geosave.ml.torch import ModelBuilder, Module, RegressionPipeline
from tests.geodata.raster.scene import build_scene
from tests.ml.torch.pipelines.conftest import RUN, open_prepared


def test_regression_names_each_band_with_its_unit():
    estimates = xr.DataArray(np.ones((2, 1, 1), "float32"), dims=("band", "y", "x"))
    pipeline = RegressionPipeline(
        ModelBuilder().add("model", Located()).build(),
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
            ModelBuilder().add("model", Located()).build(),
            variables=["root_mass", "shoot_mass"],
            chip_size=64,
            units="kg",  # type: ignore[arg-type]
        )


def test_regression_requires_distinct_output_names_and_a_unit_for_each_if_given():
    with pytest.raises(ValueError, match="distinct name"):
        RegressionPipeline(
            ModelBuilder().add("model", Located()).build(),
            variables=["height", "height"],
            chip_size=64,
        )

    with pytest.raises(ValueError, match="one entry per variable"):
        RegressionPipeline(
            ModelBuilder().add("model", Located()).build(),
            variables=["height", "biomass"],
            chip_size=64,
            units=["m"],
        )


class Located(Module):
    """Use the chip's latitude as the estimate for each variable."""

    in_keys = ["image"]
    out_keys = ["estimates"]

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, image):
        latitude = image.centroid[:, 0].reshape(-1, 1, 1, 1)
        return (latitude * self.scale).expand(-1, 2, *image.tensor.shape[-2:]).clone()


def test_incomplete_window_is_rejected_before_preparing_the_model():
    scene = build_scene(times=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    pipeline = RegressionPipeline(
        ModelBuilder().add("model", Located()).build(),
        variables=["biomass", "height"],
        chip_size=10,
        temporal_size=3,
    )

    pipeline.model.train()
    with pytest.raises(ValueError, match="no complete temporal group"):
        pipeline(rasters=scene, device="cpu")
    assert pipeline.model.training


def test_regression_uses_the_chip_centroid():
    pipeline = RegressionPipeline(
        ModelBuilder().add("model", Located()).build(),
        variables=["a", "b"],
        chip_size=128,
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

    def forward(self, image, elevation):
        height = elevation.tensor.reshape(-1, 1, 1, 1)
        return (height * self.scale).expand(-1, 2, *image.tensor.shape[-2:]).clone()


def test_missing_declared_pixel_input_fails_before_prediction():
    model = ModelBuilder().add("model", Elevated()).build()
    pipeline = RegressionPipeline(model, variables=["a", "b"], chip_size=128)

    with pytest.raises(KeyError, match="'elevation'"):
        pipeline.predict(
            open_prepared(),
            **RUN,
        )


def test_staged_regression_preserves_estimates_and_units(tmp_path):
    model = ModelBuilder().add("model", Located()).build()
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
    model = ModelBuilder().add("model", Located()).build()
    pipeline = RegressionPipeline(model, variables=["a", "b"], chip_size=128)

    expected = pipeline.predict(prepared, **RUN)
    result = pipeline.predict(
        {**prepared, "quality": aux},
        **RUN,
    )

    xr.testing.assert_identical(result.estimates, expected.estimates)


class SensorDifference(Module):
    in_keys = ["optical", "radar"]
    out_keys = ["estimates"]

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, optical, radar):
        return self.gain * (optical.tensor[:, :1] - radar.tensor[:, :1])


def test_auxiliary_clouds_do_not_change_two_sensor_estimates():
    optical = build_scene(times=pd.to_datetime(["2025-02-04"]))
    radar = build_scene(times=pd.to_datetime(["2025-02-08"]))
    data = {
        "radar": radar,
        "optical": optical,
        "clouds": radar.red == 0,
    }
    pipeline = RegressionPipeline(
        ModelBuilder().add("model", SensorDifference()).build(),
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


def test_two_encoder_inputs_are_grouped_together_after_renaming():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-02-04"]))
    s1 = build_scene(times=pd.to_datetime(["2025-02-08", "2025-03-09"]))
    recipe = [
        Composite(freq="MS", method="mean", targets=["s2", "s1"]),
        Rename(mapping={"s2": "optical", "s1": "radar"}),
    ]
    pipeline = RegressionPipeline(
        ModelBuilder().add("model", SensorDifference()).build(),
        variables=["difference"],
        chip_size=8,
        temporal_freq="MS",
        preprocessing=recipe,
    )

    with pytest.raises(KeyError, match="Missing model raster inputs.*radar"):
        pipeline.predict(rasters={"optical": s2}, **RUN)

    result = pipeline(
        rasters={"s2": s2, "s1": s1},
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

    def forward(self, image):
        return image.tensor


def test_several_model_batches_share_each_aligned_chunk():
    reads = []

    def record(block, block_id=None):
        reads.append(block_id)
        return block

    image = build_scene(times=None).red
    blocks = image.chunk(y=4, x=4).data
    pixels = blocks.map_blocks(record, meta=np.empty((0, 0), dtype=image.dtype))
    # Two-pixel chips: four of them share each 4 x 4 chunk.
    rasters = {"image": image.copy(data=pixels).to_dataset(name="red")}
    model = ModelBuilder().add("model", Height()).build()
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
