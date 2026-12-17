"""Regression targets retain variable order and physical values on the input grid."""

import dask.config
import numpy as np
import torch

from geosave.geodata.raster.context.spatial import read_transform
from geosave.ml import RasterPreprocessor
from geosave.ml.torch.tasks.regression.supervised import RegressionDataset
from tests.conftest import build_dataset
from tests.geodata.conftest import _refuse


def test_target_decodes_packed_values_in_requested_variable_order(tmp_path, grid):
    low = np.arange(16, dtype="uint16").reshape(4, 4)
    high = low + 10
    low[0, 0] = 65535
    stored = build_dataset(
        {"low": (("y", "x"), low), "high": (("y", "x"), high)},
        grid,
        nodata=65535,
    )
    for band in stored.data_vars.values():
        band.attrs.update(scale_factor=np.float32(0.5), add_offset=np.float32(-1))
    path = tmp_path / "temperature.tif"
    stored.gs.to_cog(path)

    with dask.config.set(scheduler=_refuse):
        chips = RegressionDataset(
            [{"image": str(path)}],
            [str(path)],
            preprocessor=RasterPreprocessor(),
            variables=["high", "low"],
            chip_size=4,
            context_readers={},
        )
        target = chips.targets[0]

    assert list(target.data_vars) == ["high", "low"]
    assert target.gs.geobox == grid
    np.testing.assert_allclose(target.high.values[0], [4, 4.5, 5, 5.5])
    np.testing.assert_allclose(target.low.values[0], [np.nan, -0.5, 0, 0.5])


def test_single_variable_chips_keep_the_band_axis_and_match_the_source(tmp_path, grid):
    values = np.arange(16, dtype="float32").reshape(4, 4)
    image = build_dataset({"red": (("y", "x"), values)}, grid)
    height = values * 0.5
    height[-1, -1] = np.nan
    target = build_dataset({"height": (("y", "x"), height)}, grid)
    image.gs.to_cog(tmp_path / "image.tif")
    target.gs.to_cog(tmp_path / "height.tif")

    with dask.config.set(scheduler=_refuse):
        chips = RegressionDataset(
            [{"image": str(tmp_path / "image.tif")}],
            [str(tmp_path / "height.tif")],
            preprocessor=RasterPreprocessor([]),
            variables=["height"],
            chip_size=2,
            context_readers={"transform": read_transform},
        )

    pixels, context, index = chips[3]
    source_target = chips.targets[0].gs.to_tensor()

    assert index == 3
    assert source_target.shape == (1, 4, 4)
    assert source_target.dtype == torch.float32
    np.testing.assert_array_equal(pixels["image"][0], values[2:, 2:])
    np.testing.assert_array_equal(context["transform"], grid[2:, 2:].transform[:6])
    np.testing.assert_array_equal(source_target, height[None])
