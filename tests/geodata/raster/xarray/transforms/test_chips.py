"""Cut model inputs and reassemble dense predictions on their source grids."""

from itertools import batched

import dask.array as da
import dask.config
import numpy as np
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox

import geosave as gs
from tests.geodata.conftest import _refuse
from tests.geodata.raster.scene import GRID, build_scene


def test_indexed_chips_keep_named_inputs_lazy_on_the_same_padded_grid():
    scene = build_scene(times=None)
    inputs = {"image": scene, "label": scene.red}

    with dask.config.set(scheduler=_refuse):
        chipper = gs.RasterChipper(inputs, size=4, mode="constant", constant_value=-1)
        chip = chipper[8]

    assert len(chipper) == 9
    assert chip["image"].gs.geobox == chip["label"].gs.geobox
    assert chip["image"].gs.geobox[:2, :2] == GRID[8:, 8:]
    assert chip["image"].red.chunks is not None
    expected = np.pad(scene.red.values[8:, 8:], (0, 2), constant_values=-1)
    np.testing.assert_array_equal(chip["image"].red, expected)
    np.testing.assert_array_equal(chip["label"], expected)


@pytest.mark.parametrize("staged", [False, True])
def test_prediction_batches_restore_each_source_grid_without_overlap(tmp_path, staged):
    scenes = [
        build_scene(GRID[:6, :6], times=None).chunk(y=3, x=3),
        build_scene(GRID[6:, :8], times=None),
    ]
    chipper = gs.RasterChipper(scenes, size=4)
    store = tmp_path / "predictions" if staged else None
    merger = gs.RasterMerger(chipper, window="hann", store=store)

    outputs = []
    for batch in batched(chipper.iter_loaded(), 3):
        indices, chips = zip(*batch, strict=True)
        assert all(chip.red.chunks is None for chip in chips)
        predictions = np.stack([chip.to_array().values for chip in chips])
        outputs.extend(merger.merge_batch(indices, predictions))

    merger.check_complete()
    for output, scene in zip(outputs, scenes, strict=True):
        assert output.gs.geobox == scene.gs.geobox
        assert isinstance(output.data, da.Array) is staged
        np.testing.assert_array_equal(output, scene.to_array())


@pytest.mark.parametrize("staged", [False, True])
def test_overlapping_predictions_blend_in_any_order(tmp_path, staged):
    image = build_scene(GRID[:4, :6], times=None).red
    chipper = gs.RasterChipper(image, size=4, overlap=0.5)
    store = tmp_path / "predictions" if staged else None
    merger = gs.RasterMerger(chipper, window="hann", store=store)

    assert merger.add(1, np.full((1, 4, 4), 4, dtype="float32")) is None
    source_index = merger.add(0, np.full((1, 4, 4), 2, dtype="float32"))
    assert source_index == 0
    estimates = merger.merge(source_index)
    merger.check_complete()

    assert isinstance(estimates, da.Array) is staged
    assert estimates.shape == (1, 4, 6)
    # Each overlapping pixel is closer to the centre of a different chip.
    left, right = np.asarray(estimates)[0, 1, 2:4]
    assert 2 <= left < 3 < right <= 4
    assert left + right == pytest.approx(6)


def test_merged_predictions_keep_the_dimension_names_of_their_source():
    # ODC would name a geographic grid `latitude`, `longitude`.
    grid = GeoBox.from_bbox((10, 40, 18, 48), "EPSG:4326", shape=(8, 8))
    values = np.arange(64, dtype="float32").reshape(1, 8, 8)
    image = gs.wrap_raster(values, grid, always_yx=True)
    chipper = gs.RasterChipper({"image": image}, size=4)
    merger = gs.RasterMerger(chipper)

    merged = []
    for index in range(len(chipper)):
        merged.extend(merger.merge_batch([index], chipper[index]["image"].values[None]))

    xr.testing.assert_equal(merged[0], image)
