"""Tiles read as prepared named rasters and their target, chipped together as the release chips them."""

import pickle

import dask.config
import numpy as np
import pytest
import torch
from odc.geo.geobox import GeoBox

from geosave.geodata.io import write_cog
from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.raster.transform.extent import Padding
from geosave.ml import MaskAndScale, Preprocessor, SelectBands, Stack
from geosave.ml.pipeline.prediction.torch.segmentation import SegmentationPredictor
from geosave.ml.torch.tasks.segmentation.supervised.dataset import (
    SemSegDataset,
    open_target,
)
from tests.conftest import build_dataset
from tests.geodata.conftest import _refuse

BANDS = ["B02", "B03", "B04", "B08"]
GRID = GeoBox.from_bbox((0, 0, 80, 80), crs="EPSG:32633", resolution=10)


def write_raster(path):
    raster = build_dataset(
        {band: (("y", "x"), np.full((8, 8), 2000, dtype="uint16")) for band in BANDS},
        GRID,
    )
    for variable in raster.data_vars.values():
        variable.attrs.update(scale_factor=np.float32(0.0001), add_offset=np.float32(0))
    write_cog(raster, path)
    return str(path)


def write_tile(folder, flags):
    raster_paths = {"image": write_raster(folder / "image.tif")}
    target = folder / "target.tif"
    write_cog(build_dataset({"flag": (("y", "x"), flags)}, GRID), target)
    return raster_paths, str(target)


def test_a_target_opens_as_class_ids_with_nodata(tmp_path):
    flags = np.eye(8, dtype="uint8") * 10
    flags[0, 0] = 30
    _, target_path = write_tile(tmp_path, flags)

    target = open_target(target_path, {0: 0, 10: 1, 30: 255}, 255)

    expected = np.eye(8, dtype="int64")
    expected[0, 0] = 255
    assert target.dtype == np.int64
    np.testing.assert_array_equal(target.values, expected)


def test_a_target_of_class_ids_opens_unchanged_without_remap(tmp_path):
    flags = np.eye(8, dtype="uint8")
    flags[0, 0] = 255
    _, target_path = write_tile(tmp_path, flags)

    target = open_target(target_path, None, 255)

    assert target.dtype == np.int64
    np.testing.assert_array_equal(target.values, flags)


def test_raw_class_ids_are_read_lazily_and_passed_to_the_loss(tmp_path):
    flags = np.full((8, 8), 255, dtype="uint8")
    flags[-1, -1] = 2
    paths, target_path = write_tile(tmp_path, flags)
    predictor = SegmentationPredictor({0: "low", 1: "high"}, Chipping(4), nodata=255)

    with dask.config.set(scheduler=_refuse):
        chips = SemSegDataset(
            [paths],
            [target_path],
            preprocessor=Preprocessor([]),
            remap=None,
            predictor=predictor,
            pixel_inputs=("image",),
            context_inputs={},
        )

    assert torch.all(chips[0][2] == 255)
    target = chips[3][2]
    assert target[-1, -1] == 2
    with pytest.raises(IndexError, match="out of bounds"):
        torch.nn.CrossEntropyLoss(ignore_index=255)(
            torch.zeros(1, 2, 4, 4), target.unsqueeze(0)
        )


def test_a_target_must_be_one_integer_spatial_band(tmp_path):
    image = write_raster(tmp_path / "bands.tif")
    with pytest.raises(ValueError, match="bands.tif.*one band"):
        open_target(image, None, 255)

    _, fractional = write_tile(tmp_path, np.full((8, 8), 0.9, dtype="float32"))
    with pytest.raises(ValueError, match="target.tif.*integer"):
        open_target(fractional, None, 255)

    dated = build_dataset(
        {"flags": (("time", "y", "x"), np.ones((2, 8, 8), dtype="uint8"))},
        GRID,
        time=np.array(["2025-01-01", "2025-02-01"], dtype="datetime64[s]"),
    )
    dated.gs.to_netcdf(tmp_path / "targets.nc")
    with pytest.raises(ValueError, match="targets.nc.*spatial"):
        open_target(str(tmp_path / "targets.nc"), None, 255)


def build_series_chips(folder, sampling):
    dates = np.array(["2025-01-01T10:00", "2025-02-01T10:00"], dtype="datetime64[s]")
    values = np.arange(2 * 8 * 8, dtype="uint16").reshape(2, 8, 8)
    image = build_dataset({"red": (("time", "y", "x"), values)}, GRID, time=dates)
    image.gs.to_netcdf(folder / "image.nc")

    target = build_dataset(
        {"flag": (("y", "x"), np.eye(8, dtype="uint8"))},
        GRID,
        time=np.datetime64("2025-02-01", "s"),
    )
    write_cog(target, folder / "target.tif")

    predictor = SegmentationPredictor(
        {0: "low", 1: "high"}, Chipping(4), sampling, nodata=255
    )
    with dask.config.set(scheduler=_refuse):
        return SemSegDataset(
            [{"image": str(folder / "image.nc")}],
            [str(folder / "target.tif")],
            preprocessor=Preprocessor([]),
            remap=None,
            predictor=predictor,
            pixel_inputs=("image",),
            context_inputs={"day_of_year": read_day_of_year},
        )


def test_one_row_can_pair_several_frames_with_one_target_and_yield_many_chips(tmp_path):
    chips = build_series_chips(tmp_path, Sampling("MS", size=2))

    assert len(chips) == 4
    pixels, context, target, _ = chips[0]
    assert pixels["image"].shape == (2, 1, 4, 4)
    assert pixels["image"][:, 0, 0, 0].tolist() == [0, 64]
    assert context["day_of_year"].tolist() == [1, 32]
    torch.testing.assert_close(target, torch.eye(4, dtype=torch.int64))


@pytest.mark.parametrize(("size", "count"), [(1, 2), (3, 0)])
def test_a_row_must_yield_exactly_one_temporal_sample(tmp_path, size, count):
    with pytest.raises(
        ValueError, match=rf"one temporal sample.*target.tif.*got {count}"
    ):
        build_series_chips(tmp_path, Sampling("MS", size=size))


def test_a_model_input_cannot_be_overwritten_by_the_target(tmp_path):
    paths, target = write_tile(tmp_path, np.eye(8, dtype="uint8"))
    predictor = SegmentationPredictor({0: "low", 1: "high"}, Chipping(4), nodata=255)

    with pytest.raises(ValueError, match="target.*reserved"):
        SemSegDataset(
            [{"target": paths["image"]}],
            [target],
            preprocessor=Preprocessor([]),
            remap=None,
            predictor=predictor,
            pixel_inputs=("target",),
            context_inputs={},
        )


def test_without_steps_a_chip_holds_the_raw_numbers_as_float32(tmp_path):
    flags = np.eye(8, dtype="uint8")
    raster_paths, target_path = write_tile(tmp_path, flags)
    predictor = SegmentationPredictor({0: "low", 1: "high"}, Chipping(4), nodata=255)

    chips = SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessor=Preprocessor([]),
        remap=None,
        predictor=predictor,
        pixel_inputs=("image",),
        context_inputs={},
    )
    pixels, _, target, _ = chips[0]

    assert pixels["image"].dtype == torch.float32
    assert pixels["image"].shape == (len(BANDS), 4, 4)
    assert torch.all(pixels["image"] == 2000)
    assert target.dtype == torch.int64


def build_chips(
    tmp_path, flags, chip_size, context_inputs=None, mode: Padding = "reflect"
):
    raster_paths, target_path = write_tile(tmp_path, flags)
    predictor = SegmentationPredictor(
        {0: "low", 1: "high"},
        Chipping(chip_size, mode=mode),
        Sampling(),
        nodata=255,
    )

    return SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessor=Preprocessor(
            [
                SelectBands(BANDS, targets=["image"]),
                MaskAndScale(targets=["image"]),
                Stack(output="image", inputs=["image"]),
            ]
        ),
        remap={0: 0, 1: 1},
        predictor=predictor,
        pixel_inputs=("image",),
        context_inputs=context_inputs or {},
    )


def test_a_chip_holds_the_pixels_context_and_target_under_it(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2

    chips = build_chips(tmp_path, flags, 4, {"centroid": read_centroid})
    pixels, context, target, chip_index = chips[3]

    assert len(chips) == 4
    assert chip_index == 3
    assert set(pixels) == {"image"}
    assert pixels["image"].shape == (4, 4, 4)
    torch.testing.assert_close(pixels["image"], torch.full((4, 4, 4), 0.2))
    assert set(context) == {"centroid"}
    assert context["centroid"].shape == (2,)
    np.testing.assert_array_equal(target.numpy(), flags[4:8, 4:8])


def test_a_target_is_padded_as_its_pixels(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2

    chips = build_chips(tmp_path, flags, 6)
    _, _, target, _ = chips[3]

    padded = np.pad(flags, ((0, 4), (0, 4)), mode="reflect")
    np.testing.assert_array_equal(target.numpy(), padded[6:12, 6:12])


def test_a_batch_reads_as_its_chips_do_one_by_one(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    chips = build_chips(tmp_path, flags, 4, {"centroid": read_centroid})

    batch = chips.__getitems__([2, 0])

    for (pixels, context, target, chip_index), expected_index in zip(batch, [2, 0]):
        expected = chips[expected_index]
        assert chip_index == expected_index
        torch.testing.assert_close(pixels["image"], expected[0]["image"])
        torch.testing.assert_close(context["centroid"], expected[1]["centroid"])
        torch.testing.assert_close(target, expected[2])


def test_a_dataset_pickles_into_dataloader_workers(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    chips = build_chips(tmp_path, flags, 4)

    unpickled = pickle.loads(pickle.dumps(chips))

    torch.testing.assert_close(unpickled[3][2], chips[3][2])


def test_constant_padding_is_refused_for_targets(tmp_path):
    flags = np.zeros((8, 8), dtype="uint8")

    with pytest.raises(ValueError, match="constant padding"):
        build_chips(tmp_path, flags, 4, mode="constant")


def test_each_sensor_is_its_own_pixel_input(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    s2 = write_raster(tmp_path / "s2.tif")
    s1 = write_raster(tmp_path / "s1.tif")
    target = tmp_path / "target.tif"
    write_cog(build_dataset({"flag": (("y", "x"), flags)}, GRID), target)
    predictor = SegmentationPredictor(
        {0: "low", 1: "high"}, Chipping(4), Sampling(), nodata=255
    )

    chips = SemSegDataset(
        [{"s2": s2, "s1": s1}],
        [str(target)],
        preprocessor=Preprocessor(
            [
                SelectBands(BANDS, targets=["s2", "s1"]),
                MaskAndScale(targets=["s2", "s1"]),
                Stack(output="s2", inputs=["s2"]),
                Stack(output="s1", inputs=["s1"]),
            ]
        ),
        remap={0: 0, 1: 1},
        predictor=predictor,
        pixel_inputs=("s2", "s1"),
        context_inputs={"centroid": read_centroid},
    )
    pixels, context, target_chip, _ = chips[3]

    assert list(pixels) == ["s2", "s1"]
    assert pixels["s1"].shape == (4, 4, 4)
    assert context["centroid"].shape == (2,)
    np.testing.assert_array_equal(target_chip.numpy(), flags[4:8, 4:8])
