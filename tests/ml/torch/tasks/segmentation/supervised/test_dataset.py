"""Tiles read as prepared named rasters and their target, chipped together as the release chips them."""

import pickle

import dask.config
import numpy as np
import pytest
import torch
from odc.geo.geobox import GeoBox

from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.geodata.raster.transform.extent import Padding
from geosave.ml import MaskAndScale, RasterPreprocessor, SelectBands, Stack
from geosave.ml.torch.tasks.segmentation.supervised.dataset import (
    RandomSemSegDataset,
    SemSegDataset,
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
    raster.gs.to_cog(path)
    return str(path)


def write_tile(folder, flags):
    raster_paths = {"image": write_raster(folder / "image.tif")}
    target = folder / "target.tif"
    build_dataset({"flag": (("y", "x"), flags)}, GRID).gs.to_cog(target)
    return raster_paths, str(target)


def build_target_dataset(paths, target_path, remap=None):
    return SemSegDataset(
        [paths],
        [target_path],
        preprocessor=RasterPreprocessor(),
        remap=remap,
        chip_size=4,
        context_readers={},
    )


def test_a_target_opens_as_class_ids_with_nodata(tmp_path):
    flags = np.eye(8, dtype="uint8") * 10
    flags[0, 0] = 30
    paths, target_path = write_tile(tmp_path, flags)

    target = (
        build_target_dataset(paths, target_path, {0: 0, 10: 1, 30: 255})
        .targets[0]
        .gs.to_tensor()
    )

    expected = np.eye(8, dtype="int64")
    expected[0, 0] = 255
    assert target.dtype == torch.int64
    np.testing.assert_array_equal(target, expected)


def test_a_target_of_class_ids_opens_unchanged_without_remap(tmp_path):
    flags = np.eye(8, dtype="uint8")
    flags[0, 0] = 255
    paths, target_path = write_tile(tmp_path, flags)

    target = build_target_dataset(paths, target_path).targets[0].gs.to_tensor()

    assert target.dtype == torch.int64
    np.testing.assert_array_equal(target, flags)


def test_raw_class_ids_are_read_lazily_and_passed_to_the_loss(tmp_path):
    flags = np.full((8, 8), 255, dtype="uint8")
    flags[-1, -1] = 2
    paths, target_path = write_tile(tmp_path, flags)
    with dask.config.set(scheduler=_refuse):
        chips = build_target_dataset(paths, target_path)

    target = chips.targets[0].gs.to_tensor()[-4:, -4:]
    assert target[-1, -1] == 2
    with pytest.raises(IndexError, match="out of bounds"):
        torch.nn.CrossEntropyLoss(ignore_index=255)(
            torch.zeros(1, 2, 4, 4), target.unsqueeze(0)
        )


def test_a_target_must_be_one_integer_spatial_band(tmp_path):
    image = write_raster(tmp_path / "bands.tif")
    with pytest.raises(ValueError, match="bands.tif.*one band"):
        build_target_dataset({"image": image}, image)

    paths, fractional = write_tile(tmp_path, np.full((8, 8), 0.9, dtype="float32"))
    with pytest.raises(ValueError, match="target.tif.*integer"):
        build_target_dataset(paths, fractional)

    dated = build_dataset(
        {"flags": (("time", "y", "x"), np.ones((2, 8, 8), dtype="uint8"))},
        GRID,
        time=np.array(["2025-01-01", "2025-02-01"], dtype="datetime64[s]"),
    )
    dated.gs.to_netcdf(tmp_path / "targets.nc")
    with pytest.raises(ValueError, match="targets.nc.*spatial"):
        build_target_dataset(paths, str(tmp_path / "targets.nc"))


def build_series_chips(folder):
    dates = np.array(["2025-01-01T10:00", "2025-02-01T10:00"], dtype="datetime64[s]")
    values = np.arange(2 * 8 * 8, dtype="uint16").reshape(2, 8, 8)
    image = build_dataset({"red": (("time", "y", "x"), values)}, GRID, time=dates)
    image.gs.to_netcdf(folder / "image.nc")

    target = build_dataset(
        {"flag": (("y", "x"), np.eye(8, dtype="uint8"))},
        GRID,
        time=np.datetime64("2025-02-01", "s"),
    )
    target.gs.to_cog(folder / "target.tif")

    with dask.config.set(scheduler=_refuse):
        return SemSegDataset(
            [{"image": str(folder / "image.nc")}],
            [str(folder / "target.tif")],
            preprocessor=RasterPreprocessor([]),
            remap=None,
            chip_size=4,
            context_readers={"day_of_year": read_day_of_year},
        )


def test_one_row_can_pair_several_frames_with_one_target_and_yield_many_chips(tmp_path):
    chips = build_series_chips(tmp_path)

    assert len(chips) == 4
    pixels, context, _ = chips[0]
    assert pixels["image"].shape == (2, 1, 4, 4)
    assert pixels["image"][:, 0, 0, 0].tolist() == [0, 64]
    assert context["day_of_year"].tolist() == [1, 32]
    torch.testing.assert_close(
        chips.targets[0].gs.to_tensor(), torch.eye(8, dtype=torch.int64)
    )


def test_random_training_crop_pairs_pixels_and_labels_by_row(tmp_path):
    rows = []
    targets = []
    for i in range(2):
        folder = tmp_path / str(i)
        folder.mkdir()
        flags = np.arange(64, dtype="uint8").reshape(8, 8) + 64 * i
        paths, target = write_tile(folder, flags)
        rows.append({"image": target})
        targets.append(target)

    with dask.config.set(scheduler=_refuse):
        dataset = RandomSemSegDataset(
            rows,
            targets,
            preprocessor=RasterPreprocessor(),
            chip_size=4,
            context_readers={"centroid": read_centroid},
        )

    assert len(dataset) == len(rows)
    for index in [1, 0]:
        pixels, context, labels = dataset[index]
        assert labels.shape == (4, 4)
        assert labels.min() >= 64 * index
        assert context["centroid"].shape == (2,)
        torch.testing.assert_close(pixels["image"][0].long(), labels)


def test_a_model_input_cannot_be_overwritten_by_the_target(tmp_path):
    paths, target = write_tile(tmp_path, np.eye(8, dtype="uint8"))
    chips = build_target_dataset({"target": paths["image"]}, target)
    pixels, _, _ = chips[0]
    labels = chips.targets[0].gs.to_tensor()

    assert torch.all(pixels["target"] == 2000)
    torch.testing.assert_close(labels, torch.eye(8, dtype=torch.int64))


def test_without_steps_a_chip_holds_the_stored_dtype(tmp_path):
    flags = np.eye(8, dtype="uint8")
    raster_paths, target_path = write_tile(tmp_path, flags)

    chips = SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessor=RasterPreprocessor([]),
        remap=None,
        chip_size=4,
        context_readers={},
    )
    pixels, _, _ = chips[0]
    target = chips.targets[0].gs.to_tensor()

    assert pixels["image"].dtype == torch.uint16
    assert pixels["image"].shape == (len(BANDS), 4, 4)
    assert torch.all(pixels["image"] == 2000)
    assert target.dtype == torch.int64


def build_chips(
    tmp_path, flags, chip_size, context_readers=None, mode: Padding = "reflect"
):
    raster_paths, target_path = write_tile(tmp_path, flags)

    return SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessor=RasterPreprocessor(
            [
                SelectBands(BANDS, targets=["image"]),
                MaskAndScale(targets=["image"]),
                Stack(output="image", inputs=["image"], dtype="float32"),
            ]
        ),
        remap={0: 0, 1: 1},
        chip_size=chip_size,
        chip_padding=mode,
        context_readers=context_readers or {},
    )


def test_evaluation_chip_returns_pixels_context_and_index(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2

    chips = build_chips(tmp_path, flags, 4, {"centroid": read_centroid})
    pixels, context, chip_index = chips[3]

    assert len(chips) == 4
    assert chip_index == 3
    assert set(pixels) == {"image"}
    assert pixels["image"].shape == (4, 4, 4)
    torch.testing.assert_close(pixels["image"], torch.full((4, 4, 4), 0.2))
    assert set(context) == {"centroid"}
    assert context["centroid"].shape == (2,)
    np.testing.assert_array_equal(chips.targets[0].values, flags)


def test_evaluation_pads_only_the_inputs(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    chips = build_chips(tmp_path, flags, 6)
    pixels, _, _ = chips[3]
    assert pixels["image"].shape[-2:] == (6, 6)
    np.testing.assert_array_equal(chips.targets[0].values, flags)


def test_a_batch_reads_as_its_chips_do_one_by_one(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    chips = build_chips(tmp_path, flags, 4, {"centroid": read_centroid})

    batch = chips.__getitems__([2, 0])

    for (pixels, context, chip_index), expected_index in zip(batch, [2, 0]):
        expected = chips[expected_index]
        assert chip_index == expected_index
        torch.testing.assert_close(pixels["image"], expected[0]["image"])
        torch.testing.assert_close(context["centroid"], expected[1]["centroid"])


def test_a_dataset_pickles_into_dataloader_workers(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    chips = build_chips(tmp_path, flags, 4)

    unpickled = pickle.loads(pickle.dumps(chips))

    torch.testing.assert_close(unpickled[3][0]["image"], chips[3][0]["image"])


def test_random_crop_must_fit_the_row(tmp_path):
    paths, target = write_tile(tmp_path, np.zeros((8, 8), dtype="uint8"))
    with pytest.raises(ValueError, match="must fit"):
        RandomSemSegDataset(
            [paths],
            [target],
            preprocessor=RasterPreprocessor(),
            context_readers={},
            chip_size=9,
        )


def test_each_sensor_is_its_own_pixel_input(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    s2 = write_raster(tmp_path / "s2.tif")
    s1 = write_raster(tmp_path / "s1.tif")
    target = tmp_path / "target.tif"
    build_dataset({"flag": (("y", "x"), flags)}, GRID).gs.to_cog(target)

    chips = SemSegDataset(
        [{"s2": s2, "s1": s1}],
        [str(target)],
        preprocessor=RasterPreprocessor(
            [
                SelectBands(BANDS, targets=["s2", "s1"]),
                MaskAndScale(targets=["s2", "s1"]),
                Stack(output="s2", inputs=["s2"]),
                Stack(output="s1", inputs=["s1"]),
            ]
        ),
        remap={0: 0, 1: 1},
        chip_size=4,
        context_readers={"centroid": read_centroid},
    )
    pixels, context, _ = chips[3]

    assert list(pixels) == ["s2", "s1"]
    assert pixels["s1"].shape == (4, 4, 4)
    assert context["centroid"].shape == (2,)
    np.testing.assert_array_equal(chips.targets[0].values, flags)
