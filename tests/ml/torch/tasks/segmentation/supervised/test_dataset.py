"""Tiles read as prepared named rasters and their target, chipped together as the release chips them."""

import pickle

import dask.config
import numpy as np
import pytest
import torch
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.ml import MaskAndScale, SelectBands
from geosave.ml.torch.tasks.segmentation.supervised.dataset import (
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
        preprocessing=[],
        remap=remap,
        raster_keys=list(paths),
    )


def test_a_target_opens_as_class_ids_with_nodata(tmp_path):
    flags = np.eye(8, dtype="uint8") * 10
    flags[0, 0] = 30
    paths, target_path = write_tile(tmp_path, flags)

    target = (
        build_target_dataset(paths, target_path, {0: 0, 10: 1, 30: 255})
        .targets[0]
        .gs.to_tensor()
        .tensor
    )

    expected = np.eye(8, dtype="int64")
    expected[0, 0] = 255
    assert target.dtype == torch.int64
    np.testing.assert_array_equal(target, expected)


def test_a_target_of_class_ids_opens_unchanged_without_remap(tmp_path):
    flags = np.eye(8, dtype="uint8")
    flags[0, 0] = 255
    paths = {"image": write_raster(tmp_path / "image.tif")}
    target_path = tmp_path / "target.nc"
    labels = build_dataset({"flag": (("y", "x"), flags)}, GRID)
    labels.assign(annotator=7).gs.to_netcdf(target_path)

    dataset = build_target_dataset(paths, str(target_path))
    target = dataset.targets[0].gs.to_tensor().tensor

    assert target.dtype == torch.int64
    np.testing.assert_array_equal(target, flags)


def test_raw_class_ids_are_read_lazily_and_passed_to_the_loss(tmp_path):
    flags = np.full((8, 8), 255, dtype="uint8")
    flags[-1, -1] = 2
    paths, target_path = write_tile(tmp_path, flags)
    with dask.config.set(scheduler=_refuse):
        chips = build_target_dataset(paths, target_path)

    target = chips.targets[0].gs.to_tensor().tensor[-4:, -4:]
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
            preprocessing=[],
            remap=None,
            raster_keys=["image"],
        )


def test_one_row_can_pair_several_frames_with_one_target_and_yield_many_chips(tmp_path):
    chips = build_series_chips(tmp_path)

    assert len(chips) == 1
    images, _ = chips[0]
    chipper = gs.TensorChipper(images["image"], size=4)
    assert len(chipper) == 4
    assert chipper[0].tensor.shape == (2, 1, 4, 4)
    assert chipper[0].tensor[:, 0, 0, 0].tolist() == [0, 64]
    assert chipper[0].day_of_year.tolist() == [1, 32]
    torch.testing.assert_close(
        chips.targets[0].gs.to_tensor().tensor, torch.eye(8, dtype=torch.int64)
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
        dataset = SemSegDataset(
            rows,
            targets,
            crop_size=4,
            preprocessing=[],
            raster_keys=["image"],
        )

    assert len(dataset) == len(rows)
    for index in [1, 0]:
        images, labels = dataset[index]
        image = images["image"]
        assert labels.shape == (4, 4)
        assert labels.min() >= 64 * index
        torch.testing.assert_close(image.tensor[0].long(), labels)
        offset = int(labels[0, 0]) - 64 * index
        top, left = divmod(offset, 8)
        assert image.geobox == GRID[top : top + 4, left : left + 4]


def test_a_random_crop_preserves_an_input_named_target(tmp_path):
    paths, target = write_tile(tmp_path, np.eye(8, dtype="uint8"))
    dataset = SemSegDataset(
        [{"target": paths["image"]}],
        [target],
        crop_size=4,
        preprocessing=[],
        raster_keys=["target"],
    )
    images, labels = dataset[0]

    assert torch.all(images["target"].tensor == 2000)
    assert labels.shape == (4, 4)
    assert labels.max() <= 1


def test_a_model_input_cannot_be_overwritten_by_the_target(tmp_path):
    paths, target = write_tile(tmp_path, np.eye(8, dtype="uint8"))
    chips = build_target_dataset({"target": paths["image"]}, target)
    images, labels = chips[0]

    assert torch.all(images["target"].tensor == 2000)
    torch.testing.assert_close(labels, torch.eye(8, dtype=torch.int64))


def test_without_steps_a_chip_holds_the_stored_values_as_float32(tmp_path):
    flags = np.eye(8, dtype="uint8")
    raster_paths, target_path = write_tile(tmp_path, flags)

    chips = SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessing=[],
        remap=None,
        raster_keys=["image"],
    )
    images, target = chips[0]
    pixels = gs.TensorChipper(images["image"], size=4)[0].tensor

    assert pixels.dtype == torch.float32
    assert pixels.shape == (len(BANDS), 4, 4)
    assert torch.all(pixels == 2000)
    assert target.dtype == torch.int64


def build_rows(tmp_path, flags):
    raster_paths, target_path = write_tile(tmp_path, flags)

    return SemSegDataset(
        [raster_paths],
        [target_path],
        preprocessing=[
            SelectBands(bands=BANDS, targets=["image"]),
            MaskAndScale(targets=["image"]),
        ],
        remap={0: 0, 1: 1},
        raster_keys=["image"],
    )


def test_evaluation_loads_one_full_row(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    dataset = build_rows(tmp_path, flags)
    images, target = dataset[0]

    assert len(dataset) == 1
    assert set(images.keys()) == {"image"}
    torch.testing.assert_close(images["image"].tensor, torch.full((4, 8, 8), 0.2))
    assert images["image"].geobox == GRID
    np.testing.assert_array_equal(target, flags)


def test_evaluation_pads_only_the_inputs(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    images, target = build_rows(tmp_path, flags)[0]
    chipper = gs.TensorChipper(images["image"], size=6)
    assert chipper[3].tensor.shape[-2:] == (6, 6)
    np.testing.assert_array_equal(target, flags)


def test_a_dataset_pickles_into_dataloader_workers(tmp_path):
    flags = np.arange(64, dtype="uint8").reshape(8, 8) % 2
    dataset = build_rows(tmp_path, flags)
    unpickled = pickle.loads(pickle.dumps(dataset))

    torch.testing.assert_close(
        unpickled[0][0]["image"].tensor, dataset[0][0]["image"].tensor
    )


def test_random_crop_must_fit_the_row(tmp_path):
    paths, target = write_tile(tmp_path, np.zeros((8, 8), dtype="uint8"))
    with pytest.raises(ValueError, match="must fit"):
        SemSegDataset(
            [paths],
            [target],
            preprocessing=[],
            raster_keys=["image"],
            crop_size=9,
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
        preprocessing=[
            SelectBands(bands=BANDS, targets=["s2", "s1"]),
            MaskAndScale(targets=["s2", "s1"]),
        ],
        remap={0: 0, 1: 1},
        raster_keys=["s2", "s1"],
    )
    images, _ = chips[0]

    assert list(images.keys()) == ["s2", "s1"]
    assert images["s1"].tensor.shape == (4, 8, 8)
    assert images["s1"].geobox == images["s2"].geobox
    np.testing.assert_array_equal(chips.targets[0].values, flags)
