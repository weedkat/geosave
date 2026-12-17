"""Chip values, added by chip index, merge back onto the rasters their chipper cut them from."""

import dask.array as da
import numpy as np
import pytest

import geosave as gs
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.layout import ChipLocation
from geosave.geodata.raster.sampling.merger import (
    MergeWindow,
    RasterMerger,
)
from tests.geodata.raster.sampling.conftest import GRID, build_scene
from tests.geodata.raster.sampling.test_chipper import SMALL_GRID


def chip_scores(location: ChipLocation, size: int) -> np.ndarray:
    """Stand in for a model: three bands that differ by chip and by pixel."""
    rows, columns = np.mgrid[0:size, 0:size]
    pixels = (location.top + rows) * 100 + location.left + columns
    return np.stack([pixels, pixels + location.top, -pixels]).astype("float32")


def merge_scores(
    chipper: RasterChipper,
    chip_indexes=None,
    window: MergeWindow = "boxcar",
    store=None,
):
    """Merge `chip_scores` of the given chips, or every chip, by source index."""
    if chip_indexes is None:
        chip_indexes = range(len(chipper))

    merger = RasterMerger(chipper, window=window, store=store)
    merged = {}
    for chip_index in chip_indexes:
        location = chipper.locations[chip_index]
        source_index = merger.add(chip_index, chip_scores(location, chipper.size))
        if source_index is not None:
            merged[source_index] = merger.merge(source_index)

    return merged


def read_last_date(chip):
    """Stand in for a model: return the bands of the chip's last date."""
    return chip.isel(time=-1).gs.to_numpy()


@pytest.mark.parametrize(
    "mode, window",
    [
        ("constant", "boxcar"),
        ("edge", "hann"),
        ("reflect", "triang"),
        ("wrap", "blackmanharris"),
    ],
)
def test_shuffled_chips_merge_back_to_each_raster(mode, window):
    even_grid = GRID[0:8, 0:8]
    rasters = [
        *gs.iter_temporal([build_scene(even_grid)], "MS", size=2),
        build_scene(SMALL_GRID),
    ]
    chipper = RasterChipper(rasters, size=4, overlap=2, mode=mode)

    # Chips of several rasters, interleaved, into one merger.
    merger = RasterMerger(chipper, window=window)
    merged = {}
    for chip_index in np.random.default_rng(0).permutation(len(chipper)):
        chip_values = read_last_date(chipper[chip_index])
        source_index = merger.add(int(chip_index), chip_values=chip_values)
        if source_index is not None:
            merged[source_index] = merger.merge(source_index)

    assert sorted(merged) == list(range(len(rasters)))
    for source_index, raster in enumerate(rasters):
        scores = merged[source_index]
        expected = raster.isel(time=-1).gs.to_numpy()
        assert isinstance(scores, np.ndarray)
        assert scores.dtype == "float32"
        assert scores.shape == (2, *raster.gs.geobox.shape)
        np.testing.assert_allclose(scores, expected, rtol=1e-5)


def test_a_raster_completes_on_its_last_chip():
    rasters = [build_scene(times=None), build_scene(SMALL_GRID, times=None)]
    chipper = RasterChipper(rasters, size=4, overlap=2)
    merger = RasterMerger(chipper)

    # Interleave the two rasters' chips, the first raster's last chip arriving last.
    order = list(range(len(chipper)))
    first_raster_last = max(
        chip_index
        for chip_index, location in enumerate(chipper.locations)
        if location.source.index == 0
    )
    order.remove(first_raster_last)
    order.append(first_raster_last)

    completed = []
    for chip_index in order:
        source_index = merger.add(chip_index, np.ones((1, 4, 4)))
        completed.append(source_index)

    assert completed[-1] == 0
    assert completed.count(0) == 1
    assert completed.count(1) == 1
    assert completed.count(None) == len(chipper) - 2


def test_a_repeated_chip_cannot_complete_a_raster():
    chipper = RasterChipper(build_scene(GRID[:4, :8], times=None), size=4)
    merger = RasterMerger(chipper)
    values = np.ones((1, 4, 4))

    assert merger.add(0, values) is None
    with pytest.raises(ValueError, match="chip 0 twice"):
        merger.add(0, values)
    with pytest.raises(ValueError, match="missing 1 of 2 chips"):
        merger.check_complete()

    assert merger.add(1, values) == 0
    merger.check_complete()


def test_early_merge_keeps_the_first_chip_for_the_final_average():
    chipper = RasterChipper(build_scene(GRID[:4, :6], times=None), size=4, overlap=2)
    merger = RasterMerger(chipper)
    merger.add(0, np.full((1, 4, 4), 2.0))

    with pytest.raises(ValueError, match="incomplete"):
        merger.merge(0)

    assert merger.add(1, np.full((1, 4, 4), 4.0)) == 0
    merged = merger.merge(0)

    assert isinstance(merged, np.ndarray)
    np.testing.assert_array_equal(merged[0, 0], [2, 2, 3, 3, 4, 4])


def test_hann_merging_favors_the_center_of_each_chip():
    chipper = RasterChipper(build_scene(GRID[:4, :6], times=None), size=4, overlap=2)
    merger = RasterMerger(chipper, window="hann")
    merger.add(0, np.full((1, 4, 4), 2.0))
    merger.add(1, np.full((1, 4, 4), 4.0))

    merged = merger.merge(0)

    # The two overlap pixels are nearer opposite chip centres.
    left, right = merged[0, 1, 2:4]
    assert 2 <= left < 3 < right <= 4
    assert left + right == pytest.approx(6)


def test_merger_refuses_chip_values_it_cannot_place():
    chipper = RasterChipper(build_scene(times=None), size=4)
    merger = RasterMerger(chipper)

    with pytest.raises(ValueError, match=r"\(band, 4, 4\); got \(4, 4\)"):
        merger.add(0, np.zeros((4, 4)))
    with pytest.raises(ValueError, match=r"\(band, 4, 4\); got \(2, 5, 5\)"):
        merger.add(0, np.zeros((2, 5, 5)))
    with pytest.raises(IndexError):
        merger.add(len(chipper), np.zeros((2, 4, 4)))
    with pytest.raises(ValueError):
        RasterMerger(chipper, window="mirror").add(  # pyright: ignore[reportArgumentType]
            0, np.zeros((1, 4, 4))
        )


def test_merger_rejects_a_single_band_in_place_of_class_logits():
    chipper = RasterChipper(build_scene(GRID[:4, :8], times=None), size=4)
    merger = RasterMerger(chipper)
    logits = np.ones((3, 4, 4), dtype="float32")
    merger.add(0, logits)

    with pytest.raises(ValueError, match="band count"):
        merger.add(1, np.zeros((1, 4, 4)))

    assert merger.add(1, logits) == 0
    np.testing.assert_array_equal(merger.merge(0), np.ones((3, 4, 8)))


def test_padding_past_the_raster_is_dropped():
    # 5-pixel chips leave the last chip of each row and column reaching past the edge.
    chipper = RasterChipper(build_scene(GRID[:9, :9], times=None), size=5)
    merger = RasterMerger(chipper, window="hann")
    for chip_index in range(len(chipper)):
        merger.add(chip_index, np.stack([np.zeros((5, 5)), np.ones((5, 5))]))

    merged = merger.merge(0)

    assert isinstance(merged, np.ndarray)
    assert merged.shape == (2, 9, 9)
    assert (merged.argmax(axis=0) == 1).all()


@pytest.mark.parametrize("overlap", [0, 1, 3])
def test_a_staged_merge_equals_the_merge_in_memory_and_stays_lazy(tmp_path, overlap):
    rasters = [build_scene(times=None), build_scene(SMALL_GRID, times=None)]
    chipper = RasterChipper(rasters, size=4, overlap=overlap)

    in_memory = merge_scores(chipper, window="hann")
    staged = merge_scores(chipper, window="hann", store=tmp_path / "merged")

    assert sorted(path.name for path in (tmp_path / "merged").iterdir()) == [
        "0.zarr",
        "1.zarr",
    ]
    assert sorted(staged) == sorted(in_memory) == [0, 1]
    for source_index, lazy in staged.items():
        assert isinstance(lazy, da.Array)
        np.testing.assert_allclose(lazy.compute(), in_memory[source_index])


def test_a_staged_merge_takes_chips_in_any_order(tmp_path):
    chipper = RasterChipper(build_scene(times=None), size=4, overlap=2)
    shuffled = np.random.default_rng(0).permutation(len(chipper)).tolist()

    staged = merge_scores(chipper, shuffled, store=tmp_path / "merged")

    expected = merge_scores(chipper)
    np.testing.assert_allclose(staged[0].compute(), expected[0])


def test_a_staged_merger_refuses_an_existing_store(tmp_path):
    chipper = RasterChipper(build_scene(times=None), size=4)
    (tmp_path / "0.zarr").mkdir()

    with pytest.raises(FileExistsError):
        RasterMerger(chipper, store=tmp_path).add(
            0, chip_scores(chipper.locations[0], 4)
        )


def test_merge_batch_returns_grids_as_their_last_chips_arrive():
    wide = build_scene(GRID[:4, :8], times=None)
    small = build_scene(GRID[:4, :4], times=None)
    chipper = RasterChipper([wide, small], size=4)
    merger = RasterMerger(chipper)
    left, right, single = np.arange(48, dtype="float32").reshape(3, 1, 4, 4)

    assert merger.merge_batch([1], right[None]) == []
    first, second = merger.merge_batch([2, 0], np.stack([single, left]))

    assert first.gs.geobox == small.gs.geobox
    np.testing.assert_array_equal(first, single)
    assert second.gs.geobox == wide.gs.geobox
    np.testing.assert_array_equal(second, np.concatenate([left, right], axis=-1))
