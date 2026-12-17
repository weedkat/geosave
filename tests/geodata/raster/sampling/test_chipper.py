"""A chipper lays chips over rasters and cuts each one lazily, by chip index."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import config
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata.raster.context.temporal import read_time
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.layout import ChipLocation
from geosave.typing import ChippingOptions
from tests.geodata.raster.sampling.conftest import (
    DATES,
    GRID,
    build_pair,
    build_scene,
    format_times,
)

SMALL_GRID = GeoBox.from_bbox(
    (600_000.0, 9_100_000.0, 600_080.0, 9_100_060.0),
    crs="EPSG:32749",
    shape=(6, 8),
    tight=True,
)


def place(location: ChipLocation) -> tuple[int, int, int]:
    """Return a chip's raster index and top-left pixel."""
    return location.source.index, location.top, location.left


@pytest.mark.parametrize("overlap", [-1, 4, -0.1, 1.0, 25.0, float("nan")])
def test_invalid_pixel_counts_and_fractions_are_rejected(overlap):
    with pytest.raises(ValueError, match="overlap"):
        RasterChipper([], size=4, overlap=overlap)


@pytest.mark.parametrize("overlap", [1, 0.25])
def test_chipper_reports_the_overlap_in_pixels(overlap):
    chipper = RasterChipper(build_pair(), size=4, overlap=overlap)

    assert chipper.overlap_px == 1
    assert chipper.locations[1].left == 3


def test_chips_are_laid_and_cut_without_reading_pixels():
    pair = build_pair(times=None)

    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        chipper = RasterChipper(iter([pair, pair]), size=4)
        chip = chipper[1]
    assert tasks == []
    assert len(chipper) == 18
    assert [source.index for source in chipper.sources] == [0, 1]
    assert place(chipper.locations[0]) == (0, 0, 0)
    assert place(chipper.locations[1]) == (0, 0, 4)
    assert place(chipper.locations[9]) == (1, 0, 0)
    assert chip["image"].gs.geobox == GRID[0:4, 4:8]
    assert chip["image"]["red"].chunks is not None
    for name, variable in [("image", "red"), ("label", "cover")]:
        np.testing.assert_array_equal(
            chip[name][variable], pair[name][variable][0:4, 4:8]
        )


def test_a_padded_chip_reaches_past_the_edge_and_is_filled():
    pair = build_pair(times=None)
    chipper = RasterChipper([pair], size=4, mode="constant", constant_value=7)
    chip = chipper[-1]
    assert len(chipper) == 9
    assert place(chipper.locations[-1]) == (0, 8, 8)
    assert (
        chip["image"].gs.geobox.extent.boundingbox.right
        == GRID.extent.boundingbox.right + 20
    )
    red = chip["image"]["red"].values
    np.testing.assert_array_equal(red[:2, :2], pair["image"]["red"].values[8:, 8:])
    assert (red[2:, :] == 7).all()
    assert (red[:, 2:] == 7).all()
    assert chip["label"]["cover"].dtype == "uint8"


def test_chips_number_through_several_rasters_on_their_own_grids():
    rasters = [build_pair(), build_pair(SMALL_GRID)]
    chipper = RasterChipper(rasters, size=4)
    assert len(chipper) == 13
    assert place(chipper.locations[0]) == (0, 0, 0)
    assert place(chipper.locations[8]) == (0, 8, 8)
    assert place(chipper.locations[9]) == (1, 0, 0)
    assert place(chipper.locations[12]) == (1, 4, 4)
    assert chipper[12]["image"].gs.geobox == chipper.locations[12].geobox(4)


def test_temporal_groups_are_rasters_like_any_other():
    temporal_groups = gs.iter_temporal([build_pair()], "MS", size=2, keep="last")
    chipper = RasterChipper(temporal_groups, size=5)

    assert len(chipper) == 2 * 4
    assert format_times(chipper[0]["image"]) == ["06-28", "07-23"]
    assert format_times(chipper[4]["image"]) == ["09-11", "10-21"]
    assert dict(chipper[4]["label"].sizes) == {"y": 5, "x": 5}


def test_chipper_requires_named_rasters_for_a_tree():
    with pytest.raises(TypeError, match="named rasters"):
        tree = xr.DataTree.from_dict(build_pair())
        RasterChipper(tree, size=4)  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("kind", ["array", "dataset"])
def test_single_rasters_and_streams_yield_identical_groups_and_chips(kind):
    scene = build_scene()
    raster = scene.red if kind == "array" else scene
    options: ChippingOptions = {
        "size": 4,
        "overlap": 0,
        "mode": "constant",
        "constant_value": 17,
    }
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        group = next(gs.iter_temporal(raster, "MS", size=2))
        chipper = RasterChipper(group, **options)
        location, chip = chipper.locations[8], chipper[8]
        streamed = gs.iter_temporal(iter([raster]), "MS", size=2)
        other_chipper = RasterChipper(streamed, **options)
        other_location, other_chip = other_chipper.locations[8], other_chipper[8]

    assert tasks == []
    assert type(chip) is type(group) is type(raster)
    assert location == other_location
    assert place(location) == (0, 8, 8)
    xr.testing.assert_identical(chip, other_chip)
    if isinstance(chip, xr.Dataset):
        band = chip.red
    else:
        band = chip
    assert isinstance(band, xr.DataArray)
    assert band.gs.geobox == location.geobox(4)
    expected = scene.red.isel(time=[2, 4], y=slice(8, 10), x=slice(8, 10))
    np.testing.assert_array_equal(band[:, :2, :2], expected)
    assert (band[:, 2:, :] == 17).all()
    assert (band[:, :, 2:] == 17).all()


def test_a_stream_can_mix_raster_types_and_grids():
    pair = build_pair(times=DATES.take([0]))
    scene = build_scene(SMALL_GRID, times=DATES.take([-1]))
    rasters = (pair, scene.red, scene)
    temporal_groups = gs.iter_temporal(iter(rasters), "D")
    chipper = RasterChipper(temporal_groups, size=10)

    for index, source in enumerate(rasters):
        assert place(chipper.locations[index]) == (index, 0, 0)
        assert type(chipper[index]) is type(source)


def test_a_chip_converts_to_tensors():
    torch = pytest.importorskip("torch")
    temporal_groups = gs.iter_temporal([build_pair()], "MS", size=2)
    chipper = RasterChipper(temporal_groups, size=4, overlap=2, mode="reflect")

    chip_pixels = []
    for chip_index in range(2):
        chip = chipper[chip_index]
        image = chip["image"].gs.to_tensor()
        time = read_time(chip["image"])
        pixels = {"image": image, "label": chip["label"].gs.to_tensor()}
        assert pixels["image"].shape == (2, 2, 4, 4)
        assert pixels["label"].shape == (1, 4, 4)
        assert time.shape == (2,)
        chip_pixels.append(pixels)

    batch = torch.utils.data.default_collate(chip_pixels)
    assert batch["image"].shape == (2, 2, 2, 4, 4)


@pytest.mark.parametrize(
    ("mode", "position", "expected_blocks"),
    [
        ("reflect", 0, [(0, 0)]),
        ("constant", 8, [(2, 2)]),
        ("reflect", 8, [(1, 1), (1, 2), (2, 1), (2, 2)]),
    ],
)
def test_tensor_conversion_reads_only_the_source_blocks_needed_by_the_chip(
    mode, position, expected_blocks
):
    pytest.importorskip("torch")
    reads = []

    def record(block, block_id=None):
        reads.append(block_id)
        return block

    source = build_scene(times=None)["red"]
    blocks = da.zeros(source.shape, chunks=(4, 4), dtype=source.dtype)
    pixels = blocks.map_blocks(record, meta=np.empty((0, 0), dtype=source.dtype))
    with config.set(scheduler="synchronous"):
        chip = RasterChipper(source.copy(data=pixels), size=4, mode=mode)[position]
        assert reads == []
        tensor = chip.gs.to_tensor()
    assert tensor.shape == (4, 4)
    assert sorted(reads) == expected_blocks


def test_chips_refuse_incompatible_settings_and_grids():
    pair = build_pair(times=None)
    assert len(RasterChipper([pair], size=16)) == 1
    with pytest.raises(ValueError, match="overlap"):
        RasterChipper([pair], size=4, overlap=4)
    assert len(RasterChipper([], size=4)) == 0
    coarse = pair["label"].coarsen(x=2, y=2).reduce(np.max)
    two_grids = {"image": pair["image"], "coarse": coarse}
    with pytest.raises(RasterValidationError, match="different grid"):
        RasterChipper([two_grids], size=4)


def test_direct_arrays_and_datasets_need_a_georeferenced_grid():
    band = xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), name="red")
    for raster in (band, band):
        with pytest.raises(RasterValidationError, match="no grid"):
            RasterChipper(raster, size=2)


def test_reflect_is_the_default_and_mirrors_the_raster_edge():
    pair = build_pair(times=None)
    chipper = RasterChipper([pair], size=4)
    chip = chipper[-1]
    assert place(chipper.locations[-1]) == (0, 8, 8)
    padded = np.pad(pair["image"]["red"].values, ((0, 2), (0, 2)), mode="reflect")
    np.testing.assert_array_equal(chip["image"]["red"], padded[8:12, 8:12])


def test_an_iterator_input_is_held_so_the_chips_can_be_cut_again():
    rasters = [build_scene(times=None), build_scene(SMALL_GRID)]
    chipper = RasterChipper(iter(rasters), size=4, overlap=2)

    first = chipper[0].compute()
    second = chipper[0].compute()

    xr.testing.assert_identical(first, second)
    assert [source.geobox for source in chipper.sources] == [GRID, SMALL_GRID]


def test_loaded_pair_chips_keep_their_index_grid_and_edge_pixels():
    pair = {name: raster.chunk(y=5, x=5) for name, raster in build_pair().items()}
    chipper = RasterChipper([pair, pair], size=5, overlap=1, mode="wrap")
    seen = []
    for index, chip in chipper.iter_loaded():
        seen.append(index)
        expected = chipper[index]
        for name, raster in chip.items():
            assert raster.gs.chunk_heights is None
            xr.testing.assert_identical(raster, expected[name].compute())

    assert sorted(seen) == list(range(len(chipper)))
    assert pair["image"].gs.chunk_heights == (5, 5)


def test_next_section_loads_while_the_current_chips_are_consumed():
    from threading import Event

    second_started = Event()
    resume = Event()
    chunks = []

    def record(block, block_id=None):
        chunks.append(block_id)
        if block_id == (0, 1):
            second_started.set()
            assert resume.wait(timeout=10)
        return block

    image = build_scene(times=None).red.chunk(y=4, x=4)
    blocks = image.data.map_blocks(record, meta=np.empty((0, 0), dtype=image.dtype))
    chipper = RasterChipper(image.copy(data=blocks), size=2)
    chips = chipper.iter_loaded()
    try:
        first, chip = next(chips)
        assert first == 0
        assert chip.chunks is None
        assert second_started.wait(timeout=5)
        assert next(chips)[0] == 1
        assert chunks == [(0, 0), (0, 1)]
    finally:
        resume.set()

    assert len(list(chips)) == len(chipper) - 2
    assert len(chunks) == len(set(chunks)) == 9
