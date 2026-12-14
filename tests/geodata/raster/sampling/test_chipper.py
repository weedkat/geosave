"""A chipper lays chips over rasters and cuts each one lazily, by chip index."""

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata.raster.context.temporal import read_time
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.layout import ChipLocation
from tests.geodata.raster.sampling.conftest import (
    DATES,
    GRID,
    build_tree,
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
    chipper = RasterChipper(build_tree(), size=4, overlap=overlap)

    assert chipper.overlap_px == 1
    assert chipper.locations[1].left == 3


def test_chips_are_laid_and_cut_without_reading_pixels():
    tree = build_tree(times=None)

    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        chipper = RasterChipper(iter([tree, tree]), size=4)
        chip = chipper[1]
    assert tasks == []
    assert len(chipper) == 18
    assert [source.index for source in chipper.sources] == [0, 1]
    assert place(chipper.locations[0]) == (0, 0, 0)
    assert place(chipper.locations[1]) == (0, 0, 4)
    assert place(chipper.locations[9]) == (1, 0, 0)
    assert chip.gs.geobox == GRID[0:4, 4:8]
    assert chip["image"]["red"].chunks is not None
    for node, variable in [("image", "red"), ("label", "cover")]:
        np.testing.assert_array_equal(
            chip[node][variable], tree[node][variable][0:4, 4:8]
        )


def test_a_padded_chip_reaches_past_the_edge_and_is_filled():
    tree = build_tree(times=None)
    chipper = RasterChipper([tree], size=4, mode="constant", constant_value=7)
    chip = chipper[-1]
    assert len(chipper) == 9
    assert place(chipper.locations[-1]) == (0, 8, 8)
    assert chip.gs.geobox.extent.boundingbox.right == GRID.extent.boundingbox.right + 20
    red = chip["image"]["red"].values
    np.testing.assert_array_equal(red[:2, :2], tree["image"]["red"].values[8:, 8:])
    assert (red[2:, :] == 7).all()
    assert (red[:, 2:] == 7).all()
    assert chip["label"]["cover"].dtype == "uint8"


def test_chips_number_through_several_rasters_on_their_own_grids():
    rasters = [build_tree(), build_tree(SMALL_GRID)]
    chipper = RasterChipper(rasters, size=4)
    assert len(chipper) == 13
    assert place(chipper.locations[0]) == (0, 0, 0)
    assert place(chipper.locations[8]) == (0, 8, 8)
    assert place(chipper.locations[9]) == (1, 0, 0)
    assert place(chipper.locations[12]) == (1, 4, 4)
    assert chipper[12].gs.geobox == chipper.locations[12].geobox(4)


def test_temporal_samples_are_rasters_like_any_other():
    temporal_samples = gs.iter_samples([build_tree()], "MS", size=2, keep="last")
    chipper = RasterChipper(temporal_samples, size=5)

    assert len(chipper) == 2 * 4
    assert format_times(chipper[0]["image"]) == ["06-28", "07-23"]
    assert format_times(chipper[4]["image"]) == ["09-11", "10-21"]
    assert dict(chipper[4]["label"].sizes) == {"y": 5, "x": 5}


def test_each_chip_names_its_sample_and_the_sample_dates():
    temporal_samples = list(gs.iter_samples([build_tree()], "MS", size=2, keep="last"))

    sources = []
    for location in RasterChipper(temporal_samples, size=5).locations:
        if location.source not in sources:
            sources.append(location.source)

    assert [source.index for source in sources] == list(range(len(temporal_samples)))
    assert [source.timespan for source in sources] == [
        sample.gs.timespan for sample in temporal_samples
    ]
    assert sources[0].timespan[0].strftime("%m-%d") == "06-28"
    assert sources[0].geobox == temporal_samples[0].gs.geobox

    location = RasterChipper(build_tree(times=None), size=5).locations[0]
    assert location.source.timespan is None


@pytest.mark.parametrize("kind", ["array", "dataset", "tree"])
def test_single_rasters_and_streams_yield_identical_samples_and_chips(kind):
    tree = build_tree()
    scene = tree["image"].to_dataset()
    raster = {"array": scene.red, "dataset": scene, "tree": tree}[kind]
    options = dict(size=4, overlap=0, mode="constant", constant_value=17)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        sample = next(gs.iter_samples(raster, "MS", size=2))
        chipper = RasterChipper(sample, **options)
        location, chip = chipper.locations[8], chipper[8]
        streamed = gs.iter_samples(iter([raster]), "MS", size=2)
        other_chipper = RasterChipper(streamed, **options)
        other_location, other_chip = other_chipper.locations[8], other_chipper[8]

    assert tasks == []
    assert type(chip) is type(sample) is type(raster)
    assert location == other_location
    assert place(location) == (0, 8, 8)
    xr.testing.assert_identical(chip, other_chip)
    if isinstance(chip, xr.DataTree):
        band = chip["image/red"]
    elif isinstance(chip, xr.Dataset):
        band = chip.red
    else:
        band = chip
    assert band.gs.geobox == location.geobox(4)
    expected = scene.red.isel(time=[2, 4], y=slice(8, 10), x=slice(8, 10))
    np.testing.assert_array_equal(band[:, :2, :2], expected)
    assert (band[:, 2:, :] == 17).all()
    assert (band[:, :, 2:] == 17).all()


def test_a_stream_can_mix_raster_types_and_grids():
    tree = build_tree(times=DATES[:1])
    scene = build_tree(SMALL_GRID, times=DATES[-1:])["image"].to_dataset()
    rasters = (tree, scene.red, scene)
    temporal_samples = gs.iter_samples(iter(rasters), "D")
    chipper = RasterChipper(temporal_samples, size=10)

    for index, source in enumerate(rasters):
        assert place(chipper.locations[index]) == (index, 0, 0)
        assert type(chipper[index]) is type(source)


def test_a_chip_converts_to_tensors():
    torch = pytest.importorskip("torch")
    temporal_samples = gs.iter_samples([build_tree()], "MS", size=2)
    chipper = RasterChipper(temporal_samples, size=4, overlap=2, mode="reflect")
    context_inputs = {"time": read_time}

    chip_pixels = []
    for chip_index in range(2):
        chip = chipper[chip_index]
        pixels, context = chip.gs.to_tensor(context=context_inputs)
        assert pixels["image"].shape == (2, 2, 4, 4)
        assert pixels["label"].shape == (1, 4, 4)
        assert context["time"].shape == (2,)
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

    source = build_tree(times=None)["image/red"]
    blocks = da.zeros(source.shape, chunks=(4, 4), dtype=source.dtype)
    pixels = blocks.map_blocks(record, meta=np.empty((0, 0), dtype=source.dtype))
    with dask.config.set(scheduler="synchronous"):
        chip = RasterChipper(source.copy(data=pixels), size=4, mode=mode)[position]
        assert reads == []
        tensor = chip.gs.to_tensor()
    assert tensor.shape == (4, 4)
    assert sorted(reads) == expected_blocks


def test_chips_refuse_incompatible_settings_and_grids():
    tree = build_tree(times=None)
    assert len(RasterChipper([tree], size=16)) == 1
    with pytest.raises(ValueError, match="overlap"):
        RasterChipper([tree], size=4, overlap=4)
    assert len(RasterChipper([], size=4)) == 0
    coarse = tree["label"].to_dataset().coarsen(x=2, y=2).max()
    two_grids = xr.DataTree.from_dict(
        {"image": tree["image"].to_dataset(), "coarse": coarse}
    )
    with pytest.raises(RasterValidationError, match="GeoBoxes"):
        RasterChipper([two_grids], size=4)


def test_direct_arrays_and_datasets_need_a_georeferenced_grid():
    band = xr.DataArray(np.zeros((2, 2)), dims=("y", "x"), name="red")
    for raster in (band, band.to_dataset()):
        with pytest.raises(RasterValidationError, match="no grid"):
            RasterChipper(raster, size=2)


def test_reflect_is_the_default_and_mirrors_the_raster_edge():
    tree = build_tree(times=None)
    chipper = RasterChipper([tree], size=4)
    chip = chipper[-1]
    assert place(chipper.locations[-1]) == (0, 8, 8)
    padded = np.pad(tree["image"]["red"].values, ((0, 2), (0, 2)), mode="reflect")
    np.testing.assert_array_equal(chip["image"]["red"], padded[8:12, 8:12])


def test_an_iterator_input_is_held_so_the_chips_can_be_cut_again():
    rasters = [build_tree(times=None)["image"].to_dataset(), build_tree(SMALL_GRID)]
    chipper = RasterChipper(iter(rasters), size=4, overlap=2)

    first = chipper[0].compute()
    second = chipper[0].compute()

    xr.testing.assert_identical(first, second)
    assert [source.geobox for source in chipper.sources] == [GRID, SMALL_GRID]
