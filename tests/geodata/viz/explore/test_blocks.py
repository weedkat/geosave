"""Views at one zoom share blocks, so a pan reads only what it uncovers."""

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

from geosave.geodata.viz.explore.blocks import (
    BLOCK_SIZE,
    Block,
    BlockRange,
    find_blocks,
    merge_blocks,
    next_group,
    sample_window,
)
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.mercator import create_view

# Pixel size at zoom 14, so a view of this resolution draws at that level.
PIXEL = 156543.03392804097 / 2**14
SHAPE = (600, 900)


def view_at(x: float, y: float) -> GeoBox:
    """Return a 900 by 600 pixel view centred on Web Mercator metres."""
    half_height, half_width = SHAPE[0] * PIXEL / 2, SHAPE[1] * PIXEL / 2
    return create_view(
        (x - half_width, x + half_width), (y - half_height, y + half_height), SHAPE
    )


@pytest.fixture
def layer() -> RasterLayer:
    """A UTM raster whose values differ at every pixel."""
    grid = GeoBox.from_bbox(
        (500_000, 9_000_000, 540_000, 9_040_000), "EPSG:32749", resolution=10
    )
    values = np.arange(grid.width * grid.height, dtype="float32").reshape(grid.shape)
    raster = xr.Dataset({"value": (("y", "x"), values)}, coords=xr_coords(grid))
    return RasterLayer(raster.chunk(500), "value")


def read_next(layer, view) -> list[Block]:
    """Do one background read and return its blocks."""
    read = layer.plan_read(view)
    if read is None:
        return []
    layer.store_pixels(read, layer.read_pixels(read))
    return [block for region in read.regions for block in region]


def read_all(layer, view) -> list[Block]:
    """Repeat background reads until the view and its margin are complete."""
    blocks = []
    while found := read_next(layer, view):
        blocks.extend(found)
        assert len(blocks) == len(set(blocks)) < 200
    return blocks


def centre(layer) -> tuple[float, float]:
    box = layer.bbox
    return (box.left + box.right) / 2, (box.bottom + box.top) / 2


def drawn(layer, view) -> np.ndarray:
    (image,) = layer.draw_loaded(view).values()
    return image.dimension_values(2, flat=False)


def test_find_blocks_matches_web_map_tile_numbers():
    grid = BlockRange(3, 2, 4, 5, 6).grid
    assert grid.shape == (2 * BLOCK_SIZE, BLOCK_SIZE)
    # XYZ tile 3/5/2 starts at 45°E.
    assert grid.boundingbox.left == pytest.approx(20037508.342789244 / 4)
    assert find_blocks(grid.boundingbox.buffered(-1, -1), 3) == BlockRange(
        3, 2, 4, 5, 6
    )


def test_merge_blocks_joins_an_l_into_two_rectangles():
    uncovered = [Block(9, 0, col) for col in range(4)]
    uncovered += [Block(9, row, 3) for row in range(1, 4)]
    assert merge_blocks(uncovered) == [
        BlockRange(9, 0, 1, 0, 4),
        BlockRange(9, 1, 4, 3, 4),
    ]


def test_next_group_starts_under_the_centre_and_ends_in_the_margin():
    view = BlockRange(9, 3, 9, 3, 9)
    missing = set(BlockRange(9, 0, 12, 0, 12))
    order = []
    while missing:
        group = next_group(missing, view)
        order.append(all(block in set(view) for block in group))
        missing -= set(group)
    # Four groups lie under the view. The twelve around it follow.
    assert order == [True] * 4 + [False] * 12


def test_sample_window_enlarges_the_pixels_it_covers():
    coarse = BlockRange(5, 4, 5, 6, 7)
    fine = BlockRange(6, 8, 10, 12, 15)
    values = np.arange(BLOCK_SIZE**2, dtype="float32").reshape(1, BLOCK_SIZE, -1)
    sampled = sample_window(values, coarse.grid, fine.grid)

    inside = sampled[:, :, : 2 * BLOCK_SIZE]
    np.testing.assert_array_equal(inside, values.repeat(2, 1).repeat(2, 2))
    assert np.isnan(sampled[:, :, 2 * BLOCK_SIZE :]).all()


def test_a_pan_reads_only_the_edge_it_uncovers(layer):
    x, y = centre(layer)
    first = read_all(layer, view_at(x, y))
    uncovered = read_all(layer, view_at(x + 700 * PIXEL, y))

    assert 0 < len(uncovered) < len(first)
    assert set(first).isdisjoint(uncovered)
    with Callback(pretask=lambda *_: pytest.fail("panning back read pixels")):
        assert read_all(layer, view_at(x, y)) == []


def test_blocks_are_drawn_as_they_arrive(layer):
    view = view_at(*centre(layer))
    shares = []
    while read_next(layer, view):
        shares.append(np.isfinite(drawn(layer, view)).mean())
    assert 0 < shares[0] < 1
    assert shares == sorted(shares)
    assert shares[-1] == 1


def test_zooming_in_keeps_the_coarse_image_under_the_new_blocks(layer):
    x, y = centre(layer)
    read_all(layer, view_at(x, y))
    drawn(layer, view_at(x, y))

    box = view_at(x, y).boundingbox.buffered(-225 * PIXEL, -150 * PIXEL)
    detail = create_view((box.left, box.right), (box.bottom, box.top), SHAPE)
    assert read_next(layer, detail)
    assert not layer.covers_view(detail)
    # Sharp blocks in the middle, enlarged ones around them, and no holes.
    assert np.isfinite(drawn(layer, detail)).all()


def test_leaving_a_view_drops_the_rest_of_its_reads(layer):
    x, y = centre(layer)
    here, there = view_at(x - 900 * PIXEL, y), view_at(x + 900 * PIXEL, y)
    assert read_next(layer, here)

    visited = set(read_all(layer, there))
    margin = view_at(x + 900 * PIXEL, y).boundingbox.buffered(225 * PIXEL, 150 * PIXEL)
    assert visited <= set(find_blocks(margin, 14))


def test_playback_finishes_a_date_before_reading_the_next(layer):
    dates = np.array(["2025-01-01", "2025-02-01", "2025-03-01"], "datetime64[ns]")
    played = RasterLayer(layer.data.expand_dims(time=dates), "value")
    view = view_at(*centre(played))
    read_next(played, view)
    played.time = played.times[1]

    completed = []
    while (read := played.plan_read(view)) is not None:
        played.store_pixels(read, played.read_pixels(read))
        if played.draw_loaded(view) and played._latest is not None:
            completed.append(played._latest.selection.time)
    assert completed[0] == dates[0]
    assert completed[-1] == dates[1]
    assert completed == sorted(completed)


def test_contrast_waits_for_the_whole_view(layer):
    view = view_at(*centre(layer))
    read_next(layer, view)
    drawn(layer, view)
    partial = layer.fitted_clim
    read_next(layer, view)
    drawn(layer, view)
    assert layer.fitted_clim == partial

    read_all(layer, view)
    drawn(layer, view)
    assert layer.fitted_clim != partial


def test_a_panned_window_equals_one_read_at_once(layer):
    box = layer.bbox
    x, y = (box.left + box.right) / 2, (box.bottom + box.top) / 2
    layer.read_view_raster(view_at(x, y))
    panned = layer.read_view_raster(view_at(x + 700 * PIXEL, y - 500 * PIXEL))
    whole = layer._read_raster(panned.gs.geobox)

    assert np.isfinite(panned.value).all()
    # GDAL approximates positions, so a pixel may take its neighbour's value.
    same = panned.value.values == whole.value.values
    assert same.mean() > 0.95
    rows, cols = np.divmod(panned.value.values, 4000)
    whole_rows, whole_cols = np.divmod(whole.value.values, 4000)
    assert np.abs(rows - whole_rows).max() <= 1
    assert np.abs(cols - whole_cols).max() <= 1


def test_a_small_byte_budget_still_draws_the_current_view(layer):
    layer.cache_bytes = 0
    box = layer.bbox
    view = view_at((box.left + box.right) / 2, (box.bottom + box.top) / 2)
    first = layer.read_view_raster(view)
    with Callback(pretask=lambda *_: pytest.fail("the same view read pixels")):
        assert layer.read_view_raster(view) is first


def test_background_reads_end_with_a_small_byte_budget(layer):
    layer.cache_bytes = 0
    view = view_at(*centre(layer))
    assert read_all(layer, view)
    assert np.isfinite(drawn(layer, view)).all()
