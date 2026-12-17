import holoviews as hv
import numpy as np
import pytest
from bokeh.models import TileRenderer
from dask.callbacks import Callback

import geosave as gs


def test_switching_basemaps_limits_tile_requests_without_snapping_the_map(scene):
    viewer = scene.gs.explore()
    try:
        root = viewer.map.pane.get_root()
        for name, level in [
            ("Light", 16),
            ("Imagery", 19),
            ("Dark", 16),
            ("OpenStreetMap", 19),
        ]:
            viewer.basemap = name
            tile = root.select_one({"type": TileRenderer})
            assert tile.tile_source.max_zoom == level
            assert not tile.tile_source.snap_to_zoom
    finally:
        viewer.close()


def test_zarr_cube_player_updates_the_rendered_pixels(tmp_path, monthly):
    path = monthly[["B04"]].chunk(time=1).gs.to_zarr(tmp_path / "cube.zarr")
    with gs.open_raster(path) as cube:
        with Callback(pretask=lambda *_: pytest.fail("creating a map read pixels")):
            viewer = cube.gs.explore("B04", basemap="None")
        try:
            player = viewer.page.timeline.player
            player.value = monthly.time.values[-1]
            (image,) = viewer.snapshot().traverse(lambda element: element, [hv.Image])
            expected = monthly.B04.isel(time=-1).mean().item()
            assert np.nanmean(image.dimension_values("B04")) == pytest.approx(
                expected, rel=0.05
            )
        finally:
            viewer.close()
