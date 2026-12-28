"""The map stays responsive and correct while a thread reads pixels."""

import asyncio
import threading
import time

import holoviews as hv
import numpy as np
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.page import map as map_page

TIMEOUT = 10


class HeldLayer(RasterLayer):
    """A raster whose reads wait until the test releases them."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = threading.Event()
        self.reads = []

    def read_pixels(self, read):
        self.reads.append(read.selection.time)
        assert self.gate.wait(TIMEOUT)
        return super().read_pixels(read)


async def wait_until(condition):
    async with asyncio.timeout(TIMEOUT):
        while not condition():
            await asyncio.sleep(0.01)


def drawn_mean(viewer) -> float:
    """Return the mean of the pixels on the live map, NaN before the first read."""
    (image,) = viewer.map._draw().traverse(lambda element: element, [hv.Image])
    values = image.dimension_values(2)
    return float(np.nanmean(values)) if len(values) else float("nan")


def test_a_slow_read_keeps_the_page_and_the_old_image_live(monthly):
    async def explore():
        layer = HeldLayer(monthly, "B04")
        viewer = Explorer(layers=[layer], basemap="None")
        try:
            # Building the map returns at once, before any pixels exist.
            viewer.map.pane.get_root()
            assert layer.loading
            assert np.isnan(drawn_mean(viewer))

            layer.gate.set()
            await wait_until(lambda: not layer.loading)
            first = drawn_mean(viewer)
            assert first == pytest.approx(float(monthly.B04[0].mean()), rel=0.05)

            layer.gate.clear()
            layer.time = layer.times[1]
            assert layer.loading
            assert drawn_mean(viewer) == first

            layer.gate.set()
            await wait_until(lambda: not layer.loading)
            assert drawn_mean(viewer) == pytest.approx(2 * first)
        finally:
            layer.gate.set()
            viewer.close()

    asyncio.run(explore())


def test_dates_passed_during_a_read_are_skipped(monthly, monkeypatch):
    monkeypatch.setattr(map_page, "MAX_READS", 1)

    async def explore():
        layer = HeldLayer(monthly, "B04")
        viewer = Explorer(layers=[layer], basemap="None")
        try:
            viewer.map.pane.get_root()
            await wait_until(lambda: layer.reads)
            layer.time = layer.times[1]
            layer.time = layer.times[2]

            layer.gate.set()
            await wait_until(lambda: not layer.loading)
            assert layer.reads == [layer.times[0], layer.times[2]]
            assert drawn_mean(viewer) == pytest.approx(
                float(monthly.B04[2].mean()), rel=0.05
            )
        finally:
            layer.gate.set()
            viewer.close()

    asyncio.run(explore())


def test_pixels_of_changed_data_are_never_drawn(monthly):
    async def explore():
        layer = HeldLayer(monthly, "B04")
        viewer = Explorer(layers=[layer], basemap="None")
        try:
            viewer.map.pane.get_root()
            await wait_until(lambda: layer.reads)
            layer._discard_pixels()

            layer.gate.set()
            await wait_until(lambda: not layer.loading)
            assert len(layer.reads) == 2
        finally:
            layer.gate.set()
            viewer.close()

    asyncio.run(explore())


def test_a_failed_read_is_reported_once_and_retried_on_the_next_change(monthly):
    class BrokenLayer(RasterLayer):
        attempts = 0

        def read_pixels(self, read):
            self.attempts += 1
            raise OSError("no network")

    async def explore():
        errors = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _, context: errors.append(context)
        )
        layer = BrokenLayer(monthly, "B04")
        viewer = Explorer(layers=[layer], basemap="None")
        try:
            viewer.map.pane.get_root()
            await wait_until(lambda: layer.attempts == 1 and not layer.loading)
            await asyncio.sleep(0.1)
            assert layer.attempts == 1

            layer.time = layer.times[1]
            await wait_until(lambda: layer.attempts == 2 and not layer.loading)
        finally:
            viewer.close()

    asyncio.run(explore())


def test_reads_run_side_by_side_without_repeating_a_block():
    grid = GeoBox.from_bbox(
        (500_000, 9_000_000, 540_000, 9_040_000), "EPSG:32749", resolution=20
    )
    values = np.ones(grid.shape, dtype="float32")
    raster = xr.Dataset({"value": (("y", "x"), values)}, coords=xr_coords(grid))

    class CountingLayer(RasterLayer):
        running = most = 0
        lock = threading.Lock()
        blocks = []

        def read_pixels(self, read):
            with self.lock:
                self.running += 1
                self.most = max(self.most, self.running)
                self.blocks.extend(read.parts)
            time.sleep(0.05)
            try:
                return super().read_pixels(read)
            finally:
                with self.lock:
                    self.running -= 1

    async def explore():
        layer = CountingLayer(raster, "value")
        viewer = Explorer(layers=[layer], basemap="None")
        try:
            viewer.map.pane.get_root()
            await wait_until(lambda: layer.blocks and not layer.loading)
            assert 1 < layer.most <= map_page.MAX_READS
            assert len(layer.blocks) == len(set(layer.blocks))
            assert drawn_mean(viewer) == 1
        finally:
            viewer.close()

    asyncio.run(explore())


def test_closing_during_a_read_starts_no_other(monthly):
    async def explore():
        layer = HeldLayer(monthly, "B04")
        viewer = Explorer(layers=[layer], basemap="None")
        viewer.map.pane.get_root()
        await wait_until(lambda: layer.reads)
        viewer.close()
        layer.gate.set()
        await asyncio.sleep(0.2)
        assert len(layer.reads) == 1

    asyncio.run(explore())
