from dask.callbacks import Callback
import holoviews as hv
import numpy as np
import pytest
import xarray as xr

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from geosave.geodata.viz.explore.page.timeseries import TimeSeries


@pytest.fixture
def chart(monthly):
    levels = xr.concat([monthly, monthly * 2], dim="level").chunk({"x": 16, "y": 16})
    layer = RasterLayer(levels, band="B04", name="First")
    explorer = Explorer(layers=[layer], basemap="None")
    chart = TimeSeries(explorer)
    yield explorer, chart
    chart.release()
    explorer.close()


def curve_labels(chart):
    return [
        curve.label
        for curve in chart.pane.object
        if isinstance(curve, hv.Curve) and curve.label
    ]


def test_marker_and_labels_reuse_the_point_sample(chart):
    explorer, series = chart
    layer = explorer.layers[0]
    box = layer.bbox
    x, y = (box.left + box.right) / 2, (box.bottom + box.top) / 2
    explorer.map.tap.event(x=x, y=y)
    assert curve_labels(series) == ["First · B04"]
    first = next(c for c in series.pane.object if c.label == "First · B04")

    with Callback(pretask=lambda *_: pytest.fail("changing the marker read pixels")):
        layer.time = layer.times[1]
        layer.name = "Renamed"
    marker = next(item for item in series.pane.object if isinstance(item, hv.VLine))
    assert marker.data == layer.time
    assert curve_labels(series) == ["Renamed · B04"]

    explorer.map.tap.event(x=x + 50, y=y + 50)
    moved = next(c for c in series.pane.object if c.label == "Renamed · B04")
    assert not np.array_equal(
        moved.dimension_values("Value"), first.dimension_values("Value")
    )


def test_marker_follows_the_active_raster_without_resampling(chart, monthly):
    explorer, series = chart
    first = explorer.layers[0]
    second = RasterLayer(monthly.chunk(), band="B02", name="Second")
    second.time = second.times[2]
    explorer.add(second)

    box = first.bbox
    explorer.map.tap.event(x=(box.left + box.right) / 2, y=(box.bottom + box.top) / 2)
    with Callback(pretask=lambda *_: pytest.fail("switching series read pixels")):
        for layer in (second, first):
            explorer.active_layer = layer
            marker = next(
                item for item in series.pane.object if isinstance(item, hv.VLine)
            )
            assert marker.data == layer.time
            assert curve_labels(series) == ["First · B04", "Second · B02"]

    first.visible = False
    assert not any(isinstance(item, hv.VLine) for item in series.pane.object)


def test_curves_follow_visible_bands_and_levels(chart, monthly):
    explorer, series = chart
    first = explorer.layers[0]
    box = first.bbox
    explorer.map.tap.event(x=(box.left + box.right) / 2, y=(box.bottom + box.top) / 2)

    second = RasterLayer(monthly, band="B02", name="Second")
    explorer.add(second)
    assert curve_labels(series) == ["First · B04", "Second · B02"]

    first.band = "B03"
    assert curve_labels(series) == ["First · B03", "Second · B02"]
    original = next(c for c in series.pane.object if c.label == "First · B03")
    first.axis_positions = {"level": 1}
    changed = next(c for c in series.pane.object if c.label == "First · B03")
    np.testing.assert_allclose(
        changed.dimension_values("Value"), original.dimension_values("Value") * 2
    )

    first.visible = False
    assert curve_labels(series) == ["Second · B02"]
    first.band = "B04"
    explorer.remove(second)
    assert curve_labels(series) == []

    series.release()
    with Callback(pretask=lambda *_: pytest.fail("closed chart read pixels")):
        first.visible = True
        explorer.map.tap.event(x=box.left + 100, y=box.bottom + 100)


def test_click_samples_only_the_pinned_rasters(chart, monthly):
    explorer, series = chart
    first = explorer.layers[0]
    second = RasterLayer(monthly, band="B02", name="Second")
    third = RasterLayer(monthly.chunk(), band="B03", name="Third")
    explorer.add(second, third)
    explorer.compare_with(second)

    box = first.bbox
    explorer.map.tap.event(x=(box.left + box.right) / 2, y=(box.bottom + box.top) / 2)
    assert curve_labels(series) == ["First · B04", "Second · B02"]

    explorer.comparison.clear()
    assert "Third · B03" in curve_labels(series)
