"""The time series under the map: dated rasters' values at a clicked point."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import holoviews as hv
import panel as pn
import param
from odc.geo.geom import Geometry
from panel.viewable import Viewer
from shapely.geometry import Point

from ..layers.raster import RasterLayer
from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    import xarray as xr

    from ..explorer import Explorer

# Height of the chart, in pixels: the footer's, less its margins.
CHART_HEIGHT = 300

# Bokeh's base text size, which the sidebar's type sizes match.
CHART_STYLESHEET = ":host { --bokeh-font-size: 12px; }"

# Marker for the active raster's selected acquisition.
TIME_COLOR = "#1976d2"


class TimeSeries(Viewer):
    """Chart each switched-on dated raster's shown bands at the last clicked map point.

    One line per raster and band runs over its dates. A vertical marker tracks
    the active raster's selected acquisition.
    """

    def __init__(self, explorer: Explorer) -> None:
        """Follow `explorer`'s map clicks and layers."""
        super().__init__()
        self._explorer = explorer
        self._series: dict[tuple, xr.Dataset | None] = {}
        self.pane = pn.ui.HoloViews(
            backend="bokeh",
            height=CHART_HEIGHT,
            sizing_mode="stretch_width",
            margin=0,
            # The Page themes the chart's text relative to Bokeh's base size.
            stylesheets=[CHART_STYLESHEET],
        )

        self._tap = explorer.map.tap
        self._subscriptions = [
            explorer.param.watch(self._bind_layers, "layers"),
            explorer.param.watch(self._draw, "active_layer"),
            explorer.comparison.param.watch(self._draw, "pair"),
            self._tap.param.watch(self._draw, ["x", "y"]),
        ]
        self._layer_watchers = []
        self._bind_layers()

    def __panel__(self):
        return self.pane

    def _bind_layers(self, *_) -> None:
        """Follow the current layers' labels and band selections."""
        # Removing the last dated layer can release this chart during dispatch.
        if not self._subscriptions:
            return

        unwatch_all(self._layer_watchers)
        for layer in self._explorer.layers:
            # Renaming any layer can change a repeated label's suffix.
            names = ["name"]
            if isinstance(layer, RasterLayer) and layer.times:
                names.extend(["visible", "band", "rgb", "axis_positions", "time"])

            self._layer_watchers.append(layer.param.watch(self._draw, names))

        self._draw()

    def release(self) -> None:
        """Detach the live chart and release its point samples."""
        unwatch_all(self._subscriptions)
        unwatch_all(self._layer_watchers)
        self._series.clear()

        # A served document may already have destroyed the chart's models.
        with param.discard_events(self.pane):
            self.pane.object = None

    def _curves(self, x: float, y: float) -> list[hv.Curve]:
        """Keep one sample per visible raster across label and date changes."""
        samples = {}
        curves = []
        visible = self._explorer.visible_rasters()
        for label, layer in self._explorer.comparison.rasters.items():
            if layer not in visible or not layer.times:
                continue

            bands = layer.rgb if layer.is_rgb else layer.band
            selection = (layer, x, y, bands, tuple(layer.axis_positions.items()))
            if selection in self._series:
                series = self._series[selection]
            else:
                series = layer.read_time_series(x, y)
            samples[selection] = series
            if series is None:
                continue

            for name in series.data_vars:
                curves.append(
                    hv.Curve(
                        (series.time.values, series[name].values),
                        "Date",
                        "Value",
                        label=f"{label} · {name}",
                    )
                )

        self._series = samples
        return curves

    def _draw(self, *_) -> None:
        """Draw the series at the clicked point and mark the selected date."""
        x, y = self._tap.x, self._tap.y
        layer = self._explorer.active_raster

        elements: list[hv.Element] = [hv.Curve([], "Date", "Value")]
        if layer is not None and layer.time is not None:
            marker = hv.VLine(layer.time).opts(
                color=TIME_COLOR, line_dash="dashed", backend="bokeh"
            )
            elements.append(cast("hv.Element", marker))

        title = "Click the map to chart the dated rasters at a point"
        if x is not None and y is not None:
            elements.extend(self._curves(x, y))
            point = Geometry(Point(x, y), crs="EPSG:3857").to_crs("EPSG:4326")
            ((longitude, latitude),) = point.coords
            title = f"Lat {latitude:.5f}  Lon {longitude:.5f}"

        chart = hv.Overlay(elements).opts(
            hv.opts.Curve(tools=["hover"], line_width=2, backend="bokeh"),
            hv.opts.Overlay(
                title=title,
                responsive=True,
                height=CHART_HEIGHT,
                show_grid=True,
                xlabel="",
                legend_position="top_left",
                legend_opts={"background_fill_alpha": 0.8},
                toolbar=None,
                backend="bokeh",
            ),
        )

        self.pane.object = chart
