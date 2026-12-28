"""The explorer's map: its layers over a basemap, the viewport and region drawing."""

from __future__ import annotations

import asyncio
import re
import time
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import geoviews as gv
import geoviews.plotting.bokeh  # noqa: F401 -- register the geographic Bokeh plots
import holoviews as hv
import numpy as np
import panel as pn
import shapely
from bokeh.events import MouseMove
from bokeh.models import CustomJS, HoverTool, Image, Label
from holoviews.core.spaces import Callable
from holoviews.streams import Counter, PlotSize, PolyDraw, RangeXY
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox
from panel.viewable import Viewer

from ..layers.raster import Part, PixelRead, RasterLayer
from ..layers.vector import VectorLayer
from ..mercator import (
    DEFAULT_VIEW_SHAPE,
    create_view,
    frame_bbox,
    is_known_range,
)
from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    from ..explorer import Explorer

# Beyond these levels Esri can serve a "Map data not yet available" image.
# Bokeh magnifies the last available tiles while the raster keeps zooming.
BASEMAPS = {
    "Light": (gv.tile_sources.EsriWorldLightGrayBase, 16),
    "Dark": (gv.tile_sources.EsriWorldDarkGrayBase, 16),
    "Imagery": (gv.tile_sources.EsriImagery, 19),
    "OpenStreetMap": (gv.tile_sources.OSM, 19),
    "None": None,
}

# Background reads per raster. One at a time wastes a slow connection's latency.
MAX_READS = 3

# Seconds between redraws of a view that is still filling in.
REDRAW_INTERVAL = 1.0

# Colour of the region drawn on the map.
REGION_COLOR = "#e8590c"

# How Bokeh's polygon tool draws, shown on its toolbar button.
REGION_TOOLTIP = (
    "Draw a region: press and hold to start, click to add corners, "
    "press and hold to finish; select a region and press backspace to delete it"
)


def set_map_aspect(plot, _):
    """Keep Web Mercator metres square as the browser sizes the map."""
    plot.state.match_aspect = True


def scope_hover(plot, element):
    """Keep dynamically added glyphs out of unrelated attribute hover tools.

    HoloViews attaches new overlay renderers to its first hover tool. Only
    renderers carrying that tool's declared fields can answer those hovers.
    """
    if isinstance(element, hv.Overlay) and plot.dynamic:
        # HoloViews appends each new renderer to this overlay-wide hover handle
        # before hooks run. A TileRenderer fails Bokeh's validation at that
        # point. Keep the toolbar tools and bind their data renderers below.
        plot.handles.pop("hover", None)
    for tool in plot.state.toolbar.tools:
        if not isinstance(tool, HoverTool):
            continue

        tool.point_policy = "follow_mouse"
        tool.line_policy = "none"
        tool.limit = 1
        tool.show_arrow = False

        if not isinstance(tool.tooltips, list):
            continue

        fields = set()
        for _, expression in tool.tooltips:
            for match in re.finditer(r"@(?:\{([^}]+)\}|(\w+))", expression):
                fields.add(match.group(1) or match.group(2))
        if not fields:
            continue
        tool.renderers = [
            renderer
            for renderer in plot.state.renderers
            if hasattr(renderer, "data_source")
            and fields <= set(renderer.data_source.data)
            and (fields != {"image"} or isinstance(renderer.glyph, Image))
        ]


# Latitude and longitude of the cursor, from the map's Web Mercator metres.
CURSOR_COORDINATES_JS = """
const radius = 6378137
const longitude = cb_obj.x / radius * 180 / Math.PI
const latitude = (2 * Math.atan(Math.exp(cb_obj.y / radius)) - Math.PI / 2) * 180 / Math.PI
label.text = `Lat ${latitude.toFixed(5)}  Lon ${longitude.toFixed(5)}`
"""


def add_cursor_coordinates(figure) -> None:
    """Show the cursor's latitude and longitude in the map's lower-left corner.

    The browser converts the position, so moving the cursor sends nothing to Python.
    """
    label = Label(
        x=6,
        y=6,
        x_units="screen",
        y_units="screen",
        text="",
        text_font_size="11px",
        text_color="#333333",
        background_fill_color="white",
        background_fill_alpha=0.75,
    )
    figure.add_layout(label)
    figure.js_on_event(
        MouseMove, CustomJS(args={"label": label}, code=CURSOR_COORDINATES_JS)
    )


def has_event_loop() -> bool:
    """Whether a server or notebook can run a callback after this one."""
    document = pn.state.curdoc
    if document is not None and document.session_context is not None:
        return True
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def create_map(explorer: Explorer, bounds: BoundingBox) -> Map:
    """Build the interactive map without changing the caller's plotting backend."""
    backend = hv.Store.current_backend

    # The page already loads the notebook resources through pn.extension.
    if not hv.extension._loaded and not pn.extension._loaded:
        hv.extension("bokeh")

    try:
        hv.Store.set_current_backend("bokeh")
        return Map(explorer, bounds)
    finally:
        if backend in hv.Store.renderers:
            hv.Store.set_current_backend(backend)


class Map(Viewer):
    """Draw the explorer's layers over its basemap, and keep the viewport they read.

    The view follows the viewport, layer settings and basemap.
    The polygon tool records drawn regions in `drawing`.
    """

    def __init__(self, explorer: Explorer, bounds: BoundingBox) -> None:
        """Frame the original layers and tables of the explorer."""
        super().__init__()
        self._explorer = explorer
        self._layer_watchers = {}
        self._reading: dict[RasterLayer, list[PixelRead]] = {}
        self._drawn_at = 0.0

        # Distinct events also invalidate HoloViews nested plot caches.
        self._refresh = Counter()

        # Drawn regions live in a fixed overlay, above the data in Bokeh.
        self._regions = gv.Polygons([], crs=gv.tile_sources.OSM.crs).opts(
            color=REGION_COLOR,
            line_color=REGION_COLOR,
            fill_alpha=0.1,
            line_width=2,
            backend_opts={"glyph_renderer.level": "overlay"},
            apply_ranges=False,
            backend="bokeh",
        )
        self.drawing = PolyDraw(
            source=self._regions,
            show_vertices=True,
            vertex_style={"color": REGION_COLOR, "size": 7},
            tooltip=REGION_TOOLTIP,
        )

        # A framing requested by `zoom`, applied on the next redraw.
        self._extent = None
        # The last plot size in pixels, to keep the map's aspect on resize.
        self._shape = None

        extent = frame_bbox(bounds)
        self._anchor = gv.Points(
            [(extent.left, extent.bottom), (extent.right, extent.top)],
            crs=gv.tile_sources.OSM.crs,
        ).opts(alpha=0, size=0, backend="bokeh")
        self.ranges = RangeXY(
            source=self._anchor,
            x_range=(extent.left, extent.right),
            y_range=(extent.bottom, extent.top),
        )
        self.ranges.add_subscriber(self._navigate)

        self.size = PlotSize(source=self._anchor)
        self.size.add_subscriber(self._resize)

        self.pane = pn.ui.HoloViews(
            self._overlay(), backend="bokeh", sizing_mode="stretch_both", margin=0
        )
        self._subscriptions = [
            explorer.param.watch(self._follow_layers, "layers"),
            explorer.param.watch(self.redraw, "basemap"),
        ]
        self._follow_layers()

    def _overlay(self):
        """Keep one map and drawing tool while the visible layers change."""
        layers = hv.DynamicMap(
            Callable(self._draw, memoize=False),
            streams=[self._refresh],
        )

        # HoloViews links drawing tools by overlay position. Keep the source
        # outside the changing raster stack so a new image cannot inherit it.
        overlay = self._regions * layers
        return overlay.opts(
            hv.opts.Overlay(
                projection=gv.tile_sources.OSM.crs,
                responsive=True,
                height=None,
                xlim=self.ranges.x_range,
                ylim=self.ranges.y_range,
                xaxis=None,
                yaxis=None,
                show_legend=False,
                active_tools=["pan", "wheel_zoom"],
                hooks=[
                    scope_hover,
                    self._apply_framing,
                    self._configure_figure,
                ],
                backend="bokeh",
            )
        )

    def _follow_layers(self, *_):
        for layer in list(self._layer_watchers):
            if layer not in self._explorer.layers:
                layer.param.unwatch(self._layer_watchers.pop(layer))
                self._reading.pop(layer, None)

        for layer in self._explorer.layers:
            if layer not in self._layer_watchers:
                self._layer_watchers[layer] = layer.param.watch(
                    self.redraw, list(layer.draw_params)
                )

        self.redraw()

    def redraw(self, *_) -> None:
        """Request a map update without replacing its streams or pane."""
        # Table clicks can run in a Bokeh worker while PlotSize runs on the
        # server loop. Keep every HoloViews frame on the same locked loop so
        # overlapping updates cannot leave the browser's render hold enabled.
        pn.state.execute(self._redraw, schedule=True)

    def _redraw(self) -> None:
        if not self._explorer.is_closed:
            self._refresh.event()

    def _start_reads(self, view: GeoBox | None) -> None:
        """Read the pixels the visible rasters lack, without blocking the page.

        A raster reads a few blocks at a time. Each read is planned for the
        newest view, so the map drops the rest of a view it has left.
        """
        for raster in self._explorer.visible_rasters():
            reading = self._reading.setdefault(raster, [])
            while len(reading) < MAX_READS:
                read = raster.plan_read(view, reading)
                if read is None:
                    break
                reading.append(read)
                pn.state.execute(partial(self._read, raster, read))
            raster.loading = bool(reading)

    async def _read(self, raster: RasterLayer, read: PixelRead) -> None:
        try:
            parts = await asyncio.to_thread(raster.read_pixels, read)
        except Exception:
            pn.state.execute(partial(self._finish_read, raster, read), schedule=True)
            if raster.is_current(read):
                raise
            # The data changed halfway through, and the redraw reads it again.
            return
        pn.state.execute(partial(self._finish_read, raster, read, parts), schedule=True)

    def _finish_read(
        self,
        raster: RasterLayer,
        read: PixelRead,
        parts: dict[Part, np.ndarray] | None = None,
    ) -> None:
        """Draw the pixels and read on. After an error, wait for the next change."""
        if self._explorer.is_closed:
            return

        reading = self._reading.get(raster, [])
        if read in reading:
            reading.remove(read)
        raster.loading = bool(reading)
        if parts is not None:
            raster.store_pixels(read, parts)
        elif raster.is_current(read):
            raster.drop_started()
            return

        # Each redraw sends the whole image to the page. Skip one that would only
        # add margin nobody sees yet, or that follows another within the interval.
        view = self._view()
        if view is not None and raster in self._explorer.visible_rasters():
            self._start_reads(view)
            is_recent = time.monotonic() - self._drawn_at < REDRAW_INTERVAL
            if reading and (
                raster.covers_view(view) or (is_recent and raster.lacks_pixels(view))
            ):
                return
        self._redraw()

    def __panel__(self):
        return self.pane

    @property
    def drawn_polygons(self) -> list[shapely.Geometry]:
        """Return completed polygons on this map in Web Mercator metres."""
        polygons = []
        for polygon in cast("list[gv.Polygons]", self.drawing.element.split()):
            # A polygon still being drawn can hold fewer than three corners.
            shape = polygon.geom()
            if shape.area > 0:
                polygons.append(shape)

        return polygons

    def zoom(self, bbox: BoundingBox) -> None:
        """Frame `bbox`, in Web Mercator metres, keeping the map's aspect."""
        self._frame_extent(frame_bbox(bbox))
        self.redraw()

    def snapshot(self) -> hv.Overlay:
        """Freeze the current view without live streams or drawing tools."""
        assert self.ranges.x_range is not None and self.ranges.y_range is not None
        left, right = self.ranges.x_range
        bottom, top = self.ranges.y_range

        plot = self._draw(read_pixels=True)

        # The invisible anchor carries the live viewport streams. Detach every
        # element so rendering the snapshot cannot subscribe to this map.
        snapshot = cast(
            "hv.Overlay",
            plot.map(lambda element: element.clone(link=False), hv.Element),
        )
        height = self._explorer.pixel_height
        # A standalone map has no Python resize callback to adjust its ranges.
        # Fix the frame's aspect to the captured extent instead.
        snapshot.opts(
            clone=False,
            projection=gv.tile_sources.OSM.crs,
            xlim=self.ranges.x_range,
            ylim=self.ranges.y_range,
            xaxis=None,
            yaxis=None,
            show_legend=False,
            responsive=False,
            width=None,
            height=None,
            frame_width=max(1, round(height * (right - left) / (top - bottom))),
            frame_height=height,
            hooks=[scope_hover, set_map_aspect],
            tools=["hover"],
            active_tools=["pan", "wheel_zoom"],
            backend="bokeh",
        )
        return snapshot

    def _view(self):
        x_range, y_range = self.ranges.x_range, self.ranges.y_range
        if (
            x_range is None
            or y_range is None
            or not (is_known_range(x_range) and is_known_range(y_range))
        ):
            return None
        shape = DEFAULT_VIEW_SHAPE
        if self.size.width and self.size.height:
            shape = (self.size.height, self.size.width)
        return create_view(x_range, y_range, shape)

    def _navigate(self, **_):
        """Let Bokeh move existing glyphs until a visible layer needs new pixels."""
        explorer = self._explorer
        view = self._view()
        if view is None:
            return
        if any(not layer.covers_view(view) for layer in explorer.visible_rasters()):
            self.redraw()
        elif any(
            isinstance(layer, VectorLayer) and layer.visible and layer.uses_datashader
            for layer in explorer.layers
        ):
            self.redraw()

    def _draw(self, *, read_pixels: bool = False, **_: Any) -> hv.Overlay:
        # Keep the navigation streams on the first element of the dynamic map.
        explorer = self._explorer
        plot: Any = hv.Overlay([self._anchor])
        view = self._view()

        # A script has no event loop to finish a background read.
        read_pixels = read_pixels or not has_event_loop()
        if not read_pixels:
            self._start_reads(view)
            self._drawn_at = time.monotonic()
        for raster in explorer.visible_rasters():
            drawn = raster.draw(view) if read_pixels else raster.draw_loaded(view)
            plot = plot * drawn

        # Every vector the map can show is drawn from the first render, its
        # unselected rows empty and a hidden layer invisible, so the glyphs stay
        # the same; a notebook may not draw glyphs added to a live map.
        vectors = []
        for layer in explorer.added_layers:
            if isinstance(layer, VectorLayer):
                vectors.append(layer)
        for table in explorer.tables.values():
            if table.footprints is not None:
                vectors.append(table.footprints)
        for layer in vectors:
            plot = plot * layer.draw(view)
        basemap = BASEMAPS[explorer.basemap]
        if basemap is not None:
            tile, max_zoom = basemap
            # Background tiles have no data extent to contribute to the viewport.
            plot = plot * tile.opts(
                max_zoom=max_zoom, apply_ranges=False, clone=True, backend="bokeh"
            )
        return plot

    def _configure_figure(self, plot, _):
        # Runs on every redraw; only a new figure is set up, so later redraws
        # keep what was drawn and the toolbar choices made since.
        figure = plot.state
        # HoloViews recomputes sizing_mode on refresh. Keep the live figure
        # stretched to its pane in both dimensions, including after PlotSize.
        figure.sizing_mode = self.pane.sizing_mode
        # Bokeh keeps metres square by widening the ranges. HoloViews'
        # data_aspect instead resizes the figure, first to thousands of pixels
        # tall; tiles fetched for that never draw, so the page never idles.
        # HoloViews resets it on each redraw.
        set_map_aspect(plot, _)
        if any(isinstance(item, Label) for item in figure.center):
            return
        # Hover starts off; the toolbar's hover button turns it on.
        figure.toolbar.active_inspect = None
        add_cursor_coordinates(figure)

    def _resize(self, width=None, height=None, **_):
        if not width or not height or self._shape == (width, height):
            return
        assert self.ranges.x_range is not None
        assert self.ranges.y_range is not None
        left, right = self.ranges.x_range
        bottom, top = self.ranges.y_range
        if self._shape is not None:
            center = (left + right) / 2
            half_width = (top - bottom) * width / height / 2
            left, right = center - half_width, center + half_width
        self._shape = (width, height)
        self._frame_extent(BoundingBox(left, bottom, right, top, crs="EPSG:3857"))
        self.redraw()

    def _frame_extent(self, extent: BoundingBox) -> None:
        # Widen the extent to the plot's aspect, so it shows whole.
        width, height = self.size.width, self.size.height
        if width and height:
            ratio = width / height
            if extent.span_x / extent.span_y < ratio:
                extent = extent.buffered((extent.span_y * ratio - extent.span_x) / 2, 0)
            else:
                extent = extent.buffered(0, (extent.span_x / ratio - extent.span_y) / 2)
        self._extent = extent
        self.ranges.update(
            x_range=(extent.left, extent.right), y_range=(extent.bottom, extent.top)
        )

    def _apply_framing(self, plot, _):
        # RangeXY reports navigation; emitting it does not move a drawn map.
        # Use the public Bokeh ranges only for an explicit framing request.
        if self._extent is None:
            return
        extent = self._extent
        plot.state.x_range.update(start=extent.left, end=extent.right)
        plot.state.y_range.update(start=extent.bottom, end=extent.top)
        self._extent = None

    def release(self) -> None:
        """Detach the resize, drawing and redraw callbacks."""
        unwatch_all(self._subscriptions)

        for layer, watcher in self._layer_watchers.items():
            layer.param.unwatch(watcher)
        self._layer_watchers.clear()
        self._reading.clear()

        self._refresh.clear()
        self.ranges.clear()
        self.size.clear()
        self.drawing.clear()
