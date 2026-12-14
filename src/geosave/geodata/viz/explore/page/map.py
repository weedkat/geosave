"""The explorer's map: its layers over a basemap, the viewport and map clicks."""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import geoviews as gv
import geoviews.plotting.bokeh  # noqa: F401 -- register the geographic Bokeh plots
import holoviews as hv
import panel as pn
import shapely
from bokeh.events import MouseMove
from bokeh.models import CustomJS, HoverTool, Image, Label, PolyDrawTool
from holoviews.core.spaces import Callable
from holoviews.streams import Counter, PlotSize, PolyDraw, RangeXY, SingleTap
from odc.geo.geom import BoundingBox
from panel.viewable import Viewer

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

BASEMAPS = {
    "Light": gv.tile_sources.EsriWorldLightGrayBase,
    "Dark": gv.tile_sources.EsriWorldDarkGrayBase,
    "Imagery": gv.tile_sources.EsriImagery,
    "OpenStreetMap": gv.tile_sources.OSM,
    "None": None,
}

# Keep Panel's two clipped maps at the full size allocated by the Page.
SWIPE_STYLE = """
.swipe-container {height: 100%; width: 100%; grid-template-rows: minmax(0, 1fr);}
.swipe-container .outer {min-width: 0; min-height: 0;}
:host(.single) .outer:first-child {clip-path: none !important;}
:host(.single) .outer:nth-child(2) {visibility: hidden;}
:host(.single) .slider {display: none;}
.swipe-container .slider {
  position: relative; cursor: ew-resize; box-shadow: 0 0 4px #0008;
}
.slider::after {
  content: "◀ ▶"; position: absolute; top: 50%; left: 50%;
  transform: translate(-50%, -50%); width: 38px; line-height: 38px;
  border-radius: 50%; background: white; color: #344054;
  text-align: center; font-size: 12px; box-shadow: 0 1px 5px #0006;
}
"""

# PolyDraw tracks a gesture on one canvas even when the data source is
# shared. While drawing, send both halves' pointers to the original canvas.
DRAW_ACROSS_SWIPE = """
let pointers
export default ({left, right}, tool) => {
    pointers?.abort()
    if (!tool.active) return

    const views = right.document.views_manager
    const source = views.find_one(right).canvas_view.events_el
    const target = views.find_one(left).canvas_view.events_el
    pointers = new AbortController()

    for (const type of ["pointerdown", "pointermove", "pointerup", "pointercancel"]) {
        source.addEventListener(type, event => {
            event.stopImmediatePropagation()
            target.dispatchEvent(new PointerEvent(type, event))
        }, {capture: true, signal: pointers.signal})
    }
}
"""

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


def create_map(explorer: Explorer, bounds: BoundingBox) -> Map:
    """Build the interactive map without changing the caller's plotting backend."""
    backend = hv.Store.current_backend

    # Registering GeoViews alone does not load the notebook resources.
    if not hv.extension._loaded:
        hv.extension("bokeh")

    try:
        hv.Store.set_current_backend("bokeh")
        return Map(explorer, bounds)
    finally:
        if backend in hv.Store.renderers:
            hv.Store.set_current_backend(backend)


class Map(Viewer):
    """Draw the explorer's layers over its basemap, and keep the viewport they read.

    The view redraws when the viewport, the explorer's layers, their settings,
    the basemap or the comparison change. The polygon tool draws the regions
    `drawing` holds; `tap` holds the last clicked point.
    """

    def __init__(self, explorer: Explorer, bounds: BoundingBox) -> None:
        """Frame the original layers and tables of the explorer."""
        super().__init__()
        self._explorer = explorer
        self._layer_watchers = {}
        self._figure = None

        # Distinct events also invalidate HoloViews nested plot caches.
        self._refresh = Counter()

        # Drawn regions live in a fixed overlay, above the data in Bokeh.
        self._regions = gv.Polygons([], crs=gv.tile_sources.OSM.crs).opts(
            color=REGION_COLOR,
            line_color=REGION_COLOR,
            fill_alpha=0.1,
            line_width=2,
            backend_opts={"glyph_renderer.level": "annotation"},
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
        self.tap = SingleTap(source=self._anchor)

        self.pane = pn.ui.HoloViews(
            self._overlay(0), backend="bokeh", sizing_mode="stretch_both", margin=0
        )
        self._right = pn.ui.HoloViews(
            backend="bokeh", sizing_mode="stretch_both", margin=0
        )

        comparison = explorer.comparison
        self.swipe = pn.ui.Swipe(
            self.pane,
            self._right,
            value=comparison.position,
            slider_width=4,
            slider_color="white",
            sizing_mode="stretch_both",
            margin=0,
            stylesheets=[SWIPE_STYLE],
        )
        self._subscriptions = [
            explorer.param.watch(self._follow_layers, "layers"),
            explorer.param.watch(self.redraw, "basemap"),
            comparison.param.watch(self._compare, "pair"),
            self.swipe.link(comparison, value="position", bidirectional=True),
        ]
        self._compare()
        self._follow_layers()

    def _overlay(self, side: int):
        """Share the map's viewport, gestures and refresh stream across both sides."""
        # The callback reads current settings. Passing layer objects as stream
        # arguments would retain the last comparison in the plot after close.
        layers = hv.DynamicMap(
            Callable(partial(self._draw, side=side), memoize=False),
            streams=[self.size, self._refresh],
        )

        # HoloViews links drawing tools by overlay position. Keep the source
        # outside the changing raster stack so a new image cannot inherit it.
        overlay = self._regions * layers if side == 0 else layers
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
                    self._set_up_figure if side == 0 else self._link_figures,
                ],
                backend="bokeh",
            )
        )

    def _compare(self, *_) -> None:
        """Create the second plot once so re-entering keeps the drawn regions."""
        if self._explorer.comparison.pair is None:
            self.swipe.css_classes = ["single"]
        else:
            self.swipe.css_classes = []
            if self._right.object is None:
                self._right.object = self._overlay(1)

        self.redraw()

    def _follow_layers(self, *_):
        for layer in list(self._layer_watchers):
            if layer not in self._explorer.layers:
                layer.param.unwatch(self._layer_watchers.pop(layer))

        for layer in self._explorer.layers:
            if layer not in self._layer_watchers:
                self._layer_watchers[layer] = layer.param.watch(
                    self.redraw, list(layer.draw_params)
                )

        self.redraw()

    def redraw(self, *_) -> None:
        """Request a map update without replacing its streams or pane."""
        if not self._explorer.is_closed:
            self._refresh.event()

    def __panel__(self):
        return self.swipe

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

        comparison = self._explorer.comparison
        split = None
        if comparison.pair:
            split = left + (right - left) * comparison.position / 100

        plot = self._draw(split=split)

        # The invisible anchor carries the live viewport streams. Detach every
        # element so rendering the snapshot cannot subscribe to this map.
        snapshot = cast(
            "hv.Overlay",
            plot.map(lambda element: element.clone(link=False), hv.Element),
        )
        height = self._explorer.height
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

    def _draw(
        self, *, side: int = 0, split: float | None = None, **_: Any
    ) -> hv.Overlay:
        # Keep the navigation streams on the first element of the dynamic map.
        explorer = self._explorer
        plot: Any = hv.Overlay([self._anchor])
        view = self._view()

        pair = explorer.comparison.pair
        if split is not None and pair:
            # Only snapshots cut pixels. The live divider clips two complete
            # maps in the browser without touching the raster data.
            left = pair[0].draw(view).values()[0]
            right = pair[1].draw(view).values()[0]
            if left.bounds.lbrt()[0] < split:
                plot = plot * left[:split, :]
            if right.bounds.lbrt()[2] > split:
                plot = plot * right[split:, :]
        elif pair:
            plot = plot * pair[side].draw(view)
        elif side == 1:
            return plot
        else:
            for raster in explorer.visible_rasters():
                plot = plot * raster.draw(view)

        # Every vector the map can show is drawn from the first render, its
        # unselected rows empty and a hidden layer invisible, so the glyphs stay
        # the same; a notebook may not draw glyphs added to a live map.
        vectors = []
        for layer in explorer.added_layers:
            if isinstance(layer, VectorLayer):
                vectors.append(layer)
        for table in explorer.tables.values():
            vectors.append(table.footprints)
        for layer in vectors:
            plot = plot * layer.draw(view)
        tile = BASEMAPS[explorer.basemap]
        if tile is not None:
            # Background tiles have no data extent to contribute to the viewport.
            plot = plot * tile.opts(apply_ranges=False, clone=True, backend="bokeh")
        return plot

    def _link_figures(self, plot, element):
        """Use the same geographic ranges and drawn polygons on both sides."""
        right = plot.state
        left = self._figure
        if left is not None and right.x_range is not left.x_range:
            right.x_range = left.x_range
            right.y_range = left.y_range
            drawing = left.select_one(PolyDrawTool)
            right.renderers.extend(drawing.renderers)
            right.renderers.append(drawing.vertex_renderer)
            right.add_tools(drawing)
            drawing.js_on_change(
                "change:active",
                CustomJS(
                    args={"left": left, "right": right},
                    code=DRAW_ACROSS_SWIPE,
                ),
            )

        self._configure_figure(plot, element)

    def _set_up_figure(self, plot, element):
        self._figure = plot.state
        self._configure_figure(plot, element)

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

        self._refresh.clear()
        self.ranges.clear()
        self.size.clear()
        self.tap.clear()
        self.drawing.clear()
