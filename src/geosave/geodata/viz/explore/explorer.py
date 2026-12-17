"""Coordinate layers, map navigation and browser sessions for one Explorer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import geopandas as gpd
import holoviews as hv
import panel as pn
import param
import shapely
from odc.geo.geom import BoundingBox, Geometry, bbox_union
from panel.viewable import Viewer

from .layers.layer import Layer
from .layers.raster import RasterLayer
from .layers.vector import VectorLayer
from .page.layout import ExplorerPage, create_page
from .page.map import BASEMAPS, Map, create_map
from .page.table import AttributeTable
from .server import serve_explorer, stop_explorer
from .subscriptions import unwatch_all


class Explorer(Viewer):
    """Explore rasters, vectors and catalogs on an interactive map.

    The Explorer tracks which layers are present, selected and visible.
    Each raster owns its date and display settings. The catalog commits a
    layer per checked collection. Inspecting an Item leaves those layers alone.

    A map is created on first use. Displaying the Explorer also builds its
    sidebar and footer. Each browser session gets an independent copy.
    """

    # Explicitly added layers precede any selected footprints and catalog rasters.
    added_layers = param.List(default=[], item_type=Layer, precedence=-1)
    layers = param.List(default=[], item_type=Layer, precedence=-1)
    active_layer = param.ClassSelector(class_=Layer, allow_None=True, precedence=-1)
    inspected_row = param.Tuple(default=None, length=2, allow_None=True, precedence=-1)
    basemap = param.Selector(default="Light", objects=list(BASEMAPS))

    def __init__(
        self,
        *,
        layers: Sequence[Layer] = (),
        tables: Mapping[str, gpd.GeoDataFrame] | None = None,
        catalogs: Mapping[str, gpd.GeoDataFrame] | None = None,
        basemap: str | None = None,
        height: float = 1.0,
    ) -> None:
        """Show configured layers and independently browsable tables.

        Args:
            layers: RasterLayer or VectorLayer objects displayed immediately.
            tables: Named GeoDataFrames. No rows are selected initially;
                selecting rows displays their footprints.
            catalogs: Named STAC Item tables. Checked rows in each table form
                one raster group per collection. The group starts with daily
                composites. Use `tables` for Item footprints.
            basemap: Basemap name; None uses Light.
            height: Fraction of the notebook output height, up to 1 (default).
                Larger values specify pixels. Drag the bottom edge to resize.
                Served pages fill the browser.

        Raises:
            ValueError: Nothing is given to show, or two tables share a name.
            TypeError: A supplied layer is not a Layer.
            VectorValidationError: A catalog's rows are not STAC Items.
        """
        tables = tables or {}
        catalogs = catalogs or {}

        if not layers and not tables and not catalogs:
            raise ValueError("an explorer needs layers, tables or catalogs")

        repeated = tables.keys() & catalogs.keys()
        if repeated:
            raise ValueError(f"table names must be unique: {sorted(repeated)}")

        if any(not isinstance(layer, Layer) for layer in layers):
            raise TypeError("layers must contain RasterLayer or VectorLayer objects")

        super().__init__(basemap=basemap or "Light", added_layers=list(layers))
        self.tables: dict[str, AttributeTable] = {}

        if height <= 0:
            raise ValueError("height must be positive")
        self.height = height
        self._map: Map | None = None
        self._page: ExplorerPage | None = None
        self._initial_tab = len(tables) if catalogs else 0

        self.server = None
        self.port: int | None = None
        self.is_closed = False
        self._sessions: list[Explorer] = []

        self._subscriptions = [
            self.param.watch(self._sync_layers, "added_layers"),
        ]

        for name, frame in {**tables, **catalogs}.items():
            table = AttributeTable(
                frame, name=name, explorer=self, is_catalog=name in catalogs
            )
            self.tables[name] = table
            if table.catalog is not None:
                watcher = table.catalog.param.watch(self._sync_layers, "groups")
            else:
                watcher = table.param.watch(self._sync_layers, "selection")
            self._subscriptions.append(watcher)

        # Remember the extent even if every layer is removed before display.
        bounds = [layer.bbox for layer in self.added_layers]
        bounds.extend(table.bbox for table in self.tables.values())
        self._initial_bounds = bbox_union(bounds)

        self._sync_layers()

    # Display and navigation

    @property
    def pixel_height(self) -> int:
        """Use the standard export height when there is no fixed pixel size."""
        return round(self.height) if self.height > 1 else 720

    def __panel__(self) -> pn.viewable.Viewable:
        return self.page.view

    @property
    def page(self) -> ExplorerPage:
        """Build the layout and controls on first display."""
        if self.is_closed:
            raise RuntimeError("cannot display a closed explorer")

        if self._page is None:
            self._page = create_page(self, self._initial_tab)

        return self._page

    @property
    def map(self) -> Map:
        """Create the live map on first display, navigation or snapshot."""
        if self.is_closed:
            raise RuntimeError("cannot draw a closed explorer")

        if self._map is None:
            self._map = create_map(self, self._initial_bounds)

        return self._map

    def zoom(self, bbox: BoundingBox) -> None:
        """Frame a layer without changing its display settings."""
        self.map.zoom(bbox)

    def snapshot(self) -> hv.Overlay:
        """Capture the current map as a standalone HoloViews overlay.

        Captures each visible layer's date, style and viewport. Reading
        uncached pixels computes them. Pan and zoom remain available after
        HTML export, but cannot load new pixels. Basemap tiles need network
        access; sidebar controls, tables and region drawings are not included.

        Returns:
            Detached map, usable after this Explorer is changed or closed.

        Raises:
            RuntimeError: This Explorer has been closed.

        Examples:
            >>> snapshot = viewer.snapshot()
            >>> hv.save(snapshot, "map.html", backend="bokeh", resources="inline")
        """
        if self.is_closed:
            raise RuntimeError("cannot capture a closed explorer")

        return self.map.snapshot()

    def fit_visible(self) -> None:
        """Frame the rasters and vectors currently drawn on the map."""
        bounds = [layer.bbox for layer in self.visible_rasters()]
        for layer in self.layers:
            if isinstance(layer, VectorLayer) and layer.visible:
                bounds.append(layer.bbox)

        if bounds:
            self.zoom(bbox_union(bounds))

    @property
    def drawn_geometry(self) -> Geometry | None:
        """Combine the polygons drawn on the map into one geometry.

        Returns:
            Union of the drawn polygons in EPSG:4326, or None when none is drawn.

        Examples:
            >>> geometry = explorer.drawn_geometry
            >>> region = gs.GeoRegion.from_geometry(geometry, timespan="2025-06")
            >>> catalog = client.search(query.set_region(region))
            >>> scene.gs.crop(geometry)
        """
        polygons = []
        for explorer in [self, *self._sessions]:
            if explorer._map is not None:
                polygons.extend(explorer._map.drawn_polygons)

        if not polygons:
            return None

        drawn = Geometry(shapely.union_all(polygons), crs="EPSG:3857")
        return drawn.to_crs("EPSG:4326")

    # Layer membership and selection

    def add(self, *layers: Layer) -> None:
        """Add configured layers to the map."""
        if any(not isinstance(layer, Layer) for layer in layers):
            raise TypeError("add expects Layer objects")

        self.added_layers = [*self.added_layers, *layers]

    def remove(self, layer: Layer) -> None:
        """Remove a layer; removing a group unchecks its catalog rows."""
        if layer in self.added_layers:
            self.added_layers = [
                source for source in self.added_layers if source is not layer
            ]
            return

        for table in self.tables.values():
            if layer is table.footprints:
                table.replace_checks([])
                return

            if table.catalog is not None:
                for group in table.catalog.groups.values():
                    if group.layer is layer:
                        table.replace_checks(
                            [row for row in table.selection if row not in group.rows]
                        )
                        return

    def inspect_row(self, table: str, row: int) -> None:
        """Inspect a feature or STAC Item without loading pixels or moving the map.

        Args:
            table: Name of a table in this Explorer.
            row: Position in the original table before sorting or filtering.

        Raises:
            ValueError: The named table does not exist.
            IndexError: The position is outside the table.
        """
        source = self.tables.get(table)
        if source is None:
            raise ValueError(f"Unknown table: {table!r}")
        if row not in source.source_frame.index:
            raise IndexError(f"No row {row} in {table!r}")
        target = (table, row)
        if self.inspected_row == target:
            self.param.trigger("inspected_row")
        else:
            self.inspected_row = target

    def select_layer(self, layer: Layer) -> None:
        """Make a workspace layer the target of both settings and inspection.

        Args:
            layer: A layer currently in the workspace.

        Raises:
            ValueError: The layer is not in this Explorer.
        """
        if layer not in self.layers:
            raise ValueError("Select a layer in this Explorer.")
        self.param.update(inspected_row=None, active_layer=layer)

    @property
    def layers_by_label(self) -> dict[str, Layer]:
        """Return the layers by a unique label: the name, numbered when repeated."""
        layers_by_label = {}
        for layer in self.layers:
            label = layer.name
            suffix = 2
            while label in layers_by_label:
                label = f"{layer.name} ({suffix})"
                suffix += 1
            layers_by_label[label] = layer

        return layers_by_label

    def _sync_layers(self, event=None) -> None:
        """Reconcile explicit layers and table selections in display order."""
        layers = list(self.added_layers)
        for table in self.tables.values():
            if table.footprints is not None and table.selection:
                layers.append(table.footprints)
            if table.catalog is not None:
                layers.extend(group.layer for group in table.catalog.groups.values())

        for layer in set(self.layers) - set(layers):
            if isinstance(layer, RasterLayer):
                layer.clear_cache()

        active = self.active_layer
        if event is not None and event.name == "groups":
            # Follow the last newly checked Item, or the replacement for the
            # current collection when the user only unchecked Items.
            previous_rows = set()
            for key, previous in event.old.items():
                previous_rows.update(previous.rows)
                if previous.layer is active and key in event.new:
                    active = event.new[key].layer
            for row in reversed(event.obj.rows):
                if row not in previous_rows:
                    active = next(g.layer for g in event.new.values() if row in g.rows)
                    break

        if active not in layers:
            active = layers[0] if layers else None
        self.param.update(layers=layers, active_layer=active)

    @property
    def active_raster(self) -> RasterLayer | None:
        """Return the selected raster when it is visible on the map."""
        layer = self.active_layer
        if isinstance(layer, RasterLayer) and layer in self.visible_rasters():
            return layer

        return None

    def visible_rasters(self) -> list[RasterLayer]:
        """Return visible rasters in drawing order."""
        return [
            layer
            for layer in self.layers
            if isinstance(layer, RasterLayer) and layer.visible
        ]

    # Composition and independent copies

    def __mul__(self, other: Explorer | Layer) -> Explorer:
        """Compose independent layers and named tables into a new viewer."""
        if isinstance(other, Layer):
            copied = self.copy()
            copied.add(other.copy())
            return copied

        if not isinstance(other, Explorer):
            return NotImplemented

        overlap = self.tables.keys() & other.tables.keys()
        if overlap:
            raise ValueError(f"table names must be unique: {sorted(overlap)}")

        return self._compose(other)

    def _compose(self, other: Explorer | None = None) -> Explorer:
        """Build independent layers and tables over the same source data."""
        layers = list(self.added_layers)
        sources = self.tables.copy()
        if other is not None:
            layers.extend(other.added_layers)
            sources.update(other.tables)

        tables = {}
        catalogs = {}
        for name, table in sources.items():
            if table.is_catalog:
                catalogs[name] = table.source_frame
            else:
                tables[name] = table.source_frame

        viewer = Explorer(
            layers=[layer.copy() for layer in layers],
            tables=tables,
            catalogs=catalogs,
            basemap=self.basemap,
            height=self.height,
        )

        for name, table in sources.items():
            viewer.tables[name].copy_from(table)

        return viewer

    def copy(self) -> Explorer:
        """Copy presentation state without reopening any raster assets."""
        copied = self._compose()
        copies = dict(zip(self.layers, copied.layers, strict=True))

        if self.active_layer is not None:
            copied.active_layer = copies[self.active_layer]

        copied._initial_tab = (
            self._page.footer.active if self._page is not None else self._initial_tab
        )

        return copied

    # Serving and shutdown

    def serve(
        self,
        title: str | None = None,
        port: int = 5006,
        address: str | None = "localhost",
        websocket_origin: str | list[str] | None = None,
        threaded: bool | None = None,
        verbose: bool = True,
        open: bool = True,
        location: bool = True,
        **kwargs: Any,
    ):
        """Serve the explorer from a script, notebook, or Google Colab.

        Notebooks run the server in a background thread, so the cell stays
        free. Each browser session shows its own copy of this explorer, so
        later changes to this one do not reach an open page. Serving again on
        a port an explorer of this kernel serves, as rerunning the cell does,
        closes that explorer and replaces its server. Scripts block until
        interrupted. Colab displays the server through its port-proxy iframe.

        Args:
            title: Browser title.
            port: Local server port, default 5006.
            address: Listening address, default localhost.
            websocket_origin: Additional allowed browser origins (host:port).
            threaded: Override automatic notebook threading.
            verbose: Print the server address.
            open: Open a browser tab, or display an iframe in Colab.
            location: Include Panel's browser location component.
            **kwargs: Additional Panel server options.

        Returns:
            server (Server | StoppableThread): The Panel server or its background thread.
                Call `explorer.stop()` to stop serving.

        Raises:
            ValueError: `port` is outside 1-65535.
            OSError: Another program listens on `port`.

        Examples:
            >>> explorer = scene.gs.explore(rgb=("red", "green", "blue"))
            >>> server = explorer.serve(threaded=True, open=False)
            >>> explorer.stop()
        """
        return serve_explorer(
            self,
            title=title,
            port=port,
            address=address,
            websocket_origin=websocket_origin,
            threaded=threaded,
            verbose=verbose,
            open=open,
            location=location,
            **kwargs,
        )

    def _create_session(self) -> Explorer:
        """Give each browser its own widgets while sharing its drawings."""
        session = self.copy()
        self._sessions.append(session)

        def end_session(_):
            if session in self._sessions:
                self._sessions.remove(session)
                session._release()

        if pn.state.curdoc is not None:
            pn.state.on_session_destroyed(end_session)

        return session

    def stop(self) -> None:
        """Stop serving and keep the Explorer available for reuse."""
        stop_explorer(self)

    def close(self) -> None:
        """Stop serving, release resources and clear the live display."""
        if self.is_closed:
            return

        self.stop()

        # Only the live display can still be updated. Panel has already
        # destroyed the widgets when a browser session ends.
        self.param.update(inspected_row=None, active_layer=None)
        if self._page is not None:
            self._page.footer.clear()

        self._release()

        if self._map is not None:
            self._map.pane.object = None
            self._map = None

        self.added_layers = []
        self.layers = []

    def _release(self) -> None:
        """Detach callbacks without writing to a destroyed browser document."""
        self.is_closed = True

        for session in self._sessions:
            session._release()
        self._sessions.clear()

        if self._page is not None:
            self._page.release()
            self._page = None

        if self._map is not None:
            self._map.release()

        unwatch_all(self._subscriptions)

        for table in self.tables.values():
            table.release()
        self.tables.clear()

        for layer in self.layers:
            if isinstance(layer, RasterLayer):
                layer.clear_cache()
