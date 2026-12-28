"""Workspace hierarchy, layer actions and display settings."""

from __future__ import annotations

from itertools import count
from typing import TYPE_CHECKING

import panel as pn
from panel.viewable import Viewer

from geosave.geodata.vector.utils.time import parse_timespans

from ..layers.catalog_groups import collection_id
from ..layers.group import RasterGroup
from ..layers.layer import Layer
from ..layers.raster import RasterLayer
from ..layers.vector import VectorLayer
from ..subscriptions import unwatch_all
from .controls import layer_settings
from .tree import LayerTree

if TYPE_CHECKING:
    from ..explorer import Explorer


class LayerList(Viewer):
    """Show only loaded layers. The data panel owns catalog selection."""

    def __init__(self, explorer: Explorer) -> None:
        super().__init__()
        self._explorer = explorer
        self.tree = LayerTree(self._act, has_tables=bool(explorer.tables))
        self._vector_tables = {
            table.footprints: key
            for key, table in explorer.tables.items()
            if table.footprints is not None
        }
        self._layer_watchers = {}
        self._settings = {}
        self._ids = {}
        self._sequence = count()
        self._subscriptions = [
            explorer.param.watch(self._follow_layers, "layers"),
            explorer.param.watch(
                self._follow_selection, ["active_layer", "inspected_row"]
            ),
        ]
        self._follow_layers()

    def __panel__(self):
        return self.tree

    def settings(self, layer: Layer | None):
        """Keep a layer’s controls alive while another layer is selected."""
        if layer is None:
            return pn.ui.Column(margin=0)
        if layer not in self._settings:
            self._settings[layer] = layer_settings(self._explorer, layer)
        return self._settings[layer]

    def _follow_layers(self, *_):
        layers = set(self._explorer.layers)
        for layer in self._layer_watchers.keys() - layers:
            layer.param.unwatch(self._layer_watchers.pop(layer))
            del self._ids[layer]
            self._settings.pop(layer, None)
        for layer in layers - self._layer_watchers.keys():
            if isinstance(layer, RasterGroup):
                # Keep the disclosure open as the table changes group membership.
                self._ids[layer] = str((layer.catalog, collection_id(layer.sources)))
            else:
                self._ids[layer] = str(next(self._sequence))
            self._layer_watchers[layer] = layer.param.watch(
                self._update_entries, list(layer.summary_params)
            )
        self._update_entries()
        self._follow_selection()

    def _follow_selection(self, *_):
        self.tree.current = self._ids.get(self._explorer.active_layer, "")
        self.tree.inspected = list(self._explorer.inspected_row or ())

    def _update_entries(self, *_):
        # Source identity survives renames, filtering and changes in drawing order.
        tables = self._explorer.tables
        rasters, vectors = [], []
        for label, layer in self._explorer.layers_by_label.items():
            entry: dict = dict(
                id=self._ids[layer],
                label=label,
                name=layer.name,
                icon=layer.icon,
                visible=layer.visible,
                summary="Loading…"
                if isinstance(layer, RasterLayer) and layer.loading
                else layer.summary,
            )
            if isinstance(layer, VectorLayer) and layer in self._vector_tables:
                table = tables[self._vector_tables[layer]]
                entry["table"] = table.label
                # The tree previews the checked features. Use the paged table
                # for large selections instead of adding every row to the DOM.
                rows = sorted(set(layer.footprint_rows).intersection(layer.shown_rows))
                entry["members"] = [
                    dict(row=row, label=layer.feature_name(row), icon=layer.icon)
                    for row in rows[: table.page_size]
                ]
                entry["more"] = len(rows) > len(entry["members"])
            if isinstance(layer, RasterGroup):
                entry["table"] = layer.catalog
                entry["analysis"] = layer.analysis_kind
                starts, ends = parse_timespans(layer.sources)
                members = []
                for obs in layer.observations:
                    for row in obs.rows:
                        start, end = starts.at[row], ends.at[row]
                        period = str(start) if start == end else f"{start} – {end}"
                        members.append(
                            dict(
                                row=int(row),
                                icon="grid_on",
                                label=str(layer.sources.at[row, "id"]),
                                time=f"{period} UTC",
                                enabled=row not in layer.excluded,
                            )
                        )
                entry["members"] = members
            if isinstance(layer, VectorLayer):
                vectors.append(entry)
            else:
                rasters.append(entry)
        self.tree.layers = [*reversed(vectors), *reversed(rasters)]

    def _act(self, msg: dict):
        explorer = self._explorer
        if explorer.is_closed:
            return
        action = msg["action"]
        layers = {key: layer for layer, key in self._ids.items()}
        layer = layers.get(msg["id"])
        if layer is None:
            return
        if action == "select":
            explorer.select_layer(layer)
        elif action == "rename" and msg["name"].strip():
            layer.name = msg["name"].strip()
        elif action == "visibility":
            layer.visible = not layer.visible
        elif action == "zoom":
            explorer.zoom(layer.bbox)
        elif action == "remove":
            explorer.remove(layer)
        elif isinstance(layer, RasterGroup) or layer in self._vector_tables:
            label = (
                layer.catalog
                if isinstance(layer, RasterGroup)
                else self._vector_tables[layer]
            )
            if action == "table":
                explorer.page.footer.show_table(label)
            elif action == "inspect":
                explorer.inspect_row(label, msg["row"])
            elif action == "locate":
                row = msg["row"]
                if isinstance(layer, RasterGroup):
                    if row not in layer.sources.index:
                        return
                    explorer.active_layer = layer
                    layer.show_source(row)
                explorer.tables[label].zoom_to_row(row)
            elif isinstance(layer, RasterGroup):
                if action == "series":
                    explorer.page.analysis.show(layer)
                elif action == "source":
                    row = msg["row"]
                    layer.include_source(row, row in layer.excluded)

    def release(self):
        """Detach the tree even if Panel has already destroyed its document."""
        unwatch_all(self._subscriptions)
        for layer, watcher in self._layer_watchers.items():
            layer.param.unwatch(watcher)
        self._layer_watchers.clear()
        self._ids.clear()
        self._settings.clear()
