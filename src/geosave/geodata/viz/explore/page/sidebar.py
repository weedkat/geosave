"""The explorer's sidebar: the layer list, and the selected layer's style and info."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import panel as pn
import param
from panel.viewable import Viewer

from ..layers.layer import Layer
from ..layers.raster import RasterLayer
from ..layers.vector import VectorLayer
from ..subscriptions import unwatch_all
from .controls import create_controls
from .legend import format_info, format_legend
from .theme import MATERIAL_STYLESHEET, MENU_STYLE

if TYPE_CHECKING:
    from ..explorer import Explorer

# Tallest the layer list grows before it scrolls, in pixels.
LIST_HEIGHT = 240

# Space above each tab's content; its widgets keep their own margins.
TAB_CONTENT = {"margin": (8, 0, 0, 0), "sizing_mode": "stretch_width"}


class LayerList(Viewer):
    """List the explorer's layers, the topmost first; choosing one selects it.

    Each entry shows the layer's kind by its icon and its summary, and
    toggles, frames or removes it.
    """

    def __init__(self, explorer: Explorer) -> None:
        """List the layers of `explorer`."""
        super().__init__()
        self._explorer = explorer
        self._layer_watchers = {}
        self._layers_by_label: dict[str, Layer] = {}
        self._menu = pn.ui.MenuList(
            items=[], dense=True, sizing_mode="stretch_width", sx=MENU_STYLE
        )
        self._actions = {
            "Visibility": self._toggle_layer,
            "Zoom to layer": self._zoom_to_layer,
            "Remove layer": self._remove_layer,
        }
        for action, callback in self._actions.items():
            self._menu.on_action(action, callback)

        self._subscriptions = [
            self._menu.param.watch(self._select_layer, "value"),
            explorer.param.watch(self._follow_layers, "layers"),
            explorer.param.watch(self._follow_selection, "active_layer"),
            explorer.comparison.param.watch(self._update_entries, "pair"),
        ]
        self._follow_layers()

    def __panel__(self):
        return pn.ui.Column(
            self._menu, max_height=LIST_HEIGHT, scroll=True, sizing_mode="stretch_width"
        )

    def _follow_layers(self, *_):
        layers = set(self._explorer.layers)
        for layer in self._layer_watchers.keys() - layers:
            layer.param.unwatch(self._layer_watchers.pop(layer))
        for layer in layers - self._layer_watchers.keys():
            self._layer_watchers[layer] = layer.param.watch(
                self._update_entries, list(layer.summary_params)
            )
        self._update_entries()

    def _update_entries(self, *_):
        # Notebooks return copies of entries. Resolve clicks by the same unique
        # labels that built the menu, keeping the layer objects in Python.
        self._layers_by_label = self._explorer.layers_by_label

        # The map draws rasters, then vectors. List the topmost first.
        rasters = []
        vectors = []
        for label, layer in self._layers_by_label.items():
            if isinstance(layer, VectorLayer):
                vectors.append((label, layer))
            else:
                rasters.append((label, layer))

        pair = self._explorer.comparison.pair
        sides = {pair[0]: "Left", pair[1]: "Right"} if pair else {}
        entries = []
        for label, layer in [*reversed(vectors), *reversed(rasters)]:
            summary = layer.summary
            if layer in sides:
                if isinstance(layer, RasterLayer) and layer.time is not None:
                    summary = np.datetime_as_string(layer.time, unit="auto")
                summary = f"{sides[layer]} · {summary}"

            entries.append(
                {
                    "label": label,
                    "icon": layer.icon,
                    "secondary": summary,
                    "tooltip": label,
                    "actions": [
                        {
                            "label": "Visibility",
                            "action": "Visibility",
                            "icon": "visibility" if layer.visible else "visibility_off",
                            "inline": True,
                        },
                        {
                            "label": "Zoom to layer",
                            "icon": "zoom_in_map",
                            "inline": True,
                        },
                        {"label": "Remove layer", "icon": "delete_outline"},
                    ],
                }
            )
        self._menu.items = entries
        self._follow_selection()

    def _follow_selection(self, *_):
        for position, entry in enumerate(self._menu.items):
            if self._layers_by_label[entry["label"]] is self._explorer.active_layer:
                self._menu.param.update(active=(position,), value=entry)
                return
        self._menu.active = None

    def _select_layer(self, event):
        layer = self._layers_by_label.get(event.new["label"]) if event.new else None
        if layer is not None and self._explorer.active_layer is not layer:
            self._explorer.active_layer = layer

    def _toggle_layer(self, entry):
        layer = self._layers_by_label.get(entry["label"])
        if layer is not None:
            layer.visible = not layer.visible

    def _zoom_to_layer(self, entry):
        layer = self._layers_by_label.get(entry["label"])
        if layer is not None:
            self._explorer.zoom(layer.bbox)

    def _remove_layer(self, entry):
        layer = self._layers_by_label.get(entry["label"])
        if layer is not None:
            self._explorer.remove(layer)

    def release(self):
        """Detach navigation from the explorer and its layers."""
        for action, callback in self._actions.items():
            self._menu.remove_on_action(action, callback)
        self._actions.clear()

        unwatch_all(self._subscriptions)

        for layer, watcher in self._layer_watchers.items():
            layer.param.unwatch(watcher)
        self._layer_watchers.clear()

        self._layers_by_label = {}


class LayerDetails(Viewer):
    """Show the selected layer's style widgets and legend, and its info.

    Each layer's widgets are built once and kept, so switching layers neither
    rebuilds nor leaks them.
    """

    layer = param.ClassSelector(class_=Layer, allow_None=True, allow_refs=True)

    def __init__(self, explorer: Explorer) -> None:
        """Follow the selected layer."""
        self._explorer = explorer
        self._styles = {}
        self._empty = pn.ui.Column()
        super().__init__(layer=explorer.param.active_layer)
        self._watcher = explorer.param.watch(self._prune_styles, "layers")
        self._layout = pn.ui.Tabs(
            ("Style", pn.ui.Column(self.view_style, **TAB_CONTENT)),
            (
                "Info",
                pn.ui.Column(
                    pn.ui.HTML(
                        self.view_info,
                        sizing_mode="stretch_width",
                        stylesheets=[MATERIAL_STYLESHEET],
                    ),
                    **TAB_CONTENT,
                ),
            ),
            sizing_mode="stretch_width",
        )

    def __panel__(self):
        return self._layout

    @param.depends("layer")
    def view_style(self):
        """Return the selected layer's existing controls and legend."""
        layer = self.layer
        if layer is None:
            return self._empty

        if layer not in self._styles:
            dependencies = [layer.param[name] for name in layer.legend_params]
            legend = pn.ui.HTML(
                pn.bind(format_legend, layer, *dependencies),
                sizing_mode="stretch_width",
                stylesheets=[MATERIAL_STYLESHEET],
            )
            self._styles[layer] = pn.ui.Column(
                *create_controls(layer),
                legend,
                sizing_mode="stretch_width",
            )
        return self._styles[layer]

    @param.depends("layer")
    def view_info(self) -> str:
        """Return the selected layer's metadata."""
        return "" if self.layer is None else format_info(self.layer.get_info())

    def _prune_styles(self, event):
        # Clearing a selection hides the footprints. The table still owns the
        # layer and its bound widgets, which the next selection reuses.
        retained = set(event.new)
        retained.update(table.footprints for table in self._explorer.tables.values())
        for layer in self._styles.keys() - retained:
            del self._styles[layer]

    def release(self) -> None:
        """Detach references and custom subscriptions without updating destroyed UI."""
        self._explorer.param.unwatch(self._watcher)
        # Assigning a plain value detaches the Param reference. Suppress display
        # events because a server session may already have destroyed its models.
        with param.discard_events(self):
            self.layer = None
        self._styles.clear()
