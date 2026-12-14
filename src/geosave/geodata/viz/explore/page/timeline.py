"""Play the active raster's acquisitions under the map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn
from panel.viewable import Viewer

from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    from ..explorer import Explorer


class Timeline(Viewer):
    """One player for the selected raster. Each raster keeps its own date."""

    def __init__(self, explorer: Explorer) -> None:
        super().__init__()
        self._explorer = explorer
        self.player = pn.ui.DiscretePlayer(
            # A player needs an option even when it starts hidden.
            options={"No dates": None},
            visible=False,
            interval=1000,
            show_loop_controls=False,
            visible_buttons=["first", "previous", "pause", "play", "next", "last"],
            sizing_mode="stretch_width",
        )
        self._links = []
        self._subscriptions = [
            explorer.param.watch(self._select_layer, "active_layer"),
            explorer.comparison.param.watch(self._select_layer, ["rasters", "pair"]),
        ]
        self._select_layer()

    def __panel__(self):
        return self.player

    def _select_layer(self, *changes) -> None:
        unwatch_all(self._links)
        explorer = self._explorer
        layer = explorer.active_raster
        if layer is None or len(layer.times) < 2:
            self.player.pause()
            self.player.visible = False
            return

        if any(change.name == "active_layer" for change in changes):
            self.player.pause()

        labels = explorer.comparison.rasters
        label = next(name for name, raster in labels.items() if raster is layer)
        self.player.param.update(
            options=layer.param.time.get_range(),
            value=layer.time,
            label=label,
            visible=True,
        )

        def select_time(event):
            layer.time = event.new

        def update_player(event):
            self.player.value = event.new

        self._links = [
            self.player.param.watch(select_time, "value"),
            layer.param.watch(update_player, "time"),
        ]

    def release(self) -> None:
        """Detach the player from the selected raster and the Explorer."""
        unwatch_all(self._subscriptions)
        unwatch_all(self._links)
