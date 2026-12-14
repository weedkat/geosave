"""The footer under the map, with a tab per table and a point chart."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import panel as pn
from panel.viewable import Viewer

from ..layers.raster import RasterLayer
from ..subscriptions import unwatch_all
from .table import create_table_view
from .timeseries import TimeSeries

if TYPE_CHECKING:
    from ..explorer import Explorer


class FooterTabs(Viewer):
    """Show the tables and a chart while the map has dated rasters."""

    def __init__(self, explorer: Explorer) -> None:
        super().__init__()
        self._explorer = explorer
        self._subscriptions = []
        tabs = []
        for table in explorer.tables.values():
            tabs.append((table.footprints.name, create_table_view(table)))
            self._subscriptions.append(
                table.footprints.param.watch(
                    partial(self._retitle_tab, len(tabs) - 1), "name"
                )
            )

        self.tabs = pn.ui.Tabs(*tabs, dynamic=False, sizing_mode="stretch_width")
        self.chart: TimeSeries | None = None
        self._subscriptions.append(explorer.param.watch(self._sync_chart, "layers"))
        self._sync_chart()

    def __panel__(self):
        return self.tabs

    def _retitle_tab(self, position: int, event) -> None:
        self.tabs[position] = (event.new, self.tabs[position])

    def _sync_chart(self, *_) -> None:
        explorer = self._explorer
        dated = any(
            isinstance(layer, RasterLayer) and layer.times for layer in explorer.layers
        )
        if dated and self.chart is None:
            self.chart = TimeSeries(explorer)
            self.tabs.append(("Time series", self.chart))
            self._tap = explorer.map.tap.param.watch(self._show_chart, ["x", "y"])
        elif not dated and self.chart is not None:
            self._release_chart()
            self.tabs.active = 0
            self.tabs.pop(-1)

    def _show_chart(self, *_) -> None:
        self.tabs.active = len(self.tabs) - 1

    def _release_chart(self) -> None:
        if self.chart is not None:
            self._tap.inst.param.unwatch(self._tap)
            self.chart.release()
            self.chart = None

    def release(self) -> None:
        """Stop following the map, layer membership and table names."""
        self._release_chart()
        unwatch_all(self._subscriptions)
