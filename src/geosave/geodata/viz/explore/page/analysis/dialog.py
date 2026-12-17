"""Inspect the selected group's time series without moving the data panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn

from ...subscriptions import unwatch_all
from ..group_tools import polygon_choices
from .series import TimeSeries

if TYPE_CHECKING:
    from ...explorer import Explorer
    from ...layers.group import RasterGroup


class AnalysisDialog:
    """Keep the chart linked to the map only while the dialog is open."""

    def __init__(self, explorer: Explorer):
        self._explorer = explorer
        self._group: RasterGroup | None = None
        self._places = {}
        self.series = TimeSeries(explorer, self.close)
        self._picker = pn.ui.AutocompleteInput(
            label="Clip to polygon",
            placeholder="Find a district or feature",
            min_characters=0,
            case_sensitive=False,
            sizing_mode="stretch_width",
        )
        self._error = pn.ui.Alert("", alert_type="warning", visible=False)
        self._show_map = pn.ui.Button(label="Show on map", icon="map", size="small")

        # The picker and buttons can still receive notebook events after a click.
        # Change visibility when advancing to the chart and keep their models live.
        self.view = pn.ui.Dialog(
            self._picker,
            self._error,
            pn.ui.Row(self.series.mode, self.series.class_picker, margin=0),
            self.series.view,
            actions=[self._show_map],
            title="Time series",
            show_close_button=True,
            width_option="md",
            sizing_mode="stretch_width",
        )
        self._subscriptions = [
            self._picker.param.watch(self._choose_polygon, "value"),
            self._show_map.param.watch(self._show_on_map, "clicks"),
            self.view.param.watch(self._on_open, "open"),
        ]

    def inline_view(self) -> pn.ui.Dialog:
        """Center the native dialog on this notebook output as it moves or resizes."""
        # Material UI promotes a dialog into a viewport-sized popover. Anchor
        # that popover to its own host, which shares the inline Page's bounds.
        self.view.param.update(
            sizing_mode="stretch_both",
            styles={"position": "absolute", "inset": "0", "pointer-events": "none"},
            stylesheets=[
                """
            :host { anchor-name: --explorer; }
            [data-pmui-layer] {
              position-anchor: --explorer;
              inset: anchor(top, 0px) anchor(right, 0px) anchor(bottom, 0px) anchor(left, 0px);
            }
            """
            ],
        )
        return self.view

    def show(self, group: RasterGroup) -> None:
        """Use the current region or ask for a polygon when measuring density."""
        self._explorer.active_layer = group
        self._group = group
        self._picker.visible = False
        self._error.visible = False
        self.series.mode.visible = self._show_map.visible = False
        kind = group.analysis_kind
        self.view.title = "Class area over time" if kind == "classes" else "Time series"
        if kind is None:
            self._error.param.update(
                object="Choose a biomass density band or a band with one class per pixel.",
                visible=True,
            )
        elif group.clip or kind == "classes":
            self._measure(group)
        else:
            self._places = polygon_choices(self._explorer)
            if self._places:
                self._picker.param.update(options=list(self._places), visible=True)
            else:
                self._error.param.update(
                    object="Add a polygon table to measure biomass over time.",
                    visible=True,
                )
        self.view.open = True

    def _choose_polygon(self, event):
        if self._group is None or event.new not in self._places:
            return
        table, position, name = self._places[event.new]
        try:
            self._group.clip_to(table.source_frame.iloc[[position]], name=name)
        except ValueError as exc:
            self._error.param.update(object=str(exc), visible=True)
            return
        self._measure(self._group)

    def _measure(self, group: RasterGroup) -> None:
        self._picker.visible = False
        self._error.visible = False
        self.series.mode.visible = self._show_map.visible = True
        self.series.show(group)

    def _show_on_map(self, _):
        group = self.series.group
        self.close()
        if group is not None:
            group.visible = True

    def close(self) -> None:
        """Return to the current map date and clip."""
        self.view.open = False

    def _on_open(self, event):
        if not event.new:
            self._group = None
            self._places = {}
            self._picker.value = None
            self.series.clear()
            self.series.view.clear()

    def release(self) -> None:
        """Detach the dialog and discard any outstanding measurements."""
        unwatch_all(self._subscriptions)
        self.series.release()
