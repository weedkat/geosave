"""Run one requested analysis at a time and link it to the live map."""

from __future__ import annotations

import asyncio
import html
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import panel as pn

from geosave.geodata.viz.colors import display_colors

from ...layers.group import RasterGroup
from ...subscriptions import unwatch_all
from ..theme import MATERIAL_STYLESHEET
from .records import ObservationRecords
from .trend import ObservationTrend

if TYPE_CHECKING:
    from ...explorer import Explorer


def format_coverage(fraction: float) -> str:
    """Keep partial coverage distinct from both zero and complete coverage."""
    if fraction >= 1 - 1e-6:
        return "100%"
    if fraction >= 0.9995:
        return ">99.9%"
    if 0 < fraction < 0.0005:
        return "<0.1%"
    return f"{fraction:.1%}"


class TimeSeries:
    """Keep one measurement linked to its group, band, sources and place."""

    def __init__(self, explorer: Explorer, dismiss: Callable[[], None]):
        self._dismiss = dismiss
        self._generation = 0
        self._links = []
        self._plot_links = []
        self._plots = []
        self.group: RasterGroup | None = None
        self.view = pn.ui.Column(sizing_mode="stretch_width", margin=0)
        self.mode = pn.ui.RadioButtonGroup(
            options=["Trend", "Records"],
            value="Trend",
            size="small",
            margin=(1, 8),
            align="center",
        )
        self.class_picker = pn.ui.Select(
            label="Class", size="small", visible=False, width=204, margin=(8, 4)
        )
        self._subscriptions = [
            explorer.param.watch(self._follow_layer, "active_layer"),
            self.mode.param.watch(self._switch, "value"),
        ]

    def show(self, group: RasterGroup) -> None:
        """Start a source read off the UI thread, discarding superseded results."""
        if self.group is group:
            return
        self.clear()
        self.group = group
        self._links.extend(
            [
                group.param.watch(
                    self._inputs_changed,
                    ["clip", "band", "excluded", "visible", "freq", "method"],
                ),
                group.param.watch(self._follow_date, "time"),
            ]
        )
        self.view.objects = [pn.ui.Typography("Measuring each observation…")]
        pn.state.execute(partial(self._measure, group, self._generation))

    async def _measure(self, group: RasterGroup, generation: int):
        classes = group.analysis_kind == "classes"
        measure = group.class_area_series if classes else group.biomass_series
        try:
            frame = await asyncio.to_thread(measure)
        except Exception as exc:
            if generation == self._generation:
                self.clear()
                self.view.objects = [pn.ui.Alert(str(exc), alert_type="danger")]
            return
        if generation != self._generation:
            return

        rows = frame.to_dict("records")
        for row, label in zip(rows, group.date_labels, strict=True):
            row["label"] = label
            row["start"], row["end"] = str(row["start"]), str(row["end"])

        if classes:
            assert group.class_map is not None
            options = {
                name.replace("_", " ").capitalize(): code
                for code, name in group.class_map.items()
            }
            # Default to a class present in this region. Keep absent classes
            # available so a measured zero can still be inspected.
            observed = set()
            for row in rows:
                observed.update(row["class_ha"])
            first = next(
                (i for i in options.values() if i in observed),
                next(iter(options.values())),
            )
            self.class_picker.param.update(options=options, value=first, visible=True)
            self._links.append(
                self.class_picker.param.watch(
                    lambda _: self._display(group, rows), "value"
                )
            )
        self._display(group, rows)

    def _display(self, group: RasterGroup, measurements: list[dict]) -> None:
        """Switch the plotted class using the measured hectares already in memory."""
        unwatch_all(self._plot_links)
        dates = group.times
        class_id = self.class_picker.value if self.class_picker.visible else None
        class_color = None
        if class_id is not None:
            class_color = display_colors(group.data[group.band])[class_id]

        rows = []
        for measurement in measurements:
            row = measurement.copy()
            if class_id is not None:
                areas = row.pop("class_ha")
                row["unit"] = "ha"
                area = areas.get(class_id, 0.0) if row["observed_ha"] else None
                row["value"] = area
                row["share"] = area / row["observed_ha"] if area is not None else None
            else:
                row["value"] = row.pop("mean") if row["coverage"] else None
            row["coverage_text"] = format_coverage(row["coverage"])
            rows.append(row)

        index = dates.index(group.time)
        self._plots = [
            ObservationTrend(
                rows=rows,
                index=index,
                freq=group.freq,
                class_color=class_color,
                ramp=group.ramp,
            ),
            ObservationRecords(
                rows=rows,
                index=index,
                height=232,
                sizing_mode="stretch_width",
                margin=0,
            ),
        ]
        for plot in self._plots:
            self._plot_links.append(plot.param.watch(self._choose_date, "index"))

        place = group.clip.name if group.clip else "Full extent"

        def heading(name, time):
            if time not in dates:
                return ""
            row = rows[dates.index(time)]
            if not row["sources"]:
                value = "No rasters"
            elif not row["coverage"]:
                value = "No data · 0% coverage"
            else:
                if class_id is None:
                    measure = f"Mean {row['value']:.2f} {row['unit']}"
                else:
                    measure = (
                        f"{row['value']:.2f} ha · {row['share']:.2%} of observed area"
                    )
                value = f"{measure} · {row['coverage_text']} coverage"
            title = f"{name} · {place} · {row['label']}"
            return f"{html.escape(title)} &nbsp; <strong>{html.escape(value)}</strong>"

        self.view.objects = [
            pn.ui.HTML(
                pn.bind(heading, group.param.name, group.param.time),
                stylesheets=[MATERIAL_STYLESHEET],
                sizing_mode="stretch_width",
                margin=(4, 12),
            ),
            self._plots[self.mode.options.index(self.mode.value)],
        ]

    def _follow_layer(self, event):
        if self.group is not None and self.group is not event.new:
            self.clear()
            self._dismiss()

    def _inputs_changed(self, *_):
        group = self.group
        self.clear()
        if (
            group
            and group.visible
            and (
                group.analysis_kind == "classes"
                or (group.analysis_kind == "biomass" and group.clip)
            )
        ):
            self.show(group)
        else:
            self._dismiss()

    def _switch(self, event):
        if self._plots:
            self.view[-1] = self._plots[self.mode.options.index(event.new)]

    def _choose_date(self, event):
        group = self.group
        if group and 0 <= event.new < len(group.times):
            group.time = group.times[event.new]

    def _follow_date(self, event):
        if self.group:
            for plot in self._plots:
                plot.index = self.group.times.index(event.new)

    def clear(self):
        """Stop following the group and discard outstanding measurements."""
        self._generation += 1
        unwatch_all(self._links)
        unwatch_all(self._plot_links)
        self.class_picker.visible = False
        self.group = None
        self._plots.clear()

    def release(self):
        """Discard pending work when the notebook or server session closes."""
        self.clear()
        unwatch_all(self._subscriptions)
