"""Selectable biomass densities and mapped class areas with gaps in time."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import panel as pn
import param
from bokeh.events import Tap
from bokeh.models import ColumnDataSource, FixedTicker, HoverTool, Range1d, Span
from bokeh.plotting import figure
from bokeh.transform import linear_cmap
from holoviews.plotting.util import process_cmap


class ObservationTrend(pn.viewable.Viewer):
    """Show measured points at calendar positions. Tap a date to visit it."""

    index = param.Integer(default=0)

    def __init__(self, *, rows, index, freq, class_color, ramp):
        super().__init__(index=index)
        unit = rows[0]["unit"]
        # Join observations across dates with no acquisitions. An acquisition
        # with no valid pixels contributes NaN, breaking the line.
        positions = [i for i, row in enumerate(rows) if row["sources"]]
        observations = [rows[i] for i in positions]
        dates = [datetime.fromisoformat(row["start"]) for row in rows]
        values = [
            row["value"] if row["value"] is not None else np.nan for row in observations
        ]
        source = ColumnDataSource(
            dict(
                position=positions,
                value=values,
                date=[row["label"] for row in observations],
                coverage=[row["coverage_text"] for row in observations],
            )
        )
        plot = figure(
            height=232,
            sizing_mode="stretch_width",
            margin=(0, 8),
            x_range=Range1d(start=-0.5, end=len(rows) - 0.5),
            y_axis_label="Class area (ha)" if class_color else f"Mean density ({unit})",
            tools="",
            toolbar_location=None,
            outline_line_color=None,
        )
        # Calendar positions have equal steps. In observation mode give each pass
        # its own column so measurements a few hours apart stay distinguishable.
        ticks = positions or list(range(len(rows)))
        if len(ticks) > 7:
            ticks = [ticks[i] for i in np.linspace(0, len(ticks) - 1, 6, dtype=int)]
        day = "%d %b" if dates[0].year == dates[-1].year else "%d %b %Y"
        fmt = {
            "D": day,
            "W-MON": f"Week of\n{day}",
            "MS": "%b %Y",
            "YS": "%Y",
            None: f"{day}\n%H:%M",
        }[freq]
        plot.xaxis.ticker = FixedTicker(ticks=ticks)
        labels = {}
        for i in ticks:
            label = dates[i].strftime(fmt)
            if rows[i]["sources"] and not rows[i]["coverage"]:
                label += "\nNo data"
            labels[i] = label
        plot.xaxis.major_label_overrides = labels
        plot.axis.axis_label_text_font_style = "normal"
        plot.axis.minor_tick_line_color = None
        plot.grid.grid_line_alpha = 0.35
        if class_color:
            line_color = point_color = class_color
            peak = (
                max((value for value in values if np.isfinite(value)), default=0) or 1
            )
            # Leave enough room for a measured zero to remain visible.
            plot.y_range = Range1d(start=-0.04 * peak, end=peak * 1.1)
            source.data["share"] = [r["share"] for r in observations]
            measure = "@value{0.00} ha · @share{0.00%} of observed area"
        else:
            _, cmap, limits = ramp
            palette = process_cmap(cmap, 256)
            line_color = palette[len(palette) // 2]
            point_color = linear_cmap("value", palette, *limits)
            measure = "Mean @value{0.00} " + unit

        # BokehJS echoes line styles as Value objects when a notebook patch
        # revisits the glyph. Python expects scalars. Only the plot handles taps.
        plot.line(
            "position",
            "value",
            source=source,
            line_color=line_color,
            line_width=2,
            syncable=False,
        )
        marks = plot.scatter(
            "position",
            "value",
            source=source,
            size=9,
            fill_color=point_color,
            line_color=line_color,
            hit_dilation=2,
        )
        plot.add_tools(
            HoverTool(
                renderers=[marks],
                mode="vline",
                point_policy="follow_mouse",
                tooltips=f"<strong>@date</strong><br>{measure}<br>@coverage coverage",
            )
        )
        cursor = Span(
            location=index,
            dimension="height",
            line_color="#2375ba",
            line_dash="dashed",
            level="underlay",
        )
        plot.add_layout(cursor)

        def select(event):
            if event.x is not None:
                self.index = max(0, min(len(rows) - 1, round(event.x)))

        def follow(event):
            cursor.location = event.new

        plot.on_event(Tap, select)
        self.param.watch(follow, "index")
        self._pane = pn.pane.Bokeh(plot, sizing_mode="stretch_width", margin=0)

    def __panel__(self):
        return self._pane
