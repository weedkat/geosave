"""Time interval, composite and polygon choices for the selected group."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import panel as pn

from ..layers.group import RasterGroup

if TYPE_CHECKING:
    from ..explorer import Explorer


def polygon_choices(explorer: Explorer) -> dict:
    """Find named polygon features shared by the map and analysis dialog."""
    places = {}
    for table in explorer.tables.values():
        if table.footprints is None:
            continue
        frame = table.source_frame
        polygons = frame.geom_type.isin(("Polygon", "MultiPolygon"))
        for position in frame.index[polygons]:
            name = table.footprints.feature_name(position)
            title = f"{name} · {table.label}"
            if title in places:
                title += f" · {position + 1}"
            places[title] = (table, position, name)
    return places


def temporal_controls(layer: RasterGroup) -> pn.ui.Row:
    """Set interval and overlap policy for the group’s virtual cube."""
    return pn.ui.Row(
        pn.ui.Select.from_param(
            layer.param.freq,
            size="small",
            sizing_mode="stretch_width",
            margin=0,
        ),
        pn.ui.Select.from_param(
            layer.param.method,
            size="small",
            sizing_mode="stretch_width",
            margin=(0, 0, 0, 8),
            disabled=pn.bind(lambda freq: freq is None, layer.param.freq),
        ),
        margin=(4, 8, 8, 8),
        sizing_mode="stretch_width",
    )


def clip_controls(
    explorer: Explorer, layer: RasterGroup, open_series: Callable[[RasterGroup], None]
) -> pn.ui.Column | None:
    """Use a district directly, or apply a single polygon checked in a table."""
    places = polygon_choices(explorer)
    if not places:
        return None

    selections = []
    for table in explorer.tables.values():
        if table.footprints is not None:
            selections.extend(
                [table.param.selection, table.footprints.param.shown_rows]
            )

    # One interaction sends several messages (e.g. value, then value_input).
    # Keep the widgets mounted so the last message still has a live target.
    selector = pn.ui.AutocompleteInput(
        label="Clip to polygon",
        placeholder="Find a district or feature",
        size="small",
        options=list(places),
        min_characters=0,
        case_sensitive=False,
        margin=(4, 8, 8, 8),
        sizing_mode="stretch_width",
    )
    error = pn.ui.Alert("", alert_type="warning", visible=False)
    active = None
    checked = None

    def choose(event):
        if event.new == active:
            return
        if not event.new:
            layer.clear_clip()
            return
        table, position, name = places[event.new]
        try:
            layer.clip_to(table.source_frame.iloc[[position]], name=name)
        except ValueError as exc:
            error.param.update(object=str(exc), visible=True)
            selector.value = active

    selector.param.watch(choose, "value")
    use_checked = pn.ui.Button(
        size="small",
        variant="outlined",
        icon="crop",
        sizing_mode="stretch_width",
        margin=(5, 8),
        on_click=lambda _: selector.param.update(value=checked),
    )
    series = pn.ui.Button(
        label="Time series",
        icon="show_chart",
        size="small",
        on_click=lambda _: open_series(layer),
    )
    clear = pn.ui.Button(
        label="Clear clip",
        variant="text",
        size="small",
        on_click=lambda _: layer.clear_clip(),
    )
    actions = pn.ui.Row(series, clear, margin=(1, 5))
    custom_name = pn.ui.Typography("", variant="body2")
    controls = pn.ui.Column(
        selector,
        use_checked,
        actions,
        custom_name,
        error,
        sizing_mode="stretch_width",
        margin=0,
    )

    def sync_controls(clip, *_):
        nonlocal active, checked
        active = None
        if clip:
            for title, (table, pos, name) in places.items():
                if name == clip.name and table.source_frame.geometry.iloc[pos].equals(
                    clip.polygon.geometry.iloc[0]
                ):
                    active = title
                    break
        selector.value = active
        custom_name.visible = bool(clip and not active)
        if custom_name.visible:
            custom_name.object = clip.name
        selected = [
            title
            for title, (table, position, _) in places.items()
            if position in table.selection and position in table.footprints.shown_rows
        ]
        checked = selected[0] if len(selected) == 1 else None
        use_checked.visible = checked is not None and checked != active
        if checked:
            use_checked.label = f"Clip to checked · {places[checked][2]}"
        actions.visible = clip is not None
        series.visible = layer.analysis_kind is not None
        series.label = (
            "Class area over time"
            if layer.analysis_kind == "classes"
            else "Time series"
        )
        series.disabled = not layer.visible
        error.visible = False
        return controls

    return pn.ui.Column(
        pn.bind(
            sync_controls,
            layer.param.clip,
            layer.param.band,
            layer.param.visible,
            *selections,
        ),
        sizing_mode="stretch_width",
        margin=0,
    )
