"""One compact time control in the map header."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn
import param
from panel.viewable import Viewer

from ..layers.group import RasterGroup
from ..layers.raster import RasterLayer
from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    from ..explorer import Explorer


def availability_rail(group: RasterGroup) -> dict:
    """Mark occupied calendar positions while keeping empty intervals selectable."""
    if not group.freq or len(group.buckets) < 2:
        return {}
    stops = ["transparent"]
    for index, bucket in enumerate(group.buckets):
        if set(bucket.rows).difference(group.excluded):
            offset = 100 * index / (len(group.buckets) - 1)
            start = f"calc({offset:g}% - 2px)"
            end = f"calc({offset:g}% + 2px)"
            stops.extend(
                [
                    f"transparent {start}",
                    f"currentColor {start} {end}",
                    f"transparent {end}",
                ]
            )
    stops.append("transparent")
    return {
        "& .MuiSlider-rail": {
            "opacity": 1,
            "backgroundColor": "action.selected",
            "backgroundImage": f"linear-gradient(to right, {', '.join(stops)})",
            "height": "8px",
        },
        "& .MuiSlider-track": {"opacity": 0.35},
    }


class DatePlayer(pn.ui.DiscretePlayer):
    """Keep the mapping from displayed labels to native timestamps in Python."""

    @param.depends("direction", watch=True)
    def _update_playback(self) -> None:
        action = "pause" if self.direction else "play"
        self.visible_buttons = ["previous", action, "next"]

        if self.direction == 1 and self.value == self.values[-1]:
            self.value = self.values[0]

    def _process_param_change(self, params):
        props = super()._process_param_change(params)
        # A programmatic jump must also reset the slider's last committed index.
        if "value" in props:
            props["value_throttled"] = props["value"]
        return props

    def _process_property_change(self, props):
        # Jupyter echoes the list of labels when the active raster changes.
        # Only the selected index should travel back from the player.
        props.pop("options", None)
        # The thumb previews every date locally. Only release, playback and
        # the step buttons commit a date that should trigger a pixel read.
        props.pop("value", None)
        if "value_throttled" in props:
            props["value"] = props["value_throttled"]
        return super()._process_property_change(props)


class Timeline(Viewer):
    """One player for the selected raster. Each raster keeps its own date."""

    def __init__(self, explorer: Explorer) -> None:
        super().__init__()
        self._explorer = explorer
        self.player = DatePlayer(
            # A player needs an option even when it starts hidden.
            options={"No dates": None},
            visible=False,
            interval=1000,
            show_loop_controls=False,
            visible_buttons=["previous", "play", "next"],
            size="small",
            align="center",
            sizing_mode="stretch_width",
            margin=(0, 12),
            stylesheets=[":host { container-type: inline-size; }"],
            sx={
                "containerType": "inline-size",
                "& > .MuiBox-root": {"flexWrap": "nowrap"},
                "display": "grid",
                "gridTemplateColumns": "auto minmax(50px, 1fr) auto",
                "columnGap": "16px",
                "alignItems": "center",
                "@container (max-width: 360px)": {
                    "gridTemplateColumns": "minmax(0, 1fr) auto",
                    "gridTemplateRows": "20px 20px",
                    "& > .MuiBox-root:last-child": {
                        "gridColumn": 2,
                        "gridRow": "1 / 3",
                    },
                    "& .MuiIconButton-root": {"padding": "2px"},
                },
                "& .MuiFormLabel-root": {
                    "fontSize": "12px",
                    "color": "text.primary",
                    "@container (max-width: 510px)": {
                        "fontSize": 0,
                        "lineHeight": "20px",
                        "& strong": {"fontSize": "12px", "verticalAlign": "middle"},
                    },
                    "whiteSpace": "nowrap",
                    "textOverflow": "ellipsis",
                    "overflow": "hidden",
                },
            },
        )
        self._player_style = self.player.sx
        self._links = []
        self._labels = []
        self._subscriptions = [
            explorer.param.watch(self._select_layer, "active_layer"),
            explorer.param.watch(self._follow_layers, "layers"),
        ]
        self._follow_layers()

    def __panel__(self):
        return self.player

    def _follow_layers(self, *_):
        # Renaming another layer can change the active layer's numbered label.
        unwatch_all(self._labels)
        for layer in self._explorer.layers:
            self._labels.append(layer.param.watch(self._select_layer, "name"))
        self._select_layer()

    def _select_layer(self, *changes) -> None:
        unwatch_all(self._links)
        explorer = self._explorer
        if isinstance(explorer.active_layer, RasterLayer):
            self._links.append(
                explorer.active_layer.param.watch(self._select_layer, "visible")
            )
        layer = explorer.active_raster
        if isinstance(layer, RasterGroup):
            self._links.append(
                layer.param.watch(self._select_layer, ["freq", "clip", "excluded"])
            )
        if layer is None or (
            not isinstance(layer, RasterGroup) and len(layer.times) < 2
        ):
            self.player.pause()
            self.player.visible = False
            return

        if any(change.name in ("active_layer", "freq") for change in changes):
            self.player.pause()

        labels = explorer.layers_by_label
        label = next(name for name, raster in labels.items() if raster is layer)
        options = layer.param.time.get_range()
        if isinstance(layer, RasterGroup):
            if layer.clip:
                label += f" · {layer.clip.name}"
            if layer.freq:
                options = {}
                for date, bucket, title in zip(
                    layer.times, layer.buckets, layer.date_labels, strict=True
                ):
                    count = len(set(bucket.rows).difference(layer.excluded))
                    status = (
                        "No rasters"
                        if not count
                        else f"{count} raster{'s' if count > 1 else ''}"
                    )
                    options[f"{title} · {status}"] = date
        self.player.param.update(
            options=options,
            sx={
                **self._player_style,
                **(availability_rail(layer) if isinstance(layer, RasterGroup) else {}),
            },
            disabled=len(options) == 1,
            value=layer.time,
            label=label,
            visible=True,
        )

        def select_time(event):
            layer.time = event.new

        def update_player(event):
            if event.new in self.player.values:
                self.player.value = event.new

        self._links.extend(
            [
                self.player.param.watch(select_time, "value"),
                layer.param.watch(update_player, "time"),
            ]
        )

    def release(self) -> None:
        """Detach the player from the selected raster and the Explorer."""
        unwatch_all(self._subscriptions)
        unwatch_all(self._labels)
        unwatch_all(self._links)
