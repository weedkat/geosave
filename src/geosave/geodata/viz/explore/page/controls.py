"""Workspace controls for one layer, bound to its own display settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn
from panel.viewable import Viewable

from ..layers.group import RasterGroup
from ..layers.layer import Layer
from ..layers.raster import RasterLayer
from ..layers.vector import VectorLayer
from .group_tools import clip_controls, temporal_controls

if TYPE_CHECKING:
    from ..explorer import Explorer


def layer_settings(explorer: Explorer, layer: Layer) -> pn.ui.Accordion:
    """Only show controls that the selected layer supports."""
    sections: list[tuple[str, Viewable]] = []
    if isinstance(layer, RasterGroup):
        sections.append(("Time", temporal_controls(layer)))
        clip = clip_controls(
            explorer, layer, lambda group: explorer.page.analysis.show(group)
        )
        if clip is not None:
            sections.append(("Clip", clip))

    sections.append(("Appearance", appearance_controls(layer)))
    return pn.ui.Accordion(
        *sections,
        active=list(range(len(sections))),
        disable_gutters=True,
        elevation=0,
        square=True,
        title_variant="subtitle2",
        sizing_mode="stretch_width",
        margin=0,
    )


def appearance_controls(layer: Layer) -> pn.ui.Column:
    """Display settings for the selected raster or vector."""
    controls: list[Viewable] = []
    if isinstance(layer, RasterLayer):
        controls.extend(create_raster_controls(layer))
    elif isinstance(layer, VectorLayer):
        controls.append(
            pn.ui.ColorPicker.from_param(
                layer.param.color,
                size="small",
                margin=8,
                sizing_mode="stretch_width",
            )
        )

    controls.append(
        pn.ui.FloatSlider.from_param(
            layer.param.alpha, margin=8, sizing_mode="stretch_width"
        )
    )

    return pn.ui.Column(*controls, sizing_mode="stretch_width", margin=0)


def create_raster_controls(layer: RasterLayer) -> list[Viewable]:
    """Create a raster's display, colormap and contrast widgets."""

    # RGB uses a stretch alone. Classes use their own colours.
    def has_stretch(_band):
        legend = layer.legend
        return not (legend and legend.class_map)

    stretch = pn.bind(has_stretch, layer.param.band)
    colormap = pn.bind(lambda enabled: enabled and not layer.is_rgb, stretch)

    return [
        pn.ui.Select.from_param(
            layer.param.band,
            size="small",
            margin=8,
            sizing_mode="stretch_width",
            visible=len(layer.param.band.objects) > 1,
        ),
        pn.ui.Select.from_param(
            layer.param.cmap,
            size="small",
            margin=8,
            sizing_mode="stretch_width",
            visible=colormap,
        ),
        pn.ui.RangeSlider.from_param(
            layer.param.stretch_percentiles,
            throttled=True,
            margin=8,
            sizing_mode="stretch_width",
            visible=stretch,
        ),
        pn.ui.TupleInput.from_param(
            layer.param.clim,
            label="Manual range (min, max)",
            size="small",
            visible=stretch,
            sizing_mode="stretch_width",
            margin=8,
        ),
    ]
