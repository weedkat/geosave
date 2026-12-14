"""The Style tab's widgets for one layer, each bound to that layer's settings."""

from __future__ import annotations

import panel as pn
from panel.viewable import Viewable

from ..layers.layer import Layer
from ..layers.raster import RasterLayer
from ..layers.vector import VectorLayer


def create_controls(layer: Layer) -> list[Viewable]:
    """Create the widgets that change `layer`'s settings: its name first, opacity last."""
    controls: list[Viewable] = [
        pn.ui.TextInput.from_param(
            layer.param.name,
            # Param's generic doc of `name` would show as a tooltip.
            description="",
            size="small",
            sizing_mode="stretch_width",
        )
    ]

    if isinstance(layer, RasterLayer):
        controls.extend(create_raster_controls(layer))
    elif isinstance(layer, VectorLayer):
        controls.append(
            pn.ui.ColorPicker.from_param(
                layer.param.color, size="small", sizing_mode="stretch_width"
            )
        )

    controls.append(
        pn.ui.FloatSlider.from_param(layer.param.alpha, sizing_mode="stretch_width")
    )

    return controls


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
            layer.param.band, size="small", sizing_mode="stretch_width"
        ),
        pn.ui.Select.from_param(
            layer.param.cmap,
            size="small",
            sizing_mode="stretch_width",
            visible=colormap,
        ),
        pn.ui.RangeSlider.from_param(
            layer.param.stretch_percentiles,
            throttled=True,
            sizing_mode="stretch_width",
            visible=stretch,
        ),
        pn.ui.Card(
            objects=[
                pn.ui.TupleInput.from_param(
                    layer.param.clim,
                    label="Manual range",
                    sizing_mode="stretch_width",
                )
            ],
            header=pn.ui.Typography("Advanced contrast", variant="subtitle2", margin=0),
            collapsible=True,
            collapsed=True,
            visible=stretch,
            variant="outlined",
            margin=(5, 10),
            sizing_mode="stretch_width",
        ),
    ]
