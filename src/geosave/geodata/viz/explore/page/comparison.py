"""Choose another visible raster or inspect the pair pinned to the map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn

if TYPE_CHECKING:
    from ..explorer import Explorer


def create_comparison(explorer: Explorer) -> pn.ui.Column:
    """Offer the active raster a partner, then show both sides until exit."""
    comparison = explorer.comparison

    def choices(active, rasters):
        if active not in rasters.values():
            return {}
        return {label: layer for label, layer in rasters.items() if layer is not active}

    # Show every choice on opening, without selecting the first one.
    selector = pn.ui.AutocompleteInput(
        label="Compare with",
        options=pn.bind(choices, explorer.param.active_layer, comparison.param.rasters),
        min_characters=0,
        size="small",
        sizing_mode="stretch_width",
    )

    def compare(event):
        if event.new is None:
            return
        selector.value = None
        if comparison.pair is None and event.new in selector.options.values():
            explorer.compare_with(event.new)

    selector.param.watch(compare, "value")
    exit_button = pn.ui.Button(
        label="Exit comparison",
        on_click=lambda _: comparison.clear(),
        variant="outlined",
        size="small",
        sizing_mode="stretch_width",
    )
    divider = pn.ui.Divider()

    return pn.ui.Column(
        objects=pn.bind(
            lambda pair: [exit_button if pair else selector, divider],
            comparison.param.pair,
        ),
        visible=pn.bind(
            lambda pair, options: pair is not None or bool(options),
            comparison.param.pair,
            selector.param.options,
        ),
        sizing_mode="stretch_width",
    )
