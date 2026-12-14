"""Build and release the Explorer's notebook or browser page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import panel as pn

from ..notebook import send_inline_arrays_in_vscode
from .comparison import create_comparison
from .export import export_map
from .footer import FooterTabs
from .reflow import Reflow
from .resizable import ResizableHeight
from .sidebar import LayerDetails, LayerList
from .theme import EXPLORER_THEME, PAGE_STYLE
from .timeline import Timeline

if TYPE_CHECKING:
    from ..explorer import Explorer

# Width of the sidebar, in pixels.
SIDEBAR_WIDTH = 300
# Height the footer, the time series and tables, starts with, in pixels.
FOOTER_HEIGHT = 340


class NotebookPage(pn.ui.Page):
    """Keep global busy events out of the notebook widget communication loop."""

    _rename = {**pn.ui.Page._rename, "busy": None}


@dataclass(slots=True)
class ExplorerPage:
    """A Panel layout and the views that subscribe to Explorer state."""

    view: pn.viewable.Viewable
    layer_list: LayerList
    details: LayerDetails
    footer: FooterTabs
    timeline: Timeline

    def release(self) -> None:
        """Detach the views even if Panel has already destroyed the document."""
        self.timeline.release()
        self.footer.release()
        self.details.release()
        self.layer_list.release()


def create_page(explorer: Explorer, active_tab: int) -> ExplorerPage:
    """Build the sidebar and footer only when the Explorer is displayed."""
    pn.extension("tabulator", comms="ipywidgets")
    send_inline_arrays_in_vscode()

    layer_list = LayerList(explorer)
    details = LayerDetails(explorer)
    footer = FooterTabs(explorer)
    timeline = Timeline(explorer)

    # A copied Explorer may have lost its time series before first display.
    if active_tab < len(footer.tabs):
        footer.tabs.active = active_tab

    document = pn.state.curdoc
    served = document is not None and document.session_context is not None

    download = pn.ui.FileDownload(
        callback=lambda: export_map(explorer),
        filename="geosave-map.html",
        label="Export map",
        icon="download",
        variant="text",
        size="small",
        description="Download the current map and legends as HTML.",
    )

    page_type = pn.ui.Page if served else NotebookPage
    page = page_type(
        title="GeoSave",
        header=[download],
        sidebar=[create_sidebar(explorer, layer_list, details)],
        sidebar_width=SIDEBAR_WIDTH,
        main=[create_main(explorer, timeline, footer)],
        theme_config=EXPLORER_THEME,
        sx=PAGE_STYLE,
        sizing_mode="stretch_width" if served else "stretch_both",
        height=explorer.height if served else None,
    )

    if not served:
        page = ResizableHeight(
            object=page,
            height=explorer.height + (FOOTER_HEIGHT if footer.tabs.objects else 0),
            sizing_mode="stretch_width",
        )

    return ExplorerPage(page, layer_list, details, footer, timeline)


def create_main(
    explorer: Explorer, timeline: Timeline, footer: FooterTabs
) -> pn.ui.Column:
    """Show the map and timeline, adding the footer when it has tabs."""
    content = []
    for table in explorer.tables.values():
        if table.is_catalog:
            content.append(
                pn.ui.Alert(
                    pn.bind(
                        lambda error: f"Could not open catalog row: {error}",
                        table.param.error,
                    ),
                    alert_type="danger",
                    visible=pn.bind(bool, table.param.error),
                )
            )

    content.extend(
        [
            Reflow(object=explorer.map, sizing_mode="stretch_both"),
            timeline,
        ]
    )

    resizable_footer = ResizableHeight(
        object=footer,
        footer=True,
        height=FOOTER_HEIGHT,
        sizing_mode="stretch_width",
    )

    return pn.ui.Column(
        objects=pn.bind(
            lambda items: [*content, resizable_footer] if items else content,
            footer.tabs.param["objects"],
        ),
        sizing_mode="stretch_both",
    )


def create_sidebar(
    explorer: Explorer, layer_list: LayerList, details: LayerDetails
) -> pn.ui.Column:
    """Stack the basemap, the layer list, the comparison and the selected layer's details."""
    fit_all = pn.ui.IconButton(
        icon="fit_screen",
        size="small",
        description="Fit visible layers",
        on_click=lambda _: explorer.fit_visible(),
        disabled=pn.bind(lambda layers: not layers, explorer.param.layers),
        align="center",
    )

    return pn.ui.Column(
        pn.ui.Select.from_param(
            explorer.param.basemap, size="small", sizing_mode="stretch_width"
        ),
        pn.ui.Divider(),
        pn.ui.Row(
            pn.ui.Typography(
                "Layers",
                variant="overline",
                color="text.secondary",
                align="center",
                sizing_mode="stretch_width",
            ),
            fit_all,
            sizing_mode="stretch_width",
        ),
        layer_list,
        pn.ui.Divider(),
        create_comparison(explorer),
        details,
        sizing_mode="stretch_width",
    )
