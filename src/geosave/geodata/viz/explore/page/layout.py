"""Build and release the Explorer's notebook or browser page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import panel as pn

from ..notebook import prepare_vscode_notebook
from .analysis.dialog import AnalysisDialog
from .export import export_map
from .footer import FooterTabs
from .inspector import Inspector
from .reflow import Reflow
from .resizable import ResizableHeight
from .sidebar import LayerList
from .theme import EXPLORER_THEME, PAGE_STYLE
from .timeline import Timeline

if TYPE_CHECKING:
    from ..explorer import Explorer

# Width of the sidebar, in pixels.
SIDEBAR_WIDTH = 304


class NotebookPage(pn.ui.Page):
    """Let the page read busy without starting a new busy cycle on each echo."""

    # The widget echoes busy changes back to Panel. Page reads the field on
    # every render, so exclude it only from the events that mark Panel busy.
    _busy__ignore = [*pn.ui.Page._busy__ignore, "busy"]


@dataclass(slots=True)
class ExplorerPage:
    """A Panel layout and the views that subscribe to Explorer state."""

    view: pn.viewable.Viewable
    layer_list: LayerList
    details: Inspector
    footer: FooterTabs
    timeline: Timeline
    analysis: AnalysisDialog

    def release(self) -> None:
        """Detach the views even if Panel has already destroyed the document."""
        self.analysis.release()
        self.timeline.release()
        self.footer.release()
        self.details.release()
        self.layer_list.release()


def create_page(explorer: Explorer, active_tab: int) -> ExplorerPage:
    """Build the sidebar and footer only when the Explorer is displayed."""
    prepare_vscode_notebook()
    pn.extension("tabulator", comms="ipywidgets")

    layer_list = LayerList(explorer)
    details = Inspector(explorer)
    footer = FooterTabs(explorer)
    timeline = Timeline(explorer)
    analysis = AnalysisDialog(explorer)

    if active_tab < len(footer.tables):
        footer.active = active_tab

    document = pn.state.curdoc
    served = document is not None and document.session_context is not None

    download = pn.ui.FileDownload(
        callback=lambda: export_map(explorer),
        filename="geosave-map.html",
        label="Export map",
        icon="download",
        variant="text",
        size="small",
        icon_size="16px",
        align="center",
        margin=(0, 8),
        sx={
            "@container map-header (max-width: 860px)": {
                "fontSize": 0,
                "minWidth": 32,
                "& .MuiButton-startIcon": {"margin": 0},
            }
        },
        description="Download the current map and legends as HTML.",
    )

    page_type = pn.ui.Page if served else NotebookPage
    page = page_type(
        title="GeoSave",
        header_color="paper",
        header=[
            pn.ui.Row(timeline, sizing_mode="stretch_width", margin=0, align="center"),
            download,
        ],
        sidebar=[create_sidebar(explorer, layer_list, footer)],
        sidebar_width=SIDEBAR_WIDTH,
        contextbar=[details],
        contextbar_open=bool(explorer.added_layers or explorer.inspected_row),
        contextbar_width=268,
        contextbar_resizable=True,
        contextbar_variant="auto",
        main=[create_main(explorer, footer, analysis if served else None)],
        theme_config=EXPLORER_THEME,
        sx=PAGE_STYLE,
        sizing_mode="stretch_width" if served else "stretch_both",
        height=explorer.pixel_height if served else None,
    )

    details.open_on_inspection(page)

    if not served:
        page = ResizableHeight(
            object=pn.ui.Column(
                page,
                analysis.inline_view(),
                sizing_mode="stretch_both",
                margin=0,
                theme_config=EXPLORER_THEME,
            ),
            height=explorer.pixel_height if explorer.height > 1 else None,
            height_ratio=explorer.height if explorer.height <= 1 else None,
            sizing_mode="stretch_width",
        )

    return ExplorerPage(page, layer_list, details, footer, timeline, analysis)


def create_main(
    explorer: Explorer, footer: FooterTabs, analysis: AnalysisDialog | None
) -> pn.ui.Column:
    """Let the map fill the space above the optional table."""
    content: list[pn.viewable.Viewable] = []
    if analysis is not None:
        content.append(analysis.view)
    for table in explorer.tables.values():
        if table.catalog is not None:
            content.append(
                pn.ui.Alert(
                    pn.bind(
                        lambda error: f"Could not open catalog row: {error}",
                        table.catalog.param.error,
                    ),
                    alert_type="danger",
                    visible=pn.bind(bool, table.catalog.param.error),
                )
            )

    content.append(Reflow(object=explorer.map, sizing_mode="stretch_both"))

    if not explorer.tables:
        return pn.ui.Column(*content, sizing_mode="stretch_both", margin=0)

    tray = ResizableHeight(
        object=footer,
        footer=True,
        visible=footer.toggle.param.value,
        sizing_mode="stretch_width",
    )
    return pn.ui.Column(*content, tray, sizing_mode="stretch_both", margin=0)


def create_sidebar(
    explorer: Explorer, layer_list: LayerList, footer: FooterTabs
) -> pn.ui.Column:
    """Show loaded layers and the selected layer’s tools."""
    heading = pn.ui.Row(
        pn.ui.Typography(
            "Layers",
            variant="subtitle2",
            sizing_mode="stretch_width",
            align="center",
            margin=0,
        ),
        sizing_mode="stretch_width",
        margin=(0, 8, 0, 16),
    )
    if explorer.tables:
        heading.append(
            pn.ui.IconButton(
                icon="table_rows",
                description="Open data panel",
                on_click=lambda _: footer.toggle.param.update(value=True),
                visible=pn.bind(lambda shown: not shown, footer.toggle.param.value),
                size="small",
                margin=0,
            )
        )
    heading.append(
        pn.ui.IconButton(
            icon="fit_screen",
            size="small",
            description="Fit visible layers",
            on_click=lambda _: explorer.fit_visible(),
            disabled=pn.bind(lambda layers: not layers, explorer.param.layers),
            margin=0,
        )
    )
    return pn.ui.Column(
        pn.ui.Select.from_param(
            explorer.param.basemap,
            size="small",
            margin=(16, 16, 12, 16),
            sizing_mode="stretch_width",
        ),
        pn.ui.Divider(),
        heading,
        layer_list,
        pn.ui.Divider(),
        pn.ui.Column(
            pn.bind(layer_list.settings, explorer.param.active_layer),
            sizing_mode="stretch_width",
            margin=0,
        ),
        sizing_mode="stretch_width",
    )
