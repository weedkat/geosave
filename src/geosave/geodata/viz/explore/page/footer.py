"""The bottom data panel with one toolbar and a table switcher."""

from __future__ import annotations

from typing import TYPE_CHECKING

import panel as pn
from panel.viewable import Viewer

if TYPE_CHECKING:
    from ..explorer import Explorer


class FooterTabs(Viewer):
    """Show controls for the active table."""

    def __init__(self, explorer: Explorer) -> None:
        super().__init__()
        self.tables = list(explorer.tables)
        self._views = [
            (table.toolbar_controls(), table) for table in explorer.tables.values()
        ]
        self.selector = pn.ui.TabMenu(
            items=self.tables,
            active=0 if self.tables else None,
            variant="scrollable",
        )
        self.toggle = pn.ui.Toggle(
            aria_label="Collapse data panel",
            icon="expand_more",
            value=bool(self.tables),
            visible=bool(self.tables),
            align="center",
            size="small",
            icon_size="18px",
            margin=0,
            sx={"border": "none", "padding": "4px"},
        )
        self._actions = pn.ui.FlexBox(
            self.selector,
            align_items="center",
            sizing_mode="stretch_width",
            margin=0,
            gap="4px 12px",
        )
        toolbar = pn.ui.Row(
            self._actions,
            self.toggle,
            sizing_mode="stretch_width",
            margin=(0, 8, 0, 0),
        )
        self._panel = pn.ui.Column(toolbar, sizing_mode="stretch_width", margin=0)
        # In notebooks a final checkbox message can follow a table switch.
        # Keep the original table models attached for the whole session.
        for controls, grid in self._views:
            self._actions.extend(controls)
            self._panel.append(grid)
        self._watcher = self.selector.param.watch(self._switch, "active")
        if self.tables:
            self._switch()

    def __panel__(self):
        return self._panel

    @property
    def active(self) -> int:
        """The position of the displayed table."""
        active = self.selector.active
        return active if isinstance(active, int) else 0

    @active.setter
    def active(self, position: int) -> None:
        self.selector.active = position

    def _switch(self, *_) -> None:
        for index, (controls, grid) in enumerate(self._views):
            grid.visible = index == self.active
            for control in controls:
                control.visible = grid.visible

    def show_table(self, label: str) -> None:
        """Open the data panel at the named Explorer table."""
        self.active = self.tables.index(label)
        self.toggle.value = True

    def clear(self) -> None:
        """Remove mounted controls and tables when closing a live Explorer."""
        self._panel.clear()
        self._actions.clear()
        self._views.clear()

    def release(self) -> None:
        """Detach the table switcher."""
        self.selector.param.unwatch(self._watcher)
