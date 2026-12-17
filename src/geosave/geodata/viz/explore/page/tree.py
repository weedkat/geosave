"""Browser gestures for the Layers tree, with all map edits handled in Python."""

from pathlib import Path

import panel as pn
import param

from .theme import MATERIAL_STYLESHEET

HERE = Path(__file__).parent


class LayerTree(pn.custom.JSComponent):
    """Show loaded map layers and send actions on a layer or its sources."""

    layers = param.List()
    has_tables = param.Boolean()
    current = param.String()
    inspected = param.List()
    _esm = HERE / "tree.js"
    _stylesheets = [MATERIAL_STYLESHEET, (HERE / "tree.css").read_text()]

    def __init__(self, on_action, *, has_tables=False):
        super().__init__(sizing_mode="stretch_width", margin=0, has_tables=has_tables)
        self._on_action = on_action

    def _handle_msg(self, data):
        self._on_action(data)
