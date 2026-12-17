"""Inspect measurements and navigate to their source observations."""

from pathlib import Path

import panel as pn
import param

from ..theme import MATERIAL_STYLESHEET

HERE = Path(__file__).parent


class ObservationRecords(pn.custom.JSComponent):
    """A scrollable alternative to the trend plot, linked to the same date."""

    rows = param.List(default=[])
    index = param.Integer(default=0)
    _esm = HERE / "records.js"
    _stylesheets = [MATERIAL_STYLESHEET, (HERE / "records.css").read_text()]
