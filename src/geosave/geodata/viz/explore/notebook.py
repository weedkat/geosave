"""Load Explorer resources and deliver map updates in VS Code notebooks.

jupyter_bokeh sends each array of a document patch as a separate binary
buffer. VS Code's notebook widget renderer garbles those buffers, so data that
changes after the first render (a checked row's outline, raster tiles after a
pan) arrives with inconsistent column lengths and never draws. Browsers,
JupyterLab and served pages decode the same buffers correctly.

Remove the inline array workaround once jupyter_bokeh or vscode-jupyter delivers buffers.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from bokeh.core.serialization import Serializer
from bokeh.document.json import PatchJson
from bokeh.protocol.messages.patch_doc import patch_doc

if TYPE_CHECKING:
    from bokeh.document.events import DocumentPatchedEvent
    from jupyter_bokeh.widgets import BokehModel


def send_patch_with_inline_arrays(
    self: BokehModel, event: DocumentPatchedEvent
) -> None:
    """Send a document patch with its arrays inline as base64, without buffers.

    Mirrors `BokehModel._document_patched` and Bokeh's `patch_doc.create`,
    with the serializer writing arrays into the message instead of deferring
    them to buffers.
    """
    if event.setter is self:
        return

    document = event.document
    serializer = Serializer(
        references=document.models.synced_references, deferred=False
    )
    patch_json = PatchJson(events=serializer.encode([event]))
    document.models.flush_synced(lambda model: not serializer.has_ref(model))

    message = patch_doc(patch_doc.create_header(), {}, patch_json)

    self.send({"msg": "patch", "payload": message.header_json})
    self.send({"msg": "patch", "payload": message.metadata_json})
    self.send({"msg": "patch", "payload": message.content_json})


def prepare_vscode_notebook() -> None:
    """Load the widget runtime in the Explorer cell and inline array updates."""
    if "VSCODE_PID" not in os.environ and "VSCODE_CWD" not in os.environ:
        return

    import holoviews as hv
    import panel as pn
    from holoviews.plotting import Renderer
    from jupyter_bokeh.widgets import BokehModel

    # After a plot, pn.extension sends only plugins. VS Code can discard the
    # earlier output, leaving those plugins without Bokeh or Panel.
    if hv.extension._loaded and Renderer.notebook_context:
        Renderer.load_nb(inline=pn.config.inline)

    BokehModel._document_patched = send_patch_with_inline_arrays
