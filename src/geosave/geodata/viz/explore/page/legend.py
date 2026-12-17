"""HTML legends shared by the inspector and exported map."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

from holoviews.plotting.util import process_cmap

if TYPE_CHECKING:
    from ..layers.layer import Layer


def format_swatches(colors: dict[Any, str]) -> str:
    """Return one colour square and name per class as HTML."""
    rows = []
    for name, color in colors.items():
        label = html.escape(str(name)).replace("_", " ")
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px"><span style="flex:none;width:14px;height:14px;border:1px solid #8888;border-radius:2px;background:{html.escape(color)}"></span><span>{label}</span></div>'
        )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(122px,1fr));gap:6px 10px">'
        + "".join(rows)
        + "</div>"
    )


def format_ramp(title: str, cmap: str, limits: tuple[float, float] | None) -> str:
    """Return a titled colour ramp with its low and high values as HTML."""
    # Sixteen stops draw a smooth gradient.
    palette = ",".join(process_cmap(cmap, 16))
    low, high = limits or (0.0, 1.0)
    return f'<div><b>{html.escape(str(title))}</b><div style="height:10px;margin:6px 0;border-radius:3px;background:linear-gradient(to right,{palette})"></div><small>{low:.4g} — {high:.4g}</small></div>'


def format_legend(layer: Layer, *_: Any) -> str:
    """Return a layer's legend as HTML: its caption, class swatches or colour ramp."""
    caption = layer.caption
    if caption is not None:
        return html.escape(caption)

    swatches = layer.swatches
    if swatches is not None:
        return format_swatches(swatches)

    ramp = layer.ramp
    if ramp is not None:
        return format_ramp(*ramp)
    return ""
