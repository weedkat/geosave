"""Static figures behind `.gs.plot`, drawn through hvPlot and rendered with matplotlib.

`hv.save(figure, "scene.png")` writes one directly, and figures compose with
`+` (side by side) and `*` (overlaid). Class maps share a legend to the right
of the figure, with each name and colour shown once.
"""

import holoviews as hv
import hvplot.xarray  # noqa: F401  — registers .hvplot on xarray

# hvplot makes bokeh current when imported, so matplotlib is chosen after it.
hv.extension("matplotlib")

# Figures composed with `+` read as panels of one map, not lettered subfigures.
hv.opts.defaults(
    hv.opts.Layout(sublabel_format="", fig_size=150, hspace=0.3, backend="matplotlib")
)
