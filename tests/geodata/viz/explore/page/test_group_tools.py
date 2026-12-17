"""Notebook events can arrive separately for one clipping gesture."""

import panel as pn

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.group import RasterGroup
from geosave.geodata.viz.explore.page.group_tools import clip_controls


def test_clip_and_clear_keep_targets_for_follow_up_notebook_messages(catalog, fields):
    viewer = Explorer(
        tables={"Fields": fields}, catalogs={"Items": catalog}, basemap="None"
    )
    try:
        viewer.tables["Items"].selection = [0, 1]
        group = viewer.active_layer
        assert isinstance(group, RasterGroup)
        controls = clip_controls(viewer, group, viewer.page.analysis.show)
        assert controls is not None
        root = controls.get_root()
        (selector,) = controls.select(pn.ui.AutocompleteInput)
        assert isinstance(selector, pn.ui.AutocompleteInput)
        picker = next(
            model
            for model in root.references()
            if getattr(model, "label", None) == "Clip to polygon"
        )
        for option in selector.options:
            selector.value = option
            assert group.clip is not None
            # An autocomplete sends its value before the value_input event.
            assert picker in root.references()
            clear = next(
                model
                for model in root.references()
                if getattr(model, "label", None) == "Clear clip"
            )
            button = next(
                widget
                for widget in controls.select()
                if isinstance(widget, pn.ui.Button) and widget.label == "Clear clip"
            )
            button.clicks += 1
            assert group.clip is None and selector.value is None
            # The button's clicks and value events can follow its DOM click.
            assert clear in root.references()
    finally:
        viewer.close()
