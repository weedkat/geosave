import panel as pn

from geosave.geodata.viz.explore.page.layout import NotebookPage


def test_notebook_page_exposes_busy_without_restarting_busy_events():
    page = NotebookPage()
    model = page.get_root()
    events = []
    watcher = pn.state.param.watch(lambda event: events.append(event.new), "busy")
    try:
        # The frontend reads busy on mount and echoes changes through ipywidgets.
        data = model.properties_with_values()["data"]
        assert data.busy is False
        data.busy = True
        data.busy = False

        assert events == []
    finally:
        pn.state.param.unwatch(watcher)
        page._cleanup(model)
