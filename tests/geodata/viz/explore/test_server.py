"""Opt-in Explorer serving, headless browser, and notebook smoke tests."""

from __future__ import annotations

from geosave.geodata.viz.explore.layers.raster import RasterLayer

import os
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import panel as pn
import pytest

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.server import servers

pytestmark = pytest.mark.slow


def test_header_download_survives_server_shutdown(scene, port, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    viewer = Explorer(
        layers=[RasterLayer(scene, band="cover", name="Land cover")], basemap="None"
    )
    viewer.serve(port=port, threaded=True, open=False, verbose=False)
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(
                executable_path=os.environ.get("GEOSAVE_BROWSER"),
                args=["--no-sandbox"],
            )
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://localhost:{port}/")
            download = page.get_by_role("button").filter(has_text="Export map")
            download.wait_for(timeout=60000)
            page.locator("canvas").first.wait_for(state="visible")
            original_width = page.locator(".bk-Canvas").first.bounding_box()["width"]
            page.get_by_role("button", name="Close drawer", exact=True).click()
            page.get_by_role("button", name="Open drawer", exact=True).wait_for()
            page.wait_for_function(
                """([canvas, container, original]) =>
                    container.getBoundingClientRect().width > original * 1.1 && Math.abs(
                    canvas.getBoundingClientRect().width -
                    container.getBoundingClientRect().width
                ) < 2""",
                arg=[
                    page.locator("canvas").first.element_handle(),
                    page.locator(".bk-Canvas").first.element_handle(),
                    original_width,
                ],
                timeout=5000,
            )
            with page.expect_download(timeout=60000) as pending:
                download.click()
            destination = tmp_path / "map.html"
            pending.value.save_as(destination)
            page.get_by_role("button", name="Open drawer", exact=True).click()
            page.get_by_role("button", name="Close drawer", exact=True).wait_for()
            page.wait_for_function(
                """([canvas, original]) => Math.abs(
                    canvas.getBoundingClientRect().width
                    - original
                ) < 2""",
                arg=[page.locator("canvas").first.element_handle(), original_width],
            )
            original_height = page.locator("canvas").first.bounding_box()["height"]
            for width, height in [(1600, 1200), (1400, 1000)]:
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_function(
                    """([canvas, container, width, height]) => {
                        const actual = canvas.getBoundingClientRect()
                        const allocated = container.getBoundingClientRect()
                        return Math.abs(actual.width - width) < 2 &&
                            Math.abs(actual.height - height) < 2 &&
                            Math.abs(actual.width - allocated.width) < 2 &&
                            Math.abs(actual.height - allocated.height) < 2
                    }""",
                    arg=[
                        page.locator("canvas").first.element_handle(),
                        page.locator(".bk-Canvas").first.element_handle(),
                        original_width + width - 1400,
                        original_height + height - 1000,
                    ],
                    timeout=5000,
                )
            handle = page.get_by_title("Drag to resize sidebar").bounding_box()
            assert handle is not None
            page.mouse.move(handle["x"] + handle["width"] / 2, handle["y"] + 100)
            page.mouse.down()
            page.mouse.move(handle["x"] + handle["width"] / 2 + 100, handle["y"] + 100)
            page.mouse.up()
            page.wait_for_function(
                """([canvas, original]) => Math.abs(
                    canvas.getBoundingClientRect().width - (original - 100)
                ) < 2""",
                arg=[page.locator("canvas").first.element_handle(), original_width],
                timeout=5000,
            )
            page.get_by_title("Draw a region", exact=False).last.click()
            box = page.locator("canvas").first.bounding_box()
            x = box["x"] + box["width"] / 2
            y = box["y"] + box["height"] / 2

            # Long press starts and finishes a region. Give each intermediate
            # corner its own tap, outside Bokeh's double-click interval.
            page.mouse.click(x + 80, y - 80, delay=450)
            page.mouse.click(x + 80, y + 80)
            page.wait_for_timeout(400)
            page.mouse.click(x - 80, y + 80)
            page.wait_for_timeout(400)
            page.mouse.click(x - 80, y - 80, delay=450)

            page.wait_for_function(
                """() => [...Bokeh.documents[0].all_models].some(m =>
                    m.type === 'PolyDrawTool' &&
                    m.renderers[0].data_source.data.xs[0]?.length === 4
                )""",
                timeout=5000,
            )
            geometry = viewer.drawn_geometry
            assert geometry is not None
            assert geometry.area > 0
            page.close()
            viewer.close()

            exported = browser.new_page()
            exported.on("pageerror", lambda error: errors.append(str(error)))
            requests = []
            exported.on("request", lambda request: requests.append(request.url))
            exported.goto(destination.as_uri())
            exported.get_by_text("Land cover", exact=True).wait_for(timeout=30000)
            assert exported.get_by_text("water", exact=True).is_visible()
            assert exported.get_by_text("trees", exact=True).is_visible()
            assert exported.locator("canvas").count() > 0
            span = exported.evaluate("""() => {
                const figure = [...Bokeh.documents[0]._all_models.values()]
                    .find(model => model.type === 'Figure');
                return figure.x_range.end - figure.x_range.start;
            }""")
            canvas = exported.locator("canvas").first.bounding_box()
            assert canvas is not None
            exported.mouse.move(
                canvas["x"] + canvas["width"] / 2,
                canvas["y"] + canvas["height"] / 2,
            )
            exported.mouse.wheel(0, -200)
            exported.wait_for_function(
                """span => {
                const figure = [...Bokeh.documents[0]._all_models.values()]
                    .find(model => model.type === 'Figure');
                return figure.x_range.end - figure.x_range.start < span;
            }""",
                arg=span,
            )
            assert not any(
                url.startswith(("http:", "https:", "ws:")) for url in requests
            )
            assert errors == []
            browser.close()
    finally:
        viewer.close()


def test_resizing_a_table_keeps_the_map_and_player_live(monthly, fields, port):
    playwright = pytest.importorskip("playwright.sync_api")
    viewer = monthly.gs.explore("B04", basemap="None") * fields.gs.explore()
    viewer.serve(port=port, threaded=True, open=False, verbose=False)
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(
                executable_path=os.environ.get("GEOSAVE_BROWSER"),
                args=["--no-sandbox"],
            )
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(f"http://localhost:{port}/")
            page.get_by_text("2024-03-05", exact=True).wait_for(timeout=60000)
            # The data panel fits its contents once Tabulator renders its rows.
            page.locator(".tabulator-row").first.wait_for()
            wait_for_raster(page)

            canvas = page.locator("canvas").first
            handle = page.get_by_title("Drag to resize the map and tables")
            handle.wait_for()
            height = canvas.bounding_box()["height"]
            box = handle.bounding_box()
            x = box["x"] + box["width"] / 2
            page.mouse.move(x, box["y"] + 1)
            page.mouse.down()
            page.mouse.move(x, box["y"] - 60)
            page.mouse.up()
            page.wait_for_function(
                """([canvas, handle, height, y]) =>
                    Math.abs(canvas.getBoundingClientRect().height - (height - 60)) < 2 &&
                    Math.abs(handle.getBoundingClientRect().top - (y - 60)) < 2""",
                arg=[
                    canvas.element_handle(),
                    handle.element_handle(),
                    height,
                    box["y"],
                ],
                timeout=5000,
            )
            wait_for_raster(page)

            # April's values are twice March's, so the server must refit the legend.
            page.get_by_role("tab", name="Legend", exact=True).click()
            limits = page.locator("small").filter(has_text=" — ")
            march = limits.inner_text()
            page.get_by_role("button", name="Next frame").click()
            page.get_by_text("2024-04-05", exact=True).wait_for(timeout=5000)
            playwright.expect(limits).not_to_have_text(march)
            browser.close()
    finally:
        viewer.close()


@pytest.fixture
def port():
    """Return a port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        return probe.getsockname()[1]


def test_colab_serve_uses_the_proxy_origin_and_iframe(scene, monkeypatch, port):
    from IPython.core import getipython

    shell = type(
        "Shell", (), {"__module__": "google.colab._shell", "kernel": object()}
    )()
    monkeypatch.setattr(getipython, "get_ipython", lambda: shell)
    displayed = []
    output = SimpleNamespace(
        eval_js=lambda code: f"https://session-{port}.colab.googleusercontent.com/",
        serve_kernel_port_as_iframe=lambda port, **kwargs: displayed.append(port),
    )
    monkeypatch.setitem(sys.modules, "google.colab.output", output)
    settings = {}
    handle = SimpleNamespace(stop=lambda: None)

    def serve(panel, **kwargs):
        settings.update(kwargs)
        assert not displayed, "start the server before displaying its iframe"
        return handle

    monkeypatch.setattr(pn, "serve", serve)
    viewer = Explorer(layers=[RasterLayer(scene)], basemap="None")
    try:
        assert viewer.serve(port=port) is handle
        assert settings["threaded"] is True
        assert settings["show"] is False
        assert (
            f"session-{port}.colab.googleusercontent.com"
            in settings["websocket_origin"]
        )
        assert displayed == [port]
    finally:
        viewer.close()


def _wait_for(port, *, server=None, log_path=None):
    """Return once a server answers on `port`."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if server is not None:
            assert server.poll() is None, (
                log_path.read_text() if log_path else "server stopped"
            )
        with socket.socket() as sock:
            if sock.connect_ex(("localhost", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"nothing answers on port {port}")


def test_serving_again_on_a_port_replaces_the_earlier_explorer(scene, port):
    first = Explorer(layers=[RasterLayer(scene)], basemap="None")
    second = Explorer(layers=[RasterLayer(scene)], basemap="None")
    try:
        first.serve(port=port, threaded=True, open=False, verbose=False)
        _wait_for(port)

        second.serve(port=port, threaded=True, open=False, verbose=False)
        _wait_for(port)

        assert first.server is None
        assert servers[port] is second
    finally:
        first.close()
        second.close()


def test_stop_releases_the_port(scene, port):
    viewer = Explorer(layers=[RasterLayer(scene)], basemap="None")
    try:
        viewer.serve(port=port, threaded=True, open=False, verbose=False)
        _wait_for(port)

        viewer.stop()

        assert viewer.server is None
        assert port not in servers
        with socket.socket() as sock:
            assert sock.connect_ex(("localhost", port)) != 0
    finally:
        viewer.close()


def test_native_catalog_selection_renders_and_removes_raster(
    tmp_path, rgb_catalog, record_property
):
    playwright = pytest.importorskip("playwright.sync_api")
    root = Path(__file__).resolve().parents[4]
    app = tmp_path / "catalog_only.py"
    app.write_text(
        "import geosave as gs\n"
        f"viewer = gs.open_vector({str(rgb_catalog)!r}).stac.explore(basemap='None')\n"
        "viewer.servable()\n"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "panel",
                "serve",
                str(app),
                "--port",
                str(port),
                "--address",
                "127.0.0.1",
            ],
            cwd=root,
            stdout=log,
            stderr=log,
        )
        try:
            _wait_for(port, server=server, log_path=log_path)
            with playwright.sync_playwright() as runtime:
                browser = runtime.chromium.launch(
                    executable_path=os.environ.get("GEOSAVE_BROWSER"),
                    args=["--no-sandbox"],
                )
                page = browser.new_page()
                frame_sizes = []

                def record_frame(payload):
                    frame_sizes.append(
                        len(
                            payload.encode("utf-8")
                            if isinstance(payload, str)
                            else payload
                        )
                    )

                page.on(
                    "websocket", lambda socket: socket.on("framereceived", record_frame)
                )
                timings = []
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://localhost:{port}/catalog_only")
                check = page.locator('.tabulator-row input[type="checkbox"]').first
                check.wait_for(timeout=60000)
                filters = page.get_by_text("Filters", exact=True)
                metadata = page.get_by_text("STAC metadata", exact=True)
                search = page.locator(
                    '.tabulator-header [tabulator-field="id"] .tabulator-header-filter input'
                )
                version = page.locator(
                    '.tabulator-row [tabulator-field="stac_version"]'
                ).first
                assert not search.is_visible()
                assert not version.is_visible()
                filters.click()
                search.wait_for(timeout=5000)
                metadata.click()
                version.wait_for(timeout=5000)
                filters.click()
                search.wait_for(state="hidden", timeout=5000)
                metadata.click()
                version.wait_for(state="hidden", timeout=5000)

                page.get_by_role("button", name="Collapse data panel").click()
                check.wait_for(state="hidden", timeout=5000)
                page.get_by_role("button", name="Close drawer").click()
                page.get_by_role("button", name="Open drawer").wait_for()
                assert not check.is_visible()
                page.get_by_role("button", name="Open drawer").click()
                page.get_by_role("button", name="Open data panel", exact=True).click()
                check.wait_for(timeout=5000)

                page.locator('.tabulator-row [tabulator-field="id"]').first.click()
                assert not check.is_checked()
                select_all = page.locator('.tabulator-header input[type="checkbox"]')
                for checkbox in (check, select_all):
                    frame_sizes.clear()
                    started = time.perf_counter()
                    checkbox.check()
                    page.wait_for_function("""() => Bokeh.documents.some(doc =>
                        [...doc._all_models.values()].some(model =>
                            model.type === 'GlyphRenderer' && model.visible
                            && model.glyph?.type === 'ImageRGBA'
                            && model.data_source.data.image?.[0]?.some(pixel => (pixel >>> 24) > 0)
                        ))""")
                    wait_for_raster(page)
                    timings.append(
                        {
                            "click_to_pixels_ms": (time.perf_counter() - started)
                            * 1000,
                            "websocket_payload_bytes": sum(frame_sizes),
                        }
                    )
                    page.wait_for_function("""() => Bokeh.documents.every(doc =>
                        [...doc._all_models.values()].every(model =>
                            model.type !== 'GlyphRenderer' || !model.visible
                            || !['MultiPolygons', 'Patches'].includes(model.glyph?.type)
                            || !model.data_source.data.xs?.length
                        ))""")
                    wait_for_raster(page)
                    checkbox.uncheck()
                    page.wait_for_function("""() => Bokeh.documents.every(doc =>
                        [...doc._all_models.values()].every(model =>
                            model.type !== 'GlyphRenderer' || !model.visible
                            || model.glyph?.type !== 'ImageRGBA'
                        ))""")
                record_property("catalog_browser_measurements", json.dumps(timings))
                assert errors == []
                assert server.poll() is None
                assert "Traceback" not in log_path.read_text()
                browser.close()
        finally:
            server.terminate()
            server.wait(timeout=15)


def test_native_notebook_comm():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    from jupyter_client.manager import KernelManager

    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell("""
import sys
import os
os.environ.pop('VSCODE_CWD', None)
os.environ.pop('VSCODE_PID', None)
import geopandas as gpd
from shapely.geometry import Point
import geosave
import panel as pn
from urllib.request import urlopen
from urllib.error import URLError
import socket
from IPython.utils.capture import capture_output
from panel.io.notebook import ipywidget

frame = gpd.GeoDataFrame({'value':[1]}, geometry=[Point(0,0)], crs=4326)
pn.config.comms = 'default'
with capture_output() as setup:
    import geosave.geodata.viz.plot
    viewer = frame.gs.explore(basemap='None')
with capture_output() as captured:
    bundle = viewer._repr_mimebundle_()
second = frame.gs.explore(basemap='None')
second_bundle = second._repr_mimebundle_()
if isinstance(bundle, tuple):
    bundle = bundle[0]
if isinstance(second_bundle, tuple):
    second_bundle = second_bundle[0]
assert 'application/vnd.jupyter.widget-view+json' in bundle
mime = 'application/vnd.jupyter.widget-view+json'
assert bundle[mime]['model_id'] != second_bundle[mime]['model_id']
widget = ipywidget(viewer)
assert widget.comm.target_name == 'jupyter.widget'
assert 'application/vnd.jupyter.widget-view+json' in widget._repr_mimebundle_()
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
server = viewer.serve(port=port, open=False)
try:
    assert server.is_alive()
    from time import monotonic, sleep
    deadline = monotonic() + 10
    while monotonic() < deadline:
        try:
            with urlopen(f'http://localhost:{port}/', timeout=15) as response:
                assert response.status == 200
            break
        except URLError:
            sleep(0.05)
    else:
        raise AssertionError('notebook server did not accept connections')
finally:
    server.stop()
    server.join(timeout=10)
assert not server.is_alive()
viewer.close()
second.close()
""")
        ]
    )
    manager = KernelManager(kernel_name="python3")
    assert manager.kernel_spec is not None
    manager.kernel_spec.argv = [
        sys.executable,
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]
    nbclient.NotebookClient(notebook, km=manager, timeout=90).execute()


def test_serving_the_same_explorer_again_keeps_its_layers(scene, port):
    viewer = Explorer(layers=[RasterLayer(scene)], basemap="None")
    try:
        viewer.serve(port=port, threaded=True, open=False, verbose=False)
        _wait_for(port)
        viewer.serve(port=port, threaded=True, open=False, verbose=False)
        _wait_for(port)

        assert viewer.layers
        assert servers[port] is viewer
    finally:
        viewer.close()


def wait_for_raster(page):
    """Wait for colored raster pixels, including canvases in shadow roots."""
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if page.locator("canvas").evaluate_all("""canvases => canvases.some(canvas => {
            const context = canvas.getContext('2d');
            if (!context || canvas.width < 100 || canvas.height < 100) return false;
            const {data} = context.getImageData(0, 0, canvas.width, canvas.height);
            let colored = 0;
            for (let i = 0; i < data.length; i += 400) {
                if (data[i+3] && Math.max(data[i], data[i+1], data[i+2]) - Math.min(data[i], data[i+1], data[i+2]) > 30) colored++;
            }
            return colored > 100;
        })"""):
            return
        time.sleep(0.05)
    pytest.fail("the map has no colored raster pixels")


@pytest.mark.integration
def test_vscode_explorer_loads_after_plot_output_is_cleared():
    """The Explorer cell must load Bokeh even when the plot cell is gone."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    playwright = pytest.importorskip("playwright.sync_api")
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell("""
import os
os.environ["VSCODE_PID"] = "1"
import geosave as gs
from IPython.utils.capture import capture_output

image = gs.open_raster("sample-scene.tif")
with capture_output():
    image.gs.plot("red", show_location=False)
"""),
            nbformat.v4.new_code_cell('image["red"].gs.explore()'),
        ]
    )
    assets = Path(__file__).resolve().parents[4] / "docs/assets"
    nbclient.NotebookClient(notebook, kernel_name="python3", timeout=90).execute(
        cwd=str(assets)
    )

    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            executable_path=os.environ.get("GEOSAVE_BROWSER")
        )
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        for output in notebook.cells[-1].outputs:
            script = output.get("data", {}).get("application/javascript")
            if script:
                page.add_script_tag(content=script)
        page.wait_for_function("!!window.Bokeh?.Panel", timeout=15000)
        assert not errors
        browser.close()
