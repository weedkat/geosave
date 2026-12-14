"""Browser coverage for comparing two live rasters."""

import os

import pytest

from geosave.geodata.viz.explore.explorer import Explorer
from geosave.geodata.viz.explore.layers.raster import RasterLayer
from tests.geodata.viz.explore.test_server import port as port, wait_for_raster

pytestmark = pytest.mark.slow


def wait_for_maps(page, previous_peak=0):
    """Read each map's bounds and peak. The monthly fixture has B04 below B03."""
    return page.wait_for_function(
        """previous => {
            const maps = []
            for (const plot of Bokeh.documents[0].all_models) {
                if (plot.type !== 'Figure') continue
                const images = plot.renderers.filter(r => r.visible && r.glyph?.type === 'Image')
                if (images.length !== 1) continue
                const pixels = images[0].data_source.data.image[0]
                const {x_range, y_range} = plot
                maps.push({
                    bounds: [x_range.start, x_range.end, y_range.start, y_range.end],
                    peak: Math.max(...pixels.filter(Number.isFinite)),
                })
            }
            maps.sort((a, b) => a.peak - b.peak)
            if (maps.length === 2 && maps[1].peak > previous) return maps
        }""",
        arg=previous_peak,
        timeout=10000,
    ).json_value()


def test_swipe_keeps_the_view_and_separate_raster_dates(monthly, port):
    playwright = pytest.importorskip("playwright.sync_api")
    viewer = monthly.gs.explore("B04", basemap="None") * monthly.gs.explore("B03")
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
            choices = page.get_by_role("combobox", name="Compare with")
            choices.wait_for(timeout=60000)
            wait_for_raster(page)

            choices.click()
            page.get_by_role("option", name="B03").click(timeout=5000)
            swipe = page.locator(".swipe-container")
            slider = swipe.locator(".slider")
            slider.wait_for(timeout=5000)
            b04, b03 = wait_for_maps(page)
            assert b04["bounds"] == b03["bounds"]
            assert b03["peak"] == pytest.approx(2 * b04["peak"])
            wait_for_raster(swipe.locator(".outer").first)
            wait_for_raster(swipe.locator(".outer").last)

            box = swipe.bounding_box()
            handle = slider.bounding_box()
            assert handle["height"] > 100
            y = box["y"] + box["height"] / 2
            x = box["x"] + box["width"] * 0.35
            page.mouse.move(handle["x"] + handle["width"] / 2, y)
            page.mouse.down()
            page.mouse.move(x, y)
            page.mouse.up()
            page.wait_for_function(
                "([slider, x]) => Math.abs(slider.getBoundingClientRect().x - x) < 12",
                arg=[slider.element_handle(), x],
                timeout=5000,
            )

            # Click the right-hand map to inspect the point and zoom both maps.
            page.mouse.click(box["x"] + box["width"] * 0.6, y)
            page.wait_for_function(
                """() => [...Bokeh.documents[0].all_models].some(
                    plot => plot.type === 'Figure' && plot.title?.text?.startsWith('Lat ')
                )""",
                timeout=5000,
            )
            page.mouse.wheel(0, -200)

            # Keep the comparison pinned while advancing just B03 to April.
            page.get_by_text("B03", exact=True).first.click()
            page.get_by_role("slider", name="B03", exact=True).wait_for(timeout=5000)
            page.get_by_role("button", name="Next frame").click()
            updated_b04, updated_b03 = wait_for_maps(page, b03["peak"])
            assert updated_b04["peak"] == b04["peak"]
            assert updated_b03["peak"] == pytest.approx(2 * b03["peak"])
            assert updated_b04["bounds"] == updated_b03["bounds"]
            west, east, _, _ = updated_b04["bounds"]
            assert east - west < b04["bounds"][1] - b04["bounds"][0]

            page.get_by_role("button", name="Exit comparison").click()
            choices.wait_for(timeout=5000)
            slider.wait_for(state="hidden", timeout=5000)
            page.wait_for_function(
                """() => [...Bokeh.documents[0].all_models].some(plot =>
                    plot.type === 'Figure' && plot.renderers.filter(
                        r => r.visible && r.glyph?.type === 'Image'
                    ).length === 2
                )""",
                timeout=5000,
            )
            wait_for_raster(swipe)
            assert not errors
            browser.close()
    finally:
        viewer.close()


def test_one_drawing_crosses_the_divider_and_survives_reopening(scene, port):
    playwright = pytest.importorskip("playwright.sync_api")
    first = RasterLayer(scene, "B04")
    second = RasterLayer(scene, "B03")
    viewer = Explorer(layers=[first, second], basemap="None")
    viewer.compare_with(second)
    viewer.serve(port=port, threaded=True, open=False, verbose=False)
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(
                executable_path=os.environ.get("GEOSAVE_BROWSER"),
                args=["--no-sandbox"],
            )
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.goto(f"http://localhost:{port}/")
            slider = page.locator(".swipe-container .slider")
            slider.wait_for(timeout=60000)
            wait_for_maps(page)

            page.get_by_title("Draw a region", exact=False).last.click()
            box = slider.bounding_box()
            x = box["x"]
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
            page.get_by_role("button", name="Exit comparison").click()
            choices = page.get_by_role("combobox", name="Compare with")
            choices.wait_for(timeout=5000)
            geometry = viewer.drawn_geometry
            assert geometry is not None
            assert geometry.area > 0

            choices.click()
            page.get_by_role("option", name="B03").click(timeout=5000)
            slider.wait_for(timeout=5000)
            wait_for_maps(page)
            assert viewer.drawn_geometry == geometry
            browser.close()
    finally:
        viewer.close()
