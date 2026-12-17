"""Follow the published biomass Items from the data panel to the chart."""

import os
import runpy
import socket

import pytest

import geosave as gs

pytestmark = pytest.mark.slow


@pytest.fixture
def biomass_page(tmp_path, pytestconfig):
    playwright = pytest.importorskip("playwright.sync_api")
    example = runpy.run_path(
        str(pytestconfig.rootpath / "examples/explorer_biomass.py")
    )
    catalog, districts = example["build_data"](tmp_path)
    viewer = gs.Explorer(
        tables={"Districts": districts}, catalogs={"Items": catalog}, basemap="None"
    )
    viewer.tables["Districts"].selection = [0, 1, 2]
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]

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
            yield page, playwright.expect
            browser.close()
            assert errors == []
    finally:
        viewer.close()


def test_table_membership_and_floating_layer_menu(biomass_page):
    page, expect = biomass_page
    checks = page.locator('.tabulator-row:visible input[type="checkbox"]')
    checks.first.wait_for(timeout=60000)
    name = page.get_by_role("button", name="Biomass", exact=True)
    expect(name).to_have_count(0)
    for index in (0, 1, 2):
        checks.nth(index).click()
    expect(name).to_contain_text("3 rasters · 2 passes", timeout=10000)
    name.dblclick()
    field = page.get_by_role("textbox", name="Group name")
    field.fill("August")
    field.press("Enter")
    august = page.get_by_role("button", name="August", exact=True)
    expect(august).to_be_visible()
    more = page.get_by_role("button", name="Actions for August")
    interval = page.get_by_role("combobox", name="Interval")
    before = interval.bounding_box()
    more.click()
    action = page.get_by_role("button", name="Time series", exact=True)
    expect(action).to_be_visible()
    assert interval.bounding_box() == before
    page.keyboard.press("Escape")
    expect(action).to_be_hidden()
    more.click()
    action.click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("combobox").click()
    page.get_by_role("option", name="Riverbend").click()
    expect(dialog).to_contain_text("Mean 90.06 Mg/ha", timeout=15000)
    # Tap the later date on the native plot.
    canvas = dialog.locator("canvas").first
    bounds = canvas.bounding_box()
    page.mouse.click(
        bounds["x"] + bounds["width"] * 0.9, bounds["y"] + bounds["height"] / 2
    )
    expect(dialog).to_contain_text("26 Aug 2025")
    dialog.get_by_role("button", name="Show on map").click()
    expect(dialog).to_be_hidden()
    player = page.get_by_role("slider", name="August · Riverbend")
    expect(player).to_have_attribute("aria-valuetext", "26 Aug 2025 · 1 raster")
    page.get_by_role("button", name="Expand August").click()
    page.get_by_role("button", name="Show on map West-01").click()
    expect(player).to_have_attribute("aria-valuetext", "21 Aug 2025 · 2 rasters")
    page.get_by_role("button", name="Exclude East-01").click()
    expect(player).to_have_attribute("aria-valuetext", "21 Aug 2025 · 1 raster")


def test_inspecting_items_is_independent_of_membership_and_time(biomass_page):
    page, expect = biomass_page
    checks = page.locator('.tabulator-row:visible input[type="checkbox"]')
    ids = page.locator('.tabulator-row:visible [tabulator-field="id"]')
    ids.nth(1).click(timeout=60000)
    expect(page.get_by_role("heading", name="East-01")).to_be_visible()
    expect(page.get_by_text("Outside the workspace")).to_be_visible()
    expect(checks.nth(1)).not_to_be_checked()

    page.locator('.tabulator-header:visible input[type="checkbox"]').click()
    expect(page.get_by_text("In the selected interval", exact=True)).to_be_visible()
    page.get_by_role("button", name="Expand Biomass").click()
    page.get_by_role("button", name="Inspect West-01", exact=True).click()
    expect(page.get_by_role("heading", name="West-01")).to_be_visible()
    page.get_by_role("tab", name="Assets").click()
    expect(page.get_by_text("340 × 384 pixels")).to_be_visible()
    page.get_by_role("button", name="Inspect East-02", exact=True).click()
    expect(page.get_by_text("Outside the selected interval")).to_be_visible()
    time = page.get_by_role("slider", name="Biomass", exact=True)
    expect(time).to_have_attribute("aria-valuetext", "21 Aug 2025 · 2 rasters")

    page.get_by_role("button", name="Show on map East-02").click()
    expect(time).to_have_attribute("aria-valuetext", "26 Aug 2025 · 3 rasters")
    expect(page.get_by_text("In the selected interval", exact=True)).to_be_visible()
    page.get_by_role("button", name="Exclude East-02").click()
    expect(page.get_by_text("Excluded", exact=True)).to_be_visible()
    expect(checks.nth(3)).to_be_checked()
    page.get_by_role("button", name="Biomass", exact=True).click()
    expect(page.get_by_text("West-02, West-03", exact=True)).to_be_visible()


def test_calendar_composites_and_pass_coverage(biomass_page):
    page, expect = biomass_page

    def choose(label, value):
        page.get_by_role("combobox", name=label).click()
        page.get_by_role("option", name=value).click()

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    page.locator('.tabulator-header:visible input[type="checkbox"]').click(
        timeout=60000
    )
    expect(page.get_by_text("10 rasters · 6 passes")).to_be_visible(timeout=10000)
    expect(page.get_by_role("combobox", name="Interval")).to_contain_text("Day")
    header = page.locator(".header").filter(has=page.get_by_role("slider"))
    expect(header).to_be_visible()
    click("Next frame")
    expect(header.get_by_role("slider")).to_have_attribute(
        "aria-valuetext", "22 Aug 2025 · No rasters"
    )
    choose("Clip to polygon", "Riverbend")
    choose("Interval", "Week")
    expect(header.get_by_role("slider")).to_have_attribute(
        "aria-valuetext", "Week of 18 Aug 2025 · 2 rasters"
    )
    choose("Interval", "Year")
    expect(header.get_by_role("slider")).to_have_attribute(
        "aria-valuetext", "2025 · 10 rasters"
    )
    choose("Interval", "Month")
    choose("Composite", "Mean")
    click("Time series")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Mean 87.04 Mg/ha", timeout=10000)
    click("Show on map")

    choose("Interval", "Observation")
    click("Time series")
    dialog.get_by_role("button", name="Records").click()
    records = dialog.get_by_role("table", name="Biomass observations")
    gap = records.get_by_role("row").filter(has_text="East-04")
    expect(gap).to_contain_text("No data")
    expect(records.get_by_role("row").filter(has_text="West-02")).to_contain_text(
        "85.53"
    )
    afternoon = records.get_by_role("row").filter(has_text="West-03")
    expect(afternoon).to_contain_text("108.75")
    afternoon.get_by_role("button").click()
    expect(dialog).to_contain_text("62.9% coverage")
    click("Show on map")
    player = page.get_by_role("slider", name="Biomass · Riverbend")
    expect(player).to_have_attribute("aria-valuetext", "2025-08-26 07:45")
    click("Open contextbar")
    choose("Interval", "Day")
    expect(player).to_have_attribute("aria-valuetext", "26 Aug 2025 · 3 rasters")
    expect(page.get_by_text("West-02, East-02, West-03", exact=True)).to_be_visible()
    click("Clear clip")
    expect(page.get_by_role("slider", name="Biomass", exact=True)).to_be_visible()


def test_table_checks_and_vector_filters_control_the_same_map(biomass_page):
    page, expect = biomass_page
    checks = page.locator('.tabulator-row:visible input[type="checkbox"]')
    checks.first.click(timeout=60000)
    group = page.get_by_role("button", name="Biomass", exact=True)
    expect(group).to_contain_text("1 raster · 1 pass")
    group.dblclick()
    editor = page.get_by_role("textbox", name="Group name")
    editor.fill("Field survey")
    editor.press("Enter")
    checks.nth(1).click()
    expect(page.get_by_role("button", name="Field survey", exact=True)).to_contain_text(
        "2 rasters · 1 pass"
    )
    page.get_by_role("tab", name="Districts", exact=True).click()
    page.get_by_role("checkbox", name="Filters", exact=True).click()
    search = page.locator(
        '.tabulator-header:visible [tabulator-field="name"] .tabulator-header-filter input'
    )
    search.fill("Riverbend")
    search.press("Enter")
    expect(page.get_by_text("1 of 3 shown")).to_be_visible()
    page.get_by_role("button", name="Expand Districts").click()
    page.get_by_role("button", name="Inspect Riverbend").click()
    expect(page.get_by_role("heading", name="Riverbend")).to_be_visible()
    expect(page.get_by_role("button", name="Inspect East Bank")).to_have_count(0)
    page.get_by_role("tab", name="Attributes").click()
    page.get_by_role("button", name="Back", exact=True).click()
    page.get_by_role("button", name="Clip to checked · Riverbend").click()
    expect(page.get_by_role("combobox", name="Clip to polygon")).to_have_value(
        "Riverbend · Districts"
    )
    search.fill("")
    search.press("Enter")
    expect(page.get_by_text("3 features", exact=True)).to_be_visible()
    expect(page.get_by_role("combobox", name="Clip to polygon")).to_have_value(
        "Riverbend · Districts"
    )

    page.get_by_role("button", name="Actions for Field survey").click()
    page.get_by_role("button", name="Remove group").click()
    page.get_by_role("tab", name="Items", exact=True).click()
    expect(checks.first).not_to_be_checked()
    expect(checks.nth(1)).not_to_be_checked()
    expect(page.get_by_role("combobox", name="Interval")).to_have_count(0)


def test_header_check_opens_only_filtered_items(biomass_page):
    page, expect = biomass_page
    select_all = page.locator('.tabulator-header:visible input[type="checkbox"]')
    select_all.wait_for(timeout=60000)
    dates = page.get_by_text("Dates", exact=True).first
    expect(dates).to_have_count(0)
    page.get_by_role("checkbox", name="Filters", exact=True).click()
    search = page.locator(
        '.tabulator-header:visible [tabulator-field="pass_id"] .tabulator-header-filter input'
    )
    search.fill("A02")
    search.press("Enter")
    expect(page.locator(".tabulator-row:visible")).to_have_count(2)
    expect(dates).to_have_count(0)
    tile = page.locator(
        '.tabulator-header:visible [tabulator-field="id"] .tabulator-header-filter input'
    )
    tile.press_sequentially("West")
    expect(page.locator(".tabulator-row:visible")).to_have_count(1)
    expect(page.locator(".tabulator-row:visible")).to_contain_text("West-02")
    tile.press("Control+a")
    tile.press("Backspace")
    expect(page.locator(".tabulator-row:visible")).to_have_count(2)
    select_all.click()
    expect(page.get_by_text("2 rasters · 1 pass")).to_be_visible()
