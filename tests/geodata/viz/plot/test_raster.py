import subprocess
import sys

import holoviews as hv
import matplotlib
import numpy as np
import pytest
import xarray as xr
from geopy.exc import GeocoderUnavailable
from matplotlib.axes import Axes
from odc.geo.geobox import GeoBox

from geosave.geodata.region.geocode import Address
from geosave.geodata.region.region import GeoRegion
from tests.conftest import build_dataset as build_raster

matplotlib.use("agg")
hv.extension("matplotlib")


def geobox() -> GeoBox:
    return GeoBox.from_bbox(
        (500_000.0, 9_000_000.0, 500_040.0, 9_000_040.0),
        crs="EPSG:32749",
        shape=(4, 4),
        tight=True,
    )


@pytest.fixture
def optical() -> xr.Dataset:
    values = np.arange(16, dtype="uint16").reshape(4, 4) * 100
    raster = build_raster({"B04": (("y", "x"), values)}, geobox())
    raster.B04.attrs.update(scale_factor=1e-4, _FillValue=np.uint16(0))
    return raster


@pytest.fixture
def labels() -> xr.Dataset:
    """Class map whose class IDs are sparse, as a real land-cover product's are."""
    class_ids = np.array(
        [[0, 1, 8, 0], [1, 8, 0, 1], [8, 0, 1, 8], [0, 1, 8, 0]], dtype="uint8"
    )
    raster = build_raster({"landcover": (("y", "x"), class_ids)}, geobox())
    raster.landcover.gs.class_map = {0: "water", 1: "trees", 8: "snow"}
    raster.landcover.gs.color_map = {0: "#419bdf", 1: "#397d49", 8: "#b39fe1"}
    return raster


@pytest.fixture
def rgb() -> xr.Dataset:
    pixels = np.arange(16, dtype="uint16").reshape(4, 4)
    raster = build_raster(
        {
            "B04": (("y", "x"), pixels),
            "B03": (("y", "x"), pixels),
            "B02": (("y", "x"), pixels),
        },
        geobox(),
    )
    raster.gs.rgb = ("B04", "B03", "B02")
    return raster


def drawn_values(element) -> np.ndarray:
    return element.dimension_values(2)


def panel_axes(element) -> list[Axes]:
    return [axis for axis in hv.render(element).axes if axis.get_xlabel()]


class TestPacking:
    def test_draws_stored_values(self, optical: xr.Dataset) -> None:
        assert np.nanmax(drawn_values(optical.gs.plot("B04"))) == 1500

    def test_leaves_the_declared_fill_in_place(self, optical: xr.Dataset) -> None:
        assert not np.isnan(drawn_values(optical.gs.plot("B04"))).any()


def map_of(drawn) -> hv.RGB:
    """Return the map under a figure's legend."""
    return next(x for x in drawn if isinstance(x, hv.RGB))


class TestClassMap:
    def test_draws_each_class_in_its_colour(self, labels: xr.Dataset) -> None:
        red = map_of(labels.gs.plot("landcover")).dimension_values("R", flat=False)

        # The fixture's top-left pixel is water, #419bdf.
        assert red[0, 0] == pytest.approx(0x41 / 255)

    def test_names_every_class_in_a_legend(self, labels: xr.Dataset) -> None:
        drawn = labels.gs.plot("landcover")

        assert [x.label for x in drawn if isinstance(x, hv.Points)] == [
            "water",
            "trees",
            "snow",
        ]
        hv.render(drawn)

    def test_declared_nodata_draws_black_by_default(self) -> None:
        class_ids = np.array(
            [[0, 1, 8, 0], [1, 8, 0, 1], [8, 0, 1, 8], [0, 1, 8, 0]], dtype="uint8"
        )
        raster = build_raster({"cover": (("y", "x"), class_ids)}, geobox(), nodata=0)
        raster.cover.gs.class_map = {1: "trees", 8: "snow"}
        raster.cover.gs.color_map = {1: "#397d49", 8: "#b39fe1"}

        plot = raster.gs.plot("cover")
        drawn = map_of(plot)

        for channel in "RGB":
            assert drawn.dimension_values(channel, flat=False)[0, 0] == 0
        legend = hv.render(plot).legends[0]
        assert [text.get_text() for text in legend.get_texts()] == [
            "trees",
            "snow",
            "nodata",
        ]
        np.testing.assert_array_equal(
            legend.legend_handles[-1].get_facecolor()[0], [0, 0, 0, 1]
        )

    def test_custom_nodata_color_keeps_the_label_and_changes_only_the_plot(
        self, labels: xr.Dataset
    ) -> None:
        cover = labels.landcover
        cover.gs.nodata = 0
        cover.gs.class_map = {0: "unlabelled", 1: "trees", 8: "snow"}
        cover.gs.color_map = {0: "#000000"}

        plot = cover.gs.plot(nodata_color="#ff0080")
        drawn = map_of(plot)
        pixel = [drawn.dimension_values(c, flat=False)[0, 0] for c in "RGB"]
        np.testing.assert_allclose(pixel, [1, 0, 128 / 255])
        assert cover.gs.color_map[0] == "#000000"

        legend = hv.render(plot).legends[0]
        assert [text.get_text() for text in legend.get_texts()] == [
            "unlabelled",
            "trees",
            "snow",
        ]
        np.testing.assert_allclose(
            legend.legend_handles[0].get_facecolor()[0], [1, 0, 128 / 255, 1]
        )


class TestConstraints:
    def test_per_band_colour_interpretation_selects_rgb(self, rgb: xr.Dataset) -> None:
        assert isinstance(rgb.gs.plot(), hv.RGB)

    def test_dark_reflectance_is_stretched_to_fill_the_display(
        self, rgb: xr.Dataset
    ) -> None:
        # Reflectance sits well inside [0, 1]; drawn as-is it would be near black.
        reflectance = rgb.astype("float32") / 16 * 0.3
        reflectance.gs.rgb = ("B04", "B03", "B02")

        drawn = reflectance.gs.plot()

        assert float(np.nanmax(drawn.dimension_values("R"))) == 1.0


class TestOutput:
    def test_location_includes_the_centroid_even_offline(
        self, rgb: xr.Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        address = Address(
            "Semarang", city="Semarang", state="Central Java", country="Indonesia"
        )
        monkeypatch.setattr(GeoRegion, "reverse_geocode", lambda _: address)
        longitude, latitude = rgb.gs.region.lonlat
        centroid = f"{abs(latitude):.4f}°S  {longitude:.4f}°E"
        caption = panel_axes(rgb.gs.plot())[0].get_xlabel()
        assert caption == f"Semarang, Central Java, Indonesia\n{centroid}"

        def offline(_: GeoRegion) -> None:
            raise GeocoderUnavailable()

        monkeypatch.setattr(GeoRegion, "reverse_geocode", offline)
        caption = panel_axes(rgb.B04.gs.plot())[0].get_xlabel()
        assert caption == f"Place unavailable\n{centroid}"

    def test_location_can_be_skipped_without_hiding_dates(
        self, rgb: xr.Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            GeoRegion, "reverse_geocode", lambda _: pytest.fail("unexpected lookup")
        )
        dated = rgb.assign_coords(time=np.datetime64("2024-03-05"))
        plot = dated.gs.plot(show_location=False) + dated.B04.gs.plot(xlabel="Tile A")

        first, second = panel_axes(plot)
        assert first.get_xlabel().startswith("2024-03-05")
        assert second.get_xlabel() == first.get_xlabel() + "\nTile A"

    def test_saves_a_png(self, labels: xr.Dataset, tmp_path) -> None:
        written = tmp_path / "landcover.png"
        hv.save(labels.gs.plot("landcover"), written, backend="matplotlib", fmt="png")
        assert written.stat().st_size > 0

    def test_dated_plots_compose(self, rgb: xr.Dataset, labels: xr.Dataset) -> None:
        one = rgb.expand_dims(time=[np.datetime64("2024-03-05")])
        two = rgb.expand_dims(
            time=[np.datetime64("2024-03-05"), np.datetime64("2024-03-06")]
        )

        composed = one.gs.plot() + labels.gs.plot("landcover") + two.gs.plot()

        assert len(composed) == 4
        assert len(panel_axes(composed)) == 4


class TestVariables:
    def test_only_spatial_variables_can_be_drawn(self, optical: xr.Dataset) -> None:
        scene = optical.assign(sensor="Sentinel-2")
        assert np.nanmax(drawn_values(scene.gs.plot())) == 1500

        with pytest.raises(KeyError, match="sensor"):
            scene.gs.plot("sensor")

    def test_explicit_band_overrides_recorded_composite(self, rgb: xr.Dataset) -> None:
        plot = rgb.gs.plot("B04", xlabel="")
        assert isinstance(plot, hv.Image)
        np.testing.assert_array_equal(
            np.sort(drawn_values(plot)), np.sort(rgb.B04.values.ravel())
        )

    def test_rgb_draws_a_composite(self, rgb: xr.Dataset) -> None:
        assert isinstance(rgb.gs.plot(rgb=("B04", "B03", "B02")), hv.RGB)

    def test_several_variables_need_a_name_or_a_recorded_composite(
        self, rgb: xr.Dataset
    ) -> None:
        # Dropping the attrs also removes the recorded RGB channels.
        with pytest.raises(ValueError, match="records no composite"):
            rgb.drop_attrs().gs.plot()


def test_plot_import_leaves_matplotlib_current() -> None:
    """Figures display static: importing hvPlot must not leave bokeh current."""
    script = (
        "import holoviews as hv\n"
        "import geosave.geodata.viz.plot.raster\n"
        "print(hv.Store.current_backend)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "matplotlib"
