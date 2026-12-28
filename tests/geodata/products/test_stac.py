"""Collection-independent STAC acquisition and explicit Item selection."""

from datetime import datetime

import numpy as np
import pytest

import geosave as gs
from tests.geodata.products.sentinel.test_s2_l2a import (
    GRID,
    REGION,
    write_item,
)
from tests.geodata.stac.conftest import local_catalog as local_catalog


class RedBand(gs.products.StacProduct):
    name = "Red band"

    @property
    def provider_config(self) -> gs.products.Provider:
        return gs.products.Provider(
            open_client=lambda: gs.stac.StacClient("https://example.invalid"),
            collection="sentinel-2-l2a",
            stac_cfg={"assets": {}, "aliases": {"red": "B04"}},
        )


def test_selected_items_skip_search_and_keep_per_item_values_and_properties(tmp_path):
    provider = "planetary_computer"
    early = write_item(
        tmp_path,
        provider,
        red=np.zeros((4, 4), dtype="uint16"),
        scl=np.full((2, 2), 9, dtype="uint16"),
    )
    late = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 1),
        scl=np.full((2, 2), 4, dtype="uint16"),
    )
    for item, cover in [(early, 90), (late, 20)]:
        item.properties["eo:cloud_cover"] = cover
        item.assets["B04"].extra_fields["raster:bands"] = [
            {"data_type": "uint16", "nodata": 0, "scale": 1e-4}
        ]
    product = RedBand(
        bands=["red"],
        with_properties=["eo:cloud_cover"],
        groupby="id",
        resolution=60,
    )
    raw = product.load(REGION, items=[early, late], geobox=GRID)
    assert raw.gs.geobox == GRID
    assert raw.gs.spatial_vars == ("red",)
    assert raw.eo_cloud_cover.dims == ("time",)
    assert raw.red.attrs["scale_factor"] == 1e-4
    assert raw.red.dtype == np.uint16
    np.testing.assert_array_equal(raw.red[:, 0, 0], [0, 2000])
    np.testing.assert_array_equal(raw.eo_cloud_cover, [90, 20])

    s2 = gs.products.Sentinel2L2A(bands=["B04", "SCL"], groupby="id")
    observations = s2.load(REGION, items=[early, late], geobox=GRID)
    np.testing.assert_array_equal(observations.B04[:, 0, 0], [0, 2000])
    np.testing.assert_array_equal(observations.SCL[:, 0, 0], [9, 4])


def test_query_includes_the_region_and_collection_parameters():
    product = RedBand(
        bands=["red"],
        filter="eo:cloud_cover < 15",
        sortby=["-properties.datetime"],
        limit=2,
        max_items=3,
    )

    query = product.build_query(REGION)

    assert query.collections == ["sentinel-2-l2a"]
    assert query.intersects and query.filter
    assert REGION.timespan is not None
    assert query.datetime == tuple(REGION.timespan)
    assert query.sortby == [{"field": "properties.datetime", "direction": "desc"}]
    assert (query.limit, query.max_items) == (2, 3)


def test_both_loaders_apply_product_load_options(local_catalog):
    client, region, grid, _ = local_catalog

    class FloatReflectance(gs.products.StacProduct):
        @property
        def provider_config(self) -> gs.products.Provider:
            return gs.products.Provider(
                open_client=lambda: client, collection="local", stac_cfg={}
            )

        def build_load_options(self, items):
            options = super().build_load_options(items)
            options["dtype"] = "float32"
            return options

    product = FloatReflectance(bands=["red"])
    scene = product.load(region, geobox=grid)
    tree = product.load_tree(region)

    assert scene.red.dtype == np.float32
    assert tree["grid_0"].red.dtype == np.float32


def test_partial_resampling_keeps_other_measurement_defaults(tmp_path):
    values = np.arange(1, 17, dtype="uint16").reshape(4, 4) * 100
    item = write_item(tmp_path, "element84", red=values, green=values)
    product = gs.products.Sentinel2L2A(
        provider="element84",
        bands=["B04", "B03", "SCL"],
        resampling={"B03": "nearest"},
    )

    scene = product.load(REGION, geobox=GRID.zoom_out(0.5), items=[item])

    np.testing.assert_array_equal(scene.B04[0, 0, :4], [100, 125, 175, 225])
    np.testing.assert_array_equal(scene.B03[0, 0, :4], [100, 100, 200, 200])
    np.testing.assert_array_equal(scene.SCL[0, 0], [4, 4, 4, 4, 9, 9, 9, 9])


@pytest.mark.parametrize(
    ("product_class", "band"),
    [
        (gs.products.Sentinel2L2A, "SCL"),
        (gs.products.HLSL30, "Fmask"),
        (gs.products.HLSS30, "Fmask"),
    ],
)
def test_quality_bands_default_to_nearest_unless_explicitly_overridden(
    product_class, band, tmp_path
):
    item = write_item(tmp_path, "planetary_computer")
    product = product_class(bands=["B04", band], resampling="cubic")
    assert product.build_load_options([item])["resampling"] == {
        "*": "cubic",
        band: "nearest",
    }

    product = product_class(bands=["B04", band], resampling={band: "mode"})
    assert product.build_load_options([item])["resampling"] == {
        "*": "bilinear",
        band: "mode",
    }
