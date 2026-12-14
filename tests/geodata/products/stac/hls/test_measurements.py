"""Landsat and Sentinel-2 HLS measurements on the same 30 m grid."""

import numpy as np
import pytest
from odc.geo.geobox import GeoBox
from rasterio.transform import from_origin

import geosave as gs
from tests.conftest import build_dataset
from tests.geodata.conftest import create_file_items


@pytest.mark.parametrize(
    ("product_class", "decoded_b10"),
    [(gs.products.HLSL30, 25.0), (gs.products.HLSS30, 0.25)],
)
def test_hls_preserves_raw_values_and_describes_each_measurement(
    tmp_path, product_class, decoded_b10
):
    grid = GeoBox((2, 2), from_origin(500000, 10000, 30, 30), "EPSG:32649")
    region = gs.GeoRegion.from_geometry(grid.extent)
    bands = {
        "B04": np.full((2, 2), 1500, dtype="int16"),
        "B10": np.full((2, 2), 2500, dtype="int16"),
        "SZA": np.full((2, 2), 4200, dtype="uint16"),
        "Fmask": np.array([[0, 2], [34, 255]], dtype="uint8"),
    }
    paths = {}
    for name, values in bands.items():
        data = build_dataset({name: (("y", "x"), values)}, grid)
        paths[name] = gs.io.write_cog(data, tmp_path / f"{name}.tif")

    product = product_class(bands=list(bands))
    item = next(create_file_items(paths, collection=product.collection))
    raw = product.load(region, items=[item], geobox=grid)

    assert raw.B04.chunks and raw.B04.gs.nodata == -9999
    assert raw.SZA.dtype == np.uint16 and raw.SZA.gs.nodata == 40000
    assert raw.Fmask.dtype == np.uint8 and raw.Fmask.gs.nodata == 255
    assert raw.Fmask.gs.flags.flag_masks[0] == 2
    np.testing.assert_array_equal(raw.Fmask[0], bands["Fmask"])
    np.testing.assert_array_equal(raw.B10[0], bands["B10"])

    decoded = raw[["B04", "B10", "SZA"]].gs.mask_and_scale()
    np.testing.assert_allclose(decoded.B04, 0.15)
    np.testing.assert_allclose(decoded.B10, decoded_b10)
    np.testing.assert_allclose(decoded.SZA, 42)
