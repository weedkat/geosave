"""Shared ingestion of region products and supplied observations."""

import dask.config
import numpy as np
import xarray as xr

from geosave.ml import (
    MaskAndScale,
    RasterIngestor,
    RasterPreprocessor,
    SCLCloudMask,
    SelectBands,
)
from tests.geodata.conftest import _refuse
from tests.geodata.products.stac.sentinel.test_s2_l2a import (
    REGION,
    create_region_product,
)


def test_clouds_are_an_auxiliary_output_and_never_change_measurements(tmp_path):
    product = create_region_product(tmp_path, bands=["B04", "SCL"])
    ingestor = RasterIngestor({"s2": product})
    process = RasterPreprocessor(
        [
            SCLCloudMask(source="s2", output="clouds", scl_source="qa"),
            SelectBands(["B04"], targets=["s2"]),
            MaskAndScale(targets=["s2"]),
        ]
    )
    with dask.config.set(scheduler=_refuse):
        raw = ingestor(REGION)
        fetched = process(raw.rasters)
        supplied = raw.rasters["s2"]
        data = {"s2": supplied[["B04"]], "qa": supplied[["SCL"]]}
        resolved = ingestor(rasters=data)
        assert resolved.rasters["s2"] is data["s2"]
        local = process(resolved.rasters)

    assert list(raw.rasters) == ["s2"]
    assert list(supplied.data_vars) == ["B04", "SCL"]
    assert supplied.B04.dtype == np.uint16
    assert list(fetched) == ["s2", "clouds"]
    assert list(fetched["s2"].data_vars) == ["B04"]
    assert fetched["clouds"].dtype == bool
    assert fetched["clouds"].name == "clouds"
    assert fetched["clouds"].gs.geobox == fetched["s2"].gs.geobox
    np.testing.assert_allclose(fetched["s2"].B04, 0.1)
    np.testing.assert_array_equal(
        fetched["clouds"].isel(time=0),
        np.array([[False, True], [True, False]]).repeat(2, axis=0).repeat(2, axis=1),
    )
    for key in fetched:
        xr.testing.assert_identical(fetched[key], local[key])


def test_materialize_only_pending_products(tmp_path):
    ingestor = RasterIngestor({"s2": create_region_product(tmp_path)})
    supplied = xr.DataArray([1, 2]).chunk()
    raw = ingestor(REGION, rasters={"aux": supplied})
    assert raw.pending == ("s2",)

    memory = raw.materialize()
    staged = raw.materialize(tmp_path)

    assert raw.rasters["s2"].B04.chunks is not None
    assert memory["s2"].B04.chunks is None
    assert staged["s2"].B04.chunks is not None
    xr.testing.assert_identical(staged["s2"].compute(), memory["s2"])

    for result in (memory, staged):
        assert result["aux"] is supplied
        resolved = ingestor(rasters=result)
        assert resolved.pending == ()
        assert resolved.materialize(tmp_path) is resolved.rasters
