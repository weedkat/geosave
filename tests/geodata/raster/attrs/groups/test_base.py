"""What an attr group is: its keys, and the attrs it writes."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from geosave.geodata.raster import attrs


@pytest.mark.parametrize(
    "group,stored",
    [
        (
            attrs.CFPacking,
            {
                "scale_factor": np.float32(1e-4),
                "add_offset": np.float32(0),
                "_FillValue": np.uint16(0),
            },
        ),
        (
            attrs.CFFlags,
            {"flag_values": np.array([0, 1], "uint8"), "flag_meanings": "bg palm"},
        ),
        (attrs.CFPacking, {"valid_range": np.array([1, 100], "int16")}),
    ],
)
def test_unchanged_numpy_attrs_are_written_as_stored(group, stored):
    written = group.from_attrs(stored).to_attrs()

    assert written.keys() == stored.keys()
    for key, value in stored.items():
        assert type(written[key]) is type(value)
        np.testing.assert_array_equal(written[key], value)
        assert np.asarray(written[key]).dtype == np.asarray(value).dtype


def test_declared_and_restamped_packing_decode_at_the_given_precision():
    band = xr.DataArray(
        np.array([1000, 0], "uint16"),
        dims="x",
        attrs={"scale_factor": np.float32(1e-4), "_FillValue": np.uint16(0)},
    )
    packing = attrs.CFPacking(
        scale_factor=band.attrs["scale_factor"], fill_value=band.attrs["_FillValue"]
    )

    declared = band.gs.write_packing(packing)
    stamped = attrs.stamp_attrs(band, band.gs.packing)
    decoded = xr.decode_cf(stamped.to_dataset(name="band")).band
    measurements = declared.gs.mask_and_scale()

    assert type(packing.to_attrs()["_FillValue"]) is np.uint16
    assert measurements.dtype == decoded.dtype == np.float32
    np.testing.assert_allclose(measurements, [0.1, np.nan])


def test_changed_numpy_attr_is_written_as_the_new_value():
    packing = attrs.CFPacking.from_attrs(
        {
            "scale_factor": np.float32(1e-4),
            "_FillValue": np.uint16(0),
            "missing_value": np.array([1, 2], "uint16"),
        }
    )
    assert packing is not None

    changed = packing.model_copy(update={"fill_value": 5, "missing_value": None})

    assert changed.to_attrs() == {"scale_factor": np.float32(1e-4), "_FillValue": 5}
