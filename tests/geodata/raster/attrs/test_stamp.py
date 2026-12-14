"""Writing one attr group onto an xarray object."""

from __future__ import annotations

import dask.config

from geosave.geodata.raster import attrs
from tests.geodata.raster.attrs.conftest import _band
from tests.geodata.conftest import _refuse


def test_replacing_and_clearing_packing_preserves_lazy_pixels_and_other_attrs() -> None:
    band = _band(nodata=5).chunk()
    packing = attrs.CFPacking(fill_value=0)

    with dask.config.set(scheduler=_refuse):
        stamped = attrs.stamp_attrs(band, packing)
        cleared = attrs.clear_attrs(stamped, attrs.CFPacking)

    assert band.attrs == {"units": "1", "nodata": 5}
    assert stamped.attrs == {"units": "1", "_FillValue": 0}
    assert stamped.gs.packing == packing
    assert cleared.attrs == {"units": "1"}

    assert cleared.x.attrs == {"axis": "X"}
    assert cleared.data is stamped.data is band.data
