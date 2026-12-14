# gs.attrs

An attr group reads related [metadata](../concepts/metadata.md) as a single
value. It uses only the storage keys declared by that group. For example,
`CFFlags` reads class IDs and names from `flag_values` and `flag_meanings`.
The `class_map` and `color_map` properties map those IDs to names and colours.
A separate attribute called `class_map` stays untouched.

Use `.gs.write_packing(...)` and `.gs.write_flags(...)` for pixel metadata.
These methods check the band's dtype. On a decoded band, `.gs.write_packing(...)`
updates the encoding that tells the writer how to store its measurements.

For descriptive metadata, `stamp_attrs` replaces all of a group's keys and
`clear_attrs` removes them. Both change only the object's own attrs and
return a shallow copy that shares its pixels.

```python
import xarray as xr

import geosave as gs

band = xr.DataArray([[0, 1000]], dims=("y", "x"), attrs={"units": "1"})
spectral = gs.attrs.EOBand(common_name="red", center_wavelength=0.665)

red = gs.attrs.stamp_attrs(band, spectral)
cleared = gs.attrs.clear_attrs(red, gs.attrs.EOBand)

assert red.gs.spectral == spectral
assert cleared.attrs == band.attrs == {"units": "1"}
```

To change one descriptive field such as `units`, use xarray's
`band.assign_attrs(units="m")`. For Dataset discovery metadata, use
`scene.gs.write_acdd(...)`. Load the source STAC Collection separately with
`gs.stac.load_dataset(items, stamps=["collection"])`.

::: geosave.geodata.raster.attrs
    options:
      show_root_heading: false
      show_submodules: false
