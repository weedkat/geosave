# Metadata

A pixel value means nothing without its units, scaling, missing-data rule and,
for labels, its classes. GeoSave keeps this on the native objects, following
the CF conventions, so it survives operations and file round trips.

| Information | Where it lives | Read | Write |
| --- | --- | --- | --- |
| CRS and grid | spatial coordinates | `.gs.crs`, `.gs.geobox` | `.gs.reproject` |
| nodata | variable attrs (`_FillValue`) | `.gs.nodata` | `.gs.write_nodata` |
| scale and offset | variable attrs | `.gs.packing` | `.gs.write_packing` |
| class meanings and colours | variable attrs (`flag_values`, `flag_meanings`) | `.gs.flags` | `.gs.write_flags` |
| units, long name | variable attrs | `.gs.description` | native `attrs` |
| observation period | `start_datetime`, `end_datetime` coordinates | `.gs.timespan` | `.gs.write_time_bounds` |
| STAC properties | coordinates along `time` | `.gs.stac_properties` | `.gs.write_stac_property` |

Attr groups (`gs.attrs`) read related attrs as one validated value; there is
no second metadata store.

## Declaring is not converting

Writing metadata describes existing values; it never changes pixels.
Declaring `255` as nodata marks existing `255` pixels as missing. To convert,
call an operation: `.gs.mask_and_scale()` decodes stored integers to physical
values and keeps the storage encoding, so a writer packs them again.

## Imagery and labels stay apart

Reflectance and class IDs can share a grid but not a meaning. Keep labels in
their own variable or leaf: decoding scales imagery, and scaling a class ID
would change its class. Nodata in a label raster is missing data, not a class.

## Round trips

GeoTIFF, Zarr and NetCDF each store this metadata in their own way; GeoSave's
readers and writers translate it, so a raster reads back as it was written.
STAC Items carry it as `raster:bands`, `eo:bands` and `classification:classes`.
