# Metadata

GeoSave stores units, scaling, missing-data rules and class meanings on native
xarray objects using CF conventions.

| Information | Where it lives | Read | Write |
| --- | --- | --- | --- |
| CRS and grid | spatial coordinates | `.gs.crs`, `.gs.geobox` | `.gs.reproject` |
| nodata | variable attrs (`_FillValue` or a single `missing_value`) | `.gs.nodata` | `.gs.write_nodata` |
| scale, offset and valid limits | variable attrs | `.gs.packing` | `.gs.write_packing` |
| class meanings and colours | variable attrs (`flag_values`, `flag_meanings`) | `.gs.flags` | `.gs.write_flags` |
| units, long name | variable attrs | `.gs.description` | native `attrs` |
| dataset title, summary and license | Dataset attrs | `.gs.acdd` | `.gs.write_acdd` |
| linked STAC Collection and extension schemas | Dataset attrs | `.gs.stac_collection`, `.gs.stac_extensions` | `stamps=["collection"]` when loading Items |
| observation period | `start_datetime`, `end_datetime` coordinates | `.gs.timespan` | `.gs.write_time_bounds` |

[Attr groups](../reference/attrs.md) read related attrs as one validated value.

## Observation periods

One acquisition can have a scalar `time` coordinate. A series has one label
per observation along `time`. The optional `start_datetime` and
`end_datetime` coordinates describe the period each observation covers.
Each label can have its own pair, or all labels can share two scalar endpoints.
Without explicit endpoints, `.gs.timespan` uses the earliest and latest
labels as exact instants. An empty time selection has no timespan, even
when shared endpoints remain on the raster.

Use datetime coordinates for labels and endpoints. Decode numeric CF time
coordinates before using them as dates. Rasters can store nanoseconds.
`.gs.timespan` uses Python datetimes, which have microsecond precision.
Reading the timespan or creating a region raises an error if converting an
endpoint would discard any finer precision.

- `series.gs.composite("MS", "median")` reduces decoded observations into
  monthly bins and records their boundaries.
- `monthly.gs.write_time_bounds("MS")` adds those boundaries to existing
  month-start labels without changing the pixels.
- When [loading Items](../guides/find-imagery.md#load-onto-a-grid),
  `stamps=["observation_period"]` uses the earliest start and latest end
  of the Items in each time step. For interval Items, also pass
  `with_properties=PERIOD_REQUESTS` from
  `geosave.geodata.products.stac.stamps.period`. An instant uses its time label
  for both endpoints.

## STAC properties

Use `with_properties` to load one value per time step. Add
`stamps=["properties"]` to make each loaded property a coordinate, keeping
it out of the raster bands when you publish. ODC names `eo:cloud_cover`
`eo_cloud_cover` by default. You can choose a shorter name in the request.

```python title="With Items and a grid from Find imagery"
scene = gs.stac.load_dataset(
    items,
    geobox=grid,
    chunks={},
    with_properties=[{"key": "eo:cloud_cover", "name": "cloud"}],
    stamps=["properties"],
)
```

When several Items form one observation, ODC combines their properties.
For example, its default numeric average gives cloud cover of 30 for two
Items with values 20 and 40. Select one observation before reading its
properties. `.gs.read_stac_properties()` loads only the marked coordinates
and leaves the pixels lazy.

The `stac_property` attribute keeps the original key through a later
`.rename()`. Each key needs its own coordinate. If two keys such as `eo:cloud_cover` and
`eo_cloud_cover` would share a name, give them distinct names in the load
request. Avoid names already used by bands or coordinates such as `time`.

GeoSave omits missing scalar properties and preserves literal text such as
`"nan"`. When building a new Item, the region supplies `datetime` or
`start_datetime` and `end_datetime`. Set these through the raster's dates
and bounds. The properties `created` and `updated` describe the metadata
itself. Supply a datetime or ISO timestamp and GeoSave converts it to UTC.

The separate `"collection"` stamp stores the linked Collection metadata
and extension schema URLs in Dataset attrs.

## Declaring and decoding values

A sensor can store a measurement as a compact integer digital number (DN).
Open a raster with `mask_and_scale=False` to keep those numbers for cropping,
selection or masking. Use `mask_and_scale=True` on open, or call
`.gs.mask_and_scale()` later, when an operation needs physical measurements.
The band's metadata determines the conversion. The dtype alone cannot tell
you whether pixels are decoded.

Here the file uses `uint16` codes. Stored zero means missing, while a measured
zero comes from DN 2.

```python
import numpy as np
import xarray as xr

import geosave as gs

pixels = xr.DataArray(np.array([[0, 2, 4, 6]], dtype="uint16"), dims=("y", "x"))
packing = gs.attrs.CFPacking(
    fill_value=0,
    valid_range=[1, 4],
    scale_factor=np.float32(0.5),
    add_offset=np.float32(-1),
)

stored = pixels.gs.write_packing(packing)
keep = xr.DataArray([[True, True, False, True]], dims=("y", "x"))

masked = stored.gs.mask(keep)

assert masked.dtype == np.uint16
np.testing.assert_array_equal(masked, [[0, 2, 0, 6]])

decoded = stored.gs.mask_and_scale()

assert decoded.dtype == np.float32
np.testing.assert_allclose(decoded, [[np.nan, 0, 1, np.nan]])
np.testing.assert_allclose(decoded.gs.mask(keep), [[np.nan, 0, np.nan, np.nan]])
```

1. **Declare** how to read existing pixels with `.gs.write_packing(...)`.
   Use `.gs.write_nodata(...)` to set just the missing code. Neither method
   changes pixel values. Integer bands require an exactly representable code.
2. **Decode** with `.gs.mask_and_scale()` before reducing measurements.
   GeoSave excludes the fill, every `missing_value`, and values outside
   the inclusive `valid_range` or `valid_min` and `valid_max`. Here only
   `2` and `4` survive. Applying `value * 0.5 - 1` gives `0` and `1`.
3. **Mask** with `.gs.mask(keep)` at either step. Stored integers use their
   declared code. To change it, pass an unused code as `fill=`. Existing
   missing pixels get the new code too. Decoded measurements keep missing
   pixels as NaN.
4. **Write** with a [GeoSave writer](../guides/read-write.md#rasters).
   Decoding moves the storage declarations from `attrs` into `encoding`.
   Calling `.gs.mask_and_scale()` again leaves the measurements unchanged.
   On a decoded band, `.gs.write_nodata(...)` changes the code used when
   writing. Choose one before writing missing measurements to an integer
   file if the original band had no single code.

## Imagery and class rasters stay apart

Keep a class raster, such as a training target, in its own variable or
leaf. Applying an imagery scale factor to class IDs would change the labels.
Reserve a separate nodata value for missing labels.

For example, open the [training labels](../assets/training-labels.tif)
and count the share of each class. `gs.class_percent` reads the pixels
and excludes the declared nodata code, 255 in this file.

```python
import geosave as gs

labels = gs.open_raster("training-labels.tif")["label"]
percent = gs.class_percent(labels)
percent[percent > 0].round(2)
```

```text
trees          18.18
crops          18.35
scrub          47.06
bare_ground    16.41
Name: percent, dtype: float64
```

Use `band.gs.write_flags(class_map={0: "water", 1: "trees"})` to name class
IDs. Pass `color_map={0: "#0000FF", 1: "#00FF00"}` to choose their colours.
Read the mappings from `band.gs.flags.class_map` and `band.gs.flags.color_map`
on the returned band.

Each ID must fit both the current pixels and the file dtype exactly. For example,
decoding a `uint8` label band to mask missing values leaves its storage
dtype in the encoding. Class 300 still requires a wider storage dtype.

## Round trips

| Format | How it records observation time |
| --- | --- |
| Zarr | Keeps the `time`, `start_datetime` and `end_datetime` coordinates. |
| NetCDF | Stores periods as CF bounds on `time`. Shared endpoints expand to one pair per label. GeoSave restores the two coordinates on read. |
| GeoTIFF / COG | Stores one timestamp in `TIFFTAG_DATETIME` at whole-second precision and the period in `time_coverage_start` and `time_coverage_end`. |

For NetCDF and Zarr, the writers add CF axis metadata to the stored grid
without changing the source coordinates. [Publishing a STAC Item](../guides/catalogs.md)
also describes the bands and class meanings alongside the asset links.
