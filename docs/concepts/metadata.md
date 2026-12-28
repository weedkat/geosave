# Metadata

GeoSave stores units, scaling, missing-data rules and class meanings on native
xarray objects using CF conventions.

| Information | Where it lives | Read | Write |
| --- | --- | --- | --- |
| CRS and grid | spatial coordinates | `.gs.crs`, `.gs.geobox` | — |
| nodata code | variable attrs (`_FillValue`) | `.gs.nodata` | assign it |
| scale and offset | variable attrs, or encoding after decoding | `band.attrs`, `band.encoding` | the same dictionaries |
| class names and colours | variable attrs | `.gs.class_map`, `.gs.color_map` | assign it |
| spectral band | variable attrs | `.gs.common_name`, `.gs.center_wavelength`, `.gs.full_width_half_max` | assign it |
| units, long name | variable attrs | `.gs.units`, `.gs.long_name` | assign it |
| RGB composite | Dataset attrs | `.gs.rgb` | assign it |
| dataset title, summary, keywords and license | Dataset attrs | `.gs.title`, `.gs.summary`, `.gs.keywords`, `.gs.license` | assign it |
| observation period | `start_datetime` and `end_datetime` coordinates | `.gs.timespan` | `.gs.composite` |
| temporal aggregation | variable attrs | `.gs.cell_methods` | `.gs.composite` |

Assigning a property changes the raster's `attrs` in place. Assign `None` to
remove one. Bands keep their own metadata, so loop over a Dataset to set it.

```python title="With a scene holding red and nir"
for name, wavelength in {"red": 0.665, "nir": 0.842}.items():
    scene[name].gs.center_wavelength = wavelength

scene.gs.title = "Forest cover"
```

A plain subset such as `scene[["red"]]` shares its attrs with `scene`, so call
`copy()` first to change only the subset.

## Observation periods

One acquisition can have a scalar `time` coordinate. A series has one label
per observation along `time`. A label can also stand for a period, such as
the month behind a composite. The `start_datetime` and `end_datetime`
coordinates then hold each period, under the names a STAC Item uses.

```python title="With a decoded series"
monthly = scene.gs.composite("MS", "median")
monthly.red.end_datetime  # the end of each month
monthly.red.gs.cell_methods  # "time: median"
```

Both coordinates follow a band through selection, so `monthly.red.gs.timespan`
covers the same months as `monthly.gs.timespan`. Without them, `.gs.timespan`
uses the earliest and latest labels as exact instants. `.gs.cell_methods` tells
how the values were aggregated.

Use datetime coordinates for labels and endpoints. Decode numeric CF time
coordinates before using them as dates. Rasters can store nanoseconds.
`.gs.timespan` uses Python datetimes, which have microsecond precision.
Reading the timespan or creating a region raises an error if converting an
endpoint would discard any finer precision.

## STAC properties

Use `with_properties` to load one value per time step. Each
property becomes a coordinate along `time`, and `eo:cloud_cover` is named
`eo_cloud_cover`.

```python title="With Items and a grid from Find imagery"
properties = [
    "eo:cloud_cover",
    {"key": "platform", "dtype": "str"},
    {"key": "start_datetime", "dtype": "datetime64[ns]", "nodata": "NaT"},
]
scene = gs.stac.load_dataset(items, geobox=grid, chunks={}, with_properties=properties)
clear = scene.sel(time=scene.eo_cloud_cover < 20)
```

ODC reads a bare name as `float32`. Request text and dates with a `dtype`.
When several Items form one observation, ODC combines their values. Its
default numeric average gives 30 for two Items with values 20 and 40.
Supply a `fuser` in the request to combine them another way.

New Items take their footprint and dates from the raster. The Dataset's
`title`, `summary`, `keywords` and `license` attrs become the Item's title,
description, keywords and license. Set other properties on the Item.

```python title="With the scene loaded above"
observation = scene.isel(time=0)
item = gs.stac.StacItem.from_ds(observation)
item.properties["eo:cloud_cover"] = observation.eo_cloud_cover.item()
```

## Declaring and decoding values

A sensor can store a measurement as a compact integer digital number (DN).
Declare how to read those numbers in the band's `attrs`, under their CF names.
The band still holds the stored values.

```python
import numpy as np
import xarray as xr

import geosave as gs

pixels = np.array([[1000, 0]], dtype="uint16")
scene = xr.Dataset({"red": (("y", "x"), pixels)})
scene.red.gs.nodata = 0
scene.red.attrs["scale_factor"] = 0.0001

measurements = scene.gs.mask_and_scale()
np.testing.assert_allclose(measurements.red, [[0.1, np.nan]])
```

Here a stored 1000 becomes 0.1 and a stored 0 becomes NaN. Decoding moves
the packing from `attrs` to `encoding`, so unchanged measurements are saved as
they were stored. `.gs.nodata` reads the code in the current values. Decoded
values use NaN and have none.

`scene["red"].gs.mask_and_scale()` decodes one band. Decode before stacking,
because `scene.to_dataarray("band")` drops each band's packing. Decoding applies
only what `attrs` declare. A band without nodata, scale or offset stays unchanged.

Python scale factors decode to `float64`, as CF advises. For reflectance,
`scene.gs.mask_and_scale(dtype="float32")` halves the memory and still saves the
stored integers. Keep `float64` when the offset is very large compared with the scale.

```python
assert scene.red.gs.nodata == 0
assert measurements.red.gs.nodata is None
assert measurements.red.encoding["_FillValue"] == 0
assert measurements.red.encoding["dtype"] == np.dtype("uint16")
```

A calculation drops the encoding. To store its result as integers, choose the
storage on the new band. Without a fill code, missing pixels cannot be stored
as integers.

```python
halved = measurements.red * 0.5
halved.encoding = {"dtype": "uint16", "scale_factor": 0.0001, "_FillValue": 0}
```

GeoSave leaves `valid_min`, `valid_max` and `valid_range` in `attrs` as
ordinary metadata. Apply a mask explicitly if you want to exclude values
outside those limits.

## Imagery and class rasters stay apart

Keep a class raster, such as a training target, in its own variable or
leaf. Applying an imagery scale factor to class IDs would change the labels.
Reserve a separate nodata value for missing labels.

Write class names once and select pixels by name with
[cf-xarray](https://cf-xarray.readthedocs.io/en/latest/flags.html). Each name
is a single word.

```python
labels = xr.DataArray(np.array([[0, 1]], dtype="uint8"), dims=("y", "x"))
labels.gs.class_map = {0: "water", 1: "trees"}

water = labels.cf == "water"
np.testing.assert_array_equal(water, [[True, False]])
```

Assign colours after the names with
`labels.gs.color_map = {0: "#0000FF", 1: "#00FF00"}`. Classes you leave out get
a colour when the band is drawn.

Remapping changes the pixel values and removes the old legend and nodata. Map
the nodata code like any other value, then declare the new nodata and names on
the result.

```python
target = labels.gs.remap({0: 1, 1: 2})
assert target.gs.class_map is None
target.gs.class_map = {1: "water", 2: "trees"}
```

For packed quality flags, one observation can have several flags set.
Use `scene.Fmask.cf == "cloud"` to select the HLS cloud bit. Such a band
has no single class name per value, so its `class_map` is `None`.

Each ID must fit the pixel dtype. Class 300 needs a wider dtype than `uint8`.

## Round trips

| Format | How it records observation time |
| --- | --- |
| Zarr | Keeps `time`, `start_datetime` and `end_datetime`. |
| NetCDF | Stores the period as CF bounds named `time_bnds`. Opening a file with CF time bounds restores both coordinates. |
| GeoTIFF / COG | Stores one timestamp in `TIFFTAG_DATETIME` and the period in `time_coverage_start` and `time_coverage_end`. Equal endpoints keep the fractional seconds of an instant. |

For NetCDF and Zarr, the writers add CF axis metadata to the stored grid
without changing the source coordinates. [Publishing a STAC Item](../guides/catalogs.md)
also describes the bands and class meanings alongside the asset links.
