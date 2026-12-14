# Prepare imagery

Use [sample-scene.tif](../assets/sample-scene.tif) from
[First map](../get-started/quickstart.md) to make a 20 m vegetation map of
a smaller area. Run the first four steps in order with the base install.
The [cloud masking example](#indices-and-masks) uses a separate time series
with a quality band.

## Crop

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
region = gs.GeoRegion.from_bbox((-121.815, 38.525, -121.800, 38.540))

area = scene.gs.crop(region.extent)
area.sizes["y"], area.sizes["x"]
```

```text
(169, 134)
```

Cropping keeps the source pixel spacing and masks pixels outside the
geometry. Pass a GeoDataFrame of boundaries directly as `scene.gs.crop(fields)`.
Use `mask=False` to keep all pixels in the rectangular window. An integer
band needs a declared [nodata code](../concepts/metadata.md#declaring-and-decoding-values)
for masking.

## Decode stored values

```python
reflectance = area.gs.mask_and_scale()
gs.summary(reflectance[["red", "nir"]]).round(4)
```

```text
     minimum  maximum    mean  stddev  valid_percent
red   0.0101   0.6164  0.1635  0.0872        96.0744
nir   0.0137   0.6433  0.3382  0.0892        96.0744
```

In this image, zero means missing and the reflectance scale is 0.0001.
`mask_and_scale` applies that conversion lazily and remembers the storage
encoding for writers. `gs.summary` reads the selected bands to calculate
the statistics. The masked edges of the crop count against the valid
percentage.

## Put rasters on one grid

```python
coarse = area.gs.geobox.zoom_out(2)
resampled = reflectance.gs.reproject(coarse, resampling="average")
assert resampled.gs.geobox == coarse
resampled.gs.resolution
```

```text
Resolution(x=20, y=-20)
```

Reprojection samples values onto a [destination grid](../concepts/grids.md).
Use `"average"` to aggregate reflectance into coarser cells. For class
labels, the default `"nearest"` preserves class IDs. Align labels with an
existing image using `labels.gs.reproject(image.gs.geobox, resampling="nearest")`.

If the destination extends beyond an integer raster, each band needs a
nodata code. For labels with classes 0 to 8 and no existing nodata code,
use `labels = labels.gs.write_nodata(255)` before reprojecting. This keeps
class 0 distinct from areas outside the label raster.
Reprojection excludes both NaN and any declared numeric fill from resampling.

## Save the cropped NDVI

```python
ndvi = gs.features.ndvi(resampled, nir="nir", red="red")

path = gs.io.write_cog(ndvi.to_dataset(name="ndvi"), "output/ndvi-20m.tif", overwrite=True)
with gs.open_raster(path) as saved:
    assert saved.gs.geobox == coarse
    assert saved["ndvi"].dtype == "float32"
```

This computes NDVI **after** averaging red and near-infrared reflectance.
Averaging 10 m NDVI instead can give different values. The write runs the
pending pixel operations and replaces `output/ndvi-20m.tif` on a rerun.

## Indices and masks

The four-band sample has no scene classification layer (SCL). Start this
example with the `series` from [Load Sentinel-2 by region](find-imagery.md#load-sentinel-2-by-region).
The product supplies the SCL and optical bands on the same grid. If you
opened them separately, check their dates and grids before combining them.

```python title="Uses series from Find imagery"
import geosave as gs

valid = gs.features.scl_valid_mask(series, scl="SCL")
optical = series[["B04", "B03", "B02", "B08"]].gs.mask_and_scale()
clear = optical.gs.mask(valid)

ndvi = gs.features.ndvi(clear, nir="B08", red="B04")
features = clear[["B04", "B03", "B02"]].assign(NDVI=ndvi)
```

Use `series["SCL"].gs.flags.class_map` to see the class legend. The default
valid classes are dark areas (2), vegetation (4), bare soil (5), water (6),
unclassified (7) and snow or ice (11). Pass `valid_classes=[4, 5, 6]` for
just vegetation, bare soil and water.

| Function | Output on the scene grid | Use |
| --- | --- | --- |
| Spectral indices, including `ndvi`, `ndwi` and `nbr` | One float32 band | Compute from reflectance before filling or normalizing. Select the output alongside the model's other bands. |
| `scl_valid_mask` | Boolean, true for retained SCL classes | Keep pixels with `.gs.mask(valid)`. |
| `scl_cloud_mask`, `cdi_cloud_mask`, `cirrus_cloud_mask`, `s2cloudless_mask`, `shadow_mask` | Boolean, true for flagged pixels | Keep pixels with `.gs.mask(~flagged)`. Check the [required bands, product level and metadata](../reference/features.md) for each detector. |

### Stack one observation for a model

For a model that expects red, green, blue and NDVI in that order, select
one date and stack the four variables. This step needs the
[`ml` extra](../get-started/install.md#extras).

```text
L2A Dataset on one grid
  B08, B04 ─► NDVI (float32) ──┐
  SCL ──────► valid (bool) ────┤
  B04, B03, B02 ───────────────┴─► masked RGB + NDVI ─► Stack ─► image(band=4, y, x)
```

```python title="With the features above and geosave[ml]"
from geosave.ml import Stack

stack = Stack(inputs=["s2"], output="image", dtype="float32")
image = stack({"s2": features.isel(time=0)})["image"]
image.band.values.tolist()
```

```text
['B04', 'B03', 'B02', 'NDVI']
```

Masked pixels are still NaN. Apply the same missing-value treatment used
in training. For [prediction masking](pipeline.md#leave-clouds-out-of-the-prediction),
keep imagery intact and carry a separate cloud raster to the predictor.

## Composites over time

With `groupby="solar_day"`, ODC fills gaps independently for each band.
At a given pixel, reflectance and SCL can come from
[different Items](../reference/products.md#overlapping-items).

To fill gaps across dates, use the decoded, masked `clear` Dataset from
[Indices and masks](#indices-and-masks). `"MS"` groups observations by
calendar month and labels each group with the start of the month.

```python title="Uses clear from Indices and masks"
monthly = clear.gs.composite("MS", "first")
monthly_ndvi = gs.features.ndvi(monthly, nir="B08", red="B04")
monthly_ndvi.dims
```

```text
('time', 'y', 'x')
```

At each pixel `"first"` and `"last"` take all bands from the earliest or
latest complete date in the month. If every date lacks at least one band,
that pixel stays missing. A decoded reflectance of zero still counts.
Apply any constant fill for model inputs after compositing.

Statistical reducers such as `"median"` use each band's available values
independently. The resulting spectrum can differ from every acquisition.
See [Fill nodata from other dates](pipeline.md#fill-nodata-from-other-dates)
for the equivalent pipeline configuration.
