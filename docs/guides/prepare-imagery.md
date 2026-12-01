# Prepare imagery

Crop to your area, put rasters on one grid, decode stored values and derive
indices and masks. Each step stays lazy until you plot, compute or save.

## Crop

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
region = gs.GeoRegion.from_bbox((-121.815, 38.525, -121.800, 38.540))
area = scene.gs.crop(region.extent)
area.sizes["y"], area.sizes["x"]
```

Cropping keeps the source grid and masks pixels outside the geometry. A
GeoDataFrame of boundaries works as well as the region's geometry.

## Put rasters on one grid

```python
coarse = scene.gs.geobox.zoom_out(2)
resampled = scene.gs.reproject(coarse, resampling="average")
resampled.gs.resolution
```

Reprojection samples values onto a destination grid and needs an explicit
resampling method. Use `"nearest"` for class labels, so a pixel keeps a class
that exists. Align labels with imagery by passing the image's grid:
`labels.gs.reproject(image.gs.geobox, resampling="nearest")`.

## Decode stored values

```python
reflectance = scene.gs.mask_and_scale()
float(reflectance.red.max())
```

Satellite products store integers with a scale, an offset and a nodata value.
`mask_and_scale` turns them into physical values with missing pixels as NaN,
and remembers the storage encoding so writers can pack them again.

## Indices and masks

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red")
```

`gs.features` has 14 spectral indices (NDVI, EVI, NDWI, NBR, …) and cloud,
shadow and validity masks, such as `scl_valid_mask` for Sentinel-2 SCL. See
the [reference](../reference/features.md).

## Composites over time

```python title="Needs a time series"
monthly = series.gs.composite("MS", "median")
```

A composite reduces the observations in each period to one, such as a monthly
median. `series` is any raster with a `time` dimension, as
[`load_dataset`](find-imagery.md) returns.
