# First map

Use a Sentinel-2 image to see which fields near Davis, California show the
strongest vegetation signal. You’ll save a map as **`output/ndvi.tif`**
and reopen it to check that it lines up with the original image.

[Download sample-scene.tif](../assets/sample-scene.tif){ .md-button .md-button--primary }
[Open Raster basics on GitHub](https://github.com/weedkat/geosave/blob/main/examples/01_rasters.ipynb){ .md-button }

Use the [base install](install.md) and run the blocks below in order in
the folder containing the download. The 752 KiB [sample](../assets/README.md#sentinel-2-sample)
was acquired on June 27, 2025. After downloading it you can work offline.

In a checkout, the sample is already in `docs/assets/`. The
[raster notebook](../examples.md) opens a different image and its land-cover
labels directly from Hugging Face. It needs internet access.

## Open

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")

print(scene.gs.variable_names)
print(scene.gs.crs_name, scene.gs.resolution)
```

```text
('red', 'green', 'blue', 'nir')
EPSG:32610 Resolution(x=10, y=-10)
```

`scene` is an xarray **Dataset**. Each band is a variable. Selecting
`scene["red"]` gives one **DataArray**. Importing GeoSave adds the
[`.gs` methods](../reference/accessors.md) to both objects.

The coordinate reference system (CRS) places the image on Earth. Each
pixel spans 10 metres. The negative y step means rows run from north to south.
So far GeoSave has only needed the [grid](../concepts/grids.md) and band metadata.

## Compute and plot

The normalized difference vegetation index (NDVI) compares near-infrared
light with red light. For each pixel it calculates
`(nir - red) / (nir + red)`. Choose the variable names you just printed.

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

print(ndvi.dims, ndvi.shape)
print(round(ndvi.mean().compute().item(), 3))
```

```text
('y', 'x') (337, 267)
0.404
```

[`gs.features.ndvi`](../reference/features.md#geosave.geodata.raster.features.ndvi)
decodes the bands’ scale, offset and missing values. Its result is one
[lazy](../concepts/lazy.md) band. Here `.compute()` reads the pixels
needed for the mean. The name `ndvi` will identify the band in the saved file.

```python
ndvi_plot = ndvi.gs.plot(cmap="YlGn", clim=(-0.2, 0.9), xlabel="")
ndvi_plot
```

![Fields with high NDVI appear dark green in the sample scene](../assets/first-raster-ndvi.png)

Look for the dark green fields. Compare them with the
[natural-colour image](../index.md).
`clim` sets the colour scale for display. `xlabel=""` skips the online
place lookup. A notebook displays the figure as the last expression in a
cell. A Python script can go straight to the file below.

## Save and reopen

[`ndvi.gs.to_cog()`](../reference/accessors.md#geosave.geodata.raster.dataarray.GeoDataArray.to_cog)
writes the named band as a Cloud Optimized GeoTIFF.
Running this example again replaces the example output.

```python
path = ndvi.gs.to_cog("output/ndvi.tif", overwrite=True)
saved = gs.open_raster(path)

assert saved.gs.geobox == scene.gs.geobox
assert saved["ndvi"].equals(ndvi)
print(saved.gs.variable_names)
```

```text
('ndvi',)
```

The first check compares the CRS, pixel placement and shape. The second
reads the saved band and compares its coordinates and values with the
original NDVI. You can now open the Cloud Optimized GeoTIFF (COG) in a GIS.

## Explore on a map

Put both layers on one interactive map. The optional
basemap needs internet access.

```python title="Optional notebook cell"
explorer = scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
explorer
```

In a script, call `explorer.serve()` after creating the layers to open the
map in a browser. Use [layer visibility and opacity](../guides/explore.md#work-with-multiple-layers)
to inspect the image beneath NDVI.

## Use your own image

- **File not found** — Check `Path.cwd()` after `from pathlib import Path`,
  or give [`gs.open_raster`](../reference/geosave.md#geosave.open_raster) the full path.
- **`KeyError` for a band** — Read `scene.gs.variable_names`. For Sentinel-2
  files named by band code, use `nir="B08", red="B04"`. An RGB image alone
  lacks near-infrared measurements.
- **Unexpected values** — Check the [packing and nodata metadata](../concepts/metadata.md#declaring-and-decoding-values)
  before applying any manual scaling.

Next, [crop and align imagery](../guides/prepare-imagery.md),
[publish the sample and its NDVI](../guides/catalogs.md) or
[train a segmentation model on an image and labels](../guides/train.md#train-on-the-sample-pair).
