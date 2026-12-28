# gs.features

Pass a Dataset and the names of the variables each function should use.
An index returns one unnamed float32 DataArray. Name it with `.rename()`
or add it to the Dataset with `.assign()`.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
indices = scene.assign(
    ndvi=gs.features.ndvi(scene, nir="nir", red="red"),
    ndwi=gs.features.ndwi(scene, green="green", nir="nir"),
)

assert indices["ndvi"].gs.geobox == scene.gs.geobox
```

The [sample](../get-started/quickstart.md) contains red, green, blue and
near-infrared bands. Its stored reflectance is decoded inside the index
functions. [Explore the results](../guides/explore.md#work-with-multiple-layers)
or [save selected bands](../guides/read-write.md#save-selected-bands).

| Goal | Functions | Meaning |
| --- | --- | --- |
| Map vegetation | [`ndvi`](#geosave.geodata.raster.xarray.features.ndvi) · [`evi`](#geosave.geodata.raster.xarray.features.evi) · [`savi`](#geosave.geodata.raster.xarray.features.savi) | Numeric index per pixel |
| Map water or moisture | [`ndwi`](#geosave.geodata.raster.xarray.features.ndwi) · [`mndwi`](#geosave.geodata.raster.xarray.features.mndwi) · [`ndmi`](#geosave.geodata.raster.xarray.features.ndmi) | Check the required green, near-infrared and shortwave infrared bands |
| Retain selected Sentinel-2 classes | [`scl_valid_mask`](#geosave.geodata.raster.xarray.features.scl_valid_mask) | Keep pixels where the result is true |
| Flag clouds or shadows | [`scl_cloud_mask`](#geosave.geodata.raster.xarray.features.scl_cloud_mask) · [`shadow_mask`](#geosave.geodata.raster.xarray.features.shadow_mask) | True marks a flagged pixel |

The sample has no scene classification layer (SCL).
[Try a four-pixel SCL example](products.md#product-masks).

::: geosave.geodata.raster.xarray.features
    options:
      show_root_heading: false
      show_submodules: false
