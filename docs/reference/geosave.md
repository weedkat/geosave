# geosave

Use `import geosave as gs` to work with geospatial data. Importing GeoSave
also registers the [accessors](accessors.md) on xarray and pandas objects.

| Task | Start with |
| --- | --- |
| [Open a file or store](../guides/read-write.md) | [`gs.open_raster`](#geosave.open_raster), [`gs.open_raster_tree`](#geosave.open_raster_tree), [`gs.open_vector`](#geosave.open_vector), [`gs.open_table`](#geosave.open_table) |
| [Get accessor hints in your editor](typing.md) | [`gs.typed`](#geosave.typed) |
| Place an array on a grid | [`gs.wrap_raster`](#geosave.wrap_raster) |
| [Choose a place and dates](../guides/find-imagery.md#change-the-area-or-dates) | [`gs.search_places`](#geosave.search_places), [`gs.GeoRegion`](#geosave.GeoRegion) |
| [Search a STAC API or GeoParquet file](../guides/find-imagery.md) | [`gs.stac.StacQuery`](stac.md#geosave.geodata.stac.StacQuery) with [`gs.stac.StacClient`](stac.md#geosave.geodata.stac.StacClient) or [`gs.stac.StacTable`](stac.md#geosave.geodata.stac.StacTable) |
| [Load a raster product](products.md) | [`gs.products.Sentinel2L2A`](products.md#geosave.geodata.raster.products.Sentinel2L2A), [`gs.products.Sentinel1RTC`](products.md#geosave.geodata.raster.products.Sentinel1RTC) |
| [Explore data on a map](../guides/explore.md) | [`gs.Explorer`](#geosave.Explorer) |
| [Build a PyTorch model](../guides/models.md) | [`gs.create_torch_model`](#geosave.create_torch_model) |

Use [`gs.stac`](stac.md) to load Items onto a grid or build a catalog,
[Metadata](../concepts/metadata.md) to describe stored values, [`gs.features`](features.md)
to calculate indices and masks, and [`gs.io`](io.md) to read and write
specific formats.

::: geosave
    options:
      show_root_heading: false
      show_submodules: false


## Model context

Select the bands, dates and spatial window in xarray before loading values.
Stack the bands of a scene in the order the model expects, then convert:

```python title="With a loaded scene"
image = scene[["red", "nir"]].to_dataarray("band")
sample = image.gs.to_tensor().float()
```

The `gs.GeoTensor` holds the pixels, affine transform, CRS and dates. Time
comes first, then band, then `y, x`. Dtype casts such as `.float()` change
only the pixels.

Use `sample.tensor` for the PyTorch tensor. Change its values with
`sample.replace(tensor=sample.tensor * 2)`, because arithmetic on the
GeoTensor also changes the transform and dates.

To map a prediction, use `gs.wrap_raster(prediction, sample.geobox)`.
Select an item first if the tensor is batched. Keep the original xarray
object for band names, attributes, storage encoding and observation bounds.
