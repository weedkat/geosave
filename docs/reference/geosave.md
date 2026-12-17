# geosave

Use `import geosave as gs` to work with geospatial data. Importing GeoSave
also registers the [accessors](accessors.md) on xarray and pandas objects.

| Task | Start with |
| --- | --- |
| [Open a file or store](../guides/read-write.md) | [`gs.open_raster`](#geosave.open_raster), [`gs.open_raster_tree`](#geosave.open_raster_tree), [`gs.open_vector`](#geosave.open_vector), [`gs.open_table`](#geosave.open_table) |
| [Get accessor hints in your editor](typing.md) | [`gs.typed`](#geosave.typed) |
| Put pixels on a grid | [`gs.wrap_raster`](#geosave.wrap_raster) |
| Summarize raster pixels | [`gs.raster_stats`](#geosave.raster_stats), [`gs.class_percent`](#geosave.class_percent) |
| [Choose a place and dates](../guides/find-imagery.md#change-the-area-or-dates) | [`gs.search_places`](#geosave.search_places), [`gs.GeoRegion`](#geosave.GeoRegion) |
| [Search a STAC API or GeoParquet file](../guides/find-imagery.md) | [`gs.stac.StacQuery`](stac.md#geosave.geodata.stac.StacQuery) with [`gs.stac.StacClient`](stac.md#geosave.geodata.stac.StacClient) or [`gs.stac.StacTable`](stac.md#geosave.geodata.stac.StacTable) |
| [Load a raster product](products.md) | [`gs.products.Sentinel2L2A`](products.md#geosave.geodata.products.Sentinel2L2A), [`gs.products.Sentinel1RTC`](products.md#geosave.geodata.products.Sentinel1RTC) |
| [Explore data on a map](../guides/explore.md) | [`gs.Explorer`](#geosave.Explorer) |
| [Group observations by time](../guides/training-data.md#group-observations-by-time) | [`gs.iter_temporal`](#geosave.iter_temporal), [`gs.stack_temporal`](#geosave.stack_temporal) |
| [Build a PyTorch model](../guides/models.md) | [`gs.create_torch_model`](#geosave.create_torch_model) |
| [Cut chips and merge predictions](../guides/training-data.md#work-with-chips-directly) | [`gs.RasterChipper`](#geosave.RasterChipper), [`gs.RasterMerger`](#geosave.RasterMerger) |

Use [`gs.stac`](stac.md) to load Items onto a grid or build a catalog,
[`gs.attrs`](attrs.md) to describe stored values, [`gs.features`](features.md)
to calculate indices and masks, and [`gs.io`](io.md) to read and write
specific formats.

::: geosave
    options:
      show_root_heading: false
      show_submodules: false


## Model context

Pass readers such as `gs.context.read_centroid` to `gs.read_context`.
See [model inputs](../guides/training-data.md#work-with-chips-directly).

::: geosave.geodata.raster.context
    options:
      show_root_heading: false
      show_submodules: false
