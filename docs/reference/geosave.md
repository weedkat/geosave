# geosave

Use `import geosave as gs` to work with geospatial data. Importing GeoSave
also registers the [accessors](accessors.md) on xarray and pandas objects.

| Task | Start with |
| --- | --- |
| [Open a file or store](../guides/read-write.md) | [`gs.open_raster`](#geosave.open_raster), [`gs.open_raster_tree`](#geosave.open_raster_tree), [`gs.open_vector`](#geosave.open_vector), [`gs.open_table`](#geosave.open_table) |
| [Choose a place and dates](../guides/find-imagery.md#change-the-area-or-dates) | [`gs.search_places`](#geosave.search_places), [`gs.GeoRegion`](#geosave.GeoRegion) |
| [Search a STAC API or GeoParquet file](../guides/find-imagery.md) | [`gs.StacQuery`](#geosave.StacQuery) with [`gs.StacClient`](#geosave.StacClient) or [`gs.StacTable`](#geosave.StacTable) |
| [Load a raster product](products.md) | [`gs.products.Sentinel2L2A`](products.md#geosave.geodata.products.Sentinel2L2A), [`gs.products.Sentinel1RTC`](products.md#geosave.geodata.products.Sentinel1RTC) |
| [Explore data on a map](../guides/explore.md) | [`gs.Explorer`](#geosave.Explorer) |
| [Sample time series](../guides/training-data.md#sample-time-series) | [`gs.iter_samples`](#geosave.iter_samples), [`gs.stack_samples`](#geosave.stack_samples) |
| [Cut chips and merge predictions](../guides/training-data.md#work-with-chips-directly) | [`gs.RasterChipper`](#geosave.RasterChipper), [`gs.RasterMerger`](#geosave.RasterMerger) |

Use [`gs.stac`](stac.md) to load Items onto a grid or build a catalog,
[`gs.attrs`](attrs.md) to describe stored values, [`gs.features`](features.md)
to calculate indices and masks, and [`gs.io`](io.md) to read and write
specific formats.

::: geosave
    options:
      show_root_heading: false
      show_submodules: false
