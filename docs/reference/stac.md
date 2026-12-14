# gs.stac

Use `gs.stac` for functions that take Items or Datasets. Use
[`catalog.stac`](accessors.md#geodataframe-stac) for methods on a GeoDataFrame
of STAC Items.

| Task | Entry points |
| --- | --- |
| [Search a provider](../guides/find-imagery.md#search) | [`StacQuery`](#geosave.geodata.stac.StacQuery) · [`StacClient`](#geosave.geodata.stac.StacClient) |
| Search a STAC GeoParquet file | [`StacTable`](#geosave.geodata.stac.StacTable) |
| Load Items on one grid or at native resolutions | [`load_dataset`](#geosave.geodata.stac.load_dataset) · [`load_native`](#geosave.geodata.stac.load_native) |
| Link [an existing COG](../guides/catalogs.md#index-an-existing-cog) | [`StacItem.add_raster_asset`](#geosave.geodata.stac.StacItem.add_raster_asset) |
| [Publish one date or many](../guides/catalogs.md#publish-one-observation) | [`array.gs.publish_items`](accessors.md#geosave.geodata.raster.dataarray.GeoDataArray.publish_items) · [`ds.gs.publish_items`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.publish_items) · [`tree.gs.publish_items`](accessors.md#geosave.geodata.raster.datatree.GeoDataTree.publish_items) |
| Publish named arrays on their own grids | [`gs.stac.raster.publish_items`](#geosave.geodata.stac.raster.publish_items) |
| Build or combine catalogs | [`create_catalog`](#geosave.geodata.stac.create_catalog) · [`concat_catalogs`](#geosave.geodata.stac.concat_catalogs) |

::: geosave.geodata.stac
    options:
      show_root_heading: false
      show_submodules: false

## gs.stac.raster

::: geosave.geodata.stac.raster
    options:
      show_root_heading: false
      show_submodules: false

## gs.stac.stamps

::: geosave.geodata.products.stac.stamps
    options:
      show_root_heading: false
