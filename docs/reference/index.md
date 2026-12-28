# API reference

Use `import geosave as gs`. Functions such as `gs.open_raster` live on
the package. Methods such as `scene.gs.to_cog` depend on the type of
`scene`. For an example you can run from scratch, see the
[guides by task](../guides/index.md).

## Find a call

| Task | Public call |
| --- | --- |
| Open a raster as a Dataset | [`gs.open_raster`](geosave.md#geosave.open_raster) |
| Open groups as a DataTree | [`gs.open_raster_tree`](geosave.md#geosave.open_raster_tree) |
| Read features as a GeoDataFrame | [`gs.open_vector`](geosave.md#geosave.open_vector) |
| Read a CSV or Parquet training table | [`gs.open_table`](geosave.md#geosave.open_table) |
| Define a region and load images | [`gs.GeoRegion.from_bbox`](geosave.md#geosave.GeoRegion.from_bbox) · [`Sentinel2L2A.load`](products.md#geosave.geodata.raster.products.Sentinel2L2A.load) |
| Inspect band names and grid | [`scene.gs.spatial_vars`](accessors.md#geosave.geodata.raster.xarray.dataset.GSDatasetAccessor.spatial_vars) · [`scene.gs.geobox`](accessors.md#geosave.geodata.raster.xarray.dataset.GSDatasetAccessor.geobox) |
| Prepare model input | [`scene.to_dataarray("band").gs.to_tensor()`](geosave.md#model-context) |
| Define a reusable collection | [`gs.products.StacProduct` and `gs.products.Provider`](products.md#custom-products) |
| Map vegetation as a DataArray | [`gs.features.ndvi`](features.md#geosave.geodata.raster.xarray.features.ndvi) |
| Save a Cloud Optimized GeoTIFF | [`scene.gs.to_cog`](accessors.md#geosave.geodata.raster.xarray.dataset.GSDatasetAccessor.to_cog) |
| Create a STAC Item from a dated raster | [`gs.stac.StacItem.from_da`](stac.md#geosave.geodata.stac.StacItem.from_da) · [`gs.stac.StacItem.from_ds`](stac.md#geosave.geodata.stac.StacItem.from_ds) |
| [Index an existing GeoTIFF](../guides/catalogs.md#index-an-existing-cog) | [`gs.stac.StacItem.from_region`](stac.md#geosave.geodata.stac.StacItem.from_region) · [`item.add_geotiff_asset`](stac.md#geosave.geodata.stac.StacItem.add_geotiff_asset) |
| Save a [series of Items](../guides/catalogs.md#publish-a-time-series) | [`gs.stac.create_catalog`](stac.md#geosave.geodata.stac.create_catalog) · [`catalog.stac.to_geoparquet`](accessors.md#geodataframe-stac) |
| Run a release and inspect results | [Pipeline inputs](ml.md#raster-inputs) · [Task outputs](ml.md#task-outputs) |
| Select class cutoffs on validation data | [`ThresholdCalibrator`](tasks.md#geosave.ml.torch.tasks.segmentation.ThresholdCalibrator) |
| Choose a training method | [Supported methods and configurations](tasks.md) |

## Browse by object

- **Raster** — [Dataset](accessors.md#dataset-gs), [DataArray](accessors.md#dataarray-gs)
  or [DataTree](accessors.md#datatree-gs).
- **Vector** — [GeoDataFrame](accessors.md#geodataframe-gs) or [a single row](accessors.md#row-gs).
- **STAC** — [Catalog table](accessors.md#geodataframe-stac) or [one Item row](accessors.md#row-stac).

## Browse by namespace

| Namespace | What to look up |
| --- | --- |
| [`geosave`](geosave.md) | Openers, regions, GeoTensor, raster operations and Explorer |
| [`gs.io`](io.md) | Format-specific readers, writers and options |
| [`gs.products`](products.md) | Sentinel and HLS products, providers and custom raster products |
| [`gs.stac`](stac.md) | Search, loading, metadata, Items and catalogs |
| [`gs.features`](features.md) | Spectral indices and masks |
| [`geosave.errors`](errors.md) · [`geosave.typing`](typing.md) | Exceptions, warnings and type hints |
| [`geosave.ml`](ml.md) | Pipeline, stages and run data |
| [`geosave.ml.torch`](ml-torch.md) | Module, registry, pipelines, metrics, transforms, loss and optimizers |
| [Model modules](modules.md) | Encoders, decoders, heads and whole models |
| [Training tasks](tasks.md) | Task-specific Lightning modules, data modules and datasets |
| [CLI](cli.md) | Create a workspace with `geosave create` |

Search for the function or method name, such as `to_cog` or `open_raster`.
For a method shared by several types, check the object heading before copying
its parameters. [Trace a call to its implementation](../walkthrough.md)
when working from a checkout.
