# API reference

Use `import geosave as gs`. Functions such as `gs.open_raster` live on
the package. Methods such as `scene.gs.crop` depend on the type of
`scene`. For an example you can run from scratch, see the
[guides by task](../guides/index.md).

## Find a call

| Task | Public call |
| --- | --- |
| Open a raster as a Dataset | [`gs.open_raster`](geosave.md#geosave.open_raster) |
| Open groups as a DataTree | [`gs.open_raster_tree`](geosave.md#geosave.open_raster_tree) |
| Read features as a GeoDataFrame | [`gs.open_vector`](geosave.md#geosave.open_vector) |
| Read a CSV or Parquet training table | [`gs.open_table`](geosave.md#geosave.open_table) |
| Define a region and load images | [`gs.GeoRegion.from_bbox`](geosave.md#geosave.GeoRegion.from_bbox) · [`Sentinel2L2A.load`](products.md#geosave.geodata.products.Sentinel2L2A.load) |
| Inspect band names and grid | [`scene.gs.variable_names`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.variable_names) · [`scene.gs.geobox`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.geobox) |
| Decode and align bands | [`scene.gs.mask_and_scale`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.mask_and_scale) · [`scene.gs.reproject`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.reproject) |
| Map vegetation as a DataArray | [`gs.features.ndvi`](features.md#geosave.geodata.raster.features.ndvi) |
| Save a Cloud Optimized GeoTIFF | [`scene.gs.to_cog`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.to_cog) |
| Publish one date or many | [`gs.stac.raster.publish_items`](stac.md#geosave.geodata.stac.raster.publish_items) · [`series.gs.publish_items`](accessors.md#geosave.geodata.raster.dataset.GeoDataset.publish_items) |
| Cut chips and merge outputs | [`gs.RasterChipper`](geosave.md#geosave.RasterChipper) · [`gs.RasterMerger.merge`](geosave.md#geosave.RasterMerger.merge) |
| Run a release and inspect results | [Pipeline inputs](ml.md#raster-inputs) · [Task outputs](ml.md#task-outputs) |
| Select class cutoffs on validation data | [`ThresholdCalibrator`](ml.md#geosave.ml.ThresholdCalibrator) |
| Choose a training method | [Supported methods and configurations](tasks.md) |

## Browse by object

- **Raster** — [Dataset](accessors.md#dataset-gs), [DataArray](accessors.md#dataarray-gs)
  or [DataTree](accessors.md#datatree-gs).
- **Vector** — [GeoDataFrame](accessors.md#geodataframe-gs) or [a single row](accessors.md#row-gs).
- **STAC** — [Catalog table](accessors.md#geodataframe-stac) or [one Item row](accessors.md#row-stac).

## Browse by namespace

| Namespace | What to look up |
| --- | --- |
| [`geosave`](geosave.md) | Openers, regions, STAC queries, temporal grouping, chipping, statistics and Explorer |
| [`gs.io`](io.md) | Format-specific readers, writers and options |
| [`gs.products`](products.md) | Sentinel products, STAC collections and custom raster products |
| [`gs.stac`](stac.md) | Search, loading, stamps, Items and catalogs |
| [`gs.features`](features.md) | Spectral indices and masks |
| [`gs.attrs`](attrs.md) | Metadata groups, class legends and packing |
| [`geosave.errors`](errors.md) · [`geosave.typing`](typing.md) | Exceptions, warnings and type hints |
| [`geosave.ml`](ml.md) | Pipeline, stages and run data |
| [`geosave.ml.torch`](ml-torch.md) | Model, registry, pipelines, metrics, transforms, loss and optimizers |
| [Model modules](modules.md) | Encoders, decoders, heads and whole models |
| [Training tasks](tasks.md) | Task-specific Lightning modules, data modules and datasets |
| [CLI](cli.md) | Create a workspace with `geosave create` |

Search for the function or method name, such as `to_cog` or `reproject`.
For a method shared by several types, check the object heading before copying
its parameters. [Trace a call to its implementation](../walkthrough.md)
when working from a checkout.
