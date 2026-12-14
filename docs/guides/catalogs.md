# Publish data as STAC

Use the SpatioTemporal Asset Catalog (STAC) standard to let people find a
raster by place and date, inspect its bands and open its pixels. You can
publish imagery, derived products or predictions.
This guide uses the [sample Sentinel-2 image](../assets/sample-scene.tif)
from the [quickstart](../get-started/quickstart.md) and needs only the base install.

| What you have | What to do |
| --- | --- |
| A dated DataArray, Dataset or DataTree | Write Cloud Optimized GeoTIFFs (COGs) with `.gs.publish_items()`. |
| Named arrays on one or more grids | [Publish them together](#publish-a-time-series) with `gs.stac.raster.publish_items`. |
| A COG already stored where readers can reach it | [Describe the existing file](#index-an-existing-cog) without copying its pixels. |
| An existing STAC Item and additional rasters | Link files with `item.add_raster_asset` on a `StacItem`. |
| PySTAC Items that already reference files | Go straight to [saving the catalog](#save-the-catalog). |
| A prediction from a pipeline with a COG publisher | [Publish the prediction](#publish-a-pipeline-prediction) in one call. |

## Publish one observation

Start in a folder containing `sample-scene.tif`. The first four sections
run offline in order and create `catalog/`. Use a fresh directory for a
rerun because the writers protect existing files. Give the observation an
ID that is unique within your output folder.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")

(item,) = scene.gs.publish_items("catalog/assets", id_template="davis-{start:%Y%m%d}")

list(item.assets)
```

```text
['red', 'green', 'blue', 'nir']
```

This writes one COG per variable. The returned PySTAC Item describes the
footprint and time, with a link, grid and band metadata for each asset. The
Item lives in memory until you save it. Only the COGs are on disk so far.

`GeoRegion.format` uses the start of the region's timespan for `{start}`.
The ID you supply also names the asset folder. When you create an Item
from a region, GeoSave converts timestamps with an offset to UTC. For
example, `09:17+07:00` becomes `02:17Z`. A timestamp without an offset
is treated as UTC.

To publish just one observation from a series, select it with
`series.isel(time=index)`. This keeps its scalar date or observation period.

Each Item carries the observation's
[marked properties](../concepts/metadata.md#stac-properties) under their
original STAC keys. The result is always a list, so `(item,)` unpacks the
single observation here.

## Add a derived product on another grid

Here NDVI describes the same observation at 20 m resolution. Write its
COG and link it to the Item using the file's metadata.

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi").to_dataset()

ndvi_20m = ndvi.gs.reproject(scene.gs.geobox.zoom_out(2), resampling="average")

href = gs.io.write_cog(ndvi_20m, f"catalog/assets/{item.id}/ndvi_20m.tif")
item.add_raster_asset("ndvi_20m", href=href, with_eo=True)
```

The builder adds the asset to `item` in place. Use PySTAC's `item.add_asset`
for other files, such as a metadata document.

## Save the catalog

```python
catalog = gs.stac.create_catalog([item])

path = catalog.stac.to_geoparquet("catalog/items.parquet")
```

`gs.stac.create_catalog` builds a GeoDataFrame with one row per Item.
Pass all your Items at once, or use `gs.stac.concat_catalogs` to combine
existing tables.
The last line writes the STAC GeoParquet index. Here is the completed folder.

```text
catalog/
├── items.parquet
└── assets/
    └── davis-20250627/
        ├── red.tif
        ├── green.tif
        ├── blue.tif
        ├── nir.tif
        └── ndvi_20m.tif
```

**Choose the final asset location before publishing.** The table stores
absolute asset links. Moving the folder or sharing just the Parquet file
can leave readers pointing at paths on your computer. To share the data
directly, write the assets to [storage](read-write.md#cloud-storage) your
readers can access and share the catalog path. For browser access you can
instead [serve the map](explore.md#serve-a-map-for-your-team) from a machine
that can read the files.

The writers refuse existing files by default. With single-Item publication,
overwriting a COG immediately changes the pixels every catalog linking to
that file will read. Use fresh asset paths when replacing a published dataset.

## Reopen and check the data

```python
rows = gs.open_vector(path)

loaded = rows.stac.to_dataset(
    geobox=scene.gs.geobox,
    chunks={},
    stamps=["raster"],
)

sorted(loaded.data_vars)
```

```text
['blue', 'green', 'ndvi_20m', 'nir', 'red']
```

Select rows with GeoPandas before loading. Load one collection at a time.
Here the 20 m product lands on the image's 10 m grid. `chunks={}` keeps
pixel reads lazy and the raster stamp restores packing metadata. For class
maps, include the `"classification"` stamp to recover class labels.

Check one band against the source. The catalog loader returns a time
series even for one Item. Selecting the first date and computing a pixel
also tests that the catalog link resolves to a readable file.

```python
assert loaded.gs.geobox == scene.gs.geobox
assert loaded["red"].gs.packing == scene["red"].gs.packing

sample = loaded["red"].isel(time=0, y=120, x=200).compute()
assert sample.item() == scene["red"].isel(y=120, x=200).compute().item()
```

```python title="In a notebook"
loaded.gs.explore(rgb=("red", "green", "blue"))
```

You can also [browse the Item table](explore.md#browse-a-published-catalog)
or [search a catalog file](find-imagery.md#search-a-catalog-file) without
opening all its rows first.

## Index an existing COG

If your COG is already in its final location, create an Item for the
observation and add a reference to the file. The original sample is itself
a four-band COG, so this alternative needs only one asset.

```python
from pathlib import Path

import geosave as gs

source = Path("sample-scene.tif").resolve()
image = gs.open_raster(source)

existing = gs.stac.StacItem.from_region(image.gs.region, id="davis-20250627")
existing.add_raster_asset("image", href=source, with_eo=True)

index = gs.stac.create_catalog([existing])
index.stac.to_geoparquet("existing/items.parquet")
```

`add_raster_asset` reads grid and band metadata directly from the file.
With `with_eo=True`, readers can select the bands by name, such
as `red`, `green` and `blue`. For a remote asset, use its full URL as the
`href`. Here the only file written is `existing/items.parquet`.

## Publish a time series

`.gs.publish_items()` writes the COGs and returns one Item per position on
`time`. A DataArray supplies one asset, a Dataset supplies one per variable
and a DataTree supplies one per named raster leaf. Each asset keeps its
own grid. For explicit asset keys, pass named arrays to
`gs.stac.raster.publish_items`. Here the three visual bands share one COG.

```python
series = loaded[["red", "green", "blue", "nir"]]

visual = series[["red", "green", "blue"]].gs.to_array()
items = gs.stac.raster.publish_items(
    {"visual": visual, "nir": series.nir},
    "imagery/assets",
    id_template="davis-{start:%Y%m%dT%H%M%S}",
    cog_options=gs.io.COGWriteOptions(compress="DEFLATE"),
)

catalog = gs.stac.create_catalog(items)
catalog.stac.to_geoparquet("imagery/catalog.parquet")

published_rows = gs.open_vector("imagery/catalog.parquet")
first = published_rows.iloc[0].stac.to_item()
first.assets["visual"].href
```

`cog_options` also accepts a mapping such as `{"compress": "DEFLATE"}`.
The default Item ID uses the
observation's start date, such as `20250627`. The example uses
[`GeoRegion.format`](../reference/geosave.md) to include the time. If two
observations still have the same ID, publication stops before writing COGs.
For observations that need an explicit source ID, use the single-Item workflow.

### Replace a catalog

To add a batch to a single file, combine the two tables and replace the
catalog. Give the new Items distinct IDs and fresh asset paths. Only the
catalog is rewritten. Use a single writer for this sequence.

```python title="After publishing new_items to a fresh folder"
path = "imagery/catalog.parquet"
existing = gs.open_vector(path)
incoming = gs.stac.create_catalog(new_items)

combined = gs.stac.concat_catalogs([existing, incoming])
combined.stac.to_geoparquet(path, overwrite=True)
```

Local publication uses a hard link to create a catalog without overwriting
an existing file. Replacements use a rename on the same filesystem. On remote
storage the filesystem determines what readers see during the final upload.

## Publish a pipeline prediction

When a [pipeline](pipeline.md) includes a `CogPublisher`, it can write the
dated prediction and build the catalog for you. Given the current pipeline
result `result`, call the publisher separately.

```python title="After a dated prediction with a configured publisher"
published = pipeline.publisher(result, destination="maps")

catalog = published.metadata["catalog"]
catalog["id"].tolist()
```

The publisher prepares the catalog, writes fresh COGs under
`maps/assets/<version>/`, then installs `maps/catalog.parquet`. A failed run
can leave unreferenced COGs. Earlier versions keep their files.
If the prediction contains several samples per day, include their start
times in the Item IDs.

```python title="After a prediction with multiple observations per day"
from geosave.ml import CogPublisher

publisher = CogPublisher(id_template="{start:%Y%m%dT%H%M%S}")

published = publisher(result, destination="maps/hourly")
```

Use `CogPublisher(overwrite=True)` when the pipeline should
[replace the catalog](#replace-a-catalog) on each run.
