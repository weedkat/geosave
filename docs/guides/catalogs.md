# Publish data as STAC

Use the SpatioTemporal Asset Catalog (STAC) standard to let people find a
raster by place and date, inspect its bands and open its pixels. You can
publish imagery, derived products or predictions. Each Item describes one
observation. Its assets link to files, and the catalog stores the Items.
This guide uses the [sample Sentinel-2 image](../assets/sample-scene.tif)
from the [quickstart](../get-started/quickstart.md) and needs only the base install.

| What you have | What to do |
| --- | --- |
| An existing GeoTIFF or Cloud Optimized GeoTIFF (COG) | [Index the file](#index-an-existing-cog) with `StacItem.from_region` and `item.add_geotiff_asset`. |
| A dated DataArray | [Save one COG](#publish-one-observation) with `StacItem.from_da`. |
| A dated Dataset | [Save one COG per spatial variable](#publish-a-time-series) with `StacItem.from_ds`. |
| A time series | [Select one observation at a time](#publish-a-time-series) and build a list of Items. |
| A dated region | Use `StacItem.from_region` to set the footprint and time. |
| A `StacItem` and additional rasters | [Link each file](#add-a-derived-product) with `item.add_geotiff_asset`. |
| PySTAC Items that already reference files | Go straight to [saving the catalog](#save-the-catalog). |
| A dated regression output | [Publish the prediction](#publish-a-pipeline-prediction) in one call. |

## Index an existing COG

When the file is already where readers will access it, use its footprint
and time to create the Item. Link the file under the asset key `image`.
This example writes only the catalog.

```python
import geosave as gs

source = "sample-scene.tif"
scene = gs.open_raster(source)

existing = gs.stac.StacItem.from_region(scene.gs.region)
existing.add_geotiff_asset("image", source)

index = gs.stac.create_catalog([existing])
index.stac.to_geoparquet("existing/items.parquet")
```

`gs.open_raster` opens the image lazily. If the date is missing, supply
it with `scene.gs.region.set_time("2025-06-27")` and pass the resulting
region to `from_region`. For an exact instant, use a pair of equal datetimes.

Here `existing.assets["image"].href` points to the multiband file.
`add_geotiff_asset` reads the header without loading pixels. It includes
band names and available spectral metadata so readers can select `red`,
`green` and `blue`.

If you already know the observation footprint and time, start with
`gs.stac.StacItem.from_region(region, properties=properties)` and call
`item.add_geotiff_asset(key, href)` for each saved file. A 10 m image
and a 20 m mask can share an Item. Each asset retains its own grid.
Linking a file leaves the Item's footprint and time unchanged.
If the Item belongs to a Collection, call `item.set_collection(collection)`
before creating the table.

## Publish one observation

Start in a folder containing `sample-scene.tif`. The next four sections
run offline in order and create `catalog/`. Use a fresh directory for a
rerun because the writers protect existing files.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")

item = gs.stac.StacItem.from_ds(scene, format_id="davis-{start:%Y%m%d}")
path = scene.gs.to_cog(f"catalog/assets/{item.id}/image.tif")
item.add_geotiff_asset("image", path)

list(item.assets)
```

```text
['image']
```

The `format_id` template uses the observation date to produce
`davis-20250627`. `scene.gs.to_cog` writes one COG with all four bands and
keeps the metadata of each band, which `add_geotiff_asset` records on the Item.

For one COG per band, pass `save_to="catalog/assets"` to `from_ds`. Each file
is written to `<save_to>/<item.id>/<band>.tif` and linked to the Item.
`from_da` does the same for a single band. Without `save_to`, neither
constructor writes files. Both read the footprint and time. Set other [properties](../concepts/metadata.md#stac-properties)
on the Item. A length-one `time` axis is also accepted.
For a DataTree, select a leaf with `tree["image"].to_dataset()`.

## Add a derived product

Write the NDVI band on the image grid and link it to the same Item.

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")
href = ndvi.gs.to_cog(f"catalog/assets/{item.id}/ndvi.tif")
item.add_geotiff_asset("ndvi", href)
```

`add_geotiff_asset` updates the Item in place. It includes band names and
spectral metadata by default. Pass `with_eo=False` to omit those fields.
Use PySTAC's `item.add_asset` for other files, such as a metadata document.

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
        ├── image.tif
        └── ndvi.tif
```

**Choose the final asset location before publishing.** The table stores
absolute asset links. Moving the folder or sharing just the Parquet file
can leave readers pointing at paths on your computer. To share the data
directly, write the assets to [storage](read-write.md#cloud-storage) your
readers can access and share the catalog path. For browser access you can
instead [serve the map](explore.md#serve-a-map-for-your-team) from a machine
that can read the files.

The writers refuse existing files by default. With `save_to`, GeoSave stages
one Item's COGs on local disk and reads their headers before publishing any
of them. A metadata error leaves existing files untouched. Each file is then
published separately, so an interrupted upload can leave a partial set.
Use fresh asset paths when replacing a published dataset because every
catalog linking to an overwritten COG will see the new values.

## Reopen and check the data

```python
rows = gs.open_vector(path)
loaded = rows.stac.to_dataset(geobox=scene.gs.geobox, chunks={})

sorted(loaded.data_vars)
```

```text
['blue', 'green', 'ndvi', 'nir', 'red']
```

Select rows with GeoPandas before loading. Load one collection at a time.
`chunks={}` keeps pixel reads lazy. The loader returns stored values with
their [band metadata](../reference/stac.md#loaded-raster-metadata).
Use `loaded.gs.mask_and_scale()` to decode the measurements.

Check one band against the source. The catalog loader returns a time
series even for one Item. Selecting the first date and computing a pixel
also tests that the catalog link resolves to a readable file.

```python
assert loaded.gs.geobox == scene.gs.geobox
assert loaded["red"].gs.nodata == scene["red"].gs.nodata

sample = loaded["red"].isel(time=0, y=120, x=200).compute()
assert sample.item() == scene["red"].isel(y=120, x=200).compute().item()
```

```python title="In a notebook"
loaded.gs.explore(rgb=("red", "green", "blue"))
```

You can also [browse the Item table](explore.md#browse-a-published-catalog)
or [search a catalog file](find-imagery.md#search-a-catalog-file) without
opening all its rows first.

## Publish a time series

Select each observation with `isel(time=i)` to keep its scalar date and
any period bounds. The sample `loaded` series above has one date. The same
loop works for longer series. With `save_to`, `from_ds` writes one COG
per spatial variable, using each variable name as the asset key. Nonspatial
variables stay out of the assets. Pass `cog_options` to apply the same creation
options to every file.

```python
items = []
for i in range(loaded.sizes["time"]):
    observation = loaded.isel(time=i)
    item = gs.stac.StacItem.from_ds(
        observation,
        save_to="imagery/assets",
        cog_options={"compress": "DEFLATE"},
    )
    items.append(item)

catalog = gs.stac.create_catalog(items)
catalog.stac.to_geoparquet("imagery/catalog.parquet")

published_rows = gs.open_vector("imagery/catalog.parquet")
first = published_rows.iloc[0].stac.to_item()
first.assets["red"].href
```

All three constructors default to
`T{mgrs}_{lon:.6f}_{lat:.6f}_{start:%Y%m%dT%H%M%S}`.
In `T49LEL_111.000273_-9.046291_20240101T060000`, `49LEL` identifies the
100 km MGRS square containing the footprint centroid. The next two fields
give its WGS84 longitude and latitude to six decimal places. This lets nearby
rasters in the same square share a timestamp and keep distinct asset paths.
The timestamp gives the observation start in UTC to the second.
GeoSave treats timestamps without an offset as UTC and converts those
with an offset to UTC.

Footprints with the same rounded centroid and start second can still share
an ID. Check that IDs are unique before using them in file paths.
For a custom ID, pass a literal such as `format_id="davis-20250627"` or a
[`GeoRegion.format`](../reference/geosave.md) template such as
`format_id="davis-{start:%Y%m%d}"`.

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

Publish a dated [regression pipeline](pipeline.md) output directly. You can reuse
the same prediction for several destinations.

```python title="With a region and a regression pipeline"
output = pipeline(region=region)
catalog = output.to_stac_catalog("maps")
catalog["id"].tolist()
```

Regression writes a COG for each estimated variable and observation under
`maps/assets/<version>/`. It writes `maps/catalog.parquet` last, with one
Item per temporal group. A failed run can leave unreferenced COGs.
Earlier versions keep their files.

Pass `overwrite=True` to `output.to_stac_catalog` to
[replace the catalog](#replace-a-catalog) on each run.
