# Accessors

Import `geosave` once to register `.gs` and `.stac`. Pick a section by the
object to the left of the dot. The same name can accept different arguments
on a Dataset and a DataArray.

| Expression | Object | Methods |
| --- | --- | --- |
| `scene.gs` | xarray Dataset | [Inspect or save bands](#dataset-gs) |
| `scene["red"].gs` | xarray DataArray | [Inspect nodata and class names, or save one band](#dataarray-gs) |
| `tree.gs` | xarray DataTree | [Save groups of rasters](#datatree-gs) |
| `fields.gs` | GeoDataFrame | [Rasterize, summarize or write features](#geodataframe-gs) |
| `fields.iloc[0].gs` | Series | [Get a feature’s region and dates](#row-gs) |
| `catalog.stac` | GeoDataFrame with STAC Item columns | [Load assets or write a catalog](#geodataframe-stac) |
| `catalog.iloc[0].stac` | Series with STAC Item fields | [Convert one row to an Item](#row-stac) |

A table keeps its CRS. [Convert to WGS84 before selecting a row](../concepts/data-model.md#selecting-a-vector-row).
Use `.gs.to_geotiff()` or `.gs.to_cog()` on a Dataset or DataArray.
Dataset variable names and DataArray `band` labels identify the file's bands.
An unnamed single band uses `"data"`.
To preserve a DataTree hierarchy, use `.gs.to_zarr()` or `.gs.to_netcdf()`.
Use [`gs.typed(obj)`](typing.md) for accessor completion on xarray and GeoPandas objects.

## DataArray `.gs`

::: geosave.geodata.raster.xarray.dataarray.GSDataArrayAccessor
    options:
      show_root_heading: false

See [Metadata](../concepts/metadata.md) for nodata, packing and class names.

## Dataset `.gs`

::: geosave.geodata.raster.xarray.dataset.GSDatasetAccessor
    options:
      show_root_heading: false

## DataTree `.gs`

::: geosave.geodata.raster.xarray.datatree.GSDataTreeAccessor
    options:
      show_root_heading: false

## GeoDataFrame `.gs`

::: geosave.geodata.vector.vector.GeoVector
    options:
      show_root_heading: false

## GeoDataFrame `.stac`

::: geosave.geodata.vector.catalog.GeoCatalog
    options:
      show_root_heading: false

## Row `.gs`

::: geosave.geodata.vector.record.GeoRecord
    options:
      show_root_heading: false

## Row `.stac`

::: geosave.geodata.vector.item.GeoItem
    options:
      show_root_heading: false
