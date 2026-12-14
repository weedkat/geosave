# Accessors

Import `geosave` once to register `.gs` and `.stac`. Pick a section by the
object to the left of the dot. The same name can accept different arguments
on a Dataset and a DataArray.

| Expression | Object | Methods |
| --- | --- | --- |
| `scene.gs` | xarray Dataset | [Composite, reproject or publish bands](#dataset-gs) |
| `scene["red"].gs` | xarray DataArray | [Inspect nodata, flags and packing](#dataarray-gs) |
| `tree.gs` | xarray DataTree | [Work with groups of rasters](#datatree-gs) |
| `fields.gs` | GeoDataFrame | [Rasterize, summarize or write features](#geodataframe-gs) |
| `fields.iloc[0].gs` | Series | [Get a feature’s region and dates](#row-gs) |
| `catalog.stac` | GeoDataFrame with STAC Item columns | [Load assets or write a catalog](#geodataframe-stac) |
| `catalog.iloc[0].stac` | Series with STAC Item fields | [Convert one row to an Item](#row-stac) |

A table keeps its CRS. [Convert to WGS84 before selecting a row](../concepts/data-model.md#selecting-a-vector-row).
Use [`gs.io.write_cog`](io.md#geosave.geodata.io.write_cog) to save a Dataset as a COG.

## DataArray `.gs`

::: geosave.geodata.raster.dataarray.GeoDataArray
    options:
      show_root_heading: false
      inherited_members: true

## Dataset `.gs`

::: geosave.geodata.raster.dataset.GeoDataset
    options:
      show_root_heading: false
      inherited_members: true

## DataTree `.gs`

::: geosave.geodata.raster.datatree.GeoDataTree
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
