# Accessors

GeoSave adds its methods to native objects through accessors. Importing
`geosave` registers them.

| Object | Accessor | Holds |
| --- | --- | --- |
| `xr.DataArray` | `.gs` | one band, or bands stacked on `band` |
| `xr.Dataset` | `.gs` | one variable per band |
| `xr.DataTree` | `.gs` | a raster tree: raster leaves |
| `GeoDataFrame` | `.gs` | any vector |
| `GeoDataFrame` | `.stac` | a catalog: one STAC Item per row |
| `pd.Series` | `.gs` | one vector row |
| `pd.Series` | `.stac` | one STAC Item row |

## DataArray `.gs`

::: geosave.geodata.core.raster.dataarray.GeoDataArray
    options:
      show_root_heading: false
      inherited_members: true

## Dataset `.gs`

::: geosave.geodata.core.raster.dataset.GeoDataset
    options:
      show_root_heading: false
      inherited_members: true

## DataTree `.gs`

::: geosave.geodata.core.raster.datatree.GeoDataTree
    options:
      show_root_heading: false

## GeoDataFrame `.gs`

::: geosave.geodata.core.vector.vector.GeoVector
    options:
      show_root_heading: false

## GeoDataFrame `.stac`

::: geosave.geodata.core.vector.catalog.GeoCatalog
    options:
      show_root_heading: false

## Row `.gs`

::: geosave.geodata.core.vector.record.GeoRecord
    options:
      show_root_heading: false

## Row `.stac`

::: geosave.geodata.core.vector.item.GeoItem
    options:
      show_root_heading: false
