# Grids

An ODC `GeoBox` describes the shape of a raster, the transform that places its
pixels and the coordinate reference system (CRS), when known. Compare two
GeoBoxes to check that every pixel covers the same area in both rasters.
Try the [training image](../assets/training-image.tif) and
[matching labels](../assets/training-labels.tif) in your working directory.

```python
import geosave as gs

image = gs.open_raster("training-image.tif")
target = gs.open_raster("training-labels.tif")
image.gs.geobox == target.gs.geobox
```

```text
True
```

## Spatial dimensions

Use `image.gs.spatial_dims` to read the vertical and horizontal dimension
names without loading pixels. A geographic raster can arrive with
`("latitude", "longitude")`, `("lat", "lon")` or `("y", "x")`.
Read `image.gs.crs` to identify the CRS. Reprojecting onto a geographic
grid produces `latitude` and `longitude` axes.

## Keep pixel centers on the grid

The centers along each axis must be evenly spaced.
A crop or a regular stride keeps that spacing consistent. A selection such as
`image.isel(x=[0, 1, 5])` leaves a gap that one affine transform cannot describe.

Use `image.where(valid)` to mask pixels while keeping the grid. Adding
`drop=True` can remove entire rows or columns from the middle of the image.
After a selection, `image.gs.validate()` checks the spatial coordinates
without reading pixels. If they no longer fit the grid, keep the missing
positions in the selection or resample explicitly before writing.

GeoTIFFs, COGs and STAC projection metadata use the same validated transform.

## Rotated imagery

On a rotated grid, moving one column can change both world coordinates.
GeoSave keeps one-dimensional row and column positions in pixel units.
The affine transform maps those positions to the raster's CRS. A crop
keeps its position on the source grid, even if it contains a single row
or column.

Use `window.gs.geobox` for the selected grid. For example,
`window.gs.transform * (0.5, 0.5)` gives the world coordinates of the
first pixel's center. Use `window.gs.region` for the footprint and dates.

## A grid without a CRS

A PNG or JPEG without a world file opens on a grid in pixel units. Rasterio
emits `NotGeoreferencedWarning`. You can still decode, stack and chip the
pixels, train a model, predict and write a COG.

`.gs.region` and `.gs.map_bounds()` require a grid with a CRS.
The same [validation rule](data-model.md#validation)
applies to cropping by region, web maps and STAC publication. If the
coordinates are already in a known CRS, declare it with
`raster.odc.assign_crs(crs)`. Pixel indices alone need a mapping to ground
coordinates before you can locate the image on Earth.

## Regions are not grids

A `GeoRegion` is a place and a timespan with no pixels. A grid is chosen
explicitly, when loading (`geobox=`) or reprojecting, so the same region can
be read at 10 m or 30 m.

## Cropping and reprojecting

| Goal | Operation | Effect |
| --- | --- | --- |
| Keep a polygon within the raster | `image.gs.crop(region.extent)` | Select the source window and mask pixels outside the polygon. |
| Match a smaller or larger aligned window | `image.gs.crop_to_grid(grid)` | Copy existing pixels, padding beyond the source with zero by default. |
| Match another raster with a different CRS, resolution or pixel alignment | `target.gs.reproject(image.gs.geobox, resampling="nearest")` | Resample labels onto the image grid. |

Pass the same `GeoBox` to every raster that must align. A CRS alone lets
each one derive its own grid. The default nearest-neighbour resampling
preserves class IDs. For continuous values see the
[20 m reflectance example](../guides/prepare-imagery.md#put-rasters-on-one-grid).
