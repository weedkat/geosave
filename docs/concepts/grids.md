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
names without loading raster values. GeoSave names them as ODC does:
`("latitude", "longitude")` for a geographic CRS such as EPSG:4326, and
`("y", "x")` for a projected CRS or none. A raster opened with another library
can also arrive with `("lat", "lon")`, or with `("y", "x")` in degrees.
Read `image.gs.crs` to identify the CRS.

## Keep pixel centers on the grid

The centers along each axis must be evenly spaced.
A crop or a regular stride keeps that spacing consistent. A selection such as
`image.isel(x=[0, 1, 5])` leaves a gap that one affine transform cannot describe.

Use `image.where(valid)` to mask pixels while keeping the grid. Adding
`drop=True` can remove entire rows or columns from the middle of the image.
`image.gs.geobox` assumes even spacing and does not report a gap, so keep the
missing positions in the selection or resample explicitly before writing.

## Rotated imagery

On a rotated grid, moving one column can change both world coordinates.
GeoSave keeps one-dimensional row and column positions in pixel units.
The affine transform maps those positions to the raster's CRS. A window
keeps its position on the source grid.

Use `window.gs.geobox` for the selected grid. For example,
`window.gs.geobox.transform * (0.5, 0.5)` gives the world coordinates of the
first pixel's center. Use `window.gs.region` for the footprint and dates.

## A grid without a CRS

A PNG or JPEG without a world file opens on a grid in pixel units. Rasterio
emits `NotGeoreferencedWarning`. You can still decode, stack and chip the
pixels, train a model, predict and write a COG.

`.gs.region` requires a grid with a CRS.
The same [validation rule](data-model.md#validation)
applies to web maps and STAC publication. If the
coordinates are already in a known CRS, declare it with
`raster.odc.assign_crs(crs)`. Pixel indices alone need a mapping to ground
coordinates before you can locate the image on Earth.

## Regions are not grids

A `GeoRegion` is a place and a timespan with no pixels. A grid is chosen
explicitly, when loading (`geobox=`) or reprojecting, so the same region can
be read at 10 m or 30 m.
