# Grids

A grid says where each pixel sits on Earth: a CRS, an affine transform (pixel
size and placement) and a shape. Together they are an ODC `GeoBox`.

```python
import geosave as gs

image = gs.open_raster("training-image.tif")
labels = gs.open_raster("training-labels.tif")
image.gs.geobox == labels.gs.geobox
```

```text
True
```

Two rasters are aligned only when their grids are equal; the same array shape
or CRS is not enough.

## Regions are not grids

A `GeoRegion` is a place and a timespan with no pixels. A grid is chosen
explicitly, when loading (`geobox=`) or reprojecting, so the same region can
be read at 10 m or 30 m.

## Cropping and reprojecting

Cropping selects pixels of the existing grid. Reprojecting samples values onto
another grid and needs a resampling method: `"nearest"` for classes, an
averaging or interpolating method for continuous values. Pass the same
`GeoBox` to every raster that must align; a CRS alone lets each one derive its
own grid.
