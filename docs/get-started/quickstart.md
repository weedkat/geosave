# Quickstart

Open a satellite image, compute a vegetation index, look at it on a map and
save it. Runs offline with the base install.

[Download sample-scene.tif](../assets/sample-scene.tif){ .md-button .md-button--primary }

Save it where you run Python. It is a 752 KiB Sentinel-2 crop near Davis,
California, from June 27, 2025, with four bands on a 10 m grid
([source](https://github.com/weedkat/geosave/blob/main/docs/assets/README.md)).

## Open

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
scene
```

```text
<xarray.Dataset> Size: 725kB
Dimensions:         (y: 337, x: 267)
Coordinates:
  * y               (y) float64 3kB 4.268e+06 4.268e+06 ... 4.264e+06 4.264e+06
  * x               (x) float64 2kB 6.028e+05 6.028e+05 ... 6.055e+05 6.055e+05
    spatial_ref     int32 4B 32610
    start_datetime  datetime64[ns] 8B 2025-06-27T19:04:15.804000
    end_datetime    datetime64[ns] 8B 2025-06-27T19:04:15.804000
Data variables:
    red             (y, x) uint16 180kB dask.array<chunksize=(337, 267), meta=np.ndarray>
    green           (y, x) uint16 180kB dask.array<chunksize=(337, 267), meta=np.ndarray>
    blue            (y, x) uint16 180kB dask.array<chunksize=(337, 267), meta=np.ndarray>
    nir             (y, x) uint16 180kB dask.array<chunksize=(337, 267), meta=np.ndarray>
Attributes:
    stac_common_properties:  {"platform":"sentinel-2c","constellation":"senti...
    stac_extensions:         ["https://stac-extensions.github.io/view/v1.0.0/...
    AREA_OR_POINT:           Area
```

`scene` is an ordinary xarray Dataset, one variable per band, with lazy pixels.
`.gs` holds GeoSave's methods:

```python
scene.gs.crs_name, scene.gs.resolution
```

```text
('EPSG:32610', Resolution(x=10, y=-10))
```

## Compute and plot

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")
ndvi_plot = ndvi.gs.plot(cmap="YlGn", clim=(-0.2, 0.9), xlabel="")
ndvi_plot
```

![Vegetation index of the sample scene](../assets/first-raster-ndvi.png)

`ndvi` decodes the bands' scale and nodata before dividing, and stays on the
scene's grid.

## Explore on a map

```python title="Needs a notebook or a browser"
explorer = scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
explorer            # shows the map in a notebook
explorer.serve()    # or opens it in a browser tab
```

## Save and reopen

```python
from pathlib import Path

Path("output").mkdir(exist_ok=True)
path = gs.io.write_cog(ndvi.to_dataset(), "output/ndvi.tif", overwrite=True)
saved = gs.open_raster(path)
saved.gs.geobox == scene.gs.geobox
```

```text
True
```

The Cloud Optimized GeoTIFF keeps the grid and opens in any GIS.

**Next:** [find imagery for your own area](../guides/find-imagery.md), or see
[all guides](../guides/index.md).
