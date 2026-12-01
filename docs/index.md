---
hide:
  - toc
---

# GeoSave

**Geospatial machine learning in the Python you already know.** Find satellite
imagery, explore it on a map, turn it into model inputs, train a model and
publish its predictions, without leaving xarray, GeoPandas and PyTorch.

[Install](get-started/install.md){ .md-button .md-button--primary }
[Quickstart](get-started/quickstart.md){ .md-button }

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")
preview = scene.gs.plot(rgb=("red", "green", "blue"), xlabel="") + ndvi.gs.plot(
    cmap="YlGn", clim=(-0.2, 0.9), xlabel="",
)
preview
```

![Sentinel-2 imagery and its vegetation index](assets/home-preview.png)

## Why GeoSave

**Your data stays native.** A raster is an xarray Dataset, a vector is a
GeoDataFrame, a model is a PyTorch module. GeoSave adds a `.gs` accessor to
them instead of wrapping them in new types, so the rest of the ecosystem keeps
working.

**Place and meaning survive every step.** CRS, pixel grid, time, nodata,
scaling and class legends travel with the data from search to prediction, and
back into the files you publish.

**One library from imagery to a released model.** The same objects flow from
a STAC search through training into a pipeline you push to Hugging Face.

## What you can do

| | |
| --- | --- |
| **Read and write anywhere** | GeoTIFF/COG, Zarr, NetCDF, GeoParquet, GeoJSON and GeoPackage, on local disk, S3, Google Cloud Storage or the Hugging Face Hub, with one path argument. [Read and write](guides/read-write.md) |
| **Explore on a map in one line** | `scene.gs.explore()` shows rasters, vectors and catalogs in a notebook; `.serve()` turns the same map into a web page your team can open. [Explore](guides/explore.md) |
| **Find imagery by place and date** | Search Planetary Computer, Earth Search, Copernicus or any STAC API, and load the results as a lazy Dataset on the grid you choose. [Find imagery](guides/find-imagery.md) |
| **Publish results as a catalog** | Write rasters as Cloud Optimized GeoTIFFs with STAC Items, and index them in a stac-geoparquet table any STAC tool reads. [Catalogs](guides/catalogs.md) |
| **Turn imagery into model inputs** | Cut chips that keep their location and dates, sample time series by calendar, and merge predictions back onto the original grid. [Training data](guides/training-data.md) |
| **Start from state-of-the-art models** | Prithvi, Clay and DINOv3 encoders with decoders and heads, ready to fine-tune. [Models](guides/models.md) |
| **Train with current methods** | Lightning tasks for segmentation, regression, classification and pretraining, with supervised, FixMatch, mean teacher and masked image modelling methods. [Train](guides/train.md) |
| **Design your own model** | Compose registered encoders, decoders and heads by name, or register your own module; the chain connects them by their type hints. [Models](guides/models.md#design-your-own-model) |
| **Ship a model with its pipeline** | Wrap a model in a pipeline that ingests a region, predicts and publishes, and push both to the Hugging Face Hub. [Pipeline](guides/pipeline.md), [Release](guides/release.md) |

## Built for

Land-cover and crop maps, biomass and other quantities per pixel, change
detection over time series, and pretraining on unlabelled imagery.

!!! note "Alpha software"
    The API still changes between versions. These docs follow `main`; see
    [installation](get-started/install.md) to match them.
