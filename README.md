# GeoSave

**Geospatial machine learning in the Python you already know.**

Find satellite imagery, explore it on a map, turn it into model inputs, train
a model and publish its predictions, without leaving xarray, GeoPandas and
PyTorch.

[Documentation](https://weedkat.github.io/geosave/) ·
[Quickstart](https://weedkat.github.io/geosave/get-started/quickstart/) ·
[Examples](examples/README.md)

![Sentinel-2 imagery and vegetation index near Davis, California](https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/vegetation.jpg)

## Why GeoSave

- **Your data stays native.** Rasters are xarray Datasets, vectors are
  GeoDataFrames, models are PyTorch modules; GeoSave adds a `.gs` accessor.
- **Place and meaning survive every step.** CRS, grid, time, nodata, scaling
  and class legends travel from search to prediction and into published files.
- **One library from imagery to a released model.** Search STAC, train with
  Lightning, and push the model with its pipeline to the Hugging Face Hub.

## What you can do

- Read and write GeoTIFF/COG, Zarr, NetCDF and GeoParquet, locally or on
  S3, Google Cloud Storage and the Hugging Face Hub.
- Explore rasters, vectors and catalogs on a map in a notebook, or serve it
  to your team with `.serve()`.
- Search any STAC API and load the results lazily onto the grid you choose.
- Publish rasters as COGs with STAC Items and a stac-geoparquet catalog.
- Cut model-ready chips that keep their location, and merge predictions back.
- Fine-tune Prithvi, Clay and DINOv3, or compose your own model from
  registered modules.
- Train segmentation, regression, classification and pretraining tasks with
  supervised and semi-supervised Lightning methods.

GeoSave is **Alpha**: the API still changes.

## Install

Python 3.12+:

```bash
python -m pip install --upgrade "geosave[ml] @ git+https://github.com/weedkat/geosave.git@main"
```

Development builds are on [TestPyPI](https://test.pypi.org/project/geosave/);
see [installation](https://weedkat.github.io/geosave/get-started/install/) for
them, PyPI releases and extras.

## A first map

```python
from urllib.request import urlretrieve

import geosave as gs

urlretrieve(
    "https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/sample-scene.tif",
    "scene.tif",
)
scene = gs.open_raster("scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")
gs.io.write_cog(ndvi.to_dataset(), "ndvi.tif")
scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
```

## Development

```bash
git clone https://github.com/weedkat/geosave.git
cd geosave
uv sync
uv run pytest
```

See [contributing](https://weedkat.github.io/geosave/contributing/).
