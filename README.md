# GeoSave

**Prepare satellite imagery, train geospatial models and share the pipelines that turn predictions into maps.**

[Documentation](https://weedkat.github.io/geosave/) ·
[First map](docs/get-started/quickstart.md) ·
[Notebooks](examples/README.md) ·
[API reference](https://weedkat.github.io/geosave/reference/) ·
[Code walkthrough](docs/walkthrough.md)

![Sentinel-2 imagery and vegetation index near Davis, California](https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/vegetation.jpg)

## Install

Use Python 3.12+ and Git. For data preparation, analysis and maps, install
the base package from the branch these docs describe.

```bash
python -m pip install --upgrade "geosave @ git+https://github.com/weedkat/geosave.git@main"
```

For training or prediction, choose the install with PyTorch and Lightning.

```bash
python -m pip install --upgrade "geosave[ml] @ git+https://github.com/weedkat/geosave.git@main"
```

GeoSave is in alpha. See [installation](docs/get-started/install.md) for
PyPI releases, development builds, optional dependencies and local setup.

## Make a vegetation map

Save [sample-scene.tif](https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/sample-scene.tif)
in your working directory for the code below. The [raster lesson](examples/01_rasters.ipynb)
loads Sentinel-2 L2A imagery for the same area from Earth Search instead.
The image above shows the same fields in natural colour
and by normalized difference vegetation index (NDVI).

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

path = gs.io.write_cog(ndvi.to_dataset(), "output/ndvi.tif", overwrite=True)
saved = gs.open_raster(path)

assert saved.gs.geobox == scene.gs.geobox
print(round(saved["ndvi"].mean().compute().item(), 3))
```

Expect `0.404` and a GeoTIFF on the original 10 m grid. Rerunning replaces
`output/ndvi.tif`. [First map](docs/get-started/quickstart.md) shows how to
plot the result and adapt the band names to your own files.

## Train, develop and predict

Try [one training step on the CPU](docs/guides/train.md#train-on-the-sample-pair)
with the bundled image and labels. Save the pipeline, reload it and check
that the predicted class IDs cover the image grid. For a larger experiment, use the
[land-cover notebooks](examples/README.md).

| Goal | Start here |
| --- | --- |
| Train with a built-in method | [Prepare paired images and targets](docs/guides/training-data.md) for [supervised segmentation](docs/guides/train.md) or add unlabelled imagery with [FixMatch](docs/guides/train.md#train-with-fixmatch). |
| Predict a continuous quantity | [Train a regression model](docs/guides/train.md#train-a-regression-model) on measured values such as canopy height. |
| Develop a model or method | [Compose a model](docs/guides/models.md) with Prithvi, Clay, DINOv3 or your own modules. [Customize training and data loading](docs/guides/develop.md). |
| Share a trained model | [Release a pipeline](docs/guides/release.md) to a local folder or the Hugging Face Hub. |
| Use a trained release | [Predict on a region or supplied imagery](docs/guides/pipeline.md), or inspect the inputs and reuse `pipeline.model`. |

## Work with geospatial data

Rasters stay xarray objects and vectors stay GeoDataFrames. GeoSave adds
`.gs` for geospatial operations and `.stac` for STAC Items and catalogs.
The base package works independently of PyTorch.

- Read and write GeoTIFF/COG, Zarr, NetCDF and GeoParquet, locally or on
  S3, Google Cloud Storage and the Hugging Face Hub.
- Explore rasters, vectors and catalogs in a notebook or
  [serve an interactive map](docs/guides/explore.md) to your team.
- Search any STAC API and load the results lazily onto the grid you choose.
- [Publish imagery and predictions as STAC](docs/guides/catalogs.md) with
  Cloud Optimized GeoTIFFs and a GeoParquet catalog.
- Cut model-ready chips that keep their location, and merge predictions back.
- Work on pictures without georeferencing, such as PNG or JPEG datasets, on a
  pixel grid.

## Development

```bash
git clone https://github.com/weedkat/geosave.git
cd geosave
uv sync
uv run pytest
```

[Trace a workflow through the source and tests](docs/walkthrough.md),
[browse the Markdown index for agents](docs/llms.txt) or
[check a documentation change](docs/contributing.md).
