# GeoSave

**Prepare satellite imagery, train geospatial models and share the pipelines that turn predictions into maps.**

[Documentation](https://weedkat.github.io/geosave/) ·
[First map](https://weedkat.github.io/geosave/get-started/quickstart/) ·
[Example gallery](https://weedkat.github.io/geosave/examples/) ·
[Notebooks](https://github.com/weedkat/geosave/tree/main/examples) ·
[API reference](https://weedkat.github.io/geosave/reference/) ·
[Code walkthrough](https://weedkat.github.io/geosave/walkthrough/)

![Sentinel-2 imagery and vegetation index near Davis, California](https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/vegetation.jpg)

## Install

GeoSave requires Python 3.12 or newer. Choose one install.

```bash
# Data preparation, analysis and interactive maps
python -m pip install geosave

# Also train models and run prediction pipelines
python -m pip install "geosave[ml]"
```

GeoSave is in alpha. See the [release notes](https://github.com/weedkat/geosave/blob/main/CHANGELOG.md)
for architecture changes and the [installation guide](https://weedkat.github.io/geosave/get-started/install/)
for cloud storage, development builds and local setup.

## Make a vegetation map

Save [sample-scene.tif](https://raw.githubusercontent.com/weedkat/geosave/main/docs/assets/sample-scene.tif)
in your working directory for the code below. The [raster lesson](https://weedkat.github.io/geosave/examples/01_rasters/)
opens a remote Sentinel-2 tile and its land-cover labels.
The image above shows the same fields in natural colour
and by normalized difference vegetation index (NDVI).

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

path = ndvi.gs.to_cog("output/ndvi.tif", overwrite=True)
saved = gs.open_raster(path)

assert saved.gs.geobox == scene.gs.geobox
print(round(saved["ndvi"].mean().compute().item(), 3))
```

Expect `0.404` and a GeoTIFF on the original 10 m grid. Rerunning replaces
`output/ndvi.tif`. [First map](https://weedkat.github.io/geosave/get-started/quickstart/) shows how to
plot the result and adapt the band names to your own files.

## Train, develop and predict

Try [one training step on the CPU](https://weedkat.github.io/geosave/guides/train/#train-on-the-sample-pair)
with the bundled image and labels. Save the pipeline, reload it and check
that the predicted class IDs cover the image grid. For a larger experiment, use the
[land-cover notebooks](https://github.com/weedkat/geosave/tree/main/examples).

| Goal | Start here |
| --- | --- |
| Train with a built-in method | [Prepare paired images and targets](https://weedkat.github.io/geosave/guides/training-data/) for [supervised segmentation](https://weedkat.github.io/geosave/guides/train/) or add unlabelled imagery with [FixMatch](https://weedkat.github.io/geosave/reference/tasks/#segmentationfixmatch). |
| Predict a continuous quantity | [Train a regression model](https://weedkat.github.io/geosave/reference/tasks/#regressionsupervised) on measured values such as canopy height. |
| Develop a model or method | [Compose a model](https://weedkat.github.io/geosave/guides/models/) with Prithvi, Clay, DINOv3 or your own modules. [Customize training and data loading](https://weedkat.github.io/geosave/guides/develop/). |
| Share a trained model | [Release a pipeline](https://weedkat.github.io/geosave/guides/release/) to a local folder or the Hugging Face Hub. |
| Use a trained release | [Predict on a region or supplied imagery](https://weedkat.github.io/geosave/guides/pipeline/), or inspect the inputs and reuse `pipeline.model`. |

## Work with geospatial data

Rasters stay xarray objects and vectors stay GeoDataFrames. GeoSave adds
`.gs` for geospatial operations and `.stac` for STAC Items and catalogs.
The base package works independently of PyTorch.

- Read and write GeoTIFF/COG, Zarr, NetCDF and GeoParquet, locally or on
  S3, Google Cloud Storage and the Hugging Face Hub.
- Explore rasters, vectors and catalogs in a notebook or
  [serve an interactive map](https://weedkat.github.io/geosave/guides/explore/) to your team.
- Search any STAC API and load the results lazily onto the grid you choose.
- [Publish imagery and predictions as STAC](https://weedkat.github.io/geosave/guides/catalogs/) with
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

[Trace a workflow through the source and tests](https://weedkat.github.io/geosave/walkthrough/),
[browse the Markdown index for agents](https://weedkat.github.io/geosave/llms.txt) or
[check a documentation change](https://weedkat.github.io/geosave/contributing/).
