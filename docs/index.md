---
hide:
  - toc
  - navigation
---

# GeoSave

Turn satellite imagery into maps with Python. Prepare rasters in xarray
and vectors in GeoPandas. Train a model and share it with the pipeline
that turns new imagery into predictions.

[Install GeoSave](get-started/install.md){ .md-button .md-button--primary }
[First map](get-started/quickstart.md){ .md-button }
[Train on the CPU](guides/train.md#train-on-the-sample-pair){ .md-button }
[API reference](reference/index.md){ .md-button }

![Sentinel-2 image of fields near Davis on the left and the vegetation index on the right](assets/home-preview.png){ .gs-home-preview }

## Try it on a satellite image

Save [sample-scene.tif](assets/sample-scene.tif) in your working directory.
Run this in a notebook with the base install. The right panel shows the
normalized difference vegetation index (NDVI). Darker green marks higher values.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

rgb = scene.gs.plot(rgb=("red", "green", "blue"), xlabel="")
preview = rgb + ndvi.gs.plot(cmap="YlGn", clim=(-0.2, 0.9), xlabel="")
preview
```

[Save and check the GeoTIFF](get-started/quickstart.md#save-and-reopen)
or [explore the layers on an interactive map](guides/explore.md#work-with-multiple-layers).

## Choose a workflow

| Start with | What you can do |
| --- | --- |
| A place and dates | [Find imagery](guides/find-imagery.md) and [prepare bands on a common grid](guides/prepare-imagery.md). |
| Your own files | [Open rasters and vectors](guides/read-write.md), [publish a searchable STAC catalog](guides/catalogs.md) or [serve a map](guides/explore.md#serve-a-map-for-your-team). |
| A trained pipeline | [Predict over a region](guides/pipeline.md#predict-over-a-region) or [supply local imagery](guides/pipeline.md#use-imagery-you-already-have). [Inspect the inputs](guides/pipeline.md#inspect-the-inputs-and-reuse-the-model) to reuse `pipeline.model`. |
| Images and labels | [Try one training step on the CPU](guides/train.md#train-on-the-sample-pair). Then [pair your own files](guides/training-data.md) for supervised segmentation or add unlabelled images with [FixMatch](reference/tasks.md#segmentationfixmatch). |
| Images and measurements | [Train a regression model](reference/tasks.md#regressionsupervised) to estimate a continuous quantity such as canopy height. |
| A model of your own | [Compose modules](guides/models.md), [customize training](guides/develop.md) and [release a pipeline](guides/release.md) locally or on the Hugging Face Hub. |

Browse [guides by task](guides/index.md), [read the worked examples](examples.md)
or [trace a workflow through the source and tests](walkthrough.md).

GeoSave is in alpha. [Match your installation](get-started/install.md) to
the version of the documentation you follow.
