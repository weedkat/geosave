# Example gallery

Read the notebooks here without installing GeoSave. Each lesson includes its
code and available saved results. Open the notebook in Jupyter to change the
inputs or interact with a map.

<div class="gs-gallery" markdown="1">

<div markdown="1">

[![Satellite image and original annotations](examples/00_quickstart-original-pair.png)](examples/00_quickstart.md)

**[00 · Train and map land cover](examples/00_quickstart.md)**

Follow a Sentinel-2 tile from annotations to a released segmentation pipeline.
Compare training curves and optionally [calibrate class thresholds](examples/00_quickstart.md#calibrate-class-thresholds).

</div>

<div markdown="1">

[![Vegetation index across the tile](examples/01_rasters-map.png)](examples/01_rasters.md)

**[01 · Explore a raster](examples/01_rasters.md)**

Start here for raster basics. Measure vegetation inside land-cover patches
and prepare an image and label pair.

</div>

<div markdown="1">

[![Monthly optical composite](examples/02_sources-monthly.png)](examples/02_sources.md)

**[02 · Find satellite imagery](examples/02_sources.md)**

Inspect observations over Jakarta and combine Sentinel-2 reflectance
with Sentinel-1 radar on the same grid.

</div>

<div markdown="1">

```text
image
  ↓  encoder
pyramid
  ↓  decoder
feature_map
  ↓  dense head
logits
```

**[03 · Build a model](examples/03_model.md)**

Replace the encoder and decoder, inspect the named tensors and train on
synthetic samples. This lesson runs offline.

</div>

<div markdown="1">

```text
Segmentation pipeline
          ↓
   Tree probability
          ↓
   Threshold ≥ 0.7
          ↓
      Forest mask
```

**[04 · Build a forest pipeline](examples/04_pipeline.md)**

Reuse the release from 00 and add a decision rule for trees.
This lesson has code only.

</div>

<div markdown="1">

[![Synthetic reference and prediction](examples/05_training-predict.png)](examples/05_training.md)

**[05 · Customize training](examples/05_training.md)**

Build a Dataset, DataModule and LightningModule from scratch. Compare
the reloaded pipeline's predictions with synthetic labels.

</div>

</div>

## Inspect a run

[![Three loss charts in TensorBoard](assets/examples/tensorboard.png)](examples/00_quickstart.md#live-tensorboard-optional)

**[Monitor training in TensorBoard](examples/00_quickstart.md#live-tensorboard-optional)**.
Compare loss by step with training and validation loss at each epoch.

[![Explorer showing the NDVI style controls](assets/explorer-ndvi.png)](guides/explore.md)

**[Explore a map](guides/explore.md)**. Adjust the vegetation colour scale,
inspect pixels or [compare biomass over time](guides/explore.md#biomass-over-time).

## Run a notebook

Run `uv sync` from a checkout, select its `.venv` kernel and use `examples/`
as the working directory. Check the [downloads, credentials and files written
by each lesson](https://github.com/weedkat/geosave/blob/main/examples/README.md)
before running it. Notebook 04 needs the local data and saved pipeline from 00.

For a small offline example, try [First map](get-started/quickstart.md)
or [train on the sample pair](guides/train.md#train-on-the-sample-pair).
