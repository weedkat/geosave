# Guides

If you’re new to GeoSave, [make a vegetation map](../get-started/quickstart.md)
with the bundled image. For signatures, defaults and return types, use the
[API reference](../reference/index.md).

## Prepare geospatial data

| I have… | Guide |
| --- | --- |
| A file or URL | [Read a raster](read-write.md#rasters), [open a vector](read-write.md#vectors) or [access cloud storage](read-write.md#cloud-storage). |
| A place and dates | [Load Sentinel-2](find-imagery.md#load-sentinel-2-by-region) or [search individual STAC Items](find-imagery.md#search). |
| A large image | [Crop before computing](prepare-imagery.md#crop) and [choose a file format](read-write.md#choose-a-raster-format). |
| Two rasters that don’t line up | [Check the grids](../concepts/grids.md) and [reproject to a reference grid](prepare-imagery.md#put-rasters-on-one-grid). |
| Stored measurements or clouds | [Decode pixel values](prepare-imagery.md#decode-stored-values), [make masks](prepare-imagery.md#indices-and-masks) or [combine dates](prepare-imagery.md#composites-over-time). |

## Use a trained release

- **I have local imagery.** [Run a pipeline with named rasters](pipeline.md#use-imagery-you-already-have).
- **I have a region.** [Request imagery from a configured product](pipeline.md#predict-over-a-region).
- **I have a model from someone else.** [Inspect the expected bands, preprocessing and class legend](pipeline.md#inspect-the-inputs-and-reuse-the-model).
- **The scene is large.** [Choose a batch size and stage intermediate rasters on disk](pipeline.md#control-memory-use).

## Train or develop

1. [Run one training batch on the CPU](train.md#train-on-the-sample-pair)
   with the sample image and labels, then reload the pipeline.
2. For your own project, [create a workspace](train.md#create-a-workspace),
   [prepare the split table](training-data.md#build-the-table) and
   [check an image and target](training-data.md#check-a-pair).
3. Choose [supervised segmentation](train.md#the-config),
   [FixMatch](train.md#train-with-fixmatch), [regression](train.md#train-a-regression-model)
   [image classification](train.md#train-an-image-classifier) or
   [masked image modelling](train.md#pretrain-an-encoder),
   [fit and test](train.md#fit-and-test),
   then [release the pipeline](release.md).

To customize the data flow, [preprocess model inputs](preprocessing.md),
[write a step](preprocessing.md#write-a-custom-step),
[cut and merge chips](training-data.md#work-with-chips-directly),
[compose a model](models.md#compose-a-chain) or
[develop a training method](develop.md#develop-a-training-method).

## Publish and share

- [Compare imagery](explore.md#compare-two-rasters), [summarize pixels by polygon](explore.md#statistics-over-features)
  or [save a figure](explore.md#static-figures).
- [Publish a dated image](catalogs.md#publish-one-observation),
  [index an existing GeoTIFF](catalogs.md#index-an-existing-cog) or
  [publish a pipeline prediction](catalogs.md#publish-a-pipeline-prediction).
- [Reopen the catalog](catalogs.md#reopen-and-check-the-data) or
  [serve an interactive map](explore.md#serve-a-map-for-your-team).
