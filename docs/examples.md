# Example notebooks

Start with [Raster basics](https://github.com/weedkat/geosave/blob/main/examples/01_rasters.ipynb).
Make an NDVI map from Sentinel-2 L2A imagery, then prepare an image and its
land-cover labels for training. You can stop after the map to skip the data download.
For offline use, follow [First map](get-started/quickstart.md) with the bundled crop.

To try training offline, [fit one batch on a sample
pair](guides/train.md#train-on-the-sample-pair) using the CPU.

## Choose a land-cover example

Each notebook starts in a fresh kernel. **Only the forest mapping part
of notebook 4 needs a previous run.** It uses the local pipeline saved
by notebook 0.

| I want to… | Notebook | What to look for |
| --- | --- | --- |
| Understand what goes into training | [1 · Raster basics](https://github.com/weedkat/geosave/blob/main/examples/01_rasters.ipynb) | Compare grids, turn labels into polygons and measure NDVI inside each patch. Convert the paired rasters to training arrays. |
| Get satellite imagery for a place | [2 · Build a monthly image of Jakarta](https://github.com/weedkat/geosave/blob/main/examples/02_sources.ipynb) | Compare usable coverage across dates, mask clouds and align Sentinel-1 radar with Sentinel-2 reflectance. |
| Train and reuse a segmentation model | [0 · Land-cover quickstart](https://github.com/weedkat/geosave/blob/main/examples/00_quickstart.ipynb) | Train for two epochs, save `data/landcover_pipeline/`, reload it and predict on a local image. Optionally map a forest region. |
| Replace the encoder or decoder | [3 · Your own model](https://github.com/weedkat/geosave/blob/main/examples/03_model.ipynb) | Check the shape of one chip's logits before training and map a validation image. |
| Change the prediction or publishing steps | [4 · Your own pipeline stages](https://github.com/weedkat/geosave/blob/main/examples/04_pipeline.ipynb) | Follow a 2 × 2 example offline. Then turn the quickstart's class scores into monthly forest maps and a STAC catalog. |

## Run a notebook

From the repository root, run `uv sync`. Open a notebook in
[`examples/`](https://github.com/weedkat/geosave/tree/main/examples)
with the repository's `.venv` kernel. Use `examples/` as the working directory.
If `khdtk.geojson` is missing, check the directory with
`Path.cwd()` after importing `Path` from `pathlib`.

- **Teaching data.** Notebooks 0, 1 and 3 share a download of about 0.8 GB
  from [Dynamic World 300](https://huggingface.co/datasets/fatmur/dynamicworld-300/blob/11a1ea2526ee7ec2bcb1e0abd394d231fd7a71b5/README.md).
  They read the same split table in `data/dynamic_world/processed/tiles.parquet`.
- **Live imagery.** Notebook 1 uses Earth Search. Notebook 2 and the region
  sections of 0 and 4 contact Microsoft Planetary Computer. The optional
  place search in 2 uses OpenStreetMap.
- **Reruns.** The notebooks reuse the output paths. Check the
  [files each notebook writes](https://github.com/weedkat/geosave/blob/main/examples/README.md#files-written-by-the-notebooks)
  before rerunning a lesson.

## Adapt an example

For your own files, [check an image and target pair](guides/training-data.md#check-a-pair)
and match the bands and class IDs to your [training configuration](guides/train.md).
For an existing model, [inspect the pipeline inputs](guides/pipeline.md#inspect-the-inputs-and-reuse-the-model)
before supplying new imagery.
