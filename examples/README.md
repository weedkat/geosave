# GeoSave notebooks

Start with [Raster basics](01_rasters.ipynb) to explore a Sentinel-2 tile
and measure vegetation inside land-cover patches.
The [offline guide](../docs/get-started/quickstart.md) uses the bundled crop.

To extend GeoSave, start with [your own model](03_model.ipynb) to see how
named inputs and outputs connect modules. Then follow [the pipeline
example](04_pipeline.ipynb) to turn tree probabilities into a forest mask
and reload the custom pipeline with `AutoPipeline`.
In [custom training](05_training.ipynb), build a Dataset, DataModule and
LightningModule from scratch and publish your pipeline. See the
[Lightning training guide](../docs/guides/train.md) for configuration options.

## Run from a checkout

1. Run `uv sync` in the repository root.
2. Open a notebook in your notebook editor. Select the repository's `.venv`
   kernel and set the working directory to `examples/`.
3. Run the cells in order in a fresh kernel. To check the working directory,
   run the following cell. Both results should be `True`.

```python
from pathlib import Path

print(Path("../docs/assets/sample-scene.tif").is_file())
print(Path("khdtk.geojson").is_file())
```

## Example notebooks

| Notebook | What you'll do | Inputs |
| --- | --- | --- |
| [0 · Quickstart](00_quickstart.ipynb) | Compare original and training labels, train for two epochs, release a pipeline and map a held-out raster. Optionally map the KHDTK Wanadipa forest for 21–27 August 2023. | Teaching data, then live imagery for the forest. |
| [1 · Raster basics](01_rasters.ipynb) | Inspect xarray rasters, mask NDVI to trees, compare patches and prepare model inputs. | Two GeoTIFFs from Hugging Face. |
| [2 · Find satellite imagery](02_sources.ipynb) | Find Menteng, browse STAC Items, combine optical and radar imagery and connect a custom product to a pipeline. | Live imagery and OpenStreetMap place search. |
| [3 · Your own model](03_model.ipynb) | Build a custom encoder and decoder, wrap a complete network, train for ten steps and reload the weights. | Synthetic tensors only. Runs offline. |
| [4 · Build your own pipeline](04_pipeline.ipynb) | Apply the built-in segmentation pipeline to a test tile, define a forest pipeline and reload it for a region. | Notebook 0's data and release. The last cell fetches live imagery. |
| [5 · Build your own training workflow](05_training.ipynb) | Train on synthetic RGB images, save and reload your pipeline and optionally share it on the Hugging Face Hub. | Runs offline. Only the optional upload needs a Hub account. |

Quickstart resumes from `lightning_logs/00_quickstart/0/checkpoints/last.ckpt`.
After two epochs, Lightning skips training. The notebook tests the final
weights. Optionally calibrate class thresholds on validation tiles before
saving the pipeline. Older runs with only epoch-named checkpoints start fresh.
If you only have the saved pipeline, jump to **Reload and predict on a held-out tile**.

The optional TensorBoard cell shows live training loss every ten steps.
The pandas plots read `csv/0/metrics.csv` from the run directory to compare training and validation
loss and accuracy at the last training step of each epoch.

Notebook 0 downloads about 0.8 GB of Sentinel-2 imagery and Dynamic
World annotations to `data/dynamic_world/` on the first run. It reads the
file paths and split assignments from `processed/tiles.parquet`. Notebooks 0,
2 and 4 use Microsoft Planetary Computer for live imagery. Notebook 2 uses OpenStreetMap
Nominatim for place search, as do the map captions in notebooks 0 and 1. Pass
`show_location=False` to `.gs.plot()` to skip the lookup and hide the centroid.
See the
[dataset card](https://huggingface.co/datasets/fatmur/dynamicworld-300/blob/11a1ea2526ee7ec2bcb1e0abd394d231fd7a71b5/README.md)
and [original annotations by Tait et al. (CC BY 4.0)](https://doi.org/10.1594/PANGAEA.933475).

## Training statistics

Notebook 0 computes band means and standard deviations from decoded
training images. The [LightningCLI config](configs/quickstart.yaml) contains
those values for the pinned dataset. If you change the bands or split,
recompute them with notebook 0. List the means and standard deviations in
the same band order as `SelectBands` when updating `Normalize` in the config.

Before notebook 4, run notebook 0 through **Save the pipeline**.
Keep `data/dynamic_world/processed/` and `data/landcover_pipeline/` in place.
Notebook 4’s final cell uses the saved ingestor to fetch Sentinel-2 imagery for
KHDTK Wanadipa for 21–27 August 2023.

## Files written by the notebooks

All paths are relative to `examples/`. Change an output path before rerunning
if you need to keep a particular result.

| Notebook | Output |
| --- | --- |
| 0 | `lightning_logs/00_quickstart/`, `data/landcover_pipeline/` and optionally `data/khdtk_maps/2023/catalog.parquet` |
| 1 | `output/ndvi.tif` |
| 2 | `data/jakarta/monthly.zarr` |
| 3 | `model/custom_segmentation/` |
| 4 | `data/tile_maps/` (class IDs, confidence and catalog) and `model/forest_pipeline/` |
| 5 | `model/color_segmentation/` |

Notebooks 3 and 4 define custom classes in the kernel. To reload after a
restart, run the imports and class definitions first. For a shared release,
import the classes from a Python module before creating and saving the workflow.

Saving a pipeline again updates its configuration and weights. Repeating a
GeoTIFF or Zarr write replaces the file or store. Publishing the maps in notebook 0
writes fresh GeoTIFFs under `assets/` beside the catalog, then replaces
`catalog.parquet`. Older map files remain on disk.
