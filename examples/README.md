# Land-cover notebooks

| Notebook | Result |
| --- | --- |
| [0 · Train a baseline](00_basics.ipynb) | A pixel classifier and per-class validation scores on Dynamic World labels. |
| [1 · Compare models](01_model.ipynb) | A model chain with paired augmentation, evaluated on the same validation tiles. |
| [2 · Map vegetation in Jakarta](02_sources.ipynb) | A Sentinel-2 NDVI crop saved to `data/jakarta/ndvi.tif`. |
| [3 · Fine-tune Prithvi](03_inputs.ipynb) | Whole-scene test scores and a model with its class legend in `data/landcover_release/`. |
| [4 · Map a forest](04_pipeline.ipynb) | A pipeline built from your own stages, then from built-in ones; dated land-cover maps in `data/khdtk_maps/`, using the release from notebook 3. |

## Run the notebooks

Run `uv sync` at the repository root. Open each notebook with the repository’s `.venv` kernel and `examples/` as its working directory. Run notebook 3 before 4.

Notebooks 0, 1 and 3 share a download of Sentinel-2 imagery and Dynamic World annotations in `data/dynamic_world/`. Notebook 3 also downloads pretrained weights. Notebooks 2 and 4 read imagery from Microsoft Planetary Computer. [Dataset card](https://huggingface.co/datasets/fatmur/dynamicworld-300/blob/99e1222862a8100eecd8193210cb09b1b61b6c24/README.md) · [Original annotations, Tait et al. (CC BY 4.0)](https://doi.org/10.1594/PANGAEA.933475).

Rerunning notebook 4 replaces its staging folder (`data/khdtk_run/`) and published maps (`data/khdtk_maps/`).
