# Examples

Notebooks that build complete land-cover workflows, in
[`examples/`](https://github.com/weedkat/geosave/tree/main/examples).

| Notebook | You build |
| --- | --- |
| 0 · Train a baseline | a pixel classifier with per-class validation scores on Dynamic World labels |
| 1 · Compare models | a model chain with paired augmentation, on the same validation tiles |
| 2 · Map vegetation in Jakarta | a Sentinel-2 NDVI crop from Planetary Computer |
| 3 · Fine-tune Prithvi | a fine-tuned model with its class legend, released to a folder |
| 4 · Map a forest | a pipeline from your own stages, then from built-in ones, producing dated land-cover maps |

Run `uv sync` at the repository root, open each notebook with the `.venv`
kernel and `examples/` as the working directory, and run notebook 3 before 4.
