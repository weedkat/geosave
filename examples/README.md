# GeoSave notebooks

Start with [Raster basics](01_rasters.ipynb) to make a vegetation map.
You can stop after saving the GeoTIFF, before the teaching data download.
The [offline guide](../docs/get-started/quickstart.md) uses the bundled crop.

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

## Land-cover examples

| Notebook | What you'll do | Inputs |
| --- | --- | --- |
| [0 · Quickstart](00_quickstart.ipynb) | Train for two epochs, release a pipeline and map a held-out raster. Optionally map the KHDTK Wanadipa forest in 2023. | Teaching data, then live imagery for the forest. |
| [1 · Raster basics](01_rasters.ipynb) | Map NDVI, change resolution, measure vegetation in land-cover polygons and prepare training arrays. | Earth Search, then teaching data. |
| [2 · Build a monthly image of Jakarta](02_sources.ipynb) | Compare cloud-masked composites and save monthly NDVI, reflectance and radar backscatter. | Live imagery. The optional place search uses OpenStreetMap. |
| [3 · Your own model](03_model.ipynb) | Connect an encoder, decoder and head, check a chip's logits and train on the same raster pairs as notebook 0. | Teaching data only. No saved model needed. |
| [4 · Your own pipeline stages](04_pipeline.ipynb) | Fill gaps across dates, classify forest pixels and publish monthly maps for 2019. | The 2 × 2 example runs offline. The forest section needs the release from notebook 0 and live imagery. |

Notebooks 0, 1 and 3 download about 0.8 GB of Sentinel-2 imagery and Dynamic
World annotations to `data/dynamic_world/` on the first run. They share the
files and split assignments listed in `processed/tiles.parquet`. Notebooks 0,
2 and 4 use Microsoft Planetary Computer for live imagery. See the
[dataset card](https://huggingface.co/datasets/fatmur/dynamicworld-300/blob/11a1ea2526ee7ec2bcb1e0abd394d231fd7a71b5/README.md)
and [original annotations by Tait et al. (CC BY 4.0)](https://doi.org/10.1594/PANGAEA.933475).

## Files written by the notebooks

All paths are relative to `examples/`. Change an output path before rerunning
if you need to keep a particular result.

| Notebook | Output |
| --- | --- |
| 0 | `lightning_logs/00_quickstart/`, `data/landcover_pipeline/` and optionally `data/khdtk_maps/2023/catalog.parquet` |
| 1 | `output/ndvi.tif` |
| 2 | `data/jakarta/ndvi.tif` and `data/jakarta/monthly.zarr` |
| 3 | `lightning_logs/03_model/` |
| 4 | `data/khdtk_forest/2019/catalog.parquet` |

Saving a pipeline again updates its configuration and weights. Repeating a
GeoTIFF or Zarr write replaces the file or store. Publishing the maps in notebooks 0 and 4
writes fresh GeoTIFFs under `assets/` beside the catalog, then replaces
`catalog.parquet`. Older map files remain on disk.
