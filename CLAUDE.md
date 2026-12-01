# GeoSave

A geospatial ML library. Rasters stay xarray objects and vectors stay
GeoDataFrames, extended through the `.gs` and `.stac` accessors; a `Pipeline`
runs a model from a region to a published product. Alpha: replace an obsolete
design instead of adapting around it. Terms are defined in [GLOSSARY.md](GLOSSARY.md).

## Structure

```text
src/geosave/
├── __init__.py          `import geosave as gs`: data management, as np and pd
├── errors.py, typing.py public exceptions and accessor-aware type hints
├── geodata/             all non-ML code
│   ├── core/            the accessors and GeoRegion
│   │   ├── raster/      GeoDataArray, GeoDataset, GeoDataTree; rules/ for validate
│   │   │   ├── transform/   pixel-changing operations (warp, nodata, temporal, ...)
│   │   │   └── utils/       structural support (stack, context readers, statistics)
│   │   └── vector/      GeoVector, GeoRecord (.gs); GeoCatalog, GeoItem (.stac); rules/
│   ├── attrs/           attr groups: attrs that mean one value together
│   ├── io/              open_* / write_* per format; raster/codecs/; storage.py
│   ├── stac/            search/, load.py, stamps/, catalog/, publish.py, extensions/
│   ├── sampling/        iter_samples, RasterChipper, RasterMerger, chip layout
│   ├── features/        spectral indices, cloud and shadow masks
│   └── viz/             plot/ (static), explore/ (Explorer, server)
├── ml/
│   ├── pipeline/        Pipeline; one package per stage, each with its base.py contract;
│   │                    prediction/torch/: Dense, Segmentation, Regression predictors;
│   │                    typing.py: values stages pass
│   └── torch/           everything that imports torch
│       ├── model/       the model
│       │   ├── chain/   ModelChain, ModuleSpec, ModuleConfig, Registry, Published
│       │   └── modules/ encoder/, decoder/, head/, monolith/
│       ├── tasks/       Lightning training: <task>/<method>/{module,datamodule,dataset}.py
│       ├── cli.py       GeosaveCLI
│       ├── callbacks/, metrics/, optim/, transforms/, criterion/
│       │                components shared by every task
│       └── typing.py    ChainModule protocol, tensor types (Image, FeatureMap, ...)
└── cli/                 `geosave create`: copies a starter into a workspace
src/templates/           starters: common/, blank/ (skeleton), tasks/<task>/{common/, methods/<method>/}
src/geosave_flows/       Prefect flows (`flows` extra); experimental, not integrated
tests/                   mirrors src/geosave; tests/flows mirrors geosave_flows
docs/                    Zensical site; the reference is generated from __all__
```

Imports point one way, checked by `tests/test_layering.py`:

- `geodata <- ml`, `geosave <- geosave_flows`; geosave never imports Prefect.
- `geodata` imports no torch at import time; `.gs.to_tensor()` imports it when called.
- `ml.pipeline` imports no ML framework and no `ml.torch`, except in a
  `<framework>/` subpackage where it is used (`prediction/torch/`). Models and
  training of a framework live in a sibling (`ml.torch`).
- `ml.torch.model` imports nothing else of `ml.torch` but `typing`, and no Lightning.

### Public namespaces

`__all__` appears only in these packages, and each is one reference page:

```python
import geosave as gs            # gs.open_raster, gs.GeoRegion, gs.StacClient, gs.RasterChipper, gs.collate, gs.Explorer
gs.io, gs.stac, gs.features, gs.attrs
from geosave.errors import ...  # validation errors and warnings
from geosave.typing import ...  # DataArray, Dataset, DataTree, GeoDataFrame with .gs
from geosave.ml import ...      # Pipeline and its stages
from geosave.ml.torch import ...            # ModelChain, registry, predictors, components
from geosave.ml.torch.model.modules import ...
from geosave.ml.torch.tasks.<task>.<method> import ...
```

`gs` holds data management only. ML code is imported, never reached through `gs`.
Every other `__init__.py` holds a docstring only, or a side effect such as
accessor registration; code imports a name from the module that defines it.

## Architecture

**Accessors on native objects.** GeoSave adds behaviour; it never wraps.

```text
xr.DataArray   .gs    GeoDataArray   one band, or bands stacked on `band`
xr.Dataset     .gs    GeoDataset     one variable per band
xr.DataTree    .gs    GeoDataTree    raster tree: raster leaves (one per collection in the pipeline)
GeoDataFrame   .gs    GeoVector      any vector: region, timespan, write
               .stac  GeoCatalog     stac-geoparquet rows: to_items, to_dataset, explore
pd.Series      .gs    GeoRecord      one vector row
               .stac  GeoItem        one STAC Item row
```

- Each concrete accessor owns its variant; `GeoRaster` holds only identical
  behaviour. Generic code calls `.gs` and never branches on type.
- `validate(*rules)` runs plain rule functions from `core/*/rules/`; a failed
  rule raises `RasterValidationError` or `VectorValidationError`.
- Metadata is CF attrs, coordinates and encoding. Attr groups read it
  (`ds.gs.nodata`) and `write_*` methods set it. CRS, transform, nodata,
  dtype and band identity survive every round trip.
- Dask-backed data stays lazy. Pixel reads, reprojection, resampling, dtype
  changes and `compute` are explicit calls.
- Every path is a `Location` (str, PathLike or UPath) with `StorageOptions`;
  `io/storage.py` turns it into a UPath, so local, `s3://`, `gs://` and `hf://`
  share one code path.

**STAC.** `stac/extensions/` is the only production importer of
`pystac.extensions`. Stamps write metadata onto a loaded Dataset. Catalogs are
stac-geoparquet GeoDataFrames read through `.stac`.

**Explorer.** Panel and HoloViews, push model, no tile server. It takes rasters,
vectors and catalogs; it displays in a notebook or runs as a web server through `.serve()`.

**Pipeline.** The main interface to use a model, as a Hugging Face pipeline, with
one stage per geospatial concern: ingestors, preprocessor, predictor, publisher.
Each stage stands on its own; its `__call__` is its contract, typed with the
values in `ml/pipeline/typing.py`, and takes and returns xarray or GeoPandas
objects. A predictor holds the model and belongs to its task and its model's
framework: it chips the samples, runs the model, merges the logits onto each
sample's grid and postprocesses them per task. `ml/pipeline/prediction/base.py`
holds the contract; each framework's predictors live in `prediction/<framework>/`.
`Pipeline` builds from YAML with jsonargparse (`from_config` / `to_config`) and
releases through `ModelHubMixin` (`push_to_hub` / `from_pretrained`), saving
`pipeline.yaml` and the model. A config names every GeoSave class by its public
namespace (`geosave.ml.Composite`, `geosave.ml.torch.SegmentationPredictor`), so
a release keeps loading when modules move.

**ModelChain.** A module is an `nn.Module` with a `returns` class attribute and
a typed `forward` (`ChainModule`). The chain runs modules in written order as a
graph of named values: a module reads its forward parameters by name and writes
its `returns`; `ModuleSpec` renames them, and `check_chain` checks every
connection's type hint at build time. `MODULES` registers classes by name;
`ModuleConfig` builds one from `name` or `class_path` with `init_args`. A
`Published` class attribute supplies a constructor argument to modules built after it.

**Training.** `GeosaveCLI` (LightningCLI) runs `tasks/<task>/<method>`; a method
that extends another imports it by absolute path. A workspace from
`geosave create` owns its configs (`<method>.yaml` for training, `pipeline.yaml`
for prediction) and `processing/` steps. Its training classes come from the
library by `class_path`, or, with `--copy-training`, from a `training/` copy the
workspace edits.

## Dataflow

```text
Inference
GeoRegion ─▶ RasterIngestor (StacClient, StacQuery ─▶ pystac Items ─▶ gs.stac.load_dataset) ─▶ Dataset
  Pipeline.ingest      one leaf per ingestor ─▶ RasterTree (staged as Zarr when large)
  Preprocessor         Steps, then iter_samples ─▶ TemporalSamples
  Predictor            RasterChipper ─▶ ChipBatch.to_tensor ─▶ model ─▶ logits
                       ─▶ RasterMerger ─▶ postprocess ─▶ PredictedRaster | PredictedGeometries
  Publisher            COG files ─▶ STAC Items ─▶ gs.stac.create_catalog ─▶ catalog ─▶ Explorer

Training
workspace config ─▶ GeosaveCLI ─▶ task DataModule ◀─ task Dataset (Preprocessor, chips, labels)
  ─▶ task Module(ModelChain) ─▶ Trainer ─▶ ModelChain.push_to_hub ─▶ Pipeline.push_to_hub
```

## Tech stack

| Concern | Dependency |
| --- | --- |
| Raster objects and metadata | xarray, cf-xarray, dask |
| Grids, reprojection, STAC loading | odc-geo, odc-stac, rasterio |
| Vectors and catalogs | GeoPandas, shapely, stac-geoparquet, rustac, pyarrow |
| STAC search and Items | pystac, pystac-client, cql2 |
| Formats | Zarr, h5netcdf/netCDF4, GDAL through rasterio (GeoTIFF/COG) |
| Remote storage | universal-pathlib, fsspec (s3fs, gcsfs in `cloud`) |
| Visualization | HoloViews, GeoViews, Panel, Bokeh, datashader |
| Models and training | torch, Lightning, timm, TerraTorch, Kornia, torchmetrics |
| Configuration | jsonargparse (LightningCLI, Pipeline), pydantic |
| Release | huggingface-hub `ModelHubMixin`, safetensors |
| Workflows (experimental) | Prefect |
| CLI | typer, questionary |

## Repeated mistakes

**Names.** A reader must understand a chunk of code from its names alone.

- A function is a verb with its object, and says what it produces from what:
  `write_raster_files`, `read_layer_attrs`, `iter_batches`. Pair inverses:
  `from_config` / `to_config`.
- A variable or parameter names the value it holds: `raster_tree`,
  `chip_predictions`, `item_rows_per_sample`. A quantity carries its unit:
  `smallest_pixel_size`.
- Reuse the term the codebase and its dependencies already use (pandas `freq`,
  xarray `method`, `open_raster_tree`). Check GLOSSARY.md before taking a word;
  `source`, `window`, `item`, `field`, `typing` and `io` already mean something here.
- An operation keeps the verb of the class that performs it: `RasterMerger`
  merges, `RasterChipper` chips. Never coin a synonym (blend, decode, score) for
  an operation the codebase already names. A model's raw output is `logits`.
- One concept is one type; direction or position belongs to where it sits.

**Callers first.** A function, parameter, fallback or guard exists because a
named caller in this repo needs it. Derive methods from a need, not by slicing
a working body. Let Python, pydantic and the dependency raise their own errors.

**Dependency first.** Before writing a mechanism, run what xarray, GeoPandas,
ODC, pystac, HoloViz, Lightning or networkx already provide on a real object;
write only the gap.

**Blank lines between steps.** Every piece of code, including snippets in
chat, docs and design sketches, separates its steps with a blank line: guard,
compute, return; one block per loop or concern. A dense block reads as one step.

## Coding style

Google-style docstrings on public API, with blank lines between steps:

```python
def rename_vars(self, mapping: dict[str, str]) -> xr.Dataset:
    """Rename data variables without changing their order or pixels.

    Args:
        mapping: Existing variable names mapped to replacement names.

    Returns:
        Dataset with renamed data variables.

    Raises:
        KeyError: A source variable is absent.

    Examples:
        >>> ds.gs.rename_vars({"B04": "red", "B08": "nir"})
        <xarray.Dataset> ...
    """
    missing = set(mapping) - set(self._obj.data_vars)
    if missing:
        raise KeyError(f"no variables {sorted(missing)}")

    renamed = self._obj.rename_vars(mapping)

    return renamed
```

- Write loops out; a comprehension has at most one `for`.
- Behaviour lives on the class that owns it. Return a native object or a plain
  value, not a throwaway container class or a dict whose keys carry structure.
- Comments state domain constraints, not syntax or history.
- A test protects a public contract a real caller uses, a round trip, a
  laziness promise or the import direction. Tests mirror `src/`.

## Commands

```bash
uv sync                          # dev group pulls geosave[all]
uv run pytest [path]             # -m slow, -m integration are deselected by default
uv run ruff check . && uv run ruff format .
uv run basedpyright <paths>
uv run zensical build            # docs
```
