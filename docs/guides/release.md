# Release a trained model

Choose what to share based on what the recipient will do. Use the
[`ml` extra](../get-started/install.md#extras) for these examples.

| Goal | Files to keep | Entry point |
| --- | --- | --- |
| Resume a training run | Workspace, data and Lightning checkpoint | [Train](train.md#fit-and-test) |
| Predict from a region or supplied images | Whole release directory | [`Pipeline.from_pretrained`](#load-and-inspect-the-release) |
| Call the network on prepared tensors | `model/` inside the release | [`ModelChain.from_pretrained`](#save-and-load-a-model) |

## Release a pipeline

Start with your checkpoint from [Train](train.md#predict-and-release).
Replace `version_0` with your run. Use the same method package as the
training config, either `supervised` as below or `fixmatch`.
The Lightning module restores the trained model. The DataModule restores
ingestion, preprocessing, sampling, chipping and prediction settings,
including the class legend. It can build the pipeline without opening
the training table.

```python title="From the workspace root with your own training checkpoint"
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule, SemSegModule

checkpoint = "artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt"

module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)
data = SemSegDataModule.load_from_checkpoint(checkpoint, weights_only=False)

pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("landcover-s2")
```

If you still have `module` and `data` after training in Python, use the last
two lines directly. Keep the checkpoint to resume training. Distribute the
whole release folder for prediction.

```text
landcover-s2/
├── config.json         model class and configuration of each pipeline stage
├── model/
│   ├── config.json     model chain and constructor arguments
│   ├── model.safetensors
│   └── README.md
└── README.md
```

The top-level `config.json` identifies each stage by `class_path` and
`init_args`. The ingestor can fetch imagery for each key in
`products`. The recipient supplies any other inputs as named
rasters. A publisher lets the recipient write a prediction to a destination
of their choice. Both stages are optional.

## Load and inspect the release

Start a fresh Python session. Open the directory containing the top-level
`config.json`. This also works with `sample-pipeline/` from the
[CPU example](train.md#train-on-the-sample-pair).

```python title="With the local landcover-s2 release"
from geosave.ml import Pipeline

pipeline = Pipeline.from_pretrained("landcover-s2")

if pipeline.ingestor is not None:
    for name, source in pipeline.ingestor.products.items():
        print(name, type(source).__name__, source.bands)

print(pipeline.predictor.class_map)
```

### Check a held-out prediction

For the workspace release, test a local image before sharing. The class
map and nodata should match your training config, and the prediction
should cover the same grid as the supplied scene.

```python title="With the reloaded workspace pipeline and test raster"
import geosave as gs
from geosave.ml import PipelineData

image = gs.open_raster("data/test/scene_d.tif")
result = pipeline(PipelineData(rasters={"image": image}), device="cpu")
class_ids = result.prediction["class_id"]

assert class_ids.gs.geobox == image.gs.geobox
assert class_ids.gs.flags.class_map == {0: "background", 1: "target"}
assert class_ids.gs.nodata == 255
```

Share the release directory with the GeoSave version, the input names
and units, and a small example of [how to run it](pipeline.md).
List any custom Python packages needed to import the saved classes.

## Push to the Hub

Use a repository you can write to. Share the revision alongside the
repository name so a recipient can load the exact release you tested.

```python title="With the local pipeline and a Hugging Face token with write access"
repo = "your-account/landcover-s2"
commit = pipeline.push_to_hub(repo)

reloaded = Pipeline.from_pretrained(repo, revision=commit.oid)
```

### Check a deployed release

Record the release revision with each prediction. To check a worker, give
it the same dated raster you used for a direct call to that revision.
For land cover, compare class IDs, grid, observation dates, nodata and the
class legend. Run this check without the training workspace, table or
checkpoint to catch dependencies on local training files.

## Save and load a model

When you only need the trained `ModelChain`, you can load it directly
from the release's local subdirectory.

```python title="With a local ModelChain release"
from geosave.ml.torch import ModelChain

model = ModelChain.from_pretrained("landcover-s2/model")
model.eval()
```

A chain saved on its own with `model.save_pretrained(...)` contains its
architecture and weights. Keep the pipeline configuration to recover the
source bands, preprocessing steps, sampling and output legend.

## Update older configurations

Column names refer to a training table. Raster names refer to keys a step
selects from `PipelineData.rasters`. Update the keys in a copy of the config
using the owner of each argument.

| Where | Old key | Current key |
| --- | --- | --- |
| Training YAML, `model.init_args.model` for `EncoderDecoderConfig` | `weights` | `encoder_weights` |
| Training YAML, `data.init_args` | `rasters` | `raster_columns` |
| Training YAML, `data.init_args` | `preprocessor` | `preprocessing_steps` |
| Training YAML, `data.init_args` | `ingestor.inputs` | `ingestor.products`, keyed by raster name |
| `Sentinel1RTC.init_args` in training YAML or a release's `config.json` | `provider: planetary_computer` | Remove `provider` for Sentinel-1 RTC. Keep the provider on Sentinel-2 products. |
| Preprocessing steps | `raster_names` | `targets` for updates, `inputs` and `output` for Stack |
| DataModule and predictor | `cloud_mask` | `invalid_mask`, with True for invalid pixels |
| `RegressionHead` arguments in a training config or `model/config.json` | `units` | `shared_unit` |

In a release, edit `preprocessor.init_args.steps`. In a training config,
edit `preprocessing_steps`. Put the acquisition bands on each product
and list the model bands in `SelectBands` for both file and region runs.
Omit the ingestor for supplied-only files. Add `MaskAndScale` for inputs
that used `decode: true`. Move grid alignment and compositing into the
ordered steps, before filling gaps and stacking channels.

For each previous mask, request the required measurements and add a
[mask step](pipeline.md#leave-clouds-out-of-the-prediction) before dropping
the relevant bands. Preserve the old daily grouping explicitly with
`groupby: solar_day` when required. Compare the prepared inputs on a known
scene before releasing the new configuration.

Keep `weights` on the encoder itself and `RegressionPredictor.units` as a
list with one unit per output variable. The head's `shared_unit` is a
single string or `null`.

### Restore an older segmentation checkpoint

If the checkpoint still loads and only the DataModule argument names
changed, pass the original column names and recreate the steps in order.
This example uses a single `image` column and four Sentinel-2 bands.

```python title="With a trusted checkpoint from supervised segmentation"
import geosave as gs
from geosave.ml import FillMissing, Ingestor, MaskAndScale, SelectBands, Stack
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule, SemSegModule

checkpoint = "path/to/older.ckpt"
module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)

bands = ["B02", "B03", "B04", "B08"]
image = gs.products.Sentinel2L2A(bands=bands, groupby="solar_day")

steps = [
    SelectBands(bands, targets=["image"]),
    MaskAndScale(targets=["image"]),
    FillMissing(value=0.0, targets=["image"]),
    Stack(inputs=["image"], output="image", dtype="float32"),
]

data = SemSegDataModule.load_from_checkpoint(
    checkpoint,
    weights_only=False,
    raster_columns=["image"],
    ingestor=Ingestor(products={"image": image}),
    preprocessing_steps=steps,
)

pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("landcover-s2-migrated")
```

Older releases with `pipeline.yaml` and a top-level `model.safetensors`
need a fresh export. If the checkpoint references a retired Python class,
use the original environment to export the model state and training
settings. Rebuild the same architecture and stages in the current version,
load the state with `strict=True`, and save the pipeline in a new directory.
Check the band order, chip size, overlap and class map against the old
release and compare predictions on the same raster before switching over.

### Load an older regression chain

Regression heads and the Granite biomass model now name their output
`estimates`. A chain that ends with either module can use that default.
If a downstream module still reads `logits`, the old name can appear as an
unexpected argument in `model.inputs`. In a copy of `model/config.json`,
add `"outputs": ["logits"]` to the producing module alongside its `name` or
`class_path`. This preserves that connection. For a new chain use
`"inputs": ["estimates"]` on the consuming module.

For a module that instantiates `DenseHead` directly, rename
`init_args.num_classes` to `init_args.out_channels`. Its default output is
`raw_outputs`. Keep `num_classes` on `SegmentationHead` and `variables` on
`RegressionHead`. These configuration edits leave the weights unchanged.

## Release a custom model

Build a [model chain](models.md#compose-a-chain) with
`ModelChain.from_config` so it has the recipe needed to reload the weights.
The saved recipe sets `pretrained` to false for GeoSave encoders, so loading
uses the released weights without downloading the original encoder weights.

For a [third-party model](models.md#use-a-third-party-model), put it in a
chain with named inputs and outputs to use the built-in dense predictors.
They read the chain's pixel inputs and context. A custom predictor can
support another model class that implements the Hugging Face
`ModelHubMixin`, such as a PyTorch model inheriting `PyTorchModelHubMixin`.

Use public paths such as `geosave.ml.Stack` and
`geosave.ml.torch.SegmentationPredictor` in configurations. Make custom
classes importable wherever the release loads. The release stores their
configuration and the model's weights, so distribute your Python code
alongside it.
