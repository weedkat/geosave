# Release a trained model

Choose what to share based on what the recipient will do. Use the
[`ml` extra](../get-started/install.md#extras) for these examples.

| Goal | Files to keep | Entry point |
| --- | --- | --- |
| Resume a training run | Workspace, data and Lightning checkpoint | [Train](train.md#resume-training) |
| Predict from a region or supplied images | Whole release directory | [`AutoPipeline.from_pretrained`](#load-and-inspect-the-release) |
| Call the network on prepared tensors | Whole release directory | [`pipeline.model`](#save-and-load-a-model) |

## Release a pipeline

```python title="After trainer.fit(module, datamodule=data)"
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_training(module, data)
pipeline.save_pretrained("my-pipeline")

restored = AutoPipeline.from_pretrained("my-pipeline")
```

The DataModule pairs the trained network with its inference settings.
Make any [task-specific adjustments](../reference/ml.md#task-outputs) on
the pipeline you save. Rebuilding from training starts from the DataModule's
settings again. Keep the trained model and its pipeline together for deployment.

### From a workspace checkpoint

Use the [method package](../reference/tasks.md) selected in the YAML.
Restore the module and DataModule from the same trusted checkpoint.
For example, the supervised segmentation workspace uses these classes.

```python title="From the workspace root with your own training checkpoint"
from geosave.ml import AutoPipeline
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule, SemSegModule

checkpoint = "artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt"

module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)
data = SemSegDataModule.load_from_checkpoint(checkpoint, weights_only=False)

pipeline = AutoPipeline.from_training(module, data)
pipeline.save_pretrained("landcover-s2")
```

For FixMatch, import both classes from `geosave.ml.torch.tasks.segmentation.fixmatch`
and use its run directory. For regression, use `RegressionModule` and
`RegressionDataModule` from `geosave.ml.torch.tasks.regression.supervised`.
The built-in methods can create a pipeline without opening the training table.

To restore a Python checkpoint, rebuild the network
and pass it as `model=` to `SemSegModule.load_from_checkpoint`. LightningCLI
checkpoints already include the network configuration.

```text
landcover-s2/
├── config.json         model and inference stages
├── model.safetensors   trained weights
└── README.md           model card
```

The top-level `class_path` identifies the concrete pipeline. Its `init_args`
hold the constructor settings, including the model, ingestor and preprocessor.
Each component has its own `class_path` and `init_args`. Preserve the execution
order in `init_args.model.init_args.modules`. The model's `selected_out_keys`
specify the outputs it returns.

### Rebuild a workflow from configuration

Use `to_config()` to inspect or copy a workflow without its trained weights.
Declare constructor parameters explicitly for automatic reconstruction.
For each named parameter, GeoSave saves the current attribute with the same
name. For example, assigning `pipeline.preprocessor` replaces the recipe in
the next release. If the attribute is absent, GeoSave uses the original
argument or its default. Inspect `pipeline.init_args` before saving.

```python title="With a segmentation pipeline from the training guide"
import json
from geosave.ml import AutoPipeline

config = json.loads(json.dumps(pipeline.to_config()))
config["init_args"]["chip_overlap"] = 0.25

rebuilt = AutoPipeline.from_config(config)
assert rebuilt.chip_overlap == 0.25
```

`AutoPipeline` chooses the pipeline class from `class_path`. When you already
know the task, you can call `SegmentationPipeline.from_config(config)`
directly. Both calls construct a fresh model from its architecture. Use
`AutoPipeline.from_pretrained` when you need the trained weights.
Only load trusted configurations and releases. Their class paths identify
Python code that runs during reconstruction.

## Migrate a dense prediction release

Keep the original release and a held-out prediction for comparison.
`from_pretrained()` accepts an older layout with constructor fields beside
`class_path`. If all components and weights still load, save to a new directory
with `save_pretrained()` to write the nested layout. For `from_config()`,
put the constructor fields under `init_args`.

For older releases with missing classes or a separate `predictor`, rebuild
the task pipeline with its current constructor and importable components.
Check model keys, preprocessing outputs, chip settings and the legend.
Renaming a class in JSON alone cannot guarantee compatible weight names.

Compare the same scene's grid and scores before replacing the release.
Rename `min_confidence` to [`thresholds`](../reference/ml.md#segmentation)
in older segmentation configs. Preserve `null` to keep every valid winner.
Omitting the field instead applies the current default of 0.5.

## Load and inspect the release

Start a fresh Python session. Open the directory containing the
`config.json`. This also works with `sample-pipeline/` from the
[CPU example](train.md#train-on-the-sample-pair).

```python title="With the local landcover-s2 release"
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_pretrained("landcover-s2")
print(pipeline)
print(pipeline.raster_sources)
```

### Check a held-out prediction

For the workspace release, test a local image before sharing. The class
map and nodata should match your training config, and the prediction
should cover the same grid as the supplied scene.

```python title="With the reloaded workspace pipeline and test raster"
import geosave as gs
image = gs.open_raster("data/test/scene_d.tif")
output = pipeline(rasters=image, device="cpu")
class_ids = output.class_ids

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

reloaded = AutoPipeline.from_pretrained(repo, revision=commit.oid)
```

### Check a deployed release

Record the release revision with each prediction. To check a worker, give
it the same dated raster you used for a direct call to that revision.
For land cover, compare class IDs, grid, observation dates, nodata and the
class legend. Run this check without the training workspace, table or
checkpoint to catch dependencies on local training files.

## Save and load a model

Access the trained network through `pipeline.model`. To share a
`Model` for fine-tuning, save it in its own directory.

```python title="With the local landcover-s2 pipeline"
from geosave.ml import AutoPipeline
from geosave.ml.torch import Model

pipeline = AutoPipeline.from_pretrained("landcover-s2")
pipeline.model.save_pretrained("landcover-network")

model = Model.from_pretrained("landcover-network")
model.eval()
```

A model saved on its own with `model.save_pretrained(...)` contains its
architecture and weights. Keep the pipeline configuration to recover the
source bands, preprocessing steps, temporal grouping and output legend.

## Save custom stages

[Notebook 04](../examples/04_pipeline.md#save-and-reload) saves a custom
pipeline and its nested segmentation pipeline together.

Inspect `pipeline.to_config()` before saving. A model using
`ModelHubMixin` named `model` stores its weights at the root. Additional
Hub models and nested pipelines, including lists of them, save their own
files in numbered subdirectories. Load the outer workflow with
`AutoPipeline.from_pretrained` to restore the components together.

Use importable classes for the pipeline and its components. Annotate
nested stages with their types. For ordinary preprocessing steps and products,
store constructor arguments under matching attribute names or provide
`to_config()` with their constructor arguments. Pipeline subclasses capture
their own arguments automatically. Keep execution settings on `__call__` so
each run can choose a device or batch size.

A warning about `__main__` means another process may be unable to import a
class. Put the implementation in an importable module and update its
`class_path` in `config.json` or rebuild the release using the imported class.
Input data and execution settings stay outside the recipe.

## Release a custom model

Training and prediction use a [Model](models.md#compose-live-modules)
assembled from `Module` instances. The model reads constructor
arguments from each module and saves the complete sequence's weights.
Modules that load upstream checkpoints set `pretrained=False` in their
reconstruction recipes so loading uses the saved weights.

Wrap an importable [third-party network](models.md#use-a-third-party-model)
with `Module.wrap`. Check that each pixel input matches a raster
produced by the preprocessor.

```python
from geosave.ml.torch import Model
from geosave.ml.torch.models.modules import SmallCNN

model = Model({"encoder": SmallCNN(in_channels=4)})
assert model.in_keys == ["image"]
assert not model.context
```

Prithvi-TL declares readers for `centroid`, `year` and `day_of_year`.
The model exposes them through `model.context`.
The pipeline derives these tensors from each chip at prediction time.
Verify that the prepared raster names and context keys together match
`model.in_keys` before saving the release.

Use public paths such as `geosave.ml.Stack` and
`geosave.ml.torch.SegmentationPipeline` in configurations. Make custom
classes importable wherever the release loads. The release stores their
configuration and the model's weights, so distribute your Python code
alongside it.
