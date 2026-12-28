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

### Configure regional prediction

A segmentation pipeline created from training accepts local rasters immediately.
To fetch Sentinel-2 imagery for a region, add the product before saving.
Match its bands to the training recipe.

```python title="After fitting the four-band supervised segmentation example"
import geosave as gs

pipeline = data.create_pipeline(module.model)
product = gs.products.Sentinel2L2A(bands=["B02", "B03", "B04", "B08"])
pipeline.products = {"image": product}

pipeline.save_pretrained("landcover-regional")
```

For [cloud masking](preprocessing.md#identify-cloudy-observations), also request
SCL and add the mask to the pipeline. The pipeline inherits the DataModule's
temporal settings and groups supplied and regional
observations the same way.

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
hold the constructor settings, including the model, products and preprocessing steps.
A standalone network stores `class_path` and `init_args`. For a composition, preserve the execution
order in `init_args.model.modules`. The model's `selected_out_keys`
specify the outputs it returns.

Importing `geosave.ml.pipeline.config` registers the `RasterProduct` protocol
with jsonargparse for the process. LightningCLI and releases use the same
`class_path` and `init_args` format. GeoSave validates the concrete constructor
so products can accept optional arguments in addition to `load(region)`.

For an older built-in release with an `ingestor` entry, work on a copy of
`config.json`. Move `init_args.ingestor.init_args.products` to `init_args.products`
and remove `init_args.ingestor`. If the old entry was null, simply remove it.
Keep the trained weights and preprocessing recipe unchanged.

### Rebuild a workflow from configuration

Use `to_config()` to inspect or copy a workflow without its trained weights.
Declare constructor parameters explicitly for automatic reconstruction.
For each named parameter, GeoSave saves the current attribute with the same
name. For example, assigning `pipeline.preprocessing` replaces the recipe in
the next release. If the attribute is absent, GeoSave uses the original
argument or its default. Inspect `pipeline.init_args` before saving.

```python title="With a segmentation pipeline from the training guide"
import json
from geosave.ml.torch import SegmentationPipeline

config = json.loads(json.dumps(pipeline.to_config()))
config["init_args"]["chip_overlap"] = 0.25

rebuilt = SegmentationPipeline.from_config(config)
assert rebuilt.chip_overlap == 0.25
```

Use `SegmentationPipeline.from_config` for a fresh model or
`SegmentationPipeline.from_pretrained` to restore trained weights.
When the task is unknown, `AutoPipeline` reads `class_path` to select the
pipeline class for either operation.
Only load trusted configurations and releases. Their class paths identify
Python code that runs during reconstruction.

## Migrate a dense prediction release

Keep the original release and a held-out prediction for comparison.
If the constructor fields sit beside `class_path`, move them under
`init_args` in a copy of `config.json` before loading. Keep `class_path`
at the top level.

For older releases with missing classes or a separate `predictor`, rebuild
the task pipeline with its current constructor and importable components.
Check model keys, prepared raster names, chip settings and the legend.

For older training configs, move `data.init_args.preprocessor.steps` to
`data.init_args.preprocessing`. In saved pipeline JSON, move
`init_args.preprocessor.init_args.steps` to `init_args.preprocessing`.
Remove the old `preprocessor` object. Model input names now select the
rasters, so omit output lists and mappings that keep the same names.
For a key change, append `Rename(mapping={"s2": "image"})` to the steps.
In older configs using `Alias`, change the class to `geosave.ml.Rename`
and move `names` to `mapping`. The old keys disappear from the result.
Place the rename after the last step that reads the old keys.

For a release using `SCLCloudMask` on a Dataset, insert
[`SelectBand`](preprocessing.md#identify-cloudy-observations) before the mask.
Choose the Dataset key that contains the classification band as `source`
and use the old `scl` value as `band`. Remove any `scl_source` or `fallback`
setting. Use the selector's `output` as the mask's `source`. Keep the mask's
`output` and `cloud_classes` unchanged.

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
from geosave.ml.torch import SegmentationPipeline

pipeline = SegmentationPipeline.from_pretrained("landcover-s2")
print(pipeline)
print(pipeline.to_config()["init_args"]["preprocessing"])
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
assert class_ids.gs.class_map == {0: "background", 1: "target"}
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

reloaded = SegmentationPipeline.from_pretrained(repo, revision=commit.oid)
```

### Check a deployed release

Record the release revision with each prediction. To check a worker, give
it the same dated raster you used for a direct call to that revision.
For land cover, compare class IDs, grid, observation dates, nodata and the
class legend. Run this check without the training workspace, table or
checkpoint to catch dependencies on local training files.

## Save and load a model

Access the trained network through `pipeline.model`. To share a
`Module` for fine-tuning, save it in its own directory.

```python title="With the local landcover-s2 pipeline"
from geosave.ml.torch import Module, SegmentationPipeline

pipeline = SegmentationPipeline.from_pretrained("landcover-s2")
pipeline.model.save_pretrained("landcover-network")

model = Module.from_pretrained("landcover-network")
model.eval()
```

A model saved on its own with `model.save_pretrained(...)` contains its
architecture and weights. Keep the pipeline configuration to recover the
source bands, preprocessing steps, temporal grouping and output legend.

## Save custom stages

`BasePipeline` saves the workflow recipe. For a pipeline with one trained
GeoSave model, inherit from `geosave.ml.torch.TorchPipeline` and expose
the network as `self.model`. GeoSave rebuilds the model from its ordered
module configuration and uses jsonargparse to decode the other typed
constructor arguments. The release stores the weights in `model.safetensors`.

[Notebook 04](../examples/04_pipeline.md#save-and-reload) wraps a segmentation
pipeline and uses its model as the forest pipeline's model. Its
`_from_init_args` method rebuilds the inner pipeline from the nested recipe.
Both pipelines share one set of weights.

For multiple trained models or other files, implement the Hub hooks
`_save_pretrained` and `_from_pretrained` on the custom pipeline.
To migrate a numbered component release, load it with the version that
created it and save the trained components before rebuilding the workflow.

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

Training and prediction accept a standalone `Module` or a composed
[module](models.md#compose-live-modules). Both save a reconstruction
recipe and their learned weights.
Modules that load upstream checkpoints set `pretrained=False` in their
reconstruction recipes so loading uses the saved weights.

Wrap an importable [third-party network](models.md#use-a-third-party-model)
with `Module(network, in_keys=..., out_keys=..., init_args=...)`. Check that each pixel input matches a raster
produced by the preprocessing steps.

```python
from geosave.ml.torch import Module
from geosave.ml.torch.models.modules import SmallCNN

encoder = SmallCNN(in_channels=4)
encoder.save_pretrained("encoder")

model = Module.from_pretrained("encoder", local_files_only=True)
assert model.in_keys == ["image"]
assert model.required_in_keys == ["image"]
```

Verify that preprocessing supplies every name in `model.required_in_keys`.
For PrithviTL this is just `image`. The encoder derives coordinates from
each GeoTensor chip. Its optional coordinate arguments also appear in
`model.in_keys` for callers using ordinary tensors.

Use public paths such as `geosave.ml.MaskAndScale` and
`geosave.ml.torch.SegmentationPipeline` in configurations. Make custom
classes importable wherever the release loads. The release stores their
configuration and the model's weights, so distribute your Python code
alongside it.
