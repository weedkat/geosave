# Model components

```python title="Inspect registered components without building a model"
from geosave.ml.torch import models

print(models.list_modules(family="encoder"))
print(models.ENCODER.keys_for("resnet18"))
```

## Registries

A [`Registry`](ml-torch.md#geosave.ml.torch.Registry) maps names to classes.
Use `register` to [add a class](../guides/models.md#register-a-model-or-module),
`keys_for` to inspect tensor keys and `config` to build a module recipe.

| Registry in `geosave.ml.torch.models` | Selects |
| --- | --- |
| `ENCODER` | Feature extractor |
| `DECODER` | Feature decoder |
| `HEAD` | Output layer |
| `SEGMENTATION` | Complete segmentation network |
| `REGRESSION` | Complete regression network |
| `CLASSIFICATION` | Complete classification network |
| `DETECTION` | Detector |

The models namespace also exposes these [PyTorch interfaces](ml-torch.md).

| Purpose | Public names |
| --- | --- |
| Compose | [Model](ml-torch.md#geosave.ml.torch.Model) · [Module](ml-torch.md#geosave.ml.torch.Module) · [ModelBuilder](ml-torch.md#geosave.ml.torch.ModelBuilder) · [Published](ml-torch.md#geosave.ml.torch.Published) |
| Discover | [list_models](ml-torch.md#geosave.ml.torch.list_models) · [list_modules](ml-torch.md#geosave.ml.torch.list_modules) · [list_encoder_weights](ml-torch.md#geosave.ml.torch.list_encoder_weights) |
| Inspect | [describe_module](ml-torch.md#geosave.ml.torch.describe_module) · [ModuleInfo](ml-torch.md#geosave.ml.torch.ModuleInfo) |

## Encoder inputs

| Encoder | Weights | Reads |
| --- | --- | --- |
| `resnet18` | ImageNet-1k (`resnet18.a1_in1k`) | Image |
| `prithvi`, `prithvi_tl` | IBM–NASA Prithvi EO 1.0 and 2.0 (HLS bands, one or more frames) | Image. `_tl` adds location and date. |
| `clay`, `clay_tl` | Clay (bands with known wavelengths and resolution) | Image. `_tl` adds location and time. |
| `dinov3`, `dinov3_embedding` | Meta DINOv3 (RGB, extended to more bands) | Image |

## Constructor settings

The task factories default to three input bands, 224-pixel chips and
`pretrained=False`. A complete regression network supplies its own default
band count. Each encoder chooses its own default checkpoint variant.

For a composed model, the factory sends the input and checkpoint settings
to the encoder. The decoder receives `decoder_args` and the feature dimensions
published by the encoder. The head receives the output count.
Use `encoder_args`, `decoder_args` and `head_args` to override individual
constructor arguments. These dictionaries take precedence over factory
defaults and top-level settings. For example, the segmentation factory
sets `out_channels` from `num_classes` and passes `head_args` to the same head.

When you select a complete network with `architecture`, the factory builds
only that network. Use `architecture_args` to override its settings.
Detection defaults to the complete `faster_rcnn` architecture.

| Constructor parameter | Source | Meaning |
| --- | --- | --- |
| `in_channels` | `in_channels` | Number of raster bands |
| `weights` | `encoder_weights` for a composed model | Encoder variant or checkpoint identifier |
| `pretrained` | `pretrained` | Load upstream weights when requested |
| `input_size` | `input_size` | Chip side or height and width in pixels |
| `num_classes` | `num_classes` | Number of classes for a classifier, detector or complete segmentation network |
| `out_channels` | `num_classes` for segmentation or `out_channels` for regression | Number of dense output maps |

Granite requires six input bands and one output channel. Faster R-CNN
requires three RGB bands. Both wrappers check these counts at construction.

The builder passes only the keywords declared by each constructor.
For example, `SmallCNN` has no checkpoint options and Prithvi takes its
channel count from the band list in `encoder_args`. Extra keys in
argument dictionaries are ignored, including misspellings. A missing required
argument still raises a constructor error.

When using `Model.from_config`, put constructor arguments in the
corresponding module's `init_args`. For each omitted argument, the builder uses
the last module that published a value under that name.

## Reusable modules

::: geosave.ml.torch.models.modules
    options:
      show_root_heading: false
      show_submodules: false

## Complete architectures

::: geosave.ml.torch.models.architectures
    options:
      show_root_heading: false
      show_submodules: false
