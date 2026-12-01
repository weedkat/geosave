# Reference

Generated from the code. Each page is one public namespace.

| Namespace | Import | Holds |
| --- | --- | --- |
| [geosave](geosave.md) | `import geosave as gs` | open, place, search, sample, explore |
| [Accessors](accessors.md) | `.gs`, `.stac` | methods on rasters, vectors and catalogs |
| [gs.io](io.md) | `gs.io` | readers and writers per format |
| [gs.stac](stac.md) | `gs.stac` | STAC search, loading, publishing, catalogs |
| [gs.features](features.md) | `gs.features` | spectral indices and masks |
| [gs.attrs](attrs.md) | `gs.attrs` | attr groups |
| [geosave.errors](errors.md) | `from geosave.errors import ...` | exceptions and warnings |
| [geosave.typing](typing.md) | `from geosave.typing import ...` | types for hints |
| [geosave.ml](ml.md) | `from geosave.ml import ...` | Pipeline and its stages |
| [geosave.ml.torch](ml-torch.md) | `from geosave.ml.torch import ...` | ModelChain, registry, predictors, metrics, optimizers, augmentation, callbacks |
| [Modules](modules.md) | `from geosave.ml.torch.model.modules import ...` | encoders, decoders, heads |
| [Training tasks](tasks.md) | `geosave.ml.torch.tasks.<task>.<method>` | LightningModule, DataModule and datasets per method |
| [CLI](cli.md) | `geosave create` | workspace creation |
