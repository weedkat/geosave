# GeoSave release notes

## 0.4.0

GeoSave now separates data preparation, model composition, training and
prediction. The same released pipeline can acquire imagery for a region
or predict from rasters you supply.

```python
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_pretrained("my-pipeline")
output = pipeline(region=region)
```

### What changed

- Work directly with xarray and GeoPandas objects through `.gs` and `.stac`.
  Inspect imagery, compare dates and explore measurements on interactive maps.
- Compose PyTorch models from encoders, decoders and heads. Use Lightning
  for supervised segmentation, FixMatch or supervised regression, or supply
  your own training method.
- Save the trained model and prediction settings together. Segmentation
  releases can mask invalid pixels and calibrate per-class confidence cutoffs.
- Browse [notebooks 00–05](https://weedkat.github.io/geosave/examples/)
  with saved results, Explorer views and TensorBoard screenshots.

### Upgrading an existing workspace

This alpha changes public imports, training configuration and pipeline
construction. Keep your original environment and artifacts while migrating.

1. Create a fresh workspace with `geosave create landcover` and compare your YAML
   against the [current task configurations](https://weedkat.github.io/geosave/reference/tasks/).
2. Use a compatible Lightning checkpoint to resume training. For inference,
   [save a pipeline](https://weedkat.github.io/geosave/guides/release/)
   with `AutoPipeline.from_training(module, data)` and `save_pretrained()`.
3. Call the pipeline with `region=region` or `rasters=rasters`. Check a
   known scene before replacing an earlier release.
