# Preprocess model inputs

Start with the rasters a training row or a prediction supplies. Finish with
arrays named for the model's arguments, plus any auxiliary rasters you want to inspect.
The same [ordered steps](../reference/ml.md#geosave.ml.preprocess_rasters) run
in training and in the released pipeline.

```text
Training      files → preprocessing → random paired crop
Evaluation    files → preprocessing → systematic input chips
Prediction    files or products → preprocessing → temporal groups → chips
```

For regional prediction the pipeline [loads its configured products](pipeline.md#ingestion-options). The pipeline can [stage raw observations](pipeline.md#control-memory-use)
before preprocessing. Both supplied and regional rasters go through the same
steps. In supervised segmentation the dataset opens the target separately.
The steps below operate on the inputs. Use keyword arguments for all
built-in step settings, including band names and temporal reducers.

## Run a recipe without a model

Run the examples in order with [training-image.tif](../assets/training-image.tif)
and the [ML dependencies](../get-started/install.md#extras). The file has four
stored integer bands. Build one model argument called `image`.

```python
import geosave as gs
import xarray as xr
from geosave.ml import (
    AlignGrid, ClassMask, FillMissing, MaskAndScale,
    Rename, SelectBands, preprocess_rasters,
)

raw = gs.open_raster("training-image.tif")
data = {"optical": raw}
bands = ["red", "green", "blue", "nir"]

steps = [
    SelectBands(targets=["optical"], bands=bands),
    MaskAndScale(targets=["optical"]),
    FillMissing(targets=["optical"], value=0.0),
    Rename(mapping={"optical": "image"}),
]

prepared = preprocess_rasters(data, steps)
image = prepared["image"]
assert list(prepared) == ["image"]
assert list(image.data_vars) == bands
assert dict(image.sizes) == {"y": 256, "x": 256}
assert data["optical"].red.dtype == "uint16"
```

`optical` is a **raster key**. `red` is a **variable** in its Dataset.
`image` is the **model input**. The original `data` still holds the stored
measurements. Pass the steps to the DataModule with `preprocessing=steps`.
In a [training config](train.md#the-config), put the ordered list under
`data.init_args.preprocessing`. The released pipeline reuses the same steps.

## Select or rename the final rasters

The model's input names determine which rasters enter training crops and
prediction chips. Each input reaches the model as a `GeoTensor` carrying
its pixels, grid and acquisition dates when available.
Keep a model input as a Dataset. Its variables become the channels, in
order and as float32, just before the model.
Segmentation also groups its prediction mask with the image across dates.
Inspect all the prepared rasters with `pipeline.preprocess(data)`.

Use [Rename](../reference/ml.md#geosave.ml.Rename) when a training column
or product key differs from the model argument. The raster keeps its bands,
coordinates, dtype and lazy data. The original mapping stays unchanged.

```python
rename = Rename(mapping={"optical": "image"})
prepared = rename(data)

assert list(prepared) == ["image"]
assert prepared["image"] is data["optical"]
```

For two separate model arguments, use
`Rename(mapping={"s2": "optical", "s1": "radar"})`. To combine both
sensors into one input, call `xr.merge([s2, s1], join="exact")` in a
[custom step](#write-a-custom-step). The rasters must share a grid and dates.

## Which keys change?

For a single `image`, omit `targets` on per-raster steps and `Composite`.
Mask steps also default to `source="image"`. `AlignGrid` needs explicit reference and target keys.

Each step receives the complete mapping of raster names to xarray objects.
Its return value becomes the next step's input. Unrelated keys pass through.

| Parameters | Effect | Example |
| --- | --- | --- |
| `targets` | Replace each selected raster under its existing key. | `MaskAndScale(targets=["optical"])` updates `optical`. |
| `targets`, `output` | Read one target and add a result under a new key. | `SelectBands(targets=["optical"], bands=["red"], output="visible")` keeps `optical` and adds `visible`. |
| `reference`, `targets` | Read a grid and update the targets. | `AlignGrid(reference="s2", targets=["s1"])` uses the grid of `s2` for `s1`. |
| `source`, `output` | Keep the source and add a new boolean array. An occupied output key raises an error. | `SCLCloudMask(source="classification", output="clouds")` adds `clouds`. |
| `targets`, `mask_sources` | Reduce the dated targets and the associated mask keys. | `Composite(freq="MS", method="median", targets=["s2"], mask_sources={"clouds": "s2"})` updates both keys. |
| `mapping` | Replace keys together, preserving raster order. | `Rename(mapping={"s2": "optical"})` replaces `s2` with `optical`. |

### Keep the original or replace it

For `SelectBands`, `MaskAndScale`, `Normalize` and `FillMissing`, `targets`
selects the rasters to read. Omit `output` to update those keys in the
returned mapping. Give `output` a new name to keep one original alongside
its result. The name identifies a raster in `NamedRasters`. Band
names inside the raster stay the same.

Here the first selection saves the near-infrared band for later use.
The second selection replaces `optical` with its RGB bands. Both selections
read the original four-band Dataset.

```python
split = [
    SelectBands(targets=["optical"], bands=["nir"], output="infrared"),
    SelectBands(targets=["optical"], bands=["red", "green", "blue"]),
]

selected = preprocess_rasters(data, split)
assert list(selected["infrared"].data_vars) == ["nir"]
assert list(selected["optical"].data_vars) == ["red", "green", "blue"]
assert list(data["optical"].data_vars) == bands
```

A named output requires exactly one target and an unused key. To keep
several originals, give each its own step and output key. To update both
results above together, use `MaskAndScale(targets=["optical", "infrared"])`.
An extra raster can supply a later step or a model argument.
Unused intermediate rasters stay out of temporal grouping.

### Inspect intermediate rasters

To inspect a recipe, run each step on the previous input. Reading shapes
and dtypes leaves lazy pixel data unevaluated.

```python
rasters = data

for step in steps:
    rasters = step(rasters)
    print(type(step).__name__, list(rasters))
    for name, raster in rasters.items():
        types = raster.dtypes if isinstance(raster, xr.Dataset) else raster.dtype
        print(name, dict(raster.sizes), types)
```

## When to use AlignGrid

Use [AlignGrid](../reference/ml.md#geosave.ml.AlignGrid) when two rasters
must describe the same pixels but have different grids. Either raster can
come from a product or a file. Check `a.gs.geobox == b.gs.geobox` for
georeferenced inputs. The [grid](../concepts/grids.md) includes CRS, pixel
spacing, origin, orientation and shape. A shared region only specifies
where to look. Two products can cover it at 10 m and 20 m.

The reference supplies the destination grid and spatial dimension names.
A target already on that grid skips reprojection. If the spatial dimension
names differ, the step renames them to match. Dates are unchanged.
Omit the step when grids and axis names already match.

## Choose and order the steps

### Measurements and model channels

| Step | Input and effect | Where it belongs |
| --- | --- | --- |
| [SelectBands](../reference/ml.md#geosave.ml.SelectBands) | Select Dataset variables or labelled DataArray bands in the requested order. | Keep quality or feature bands until their last use. |
| [MaskAndScale](../reference/ml.md#geosave.ml.MaskAndScale) | Decode nodata, scale and offset per variable. Decoding may promote integers to floats. | Before calculations on physical values and compositing. |
| [Normalize](../reference/ml.md#geosave.ml.Normalize) | Standardize a Dataset using `(value - mean) / std`. Pass `mean` and `std` as lists in `SelectBands` order, with one value per band and positive standard deviations. Optional `dtype` casts before arithmetic. | After selecting measurements. Use the statistics from training. |
| [FillMissing](../reference/ml.md#geosave.ml.FillMissing) | Replace NaN in a Dataset or DataArray with `value` in the current units. | After compositing. Zero after normalization represents the training mean. Zero before normalization is a physical value. |

Channels of any dtype reach the model as float32, which holds integers up to
16,777,216 exactly. The cast leaves stored digital numbers unscaled, so decode
them with `MaskAndScale`.

### Select one band as a DataArray

Use [SelectBand](../reference/ml.md#geosave.ml.SelectBand) when a later step
works on one layer. `SelectBands` keeps a Dataset even for a one-element list.

```python
from geosave.ml import SelectBand

select_red = SelectBand(source="optical", band="red", output="red_layer")
layers = select_red(data)
xr.testing.assert_identical(layers["red_layer"], data["optical"]["red"])
```

### Quality masks

Each mask step creates a boolean DataArray on the
observation grid. True means the condition was detected. The measurements
remain unchanged. Use `Composite` to [exclude flagged observations](preprocessing.md#exclude-clouds-from-a-monthly-composite)
before they reach the model.

| Step | What to supply |
| --- | --- |
| [ClassMask](../reference/ml.md#geosave.ml.ClassMask) | A `source` Dataset containing the class `band` and the `values` to flag. For a separate quality file, use that file's key as `source`. |
| [SCLCloudMask](../reference/ml.md#geosave.ml.SCLCloudMask) | A Sentinel-2 L2A classification DataArray. Codes 3, 8, 9 and 10 flag shadows, clouds and cirrus by default. |
| [S2CloudlessMask](../reference/ml.md#geosave.ml.S2CloudlessMask) | Decoded Sentinel-2 L1C reflectance for the ten required bands listed in the API. The default probability threshold is 0.4. Run before dropping detector bands. |

### Temporal composites and grouping

[Composite](../reference/ml.md#geosave.ml.Composite) reduces dated measurements
by pixel. `first` and `last` take one complete observation per pixel across
the selected bands. Statistical reducers such as `median` work per band.
Use `first` or `last` for class IDs. Static targets pass through.

- One call with several targets builds a common calendar and keeps intervals
  shared by all dated targets. With interpolation, interior gaps can participate.
- Use two calls for two reducers. Each call establishes its own intervals.
  Before merging their results, check the time labels and bounds.
- `mask_sources` associates a mask with its measurement raster. Only masks in
  `exclude` remove observations. An associated mask can also flag an interval
  with no usable measurement, even after interpolation. Keep this distinction
  in mind when interpreting [a monthly cloud mask](preprocessing.md#exclude-clouds-from-a-monthly-composite).

## Write a custom step

Subclass [RasterStep](../reference/ml.md#geosave.ml.RasterStep) and implement
`__call__`. Read the named rasters your operation needs and return a new
mapping that preserves unrelated rasters.

This example always creates a separate boolean mask so the model
image remains available for filling.

```python
from geosave.ml import RasterStep
from geosave.typing import NamedRasters


class MissingPixels(RasterStep):
    """Flag a pixel if any channel of the specified model image is missing."""

    def __init__(self, *, source: str, output: str) -> None:
        self.source = source
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output in rasters:
            raise ValueError(f"Raster {self.output!r} already exists")

        missing = rasters[self.source].isnull().to_dataarray("band")
        mask = missing.any("band").rename(self.output)
        return {**rasters, self.output: mask}


recipe = [
    MaskAndScale(targets=["optical"]),
    Rename(mapping={"optical": "image"}),
    MissingPixels(source="image", output="invalid"),
    FillMissing(targets=["image"], value=0.0),
]

ready = preprocess_rasters(data, recipe)
assert set(ready) == {"image", "invalid"}
assert ready["invalid"].dims == ("y", "x")
```

Use native lazy operations and leave the caller's mapping and rasters intact.
For a [release](release.md), put custom classes in an importable module
available to the recipient. Use its class path in the training config
and keep constructor arguments as attributes with the same names.

## Fill nodata from other dates

For a monthly image, use the first complete observation at each pixel.

```python
import geosave as gs
from geosave.ml import Composite, MaskAndScale, SelectBands

bands = ["B02", "B03", "B04", "B08"]
image = gs.products.Sentinel2L2A(bands=bands, filter="eo:cloud_cover <= 10")
products = {"image": image}

recipe = [
    SelectBands(bands=bands, targets=["image"]),
    MaskAndScale(targets=["image"]),
    Composite(freq="MS", method="first", targets=["image"]),
]
```

| Measurements at one pixel | `first` | `last` | `median` |
| --- | ---: | ---: | ---: |
| Missing, 0.3 | 0.3 | 0.3 | 0.3 |
| 0.2, 0.4 | 0.2 | 0.4 | 0.3 |
| Missing, missing | Missing | Missing | Missing |

For multiple bands, `first` and `last` choose one complete observation per
pixel for each input. Suppose the earlier date has red 0.2 and missing NIR,
and the later date has red 0.3 and NIR 0.6. Both selectors return the later
pair (0.3, 0.6). If neither date has both bands, both outputs stay missing.
The median still uses each band's available measurements independently.
Apply `FillMissing` after the composite so a placeholder cannot win over an
observed value.

## Identify cloudy observations

`eo:cloud_cover` measures cloud cover across the whole tile. A small area of
interest can still be cloudy. Cloudy pixels often have valid reflectance, so
nodata handling alone will keep them.

For the four-band segmentation example, add the mask after training.
Request SCL with the regional product. This recipe always reads SCL from
`image`. For local imagery stored in two files, merge matching observations
before calling the pipeline.

```python title="After training the four-band segmentation model"
import geosave as gs
from geosave.ml import SCLCloudMask, SelectBand

pipeline = data.create_pipeline(module.model)
product = gs.products.Sentinel2L2A(
    bands=["B02", "B03", "B04", "B08", "SCL"], groupby="id"
)
pipeline.products = {"image": product}

pipeline.preprocessing = [
    SelectBand(source="image", band="SCL", output="classification"),
    SCLCloudMask(source="classification", output="clouds"),
    *data.preprocessing,
]
pipeline.mask = "clouds"
pipeline.save_pretrained("landcover-s2")
```

```python title="With the saved release and local files"
import geosave as gs
import xarray as xr
from geosave.ml.torch import SegmentationPipeline

pipeline = SegmentationPipeline.from_pretrained("landcover-s2")
image = gs.open_raster("optical.tif")
scl = gs.open_raster("scl.tif")
scene = xr.merge([image, scl], join="exact", compat="identical")

output = pipeline(rasters=scene)
```

`SelectBand` reads `image["SCL"]` into the `classification` DataArray.
A recipe for separate inputs can instead specify `source="scl"` and receive
`rasters={"image": image, "scl": scl}`. Each recipe reads exactly one source.
`SCLCloudMask` reads the classification layer and adds
`clouds`, a boolean DataArray. True marks clouds, shadows or thin cirrus.
The training steps select the four reflectance bands and leave the mask
under its own key. Use different output keys for flags from different
sensors. You can also supply a boolean DataArray directly and omit the mask creation step.

Only `image` enters the model. With `pipeline.mask = "clouds"`, the released pipeline
[withholds predictions](../reference/ml.md#mask-predictions) wherever
`clouds` is true, even after filling missing values. Omit the mask assignment to keep
the scores and inspect the flags with `pipeline.preprocess({"image": scene})["clouds"]`.

### Exclude clouds from a monthly composite

Requesting a mask alone leaves cloudy observations in the monthly median.
To compute the median from clear measurements, insert this step after
`MaskAndScale`. Keep any `FillMissing` step after the
composite so replacements cannot count as observations.

```python title="Step to add to pipeline.preprocessing"
from geosave.ml import Composite

monthly = Composite(
    freq="MS", method="median", targets=["image"],
    mask_sources={"clouds": "image"}, exclude=["clouds"],
)
```

The mapping associates each mask with its measurement raster. Only that
raster loses flagged observations. Omit `exclude` to aggregate masks
alongside the original measurements.

To exclude snow too, add
`ClassMask(source="image", band="SCL", values=[11], output="snow")`
before selecting reflectance bands. Add `snow: image` to `mask_sources`
and set `exclude: [clouds, snow]`.

For example, a clear value of 0.2 and a cloudy value of 0.8 give a median
of 0.5 by default and 0.2 with `exclude: [clouds]`. A month without a usable
clear measurement has `clouds=True`. Adding `interpolation: linear` can fill
an interior gap in the image. The mask stays True so you can identify filled pixels.

For `first` and `last`, the output mask comes from the selected date. If that
date is cloudy, `clouds` is True even when another date was clear. SCL code 0 means
unknown quality. To skip those observations, also flag code 0 with a
`ClassMask` and exclude that flag. If no observation qualifies, the
output mask stays True, including after interpolation.
With exclusions, a sum also needs at least one measurement to produce a value.
