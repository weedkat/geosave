# Preprocess model inputs

Start with the rasters a training row or a prediction supplies. Finish with
arrays named for the model's arguments, plus any masks the predictor needs.
The same [Preprocessor](../reference/ml.md#geosave.ml.Preprocessor) runs
in training and in the released pipeline.

```text
Files ──────────┐
                ├─► PipelineData.rasters ─► Preprocessor ─► sampling ─► model
Products ───────┘         raw inputs         ordered steps    and chips
```

The [ingestor](pipeline.md#ingestion-options) fetches missing rasters by
name. The pipeline can [stage newly fetched observations](pipeline.md#control-memory-use)
before preprocessing. Both supplied and fetched rasters go through the same
steps. In supervised segmentation the dataset opens the target separately.
The steps below operate on the inputs.

## Run a recipe without a model

Run the examples in order with [training-image.tif](../assets/training-image.tif)
and the [ML dependencies](../get-started/install.md#extras). The file has four
stored integer bands. Build one model argument called `image`.

```python
import geosave as gs
import xarray as xr
from geosave.ml import (
    AlignGrid, ClassMask, FillMissing, MaskAndScale, PipelineData,
    Preprocessor, SelectBands, Stack,
)

raw = gs.open_raster("training-image.tif")
data = PipelineData(rasters={"optical": raw})
bands = ["red", "green", "blue", "nir"]

steps = [
    SelectBands(targets=["optical"], bands=bands),
    MaskAndScale(targets=["optical"]),
    FillMissing(targets=["optical"], value=0.0),
    Stack(inputs=["optical"], output="image", dtype="float32"),
]

prepared = Preprocessor(steps)(data)
image = prepared.rasters["image"]
assert set(prepared.rasters) == {"optical", "image"}
assert isinstance(prepared.rasters["optical"], xr.Dataset)
assert image.band.values.tolist() == bands
assert image.shape == (4, 256, 256)
assert image.dtype == "float32"
assert data.rasters["optical"].red.dtype == "uint16"
```

`optical` is a **raster key**. `red` is a **variable** in its Dataset.
`image` is the **model input**. The original `data` still holds the stored
measurements. In a [training config](train.md#the-config), put the same
ordered list under `data.init_args.preprocessing_steps`. The DataModule
builds the preprocessor and includes it in the release.

## Which keys change?

Each step receives the complete mapping of raster names to xarray objects.
Its return value becomes the next step's input. Unrelated keys pass through.

| Parameters | Effect | Example |
| --- | --- | --- |
| `targets` | Replace each selected raster under its existing key. | `MaskAndScale(targets=["optical"])` updates `optical`. |
| `targets`, `output` | Read one target and add a result under a new key. | `SelectBands(targets=["optical"], bands=["red"], output="visible")` keeps `optical` and adds `visible`. |
| `reference`, `targets` | Read a grid and update the targets. | `AlignGrid(reference="s2", targets=["s1"])` uses the grid of `s2` for `s1`. |
| `source`, `output` | Keep the source and add a new boolean array. An occupied output key raises an error. | `SCLCloudMask(source="s2", output="clouds")` adds `clouds`. |
| `targets`, `mask_sources` | Reduce the dated targets and the associated mask keys. | `Composite("MS", "median", targets=["s2"], mask_sources={"clouds": "s2"})` updates both keys. |
| `inputs`, `output` | Combine inputs in order. Only the required output key changes. | `Stack(inputs=["s2", "s1"], output="image")` keeps both inputs and adds `image`. |

### Keep the original or replace it

For `SelectBands`, `MaskAndScale`, `Normalize` and `FillMissing`, `targets`
selects the rasters to read. Omit `output` to update those keys in the
returned mapping. Give `output` a new name to keep one original alongside
its result. The name identifies a raster in `PipelineData.rasters`. Band
names inside the raster stay the same.

Here the first selection saves the near-infrared band for later use.
The second selection replaces `optical` with its RGB bands. Both selections
read the original four-band Dataset.

```python
split = Preprocessor([
    SelectBands(targets=["optical"], bands=["nir"], output="infrared"),
    SelectBands(targets=["optical"], bands=["red", "green", "blue"]),
])

selected = split(data).rasters
assert list(selected["infrared"].data_vars) == ["nir"]
assert list(selected["optical"].data_vars) == ["red", "green", "blue"]
assert list(data.rasters["optical"].data_vars) == bands
```

A named output requires exactly one target and an unused key. To keep
several originals, give each its own step and output key. To update both
results above together, use `MaskAndScale(targets=["optical", "infrared"])`.
An extra raster can supply a later step, a model argument or a predictor
mask. The model receives only its declared pixel inputs.

### Reuse inputs across stacks

`Stack` combines all the bands in `inputs` into one DataArray. Always name
its `output`. Use a new key to keep every input, or name one of the inputs
to replace just that entry. An existing key outside `inputs` is protected.

Here a model needs a four-channel image and a separate RGB array. The first
stack keeps both Datasets. The second reads the RGB bands again and replaces
only `optical`.

```python
as_inputs = Preprocessor([
    MaskAndScale(targets=["optical", "infrared"]),
    Stack(inputs=["optical", "infrared"], output="image", dtype="float32"),
    Stack(inputs=["optical"], output="optical", dtype="float32"),
])

inputs = as_inputs(PipelineData(rasters=selected)).rasters
assert inputs["image"].band.values.tolist() == bands
assert inputs["optical"].band.values.tolist() == ["red", "green", "blue"]
assert list(inputs["infrared"].data_vars) == ["nir"]
```

The retained entries refer to the rasters as they were at the start of
that step. In this example `infrared` holds decoded measurements. Keeping
the entry does not copy its pixels.

### Inspect intermediate rasters

To inspect a recipe, run each step on the previous mapping. Reading shapes
and dtypes leaves lazy pixel data unevaluated.

```python
rasters = data.rasters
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

### Mixed dtypes and resampling

Make a small example with RGB at 10 m and near-infrared reflectance at
20 m. Mark the first row of the coarser image as missing to simulate a
quality band delivered alongside a measurement.

```python
scene = raw.gs.mask_and_scale().astype("float32")
rgb = scene[["red", "green", "blue"]]
grid = rgb.gs.geobox.zoom_out(2)
nir = scene.nir.gs.reproject(grid, resampling="average")
nir = nir.where(nir.y != nir.y[0])

quality = nir.isnull().astype("uint8").gs.write_flags({0: "observed", 1: "missing"})
coarse = xr.Dataset({"nir": nir, "quality": quality})
pair = PipelineData(rasters={"rgb": rgb, "coarse": coarse})
assert rgb.gs.geobox != coarse.gs.geobox
```

A Dataset can hold a different dtype for each variable. `AlignGrid`
passes one resampling method to all variables in each selected Dataset.
Here nearest-neighbor sampling preserves both dtypes and the class IDs.

```python
nearest = AlignGrid(reference="rgb", targets=["coarse"])
aligned = nearest(pair.rasters)["coarse"]
assert aligned.gs.geobox == rgb.gs.geobox
assert aligned.nir.dtype == "float32"
assert aligned.quality.dtype == "uint8"
```

Choose the method by **what the values mean**. An integer band might hold
packed reflectance or class IDs. GeoSave uses the [class legend](../concepts/metadata.md)
to reject bilinear interpolation of declared class IDs. For an unlabelled
class band, supply a legend with `.gs.write_flags()` or explicitly select
nearest. A dtype alone cannot identify a classification.

To interpolate reflectance and preserve the quality decision, derive the
mask on its original grid first. Drop the class band before aligning the
continuous measurements. A standalone boolean DataArray always uses nearest,
including when listed alongside a bilinear target. Pixels outside the mask's
footprint are unflagged.

```python
prepare_pair = Preprocessor([
    ClassMask(source="coarse", band="quality", values=[1], output="missing"),
    SelectBands(targets=["coarse"], bands=["nir"]),
    AlignGrid(reference="rgb", targets=["coarse", "missing"], resampling="bilinear"),
    Stack(inputs=["rgb", "coarse"], output="image", dtype="float32"),
])

result = prepare_pair(pair)
image = result.rasters["image"]
missing = result.rasters["missing"]
assert set(result.rasters) == {"rgb", "coarse", "image", "missing"}
assert image.gs.geobox == missing.gs.geobox == rgb.gs.geobox
assert image.band.values.tolist() == bands
assert missing.dtype == bool
assert missing.isel(y=0).all().compute().item()
```

If you need the original class IDs on the new grid, keep them under a
separate raster key and use a second `AlignGrid` with `resampling="nearest"`.
For integer rasters that need padding, declare an unused nodata code
[before reprojection](prepare-imagery.md#put-rasters-on-one-grid).

## Choose and order the steps

### Measurements and model channels

| Step | Input and effect | Where it belongs |
| --- | --- | --- |
| [SelectBands](../reference/ml.md#geosave.ml.SelectBands) | Select Dataset variables or labelled DataArray bands in the requested order. | Keep quality or feature bands until their last use. |
| [MaskAndScale](../reference/ml.md#geosave.ml.MaskAndScale) | Decode nodata, scale and offset per variable. Decoding may promote integers to floats. | Before calculations on physical values, compositing and stacking. |
| [Normalize](../reference/ml.md#geosave.ml.Normalize) | Standardize a Dataset using `(value - mean) / std`. Supply a mean and positive standard deviation for every variable. Optional `dtype` casts before arithmetic. | After selecting measurements and before stacking. Use the statistics from training. |
| [FillMissing](../reference/ml.md#geosave.ml.FillMissing) | Replace NaN in a Dataset or DataArray with `value` in the current units. | After compositing. Zero after normalization represents the training mean. Zero before normalization is a physical value. |
| [Stack](../reference/ml.md#geosave.ml.Stack) | Combine decoded inputs into one DataArray with a labelled `band` axis. | After checking grids, dimensions, time labels and bounds. Band names must be unique across inputs. |

One DataArray has one dtype. For mixed channel dtypes, explicitly set
`Stack(..., dtype="float32")` or another suitable dtype. Class IDs and
bit masks must fit exactly. A cast alone leaves stored digital numbers
unscaled. With no cast, the stack keeps a shared storage encoding only
when all channels agree. To save channels with distinct metadata, use
`image.gs.to_netcdf("inputs.nc", dim="band")`.

### Quality masks

Each mask step reads a Dataset and creates a boolean DataArray on the
observation grid. True means the condition was detected. The measurements
remain unchanged. Set the dense predictor's `invalid_mask` to the output
key to [withhold predictions](pipeline.md#leave-clouds-out-of-the-prediction)
where every sampled observation is flagged.

| Step | What to supply |
| --- | --- |
| [ClassMask](../reference/ml.md#geosave.ml.ClassMask) | A `source` Dataset containing the class `band` and the `values` to flag. For a separate quality file, use that file's key as `source`. |
| [SCLCloudMask](../reference/ml.md#geosave.ml.SCLCloudMask) | Sentinel-2 L2A scene classification. Codes 3, 8, 9 and 10 flag shadows, clouds and cirrus by default. If the source lacks SCL, `scl_source` can supply a separate Dataset with matching grid, dates and bounds. |
| [S2CloudlessMask](../reference/ml.md#geosave.ml.S2CloudlessMask) | Decoded Sentinel-2 L1C reflectance for the ten required bands listed in the API. The default probability threshold is 0.4. Run before dropping detector bands. |

### Temporal composites and sampling

[Composite](../reference/ml.md#geosave.ml.Composite) reduces dated measurements
by pixel. `first` and `last` take one complete observation per pixel across
the selected bands. Statistical reducers such as `median` work per band.
Use `first` or `last` for class IDs. Static targets pass through.

- One call with several targets builds a common calendar and keeps intervals
  shared by all dated targets. With interpolation, interior gaps can participate.
- Use two calls for two reducers. Each call establishes its own intervals.
  Before combining their results with `Stack`, check the time labels and bounds.
- `mask_sources` associates a mask with its measurement raster. Only masks in
  `exclude` remove observations. An associated mask can also flag an interval
  with no usable measurement, even after interpolation. Keep this distinction
  in mind when interpreting [a monthly cloud mask](pipeline.md#exclude-clouds-from-a-monthly-composite).

For a model with separate inputs, [temporal sampling](training-data.md#sample-time-series)
can select one observation per sensor in each interval while keeping their
acquisition dates. This lets a model receive two images captured on
different days without averaging either one.

## Write a custom step

The preprocessor passes `data.rasters` to the first step, runs the steps
in order and returns a new `PipelineData` with the final mapping. The
metadata and any existing prediction pass through. An empty list keeps
the input mapping.

### Update each target independently

Subclass [RasterStep](../reference/ml.md#geosave.ml.RasterStep) when the
operation needs only one raster at a time. The base class copies the mapping,
checks each named target against `accepted_types`, calls `apply` once per
target and stores its result under the target key or the optional `output`.
If you define a constructor, pass `targets` and `output` to `super().__init__`.
A Dataset reaches `apply` whole, even when its variables have different dtypes.

```python
from geosave.ml import RasterStep


class AddNDVI(RasterStep[xr.Dataset]):
    """Add an NDVI variable to each decoded Dataset."""

    accepted_types = (xr.Dataset,)

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        ndvi = gs.features.ndvi(raster, nir="nir", red="red")
        return raster.assign(ndvi=ndvi)


add_index = AddNDVI(targets=["optical"], output="features")
rasters = add_index({"optical": scene, "mask": missing})
assert "ndvi" in rasters["features"]
assert rasters["optical"] is scene
assert "ndvi" not in scene
assert rasters["mask"] is missing
```

### Require a separate output

Subclass [Step](../reference/ml.md#geosave.ml.Step) to read several rasters
or define how the keys change. Implement `__call__` and return the full
mapping. This example always creates a separate boolean mask so the model
image remains available for filling.

```python
from geosave.ml import Step
from geosave.typing import NamedRasters


class MissingPixels(Step):
    """Flag a pixel if any channel of the specified model image is missing."""

    def __init__(self, *, source: str, output: str) -> None:
        self.source = source
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output in rasters:
            raise ValueError(f"Raster {self.output!r} already exists")

        image = rasters[self.source]
        if not isinstance(image, xr.DataArray) or "band" not in image.dims:
            raise TypeError("MissingPixels needs a stacked image")

        mask = image.isnull().any("band").rename(self.output)
        return {**rasters, self.output: mask}


recipe = Preprocessor([
    MaskAndScale(targets=["optical"]),
    Stack(inputs=["optical"], output="image", dtype="float32"),
    MissingPixels(source="image", output="invalid"),
    FillMissing(targets=["image"], value=0.0),
])

ready = recipe(data)
assert set(ready.rasters) == {"optical", "image", "invalid"}
assert ready.rasters["invalid"].dims == ("y", "x")
```

Use native lazy operations and leave the caller's mapping and rasters intact.
For a [release](release.md), put custom classes in an importable module
available to the recipient. Use its class path in the training config
and keep constructor arguments as attributes with the same names.
