# GeoSave cleanup handoff

Updated 2026-12-28 from the code. Delete this file when the cleanup is finished.

**Goal:** a small, consistent library that is easy to maintain, built on a foundation that does not bend to its callers.

**Now:** steps 1 and 2 of the [review order](#2-review-order) are done. In step 3, time, grid, metadata, `mask_and_scale`,
`reproject` and `crop` are done. Next is `composite`: agree its [use cases](#next-the-composite-review) with the user before
changing code.

**What to trust:** the examples show the intended use. The code shows what happens today. Docs, `GLOSSARY.md`,
`CLAUDE.md` and tests may describe the old design. `CLAUDE.md` says "start from a real caller". For core modules the user
decided the opposite: design the core cleanly, then adapt the callers.

## 1. The bigger picture

The refactor after v0.4.0 was left half finished. Earlier sessions got stuck because they patched one symptom after
another and shaped core functions around whoever called them.

**Everything in GeoSave is values plus four facts about them.** The core is sound when each fact has one owner and one
meaning, and every layer passes it along unchanged.

| Fact | Owner | State |
| --- | --- | --- |
| Where | ODC: `GeoBox` for a pixel grid, `Geometry` for a shape | done, except the Zarr writers in step 7 |
| When | `Timespan` | done |
| What: bands, units, classes | xarray names and `attrs` | done |
| How stored: scale, nodata | CF packing in `attrs`, then `encoding` once decoded | done on the accessors, `io/` in step 7 |

`GeoRegion` is where plus when. A raster adds a pixel grid and values. A table row adds properties. A `GeoTensor` is a
raster that PyTorch can batch.

**How to judge a part.** Ask whether it belongs to the concept, not whether something calls it. "Unused" and "only one
caller" are not reasons (user, 2026-12-28). `GeoRegion.format` stayed because a place and a time can answer it. Its
`geobox` argument went because a region has no pixels.

When a bug appears, look for the fact without an owner before fixing the bug. "June ends on two different dates" was not a
wrong end date. Nobody owned time.

## 2. Review order

A module comes up after everything it imports is settled. Within a step, take the code with the fewest GeoSave imports
first.

| # | Settle | Mechanism to pin down | Needs | Status |
| --- | --- | --- | --- | --- |
| 1 | `utils/`, `errors.py`, `io/storage.py`, `typing.py`, `conventions.py` | names, periods, paths and overwriting | | done, [leftovers](#leftovers-to-decide) |
| 2 | `region/` | geometry, CRS, timespan, place names | 1 | done |
| 3 | `raster/xarray/` accessors | see the groups below | 1, 2 | **in progress** |
| 4 | `raster/torch/geotensor.py`, then `crop.py` | what is pixel data and what is metadata | 3 | |
| 5 | chips and merge, xarray first, then torch | chip layout, padding, overlap, exact reassembly | 3, 4 | |
| 6 | `vector/` | row time, rules, `.gs`, rasterize and zonal stats | 1 to 3 | |
| 7 | `io/` | CF, Zarr and NetCDF, GeoTIFF, vector formats, openers | 3, 6 | |
| 8 | `stac/` and `.stac` | extensions, load, Item and catalog, search, assets | 2, 3, 6, 7 | |
| 9 | `raster/products/` | `load(region)`, `StacProduct`, S2, S1, HLS | 8 | |
| 10 | `raster/xarray/features/`, `utils/statistics.py`, `viz/` | the core does not depend on their design | 3, 6 | |
| 11 | `ml/` | raster steps and `Module`, pipelines, datasets and tasks | all | |

Step 3 is too large for one review. Take the members of `dataarray.py` and `dataset.py` together, in these groups:

1. **Time and grid.** Done: `timespan`, `geobox`, `crs`, `spatial_dims`, `spatial_vars`, `region` and `wrap_raster`.
2. **Metadata.** Done: `units`, `nodata`, `class_map`, `color_map`, `rgb` and the other properties.
3. **Operations.** Done: `mask_and_scale`, `reproject`, `crop`. Left: `composite`, `remap`, `vectorize`, then
   `transforms/temporal_windows.py`.
4. **Output.** `to_tensor`, `to_cog`, `to_zarr`, `to_netcdf`, `plot`, `explore`. Only the methods. The writers are step 7.
5. **`datatree.py`**, with the open questions in [section 6](#6-layout).

A module is settled when its contract can be stated without naming a caller, a small synthetic script proves it, and it
imports nothing from a later step, except lazy imports such as `gs.explore`. After that, only a failing case reopens it.

### Next: the `composite` review

`composite` turns many dates into one raster per period. The user asked to settle what it is for before changing it
(2026-12-28). Start with the use cases, show caller code for each, and only then look at the code.

**Uses found in the repository**

| Use | Where | Call |
| --- | --- | --- |
| A clean monthly image from cloudy dates | `examples/02_sources.ipynb` | `reflectance.gs.composite("MS", "median")` |
| Radar and optical on the same months, joined in one Dataset | the same notebook | two calls with the same period, then `assign` |
| Model input from several sources, without clouds | `ml.Composite`, `docs/guides/preprocessing.md` | shared periods, masks to exclude, `first` |
| A coarser time step in the Explorer | `viz/explore/layers/group.py` | `first` or `last`, `closed="left"` |
| The greenest NDVI per month | docstring only | `ndvi.gs.composite("MS", "max")` |

**Questions for the user**

1. Which of these matter, and is one missing?
2. What should happen to a class band such as `SCL` in the same scene? Today the call raises, so a scene has to be split
   first. Options: raise, leave it out, or a method per band as in `reproject`. No method is a safe default: a median mixes
   dates, so the class of one date does not describe it.
3. Is a mask ever composited, for example to get the share of cloudy dates? If not, the mask problem below needs no feature.
4. Should excluding clouds belong to `composite`, or stay `scene.where(clear)` before it? `ml.Composite` does it itself.
5. Do `interpolation`, `min_count`, `closed`, `label`, `origin` and `offset` each serve a use? Which are needed on the
   accessor, and which only in `ml.Composite`?

**Facts measured on 2026-12-28**

- The values equal plain xarray `resample` for `MS`, `ME`, `W`, `10D` and `QS` with mean, median, max, std and last. The build
  and compute time is about the same.
- `first` on a Dataset took 1.1 s against 0.4 s, because every band of a pixel comes from the same date.
- What GeoSave adds to `resample`: that common date, `start_datetime` and `end_datetime`, `cell_methods`, the checks for packed
  values and class IDs, and interpolation over all Dask chunks.
- A month without data becomes NaN. Unsorted dates raise in xarray. `min_count` with anything but `sum` raises in NumPy.

**Known defect, left for this review.** `scl == 6` is a mask of True and False, but xarray copies the legend and nodata code
of `scl` onto it. Its monthly mean is a share such as 0.33, and that result still carries the class names of `scl`, so a plot
would treat it as classes. Since the class check changed on 2026-12-28, this no longer raises. If the labels declare a nodata
code, compositing the mask raises "The values are packed", which is misleading.

### Notes for later steps

- **3, grid.** The `xproj` package stores the CRS as an xarray index. In a test, xarray then refused to add rasters from
  two UTM zones, which nothing stops today, and ODC still read the grid. It is a new dependency, and every function that
  creates a raster would have to set the index.
- **4, `GeoTensor`.** `image * 0.5` also halves the pixel size. Decide what is pixel data before chips and models build on it.
- **5, chipping.** `RasterChipper` breaks a large raster into pieces sized by its Dask chunks. `TensorChipper` slides the
  model's window inside each piece. `predict_rasters` in `ml/torch/pipelines/base.py` works out part of the layout itself
  with `chip_offsets` and `resolve_overlap`. Check whether `RasterChipper` still needs `_group_by_chunk` and
  `_crop_to_grid`.
- **6, vector.** `gs.validate(*rules)` and `vector/rules/` are a checking system that users can call. It needs its own
  discussion.
- **7, dimension names.** `create_zarr` still forces `y, x` with `always_yx=True` and raises `KeyError` for a raster with
  `latitude, longitude`. `write_zarr_region` indexes `y` and `x` too. Take the names from `gs.spatial_dims` in both, then
  drop `always_yx` from the test helpers in `tests/geodata/conftest.py` and `tests/geodata/raster/scene.py`.
- **7, decoding on open.** `open_raster(mask_and_scale=True)` lets xarray decode NetCDF and Zarr and calls `gs.mask_and_scale`
  for GeoTIFF. Consider one path.
- **8, `stac/`.** Move `DEFAULT_ITEM_ID_FORMAT` from `conventions.py` to `stac/item.py`.
- **9, long S2 series.** Loading Planetary Computer scenes with baselines 03.00 and 05.10 together raises, because a band holds
  one offset. The way around is to decode each period and join them on `time`. Decide whether the product should do that.
- **10, features** (907 lines): check for a library before keeping ten indices.
- **10, `class_percent`** equals `(100 * band.cf.flags.sum() / (band != nodata).sum()).to_pandas()`.
- **10, plots.** A plot with a location caption sends the raster's centre, rounded to about 1 km, to OpenStreetMap. Discuss
  whether that should be the default.
- **11, evaluation.** Two-level chipping is done for segmentation evaluation and for `predict` in both tasks. Regression
  evaluation is left.

### Leftovers to decide

Proposed or noticed in step 1, not agreed:

- `parse_instants` reads `06/07/2025` as 7 June but `13/07/2025` as 13 July in one column, and the integer `20250601` as
  1970. `format="ISO8601"` rejects the first two and reads the third. It is used on vector columns, so decide by step 6.
- `RasterValidationError` takes `path=` and `operation=`, which nothing passes.
- `ChippingOptions`, `TemporalOptions` and `RasterLike` in `typing.py`: do they belong?

## 3. How the library works

```python
scene = gs.stac.load_dataset(items, with_properties=["eo:cloud_cover"], chunks={})   # stored values, lazy
clear = scene.sel(time=scene.eo_cloud_cover < 20).gs.mask_and_scale()
monthly = clear.gs.composite("MS", "median").gs.reproject(reference.gs.geobox)
image = monthly[["red", "nir"]].to_dataarray("band").gs.to_tensor()                   # GeoTensor for PyTorch
```

| Object | Is | Defined in |
| --- | --- | --- |
| `xr.DataArray` with `.gs` | one band: `(y, x)` or `(time, y, x)` | `raster/xarray/dataarray.py` |
| `xr.Dataset` with `.gs` | one scene: named bands on one grid | `raster/xarray/dataset.py` |
| `xr.DataTree` with `.gs` | several scenes on different grids | `raster/xarray/datatree.py` |
| `GeoTensor` | a raster for PyTorch | `raster/torch/geotensor.py` |
| `Timespan` | the whole time an object covers | `utils/timespan.py` |
| `GeoRegion` | a geometry and a timespan | `region/region.py` |
| `GeoDataFrame` with `.gs` and `.stac` | features or STAC Items | `vector/` |

`geosave.ml` sits on top. `geodata` never imports it.

## 4. Settled design

Don't reopen these without a failing case.

**Accessors**

- **`.gs` is the one place for operations. ODC does the work underneath.** Users never switch to `.odc`. `geobox`,
  `crs`, `spatial_dims`, `reproject` and `crop` pass on to ODC without extra checks. Editors can't see
  `.odc.reproject`, because ODC attaches it at runtime.
- **Tooltips for `.gs`:** GeoSave functions return the types in `geosave.typing`, never plain `xr.DataArray`, and
  `typing.py` redeclares the xarray methods that lose the type, such as `to_dataarray`. Use `gs.typed` after module-level
  xarray calls such as `xr.merge`. Write `scene["red"]`, because `scene.red` is `Any` to an editor.
- **ODC is the reference for grids** (user, 2026-12-28). GeoSave wraps it for ML and maintains no geospatial calculation of
  its own. Spatial dimensions keep ODC's names: `latitude, longitude` for a geographic CRS, `y, x` otherwise. Code reads
  them from `gs.spatial_dims`. `gs.spatial_vars` follows ODC's choice too, so that it agrees with `gs.reproject`.
- The GeoTIFF reader renames rasterio's `y, x` to ODC's names. `RasterMerger` keeps the names of the source raster, because
  xarray combines `(y, x)` and `(latitude, longitude)` into four dimensions without an error. `wrap_raster` passes
  `always_yx` on to ODC, off by default (user, 2026-12-28: "we are just a wrapper").
- Normal xarray methods stay native: `.where` to mask, `.sel`, `.to_dataarray("band")`, `.interpolate_na`.
- **An operation goes on the objects it makes sense for, through the dependency's own entry point.** `mask_and_scale`
  is on both accessors, because packing belongs to a band (user, 2026-12-28). The band method calls the Dataset one, because
  `xr.decode_cf` only takes a Dataset. `composite` is on both, because a computed band such as NDVI is a normal input.
- No shared base class, mixins or state. The same code on two accessors is fine if it reads better.
- `odc-geo>=0.5.3` is required. With xarray 2025.11 or later, 0.5.1 reports the source CRS after reprojecting a
  Dataset, and 0.5.2 crashes on Datasets with attributes.
- ODC and xarray behaviour is presumed intended. Check their documentation before calling it a bug.

**`composite`**

- The DataArray method does the work for one band. The Dataset method loops over the dated `spatial_vars`, picks one common
  date for `first` and `last`, and keeps `dem(y, x)`. It drops values such as `cloud(time)`.
- Dates must be sorted, or xarray raises. pandas counts the whole last day of `W`, `ME`, `QE` and `YE` intervals, so their
  periods include the day of the label. `Reducer` and `Interpolation` are in `geosave.typing`.

**Data model**

- **A Dataset may hold nonspatial data variables**, such as `cloud(time)` from a foreign file. `gs.spatial_vars` lists the
  bands through ODC, so `y, x` and `latitude, longitude` both work. There is no `nonspatial_vars`.
- `load_dataset` turns STAC properties into coordinates along `time`, as stackstac does. ODC returns them as data
  variables, and then `scene - scene.mean()` changes cloud cover too.
- Metadata lives on the Dataset. A stack made with `to_dataarray("band")` drops each band's metadata.
- `time` labels an observation. The coordinates `start_datetime(time)` and `end_datetime(time)` hold the period a label
  stands for, and `gs.timespan` reads them. For the labels use `scene.indexes["time"]`.
- CF `time_bnds` exists only in NetCDF files.

**Time** (agreed 2026-12-28)

- `Timespan` in `utils/timespan.py` is the whole time an object covers: both ends included, in UTC without a timezone. A
  single moment has equal ends. `Timespan.parse` reads what people type: a year, month or day covers all of itself, as in
  pystac-client, and text with a time of day is that exact moment.
- `Timespan.parse` is the only date parser. `parse_daterange` and `RegionDatetime` are gone. `SomeTimespan` is the type of
  anything it reads. `utils/datetime.py` keeps `utc_timestamp` and `parse_instants` for exact instants.
- `gs.timespan` returns a `Timespan` on rasters, tables and rows. `DateRange` is gone.
- `composite` ends a period 1 microsecond before the next starts, so June equals `Timespan.parse("2025-06")`. NetCDF, Zarr
  and COG files keep that end exactly. They need no conversion (user, 2026-12-28: a microsecond does not matter).

**Region** (agreed 2026-12-28)

- `GeoRegion` is where plus when. What a place and a time can answer alone belongs on it: `lonlat`, `mgrs`, `format`,
  `explore`, `reverse_geocode`. It knows no pixels: `StacItem` passes a grid's `width`, `height` and `res` to `format`.
- The constructor is the only place that checks the geometry. Reading WKT is Shapely's job.
- `search_places` turns text into places, `reverse_geocode` turns a location into an `Address`. Both raise when offline.
- `parse_bbox` in `utils/bbox.py` reads `(west, south, east, north)` in degrees and returns ODC's `BoundingBox`.
  `GeoRegion` and `StacQuery` use it. `region/wgs84.py` is gone.

**`reproject`**

- Both methods pass every option on to ODC. A band takes one method. A Dataset takes one for all or `{"*": "bilinear", "SCL":
  "mode"}`, as `odc.stac.load` does (user, 2026-12-28).
- Class IDs only take `nearest` or `mode`, because averaging IDs invents classes. On a Dataset, class bands use `nearest`
  unless named. ODC does the whole Dataset once per method, and `xr.merge` joins the parts.
- A band holds classes when `band.cf.is_flag_variable`, which also covers quality bits. Masks are left out by their `bool` type:
  they inherit the legend, and averaging a mask is valid.
- `WarpOptions` in `geosave/typing.py` names the useful GDAL options, because GDAL ignores a misspelled one. Lazy and eager
  results differ by up to 1/8 pixel in position, GDAL's default approximation. `tolerance=0` makes them agree.
- `drop_encoding()` must stay: ODC reads `encoding["_FillValue"]` and would fill the outside of decoded bands with 0.

**Metadata**

- A field is a flat property, read and assigned: `scene.red.gs.units = "1"`. `None` removes it. Values live in `attrs`
  and change in place. Users loop over the bands of a Dataset.
- Band: `long_name`, `units`, `common_name`, `center_wavelength`, `full_width_half_max`, `cell_methods`, `nodata`,
  `class_map`, `color_map`. Dataset: `title`, `summary`, `keywords`, `license`, `rgb` (a tuple).
- A property exists only if GeoSave uses the field. No `copy_from`, `clear`, `has_*` or `is_*`.
- `gs.write_legend(class_map, color_map)` returns a copy with both set through the setters, named like rioxarray's
  `write_nodata`. It is the only metadata `write_*`: colours need their classes first, and one call keeps the order.
- xarray keeps `attrs` on computed values, so the mask `labels == 2` still carries the legend and nodata of `labels`.
  `class_map` and `nodata` read as `None` there.
- `class_map` replaces the whole legend. `color_map` may be partial.
- `nodata` is the code in the current pixels, stored only as `_FillValue`, which xarray, ODC and rioxarray all read. A
  leftover ODC `nodata` attribute survives decoding and makes ODC mask real values. To choose the code for saving, set
  `band.encoding["_FillValue"]`.

**CF decoding and saving**

- `attrs` describe the values in memory and `encoding` how to store them. `mask_and_scale()` is one `xr.decode_cf` call
  that moves the packing from `attrs` to `encoding`. Unchanged pixels then save packed again.
- **Opening a file decodes its format:** dates, text, coordinates and CRS. `gs.mask_and_scale` decodes only pixels, wherever
  they came from, so it switches the other parts of `decode_cf` off (user, 2026-12-28). xarray writes dates to Zarr as
  CF numbers too, although Zarr can store dates. Leave that to xarray.
- `mask_and_scale(dtype=None)` follows CF, which unpacks to the type of the scale and offset: `float64` for Python numbers.
  `dtype="float32"` is a choice, because a very large offset loses whole DN steps in it (user, 2026-12-28).
- `mask_and_scale` applies only what `attrs` declare and holds no sensor numbers. The GeoTIFF reader takes them from the
  file header and `load_dataset` from the STAC Item. A product class fills in what its provider leaves out: Planetary
  Computer declares no scale or offset for S2 in either place, so saving a COG first or opening the asset with rioxarray
  still gives DN (checked 2026-12-28). The S2 rule matched ESA's product XML for baselines 03.00 and 05.10.
- Leave `encoding` alone. xarray drops it when values are computed and keeps it for selections. Pixels replaced with
  `band.copy(data=...)` need `drop_encoding()`, or values outside the packed range are saved wrong.
- ODC reads `encoding["_FillValue"]` as the code of the current pixels, so `gs.reproject` drops the encoding first.
- Direction for `io/`: xarray's own writers for Zarr and NetCDF, and one GeoTIFF path. `rio.to_raster(driver="COG")`
  kept scale, nodata and `long_name` for one band, but `rio.to_raster` on a decoded Dataset wrote floats with the scale
  tag. ODC's `write_cog` ignores CF's `scale_factor`. Pattern to copy from ODC: one function per format, which writes
  the values it is given.

## 5. Rules for every change

1. **Propose before each change.** Show the code, the files it touches and what behaves differently, then wait for a yes.
   "Sure, but ..." approves the direction, not a new design. One topic at a time.
2. **Native first.** Check whether xarray, ODC, rioxarray, cf_xarray, Dask or pandas already does it. Run both. When
   unsure how to shape something, read how those libraries do it.
3. **The test for our own code:** does the native call give a silently wrong result, or lack something that belongs to the
   concept? If not, delete ours.
4. **One mechanism per job.** No aliases, fallbacks or code for a possible future.
5. **Core first.** Settle the core, then adapt the callers.
6. **Few tests per operation** (user, 2026-12-28): one per main behaviour, not one per detail, and none for what ODC, GDAL or
   xarray do themselves. Break the code on purpose to check that a smaller set still notices.
7. **Remove an old name completely in the same change:** source, tests, docs and notebook code. Two versions side by side
   become tech debt.
8. **Helpers.** One that repeats a library: delete it. One step of one function: write it inside. Cached, or run by Dask on
   each block: keep it. A concept that several modules need: give it a public name in `utils/`.
9. **No functions that only check** (after ODC). A function checks its own arguments with a plain `if` and `raise`. A fact
   that several modules need is a function that returns it and raises if there is none, as ODC's `common_crs` and our
   `common_geobox` do. An object that must always be valid checks itself when created, as `Timespan` does. Still to settle,
   each in its own step: `same_geobox` in `crop.py` (4), `RasterMerger.check_complete` (5), `gs.validate(*rules)` and
   `vector/rules/` (6), the GeoTIFF `_check_*` functions and `refuse_existing` (7).

## 6. Layout

### Where code lives (agreed 2026-12-25, replaces the 22 December layout)

```text
utils/                          knows nothing about rasters or tables
├── timespan.py                 Timespan: when, from text people type
├── bbox.py                     parse_bbox: where, from numbers people type
├── datetime.py                 exact instants: utc_timestamp, parse_instants
└── serialization.py
geodata/
├── conventions.py              the drawing of the data layout and the names in it
├── region/                     GeoRegion, search_places, reverse_geocode, Address
├── raster/
│   ├── xarray/
│   │   ├── wrap.py             wrap_raster: values on a grid
│   │   ├── dataarray.py        .gs on one band
│   │   ├── dataset.py          .gs on one scene
│   │   ├── datatree.py         .gs on scenes with different grids
│   │   ├── features/           new bands from a scene: multispectral, clouds (public as gs.features)
│   │   ├── transforms/         chips, merge, temporal_windows
│   │   └── utils/              grid (common_geobox), statistics (raster_stats, class_percent)
│   ├── torch/
│   │   ├── geotensor.py
│   │   └── transforms/         chips, merge, crop
│   └── products/               where rasters come from
├── vector/                     same idea: accessors flat
├── io/                         storage, raster and vector formats
├── stac/                       search, load, items
└── viz/                        plots and the Explorer
```

- A raster is held in xarray or in PyTorch, and each folder is named after its library. Only `raster/torch/` imports
  PyTorch. `vector/` needs no such level, because GeoPandas is its only form.
- One raster, any sensor: a method on the accessor. A recipe for certain bands: `features/`. Cutting and
  joining rasters: `transforms/`. Rasters in, table out: `utils/statistics.py`.
- No `read_*` functions. Metadata is a getter and setter.
- A getter raises when a required fact is missing (`gs.geobox`). A setter rejects bad values, and later code trusts them.
- Accessors register themselves with a decorator above the class, as in ODC and rioxarray. `geodata/__init__.py` imports
  their modules.
- Accessor classes are named after the accessor and its object, as in cf_xarray: `GSDataArrayAccessor`. `Geo*` names an
  object users hold, such as `GeoTensor`. `GeoVector`, `GeoRecord`, `GeoCatalog` and `GeoItem` still break this rule.
- Users never import ODC to work on a raster. `gs.wrap_raster` places values on a grid and keeps ODC's `wrap_xr`
  arguments. It takes no `nodata`, legend or `**attrs` (user, 2026-12-28). Notebooks still import `GeoBox` and `BoundingBox` from ODC.

### Conversion between DataArray, Dataset and DataTree

| Use case | Today | Status |
| --- | --- | --- |
| Bands to a model | `scene[bands].to_dataarray("band").gs.to_tensor()` | settled |
| Work on one band | `scene.red` | settled |
| Put a changed band back | `scene["red"] = changed` on the same grid | settled |
| Work on every band | `scene.gs.reproject(...)`, or a loop | settled |
| Prediction to a scene | `array.to_dataset("band")`, then set metadata | discuss: who sets `units` and `class_map`? |
| RGB plot, GeoTIFF bands | internal stack | with `viz/` and `io/` |
| Scenes on different grids | DataTree from `stac.load_native`, then `tree.map_over_datasets(...)` | discuss |
| Named rasters in ML | `NamedRasters`, a dict of DataArrays or Datasets | discuss |

Facts for the discussion:

- Stacking forces one dtype and repeats `dem(y, x)` for every date.
- A tree holds only Datasets, and so do the model inputs: `scene.to_dataarray("band").gs.to_tensor().float()` runs
  just before the model, in the prediction pipelines and the training datasets. The ML `Stack` step is gone.
- A tree isn't faster by itself. Two outputs sharing a cloud mask read each chunk twice when computed separately, and
  once with either `tree.compute()` or `dask.compute(dict_of_rasters)`. The ML datasets call `to_tensor()` per raster.
- `map_over_datasets` also passes empty nodes to the function.
- Suggested question: does any workflow need one object for several grids, apart from writing one Zarr store?

## 7. What is broken now

Expected, and not to be patched along the way. `io/raster/`, `viz/`, `vector/transform/zonal_stats.py`, `stac/assets/` and
`ml/` still use some deleted members, which only fail when called.

**16 tests fail for known reasons.** Any other failure is new:

| Tests | Cause | Step |
| --- | --- | --- |
| `io/raster/test_zarr.py`, 7 region tests | `io/raster/zarr.py` calls the deleted `gs.nonspatial_vars` | 7 |
| `viz/plot/test_raster.py`, 6 RGB tests | `viz/plot/raster.py` calls the deleted `gs.to_array` | 10 |
| `io/raster/test_round_trip.py`, COG legend | the GeoTIFF writer reads pixels before it rejects class IDs | 7 |
| `vector/transform/test_zonal_stats.py` | `zonal_stats.py` calls the deleted `to_dataset` | 6 |
| `features/test_cloud_shadow.py` | `shadow_mask` raises `AttributeError` without a grid | 10 |

The full suite was not run. Not covered: most of `viz/explore`, `io/vector`, the ML models and tasks, and `slow` and
`integration` tests.

- Gone, with their replacements: `gs.crs_name` (`gs.crs.epsg`), `gs.colorize` (`viz/colors.py`), `GeoTensor.to_dataarray`
  (`gs.wrap_raster(values, image.geobox)`).
- `io/` must turn the `rgb` tuple into text for GeoTIFF tags.
- Notebook outputs are from before these changes. Run the notebooks again once `gs.plot` draws RGB.

`io/` is stale. It must not shape the xarray design, and it gets no compatibility layer.

## 8. Open problems

- **GeoTIFF saves NaN as `0`** in an integer file without a fill code. NetCDF and Zarr refuse. For `io/`.
- **Never pass `INTERLEAVE=BAND` for a one-band COG.** GDAL 3.12.1 then writes wrong pixels without an error. One band is
  stored that way by default.
- **ODC misplaces a one-pixel strip of a rotated raster.** Left alone (user, 2026-12-28): only files with a rotated grid are
  affected, and larger windows are correct. ODC 0.5.4 still has it.
- **`viz/explore/page/analysis/trend.py:99`** has a type error that predates this cleanup.
- **Import cycles:** `vector/catalog.py` and `stac/load.py`; `io/vector/geoparquet.py` and `vector/`.
- **A four-digit number in a GeoTIFF file name reads as a year.** `chip_1024_2048.tif` without a date tag is dated 1024.
  For `io/`.

## 9. Before the next edit

- **Check `git status`.** The user makes the commits. `6a64cdbe` (2026-12-28) holds the cleanup up to `region/`.
- **Take a snapshot** of `src/`, `tests/` and `docs/` in `~/.cache/geosave-tmp/<change>_<date>/`. The latest,
  `test-cleanup_2026-12-28/`, holds the session's work before its tests were merged into fewer. `delete-metadata_2026-12-22/` is the
  last one in which all default tests passed.
- **After an edit,** check only the files you changed, then run the affected test folders and compare with the table in
  section 7:

```bash
uv run ruff check <files> && uv run ruff format --check <files>
uv run basedpyright <files>
uv run pytest -q <folders>
```

Run test folders as separate processes, at most three at once. A combined `tests/geodata` run has exhausted memory.
