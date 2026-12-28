# GeoSave cleanup handoff

Updated 2026-12-28 from the code. Delete this file when the cleanup is finished.

**Goal:** a small, consistent library that is easy to maintain, built on a foundation that does not bend to its callers.

**Now:** steps 1 and 2 of the [review order](#2-review-order) are done, and so is time in step 3. Next are the grid members
of the raster accessors: `gs.geobox`, `gs.crs`, `gs.spatial_dims` and `gs.region`.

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
| Where | ODC: `GeoBox` for a pixel grid, `Geometry` for a shape | raster members are next |
| When | `Timespan` | done |
| What: bands, units, classes | xarray names and `attrs` | settled, code to review in step 3 |
| How stored: scale, nodata | CF packing in `attrs`, then `encoding` once decoded | settled, code to review in steps 3 and 7 |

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

1. **Time and grid.** `timespan` is done. Next: `geobox`, `crs`, `spatial_dims`, `region`, and `wrap_raster`, which puts
   values on a grid.
2. **Metadata.** `units`, `nodata`, `class_map`, `color_map`, `rgb` and the other properties.
3. **Operations.** `mask_and_scale`, `reproject`, `crop`, `composite`, `remap`, `vectorize`, then
   `transforms/temporal_windows.py`.
4. **Output.** `to_tensor`, `to_cog`, `to_zarr`, `to_netcdf`, `plot`, `explore`. Only the methods. The writers are step 7.
5. **`datatree.py`**, with the open questions in [section 6](#6-layout).

A module is settled when its contract can be stated without naming a caller, a small synthetic script proves it, and it
imports nothing from a later step, except lazy imports such as `gs.explore`. After that, only a failing case reopens it.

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
- **8, `stac/`.** Move `DEFAULT_ITEM_ID_FORMAT` from `conventions.py` to `stac/item.py`.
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
- Normal xarray methods stay native: `.where` to mask, `.sel`, `.to_dataarray("band")`, `.interpolate_na`.
- **An operation goes on the objects it makes sense for, through the dependency's own entry point.** Decoding a loaded
  raster is Dataset only, as in xarray. `composite` is on both accessors, because a computed band such as NDVI is a normal
  input.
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

**Metadata**

- A field is a flat property, read and assigned: `scene.red.gs.units = "1"`. `None` removes it. Values live in `attrs`
  and change in place. Users loop over the bands of a Dataset.
- Band: `long_name`, `units`, `common_name`, `center_wavelength`, `full_width_half_max`, `cell_methods`, `nodata`,
  `class_map`, `color_map`. Dataset: `title`, `summary`, `keywords`, `license`, `rgb` (a tuple).
- A property exists only if GeoSave uses the field. No `copy_from`, `clear`, `has_*` or `is_*`.
- `gs.write_legend(class_map, color_map)` returns a copy with both set through the setters, named like rioxarray's
  `write_nodata`. It is the only metadata `write_*`: colours need their classes first, and one call keeps the order.
- `class_map` replaces the whole legend. `color_map` may be partial.
- `nodata` is the code in the current pixels, stored only as `_FillValue`, which xarray, ODC and rioxarray all read. A
  leftover ODC `nodata` attribute survives decoding and makes ODC mask real values. To choose the code for saving, set
  `band.encoding["_FillValue"]`.

**CF decoding and saving**

- `attrs` describe the values in memory and `encoding` how to store them. `mask_and_scale()` is one `xr.decode_cf` call
  that moves the packing from `attrs` to `encoding`. Unchanged pixels then save packed again.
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
6. **Remove an old name completely in the same change:** source, tests, docs and notebook code. Two versions side by side
   become tech debt.
7. **Helpers.** One that repeats a library: delete it. One step of one function: write it inside. Cached, or run by Dask on
   each block: keep it. A concept that several modules need: give it a public name in `utils/`.
8. **No functions that only check** (after ODC). A function checks its own arguments with a plain `if` and `raise`. A fact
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
│   │   ├── dataarray.py        .gs on one band, plus wrap_raster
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

**19 tests fail for known reasons.** Any other failure is new:

| Tests | Cause | Step |
| --- | --- | --- |
| `io/raster/test_zarr.py`, 7 region tests | `io/raster/zarr.py` calls the deleted `gs.nonspatial_vars` | 7 |
| `viz/plot/test_raster.py`, 6 RGB tests | `viz/plot/raster.py` calls the deleted `gs.to_array` | 10 |
| `stac/test_item.py`, rotated COG, 2 cases | a rotated grid one pixel wide, see below | 3 |
| `io/raster/test_round_trip.py`, COG legend | the GeoTIFF writer reads pixels before it rejects class IDs | 7 |
| `vector/transform/test_zonal_stats.py` | `zonal_stats.py` calls the deleted `to_dataset` | 6 |
| `features/test_cloud_shadow.py` | `shadow_mask` raises `AttributeError` without a grid | 10 |
| `raster/xarray/test_wrap_raster.py` | the test passes `nodata=`, which `wrap_raster` no longer takes | 3 |

The full suite was not run. Not covered: most of `viz/explore`, `io/vector`, the ML models and tasks, and `slow` and
`integration` tests.

- Gone, with their replacements: `gs.crs_name` (`gs.crs.epsg`), `gs.colorize` (`viz/colors.py`), `GeoTensor.to_dataarray`
  (`gs.wrap_raster(values, image.geobox)`), `mask_and_scale` on a DataArray (the Dataset method).
- `io/` must turn the `rgb` tuple into text for GeoTIFF tags.
- Notebook outputs are from before these changes. Run the notebooks again once `gs.plot` draws RGB.

`io/` is stale. It must not shape the xarray design, and it gets no compatibility layer.

## 8. Open problems

- **GeoTIFF saves NaN as `0`** in an integer file without a fill code. NetCDF and Zarr refuse. For `io/`.
- **Never pass `INTERLEAVE=BAND` for a one-band COG.** GDAL 3.12.1 then writes wrong pixels without an error. One band is
  stored that way by default.
- **A rotated grid one pixel wide** gets a wrong transform from `gs.geobox`, without an error. ODC infers it from the
  coordinates. `test_rotated_cog_selection_keeps_its_footprint_on_the_item` covers it.
- **`viz/explore/page/analysis/trend.py:99`** has a type error that predates this cleanup.
- **Import cycles:** `vector/catalog.py` and `stac/load.py`; `io/vector/geoparquet.py` and `vector/`.
- **A four-digit number in a GeoTIFF file name reads as a year.** `chip_1024_2048.tif` without a date tag is dated 1024.
  For `io/`.

## 9. Before the next edit

- **Commit first.** `HEAD` is still v0.4.0 and most of `raster/`, `region/`, `utils/` and `io/` is uncommitted, so git
  can't restore it. The user makes the commits.
- **Take a snapshot** of `src/`, `tests/` and `docs/` in `~/.cache/geosave-tmp/<change>_<date>/`. The latest,
  `timespan-accessors_2026-12-28/`, is from before `gs.timespan` returned a `Timespan`. `delete-metadata_2026-12-22/` is the
  last one in which all default tests passed.
- **After an edit,** check only the files you changed, then run the affected test folders and compare with the table in
  section 7:

```bash
uv run ruff check <files> && uv run ruff format --check <files>
uv run basedpyright <files>
uv run pytest -q <folders>
```

Run test folders as separate processes, at most three at once. A combined `tests/geodata` run has exhausted memory.
