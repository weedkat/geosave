# gs.products

A product acquires named raster measurements for a [region](../guides/find-imagery.md#load-sentinel-2-by-region).
`load()` returns an xarray Dataset with the observation dates, grid, nodata,
packing and class metadata. The products namespace works independently of ML.

```python
import geosave as gs

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
product = gs.products.Sentinel2L2A(
    provider="element84",
    bands=["B04", "B08", "SCL"],
    filter="eo:cloud_cover <= 20",
)
```

```python title="Requires access to the imagery provider"
raw = product.load(region)
raw.gs.to_zarr("observations.zarr")

clouds = gs.features.scl_cloud_mask(raw, scl="SCL")
```

Here the stored reflectance numbers keep their scale and offset. The output
grid can still resample values. Keep the original assets if you need the
provider's exact files. To match a label raster, use
`product.load(region, geobox=labels.gs.geobox)`.

For radar imagery, `gs.products.Sentinel1RTC(bands=["VV", "VH"])` uses
Planetary Computer. Only `Sentinel2L2A` has a choice of providers.

## Harmonized Landsat Sentinel-2

Choose the Landsat or Sentinel-2 collection on Planetary Computer. Both
provide 30 m observations. For red and near-infrared reflectance with
quality flags, use each sensor's NASA band names.

```python
landsat = gs.products.HLSL30(bands=["B04", "B05", "Fmask"])
sentinel = gs.products.HLSS30(bands=["B04", "B8A", "Fmask"])
```

Keep `Fmask` as
an integer to inspect its bits. The [NASA HLS user guide](https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf)
lists the band meanings, scales and quality bits in tables 6–9.

## Override resampling

Both `load()` and `load_tree()` use the product defaults when bands need
resampling. A string updates the fallback method (`"*"`). A mapping updates
only the entries you supply. Omitting `resampling` or passing `None` keeps
the defaults.

```python
s2 = gs.products.Sentinel2L2A(
    bands=["B04", "B08", "SCL"],
    resampling={"B08": "average"},
)
```

Here B04 keeps bilinear interpolation and B08 uses average. SCL and HLS
Fmask default to nearest. A band-specific entry such as `{"SCL": "mode"}`
overrides that default. Avoid blending class IDs or packed flags because
interpolation can produce codes absent from the source values.

## Keep native resolutions

Use [`load_tree()`](#geosave.geodata.raster.products.StacProduct.load_tree) for
one mosaic per source CRS and resolution. For Sentinel-2, B04 and B08
share a 10 m leaf and SCL has a 20 m leaf.

```python title="Requires access to the imagery provider"
tree = product.load_tree(region)

for leaf in tree.leaves:
    print(leaf.name, list(leaf.data_vars), leaf.gs.geobox.resolution)
```

Leaves are named `grid_0`, `grid_1` and so on, finest first. The first
Item defines the band layout for all observations. ODC crops each mosaic
to the region and can resample grids with different pixel origins.
Use `load()` to choose one output grid, as the built-in pipelines do for each product.

## Overlapping Items

Use `groupby="id"` to interpret each Item's quality flags before combining observations.
With the default `groupby="solar_day"`, ODC fills gaps independently for each band
within the day. At a tile boundary, one Item can supply reflectance and
another can supply SCL at the same pixel.
With `load_tree()`, the same grouping policy applies to every leaf.

Use `product.search(region)` to inspect PySTAC Items. Passing a selection to
`product.load(region, items=selected)` skips the search and still uses the
product's band aliases, signing and calibration.

### Choose a Sentinel-2 processing baseline

[Copernicus reprocessed the Sentinel-2 archive](https://sentiwiki.copernicus.eu/web/s2-processing).
Several Items can describe the same satellite, MGRS tile and sensing time.
The default `processing_baseline="latest"` keeps the highest processing baseline for
each acquisition among the search results. Later generation time breaks a tie.
Set `processing_baseline="05.09"` for that exact baseline, or use `processing_baseline=None` and
`groupby="id"` to compare all baselines. Both loaders use the same search.

```python title="Planetary Computer, requires internet access"
import geosave as gs

region = gs.GeoRegion.from_bbox(
    (5.10, 52.05, 5.13, 52.08), timespan=("2023-07-31", "2023-07-31")
)
s2 = gs.products.Sentinel2L2A(
    bands=["B04", "B08", "SCL"],
    provider="planetary_computer",
    processing_baseline=None,
    groupby="id",
)

matches = s2.search(region)
baseline_key = s2.provider_config["baseline_key"]
for item in matches:
    print(item.id, item.properties.get(baseline_key))

all_baselines = s2.load(region, items=matches)
```

For exact Item IDs, use `StacQuery(ids=..., collections=[s2.collection])`
with `s2.client.search_items()` and pass the resulting Items to `load` or
`load_tree`. Explicit Items bypass the product's search filters.

## Product masks

`eo:cloud_cover` describes the whole Item. SCL describes individual pixels.
Derive flags from the acquired Dataset with [features](features.md), or
choose a [preprocessing step](../guides/preprocessing.md#identify-cloudy-observations)
to repeat the operation in training and prediction.

```python
import xarray as xr

quality = xr.Dataset({"SCL": (("y", "x"), [[4, 3], [9, 0]])})
clouds = gs.features.scl_cloud_mask(quality, scl="SCL")
assert clouds.values.tolist() == [[False, True], [True, False]]
```

SCL 0 is missing classification. A False cloud flag alone cannot prove
that a pixel is clear. For usable observations see
[`scl_valid_mask`](features.md#geosave.geodata.raster.xarray.features.scl_valid_mask).
For supplied Sentinel-2 L1C imagery use `gs.features.s2cloudless_mask`
on decoded top-of-atmosphere reflectance.

## Custom products

For a one-off STAC query, [search and load Items directly](../guides/find-imagery.md#search).
For a reusable collection, put each catalog's client, collection ID and
[ODC configuration](stac.md#configure-a-collection) together. The provider
name is a constructor argument. The band list supported by the collection
is a class attribute.

Use `gs.products.Provider` to describe a STAC provider. For a training or
release configuration, use the public product path, such as
`geosave.products.Sentinel2L2A` in `class_path`.

```python
from dataclasses import dataclass
from typing import Literal

PROVIDERS = {
    "planetary_computer": gs.products.Provider(
        open_client=gs.stac.StacClient.planetary_computer,
        collection="sentinel-1-rtc",
        stac_cfg={
            "assets": {"*": {"data_type": "float32", "nodata": -32768}},
            "aliases": {"VV": "vv", "VH": "vh"},
        },
    ),
}


@dataclass(kw_only=True)
class DualPolarization(gs.products.StacProduct):
    name = "Sentinel-1 RTC"
    available_bands = ("VV", "VH")

    provider: Literal["planetary_computer"] = "planetary_computer"

    @property
    def provider_config(self) -> gs.products.Provider:
        return PROVIDERS[self.provider]


radar = DualPolarization(bands=["VV"], resolution=10)
```

Both `load` and `load_tree` call `build_load_options(items)` before loading.
Override this method when calibration depends on the selected Items.
For example, Sentinel-2 L2A resolves the provider's scale and offset
before ODC combines observations.

For fixed metadata, configure the provider's `stac_cfg` directly. A named
single-band asset can use ODC's `RasterBandMetadata`. Here the HLS red
band carries its scale and units into xarray.

```python
from odc.stac import RasterBandMetadata

red = RasterBandMetadata(
    data_type="int16", nodata=-9999, attrs={"scale_factor": 0.0001, "units": "1"}
)
stac_cfg = {"assets": {"B04": red}}
```

For an external SDK, any class with `load(region)` returning a georeferenced
Dataset satisfies the `RasterProduct` protocol. The SDK determines its inputs.

```python title="Requires your project's read_scene function"
from dataclasses import dataclass
from my_project.provider import read_scene


@dataclass(kw_only=True)
class OpticalProduct:
    profile: str

    def load(self, region):
        return read_scene(region, profile=self.profile)


product = OpticalProduct(profile="production")
```

For a [release](../guides/release.md), put the class in an importable
module available to recipients. Store the profile name in the config
and resolve credentials at runtime.

## API

::: geosave.geodata.raster.products
    options:
      show_root_heading: false
      show_submodules: false
      inherited_members: [search, load, load_tree, client]
