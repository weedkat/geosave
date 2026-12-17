# gs.products

A product acquires named raster measurements for a [region](../guides/find-imagery.md#load-sentinel-2-by-region).
`load()` returns an xarray Dataset with the observation dates, grid, nodata,
packing and class metadata. The products namespace works independently of ML.

```python
import geosave as gs

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
product = gs.products.Sentinel2L2A(
    provider=gs.products.Sentinel2Provider.element84,
    bands=["B04", "B08", "SCL"],
    filter="eo:cloud_cover <= 20",
)
```

```python title="Requires access to the imagery provider"
raw = product.load(region)
raw.gs.to_zarr("observations.zarr")

reflectance = raw[["B04", "B08"]].gs.mask_and_scale()
clouds = gs.features.scl_cloud_mask(raw, scl="SCL")
```

Here the stored reflectance numbers keep their scale and offset. The output
grid can still resample pixels. Keep the original assets if you need the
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

Decode the measurement bands with `.gs.mask_and_scale()`. Keep `Fmask` as
an integer to inspect its bits. The [NASA HLS user guide](https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf)
lists the band meanings, scales and quality bits in tables 6–9.

## Override resampling

Both `load()` and `load_tree()` use the product defaults when pixels need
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
interpolation can produce codes absent from the source pixels.

## Keep native resolutions

Use [`load_tree()`](#geosave.geodata.products.StacProduct.load_tree) for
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
Use `load()` to choose one output grid, as the pipeline's `RasterIngestor` does.

## Overlapping Items

Use `groupby="id"` to interpret each Item's quality flags before combining observations.
With the default `groupby="solar_day"`, ODC fills gaps independently for each band
within the day. At a tile boundary, one Item can supply reflectance and
another can supply SCL at the same pixel.
With `load_tree()`, the same grouping policy applies to every leaf.

Use `product.search(region)` to inspect PySTAC Items. Passing a selection to
`product.load(region, items=selected)` skips the search and still uses the
product's band aliases, signing and calibration.

### Choose a Sentinel-2 processing version

[Copernicus reprocessed the Sentinel-2 archive](https://sentiwiki.copernicus.eu/web/s2-processing).
Several Items can describe the same satellite, MGRS tile and sensing time.
The default `version="latest"` keeps the highest processing baseline for
each acquisition among the search results. Later generation time breaks a tie.
Set `version="05.09"` for that exact baseline, or use `version=None` and
`groupby="id"` to compare all versions. Both loaders use the same search.

```python title="Planetary Computer, requires internet access"
import geosave as gs

region = gs.GeoRegion.from_bbox(
    (5.10, 52.05, 5.13, 52.08), timespan=("2023-07-31", "2023-07-31")
)
s2 = gs.products.Sentinel2L2A(
    bands=["B04", "B08", "SCL"],
    provider=gs.products.Sentinel2Provider.planetary_computer,
    version=None,
    groupby="id",
)

matches = s2.search(region)
for item in matches:
    print(item.id, item.properties["s2:processing_baseline"])

all_versions = s2.load(region, items=matches)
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
[`scl_valid_mask`](features.md#geosave.geodata.raster.features.scl_valid_mask).
For supplied Sentinel-2 L1C imagery use `gs.features.s2cloudless_mask`
on decoded top-of-atmosphere reflectance.

## Custom products

For a one-off STAC query, [search and load Items directly](../guides/find-imagery.md#search).
For a reusable product, subclass `gs.products.StacProduct` in your own package
and implement the `provider_config` property to return a `gs.products.StacProvider`.

With a different SDK, implement `load` on `RasterProduct`. Here a project
reader returns one variable per requested band, with its storage metadata.
The exact grid takes priority when supplied.

```python title="Requires your project's read_scene function"
from dataclasses import dataclass
from my_project.provider import read_scene


@dataclass(kw_only=True)
class OpticalProduct(gs.products.RasterProduct):
    profile: str

    name = "Optical imagery"
    description = "Multispectral observations"
    available_bands = ("red", "nir", "QA")

    def load(self, region, *, geobox=None):
        return read_scene(
            region, profile=self.profile, bands=self.bands, geobox=geobox
        )


product = OpticalProduct(profile="production", bands=["red", "nir", "QA"])
```

For a [release](../guides/release.md), put the class in an importable
module available to recipients. Store the profile name in the config
and resolve credentials at runtime.

## API

::: geosave.geodata.products
    options:
      show_root_heading: false
      show_submodules: false
      inherited_members: [search, load, load_tree, client]
