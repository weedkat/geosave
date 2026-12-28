# gs.stac

Use `gs.stac` to search, load and create Items. Use
[`catalog.stac`](accessors.md#geodataframe-stac) for methods on a GeoDataFrame
of STAC Items.

| Task | Entry points |
| --- | --- |
| [Search a provider](../guides/find-imagery.md#search) | [`StacQuery`](#geosave.geodata.stac.StacQuery) · [`StacClient`](#geosave.geodata.stac.StacClient) |
| Search a STAC GeoParquet file | [`StacTable`](#geosave.geodata.stac.StacTable) |
| Load Items on one grid or at native resolutions | [`load_dataset`](#geosave.geodata.stac.load_dataset) · [`load_native`](#geosave.geodata.stac.load_native) |
| Describe [one observation](../guides/catalogs.md#publish-one-observation) and optionally save COGs | [`StacItem.from_da`](#geosave.geodata.stac.StacItem.from_da) · [`StacItem.from_ds`](#geosave.geodata.stac.StacItem.from_ds) |
| Create an Item from a dated region | [`StacItem.from_region`](#geosave.geodata.stac.StacItem.from_region) |
| Link [an existing GeoTIFF or COG](../guides/catalogs.md#index-an-existing-cog) to the Item | [`StacItem.add_geotiff_asset`](#geosave.geodata.stac.StacItem.add_geotiff_asset) |
| Build or combine catalogs | [`create_catalog`](#geosave.geodata.stac.create_catalog) · [`concat_catalogs`](#geosave.geodata.stac.concat_catalogs) |

## Loaded raster metadata

`gs.stac.load_dataset`, `gs.stac.load_native` and `rows.stac.to_dataset()`
use ODC to group Items, merge pixels and reduce requested properties.
GeoSave keeps the stored values and records ODC's output nodata as
`_FillValue`. The first Item supplying
each band describes its spectrum and class legend. Use Items with a
consistent band layout and legend per collection. GeoSave checks that
the effective scale and offset agree across the Items supplying each band
and keeps units when they agree.
Request Item properties with `with_properties` to add
[coordinates along time](../concepts/metadata.md#stac-properties).

This example requests cloud cover alongside red reflectance.

```python title="With optical Items and a grid from Find imagery"
scene = gs.stac.load_dataset(
    items, bands=["red"], geobox=grid, chunks={}, with_properties=["eo:cloud_cover"]
)
```

```text
xr.Dataset
├── coords
│   ├── time                         (time)
│   └── eo_cloud_cover               (time) float32
└── data_vars
    └── red                          (time, y, x) uint16
        ├── attrs["_FillValue"] = 0
        ├── attrs["scale_factor"] = 0.0001
        └── attrs["common_name"] = "red"
```

Use `scene.gs.mask_and_scale()` to decode measurements. Explorer selects
RGB channels from common names when opening catalog Items. To choose them
explicitly, use `scene.gs.rgb = ("B04", "B03", "B02")` on a
Dataset with those variables.

## Configure a collection

Use `stac_cfg` when a catalog needs storage defaults or your band names
differ from its asset keys. Both loaders and `rows.stac.to_dataset()` share
the keyword arguments in [`StacLoadOptions`](#geosave.geodata.stac.StacLoadOptions).
Pass [ODC loading options](https://odc-stac.readthedocs.io/en/latest/_api/odc.stac.load.html)
such as `chunks`, `resampling` and `groupby` directly.

```python title="With Sentinel-1 RTC Items from Planetary Computer"
cfg = {
    "assets": {"*": {"data_type": "float32", "nodata": -32768}},
    "aliases": {"VV": "vv"},
}
scene = gs.stac.load_dataset(items, bands=["VV"], stac_cfg=cfg, chunks={})
```

Use `"assets": {}` for aliases alone. For a multiband asset, use a one-based
band number such as `"aliases": {"red": ("visual", 1)}`. Use `"visual.*"` for
storage defaults across its bands. A named entry such as `"visual"` tells ODC
to treat the asset as one band.

For a single-band file, each attribute in a named `RasterBandMetadata.attrs`
takes precedence over the corresponding STAC field. Setting `long_name`
keeps the catalog's scale, offset and spectral fields. A [product](products.md)
can also supply a corrected offset before GeoSave checks calibration.

For several collections, key the configurations by collection ID. Keys on
a collection replace the corresponding keys in the `"*"` defaults.

## API

::: geosave.geodata.stac
    options:
      show_root_heading: false
      show_submodules: false
