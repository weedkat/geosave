"""GeoSave data layouts for rasters and GeoDataFrames.

    xr.Dataset
    ├── attrs                  title, license and other discovery fields, rgb
    ├── coords
    │   ├── time               scalar instant or observation dimension
    │   ├── start_datetime,     optional, start and end of the period
    │   │   end_datetime        each time label stands for
    │   ├── eo_cloud_cover     optional STAC Item properties along time
    │   ├── y, x               spatial dimensions on a projected grid
    │   └── spatial_ref        grid mapping
    └── data_vars
        ├── red(time, y, x)
        │   ├── attrs          description, packing, flags, spectral, cell_methods
        │   └── encoding       storage settings
        └── dem(y, x)

A data variable with both spatial dimensions is a band, listed by
`gs.spatial_vars`. Coordinates locate and describe the observations.

Band metadata lives on the Dataset. `scene.to_dataarray("band")` stacks the
pixels for computation and drops it.

CF packing lives in the band's attrs while it holds stored values.
`gs.mask_and_scale()` consumes it. File-specific tags belong to the
corresponding codec.

Examples:
    >>> scene = gs.stac.load_dataset(
    ...     items, bands=["red", "nir"], with_properties=["eo:cloud_cover"], chunks={}
    ... )
    >>> list(scene.data_vars)
    ['red', 'nir']
    >>> scene.eo_cloud_cover.dims
    ('time',)

    >>> monthly = scene.gs.mask_and_scale().gs.composite("MS", "median")
    >>> monthly.red.end_datetime.values
    array(['2025-06-30T23:59:59.999999000'], dtype='datetime64[ns]')

    >>> tree
    <xarray.DataTree>
    Group: /
    ├── Group: /optical
    │       red  (time, y, x) uint16 ...
    │       nir  (time, y, x) uint16 ...
    └── Group: /terrain
            dem  (y, x) float32 ...

    >>> catalog = gs.stac.create_catalog(items)
    >>> catalog[["id", "datetime", "eo:cloud_cover", "geometry"]]
          id                   datetime  eo:cloud_cover       geometry
    0   june  2025-06-15 00:00:00+00:00            12.5  POLYGON (...)
    1   july  2025-07-15 00:00:00+00:00             8.0  POLYGON (...)

    >>> catalog.iloc[0].stac.to_item().properties["eo:cloud_cover"]
    12.5
"""

# A DataArray stacks its bands on this dimension.
BAND_DIMENSION = "band"

# A time series has a time dimension. A single acquisition can carry a scalar.
TIME_COORDINATE = "time"

# Item directories use the centroid to distinguish scenes in the same MGRS square.
DEFAULT_ITEM_ID_FORMAT = "T{mgrs}_{lon:.6f}_{lat:.6f}_{start:%Y%m%dT%H%M%S}"

# Nominal instant of a vector record. The start and end name an observation
# period on records and on a raster's time axis, as in a STAC Item.
DATETIME = "datetime"
START_DATETIME = "start_datetime"
END_DATETIME = "end_datetime"

# A row loses its table's active geometry name, so rows use STAC's name.
GEOMETRY = "geometry"

# CF attributes that name the classes or quality bits in a band's pixels.
FLAG_KEYS = ("flag_values", "flag_masks", "flag_meanings", "color_hints")

# CF attributes that tell how to decode a band. `nodata` is ODC's name for `_FillValue`.
PACKING_KEYS = (
    "scale_factor",
    "add_offset",
    "_FillValue",
    "nodata",
    "missing_value",
    "_Unsigned",
)
