"""Shared names for raster dimensions, observation periods and vector columns.

Raster accessors discover spatial axes through ODC. Time and geometry use
the same names as the corresponding STAC Item fields.
"""

# A DataArray stacks its bands on this dimension.
BAND_DIMENSION = "band"

# A time series has a time dimension. A single acquisition can carry a scalar.
TIME_COORDINATE = "time"

# Each observation can have its own endpoints or share a scalar pair.
START_DATETIME = "start_datetime"
END_DATETIME = "end_datetime"

# Nominal instant of a vector record, optionally within an observation period.
DATETIME = "datetime"

# Use a more specific template for multiple tiles or acquisitions per day.
DEFAULT_ITEM_ID_TEMPLATE = "{start:%Y%m%d}"

# A row loses its table's active geometry name, so rows use STAC's name.
GEOMETRY = "geometry"
