"""Read and write a GeoDataFrame as one vector file.

GeoPandas handles GeoJSON, GeoPackage and GeoParquet. GeoPackage layers
preserve frame attributes. STAC Item tables use stac-geoparquet to write
Collection definitions alongside the rows.
"""

GEOJSON_SUFFIXES = (".geojson", ".json")
GEOPACKAGE_SUFFIXES = (".gpkg",)
GEOPARQUET_SUFFIXES = (".parquet", ".geoparquet")
