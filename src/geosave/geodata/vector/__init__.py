"""The `gs` and `stac` accessors for GeoDataFrames and their rows.

vector.py   GeoVector    rows.gs     place, date, rasterize and write features
record.py   GeoRecord    row.gs      date and place one row
catalog.py  GeoCatalog   rows.stac   convert, load and publish Item tables
item.py     GeoItem      row.stac    convert a row to a native STAC Item
transform/  rasterization and zonal statistics
rules/      validation of vectors and Item tables
utils/      parsing support for observation times
io/         physical vector file formats, including STAC GeoParquet
"""
