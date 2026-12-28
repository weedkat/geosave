"""GeoDataFrames and their rows.

                    Feature           STAC Item
    GeoDataFrame    rows.gs           rows.stac
                    GeoVector         GeoCatalog

    Series          row.gs            row.stac
                    GeoRecord         GeoItem

Both tables use the GeoParquet reader in io/geoparquet.py.
"""
