"""Importing geosave registers the accessors on the native classes."""


def test_native_containers_dispatch_in_a_fresh_process():
    import subprocess
    import sys
    from textwrap import dedent

    code = dedent("""
        from datetime import UTC, datetime
        import geopandas as gpd
        import numpy as np
        import pystac
        import xarray as xr
        from shapely.geometry import box, mapping
        import geosave as gs
        from geosave.geodata.core.raster.dataarray import GeoDataArray
        from geosave.geodata.core.raster.dataset import GeoDataset
        from geosave.geodata.core.raster.datatree import GeoDataTree
        from geosave.geodata.core.vector.catalog import GeoCatalog
        from geosave.geodata.core.vector.item import GeoItem
        from geosave.geodata.core.vector.record import GeoRecord
        from geosave.geodata.core.vector.vector import GeoVector

        band = xr.DataArray(np.zeros((2, 2)), dims=("y", "x"))
        dataset = band.to_dataset(name="red")
        tree = xr.DataTree.from_dict({"image": dataset})
        vector = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
        item = pystac.Item(id="image", geometry=mapping(box(0, 0, 1, 1)),
                          bbox=[0, 0, 1, 1], datetime=datetime(2024, 1, 1, tzinfo=UTC),
                          properties={}, collection="image")
        item.add_asset("image", pystac.Asset(href="/data/image.tif"))
        catalog = gs.stac.create_catalog([item])
        for value, accessor in [(band, GeoDataArray), (dataset, GeoDataset),
                                (tree, GeoDataTree), (vector, GeoVector),
                                (catalog, GeoVector),
                                (catalog.iloc[0], GeoRecord)]:
            assert type(value.gs) is accessor
        # Every vector has `stac`; its operations validate the Item columns.
        assert type(vector.stac) is GeoCatalog
        assert type(catalog.stac) is GeoCatalog
        assert type(catalog.iloc[0].stac) is GeoItem
        assert isinstance(catalog, gpd.GeoDataFrame)
        assert type(catalog.iloc[:0].stac) is GeoCatalog
        assert type(vector.iloc[:0].gs) is GeoVector
    """)
    subprocess.run([sys.executable, "-c", code], check=True)
