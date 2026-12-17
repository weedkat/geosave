"""A single import registers GeoSave on native xarray and pandas objects."""

import subprocess
import sys
from textwrap import dedent


def test_import_registers_native_accessors_without_loading_ml_or_visualization():
    # conftest has already imported GeoSave in the test runner.
    code = dedent("""
        import sys
        import geosave as gs

        heavy = {
            "torch", "lightning", "geosave.ml", "holoviews", "panel",
            "geosave.geodata.raster.features", "geosave.geodata.products",
            "pystac", "rustac", "odc.stac", "stac_geoparquet",
        }
        loaded = heavy.intersection(sys.modules)
        assert not loaded, loaded

        import geopandas as gpd
        import xarray as xr
        from shapely.geometry import box

        from geosave.geodata.raster.dataarray import GeoDataArray
        from geosave.geodata.raster.dataset import GeoDataset
        from geosave.geodata.raster.datatree import GeoDataTree
        from geosave.geodata.vector.catalog import GeoCatalog
        from geosave.geodata.vector.item import GeoItem
        from geosave.geodata.vector.record import GeoRecord
        from geosave.geodata.vector.vector import GeoVector

        band = xr.DataArray([[1]], dims=("y", "x"))
        dataset = band.to_dataset(name="red")
        tree = xr.DataTree.from_dict({"image": dataset})

        assert isinstance(band.gs, GeoDataArray)
        assert isinstance(dataset.gs, GeoDataset)
        assert isinstance(tree.gs, GeoDataTree)

        rows = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
        row = rows.iloc[0]

        assert isinstance(rows.gs, GeoVector)
        assert isinstance(row.gs, GeoRecord)
        assert isinstance(rows.stac, GeoCatalog)
        assert isinstance(row.stac, GeoItem)
        assert isinstance(rows.iloc[:0].gs, GeoVector)
        assert isinstance(rows.iloc[:0].stac, GeoCatalog)

        assert dir(gs) == sorted(gs.__all__)
        assert callable(gs.stac.StacTable)
        assert callable(gs.io.write_stac_geoparquet)
    """)

    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_typed_preserves_native_objects_and_infers_accessor_types():
    from typing import assert_type

    import geopandas as gpd
    import xarray as xr

    import geosave as gs
    from geosave.typing import DataArray, Dataset, DataTree, GeoDataFrame

    band = xr.DataArray([1], dims="x")
    scene = band.to_dataset(name="red")
    tree = xr.DataTree.from_dict({"image": scene})
    fields = gpd.GeoDataFrame()

    for obj in (band, scene, tree, fields):
        assert gs.typed(obj) is obj

    assert_type(gs.typed(band), DataArray)
    assert_type(gs.typed(scene), Dataset)
    assert_type(gs.typed(scene)["red"], DataArray)
    assert_type(gs.typed(tree), DataTree)
    assert_type(gs.typed(fields), GeoDataFrame)
