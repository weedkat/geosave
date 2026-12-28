"""Serve a local map with lazy RGB, class labels, fields and a COG catalog.

Run `uv run panel serve scripts/smoke_explorer.py`. Set GEOSAVE_PROOF_SIZE
to change the raster width and height in pixels (default 2048).
"""

import os
import weakref
from tempfile import TemporaryDirectory

import dask.array as da
import geopandas as gpd
import numpy as np
import panel as pn
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords
from shapely.geometry import Point, box

import geosave as gs
from geosave.geodata.viz.explore.layers.raster import RasterLayer


def create_explorer() -> gs.Explorer:
    """Build an offline Explorer with a temporary COG for catalog selection."""
    directory = TemporaryDirectory(prefix="geosave-holoviz-")
    size = int(os.environ.get("GEOSAVE_PROOF_SIZE", "2048"))
    grid = GeoBox.from_bbox(
        (-1000000, 5000000, -900000, 5100000), crs=3857, shape=(size, size), tight=True
    )
    indices = da.indices((size, size), chunks=(256, 256))
    y, x = indices[0], indices[1]
    raster = xr.Dataset(
        {
            "red": (("y", "x"), da.sin(x / 80) + 1),
            "green": (("y", "x"), da.cos(y / 90) + 1),
            "blue": (("y", "x"), (x + y) / size),
        },
        coords=xr_coords(grid),
    ).astype("float32")
    raster.gs.rgb = ("red", "green", "blue")

    raster = raster.assign_coords(time=np.datetime64("2024-01-01"))
    item = gs.stac.StacItem.from_da(
        raster.to_dataarray("band"),
        key="image",
        format_id="COG",
        save_to=directory.name,
    )
    catalog = gs.stac.create_catalog([item])
    catalog["quality"] = 90
    fields = gpd.GeoDataFrame(
        {"crop": ["rice", "palm"], "area": [2.0, 5.0]},
        geometry=[box(-990000, 5010000, -970000, 5030000), Point(-940000, 5060000)],
        crs=3857,
    )
    viewer = gs.Explorer(
        catalogs={"Imagery": catalog},
        tables={"Fields": fields},
        layers=[RasterLayer(raster, name="Lazy xarray")],
        basemap="None",
        height=430,
    )

    cover = (((x // 128) + (y // 128)) % 3).astype("uint8")
    labels = xr.DataArray(cover, dims=("y", "x"), coords=xr_coords(grid), name="cover")
    labels.gs.class_map = {0: "Water", 1: "Trees", 2: "Crops"}
    labels.gs.color_map = {0: "#419bdf", 1: "#397d49", 2: "#e49635"}
    classified = RasterLayer(labels, name="Land cover", alpha=0.8)
    classified.visible = False
    viewer.add(classified)

    weakref.finalize(viewer, directory.cleanup)
    if pn.state.served:
        pn.state.on_session_destroyed(lambda context: directory.cleanup())
    return viewer


if pn.state.served:
    create_explorer().servable()
