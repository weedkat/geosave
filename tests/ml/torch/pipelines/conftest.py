"""Real input rasters and CPU settings shared by the raster pipelines."""

from pathlib import Path

import xarray as xr

import geosave as gs

ASSETS = Path(__file__).parents[4] / "docs" / "assets"
RUN = {"device": "cpu", "dtype": "float32", "batch_size": 8}


def open_prepared() -> dict[str, xr.DataArray]:
    image = gs.open_raster(ASSETS / "training-image.tif").gs.mask_and_scale()
    return {"image": image.gs.to_array().astype("float32")}
