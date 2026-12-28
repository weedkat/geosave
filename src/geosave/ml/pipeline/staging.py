"""Stage raw acquisitions before preprocessing."""

import xarray as xr

from geosave.geodata.io import storage
from geosave.geodata.io.openers import open_raster_tree
from geosave.typing import URLPath


def stage_rasters(
    rasters: dict[str, xr.Dataset], staging_folder: URLPath
) -> dict[str, xr.Dataset]:
    """Write raw products to Zarr and reopen them lazily."""
    datasets = {}
    for name, raster in rasters.items():
        datasets[name] = raster.copy(deep=False)
        for band in datasets[name].data_vars.values():
            band.encoding = {}

    path = storage.create_upath(staging_folder) / "rasters.zarr"
    xr.DataTree.from_dict(datasets).gs.to_zarr(path)
    tree = open_raster_tree(path, chunks={})

    staged = {}
    for name, raster in rasters.items():
        dataset = tree.children[name].to_dataset(inherit=False)
        # Zarr may add a fill code. Restore the source metadata.
        for key, band in dataset.data_vars.items():
            source = raster[key]
            band.attrs = dict(source.attrs)
            band.encoding = dict(source.encoding)
        staged[name] = dataset

    return staged
