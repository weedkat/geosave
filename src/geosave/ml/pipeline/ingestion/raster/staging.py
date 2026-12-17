"""Stage raw acquisitions before preprocessing."""

import xarray as xr

from geosave.geodata.io.openers import open_raster_tree
from geosave.geodata.raster.transform.packing import storage_encoding
from geosave.geodata.utils import storage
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
        # Zarr may add a fill code. Preserve the source metadata and write precision.
        for key, band in dataset.data_vars.items():
            source = raster[key]
            band.attrs = source.attrs
            band.encoding.update(storage_encoding(source))
        staged[name] = dataset

    return staged
