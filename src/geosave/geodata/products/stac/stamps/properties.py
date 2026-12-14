"""Move Item properties loaded by ODC onto the output timeline."""

from collections.abc import Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig
from odc.stac.model import MDParseConfig

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.raster import attrs


def stamp_properties(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Mark loaded property variables as coordinates with their original STAC key.

    ODC groups the values with the pixels. A request such as
    `{"key": "eo:cloud_cover", "name": "cloud"}` keeps the coordinate
    named `cloud` and the STAC key `eo:cloud_cover`.

    Args:
        ds: Dataset returned by ODC.
        items: Source Items in load order.
        stac_cfg: ODC configuration including the `with_properties` requests.
            `load_dataset` supplies this automatically.

    Returns:
        Dataset with the selected property variables promoted to coordinates.
        Coordinates already handled by an earlier stamp keep their meaning.
    """
    if not stac_cfg or not items:
        return ds

    config = MDParseConfig.from_dict(stac_cfg, items[0].collection_id)
    coordinates = {}
    for request in config.with_props:
        name = request.output_name
        if name not in ds.data_vars or ds[name].dims != (TIME_COORDINATE,):
            continue

        marker = attrs.StacProperty(name=request.key)
        coordinates[name] = attrs.stamp_attrs(ds[name].variable, marker)

    return ds.assign_coords(coordinates)
