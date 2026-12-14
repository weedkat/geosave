"""STAC metadata on the Dataset and its property coordinates."""

from __future__ import annotations

import xarray as xr

from geosave.geodata.raster import attrs


def test_stac_metadata_leaves_a_native_collection_attribute_alone() -> None:
    scene = xr.Dataset(attrs={"collection": "landsat"})
    extensions = ["https://stac-extensions.github.io/eo/v1.1.0/schema.json"]

    stamped = attrs.stamp_attrs(scene, attrs.StacCollection(extensions=extensions))
    stamped = stamped.assign_coords(
        platform=((), "landsat-9", {"stac_property": "platform"})
    )

    assert stamped.attrs["collection"] == "landsat"
    assert stamped.gs.stac_collection is None
    assert stamped.gs.stac_extensions == extensions
    assert stamped.gs.read_stac_properties() == {"platform": "landsat-9"}
