from __future__ import annotations

from datetime import UTC, datetime

import pystac

import geosave as gs
from tests.geodata.conftest import build_raster, raster_item


def entry(collection: str | None = "optical"):
    item = pystac.Item(
        "one",
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        [0, 0, 1, 1],
        datetime(2025, 1, 1, tzinfo=UTC),
        {},
        collection=collection,
    )
    item.add_asset(
        "red", pystac.Asset("/tmp/red.tif", media_type=pystac.MediaType.GEOTIFF)
    )
    return item


def create_native_item(tmp_path, name="scene"):
    source = build_raster(times=1).isel(time=0)
    saved = gs.io.write_cog(source, tmp_path / f"{name}.tif")
    item = raster_item(
        {"reflectance": (saved, source)},
        id=name,
        input_datetime=datetime(2025, 6, 1, tzinfo=UTC),
        properties={"eo:cloud_cover": 12.5, "provider:quality": "good"},
    )
    item.add_asset(
        "thumbnail",
        pystac.Asset(
            "https://example.com/thumb.jpg",
            media_type=pystac.MediaType.JPEG,
            roles=["thumbnail"],
        ),
    )
    return item, source
