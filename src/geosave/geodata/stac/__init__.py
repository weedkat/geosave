"""Discover, load and publish STAC Items as native xarray and STAC objects."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..products.stac import stamps as stamps
    from ..products.stac.load import (
        StacLoadOptions,
        group_native_bands,
        load_dataset,
        load_native,
    )
    from . import raster as raster
    from .catalog.table import concat_catalogs, create_catalog
    from .item import StacItem
    from .search.api import StacClient
    from .search.query import StacQuery
    from .search.table import StacTable

_LAZY = {
    "StacClient": ".search.api",
    "StacQuery": ".search.query",
    "StacTable": ".search.table",
    "create_catalog": ".catalog.table",
    "concat_catalogs": ".catalog.table",
    "StacLoadOptions": "..products.stac.load",
    "load_dataset": "..products.stac.load",
    "group_native_bands": "..products.stac.load",
    "load_native": "..products.stac.load",
    "StacItem": ".item",
}


def __getattr__(name: str) -> Any:
    if name == "raster":
        return import_module(".raster", __name__)
    if name == "stamps":
        return import_module("..products.stac.stamps", __name__)
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "stamps",
    "StacClient",
    "StacQuery",
    "StacTable",
    "create_catalog",
    "concat_catalogs",
    "StacLoadOptions",
    "load_dataset",
    "group_native_bands",
    "load_native",
    "StacItem",
    "raster",
]
