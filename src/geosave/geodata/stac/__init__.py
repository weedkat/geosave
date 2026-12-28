"""Build, discover and load STAC Items with PySTAC and xarray."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..vector.catalog import concat_catalogs, create_catalog
    from .item import StacItem
    from .load import StacLoadOptions, group_native_bands, load_dataset, load_native
    from .search.api import StacClient
    from .search.query import StacQuery
    from .search.table import StacTable

_LAZY = {
    "StacClient": ".search.api",
    "StacLoadOptions": ".load",
    "StacQuery": ".search.query",
    "StacTable": ".search.table",
    "create_catalog": "..vector.catalog",
    "concat_catalogs": "..vector.catalog",
    "load_dataset": ".load",
    "group_native_bands": ".load",
    "load_native": ".load",
    "StacItem": ".item",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "StacClient",
    "StacLoadOptions",
    "StacQuery",
    "StacTable",
    "create_catalog",
    "concat_catalogs",
    "load_dataset",
    "group_native_bands",
    "load_native",
    "StacItem",
]
