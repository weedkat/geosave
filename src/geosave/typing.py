"""Types for hints: native objects with GeoSave's accessors, and storage locations.

Examples:
    >>> from geosave.typing import Dataset, Location
    >>> def save_ndvi(scene: Dataset, destination: Location) -> None: ...
"""

from geosave.geodata.io.storage import Location, StorageOptions
from geosave.geodata.typing import DataArray, Dataset, DataTree, GeoDataFrame

__all__ = [
    "DataArray",
    "DataTree",
    "Dataset",
    "GeoDataFrame",
    "Location",
    "StorageOptions",
]
