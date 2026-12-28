"""Rename keys in a mapping of rasters."""

from geosave.typing import NamedRasters

from .base import RasterStep


class Rename(RasterStep):
    """Rename raster keys without changing the rasters or their order.

    Args:
        mapping: Existing keys mapped to their new names, for example
            `{"s2": "optical", "s1": "radar"}`. All changes apply together.

    Raises:
        ValueError: The mapping is empty or two keys have the same destination.
    """

    def __init__(self, *, mapping: dict[str, str]) -> None:
        if not mapping or len(set(mapping.values())) != len(mapping):
            raise ValueError("Supply a unique destination for each raster.")
        self.mapping = mapping

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Return the renamed mapping, rejecting missing keys and collisions."""
        for source, destination in self.mapping.items():
            if source not in rasters:
                raise KeyError(source)
            if destination in rasters and destination not in self.mapping:
                raise ValueError(f"Raster {destination!r} already exists.")

        return {
            self.mapping.get(name, name): raster for name, raster in rasters.items()
        }
