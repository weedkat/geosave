"""A pinned pair of raster layers on a shared map."""

import param


class Comparison(param.Parameterized):
    """Keep both sides fixed while the active layer and its settings change."""

    rasters = param.Dict(default={}, precedence=-1)
    pair = param.Tuple(default=None, length=2, allow_None=True)
    position = param.Integer(default=50, bounds=(0, 100), label="Divider (%)")

    @param.depends("rasters", watch=True)
    def _check_pair(self) -> None:
        """Leave comparison when a side is hidden or removed."""
        if self.pair and any(layer not in self.rasters.values() for layer in self.pair):
            self.clear()

    def clear(self) -> None:
        """Show all visible layers again."""
        self.pair = None
