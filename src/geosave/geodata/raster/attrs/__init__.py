"""Read and write related xarray attributes as one validated value.

Each group reads its own keys from a native attrs mapping. Accessors expose
groups such as `band.gs.flags` and `scene.gs.acdd`. Use the corresponding
`write_*` method where available, or `stamp_attrs` to replace a group.
xarray's `combine_attrs` policies govern joins.
"""

from .groups.base import AttrsGroup, Decoded, decode
from .stamp import AttrsObject, clear_attrs, stamp_attrs
from .groups.acdd import ACDD
from .groups.cf import CFDescription, CFFlags, CFPacking
from .groups.display import Display
from .groups.eo import EOBand
from .groups.stac import StacCollection, StacProperty

__all__ = [
    "ACDD",
    "AttrsGroup",
    "AttrsObject",
    "CFDescription",
    "CFFlags",
    "CFPacking",
    "Decoded",
    "Display",
    "EOBand",
    "StacCollection",
    "StacProperty",
    "clear_attrs",
    "decode",
    "stamp_attrs",
]
