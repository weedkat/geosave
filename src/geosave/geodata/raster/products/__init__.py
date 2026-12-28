"""Load raster products with provider-specific band names and metadata."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .base import RasterProduct

if TYPE_CHECKING:
    from .hls.l30 import HLSL30
    from .hls.s30 import HLSS30
    from .sentinel.s1_rtc import Sentinel1RTC
    from .sentinel.s2_l2a import Sentinel2L2A
    from .stac import Provider, StacProduct

_LAZY = {
    "Provider": ".stac",
    "StacProduct": ".stac",
    "HLSL30": ".hls.l30",
    "HLSS30": ".hls.s30",
    "Sentinel1RTC": ".sentinel.s1_rtc",
    "Sentinel2L2A": ".sentinel.s2_l2a",
}


def __getattr__(name: str) -> Any:
    """Keep STAC readers out of SDK and supplied-only products."""
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY[name], __name__), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "Provider",
    "RasterProduct",
    "StacProduct",
    "HLSL30",
    "HLSS30",
    "Sentinel1RTC",
    "Sentinel2L2A",
]
