"""Load raster products with provider-specific band names and metadata."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .base import RasterProduct

if TYPE_CHECKING:
    from .stac.base import StacProduct, StacProvider
    from .stac.hls.l30 import HLSL30
    from .stac.hls.s30 import HLSS30
    from .stac.sentinel.s1_rtc import Sentinel1RTC
    from .stac.sentinel.s2_l2a import Provider as Sentinel2Provider
    from .stac.sentinel.s2_l2a import Sentinel2L2A

_LAZY = {
    "StacProduct": (".stac.base", "StacProduct"),
    "StacProvider": (".stac.base", "StacProvider"),
    "HLSL30": (".stac.hls.l30", "HLSL30"),
    "HLSS30": (".stac.hls.s30", "HLSS30"),
    "Sentinel1RTC": (".stac.sentinel.s1_rtc", "Sentinel1RTC"),
    "Sentinel2Provider": (".stac.sentinel.s2_l2a", "Provider"),
    "Sentinel2L2A": (".stac.sentinel.s2_l2a", "Sentinel2L2A"),
}


def __getattr__(name: str) -> Any:
    """Keep STAC readers out of SDK and supplied-only products."""
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, member = _LAZY[name]
    return getattr(import_module(module, __name__), member)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "RasterProduct",
    "StacProduct",
    "StacProvider",
    "HLSL30",
    "HLSS30",
    "Sentinel1RTC",
    "Sentinel2L2A",
    "Sentinel2Provider",
]
