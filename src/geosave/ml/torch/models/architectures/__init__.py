"""Complete networks registered for a prediction task."""

from .dense.ibm_granite_biomass import GraniteGeospatialBiomass
from .detection.faster_rcnn import FasterRCNN

__all__ = ["FasterRCNN", "GraniteGeospatialBiomass"]
