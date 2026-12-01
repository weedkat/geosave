"""Network modules a chain composes: encoders, decoders, heads and whole models.

Each class is registered in `MODULES` under the name a configuration selects.

Examples:
    >>> from geosave.ml.torch.model.modules import DINOv3, DPT, SegmentationHead
"""

from geosave.ml.torch.model.modules.decoder.dpt import DPT
from geosave.ml.torch.model.modules.decoder.unet import Unet
from geosave.ml.torch.model.modules.encoder.clay import Clay, ClayTL
from geosave.ml.torch.model.modules.encoder.dinov3 import DINOv3, DINOv3Embedding
from geosave.ml.torch.model.modules.encoder.prithvi import Prithvi, PrithviTL
from geosave.ml.torch.model.modules.encoder.small_cnn import SmallCNN
from geosave.ml.torch.model.modules.head.classification import ClassificationHead
from geosave.ml.torch.model.modules.head.dense import DenseHead
from geosave.ml.torch.model.modules.head.regression import RegressionHead
from geosave.ml.torch.model.modules.head.segmentation import SegmentationHead
from geosave.ml.torch.model.modules.monolith.ibm_granite_biomass import (
    GraniteGeospatialBiomass,
)

__all__ = [
    "ClassificationHead",
    "Clay",
    "ClayTL",
    "DINOv3",
    "DINOv3Embedding",
    "DPT",
    "DenseHead",
    "GraniteGeospatialBiomass",
    "Prithvi",
    "PrithviTL",
    "RegressionHead",
    "SegmentationHead",
    "SmallCNN",
    "Unet",
]
