"""Exceptions and warnings GeoSave raises, for callers that handle them separately.

Examples:
    >>> from geosave.errors import RasterValidationError
    >>> try:
    ...     scene.gs.validate()
    ... except RasterValidationError as error:
    ...     print(error.variable)
"""

from geosave.geodata.errors import (
    CollectionNotFoundError,
    RasterValidationError,
    VectorValidationError,
)
from geosave.geodata.warnings import GeoSaveWarning, UnreadMaskWarning

__all__ = [
    "CollectionNotFoundError",
    "GeoSaveWarning",
    "RasterValidationError",
    "UnreadMaskWarning",
    "VectorValidationError",
]
