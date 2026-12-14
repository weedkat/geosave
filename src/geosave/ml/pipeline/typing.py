"""The rasters, prediction and metadata exchanged by pipeline stages."""

from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import xarray as xr

from geosave.typing import NamedRasters


@dataclass(frozen=True)
class PipelineData:
    """Carry named inputs through preprocessing and the prediction to publication.

    Attributes:
        rasters: Names mapped to native Datasets or DataArrays: ingested
            observations, then the model arrays and auxiliary rasters such as
            boolean masks produced by preprocessing.
        metadata: Run information: the input region and the published catalog.
            Raster coordinates, grid and per-band metadata live on xarray objects.
        prediction: A Dataset for pixel predictions or a GeoDataFrame for
            features such as classified areas and detected objects. None
            before prediction.
    """

    rasters: NamedRasters = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    prediction: xr.Dataset | gpd.GeoDataFrame | None = None
