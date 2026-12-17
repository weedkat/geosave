"""Regression results and publication."""

import geopandas as gpd
import xarray as xr

from geosave.geodata.conventions import DEFAULT_ITEM_ID_TEMPLATE
from geosave.ml.pipeline.typing import PipelineOutput
from geosave.typing import URLPath


class RegressionOutput(PipelineOutput):
    """Estimated variables on the prediction grid."""

    estimates: xr.Dataset

    def publish(
        self,
        destination: URLPath,
        *,
        id_template: str = DEFAULT_ITEM_ID_TEMPLATE,
        overwrite: bool = False,
    ) -> gpd.GeoDataFrame:
        """Write one COG per variable and observation and return the STAC catalog.

        Args:
            destination: Folder for assets and `catalog.parquet`.
            id_template: Unique Item ID template, by default the start date.
            overwrite: Replace an existing catalog while retaining its assets.
        """
        from geosave.geodata.stac.raster.publish import publish_catalog

        assets = {
            str(name): self.estimates[[name]] for name in self.estimates.data_vars
        }
        return publish_catalog(
            assets, destination, id_template=id_template, overwrite=overwrite
        )
