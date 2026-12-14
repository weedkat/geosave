"""Cloud Optimized GeoTIFFs of a raster prediction, one STAC Item per temporal sample."""

from dataclasses import replace
from uuid import uuid4

import xarray as xr

from geosave.geodata.conventions import DEFAULT_ITEM_ID_TEMPLATE, TIME_COORDINATE
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import URLPath

from .base import Publisher


class CogPublisher(Publisher):
    """Publish each temporal sample as one STAC Item with a COG per variable.

    ```text
    <destination>/
    ├── assets/<version>/<item id>/<variable>.tif
    └── catalog.parquet
    ```

    Each run writes fresh COGs and publishes
    the catalog last. Reopen it with `gs.open_vector` to follow the asset links.

    Args:
        id_template: `GeoRegion.format` template for unique Item IDs. The
            default uses the start date. For several observations per day
            include the time, for example `"{start:%Y%m%dT%H%M%S}"`.
        overwrite: Replace an existing catalog while retaining its COGs.

    Examples:
        >>> catalog = CogPublisher()(data, destination="s3://bucket/kenya").metadata["catalog"]
        >>> catalog.id.tolist()
        ['20240101', '20240201']
        >>> catalog.stac.explore()
    """

    def __init__(
        self, *, id_template: str = DEFAULT_ITEM_ID_TEMPLATE, overwrite: bool = False
    ) -> None:
        self.id_template = id_template
        self.overwrite = overwrite

    def __call__(self, data: PipelineData, *, destination: URLPath) -> PipelineData:
        """Write every sample as an Item and the Items as a catalog.

        Args:
            data: `prediction`: `(time, y, x)` as a Dataset, with each
                sample's `start_datetime` and `end_datetime`.
            destination: Folder or URL prefix the files are written under.

        Returns:
            The data with `metadata["catalog"]`: the written Items, one row
            per sample.

        Raises:
            TypeError: The prediction is a vector table.
            FileExistsError: A catalog exists and `overwrite` is false.
            ValueError: The data holds no prediction, the prediction has no
                time, Item IDs repeat, or a variable cannot be written as a COG.
        """
        prediction = data.prediction
        if prediction is None:
            raise ValueError("no prediction to publish; run a predictor first")
        if not isinstance(prediction, xr.Dataset):
            raise TypeError(
                "CogPublisher requires a raster Dataset. Write vector predictions "
                "with prediction.gs.to_geoparquet(path)."
            )

        from geosave.geodata.stac.catalog.table import create_catalog
        from geosave.geodata.stac.raster.publish import prepare_items, write_assets
        from geosave.geodata.vector.io.stac_geoparquet import stage_catalog

        if TIME_COORDINATE not in prediction.dims:
            raise ValueError("The prediction has no time dimension")

        root = create_upath(destination)
        assets = {str(name): prediction[[name]] for name in prediction.data_vars}
        items, files = prepare_items(
            assets, root / "assets" / uuid4().hex, id_template=self.id_template
        )
        catalog = create_catalog(items)
        # Keep the previous catalog and its files usable until every COG is ready.
        with stage_catalog(catalog, root / "catalog.parquet", overwrite=self.overwrite):
            write_assets(files)

        return replace(data, metadata={**data.metadata, "catalog": catalog})
