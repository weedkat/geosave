"""Cloud Optimized GeoTIFFs of a raster prediction, one file per variable and sample."""

from typing import cast

from upath import UPath

from geosave.geodata.core.conventions import TIME_COORDINATE
from geosave.geodata.io import storage, write_cog
from geosave.geodata.io.storage import Location
from geosave.ml.pipeline.typing import PredictedRaster

from .base import Publisher


class CogPublisher(Publisher[PredictedRaster]):
    """Write each variable of each temporal sample as one Cloud Optimized GeoTIFF.

    A file is `<destination>/<variable>_<YYYYMMDD>.tif`, dated by its sample's
    start; a timeless prediction writes `<destination>/<variable>.tif`.

    Args:
        overwrite: Replace files that already exist.

    Examples:
        >>> CogPublisher()(classes, "s3://bucket/kenya")
        [S3Path('s3://bucket/kenya/class_id_20240101.tif'), ...]
    """

    def __init__(self, *, overwrite: bool = False) -> None:
        self.overwrite = overwrite

    def __call__(
        self, prediction: PredictedRaster, destination: Location
    ) -> list[UPath]:
        """Write every variable of every sample.

        Args:
            prediction: The prediction `((time,) y, x)`.
            destination: Folder or URL prefix the files are written under.

        Returns:
            The written files, sample after sample.

        Raises:
            FileExistsError: A file exists and `overwrite` is false.
            ValueError: A variable cannot be written as a COG.
        """
        folder = storage.create_upath(destination)
        written: list[UPath] = []
        if TIME_COORDINATE not in prediction.dims:
            for name in prediction.data_vars:
                path = folder / f"{name}.tif"
                written.append(
                    cast(
                        "UPath",
                        write_cog(prediction[[name]], path, overwrite=self.overwrite),
                    )
                )
            return written

        for index in range(prediction.sizes[TIME_COORDINATE]):
            sample = prediction.isel({TIME_COORDINATE: index})
            date = sample[TIME_COORDINATE].dt.strftime("%Y%m%d").item()
            for name in sample.data_vars:
                path = folder / f"{name}_{date}.tif"
                written.append(
                    cast(
                        "UPath",
                        write_cog(sample[[name]], path, overwrite=self.overwrite),
                    )
                )
        return written
