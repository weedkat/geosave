"""Raster pixels as a tensor, with their location and dates."""

from __future__ import annotations

import pandas as pd
import torch
from affine import Affine
from odc.geo import CRS
from odc.geo.geobox import GeoBox
from tensordict import TensorClass

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.typing import DataArray


class GeoTensor(TensorClass, cast_filter=lambda key, value: key == ("tensor",)):
    """Raster pixels for a model, with the location and dates of each item.

    Stack items with `torch.stack`. Items may lie on different grids and in
    different CRSs. Dtype casts apply only to the pixels.

    Arithmetic applies to every tensor field, including `transform` and `time`.
    Change pixels with `image.replace(tensor=image.tensor * 2)`.

    Attributes:
        tensor: Pixels shaped `(*batch, [time], [band], y, x)`.
        transform: Float64 pixel-to-world affine matrix, `(*batch, 3, 3)`.
        crs: Coordinate reference system, if known. A batch holds one per item.
        time: Int64 nanoseconds since the Unix epoch, if dated. `(*batch, time)`
            labels the time axis and `(*batch,)` dates pixels without one.
    """

    tensor: torch.Tensor
    transform: torch.Tensor
    crs: CRS | None
    time: torch.Tensor | None = None

    @classmethod
    def from_dataarray(cls, array: DataArray) -> GeoTensor:
        """Read one raster, as `array.gs.to_tensor()` does.

        Band names, attributes and other coordinates stay on the DataArray.

        Args:
            array: Raster on a grid, with its bands in the order the model expects.

        Returns:
            An unbatched GeoTensor with time first when present and the grid last.
        """
        grid = array.odc.geobox
        array = array.transpose(
            TIME_COORDINATE, ..., *array.odc.spatial_dims, missing_dims="ignore"
        )

        time = None
        if TIME_COORDINATE in array.coords:
            dates = array[TIME_COORDINATE].values.astype("datetime64[ns]")
            time = torch.tensor(dates.astype("int64"))

        transform = torch.tensor(grid.transform, dtype=torch.float64)
        return cls(
            # PyTorch cannot share read-only or reversed arrays.
            tensor=torch.from_numpy(array.values.copy()),
            transform=transform.reshape(3, 3),
            crs=grid.crs,
            time=time,
            batch_size=[],
        )

    def crop(self, *, top: int, left: int, height: int, width: int) -> GeoTensor:
        """Select a pixel window and move each item's grid to its new origin.

        Args:
            top: First row, counting from zero.
            left: First column, counting from zero.
            height: Number of rows.
            width: Number of columns.

        Returns:
            A view of the pixels with the original batch axes and dates.

        Raises:
            ValueError: The window is empty or extends outside the raster.
        """
        rows, cols = self.tensor.shape[-2:]
        if not (0 <= top < top + height <= rows and 0 <= left < left + width <= cols):
            raise ValueError("Crop must be a nonempty window inside the raster.")

        translation = self.transform.new_tensor([[1, 0, left], [0, 1, top], [0, 0, 1]])
        return self.replace(
            tensor=self.tensor[..., top : top + height, left : left + width],
            transform=self.transform @ translation,
        )

    @property
    def geobox(self) -> GeoBox:
        """Grid of one item, for `gs.wrap_raster(prediction, image.geobox)`."""
        if self.batch_size:
            raise ValueError("Select one batch item before reading its GeoBox.")

        height, width = self.tensor.shape[-2:]
        affine = Affine(*self.transform.flatten().tolist())
        return GeoBox((height, width), affine, self.crs)

    @property
    def centroid(self) -> torch.Tensor:
        """Float32 latitude and longitude in degrees, `(*batch, 2)`."""
        items = self.reshape(-1) if self.batch_size else [self]
        centres = []
        for item in items:
            grid = item.geobox
            if grid.crs is None:
                raise ValueError("A centroid requires a georeferenced grid.")
            centre = grid.extent.centroid.to_crs("EPSG:4326")
            longitude, latitude = centre.coords[0]
            centres.append((latitude, longitude))

        centroid = torch.tensor(centres, dtype=torch.float32, device=self.tensor.device)
        return centroid.reshape(*self.batch_size, 2)

    @property
    def year(self) -> torch.Tensor:
        """Calendar year of each frame, `(*batch, time)`."""
        if self.time is None:
            raise ValueError("The year requires acquisition dates.")

        dates = pd.Series(self.time.flatten().cpu().numpy().astype("M8[ns]")).dt
        year = torch.tensor(dates.year.to_numpy("int64"), device=self.time.device)
        return year.reshape(*self.batch_size, -1)

    @property
    def day_of_year(self) -> torch.Tensor:
        """Day of each frame, `(*batch, time)`, counting January 1 as day 1."""
        if self.time is None:
            raise ValueError("The day of year requires acquisition dates.")

        dates = pd.Series(self.time.flatten().cpu().numpy().astype("M8[ns]")).dt
        day_of_year = torch.tensor(
            dates.dayofyear.to_numpy("int64"), device=self.time.device
        )
        return day_of_year.reshape(*self.batch_size, -1)

    @property
    def week(self) -> torch.Tensor:
        """ISO week of each frame, `(*batch, time)`."""
        if self.time is None:
            raise ValueError("The week requires acquisition dates.")

        dates = pd.Series(self.time.flatten().cpu().numpy().astype("M8[ns]")).dt
        week = torch.tensor(
            dates.isocalendar().week.to_numpy("int64"), device=self.time.device
        )
        return week.reshape(*self.batch_size, -1)

    @property
    def hour(self) -> torch.Tensor:
        """Hour of each frame from 0 to 23, `(*batch, time)`."""
        if self.time is None:
            raise ValueError("The hour requires acquisition dates.")

        dates = pd.Series(self.time.flatten().cpu().numpy().astype("M8[ns]")).dt
        hour = torch.tensor(dates.hour.to_numpy("int64"), device=self.time.device)
        return hour.reshape(*self.batch_size, -1)
