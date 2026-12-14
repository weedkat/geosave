"""The predictor of pixel-wise regression: quantities per pixel."""

import xarray as xr

from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.ml.pipeline.prediction.torch.dense import DensePredictor


class RegressionPredictor(DensePredictor):
    """Predict quantities per pixel.

    ```text
    input      data.rasters: named model arrays
    estimates  (variable, y, x) per temporal sample, merged as in DensePredictor
    output     data.prediction: one float32 variable per band ((time,) y, x) at the root
    ```

    Args:
        variables: Name of each output band, in band order, such as ["biomass"].
        chipping: Chip size, overlap, edge policy and merge window.
        sampling: Temporal buckets and samples of dated inputs; None keeps
            `Sampling`'s defaults, as timeless inputs need.
        units: One unit per variable, in band order. Repeat a shared unit
            for each variable. None leaves units unspecified.
        invalid_mask: Name of a boolean raster. Pixels flagged in every
            selected observation receive NaN. None disables masking.

    Raises:
        TypeError: `units` is a single string.
        ValueError: Variable names are missing or repeated, or the number
            of units differs from the number of variables.

    Examples:
        >>> predictor = RegressionPredictor(["biomass"], gs.Chipping(224), gs.Sampling("YS"))
        >>> pipeline = Pipeline(model, predictor, preprocessor=preprocessor)
    """

    _merge_folder = "estimates"

    def __init__(
        self,
        variables: list[str],
        chipping: Chipping,
        sampling: Sampling | None = None,
        *,
        units: list[str] | None = None,
        invalid_mask: str | None = None,
    ) -> None:
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("regression needs one distinct name per variable")
        if isinstance(units, str):
            raise TypeError("units must be a list with one entry per variable")
        if units is not None and len(units) != len(variables):
            raise ValueError("units must have one entry per variable")

        super().__init__(chipping, sampling, invalid_mask=invalid_mask)

        self.variables = variables
        self.units = units

    def postprocess(self, estimates: xr.DataArray) -> xr.Dataset:
        """Name each band of the merged estimates and attach its unit.

        Raises:
            ValueError: The number of bands differs from the number of variables.
        """
        if estimates.sizes["band"] != len(self.variables):
            raise ValueError(
                f"the model returns {estimates.sizes['band']} bands, "
                f"but the predictor names {len(self.variables)} variables"
            )

        quantities = estimates.assign_coords(band=self.variables).to_dataset("band")

        if self.units is None:
            return quantities

        for name, unit in zip(self.variables, self.units, strict=True):
            quantities[name] = quantities[name].assign_attrs(units=unit)

        return quantities
