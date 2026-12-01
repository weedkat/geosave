"""The predictor of pixel-wise regression: quantities per pixel."""

import xarray as xr

from geosave.geodata.io.storage import Location
from geosave.geodata.sampling.layout import ChipMode
from geosave.geodata.sampling.merger import MergeWindow

from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.pipeline.prediction.torch.dense import DensePredictor


class RegressionPredictor(DensePredictor):
    """Predict quantities per pixel: each output pixel is the model's merged logits.

    ```text
    merged logits       (variable, y, x) float32
    prediction          Dataset <variable> (y, x) float32 per band, NaN where no chip reached
    ```

    Args:
        model: The model chain; its last module returns one band per variable.
        variables: Variable name of each output band, in band order, such as ["biomass"].
        units: Unit of each variable, in the same order; None writes none.
        size: Chip height and width in pixels.
        overlap: Pixels neighbouring chips share, or a fraction of `size` in [0, 1).
        mode: Edge policy, as in `DensePredictor`.
        constant_value: Fill of "constant" padding.
        window: Taper weighting overlapping logits.
        batch_size: Chips per model call.
        context: Model input names mapped to the context readers of each chip,
            names in `CONTEXT_READERS` such as `{"centroid": "centroid"}`;
            None reads no context.
        staging_folder: Folder to merge logits in as Zarr; None merges in memory.

    Examples:
        >>> predictor = RegressionPredictor(model, variables=["biomass"], units=["t/ha"], size=224)
        >>> predictor(temporal_samples).biomass.dims
        ('time', 'y', 'x')
    """

    def __init__(
        self,
        model: ModelChain,
        *,
        variables: list[str],
        units: list[str] | None = None,
        size: int,
        overlap: int | float = 0,
        mode: ChipMode = "reflect",
        constant_value: int | float = 0,
        window: MergeWindow = "boxcar",
        batch_size: int = 8,
        context: dict[str, str] | None = None,
        staging_folder: Location | None = None,
    ) -> None:
        super().__init__(
            model,
            size=size,
            overlap=overlap,
            mode=mode,
            constant_value=constant_value,
            window=window,
            batch_size=batch_size,
            context=context,
            staging_folder=staging_folder,
        )
        self.variables = variables
        self.units = units

    def postprocess(self, logits: xr.DataArray) -> xr.Dataset:
        """Return one float32 variable per band of one sample's merged logits.

        Raises:
            ValueError: The model returns another number of bands than `variables` names.
        """
        if logits.sizes["band"] != len(self.variables):
            raise ValueError(
                f"the model returns {logits.sizes['band']} bands, "
                f"but variables names {len(self.variables)}"
            )

        quantities = logits.assign_coords(band=self.variables).to_dataset("band")
        if self.units is None:
            return quantities

        for name, unit in zip(self.variables, self.units, strict=True):
            quantities[name] = quantities[name].assign_attrs(units=unit)

        return quantities
