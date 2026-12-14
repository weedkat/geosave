"""The predictor of semantic segmentation and change detection: a class per pixel."""

import numpy as np
import xarray as xr

from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.ml.pipeline.prediction.torch.dense import DensePredictor

CLASS_VARIABLE = "class_id"


class SegmentationPredictor(DensePredictor):
    """Classify every pixel; also change detection trained as change classes.

    ```text
    input     data.rasters: named model arrays
    logits    (class, y, x) per temporal sample, merged as in DensePredictor
    output    data.prediction: class_id ((time,) y, x) in the result Dataset, in the smallest
              integer type holding every class and nodata; legend from class_map
    ```

    A pixel takes its most probable class, or nodata when that class's
    probability is below its threshold or no chip weight reached it.

    Args:
        class_map: Class value to name, one per logit band: logit band `i`
            is class value `i`.
        chipping: Chip size, overlap, edge policy and merge window.
        sampling: Temporal buckets and samples of dated inputs; None keeps
            `Sampling`'s defaults, as timeless inputs need.
        nodata: Value of pixels without a class, as the targets mark them; never a class value.
        color_map: Class ID to hex colour. Unlisted classes use the palette.
        thresholds: Class ID to the minimum probability in [0, 1] that keeps it.
            Unlisted classes have no threshold.
        invalid_mask: Name of a boolean raster. Pixels flagged in every
            selected observation receive nodata. None disables masking.

    Raises:
        ValueError: The class IDs are empty, nonconsecutive or include `nodata`,
            a colour or threshold names an unknown class, or a threshold is
            outside [0, 1].

    Examples:
        >>> predictor = SegmentationPredictor(
        ...     {0: "water", 1: "trees"},
        ...     gs.Chipping(224, overlap=0.25, window="hann"),
        ...     gs.Sampling("MS"),
        ...     nodata=255,
        ... )
        >>> pipeline = Pipeline(model, predictor, preprocessor=preprocessor)
    """

    _merge_folder = "logits"

    def __init__(
        self,
        class_map: dict[int, str],
        chipping: Chipping,
        sampling: Sampling | None = None,
        *,
        nodata: int,
        color_map: dict[int, str] | None = None,
        thresholds: dict[int, float] | None = None,
        invalid_mask: str | None = None,
    ) -> None:
        if not class_map:
            raise ValueError("class_map must contain at least one class")
        if set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map keys must be consecutive class values starting at 0"
            )

        if nodata in class_map:
            raise ValueError(f"nodata {nodata} is a class value of class_map")

        for class_id in color_map or {}:
            if class_id not in class_map:
                raise ValueError(f"unknown class ID {class_id} in color_map")

        for class_id, threshold in (thresholds or {}).items():
            if class_id not in class_map:
                raise ValueError(f"unknown class ID {class_id} in thresholds")
            if not 0 <= threshold <= 1:
                raise ValueError(
                    f"threshold for class {class_id} must be in [0, 1], got {threshold}"
                )

        super().__init__(chipping, sampling, invalid_mask=invalid_mask)

        self.class_map = class_map
        self.nodata = nodata
        self.color_map = color_map
        self.thresholds = thresholds

    def postprocess(self, logits: xr.DataArray) -> xr.Dataset:
        """Return one sample's predicted class IDs from its merged `(class, y, x)` logits.

        Raises:
            ValueError: The model returns another number of logit bands than
                `class_map` has classes.
        """
        if logits.sizes["band"] != len(self.class_map):
            raise ValueError(
                f"the model returns {logits.sizes['band']} logit bands, "
                f"but class_map has {len(self.class_map)} classes"
            )

        dtype = np.result_type(
            np.min_scalar_type(len(self.class_map) - 1),
            np.min_scalar_type(self.nodata),
        )

        exponentials = xr.ufuncs.exp(logits - logits.max("band"))
        probabilities = exponentials / exponentials.sum("band")

        # The merger leaves NaN, never infinity, where no chip reached.
        keep = logits.notnull().all("band")
        winning_ids = probabilities.argmax("band", skipna=False)
        confidence = probabilities.max("band")

        for value, threshold in (self.thresholds or {}).items():
            keep = keep & ~((winning_ids == value) & (confidence < threshold))

        class_ids = winning_ids.where(keep, self.nodata).astype(dtype)
        class_ids = class_ids.gs.write_nodata(self.nodata)
        class_ids = class_ids.gs.write_flags(self.class_map, self.color_map)

        return class_ids.to_dataset(name=CLASS_VARIABLE)
