"""The predictor of semantic segmentation and change detection: a class per pixel."""

import numpy as np
import xarray as xr

from geosave.geodata.io.storage import Location
from geosave.geodata.sampling.layout import ChipMode
from geosave.geodata.sampling.merger import MergeWindow

from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.pipeline.prediction.torch.dense import DensePredictor

CLASS_VARIABLE = "class_id"


class SegmentationPredictor(DensePredictor):
    """Classify every pixel: each output pixel is its most probable class.

    ```text
    merged logits       (class, y, x) float32
      softmax           (class, y, x) probabilities
      argmax            (y, x) most probable class
      thresholds        a class below its minimum probability -> nodata
    prediction          Dataset class_id (y, x): uint8, nodata 255 (uint16, 65535 from 255 classes)
    ```

    Change detection trained as segmentation of change classes uses this
    predictor too.

    Args:
        model: The model chain; its last module returns one logit band per class.
        class_map: Class value mapped to class name, one per logit band, written
            as the class map's legend.
        color_map: Class value mapped to hex colour; None leaves colours to the palette.
        thresholds: Class value mapped to the minimum probability a pixel needs to
            keep that class, as threshold calibration finds them; None keeps every
            most probable class.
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
        >>> predictor = SegmentationPredictor(
        ...     model,
        ...     class_map={0: "water", 1: "trees", 2: "crops"},
        ...     thresholds={1: 0.6},
        ...     size=224,
        ...     overlap=0.25,
        ... )
        >>> predictor(temporal_samples).class_id.dims
        ('time', 'y', 'x')
    """

    def __init__(
        self,
        model: ModelChain,
        *,
        class_map: dict[int, str],
        color_map: dict[int, str] | None = None,
        thresholds: dict[int, float] | None = None,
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
        self.class_map = class_map
        self.color_map = color_map
        self.thresholds = thresholds

    def postprocess(self, logits: xr.DataArray) -> xr.Dataset:
        """Return one sample's class map from its merged `(class, y, x)` logits.

        Raises:
            ValueError: The model returns another number of logit bands than
                `class_map` has classes.
        """
        if logits.sizes["band"] != len(self.class_map):
            raise ValueError(
                f"the model returns {logits.sizes['band']} logit bands, "
                f"but class_map has {len(self.class_map)} classes"
            )

        dtype, nodata = np.uint8, 255
        if len(self.class_map) >= 255:
            dtype, nodata = np.uint16, 65535

        exponentials = xr.ufuncs.exp(logits - logits.max("band"))
        probabilities = exponentials / exponentials.sum("band")

        # The merger leaves NaN, never infinity, where no chip reached.
        keep = logits.notnull().all("band")
        classes = probabilities.argmax("band", skipna=False)
        confidence = probabilities.max("band")

        for value, threshold in (self.thresholds or {}).items():
            keep = keep & ~((classes == value) & (confidence < threshold))

        class_map = classes.where(keep, nodata).astype(dtype)
        class_map = class_map.gs.write_nodata(nodata)
        class_map = class_map.gs.write_flags(self.class_map, self.color_map)

        return class_map.to_dataset(name=CLASS_VARIABLE)
