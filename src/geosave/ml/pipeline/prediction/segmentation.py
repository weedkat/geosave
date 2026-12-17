"""Segmentation results and publication."""

from typing import Self

import dask.array as da
import geopandas as gpd
import numpy as np
import xarray as xr
from pydantic import model_validator

from geosave.geodata.conventions import DEFAULT_ITEM_ID_TEMPLATE
from geosave.ml.pipeline.typing import PipelineOutput
from geosave.typing import URLPath


def _resolve_thresholds(
    thresholds: float | dict[int, float] | None, class_map: dict[int, str]
) -> dict[int, float] | None:
    if thresholds is None:
        return None
    if isinstance(thresholds, dict):
        unknown = thresholds.keys() - class_map.keys()
        if unknown:
            raise ValueError(f"unknown class IDs in thresholds: {unknown}")
        values = {i: thresholds.get(i, 0.5) for i in class_map}
    else:
        values = dict.fromkeys(class_map, float(thresholds))

    for class_id, value in values.items():
        if not 0 <= value <= 1:
            raise ValueError(f"threshold for class {class_id} must be between 0 and 1")
    return values


class SegmentationOutput(PipelineOutput):
    """Merged class logits and the legend for interpreting their bands.

    Attributes:
        logits: Float32 scores shaped `(time, band, y, x)` or `(band, y, x)`.
        class_map: Class names by zero-based band position.
        nodata: Value for missing or low-confidence predictions.
        color_map: Optional colours by class ID.
        thresholds: Minimum winning probability, uniform or by class ID.
            Unlisted classes use 0.5. None disables filtering.
    """

    logits: xr.DataArray
    class_map: dict[int, str]
    nodata: int
    color_map: dict[int, str] | None = None
    thresholds: float | dict[int, float] | None = 0.5

    @model_validator(mode="after")
    def _check_bands(self) -> Self:
        bands = self.logits.sizes.get("band")
        if bands is None or bands != len(self.class_map):
            raise ValueError(
                f"the model returns {bands} logit bands, "
                f"but class_map has {len(self.class_map)} classes"
            )
        if set(self.class_map) != set(range(bands)):
            raise ValueError("class_map must use consecutive class IDs starting at 0")
        _resolve_thresholds(self.thresholds, self.class_map)
        return self

    @property
    def class_ids(self) -> xr.DataArray:
        """Return the winning class on each pixel with its legend and nodata."""
        confidence = self.confidence if self.thresholds is not None else None
        return self._class_ids(confidence)

    def _class_ids(self, confidence: xr.DataArray | None) -> xr.DataArray:
        dtype = np.result_type(
            np.min_scalar_type(len(self.class_map) - 1),
            np.min_scalar_type(self.nodata),
        )
        winners = self.logits.argmax("band", skipna=False)
        if self.thresholds is None:
            valid = self.logits.notnull().all("band")
        else:
            assert confidence is not None
            thresholds = _resolve_thresholds(self.thresholds, self.class_map)
            assert thresholds is not None
            cutoffs = np.array(
                [thresholds[i] for i in range(len(thresholds))], dtype=confidence.dtype
            )
            minimum = xr.apply_ufunc(
                cutoffs.take,
                winners,
                dask="parallelized",
                output_dtypes=[confidence.dtype],
            )
            valid = confidence >= minimum
        class_ids = winners.where(valid, self.nodata).astype(dtype)
        class_ids = class_ids.gs.write_nodata(self.nodata)
        class_ids = class_ids.gs.write_flags(self.class_map, self.color_map)
        return class_ids.rename("class_id")

    def _softmax_weights(self) -> xr.DataArray:
        shifted = self.logits - self.logits.max("band", skipna=False)
        return xr.ufuncs.exp(shifted)

    @property
    def probabilities(self) -> xr.DataArray:
        """Return softmax probabilities in class ID order."""
        weights = self._softmax_weights()
        probabilities = weights / weights.sum("band", skipna=False)
        bands = [f"probability_{i}" for i in range(len(self.class_map))]
        return probabilities.assign_coords(band=bands).rename("probabilities")

    @property
    def confidence(self) -> xr.DataArray:
        """Return the winning probability per pixel."""
        # Subtracting the maximum makes the winning weight exp(0) = 1.
        total = self._softmax_weights().sum("band", skipna=False)
        return (1.0 / total).rename("confidence")

    def publish(
        self,
        destination: URLPath,
        *,
        confidence: bool = False,
        probabilities: bool = False,
        id_template: str = DEFAULT_ITEM_ID_TEMPLATE,
        overwrite: bool = False,
    ) -> gpd.GeoDataFrame:
        """Write the class map and requested probability maps to a STAC catalog.

        Args:
            destination: Folder for assets and `catalog.parquet`.
            confidence: Include the winning probability in a separate COG.
            probabilities: Include a multiband COG in class ID order.
            id_template: Unique Item ID template, by default the start date.
            overwrite: Replace an existing catalog while retaining its assets.
        """
        from geosave.geodata.stac.raster.publish import publish_catalog

        scores = self.probabilities if probabilities else None
        winning = None
        if confidence or self.thresholds is not None:
            winning = (
                self.confidence if scores is None else scores.max("band", skipna=False)
            )

        assets = {"class_id": self._class_ids(winning).to_dataset(name="class_id")}
        if confidence and winning is not None:
            assets["confidence"] = winning.to_dataset(name="confidence")
        if scores is not None:
            assets["probabilities"] = scores.to_dataset(name="probabilities")

        return publish_catalog(
            assets, destination, id_template=id_template, overwrite=overwrite
        )


class ThresholdCalibrator:
    """Select a minimum winning probability for each segmentation class.

    Call `update` once per validation scene, then `compute` to maximize each
    class's IoU over all labelled pixels. A rejected correct prediction is a
    false negative. Only confidence histograms and target counts persist.

    Args:
        steps: Number of evenly spaced candidates including 0 and 1.

    Examples:
        >>> calibrator = ThresholdCalibrator()
        >>> calibrator.update(pipeline(rasters=image), target)
        >>> pipeline.thresholds = calibrator.compute()
    """

    def __init__(self, steps: int = 101) -> None:
        if steps < 2:
            raise ValueError("steps must be at least 2")
        self._thresholds = np.linspace(0, 1, steps)
        self.reset()

    def reset(self) -> None:
        """Discard accumulated scenes and their class legend."""
        self._class_map: dict[int, str] | None = None
        self._support = np.zeros(0, dtype=np.int64)
        self._correct = np.zeros((0, len(self._thresholds)), dtype=np.int64)
        self._predicted = np.zeros_like(self._correct)

    def update(self, output: SegmentationOutput, target: xr.DataArray) -> None:
        """Count unfiltered winners against aligned validation labels.

        Args:
            output: Merged predictions. Existing thresholds are ignored.
            target: Integer class IDs on the same grid, with output.nodata
                marking ignored labels. Masked predictions are excluded.
                A single date may omit the time axis.

        Raises:
            ValueError: Class legends, grids, dimensions or label codes disagree.
        """
        if self._class_map is not None and self._class_map != output.class_map:
            raise ValueError("All validation scenes must use the same class_map")
        if target.dtype.kind not in "iu":
            raise ValueError("target must contain integer class IDs")

        winners = output.logits.argmax("band", skipna=False)
        confidence = output.confidence
        if "time" not in target.dims and winners.sizes.get("time") == 1:
            winners = winners.isel(time=0, drop=True)
            confidence = confidence.isel(time=0, drop=True)

        if (
            set(target.dims) != set(winners.dims)
            or target.gs.geobox != winners.gs.geobox
        ):
            raise ValueError("target must match the prediction grid and dimensions")
        target, winners = xr.align(target, winners, join="exact")
        labels = da.asarray(target.transpose(*winners.dims).data)
        predicted = da.asarray(winners.data)
        scores = da.asarray(confidence.data)

        # Bin each winner at the highest cutoff it passes. Reserve one extra
        # bin for ignored pixels so all reductions retain known chunk sizes.
        classes = len(output.class_map)
        steps = len(self._thresholds)
        labelled = labels != output.nodata
        invalid = labelled & ((labels < 0) | (labels >= classes))
        valid = labelled & da.isfinite(scores)
        bins = da.digitize(scores, self._thresholds[1:].astype(scores.dtype))
        indices = predicted * steps + bins
        size = classes * steps

        def counts(mask: da.Array) -> da.Array:
            flat = da.where(mask, indices, size).ravel()
            return da.bincount(flat, minlength=size + 1)[:size].reshape(classes, steps)

        codes = da.where(valid & ~invalid, labels, classes).astype("int64")
        unknown, support, total, correct = da.compute(
            invalid.any(),
            da.bincount(codes.ravel(), minlength=classes + 1)[:classes],
            counts(valid),
            counts(valid & (predicted == labels)),
        )
        if unknown:
            raise ValueError("target contains class IDs outside class_map and nodata")

        if self._class_map is None:
            self._class_map = output.class_map.copy()
            self._support = support
            self._predicted = total
            self._correct = correct
        else:
            self._support += support
            self._predicted += total
            self._correct += correct

    @property
    def scores(self) -> xr.DataArray:
        """Return validation IoU by class ID and candidate threshold."""
        if self._class_map is None:
            raise ValueError("Call update before computing thresholds")

        # All bins above a cutoff also pass it.
        tp = self._correct[:, ::-1].cumsum(axis=1)[:, ::-1]
        predicted = self._predicted[:, ::-1].cumsum(axis=1)[:, ::-1]
        union = self._support[:, None] + predicted - tp
        iou = np.full(union.shape, np.nan)
        np.divide(tp, union, out=iou, where=union > 0)
        return xr.DataArray(
            iou,
            dims=("class_id", "threshold"),
            coords={
                "class_id": np.arange(len(self._support)),
                "threshold": self._thresholds,
            },
            name="iou",
        )

    def compute(self) -> dict[int, float]:
        """Return the lowest IoU-maximizing cutoff, or 0.5 for absent classes."""
        best = self.scores.argmax("threshold", skipna=False).values
        return {
            i: float(self._thresholds[index]) if self._support[i] else 0.5
            for i, index in enumerate(best)
        }
