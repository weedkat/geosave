"""Select per-class confidence thresholds from pooled segmentation counts."""

from collections.abc import Callable

import numpy as np
from scipy.special import softmax

CalibrationMetric = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def iou(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """Return intersection over union from true positives, false positives and false negatives."""
    return tp / np.maximum(tp + fp + fn, 1)


def f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """Return F1 from true positives, false positives and false negatives."""
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


class ThresholdCalibrator:
    """Pool pixel counts across scenes and choose a cutoff for each class.

    Args:
        num_classes: Number of logit bands, ordered by zero-based class ID.
        ignore_index: Target class ID to exclude.
        steps: Number of evenly spaced cutoffs including zero and one.

    Examples:
        >>> calibrator = ThresholdCalibrator(num_classes=3, ignore_index=255)
        >>> calibrator.update(logits, target)
        >>> pipeline.thresholds = calibrator.compute(metric=f1)
    """

    def __init__(self, num_classes: int, ignore_index: int, steps: int = 101) -> None:
        if steps < 2:
            raise ValueError("steps must be at least 2")

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.thresholds = np.linspace(0, 1, steps)
        self.tp = np.zeros((num_classes, steps), dtype=np.int64)
        self.fp = np.zeros_like(self.tp)
        self.fn = np.zeros_like(self.tp)

    def update(self, logits: np.ndarray, target: np.ndarray) -> None:
        """Count predictions for one scene or non-overlapping block.

        Args:
            logits: Class scores with the class axis first, typically (C, H, W).
            target: Aligned integer class IDs, typically (H, W).
        """
        if logits.shape != (self.num_classes, *target.shape):
            raise ValueError("Expected one logit band per class on the target grid")

        probabilities = softmax(logits, axis=0)
        confidence = probabilities.max(axis=0)
        class_ids = probabilities.argmax(axis=0)

        valid_mask = (target != self.ignore_index) & np.isfinite(confidence)
        target = target[valid_mask]
        confidence = confidence[valid_mask]
        class_ids = class_ids[valid_mask]
        if (
            target.dtype.kind not in "iu"
            or ((target < 0) | (target >= self.num_classes)).any()
        ):
            raise ValueError("target must contain integer class IDs or ignore_index")

        thresholds = self.thresholds.astype(confidence.dtype)
        for class_id in range(self.num_classes):
            target_mask = target == class_id
            prediction_mask = class_ids == class_id

            for index, threshold in enumerate(thresholds):
                confident_mask = prediction_mask & (confidence >= threshold)
                self.tp[class_id, index] += np.count_nonzero(
                    confident_mask & target_mask
                )
                self.fp[class_id, index] += np.count_nonzero(
                    confident_mask & ~target_mask
                )
                self.fn[class_id, index] += np.count_nonzero(
                    ~confident_mask & target_mask
                )

    def compute(self, metric: CalibrationMetric = iou) -> dict[int, float]:
        """Choose the lowest maximizing cutoff, or 0.5 for absent classes.

        Args:
            metric: Function scoring TP, FP and FN counts by class and cutoff.
        """
        scores = metric(self.tp, self.fp, self.fn)
        best_indices = scores.argmax(axis=1)
        thresholds_by_class = {}
        for class_id, index in enumerate(best_indices):
            if self.tp[class_id, index] + self.fn[class_id, index] == 0:
                thresholds_by_class[class_id] = 0.5
            else:
                thresholds_by_class[class_id] = float(self.thresholds[index])
        return thresholds_by_class
