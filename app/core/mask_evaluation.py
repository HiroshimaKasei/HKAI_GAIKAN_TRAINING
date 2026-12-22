"""Does the model look at the right place?

For every final-test NG picture with a mask, the strongest point of the stored anomaly map is
compared with the masked defect.  Nothing is computed by a model and nothing is changed: masks can
be painted before or after training.  These numbers describe the final test only; they are never
used to choose a threshold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.mask_store import list_masks, matching_masks, read_mask
from app.models.prediction_result import PredictionResult

# The strongest point may lie this far outside the painted area (part of the longer picture side):
# maps are coarser than pictures, and nobody paints an edge exactly.
TOLERANCE = 0.02
# Maps are reduced to this size for the pixel AUROC, which compares every pixel with every other.
MAXIMUM_SIDE = 256


@dataclass(frozen=True, slots=True)
class LocationResult:
    """How many painted defects the model points at."""

    defects: int = 0  # final-test NG pictures
    masked: int = 0  # of these, with a usable mask
    hits: int = 0  # of these, strongest point on the defect
    pixel_auroc: float | None = None
    missed: tuple[str, ...] = ()  # file names of the pictures without a hit


def _shrink(values: np.ndarray, *, mask: bool) -> np.ndarray:
    import cv2

    factor = MAXIMUM_SIDE / max(values.shape)
    if factor >= 1:
        return values
    size = (max(round(values.shape[1] * factor), 1), max(round(values.shape[0] * factor), 1))
    if mask:
        # Any masked pixel counts, so that a thin scratch does not disappear.
        return cv2.resize(values.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    return cv2.resize(values.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def points_at_defect(anomaly_map: np.ndarray, valid: np.ndarray, mask: np.ndarray) -> bool:
    """Return whether the strongest valid point lies on the mask or just beside it."""
    values = np.where(valid & np.isfinite(anomaly_map), anomaly_map, -np.inf)
    row, column = np.unravel_index(int(np.argmax(values)), values.shape)
    margin = max(round(max(values.shape) * TOLERANCE), 1)
    top, left = max(row - margin, 0), max(column - margin, 0)
    return bool(mask[top : row + margin + 1, left : column + margin + 1].any())


def area_under_curve(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Return the AUROC with tied scores counted half; ``None`` unless both classes are there."""
    positives = int(labels.sum())
    negatives = labels.size - positives
    if not positives or not negatives:
        return None
    _values, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2)[inverse]
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def evaluate_location(
    predictions: Iterable[PredictionResult],
    masks_folder: Path | None,
    to_map_space: Callable[[np.ndarray], np.ndarray],
    cancelled: Callable[[], bool] = lambda: False,
) -> LocationResult:
    """Compare the stored maps with the masks; ``to_map_space`` cuts a mask to the inspection region."""
    import cv2

    masks = list_masks(masks_folder)
    defects = masked = hits = 0
    missed: list[str] = []
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for prediction in predictions:
        if cancelled():
            break
        is_defect = prediction.ground_truth_label.strip().upper() == "NG"
        defects += is_defect
        source = Path(prediction.source_path)
        matches = matching_masks(source, masks) if is_defect else []
        map_path = Path(prediction.continuous_anomaly_map) if prediction.continuous_anomaly_map else None
        if map_path is None or not map_path.is_file() or (is_defect and len(matches) != 1):
            continue
        with np.load(map_path) as stored:
            anomaly_map, valid = stored["anomaly_map"], stored["valid_roi_mask"].astype(bool)
        if is_defect:
            try:
                mask = to_map_space(np.where(read_mask(matches[0]), 255, 0).astype(np.uint8)) > 0
            except (OSError, ValueError):
                continue  # a mask that does not fit its picture; the dataset check reports it
            if mask.shape != anomaly_map.shape:
                mask = cv2.resize(mask.astype(np.uint8), anomaly_map.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            if not (mask & valid).any():
                continue  # the defect lies outside the inspection region: nothing to find there
            masked += 1
            if points_at_defect(anomaly_map, valid, mask):
                hits += 1
            else:
                missed.append(source.name)
        else:
            mask = np.zeros(anomaly_map.shape, dtype=bool)
        small_valid = _shrink(valid, mask=True) & np.isfinite(small := _shrink(np.nan_to_num(anomaly_map, nan=0.0), mask=False))
        scores.append(small[small_valid])
        labels.append(_shrink(mask, mask=True)[small_valid])
    auroc = area_under_curve(np.concatenate(scores), np.concatenate(labels)) if masked and scores else None
    return LocationResult(defects, masked, hits, auroc, tuple(missed))
