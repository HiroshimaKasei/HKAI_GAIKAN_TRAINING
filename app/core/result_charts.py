"""Numbers behind the result graphs.

Everything here is derived from the final-test predictions a run already persisted
(``results.json`` / ``predictions.csv``).  Nothing is re-inferred, re-thresholded or written back,
so the graphs can never disagree with the stored decisions: an image counts as NG exactly when
its stored predicted label says so.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

from app.models.prediction_result import PredictionResult


def _is_ng(label: str) -> bool:
    return label.strip().upper() == "NG"


@dataclass(frozen=True, slots=True)
class OutcomeCounts:
    """How many final-test images landed in each of the four outcomes."""

    good_passed: int = 0
    false_alarms: int = 0
    defects_detected: int = 0
    defects_missed: int = 0

    @property
    def good_total(self) -> int:
        return self.good_passed + self.false_alarms

    @property
    def defect_total(self) -> int:
        return self.defects_detected + self.defects_missed

    @property
    def total(self) -> int:
        return self.good_total + self.defect_total


def outcome_counts(predictions: Iterable[PredictionResult]) -> OutcomeCounts:
    """Count the four outcomes from the stored ground-truth and predicted labels."""
    good_passed = false_alarms = detected = missed = 0
    for prediction in predictions:
        actual_ng = _is_ng(prediction.ground_truth_label)
        predicted_ng = _is_ng(prediction.predicted_label)
        if actual_ng and predicted_ng:
            detected += 1
        elif actual_ng:
            missed += 1
        elif predicted_ng:
            false_alarms += 1
        else:
            good_passed += 1
    return OutcomeCounts(good_passed, false_alarms, detected, missed)


@dataclass(frozen=True, slots=True)
class ScoreHistogram:
    """Anomaly scores of good and defect images counted in equal-width bins.

    ``edges`` has one more entry than ``good`` and ``defect``.  When a threshold is given it is
    always one of the edges, so no bar mixes images on both sides of the decision.
    """

    edges: tuple[float, ...]
    good: tuple[int, ...]
    defect: tuple[int, ...]
    threshold: float | None

    @property
    def bin_count(self) -> int:
        return len(self.good)

    @property
    def highest_count(self) -> int:
        return max((*self.good, *self.defect), default=0)


def score_histogram(
    predictions: Sequence[PredictionResult],
    threshold: float | None,
    target_bins: int = 16,
) -> ScoreHistogram | None:
    """Bin the stored anomaly scores; ``None`` when there are no finite scores."""
    scored = [
        (float(prediction.anomaly_score), _is_ng(prediction.ground_truth_label))
        for prediction in predictions
        if math.isfinite(float(prediction.anomaly_score))
    ]
    if not scored:
        return None
    if threshold is not None and not math.isfinite(float(threshold)):
        threshold = None
    values = [score for score, _ng in scored]
    low = min(values if threshold is None else [*values, float(threshold)])
    high = max(values if threshold is None else [*values, float(threshold)])
    span = high - low
    if span <= 0:
        span = abs(high) * 0.2 or 1.0
        low -= span / 2
        high += span / 2
    width = span / max(target_bins, 1)
    anchor = float(threshold) if threshold is not None else low
    # Edges are anchor + k * width, so the threshold is exactly an edge.
    first = math.floor((low - anchor) / width - 1e-9)
    last = math.ceil((high - anchor) / width + 1e-9)
    if last - first < 1:
        last = first + 1
    edges = tuple(anchor + index * width for index in range(first, last + 1))
    bins = len(edges) - 1
    good = [0] * bins
    defect = [0] * bins
    for score, is_ng in scored:
        index = int(math.floor((score - anchor) / width + 1e-9)) - first
        index = min(max(index, 0), bins - 1)
        if is_ng:
            defect[index] += 1
        else:
            good[index] += 1
    # Drop empty bins at both ends, but keep the threshold edge inside the plotted range.
    start, stop = 0, bins
    threshold_index = None if threshold is None else -first
    while stop - start > 1 and good[stop - 1] == 0 and defect[stop - 1] == 0:
        if threshold_index is not None and stop - 1 < threshold_index + 1:
            break
        stop -= 1
    while stop - start > 1 and good[start] == 0 and defect[start] == 0:
        if threshold_index is not None and start + 1 > threshold_index - 1:
            break
        start += 1
    return ScoreHistogram(
        edges=edges[start : stop + 1],
        good=tuple(good[start:stop]),
        defect=tuple(defect[start:stop]),
        threshold=None if threshold is None else float(threshold),
    )


def roc_points(predictions: Sequence[PredictionResult]) -> list[tuple[float, float]] | None:
    """Return the ROC curve as ``(false alarm rate, detection rate)`` points from (0, 0) to (1, 1).

    ``None`` when the final test lacks either good or defect images, because the curve is then
    undefined.  Images that share a score are moved together, so ties do not flatter the curve.
    """
    scored = [
        (float(prediction.anomaly_score), _is_ng(prediction.ground_truth_label))
        for prediction in predictions
        if math.isfinite(float(prediction.anomaly_score))
    ]
    positives = sum(1 for _score, is_ng in scored if is_ng)
    negatives = len(scored) - positives
    if positives == 0 or negatives == 0:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    points = [(0.0, 0.0)]
    true_positive = false_positive = 0
    index = 0
    while index < len(scored):
        score = scored[index][0]
        while index < len(scored) and scored[index][0] == score:
            if scored[index][1]:
                true_positive += 1
            else:
                false_positive += 1
            index += 1
        points.append((false_positive / negatives, true_positive / positives))
    return points


def area_under_curve(points: Sequence[tuple[float, float]]) -> float:
    """Return the trapezoidal area under ``points`` (the AUROC for a ROC curve)."""
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        area += (x1 - x0) * (y0 + y1) / 2
    return area


def nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Return round axis tick values covering ``low``..``high``."""
    if not math.isfinite(low) or not math.isfinite(high):
        return []
    if high <= low:
        return [low]
    raw = (high - low) / max(target, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(magnitude * factor for factor in (1, 2, 2.5, 5, 10) if magnitude * factor >= raw)
    first = math.ceil(low / step - 1e-9) * step
    ticks = []
    value = first
    while value <= high + step * 1e-6:
        ticks.append(0.0 if abs(value) < step * 1e-9 else round(value, 12))
        value += step
    return ticks


def format_number(value: float) -> str:
    """Format an axis or tooltip number compactly."""
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1000 or magnitude < 0.001:
        return f"{value:.3g}"
    return f"{value:.4g}"
