"""What the small viewer on the Results page lists.

Two lists share one viewer: the final-test images of the displayed run (stored predictions, read
only) and the images the operator tested with that run afterwards.  Nothing is computed here
beyond ordering and counting; decisions, scores and thresholds are the ones stored with each
prediction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from app.core.image_explorer import (
    NG,
    OK,
    OUTCOME_CORRECT,
    OUTCOME_FALSE_ALARM,
    OUTCOME_MISSED,
    SPLIT_FINAL_TEST,
    ExplorerImage,
    path_key,
)
from app.models.dataset_config import SUPPORTED_IMAGE_EXTENSIONS
from app.models.prediction_result import PredictionResult

# The ground truth of an image the operator picked for a test is not known.
OUTCOME_UNKNOWN = ""


def _ground_truth(prediction: PredictionResult) -> str:
    label = prediction.ground_truth_label.strip().upper()
    return label if label in (OK, NG) else ""


def viewer_image(prediction: PredictionResult, final_test: bool = False) -> ExplorerImage:
    """Return the viewer entry of one prediction (no ground truth for an image tested afterwards)."""
    return ExplorerImage(
        path=Path(prediction.source_path),
        ground_truth=_ground_truth(prediction),
        split=SPLIT_FINAL_TEST if final_test else "",
        prediction=prediction,
    )


def is_ng(image: ExplorerImage) -> bool:
    """Return whether the model judged ``image`` NG."""
    return image.prediction is not None and image.prediction.predicted_label.strip().upper() == NG


def viewer_outcome(image: ExplorerImage) -> str:
    """Return how the decision compares with the ground truth; ``OUTCOME_UNKNOWN`` without ground truth."""
    if image.prediction is None or image.ground_truth not in (OK, NG):
        return OUTCOME_UNKNOWN
    if is_ng(image) == image.is_defect:
        return OUTCOME_CORRECT
    return OUTCOME_FALSE_ALARM if is_ng(image) else OUTCOME_MISSED


def final_test_images(predictions: Iterable[PredictionResult]) -> list[ExplorerImage]:
    """Return the final-test images with the ones worth looking at first.

    Mistakes (false alarms, missed defects) come first, then every image from the highest anomaly
    score down, so the images nearest to the threshold follow the clear defects.
    """
    images = [viewer_image(prediction, final_test=True) for prediction in predictions]
    return sorted(
        images,
        key=lambda image: (
            0 if viewer_outcome(image) in (OUTCOME_FALSE_ALARM, OUTCOME_MISSED) else 1,
            -image.prediction.anomaly_score,
            str(image.path),
        ),
    )


def with_tested_image(
    images: Sequence[ExplorerImage], prediction: PredictionResult, position: int = 0
) -> list[ExplorerImage]:
    """Return ``images`` with the new result at ``position``; an earlier result of the same file is replaced.

    The images of the test that is running are kept in the order the model judged them, ahead of
    the images of earlier tests: pass how many results this test has added so far as ``position``.
    """
    key = path_key(prediction.source_path)
    others = [image for image in images if path_key(image.path) != key]
    position = max(0, min(position, len(others)))
    return others[:position] + [viewer_image(prediction)] + others[position:]


@dataclass(frozen=True, slots=True)
class DecisionCounts:
    """How many images of a list the model judged OK and NG."""

    ok: int = 0
    ng: int = 0

    @property
    def total(self) -> int:
        return self.ok + self.ng


def decision_counts(images: Iterable[ExplorerImage]) -> DecisionCounts:
    ng = ok = 0
    for image in images:
        if image.prediction is None:
            continue
        if is_ng(image):
            ng += 1
        else:
            ok += 1
    return DecisionCounts(ok=ok, ng=ng)


def is_testable_path(path: Path) -> bool:
    """Return whether ``path`` can be handed to the model: an image file or a folder."""
    return path.is_dir() or (path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
