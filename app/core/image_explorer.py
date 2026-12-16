"""What the Image Explorer page lists: every project image with its ground truth and result.

Read-only.  The ground truth of an image is the role of the folder the operator put it in
(good folders are OK, defect folders are NG).  How an image was used (training, threshold
calibration, final test) and what the model said about it come from a completed run: its frozen
``dataset_manifest.json`` and its stored final-test predictions.  Nothing is inferred here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

from app.core.dataset_manifest import collect_configured_images
from app.models.dataset_config import DatasetConfig, DatasetRole
from app.models.prediction_result import PredictionResult

OK = "OK"
NG = "NG"

SPLIT_TRAINING = "training"
SPLIT_CALIBRATION = "calibration"
SPLIT_FINAL_TEST = "final_test"
SPLIT_UNASSIGNED = ""

OUTCOME_CORRECT = "correct"
OUTCOME_FALSE_ALARM = "false_alarm"
OUTCOME_MISSED = "missed"
OUTCOME_NOT_TESTED = "not_tested"

_GROUND_TRUTH_BY_ROLE = {
    DatasetRole.OK_TRAIN: OK,
    DatasetRole.OK_VALIDATION: OK,
    DatasetRole.OK_TEST: OK,
    DatasetRole.NG_VALIDATION: NG,
    DatasetRole.NG_TEST: NG,
}

# Operator-facing names of the project folders.
FOLDER_TITLES = {
    DatasetRole.OK_TRAIN.value: "Good images",
    DatasetRole.OK_VALIDATION.value: "Good images (validation)",
    DatasetRole.OK_TEST.value: "Good images (final test)",
    DatasetRole.NG_VALIDATION.value: "Defect images (validation)",
    DatasetRole.NG_TEST.value: "Defect images",
}

SPLIT_TITLES = {
    SPLIT_TRAINING: "Training",
    SPLIT_CALIBRATION: "Threshold calibration",
    SPLIT_FINAL_TEST: "Final test",
    SPLIT_UNASSIGNED: "Not used by a run yet",
}

OUTCOME_TITLES = {
    OUTCOME_CORRECT: "Correct",
    OUTCOME_FALSE_ALARM: "False alarm",
    OUTCOME_MISSED: "Missed defect",
    OUTCOME_NOT_TESTED: "Not tested",
}


def path_key(path: str | os.PathLike[str]) -> str:
    """Return a comparison key for a file path (case and separator insensitive on Windows)."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


@dataclass(frozen=True, slots=True)
class ExplorerImage:
    """One image of the project with everything known about it."""

    path: Path
    ground_truth: str
    folder_role: str = ""
    split: str = SPLIT_UNASSIGNED
    mask_path: Path | None = None
    prediction: PredictionResult | None = None

    @property
    def is_defect(self) -> bool:
        return self.ground_truth == NG

    @property
    def outcome(self) -> str:
        """Return how the stored prediction compares with the ground truth."""
        prediction = self.prediction
        if prediction is None:
            return OUTCOME_NOT_TESTED
        predicted_ng = prediction.predicted_label.strip().upper() == NG
        if predicted_ng == self.is_defect:
            return OUTCOME_CORRECT
        return OUTCOME_FALSE_ALARM if predicted_ng else OUTCOME_MISSED


def split_of_manifest_role(manifest_role: str) -> str:
    """Translate a run manifest role (``training_ok``, ``validation_ng``...) to a split name."""
    if manifest_role.startswith("training"):
        return SPLIT_TRAINING
    if manifest_role.startswith("validation"):
        return SPLIT_CALIBRATION
    if manifest_role.startswith("final_test"):
        return SPLIT_FINAL_TEST
    return SPLIT_UNASSIGNED


def _mask_index(mask_paths: Iterable[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for mask in mask_paths:
        index.setdefault(mask.stem.casefold(), []).append(mask)
    return index


def _find_mask(image: Path, index: dict[str, list[Path]]) -> Path | None:
    """Return the mask named ``image.ext`` or ``image_mask.ext``; ``None`` when absent or ambiguous."""
    matches = [*index.get(image.stem.casefold(), ()), *index.get(f"{image.stem}_mask".casefold(), ())]
    return matches[0] if len(matches) == 1 else None


def collect_project_images(
    dataset: DatasetConfig,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[ExplorerImage]:
    """List every image in the project's good and defect folders, good folders first."""
    configured = collect_configured_images(dataset)
    masks = _mask_index(configured.get(DatasetRole.MASKS, ()))
    images: list[ExplorerImage] = []
    seen: set[str] = set()
    for role, ground_truth in _GROUND_TRUTH_BY_ROLE.items():
        for path in configured.get(role, ()):
            if cancelled():
                return images
            key = path_key(path)
            if key in seen:
                continue
            seen.add(key)
            images.append(
                ExplorerImage(
                    path=path,
                    ground_truth=ground_truth,
                    folder_role=role.value,
                    mask_path=_find_mask(path, masks) if ground_truth == NG else None,
                )
            )
    return images


def read_manifest_roles(run_directory: Path) -> dict[str, str]:
    """Return ``{path key: manifest role}`` from a run's frozen dataset manifest (empty when unreadable)."""
    try:
        payload = json.loads((run_directory / "dataset_manifest.json").read_text(encoding="utf-8"))
        records = payload["records"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    roles: dict[str, str] = {}
    if not isinstance(records, list):
        return roles
    for record in records:
        if isinstance(record, dict) and record.get("path") and record.get("dataset_role"):
            roles[path_key(str(record["path"]))] = str(record["dataset_role"])
    return roles


def attach_run(
    images: Sequence[ExplorerImage],
    manifest_roles: dict[str, str],
    predictions: Iterable[PredictionResult],
) -> list[ExplorerImage]:
    """Return ``images`` with the split and stored prediction of a completed run filled in.

    Images the run used that are no longer in a project folder are appended, so the run's
    evidence stays visible after a folder was changed.
    """
    by_path = {path_key(prediction.source_path): prediction for prediction in predictions if prediction.source_path}
    known: set[str] = set()
    result: list[ExplorerImage] = []
    for image in images:
        key = path_key(image.path)
        known.add(key)
        result.append(
            replace(
                image,
                split=split_of_manifest_role(manifest_roles.get(key, "")),
                prediction=by_path.get(key),
            )
        )
    for key, manifest_role in manifest_roles.items():
        if key in known:
            continue
        prediction = by_path.get(key)
        path = Path(prediction.source_path) if prediction is not None else Path(key)
        result.append(
            ExplorerImage(
                path=path,
                ground_truth=NG if manifest_role.endswith("_ng") else OK,
                split=split_of_manifest_role(manifest_role),
                prediction=prediction,
            )
        )
    return result


def filter_images(
    images: Iterable[ExplorerImage],
    ground_truth: str = "",
    split: str | None = None,
    outcome: str = "",
    text: str = "",
) -> list[ExplorerImage]:
    """Return the images matching every given filter; an empty or ``None`` filter matches all."""
    needle = text.strip().casefold()
    selected = []
    for image in images:
        if ground_truth and image.ground_truth != ground_truth:
            continue
        if split is not None and image.split != split:
            continue
        if outcome and image.outcome != outcome:
            continue
        if needle and needle not in image.path.name.casefold():
            continue
        selected.append(image)
    return selected


@dataclass(frozen=True, slots=True)
class ExplorerCounts:
    """Totals shown above the thumbnails."""

    good: int = 0
    defect: int = 0
    with_mask: int = 0
    tested: int = 0
    false_alarms: int = 0
    missed: int = 0


def count_images(images: Iterable[ExplorerImage]) -> ExplorerCounts:
    good = defect = with_mask = tested = false_alarms = missed = 0
    for image in images:
        if image.is_defect:
            defect += 1
        else:
            good += 1
        if image.mask_path is not None:
            with_mask += 1
        outcome = image.outcome
        if outcome != OUTCOME_NOT_TESTED:
            tested += 1
        if outcome == OUTCOME_FALSE_ALARM:
            false_alarms += 1
        elif outcome == OUTCOME_MISSED:
            missed += 1
    return ExplorerCounts(good, defect, with_mask, tested, false_alarms, missed)


def collect_folder_images(
    dataset: DatasetConfig,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, list[ExplorerImage]]:
    """List the images of every configured dataset folder separately, keyed by folder role.

    Used by the Dataset page, which shows one folder at a time.  Unlike
    :func:`collect_project_images` an image is listed in every folder that contains it and the
    mask folder is listed too (its pictures have no ground truth).
    """
    configured = collect_configured_images(dataset)
    masks = _mask_index(configured.get(DatasetRole.MASKS, ()))
    folders: dict[str, list[ExplorerImage]] = {}
    for role, paths in configured.items():
        if cancelled():
            break
        ground_truth = _GROUND_TRUTH_BY_ROLE.get(role, "")
        folders[role.value] = [
            ExplorerImage(
                path=path,
                ground_truth=ground_truth,
                folder_role=role.value,
                mask_path=_find_mask(path, masks) if ground_truth == NG else None,
            )
            for path in paths
        ]
    return folders
