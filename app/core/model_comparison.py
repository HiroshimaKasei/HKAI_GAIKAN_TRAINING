"""Compare different anomaly-detection models trained on the same project images.

Two parts:

* the list of models an operator can queue for a comparison, and the training configuration each
  one needs (only the model choice changes: device, seeds, threshold calibration and acceptance
  limits stay as the project has them, so every model sees the same data split);
* a read-only summary of the completed runs of a project, with a check that the compared runs
  really used the same images, split, inspection region and project preprocessing policy.

Comparing runs reads their persisted ``results.json``; nothing is re-evaluated.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path

from app.core.result_parser import ResultParser
from app.core.run_artifacts import read_run_manifest
from app.models.training_config import TrainingConfig
from app.models.training_run import TrainingRun

MAXIMUM_LISTED_RUNS = 40


@dataclass(frozen=True, slots=True)
class ComparisonModel:
    """One model an operator can include in a comparison."""

    key: str
    title: str
    description: str
    model_name: str
    superadd_backbone_id: str = ""
    selected_by_default: bool = False


COMPARISON_MODELS: tuple[ComparisonModel, ...] = (
    ComparisonModel(
        "padim",
        "PaDiM",
        "Trains in seconds and also runs on CPU. A good baseline.",
        "padim",
        selected_by_default=True,
    ),
    ComparisonModel(
        "patchcore",
        "PatchCore",
        "Memory-bank model with strong accuracy. Needs more memory than PaDiM.",
        "patchcore",
        selected_by_default=True,
    ),
    ComparisonModel(
        "superadd_small_plus",
        "SuperADD (DINOv3 Small+)",
        "The Standard Quick Train model. Can be exported as a Torch package.",
        "super_add",
        "vit_small_plus_patch16_dinov3.lvd1689m",
        selected_by_default=True,
    ),
    ComparisonModel(
        "superadd_base",
        "SuperADD (DINOv3 Base)",
        "The High accuracy Quick Train model. Slower to train and to inspect.",
        "super_add",
        "vit_base_patch16_dinov3.lvd1689m",
    ),
    ComparisonModel(
        "anomaly_dino",
        "AnomalyDINO",
        "Memory-bank model on a DINOv2 backbone. Experimental in this application.",
        "anomaly_dino",
    ),
    ComparisonModel(
        "efficient_ad",
        "EfficientAD",
        "Trained over several epochs, so it takes much longer. Downloads reference data the first time.",
        "efficient_ad",
    ),
    ComparisonModel(
        "dinomaly_dinov2",
        "Dinomaly (DINOv2)",
        "Trained for thousands of steps: expect a long run. A GPU is strongly recommended.",
        "dinomaly_dinov2",
    ),
)


def get_comparison_model(key: str) -> ComparisonModel:
    """Return the comparison model with ``key``."""
    for model in COMPARISON_MODELS:
        if model.key == key:
            return model
    raise ValueError(f"Unknown comparison model: {key}")


def configure_for_model(base: TrainingConfig, model: ComparisonModel) -> TrainingConfig:
    """Return ``base`` changed only as far as needed to train ``model``."""
    updated = replace(
        base,
        model_name=model.model_name,
        # EfficientAD is the one listed model trained over epochs; 100 is the application's own default.
        max_epochs=(base.max_epochs if base.max_epochs > 1 else 100) if model.model_name == "efficient_ad" else 1,
        target_training_steps=None,
        dinomaly_encoder_id="",
    )
    if model.superadd_backbone_id:
        updated = replace(updated, superadd_backbone_id=model.superadd_backbone_id, superadd_precision="float32")
    return updated


def _normalized(name: str) -> str:
    return "".join(character for character in name.casefold() if character.isalnum())


def model_title(model_name: str, backbone: str = "") -> str:
    """Return the operator-facing title of a trained model, including its backbone when that matters."""
    normalized = _normalized(model_name)
    for model in COMPARISON_MODELS:
        if _normalized(model.model_name) != normalized:
            continue
        if model.superadd_backbone_id and model.superadd_backbone_id != backbone:
            continue
        return model.title
    if backbone:
        return f"{model_name} ({backbone})"
    return model_name or "-"


def local_time_text(run_date: str, seconds: bool = False) -> str:
    """Return a stored run timestamp (UTC, ISO 8601) as local ``YYYY-MM-DD HH:MM`` (``:SS`` on request)."""
    length = 19 if seconds else 16
    try:
        moment = datetime.fromisoformat(run_date)
    except (TypeError, ValueError):
        return run_date.replace("T", " ")[:length] if isinstance(run_date, str) else ""
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


# Operator wording for the persisted quality status of a run.
VERDICT_TITLES = {"PASS": "Pass", "FAIL": "Fail", "NOT VERIFIED": "Not verified"}


def verdict_title(quality_status: str) -> str:
    """Return the plain word shown for a run's quality status; anything unclear needs review."""
    return VERDICT_TITLES.get((quality_status or "").strip().upper(), "Needs review")


@dataclass(frozen=True, slots=True)
class ComparedRun:
    """The numbers of one completed run that the comparison shows."""

    run_directory: Path
    run_name: str
    title: str
    run_date: str
    device: str
    quality_status: str
    data_basis: tuple[str, ...]
    defects_tested: int | None
    defects_detected: int | None
    good_tested: int | None
    false_alarms: int | None
    auroc: float | None
    training_seconds: float | None
    latency_ms: float | None
    model_size_bytes: float | None

    @property
    def trained_at(self) -> str:
        """Return when the run was trained, in local time."""
        return local_time_text(self.run_date)

    @property
    def verdict(self) -> str:
        return verdict_title(self.quality_status)

    @property
    def detection_rate(self) -> float | None:
        if not self.defects_tested or self.defects_detected is None:
            return None
        return self.defects_detected / self.defects_tested

    @property
    def false_alarm_rate(self) -> float | None:
        if not self.good_tested or self.false_alarms is None:
            return None
        return self.false_alarms / self.good_tested

    @property
    def has_complete_data_basis(self) -> bool:
        return all(self.data_basis)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _whole(value: object) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def summarize_run(run: TrainingRun, run_directory: Path) -> ComparedRun:
    """Extract the compared numbers from a persisted run summary."""
    backbone = ""
    project_policy_hash = ""
    try:
        manifest = read_run_manifest(run_directory)
    except (OSError, ValueError, TypeError):
        manifest = {}
    contract = manifest.get("preprocessing_contract")
    if isinstance(contract, dict):
        project_policy_hash = str(contract.get("project_policy_sha256") or "")
    try:
        config = json.loads((run_directory / "config.json").read_text(encoding="utf-8"))
        if _normalized(str(config.get("model_name", ""))) == "superadd":
            backbone = str(config.get("superadd_backbone_id", ""))
    except (OSError, ValueError, TypeError, AttributeError):
        backbone = ""
    metrics = run.metrics
    no_defect_evidence = metrics.get("Defect Detection Evidence") == "NOT MEASURED" or run.quality_status == "NOT VERIFIED"
    latency = run.mean_inference_latency_ms
    if latency is None:
        latency = _number(metrics.get("Mean Inference Latency (ms/image)"))
    return ComparedRun(
        run_directory=run_directory,
        run_name=run.run_name,
        title=model_title(run.model_name, backbone),
        run_date=run.run_date,
        device=run.device,
        quality_status=run.quality_status,
        data_basis=(
            run.dataset_manifest_sha256,
            run.calibration_manifest_sha256,
            run.final_test_manifest_sha256,
            run.inspection_region_hash,
            # The model-ready plan differs per model; the project policy it came from must not.
            project_policy_hash or run.preprocessing_hash,
        ),
        defects_tested=None if no_defect_evidence else _whole(metrics.get("NG Tested")),
        defects_detected=None if no_defect_evidence else _whole(metrics.get("NG Detected")),
        good_tested=_whole(metrics.get("OK Tested")),
        false_alarms=_whole(metrics.get("False Reject Count")),
        auroc=None if no_defect_evidence else _number(metrics.get("AUROC")),
        training_seconds=run.training_duration_seconds or None,
        latency_ms=latency,
        model_size_bytes=_number(metrics.get("Model Size (bytes)")),
    )


def list_project_runs(project_root: Path, parser: ResultParser | None = None) -> list[ComparedRun]:
    """Return the completed runs of a project, newest first. Unreadable runs are skipped."""
    parser = parser or ResultParser()
    try:
        summaries = sorted(
            (project_root / "runs").glob("*/results.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return []
    runs: list[ComparedRun] = []
    for summary_path in summaries[:MAXIMUM_LISTED_RUNS]:
        try:
            run = parser.read_training_run(summary_path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        runs.append(summarize_run(run, summary_path.parent))
    return runs


def newest_per_model(runs: Iterable[ComparedRun]) -> list[ComparedRun]:
    """Keep the newest run of each model title (``runs`` must be newest first)."""
    seen: set[str] = set()
    selected: list[ComparedRun] = []
    for run in runs:
        if run.title in seen:
            continue
        seen.add(run.title)
        selected.append(run)
    return selected


def same_data_basis(runs: Sequence[ComparedRun]) -> bool:
    """Return whether every run used the same images, split, inspection region and project policy."""
    if len(runs) < 2:
        return True
    return all(run.has_complete_data_basis for run in runs) and len({run.data_basis for run in runs}) == 1


def default_selection(runs: Sequence[ComparedRun]) -> list[ComparedRun]:
    """Return the runs compared by default: the newest of each model that shares the newest run's data."""
    if not runs:
        return []
    basis = runs[0].data_basis
    return newest_per_model(run for run in runs if run.data_basis == basis)


def format_duration(seconds: float | None) -> str:
    """Format a duration for a table cell or bar label."""
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, remaining = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {remaining:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"
