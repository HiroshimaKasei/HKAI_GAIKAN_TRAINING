"""Worker result parsing and export helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.models.prediction_result import PredictionResult
from app.models.training_run import TrainingRun, WorkerMessage


KNOWN_METRIC_ALIASES = {
    "image_auroc": "Image AUROC",
    "image_AUROC": "Image AUROC",
    "image_f1score": "Image F1",
    "image_F1Score": "Image F1",
    "image_f1": "Image F1",
    "f1_score": "Image F1",
    "precision": "Precision",
    "recall": "Recall",
    "threshold": "Threshold",
}


@dataclass(slots=True)
class ParsedWorkerState:
    """Aggregated worker state."""

    stages: list[str] = field(default_factory=list)
    metrics: dict[str, float | str | None] = field(default_factory=dict)
    result_images: list[str] = field(default_factory=list)
    logs: list[dict[str, str]] = field(default_factory=list)
    completed_result_dir: str = ""
    error: dict[str, str] | None = None


class ResultParser:
    """Parse JSON Lines worker output."""

    def parse_worker_line(self, line: str) -> WorkerMessage:
        """Parse a single worker JSON line."""
        payload = json.loads(line)
        message_type = payload.pop("type")
        return WorkerMessage(type=message_type, payload=payload)

    def collect(self, lines: list[str]) -> ParsedWorkerState:
        """Collect worker lines into a structured state."""
        state = ParsedWorkerState()
        for line in lines:
            message = self.parse_worker_line(line)
            if message.type == "stage":
                state.stages.append(str(message.payload.get("name", "")))
            elif message.type == "metric":
                name = str(message.payload.get("name", ""))
                state.metrics[self.normalize_metric_name(name)] = message.payload.get("value")
            elif message.type == "result_image":
                state.result_images.append(str(message.payload.get("path", "")))
            elif message.type == "log":
                state.logs.append(
                    {
                        "level": str(message.payload.get("level", "info")),
                        "message": str(message.payload.get("message", "")),
                    }
                )
            elif message.type == "completed":
                state.completed_result_dir = str(message.payload.get("result_dir", ""))
            elif message.type == "error":
                state.error = {
                    "message": str(message.payload.get("message", "Training failed")),
                    "details": str(message.payload.get("details", "")),
                }
        return state

    def normalize_metric_name(self, name: str) -> str:
        """Normalize a metric key to a UI-facing name."""
        return KNOWN_METRIC_ALIASES.get(name, name.replace("_", " ").title())

    def read_predictions_csv(self, path: Path) -> list[PredictionResult]:
        """Read prediction rows from a CSV export."""
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return [PredictionResult.from_dict(row) for row in reader]

    def write_training_run(self, path: Path, run: TrainingRun) -> Path:
        """Persist a training run summary for the Results page."""
        path.write_text(json.dumps(asdict(run), indent=2), encoding="utf-8")
        return path

    def read_training_run(self, path: Path) -> TrainingRun:
        """Load a persisted training run summary."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or any(not isinstance(payload.get(key), str) or not payload[key].strip()
                                               for key in ("run_name", "run_dir", "model_name", "device")):
            raise ValueError("Training summary is missing required run identity fields.")
        if not isinstance(payload.get("metrics", {}), dict) or not isinstance(payload.get("predictions", []), list):
            raise ValueError("Training summary metrics/predictions have invalid types.")
        if any(not isinstance(item, dict) for item in payload.get("predictions", [])):
            raise ValueError("Training summary contains an invalid prediction.")
        predictions = [PredictionResult.from_dict(item) for item in payload.get("predictions", []) if isinstance(item, dict)]
        metrics = payload.get("metrics", {})
        return TrainingRun(
            run_name=str(payload.get("run_name", "")),
            run_dir=str(payload.get("run_dir", "")),
            model_name=str(payload.get("model_name", "")),
            device=str(payload.get("device", "")),
            run_date=str(payload.get("run_date", "")),
            training_duration_seconds=float(payload.get("training_duration_seconds", 0.0)),
            evaluation_duration_seconds=float(payload.get("evaluation_duration_seconds", 0.0)),
            final_checkpoint_path=str(payload.get("final_checkpoint_path", "")),
            final_checkpoint_sha256=str(payload.get("final_checkpoint_sha256", "")),
            dataset_manifest_sha256=str(payload.get("dataset_manifest_sha256", "")),
            calibration_manifest_sha256=str(payload.get("calibration_manifest_sha256", "")),
            final_test_manifest_sha256=str(payload.get("final_test_manifest_sha256", "")),
            inspection_region_hash=str(payload.get("inspection_region_hash", "")),
            preprocessing_hash=str(payload.get("preprocessing_hash", "")),
            image_preprocessing_hash=str(payload.get("image_preprocessing_hash", "")),
            image_preprocessing=_mapping(payload.get("image_preprocessing")),
            preprocessing_contract_version=int(payload.get("preprocessing_contract_version", 0)),
            preprocessing_model_input=str(payload.get("preprocessing_model_input", "")),
            score_aggregation=str(payload.get("score_aggregation", "")),
            roi_contract_version=int(payload.get("roi_contract_version", 0)),
            rectified_roi_width=int(payload.get("rectified_roi_width", 0)),
            rectified_roi_height=int(payload.get("rectified_roi_height", 0)),
            evaluation_revision_id=str(payload.get("evaluation_revision_id", "")),
            model_variant=str(payload.get("model_variant", "")),
            encoder_family=str(payload.get("encoder_family", "")),
            threshold_metadata=(
                dict(payload["threshold_metadata"])
                if isinstance(payload.get("threshold_metadata"), dict)
                else {}
            ),
            mean_inference_latency_ms=_optional_float(payload.get("mean_inference_latency_ms")),
            p95_inference_latency_ms=_optional_float(payload.get("p95_inference_latency_ms")),
            peak_gpu_memory_mb=_optional_float(payload.get("peak_gpu_memory_mb")),
            quality_status=str(payload.get("quality_status", "")),
            export_status=str(payload.get("export_status", "Not exported")),
            anomalib_export_parity_status=str(payload.get("anomalib_export_parity_status", "Not validated")),
            aigaikan_compatibility_status=str(
                payload.get("aigaikan_compatibility_status", "Pending AIGAIKAN runtime validation")
            ),
            metrics=metrics if isinstance(metrics, dict) else {},
            predictions=predictions,
        )

    def read_completed_training_run(self, run_directory: Path) -> TrainingRun:
        """Validate new worker completion without weakening legacy summary viewing."""
        from math import isfinite
        from app.core.run_artifacts import read_canonical_checkpoint, read_persisted_threshold, read_run_manifest
        run = self.read_training_run(run_directory / "results.json")
        manifest = read_run_manifest(run_directory)
        if not isinstance(manifest.get("canonical_checkpoint"), dict) or not isinstance(manifest.get("effective_split_counts"), dict):
            raise ValueError("Completed run manifest is missing checkpoint or split evidence.")
        checkpoint = read_canonical_checkpoint(run_directory)
        threshold = read_persisted_threshold(run_directory)
        counts = manifest.get("effective_split_counts", {}).get("final_test", {})
        if not isinstance(counts, dict) or any(type(counts.get(key)) is not int or counts[key] < 0 for key in ("ok", "ng")):
            raise ValueError("Completed run has invalid final-test counts.")
        expected = sum(counts[key] for key in ("ok", "ng"))
        if expected <= 0 or len(run.predictions) != expected:
            raise ValueError("Completed results do not match the frozen final-test counts.")
        if run.final_checkpoint_sha256 != checkpoint.sha256:
            raise ValueError("Results checkpoint hash does not match the run manifest.")
        if any(not isfinite(item.anomaly_score) or item.threshold != threshold for item in run.predictions):
            raise ValueError("Completed results contain invalid scores or inconsistent thresholds.")
        paths = [item.source_path for item in run.predictions]
        if any(not path for path in paths) or len(set(paths)) != len(paths):
            raise ValueError("Completed results contain missing or duplicate source paths.")
        for label, key in (("OK", "ok"), ("NG", "ng")):
            if sum(item.ground_truth_label == label for item in run.predictions) != counts[key]:
                raise ValueError("Completed results disagree with final-test class counts.")
        if any(item.predicted_label != ("NG" if item.anomaly_score >= threshold else "OK") for item in run.predictions):
            raise ValueError("Completed results disagree with the persisted decision threshold.")
        return run

    def export_predictions_csv(self, path: Path, predictions: list[PredictionResult]) -> Path:
        """Export prediction rows to a CSV file."""
        fieldnames = [
            "image_path",
            "dataset_role",
            "ground_truth",
            "prediction",
            "score",
            "threshold",
            "correct",
            "original_image",
            "anomaly_map",
            "overlay_image",
            "continuous_anomaly_map",
            "binary_mask",
            "contour_overlay_image",
            "pixel_threshold",
            "pixel_threshold_comparator",
            "pixel_threshold_semantic",
            "map_display_normalization",
            "region_metadata",
            "native_image_score",
            "native_tile_scores",
            "score_semantic",
            "raw_image_score",
            "raw_score_semantic",
            "raw_anomaly_map",
            "postprocessed_image_score",
            "postprocessed_score_semantic",
            "postprocessed_anomaly_map",
            "prediction_contract_version",
            "timing_metadata",
            "decision_revision_id",
            "classification_bucket",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for prediction in predictions:
                payload = prediction.to_dict()
                writer.writerow(
                    {
                        "image_path": payload["source_path"],
                        "dataset_role": payload["dataset_role"],
                        "ground_truth": payload["ground_truth_label"],
                        "prediction": payload["predicted_label"],
                        "score": payload["anomaly_score"],
                        "threshold": payload["threshold"],
                        "correct": payload["correct"],
                        "original_image": payload["original_image"],
                        "anomaly_map": payload["anomaly_map"],
                        "overlay_image": payload["overlay_image"],
                        "continuous_anomaly_map": payload["continuous_anomaly_map"],
                        "binary_mask": payload["binary_mask"],
                        "contour_overlay_image": payload["contour_overlay_image"],
                        "pixel_threshold": "" if payload["pixel_threshold"] is None else payload["pixel_threshold"],
                        "pixel_threshold_comparator": payload["pixel_threshold_comparator"],
                        "pixel_threshold_semantic": payload["pixel_threshold_semantic"],
                        "map_display_normalization": json.dumps(payload["map_display_normalization"], sort_keys=True),
                        "region_metadata": json.dumps(payload["region_metadata"], sort_keys=True),
                        "native_image_score": "" if payload["native_image_score"] is None else payload["native_image_score"],
                        "native_tile_scores": json.dumps(payload["native_tile_scores"]),
                        "score_semantic": payload["score_semantic"],
                        "raw_image_score": "" if payload["raw_image_score"] is None else payload["raw_image_score"],
                        "raw_score_semantic": payload["raw_score_semantic"],
                        "raw_anomaly_map": payload["raw_anomaly_map"],
                        "postprocessed_image_score": (
                            "" if payload["postprocessed_image_score"] is None else payload["postprocessed_image_score"]
                        ),
                        "postprocessed_score_semantic": payload["postprocessed_score_semantic"],
                        "postprocessed_anomaly_map": payload["postprocessed_anomaly_map"],
                        "prediction_contract_version": payload["prediction_contract_version"],
                        "timing_metadata": json.dumps(payload["timing_metadata"], sort_keys=True),
                        "decision_revision_id": payload["decision_revision_id"],
                        "classification_bucket": payload["classification_bucket"],
                    }
                )
        return path


def _optional_float(value: Any) -> float | None:
    """Deserialize an optional measured numeric value without inventing a default."""
    if value in (None, ""):
        return None
    return float(value)


def _json_mapping(value: object) -> dict[str, Any]:
    if value in (None, ""):
        return {}
    try:
        decoded = json.loads(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction metadata must be JSON object text.") from exc
    return _mapping(decoded)


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _json_float_list(value: object) -> list[float]:
    if value in (None, ""):
        return []
    try:
        decoded = json.loads(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("Native tile scores must be JSON array text.") from exc
    return _float_list(decoded)


def _float_list(value: object) -> list[float]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError("Native tile scores must be a list.")
    return [float(item) for item in value]

