"""Opt-in real EfficientAD two-file deployment smoke test."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.core.deployment_package import DEPLOYMENT_METADATA_FILENAME, DEPLOYMENT_MODEL_FILENAME, DeploymentPackage
from app.core.prediction_contract import POSTPROCESSED_SCORE_SEMANTIC
from app.core.result_parser import ResultParser
from app.core.run_artifacts import read_persisted_threshold_metadata
from app.models.training_config import TrainingConfig
from app.services.export_service import ExportService, ModelExportFormat
from app.services.threshold_revision_service import ThresholdRevisionService


@pytest.mark.anomalib_smoke
def test_real_efficientad_checkpoint_exports_and_reloads_with_trainer_parity(tmp_path: Path, monkeypatch) -> None:
    """Export a completed EfficientAD run and compare its persisted final-test evidence."""
    run_value = os.environ.get("EFFICIENTAD_EXPORT_RUN")
    if not run_value:
        pytest.skip("Set EFFICIENTAD_EXPORT_RUN to a completed EfficientAD run to execute real export/reload parity.")
    run_directory = Path(run_value).expanduser().resolve()
    config = TrainingConfig.from_dict(json.loads((run_directory / "config.json").read_text(encoding="utf-8")))
    assert config.is_efficient_ad
    active_revision = ThresholdRevisionService.read_active_revision(run_directory)
    persisted_threshold = read_persisted_threshold_metadata(run_directory)
    expected_predictions = ResultParser().read_predictions_csv(active_revision.predictions_path) if active_revision else (
        ResultParser().read_training_run(run_directory / "results.json").predictions
    )
    assert expected_predictions, "The real integration run must retain final-test predictions."
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TRUST_REMOTE_CODE", "1")

    report = ExportService().export_model(
        run_directory,
        tmp_path / "exports",
        [ModelExportFormat.TORCH],
    )

    assert report.package_directory is not None
    assert {path.name for path in report.package_directory.iterdir()} == {
        DEPLOYMENT_MODEL_FILENAME,
        DEPLOYMENT_METADATA_FILENAME,
    }
    metadata = json.loads((report.package_directory / DEPLOYMENT_METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["decision"]["threshold"] == (
        active_revision.image_operating_point.threshold if active_revision else persisted_threshold["threshold_value"]
    )
    assert metadata["decision"]["score_semantic"] == POSTPROCESSED_SCORE_SEMANTIC
    assert metadata["model"]["export_adapter"] == "anomalib_torch_v1"
    assert metadata["validation"]["status"] == "PASS"
    assert metadata["validation"]["validation_device"] == "cpu"

    deployment = DeploymentPackage.load(report.package_directory, device="cpu")
    score_tolerance = float(metadata["validation"]["score_tolerance"])
    map_tolerance = float(metadata["validation"]["map_tolerance"])
    for expected in expected_predictions:
        map_path = expected.postprocessed_anomaly_map or expected.continuous_anomaly_map
        assert map_path, "EfficientAD trainer parity requires the saved continuous map."
        with Image.open(expected.source_path) as image:
            raw = np.asarray(image if image.mode == "L" else image.convert("RGB"))
        with np.load(map_path, allow_pickle=False) as stored:
            trainer_map = stored["anomaly_map"]
        result = deployment.predict(raw)
        assert result.score_semantic == POSTPROCESSED_SCORE_SEMANTIC
        assert result.decision_score == pytest.approx(expected.anomaly_score, abs=score_tolerance)
        assert result.anomaly_map.shape == trainer_map.shape
        np.testing.assert_allclose(result.anomaly_map, trainer_map, rtol=0, atol=map_tolerance)
        assert result.is_ng is (expected.predicted_label.upper() == "NG")
