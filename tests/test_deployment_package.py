"""Two-file deployment package contract tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import pytest
import torch
from torch import nn

from app.core.deployment_package import DeploymentPackage, sha256_file
from app.core.prediction_contract import POSTPROCESSED_SCORE_SEMANTIC, SUPERADD_NATIVE_IMAGE_SCORE_SEMANTIC
from app.core.superadd_deployment import SuperADDDeploymentAdapter, SuperADDDeploymentInferencer
from app.models.image_preprocessing import ImagePreprocessingConfig
from app.models.inspection_region import InspectionRegionConfig
from app.models.preprocessing_config import PreprocessingConfig
from app.core.threshold_contract import PixelThresholdOperatingPoint
from app.services.export_service import ExportService


def _package(tmp_path: Path, *, model_id: str = "patchcore") -> Path:
    directory = tmp_path / "deployment"
    directory.mkdir(parents=True)
    model_path = directory / "model.pt"
    model_path.write_bytes(b"portable torch deployment")
    plan = PreprocessingConfig().resolve(model_id, (4, 3))
    decision_semantic = SUPERADD_NATIVE_IMAGE_SCORE_SEMANTIC if model_id == "super_add" else POSTPROCESSED_SCORE_SEMANTIC
    metadata = {
        "deployment_contract_version": 1,
        "deployment": {
            "deployment_id": "run_deployment_001",
            "created_at": "2026-09-04T00:00:00+00:00",
            "training_run_id": "run",
            "algorithm": model_id,
            "model_sha256": sha256_file(model_path),
        },
        "input": {
            "dtype": "uint8",
            "range": [0, 255],
            "accepted_layouts": ["HW", "HWC"],
            "canonical_color_order": "RGB",
            "color_input_order": "RGB",
            "mono_conversion": "GRAY_TO_RGB",
        },
        "inspection_region": InspectionRegionConfig().to_dict(),
        "image_preprocessing": ImagePreprocessingConfig().to_dict(),
        "model_preprocessing": {
            "resolved_plan": plan.to_dict(),
            "input_size": list(plan.model_input_size),
            "padding": list(plan.resolved_padding),
            "alignment": list(plan.model_alignment),
            "patch_size": plan.patch_size,
            "external_tiling": plan.tiled,
            "interpolation": InspectionRegionConfig().interpolation,
            "anomalib_transform_owner": "model.pt",
            "expected_tensor_layout": "NCHW",
            "expected_precision": "float32",
        },
        "model": {
            "id": model_id,
            "algorithm": model_id,
            "anomalib_version": "2.6.0",
            "torch_version": "test",
            "profile": {},
            "anomalib_transform_owner": "model.pt",
            "expected_tensor_layout": "NCHW",
            "expected_precision": "float32",
        } | (
            {
                "export_adapter": "superadd_native_v1",
                "output_contract": {
                    "decision_score": "superadd_native_top_quantile_score_v1",
                    "anomaly_map": "continuous_unthresholded",
                },
                "external_tiling": False,
                "memory_bank": {
                    "bank_count": 2,
                    "feature_dimension": 4,
                    "database_sizes": [3, 3],
                    "dtype": "float32",
                }
            }
            if model_id == "super_add"
            else {}
        ),
        "decision": {
            "score_semantic": decision_semantic,
            "threshold": 1.7 if model_id == "super_add" else 0.5,
            "comparator": ">=",
            "above_or_equal_label": "NG",
            "below_label": "OK",
            "higher_is_more_anomalous": True,
            "threshold_source": "operator_override",
            "base_calibrated_threshold": 1.2 if model_id == "super_add" else 0.4,
            "threshold_revision_id": "threshold-003",
            "operator_note": "line setting",
            "pixel_operating_point": PixelThresholdOperatingPoint().to_dict(),
        },
        "validation": {
            "status": "PASS",
            "score_tolerance": 0.0001,
            "map_tolerance": 0.0001,
            "max_abs_score_error": 0.0,
            "mean_abs_map_error": 0.0,
            "max_abs_map_error": 0.0,
            "decision_match_rate": 1.0,
            "number_of_test_images": 1,
            "artifact": "model.pt",
            "decision_threshold": 1.7 if model_id == "super_add" else 0.5,
        },
    }
    (directory / "deployment.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def _inferencer(outputs: list[dict[str, object]], received: list[np.ndarray]):
    class FakeInferencer:
        def predict(self, image: np.ndarray) -> dict[str, object]:
            received.append(image.copy())
            return outputs.pop(0)

    return FakeInferencer()


def _superadd_inferencer(outputs: list[dict[str, object]], received: list[np.ndarray]):
    inferencer = _inferencer(outputs, received)
    inferencer.model = type("SuperADD", (), {"model": type("Core", (), {"memory_bank": np.zeros((2, 3, 4), dtype=np.float32)})()})()
    return inferencer


class _NativeSuperADDOutput(NamedTuple):
    pred_score: torch.Tensor
    anomaly_map: torch.Tensor


class _NativeSuperADDDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("memory_bank", torch.ones((2, 3, 4)))

    def forward(self, image: torch.Tensor) -> _NativeSuperADDOutput:
        return _NativeSuperADDOutput(torch.tensor([1.7], device=image.device), image[:, 0] * 2)


class _TrainedSuperADD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pre_processor = nn.Identity()
        self.model = _NativeSuperADDDetector()


def test_two_file_package_adapts_mono8_to_rgb_and_decides_from_postprocessed_score(tmp_path: Path) -> None:
    directory = _package(tmp_path)
    received: list[np.ndarray] = []
    package = DeploymentPackage.load(
        directory,
        lambda _model: _inferencer([{"pred_score": 0.5, "anomaly_map": np.full((3, 4), 0.5, dtype=np.float32)}], received),
    )

    result = package.predict(np.array([[0, 127, 255, 10], [20, 30, 40, 50], [60, 70, 80, 90]], dtype=np.uint8))

    assert received[0].shape == (3, 4, 3)
    assert np.array_equal(received[0][:, :, 0], received[0][:, :, 1])
    assert np.array_equal(received[0][:, :, 1], received[0][:, :, 2])
    assert result.decision_score == pytest.approx(0.5)
    assert result.is_ng
    assert result.score_semantic == POSTPROCESSED_SCORE_SEMANTIC


def test_two_file_package_preserves_rgb_uint8_and_rejects_invalid_raw_input(tmp_path: Path) -> None:
    directory = _package(tmp_path)
    received: list[np.ndarray] = []
    color = np.full((3, 4, 3), [10, 20, 30], dtype=np.uint8)
    package = DeploymentPackage.load(
        directory,
        lambda _model: _inferencer([{"pred_score": 0.4, "anomaly_map": np.full((3, 4), 0.4, dtype=np.float32)}], received),
    )

    package.predict(color)

    assert np.array_equal(received[0], color)
    with pytest.raises(ValueError, match="uint8"):
        package.predict(color.astype(np.float32))
    with pytest.raises(ValueError, match="three channels"):
        package.predict(np.zeros((3, 4, 4), dtype=np.uint8))


def test_two_file_package_validates_schema_version_hash_and_no_sidecars(tmp_path: Path) -> None:
    directory = _package(tmp_path)
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("decision")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required sections"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "version")
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["deployment_contract_version"] = 2
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported deployment contract version"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "input")
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["input"]["range"] = [0, 1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="range 0..255"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "next")
    (directory / "model.pt").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA-256"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "third")
    (directory / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly model.pt and deployment.json"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "validation")
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["validation"]["number_of_test_images"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="number_of_test_images must be positive"):
        DeploymentPackage.load(directory, lambda _model: object())

    directory = _package(tmp_path / "incomplete-validation")
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["validation"] = {"status": "PASS"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="tested artifact"):
        DeploymentPackage.load(directory, lambda _model: object())


def test_two_file_package_preserves_superadd_native_decision_score_without_aliases(tmp_path: Path) -> None:
    directory = _package(tmp_path, model_id="super_add")
    received: list[np.ndarray] = []
    package = DeploymentPackage.load(
        directory,
        lambda _model: _superadd_inferencer(
            [{"pred_score": 1.0, "decision_score": 1.7, "anomaly_map": np.full((448, 448), 0.4, dtype=np.float32)}],
            received,
        ),
    )

    result = package.predict(np.zeros((3, 4, 3), dtype=np.uint8))

    assert result.decision_score == pytest.approx(1.7)
    assert result.is_ng
    assert result.score_semantic == SUPERADD_NATIVE_IMAGE_SCORE_SEMANTIC

    missing_score = DeploymentPackage.load(
        directory,
        lambda _model: _superadd_inferencer([{"pred_score": 1.0, "raw_pred_score": 1.7, "anomaly_map": np.full((448, 448), 0.4, dtype=np.float32)}], []),
    )
    with pytest.raises(ValueError, match="decision_score"):
        missing_score.predict(np.zeros((3, 4, 3), dtype=np.uint8))


def test_superadd_adapter_serializes_native_output_without_mutating_trust_environment(tmp_path: Path, monkeypatch) -> None:
    artifact = tmp_path / "model.pt"
    torch.save({"model": SuperADDDeploymentAdapter(_TrainedSuperADD())}, artifact)
    monkeypatch.delenv("TRUST_REMOTE_CODE", raising=False)

    with pytest.raises(ValueError, match="TRUST_REMOTE_CODE"):
        SuperADDDeploymentInferencer.load(artifact)

    inferencer = SuperADDDeploymentInferencer.load(artifact, trust_newly_created_local_artifact=True)
    output = inferencer.predict(np.full((3, 4, 3), 100, dtype=np.uint8))

    assert output.decision_score.item() == pytest.approx(1.7)
    assert np.asarray(output.anomaly_map.detach().cpu()).shape == (1, 3, 4)
    assert os.environ.get("TRUST_REMOTE_CODE") is None


def test_superadd_package_default_loader_uses_the_serialized_native_adapter(tmp_path: Path, monkeypatch) -> None:
    directory = _package(tmp_path, model_id="super_add")
    model_path = directory / "model.pt"
    torch.save({"model": SuperADDDeploymentAdapter(_TrainedSuperADD())}, model_path)
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["deployment"]["model_sha256"] = sha256_file(model_path)
    metadata["model"]["memory_bank"]["dtype"] = "torch.float32"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setenv("TRUST_REMOTE_CODE", "1")

    result = DeploymentPackage.load(directory).predict(np.full((3, 4, 3), 100, dtype=np.uint8))

    assert result.decision_score == pytest.approx(1.7)
    assert result.is_ng is True
    assert result.score_semantic == SUPERADD_NATIVE_IMAGE_SCORE_SEMANTIC
    assert result.anomaly_map.shape == (3, 4)


def test_superadd_saved_policy_revision_changes_only_the_decision_threshold(tmp_path: Path) -> None:
    source = _package(tmp_path, model_id="super_add")
    revised = ExportService().create_deployment_policy_revision(source, tmp_path / "exports", 1.8, "line adjustment")
    anomaly_map = np.full((448, 448), 0.4, dtype=np.float32)
    source_package = DeploymentPackage.load(
        source,
        lambda _model: _superadd_inferencer([{"decision_score": 1.7, "anomaly_map": anomaly_map}], []),
    )
    revised_package = DeploymentPackage.load(
        revised,
        lambda _model: _superadd_inferencer([{"decision_score": 1.7, "anomaly_map": anomaly_map}], []),
    )

    source_result = source_package.predict(np.zeros((3, 4, 3), dtype=np.uint8))
    revised_result = revised_package.predict(np.zeros((3, 4, 3), dtype=np.uint8))

    assert source_result.is_ng is True
    assert revised_result.is_ng is False
    assert source_result.decision_score == revised_result.decision_score == pytest.approx(1.7)
    assert np.array_equal(source_result.anomaly_map, revised_result.anomaly_map)
    assert sha256_file(source / "model.pt") == sha256_file(revised / "model.pt")


def _with_runtime(directory: Path, runtime: object) -> Path:
    path = directory / "deployment.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["runtime"] = runtime
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return directory


@pytest.fixture()
def process_precision():
    """A program that never touched the setting, as an inspection program is after its start."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(before)


class _PrecisionRecorder:
    def __init__(self, *, fails: bool = False) -> None:
        self.seen: list[str] = []
        self.fails = fails

    def predict(self, _image: np.ndarray) -> dict[str, object]:
        self.seen.append(torch.get_float32_matmul_precision())
        if self.fails:
            raise RuntimeError("model failed")
        return {"pred_score": 0.4, "anomaly_map": np.full((3, 4), 0.4, dtype=np.float32)}


def test_package_runs_with_the_precision_it_was_validated_with(tmp_path: Path, process_precision) -> None:
    """Without it a SuperADD package missed its own scores by 0.0003 in every program but the trainer."""
    directory = _with_runtime(_package(tmp_path), {"float32_matmul_precision": "high", "library_versions": {"torch": "2.14.1+cu130"}})
    recorder = _PrecisionRecorder()
    DeploymentPackage.load(directory, lambda _model: recorder).predict(np.zeros((3, 4), dtype=np.uint8))
    assert recorder.seen == ["high"]
    assert torch.get_float32_matmul_precision() == "highest"  # the program's own setting is back

    failing = _PrecisionRecorder(fails=True)
    with pytest.raises(RuntimeError, match="model failed"):
        DeploymentPackage.load(directory, lambda _model: failing).predict(np.zeros((3, 4), dtype=np.uint8))
    assert failing.seen == ["high"] and torch.get_float32_matmul_precision() == "highest"


def test_package_from_before_the_runtime_record_stays_valid_and_nothing_is_assumed(tmp_path: Path, process_precision) -> None:
    recorder = _PrecisionRecorder()
    package = DeploymentPackage.load(_package(tmp_path), lambda _model: recorder)
    assert package.predict(np.zeros((3, 4), dtype=np.uint8)).is_ng is False
    assert recorder.seen == ["highest"]


@pytest.mark.parametrize(
    ("runtime", "message"),
    [
        ("high", "must be an object"),
        ({"library_versions": {"torch": "2.14.1"}}, "highest, high or medium"),
        ({"float32_matmul_precision": "fast", "library_versions": {"torch": "2.14.1"}}, "highest, high or medium"),
        ({"float32_matmul_precision": "high"}, "library_versions"),
        ({"float32_matmul_precision": "high", "library_versions": {"timm": ""}}, "must be texts"),
    ],
)
def test_a_runtime_record_that_cannot_be_understood_is_refused(tmp_path: Path, runtime: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DeploymentPackage.load(_with_runtime(_package(tmp_path), runtime), lambda _model: object())


def test_runtime_record_names_what_is_installed(monkeypatch) -> None:
    from importlib.metadata import PackageNotFoundError

    from app.core import deployment_runtime

    record = deployment_runtime.describe_runtime()
    deployment_runtime.validate_runtime_section({"runtime": record})
    assert record["float32_matmul_precision"] == torch.get_float32_matmul_precision()
    assert set(record["library_versions"]) == {"anomalib", "torch", "torchvision", "timm", "numpy", "opencv"}
    assert record["library_versions"]["torch"] == str(torch.__version__)

    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    # A package that cannot say what it needs is not exported.
    monkeypatch.setattr(deployment_runtime, "version", missing)
    with pytest.raises(ValueError, match="could not be read"):
        deployment_runtime.describe_runtime()


def _pinned_versions(path: Path) -> dict[str, str]:
    """Read ``name==version`` lines, following ``-r other.txt``."""
    pinned: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            pinned |= _pinned_versions(path.parent / line.removeprefix("-r ").strip())
        elif "==" in line:
            name, _separator, version = line.partition("==")
            pinned[name.strip().casefold()] = version.strip()
    return pinned


@pytest.mark.parametrize("name", ["cuda.txt", "cuda-legacy.txt", "cpu.txt", "cuda-blackwell.txt"])
def test_every_library_an_exported_model_needs_has_a_fixed_version(name: str) -> None:
    """Anomalib asks for timm without a version: PCs installed on different days got different ones."""
    from app.core.deployment_runtime import LIBRARIES

    requirements = Path(__file__).resolve().parents[1] / "requirements"
    pinned = _pinned_versions(requirements / name)
    assert not [distribution for distribution in LIBRARIES.values() if distribution not in pinned]
    # The builds differ ("+cu130", "+cpu"), the versions must not.
    reference = _pinned_versions(requirements / "cuda.txt")
    assert {key: pinned[key].split("+")[0] for key in LIBRARIES.values()} == {key: reference[key].split("+")[0] for key in LIBRARIES.values()}


def test_two_file_package_rejects_superadd_memory_bank_metadata_mismatch(tmp_path: Path) -> None:
    directory = _package(tmp_path, model_id="super_add")
    metadata_path = directory / "deployment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model"]["memory_bank"]["database_sizes"] = [2, 2]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="database_sizes"):
        DeploymentPackage.load(
            directory,
            lambda _model: _superadd_inferencer(
                [{"decision_score": 1.7, "anomaly_map": np.full((448, 448), 0.4, dtype=np.float32)}],
                [],
            ),
        )


def test_two_file_package_loads_after_only_model_and_metadata_are_copied(tmp_path: Path) -> None:
    source = _package(tmp_path)
    clean = tmp_path / "clean"
    clean.mkdir()
    for name in ("model.pt", "deployment.json"):
        shutil.copy2(source / name, clean / name)
    package = DeploymentPackage.load(
        clean,
        lambda _model: _inferencer([{"pred_score": 0.4, "anomaly_map": np.full((3, 4), 0.4, dtype=np.float32)}], []),
    )

    assert package.predict(np.zeros((3, 4), dtype=np.uint8)).is_ng is False


def test_two_file_package_clean_process_needs_only_the_two_deployment_files(tmp_path: Path) -> None:
    source = _package(tmp_path)
    clean = tmp_path / "offline"
    clean.mkdir()
    for name in ("model.pt", "deployment.json"):
        shutil.copy2(source / name, clean / name)
    script = """
from pathlib import Path
import numpy as np
from app.core.deployment_package import DeploymentPackage
class Inferencer:
    def predict(self, image):
        return {\"pred_score\": 0.4, \"anomaly_map\": np.full((3, 4), 0.4, dtype=np.float32)}
package = DeploymentPackage.load(Path(__import__(\"sys\").argv[1]), lambda _: Inferencer())
result = package.predict(np.zeros((3, 4), dtype=np.uint8))
assert result.is_ng is False and result.decision_score == 0.4
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-c", script, str(clean)],
        cwd=clean,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr