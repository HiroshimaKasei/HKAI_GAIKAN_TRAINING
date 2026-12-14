"""Static AIGAIKAN target gates; never load a model or invent runtime qualification."""
from __future__ import annotations
import json
from pathlib import Path
from app.core.dataset_manifest import sha256_file
from app.core.deployment_package import read_deployment_json, validate_deployment_json

def build_target_report(package_directory: Path) -> dict:
    package_directory = package_directory.resolve()
    checks = []
    metadata = {}
    model_path = package_directory / 'model.pt'
    metadata_path = package_directory / 'deployment.json'
    exact_files = package_directory.is_dir() and {item.name for item in package_directory.iterdir()} == {'model.pt', 'deployment.json'}
    checks.append({'gate': 'exact_two_file_package', 'passed': exact_files})
    try:
        metadata = read_deployment_json(metadata_path)
        validate_deployment_json(metadata, model_path)
        checks.append({'gate': 'trainer_contract_hash_and_parity', 'passed': True})
    except (OSError, ValueError, TypeError, KeyError) as exc:
        checks.append({'gate': 'trainer_contract_hash_and_parity', 'passed': False, 'reason': str(exc)})
    if not isinstance(metadata, dict):
        metadata = {}
    model = metadata.get('model', {})
    if not isinstance(model, dict):
        model = {}
    validation = metadata.get('validation', {})
    if not isinstance(validation, dict):
        validation = {}
    algorithm = model.get('algorithm', '')
    checks.extend([
        {'gate': 'aigaikan_package_backend', 'passed': algorithm == 'super_add', 'reason': 'Only the reviewed SuperADD package route is supported; EfficientAD export parity does not establish target support.'},
        {'gate': 'anomalib_2_6', 'passed': model.get('anomalib_version') == '2.6.0',
         'reason': f"The reviewed AIGAIKAN runtime uses Anomalib 2.6.0; this package was exported with Anomalib {model.get('anomalib_version', 'NOT_RECORDED')}. Re-validate the package on an upgraded AIGAIKAN runtime before use."},
        {'gate': 'torch_2_7', 'passed': str(model.get('torch_version', '')).split('+')[0].startswith('2.7.'),
         'reason': f"The reviewed AIGAIKAN runtime uses Torch 2.7; this package was exported with Torch {model.get('torch_version', 'NOT_RECORDED')}."},
    ])
    eligible = all(check['passed'] for check in checks)
    return {
        'report_version': 1,
        'target': 'AIGAIKAN reviewed runtime 3faf80f (Anomalib 2.6, Torch 2.7, Torchvision 0.22)',
        'status': 'PENDING_TARGET_RUNTIME_VALIDATION' if eligible else 'BLOCKED_FOR_AIGAIKAN',
        'static_gates_passed': eligible,
        'target_runtime_verified': False,
        'production_qualified': False,
        'algorithm': algorithm,
        'trainer_validation_device': validation.get('validation_device', 'NOT_RECORDED'),
        'device_limitation': 'Trainer parity applies to its recorded validation device. CPU/GPU numerical parity must be tested separately.',
        'checks': checks,
        'model_sha256': sha256_file(model_path) if model_path.is_file() else None,
        'deployment_json_sha256': sha256_file(metadata_path) if metadata_path.is_file() else None,
        'input': metadata.get('input', {}),
        'inspection_region': metadata.get('inspection_region', {}),
        'image_preprocessing': metadata.get('image_preprocessing', {}),
        'model_preprocessing': metadata.get('model_preprocessing', {}),
        'decision': metadata.get('decision', {}),
        'required_external_evidence': [
            'Actual target application commit, dependency versions, GPU and timestamp.',
            'Identical raw Mono8/RGB images: exact prepared bytes, thresholds and decisions; declared score/map tolerances.',
            'Actual exported package hashes and cross-repository parity test results.',
            'Separate four-camera trigger/PLC line trial and explicit factory approval.',
        ],
    }

def write_target_report(package_directory: Path, report_path: Path) -> dict:
    if report_path.resolve().is_relative_to(package_directory.resolve()):
        raise ValueError('Keep the target report outside the two-file deployment package')
    report = build_target_report(package_directory)
    from app.core.project_manager import ProjectManager
    ProjectManager(report_path.parent)._atomic_write_json(report_path, report)
    return report
