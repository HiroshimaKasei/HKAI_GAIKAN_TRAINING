"""Freeze launch configuration and exact input membership before starting a worker."""
from __future__ import annotations
import json
from pathlib import Path
from app.core.dataset_manifest import EffectiveSplit, build_effective_split, build_dataset_manifest, sha256_file, collect_configured_images
from app.core.project_manager import ProjectManager
from app.core.background_task import OperationCancelled
from app.models.project_config import ProjectConfig
from app.models.dataset_config import DatasetRole

def freeze_run(project, manager, cancelled=lambda: False, progress=lambda current, total: None):
    split = build_effective_split(project.dataset, project.training.split_seed)
    if cancelled(): raise OperationCancelled()
    sources = split.roles()
    sources["masks"] = tuple(collect_configured_images(project.dataset).get(DatasetRole.MASKS, []))
    manifest = build_dataset_manifest(sources)
    payload = project.to_dict()
    payload['inspection_region'] = project.inspection_region.to_dict()
    payload['preprocessing'] = project.preprocessing.to_dict()
    payload['run_snapshot_version'] = 1
    payload['effective_split'] = {role: [str(path) for path in paths] for role, paths in split.roles().items()}
    payload['evaluation_method'] = split.evaluation_method
    payload['capture_metadata'] = split.capture_metadata
    payload['source_manifest'] = manifest
    if cancelled(): raise OperationCancelled()
    run_dir = manager.create_run_directory(project, project.training.model_name)
    snapshot = run_dir / 'launch_snapshot.json'
    manager._atomic_write_json(snapshot, payload)
    return snapshot

def read_frozen_split(payload):
    for record in payload['source_manifest']['records']:
        if sha256_file(Path(record['path'])) != record['sha256']:
            raise ValueError(f"Source changed after launch: {record['path']}")
    roles = {role: tuple(Path(path) for path in paths) for role, paths in payload['effective_split'].items()}
    return EffectiveSplit(**roles, seed=int(payload['training']['split_seed']), evaluation_method=payload['evaluation_method'], capture_metadata=payload.get('capture_metadata', {}))
