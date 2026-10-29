"""Optional capture provenance and deterministic group-isolated splitting.

Each configured image directory may contain capture_metadata.csv. Once supplied,
every non-mask image must have a row with path and a group/session/lot identifier.
Identifiers are global across cameras; related captures must share one identifier.
"""
from __future__ import annotations
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from app.models.dataset_config import DatasetRole

METADATA_NAME = 'capture_metadata.csv'
FIELDS = ('group_id', 'product_id', 'camera_id', 'capture_session_id', 'production_lot_id', 'trigger_id', 'timestamp', 'defect_type')
GROUP_FIELDS = ('group_id', 'capture_session_id', 'production_lot_id')

def read_capture_metadata(config, images):
    records = {}
    configured = False
    expected = {path.resolve() for role, paths in images.items() if role != DatasetRole.MASKS for path in paths}
    for role, folder in config.folders.items():
        if role == DatasetRole.MASKS or not folder.path:
            continue
        root = Path(folder.path).resolve()
        sidecar = root / METADATA_NAME
        if not sidecar.is_file():
            continue
        configured = True
        with sidecar.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if 'path' not in (reader.fieldnames or []):
                raise ValueError(f'{sidecar}: metadata requires a path column')
            for row in reader:
                if not row.get('path', '').strip():
                    raise ValueError(f'{sidecar}: empty image path')
                path = (root / row['path']).resolve()
                if not path.is_relative_to(root) or path not in expected:
                    raise ValueError(f'Metadata references an unconfigured image: {path}')
                if path in records:
                    raise ValueError(f'Duplicate capture metadata: {path}')
                record = {key: (row.get(key) or '').strip() for key in FIELDS}
                if not any(record[key] for key in GROUP_FIELDS):
                    raise ValueError(f'Metadata needs group_id, capture_session_id or production_lot_id: {path}')
                records[path] = record
    if not configured:
        return {}
    if set(records) != expected:
        raise ValueError(f'Capture metadata is incomplete: {len(expected - set(records))} images lack provenance rows')
    # Union any shared lot/session/explicit group. This also keeps all camera views together.
    parents = {path: path for path in records}
    def find(path):
        while parents[path] != path:
            parents[path] = parents[parents[path]]
            path = parents[path]
        return path
    owners = {}
    for path, record in records.items():
        for key in GROUP_FIELDS:
            if record[key]:
                token = (key, record[key])
                if token in owners:
                    parents[find(path)] = find(owners[token])
                else:
                    owners[token] = path
    members = defaultdict(list)
    for path in records:
        members[find(path)].append(path)
    for paths in members.values():
        tokens = sorted({f'{key}:{records[path][key]}' for path in paths for key in GROUP_FIELDS if records[path][key]})
        group = hashlib.sha256('\n'.join(tokens).encode()).hexdigest()
        for path in paths:
            records[path]['split_group'] = group
    return records

def grouped_split(config, images, seed, metadata):
    from app.core.dataset_manifest import EffectiveSplit, validate_effective_split
    phases = {}
    for role, paths in images.items():
        if role == DatasetRole.MASKS:
            continue
        phase = ('training' if role == DatasetRole.OK_TRAIN else
                 'validation' if role in (DatasetRole.OK_VALIDATION, DatasetRole.NG_VALIDATION) else 'final_test')
        for path in paths:
            group = metadata[path.resolve()]['split_group']
            if group in phases and phases[group] != phase:
                raise ValueError('Capture-group leakage across configured training/calibration/final-test folders')
            phases[group] = phase
    training_groups = defaultdict(list)
    for path in images.get(DatasetRole.OK_TRAIN, []):
        training_groups[metadata[path.resolve()]['split_group']].append(path)
    groups = sorted(training_groups)
    random.Random(seed).shuffle(groups)
    validation_ok = tuple(images.get(DatasetRole.OK_VALIDATION, []))
    final_test_ok = tuple(images.get(DatasetRole.OK_TEST, []))
    needed = int(not validation_ok) + int(not final_test_ok)
    if len(groups) <= needed:
        raise ValueError('Not enough independent OK capture groups for training, calibration and final test')
    if not validation_ok:
        validation_ok = tuple(training_groups[groups.pop()])
    if not final_test_ok:
        final_test_ok = tuple(training_groups[groups.pop()])
    training_ok = tuple(path for group in groups for path in training_groups[group])
    if len(training_ok) < 2:
        raise ValueError('Grouped split must retain at least two OK training images')
    split = EffectiveSplit(training_ok=training_ok, validation_ok=validation_ok,
                           validation_ng=tuple(images.get(DatasetRole.NG_VALIDATION, [])),
                           final_test_ok=final_test_ok, final_test_ng=tuple(images.get(DatasetRole.NG_TEST, [])),
                           seed=seed, evaluation_method='capture_group_isolated',
                           capture_metadata={str(path): record for path, record in metadata.items()})
    validate_effective_split(split)
    return split
