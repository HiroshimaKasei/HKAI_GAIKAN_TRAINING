"""Capture isolation, provenance, uncertainty and target gate regression tests."""
import csv
import json
from pathlib import Path
import pytest
from PIL import Image
from app.models.dataset_config import DatasetConfig, DatasetRole
from app.core.dataset_manifest import build_effective_split, build_dataset_manifest
from app.core.dataset_validator import DatasetValidator
from app.core.evidence_report import build_evidence_report
from app.models.prediction_result import PredictionResult
from app.core.target_compatibility import build_target_report, write_target_report

def make_grouped_dataset(root):
    root.mkdir(); config=DatasetConfig(); config.folders[DatasetRole.OK_TRAIN].path=str(root)
    rows=[]
    for group in range(5):
        for camera in range(2):
            name=f'g{group}-c{camera}.png'
            Image.new('RGB',(8,8),(group*20,camera*30,0)).save(root/name)
            rows.append({'path':name,'production_lot_id':f'lot-{group}','capture_session_id':f'session-{group}-{camera}','camera_id':str(camera)})
    with (root/'capture_metadata.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return config

def test_adjacent_captures_and_camera_views_stay_in_one_phase(tmp_path):
    config=make_grouped_dataset(tmp_path/'images')
    split=build_effective_split(config,42)
    assert split==build_effective_split(config,42)
    ownership={}
    for role,paths in split.roles().items():
        for path in paths:
            group=split.capture_metadata[str(path)]['split_group']
            assert group not in ownership or ownership[group]==role
            ownership[group]=role
    assert len(ownership)==5
    assert len(split.training_ok)==6
    assert len(split.validation_ok)==len(split.final_test_ok)==2
    manifest=build_dataset_manifest(split.roles(),capture_metadata=split.capture_metadata)
    assert all(record['capture_metadata']['camera_id'] in ('0','1') for record in manifest['records'])
    assert not DatasetValidator().validate(config).errors

def test_partial_metadata_fails_closed(tmp_path):
    config=make_grouped_dataset(tmp_path/'images')
    Image.new('RGB',(8,8),(222,111,99)).save(tmp_path/'images'/'unlisted.png')
    with pytest.raises(ValueError,match='incomplete'): build_effective_split(config,42)

def test_group_leakage_across_explicit_folders_is_rejected(tmp_path):
    config=make_grouped_dataset(tmp_path/'images')
    validation=tmp_path/'validation'; validation.mkdir()
    Image.new('RGB',(8,8),(200,200,200)).save(validation/'v.png')
    (validation/'capture_metadata.csv').write_text('path,production_lot_id\nv.png,lot-0\n')
    config.folders[DatasetRole.OK_VALIDATION].path=str(validation)
    with pytest.raises(ValueError,match='Capture-group leakage'): build_effective_split(config,42)

def test_legacy_partition_retained_with_explicit_warning(tmp_path):
    config=make_grouped_dataset(tmp_path/'images'); (tmp_path/'images'/'capture_metadata.csv').unlink()
    split=build_effective_split(config,42)
    assert split.evaluation_method=='deterministic_partition'
    assert not split.capture_metadata
    assert any('Capture metadata not supplied' in issue.message for issue in DatasetValidator().validate(config).warnings)

def test_uncertainty_is_conditional_and_never_factory_approval(tmp_path):
    predictions=[PredictionResult(source_path=str(tmp_path/f'{i}.png'),predicted_label='NG',ground_truth_label='NG',anomaly_score=1,threshold=.5) for i in range(10)]
    metadata={p.source_path:{'camera_id':str(i%2),'split_group':str(i//2),'defect_type':'scratch'} for i,p in enumerate(predictions)}
    report=build_evidence_report(predictions,metadata,'PASS')
    assert report['evidence_status']=='DEVELOPMENT_PASS'
    assert not report['production_qualified'] and not report['independence_verified']
    assert report['zero_escape_image_upper_95_if_independent']==pytest.approx(.25886555)
    assert report['ng_capture_groups']==5
    assert report['per_camera']['0']['NG Tested']==5
    assert report['per_defect']['scratch']['NG Tested']==10

def test_target_report_never_promotes_static_checks_to_runtime_verification(tmp_path):
    from test_deployment_package import _package
    package=_package(tmp_path,model_id='super_add')
    path=package/'deployment.json'; metadata=json.loads(path.read_text()); metadata['model']['torch_version']='2.7.1+cu128'; path.write_text(json.dumps(metadata))
    report=write_target_report(package,tmp_path/'target.json')
    assert report['static_gates_passed']
    assert report['status']=='PENDING_TARGET_RUNTIME_VALIDATION'
    assert not report['target_runtime_verified'] and not report['production_qualified']
    assert {p.name for p in package.iterdir()}=={'model.pt','deployment.json'}
    (package/'model.pt').write_bytes(b'tampered')
    assert build_target_report(package)['status']=='BLOCKED_FOR_AIGAIKAN'

def test_efficientad_target_is_blocked_despite_trainer_parity(tmp_path):
    from test_deployment_package import _package
    package=_package(tmp_path,model_id='efficient_ad')
    report=build_target_report(package)
    assert report['status']=='BLOCKED_FOR_AIGAIKAN'
    assert not next(c['passed'] for c in report['checks'] if c['gate']=='aigaikan_package_backend')

def test_missing_package_reports_blocked(tmp_path):
    assert build_target_report(tmp_path/'missing')['status']=='BLOCKED_FOR_AIGAIKAN'
