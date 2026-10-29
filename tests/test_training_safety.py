"""Failure-mode regressions for training, imports and immutable launch inputs."""
import json
import os
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock
import pytest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication
from app.core.training_controller import TrainingController
from app.core.project_manager import ProjectManager
from app.core.background_task import OperationCancelled
from app.core.result_parser import ResultParser
from app.core.run_snapshot import freeze_run, read_frozen_split
from app.models.dataset_config import DatasetRole
from app.ui.main_window import MainWindow
from app.core.settings_manager import SettingsManager
from app.workers.training_worker import _peak_gpu_memory_mb

@pytest.mark.parametrize('device,available,expected', [('cpu',True,None),('gpu',False,None),('gpu',True,12)])
def test_gpu_peak_measurement(monkeypatch, device, available, expected):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:available)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:12*1024*1024)
    assert _peak_gpu_memory_mb(device)==expected

def test_gpu_peak_failure_is_not_zero(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',MagicMock(side_effect=RuntimeError('unavailable')))
    assert _peak_gpu_memory_mb('gpu') is None

@pytest.mark.parametrize('case,expected', [('success','completed'),('crash','failed'),('nonzero','failed'),('silent','failed'),('cancel','cancelled'),('start_failure','failed'),('worker_error','failed')])
def test_exactly_one_terminal_event(case, expected):
    app=QApplication.instance() or QApplication([])
    controller=TrainingController()
    process=MagicMock()
    process.readAllStandardOutput.return_value=b''
    process.readAllStandardError.return_value=b''
    process.errorString.return_value='could not launch'
    controller._process=process
    events=[]
    controller.completed.connect(lambda _:events.append('completed'))
    controller.failed.connect(lambda *_:events.append('failed'))
    controller.cancelled.connect(lambda:events.append('cancelled'))
    controller._completion_directory='run' if case not in ('silent','start_failure') else ''
    controller._cancel_requested=case=='cancel'
    if case=='worker_error': controller._worker_error=('failure','details')
    if case=='start_failure': controller._handle_error(QProcess.ProcessError.FailedToStart)
    code=1 if case=='nonzero' else 0
    status=QProcess.ExitStatus.CrashExit if case=='crash' else QProcess.ExitStatus.NormalExit
    controller._handle_finished(code,status)
    controller._handle_finished(code,status)
    assert events==[expected]

def test_completion_waits_for_clean_process_exit():
    controller=TrainingController(); events=[]
    controller.completed.connect(events.append)
    controller._buffer='{"type":"completed","result_dir":"run"}\n'
    controller._handle_stdout()
    assert events==[]
    controller._handle_finished(1,QProcess.ExitStatus.NormalExit)
    assert events==[]

@pytest.mark.parametrize('cancel', [False,True])
def test_import_failure_preserves_previous_dataset(tmp_path,cancel,monkeypatch):
    manager=ProjectManager(tmp_path)
    source=tmp_path/'source'; source.mkdir(); (source/'new').write_bytes(b'new')
    destination=tmp_path/'project'/'dataset'/'ok'; destination.mkdir(parents=True); (destination/'old').write_bytes(b'old')
    real_replace=Path.replace
    def fail_commit(path,target):
        if path.name=='data': raise PermissionError('locked destination')
        return real_replace(path,target)
    monkeypatch.setattr(Path,'replace',fail_commit)
    with pytest.raises((PermissionError,OperationCancelled)):
        manager.import_dataset_folder(source,destination,True,cancelled=lambda:cancel)
    assert (destination/'old').read_bytes()==b'old'
    assert (source/'new').read_bytes()==b'new'

def test_successful_import_is_verified_and_reports_progress(tmp_path):
    manager=ProjectManager(tmp_path); source=tmp_path/'source'; source.mkdir(); (source/'file').write_bytes(b'new')
    progress=[]; destination=tmp_path/'project'/'dataset'/'ok'
    assert manager.import_dataset_folder(source,destination,True,progress=lambda a,b:progress.append((a,b)))==destination
    assert (destination/'file').read_bytes()==b'new'
    assert progress==[(1,1)]

def test_failed_config_validation_leaves_memory_and_disk_unchanged(tmp_path,monkeypatch):
    app=QApplication.instance() or QApplication([])
    manager=ProjectManager(tmp_path); project=manager.create_project('atomic')
    window=MainWindow(SettingsManager(),manager); window._set_current_project(project)
    before=deepcopy(project.training); saved=(project.root_path/'project.json').read_bytes()
    window.config_page.seed_spin.setValue(before.random_seed+1)
    monkeypatch.setattr(type(project.training),'validate',MagicMock(side_effect=ValueError('invalid')))
    assert not window._save_training_config(False)
    assert project.training==before
    assert (project.root_path/'project.json').read_bytes()==saved
    window.close()

def test_project_bundle_restored_if_last_replace_fails(tmp_path,monkeypatch):
    manager=ProjectManager(tmp_path); project=manager.create_project('atomic')
    paths=[project.root_path/name for name in ('project.json','inspection_region.json','preprocessing.json')]
    before={path:path.read_bytes() for path in paths}
    real_replace=Path.replace
    def fail_project(path,target):
        if path.name=='project.json' and Path(target).parent==project.root_path: raise PermissionError('locked project')
        return real_replace(path,target)
    monkeypatch.setattr(Path,'replace',fail_project)
    project.training.random_seed+=1
    with pytest.raises(PermissionError): manager.save_project(project)
    assert all(path.read_bytes()==data for path,data in before.items())

@pytest.mark.parametrize('payload',[{},[],{'run_name':'x'}, {'run_name':'x','run_dir':'x','model_name':'x','device':'cpu','predictions':[None]}])
def test_malformed_summary_is_rejected(tmp_path,payload):
    path=tmp_path/'results.json'; path.write_text(json.dumps(payload))
    with pytest.raises(ValueError): ResultParser().read_training_run(path)

def test_launch_snapshot_ignores_later_config_edits_and_rejects_source_changes(tmp_path,synthetic_dataset):
    manager=ProjectManager(tmp_path/'projects'); project=manager.create_project('snapshot')
    for role in (DatasetRole.OK_TRAIN,DatasetRole.OK_TEST,DatasetRole.NG_TEST):
        project.dataset.folders[role].path=str(synthetic_dataset/role.value)
    from PIL import Image
    Image.new('RGB',(64,64),(12,34,56)).save(synthetic_dataset/'ok_train'/'third.png')
    snapshot=freeze_run(project,manager)
    payload=json.loads(snapshot.read_text(encoding='utf-8'))
    seed=project.training.random_seed
    project.training.random_seed+=1
    assert payload['training']['random_seed']==seed
    split=read_frozen_split(payload)
    split.training_ok[0].write_bytes(b'changed')
    with pytest.raises(ValueError,match='Source changed'): read_frozen_split(payload)

def test_unknown_batch_count_stays_indeterminate():
    from app.core.training_progress import TrainingProgressReporter
    assert TrainingProgressReporter._batch_total(float('inf'))==0
    assert TrainingProgressReporter._batch_total(None)==0

def test_invalid_completion_never_sets_completed():
    window=MagicMock(); window.current_project=None
    window.result_parser.read_completed_training_run.side_effect=ValueError('corrupt results')
    MainWindow._training_completed(window,'run')
    window._training_failed.assert_called_once()
    window.results_page.set_training_run.assert_not_called()

def test_rollback_failure_keeps_recoverable_backup(tmp_path,monkeypatch):
    manager=ProjectManager(tmp_path); source=tmp_path/'source'; source.mkdir(); (source/'new').write_text('new')
    destination=tmp_path/'project'/'dataset'/'ok'; destination.mkdir(parents=True); (destination/'old').write_text('old')
    real_replace=Path.replace
    def fail_install_and_rollback(path,target):
        if path.name=='data' or '-backup-' in path.name: raise PermissionError('locked')
        return real_replace(path,target)
    monkeypatch.setattr(Path,'replace',fail_install_and_rollback)
    with pytest.raises(PermissionError): manager.import_dataset_folder(source,destination,True)
    backups=list(destination.parent.glob('.ok-backup-*'))
    assert len(backups)==1 and (backups[0]/'old').read_text()=='old'

def test_complete_run_requires_consistent_predictions(tmp_path):
    from app.core.run_artifacts import CanonicalCheckpoint, write_run_manifest
    from app.core.dataset_manifest import sha256_file
    from app.models.training_run import TrainingRun
    from app.models.prediction_result import PredictionResult
    checkpoint=tmp_path/'model.ckpt'; checkpoint.write_bytes(b'test checkpoint, never loaded')
    digest=sha256_file(checkpoint)
    write_run_manifest(tmp_path/'run_manifest.json',canonical_checkpoint=CanonicalCheckpoint(checkpoint,digest),dataset_manifest_sha256='dataset',split_counts={'final_test':{'ok':1,'ng':0}},threshold=0.5)
    run=TrainingRun(run_name='test',run_dir=str(tmp_path),model_name='test',device='cpu',final_checkpoint_sha256=digest,predictions=[PredictionResult(source_path='source.png',predicted_label='OK',ground_truth_label='OK',anomaly_score=0.1,threshold=0.5)])
    parser=ResultParser(); parser.write_training_run(tmp_path/'results.json',run)
    assert parser.read_completed_training_run(tmp_path).run_name=='test'
    run.predictions[0].predicted_label='NG'
    parser.write_training_run(tmp_path/'results.json',run)
    with pytest.raises(ValueError,match='decision threshold'): parser.read_completed_training_run(tmp_path)
