"""Comparing anomaly-detection models: the queue, the fairness check and the chosen model."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QDeadlineTimer, Qt
from PySide6.QtWidgets import QApplication

from app.core.dataset_manager import DatasetManager
from app.core.inspection_region import inspection_region_hash
from app.core.model_comparison import (
    COMPARISON_MODELS,
    configure_for_model,
    default_selection,
    format_duration,
    get_comparison_model,
    list_project_runs,
    local_time_text,
    model_title,
    newest_per_model,
    same_data_basis,
    verdict_title,
)
from app.core.model_registry import ModelRegistry
from app.core.preprocessing_contract import preprocessing_hash
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.core.training_presets import get_preset
from app.models.dataset_config import DatasetRole, FolderImportMode
from app.models.project_config import ProjectConfig
from app.models.training_config import DeviceMode, TrainingConfig
from app.models.training_run import TrainingRun
from app.ui import main_window as main_window_module
from app.ui.main_window import MainWindow
from app.ui.pages.compare_page import ComparePage


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


def _write_run(
    project_root: Path,
    name: str,
    model: str,
    *,
    basis: str = "A",
    detected: int | None = 7,
    tested: int = 7,
    false_alarms: int = 0,
    good: int = 6,
    seconds: float = 4.0,
    latency: float = 40.0,
    status: str = "WARNING",
    backbone: str = "",
    roi_hash: str = "roi",
    policy: str = "policy",
    mtime: int = 0,
) -> Path:
    run = project_root / "runs" / name
    run.mkdir(parents=True)
    metrics: dict[str, object] = {"OK Tested": good, "False Reject Count": false_alarms, "AUROC": 0.97}
    if detected is None:
        metrics["Defect Detection Evidence"] = "NOT MEASURED"
    else:
        metrics.update({"NG Tested": tested, "NG Detected": detected})
    summary = {
        "run_name": name, "run_dir": str(run), "model_name": model, "device": "cpu",
        "run_date": "2026-01-01T03:00:00+00:00", "training_duration_seconds": seconds,
        "mean_inference_latency_ms": latency, "quality_status": status,
        "dataset_manifest_sha256": f"data-{basis}", "calibration_manifest_sha256": f"cal-{basis}",
        "final_test_manifest_sha256": f"test-{basis}", "inspection_region_hash": roi_hash,
        "preprocessing_hash": f"plan-{model}", "metrics": metrics, "predictions": [],
    }
    (run / "results.json").write_text(json.dumps(summary), encoding="utf-8")
    config = TrainingConfig(model_name=model)
    if backbone:
        config = replace(config, superadd_backbone_id=backbone)
    (run / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    (run / "run_manifest.json").write_text(
        json.dumps({"preprocessing_contract": {"project_policy_sha256": policy}}), encoding="utf-8"
    )
    if mtime:
        os.utime(run / "results.json", (mtime, mtime))
    return run


# ---------------------------------------------------------------------- core


def test_every_listed_model_is_registered_and_gets_a_valid_configuration() -> None:
    registry = ModelRegistry()
    base = TrainingConfig(
        model_name="super_add", device=DeviceMode.CPU, split_seed=7, random_seed=11,
        target_normal_false_reject_rate=0.01, minimum_final_test_ng_images=3,
    )

    assert len({model.key for model in COMPARISON_MODELS}) == len(COMPARISON_MODELS)
    assert sum(model.selected_by_default for model in COMPARISON_MODELS) >= 2
    for model in COMPARISON_MODELS:
        registry.get(model.model_name)
        configured = configure_for_model(base, model)
        configured.validate()
        # Only the model changes: the data split, device, threshold policy and acceptance limits do not.
        assert (configured.split_seed, configured.random_seed, configured.device) == (7, 11, DeviceMode.CPU)
        assert configured.target_normal_false_reject_rate == 0.01
        assert configured.minimum_final_test_ng_images == 3
        assert configured.threshold_method == base.threshold_method
    assert base.model_name == "super_add", "the project's own configuration is not modified"
    assert configure_for_model(base, get_comparison_model("patchcore")).batch_size == 8
    assert configure_for_model(base, get_comparison_model("efficient_ad")).max_epochs == 100
    assert configure_for_model(replace(base, model_name="efficient_ad", max_epochs=30),
                               get_comparison_model("efficient_ad")).max_epochs == 30
    with pytest.raises(ValueError):
        get_comparison_model("unknown")


def test_quick_train_models_are_offered_for_comparison() -> None:
    backbones = {model.superadd_backbone_id for model in COMPARISON_MODELS if model.superadd_backbone_id}

    assert get_preset("standard").superadd_backbone_id in backbones
    assert get_preset("accurate").superadd_backbone_id in backbones
    assert model_title("super_add", get_preset("standard").superadd_backbone_id) == "SuperADD (DINOv3 Small+)"
    assert model_title("padim") == "PaDiM"
    assert model_title("supersimplenet") == "supersimplenet"


def test_runs_are_summarised_from_their_persisted_results(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_old_padim", "padim", detected=6, false_alarms=1, mtime=1_000)
    _write_run(tmp_path, "run_patchcore", "patchcore", seconds=75, latency=51.5, status="PASS", mtime=2_000)
    _write_run(tmp_path, "run_new_padim", "padim", mtime=3_000)
    (tmp_path / "runs" / "broken").mkdir()
    (tmp_path / "runs" / "broken" / "results.json").write_text("{", encoding="utf-8")

    runs = list_project_runs(tmp_path)

    assert [run.run_name for run in runs] == ["run_new_padim", "run_patchcore", "run_old_padim"]
    old = runs[2]
    assert (old.defects_detected, old.defects_tested, old.false_alarms, old.good_tested) == (6, 7, 1, 6)
    assert old.detection_rate == pytest.approx(6 / 7) and old.false_alarm_rate == pytest.approx(1 / 6)
    assert runs[1].title == "PatchCore" and runs[1].verdict == "Pass"
    assert runs[1].training_seconds == 75 and runs[1].latency_ms == 51.5
    assert runs[0].trained_at == local_time_text("2026-01-01T03:00:00+00:00")
    assert [run.run_name for run in newest_per_model(runs)] == ["run_new_padim", "run_patchcore"]
    assert list_project_runs(tmp_path / "no-such-project") == []


def test_missing_defect_evidence_is_never_shown_as_a_perfect_score(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_padim", "padim", detected=None, status="NOT VERIFIED")

    run = list_project_runs(tmp_path)[0]

    assert run.defects_tested is None and run.detection_rate is None and run.auroc is None
    assert run.false_alarm_rate == 0.0
    assert run.verdict == "Not verified"
    assert verdict_title("WARNING") == "Needs review" and verdict_title("") == "Needs review"
    assert verdict_title("fail") == "Fail"


def test_only_runs_on_the_same_images_split_region_and_policy_compare_fairly(tmp_path: Path) -> None:
    _write_run(tmp_path, "a_padim", "padim", mtime=1_000)
    _write_run(tmp_path, "a_patchcore", "patchcore", mtime=2_000)
    _write_run(tmp_path, "b_superadd", "super_add", basis="B", mtime=3_000)
    _write_run(tmp_path, "a_other_roi", "anomaly_dino", roi_hash="other", mtime=4_000)
    _write_run(tmp_path, "a_other_policy", "efficient_ad", policy="other", mtime=5_000)
    runs = {run.run_name: run for run in list_project_runs(tmp_path)}

    # Different models resolve different model-ready plans; that alone must not block a comparison.
    assert runs["a_padim"].data_basis == runs["a_patchcore"].data_basis
    assert same_data_basis([runs["a_padim"], runs["a_patchcore"]])
    assert not same_data_basis([runs["a_padim"], runs["b_superadd"]])
    assert not same_data_basis([runs["a_padim"], runs["a_other_roi"]])
    assert not same_data_basis([runs["a_padim"], runs["a_other_policy"]])
    assert same_data_basis([runs["a_padim"]]) and same_data_basis([])
    incomplete = replace(runs["a_padim"], data_basis=("", "", "", "", ""))
    assert not same_data_basis([incomplete, incomplete])
    # By default the newest run and the newest run of every other model on the same data are compared.
    ordered = list_project_runs(tmp_path)
    assert [run.run_name for run in default_selection(ordered)] == ["a_other_policy"]
    assert [run.run_name for run in default_selection(ordered[3:])] == ["a_patchcore", "a_padim"]


def test_durations_and_times_are_readable() -> None:
    assert format_duration(None) == "-"
    assert format_duration(4.4) == "4 s"
    assert format_duration(75) == "1 min 15 s"
    assert format_duration(3725) == "1 h 02 min"
    assert local_time_text("not a date") == "not a date"
    assert len(local_time_text("2026-01-01T03:00:00+00:00")) == 16


def test_projects_without_a_chosen_run_still_load(tmp_path: Path) -> None:
    project = ProjectConfig(name="p", project_path=str(tmp_path))
    payload = project.to_dict()

    assert payload["selected_run"] == ""
    payload.pop("selected_run")  # a project saved by an earlier version
    assert ProjectConfig.from_dict(payload).selected_run == ""
    payload["selected_run"] = "2026-01-01_00-00-00_padim"
    assert ProjectConfig.from_dict(payload).selected_run == "2026-01-01_00-00-00_padim"


# ---------------------------------------------------------------------- page


def test_page_compares_the_newest_run_of_each_model_and_says_if_it_is_fair(application, tmp_path: Path) -> None:
    _write_run(tmp_path, "a_padim_old", "padim", detected=5, mtime=1_000)
    _write_run(tmp_path, "a_patchcore", "patchcore", seconds=14, latency=51.7, mtime=2_000)
    _write_run(tmp_path, "a_padim_new", "padim", detected=6, false_alarms=1, mtime=3_000)
    page = ComparePage()
    page.set_project_open(True)

    assert page.basis_label.text().startswith("No completed training run")
    assert not page.use_run_button.isEnabled()

    page.set_runs(list_project_runs(tmp_path))

    assert page.runs_table.rowCount() == 3
    assert [run.run_name for run in page.compared_runs()] == ["a_padim_new", "a_patchcore"]
    assert page.basis_label.text().startswith("Fair comparison") and page.basis_label.property("state") == "ok"
    detection = page.charts["detection"].rows()
    assert [(row.label, row.text) for row in detection] == [("PaDiM", "86%"), ("PatchCore", "100%")]
    assert [row.text for row in page.charts["false_alarm"].rows()] == ["16.7%", "0.0%"]
    assert [row.text for row in page.charts["training"].rows()] == ["4 s", "14 s"]
    assert [row.text for row in page.charts["latency"].rows()] == ["40.0 ms", "51.7 ms"]
    assert page.runs_table.item(0, 3).text() == "6 / 7  (86%)"
    assert page.runs_table.item(0, 8).text() == "Needs review"
    assert page.use_run_button.isEnabled()

    # Ticking the older PaDiM run adds it, labelled with its time so the two PaDiM bars differ.
    page.runs_table.item(2, 0).setCheckState(Qt.CheckState.Checked)
    labels = [row.label for row in page.charts["detection"].rows()]
    assert len(labels) == 3 and len(set(labels)) == 3 and labels[1] == "PatchCore"

    page.runs_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    page.runs_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    assert page.basis_label.text().startswith("Tick two or more runs")


def test_page_warns_when_runs_did_not_use_the_same_data(application, tmp_path: Path) -> None:
    _write_run(tmp_path, "a_padim", "padim", mtime=1_000)
    _write_run(tmp_path, "b_patchcore", "patchcore", basis="B", detected=None, status="NOT VERIFIED", mtime=2_000)
    page = ComparePage()
    page.set_runs(list_project_runs(tmp_path))

    page.runs_table.item(1, 0).setCheckState(Qt.CheckState.Checked)

    assert len(page.compared_runs()) == 2
    assert page.basis_label.text().startswith("Not a like-for-like comparison")
    assert page.basis_label.property("state") == "warning"
    unmeasured = page.charts["detection"].rows()[0]
    assert unmeasured.value is None and unmeasured.text == "Not measured"
    assert page.runs_table.item(0, 3).text() == "Not measured"


def test_page_actions_follow_project_and_training_state(application) -> None:
    page = ComparePage()
    requested: list[list[str]] = []
    page.train_models_requested.connect(requested.append)

    assert not page.train_button.isEnabled(), "no project is open"
    page.set_project_open(True)
    assert page.train_button.isEnabled()
    assert page.selected_model_keys() == [model.key for model in COMPARISON_MODELS if model.selected_by_default]

    page.train_button.click()
    assert requested == [page.selected_model_keys()]

    page.set_queue_state(True, "Training model 1/3: PaDiM")
    assert not page.train_button.isEnabled() and page.cancel_queue_button.isEnabled()
    assert not any(check.isEnabled() for check in page.model_checks.values())
    assert page.queue_status_label.text() == "Training model 1/3: PaDiM"
    page.set_queue_state(False, "Comparison finished.")
    assert page.train_button.isEnabled() and not page.cancel_queue_button.isEnabled()

    page.set_busy(True)
    assert not page.train_button.isEnabled(), "an ordinary training run is in progress"
    page.set_busy(False)
    for check in page.model_checks.values():
        check.setChecked(False)
    assert not page.train_button.isEnabled(), "no model is ticked"


# --------------------------------------------------------------- main window


@pytest.fixture()
def window(application, tmp_path: Path):
    main_window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    yield main_window
    main_window._comparison_active = False
    main_window.close()
    main_window.deleteLater()
    application.processEvents()


def _project_with_images(window: MainWindow, tmp_path: Path) -> ProjectConfig:
    good = tmp_path / "good"
    good.mkdir()
    for index in range(12):
        Image.new("RGB", (64, 64), color=(30, 150 + index, 90)).save(good / f"good_{index}.png")
    project = window.project_manager.create_project("compare")
    DatasetManager().assign_folder(project.dataset, DatasetRole.OK_TRAIN, good, FolderImportMode.REFERENCE)
    project.dataset.folders[DatasetRole.OK_TRAIN].image_count = 12
    project.training = replace(project.training, model_name="super_add", device=DeviceMode.CPU, split_seed=5)
    window.project_manager.save_project(project)
    window._set_current_project(project)
    return project


def _settle(window: MainWindow) -> None:
    """Deliver queued signals and timers, then wait for the training preparation they started."""
    for _ in range(3):
        for _ in range(5):
            QCoreApplication.processEvents()
        deadline = QDeadlineTimer(20_000)
        while window._background_task is not None and not deadline.hasExpired():
            QCoreApplication.processEvents()
        assert window._background_task is None


def test_comparison_trains_each_model_in_turn_and_restores_the_project_setting(
    application, window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    project = _project_with_images(window, tmp_path)
    original = replace(project.training)
    started: list[tuple[str, int]] = []
    dialogs: list[tuple[str, str]] = []
    monkeypatch.setattr(
        window.training_controller, "start",
        lambda snapshot: started.append((
            json.loads(Path(snapshot).read_text(encoding="utf-8"))["training"]["model_name"],
            window.current_project.training.split_seed,
        )),
    )
    for kind in ("warning", "information"):
        monkeypatch.setattr(
            main_window_module.QMessageBox, kind, lambda _parent, title, text, *_args: dialogs.append((title, text))
        )
    titles = [title for title, _ in window.PAGE_DEFINITIONS]
    window._show_page("Compare Models")
    assert window.wait_for_background_reads()
    compare = window.compare_page
    for key, check in compare.model_checks.items():
        check.setChecked(key in {"padim", "patchcore", "superadd_small_plus"})

    compare.train_button.click()
    _settle(window)

    assert started == [("padim", 5)]
    assert window._comparison_active and window._comparison_queue == ["patchcore", "superadd_small_plus"]
    assert compare.queue_status_label.text() == "Training model 1/3: PaDiM"
    assert titles[window.navigation.currentRow()] == "Training"
    assert not compare.train_button.isEnabled()

    # A model that cannot be trained is skipped without a dialog; the queue goes on.
    window.training_controller.failed.emit("PaDiM could not be trained", "details")
    _settle(window)
    assert started == [("padim", 5), ("patchcore", 5)]
    assert not dialogs
    assert compare.queue_status_label.text() == "Training model 2/3: PatchCore"

    # "Stop After Current Model" drops what has not started; the running model is left alone.
    compare.cancel_queue_button.click()
    assert window._comparison_queue == [] and window._comparison_active
    window.training_controller.failed.emit("PatchCore could not be trained", "details")
    _settle(window)

    assert not window._comparison_active
    assert len(started) == 2
    assert window.current_project.training == original, "the project's own model setting is put back"
    reloaded = ProjectManager(tmp_path / "projects").load_project(project.root_path)
    assert reloaded.training.model_name == "super_add"
    assert compare.queue_status_label.text().startswith("Comparison finished. Could not train: ")
    assert titles[window.navigation.currentRow()] == "Compare Models"
    assert compare.train_button.isEnabled()


def test_cancelling_training_ends_the_comparison(application, window: MainWindow, tmp_path: Path, monkeypatch) -> None:
    project = _project_with_images(window, tmp_path)
    started: list[Path] = []
    monkeypatch.setattr(window.training_controller, "start", lambda snapshot: started.append(Path(snapshot)))

    window._start_model_comparison(["padim", "patchcore"])
    _settle(window)
    assert len(started) == 1 and window._comparison_active

    window.training_controller.cancelled.emit()
    _settle(window)

    assert len(started) == 1, "the next model is not started after a cancel"
    assert not window._comparison_active
    assert window.current_project.training.model_name == "super_add"
    assert window.compare_page.queue_status_label.text().startswith("Comparison stopped")
    assert project.last_training_status == "Cancelled"


def test_comparison_needs_a_project_with_good_images(application, window: MainWindow, monkeypatch) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "information", lambda _parent, title, _text, *_args: messages.append(title)
    )
    started: list[object] = []
    monkeypatch.setattr(window.training_controller, "start", started.append)

    window._start_model_comparison(["padim"])
    assert messages == ["No Project"]

    window._set_current_project(window.project_manager.create_project("empty"))
    window._start_model_comparison(["padim"])
    assert messages == ["No Project", "Good Images Needed"]
    assert not started and not window._comparison_active


def test_invalid_data_stops_the_comparison_instead_of_looping(
    application, window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    _project_with_images(window, tmp_path)
    for image in (tmp_path / "good").iterdir():
        image.unlink()
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda _parent, title, _text, *_args: warnings.append(title)
    )
    started: list[object] = []
    monkeypatch.setattr(window.training_controller, "start", started.append)

    window._start_model_comparison(["padim", "patchcore"])
    _settle(window)

    assert not started
    assert len(warnings) == 1, "the problem is reported once, not once per queued model"
    assert not window._comparison_active
    assert window.current_project.training.model_name == "super_add"


def test_use_this_model_shows_the_run_and_remembers_it(application, window: MainWindow, tmp_path: Path, monkeypatch) -> None:
    project = _project_with_images(window, tmp_path)
    roi_hash = inspection_region_hash(project.inspection_region)
    policy = preprocessing_hash(project.preprocessing)
    padim = _write_run(project.root_path, "2026-01-01_00-00-00_padim", "padim", roi_hash=roi_hash, policy=policy, mtime=1_000)
    _write_run(project.root_path, "2026-01-02_00-00-00_patchcore", "patchcore", roi_hash=roi_hash, policy=policy, mtime=2_000)
    stale = _write_run(project.root_path, "2026-01-03_00-00-00_padim", "padim", roi_hash="another-region", policy=policy, mtime=3_000)
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda _parent, title, _text, *_args: warnings.append(title)
    )
    monkeypatch.setattr(window, "_set_inference_run", lambda _path, show_error: False)
    window._refresh_project_views()
    assert window.results_page.current_run.run_name == "2026-01-02_00-00-00_patchcore", "newest valid run by default"

    window._show_page("Compare Models")
    assert window.wait_for_background_reads()
    compare = window.compare_page
    row = [run.run_name for run in compare.runs()].index(padim.name)
    compare.runs_table.selectRow(row)
    compare.use_run_button.click()

    assert not warnings
    assert window.current_project.selected_run == padim.name
    assert window.current_project.training.model_name == "padim"
    assert window.current_project.training.split_seed == 5, "only the model identity is copied from the run"
    assert window.results_page.current_run.run_name == padim.name
    assert [title for title, _ in window.PAGE_DEFINITIONS][window.navigation.currentRow()] == "Results"

    # The choice survives closing and reopening the project.
    reloaded = ProjectManager(tmp_path / "projects").load_project(project.root_path)
    assert reloaded.selected_run == padim.name and reloaded.training.model_name == "padim"
    window._set_current_project(reloaded)
    assert window.results_page.current_run.run_name == padim.name

    # A run trained with another inspection region cannot become the project's model.
    window._use_compared_run(stale)
    assert warnings == ["Could Not Use This Model"]
    assert window.current_project.selected_run == padim.name

    # A run outside this project is refused as well.
    outside = _write_run(tmp_path / "elsewhere", "2026-01-04_00-00-00_padim", "padim", roi_hash=roi_hash, policy=policy)
    window._use_compared_run(outside)
    assert warnings == ["Could Not Use This Model"] * 2


def test_results_compare_button_opens_the_comparison_page(application, window: MainWindow) -> None:
    titles = [title for title, _ in window.PAGE_DEFINITIONS]
    assert "Compare Models" in window.SIMPLE_MODE_PAGES

    window.results_page.compare_button.click()

    assert titles[window.navigation.currentRow()] == "Compare Models"
    assert not window.compare_page.train_button.isEnabled(), "no project is open yet"
