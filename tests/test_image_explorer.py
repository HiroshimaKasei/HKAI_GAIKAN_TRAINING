"""Image Explorer: what it lists, what it claims about each image, and that it never blocks or edits."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QDeadlineTimer, QSize
from PySide6.QtWidgets import QApplication

from app.core.dataset_manager import DatasetManager
from app.core.image_explorer import (
    NG,
    OK,
    OUTCOME_CORRECT,
    OUTCOME_FALSE_ALARM,
    OUTCOME_MISSED,
    OUTCOME_NOT_TESTED,
    SPLIT_CALIBRATION,
    SPLIT_FINAL_TEST,
    SPLIT_TRAINING,
    SPLIT_UNASSIGNED,
    ExplorerImage,
    attach_run,
    collect_project_images,
    count_images,
    filter_images,
    read_manifest_roles,
    split_of_manifest_role,
)
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.dataset_config import DatasetConfig, DatasetRole, FolderImportMode
from app.models.prediction_result import PredictionResult
from app.models.training_run import TrainingRun
from app.ui.main_window import MainWindow
from app.ui.pages.explorer_page import (
    ANY_SPLIT,
    VIEW_HEATMAP,
    VIEW_MASK,
    VIEW_ORIGINAL,
    VIEW_OVERLAY,
    ExplorerPage,
    mask_overlay,
    read_scaled_image,
)


def _images(folder: Path, names: list[str], color: tuple[int, int, int] = (40, 160, 90), size=(96, 64)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", size, color=color).save(folder / name)
    return folder


@pytest.fixture()
def dataset(tmp_path: Path) -> tuple[DatasetConfig, Path, Path, Path]:
    good = _images(tmp_path / "good", [f"good_{index}.png" for index in range(5)])
    defect = _images(tmp_path / "defect", ["scratch.png", "dent.png", "stain.png"], color=(200, 40, 40))
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.new("L", (96, 64), color=255).save(masks / "scratch_mask.png")
    Image.new("L", (96, 64), color=255).save(masks / "dent.png")
    (good / "notes.txt").write_text("not an image", encoding="utf-8")
    config = DatasetConfig()
    manager = DatasetManager()
    manager.assign_folder(config, DatasetRole.OK_TRAIN, good, FolderImportMode.REFERENCE)
    manager.assign_folder(config, DatasetRole.NG_TEST, defect, FolderImportMode.REFERENCE)
    manager.assign_folder(config, DatasetRole.MASKS, masks, FolderImportMode.REFERENCE)
    return config, good, defect, masks


def _prediction(path: Path, truth: str, predicted: str, score: float, **extra: str) -> PredictionResult:
    return PredictionResult(
        source_path=str(path), predicted_label=predicted, ground_truth_label=truth, anomaly_score=score,
        threshold=0.5, **extra,
    )


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------------- core


def test_ground_truth_comes_from_the_folder_and_masks_from_their_names(dataset) -> None:
    config, good, defect, masks = dataset
    before = sorted(path.name for folder in (good, defect, masks) for path in folder.iterdir())

    images = collect_project_images(config)

    assert [image.ground_truth for image in images] == [OK] * 5 + [NG] * 3
    assert all(image.path.suffix == ".png" for image in images)
    assert {image.folder_role for image in images} == {DatasetRole.OK_TRAIN.value, DatasetRole.NG_TEST.value}
    by_name = {image.path.name: image for image in images}
    assert by_name["scratch.png"].mask_path == (masks / "scratch_mask.png").resolve()
    assert by_name["dent.png"].mask_path == (masks / "dent.png").resolve()
    assert by_name["stain.png"].mask_path is None
    assert by_name["good_0.png"].mask_path is None
    # Nothing is known about use or results until a run says so.
    assert all(image.split == SPLIT_UNASSIGNED and image.outcome == OUTCOME_NOT_TESTED for image in images)
    assert sorted(path.name for folder in (good, defect, masks) for path in folder.iterdir()) == before


def test_listing_stops_when_cancelled_and_survives_a_missing_folder(dataset, tmp_path: Path) -> None:
    config, _good, defect, _masks = dataset

    assert collect_project_images(config, cancelled=lambda: True) == []

    config.folders[DatasetRole.OK_TRAIN].path = str(tmp_path / "moved-away")
    remaining = collect_project_images(config)
    assert [image.path.parent for image in remaining] == [defect.resolve()] * 3


def test_run_manifest_and_predictions_are_attached_by_file_path(dataset, tmp_path: Path) -> None:
    config, good, defect, _masks = dataset
    run = tmp_path / "run"
    run.mkdir()
    removed = tmp_path / "old" / "gone.png"
    records = [
        {"path": str(good / "good_0.png"), "dataset_role": "training_ok"},
        {"path": str(good / "good_1.png"), "dataset_role": "validation_ok"},
        # Windows paths compare without case; the manifest may spell the drive differently.
        {"path": str(good / "good_2.png").upper(), "dataset_role": "final_test_ok"},
        {"path": str(good / "good_3.png"), "dataset_role": "final_test_ok"},
        {"path": str(defect / "scratch.png"), "dataset_role": "final_test_ng"},
        {"path": str(defect / "dent.png"), "dataset_role": "validation_ng"},
        {"path": str(removed), "dataset_role": "final_test_ng"},
    ]
    (run / "dataset_manifest.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    predictions = [
        _prediction(good / "good_2.png", "OK", "OK", 0.1),
        _prediction(good / "good_3.png", "OK", "NG", 0.8),
        _prediction(defect / "scratch.png", "NG", "OK", 0.2),
        _prediction(removed, "NG", "NG", 0.9),
    ]

    images = attach_run(collect_project_images(config), read_manifest_roles(run), predictions)

    by_name = {image.path.name: image for image in images}
    assert by_name["good_0.png"].split == SPLIT_TRAINING
    assert by_name["good_1.png"].split == SPLIT_CALIBRATION
    assert by_name["good_2.png"].split == SPLIT_FINAL_TEST and by_name["good_2.png"].outcome == OUTCOME_CORRECT
    assert by_name["good_3.png"].outcome == OUTCOME_FALSE_ALARM
    assert by_name["scratch.png"].outcome == OUTCOME_MISSED
    assert by_name["dent.png"].split == SPLIT_CALIBRATION and by_name["dent.png"].outcome == OUTCOME_NOT_TESTED
    assert by_name["good_4.png"].split == SPLIT_UNASSIGNED
    assert by_name["stain.png"].split == SPLIT_UNASSIGNED
    # An image the run used that has since left the folders stays visible as run evidence.
    assert by_name["gone.png"].ground_truth == NG and by_name["gone.png"].outcome == OUTCOME_CORRECT
    counts = count_images(images)
    assert (counts.good, counts.defect, counts.with_mask) == (5, 4, 2)
    assert (counts.tested, counts.false_alarms, counts.missed) == (4, 1, 1)


def test_unreadable_manifest_means_no_split_information(tmp_path: Path) -> None:
    assert read_manifest_roles(tmp_path) == {}
    (tmp_path / "dataset_manifest.json").write_text("{broken", encoding="utf-8")
    assert read_manifest_roles(tmp_path) == {}
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"records": "none"}), encoding="utf-8")
    assert read_manifest_roles(tmp_path) == {}
    assert split_of_manifest_role("training_ok") == SPLIT_TRAINING
    assert split_of_manifest_role("something_else") == SPLIT_UNASSIGNED


def test_filters_combine(dataset) -> None:
    config, good, defect, _masks = dataset
    images = collect_project_images(config)
    images = attach_run(
        images,
        {os.path.normcase(str((defect / "scratch.png").resolve())): "final_test_ng"},
        [_prediction(defect / "scratch.png", "NG", "OK", 0.2)],
    )

    assert len(filter_images(images)) == 8
    assert len(filter_images(images, ground_truth=OK)) == 5
    assert [image.path.name for image in filter_images(images, ground_truth=NG, split=SPLIT_FINAL_TEST)] == ["scratch.png"]
    assert [image.path.name for image in filter_images(images, outcome=OUTCOME_MISSED)] == ["scratch.png"]
    assert len(filter_images(images, split=SPLIT_UNASSIGNED)) == 7
    assert [image.path.name for image in filter_images(images, text="DENT")] == ["dent.png"]
    assert filter_images(images, ground_truth=OK, outcome=OUTCOME_MISSED) == []


# ---------------------------------------------------------------------- page


def _run_views(tmp_path: Path, defect: Path) -> PredictionResult:
    artifacts = _images(tmp_path / "artifacts", ["heat.png", "overlay.png"], color=(250, 120, 0))
    return _prediction(
        defect / "scratch.png", "NG", "NG", 0.9,
        anomaly_map=str(artifacts / "heat.png"), overlay_image=str(artifacts / "overlay.png"),
    )


def test_page_shows_ground_truth_result_and_available_views(application, dataset, tmp_path: Path) -> None:
    config, good, defect, _masks = dataset
    prediction = _run_views(tmp_path, defect)
    roles = {os.path.normcase(str((defect / "scratch.png").resolve())): "final_test_ng"}
    images = attach_run(collect_project_images(config), roles, [prediction])
    page = ExplorerPage()
    page.resize(1500, 900)

    page.set_images(images, "PaDiM  2026-01-01 10:00")

    assert len(page.shown_images()) == 8
    assert "8 / 8" in page.summary_label.text() and "PaDiM" in page.summary_label.text()
    assert page.empty_label.isHidden()
    # The first image is selected, so the detail panel is never blank when images exist.
    assert page.current_image() is not None and page.current_image().path.name == "good_0.png"
    assert page.ground_truth_label.text() == "Good (OK)" and page.ground_truth_label.property("state") == "ok"
    assert page.outcome_label.text() == "Not tested"
    assert page.available_views() == [VIEW_ORIGINAL]
    assert not page.view_buttons[VIEW_HEATMAP].isEnabled()
    assert page.size_label.text() == "96 x 64"

    assert page.select_path((defect / "scratch.png").resolve())
    assert page.ground_truth_label.text() == "Defect (NG)" and page.ground_truth_label.property("state") == "error"
    assert page.outcome_label.text() == "Correct"
    assert "NG" in page.decision_label.text() and "0.9" in page.decision_label.text()
    assert page.usage_label.text().startswith("Final test")
    assert page.available_views() == [VIEW_ORIGINAL, VIEW_HEATMAP, VIEW_OVERLAY, VIEW_MASK]
    for view in (VIEW_HEATMAP, VIEW_OVERLAY, VIEW_MASK, VIEW_ORIGINAL):
        page.set_view(view)
        assert page.view() == view and not page.preview.pixmap().isNull()

    # Choosing a view the next image does not have falls back to the original instead of a blank panel.
    page.set_view(VIEW_MASK)
    page.select_path((defect / "stain.png").resolve())
    assert page.view() == VIEW_ORIGINAL and not page.preview.pixmap().isNull()
    page.stop()


def test_page_filters_and_explains_empty_states(application, dataset) -> None:
    config, _good, defect, _masks = dataset
    page = ExplorerPage()

    assert "Open or create a project" in page.empty_label.text()
    assert page.current_image() is None and not page.open_folder_button.isEnabled()

    page.set_images(collect_project_images(config))
    page.set_filters(ground_truth=NG)
    assert [image.path.name for image in page.shown_images()] == ["dent.png", "scratch.png", "stain.png"]
    assert "3 / 8" in page.summary_label.text()

    page.search_edit.setText("scr")
    assert [image.path.name for image in page.shown_images()] == ["scratch.png"]

    page.search_edit.setText("no such file")
    assert page.shown_images() == [] and page.current_image() is None
    assert page.empty_label.text() == "No images match the filters." and not page.empty_label.isHidden()

    page.search_edit.clear()
    page.set_filters(ground_truth="", split=ANY_SPLIT, outcome=OUTCOME_FALSE_ALARM)
    assert page.shown_images() == []
    page.set_filters()
    assert len(page.shown_images()) == 8

    page.set_images([], empty_reason="Open or create a project to see its images.")
    assert page.summary_label.text() == ""
    page.stop()


def test_thumbnails_are_decoded_off_the_ui_thread_and_scaled(application, dataset, tmp_path: Path) -> None:
    config, _good, _defect, _masks = dataset
    big = tmp_path / "big.png"
    Image.new("RGB", (2400, 1200), color=(10, 20, 30)).save(big)
    page = ExplorerPage()
    page.set_images([*collect_project_images(config), ExplorerImage(path=big, ground_truth=OK)])
    model = page.model

    # The first request only queues the decode: nothing is read on the calling thread.
    assert model.thumbnail(big) is None
    assert model.wait_for_thumbnails()
    deadline = QDeadlineTimer(5000)
    while model.thumbnail(big) is None and not deadline.hasExpired():
        QCoreApplication.processEvents()
    thumbnail = model.thumbnail(big)
    assert thumbnail is not None and not thumbnail.isNull()
    assert thumbnail.width() <= 160 and thumbnail.height() <= 116
    assert thumbnail.width() / thumbnail.height() == pytest.approx(2.0, abs=0.05)

    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    assert read_scaled_image(str(broken), QSize(160, 116)).isNull()
    page.stop()


def test_mask_overlay_tints_only_the_marked_area(application, tmp_path: Path) -> None:
    Image.new("RGB", (40, 20), color=(100, 100, 100)).save(tmp_path / "image.png")
    mask = Image.new("L", (40, 20), color=0)
    mask.paste(255, (20, 0, 40, 20))
    mask.save(tmp_path / "mask.png")

    result = mask_overlay(
        read_scaled_image(str(tmp_path / "image.png"), QSize(100, 100)),
        read_scaled_image(str(tmp_path / "mask.png"), QSize(100, 100)),
        "#e5534b",
    )

    untouched, tinted = result.pixelColor(5, 10), result.pixelColor(35, 10)
    assert (untouched.red(), untouched.green(), untouched.blue()) == (100, 100, 100)
    assert tinted.red() > 150 and tinted.green() < 100


# --------------------------------------------------------------- main window


def test_window_lists_project_images_in_the_background_and_follows_results(
    application, dataset, tmp_path: Path
) -> None:
    config, good, defect, _masks = dataset
    manager = ProjectManager(tmp_path / "projects")
    window = MainWindow(SettingsManager(), manager)
    project = manager.create_project("explorer")
    project.dataset = config
    window._set_current_project(project)
    explorer = window.explorer_page
    titles = [title for title, _ in window.PAGE_DEFINITIONS]
    assert "Image Explorer" in window.SIMPLE_MODE_PAGES
    assert not window.navigation.item(titles.index("Image Explorer")).isHidden()

    # Nothing is listed until the page is opened; then the listing runs on a worker thread.
    assert explorer.all_images() == []
    window._show_page("Image Explorer")
    assert "explorer" in window._quiet_tasks
    assert window.wait_for_background_reads()
    assert len(explorer.all_images()) == 8
    assert [image.ground_truth for image in explorer.all_images()].count(NG) == 3

    # The Results button opens the explorer on the images the displayed run was tested with.
    run_directory = project.root_path / "runs" / "2026-01-01_00-00-00_padim"
    run_directory.mkdir(parents=True)
    (run_directory / "dataset_manifest.json").write_text(
        json.dumps({"records": [
            {"path": str(good / "good_0.png"), "dataset_role": "final_test_ok"},
            {"path": str(defect / "scratch.png"), "dataset_role": "final_test_ng"},
        ]}),
        encoding="utf-8",
    )
    window.results_page.set_training_run(TrainingRun(
        run_name=run_directory.name, run_dir=str(run_directory), model_name="padim", device="cpu",
        predictions=[
            _prediction(good / "good_0.png", "OK", "OK", 0.1),
            _prediction(defect / "scratch.png", "NG", "OK", 0.2),
        ],
    ))
    window._show_page("Results")
    window.results_page.explore_images_button.click()
    assert window.wait_for_background_reads()

    assert titles[window.navigation.currentRow()] == "Image Explorer"
    assert sorted(image.path.name for image in explorer.shown_images()) == ["good_0.png", "scratch.png"]
    assert {image.path.name: image.outcome for image in explorer.shown_images()} == {
        "good_0.png": OUTCOME_CORRECT, "scratch.png": OUTCOME_MISSED,
    }
    assert "PaDiM" in explorer.summary_label.text()

    window.set_ui_language("ja")
    assert "正常" in explorer.summary_label.text()
    window.close()
    assert not window._quiet_tasks
