"""The image viewer on the Results page: tested images and testing new ones with the trained model."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QColor, QDropEvent, QImage
from PySide6.QtWidgets import QApplication

from app.core.image_explorer import OUTCOME_CORRECT, OUTCOME_FALSE_ALARM, OUTCOME_MISSED
from app.core.project_manager import ProjectManager
from app.core.result_viewer import (
    OUTCOME_UNKNOWN,
    decision_counts,
    final_test_images,
    is_testable_path,
    viewer_image,
    viewer_outcome,
    with_tested_image,
)
from app.core.settings_manager import SettingsManager
from app.models.prediction_result import PredictionResult
from app.models.training_run import TrainingRun
from app.ui import main_window as main_window_module
from app.ui.main_window import MainWindow
from app.ui.pages.results_page import ResultsPage
from app.ui.result_viewer import SOURCE_FINAL_TEST, SOURCE_NEW, ResultViewer


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


def _picture(path: Path, color: str = "#808080") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(32, 24, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path))
    return path


def _prediction(
    name: str, score: float, truth: str = "", threshold: float = 0.5, folder: Path = Path("C:/images"), **files: str
) -> PredictionResult:
    return PredictionResult(
        source_path=str(folder / name),
        predicted_label="NG" if score >= threshold else "OK",
        ground_truth_label=truth or "Unknown",
        anomaly_score=score,
        threshold=threshold,
        **files,
    )


def _run(run_dir: Path | str, predictions: list[PredictionResult]) -> TrainingRun:
    return TrainingRun(
        run_name="2026-01-01_00-00-00_padim",
        run_dir=str(run_dir),
        model_name="padim",
        device="cpu",
        quality_status="PASS",
        metrics={"NG Tested": 2, "NG Detected": 1, "OK Tested": 2, "OK Correct": 1},
        predictions=predictions,
    )


# --------------------------------------------------------------------- lists


def test_final_test_images_show_mistakes_first_then_the_highest_scores() -> None:
    predictions = [
        _prediction("good_low.png", 0.10, "OK"),
        _prediction("defect_high.png", 0.90, "NG"),
        _prediction("good_false_alarm.png", 0.60, "OK"),
        _prediction("defect_missed.png", 0.40, "NG"),
        _prediction("good_mid.png", 0.30, "OK"),
    ]

    names = [image.path.name for image in final_test_images(predictions)]

    assert names == ["good_false_alarm.png", "defect_missed.png", "defect_high.png", "good_mid.png", "good_low.png"]


def test_outcome_is_only_judged_where_the_ground_truth_is_known() -> None:
    assert viewer_outcome(viewer_image(_prediction("a.png", 0.9, "NG"), final_test=True)) == OUTCOME_CORRECT
    assert viewer_outcome(viewer_image(_prediction("b.png", 0.9, "OK"), final_test=True)) == OUTCOME_FALSE_ALARM
    assert viewer_outcome(viewer_image(_prediction("c.png", 0.1, "NG"), final_test=True)) == OUTCOME_MISSED
    # An image tested afterwards has no ground truth: right or wrong is not claimed.
    tested = viewer_image(_prediction("new.png", 0.9))
    assert tested.ground_truth == ""
    assert viewer_outcome(tested) == OUTCOME_UNKNOWN


def test_a_running_test_keeps_its_order_ahead_of_earlier_tests_and_replaces_repeats() -> None:
    earlier = [viewer_image(_prediction("old_1.png", 0.2)), viewer_image(_prediction("again.png", 0.2))]

    images = with_tested_image(earlier, _prediction("first.png", 0.1), 0)
    images = with_tested_image(images, _prediction("again.png", 0.8), 1)
    images = with_tested_image(images, _prediction("third.png", 0.7), 2)

    assert [image.path.name for image in images] == ["first.png", "again.png", "third.png", "old_1.png"]
    assert images[1].prediction.anomaly_score == 0.8
    assert decision_counts(images).ok == 2 and decision_counts(images).ng == 2


def test_only_images_and_folders_can_be_tested(tmp_path: Path) -> None:
    assert is_testable_path(_picture(tmp_path / "part.png"))
    assert is_testable_path(tmp_path)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert not is_testable_path(tmp_path / "notes.txt")
    assert not is_testable_path(tmp_path / "missing.png")


# ---------------------------------------------------------------- the viewer


def test_results_page_shows_the_final_test_images_of_the_displayed_run(application, tmp_path: Path) -> None:
    folder = tmp_path / "images"
    overlay = _picture(tmp_path / "run" / "overlay_defect.png", "#ff0000")
    _picture(folder / "defect.png")
    _picture(folder / "good.png")
    page = ResultsPage()
    viewer = page.viewer

    assert viewer.shown_images() == []
    assert not viewer.test_image_button.isEnabled()
    assert "Train a model first" in viewer.preview.message()

    page.set_training_run(
        _run(
            tmp_path / "run",
            [
                _prediction("good.png", 0.1, "OK", folder=folder),
                _prediction("defect.png", 0.9, "NG", folder=folder, overlay_image=str(overlay)),
            ],
        )
    )

    assert viewer.source() == SOURCE_FINAL_TEST
    assert [image.path.name for image in viewer.shown_images()] == ["defect.png", "good.png"]
    # The first image is selected and shown as an overlay, the most telling view.
    assert viewer.current_image().path.name == "defect.png"
    assert viewer.view() == "overlay"
    assert not viewer.preview.pixmap().isNull()
    assert viewer.decision_badge.text() == "NG" and viewer.decision_badge.property("state") == "error"
    assert viewer.outcome_badge.text() == "Correct" and not viewer.outcome_badge.isHidden()
    assert "Score 0.9" in viewer.score_label.text() and "Threshold 0.5" in viewer.score_label.text()
    assert viewer.file_label.text() == "defect.png"
    assert viewer.file_label.toolTip() == str(folder / "defect.png")
    assert viewer.count_label.text() == "2 images    OK 1 / NG 1"
    assert viewer.test_image_button.isEnabled() and viewer.test_folder_button.isEnabled()

    # An image without stored heat map or overlay falls back to the original.
    viewer.select_path(folder / "good.png")
    assert viewer.view() == "original"
    assert viewer.available_views() == ["original"]
    assert not viewer.view_buttons["overlay"].isEnabled()

    page.clear_results()
    assert viewer.shown_images() == []
    assert not viewer.test_image_button.isEnabled()


def test_a_run_whose_folder_is_missing_shows_its_images_but_cannot_test(application) -> None:
    page = ResultsPage()

    page.set_training_run(_run("C:/missing/run", [_prediction("a.png", 0.9, "NG")]))

    assert len(page.viewer.final_test_images()) == 1
    assert not page.viewer.can_test()
    assert not page.viewer.test_image_button.isEnabled()
    page.viewer.show_source(SOURCE_NEW)
    assert "was not found" in page.viewer.preview.message()


def test_testing_new_images_lists_each_answer_and_reports_the_total(application, tmp_path: Path) -> None:
    page = ResultsPage()
    page.set_training_run(_run(tmp_path, [_prediction("final.png", 0.9, "NG")]))
    viewer = page.viewer

    viewer.begin_test()

    assert viewer.source() == SOURCE_NEW and viewer.is_running()
    assert viewer.test_state() == "running"
    assert viewer.status_text() == "Loading the model..."
    assert viewer.cancel_button.isVisibleTo(viewer) and not viewer.test_image_button.isVisibleTo(viewer)
    assert not viewer.can_test()

    viewer.set_test_progress(0, 2)
    viewer.add_tested_prediction(_prediction("part_1.png", 0.2))
    viewer.set_test_progress(1, 2)
    viewer.add_tested_prediction(_prediction("part_2.png", 0.8))
    viewer.set_test_progress(2, 2)
    assert viewer.status_text() == "Testing images: 2 / 2"
    # In the order the model judged them; the first answer stays selected while more arrive.
    assert [image.path.name for image in viewer.shown_images()] == ["part_1.png", "part_2.png"]
    assert viewer.current_image().path.name == "part_1.png"
    # No ground truth for new images: no right/wrong badge.
    assert viewer.outcome_badge.isHidden()

    viewer.finish_test()
    viewer.set_running(False)

    assert viewer.test_state() == "done"
    assert viewer.status_text() == "Test finished: OK 1 / NG 1"
    assert viewer.test_image_button.isVisibleTo(viewer) and viewer.test_image_button.isEnabled()
    # The final-test images are still there, unchanged.
    viewer.show_source(SOURCE_FINAL_TEST)
    assert [image.path.name for image in viewer.shown_images()] == ["final.png"]

    # A second test puts its images ahead of the first test's.
    viewer.begin_test()
    viewer.add_tested_prediction(_prediction("part_3.png", 0.1))
    viewer.finish_test()
    viewer.set_running(False)
    assert [image.path.name for image in viewer.new_images()] == ["part_3.png", "part_1.png", "part_2.png"]
    assert viewer.status_text() == "Test finished: OK 1 / NG 0"


def test_a_stopped_or_broken_test_says_so(application, tmp_path: Path) -> None:
    page = ResultsPage()
    page.set_training_run(_run(tmp_path, []))
    viewer = page.viewer

    viewer.begin_test()
    viewer.cancel_button.click()
    viewer.set_running(False)
    assert viewer.test_state() == "stopped"
    assert viewer.status_text() == "Test stopped."

    # The worker ended without its completion message: never shown as finished.
    viewer.begin_test()
    viewer.set_running(False)
    assert viewer.test_state() == "failed"
    assert viewer.status_label.property("state") == "error"
    viewer.fail_test("Canonical checkpoint hash does not match run_manifest.json.")
    assert viewer.status_text() == "The test could not be run. Canonical checkpoint hash does not match run_manifest.json."


def test_new_images_belong_to_the_run_that_judged_them(application, tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    page = ResultsPage()
    page.set_training_run(_run(first, [_prediction("final.png", 0.9, "NG")]))
    page.viewer.begin_test()
    page.viewer.add_tested_prediction(_prediction("part.png", 0.2))
    page.viewer.finish_test()
    page.viewer.set_running(False)

    # The same run shown again (for example with a saved threshold revision) keeps them.
    page.display_threshold_revision("threshold-002", 0.4, None, [_prediction("final.png", 0.9, "NG", threshold=0.4)])
    assert [image.path.name for image in page.viewer.new_images()] == ["part.png"]

    page.set_training_run(_run(second, [_prediction("final.png", 0.9, "NG")]))
    assert page.viewer.new_images() == []


def test_an_image_or_folder_dropped_on_the_viewer_is_offered_for_testing(application, tmp_path: Path) -> None:
    viewer = ResultViewer()
    dropped: list[Path] = []
    viewer.path_dropped.connect(dropped.append)
    image = _picture(tmp_path / "part.png")

    def drop(path: Path) -> QDropEvent:
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(path))])
        event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, data, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        viewer.dropEvent(event)
        return event

    # No run displayed yet: nothing to test with.
    drop(image)
    assert dropped == []

    viewer.set_run(str(tmp_path), [])
    drop(image)
    drop(tmp_path)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    drop(tmp_path / "notes.txt")
    assert dropped == [image, tmp_path]


def test_viewer_texts_follow_the_language(application, tmp_path: Path) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    viewer = window.results_page.viewer
    window.results_page.set_training_run(_run(tmp_path, [_prediction("a.png", 0.9, "NG"), _prediction("b.png", 0.1, "OK")]))
    viewer.begin_test()
    viewer.add_tested_prediction(_prediction("new.png", 0.1))
    viewer.finish_test()
    viewer.set_running(False)
    viewer.show_source(SOURCE_FINAL_TEST)

    window.set_ui_language("ja")
    application.processEvents()

    assert viewer.title() == "画像で確認"
    assert viewer.source_buttons[SOURCE_FINAL_TEST].text() == "最終テスト画像"
    assert viewer.test_folder_button.text() == "フォルダーをテスト..."
    assert viewer.count_label.text() == "2 枚    OK 1 / NG 1"
    assert viewer.status_text() == "テスト完了: OK 1 / NG 0"
    assert viewer.score_label.text().startswith("スコア ")
    assert viewer.outcome_badge.text() == "正解"

    window.set_ui_language("en")
    application.processEvents()
    assert viewer.status_text() == "Test finished: OK 1 / NG 0"
    window.close()


def test_graphs_and_viewer_share_the_width_and_stack_when_it_is_too_narrow(application) -> None:
    page = ResultsPage()
    page.resize(1600, 900)
    page.show()
    application.processEvents()
    arrangement = page.charts_and_viewer
    needed = arrangement.side_by_side_width()
    # Both sides keep a comfortable width when side by side.
    assert needed >= arrangement.CHARTS_WIDTH + arrangement.VIEWER_WIDTH

    def set_width(width: int) -> int:
        """Resize the page so that the graphs-and-viewer area gets ``width``."""
        for _attempt in range(3):
            page.resize(page.width() + width - arrangement.width(), 900)
            application.processEvents()
        return arrangement.width()

    assert set_width(needed + 40) == needed + 40
    assert not arrangement.is_stacked()
    assert page.viewer.width() >= arrangement.VIEWER_WIDTH

    assert set_width(needed - 40) == needed - 40
    assert arrangement.is_stacked()
    assert arrangement.minimumHeight() > arrangement.SIDE_BY_SIDE_HEIGHT
    # Narrow enough to stack is still narrow enough not to need sideways scrolling.
    assert arrangement.minimumSizeHint().width() < needed

    # A little more room is needed to go back, so a scroll bar cannot make it flip back and forth.
    set_width(needed + 5)
    assert arrangement.is_stacked()
    set_width(needed + arrangement.HYSTERESIS + 5)
    assert not arrangement.is_stacked()
    page.close()


# ------------------------------------------------------------ the main window


class _FakeController:
    def __init__(self) -> None:
        self.started: list[tuple[Path, Path]] = []
        self.cancelled = 0

    def start(self, run_directory: Path, input_path: Path) -> None:
        self.started.append((run_directory, input_path))

    def cancel(self) -> None:
        self.cancelled += 1

    def is_busy(self) -> bool:
        return False


def test_home_test_new_images_opens_the_viewer_on_results(application, tmp_path: Path) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    window.results_page.set_training_run(_run(tmp_path, [_prediction("a.png", 0.9, "NG")]))

    window.home_page.test_images_button.click()
    application.processEvents()

    assert window.PAGE_DEFINITIONS[window.navigation.currentRow()][0] == "Results"
    assert window.results_page.result_tabs.currentIndex() == 0
    assert window.results_page.viewer.source() == SOURCE_NEW
    window.close()


def test_viewer_runs_the_displayed_model_and_refuses_when_it_should_not(
    application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    fake = _FakeController()
    window.viewer_test_controller = fake
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    window.results_page.set_training_run(_run(run_directory, [_prediction("a.png", 0.9, "NG")]))
    viewer = window.results_page.viewer
    part = _picture(tmp_path / "new" / "part.png")
    # Read from the run's manifest in real use; here only the comparison with the project matters.
    monkeypatch.setattr(main_window_module, "read_verified_inspection_region", lambda _directory: object())
    monkeypatch.setattr(main_window_module, "inspection_region_hash", lambda _region: "same")

    window._start_viewer_test(part)

    assert window.results_page.current_run_directory == run_directory
    assert fake.started == [(run_directory, part)]
    assert viewer.test_state() == "running" and viewer.source() == SOURCE_NEW
    viewer.set_running(False)

    # Never while a model is being trained.
    monkeypatch.setattr(window.training_controller, "is_busy", lambda: True)
    window._start_viewer_test(part)
    assert len(fake.started) == 1
    assert viewer.status_text() == "Wait until training has finished, then test images."
    assert viewer.status_label.property("state") == "warning"
    monkeypatch.setattr(window.training_controller, "is_busy", lambda: False)

    # Never with a model trained for another inspection region.
    window.current_project = type("Project", (), {"inspection_region": object()})()
    hashes = iter(["run", "project"])
    monkeypatch.setattr(main_window_module, "inspection_region_hash", lambda _region: next(hashes))
    window._start_viewer_test(part)
    assert len(fake.started) == 1
    assert "inspection region changed" in viewer.status_text()

    # A run whose manifest cannot be read is not offered to the worker either.
    window.current_project = None

    def unreadable(_directory: Path) -> object:
        raise ValueError("missing manifest")

    monkeypatch.setattr(main_window_module, "read_verified_inspection_region", unreadable)
    window._start_viewer_test(part)
    assert len(fake.started) == 1
    assert "incomplete" in viewer.status_text()
    window.current_project = None
    window.close()


def test_starting_training_stops_a_running_viewer_test(application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    fake = _FakeController()
    window.viewer_test_controller = fake
    window.current_project = window.project_manager.create_project("viewer")
    monkeypatch.setattr(window.training_controller, "start", lambda _snapshot: None)

    window._launch_training(tmp_path / "snapshot.json")

    assert fake.cancelled == 1
    window.close()
