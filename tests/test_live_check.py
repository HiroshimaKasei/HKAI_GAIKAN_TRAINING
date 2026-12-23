"""Live picture judged by a trained model: shared memory, worker, drawing and the Camera page.

The worker process is real, only its model is replaced: its score is the grey value of the picture,
so every test can tell exactly which picture an answer belongs to.  No camera of the PC is opened.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QDeadlineTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from app.camera.base import CameraFormat, CameraInfo
from app.camera.worker import CameraWorker
from app.core import live_check
from app.core.frame_inference import judge_frame
from app.core.live_check import CheckedArea, LiveCheckController, LiveJudgement, heat_picture, read_checked_area
from app.core.preprocessing_pipeline import PreprocessingPipeline
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.inspection_region import InspectionRegionConfig
from app.models.preprocessing_config import PreprocessingConfig
from app.models.training_run import TrainingRun
from app.ui.main_window import MainWindow
from app.ui.pages.camera_page import CHECK_WRONG_SIZE, LiveView
from test_camera import SimulatedCamera

ROOT = Path(__file__).resolve().parents[1]
INFO = CameraInfo("imaging_source", "sim-1", "Simulated", "001")

STAND_IN_WORKER = textwrap.dedent(
    """
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, {root!r})
    import numpy as np
    from app.workers import live_check_worker as worker

    class Judge:
        device, threshold = "cpu", 125.0
        def judge(self, picture, with_map):
            assert with_map
            value = float(picture[..., 0].mean())
            if value == {fail_at!r}:
                raise RuntimeError("The model broke.")
            return SimpleNamespace(score=SimpleNamespace(value=value), anomaly_map=np.full(picture.shape[:2], value / 250, np.float32))
        def is_ng(self, judgement):
            return judgement.score.value >= self.threshold

    worker.load_judge = lambda run_directory, picture: Judge()
    sys.exit(worker.main())
    """
)


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Let the controller start a worker without a real model."""

    def use(fail_at: float = -1.0) -> None:
        script = tmp_path / "stand_in_worker.py"
        script.write_text(STAND_IN_WORKER.format(root=str(ROOT), fail_at=fail_at), encoding="utf-8")
        monkeypatch.setattr(LiveCheckController, "WORKER", (str(script),))

    use()
    return use


def _wait(condition, timeout_ms: int = 60000) -> bool:
    deadline = QDeadlineTimer(timeout_ms)
    while not condition():
        if deadline.hasExpired():
            return False
        QApplication.processEvents()
        time.sleep(0.002)
    return True


# ---------------------------------------------------------- what is computed


def test_asking_for_the_map_does_not_change_the_score() -> None:
    class Network:
        pre_processor = None
        post_processor = None

        def model(self, batch):
            return {"pred_score": batch.new_tensor([0.75]), "anomaly_map": batch.mean(dim=1, keepdim=True)}

    pipeline = PreprocessingPipeline(InspectionRegionConfig(), PreprocessingConfig().resolve("padim", (64, 48)))
    frame = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)

    plain = judge_frame(Network(), pipeline, frame, "cpu")
    with_map = judge_frame(Network(), pipeline, frame, "cpu", with_map=True)

    assert plain.anomaly_map is None
    assert with_map.score == plain.score
    assert with_map.anomaly_map.shape == (48, 64)
    assert with_map.anomaly_map == pytest.approx(frame.mean(axis=2) / 255, abs=1e-5)


def test_the_heat_map_is_see_through_where_nothing_was_found() -> None:
    values = np.zeros((900, 1600), np.float32)
    values[:, 800:] = 0.9

    picture = heat_picture(values)

    assert picture.shape == (360, 640, 4) and picture.dtype == np.uint8
    assert picture[180, 100, 3] == 0
    assert picture[180, 500, 3] == int(live_check.HEAT_STRENGTH * 255)
    red, _green, blue, _alpha = picture[180, 500]
    assert red > 200 and blue < 60  # the colours of the Results page: high values are red
    # A small map is not enlarged; a value that is not a number is not drawn.
    small = heat_picture(np.array([[np.nan, 1.0]], np.float32))
    assert small.shape == (1, 2, 4) and small[0, 0, 3] == 0


def test_the_inspected_area_of_a_run_decides_which_pictures_fit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.core import run_artifacts

    region = InspectionRegionConfig(True, 640, 480, ((64, 48), (576, 48), (576, 432), (64, 432)))
    plan = PreprocessingConfig().resolve("padim", (320, 240))
    monkeypatch.setattr(run_artifacts, "read_verified_inspection_region", lambda _run: region)
    monkeypatch.setattr(run_artifacts, "read_verified_preprocessing_plan", lambda _run: plan)
    assert read_checked_area(tmp_path) == CheckedArea(640, 480, ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)), True)

    monkeypatch.setattr(run_artifacts, "read_verified_inspection_region", lambda _run: InspectionRegionConfig())
    assert read_checked_area(tmp_path) == CheckedArea(320, 240)

    monkeypatch.setattr(run_artifacts, "read_verified_preprocessing_plan", lambda _run: None)
    with pytest.raises(ValueError, match="Train the model again"):
        read_checked_area(tmp_path)


# ------------------------------------------------------------- how it is drawn


def _painted(view: LiveView) -> QImage:
    return view.grab().toImage()


def test_verdict_and_heat_map_are_drawn_on_the_right_spot_also_in_real_size(application) -> None:
    view = LiveView()
    view.resize(400, 400)
    grey = QImage(200, 200, QImage.Format.Format_BGR888)
    grey.fill(QColor(90, 90, 90))
    # The right half of the inspected area (which is the right half of the picture) is hot.
    heat = np.zeros((10, 10, 4), np.uint8)
    heat[:, 5:] = (255, 0, 0, 255)
    area = CheckedArea(200, 200, ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)), True)
    judgement = LiveJudgement(0.9, 0.5, True, heat)

    view.set_checked_image(grey, (0.0, 0.0, 1.0, 1.0), judgement, area)
    painted = _painted(view)  # the picture lies at 100..300 in the middle of the widget
    assert painted.pixelColor(275, 250) == QColor(255, 0, 0)
    assert painted.pixelColor(225, 250) == QColor(90, 90, 90)
    assert painted.pixelColor(150, 250) == QColor(90, 90, 90)
    assert painted.pixelColor(320, 250) != QColor(255, 0, 0)

    # A click shows the lower right quarter in real size: there the hot part begins in the middle.
    view._point = (0.75, 0.75)
    view.set_checked_image(grey, (0.5, 0.5, 0.5, 0.5), judgement, area)
    painted = _painted(view)
    assert painted.pixelColor(275, 250) == QColor(255, 0, 0)
    assert painted.pixelColor(150, 250) == QColor(90, 90, 90)

    view.set_heat_visible(False)
    assert _painted(view).pixelColor(275, 250) == QColor(90, 90, 90)
    # A picture without a verdict must not keep the one of the picture before.
    view.set_image(grey)
    assert view.judgement() is None


# ------------------------------------------------- the process with the model


def test_pictures_are_judged_one_at_a_time_and_nothing_is_left_behind(application, stand_in) -> None:
    controller = LiveCheckController()
    answers: list[LiveJudgement] = []
    states: list[bool] = []
    ready: list[str] = []
    controller.judged.connect(answers.append)
    controller.ready.connect(ready.append)
    controller.running_changed.connect(states.append)
    controller.start(Path("run"), CheckedArea(64, 48))
    with pytest.raises(RuntimeError):
        controller.start(Path("run"), CheckedArea(64, 48))

    assert controller.take(np.zeros((24, 32, 3), np.uint8)) == 0  # another size is never handed over
    number = controller.take(np.full((48, 64, 3), 10, np.uint8))
    assert number > 0
    assert controller.take(np.full((48, 64, 3), 20, np.uint8)) == 0  # the model is busy
    controller.ask(number + 1)  # a late picture of another check
    controller.ask(number)
    assert _wait(lambda: ready == ["cpu"]) and answers == []  # the first picture only loads the model

    for value in (30, 125, 200):
        assert _wait(lambda: controller.take(np.full((48, 64, 3), value, np.uint8)) == number)
        controller.ask(number)
        count = len(answers) + 1
        assert _wait(lambda: len(answers) == count)
    assert [answer.score for answer in answers] == [30, 125, 200]
    assert [answer.is_ng for answer in answers] == [False, True, True]  # NG from the threshold on
    assert answers[0].heat_rgba[0, 0, 3] == 0 and answers[2].heat_rgba[0, 0, 3] > 100
    assert controller.is_answering() and controller.rate > 0

    controller.stop()
    assert not controller.is_busy() and not controller.is_answering()
    assert controller._memory is None and controller.take(np.zeros((48, 64, 3), np.uint8)) == 0
    assert states == [True, False]


def test_a_model_that_breaks_is_reported(application, stand_in) -> None:
    stand_in(fail_at=77.0)
    controller = LiveCheckController()
    failures: list[str] = []
    controller.failed.connect(failures.append)
    controller.start(Path("run"), CheckedArea(64, 48))
    for _picture in range(2):
        assert _wait(lambda: (number := controller.take(np.full((48, 64, 3), 77, np.uint8))) and (controller.ask(number) or True))
    assert _wait(lambda: bool(failures))
    assert failures == ["The model broke."] and not controller.is_busy()


def test_the_worker_ends_when_the_window_is_gone(tmp_path: Path) -> None:
    """A window that crashed cannot stop its worker; the end of the input has to do it."""
    from multiprocessing.shared_memory import SharedMemory

    script = tmp_path / "stand_in_worker.py"
    script.write_text(STAND_IN_WORKER.format(root=str(ROOT), fail_at=-1.0), encoding="utf-8")
    memory = SharedMemory(create=True, size=64 * 48 * 3 + live_check.HEAT_BYTES)
    try:
        completed = subprocess.run(
            [sys.executable, str(script), "--run-dir", "run", "--memory", memory.name, "--width", "64", "--height", "48"],
            input=b"judge\njudge\n", capture_output=True, timeout=110,
        )
    finally:
        memory.close()
    assert completed.returncode == 0, completed.stderr
    kinds = [line for line in completed.stdout.decode().splitlines() if line.startswith('{"type"')]
    assert len(kinds) == 2 and '"ready"' in kinds[0] and '"judged"' in kinds[1]


# ------------------------------------------------------------------- the page


@pytest.fixture()
def live(application, stand_in, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A window with a trained run and a simulated camera whose pictures are plain grey values."""
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    camera = SimulatedCamera()
    page = window.camera_page
    page.worker_factory = lambda parent: CameraWorker(parent, search=lambda: ([INFO], []), open_device=lambda _info: camera)
    window.enable_cameras()
    window._set_current_project(window.project_manager.create_project("Bracket"))
    run_directory = window.current_project.root_path / "runs" / "2026-12-23_10-00-00_padim"
    run_directory.mkdir(parents=True)
    run = TrainingRun(run_directory.name, str(run_directory), "padim", "cuda", run_date="2026-12-23T10:00:00")
    monkeypatch.setattr("app.ui.main_window.read_checked_area", lambda _run: CheckedArea(64, 48))
    monkeypatch.setattr(window, "_viewer_test_problem", lambda _run: "")
    window.resize(1600, 900)
    window.show()
    yield window, page, camera, run
    window.close()


def test_without_a_trained_model_the_page_says_what_is_missing(live) -> None:
    window, page, _camera, _run = live
    window._show_page("Camera")
    assert "Train a model first" in page.check_label.text() and not page.check_button.isEnabled()


def test_from_the_results_to_verdicts_on_the_live_picture(live) -> None:
    window, page, camera, run = live
    window.results_page.set_training_run(run)
    window._show_page("Results")
    assert window.results_page.viewer.test_camera_button.isEnabled()

    window.results_page.viewer.test_camera_button.click()

    # One click: the page opens, the camera connects and the model starts.
    assert page.isVisible() and _wait(page.is_live) and _wait(lambda: page.check_state() == "loading")
    # The live picture goes on while the model is loading.
    assert _wait(lambda: not page.live_view.image().isNull()) and page.live_view.judgement() is None
    assert _wait(lambda: page.live_view.judgement() is not None)
    assert "PaDiM" in page.check_label.text() and page.score_area.isVisible()

    # Every verdict belongs to the picture it is shown on.
    seen = set()
    end = time.monotonic() + 10
    while len(seen) < 40 and time.monotonic() < end:
        QApplication.processEvents()
        judgement, image = page.live_view.judgement(), page.live_view.image()
        grey = image.pixelColor(image.width() // 2, image.height() // 2).red()
        assert judgement is not None and judgement.score == grey
        assert judgement.is_ng == (grey >= 125)
        seen.add(grey)
    assert len(seen) >= 40
    # Pictures can still be saved, for example one the model judged wrongly.
    page.ok_button.click()
    assert _wait(lambda: page.counts()["ok"] == 1)

    page.check_button.click()
    assert page.check_state() == "off" and not window.live_check_controller.is_busy()
    assert _wait(lambda: page.live_view.judgement() is None) and page.is_live()


def test_another_picture_size_pauses_the_check_until_it_fits_again(live) -> None:
    window, page, camera, run = live
    window.results_page.set_training_run(run)
    camera.format = "32x24"
    window._show_page("Camera")
    assert _wait(page.is_live) and page.check_button.isEnabled()

    page.check_button.click()
    wrong_size = CHECK_WRONG_SIZE.format(size="64 x 48")
    assert page.check_label.text() == wrong_size
    assert page.check_state() == "off" and not window.live_check_controller.is_busy()

    page.worker.set_format("64x48")
    assert _wait(lambda: page.live_view.judgement() is not None)
    page.worker.set_format("32x24")
    assert _wait(lambda: page.check_state() == "off")
    assert page.check_label.text() == wrong_size and not window.live_check_controller.is_busy()


def test_leaving_the_page_or_training_ends_the_check(live) -> None:
    window, page, camera, run = live
    window.results_page.set_training_run(run)
    window._show_page("Camera")
    assert _wait(page.is_live)
    page.check_button.click()
    assert _wait(lambda: page.live_view.judgement() is not None)

    window._show_page("Results")
    assert not window.live_check_controller.is_busy() and page.check_state() == "off"
    assert _wait(lambda: camera.closed)

    # A training that starts takes the GPU: nothing of the check may be left.
    window._show_page("Camera")
    assert _wait(page.is_live)
    page.check_button.click()
    assert page.check_state() == "loading"
    window.training_controller.start = lambda _snapshot: None
    window._launch_training(object())
    assert page.check_state() == "off" and not window.live_check_controller.is_busy()


def test_a_blocked_or_broken_check_explains_itself(live, stand_in, monkeypatch: pytest.MonkeyPatch) -> None:
    window, page, _camera, run = live
    window.results_page.set_training_run(run)
    window._show_page("Camera")
    assert _wait(page.is_live)
    monkeypatch.setattr(window, "_viewer_test_problem", lambda _run: "Wait until training has finished, then test images.")
    page.check_button.click()
    assert page.check_label.text().startswith("Wait until training") and page.check_state() == "off"

    monkeypatch.setattr(window, "_viewer_test_problem", lambda _run: "")
    stand_in(fail_at=50.0)
    window._set_language("ja") if hasattr(window, "_set_language") else window.language_buttons["ja"].click()
    page.check_button.click()
    assert _wait(lambda: "The model broke." in page.check_label.text())
    assert page.check_label.text().startswith("ライブ判定が終了しました") and page.check_label.property("state") == "error"
    assert page.check_button.isEnabled() and page.is_live()


def test_simulated_formats_match_the_sizes_used_here() -> None:
    assert [(item.width, item.height) for item in SimulatedCamera().formats()] == [(64, 48), (32, 24)]
    assert isinstance(SimulatedCamera().formats()[0], CameraFormat)
