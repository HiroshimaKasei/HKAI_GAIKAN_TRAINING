"""Speed Test: the clock and its rules, the worker's parts, the tab on Results and the window's refusals."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QDeadlineTimer
from PySide6.QtWidgets import QApplication

from app.core.frame_inference import judge_frame, scores_agree
from app.core.hardware import HardwareInfo
from app.core.preprocessing_pipeline import PreprocessingPipeline
from app.core.project_manager import ProjectManager
from app.core.result_parser import ResultParser
from app.core.settings_manager import SettingsManager
from app.core.speed_test import (
    RESULT_FOLDER,
    VERDICT_STABLE,
    VERDICT_TIGHT,
    VERDICT_TOO_SLOW,
    VERDICT_UNSTABLE,
    PacedImage,
    SpeedTestCancelled,
    SpeedTestRequest,
    SpeedTestResult,
    assess,
    format_milliseconds,
    latest_result,
    measure_at_target_rate,
    measure_back_to_back,
    round_down_fps,
    time_bars,
    write_result,
)
from app.core.speed_test_controller import SpeedTestController
from app.models.inspection_region import InspectionRegionConfig
from app.models.prediction_result import PredictionResult
from app.models.preprocessing_config import PreprocessingConfig
from app.models.training_run import TrainingRun
from app.ui.main_window import SPEED_TEST_RUNNING, MainWindow
from app.ui.speed_test_panel import SpeedTestPanel, rate_text


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


class _Clock:
    """An artificial clock: only judging and waiting take time."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 1e-7  # so that active waiting ends
        return self.now

    def wait(self, seconds: float) -> None:
        self.now += seconds

    def judge(self, times_ms):
        times = times_ms if callable(times_ms) else (lambda _index: times_ms)

        def judge_image(index: int) -> None:
            self.now += times(index) / 1000

        return judge_image


def _measure(times_ms, fps: float = 10.0, seconds: float = 3.0, back_to_back_ms: float | None = None) -> SpeedTestResult:
    clock, request = _Clock(), SpeedTestRequest(fps, seconds)
    images = measure_at_target_rate(clock.judge(times_ms), request, clock=clock, wait=clock.wait)
    typical = times_ms(1) if callable(times_ms) else times_ms
    return assess(request, images, [back_to_back_ms or typical] * 20, {"processor": "Test GPU", "device": "cuda"})


# --------------------------------------------------------------- the clock


def test_images_arrive_on_a_fixed_clock_and_the_test_takes_the_chosen_time() -> None:
    clock, request = _Clock(), SpeedTestRequest(20, 2)
    began = clock.now

    images = measure_at_target_rate(clock.judge(10), request, clock=clock, wait=clock.wait)

    assert len(images) == 40
    assert [round(image.arrival, 6) for image in images] == [round(index / 20, 6) for index in range(40)]
    # Never started before it arrived, and at once when it did.
    assert all(0 <= image.started - image.arrival < 0.001 for image in images)
    assert all(image.response_ms == pytest.approx(10, abs=0.5) for image in images)
    assert clock.now - began == pytest.approx(39 / 20 + 0.01, abs=0.01)


def test_a_model_that_is_too_slow_skips_images_instead_of_running_ever_later() -> None:
    clock, request = _Clock(), SpeedTestRequest(10, 3)
    began = clock.now

    # 250 ms of work every 100 ms: only the newest waiting image is judged.
    images = measure_at_target_rate(clock.judge(250), request, clock=clock, wait=clock.wait)

    assert len(images) == 30
    assert [round(image.arrival * 10) for image in images] == list(range(30))
    judged = [index for index, image in enumerate(images) if not image.skipped]
    assert judged[:5] == [0, 2, 5, 7, 10]
    # The test does not take 30 x 250 ms, and nobody waits longer than one period plus the work.
    assert clock.now - began < 3.4
    assert max(image.response_ms for image in images if not image.skipped) < 350 + 1


def test_back_to_back_runs_for_its_time_and_a_minimum_of_images() -> None:
    clock = _Clock()
    assert len(measure_back_to_back(clock.judge(10), seconds=1, minimum_images=20, clock=clock)) == pytest.approx(100, abs=1)
    slow = measure_back_to_back(clock.judge(500), seconds=1, minimum_images=20, clock=clock)
    assert len(slow) == 20 and slow[0] == pytest.approx(500, abs=0.1)


def test_both_measurements_stop_between_two_images() -> None:
    clock = _Clock()
    with pytest.raises(SpeedTestCancelled):
        measure_back_to_back(clock.judge(10), clock=clock, cancelled=lambda: True)
    with pytest.raises(SpeedTestCancelled):
        measure_at_target_rate(clock.judge(10), SpeedTestRequest(), clock=clock, wait=clock.wait, cancelled=lambda: True)


# --------------------------------------------------------------- the verdict


def test_verdict_stable_needs_every_image_in_time_with_reserve() -> None:
    result = _measure(40)

    assert result.verdict == VERDICT_STABLE
    assert (result.in_time, result.late, result.skipped, result.image_count) == (30, 0, 0, 30)
    assert result.typical_ms == pytest.approx(40, abs=0.1)
    # 80 % of a second / 40 ms, rounded down.
    assert result.steady_fps in (19.0, 20.0)
    assert result.fastest_fps == pytest.approx(25, abs=0.1)


def test_verdict_tight_when_the_reserve_is_gone_and_recommends_a_lower_rate() -> None:
    result = _measure(90)

    assert result.verdict == VERDICT_TIGHT and result.missed == 0
    assert result.steady_fps == pytest.approx(8.8, abs=0.11)
    assert result.steady_fps < result.target_fps


def test_one_disturbed_image_is_reported_and_never_called_steady() -> None:
    result = _measure(lambda index: 130 if index == 12 else 30)

    assert result.verdict == VERDICT_UNSTABLE
    assert (result.late, result.skipped) == (1, 0)
    assert result.slowest_ms == pytest.approx(130, abs=0.1)
    assert result.steady_fps < 10


def test_verdict_too_slow_recommends_what_the_model_can_do() -> None:
    result = _measure(250)

    assert result.verdict == VERDICT_TOO_SLOW
    assert result.skipped > 0 and result.in_time == 0
    assert result.steady_fps == pytest.approx(3.2, abs=0.11)


def test_a_rate_shown_to_be_steady_is_never_contradicted_by_the_estimate() -> None:
    """A GPU can be slower back to back than the estimate allows; the test at the rate itself decides."""
    result = _measure(40, fps=10.4, back_to_back_ms=79)

    assert result.verdict == VERDICT_STABLE
    assert result.steady_fps == 10.4


def test_an_image_finished_exactly_at_the_next_arrival_is_in_time() -> None:
    request = SpeedTestRequest(10, 1)
    images = [PacedImage(arrival=0.0, started=0.0, finished=0.1), PacedImage(arrival=1.0, started=1.0, finished=1.1002)]
    result = assess(request, images, [50.0])
    assert (result.in_time, result.late) == (1, 1)


@pytest.mark.parametrize("fps, expected", [(145.4, 145), (18.6, 18), (9.99, 9.9), (0.51, 0.5), (0.01, 0.1)])
def test_recommended_rates_are_rounded_down(fps: float, expected: float) -> None:
    assert round_down_fps(fps) == expected


@pytest.mark.parametrize("fps, seconds", [(0, 30), (-1, 30), (float("nan"), 30), (1000, 30), (10, 0)])
def test_impossible_requests_are_refused(fps: float, seconds: float) -> None:
    with pytest.raises(ValueError):
        SpeedTestRequest(fps, seconds)


# ------------------------------------------------------------ stored results


def test_result_survives_a_round_trip_and_the_newest_readable_one_is_used(tmp_path: Path) -> None:
    folder = tmp_path / RESULT_FOLDER
    older, newer = _measure(40), _measure(250)
    write_result(folder / "speed_test_2026-01-01_10-00-00.json", older)
    write_result(folder / "speed_test_2026-01-02_10-00-00.json", newer)

    loaded = latest_result(tmp_path)
    assert loaded.verdict == VERDICT_TOO_SLOW and loaded.details["processor"] == "Test GPU"
    assert len(loaded.images) == 30 and any(compute is None for _arrival, compute, _response in loaded.images)
    assert loaded.images[0][1] == pytest.approx(250, abs=0.1)

    # A damaged or foreign file is passed over, and the older benchmark's files are not touched.
    (folder / "speed_test_2026-01-03_10-00-00.json").write_text("{broken", encoding="utf-8")
    (folder / "industrial_benchmark_2026-01-04.json").write_text("{}", encoding="utf-8")
    assert latest_result(tmp_path).verdict == VERDICT_TOO_SLOW
    assert latest_result(tmp_path / "missing") is None


def test_inconsistent_results_are_refused() -> None:
    payload = _measure(40).to_dict()
    for change in ({"in_time": 5}, {"verdict": "great"}, {"speed_test_version": 99}):
        with pytest.raises(ValueError):
            SpeedTestResult.from_dict({**payload, **change})
    with pytest.raises(ValueError):
        SpeedTestResult.from_dict({key: value for key, value in payload.items() if key != "typical_ms"})


def test_graph_bars_never_hide_a_late_or_skipped_image() -> None:
    result = _measure(lambda index: 130 if index == 777 else 20, seconds=100)
    bars = time_bars(result, 50)

    assert len(bars) == 50 and sum(bar.count for bar in bars) == 1000
    assert [bar.missed for bar in bars if bar.missed] == [1]
    assert max(bar.slowest_ms for bar in bars) == pytest.approx(130, abs=0.1)
    # Too slow at every image: the bars show the model's own time, the same number the page states.
    slow = time_bars(_measure(250), 30)
    assert all(bar.missed == 1 for bar in slow)
    assert {None if bar.slowest_ms is None else round(bar.slowest_ms) for bar in slow} == {None, 250}


def test_an_image_that_only_waited_is_late_although_its_own_time_is_short(application) -> None:
    """95 ms, then 150 ms, then 90 ms: the third image is late because of the second."""
    result = _measure(lambda index: {1: 150, 2: 90}.get(index, 20), seconds=1)
    assert (result.late, result.slowest_ms) == (2, pytest.approx(150, abs=0.1))
    panel = SpeedTestPanel()
    panel.set_run("run", result)
    panel.chart.resize(700, 260)
    plot = panel.chart._plot_rect()
    assert "had to wait" in panel.chart.tooltip_at(plot.left() + 2.5 * plot.width() / 10)


# ----------------------------------------------- the computation being timed


class _Network:
    """Shaped like an Anomalib 2.9 module. Calling the module itself would do the work twice."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, ...]] = []
        self.pre_processor = type("Pre", (), {"transform": staticmethod(lambda batch: batch * 2)})()
        self.post_processor = lambda output: {**output, "pred_score": output["pred_score"] / 10}

    def model(self, batch):
        self.seen.append(tuple(batch.shape))
        self.maximum = float(batch.max())
        return {"pred_score": batch.new_tensor([5.0]), "anomaly_map": batch[:, :1]}

    def __call__(self, _batch):
        raise AssertionError("model(...) preprocesses and normalizes a second time")


@pytest.mark.parametrize("model_name, expected", [("padim", 0.5), ("super_add", 5.0)])
def test_a_frame_is_preprocessed_and_normalized_exactly_once(model_name: str, expected: float) -> None:
    """SuperADD decides on its raw score, the other models on the normalized one."""
    plan = PreprocessingConfig().resolve(model_name, (64, 48))
    network = _Network()

    judgement = judge_frame(network, PreprocessingPipeline(InspectionRegionConfig(), plan), np.full((48, 64, 3), 255, np.uint8), "cpu")

    assert judgement.score.value == pytest.approx(expected)
    assert len(network.seen) == 1 and network.seen[0][1] == 3
    assert network.maximum == pytest.approx(2.0)  # 255 -> 1.0, transformed once
    assert judgement.model_forward_ms is None  # no phase timing unless asked for


def test_a_tiled_frame_gets_the_score_the_inference_worker_gives_it(tmp_path: Path) -> None:
    """Large images are split into tiles; the decision then comes from the reassembled map."""
    import torch

    from app.core.prediction_adapter import PreprocessedPredictionAccumulator
    from app.models.preprocessing_config import TilingConfig

    config = PreprocessingConfig(tiling=TilingConfig(enabled=True, tile_width=64, tile_height=48, overlap_x=16))
    pipeline = PreprocessingPipeline(InspectionRegionConfig(), config.resolve("padim", (160, 48)))
    frame = np.random.default_rng(3).integers(0, 255, (48, 160, 3), dtype=np.uint8)
    tiles = pipeline.prepare_array(frame)
    assert len(tiles) > 1

    class Network:
        pre_processor = None
        post_processor = None

        def model(self, batch):
            maps = batch.mean(dim=1, keepdim=True)
            return {"pred_score": maps.amax(dim=(1, 2, 3)), "anomaly_map": maps}

    batch = torch.from_numpy(np.stack([tile.image_rgb for tile in tiles])).permute(0, 3, 1, 2).float() / 255
    staged = [(tmp_path / f"tile_{index}.png").resolve() for index in range(len(tiles))]
    source = (tmp_path / "frame.png").resolve()
    accumulator = PreprocessedPredictionAccumulator(
        dict.fromkeys(staged, source), {path: tile.tile for path, tile in zip(staged, tiles, strict=True)}, pipeline
    )
    (expected,) = accumulator.add_batch({"image_path": [str(path) for path in staged], **Network().model(batch)})

    judgement = judge_frame(Network(), pipeline, frame, "cpu")

    assert judgement.tile_count == len(tiles)
    assert judgement.score.value == pytest.approx(expected.score, abs=1e-6)
    assert judgement.score.semantic == expected.score_semantic


def test_a_computation_that_gives_another_score_is_recognized() -> None:
    assert scores_agree(0.2118, 0.2119)
    assert scores_agree(0.0, 0.0005)
    assert not scores_agree(0.2118, 0.5)


def test_worker_uses_the_final_test_images_that_exist(tmp_path: Path) -> None:
    from app.workers.speed_test_worker import MAXIMUM_IMAGES, test_image_paths

    names = [f"image_{index:03d}.png" for index in range(40)]
    for name in names[:36]:
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    run = _run(tmp_path, [_prediction(str(tmp_path / name)) for name in names])
    ResultParser().write_training_run(tmp_path / "results.json", run)

    paths = test_image_paths(tmp_path)

    assert len(paths) == MAXIMUM_IMAGES == len(set(paths))
    assert paths[0].name == names[0] and paths[-1].name > names[30]
    assert all(path.is_file() for path in paths)


# ------------------------------------------------------------------ the tab


def _prediction(path: str) -> PredictionResult:
    return PredictionResult(source_path=path, predicted_label="OK", ground_truth_label="OK", anomaly_score=0.1, threshold=0.5)


def _run(run_dir: Path, predictions: list[PredictionResult] | None = None) -> TrainingRun:
    return TrainingRun(
        run_name=run_dir.name, run_dir=str(run_dir), model_name="padim", device="cpu", quality_status="PASS", metrics={},
        predictions=predictions or [],
    )


def test_the_tab_asks_one_question_and_says_the_answer_first(application) -> None:
    panel = SpeedTestPanel()
    requests: list[SpeedTestRequest] = []
    panel.start_requested.connect(requests.append)
    assert not panel.start_button.isEnabled() and "Train a model first" in panel.status_text()

    panel.set_run("run")
    assert panel.start_button.isEnabled() and panel.status_text() == ""
    assert panel.result_area.isHidden()
    panel.target_spin.setValue(12.5)
    assert panel.period_label.text() == "= one image every 80 ms"
    panel.start_button.click()
    assert requests == [SpeedTestRequest(12.5, 30.0)]

    panel.begin()
    assert panel.stop_button.isVisibleTo(panel) and not panel.start_button.isVisibleTo(panel)
    assert not panel.target_spin.isEnabled()
    assert panel.status_text().startswith("Step 1 of 3")
    assert panel.result_area.isHidden()
    panel.set_progress("paced", 120, 300)
    assert panel.status_text() == "Step 3 of 3: images arrive at the target speed (120 of 300)"

    panel.finish(_measure(40))
    assert not panel.result_area.isHidden() and panel.start_button.isVisibleTo(panel)
    assert panel.verdict_label.text() == "✓ Fast enough. This PC keeps 10 FPS steadily: all 30 images were judged in time."
    assert panel.tiles["typical"].value_label.text() == "40.0 ms"
    assert panel.tiles["in_time"].value_label.text() == "30 / 30"
    assert "Test GPU" in panel.source_label.text() and "not included" in panel.source_label.text()

    panel.finish(_measure(250))
    assert panel.verdict_label.property("state") == "error"
    assert "Too slow for 10 FPS" in panel.verdict_label.text() and "can keep about 3." in panel.verdict_label.text()


def test_a_stopped_or_failed_test_keeps_the_earlier_result_and_says_what_happened(application) -> None:
    panel = SpeedTestPanel()
    panel.set_run("run", _measure(40))
    panel.begin()
    assert panel.result_area.isHidden()  # the earlier answer is not mistaken for the new one
    panel.stopped()
    assert not panel.result_area.isHidden()
    assert panel.status_text() == "Speed test stopped. Nothing was saved."
    assert panel.result().verdict == VERDICT_STABLE

    panel.begin()
    panel.fail("The test images of this run were not found on this PC.")
    assert panel.status_label.property("state") == "error"
    assert panel.status_text().endswith("were not found on this PC.")
    assert panel.start_button.isEnabled()


def test_a_result_from_another_graphics_card_is_marked(application) -> None:
    panel = SpeedTestPanel()
    panel.set_run("run", _measure(40))
    assert not panel.measured_on_other_hardware()  # not known yet what this PC has
    panel.set_current_gpu("Test GPU")
    assert not panel.measured_on_other_hardware()
    panel.set_current_gpu("Other GPU")
    assert "another graphics card" in panel.source_label.text()


def test_graph_shows_missed_images_and_explains_each_bar(application) -> None:
    panel = SpeedTestPanel()
    panel.set_run("run", _measure(250))
    chart = panel.chart
    chart.resize(700, 260)
    plot = chart._plot_rect()

    assert "250.0 ms" in chart.tooltip_at(plot.left() + 1)
    assert "Skipped" in chart.tooltip_at(plot.left() + 1.5 * plot.width() / 30)
    assert chart.tooltip_at(1) == ""
    assert not chart.grab().isNull()
    chart.set_result(None)
    assert chart.bars() == [] and not chart.grab().isNull()


def test_rates_are_written_without_needless_decimals() -> None:
    assert [format_milliseconds(value) for value in (100, 33.333, 80.0, 6.6667)] == ["100", "33.3", "80", "6.67"]
    assert [rate_text(value) for value in (10.0, 7.5, 120.0)] == ["10", "7.5", "120"]


# --------------------------------------------------------------- the window


@pytest.fixture()
def window(application, tmp_path: Path):
    main_window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    yield main_window
    main_window.close()


def test_results_page_shows_the_stored_speed_test_of_each_run(window: MainWindow, tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    second.mkdir()
    write_result(first / RESULT_FOLDER / "speed_test_2026-01-01_10-00-00.json", _measure(40, fps=15))
    page, panel = window.results_page, window.results_page.speed_test

    page.set_training_run(_run(first))
    assert panel.result().target_fps == 15 and panel.target_spin.value() == 15
    # Showing the same run again must not overwrite the rate being typed.
    panel.target_spin.setValue(22)
    page.set_training_run(_run(first))
    assert panel.target_spin.value() == 22

    page.set_training_run(_run(second))
    assert panel.result() is None and panel.result_area.isHidden() and panel.start_button.isEnabled()
    page.clear_results()
    assert not panel.start_button.isEnabled()

    window.set_hardware_info(HardwareInfo(gpu_usable=True, gpu_name="Other GPU", problem=""))
    page.set_training_run(_run(first))
    assert panel.measured_on_other_hardware()


def test_speed_test_and_other_uses_of_the_model_exclude_each_other(
    window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    window.results_page.set_training_run(_run(run_directory))
    panel, started = window.results_page.speed_test, []
    monkeypatch.setattr(window.speed_test_controller, "start", lambda directory, request: started.append((directory, request)))

    for controller, words in (
        (window.training_controller, "training"),
        (window.viewer_test_controller, "testing images"),
        (window.inference_controller, "testing images"),
        (window.benchmark_controller, "benchmark"),
    ):
        with monkeypatch.context() as busy:
            busy.setattr(controller, "is_busy", lambda: True)
            panel.start_button.click()
        assert started == [] and words in panel.status_text() and not panel.is_running()

    panel.start_button.click()
    assert started == [(run_directory, SpeedTestRequest(10.0, 30.0))] and panel.is_running()

    # While it runs, nothing else may use the model.
    monkeypatch.setattr(window.speed_test_controller, "is_busy", lambda: True)
    assert window._viewer_test_problem(run_directory) == SPEED_TEST_RUNNING
    told: list[str] = []
    monkeypatch.setattr("app.ui.main_window.QMessageBox.information", lambda _parent, _title, text: told.append(text))
    window._inference_run_directory = window._inference_input_path = run_directory
    window._start_inference()
    window._benchmark_run_directory = window._benchmark_input_path = run_directory
    window._start_benchmark()
    assert told == [SPEED_TEST_RUNNING, SPEED_TEST_RUNNING]

    # A result that arrives after another run was opened is not shown for that other run.
    other = tmp_path / "other"
    other.mkdir()
    window.results_page.set_training_run(_run(other))
    window._speed_test_completed(_measure(40))
    assert panel.result() is None and not panel.is_running()


def test_a_worker_that_cannot_run_is_reported_with_its_reason(application, tmp_path: Path) -> None:
    """The real worker process: a run without its images must fail with a sentence, not silently."""
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    ResultParser().write_training_run(run_directory / "results.json", _run(run_directory, [_prediction("C:/missing/image.png")]))
    controller = SpeedTestController()
    failures: list[str] = []
    running: list[bool] = []
    controller.failed.connect(failures.append)
    controller.running_changed.connect(running.append)

    controller.start(run_directory, SpeedTestRequest())
    deadline = QDeadlineTimer(90_000)
    while not failures and not deadline.hasExpired():
        application.processEvents()

    assert failures == ["The test images of this run were not found on this PC."]
    assert running == [True, False]
    assert not (run_directory / RESULT_FOLDER).exists()
