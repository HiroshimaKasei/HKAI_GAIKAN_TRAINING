"""Camera page: picture formats, settings, the camera thread, saving pictures and the page itself.

No test opens a camera of the PC: a simulated camera stands in for the real ones.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QDeadlineTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.camera import base, capture, directshow, imaging_source
from app.camera.base import (
    KIND_ACTION,
    KIND_CHOICE,
    KIND_NUMBER,
    KIND_SWITCH,
    Camera,
    CameraError,
    CameraFormat,
    CameraInfo,
    CameraSetting,
    CameraState,
    nearest_allowed,
    readable_name,
)
from app.camera.worker import CAMERA_LOST, CameraWorker
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.dataset_config import DatasetRole
from app.ui.main_window import MainWindow
from app.ui.pages.camera_page import SettingRow

INFO = CameraInfo("imaging_source", "sim-1", "Simulated", "001")
OTHER = CameraInfo("directshow", "sim-2", "Webcam")


class SimulatedCamera(Camera):
    """Delivers numbered pictures and behaves like a real one: slow to change size, picky about values."""

    def __init__(self, info: CameraInfo = INFO) -> None:
        self.info = info
        self.values = {"ExposureAuto": "Off", "ExposureTime": 20000.0, "Gain": 2.0, "ReverseX": False}
        self.format = "64x48"
        self.streaming = self.closed = False
        self.connected = True
        self.number = 0
        self.changes: list[tuple[str, object]] = []
        self.threads: set[int] = set()

    def formats(self) -> list[CameraFormat]:
        return [CameraFormat("64x48", 64, 48, note="full view"), CameraFormat("32x24", 32, 24, 30, "YUY2")]

    def current_format(self) -> str:
        return self.format

    def set_format(self, key: str) -> None:
        self.format = key

    def settings(self) -> list[CameraSetting]:
        automatic = self.values["ExposureAuto"] != "Off"
        return [
            CameraSetting("ExposureAuto", "Exposure Auto", KIND_CHOICE, self.values["ExposureAuto"], "Exposure", choices=(("Off", "Off"), ("Continuous", "Continuous"))),
            CameraSetting("ExposureTime", "Exposure Time", KIND_NUMBER, self.values["ExposureTime"], "Exposure", 20, 60_000_000, unit="us", logarithmic=True, writable=not automatic),
            CameraSetting("Gain", "Gain", KIND_NUMBER, self.values["Gain"], "Analog Control", 0, 48, unit="dB"),
            CameraSetting("ReverseX", "Reverse X", KIND_SWITCH, self.values["ReverseX"], "Image Format Control"),
            CameraSetting("LutIndex", "LUT Index", KIND_NUMBER, 3, "LUT Control", 0, 10, 1, whole_numbers=True, expert=True),
            CameraSetting("UserSetSave", "User Set Save", KIND_ACTION, None, "User Set Control", confirm="Really?"),
        ]

    def set_setting(self, key: str, value: object) -> None:
        self.threads.add(threading.get_ident())
        if key == "Gain" and float(value) > 40:
            raise CameraError("The camera did not accept this value.")
        self.changes.append((key, value))
        self.values[key] = value

    def start(self) -> None:
        self.streaming = True

    def stop(self) -> None:
        self.streaming = False

    def read(self, timeout_seconds: float) -> np.ndarray | None:
        if not self.connected:
            raise OSError("gone")
        time.sleep(0.004)
        self.number += 1
        width, height = (64, 48) if self.format == "64x48" else (32, 24)
        return np.full((height, width, 3), self.number % 250, np.uint8)

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


def _wait(condition, timeout_ms: int = 8000) -> bool:
    deadline = QDeadlineTimer(timeout_ms)
    while not condition():
        if deadline.hasExpired():
            return False
        QApplication.processEvents()
        time.sleep(0.002)
    return True


# ------------------------------------------------------------ generic cameras


def test_directshow_formats_are_converted_to_the_right_colours_and_orientation() -> None:
    """The four corners of a known picture must arrive as they were, in every format a webcam sends."""
    import cv2

    picture = np.zeros((48, 64, 3), np.uint8)
    picture[:24, :32], picture[:24, 32:], picture[24:, :32], picture[24:, 32:] = (30, 30, 200), (30, 200, 30), (200, 30, 30), (220, 220, 220)
    i420 = cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420)
    y, u, v = i420[:48].reshape(-1), i420[48:60].reshape(-1), i420[60:].reshape(-1)
    luma, chroma_u, chroma_v = i420[:48], u.reshape(24, 32), v.reshape(24, 32)
    packed = np.zeros((48, 64, 2), np.uint8)
    packed[:, :, 0] = luma
    packed[:, 0::2, 1], packed[:, 1::2, 1] = np.repeat(chroma_u, 2, axis=0), np.repeat(chroma_v, 2, axis=0)
    sent = {
        "I420": i420.reshape(-1),
        "YV12": np.concatenate([y, v, u]),
        "NV12": np.concatenate([y, np.stack([u, v], axis=1).reshape(-1)]),
        "YUY2": packed.reshape(-1),
        "UYVY": packed[:, :, ::-1].reshape(-1),
        "RGB24": picture[::-1].reshape(-1),
        "RGB32": np.dstack([picture, np.zeros((48, 64), np.uint8)])[::-1].reshape(-1),
        "MJPG": cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].reshape(-1),
    }
    for pixel_format, data in sent.items():
        received = directshow.to_bgr(data, 64, 48, pixel_format)
        assert received.shape == (48, 64, 3), pixel_format
        for row, column in ((8, 8), (8, 56), (40, 8), (40, 56)):
            assert np.abs(received[row, column].astype(int) - picture[row, column].astype(int)).max() <= 12, (pixel_format, row, column)
    gray = directshow.to_bgr(np.full(64 * 48, 77, np.uint8), 64, 48, "Y800")
    assert (gray == 77).all() and gray.shape == (48, 64, 3)
    with pytest.raises(ValueError):
        directshow.to_bgr(np.zeros(50, np.uint8), 64, 48, "MJPG")


def test_rows_filled_up_to_four_bytes_do_not_shear_the_picture() -> None:
    picture = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(3, 5, 3)
    rows = np.zeros((3, 16), np.uint8)
    rows[:, :15] = picture[::-1].reshape(3, 15)
    assert (directshow.to_bgr(rows.reshape(-1), 5, 3, "RGB24") == picture).all()


def test_formats_are_listed_once_with_the_largest_picture_first() -> None:
    formats = directshow.select_formats([(640, 480, 30.0, "YUY2"), (1920, 1080, 30.0, "MJPG"), (640, 480, 30.0, "YUY2"), (1920, 1080, 5.0, "YUY2"), (640, 480, 30.0, "MJPG")])

    assert [(item.size_text, item.fps, item.pixel_format) for item, _index in formats.values()] == [
        ("1920 x 1080", 30.0, "MJPG"), ("1920 x 1080", 5.0, "YUY2"), ("640 x 480", 30.0, "YUY2"), ("640 x 480", 30.0, "MJPG"),
    ]
    assert [index for _item, index in formats.values()] == [1, 3, 0, 4]


def test_every_directshow_control_becomes_a_value_and_an_automatic_switch() -> None:
    both = directshow.FLAG_AUTO | directshow.FLAG_MANUAL
    automatic, value = directshow.describe_control("ExposureTime", "Exposure", "ExposureAuto", "Camera", (-13, 0, 1, both), -6, directshow.FLAG_AUTO)
    assert (automatic.key, automatic.value) == ("ExposureAuto", "Continuous")
    # While the camera sets the value itself, it cannot be set by hand.
    assert (value.minimum, value.maximum, value.value, value.writable) == (-13, 0, -6, False)

    (only_value,) = directshow.describe_control("Brightness", "Brightness", "BrightnessAuto", "Picture", (0, 255, 1, directshow.FLAG_MANUAL), 128, directshow.FLAG_MANUAL)
    assert only_value.writable and only_value.whole_numbers
    # A control without a range offers nothing to set.
    assert directshow.describe_control("Pan", "Pan", "PanAuto", "Camera", (0, 0, 0, directshow.FLAG_MANUAL), 0, 2) == []


def test_directshow_controls_are_read_and_set_through_the_windows_interface() -> None:
    """A stand-in on the other side of the real COM interface: proves the declared calls and their order."""
    pytest.importorskip("comtypes")
    outcome: dict[str, object] = {}

    def on_camera_thread() -> None:
        directshow._start_com()
        windows = directshow._windows()
        both = directshow.FLAG_AUTO | directshow.FLAG_MANUAL
        calls: list[tuple[int, int, int]] = []

        class Control(windows.comtypes.COMObject):
            _com_interfaces_ = [windows.IAMCameraControl]
            state = {4: [-6, directshow.FLAG_AUTO]}

            def GetRange(self, number):  # noqa: N802 - Windows name
                if number != 4:
                    raise windows.comtypes.COMError(-2147024809, "not supported", (None,) * 5)
                return -13, 0, 1, -5, both

            def Get(self, number):  # noqa: N802 - Windows name
                return tuple(self.state[number])

            def Set(self, number, value, flags):  # noqa: N802 - Windows name
                calls.append((number, value, flags))
                self.state[number] = [value, flags]
                return 0

        camera = directshow.DirectShowCamera.__new__(directshow.DirectShowCamera)
        camera._windows = windows
        camera._controls = {windows.IAMCameraControl: Control().QueryInterface(windows.IAMCameraControl), windows.IAMVideoProcAmp: None}
        outcome["automatic"] = [(item.key, item.value, item.writable) for item in camera.settings()]
        camera.set_setting("ExposureAuto", "Off")
        camera.set_setting("ExposureTime", -9.4)
        outcome["manual"] = [(item.key, item.value, item.writable) for item in camera.settings()]
        outcome["calls"] = calls
        try:
            camera.set_setting("Focus", 3)
        except CameraError as error:
            outcome["refused"] = error.message

    thread = threading.Thread(target=on_camera_thread)
    thread.start()
    thread.join(30)

    assert outcome["automatic"] == [("ExposureAuto", "Continuous", True), ("ExposureTime", -6, False)]
    # Switching the automatic off keeps the value it had found.
    assert outcome["calls"] == [(4, -6, directshow.FLAG_MANUAL), (4, -9, directshow.FLAG_MANUAL)]
    assert outcome["manual"] == [("ExposureAuto", "Off", True), ("ExposureTime", -9, True)]
    assert outcome["refused"] == directshow.SETTING_REFUSED


def test_missing_camera_libraries_are_explained_and_do_not_hide_the_other_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> list[CameraInfo]:
        raise CameraError(imaging_source.LIBRARY_MISSING)

    monkeypatch.setattr(imaging_source, "list_cameras", missing)
    monkeypatch.setattr(directshow, "list_cameras", lambda: [OTHER])
    assert base.list_cameras() == ([OTHER], [imaging_source.LIBRARY_MISSING])


# ------------------------------------------------------------------- settings


@pytest.mark.skipif(os.name != "nt", reason="DirectShow exists on Windows only")
def test_generic_cameras_do_not_crash_the_program_when_it_closes() -> None:
    """comtypes, loaded on the camera's thread, ended COM for the main thread at exit, and Qt crashed.

    That also made every installation since 0.7.0 end with "verification failed".  Only the real
    Windows platform of Qt uses COM, so this runs in a process of its own; no window is shown.
    """
    code = (
        "import threading, app\n"
        "from PySide6.QtWidgets import QApplication\n"
        "qapp = QApplication([])\n"
        "from app.camera import directshow\n"
        "thread = threading.Thread(target=directshow._windows); thread.start(); thread.join()\n"
        "print('end', flush=True)\n"
    )
    environment = {**os.environ, "QT_QPA_PLATFORM": "windows"}
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], env=environment, capture_output=True, text=True, timeout=110
    )
    assert completed.stdout.strip() == "end"
    assert completed.returncode == 0, completed.stderr


def test_values_are_brought_to_what_the_camera_accepts() -> None:
    stepped = CameraSetting("Width", "Width", KIND_NUMBER, 256, "", 256, 3072, 16, whole_numbers=True)
    assert [nearest_allowed(value, stepped) for value in (0, 300, 5000)] == [256, 304, 3072]
    free = CameraSetting("Gain", "Gain", KIND_NUMBER, 1.0, "", 0, 48)
    assert nearest_allowed(1.234, free) == 1.234
    assert readable_name("BalanceWhiteAutoPreset") == "Balance White Auto Preset"


def test_exposure_slider_is_usable_over_its_huge_range(application) -> None:
    """20 microseconds to 60 seconds: equal steps multiply, or everything useful is in the first pixel."""
    exposure = SimulatedCamera().settings()[1]
    row = SettingRow(exposure, lambda text: text)
    sent: list[tuple[str, object]] = []
    row.changed.connect(lambda key, value: sent.append((key, value)))

    assert 400 < row.slider.value() < 550
    row.slider.setValue(500)
    assert sent[-1][0] == "ExposureTime" and sent[-1][1] == pytest.approx((20 * 60_000_000) ** 0.5, rel=0.01)
    assert row.spin.suffix() == " µs"
    # Showing the camera's answer is not a change by the operator.
    count = len(sent)
    row.show_setting(exposure)
    assert len(sent) == count and row.spin.value() == 20000


def test_automatic_functions_and_changed_settings_are_recognized() -> None:
    camera = SimulatedCamera()
    assert camera.state().active_automatics() == []
    camera.values["ExposureAuto"] = "Continuous"
    assert [setting.key for setting in camera.state().active_automatics()] == ["ExposureAuto"]

    stored = {"format": "64x48", "values": {"ExposureTime": 20000.0, "Gain": 2.0, "ReverseX": False}}
    assert capture.differences(stored, "64x48", {"ExposureTime": 20040.0, "Gain": 2.0, "ReverseX": False}) == []
    assert capture.differences(stored, "32x24", {"ExposureTime": 30000.0, "Gain": 2.0, "ReverseX": True}) == ["format", "ExposureTime", "ReverseX"]


def test_stored_settings_are_put_back_with_the_automatic_functions_first() -> None:
    camera = SimulatedCamera()
    snapshot = camera.snapshot()
    camera.values.update(ExposureAuto="Continuous", ExposureTime=5.0, Gain=9.0)
    camera.format = "32x24"

    assert camera.restore(snapshot) == []

    assert camera.format == "64x48" and camera.values["ExposureTime"] == 20000.0 and camera.values["Gain"] == 2.0
    assert camera.changes[0] == ("ExposureAuto", "Off")
    assert camera.restore({**snapshot, "values": {**snapshot["values"], "Gain": 45.0}}) == ["Gain"]


# ----------------------------------------------------------------- the thread


def _worker(camera: SimulatedCamera) -> CameraWorker:
    return CameraWorker(search=lambda: ([INFO, OTHER], []), open_device=lambda _info: camera)


def test_worker_shows_and_captures_pictures_and_keeps_the_camera_on_one_thread(application) -> None:
    camera, previews, captured, states = SimulatedCamera(), [], [], []
    worker = _worker(camera)
    worker.preview.connect(lambda image, rate: (previews.append((image, rate)), worker.picture_shown()))
    worker.captured.connect(lambda request, picture: captured.append((request, picture)))
    worker.state_changed.connect(states.append)
    try:
        worker.open(INFO)
        assert _wait(lambda: len(previews) >= 2)
        before = camera.number
        worker.capture("first")
        assert _wait(lambda: captured)
        assert captured[0][0] == "first" and captured[0][1].shape == (48, 64, 3)
        # The picture was taken after the button was pressed, not one from before.
        assert captured[0][1][0, 0, 0] >= before % 250

        for value in range(1, 30):
            worker.set_setting("Gain", float(value))
        assert _wait(lambda: camera.values["Gain"] == 29.0)
        # A moving slider sends its newest position, not all of them one after the other.
        assert len([change for change in camera.changes if change[0] == "Gain"]) < 29
        assert camera.threads and threading.get_ident() not in camera.threads
        assert _wait(lambda: states and states[-1].setting("Gain").value == 29.0)
    finally:
        assert worker.shut_down()
    assert camera.closed


def test_worker_reports_a_refused_value_and_a_lost_camera(application) -> None:
    camera, messages, failures, opened = SimulatedCamera(), [], [], []
    worker = _worker(camera)
    worker.message.connect(messages.append)
    worker.failed.connect(failures.append)
    worker.opened.connect(opened.append)
    try:
        worker.open(INFO)
        worker.set_setting("Gain", 7.0)  # still connecting: meant for no camera, and harmless
        assert _wait(lambda: opened)
        worker.set_setting("Gain", 45.0)
        assert _wait(lambda: "The camera did not accept this value." in messages)
        assert failures == []
        camera.connected = False
        assert _wait(lambda: failures)
        assert camera.closed
        # It can be opened again afterwards.
        camera.connected = True
        previews: list[object] = []
        worker.preview.connect(lambda image, _rate: previews.append(image))
        worker.open(INFO)
        assert _wait(lambda: previews)
    finally:
        worker.shut_down()
    assert CAMERA_LOST


def test_preview_is_reduced_to_the_screen_or_shows_a_spot_in_real_size() -> None:
    worker = CameraWorker()
    picture = np.zeros((2000, 3000, 3), np.uint8)
    picture[1000:1010, 1500:1510] = 255
    worker.set_view(600, 600)
    whole = worker._screen_picture(picture)
    assert (whole.width(), whole.height()) == (600, 400)
    worker.set_view(600, 400, (0.5, 0.5))
    spot = worker._screen_picture(picture)
    assert (spot.width(), spot.height()) == (600, 400)
    assert spot.pixelColor(305, 205).red() == 255 and spot.pixelColor(290, 205).red() == 0
    # At the edge the shown part stays inside the picture.
    worker.set_view(600, 400, (1.0, 1.0))
    assert worker._screen_picture(picture).width() == 600


# --------------------------------------------------------------- saved files


def test_pictures_are_saved_without_loss_and_never_overwritten(tmp_path: Path) -> None:
    import cv2

    folder = tmp_path / "部品" / "ok_train"
    picture = np.random.default_rng(1).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    moment = datetime(2026, 12, 22, 10, 15, 30, 123456)

    first = capture.save_picture(folder, capture.OK, picture, moment)
    second = capture.save_picture(folder, capture.OK, picture, moment)

    assert first.name == "OK_20261222_101530_123.png" and second.name == "OK_20261222_101530_123_2.png"
    assert (cv2.imdecode(np.fromfile(first, np.uint8), cv2.IMREAD_UNCHANGED) == picture).all()
    assert sorted(path.name for path in folder.iterdir()) == [first.name, second.name]
    assert [path.name for path in folder.parent.iterdir()] == ["ok_train"]  # nothing unfinished left


def test_capture_metadata_is_continued_only_where_it_is_used(tmp_path: Path) -> None:
    picture = tmp_path / "ok" / "OK_1.png"
    picture.parent.mkdir()
    assert not capture.note_capture(picture, "session", "001")
    assert list(picture.parent.iterdir()) == []

    table = picture.parent / "capture_metadata.csv"
    table.write_text("path,production_lot_id,capture_session_id,camera_id\nold.png,lot,a,1", encoding="utf-8")
    assert capture.note_capture(picture, "camera-1", "001")
    assert table.read_text(encoding="utf-8").splitlines() == ["path,production_lot_id,capture_session_id,camera_id", "old.png,lot,a,1", "OK_1.png,,camera-1,001"]
    capture.forget_capture(picture)
    assert table.read_text(encoding="utf-8").splitlines()[1:] == ["old.png,lot,a,1"]
    table.write_text("path,defect_type\n", encoding="utf-8")
    with pytest.raises(ValueError):
        capture.note_capture(picture, "camera-1", "001")


def test_a_picture_that_would_stop_the_training_is_not_kept(application, tmp_path: Path) -> None:
    """The folder uses capture metadata without the columns a new picture needs."""
    from app.ui.pages.camera_page import _SaveSignals, _SaveTask

    folder = tmp_path / "ok"
    folder.mkdir()
    (folder / "capture_metadata.csv").write_text("path,defect_type\n", encoding="utf-8")
    signals, failures = _SaveSignals(), []
    signals.failed.connect(failures.append)
    _SaveTask(folder, capture.OK, np.zeros((20, 30, 3), np.uint8), "camera-1", "001", signals).run()
    assert len(failures) == 1 and [path.name for path in folder.iterdir()] == ["capture_metadata.csv"]


def test_camera_settings_are_stored_with_the_project(tmp_path: Path) -> None:
    capture.write_settings(tmp_path, {"name": "Simulated"}, SimulatedCamera().snapshot())
    stored = capture.read_settings(tmp_path)
    assert stored["values"]["ExposureTime"] == 20000.0 and stored["format"] == "64x48"
    (tmp_path / capture.SETTINGS_FILE_NAME).write_text("{broken", encoding="utf-8")
    assert capture.read_settings(tmp_path) is None


# ------------------------------------------------------------------- the page


@pytest.fixture()
def live(application, tmp_path: Path):
    """A window whose Camera page uses the simulated camera."""
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    camera = SimulatedCamera()
    page = window.camera_page
    page.worker_factory = lambda parent: CameraWorker(parent, search=lambda: ([INFO, OTHER], []), open_device=lambda _info: camera)
    window.enable_cameras()
    window.resize(1600, 900)
    window.show()
    yield window, page, camera
    window.close()


def test_a_test_window_never_looks_for_cameras(application, tmp_path: Path) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path))
    window.show()
    window._show_page("Camera")
    QApplication.processEvents()
    assert window.camera_page.worker is None and not window.camera_page.is_live()
    window.close()


def test_from_an_empty_program_to_ok_and_ng_pictures(live) -> None:
    window, page, camera = live
    window._show_page("Camera")
    assert _wait(page.is_live) and _wait(lambda: not page.live_view.image().isNull())
    # Without a project there is nowhere to save: the page asks for the part's name.
    assert page.project_card.isVisibleTo(page) and not page.ok_button.isEnabled()
    page.project_name_edit.setText("Bracket")
    page.create_project_button.click()
    assert window.current_project.name == "Bracket" and not page.project_card.isVisibleTo(page)
    assert page.is_live() and page.ok_button.isEnabled()

    for number in range(1, 5):
        page.ok_button.click()
        assert _wait(lambda expected=number: page.counts()["ok"] == expected)
    page.ng_button.click()
    assert _wait(lambda: page.counts()["ng"] == 1)

    root = window.current_project.root_path
    assert len(list((root / "dataset" / "ok_train").glob("OK_*.png"))) == 4
    assert len(list((root / "dataset" / "ng_test").glob("NG_*.png"))) == 1
    assert "Good images: 4" in page.ok_count_label.text() and page.train_button.isEnabled()
    assert page.strip.count() == 5 and page.paint_button.isEnabled()
    assert "NG" in page.live_view.note()

    # The project knows its folders at once, and Quick Train shows them.
    page.train_button.click()
    assert window.PAGE_DEFINITIONS[window.navigation.currentRow()][0] == "Home / Projects"
    assert window.home_page.good_image_count() == 4 and window.home_page.defect_image_count() == 1
    saved = window.project_manager.load_project(root)
    assert saved.dataset.folders[DatasetRole.OK_TRAIN].image_count == 4
    # Leaving the page gives the camera back to other programs.
    assert _wait(lambda: camera.closed) and _wait(lambda: not page.is_live())


def test_settings_that_differ_from_the_earlier_pictures_are_pointed_out_and_restored(live) -> None:
    window, page, camera = live
    window._set_current_project(window.project_manager.create_project("Part"))
    window._show_page("Camera")
    assert _wait(page.is_live)
    page.ok_button.click()
    assert _wait(lambda: page._earlier is not None)
    assert not page.hint_area.isVisibleTo(page)

    page.settings_panel.rows["Gain"].spin.setValue(12.0)
    assert _wait(lambda: page.hint_area.isVisibleTo(page))
    assert "Gain" in page.hint_label.text() and page.restore_button.isVisibleTo(page)
    page.restore_button.click()
    assert _wait(lambda: camera.values["Gain"] == 2.0) and _wait(lambda: not page.hint_area.isVisibleTo(page))

    page.settings_panel.changed.emit("ExposureAuto", "Continuous")
    assert _wait(lambda: "Automatic functions are on: Exposure Auto" in page.hint_label.text())
    assert not page.settings_panel.rows["ExposureTime"].spin.isEnabled()


def test_large_pictures_are_advised_against_before_they_are_taken(live) -> None:
    window, page, camera = live
    camera.formats = lambda: [
        CameraFormat("big", 3072, 2048, note="full view"), CameraFormat("part", 1280, 1024, note="middle of the view"),
        CameraFormat("half", 1536, 1024, note="full view, half size"), CameraFormat("64x48", 64, 48),
    ]
    camera.format = "big"
    window._show_page("Camera")
    # The whole view in half the resolution, not a part of the view.
    assert _wait(lambda: "3072 x 2048" in page.hint_label.text()) and "for example 1536 x 1024" in page.hint_label.text()
    assert not page.restore_button.isVisibleTo(page)
    page.worker.set_format("half")
    assert _wait(lambda: not page.hint_area.isVisibleTo(page))


def test_controls_survive_the_window_refreshing_its_texts(live) -> None:
    """The window refreshes its texts after saving pictures, also while a value is being adjusted."""
    window, page, _camera = live
    window._show_page("Camera")
    assert _wait(page.is_live) and _wait(lambda: page.settings_panel.rows)
    row = page.settings_panel.rows["ExposureTime"]
    window._retranslate_ui()
    assert page.settings_panel.rows["ExposureTime"] is row
    window.set_ui_language("ja")
    assert page.settings_panel.rows["ExposureTime"] is row and row.title_label.text() == "露光時間"
    assert page.ok_button.text() == "OK として保存   (F8)"
    assert "カメラ設定" == window.ui_translator.text("Camera Settings")


def test_more_settings_can_be_searched_and_expert_ones_are_hidden_at_first(live) -> None:
    window, page, _camera = live
    window._show_page("Camera")
    assert _wait(page.is_live) and _wait(lambda: page.settings_panel.rows)
    panel = page.settings_panel
    panel.more_button.click()
    assert panel.rows["ReverseX"].isVisibleTo(panel) and not panel.rows["LutIndex"].isVisibleTo(panel)
    panel.expert_check.setChecked(True)
    assert panel.rows["LutIndex"].isVisibleTo(panel)
    panel.search_edit.setText("reverse")
    assert panel.rows["ReverseX"].isVisibleTo(panel) and not panel.rows["LutIndex"].isVisibleTo(panel)
    # The important ones are always there.
    assert panel.rows["Gain"].isVisibleTo(panel)


def test_overwriting_the_cameras_own_memory_needs_a_yes(live, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.ui.pages import camera_page as module

    window, page, camera = live
    window._show_page("Camera")
    assert _wait(page.is_live) and _wait(lambda: page.settings_panel.rows)
    button = page.settings_panel.rows["UserSetSave"].button
    monkeypatch.setattr(module.QMessageBox, "question", lambda *_arguments: module.QMessageBox.StandardButton.No)
    button.click()
    monkeypatch.setattr(module.QMessageBox, "question", lambda *_arguments: module.QMessageBox.StandardButton.Yes)
    button.click()
    assert _wait(lambda: ("UserSetSave", None) in camera.changes)
    assert camera.changes.count(("UserSetSave", None)) == 1


def test_function_keys_take_pictures_and_a_wrong_one_can_be_deleted(live, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtCore import QFile

    window, page, _camera = live
    window._set_current_project(window.project_manager.create_project("Keys"))
    window._show_page("Camera")
    assert _wait(page.is_live)
    window.activateWindow()
    if not QTest.qWaitForWindowActive(window, 2000):
        pytest.skip("this environment gives the window no keyboard focus")
    QTest.keyClick(window, Qt.Key.Key_F9)
    assert _wait(lambda: page.counts()["ng"] == 1)
    QTest.keyClick(window, Qt.Key.Key_F8)
    assert _wait(lambda: page.counts()["ok"] == 1)

    _kind, path = page._current()
    monkeypatch.setattr(QFile, "moveToTrash", staticmethod(lambda name: Path(name).unlink() is None))
    page.delete_button.click()
    assert not path.exists() and page.counts() == {"ok": 0, "ng": 1}
    assert window.current_project.dataset.folders[DatasetRole.OK_TRAIN].image_count == 0
