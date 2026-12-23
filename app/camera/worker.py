"""The thread that owns the camera.

Camera drivers want to be used from one thread, and opening a camera or changing its picture size
takes up to a second.  So everything happens here: searching, opening, changing settings and taking
pictures.  The page only sends wishes and receives signals.
"""

from __future__ import annotations

from collections.abc import Callable
from queue import Empty, SimpleQueue
from threading import Lock
from time import monotonic
from typing import Any, Protocol

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from app.camera.base import Camera, CameraError, CameraInfo, CameraState, list_cameras, open_camera

PREVIEW_INTERVAL_SECONDS = 1 / 25
AUTOMATIC_REFRESH_SECONDS = 1.0
NO_PICTURE_SECONDS = 4.0

NO_PICTURE = "No picture arrives. Check the cable, and that Trigger Mode is Off."
CAMERA_LOST = "The connection to the camera was lost."


class PictureChecker(Protocol):
    """Judges live pictures with a model; both are called from the camera's thread."""

    def take(self, picture: np.ndarray) -> int:
        """Copy the picture when the model waits for one and return the check's number, otherwise 0."""

    def is_answering(self) -> bool:
        """Return whether answers arrive, so that only judged pictures should be shown."""


class CameraWorker(QThread):
    cameras_found = Signal(list, list)  # [CameraInfo], [English problem sentence]
    opened = Signal(object)  # CameraState
    closed = Signal()
    failed = Signal(str)  # the camera is closed
    state_changed = Signal(object)  # CameraState
    message = Signal(str)  # a problem that leaves the camera open; "" clears it
    preview = Signal(QImage, float)  # picture for the screen, pictures per second
    captured = Signal(object, object)  # request, uint8 BGR picture in full size
    # A picture was handed to the model: the number ``take`` gave, how it looks on screen, which part
    # of it that is (left, top, width, height; 0..1), pictures per second of the camera.
    taken_for_check = Signal(int, QImage, tuple, float)
    restored = Signal(list)  # names of settings the camera did not accept

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        search: Callable[[], tuple[list[CameraInfo], list[str]]] = list_cameras,
        open_device: Callable[[CameraInfo], Camera] = open_camera,
    ) -> None:
        super().__init__(parent)
        self._search = search
        self._open_device = open_device
        self._wishes: SimpleQueue[Callable[[], None] | None] = SimpleQueue()
        self._lock = Lock()
        self._pending_values: dict[str, Any] = {}
        self._captures: list[object] = []
        self._view_size = (1280, 853)
        self._view_point: tuple[float, float] | None = None
        self._screen_ready = True
        self._checker: PictureChecker | None = None
        self._camera: Camera | None = None
        self._state: CameraState | None = None  # what was read from the camera last
        self._state_is_old = False
        self._stopping = False

    # ------------------------------------------------- called by the page

    def search(self) -> None:
        self._wish(self._do_search)

    def open(self, info: CameraInfo) -> None:
        self._wish(lambda: self._do_open(info))

    def close_camera(self) -> None:
        self._wish(self._do_close)

    def set_format(self, key: str) -> None:
        self._wish(lambda: self._change(lambda camera: camera.set_format(key)))

    def set_setting(self, key: str, value: Any) -> None:
        """Change a value. While a slider moves only its newest position is sent to the camera."""
        with self._lock:
            first = key not in self._pending_values
            self._pending_values[key] = value
        if first:
            self._wish(lambda: self._do_set(key))

    def restore(self, snapshot: dict[str, Any]) -> None:
        def change(camera: Camera) -> None:
            self.restored.emit(camera.restore(snapshot))

        self._wish(lambda: self._change(change))

    def snapshot(self, receive: Callable[[dict[str, Any]], None]) -> None:
        """Hand the present settings to ``receive`` on this worker's thread."""

        def take() -> None:
            if self._camera is not None:
                self._read_state_if_old()
                receive(self._camera.snapshot(self._state))

        self._wish(take)

    def capture(self, request: object) -> None:
        """Take the next picture that arrives and return it with ``request``."""
        with self._lock:
            self._captures.append(request)

    def set_view(self, width: int, height: int, point: tuple[float, float] | None = None) -> None:
        """Tell how large the picture is on screen; with ``point`` (0..1) show real size around it."""
        with self._lock:
            self._view_size = (max(width, 16), max(height, 16))
            self._view_point = point

    def set_checker(self, checker: PictureChecker | None) -> None:
        """Offer every picture to a model; ``None`` ends it."""
        self._checker = checker

    def picture_shown(self) -> None:
        """The page has drawn the last picture and can take the next one."""
        self._screen_ready = True

    def shut_down(self, timeout_ms: int = 5000) -> bool:
        """Close the camera and end the thread."""
        if not self.isRunning():
            return True
        self._stopping = True
        self._wishes.put(None)
        return self.wait(timeout_ms)

    def _wish(self, wish: Callable[[], None]) -> None:
        self._wishes.put(wish)
        if not self.isRunning() and not self._stopping:
            self.start()

    # --------------------------------------------------- on this thread only

    def run(self) -> None:  # noqa: D102 - Qt override
        last_preview = last_picture = last_wish = last_refresh = monotonic()
        rate = 0.0
        complained = False
        while True:
            try:
                wish = self._wishes.get(block=self._camera is None)
                if wish is None:
                    break
                wish()
                last_wish = monotonic()
                continue
            except Empty:
                # Every wish is done first, then the settings are read again, once: reading all of them
                # takes longer than changing one, and a change should reach the camera without delay.
                self._read_state_if_old()
            except CameraError as error:
                self.message.emit(error.message)
                continue
            except Exception as error:  # noqa: BLE001 - a driver problem must not end the thread
                self._lose(str(error) or type(error).__name__)
                continue
            try:
                picture = self._camera.read(0.1)
            except Exception as error:  # noqa: BLE001
                self._lose(str(error) or type(error).__name__)
                continue
            now = monotonic()
            if picture is None:
                if now - max(last_picture, last_wish) > NO_PICTURE_SECONDS and not complained:
                    if not self._camera.is_connected():
                        self._lose(CAMERA_LOST)
                        continue
                    complained = True
                    self.message.emit(NO_PICTURE)
                continue
            if complained:
                complained = False
                self.message.emit("")
            elapsed = max(now - last_picture, 1e-3)
            rate = 1 / elapsed if rate == 0 else rate * 0.85 + 0.15 / elapsed
            last_picture = now
            with self._lock:
                captures, self._captures = self._captures, []
            for request in captures:
                self.captured.emit(request, picture)
            checker = self._checker
            if checker is not None and (number := checker.take(picture)):
                # Shown when the answer is there, together with it: a verdict must never appear on
                # another picture than the one it was given for.
                self.taken_for_check.emit(number, *self._screen_view(picture), rate)
            if checker is not None and checker.is_answering():
                pass
            elif self._screen_ready and now - last_preview >= PREVIEW_INTERVAL_SECONDS:
                last_preview = now
                self._screen_ready = False
                self.preview.emit(self._screen_picture(picture), rate)
            if now - last_refresh >= AUTOMATIC_REFRESH_SECONDS:
                last_refresh = now
                self._refresh_automatic_values()
        self._do_close()

    def _crop_on_screen(self, columns: int, rows: int) -> tuple[int, int, int, int] | None:
        """Return the spot shown in real size (left, top, width, height), ``None`` for the whole picture."""
        with self._lock:
            (width, height), point = self._view_size, self._view_point
        if point is None or (columns <= width and rows <= height):
            return None
        crop_width, crop_height = min(width, columns), min(height, rows)
        left = int(min(max(point[0] * columns - crop_width / 2, 0), columns - crop_width))
        top = int(min(max(point[1] * rows - crop_height / 2, 0), rows - crop_height))
        return left, top, crop_width, crop_height

    def _screen_picture(self, picture: np.ndarray) -> QImage:
        return self._screen_view(picture)[0]

    def _screen_view(self, picture: np.ndarray) -> tuple[QImage, tuple[float, float, float, float]]:
        """Make the picture for the screen here, so that the window only has to draw it.

        Also returns which part of the picture it shows (left, top, width, height; 0..1).
        """
        import cv2

        rows, columns = picture.shape[:2]
        crop = self._crop_on_screen(columns, rows)
        if crop is not None:
            left, top, width, height = crop
            shown = picture[top : top + height, left : left + width]
        else:
            with self._lock:
                width, height = self._view_size
            factor = min(width / columns, height / rows, 1.0)
            size = (max(int(columns * factor), 1), max(int(rows * factor), 1))
            shown = picture if factor == 1.0 else cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        shown = np.ascontiguousarray(shown)
        image = QImage(shown.data, shown.shape[1], shown.shape[0], shown.strides[0], QImage.Format.Format_BGR888).copy()
        left, top, width, height = crop or (0, 0, columns, rows)
        return image, (left / columns, top / rows, width / columns, height / rows)

    def _do_search(self) -> None:
        self.cameras_found.emit(*self._search())

    def _do_open(self, info: CameraInfo) -> None:
        self._do_close()
        try:
            self._camera = self._open_device(info)
            state = self._state = self._camera.state()
            self._state_is_old = False
            self._camera.start()
        except CameraError as error:
            self._do_close()
            self.failed.emit(error.message)
            return
        self._screen_ready = True
        self.opened.emit(state)

    def _do_close(self) -> None:
        camera, self._camera = self._camera, None
        with self._lock:
            self._captures.clear()
            self._pending_values.clear()
        if camera is not None:
            camera.close()
            self.closed.emit()

    def _lose(self, reason: str) -> None:
        try:
            self._do_close()
        except Exception:  # noqa: BLE001 - the camera is gone; there is nothing left to close
            self._camera = None
        self.failed.emit(reason)

    def _change(self, change: Callable[[Camera], None]) -> None:
        if self._camera is None:
            return
        try:
            change(self._camera)
            self.message.emit("")
        except CameraError as error:
            self.message.emit(error.message)
        # One value can change the limits of others, so all of them have to be read again.
        self._state_is_old = True

    def _read_state_if_old(self) -> None:
        if self._camera is not None and self._state_is_old:
            self._state_is_old = False
            self._state = self._camera.state()
            self.state_changed.emit(self._state)

    def _do_set(self, key: str) -> None:
        with self._lock:
            if key not in self._pending_values:
                return  # it was meant for the camera that was open before
            value = self._pending_values.pop(key)
        self._change(lambda camera: camera.set_setting(key, value))

    def _refresh_automatic_values(self) -> None:
        """While the camera adjusts itself, show the values it chose."""
        if self._camera is None:
            return
        if self._state is not None and self._state.active_automatics():
            self._state_is_old = True
            self._read_state_if_old()
