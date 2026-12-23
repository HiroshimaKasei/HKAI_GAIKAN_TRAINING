"""Judge the live picture of a camera with a trained model, in a process of its own.

The window hands one picture at a time to ``app.workers.live_check_worker`` through a block of
shared memory and waits for the answer before it writes the next one, so neither side ever reads
what the other is still writing.  Pictures that arrive in between are not queued: the model always
gets the newest one.

    block of memory:  [ picture, BGR, height x width x 3 | heat map, RGBA, at most HEAT_SIZE x HEAT_SIZE ]

``take`` runs on the camera's thread; everything else on the window's.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
from threading import Lock
from time import monotonic

import numpy as np
from PySide6.QtCore import QObject, QProcess, Signal

HEAT_SIZE = 640
HEAT_BYTES = HEAT_SIZE * HEAT_SIZE * 4
# Below the first value the heat map is invisible, from the second one on it is as strong as it gets.
HEAT_VISIBLE_FROM, HEAT_FULL_FROM = 0.25, 0.5
HEAT_STRENGTH = 0.6


@dataclass(frozen=True, slots=True)
class LiveJudgement:
    """What the model said about one live picture."""

    score: float
    threshold: float
    is_ng: bool
    heat_rgba: np.ndarray | None = None  # covers the inspected area


@dataclass(frozen=True, slots=True)
class CheckedArea:
    """Which pictures a model accepts and which part of them it looks at."""

    width: int
    height: int
    # Corners of the inspected area (0..1 of the picture): top left, top right, bottom right, bottom left.
    corners: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    is_part: bool = False


def read_checked_area(run_directory: Path) -> CheckedArea:
    """Read the picture size and the inspection region the run was trained with."""
    from app.core.run_artifacts import read_verified_inspection_region, read_verified_preprocessing_plan

    region = read_verified_inspection_region(run_directory)
    if region.enabled:
        return CheckedArea(region.source_width, region.source_height, region.normalized_points(), True)
    plan = read_verified_preprocessing_plan(run_directory)
    if plan is None:
        raise ValueError("This run was made by an old version. Train the model again.")
    return CheckedArea(*plan.rectified_size)


def heat_picture(anomaly_map: np.ndarray) -> np.ndarray:
    """Colour an anomaly map like the heat maps of the Results page, see-through where nothing is found.

    The colours keep their fixed meaning (0 to 1); only the strength follows the value, so that a
    good part looks as it does without the heat map.
    """
    import cv2

    from app.core.prediction_artifacts import render_fixed_unit_interval_heatmap

    rows, columns = anomaly_map.shape
    factor = min(HEAT_SIZE / columns, HEAT_SIZE / rows, 1.0)
    if factor < 1.0:
        size = (max(int(columns * factor), 1), max(int(rows * factor), 1))
        anomaly_map = cv2.resize(anomaly_map, size, interpolation=cv2.INTER_AREA)
    picture = render_fixed_unit_interval_heatmap(anomaly_map).copy()
    strength = np.clip((anomaly_map - HEAT_VISIBLE_FROM) / (HEAT_FULL_FROM - HEAT_VISIBLE_FROM), 0.0, 1.0)
    picture[..., 3] = (np.nan_to_num(strength) * HEAT_STRENGTH * 255).astype(np.uint8)
    return picture


class LiveCheckController(QObject):
    """Start and stop the model and exchange pictures and answers with it."""

    ready = Signal(str)  # "cuda" or "cpu"; the model is loaded
    judged = Signal(object)  # LiveJudgement of the picture taken last
    failed = Signal(str)
    running_changed = Signal(bool)

    WORKER = ("-m", "app.workers.live_check_worker")  # tests put a worker without a real model here

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read_output)
        # Libraries write warnings there; unread they would pile up in this process.
        self._process.readyReadStandardError.connect(self._process.readAllStandardError)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)
        self._lock = Lock()  # protects the memory and the two flags below
        self._memory: SharedMemory | None = None
        self._waiting = False  # the model waits for a picture
        self._answering = False
        self._size = (0, 0)
        self._number = 0  # of this check, so that a late picture of an earlier one is recognized
        self._buffer = b""
        self._error = ""
        self._stopping = False
        self.rate = 0.0  # judged pictures per second
        self._last_answer = 0.0

    def start(self, run_directory: Path, area: CheckedArea) -> None:
        if self.is_busy():
            raise RuntimeError("The live check is already running.")
        self._buffer, self._error, self._stopping = b"", "", False
        self.rate = self._last_answer = 0.0
        with self._lock:
            self._number += 1
            self._size = (area.width, area.height)
            self._memory = SharedMemory(create=True, size=area.width * area.height * 3 + HEAT_BYTES)
            self._waiting, self._answering = True, False
            name = self._memory.name
        self._process.start(
            sys.executable,
            [
                *self.WORKER,
                "--run-dir", str(run_directory),
                "--memory", name,
                "--width", str(area.width),
                "--height", str(area.height),
            ],
        )
        self.running_changed.emit(True)

    def stop(self) -> None:
        """End at once; the worker writes no files."""
        with self._lock:
            self._waiting = self._answering = False
        if self.is_busy():
            self._stopping = True
            self._process.kill()
            self._process.waitForFinished(3000)

    def is_busy(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    # ------------------------------------------------- on the camera's thread

    def take(self, picture: np.ndarray) -> int:
        """Copy the picture for the model when it waits for one; :meth:`ask` then starts the work."""
        with self._lock:
            width, height = self._size
            if not self._waiting or self._memory is None or picture.shape != (height, width, 3):
                return 0
            self._waiting = False
            np.ndarray(picture.shape, np.uint8, self._memory.buf)[:] = picture
            return self._number

    def is_answering(self) -> bool:
        return self._answering

    # ------------------------------------------------------------- the worker

    def ask(self, number: int) -> None:
        """Let the model judge the picture ``take`` copied; the page is now ready for the answer."""
        if number == self._number and self.is_busy():
            self._process.write(b"judge\n")

    def _read_output(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput().data())
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue  # a library printed something
            if not isinstance(message, dict) or self._stopping:
                continue
            kind = message.get("type")
            if kind == "error":
                self._error = str(message.get("message", ""))
            elif kind == "ready":
                self.ready.emit(str(message.get("device", "")))
                self._wait_for_picture()
            elif kind == "judged":
                self._answer(message)

    def _wait_for_picture(self) -> None:
        with self._lock:
            self._waiting = self._memory is not None

    def _answer(self, message: dict[str, object]) -> None:
        heat = None
        columns, rows = int(message.get("heat_width", 0)), int(message.get("heat_height", 0))
        with self._lock:
            if self._memory is None:
                return
            if columns and rows:
                offset = self._size[0] * self._size[1] * 3
                heat = np.ndarray((rows, columns, 4), np.uint8, self._memory.buf, offset).copy()
            self._answering = True
        now = monotonic()
        if self._last_answer:
            seconds = max(now - self._last_answer, 1e-3)
            self.rate = 1 / seconds if self.rate == 0 else self.rate * 0.85 + 0.15 / seconds
        self._last_answer = now
        self.judged.emit(LiveJudgement(float(message["score"]), float(message["threshold"]), bool(message["is_ng"]), heat))
        # Only now: the page still needs the picture that belongs to this answer.
        self._wait_for_picture()

    def _release(self) -> None:
        with self._lock:
            self._waiting = self._answering = False
            memory, self._memory = self._memory, None
        if memory is not None:
            memory.close()

    def _finished(self, _exit_code: int, _status: QProcess.ExitStatus) -> None:
        self._read_output()
        self._release()
        self.running_changed.emit(False)
        if not self._stopping:
            self.failed.emit(self._error)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._release()
            self.running_changed.emit(False)
            self.failed.emit(self._process.errorString())
