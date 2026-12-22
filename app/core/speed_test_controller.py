"""Runs the speed test worker without blocking the window."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QProcess, Signal

from app.core.speed_test import RESULT_FOLDER, SpeedTestRequest, read_result


class SpeedTestController(QObject):
    """Start, follow and stop one speed test at a time."""

    # phase ("loading", "single", "paced"), current, total
    progress_changed = Signal(str, float, float)
    completed = Signal(object)  # SpeedTestResult
    failed = Signal(str)
    stopped = Signal()
    running_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._process = QProcess(self)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)
        self._buffer = b""
        self._output = Path()
        self._error = ""
        self._cancelled = False

    def start(self, run_directory: Path, request: SpeedTestRequest) -> None:
        if self.is_busy():
            raise RuntimeError("A speed test is already running.")
        self._buffer, self._error, self._cancelled = b"", "", False
        name = f"speed_test_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
        self._output = run_directory / RESULT_FOLDER / name
        self._process.start(
            sys.executable,
            [
                "-m", "app.workers.speed_test_worker",
                "--run-dir", str(run_directory),
                "--target-fps", repr(request.target_fps),
                "--seconds", repr(request.duration_seconds),
                "--output", str(self._output),
            ],
        )
        self.running_changed.emit(True)

    def cancel(self) -> None:
        """Stop at once. The worker writes its only file at the very end, so nothing can be left half done."""
        if self.is_busy():
            self._cancelled = True
            self._process.kill()
            self._process.waitForFinished(2000)

    def is_busy(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    def _read_output(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput().data())
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue  # a library printed something
            if not isinstance(message, dict):
                continue
            if message.get("type") == "progress":
                self.progress_changed.emit(
                    str(message.get("phase", "")), float(message.get("current", 0)), float(message.get("total", 0))
                )
            elif message.get("type") == "error":
                self._error = str(message.get("message", ""))

    def _finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        self._read_output()
        self.running_changed.emit(False)
        if self._cancelled:
            self.stopped.emit()
            return
        if exit_code == 0 and self._output.is_file():
            try:
                self.completed.emit(read_result(self._output))
                return
            except (OSError, ValueError) as exc:
                self._error = str(exc)
        self.failed.emit(self._error)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.running_changed.emit(False)
            self.failed.emit(self._process.errorString())
