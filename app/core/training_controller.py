"""Training process control via QProcess."""

from __future__ import annotations

from json import JSONDecodeError
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from app.core.result_parser import ResultParser


class TrainingController(QObject):
    """Launch and track the training worker in a separate process."""

    stage_changed = Signal(str)
    progress_changed = Signal(int, int)
    stage_progress_changed = Signal(int, int)
    log_message = Signal(str, str)
    metric_emitted = Signal(str, object)
    result_image_emitted = Signal(str)
    completed = Signal(str)
    failed = Signal(str, str)
    cancelled = Signal()
    running_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._process = QProcess(self)
        self._parser = ResultParser()
        self._buffer = ""
        self._terminal_sent = False
        self._cancel_requested = False
        self._completion_directory = ""
        self._worker_error = None
        self._generation = 0
        self._project_file: Path | None = None
        self._process.readyReadStandardOutput.connect(self._handle_stdout)
        self._process.readyReadStandardError.connect(self._handle_stderr)
        self._process.finished.connect(self._handle_finished)
        self._process.errorOccurred.connect(self._handle_error)

    def start(self, project_file: Path) -> None:
        """Start training for a project file."""
        if self.is_busy():
            raise RuntimeError("Training is already running for this project.")
        self._terminal_sent = False
        self._cancel_requested = False
        self._completion_directory = ""
        self._worker_error = None
        self._generation += 1
        self._project_file = project_file
        self._buffer = ""
        self.running_changed.emit(True)
        self._process.start(
            sys.executable,
            ["-m", "app.workers.training_worker", "--project-file", str(project_file)],
        )

    def cancel(self) -> None:
        """Cancel the active worker."""
        if not self.is_busy():
            return
        self._cancel_requested = True
        generation = self._generation
        self._process.terminate()
        QTimer.singleShot(3000, lambda: self._kill_if_cancelled(generation))

    def is_busy(self) -> bool:
        """Return whether the worker is still running."""
        return self._process.state() != QProcess.ProcessState.NotRunning

    def _handle_stdout(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                message = self._parser.parse_worker_line(line)
            except (JSONDecodeError, KeyError, TypeError, AttributeError):
                self.log_message.emit(self._stdout_log_level(line), line)
                continue
            if message.type == "stage":
                self.stage_changed.emit(str(message.payload.get("name", "")))
            elif message.type == "progress":
                self.progress_changed.emit(
                    int(message.payload.get("current", 0)),
                    int(message.payload.get("total", 0)),
                )
            elif message.type == "stage_progress":
                self.stage_progress_changed.emit(
                    int(message.payload.get("current", 0)),
                    int(message.payload.get("total", 0)),
                )
            elif message.type == "log":
                self.log_message.emit(
                    str(message.payload.get("level", "info")),
                    str(message.payload.get("message", "")),
                )
            elif message.type == "metric":
                self.metric_emitted.emit(
                    self._parser.normalize_metric_name(str(message.payload.get("name", ""))),
                    message.payload.get("value"),
                )
            elif message.type == "result_image":
                self.result_image_emitted.emit(str(message.payload.get("path", "")))
            elif message.type == "completed":
                self._completion_directory = str(message.payload.get("result_dir", ""))
            elif message.type == "error":
                self._worker_error = (
                    str(message.payload.get("message", "Training failed")),
                    str(message.payload.get("details", "")),
                )

    def _handle_stderr(self) -> None:
        text = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace").strip()
        if text:
            self.log_message.emit(self._stderr_log_level(text), text)

    @staticmethod
    def _stderr_log_level(text: str) -> str:
        """Keep non-fatal dependency warnings out of the training error channel."""
        normalized = text.lower()
        if "traceback" in normalized or "exception" in normalized:
            return "error"
        if "warning" in normalized or "deprecated" in normalized or "triton not found" in normalized:
            return "warning"
        return "info"

    @staticmethod
    def _stdout_log_level(text: str) -> str:
        """Classify framework output that shares stdout with worker JSON messages."""
        normalized = text.lower()
        if "warning" in normalized:
            return "warning"
        return "info"

    def _kill_if_cancelled(self, generation: int) -> None:
        if generation == self._generation and self._cancel_requested and self.is_busy():
            self._process.kill()

    def _handle_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finish("failed", "Could not start training worker", self._process.errorString())

    def _finish(self, outcome: str, message: str = "", details: str = "") -> None:
        if self._terminal_sent:
            return
        self._terminal_sent = True
        self.running_changed.emit(False)
        if outcome == "cancelled":
            self.cancelled.emit()
        elif outcome == "completed":
            self.completed.emit(self._completion_directory)
        else:
            self.failed.emit(message, details)

    def _handle_finished(self, exit_code=0, exit_status=QProcess.ExitStatus.NormalExit) -> None:
        self._handle_stdout()
        if self._buffer.strip():
            self._buffer += "\n"
            self._handle_stdout()
        self._handle_stderr()
        if self._cancel_requested:
            self._finish("cancelled")
        elif self._worker_error:
            self._finish("failed", *self._worker_error)
        elif exit_code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self._finish("failed", "Training worker exited unexpectedly", f"Exit code: {exit_code}; status: {exit_status}")
        elif not self._completion_directory:
            self._finish("failed", "Training worker exited without complete results")
        else:
            self._finish("completed")
