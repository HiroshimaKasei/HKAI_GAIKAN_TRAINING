"""Cancellable background work with GUI-thread result delivery."""
from threading import Event
from PySide6.QtCore import QThread, Signal

class OperationCancelled(Exception):
    """The operator cancelled work before commit."""

class BackgroundTask(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    progress = Signal(int, int)
    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.stop_requested = Event()
    def cancel(self):
        self.stop_requested.set()
    def run(self):
        try:
            result = self.operation(self.stop_requested.is_set, self.progress.emit)
            self.succeeded.emit(result)
        except OperationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
