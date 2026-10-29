"""Stable Lightning training-progress callbacks and JSON-lines emission."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import sys
from typing import Any

from lightning.pytorch.callbacks import Callback


def emit(message: dict[str, object]) -> None:
    """Emit one worker-protocol JSON line to stdout."""
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _discard_progress_message(_message: dict[str, object]) -> None:
    """Ignore progress from a callback restored only as checkpoint metadata."""


class TrainingProgressReporter:
    """Report Lightning batch progress through the worker JSON Lines protocol."""

    def __init__(self, emitter: Callable[[dict[str, object]], None]) -> None:
        self._emitter = emitter

    @staticmethod
    def _batch_total(value: object) -> int:
        if isinstance(value, (list, tuple)):
            return max(sum(TrainingProgressReporter._batch_total(item) for item in value), 0)
        try:
            return max(int(value), 0)
        except (TypeError, ValueError, OverflowError):
            return 0

    def _start_stage(self, name: str, total: object) -> None:
        self._emitter({"type": "stage", "name": name})
        self._emitter({"type": "stage_progress", "current": 0, "total": self._batch_total(total)})

    def _update_stage_progress(self, batch_index: int, total: object) -> None:
        self._emitter(
            {
                "type": "stage_progress",
                "current": batch_index + 1,
                "total": self._batch_total(total),
            }
        )

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self._start_stage("Training model", trainer.num_training_batches)

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._update_stage_progress(batch_idx, trainer.num_training_batches)

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self._start_stage("Calibrating model", trainer.num_val_batches)

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._update_stage_progress(batch_idx, trainer.num_val_batches)

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self._start_stage("Evaluating test images", trainer.num_test_batches)

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._update_stage_progress(batch_idx, trainer.num_test_batches)


class LightningTrainingProgressCallback(TrainingProgressReporter, Callback):
    """Checkpoint-safe Lightning callback for worker progress messages."""

    def __init__(self, callback_emitter: Callable[[dict[str, object]], None]) -> None:
        Callback.__init__(self)
        TrainingProgressReporter.__init__(self, callback_emitter)

    def __getstate__(self) -> dict[str, object]:
        """Exclude the worker stdout callable from serialized checkpoints."""
        return {}

    def __setstate__(self, _state: dict[str, object]) -> None:
        """Restore checkpoint metadata without emitting into the loading process."""
        self._emitter = _discard_progress_message


def create_training_progress_callback(emitter: Callable[[dict[str, object]], None]) -> LightningTrainingProgressCallback:
    """Create the checkpoint-safe Lightning progress callback."""
    return LightningTrainingProgressCallback(emitter)


@contextmanager
def legacy_training_checkpoint_aliases() -> Iterator[None]:
    """Temporarily expose names used by checkpoints written by the old ``-m`` worker.

    Historical workers ran as ``__main__`` and accidentally pickled both the
    progress callback and ``emit`` function under that transient module.  The
    aliases are deliberately narrow and restored immediately after loading.
    """
    main_module = sys.modules.get("__main__")
    if main_module is None:
        yield
        return
    missing = object()
    aliases: dict[str, object] = {
        "LightningTrainingProgressCallback": LightningTrainingProgressCallback,
        "emit": _discard_progress_message,
    }
    previous = {name: getattr(main_module, name, missing) for name in aliases}
    try:
        for name, value in aliases.items():
            setattr(main_module, name, value)
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                delattr(main_module, name)
            else:
                setattr(main_module, name, value)
