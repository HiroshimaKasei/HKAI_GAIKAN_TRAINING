"""Speed test worker: times one completed run on this PC and writes the answer.

    python -m app.workers.speed_test_worker --run-dir RUN --target-fps 10 --seconds 30 --output FILE

Runs in its own process so that neither the window nor anything the window holds in memory
disturbs the measurement.  Progress is reported as JSON lines, like the other workers do.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import sys
import traceback
from time import perf_counter
from typing import Any

from app.core.frame_inference import RunFrameJudge, read_rgb
from app.core.speed_test import (
    WARMUP_IMAGES,
    SpeedTestRequest,
    assess,
    measure_at_target_rate,
    measure_back_to_back,
    write_result,
)

# Enough different images to be representative, few enough to keep in memory at camera resolution.
MAXIMUM_IMAGES = 16
PROGRESS_INTERVAL_SECONDS = 0.5
NEEDS_A_GPU = "This model was trained on a GPU and cannot be loaded on this PC, because no usable GPU was found."


def emit(message: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def test_image_paths(run_directory: Path) -> list[Path]:
    """Return up to ``MAXIMUM_IMAGES`` of the run's final-test images, spread over the whole list."""
    from app.core.result_parser import ResultParser

    predictions = ResultParser().read_training_run(run_directory / "results.json").predictions
    paths = [path for prediction in predictions if (path := Path(prediction.source_path)).is_file()]
    if len(paths) <= MAXIMUM_IMAGES:
        return paths
    step = len(paths) / MAXIMUM_IMAGES
    return [paths[int(index * step)] for index in range(MAXIMUM_IMAGES)]


def processor_name(device: str) -> str:
    """Return the name of the GPU or CPU that did the work."""
    if device == "cuda":
        import torch

        return str(torch.cuda.get_device_name(0))
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or "CPU"


class _ThrottledProgress:
    """Report progress rarely: writing to the pipe takes time the test should not lose."""

    def __init__(self, phase: str) -> None:
        self._phase = phase
        self._last = 0.0

    def __call__(self, current: float, total: float = 1.0) -> None:
        now = perf_counter()
        if current < total and now - self._last < PROGRESS_INTERVAL_SECONDS:
            return
        self._last = now
        emit({"type": "progress", "phase": self._phase, "current": current, "total": total})


def run(run_directory: Path, request: SpeedTestRequest, output: Path) -> None:
    run_directory = run_directory.expanduser().resolve()
    paths = test_image_paths(run_directory)
    if not paths:
        raise FileNotFoundError("The test images of this run were not found on this PC.")
    emit({"type": "progress", "phase": "loading", "current": 0, "total": 0})
    judge = RunFrameJudge.load(run_directory, paths[0])
    frames = [read_rgb(path) for path in paths]

    def judge_image(index: int) -> object:
        return judge.judge(frames[index % len(frames)])

    # The first images after loading are slower (memory is allocated, the GPU leaves its idle clock).
    last = None
    for index in range(WARMUP_IMAGES):
        last = judge_image(index)
    back_to_back = measure_back_to_back(judge_image, progress=_ThrottledProgress("single"))
    images = measure_at_target_rate(judge_image, request, progress=_ThrottledProgress("paced"))

    import torch

    details: dict[str, Any] = {
        "tested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "computer": platform.node(),
        "device": judge.device,
        "processor": processor_name(judge.device),
        "torch_version": torch.__version__,
        "run_name": run_directory.name,
        "model": judge.model_title,
        "image_size": [int(frames[0].shape[1]), int(frames[0].shape[0])],
        "model_input_size": list(last.model_input_size),
        "tile_count": last.tile_count,
        "different_images": len(frames),
        "reference_score": judge.reference_score,
        "direct_score": judge.direct_score,
    }
    if judge.device == "cuda":
        details["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
    write_result(output, assess(request, images, back_to_back, details))
    emit({"type": "completed", "result_path": str(output)})


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, "reconfigure", None)):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Test the speed of a completed run on this PC.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-fps", type=float, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        run(arguments.run_dir, SpeedTestRequest(arguments.target_fps, arguments.seconds), arguments.output)
    except Exception as exc:  # noqa: BLE001 - reported to the window, which shows the reason
        message = str(exc) or type(exc).__name__
        if "Attempting to deserialize object on a CUDA device" in message:
            message = NEEDS_A_GPU
        emit({"type": "error", "message": message, "details": traceback.format_exc()})
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    # Leave at once: tearing down CUDA and Lightning has nothing left to save.
    os._exit(exit_code)
