"""Live check worker: judges camera pictures with a completed run until its input ends.

    python -m app.workers.live_check_worker --run-dir RUN --memory NAME --width W --height H

The window writes a picture into the shared memory (see ``app.core.live_check``), then one line to
this process; the answer is one JSON line, with the heat map in the same memory.  The first picture
is only used to load the model: ``RunFrameJudge`` judges it on both routes and refuses to work when
they disagree.  When the window ends, for whatever reason, the input ends and so does this process.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import cv2
import numpy as np
from PIL import Image

from app.core.frame_inference import RunFrameJudge
from app.core.live_check import heat_picture


def emit(message: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_judge(run_directory: Path, picture_rgb: np.ndarray) -> RunFrameJudge:
    """Load the model and check it with a picture the camera really delivers."""
    with TemporaryDirectory(prefix="aigaikan-live-check-") as folder:
        reference = Path(folder) / "reference.png"
        Image.fromarray(picture_rgb).save(reference, compress_level=1)
        return RunFrameJudge.load(run_directory, reference)


def serve(run_directory: Path, memory: SharedMemory, width: int, height: int, requests: Iterable[bytes]) -> None:
    """Answer every request; the pictures are BGR, as cameras deliver them."""
    judge = None
    for _request in requests:
        picture = cv2.cvtColor(np.ndarray((height, width, 3), np.uint8, memory.buf), cv2.COLOR_BGR2RGB)
        if judge is None:
            judge = load_judge(run_directory, picture)
            emit({"type": "ready", "device": judge.device})
            continue
        judgement = judge.judge(picture, with_map=True)
        heat = heat_picture(judgement.anomaly_map)
        np.ndarray(heat.shape, np.uint8, memory.buf, width * height * 3)[:] = heat
        emit(
            {
                "type": "judged",
                "score": judgement.score.value,
                "threshold": judge.threshold,
                "is_ng": judge.is_ng(judgement),
                "heat_width": heat.shape[1],
                "heat_height": heat.shape[0],
            }
        )


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, "reconfigure", None)):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Judge live pictures with a completed run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--memory", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    arguments = parser.parse_args(argv)
    try:
        memory = SharedMemory(name=arguments.memory)
        serve(arguments.run_dir, memory, arguments.width, arguments.height, sys.stdin.buffer)
    except Exception as exc:  # noqa: BLE001 - reported to the window, which shows the reason
        emit({"type": "error", "message": str(exc) or type(exc).__name__, "details": traceback.format_exc()})
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    # Leave at once: tearing down CUDA and Lightning has nothing left to save.
    os._exit(exit_code)
