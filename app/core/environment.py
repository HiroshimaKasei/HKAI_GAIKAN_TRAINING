"""Which Python environment this installation runs in.

Since 0.8.0 the application lives in the ``.venv`` folder inside its own folder, made by
``scripts/setup.ps1``.  Up to 0.7.2 the installer could also use a Conda environment.  Such an
installation keeps working; the launcher offers to move it.

Only the standard library is used here: the launcher imports this before the loading page appears.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import time

from app.core.updater import STATE_DIRECTORY_NAME

VENV_DIRECTORY_NAME = ".venv"
# Written by scripts/setup.ps1 (common.ps1 knows the same name) while the packages are not complete.
UNFINISHED_FILE_NAME = "aigaikan_unfinished"
ASKED_FILE_NAME = "asked_to_move"
ASK_AGAIN_SECONDS = 7 * 24 * 3600


def runs_in_own_environment(root: Path, prefix: str | None = None) -> bool:
    """Return whether this process uses the ``.venv`` folder of the application at ``root``."""
    try:
        return Path(prefix or sys.prefix).resolve() == (root / VENV_DIRECTORY_NAME).resolve()
    except OSError:
        return False


def finished_environment_python(root: Path) -> Path | None:
    """Return the interpreter in ``.venv`` when that installation is complete."""
    environment = root / VENV_DIRECTORY_NAME
    python = environment / "Scripts" / "pythonw.exe"
    if python.is_file() and not (environment / UNFINISHED_FILE_NAME).exists():
        return python
    return None


def should_ask_to_move(root: Path, now: float | None = None) -> bool:
    """Return whether the operator should be asked now; after "Later" the question rests for a week."""
    try:
        asked = (root / STATE_DIRECTORY_NAME / ASKED_FILE_NAME).stat().st_mtime
    except OSError:
        return True
    return (time() if now is None else now) - asked >= ASK_AGAIN_SECONDS


def remember_later(root: Path) -> None:
    """The operator chose "Later"."""
    path = root / STATE_DIRECTORY_NAME / ASKED_FILE_NAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("The question whether to move this PC to .venv was answered with Later.\n", encoding="utf-8")
    except OSError:
        return  # only a convenience: the question then comes again at the next start
