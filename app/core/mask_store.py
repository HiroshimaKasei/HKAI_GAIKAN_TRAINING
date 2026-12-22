"""Defect masks painted in the application: where they are and how they are saved.

A mask has the size of its picture and is white (255) where the defect is.  Its name is the name of
the picture plus ``_mask``, one of the two names training accepts.  A mask that was imported is copied
to a backup folder before it is changed or removed for the first time.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, PngImagePlugin

from app.models.dataset_config import SUPPORTED_IMAGE_EXTENSIONS

PAINTED_KEY = "Software"
PAINTED_VALUE = "AIGAIKAN Trainer mask painter"
MASK_LEVEL = 128  # imported masks can be gray at their edges


def matching_masks(image: Path, masks: Iterable[Path]) -> list[Path]:
    """Return the masks named exactly ``image.ext`` or ``image_mask.ext``, the names training accepts."""
    names = {image.stem.casefold(), f"{image.stem}_mask".casefold()}
    return [mask for mask in masks if mask.stem.casefold() in names]


def list_masks(folder: Path | None) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)


def read_picture(path: Path) -> np.ndarray:
    """Return the picture exactly as training reads it: RGB, without turning it by its EXIF mark."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Return a mask as an array that is ``True`` on the defect; ``size`` is (width, height)."""
    with Image.open(path) as image:
        if size is not None and image.size != size:
            raise ValueError(f"{path.name} is {image.size[0]} x {image.size[1]}, the picture is {size[0]} x {size[1]}.")
        values = np.asarray(image.convert("L"))
    # A mask file that stores the classes 0 and 1 instead of black and white.
    level = 1 if values.size and values.max() == 1 else MASK_LEVEL
    return values >= level


def was_painted_here(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            return image.info.get(PAINTED_KEY) == PAINTED_VALUE
    except OSError:
        return False


class MaskStore:
    """Finds, saves and removes the masks of one project."""

    def __init__(self, folder: Path, backup_folder: Path) -> None:
        self.folder = folder
        self.backup_folder = backup_folder
        self._by_name: dict[str, list[Path]] | None = None

    def _matches(self, image: Path) -> list[Path]:
        """Return the masks of ``image``; the folder is listed once, also for a thousand pictures."""
        if self._by_name is None:
            self._by_name = {}
            for path in list_masks(self.folder):
                self._by_name.setdefault(path.stem.casefold(), []).append(path)
        candidates = [path for name in (image.stem, f"{image.stem}_mask") for path in self._by_name.get(name.casefold(), ())]
        return matching_masks(image, candidates)

    def find(self, image: Path) -> Path | None:
        matches = self._matches(image)
        return matches[0] if matches else None

    def load(self, image: Path, size: tuple[int, int]) -> np.ndarray | None:
        path = self.find(image)
        return read_mask(path, size) if path is not None else None

    def save(self, image: Path, mask: np.ndarray) -> Path | None:
        """Save the mask; an empty one means "no mask" and removes the file. Returns the saved file."""
        earlier = self._matches(image)
        for path in earlier:
            if not was_painted_here(path):
                self._back_up(path)
        target = self.folder / f"{image.stem}_mask.png"
        if mask.any():
            self.folder.mkdir(parents=True, exist_ok=True)
            note = PngImagePlugin.PngInfo()
            note.add_text(PAINTED_KEY, PAINTED_VALUE)
            # Written beside the folder first: training must never find an unfinished mask in it.
            temporary = self.folder.parent / f".{target.name}.part"
            try:
                with temporary.open("wb") as stream:
                    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").save(stream, "PNG", pnginfo=note)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            saved: Path | None = target
        else:
            saved = None
        # Exactly one mask per picture: two would stop training as ambiguous.
        for path in earlier:
            if saved is None or path.resolve() != saved.resolve():
                path.unlink(missing_ok=True)
        self._by_name = None
        return saved

    def _back_up(self, path: Path) -> None:
        self.backup_folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, self.backup_folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{path.name}")
