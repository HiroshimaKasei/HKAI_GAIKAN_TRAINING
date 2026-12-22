"""Saves camera pictures into a project and remembers the camera settings they were taken with."""

from __future__ import annotations

import csv
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from app.core.capture_provenance import METADATA_NAME

OK = "ok"
NG = "ng"
PREFIXES = {OK: "OK", NG: "NG"}
SETTINGS_FILE_NAME = "camera.json"
SETTINGS_VERSION = 1
# Values that change how a part looks: compared with those of the earlier pictures.
COMPARED_SETTINGS = (
    "ExposureTime", "Gain", "Gamma", "BlackLevel", "Brightness", "Contrast", "Saturation", "Hue", "Sharpness",
    "BalanceWhiteTemperature", "ReverseX", "ReverseY", "Focus", "Zoom",
)


def picture_name(kind: str, moment: datetime) -> str:
    """Return a file name that sorts by time: ``OK_20261222_101530_123``."""
    return f"{PREFIXES[kind]}_{moment:%Y%m%d_%H%M%S}_{moment.microsecond // 1000:03d}"


def save_picture(folder: Path, kind: str, picture: np.ndarray, moment: datetime | None = None) -> Path:
    """Save one blue-green-red picture without loss; never overwrites and never leaves half a file."""
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    stem = picture_name(kind, moment or datetime.now())
    encoded, data = cv2.imencode(".png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not encoded:
        raise OSError("The picture could not be converted to PNG.")
    number = 1
    target = folder / f"{stem}.png"
    while target.exists():
        number += 1
        target = folder / f"{stem}_{number}.png"
    # Written beside the folder first: training must never find an unfinished picture in it.
    temporary = folder.parent / f".{target.name}.part"
    try:
        temporary.write_bytes(data.tobytes())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def note_capture(picture: Path, session: str, camera: str) -> bool:
    """Add the picture to the folder's capture metadata, if the folder uses it.

    Once a folder has ``capture_metadata.csv``, every picture in it needs a row, or training refuses
    the folder.  A folder without the file stays without it.
    """
    path = picture.parent / METADATA_NAME
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8-sig")
    header = next(csv.reader(text.splitlines()), [])
    # Pictures of one session look alike, so they must stay together when the images are split.
    group = next((name for name in ("capture_session_id", "group_id", "production_lot_id") if name in header), None)
    if "path" not in header or group is None:
        raise ValueError(f"{METADATA_NAME} needs the columns path and capture_session_id.")
    values = {"path": picture.name, "camera_id": camera, group: session}
    with path.open("a", encoding="utf-8", newline="") as stream:
        if text and not text.endswith("\n"):
            stream.write("\n")
        csv.writer(stream, lineterminator="\n").writerow([values.get(column, "") for column in header])
    return True


def forget_capture(picture: Path) -> None:
    """Remove a deleted picture from the capture metadata again."""
    path = picture.parent / METADATA_NAME
    if not path.is_file():
        return
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
    if not rows or "path" not in rows[0]:
        return
    column = rows[0].index("path")
    kept = [row for index, row in enumerate(rows) if index == 0 or len(row) <= column or row[column] != picture.name]
    if len(kept) != len(rows):
        temporary = path.parent.parent / f".{METADATA_NAME}.part"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(kept)
        os.replace(temporary, path)


# ---------------------------------------------------- settings of a project


def write_settings(project_root: Path, camera: dict[str, str], snapshot: dict[str, Any]) -> Path:
    path = project_root / SETTINGS_FILE_NAME
    payload = {
        "camera_settings_version": SETTINGS_VERSION,
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "camera": camera,
        **snapshot,
    }
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_settings(project_root: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads((project_root / SETTINGS_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("camera_settings_version") != SETTINGS_VERSION:
        return None
    return payload if isinstance(payload.get("values"), dict) else None


def differences(stored: dict[str, Any], format_key: str, values: dict[str, Any]) -> list[str]:
    """Return the names of the settings that no longer have the value of the earlier pictures."""
    changed = []
    if stored.get("format") and stored["format"] != format_key:
        changed.append("format")
    earlier = stored.get("values", {})
    for key in COMPARED_SETTINGS:
        if key not in earlier or key not in values:
            continue
        before, now = earlier[key], values[key]
        numbers = isinstance(before, (int, float)) and isinstance(now, (int, float)) and not isinstance(before, bool)
        # A camera rounds a value to what it can do: ignore half a percent.
        same = abs(before - now) <= max(abs(before), abs(now)) * 0.005 if numbers else before == now
        if not same:
            changed.append(key)
    return changed
