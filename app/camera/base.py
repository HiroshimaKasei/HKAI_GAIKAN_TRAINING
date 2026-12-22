"""What the Camera page needs from a camera, whatever its make.

A camera is opened, used and closed on one thread (``worker.CameraWorker``).  Pictures are uint8
arrays with the channels in the order blue, green, red, the order OpenCV writes files in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

KIND_NUMBER = "number"
KIND_CHOICE = "choice"
KIND_SWITCH = "switch"
KIND_ACTION = "action"
KIND_TEXT = "text"

BACKEND_IMAGING_SOURCE = "imaging_source"
BACKEND_DIRECTSHOW = "directshow"
BACKEND_TITLES = {BACKEND_IMAGING_SOURCE: "Imaging Source", BACKEND_DIRECTSHOW: "Generic camera"}

# The settings shown first, in this order; every camera has some of them under these keys.
MAIN_SETTINGS = (
    "ExposureAuto",
    "ExposureTime",
    "GainAuto",
    "Gain",
    "BalanceWhiteAuto",
    "BalanceWhiteTemperature",
    "Brightness",
    "Contrast",
    "Gamma",
    "Sharpness",
    "Focus",
    "Zoom",
    "AcquisitionFrameRate",
)
# Automatic functions that make pictures of the same part look different from each other.
AUTOMATIC_SETTINGS = ("ExposureAuto", "GainAuto", "BalanceWhiteAuto", "FocusAuto")


class CameraError(RuntimeError):
    """A camera problem with a sentence for the operator (an English text with a Japanese entry)."""

    def __init__(self, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CameraInfo:
    """One connected camera."""

    backend: str
    identifier: str
    name: str
    serial: str = ""

    @property
    def title(self) -> str:
        return f"{self.name}  ({self.serial})" if self.serial else self.name


@dataclass(frozen=True, slots=True)
class CameraFormat:
    """One picture size the camera can deliver."""

    key: str
    width: int
    height: int
    fps: float = 0.0
    pixel_format: str = ""
    note: str = ""  # English text, for example "full view"

    @property
    def size_text(self) -> str:
        return f"{self.width} x {self.height}"


@dataclass(frozen=True, slots=True)
class CameraSetting:
    """One adjustable property with its present value and limits."""

    key: str
    title: str
    kind: str
    value: Any = None
    group: str = ""
    minimum: float = 0.0
    maximum: float = 0.0
    step: float = 0.0  # 0: any value between the limits
    unit: str = ""
    choices: tuple[tuple[str, str], ...] = ()  # (value, title)
    logarithmic: bool = False
    whole_numbers: bool = False
    writable: bool = True
    expert: bool = False
    description: str = ""
    confirm: str = ""  # question to ask before an action that cannot be taken back

    @property
    def is_main(self) -> bool:
        return self.key in MAIN_SETTINGS


@dataclass(frozen=True, slots=True)
class CameraState:
    """Everything the page shows about an open camera."""

    info: CameraInfo
    formats: tuple[CameraFormat, ...] = ()
    current_format: str = ""
    settings: tuple[CameraSetting, ...] = field(default_factory=tuple)

    def setting(self, key: str) -> CameraSetting | None:
        return next((setting for setting in self.settings if setting.key == key), None)

    def active_automatics(self) -> list[CameraSetting]:
        """Return the automatic functions that are switched on now."""
        return [
            setting
            for setting in self.settings
            if setting.key in AUTOMATIC_SETTINGS and str(setting.value).casefold() not in ("off", "false", "none", "")
        ]


class Camera(ABC):
    """An open camera. All methods are called from the thread that opened it."""

    info: CameraInfo

    @abstractmethod
    def formats(self) -> list[CameraFormat]: ...

    @abstractmethod
    def current_format(self) -> str: ...

    @abstractmethod
    def set_format(self, key: str) -> None: ...

    @abstractmethod
    def settings(self) -> list[CameraSetting]: ...

    @abstractmethod
    def set_setting(self, key: str, value: Any) -> None: ...

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def read(self, timeout_seconds: float) -> np.ndarray | None:
        """Return the newest picture that was not returned before, or ``None`` after the timeout."""

    @abstractmethod
    def close(self) -> None: ...

    def is_connected(self) -> bool:
        return True

    def snapshot(self, state: CameraState | None = None) -> dict[str, Any]:
        """Return the present values in a form that can be stored and given to :meth:`restore`.

        ``state`` is what was read from the camera last; with it nothing is read again.
        """
        state = state or self.state()
        values = {
            setting.key: setting.value
            for setting in state.settings
            if setting.kind in (KIND_NUMBER, KIND_CHOICE, KIND_SWITCH)
        }
        return {"format": state.current_format, "values": values}

    def restore(self, snapshot: dict[str, Any]) -> list[str]:
        """Put stored values back; return the settings this camera did not accept.

        Automatic functions first: while one is on, the value it controls cannot be set.
        """
        refused = []
        if snapshot.get("format") and snapshot["format"] != self.current_format():
            try:
                self.set_format(str(snapshot["format"]))
            except CameraError:
                refused.append("format")
        values = snapshot.get("values") or {}
        for key in sorted(values, key=lambda name: not name.endswith("Auto")):
            present = {setting.key: setting for setting in self.settings()}.get(key)
            if present is None or not present.writable or present.value == values[key]:
                continue
            try:
                self.set_setting(key, values[key])
            except CameraError:
                refused.append(key)
        return refused

    def state(self) -> CameraState:
        return CameraState(self.info, tuple(self.formats()), self.current_format(), tuple(self.settings()))


def readable_name(identifier: str) -> str:
    """Turn ``BalanceWhiteAutoPreset`` into ``Balance White Auto Preset``."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", identifier.replace("_", " "))
    return re.sub(r"\s+", " ", words).strip()


def nearest_allowed(value: float, setting: CameraSetting) -> float:
    """Return the allowed value closest to ``value``."""
    value = min(max(float(value), setting.minimum), setting.maximum)
    if setting.step > 0:
        value = setting.minimum + round((value - setting.minimum) / setting.step) * setting.step
        value = min(value, setting.maximum)
    return float(round(value)) if setting.whole_numbers else value


def list_cameras() -> tuple[list[CameraInfo], list[str]]:
    """Return every connected camera and, for each kind that cannot be searched, the reason why."""
    from app.camera import directshow, imaging_source

    cameras: list[CameraInfo] = []
    problems: list[str] = []
    for module in (imaging_source, directshow):
        try:
            cameras += module.list_cameras()
        except CameraError as error:
            problems.append(error.message)
    return cameras, problems


def open_camera(info: CameraInfo) -> Camera:
    from app.camera import directshow, imaging_source

    module = imaging_source if info.backend == BACKEND_IMAGING_SOURCE else directshow
    return module.open_camera(info)
