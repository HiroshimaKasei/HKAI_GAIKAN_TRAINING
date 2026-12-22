"""Cameras of The Imaging Source, through their own library (IC Imaging Control 4).

The library comes with the Python package ``imagingcontrol4``.  The camera itself needs the
"IC4 GenTL Driver" of the manufacturer, which is installed once per PC.

Connecting never changes a camera: the values it already has (often tuned for a line) stay until the
operator changes one.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
import os
from pathlib import Path
from threading import Condition
from time import monotonic
from typing import Any

import numpy as np

from app.camera.base import (
    BACKEND_IMAGING_SOURCE,
    KIND_ACTION,
    KIND_CHOICE,
    KIND_NUMBER,
    KIND_SWITCH,
    KIND_TEXT,
    Camera,
    CameraError,
    CameraFormat,
    CameraInfo,
    CameraSetting,
    CameraState,
    nearest_allowed,
    readable_name,
)

LIBRARY_MISSING = "The Imaging Source library is not installed. Run Install AIGAIKAN Trainer.bat."
DRIVER_MISSING = "For Imaging Source cameras, install the manufacturer's driver first: IC4 GenTL Driver for USB3Vision Devices."
CAMERA_IN_USE = "The camera could not be opened. Close other programs that use it, for example IC Capture."
CAMERA_GONE = "The camera is no longer connected."
SETTING_REFUSED = "The camera did not accept this value."

# Sizes offered besides the full picture, when the sensor is larger.
COMMON_SIZES = ((2448, 2048), (2048, 2048), (1920, 1200), (1920, 1080), (1280, 1024), (1280, 720), (1024, 1024), (640, 480))
# Not offered: they belong to the transport, or would stop or reset the camera behind the page's back.
HIDDEN = frozenset({
    "AcquisitionStart", "AcquisitionStop", "AcquisitionMode", "DeviceReset", "TLParamsLocked", "PayloadSize",
    "TimestampLatch", "TimestampReset", "TimestampLatchValue", "WidthMax", "HeightMax", "SensorWidth", "SensorHeight",
})
HIDDEN_GROUPS = frozenset({"Chunk Data", "Chunk Data Control", "Camera Register Control", "Test Control"})
SAVE_QUESTION = "This overwrites the settings stored inside the camera. Other programs that use this camera get them too. Continue?"
CONFIRMED_ACTIONS = {"UserSetSave": SAVE_QUESTION}
# Properties the camera only accepts while no pictures are being taken.
STREAM_PROPERTIES = frozenset({"Width", "Height", "PixelFormat", "BinningHorizontal", "BinningVertical", "UserSetLoad"})

_library_ready = False


def _library() -> Any:
    """Import and start the library once per process; it stays loaded until the program ends."""
    global _library_ready  # noqa: PLW0603
    try:
        import imagingcontrol4 as ic4
    except (ImportError, OSError) as error:
        raise CameraError(LIBRARY_MISSING, str(error)) from error
    if not _library_ready:
        try:
            ic4.Library.init(api_log_level=ic4.LogLevel.ERROR, log_targets=ic4.LogTarget.STDERR)
        except RuntimeError as error:
            if "already" not in str(error).casefold():
                raise CameraError(LIBRARY_MISSING, str(error)) from error
        _library_ready = True
    return ic4


def driver_installed() -> bool:
    """Return whether any GenTL driver is there; without one no camera of this kind can be found."""
    folders = os.environ.get("GENICAM_GENTL64_PATH", "").split(os.pathsep)
    return any(folder and any(Path(folder).glob("*.cti")) for folder in folders)


def list_cameras() -> list[CameraInfo]:
    ic4 = _library()
    try:
        found = [
            CameraInfo(BACKEND_IMAGING_SOURCE, device.unique_name, device.model_name, device.serial)
            for device in ic4.DeviceEnum.devices()
        ]
    except ic4.IC4Exception as error:
        raise CameraError("Searching for Imaging Source cameras failed.", str(error)) from error
    if not found and not driver_installed():
        raise CameraError(DRIVER_MISSING)
    return found


def open_camera(info: CameraInfo) -> "ImagingSourceCamera":
    ic4 = _library()
    try:
        device = next((item for item in ic4.DeviceEnum.devices() if item.unique_name == info.identifier), None)
        if device is None:
            raise CameraError(CAMERA_GONE)
        grabber = ic4.Grabber()
        grabber.device_open(device)
    except ic4.IC4Exception as error:
        raise CameraError(CAMERA_IN_USE, str(error)) from error
    return ImagingSourceCamera(ic4, grabber, info)


def _signed_limit(value: float) -> bool:
    """Return whether a limit is only "the largest number there is", not a real limit."""
    return abs(value) >= 2**53


class ImagingSourceCamera(Camera):
    def __init__(self, ic4: Any, grabber: Any, info: CameraInfo) -> None:
        self._ic4 = ic4
        self._grabber = grabber
        self.info = info
        self._arrived = Condition()
        self._waiting_pictures = 0
        self._sink: Any = None
        self._streaming = False
        self._map = grabber.device_property_map
        # Every property with what never changes about it (name, unit, description), read once.
        self._known: list[tuple[Any, dict[str, Any]]] | None = None

    # --------------------------------------------------------------- pictures

    def _create_sink(self) -> Any:
        ic4, camera = self._ic4, self

        class Listener(ic4.QueueSinkListener):
            def sink_connected(self, sink: Any, _image_type: Any, min_buffers_required: int) -> bool:
                # A few more than needed, so that copying one picture never makes the camera skip one.
                sink.alloc_and_queue_buffers(min_buffers_required + 2)
                return True

            def sink_disconnected(self, _sink: Any) -> None:
                return None

            def frames_queued(self, _sink: Any) -> None:
                with camera._arrived:
                    camera._waiting_pictures += 1
                    camera._arrived.notify_all()

        # One finished picture is kept: a slow reader always gets the newest one, never a backlog.
        return ic4.QueueSink(Listener(), accepted_pixel_formats=[ic4.PixelFormat.BGR8], max_output_buffers=1)

    def start(self) -> None:
        if self._streaming:
            return
        try:
            self._sink = self._create_sink()
            self._waiting_pictures = 0
            self._grabber.stream_setup(self._sink)
        except self._ic4.IC4Exception as error:
            raise CameraError("The camera could not start the live picture.", str(error)) from error
        self._streaming = True

    def stop(self) -> None:
        if self._streaming:
            self._streaming = False
            try:
                self._grabber.stream_stop()
            except self._ic4.IC4Exception:
                pass  # the camera was unplugged
            self._sink = None

    def read(self, timeout_seconds: float) -> np.ndarray | None:
        deadline = monotonic() + timeout_seconds
        while self._streaming:
            newest = None
            while (buffer := self._sink.try_pop_output_buffer()) is not None:
                if newest is not None:
                    newest.release()
                newest = buffer
            if newest is not None:
                with self._arrived:
                    self._waiting_pictures = 0
                picture = newest.numpy_copy()
                newest.release()
                return picture
            remaining = deadline - monotonic()
            if remaining <= 0:
                return None
            with self._arrived:
                if not self._waiting_pictures:
                    self._arrived.wait(min(remaining, 0.1))
                self._waiting_pictures = 0
        return None

    def is_connected(self) -> bool:
        try:
            return bool(self._grabber.is_device_valid)
        except self._ic4.IC4Exception:
            return False

    def close(self) -> None:
        self.stop()
        try:
            self._grabber.device_close()
        except self._ic4.IC4Exception:
            pass

    # ----------------------------------------------------------------- format

    def _integer(self, name: str, fallback: int = 0) -> int:
        try:
            return int(self._map.get_value_int(name))
        except self._ic4.IC4Exception:
            return fallback

    def _binning(self) -> int:
        return max(self._integer("BinningHorizontal", 1), self._integer("BinningVertical", 1), 1)

    def formats(self) -> list[CameraFormat]:
        full_width, full_height = self._integer("SensorWidth"), self._integer("SensorHeight")
        if not full_width or not full_height:
            full_width, full_height = self._integer("WidthMax"), self._integer("HeightMax")
        found = [CameraFormat(f"{full_width}x{full_height}b1", full_width, full_height, note="full view")]
        try:
            if self._map.find_integer("BinningHorizontal").maximum >= 2 and self._map.find_integer("BinningVertical").maximum >= 2:
                found.append(
                    CameraFormat(f"{full_width // 2}x{full_height // 2}b2", full_width // 2, full_height // 2, note="full view, half size")
                )
        except self._ic4.IC4Exception:
            pass
        found += [
            CameraFormat(f"{width}x{height}b1", width, height, note="middle of the view")
            for width, height in COMMON_SIZES
            if width <= full_width and height <= full_height and (width, height) != (full_width, full_height)
        ]
        current = self.current_format()
        if current not in {item.key for item in found}:
            found.append(CameraFormat(current, self._integer("Width"), self._integer("Height"), note="set in the camera"))
        return found

    def current_format(self) -> str:
        return f"{self._integer('Width')}x{self._integer('Height')}b{self._binning()}"

    def set_format(self, key: str) -> None:
        size, _separator, binning = key.partition("b")
        width, height = (int(value) for value in size.split("x"))
        self._while_stopped(lambda: self._apply_format(width, height, int(binning or 1)))

    def _apply_format(self, width: int, height: int, binning: int) -> None:
        properties = self._map
        for name in ("BinningHorizontal", "BinningVertical"):
            properties.try_set_value(name, binning)
        # A size can only grow into the space the offset leaves, so the offset goes first.
        automatic_center = self._text("OffsetAutoCenter")
        if automatic_center:
            properties.try_set_value("OffsetAutoCenter", "Off")
        for name in ("OffsetX", "OffsetY"):
            properties.try_set_value(name, 0)
        for name, wanted in (("Width", width), ("Height", height)):
            prop = properties.find_integer(name)
            step = max(prop.increment, 1)
            prop.value = min(prop.minimum + (wanted - prop.minimum) // step * step, prop.maximum)
        for name, size_name, maximum_name in (("OffsetX", "Width", "WidthMax"), ("OffsetY", "Height", "HeightMax")):
            try:
                prop = properties.find_integer(name)
                step = max(prop.increment, 1)
                middle = (self._integer(maximum_name) - self._integer(size_name)) // 2
                prop.value = min(max(prop.minimum + (middle - prop.minimum) // step * step, prop.minimum), prop.maximum)
            except self._ic4.IC4Exception:
                pass  # a camera without an adjustable offset

    def _while_stopped(self, change: Any) -> None:
        """Make a change the camera refuses while pictures are being taken."""
        streaming = self._streaming
        self.stop()
        try:
            change()
        except self._ic4.IC4Exception as error:
            raise CameraError(SETTING_REFUSED, str(error)) from error
        finally:
            if streaming:
                self.start()

    # --------------------------------------------------------------- settings

    def _text(self, name: str) -> str:
        try:
            return str(self._map.get_value_str(name))
        except self._ic4.IC4Exception:
            return ""

    def _properties(self) -> list[tuple[Any, dict[str, Any]]]:
        if self._known is None:
            self._known = []
            self._collect(self._map.root_category, "", self._known)
        return self._known

    def _collect(self, category: Any, group: str, found: list[tuple[Any, dict[str, Any]]]) -> None:
        ic4 = self._ic4
        for prop in category.features:
            try:
                kind = prop.type
                if kind == ic4.PropertyType.CATEGORY:
                    title = prop.display_name
                    if title not in HIDDEN_GROUPS:
                        self._collect(prop, title, found)
                    continue
                name, visibility = prop.name, prop.visibility
                if name in HIDDEN or visibility >= ic4.PropertyVisibility.GURU:
                    continue
                numeric = kind in (ic4.PropertyType.INTEGER, ic4.PropertyType.FLOAT)
                found.append((prop, {
                    "name": name,
                    "kind": kind,
                    "title": prop.display_name or readable_name(name),
                    "group": group,
                    "expert": visibility != ic4.PropertyVisibility.BEGINNER,
                    "description": prop.description or prop.tooltip,
                    "unit": prop.unit if numeric else "",
                    "logarithmic": numeric and prop.representation.name == "LOGARITHMIC",
                }))
            except ic4.IC4Exception:
                continue  # a property this camera lists but cannot describe

    def settings(self) -> list[CameraSetting]:
        found = []
        for prop, fixed in self._properties():
            try:
                setting = self._describe(prop, fixed)
            except self._ic4.IC4Exception:
                continue  # a property that cannot be read at the moment
            if setting is not None:
                found.append(setting)
        return found

    def _describe(self, prop: Any, fixed: dict[str, Any]) -> CameraSetting | None:
        """Read what can change: the value, its limits and whether it can be set now."""
        ic4 = self._ic4
        if not prop.is_available:
            return None
        name, kind = fixed["name"], fixed["kind"]
        common = {
            "key": name,
            "title": fixed["title"],
            "group": fixed["group"],
            "expert": fixed["expert"],
            "description": fixed["description"],
            # "Locked by the stream" is not a refusal: the page stops the picture for such a change.
            "writable": not prop.is_readonly and (not prop.is_locked or prop.is_likely_locked_by_stream),
        }
        if kind == ic4.PropertyType.INTEGER or kind == ic4.PropertyType.FLOAT:
            whole = kind == ic4.PropertyType.INTEGER
            minimum, maximum, value = prop.minimum, prop.maximum, prop.value
            if _signed_limit(minimum) or _signed_limit(maximum):
                return CameraSetting(kind=KIND_TEXT, value=f"{value:g} {fixed['unit']}".strip(), **{**common, "writable": False})
            step = prop.increment if prop.increment_mode == ic4.PropertyIncrementMode.INCREMENT else 0
            return CameraSetting(
                kind=KIND_NUMBER,
                value=value,
                minimum=minimum,
                maximum=maximum,
                step=step,
                unit=fixed["unit"],
                logarithmic=fixed["logarithmic"],
                whole_numbers=whole,
                **common,
            )
        if kind == ic4.PropertyType.BOOLEAN:
            return CameraSetting(kind=KIND_SWITCH, value=bool(prop.value), **common)
        if kind == ic4.PropertyType.ENUMERATION:
            choices = tuple(
                (entry.name, entry.display_name or readable_name(entry.name.removeprefix(f"{name}_")))
                for entry in prop.entries
                if entry.is_available
            )
            return CameraSetting(kind=KIND_CHOICE, value=prop.value, choices=choices, **common)
        if kind == ic4.PropertyType.COMMAND:
            return CameraSetting(kind=KIND_ACTION, confirm=CONFIRMED_ACTIONS.get(name, ""), **common)
        if kind == ic4.PropertyType.STRING:
            return CameraSetting(kind=KIND_TEXT, value=prop.value, **{**common, "writable": False})
        return None  # registers: raw memory, nothing to adjust by hand

    def set_setting(self, key: str, value: Any) -> None:
        def change() -> None:
            prop = self._map.find(key)
            if prop.type == self._ic4.PropertyType.COMMAND:
                prop.execute()
                return
            setting = next((self._describe(prop, fixed) for _prop, fixed in self._properties() if fixed["name"] == key), None)
            if setting is not None and setting.kind == KIND_NUMBER:
                number = nearest_allowed(value, setting)
                self._map.set_value(key, int(number) if setting.whole_numbers else number)
            else:
                self._map.set_value(key, value)

        locked_by_stream = key in STREAM_PROPERTIES
        try:
            locked_by_stream = locked_by_stream or self._map.find(key).is_likely_locked_by_stream
        except self._ic4.IC4Exception as error:
            raise CameraError(SETTING_REFUSED, str(error)) from error
        if locked_by_stream and self._streaming:
            self._while_stopped(change)
            return
        try:
            change()
        except self._ic4.IC4Exception as error:
            raise CameraError(SETTING_REFUSED, str(error)) from error

    # ------------------------------------------------------------- everything

    def serialize(self) -> bytes:
        """Return every value of the camera, to put them back later."""
        return bytes(self._map.serialize())

    def deserialize(self, data: bytes) -> None:
        self._while_stopped(lambda: self._map.deserialize(bytearray(data)))

    def snapshot(self, state: CameraState | None = None) -> dict[str, Any]:
        """Also keep the library's own complete record: it covers values behind a selector (red/blue gain)."""
        return {**super().snapshot(state), "complete": b64encode(self.serialize()).decode("ascii")}

    def restore(self, snapshot: dict[str, Any]) -> list[str]:
        if snapshot.get("complete"):
            try:
                self.deserialize(b64decode(snapshot["complete"]))
                return []
            except (CameraError, ValueError):
                pass  # another model or firmware: go through the values one by one
        return super().restore(snapshot)
