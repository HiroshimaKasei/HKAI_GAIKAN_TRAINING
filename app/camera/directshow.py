"""Generic cameras (USB webcams, capture cards, virtual cameras) through DirectShow.

DirectShow is Windows' own camera interface: it lists the exact picture formats of a camera and every
control its driver offers, with limits and default values.  The pictures are taken over in the
camera's own format and converted here, so no extra decoder is needed.

Only the few interfaces used are declared, in the order of their methods in the Windows headers.
"""

from __future__ import annotations

import atexit
from collections.abc import Iterator
import ctypes
from ctypes import HRESULT, POINTER, byref, c_byte, c_long, c_longlong, c_ubyte, c_ulong, c_void_p, c_wchar_p, cast
import threading
from threading import Condition
from time import monotonic
from typing import Any

import numpy as np

from app.camera.base import (
    BACKEND_DIRECTSHOW,
    KIND_CHOICE,
    KIND_NUMBER,
    Camera,
    CameraError,
    CameraFormat,
    CameraInfo,
    CameraSetting,
    nearest_allowed,
)

LIBRARY_MISSING = "Generic cameras need the package comtypes. Run Install AIGAIKAN Trainer.bat."
CAMERA_IN_USE = "The camera could not be opened. Close other programs that use it."
CAMERA_GONE = "The camera is no longer connected."
SETTING_REFUSED = "The camera did not accept this value."
NO_FORMAT = "This camera offers no picture at the moment. If it is a virtual camera, start its program first."

FLAG_AUTO, FLAG_MANUAL = 1, 2

# (number in IAMCameraControl / IAMVideoProcAmp, key, title, name of the automatic switch)
CAMERA_CONTROLS = (
    (4, "ExposureTime", "Exposure", "ExposureAuto"),
    (6, "Focus", "Focus", "FocusAuto"),
    (3, "Zoom", "Zoom", "ZoomAuto"),
    (5, "Iris", "Iris", "IrisAuto"),
    (0, "Pan", "Pan", "PanAuto"),
    (1, "Tilt", "Tilt", "TiltAuto"),
    (2, "Roll", "Roll", "RollAuto"),
)
PICTURE_CONTROLS = (
    (0, "Brightness", "Brightness", "BrightnessAuto"),
    (1, "Contrast", "Contrast", "ContrastAuto"),
    (2, "Hue", "Hue", "HueAuto"),
    (3, "Saturation", "Saturation", "SaturationAuto"),
    (4, "Sharpness", "Sharpness", "SharpnessAuto"),
    (5, "Gamma", "Gamma", "GammaAuto"),
    (6, "ColorEnable", "Color", "ColorEnableAuto"),
    (7, "BalanceWhiteTemperature", "White Balance", "BalanceWhiteAuto"),
    (8, "BacklightCompensation", "Backlight Compensation", "BacklightCompensationAuto"),
    (9, "Gain", "Gain", "GainAuto"),
)
AUTO_SUFFIX = "Auto"

# Picture formats that can be converted here, best first for the same size and rate.
PIXEL_FORMATS = ("YUY2", "UYVY", "NV12", "I420", "IYUV", "YV12", "RGB24", "RGB32", "MJPG", "Y800", "GREY")


def _fourcc_guid(code: str) -> str:
    value = int.from_bytes(code.encode("ascii"), "little")
    return f"{{{value:08X}-0000-0010-8000-00AA00389B71}}"


SUBTYPES = {_fourcc_guid(code): code for code in PIXEL_FORMATS if not code.startswith("RGB")}
SUBTYPES["{E436EB7D-524F-11CE-9F53-0020AF0BA770}"] = "RGB24"
SUBTYPES["{E436EB7E-524F-11CE-9F53-0020AF0BA770}"] = "RGB32"
FORMAT_VIDEO_INFO = "{05589F80-C356-11CE-BF01-00AA0055595A}"
FORMAT_VIDEO_INFO2 = "{F72A76A0-EB0A-11D0-ACE4-0000C0CC16BA}"
MEDIA_TYPE_VIDEO = "{73646976-0000-0010-8000-00AA00389B71}"


def to_bgr(data: np.ndarray, width: int, height: int, pixel_format: str) -> np.ndarray:
    """Convert one picture as the camera sent it into a blue-green-red picture, top row first."""
    import cv2

    if pixel_format == "MJPG":
        picture = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if picture is None:
            raise ValueError("The camera sent a damaged picture.")
        return picture
    if pixel_format in ("RGB24", "RGB32"):
        # Rows are filled up to a multiple of four bytes and stored from the bottom to the top.
        channels = 3 if pixel_format == "RGB24" else 4
        stride = (width * channels + 3) // 4 * 4
        rows = data[: stride * height].reshape(height, stride)[::-1, : width * channels]
        return np.ascontiguousarray(rows.reshape(height, width, channels)[:, :, :3])
    if pixel_format in ("Y800", "GREY"):
        return cv2.cvtColor(data[: width * height].reshape(height, width), cv2.COLOR_GRAY2BGR)
    if pixel_format in ("YUY2", "UYVY"):
        code = cv2.COLOR_YUV2BGR_YUY2 if pixel_format == "YUY2" else cv2.COLOR_YUV2BGR_UYVY
        return cv2.cvtColor(data[: width * height * 2].reshape(height, width, 2), code)
    code = {
        "NV12": cv2.COLOR_YUV2BGR_NV12,
        "YV12": cv2.COLOR_YUV2BGR_YV12,
        "I420": cv2.COLOR_YUV2BGR_I420,
        "IYUV": cv2.COLOR_YUV2BGR_I420,
    }[pixel_format]
    return cv2.cvtColor(data[: width * height * 3 // 2].reshape(height * 3 // 2, width), code)


def select_formats(found: list[tuple[int, int, float, str]]) -> dict[str, tuple[CameraFormat, int]]:
    """Return one entry per size, rate and pixel format, largest picture first: key -> (format, index)."""
    order = {code: position for position, code in enumerate(PIXEL_FORMATS)}
    selected: dict[str, tuple[CameraFormat, int]] = {}
    for index, (width, height, fps, pixel_format) in enumerate(found):
        key = f"{width}x{height}@{fps:.5g} {pixel_format}"
        if key not in selected:
            selected[key] = (CameraFormat(key, width, height, fps, pixel_format), index)
    return dict(
        sorted(
            selected.items(),
            key=lambda item: (
                -item[1][0].width * item[1][0].height,
                -item[1][0].width,
                -item[1][0].fps,
                order[item[1][0].pixel_format],
            ),
        )
    )


# ------------------------------------------------------- Windows declarations


class _Size(ctypes.Structure):
    _fields_ = [("cx", c_long), ("cy", c_long)]


class _Rect(ctypes.Structure):
    _fields_ = [("left", c_long), ("top", c_long), ("right", c_long), ("bottom", c_long)]


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("size", c_ulong), ("width", c_long), ("height", c_long), ("planes", ctypes.c_ushort), ("bits", ctypes.c_ushort),
        ("compression", c_ulong), ("image_size", c_ulong), ("x", c_long), ("y", c_long), ("used", c_ulong), ("important", c_ulong),
    ]


class _VideoInfoHeader(ctypes.Structure):
    _fields_ = [
        ("source", _Rect), ("target", _Rect), ("bit_rate", c_ulong), ("error_rate", c_ulong), ("frame_time", c_longlong),
        ("bitmap", _BitmapInfoHeader),
    ]


class _VideoInfoHeader2(ctypes.Structure):
    _fields_ = [
        ("source", _Rect), ("target", _Rect), ("bit_rate", c_ulong), ("error_rate", c_ulong), ("frame_time", c_longlong),
        ("interlace", c_ulong), ("copy_protect", c_ulong), ("aspect_x", c_ulong), ("aspect_y", c_ulong), ("control", c_ulong),
        ("reserved", c_ulong), ("bitmap", _BitmapInfoHeader),
    ]


_declared: Any = None


def _windows() -> Any:
    """Declare the DirectShow interfaces once; needs the package ``comtypes``."""
    global _declared  # noqa: PLW0603
    if _declared is not None:
        return _declared
    try:
        import sys

        first_import = "comtypes" not in sys.modules
        # This module runs on its own thread; the setting only matters when comtypes is first imported.
        if not hasattr(sys, "coinit_flags"):
            sys.coinit_flags = 0
        import comtypes

        if first_import and threading.current_thread() is not threading.main_thread():
            # comtypes prepared COM for this thread, but would end it for the main thread when the
            # program exits. There it belongs to Qt, which then crashes. Only its flag is still needed.
            atexit.unregister(comtypes._shutdown)
            atexit.register(comtypes._shutdown, lambda: None)
        from comtypes import COMMETHOD, GUID, IUnknown
        from comtypes.automation import VARIANT
    except (ImportError, OSError) as error:
        raise CameraError(LIBRARY_MISSING, str(error)) from error

    class MediaType(ctypes.Structure):
        _fields_ = [
            ("major", GUID), ("sub", GUID), ("fixed_size", c_long), ("temporal", c_long), ("sample_size", c_ulong),
            ("format_type", GUID), ("unknown", c_void_p), ("format_size", c_ulong), ("format", POINTER(c_ubyte)),
        ]

    def skip(name: str) -> Any:
        """A method that is not used but takes its place in the table."""
        return COMMETHOD([], HRESULT, name)

    class IPropertyBag(IUnknown):
        _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Read", (["in"], c_wchar_p, "name"), (["in", "out"], POINTER(VARIANT), "value"), (["in"], c_void_p, "log")),
            skip("Write"),
        ]

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
        _methods_ = [
            skip("GetClassID"), skip("IsDirty"), skip("Load"), skip("Save"), skip("GetSizeMax"),
            COMMETHOD([], HRESULT, "BindToObject", (["in"], c_void_p, "context"), (["in"], c_void_p, "left"), (["in"], POINTER(GUID), "iid"), (["out"], POINTER(c_void_p), "result")),
            COMMETHOD([], HRESULT, "BindToStorage", (["in"], c_void_p, "context"), (["in"], c_void_p, "left"), (["in"], POINTER(GUID), "iid"), (["out"], POINTER(c_void_p), "result")),
        ]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Next", (["in"], c_ulong, "count"), (["out"], POINTER(POINTER(IMoniker)), "result"), (["out"], POINTER(c_ulong), "fetched")),
        ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [
            COMMETHOD([], HRESULT, "CreateClassEnumerator", (["in"], POINTER(GUID), "category"), (["out"], POINTER(POINTER(IEnumMoniker)), "result"), (["in"], c_ulong, "flags")),
        ]

    class IEnumMediaTypes(IUnknown):
        _iid_ = GUID("{89C31040-846B-11CE-97D3-00AA0055595A}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Next", (["in"], c_ulong, "count"), (["out"], POINTER(POINTER(MediaType)), "result"), (["out"], POINTER(c_ulong), "fetched")),
        ]

    class IPin(IUnknown):
        _iid_ = GUID("{56A86891-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            skip("Connect"), skip("ReceiveConnection"), skip("Disconnect"), skip("ConnectedTo"), skip("ConnectionMediaType"), skip("QueryPinInfo"),
            COMMETHOD([], HRESULT, "QueryDirection", (["out"], POINTER(ctypes.c_int), "direction")),
            skip("QueryId"), skip("QueryAccept"),
            COMMETHOD([], HRESULT, "EnumMediaTypes", (["out"], POINTER(POINTER(IEnumMediaTypes)), "result")),
        ]

    class IEnumPins(IUnknown):
        _iid_ = GUID("{56A86892-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Next", (["in"], c_ulong, "count"), (["out"], POINTER(POINTER(IPin)), "result"), (["out"], POINTER(c_ulong), "fetched")),
        ]

    class IBaseFilter(IUnknown):
        _iid_ = GUID("{56A86895-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            skip("GetClassID"), skip("Stop"), skip("Pause"), skip("Run"), skip("GetState"), skip("SetSyncSource"), skip("GetSyncSource"),
            COMMETHOD([], HRESULT, "EnumPins", (["out"], POINTER(POINTER(IEnumPins)), "result")),
        ]

    class IGraphBuilder(IUnknown):  # IFilterGraph comes first in its table
        _iid_ = GUID("{56A868A9-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            COMMETHOD([], HRESULT, "AddFilter", (["in"], POINTER(IBaseFilter), "filter"), (["in"], c_wchar_p, "name")),
            COMMETHOD([], HRESULT, "RemoveFilter", (["in"], POINTER(IBaseFilter), "filter")),
            skip("EnumFilters"), skip("FindFilterByName"),
            COMMETHOD([], HRESULT, "ConnectDirect", (["in"], POINTER(IPin), "output"), (["in"], POINTER(IPin), "input"), (["in"], c_void_p, "media_type")),
        ]

    class IMediaControl(IUnknown):  # IDispatch comes first in its table
        _iid_ = GUID("{56A868B1-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            skip("GetTypeInfoCount"), skip("GetTypeInfo"), skip("GetIDsOfNames"), skip("Invoke"),
            COMMETHOD([], HRESULT, "Run"), COMMETHOD([], HRESULT, "Pause"), COMMETHOD([], HRESULT, "Stop"),
        ]

    class IMediaFilter(IUnknown):
        _iid_ = GUID("{56A86899-0AD4-11CE-B03A-0020AF0BA770}")
        _methods_ = [
            skip("GetClassID"), skip("Stop"), skip("Pause"), skip("Run"), skip("GetState"),
            COMMETHOD([], HRESULT, "SetSyncSource", (["in"], c_void_p, "clock")),
        ]

    class IAMStreamConfig(IUnknown):
        _iid_ = GUID("{C6E13340-30AC-11D0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD([], HRESULT, "SetFormat", (["in"], POINTER(MediaType), "media_type")),
            COMMETHOD([], HRESULT, "GetFormat", (["out"], POINTER(POINTER(MediaType)), "media_type")),
            COMMETHOD([], HRESULT, "GetNumberOfCapabilities", (["out"], POINTER(ctypes.c_int), "count"), (["out"], POINTER(ctypes.c_int), "size")),
            COMMETHOD([], HRESULT, "GetStreamCaps", (["in"], ctypes.c_int, "index"), (["out"], POINTER(POINTER(MediaType)), "media_type"), (["in"], c_void_p, "capabilities")),
        ]

    def control_methods() -> list[Any]:
        number = POINTER(c_long)
        return [
            COMMETHOD([], HRESULT, "GetRange", (["in"], c_long, "property"), (["out"], number, "minimum"), (["out"], number, "maximum"), (["out"], number, "step"), (["out"], number, "default"), (["out"], number, "flags")),
            COMMETHOD([], HRESULT, "Set", (["in"], c_long, "property"), (["in"], c_long, "value"), (["in"], c_long, "flags")),
            COMMETHOD([], HRESULT, "Get", (["in"], c_long, "property"), (["out"], number, "value"), (["out"], number, "flags")),
        ]

    class IAMVideoProcAmp(IUnknown):
        _iid_ = GUID("{C6E13360-30AC-11D0-A18C-00A0C9118956}")
        _methods_ = control_methods()

    class IAMCameraControl(IUnknown):
        _iid_ = GUID("{C6E13370-30AC-11D0-A18C-00A0C9118956}")
        _methods_ = control_methods()

    class ISampleGrabberCB(IUnknown):
        _iid_ = GUID("{0579154A-2B53-4994-B0D0-E773148EFF85}")
        _methods_ = [
            COMMETHOD([], HRESULT, "SampleCB", (["in"], ctypes.c_double, "time"), (["in"], c_void_p, "sample")),
            COMMETHOD([], HRESULT, "BufferCB", (["in"], ctypes.c_double, "time"), (["in"], POINTER(c_ubyte), "buffer"), (["in"], c_long, "length")),
        ]

    class ISampleGrabber(IUnknown):
        _iid_ = GUID("{6B652FFF-11FE-4FCE-92AD-0266B5D7C78F}")
        _methods_ = [
            COMMETHOD([], HRESULT, "SetOneShot", (["in"], ctypes.c_int, "one_shot")),
            COMMETHOD([], HRESULT, "SetMediaType", (["in"], POINTER(MediaType), "media_type")),
            COMMETHOD([], HRESULT, "GetConnectedMediaType", (["out"], POINTER(MediaType), "media_type")),
            COMMETHOD([], HRESULT, "SetBufferSamples", (["in"], ctypes.c_int, "buffer")),
            skip("GetCurrentBuffer"), skip("GetCurrentSample"),
            COMMETHOD([], HRESULT, "SetCallback", (["in"], POINTER(ISampleGrabberCB), "callback"), (["in"], c_long, "method")),
        ]

    class PictureCallback(comtypes.COMObject):
        """Receives each picture on a thread of DirectShow; copies it and returns at once."""

        _com_interfaces_ = [ISampleGrabberCB]

        def __init__(self, receive: Any) -> None:
            super().__init__()
            self._receive = receive

        def SampleCB(self, _time: float, _sample: Any) -> int:  # noqa: N802 - Windows name
            return 0

        def BufferCB(self, _time: float, buffer: Any, length: int) -> int:  # noqa: N802 - Windows name
            self._receive(np.ctypeslib.as_array(buffer, shape=(length,)).copy() if length > 0 else None)
            return 0

    class Declared:
        pass

    declared = Declared()
    for name, value in locals().copy().items():
        if name not in ("declared", "skip", "control_methods", "sys"):
            setattr(declared, name, value)
    declared.create = lambda clsid, interface: comtypes.CoCreateInstance(GUID(clsid), interface, comtypes.CLSCTX_INPROC_SERVER)
    declared.release_media_type = _release_media_type
    _declared = declared
    return declared


def _release_media_type(pointer: Any) -> None:
    """Free a media type Windows allocated for us."""
    if not pointer:
        return
    free = ctypes.windll.ole32.CoTaskMemFree
    free.argtypes = [c_void_p]
    if pointer.contents.format_size and pointer.contents.format:
        free(cast(pointer.contents.format, c_void_p))
    free(cast(pointer, c_void_p))


CLSID_DEVICE_ENUMERATOR = "{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}"
CATEGORY_VIDEO_INPUT = "{860BB310-5D01-11D0-BD3B-00A0C911CE86}"
CLSID_FILTER_GRAPH = "{E436EBB3-524F-11CE-9F53-0020AF0BA770}"
CLSID_SAMPLE_GRABBER = "{C1F400A0-3F08-11D3-9F0B-006008039E37}"
CLSID_NULL_RENDERER = "{C1F400A4-3F08-11D3-9F0B-006008039E37}"


def _start_com() -> None:
    """Prepare this thread for COM; harmless when it already is."""
    try:
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    except (AttributeError, OSError) as error:
        raise CameraError(LIBRARY_MISSING, str(error)) from error


def _devices() -> list[tuple[CameraInfo, Any]]:
    """Return every DirectShow camera with the object that opens it."""
    _start_com()
    windows = _windows()
    enumerator = windows.create(CLSID_DEVICE_ENUMERATOR, windows.ICreateDevEnum)
    monikers = enumerator.CreateClassEnumerator(byref(windows.GUID(CATEGORY_VIDEO_INPUT)), 0)
    found: list[tuple[CameraInfo, Any]] = []
    while monikers:
        try:
            moniker, fetched = monikers.Next(1)
        except windows.comtypes.COMError:
            break
        if not fetched or not moniker:
            break
        try:
            bag = cast(moniker.BindToStorage(None, None, byref(windows.IPropertyBag._iid_)), POINTER(windows.IPropertyBag))
        except windows.comtypes.COMError:
            continue
        name = _read_property(windows, bag, "FriendlyName") or "Camera"
        path = _read_property(windows, bag, "DevicePath") or _read_property(windows, bag, "CLSID") or name
        found.append((CameraInfo(BACKEND_DIRECTSHOW, path, name), moniker))
    # Two cameras of the same model have the same name: number them.
    names = [info.name for info, _moniker in found]
    return [
        (info if names.count(info.name) == 1 else CameraInfo(info.backend, info.identifier, info.name, f"#{names[: index + 1].count(info.name)}"), moniker)
        for index, (info, moniker) in enumerate(found)
    ]


def _read_property(windows: Any, bag: Any, name: str) -> str:
    value = windows.VARIANT("")
    try:
        result = bag.Read(name, value, None)
    except windows.comtypes.COMError:
        return ""
    text = getattr(result, "value", result)
    return text if isinstance(text, str) else str(getattr(value, "value", "") or "")


def list_cameras() -> list[CameraInfo]:
    try:
        return [info for info, _moniker in _devices()]
    except OSError as error:
        raise CameraError("Searching for generic cameras failed.", str(error)) from error


def open_camera(info: CameraInfo) -> "DirectShowCamera":
    windows = _windows()
    moniker = next((moniker for found, moniker in _devices() if found.identifier == info.identifier), None)
    if moniker is None:
        raise CameraError(CAMERA_GONE)
    try:
        source = cast(moniker.BindToObject(None, None, byref(windows.IBaseFilter._iid_)), POINTER(windows.IBaseFilter))
        return DirectShowCamera(windows, source, info)
    except (OSError, windows.comtypes.COMError) as error:
        raise CameraError(CAMERA_IN_USE, str(error)) from error


class DirectShowCamera(Camera):
    def __init__(self, windows: Any, source: Any, info: CameraInfo) -> None:
        self._windows = windows
        self._source = source
        self.info = info
        self._arrived = Condition()
        self._newest: np.ndarray | None = None
        self._running = False
        self._graph = windows.create(CLSID_FILTER_GRAPH, windows.IGraphBuilder)
        self._graph.AddFilter(source, "Camera")
        self._output = self._pin(source, output=True)
        self._stream = self._output.QueryInterface(windows.IAMStreamConfig)
        self._formats = select_formats(self._read_formats())
        if not self._formats:
            raise CameraError(NO_FORMAT)
        self._format = self._active_format()
        self._connected: tuple[Any, ...] = ()
        self._callback: Any = None
        self._controls = {
            interface: self._interface(source, interface) for interface in (windows.IAMCameraControl, windows.IAMVideoProcAmp)
        }

    def _interface(self, source: Any, interface: Any) -> Any:
        try:
            return source.QueryInterface(interface)
        except (OSError, self._windows.comtypes.COMError):
            return None  # the camera has none of these controls

    def _pin(self, holder: Any, *, output: bool) -> Any:
        pins = holder.EnumPins()
        while True:
            pin, fetched = pins.Next(1)
            if not fetched or not pin:
                raise CameraError(NO_FORMAT)
            if pin.QueryDirection() == (1 if output else 0):
                return pin

    # ----------------------------------------------------------------- format

    @staticmethod
    def _video_info(media_type: Any) -> Any:
        kind = str(media_type.format_type).upper()
        if not media_type.format:
            return None
        if kind == FORMAT_VIDEO_INFO:
            return cast(media_type.format, POINTER(_VideoInfoHeader)).contents
        if kind == FORMAT_VIDEO_INFO2:
            return cast(media_type.format, POINTER(_VideoInfoHeader2)).contents
        return None

    def _describe(self, media_type: Any) -> tuple[int, int, float, str] | None:
        pixel_format = SUBTYPES.get(str(media_type.sub).upper())
        info = self._video_info(media_type)
        if pixel_format is None or info is None or not info.bitmap.width or not info.bitmap.height:
            return None
        fps = 10_000_000 / info.frame_time if info.frame_time > 0 else 0.0
        return info.bitmap.width, abs(info.bitmap.height), round(fps, 2), pixel_format

    def _media_types(self) -> Iterator[Any]:
        """Yield every format the camera lists; each one must be released by the caller.

        Most cameras answer the first way. Some virtual cameras and capture cards list nothing there
        and only offer formats at their output, which is the second way.
        """
        count, size = self._stream.GetNumberOfCapabilities()
        capabilities = (c_byte * max(size, 256))()
        for index in range(count):
            try:
                yield self._stream.GetStreamCaps(index, cast(capabilities, c_void_p))
            except self._windows.comtypes.COMError:
                yield None
        if count:
            return
        listed = self._output.EnumMediaTypes()
        while True:
            pointer, fetched = listed.Next(1)
            if not fetched or not pointer:
                return
            yield pointer

    def _read_formats(self) -> list[tuple[int, int, float, str]]:
        self._indexes: list[int] = []
        found = []
        for index, pointer in enumerate(self._media_types()):
            if not pointer:
                continue
            described = self._describe(pointer.contents)
            self._windows.release_media_type(pointer)
            if described is not None:
                found.append(described)
                self._indexes.append(index)
        return found

    def _media_type(self, wanted: int) -> Any:
        """Return the media type at position ``wanted`` of the camera's list; the caller releases it."""
        result = None
        for index, pointer in enumerate(self._media_types()):
            if index == wanted:
                result = pointer
                break
            self._windows.release_media_type(pointer)
        if not result:
            raise CameraError(SETTING_REFUSED)
        return result

    def _active_format(self) -> str:
        """Return the format the camera is set to, or the best one it offers."""
        try:
            pointer = self._stream.GetFormat()
            described = self._describe(pointer.contents)
            self._windows.release_media_type(pointer)
        except (ValueError, OSError, self._windows.comtypes.COMError):
            described = None
        if described is not None:
            width, height, fps, pixel_format = described
            key = f"{width}x{height}@{fps:.5g} {pixel_format}"
            if key in self._formats:
                return key
        return next(iter(self._formats))

    def formats(self) -> list[CameraFormat]:
        return [item for item, _index in self._formats.values()]

    def current_format(self) -> str:
        return self._format

    def set_format(self, key: str) -> None:
        if key not in self._formats:
            raise CameraError(SETTING_REFUSED)
        running = self._running
        self.stop()
        self._format = key
        if running:
            self.start()

    # --------------------------------------------------------------- pictures

    def _receive(self, data: np.ndarray | None) -> None:
        with self._arrived:
            self._newest = data
            self._arrived.notify_all()

    def start(self) -> None:
        if self._running:
            return
        windows = self._windows
        _item, position = self._formats[self._format]
        pointer = None
        try:
            pointer = self._media_type(self._indexes[position])
            self._stream.SetFormat(pointer)
            grabber = windows.create(CLSID_SAMPLE_GRABBER, windows.IBaseFilter)
            renderer = windows.create(CLSID_NULL_RENDERER, windows.IBaseFilter)
            self._graph.AddFilter(grabber, "Pictures")
            self._graph.AddFilter(renderer, "End")
            self._connected = (grabber, renderer)
            samples = grabber.QueryInterface(windows.ISampleGrabber)
            samples.SetMediaType(pointer)
            samples.SetBufferSamples(0)
            samples.SetOneShot(0)
            self._callback = windows.PictureCallback(self._receive)
            samples.SetCallback(self._callback.QueryInterface(windows.ISampleGrabberCB), 1)
            self._graph.ConnectDirect(self._output, self._pin(grabber, output=False), None)
            self._graph.ConnectDirect(self._pin(grabber, output=True), self._pin(renderer, output=False), None)
            # Without a clock each picture is handed over when it arrives instead of at its "time".
            self._graph.QueryInterface(windows.IMediaFilter).SetSyncSource(None)
            self._newest = None
            self._graph.QueryInterface(windows.IMediaControl).Run()
        except (OSError, windows.comtypes.COMError) as error:
            self._disconnect()
            raise CameraError(CAMERA_IN_USE, str(error)) from error
        finally:
            windows.release_media_type(pointer)
        self._running = True

    def stop(self) -> None:
        if self._running:
            self._running = False
            try:
                self._graph.QueryInterface(self._windows.IMediaControl).Stop()
            except (OSError, self._windows.comtypes.COMError):
                pass  # the camera was unplugged
        self._disconnect()

    def _disconnect(self) -> None:
        for item in self._connected:
            try:
                self._graph.RemoveFilter(item)  # also takes its connections apart
            except (OSError, self._windows.comtypes.COMError):
                pass
        self._connected = ()
        self._callback = None

    def read(self, timeout_seconds: float) -> np.ndarray | None:
        deadline = monotonic() + timeout_seconds
        with self._arrived:
            while self._newest is None:
                remaining = deadline - monotonic()
                if remaining <= 0 or not self._running:
                    return None
                self._arrived.wait(remaining)
            data, self._newest = self._newest, None
        item, _index = self._formats[self._format]
        try:
            return to_bgr(data, item.width, item.height, item.pixel_format)
        except ValueError:
            return None  # an incomplete picture, as webcams send them right after the start

    def close(self) -> None:
        self.stop()
        try:
            self._graph.RemoveFilter(self._source)
        except (OSError, self._windows.comtypes.COMError):
            pass
        self._controls = {}
        self._stream = self._output = self._source = self._graph = None

    # --------------------------------------------------------------- settings

    def settings(self) -> list[CameraSetting]:
        found: list[CameraSetting] = []
        for interface, group, table in (
            (self._windows.IAMCameraControl, "Camera", CAMERA_CONTROLS),
            (self._windows.IAMVideoProcAmp, "Picture", PICTURE_CONTROLS),
        ):
            controls = self._controls.get(interface)
            if controls is None:
                continue
            for number, key, title, auto_key in table:
                try:
                    minimum, maximum, step, _default, flags = controls.GetRange(number)
                    value, active = controls.Get(number)
                except (OSError, self._windows.comtypes.COMError):
                    continue  # this camera does not have it
                found += describe_control(key, title, auto_key, group, (minimum, maximum, step, flags), value, active)
        return found

    def _find(self, key: str) -> tuple[Any, int, bool]:
        for interface, table in (
            (self._windows.IAMCameraControl, CAMERA_CONTROLS),
            (self._windows.IAMVideoProcAmp, PICTURE_CONTROLS),
        ):
            for number, name, _title, auto_key in table:
                if key in (name, auto_key) and self._controls.get(interface) is not None:
                    return self._controls[interface], number, key == auto_key
        raise CameraError(SETTING_REFUSED)

    def set_setting(self, key: str, value: Any) -> None:
        controls, number, automatic = self._find(key)
        try:
            if automatic:
                present, _flags = controls.Get(number)
                controls.Set(number, present, FLAG_AUTO if str(value) == "Continuous" else FLAG_MANUAL)
                return
            setting = next((item for item in self.settings() if item.key == key), None)
            if setting is None:
                raise CameraError(SETTING_REFUSED)
            controls.Set(number, int(nearest_allowed(value, setting)), FLAG_MANUAL)
        except (OSError, self._windows.comtypes.COMError) as error:
            raise CameraError(SETTING_REFUSED, str(error)) from error


def describe_control(
    key: str,
    title: str,
    auto_key: str,
    group: str,
    limits: tuple[int, int, int, int],
    value: int,
    active_flags: int,
) -> list[CameraSetting]:
    """Return the settings of one DirectShow control: its value and, where offered, its automatic switch."""
    minimum, maximum, step, flags = limits
    automatic = bool(active_flags & FLAG_AUTO)
    found = []
    if flags & FLAG_AUTO:
        found.append(
            CameraSetting(
                key=auto_key,
                title=f"{title} Auto",
                kind=KIND_CHOICE,
                value="Continuous" if automatic else "Off",
                choices=(("Off", "Off"), ("Continuous", "Continuous")),
                group=group,
                writable=bool(flags & FLAG_MANUAL),
            )
        )
    if maximum > minimum:
        found.append(
            CameraSetting(
                key=key,
                title=title,
                kind=KIND_NUMBER,
                value=value,
                minimum=minimum,
                maximum=maximum,
                step=max(step, 1),
                whole_numbers=True,
                group=group,
                writable=bool(flags & FLAG_MANUAL) and not automatic,
                # Webcams give the exposure as a power of two: -5 means 1/32 second.
                description="Each step doubles the exposure time." if key == "ExposureTime" else "",
            )
        )
    return found
